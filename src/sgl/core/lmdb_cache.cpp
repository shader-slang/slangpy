// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "lmdb_cache.h"

#include "sgl/core/error.h"
#include "sgl/core/platform.h"
#include "sgl/core/string.h"

#include <chrono>
#include <cstring>

#include <lmdb.h>

#include <memory>

#if SGL_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#endif

// Brief overview on how the cache works:
// - The cache is backed by an LMDB database stored on disk.
// - There are two databases:
//   - "data": stores the actual key-value pairs.
//   - "meta": stores meta-data for each entry (currently only last access time).
// - Each entry in the "data" database is identified by its key.
// - The "meta" database uses the same keys as the "data" database to store the corresponding meta-data.
// - When setting a value, we also update the last access time in the "meta" database.
// - When getting a value, we update the last access time in the "meta" database.
// - When deleting a value, we also delete the corresponding meta-data entry.
// - Eviction is triggered when the cache size exceeds a certain threshold (eviction_threshold),
//   and we evict entries until the cache size is below a target size (eviction_target).
// - Eviction is done by scanning all entries in the "meta" database, sorting them by last access time,
//   and deleting the least recently used entries until we are below the target size.
//
// Possible improvements:
// - Instead of blocking on eviction, we could run it in a background thread.
// - Instead of scanning all entries during eviction, we could sample a subset of entries
//   and evict the least recently used among them. This would reduce the eviction time
//   at the cost of not evicting the absolute least recently used entries.

#define LMDB_THROW(msg, error) throw sgl::LMDBException(fmt::format("{} ({})", msg, mdb_strerror(error)), error)

namespace sgl {

class ScopedTransaction {
public:
    ScopedTransaction(MDB_env* env, unsigned int flags = 0)
    {
        if (int result = mdb_txn_begin(env, nullptr, flags, &m_txn); result != MDB_SUCCESS)
            LMDB_THROW("Failed to begin transaction", result);
    }

    ~ScopedTransaction()
    {
        if (m_txn)
            mdb_txn_abort(m_txn);
    }

    void commit()
    {
        SGL_CHECK(m_txn != nullptr, "Transaction is already committed or aborted");
        // It's an error to call `mdb_txn_abort` after `mdb_txn_commit`, even if it fails.
        MDB_txn* txn = m_txn;
        m_txn = nullptr;
        if (int result = mdb_txn_commit(txn); result != MDB_SUCCESS)
            LMDB_THROW("Failed to commit transaction", result);
    }

    void abort()
    {
        SGL_CHECK(m_txn != nullptr, "Transaction is already committed or aborted");
        mdb_txn_abort(m_txn);
        m_txn = nullptr;
    }

    operator MDB_txn*() { return m_txn; }

private:
    MDB_txn* m_txn;
};

class ScopedCursor {
public:
    ScopedCursor(MDB_txn* txn, unsigned int dbi)
        : m_cursor(nullptr)
    {
        if (int result = mdb_cursor_open(txn, dbi, &m_cursor); result != MDB_SUCCESS)
            LMDB_THROW("Failed to open cursor", result);
    }

    ~ScopedCursor() { close(); }

    void close()
    {
        if (m_cursor)
            mdb_cursor_close(m_cursor);
        m_cursor = nullptr;
    }

    operator MDB_cursor*() { return m_cursor; }

private:
    MDB_cursor* m_cursor;
};

// Meta-data struct.
// This is used to store additional information about the cache entries in the "meta" database.
struct MetaData {
    /// Time of last access (in nanoseconds since epoch).
    uint64_t last_access;
};

inline uint64_t get_current_time_ns()
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count()
    );
}

LMDBCache::LMDBCache(const std::filesystem::path& path, std::optional<Options> options_)
{
    Options options = options_.value_or(Options{});

    std::error_code ec;
    if (!std::filesystem::create_directories(path, ec) && ec)
        SGL_THROW("Failed to create cache directory ({})", ec.message());

    m_db = open_db(path, options);

    m_max_key_size = mdb_env_get_maxkeysize(m_db.env);

    m_eviction_threshold_size = (options.eviction_threshold * options.max_size) / 100;
    m_eviction_target_size = (options.eviction_target * options.max_size) / 100;
}

LMDBCache::~LMDBCache()
{
    close_db(m_db);
}

void LMDBCache::set(const void* key_data, size_t key_size, const void* value_data, size_t value_size)
{
    SGL_CHECK(key_size > 0, "Key size must be greater than 0");
    SGL_CHECK(key_size <= m_max_key_size, "Key size exceeds maximum allowed size");

    // Trigger eviction if necessary.
    if (usage().used_size > m_eviction_threshold_size)
        evict();

    // If the first attempt fails with MDB_MAP_FULL, retry one time after
    // running eviction. Force eviction to bypass threshold checks since
    // MDB_MAP_FULL indicates we're truly out of space (size metrics don't
    // perfectly predict this due to LMDB's copy-on-write overhead).
    for (int attempt = 0; attempt < 2; ++attempt) {
        ScopedTransaction txn(m_db.env);

        MDB_val mdb_key = {key_size, const_cast<void*>(key_data)};
        MDB_val mdb_val = {value_size, const_cast<void*>(value_data)};
        int result = mdb_put(txn, m_db.dbi_data, &mdb_key, &mdb_val, 0);
        if (attempt == 0 && result == MDB_MAP_FULL) {
            txn.abort();
            evict(true);
            continue;
        }
        if (result != MDB_SUCCESS)
            LMDB_THROW("Failed to write data", result);

        MetaData meta_data{.last_access = get_current_time_ns()};
        MDB_val mdb_val_meta = {sizeof(MetaData), &meta_data};
        result = mdb_put(txn, m_db.dbi_meta, &mdb_key, &mdb_val_meta, 0);
        if (attempt == 0 && result == MDB_MAP_FULL) {
            txn.abort();
            evict(true);
            continue;
        }
        if (result != MDB_SUCCESS)
            LMDB_THROW("Failed to write metadata", result);

        txn.commit();
        break;
    }
}

bool LMDBCache::get(const void* key_data, size_t key_size, WriteValueFunc write_value_func, void* user_data)
{
    return get_impl(key_data, key_size, write_value_func, user_data, true);
}

bool LMDBCache::get_readonly(const void* key_data, size_t key_size, WriteValueFunc write_value_func, void* user_data)
{
    return get_impl(key_data, key_size, write_value_func, user_data, false);
}

bool LMDBCache::touch(const void* key_data, size_t key_size)
{
    SGL_CHECK(key_size > 0, "Key size must be greater than 0");
    SGL_CHECK(key_size <= m_max_key_size, "Key size exceeds maximum allowed size");

    ScopedTransaction txn(m_db.env);

    MDB_val mdb_key = {key_size, const_cast<void*>(key_data)};
    MDB_val mdb_val = {};

    int result = mdb_get(txn, m_db.dbi_data, &mdb_key, &mdb_val);
    if (result == MDB_NOTFOUND)
        return false;
    if (result != MDB_SUCCESS)
        LMDB_THROW("Failed to read data", result);

    MetaData meta_data{.last_access = get_current_time_ns()};
    MDB_val mdb_val_meta = {sizeof(MetaData), &meta_data};
    result = mdb_put(txn, m_db.dbi_meta, &mdb_key, &mdb_val_meta, 0);
    if (result != MDB_SUCCESS)
        LMDB_THROW("Failed to write metadata", result);

    txn.commit();

    return true;
}

bool LMDBCache::get_impl(
    const void* key_data,
    size_t key_size,
    WriteValueFunc write_value_func,
    void* user_data,
    bool update_last_access
)
{
    SGL_CHECK(key_size > 0, "Key size must be greater than 0");
    SGL_CHECK(key_size <= m_max_key_size, "Key size exceeds maximum allowed size");

    ScopedTransaction txn(m_db.env, update_last_access ? 0 : MDB_RDONLY);

    MDB_val mdb_key = {key_size, const_cast<void*>(key_data)};
    MDB_val mdb_val;

    int result = mdb_get(txn, m_db.dbi_data, &mdb_key, &mdb_val);
    if (result == MDB_NOTFOUND)
        return false;
    if (result != MDB_SUCCESS)
        LMDB_THROW("Failed to read data", result);

    if (update_last_access) {
        MetaData meta_data{.last_access = get_current_time_ns()};
        MDB_val mdb_val_meta = {sizeof(MetaData), &meta_data};
        result = mdb_put(txn, m_db.dbi_meta, &mdb_key, &mdb_val_meta, 0);
        if (result != MDB_SUCCESS)
            LMDB_THROW("Failed to write metadata", result);
    }

    write_value_func(mdb_val.mv_data, mdb_val.mv_size, user_data);

    if (update_last_access)
        txn.commit();

    return true;
}

bool LMDBCache::del(const void* key_data, size_t key_size)
{
    SGL_CHECK(key_size > 0, "Key size must be greater than 0");
    SGL_CHECK(key_size <= m_max_key_size, "Key size exceeds maximum allowed size");

    ScopedTransaction txn(m_db.env);

    MDB_val mdb_key = {key_size, const_cast<void*>(key_data)};

    int result = mdb_del(txn, m_db.dbi_data, &mdb_key, nullptr);
    if (result == MDB_NOTFOUND)
        return false;
    if (result != MDB_SUCCESS)
        LMDB_THROW("Failed to delete data", result);

    result = mdb_del(txn, m_db.dbi_meta, &mdb_key, nullptr);
    if (result != MDB_SUCCESS && result != MDB_NOTFOUND)
        LMDB_THROW("Failed to delete metadata", result);

    txn.commit();

    return true;
}

LMDBCache::Usage LMDBCache::usage() const
{
    Usage usage;

    ScopedTransaction txn(m_db.env, MDB_RDONLY);

    uint64_t used_pages = 0;
    uint64_t page_size = 0;
    for (MDB_dbi dbi : {MDB_dbi(0) /* FREE_DBI */, MDB_dbi(1) /* MAIN_DBI */, m_db.dbi_data, m_db.dbi_meta}) {
        MDB_stat stat = {};
        if (int result = mdb_stat(txn, dbi, &stat); result != MDB_SUCCESS)
            LMDB_THROW("Failed to get DB stats", result);
        used_pages += (stat.ms_branch_pages + stat.ms_leaf_pages + stat.ms_overflow_pages);
        page_size = stat.ms_psize;
    }

    MDB_envinfo info = {};
    if (int result = mdb_env_info(m_db.env, &info); result != MDB_SUCCESS)
        LMDB_THROW("Failed to get environment info", result);

    usage.reserved_size = info.me_mapsize;
    usage.committed_size = (info.me_last_pgno + 1) * page_size;
    usage.used_size = used_pages * page_size;

    return usage;
}

LMDBCache::Stats LMDBCache::stats() const
{
    Stats stats;

    stats.evictions = m_evictions.load();

    ScopedTransaction txn(m_db.env, MDB_RDONLY);
    ScopedCursor cursor(txn, m_db.dbi_data);

    MDB_val key, val;
    while (mdb_cursor_get(cursor, &key, &val, MDB_NEXT) == MDB_SUCCESS) {
        stats.entries++;
        stats.size += val.mv_size;
    }

    return stats;
}

void LMDBCache::for_each_impl(ForEachFunc callback, void* user_data) const
{
    ScopedTransaction txn(m_db.env, MDB_RDONLY);
    ScopedCursor cursor(txn, m_db.dbi_data);

    MDB_val key, val;
    while (mdb_cursor_get(cursor, &key, &val, MDB_NEXT) == MDB_SUCCESS) {
        callback(key.mv_data, key.mv_size, val.mv_data, val.mv_size, user_data);
    }
}

void LMDBCache::evict(bool force)
{
    // Only one thread should work on evicting entries.
    std::lock_guard lock{m_evict_mutex};

    // Entry stores metadata and a direct pointer to the key in LMDB's memory-mapped pages.
    // This is safe because LMDB uses copy-on-write: delete operations write to new pages,
    // leaving the original pages (containing our scanned keys) intact until transaction commit.
    struct Entry {
        uint64_t last_access;
        MDB_val key;
    };
    std::vector<Entry> entries;

    // Early out if eviction target size is already hit.
    // When force=true (triggered by MDB_MAP_FULL), we skip this check entirely
    // since size metrics don't perfectly predict MDB_MAP_FULL due to LMDB's
    // copy-on-write semantics and transaction overhead.
    Usage current_usage = usage();
    if (!force && current_usage.used_size < m_eviction_target_size)
        return;

    // Calculate how much space to free. When forced, assume database is full.
    size_t required_free_size
        = (force ? current_usage.reserved_size : current_usage.used_size) - m_eviction_target_size;

#if 0
    {
        auto u = usage();
        log_info(
            "Evicting entries: target_size={}, used_size={}, committed_size={}, reserved_size={}",
            m_eviction_target_size,
            u.used_size,
            u.committed_size,
            u.reserved_size
        );
    }
#endif

    ScopedTransaction txn(m_db.env);
    ScopedCursor cursor(txn, m_db.dbi_meta);

    // Scan all entries. Key pointers point directly into LMDB's memory-mapped pages.
    {
        MDB_val key, val;
        while (mdb_cursor_get(cursor, &key, &val, MDB_NEXT) == MDB_SUCCESS) {
            SGL_CHECK(val.mv_size == sizeof(MetaData), "Invalid cache metadata size");
            MetaData meta_data;
            std::memcpy(&meta_data, val.mv_data, sizeof(meta_data));
            entries.push_back({
                .last_access = meta_data.last_access,
                .key = key,
            });
        }
    }

    // Create heap based on last access time (oldest first).
    auto cmp = [](const Entry& a, const Entry& b)
    {
        return a.last_access > b.last_access;
    };
    std::make_heap(entries.begin(), entries.end(), cmp);

    // Evict entries until we are below the target size.
    size_t evictions = 0;
    while (required_free_size > 0 && !entries.empty()) {
        std::pop_heap(entries.begin(), entries.end(), cmp);
        Entry& entry = entries.back();
        MDB_val val;
        if (int result = mdb_get(txn, m_db.dbi_data, &entry.key, &val); result != MDB_SUCCESS)
            LMDB_THROW("Failed to get data during eviction", result);
        required_free_size -= std::min(required_free_size, val.mv_size);
        if (int result = mdb_del(txn, m_db.dbi_data, &entry.key, nullptr); result != MDB_SUCCESS)
            LMDB_THROW("Failed to delete data during eviction", result);
        if (int result = mdb_del(txn, m_db.dbi_meta, &entry.key, nullptr); result != MDB_SUCCESS)
            LMDB_THROW("Failed to delete metadata during eviction", result);
        entries.pop_back();
        evictions++;
    }

    cursor.close();
    txn.commit();

    // Sync to disk.
    if (int result = mdb_env_sync(m_db.env, true); result != MDB_SUCCESS)
        LMDB_THROW("Failed to sync database", result);

#if 0
    {
        auto u = usage();
        log_info(
            "Evicting complete: evictions={}, used_size={}, committed_size={}, reserved_size={}",
            evictions,
            u.used_size,
            u.committed_size,
            u.reserved_size
        );
    }
#endif

    m_evictions.fetch_add(evictions);
}

// LMDB doesn't support opening the same DB environment multiple times in the same process.
// To work around this, we keep a global list of open environments to reuse them if opened multiple times.

struct DBCacheItem {
    uint64_t ref_count;
    ProcessID pid;
    std::filesystem::path path;
    size_t max_size;
    bool nosync;
    LMDBCache::DB db;
};

std::vector<DBCacheItem> s_db_cache;
std::mutex s_db_cache_mutex;

LMDBCache::DB LMDBCache::open_db(const std::filesystem::path& path, const Options& options)
{
    ProcessID pid = platform::current_process_id();
    std::filesystem::path abs_path = std::filesystem::canonical(path);
#if SGL_WINDOWS
    // LMDB requires coherent memory mappings on a local filesystem, even when
    // all clients run on the same host. Resolve junctions before checking the volume.
    std::vector<wchar_t> volume_path(32768);
    if (!GetVolumePathNameW(abs_path.c_str(), volume_path.data(), static_cast<DWORD>(volume_path.size())))
        SGL_THROW("Failed to determine cache volume for \"{}\" (Windows error {})", abs_path, GetLastError());
    SGL_CHECK(
        GetDriveTypeW(volume_path.data()) != DRIVE_REMOTE,
        "LMDB cache requires a local filesystem; \"{}\" is on a remote volume",
        abs_path
    );
#endif
    std::lock_guard lock(s_db_cache_mutex);
    auto it = std::find_if(
        s_db_cache.begin(),
        s_db_cache.end(),
        [pid, &abs_path](const DBCacheItem& e)
        {
            return e.pid == pid && std::filesystem::equivalent(e.path, abs_path);
        }
    );
    if (it != s_db_cache.end()) {
        SGL_CHECK(
            options.max_size == it->max_size,
            "LMDB cache \"{}\" is already open in this process with max_size={} (requested {})",
            abs_path,
            it->max_size,
            options.max_size
        );
        SGL_CHECK(
            options.nosync == it->nosync,
            "LMDB cache \"{}\" is already open in this process with nosync={} (requested {})",
            abs_path,
            it->nosync,
            options.nosync
        );
        it->ref_count++;
        return it->db;
    }

    DB db = {};

    if (int result = mdb_env_create(&db.env); result != MDB_SUCCESS)
        LMDB_THROW("Failed to create environment", result);

    // Close the environment if initialization fails before ownership is transferred to the returned DB.
    std::unique_ptr<MDB_env, decltype(&mdb_env_close)> env(db.env, &mdb_env_close);

    if (int result = mdb_env_set_maxreaders(db.env, 126); result != MDB_SUCCESS)
        LMDB_THROW("Failed to set max readers", result);
    if (int result = mdb_env_set_maxdbs(db.env, 2); result != MDB_SUCCESS)
        LMDB_THROW("Failed to set max DBs", result);
    if (int result = mdb_env_set_mapsize(db.env, options.max_size); result != MDB_SUCCESS)
        LMDB_THROW("Failed to set map size", result);

    // Every read is scoped to a transaction. Do not retain reader slots in TLS:
    // in particular, Windows thread-exit callbacks can race environment teardown.
    int flags = MDB_NOTLS | (options.nosync ? MDB_NOSYNC : 0);
    if (int result = mdb_env_open(db.env, string::from_path(abs_path).c_str(), flags, 0664); result != MDB_SUCCESS)
        LMDB_THROW("Failed to open environment", result);

    ScopedTransaction txn(db.env);

    if (int result = mdb_dbi_open(txn, "data", MDB_CREATE, &db.dbi_data); result != MDB_SUCCESS)
        LMDB_THROW("Failed to open data DB", result);
    if (int result = mdb_dbi_open(txn, "meta", MDB_CREATE, &db.dbi_meta); result != MDB_SUCCESS)
        LMDB_THROW("Failed to open meta DB", result);

    txn.commit();

    s_db_cache.push_back(
        DBCacheItem{
            .ref_count = 1,
            .pid = pid,
            .path = abs_path,
            .max_size = options.max_size,
            .nosync = options.nosync,
            .db = db,
        }
    );

    // Release ownership of the environment since it is now managed by the returned DB.
    env.release();

    return db;
}

void LMDBCache::close_db(DB db)
{
    std::lock_guard lock(s_db_cache_mutex);
    auto it = std::find_if(
        s_db_cache.begin(),
        s_db_cache.end(),
        [&db](const DBCacheItem& item)
        {
            return item.db.env == db.env;
        }
    );
    SGL_ASSERT(it != s_db_cache.end());
    SGL_ASSERT(it->pid == platform::current_process_id());
    if (--it->ref_count == 0) {
        mdb_dbi_close(db.env, db.dbi_data);
        mdb_dbi_close(db.env, db.dbi_meta);
        mdb_env_close(db.env);
        s_db_cache.erase(it);
    }
}

} // namespace sgl
