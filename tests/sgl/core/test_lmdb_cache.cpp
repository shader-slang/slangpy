// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "testing.h"
#include "sgl/core/lmdb_cache.h"
#include "sgl/core/platform.h"
#include "sgl/core/timer.h"

#include <algorithm>
#include <vector>
#include <set>
#include <map>
#include <chrono>
#include <thread>
#include <mutex>

// GCC 13 has a false positive -Wstringop-overread warning when using std::map with
// std::vector keys in release mode. The compiler loses track of vector size constraints
// during aggressive inlining. See: https://gcc.gnu.org/bugzilla/show_bug.cgi?id=106199
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstringop-overread"
#endif

#define PRINT_DIAGNOSTICS 0

using namespace sgl;

TEST_SUITE_BEGIN("lmdb_cache");

using Blob = std::vector<uint8_t>;

struct CacheEntry {
    Blob key;
    Blob value;
    uint64_t last_access{0};
};

struct RNG {
    explicit RNG(uint32_t seed = 0xdeadbeef)
        : state(seed)
    {
    }

    uint32_t next()
    {
        static constexpr uint32_t A = 1664525u;
        static constexpr uint32_t C = 1013904223u;
        state = A * state + C;
        return state;
    }

    double uniform() { return static_cast<double>(next()) / static_cast<double>(0xFFFFFFFFu); }

    template<typename T>
    T range(T size)
    {
        return std::min(static_cast<T>(uniform() * size), size - 1);
    }

    uint32_t state;
};

Blob random_data(RNG& rng, size_t size)
{
    Blob data(size);
    uint8_t* ptr = data.data();
    for (size_t i = 0; i < size; ++i)
        ptr[i] = static_cast<uint8_t>((rng.next() >> 24) & 0xff);
    return data;
}

std::vector<CacheEntry> generate_random_entries(
    RNG& rng,
    size_t count,
    size_t key_size = 32,
    size_t min_value_size = 64,
    size_t max_value_size = 1024
)
{
    std::vector<CacheEntry> entries;
    entries.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        Blob key = random_data(rng, key_size);
        size_t value_size = min_value_size + rng.range(max_value_size - min_value_size);
        Blob value = random_data(rng, value_size);
        entries.push_back({key, value});
    }
    return entries;
}

inline void print_stats(const LMDBCache::Stats& stats)
{
    fmt::println("Cache stats: entries={} size={} evictions={}", stats.entries, stats.size, stats.evictions);
}

inline void print_usage(const LMDBCache::Usage& usage)
{
    fmt::println(
        "Cache usage: reserved_size={} committed_size={} used_size={}",
        usage.reserved_size,
        usage.committed_size,
        usage.used_size
    );
}

#define CACHE_CHECK_STATS(cache, expected_entries, expected_size)                                                      \
    do {                                                                                                               \
        auto stats = cache.stats();                                                                                    \
        CHECK(stats.entries == (expected_entries));                                                                    \
        CHECK(stats.size == (expected_size));                                                                          \
        if (PRINT_DIAGNOSTICS) {                                                                                       \
            print_stats(stats);                                                                                        \
            print_usage(cache.usage());                                                                                \
        }                                                                                                              \
    } while (0)

TEST_CASE("simple")
{
    auto cache_dir = testing::get_case_temp_directory() / "cache";
    LMDBCache cache(cache_dir);
    RNG rng;

    Blob key1 = random_data(rng, 32);
    Blob value1 = random_data(rng, 128);
    Blob key2 = random_data(rng, 32);
    Blob value2 = random_data(rng, 256);

    std::vector<uint8_t> temp_value;

    // Check initial state of the cache
    CACHE_CHECK_STATS(cache, 0, 0);

    // Make sure key1 and key2 do not exist in the cache
    CHECK(cache.get(key1, temp_value) == false);
    CHECK(cache.del(key1) == false);
    CHECK(cache.get(key2, temp_value) == false);
    CHECK(cache.del(key2) == false);

    // Set key1 and value1
    cache.set(key1, value1);

    // Check cache stats after setting key1
    CACHE_CHECK_STATS(cache, 1, 128);

    // Make sure key1 exists and has the correct value
    CHECK(cache.get(key1, temp_value));
    CHECK(temp_value == value1);

    // Make sure key2 still does not exist
    CHECK(cache.get(key2, temp_value) == false);
    CHECK(cache.del(key2) == false);

    // Set key2 and value2
    cache.set(key2, value2);

    // Check cache stats after setting key2
    CACHE_CHECK_STATS(cache, 2, 128 + 256);

    // Make sure key2 exists and has the correct value
    CHECK(cache.get(key2, temp_value));
    CHECK(temp_value == value2);

    // Overwrite key1 with a new value
    Blob new_value1 = random_data(rng, 512);
    cache.set(key1, new_value1);

    // Check cache stats after overwriting key1
    CACHE_CHECK_STATS(cache, 2, 512 + 256);

    // Make sure key1 has the new value
    CHECK(cache.get(key1, temp_value));
    CHECK(temp_value == new_value1);

    // Delete key2
    CHECK(cache.del(key2));

    // Check cache stats after deleting key2
    CACHE_CHECK_STATS(cache, 1, 512);

    // Make sure key2 does not exist anymore
    CHECK(cache.get(key2, temp_value) == false);
    CHECK(cache.del(key2) == false);

    // Delete key1
    CHECK(cache.del(key1));

    // Check cache stats after deleting key1
    CACHE_CHECK_STATS(cache, 0, 0);

    // Make sure key1 does not exist anymore
    CHECK(cache.get(key1, temp_value) == false);
    CHECK(cache.del(key1) == false);
}

TEST_CASE("readonly_get_and_touch")
{
    auto cache_dir = testing::get_case_temp_directory() / "cache";
    LMDBCache::Options options{.max_size = 8ull * 1024 * 1024};
    LMDBCache cache(cache_dir, options);
    RNG rng;

    Blob readonly_key{1};
    Blob touched_key{2};
    Blob trigger_key{255};
    Blob value(128 * 1024, 42);
    Blob trigger_value(128 * 1024, 43);
    Blob missing_key = random_data(rng, 32);
    std::vector<uint8_t> temp_value;

    cache.set(readonly_key, value);
    cache.set(touched_key, value);
    const size_t eviction_threshold_size = (options.eviction_threshold * options.max_size) / 100;
    uint8_t next_key = 3;
    while (cache.usage().used_size <= eviction_threshold_size && next_key < 200)
        cache.set(Blob{next_key++}, value);

    CHECK(cache.touch(touched_key));
    CHECK(cache.touch(missing_key) == false);
    CHECK(cache.get_readonly(readonly_key, temp_value));
    CHECK(temp_value == value);

    cache.set(trigger_key, trigger_value);
    CHECK(cache.stats().entries < next_key);

    CHECK(cache.get_readonly(readonly_key, temp_value) == false);
    CHECK(cache.get_readonly(touched_key, temp_value));
    CHECK(temp_value == value);
}

TEST_CASE("persistence")
{
    auto cache_dir = testing::get_case_temp_directory() / "cache";
    RNG rng;

    std::vector<CacheEntry> entries = generate_random_entries(rng, 1000);

    {
        LMDBCache cache(cache_dir);

        // fill cache
        for (const auto& entry : entries) {
            cache.set(entry.key, entry.value);
        }

        // verify cache
        size_t total_size = 0;
        for (const auto& entry : entries) {
            Blob value;
            CHECK(cache.get(entry.key, value));
            CHECK(value == entry.value);
            total_size += entry.value.size();
        }

        // check cache stats
        CACHE_CHECK_STATS(cache, entries.size(), total_size);
    }

    // close and reopen cache

    {
        LMDBCache cache(cache_dir);

        // verify cache
        size_t total_size = 0;
        for (const auto& entry : entries) {
            Blob value;
            CHECK(cache.get(entry.key, value));
            CHECK(value == entry.value);
            total_size += entry.value.size();
        }

        // check cache stats
        CACHE_CHECK_STATS(cache, entries.size(), total_size);
    }
}

inline uint64_t get_current_time_ns()
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count()
    );
}

/// Helper class to run a stress test.
/// When running, each iteration works as follows:
/// - with probability 'delete_ratio', delete a random entry in the cache
/// - otherwise, select a random entry, try to get it from the cache, if not found, set it
///   - with probability 'hot_ratio', choose one of the first 'hot_candidates' entries,
///     otherwise choose any of the remaining entries
///   - when we successfully accessed an entry or written it, remember the last access time
/// After running this test from one or multiple threads, we can verify the cache by
/// checking that the entries in the cache correspond to the most recently accessed entries.
struct StressTest {
    struct Options {
        std::filesystem::path path;
        /// Cache size (default: 64 MB)
        size_t cache_size{64 * 1024 * 1024};
        /// Key size in bytes.
        size_t key_size{40};
        /// Minimum value size in bytes.
        size_t min_value_size{512};
        /// Maximum value size in bytes.
        size_t max_value_size{64 * 1024};
        /// Number of candidate entries to generate.
        size_t candidate_count{5000};
        /// Number of "hot" candidates that are accessed more frequently.
        size_t hot_candidates{100};
        /// Ratio of accesses to "hot" candidates (0.0 - 1.0).
        double hot_ratio = 0.7;
        /// Ratio of delete vs access operations(0.0 - 1.0).
        double delete_ratio = 0.1;
    };

    struct RunStats {
        size_t hits;
        size_t misses;

        uint64_t total_set_calls;
        double total_set_time;
        uint64_t total_set_bytes;

        uint64_t total_get_calls;
        double total_get_time;
        uint64_t total_get_bytes;

        uint64_t total_del_calls;
        double total_del_time;

        void print()
        {
            fmt::println(
                "hitrate={:.1f}% hits={} misses={}", //
                100.0 * hits / (hits + misses),
                hits,
                misses
            );
            fmt::println(
                "set: {} calls | {:.1f} calls/s | {:.1f} MB/s", //
                total_set_calls,
                total_set_calls / total_set_time,
                (total_set_bytes * 1e-6) / total_set_time
            );
            fmt::println(
                "get: {} calls | {:.1f} calls/s | {:.1f} MB/s", //
                total_get_calls,
                total_get_calls / total_get_time,
                (total_get_bytes * 1e-6) / total_get_time
            );
            fmt::println(
                "del: {} calls | {:.1f} calls/s", //
                total_del_calls,
                total_del_calls / total_del_time
            );
        }

        static RunStats accumulate(std::span<const RunStats> runs)
        {
            RunStats result = {};
            for (const auto& stats : runs) {
                result.hits += stats.hits;
                result.misses += stats.misses;
                result.total_set_calls += stats.total_set_calls;
                result.total_set_time += stats.total_set_time;
                result.total_set_bytes += stats.total_set_bytes;
                result.total_get_calls += stats.total_get_calls;
                result.total_get_time += stats.total_get_time;
                result.total_get_bytes += stats.total_get_bytes;
                result.total_del_calls += stats.total_del_calls;
                result.total_del_time += stats.total_del_time;
            }
            return result;
        }
    };

    Options options;
    LMDBCache cache;
    std::vector<CacheEntry> entries;
    std::mutex mutex;

    StressTest(const Options& options_)
        : options(options_)
        , cache(options.path, LMDBCache::Options{.max_size = options.cache_size})
    {
        RNG rng;
        entries = generate_random_entries(
            rng,
            options.candidate_count,
            options.key_size,
            options.min_value_size,
            options.max_value_size
        );
    }

    RunStats run(RNG& rng, size_t iterations)
    {
        RunStats stats = {};
        std::vector<uint8_t> temp_value;
        for (size_t iteration = 0; iteration < iterations; ++iteration) {
            if (PRINT_DIAGNOSTICS) {
                if (iteration % 1000 == 0) {
                    fmt::println("Iteration {}, hits={}, misses={}", iteration, stats.hits, stats.misses);
                    print_usage(cache.usage());
                }
            }
            if (rng.uniform() < options.delete_ratio) {
                // delete entry
                size_t entry_index = rng.range(entries.size());
                auto& entry = entries[entry_index];
                Timer timer;
                bool success = cache.del(entry.key);
                stats.total_del_calls++;
                stats.total_del_time += timer.elapsed_s();
                if (success) {
                    std::lock_guard lock(mutex);
                    entry.last_access = 0;
                }
            } else {
                // access entry, write if not present
                size_t entry_index = rng.uniform() < options.hot_ratio
                    ? rng.range(options.hot_candidates)
                    : (options.hot_candidates + rng.range(entries.size() - options.hot_candidates));
                auto& entry = entries[entry_index];
                // try to get the entry
                Timer timer;
                bool success = cache.get(entry.key, temp_value);
                stats.total_get_calls++;
                stats.total_get_time += timer.elapsed_s();
                stats.total_get_bytes += success ? temp_value.size() : 0;
                if (success) {
                    stats.hits++;
                    {
                        std::lock_guard lock(mutex);
                        entry.last_access = get_current_time_ns();
                    }
                } else {
                    stats.misses++;
                    // set the entry
                    try {
                        timer.reset();
                        cache.set(entry.key, entry.value);
                        stats.total_set_calls++;
                        stats.total_set_time += timer.elapsed_s();
                        stats.total_set_bytes += entry.value.size();
                        {
                            std::lock_guard lock(mutex);
                            entry.last_access = get_current_time_ns();
                        }
                    } catch (const LMDBException& e) {
                        WARN(e.what());
                    }
                }
            }
        }
        return stats;
    }

    /// Check that entries in the cache are the most recently accessed ones.
    /// In single-threaded mode (strict=true), we verify that exactly the N most recently
    /// accessed entries (according to our tracking) are in the cache.
    /// In multi-threaded mode (strict=false), we use relaxed verification because:
    /// - The cache records last_access time internally when the operation completes
    /// - Our test records last_access time after the cache operation, when acquiring mutex
    /// - In multi-threaded execution, these timestamps can be recorded in different orders:
    ///   Thread A: cache.set() at T1, then records last_access = T3 (delayed by mutex)
    ///   Thread B: cache.set() at T2 (T2 > T1), records last_access = T4 (T4 < T3)
    ///   Result: Cache thinks B is newer (T2 > T1), test thinks A is newer (T3 > T4)
    /// - This causes entries near the eviction boundary to have inconsistent ordering
    /// - For relaxed verification, we check data integrity and use statistical LRU heuristics
    void verify(bool strict = true)
    {
        struct ExpectedEntry {
            Blob value;
            bool is_hot;
        };

        // Build a map from key to (value, is_hot) for lookups.
        std::map<Blob, ExpectedEntry> expected;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& entry = entries[i];
            if (entry.last_access != 0) {
                bool is_hot = i < options.hot_candidates;
                expected.emplace(entry.key, ExpectedEntry{entry.value, is_hot});
            }
        }

        // Iterate over all cache entries and verify data integrity and count.
        size_t total_in_cache = 0;
        size_t hot_in_cache = 0;
        size_t cold_in_cache = 0;
        cache.for_each(
            [&](std::span<const uint8_t> key, std::span<const uint8_t> value)
            {
                Blob key_blob(key.begin(), key.end());
                auto it = expected.find(key_blob);

                // Every cache entry should be in our expected map.
                CHECK_MESSAGE(it != expected.end(), "Cache contains unexpected key");
                if (it != expected.end()) {
                    // Verify value matches.
                    Blob value_blob(value.begin(), value.end());
                    CHECK(value_blob == it->second.value);

                    total_in_cache += 1;
                    hot_in_cache += it->second.is_hot ? 1 : 0;
                    cold_in_cache += it->second.is_hot ? 0 : 1;
                }
            }
        );

        if (strict) {
            // Single-threaded: verify that exactly the N most recently accessed entries are in cache.
            LMDBCache::Stats stats = cache.stats();

            std::vector<CacheEntry> sorted_entries = entries;
            std::sort(
                sorted_entries.begin(),
                sorted_entries.end(),
                [](const CacheEntry& a, const CacheEntry& b)
                {
                    return a.last_access > b.last_access;
                }
            );

            // Check that cache contains exactly the expected entries.
            std::set<Blob> expected_keys;
            for (size_t i = 0; i < total_in_cache; ++i)
                expected_keys.emplace(sorted_entries[i].key);

            cache.for_each(
                [&](std::span<const uint8_t> key, std::span<const uint8_t> value)
                {
                    SGL_UNUSED(value);
                    Blob key_blob(key.begin(), key.end());
                    CHECK_MESSAGE(
                        expected_keys.count(key_blob) > 0,
                        "Cache contains entry that should have been evicted"
                    );
                }
            );
        } else {
            // Multi-threaded: verify LRU heuristic - hot entries should have higher cache presence.
            // We cannot guarantee strict LRU ordering due to timestamp race conditions,
            // but we can verify statistical properties that should hold for a working LRU.

            // Hot entries should have a higher cache presence rate than cold entries.
            // Since hot entries are accessed 70% of the time, they should be much more likely
            // to remain in the cache. We use a conservative threshold to avoid flaky tests.
            size_t hot_total = options.hot_candidates;
            size_t cold_total = options.candidate_count - options.hot_candidates;
            if (hot_total > 0 && cold_total > 0) {
                double hot_rate = static_cast<double>(hot_in_cache) / hot_total;
                double cold_rate = static_cast<double>(cold_in_cache) / cold_total;
                if (PRINT_DIAGNOSTICS) {
                    fmt::println(
                        "LRU heuristic: hot_rate={:.1f}% ({}/{}) cold_rate={:.1f}% ({}/{})",
                        hot_rate * 100,
                        hot_in_cache,
                        hot_total,
                        cold_rate * 100,
                        cold_in_cache,
                        cold_total
                    );
                }
                // Hot entries should have at least 1.5x the cache presence rate of cold entries.
                // This is a fairly conservative threshold that should always pass for a working LRU.
                CHECK_MESSAGE(
                    hot_rate >= cold_rate * 1.5,
                    "LRU heuristic failed: hot entries should have higher cache presence than cold entries"
                );
            }
        }
    }
};

TEST_CASE("stress-single-threaded")
{
    StressTest::Options options;
    options.path = testing::get_case_temp_directory() / "cache";
    StressTest test(options);
    RNG rng;

    size_t iterations = 100000;
    StressTest::RunStats run_stats = test.run(rng, iterations);

    test.verify(false);

    if (PRINT_DIAGNOSTICS) {
        print_stats(test.cache.stats());
        run_stats.print();
    }
}

TEST_CASE("stress-multi-threaded")
{
    StressTest::Options options;
    options.path = testing::get_case_temp_directory() / "cache";
    StressTest test(options);

    const size_t thread_count = 4;
    const size_t iterations_per_thread = 25000;

    std::vector<std::thread> threads;
    std::vector<StressTest::RunStats> thread_run_stats(thread_count);

    for (size_t i = 0; i < thread_count; ++i)
        threads.emplace_back(
            [&, i]()
            {
                RNG rng(0xdeadbeef + static_cast<uint32_t>(i) * 0x9e3779b9u);
                thread_run_stats[i] = test.run(rng, iterations_per_thread);
            }
        );
    for (auto& thread : threads)
        thread.join();

    // Use relaxed verification for multi-threaded test (see verify() comments for rationale).
    test.verify(false);

    if (PRINT_DIAGNOSTICS) {
        print_stats(test.cache.stats());
        StressTest::RunStats run_stats = StressTest::RunStats::accumulate(thread_run_stats);
        run_stats.print();
    }
}

TEST_CASE("transaction_owned_readers")
{
    LMDBCache cache(testing::get_case_temp_directory() / "cache");
    Blob key{1}, value{2, 3};
    cache.set(key, value);
    // Nested reads need independent slots. Repeat more than LMDB's 126 slots
    // to also verify that completed transactions release them.
    for (size_t i = 0; i < 140; ++i) {
        CHECK(cache.get_readonly(
            key.data(),
            key.size(),
            [](const void*, size_t, void* user_data)
            {
                auto& cache = *static_cast<LMDBCache*>(user_data);
                Blob result;
                CHECK(cache.get_readonly(Blob{1}, result));
                CHECK(result == Blob{2, 3});
            },
            &cache
        ));
    }
}

TEST_CASE("path_alias_reuses_environment")
{
    auto root = testing::get_case_temp_directory();
    auto path = root / "cache";
    auto alias = root / "alias";
    LMDBCache cache(path);
    SUBCASE("junction")
    {
        REQUIRE(platform::create_junction(alias, path));
    }
#if SGL_WINDOWS
    SUBCASE("case")
    {
        alias = root / "CACHE";
    }
#endif
    Blob key{1}, value{2, 3};
    cache.set(key, value);
    const auto reserved_size = cache.usage().reserved_size;
    LMDBCache::Options incompatible_options;
    incompatible_options.max_size *= 2;
    CHECK_THROWS_WITH(LMDBCache(alias, incompatible_options), doctest::Contains("max_size"));
    incompatible_options = {};
    incompatible_options.nosync = false;
    CHECK_THROWS_WITH(LMDBCache(alias, incompatible_options), doctest::Contains("nosync"));
    // Closing an independently opened alias would clear this process's active
    // reader slots. Keep reading through the original environment afterwards.
    cache.for_each(
        [&](std::span<const uint8_t>, std::span<const uint8_t> data)
        {
            {
                LMDBCache other(alias);
                CHECK(other.usage().reserved_size == reserved_size);
                Blob result;
                CHECK(other.get_readonly(key, result));
                CHECK(result == value);
            }
            CHECK(Blob(data.begin(), data.end()) == value);
        }
    );
    Blob result;
    CHECK(cache.get_readonly(key, result));
    CHECK(result == value);
    if (alias == root / "alias")
        REQUIRE(platform::delete_junction(alias));
}

TEST_CASE("unicode_path")
{
    // LMDB expects UTF-8 paths on Windows.
    const auto path
        = testing::get_case_temp_directory() / std::filesystem::path(u8"\u00e9t\u00e9_\u65e5\u672c") / "cache";
    LMDBCache cache(path);
    Blob key{1}, value{2, 3}, result;
    cache.set(key, value);
    CHECK(cache.get_readonly(key, result));
    CHECK(result == value);
}

TEST_CASE("environment_options")
{
    auto path = testing::get_case_temp_directory() / "cache";
    LMDBCache::Options options;
    const char* option_name = nullptr;
    SUBCASE("max_size")
    {
        options.max_size *= 2;
        option_name = "max_size";
    }
    SUBCASE("nosync")
    {
        options.nosync = false;
        option_name = "nosync";
    }
    Blob key{1}, value{2, 3}, result;
    {
        LMDBCache cache(path);
        cache.set(key, value);
        CHECK_THROWS_WITH(LMDBCache(path, options), doctest::Contains(option_name));
        // Rejected opens must leave the live environment usable.
        LMDBCache other(path);
        CHECK(other.get_readonly(key, result));
        CHECK(result == value);
    }
    // Reopening with different options is allowed once all previous instances close.
    // This also detects leaked references from rejected opens.
    LMDBCache reopened(path, options);
    CHECK(reopened.usage().reserved_size == options.max_size);
    CHECK(reopened.get_readonly(key, result));
    CHECK(result == value);
}

TEST_SUITE_END();

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
