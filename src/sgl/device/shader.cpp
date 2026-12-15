// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "shader.h"

#include "sgl/device/device.h"
#include "sgl/device/compiler_target.h"
#include "sgl/device/helpers.h"
#include "sgl/device/reflection.h"
#include "sgl/device/kernel.h"
#include "sgl/device/print.h"
#include "sgl/device/slang_utils.h"
#include "sgl/device/pipeline.h"
#include "sgl/device/hot_reload.h"
#include "sgl/device/cache_writer.h"

#include "sgl/core/blocking_wait.h"
#include "sgl/core/type_utils.h"
#include "sgl/core/platform.h"
#include "sgl/core/string.h"
#include "sgl/core/crypto.h"
#include "sgl/core/timer.h"
#include "sgl/core/file_stream.h"

#include <slang.h>

#include <memory>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <random>
#include <regex>
#include <set>
#include <thread>
#include <vector>

namespace sgl {

static bool write_module_bytes_to_cache(
    const std::string& module_name,
    const std::filesystem::path& cache_path,
    const void* data,
    size_t data_size
)
{
    std::filesystem::path tmp_path = cache_path;
    std::random_device rd;
    uint64_t uid = rd();
    tmp_path.replace_extension(".slang-module-" + string::hexlify(&uid, sizeof(uid)));

    std::error_code ec;
    try {
        if (std::filesystem::exists(tmp_path, ec))
            return false;
        if (ec) {
            log_warn("Failed to query temporary slang module cache path \"{}\" ({})", tmp_path, ec.message());
            return false;
        }

        std::filesystem::create_directories(cache_path.parent_path(), ec);
        if (ec) {
            log_warn(
                "Failed to create directory \"{}\" for slang module cache ({})",
                cache_path.parent_path(),
                ec.message()
            );
            return false;
        }

        {
            FileStream stream(tmp_path, FileStream::Mode::write);
            if (data_size > 0)
                stream.write(data, data_size);
            stream.flush();
            stream.close();
        }

        std::filesystem::rename(tmp_path, cache_path, ec);
        if (ec) {
            log_warn("Failed to rename cached slang module \"{}\" to \"{}\" ({})", tmp_path, cache_path, ec.message());
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    } catch (const std::exception& e) {
        log_warn("Failed to write cached slang module \"{}\" to \"{}\" ({})", module_name, cache_path, e.what());
        std::filesystem::remove(tmp_path, ec);
        return false;
    }

    log_debug("Cached slang module \"{}\" to \"{}\"", module_name, cache_path);
    return true;
}

// ----------------------------------------------------------------------------
// TypeConformance
// ----------------------------------------------------------------------------

std::string TypeConformance::to_string() const
{
    return fmt::format(
        "TypeConformance(interface_name=\"{}\", type_name=\"{}\", id={})",
        interface_name,
        type_name,
        id
    );
}

// ----------------------------------------------------------------------------
// SpecializationArg
// ----------------------------------------------------------------------------

std::string SpecializationArg::to_string() const
{
    return fmt::format("SpecializationArg(kind={}, value=\"{}\")", kind, value);
}

// ----------------------------------------------------------------------------
// CompilerOptionEntries
// ----------------------------------------------------------------------------

/// Helper class for creating slang::CompilerOptionEntry entries.
class CompilerOptionEntries {
public:
    void add(slang::CompilerOptionName name, int value)
    {
        m_entries.push_back({
            .name = name,
            .value = {
                .kind = slang::CompilerOptionValueKind::Int,
                .int0 = value,
            },
        });
    }

    void add(slang::CompilerOptionName name, bool value)
    {
        m_entries.push_back({
            .name = name,
            .value = {
                .kind = slang::CompilerOptionValueKind::Int,
                .int0 = value ? 1 : 0,
            },
        });
    }

    void add(slang::CompilerOptionName name, std::string_view value)
    {
        m_entries.push_back({
            .name = name,
            .value = {
                .kind = slang::CompilerOptionValueKind::String,
                .string0 = std::string{value},
            },
        });
    }

    void add(slang::CompilerOptionName name, std::string_view value0, std::string_view value1)
    {
        m_entries.push_back({
            .name = name,
            .value = {
                .kind = slang::CompilerOptionValueKind::String,
                .string0 = std::string{value0},
                .string1 = std::string{value1},
            },
        });
    }

    void add_macro_define(std::string_view name, std::string_view value)
    {
        add(slang::CompilerOptionName::MacroDefine, name, value);
    }

    void add_include(const std::filesystem::path& path) { add(slang::CompilerOptionName::Include, path.string()); }

    void insert_cache_include(const std::filesystem::path& path, size_t index)
    {
        SGL_ASSERT(index <= m_entries.size());
        m_entries.insert(
            m_entries.begin() + index,
            {
                .name = slang::CompilerOptionName::Include,
                .value = {
                    .kind = slang::CompilerOptionValueKind::String,
                    .string0 = path.string(),
                },
            }
        );
    }

    std::vector<slang::CompilerOptionEntry> slang_entries() const
    {
        std::vector<slang::CompilerOptionEntry> result{m_entries.size()};
        for (size_t i = 0; i < m_entries.size(); ++i) {
            result[i].name = m_entries[i].name;
            result[i].value.kind = m_entries[i].value.kind;
            switch (m_entries[i].value.kind) {
            case slang::CompilerOptionValueKind::Int:
                result[i].value.intValue0 = m_entries[i].value.int0;
                result[i].value.intValue1 = m_entries[i].value.int1;
                break;
            case slang::CompilerOptionValueKind::String:
                result[i].value.stringValue0 = m_entries[i].value.string0.c_str();
                result[i].value.stringValue1 = m_entries[i].value.string1.c_str();
                break;
            }
        }
        return result;
    }

private:
    struct Entry {
        slang::CompilerOptionName name;
        struct {
            slang::CompilerOptionValueKind kind;
            int int0{0};
            int int1{0};
            std::string string0;
            std::string string1;
        } value;
    };

    std::vector<Entry> m_entries;
};

// ----------------------------------------------------------------------------
// SlangModulePrefetcher
// ----------------------------------------------------------------------------

/// Loads slang modules on a background thread for the device's default slang session (see Device::prefetch_module).
///
/// The worker is started by the first request and waits for further requests until prefetching ends. While
/// prefetching is possible, the worker is the only user of the Slang session and the device's Slang global session:
/// every function that reaches them calls SlangSession::_finish_prefetch() first. Nothing the worker calls may call
/// _finish_prefetch() itself, as the worker would then wait for itself.
class SlangModulePrefetcher {
public:
    explicit SlangModulePrefetcher(SlangSession& session)
        : m_session(session)
    {
    }

    ~SlangModulePrefetcher()
    {
        // The session ends prefetching before releasing the prefetcher. This is a safeguard.
        finish(/* discard= */ true);
    }

    SlangModulePrefetcher(const SlangModulePrefetcher&) = delete;
    SlangModulePrefetcher& operator=(const SlangModulePrefetcher&) = delete;

    /// Queue a module to load. Ignored with a warning once prefetching has ended.
    void enqueue(SlangModuleDesc desc)
    {
        std::unique_lock lock(m_mutex);

        if (!m_open) {
            bool warn = !m_warned_late;
            m_warned_late = true;
            lock.unlock();
            if (warn) {
                log_warn(
                    "Ignoring prefetch of slang module \"{}\": modules can only be prefetched before the device's "
                    "default session is first used (loading a module, linking a program, accessing the Slang "
                    "session, or creating another slang session).",
                    desc.module_name
                );
            }
            return;
        }

        m_queue.push_back(std::move(desc));
        if (!m_thread.joinable())
            m_thread = std::thread(&SlangModulePrefetcher::worker, this);
        m_cv.notify_one();
    }

    /// True while prefetch requests are accepted.
    bool is_open() const
    {
        std::lock_guard lock(m_mutex);
        return m_open;
    }

    /// True once prefetching has ended and the worker has finished.
    bool has_ended() const { return m_ended.load(std::memory_order_acquire); }

    /// End prefetching and wait for the worker to finish. With `discard`, queued requests are dropped.
    /// Cheap once prefetching has ended.
    void finish(bool discard)
    {
        if (has_ended())
            return;

        if (discard) {
            std::lock_guard lock(m_mutex);
            m_open = false;
            m_queue.clear();
        }

        // The worker needs the GIL now and then (reference counting of Python-owned objects, logging through Python
        // logger outputs), so do not hold it while waiting. If several threads get here, call_once lets one of them
        // end prefetching and blocks the others until it is done, also without holding the GIL.
        run_blocking_wait(
            [this]()
            {
                std::call_once(
                    m_end_once,
                    [this]()
                    {
                        finish_once();
                    }
                );
            }
        );
    }

private:
    void worker()
    {
        // Every program links the NVAPI module, so load it ahead as well. On failure, the first program link loads
        // it again and reports the error.
        try {
            m_session.load_nvapi_module();
        } catch (const std::exception& e) {
            log_debug("Prefetching the NVAPI module failed: {}", e.what());
        } catch (...) {
            log_debug("Prefetching the NVAPI module failed with an unknown exception");
        }

        while (true) {
            SlangModuleDesc desc;
            {
                // Wait for a request. Once prefetching has ended, finish the remaining requests (none if discarded).
                std::unique_lock lock(m_mutex);
                m_cv.wait(
                    lock,
                    [this]()
                    {
                        return !m_open || !m_queue.empty();
                    }
                );
                if (m_queue.empty())
                    return;
                desc = std::move(m_queue.front());
                m_queue.erase(m_queue.begin());
            }

            // Errors are reported by the later load, which repeats the work. The sgl module is released right away:
            // its Slang module stays loaded in the session, so loading it again is cheap.
            std::string module_name = desc.module_name;
            try {
                Timer timer;
                m_session.load_cached_module(std::move(desc));
                log_debug(
                    "Prefetched slang module \"{}\" in {}",
                    module_name,
                    string::format_duration(timer.elapsed_s())
                );
            } catch (const std::exception& e) {
                log_debug("Prefetching slang module \"{}\" failed: {}", module_name, e.what());
            } catch (...) {
                log_debug("Prefetching slang module \"{}\" failed with an unknown exception", module_name);
            }
        }
    }

    void finish_once()
    {
        std::thread worker;
        {
            std::lock_guard lock(m_mutex);
            m_open = false;
            worker = std::move(m_thread);
        }
        m_cv.notify_one();
        const bool worker_ran = worker.joinable();
        if (worker_ran)
            worker.join();

        m_ended.store(true, std::memory_order_release);

        // Hot reload is not thread-safe, so the worker did not report the modules it loaded. Do that now.
        Device* device = m_session.device();
        if (worker_ran && device->_hot_reload())
            device->_hot_reload()->_on_session_modules_changed(&m_session);
    }

    SlangSession& m_session;

    /// False while prefetching is possible or the worker may still run. Fast path of finish().
    std::atomic<bool> m_ended{false};
    /// Ending prefetching happens once, even if several threads use the session for the first time.
    std::once_flag m_end_once;

    /// Protects the members below, which are shared with the worker.
    mutable std::mutex m_mutex;
    /// Signals the worker about new requests and the end of prefetching.
    std::condition_variable m_cv;
    std::vector<SlangModuleDesc> m_queue;
    std::thread m_thread;
    /// Accepting prefetch requests. The worker exits once this is false and the queue is empty.
    bool m_open{true};
    /// Warn only once about prefetch requests that arrive too late.
    bool m_warned_late{false};
};

// ----------------------------------------------------------------------------
// SlangSession
// ----------------------------------------------------------------------------

/// Append slang diagnostics to a string if not null.
inline std::string append_diagnostics(std::string msg, ISlangBlob* diagnostics)
{
    if (diagnostics)
        msg += fmt::format("\n{}", static_cast<const char*>(diagnostics->getBufferPointer()));
    return msg;
}

/// Report slang diagnostics to log if not null.
inline void report_diagnostics(ISlangBlob* diagnostics)
{
    if (diagnostics)
        log_warn("Slang compiler warnings:\n{}", static_cast<const char*>(diagnostics->getBufferPointer()));
}

SlangSession::SlangSession(ref<Device> device, SlangSessionDesc desc)
    : m_device(std::move(device))
    , m_desc(std::move(desc))
{
}

void SlangSession::init()
{
    recreate_session();

    // Do not publish a session until all initialization has succeeded.
    if (m_device->_hot_reload())
        m_device->_hot_reload()->_register_slang_session(this);
}

void SlangSession::prefetch_module(std::string_view module_name)
{
    enqueue_prefetch(SlangModuleDesc{.module_name = std::string{module_name}});
}

void SlangSession::prefetch_module_from_source(
    std::string_view module_name,
    std::string_view source,
    std::optional<std::filesystem::path> path
)
{
    enqueue_prefetch(
        SlangModuleDesc{
            .module_name = std::string{module_name},
            .source = std::string{source},
            .path = std::move(path),
        }
    );
}

bool SlangSession::is_prefetching() const
{
    return m_prefetcher && m_prefetcher->is_open();
}

void SlangSession::_finish_prefetch() const
{
    if (m_prefetcher)
        m_prefetcher->finish(/* discard= */ false);
}

void SlangSession::_stop_prefetch()
{
    if (m_prefetcher)
        m_prefetcher->finish(/* discard= */ true);
}

void SlangSession::enable_prefetch()
{
    SGL_ASSERT(!m_prefetcher);
    m_prefetcher = std::make_unique<SlangModulePrefetcher>(*this);
}

void SlangSession::enqueue_prefetch(SlangModuleDesc desc)
{
    if (!m_prefetcher) {
        log_warn(
            "Ignoring prefetch of slang module \"{}\": only the device's default session supports prefetching.",
            desc.module_name
        );
        return;
    }
    m_prefetcher->enqueue(std::move(desc));
}

void SlangSession::load_nvapi_module()
{
    // Load the NVAPI declarations when available. Slang emits NVAPI calls without
    // including these declarations itself, so the module is linked to programs.
    // Loaded on first use, as most sessions never link a program that needs it.
    if (m_data->enable_nvapi && !m_nvapi_module) {
        m_nvapi_module = create_module(
            SlangModuleDesc{
                .module_name = "sgl/device/nvapi.slang",
            }
        );
        m_nvapi_module->break_strong_reference_to_session();
    }
}

SlangSession::~SlangSession()
{
    // The device stops prefetching when it is closed, before releasing the session. This is a safeguard.
    _stop_prefetch();

    // Ensure nvapi module gets released before destructor completes, to
    // avoid issues with list of registered modules getting corrupted
    // due to member variable destructor ordering.
    m_nvapi_module.reset();

    // Unregister with hot load reload system if enabled.
    if (m_device->_hot_reload())
        m_device->_hot_reload()->_unregister_slang_session(this);
}

slang::ISession* SlangSession::get_slang_session() const
{
    _finish_prefetch();
    return m_data->slang_session;
}

void SlangSession::recreate_session()
{
    SGL_CHECK_NOT_NULL(m_device);
    _finish_prefetch();

    SlangSessionBuild build;

    // Build everything first.
    create_session(build);
    for (auto module : m_registered_modules) {
        module->load(build);
    }
    for (auto program : m_registered_programs) {
        program->link(build);
    }

    // On success, store it all.
    m_data = build.session;
    for (auto module : m_registered_modules) {
        module->store_built_data(build);
    }
    for (auto program : m_registered_programs) {
        program->store_built_data(build);
    }

    // Update cache of loaded modules.
    update_module_cache_and_dependencies();
}

void SlangSession::create_session(SlangSessionBuild& build)
{
    SGL_CHECK_NOT_NULL(m_device);

    DeviceType device_type = m_device->type();

    CompilerOptionEntries session_options;
    CompilerOptionEntries target_options;

    const SlangCompilerOptions& options = m_desc.compiler_options;
    const auto target = resolve_compiler_target(*m_device, options);
    // Supply NVAPI declarations and DXC headers when enabled in the resolved D3D12 target.
    // Slang uses these for NVAPI SER and atomic operations across shader-model profiles.
    const bool enable_nvapi = SGL_HAS_NVAPI && device_type == DeviceType::d3d12
        && std::ranges::find(target.capabilities, "hlsl_nvapi") != target.capabilities.end();

    // Set matrix layout.
    if (options.matrix_layout == SlangMatrixLayout::row_major)
        session_options.add(slang::CompilerOptionName::MatrixLayoutRow, true);
    else if (options.matrix_layout == SlangMatrixLayout::column_major)
        session_options.add(slang::CompilerOptionName::MatrixLayoutColumn, true);

    // TODO: Globally disable warning E31010.
    // warning[E31010]: Link-time constant sized arrays are a work in progress feature, some aspects of the reflection
    // API may not work This is a workaround for an issue in the Slang compiler:
    session_options.add(slang::CompilerOptionName::DisableWarning, std::string_view("31010"));
    // TODO: Globally disable warning E30051.
    // This is a workaround for an issue in the Slang compiler:
    session_options.add(slang::CompilerOptionName::DisableWarning, std::string_view("30051"));
    // TODO: Globally disable warning E31106.
    // warning[E31106]: Parameter group type includes some members with types which cannot be included in the same
    // binding. These types will be moved into another parameter binding slot.
    session_options.add(slang::CompilerOptionName::DisableWarning, std::string_view("31106"));
    // TODO: Globally disable warning E31107.
    // warning[E31107]: This member cannot be included in the same binding as some other parts of this struct, and will
    // be moved into another parameter binding slot.
    session_options.add(slang::CompilerOptionName::DisableWarning, std::string_view("31107"));

    // Set warnings.
    for (const auto& warning : options.enable_warnings)
        session_options.add(slang::CompilerOptionName::EnableWarning, warning);
    for (const auto& warning : options.disable_warnings)
        session_options.add(slang::CompilerOptionName::DisableWarning, warning);
    for (const auto& warning : options.warnings_as_errors)
        session_options.add(slang::CompilerOptionName::WarningsAsErrors, warning);

    // Set diagnostic options.
    session_options.add(slang::CompilerOptionName::ReportDownstreamTime, options.report_downstream_time);
    session_options.add(slang::CompilerOptionName::ReportPerfBenchmark, options.report_perf_benchmark);
    session_options.add(slang::CompilerOptionName::SkipSPIRVValidation, options.skip_spirv_validation);

    // Set optimization and debug options.
    session_options.add(slang::CompilerOptionName::DebugInformation, int(options.debug_info));
    session_options.add(slang::CompilerOptionName::Optimization, int(options.optimization));

    // Set downstream arguments. Only DXC (D3D12) and NVRTC (CUDA) consume pass-through arguments.
    if (device_type == DeviceType::d3d12 || device_type == DeviceType::cuda) {
        const char* downstream_compiler = device_type == DeviceType::d3d12 ? "dxc" : "nvrtc";
        for (const auto& arg : target.downstream_args)
            session_options.add(slang::CompilerOptionName::DownstreamArgs, downstream_compiler, arg);
        for (const auto& arg : options.downstream_args)
            session_options.add(slang::CompilerOptionName::DownstreamArgs, downstream_compiler, arg);
    }

    // Set downstream argument for optix include path.
    if (device_type == DeviceType::cuda) {
        uint32_t optix_version = m_device->info().optix_version;
        if (optix_version > 0) {
            std::string version_tag = fmt::format("{}_{}", optix_version / 10000, (optix_version % 10000) / 100);
            auto optix_path = platform::runtime_directory() / "optix" / version_tag;
            session_options.add(slang::CompilerOptionName::DownstreamArgs, "nvrtc", "-I" + optix_path.string());
        }
    }

    // Set intermediate dump options.
    session_options.add(slang::CompilerOptionName::DumpIntermediates, options.dump_intermediates);
    session_options.add(slang::CompilerOptionName::DumpIntermediatePrefix, options.dump_intermediates_prefix);

    // Enable experimental features (required for neural module).
    if (options.enable_experimental_features)
        session_options.add(slang::CompilerOptionName::ExperimentalFeature, true);

    for (const auto& capability : target.capabilities) {
        target_options.add(
            slang::CompilerOptionName::Capability,
            int(m_device->global_session()->findCapability(capability.c_str()))
        );
    }

    // TODO: We enable loop inversion as it was the default in older versions of Slang,
    //       and leads to artifacts in one project using sgl.
    session_options.add(slang::CompilerOptionName::LoopInversion, true);

    // Only use up to date binary modules (required for caching to work properly).
    if (m_desc.cache_path)
        session_options.add(slang::CompilerOptionName::UseUpToDateBinaryModule, true);

    slang::SessionDesc session_desc{};

    auto data = make_ref<SlangSessionData>();

    // Set include paths.
    // Slang will search for files in the order they are specified.
    // Use provided include paths first, followed by default include paths.
    // Keep a copy of the include paths for local resolution of module names.
    data->include_paths = options.include_paths;
    if (m_desc.add_default_include_paths)
        data->include_paths.push_back(platform::runtime_directory() / "shaders");
    for (const auto& path : data->include_paths)
        session_options.add_include(path);

    // Set macro defines.
    for (const auto& define : options.defines)
        session_options.add_macro_define(define.first, define.second);

    // Select target profile.
    slang::TargetDesc target_desc;
    target_desc.format = SLANG_TARGET_UNKNOWN;
    if (target.profile)
        target_desc.profile = m_device->global_session()->findProfile(target.profile->c_str());

    // NVAPI headers consume these macros. Keep their deprecated compatibility meaning tied
    // to the actual D3D profile; other backends have no HLSL shader model.
    uint32_t shader_model_major = 0;
    uint32_t shader_model_minor = 0;
    if (device_type == DeviceType::d3d12 && target.profile) {
        static const std::regex pattern(R"(^[a-z]+_(\d+)_(\d+)$)");
        std::smatch match;
        if (std::regex_match(*target.profile, match, pattern)) {
            shader_model_major = uint32_t(std::stoul(match[1].str()));
            shader_model_minor = uint32_t(std::stoul(match[2].str()));
        }
    }
    session_options.add_macro_define("__SHADER_TARGET_MAJOR", fmt::format("{}", shader_model_major));
    session_options.add_macro_define("__SHADER_TARGET_MINOR", fmt::format("{}", shader_model_minor));

    // Set floating point mode.
    target_desc.floatingPointMode = static_cast<::SlangFloatingPointMode>(options.floating_point_mode);
    target_options.add(slang::CompilerOptionName::FloatingPointMode, int(options.floating_point_mode));

    // Force GLSL scalar buffer layout.
    target_desc.forceGLSLScalarBufferLayout = true;
    target_options.add(slang::CompilerOptionName::GLSLForceScalarLayout, true);

    // Select target format based on device type.
    const char* target_define{nullptr};
    switch (device_type) {
    case DeviceType::d3d12:
        target_desc.format = SLANG_DXIL;
        target_define = "__TARGET_D3D12__";
        break;
    case DeviceType::vulkan:
        target_desc.format = SLANG_SPIRV;
        target_desc.flags |= SLANG_TARGET_FLAG_GENERATE_SPIRV_DIRECTLY;
        target_define = "__TARGET_VULKAN__";
        break;
    case DeviceType::metal:
        target_desc.format = SLANG_METAL_LIB;
        target_define = "__TARGET_METAL__";
        break;
    case DeviceType::wgpu:
        target_desc.format = SLANG_WGSL;
        target_define = "__TARGET_WGPU__";
        break;
    case DeviceType::cpu:
        target_desc.format = SLANG_SHADER_HOST_CALLABLE;
        target_define = "__TARGET_CPU__";
        break;
    case DeviceType::cuda:
        target_desc.format = SLANG_PTX;
        target_define = "__TARGET_CUDA__";
        break;
    default:
        SGL_THROW("Unsupported device type for shader compilation: {}.", static_cast<uint32_t>(device_type));
    }
    SGL_ASSERT(target_define);

    // Add target define.
    session_options.add_macro_define(target_define, "1");

    // Add NVAPI defines.
    session_options.add_macro_define("SGL_ENABLE_NVAPI", enable_nvapi ? "1" : "0");
    if (enable_nvapi) {
        session_options.add_macro_define("NV_SHADER_EXTN_SLOT", "u999");
        auto include_arg = fmt::format("-I{}", (platform::runtime_directory() / "shaders/nvapi").string());
        session_options.add(slang::CompilerOptionName::DownstreamArgs, "dxc", include_arg);
    }

    // Add device print enable flag.
    session_options.add_macro_define("SGL_ENABLE_PRINT", m_device->desc().enable_print ? "1" : "0");

    auto slang_target_option_entries = target_options.slang_entries();
    target_desc.compilerOptionEntries = slang_target_option_entries.data();
    target_desc.compilerOptionEntryCount = narrow_cast<uint32_t>(slang_target_option_entries.size());

    session_desc.targets = &target_desc;
    session_desc.targetCount = 1;

    auto slang_session_option_entries = session_options.slang_entries();
    session_desc.compilerOptionEntries = slang_session_option_entries.data();
    session_desc.compilerOptionEntryCount = narrow_cast<uint32_t>(slang_session_option_entries.size());

    // Use the session descriptor to generate a hash that uniquely identifies the session.
    Slang::ComPtr<ISlangBlob> session_digest;
    SLANG_CALL(m_device->global_session()->getSessionDescDigest(&session_desc, session_digest.writeRef()));
    data->uid = string::hexlify(session_digest->getBufferPointer(), session_digest->getBufferSize());
    data->enable_nvapi = enable_nvapi;

    // Setup session cache.
    // The session cache relies on Slang's ability to serialize shader modules.
    // We use the session digest to create a unique cache directory for the session.
    // When loading a shader module, we store a serialized version ('.slang-module' file) to the cache.
    // Next time the module is loaded, Slang can detect the cached file and load it directly.
    // Cached modules are stored in a directory structure that mirrors the include paths.
    if (m_desc.cache_path) {
        data->cache_enabled = true;
        data->cache_path = *m_desc.cache_path;
        SGL_CHECK(data->cache_path.is_absolute(), "Cache path must be an absolute path");
        data->cache_path /= data->uid;
        data->cache_include_paths.resize(data->include_paths.size());
        for (size_t i = 0; i < data->include_paths.size(); ++i) {
            data->cache_include_paths[i] = data->cache_path / fmt::format("{}", i);
            std::filesystem::create_directories(data->cache_include_paths[i]);
            session_options.insert_cache_include(data->cache_include_paths[i], i);
        }

        // Update session descriptor with the patched include paths.
        slang_session_option_entries = session_options.slang_entries();
        session_desc.compilerOptionEntries = slang_session_option_entries.data();
        session_desc.compilerOptionEntryCount = narrow_cast<uint32_t>(slang_session_option_entries.size());
    }

    SLANG_CALL(m_device->global_session()->createSession(session_desc, data->slang_session.writeRef()));

    // Store session.
    build.session = std::move(data);
}

ref<SlangModule> SlangSession::create_module(SlangModuleDesc desc)
{
    ref<SlangModule> module = make_ref<SlangModule>(ref(this), std::move(desc));

    // Setup build info with just this session in and load/store the module.
    SlangSessionBuild build;
    build.session = m_data;
    module->load(build);
    module->store_built_data(build);

    // Update cache of loaded modules.
    update_module_cache_and_dependencies();

    return module;
}

ref<SlangModule> SlangSession::load_cached_module(SlangModuleDesc desc)
{
    // Slang already returns its existing module for a name loaded before (and rejects different source),
    // so a second wrapper would only add overhead: registration, hot reload bookkeeping and its own layout.
    if (auto it = m_loaded_modules.find(desc.module_name); it != m_loaded_modules.end()) {
        const SlangModuleDesc& existing = it->second->desc();
        if (existing.source == desc.source && existing.path == desc.path)
            return ref(it->second);
    }

    std::string module_name = desc.module_name;
    ref<SlangModule> module = create_module(std::move(desc));
    m_loaded_modules.insert_or_assign(std::move(module_name), module.get());
    return module;
}

ref<SlangModule> SlangSession::load_module(std::string_view module_name)
{
    _finish_prefetch();
    SlangModuleDesc desc;
    desc.module_name = module_name;
    return load_cached_module(std::move(desc));
}

ref<SlangModule> SlangSession::load_module_from_source(
    std::string_view module_name,
    std::string_view source,
    std::optional<std::filesystem::path> path
)
{
    _finish_prefetch();
    SlangModuleDesc desc;
    desc.module_name = module_name;
    desc.source = source;
    desc.path = std::move(path);
    return load_cached_module(std::move(desc));
}

ref<SlangModule> SlangSession::compose_modules(
    std::string_view name,
    std::vector<ref<SlangModule>> modules,
    std::span<const TypeConformance> type_conformances
)
{
    _finish_prefetch();
    // Validate all modules belong to this session
    for (const auto& module : modules) {
        SGL_CHECK(module != nullptr, "Modules must not be null.");
        SGL_CHECK(module->session() == this, "Module \"{}\" belongs to a different session.", module->name());
    }

    SlangModuleDesc desc;
    desc.module_name = name;
    desc.source_modules = std::move(modules);
    desc.type_conformances = std::vector<TypeConformance>{type_conformances.begin(), type_conformances.end()};
    return create_module(std::move(desc));
}

ref<ShaderProgram> SlangSession::link_program(
    std::vector<ref<SlangModule>> modules,
    std::vector<ref<SlangEntryPoint>> entry_points,
    std::optional<SlangLinkOptions> link_options
)
{
    _finish_prefetch();
    for (const auto& module : modules) {
        SGL_CHECK(module != nullptr, "Modules must not be null.");
        SGL_CHECK(module->session() == this, "Module \"{}\" belongs to a different session.", module->name());
    }
    for (const auto& entry_point : entry_points) {
        SGL_CHECK(entry_point != nullptr, "Entry points must not be null.");
        SGL_CHECK(
            entry_point->module()->session() == this,
            "Entry points \"{}\" belongs to a different session.",
            entry_point->name()
        );
    }

    // Link NVAPI module if available.
    load_nvapi_module();
    if (m_nvapi_module)
        modules.push_back(m_nvapi_module);

    // Generate label
    std::string label;
    for (const auto& entry_point : entry_points) {
        label += (label.empty() ? "" : ", ") + entry_point->module()->name() + ":" + entry_point->name();
    }

    ShaderProgramDesc desc{
        .modules = modules,
        .entry_points = entry_points,
        .link_options = link_options,
        .label = label,
    };

    auto program = make_ref<ShaderProgram>(ref(device()), ref(this), desc);

    // Setup build with this session and populate with all relevant
    // modules (and consequentially their entry points), then link and
    // store the program.
    SlangSessionBuild build;
    build.session = m_data;
    for (auto module : desc.modules) {
        module->populate_build_data(build);
    }
    if (link_options) {
        for (const auto& callable : link_options->independent_callables) {
            SGL_CHECK(callable && callable->module()->session() == this, "Expected a callable from this session.");
            callable->module()->populate_build_data(build);
        }
    }
    program->link(build);
    program->store_built_data(build);

    // Update cache of loaded modules, as it may have changed after program link.
    update_module_cache_and_dependencies();

    return program;
}

ref<ShaderProgram> SlangSession::load_program(
    std::string_view module_name,
    std::vector<std::string_view> entry_point_names,
    std::optional<std::string_view> additional_source,
    std::optional<SlangLinkOptions> link_options
)
{
    ref<SlangModule> module = load_module(module_name);
    std::vector<ref<SlangModule>> modules{module};
    // Keep source module identities stable across processes and independent of load order,
    // so Slang's entry point hashes can be used by the persistent shader cache.
    if (additional_source)
        modules.push_back(load_module_from_source(
            fmt::format("{}_additional_source_{}", module->name(), SHA1(*additional_source).hex_digest()),
            *additional_source
        ));
    std::vector<ref<SlangEntryPoint>> entry_points;
    for (const auto& entry_point_name : entry_point_names)
        entry_points.push_back(module->entry_point(entry_point_name));
    return link_program(std::move(modules), std::move(entry_points), link_options);
}

std::string SlangSession::load_source(std::string_view module_name)
{
    std::string resolved_name = m_data->resolve_module_name(module_name);

    for (const std::filesystem::path& include_path : m_data->include_paths) {
        std::filesystem::path full_path = include_path / resolved_name;
        if (std::filesystem::exists(full_path)) {
            FileStream stream(full_path, FileStream::Mode::read);
            std::string result;
            result.resize(stream.size());
            stream.read(result.data(), result.size());
            return result;
        }
    }
    SGL_THROW("Failed to load source for module \"{}\"", module_name);
}

void SlangSession::_register_program(ShaderProgram* program)
{
    SGL_ASSERT(m_registered_programs.count(program) == 0);
    m_registered_programs.insert(program);
}

void SlangSession::_unregister_program(ShaderProgram* program)
{
    SGL_ASSERT(m_registered_programs.count(program) == 1);
    m_registered_programs.erase(program);
}

void SlangSession::_register_module(SlangModule* module)
{
    SGL_ASSERT(
        std::find(m_registered_modules.begin(), m_registered_modules.end(), module) == m_registered_modules.end()
    );
    m_registered_modules.push_back(module);
}

void SlangSession::_unregister_module(SlangModule* module)
{
    auto existing = std::find(m_registered_modules.begin(), m_registered_modules.end(), module);
    SGL_ASSERT(existing != m_registered_modules.end());
    m_registered_modules.erase(existing);

    _forget_loaded_module(module);
}

void SlangSession::_forget_loaded_module(SlangModule* module)
{
    // Only drop the cache entry if it refers to this module and not a newer one loaded under the same name.
    if (auto it = m_loaded_modules.find(module->desc().module_name);
        it != m_loaded_modules.end() && it->second == module)
        m_loaded_modules.erase(it);
}

std::string SlangSession::to_string() const
{
    return fmt::format(
        "SlangSession(\n"
        "  device = {},\n"
        "  uid = {}\n"
        ")",
        m_device,
        m_data->uid
    );
}

void SlangSession::update_module_cache_and_dependencies()
{
    // Notify hot reload system of potentially changed modules,
    // thus potentially changed dependencies.
    // The prefetch worker does not report modules, as hot reload is not thread-safe (see
    // SlangModulePrefetcher::finish_once).
    if ((!m_prefetcher || m_prefetcher->has_ended()) && m_device->_hot_reload())
        m_device->_hot_reload()->_on_session_modules_changed(this);

    // Cache newly loaded modules if enabled.
    if (m_data->cache_enabled) {
        for (int i = 0; i < m_data->slang_session->getLoadedModuleCount(); ++i) {
            slang::IModule* slang_module = m_data->slang_session->getLoadedModule(i);
            if (m_data->loaded_modules.contains(slang_module))
                continue;
            write_module_to_cache(slang_module);
            m_data->loaded_modules.insert(slang_module);
        }
    }
}

void SlangSession::write_module_to_cache(slang::IModule* module)
{
    if (!module->getFilePath())
        return;

    std::filesystem::path path{module->getFilePath()};

    // Do not cache module if it was loaded from the cache.
    if (path.extension() == ".slang-module")
        return;

    // Check if target path is within the specified root path.
    auto is_sub_path = [](const std::filesystem::path root, const std::filesystem::path& target)
    {
        std::string relative = std::filesystem::relative(target, root).string();
        return relative.size() == 1 || (relative.size() > 1 && relative[0] != '.' && relative[1] != '.');
    };

    // Find the include path that contains the module.
    SGL_ASSERT(m_data->include_paths.size() == m_data->cache_include_paths.size());
    size_t include_index = size_t(-1);
    for (size_t i = 0; i < m_data->include_paths.size(); ++i) {
        if (is_sub_path(m_data->include_paths[i], path)) {
            include_index = i;
            break;
        }
    }
    if (include_index == size_t(-1))
        return;

    // Determine path of the cached module.
    std::filesystem::path relative = std::filesystem::relative(path, m_data->include_paths[include_index]);
    std::filesystem::path cache_path = m_data->cache_include_paths[include_index] / relative;
    cache_path.replace_extension(".slang-module");

    // Serialize module on the caller thread so the queued write owns plain bytes only.
    Slang::ComPtr<ISlangBlob> module_blob;
    if (!SLANG_SUCCEEDED(module->serialize(module_blob.writeRef())) || !module_blob) {
        log_warn("Failed to serialize cached slang module \"{}\"", module->getName());
        return;
    }

    std::string module_name = module->getName();

    if (CacheWriter* cache_writer = m_device->_cache_writer()) {
        struct WriteState {
            std::string module_name;
            std::filesystem::path cache_path;
            Slang::ComPtr<ISlangBlob> blob;
        };

        auto state = std::make_shared<WriteState>();
        state->module_name = std::move(module_name);
        state->cache_path = cache_path;
        state->blob = std::move(module_blob);
        const size_t byte_size = state->blob->getBufferSize();

        if (!cache_writer->enqueue(
                byte_size,
                [state]() mutable
                {
                    try {
                        write_module_bytes_to_cache(
                            state->module_name,
                            state->cache_path,
                            state->blob->getBufferPointer(),
                            state->blob->getBufferSize()
                        );
                    } catch (const std::exception& e) {
                        log_warn(
                            "Failed to write cached slang module \"{}\" to \"{}\": {}",
                            state->module_name,
                            state->cache_path,
                            e.what()
                        );
                    } catch (...) {
                        log_warn(
                            "Failed to write cached slang module \"{}\" to \"{}\": unknown exception",
                            state->module_name,
                            state->cache_path
                        );
                    }
                }
            )) {
            log_warn(
                "Failed to enqueue cache write for slang module \"{}\" to \"{}\".",
                state->module_name,
                state->cache_path
            );
        }
    } else {
        write_module_bytes_to_cache(
            module_name,
            cache_path,
            module_blob->getBufferPointer(),
            module_blob->getBufferSize()
        );
    }
}

std::string SlangSessionData::resolve_module_name(std::string_view module_name) const
{
    // Return if module name is an absolute file path.
    std::filesystem::path path = module_name;
    if (path.is_absolute())
        return path.string();

    // Return relative path if module name is a relative path within the include paths.
    for (const std::filesystem::path& include_path : include_paths) {
        std::filesystem::path full_path = include_path / path;
        if (std::filesystem::exists(full_path))
            return path.string();
    }

    // Assume we have a module name in the form "a.b.c" which we interpret as "a/b/c.slang".
    std::string str{module_name};
    std::replace(str.begin(), str.end(), '.', '/');
    str += ".slang";
    path = str;
    for (const std::filesystem::path& include_path : include_paths) {
        std::filesystem::path full_path = include_path / path;
        if (std::filesystem::exists(full_path))
            return path.string();
    }

    // Failed to resolve, return the module name as is.
    return std::string{module_name};
}

SlangModule::SlangModule(ref<SlangSession> session, const SlangModuleDesc& desc)
    : m_session(std::move(session))
    , m_desc(desc)
{
    for (const auto& mod : m_desc.source_modules)
        SGL_ASSERT(mod->session() == m_session.get());

    m_session->_register_module(this);
}

SlangModule::~SlangModule()
{
    m_cached_layout.reset();
    m_session->_unregister_module(this);
}

void SlangModule::break_strong_reference_to_session()
{
    // A module without a strong session reference must not be handed out to other callers of load_module.
    m_session->_forget_loaded_module(this);
    m_session.break_strong_reference();
}

void SlangModule::load(SlangSessionBuild& build_data) const
{
    // Idempotency guard: skip if already loaded in this build.
    if (build_data.modules.count(this))
        return;

    const SlangModuleDesc& desc = m_desc;
    const SlangSessionData* session_data = build_data.session.get();

    auto data = make_ref<SlangModuleData>(m_session->device(), session_data->slang_session);

    if (desc.is_composed()) {
        // Composed module: recursively load source modules, then create composite
        for (const auto& module : desc.source_modules) {
            module->load(build_data);
        }

        // Collect component types from source modules.
        // Use composite if present (for nested composed modules), otherwise slang_module.
        std::vector<slang::IComponentType*> components;
        for (const auto& module : desc.source_modules) {
            const SlangModuleData* source_data = build_data.modules[module.get()].get();
            components.push_back(source_data->component.get());
        }

        // Apply type conformances if specified
        std::vector<Slang::ComPtr<slang::ITypeConformance>> slang_type_conformances;
        if (!desc.type_conformances.empty()) {
            // First create the composite without type conformances to get a unified layout.
            // This allows type lookups to find types from any source module.
            Slang::ComPtr<slang::IComponentType> temp_composite;
            Slang::ComPtr<ISlangBlob> diagnostics;
            SGL_CATCH_INTERNAL_SLANG_ERROR(session_data->slang_session->createCompositeComponentType(
                components.data(),
                components.size(),
                temp_composite.writeRef(),
                diagnostics.writeRef()
            ));
            report_diagnostics(diagnostics);
            SGL_CHECK(temp_composite, "Failed to create temporary composite for type lookup");

            // Use the composite's layout for type lookups.
            slang::ProgramLayout* layout = nullptr;
            SGL_CATCH_INTERNAL_SLANG_ERROR(layout = temp_composite->getLayout());
            SGL_CHECK(layout, "Cannot apply type conformances: composite has no layout");

            for (const TypeConformance& c : desc.type_conformances) {
                slang::TypeReflection* interface_type = layout->findTypeByName(c.interface_name.c_str());
                SGL_CHECK(interface_type, "Interface type \"{}\" not found", c.interface_name);
                slang::TypeReflection* type = layout->findTypeByName(c.type_name.c_str());
                SGL_CHECK(type, "Type \"{}\" not found", c.type_name);

                Slang::ComPtr<slang::ITypeConformance> type_conformance;
                SGL_CATCH_INTERNAL_SLANG_ERROR(session_data->slang_session->createTypeConformanceComponentType(
                    type,
                    interface_type,
                    type_conformance.writeRef(),
                    c.id,
                    diagnostics.writeRef()
                ));
                report_diagnostics(diagnostics);
                SGL_CHECK(
                    type_conformance,
                    "Failed to create type conformance for interface \"{}\" and type \"{}\"",
                    c.interface_name,
                    c.type_name
                );
                slang_type_conformances.push_back(type_conformance);
                components.push_back(type_conformance.get());
            }
        }

        // Create composite component type
        Slang::ComPtr<slang::IComponentType> composite;
        Slang::ComPtr<ISlangBlob> diagnostics;
        SGL_CATCH_INTERNAL_SLANG_ERROR(session_data->slang_session->createCompositeComponentType(
            components.data(),
            components.size(),
            composite.writeRef(),
            diagnostics.writeRef()
        ));
        report_diagnostics(diagnostics);
        SGL_CHECK(composite, "Failed to create composite component type for composed module");

        // Store composed module info.
        data->component = std::move(composite);
        data->name = desc.module_name;
    } else {
        // Regular module: load from file or source
        Timer timer;
        Slang::ComPtr<ISlangBlob> diagnostics;
        slang::IModule* slang_module;

        // Load module either from resolved name or source depending on whether source specified
        if (!desc.source.has_value()) {
            std::string resolved_name = session_data->resolve_module_name(desc.module_name);
            SGL_CATCH_INTERNAL_SLANG_ERROR(
                slang_module = session_data->slang_session->loadModule(resolved_name.c_str(), diagnostics.writeRef());
            );
            if (!slang_module) {
                std::string msg = append_diagnostics(
                    fmt::format("Failed to load slang module \"{}\"", desc.module_name),
                    diagnostics
                );
                throw SlangCompileError(msg);
            }
        } else {
            // Without a path, Slang keys source identity by its contents.
            // Distinguish identical source loaded under different module names to avoid
            // an internal dictionary collision (covered by test_load_module_from_source_dedup).
            std::string source_str = fmt::format("// {}\n{}", desc.module_name, desc.source.value());

            SGL_CATCH_INTERNAL_SLANG_ERROR(
                slang_module = session_data->slang_session->loadModuleFromSourceString(
                    std::string{desc.module_name}.c_str(),
                    desc.path ? desc.path->string().c_str() : nullptr,
                    source_str.c_str(),
                    diagnostics.writeRef()
                )
            );
            if (!slang_module) {
                std::string msg = append_diagnostics(
                    fmt::format("Failed to load slang module \"{}\" from source", desc.module_name),
                    diagnostics
                );
                throw SlangCompileError(msg);
            }
        }

        report_diagnostics(diagnostics);
        log_debug("Loading slang module \"{}\" took {}", desc.module_name, string::format_duration(timer.elapsed_s()));

        // Store initialized module info.
        data->slang_module = slang_module;
        data->component = slang_module;
        data->name = slang_module->getName();
        data->path = slang_module->getFilePath() ? slang_module->getFilePath() : "";
    }

    // Output the built module.
    build_data.modules[this] = std::move(data);

    // Build all registered entry points (only for non-composed modules).
    if (!desc.is_composed()) {
        for (auto entry_point : m_registered_entry_points) {
            entry_point->init(build_data);
        }
    }
}

void SlangModule::store_built_data(SlangSessionBuild& build_data)
{
    m_data = build_data.modules[this];
    for (auto ep : m_registered_entry_points)
        ep->store_built_data(build_data);
    // Invalidate cached layout
    m_cached_layout.reset();
}

void SlangModule::populate_build_data(SlangSessionBuild& build_data) const
{
    build_data.modules[this] = m_data;
    for (const auto& module : m_desc.source_modules)
        module->populate_build_data(build_data);
    for (auto ep : m_registered_entry_points)
        ep->populate_build_data(build_data);
}

ref<const ProgramLayout> SlangModule::layout() const
{
    if (m_cached_layout)
        return m_cached_layout;

    slang::ProgramLayout* layout = nullptr;
    SGL_CATCH_INTERNAL_SLANG_ERROR(layout = m_data->component->getLayout());

    SGL_CHECK(layout, "Slang module \"{}\" has no program layout.", name());
    m_cached_layout = detail::from_slang(m_data, layout);
    return m_cached_layout;
}

std::vector<ref<SlangEntryPoint>> SlangModule::entry_points() const
{
    std::vector<ref<SlangEntryPoint>> result;
    std::set<std::string> seen_names;

    if (is_composed()) {
        // Composed module: collect entry points from all source modules
        for (const auto& module : m_desc.source_modules) {
            for (const auto& ep : module->entry_points()) {
                if (seen_names.insert(std::string(ep->name())).second)
                    result.push_back(create_entry_point(ep->name()));
            }
        }
    } else {
        // Regular module: collect from primary module
        for (SlangInt32 i = 0; i < m_data->slang_module->getDefinedEntryPointCount(); ++i) {
            Slang::ComPtr<slang::IEntryPoint> slang_entry_point;
            SGL_CATCH_INTERNAL_SLANG_ERROR(
                m_data->slang_module->getDefinedEntryPoint(i, slang_entry_point.writeRef());
            );

            // Read the name from function reflection: computing the entry point's layout just to list
            // its name is expensive for large modules.
            slang::FunctionReflection* function;
            SGL_CATCH_INTERNAL_SLANG_ERROR(function = slang_entry_point->getFunctionReflection(););
            std::string name = function->getName();

            if (seen_names.insert(name).second)
                result.push_back(create_entry_point(name));
        }
    }

    return result;
}

ref<SlangEntryPoint>
SlangModule::entry_point(std::string_view name, std::span<const TypeConformance> type_conformances) const
{
    return create_entry_point(name, type_conformances);
}

bool SlangModule::has_entry_point(std::string_view name) const
{
    if (is_composed()) {
        // Search source modules
        for (const auto& module : m_desc.source_modules) {
            if (module->has_entry_point(name))
                return true;
        }
        return false;
    } else {
        // Regular module
        for (const auto& ep : entry_points()) {
            if (ep->name() == name)
                return true;
        }
    }
    return false;
}

ref<SlangEntryPoint>
SlangModule::create_entry_point(std::string_view name, std::span<const TypeConformance> type_conformances) const
{
    SlangEntryPointDesc desc;
    desc.name = name;
    desc.type_conformances.assign(type_conformances.begin(), type_conformances.end());

    // Build a full context with all module data.
    SlangSessionBuild build;
    build.session = session()->_data();
    populate_build_data(build);

    if (is_composed()) {
        // Search source modules for the entry point
        for (const auto& module : m_desc.source_modules) {
            if (module->has_entry_point(name)) {
                // Resolve to the actual defining (non-composed) module.
                // module may itself be composed, so follow the chain.
                ref<SlangModule> defining_mod = module;
                while (defining_mod->is_composed()) {
                    bool found = false;
                    for (const auto& inner_mod : defining_mod->desc().source_modules) {
                        if (inner_mod->has_entry_point(name)) {
                            defining_mod = inner_mod;
                            found = true;
                            break;
                        }
                    }
                    SGL_CHECK(found, "Entry point \"{}\" not found in nested composed module", name);
                }

                // Use the defining module for both construction and type lookups.
                desc.type_lookup_module = ref(const_cast<SlangModule*>(defining_mod.get()));
                auto ep = make_ref<SlangEntryPoint>(ref(const_cast<SlangModule*>(defining_mod.get())), desc);
                ep->init(build);
                ep->store_built_data(build);
                return ep;
            }
        }
        SGL_THROW("Entry point \"{}\" not found in composed module", name);
    }

    // Regular module: search primary module
    Slang::ComPtr<slang::IEntryPoint> slang_ep;
    m_data->slang_module->findEntryPointByName(std::string{name}.c_str(), slang_ep.writeRef());
    if (slang_ep) {
        // For regular modules, type_lookup_module is the same as the defining module
        desc.type_lookup_module = ref(const_cast<SlangModule*>(this));
        auto ep = make_ref<SlangEntryPoint>(ref(const_cast<SlangModule*>(this)), desc);
        ep->init(build);
        ep->store_built_data(build);
        return ep;
    }

    SGL_THROW("Entry point \"{}\" not found in module", name);
}

ref<const DeclReflection> SlangModule::module_decl() const
{
    SGL_CHECK(!is_composed(), "module_decl() is not supported for composed modules (no single module to reflect)");
    return detail::from_slang(m_data, m_data->slang_module->getModuleReflection());
}

slang::IComponentType* SlangModule::slang_component_type() const
{
    return m_data->component.get();
}

void SlangModule::_register_entry_point(SlangEntryPoint* entry_point) const
{
    m_registered_entry_points.insert(entry_point);
}

void SlangModule::_unregister_entry_point(SlangEntryPoint* entry_point) const
{
    m_registered_entry_points.erase(entry_point);
}

std::string SlangModule::to_string() const
{
    if (is_composed()) {
        std::vector<std::string> source_names;
        for (const auto& mod : m_desc.source_modules)
            source_names.push_back(mod->name());

        return fmt::format(
            "SlangModule(\n"
            "  name = {},\n"
            "  source_modules = [{}],\n"
            "  entry_points = {}\n"
            ")",
            m_data->name,
            fmt::join(source_names, ", "),
            string::indent(string::list_to_string(entry_points()))
        );
    } else {
        return fmt::format(
            "SlangModule(\n"
            "  name = {},\n"
            "  path = {},\n"
            "  entry_points = {}\n"
            ")",
            m_data->name,
            m_data->path,
            string::indent(string::list_to_string(entry_points()))
        );
    }
}


SlangEntryPoint::SlangEntryPoint(ref<SlangModule> module, const SlangEntryPointDesc& desc)
    : m_module(module)
    , m_desc(desc)
{
    m_module->_register_entry_point(this);
}

SlangEntryPoint::~SlangEntryPoint()
{
    m_module->_unregister_entry_point(this);
}

void SlangEntryPoint::init(SlangSessionBuild& build_data) const
{
    const SlangEntryPointDesc& desc = m_desc;

    SlangModuleData* module_data = build_data.modules[m_module.get()];
    slang::IModule* slang_module = module_data->slang_module;

    auto data = make_ref<SlangEntryPointData>(m_module->session()->device(), build_data.session->slang_session);

    if (desc.type_conformances.size() == 0) {

        // Simple case with no type conformances simply finds the entry point from its module.
        Slang::ComPtr<slang::IEntryPoint> slang_entry_point;
        SGL_CATCH_INTERNAL_SLANG_ERROR(
            slang_module->findEntryPointByName(desc.name.c_str(), slang_entry_point.writeRef());
        );
        if (!slang_entry_point)
            SGL_THROW("Entry point \"{}\" not found", desc.name);
        data->component = std::move(slang_entry_point);

    } else {

        // Find the input entry point
        Slang::ComPtr<slang::IEntryPoint> slang_entry_point;
        SGL_CATCH_INTERNAL_SLANG_ERROR(
            slang_module->findEntryPointByName(desc.name.c_str(), slang_entry_point.writeRef());
        );
        if (!slang_entry_point)
            SGL_THROW("Entry point \"{}\" not found", desc.name);

        // Validate type conformance entries.
        {
            std::set<std::pair<std::string_view, std::string_view>> type_conformance_set;
            std::multimap<std::string_view, int32_t> type_conformance_ids;
            for (const TypeConformance& c : desc.type_conformances) {
                // Check for duplicate type conformance entries (interface/type pair).
                if (type_conformance_set.contains({c.interface_name, c.type_name}))
                    SGL_THROW(
                        "Duplicate type conformance entry for interface type \"{}\" and type \"{}\"",
                        c.interface_name,
                        c.type_name
                    );
                type_conformance_set.insert({c.interface_name, c.type_name});
                // Check for duplicate ids within same interface type.
                if (c.id >= 0) {
                    auto range = type_conformance_ids.equal_range(c.interface_name);
                    if (std::any_of(
                            range.first,
                            range.second,
                            [&c](const auto& pair)
                            {
                                return pair.second == c.id;
                            }
                        ))
                        SGL_THROW("Duplicate type id {} for interface type \"{}\"", c.id, c.interface_name);
                    type_conformance_ids.insert({c.interface_name, c.id});
                }
            }
        }

        std::vector<Slang::ComPtr<slang::ITypeConformance>> slang_type_conformances(desc.type_conformances.size());
        std::vector<slang::IComponentType*> slang_component_types(desc.type_conformances.size() + 1);

        // Get layout for type lookups from the type_lookup_module (composed module if available).
        SlangModuleData* lookup_data = build_data.modules[m_desc.type_lookup_module].get();
        slang::ProgramLayout* layout;
        SGL_CATCH_INTERNAL_SLANG_ERROR(layout = lookup_data->component->getLayout());

        // Create a slang type conformance component for each type conformance entry.
        for (size_t i = 0; i < desc.type_conformances.size(); ++i) {
            const TypeConformance& c = desc.type_conformances[i];
            slang::TypeReflection* interface_type = layout->findTypeByName(c.interface_name.c_str());
            SGL_CHECK(interface_type, "Interface type \"{}\" not found", c.interface_name);
            slang::TypeReflection* type = layout->findTypeByName(c.type_name.c_str());
            SGL_CHECK(type, "Type \"{}\" not found", c.type_name);
            Slang::ComPtr<ISlangBlob> diagnostics;
            SGL_CATCH_INTERNAL_SLANG_ERROR(build_data.session->slang_session->createTypeConformanceComponentType(
                type,
                interface_type,
                slang_type_conformances[i].writeRef(),
                c.id,
                diagnostics.writeRef()
            ));
            report_diagnostics(diagnostics);
            SGL_CHECK(
                slang_type_conformances[i],
                "Failed to create type conformance for interface \"{}\" and type \"{}\"",
                c.interface_name,
                c.type_name
            );
            slang_component_types[i] = slang_type_conformances[i].get();
        }

        // Create a new composite component type containing all the type conformances and the original entrypoint.
        slang_component_types[desc.type_conformances.size()] = slang_entry_point.get();
        Slang::ComPtr<slang::IComponentType> new_entry_point;
        Slang::ComPtr<ISlangBlob> diagnostics;
        SGL_CATCH_INTERNAL_SLANG_ERROR(build_data.session->slang_session->createCompositeComponentType(
            slang_component_types.data(),
            narrow_cast<SlangInt>(slang_component_types.size()),
            new_entry_point.writeRef(),
            diagnostics.writeRef()
        ));
        report_diagnostics(diagnostics);
        SGL_CHECK(new_entry_point, "Failed to create composite component type for new entry point");

        data->component = std::move(new_entry_point);
    }

    // If we have specialization arguments, specialize the entry point.
    if (!desc.specialization_args.empty()) {
        // Get layout for type lookups from the type_lookup_module (composed module if available).
        SlangModuleData* lookup_data = build_data.modules[m_desc.type_lookup_module].get();
        slang::ProgramLayout* layout;
        SGL_CATCH_INTERNAL_SLANG_ERROR(layout = lookup_data->component->getLayout());

        // Build the slang specialization args from our descriptors.
        std::vector<slang::SpecializationArg> slang_spec_args;
        slang_spec_args.reserve(desc.specialization_args.size());

        for (const SpecializationArg& arg : desc.specialization_args) {
            slang::SpecializationArg slang_arg;
            switch (arg.kind) {
            case SpecializationArgKind::type: {
                slang::TypeReflection* type = layout->findTypeByName(arg.value.c_str());
                SGL_CHECK(type, "Specialization type \"{}\" not found", arg.value);
                slang_arg = slang::SpecializationArg::fromType(type);
                break;
            }
            case SpecializationArgKind::expr:
                slang_arg = slang::SpecializationArg::fromExpr(arg.value.c_str());
                break;
            case SpecializationArgKind::unknown:
                SGL_THROW("Invalid specialization argument: kind is 'unknown'");
            }
            slang_spec_args.push_back(slang_arg);
        }

        // Specialize the entry point.
        Slang::ComPtr<slang::IComponentType> specialized_entry_point;
        Slang::ComPtr<ISlangBlob> diagnostics;
        SlangResult result;
        SGL_CATCH_INTERNAL_SLANG_ERROR(
            result = data->component->specialize(
                slang_spec_args.data(),
                narrow_cast<SlangInt>(slang_spec_args.size()),
                specialized_entry_point.writeRef(),
                diagnostics.writeRef()
            )
        );
        report_diagnostics(diagnostics);
        SGL_CHECK(SLANG_SUCCEEDED(result), "Failed to specialize generic entry point \"{}\"", desc.name);
        SGL_CHECK(specialized_entry_point, "Failed to specialize generic entry point \"{}\"", desc.name);

        data->component = std::move(specialized_entry_point);
    }

    // Expose the entry point under its new name, if it was renamed.
    if (!desc.new_name.empty()) {
        Slang::ComPtr<slang::IComponentType> renamed_entry_point;
        SLANG_CALL(data->component->renameEntryPoint(desc.new_name.c_str(), renamed_entry_point.writeRef()));
        data->component = std::move(renamed_entry_point);
        data->name = desc.new_name;
    } else {
        data->name = desc.name;
    }

    // Output the built entry point.
    build_data.entry_points[this] = data;
}

void SlangEntryPoint::store_built_data(SlangSessionBuild& build_data)
{
    m_data = build_data.entry_points[this];
}

void SlangEntryPoint::populate_build_data(SlangSessionBuild& build_data)
{
    build_data.entry_points[this] = m_data;
}

SlangSessionBuild SlangEntryPoint::create_build_context() const
{
    SlangSessionBuild build_data;
    build_data.session = m_module->session()->_data();
    build_data.modules[m_module.get()] = m_module->_data();
    // Include the type lookup module if different from the defining module.
    if (m_desc.type_lookup_module.get() != m_module.get())
        build_data.modules[m_desc.type_lookup_module.get()] = m_desc.type_lookup_module->_data();
    return build_data;
}

ref<SlangEntryPoint> SlangEntryPoint::rename(const std::string& new_name)
{
    return with_name(new_name);
}

ref<SlangEntryPoint> SlangEntryPoint::with_name(const std::string& name) const
{
    // Keep the declared name for looking up the entry point; init() applies the new name, also on hot reload.
    SlangEntryPointDesc desc = m_desc;
    desc.new_name = name;
    auto ep = make_ref<SlangEntryPoint>(m_module, desc);

    auto build_data = create_build_context();
    ep->init(build_data);
    ep->store_built_data(build_data);

    return ep;
}

ref<SlangEntryPoint> SlangEntryPoint::specialize(std::span<const SpecializationArg> specialization_args) const
{
    SlangEntryPointDesc desc = m_desc;
    desc.specialization_args.assign(specialization_args.begin(), specialization_args.end());

    auto ep = make_ref<SlangEntryPoint>(m_module, desc);

    auto build_data = create_build_context();
    ep->init(build_data);
    ep->store_built_data(build_data);

    return ep;
}

ShaderStage SlangEntryPoint::stage() const
{
    return static_cast<ShaderStage>(slang_layout()->getStage());
}

ref<const EntryPointLayout> SlangEntryPoint::layout() const
{
    return detail::from_slang(m_data, slang_layout());
}

slang::EntryPointLayout* SlangEntryPoint::slang_layout() const
{
    if (!m_data->layout) {
        slang::ProgramLayout* program_layout;
        SGL_CATCH_INTERNAL_SLANG_ERROR(program_layout = m_data->component->getLayout(););
        SGL_CHECK(program_layout, "Entry point \"{}\" has no layout.", m_data->name);
        m_data->layout = program_layout->getEntryPointByIndex(0);
    }
    return m_data->layout;
}

std::string SlangEntryPoint::to_string() const
{
    return fmt::format("SlangEntryPoint(name=\"{}\", stage={})", m_data->name, stage());
}

ShaderProgram::ShaderProgram(ref<Device> device, ref<SlangSession> session, const ShaderProgramDesc& desc)
    : DeviceChild(std::move(device))
    , m_session(std::move(session))
    , m_desc(desc)
{
    m_session->_register_program(this);
}

ShaderProgram::~ShaderProgram()
{
    m_session->_unregister_program(this);
}

void ShaderProgram::link(SlangSessionBuild& build_data) const
{
    Device* device = m_device;
    const ShaderProgramDesc& desc = m_desc;
    slang::ISession* session = build_data.session->slang_session;

    Timer timer;

    // Collect the components of the main program.
    std::vector<slang::IComponentType*> component_types;
    {
        std::set<slang::IComponentType*> seen_components;

        auto add_component = [&](slang::IComponentType* comp)
        {
            if (seen_components.insert(comp).second)
                component_types.push_back(comp);
        };

        for (const auto& module : desc.modules) {
            // For composed modules, add the composite; for regular modules, add the slang_module
            const SlangModuleData* module_data = build_data.modules[module.get()];
            add_component(module_data->component.get());
        }

        for (const auto& entry_point : desc.entry_points) {
            const SlangEntryPointData* entry_point_data = build_data.entry_points[entry_point.get()];
            component_types.push_back(entry_point_data->component);
        }
    }

    auto compose = [&](std::span<slang::IComponentType*> components)
    {
        Slang::ComPtr<slang::IComponentType> composed_program;
        Slang::ComPtr<ISlangBlob> diagnostics;
        SGL_CATCH_INTERNAL_SLANG_ERROR(session->createCompositeComponentType(
            components.data(),
            components.size(),
            composed_program.writeRef(),
            diagnostics.writeRef()
        ));
        if (!composed_program) {
            std::string msg = append_diagnostics("Failed to compose program", diagnostics);
            throw SlangCompileError(msg);
        }
        report_diagnostics(diagnostics);
        return composed_program;
    };

    // Setup link options.
    CompilerOptionEntries link_option_entries;
    std::string downstream_args;
    if (desc.link_options) {
        const SlangLinkOptions& link_options = desc.link_options.value();

        if (link_options.floating_point_mode)
            link_option_entries.add(
                slang::CompilerOptionName::FloatingPointMode,
                int(*link_options.floating_point_mode)
            );
        if (link_options.debug_info)
            link_option_entries.add(slang::CompilerOptionName::DebugInformation, int(*link_options.debug_info));
        if (link_options.optimization)
            link_option_entries.add(slang::CompilerOptionName::Optimization, int(*link_options.optimization));
        if (link_options.downstream_args) {
            if (device->type() == DeviceType::d3d12) {
                for (const auto& arg : *link_options.downstream_args)
                    link_option_entries.add(slang::CompilerOptionName::DownstreamArgs, "dxc", arg);
            } else if (device->type() == DeviceType::cuda) {
                for (const auto& arg : *link_options.downstream_args)
                    link_option_entries.add(slang::CompilerOptionName::DownstreamArgs, "nvrtc", arg);
            }
        }
        if (link_options.dump_intermediates)
            link_option_entries.add(slang::CompilerOptionName::DumpIntermediates, *link_options.dump_intermediates);
        if (link_options.dump_intermediates_prefix)
            link_option_entries.add(
                slang::CompilerOptionName::DumpIntermediatePrefix,
                *link_options.dump_intermediates_prefix
            );
    }

    auto link_component = [&](slang::IComponentType* composed_program)
    {
        Slang::ComPtr<slang::IComponentType> linked_program;
        Slang::ComPtr<ISlangBlob> diagnostics;
        auto slang_link_option_entries = link_option_entries.slang_entries();
        SGL_CATCH_INTERNAL_SLANG_ERROR(composed_program->linkWithOptions(
            linked_program.writeRef(),
            narrow_cast<uint32_t>(slang_link_option_entries.size()),
            slang_link_option_entries.data(),
            diagnostics.writeRef()
        ));
        if (!linked_program) {
            std::string msg = append_diagnostics("Failed to link program", diagnostics);
            throw SlangCompileError(msg);
        }
        report_diagnostics(diagnostics);
        return linked_program;
    };

    auto linked_program = link_component(compose(component_types));
    std::vector<Slang::ComPtr<slang::IComponentType>> callables;
    std::vector<slang::IComponentType*> callable_ptrs;
    if (desc.link_options && !desc.link_options->independent_callables.empty()) {
        // Slang normally allocates the Vulkan bindless heap after the last parameter block.
        // A callable can have fewer blocks, but must address the same heap as its caller.
        if (device->type() == DeviceType::vulkan) {
            auto layout = linked_program->getLayout();
            SGL_CHECK_NOT_NULL(layout);
            SlangInt space = layout->getBindlessSpaceIndex();
            if (space >= 0)
                link_option_entries.add(slang::CompilerOptionName::BindlessSpaceIndex, narrow_cast<int>(space));
        }
        for (const auto& callable : desc.link_options->independent_callables) {
            slang::IComponentType* components[] = {
                build_data.modules.at(callable->module())->component.get(),
                build_data.entry_points.at(callable.get())->component.get(),
            };
            callables.push_back(link_component(compose(components)));
            callable_ptrs.push_back(callables.back().get());
        }
    }

    // Create shader program.
    Slang::ComPtr<rhi::IShaderProgram> rhi_shader_program;
    {
        rhi::ShaderProgramDesc rhi_desc{
            .slangGlobalScope = linked_program,
            .label = desc.label.empty() ? nullptr : desc.label.c_str(),
        };
        if (!callable_ptrs.empty()) {
            rhi_desc.linkingStyle = rhi::LinkingStyle::SingleProgramWithCallables;
            rhi_desc.slangEntryPoints = callable_ptrs.data();
            rhi_desc.slangEntryPointCount = narrow_cast<uint32_t>(callable_ptrs.size());
        }

        Slang::ComPtr<ISlangBlob> diagnostics;
        if (device->rhi_device()->createShaderProgram(rhi_desc, rhi_shader_program.writeRef(), diagnostics.writeRef())
            != SLANG_OK) {
            std::string msg = append_diagnostics("Failed to create shader program", diagnostics);
            SGL_THROW(msg);
        }
        report_diagnostics(diagnostics);
    }

    // Report link time.
    log_debug("Linking shader program \"{}\" took {}", desc.label, string::format_duration(timer.elapsed_s()));

    auto data = make_ref<ShaderProgramData>(device, session, linked_program);

    // Store program info.
    data->rhi_shader_program = rhi_shader_program;

    // Store resulting program.
    build_data.programs[this] = std::move(data);
}

void ShaderProgram::store_built_data(SlangSessionBuild& build_data)
{
    // Store built program data
    m_data = build_data.programs[this];

    // Notify all registered pipelines that this program has rebuilt.
    for (auto pipeline : m_registered_pipelines)
        pipeline->notify_program_reloaded();

    // Add all hashed strings from this program to debug printer.
    if (m_device->debug_printer()) {
        m_device->debug_printer()->add_hashed_strings(layout()->hashed_strings_map());
    }
}

void ShaderProgram::_register_pipeline(Pipeline* pipeline)
{
    m_registered_pipelines.insert(pipeline);
}

void ShaderProgram::_unregister_pipeline(Pipeline* pipeline)
{
    m_registered_pipelines.erase(pipeline);
}

std::string ShaderProgram::to_string() const
{
    return fmt::format(
        "ShaderProgram(\n"
        "  modules = {},\n"
        "  entry_points = {},\n"
        "  label = {}\n"
        ")",
        string::indent(string::list_to_string(m_desc.modules)),
        string::indent(string::list_to_string(m_desc.entry_points)),
        m_desc.label
    );
}

} // namespace sgl
