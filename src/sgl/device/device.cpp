// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "device.h"

#include "sgl/device/surface.h"
#include "sgl/device/resource.h"
#include "sgl/device/sampler.h"
#include "sgl/device/fence.h"
#include "sgl/device/query.h"
#include "sgl/device/input_layout.h"
#include "sgl/device/shader.h"
#include "sgl/device/compiler_target.h"
#include "sgl/device/shader_object.h"
#include "sgl/device/pipeline.h"
#include "sgl/device/kernel.h"
#include "sgl/device/raytracing.h"
#include "sgl/device/command.h"
#include "sgl/device/helpers.h"
#include "sgl/device/agility_sdk.h"
#include "sgl/device/cuda_utils.h"
#include "sgl/device/cuda_interop.h"
#include "sgl/device/print.h"
#include "sgl/device/blit.h"
#include "sgl/device/hot_reload.h"
#include "sgl/device/reflection.h"
#include "sgl/device/debug_logger.h"
#include "sgl/device/native_handle_traits.h"
#include "sgl/device/cache_writer.h"
#include "sgl/device/persistent_cache.h"

#include "sgl/core/file_system_watcher.h"
#include "sgl/core/config.h"
#include "sgl/core/error.h"
#include "sgl/core/window.h"
#include "sgl/core/string.h"
#include "sgl/core/thread.h"

#include "sgl/refl/layout.h"

#if SGL_HAS_D3D12
#include <dxgi.h>
#include <d3d12.h>
#include <comdef.h>
#endif

#include <algorithm>
#include <atomic>
#include <mutex>
#include <optional>

namespace sgl {

static std::vector<Device*> s_devices;
static std::mutex s_devices_mutex;
static thread_local std::vector<Device*> s_tls_current_device_stack;
static std::atomic<CommandRecordingID> s_next_command_recording_id{1};

inline AdapterLUID from_rhi(const rhi::AdapterLUID& rhi_luid)
{
    AdapterLUID luid;
    for (size_t i = 0; i < 16; ++i)
        luid[i] = rhi_luid.luid[i];
    return luid;
}

namespace {

    /// Creates a Slang global session on a worker thread, so that it is created in parallel to the graphics device.
    /// slang-rhi asks for the global session only when it first needs it, after creating the native device.
    class SlangGlobalSessionCreator : public rhi::ISlangGlobalSessionProvider {
    public:
        SlangGlobalSessionCreator()
            : m_thread(&SlangGlobalSessionCreator::create)
        {
        }

        /// Wait for the global session. Rethrows the error if creating it failed.
        const Slang::ComPtr<slang::IGlobalSession>& get() { return m_thread.get(); }

        virtual SLANG_NO_THROW rhi::Result SLANG_MCALL
        getSlangGlobalSession(slang::IGlobalSession** out_global_session) override
        {
            // Device creation fails if this fails. The caller then reports the error from get().
            try {
                Slang::ComPtr<slang::IGlobalSession> global_session = get();
                *out_global_session = global_session.detach();
                return SLANG_OK;
            } catch (...) {
                return SLANG_FAIL;
            }
        }

    private:
        static Slang::ComPtr<slang::IGlobalSession> create()
        {
            Slang::ComPtr<slang::IGlobalSession> global_session;
            SLANG_CALL(slang::createGlobalSession(global_session.writeRef()));

            // Setup path for slang's downstream compilers.
            for (SlangPassThrough pass_through :
                 {SLANG_PASS_THROUGH_DXC,
                  SLANG_PASS_THROUGH_GLSLANG,
                  SLANG_PASS_THROUGH_SPIRV_OPT,
                  SLANG_PASS_THROUGH_SPIRV_DIS}) {
                global_session->setDownstreamCompilerPath(pass_through, platform::runtime_directory().string().c_str());
            }
#if SGL_WINDOWS
            // slang-llvm (CPU kernels) ships next to sgl only in Windows x64 packages. Slang does not fall back
            // to its default lookup when the path lacks the library, so the path is set only when it is there.
            if (std::filesystem::exists(platform::runtime_directory() / "slang-llvm.dll"))
                global_session->setDownstreamCompilerPath(
                    SLANG_PASS_THROUGH_LLVM,
                    platform::runtime_directory().string().c_str()
                );
#endif
            return global_session;
        }

        thread::BackgroundThread<Slang::ComPtr<slang::IGlobalSession>> m_thread;
    };

} // namespace

Device::Device(const DeviceDesc& desc)
    : m_desc(desc)
{
}

ref<Device> Device::create(const DeviceDesc& desc)
{
    // Establish ownership before initialization creates children that retain the device.
    ref<Device> device(new Device(desc));
    try {
        device->init();
        device->publish();
    } catch (...) {
        // Releasing just the factory reference would leave device/child ownership cycles.
        // Preserve the initialization error even if draining pending work fails.
        device->shutdown(false);
        throw;
    }
    return device;
}

void Device::init()
{
    if (m_desc.enable_debug_layers)
        rhi::getRHI()->enableDebugLayers();

    // Creating the Slang global session takes a while. Create it in parallel to the graphics device.
    SlangGlobalSessionCreator global_session_creator;

    // Create hot reload system before creating any sessions.
    if (m_desc.enable_hot_reload)
        m_hot_reload = make_ref<HotReload>(ref<Device>(this));

    if (m_desc.type == DeviceType::automatic) {
#if SGL_WINDOWS
        m_desc.type = DeviceType::d3d12;
#elif SGL_LINUX
        m_desc.type = DeviceType::vulkan;
#elif SGL_MACOS
        m_desc.type = DeviceType::metal;
#endif
    }

    // Setup module cache path.
    if (m_desc.module_cache_path) {
        m_module_cache_path = *m_desc.module_cache_path;
        if (m_module_cache_path.is_relative())
            m_module_cache_path = platform::app_data_directory() / m_module_cache_path;
        std::filesystem::create_directories(m_module_cache_path);
    }

    // Setup shader cache path.
    if (m_desc.shader_cache_path) {
        m_shader_cache_path = *m_desc.shader_cache_path;
        if (m_shader_cache_path.is_relative())
            m_shader_cache_path = platform::app_data_directory() / m_shader_cache_path;
        std::filesystem::create_directories(m_shader_cache_path);
    }

    // Setup shared cache writer.
    if (!m_module_cache_path.empty() || !m_shader_cache_path.empty())
        m_cache_writer = make_ref<CacheWriter>();

    // Setup shader cache.
    if (!m_shader_cache_path.empty()) {
        try {
            m_persistent_cache
                = make_ref<PersistentCache>(m_shader_cache_path / "rhi", m_desc.shader_cache_size, m_cache_writer);
        } catch (const std::exception& e) {
            log_warn(
                "Failed to initialize persistent shader cache in \"{}\": {}. Continuing without it.",
                m_shader_cache_path,
                e.what()
            );
        }
    }

    // Invalidate CUDA interop if using CUDA
    if (m_desc.type == DeviceType::cuda && m_desc.enable_cuda_interop) {
        m_desc.enable_cuda_interop = false;
        log_warn("Device type is set to CUDA, but CUDA interop is requested. enable_cuda_interop will be ignored.");
    }

    // Invalidate use of adapter LUID if existing handles provided.
    if (m_desc.adapter_luid.has_value()) {
        for (const auto& handle : m_desc.existing_device_handles) {
            if (handle.is_valid()) {
                m_desc.adapter_luid.reset();
                log_warn(
                    "Both adapter LUID and existing handles have been provided, which are both ways to "
                    "specify the device. Adapter LUID will be ignored in favor of provided existing handles"
                );
                break;
            }
        }
    }

    // If CUDA interop is enabled on non-cuda backend, check if existing CUDA context or device
    // is provided. If so, we will attempt to identify the same device for use with SlangPy.
    if (m_desc.enable_cuda_interop) {
        if (!rhiCudaDriverApiInit()) {
            SGL_THROW("Failed to initialize CUDA driver API.");
        }

        CUdevice cuda_device = -1;
        CUcontext cuda_context = nullptr;
        for (auto& handle : m_desc.existing_device_handles) {
            if (handle.type() == NativeHandleType::CUdevice) {
                cuda_device = handle.as<CUdevice>();
                handle = {};
            } else if (handle.type() == NativeHandleType::CUcontext) {
                cuda_context = handle.as<CUcontext>();
                handle = {};
            }
        }
        if (cuda_context) {
            m_cuda_device = make_ref<cuda::Device>(cuda_context);
        } else if (cuda_device != -1) {
            m_cuda_device = make_ref<cuda::Device>(cuda_device);
        } else {
            log_warn(
                "CUDA interop is enabled, but no existing CUDA device or context is provided. To ensure the correct "
                "device is selected, pass the CUDA device or context in as an existing device handle in the "
                "DeviceDesc. "
                "The current primary CUDA context handles can be acquired with "
                "slangpy.get_cuda_current_context_native_handles."
            );
        }
    }

    // If we now have a valid CUDA device, use it to determine the adapter LUID.
    if (m_cuda_device) {
        std::vector<AdapterInfo> adapters = enumerate_adapters(m_desc.type);

        AdapterLUID luid = m_cuda_device->adapter_luid();
        bool found = false;
        for (const AdapterInfo& adapter : adapters) {
            if (adapter.luid == luid) {
                m_desc.adapter_luid = std::make_optional(luid);
                log_debug("Using adapter LUID {} from CUDA device.", m_desc.adapter_luid.value());
                found = true;
                break;
            }
        }

        if (!found) {
            std::string adapter_name = m_cuda_device->adapter_name();
            log_warn("Unable to find matching adapter LUID, searching by name {}", adapter_name);
            for (const AdapterInfo& adapter : adapters) {
                if (adapter.name == adapter_name) {
                    m_desc.adapter_luid = std::make_optional(adapter.luid);
                    log_warn(
                        "Selected adapter LUID {} by matching device name {}.",
                        m_desc.adapter_luid.value(),
                        adapter.name
                    );
                    found = true;
                    break;
                }
            }
        }

        if (!found) {
            SGL_THROW("Unable to find matching adapter LUID or name for the provided CUDA device.");
        }
    }

    // Select adapter by LUID.
    rhi::IAdapter* rhi_adapter = nullptr;
    if (m_desc.adapter_luid) {
        for (uint32_t i = 0;; ++i) {
            rhi::IAdapter* adapter = rhi::getRHI()->getAdapter(static_cast<rhi::DeviceType>(m_desc.type), i);
            if (!adapter)
                break;
            if (from_rhi(adapter->getInfo().luid) == *m_desc.adapter_luid) {
                rhi_adapter = adapter;
                break;
            }
        }
        if (!rhi_adapter)
            SGL_THROW("No {} adapter found with the requested adapter LUID.", m_desc.type);
    }

    // Setup extensions.
    rhi::D3D12DeviceExtendedDesc d3d12_extended_desc{
        .structType = rhi::StructType::D3D12DeviceExtendedDesc,
        .rootParameterShaderAttributeName = "root",
        .debugBreakOnD3D12Error = false,
        .highestShaderModel = 0,
    };

    std::vector<const char*> additional_vulkan_instance_extensions;
    additional_vulkan_instance_extensions.reserve(m_desc.additional_vulkan_instance_extensions.size());
    for (const std::string& extension : m_desc.additional_vulkan_instance_extensions)
        additional_vulkan_instance_extensions.push_back(extension.c_str());

    std::vector<const char*> additional_vulkan_device_extensions;
    additional_vulkan_device_extensions.reserve(m_desc.additional_vulkan_device_extensions.size());
    for (const std::string& extension : m_desc.additional_vulkan_device_extensions)
        additional_vulkan_device_extensions.push_back(extension.c_str());

    rhi::VulkanDeviceExtendedDesc vulkan_extended_desc{
        .structType = rhi::StructType::VulkanDeviceExtendedDesc,
        .instanceExtensionCount = narrow_cast<uint32_t>(additional_vulkan_instance_extensions.size()),
        .instanceExtensions = additional_vulkan_instance_extensions.data(),
        .deviceExtensionCount = narrow_cast<uint32_t>(additional_vulkan_device_extensions.size()),
        .deviceExtensions = additional_vulkan_device_extensions.data(),
    };
    d3d12_extended_desc.next = &vulkan_extended_desc;

    rhi::BindlessDesc bindless_desc{
        .bufferCount = m_desc.bindless_options.buffer_count,
        .textureCount = m_desc.bindless_options.texture_count,
        .samplerCount = m_desc.bindless_options.sampler_count,
        .accelerationStructureCount = m_desc.bindless_options.acceleration_structure_count,
    };

    m_debug_logger = std::make_unique<DebugLogger>(m_desc.rhi_validation_log_level, m_desc.debug_layers_log_level);

    rhi::DeviceDesc rhi_desc{
        .next = &d3d12_extended_desc,
        .deviceType = static_cast<rhi::DeviceType>(m_desc.type),
        .existingDeviceHandles = {
            m_desc.existing_device_handles[0].to_rhi(),
            m_desc.existing_device_handles[1].to_rhi(),
            m_desc.existing_device_handles[2].to_rhi(),
        },
        .adapter = rhi_adapter,
        .slang{
            .slangGlobalSessionProvider = &global_session_creator,
        },
        // Shader and pipeline cache use the same persistent cache.
        .persistentShaderCache = m_persistent_cache.get(),
        .persistentPipelineCache = m_persistent_cache.get(),
        // This needs to match NV_SHADER_EXTN_SLOT set in shader.cpp
        .nvapiExtUavSlot = 999,
        .enableValidation = m_desc.enable_rhi_validation,
        .enableRayTracingValidation = m_desc.enable_ray_tracing_validation,
        .enableAftermath = m_desc.enable_aftermath,
        .debugCallback = m_debug_logger.get(),
        .enableCompilationReports = m_desc.enable_compilation_reports,
        .pipelineCompilationMode = static_cast<rhi::PipelineCompilationMode>(m_desc.pipeline_compilation_mode),
        .enableCUDALaunchFromGfx = m_desc.enable_cuda_launch_from_gfx,
        .enableRayTracing = m_desc.enable_ray_tracing,
        .bindless = bindless_desc,
    };
    log_debug("Creating graphics device (type: {}, LUID: {}).", m_desc.type, m_desc.adapter_luid);
    if (SLANG_FAILED(rhi::getRHI()->createDevice(rhi_desc, m_rhi_device.writeRef()))) {
        // Report a failure to create the global session, which also fails device creation.
        global_session_creator.get();
        SGL_THROW("Failed to create device!");
    }
    m_global_session = global_session_creator.get();

    // Get device info.
    const rhi::DeviceInfo& rhi_device_info = m_rhi_device->getInfo();
    m_info.type = m_desc.type;
    m_info.api_name = rhi_device_info.apiName;
    m_info.adapter_name = rhi_device_info.adapterName;
    m_info.adapter_luid = from_rhi(rhi_device_info.adapterLUID);
    m_info.timestamp_frequency = rhi_device_info.timestampFrequency;
    m_info.optix_version = rhi_device_info.optixVersion;
    m_info.limits.max_texture_dimension_1d = rhi_device_info.limits.maxTextureDimension1D;
    m_info.limits.max_texture_dimension_2d = rhi_device_info.limits.maxTextureDimension2D;
    m_info.limits.max_texture_dimension_3d = rhi_device_info.limits.maxTextureDimension3D;
    m_info.limits.max_texture_dimension_cube = rhi_device_info.limits.maxTextureDimensionCube;
    m_info.limits.max_texture_layers = rhi_device_info.limits.maxTextureLayers;
    m_info.limits.max_vertex_input_elements = rhi_device_info.limits.maxVertexInputElements;
    m_info.limits.max_vertex_input_element_offset = rhi_device_info.limits.maxVertexInputElementOffset;
    m_info.limits.max_vertex_streams = rhi_device_info.limits.maxVertexStreams;
    m_info.limits.max_vertex_stream_stride = rhi_device_info.limits.maxVertexStreamStride;
    m_info.limits.max_compute_threads_per_group = rhi_device_info.limits.maxComputeThreadsPerGroup;
    m_info.limits.max_compute_thread_group_size = uint3(
        rhi_device_info.limits.maxComputeThreadGroupSize[0],
        rhi_device_info.limits.maxComputeThreadGroupSize[1],
        rhi_device_info.limits.maxComputeThreadGroupSize[2]
    );
    m_info.limits.max_compute_dispatch_thread_groups = uint3(
        rhi_device_info.limits.maxComputeDispatchThreadGroups[0],
        rhi_device_info.limits.maxComputeDispatchThreadGroups[1],
        rhi_device_info.limits.maxComputeDispatchThreadGroups[2]
    );
    m_info.limits.min_wave_size = rhi_device_info.limits.minWaveSize;
    m_info.limits.max_wave_size = rhi_device_info.limits.maxWaveSize;
    m_info.limits.max_viewports = rhi_device_info.limits.maxViewports;
    m_info.limits.max_viewport_dimensions
        = uint2(rhi_device_info.limits.maxViewportDimensions[0], rhi_device_info.limits.maxViewportDimensions[1]);
    m_info.limits.max_framebuffer_dimensions = uint3(
        rhi_device_info.limits.maxFramebufferDimensions[0],
        rhi_device_info.limits.maxFramebufferDimensions[1],
        rhi_device_info.limits.maxFramebufferDimensions[2]
    );
    m_info.limits.max_shader_visible_samplers = rhi_device_info.limits.maxShaderVisibleSamplers;

    // TODO: These are known safe limits based on API spec, but could be increased based on
    // platform (eg early Vk==128, CUDA 12.1+ supports 32k etc). Either this or the relevant
    // information needs to be exposed by slang-rhi.
    switch (m_desc.type) {
    case DeviceType::vulkan:
        // Vulkan spec minimum maxPushConstantsSize is 128 bytes.
        m_info.limits.max_entry_point_uniform_size = 128;
        break;
    case DeviceType::d3d12:
        // D3D12 root signature allows 64 DWORDs
        m_info.limits.max_entry_point_uniform_size = 256;
        break;
    case DeviceType::cuda:
        // CUDA kernel parameter block limit pre 12.1 is 4KB.
        m_info.limits.max_entry_point_uniform_size = 4096;
        break;
    default:
        m_info.limits.max_entry_point_uniform_size = 128;
        break;
    }

    // Query features.
    std::vector<std::string> feature_names;
    for (uint32_t i = 0; i < uint32_t(rhi::Feature::_Count); ++i) {
        if (m_rhi_device->hasFeature(static_cast<rhi::Feature>(i))) {
            m_features.push_back(static_cast<Feature>(i));
            feature_names.push_back(enum_to_string(static_cast<Feature>(i)));
        }
    }
    log_debug("Supported features: {}", string::join(feature_names, ", "));

    // Query capabilities.
    {
        uint32_t rhi_capability_count = 0;
        SLANG_RHI_CALL(m_rhi_device->getCapabilities(&rhi_capability_count, nullptr), this);
        std::vector<rhi::Capability> rhi_capabilities(rhi_capability_count);
        SLANG_RHI_CALL(m_rhi_device->getCapabilities(&rhi_capability_count, rhi_capabilities.data()), this);
        for (rhi::Capability rhi_capability : rhi_capabilities) {
            std::string capability_name = rhi::getRHI()->getCapabilityName(rhi_capability);
            SlangCapabilityID slang_capability = m_global_session->findCapability(capability_name.c_str());
            if (slang_capability != SLANG_CAPABILITY_UNKNOWN)
                m_slang_capabilities.push_back(slang_capability);
            m_capabilities.push_back(std::move(capability_name));
        }
    }

    // Cache support from the NVRTC library selected by this device's Slang global session.
    if (m_desc.type == DeviceType::cuda)
        m_nvrtc_supported_architectures = query_nvrtc_architectures(*this);

    // Create graphics queue.
    SLANG_RHI_CALL(m_rhi_device->getQueue(rhi::QueueType::Graphics, m_rhi_graphics_queue.writeRef()), this);

    // Create global fence to synchronize command submission.
    m_global_fence = create_fence({.shared = m_desc.enable_cuda_interop});

    // Finalize CUDA interop.
    if (m_desc.enable_cuda_interop) {

        // If didn't create CUDA device from existing handles, create it now on the chosen adapter.
        // Do not create it in parallel to the graphics device, this can deadlock.
        if (!m_cuda_device)
            m_cuda_device = make_ref<cuda::Device>(cuda::Device::select_device(this));

        // Create a second shared fence for CUDA -> device synchronization. Only the CUDA stream signals it,
        // while only the graphics queue signals the global fence. A timeline fence with two unordered producers
        // can be signaled out of order, which is invalid.
        m_cuda_to_device_fence = create_fence({.shared = true});

        // Create the semaphores for interop.
        {
            SGL_CU_SCOPE(this);
            m_cuda_semaphore = make_ref<cuda::ExternalSemaphore>(m_global_fence);
            m_cuda_to_device_semaphore = make_ref<cuda::ExternalSemaphore>(m_cuda_to_device_fence);
        }

        m_supports_cuda_interop = true;
    }

    if (m_desc.enable_print)
        m_debug_printer = std::make_unique<DebugPrinter>(this);

    // Create default slang session.
    m_slang_session = create_slang_session({
        .compiler_options = m_desc.compiler_options,
        .add_default_include_paths = true,
        .cache_path = !m_module_cache_path.empty() ? std::optional(m_module_cache_path) : std::nullopt,
    });

    // The default session prefetches modules on a background thread until it is first used. While prefetching is
    // possible, the background thread may use the device's Slang global session, so this must be its last use in
    // device initialization.
    m_slang_session->enable_prefetch();
    for (const std::string& module_name : m_desc.prefetch_modules)
        m_slang_session->prefetch_module(module_name);
}

void Device::publish()
{
    // Prepare all allocations before changing current-device state. Enumeration is
    // blocked until both registries contain the fully initialized device.
    std::lock_guard lock(s_devices_mutex);
    s_devices.reserve(s_devices.size() + 1);
    s_tls_current_device_stack.reserve(s_tls_current_device_stack.size() + 1);
    SLANG_RHI_CALL(m_rhi_device->setCudaContextCurrent(), this);
    s_tls_current_device_stack.push_back(this);
    s_devices.push_back(this);
    m_state = State::ready;
}

Device::~Device()
{
    // Remove device from global device list.
    {
        std::lock_guard lock(s_devices_mutex);
        s_devices.erase(std::remove(s_devices.begin(), s_devices.end(), this), s_devices.end());
    }

    // Also tolerate destruction of a minimally constructed device. This path never
    // takes a new reference to an object whose reference count has reached zero.
    shutdown(false);

    // The current-device stack holds raw pointers, and publish() pushes every device onto it.
    // close() only pops a device that is on top, so a device that was closed while buried
    // below newer ones is still on the stack here. Erasing every remaining entry ensures
    // that no later current_device()/pop_current_device() call can return a dangling pointer.
    std::erase(s_tls_current_device_stack, this);

    // Surviving buffers need the CUDA context to destroy their imports after close().
    m_cuda_device.reset();

    m_rhi_graphics_queue.setNull();
    m_rhi_device.setNull();
}

void Device::_release_rhi_resources()
{
    for (DeviceChild* resource : m_device_children)
        resource->_release_rhi_resources();
    m_device_children.clear();
    m_rhi_graphics_queue.setNull();
    m_rhi_device.setNull();
}

ShaderCacheStats Device::shader_cache_stats() const
{
    if (m_persistent_cache) {
        PersistentCacheStats stats = m_persistent_cache->stats();
        return {
            .entry_count = stats.entry_count,
            .hit_count = stats.hit_count,
            .miss_count = stats.miss_count,
        };
    } else {
        return {};
    }
}

bool Device::has_feature(Feature feature) const
{
    return m_rhi_device->hasFeature(static_cast<rhi::Feature>(feature));
}

bool Device::has_capability(std::string_view capability) const
{
    return std::find(m_capabilities.begin(), m_capabilities.end(), capability) != m_capabilities.end();
}

FormatSupport Device::get_format_support(Format format) const
{
    rhi::FormatSupport rhi_format_support;
    SLANG_RHI_CALL(m_rhi_device->getFormatSupport(static_cast<rhi::Format>(format), &rhi_format_support), this);
    return static_cast<FormatSupport>(rhi_format_support);
}

void Device::close()
{
    if (is_closed())
        return;

    // Keep the device alive while callbacks and resource teardown may release
    // the last external owner.
    ref<Device> keep_alive(this);

    if (auto error = shutdown(true))
        std::rethrow_exception(error);
}

std::exception_ptr Device::shutdown(bool notify_callbacks) noexcept
{
    if (is_closed())
        return {};
    const bool was_ready = m_state == State::ready;
    // Mark closed before cleanup so reentrant close() calls are no-ops.
    m_state = State::closed;

    if (was_ready && !s_tls_current_device_stack.empty() && s_tls_current_device_stack.back() == this)
        s_tls_current_device_stack.pop_back();

    std::exception_ptr error;
    auto attempt = [&](auto&& operation) noexcept
    {
        try {
            operation();
        } catch (...) {
            if (!error)
                error = std::current_exception();
        }
    };

    // Stop prefetching slang modules before anything is released.
    attempt(
        [&]
        {
            if (m_slang_session)
                m_slang_session->_stop_prefetch();
        }
    );

    // Initialization may have submitted debug-printer commands before failing.
    attempt(
        [&]
        {
            wait();
        }
    );
    attempt(
        [&]
        {
            if (m_cache_writer)
                m_cache_writer->flush();
        }
    );

    if (notify_callbacks && was_ready) {
        auto callback_error = m_device_close_callbacks.notify_no_throw(this);
        if (!error)
            error = callback_error;
    }

    m_device_close_callbacks.clear();
    m_shader_hot_reload_callbacks.clear();
    m_command_recording_submitted_callbacks.clear();
    m_command_recording_discarded_callbacks.clear();

    m_blitter.reset();
    m_debug_printer.reset();

    // The semaphores refer to the fences, and their destructors manage their CUDA context.
    m_cuda_to_device_semaphore.reset();
    m_cuda_semaphore.reset();
    m_cuda_to_device_fence.reset();
    m_global_fence.reset();

    // Cached reflection layouts can own shader objects strongly; break those cycles before releasing Slang state.
    attempt(
        [&]
        {
            detail::invalidate_reflection_data(this);
        }
    );

    m_builtin_layout.reset();
    m_slang_session.reset();
    m_hot_reload.reset();

    return error;
}

void Device::close_all_devices()
{
    std::vector<ref<Device>> devices = get_created_devices();
    std::exception_ptr error;
    for (auto it = devices.rbegin(); it != devices.rend(); ++it) {
        try {
            (*it)->close();
        } catch (...) {
            if (!error)
                error = std::current_exception();
        }
    }
    if (error)
        std::rethrow_exception(error);
}

void Device::_release_all_rhi_resources()
{
    for (Device* device : s_devices)
        device->_release_rhi_resources();
}

ref<Surface> Device::create_surface(Window* window)
{
    return make_ref<Surface>(window, ref<Device>(this));
}

ref<Surface> Device::create_surface(WindowHandle window_handle)
{
    return make_ref<Surface>(window_handle, ref<Device>(this));
}

ref<Buffer> Device::create_buffer(BufferDesc desc)
{
    return make_ref<Buffer>(ref<Device>(this), std::move(desc));
}

ref<Buffer> Device::create_buffer_from_native_handle(BufferDesc desc, NativeHandle handle)
{
    return make_ref<Buffer>(ref<Device>(this), std::move(desc), handle);
}

ref<BufferView> Device::create_buffer_view(Buffer* buffer, BufferViewDesc desc)
{
    return make_ref<BufferView>(ref<Device>(this), ref<Buffer>(buffer), std::move(desc));
}

ref<Texture> Device::create_texture(TextureDesc desc)
{
    return make_ref<Texture>(ref<Device>(this), std::move(desc));
}

ref<Texture> Device::create_texture_from_resource(TextureDesc desc, rhi::ITexture* resource)
{
    return make_ref<Texture>(ref<Device>(this), std::move(desc), resource);
}

ref<TextureView> Device::create_texture_view(Texture* texture, TextureViewDesc desc)
{
    return make_ref<TextureView>(ref<Device>(this), ref<Texture>(texture), std::move(desc));
}

ref<Sampler> Device::create_sampler(SamplerDesc desc)
{
    return make_ref<Sampler>(ref<Device>(this), std::move(desc));
}

ref<Fence> Device::create_fence(FenceDesc desc)
{
    return make_ref<Fence>(ref<Device>(this), std::move(desc));
}

ref<QueryPool> Device::create_query_pool(QueryPoolDesc desc)
{
    return make_ref<QueryPool>(ref<Device>(this), std::move(desc));
}

ref<InputLayout> Device::create_input_layout(InputLayoutDesc desc)
{
    return make_ref<InputLayout>(ref<Device>(this), std::move(desc));
}

AccelerationStructureSizes Device::get_acceleration_structure_sizes(const AccelerationStructureBuildDesc& desc)
{
    AccelerationStructureBuildDescConverter converter(desc);
    rhi::AccelerationStructureSizes rhi_sizes;
    SLANG_RHI_CALL(m_rhi_device->getAccelerationStructureSizes(converter.rhi_desc, &rhi_sizes), this);
    return {
        .acceleration_structure_size = rhi_sizes.accelerationStructureSize,
        .scratch_size = rhi_sizes.scratchSize,
        .update_scratch_size = rhi_sizes.updateScratchSize,
    };
}

ref<AccelerationStructure> Device::create_acceleration_structure(AccelerationStructureDesc desc)
{
    return make_ref<AccelerationStructure>(ref<Device>(this), std::move(desc));
}

ref<AccelerationStructureInstanceList> Device::create_acceleration_structure_instance_list(size_t size)
{
    return make_ref<AccelerationStructureInstanceList>(ref<Device>(this), size);
}

MicromapSizes Device::get_micromap_sizes(const MicromapBuildDesc& desc)
{
    MicromapBuildDescConverter converter(desc);
    rhi::MicromapSizes rhi_sizes;
    SLANG_RHI_CALL(m_rhi_device->getMicromapSizes(converter.rhi_desc, &rhi_sizes), this);
    return {
        .micromap_size = rhi_sizes.micromapSize,
        .scratch_size = rhi_sizes.scratchSize,
    };
}

ref<Micromap> Device::create_micromap(MicromapDesc desc)
{
    return make_ref<Micromap>(ref<Device>(this), std::move(desc));
}

ClusterOperationSizes Device::get_cluster_operation_sizes(const ClusterOperationParams& params)
{
    rhi::ClusterOperationSizes rhi_sizes;
    SLANG_RHI_CALL(m_rhi_device->getClusterOperationSizes(detail::to_rhi(params), &rhi_sizes), this);
    return {
        .result_size = rhi_sizes.resultSize,
        .scratch_size = rhi_sizes.scratchSize,
    };
}

ref<ShaderTable> Device::create_shader_table(ShaderTableDesc desc)
{
    return make_ref<ShaderTable>(ref<Device>(this), std::move(desc));
}

size_t Device::get_coop_vec_matrix_size(
    uint32_t rows,
    uint32_t cols,
    CoopVecMatrixLayout layout,
    DataType element_type,
    size_t row_col_stride
)
{
    size_t size = 0;
    SLANG_RHI_CALL(
        m_rhi_device->getCooperativeVectorMatrixSize(
            rows,
            cols,
            detail::to_rhi_cooperative_vector_component_type(element_type),
            static_cast<rhi::CooperativeVectorMatrixLayout>(layout),
            row_col_stride,
            &size
        ),
        this
    );
    return size;
}

CoopVecMatrixDesc Device::create_coop_vec_matrix_desc(
    uint32_t rows,
    uint32_t cols,
    CoopVecMatrixLayout layout,
    DataType element_type,
    size_t offset,
    size_t row_col_stride
)
{
    if (row_col_stride == 0)
        row_col_stride = detail::compute_coop_vec_row_col_stride(rows, cols, element_type, layout);

    CoopVecMatrixDesc result;
    result.rows = rows;
    result.cols = cols;
    result.layout = layout;
    result.element_type = element_type;
    result.size = get_coop_vec_matrix_size(rows, cols, layout, element_type, row_col_stride);
    result.offset = offset;
    result.row_col_stride = row_col_stride;
    return result;
}

void Device::convert_coop_vec_matrices(
    void* dst,
    size_t dst_size,
    std::span<const CoopVecMatrixDesc> dst_descs,
    const void* src,
    size_t src_size,
    std::span<const CoopVecMatrixDesc> src_descs
)
{
    SGL_CHECK_NOT_NULL(dst);
    SGL_CHECK_GT(dst_size, 0);
    SGL_CHECK_NOT_NULL(src);
    SGL_CHECK_GT(src_size, 0);
    SGL_CHECK(src_descs.size() == dst_descs.size(), "Source and destination desc count must match.");

    short_vector<rhi::CooperativeVectorMatrixDesc, 8> rhi_dst_descs;
    rhi_dst_descs.reserve(dst_descs.size());
    for (const CoopVecMatrixDesc& desc : dst_descs)
        rhi_dst_descs.push_back(detail::to_rhi(desc));

    short_vector<rhi::CooperativeVectorMatrixDesc, 8> rhi_src_descs;
    rhi_src_descs.reserve(src_descs.size());
    for (const CoopVecMatrixDesc& desc : src_descs)
        rhi_src_descs.push_back(detail::to_rhi(desc));

    SLANG_RHI_CALL(
        m_rhi_device->convertCooperativeVectorMatrix(
            dst,
            dst_size,
            rhi_dst_descs.data(),
            src,
            src_size,
            rhi_src_descs.data(),
            narrow_cast<uint32_t>(rhi_dst_descs.size())
        ),
        this
    );
}

void Device::convert_coop_vec_matrix(
    void* dst,
    size_t dst_size,
    const CoopVecMatrixDesc& dst_desc,
    const void* src,
    size_t src_size,
    const CoopVecMatrixDesc& src_desc
)
{
    convert_coop_vec_matrices(
        dst,
        dst_size,
        std::span<const CoopVecMatrixDesc>(&dst_desc, 1),
        src,
        src_size,
        std::span<const CoopVecMatrixDesc>(&src_desc, 1)
    );
}

ref<SlangSession> Device::create_slang_session(SlangSessionDesc desc)
{
    // The new session uses the device's Slang global session, which the default session's prefetching may use.
    if (m_slang_session)
        m_slang_session->_finish_prefetch();

    ref<SlangSession> session(new SlangSession(ref<Device>(this), std::move(desc)));
    session->init();
    return session;
}

slang::IGlobalSession* Device::global_session() const
{
    // The default session's prefetching may use the global session.
    if (m_slang_session)
        m_slang_session->_finish_prefetch();

    return m_global_session;
}

void Device::reload_all_programs()
{
    if (m_hot_reload)
        m_hot_reload->recreate_all_sessions();
}

ref<refl::Layout> Device::builtin_layout()
{
    if (!m_builtin_layout) {
        ref<SlangModule> module = load_module("slangpy");
        m_builtin_layout = make_ref<refl::Layout>(module->layout());
    }
    return m_builtin_layout;
}

ref<refl::Layout> Device::reload_builtin_layout()
{
    if (!m_builtin_layout)
        return builtin_layout();

    ref<SlangModule> module = load_module("slangpy");
    m_builtin_layout->on_hot_reload(module->layout());
    return m_builtin_layout;
}

void Device::prefetch_module(std::string_view module_name)
{
    m_slang_session->prefetch_module(module_name);
}

void Device::prefetch_module_from_source(
    std::string_view module_name,
    std::string_view source,
    std::optional<std::filesystem::path> path
)
{
    m_slang_session->prefetch_module_from_source(module_name, source, std::move(path));
}

bool Device::is_prefetching() const
{
    return m_slang_session->is_prefetching();
}

void Device::wait_for_prefetch()
{
    m_slang_session->wait_for_prefetch();
}

ref<SlangModule> Device::load_module(std::string_view module_name)
{
    return m_slang_session->load_module(module_name);
}

ref<SlangModule> Device::load_module_from_source(
    std::string_view module_name,
    std::string_view source,
    std::optional<std::filesystem::path> path
)
{
    return m_slang_session->load_module_from_source(module_name, source, path);
}

ref<SlangModule> Device::compose_modules(
    std::string_view name,
    std::vector<ref<SlangModule>> modules,
    std::span<const TypeConformance> type_conformances
)
{
    return m_slang_session->compose_modules(name, std::move(modules), type_conformances);
}

ref<ShaderProgram> Device::link_program(
    std::vector<ref<SlangModule>> modules,
    std::vector<ref<SlangEntryPoint>> entry_points,
    std::optional<SlangLinkOptions> link_options
)
{
    return m_slang_session->link_program(std::move(modules), std::move(entry_points), link_options);
}

ref<ShaderProgram> Device::load_program(
    std::string_view module_name,
    std::vector<std::string_view> entry_point_names,
    std::optional<std::string_view> additional_source,
    std::optional<SlangLinkOptions> link_options
)
{
    return m_slang_session->load_program(module_name, entry_point_names, additional_source, link_options);
}

ref<ShaderObject> Device::create_root_shader_object(const ShaderProgram* shader_program)
{
    Slang::ComPtr<rhi::IShaderObject> rhi_shader_object;
    SLANG_RHI_CALL(
        m_rhi_device->createRootShaderObject(shader_program->rhi_shader_program(), rhi_shader_object.writeRef()),
        this
    );

    ref<ShaderObject> shader_object = make_ref<ShaderObject>(ref<Device>(this), std::move(rhi_shader_object));

    // Bind the debug printer to the new shader object, if enabled.
    if (m_debug_printer)
        m_debug_printer->bind(ShaderCursor(shader_object.get()));

    return shader_object;
}

ref<ShaderObject> Device::create_shader_object(const TypeLayoutReflection* type_layout)
{
    SGL_CHECK_NOT_NULL(type_layout);
    auto* layout = type_layout->get_slang_type_layout();
    auto* component = type_layout->slang_component_type();
    SGL_CHECK(component, "The type layout must have an owning Slang component");

    Slang::ComPtr<rhi::IShaderObject> rhi_shader_object;
    SLANG_RHI_CALL(
        m_rhi_device->createShaderObjectFromTypeLayout(component, layout, rhi_shader_object.writeRef()),
        this
    );

    return make_ref<ShaderObject>(ref<Device>(this), std::move(rhi_shader_object));
}

ref<ShaderObject> Device::create_shader_object(ReflectionCursor cursor)
{
    SGL_CHECK(cursor.is_valid(), "Invalid reflection cursor");
    return create_shader_object(cursor.type_layout().get());
}

ref<ComputePipeline> Device::create_compute_pipeline(ComputePipelineDesc desc)
{
    return make_ref<ComputePipeline>(ref<Device>(this), std::move(desc));
}

ref<RenderPipeline> Device::create_render_pipeline(RenderPipelineDesc desc)
{
    return make_ref<RenderPipeline>(ref<Device>(this), std::move(desc));
}

ref<RayTracingPipeline> Device::create_ray_tracing_pipeline(RayTracingPipelineDesc desc)
{
    return make_ref<RayTracingPipeline>(ref<Device>(this), std::move(desc));
}

ref<ComputeKernel> Device::create_compute_kernel(ComputeKernelDesc desc)
{
    return make_ref<ComputeKernel>(ref(this), std::move(desc));
}

ref<CommandEncoder> Device::create_command_encoder(CommandQueueType queue)
{
    SGL_CHECK(queue == CommandQueueType::graphics, "Only graphics queue is supported.");

    Slang::ComPtr<rhi::ICommandEncoder> rhi_command_encoder;
    SLANG_RHI_CALL(m_rhi_graphics_queue->createCommandEncoder(rhi_command_encoder.writeRef()), this);
    return make_ref<CommandEncoder>(ref(this), queue, _allocate_command_recording_id(), rhi_command_encoder);
}

uint64_t Device::submit_command_buffers(
    std::span<CommandBuffer*> command_buffers,
    std::span<Fence*> wait_fences,
    std::span<uint64_t> wait_fence_values,
    std::span<Fence*> signal_fences,
    std::span<uint64_t> signal_fence_values,
    CommandQueueType queue,
    NativeHandle cuda_stream
)
{
    SGL_CHECK(queue == CommandQueueType::graphics, "Only graphics queue is supported.");

    bool has_wait_fence_values = wait_fence_values.size() > 0;
    bool has_signal_fence_values = signal_fence_values.size() > 0;

    if (has_wait_fence_values && wait_fence_values.size() != wait_fences.size())
        SGL_THROW("\"wait_fence_values\" size does not match \"wait_fences\" size.");
    if (has_signal_fence_values && signal_fence_values.size() != signal_fences.size())
        SGL_THROW("\"signal_fence_values\" size does not match \"signal_fences\" size.");

    SGL_CHECK(
        !cuda_stream.is_valid() || cuda_stream.type() == NativeHandleType::CUstream,
        "Native handle supplied for CUDA stream is not of type CUstream."
    );

    // Update hot reload system if created.
    // TODO(slang-rhi) need to make sure this is not too expensive.
    if (m_hot_reload)
        m_hot_reload->update();

    // Pointer to CUDA stream
    void* cuda_stream_ptr;
    if (m_desc.type == DeviceType::cuda) {
        // On CUDA backends, either take the stream specified or use 'invalid' to let the internal
        // default stream be used (which for the main queue is the NULL stream).
        cuda_stream_ptr
            = cuda_stream.is_valid() ? reinterpret_cast<void*>(cuda_stream.value()) : rhi::kInvalidCUDAStream;
    } else if (m_supports_cuda_interop) {
        // On non-CUDA backends, if CUDA interop is enabled, we always need to choose a stream to
        // sync with. We will eithe use the one specified, or the NULL stream.
        cuda_stream_ptr = cuda_stream.is_valid() ? reinterpret_cast<void*>(cuda_stream.value()) : nullptr;
    } else {
        // On non-CUDA backends, with interop off, it is invalid to specify a CUDA stream.
        SGL_CHECK(!cuda_stream.is_valid(), "CUDA stream is not supported on this device.");
        cuda_stream_ptr = nullptr;
    }

    short_vector<rhi::ICommandBuffer*, 8> rhi_command_buffers;
    short_vector<rhi::IFence*, 8> rhi_wait_fences;
    short_vector<uint64_t, 8> rhi_wait_fence_values;
    short_vector<rhi::IFence*, 8> rhi_signal_fences;
    short_vector<uint64_t, 8> rhi_signal_fence_values;

    // Will always enable CUDA sync if explicit stream provided.
    // If not, this will only be enabled if buffers were bound that have associated
    // CUDA interop allocations.
    bool needs_cuda_sync = cuda_stream.is_valid();

    for (CommandBuffer* command_buffer : command_buffers) {
        SGL_CHECK_NOT_NULL(command_buffer);
        rhi_command_buffers.push_back(command_buffer->rhi_command_buffer());
    }

    // Handle CUDA interop.
    if (m_supports_cuda_interop) {
        for (CommandBuffer* command_buffer : command_buffers) {
            for (const auto& buffer : command_buffer->m_cuda_interop_buffers) {
                buffer->copy_from_cuda(cuda_stream_ptr);
                needs_cuda_sync = true;
            }
        }

        if (needs_cuda_sync)
            sync_to_cuda(cuda_stream_ptr);
    }

    // Handle passed in wait fences.
    for (size_t i = 0; i < wait_fences.size(); ++i) {
        Fence* fence = wait_fences[i];
        SGL_CHECK_NOT_NULL(fence);
        rhi_wait_fences.push_back(fence->rhi_fence());
        uint64_t fence_value = has_wait_fence_values ? wait_fence_values[i] : Fence::AUTO;
        if (fence_value == Fence::AUTO)
            fence_value = fence->signaled_value();
        rhi_wait_fence_values.push_back(fence_value);
    }

    // Handle passed in signal fences.
    for (size_t i = 0; i < signal_fences.size(); ++i) {
        Fence* fence = signal_fences[i];
        SGL_CHECK_NOT_NULL(fence);
        rhi_signal_fences.push_back(fence->rhi_fence());
        uint64_t fence_value = has_signal_fence_values ? signal_fence_values[i] : Fence::AUTO;
        if (fence_value == Fence::AUTO)
            fence_value = fence->update_signaled_value();
        rhi_signal_fence_values.push_back(fence_value);
    }

    // Handle signal for global fence.
    rhi_signal_fences.push_back(m_global_fence->rhi_fence());
    rhi_signal_fence_values.push_back(m_global_fence->update_signaled_value());

    // Handle actual submit.
    SGL_ASSERT(rhi_wait_fences.size() == rhi_wait_fence_values.size());
    SGL_ASSERT(rhi_signal_fences.size() == rhi_signal_fence_values.size());
    rhi::SubmitDesc rhi_submit_desc{
        .commandBuffers = rhi_command_buffers.data(),
        .commandBufferCount = narrow_cast<uint32_t>(rhi_command_buffers.size()),
        .waitFences = rhi_wait_fences.data(),
        .waitFenceValues = rhi_wait_fence_values.data(),
        .waitFenceCount = narrow_cast<uint32_t>(rhi_wait_fences.size()),
        .signalFences = rhi_signal_fences.data(),
        .signalFenceValues = rhi_signal_fence_values.data(),
        .signalFenceCount = narrow_cast<uint32_t>(rhi_signal_fences.size()),
        .cudaStream = cuda_stream_ptr,
    };
    SLANG_RHI_CALL(m_rhi_graphics_queue->submit(rhi_submit_desc), this);

    const uint64_t submit_id = m_global_fence->signaled_value();

    for (CommandBuffer* command_buffer : command_buffers)
        command_buffer->_notify_submitted(submit_id);

    // Keep the command buffers alive if a retain scope is open.
    if (!m_retained_command_buffers.empty()) {
        auto& retained = m_retained_command_buffers.back();
        for (CommandBuffer* command_buffer : command_buffers)
            retained.push_back(ref<CommandBuffer>(command_buffer));
    }

    // Handle CUDA interop.
    if (m_supports_cuda_interop && needs_cuda_sync) {
        sync_to_device(cuda_stream_ptr);

        for (CommandBuffer* command_buffer : command_buffers) {
            for (const auto& buffer : command_buffer->m_cuda_interop_buffers) {
                if (buffer->is_uav())
                    buffer->copy_to_cuda(cuda_stream_ptr);
            }
        }
    }

    return submit_id;
}

uint64_t Device::submit_command_buffer(CommandBuffer* command_buffer, CommandQueueType queue, NativeHandle cuda_stream)
{
    CommandBuffer* command_buffers[] = {command_buffer};
    return submit_command_buffers(command_buffers, {}, {}, {}, {}, queue, cuda_stream);
}

void Device::begin_retain_command_buffers()
{
    m_retained_command_buffers.emplace_back();
}

std::vector<ref<CommandBuffer>> Device::end_retain_command_buffers()
{
    SGL_CHECK(
        !m_retained_command_buffers.empty(),
        "end_retain_command_buffers called without a matching begin_retain_command_buffers."
    );
    std::vector<ref<CommandBuffer>> retained = std::move(m_retained_command_buffers.back());
    m_retained_command_buffers.pop_back();
    // An enclosing scope retains what its inner scopes retained.
    if (!m_retained_command_buffers.empty()) {
        auto& outer = m_retained_command_buffers.back();
        outer.insert(outer.end(), retained.begin(), retained.end());
    }
    return retained;
}

bool Device::is_submit_finished(uint64_t id)
{
    return id <= m_global_fence->current_value();
}

void Device::wait_for_submit(uint64_t id)
{
    m_global_fence->wait(id);
}

void Device::wait_for_idle(CommandQueueType queue)
{
    if (m_rhi_graphics_queue) {
        SGL_CHECK(queue == CommandQueueType::graphics, "Only graphics queue is supported.");
        SLANG_RHI_CALL(m_rhi_graphics_queue->waitOnHost(), this);
    }
}

TimestampCalibration Device::get_timestamp_calibration(CommandQueueType queue) const
{
    SGL_CHECK(queue == CommandQueueType::graphics, "Only graphics queue is supported.");

    rhi::TimestampCalibration rhi_calibration;
    SLANG_RHI_CALL(m_rhi_graphics_queue->getTimestampCalibration(&rhi_calibration), this);
    return {
        .cpu_domain = static_cast<CpuTimestampDomain>(rhi_calibration.cpuDomain),
        .cpu_timestamp = rhi_calibration.cpuTimestamp,
        .cpu_frequency = rhi_calibration.cpuFrequency,
        .gpu_timestamp = rhi_calibration.gpuTimestamp,
        .gpu_frequency = rhi_calibration.gpuFrequency,
        .max_deviation_ns = rhi_calibration.maxDeviationNs
    };
}

void Device::sync_to_cuda(void* cuda_stream)
{
    // Signal the CUDA -> device fence from CUDA, wait for it on graphics queue.
    // This uses a separate fence from the global fence, so the graphics queue stays the global fence's only producer.
    if (m_supports_cuda_interop) {
        SGL_CU_SCOPE(this);

        // Increment fence signal.
        uint64_t signal_value = m_cuda_to_device_fence->update_signaled_value();

        // Signal it from CUDA.
        m_cuda_to_device_semaphore->signal(signal_value, CUstream(cuda_stream));

        // Wait for it on device.
        rhi::IFence* fences[] = {m_cuda_to_device_fence->rhi_fence()};
        uint64_t fence_values[] = {signal_value};
        rhi::SubmitDesc submit_desc{
            .waitFences = fences,
            .waitFenceValues = fence_values,
            .waitFenceCount = 1,
            .cudaStream = cuda_stream,
        };
        SLANG_RHI_CALL(m_rhi_graphics_queue->submit(submit_desc), this);
    }
}

void Device::sync_to_device(void* cuda_stream)
{
    if (m_supports_cuda_interop) {
        SGL_CU_SCOPE(this);

        // Increment fence signal.
        uint64_t signal_value = m_global_fence->update_signaled_value();

        // Signal it from device.
        rhi::IFence* fences[] = {m_global_fence->rhi_fence()};
        uint64_t fence_values[] = {signal_value};
        rhi::SubmitDesc submit_desc{
            .signalFences = fences,
            .signalFenceValues = fence_values,
            .signalFenceCount = 1,
            .cudaStream = cuda_stream,
        };
        SLANG_RHI_CALL(m_rhi_graphics_queue->submit(submit_desc), this);

        // Wait for it on CUDA.
        m_cuda_semaphore->wait(m_global_fence->signaled_value(), CUstream(cuda_stream));
    }
}

void Device::flush_print()
{
    if (m_debug_printer)
        m_debug_printer->flush();
}

std::string Device::flush_print_to_string()
{
    return m_debug_printer ? m_debug_printer->flush_to_string() : "";
}

void Device::wait()
{
    wait_for_idle();
}

void Device::upload_buffer_data(Buffer* buffer, size_t offset, size_t size, const void* data)
{
    auto command_encoder = create_command_encoder();
    command_encoder->upload_buffer_data(buffer, offset, size, data);
    submit_command_buffer(command_encoder->finish());
}

void Device::read_buffer_data(const Buffer* buffer, void* data, size_t size, size_t offset)
{
    SGL_CHECK_NOT_NULL(buffer);
    SGL_CHECK(offset + size <= buffer->size(), "Buffer read is out of bounds");
    SGL_CHECK_NOT_NULL(data);

    SLANG_RHI_CALL(m_rhi_device->readBuffer(buffer->rhi_buffer(), offset, size, data), this);
}

void Device::upload_texture_data(
    Texture* texture,
    SubresourceRange subresource_range,
    uint3 offset,
    uint3 extent,
    std::span<SubresourceData> subresource_data
)
{
    ref<CommandEncoder> command_encoder = create_command_encoder();
    command_encoder->upload_texture_data(texture, subresource_range, offset, extent, subresource_data);
    submit_command_buffer(command_encoder->finish());
}

void Device::upload_texture_data(Texture* texture, uint32_t layer, uint32_t mip, SubresourceData subresource_data)
{
    ref<CommandEncoder> command_encoder = create_command_encoder();
    command_encoder->upload_texture_data(texture, layer, mip, subresource_data);
    submit_command_buffer(command_encoder->finish());
}

OwnedSubresourceData Device::read_texture_data(const Texture* texture, uint32_t layer, uint32_t mip)
{
    SGL_CHECK_NOT_NULL(texture);
    SGL_CHECK_LT(layer, texture->layer_count());
    SGL_CHECK_LT(mip, texture->mip_count());

    // Query layout information.
    rhi::SubresourceLayout rhi_layout;
    SLANG_RHI_CALL(texture->rhi_texture()->getSubresourceLayout(mip, &rhi_layout), this);

    // Setup owned sub resource data that can contain the results.
    OwnedSubresourceData subresource_data;
    subresource_data.owned_data = std::make_unique<uint8_t[]>(rhi_layout.sizeInBytes);
    subresource_data.data = subresource_data.owned_data.get();
    subresource_data.size = rhi_layout.sizeInBytes;
    subresource_data.row_pitch = rhi_layout.rowPitch;
    subresource_data.slice_pitch = rhi_layout.slicePitch;

    // Read texture data.
    SLANG_RHI_CALL(
        m_rhi_device->readTexture(texture->rhi_texture(), layer, mip, rhi_layout, subresource_data.owned_data.get()),
        this
    );

    return subresource_data;
}

std::array<NativeHandle, 3> Device::native_handles() const
{
    rhi::DeviceNativeHandles handles = {};
    SLANG_RHI_CALL(m_rhi_device->getNativeDeviceHandles(&handles), this);
    return {NativeHandle(handles.handles[0]), NativeHandle(handles.handles[1]), NativeHandle(handles.handles[2])};
}

NativeHandle Device::get_native_command_queue_handle(CommandQueueType queue) const
{
    SGL_CHECK(queue == CommandQueueType::graphics, "Only graphics queue is supported.");
    rhi::NativeHandle rhi_handle = {};
    SLANG_RHI_CALL(m_rhi_graphics_queue->getNativeHandle(&rhi_handle), this);
    return NativeHandle(rhi_handle);
}

std::vector<AdapterInfo> Device::enumerate_adapters(DeviceType type)
{
    if (type == DeviceType::automatic) {
#if SGL_WINDOWS
        type = DeviceType::d3d12;
#elif SGL_LINUX
        type = DeviceType::vulkan;
#elif SGL_MACOS
        type = DeviceType::metal;
#endif
    }

    std::vector<AdapterInfo> adapters;
    for (uint32_t i = 0;; ++i) {
        rhi::IAdapter* rhi_adapter = rhi::getRHI()->getAdapter(static_cast<rhi::DeviceType>(type), i);
        if (!rhi_adapter)
            break;
        const rhi::AdapterInfo& rhi_info = rhi_adapter->getInfo();
        adapters.push_back(
            AdapterInfo{
                .device_type = static_cast<DeviceType>(rhi_info.deviceType),
                .adapter_type = static_cast<AdapterType>(rhi_info.adapterType),
                .name = rhi_info.name,
                .vendor_id = rhi_info.vendorID,
                .device_id = rhi_info.deviceID,
                .luid = from_rhi(rhi_info.luid),
            }
        );
    }

    return adapters;
}

std::vector<ref<Device>> Device::get_created_devices()
{
    std::lock_guard lock(s_devices_mutex);

    std::vector<ref<Device>> res;
    res.reserve(s_devices.size());
    for (Device* device : s_devices) {
        res.push_back(ref<Device>(device));
    }
    return res;
}

void Device::report_live_objects()
{
    rhi::getRHI()->reportLiveObjects();
}

std::vector<HeapReport> Device::report_heaps()
{
    uint32_t heap_count = 0;
    // First call to get the number of heaps
    SLANG_CALL(m_rhi_device->reportHeaps(nullptr, &heap_count));

    if (heap_count == 0) {
        return {};
    }

    // Allocate buffer for heap reports
    std::vector<rhi::HeapReport> rhi_heap_reports(heap_count);

    // Second call to get the actual heap reports
    SLANG_CALL(m_rhi_device->reportHeaps(rhi_heap_reports.data(), &heap_count));

    // Convert to SGL format
    std::vector<HeapReport> result;
    result.reserve(heap_count);

    for (const auto& rhi_report : rhi_heap_reports) {
        HeapReport sgl_report;
        sgl_report.label = std::string(rhi_report.label);
        sgl_report.num_pages = rhi_report.numPages;
        sgl_report.total_allocated = rhi_report.totalAllocated;
        sgl_report.total_mem_usage = rhi_report.totalMemUsage;
        sgl_report.num_allocations = rhi_report.numAllocations;
        result.push_back(std::move(sgl_report));
    }

    return result;
}

bool Device::enable_agility_sdk()
{
#if SGL_HAS_D3D12 && SGL_HAS_AGILITY_SDK
    std::filesystem::path exe_dir = platform::executable_directory();
    std::filesystem::path sdk_dir = platform::runtime_directory() / SLANG_RHI_AGILITY_SDK_PATH;

    // Agility SDK can only be loaded from a relative path to the executable.
    // Make sure both paths use the same drive letter.
    if (std::tolower(exe_dir.string()[0]) != std::tolower(sdk_dir.string()[0])) {
        log_warn(
            "Cannot enable D3D12 Agility SDK: "
            "Executable directory \"{}\" is not on the same drive as the SDK directory \"{}\".",
            exe_dir,
            sdk_dir
        );
        return false;
    }

    // Get relative path and make sure there is the required trailing path delimiter.
    auto rel_path = std::filesystem::relative(sdk_dir, exe_dir) / "";

    // Load D3D12 library.
    LoadLibraryA("d3d12.dll");
    HMODULE handle = GetModuleHandleA("d3d12.dll");

    // Get the D3D12GetInterface procedure.
    typedef HRESULT(WINAPI * D3D12GetInterfaceFn)(REFCLSID rclsid, REFIID riid, void** ppvDebug);
    D3D12GetInterfaceFn pD3D12GetInterface
        = handle ? (D3D12GetInterfaceFn)GetProcAddress(handle, "D3D12GetInterface") : nullptr;
    if (!pD3D12GetInterface) {
        log_warn(
            "Cannot enable D3D12 Agility SDK: "
            "Failed to get D3D12GetInterface."
        );
        return false;
    }

    // Local definition of CLSID_D3D12SDKConfiguration from d3d12.h
    const GUID CLSID_D3D12SDKConfiguration__
        = {0x7cda6aca, 0xa03e, 0x49c8, {0x94, 0x58, 0x03, 0x34, 0xd2, 0x0e, 0x07, 0xce}};
    // Get the D3D12SDKConfiguration interface.
    _COM_SMARTPTR_TYPEDEF(ID3D12SDKConfiguration, __uuidof(ID3D12SDKConfiguration));
    ID3D12SDKConfigurationPtr pD3D12SDKConfiguration;
    if (!SUCCEEDED(pD3D12GetInterface(CLSID_D3D12SDKConfiguration__, IID_PPV_ARGS(&pD3D12SDKConfiguration)))) {
        log_warn(
            "Cannot enable D3D12 Agility SDK: "
            "Failed to get D3D12SDKConfiguration interface."
        );
        return false;
    }

    // Set the SDK version and path.
    if (!SUCCEEDED(pD3D12SDKConfiguration->SetSDKVersion(SLANG_RHI_AGILITY_SDK_VERSION, rel_path.string().c_str()))) {
        log_warn(
            "Cannot enable D3D12 Agility SDK: "
            "Calling SetSDKVersion failed."
        );
        return false;
    }

    return true;
#endif
    return false;
}

std::string Device::to_string() const
{
    return fmt::format(
        "Device(\n"
        "  type = {},\n"
        "  adapter_name = \"{}\",\n"
        "  adapter_luid = {},\n"
        "  enable_debug_layers = {},\n"
        "  enable_rhi_validation = {},\n"
        "  enable_ray_tracing_validation = {},\n"
        "  enable_aftermath = {},\n"
        "  enable_cuda_interop = {},\n"
        "  enable_print = {},\n"
        "  enable_hot_reload = {},\n"
        "  enable_compilation_reports = {},\n"
        "  pipeline_compilation_mode = {},\n"
        "  module_cache_path = \"{}\",\n"
        "  shader_cache_path = \"{}\"\n"
        ")",
        m_info.type,
        m_info.adapter_name,
        string::hexlify(m_info.adapter_luid),
        m_desc.enable_debug_layers,
        m_desc.enable_rhi_validation,
        m_desc.enable_ray_tracing_validation,
        m_desc.enable_aftermath,
        m_desc.enable_cuda_interop,
        m_desc.enable_print,
        m_desc.enable_hot_reload,
        m_desc.enable_compilation_reports,
        m_desc.pipeline_compilation_mode,
        m_module_cache_path,
        m_shader_cache_path
    );
}

Blitter* Device::_blitter()
{
    if (!m_blitter)
        m_blitter = ref(new Blitter(this));
    return m_blitter;
}

void Device::_register_device_child(DeviceChild* device_child)
{
    std::lock_guard lock(m_device_children_mutex);
    m_device_children.insert(device_child);
}

void Device::_unregister_device_child(DeviceChild* device_child)
{
    std::lock_guard lock(m_device_children_mutex);
    m_device_children.erase(device_child);
}

DeviceCallbackID Device::register_device_close_callback(DeviceCloseCallback callback)
{
    return m_device_close_callbacks.register_callback(_allocate_callback_id(), std::move(callback));
}

void Device::unregister_device_close_callback(DeviceCallbackID id)
{
    m_device_close_callbacks.unregister_callback(id);
}

DeviceCallbackID Device::register_shader_hot_reload_callback(ShaderHotReloadCallback callback)
{
    return m_shader_hot_reload_callbacks.register_callback(_allocate_callback_id(), std::move(callback));
}

void Device::unregister_shader_hot_reload_callback(DeviceCallbackID id)
{
    m_shader_hot_reload_callbacks.unregister_callback(id);
}

DeviceCallbackID Device::register_command_recording_submitted_callback(CommandRecordingSubmittedCallback callback)
{
    return m_command_recording_submitted_callbacks.register_callback(_allocate_callback_id(), std::move(callback));
}

void Device::unregister_command_recording_submitted_callback(DeviceCallbackID id)
{
    m_command_recording_submitted_callbacks.unregister_callback(id);
}

DeviceCallbackID Device::register_command_recording_discarded_callback(CommandRecordingDiscardedCallback callback)
{
    return m_command_recording_discarded_callbacks.register_callback(_allocate_callback_id(), std::move(callback));
}

void Device::unregister_command_recording_discarded_callback(DeviceCallbackID id)
{
    m_command_recording_discarded_callbacks.unregister_callback(id);
}

void Device::_on_hot_reload()
{
    if (m_builtin_layout)
        reload_builtin_layout();

    ShaderHotReloadEvent event;
    m_shader_hot_reload_callbacks.notify(event);
}

DeviceCallbackID Device::_allocate_callback_id()
{
    return m_next_callback_id.fetch_add(1, std::memory_order_relaxed);
}

CommandRecordingID Device::_allocate_command_recording_id()
{
    return s_next_command_recording_id.fetch_add(1, std::memory_order_relaxed);
}

void Device::_notify_command_recording_submitted(
    CommandRecordingID id,
    CommandBuffer* command_buffer,
    uint64_t submit_id
)
{
    CommandRecordingSubmittedEvent event{
        .device = this,
        .id = id,
        .command_buffer = command_buffer,
        .submit_id = submit_id,
    };
    m_command_recording_submitted_callbacks.notify(event);
}

void Device::_notify_command_recording_discarded(CommandRecordingID id) noexcept
{
    CommandRecordingDiscardedEvent event{
        .device = this,
        .id = id,
    };
    // Destructor callbacks must not throw. Escaping exceptions terminate at this noexcept boundary.
    m_command_recording_discarded_callbacks.notify(event);
}

std::array<NativeHandle, 3> get_cuda_current_context_native_handles()
{
    std::array<NativeHandle, 3> handles;

    CUcontext cu_context;
    SGL_CHECK(rhiCudaDriverApiInit(), "Failed to initialize CUDA driver API.");
    SGL_CU_CHECK(cuCtxGetCurrent(&cu_context));
    SGL_CHECK(cu_context, "No current CUDA context found.");

    CUdevice cu_device;
    SGL_CU_CHECK(cuCtxGetDevice(&cu_device));

    handles[0] = NativeHandle(cu_device);
    handles[1] = NativeHandle(cu_context);

    return handles;
}

// ---------------------------------------------------------------------------
// Thread-local current device stack
// ---------------------------------------------------------------------------

void push_current_device(Device* device)
{
    SGL_CHECK(device != nullptr, "Cannot push a null device.");
    s_tls_current_device_stack.push_back(device);
}

Device* pop_current_device()
{
    SGL_CHECK(
        !s_tls_current_device_stack.empty(),
        "No device to pop. push_current_device()/pop_current_device() mismatch."
    );
    Device* device = s_tls_current_device_stack.back();
    s_tls_current_device_stack.pop_back();
    return device;
}

Device* current_device()
{
    SGL_CHECK(
        !s_tls_current_device_stack.empty(),
        "No current device. Use push_current_device() or DeviceScope to set one."
    );
    return s_tls_current_device_stack.back();
}

// ---------------------------------------------------------------------------
// DeviceScope
// ---------------------------------------------------------------------------

DeviceScope::DeviceScope(Device* device)
    : m_device(device)
{
    push_current_device(device);
}

DeviceScope::~DeviceScope()
{
    if (m_active) {
        SGL_ASSERT(current_device() == m_device);
        pop_current_device();
    }
}

DeviceScope::DeviceScope(DeviceScope&& other) noexcept
    : m_device(other.m_device)
    , m_active(other.m_active)
{
    other.m_device = nullptr;
    other.m_active = false;
}

DeviceScope& DeviceScope::operator=(DeviceScope&& other) noexcept
{
    if (this != &other) {
        if (m_active) {
            SGL_ASSERT(current_device() == m_device);
            pop_current_device();
        }
        m_device = other.m_device;
        m_active = other.m_active;
        other.m_device = nullptr;
        other.m_active = false;
    }
    return *this;
}

// ---------------------------------------------------------------------------
// Free-standing device API functions.
// ---------------------------------------------------------------------------

ref<Surface> create_surface(Window* window)
{
    return current_device()->create_surface(window);
}

ref<Surface> create_surface(WindowHandle window_handle)
{
    return current_device()->create_surface(window_handle);
}

ref<Buffer> create_buffer(BufferDesc desc)
{
    return current_device()->create_buffer(std::move(desc));
}

ref<BufferView> create_buffer_view(Buffer* buffer, BufferViewDesc desc)
{
    return current_device()->create_buffer_view(buffer, std::move(desc));
}

ref<Texture> create_texture(TextureDesc desc)
{
    return current_device()->create_texture(std::move(desc));
}

ref<Texture> create_texture_from_resource(TextureDesc desc, rhi::ITexture* resource)
{
    return current_device()->create_texture_from_resource(std::move(desc), resource);
}

ref<TextureView> create_texture_view(Texture* texture, TextureViewDesc desc)
{
    return current_device()->create_texture_view(texture, std::move(desc));
}

ref<Sampler> create_sampler(SamplerDesc desc)
{
    return current_device()->create_sampler(std::move(desc));
}

ref<Fence> create_fence(FenceDesc desc)
{
    return current_device()->create_fence(std::move(desc));
}

ref<QueryPool> create_query_pool(QueryPoolDesc desc)
{
    return current_device()->create_query_pool(std::move(desc));
}

ref<InputLayout> create_input_layout(InputLayoutDesc desc)
{
    return current_device()->create_input_layout(std::move(desc));
}

AccelerationStructureSizes get_acceleration_structure_sizes(const AccelerationStructureBuildDesc& desc)
{
    return current_device()->get_acceleration_structure_sizes(desc);
}

ref<AccelerationStructure> create_acceleration_structure(AccelerationStructureDesc desc)
{
    return current_device()->create_acceleration_structure(std::move(desc));
}

ref<AccelerationStructureInstanceList> create_acceleration_structure_instance_list(size_t size)
{
    return current_device()->create_acceleration_structure_instance_list(size);
}

MicromapSizes get_micromap_sizes(const MicromapBuildDesc& desc)
{
    return current_device()->get_micromap_sizes(desc);
}

ref<Micromap> create_micromap(MicromapDesc desc)
{
    return current_device()->create_micromap(std::move(desc));
}

ClusterOperationSizes get_cluster_operation_sizes(const ClusterOperationParams& params)
{
    return current_device()->get_cluster_operation_sizes(params);
}

ref<ShaderTable> create_shader_table(ShaderTableDesc desc)
{
    return current_device()->create_shader_table(std::move(desc));
}

size_t get_coop_vec_matrix_size(
    uint32_t rows,
    uint32_t cols,
    CoopVecMatrixLayout layout,
    DataType element_type,
    size_t row_col_stride
)
{
    return current_device()->get_coop_vec_matrix_size(rows, cols, layout, element_type, row_col_stride);
}

CoopVecMatrixDesc create_coop_vec_matrix_desc(
    uint32_t rows,
    uint32_t cols,
    CoopVecMatrixLayout layout,
    DataType element_type,
    size_t offset,
    size_t row_col_stride
)
{
    return current_device()->create_coop_vec_matrix_desc(rows, cols, layout, element_type, offset, row_col_stride);
}

void convert_coop_vec_matrices(
    void* dst,
    size_t dst_size,
    std::span<const CoopVecMatrixDesc> dst_descs,
    const void* src,
    size_t src_size,
    std::span<const CoopVecMatrixDesc> src_descs
)
{
    current_device()->convert_coop_vec_matrices(dst, dst_size, dst_descs, src, src_size, src_descs);
}

void convert_coop_vec_matrix(
    void* dst,
    size_t dst_size,
    const CoopVecMatrixDesc& dst_desc,
    const void* src,
    size_t src_size,
    const CoopVecMatrixDesc& src_desc
)
{
    current_device()->convert_coop_vec_matrix(dst, dst_size, dst_desc, src, src_size, src_desc);
}

ref<SlangSession> create_slang_session(SlangSessionDesc desc)
{
    return current_device()->create_slang_session(std::move(desc));
}

ref<SlangModule> load_module(std::string_view module_name)
{
    return current_device()->load_module(module_name);
}

ref<SlangModule> load_module_from_source(
    std::string_view module_name,
    std::string_view source,
    std::optional<std::filesystem::path> path
)
{
    return current_device()->load_module_from_source(module_name, source, std::move(path));
}

ref<SlangModule> compose_modules(
    std::string_view name,
    std::vector<ref<SlangModule>> modules,
    std::span<const TypeConformance> type_conformances
)
{
    return current_device()->compose_modules(name, std::move(modules), type_conformances);
}

ref<ShaderProgram> link_program(
    std::vector<ref<SlangModule>> modules,
    std::vector<ref<SlangEntryPoint>> entry_points,
    std::optional<SlangLinkOptions> link_options
)
{
    return current_device()->link_program(std::move(modules), std::move(entry_points), std::move(link_options));
}

ref<ShaderProgram> load_program(
    std::string_view module_name,
    std::vector<std::string_view> entry_point_names,
    std::optional<std::string_view> additional_source,
    std::optional<SlangLinkOptions> link_options
)
{
    return current_device()
        ->load_program(module_name, std::move(entry_point_names), additional_source, std::move(link_options));
}

ref<ShaderObject> create_root_shader_object(const ShaderProgram* shader_program)
{
    return current_device()->create_root_shader_object(shader_program);
}

ref<ShaderObject> create_shader_object(const TypeLayoutReflection* type_layout)
{
    return current_device()->create_shader_object(type_layout);
}

ref<ShaderObject> create_shader_object(ReflectionCursor cursor)
{
    return current_device()->create_shader_object(std::move(cursor));
}

ref<ComputePipeline> create_compute_pipeline(ComputePipelineDesc desc)
{
    return current_device()->create_compute_pipeline(std::move(desc));
}

ref<RenderPipeline> create_render_pipeline(RenderPipelineDesc desc)
{
    return current_device()->create_render_pipeline(std::move(desc));
}

ref<RayTracingPipeline> create_ray_tracing_pipeline(RayTracingPipelineDesc desc)
{
    return current_device()->create_ray_tracing_pipeline(std::move(desc));
}

ref<ComputeKernel> create_compute_kernel(ComputeKernelDesc desc)
{
    return current_device()->create_compute_kernel(std::move(desc));
}

ref<CommandEncoder> create_command_encoder(CommandQueueType queue)
{
    return current_device()->create_command_encoder(queue);
}


} // namespace sgl
