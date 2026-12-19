// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "nanobind.h"
#include "compilation_report.h"

#include "sgl/device/device.h"
#include "sgl/device/reflection.h"
#include "sgl/device/sampler.h"
#include "sgl/device/fence.h"
#include "sgl/device/resource.h"
#include "sgl/device/pipeline.h"
#include "sgl/device/kernel.h"
#include "sgl/device/raytracing.h"
#include "sgl/device/query.h"
#include "sgl/device/input_layout.h"
#include "sgl/device/surface.h"
#include "sgl/device/shader.h"
#include "sgl/device/command.h"
#include "sgl/device/hot_reload.h"

#include "sgl/core/window.h"

#include <algorithm>

namespace sgl {

/// Helper class for Python context manager support.
/// Used with: `with device.cuda_context_scope(): ...`
class CudaContextScope {
public:
    CudaContextScope(ref<Device> device)
        : m_device(std::move(device))
    {
    }

    // Prevent copying (could cause double pop)
    CudaContextScope(const CudaContextScope&) = delete;
    CudaContextScope& operator=(const CudaContextScope&) = delete;

    // Allow moving
    CudaContextScope(CudaContextScope&&) = default;
    CudaContextScope& operator=(CudaContextScope&&) = default;

    CudaContextScope* enter()
    {
        m_device->push_cuda_context();
        return this;
    }

    void exit(nb::object /*exc_type*/, nb::object /*exc_val*/, nb::object /*exc_tb*/) { m_device->pop_cuda_context(); }

private:
    ref<Device> m_device;
};

SGL_DICT_TO_DESC_BEGIN(DeviceDesc)
SGL_DICT_TO_DESC_FIELD(type, DeviceType)
SGL_DICT_TO_DESC_FIELD(enable_debug_layers, bool)
SGL_DICT_TO_DESC_FIELD(debug_layers_log_level, LogLevel)
SGL_DICT_TO_DESC_FIELD(enable_rhi_validation, bool)
SGL_DICT_TO_DESC_FIELD(rhi_validation_log_level, LogLevel)
SGL_DICT_TO_DESC_FIELD(enable_ray_tracing_validation, bool)
SGL_DICT_TO_DESC_FIELD(enable_aftermath, bool)
SGL_DICT_TO_DESC_FIELD(enable_cuda_interop, bool)
SGL_DICT_TO_DESC_FIELD(enable_cuda_launch_from_gfx, bool)
SGL_DICT_TO_DESC_FIELD(enable_ray_tracing, bool)
SGL_DICT_TO_DESC_FIELD(enable_print, bool)
SGL_DICT_TO_DESC_FIELD(enable_hot_reload, bool)
SGL_DICT_TO_DESC_FIELD(enable_compilation_reports, bool)
SGL_DICT_TO_DESC_FIELD(pipeline_compilation_mode, PipelineCompilationMode)
SGL_DICT_TO_DESC_FIELD(adapter_luid, AdapterLUID)
SGL_DICT_TO_DESC_FIELD(compiler_options, SlangCompilerOptions)
SGL_DICT_TO_DESC_FIELD(prefetch_modules, std::vector<std::string>)
SGL_DICT_TO_DESC_FIELD(module_cache_path, std::filesystem::path)
SGL_DICT_TO_DESC_FIELD(shader_cache_path, std::filesystem::path)
SGL_DICT_TO_DESC_FIELD(shader_cache_size, size_t)
SGL_DICT_TO_DESC_FIELD_CUSTOM(existing_device_handles, (nb::cast<std::array<NativeHandle, 3>>(v)))
SGL_DICT_TO_DESC_FIELD(label, std::string)
SGL_DICT_TO_DESC_FIELD(bindless_options, BindlessDesc)
SGL_DICT_TO_DESC_FIELD(additional_vulkan_instance_extensions, std::vector<std::string>)
SGL_DICT_TO_DESC_FIELD(additional_vulkan_device_extensions, std::vector<std::string>)
SGL_DICT_TO_DESC_END()

// Utility functions for doing CoopVec conversions between ndarrays
template<typename... Args>
static bool ndarray_is_row_maj(const nb::ndarray<Args...>& array)
{
    return array.ndim() == 2 && (array.stride(0) == int64_t(array.shape(1)) && array.stride(1) == 1);
}
template<typename... Args>
static bool ndarray_is_col_maj(const nb::ndarray<Args...>& array)
{
    return array.ndim() == 2 && (array.stride(0) == 1 && array.stride(1) == int64_t(array.shape(0)));
}

template<typename... Args>
static void coopvec_check_ndarray(const nb::ndarray<Args...>& array)
{
    DataType dtype = dtype_to_data_type(array.dtype());
    SGL_CHECK(dtype != DataType::void_ && dtype != DataType::bool_, "Invalid CoopVec element type \"%d\"", dtype);
    if (array.ndim() == 1)
        return; // 1D arrays are always ok
    SGL_CHECK(array.ndim() == 2, "Expected 2-dimensional array (received ndim = %d)", array.ndim());
    SGL_CHECK(ndarray_is_row_maj(array) || ndarray_is_col_maj(array), "2D arrays must be row or column major");
}
template<typename... Args>
static CoopVecMatrixLayout
coopvec_get_ndarray_matrix_layout(const nb::ndarray<Args...>& array, std::optional<CoopVecMatrixLayout> hint)
{
    if (hint)
        return hint.value();
    if (ndarray_is_row_maj(array))
        return CoopVecMatrixLayout::row_major;
    if (ndarray_is_col_maj(array))
        return CoopVecMatrixLayout::column_major;
    SGL_THROW("Require a 2D row major/column major array when no explicit matrix layout is given");
}
template<typename... Args>
static CoopVecMatrixDesc
coopvec_get_ndarray_matrix_desc(const nb::ndarray<Args...>& array, std::optional<CoopVecMatrixLayout> layout_hint)
{
    coopvec_check_ndarray(array);

    CoopVecMatrixDesc desc;
    desc.size = array.nbytes();
    desc.layout = coopvec_get_ndarray_matrix_layout(array, layout_hint);
    desc.element_type = dtype_to_data_type(array.dtype());
    desc.rows = array.ndim() > 0 ? uint32_t(array.shape(0)) : 0;
    desc.cols = array.ndim() > 1 ? uint32_t(array.shape(1)) : 0;
    desc.row_col_stride = detail::compute_coop_vec_row_col_stride(desc.rows, desc.cols, desc.element_type, desc.layout);
    return desc;
}

inline void convert_coop_vec_matrix_ndarray(
    Device* device,
    nb::ndarray<nb::device::cpu> dst,
    nb::ndarray<nb::device::cpu> src,
    std::optional<CoopVecMatrixLayout> dst_layout,
    std::optional<CoopVecMatrixLayout> src_layout
)
{
    CoopVecMatrixDesc dst_desc = coopvec_get_ndarray_matrix_desc(dst, dst_layout);
    CoopVecMatrixDesc src_desc = coopvec_get_ndarray_matrix_desc(src, src_layout);

    if (src.ndim() == 2 && dst.ndim() == 2) {
        SGL_CHECK(
            src_desc.rows == dst_desc.rows && src_desc.cols == dst_desc.cols,
            "Array shapes of src and dst do not match ((%d, %d) != (%d, %d))",
            src_desc.rows,
            src_desc.cols,
            dst_desc.rows,
            dst_desc.cols
        );
    } else if (src.ndim() == 2) {
        dst_desc.rows = src_desc.rows;
        dst_desc.cols = src_desc.cols;
        dst_desc.row_col_stride = detail::compute_coop_vec_row_col_stride(
            dst_desc.rows,
            dst_desc.cols,
            dst_desc.element_type,
            dst_desc.layout
        );
    } else if (dst.ndim() == 2) {
        src_desc.rows = dst_desc.rows;
        src_desc.cols = dst_desc.cols;
        src_desc.row_col_stride = detail::compute_coop_vec_row_col_stride(
            src_desc.rows,
            src_desc.cols,
            src_desc.element_type,
            src_desc.layout
        );
    } else {
        SGL_THROW("At least one of src or dst must be a 2D array");
    }

    device->convert_coop_vec_matrix(dst.data(), dst.nbytes(), dst_desc, src.data(), src.nbytes(), src_desc);
}

/// Helper for create_buffer kwargs binding (shared by Device and free-standing).
static ref<Buffer> create_buffer_from_kwargs(
    Device* device,
    size_t size,
    size_t element_count,
    size_t struct_size,
    nb::object resource_type_layout,
    Format format,
    MemoryType memory_type,
    BufferUsage usage,
    ResourceState default_state,
    std::string label,
    std::optional<nb::ndarray<nb::numpy>> data
)
{
    if (data) {
        SGL_CHECK(is_ndarray_contiguous(*data), "Data is not contiguous.");
    }

    ref<const TypeLayoutReflection> resolved_resource_type_layout;
    if (!resource_type_layout.is_none()) {
        // Note: nanobind can't try cast to a ref counted pointer, however the reflection
        // cursor code below needs to ensure it maintains a reference to the type layout if
        // returned, so we attempt to convert to the raw ptr here, and then immediately
        // store it in a local ref counted ptr.
        if (const TypeLayoutReflection* resolved_struct_type_ptr;
            nb::try_cast(resource_type_layout, resolved_struct_type_ptr)) {
            resolved_resource_type_layout = ref<const TypeLayoutReflection>(resolved_struct_type_ptr);
        }
        // If this is a reflection cursor, get type layout from it
        else if (ReflectionCursor reflection_cursor; nb::try_cast(resource_type_layout, reflection_cursor)) {
            resolved_resource_type_layout = reflection_cursor.type_layout();
        }
        // Otherwise we got an invalid type
        else {
            throw nb::type_error("Expected a TypeLayoutReflection or ReflectionCursor for 'resource_type_layout'");
        }
        if (resolved_resource_type_layout->kind() != TypeReflection::Kind::resource
            || resolved_resource_type_layout->type()->resource_shape()
                != TypeReflection::ResourceShape::structured_buffer) {
            throw nb::type_error("Expected a TypeLayoutReflection of a structured buffer for 'resource_type_layout'");
        }
    }

    return device->create_buffer({
        .size = size,
        .element_count = element_count,
        .struct_size = struct_size,
        .resource_type_layout = resolved_resource_type_layout,
        .format = format,
        .memory_type = memory_type,
        .usage = usage,
        .default_state = default_state,
        .label = std::move(label),
        .data = data ? data->data() : nullptr,
        .data_size = data ? data->nbytes() : 0,
    });
}

/// Helper for create_texture kwargs binding (shared by Device and free-standing).
static ref<Texture> create_texture_from_kwargs(
    Device* device,
    TextureType type,
    Format format,
    uint32_t width,
    uint32_t height,
    uint32_t depth,
    uint32_t array_length,
    uint32_t mip_count,
    uint32_t sample_count,
    uint32_t sample_quality,
    MemoryType memory_type,
    TextureUsage usage,
    ResourceState default_state,
    ref<Sampler> sampler,
    std::string label,
    std::optional<nb::ndarray<nb::numpy>> data
)
{
    SubresourceData subresourceData[1];
    if (data) {
        SGL_CHECK(array_length == 1, "Texture arrays cannot be populated on construction - use upload_texture_data");
        SGL_CHECK(
            type != TextureType::texture_cube && type != TextureType::texture_cube_array,
            "Cube textures cannot be populated on construction - use upload_texture_data"
        );
        SGL_CHECK(is_ndarray_contiguous(*data), "Data is not contiguous.");
        subresourceData[0].data = data->data();
        subresourceData[0].size = data->nbytes();
        subresourceData[0].slice_pitch = subresourceData[0].size / depth;
        subresourceData[0].row_pitch = subresourceData[0].slice_pitch / height;
    }
    return device->create_texture({
        .type = type,
        .format = format,
        .width = width,
        .height = height,
        .depth = depth,
        .array_length = array_length,
        .mip_count = mip_count,
        .sample_count = sample_count,
        .sample_quality = sample_quality,
        .memory_type = memory_type,
        .usage = usage,
        .default_state = default_state,
        .sampler = std::move(sampler),
        .label = std::move(label),
        .data = data ? subresourceData : std::span<SubresourceData>(),
    });
}

} // namespace sgl

namespace {
std::vector<std::filesystem::path> g_default_slang_include_paths;

/// Prepend the registered default slangpy include paths (deduped, defaults first) so that
/// `import slangpy;` resolves without callers manually adding SHADER_PATH. Registered once from
/// slangpy/__init__.py and applied unconditionally (independent of add_default_include_paths) at
/// the two `Device` constructors and `Device.create_slang_session`.
void prepend_default_slang_include_paths(sgl::SlangCompilerOptions& options)
{
    if (g_default_slang_include_paths.empty())
        return;
    std::vector<std::filesystem::path> merged;
    merged.reserve(g_default_slang_include_paths.size() + options.include_paths.size());
    auto add_unique = [&merged](const std::vector<std::filesystem::path>& paths)
    {
        for (const std::filesystem::path& path : paths)
            if (std::find(merged.begin(), merged.end(), path) == merged.end())
                merged.push_back(path);
    };
    add_unique(g_default_slang_include_paths);
    add_unique(options.include_paths);
    options.include_paths = std::move(merged);
}
} // namespace

namespace {

NB_NOINLINE void bind_device_descriptors(nb::module_& m)
{
    using namespace sgl;

    nb::sgl_enum<AdapterType>(m, "AdapterType");

    nb::class_<AdapterInfo>(m, "AdapterInfo", D(AdapterInfo))
        .def_ro("device_type", &AdapterInfo::device_type, D(AdapterInfo, device_type))
        .def_ro("adapter_type", &AdapterInfo::adapter_type, D(AdapterInfo, adapter_type))
        .def_ro("name", &AdapterInfo::name, D(AdapterInfo, name))
        .def_ro("vendor_id", &AdapterInfo::vendor_id, D(AdapterInfo, vendor_id))
        .def_ro("device_id", &AdapterInfo::device_id, D(AdapterInfo, device_id))
        .def_ro("luid", &AdapterInfo::luid, D(AdapterInfo, luid))
        .def("__repr__", &AdapterInfo::to_string);

    nb::class_<BindlessDesc>(m, "BindlessDesc", D(BindlessDesc))
        .def_rw("buffer_count", &BindlessDesc::buffer_count, D(BindlessDesc, buffer_count))
        .def_rw("texture_count", &BindlessDesc::texture_count, D(BindlessDesc, texture_count))
        .def_rw("sampler_count", &BindlessDesc::sampler_count, D(BindlessDesc, sampler_count))
        .def_rw(
            "acceleration_structure_count",
            &BindlessDesc::acceleration_structure_count,
            D(BindlessDesc, acceleration_structure_count)
        )
        .def(
            "__init__",
            [](BindlessDesc* self,
               std::optional<uint32_t> buffer_count,
               std::optional<uint32_t> texture_count,
               std::optional<uint32_t> sampler_count,
               std::optional<uint32_t> acceleration_structure_count)
            {
                new (self) BindlessDesc();
                if (buffer_count)
                    self->buffer_count = *buffer_count;
                if (texture_count)
                    self->texture_count = *texture_count;
                if (sampler_count)
                    self->sampler_count = *sampler_count;
                if (acceleration_structure_count)
                    self->acceleration_structure_count = *acceleration_structure_count;
            },
            "buffer_count"_a = nb::none(),
            "texture_count"_a = nb::none(),
            "sampler_count"_a = nb::none(),
            "acceleration_structure_count"_a = nb::none()
        );

    nb::sgl_enum<DeviceType>(m, "DeviceType");
    nb::sgl_enum<PipelineCompilationMode>(m, "PipelineCompilationMode");

    nb::class_<DeviceDesc>(m, "DeviceDesc", D(DeviceDesc))
        .def(nb::init<>())
        .def(nb::init<const DeviceDesc&>(), "desc"_a)
        .def(
            "__init__",
            [](DeviceDesc* self, nb::dict dict)
            {
                new (self) DeviceDesc(dict_to_DeviceDesc(dict));
            }
        )
        .def_rw("type", &DeviceDesc::type, D(DeviceDesc, type))
        .def_rw("enable_debug_layers", &DeviceDesc::enable_debug_layers, D(DeviceDesc, enable_debug_layers))
        .def_rw("debug_layers_log_level", &DeviceDesc::debug_layers_log_level, D(DeviceDesc, debug_layers_log_level))
        .def_rw("enable_rhi_validation", &DeviceDesc::enable_rhi_validation, D(DeviceDesc, enable_rhi_validation))
        .def_rw(
            "rhi_validation_log_level",
            &DeviceDesc::rhi_validation_log_level,
            D(DeviceDesc, rhi_validation_log_level)
        )
        .def_rw(
            "enable_ray_tracing_validation",
            &DeviceDesc::enable_ray_tracing_validation,
            D(DeviceDesc, enable_ray_tracing_validation)
        )
        .def_rw("enable_aftermath", &DeviceDesc::enable_aftermath, D(DeviceDesc, enable_aftermath))
        .def_rw("enable_cuda_interop", &DeviceDesc::enable_cuda_interop, D(DeviceDesc, enable_cuda_interop))
        .def_rw(
            "enable_cuda_launch_from_gfx",
            &DeviceDesc::enable_cuda_launch_from_gfx,
            D(DeviceDesc, enable_cuda_launch_from_gfx)
        )
        .def_rw("enable_ray_tracing", &DeviceDesc::enable_ray_tracing, D(DeviceDesc, enable_ray_tracing))
        .def_rw("enable_print", &DeviceDesc::enable_print, D(DeviceDesc, enable_print))
        .def_rw("enable_hot_reload", &DeviceDesc::enable_hot_reload, D(DeviceDesc, adapter_luid))
        .def_rw(
            "enable_compilation_reports",
            &DeviceDesc::enable_compilation_reports,
            D(DeviceDesc, enable_compilation_reports)
        )
        .def_rw(
            "pipeline_compilation_mode",
            &DeviceDesc::pipeline_compilation_mode,
            D(DeviceDesc, pipeline_compilation_mode)
        )
        .def_rw("adapter_luid", &DeviceDesc::adapter_luid, D(DeviceDesc, adapter_luid))
        .def_rw("compiler_options", &DeviceDesc::compiler_options, D(DeviceDesc, compiler_options))
        .def_rw("bindless_options", &DeviceDesc::bindless_options, D(DeviceDesc, bindless_options))
        .def_rw("prefetch_modules", &DeviceDesc::prefetch_modules, D(DeviceDesc, prefetch_modules))
        .def_rw("module_cache_path", &DeviceDesc::module_cache_path, D(DeviceDesc, module_cache_path))
        .def_rw("shader_cache_path", &DeviceDesc::shader_cache_path, D(DeviceDesc, shader_cache_path))
        .def_rw("shader_cache_size", &DeviceDesc::shader_cache_size, D(DeviceDesc, shader_cache_size))
        .def_rw("existing_device_handles", &DeviceDesc::existing_device_handles, D(DeviceDesc, existing_device_handles))
        .def_rw(
            "additional_vulkan_instance_extensions",
            &DeviceDesc::additional_vulkan_instance_extensions,
            D(DeviceDesc, additional_vulkan_instance_extensions)
        )
        .def_rw(
            "additional_vulkan_device_extensions",
            &DeviceDesc::additional_vulkan_device_extensions,
            D(DeviceDesc, additional_vulkan_device_extensions)
        )
        .def_rw("label", &DeviceDesc::label, D(DeviceDesc, label));

    nb::implicitly_convertible<nb::dict, DeviceDesc>();
}

NB_NOINLINE void bind_device_info_types(nb::module_& m)
{
    using namespace sgl;

    nb::class_<DeviceLimits>(m, "DeviceLimits", D(DeviceLimits))
        .def_ro(
            "max_texture_dimension_1d",
            &DeviceLimits::max_texture_dimension_1d,
            D(DeviceLimits, max_texture_dimension_1d)
        )
        .def_ro(
            "max_texture_dimension_2d",
            &DeviceLimits::max_texture_dimension_2d,
            D(DeviceLimits, max_texture_dimension_2d)
        )
        .def_ro(
            "max_texture_dimension_3d",
            &DeviceLimits::max_texture_dimension_3d,
            D(DeviceLimits, max_texture_dimension_3d)
        )
        .def_ro(
            "max_texture_dimension_cube",
            &DeviceLimits::max_texture_dimension_cube,
            D(DeviceLimits, max_texture_dimension_cube)
        )
        .def_ro("max_texture_layers", &DeviceLimits::max_texture_layers, D(DeviceLimits, max_texture_layers))
        .def_ro(
            "max_vertex_input_elements",
            &DeviceLimits::max_vertex_input_elements,
            D(DeviceLimits, max_vertex_input_elements)
        )
        .def_ro(
            "max_vertex_input_element_offset",
            &DeviceLimits::max_vertex_input_element_offset,
            D(DeviceLimits, max_vertex_input_element_offset)
        )
        .def_ro("max_vertex_streams", &DeviceLimits::max_vertex_streams, D(DeviceLimits, max_vertex_streams))
        .def_ro(
            "max_vertex_stream_stride",
            &DeviceLimits::max_vertex_stream_stride,
            D(DeviceLimits, max_vertex_stream_stride)
        )
        .def_ro(
            "max_compute_threads_per_group",
            &DeviceLimits::max_compute_threads_per_group,
            D(DeviceLimits, max_compute_threads_per_group)
        )
        .def_ro(
            "max_compute_thread_group_size",
            &DeviceLimits::max_compute_thread_group_size,
            D(DeviceLimits, max_compute_thread_group_size)
        )
        .def_ro(
            "max_compute_dispatch_thread_groups",
            &DeviceLimits::max_compute_dispatch_thread_groups,
            D(DeviceLimits, max_compute_dispatch_thread_groups)
        )
        .def_ro("min_wave_size", &DeviceLimits::min_wave_size, D(DeviceLimits, min_wave_size))
        .def_ro("max_wave_size", &DeviceLimits::max_wave_size, D(DeviceLimits, max_wave_size))
        .def_ro("max_viewports", &DeviceLimits::max_viewports, D(DeviceLimits, max_viewports))
        .def_ro(
            "max_viewport_dimensions",
            &DeviceLimits::max_viewport_dimensions,
            D(DeviceLimits, max_viewport_dimensions)
        )
        .def_ro(
            "max_framebuffer_dimensions",
            &DeviceLimits::max_framebuffer_dimensions,
            D(DeviceLimits, max_framebuffer_dimensions)
        )
        .def_ro(
            "max_shader_visible_samplers",
            &DeviceLimits::max_shader_visible_samplers,
            D(DeviceLimits, max_shader_visible_samplers)
        )
        .def_ro(
            "max_entry_point_uniform_size",
            &DeviceLimits::max_entry_point_uniform_size,
            D(DeviceLimits, max_entry_point_uniform_size)
        );

    nb::class_<DeviceInfo>(m, "DeviceInfo", D(DeviceInfo))
        .def_ro("type", &DeviceInfo::type, D(DeviceInfo, type))
        .def_ro("api_name", &DeviceInfo::api_name, D(DeviceInfo, api_name))
        .def_ro("adapter_name", &DeviceInfo::adapter_name, D(DeviceInfo, adapter_name))
        .def_ro("timestamp_frequency", &DeviceInfo::timestamp_frequency, D(DeviceInfo, timestamp_frequency))
        .def_ro("optix_version", &DeviceInfo::optix_version, D(DeviceInfo, optix_version))
        .def_ro("limits", &DeviceInfo::limits, D(DeviceInfo, limits));

    nb::class_<ShaderCacheStats>(m, "ShaderCacheStats", D(ShaderCacheStats))
        .def_ro("entry_count", &ShaderCacheStats::entry_count, D(ShaderCacheStats, entry_count))
        .def_ro("hit_count", &ShaderCacheStats::hit_count, D(ShaderCacheStats, hit_count))
        .def_ro("miss_count", &ShaderCacheStats::miss_count, D(ShaderCacheStats, miss_count));

    nb::class_<HeapReport>(m, "HeapReport", D(HeapReport))
        .def_rw("label", &HeapReport::label, D(HeapReport, label))
        .def_rw("num_pages", &HeapReport::num_pages, D(HeapReport, num_pages))
        .def_rw("total_allocated", &HeapReport::total_allocated, D(HeapReport, total_allocated))
        .def_rw("total_mem_usage", &HeapReport::total_mem_usage, D(HeapReport, total_mem_usage))
        .def_rw("num_allocations", &HeapReport::num_allocations, D(HeapReport, num_allocations))
        .def("__repr__", &HeapReport::to_string);

    nb::class_<CudaContextScope>(
        m,
        "CudaContextScope",
        "Context manager for temporarily switching CUDA contexts.\n\n"
        "Do not instantiate directly; use device.cuda_context_scope() instead."
    )
        .def("__enter__", &CudaContextScope::enter, nb::rv_policy::reference)
        .def("__exit__", &CudaContextScope::exit, "exc_type"_a.none(), "exc_val"_a.none(), "exc_tb"_a.none());
}

NB_NOINLINE void bind_device_events(nb::module_& m)
{
    using namespace sgl;

    nb::class_<ShaderHotReloadEvent>(m, "ShaderHotReloadEvent", D(ShaderHotReloadEvent));

    nb::class_<CommandRecordingSubmittedEvent>(m, "CommandRecordingSubmittedEvent", D(CommandRecordingSubmittedEvent))
        .def_ro("device", &CommandRecordingSubmittedEvent::device, D(CommandRecordingSubmittedEvent, device))
        .def_ro("id", &CommandRecordingSubmittedEvent::id, D(CommandRecordingSubmittedEvent, id))
        .def_ro(
            "command_buffer",
            &CommandRecordingSubmittedEvent::command_buffer,
            D(CommandRecordingSubmittedEvent, command_buffer)
        )
        .def_ro("submit_id", &CommandRecordingSubmittedEvent::submit_id, D(CommandRecordingSubmittedEvent, submit_id));

    nb::class_<CommandRecordingDiscardedEvent>(m, "CommandRecordingDiscardedEvent", D(CommandRecordingDiscardedEvent))
        .def_ro("device", &CommandRecordingDiscardedEvent::device, D(CommandRecordingDiscardedEvent, device))
        .def_ro("id", &CommandRecordingDiscardedEvent::id, D(CommandRecordingDiscardedEvent, id));
}

NB_NOINLINE void bind_device_constructors(nb::class_<sgl::Device, sgl::Object>& device)
{
    using namespace sgl;

    device.def(
        nb::new_(
            [](DeviceType type,
               bool enable_debug_layers,
               LogLevel debug_layers_log_level,
               bool enable_rhi_validation,
               LogLevel rhi_validation_log_level,
               bool enable_ray_tracing_validation,
               bool enable_aftermath,
               bool enable_cuda_interop,
               bool enable_print,
               bool enable_hot_reload,
               bool enable_compilation_reports,
               PipelineCompilationMode pipeline_compilation_mode,
               std::optional<AdapterLUID> adapter_luid,
               std::optional<SlangCompilerOptions> compiler_options,
               std::optional<std::filesystem::path> module_cache_path,
               std::optional<std::filesystem::path> shader_cache_path,
               size_t shader_cache_size,
               std::optional<std::array<NativeHandle, 3>> existing_device_handles,
               std::optional<BindlessDesc> bindless_options,
               std::optional<std::vector<std::string>> additional_vulkan_instance_extensions,
               std::optional<std::vector<std::string>> additional_vulkan_device_extensions,
               bool enable_cuda_launch_from_gfx,
               bool enable_ray_tracing,
               std::string label,
               std::optional<std::vector<std::string>> prefetch_modules)
            {
                SlangCompilerOptions _compiler_options = compiler_options.value_or(SlangCompilerOptions{});
                prepend_default_slang_include_paths(_compiler_options);
                return Device::create({
                    .type = type,
                    .enable_debug_layers = enable_debug_layers,
                    .debug_layers_log_level = debug_layers_log_level,
                    .enable_rhi_validation = enable_rhi_validation,
                    .rhi_validation_log_level = rhi_validation_log_level,
                    .enable_ray_tracing_validation = enable_ray_tracing_validation,
                    .enable_aftermath = enable_aftermath,
                    .enable_cuda_interop = enable_cuda_interop,
                    .enable_cuda_launch_from_gfx = enable_cuda_launch_from_gfx,
                    .enable_ray_tracing = enable_ray_tracing,
                    .enable_print = enable_print,
                    .enable_hot_reload = enable_hot_reload,
                    .enable_compilation_reports = enable_compilation_reports,
                    .pipeline_compilation_mode = pipeline_compilation_mode,
                    .adapter_luid = adapter_luid,
                    .compiler_options = std::move(_compiler_options),
                    .bindless_options = bindless_options.value_or(BindlessDesc{}),
                    .prefetch_modules = prefetch_modules.value_or(std::vector<std::string>{}),
                    .module_cache_path = module_cache_path,
                    .shader_cache_path = shader_cache_path,
                    .shader_cache_size = shader_cache_size,
                    .existing_device_handles = existing_device_handles.value_or(std::array<NativeHandle, 3>()),
                    .additional_vulkan_instance_extensions
                    = additional_vulkan_instance_extensions.value_or(std::vector<std::string>{}),
                    .additional_vulkan_device_extensions
                    = additional_vulkan_device_extensions.value_or(std::vector<std::string>{}),
                    .label = label,
                });
            }
        ),
        "type"_a = DeviceDesc().type,
        "enable_debug_layers"_a = DeviceDesc().enable_debug_layers,
        "debug_layers_log_level"_a = DeviceDesc().debug_layers_log_level,
        "enable_rhi_validation"_a = DeviceDesc().enable_rhi_validation,
        "rhi_validation_log_level"_a = DeviceDesc().rhi_validation_log_level,
        "enable_ray_tracing_validation"_a = DeviceDesc().enable_ray_tracing_validation,
        "enable_aftermath"_a = DeviceDesc().enable_aftermath,
        "enable_cuda_interop"_a = DeviceDesc().enable_cuda_interop,
        "enable_print"_a = DeviceDesc().enable_print,
        "enable_hot_reload"_a = DeviceDesc().enable_hot_reload,
        "enable_compilation_reports"_a = DeviceDesc().enable_compilation_reports,
        "pipeline_compilation_mode"_a = DeviceDesc().pipeline_compilation_mode,
        "adapter_luid"_a.none() = nb::none(),
        "compiler_options"_a.none() = nb::none(),
        "module_cache_path"_a.none() = nb::none(),
        "shader_cache_path"_a.none() = nb::none(),
        "shader_cache_size"_a = DeviceDesc().shader_cache_size,
        "existing_device_handles"_a.none() = nb::none(),
        "bindless_options"_a.none() = nb::none(),
        "additional_vulkan_instance_extensions"_a.none() = nb::none(),
        "additional_vulkan_device_extensions"_a.none() = nb::none(),
        "enable_cuda_launch_from_gfx"_a = DeviceDesc().enable_cuda_launch_from_gfx,
        "enable_ray_tracing"_a = DeviceDesc().enable_ray_tracing,
        "label"_a = DeviceDesc().label,
        "prefetch_modules"_a.none() = nb::none(),
        D(Device, Device)
    );
    device.def(
        nb::new_(
            [](DeviceDesc desc)
            {
                prepend_default_slang_include_paths(desc.compiler_options);
                return Device::create(desc);
            }
        ),
        "desc"_a,
        D(Device, Device)
    );
}

NB_NOINLINE void bind_device_properties(nb::class_<sgl::Device, sgl::Object>& device)
{
    using namespace sgl;

    device.def_prop_ro("desc", &Device::desc, D(Device, desc));
    device.def_prop_ro("info", &Device::info, D(Device, info));
    device.def_prop_ro("shader_cache_stats", &Device::shader_cache_stats, D(Device, shader_cache_stats));
    device.def_prop_ro("features", &Device::features, D(Device, features));
    device.def_prop_ro("capabilities", &Device::capabilities, D(Device, capabilities));
    device.def_prop_ro("supports_cuda_interop", &Device::supports_cuda_interop, D(Device, supports_cuda_interop));
    device.def_prop_ro("native_handles", &Device::native_handles, D(Device, native_handles));
    device.def(
        "set_cuda_context_current",
        &Device::set_cuda_context_current,
        "Set the CUDA context current on the calling thread. No-op for non-CUDA devices.\n\n"
        "Use this when operating from a thread that doesn't have the CUDA context set,\n"
        "or after manually switching to a different context."
    );
    device.def(
        "cuda_context_scope",
        [](ref<Device> self)
        {
            return CudaContextScope(std::move(self));
        },
        "Returns a context manager that pushes/pops the CUDA context.\n\n"
        "Usage:\n"
        "    with device.cuda_context_scope():\n"
        "        # CUDA context is active here\n"
        "        buffer = device.create_buffer(...)\n"
        "    # Previous context is restored\n\n"
        "This is useful for multi-GPU scenarios where you need to temporarily\n"
        "switch to a different device's context."
    );
    device.def(
        "__enter__",
        [](Device* self) -> Device*
        {
            push_current_device(self);
            return self;
        }
    );
    device.def(
        "__exit__",
        [](Device* self, nb::object /*exc_type*/, nb::object /*exc_val*/, nb::object /*exc_tb*/)
        {
            // Only pop if this device is on top of the stack to avoid
            // popping the wrong device when the stack was mutated.
            if (current_device() == self)
                pop_current_device();
        },
        "exc_type"_a.none(),
        "exc_val"_a.none(),
        "exc_tb"_a.none()
    );

    device.def("has_feature", &Device::has_feature, "feature"_a, D(Device, has_feature));
    device.def("has_capability", &Device::has_capability, "capability"_a, D(Device, has_capability));
    device.def("get_format_support", &Device::get_format_support, "format"_a, D(Device, get_format_support));

    device.def_prop_ro("slang_session", &Device::slang_session, D(Device, slang_session));
    device.def("close", &Device::close, D(Device, close));
}

NB_NOINLINE void bind_device_resources(nb::class_<sgl::Device, sgl::Object>& device)
{
    using namespace sgl;

    device.def(
        "create_surface",
        [](Device* self, ref<Window> window)
        {
            return self->create_surface(window);
        },
        "window"_a,
        D(Device, create_surface)
    );
    device.def(
        "create_surface",
        [](Device* self, WindowHandle window_handle)
        {
            return self->create_surface(window_handle);
        },
        "window_handle"_a,
        D(Device, create_surface, 2)
    );
    device.def(
        "create_buffer",
        [](Device* self,
           size_t size,
           size_t element_count,
           size_t struct_size,
           nb::object resource_type_layout,
           Format format,
           MemoryType memory_type,
           BufferUsage usage,
           ResourceState default_state,
           std::string label,
           std::optional<nb::ndarray<nb::numpy>> data)
        {
            return create_buffer_from_kwargs(
                self,
                size,
                element_count,
                struct_size,
                std::move(resource_type_layout),
                format,
                memory_type,
                usage,
                default_state,
                std::move(label),
                std::move(data)
            );
        },
        "size"_a = BufferDesc().size,
        "element_count"_a = BufferDesc().element_count,
        "struct_size"_a = BufferDesc().struct_size,
        "resource_type_layout"_a.none() = nb::none(),
        "format"_a = BufferDesc().format,
        "memory_type"_a = BufferDesc().memory_type,
        "usage"_a = BufferDesc().usage,
        "default_state"_a = BufferDesc().default_state,
        "label"_a = BufferDesc().label,
        "data"_a.none() = nb::none(),
        D(Device, create_buffer)
    );
    device.def("create_buffer", &Device::create_buffer, "desc"_a, D(Device, create_buffer));

    device.def(
        "create_buffer_from_native_handle",
        [](Device* self, const BufferDesc& desc, NativeHandle handle, nb::object owner)
        {
            return self->create_buffer_from_native_handle(desc, handle);
        },
        "desc"_a,
        "handle"_a,
        nb::kw_only(),
        "owner"_a.none() = nb::none(),
        nb::keep_alive<0, 4>(),
        D(Device, create_buffer_from_native_handle)
    );

    device.def(
        "create_texture",
        [](Device* self,
           TextureType type,
           Format format,
           uint32_t width,
           uint32_t height,
           uint32_t depth,
           uint32_t array_length,
           uint32_t mip_count,
           uint32_t sample_count,
           uint32_t sample_quality,
           MemoryType memory_type,
           TextureUsage usage,
           ResourceState default_state,
           ref<Sampler> sampler,
           std::string label,
           std::optional<nb::ndarray<nb::numpy>> data)
        {
            return create_texture_from_kwargs(
                self,
                type,
                format,
                width,
                height,
                depth,
                array_length,
                mip_count,
                sample_count,
                sample_quality,
                memory_type,
                usage,
                default_state,
                std::move(sampler),
                std::move(label),
                std::move(data)
            );
        },
        "type"_a = TextureDesc().type,
        "format"_a = TextureDesc().format,
        "width"_a = TextureDesc().width,
        "height"_a = TextureDesc().height,
        "depth"_a = TextureDesc().depth,
        "array_length"_a = TextureDesc().array_length,
        "mip_count"_a = TextureDesc().mip_count,
        "sample_count"_a = TextureDesc().sample_count,
        "sample_quality"_a = TextureDesc().sample_quality,
        "memory_type"_a = TextureDesc().memory_type,
        "usage"_a = TextureDesc().usage,
        "default_state"_a = TextureDesc().default_state,
        "sampler"_a.none() = nb::none(),
        "label"_a = TextureDesc().label,
        "data"_a.none() = nb::none(),
        D(Device, create_texture)
    );
    device.def("create_texture", &Device::create_texture, "desc"_a, D(Device, create_texture));

    device.def(
        "create_sampler",
        [](Device* self,
           TextureFilteringMode min_filter,
           TextureFilteringMode mag_filter,
           TextureFilteringMode mip_filter,
           TextureReductionOp reduction_op,
           TextureAddressingMode address_u,
           TextureAddressingMode address_v,
           TextureAddressingMode address_w,
           float mip_lod_bias,
           uint32_t max_anisotropy,
           ComparisonFunc comparison_func,
           float4 border_color,
           float min_lod,
           float max_lod,
           std::string label)
        {
            return self->create_sampler({
                .min_filter = min_filter,
                .mag_filter = mag_filter,
                .mip_filter = mip_filter,
                .reduction_op = reduction_op,
                .address_u = address_u,
                .address_v = address_v,
                .address_w = address_w,
                .mip_lod_bias = mip_lod_bias,
                .max_anisotropy = max_anisotropy,
                .comparison_func = comparison_func,
                .border_color = border_color,
                .min_lod = min_lod,
                .max_lod = max_lod,
                .label = std::move(label),
            });
        },
        "min_filter"_a = SamplerDesc().min_filter,
        "mag_filter"_a = SamplerDesc().mag_filter,
        "mip_filter"_a = SamplerDesc().mip_filter,
        "reduction_op"_a = SamplerDesc().reduction_op,
        "address_u"_a = SamplerDesc().address_u,
        "address_v"_a = SamplerDesc().address_v,
        "address_w"_a = SamplerDesc().address_w,
        "mip_lod_bias"_a = SamplerDesc().mip_lod_bias,
        "max_anisotropy"_a = SamplerDesc().max_anisotropy,
        "comparison_func"_a = SamplerDesc().comparison_func,
        "border_color"_a = SamplerDesc().border_color,
        "min_lod"_a = SamplerDesc().min_lod,
        "max_lod"_a = SamplerDesc().max_lod,
        "label"_a = SamplerDesc().label,
        D(Device, create_sampler)
    );
    device.def("create_sampler", &Device::create_sampler, "desc"_a, D(Device, create_sampler));

    device.def(
        "create_fence",
        [](Device* self, uint64_t initial_value, bool shared)
        {
            return self->create_fence({.initial_value = initial_value, .shared = shared});
        },
        "initial_value"_a = FenceDesc().initial_value,
        "shared"_a = FenceDesc().shared,
        D(Device, create_fence)
    );
    device.def("create_fence", &Device::create_fence, "desc"_a, D(Device, create_fence));

    device.def(
        "create_query_pool",
        [](Device* self, QueryType type, uint32_t count)
        {
            return self->create_query_pool({.type = type, .count = count});
        },
        "type"_a,
        "count"_a,
        D(Device, create_query_pool)
    );

    device.def(
        "create_input_layout",
        [](Device* self, std::vector<InputElementDesc> input_elements, std::vector<VertexStreamDesc> vertex_streams)
        {
            return self->create_input_layout({
                .input_elements = std::move(input_elements),
                .vertex_streams = std::move(vertex_streams),
            });
        },
        "input_elements"_a,
        "vertex_streams"_a,
        D(Device, create_input_layout)
    );
    device.def("create_input_layout", &Device::create_input_layout, "desc"_a, D(Device, create_input_layout));
}

NB_NOINLINE void bind_device_commands(nb::class_<sgl::Device, sgl::Object>& device)
{
    using namespace sgl;

    device.def(
        "create_command_encoder",
        &Device::create_command_encoder,
        "queue"_a = CommandQueueType::graphics,
        D(Device, create_command_encoder)
    );
    device.def(
        "submit_command_buffers",
        &Device::submit_command_buffers,
        "command_buffers"_a,
        "wait_fences"_a = std::span<Fence*>(),
        "wait_fence_values"_a = std::span<uint64_t>(),
        "signal_fences"_a = std::span<Fence*>(),
        "signal_fence_values"_a = std::span<uint64_t>(),
        "queue"_a = CommandQueueType::graphics,
        "cuda_stream"_a = NativeHandle(),
        D(Device, submit_command_buffers)
    );
    device.def(
        "submit_command_buffer",
        &Device::submit_command_buffer,
        "command_buffer"_a,
        "queue"_a = CommandQueueType::graphics,
        "cuda_stream"_a = NativeHandle(),
        D(Device, submit_command_buffer)
    );
    device.def(
        "begin_retain_command_buffers",
        &Device::begin_retain_command_buffers,
        D(Device, begin_retain_command_buffers)
    );
    device
        .def("end_retain_command_buffers", &Device::end_retain_command_buffers, D(Device, end_retain_command_buffers));
    device.def(
        "is_retaining_command_buffers",
        &Device::is_retaining_command_buffers,
        D(Device, is_retaining_command_buffers)
    );
    device.def("is_submit_finished", &Device::is_submit_finished, "id"_a, D(Device, is_submit_finished));
    device.def("wait_for_submit", &Device::wait_for_submit, "id"_a, D(Device, wait_for_submit));
    device
        .def("wait_for_idle", &Device::wait_for_idle, "queue"_a = CommandQueueType::graphics, D(Device, wait_for_idle));
}

NB_NOINLINE void bind_device_raytracing(nb::class_<sgl::Device, sgl::Object>& device)
{
    using namespace sgl;

    device.def(
        "get_timestamp_calibration",
        &Device::get_timestamp_calibration,
        "queue"_a = CommandQueueType::graphics,
        D(Device, get_timestamp_calibration)
    );
    device.def(
        "sync_to_cuda",
        [](Device* self, uint64_t cuda_stream)
        {
            self->sync_to_cuda(reinterpret_cast<void*>(cuda_stream));
        },
        "cuda_stream"_a = 0,
        D(Device, sync_to_cuda)
    );
    device.def(
        "sync_to_device",
        [](Device* self, uint64_t cuda_stream)
        {
            self->sync_to_device(reinterpret_cast<void*>(cuda_stream));
        },
        "cuda_stream"_a = 0,
        D(Device, sync_to_device)
    );
    device.def(
        "get_acceleration_structure_sizes",
        &Device::get_acceleration_structure_sizes,
        "desc"_a,
        D(Device, get_acceleration_structure_sizes)
    );
    device.def(
        "create_acceleration_structure",
        [](Device* self, AccelerationStructureKind kind, size_t size, std::string label)
        {
            return self->create_acceleration_structure({
                .kind = kind,
                .size = size,
                .label = std::move(label),
            });
        },
        "kind"_a = AccelerationStructureDesc().kind,
        "size"_a = AccelerationStructureDesc().size,
        "label"_a = AccelerationStructureDesc().label,
        D(Device, create_acceleration_structure)
    );
    device.def(
        "create_acceleration_structure",
        &Device::create_acceleration_structure,
        "desc"_a,
        D(Device, create_acceleration_structure)
    );
    device.def(
        "create_acceleration_structure_instance_list",
        &Device::create_acceleration_structure_instance_list,
        "size"_a,
        D(Device, create_acceleration_structure_instance_list)
    );
    device.def("get_micromap_sizes", &Device::get_micromap_sizes, "desc"_a, D(Device, get_micromap_sizes));
    device.def(
        "create_micromap",
        [](Device* self, MicromapType type, size_t size, MicromapBuildFlags flags, std::string label)
        {
            return self->create_micromap({
                .type = type,
                .size = size,
                .flags = flags,
                .label = std::move(label),
            });
        },
        "type"_a = MicromapDesc().type,
        "size"_a = MicromapDesc().size,
        "flags"_a = MicromapDesc().flags,
        "label"_a = MicromapDesc().label,
        D(Device, create_micromap)
    );
    device.def("create_micromap", &Device::create_micromap, "desc"_a, D(Device, create_micromap));
    device.def(
        "get_cluster_operation_sizes",
        &Device::get_cluster_operation_sizes,
        "params"_a,
        D(Device, get_cluster_operation_sizes)
    );
    device.def(
        "create_shader_table",
        [](Device* self,
           ref<ShaderProgram> program,
           std::vector<std::string> ray_gen_entry_points,
           std::vector<std::string> miss_entry_points,
           std::vector<std::string> hit_group_names,
           std::vector<std::string> callable_entry_points)
        {
            return self->create_shader_table({
                .program = std::move(program),
                .ray_gen_entry_points = std::move(ray_gen_entry_points),
                .miss_entry_points = std::move(miss_entry_points),
                .hit_group_names = std::move(hit_group_names),
                .callable_entry_points = std::move(callable_entry_points),
            });
        },
        "program"_a,
        "ray_gen_entry_points"_a = std::vector<std::string>{},
        "miss_entry_points"_a = std::vector<std::string>{},
        "hit_group_names"_a = std::vector<std::string>{},
        "callable_entry_points"_a = std::vector<std::string>{},
        D(Device, create_shader_table)
    );
    device.def("create_shader_table", &Device::create_shader_table, "desc"_a, D(Device, create_shader_table));
}

NB_NOINLINE void bind_device_shader_objects(nb::module_& m, nb::class_<sgl::Device, sgl::Object>& device)
{
    using namespace sgl;

    device.def(
        "get_coop_vec_matrix_size",
        &Device::get_coop_vec_matrix_size,
        "rows"_a,
        "cols"_a,
        "layout"_a,
        "element_type"_a,
        "row_col_stride"_a = 0,
        D(Device, get_coop_vec_matrix_size)
    );
    device.def(
        "create_coop_vec_matrix_desc",
        &Device::create_coop_vec_matrix_desc,
        "rows"_a,
        "cols"_a,
        "layout"_a,
        "element_type"_a,
        "offset"_a = 0,
        "row_col_stride"_a = 0,
        D(Device, create_coop_vec_matrix_desc)
    );
    device.def(
        "convert_coop_vec_matrices",
        [](Device* self,
           nb::bytearray dst,
           std::span<CoopVecMatrixDesc> dst_descs,
           nb::bytes src,
           std::span<CoopVecMatrixDesc> src_descs)
        {
            self->convert_coop_vec_matrices(dst.data(), dst.size(), dst_descs, src.data(), src.size(), src_descs);
        },
        "dst"_a,
        "dst_descs"_a,
        "src"_a,
        "src_descs"_a,
        D(Device, convert_coop_vec_matrices)
    );
    device.def(
        "convert_coop_vec_matrix",
        [](Device* self,
           nb::bytearray dst,
           const CoopVecMatrixDesc& dst_desc,
           nb::bytes src,
           const CoopVecMatrixDesc& src_desc)
        {
            self->convert_coop_vec_matrix(dst.data(), dst.size(), dst_desc, src.data(), src.size(), src_desc);
        },
        "dst"_a,
        "dst_descs"_a,
        "src"_a,
        "src_descs"_a,
        D(Device, convert_coop_vec_matrices)
    );
    device.def(
        "convert_coop_vec_matrix",
        &convert_coop_vec_matrix_ndarray,
        "dst"_a,
        "src"_a,
        "dst_layout"_a = nb::none(),
        "src_layout"_a = nb::none()
    );
    device.def(
        "create_slang_session",
        [](Device* self,
           std::optional<SlangCompilerOptions> compiler_options,
           bool add_default_include_paths,
           std::optional<std::filesystem::path> cache_path)
        {
            SlangCompilerOptions options = compiler_options.value_or(SlangCompilerOptions{});
            prepend_default_slang_include_paths(options);
            return self->create_slang_session(
                SlangSessionDesc{
                    .compiler_options = std::move(options),
                    .add_default_include_paths = add_default_include_paths,
                    .cache_path = cache_path,
                }
            );
        },
        "compiler_options"_a.none() = nb::none(),
        "add_default_include_paths"_a = SlangSessionDesc().add_default_include_paths,
        "cache_path"_a.none() = nb::none(),
        D(Device, create_slang_session)
    );
    m.def(
        "_set_default_slang_include_paths",
        [](std::vector<std::filesystem::path> paths)
        {
            g_default_slang_include_paths = std::move(paths);
        },
        "paths"_a,
        "Replace the default slangpy Slang include paths prepended by every Device constructor and "
        "Device.create_slang_session. slangpy sets this once at import to [SHADER_PATH]. Advanced "
        "escape hatch: call before creating any device or session to point `import slangpy;` at a "
        "different location (e.g. a local slangpy checkout); pass [] to disable the default."
    );
    device.def("reload_all_programs", &Device::reload_all_programs, D(Device, reload_all_programs));
    device.def("load_module", &Device::load_module, "module_name"_a, D(Device, load_module));
    device.def(
        "load_module_from_source",
        &Device::load_module_from_source,
        "module_name"_a,
        "source"_a,
        "path"_a.none() = nb::none(),
        D(Device, load_module_from_source)
    );
    device.def("prefetch_module", &Device::prefetch_module, "module_name"_a, D(Device, prefetch_module));
    device.def(
        "prefetch_module_from_source",
        &Device::prefetch_module_from_source,
        "module_name"_a,
        "source"_a,
        "path"_a.none() = nb::none(),
        D(Device, prefetch_module_from_source)
    );
    device.def("is_prefetching", &Device::is_prefetching, D(Device, is_prefetching));
    device.def("wait_for_prefetch", &Device::wait_for_prefetch, D(Device, wait_for_prefetch));
    device.def(
        "compose_modules",
        &Device::compose_modules,
        "name"_a,
        "modules"_a,
        "type_conformances"_a = std::span<const TypeConformance>{},
        D(Device, compose_modules)
    );
    device.def(
        "link_program",
        &Device::link_program,
        "modules"_a,
        "entry_points"_a,
        "link_options"_a.none() = nb::none(),
        D(Device, link_program)
    );
    device.def(
        "load_program",
        &Device::load_program,
        "module_name"_a,
        "entry_point_names"_a,
        "additional_source"_a.none() = nb::none(),
        "link_options"_a.none() = nb::none(),
        D(Device, load_program)
    );
    device.def(
        "get_compilation_reports",
        &detail::get_compilation_reports,
        nb::sig("def get_compilation_reports(self) -> list[CompilationReport]"),
        "Return compilation reports for all shader programs tracked by the device."
    );

    device.def(
        "create_root_shader_object",
        nb::overload_cast<const ShaderProgram*>(&Device::create_root_shader_object),
        "shader_program"_a,
        D(Device, create_root_shader_object)
    );
    device.def(
        "create_shader_object",
        [](Device* self, ref<TypeLayoutReflection> type_layout)
        {
            return self->create_shader_object(type_layout);
        },
        "type_layout"_a,
        D(Device, create_shader_object)
    );
    device.def(
        "create_shader_object",
        nb::overload_cast<ReflectionCursor>(&Device::create_shader_object),
        "cursor"_a,
        D(Device, create_shader_object, 2)
    );

    device.def(
        "create_compute_pipeline",
        [](Device* self,
           ref<ShaderProgram> program,
           PipelineCompilationPolicy compilation_policy,
           std::optional<std::string> label)
        {
            return self->create_compute_pipeline({
                .program = std::move(program),
                .compilation_policy = compilation_policy,
                .label = label.value_or(""),
            });
        },
        "program"_a,
        "compilation_policy"_a = ComputePipelineDesc().compilation_policy,
        "label"_a.none() = nb::none(),
        D(Device, create_compute_pipeline)
    );
}

NB_NOINLINE void bind_device_pipelines(nb::class_<sgl::Device, sgl::Object>& device)
{
    using namespace sgl;

    device
        .def("create_compute_pipeline", &Device::create_compute_pipeline, "desc"_a, D(Device, create_compute_pipeline));

    device.def(
        "create_render_pipeline",
        [](Device* self,
           ref<ShaderProgram> program,
           ref<InputLayout> input_layout,
           PrimitiveTopology primitive_topology,
           std::vector<ColorTargetDesc> targets,
           std::optional<DepthStencilDesc> depth_stencil,
           std::optional<RasterizerDesc> rasterizer,
           std::optional<MultisampleDesc> multisample,
           PipelineCompilationPolicy compilation_policy,
           std::optional<std::string> label)
        {
            return self->create_render_pipeline(
                {.program = std::move(program),
                 .input_layout = std::move(input_layout),
                 .primitive_topology = primitive_topology,
                 .targets = targets,
                 .depth_stencil = depth_stencil.value_or(DepthStencilDesc{}),
                 .rasterizer = rasterizer.value_or(RasterizerDesc{}),
                 .multisample = multisample.value_or(MultisampleDesc{}),
                 .compilation_policy = compilation_policy,
                 .label = label.value_or("")}
            );
        },
        "program"_a,
        "input_layout"_a.none(),
        "primitive_topology"_a = RenderPipelineDesc().primitive_topology,
        "targets"_a = std::vector<ColorTargetDesc>{},
        "depth_stencil"_a.none() = nb::none(),
        "rasterizer"_a.none() = nb::none(),
        "multisample"_a.none() = nb::none(),
        "compilation_policy"_a = RenderPipelineDesc().compilation_policy,
        "label"_a.none() = nb::none(),
        D(Device, create_render_pipeline)
    );
    device.def("create_render_pipeline", &Device::create_render_pipeline, "desc"_a, D(Device, create_render_pipeline));

    device.def(
        "create_ray_tracing_pipeline",
        [](Device* self,
           ref<ShaderProgram> program,
           std::vector<HitGroupDesc> hit_groups,
           uint32_t max_recursion,
           uint32_t max_ray_payload_size,
           uint32_t max_attribute_size,
           RayTracingPipelineFlags flags,
           PipelineCompilationPolicy compilation_policy,
           std::optional<std::string> label)
        {
            return self->create_ray_tracing_pipeline({
                .program = std::move(program),
                .hit_groups = std::move(hit_groups),
                .max_recursion = max_recursion,
                .max_ray_payload_size = max_ray_payload_size,
                .max_attribute_size = max_attribute_size,
                .flags = flags,
                .compilation_policy = compilation_policy,
                .label = label.value_or(""),
            });
        },
        "program"_a,
        "hit_groups"_a,
        "max_recursion"_a = RayTracingPipelineDesc().max_recursion,
        "max_ray_payload_size"_a = RayTracingPipelineDesc().max_ray_payload_size,
        "max_attribute_size"_a = RayTracingPipelineDesc().max_attribute_size,
        "flags"_a = RayTracingPipelineDesc().flags,
        "compilation_policy"_a = RayTracingPipelineDesc().compilation_policy,
        "label"_a.none() = nb::none(),
        D(Device, create_ray_tracing_pipeline)
    );
    device.def(
        "create_ray_tracing_pipeline",
        &Device::create_ray_tracing_pipeline,
        "desc"_a,
        D(Device, create_ray_tracing_pipeline)
    );

    device.def(
        "create_compute_kernel",
        [](Device* self, ref<ShaderProgram> program)
        {
            return self->create_compute_kernel({.program = std::move(program)});
        },
        "program"_a,
        D(Device, create_compute_kernel)
    );
    device.def("create_compute_kernel", &Device::create_compute_kernel, "desc"_a, D(Device, create_compute_kernel));
}

NB_NOINLINE void bind_device_execution(nb::class_<sgl::Device, sgl::Object>& device)
{
    using namespace sgl;

    device.def("flush_print", &Device::flush_print, D(Device, flush_print));
    device.def("flush_print_to_string", &Device::flush_print_to_string, D(Device, flush_print_to_string));
    device.def("wait", &Device::wait, D(Device, wait));
    device.def(
        "register_device_close_callback",
        &Device::register_device_close_callback,
        "callback"_a,
        D(Device, register_device_close_callback)
    );
    device.def(
        "unregister_device_close_callback",
        &Device::unregister_device_close_callback,
        "id"_a,
        D(Device, unregister_device_close_callback)
    );
    device.def(
        "register_shader_hot_reload_callback",
        &Device::register_shader_hot_reload_callback,
        "callback"_a,
        D(Device, register_shader_hot_reload_callback)
    );
    device.def(
        "unregister_shader_hot_reload_callback",
        &Device::unregister_shader_hot_reload_callback,
        "id"_a,
        D_NA(Device, unregister_shader_hot_reload_callback)
    );
    device.def(
        "register_command_recording_submitted_callback",
        &Device::register_command_recording_submitted_callback,
        "callback"_a,
        D(Device, register_command_recording_submitted_callback)
    );
    device.def(
        "unregister_command_recording_submitted_callback",
        &Device::unregister_command_recording_submitted_callback,
        "id"_a,
        D(Device, unregister_command_recording_submitted_callback)
    );
    device.def(
        "register_command_recording_discarded_callback",
        &Device::register_command_recording_discarded_callback,
        "callback"_a,
        D(Device, register_command_recording_discarded_callback)
    );
    device.def(
        "unregister_command_recording_discarded_callback",
        &Device::unregister_command_recording_discarded_callback,
        "id"_a,
        D(Device, unregister_command_recording_discarded_callback)
    );
    device.def(
        "set_hot_reload_delay",
        [](Device* self, uint32_t delay_ms)
        {
            self->_hot_reload()->set_auto_detect_delay(delay_ms);
        },
        "timeout_ms"_a
    );
    device.def(
        "hot_reload_check",
        [](Device* self)
        {
            self->_hot_reload()->update();
        }
    );

    device.def_static(
        "enumerate_adapters",
        &Device::enumerate_adapters,
        "type"_a = DeviceType::automatic,
        D(Device, enumerate_adapters)
    );

    device.def_static("get_created_devices", &Device::get_created_devices, D(Device, get_created_devices));

    device.def_static("report_live_objects", &Device::report_live_objects, D(Device, report_live_objects));

    device.def("report_heaps", &Device::report_heaps, D(Device, report_heaps));
}

NB_NOINLINE void bind_module_device_context(nb::module_& m)
{
    using namespace sgl;

    m.def(
        "get_cuda_current_context_native_handles",
        get_cuda_current_context_native_handles,
        D(get_cuda_current_context_native_handles)
    );

    m.def("push_current_device", &push_current_device, "device"_a, D(push_current_device));
    m.def("pop_current_device", &pop_current_device, D(pop_current_device));
    m.def("current_device", &current_device, nb::rv_policy::reference, D(current_device));
}

NB_NOINLINE void bind_module_resources(nb::module_& m)
{
    using namespace sgl;

    // Free-standing device API functions.

    m.def(
        "create_surface",
        [](ref<Window> window)
        {
            return create_surface(window);
        },
        "window"_a,
        D(create_surface)
    );
    m.def("create_surface", nb::overload_cast<WindowHandle>(&create_surface), "window_handle"_a, D(create_surface, 2));

    m.def(
        "create_buffer",
        [](size_t size,
           size_t element_count,
           size_t struct_size,
           nb::object resource_type_layout,
           Format format,
           MemoryType memory_type,
           BufferUsage usage,
           ResourceState default_state,
           std::string label,
           std::optional<nb::ndarray<nb::numpy>> data)
        {
            return create_buffer_from_kwargs(
                current_device(),
                size,
                element_count,
                struct_size,
                std::move(resource_type_layout),
                format,
                memory_type,
                usage,
                default_state,
                std::move(label),
                std::move(data)
            );
        },
        "size"_a = BufferDesc().size,
        "element_count"_a = BufferDesc().element_count,
        "struct_size"_a = BufferDesc().struct_size,
        "resource_type_layout"_a.none() = nb::none(),
        "format"_a = BufferDesc().format,
        "memory_type"_a = BufferDesc().memory_type,
        "usage"_a = BufferDesc().usage,
        "default_state"_a = BufferDesc().default_state,
        "label"_a = BufferDesc().label,
        "data"_a.none() = nb::none(),
        D(create_buffer)
    );
    m.def("create_buffer", nb::overload_cast<BufferDesc>(&create_buffer), "desc"_a, D(create_buffer));

    m.def(
        "create_texture",
        [](TextureType type,
           Format format,
           uint32_t width,
           uint32_t height,
           uint32_t depth,
           uint32_t array_length,
           uint32_t mip_count,
           uint32_t sample_count,
           uint32_t sample_quality,
           MemoryType memory_type,
           TextureUsage usage,
           ResourceState default_state,
           ref<Sampler> sampler,
           std::string label,
           std::optional<nb::ndarray<nb::numpy>> data)
        {
            return create_texture_from_kwargs(
                current_device(),
                type,
                format,
                width,
                height,
                depth,
                array_length,
                mip_count,
                sample_count,
                sample_quality,
                memory_type,
                usage,
                default_state,
                std::move(sampler),
                std::move(label),
                std::move(data)
            );
        },
        "type"_a = TextureDesc().type,
        "format"_a = TextureDesc().format,
        "width"_a = TextureDesc().width,
        "height"_a = TextureDesc().height,
        "depth"_a = TextureDesc().depth,
        "array_length"_a = TextureDesc().array_length,
        "mip_count"_a = TextureDesc().mip_count,
        "sample_count"_a = TextureDesc().sample_count,
        "sample_quality"_a = TextureDesc().sample_quality,
        "memory_type"_a = TextureDesc().memory_type,
        "usage"_a = TextureDesc().usage,
        "default_state"_a = TextureDesc().default_state,
        "sampler"_a.none() = nb::none(),
        "label"_a = TextureDesc().label,
        "data"_a.none() = nb::none(),
        D(create_texture)
    );
    m.def("create_texture", nb::overload_cast<TextureDesc>(&create_texture), "desc"_a, D(create_texture));

    m.def(
        "create_sampler",
        [](TextureFilteringMode min_filter,
           TextureFilteringMode mag_filter,
           TextureFilteringMode mip_filter,
           TextureReductionOp reduction_op,
           TextureAddressingMode address_u,
           TextureAddressingMode address_v,
           TextureAddressingMode address_w,
           float mip_lod_bias,
           uint32_t max_anisotropy,
           ComparisonFunc comparison_func,
           float4 border_color,
           float min_lod,
           float max_lod,
           std::string label)
        {
            return create_sampler({
                .min_filter = min_filter,
                .mag_filter = mag_filter,
                .mip_filter = mip_filter,
                .reduction_op = reduction_op,
                .address_u = address_u,
                .address_v = address_v,
                .address_w = address_w,
                .mip_lod_bias = mip_lod_bias,
                .max_anisotropy = max_anisotropy,
                .comparison_func = comparison_func,
                .border_color = border_color,
                .min_lod = min_lod,
                .max_lod = max_lod,
                .label = std::move(label),
            });
        },
        "min_filter"_a = SamplerDesc().min_filter,
        "mag_filter"_a = SamplerDesc().mag_filter,
        "mip_filter"_a = SamplerDesc().mip_filter,
        "reduction_op"_a = SamplerDesc().reduction_op,
        "address_u"_a = SamplerDesc().address_u,
        "address_v"_a = SamplerDesc().address_v,
        "address_w"_a = SamplerDesc().address_w,
        "mip_lod_bias"_a = SamplerDesc().mip_lod_bias,
        "max_anisotropy"_a = SamplerDesc().max_anisotropy,
        "comparison_func"_a = SamplerDesc().comparison_func,
        "border_color"_a = SamplerDesc().border_color,
        "min_lod"_a = SamplerDesc().min_lod,
        "max_lod"_a = SamplerDesc().max_lod,
        "label"_a = SamplerDesc().label,
        D(create_sampler)
    );
    m.def("create_sampler", nb::overload_cast<SamplerDesc>(&create_sampler), "desc"_a, D(create_sampler));

    m.def(
        "create_fence",
        [](uint64_t initial_value, bool shared)
        {
            return create_fence({.initial_value = initial_value, .shared = shared});
        },
        "initial_value"_a = FenceDesc().initial_value,
        "shared"_a = FenceDesc().shared,
        D(create_fence)
    );
    m.def("create_fence", nb::overload_cast<FenceDesc>(&create_fence), "desc"_a, D(create_fence));

    m.def(
        "create_query_pool",
        [](QueryType type, uint32_t count)
        {
            return create_query_pool({.type = type, .count = count});
        },
        "type"_a,
        "count"_a,
        D(create_query_pool)
    );
    m.def("create_query_pool", nb::overload_cast<QueryPoolDesc>(&create_query_pool), "desc"_a, D(create_query_pool));

    m.def(
        "create_input_layout",
        [](std::vector<InputElementDesc> input_elements, std::vector<VertexStreamDesc> vertex_streams)
        {
            return create_input_layout({
                .input_elements = std::move(input_elements),
                .vertex_streams = std::move(vertex_streams),
            });
        },
        "input_elements"_a,
        "vertex_streams"_a,
        D(create_input_layout)
    );
    m.def(
        "create_input_layout",
        nb::overload_cast<InputLayoutDesc>(&create_input_layout),
        "desc"_a,
        D(create_input_layout)
    );
}

NB_NOINLINE void bind_module_raytracing(nb::module_& m)
{
    using namespace sgl;

    m.def(
        "create_command_encoder",
        &create_command_encoder,
        "queue"_a = CommandQueueType::graphics,
        D(create_command_encoder)
    );

    m.def(
        "get_acceleration_structure_sizes",
        &get_acceleration_structure_sizes,
        "desc"_a,
        D(get_acceleration_structure_sizes)
    );
    m.def(
        "create_acceleration_structure",
        [](AccelerationStructureKind kind, size_t size, std::string label)
        {
            return create_acceleration_structure({
                .kind = kind,
                .size = size,
                .label = std::move(label),
            });
        },
        "kind"_a = AccelerationStructureDesc().kind,
        "size"_a = AccelerationStructureDesc().size,
        "label"_a = AccelerationStructureDesc().label,
        D(create_acceleration_structure)
    );
    m.def(
        "create_acceleration_structure",
        nb::overload_cast<AccelerationStructureDesc>(&create_acceleration_structure),
        "desc"_a,
        D(create_acceleration_structure)
    );
    m.def(
        "create_acceleration_structure_instance_list",
        nb::overload_cast<size_t>(&create_acceleration_structure_instance_list),
        "size"_a,
        D(create_acceleration_structure_instance_list)
    );
    m.def("get_micromap_sizes", &get_micromap_sizes, "desc"_a, D(get_micromap_sizes));
    m.def(
        "create_micromap",
        [](MicromapType type, size_t size, MicromapBuildFlags flags, std::string label)
        {
            return create_micromap({
                .type = type,
                .size = size,
                .flags = flags,
                .label = std::move(label),
            });
        },
        "type"_a = MicromapDesc().type,
        "size"_a = MicromapDesc().size,
        "flags"_a = MicromapDesc().flags,
        "label"_a = MicromapDesc().label,
        D(create_micromap)
    );
    m.def("create_micromap", nb::overload_cast<MicromapDesc>(&create_micromap), "desc"_a, D(create_micromap));
    m.def("get_cluster_operation_sizes", &get_cluster_operation_sizes, "params"_a, D(get_cluster_operation_sizes));
    m.def(
        "create_shader_table",
        [](ref<ShaderProgram> program,
           std::vector<std::string> ray_gen_entry_points,
           std::vector<std::string> miss_entry_points,
           std::vector<std::string> hit_group_names,
           std::vector<std::string> callable_entry_points)
        {
            return create_shader_table({
                .program = std::move(program),
                .ray_gen_entry_points = std::move(ray_gen_entry_points),
                .miss_entry_points = std::move(miss_entry_points),
                .hit_group_names = std::move(hit_group_names),
                .callable_entry_points = std::move(callable_entry_points),
            });
        },
        "program"_a,
        "ray_gen_entry_points"_a = std::vector<std::string>{},
        "miss_entry_points"_a = std::vector<std::string>{},
        "hit_group_names"_a = std::vector<std::string>{},
        "callable_entry_points"_a = std::vector<std::string>{},
        D(create_shader_table)
    );
    m.def(
        "create_shader_table",
        nb::overload_cast<ShaderTableDesc>(&create_shader_table),
        "desc"_a,
        D(create_shader_table)
    );

    m.def(
        "get_coop_vec_matrix_size",
        &get_coop_vec_matrix_size,
        "rows"_a,
        "cols"_a,
        "layout"_a,
        "element_type"_a,
        "row_col_stride"_a = 0,
        D(get_coop_vec_matrix_size)
    );
    m.def(
        "create_coop_vec_matrix_desc",
        &create_coop_vec_matrix_desc,
        "rows"_a,
        "cols"_a,
        "layout"_a,
        "element_type"_a,
        "offset"_a = 0,
        "row_col_stride"_a = 0,
        D(create_coop_vec_matrix_desc)
    );
}

NB_NOINLINE void bind_module_shader_objects(nb::module_& m)
{
    using namespace sgl;

    m.def(
        "convert_coop_vec_matrices",
        [](nb::bytearray dst,
           std::span<CoopVecMatrixDesc> dst_descs,
           nb::bytes src,
           std::span<CoopVecMatrixDesc> src_descs)
        {
            convert_coop_vec_matrices(dst.data(), dst.size(), dst_descs, src.data(), src.size(), src_descs);
        },
        "dst"_a,
        "dst_descs"_a,
        "src"_a,
        "src_descs"_a,
        D(convert_coop_vec_matrices)
    );
    m.def(
        "convert_coop_vec_matrix",
        [](nb::bytearray dst, const CoopVecMatrixDesc& dst_desc, nb::bytes src, const CoopVecMatrixDesc& src_desc)
        {
            convert_coop_vec_matrix(dst.data(), dst.size(), dst_desc, src.data(), src.size(), src_desc);
        },
        "dst"_a,
        "dst_desc"_a,
        "src"_a,
        "src_desc"_a,
        D(convert_coop_vec_matrix)
    );
    m.def(
        "convert_coop_vec_matrix",
        [](nb::ndarray<nb::device::cpu> dst,
           nb::ndarray<nb::device::cpu> src,
           std::optional<CoopVecMatrixLayout> dst_layout,
           std::optional<CoopVecMatrixLayout> src_layout)
        {
            convert_coop_vec_matrix_ndarray(current_device(), dst, src, dst_layout, src_layout);
        },
        "dst"_a,
        "src"_a,
        "dst_layout"_a = nb::none(),
        "src_layout"_a = nb::none(),
        D(convert_coop_vec_matrix)
    );

    m.def(
        "create_slang_session",
        [](std::optional<SlangCompilerOptions> compiler_options,
           bool add_default_include_paths,
           std::optional<std::filesystem::path> cache_path)
        {
            return create_slang_session(
                SlangSessionDesc{
                    .compiler_options = compiler_options.value_or(SlangCompilerOptions{}),
                    .add_default_include_paths = add_default_include_paths,
                    .cache_path = cache_path,
                }
            );
        },
        "compiler_options"_a.none() = nb::none(),
        "add_default_include_paths"_a = SlangSessionDesc().add_default_include_paths,
        "cache_path"_a.none() = nb::none(),
        D(create_slang_session)
    );
    m.def(
        "create_slang_session",
        nb::overload_cast<SlangSessionDesc>(&create_slang_session),
        "desc"_a,
        D(create_slang_session)
    );
    m.def("load_module", nb::overload_cast<std::string_view>(&load_module), "module_name"_a, D(load_module));
    m.def(
        "load_module_from_source",
        &load_module_from_source,
        "module_name"_a,
        "source"_a,
        "path"_a.none() = nb::none(),
        D(load_module_from_source)
    );
    m.def(
        "compose_modules",
        &compose_modules,
        "name"_a,
        "modules"_a,
        "type_conformances"_a = std::span<const TypeConformance>{},
        D(compose_modules)
    );
    m.def(
        "link_program",
        &link_program,
        "modules"_a,
        "entry_points"_a,
        "link_options"_a.none() = nb::none(),
        D(link_program)
    );
    m.def(
        "load_program",
        &load_program,
        "module_name"_a,
        "entry_point_names"_a,
        "additional_source"_a.none() = nb::none(),
        "link_options"_a.none() = nb::none(),
        D(load_program)
    );

    m.def("create_root_shader_object", &create_root_shader_object, "shader_program"_a, D(create_root_shader_object));
    m.def(
        "create_shader_object",
        [](ref<TypeLayoutReflection> type_layout)
        {
            return create_shader_object(type_layout.get());
        },
        "type_layout"_a,
        D(create_shader_object)
    );
    m.def(
        "create_shader_object",
        nb::overload_cast<ReflectionCursor>(&create_shader_object),
        "cursor"_a,
        D(create_shader_object, 2)
    );

    m.def(
        "create_compute_pipeline",
        [](ref<ShaderProgram> program, PipelineCompilationPolicy compilation_policy, std::optional<std::string> label)
        {
            return create_compute_pipeline({
                .program = std::move(program),
                .compilation_policy = compilation_policy,
                .label = label.value_or(""),
            });
        },
        "program"_a,
        "compilation_policy"_a = ComputePipelineDesc().compilation_policy,
        "label"_a.none() = nb::none(),
        D(create_compute_pipeline)
    );
    m.def(
        "create_compute_pipeline",
        nb::overload_cast<ComputePipelineDesc>(&create_compute_pipeline),
        "desc"_a,
        D(create_compute_pipeline)
    );
}

NB_NOINLINE void bind_module_pipelines(nb::module_& m)
{
    using namespace sgl;

    m.def(
        "create_render_pipeline",
        [](ref<ShaderProgram> program,
           ref<InputLayout> input_layout,
           PrimitiveTopology primitive_topology,
           std::vector<ColorTargetDesc> targets,
           std::optional<DepthStencilDesc> depth_stencil,
           std::optional<RasterizerDesc> rasterizer,
           std::optional<MultisampleDesc> multisample,
           PipelineCompilationPolicy compilation_policy,
           std::optional<std::string> label)
        {
            return create_render_pipeline(
                {.program = std::move(program),
                 .input_layout = std::move(input_layout),
                 .primitive_topology = primitive_topology,
                 .targets = targets,
                 .depth_stencil = depth_stencil.value_or(DepthStencilDesc{}),
                 .rasterizer = rasterizer.value_or(RasterizerDesc{}),
                 .multisample = multisample.value_or(MultisampleDesc{}),
                 .compilation_policy = compilation_policy,
                 .label = label.value_or("")}
            );
        },
        "program"_a,
        "input_layout"_a.none(),
        "primitive_topology"_a = RenderPipelineDesc().primitive_topology,
        "targets"_a = std::vector<ColorTargetDesc>{},
        "depth_stencil"_a.none() = nb::none(),
        "rasterizer"_a.none() = nb::none(),
        "multisample"_a.none() = nb::none(),
        "compilation_policy"_a = RenderPipelineDesc().compilation_policy,
        "label"_a.none() = nb::none(),
        D(create_render_pipeline)
    );
    m.def(
        "create_render_pipeline",
        nb::overload_cast<RenderPipelineDesc>(&create_render_pipeline),
        "desc"_a,
        D(create_render_pipeline)
    );

    m.def(
        "create_ray_tracing_pipeline",
        [](ref<ShaderProgram> program,
           std::vector<HitGroupDesc> hit_groups,
           uint32_t max_recursion,
           uint32_t max_ray_payload_size,
           uint32_t max_attribute_size,
           RayTracingPipelineFlags flags,
           PipelineCompilationPolicy compilation_policy,
           std::optional<std::string> label)
        {
            return create_ray_tracing_pipeline({
                .program = std::move(program),
                .hit_groups = std::move(hit_groups),
                .max_recursion = max_recursion,
                .max_ray_payload_size = max_ray_payload_size,
                .max_attribute_size = max_attribute_size,
                .flags = flags,
                .compilation_policy = compilation_policy,
                .label = label.value_or(""),
            });
        },
        "program"_a,
        "hit_groups"_a,
        "max_recursion"_a = RayTracingPipelineDesc().max_recursion,
        "max_ray_payload_size"_a = RayTracingPipelineDesc().max_ray_payload_size,
        "max_attribute_size"_a = RayTracingPipelineDesc().max_attribute_size,
        "flags"_a = RayTracingPipelineDesc().flags,
        "compilation_policy"_a = RayTracingPipelineDesc().compilation_policy,
        "label"_a.none() = nb::none(),
        D(create_ray_tracing_pipeline)
    );
    m.def(
        "create_ray_tracing_pipeline",
        nb::overload_cast<RayTracingPipelineDesc>(&create_ray_tracing_pipeline),
        "desc"_a,
        D(create_ray_tracing_pipeline)
    );

    m.def(
        "create_compute_kernel",
        [](ref<ShaderProgram> program)
        {
            return create_compute_kernel({.program = std::move(program)});
        },
        "program"_a,
        D(create_compute_kernel)
    );
    m.def(
        "create_compute_kernel",
        nb::overload_cast<ComputeKernelDesc>(&create_compute_kernel),
        "desc"_a,
        D(create_compute_kernel)
    );
}

} // namespace

SGL_PY_EXPORT(device_device)
{
    using namespace sgl;
    bind_device_descriptors(m);
    bind_device_info_types(m);

    nb::class_<Device, Object> device(m, "Device", nb::is_final(), nb::is_weak_referenceable(), D(Device));
    bind_device_events(m);
    bind_device_constructors(device);
    bind_device_properties(device);
    bind_device_resources(device);
    bind_device_commands(device);
    bind_device_raytracing(device);
    bind_device_shader_objects(m, device);
    bind_device_pipelines(device);
    bind_device_execution(device);
    bind_module_device_context(m);
    bind_module_resources(m);
    bind_module_raytracing(m);
    bind_module_shader_objects(m);
    bind_module_pipelines(m);
}
