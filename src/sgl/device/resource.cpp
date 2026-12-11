// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "resource.h"

#include "sgl/device/device.h"
#include "sgl/device/sampler.h"
#include "sgl/device/command.h"
#include "sgl/device/helpers.h"
#include "sgl/device/cuda_utils.h"
#include "sgl/device/shader_cursor.h"

#include "sgl/core/config.h"
#include "sgl/core/error.h"
#include "sgl/core/signature_buffer.h"
#include "sgl/core/string.h"
#include "sgl/core/maths.h"
#include "sgl/core/bitmap.h"
#include "sgl/core/static_vector.h"

#include "sgl/stl/bit.h" // Replace with <bit> when available on all platforms.

#include <cstdio>

namespace sgl {

// ----------------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------------

SubresourceLayout layout_from_rhilayout(const rhi::SubresourceLayout& rhi_layout)
{
    return {
        .size = {rhi_layout.size.width, rhi_layout.size.height, rhi_layout.size.depth},
        .col_pitch = rhi_layout.colPitch,
        .row_pitch = rhi_layout.rowPitch,
        .slice_pitch = rhi_layout.slicePitch,
        .size_in_bytes = rhi_layout.sizeInBytes,
        .block_width = rhi_layout.blockWidth,
        .block_height = rhi_layout.blockHeight,
        .row_count = rhi_layout.rowCount,
    };
}

// ----------------------------------------------------------------------------
// Resource
// ----------------------------------------------------------------------------

Resource::Resource(ref<Device> device)
    : DeviceChild(std::move(device))
{
}

Resource::~Resource() { }

NativeHandle Resource::native_handle() const
{
    rhi::NativeHandle rhi_handle = {};
    rhi_resource()->getNativeHandle(&rhi_handle);
    return NativeHandle(rhi_handle);
}

// ----------------------------------------------------------------------------
// Buffer
// ----------------------------------------------------------------------------

inline void process_buffer_desc(BufferDesc& desc)
{
    SGL_CHECK(desc.size == 0 || desc.element_count == 0, "Only one of 'size' or 'element_count' must be set.");
    SGL_CHECK(
        desc.struct_size == 0 || desc.resource_type_layout == nullptr,
        "Only one of 'struct_size' or 'resource_type_layout' must be set."
    );

    // Derive buffer size from initial data.
    if (desc.size == 0 && desc.element_count == 0 && desc.data && desc.data_size > 0)
        desc.size = desc.data_size;

    // Derive struct size from the resource type layout.
    if (desc.resource_type_layout) {
        SGL_CHECK(
            desc.resource_type_layout->kind() == TypeReflection::Kind::resource
                && desc.resource_type_layout->type()->resource_shape()
                    == TypeReflection::ResourceShape::structured_buffer,
            "Struct type layout must describe a structured buffer."
        );
        desc.struct_size = desc.resource_type_layout->element_type_layout()->stride();
        desc.resource_type_layout = nullptr;
    }

    // Derive buffer size from element count and struct size.
    SGL_CHECK(
        desc.element_count == 0 || desc.struct_size > 0,
        "'element_count' can only be used with 'struct_size' or 'resource_type_layout' set."
    );
    if (desc.element_count > 0) {
        desc.size = desc.element_count * desc.struct_size;
        desc.element_count = 0;
    }

    SGL_CHECK(desc.size > 0, "Buffer size must be greater than zero.");

    SGL_CHECK(
        (desc.data == nullptr && desc.data_size == 0) || desc.data_size == desc.size,
        "Invalid data size (got {} bytes, expected {} bytes)",
        desc.data_size,
        desc.size
    );
}

inline rhi::BufferDesc to_rhi_buffer_desc(const BufferDesc& desc)
{
    rhi::BufferDesc rhi_desc;
    rhi_desc.size = static_cast<uint64_t>(desc.size);
    rhi_desc.elementSize = static_cast<uint32_t>(desc.struct_size);
    rhi_desc.format = static_cast<rhi::Format>(desc.format);
    rhi_desc.memoryType = static_cast<rhi::MemoryType>(desc.memory_type);
    rhi_desc.usage = static_cast<rhi::BufferUsage>(desc.usage);
    rhi_desc.defaultState = static_cast<rhi::ResourceState>(desc.default_state);
    rhi_desc.label = desc.label.empty() ? nullptr : desc.label.c_str();

    if (desc.memory_type == MemoryType::device_local)
        rhi_desc.usage |= rhi::BufferUsage::CopySource | rhi::BufferUsage::CopyDestination;

    return rhi_desc;
}

/// Returns the native handle type expected when importing a buffer on the given device type.
/// Returns NativeHandleType::undefined for backends that don't implement buffer import.
inline NativeHandleType native_buffer_handle_type(DeviceType device_type)
{
    switch (device_type) {
    case DeviceType::d3d12:
        return NativeHandleType::D3D12Resource;
    case DeviceType::vulkan:
        return NativeHandleType::VkBuffer;
    case DeviceType::metal:
        return NativeHandleType::MTLBuffer;
    case DeviceType::cuda:
        return NativeHandleType::CUdeviceptr;
    case DeviceType::wgpu:
        return NativeHandleType::WGPUBuffer;
    default:
        return NativeHandleType::undefined;
    }
}

Buffer::Buffer(ref<Device> device, BufferDesc desc)
    : Resource(std::move(device))
    , m_desc(std::move(desc))
{
    process_buffer_desc(m_desc);
    rhi::BufferDesc rhi_desc = to_rhi_buffer_desc(m_desc);

    SLANG_RHI_CALL(m_device->rhi_device()->createBuffer(rhi_desc, nullptr, m_rhi_buffer.writeRef()), m_device);

    // Upload init data.
    if (m_desc.data)
        set_data(m_desc.data, m_desc.data_size);

    // Clear initial data fields in desc.
    m_desc.data = nullptr;
    m_desc.data_size = 0;
}

Buffer::Buffer(ref<Device> device, BufferDesc desc, NativeHandle handle)
    : Resource(std::move(device))
    , m_desc(std::move(desc))
{
    NativeHandleType expected_handle_type = native_buffer_handle_type(m_device->type());
    SGL_CHECK(
        expected_handle_type != NativeHandleType::undefined,
        "Creating a buffer from a native handle is not implemented for {} devices.",
        m_device->type()
    );
    SGL_CHECK(handle.is_valid(), "Invalid native handle.");
    SGL_CHECK(
        handle.type() == expected_handle_type,
        "Expected a native handle of type {} on a {} device (got {}).",
        expected_handle_type,
        m_device->type(),
        handle.type()
    );
    SGL_CHECK(
        m_desc.data == nullptr && m_desc.data_size == 0,
        "Initial data cannot be uploaded when wrapping an existing native buffer."
    );

    process_buffer_desc(m_desc);
    rhi::BufferDesc rhi_desc = to_rhi_buffer_desc(m_desc);

    SLANG_RHI_CALL(
        m_device->rhi_device()->createBufferFromNativeHandle(handle.to_rhi(), rhi_desc, m_rhi_buffer.writeRef()),
        m_device
    );
}

Buffer::~Buffer()
{
    m_cuda_memory.reset();
}

void Buffer::_release_rhi_resources()
{
    m_cuda_memory.reset();
    m_rhi_buffer.setNull();
}

void* Buffer::map() const
{
    SGL_CHECK(m_desc.memory_type != MemoryType::device_local, "Device-local buffers cannot be mapped.");
    SGL_CHECK(m_mapped_ptr == nullptr, "Buffer is already mapped.");
    rhi::CpuAccessMode mode
        = m_desc.memory_type == MemoryType::upload ? rhi::CpuAccessMode::Write : rhi::CpuAccessMode::Read;
    SLANG_RHI_CALL(m_device->rhi_device()->mapBuffer(m_rhi_buffer, mode, &m_mapped_ptr), m_device);
    return m_mapped_ptr;
}

void Buffer::unmap() const
{
    SGL_CHECK(m_desc.memory_type != MemoryType::device_local, "Device-local buffers cannot be unmapped.");
    SGL_CHECK(m_mapped_ptr != nullptr, "Buffer is not mapped.");
    SLANG_RHI_CALL(m_device->rhi_device()->unmapBuffer(m_rhi_buffer), m_device);
    m_mapped_ptr = nullptr;
}

void* Buffer::cuda_memory() const
{
    if (m_device->type() == DeviceType::cuda) {
        return reinterpret_cast<void*>(device_address());
    } else {
        SGL_CHECK(m_device->supports_cuda_interop(), "Device does not support CUDA interop");
        if (!m_cuda_memory) {
            SGL_CHECK(!m_device->is_closed(), "Cannot import CUDA memory on a closed device.");
            m_cuda_memory = make_ref<cuda::ExternalMemory>(this);
        }
        return m_cuda_memory->mapped_data();
    }
}

void Buffer::set_data(const void* data, size_t size, DeviceOffset offset)
{
    SGL_CHECK(
        offset + size <= m_desc.size,
        "'offset' ({}) and 'size' ({}) don't fit the buffer size {}.",
        offset,
        size,
        m_desc.size
    );

    switch (m_desc.memory_type) {
    case MemoryType::device_local:
        m_device->upload_buffer_data(this, offset, size, data);
        break;
    case MemoryType::upload: {
        bool was_mapped = is_mapped();
        uint8_t* dst = (was_mapped ? static_cast<uint8_t*>(m_mapped_ptr) : map<uint8_t>()) + offset;
        std::memcpy(dst, data, size);
        if (!was_mapped)
            unmap();
        // TODO invalidate views
        break;
    }
    case MemoryType::read_back:
        SGL_THROW("Cannot write data to buffer with memory type 'read_back'.");
    }
}

void Buffer::get_data(void* data, size_t size, DeviceOffset offset)
{
    SGL_CHECK(
        offset + size <= m_desc.size,
        "'offset' ({}) and 'size' ({}) don't fit the buffer size {}.",
        offset,
        size,
        m_desc.size
    );

    switch (m_desc.memory_type) {
    case MemoryType::device_local:
        m_device->read_buffer_data(this, data, size, offset);
        break;
    case MemoryType::upload:
        SGL_THROW("Cannot read data from buffer with memory type 'upload'.");
    case MemoryType::read_back: {
        bool was_mapped = is_mapped();
        const uint8_t* src = (was_mapped ? static_cast<const uint8_t*>(m_mapped_ptr) : map<uint8_t>()) + offset;
        std::memcpy(data, src, size);
        if (!was_mapped)
            unmap();
        break;
    }
    }
}

ref<BufferView> Buffer::create_view(BufferViewDesc desc)
{
    return m_device->create_buffer_view(this, std::move(desc));
}

NativeHandle Buffer::shared_handle() const
{
    rhi::NativeHandle rhi_handle = {};
    m_rhi_buffer->getSharedHandle(&rhi_handle);
    return NativeHandle(rhi_handle);
}

DescriptorHandle Buffer::descriptor_handle_ro() const
{
    rhi::DescriptorHandle rhi_handle = {};
    rhi::Format rhi_format = static_cast<rhi::Format>(m_desc.format);
    rhi::BufferRange rhi_range = {0, m_desc.size};
    SLANG_RHI_CALL(
        m_rhi_buffer->getDescriptorHandle(rhi::DescriptorHandleAccess::Read, rhi_format, rhi_range, &rhi_handle),
        m_device
    );
    return DescriptorHandle(rhi_handle);
}

DescriptorHandle Buffer::descriptor_handle_rw() const
{
    rhi::DescriptorHandle rhi_handle = {};
    rhi::Format rhi_format = static_cast<rhi::Format>(m_desc.format);
    rhi::BufferRange rhi_range = {0, m_desc.size};
    SLANG_RHI_CALL(
        m_rhi_buffer->getDescriptorHandle(rhi::DescriptorHandleAccess::ReadWrite, rhi_format, rhi_range, &rhi_handle),
        m_device
    );
    return DescriptorHandle(rhi_handle);
}

void Buffer::write_to_cursor(const ShaderCursor& cursor, const Buffer* value)
{
    cursor.set_buffer(ref<const Buffer>(value));
}

void Buffer::write_slangpy_signature(SignatureBuffer& signature, const Buffer* value)
{
    SGL_CHECK(value, "Cannot write a SlangPy signature for a null buffer pointer.");
    char temp[256];
    std::snprintf(temp, sizeof(temp), "[%d]", int(value->m_desc.usage));
    signature.add(temp);
}

DeviceChild::MemoryUsage Buffer::memory_usage() const
{
    return {.device = m_desc.size};
}

std::string Buffer::to_string() const
{
    return fmt::format(
        "Buffer(\n"
        "  device = {},\n"
        "  size = {},\n"
        "  struct_size = {},\n"
        "  format = {},\n"
        "  usage = {},\n"
        "  memory_type = {},\n"
        "  memory_usage = {},\n"
        "  label = {}\n"
        ")",
        m_device,
        m_desc.size,
        m_desc.struct_size,
        m_desc.format,
        m_desc.usage,
        m_desc.memory_type,
        string::format_byte_size(memory_usage().device),
        m_desc.label
    );
}

// ----------------------------------------------------------------------------
// BufferView
// ----------------------------------------------------------------------------

BufferView::BufferView(ref<Device> device, ref<Buffer> buffer, BufferViewDesc desc)
    : DeviceChild(std::move(device))
    , m_buffer(std::move(buffer))
    , m_desc(std::move(desc))
{
    size_t size = m_buffer->size();
    SGL_CHECK(m_desc.range.offset < size, "'offset' out of range");
    SGL_CHECK(
        m_desc.range.size == BufferRange::ALL || m_desc.range.offset + m_desc.range.size <= size,
        "'size' out of range"
    );
}

NativeHandle BufferView::native_handle() const
{
    // TODO
    return {};
}

void BufferView::write_to_cursor(const ShaderCursor& cursor, const BufferView* value)
{
    cursor.set_buffer_view(ref<const BufferView>(value));
}

std::string BufferView::to_string() const
{
    return fmt::format(
        "BufferView(\n"
        "  device = {},\n"
        "  buffer = {},\n"
        "  format = {},\n"
        "  range = {},\n"
        "  label = {}\n"
        ")",
        m_device,
        string::indent(m_buffer->to_string()),
        m_desc.format,
        m_desc.range.to_string(),
        m_desc.label
    );
}

// ----------------------------------------------------------------------------
// Texture
// ----------------------------------------------------------------------------

inline void process_texture_desc(TextureDesc& desc)
{
    SGL_CHECK(desc.format != Format::undefined, "Invalid texture format.");

    switch (desc.type) {
    case TextureType::texture_1d:
    case TextureType::texture_1d_array:
        SGL_CHECK(
            desc.width > 0 && desc.height == 1 && desc.depth == 1,
            "Invalid dimensions (width={}, height={}, depth={}) for 1D texture.",
            desc.width,
            desc.height,
            desc.depth
        );
        break;
    case TextureType::texture_2d:
    case TextureType::texture_2d_array:
    case TextureType::texture_2d_ms:
    case TextureType::texture_2d_ms_array:
        SGL_CHECK(
            desc.width > 0 && desc.height > 0 && desc.depth == 1,
            "Invalid dimensions (width={}, height={}, depth={}) for 2D texture.",
            desc.width,
            desc.height,
            desc.depth
        );
        break;
    case TextureType::texture_3d:
        SGL_CHECK(
            desc.width > 0 && desc.height > 0 && desc.depth > 0,
            "Invalid dimensions (width={}, height={}, depth={}) for 3D texture.",
            desc.width,
            desc.height,
            desc.depth
        );
        break;
    case TextureType::texture_cube:
    case TextureType::texture_cube_array:
        SGL_CHECK(
            desc.width > 0 && desc.height > 0 && desc.depth == 1,
            "Invalid dimensions (width={}, height={}, depth={}) for cube texture.",
            desc.width,
            desc.height,
            desc.depth
        );
        break;
    }

    switch (desc.type) {
    case TextureType::texture_1d:
    case TextureType::texture_2d:
    case TextureType::texture_2d_ms:
    case TextureType::texture_3d:
    case TextureType::texture_cube:
        SGL_CHECK(desc.array_length == 1, "Invalid array length ({}) for non-array texture.", desc.array_length);
        break;
    case TextureType::texture_1d_array:
    case TextureType::texture_2d_array:
    case TextureType::texture_2d_ms_array:
    case TextureType::texture_cube_array:
        SGL_CHECK(desc.array_length >= 1, "Invalid array length ({}) for array texture.", desc.array_length);
        break;
    }

    if (desc.type == TextureType::texture_2d_ms || desc.type == TextureType::texture_2d_ms_array) {
        SGL_CHECK(desc.sample_count >= 1, "Invalid sample count ({}) for multisampled texture.", desc.sample_count);
    } else {
        SGL_CHECK(desc.sample_count == 1, "Invalid sample count ({}) for non-multisampled texture.", desc.sample_count);
    }

    if (desc.mip_count == ALL_MIPS)
        desc.mip_count = stdx::bit_width(std::max({desc.width, desc.height, desc.depth}));
}

Texture::Texture(ref<Device> device, TextureDesc desc)
    : Resource(std::move(device))
    , m_desc(std::move(desc))
{
    process_texture_desc(m_desc);

    rhi::TextureDesc rhi_desc;
    rhi_desc.type = static_cast<rhi::TextureType>(m_desc.type);
    rhi_desc.memoryType = static_cast<rhi::MemoryType>(m_desc.memory_type);
    rhi_desc.usage = static_cast<rhi::TextureUsage>(m_desc.usage);
    rhi_desc.defaultState = static_cast<rhi::ResourceState>(m_desc.default_state);
    rhi_desc.size.width = static_cast<rhi::Size>(m_desc.width);
    rhi_desc.size.height = static_cast<rhi::Size>(m_desc.height);
    rhi_desc.size.depth = static_cast<rhi::Size>(m_desc.depth);
    rhi_desc.arrayLength = m_desc.array_length;
    rhi_desc.mipCount = m_desc.mip_count;
    rhi_desc.format = static_cast<rhi::Format>(m_desc.format);
    rhi_desc.sampleCount = m_desc.sample_count;
    rhi_desc.sampleQuality = m_desc.sample_quality;
    rhi_desc.optimalClearValue = nullptr; // TODO(slang-rhi)
    rhi_desc.sampler = m_desc.sampler ? m_desc.sampler->rhi_sampler() : nullptr;
    rhi_desc.label = m_desc.label.empty() ? nullptr : m_desc.label.c_str();

    if (m_desc.memory_type == MemoryType::device_local)
        rhi_desc.usage |= rhi::TextureUsage::CopySource | rhi::TextureUsage::CopyDestination;

    SLANG_RHI_CALL(m_device->rhi_device()->createTexture(rhi_desc, nullptr, m_rhi_texture.writeRef()), m_device);

    // Upload init data.
    if (!m_desc.data.empty()) {
        // Record all subresource uploads into one command buffer.
        ref<CommandEncoder> command_encoder = m_device->create_command_encoder();
        for (uint32_t subresource = 0; subresource < m_desc.data.size(); ++subresource) {
            uint32_t layer = subresource / m_desc.mip_count;
            uint32_t mip = subresource % m_desc.mip_count;

            SubresourceData subresource_data = m_desc.data[subresource];
            if (subresource_data.row_pitch == 0 && subresource_data.slice_pitch == 0) {
                SubresourceLayout subresource_layout = get_subresource_layout(mip, 1);
                subresource_data.row_pitch = subresource_layout.row_pitch;
                subresource_data.slice_pitch = subresource_layout.slice_pitch;
                SGL_CHECK_EQ(subresource_data.size, subresource_layout.size_in_bytes);
            }
            SGL_CHECK(subresource_data.row_pitch > 0, "Invalid row pitch.");
            SGL_CHECK(subresource_data.slice_pitch > 0, "Invalid slice pitch.");
            SGL_CHECK(subresource_data.size > 0, "Invalid size.");

            SGL_CHECK_LT(layer, layer_count());
            command_encoder->upload_texture_data(this, layer, mip, subresource_data);
        }
        m_device->submit_command_buffer(command_encoder->finish());
        if (m_desc.mip_count > 1) {
            // TODO generate mip maps
        }
    }

    // Clear initial data field in desc.
    m_desc.data = {};
}

Texture::Texture(ref<Device> device, TextureDesc desc, rhi::ITexture* resource)
    : Resource(std::move(device))
    , m_desc(std::move(desc))
{
    process_texture_desc(m_desc);

    m_rhi_texture = resource;
}

Texture::~Texture() { }

SubresourceLayout Texture::get_subresource_layout(uint32_t mip, uint32_t row_alignment) const
{
    SGL_CHECK_LT(mip, mip_count());

    rhi::SubresourceLayout rhi_layout;
    SLANG_RHI_CALL(m_rhi_texture->getSubresourceLayout(mip, row_alignment, &rhi_layout), m_device);

    return layout_from_rhilayout(rhi_layout);
}

void Texture::set_subresource_data(uint32_t layer, uint32_t mip, SubresourceData subresource_data)
{
    SGL_CHECK_LT(layer, layer_count());
    SGL_CHECK_LT(mip, mip_count());

    m_device->upload_texture_data(this, layer, mip, subresource_data);
}

OwnedSubresourceData Texture::get_subresource_data(uint32_t layer, uint32_t mip) const
{
    SGL_CHECK_LT(layer, layer_count());
    SGL_CHECK_LT(mip, mip_count());

    return m_device->read_texture_data(this, layer, mip);
}

ref<TextureView> Texture::create_view(TextureViewDesc desc)
{
    return m_device->create_texture_view(this, std::move(desc));
}

DescriptorHandle Texture::descriptor_handle_ro() const
{
    rhi::DescriptorHandle rhi_handle = {};
    SLANG_RHI_CALL(
        m_rhi_texture->getDefaultView()->getDescriptorHandle(rhi::DescriptorHandleAccess::Read, &rhi_handle),
        m_device
    );
    return DescriptorHandle(rhi_handle);
}

DescriptorHandle Texture::descriptor_handle_rw() const
{
    rhi::DescriptorHandle rhi_handle = {};
    SLANG_RHI_CALL(
        m_rhi_texture->getDefaultView()->getDescriptorHandle(rhi::DescriptorHandleAccess::ReadWrite, &rhi_handle),
        m_device
    );
    return DescriptorHandle(rhi_handle);
}

DescriptorHandle Texture::descriptor_handle_combined() const
{
    rhi::DescriptorHandle rhi_handle = {};
    SLANG_RHI_CALL(m_rhi_texture->getDefaultView()->getCombinedTextureSamplerDescriptorHandle(&rhi_handle), m_device);
    return DescriptorHandle(rhi_handle);
}

void Texture::write_to_cursor(const ShaderCursor& cursor, const Texture* value)
{
    cursor.set_texture(ref<const Texture>(value));
}

void Texture::write_slangpy_signature(SignatureBuffer& signature, const Texture* value)
{
    SGL_CHECK(value, "Cannot write a SlangPy signature for a null texture pointer.");
    char temp[256];
    std::snprintf(
        temp,
        sizeof(temp),
        "[%d,%d,%d,%d]",
        int(value->m_desc.type),
        int(value->m_desc.usage),
        int(value->m_desc.format),
        int(value->m_desc.array_length)
    );
    signature.add(temp);
}

NativeHandle Texture::shared_handle() const
{
    rhi::NativeHandle rhi_handle = {};
    m_rhi_texture->getSharedHandle(&rhi_handle);
    return NativeHandle(rhi_handle);
}

DeviceChild::MemoryUsage Texture::memory_usage() const
{
    rhi::Size size = 0, alignment = 0;
    SLANG_RHI_CALL(
        m_device->rhi_device()->getTextureAllocationInfo(m_rhi_texture->getDesc(), &size, &alignment),
        m_device
    );
    return {.device = size};
}

ref<Bitmap> Texture::to_bitmap(uint32_t layer, uint32_t mip) const
{
    SGL_CHECK_LT(layer, layer_count());
    SGL_CHECK_LT(mip, mip_count());
    SGL_CHECK(
        m_desc.type == TextureType::texture_2d || m_desc.type == TextureType::texture_2d_array,
        "Cannot convert non-2D texture to bitmap."
    );

    const FormatInfo& info = get_format_info(m_desc.format);
    if (info.is_compressed)
        SGL_THROW("Cannot convert compressed texture to bitmap.");
    if (info.is_depth_stencil())
        SGL_THROW("Cannot convert depth/stencil texture to bitmap.");
    if (!info.has_equal_channel_bits())
        SGL_THROW("Cannot convert texture with unequal channel bits to bitmap.");
    uint32_t channel_bit_count = info.channel_bit_count[0];
    if (channel_bit_count != 8 && channel_bit_count != 16 && channel_bit_count != 32 && channel_bit_count != 64)
        SGL_THROW("Cannot convert texture with non-8/16/32/64 bit channels to bitmap.");

    static const std::map<uint32_t, Bitmap::PixelFormat> pixel_format_map = {
        {1, Bitmap::PixelFormat::r},
        {2, Bitmap::PixelFormat::rg},
        {3, Bitmap::PixelFormat::rgb},
        {4, Bitmap::PixelFormat::rgba},
    };

    static const std::map<FormatType, std::map<uint32_t, Bitmap::ComponentType>> component_type_map = {
        {FormatType::float_,
         {
             {16, Bitmap::ComponentType::float16},
             {32, Bitmap::ComponentType::float32},
             {64, Bitmap::ComponentType::float64},
         }},
        {FormatType::unorm,
         {
             {8, Bitmap::ComponentType::uint8},
             {16, Bitmap::ComponentType::uint16},
             {32, Bitmap::ComponentType::uint32},
             {64, Bitmap::ComponentType::uint64},
         }},
        {FormatType::unorm_srgb,
         {
             {8, Bitmap::ComponentType::uint8},
             {16, Bitmap::ComponentType::uint16},
             {32, Bitmap::ComponentType::uint32},
             {64, Bitmap::ComponentType::uint64},
         }},
        {FormatType::snorm,
         {
             {8, Bitmap::ComponentType::int8},
             {16, Bitmap::ComponentType::int16},
             {32, Bitmap::ComponentType::int32},
             {64, Bitmap::ComponentType::int64},
         }},
        {FormatType::uint,
         {
             {8, Bitmap::ComponentType::uint8},
             {16, Bitmap::ComponentType::uint16},
             {32, Bitmap::ComponentType::uint32},
             {64, Bitmap::ComponentType::uint64},
         }},
        {FormatType::sint,
         {
             {8, Bitmap::ComponentType::int8},
             {16, Bitmap::ComponentType::int16},
             {32, Bitmap::ComponentType::int32},
             {64, Bitmap::ComponentType::int64},
         }},
    };

    auto it = pixel_format_map.find(info.channel_count);
    if (it == pixel_format_map.end())
        SGL_THROW("Unsupported channel count.");
    Bitmap::PixelFormat pixel_format = it->second;

    auto it1 = component_type_map.find(info.type);
    if (it1 == component_type_map.end())
        SGL_THROW("Unsupported format type.");
    auto it2 = it1->second.find(channel_bit_count);
    if (it2 == it1->second.end())
        SGL_THROW("Unsupported channel bits.");
    Bitmap::ComponentType component_type = it2->second;

    OwnedSubresourceData subresource_data = get_subresource_data(layer, mip);

    uint32_t width = get_mip_width(mip);
    uint32_t height = get_mip_height(mip);

    ref<Bitmap> bitmap = ref<Bitmap>(new Bitmap(pixel_format, component_type, width, height));
    bitmap->set_srgb_gamma(info.is_srgb_format());

    // TODO would be better to avoid this extra copy
    size_t bitmap_row_pitch = bitmap->width() * bitmap->bytes_per_pixel();
    if (subresource_data.row_pitch == bitmap_row_pitch) {
        // If the row pitch matches the bitmap's row pitch, we can copy the entire data in one go.
        std::memcpy(bitmap->data(), subresource_data.data, subresource_data.size);
    } else {
        // Otherwise copy each row separately to handle different row pitches.
        uint8_t* dst = reinterpret_cast<uint8_t*>(bitmap->data());
        const uint8_t* src = reinterpret_cast<const uint8_t*>(subresource_data.data);
        for (uint32_t y = 0; y < height; ++y) {
            std::memcpy(dst, src, bitmap_row_pitch);
            dst += bitmap_row_pitch;
            src += subresource_data.row_pitch;
        }
    }

    return bitmap;
}

std::string Texture::to_string() const
{
    return fmt::format(
        "Texture(\n"
        "  device = {},\n"
        "  type = {},\n"
        "  width = {},\n"
        "  height = {},\n"
        "  depth = {},\n"
        "  mip_count = {},\n"
        "  array_length = {},\n"
        "  sample_count = {},\n"
        "  format = {},\n"
        "  usage = {},\n"
        "  memory_type = {},\n"
        "  size = {},\n"
        "  label = {}\n"
        ")",
        m_device,
        m_desc.type,
        m_desc.width,
        m_desc.height,
        m_desc.depth,
        m_desc.mip_count,
        m_desc.array_length,
        m_desc.sample_count,
        m_desc.format,
        m_desc.usage,
        m_desc.memory_type,
        string::format_byte_size(memory_usage().device),
        m_desc.label
    );
}

// ----------------------------------------------------------------------------
// TextureView
// ----------------------------------------------------------------------------

TextureView::TextureView(ref<Device> device, ref<Texture> texture, TextureViewDesc desc)
    : DeviceChild(std::move(device))
    , m_texture(std::move(texture))
    , m_desc(std::move(desc))
{
    if (m_desc.format == Format::undefined)
        m_desc.format = m_texture->format();

    uint32_t layer_count = m_texture->layer_count();
    SGL_CHECK(m_desc.subresource_range.layer < layer_count, "'layer' out of range");
    SGL_CHECK(
        (m_desc.subresource_range.layer_count == ALL_LAYERS)
            || (m_desc.subresource_range.layer + m_desc.subresource_range.layer_count <= layer_count),
        "'layer_count' out of range"
    );
    if (m_desc.subresource_range.layer_count == ALL_LAYERS) {
        m_desc.subresource_range.layer_count = layer_count - m_desc.subresource_range.layer;
    }

    uint32_t mip_count = m_texture->mip_count();
    SGL_CHECK(m_desc.subresource_range.mip < mip_count, "'mip' out of range");
    SGL_CHECK(
        m_desc.subresource_range.mip_count == ALL_MIPS
            || m_desc.subresource_range.mip + m_desc.subresource_range.mip_count <= mip_count,
        "'mip_count' out of range"
    );
    if (m_desc.subresource_range.mip_count == ALL_MIPS) {
        m_desc.subresource_range.mip_count = mip_count - m_desc.subresource_range.mip;
    }

    rhi::TextureViewDesc rhi_desc{
        .format = static_cast<rhi::Format>(m_desc.format),
        .aspect = static_cast<rhi::TextureAspect>(m_desc.aspect),
        .subresourceRange{
            .layer = m_desc.subresource_range.layer,
            .layerCount = m_desc.subresource_range.layer_count,
            .mip = m_desc.subresource_range.mip,
            .mipCount = m_desc.subresource_range.mip_count,
        },
        .sampler = m_desc.sampler ? m_desc.sampler->rhi_sampler() : nullptr,
        .label = m_desc.label.empty() ? nullptr : m_desc.label.c_str(),
    };
    SLANG_RHI_CALL(
        m_device->rhi_device()->createTextureView(m_texture->rhi_texture(), rhi_desc, m_rhi_texture_view.writeRef()),
        m_device
    );
}

DescriptorHandle TextureView::descriptor_handle_ro() const
{
    rhi::DescriptorHandle rhi_handle = {};
    SLANG_RHI_CALL(m_rhi_texture_view->getDescriptorHandle(rhi::DescriptorHandleAccess::Read, &rhi_handle), m_device);
    return DescriptorHandle(rhi_handle);
}

DescriptorHandle TextureView::descriptor_handle_rw() const
{
    rhi::DescriptorHandle rhi_handle = {};
    SLANG_RHI_CALL(
        m_rhi_texture_view->getDescriptorHandle(rhi::DescriptorHandleAccess::ReadWrite, &rhi_handle),
        m_device
    );
    return DescriptorHandle(rhi_handle);
}

DescriptorHandle TextureView::descriptor_handle_combined() const
{
    rhi::DescriptorHandle rhi_handle = {};
    SLANG_RHI_CALL(m_rhi_texture_view->getCombinedTextureSamplerDescriptorHandle(&rhi_handle), m_device);
    return DescriptorHandle(rhi_handle);
}

NativeHandle TextureView::native_handle() const
{
    rhi::NativeHandle rhi_handle = {};
    m_rhi_texture_view->getNativeHandle(&rhi_handle);
    return NativeHandle(rhi_handle);
}

void TextureView::write_to_cursor(const ShaderCursor& cursor, const TextureView* value)
{
    cursor.set_texture_view(ref<const TextureView>(value));
}

std::string TextureView::to_string() const
{
    return fmt::format(
        "TextureView(\n"
        "  device = {},\n"
        "  texture = {},\n"
        "  format = {},\n"
        "  aspect = {},\n"
        "  subresource_range = {},\n"
        "  label = {}\n"
        ")",
        m_device,
        string::indent(m_texture->to_string()),
        m_desc.format,
        m_desc.aspect,
        m_desc.subresource_range.to_string(),
        m_desc.label
    );
}

} // namespace sgl
