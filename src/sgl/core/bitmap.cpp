// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/*
This is a modified version of the bitmap.cpp file from Mitsuba 3.0 found at
https://github.com/mitsuba-renderer/mitsuba3/blob/master/src/core/bitmap.cpp

Original license below:

Copyright (c) 2017 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

You are under no obligation whatsoever to provide any bug fixes, patches, or
upgrades to the features, functionality or performance of the source code
("Enhancements") to anyone; however, if you choose to make your Enhancements
available either publicly, or directly to the author of this software, without
imposing a separate written license agreement for such Enhancements, then you
hereby grant the following license: a non-exclusive, royalty-free perpetual
license to install, use, modify, prepare derivative works, incorporate into
other computer software, distribute, and sublicense such enhancements or
derivative works thereof, in binary and source code form.
*/

#include "bitmap.h"

#include "sgl/core/config.h"
#include "sgl/core/macros.h"
#include "sgl/core/error.h"
#include "sgl/core/logger.h"
#include "sgl/core/file_stream.h"
#include "sgl/core/string.h"
#include "sgl/core/thread.h"
#include "sgl/core/type_utils.h"
#include "sgl/core/dds_file.h"
#include "sgl/core/downsample.h"
#include "sgl/core/bc_codec.h"
#include "sgl/core/bc_types.h"
#include "sgl/device/native_formats.h"

#include "sgl/math/float16.h"
#include "sgl/math/scalar_types.h"

#include "sgl/stl/bit.h"

#define STBI_MALLOC(size) std::malloc(size)
#define STBI_REALLOC(data, size) std::realloc(data, size)
#define STBI_FREE(data) std::free(data)
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

SGL_DIAGNOSTIC_PUSH
SGL_DISABLE_MSVC_WARNING(4996)
SGL_DISABLE_CLANG_WARNING("-Wdeprecated-declarations")
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
SGL_DIAGNOSTIC_POP

#if SGL_HAS_LIBPNG
#include <png.h>
#endif

#if SGL_HAS_LIBJPEG
#include <jpeglib.h>
#endif

#if SGL_HAS_OPENEXR
#include <ImfInputFile.h>
#include <ImfStandardAttributes.h>
#include <ImfRgbaYca.h>
#include <ImfOutputFile.h>
#include <ImfChannelList.h>
#include <ImfFrameBuffer.h>
#include <ImfStringAttribute.h>
#include <ImfIntAttribute.h>
#include <ImfFloatAttribute.h>
#include <ImfDoubleAttribute.h>
#include <ImfCompressionAttribute.h>
#include <ImfVecAttribute.h>
#include <ImfMatrixAttribute.h>
#include <ImfVersion.h>
#include <ImfIO.h>
#include <ImathBox.h>
#include <openexr.h>
#else
SGL_DIAGNOSTIC_PUSH
SGL_DISABLE_MSVC_WARNING(4245 4706 4702)
#define TINYEXR_IMPLEMENTATION
#define TINYEXR_USE_MINIZ 0
#define TINYEXR_USE_STB_ZLIB 1
#include <tinyexr.h>
SGL_DIAGNOSTIC_POP
#endif

#include <algorithm>
#include <new>
#include <numeric>
#include <map>
#include <mutex>

SGL_DISABLE_MSVC_WARNING(4611)

namespace sgl {

namespace {

    /// Name of a stream for log and error messages.
    std::string stream_name(Stream* stream)
    {
        auto fs = dynamic_cast<FileStream*>(stream);
        return fs ? string::from_path(fs->path()) : "<stream>";
    }

    void check_path_write_format(const std::filesystem::path& path, Bitmap::FileFormat format)
    {
        bool is_dds = format == Bitmap::FileFormat::dds;
        if (format == Bitmap::FileFormat::auto_)
            is_dds = string::to_lower(path.extension().string()) == ".dds";
        SGL_CHECK(!is_dds, "Bitmap: writing DDS files is not supported");
    }

    bool is_direct_bitmap_format(Format format, const FormatInfo& info)
    {
        if (info.is_compressed || info.is_depth_stencil() || info.channel_count < 1 || info.channel_count > 4
            || info.type == FormatType::unknown)
            return false;

        if (format == Format::bgra8_unorm || format == Format::bgra8_unorm_srgb || format == Format::bgrx8_unorm
            || format == Format::bgrx8_unorm_srgb)
            return false;

        uint32_t channel_bits = info.channel_bit_count[0];
        if (channel_bits != 8 && channel_bits != 16 && channel_bits != 32)
            return false;
        for (uint32_t channel = 1; channel < info.channel_count; ++channel) {
            if (info.channel_bit_count[channel] != channel_bits)
                return false;
        }
        return info.bytes_per_block == info.channel_count * (channel_bits / 8);
    }

    /// Expand RGB pixels to RGBA with a constant alpha value.
    template<typename T>
    void append_opaque_alpha(const T* src, T* dst, size_t pixel_count, T alpha)
    {
        if constexpr (sizeof(T) == 1) {
            // Move whole 4-byte words; the last pixel is copied separately to avoid reading past the source.
            const uint32_t alpha_bits = uint32_t(alpha) << 24;
            for (size_t i = 0; i + 1 < pixel_count; ++i) {
                uint32_t rgbx;
                std::memcpy(&rgbx, src + 3 * i, 4);
                rgbx = (rgbx & 0x00ffffffu) | alpha_bits;
                std::memcpy(dst + 4 * i, &rgbx, 4);
            }
            if (pixel_count > 0) {
                const size_t i = pixel_count - 1;
                std::memcpy(dst + 4 * i, src + 3 * i, 3);
                dst[4 * i + 3] = alpha;
            }
        } else {
            for (size_t i = 0; i < pixel_count; ++i) {
                dst[4 * i + 0] = src[3 * i + 0];
                dst[4 * i + 1] = src[3 * i + 1];
                dst[4 * i + 2] = src[3 * i + 2];
                dst[4 * i + 3] = alpha;
            }
        }
    }

} // namespace

Bitmap::Bitmap(
    PixelFormat pixel_format,
    ComponentType component_type,
    uint32_t width,
    uint32_t height,
    uint32_t channel_count,
    const std::vector<std::string>& channel_names,
    void* data,
    std::optional<bool> srgb_gamma
)
    : m_pixel_format(pixel_format)
    , m_component_type(component_type)
    , m_width(width)
    , m_height(height)
    , m_data(static_cast<uint8_t*>(data))
{
    SGL_CHECK(
        pixel_format != PixelFormat::multi_channel || channel_count > 0,
        "Expected non-zero channel count for multi-channel pixel format."
    );

    // If not specified, use sRGB gamma by default for 8-bit and 16-bit images.
    if (srgb_gamma.has_value())
        m_srgb_gamma = srgb_gamma.value();
    else
        m_srgb_gamma = (m_component_type == ComponentType::uint8) || (m_component_type == ComponentType::uint16);

    rebuild_pixel_struct(channel_count, channel_names);

    if (!m_data)
        allocate_data(buffer_size());
}

Bitmap::Bitmap(const Bitmap& other)
    : Object() // gcc complains otherwise
    , m_pixel_format(other.m_pixel_format)
    , m_component_type(other.m_component_type)
    , m_pixel_struct(new DataStruct(*other.m_pixel_struct))
    , m_width(other.m_width)
    , m_height(other.m_height)
    , m_srgb_gamma(other.m_srgb_gamma)
{
    allocate_data(other.buffer_size());
    std::memcpy(m_data, other.m_data, other.buffer_size());
}

Bitmap::Bitmap(Bitmap&& other)
    : m_pixel_format(std::exchange(other.m_pixel_format, PixelFormat(0)))
    , m_component_type(std::exchange(other.m_component_type, ComponentType(0)))
    , m_pixel_struct(std::exchange(other.m_pixel_struct, nullptr))
    , m_width(std::exchange(other.m_width, 0))
    , m_height(std::exchange(other.m_height, 0))
    , m_srgb_gamma(std::exchange(other.m_srgb_gamma, false))
    , m_owned_data(std::move(other.m_owned_data))
    , m_data(std::exchange(other.m_data, nullptr))
{
}

Bitmap::Bitmap(Stream* stream, FileFormat format)
{
    read(stream, format, {});
}

Bitmap::Bitmap(Stream* stream, FileFormat format, const ReadOptions& options)
{
    read(stream, format, options);
}

Bitmap::Bitmap(const std::filesystem::path& path, FileFormat format)
{
    FileStream stream(path, FileStream::Mode::read);
    read(&stream, format, {});
}

std::vector<ref<Bitmap>> Bitmap::read_multiple(std::span<std::filesystem::path> paths, FileFormat format)
{
    std::vector<ref<Bitmap>> bitmaps(paths.size());
    thread::parallel_for(
        thread::blocked_range<size_t>(0, paths.size()),
        [&](const thread::blocked_range<size_t>& range)
        {
            size_t i = range.begin();
            bitmaps[i] = make_ref<Bitmap>(paths[i], format);
        }
    );
    return bitmaps;
}

void Bitmap::write(Stream* stream, FileFormat format, int quality) const
{
    SGL_UNUSED(quality);

    auto fs = dynamic_cast<FileStream*>(stream);

    if (format == FileFormat::auto_) {
        SGL_CHECK(fs, "Unable to determine image file format without a filename.");
        std::string extension = string::to_lower(fs->path().extension().string());
        if (extension == ".png")
            format = FileFormat::png;
        else if (extension == ".jpg" || extension == ".jpeg")
            format = FileFormat::jpg;
        else if (extension == ".bmp")
            format = FileFormat::bmp;
        else if (extension == ".tga")
            format = FileFormat::tga;
        else if (extension == ".hdr" || extension == ".rgbe")
            format = FileFormat::hdr;
        else if (extension == ".exr")
            format = FileFormat::exr;
        else
            SGL_THROW("Unsupported image file extension \"%s\"", extension);
    }

    log_debug(
        "Writing {} file \"{}\" ({}x{}, {}, {}) ...",
        format,
        stream_name(stream),
        m_width,
        m_height,
        m_pixel_format,
        m_component_type
    );

    switch (format) {
    case FileFormat::png:
        if (quality == -1)
            quality = 5;
        write_png(stream, quality);
        break;
    case FileFormat::jpg:
        if (quality == -1)
            quality = 100;
        write_jpg(stream, quality);
        break;
    case FileFormat::bmp:
        write_bmp(stream);
        break;
    case FileFormat::tga:
        write_tga(stream);
        break;
    case FileFormat::hdr:
        write_hdr(stream);
        break;
    case FileFormat::exr:
        write_exr(stream, quality);
        break;
    default:
        SGL_THROW("Invalid file format!");
    }
}

void Bitmap::write(const std::filesystem::path& path, FileFormat format, int quality) const
{
    check_path_write_format(path, format);
    auto stream = make_ref<FileStream>(path, FileStream::Mode::write);
    write(stream, format, quality);
}

void Bitmap::write_async(const std::filesystem::path& path, FileFormat format, int quality) const
{
    check_path_write_format(path, format);
    // Increment reference count to ensure that the bitmap is not destroyed before written.
    this->inc_ref();
    thread::global_task_group().do_async(
        [=, this]()
        {
            this->write(path, format, quality);
            this->dec_ref();
        }
    );
}

std::vector<std::string> Bitmap::channel_names() const
{
    std::vector<std::string> names(m_pixel_struct->field_count());
    for (size_t i = 0; i < names.size(); ++i)
        names[i] = m_pixel_struct->operator[](i).name;
    return names;
}

void Bitmap::set_srgb_gamma(bool srgb_gamma)
{
    m_srgb_gamma = srgb_gamma;
    // Adjust pixel struct flags.
    if (m_pixel_format != PixelFormat::multi_channel) {
        for (DataStruct::Field& field : *m_pixel_struct) {
            if (field.name != "A") {
                if (m_srgb_gamma)
                    field.flags |= DataStruct::Flags::srgb_gamma;
                else
                    field.flags &= ~DataStruct::Flags::srgb_gamma;
            }
        }
    }
}

void Bitmap::clear()
{
    std::memset(m_data, 0, buffer_size());
}

void Bitmap::vflip()
{
    size_t row_size = buffer_size() / m_height;
    size_t half_height = m_height / 2;
    uint8_t* temp = reinterpret_cast<uint8_t*>(alloca(row_size));
    uint8_t* data = uint8_data();
    for (size_t i = 0, j = m_height - 1; i < half_height; ++i) {
        std::memcpy(temp, data + i * row_size, row_size);
        std::memcpy(data + i * row_size, data + j * row_size, row_size);
        std::memcpy(data + j * row_size, temp, row_size);
        j--;
    }
}

std::vector<std::pair<std::string, ref<Bitmap>>> Bitmap::split() const
{
    if (m_pixel_format != PixelFormat::multi_channel)
        return {{"", ref(const_cast<Bitmap*>(this))}};

    // Split fields by prefix.
    std::multimap<std::string, std::pair<std::string, DataStruct::Field*>> split_fields;
    for (DataStruct::Field& field : *m_pixel_struct) {
        size_t pos = field.name.find_last_of(".");
        std::string prefix;
        std::string suffix;
        if (pos == std::string::npos) {
            suffix = field.name;
        } else {
            prefix = field.name.substr(0, pos);
            suffix = field.name.substr(pos + 1);
        }
        split_fields.emplace(prefix, std::make_pair(suffix, &field));
    }

    std::vector<std::pair<std::string, ref<Bitmap>>> result;

    for (auto it = split_fields.begin(); it != split_fields.end();) {
        std::string prefix = it->first;
        auto range = split_fields.equal_range(prefix);

        std::vector<std::string> field_names;
        std::string field_format;
        for (auto it2 = range.first; it2 != range.second; ++it2) {
            field_names.push_back(it2->second.first);
            if (!field_format.empty())
                field_format += "|";
            field_format += string::to_lower(it2->second.first);
        }

        // Determine common pixel formats.
        PixelFormat pixel_format = PixelFormat::multi_channel;
        if (field_format == "y")
            pixel_format = PixelFormat::y;
        else if (field_format == "y|a")
            pixel_format = PixelFormat::ya;
        else if (field_format == "r")
            pixel_format = PixelFormat::r;
        else if (field_format == "r|g")
            pixel_format = PixelFormat::rg;
        else if (field_format == "r|g|b")
            pixel_format = PixelFormat::rgb;
        else if (field_format == "r|g|b|a")
            pixel_format = PixelFormat::rgba;

        ref<Bitmap> target;
        if (pixel_format == PixelFormat::multi_channel) {
            target = ref(new Bitmap(
                pixel_format,
                m_component_type,
                m_width,
                m_height,
                narrow_cast<uint32_t>(field_names.size()),
                field_names
            ));
        } else {
            target = ref(new Bitmap(pixel_format, m_component_type, m_width, m_height));
        }

        target->set_srgb_gamma(m_srgb_gamma);

        ref<DataStruct> target_struct = ref(new DataStruct(*target->pixel_struct()));
        for (auto it2 = range.first; it2 != range.second; ++it2) {
            std::string field_name
                = pixel_format == PixelFormat::multi_channel ? it2->second.first : string::to_upper(it2->second.first);
            target_struct->field(field_name).name = it2->second.second->name;
        }

        DataStructConverter converter(m_pixel_struct, target_struct);
        converter.convert(data(), target->data(), pixel_count());

        result.push_back({prefix, target});
        it = range.second;
    }

    return result;
}

ref<Bitmap> Bitmap::convert(PixelFormat pixel_format, ComponentType component_type, bool srgb_gamma) const
{
    uint32_t channel_count = 0;
    std::vector<std::string> channel_names;
    if (m_pixel_format == PixelFormat::multi_channel && pixel_format == PixelFormat::multi_channel) {
        channel_count = this->channel_count();
        channel_names = this->channel_names();
    }
    ref<Bitmap> result
        = make_ref<Bitmap>(pixel_format, component_type, m_width, m_height, channel_count, channel_names);
    result->set_srgb_gamma(srgb_gamma);
    convert(result);
    return result;
}

void Bitmap::convert(Bitmap* target) const
{
    if (width() != target->width() || height() != target->height())
        SGL_THROW(
            "Bitmap dimensions do not match (source image is {}x{} vs target image {}x{})!",
            width(),
            height(),
            target->width(),
            target->height()
        );

    bool src_is_rgb = m_pixel_format == PixelFormat::rgb || m_pixel_format == PixelFormat::rgba;
    bool src_is_y = m_pixel_format == PixelFormat::y || m_pixel_format == PixelFormat::ya;

    const DataStruct* src_struct = pixel_struct();
    ref<DataStruct> dst_struct = make_ref<DataStruct>(*target->pixel_struct());

    for (DataStruct::Field& field : *dst_struct) {
        if (src_struct->has_field(field.name)) {
            continue;
        }
        if (field.name == "Y") {
            if (src_is_y) {
                field.name = "Y";
                continue;
            } else if (src_is_rgb) {
                field.blend = {{0.2126, "R"}, {0.7152, "G"}, {0.0722, "B"}};
                continue;
            }
        }
        if (field.name == "R") {
            if (src_is_y) {
                field.name = "Y";
                continue;
            }
        }
        if (field.name == "G") {
            if (src_is_y) {
                field.name = "Y";
                continue;
            }
        }
        if (field.name == "B") {
            if (src_is_y) {
                field.name = "Y";
                continue;
            }
        }
        if (field.name == "A") {
            field.default_value = DataStruct::is_float(field.type) ? 1.0 : DataStruct::type_range(field.type).second;
            field.flags |= DataStruct::Flags::default_;
            continue;
        }
        SGL_THROW("Unable to convert bitmap: cannot determine how to derive field \"{}\" in target image!", field.name);
    }

    // Fast path: RGB -> RGBA without changing component type or encoding only appends an opaque alpha channel.
    if (m_pixel_format == PixelFormat::rgb && target->pixel_format() == PixelFormat::rgba
        && m_component_type == target->component_type() && m_srgb_gamma == target->srgb_gamma()) {
        switch (m_component_type) {
        case ComponentType::uint8:
            return append_opaque_alpha(data_as<uint8_t>(), target->data_as<uint8_t>(), pixel_count(), uint8_t(255));
        case ComponentType::uint16:
            return append_opaque_alpha(
                data_as<uint16_t>(),
                target->data_as<uint16_t>(),
                pixel_count(),
                uint16_t(65535)
            );
        case ComponentType::float16:
            return append_opaque_alpha(
                data_as<math::float16_t>(),
                target->data_as<math::float16_t>(),
                pixel_count(),
                math::float16_t(1.f)
            );
        case ComponentType::float32:
            return append_opaque_alpha(data_as<float>(), target->data_as<float>(), pixel_count(), 1.f);
        default:
            break;
        }
    }

    ref<DataStructConverter> converter = make_ref<DataStructConverter>(src_struct, dst_struct);
    converter->convert(data(), target->data(), pixel_count());
}

bool Bitmap::operator==(const Bitmap& other) const
{
    return m_pixel_format == other.m_pixel_format && m_component_type == other.m_component_type
        && *m_pixel_struct == *other.m_pixel_struct && m_width == other.m_width && m_height == other.m_height
        && m_srgb_gamma == other.m_srgb_gamma && std::memcmp(m_data, other.m_data, buffer_size()) == 0;
}

std::string Bitmap::to_string() const
{
    return fmt::format(
        "Bitmap(\n"
        "  pixel_format = {},\n"
        "  component_type = {},\n"
        "  width = {},\n"
        "  height = {},\n"
        "  srgb_gamma = {},\n"
        "  pixel_struct = {},\n"
        "  data = {}\n"
        ")",
        m_pixel_format,
        m_component_type,
        m_width,
        m_height,
        m_srgb_gamma,
        string::indent(m_pixel_struct->to_string()),
        string::format_byte_size(buffer_size())
    );
}

Bitmap::FileFormat Bitmap::detect_file_format(Stream* stream)
{
    FileFormat format = FileFormat::unknown;

    size_t pos = stream->tell();
    uint8_t header[8];
    stream->read(header, 8);

    if (header[0] == 'B' && header[1] == 'M') {
        format = FileFormat::bmp;
    } else if (header[0] == '#' && header[1] == '?') {
        format = FileFormat::hdr;
    } else if (header[0] == 0xFF && header[1] == 0xD8) {
        format = FileFormat::jpg;
    } else if (header[0] == 0x89 && header[1] == 0x50 && //
               header[2] == 0x4E && header[3] == 0x47 && //
               header[4] == 0x0D && header[5] == 0x0A && //
               header[6] == 0x1A && header[7] == 0x0A) {
        format = FileFormat::png;
    } else if (header[0] == 0x76 && header[1] == 0x2F && //
               header[2] == 0x31 && header[3] == 0x01) {
        format = FileFormat::exr;
    } else if (header[0] == 0x44 && header[1] == 0x44 && //
               header[2] == 0x53 && header[3] == 0x20) {
        format = FileFormat::dds;
    } else {
        // Check for TGAv1 file
        char spec[10];
        stream->read(spec, 10);
        if ((header[1] == 0 || header[1] == 1)
            && (header[2] == 1 || header[2] == 2 || header[2] == 3 || header[2] == 9 || header[2] == 10
                || header[2] == 11)
            && (spec[8] == 8 || spec[8] == 16 || spec[8] == 24 || spec[8] == 32))
            format = FileFormat::tga;

        // Check for a TGAv2 file
        char footer[18];
        stream->seek(stream->size() - 18);
        stream->read(footer, 18);
        if (footer[17] == 0 && strncmp(footer, "TRUEVISION-XFILE.", 17) == 0)
            format = FileFormat::tga;
    }
    stream->seek(pos);
    return format;
}

void Bitmap::static_init() { }

void Bitmap::static_shutdown() { }

bool Bitmap::supports_png_metadata()
{
    return SGL_HAS_LIBPNG;
}

void Bitmap::allocate_data(size_t size)
{
    auto* data = static_cast<uint8_t*>(std::malloc(std::max<size_t>(size, 1)));
    if (!data)
        throw std::bad_alloc();

    m_owned_data.reset(data);
    m_data = data;
}

void Bitmap::rebuild_pixel_struct(uint32_t channel_count, const std::vector<std::string>& channel_names)
{
    std::vector<std::string> channels;
    switch (m_pixel_format) {
    case PixelFormat::y:
        channels = {"Y"};
        break;
    case PixelFormat::ya:
        channels = {"Y", "A"};
        break;
    case PixelFormat::r:
        channels = {"R"};
        break;
    case PixelFormat::rg:
        channels = {"R", "G"};
        break;
    case PixelFormat::rgb:
        channels = {"R", "G", "B"};
        break;
    case PixelFormat::rgba:
        channels = {"R", "G", "B", "A"};
        break;
    case PixelFormat::multi_channel:
        SGL_ASSERT(channel_count > 0);
        channels = channel_names;
        if (channels.empty()) {
            for (uint32_t i = 0; i < channel_count; ++i)
                channels.push_back(fmt::format("channel{}", i));
        }
        if (channels.size() != channel_count)
            SGL_THROW("Channel names do not match the channel count!");
        std::vector<std::string> sorted_channels{channels};
        std::sort(sorted_channels.begin(), sorted_channels.end());
        if (std::unique(sorted_channels.begin(), sorted_channels.end()) != sorted_channels.end())
            SGL_THROW("Channel names must not contain duplicates!");
        break;
    }

    m_pixel_struct = make_ref<DataStruct>();
    for (const auto& channel : channels) {
        bool is_alpha = m_pixel_format != PixelFormat::multi_channel && channel == "A";
        DataStruct::Flags flags = DataStruct::Flags::none;
        if (DataStruct::is_integer(m_component_type) && DataStruct::type_size(m_component_type) <= 2)
            flags |= DataStruct::Flags::normalized;
        if (m_srgb_gamma && !is_alpha)
            flags |= DataStruct::Flags::srgb_gamma;
        m_pixel_struct->append(channel, m_component_type, flags);
    }
}

void Bitmap::read(Stream* stream, FileFormat format, const ReadOptions& options)
{
    if (format == FileFormat::auto_)
        format = detect_file_format(stream);

    switch (format) {
    case FileFormat::png:
        read_png(stream, options);
        break;
    case FileFormat::jpg:
        read_jpg(stream, options);
        break;
    case FileFormat::bmp:
        read_bmp(stream);
        break;
    case FileFormat::tga:
        read_tga(stream);
        break;
    case FileFormat::hdr:
        read_hdr(stream);
        break;
    case FileFormat::exr:
        read_exr(stream, options);
        break;
    case FileFormat::dds:
        read_dds(stream);
        break;
    default:
        SGL_THROW("Unknown file format!");
    }
}

void Bitmap::check_required_format(
    std::string_view file_format,
    std::vector<Bitmap::PixelFormat> allowed_pixel_formats,
    std::vector<Bitmap::ComponentType> allowed_component_types
) const
{
    if (std::find(allowed_pixel_formats.begin(), allowed_pixel_formats.end(), m_pixel_format)
        == allowed_pixel_formats.end())
        SGL_THROW(
            "Unsupported pixel format {} for writing {} image, expected one of: {}.",
            m_pixel_format,
            file_format,
            fmt::join(allowed_pixel_formats, ", ")
        );
    if (std::find(allowed_component_types.begin(), allowed_component_types.end(), m_component_type)
        == allowed_component_types.end())
        SGL_THROW(
            "Unsupported component type {} for writing {} image, expected one of: {}.",
            m_component_type,
            file_format,
            fmt::join(allowed_component_types, ", ")
        );
}

// ----------------------------------------------------------------------------
// STB I/O
// ----------------------------------------------------------------------------

static void stbi_write_func(void* context, void* data, int size)
{
    static_cast<Stream*>(context)->write(data, size);
}

struct StreamReader {
    Stream* stream;
    size_t initial_pos;
    bool is_eof{false};
    stbi_io_callbacks callbacks;

    StreamReader(Stream* stream)
        : stream(stream)
        , initial_pos(stream->tell())
        , callbacks({.read = &read, .skip = &skip, .eof = &eof})
    {
    }

    void reset()
    {
        stream->seek(initial_pos);
        is_eof = false;
    }

    static int read(void* user, char* data, int size)
    {
        StreamReader* reader = static_cast<StreamReader*>(user);
        try {
            reader->stream->read(data, size);
            return size;
        } catch (const EOFException& e) {
            reader->is_eof = true;
            return static_cast<int>(e.gcount());
        }
    }

    static void skip(void* user, int n)
    {
        StreamReader* reader = static_cast<StreamReader*>(user);
        reader->stream->seek(reader->stream->tell() + n);
    }

    static int eof(void* user)
    {
        StreamReader* reader = static_cast<StreamReader*>(user);
        return reader->is_eof;
    }
};

static Bitmap::Info read_stb_header(StreamReader& reader, const char* format, bool is_hdr)
{
    Bitmap::Info info;
    int w, h, c;
    if (!stbi_info_from_callbacks(&reader.callbacks, &reader, &w, &h, &c))
        SGL_THROW(fmt::format("Failed to read {} file!", format));
    reader.reset();

    bool is_16_bit = !is_hdr && stbi_is_16_bit_from_callbacks(&reader.callbacks, &reader);
    reader.reset();

    info.width = w;
    info.height = h;
    switch (c) {
    case 1:
        info.pixel_format = Bitmap::PixelFormat::y;
        break;
    case 2:
        info.pixel_format = Bitmap::PixelFormat::ya;
        break;
    case 3:
        info.pixel_format = Bitmap::PixelFormat::rgb;
        break;
    case 4:
        info.pixel_format = Bitmap::PixelFormat::rgba;
        break;
    default:
        SGL_THROW("Unsupported number of channels {}!", c);
    }
    info.component_type = is_hdr ? Bitmap::ComponentType::float32
                                 : (is_16_bit ? Bitmap::ComponentType::uint16 : Bitmap::ComponentType::uint8);
    info.channel_count = c;
    // 8-bit color images are assumed to be sRGB, matching libpng's untagged fallback; HDR and 16-bit data is linear.
    info.srgb_gamma = info.component_type == Bitmap::ComponentType::uint8 && (c == 3 || c == 4);
    return info;
}

static Bitmap::Info read_stb_info(Stream* stream, Bitmap::FileFormat format)
{
    StreamReader reader(stream);
    return read_stb_header(reader, enum_to_string(format).c_str(), format == Bitmap::FileFormat::hdr);
}

void Bitmap::read_stb(Stream* stream, const char* format, bool is_hdr)
{
    StreamReader reader(stream);

    const Info info = read_stb_header(reader, format, is_hdr);
    m_width = info.width;
    m_height = info.height;
    m_pixel_format = info.pixel_format;
    m_component_type = info.component_type;
    int w, h, c = int(info.channel_count);
    m_srgb_gamma = info.srgb_gamma;

    rebuild_pixel_struct();

    log_debug(
        "Reading {} file \"{}\" ({}x{}, {}, {}) ...",
        format,
        stream_name(stream),
        m_width,
        m_height,
        m_pixel_format,
        m_component_type
    );

    void* data = nullptr;
    switch (m_component_type) {
    case ComponentType::uint8:
        data = reinterpret_cast<void*>(stbi_load_from_callbacks(&reader.callbacks, &reader, &w, &h, &c, c));
        break;
    case ComponentType::uint16:
        data = reinterpret_cast<void*>(stbi_load_16_from_callbacks(&reader.callbacks, &reader, &w, &h, &c, c));
        break;
    case ComponentType::float32:
        data = reinterpret_cast<void*>(stbi_loadf_from_callbacks(&reader.callbacks, &reader, &w, &h, &c, c));
        break;
    default:
        SGL_THROW("Unsupported component type!", m_component_type);
    }
    if (!data)
        SGL_THROW(fmt::format("Failed to read {} file!", format));

    m_owned_data.reset(static_cast<uint8_t*>(data));
    m_data = m_owned_data.get();

    SGL_ASSERT_EQ(m_width, static_cast<uint32_t>(w));
    SGL_ASSERT_EQ(m_height, static_cast<uint32_t>(h));
}

// ----------------------------------------------------------------------------
// PNG I/O
// ----------------------------------------------------------------------------

#if SGL_HAS_LIBPNG

static void png_flush_data(png_structp png_ptr)
{
    static_cast<Stream*>(png_get_io_ptr(png_ptr))->flush();
}

static void png_read_data(png_structp png_ptr, png_bytep data, png_size_t length)
{
    static_cast<Stream*>(png_get_io_ptr(png_ptr))->read(data, length);
}

static void png_write_data(png_structp png_ptr, png_bytep data, png_size_t length)
{
    static_cast<Stream*>(png_get_io_ptr(png_ptr))->write(data, length);
}

static void png_error_func(png_structp, png_const_charp msg)
{
    SGL_THROW("libpng error: {}\n", msg);
}

static void png_warn_func(png_structp, png_const_charp msg)
{
    if (std::strstr(msg, "iCCP: known incorrect sRGB profile") != nullptr)
        return;
    log_warn("libpng warning: {}\n", msg);
}

static Bitmap::Info read_png_header(png_structp png_ptr, png_infop info_ptr, bool expand_to_rgba)
{
    Bitmap::Info info;
    int bit_depth, color_type, interlace_type, compression_type, filter_type;
    png_read_info(png_ptr, info_ptr);
    png_uint_32 width = 0, height = 0;
    png_get_IHDR(
        png_ptr,
        info_ptr,
        &width,
        &height,
        &bit_depth,
        &color_type,
        &interlace_type,
        &compression_type,
        &filter_type
    );

    // Luminance images stay linear by default, also when expanded to RGB below.
    const bool gray_source = color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA;

    // Expand 1-, 2- and 4-bit grayscale.
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8)
        png_set_expand_gray_1_2_4_to_8(png_ptr);

    // Always expand paletted files.
    if (color_type == PNG_COLOR_TYPE_PALETTE)
        png_set_palette_to_rgb(png_ptr);

    // Expand transparency to a proper alpha channel.
    if (png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS))
        png_set_tRNS_to_alpha(png_ptr);

    // Swap the byte order on little endian machines.
    if constexpr (stdx::endian::native == stdx::endian::little) {
        if (bit_depth == 16)
            png_set_swap(png_ptr);
    }

    // Replicate luminance to RGB and add an opaque alpha channel to images without one.
    if (expand_to_rgba) {
        if (gray_source)
            png_set_gray_to_rgb(png_ptr);
        png_set_add_alpha(png_ptr, bit_depth == 16 ? 0xffff : 0xff, PNG_FILLER_AFTER);
    }

    // Update the information based on the transformations.
    png_read_update_info(png_ptr, info_ptr);
    png_get_IHDR(
        png_ptr,
        info_ptr,
        &width,
        &height,
        &bit_depth,
        &color_type,
        &interlace_type,
        &compression_type,
        &filter_type
    );
    info.width = width;
    info.height = height;

    switch (color_type) {
    case PNG_COLOR_TYPE_GRAY:
        info.pixel_format = Bitmap::PixelFormat::y;
        break;
    case PNG_COLOR_TYPE_GRAY_ALPHA:
        info.pixel_format = Bitmap::PixelFormat::ya;
        break;
    case PNG_COLOR_TYPE_RGB:
        info.pixel_format = Bitmap::PixelFormat::rgb;
        break;
    case PNG_COLOR_TYPE_RGB_ALPHA:
        info.pixel_format = Bitmap::PixelFormat::rgba;
        break;
    default:
        SGL_THROW("Unknown color type {}!", color_type);
    }

    switch (bit_depth) {
    case 8:
        info.component_type = Bitmap::ComponentType::uint8;
        break;
    case 16:
        info.component_type = Bitmap::ComponentType::uint16;
        break;
    default:
        SGL_THROW("Unsupported bit depth {}!", bit_depth);
    }

    info.channel_count = png_get_channels(png_ptr, info_ptr);

    // Color metadata precedes the image data, so it is available from the header alone.
    // Metadata takes precedence over the 8-bit RGB/RGBA fallback for untagged PNGs.
    // libpng also reports known sRGB ICC profiles through PNG_INFO_sRGB.
    int srgb_intent = 0;
    png_fixed_point gamma = 0;
    if (png_get_sRGB(png_ptr, info_ptr, &srgb_intent))
        info.srgb_gamma = true;
    else if (png_get_valid(png_ptr, info_ptr, PNG_INFO_iCCP))
        info.srgb_gamma = false; // No conversion for profiles libpng cannot identify as sRGB.
    else if (png_get_gAMA_fixed(png_ptr, info_ptr, &gamma))
        // PNG records gamma * 100000; allow rounding of the sRGB 1/2.2 approximation.
        info.srgb_gamma = gamma >= 45454 && gamma <= 45455;
    else
        info.srgb_gamma = !gray_source && info.component_type == Bitmap::ComponentType::uint8
            && (info.pixel_format == Bitmap::PixelFormat::rgb || info.pixel_format == Bitmap::PixelFormat::rgba);
    return info;
}

static Bitmap::Info read_png_info(Stream* stream)
{
    png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, png_error_func, png_warn_func);
    SGL_CHECK(png_ptr, "Failed to create PNG reader");
    png_infop info_ptr = png_create_info_struct(png_ptr);
    try {
        SGL_CHECK(info_ptr, "Failed to create PNG information");
        png_set_read_fn(png_ptr, stream, png_read_data);
        const Bitmap::Info result = read_png_header(png_ptr, info_ptr, false);
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        return result;
    } catch (...) {
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        throw;
    }
}

void Bitmap::read_png(Stream* stream, const ReadOptions& options)
{
    // Create buffers.
    png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, &png_error_func, &png_warn_func);
    if (png_ptr == nullptr)
        SGL_THROW("Failed to create PNG data structure!");

    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (info_ptr == nullptr) {
        png_destroy_read_struct(&png_ptr, nullptr, nullptr);
        SGL_THROW("Failed to create PNG information structure!");
    }

    // Setup error handling.
    if (setjmp(png_jmpbuf(png_ptr))) {
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        SGL_THROW("Error reading the PNG file!");
    }

    // Setup read callback.
    png_set_read_fn(png_ptr, stream, (png_rw_ptr)png_read_data);

    const Info info = read_png_header(png_ptr, info_ptr, options.expand_to_rgba);
    m_width = info.width;
    m_height = info.height;
    m_pixel_format = info.pixel_format;
    m_component_type = info.component_type;
    m_srgb_gamma = info.srgb_gamma;

    rebuild_pixel_struct();

#if 0
    m_srgb_gamma = true;
    m_premultiplied_alpha = false;

    rebuild_struct();

    // Load any string-valued metadata
    int text_idx = 0;
    png_textp text_ptr;
    png_get_text(png_ptr, info_ptr, &text_ptr, &text_idx);

    for (int i = 0; i < text_idx; ++i, text_ptr++)
        m_metadata.set_string(text_ptr->key, text_ptr->text);
#endif

    log_debug(
        "Reading PNG file \"{}\" ({}x{}, {}, {}) ...",
        stream_name(stream),
        m_width,
        m_height,
        m_pixel_format,
        m_component_type
    );

    size_t size = buffer_size();
    allocate_data(size);

    size_t row_bytes = png_get_rowbytes(png_ptr, info_ptr);
    SGL_ASSERT(row_bytes == size / m_height);

    png_bytepp rows = static_cast<png_bytepp>(alloca(sizeof(png_bytep) * m_height));
    for (size_t i = 0; i < m_height; i++)
        rows[i] = uint8_data() + i * row_bytes;

    png_read_image(png_ptr, rows);
    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
}

void Bitmap::write_png(Stream* stream, int compression) const
{
    check_required_format(
        "PNG",
        {PixelFormat::y, PixelFormat::ya, PixelFormat::rgb, PixelFormat::rgba},
        {ComponentType::uint8, ComponentType::uint16}
    );

    int color_type;
    switch (m_pixel_format) {
    case PixelFormat::y:
        color_type = PNG_COLOR_TYPE_GRAY;
        break;
    case PixelFormat::ya:
        color_type = PNG_COLOR_TYPE_GRAY_ALPHA;
        break;
    case PixelFormat::rgb:
        color_type = PNG_COLOR_TYPE_RGB;
        break;
    case PixelFormat::rgba:
        color_type = PNG_COLOR_TYPE_RGBA;
        break;
    default:
        SGL_THROW("Unsupported pixel format!");
    }

    int bit_depth;
    switch (m_component_type) {
    case ComponentType::uint8:
        bit_depth = 8;
        break;
    case ComponentType::uint16:
        bit_depth = 16;
        break;
    default:
        SGL_THROW("Unsupported component type!");
    }

    png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, &png_error_func, &png_warn_func);
    if (png_ptr == nullptr)
        SGL_THROW("Error while creating PNG data structure");

    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (info_ptr == nullptr) {
        png_destroy_write_struct(&png_ptr, nullptr);
        SGL_THROW("Error while creating PNG information structure");
    }

    // Setup error handling.
    if (setjmp(png_jmpbuf(png_ptr))) {
        png_destroy_write_struct(&png_ptr, &info_ptr);
        SGL_THROW("Error writing the PNG file");
    }

    png_set_write_fn(png_ptr, stream, &png_write_data, &png_flush_data);
    png_set_compression_level(png_ptr, compression);

#if 0
    png_text* text = nullptr;

    Properties metadata(m_metadata);
    if (!metadata.has_property("generated_by"))
        metadata.set_string("generated_by", "Mitsuba version " MI_VERSION);

    std::vector<std::string> keys = metadata.property_names();
    std::vector<std::string> values(keys.size());

    text = new png_text[keys.size()];
    std::memset(text, 0, sizeof(png_text) * keys.size());

    for (size_t i = 0; i < keys.size(); ++i) {
        values[i] = metadata.as_string(keys[i]);
        text[i].key = const_cast<char*>(keys[i].c_str());
        text[i].text = const_cast<char*>(values[i].c_str());
        text[i].compression = PNG_TEXT_COMPRESSION_NONE;
    }

    png_set_text(png_ptr, info_ptr, text, (int)keys.size());
#endif

    if (m_srgb_gamma)
        png_set_sRGB_gAMA_and_cHRM(png_ptr, info_ptr, PNG_sRGB_INTENT_ABSOLUTE);
    else
        png_set_gAMA_fixed(png_ptr, info_ptr, PNG_FP_1);

    png_set_IHDR(
        png_ptr,
        info_ptr,
        m_width,
        m_height,
        bit_depth,
        color_type,
        PNG_INTERLACE_NONE,
        PNG_COMPRESSION_TYPE_BASE,
        PNG_FILTER_TYPE_BASE
    );

    png_write_info(png_ptr, info_ptr);

    // Swap the byte order on little endian machines.
    if constexpr (stdx::endian::native == stdx::endian::little) {
        if (bit_depth == 16)
            png_set_swap(png_ptr);
    }

    size_t row_bytes = png_get_rowbytes(png_ptr, info_ptr);
    SGL_ASSERT(row_bytes == buffer_size() / m_height);

    volatile png_bytepp rows = static_cast<png_bytepp>(alloca(sizeof(png_bytep) * m_height));
    for (size_t i = 0; i < m_height; i++)
        rows[i] = &m_data[row_bytes * i];

    png_write_image(png_ptr, rows);
    png_write_end(png_ptr, info_ptr);
    png_destroy_write_struct(&png_ptr, &info_ptr);

    // delete[] text;
}

#else // SGL_HAS_LIBPNG

static Bitmap::Info read_png_info(Stream* stream)
{
    return read_stb_info(stream, Bitmap::FileFormat::png);
}

void Bitmap::read_png(Stream* stream, const ReadOptions& options)
{
    SGL_UNUSED(options);
    read_stb(stream, "PNG", false);
}

void Bitmap::write_png(Stream* stream, int compression) const
{
    check_required_format(
        "PNG",
        {PixelFormat::y, PixelFormat::ya, PixelFormat::rgb, PixelFormat::rgba},
        {ComponentType::uint8}
    );

    // stb_image_write uses global stbi_write_png_compression_level variable,
    // so we need to protect it with a mutex.
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    stbi_write_png_compression_level = compression;
    if (!stbi_write_png_to_func(
            &stbi_write_func,
            stream,
            m_width,
            m_height,
            int(channel_count()),
            data(),
            int(m_width * channel_count())
        )) {
        SGL_THROW("Failed to write PNG file!");
    }
}

#endif // SGL_HAS_LIBPNG

// ----------------------------------------------------------------------------
// JPEG I/O
// ----------------------------------------------------------------------------

#if SGL_HAS_LIBJPEG

extern "C" {
static const size_t jpeg_buffer_size = 0x8000;

typedef struct {
    struct jpeg_source_mgr mgr;
    JOCTET* buffer;
    Stream* stream;
} jbuf_in_t;

typedef struct {
    struct jpeg_destination_mgr mgr;
    JOCTET* buffer;
    Stream* stream;
} jbuf_out_t;

static void jpeg_init_source(j_decompress_ptr cinfo)
{
    jbuf_in_t* p = (jbuf_in_t*)cinfo->src;
    p->buffer = new JOCTET[jpeg_buffer_size];
}

static boolean jpeg_fill_input_buffer(j_decompress_ptr cinfo)
{
    jbuf_in_t* p = (jbuf_in_t*)cinfo->src;
    size_t bytes_read = 0;

    try {
        p->stream->read(p->buffer, jpeg_buffer_size);
        bytes_read = jpeg_buffer_size;
    } catch (const EOFException& e) {
        bytes_read = e.gcount();
        if (bytes_read == 0) {
            // Insert a fake EOI marker
            p->buffer[0] = (JOCTET)0xFF;
            p->buffer[1] = (JOCTET)JPEG_EOI;
            bytes_read = 2;
        }
    }

    cinfo->src->bytes_in_buffer = bytes_read;
    cinfo->src->next_input_byte = p->buffer;
    return TRUE;
}

static void jpeg_skip_input_data(j_decompress_ptr cinfo, long num_bytes)
{
    if (num_bytes > 0) {
        while (num_bytes > (long)cinfo->src->bytes_in_buffer) {
            num_bytes -= (long)cinfo->src->bytes_in_buffer;
            jpeg_fill_input_buffer(cinfo);
        }
        cinfo->src->next_input_byte += (size_t)num_bytes;
        cinfo->src->bytes_in_buffer -= (size_t)num_bytes;
    }
}

static void jpeg_term_source(j_decompress_ptr cinfo)
{
    jbuf_in_t* p = (jbuf_in_t*)cinfo->src;
    delete[] p->buffer;
}

static void jpeg_init_destination(j_compress_ptr cinfo)
{
    jbuf_out_t* p = (jbuf_out_t*)cinfo->dest;

    p->buffer = new JOCTET[jpeg_buffer_size];
    p->mgr.next_output_byte = p->buffer;
    p->mgr.free_in_buffer = jpeg_buffer_size;
}

static boolean jpeg_empty_output_buffer(j_compress_ptr cinfo)
{
    jbuf_out_t* p = (jbuf_out_t*)cinfo->dest;
    p->stream->write(p->buffer, jpeg_buffer_size);
    p->mgr.next_output_byte = p->buffer;
    p->mgr.free_in_buffer = jpeg_buffer_size;
    return TRUE;
}

static void jpeg_term_destination(j_compress_ptr cinfo)
{
    jbuf_out_t* p = (jbuf_out_t*)cinfo->dest;
    p->stream->write(p->buffer, jpeg_buffer_size - p->mgr.free_in_buffer);
    delete[] p->buffer;
    p->mgr.free_in_buffer = 0;
}

static void jpeg_error_exit(j_common_ptr cinfo)
{
    char msg[JMSG_LENGTH_MAX];
    (*cinfo->err->format_message)(cinfo, msg);
    SGL_THROW("libjpeg error: {}", msg);
}

}; // extern "C"

static void initialize_jpeg_reader(jpeg_decompress_struct& cinfo, jpeg_error_mgr& jerr, jbuf_in_t& jbuf, Stream* stream)
{
    std::memset(&jbuf, 0, sizeof(jbuf_in_t));

    cinfo.err = jpeg_std_error(&jerr);
    jerr.error_exit = jpeg_error_exit;
    jpeg_create_decompress(&cinfo);
    cinfo.src = (struct jpeg_source_mgr*)&jbuf;
    jbuf.mgr.init_source = jpeg_init_source;
    jbuf.mgr.fill_input_buffer = jpeg_fill_input_buffer;
    jbuf.mgr.skip_input_data = jpeg_skip_input_data;
    jbuf.mgr.term_source = jpeg_term_source;
    jbuf.mgr.resync_to_restart = jpeg_resync_to_restart;
    jbuf.stream = stream;
}

static Bitmap::Info read_jpeg_header(jpeg_decompress_struct& cinfo)
{
    jpeg_read_header(&cinfo, TRUE);
    jpeg_calc_output_dimensions(&cinfo);

    Bitmap::Info info;
    info.width = cinfo.output_width;
    info.height = cinfo.output_height;
    info.component_type = Bitmap::ComponentType::uint8;
    info.channel_count = cinfo.out_color_components;

    switch (cinfo.out_color_components) {
    case 1:
        info.pixel_format = Bitmap::PixelFormat::y;
        break;
    case 3:
        info.pixel_format = Bitmap::PixelFormat::rgb;
        break;
    default:
        SGL_THROW("Unsupported number of components!");
    }
    info.srgb_gamma = info.channel_count == 3;

    return info;
}

static Bitmap::Info read_jpg_info(Stream* stream)
{
    struct jpeg_decompress_struct cinfo;
    struct jpeg_error_mgr jerr;
    jbuf_in_t jbuf;
    initialize_jpeg_reader(cinfo, jerr, jbuf, stream);
    try {
        const Bitmap::Info result = read_jpeg_header(cinfo);
        jpeg_destroy_decompress(&cinfo);
        delete[] jbuf.buffer;
        return result;
    } catch (...) {
        jpeg_destroy_decompress(&cinfo);
        delete[] jbuf.buffer;
        throw;
    }
}

void Bitmap::read_jpg(Stream* stream, const ReadOptions& options)
{
    struct jpeg_decompress_struct cinfo;
    struct jpeg_error_mgr jerr;
    jbuf_in_t jbuf;

    initialize_jpeg_reader(cinfo, jerr, jbuf, stream);
    Info info = read_jpeg_header(cinfo);
#ifdef JCS_ALPHA_EXTENSIONS
    // libjpeg-turbo converts luminance and color to RGBA with opaque alpha while decoding.
    if (options.expand_to_rgba) {
        cinfo.out_color_space = JCS_EXT_RGBA;
        info.pixel_format = PixelFormat::rgba;
    }
#else
    SGL_UNUSED(options);
#endif
    jpeg_start_decompress(&cinfo);

    m_width = cinfo.output_width;
    m_height = cinfo.output_height;
    m_component_type = ComponentType::uint8;
    m_srgb_gamma = info.srgb_gamma;
    m_pixel_format = info.pixel_format;

    rebuild_pixel_struct();

    log_debug(
        "Reading JPEG file \"{}\" ({}x{}, {}, {}) ...",
        stream_name(stream),
        m_width,
        m_height,
        m_pixel_format,
        m_component_type
    );

    size_t row_stride = static_cast<size_t>(cinfo.output_width) * static_cast<size_t>(cinfo.output_components);

    allocate_data(buffer_size());

    JSAMPARRAY scanlines = reinterpret_cast<JSAMPARRAY>(alloca(sizeof(JSAMPROW) * m_height));
    for (size_t i = 0; i < m_height; ++i)
        scanlines[i] = static_cast<JSAMPROW>(uint8_data() + row_stride * i);

    // Process scanline by scanline.
    int counter = 0;
    while (cinfo.output_scanline < cinfo.output_height)
        counter += jpeg_read_scanlines(
            &cinfo,
            &scanlines[counter],
            static_cast<JDIMENSION>(m_height - cinfo.output_scanline)
        );

    // Release the libjpeg data structures.
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
}

void Bitmap::write_jpg(Stream* stream, int quality) const
{
    check_required_format("JPEG", {PixelFormat::y, PixelFormat::rgb}, {ComponentType::uint8});

    struct jpeg_compress_struct cinfo;
    struct jpeg_error_mgr jerr;
    jbuf_out_t jbuf;

    int components = 0;
    switch (m_pixel_format) {
    case PixelFormat::y:
        components = 1;
        break;
    case PixelFormat::rgb:
        components = 3;
        break;
    default:
        SGL_THROW("Unsupported pixel format!");
    }

    if (m_component_type != ComponentType::uint8)
        SGL_THROW("Unsupported component format {}, expected {}.", m_component_type, ComponentType::uint8);

    std::memset(&jbuf, 0, sizeof(jbuf_out_t));
    cinfo.err = jpeg_std_error(&jerr);
    jerr.error_exit = jpeg_error_exit;
    jpeg_create_compress(&cinfo);

    cinfo.dest = reinterpret_cast<jpeg_destination_mgr*>(&jbuf);
    jbuf.mgr.init_destination = jpeg_init_destination;
    jbuf.mgr.empty_output_buffer = jpeg_empty_output_buffer;
    jbuf.mgr.term_destination = jpeg_term_destination;
    jbuf.stream = stream;

    cinfo.image_width = static_cast<JDIMENSION>(m_width);
    cinfo.image_height = static_cast<JDIMENSION>(m_height);
    cinfo.input_components = components;
    cinfo.in_color_space = components == 1 ? JCS_GRAYSCALE : JCS_RGB;

    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality, TRUE);

    if (quality == 100) {
        // Disable chroma subsampling.
        cinfo.comp_info[0].v_samp_factor = 1;
        cinfo.comp_info[0].h_samp_factor = 1;
    }

    jpeg_start_compress(&cinfo, TRUE);

    // Write scanline by scanline
    for (size_t i = 0; i < m_height; ++i) {
        const uint8_t* source = m_data + i * m_width * cinfo.input_components;
        jpeg_write_scanlines(&cinfo, const_cast<JSAMPARRAY>(&source), 1);
    }

    // Release the libjpeg data structures.
    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
}

#else // SGL_HAS_LIBJPEG

static Bitmap::Info read_jpg_info(Stream* stream)
{
    return read_stb_info(stream, Bitmap::FileFormat::jpg);
}

void Bitmap::read_jpg(Stream* stream, const ReadOptions& options)
{
    SGL_UNUSED(options);
    read_stb(stream, "JPEG", false);
}

void Bitmap::write_jpg(Stream* stream, int quality) const
{
    check_required_format("JPEG", {PixelFormat::y, PixelFormat::rgb}, {ComponentType::uint8});

    if (!stbi_write_jpg_to_func(&stbi_write_func, stream, m_width, m_height, int(channel_count()), data(), quality))
        SGL_THROW("Failed to write JPEG file!");
}

#endif // SGL_HAS_LIBJPEG

// ----------------------------------------------------------------------------
// BMP I/O
// ----------------------------------------------------------------------------

void Bitmap::read_bmp(Stream* stream)
{
    read_stb(stream, "BMP", false);
}

void Bitmap::write_bmp(Stream* stream) const
{
    check_required_format("BMP", {PixelFormat::y, PixelFormat::rgb, PixelFormat::rgba}, {ComponentType::uint8});

    if (!stbi_write_bmp_to_func(&stbi_write_func, stream, m_width, m_height, int(channel_count()), data()))
        SGL_THROW("Failed to write BMP file!");
}

// ----------------------------------------------------------------------------
// TGA I/O
// ----------------------------------------------------------------------------

void Bitmap::read_tga(Stream* stream)
{
    read_stb(stream, "TGA", false);
}

void Bitmap::write_tga(Stream* stream) const
{
    check_required_format("TGA", {PixelFormat::y, PixelFormat::rgb, PixelFormat::rgba}, {ComponentType::uint8});

    if (!stbi_write_tga_to_func(&stbi_write_func, stream, m_width, m_height, int(channel_count()), data()))
        SGL_THROW("Failed to write TGA file!");
}

// ----------------------------------------------------------------------------
// HDR I/O
// ----------------------------------------------------------------------------

void Bitmap::read_hdr(Stream* stream)
{
    read_stb(stream, "HDR", true);
}

void Bitmap::write_hdr(Stream* stream) const
{
    check_required_format("HDR", {PixelFormat::rgb}, {ComponentType::float32});

    if (!stbi_write_hdr_to_func(
            &stbi_write_func,
            stream,
            m_width,
            m_height,
            int(channel_count()),
            reinterpret_cast<const float*>(data())
        ))
        SGL_THROW("Failed to write HDR file!");
}

// ----------------------------------------------------------------------------
// OpenEXR I/O
// ----------------------------------------------------------------------------

namespace {
    namespace exr_channels {
        // Channels sort in this order. A follows RY and BY, so Y/RY/BY/A images sort as Y, RY, BY, A and convert to
        // R, G, B, A.
        enum { unknown, R, G, B, X, Y, Z, RY, BY, A, CLASS_COUNT };
    } // namespace exr_channels
} // namespace

// Classification scheme for color channels.
static uint8_t exr_channel_class(std::string name)
{
    auto it = name.rfind(".");
    if (it != std::string::npos)
        name = name.substr(it + 1);
    name = string::to_lower(name);
    if (name == "r")
        return exr_channels::R;
    if (name == "g")
        return exr_channels::G;
    if (name == "b")
        return exr_channels::B;
    if (name == "x")
        return exr_channels::X;
    if (name == "y")
        return exr_channels::Y;
    if (name == "z")
        return exr_channels::Z;
    if (name == "ry")
        return exr_channels::RY;
    if (name == "by")
        return exr_channels::BY;
    if (name == "a")
        return exr_channels::A;
    return exr_channels::unknown;
}

// Assign a sorting key to color channels.
static std::string exr_channel_key(std::string name)
{
    uint8_t class_ = exr_channel_class(name);
    if (class_ == exr_channels::unknown)
        return name;
    auto it = name.rfind(".");
    char suffix('0' + class_);
    if (it != std::string::npos)
        name = name.substr(0, it) + "." + suffix;
    else
        name = suffix;
    return name;
}

static std::pair<Bitmap::PixelFormat, bool> exr_pixel_format(std::span<const std::string> channels_sorted)
{
    bool found[exr_channels::CLASS_COUNT] = {false};
    for (const auto& name : channels_sorted)
        found[exr_channel_class(name)] = true;

    Bitmap::PixelFormat pixel_format = Bitmap::PixelFormat::multi_channel;
    bool luminance_chroma_format = false;
    if (channels_sorted.size() == 3 && found[exr_channels::R] && found[exr_channels::G] && found[exr_channels::B]) {
        pixel_format = Bitmap::PixelFormat::rgb;
    } else if (channels_sorted.size() == 4 && found[exr_channels::R] && found[exr_channels::G] && found[exr_channels::B]
               && found[exr_channels::A]) {
        pixel_format = Bitmap::PixelFormat::rgba;
    } else if (channels_sorted.size() == 3 && found[exr_channels::Y] && found[exr_channels::RY]
               && found[exr_channels::BY]) {
        pixel_format = Bitmap::PixelFormat::rgb;
        luminance_chroma_format = true;
    } else if (channels_sorted.size() == 4 && found[exr_channels::Y] && found[exr_channels::RY]
               && found[exr_channels::BY] && found[exr_channels::A]) {
        pixel_format = Bitmap::PixelFormat::rgba;
        luminance_chroma_format = true;
    } else if (channels_sorted.size() == 1 && found[exr_channels::Y]) {
        pixel_format = Bitmap::PixelFormat::y;
    } else if (channels_sorted.size() == 2 && found[exr_channels::Y] && found[exr_channels::A]) {
        pixel_format = Bitmap::PixelFormat::ya;
    }

    return {pixel_format, luminance_chroma_format};
}

#if SGL_HAS_OPENEXR

class EXROStream : public Imf::OStream {
public:
    EXROStream(Stream* stream)
        : OStream(stream->to_string().c_str())
        , m_stream(stream)
    {
    }

    void write(const char* c, int n) override { m_stream->write(c, n); }

    uint64_t tellp() override { return m_stream->tell(); }

    void seekp(uint64_t pos) override { m_stream->seek((size_t)pos); }

private:
    Stream* m_stream;
};

static Bitmap::ComponentType exr_component_type(Imf::PixelType pixel_type)
{
    switch (pixel_type) {
    case Imf::HALF:
        return Bitmap::ComponentType::float16;
    case Imf::FLOAT:
        return Bitmap::ComponentType::float32;
    case Imf::UINT:
        return Bitmap::ComponentType::uint32;
    default:
        SGL_THROW("EXR image contains invalid component type (must be float16, float32 or uint32)");
    }
}

static Bitmap::ComponentType exr_component_type(exr_pixel_type_t pixel_type)
{
    return exr_component_type(Imf::PixelType(pixel_type));
}

/// Input of an OpenEXRCore read context.
/// OpenEXRCore reads chunks from several threads at once with pread semantics. Files are read with OpenEXRCore's own
/// file implementation; other streams are read through the stateful sgl stream with serialized reads.
struct EXRCoreInput {
    Stream* stream;
    size_t offset;
    size_t size;
    std::mutex read_mutex;
    std::mutex error_mutex;
    exr_result_t error_code{EXR_ERR_SUCCESS};
    std::string error;

    static int64_t read(
        exr_const_context_t ctxt,
        void* user_data,
        void* buffer,
        uint64_t size,
        uint64_t offset,
        exr_stream_error_func_ptr_t error_cb
    )
    {
        auto input = static_cast<EXRCoreInput*>(user_data);
        if (offset >= input->size)
            return 0;
        const size_t count = size_t(std::min<uint64_t>(size, input->size - offset));
        try {
            std::lock_guard lock(input->read_mutex);
            input->stream->seek(input->offset + size_t(offset));
            input->stream->read(buffer, count);
        } catch (const std::exception& e) {
            error_cb(ctxt, EXR_ERR_READ_IO, "%s", e.what());
            return -1;
        }
        return int64_t(count);
    }

    static int64_t query_size(exr_const_context_t ctxt, void* user_data)
    {
        SGL_UNUSED(ctxt);
        return int64_t(static_cast<EXRCoreInput*>(user_data)->size);
    }

    static void handle_error(exr_const_context_t ctxt, exr_result_t code, const char* message)
    {
        void* user_data = nullptr;
        if (exr_get_user_data(ctxt, &user_data) != EXR_ERR_SUCCESS || !user_data)
            return;
        auto input = static_cast<EXRCoreInput*>(user_data);
        std::lock_guard lock(input->error_mutex);
        if (input->error.empty()) {
            input->error_code = code;
            input->error = fmt::format("{} ({})", message ? message : "", exr_get_error_code_as_string(code));
        }
    }

    void clear_error()
    {
        std::lock_guard lock(error_mutex);
        error_code = EXR_ERR_SUCCESS;
        error.clear();
    }

    void check(exr_result_t result, const char* what)
    {
        if (result == EXR_ERR_SUCCESS)
            return;
        std::lock_guard lock(error_mutex);
        // Only use the recorded message if it belongs to this failure; otherwise it may stem from another call or
        // from a concurrently decoded chunk.
        SGL_THROW(
            "Failed to read EXR image: {} failed: {}",
            what,
            error_code == result ? error : std::string(exr_get_default_error_message(result))
        );
    }
};

void Bitmap::read_exr(Stream* stream, const ReadOptions& options)
{
    auto fs = dynamic_cast<FileStream*>(stream);
    const std::string file_name = stream_name(stream);

    EXRCoreInput input{.stream = stream, .offset = stream->tell(), .size = stream->size() - stream->tell()};

    exr_context_initializer_t init = EXR_DEFAULT_CONTEXT_INITIALIZER;
    init.error_handler_fn = &EXRCoreInput::handle_error;
    init.user_data = &input;

    // Read files opened read-only that start at the beginning with OpenEXRCore's file implementation (pread /
    // ReadFile on its own handle, UTF-8 path). Chunk reads then run concurrently without a lock and avoid std::fstream,
    // which took about a third of the CPU time of reading PIZ images through the stream. Writable streams may hold
    // unflushed data, so they are always read through the stream. If the file at the path no longer has the size of
    // the open file (replaced since the stream was opened), the stream is read as well. A replacement of the same
    // size is not detected; std::fstream offers no handle to compare file identities.
    bool read_by_path = fs && fs->mode() == FileStream::Mode::read && input.offset == 0;
    if (read_by_path) {
        std::error_code ec;
        const auto file_size = std::filesystem::file_size(fs->path(), ec);
        read_by_path = !ec && file_size == input.size;
    }
    if (!read_by_path) {
        init.read_fn = &EXRCoreInput::read;
        init.size_fn = &EXRCoreInput::query_size;
    }

    struct ContextGuard {
        exr_context_t ctxt{nullptr};
        ~ContextGuard()
        {
            if (ctxt)
                exr_finish(&ctxt);
        }
    } context;
    exr_result_t start_result = exr_start_read(&context.ctxt, file_name.c_str(), &init);
    if (start_result != EXR_ERR_SUCCESS && read_by_path) {
        // The path may no longer refer to the open file (renamed or deleted), fall back to reading the stream.
        if (context.ctxt)
            exr_finish(&context.ctxt);
        context.ctxt = nullptr;
        input.clear_error();
        init.read_fn = &EXRCoreInput::read;
        init.size_fn = &EXRCoreInput::query_size;
        start_result = exr_start_read(&context.ctxt, file_name.c_str(), &init);
    }
    input.check(start_result, "exr_start_read");
    exr_context_t ctxt = context.ctxt;

    // Like Imf::InputFile, read the first part of multi-part files.
    const int part = 0;
    exr_storage_t storage;
    input.check(exr_get_storage(ctxt, part, &storage), "exr_get_storage");
    if (storage != EXR_STORAGE_SCANLINE && storage != EXR_STORAGE_TILED)
        SGL_THROW("Deep EXR images are not supported!");

    const exr_attr_chlist_t* channels = nullptr;
    input.check(exr_get_channels(ctxt, part, &channels), "exr_get_channels");
    if (!channels || channels->num_channels == 0)
        SGL_THROW("EXR image does not contain any channels!");

    // All channels are read with the type of the first channel, OpenEXRCore converts the others.
    const exr_pixel_type_t pixel_type = channels->entries[0].pixel_type;
    m_component_type = exr_component_type(pixel_type);

    // Order channels based on their name and suffix.
    std::vector<std::string> channels_sorted;
    for (int i = 0; i < channels->num_channels; ++i) {
        const exr_attr_chlist_entry_t& channel = channels->entries[i];
        if (channel.x_sampling != 1 || channel.y_sampling != 1)
            SGL_THROW("Sub-sampled channels are not supported!");
        channels_sorted.emplace_back(channel.name.str, size_t(channel.name.length));
    }
    std::sort(
        channels_sorted.begin(),
        channels_sorted.end(),
        [&](const auto& v0, const auto& v1)
        {
            return exr_channel_key(v0) < exr_channel_key(v1);
        }
    );

    // Create pixel struct.
    m_pixel_struct = ref(new DataStruct());
    for (const auto& name : channels_sorted) {
        m_pixel_struct->append(name, m_component_type);
    }

    // Try to detect common pixel formats.
    const auto [pixel_format, luminance_chroma_format] = exr_pixel_format(channels_sorted);
    m_pixel_format = pixel_format;

    // Add an alpha channel, since the file has no such channel. It is set to one while decoding.
    const bool add_alpha = options.expand_to_rgba && pixel_format == PixelFormat::rgb && !luminance_chroma_format
        && channels_sorted == std::vector<std::string>{"R", "G", "B"};
    if (add_alpha) {
        m_pixel_struct->append("A", m_component_type);
        m_pixel_format = PixelFormat::rgba;
    }

    m_srgb_gamma = false;

    // Check if there is a chromaticity header entry.
    Imf::Chromaticities file_chroma;
    exr_attr_chromaticities_t chroma;
    if (exr_attr_get_chromaticities(ctxt, part, "chromaticities", &chroma) == EXR_ERR_SUCCESS) {
        file_chroma = Imf::Chromaticities(
            Imath::V2f(chroma.red_x, chroma.red_y),
            Imath::V2f(chroma.green_x, chroma.green_y),
            Imath::V2f(chroma.blue_x, chroma.blue_y),
            Imath::V2f(chroma.white_x, chroma.white_y)
        );
    }

    auto set_suffix = [](std::string& name, const std::string& suffix)
    {
        auto it = name.rfind(".");
        if (it != std::string::npos)
            name = name.substr(0, it) + "." + suffix;
        else
            name = suffix;
    };

    exr_attr_box2i_t data_window;
    input.check(exr_get_data_window(ctxt, part, &data_window), "exr_get_data_window");
    m_width = uint32_t(int64_t(data_window.max.x) - data_window.min.x + 1);
    m_height = uint32_t(int64_t(data_window.max.y) - data_window.min.y + 1);

    size_t pixel_stride = this->bytes_per_pixel();
    size_t pixel_count = this->pixel_count();
    size_t row_stride = pixel_stride * m_width;

    allocate_data(row_stride * m_height);

    log_debug(
        "Reading OpenEXR file \"{}\" ({}x{}, {}, {}) ...",
        file_name,
        m_width,
        m_height,
        m_pixel_format,
        m_component_type
    );

    // Enumerate the chunks of the image. Tiled images are read at level 0.
    const bool tiled = storage == EXR_STORAGE_TILED;
    int32_t chunk_count = 0;
    int32_t chunk_width = 0;
    int32_t chunk_height = 0;
    int32_t tile_count_x = 0;
    if (tiled) {
        int32_t tile_count_y = 0;
        input.check(exr_get_tile_counts(ctxt, part, 0, 0, &tile_count_x, &tile_count_y), "exr_get_tile_counts");
        input.check(exr_get_tile_sizes(ctxt, part, 0, 0, &chunk_width, &chunk_height), "exr_get_tile_sizes");
        chunk_count = tile_count_x * tile_count_y;
    } else {
        input.check(exr_get_scanlines_per_chunk(ctxt, part, &chunk_height), "exr_get_scanlines_per_chunk");
        chunk_width = int32_t(m_width);
        chunk_count = int32_t((int64_t(m_height) + chunk_height - 1) / chunk_height);
    }

    // Decode chunks in parallel on sgl's task pool. Imf::InputFile waits for its own thread pool on a semaphore,
    // which would deadlock if its tasks ran on sgl's pool while every worker reads an EXR. Waiting on sgl's pool
    // instead lets the waiting thread run other tasks, so EXR reads on pool workers can nest.
    // Each task decodes about 1M pixels. Every task sets up its own decoder, and smaller tasks made batches of images
    // read on all pool workers slower (256K pixels: 25% slower for 48 2K PIZ images on 64 threads), while a single 4K
    // image still splits into 16 tasks.
    const int32_t chunks_per_task = int32_t(
        std::max(int64_t(1), int64_t(1024 * 1024) / std::max(int64_t(1), int64_t(chunk_width) * chunk_height))
    );
    uint8_t* data = m_data;
    const DataStruct* pixel_struct = m_pixel_struct.get();
    const int16_t bytes_per_element = pixel_type == EXR_PIXEL_HALF ? 2 : 4;

    // Value of the added alpha channel: one, or the maximum value for uint32, like Imf::Slice fill values.
    uint8_t alpha_one[4] = {};
    if (pixel_type == EXR_PIXEL_HALF) {
        const uint16_t value = 0x3c00;
        std::memcpy(alpha_one, &value, sizeof(value));
    } else if (pixel_type == EXR_PIXEL_FLOAT) {
        const float value = 1.f;
        std::memcpy(alpha_one, &value, sizeof(value));
    } else {
        const uint32_t value = std::numeric_limits<uint32_t>::max();
        std::memcpy(alpha_one, &value, sizeof(value));
    }
    const size_t alpha_offset = add_alpha ? pixel_struct->field("A").offset : 0;

    // End of the decoded chunk data, relative to input.offset.
    std::atomic<uint64_t> data_end{0};

    auto decode_chunks = [&](thread::blocked_range<int32_t> range)
    {
        struct DecoderGuard {
            exr_context_t ctxt;
            exr_decode_pipeline_t decoder = EXR_DECODE_PIPELINE_INITIALIZER;
            bool initialized{false};
            ~DecoderGuard()
            {
                if (initialized)
                    exr_decoding_destroy(ctxt, &decoder);
            }
        } guard{ctxt};
        exr_decode_pipeline_t& decoder = guard.decoder;

        for (int32_t chunk = *range.begin(); chunk != *range.end(); ++chunk) {
            exr_chunk_info_t cinfo;
            int64_t x, y;
            if (tiled) {
                input.check(
                    exr_read_tile_chunk_info(ctxt, part, chunk % tile_count_x, chunk / tile_count_x, 0, 0, &cinfo),
                    "exr_read_tile_chunk_info"
                );
                // Tile chunks store the tile index.
                x = int64_t(cinfo.start_x) * chunk_width;
                y = int64_t(cinfo.start_y) * chunk_height;
            } else {
                input.check(
                    exr_read_scanline_chunk_info(ctxt, part, data_window.min.y + chunk * chunk_height, &cinfo),
                    "exr_read_scanline_chunk_info"
                );
                x = int64_t(cinfo.start_x) - data_window.min.x;
                y = int64_t(cinfo.start_y) - data_window.min.y;
            }

            const uint64_t chunk_end = cinfo.data_offset + cinfo.packed_size;
            uint64_t end = data_end.load(std::memory_order_relaxed);
            while (end < chunk_end && !data_end.compare_exchange_weak(end, chunk_end, std::memory_order_relaxed)) { }

            if (!guard.initialized) {
                input.check(exr_decoding_initialize(ctxt, part, &cinfo, &decoder), "exr_decoding_initialize");
                guard.initialized = true;
            } else {
                input.check(exr_decoding_update(ctxt, part, &cinfo, &decoder), "exr_decoding_update");
            }

            uint8_t* chunk_data = data + size_t(y) * row_stride + size_t(x) * pixel_stride;
            for (int16_t c = 0; c < decoder.channel_count; ++c) {
                exr_coding_channel_info_t& channel = decoder.channels[c];
                const DataStruct::Field& field = pixel_struct->field(channel.channel_name);
                channel.decode_to_ptr = chunk_data + field.offset;
                channel.user_pixel_stride = int32_t(pixel_stride);
                channel.user_line_stride = int32_t(row_stride);
                channel.user_bytes_per_element = bytes_per_element;
                channel.user_data_type = uint16_t(pixel_type);
            }

            input.check(
                exr_decoding_choose_default_routines(ctxt, part, &decoder),
                "exr_decoding_choose_default_routines"
            );
            input.check(exr_decoding_run(ctxt, part, &decoder), "exr_decoding_run");

            if (add_alpha) {
                for (int32_t row = 0; row < cinfo.height; ++row) {
                    uint8_t* alpha = chunk_data + size_t(row) * row_stride + alpha_offset;
                    for (int32_t col = 0; col < cinfo.width; ++col, alpha += pixel_stride)
                        std::memcpy(alpha, alpha_one, size_t(bytes_per_element));
                }
            }
        }
    };
    thread::parallel_for(thread::blocked_range<int32_t>(0, chunk_count, chunks_per_task), std::move(decode_chunks));

    // Leave the stream at the end of the image data, independent of the order in which chunks were read, so data
    // following the image can be read. If chunks were not decoded (other mip levels or parts), the end of the image is
    // not known and the stream is left at its end.
    int part_count = 0;
    int32_t part_chunk_count = 0;
    input.check(exr_get_count(ctxt, &part_count), "exr_get_count");
    input.check(exr_get_chunk_count(ctxt, part, &part_chunk_count), "exr_get_chunk_count");
    const uint64_t end = data_end.load();
    if (part_count == 1 && part_chunk_count == chunk_count && end > 0 && end <= input.size)
        stream->seek(input.offset + size_t(end));
    else
        stream->seek(input.offset + input.size);

#if 0
    for (auto& buf : resample_buffers) {
        Log(Debug,
            "Upsampling layer \"%s\" from %ix%i to %ix%i pixels",
            buf.first,
            buf.second->width(),
            buf.second->height(),
            m_size.x(),
            m_size.y());

        buf.second = buf.second->resample(m_size);
        const DataStruct::Field& field = m_struct->field(buf.first);

        size_t comp_size = field.size;
        uint8_t* dst = uint8_data() + field.offset;
        uint8_t* src = buf.second->uint8_data();

        for (size_t j = 0; j < pixel_count; ++j) {
            std::memcpy(dst, src, comp_size);
            src += comp_size;
            dst += pixel_stride;
        }

        buf.second = nullptr;
    }
#endif

    if (luminance_chroma_format) {
        log_debug("Converting from Luminance-Chroma to RGB format ...");
        Imath::V3f yw = Imf::RgbaYca::computeYw(file_chroma);

        auto convert = [&](auto* data)
        {
            using T = std::decay_t<decltype(*data)>;

            for (size_t j = 0; j < pixel_count; ++j) {
                double y = double(data[0]);
                double ry = double(data[1]);
                double by = double(data[2]);

                if constexpr (!math::floating_point<T>) {
                    double scale = 1.0 / double(std::numeric_limits<T>::max());
                    y *= scale;
                    ry *= scale;
                    by *= scale;
                }

                double r = (ry + 1.0) * y;
                double b = (by + 1.0) * y;
                double g = ((y - r * yw.x - b * yw.z) / yw.y);

                if constexpr (!math::floating_point<T>) {
                    double scale = double(std::numeric_limits<T>::max());
                    r = r * scale + .5f;
                    g = g * scale + .5f;
                    b = b * scale + .5f;
                }

                data[0] = T(r);
                data[1] = T(g);
                data[2] = T(b);
                data += channel_count();
            }
        };

        switch (m_component_type) {
        case ComponentType::float16:
            convert(reinterpret_cast<math::float16_t*>(m_data));
            break;
        case ComponentType::float32:
            convert(reinterpret_cast<float*>(m_data));
            break;
        case ComponentType::uint32:
            convert(reinterpret_cast<uint32_t*>(m_data));
            break;
        default:
            SGL_THROW("Internal error!");
        }

        set_suffix(m_pixel_struct->operator[](0).name, "R");
        set_suffix(m_pixel_struct->operator[](1).name, "G");
        set_suffix(m_pixel_struct->operator[](2).name, "B");
    }

#if 0
    if (Imf::hasChromaticities(file.header())
        && (m_pixel_format == PixelFormat::RGB || m_pixel_format == PixelFormat::RGBA)) {

        Imf::Chromaticities itu_rec_b_709;
        Imf::Chromaticities
            xyz(Imath::V2f(1.f, 0.f), Imath::V2f(0.f, 1.f), Imath::V2f(0.f, 0.f), Imath::V2f(1.f / 3.f, 1.f / 3.f));

        if (chroma_eq(file_chroma, itu_rec_b_709)) {
            // Already in the right space -- do nothing.
        } else if (chroma_eq(file_chroma, xyz)) {
            // This is an XYZ image
            m_pixel_format = m_pixel_format == PixelFormat::RGB ? PixelFormat::XYZ : PixelFormat::XYZA;
            for (int i = 0; i < 3; ++i) {
                std::string& name = m_struct->operator[](i).name;
                name = set_suffix(name, std::string(1, "XYZ"[i]));
            }
        } else {
            // Non-standard chromaticities. Special processing is required..
            process_colors = true;
        }
    }

    if (process_colors) {
        // Convert ITU-R Rec. BT.709 linear RGB
        Imath::M44f M = Imf::RGBtoXYZ(file_chroma, 1) * Imf::XYZtoRGB(Imf::Chromaticities(), 1);

        Log(Debug, "Converting to sRGB color space ..");

        auto convert = [&](auto* data)
        {
            using T = std::decay_t<decltype(*data)>;

            for (size_t j = 0; j < pixel_count; ++j) {
                Float R = (Float)data[0], G = (Float)data[1], B = (Float)data[2];

                if (std::is_integral<T>::value) {
                    Float scale = Float(1) / Float(std::numeric_limits<T>::max());
                    R *= scale;
                    G *= scale;
                    B *= scale;
                }

                Imath::V3f rgb = Imath::V3f(float(R), float(G), float(B)) * M;
                R = Float(rgb[0]);
                G = Float(rgb[1]);
                B = Float(rgb[2]);

                if (std::is_integral<T>::value) {
                    Float scale = Float(std::numeric_limits<T>::max());
                    R *= R * scale + 0.5f;
                    G *= G * scale + 0.5f;
                    B *= B * scale + 0.5f;
                }

                data[0] = T(R);
                data[1] = T(G);
                data[2] = T(B);
                data += channel_count();
            }
        };

        switch (m_component_format) {
        case DataStruct::Type::Float16:
            convert((dr::half*)m_data);
            break;
        case DataStruct::Type::Float32:
            convert((float*)m_data);
            break;
        case DataStruct::Type::UInt32:
            convert((uint32_t*)m_data);
            break;
        default:
            Throw("Internal error!");
        }
    }
#endif
}

void Bitmap::write_exr(Stream* stream, int quality) const
{
    check_required_format(
        "EXR",
        {PixelFormat::y, PixelFormat::ya, PixelFormat::rgb, PixelFormat::rgba, PixelFormat::multi_channel},
        {ComponentType::uint32, ComponentType::float16, ComponentType::float32}
    );

    Imf::Header header(
        static_cast<int>(m_width),                                  // width
        static_cast<int>(m_height),                                 // height,
        1.f,                                                        // pixelAspectRatio
        Imath::V2f(0, 0),                                           // screenWindowCenter,
        1.f,                                                        // screenWindowWidth
        Imf::INCREASING_Y,                                          // lineOrder
        quality <= 0 ? Imf::PIZ_COMPRESSION : Imf::DWAB_COMPRESSION // compression
    );

    if (quality > 0)
        header.dwaCompressionLevel() = static_cast<float>(quality);

#if 0
    Properties metadata(m_metadata);
    if (!metadata.has_property("generatedBy"))
        metadata.set_string("generatedBy", "Mitsuba version " MI_VERSION);

    std::vector<std::string> keys = metadata.property_names();
#endif

#if 0
    for (auto it = keys.begin(); it != keys.end(); ++it) {
        using Type = Properties::Type;

        Type type = metadata.type(*it);
        if (*it == "pixelAspectRatio" || *it == "screenWindowWidth" || *it == "screenWindowCenter")
            continue;

        switch (type) {
        case Type::String:
            header.insert(it->c_str(), Imf::StringAttribute(metadata.string(*it)));
            break;
        case Type::Long:
            header.insert(it->c_str(), Imf::IntAttribute(metadata.get<int>(*it)));
            break;
        case Type::Float:
            header.insert(it->c_str(), Imf::DoubleAttribute(metadata.get<double>(*it)));
            break;
        case Type::Array3f: {
            Vector3f val = metadata.get<Vector3f>(*it);
            header.insert(it->c_str(), Imf::V3fAttribute(Imath::V3f((float)val.x(), (float)val.y(), (float)val.z())));
        } break;
        case Type::Transform3f: {
            Matrix3f val = metadata.get<ScalarTransform3f>(*it).matrix;
            header.insert(
                it->c_str(),
                Imf::M33fAttribute(Imath::M33f(
                    (float)val(0, 0),
                    (float)val(0, 1),
                    (float)val(0, 2),
                    (float)val(1, 0),
                    (float)val(1, 1),
                    (float)val(1, 2),
                    (float)val(2, 0),
                    (float)val(2, 1),
                    (float)val(2, 2)
                ))
            );
        } break;
        case Type::Transform4f: {
            Matrix4f val = metadata.get<ScalarTransform4f>(*it).matrix;
            header.insert(
                it->c_str(),
                Imf::M44fAttribute(Imath::M44f(
                    (float)val(0, 0),
                    (float)val(0, 1),
                    (float)val(0, 2),
                    (float)val(0, 3),
                    (float)val(1, 0),
                    (float)val(1, 1),
                    (float)val(1, 2),
                    (float)val(1, 3),
                    (float)val(2, 0),
                    (float)val(2, 1),
                    (float)val(2, 2),
                    (float)val(2, 3),
                    (float)val(3, 0),
                    (float)val(3, 1),
                    (float)val(3, 2),
                    (float)val(3, 3)
                ))
            );
        } break;
        default:
            header.insert(it->c_str(), Imf::StringAttribute(metadata.as_string(*it)));
            break;
        }
    }
#endif

#if 0
    if (m_pixel_format == PixelFormat::XYZ || m_pixel_format == PixelFormat::XYZA) {
        Imf::addChromaticities(
            header,
            Imf::Chromaticities(
                Imath::V2f(1.f, 0.f),
                Imath::V2f(0.f, 1.f),
                Imath::V2f(0.f, 0.f),
                Imath::V2f(1.f / 3.f, 1.f / 3.f)
            )
        );
    }
#endif

    Imf::PixelType pixel_type;
    switch (m_component_type) {
    case ComponentType::uint32:
        pixel_type = Imf::UINT;
        break;
    case ComponentType::float16:
        pixel_type = Imf::HALF;
        break;
    case ComponentType::float32:
        pixel_type = Imf::FLOAT;
        break;
    default:
        SGL_THROW("Unsupported component type!");
    }

    size_t component_size = DataStruct::type_size(m_component_type);
    size_t pixel_stride = m_pixel_struct->size();
    size_t row_stride = pixel_stride * m_width;

    Imf::ChannelList& channels = header.channels();
    Imf::FrameBuffer framebuffer;
    const uint8_t* ptr = uint8_data();
    for (size_t i = 0; i < m_pixel_struct->field_count(); ++i) {
        const std::string& channel_name = m_pixel_struct->operator[](i).name;
        Imf::Slice slice(pixel_type, (char*)(ptr + i * component_size), pixel_stride, row_stride);
        channels.insert(channel_name, Imf::Channel(pixel_type));
        framebuffer.insert(channel_name, slice);
    }

    EXROStream os(stream);
    Imf::OutputFile file(os, header);
    file.setFrameBuffer(framebuffer);
    file.writePixels(static_cast<int>(m_height));
}

#else // SGL_HAS_OPENEXR

static Bitmap::ComponentType exr_component_type(int pixel_type)
{
    switch (pixel_type) {
    case TINYEXR_PIXELTYPE_UINT:
        return Bitmap::ComponentType::uint32;
    case TINYEXR_PIXELTYPE_HALF:
        return Bitmap::ComponentType::float16;
    case TINYEXR_PIXELTYPE_FLOAT:
        return Bitmap::ComponentType::float32;
    default:
        SGL_THROW("EXR image contains invalid component type (must be float16, float32 or uint32)");
    }
}

void Bitmap::read_exr(Stream* stream, const ReadOptions& options)
{
    SGL_UNUSED(options);
    // Read from the current position, the image may not start at the beginning of the stream.
    size_t size = stream->size() - stream->tell();
    std::unique_ptr<uint8_t[]> memory(new uint8_t[size]);
    stream->read(memory.get(), size);

    EXRVersion version;
    if (ParseEXRVersionFromMemory(&version, memory.get(), size) != TINYEXR_SUCCESS)
        SGL_THROW("Failed to parse EXR version!");
    if (version.multipart)
        SGL_THROW("EXR multipart files are not supported yet!");

    EXRHeader header;
    InitEXRHeader(&header);
    const char* err = nullptr;
    if (ParseEXRHeaderFromMemory(&header, &version, memory.get(), size, &err) != TINYEXR_SUCCESS) {
        const std::string message = err ? err : "";
        FreeEXRErrorMessage(err);
        SGL_THROW("Failed to parse EXR header!\n{}", message);
    }
    if (header.tiled) {
        FreeEXRHeader(&header);
        SGL_THROW("Tiled EXR images are not supported (requires OpenEXR)!");
    }

    // Like OpenEXR, all channels are read with the type of the first channel.
    m_component_type = exr_component_type(header.pixel_types[0]);

    // Order channels based on their name and suffix.
    std::vector<std::string> channels_sorted;
    for (int i = 0; i < header.num_channels; ++i) {
        std::string name(header.channels[i].name);
        channels_sorted.push_back(name);
    }
    std::sort(
        channels_sorted.begin(),
        channels_sorted.end(),
        [&](const auto& v0, const auto& v1)
        {
            return exr_channel_key(v0) < exr_channel_key(v1);
        }
    );

    // Create pixel struct.
    m_pixel_struct = ref(new DataStruct());
    for (const auto& name : channels_sorted) {
        m_pixel_struct->append(name, m_component_type);
    }

    // Try to detect common pixel formats.
    m_pixel_format = exr_pixel_format(channels_sorted).first;

    m_srgb_gamma = false;

    log_debug(
        "Reading OpenEXR file \"{}\" ({}x{}, {}, {}) ...",
        stream_name(stream),
        m_width,
        m_height,
        m_pixel_format,
        m_component_type
    );

    EXRImage image;
    InitEXRImage(&image);

    if (LoadEXRImageFromMemory(&image, &header, memory.get(), size, &err) != TINYEXR_SUCCESS) {
        const std::string message = err ? err : "";
        FreeEXRErrorMessage(err);
        FreeEXRHeader(&header);
        SGL_THROW("Failed to load EXR image!\n{}", message);
    }

    auto find_channel_index = [&](const std::string& name) -> int
    {
        for (int i = 0; i < header.num_channels; ++i)
            if (header.channels[i].name == name)
                return i;
        SGL_THROW(fmt::format("EXR image does not contain channel \"{}\"", name));
    };

    m_width = header.data_window.max_x - header.data_window.min_x + 1;
    m_height = header.data_window.max_y - header.data_window.min_y + 1;

    size_t component_size = DataStruct::type_size(m_component_type);
    size_t pixel_stride = this->bytes_per_pixel();
    size_t pixel_count = this->pixel_count();
    size_t row_stride = pixel_stride * m_width;

    allocate_data(row_stride * m_height);

    for (const auto& field : *m_pixel_struct) {
        int channel_index = find_channel_index(field.name);
        const uint8_t* src = image.images[channel_index];
        uint8_t* dst = uint8_data() + field.offset;
        const ComponentType src_type = exr_component_type(header.pixel_types[channel_index]);
        if (src_type == m_component_type) {
            for (size_t j = 0; j < pixel_count; ++j) {
                std::memcpy(dst, src, component_size);
                src += component_size;
                dst += pixel_stride;
            }
        } else {
            // Convert channels stored with another type, with the conversions of OpenEXR.
            const size_t src_size = DataStruct::type_size(src_type);
            for (size_t j = 0; j < pixel_count; ++j) {
                float value;
                if (src_type == ComponentType::float16) {
                    uint16_t bits;
                    std::memcpy(&bits, src, 2);
                    value = math::float16_to_float32(bits);
                } else if (src_type == ComponentType::float32) {
                    std::memcpy(&value, src, 4);
                } else {
                    uint32_t v;
                    std::memcpy(&v, src, 4);
                    value = float(v);
                }
                if (m_component_type == ComponentType::float16) {
                    const uint16_t bits = math::float32_to_float16(value);
                    std::memcpy(dst, &bits, 2);
                } else if (m_component_type == ComponentType::float32) {
                    std::memcpy(dst, &value, 4);
                } else {
                    uint32_t v;
                    if (src_type == ComponentType::uint32) {
                        std::memcpy(&v, src, 4);
                    } else {
                        // Negative values and NaN become 0, values out of range become UINT_MAX.
                        v = !(value > 0.f)          ? 0u
                            : value >= 4294967296.f ? std::numeric_limits<uint32_t>::max()
                                                    : uint32_t(value);
                    }
                    std::memcpy(dst, &v, 4);
                }
                src += src_size;
                dst += pixel_stride;
            }
        }
    }

    FreeEXRImage(&image);
    FreeEXRHeader(&header);
}

void Bitmap::write_exr(Stream* stream, int quality) const
{
    SGL_UNUSED(quality);

    check_required_format(
        "EXR",
        {PixelFormat::y, PixelFormat::ya, PixelFormat::rgb, PixelFormat::rgba, PixelFormat::multi_channel},
        {ComponentType::uint32, ComponentType::float16, ComponentType::float32}
    );

    EXRHeader header;
    InitEXRHeader(&header);

    EXRImage image;
    InitEXRImage(&image);

    int pixel_type = 0;
    switch (m_component_type) {
    case ComponentType::uint32:
        pixel_type = TINYEXR_PIXELTYPE_UINT;
        break;
    case ComponentType::float16:
        pixel_type = TINYEXR_PIXELTYPE_HALF;
        break;
    case ComponentType::float32:
        pixel_type = TINYEXR_PIXELTYPE_FLOAT;
        break;
    default:
        SGL_THROW("Unsupported component type!");
    }

    std::vector<EXRChannelInfo> channels(channel_count());
    for (size_t i = 0; i < channel_count(); ++i) {
        EXRChannelInfo& channel = channels[i];
        channel.pixel_type = pixel_type;
        string::copy_to_cstr(channel.name, sizeof(EXRChannelInfo::name), m_pixel_struct->operator[](i).name);
    }

    // For maximum compatibility, sort the channels into ABGR (alphabetical) order.
    // ord[i] is the source index of the ith output channel
    std::vector<size_t> ord(channel_count());
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(
        ord.begin(),
        ord.end(),
        [&](size_t a, size_t b)
        {
            return std::string(channels[a].name) < std::string(channels[b].name);
        }
    );

    std::vector<EXRChannelInfo> channels_sorted(channel_count());
    for (size_t i = 0; i < channel_count(); ++i) {
        channels_sorted[i] = channels[ord[i]];
    }

    std::vector<int> pixel_types(channel_count(), pixel_type);

    header.num_channels = channel_count();
    header.channels = channels_sorted.data();
    header.pixel_types = pixel_types.data();
    header.requested_pixel_types = pixel_types.data();

    // Convert interleaved data to planar format.
    size_t component_size = DataStruct::type_size(m_component_type);
    size_t pixel_stride = m_pixel_struct->size();
    size_t row_stride = pixel_stride * m_width;
    size_t plane_size = row_stride * m_height;

    std::vector<std::unique_ptr<uint8_t[]>> images(channel_count());
    std::vector<uint8_t*> image_ptrs(channel_count());

    for (size_t i = 0; i < channel_count(); ++i) {
        images[i] = std::unique_ptr<uint8_t[]>(new uint8_t[plane_size]);
        image_ptrs[i] = images[i].get();
        const uint8_t* src = uint8_data() + ord[i] * component_size;
        uint8_t* dst = images[i].get();
        if (component_size == 2) {
            for (size_t j = 0; j < m_width * m_height; ++j) {
                std::memcpy(dst, src, 2);
                src += pixel_stride;
                dst += 2;
            }
        } else if (component_size == 4) {
            for (size_t j = 0; j < m_width * m_height; ++j) {
                std::memcpy(dst, src, 4);
                src += pixel_stride;
                dst += 4;
            }
        } else {
            SGL_THROW("Unsupported component size!");
        }
    }

    image.width = m_width;
    image.height = m_height;
    image.num_channels = channel_count();
    image.images = image_ptrs.data();

    const char* err = nullptr;
    uint8_t* memory = nullptr;
    size_t size = SaveEXRImageToMemory(&image, &header, &memory, &err);
    if (size == 0) {
        FreeEXRErrorMessage(err);
        SGL_THROW(fmt::format("Failed to save EXR image!\n{}", err));
    }
    stream->write(memory, size);
}

#endif // SGL_HAS_OPENEXR

static Bitmap::Info read_exr_info(Stream* stream)
{
    std::vector<std::string> channels;
    Bitmap::Info result{};
#if SGL_HAS_OPENEXR
    // Parse only the header of the first part with OpenEXRCore, reading through the stream. Unlike Imf::InputFile,
    // this does not read the chunk offset table.
    EXRCoreInput input{.stream = stream, .offset = stream->tell(), .size = stream->size() - stream->tell()};
    exr_context_initializer_t init = EXR_DEFAULT_CONTEXT_INITIALIZER;
    init.error_handler_fn = &EXRCoreInput::handle_error;
    init.read_fn = &EXRCoreInput::read;
    init.size_fn = &EXRCoreInput::query_size;
    init.user_data = &input;

    struct ContextGuard {
        exr_context_t ctxt{nullptr};
        ~ContextGuard()
        {
            if (ctxt)
                exr_finish(&ctxt);
        }
    } context;
    const std::string file_name = stream_name(stream);
    input.check(exr_start_read(&context.ctxt, file_name.c_str(), &init), "exr_start_read");
    exr_context_t ctxt = context.ctxt;

    const int part = 0;
    const exr_attr_chlist_t* exr_channels = nullptr;
    input.check(exr_get_channels(ctxt, part, &exr_channels), "exr_get_channels");
    SGL_CHECK(exr_channels && exr_channels->num_channels > 0, "EXR image has no channels");
    for (int i = 0; i < exr_channels->num_channels; ++i) {
        const exr_attr_chlist_entry_t& channel = exr_channels->entries[i];
        channels.emplace_back(channel.name.str, size_t(channel.name.length));
    }
    result.component_type = exr_component_type(exr_channels->entries[0].pixel_type);
    exr_attr_box2i_t data_window;
    input.check(exr_get_data_window(ctxt, part, &data_window), "exr_get_data_window");
    result.width = uint32_t(int64_t(data_window.max.x) - data_window.min.x + 1);
    result.height = uint32_t(int64_t(data_window.max.y) - data_window.min.y + 1);
#else
    // TinyEXR accepts a header prefix; do not copy the encoded pixel payload.
    std::vector<uint8_t> prefix(8);
    stream->read(prefix.data(), prefix.size());
    EXRVersion version{};
    SGL_CHECK(
        ParseEXRVersionFromMemory(&version, prefix.data(), prefix.size()) == TINYEXR_SUCCESS,
        "Invalid EXR version"
    );
    SGL_CHECK(!version.multipart, "EXR multipart files are not supported yet!");
    auto read_string = [&]()
    {
        const size_t start = prefix.size();
        uint8_t byte;
        do {
            stream->read(&byte, 1);
            prefix.push_back(byte);
        } while (byte);
        return prefix.size() - start - 1;
    };
    while (read_string()) {
        read_string();
        uint8_t bytes[4];
        stream->read(bytes, sizeof(bytes));
        prefix.insert(prefix.end(), bytes, bytes + 4);
        const uint32_t size
            = uint32_t(bytes[0]) | uint32_t(bytes[1]) << 8 | uint32_t(bytes[2]) << 16 | uint32_t(bytes[3]) << 24;
        SGL_CHECK(size <= stream->size() - stream->tell(), "Truncated EXR header");
        const size_t offset = prefix.size();
        prefix.resize(offset + size);
        stream->read(prefix.data() + offset, size);
    }
    EXRHeader header;
    InitEXRHeader(&header);
    const char* error = nullptr;
    const int status = ParseEXRHeaderFromMemory(&header, &version, prefix.data(), prefix.size(), &error);
    const std::string message = error ? error : "Invalid EXR header";
    FreeEXRErrorMessage(error);
    try {
        SGL_CHECK(status == TINYEXR_SUCCESS, "{}", message);
        SGL_CHECK(header.num_channels > 0, "EXR image has no channels");
        for (int i = 0; i < header.num_channels; ++i)
            channels.emplace_back(header.channels[i].name);
        const int type = header.pixel_types[0];
        result.component_type = exr_component_type(type);
        result.width = header.data_window.max_x - header.data_window.min_x + 1;
        result.height = header.data_window.max_y - header.data_window.min_y + 1;
    } catch (...) {
        FreeEXRHeader(&header);
        throw;
    }
    FreeEXRHeader(&header);
#endif
    result.channel_count = narrow_cast<uint32_t>(channels.size());
    result.pixel_format = exr_pixel_format(channels).first;
    return result;
}

// ---------------------------------------------------------------------------
// Resample / mipmap generation
// ---------------------------------------------------------------------------

void Bitmap::resample(
    Bitmap* target,
    ReconstructionFilter filter,
    std::pair<FilterBoundaryCondition, FilterBoundaryCondition> bc,
    std::pair<float, float> clamp
) const
{
    SGL_CHECK(target != nullptr, "Target bitmap must not be null.");
    SGL_CHECK(target->width() > 0 && target->height() > 0, "Target dimensions must be positive.");
    SGL_CHECK(!empty(), "Cannot resample an empty bitmap.");
    SGL_CHECK(
        m_component_type == ComponentType::float16 || m_component_type == ComponentType::float32,
        "resample() only supports float16 and float32 component types. Convert the bitmap first."
    );
    SGL_CHECK(
        m_pixel_format == target->pixel_format() && m_component_type == target->component_type()
            && channel_count() == target->channel_count(),
        "resample(): source and target bitmaps must have the same pixel format, component type and channel count."
    );

    uint32_t src_w = m_width;
    uint32_t src_h = m_height;
    uint32_t dst_width = target->width();
    uint32_t dst_height = target->height();
    uint32_t channels = channel_count();

    // Short-circuit: if dimensions match, just copy.
    if (src_w == dst_width && src_h == dst_height) {
        std::memcpy(target->data(), data(), buffer_size());
        return;
    }

    size_t total_src = static_cast<size_t>(src_w) * src_h * channels;
    size_t total_dst = static_cast<size_t>(dst_width) * dst_height * channels;

    // Work in float32 for precision, even for float16 inputs.
    const bool is_float16 = m_component_type == ComponentType::float16;
    std::vector<float> src_float_storage;
    const float* src_ptr;
    if (is_float16) {
        src_float_storage.resize(total_src);
        const math::float16_t* src = data_as<math::float16_t>();
        for (size_t i = 0; i < total_src; ++i)
            src_float_storage[i] = static_cast<float>(src[i]);
        src_ptr = src_float_storage.data();
    } else {
        src_ptr = data_as<float>();
    }

    // Fast path: exact 2x box downsampling (e.g. mip generation) needs no per-call filter weights or intermediate.
    if (std::holds_alternative<BoxFilter>(filter) && src_w == 2 * dst_width && src_h == 2 * dst_height) {
        std::vector<float> dst_float_storage;
        float* dst_ptr = target->data_as<float>();
        if (is_float16) {
            dst_float_storage.resize(total_dst);
            dst_ptr = dst_float_storage.data();
        }
        const size_t src_row_pitch = size_t(src_w) * channels * sizeof(float);
        const size_t dst_row_pitch = size_t(dst_width) * channels * sizeof(float);
        const uint32_t rows_per_block = std::max(1u, 65536u / (dst_width * channels));
        thread::parallel_for(
            thread::blocked_range<uint32_t>(0, dst_height, rows_per_block),
            [&](const thread::blocked_range<uint32_t>& range)
            {
                const uint32_t y = *range.begin();
                downsample_2x_box(
                    reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(src_ptr) + 2 * y * src_row_pitch),
                    src_row_pitch,
                    reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dst_ptr) + y * dst_row_pitch),
                    dst_row_pitch,
                    dst_width,
                    *range.end() - y,
                    channels
                );
            }
        );
        if (clamp.first > -std::numeric_limits<float>::infinity()
            || clamp.second < std::numeric_limits<float>::infinity())
            for (size_t i = 0; i < total_dst; ++i)
                dst_ptr[i] = std::clamp(dst_ptr[i], clamp.first, clamp.second);
        if (is_float16) {
            math::float16_t* dst = target->data_as<math::float16_t>();
            for (size_t i = 0; i < total_dst; ++i)
                dst[i] = math::float16_t(dst_ptr[i]);
        }
        return;
    }

    const bool needs_h = (src_w != dst_width);
    const bool needs_v = (src_h != dst_height);

    // Use std::visit to dispatch on the concrete filter type.
    auto do_resample = [&](const auto& f)
    {
        const float* h_input = src_ptr;
        std::vector<float> intermediate;

        if (needs_h) {
            // Horizontal pass: resample each row from src_w to dst_width.
            Resampler<float> h_resampler(f, src_w, dst_width);
            h_resampler.set_boundary_condition(bc.first);
            // Apply clamp only if this is the final (or only) pass.
            if (!needs_v)
                h_resampler.set_clamp(clamp);

            size_t total_inter = static_cast<size_t>(dst_width) * src_h * channels;
            intermediate.resize(total_inter);
            thread::parallel_for(
                thread::blocked_range<uint32_t>(0, src_h, 100),
                [&](const thread::blocked_range<uint32_t>& range)
                {
                    for (uint32_t y = *range.begin(); y < *range.end(); ++y) {
                        h_resampler.resample(
                            &h_input[static_cast<size_t>(y) * src_w * channels],
                            1,
                            &intermediate[static_cast<size_t>(y) * dst_width * channels],
                            1,
                            channels
                        );
                    }
                }
            );
        }

        // Source for vertical pass: intermediate if H was done, otherwise original.
        const float* v_input = needs_h ? intermediate.data() : src_ptr;
        uint32_t v_input_width = needs_h ? dst_width : src_w;

        if (needs_v) {
            // Vertical pass: resample each column from src_h to dst_height.
            Resampler<float> v_resampler(f, src_h, dst_height);
            v_resampler.set_boundary_condition(bc.second);
            v_resampler.set_clamp(clamp);

            std::vector<float> dst_float(total_dst);
            thread::parallel_for(
                thread::blocked_range<uint32_t>(0, dst_width, 100),
                [&](const thread::blocked_range<uint32_t>& range)
                {
                    for (uint32_t x = *range.begin(); x < *range.end(); ++x) {
                        v_resampler.resample(
                            &v_input[static_cast<size_t>(x) * channels],
                            v_input_width,
                            &dst_float[static_cast<size_t>(x) * channels],
                            dst_width,
                            channels
                        );
                    }
                }
            );
            return dst_float;
        } else {
            // Only horizontal pass was needed; intermediate is the final result.
            return intermediate;
        }
    };

    std::vector<float> dst_float = std::visit(do_resample, filter);

    // Write output to target bitmap.
    if (is_float16) {
        math::float16_t* dst = target->data_as<math::float16_t>();
        for (size_t i = 0; i < total_dst; ++i)
            dst[i] = math::float16_t(dst_float[i]);
    } else {
        std::memcpy(target->data(), dst_float.data(), total_dst * sizeof(float));
    }
}

ref<Bitmap> Bitmap::resample(
    uint32_t dst_width,
    uint32_t dst_height,
    ReconstructionFilter filter,
    std::pair<FilterBoundaryCondition, FilterBoundaryCondition> bc,
    std::pair<float, float> clamp
) const
{
    SGL_CHECK(dst_width > 0 && dst_height > 0, "Target dimensions must be positive.");

    ref<Bitmap> result
        = make_ref<Bitmap>(m_pixel_format, m_component_type, dst_width, dst_height, channel_count(), channel_names());
    result->set_srgb_gamma(m_srgb_gamma);

    resample(result.get(), filter, bc, clamp);

    return result;
}

// ----------------------------------------------------------------------------
// DDS layout
// ----------------------------------------------------------------------------

namespace {

    /// Bitmap layout that Bitmap::read_dds produces for a DDS file.
    struct DDSBitmapLayout {
        Bitmap::Info info;
        Format format;
    };

    DDSBitmapLayout get_dds_bitmap_layout(const DDSFile::Info& dds)
    {
        using PixelFormat = Bitmap::PixelFormat;
        using ComponentType = Bitmap::ComponentType;

        SGL_CHECK(
            dds.type == DDSFile::TextureType::texture_2d,
            "DDS: only 2D textures are supported (got {}).",
            dds.type
        );
        SGL_CHECK(dds.array_size == 1, "DDS: array textures are not supported.");

        Format format = get_format(DXGI_FORMAT(dds.dxgi_format));
        SGL_CHECK(format != Format::undefined, "DDS: unsupported DXGI format {}.", dds.dxgi_format);

        const FormatInfo& format_info = get_format_info(format);

        Bitmap::Info info{.width = dds.width, .height = dds.height};

        if (format_info.is_compressed) {
            SGL_CHECK(bc_format_bytes_per_block(format) != 0, "DDS: unsupported compressed format {}.", format);

            // BC formats decode mip level 0 to these layouts.
            switch (format) {
            case Format::bc4_unorm:
                info.pixel_format = PixelFormat::r;
                info.channel_count = 1;
                info.component_type = ComponentType::uint8;
                break;
            case Format::bc4_snorm:
                info.pixel_format = PixelFormat::r;
                info.channel_count = 1;
                info.component_type = ComponentType::int8;
                break;
            case Format::bc5_unorm:
                info.pixel_format = PixelFormat::rg;
                info.channel_count = 2;
                info.component_type = ComponentType::uint8;
                break;
            case Format::bc5_snorm:
                info.pixel_format = PixelFormat::rg;
                info.channel_count = 2;
                info.component_type = ComponentType::int8;
                break;
            case Format::bc6h_ufloat:
            case Format::bc6h_sfloat:
                info.pixel_format = PixelFormat::rgb;
                info.channel_count = 3;
                info.component_type = ComponentType::float16;
                break;
            default:
                // BC1, BC2, BC3, BC7 all decode to RGBA uint8.
                info.pixel_format = PixelFormat::rgba;
                info.channel_count = 4;
                info.component_type = ComponentType::uint8;
                break;
            }
            info.srgb_gamma = dds.srgb;
        } else {
            // Only formats with a homogeneous, tightly packed R/RG/RGB/RGBA layout can be represented directly.
            SGL_CHECK(
                is_direct_bitmap_format(format, format_info),
                "DDS: uncompressed format {} is not directly representable as a Bitmap.",
                format
            );

            info.channel_count = format_info.channel_count;
            switch (format_info.channel_count) {
            case 1:
                info.pixel_format = PixelFormat::r;
                break;
            case 2:
                info.pixel_format = PixelFormat::rg;
                break;
            case 3:
                info.pixel_format = PixelFormat::rgb;
                break;
            case 4:
                info.pixel_format = PixelFormat::rgba;
                break;
            default:
                SGL_THROW("DDS: unsupported channel count {} for format {}.", format_info.channel_count, format);
            }

            const uint32_t bits = format_info.channel_bit_count[0];
            switch (format_info.type) {
            case FormatType::float_:
                info.component_type = (bits == 16) ? ComponentType::float16 : ComponentType::float32;
                break;
            case FormatType::unorm:
            case FormatType::unorm_srgb:
                info.component_type = (bits <= 8) ? ComponentType::uint8 : ComponentType::uint16;
                break;
            case FormatType::snorm:
                info.component_type = (bits <= 8) ? ComponentType::int8 : ComponentType::int16;
                break;
            case FormatType::uint:
                if (bits <= 8)
                    info.component_type = ComponentType::uint8;
                else if (bits <= 16)
                    info.component_type = ComponentType::uint16;
                else
                    info.component_type = ComponentType::uint32;
                break;
            case FormatType::sint:
                if (bits <= 8)
                    info.component_type = ComponentType::int8;
                else if (bits <= 16)
                    info.component_type = ComponentType::int16;
                else
                    info.component_type = ComponentType::int32;
                break;
            default:
                SGL_THROW("DDS: unsupported format type for {}.", format);
            }
            info.srgb_gamma = format_info.type == FormatType::unorm_srgb;
        }

        return {info, format};
    }

    Bitmap::Info read_dds_info(Stream* stream)
    {
        return get_dds_bitmap_layout(DDSFile::read_info(stream)).info;
    }

} // namespace

// ----------------------------------------------------------------------------
// Metadata inspection
// ----------------------------------------------------------------------------

namespace {

    Bitmap::Info read_bitmap_info(Stream* stream, Bitmap::FileFormat format)
    {
        switch (format) {
        case Bitmap::FileFormat::png:
            return read_png_info(stream);
        case Bitmap::FileFormat::jpg:
            return read_jpg_info(stream);
        case Bitmap::FileFormat::exr:
            return read_exr_info(stream);
        case Bitmap::FileFormat::bmp:
        case Bitmap::FileFormat::tga:
        case Bitmap::FileFormat::hdr:
            return read_stb_info(stream, format);
        case Bitmap::FileFormat::dds:
            return read_dds_info(stream);
        default:
            SGL_THROW("Unsupported bitmap metadata format {}", format);
        }
    }

} // namespace

Bitmap::Info Bitmap::read_info(const std::filesystem::path& path, FileFormat format)
{
    FileStream stream(path, FileStream::Mode::read);
    return read_info(&stream, format);
}

Bitmap::Info Bitmap::read_info(Stream* stream, FileFormat format)
{
    SGL_CHECK_NOT_NULL(stream);
    const size_t position = stream->tell();
    try {
        if (format == FileFormat::auto_)
            format = detect_file_format(stream);
        const Info result = read_bitmap_info(stream, format);
        stream->seek(position);
        return result;
    } catch (...) {
        stream->seek(position);
        throw;
    }
}

// ----------------------------------------------------------------------------
// DDS I/O
// ----------------------------------------------------------------------------

void Bitmap::read_dds(Stream* stream)
{
    DDSFile dds(stream);
    const auto [info, format] = get_dds_bitmap_layout(dds.info());

    m_pixel_format = info.pixel_format;
    m_component_type = info.component_type;
    m_width = info.width;
    m_height = info.height;
    m_srgb_gamma = info.srgb_gamma;

    rebuild_pixel_struct();

    const size_t buf_size = buffer_size();
    allocate_data(buf_size);

    uint32_t row_pitch, slice_pitch;
    dds.get_subresource_pitch(0, &row_pitch, &slice_pitch);
    const uint8_t* src = dds.get_subresource_data(0, 0);
    const uint32_t dst_row_pitch = static_cast<uint32_t>(m_width * bytes_per_pixel());

    if (get_format_info(format).is_compressed) {
        BCMutableImage dst{
            .data = m_data,
            .width = m_width,
            .height = m_height,
            .row_pitch = dst_row_pitch,
            .channel_count = info.channel_count,
            .component_type = info.component_type,
        };
        decode_bc(src, slice_pitch, format, m_width, m_height, dst);
    } else {
        // Copy mip level 0 data. Only tightly packed rows are supported.
        SGL_CHECK(row_pitch == dst_row_pitch, "DDS: unsupported row pitch for format {}.", format);
        std::memcpy(m_data, src, buf_size);
    }
}

} // namespace sgl
