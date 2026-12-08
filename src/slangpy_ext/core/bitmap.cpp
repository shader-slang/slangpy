// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "nanobind.h"

#include "sgl/core/bitmap.h"
#include "sgl/core/memory_stream.h"
#include "sgl/core/string.h"

#include "sgl/stl/bit.h" // Replace with <bit> when available on all platforms.

SGL_PY_EXPORT(core_bitmap)
{
    using namespace sgl;

    nb::class_<Bitmap, Object> bitmap(m, "Bitmap", D(Bitmap));

    nb::sgl_enum<Bitmap::PixelFormat>(bitmap, "PixelFormat", D(Bitmap, PixelFormat));
    bitmap.attr("ComponentType") = m.attr("DataStruct").attr("Type");
    nb::sgl_enum<Bitmap::FileFormat>(bitmap, "FileFormat", D(Bitmap, FileFormat));

    nb::class_<Bitmap::Info>(bitmap, "Info", D(Bitmap, Info))
        .def_ro("width", &Bitmap::Info::width, D(Bitmap, Info, width))
        .def_ro("height", &Bitmap::Info::height, D(Bitmap, Info, height))
        .def_ro("pixel_format", &Bitmap::Info::pixel_format, D(Bitmap, Info, pixel_format))
        .def_ro("component_type", &Bitmap::Info::component_type, D(Bitmap, Info, component_type))
        .def_ro("channel_count", &Bitmap::Info::channel_count, D(Bitmap, Info, channel_count))
        .def_ro("srgb_gamma", &Bitmap::Info::srgb_gamma, D(Bitmap, Info, srgb_gamma));

    bitmap //
        .def(
            "__init__",
            [](Bitmap* self,
               Bitmap::PixelFormat pixel_format,
               Bitmap::ComponentType component_type,
               uint32_t width,
               uint32_t height,
               uint32_t channel_count,
               std::vector<std::string> channel_names,
               std::optional<bool> srgb_gamma)
            {
                new (self) Bitmap(
                    pixel_format,
                    component_type,
                    width,
                    height,
                    channel_count,
                    channel_names,
                    nullptr,
                    srgb_gamma
                );
            },
            "pixel_format"_a,
            "component_type"_a,
            "width"_a,
            "height"_a,
            "channel_count"_a = 0,
            "channel_names"_a = std::vector<std::string>{},
            "srgb_gamma"_a.none() = nb::none(),
            D(Bitmap, Bitmap)
        )
        .def(
            "__init__",
            [](Bitmap* self,
               nb::ndarray<nb::device::cpu> data,
               std::optional<Bitmap::PixelFormat> pixel_format_,
               std::optional<std::vector<std::string>> channel_names_,
               std::optional<bool> srgb_gamma)
            {
                if (data.ndim() != 2 && data.ndim() != 3)
                    SGL_THROW("Expect array with dimension 2 or 3.");

                DataStruct::Type component_type;
                if (auto struct_type = dtype_to_data_struct_type(data.dtype()))
                    component_type = *struct_type;
                else
                    SGL_THROW("Unsupported data type.");

                Bitmap::PixelFormat pixel_format = Bitmap::PixelFormat::y;
                uint32_t channel_count = 1;
                if (data.ndim() == 3) {
                    channel_count = narrow_cast<uint32_t>(data.shape(2));
                    switch (channel_count) {
                    case 1:
                        pixel_format = Bitmap::PixelFormat::y;
                        break;
                    case 2:
                        pixel_format = Bitmap::PixelFormat::ya;
                        break;
                    case 3:
                        pixel_format = Bitmap::PixelFormat::rgb;
                        break;
                    case 4:
                        pixel_format = Bitmap::PixelFormat::rgba;
                        break;
                    default:
                        pixel_format = Bitmap::PixelFormat::multi_channel;
                        break;
                    }
                }

                pixel_format = pixel_format_.value_or(pixel_format);

                uint32_t width = narrow_cast<uint32_t>(data.shape(1));
                uint32_t height = narrow_cast<uint32_t>(data.shape(0));
                std::vector channel_names = channel_names_.value_or(std::vector<std::string>{});

                Bitmap value(
                    pixel_format,
                    component_type,
                    width,
                    height,
                    channel_count,
                    channel_names,
                    nullptr,
                    srgb_gamma
                );

                SGL_CHECK(
                    value.buffer_size() == data.nbytes(),
                    "Pixel format does not match the array's channel count."
                );
                new (self) Bitmap(std::move(value));

                if (is_ndarray_contiguous(data)) {
                    std::memcpy(self->data(), data.data(), self->buffer_size());
                } else {
                    uint8_t* dst = reinterpret_cast<uint8_t*>(self->data());
                    const uint8_t* src = reinterpret_cast<const uint8_t*>(data.data());
                    size_t dst_component_size = DataStruct::type_size(self->component_type());
                    size_t dst_row_stride = self->width() * self->bytes_per_pixel();
                    size_t dst_pixel_stride = self->bytes_per_pixel();
                    size_t src_component_size = data.itemsize();
                    size_t src_row_stride = data.stride(0) * src_component_size;
                    size_t src_pixel_stride = data.stride(1) * src_component_size;
                    if (data.ndim() == 2) {
                        for (uint32_t y = 0; y < self->height(); ++y) {
                            uint8_t* dst_row = dst + y * dst_row_stride;
                            const uint8_t* src_row = src + y * src_row_stride;
                            for (uint32_t x = 0; x < self->width(); ++x) {
                                std::memcpy(
                                    dst_row + x * dst_pixel_stride,
                                    src_row + x * src_pixel_stride,
                                    dst_component_size
                                );
                            }
                        }
                    } else if (data.ndim() == 3) {
                        size_t src_component_stride = data.stride(2) * src_component_size;
                        for (uint32_t y = 0; y < self->height(); ++y) {
                            uint8_t* dst_row = dst + y * dst_row_stride;
                            const uint8_t* src_row = src + y * src_row_stride;
                            for (uint32_t x = 0; x < self->width(); ++x) {
                                const uint8_t* src_pixel = src_row + x * src_pixel_stride;
                                for (uint32_t c = 0; c < self->channel_count(); ++c) {
                                    std::memcpy(
                                        dst_row + x * dst_pixel_stride + c * dst_component_size,
                                        src_pixel + c * src_component_stride,
                                        dst_component_size
                                    );
                                }
                            }
                        }
                    }
                }
            },
            "data"_a,
            "pixel_format"_a.none() = nb::none(),
            "channel_names"_a.none() = nb::none(),
            "srgb_gamma"_a.none() = nb::none()
        )
        .def(
            "__init__",
            [](Bitmap* self, const std::filesystem::path& path)
            {
                new (self) Bitmap(path);
            },
            "path"_a,
            D(Bitmap, Bitmap, 4)
        )
        .def_static(
            "load_from_file",
            [](const std::filesystem::path& path)
            {
                return make_ref<Bitmap>(path);
            },
            "path"_a,
            D_NA(Bitmap, load_from_file)
        )
        .def_static(
            "load_from_numpy",
            [](nb::ndarray<nb::device::cpu> data)
            {
                if (!is_ndarray_contiguous(data))
                    SGL_THROW("To load from a numpy array, ensure it is contiguous.");
                MemoryStream stream(data.data(), data.nbytes());
                return make_ref<Bitmap>(&stream);
            },
            "data"_a,
            D_NA(Bitmap, load_from_numpy)
        )
        .def_prop_ro("pixel_format", &Bitmap::pixel_format, D(Bitmap, pixel_format))
        .def_prop_ro("component_type", &Bitmap::component_type, D(Bitmap, component_type))
        .def_prop_ro("pixel_struct", &Bitmap::pixel_struct, D(Bitmap, pixel_struct))
        .def_prop_ro("width", &Bitmap::width, D(Bitmap, width))
        .def_prop_ro("height", &Bitmap::height, D(Bitmap, height))
        .def_prop_ro("pixel_count", &Bitmap::pixel_count, D(Bitmap, pixel_count))
        .def_prop_ro("channel_count", &Bitmap::channel_count, D(Bitmap, channel_count))
        .def_prop_ro("channel_names", &Bitmap::channel_names, D(Bitmap, channel_names))
        .def_prop_rw("srgb_gamma", &Bitmap::srgb_gamma, &Bitmap::set_srgb_gamma, D(Bitmap, srgb_gamma))
        .def_static("supports_png_metadata", &Bitmap::supports_png_metadata, D(Bitmap, supports_png_metadata))
        .def("has_alpha", &Bitmap::has_alpha, D(Bitmap, has_alpha))
        .def_prop_ro("bytes_per_pixel", &Bitmap::bytes_per_pixel, D(Bitmap, bytes_per_pixel))
        .def_prop_ro("buffer_size", &Bitmap::buffer_size, D(Bitmap, buffer_size))
        .def("empty", &Bitmap::empty, D(Bitmap, empty))
        .def("clear", &Bitmap::clear, D(Bitmap, clear))
        .def("vflip", &Bitmap::vflip, D(Bitmap, vflip))
        .def("split", &Bitmap::split, D(Bitmap, split))
        .def(
            "convert",
            [](Bitmap& self,
               std::optional<Bitmap::PixelFormat> pixel_format,
               std::optional<Bitmap::ComponentType> component_type,
               std::optional<bool> srgb_gamma) -> ref<Bitmap>
            {
                return self.convert(
                    pixel_format.value_or(self.pixel_format()),
                    component_type.value_or(self.component_type()),
                    srgb_gamma.value_or(self.srgb_gamma())
                );
            },
            "pixel_format"_a.none() = nb::none(),
            "component_type"_a.none() = nb::none(),
            "srgb_gamma"_a.none() = nb::none(),
            D(Bitmap, convert)
        )
        .def(
            "resample",
            nb::overload_cast<
                Bitmap*,
                ReconstructionFilter,
                std::pair<FilterBoundaryCondition, FilterBoundaryCondition>,
                std::pair<float, float>>(&Bitmap::resample, nb::const_),
            "target"_a,
            "filter"_a = BoxFilter{},
            "bc"_a = std::make_pair(FilterBoundaryCondition::clamp, FilterBoundaryCondition::clamp),
            "clamp"_a = std::make_pair(-std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()),
            D(Bitmap, resample)
        )
        .def(
            "resample",
            nb::overload_cast<
                uint32_t,
                uint32_t,
                ReconstructionFilter,
                std::pair<FilterBoundaryCondition, FilterBoundaryCondition>,
                std::pair<float, float>>(&Bitmap::resample, nb::const_),
            "width"_a,
            "height"_a,
            "filter"_a = BoxFilter{},
            "bc"_a = std::make_pair(FilterBoundaryCondition::clamp, FilterBoundaryCondition::clamp),
            "clamp"_a = std::make_pair(-std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()),
            D_NA(Bitmap, resample)
        )
        .def(
            "write",
            nb::overload_cast<const std::filesystem::path&, Bitmap::FileFormat, int>(&Bitmap::write, nb::const_),
            "path"_a,
            "format"_a = Bitmap::FileFormat::auto_,
            "quality"_a = -1,
            nb::call_guard<nb::gil_scoped_release>(),
            D(Bitmap, write)
        )
        .def(
            "write_async",
            &Bitmap::write_async,
            "path"_a,
            "format"_a = Bitmap::FileFormat::auto_,
            "quality"_a = -1,
            D(Bitmap, write_async)
        )
        .def_static(
            "read_multiple",
            &Bitmap::read_multiple,
            "paths"_a,
            "format"_a = Bitmap::FileFormat::auto_,
            // The reads run on worker threads, which need the GIL to log to Python logger outputs.
            nb::call_guard<nb::gil_scoped_release>(),
            D(Bitmap, read_multiple)
        )
        .def(nb::self == nb::self)
        .def(nb::self != nb::self)
        .def_prop_ro(
            "__array_interface__",
            [](Bitmap& self) -> nb::object
            {
                if (self.empty())
                    return nb::none();

                nb::dict result;
                if (self.channel_count() == 1)
                    result["shape"] = nb::make_tuple(self.height(), self.width());
                else
                    result["shape"] = nb::make_tuple(self.height(), self.width(), self.channel_count());

                std::string format(3, '\0');
                format[0] = stdx::endian::native == stdx::endian::little ? '<' : '>';
                format[1] = DataStruct::is_float(self.component_type())
                    ? 'f'
                    : (DataStruct::is_unsigned(self.component_type()) ? 'u' : 'i');
                format[2] = '0' + static_cast<char>(DataStruct::type_size(self.component_type()));
                result["typestr"] = format;

                result["data"] = nb::make_tuple(reinterpret_cast<uintptr_t>(self.data()), false);
                result["version"] = 3;

                return nb::object(result);
            }
        )
        .def(
            "_repr_html_",
            [](const Bitmap& self) -> nb::object
            {
                if (self.pixel_format() == Bitmap::PixelFormat::multi_channel)
                    return nb::none();

                // Check if bitmap needs conversion to be saved as PNG for display in Jupyter.
                bool needs_conversion = !self.srgb_gamma();
                needs_conversion
                    |= (self.pixel_format() != Bitmap::PixelFormat::y && self.pixel_format() != Bitmap::PixelFormat::rgb
                        && self.pixel_format() != Bitmap::PixelFormat::rgba);
                needs_conversion
                    |= (self.component_type() != Bitmap::ComponentType::uint8
                        && self.component_type() != Bitmap::ComponentType::uint16);

                // Write bitmap to PNG in memory.
                ref<MemoryStream> stream = ref(new MemoryStream());
                if (needs_conversion) {
                    self.convert(
                            self.has_alpha() ? Bitmap::PixelFormat::rgba : Bitmap::PixelFormat::rgb,
                            Bitmap::ComponentType::uint16,
                            true
                    )
                        ->write(stream, Bitmap::FileFormat::png);
                } else {
                    self.write(stream, Bitmap::FileFormat::png);
                }

                std::string html = "<img src=\"data:image/png;base64, ";
                html += string::encode_base64(stream->data(), stream->size());
                html += "\" width=\"400vm\" />";

                return nb::str(html.c_str());
            }
        );

    bitmap.def_static(
        "read_info",
        nb::overload_cast<const std::filesystem::path&, Bitmap::FileFormat>(&Bitmap::read_info),
        "path"_a,
        "format"_a = Bitmap::FileFormat::auto_,
        D(Bitmap, read_info)
    );
}
