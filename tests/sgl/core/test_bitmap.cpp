// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "testing.h"
#include "sgl/core/config.h"
#include "sgl/core/bitmap.h"
#include "sgl/core/memory_stream.h"
#include "sgl/core/file_stream.h"
#include "sgl/core/platform.h"
#include "sgl/core/thread.h"
#include "sgl/math/float16.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <thread>

using namespace sgl;

TEST_SUITE_BEGIN("bitmap");

TEST_CASE("Bitmap_read_info")
{
    MemoryStream stream;
    const uint64_t prefix = 0;
    stream.write(&prefix, sizeof(prefix));
    Bitmap bitmap(Bitmap::PixelFormat::rgb, Bitmap::ComponentType::uint8, 2, 2);
    bitmap.clear();
    bitmap.write(&stream, Bitmap::FileFormat::bmp);
    // Keep only the BMP header, with no pixel payload.
    stream.truncate(sizeof(prefix) + 54);
    stream.seek(sizeof(prefix));
    const auto info = Bitmap::read_info(&stream);
    CHECK(info.width == 2);
    CHECK(info.height == 2);
    CHECK(info.channel_count == 3);
    CHECK(info.component_type == Bitmap::ComponentType::uint8);
    CHECK(stream.tell() == sizeof(prefix));
    stream.truncate(sizeof(prefix) + 2);
    CHECK_THROWS(Bitmap::read_info(&stream));
    CHECK(stream.tell() == sizeof(prefix));
}

TEST_CASE("Bitmap_unicode_path")
{
    // Paths with characters outside the ANSI code page must work on Windows.
    const std::filesystem::path path
        = testing::get_case_temp_directory() / std::filesystem::path(u8"\u00e9t\u00e9_\u65e5\u672c.png");
    Bitmap bitmap(Bitmap::PixelFormat::rgb, Bitmap::ComponentType::uint8, 4, 3);
    bitmap.clear();
    bitmap.write(path);
    CHECK(Bitmap(path).width() == 4);
}

namespace {

/// EXR fixtures, see data/test_images/exr/README.md.
std::filesystem::path exr_fixture(std::string_view name)
{
    return platform::project_directory() / "data" / "test_images" / "exr" / name;
}

std::string read_file(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    REQUIRE(file.good());
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

ref<Bitmap> read_exr(std::string_view name, const Bitmap::ReadOptions& options = {})
{
    FileStream stream(exr_fixture(name), FileStream::Mode::read);
    return make_ref<Bitmap>(&stream, Bitmap::FileFormat::exr, options);
}

/// Pattern value of the fixtures, matching pattern() in data/test_images/exr/generate.py.
double exr_pattern(uint32_t x, uint32_t y, std::string_view channel, Bitmap::ComponentType type)
{
    const uint32_t channel_index = channel == "G" ? 1 : channel == "B" ? 2 : channel == "A" ? 3 : 0;
    const uint32_t row_hash = (y * 2654435761u) >> 23;
    const uint32_t v = (x + row_hash + channel_index * 31) & 511;
    return type == Bitmap::ComponentType::uint32 ? double(v * 65537u) : double(v) / 128.0;
}

double read_component(const uint8_t* p, Bitmap::ComponentType type)
{
    switch (type) {
    case Bitmap::ComponentType::float16: {
        uint16_t bits;
        std::memcpy(&bits, p, sizeof(bits));
        return math::float16_to_float32(bits);
    }
    case Bitmap::ComponentType::float32: {
        float value;
        std::memcpy(&value, p, sizeof(value));
        return value;
    }
    case Bitmap::ComponentType::uint32: {
        uint32_t value;
        std::memcpy(&value, p, sizeof(value));
        return value;
    }
    default:
        FAIL("unexpected component type");
        return 0.0;
    }
}

/// Check that every channel of a lossless fixture holds the pattern.
void check_exr_pattern(const Bitmap& bitmap, size_t channel_count, Bitmap::ComponentType component_type)
{
    REQUIRE(bitmap.channel_count() == channel_count);
    REQUIRE(bitmap.component_type() == component_type);
    size_t mismatches = 0;
    for (const auto& field : *bitmap.pixel_struct()) {
        CAPTURE(field.name);
        for (uint32_t y = 0; y < bitmap.height(); ++y) {
            for (uint32_t x = 0; x < bitmap.width(); ++x) {
                const uint8_t* p
                    = bitmap.uint8_data() + (size_t(y) * bitmap.width() + x) * bitmap.bytes_per_pixel() + field.offset;
                if (read_component(p, component_type) != exr_pattern(x, y, field.name, component_type))
                    mismatches++;
            }
        }
    }
    CHECK(mismatches == 0);
}

void check_equal(const Bitmap& bitmap, const Bitmap& expected)
{
    REQUIRE(bitmap.width() == expected.width());
    REQUIRE(bitmap.height() == expected.height());
    REQUIRE(bitmap.pixel_format() == expected.pixel_format());
    REQUIRE(bitmap.component_type() == expected.component_type());
    REQUIRE(bitmap.buffer_size() == expected.buffer_size());
    CHECK(std::memcmp(bitmap.data(), expected.data(), expected.buffer_size()) == 0);
}

/// Check that all components differ by at most `tolerance` (relative to values above one).
void check_close(const Bitmap& bitmap, const Bitmap& expected, double tolerance)
{
    REQUIRE(bitmap.width() == expected.width());
    REQUIRE(bitmap.height() == expected.height());
    REQUIRE(bitmap.pixel_format() == expected.pixel_format());
    REQUIRE(bitmap.component_type() == expected.component_type());
    REQUIRE(bitmap.buffer_size() == expected.buffer_size());
    const size_t component_size = bitmap.bytes_per_pixel() / bitmap.channel_count();
    const size_t component_count = bitmap.buffer_size() / component_size;
    size_t mismatches = 0;
    double max_error = 0.0;
    for (size_t i = 0; i < component_count; ++i) {
        const double a = read_component(bitmap.uint8_data() + i * component_size, bitmap.component_type());
        const double b = read_component(expected.uint8_data() + i * component_size, expected.component_type());
        const double error = std::abs(a - b) / std::max(1.0, std::abs(b));
        max_error = std::max(max_error, error);
        if (!(error <= tolerance))
            mismatches++;
    }
    CAPTURE(max_error);
    CHECK(mismatches == 0);
}

} // namespace

// The following tests run with both EXR readers (OpenEXR and tinyexr).

TEST_CASE("Bitmap_read_exr_scanline")
{
    // Every lossless compression, with partial chunks at the bottom and a data window that does not start at the
    // origin.
    for (std::string_view compression : {"none", "rle", "zips", "zip", "piz"}) {
        CAPTURE(compression);
        ref<Bitmap> bitmap = read_exr(fmt::format("scanline-{}.exr", compression));
        CHECK(bitmap->width() == 123);
        CHECK(bitmap->height() == 75);
        check_exr_pattern(*bitmap, 4, Bitmap::ComponentType::float16);
    }
}

TEST_CASE("Bitmap_read_exr_channel_types")
{
    check_exr_pattern(*read_exr("float-rgb.exr"), 3, Bitmap::ComponentType::float32);
    check_exr_pattern(*read_exr("uint-rgb.exr"), 3, Bitmap::ComponentType::uint32);
    check_exr_pattern(*read_exr("uint-y.exr"), 1, Bitmap::ComponentType::uint32);
    // Channels are read with the type of the first channel (A, half).
    check_exr_pattern(*read_exr("mixed-types.exr"), 4, Bitmap::ComponentType::float16);
}

TEST_CASE("Bitmap_read_exr_large")
{
    // More chunks than one decode task holds.
    check_exr_pattern(*read_exr("large-scanline.exr"), 3, Bitmap::ComponentType::float16);
}

TEST_CASE("Bitmap_read_exr_info")
{
    // The header matches the decoded image, also for an image that does not start at the beginning of the stream.
    for (std::string_view name :
         {"scanline-zip.exr", "tiled-zip.exr", "mixed-types.exr", "uint-y.exr", "luminance-chroma-alpha.exr"}) {
        CAPTURE(name);
        const std::string contents = read_file(exr_fixture(name));
        MemoryStream stream;
        const uint64_t prefix = 0;
        stream.write(&prefix, sizeof(prefix));
        stream.write(contents.data(), contents.size());
        stream.seek(sizeof(prefix));
        const auto info = Bitmap::read_info(&stream);
        CHECK(stream.tell() == sizeof(prefix));
        if (std::string_view(name) == "tiled-zip.exr" && !SGL_HAS_OPENEXR)
            continue;
        const auto bitmap = make_ref<Bitmap>(&stream, Bitmap::FileFormat::exr);
        CHECK(info.width == bitmap->width());
        CHECK(info.height == bitmap->height());
        CHECK(info.channel_count == bitmap->channel_count());
        CHECK(info.component_type == bitmap->component_type());
        CHECK(info.pixel_format == bitmap->pixel_format());
    }

    // A corrupt header fails.
    std::string contents = read_file(exr_fixture("scanline-zip.exr"));
    contents.resize(16);
    MemoryStream stream;
    stream.write(contents.data(), contents.size());
    stream.seek(0);
    CHECK_THROWS(Bitmap::read_info(&stream));
}

#if SGL_HAS_OPENEXR

// The following tests use features that only the OpenEXR reader supports.

TEST_CASE("Bitmap_read_exr_lossy")
{
    // Lossy compressions are compared to the decode of OpenEXR, stored losslessly. PXR24 and B44 decode with integer
    // math and match exactly.
    for (std::string_view compression : {"pxr24", "b44", "b44a"}) {
        CAPTURE(compression);
        check_equal(
            *read_exr(fmt::format("scanline-{}.exr", compression)),
            *read_exr(fmt::format("scanline-{}-ref.exr", compression))
        );
    }
    // DWA decodes with a floating-point inverse DCT, whose rounding depends on the platform and compiler (SIMD paths,
    // FMA contraction). Allow about two half-float ulps; misplaced chunks or channels differ by far more.
    for (std::string_view compression : {"dwaa", "dwab"}) {
        CAPTURE(compression);
        check_close(
            *read_exr(fmt::format("scanline-{}.exr", compression)),
            *read_exr(fmt::format("scanline-{}-ref.exr", compression)),
            1.0 / 256.0
        );
    }
}

TEST_CASE("Bitmap_read_exr_tiled")
{
    check_exr_pattern(*read_exr("tiled-zip.exr"), 3, Bitmap::ComponentType::float16);
    check_exr_pattern(*read_exr("tiled-piz.exr"), 4, Bitmap::ComponentType::float16);
    // More tiles than one decode task holds.
    check_exr_pattern(*read_exr("large-tiled.exr"), 3, Bitmap::ComponentType::float16);
}

TEST_CASE("Bitmap_read_exr_luminance_chroma")
{
    // Full-resolution Y, RY and BY channels are converted to RGB. The fixtures encode RGB = pattern + 0.25 with the
    // luminance weights of the default (Rec. 709) chromaticities; alpha holds the pattern and is kept.
    struct Case {
        std::string_view name;
        Bitmap::PixelFormat pixel_format;
        std::vector<std::string> channels;
    };
    const Case cases[] = {
        {"luminance-chroma.exr", Bitmap::PixelFormat::rgb, {"R", "G", "B"}},
        {"luminance-chroma-alpha.exr", Bitmap::PixelFormat::rgba, {"R", "G", "B", "A"}},
    };
    for (const Case& c : cases) {
        CAPTURE(c.name);
        ref<Bitmap> bitmap = read_exr(c.name);
        REQUIRE(bitmap->pixel_format() == c.pixel_format);
        REQUIRE(bitmap->component_type() == Bitmap::ComponentType::float32);
        REQUIRE(bitmap->channel_count() == c.channels.size());
        for (size_t i = 0; i < c.channels.size(); ++i)
            CHECK(bitmap->pixel_struct()->operator[](i).name == c.channels[i]);
        size_t mismatches = 0;
        double max_error = 0.0;
        for (const auto& field : *bitmap->pixel_struct()) {
            const double offset = field.name == "A" ? 0.0 : 0.25;
            for (uint32_t y = 0; y < bitmap->height(); ++y) {
                for (uint32_t x = 0; x < bitmap->width(); ++x) {
                    const uint8_t* p = bitmap->uint8_data()
                        + (size_t(y) * bitmap->width() + x) * bitmap->bytes_per_pixel() + field.offset;
                    const double expected = exr_pattern(x, y, field.name, Bitmap::ComponentType::float32) + offset;
                    const double error = std::abs(read_component(p, Bitmap::ComponentType::float32) - expected);
                    max_error = std::max(max_error, error);
                    if (!(error <= 1e-4))
                        mismatches++;
                }
            }
        }
        CAPTURE(max_error);
        CHECK(mismatches == 0);
    }
}

TEST_CASE("Bitmap_read_exr_expand_to_rgba")
{
    // Every decode task sets the alpha of its chunks, including partial chunks and tiles at the edges.
    for (const char* name : {"large-scanline.exr", "large-tiled.exr", "float-rgb.exr", "uint-rgb.exr"}) {
        CAPTURE(name);
        ref<Bitmap> rgb = read_exr(name);
        ref<Bitmap> rgba = read_exr(name, {.expand_to_rgba = true});
        REQUIRE(rgb->pixel_format() == Bitmap::PixelFormat::rgb);
        REQUIRE(rgba->pixel_format() == Bitmap::PixelFormat::rgba);
        REQUIRE(rgba->component_type() == rgb->component_type());
        REQUIRE(rgba->width() == rgb->width());
        REQUIRE(rgba->height() == rgb->height());

        const size_t size = rgb->bytes_per_pixel() / 3;
        uint8_t one[4];
        if (rgb->component_type() == Bitmap::ComponentType::float16) {
            const uint16_t value = math::float32_to_float16(1.f);
            std::memcpy(one, &value, sizeof(value));
        } else if (rgb->component_type() == Bitmap::ComponentType::float32) {
            const float value = 1.f;
            std::memcpy(one, &value, sizeof(value));
        } else {
            const uint32_t value = std::numeric_limits<uint32_t>::max();
            std::memcpy(one, &value, sizeof(value));
        }
        bool equal = true;
        for (size_t i = 0; i < rgb->pixel_count() && equal; ++i) {
            const uint8_t* src = rgb->uint8_data() + i * 3 * size;
            const uint8_t* dst = rgba->uint8_data() + i * 4 * size;
            equal = std::memcmp(src, dst, 3 * size) == 0 && std::memcmp(dst + 3 * size, one, size) == 0;
        }
        CHECK(equal);
    }
}

#else // SGL_HAS_OPENEXR

TEST_CASE("Bitmap_read_exr_unsupported")
{
    // tinyexr does not support tiled images and lossy compressions; reading them must fail cleanly.
    for (std::string_view name : {"tiled-zip.exr", "large-tiled.exr", "scanline-b44.exr", "scanline-dwab.exr"}) {
        CAPTURE(name);
        CHECK_THROWS(read_exr(name));
    }
}

#endif // SGL_HAS_OPENEXR

// The following tests run with both EXR readers.

TEST_CASE("Bitmap_read_exr_nested")
{
    // Read EXRs on every pool worker at once, from memory and from a file. Each read waits for its own decode tasks
    // (two per image) on the same pool.
    const std::filesystem::path path = exr_fixture("large-scanline.exr");
    const std::string data = read_file(path);
    const ref<Bitmap> expected = read_exr("large-scanline.exr");

    const uint32_t count = 4 * std::max(1u, std::thread::hardware_concurrency());
    std::atomic<uint32_t> failures{0};
    thread::parallel_for(
        thread::blocked_range<uint32_t>(0, count),
        [&](thread::blocked_range<uint32_t> range)
        {
            for (uint32_t i = *range.begin(); i != *range.end(); ++i) {
                ref<Bitmap> bitmap;
                if (i % 2 == 0) {
                    MemoryStream stream(data.data(), data.size());
                    bitmap = make_ref<Bitmap>(&stream, Bitmap::FileFormat::exr);
                } else {
                    bitmap = make_ref<Bitmap>(path, Bitmap::FileFormat::exr);
                }
                if (bitmap->buffer_size() != expected->buffer_size()
                    || std::memcmp(bitmap->data(), expected->data(), expected->buffer_size()) != 0)
                    failures++;
            }
        }
    );
    CHECK(failures == 0);
}

TEST_CASE("Bitmap_read_exr_file")
{
    const std::string data = read_file(exr_fixture("scanline-piz.exr"));
    MemoryStream memory(data.data(), data.size());
    const ref<Bitmap> expected = make_ref<Bitmap>(&memory, Bitmap::FileFormat::exr);
    // Reading leaves the stream at its end, independent of the order in which chunks were read.
    CHECK(memory.tell() == memory.size());

    SUBCASE("file_stream")
    {
        // Read-only file streams that start at the beginning of the file are read by OpenEXRCore from the path.
        FileStream stream(exr_fixture("scanline-piz.exr"), FileStream::Mode::read);
        check_equal(Bitmap(&stream, Bitmap::FileFormat::exr), *expected);
        CHECK(stream.tell() == stream.size());
    }
    SUBCASE("writable_file_stream")
    {
        // Writable file streams may hold data not yet written to the file, so they are read through the stream.
        const std::filesystem::path path = testing::get_case_temp_directory() / "writable.exr";
        std::ofstream(path, std::ios::binary).close();
        FileStream stream(path, FileStream::Mode::read_write);
        stream.write(data.data(), data.size());
        stream.seek(0);
        check_equal(Bitmap(&stream, Bitmap::FileFormat::exr), *expected);
        CHECK(stream.tell() == stream.size());
    }
    SUBCASE("path")
    {
        // Files are read by OpenEXRCore from a UTF-8 path.
        const std::filesystem::path path = testing::get_case_temp_directory() / u8"\u00e9t\u00e9_\u65e5\u672c.exr";
        std::filesystem::copy_file(exr_fixture("scanline-piz.exr"), path);
        check_equal(Bitmap(path), *expected);
    }
    SUBCASE("stream_offset")
    {
        // Files that do not start at the beginning of the stream are read through the stream.
        const std::filesystem::path path = testing::get_case_temp_directory() / "offset.exr";
        const std::string prefix = "prefix--";
        const std::string suffix = "--suffix";
        {
            std::ofstream file(path, std::ios::binary);
            file.write(prefix.data(), std::streamsize(prefix.size()));
            file.write(data.data(), std::streamsize(data.size()));
            file.write(suffix.data(), std::streamsize(suffix.size()));
        }
        FileStream stream(path, FileStream::Mode::read);
        stream.seek(prefix.size());
        check_equal(Bitmap(&stream, Bitmap::FileFormat::exr), *expected);
#if SGL_HAS_OPENEXR
        // The stream is left at the end of the image data, so data following the image can be read.
        REQUIRE(stream.tell() == prefix.size() + data.size());
        std::string trailer(suffix.size(), '\0');
        stream.read(trailer.data(), trailer.size());
        CHECK(trailer == suffix);
#else
        // tinyexr reads the rest of the stream.
        CHECK(stream.tell() == stream.size());
#endif
    }
    SUBCASE("replaced_file")
    {
        // A file replaced after its stream was opened is still read from the stream. Replacing an open file fails on
        // Windows, where the subcase is skipped.
        const std::filesystem::path path = testing::get_case_temp_directory() / "replaced.exr";
        const std::filesystem::path replacement = testing::get_case_temp_directory() / "replacement.exr";
        std::filesystem::copy_file(exr_fixture("scanline-piz.exr"), path);
        std::filesystem::copy_file(exr_fixture("large-scanline.exr"), replacement);
        FileStream stream(path, FileStream::Mode::read);
        std::error_code ec;
        std::filesystem::rename(replacement, path, ec);
        if (ec) {
            MESSAGE("Skipped, cannot replace an open file: " << ec.message());
        } else {
            check_equal(Bitmap(&stream, Bitmap::FileFormat::exr), *expected);
        }
    }
}

TEST_CASE("Bitmap_read_exr_errors")
{
    // Truncated pixel data.
    const std::string data = read_file(exr_fixture("large-scanline.exr"));
    const std::string truncated = data.substr(0, data.size() / 2);
    MemoryStream stream(truncated.data(), truncated.size());
    CHECK_THROWS(Bitmap(&stream, Bitmap::FileFormat::exr));
}

TEST_SUITE_END();
