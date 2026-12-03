// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "testing.h"
#include "sgl/math/float16.h"

#include <bit>
#include <cmath>
#include <limits>
#include <vector>

using namespace sgl;

namespace {

uint32_t f2u(float f)
{
    return std::bit_cast<uint32_t>(f);
}

float u2f(uint32_t u)
{
    return std::bit_cast<float>(u);
}

/// Simple reference float16 -> float32 conversion via ldexp.
float reference_float16_to_float32(uint16_t h)
{
    const uint32_t sign = h >> 15;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t mant = h & 0x3ff;
    float value;
    if (exp == 0)
        value = std::ldexp(float(mant), -24);
    else if (exp == 31)
        value = mant == 0 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
    else
        value = std::ldexp(float(mant | 0x400), int(exp) - 25);
    return sign ? -value : value;
}

/// Expected float32 bits for a float16 NaN: sign, all-ones exponent, quiet bit and payload.
uint32_t nan_bits(uint16_t h)
{
    return (uint32_t(h & 0x8000u) << 16) | 0x7fc00000u | (uint32_t(h & 0x3ffu) << 13);
}

} // namespace

TEST_SUITE_BEGIN("float16");

TEST_CASE("float32_to_float16")
{
    // Test cases from https://en.wikipedia.org/wiki/Half-precision_floating-point_format#Conversions
    CHECK_EQ(math::float32_to_float16(0.0f), 0x0000);
    CHECK_EQ(math::float32_to_float16(-0.0f), 0x8000);
    CHECK_EQ(math::float32_to_float16(1.0f), 0x3c00);
    CHECK_EQ(math::float32_to_float16(-1.0f), 0xbc00);
    CHECK_EQ(math::float32_to_float16(65504.0f), 0x7bff);
    CHECK_EQ(math::float32_to_float16(0.333251953125f), 0x3555);
    CHECK_EQ(math::float32_to_float16(std::ldexp(1.f, -14)), 0x0400);    // smallest normal
    CHECK_EQ(math::float32_to_float16(std::ldexp(1.f, -24)), 0x0001);    // smallest denormal
    CHECK_EQ(math::float32_to_float16(std::ldexp(1023.f, -24)), 0x03ff); // largest denormal
    CHECK_EQ(math::float32_to_float16(std::numeric_limits<float>::infinity()), 0x7c00);
    CHECK_EQ(math::float32_to_float16(-std::numeric_limits<float>::infinity()), 0xfc00);
}

TEST_CASE("float32_to_float16_rounding")
{
    // Round to nearest even on ties.
    CHECK_EQ(math::float32_to_float16(1.0f + std::ldexp(1.f, -11)), 0x3c00);     // tie -> even (down)
    CHECK_EQ(math::float32_to_float16(1.0f + 3 * std::ldexp(1.f, -11)), 0x3c02); // tie -> even (up)
    CHECK_EQ(math::float32_to_float16(std::nextafter(1.0f + std::ldexp(1.f, -11), 2.f)), 0x3c01);
    // Denormal ties.
    CHECK_EQ(math::float32_to_float16(std::ldexp(1.f, -25)), 0x0000); // tie -> even (zero)
    CHECK_EQ(math::float32_to_float16(std::ldexp(3.f, -25)), 0x0002); // tie -> even (up)
    CHECK_EQ(math::float32_to_float16(std::ldexp(5.f, -25)), 0x0002); // tie -> even (down)
    CHECK_EQ(math::float32_to_float16(std::nextafter(std::ldexp(1.f, -25), 1.f)), 0x0001);
    // Rounding from largest denormal up to smallest normal.
    CHECK_EQ(math::float32_to_float16(std::ldexp(2047.f, -25)), 0x0400);
    // Overflow.
    CHECK_EQ(math::float32_to_float16(65519.f), 0x7bff);
    CHECK_EQ(math::float32_to_float16(65520.f), 0x7c00); // tie rounds to even, which is infinity
    CHECK_EQ(math::float32_to_float16(-65520.f), 0xfc00);
    CHECK_EQ(math::float32_to_float16(1e10f), 0x7c00);
    CHECK_EQ(math::float32_to_float16(std::numeric_limits<float>::max()), 0x7c00);
    // Underflow.
    CHECK_EQ(math::float32_to_float16(1e-10f), 0x0000);
    CHECK_EQ(math::float32_to_float16(-1e-10f), 0x8000);
    CHECK_EQ(math::float32_to_float16(std::numeric_limits<float>::denorm_min()), 0x0000);
}

TEST_CASE("float32_to_float16_nan")
{
    // NaNs are quieted and keep sign and upper payload bits.
    CHECK_EQ(math::float32_to_float16(u2f(0x7fc00000)), 0x7e00);
    CHECK_EQ(math::float32_to_float16(u2f(0xffc00000)), 0xfe00);
    CHECK_EQ(math::float32_to_float16(u2f(0x7f800001)), 0x7e00); // signaling, payload lost in low bits
    CHECK_EQ(math::float32_to_float16(u2f(0x7fffe000)), 0x7fff);
    CHECK_EQ(math::float32_to_float16(u2f(0x7f802000)), 0x7e01);
}

TEST_CASE("float16_to_float32")
{
    // Test cases from https://en.wikipedia.org/wiki/Half-precision_floating-point_format#Conversions
    CHECK_EQ(math::float16_to_float32(0x0000), 0.0f);
    CHECK_EQ(math::float16_to_float32(0x8000), -0.0f);
    CHECK_EQ(math::float16_to_float32(0x3c00), 1.0f);
    CHECK_EQ(math::float16_to_float32(0xbc00), -1.0f);
    CHECK_EQ(math::float16_to_float32(0x7bff), 65504.0f);
    CHECK_EQ(math::float16_to_float32(0x0001), std::ldexp(1.f, -24));
    CHECK_EQ(math::float16_to_float32(0x03ff), std::ldexp(1023.f, -24));
    CHECK_EQ(math::float16_to_float32(0x7c00), std::numeric_limits<float>::infinity());
    CHECK_EQ(math::float16_to_float32(0xfc00), -std::numeric_limits<float>::infinity());
    CHECK(std::signbit(math::float16_to_float32(0x8000)));
    // NaNs are quieted and keep sign and payload.
    CHECK_EQ(f2u(math::float16_to_float32(0x7e00)), 0x7fc00000u);
    CHECK_EQ(f2u(math::float16_to_float32(0xfe00)), 0xffc00000u);
    CHECK_EQ(f2u(math::float16_to_float32(0x7c01)), 0x7fc02000u);
    CHECK_EQ(f2u(math::float16_to_float32(0x7dff)), 0x7fffe000u);
}

TEST_CASE("float16_to_float32_exhaustive")
{
    std::vector<uint16_t> all(65536);
    for (uint32_t i = 0; i < 65536; ++i)
        all[i] = uint16_t(i);
    std::vector<float> bulk(65536);
    math::float16_to_float32(bulk.data(), all.data(), all.size());

    size_t mismatches = 0;
    for (uint32_t i = 0; i < 65536; ++i) {
        const uint16_t h = uint16_t(i);
        const float scalar = math::float16_to_float32(h);
        const float soft = math::float16_to_float32_soft(h);
        const float ref = reference_float16_to_float32(h);
        bool ok = f2u(scalar) == f2u(soft) && f2u(scalar) == f2u(bulk[i]);
        if (std::isnan(ref))
            ok = ok && f2u(scalar) == nan_bits(h);
        else
            ok = ok && f2u(scalar) == f2u(ref);
        // Round trip is exact for non-NaN values.
        if (!std::isnan(ref))
            ok = ok && math::float32_to_float16(scalar) == h;
        mismatches += ok ? 0 : 1;
    }
    CHECK_EQ(mismatches, 0);
}

TEST_CASE("float32_to_float16_consistency")
{
    // Compare scalar, software and bulk conversions on a strided sweep over all float32 bit patterns.
    constexpr uint32_t stride = 4093; // prime, hits all low bit patterns
    std::vector<float> src;
    src.reserve((1ull << 32) / stride + 1);
    for (uint64_t u = 0; u < (1ull << 32); u += stride)
        src.push_back(u2f(uint32_t(u)));
    // Add all ties and their neighbors around every float16 value.
    for (uint32_t h = 0; h < 0x7c00; ++h) {
        const float lo = math::float16_to_float32(uint16_t(h));
        const float hi = h == 0x7bff ? 65536.f : math::float16_to_float32(uint16_t(h + 1));
        const float mid = (lo + hi) * 0.5f;
        for (float sign : {1.f, -1.f}) {
            src.push_back(sign * mid);
            src.push_back(sign * std::nextafter(mid, 0.f));
            src.push_back(sign * std::nextafter(mid, 1e30f));
        }
    }

    // Use odd sizes and offsets to exercise the bulk tail handling.
    std::vector<uint16_t> bulk(src.size());
    math::float32_to_float16(bulk.data(), src.data(), src.size() - 3);
    math::float32_to_float16(bulk.data() + src.size() - 3, src.data() + src.size() - 3, 3);

    size_t mismatches = 0;
    for (size_t i = 0; i < src.size(); ++i) {
        const uint16_t scalar = math::float32_to_float16(src[i]);
        const uint16_t soft = math::float32_to_float16_soft(src[i]);
        // All paths must be bit-identical, including NaN quieting and payload.
        mismatches += (scalar == soft && scalar == bulk[i]) ? 0 : 1;
    }
    CHECK_EQ(mismatches, 0);
}

TEST_CASE("bulk_empty_and_small")
{
    math::float32_to_float16(nullptr, nullptr, 0);
    math::float16_to_float32(nullptr, nullptr, 0);
    for (size_t n = 1; n <= 17; ++n) {
        std::vector<float> src(n), back(n);
        std::vector<uint16_t> half(n);
        for (size_t i = 0; i < n; ++i)
            src[i] = float(i) * 0.25f - 1.f;
        math::float32_to_float16(half.data(), src.data(), n);
        math::float16_to_float32(back.data(), half.data(), n);
        for (size_t i = 0; i < n; ++i)
            CHECK_EQ(back[i], src[i]);
    }
}

TEST_CASE("float16_t")
{
    using math::float16_t;
    CHECK_EQ(float(float16_t(1.5f)), 1.5f);
    CHECK_EQ(float(float16_t(1.5f) + float16_t(2.25f)), 3.75f);
    CHECK_EQ(float(-float16_t(2.f)), -2.f);
    CHECK(float16_t(1.f) < float16_t(2.f));
    CHECK(float16_t(1e10f).isinf());
    CHECK(float16_t(std::numeric_limits<float>::quiet_NaN()).isnan());
}

TEST_SUITE_END();
