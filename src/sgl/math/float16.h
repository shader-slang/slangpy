// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "sgl/core/macros.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>

namespace sgl::math {

// Conversions between float32 and float16 (IEEE 754 binary16).
//
// All conversion paths (scalar, bulk, hardware and software) produce bit-identical results:
// - float32 -> float16 rounds to nearest even. Overflow produces infinity.
// - float16 denormals are fully supported in both directions.
// - NaNs are quieted and their payload is preserved (truncated to the upper bits when narrowing), matching the
//   behavior of x86 F16C (VCVTPS2PH/VCVTPH2PS) and ARMv8 FCVT.
// These guarantees assume the default floating-point environment (round to nearest, exceptions masked,
// ARM64 default-NaN mode off). sgl never changes it.

/// Portable float32 -> float16 conversion (round to nearest even). Prefer float32_to_float16().
/// Based on "float_to_half_fast3_rtne" by Fabian Giesen (public domain).
[[nodiscard]] inline uint16_t float32_to_float16_soft(float value) noexcept
{
    constexpr uint32_t f32_infinity = 255u << 23;
    constexpr uint32_t f16_max = (127u + 16u) << 23;                           // 2^16: first value rounding to infinity
    constexpr uint32_t f16_min_normal = 113u << 23;                            // 2^-14: smallest float16 normal
    constexpr uint32_t denorm_magic = ((127u - 15u) + (23u - 10u) + 1u) << 23; // 0.5f

    uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = bits & 0x80000000u;
    bits ^= sign;

    uint32_t result;
    if (bits >= f16_max) {
        // Infinity, NaN (quiet it and keep the upper payload bits), or overflow to infinity.
        result = bits > f32_infinity ? (0x7e00u | ((bits >> 13) & 0x3ffu)) : 0x7c00u;
    } else if (bits < f16_min_normal) {
        // Denormal or zero result. Adding 0.5 aligns the 10 mantissa bits at the bottom of the float and
        // performs the round to nearest even in the floating-point adder.
        const float f = std::bit_cast<float>(bits) + std::bit_cast<float>(denorm_magic);
        result = std::bit_cast<uint32_t>(f) - denorm_magic;
    } else {
        // Normal result. Rebias the exponent and round to nearest even. A mantissa carry correctly
        // propagates into the exponent (and up to infinity).
        const uint32_t mant_odd = (bits >> 13) & 1u;
        bits += ((15u - 127u) << 23) + 0xfffu + mant_odd;
        result = bits >> 13;
    }
    return static_cast<uint16_t>(result | (sign >> 16));
}

/// Portable float16 -> float32 conversion (exact). Prefer float16_to_float32().
/// Based on "half_to_float" by Fabian Giesen (public domain).
[[nodiscard]] inline float float16_to_float32_soft(uint16_t value) noexcept
{
    constexpr uint32_t shifted_exp = 0x7c00u << 13;
    constexpr uint32_t magic = 113u << 23; // 2^-14

    uint32_t bits = (uint32_t(value) & 0x7fffu) << 13; // exponent and mantissa
    const uint32_t exp = bits & shifted_exp;
    bits += (127u - 15u) << 23; // rebias exponent

    if (exp == shifted_exp) {
        // Infinity or NaN: extra exponent adjust, and quiet NaNs.
        bits += (128u - 16u) << 23;
        if (bits & 0x7fffffu)
            bits |= 0x400000u;
    } else if (exp == 0) {
        // Zero or denormal: renormalize via floating-point subtraction (exact).
        bits += 1u << 23;
        bits = std::bit_cast<uint32_t>(std::bit_cast<float>(bits) - std::bit_cast<float>(magic));
    }

    bits |= (uint32_t(value) & 0x8000u) << 16; // sign
    return std::bit_cast<float>(bits);
}

// On x86-64 the scalar conversions intentionally use the software path. F16C requires runtime CPU
// dispatch (it is not part of the x86-64 baseline), which only pays off for the bulk conversions below.
#if SGL_ARM64 && !SGL_MSVC
#define SGL_FLOAT16_NATIVE 1
#else
#define SGL_FLOAT16_NATIVE 0
#endif

/// Convert a float32 value to float16 bits (round to nearest even).
[[nodiscard]] inline uint16_t float32_to_float16(float value) noexcept
{
#if SGL_FLOAT16_NATIVE
    // ARMv8 has native half-precision conversion (FCVT).
    return std::bit_cast<uint16_t>(static_cast<__fp16>(value));
#else
    return float32_to_float16_soft(value);
#endif
}

/// Convert float16 bits to a float32 value (exact).
[[nodiscard]] inline float float16_to_float32(uint16_t value) noexcept
{
#if SGL_FLOAT16_NATIVE
    return static_cast<float>(std::bit_cast<__fp16>(value));
#else
    return float16_to_float32_soft(value);
#endif
}

/// Convert an array of float32 values to float16 bits (round to nearest even).
/// Uses F16C on x86-64 when supported by the CPU.
/// @param dst Destination array of float16 bits.
/// @param src Source array of float32 values. Must not overlap with @p dst.
/// @param count Number of values to convert.
SGL_API void float32_to_float16(uint16_t* dst, const float* src, size_t count) noexcept;

/// Convert an array of float16 bits to float32 values (exact).
/// Uses F16C on x86-64 when supported by the CPU.
/// @param dst Destination array of float32 values.
/// @param src Source array of float16 bits. Must not overlap with @p dst.
/// @param count Number of values to convert.
SGL_API void float16_to_float32(float* dst, const uint16_t* src, size_t count) noexcept;

struct float16_t {
    float16_t() = default;

    float16_t(uint32_t sign, uint32_t exponent, uint32_t fraction)
        : m_bits((sign & 0x01) << 15 | (exponent & 0x1f) << 10 | (fraction & 0x03ff))
    {
    }

    explicit float16_t(float value)
        : m_bits(float32_to_float16(value))
    {
    }

    template<typename T>
    explicit float16_t(T value)
        : m_bits(float32_to_float16(static_cast<float>(value)))
    {
    }

    operator float() const { return float16_to_float32(m_bits); }

    static constexpr float16_t fromBits(uint16_t bits) { return float16_t(bits, FromBits); }
    uint16_t toBits() const { return m_bits; }

    bool operator==(const float16_t other) const { return m_bits == other.m_bits; }
    bool operator!=(const float16_t other) const { return m_bits != other.m_bits; }
    bool operator<(const float16_t other) const { return static_cast<float>(*this) < static_cast<float>(other); }
    bool operator<=(const float16_t other) const { return static_cast<float>(*this) <= static_cast<float>(other); }
    bool operator>(const float16_t other) const { return static_cast<float>(*this) > static_cast<float>(other); }
    bool operator>=(const float16_t other) const { return static_cast<float>(*this) >= static_cast<float>(other); }

    float16_t operator+() const { return *this; }
    float16_t operator-() const { return fromBits(m_bits ^ 0x8000); }

    // TODO: Implement math operators in native fp16 precision. For now using fp32.
    float16_t operator+(const float16_t other) const
    {
        return float16_t(static_cast<float>(*this) + static_cast<float>(other));
    }
    float16_t operator-(const float16_t other) const
    {
        return float16_t(static_cast<float>(*this) - static_cast<float>(other));
    }
    float16_t operator*(const float16_t other) const
    {
        return float16_t(static_cast<float>(*this) * static_cast<float>(other));
    }
    float16_t operator/(const float16_t other) const
    {
        return float16_t(static_cast<float>(*this) / static_cast<float>(other));
    }

    float16_t operator+=(const float16_t other) { return *this = *this + other; }
    float16_t operator-=(const float16_t other) { return *this = *this - other; }
    float16_t operator*=(const float16_t other) { return *this = *this * other; }
    float16_t operator/=(const float16_t other) { return *this = *this / other; }

    constexpr bool isfinite() const noexcept { return exponent() < 31; }
    constexpr bool isinf() const noexcept { return exponent() == 31 && mantissa() == 0; }
    constexpr bool isnan() const noexcept { return exponent() == 31 && mantissa() != 0; }

    constexpr bool is_normalized() const noexcept { return exponent() > 0 && exponent() < 31; }
    constexpr bool is_denormalized() const noexcept { return exponent() == 0 && mantissa() != 0; }

private:
    enum Tag { FromBits };

    constexpr float16_t(uint16_t bits, Tag)
        : m_bits(bits)
    {
    }

    constexpr uint16_t mantissa() const noexcept { return m_bits & 0x3ff; }
    constexpr uint16_t exponent() const noexcept { return (m_bits >> 10) & 0x001f; }

    uint16_t m_bits;
};

SGL_DIAGNOSTIC_PUSH
// disable warning about literal suffixes not starting with an underscore
SGL_DISABLE_MSVC_WARNING(4455)
SGL_DISABLE_CLANG_WARNING("-Wuser-defined-literals")
SGL_DISABLE_GCC_WARNING("-Wliteral-suffix")

/// h suffix for "half float" literals.
inline float16_t operator""h(long double value)
{
    return float16_t(static_cast<float>(value));
}

SGL_DIAGNOSTIC_POP

} // namespace sgl::math

namespace std {

template<>
class numeric_limits<sgl::math::float16_t> {
public:
    static constexpr bool is_specialized = true;
    static constexpr sgl::math::float16_t min() noexcept { return sgl::math::float16_t::fromBits(0x0200); }
    static constexpr sgl::math::float16_t max() noexcept { return sgl::math::float16_t::fromBits(0x7bff); }
    static constexpr sgl::math::float16_t lowest() noexcept { return sgl::math::float16_t::fromBits(0xfbff); }
    static constexpr int digits = 11;
    static constexpr int digits10 = 3;
    static constexpr bool is_signed = true;
    static constexpr bool is_integer = false;
    static constexpr bool is_exact = false;
    static constexpr int radix = 2;
    static constexpr sgl::math::float16_t epsilon() noexcept { return sgl::math::float16_t::fromBits(0x1200); }
    static constexpr sgl::math::float16_t round_error() noexcept { return sgl::math::float16_t::fromBits(0x3c00); }
    static constexpr int min_exponent = -13;
    static constexpr int min_exponent10 = -4;
    static constexpr int max_exponent = 16;
    static constexpr int max_exponent10 = 4;
    static constexpr bool has_infinity = true;
    static constexpr bool has_quiet_NaN = true;
    static constexpr bool has_signaling_NaN = true;
    static constexpr float_denorm_style has_denorm = denorm_absent;
    static constexpr bool has_denorm_loss = false;
    static constexpr sgl::math::float16_t infinity() noexcept { return sgl::math::float16_t::fromBits(0x7c00); }
    static constexpr sgl::math::float16_t quiet_NaN() noexcept { return sgl::math::float16_t::fromBits(0x7fff); }
    static constexpr sgl::math::float16_t signaling_NaN() noexcept { return sgl::math::float16_t::fromBits(0x7dff); }
    static constexpr sgl::math::float16_t denorm_min() noexcept { return sgl::math::float16_t::fromBits(0); }
    static constexpr bool is_iec559 = false;
    static constexpr bool is_bounded = false;
    static constexpr bool is_modulo = false;
    static constexpr bool traps = false;
    static constexpr bool tinyness_before = false;
    static constexpr float_round_style round_style = round_to_nearest;
};

// Add hash specializations
template<>
struct hash<sgl::math::float16_t> {
    size_t operator()(const sgl::math::float16_t& v) const noexcept
    {
        // Hash the bits
        return hash<uint16_t>()(v.toBits());
    }
};

} // namespace std
