// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "float16.h"

#if SGL_X86_64
#if SGL_MSVC
#include <intrin.h>
#define SGL_F16C_TARGET
#else
#include <cpuid.h>
#define SGL_F16C_TARGET __attribute__((target("avx,f16c")))
#endif
#include <immintrin.h>
#endif

namespace sgl::math {

#if SGL_X86_64

namespace {

    /// Check for F16C support, including OS support for saving AVX (YMM) state,
    /// which is required for the VEX-encoded conversion instructions.
    bool cpu_has_f16c()
    {
        constexpr uint32_t osxsave_bit = 1u << 27;
        constexpr uint32_t avx_bit = 1u << 28;
        constexpr uint32_t f16c_bit = 1u << 29;
        constexpr uint32_t required = osxsave_bit | avx_bit | f16c_bit;
#if SGL_MSVC
        int info[4] = {0};
        __cpuid(info, 1);
        const uint32_t ecx = static_cast<uint32_t>(info[2]);
#else
        unsigned int eax, ebx, ecx, edx;
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx))
            return false;
#endif
        if ((ecx & required) != required)
            return false;
        // XCR0 bits 1 (SSE state) and 2 (AVX state) must be enabled by the OS.
#if SGL_MSVC
        const uint64_t xcr0 = _xgetbv(0);
#else
        uint32_t xcr0_lo, xcr0_hi;
        __asm__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
        const uint64_t xcr0 = (uint64_t(xcr0_hi) << 32) | xcr0_lo;
#endif
        return (xcr0 & 0x6) == 0x6;
    }

    const bool s_has_f16c = cpu_has_f16c();

    SGL_F16C_TARGET void float32_to_float16_f16c(uint16_t* dst, const float* src, size_t count) noexcept
    {
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            __m256 v = _mm256_loadu_ps(src + i);
            __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
        }
        if (i < count) {
            alignas(32) float tmp_src[8] = {};
            alignas(16) uint16_t tmp_dst[8];
            const size_t rem = count - i;
            for (size_t j = 0; j < rem; ++j)
                tmp_src[j] = src[i + j];
            __m128i h = _mm256_cvtps_ph(_mm256_load_ps(tmp_src), _MM_FROUND_TO_NEAREST_INT);
            _mm_store_si128(reinterpret_cast<__m128i*>(tmp_dst), h);
            for (size_t j = 0; j < rem; ++j)
                dst[i + j] = tmp_dst[j];
        }
    }

    SGL_F16C_TARGET void float16_to_float32_f16c(float* dst, const uint16_t* src, size_t count) noexcept
    {
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
        }
        if (i < count) {
            alignas(16) uint16_t tmp_src[8] = {};
            alignas(32) float tmp_dst[8];
            const size_t rem = count - i;
            for (size_t j = 0; j < rem; ++j)
                tmp_src[j] = src[i + j];
            _mm256_store_ps(tmp_dst, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(tmp_src))));
            for (size_t j = 0; j < rem; ++j)
                dst[i + j] = tmp_dst[j];
        }
    }

} // namespace

#endif // SGL_X86_64

void float32_to_float16(uint16_t* dst, const float* src, size_t count) noexcept
{
#if SGL_X86_64
    if (s_has_f16c) {
        float32_to_float16_f16c(dst, src, count);
        return;
    }
#endif
    for (size_t i = 0; i < count; ++i)
        dst[i] = float32_to_float16(src[i]);
}

void float16_to_float32(float* dst, const uint16_t* src, size_t count) noexcept
{
#if SGL_X86_64
    if (s_has_f16c) {
        float16_to_float32_f16c(dst, src, count);
        return;
    }
#endif
    for (size_t i = 0; i < count; ++i)
        dst[i] = float16_to_float32(src[i]);
}

} // namespace sgl::math
