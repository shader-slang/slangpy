// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "sgl/core/macros.h"

SGL_DIAGNOSTIC_PUSH
SGL_DISABLE_MSVC_WARNING(4061 4459)
#include <fmt/format.h>
#include <fmt/ranges.h>
SGL_DIAGNOSTIC_POP

#include <filesystem>
#include <optional>

template<>
struct fmt::formatter<std::filesystem::path> : formatter<std::string_view> {
    template<typename FormatContext>
    auto format(const std::filesystem::path& p, FormatContext& ctx) const
    {
#if SGL_WINDOWS
        // Format as UTF-8. path::string() throws for characters outside the ANSI code page.
        const std::u8string str = p.u8string();
        return formatter<std::string_view>::format(
            std::string_view(reinterpret_cast<const char*>(str.data()), str.size()),
            ctx
        );
#else
        // Paths are stored as UTF-8 strings.
        return formatter<std::string_view>::format(p.native(), ctx);
#endif
    }
};

template<typename T>
struct fmt::formatter<std::optional<T>> : formatter<T> {
    template<typename FormatContext>
    auto format(const std::optional<T>& opt, FormatContext& ctx) const
    {
        if (opt) {
            formatter<T>::format(*opt, ctx);
            return ctx.out();
        }
        return fmt::format_to(ctx.out(), "nullopt");
    }
};
