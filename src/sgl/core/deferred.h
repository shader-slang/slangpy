// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "sgl/core/macros.h"

#include <utility>

namespace sgl {

/// Runs a callback when it goes out of scope, on normal exit as well as during stack unwinding.
/// The destructor is noexcept, so the callback must not throw; an escaping exception calls std::terminate.
/// Use the `SGL_DEFERRED` macro instead of creating instances directly.
template<typename Callback>
class Deferred {
public:
    explicit Deferred(Callback&& callback)
        : m_callback(std::forward<Callback>(callback))
    {
    }

    ~Deferred() noexcept { m_callback(); }

    // A copied or moved instance would run the callback twice.
    Deferred(const Deferred&) = delete;
    Deferred(Deferred&&) = delete;
    Deferred& operator=(const Deferred&) = delete;
    Deferred& operator=(Deferred&&) = delete;

private:
    Callback m_callback;
};

/// Run a block of code when the current scope exits. Variables are captured by reference.
/// Example: `SGL_DEFERRED(if (handle) close(handle););`
#define SGL_DEFERRED(block)                                                                                            \
    ::sgl::Deferred SGL_CONCAT_STRINGS(_sgl_deferred_, __COUNTER__)(                                                   \
        [&]()                                                                                                          \
        {                                                                                                              \
            block                                                                                                      \
        }                                                                                                              \
    )

} // namespace sgl
