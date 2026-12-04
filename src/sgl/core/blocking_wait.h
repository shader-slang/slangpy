// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "sgl/core/macros.h"

#include <memory>
#include <type_traits>

namespace sgl {

/// Hook called around operations that block until another thread makes progress.
/// The hook must call `wait(user)` exactly once.
/// The Python extension uses this to release the GIL while blocking, as the thread being waited on may need it
/// (for example to log through a Python logger output).
using BlockingWaitHook = void (*)(void (*wait)(void* user), void* user);

/// Set the hook called around blocking waits (nullptr to remove it).
SGL_API void set_blocking_wait_hook(BlockingWaitHook hook);

/// Run a blocking wait through the blocking wait hook, if one is set.
SGL_API void run_blocking_wait(void (*wait)(void* user), void* user);

/// Run a blocking wait given as a callable through the blocking wait hook, if one is set.
template<typename Func>
void run_blocking_wait(Func&& func)
{
    using F = std::remove_reference_t<Func>;
    run_blocking_wait(
        [](void* user)
        {
            (*static_cast<F*>(user))();
        },
        const_cast<void*>(static_cast<const void*>(std::addressof(func)))
    );
}

} // namespace sgl
