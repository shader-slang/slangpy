// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "blocking_wait.h"

#include <atomic>

namespace sgl {

namespace {
    std::atomic<BlockingWaitHook> s_blocking_wait_hook{nullptr};
} // namespace

void set_blocking_wait_hook(BlockingWaitHook hook)
{
    s_blocking_wait_hook.store(hook, std::memory_order_release);
}

void run_blocking_wait(void (*wait)(void* user), void* user)
{
    BlockingWaitHook hook = s_blocking_wait_hook.load(std::memory_order_acquire);
    if (hook)
        hook(wait, user);
    else
        wait(user);
}

} // namespace sgl
