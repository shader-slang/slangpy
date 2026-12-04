// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "testing.h"
#include "sgl/core/thread.h"

#include <slang-rhi.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>

using namespace sgl;

namespace {

struct RecursiveTaskPayload {
    rhi::ITaskPool* pool;
    rhi::ITaskPool::TaskGroupHandle group;
    std::atomic<uint32_t>* execute_count;
    std::atomic<uint32_t>* delete_count;
    uint32_t depth;
};

struct BlockingDeletePayload {
    std::mutex mutex;
    std::condition_variable condition;
    bool callback_entered{false};
    bool allow_callback_return{false};
    bool deleter_entered{false};
    bool allow_deleter_return{false};
    bool wait_returned{false};
};

void execute_blocking_delete_task(void* data)
{
    auto* payload = static_cast<BlockingDeletePayload*>(data);
    std::unique_lock lock(payload->mutex);
    payload->callback_entered = true;
    payload->condition.notify_all();
    payload->condition.wait(
        lock,
        [&]
        {
            return payload->allow_callback_return;
        }
    );
}

void delete_blocking_task_payload(void* data)
{
    auto* payload = static_cast<BlockingDeletePayload*>(data);
    std::unique_lock lock(payload->mutex);
    payload->deleter_entered = true;
    payload->condition.notify_all();
    payload->condition.wait(
        lock,
        [&]
        {
            return payload->allow_deleter_return;
        }
    );
}

void delete_recursive_task_payload(void* data)
{
    auto* payload = static_cast<RecursiveTaskPayload*>(data);
    payload->delete_count->fetch_add(1);
    delete payload;
}

void execute_recursive_task(void* data)
{
    auto* payload = static_cast<RecursiveTaskPayload*>(data);
    payload->execute_count->fetch_add(1);
    if (payload->depth == 0)
        return;

    for (uint32_t i = 0; i < 2; ++i) {
        auto* child = new RecursiveTaskPayload{
            payload->pool,
            payload->group,
            payload->execute_count,
            payload->delete_count,
            payload->depth - 1,
        };
        auto task
            = payload->pool->submitTask(execute_recursive_task, child, delete_recursive_task_payload, payload->group);
        payload->pool->releaseTask(task);
    }
}

} // namespace

TEST_SUITE_BEGIN("thread");

TEST_CASE("public task API executes tasks")
{
    std::atomic<bool> executed{false};
    thread::TaskHandle task = thread::do_async(
        [&executed]
        {
            executed.store(true);
        }
    );
    thread::task_wait_and_release(task);

    CHECK(executed.load());
}

TEST_CASE("task group waits for all tasks before rethrowing the first exception")
{
    using namespace std::chrono_literals;

    thread::TaskGroup group;
    auto first = group.do_async(
        []
        {
            throw std::runtime_error("first task failed");
        }
    );
    // Complete the first task before submitting the blocked task so this wait cannot execute it.
    CHECK_THROWS_WITH_AS(thread::task_wait(first), "first task failed", std::runtime_error);

    std::promise<void> release_second;
    auto gate = release_second.get_future();
    auto second = group.do_async(
        [&]
        {
            gate.wait();
            throw std::runtime_error("second task failed");
        }
    );
    // Keep a handle for cleanup even if the group incorrectly returns before the second task finishes.
    thread::task_retain(second);

    auto waiter = std::async(
        std::launch::async,
        [&]
        {
            group.wait();
        }
    );
    CHECK(waiter.wait_for(100ms) == std::future_status::timeout);
    release_second.set_value();
    CHECK_THROWS_WITH_AS(waiter.get(), "first task failed", std::runtime_error);
    CHECK(thread::task_query(second));
    CHECK_NOTHROW(group.wait());
    CHECK_THROWS_WITH_AS(thread::task_wait_and_release(second), "second task failed", std::runtime_error);
}

TEST_CASE("rhi task pool executes tasks and deletes payloads")
{
    struct Payload {
        std::atomic<uint32_t>* execute_count;
        std::atomic<uint32_t>* delete_count;
    };

    std::atomic<uint32_t> execute_count{0};
    std::atomic<uint32_t> delete_count{0};
    auto* payload = new Payload{&execute_count, &delete_count};

    rhi::ITaskPool* pool = thread::rhi_task_pool();
    auto task = pool->submitTask(
        [](void* data)
        {
            static_cast<Payload*>(data)->execute_count->fetch_add(1);
        },
        payload,
        [](void* data)
        {
            auto* payload = static_cast<Payload*>(data);
            payload->delete_count->fetch_add(1);
            delete payload;
        }
    );
    pool->waitAndReleaseTask(task);

    CHECK(execute_count.load() == 1);
    CHECK(delete_count.load() == 1);
}

TEST_CASE("rhi task wait includes payload deletion")
{
    using namespace std::chrono_literals;

    BlockingDeletePayload payload;
    rhi::ITaskPool* pool = thread::rhi_task_pool();
    auto task = pool->submitTask(execute_blocking_delete_task, &payload, delete_blocking_task_payload);

    {
        std::unique_lock lock(payload.mutex);
        payload.condition.wait(
            lock,
            [&]
            {
                return payload.callback_entered;
            }
        );
    }

    std::thread waiter(
        [&]
        {
            pool->waitAndReleaseTask(task);
            std::lock_guard lock(payload.mutex);
            payload.wait_returned = true;
            payload.condition.notify_all();
        }
    );

    {
        std::unique_lock lock(payload.mutex);
        payload.allow_callback_return = true;
        payload.condition.notify_all();
        payload.condition.wait(
            lock,
            [&]
            {
                return payload.deleter_entered;
            }
        );
        CHECK_FALSE(payload.condition.wait_for(
            lock,
            100ms,
            [&]
            {
                return payload.wait_returned;
            }
        ));
        payload.allow_deleter_return = true;
        payload.condition.notify_all();
    }

    waiter.join();
    CHECK(payload.wait_returned);
}

TEST_CASE("rhi task groups include tasks spawned by callbacks")
{
    std::atomic<uint32_t> execute_count{0};
    std::atomic<uint32_t> delete_count{0};
    rhi::ITaskPool* pool = thread::rhi_task_pool();
    auto group = pool->createTaskGroup();
    auto* root = new RecursiveTaskPayload{pool, group, &execute_count, &delete_count, 2};
    auto task = pool->submitTask(execute_recursive_task, root, delete_recursive_task_payload, group);
    pool->releaseTask(task);
    pool->waitAndReleaseTaskGroup(group);

    CHECK(execute_count.load() == 7);
    CHECK(delete_count.load() == 7);
}

TEST_CASE("background thread returns the result")
{
    std::thread::id caller_id = std::this_thread::get_id();
    thread::BackgroundThread<std::thread::id> background_thread(
        []()
        {
            return std::this_thread::get_id();
        }
    );
    CHECK(background_thread.get() != caller_id);
    // get() can be called again after the thread finished.
    CHECK(background_thread.get() != caller_id);
}

TEST_CASE("background thread rethrows the exception")
{
    thread::BackgroundThread<int> background_thread(
        []() -> int
        {
            throw std::runtime_error("background error");
        }
    );
    CHECK_THROWS_WITH_AS(background_thread.get(), "background error", std::runtime_error);
    CHECK_THROWS_AS(background_thread.get(), std::runtime_error);
}

TEST_CASE("background thread destructor waits for the function")
{
    std::atomic<bool> finished{false};
    {
        thread::BackgroundThread<int> background_thread(
            [&finished]()
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                finished = true;
                return 0;
            }
        );
    }
    CHECK(finished);
}

TEST_SUITE_END();
