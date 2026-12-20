/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "tensorrt_llm/runtime/workerPool.h"
#include "tensorrt_llm/common/optionalGilRelease.h"

#include <atomic>
#include <chrono>
#include <future>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>

namespace tensorrt_llm::runtime
{

TEST(WorkerPool, basic)
{
    WorkerPool pool(2);

    auto fn = []() { return 12345; };
    auto resultFuture = pool.enqueue(fn);

    auto fn2 = []() { return 12.345f; };
    auto f2 = pool.enqueue(fn2);

    auto fn3 = []() { return 40.78f; };
    auto f3 = pool.enqueue(fn3);

    auto r1 = resultFuture.get();
    auto r2 = f2.get();
    auto r3 = f3.get();

    EXPECT_EQ(12345, r1);
    EXPECT_FLOAT_EQ(12.345f, r2);
    EXPECT_FLOAT_EQ(40.78f, r3);
}

TEST(WorkerPool, voidReturn)
{
    WorkerPool pool(2);

    int32_t returnVal1 = 0;
    int32_t returnVal2 = 0;
    int32_t returnVal3 = 0;

    auto fn1 = [&returnVal1]() { returnVal1 = 10001; };
    auto f1 = pool.enqueue(fn1);

    auto fn2 = [&returnVal2]() { returnVal2 = 10002; };
    auto f2 = pool.enqueue(fn2);

    auto fn3 = [&returnVal3]() { returnVal3 = 10003; };
    auto f3 = pool.enqueue(fn3);

    f1.get();
    f2.get();
    f3.get();

    EXPECT_EQ(returnVal1, 10001);
    EXPECT_EQ(returnVal2, 10002);
    EXPECT_EQ(returnVal3, 10003);
}

namespace
{
struct TaskDestructionGate
{
    std::promise<void> started;
    std::future<void> startedFuture{started.get_future()};
    std::promise<void> proceed;
    std::future<void> proceedFuture{proceed.get_future()};
    std::atomic<bool> released{false};
    std::atomic<bool> destroyed{false};

    void release()
    {
        if (!released.exchange(true, std::memory_order_acq_rel))
        {
            proceed.set_value();
        }
    }
};

struct ScopedGateRelease
{
    std::shared_ptr<TaskDestructionGate> gate;

    ~ScopedGateRelease()
    {
        if (gate != nullptr)
        {
            gate->release();
        }
    }
};

std::shared_ptr<void> makeGatedDestroyGuard(std::shared_ptr<TaskDestructionGate> gate)
{
    return std::shared_ptr<void>(nullptr,
        [gate = std::move(gate)](void*)
        {
            gate->started.set_value();
            gate->proceedFuture.wait_for(std::chrono::seconds(5));
            gate->destroyed.store(true, std::memory_order_release);
        });
}

template <typename T>
void verifyDestroyedBeforeReady(std::future<T>& future, std::shared_ptr<TaskDestructionGate> const& gate)
{
    ASSERT_EQ(gate->startedFuture.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(future.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
    gate->release();
    ASSERT_EQ(future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
}

struct MockGilState
{
    std::mutex mutex;
    std::atomic<std::thread::id> owner{};
    std::atomic<int> releaseCount{0};
    std::atomic<int> restoreCount{0};
};

MockGilState* sMockGilState = nullptr;

void* mockReleaseGil() noexcept
{
    auto* state = sMockGilState;
    if (state == nullptr || state->owner.load(std::memory_order_acquire) != std::this_thread::get_id())
    {
        return nullptr;
    }
    state->releaseCount.fetch_add(1, std::memory_order_relaxed);
    state->owner.store(std::thread::id{}, std::memory_order_release);
    state->mutex.unlock();
    return state;
}

void mockRestoreGil(void* token) noexcept
{
    auto* state = static_cast<MockGilState*>(token);
    state->mutex.lock();
    state->owner.store(std::this_thread::get_id(), std::memory_order_release);
    state->restoreCount.fetch_add(1, std::memory_order_relaxed);
}

constexpr common::GilHooks kMockGilHooks{&mockReleaseGil, &mockRestoreGil};

class ScopedMockGilHooks
{
public:
    explicit ScopedMockGilHooks(MockGilState& state)
        : mPreviousHooks(common::gilHooks())
    {
        sMockGilState = &state;
        common::setGilHooks(&kMockGilHooks);
    }

    ~ScopedMockGilHooks()
    {
        common::setGilHooks(mPreviousHooks);
        sMockGilState = nullptr;
    }

    ScopedMockGilHooks(ScopedMockGilHooks const&) = delete;
    ScopedMockGilHooks& operator=(ScopedMockGilHooks const&) = delete;

private:
    common::GilHooks const* mPreviousHooks;
};

class ScopedMockGilLock
{
public:
    explicit ScopedMockGilLock(MockGilState& state)
        : mState(state)
    {
        mState.mutex.lock();
        mState.owner.store(std::this_thread::get_id(), std::memory_order_release);
    }

    ~ScopedMockGilLock()
    {
        mState.owner.store(std::thread::id{}, std::memory_order_release);
        mState.mutex.unlock();
    }

    ScopedMockGilLock(ScopedMockGilLock const&) = delete;
    ScopedMockGilLock& operator=(ScopedMockGilLock const&) = delete;

private:
    MockGilState& mState;
};
} // namespace

TEST(WorkerPool, destroysTaskBeforeFutureBecomesReady)
{
    int target = 7;
    WorkerPool pool(1);

    {
        auto gate = std::make_shared<TaskDestructionGate>();
        ScopedGateRelease const releaseGuard{gate};
        auto future = pool.enqueue([guard = makeGatedDestroyGuard(gate)]() {});
        ASSERT_NO_FATAL_FAILURE(verifyDestroyedBeforeReady(future, gate));
        future.get();
        EXPECT_TRUE(gate->destroyed.load(std::memory_order_acquire));
    }

    {
        auto gate = std::make_shared<TaskDestructionGate>();
        ScopedGateRelease const releaseGuard{gate};
        auto future = pool.enqueue([guard = makeGatedDestroyGuard(gate)]() { return std::make_unique<int>(42); });
        ASSERT_NO_FATAL_FAILURE(verifyDestroyedBeforeReady(future, gate));
        auto valueResult = future.get();
        ASSERT_NE(valueResult, nullptr);
        EXPECT_EQ(*valueResult, 42);
        EXPECT_TRUE(gate->destroyed.load(std::memory_order_acquire));
    }

    {
        auto gate = std::make_shared<TaskDestructionGate>();
        ScopedGateRelease const releaseGuard{gate};
        auto future = pool.enqueue([guard = makeGatedDestroyGuard(gate), &target]() -> int& { return target; });
        ASSERT_NO_FATAL_FAILURE(verifyDestroyedBeforeReady(future, gate));
        int& refResult = future.get();
        EXPECT_EQ(&refResult, &target);
        EXPECT_TRUE(gate->destroyed.load(std::memory_order_acquire));
    }

    {
        auto gate = std::make_shared<TaskDestructionGate>();
        ScopedGateRelease const releaseGuard{gate};
        auto future = pool.enqueue(
            [guard = makeGatedDestroyGuard(gate)]() { throw std::runtime_error("intentional test failure"); });
        ASSERT_NO_FATAL_FAILURE(verifyDestroyedBeforeReady(future, gate));
        EXPECT_THROW(future.get(), std::runtime_error);
        EXPECT_TRUE(gate->destroyed.load(std::memory_order_acquire));
    }
}

TEST(WorkerPool, destructorReleasesGilBeforeJoiningWorkers)
{
    MockGilState gilState;
    ScopedMockGilHooks const hooksGuard(gilState);

    std::atomic<bool> workerAcquiredGil{false};
    std::promise<void> taskStarted;
    auto taskStartedFuture = taskStarted.get_future();

    {
        ScopedMockGilLock const gilLock(gilState);
        std::optional<WorkerPool> pool(std::in_place, 1);

        pool->enqueue(
            [&gilState, &workerAcquiredGil, &taskStarted]()
            {
                taskStarted.set_value();
                // Simulate a worker destroying a Python-backed object that requires the GIL.
                std::lock_guard<std::mutex> workerGilLock(gilState.mutex);
                gilState.owner.store(std::this_thread::get_id(), std::memory_order_release);
                workerAcquiredGil.store(true, std::memory_order_release);
                gilState.owner.store(std::thread::id{}, std::memory_order_release);
            });

        ASSERT_EQ(taskStartedFuture.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        pool.reset();

        EXPECT_TRUE(workerAcquiredGil.load(std::memory_order_acquire));
        EXPECT_EQ(gilState.owner.load(std::memory_order_acquire), std::this_thread::get_id());
        EXPECT_EQ(gilState.releaseCount.load(std::memory_order_relaxed), 1);
        EXPECT_EQ(gilState.restoreCount.load(std::memory_order_relaxed), 1);
    }

    {
        WorkerPool poolWithoutGil(1);
    }
    EXPECT_EQ(gilState.releaseCount.load(std::memory_order_relaxed), 1);
    EXPECT_EQ(gilState.restoreCount.load(std::memory_order_relaxed), 1);
}

class WorkerPoolTest : public ::testing::TestWithParam<std::tuple<int, int>>
{
protected:
    void SetUp() override
    {
        mNumTasks = std::get<0>(GetParam());
        mNumWorkers = std::get<1>(GetParam());
        pool = std::make_unique<WorkerPool>(mNumWorkers);
    }

    int mNumTasks;
    int mNumWorkers;
    std::unique_ptr<WorkerPool> pool;
};

TEST_P(WorkerPoolTest, ScheduleTasks)
{
    std::vector<std::future<void>> futures;
    std::random_device randomDevice;
    std::mt19937 generator(randomDevice());
    std::uniform_int_distribution<> distribution(1, 5);

    for (int i = 0; i < mNumTasks; ++i)
    {
        futures.push_back(
            pool->enqueue([&]() { std::this_thread::sleep_for(std::chrono::milliseconds(distribution(generator))); }));
    }

    for (auto& f : futures)
    {
        f.get();
    }

    // This is a smoke test to try and catch threading and synchronization issues by stress testing. No assertion.
}

INSTANTIATE_TEST_SUITE_P(WorkerPoolTests, WorkerPoolTest,
    ::testing::Combine(::testing::Values(1, 2, 4, 8, 16, 32, 64, 128), // Range for number of tasks
        ::testing::Values(1, 2, 4, 8, 16, 32, 64, 128)                 // Range for number of workers
        ));

} // namespace tensorrt_llm::runtime
