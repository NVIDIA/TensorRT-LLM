/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kv_cache_manager_v2/storage/remoteIoPool.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/utils/funcGuard.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/logger.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <string>
#include <unordered_map>
#include <utility>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{

using SteadyClock = std::chrono::steady_clock;

thread_local BackgroundRemoteWrites* tBackgroundRemoteWrites = nullptr;
thread_local bool tInjectCallbackError = false;
thread_local bool tInRemoteIoHelperThread = false;
std::atomic<bool> gForceHostWaitFallbackForTesting{false};

struct ScopedHelperThreadGuard
{
    bool prev;

    ScopedHelperThreadGuard() noexcept
        : prev(tInRemoteIoHelperThread)
    {
        tInRemoteIoHelperThread = true;
    }

    ~ScopedHelperThreadGuard() noexcept
    {
        tInRemoteIoHelperThread = prev;
    }
};

// Ring of device-mapped pinned 64-bit completion words used with cuStreamWaitValue64, mirroring DiskIoPool's
// CompletionFlags in utils/copyUtils.cpp so the GPU stream waits for host-concluded RDMA without blocking the caller.
constexpr size_t kNumCompletionFlags = 4096;
constexpr auto kWriteAgingThreshold = std::chrono::milliseconds(20);

struct ContextWaitInfo
{
    CUdeviceptr dev{0};
    bool canStreamWait{false};
};

struct RemoteCompletionFlags
{
    uint64_t* host{nullptr};
    std::atomic<uint64_t> nextTicket{1};
    std::mutex ctxMutex;
    std::unordered_map<unsigned long long, ContextWaitInfo> ctxCache;
};

static_assert(std::atomic_ref<uint64_t>::is_always_lock_free && sizeof(uint64_t) == 8,
    "host stores must land on the 8-byte word that cuStreamWaitValue64 polls");

std::atomic_ref<uint64_t> flagWord(RemoteCompletionFlags const& flags, uint64_t ticket) noexcept
{
    return std::atomic_ref<uint64_t>(flags.host[ticket % kNumCompletionFlags]);
}

RemoteCompletionFlags& getRemoteCompletionFlags()
{
    // A throwing initializer lets the next manager retry. The ring outlives all streams and managers.
    static auto* const sFlags = []()
    {
        auto flags = std::make_unique<RemoteCompletionFlags>();
        void* raw = nullptr;
        cuCheck(cuMemHostAlloc(
            &raw, kNumCompletionFlags * sizeof(uint64_t), CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP));
        flags->host = static_cast<uint64_t*>(raw);
        std::fill_n(flags->host, kNumCompletionFlags, uint64_t{0});
        return flags.release();
    }();
    return *sFlags;
}

ContextWaitInfo queryContextWaitInfo(RemoteCompletionFlags const& flags, CUcontext targetCtx) noexcept
{
    ContextWaitInfo info{};
    CUcontext curCtx = nullptr;
    bool pushed = false;
    if (cuCtxGetCurrent(&curCtx) == CUDA_SUCCESS && curCtx != targetCtx)
    {
        if (cuCtxPushCurrent(targetCtx) != CUDA_SUCCESS)
        {
            return info;
        }
        pushed = true;
    }
    auto popCtx = FuncGuard(
        [&]() noexcept
        {
            if (pushed)
            {
                CUcontext popped = nullptr;
                static_cast<void>(cuCtxPopCurrent(&popped));
            }
        });

    if (cuMemHostGetDevicePointer(&info.dev, flags.host, 0) == CUDA_SUCCESS)
    {
        CUdevice device{};
        int canWait64 = 0;
        if (cuCtxGetDevice(&device) == CUDA_SUCCESS
            && cuDeviceGetAttribute(&canWait64, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, device)
                == CUDA_SUCCESS)
        {
            info.canStreamWait = (canWait64 != 0);
        }
    }
    return info;
}

ContextWaitInfo resolveContextWaitInfo(RemoteCompletionFlags& flags, CUstream stream) noexcept
{
    CUcontext ctx = nullptr;
    if (stream != nullptr)
    {
        if (cuStreamGetCtx(stream, &ctx) != CUDA_SUCCESS)
        {
            ctx = nullptr;
        }
    }
    if (ctx == nullptr)
    {
        if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr)
        {
            return ContextWaitInfo{};
        }
    }

    unsigned long long ctxId = 0;
    if (cuCtxGetId(ctx, &ctxId) != CUDA_SUCCESS)
    {
        return queryContextWaitInfo(flags, ctx);
    }

    struct LocalCache
    {
        RemoteCompletionFlags const* flags{nullptr};
        unsigned long long ctxId{0};
        bool valid{false};
        ContextWaitInfo info{};
    };

    thread_local LocalCache tCache;
    if (tCache.valid && tCache.flags == &flags && tCache.ctxId == ctxId)
    {
        return tCache.info;
    }

    {
        std::lock_guard<std::mutex> lock(flags.ctxMutex);
        if (auto const it = flags.ctxCache.find(ctxId); it != flags.ctxCache.end())
        {
            tCache = LocalCache{&flags, ctxId, true, it->second};
            return it->second;
        }
    }

    ContextWaitInfo const queried = queryContextWaitInfo(flags, ctx);
    {
        std::lock_guard<std::mutex> lock(flags.ctxMutex);
        auto [it, inserted] = flags.ctxCache.emplace(ctxId, queried);
        tCache = LocalCache{&flags, ctxId, true, it->second};
        return it->second;
    }
}

void publishTicket(RemoteCompletionFlags const& flags, uint64_t ticket) noexcept
{
    std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(__aarch64__)
    // Ensure RDMA-written staging bytes in pinned host memory are visible to the GPU before the stream sees the flag.
    asm volatile("dmb oshst" ::: "memory");
#endif
    auto word = flagWord(flags, ticket);
    word.store(ticket, std::memory_order_release);
    word.notify_all();
}

void waitForTicket(RemoteCompletionFlags const& flags, uint64_t ticket) noexcept
{
    auto word = flagWord(flags, ticket);
    uint64_t cur = word.load(std::memory_order_acquire);
    while (cur < ticket)
    {
        word.wait(cur, std::memory_order_acquire);
        cur = word.load(std::memory_order_acquire);
    }
}

struct FallbackHostWaitData
{
    RemoteCompletionFlags const* flags;
    uint64_t ticket;
};

void CUDA_CB fallbackHostWaitCallback(CUstream, CUresult status, void* userData) noexcept
{
    ScopedHelperThreadGuard const helperGuard;
    std::unique_ptr<FallbackHostWaitData> data(static_cast<FallbackHostWaitData*>(userData));
    if (status == CUDA_SUCCESS)
    {
        waitForTicket(*data->flags, data->ticket);
    }
}

void cpuSpinPause() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

} // namespace

struct RemoteIoTask
{
    RemoteIoPool* pool{nullptr};
    RemoteMemClient* client{nullptr};
    bool write{false};
    bool isBackground{false};
    std::vector<RemoteIo> ios;
    size_t pageBytes{0};
    int64_t timeoutMs{30'000};
    std::shared_ptr<AsyncRemoteStagingHandle> stagingHandle;
    RemoteCompletionFlags* flags{nullptr};
    uint64_t ticket{0};
    CUresult cudaStatus{CUDA_SUCCESS};
    std::shared_ptr<std::atomic<RemoteIoResult>> result;
    size_t backgroundBytes{0};
    uint64_t launchGeneration{0};
    SteadyClock::time_point enqueuedAt{};
    bool promoted{false};
    // Preallocated 1-element list nodes so worker completion paths never allocate or throw.
    std::list<std::shared_ptr<AsyncRemoteStagingHandle>> reapNode;
    std::list<UnquiescedRemoteTransfer> unquiescedNode;
};

namespace
{

struct SubmitCallbackData
{
    bool injectError{false};
    // Preallocated 1-element list node spliced directly into RemoteIoPool's queue inside hostSubmitCallback.
    std::list<std::shared_ptr<RemoteIoTask>> node;
};

} // namespace

AsyncRemoteStagingHandle::~AsyncRemoteStagingHandle() noexcept
{
    // Worker and CUDA callback threads must never call CUDA APIs (including ~StagingBuffer()'s cuEventRecord).
    TLLM_CHECK_DEBUG(!tInRemoteIoHelperThread || staging == nullptr);
}

AsyncStagingSetupGuard::~AsyncStagingSetupGuard() noexcept
{
    if (!mHandle)
    {
        return;
    }
    if (!mEventRecorded && mStream != nullptr)
    {
        try
        {
            recordCompletionEvent();
        }
        catch (...)
        {
            // CUDA context is unhealthy; retire without an event rather than terminating in noexcept teardown.
        }
    }
    if (mHandle->activeOwners.fetch_sub(1, std::memory_order_acq_rel) == 1)
    {
        if (mHandle->staging)
        {
            if (mHandle->hasFinishEvent)
            {
                mHandle->staging->setCompletionEvent(std::move(mHandle->finishEvent));
            }
            mHandle->staging.reset();
        }
    }
}

BackgroundRemoteWriteScope::BackgroundRemoteWriteScope(BackgroundRemoteWrites& writes) noexcept
    : mPrevious(tBackgroundRemoteWrites)
{
    tBackgroundRemoteWrites = &writes;
}

BackgroundRemoteWriteScope::~BackgroundRemoteWriteScope() noexcept
{
    tBackgroundRemoteWrites = mPrevious;
}

bool RemoteIoPool::inBackgroundWriteScope() noexcept
{
    return tBackgroundRemoteWrites != nullptr;
}

void RemoteIoResult::check(RemoteMemClient const& client, char const* message) const
{
    cuCheck(cudaStatus);
    if (!succeeded || client.failed())
    {
        client.checkUsable();
        throw RemoteMemError(message);
    }
}

bool RemoteIoPool::completionFlagsAvailable()
{
    try
    {
        static_cast<void>(getRemoteCompletionFlags());
        return true;
    }
    catch (CuOOMError const&)
    {
        return false;
    }
}

RemoteIoPool::RemoteIoPool(int numWorkers)
{
    TLLM_CHECK_WITH_INFO(numWorkers > 0, "RemoteIoPool: numWorkers must be positive, got %d", numWorkers);
    static_cast<void>(getRemoteCompletionFlags());
    mLoggerConfig = common::Logger::captureCurrentThreadConfig();
    mWorkers.reserve(static_cast<size_t>(numWorkers));
    try
    {
        for (int i = 0; i < numWorkers; ++i)
        {
            mWorkers.emplace_back([this]() { workerLoop(); });
        }
    }
    catch (...)
    {
        drainAndStop();
        throw;
    }
}

RemoteIoPool::~RemoteIoPool()
{
    drainAndStop();
}

CUresult RemoteIoPool::enqueueOnStream(RemoteMemClient& client, bool write, std::vector<RemoteIo> ios, size_t pageBytes,
    int64_t timeoutMs, CUstream stream, std::shared_ptr<AsyncRemoteStagingHandle> stagingHandle,
    RemoteIoTicket& outTicket)
{
    outTicket = RemoteIoTicket{};
    if (ios.empty())
    {
        return CUDA_SUCCESS;
    }
    auto* const flags = &getRemoteCompletionFlags();

    // Perform every allocation and container reservation BEFORE reserving a process-global ticket or mutating active
    // counters, so std::bad_alloc can never strand a ring slot or leak accounting.
    bool const isBackground = write && (tBackgroundRemoteWrites != nullptr);
    auto result = std::make_shared<std::atomic<RemoteIoResult>>(RemoteIoResult{.succeeded = false});
    auto task = std::make_shared<RemoteIoTask>();
    task->reapNode.emplace_back();
    task->unquiescedNode.emplace_back();
    auto submitData = std::make_unique<SubmitCallbackData>();
    submitData->node.emplace_back(task);

    if (isBackground)
    {
        tBackgroundRemoteWrites->tasks.reserve(tBackgroundRemoteWrites->tasks.size() + 1);
        tBackgroundRemoteWrites->tickets.reserve(tBackgroundRemoteWrites->tickets.size() + 1);
    }

    uint64_t const ticket = flags->nextTicket.fetch_add(1, std::memory_order_relaxed);
    if (ticket > kNumCompletionFlags)
    {
        // Slot reuse: wait until the previous owner of this ring slot has published its ticket.
        waitForTicket(*flags, ticket - kNumCompletionFlags);
    }

    // If callback registration fails, roll back admission and publish the ticket here.
    // After successful registration, the worker owns completion even if the stream fails.
    bool recordedBackground = false;
    bool incrementedStagingOwner = false;
    bool incrementedActiveTasks = false;
    auto rollback = FuncGuard(
        [&]() noexcept
        {
            if (recordedBackground)
            {
                tBackgroundRemoteWrites->tasks.pop_back();
                tBackgroundRemoteWrites->tickets.pop_back();
                mBackgroundWriteBytes.fetch_sub(task->backgroundBytes, std::memory_order_relaxed);
            }
            if (incrementedStagingOwner && task->stagingHandle)
            {
                task->stagingHandle->activeOwners.fetch_sub(1, std::memory_order_acq_rel);
            }
            // Clear task's staging reference while still on the main thread; caller's setup guard remains owner.
            task->stagingHandle.reset();
            publishTicket(*flags, ticket);
            if (incrementedActiveTasks)
            {
                {
                    std::lock_guard<std::mutex> lock(mReapMutex);
                    --mActiveTasks;
                }
                mReapCv.notify_all();
            }
        });

    task->pool = this;
    task->client = &client;
    task->write = write;
    task->isBackground = isBackground;
    task->ios = std::move(ios);
    task->pageBytes = pageBytes;
    task->timeoutMs = timeoutMs;
    task->stagingHandle = std::move(stagingHandle);
    task->flags = flags;
    task->ticket = ticket;
    task->result = result;

    if (isBackground)
    {
        task->backgroundBytes = task->ios.size() * pageBytes;
        task->launchGeneration = mPromoteAllGeneration.load(std::memory_order_acquire);
        mBackgroundWriteBytes.fetch_add(task->backgroundBytes, std::memory_order_relaxed);
        tBackgroundRemoteWrites->tasks.emplace_back(task);
        tBackgroundRemoteWrites->tickets.push_back(RemoteIoTicket{ticket, result});
        recordedBackground = true;
    }

    if (task->stagingHandle)
    {
        task->stagingHandle->activeOwners.fetch_add(1, std::memory_order_relaxed);
        incrementedStagingOwner = true;
    }
    {
        std::lock_guard<std::mutex> lock(mReapMutex);
        ++mActiveTasks;
    }
    incrementedActiveTasks = true;

    submitData->injectError = std::exchange(tInjectCallbackError, false);
    CUresult const submitRes = consumeInjectedAdmissionFailure()
        ? CUDA_ERROR_LAUNCH_FAILED
        : cuStreamAddCallback(stream, &RemoteIoPool::hostSubmitCallback, submitData.get(), 0);
    if (submitRes != CUDA_SUCCESS)
    {
        return submitRes;
    }

    submitData.release();
    rollback.cancel();
    outTicket = RemoteIoTicket{ticket, std::move(result)};
    return CUDA_SUCCESS;
}

CUresult RemoteIoPool::waitOnStream(CUstream stream, uint64_t ticket) const
{
    if (ticket == 0)
    {
        return CUDA_SUCCESS;
    }
    if (consumeInjectedWaitFailure())
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    auto* const flags = &getRemoteCompletionFlags();
    CUresult waitRes = CUDA_ERROR_NOT_SUPPORTED;
    if (!gForceHostWaitFallbackForTesting.load(std::memory_order_relaxed))
    {
        ContextWaitInfo const info = resolveContextWaitInfo(*flags, stream);
        if (info.canStreamWait && info.dev != 0)
        {
            CUdeviceptr const slotDevPtr = info.dev + (ticket % kNumCompletionFlags) * sizeof(uint64_t);
            waitRes = cuStreamWaitValue64(stream, slotDevPtr, ticket, CU_STREAM_WAIT_VALUE_GEQ);
        }
    }
    if (waitRes != CUDA_SUCCESS)
    {
        auto waitData = std::make_unique<FallbackHostWaitData>(FallbackHostWaitData{flags, ticket});
        waitRes = cuStreamAddCallback(stream, &fallbackHostWaitCallback, waitData.get(), 0);
        if (waitRes != CUDA_SUCCESS)
        {
            return waitRes;
        }
        waitData.release();
    }
    return CUDA_SUCCESS;
}

void RemoteIoPool::waitOnHost(uint64_t ticket) const noexcept
{
    if (ticket == 0)
    {
        return;
    }
    waitForTicket(getRemoteCompletionFlags(), ticket);
}

RemoteIoResult RemoteIoPool::waitForResult(RemoteIoTicket const& sub) const noexcept
{
    if (!sub.valid())
    {
        return {};
    }
    waitOnHost(sub.ticket);
    return sub.result ? sub.result->load(std::memory_order_acquire) : RemoteIoResult{.succeeded = false};
}

RemoteIoResult RemoteIoPool::waitForAll(std::span<RemoteIoTicket const> tickets) const noexcept
{
    RemoteIoResult result;
    for (auto const& sub : tickets)
    {
        result.merge(waitForResult(sub));
    }
    return result;
}

bool RemoteIoPool::allSucceeded(BackgroundRemoteWrites const& writes) const noexcept
{
    for (auto const& sub : writes.tickets)
    {
        if (sub.valid() && (sub.result == nullptr || !sub.result->load(std::memory_order_acquire).succeeded))
        {
            return false;
        }
    }
    return true;
}

CUresult RemoteIoPool::launch(RemoteMemClient& client, bool write, std::vector<RemoteIo> ios, size_t pageBytes,
    int64_t timeoutMs, CUstream stream, std::shared_ptr<AsyncRemoteStagingHandle> stagingHandle,
    RemoteIoTicket* outTicket)
{
    RemoteIoTicket sub;
    CUresult const enqueueRes
        = enqueueOnStream(client, write, std::move(ios), pageBytes, timeoutMs, stream, std::move(stagingHandle), sub);
    if (enqueueRes != CUDA_SUCCESS)
    {
        return enqueueRes;
    }
    if (outTicket != nullptr)
    {
        *outTicket = sub;
    }
    try
    {
        CUresult const waitRes = waitOnStream(stream, sub.ticket);
        if (waitRes != CUDA_SUCCESS)
        {
            waitOnHost(sub.ticket);
        }
        return waitRes;
    }
    catch (...)
    {
        waitOnHost(sub.ticket);
        throw;
    }
}

void CUDA_CB RemoteIoPool::hostSubmitCallback(CUstream, CUresult status, void* userData) noexcept
{
    ScopedHelperThreadGuard const helperGuard;
    std::unique_ptr<SubmitCallbackData> data(static_cast<SubmitCallbackData*>(userData));
    auto& task = *data->node.front();
    task.cudaStatus = data->injectError && status == CUDA_SUCCESS ? CUDA_ERROR_ILLEGAL_ADDRESS : status;
    RemoteIoPool* const pool = task.pool;
    pool->enqueueNode(data->node);
}

void RemoteIoPool::enqueueNode(std::list<std::shared_ptr<RemoteIoTask>>& node) noexcept
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        auto& task = *node.front();
        task.enqueuedAt = SteadyClock::now();
        if (task.cudaStatus != CUDA_SUCCESS || !task.write)
        {
            mReads.splice(mReads.end(), node);
        }
        else if (task.isBackground && !task.promoted
            && task.launchGeneration == mPromoteAllGeneration.load(std::memory_order_acquire))
        {
            mBackground.splice(mBackground.end(), node);
        }
        else
        {
            mWrites.splice(mWrites.end(), node);
        }
        // A worker can finish the last task and allow pool destruction as soon as we unlock.
        mCv.notify_one();
    }
}

void RemoteIoPool::promote(BackgroundRemoteWrites const& writes) noexcept
{
    bool moved = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        for (auto const& weakTask : writes.tasks)
        {
            auto const task = weakTask.lock();
            if (!task || task->promoted)
            {
                continue;
            }
            task->promoted = true;
            moved = true;
            auto it = std::find(mBackground.begin(), mBackground.end(), task);
            if (it != mBackground.end())
            {
                mWrites.splice(mWrites.end(), mBackground, it);
            }
        }
    }
    if (moved)
    {
        mCv.notify_all();
    }
}

void RemoteIoPool::promoteAllBackground() noexcept
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mPromoteAllGeneration.fetch_add(1, std::memory_order_acq_rel);
        for (auto const& task : mBackground)
        {
            task->promoted = true;
        }
        mWrites.splice(mWrites.end(), mBackground);
    }
    mCv.notify_all();
}

std::list<std::shared_ptr<AsyncRemoteStagingHandle>> RemoteIoPool::takeReapableStaging() noexcept
{
    std::list<std::shared_ptr<AsyncRemoteStagingHandle>> out;
    std::lock_guard<std::mutex> lock(mReapMutex);
    out.swap(mReapableHandles);
    return out;
}

std::list<UnquiescedRemoteTransfer> RemoteIoPool::takeUnquiescedTransfers() noexcept
{
    std::list<UnquiescedRemoteTransfer> out;
    std::lock_guard<std::mutex> lock(mReapMutex);
    out.swap(mUnquiescedTransfers);
    return out;
}

size_t RemoteIoPool::takeQuarantinedSkipCount() noexcept
{
    return mQuarantinedSkips.exchange(0, std::memory_order_relaxed);
}

bool RemoteIoPool::waitForReapableOrIdle()
{
    std::unique_lock<std::mutex> lock(mReapMutex);
    if (mReapableHandles.empty() && mActiveTasks == 0)
    {
        return false;
    }
    mReapCv.wait(lock, [this]() { return !mReapableHandles.empty() || mActiveTasks == 0; });
    return true;
}

void RemoteIoPool::waitIdle()
{
    std::unique_lock<std::mutex> lock(mReapMutex);
    mReapCv.wait(lock, [this]() { return mActiveTasks == 0; });
}

void RemoteIoPool::drainAndStop()
{
    promoteAllBackground();
    waitIdle();
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mStopping = true;
    }
    mCv.notify_all();
    for (auto& worker : mWorkers)
    {
        if (worker.joinable())
        {
            worker.join();
        }
    }
    mWorkers.clear();
}

bool RemoteIoPool::tryDrainAndStop(std::chrono::milliseconds timeout)
{
    promoteAllBackground();
    {
        std::unique_lock<std::mutex> lock(mReapMutex);
        if (!mReapCv.wait_for(lock, timeout, [this]() { return mActiveTasks == 0; }))
        {
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mStopping = true;
    }
    mCv.notify_all();
    for (auto& worker : mWorkers)
    {
        if (worker.joinable())
        {
            worker.join();
        }
    }
    mWorkers.clear();
    return true;
}

void RemoteIoPool::setBackgroundWriteDelayForTesting(std::chrono::nanoseconds delay)
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mBackgroundDelay = delay;
    }
    mCv.notify_all();
}

void RemoteIoPool::injectWriteFailuresForTesting(size_t count) noexcept
{
    mInjectedWriteFailures.store(count, std::memory_order_release);
}

void RemoteIoPool::injectAdmissionFailuresForTesting(size_t count, size_t skip) noexcept
{
    mInjectedAdmissionSkips.store(skip, std::memory_order_release);
    mInjectedAdmissionFailures.store(count, std::memory_order_release);
}

void RemoteIoPool::injectCallbackErrorForTesting() noexcept
{
    tInjectCallbackError = true;
}

void RemoteIoPool::injectWaitFailuresForTesting(size_t count, size_t skip) noexcept
{
    mInjectedWaitSkips.store(skip, std::memory_order_release);
    mInjectedWaitFailures.store(count, std::memory_order_release);
}

void RemoteIoPool::setForceHostWaitFallbackForTesting(bool force) noexcept
{
    gForceHostWaitFallbackForTesting.store(force, std::memory_order_relaxed);
}

bool RemoteIoPool::consumeInjectedWriteFailure() noexcept
{
    size_t current = mInjectedWriteFailures.load(std::memory_order_acquire);
    while (current > 0)
    {
        if (mInjectedWriteFailures.compare_exchange_weak(
                current, current - 1, std::memory_order_acq_rel, std::memory_order_acquire))
        {
            return true;
        }
    }
    return false;
}

bool RemoteIoPool::consumeInjectedAdmissionFailure() noexcept
{
    size_t skip = mInjectedAdmissionSkips.load(std::memory_order_acquire);
    while (skip > 0)
    {
        if (mInjectedAdmissionSkips.compare_exchange_weak(
                skip, skip - 1, std::memory_order_acq_rel, std::memory_order_acquire))
        {
            return false;
        }
    }
    size_t current = mInjectedAdmissionFailures.load(std::memory_order_acquire);
    while (current > 0)
    {
        if (mInjectedAdmissionFailures.compare_exchange_weak(
                current, current - 1, std::memory_order_acq_rel, std::memory_order_acquire))
        {
            return true;
        }
    }
    return false;
}

bool RemoteIoPool::consumeInjectedWaitFailure() const noexcept
{
    size_t skip = mInjectedWaitSkips.load(std::memory_order_acquire);
    while (skip > 0)
    {
        if (mInjectedWaitSkips.compare_exchange_weak(
                skip, skip - 1, std::memory_order_acq_rel, std::memory_order_acquire))
        {
            return false;
        }
    }
    size_t current = mInjectedWaitFailures.load(std::memory_order_acquire);
    while (current > 0)
    {
        if (mInjectedWaitFailures.compare_exchange_weak(
                current, current - 1, std::memory_order_acq_rel, std::memory_order_acquire))
        {
            return true;
        }
    }
    return false;
}

void RemoteIoPool::workerLoop()
{
    // Initialize this thread's thread-local Logger without calling CUDA (getDevice / cudaGetDevice), so even nested
    // NIXL backend/status warning logs on error paths remain strictly CUDA-free under TLLM_LOG_FIRST_RANK_ONLY=ON.
    // Contain any TLS startup exception and fail closed on tasks rather than terminating the worker thread.
    bool workerLoggerInitFailed = false;
    try
    {
        common::Logger::initCurrentThreadWithoutCuda(mLoggerConfig);
    }
    catch (...)
    {
        workerLoggerInitFailed = true;
    }
    ScopedHelperThreadGuard const helperGuard;

    auto const backgroundReady = [this](SteadyClock::time_point now) noexcept
    {
        return !mBackground.empty()
            && (mBackgroundDelay.count() <= 0 || (now - mBackground.front()->enqueuedAt) >= mBackgroundDelay);
    };
    auto const hasWork = [this, &backgroundReady](SteadyClock::time_point now) noexcept
    { return !mReads.empty() || !mWrites.empty() || backgroundReady(now); };

    while (true)
    {
        std::shared_ptr<RemoteIoTask> task;
        {
            std::unique_lock<std::mutex> lock(mMutex);
            auto now = SteadyClock::now();
            while (!hasWork(now))
            {
                if (mStopping && mReads.empty() && mWrites.empty() && mBackground.empty())
                {
                    return;
                }
                if (mStopping && !mBackground.empty())
                {
                    break;
                }
                if (mBackground.empty())
                {
                    mCv.wait(lock);
                }
                else
                {
                    mCv.wait_until(lock, mBackground.front()->enqueuedAt + mBackgroundDelay);
                }
                now = SteadyClock::now();
            }

            bool const agedWrite
                = !mWrites.empty() && !mServedAgedTask && (now - mWrites.front()->enqueuedAt) >= kWriteAgingThreshold;
            if (!mReads.empty() && !agedWrite)
            {
                task = std::move(mReads.front());
                mReads.pop_front();
                mServedAgedTask = false;
            }
            else if (!mWrites.empty())
            {
                task = std::move(mWrites.front());
                mWrites.pop_front();
                mServedAgedTask = agedWrite;
            }
            else
            {
                task = std::move(mBackground.front());
                mBackground.pop_front();
                mServedAgedTask = false;
            }
        }

        executeTask(task, workerLoggerInitFailed);
    }
}

void RemoteIoPool::executeTask(std::shared_ptr<RemoteIoTask> const& task, bool workerLoggerInitFailed) noexcept
{
    RemoteMemClient& client = *task->client;
    std::unique_ptr<RemoteTransferAttempt> attempt;
    bool quiesced = true;
    bool succeeded = false;

    // A failed stream cannot supply valid staging data. Skip the transport without failing the donor.
    bool const streamReady = task->cudaStatus == CUDA_SUCCESS;
    if (task->stagingHandle && task->stagingHandle->quarantined.load(std::memory_order_acquire))
    {
        mQuarantinedSkips.fetch_add(1, std::memory_order_relaxed);
    }
    else if (streamReady && workerLoggerInitFailed)
    {
        client.recordFailure(
            "KVCM2 remote level: helper thread logger initialization failed", /*logImmediately=*/false);
    }
    else if (streamReady && task->write && consumeInjectedWriteFailure())
    {
        client.recordFailure("KVCM2 remote level: injected remote write failure for testing", /*logImmediately=*/false);
    }
    else if (streamReady && !client.failed())
    {
        try
        {
            client.prepareHelperThread(mLoggerConfig);
            attempt = client.submit(task->write, task->ios, task->pageBytes, /*stream=*/nullptr);
            if (attempt == nullptr)
            {
                client.recordFailure(
                    "KVCM2 remote level: backend returned null transfer attempt", /*logImmediately=*/false);
            }
            else
            {
                auto const start = SteadyClock::now();
                auto const deadline = remoteDeadlineAfter(task->timeoutMs);
                uint32_t spinCount = 0;
                while (true)
                {
                    auto const outcome = attempt->poll();
                    if (outcome.has_value())
                    {
                        if (outcome->ok())
                        {
                            succeeded = true;
                        }
                        else
                        {
                            client.recordFailure(outcome->fault, /*logImmediately=*/false);
                        }
                        break;
                    }
                    auto const now = SteadyClock::now();
                    if (now >= deadline)
                    {
                        char msgBuf[128];
                        int const n = std::snprintf(msgBuf, sizeof(msgBuf),
                            "KVCM2 remote level: transfer timed out after %lld ms",
                            static_cast<long long>(task->timeoutMs));
                        std::string_view const msg = (n > 0)
                            ? std::string_view(msgBuf, std::min(static_cast<size_t>(n), sizeof(msgBuf) - 1))
                            : std::string_view("KVCM2 remote level: transfer timed out");
                        client.recordFailure(msg, /*logImmediately=*/false);
                        break;
                    }
                    if (spinCount < 64)
                    {
                        ++spinCount;
                        cpuSpinPause();
                    }
                    else
                    {
                        auto const elapsed = now - start;
                        auto const step = elapsed < std::chrono::milliseconds(2) ? std::chrono::microseconds(50)
                                                                                 : std::chrono::microseconds(250);
                        auto const remaining = std::chrono::duration_cast<std::chrono::microseconds>(deadline - now);
                        std::this_thread::sleep_for(std::min(step, remaining));
                    }
                }
                quiesced = queryQuiescedSafe(*attempt);
                if (!quiesced)
                {
                    succeeded = false;
                    client.recordFailure(
                        "KVCM2 remote level: transfer did not quiesce after poll", /*logImmediately=*/false);
                }
            }
        }
        catch (std::exception const& e)
        {
            succeeded = false;
            client.recordFailure(e.what(), /*logImmediately=*/false);
            quiesced = (attempt == nullptr) || queryQuiescedSafe(*attempt);
        }
        catch (...)
        {
            succeeded = false;
            client.recordFailure(
                "KVCM2 remote level: unknown error during asynchronous remote transfer", /*logImmediately=*/false);
            quiesced = (attempt == nullptr) || queryQuiescedSafe(*attempt);
        }
    }

    // Release or quarantine the staging lease using preallocated list nodes (noexcept, zero allocations) before
    // publishing the ticket, so callers that wait on the ticket immediately observe the reapable/unquiesced state.
    if (!quiesced && attempt != nullptr)
    {
        if (task->stagingHandle)
        {
            // Keep this leg's activeOwners count held until StorageManager observes attempt->quiesced() == true.
            task->stagingHandle->quarantined.store(true, std::memory_order_release);
        }
        *task->unquiescedNode.begin()
            = UnquiescedRemoteTransfer{std::move(attempt), nullptr, std::move(task->stagingHandle), &client};
        std::lock_guard<std::mutex> lock(mReapMutex);
        mUnquiescedTransfers.splice(mUnquiescedTransfers.end(), task->unquiescedNode);
    }
    else if (task->stagingHandle)
    {
        if (task->stagingHandle->activeOwners.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            *task->reapNode.begin() = std::move(task->stagingHandle);
            std::lock_guard<std::mutex> lock(mReapMutex);
            mReapableHandles.splice(mReapableHandles.end(), task->reapNode);
        }
        else
        {
            task->stagingHandle.reset();
        }
    }

    // Publish the outcome before releasing stream and host waiters, including on device errors.
    task->result->store(RemoteIoResult{task->cudaStatus, succeeded}, std::memory_order_release);
    publishTicket(*task->flags, task->ticket);

    if (task->backgroundBytes > 0)
    {
        mBackgroundWriteBytes.fetch_sub(task->backgroundBytes, std::memory_order_relaxed);
    }

    // Destroy any remaining quiesced attempt BEFORE decrementing mActiveTasks (and without holding mReapMutex) so a
    // blocking transport destructor (e.g. NixlTransferStatus::~ -> releaseXferReq) stays inside active-task accounting
    // and cannot cause tryDrainAndStop(timeout) to bypass its timeout and hang in worker.join().
    attempt.reset();

    {
        std::lock_guard<std::mutex> lock(mReapMutex);
        --mActiveTasks;
    }
    mReapCv.notify_all();
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
