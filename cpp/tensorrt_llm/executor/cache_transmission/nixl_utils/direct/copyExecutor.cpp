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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyExecutor.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyKernel.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <exception>
#include <new>
#include <thread>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

//! Smallest plan buffer: 64 KiB holds about 3,000 units. Plans up to that size share one buffer size, so they reuse
//! the buffers of each other.
constexpr std::size_t kMinPlanBytes = 64ULL << 10;
//! A waiting status first yields this many times, then sleeps kWaitSleep between polls.
constexpr int kWaitSpins = 64;
constexpr std::chrono::microseconds kWaitSleep{50};

//! Another thread captures a CUDA graph in global mode: the query is refused, not failed. Try again later.
bool isCaptureInterference(CUresult result)
{
    return result == CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED || result == CUDA_ERROR_STREAM_CAPTURE_IMPLICIT
        || result == CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD;
}

} // namespace

CopyCompletion::CopyCompletion(std::shared_ptr<CopyExecutor> executor, CopyPins pins, OnFailure onFailure) noexcept
    : mExecutor{std::move(executor)}
    , mPins{std::move(pins)}
    , mOnFailure{std::move(onFailure)}
{
}

CopyCompletion::~CopyCompletion()
{
    if (mProgress != Progress::kProven)
    {
        // Not proven complete: a copy may still use the mappings and sources, so their pins are never released.
        static_cast<void>(new (std::nothrow) CopyPins(std::move(mPins)));
    }
}

void CopyCompletion::arm(CUevent event, std::optional<PlanBuffer> plan) noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    mArmed = true;
    mEvent = event;
    mPlan = plan;
}

void CopyCompletion::armFailed(
    char const* call, CUresult result, CUstream stream, CUevent event, std::optional<PlanBuffer> plan) noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    mArmed = true;
    mFailedCall = call;
    mFailedResult = result;
    mEvent = event;
    mDrainStream = event == nullptr ? stream : nullptr;
    mPlan = plan;
}

void CopyCompletion::cancel() noexcept
{
    CopyPins released;
    std::lock_guard<std::mutex> lock(mMutex);
    mArmed = true;
    mProgress = Progress::kProven;
    released = std::move(mPins);
}

void CopyCompletion::releaseLocked(CopyPins& released) noexcept
{
    if (mEvent != nullptr)
    {
        mExecutor->recycleEvent(mEvent);
        mEvent = nullptr;
    }
    if (mPlan)
    {
        mExecutor->recyclePlan(*mPlan);
        mPlan.reset();
    }
    released = std::move(mPins);
}

PendingCompletion::Progress CopyCompletion::poll(bool mayBlock)
{
    CopyPins released;
    std::unique_lock<std::mutex> lock(mMutex);
    if (mProgress != Progress::kPending || !mArmed)
    {
        return mProgress;
    }
    CUresult result = CUDA_SUCCESS;
    if (mDrainStream != nullptr)
    {
        if (!mayBlock)
        {
            return Progress::kPending;
        }
        // Stream order: once the stream is drained, the failed submission's work is over. The drain runs without
        // the lock, so a caller polling the status never waits for it.
        CUstream const stream = mDrainStream;
        lock.unlock();
        result = mExecutor->synchronize(stream);
        lock.lock();
        if (mProgress != Progress::kPending || isCaptureInterference(result))
        {
            return mProgress;
        }
    }
    else
    {
        result = mExecutor->query(mEvent);
        if (result == CUDA_ERROR_NOT_READY || isCaptureInterference(result))
        {
            return Progress::kPending;
        }
    }
    mCompletionResult = result;
    if (result == CUDA_SUCCESS)
    {
        mProgress = Progress::kProven;
        releaseLocked(released);
    }
    else
    {
        // Completion can never be proven: keep the pins, the event and the plan buffer.
        mProgress = Progress::kUnprovable;
    }
    bool const failed = mProgress == Progress::kUnprovable || mFailedCall != nullptr;
    auto onFailure = failed ? std::move(mOnFailure) : OnFailure{};
    auto const progress = mProgress;
    lock.unlock();
    if (onFailure)
    {
        try
        {
            onFailure(message());
        }
        catch (std::exception const&)
        {
            // The status reports the failure either way.
        }
    }
    return progress;
}

TransferState CopyCompletion::state() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    switch (mProgress)
    {
    case Progress::kPending: return TransferState::kIN_PROGRESS;
    case Progress::kProven: return mFailedCall == nullptr ? TransferState::kSUCCESS : TransferState::kFAILURE;
    case Progress::kUnprovable: return TransferState::kFAILURE;
    }
    return TransferState::kFAILURE;
}

std::string CopyCompletion::message() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto const& ops = mExecutor->ops();
    std::string text;
    if (mFailedCall != nullptr)
    {
        text = std::string("direct peer copy: ") + mFailedCall + " failed: " + cuErrorName(ops, mFailedResult);
    }
    if (mProgress == Progress::kUnprovable)
    {
        text += (text.empty() ? "" : "; ") + std::string("direct peer copy: completion cannot be proven: ")
            + cuErrorName(ops, mCompletionResult);
    }
    return text;
}

DirectCopyStatus::DirectCopyStatus(std::shared_ptr<CopyCompletion> completion) noexcept
    : mCompletion{std::move(completion)}
{
}

bool DirectCopyStatus::isCompleted() const
{
    (void) mCompletion->poll(/*mayBlock=*/false);
    return mCompletion->state() == TransferState::kSUCCESS;
}

TransferState DirectCopyStatus::wait(int64_t timeoutMs) const
{
    using Clock = std::chrono::steady_clock;
    auto const now = Clock::now();
    // Clamped, so a very large timeout cannot overflow the deadline.
    auto const longest = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::time_point::max() - now).count();
    auto const deadline = now + std::chrono::milliseconds(std::clamp<std::int64_t>(timeoutMs, 0, longest));
    for (int polls = 0;; ++polls)
    {
        (void) mCompletion->poll(/*mayBlock=*/false);
        auto const state = mCompletion->state();
        if (state != TransferState::kIN_PROGRESS)
        {
            return state;
        }
        if (timeoutMs >= 0 && Clock::now() >= deadline)
        {
            return TransferState::kIN_PROGRESS;
        }
        if (polls < kWaitSpins)
        {
            std::this_thread::yield();
        }
        else
        {
            std::this_thread::sleep_for(kWaitSleep);
        }
    }
}

bool DirectCopyStatus::release()
{
    return mCompletion->poll(/*mayBlock=*/false) == PendingCompletion::Progress::kProven;
}

std::string DirectCopyStatus::getLastStatusStr() const
{
    return mCompletion->message();
}

std::shared_ptr<CopyExecutor> CopyExecutor::create(std::shared_ptr<DeviceContext> device,
    std::shared_ptr<Reaper> reaper, std::uint32_t smKernelMaxCtas, std::string& error)
{
    std::shared_ptr<CopyExecutor> executor(new CopyExecutor(std::move(device), std::move(reaper), smKernelMaxCtas));
    auto const& ops = executor->mDevice->ops();
    ScopedContext scope(*executor->mDevice);
    if (!scope.ok())
    {
        error = "the device context cannot be made current";
        return nullptr;
    }
    CUresult result = ops.streamCreate(&executor->mSmStream, CU_STREAM_NON_BLOCKING);
    for (auto& stream : executor->mCopyEngineStreams)
    {
        if (result == CUDA_SUCCESS)
        {
            result = ops.streamCreate(&stream, CU_STREAM_NON_BLOCKING);
        }
    }
    if (result != CUDA_SUCCESS)
    {
        error = "creating the copy streams failed: " + cuErrorName(ops, result);
        return nullptr;
    }
    // Here and not at the first launch: the lookup can load the module, which a CUDA graph capture on another thread
    // refuses.
    if (cudaError_t const lookup = ops.getCopyKernel(&executor->mCopyKernel); lookup != cudaSuccess)
    {
        error = std::string("getting the SM copy kernel failed: ") + cudaGetErrorName(lookup);
        return nullptr;
    }
    return executor;
}

CopyExecutor::CopyExecutor(
    std::shared_ptr<DeviceContext> device, std::shared_ptr<Reaper> reaper, std::uint32_t smKernelMaxCtas)
    : mDevice{std::move(device)}
    , mReaper{std::move(reaper)}
    , mSmKernelMaxCtas{smKernelMaxCtas}
{
}

CopyExecutor::~CopyExecutor()
{
    // Only completions that were proven gave their events and plan buffers back; the others keep theirs. Streams
    // with work still queued are released by the driver once that work is done.
    auto const& ops = mDevice->ops();
    ScopedContext scope(*mDevice);
    for (CUevent event : mFreeEvents)
    {
        (void) ops.eventDestroy(event);
    }
    for (auto const& plan : mFreePlans)
    {
        (void) ops.memFree(plan.device);
        (void) ops.memFreeHost(plan.host);
    }
    if (mSmStream != nullptr)
    {
        (void) ops.streamDestroy(mSmStream);
    }
    for (CUstream stream : mCopyEngineStreams)
    {
        if (stream != nullptr)
        {
            (void) ops.streamDestroy(stream);
        }
    }
}

CUresult CopyExecutor::acquireEvent(CUevent& event) noexcept
{
    {
        std::lock_guard<std::mutex> lock(mPoolMutex);
        if (!mFreeEvents.empty())
        {
            event = mFreeEvents.back();
            mFreeEvents.pop_back();
            return CUDA_SUCCESS;
        }
    }
    return mDevice->ops().eventCreate(&event, CU_EVENT_DISABLE_TIMING);
}

CUresult CopyExecutor::acquirePlan(std::size_t bytes, PlanBuffer& plan) noexcept
{
    {
        std::lock_guard<std::mutex> lock(mPoolMutex);
        auto best = mFreePlans.end();
        for (auto it = mFreePlans.begin(); it != mFreePlans.end(); ++it)
        {
            if (it->capacity >= bytes && (best == mFreePlans.end() || it->capacity < best->capacity))
            {
                best = it;
            }
        }
        if (best != mFreePlans.end())
        {
            plan = *best;
            mFreePlans.erase(best);
            return CUDA_SUCCESS;
        }
    }
    auto const& ops = mDevice->ops();
    plan.capacity = std::bit_ceil(std::max(bytes, kMinPlanBytes));
    CUresult result = ops.memAllocHost(&plan.host, plan.capacity);
    if (result != CUDA_SUCCESS)
    {
        return result;
    }
    result = ops.memAlloc(&plan.device, plan.capacity);
    if (result != CUDA_SUCCESS)
    {
        (void) ops.memFreeHost(plan.host);
    }
    return result;
}

void CopyExecutor::recycleEvent(CUevent event) noexcept
{
    try
    {
        std::lock_guard<std::mutex> lock(mPoolMutex);
        mFreeEvents.push_back(event);
    }
    catch (std::exception const&)
    {
        ScopedContext scope(*mDevice);
        (void) mDevice->ops().eventDestroy(event);
    }
}

void CopyExecutor::recyclePlan(PlanBuffer plan) noexcept
{
    try
    {
        std::lock_guard<std::mutex> lock(mPoolMutex);
        mFreePlans.push_back(plan);
    }
    catch (std::exception const&)
    {
        // Leak the buffer rather than free memory a copy may read (the pool cannot grow).
    }
}

CUresult CopyExecutor::query(CUevent event) const noexcept
{
    ScopedContext scope(*mDevice);
    return scope.ok() ? mDevice->ops().eventQuery(event) : CUDA_ERROR_INVALID_CONTEXT;
}

CUresult CopyExecutor::synchronize(CUstream stream) const noexcept
{
    ScopedContext scope(*mDevice);
    return scope.ok() ? mDevice->ops().streamSynchronize(stream) : CUDA_ERROR_INVALID_CONTEXT;
}

std::unique_ptr<TransferStatus> CopyExecutor::enqueue(CopyPath path, std::vector<CopySegment> const& segments,
    CopyPins pins, CopyCompletion::OnFailure onFailure, std::string& error)
{
    auto const& ops = mDevice->ops();
    // The plan and the copy lists come first: nothing may throw between the completion that takes the pins and the
    // watch that releases them.
    KernelPlan kernelPlan;
    std::vector<CUdeviceptr> dsts;
    std::vector<CUdeviceptr> srcs;
    std::vector<std::size_t> sizes;
    if (path == CopyPath::kSmKernel)
    {
        kernelPlan = buildKernelPlan(segments);
    }
    else
    {
        dsts.reserve(segments.size());
        srcs.reserve(segments.size());
        sizes.reserve(segments.size());
        for (auto const& segment : segments)
        {
            dsts.push_back(segment.dst);
            srcs.push_back(segment.src);
            sizes.push_back(segment.size);
        }
    }
    auto const units = static_cast<std::uint32_t>(kernelPlan.sizes.size());
    auto const layout = copyPlanLayout(units);

    auto completion = std::make_shared<CopyCompletion>(shared_from_this(), std::move(pins), std::move(onFailure));
    // Nothing reached a stream: release the pins first, then say why.
    auto notEnqueued = [&](char const* what, std::optional<CUresult> result = std::nullopt)
    {
        completion->cancel();
        error = result ? std::string(what) + " failed: " + cuErrorName(ops, *result) : std::string(what);
        return std::unique_ptr<TransferStatus>{};
    };
    std::unique_ptr<TransferStatus> status;
    try
    {
        status = std::make_unique<DirectCopyStatus>(completion);
        // The reaper releases the pins once the copy is proven complete, also when nobody polls the status.
        mReaper->watch(completion);
    }
    catch (std::exception const&)
    {
        return notEnqueued("no host memory to watch the completion");
    }

    ScopedContext scope(*mDevice);
    if (!scope.ok())
    {
        return notEnqueued("the device context cannot be made current");
    }
    CUevent event = nullptr;
    if (CUresult const result = acquireEvent(event); result != CUDA_SUCCESS)
    {
        return notEnqueued("cuEventCreate", result);
    }
    std::optional<PlanBuffer> plan;
    if (path == CopyPath::kSmKernel)
    {
        PlanBuffer buffer;
        if (CUresult const result = acquirePlan(layout.bytes, buffer); result != CUDA_SUCCESS)
        {
            recycleEvent(event);
            return notEnqueued("allocating the copy plan", result);
        }
        writeKernelPlan(kernelPlan, buffer.host);
        plan = buffer;
    }

    // From the first stream operation on, a failure can leave part of the copy running: no fallback, no throw.
    CUstream const stream = path == CopyPath::kSmKernel
        ? mSmStream
        : mCopyEngineStreams[mNextCopyEngineStream.fetch_add(1, std::memory_order_relaxed) % kCopyEngineStreams];
    char const* failedCall = nullptr;
    CUresult result = CUDA_SUCCESS;
    if (path == CopyPath::kSmKernel)
    {
        result = ops.memcpyHtoDAsync(plan->device, plan->host, layout.bytes, stream);
        failedCall = result != CUDA_SUCCESS ? "plan upload (cuMemcpyHtoDAsync)" : nullptr;
        if (failedCall == nullptr)
        {
            result
                = ops.launchCopyKernel(mCopyKernel, plan->device, units, kernelCtas(units, mSmKernelMaxCtas), stream);
            failedCall = result != CUDA_SUCCESS ? "SM copy kernel launch" : nullptr;
        }
    }
    else
    {
        for (std::size_t first = 0; first < segments.size() && result == CUDA_SUCCESS; first += kMaxCopyEngineBatch)
        {
            std::size_t const count = std::min(kMaxCopyEngineBatch, segments.size() - first);
            result
                = ops.memcpyBatchAsync(dsts.data() + first, srcs.data() + first, sizes.data() + first, count, stream);
        }
        failedCall = result != CUDA_SUCCESS ? "cuMemcpyBatchAsync" : nullptr;
    }
    CUresult const recorded = ops.eventRecord(event, stream);
    if (failedCall == nullptr && recorded == CUDA_SUCCESS)
    {
        completion->arm(event, plan);
        return status;
    }
    if (failedCall == nullptr)
    {
        failedCall = "cuEventRecord";
        result = recorded;
    }
    bool const fenced = recorded == CUDA_SUCCESS;
    if (!fenced)
    {
        recycleEvent(event);
    }
    completion->armFailed(failedCall, result, stream, fenced ? event : nullptr, plan);
    return status;
}

} // namespace tensorrt_llm::executor::kv_cache::direct
