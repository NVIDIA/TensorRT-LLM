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

#pragma once

#include "kv_cache_manager_v2/stagingBuffer.h"
#include "kv_cache_manager_v2/storage/remoteMem.h"
#include "kv_cache_manager_v2/storage/remoteTransfer.h"
#include "kv_cache_manager_v2/utils/cudaEvent.h"

#include "tensorrt_llm/common/logger.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

struct RemoteIoTask;

//! Shared ownership wrapper around a StagingBuffer lease handed off to asynchronous host-concluded remote transfers.
//!
//! Because StagingBufferManager is not thread-safe and ~StagingBuffer() records a CUDA event, worker and CUDA callback
//! threads never destroy `staging`. Instead, once every owner (the main-thread setup scope plus each launched transfer
//! leg) releases its reference and the lease has not been quarantined by an unquiesced timeout, the handle is placed in
//! RemoteIoPool's reapable list so StorageManager destroys `staging` on the serialized main thread.
struct AsyncRemoteStagingHandle
{
    ~AsyncRemoteStagingHandle() noexcept;

    std::unique_ptr<StagingBuffer> staging;
    CachedCudaEvent finishEvent{CachedCudaEvent::makeNull()};
    bool hasFinishEvent{false};
    //! Initialized to 1 for the main-thread setup guard; each launched transfer leg adds 1.
    std::atomic<uint32_t> activeOwners{1};
    //! Set when any transfer leg on this staging buffer times out without quiescing.
    std::atomic<bool> quarantined{false};
};

//! Holds the main thread's setup reference to an AsyncRemoteStagingHandle while launching transfer legs and any
//! trailing GPU stream work (such as decodeBatch on reads), ensuring `finishEvent` is always published before
//! `activeOwners` can reach zero.
class AsyncStagingSetupGuard
{
public:
    AsyncStagingSetupGuard(std::shared_ptr<AsyncRemoteStagingHandle> handle, CUstream stream) noexcept
        : mHandle(std::move(handle))
        , mStream(stream)
    {
    }

    AsyncStagingSetupGuard(AsyncStagingSetupGuard const&) = delete;
    AsyncStagingSetupGuard& operator=(AsyncStagingSetupGuard const&) = delete;
    AsyncStagingSetupGuard(AsyncStagingSetupGuard&&) = delete;
    AsyncStagingSetupGuard& operator=(AsyncStagingSetupGuard&&) = delete;

    //! Record an explicit stream completion event for GPU consumers that read from staging after the transfer.
    void recordCompletionEvent()
    {
        if (!mEventRecorded && mHandle != nullptr && mStream != nullptr)
        {
            mHandle->finishEvent = CachedCudaEvent(reinterpret_cast<CudaStream>(mStream));
            mHandle->hasFinishEvent = true;
            mEventRecorded = true;
        }
    }

    //! Mark that no GPU work accesses staging after the launched remote transfer(s) conclude (e.g. write-only,
    //! remote-to-remote, or aborted read transfers), avoiding a redundant CUDA event record.
    void markNoPostTransferGpuUse() noexcept
    {
        if (!mEventRecorded && mHandle != nullptr)
        {
            mHandle->finishEvent = CachedCudaEvent::makeNull();
            mHandle->hasFinishEvent = true;
            mEventRecorded = true;
        }
    }

    ~AsyncStagingSetupGuard() noexcept;

private:
    std::shared_ptr<AsyncRemoteStagingHandle> mHandle;
    CUstream mStream{nullptr};
    bool mEventRecorded{false};
};

//! Preserve the first CUDA error while waiting for all transfers in a batch.
struct RemoteIoResult
{
    CUresult cudaStatus{CUDA_SUCCESS};
    bool succeeded{true};

    void merge(RemoteIoResult const& other) noexcept
    {
        if (cudaStatus == CUDA_SUCCESS)
        {
            cudaStatus = other.cudaStatus;
        }
        succeeded = succeeded && other.succeeded;
    }

    //! Report CUDA errors before transport failures, after the caller has released its staging guards.
    void check(RemoteMemClient const& client, char const* message) const;
};

//! The worker publishes the per-leg result before the ticket. Background writes share the same result.
struct RemoteIoTicket
{
    uint64_t ticket{0};
    std::shared_ptr<std::atomic<RemoteIoResult>> result;

    [[nodiscard]] bool valid() const noexcept
    {
        return ticket != 0;
    }
};

//! A host-concluded remote transfer attempt that passed its deadline without quiescing, together with any staging
//! lease it may still access. Kept out of use until it quiesces (reapQuiescedRemoteTransfers) or leaked with its
//! client at teardown. Shared between synchronous and asynchronous paths so StorageManager can splice preallocated
//! list nodes without allocating after transfer submission.
struct UnquiescedRemoteTransfer
{
    std::unique_ptr<RemoteTransferAttempt> attempt;
    std::unique_ptr<StagingBuffer> staging;
    std::shared_ptr<AsyncRemoteStagingHandle> asyncStaging;
    RemoteMemClient* client{nullptr};
};

//! Handles to background remote write-through tasks launched within a BackgroundRemoteWriteScope.
//! `tasks` (weak) allows promote() to lift still-queued tasks into the required-write queue without extending task
//! lifetimes; `tickets` allows callers to wait on and verify per-leg success even after tasks complete.
struct BackgroundRemoteWrites
{
    std::vector<std::weak_ptr<RemoteIoTask>> tasks;
    std::vector<RemoteIoTicket> tickets;
};

//! Marks remote writes launched on this thread within its lifetime as background write-through work.
class BackgroundRemoteWriteScope
{
public:
    explicit BackgroundRemoteWriteScope(BackgroundRemoteWrites& writes) noexcept;
    ~BackgroundRemoteWriteScope() noexcept;

    BackgroundRemoteWriteScope(BackgroundRemoteWriteScope const&) = delete;
    BackgroundRemoteWriteScope& operator=(BackgroundRemoteWriteScope const&) = delete;
    BackgroundRemoteWriteScope(BackgroundRemoteWriteScope&&) = delete;
    BackgroundRemoteWriteScope& operator=(BackgroundRemoteWriteScope&&) = delete;

private:
    BackgroundRemoteWrites* mPrevious{nullptr};
};

//! Per-StorageManager asynchronous worker pool for host-concluded (NIXL) remote cache transfers.
//!
//! Preserves CUDA stream ordering without stalling the caller thread:
//!   1. `cuStreamAddCallback` queues the task with the stream status, even on a device error.
//!      The callback does not allocate or call CUDA. The migration stream must be outside graph capture.
//!   2. `cuStreamWaitValue64` (with host-wait fallback, resolved per CUDA context) stalls downstream GPU work on the
//!      same stream until the worker concludes the transfer, executes an outer-shareable memory barrier on aarch64,
//!      and publishes the ticket.
//!   3. Worker threads serve three priority queues: reads (restores) > required writes > background write-through,
//!      with aging so required writes are not starved by sustained reads.
//!   4. Helper and CUDA callback threads call zero CUDA APIs (including indirect logger/destructor paths): logger
//!      configuration is initialized without CUDA at worker startup, our own logs are deferred to the main thread, and
//!      StagingBuffer destruction is deferred to StorageManager's main-thread reap paths.
//!   5. Workers publish the ticket on CUDA and transfer failures. Device errors do not fail the client.
//!      A timed-out transfer keeps its staging lease until it quiesces or the manager abandons it.
class RemoteIoPool
{
public:
    //! Initialize the shared ticket ring. Return false on pinned memory exhaustion and retry on the next call.
    [[nodiscard]] static bool completionFlagsAvailable();

    explicit RemoteIoPool(int numWorkers);
    ~RemoteIoPool();

    RemoteIoPool(RemoteIoPool const&) = delete;
    RemoteIoPool& operator=(RemoteIoPool const&) = delete;
    RemoteIoPool(RemoteIoPool&&) = delete;
    RemoteIoPool& operator=(RemoteIoPool&&) = delete;

    //! Whether the calling thread is inside a BackgroundRemoteWriteScope.
    [[nodiscard]] static bool inBackgroundWriteScope() noexcept;

    [[nodiscard]] int numWorkers() const noexcept
    {
        return static_cast<int>(mWorkers.size());
    }

    //! Approximate bytes of background write-through tasks currently queued or executing.
    [[nodiscard]] size_t backgroundWriteBytes() const noexcept
    {
        return mBackgroundWriteBytes.load(std::memory_order_relaxed);
    }

    //! Enqueue an asynchronous remote transfer onto the pool via cuStreamAddCallback on \p stream, returning its
    //! completion ticket and per-leg success handle in \p outTicket without emitting the stream wait yet.
    //! All allocations and queue/reap node preallocations occur before reserving the process-global ticket, and any
    //! post-admission failure rolls back and publishes the ticket so ring wraparound can never stall.
    //! Increments `stagingHandle->activeOwners` when accepted.
    [[nodiscard]] CUresult enqueueOnStream(RemoteMemClient& client, bool write, std::vector<RemoteIo> ios,
        size_t pageBytes, int64_t timeoutMs, CUstream stream, std::shared_ptr<AsyncRemoteStagingHandle> stagingHandle,
        RemoteIoTicket& outTicket);

    //! Emit cuStreamWaitValue64 (with host-wait fallback) on \p stream for a ticket returned by enqueueOnStream().
    [[nodiscard]] CUresult waitOnStream(CUstream stream, uint64_t ticket) const;

    //! Block the caller thread until \p ticket has been published by its worker.
    void waitOnHost(uint64_t ticket) const noexcept;

    //! Wait for one transfer without throwing during staging cleanup.
    [[nodiscard]] RemoteIoResult waitForResult(RemoteIoTicket const& sub) const noexcept;

    //! Wait for every transfer, including those after the first error.
    [[nodiscard]] RemoteIoResult waitForAll(std::span<RemoteIoTicket const> tickets) const noexcept;

    //! Non-blocking check that every leg in \p writes recorded success (call after its readyEvent completed).
    [[nodiscard]] bool allSucceeded(BackgroundRemoteWrites const& writes) const noexcept;

    //! Convenience wrapper calling enqueueOnStream() followed immediately by waitOnStream().
    [[nodiscard]] CUresult launch(RemoteMemClient& client, bool write, std::vector<RemoteIo> ios, size_t pageBytes,
        int64_t timeoutMs, CUstream stream, std::shared_ptr<AsyncRemoteStagingHandle> stagingHandle,
        RemoteIoTicket* outTicket = nullptr);

    //! Lift queued background tasks in \p writes into the required-write queue and interrupt any testing delay.
    void promote(BackgroundRemoteWrites const& writes) noexcept;

    //! Lift all queued background tasks into the required-write queue (used before waiting on staging pressure).
    void promoteAllBackground() noexcept;

    //! Drain and return staging handles whose remote transfers have quiesced, ready to be retired on the main thread.
    [[nodiscard]] std::list<std::shared_ptr<AsyncRemoteStagingHandle>> takeReapableStaging() noexcept;

    //! Drain and return timed-out unquiesced transfers so StorageManager can splice them without allocating.
    [[nodiscard]] std::list<UnquiescedRemoteTransfer> takeUnquiescedTransfers() noexcept;

    //! Drain the count of tasks skipped because their staging buffer was quarantined, for main-thread warning logs.
    [[nodiscard]] size_t takeQuarantinedSkipCount() noexcept;

    //! Block until at least one staging handle becomes reapable or all launched tasks have completed.
    //! Returns false immediately if no tasks are active and no handles are queued to reap.
    [[nodiscard]] bool waitForReapableOrIdle();

    //! Block until all launched tasks (including stream callbacks not yet fired) complete.
    void waitIdle();

    //! Wait for all launched tasks to finish, then stop and join worker threads.
    void drainAndStop();

    //! Bounded variant for poisoned destructors when the transport may still block.
    //! Returns true if all workers were cleanly joined; false if tasks remained stuck past \p timeout (caller must
    //! leak the pool and any memory workers may still reference).
    [[nodiscard]] bool tryDrainAndStop(std::chrono::milliseconds timeout);

    //! Test hook: delay background write-through tasks before submission (woken immediately by promote()).
    void setBackgroundWriteDelayForTesting(std::chrono::nanoseconds delay);

    //! Test hook: fail the next \p count asynchronous write tasks without touching the transport.
    void injectWriteFailuresForTesting(size_t count) noexcept;

    //! Test hook: force the next \p count enqueueOnStream() calls (after \p skip successful calls) to fail at
    //! cuStreamAddCallback after ticket admission.
    void injectAdmissionFailuresForTesting(size_t count, size_t skip = 0) noexcept;

    //! Simulate a device fault after successful callback registration on the next submission from this thread.
    static void injectCallbackErrorForTesting() noexcept;

    //! Test hook: force the next \p count waitOnStream() calls (after \p skip successful calls) to fail.
    void injectWaitFailuresForTesting(size_t count, size_t skip = 0) noexcept;

    //! Test hook: force waitOnStream() to use fallbackHostWaitCallback instead of cuStreamWaitValue64.
    static void setForceHostWaitFallbackForTesting(bool force) noexcept;

private:
    static void CUDA_CB hostSubmitCallback(CUstream stream, CUresult status, void* userData) noexcept;
    void enqueueNode(std::list<std::shared_ptr<RemoteIoTask>>& node) noexcept;
    void workerLoop();
    void executeTask(std::shared_ptr<RemoteIoTask> const& task, bool workerLoggerInitFailed) noexcept;
    bool consumeInjectedWriteFailure() noexcept;
    bool consumeInjectedAdmissionFailure() noexcept;
    bool consumeInjectedWaitFailure() const noexcept;

    common::Logger::ThreadInitConfig mLoggerConfig;

    std::mutex mMutex;
    std::condition_variable mCv;
    std::list<std::shared_ptr<RemoteIoTask>> mReads;
    std::list<std::shared_ptr<RemoteIoTask>> mWrites;
    std::list<std::shared_ptr<RemoteIoTask>> mBackground;
    bool mStopping{false};
    bool mServedAgedTask{false};
    std::atomic<uint64_t> mPromoteAllGeneration{0};
    std::chrono::nanoseconds mBackgroundDelay{0};

    // Guarded by mReapMutex; never acquired while holding mMutex (and vice versa).
    std::mutex mReapMutex;
    std::condition_variable mReapCv;
    size_t mActiveTasks{0};
    std::list<std::shared_ptr<AsyncRemoteStagingHandle>> mReapableHandles;
    std::list<UnquiescedRemoteTransfer> mUnquiescedTransfers;

    std::atomic<size_t> mBackgroundWriteBytes{0};
    std::atomic<size_t> mInjectedWriteFailures{0};
    std::atomic<size_t> mInjectedAdmissionSkips{0};
    std::atomic<size_t> mInjectedAdmissionFailures{0};
    mutable std::atomic<size_t> mInjectedWaitSkips{0};
    mutable std::atomic<size_t> mInjectedWaitFailures{0};
    std::atomic<size_t> mQuarantinedSkips{0};
    std::vector<std::thread> mWorkers;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
