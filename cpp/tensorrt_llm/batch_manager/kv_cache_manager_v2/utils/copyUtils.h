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

#include "kv_cache_manager_v2/common.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cuda.h>
#include <functional>
#include <memory>
#include <mutex>
#include <sys/types.h>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

template <typename DstAddr, typename SrcAddr>
struct Task
{
    DstAddr dst;
    SrcAddr src;
};

//! Completion status of an asynchronous disk transfer.
enum class DiskReadStatus : int
{
    kPending = 0,
    kOk = 1,
    kFailed = 2,
};

//! Cumulative and instantaneous disk I/O counters since the last drain.
struct DiskIoStats
{
    uint64_t readBytes = 0;
    uint64_t writeBytes = 0;
    uint64_t requiredWriteBytes = 0;
    uint64_t backgroundWriteBytes = 0;
    uint64_t readOps = 0;
    uint64_t writeOps = 0;
    uint64_t readErrors = 0;
    uint64_t writeErrors = 0;
    uint64_t busyTimeNs = 0;
    uint64_t queueDepth = 0;
    uint64_t pendingWriteBytes = 0;
    uint64_t reserveEvictedPages = 0;
    uint64_t reserveDeferredPages = 0;
    uint64_t failedPages = 0;

    [[nodiscard]] bool operator==(DiskIoStats const& other) const noexcept = default;
};

//! Thread-safe completion handle for one disk transfer batch.
class DiskIoTicket
{
public:
    using CompletionCallback = std::function<void(DiskReadStatus, int)>;

    explicit DiskIoTicket(bool awaitingCudaActivation = false) noexcept
        : mAwaitingCudaActivation(awaitingCudaActivation)
    {
    }

    DiskIoTicket(DiskIoTicket const&) = delete;
    DiskIoTicket& operator=(DiskIoTicket const&) = delete;

    [[nodiscard]] DiskReadStatus query() const noexcept
    {
        return static_cast<DiskReadStatus>(mStatus.load(std::memory_order_acquire));
    }

    DiskReadStatus wait() const noexcept;

    [[nodiscard]] int error() const noexcept
    {
        return mError.load(std::memory_order_acquire);
    }

    //! Marks that any CUDA host-function activation for this ticket has started, so completion now depends only on
    //! host I/O workers and must not be abandoned early on a sticky CUDA context error.
    void markCudaActivated() noexcept
    {
        mAwaitingCudaActivation.store(false, std::memory_order_release);
    }

    //! Registers a callback that runs when the transfer finishes, or immediately if already finished.
    void onComplete(CompletionCallback cb);

    //! Moves the ticket out of kPending, runs all registered callbacks, and notifies waiters.
    void complete(DiskReadStatus status, int err = 0) noexcept;

    [[nodiscard]] static std::shared_ptr<DiskIoTicket> makeCompleted(
        DiskReadStatus status = DiskReadStatus::kOk, int err = 0);

private:
    std::atomic<int> mStatus{static_cast<int>(DiskReadStatus::kPending)};
    std::atomic<int> mError{0};
    std::atomic<bool> mAwaitingCudaActivation{false};
    mutable std::mutex mMutex;
    mutable std::condition_variable mCv;
    bool mCompleting{false};
    std::vector<CompletionCallback> mCallbacks;
};

//! Reads or writes \p size bytes at \p pos and retries on EINTR and short transfers.
//! Returns 0 on success or a non-zero errno; unexpected EOF before \p size bytes returns EIO.
[[nodiscard]] int diskReadAll(int fd, ssize_t pos, void* data, ssize_t size) noexcept;
[[nodiscard]] int diskWriteAll(int fd, ssize_t pos, void const* data, ssize_t size) noexcept;

//! Process-wide: run host <-> disk copies on a pool of \p numThreads threads. The first nonzero call sizes it.
void configureAsyncDiskIo(size_t numThreads) noexcept;

//! Whether the last write to the disk page at (\p fd, \p pos) failed; reports each failure once. A disk copy made by
//! a failed write holds stale bytes and must not be reused.
[[nodiscard]] bool consumeFailedDiskWrite(int fd, ssize_t pos) noexcept;

//! Testing only: make the next \p count disk write pieces fail without writing.
void injectDiskWriteFailuresForTesting(uint64_t count) noexcept;

//! Testing only: make the next \p readFailures read pieces and \p writeFailures write pieces fail with EIO.
void injectDiskIoFaultsForTesting(uint64_t readFailures, uint64_t writeFailures) noexcept;

//! Testing only: pause or resume dispatching new pieces on the async disk I/O pool.
void setDiskIoPausedForTesting(bool paused) noexcept;

//! Testing only: the async I/O pool starts a background write piece only once it has been queued for \p seconds (0:
//! no delay). Promoted pieces are required writes and are not delayed.
void delayBackgroundDiskWritesForTesting(double seconds) noexcept;

//! Whether host <-> disk copies run on the async I/O pool (configureAsyncDiskIo started it).
[[nodiscard]] bool asyncDiskIoEnabled() noexcept;

//! Returns and resets process-wide disk I/O pool counters; queueDepth and pendingWriteBytes report current values.
[[nodiscard]] DiskIoStats getAndResetDiskIoPoolStats() noexcept;

//! Bytes of disk write and disk-to-disk copy transfers submitted and not yet completed.
[[nodiscard]] uint64_t pendingDiskWriteBytes() noexcept;

//! Background writes issued in one BackgroundDiskWriteScope on the async I/O pool. It does not keep them alive: once a
//! write has finished, it is gone from here.
struct BackgroundDiskWrites;

//! While an instance is alive, host-to-disk copies issued by this thread are background writes. The I/O pool serves
//! them after reads and required writes. Write-through copies use this: they only save a later write.
class BackgroundDiskWriteScope
{
public:
    BackgroundDiskWriteScope() noexcept;
    ~BackgroundDiskWriteScope();
    BackgroundDiskWriteScope(BackgroundDiskWriteScope const&) = delete;
    BackgroundDiskWriteScope& operator=(BackgroundDiskWriteScope const&) = delete;

    //! The background writes issued so far in this scope, or null if there are none (no async I/O pool).
    [[nodiscard]] std::shared_ptr<BackgroundDiskWrites const> takeWrites();

private:
    BackgroundDiskWrites* mPrevious;
    std::unique_ptr<BackgroundDiskWrites> mWrites;
};

//! A required write now depends on \p writes (an eviction takes their disk slots back), so serve their pieces not
//! yet started as required writes instead of background ones.
void promoteBackgroundDiskWrites(BackgroundDiskWrites const& writes) noexcept;

//! Bytes of background writes that may still be issued: 0 without the async I/O pool, otherwise what is left under
//! a process-wide cap on background bytes issued and not yet written.
[[nodiscard]] size_t backgroundDiskWriteBudget() noexcept;

//! Returns true after a sticky CUDA context error occurs while waiting on disk host callbacks.
[[nodiscard]] bool isDiskIoContextDead() noexcept;

//! Call before closing a disk pool file to wait for all queued, pending-activation, and running pieces.
//! The pool is process-wide, so this also waits for other managers' pieces.
//! Returns true when all in-flight I/O finishes, or false when a sticky CUDA context error stops waiting.
bool waitForDiskIo() noexcept;

//! Fenced disk transfers where the stream waits on completion via cuStreamWaitValue64 or a host callback.
CUresult copyDiskToDisk(std::vector<Task<DiskAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept;
CUresult copyDiskToHost(std::vector<Task<MemAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept;
CUresult copyHostToDisk(std::vector<Task<DiskAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept;

CUresult copyDiskToDisk(std::vector<Task<DiskAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream,
    std::shared_ptr<DiskIoTicket>* outTicket) noexcept;
CUresult copyDiskToHost(std::vector<Task<MemAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream,
    std::shared_ptr<DiskIoTicket>* outTicket) noexcept;
CUresult copyHostToDisk(std::vector<Task<DiskAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream,
    std::shared_ptr<DiskIoTicket>* outTicket) noexcept;

//! Unfenced disk transfers that report completion through a DiskIoTicket without stalling \p stream.
//! With the async pool and a non-null \p stream, a cuLaunchHostFunc activates work after prior stream ops complete.
//! Without the async pool and with a non-null \p stream, the transfer runs synchronously in a host callback.
//! When \p stream is nullptr, the transfer runs directly without CUDA calls.
[[nodiscard]] std::shared_ptr<DiskIoTicket> copyDiskToHostUnfenced(
    std::vector<Task<MemAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream = nullptr);
[[nodiscard]] std::shared_ptr<DiskIoTicket> copyHostToDiskUnfenced(std::vector<Task<DiskAddress, MemAddress>> tasks,
    ssize_t numBytes, CUstream stream = nullptr, bool isBackground = false);
[[nodiscard]] std::shared_ptr<DiskIoTicket> copyDiskToDiskUnfenced(std::vector<Task<DiskAddress, DiskAddress>> tasks,
    ssize_t numBytes, CUstream stream = nullptr, bool isBackground = false);

CUresult copyHostToHost(std::vector<Task<MemAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept;
CUresult copyHostToDevice(std::vector<Task<MemAddress, MemAddress>> const& tasks, ssize_t numBytes, CUstream stream);
CUresult copyDeviceToHost(std::vector<Task<MemAddress, MemAddress>> const& tasks, ssize_t numBytes, CUstream stream);
CUresult copyDeviceToDevice(std::vector<Task<MemAddress, MemAddress>> const& tasks, ssize_t numBytes, CUstream stream);

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
