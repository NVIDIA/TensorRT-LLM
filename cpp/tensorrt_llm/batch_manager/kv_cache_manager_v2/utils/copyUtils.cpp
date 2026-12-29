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

#include "kv_cache_manager_v2/utils/copyUtils.h"
#include "kv_cache_manager_v2/utils/diskIoCore.h"
#include "kv_cache_manager_v2/utils/poison.h"
#include "tensorrt_llm/common/logger.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{

constexpr size_t kMaxBackgroundDiskWriteBytes = size_t{1} << 30;
constexpr uint64_t kNumCompletionFlags = uint64_t{1} << 16;

std::atomic<size_t> gAsyncDiskIoThreads{0};
std::atomic<size_t> gBackgroundDiskWriteBytes{0};
thread_local BackgroundDiskWrites* tBackgroundDiskWrites = nullptr;
thread_local bool tLastDiskPreflightRejected = false;

// Intentionally leaked process-wide singletons: detached I/O workers may still touch them during static destruction.
std::atomic<DiskIoPoolCore*> gDiskIoPool{nullptr};

bool canInstanceStage(std::shared_ptr<DiskWriteBehindInstance> const& inst) noexcept
{
    return inst != nullptr && inst->active.load(std::memory_order_acquire)
        && inst->effectiveLimit.load(std::memory_order_acquire) > 0;
}

bool matchTransferWritePos(void const* owner, int fd, ssize_t pos) noexcept
{
    auto const* transfer = static_cast<DiskIoTransfer const*>(owner);
    for (auto const& w : transfer->writes)
    {
        if (w.fd == fd && w.pos == pos)
        {
            return true;
        }
    }
    return false;
}

struct SyncHostToDiskTask
{
    DiskAddress dst;
    MemAddress src;
    uint64_t fileGeneration = 0;
    std::shared_ptr<DiskPageSlotState> slot;
    uint64_t writeSeq = 0;
    std::shared_ptr<DiskFileHandle> fileHandle;
};

struct SyncHostToDiskData
{
    std::vector<SyncHostToDiskTask> tasks;
    ssize_t numBytes = 0;
    uint64_t submitOrder = 0;
    DiskInFlightUntrackedNodeSet inFlightUntrackedNodes;
    std::vector<DiskFileOpLease> fileOpLeases;

    void unlinkInFlightUntracked(bool notifyWaiters = true) noexcept
    {
        inFlightUntrackedNodes.unlinkAll(notifyWaiters);
    }
};

bool matchSyncHostToDiskPos(void const* owner, int fd, ssize_t pos) noexcept
{
    auto const* data = static_cast<SyncHostToDiskData const*>(owner);
    for (auto const& t : data->tasks)
    {
        if (t.dst.fd == fd && t.dst.pos == pos)
        {
            return true;
        }
    }
    return false;
}

struct SyncDiskToHostTask
{
    MemAddress dst;
    DiskAddress src;
    uint64_t fileGeneration = 0;
    std::shared_ptr<DiskFileHandle> fileHandle;
};

struct SyncDiskToHostData
{
    std::vector<SyncDiskToHostTask> tasks;
    ssize_t numBytes = 0;
    std::vector<DiskFileOpLease> fileOpLeases;
};

struct SyncDiskToDiskTask
{
    DiskAddress dst;
    DiskAddress src;
    uint64_t dstFileGeneration = 0;
    uint64_t srcFileGeneration = 0;
    std::shared_ptr<DiskPageSlotState> dstSlot;
    uint64_t dstWriteSeq = 0;
    std::shared_ptr<DiskFileHandle> dstFileHandle;
    std::shared_ptr<DiskFileHandle> srcFileHandle;
};

struct SyncDiskToDiskData
{
    std::vector<SyncDiskToDiskTask> tasks;
    ssize_t numBytes = 0;
    uint64_t submitOrder = 0;
    DiskInFlightUntrackedNodeSet inFlightUntrackedNodes;
    std::vector<DiskFileOpLease> fileOpLeases;

    void unlinkInFlightUntracked(bool notifyWaiters = true) noexcept
    {
        inFlightUntrackedNodes.unlinkAll(notifyWaiters);
    }
};

bool matchSyncDiskToDiskPos(void const* owner, int fd, ssize_t pos) noexcept
{
    auto const* data = static_cast<SyncDiskToDiskData const*>(owner);
    for (auto const& t : data->tasks)
    {
        if (t.dst.fd == fd && t.dst.pos == pos)
        {
            return true;
        }
    }
    return false;
}

template <typename DstAddr, typename SrcAddr>
struct UserData
{
    std::vector<Task<DstAddr, SrcAddr>> tasks;
    ssize_t numBytes;
};

struct CompletionFlags
{
    uint64_t* host = nullptr;
    CUdeviceptr device = 0;
    std::atomic<uint64_t> nextTicket{1};
};

static_assert(std::atomic_ref<uint64_t>::is_always_lock_free && sizeof(uint64_t) == 8,
    "host stores must land on the 8-byte word that cuStreamWaitValue64 polls");

std::atomic_ref<uint64_t> flagWord(CompletionFlags const& flags, uint64_t ticket) noexcept
{
    return std::atomic_ref<uint64_t>(flags.host[ticket % kNumCompletionFlags]);
}

CompletionFlags* completionFlags() noexcept;

DiskWriteBehindCore& diskWriteBehind() noexcept
{
    static auto* const instance = new DiskWriteBehindCore;
    return *instance;
}

DiskIoPoolCore& diskIoPool() noexcept
{
    return *gDiskIoPool.load(std::memory_order_acquire);
}

bool asyncDiskIo() noexcept
{
    return gAsyncDiskIoThreads.load(std::memory_order_acquire) > 0;
}

template <typename DataT>
void registerUntrackedNodesForBatch(DiskWriteBehindCore& wb, DataT& owner, uint64_t enqueueOrder,
    DiskInFlightUntrackedNode::MatchPosFn matchFn,
    std::vector<std::pair<int, std::shared_ptr<DiskFileHandle>>> const& distinctUntrackedFiles)
{
    owner.inFlightUntrackedNodes.registerForFiles(wb, &owner, enqueueOrder, matchFn, distinctUntrackedFiles);
}

CompletionFlags* completionFlags() noexcept
{
    static CompletionFlags* const instance = []() -> CompletionFlags*
    {
        CUdevice device;
        int supported = 0;
        if (cuCtxGetDevice(&device) != CUDA_SUCCESS
            || cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, device)
                != CUDA_SUCCESS
            || supported == 0)
        {
            TLLM_LOG_WARNING(
                "[kvCacheManagerV2Utils] 64-bit stream memory operations unavailable; disk I/O completes in the "
                "stream callback");
            return nullptr;
        }
        void* host = nullptr;
        if (cuMemHostAlloc(
                &host, kNumCompletionFlags * sizeof(uint64_t), CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP)
            != CUDA_SUCCESS)
        {
            TLLM_LOG_WARNING(
                "[kvCacheManagerV2Utils] cuMemHostAlloc for disk I/O flags failed; disk I/O completes "
                "in the stream callback");
            return nullptr;
        }
        std::fill_n(static_cast<uint64_t*>(host), kNumCompletionFlags, uint64_t{0});
        CUdeviceptr devicePtr = 0;
        if (cuMemHostGetDevicePointer(&devicePtr, host, 0) != CUDA_SUCCESS)
        {
            TLLM_LOG_WARNING(
                "[kvCacheManagerV2Utils] cuMemHostGetDevicePointer for disk I/O flags failed; disk I/O "
                "completes in the stream callback");
            cuMemFreeHost(host);
            return nullptr;
        }
        auto* flags = new (std::nothrow) CompletionFlags;
        if (flags == nullptr)
        {
            cuMemFreeHost(host);
            return nullptr;
        }
        flags->host = static_cast<uint64_t*>(host);
        flags->device = devicePtr;
        return flags;
    }();
    return instance;
}

void publishCompletionTicket(CompletionFlags const& flags, uint64_t ticket) noexcept
{
    std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(__aarch64__)
    asm volatile("dmb oshst" ::: "memory");
#endif
    auto word = flagWord(flags, ticket);
    word.store(ticket, std::memory_order_release);
    word.notify_all();
}

void signalCompletionFlagWithFlags(DiskIoTransfer& transfer, CompletionFlags const* flags) noexcept
{
    if (transfer.isRead && !transfer.ok.load(std::memory_order_acquire))
    {
        Poison::set("copyDiskToHost", "async disk read failed; refusing to expose stale or corrupt KV cache");
    }
    if (transfer.ticket != 0 && flags != nullptr)
    {
        publishCompletionTicket(*flags, transfer.ticket);
    }
}

void signalCompletionFlag(DiskIoTransfer& transfer) noexcept
{
    signalCompletionFlagWithFlags(transfer, completionFlags());
}

bool cancelDiskTransfer(
    std::shared_ptr<DiskIoTransfer> const& transfer, CompletionFlags const* flags, bool markFailed) noexcept
{
    if (transfer == nullptr)
    {
        return false;
    }
    auto expected = DiskIoTransfer::LaunchState::kPending;
    if (!transfer->launchState.compare_exchange_strong(
            expected, DiskIoTransfer::LaunchState::kCancelled, std::memory_order_acq_rel))
    {
        return false;
    }
    if (!transfer->isRead && transfer->writeBehind != nullptr)
    {
        for (auto const& w : transfer->writes)
        {
            bool const retired = w.fileHandle != nullptr && w.fileHandle->retired.load(std::memory_order_acquire);
            if (w.slot != nullptr)
            {
                transfer->writeBehind->cancelPreparedWrite(
                    w.slot, markFailed && !retired, w.writeSeq, transfer->numBytes);
            }
            else if (markFailed && !retired)
            {
                transfer->writeBehind->recordUntrackedWriteFailure(w.fd, w.fileGeneration, w.pos, transfer->submitOrder,
                    nullptr, /*isRepeatPiece=*/false, transfer->numBytes);
            }
        }
        size_t const unconsumed = transfer->unconsumedStagingBytes.exchange(0, std::memory_order_acq_rel);
        if (unconsumed > 0)
        {
            transfer->writeBehind->unreserveStaging(transfer->stagedInstance, unconsumed);
        }
    }
    transfer->unlinkInFlightUntracked(/*notifyWaiters=*/true);
    transfer->releaseFileOps();
    transfer->ok.store(false, std::memory_order_release);
    if (transfer->ticket != 0 && flags != nullptr)
    {
        publishCompletionTicket(*flags, transfer->ticket);
    }
    transfer->completed.store(true, std::memory_order_release);
    transfer->completed.notify_all();
    return true;
}

CUDA_CB void hostFnDiskToDiskCopy(CUstream, CUresult status, void* userData) noexcept
{
    auto const data = std::unique_ptr<SyncDiskToDiskData>(static_cast<SyncDiskToDiskData*>(userData));
    auto& wb = diskWriteBehind();
    if (status != CUDA_SUCCESS)
    {
        for (auto const& t : data->tasks)
        {
            bool const dstRetired
                = t.dstFileHandle != nullptr && t.dstFileHandle->retired.load(std::memory_order_acquire);
            if (t.dstSlot != nullptr)
            {
                wb.cancelPreparedWrite(t.dstSlot, /*markFailed=*/!dstRetired, t.dstWriteSeq, data->numBytes);
            }
            else if (!dstRetired)
            {
                wb.recordUntrackedWriteFailure(t.dst.fd, t.dstFileGeneration, t.dst.pos, data->submitOrder, nullptr,
                    /*isRepeatPiece=*/false, data->numBytes);
            }
        }
        data->unlinkInFlightUntracked(/*notifyWaiters=*/true);
        return;
    }
    std::vector<std::byte> buffer;
    try
    {
        buffer.resize(static_cast<size_t>(data->numBytes));
    }
    catch (...)
    {
        for (auto const& t : data->tasks)
        {
            bool const dstRetired
                = t.dstFileHandle != nullptr && t.dstFileHandle->retired.load(std::memory_order_acquire);
            if (t.dstSlot != nullptr)
            {
                wb.cancelPreparedWrite(t.dstSlot, /*markFailed=*/!dstRetired, t.dstWriteSeq, data->numBytes);
            }
            else if (!dstRetired)
            {
                wb.recordUntrackedWriteFailure(t.dst.fd, t.dstFileGeneration, t.dst.pos, data->submitOrder, nullptr,
                    /*isRepeatPiece=*/false, data->numBytes);
            }
        }
        data->unlinkInFlightUntracked(/*notifyWaiters=*/true);
        Poison::set("hostFnDiskToDiskCopy", "buffer allocation failed during disk-to-disk copy");
        TLLM_LOG_ERROR("[kvCacheManagerV2Utils] hostFnDiskToDiskCopy buffer allocation failed.\n");
        return;
    }

    bool allOk = true;
    for (auto const& t : data->tasks)
    {
        bool const srcRetired = t.srcFileHandle != nullptr && t.srcFileHandle->retired.load(std::memory_order_acquire);
        bool const readOk = !srcRetired
            && wb.readPageSync(t.src.fd, t.src.pos, buffer.data(), data->numBytes, t.srcFileHandle,
                /*leaseHeld=*/t.srcFileHandle != nullptr, t.srcFileGeneration);
        bool const dstRetired = t.dstFileHandle != nullptr && t.dstFileHandle->retired.load(std::memory_order_acquire);
        if (!readOk)
        {
            if (t.dstSlot != nullptr)
            {
                wb.cancelPreparedWrite(t.dstSlot, /*markFailed=*/!dstRetired, t.dstWriteSeq, data->numBytes);
            }
            else if (!dstRetired)
            {
                wb.recordUntrackedWriteFailure(t.dst.fd, t.dstFileGeneration, t.dst.pos, data->submitOrder, nullptr,
                    /*isRepeatPiece=*/false, data->numBytes);
            }
            allOk = false;
            continue;
        }
        if (dstRetired)
        {
            if (t.dstSlot != nullptr)
            {
                wb.cancelPreparedWrite(t.dstSlot, /*markFailed=*/false, t.dstWriteSeq, data->numBytes);
            }
            allOk = false;
            continue;
        }
        uint64_t const seq = t.dstWriteSeq != 0 ? t.dstWriteSeq : data->submitOrder;
        bool const writeOk = wb.writePageSync(t.dstSlot, t.dst.fd, t.dstFileGeneration, t.dst.pos, buffer.data(),
            data->numBytes, seq, t.dstFileHandle, /*leaseHeld=*/t.dstFileHandle != nullptr);
        if (!writeOk)
        {
            allOk = false;
        }
    }
    data->unlinkInFlightUntracked(/*notifyWaiters=*/true);
    if (!allOk)
    {
        Poison::set("hostFnDiskToDiskCopy", "disk-to-disk copy failed; refusing to expose stale or corrupt KV cache");
        TLLM_LOG_ERROR("[kvCacheManagerV2Utils] hostFnDiskToDiskCopy failed.\n");
    }
}

CUDA_CB void hostFnDiskToHostCopy(CUstream, CUresult status, void* userData) noexcept
{
    auto const data = std::unique_ptr<SyncDiskToHostData>(static_cast<SyncDiskToHostData*>(userData));
    if (status != CUDA_SUCCESS)
    {
        return;
    }
    auto& wb = diskWriteBehind();
    bool success = true;
    for (auto const& t : data->tasks)
    {
        bool const retired = t.fileHandle != nullptr && t.fileHandle->retired.load(std::memory_order_acquire);
        bool const ok = !retired
            && wb.readPageSync(t.src.fd, t.src.pos, reinterpret_cast<void*>(t.dst), data->numBytes, t.fileHandle,
                /*leaseHeld=*/t.fileHandle != nullptr, t.fileGeneration);
        success = success && ok;
    }
    if (!success)
    {
        Poison::set("hostFnDiskToHostCopy", "disk read failed; refusing to expose stale or corrupt KV cache");
        TLLM_LOG_ERROR("[kvCacheManagerV2Utils] hostFnDiskToHostCopy failed.\n");
    }
}

CUDA_CB void hostFnHostToDiskCopy(CUstream, CUresult status, void* userData) noexcept
{
    auto const data = std::unique_ptr<SyncHostToDiskData>(static_cast<SyncHostToDiskData*>(userData));
    auto& wb = diskWriteBehind();
    if (status != CUDA_SUCCESS)
    {
        for (auto const& t : data->tasks)
        {
            bool const retired = t.fileHandle != nullptr && t.fileHandle->retired.load(std::memory_order_acquire);
            if (t.slot != nullptr)
            {
                wb.cancelPreparedWrite(t.slot, /*markFailed=*/!retired, t.writeSeq, data->numBytes);
            }
            else if (!retired)
            {
                wb.recordUntrackedWriteFailure(t.dst.fd, t.fileGeneration, t.dst.pos, data->submitOrder, nullptr,
                    /*isRepeatPiece=*/false, data->numBytes);
            }
        }
        data->unlinkInFlightUntracked(/*notifyWaiters=*/true);
        return;
    }
    bool success = true;
    for (auto const& t : data->tasks)
    {
        bool const retired = t.fileHandle != nullptr && t.fileHandle->retired.load(std::memory_order_acquire);
        if (retired)
        {
            if (t.slot != nullptr)
            {
                wb.cancelPreparedWrite(t.slot, /*markFailed=*/false, t.writeSeq, data->numBytes);
            }
            success = false;
            continue;
        }
        uint64_t const seq = t.writeSeq != 0 ? t.writeSeq : data->submitOrder;
        bool const ok = wb.writePageSync(t.slot, t.dst.fd, t.fileGeneration, t.dst.pos,
            reinterpret_cast<void const*>(t.src), data->numBytes, seq, t.fileHandle,
            /*leaseHeld=*/t.fileHandle != nullptr);
        success = success && ok;
    }
    data->unlinkInFlightUntracked(/*notifyWaiters=*/true);
    if (!success)
    {
        TLLM_LOG_ERROR("[kvCacheManagerV2Utils] hostFnHostToDiskCopy failed.\n");
    }
}

CUDA_CB void hostFnHostToHostCopy(void* userData) noexcept
{
    using Data = UserData<MemAddress, MemAddress>;
    auto const data = std::unique_ptr<Data>(static_cast<Data*>(userData));
    for (auto const& t : data->tasks)
    {
        memcpy(reinterpret_cast<void*>(t.dst), reinterpret_cast<void const*>(t.src), data->numBytes);
    }
}

} // namespace

struct BackgroundDiskWrites
{
    std::vector<std::weak_ptr<DiskIoTransfer>> transfers;
};

namespace
{

struct DiskLaunch
{
    std::shared_ptr<DiskIoTransfer> transfer;
    CompletionFlags const* flags = nullptr;
};

CUDA_CB void hostFnSubmitDiskTransfer(CUstream, CUresult status, void* userData) noexcept
{
    std::unique_ptr<DiskLaunch> const launch(static_cast<DiskLaunch*>(userData));
    auto const& transfer = launch->transfer;
    if (status != CUDA_SUCCESS)
    {
        cancelDiskTransfer(transfer, launch->flags, /*markFailed=*/!transfer->isRead);
        return;
    }
    auto expected = DiskIoTransfer::LaunchState::kPending;
    if (!transfer->launchState.compare_exchange_strong(
            expected, DiskIoTransfer::LaunchState::kSubmitted, std::memory_order_acq_rel))
    {
        // Cancelled by launchDiskTransfer after both cuStreamWaitValue64 and the fallback wait failed.
        return;
    }
    diskIoPool().submit(transfer);
}

CUDA_CB void hostFnRunDiskTransfer(CUstream, CUresult status, void* userData) noexcept
{
    std::unique_ptr<DiskLaunch> const launch(static_cast<DiskLaunch*>(userData));
    auto const& transfer = launch->transfer;
    if (status != CUDA_SUCCESS)
    {
        cancelDiskTransfer(transfer, launch->flags, /*markFailed=*/!transfer->isRead);
        return;
    }
    diskIoPool().submit(transfer);
    transfer->wait();
}

CUDA_CB void hostFnWaitDiskTransfer(CUstream, CUresult, void* userData) noexcept
{
    std::unique_ptr<DiskLaunch> const launch(static_cast<DiskLaunch*>(userData));
    // Always wait for completion: if hostFnSubmitDiskTransfer cancelled on error, wait() returns
    // immediately; if it had already submitted to CPU diskIoPool before the stream faulted, waiting
    // guarantees worker threads finish touching caller host buffers before teardown.
    launch->transfer->wait();
}

template <typename CompleteFn, typename AddCallbackFn, typename WaitValue64Fn>
CUresult launchDiskTransferWithFlags(std::shared_ptr<DiskIoTransfer> const& transfer, CompletionFlags* flags,
    CUstream stream, bool* submittedOut, CompleteFn&& onComplete, AddCallbackFn&& addCallback,
    WaitValue64Fn&& waitValue64) noexcept
{
    if (submittedOut != nullptr)
    {
        *submittedOut = false;
    }
    try
    {
        // Complete all potentially throwing setup (callback assignment and stream-callback payloads)
        // before claiming a ring ticket or submitting callbacks so a bad_alloc leaves no half-installed state.
        transfer->onComplete = std::forward<CompleteFn>(onComplete);
        if (flags == nullptr)
        {
            auto launch = std::make_unique<DiskLaunch>(DiskLaunch{transfer, nullptr});
            CUresult const result = addCallback(stream, hostFnRunDiskTransfer, launch.get(), 0);
            if (result == CUDA_SUCCESS)
            {
                static_cast<void>(launch.release());
                if (submittedOut != nullptr)
                {
                    *submittedOut = true;
                }
            }
            return result;
        }
        auto submitLaunch = std::make_unique<DiskLaunch>(DiskLaunch{transfer, flags});
        auto waitLaunch = std::make_unique<DiskLaunch>(DiskLaunch{transfer, flags});
        uint64_t const ticket = flags->nextTicket.fetch_add(1);
        if (ticket > kNumCompletionFlags)
        {
            auto word = flagWord(*flags, ticket);
            for (uint64_t seen = word.load(std::memory_order_acquire); seen < ticket - kNumCompletionFlags;
                 seen = word.load(std::memory_order_acquire))
            {
                word.wait(seen, std::memory_order_acquire);
            }
        }
        transfer->ticket = ticket;
        if (CUresult const result = addCallback(stream, hostFnSubmitDiskTransfer, submitLaunch.get(), 0);
            result != CUDA_SUCCESS)
        {
            publishCompletionTicket(*flags, ticket);
            return result;
        }
        static_cast<void>(submitLaunch.release());
        CUresult const waitResult = waitValue64(stream,
            flags->device + (ticket % kNumCompletionFlags) * sizeof(uint64_t), ticket, CU_STREAM_WAIT_VALUE_GEQ);
        if (waitResult == CUDA_SUCCESS)
        {
            if (submittedOut != nullptr)
            {
                *submittedOut = true;
            }
            return CUDA_SUCCESS;
        }
        if (addCallback(stream, hostFnWaitDiskTransfer, waitLaunch.get(), 0) != CUDA_SUCCESS)
        {
            if (!cancelDiskTransfer(transfer, flags, /*markFailed=*/false))
            {
                // hostFnSubmitDiskTransfer already claimed kSubmitted or kCancelled; wait for completion
                // so caller buffers and ring ticket are settled before returning error.
                transfer->wait();
            }
            if (submittedOut != nullptr)
            {
                *submittedOut = true;
            }
            return waitResult;
        }
        static_cast<void>(waitLaunch.release());
        if (submittedOut != nullptr)
        {
            *submittedOut = true;
        }
        TLLM_LOG_WARNING(
            "[kvCacheManagerV2Utils] cuStreamWaitValue64 failed (%d); the stream waits for the disk transfer in a host "
            "callback",
            static_cast<int>(waitResult));
        return CUDA_SUCCESS;
    }
    catch (std::bad_alloc const&)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
}

CUresult launchDiskTransfer(
    std::shared_ptr<DiskIoTransfer> const& transfer, CUstream stream, bool* submittedOut = nullptr) noexcept
{
    return launchDiskTransferWithFlags(transfer, completionFlags(), stream, submittedOut, &signalCompletionFlag,
        &cuStreamAddCallback, &cuStreamWaitValue64);
}

} // namespace

bool asyncDiskIoEnabled() noexcept
{
    return asyncDiskIo();
}

BackgroundDiskWriteScope::BackgroundDiskWriteScope() noexcept
    : mPrevious(tBackgroundDiskWrites)
    , mWrites(new(std::nothrow) BackgroundDiskWrites)
{
    static thread_local BackgroundDiskWrites unrecorded;
    tBackgroundDiskWrites = mWrites ? mWrites.get() : &unrecorded;
}

BackgroundDiskWriteScope::~BackgroundDiskWriteScope()
{
    if (!mWrites)
    {
        tBackgroundDiskWrites->transfers.clear();
    }
    tBackgroundDiskWrites = mPrevious;
}

std::shared_ptr<BackgroundDiskWrites const> BackgroundDiskWriteScope::takeWrites()
{
    if (!mWrites || mWrites->transfers.empty())
    {
        return nullptr;
    }
    auto taken = std::make_shared<BackgroundDiskWrites>(std::move(*mWrites));
    mWrites->transfers.clear();
    return taken;
}

void promoteBackgroundDiskWrites(BackgroundDiskWrites const& writes) noexcept
{
    if (!asyncDiskIo())
    {
        return;
    }
    for (auto const& weak : writes.transfers)
    {
        if (auto transfer = weak.lock())
        {
            diskIoPool().promote(transfer);
        }
    }
}

size_t backgroundDiskWriteBudget() noexcept
{
    if (!asyncDiskIo())
    {
        return 0;
    }
    size_t const issued = gBackgroundDiskWriteBytes.load(std::memory_order_relaxed);
    return issued < kMaxBackgroundDiskWriteBytes ? kMaxBackgroundDiskWriteBytes - issued : 0;
}

std::shared_ptr<DiskWriteBehindInstance> registerDiskWriteBehindInstance(size_t requestedBytes)
{
    return diskWriteBehind().registerInstance(requestedBytes);
}

void unregisterDiskWriteBehindInstance(std::shared_ptr<DiskWriteBehindInstance> instance) noexcept
{
    diskWriteBehind().unregisterInstance(std::move(instance));
}

uint64_t registerDiskWriteBehindFile(int fd, std::shared_ptr<DiskWriteBehindInstance> const& instance)
{
    return diskWriteBehind().registerFile(fd, instance);
}

std::shared_ptr<DiskFileHandle> registerDiskWriteBehindOwnedFile(
    int fd, std::shared_ptr<DiskWriteBehindInstance> const& instance)
{
    return diskWriteBehind().registerOwnedFile(fd, instance);
}

DiskEmergencyBitmapReservation prepareDiskWriteBehindFileSlots(
    std::shared_ptr<DiskFileHandle> const& handle, size_t slotSize, size_t slotCount)
{
    return diskWriteBehind().prepareFileSlots(handle, slotSize, slotCount);
}

void commitDiskWriteBehindFileSlots(
    std::shared_ptr<DiskFileHandle> const& handle, DiskEmergencyBitmapReservation& reservation) noexcept
{
    diskWriteBehind().commitFileSlots(handle, reservation);
}

void reserveDiskWriteBehindFileSlots(std::shared_ptr<DiskFileHandle> const& handle, size_t slotSize, size_t slotCount)
{
    diskWriteBehind().reserveFileSlots(handle, slotSize, slotCount);
}

void retireDiskWriteBehindFile(std::shared_ptr<DiskFileHandle> const& handle) noexcept
{
    diskWriteBehind().retireFile(handle);
}

void unregisterDiskWriteBehindFile(int fd, uint64_t fileGeneration) noexcept
{
    diskWriteBehind().unregisterFile(fd, fileGeneration);
}

void discardDiskWriteBehindPages(int fd, ssize_t minPos, uint64_t fileGeneration) noexcept
{
    diskWriteBehind().discardPages(fd, minPos, fileGeneration);
    if (asyncDiskIo())
    {
        diskIoPool().purgeRetiredFlushes();
    }
}

size_t diskWriteBehindProcessCapacityBytes() noexcept
{
    return diskWriteBehind().processCapacityBytes();
}

DiskWriteBehindHostBudgetSnapshot diskWriteBehindHostBudgetSnapshot() noexcept
{
    return diskWriteBehind().hostBudgetSnapshot();
}

bool isDiskPageKnownFailed(int fd, ssize_t pos) noexcept
{
    return diskWriteBehind().isKnownFailedForRead(fd, pos);
}

bool consumeLastDiskPreflightRejected() noexcept
{
    bool const rejected = tLastDiskPreflightRejected;
    tLastDiskPreflightRejected = false;
    return rejected;
}

bool consumeFailedDiskWrite(int fd, ssize_t pos) noexcept
{
    return diskWriteBehind().consumeFailedWrite(fd, pos);
}

void injectDiskWriteFailuresForTesting(uint64_t count) noexcept
{
    setInjectedDiskWriteFailures(count);
}

void delayBackgroundDiskWritesForTesting(double seconds) noexcept
{
    if (asyncDiskIo())
    {
        diskIoPool().delayBackground(std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(seconds > 0 ? seconds : 0.0)));
    }
}

DiskIoWriteCapStats diskIoWriteCapStatsForTesting(bool reset) noexcept
{
    if (!asyncDiskIo())
    {
        return {};
    }
    return diskIoPool().writeCapStats(reset);
}

size_t setDiskIoMaxWriteThreadsForTesting(size_t maxWriters) noexcept
{
    if (!asyncDiskIo())
    {
        return 0;
    }
    return diskIoPool().setMaxWriters(maxWriters);
}

void holdDiskWritePiecesForTesting(double seconds) noexcept
{
    if (asyncDiskIo())
    {
        diskIoPool().holdWrites(std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(seconds > 0 ? seconds : 0.0)));
    }
}

size_t diskWriteBehindPagesForTesting() noexcept
{
    return diskWriteBehind().stagedPageCount();
}

DiskWriteBehindStats diskWriteBehindStatsForTesting(bool reset) noexcept
{
    return diskWriteBehind().stats(reset);
}

void setDiskWriteBehindForTesting(size_t bytes) noexcept
{
    diskWriteBehind().setCapacityForTesting(bytes);
}

void delayDiskWriteBehindFlushesForTesting(double seconds) noexcept
{
    if (asyncDiskIo())
    {
        diskIoPool().delayFlushes(std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(seconds > 0 ? seconds : 0.0)));
    }
}

void waitForDiskIo() noexcept
{
    if (asyncDiskIo())
    {
        diskIoPool().waitIdle();
    }
}

void waitForDiskFileIo(std::shared_ptr<DiskFileHandle> const& handle) noexcept
{
    if (handle == nullptr)
    {
        waitForDiskIo();
        return;
    }
    if (asyncDiskIo())
    {
        diskIoPool().waitFileIdle(handle);
        return;
    }
    handle->waitOpsIdle();
}

bool configureAsyncDiskIo(size_t numThreads) noexcept
{
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    if (size_t const current = gAsyncDiskIoThreads.load(); current != 0)
    {
        if (current != numThreads)
        {
            TLLM_LOG_WARNING(
                "[kvCacheManagerV2Utils] async disk I/O already uses %zu threads for this process; ignoring a request "
                "for %zu",
                current, numThreads);
        }
        return true;
    }
    if (numThreads == 0)
    {
        return false;
    }
    auto* pool = gDiskIoPool.load();
    if (pool == nullptr)
    {
        pool = new (std::nothrow) DiskIoPoolCore;
        if (pool == nullptr)
        {
            return false;
        }
        pool->setWriteBehind(&diskWriteBehind());
        gDiskIoPool.store(pool, std::memory_order_release);
    }
    size_t const maxWriters = parseDiskIoMaxWriteThreadsEnv();
    size_t const started = pool->start(numThreads, maxWriters, /*detach=*/true);
    if (started == 0)
    {
        TLLM_LOG_WARNING("[kvCacheManagerV2Utils] no disk I/O thread started; using synchronous disk I/O");
        return false;
    }
    gAsyncDiskIoThreads.store(started, std::memory_order_release);
    TLLM_LOG_INFO("[kvCacheManagerV2Utils] async disk I/O: threads=%zu max_write_threads=%zu", started, maxWriters);
    return true;
}

namespace
{
struct ResolvedFileCache
{
    int lastFd = -1;
    uint64_t lastGen = 0;
    std::shared_ptr<DiskWriteBehindInstance> lastInst;
    std::shared_ptr<DiskFileHandle> lastHandle;

    void resolve(DiskWriteBehindCore const& wb, int fd) noexcept
    {
        if (fd != lastFd)
        {
            lastFd = fd;
            lastHandle = wb.resolveFileHandle(fd);
            if (lastHandle != nullptr)
            {
                lastGen = lastHandle->fileGeneration;
                lastInst = lastHandle->instance;
            }
            else
            {
                lastGen = 0;
                lastInst.reset();
            }
        }
    }
};

void appendDistinctHandle(std::vector<std::pair<int, std::shared_ptr<DiskFileHandle>>>& list, int fd,
    std::shared_ptr<DiskFileHandle> const& handle)
{
    int const key = handle != nullptr ? fd : -1;
    for (auto const& item : list)
    {
        if (item.first == key && item.second.get() == handle.get())
        {
            return;
        }
    }
    list.emplace_back(key, handle);
}

bool acquireUniqueFileOpLease(std::vector<DiskFileOpLease>& leases, std::shared_ptr<DiskFileHandle> const& handle)
{
    if (handle == nullptr)
    {
        return true;
    }
    for (auto const& existing : leases)
    {
        if (existing.handle() == handle.get())
        {
            return true;
        }
    }
    auto lease = DiskFileOpLease::tryAcquire(handle);
    if (!lease)
    {
        return false;
    }
    leases.push_back(std::move(lease));
    return true;
}
} // namespace

CUresult copyDiskToDisk(std::vector<Task<DiskAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept
{
    tLastDiskPreflightRejected = false;
    if (tasks.empty() || numBytes <= 0)
    {
        return CUDA_SUCCESS;
    }

    auto& wb = diskWriteBehind();
    bool const tracked = wb.hasTrackedState();
    std::vector<std::pair<std::shared_ptr<DiskPageSlotState>, uint64_t>> preparedSlots;
    auto rollbackPrepared = [&]() noexcept
    {
        for (auto const& [slot, seq] : preparedSlots)
        {
            if (slot != nullptr)
            {
                wb.cancelPreparedWrite(slot, /*markFailed=*/false, seq);
            }
        }
    };

    try
    {
        ResolvedFileCache srcCache;
        std::vector<std::shared_ptr<DiskFileHandle>> srcHandles;
        std::vector<uint64_t> srcGens;
        srcHandles.reserve(tasks.size());
        srcGens.reserve(tasks.size());
        for (auto const& task : tasks)
        {
            srcCache.resolve(wb, task.src.fd);
            if (tracked
                && !wb.preflightReadSourceResolved(
                    task.src.fd, task.src.pos, srcCache.lastGen, srcCache.lastInst, srcCache.lastHandle, numBytes))
            {
                tLastDiskPreflightRejected = true;
                return CUDA_ERROR_UNKNOWN;
            }
            srcHandles.push_back(srcCache.lastHandle);
            srcGens.push_back(srcCache.lastGen);
        }

        auto data = std::make_unique<SyncDiskToDiskData>();
        data->numBytes = numBytes;
        data->submitOrder = wb.nextOrderSeq();
        data->tasks.reserve(tasks.size());
        bool const forceSlot = injectedDiskWriteFailuresRemaining() > 0;
        size_t const processCap = wb.processCapacityBytes();
        ResolvedFileCache dstCache;
        std::vector<std::pair<int, std::shared_ptr<DiskFileHandle>>> untrackedDstHandles;

        if (!forceSlot && processCap == 0 && !tracked)
        {
            for (size_t i = 0; i < tasks.size(); ++i)
            {
                auto const& task = tasks[i];
                dstCache.resolve(wb, task.dst.fd);
                appendDistinctHandle(untrackedDstHandles, task.dst.fd, dstCache.lastHandle);
                data->tasks.push_back(SyncDiskToDiskTask{
                    task.dst, task.src, dstCache.lastGen, srcGens[i], nullptr, 0, dstCache.lastHandle, srcHandles[i]});
            }
        }
        else
        {
            preparedSlots.reserve(tasks.size());
            for (size_t i = 0; i < tasks.size(); ++i)
            {
                auto const& task = tasks[i];
                dstCache.resolve(wb, task.dst.fd);
                if (!forceSlot && wb.isCleanZeroQuotaInstance(dstCache.lastInst))
                {
                    appendDistinctHandle(untrackedDstHandles, task.dst.fd, dstCache.lastHandle);
                    data->tasks.push_back(SyncDiskToDiskTask{task.dst, task.src, dstCache.lastGen, srcGens[i], nullptr,
                        0, dstCache.lastHandle, srcHandles[i]});
                    continue;
                }
                bool const requireSlot = forceSlot || canInstanceStage(dstCache.lastInst);
                uint64_t writeSeq = 0;
                auto slot = wb.prepareWriteSlotResolved(task.dst.fd, task.dst.pos, requireSlot, dstCache.lastGen,
                    dstCache.lastInst, dstCache.lastHandle, &writeSeq);
                if (slot != nullptr)
                {
                    preparedSlots.emplace_back(slot, writeSeq);
                }
                else
                {
                    appendDistinctHandle(untrackedDstHandles, task.dst.fd, dstCache.lastHandle);
                }
                data->tasks.push_back(SyncDiskToDiskTask{task.dst, task.src, dstCache.lastGen, srcGens[i],
                    std::move(slot), writeSeq, dstCache.lastHandle, srcHandles[i]});
            }
        }
        registerUntrackedNodesForBatch(wb, *data, data->submitOrder, &matchSyncDiskToDiskPos, untrackedDstHandles);
        for (auto const& t : data->tasks)
        {
            if (!acquireUniqueFileOpLease(data->fileOpLeases, t.srcFileHandle)
                || !acquireUniqueFileOpLease(data->fileOpLeases, t.dstFileHandle))
            {
                data->unlinkInFlightUntracked(/*notifyWaiters=*/true);
                rollbackPrepared();
                return CUDA_ERROR_UNKNOWN;
            }
        }

        CUresult const result = cuStreamAddCallback(stream, hostFnDiskToDiskCopy, data.get(), 0);
        if (result == CUDA_SUCCESS)
        {
            static_cast<void>(data.release());
            return CUDA_SUCCESS;
        }
        data->unlinkInFlightUntracked(/*notifyWaiters=*/true);
        rollbackPrepared();
        return result;
    }
    catch (std::bad_alloc const&)
    {
        rollbackPrepared();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
}

CUresult copyDiskToHost(std::vector<Task<MemAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept
{
    tLastDiskPreflightRejected = false;
    if (tasks.empty() || numBytes <= 0)
    {
        return CUDA_SUCCESS;
    }

    auto& wb = diskWriteBehind();
    bool const tracked = wb.hasTrackedState();
    try
    {
        if (asyncDiskIo())
        {
            auto transfer = std::make_shared<DiskIoTransfer>();
            transfer->isRead = true;
            transfer->writeBehind = &wb;
            transfer->reads.reserve(tasks.size());
            ResolvedFileCache srcCache;
            if (!tracked)
            {
                for (auto const& task : tasks)
                {
                    srcCache.resolve(wb, task.src.fd);
                    transfer->reads.push_back(DiskIoReadTask{reinterpret_cast<void*>(task.dst), task.src.fd,
                        task.src.pos, nullptr, srcCache.lastGen, srcCache.lastHandle});
                }
            }
            else
            {
                for (auto const& task : tasks)
                {
                    srcCache.resolve(wb, task.src.fd);
                    if (wb.isCleanZeroQuotaInstance(srcCache.lastInst))
                    {
                        transfer->reads.push_back(DiskIoReadTask{reinterpret_cast<void*>(task.dst), task.src.fd,
                            task.src.pos, nullptr, srcCache.lastGen, srcCache.lastHandle});
                        continue;
                    }
                    if (!wb.preflightReadSourceResolved(task.src.fd, task.src.pos, srcCache.lastGen, srcCache.lastInst,
                            srcCache.lastHandle, numBytes))
                    {
                        tLastDiskPreflightRejected = true;
                        return CUDA_ERROR_UNKNOWN;
                    }
                    auto pin = std::make_shared<DiskReadTaskPin>();
                    transfer->reads.push_back(DiskIoReadTask{reinterpret_cast<void*>(task.dst), task.src.fd,
                        task.src.pos, std::move(pin), srcCache.lastGen, srcCache.lastHandle});
                }
            }
            if (auto const leaseStatus = transfer->acquireFileOpsDetailed();
                leaseStatus != DiskIoTransfer::FileOpsAcquireStatus::kOk)
            {
                return leaseStatus == DiskIoTransfer::FileOpsAcquireStatus::kOutOfMemory ? CUDA_ERROR_OUT_OF_MEMORY
                                                                                         : CUDA_ERROR_UNKNOWN;
            }
            transfer->numBytes = numBytes;
            bool submitted = false;
            CUresult const result = launchDiskTransfer(transfer, stream, &submitted);
            if (result != CUDA_SUCCESS && !submitted)
            {
                transfer->releaseFileOps();
            }
            return result;
        }

        ResolvedFileCache srcCache;
        auto data = std::make_unique<SyncDiskToHostData>();
        data->numBytes = numBytes;
        data->tasks.reserve(tasks.size());
        for (auto const& task : tasks)
        {
            srcCache.resolve(wb, task.src.fd);
            if (tracked
                && !wb.preflightReadSourceResolved(
                    task.src.fd, task.src.pos, srcCache.lastGen, srcCache.lastInst, srcCache.lastHandle, numBytes))
            {
                tLastDiskPreflightRejected = true;
                return CUDA_ERROR_UNKNOWN;
            }
            data->tasks.push_back(SyncDiskToHostTask{task.dst, task.src, srcCache.lastGen, srcCache.lastHandle});
        }
        for (auto const& t : data->tasks)
        {
            if (!acquireUniqueFileOpLease(data->fileOpLeases, t.fileHandle))
            {
                return CUDA_ERROR_UNKNOWN;
            }
        }
        CUresult const result = cuStreamAddCallback(stream, hostFnDiskToHostCopy, data.get(), 0);
        if (result == CUDA_SUCCESS)
        {
            static_cast<void>(data.release());
        }
        return result;
    }
    catch (std::bad_alloc const&)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
}

namespace
{

template <typename LaunchFn>
CUresult copyHostToDiskImpl(
    std::vector<Task<DiskAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream, LaunchFn&& launchFn) noexcept
{
    if (tasks.empty() || numBytes <= 0)
    {
        return CUDA_SUCCESS;
    }

    auto& wb = diskWriteBehind();
    std::vector<std::pair<std::shared_ptr<DiskPageSlotState>, uint64_t>> preparedSlots;
    auto rollbackPrepared = [&]() noexcept
    {
        for (auto const& [slot, seq] : preparedSlots)
        {
            if (slot != nullptr)
            {
                wb.cancelPreparedWrite(slot, /*markFailed=*/false, seq);
            }
        }
    };

    try
    {
        bool const forceSlot = injectedDiskWriteFailuresRemaining() > 0;
        size_t const processCap = wb.processCapacityBytes();
        bool const tracked = wb.hasTrackedState();
        bool const pureZeroFastPath = !forceSlot && processCap == 0 && !tracked;

        if (asyncDiskIo())
        {
            auto transfer = std::make_shared<DiskIoTransfer>();
            transfer->isRead = false;
            transfer->writeBehind = &wb;
            transfer->numBytes = numBytes;
            transfer->submitOrder = wb.nextOrderSeq();
            transfer->writes.reserve(tasks.size());

            bool const isBackground = (tBackgroundDiskWrites != nullptr);
            size_t const totalBytes = static_cast<size_t>(numBytes) * tasks.size();
            std::vector<std::pair<int, std::shared_ptr<DiskFileHandle>>> untrackedHandles;

            if (pureZeroFastPath)
            {
                ResolvedFileCache cache;
                for (auto const& task : tasks)
                {
                    cache.resolve(wb, task.dst.fd);
                    appendDistinctHandle(untrackedHandles, task.dst.fd, cache.lastHandle);
                    transfer->writes.push_back(
                        DiskIoWriteTask{task.dst.fd, task.dst.pos, reinterpret_cast<void const*>(task.src),
                            cache.lastGen, nullptr, 0, {}, false, cache.lastHandle});
                }
            }
            else
            {
                ResolvedFileCache cache;
                cache.resolve(wb, tasks[0].dst.fd);
                bool singleFd = true;
                for (size_t i = 1; i < tasks.size(); ++i)
                {
                    if (tasks[i].dst.fd != cache.lastFd)
                    {
                        singleFd = false;
                        break;
                    }
                }

                auto const truncateStagedPrefix = [&](size_t keepCount) noexcept
                {
                    if (keepCount < transfer->stagedTaskCount)
                    {
                        size_t const droppedBytes
                            = (transfer->stagedTaskCount - keepCount) * static_cast<size_t>(numBytes);
                        transfer->stagedTaskCount = keepCount;
                        transfer->unconsumedStagingBytes.fetch_sub(droppedBytes, std::memory_order_acq_rel);
                        wb.unreserveStaging(transfer->stagedInstance, droppedBytes);
                    }
                };

                if (singleFd && !forceSlot && wb.isCleanZeroQuotaInstance(cache.lastInst))
                {
                    appendDistinctHandle(untrackedHandles, cache.lastFd, cache.lastHandle);
                    for (auto const& task : tasks)
                    {
                        transfer->writes.push_back(
                            DiskIoWriteTask{task.dst.fd, task.dst.pos, reinterpret_cast<void const*>(task.src),
                                cache.lastGen, nullptr, 0, {}, false, cache.lastHandle});
                    }
                }
                else if (singleFd)
                {
                    bool const instTracks = canInstanceStage(cache.lastInst);
                    if (!isBackground && instTracks)
                    {
                        size_t const stagedPages
                            = wb.tryReserveStagingPages(cache.lastInst, static_cast<size_t>(numBytes), tasks.size());
                        if (stagedPages > 0)
                        {
                            transfer->stagedTaskCount = stagedPages;
                            transfer->stagedInstance = cache.lastInst;
                            transfer->unconsumedStagingBytes.store(
                                stagedPages * static_cast<size_t>(numBytes), std::memory_order_relaxed);
                        }
                    }
                    bool const requireSlot = transfer->hasStagedTasks() || instTracks || forceSlot;
                    preparedSlots.reserve(tasks.size());
                    for (size_t i = 0; i < tasks.size(); ++i)
                    {
                        auto const& task = tasks[i];
                        uint64_t writeSeq = 0;
                        auto slot = wb.prepareWriteSlotResolved(task.dst.fd, task.dst.pos, requireSlot, cache.lastGen,
                            cache.lastInst, cache.lastHandle, &writeSeq);
                        if (slot != nullptr)
                        {
                            preparedSlots.emplace_back(slot, writeSeq);
                        }
                        else
                        {
                            truncateStagedPrefix(i);
                            appendDistinctHandle(untrackedHandles, task.dst.fd, cache.lastHandle);
                        }
                        transfer->writes.push_back(
                            DiskIoWriteTask{task.dst.fd, task.dst.pos, reinterpret_cast<void const*>(task.src),
                                cache.lastGen, std::move(slot), writeSeq, {}, false, cache.lastHandle});
                    }
                }
                else
                {
                    std::shared_ptr<DiskWriteBehindInstance> commonInst = cache.lastInst;
                    bool stagingEligible = !isBackground;
                    bool allCleanZero = !forceSlot;
                    std::vector<uint64_t> fileGens;
                    std::vector<std::shared_ptr<DiskWriteBehindInstance>> insts;
                    std::vector<std::shared_ptr<DiskFileHandle>> handles;
                    fileGens.reserve(tasks.size());
                    insts.reserve(tasks.size());
                    handles.reserve(tasks.size());
                    for (size_t i = 0; i < tasks.size(); ++i)
                    {
                        cache.resolve(wb, tasks[i].dst.fd);
                        if (cache.lastInst != commonInst)
                        {
                            stagingEligible = false;
                        }
                        if (!canInstanceStage(cache.lastInst))
                        {
                            stagingEligible = false;
                        }
                        if (allCleanZero && !wb.isCleanZeroQuotaInstance(cache.lastInst))
                        {
                            allCleanZero = false;
                        }
                        fileGens.push_back(cache.lastGen);
                        insts.push_back(cache.lastInst);
                        handles.push_back(cache.lastHandle);
                    }

                    if (allCleanZero)
                    {
                        for (size_t i = 0; i < tasks.size(); ++i)
                        {
                            appendDistinctHandle(untrackedHandles, tasks[i].dst.fd, handles[i]);
                            transfer->writes.push_back(DiskIoWriteTask{tasks[i].dst.fd, tasks[i].dst.pos,
                                reinterpret_cast<void const*>(tasks[i].src), fileGens[i], nullptr, 0, {}, false,
                                handles[i]});
                        }
                    }
                    else
                    {
                        if (stagingEligible)
                        {
                            size_t const stagedPages
                                = wb.tryReserveStagingPages(commonInst, static_cast<size_t>(numBytes), tasks.size());
                            if (stagedPages > 0)
                            {
                                transfer->stagedTaskCount = stagedPages;
                                transfer->stagedInstance = commonInst;
                                transfer->unconsumedStagingBytes.store(
                                    stagedPages * static_cast<size_t>(numBytes), std::memory_order_relaxed);
                            }
                        }
                        preparedSlots.reserve(tasks.size());
                        for (size_t i = 0; i < tasks.size(); ++i)
                        {
                            if (!forceSlot && wb.isCleanZeroQuotaInstance(insts[i]))
                            {
                                appendDistinctHandle(untrackedHandles, tasks[i].dst.fd, handles[i]);
                                transfer->writes.push_back(DiskIoWriteTask{tasks[i].dst.fd, tasks[i].dst.pos,
                                    reinterpret_cast<void const*>(tasks[i].src), fileGens[i], nullptr, 0, {}, false,
                                    handles[i]});
                                continue;
                            }
                            bool const instTracks = canInstanceStage(insts[i]);
                            bool const requireSlot = (i < transfer->stagedTaskCount) || instTracks || forceSlot;
                            uint64_t writeSeq = 0;
                            auto slot = wb.prepareWriteSlotResolved(tasks[i].dst.fd, tasks[i].dst.pos, requireSlot,
                                fileGens[i], insts[i], handles[i], &writeSeq);
                            if (slot != nullptr)
                            {
                                preparedSlots.emplace_back(slot, writeSeq);
                            }
                            else
                            {
                                truncateStagedPrefix(i);
                                appendDistinctHandle(untrackedHandles, tasks[i].dst.fd, handles[i]);
                            }
                            transfer->writes.push_back(DiskIoWriteTask{tasks[i].dst.fd, tasks[i].dst.pos,
                                reinterpret_cast<void const*>(tasks[i].src), fileGens[i], std::move(slot), writeSeq, {},
                                false, handles[i]});
                        }
                    }
                }
            }

            if (transfer->writes.size() > 1)
            {
                bool hasExtraUntracked = false;
                for (size_t i = 1; i < transfer->writes.size(); ++i)
                {
                    if (transfer->writes[i].slot == nullptr)
                    {
                        hasExtraUntracked = true;
                        break;
                    }
                }
                if (hasExtraUntracked && !transfer->ensureWriteTaskStates(transfer->writes.size()))
                {
                    size_t const unconsumed = transfer->unconsumedStagingBytes.exchange(0, std::memory_order_acq_rel);
                    if (unconsumed > 0)
                    {
                        wb.unreserveStaging(transfer->stagedInstance, unconsumed);
                    }
                    rollbackPrepared();
                    return CUDA_ERROR_OUT_OF_MEMORY;
                }
            }

            registerUntrackedNodesForBatch(
                wb, *transfer, transfer->submitOrder, &matchTransferWritePos, untrackedHandles);
            auto const leaseStatus = preparedSlots.empty() ? transfer->acquireFileOpsFromHandles(untrackedHandles)
                                                           : transfer->acquireFileOpsDetailed();
            if (leaseStatus != DiskIoTransfer::FileOpsAcquireStatus::kOk)
            {
                size_t const unconsumed = transfer->unconsumedStagingBytes.exchange(0, std::memory_order_acq_rel);
                if (unconsumed > 0)
                {
                    wb.unreserveStaging(transfer->stagedInstance, unconsumed);
                }
                transfer->unlinkInFlightUntracked(/*notifyWaiters=*/true);
                transfer->releaseFileOps();
                rollbackPrepared();
                return leaseStatus == DiskIoTransfer::FileOpsAcquireStatus::kOutOfMemory ? CUDA_ERROR_OUT_OF_MEMORY
                                                                                         : CUDA_ERROR_UNKNOWN;
            }

            if (isBackground)
            {
                tBackgroundDiskWrites->transfers.reserve(tBackgroundDiskWrites->transfers.size() + 1);
                transfer->isBackground = true;
                transfer->onDestroy = [](DiskIoTransfer& t)
                { gBackgroundDiskWriteBytes.fetch_sub(t.backgroundBytes, std::memory_order_relaxed); };
                transfer->backgroundBytes = totalBytes;
                gBackgroundDiskWriteBytes.fetch_add(totalBytes, std::memory_order_relaxed);
            }

            bool submitted = false;
            CUresult const result = launchFn(transfer, stream, &submitted);
            if (result == CUDA_SUCCESS)
            {
                if (isBackground)
                {
                    tBackgroundDiskWrites->transfers.push_back(std::move(transfer));
                }
                return CUDA_SUCCESS;
            }
            if (!submitted)
            {
                size_t const unconsumed = transfer->unconsumedStagingBytes.exchange(0, std::memory_order_acq_rel);
                if (unconsumed > 0)
                {
                    wb.unreserveStaging(transfer->stagedInstance, unconsumed);
                }
                transfer->unlinkInFlightUntracked(/*notifyWaiters=*/true);
                transfer->releaseFileOps();
                rollbackPrepared();
            }
            return result;
        }

        auto data = std::make_unique<SyncHostToDiskData>();
        data->numBytes = numBytes;
        data->submitOrder = wb.nextOrderSeq();
        data->tasks.reserve(tasks.size());
        std::vector<std::pair<int, std::shared_ptr<DiskFileHandle>>> untrackedHandles;
        if (pureZeroFastPath)
        {
            ResolvedFileCache cache;
            for (auto const& task : tasks)
            {
                cache.resolve(wb, task.dst.fd);
                appendDistinctHandle(untrackedHandles, task.dst.fd, cache.lastHandle);
                data->tasks.push_back(
                    SyncHostToDiskTask{task.dst, task.src, cache.lastGen, nullptr, 0, cache.lastHandle});
            }
        }
        else
        {
            ResolvedFileCache cache;
            preparedSlots.reserve(tasks.size());
            for (auto const& task : tasks)
            {
                cache.resolve(wb, task.dst.fd);
                if (!forceSlot && wb.isCleanZeroQuotaInstance(cache.lastInst))
                {
                    appendDistinctHandle(untrackedHandles, task.dst.fd, cache.lastHandle);
                    data->tasks.push_back(
                        SyncHostToDiskTask{task.dst, task.src, cache.lastGen, nullptr, 0, cache.lastHandle});
                    continue;
                }
                bool const requireSlot = forceSlot || canInstanceStage(cache.lastInst);
                uint64_t writeSeq = 0;
                auto slot = wb.prepareWriteSlotResolved(
                    task.dst.fd, task.dst.pos, requireSlot, cache.lastGen, cache.lastInst, cache.lastHandle, &writeSeq);
                if (slot != nullptr)
                {
                    preparedSlots.emplace_back(slot, writeSeq);
                }
                else
                {
                    appendDistinctHandle(untrackedHandles, task.dst.fd, cache.lastHandle);
                }
                data->tasks.push_back(
                    SyncHostToDiskTask{task.dst, task.src, cache.lastGen, std::move(slot), writeSeq, cache.lastHandle});
            }
        }
        registerUntrackedNodesForBatch(wb, *data, data->submitOrder, &matchSyncHostToDiskPos, untrackedHandles);
        if (preparedSlots.empty())
        {
            for (auto const& [fd, handle] : untrackedHandles)
            {
                (void) fd;
                if (!acquireUniqueFileOpLease(data->fileOpLeases, handle))
                {
                    data->unlinkInFlightUntracked(/*notifyWaiters=*/true);
                    rollbackPrepared();
                    return CUDA_ERROR_UNKNOWN;
                }
            }
        }
        else
        {
            for (auto const& t : data->tasks)
            {
                if (!acquireUniqueFileOpLease(data->fileOpLeases, t.fileHandle))
                {
                    data->unlinkInFlightUntracked(/*notifyWaiters=*/true);
                    rollbackPrepared();
                    return CUDA_ERROR_UNKNOWN;
                }
            }
        }

        CUresult const result = cuStreamAddCallback(stream, hostFnHostToDiskCopy, data.get(), 0);
        if (result == CUDA_SUCCESS)
        {
            static_cast<void>(data.release());
            return CUDA_SUCCESS;
        }
        data->unlinkInFlightUntracked(/*notifyWaiters=*/true);
        rollbackPrepared();
        return result;
    }
    catch (std::bad_alloc const&)
    {
        rollbackPrepared();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
}

} // namespace

CUresult copyHostToDisk(std::vector<Task<DiskAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept
{
    return copyHostToDiskImpl(std::move(tasks), numBytes, stream,
        [](std::shared_ptr<DiskIoTransfer> const& transfer, CUstream s, bool* submittedOut) noexcept
        { return launchDiskTransfer(transfer, s, submittedOut); });
}

namespace detail
{

CUresult copyHostToDiskWithWaitFallbackFailureForTesting(std::vector<Task<DiskAddress, MemAddress>> tasks,
    ssize_t numBytes, CUstream stream, bool runSubmitImmediately, std::function<void()>* deferredSubmitOut) noexcept
{
    struct LocalFlags
    {
        std::array<uint64_t, kNumCompletionFlags> words{};
        CompletionFlags flags{};

        LocalFlags() noexcept
        {
            flags.host = words.data();
        }
    };

    try
    {
        auto localFlags = std::make_shared<LocalFlags>();
        int addCallbackCalls = 0;
        return copyHostToDiskImpl(std::move(tasks), numBytes, stream,
            [&](std::shared_ptr<DiskIoTransfer> const& transfer, CUstream s, bool* submittedOut) noexcept -> CUresult
            {
                auto onComplete = [localFlags](DiskIoTransfer& t) noexcept
                { signalCompletionFlagWithFlags(t, &localFlags->flags); };
                auto addCallback = [&](CUstream cbStream, CUstreamCallback cb, void* userData, unsigned int) -> CUresult
                {
                    if (addCallbackCalls++ == 0)
                    {
                        if (runSubmitImmediately)
                        {
                            cb(cbStream, CUDA_SUCCESS, userData);
                        }
                        else if (deferredSubmitOut != nullptr)
                        {
                            *deferredSubmitOut = [cbStream, cb, userData, localFlags]() noexcept
                            { cb(cbStream, CUDA_SUCCESS, userData); };
                        }
                        else
                        {
                            cb(cbStream, CUDA_ERROR_INVALID_VALUE, userData);
                        }
                        return CUDA_SUCCESS;
                    }
                    return CUDA_ERROR_INVALID_VALUE;
                };
                auto waitValue64 = [](CUstream, CUdeviceptr, cuuint64_t, unsigned int) noexcept -> CUresult
                { return CUDA_ERROR_NOT_SUPPORTED; };
                return launchDiskTransferWithFlags(
                    transfer, &localFlags->flags, s, submittedOut, std::move(onComplete), addCallback, waitValue64);
            });
    }
    catch (std::bad_alloc const&)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
}

} // namespace detail

CUresult copyHostToHost(std::vector<Task<MemAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept
{
    try
    {
        using Data = UserData<MemAddress, MemAddress>;
        auto data = std::make_unique<Data>(Data{std::move(tasks), numBytes});
        CUresult const result = cuLaunchHostFunc(stream, hostFnHostToHostCopy, data.get());
        if (result == CUDA_SUCCESS)
        {
            static_cast<void>(data.release());
        }
        return result;
    }
    catch (std::bad_alloc const&)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
