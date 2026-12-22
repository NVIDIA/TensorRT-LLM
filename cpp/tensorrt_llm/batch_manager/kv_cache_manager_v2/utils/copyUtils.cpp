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

// Intentionally leaked process-wide singletons: detached I/O workers may still touch them during static destruction.
std::atomic<DiskIoPoolCore*> gDiskIoPool{nullptr};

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

template <typename DstAddr, typename SrcAddr>
struct UserData
{
    std::vector<Task<DstAddr, SrcAddr>> tasks;
    ssize_t numBytes;
};

struct SyncHostToDiskTask
{
    DiskAddress dst;
    MemAddress src;
    uint64_t fileGeneration = 0;
    std::shared_ptr<DiskPageSlotState> slot;
};

struct SyncHostToDiskData
{
    std::vector<SyncHostToDiskTask> tasks;
    ssize_t numBytes = 0;
};

struct SyncDiskToDiskTask
{
    DiskAddress dst;
    DiskAddress src;
    uint64_t dstFileGeneration = 0;
    std::shared_ptr<DiskPageSlotState> dstSlot;
};

struct SyncDiskToDiskData
{
    std::vector<SyncDiskToDiskTask> tasks;
    ssize_t numBytes = 0;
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

void signalCompletionFlag(DiskIoTransfer& transfer) noexcept
{
    if (transfer.isRead && !transfer.ok.load(std::memory_order_acquire))
    {
        Poison::set("copyDiskToHost", "async disk read failed; refusing to expose stale or corrupt KV cache");
    }
    if (transfer.ticket != 0)
    {
        std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(__aarch64__)
        asm volatile("dmb oshst" ::: "memory");
#endif
        auto word = flagWord(*completionFlags(), transfer.ticket);
        word.store(transfer.ticket, std::memory_order_release);
        word.notify_all();
    }
}

CUDA_CB void hostFnDiskToDiskCopy(void* userData) noexcept
{
    auto const data = std::unique_ptr<SyncDiskToDiskData>(static_cast<SyncDiskToDiskData*>(userData));
    auto& wb = diskWriteBehind();
    std::vector<std::byte> buffer;
    try
    {
        buffer.resize(static_cast<size_t>(data->numBytes));
    }
    catch (...)
    {
        for (auto const& t : data->tasks)
        {
            if (t.dstSlot != nullptr)
            {
                wb.cancelPreparedWrite(t.dstSlot, /*markFailed=*/true);
            }
            else
            {
                wb.recordUntrackedWriteFailure(t.dst.fd, t.dstFileGeneration, t.dst.pos);
            }
        }
        Poison::set("hostFnDiskToDiskCopy", "buffer allocation failed during disk-to-disk copy");
        TLLM_LOG_ERROR("[kvCacheManagerV2Utils] hostFnDiskToDiskCopy buffer allocation failed.\n");
        return;
    }

    bool allOk = true;
    for (auto const& t : data->tasks)
    {
        bool const readOk = wb.readPageSync(t.src.fd, t.src.pos, buffer.data(), data->numBytes);
        if (!readOk)
        {
            if (t.dstSlot != nullptr)
            {
                wb.cancelPreparedWrite(t.dstSlot, /*markFailed=*/true);
            }
            else
            {
                wb.recordUntrackedWriteFailure(t.dst.fd, t.dstFileGeneration, t.dst.pos);
            }
            allOk = false;
            continue;
        }
        bool const writeOk
            = wb.writePageSync(t.dstSlot, t.dst.fd, t.dstFileGeneration, t.dst.pos, buffer.data(), data->numBytes);
        if (!writeOk)
        {
            allOk = false;
        }
    }
    if (!allOk)
    {
        Poison::set("hostFnDiskToDiskCopy", "disk-to-disk copy failed; refusing to expose stale or corrupt KV cache");
        TLLM_LOG_ERROR("[kvCacheManagerV2Utils] hostFnDiskToDiskCopy failed.\n");
    }
}

CUDA_CB void hostFnDiskToHostCopy(void* userData) noexcept
{
    using Data = UserData<MemAddress, DiskAddress>;
    auto const data = std::unique_ptr<Data>(static_cast<Data*>(userData));
    auto& wb = diskWriteBehind();
    bool success = true;
    for (auto const& t : data->tasks)
    {
        bool const ok = wb.readPageSync(t.src.fd, t.src.pos, reinterpret_cast<void*>(t.dst), data->numBytes);
        success = success && ok;
    }
    if (!success)
    {
        Poison::set("hostFnDiskToHostCopy", "disk read failed; refusing to expose stale or corrupt KV cache");
        TLLM_LOG_ERROR("[kvCacheManagerV2Utils] hostFnDiskToHostCopy failed.\n");
    }
}

CUDA_CB void hostFnHostToDiskCopy(void* userData) noexcept
{
    auto const data = std::unique_ptr<SyncHostToDiskData>(static_cast<SyncHostToDiskData*>(userData));
    auto& wb = diskWriteBehind();
    bool success = true;
    for (auto const& t : data->tasks)
    {
        bool const ok = wb.writePageSync(
            t.slot, t.dst.fd, t.fileGeneration, t.dst.pos, reinterpret_cast<void const*>(t.src), data->numBytes);
        success = success && ok;
    }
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
};

CUDA_CB void hostFnSubmitDiskTransfer(void* userData) noexcept
{
    std::unique_ptr<DiskLaunch> const launch(static_cast<DiskLaunch*>(userData));
    auto expected = DiskIoTransfer::LaunchState::kPending;
    if (!launch->transfer->launchState.compare_exchange_strong(
            expected, DiskIoTransfer::LaunchState::kSubmitted, std::memory_order_acq_rel))
    {
        // Cancelled by launchDiskTransfer after both cuStreamWaitValue64 and the fallback host wait failed.
        return;
    }
    diskIoPool().submit(launch->transfer);
}

CUDA_CB void hostFnRunDiskTransfer(void* userData) noexcept
{
    std::unique_ptr<DiskLaunch> const launch(static_cast<DiskLaunch*>(userData));
    auto const transfer = launch->transfer;
    diskIoPool().submit(transfer);
    transfer->wait();
    if (transfer->isRead && !transfer->ok.load(std::memory_order_acquire))
    {
        Poison::set("copyDiskToHost", "async disk read failed; refusing to expose stale or corrupt KV cache");
    }
}

CUDA_CB void hostFnWaitDiskTransfer(void* userData) noexcept
{
    std::unique_ptr<DiskLaunch> const launch(static_cast<DiskLaunch*>(userData));
    launch->transfer->wait();
    if (launch->transfer->isRead && !launch->transfer->ok.load(std::memory_order_acquire))
    {
        Poison::set("copyDiskToHost", "async disk read failed; refusing to expose stale or corrupt KV cache");
    }
}

CUresult launchDiskTransfer(
    std::shared_ptr<DiskIoTransfer> transfer, CUstream stream, bool* submittedOut = nullptr) noexcept
{
    if (submittedOut != nullptr)
    {
        *submittedOut = false;
    }
    try
    {
        CompletionFlags* const flags = completionFlags();
        if (flags == nullptr)
        {
            auto launch = std::make_unique<DiskLaunch>(DiskLaunch{std::move(transfer)});
            CUresult const result = cuLaunchHostFunc(stream, hostFnRunDiskTransfer, launch.get());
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
        // Complete all potentially throwing setup (callback assignment and both host-callback
        // payloads) before claiming a ring ticket so a bad_alloc never leaks a ticket or leaves
        // an already-submitted transfer without a stream wait fallback.
        transfer->onComplete = signalCompletionFlag;
        auto submitLaunch = std::make_unique<DiskLaunch>(DiskLaunch{transfer});
        auto waitLaunch = std::make_unique<DiskLaunch>(DiskLaunch{std::move(transfer)});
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
        submitLaunch->transfer->ticket = ticket;
        if (CUresult const result = cuLaunchHostFunc(stream, hostFnSubmitDiskTransfer, submitLaunch.get());
            result != CUDA_SUCCESS)
        {
            auto word = flagWord(*flags, ticket);
            word.store(ticket, std::memory_order_release);
            word.notify_all();
            return result;
        }
        static_cast<void>(submitLaunch.release());
        CUresult const waitResult = cuStreamWaitValue64(stream,
            flags->device + (ticket % kNumCompletionFlags) * sizeof(uint64_t), ticket, CU_STREAM_WAIT_VALUE_GEQ);
        if (waitResult == CUDA_SUCCESS)
        {
            if (submittedOut != nullptr)
            {
                *submittedOut = true;
            }
            return CUDA_SUCCESS;
        }
        if (cuLaunchHostFunc(stream, hostFnWaitDiskTransfer, waitLaunch.get()) != CUDA_SUCCESS)
        {
            auto const& t = waitLaunch->transfer;
            auto expected = DiskIoTransfer::LaunchState::kPending;
            if (t->launchState.compare_exchange_strong(
                    expected, DiskIoTransfer::LaunchState::kCancelled, std::memory_order_acq_rel))
            {
                // Cancelled before hostFnSubmitDiskTransfer submitted to the pool: release the ring ticket and any
                // unconsumed staging reservation immediately so neither stalls even if the stream never runs it.
                auto word = flagWord(*flags, ticket);
                word.store(ticket, std::memory_order_release);
                word.notify_all();
                if (t->writeBehind != nullptr)
                {
                    size_t const unconsumed = t->unconsumedStagingBytes.exchange(0, std::memory_order_acq_rel);
                    if (unconsumed > 0)
                    {
                        t->writeBehind->unreserveStaging(t->stagedInstance, unconsumed);
                    }
                }
                return waitResult;
            }
            // hostFnSubmitDiskTransfer already submitted to the pool: drain it synchronously before returning error so
            // caller buffers are never accessed after copyHostToDisk / copyDiskToHost returns, and signal that slots
            // were already handed to the pool (avoiding double-rollback of enqueuedWrites).
            t->wait();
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
            "function",
            static_cast<int>(waitResult));
        return CUDA_SUCCESS;
    }
    catch (std::bad_alloc const&)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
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

void configureAsyncDiskIo(size_t numThreads) noexcept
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
        return;
    }
    if (numThreads == 0)
    {
        return;
    }
    auto* pool = gDiskIoPool.load();
    if (pool == nullptr)
    {
        pool = new (std::nothrow) DiskIoPoolCore;
        if (pool == nullptr)
        {
            return;
        }
        pool->setWriteBehind(&diskWriteBehind());
        gDiskIoPool.store(pool, std::memory_order_release);
    }
    size_t const maxWriters = parseDiskIoMaxWriteThreadsEnv();
    size_t const started = pool->start(numThreads, maxWriters, /*detach=*/true);
    if (started == 0)
    {
        TLLM_LOG_WARNING("[kvCacheManagerV2Utils] no disk I/O thread started; using synchronous disk I/O");
        return;
    }
    gAsyncDiskIoThreads.store(started, std::memory_order_release);
    TLLM_LOG_INFO("[kvCacheManagerV2Utils] async disk I/O: threads=%zu max_write_threads=%zu", started, maxWriters);
}

namespace
{
struct ResolvedFileCache
{
    int lastFd = -1;
    uint64_t lastGen = 0;
    std::shared_ptr<DiskWriteBehindInstance> lastInst;

    void resolve(DiskWriteBehindCore const& wb, int fd) noexcept
    {
        if (fd != lastFd)
        {
            lastFd = fd;
            wb.resolveFile(fd, lastGen, lastInst);
        }
    }
};
} // namespace

CUresult copyDiskToDisk(std::vector<Task<DiskAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept
{
    if (tasks.empty() || numBytes <= 0)
    {
        return CUDA_SUCCESS;
    }

    auto& wb = diskWriteBehind();
    bool const tracked = wb.hasTrackedState();
    if (tracked)
    {
        ResolvedFileCache srcCache;
        for (auto const& task : tasks)
        {
            srcCache.resolve(wb, task.src.fd);
            if (!wb.preflightReadSourceResolved(task.src.fd, task.src.pos, srcCache.lastGen, srcCache.lastInst))
            {
                return CUDA_ERROR_UNKNOWN;
            }
        }
    }

    std::vector<std::shared_ptr<DiskPageSlotState>> preparedSlots;
    auto rollbackPrepared = [&]() noexcept
    {
        for (auto const& slot : preparedSlots)
        {
            if (slot != nullptr)
            {
                wb.cancelPreparedWrite(slot, /*markFailed=*/false);
            }
        }
    };

    try
    {
        auto data = std::make_unique<SyncDiskToDiskData>();
        data->numBytes = numBytes;
        data->tasks.reserve(tasks.size());
        bool const forceSlot = injectedDiskWriteFailuresRemaining() > 0;
        size_t const processCap = wb.processCapacityBytes();
        if (!forceSlot && processCap == 0 && !tracked)
        {
            for (auto const& task : tasks)
            {
                data->tasks.push_back(SyncDiskToDiskTask{task.dst, task.src, 0, nullptr});
            }
        }
        else
        {
            ResolvedFileCache dstCache;
            preparedSlots.reserve(tasks.size());
            for (auto const& task : tasks)
            {
                dstCache.resolve(wb, task.dst.fd);
                if (!forceSlot && wb.isCleanZeroQuotaInstance(dstCache.lastInst))
                {
                    data->tasks.push_back(SyncDiskToDiskTask{task.dst, task.src, dstCache.lastGen, nullptr});
                    continue;
                }
                bool const requireSlot = forceSlot
                    || (dstCache.lastInst != nullptr ? dstCache.lastInst->effectiveLimit > 0 : processCap > 0);
                auto slot = wb.prepareWriteSlotResolved(
                    task.dst.fd, task.dst.pos, requireSlot, dstCache.lastGen, dstCache.lastInst);
                if (slot != nullptr)
                {
                    preparedSlots.push_back(slot);
                }
                data->tasks.push_back(SyncDiskToDiskTask{task.dst, task.src, dstCache.lastGen, std::move(slot)});
            }
        }
        CUresult const result = cuLaunchHostFunc(stream, hostFnDiskToDiskCopy, data.get());
        if (result == CUDA_SUCCESS)
        {
            static_cast<void>(data.release());
            return CUDA_SUCCESS;
        }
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
            if (!tracked)
            {
                for (auto const& task : tasks)
                {
                    transfer->reads.push_back(
                        DiskIoReadTask{reinterpret_cast<void*>(task.dst), task.src.fd, task.src.pos, nullptr, 0});
                }
            }
            else
            {
                ResolvedFileCache srcCache;
                for (auto const& task : tasks)
                {
                    srcCache.resolve(wb, task.src.fd);
                    if (wb.isCleanZeroQuotaInstance(srcCache.lastInst))
                    {
                        transfer->reads.push_back(DiskIoReadTask{
                            reinterpret_cast<void*>(task.dst), task.src.fd, task.src.pos, nullptr, srcCache.lastGen});
                        continue;
                    }
                    if (!wb.preflightReadSourceResolved(task.src.fd, task.src.pos, srcCache.lastGen, srcCache.lastInst))
                    {
                        return CUDA_ERROR_UNKNOWN;
                    }
                    auto pin = std::make_shared<DiskReadTaskPin>();
                    transfer->reads.push_back(DiskIoReadTask{reinterpret_cast<void*>(task.dst), task.src.fd,
                        task.src.pos, std::move(pin), srcCache.lastGen});
                }
            }
            transfer->numBytes = numBytes;
            return launchDiskTransfer(std::move(transfer), stream);
        }

        if (tracked)
        {
            ResolvedFileCache srcCache;
            for (auto const& task : tasks)
            {
                srcCache.resolve(wb, task.src.fd);
                if (!wb.preflightReadSourceResolved(task.src.fd, task.src.pos, srcCache.lastGen, srcCache.lastInst))
                {
                    return CUDA_ERROR_UNKNOWN;
                }
            }
        }
        using Data = UserData<MemAddress, DiskAddress>;
        auto data = std::make_unique<Data>(Data{std::move(tasks), numBytes});
        CUresult const result = cuLaunchHostFunc(stream, hostFnDiskToHostCopy, data.get());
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

CUresult copyHostToDisk(std::vector<Task<DiskAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept
{
    if (tasks.empty() || numBytes <= 0)
    {
        return CUDA_SUCCESS;
    }

    auto& wb = diskWriteBehind();
    std::vector<std::shared_ptr<DiskPageSlotState>> preparedSlots;
    auto rollbackPrepared = [&]() noexcept
    {
        for (auto const& slot : preparedSlots)
        {
            if (slot != nullptr)
            {
                wb.cancelPreparedWrite(slot, /*markFailed=*/false);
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
            transfer->writes.reserve(tasks.size());

            bool const isBackground = (tBackgroundDiskWrites != nullptr);
            size_t const totalBytes = static_cast<size_t>(numBytes) * tasks.size();

            if (pureZeroFastPath)
            {
                for (auto const& task : tasks)
                {
                    transfer->writes.push_back(DiskIoWriteTask{
                        task.dst.fd, task.dst.pos, reinterpret_cast<void const*>(task.src), 0, nullptr, 0});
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

                if (singleFd && !forceSlot && wb.isCleanZeroQuotaInstance(cache.lastInst))
                {
                    for (auto const& task : tasks)
                    {
                        transfer->writes.push_back(DiskIoWriteTask{task.dst.fd, task.dst.pos,
                            reinterpret_cast<void const*>(task.src), cache.lastGen, nullptr, 0});
                    }
                }
                else if (singleFd)
                {
                    bool const instTracks
                        = (cache.lastInst != nullptr) ? (cache.lastInst->effectiveLimit > 0) : (processCap > 0);
                    if (!isBackground && instTracks && wb.tryReserveStaging(cache.lastInst, totalBytes))
                    {
                        transfer->staged = true;
                        transfer->stagedInstance = cache.lastInst;
                        transfer->unconsumedStagingBytes.store(totalBytes, std::memory_order_relaxed);
                    }
                    bool const requireSlot = transfer->staged || instTracks || forceSlot;
                    preparedSlots.reserve(tasks.size());
                    for (auto const& task : tasks)
                    {
                        auto slot = wb.prepareWriteSlotResolved(
                            task.dst.fd, task.dst.pos, requireSlot, cache.lastGen, cache.lastInst);
                        if (slot != nullptr)
                        {
                            preparedSlots.push_back(slot);
                        }
                        transfer->writes.push_back(DiskIoWriteTask{task.dst.fd, task.dst.pos,
                            reinterpret_cast<void const*>(task.src), cache.lastGen, std::move(slot), 0});
                    }
                }
                else
                {
                    std::shared_ptr<DiskWriteBehindInstance> commonInst = cache.lastInst;
                    bool stagingEligible = !isBackground;
                    bool allCleanZero = !forceSlot;
                    std::vector<uint64_t> fileGens;
                    std::vector<std::shared_ptr<DiskWriteBehindInstance>> insts;
                    fileGens.reserve(tasks.size());
                    insts.reserve(tasks.size());
                    for (size_t i = 0; i < tasks.size(); ++i)
                    {
                        cache.resolve(wb, tasks[i].dst.fd);
                        if (cache.lastInst != commonInst)
                        {
                            stagingEligible = false;
                        }
                        bool const instCanStage
                            = (cache.lastInst != nullptr) ? (cache.lastInst->effectiveLimit > 0) : (processCap > 0);
                        if (!instCanStage)
                        {
                            stagingEligible = false;
                        }
                        if (allCleanZero && !wb.isCleanZeroQuotaInstance(cache.lastInst))
                        {
                            allCleanZero = false;
                        }
                        fileGens.push_back(cache.lastGen);
                        insts.push_back(cache.lastInst);
                    }

                    if (allCleanZero)
                    {
                        for (size_t i = 0; i < tasks.size(); ++i)
                        {
                            transfer->writes.push_back(DiskIoWriteTask{tasks[i].dst.fd, tasks[i].dst.pos,
                                reinterpret_cast<void const*>(tasks[i].src), fileGens[i], nullptr, 0});
                        }
                    }
                    else
                    {
                        if (stagingEligible && wb.tryReserveStaging(commonInst, totalBytes))
                        {
                            transfer->staged = true;
                            transfer->stagedInstance = commonInst;
                            transfer->unconsumedStagingBytes.store(totalBytes, std::memory_order_relaxed);
                        }
                        preparedSlots.reserve(tasks.size());
                        for (size_t i = 0; i < tasks.size(); ++i)
                        {
                            if (!forceSlot && wb.isCleanZeroQuotaInstance(insts[i]))
                            {
                                transfer->writes.push_back(DiskIoWriteTask{tasks[i].dst.fd, tasks[i].dst.pos,
                                    reinterpret_cast<void const*>(tasks[i].src), fileGens[i], nullptr, 0});
                                continue;
                            }
                            bool const instTracks
                                = (insts[i] != nullptr) ? (insts[i]->effectiveLimit > 0) : (processCap > 0);
                            bool const requireSlot = transfer->staged || instTracks || forceSlot;
                            auto slot = wb.prepareWriteSlotResolved(
                                tasks[i].dst.fd, tasks[i].dst.pos, requireSlot, fileGens[i], insts[i]);
                            if (slot != nullptr)
                            {
                                preparedSlots.push_back(slot);
                            }
                            transfer->writes.push_back(DiskIoWriteTask{tasks[i].dst.fd, tasks[i].dst.pos,
                                reinterpret_cast<void const*>(tasks[i].src), fileGens[i], std::move(slot), 0});
                        }
                    }
                }
            }

            if (isBackground)
            {
                transfer->isBackground = true;
                transfer->onDestroy = [](DiskIoTransfer& t)
                { gBackgroundDiskWriteBytes.fetch_sub(t.backgroundBytes, std::memory_order_relaxed); };
                transfer->backgroundBytes = totalBytes;
                gBackgroundDiskWriteBytes.fetch_add(totalBytes, std::memory_order_relaxed);
                try
                {
                    tBackgroundDiskWrites->transfers.push_back(transfer);
                }
                catch (std::exception const&)
                {
                }
            }

            bool submitted = false;
            CUresult const result = launchDiskTransfer(std::move(transfer), stream, &submitted);
            if (result != CUDA_SUCCESS && !submitted)
            {
                rollbackPrepared();
            }
            return result;
        }

        auto data = std::make_unique<SyncHostToDiskData>();
        data->numBytes = numBytes;
        data->tasks.reserve(tasks.size());
        if (pureZeroFastPath)
        {
            for (auto const& task : tasks)
            {
                data->tasks.push_back(SyncHostToDiskTask{task.dst, task.src, 0, nullptr});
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
                    data->tasks.push_back(SyncHostToDiskTask{task.dst, task.src, cache.lastGen, nullptr});
                    continue;
                }
                bool const requireSlot
                    = forceSlot || (cache.lastInst != nullptr ? cache.lastInst->effectiveLimit > 0 : processCap > 0);
                auto slot = wb.prepareWriteSlotResolved(
                    task.dst.fd, task.dst.pos, requireSlot, cache.lastGen, cache.lastInst);
                if (slot != nullptr)
                {
                    preparedSlots.push_back(slot);
                }
                data->tasks.push_back(SyncHostToDiskTask{task.dst, task.src, cache.lastGen, std::move(slot)});
            }
        }
        CUresult const result = cuLaunchHostFunc(stream, hostFnHostToDiskCopy, data.get());
        if (result == CUDA_SUCCESS)
        {
            static_cast<void>(data.release());
            return CUDA_SUCCESS;
        }
        rollbackPrepared();
        return result;
    }
    catch (std::bad_alloc const&)
    {
        rollbackPrepared();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
}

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
