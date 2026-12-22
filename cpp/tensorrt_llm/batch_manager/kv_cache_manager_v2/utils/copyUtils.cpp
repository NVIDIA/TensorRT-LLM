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
#include "tensorrt_llm/common/logger.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <utility>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

template <typename DstAddr, typename SrcAddr>
struct UserData
{
    std::vector<Task<DstAddr, SrcAddr>> tasks;
    ssize_t numBytes;
};

// Disk pages whose last write failed, keyed by (fd, page offset). Leaked on purpose: I/O workers may record a
// failure during static destruction.
struct FailedDiskWrites
{
    std::mutex mutex;
    std::set<std::pair<int, ssize_t>> pages;
    std::atomic<size_t> size{0};
};

FailedDiskWrites& failedDiskWrites()
{
    static auto* const instance = new FailedDiskWrites;
    return *instance;
}

void recordFailedDiskWrite(int fd, ssize_t pos) noexcept
{
    auto& failed = failedDiskWrites();
    try
    {
        std::lock_guard<std::mutex> lock(failed.mutex);
        failed.pages.emplace(fd, pos);
        failed.size.store(failed.pages.size(), std::memory_order_release);
    }
    catch (...)
    {
        TLLM_LOG_ERROR("[kvCacheManagerV2Utils] could not record a failed disk write; its page may be reused\n");
    }
}

void forgetFailedDiskWrites(std::vector<Task<DiskAddress, MemAddress>> const& tasks) noexcept
{
    auto& failed = failedDiskWrites();
    if (failed.size.load(std::memory_order_acquire) == 0)
    {
        return;
    }
    std::lock_guard<std::mutex> lock(failed.mutex);
    for (auto const& t : tasks)
    {
        failed.pages.erase({t.dst.fd, t.dst.pos});
    }
    failed.size.store(failed.pages.size(), std::memory_order_release);
}

CUDA_CB void hostFnDiskToDiskCopy(void* userData) noexcept
{
    using Data = UserData<DiskAddress, DiskAddress>;
    auto const data = std::unique_ptr<Data>(static_cast<Data*>(userData));
    std::vector<std::byte> buffer(data->numBytes);
    bool success = true;
    for (auto const& t : data->tasks)
    {
        success = success && diskReadAll(t.src.fd, t.src.pos, buffer.data(), data->numBytes);
        success = success && diskWriteAll(t.dst.fd, t.dst.pos, buffer.data(), data->numBytes);
    }
    if (!success)
    {
        TLLM_LOG_ERROR("[kvCacheManagerV2Utils] hostFnDiskToDiskCopy failed.\n");
    }
}

CUDA_CB void hostFnDiskToHostCopy(void* userData) noexcept
{
    using Data = UserData<MemAddress, DiskAddress>;
    auto const data = std::unique_ptr<Data>(static_cast<Data*>(userData));
    bool success = true;
    for (auto const& t : data->tasks)
    {
        success = success && diskReadAll(t.src.fd, t.src.pos, reinterpret_cast<void*>(t.dst), data->numBytes);
    }
    if (!success)
    {
        TLLM_LOG_ERROR("[kvCacheManagerV2Utils] hostFnDiskToHostCopy failed.\n");
    }
}

CUDA_CB void hostFnHostToDiskCopy(void* userData) noexcept
{
    using Data = UserData<DiskAddress, MemAddress>;
    auto const data = std::unique_ptr<Data>(static_cast<Data*>(userData));
    bool success = true;
    for (auto const& t : data->tasks)
    {
        success = success && !takeInjectedDiskWriteFailure()
            && diskWriteAll(t.dst.fd, t.dst.pos, reinterpret_cast<void const*>(t.src), data->numBytes);
        if (!success)
        {
            recordFailedDiskWrite(t.dst.fd, t.dst.pos);
        }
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

namespace
{

constexpr size_t kMaxBackgroundDiskWriteBytes = size_t{1} << 30;
constexpr uint64_t kNumCompletionFlags = uint64_t{1} << 16;

std::atomic<size_t> gAsyncDiskIoThreads{0};
std::atomic<size_t> gBackgroundDiskWriteBytes{0};
thread_local BackgroundDiskWrites* tBackgroundDiskWrites = nullptr;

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

// Set once by configureAsyncDiskIo, before gAsyncDiskIoThreads. Intentionally leaked: detached workers may
// still be waiting on it during static destruction.
std::atomic<DiskIoPoolCore*> gDiskIoPool{nullptr};

DiskIoPoolCore& diskIoPool() noexcept
{
    return *gDiskIoPool.load(std::memory_order_acquire);
}

bool asyncDiskIo() noexcept
{
    return gAsyncDiskIoThreads.load(std::memory_order_acquire) > 0;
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
    diskIoPool().submit(launch->transfer);
}

CUDA_CB void hostFnRunDiskTransfer(void* userData) noexcept
{
    std::unique_ptr<DiskLaunch> const launch(static_cast<DiskLaunch*>(userData));
    auto const transfer = launch->transfer;
    diskIoPool().submit(transfer);
    transfer->wait();
}

CUDA_CB void hostFnWaitDiskTransfer(void* userData) noexcept
{
    std::unique_ptr<DiskLaunch> const launch(static_cast<DiskLaunch*>(userData));
    launch->transfer->wait();
}

CUresult launchDiskTransfer(std::shared_ptr<DiskIoTransfer> transfer, CUstream stream) noexcept
{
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
            return CUDA_SUCCESS;
        }
        if (cuLaunchHostFunc(stream, hostFnWaitDiskTransfer, waitLaunch.get()) != CUDA_SUCCESS)
        {
            return waitResult;
        }
        static_cast<void>(waitLaunch.release());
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

bool consumeFailedDiskWrite(int fd, ssize_t pos) noexcept
{
    auto& failed = failedDiskWrites();
    if (failed.size.load(std::memory_order_acquire) == 0)
    {
        return false;
    }
    std::lock_guard<std::mutex> lock(failed.mutex);
    bool const found = failed.pages.erase({fd, pos}) > 0;
    failed.size.store(failed.pages.size(), std::memory_order_release);
    return found;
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

CUresult copyDiskToDisk(std::vector<Task<DiskAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept
{
    try
    {
        using Data = UserData<DiskAddress, DiskAddress>;
        auto data = std::make_unique<Data>(Data{std::move(tasks), numBytes});
        CUresult const result = cuLaunchHostFunc(stream, hostFnDiskToDiskCopy, data.get());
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

CUresult copyDiskToHost(std::vector<Task<MemAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept
{
    try
    {
        if (asyncDiskIo())
        {
            auto transfer = std::make_shared<DiskIoTransfer>();
            transfer->isRead = true;
            transfer->reads.reserve(tasks.size());
            for (auto const& task : tasks)
            {
                transfer->reads.push_back(DiskIoReadTask{reinterpret_cast<void*>(task.dst), task.src.fd, task.src.pos});
            }
            transfer->numBytes = numBytes;
            return launchDiskTransfer(std::move(transfer), stream);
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
    forgetFailedDiskWrites(tasks);
    try
    {
        if (asyncDiskIo())
        {
            auto transfer = std::make_shared<DiskIoTransfer>();
            transfer->isRead = false;
            transfer->onWriteFailed = recordFailedDiskWrite;
            transfer->writes.reserve(tasks.size());
            for (auto const& task : tasks)
            {
                transfer->writes.push_back(
                    DiskIoWriteTask{task.dst.fd, task.dst.pos, reinterpret_cast<void const*>(task.src)});
            }
            transfer->numBytes = numBytes;
            if (tBackgroundDiskWrites != nullptr)
            {
                transfer->isBackground = true;
                // Install onDestroy before incrementing gBackgroundDiskWriteBytes so any
                // allocation failure cannot leak the accounting counter.
                transfer->onDestroy = [](DiskIoTransfer& t)
                { gBackgroundDiskWriteBytes.fetch_sub(t.backgroundBytes, std::memory_order_relaxed); };
                size_t const bytes = static_cast<size_t>(numBytes) * tasks.size();
                transfer->backgroundBytes = bytes;
                gBackgroundDiskWriteBytes.fetch_add(bytes, std::memory_order_relaxed);
                try
                {
                    tBackgroundDiskWrites->transfers.push_back(transfer);
                }
                catch (std::exception const&)
                {
                }
            }
            return launchDiskTransfer(std::move(transfer), stream);
        }
        using Data = UserData<DiskAddress, MemAddress>;
        auto data = std::make_unique<Data>(Data{std::move(tasks), numBytes});
        CUresult const result = cuLaunchHostFunc(stream, hostFnHostToDiskCopy, data.get());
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
