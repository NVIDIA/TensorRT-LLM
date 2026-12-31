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
#include "kv_cache_manager_v2/exceptions.h"
#include "tensorrt_llm/common/logger.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <thread>
#include <unistd.h>
#include <utility>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{

constexpr auto kDeadContextWaitSlice = std::chrono::milliseconds(50);
constexpr auto kDeadContextProbeInterval = std::chrono::milliseconds(250);

std::atomic<bool> gCudaContextDead{false};
std::atomic<CUcontext> gLastDiskLaunchCtx{nullptr};

void recordDiskLaunchContext() noexcept
{
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) == CUDA_SUCCESS && ctx != nullptr)
    {
        gLastDiskLaunchCtx.store(ctx, std::memory_order_release);
    }
}

bool isFatalCudaQueryResult(CUresult res) noexcept
{
    return res != CUDA_SUCCESS && res != CUDA_ERROR_NOT_READY && res != CUDA_ERROR_NOT_INITIALIZED
        && res != CUDA_ERROR_DEINITIALIZED;
}

bool checkAndLatchDeadCudaContext() noexcept
{
    if (gCudaContextDead.load(std::memory_order_acquire))
    {
        return true;
    }
    CUcontext ctx = nullptr;
    CUresult const curRes = cuCtxGetCurrent(&ctx);
    CUresult probeRes = CUDA_SUCCESS;
    if (curRes != CUDA_SUCCESS)
    {
        probeRes = curRes;
    }
    else if (ctx != nullptr)
    {
        probeRes = cuStreamQuery(nullptr);
    }
    else if (CUcontext const saved = gLastDiskLaunchCtx.load(std::memory_order_acquire); saved != nullptr)
    {
        CUresult const pushRes = cuCtxPushCurrent(saved);
        if (pushRes == CUDA_SUCCESS)
        {
            probeRes = cuStreamQuery(nullptr);
            CUcontext popped = nullptr;
            static_cast<void>(cuCtxPopCurrent(&popped));
        }
        else if (pushRes == CUDA_ERROR_CONTEXT_IS_DESTROYED || pushRes == CUDA_ERROR_INVALID_CONTEXT
            || isFatalCudaQueryResult(pushRes))
        {
            probeRes = pushRes;
        }
    }
    if (isFatalCudaQueryResult(probeRes))
    {
        bool expected = false;
        if (gCudaContextDead.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
        {
            TLLM_LOG_ERROR(
                "[kvCacheManagerV2Utils] sticky CUDA context error (%d) detected while waiting on disk I/O; "
                "abandoning pending CUDA host-callback waits.",
                static_cast<int>(probeRes));
        }
        return true;
    }
    return false;
}

} // namespace

bool isDiskIoContextDead() noexcept
{
    return gCudaContextDead.load(std::memory_order_acquire);
}

// ---------------------------------------------------------------------------
// DiskIoTicket
// ---------------------------------------------------------------------------

DiskReadStatus DiskIoTicket::wait() const noexcept
{
    DiskReadStatus const current = query();
    if (current != DiskReadStatus::kPending)
    {
        return current;
    }
    if (mAwaitingCudaActivation.load(std::memory_order_acquire) && isDiskIoContextDead()
        && mAwaitingCudaActivation.load(std::memory_order_acquire))
    {
        return DiskReadStatus::kFailed;
    }
    std::unique_lock<std::mutex> lock(mMutex);
    auto lastProbe = std::chrono::steady_clock::now();
    while (query() == DiskReadStatus::kPending)
    {
        if (!mAwaitingCudaActivation.load(std::memory_order_acquire))
        {
            mCv.wait(lock, [this]() { return query() != DiskReadStatus::kPending; });
            break;
        }
        if (isDiskIoContextDead() && mAwaitingCudaActivation.load(std::memory_order_acquire))
        {
            return DiskReadStatus::kFailed;
        }
        if (mCv.wait_for(lock, kDeadContextWaitSlice, [this]() { return query() != DiskReadStatus::kPending; }))
        {
            break;
        }
        auto const now = std::chrono::steady_clock::now();
        if (now - lastProbe >= kDeadContextProbeInterval)
        {
            lastProbe = now;
            if (mAwaitingCudaActivation.load(std::memory_order_acquire) && checkAndLatchDeadCudaContext()
                && mAwaitingCudaActivation.load(std::memory_order_acquire))
            {
                return DiskReadStatus::kFailed;
            }
        }
    }
    return query();
}

void DiskIoTicket::onComplete(CompletionCallback cb)
{
    if (!cb)
    {
        return;
    }
    DiskReadStatus doneStatus = DiskReadStatus::kPending;
    int doneError = 0;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        doneStatus = static_cast<DiskReadStatus>(mStatus.load(std::memory_order_acquire));
        if (doneStatus == DiskReadStatus::kPending)
        {
            mCallbacks.push_back(std::move(cb));
            return;
        }
        doneError = mError.load(std::memory_order_acquire);
    }
    cb(doneStatus, doneError);
}

void DiskIoTicket::complete(DiskReadStatus status, int err) noexcept
{
    std::vector<CompletionCallback> callbacks;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (mCompleting || mStatus.load(std::memory_order_relaxed) != static_cast<int>(DiskReadStatus::kPending))
        {
            return;
        }
        mCompleting = true;
        mError.store(err, std::memory_order_relaxed);
        callbacks.swap(mCallbacks);
    }
    auto invokeAll = [status, err](std::vector<CompletionCallback>& list) noexcept
    {
        for (auto& cb : list)
        {
            if (cb)
            {
                try
                {
                    cb(status, err);
                }
                catch (std::exception const& e)
                {
                    TLLM_LOG_ERROR("[kvCacheManagerV2Utils] DiskIoTicket callback threw: %s\n", e.what());
                }
                catch (...)
                {
                    TLLM_LOG_ERROR("[kvCacheManagerV2Utils] DiskIoTicket callback threw unknown exception\n");
                }
            }
        }
    };
    invokeAll(callbacks);
    callbacks.clear();
    {
        std::unique_lock<std::mutex> lock(mMutex);
        while (!mCallbacks.empty())
        {
            callbacks.swap(mCallbacks);
            lock.unlock();
            invokeAll(callbacks);
            callbacks.clear();
            lock.lock();
        }
        mStatus.store(static_cast<int>(status), std::memory_order_release);
    }
    mCv.notify_all();
}

std::shared_ptr<DiskIoTicket> DiskIoTicket::makeCompleted(DiskReadStatus status, int err)
{
    auto ticket = std::make_shared<DiskIoTicket>();
    ticket->complete(status, err);
    return ticket;
}

// ---------------------------------------------------------------------------
// Low-level POSIX read / write loops
// ---------------------------------------------------------------------------

namespace
{

template <typename Func>
int loopedReadWrite(Func&& func, ssize_t size) noexcept
{
    ssize_t count = 0;
    while (count < size)
    {
        ssize_t const bytes = func(count);
        if (bytes > 0)
        {
            count += bytes;
            continue;
        }
        if (bytes == 0)
        {
            TLLM_LOG_ERROR("Disk read/write reached unexpected EOF after %zd of %zd bytes\n", count, size);
            return EIO;
        }
        int const err = errno;
        if (err == EINTR)
        {
            continue; // Retry on interrupt
        }
        int const ret = err != 0 ? err : EIO;
        TLLM_LOG_ERROR("Disk read/write failed: %s\n", strerror(ret));
        return ret;
    }
    assert(count == size);
    return 0;
}

int64_t steadyClockNanos() noexcept
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

//! Reusable kDirectIoAlignment-aligned bounce buffer for disk-to-disk copies that supports O_DIRECT.
class AlignedBounceBuffer
{
public:
    std::byte* ensure(size_t numBytes)
    {
        size_t const needed = numBytes + kDirectIoAlignment;
        if (mStorage.size() < needed)
        {
            mStorage.resize(needed);
            auto const raw = reinterpret_cast<uintptr_t>(mStorage.data());
            mAligned = reinterpret_cast<std::byte*>((raw + kDirectIoAlignment - 1) & ~(kDirectIoAlignment - 1));
        }
        return mAligned;
    }

private:
    std::vector<std::byte> mStorage;
    std::byte* mAligned = nullptr;
};

} // namespace

int diskWriteAll(int fd, ssize_t pos, void const* data, ssize_t size) noexcept
{
    return loopedReadWrite([=](ssize_t finished)
        { return pwrite(fd, static_cast<std::byte const*>(data) + finished, size - finished, pos + finished); },
        size);
}

int diskReadAll(int fd, ssize_t pos, void* data, ssize_t size) noexcept
{
    return loopedReadWrite([=](ssize_t finished)
        { return pread(fd, static_cast<std::byte*>(data) + finished, size - finished, pos + finished); },
        size);
}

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

// A new write to a page supersedes the failure of the previous one.
template <typename SrcAddr>
void forgetFailedDiskWrites(std::vector<Task<DiskAddress, SrcAddr>> const& tasks) noexcept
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

std::atomic<uint64_t> gInjectedReadFailures{0};
std::atomic<uint64_t> gInjectedWriteFailures{0};

bool takeInjectedFailure(std::atomic<uint64_t>& counter) noexcept
{
    uint64_t remaining = counter.load(std::memory_order_relaxed);
    while (remaining > 0)
    {
        if (counter.compare_exchange_weak(remaining, remaining - 1, std::memory_order_relaxed))
        {
            return true;
        }
    }
    return false;
}

bool takeInjectedReadFailure() noexcept
{
    return takeInjectedFailure(gInjectedReadFailures);
}

bool takeInjectedWriteFailure() noexcept
{
    return takeInjectedFailure(gInjectedWriteFailures);
}

// Process-wide disk I/O statistics and synchronous-callback drain tracker.
// Intentionally leaked so worker threads can update counters safely during process teardown.
struct DiskIoGlobalState
{
    std::atomic<uint64_t> readBytes{0};
    std::atomic<uint64_t> writeBytes{0};
    std::atomic<uint64_t> requiredWriteBytes{0};
    std::atomic<uint64_t> backgroundWriteBytes{0};
    std::atomic<uint64_t> readOps{0};
    std::atomic<uint64_t> writeOps{0};
    std::atomic<uint64_t> readErrors{0};
    std::atomic<uint64_t> writeErrors{0};
    std::atomic<uint64_t> busyTimeNs{0};
    std::atomic<uint64_t> pendingWriteBytes{0};

    std::mutex syncMutex;
    std::condition_variable syncIdleCv;
    size_t pendingSyncCallbacks{0};
};

DiskIoGlobalState& diskIoGlobalState()
{
    static auto* const instance = new DiskIoGlobalState;
    return *instance;
}

void beginSyncCallback() noexcept
{
    auto& state = diskIoGlobalState();
    std::lock_guard<std::mutex> lock(state.syncMutex);
    ++state.pendingSyncCallbacks;
}

void endSyncCallback() noexcept
{
    auto& state = diskIoGlobalState();
    std::lock_guard<std::mutex> lock(state.syncMutex);
    if (--state.pendingSyncCallbacks == 0)
    {
        state.syncIdleCv.notify_all();
    }
}

bool waitSyncCallbacksIdle() noexcept
{
    auto& state = diskIoGlobalState();
    std::unique_lock<std::mutex> lock(state.syncMutex);
    auto lastProgress = std::chrono::steady_clock::now();
    size_t lastCount = state.pendingSyncCallbacks;
    while (state.pendingSyncCallbacks != 0)
    {
        if (isDiskIoContextDead())
        {
            return false;
        }
        if (state.syncIdleCv.wait_for(
                lock, kDeadContextWaitSlice, [&state]() { return state.pendingSyncCallbacks == 0; }))
        {
            return true;
        }
        if (state.pendingSyncCallbacks != lastCount)
        {
            lastCount = state.pendingSyncCallbacks;
            lastProgress = std::chrono::steady_clock::now();
        }
        else if (std::chrono::steady_clock::now() - lastProgress >= kDeadContextProbeInterval)
        {
            lastProgress = std::chrono::steady_clock::now();
            if (checkAndLatchDeadCudaContext())
            {
                return false;
            }
        }
    }
    return true;
}

CUDA_CB void hostFnHostToHostCopy(void* userData) noexcept
{
    // @TODO: enable multi-threading with a thread pool
    using Data = UserData<MemAddress, MemAddress>;
    auto const data = std::unique_ptr<Data>(static_cast<Data*>(userData));
    for (auto const& t : data->tasks)
    {
        memcpy(reinterpret_cast<void*>(t.dst), reinterpret_cast<void const*>(t.src), data->numBytes);
    }
}

// Asynchronous disk I/O. CUDA may run host functions one at a time (in practice on one driver thread), so with the
// synchronous path every disk transfer can wait for every other one. Here the host function hands the transfer to a
// worker pool. Fenced transfers wait on a completion flag (cuStreamWaitValue64). Unfenced transfers leave the stream
// free and report completion via DiskIoTicket. Each transfer splits into kDiskIoChunkBytes pieces.
namespace
{

// Large enough that per-piece syscall and queueing costs are small next to the copy, small enough that one large
// transfer spreads over several workers and a read never waits long behind a write piece.
constexpr ssize_t kDiskIoChunkBytes = ssize_t{4} << 20;

// Cap background (write-through) bytes in flight so write-through cannot build an unbounded backlog.
// An eviction can take back an in-flight copy slot and promote its remaining pieces via promoteBackgroundDiskWrites.
// The 16 GiB cap absorbs write-through bursts without saturating NVMe write queues.
constexpr size_t kMaxBackgroundDiskWriteBytes = size_t{16} << 30;

// Pieces are served reads first, then required writes, then background writes. A piece that has waited longer than
// its limit is served ahead of that order (at most every other piece while reads wait), so a steady stream of reads
// cannot starve writes. Required writes free host slots that restores may be waiting for, so they age sooner.
constexpr auto kRequiredWriteMaxWait = std::chrono::milliseconds(10);
constexpr auto kBackgroundWriteMaxWait = std::chrono::milliseconds(100);

std::atomic<size_t> gAsyncDiskIoThreads{0};
std::atomic<size_t> gBackgroundDiskWriteBytes{0};
std::atomic<bool> gDiskIoPaused{false};
// Non-null while a BackgroundDiskWriteScope is alive on this thread: host-to-disk copies are background writes and are
// recorded here.
thread_local BackgroundDiskWrites* tBackgroundDiskWrites = nullptr;

// Completion flags: a ring of words in pinned, device-mapped host memory. Transfer t uses word t % kNumCompletionFlags
// and is complete once the word is >= t.
// 64 Ki words (512 KiB of pinned memory): far more than the transfers ever in flight, so launchDiskTransfer
// rarely has to wait before reusing a word.
constexpr uint64_t kNumCompletionFlags = uint64_t{1} << 16;

struct CompletionFlags
{
    uint64_t* host = nullptr; // read through flagWord(); cuStreamWaitValue64 polls the same 8-byte words
    CUdeviceptr device = 0;
    std::atomic<uint64_t> nextTicket{1};
};

static_assert(std::atomic_ref<uint64_t>::is_always_lock_free && sizeof(uint64_t) == 8,
    "host stores must land on the 8-byte word that cuStreamWaitValue64 polls");

//! The flag word of transfer \p ticket.
std::atomic_ref<uint64_t> flagWord(CompletionFlags const& flags, uint64_t ticket) noexcept
{
    return std::atomic_ref<uint64_t>(flags.host[ticket % kNumCompletionFlags]);
}

// nullptr when 64-bit stream memory operations are unavailable; transfers then run in the callback.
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
        auto* flags = new CompletionFlags; // lives for the process; worker threads may outlive static destruction
        flags->host = static_cast<uint64_t*>(host);
        flags->device = devicePtr;
        return flags;
    }();
    return instance;
}

enum class TransferKind : uint8_t
{
    kRead,
    kWrite,
    kCopy,
};

struct DiskTransfer
{
    DiskTransfer() = default;
    DiskTransfer(DiskTransfer const&) = delete;
    DiskTransfer& operator=(DiskTransfer const&) = delete;

    ~DiskTransfer()
    {
        releaseTrackedBytes();
    }

    TransferKind kind = TransferKind::kRead;
    bool isBackground = false;
    // Nonzero for a write-through copy: its share of gBackgroundDiskWriteBytes.
    std::atomic<size_t> backgroundBudgetBytes{0};
    // Nonzero for write/copy transfers: its share of DiskIoGlobalState::pendingWriteBytes.
    std::atomic<uint64_t> pendingWriteTrackedBytes{0};
    // A background write served as a required one (promoteBackgroundDiskWrites); guarded by pool lock when async.
    std::atomic<bool> promoted{false};
    std::vector<Task<MemAddress, DiskAddress>> reads;
    std::vector<Task<DiskAddress, MemAddress>> writes;
    std::vector<Task<DiskAddress, DiskAddress>> copies;
    ssize_t numBytes = 0;
    uint64_t flagTicket = 0; // 0: unfenced or synchronous fallback (no GPU completion flag)
    std::shared_ptr<DiskIoTicket> ioTicket;
    std::atomic<size_t> remaining{0};
    std::atomic<bool> ok{true};
    std::atomic<int> firstError{0};

    [[nodiscard]] bool isRead() const noexcept
    {
        return kind == TransferKind::kRead;
    }

    [[nodiscard]] size_t numTasks() const noexcept
    {
        switch (kind)
        {
        case TransferKind::kRead: return reads.size();
        case TransferKind::kWrite: return writes.size();
        case TransferKind::kCopy: return copies.size();
        }
        return 0;
    }

    void releaseTrackedBytes() noexcept
    {
        if (size_t const bg = backgroundBudgetBytes.exchange(0, std::memory_order_acq_rel); bg > 0)
        {
            gBackgroundDiskWriteBytes.fetch_sub(bg, std::memory_order_relaxed);
        }
        if (uint64_t const pending = pendingWriteTrackedBytes.exchange(0, std::memory_order_acq_rel); pending > 0)
        {
            diskIoGlobalState().pendingWriteBytes.fetch_sub(pending, std::memory_order_relaxed);
        }
    }

    int runPiece(size_t task, ssize_t offset, ssize_t length, AlignedBounceBuffer& bounce) noexcept
    {
        auto& stats = diskIoGlobalState();
        int64_t const startNs = steadyClockNanos();
        int err = 0;
        if (kind == TransferKind::kRead)
        {
            auto const& t = reads[task];
            err = takeInjectedReadFailure()
                ? EIO
                : diskReadAll(t.src.fd, t.src.pos + offset, reinterpret_cast<std::byte*>(t.dst) + offset, length);
            uint64_t const busyNs = static_cast<uint64_t>(std::max<int64_t>(0, steadyClockNanos() - startNs));
            stats.busyTimeNs.fetch_add(busyNs, std::memory_order_relaxed);
            stats.readOps.fetch_add(1, std::memory_order_relaxed);
            if (err == 0)
            {
                stats.readBytes.fetch_add(static_cast<uint64_t>(length), std::memory_order_relaxed);
            }
            else
            {
                stats.readErrors.fetch_add(1, std::memory_order_relaxed);
            }
            return err;
        }
        if (kind == TransferKind::kWrite)
        {
            auto const& t = writes[task];
            err = takeInjectedWriteFailure() ? EIO
                                             : diskWriteAll(t.dst.fd, t.dst.pos + offset,
                                                 reinterpret_cast<std::byte const*>(t.src) + offset, length);
            uint64_t const busyNs = static_cast<uint64_t>(std::max<int64_t>(0, steadyClockNanos() - startNs));
            stats.busyTimeNs.fetch_add(busyNs, std::memory_order_relaxed);
            stats.writeOps.fetch_add(1, std::memory_order_relaxed);
            if (err == 0)
            {
                auto const len = static_cast<uint64_t>(length);
                stats.writeBytes.fetch_add(len, std::memory_order_relaxed);
                if (isBackground && !promoted.load(std::memory_order_acquire))
                {
                    stats.backgroundWriteBytes.fetch_add(len, std::memory_order_relaxed);
                }
                else
                {
                    stats.requiredWriteBytes.fetch_add(len, std::memory_order_relaxed);
                }
            }
            else
            {
                stats.writeErrors.fetch_add(1, std::memory_order_relaxed);
                // Recorded before finish() publishes completion, so whoever waits on the transfer sees the failure.
                recordFailedDiskWrite(t.dst.fd, t.dst.pos);
            }
            return err;
        }
        // TransferKind::kCopy: disk -> aligned bounce buffer -> disk
        auto const& t = copies[task];
        std::byte* buf = nullptr;
        try
        {
            buf = bounce.ensure(static_cast<size_t>(length));
        }
        catch (std::bad_alloc const&)
        {
            err = ENOMEM;
        }
        bool attemptedRead = false;
        int readErr = 0;
        bool attemptedWrite = false;
        int writeErr = 0;
        if (err == 0)
        {
            attemptedRead = true;
            readErr = takeInjectedReadFailure() ? EIO : diskReadAll(t.src.fd, t.src.pos + offset, buf, length);
            err = readErr;
        }
        if (err == 0)
        {
            attemptedWrite = true;
            writeErr = takeInjectedWriteFailure() ? EIO : diskWriteAll(t.dst.fd, t.dst.pos + offset, buf, length);
            err = writeErr;
        }
        uint64_t const busyNs = static_cast<uint64_t>(std::max<int64_t>(0, steadyClockNanos() - startNs));
        stats.busyTimeNs.fetch_add(busyNs, std::memory_order_relaxed);
        auto const len = static_cast<uint64_t>(length);
        if (attemptedRead)
        {
            stats.readOps.fetch_add(1, std::memory_order_relaxed);
            if (readErr == 0)
            {
                stats.readBytes.fetch_add(len, std::memory_order_relaxed);
            }
            else
            {
                stats.readErrors.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (attemptedWrite)
        {
            stats.writeOps.fetch_add(1, std::memory_order_relaxed);
            if (writeErr == 0)
            {
                stats.writeBytes.fetch_add(len, std::memory_order_relaxed);
                if (isBackground && !promoted.load(std::memory_order_acquire))
                {
                    stats.backgroundWriteBytes.fetch_add(len, std::memory_order_relaxed);
                }
                else
                {
                    stats.requiredWriteBytes.fetch_add(len, std::memory_order_relaxed);
                }
            }
            else
            {
                stats.writeErrors.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (err != 0)
        {
            recordFailedDiskWrite(t.dst.fd, t.dst.pos);
        }
        return err;
    }

    //! Runs the piece unless the transfer has already failed. A skipped write leaves its page incomplete, so it is
    //! recorded as failed like the piece that failed, as the synchronous path does for the tasks after a failure.
    int runPieceUnlessFailed(size_t task, ssize_t offset, ssize_t length, AlignedBounceBuffer& bounce) noexcept
    {
        if (ok.load(std::memory_order_acquire))
        {
            return runPiece(task, offset, length, bounce);
        }
        if (kind == TransferKind::kWrite)
        {
            recordFailedDiskWrite(writes[task].dst.fd, writes[task].dst.pos);
        }
        else if (kind == TransferKind::kCopy)
        {
            recordFailedDiskWrite(copies[task].dst.fd, copies[task].dst.pos);
        }
        int const err = firstError.load(std::memory_order_acquire);
        return err != 0 ? err : EIO;
    }

    void recordAllDestinationsFailed() noexcept
    {
        if (kind == TransferKind::kWrite)
        {
            for (auto const& t : writes)
            {
                recordFailedDiskWrite(t.dst.fd, t.dst.pos);
            }
        }
        else if (kind == TransferKind::kCopy)
        {
            for (auto const& t : copies)
            {
                recordFailedDiskWrite(t.dst.fd, t.dst.pos);
            }
        }
    }

    void recordFailure(int err) noexcept
    {
        int const code = err != 0 ? err : EIO;
        int expected = 0;
        firstError.compare_exchange_strong(expected, code, std::memory_order_acq_rel);
        ok.store(false, std::memory_order_release);
    }

    void finish() noexcept
    {
        bool const succeeded = ok.load(std::memory_order_acquire);
        int const recordedErr = firstError.load(std::memory_order_acquire);
        int const err = succeeded ? 0 : (recordedErr != 0 ? recordedErr : EIO);
        if (!succeeded)
        {
            TLLM_LOG_ERROR(kind == TransferKind::kRead
                    ? "[kvCacheManagerV2Utils] async disk-to-host copy failed.\n"
                    : (kind == TransferKind::kWrite ? "[kvCacheManagerV2Utils] async host-to-disk copy failed.\n"
                                                    : "[kvCacheManagerV2Utils] async disk-to-disk copy failed.\n"));
        }
        releaseTrackedBytes();
        if (ioTicket)
        {
            ioTicket->complete(succeeded ? DiskReadStatus::kOk : DiskReadStatus::kFailed, err);
        }
        if (flagTicket != 0)
        {
            // The data written by pread must be visible before the device observes the flag. On aarch64 the C++
            // fence only orders stores for inner-shareable observers; a PCIe-attached GPU is outer-shareable, so
            // publish the data with an outer-shareable store barrier first, as Linux's dma_wmb() does.
            std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(__aarch64__)
            asm volatile("dmb oshst" ::: "memory");
#endif
            auto word = flagWord(*completionFlags(), flagTicket);
            word.store(flagTicket, std::memory_order_release);
            word.notify_all(); // a launch may be waiting to reuse this word after the ring wrapped
        }
    }

    void failLaunch(int err) noexcept
    {
        recordAllDestinationsFailed();
        recordFailure(err);
        releaseTrackedBytes();
        if (ioTicket)
        {
            ioTicket->complete(DiskReadStatus::kFailed, err != 0 ? err : EIO);
        }
    }
};

void runTransferSynchronously(DiskTransfer& transfer) noexcept
{
    AlignedBounceBuffer bounce;
    auto const chunk = kDiskIoChunkBytes;
    for (size_t task = 0; task < transfer.numTasks(); ++task)
    {
        for (ssize_t offset = 0; offset < transfer.numBytes; offset += chunk)
        {
            ssize_t const len = std::min(chunk, transfer.numBytes - offset);
            if (int const err = transfer.runPieceUnlessFailed(task, offset, len, bounce); err != 0)
            {
                transfer.recordFailure(err);
            }
        }
    }
    transfer.finish();
}

class DiskIoPool
{
public:
    DiskIoPool()
        : mPaused(gDiskIoPaused.load(std::memory_order_acquire))
    {
    }

    //! Returns how many of \p numThreads workers started.
    size_t start(size_t numThreads) noexcept
    {
        size_t started = 0;
        try
        {
            for (; started < numThreads; ++started)
            {
                std::thread([this] { run(); }).detach();
            }
        }
        catch (std::exception const& e)
        {
            TLLM_LOG_WARNING(
                "[kvCacheManagerV2Utils] started %zu of %zu disk I/O threads: %s", started, numThreads, e.what());
        }
        return started;
    }

    void delayBackground(std::chrono::steady_clock::duration delay)
    {
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mBackgroundDelay = delay;
        }
        mCv.notify_all();
    }

    void setPaused(bool paused)
    {
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mPaused = paused;
        }
        mCv.notify_all();
    }

    void beginPendingActivation() noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        ++mPendingActivations;
    }

    void cancelPendingActivation() noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (--mPendingActivations == 0 && mInFlight == 0)
        {
            mIdleCv.notify_all();
        }
    }

    [[nodiscard]] uint64_t queueDepth() const noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        return static_cast<uint64_t>(mReads.size() + mWrites.size() + mBackground.size());
    }

    bool waitIdle() noexcept
    {
        std::unique_lock<std::mutex> lock(mMutex);
        auto lastProgress = std::chrono::steady_clock::now();
        size_t lastInFlight = mInFlight;
        size_t lastPending = mPendingActivations;
        while (mInFlight != 0 || mPendingActivations != 0)
        {
            if (mPendingActivations != 0 && isDiskIoContextDead())
            {
                return false;
            }
            if (mIdleCv.wait_for(
                    lock, kDeadContextWaitSlice, [this] { return mInFlight == 0 && mPendingActivations == 0; }))
            {
                return true;
            }
            if (mInFlight != lastInFlight || mPendingActivations != lastPending)
            {
                lastInFlight = mInFlight;
                lastPending = mPendingActivations;
                lastProgress = std::chrono::steady_clock::now();
            }
            else if (!mPaused && mPendingActivations != 0
                && std::chrono::steady_clock::now() - lastProgress >= kDeadContextProbeInterval)
            {
                lastProgress = std::chrono::steady_clock::now();
                if (checkAndLatchDeadCudaContext())
                {
                    return false;
                }
            }
        }
        return true;
    }

    // Called from a stream callback or directly on the host: must not call CUDA APIs or block on I/O.
    void submit(std::shared_ptr<DiskTransfer> const& transfer, bool fromPendingActivation = false) noexcept
    {
        auto const chunk = kDiskIoChunkBytes;
        size_t numPieces = 0;
        for (size_t task = 0; task < transfer->numTasks(); ++task)
        {
            numPieces += static_cast<size_t>((transfer->numBytes + chunk - 1) / chunk);
        }
        transfer->remaining.store(numPieces, std::memory_order_release);
        if (numPieces == 0)
        {
            transfer->finish();
            if (fromPendingActivation)
            {
                cancelPendingActivation();
            }
            return;
        }
        bool published = false;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            auto& queue = transfer->isRead()
                ? mReads
                : (transfer->isBackground && !transfer->promoted.load(std::memory_order_acquire) ? mBackground
                                                                                                 : mWrites);
            size_t const prevSize = queue.size();
            auto const queued = std::chrono::steady_clock::now();
            try
            {
                for (size_t task = 0; task < transfer->numTasks(); ++task)
                {
                    for (ssize_t offset = 0; offset < transfer->numBytes; offset += chunk)
                    {
                        queue.push_back(
                            Piece{transfer, task, offset, std::min(chunk, transfer->numBytes - offset), queued});
                    }
                }
                mInFlight += numPieces;
                published = true;
            }
            catch (...)
            {
                queue.resize(prevSize);
            }
            if (fromPendingActivation && published)
            {
                --mPendingActivations;
            }
        }
        if (!published)
        {
            // Retire the host ticket and stream fence before clearing mPendingActivations so waitForDiskIo()
            // cannot return early and fenced streams never hang.
            transfer->recordAllDestinationsFailed();
            transfer->recordFailure(ENOMEM);
            transfer->remaining.store(0, std::memory_order_release);
            transfer->remaining.notify_all();
            transfer->finish();
            if (fromPendingActivation)
            {
                cancelPendingActivation();
            }
            return;
        }
        mCv.notify_all();
    }

    //! Serves the queued pieces of a background write as required writes, and the rest of them once submitted.
    void promote(std::shared_ptr<DiskTransfer> const& transfer) noexcept
    {
        bool moved = false;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            if (transfer->promoted.load(std::memory_order_acquire))
            {
                return;
            }
            transfer->promoted.store(true, std::memory_order_release);
            // Compact mBackground in one O(N) pass to preserve FIFO order without repeated deque middle erases.
            auto writeIt = mBackground.begin();
            bool oom = false;
            for (auto it = mBackground.begin(); it != mBackground.end(); ++it)
            {
                if (!oom && it->transfer == transfer)
                {
                    try
                    {
                        mWrites.push_back(std::move(*it));
                        moved = true;
                        continue;
                    }
                    catch (std::exception const&)
                    {
                        oom = true; // out of memory: the remaining pieces stay background writes, which still run
                    }
                }
                if (writeIt != it)
                {
                    *writeIt = std::move(*it);
                }
                ++writeIt;
            }
            mBackground.erase(writeIt, mBackground.end());
        }
        // Workers may be asleep while the queued background pieces may not start yet, so wake them for the promoted
        // ones.
        if (moved)
        {
            mCv.notify_all();
        }
    }

private:
    struct Piece
    {
        std::shared_ptr<DiskTransfer> transfer;
        size_t task;
        ssize_t offset;
        ssize_t length;
        std::chrono::steady_clock::time_point queued;
    };

    // Testing only: a background piece may start once it has been queued for mBackgroundDelay.
    [[nodiscard]] bool backgroundReady(std::chrono::steady_clock::time_point now) const noexcept
    {
        return !mBackground.empty() && now - mBackground.front().queued >= mBackgroundDelay;
    }

    [[nodiscard]] bool hasWork(std::chrono::steady_clock::time_point now) const noexcept
    {
        return !mPaused && (!mReads.empty() || !mWrites.empty() || backgroundReady(now));
    }

    // Called with mMutex held and hasWork(now).
    std::deque<Piece>& nextQueue(std::chrono::steady_clock::time_point now)
    {
        bool const readsWaiting = !mReads.empty();
        if (!readsWaiting || !mServedAgedPiece)
        {
            auto const overdue = [now](std::deque<Piece> const& queue, auto maxWait)
            { return !queue.empty() && now - queue.front().queued >= maxWait; };
            if (overdue(mWrites, kRequiredWriteMaxWait))
            {
                mServedAgedPiece = readsWaiting;
                return mWrites;
            }
            if (backgroundReady(now) && overdue(mBackground, kBackgroundWriteMaxWait))
            {
                mServedAgedPiece = readsWaiting;
                return mBackground;
            }
        }
        mServedAgedPiece = false;
        if (readsWaiting)
        {
            return mReads;
        }
        return !mWrites.empty() || !backgroundReady(now) ? mWrites : mBackground;
    }

    void run()
    {
        AlignedBounceBuffer bounce;
        for (;;)
        {
            Piece piece;
            {
                std::unique_lock<std::mutex> lock(mMutex);
                auto now = std::chrono::steady_clock::now();
                while (!hasWork(now))
                {
                    if (mPaused || mBackground.empty())
                    {
                        mCv.wait(lock);
                    }
                    else
                    {
                        // Only with a testing delay: wake when the oldest background piece may start.
                        mCv.wait_until(lock, mBackground.front().queued + mBackgroundDelay);
                    }
                    now = std::chrono::steady_clock::now();
                }
                auto& queue = nextQueue(now);
                piece = std::move(queue.front());
                queue.pop_front();
            }
            DiskTransfer& transfer = *piece.transfer;
            // Once a piece has failed, the transfer has failed: skip the syscalls of its remaining pieces.
            if (int const err = transfer.runPieceUnlessFailed(piece.task, piece.offset, piece.length, bounce); err != 0)
            {
                transfer.recordFailure(err);
            }
            if (transfer.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1)
            {
                transfer.finish();
                transfer.remaining.notify_all();
            }
            {
                std::lock_guard<std::mutex> lock(mMutex);
                if (--mInFlight == 0 && mPendingActivations == 0)
                {
                    mIdleCv.notify_all();
                }
            }
        }
    }

    mutable std::mutex mMutex;
    std::condition_variable mCv;
    std::condition_variable mIdleCv;
    size_t mInFlight = 0;                                    // pieces queued or running
    size_t mPendingActivations = 0;                          // transfers awaiting stream callback activation
    bool mServedAgedPiece = false;                           // the last piece jumped the queue while reads were waiting
    bool mPaused = false;                                    // testing only: setDiskIoPausedForTesting
    std::chrono::steady_clock::duration mBackgroundDelay{0}; // testing only: delayBackgroundDiskWritesForTesting
    std::deque<Piece> mReads;                                // restores: on the critical path
    std::deque<Piece> mWrites;                               // required evictions to disk
    std::deque<Piece> mBackground;                           // write-through and reserve writes
};

// Set once by configureAsyncDiskIo, before gAsyncDiskIoThreads. Intentionally leaked: detached workers may
// still be waiting on it during static destruction.
std::atomic<DiskIoPool*> gDiskIoPool{nullptr};

DiskIoPool& diskIoPool()
{
    return *gDiskIoPool.load(std::memory_order_acquire);
}

} // namespace

struct BackgroundDiskWrites
{
    std::vector<std::weak_ptr<DiskTransfer>> transfers;
};

namespace
{

struct DiskLaunch
{
    std::shared_ptr<DiskTransfer> transfer;
};

CUDA_CB void hostFnSubmitDiskTransfer(void* userData) noexcept
{
    std::unique_ptr<DiskLaunch> const launch(static_cast<DiskLaunch*>(userData));
    if (launch->transfer->ioTicket)
    {
        launch->transfer->ioTicket->markCudaActivated();
    }
    diskIoPool().submit(launch->transfer, /*fromPendingActivation=*/true);
}

void waitForTransfer(DiskTransfer const& transfer) noexcept
{
    // The worker that runs the last piece notifies.
    for (size_t left = transfer.remaining.load(std::memory_order_acquire); left != 0;
         left = transfer.remaining.load(std::memory_order_acquire))
    {
        transfer.remaining.wait(left);
    }
}

// Fallback without stream memory operations: still parallel, but the callback waits for the transfer.
CUDA_CB void hostFnRunDiskTransfer(void* userData) noexcept
{
    std::unique_ptr<DiskLaunch> const launch(static_cast<DiskLaunch*>(userData));
    auto const transfer = launch->transfer;
    if (transfer->ioTicket)
    {
        transfer->ioTicket->markCudaActivated();
    }
    diskIoPool().submit(transfer, /*fromPendingActivation=*/true);
    waitForTransfer(*transfer);
}

// Runs after hostFnSubmitDiskTransfer on the same stream, so the transfer's pieces are already counted.
CUDA_CB void hostFnWaitDiskTransfer(void* userData) noexcept
{
    std::unique_ptr<DiskLaunch> const launch(static_cast<DiskLaunch*>(userData));
    waitForTransfer(*launch->transfer);
}

// Synchronous path (used when no disk I/O pool is running, disk_io_threads == 0).
CUDA_CB void hostFnSyncDiskTransfer(void* userData) noexcept
{
    std::unique_ptr<DiskLaunch> const launch(static_cast<DiskLaunch*>(userData));
    if (launch->transfer->ioTicket)
    {
        launch->transfer->ioTicket->markCudaActivated();
    }
    runTransferSynchronously(*launch->transfer);
    endSyncCallback();
}

bool asyncDiskIo() noexcept
{
    return gAsyncDiskIoThreads.load(std::memory_order_acquire) > 0;
}

CUresult launchDiskTransferFenced(std::shared_ptr<DiskTransfer> transfer, CUstream stream) noexcept
{
    recordDiskLaunchContext();
    if (!asyncDiskIo())
    {
        std::unique_ptr<DiskLaunch> launch(new (std::nothrow) DiskLaunch{transfer});
        if (!launch)
        {
            transfer->failLaunch(ENOMEM);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        beginSyncCallback();
        CUresult const result = cuLaunchHostFunc(stream, hostFnSyncDiskTransfer, launch.get());
        if (result == CUDA_SUCCESS)
        {
            static_cast<void>(launch.release());
            return CUDA_SUCCESS;
        }
        endSyncCallback();
        transfer->failLaunch(EIO);
        return result;
    }

    CompletionFlags* const flags = completionFlags();
    if (flags == nullptr)
    {
        std::unique_ptr<DiskLaunch> launch(new (std::nothrow) DiskLaunch{transfer});
        if (!launch)
        {
            transfer->failLaunch(ENOMEM);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        diskIoPool().beginPendingActivation();
        CUresult const result = cuLaunchHostFunc(stream, hostFnRunDiskTransfer, launch.get());
        if (result == CUDA_SUCCESS)
        {
            static_cast<void>(launch.release());
            return CUDA_SUCCESS;
        }
        diskIoPool().cancelPendingActivation();
        transfer->failLaunch(EIO);
        return result;
    }
    uint64_t const ticket = flags->nextTicket.fetch_add(1);
    if (ticket > kNumCompletionFlags)
    {
        // Never reuse a flag word whose previous transfer is still in flight. Whoever stores the word notifies.
        auto word = flagWord(*flags, ticket);
        for (uint64_t seen = word.load(std::memory_order_acquire); seen < ticket - kNumCompletionFlags;
             seen = word.load(std::memory_order_acquire))
        {
            word.wait(seen, std::memory_order_acquire);
        }
    }
    transfer->flagTicket = ticket;
    auto const submitted = transfer;
    std::unique_ptr<DiskLaunch> launch(new (std::nothrow) DiskLaunch{std::move(transfer)});
    if (!launch)
    {
        submitted->failLaunch(ENOMEM);
        auto word = flagWord(*flags, ticket);
        word.store(ticket, std::memory_order_release);
        word.notify_all();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    diskIoPool().beginPendingActivation();
    if (CUresult const result = cuLaunchHostFunc(stream, hostFnSubmitDiskTransfer, launch.get());
        result != CUDA_SUCCESS)
    {
        diskIoPool().cancelPendingActivation();
        submitted->failLaunch(EIO);
        // Retire the ticket, or the transfer that reuses its word after the ring wraps would wait forever.
        auto word = flagWord(*flags, ticket);
        word.store(ticket, std::memory_order_release);
        word.notify_all();
        return result;
    }
    static_cast<void>(launch.release()); // owned by the callback now
    CUresult const waitResult = cuStreamWaitValue64(
        stream, flags->device + (ticket % kNumCompletionFlags) * sizeof(uint64_t), ticket, CU_STREAM_WAIT_VALUE_GEQ);
    if (waitResult == CUDA_SUCCESS)
    {
        return CUDA_SUCCESS;
    }
    // The transfer will run regardless, so the stream must not move past it: wait in a host function instead.
    std::unique_ptr<DiskLaunch> waitLaunch(new (std::nothrow) DiskLaunch{submitted});
    if (!waitLaunch || cuLaunchHostFunc(stream, hostFnWaitDiskTransfer, waitLaunch.get()) != CUDA_SUCCESS)
    {
        // Neither fence could be installed after activation was queued: drain before returning so the caller cannot
        // recycle staging or destination buffers while workers still access them.
        if (cuStreamSynchronize(stream) == CUDA_SUCCESS)
        {
            static_cast<void>(submitted->ioTicket->wait());
        }
        return waitResult;
    }
    static_cast<void>(waitLaunch.release());
    TLLM_LOG_WARNING(
        "[kvCacheManagerV2Utils] cuStreamWaitValue64 failed (%d); the stream waits for the disk transfer in a host "
        "function",
        static_cast<int>(waitResult));
    return CUDA_SUCCESS;
}

CUresult launchDiskTransferUnfenced(std::shared_ptr<DiskTransfer> transfer, CUstream stream) noexcept
{
    if (stream != nullptr)
    {
        recordDiskLaunchContext();
    }
    if (asyncDiskIo())
    {
        if (stream == nullptr)
        {
            diskIoPool().submit(transfer, /*fromPendingActivation=*/false);
            return CUDA_SUCCESS;
        }
        std::unique_ptr<DiskLaunch> launch(new (std::nothrow) DiskLaunch{transfer});
        if (!launch)
        {
            transfer->failLaunch(ENOMEM);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        diskIoPool().beginPendingActivation();
        CUresult const result = cuLaunchHostFunc(stream, hostFnSubmitDiskTransfer, launch.get());
        if (result == CUDA_SUCCESS)
        {
            static_cast<void>(launch.release());
            return CUDA_SUCCESS;
        }
        diskIoPool().cancelPendingActivation();
        transfer->failLaunch(EIO);
        return result;
    }
    if (stream == nullptr)
    {
        runTransferSynchronously(*transfer);
        return CUDA_SUCCESS;
    }
    std::unique_ptr<DiskLaunch> launch(new (std::nothrow) DiskLaunch{transfer});
    if (!launch)
    {
        transfer->failLaunch(ENOMEM);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    beginSyncCallback();
    CUresult const result = cuLaunchHostFunc(stream, hostFnSyncDiskTransfer, launch.get());
    if (result == CUDA_SUCCESS)
    {
        static_cast<void>(launch.release());
        return CUDA_SUCCESS;
    }
    endSyncCallback();
    transfer->failLaunch(EIO);
    return result;
}

std::shared_ptr<DiskTransfer> makeReadTransfer(
    std::vector<Task<MemAddress, DiskAddress>> tasks, ssize_t numBytes, bool awaitingCudaActivation)
{
    auto transfer = std::make_shared<DiskTransfer>();
    transfer->kind = TransferKind::kRead;
    transfer->reads = std::move(tasks);
    transfer->numBytes = numBytes;
    transfer->ioTicket = std::make_shared<DiskIoTicket>(awaitingCudaActivation);
    return transfer;
}

std::shared_ptr<DiskTransfer> makeWriteTransfer(
    std::vector<Task<DiskAddress, MemAddress>> tasks, ssize_t numBytes, bool isBackground, bool awaitingCudaActivation)
{
    auto transfer = std::make_shared<DiskTransfer>();
    transfer->kind = TransferKind::kWrite;
    transfer->numBytes = numBytes;
    transfer->ioTicket = std::make_shared<DiskIoTicket>(awaitingCudaActivation);
    size_t const totalBytes = static_cast<size_t>(numBytes) * tasks.size();
    transfer->pendingWriteTrackedBytes.store(totalBytes, std::memory_order_relaxed);
    diskIoGlobalState().pendingWriteBytes.fetch_add(totalBytes, std::memory_order_relaxed);
    bool const inBackgroundScope = tBackgroundDiskWrites != nullptr;
    transfer->isBackground = isBackground || inBackgroundScope;
    if (inBackgroundScope && asyncDiskIo())
    {
        transfer->backgroundBudgetBytes.store(totalBytes, std::memory_order_relaxed);
        gBackgroundDiskWriteBytes.fetch_add(totalBytes, std::memory_order_relaxed);
        try
        {
            tBackgroundDiskWrites->transfers.push_back(transfer);
        }
        catch (std::exception const&)
        {
            // Out of memory: the write cannot be promoted later, but it still runs as a background write.
        }
    }
    transfer->writes = std::move(tasks);
    return transfer;
}

std::shared_ptr<DiskTransfer> makeCopyTransfer(
    std::vector<Task<DiskAddress, DiskAddress>> tasks, ssize_t numBytes, bool isBackground, bool awaitingCudaActivation)
{
    auto transfer = std::make_shared<DiskTransfer>();
    transfer->kind = TransferKind::kCopy;
    transfer->isBackground = isBackground || tBackgroundDiskWrites != nullptr;
    transfer->numBytes = numBytes;
    transfer->ioTicket = std::make_shared<DiskIoTicket>(awaitingCudaActivation);
    size_t const totalBytes = static_cast<size_t>(numBytes) * tasks.size();
    transfer->pendingWriteTrackedBytes.store(totalBytes, std::memory_order_relaxed);
    diskIoGlobalState().pendingWriteBytes.fetch_add(totalBytes, std::memory_order_relaxed);
    transfer->copies = std::move(tasks);
    return transfer;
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
    // Without the record (out of memory) the writes are still background writes; they just cannot be promoted.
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
    gInjectedWriteFailures.store(count, std::memory_order_relaxed);
}

void injectDiskIoFaultsForTesting(uint64_t readFailures, uint64_t writeFailures) noexcept
{
    gInjectedReadFailures.store(readFailures, std::memory_order_relaxed);
    gInjectedWriteFailures.store(writeFailures, std::memory_order_relaxed);
}

void setDiskIoPausedForTesting(bool paused) noexcept
{
    gDiskIoPaused.store(paused, std::memory_order_release);
    if (asyncDiskIo())
    {
        diskIoPool().setPaused(paused);
    }
}

void delayBackgroundDiskWritesForTesting(double seconds) noexcept
{
    if (asyncDiskIo())
    {
        diskIoPool().delayBackground(std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(seconds > 0 ? seconds : 0.0)));
    }
}

DiskIoStats getAndResetDiskIoPoolStats() noexcept
{
    auto& state = diskIoGlobalState();
    DiskIoStats stats;
    stats.readBytes = state.readBytes.exchange(0, std::memory_order_relaxed);
    stats.writeBytes = state.writeBytes.exchange(0, std::memory_order_relaxed);
    stats.requiredWriteBytes = state.requiredWriteBytes.exchange(0, std::memory_order_relaxed);
    stats.backgroundWriteBytes = state.backgroundWriteBytes.exchange(0, std::memory_order_relaxed);
    stats.readOps = state.readOps.exchange(0, std::memory_order_relaxed);
    stats.writeOps = state.writeOps.exchange(0, std::memory_order_relaxed);
    stats.readErrors = state.readErrors.exchange(0, std::memory_order_relaxed);
    stats.writeErrors = state.writeErrors.exchange(0, std::memory_order_relaxed);
    stats.busyTimeNs = state.busyTimeNs.exchange(0, std::memory_order_relaxed);
    stats.queueDepth = asyncDiskIo() ? diskIoPool().queueDepth() : 0;
    stats.pendingWriteBytes = state.pendingWriteBytes.load(std::memory_order_relaxed);
    return stats;
}

uint64_t pendingDiskWriteBytes() noexcept
{
    return diskIoGlobalState().pendingWriteBytes.load(std::memory_order_relaxed);
}

bool waitForDiskIo() noexcept
{
    bool ok = waitSyncCallbacksIdle();
    if (asyncDiskIo())
    {
        ok = diskIoPool().waitIdle() && ok;
    }
    return ok;
}

void configureAsyncDiskIo(size_t numThreads) noexcept
{
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    // The pool is process-wide and lives until exit: a later request cannot resize it or turn it off.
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
        pool = new (std::nothrow) DiskIoPool;
        if (pool == nullptr)
        {
            return;
        }
        gDiskIoPool.store(pool, std::memory_order_release);
    }
    size_t const started = pool->start(numThreads);
    if (started == 0)
    {
        TLLM_LOG_WARNING("[kvCacheManagerV2Utils] no disk I/O thread started; using synchronous disk I/O");
        return;
    }
    gAsyncDiskIoThreads.store(started, std::memory_order_release);
    TLLM_LOG_INFO("[kvCacheManagerV2Utils] async disk I/O: threads=%zu", started);
}

CUresult copyDiskToDisk(std::vector<Task<DiskAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept
{
    return copyDiskToDisk(std::move(tasks), numBytes, stream, nullptr);
}

CUresult copyDiskToDisk(std::vector<Task<DiskAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream,
    std::shared_ptr<DiskIoTicket>* outTicket) noexcept
{
    forgetFailedDiskWrites(tasks);
    try
    {
        if (tasks.empty() || numBytes <= 0)
        {
            if (outTicket != nullptr)
            {
                *outTicket = DiskIoTicket::makeCompleted();
            }
            return CUDA_SUCCESS;
        }
        auto transfer
            = makeCopyTransfer(std::move(tasks), numBytes, /*isBackground=*/false, /*awaitingCudaActivation=*/true);
        auto ticket = transfer->ioTicket;
        CUresult const result = launchDiskTransferFenced(std::move(transfer), stream);
        if (outTicket != nullptr)
        {
            *outTicket = std::move(ticket);
        }
        return result;
    }
    catch (...)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
}

CUresult copyDiskToHost(std::vector<Task<MemAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept
{
    return copyDiskToHost(std::move(tasks), numBytes, stream, nullptr);
}

CUresult copyDiskToHost(std::vector<Task<MemAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream,
    std::shared_ptr<DiskIoTicket>* outTicket) noexcept
{
    try
    {
        if (tasks.empty() || numBytes <= 0)
        {
            if (outTicket != nullptr)
            {
                *outTicket = DiskIoTicket::makeCompleted();
            }
            return CUDA_SUCCESS;
        }
        auto transfer = makeReadTransfer(std::move(tasks), numBytes, /*awaitingCudaActivation=*/true);
        auto ticket = transfer->ioTicket;
        CUresult const result = launchDiskTransferFenced(std::move(transfer), stream);
        if (outTicket != nullptr)
        {
            *outTicket = std::move(ticket);
        }
        return result;
    }
    catch (...)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
}

CUresult copyHostToDisk(std::vector<Task<DiskAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept
{
    return copyHostToDisk(std::move(tasks), numBytes, stream, nullptr);
}

CUresult copyHostToDisk(std::vector<Task<DiskAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream,
    std::shared_ptr<DiskIoTicket>* outTicket) noexcept
{
    forgetFailedDiskWrites(tasks);
    try
    {
        if (tasks.empty() || numBytes <= 0)
        {
            if (outTicket != nullptr)
            {
                *outTicket = DiskIoTicket::makeCompleted();
            }
            return CUDA_SUCCESS;
        }
        auto transfer
            = makeWriteTransfer(std::move(tasks), numBytes, /*isBackground=*/false, /*awaitingCudaActivation=*/true);
        auto ticket = transfer->ioTicket;
        CUresult const result = launchDiskTransferFenced(std::move(transfer), stream);
        if (outTicket != nullptr)
        {
            *outTicket = std::move(ticket);
        }
        return result;
    }
    catch (...)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
}

std::shared_ptr<DiskIoTicket> copyDiskToHostUnfenced(
    std::vector<Task<MemAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream)
{
    if (tasks.empty() || numBytes <= 0)
    {
        return DiskIoTicket::makeCompleted();
    }
    auto transfer = makeReadTransfer(std::move(tasks), numBytes, /*awaitingCudaActivation=*/stream != nullptr);
    auto ticket = transfer->ioTicket;
    cuCheck(launchDiskTransferUnfenced(std::move(transfer), stream));
    return ticket;
}

std::shared_ptr<DiskIoTicket> copyHostToDiskUnfenced(
    std::vector<Task<DiskAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream, bool isBackground)
{
    forgetFailedDiskWrites(tasks);
    if (tasks.empty() || numBytes <= 0)
    {
        return DiskIoTicket::makeCompleted();
    }
    auto transfer
        = makeWriteTransfer(std::move(tasks), numBytes, isBackground, /*awaitingCudaActivation=*/stream != nullptr);
    auto ticket = transfer->ioTicket;
    cuCheck(launchDiskTransferUnfenced(std::move(transfer), stream));
    return ticket;
}

std::shared_ptr<DiskIoTicket> copyDiskToDiskUnfenced(
    std::vector<Task<DiskAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream, bool isBackground)
{
    forgetFailedDiskWrites(tasks);
    if (tasks.empty() || numBytes <= 0)
    {
        return DiskIoTicket::makeCompleted();
    }
    auto transfer
        = makeCopyTransfer(std::move(tasks), numBytes, isBackground, /*awaitingCudaActivation=*/stream != nullptr);
    auto ticket = transfer->ioTicket;
    cuCheck(launchDiskTransferUnfenced(std::move(transfer), stream));
    return ticket;
}

CUresult copyHostToHost(std::vector<Task<MemAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept
{
    using Data = UserData<MemAddress, MemAddress>;
    auto data = std::make_unique<Data>(Data{std::move(tasks), numBytes});
    return cuLaunchHostFunc(stream, hostFnHostToHostCopy, data.release());
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
