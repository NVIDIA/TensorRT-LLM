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

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <sys/types.h>
#include <thread>
#include <unordered_map>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! Snapshot of async disk I/O writer concurrency cap statistics.
struct DiskIoWriteCapStats
{
    size_t threads = 0;
    size_t maxWriters = 0;
    size_t peakWriters = 0;
    uint64_t readsPastCappedWrites = 0;
    uint64_t expiredWriteHolds = 0;
};

//! Snapshot of disk write-behind staging, buffer-pool, and failure statistics.
struct DiskWriteBehindStats
{
    size_t processCapacityBytes = 0;
    size_t logicalReservedBytes = 0;
    size_t liveAllocatedBytes = 0;
    size_t allocatingBytes = 0;
    size_t freeBytes = 0;
    size_t releasingBytes = 0;
    size_t peakPhysicalBytes = 0;
    uint64_t bufferAllocations = 0;
    uint64_t bufferReuses = 0;
    size_t stagedPages = 0;
    size_t failedPages = 0;
    size_t trackedPages = 0;
    size_t activePositiveInstances = 0;
    uint64_t flushPermanentFailures = 0;
    uint64_t rejectedFailedReads = 0;
};

//! Read-only host-memory budget snapshot for disk write-behind staging.
struct DiskWriteBehindHostBudgetSnapshot
{
    size_t processCapacityBytes = 0;
    size_t residentBytes = 0;
    size_t activePositiveInstances = 0;
    size_t releasingBytes = 0;
    uint64_t releaseBeginEpoch = 0;
};

//! Environment variable limiting concurrent disk write workers (0: unlimited).
inline constexpr char const* kDiskIoMaxWriteThreadsEnvVar = "TLLM_KV_DISK_IO_MAX_WRITE_THREADS";

//! Default piece size for splitting async disk transfers across workers (4 MiB).
inline constexpr ssize_t kDefaultDiskIoChunkBytes = ssize_t{4} << 20;

//! Maximum flush attempts before a staged page stops retrying and stays readable in staging.
inline constexpr uint32_t kDefaultMaxFlushAttempts = 3;

//! Parse a non-negative decimal integer from \p env (empty/null -> 0).
//! Sets \p valid to false on invalid syntax or overflow and returns 0.
[[nodiscard]] size_t parseDiskIoMaxWriteThreads(char const* env, bool* valid = nullptr) noexcept;

//! Parse TLLM_KV_DISK_IO_MAX_WRITE_THREADS; logs a warning and returns 0 (unlimited) on invalid input.
[[nodiscard]] size_t parseDiskIoMaxWriteThreadsEnv() noexcept;

//! Complete POSIX pwrite loop handling EINTR and partial writes.
[[nodiscard]] bool diskWriteAll(int fd, ssize_t pos, void const* data, ssize_t size) noexcept;

//! Complete POSIX pread loop handling EINTR and partial reads.
[[nodiscard]] bool diskReadAll(int fd, ssize_t pos, void* data, ssize_t size) noexcept;

//! Global write-failure injection counter shared by sync and async disk writes (testing only).
void setInjectedDiskWriteFailures(uint64_t count) noexcept;
[[nodiscard]] bool takeInjectedDiskWriteFailure() noexcept;
[[nodiscard]] uint64_t injectedDiskWriteFailuresRemaining() noexcept;

//! Global staging-buffer allocation failure toggle (testing only).
void setFailDiskStagingAllocation(bool fail) noexcept;
[[nodiscard]] bool failDiskStagingAllocation() noexcept;

class DiskWriteBehindCore;
struct DiskWriteBehindInstance;
struct DiskPageSlotState;
struct DiskFileHandle;

//! Intrusive node tracking one in-flight untracked write batch targeting a specific file.
//! Linked onto DiskFileHandle (or DiskWriteBehindCore's unregistered fallback list) at enqueue time
//! and unlinked after completion or cancellation so exact-slot preflight checks incur zero heap
//! allocation on the clean zero-quota path and never wait across unrelated slots.
struct DiskInFlightUntrackedNode
{
    using MatchPosFn = bool (*)(void const* owner, int fd, ssize_t pos) noexcept;

    std::shared_ptr<DiskFileHandle> fileHandle;
    DiskWriteBehindCore* core = nullptr;
    uint64_t enqueueOrder = 0;
    MatchPosFn matchPos = nullptr;
    void const* owner = nullptr;
    DiskInFlightUntrackedNode* prev = nullptr;
    DiskInFlightUntrackedNode* next = nullptr;
    bool linked = false;
};

//! Mutex-guarded intrusive list of in-flight untracked write nodes.
//! Shared by DiskFileHandle (per-file isolation) and DiskWriteBehindCore (unregistered fallback).
struct DiskInFlightUntrackedList
{
    mutable std::mutex mutex;
    DiskInFlightUntrackedNode* head = nullptr;
    DiskInFlightUntrackedNode* tail = nullptr;

    DiskInFlightUntrackedList() = default;
    DiskInFlightUntrackedList(DiskInFlightUntrackedList const&) = delete;
    DiskInFlightUntrackedList& operator=(DiskInFlightUntrackedList const&) = delete;

    void link(DiskInFlightUntrackedNode& node) noexcept;
    [[nodiscard]] bool unlink(DiskInFlightUntrackedNode& node) noexcept;
    [[nodiscard]] bool hasPendingAfter(int targetFd, ssize_t pos, uint64_t minOrder) const noexcept;
};

//! Non-copyable, non-movable set of intrusive nodes for one write batch's distinct untracked files.
//! Keeps the common single-file path allocation-free via inline storage and prevents linked nodes
//! from ever being moved or reallocated.
struct DiskInFlightUntrackedNodeSet
{
    DiskInFlightUntrackedNode primary{};
    std::unique_ptr<DiskInFlightUntrackedNode[]> extra;
    size_t extraCount = 0;

    DiskInFlightUntrackedNodeSet() = default;
    DiskInFlightUntrackedNodeSet(DiskInFlightUntrackedNodeSet const&) = delete;
    DiskInFlightUntrackedNodeSet& operator=(DiskInFlightUntrackedNodeSet const&) = delete;
    DiskInFlightUntrackedNodeSet(DiskInFlightUntrackedNodeSet&&) = delete;
    DiskInFlightUntrackedNodeSet& operator=(DiskInFlightUntrackedNodeSet&&) = delete;

    ~DiskInFlightUntrackedNodeSet() noexcept
    {
        unlinkAll(/*notifyWaiters=*/true);
    }

    void registerForFiles(DiskWriteBehindCore& wb, void const* owner, uint64_t enqueueOrder,
        DiskInFlightUntrackedNode::MatchPosFn matchFn,
        std::vector<std::pair<int, std::shared_ptr<DiskFileHandle>>> const& distinctUntrackedFiles);
    void unlinkAll(bool notifyWaiters = true) noexcept;
};

//! Lifetime handle for a registered disk pool file descriptor.
//! Transfers and tracked slots retain shared ownership so ::close(fd) is deferred past any late
//! CUDA callback or in-flight worker piece during poisoned teardown, preventing OS fd-reuse corruption.
struct DiskFileHandle
{
    int fd = -1;
    uint64_t fileGeneration = 0;
    std::shared_ptr<DiskWriteBehindInstance> instance;
    bool ownsFd = false;
    std::atomic<bool> retired{false};
    DiskInFlightUntrackedList inFlightWrites;

    // Pre-provisioned per-slot failure bitmap and per-file overflow state, guarded by DiskWriteBehindCore::mPageMutex.
    struct EmergencySlotDetail
    {
        size_t slotIdx = 0;
        uint64_t failedSubmitOrder = 0;
        uint64_t failedOrder = 0;
        size_t activeWriters = 0;
        ssize_t failedExtentBytes = 0;
    };

    static constexpr size_t kEmergencyDetailCap = 64;

    size_t emergencySlotSize = 0;
    size_t emergencySlotCount = 0;
    std::vector<uint64_t> emergencySlotBits;
    size_t emergencySlotFailedCount = 0;
    size_t emergencyFallbackCount = 0;
    std::array<EmergencySlotDetail, kEmergencyDetailCap> emergencySlotDetails{};
    size_t emergencySlotDetailCount = 0;
    size_t activeOverflowEmergencyWriters = 0;
    bool emergencyDetailOverflow = false;
    size_t activeUnalignedOverflowWriters = 0;
    bool emergencyOverflow = false;
    bool emergencyCountedInCore = true;
    std::atomic<size_t> trackedFailedSlots{0};
    std::atomic<bool> hasEmergencyFailures{false};

    [[nodiscard]] bool hasFailureState() const noexcept
    {
        return trackedFailedSlots.load(std::memory_order_acquire) > 0
            || hasEmergencyFailures.load(std::memory_order_acquire);
    }

    // Per-file in-flight operation lease guarded by opMutex (leaf lock, never nested with core/pool locks).
    // Retirement sets retired=true under opMutex so tryAcquireOp() and markRetired() serialize atomically.
    mutable std::mutex opMutex;
    mutable std::condition_variable opCv;
    size_t activeOps = 0;

    [[nodiscard]] bool tryAcquireOp() noexcept
    {
        std::lock_guard<std::mutex> lock(opMutex);
        if (retired.load(std::memory_order_relaxed))
        {
            return false;
        }
        ++activeOps;
        return true;
    }

    void releaseOp() noexcept
    {
        bool idle = false;
        {
            std::lock_guard<std::mutex> lock(opMutex);
            assert(activeOps > 0);
            idle = (--activeOps == 0);
        }
        if (idle)
        {
            opCv.notify_all();
        }
    }

    void markRetired() noexcept
    {
        std::lock_guard<std::mutex> lock(opMutex);
        retired.store(true, std::memory_order_release);
    }

    void waitOpsIdle() const noexcept
    {
        std::unique_lock<std::mutex> lock(opMutex);
        opCv.wait(lock, [this]() { return activeOps == 0; });
    }

    DiskFileHandle(int fdIn, uint64_t genIn, std::shared_ptr<DiskWriteBehindInstance> instIn, bool ownsFdIn) noexcept
        : fd(fdIn)
        , fileGeneration(genIn)
        , instance(std::move(instIn))
        , ownsFd(ownsFdIn)
    {
    }

    ~DiskFileHandle() noexcept;

    DiskFileHandle(DiskFileHandle const&) = delete;
    DiskFileHandle& operator=(DiskFileHandle const&) = delete;
};

//! Move-only RAII lease keeping DiskFileHandle::activeOps > 0 across one in-flight callback, worker piece, or syscall.
class DiskFileOpLease
{
public:
    DiskFileOpLease() noexcept = default;

    ~DiskFileOpLease() noexcept
    {
        reset();
    }

    DiskFileOpLease(DiskFileOpLease&& other) noexcept
        : mHandle(std::move(other.mHandle))
    {
    }

    DiskFileOpLease& operator=(DiskFileOpLease&& other) noexcept
    {
        if (this != &other)
        {
            reset();
            mHandle = std::move(other.mHandle);
        }
        return *this;
    }

    DiskFileOpLease(DiskFileOpLease const&) = delete;
    DiskFileOpLease& operator=(DiskFileOpLease const&) = delete;

    [[nodiscard]] static DiskFileOpLease tryAcquire(std::shared_ptr<DiskFileHandle> handle) noexcept
    {
        if (handle != nullptr && handle->tryAcquireOp())
        {
            return DiskFileOpLease(std::move(handle));
        }
        return {};
    }

    void reset() noexcept
    {
        if (auto handle = std::move(mHandle))
        {
            handle->releaseOp();
        }
    }

    [[nodiscard]] DiskFileHandle const* handle() const noexcept
    {
        return mHandle.get();
    }

    [[nodiscard]] explicit operator bool() const noexcept
    {
        return mHandle != nullptr;
    }

private:
    explicit DiskFileOpLease(std::shared_ptr<DiskFileHandle> handle) noexcept
        : mHandle(std::move(handle))
    {
    }

    std::shared_ptr<DiskFileHandle> mHandle;
};

//! Key identifying one page slot within a specific open file generation.
struct DiskPageKey
{
    int fd = -1;
    uint64_t fileGeneration = 0;
    ssize_t pos = 0;

    bool operator<(DiskPageKey const& other) const noexcept
    {
        if (fd != other.fd)
        {
            return fd < other.fd;
        }
        if (fileGeneration != other.fileGeneration)
        {
            return fileGeneration < other.fileGeneration;
        }
        return pos < other.pos;
    }

    bool operator==(DiskPageKey const& other) const noexcept
    {
        return fd == other.fd && fileGeneration == other.fileGeneration && pos == other.pos;
    }
};

//! Immutable staged copy of a disk page; returns its physical buffer and logical reservation on final release.
class StagedDiskPage
{
public:
    StagedDiskPage(DiskWriteBehindCore& owner, std::shared_ptr<DiskWriteBehindInstance> instance,
        std::unique_ptr<std::byte[]> buffer, size_t size) noexcept;
    ~StagedDiskPage();

    StagedDiskPage(StagedDiskPage const&) = delete;
    StagedDiskPage& operator=(StagedDiskPage const&) = delete;

    [[nodiscard]] std::byte* data() noexcept
    {
        return mBuffer.get();
    }

    [[nodiscard]] std::byte const* data() const noexcept
    {
        return mBuffer.get();
    }

    [[nodiscard]] size_t size() const noexcept
    {
        return mSize;
    }

private:
    DiskWriteBehindCore& mOwner;
    std::shared_ptr<DiskWriteBehindInstance> mInstance;
    std::unique_ptr<std::byte[]> mBuffer;
    size_t mSize = 0;
};

//! Lifecycle state of a tracked disk page slot.
enum class DiskPageState : uint8_t
{
    kOnDisk = 0,        //!< Clean on disk.
    kStaging = 1,       //!< Staged write activated; host-to-staging copy in progress.
    kStaged = 2,        //!< Authoritative copy is in staging (flush queued, running, or permanently failed).
    kDirectWriting = 3, //!< Direct pwrite to disk is in progress.
    kFailed = 4,        //!< Last write failed without a readable staged copy; reads must fail.
};

//! Result of attempting to begin a write or flush piece on a page slot.
enum class DiskPageOpStatus : uint8_t
{
    kStart = 0,
    kSuperseded = 1,
    kWaitOlder = 2,
};

//! Result of attempting to begin a read on a page slot.
enum class DiskReadBeginStatus : uint8_t
{
    kReadFromDisk = 0,
    kServeFromStaged = 1,
    kFailed = 2,
    kWaitOlder = 3,
};

//! Per-instance write-behind quota record (zero-quota instances have effectiveLimit == 0).
struct DiskWriteBehindInstance
{
    uint64_t id = 0;
    size_t requestedBytes = 0;
    std::atomic<size_t> effectiveLimit{0};
    size_t logicalReserved = 0;
    bool isPositive = false;
    std::atomic<bool> active{true};
    std::atomic<size_t> trackedSlots{0};
};

//! Per-slot versioned coordination state. Stored in DiskWriteBehindCore::mPages and pinned by in-flight tasks so
//! completion and failure transitions never require heap allocations.
struct DiskPageSlotState
{
    DiskPageKey key{};
    std::shared_ptr<DiskWriteBehindInstance> ownerInstance;
    std::shared_ptr<DiskFileHandle> fileHandle;
    DiskPageState state = DiskPageState::kOnDisk;
    uint64_t latestSeq = 0;
    uint64_t stagedSeq = 0;
    std::shared_ptr<StagedDiskPage> stagedPage;
    bool flushPermanentlyFailed = false;

    uint64_t activePhysicalSeq = 0;
    size_t activePhysicalThreads = 0;
    size_t activeReaders = 0;
    size_t activeFailedUntrackedWriters = 0;
    size_t pendingFlushQueueOps = 0;

    size_t directWriteRemainingPieces = 0;
    bool directWriteFailed = false;
    ssize_t activeWriteBytes = 0;
    uint64_t activeWriteStartOrder = 0;

    size_t enqueuedWrites = 0;
    uint64_t failedSubmitOrder = 0;
    uint64_t failedOrder = 0;
    ssize_t failedExtentBytes = 0;
    bool retainedFailureReported = false;
    std::atomic<bool> retiring{false};
    std::atomic<bool> erased{false};
    std::atomic<uint32_t> urgentReaders{0};
};

//! Pin held by a failing untracked async write until all of its physical pieces finish.
struct DiskUntrackedFailurePin
{
    std::shared_ptr<DiskPageSlotState> slot;
    std::shared_ptr<DiskFileHandle> emergencyFileHandle;
    size_t emergencySlotIdx = 0;
    bool emergencyOnDetail = false;
    bool emergencyOnOverflow = false;
    bool emergencyUnalignedOverflow = false;
    bool emergencyUnregisteredOverflow = false;
    bool emergency = false;
};

//! Off-handle preallocated emergency slot failure bitmap prepared before DiskSlotPool::resize() touches disk.
struct DiskEmergencyBitmapReservation
{
    std::vector<uint64_t> bits;
    size_t slotSize = 0;
    size_t slotCount = 0;
};

//! Per-read-task pin ensuring every chunk of a multi-piece read observes one consistent page version.
struct DiskReadTaskPin
{
    enum class Kind : uint8_t
    {
        kUnpinned = 0,
        kDiskUntracked = 1,
        kDiskPinned = 2,
        kStaged = 3,
        kFailed = 4,
    };

    Kind kind = Kind::kUnpinned;
    bool singlePiece = false;
    size_t remainingPieces = 0;
    std::shared_ptr<StagedDiskPage> stagedPage;
    std::shared_ptr<DiskPageSlotState> pinnedSlot;
};

//! Pure-CPU write-behind page table, dual-accounted buffer pool, and per-instance quota tracker.
//! Lock hierarchy: mQuotaMutex, mBufferMutex, and mPageMutex are strictly leaf locks and are never nested.
class DiskWriteBehindCore
{
public:
    using StateChangeCallback = std::function<void()>;
    using UrgentReaderCallback = std::function<void(int fd, ssize_t pos)>;
    using PhysicalWriteHook = std::function<void(int fd, ssize_t pos, uint64_t seq, bool isFlush)>;

    DiskWriteBehindCore() = default;
    ~DiskWriteBehindCore() = default;

    DiskWriteBehindCore(DiskWriteBehindCore const&) = delete;
    DiskWriteBehindCore& operator=(DiskWriteBehindCore const&) = delete;

    void setStateChangeCallback(StateChangeCallback cb) noexcept;
    void setUrgentReaderCallback(UrgentReaderCallback cb) noexcept;
    void setPhysicalWriteHookForTesting(PhysicalWriteHook hook) noexcept;
    void invokePhysicalWriteHook(int fd, ssize_t pos, uint64_t seq, bool isFlush) const noexcept;

    //! Register a manager/tier instance with requested write-behind capacity.
    //! The first positive registration sets process cap C; zero-quota instances get effectiveLimit = 0.
    [[nodiscard]] std::shared_ptr<DiskWriteBehindInstance> registerInstance(size_t requestedBytes);

    //! Unregister an instance; when the last positive instance exits, idle staging buffers are released.
    void unregisterInstance(std::shared_ptr<DiskWriteBehindInstance> instance) noexcept;

    //! Register an open disk pool file descriptor under an instance and return its unique file generation (non-owning).
    [[nodiscard]] uint64_t registerFile(int fd, std::shared_ptr<DiskWriteBehindInstance> const& instance);

    //! Register an open disk pool file descriptor and transfer ::close(fd) ownership to the returned DiskFileHandle.
    [[nodiscard]] std::shared_ptr<DiskFileHandle> registerOwnedFile(
        int fd, std::shared_ptr<DiskWriteBehindInstance> const& instance);

    //! Allocate an off-handle emergency bitmap reservation for \p slotCount slots before growing a managed disk file.
    [[nodiscard]] DiskEmergencyBitmapReservation prepareFileSlots(
        std::shared_ptr<DiskFileHandle> const& handle, size_t slotSize, size_t slotCount) const;

    //! Commit a prepared emergency bitmap reservation (or shrink to \p reservation.slotCount) without allocating.
    void commitFileSlots(
        std::shared_ptr<DiskFileHandle> const& handle, DiskEmergencyBitmapReservation& reservation) noexcept;

    //! Pre-provision (or shrink) the allocation-free per-slot emergency failure bitmap for managed \p handle.
    //! Throws std::bad_alloc without mutating existing failure state if growing the bitmap fails.
    void reserveFileSlots(std::shared_ptr<DiskFileHandle> const& handle, size_t slotSize, size_t slotCount);

    //! Atomically retire \p handle under mPageMutex so no concurrent failure or write registration can
    //! insert new slots for it, and wake any waiters blocked on its slots.
    void retireFile(std::shared_ptr<DiskFileHandle> const& handle) noexcept;

    //! Unregister a file descriptor before closing/releasing it.
    void unregisterFile(int fd, uint64_t fileGeneration) noexcept;

    //! Resolve the current file generation and owning instance (nullptr for unregistered test fds).
    void resolveFile(
        int fd, uint64_t& fileGenerationOut, std::shared_ptr<DiskWriteBehindInstance>& instanceOut) const noexcept;

    //! Resolve the current DiskFileHandle for \p fd (nullptr for unregistered raw fds).
    [[nodiscard]] std::shared_ptr<DiskFileHandle> resolveFileHandle(int fd) const noexcept;

    //! Link / unlink an in-flight untracked write batch for exact-slot preflight visibility.
    void registerInFlightUntrackedWrite(DiskInFlightUntrackedNode& node) noexcept;
    void unregisterInFlightUntrackedWrite(DiskInFlightUntrackedNode& node, bool notifyWaiters = true) noexcept;
    [[nodiscard]] bool hasPendingUntrackedWriteAfter(
        int fd, std::shared_ptr<DiskFileHandle> const& handle, ssize_t pos, uint64_t minOrder) const noexcept;

    //! Testing only: override process-wide write-behind capacity directly (0 disables and trims idle buffers).
    void setCapacityForTesting(size_t bytes) noexcept;

    //! Reserve logical staging bytes for an active positive-quota instance (nullptr / unregistered fds return false).
    [[nodiscard]] bool tryReserveStaging(
        std::shared_ptr<DiskWriteBehindInstance> const& instance, size_t bytes) noexcept;

    //! Reserve up to \p maxPages whole pages of \p pageBytes each from \p instance's logical write-behind quota.
    //! Returns the number of pages actually reserved (0..maxPages).
    [[nodiscard]] size_t tryReserveStagingPages(
        std::shared_ptr<DiskWriteBehindInstance> const& instance, size_t pageBytes, size_t maxPages) noexcept;

    //! Release logical staging bytes previously reserved.
    void unreserveStaging(std::shared_ptr<DiskWriteBehindInstance> const& instance, size_t bytes) noexcept;

    //! Allocate or reuse a physical staging buffer of exact size \p bytes; throws std::bad_alloc if unavailable.
    [[nodiscard]] std::unique_ptr<std::byte[]> takeBuffer(size_t bytes);

    //! Return a physical buffer to the free list (or destroy it outside mBufferMutex) without modifying logical quota.
    void returnPhysicalBuffer(std::unique_ptr<std::byte[]> buffer, size_t bytes) noexcept;

    //! Return a physical buffer from ~StagedDiskPage() and then release its logical reservation.
    void returnBufferAndUnreserve(std::unique_ptr<std::byte[]> buffer, size_t bytes,
        std::shared_ptr<DiskWriteBehindInstance> const& instance) noexcept;

    //! Release all currently idle buffers in the free lists.
    void trimIdleBuffers() noexcept;

    //! Pre-allocate/ensure a slot entry before launching a write; returns nullptr on fast path for clean zero-quota
    //! slots when \p requireSlot is false. Throws std::bad_alloc if slot creation fails.
    //! When \p writeSeqOut is non-null, stores the monotonic enqueue-time write sequence for this write.
    [[nodiscard]] std::shared_ptr<DiskPageSlotState> prepareWriteSlot(int fd, ssize_t pos, bool requireSlot,
        uint64_t& fileGenOut, std::shared_ptr<DiskWriteBehindInstance>& instOut, uint64_t* writeSeqOut = nullptr);

    //! Variant of prepareWriteSlot() reusing a caller-cached (fileGen, inst, handle) resolution without relocking
    //! mQuotaMutex. Callers must pass the captured handle explicitly (nullptr only for known raw descriptors with
    //! fileGen == 0).
    [[nodiscard]] std::shared_ptr<DiskPageSlotState> prepareWriteSlotResolved(int fd, ssize_t pos, bool requireSlot,
        uint64_t fileGen, std::shared_ptr<DiskWriteBehindInstance> const& inst,
        std::shared_ptr<DiskFileHandle> const& preHandle, uint64_t* writeSeqOut = nullptr);

    //! Cancel a prepared write slot that never activated (optionally marking the slot failed if \p writeSeq is not
    //! already superseded by a newer write).
    void cancelPreparedWrite(std::shared_ptr<DiskPageSlotState> const& slot, bool markFailed, uint64_t writeSeq = 0,
        ssize_t writeBytes = 0) noexcept;

    //! Check whether \p (fd, pos) is already known failed with no pending write queued ahead of this read.
    [[nodiscard]] bool isKnownFailedForRead(int fd, ssize_t pos) const noexcept;

    //! Check whether (\p fd, \p pos) has an unsettled write (queued, staging, direct writing, or physical write
    //! active).
    [[nodiscard]] bool hasUnsettledWrite(int fd, ssize_t pos) const noexcept;

    //! Preflight a disk read source (\p fd, \p pos) before launching downstream consumers.
    //! Returns immediately for untracked, settled kStaged, or settled kOnDisk slots. If an unsettled write targets
    //! (\p fd, \p pos), waits until that write settles (kStaged, kOnDisk, or kFailed). Returns false when failed so
    //! copyDiskToHost / copyDiskToDisk can return an error synchronously before downstream H2D / decode is enqueued.
    [[nodiscard]] bool preflightReadSource(int fd, ssize_t pos) noexcept;

    //! Variant of preflightReadSource() reusing a caller-cached (fileGen, inst, handle) resolution without relocking
    //! mQuotaMutex. Callers must pass the captured handle explicitly (nullptr only for known raw descriptors with
    //! fileGen == 0).
    [[nodiscard]] bool preflightReadSourceResolved(int fd, ssize_t pos, uint64_t fileGen,
        std::shared_ptr<DiskWriteBehindInstance> const& inst, std::shared_ptr<DiskFileHandle> const& preHandle,
        ssize_t readBytes = 0) noexcept;

    //! Return the active process-wide write-behind staging cap in bytes (0 if disabled / unconfigured).
    [[nodiscard]] size_t processCapacityBytes() const noexcept;

    //! Fast check for whether any page state or emergency failure is tracked.
    [[nodiscard]] bool hasTrackedState() const noexcept;

    //! Fast check for whether any fail-closed emergency failure entry is active.
    [[nodiscard]] bool hasEmergencyFailure() const noexcept
    {
        return mHasEmergencyFailure.load(std::memory_order_acquire);
    }

    //! Fast check for whether any failed page or emergency failure entry is currently tracked.
    [[nodiscard]] bool hasFailureState() const noexcept
    {
        return mFailedPages.load(std::memory_order_acquire) > 0 || mHasEmergencyFailure.load(std::memory_order_acquire);
    }

    //! Fast check for whether a specific managed file (or unregistered fd when \p handle is null) may have failures.
    [[nodiscard]] bool hasFailureStateForFile(DiskFileHandle const* handle) const noexcept
    {
        if (!hasFailureState())
        {
            return false;
        }
        return handle != nullptr ? handle->hasFailureState() : true;
    }

    //! Monotonic sequence used to causally order untracked write submissions, failures, and recovery overwrites.
    [[nodiscard]] uint64_t nextOrderSeq() noexcept
    {
        return mOrderSeq.fetch_add(1, std::memory_order_acq_rel);
    }

    //! Fast check for whether \p inst is a zero-quota instance with no tracked slots and no emergency failure.
    [[nodiscard]] bool isCleanZeroQuotaInstance(std::shared_ptr<DiskWriteBehindInstance> const& inst) const noexcept
    {
        return inst != nullptr && inst->effectiveLimit.load(std::memory_order_acquire) == 0
            && inst->trackedSlots.load(std::memory_order_acquire) == 0
            && !mHasEmergencyFailure.load(std::memory_order_acquire);
    }

    //! Activate a staged write on \p slot and return its monotonic write sequence (0 if superseded or retiring).
    [[nodiscard]] uint64_t activateStagedWrite(
        std::shared_ptr<DiskPageSlotState> const& slot, uint64_t writeSeq = 0) noexcept;

    //! Publish a completed staged copy for \p seq; returns false if superseded or retiring.
    //! When \p reserveFlushQueueOp is true and publication succeeds, increments slot->pendingFlushQueueOps until
    //! releasePendingFlushQueueOp() runs after the flush piece is enqueued or dropped.
    [[nodiscard]] bool publishStagedPage(std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq,
        std::shared_ptr<StagedDiskPage> page, bool reserveFlushQueueOp = false) noexcept;

    //! Release one pending flush enqueue/requeue guard on \p slot after queue splice or retirement drop.
    void releasePendingFlushQueueOp(std::shared_ptr<DiskPageSlotState> const& slot) noexcept;

    //! Transition an activated staged write at \p seq into kDirectWriting when staging allocation fails.
    [[nodiscard]] bool fallbackStagedToDirect(std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq,
        size_t piecesPerTask, ssize_t writeBytes = 0) noexcept;

    //! Activate a direct write on \p slot and return its monotonic write sequence (0 if superseded or retiring).
    [[nodiscard]] uint64_t activateDirectWrite(std::shared_ptr<DiskPageSlotState> const& slot, size_t piecesPerTask,
        uint64_t writeSeq = 0, ssize_t writeBytes = 0) noexcept;

    //! Attempt to start executing a physical write piece for direct write \p seq.
    [[nodiscard]] DiskPageOpStatus tryBeginDirectWritePiece(
        std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq, uint64_t& observedEpochOut) noexcept;

    //! Complete one piece of a direct write \p seq.
    void endDirectWritePiece(
        std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq, bool pieceOk, bool ranPhysical) noexcept;

    //! Attempt to start executing a physical flush for staged page \p page at \p seq.
    //! When \p reservePendingQueueOpOnWait is true and status is kWaitOlder, increments slot->pendingFlushQueueOps
    //! until parkBlockedPiece() finishes re-enqueuing or dropping the retired piece.
    [[nodiscard]] DiskPageOpStatus tryBeginFlush(std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq,
        StagedDiskPage const* page, uint64_t& observedEpochOut, bool reservePendingQueueOpOnWait = false) noexcept;

    //! Complete a physical flush attempt. On permanent failure, the staged copy stays readable in staging.
    //! When \p keepPendingQueueOp is true, atomically increments slot->pendingFlushQueueOps before releasing
    //! activePhysicalThreads so discardPages() waits for requeueFlushRetry() to enqueue or drop the piece.
    void endFlush(std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq, StagedDiskPage const* page,
        bool written, bool permanentFailure, bool keepPendingQueueOp = false) noexcept;

    //! Attempt to pin and start a read piece using per-task \p pin.
    [[nodiscard]] DiskReadBeginStatus tryBeginReadTask(int fd, ssize_t pos, DiskReadTaskPin& pin,
        std::shared_ptr<StagedDiskPage>& stagedOut, uint64_t& observedEpochOut, uint64_t preResolvedFileGeneration = 0,
        std::shared_ptr<DiskFileHandle> const& preResolvedFileHandle = nullptr, ssize_t readBytes = 0) noexcept;

    //! Complete one piece of a read task, releasing its pin once all pieces finish.
    void endReadTaskPiece(DiskReadTaskPin& pin) noexcept;

    //! Record failure for an untracked zero-quota direct write (allocation-safe via emergency fail-closed fallback).
    //! When \p pinOut is non-null, pins an active failed-untracked-writer count until endUntrackedWriteFailure() runs
    //! once all pieces of the failing transfer have completed.
    void recordUntrackedWriteFailure(int fd, uint64_t fileGeneration, ssize_t pos, uint64_t submitOrder = 0,
        DiskUntrackedFailurePin* pinOut = nullptr, bool isRepeatPiece = false, ssize_t writeBytes = 0,
        std::shared_ptr<DiskFileHandle> const& preResolvedHandle = nullptr) noexcept;

    //! Release an untracked failure pin after all physical pieces of the failing transfer have completed and advance
    //! the slot's failure barrier past the completion of those pieces.
    void endUntrackedWriteFailure(int fd, uint64_t fileGeneration, ssize_t pos, DiskUntrackedFailurePin& pin) noexcept;

    //! Clear a prior failure on (\p fd, \p fileGeneration, \p pos) after an untracked write with strictly newer
    //! \p submitOrder that began every piece strictly after \p startOrder completes all pieces successfully with no
    //! failed untracked writer still active; if \p submitOrder is older than or equal to the recorded failure, advance
    //! the failure barrier past this stale completion.
    void clearUntrackedWriteFailure(int fd, uint64_t fileGeneration, ssize_t pos, uint64_t submitOrder,
        uint64_t startOrder, ssize_t writeBytes = 0,
        std::shared_ptr<DiskFileHandle> const& preResolvedHandle = nullptr) noexcept;

    //! Non-blocking failure check for an untracked (zero-quota) async read before calling diskReadAll().
    //! Fast-paths with lock-free atomic loads when no slot in the process is failed or emergency-failed.
    [[nodiscard]] bool checkUntrackedReadAllowed(int fd, ssize_t pos, uint64_t fileGeneration = 0,
        std::shared_ptr<DiskFileHandle> const& preResolvedHandle = nullptr) noexcept;

    //! Synchronous page read honoring staged copies, in-flight writes, and kFailed rejection.
    [[nodiscard]] bool readPageSync(int fd, ssize_t pos, void* dst, ssize_t numBytes,
        std::shared_ptr<DiskFileHandle> const& preResolvedHandle = nullptr, bool leaseHeld = false,
        uint64_t fileGeneration = 0) noexcept;

    //! Synchronous page write honoring slot versioning, draining older writers/readers, and failure tracking.
    //! Rejects (returns false without writing) when the file is retired or a matching tracked page is retiring/erased.
    //! A DiskFileHandle lease protects OS file-descriptor lifetime only; it does not provide per-offset mutual
    //! exclusion against untracked writes on a live descriptor.
    [[nodiscard]] bool writePageSync(std::shared_ptr<DiskPageSlotState> const& slot, int fd, uint64_t fileGeneration,
        ssize_t pos, void const* src, ssize_t numBytes, uint64_t submitOrder = 0,
        std::shared_ptr<DiskFileHandle> const& preResolvedHandle = nullptr, bool leaseHeld = false) noexcept;

    //! Wait (outside any pool lock / writer slot) until \p slot has no active readers or conflicting physical writers.
    void waitSlotWritable(std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq) noexcept;

    //! Wait (outside any pool lock) until (\p fd, \p pos) leaves kStaging / kDirectWriting / active physical write.
    void waitSlotReadable(int fd, ssize_t pos) noexcept;

    //! Whether the last write to (\p fd, \p pos) failed (reported once per failure for retained-copy validation;
    //! does not clear kFailed for normal restore reads).
    [[nodiscard]] bool consumeFailedWrite(int fd, ssize_t pos) noexcept;

    //! Drain active tracked readers/writers and drop all tracked pages with pos >= \p minPos for
    //! (\p fd, \p fileGeneration). On a live file, callers must stop submitting and synchronize any untracked writes
    //! targeting [minPos, ...) before discarding and reusing offsets (managed DiskSlotPool enforces this via
    //! KvCacheManager::lockExclusive() plus SlotAllocator ready-event synchronization).
    void discardPages(int fd, ssize_t minPos, uint64_t fileGeneration = 0) noexcept;

    //! Current monotonic page-state epoch for lost-wakeup-free blocking in DiskIoPoolCore.
    [[nodiscard]] uint64_t stateEpoch() const noexcept
    {
        return mStateEpoch.load(std::memory_order_acquire);
    }

    //! Number of pages currently held in write-behind staging.
    [[nodiscard]] size_t stagedPageCount() const noexcept;

    //! Snapshot of write-behind, buffer pool, quota, and failure statistics.
    [[nodiscard]] DiskWriteBehindStats stats(bool reset = false) noexcept;

    //! Read-only host-memory budget snapshot for production sizing.
    [[nodiscard]] DiskWriteBehindHostBudgetSnapshot hostBudgetSnapshot() const noexcept;
    [[nodiscard]] bool isUnrepairableEmergencySlot(
        int fd, uint64_t fileGen, ssize_t pos, DiskFileHandle const* handle = nullptr) const noexcept;

    //! Testing only: reset monotonic counters (allocations, reuses, peak physical, failure counters).
    void resetCountersForTesting() noexcept;

    //! Testing only: make the next \p count untracked write-failure recordings skip mPages slot allocation so the
    //! emergency OOM failure path (per-file slot bitmap / fallback table) is exercised deterministically.
    void injectFailureRecordAllocFailuresForTesting(uint64_t count) noexcept;

private:
    struct EmergencyFailedEntry
    {
        DiskPageKey key{};
        uint64_t failedSubmitOrder = 0;
        uint64_t failedOrder = 0;
        size_t activeFailedUntrackedWriters = 0;
        ssize_t failedExtentBytes = 0;
    };

    struct UnregisteredOverflowFile
    {
        int fd = -1;
        uint64_t fileGeneration = 0;
    };

    static constexpr size_t kEmergencyFailedCap = 64;

    void notifyStateChange() const noexcept;
    void notifyUrgentReader(int fd, ssize_t pos) const noexcept;
    void maybeGcSlotLocked(std::map<DiskPageKey, std::shared_ptr<DiskPageSlotState>>::iterator it) noexcept;
    void updateHasEmergencyFailureLocked() noexcept;
    [[nodiscard]] bool isEmergencyFailedLocked(
        DiskPageKey const& key, DiskFileHandle const* handle = nullptr) const noexcept;
    [[nodiscard]] bool hasActiveEmergencyWritersLocked(
        DiskPageKey const& key, DiskFileHandle const* handle = nullptr) const noexcept;
    [[nodiscard]] bool isUnrepairableEmergencySlotLocked(
        DiskPageKey const& key, DiskFileHandle const* handle = nullptr) const noexcept;
    [[nodiscard]] bool queryEmergencyPendingRecoveryLocked(DiskPageKey const& key, DiskFileHandle const* handle,
        uint64_t& failedSubmitOrderOut, ssize_t& failedExtentBytesOut) const noexcept;
    [[nodiscard]] bool isStagedPageReadableLocked(
        DiskPageSlotState const& slot, DiskFileHandle const* handle, ssize_t readBytes = 0) const noexcept;
    void recordEmergencyFailureLocked(DiskPageKey const& key, DiskFileHandle* handle, uint64_t submitOrder,
        uint64_t failOrder, ssize_t writeBytes, DiskUntrackedFailurePin* pinOut) noexcept;
    [[nodiscard]] bool tryClearEmergencyFailureKeyLocked(DiskPageKey const& key, DiskFileHandle* handle,
        uint64_t submitOrder, uint64_t startOrder, ssize_t writeBytes, bool isTrackedWrite) noexcept;
    void clearEmergencyFailuresForFileLocked(
        int fd, uint64_t fileGeneration, ssize_t minPos, DiskFileHandle* handle = nullptr) noexcept;
    void syncBufferCapacity(uint64_t configEpoch, size_t newCapacity, bool keepIdle) noexcept;

    // Leaf lock 1: process cap, logical reservations, instances, and fd registry.
    mutable std::mutex mQuotaMutex;
    size_t mCapacity = 0;
    std::atomic<size_t> mCapacityAtomic{0};
    size_t mProcessConfiguredCap = 0;
    bool mTestOverrideActive = false;
    uint64_t mConfigEpoch = 0;
    size_t mLogicalReservedTotal = 0;
    size_t mActivePositiveInstances = 0;
    uint64_t mNextInstanceId = 1;
    uint64_t mNextFileGeneration = 1;
    std::unordered_map<int, std::shared_ptr<DiskFileHandle>> mFdRegistry;

    struct DeferredBufferRelease;

    // Leaf lock 2: physical staging buffer accounting and free lists.
    mutable std::mutex mBufferMutex;
    std::condition_variable mBufferCv;
    uint64_t mBufferConfigEpoch = 0;
    size_t mBufferCapacity = 0;
    bool mKeepIdleBuffers = false;
    size_t mLiveAllocatedBytes = 0;
    size_t mAllocatingBytes = 0;
    size_t mFreeBytes = 0;
    size_t mReleasingBytes = 0;
    uint64_t mReleaseBeginEpoch = 0;
    size_t mPeakPhysicalBytes = 0;
    uint64_t mBufferAllocations = 0;
    uint64_t mBufferReuses = 0;
    std::map<size_t, std::vector<std::unique_ptr<std::byte[]>>> mFreeBuffers;

    [[nodiscard]] size_t physicalBytesLocked() const noexcept
    {
        return mLiveAllocatedBytes + mAllocatingBytes + mFreeBytes + mReleasingBytes;
    }

    // Leaf lock 3: per-slot page table and failure state.
    mutable std::mutex mPageMutex;
    std::condition_variable mPageCv;
    std::map<DiskPageKey, std::shared_ptr<DiskPageSlotState>> mPages;
    std::atomic<size_t> mTrackedPages{0};
    std::atomic<size_t> mStagedPages{0};
    std::atomic<size_t> mFailedPages{0};
    std::atomic<uint64_t> mStateEpoch{0};
    std::atomic<uint64_t> mOrderSeq{1};
    uint64_t mFlushPermanentFailures = 0;
    uint64_t mRejectedFailedReads = 0;
    std::array<EmergencyFailedEntry, kEmergencyFailedCap> mEmergencyFailed{};
    size_t mEmergencyFailedCount = 0;
    std::array<UnregisteredOverflowFile, kEmergencyFailedCap> mUnregisteredOverflowFiles{};
    size_t mUnregisteredOverflowCount = 0;
    bool mUnregisteredGlobalOverflow = false;
    size_t mActiveUnregisteredOverflowWriters = 0;
    size_t mManagedFileEmergencyCount = 0;
    std::atomic<bool> mHasEmergencyFailure{false};

    // Fallback leaf list ONLY for unregistered raw fds without a DiskFileHandle.
    DiskInFlightUntrackedList mUnregisteredInFlightWrites;

    // Callbacks (set at initialization or in tests).
    mutable std::mutex mHookMutex;
    StateChangeCallback mOnStateChanged;
    UrgentReaderCallback mOnUrgentReader;
    PhysicalWriteHook mPhysicalWriteHook;
    std::atomic<bool> mHasWriteHook{false};
    std::atomic<uint64_t> mInjectedFailureRecordAllocFailures{0};
    [[nodiscard]] bool consumeFailureRecordAllocFailureForTesting() noexcept;
};

struct DiskIoReadTask
{
    void* dst = nullptr;
    int fd = -1;
    ssize_t pos = 0;
    std::shared_ptr<DiskReadTaskPin> pin;
    uint64_t fileGeneration = 0;
    std::shared_ptr<DiskFileHandle> fileHandle;
};

struct DiskIoWriteTask
{
    int fd = -1;
    ssize_t pos = 0;
    void const* src = nullptr;
    uint64_t fileGeneration = 0;
    std::shared_ptr<DiskPageSlotState> slot;
    uint64_t writeSeq = 0;
    DiskUntrackedFailurePin failurePin{};
    bool untrackedFailurePinned = false;
    std::shared_ptr<DiskFileHandle> fileHandle;
};

//! Pure-CPU unit of async disk work executed by DiskIoPoolCore.
struct DiskIoTransfer
{
    enum class LaunchState : uint8_t
    {
        kPending = 0,
        kSubmitted = 1,
        kCancelled = 2,
    };

    using CompleteCallback = std::function<void(DiskIoTransfer&)>;
    using DestroyCallback = std::function<void(DiskIoTransfer&)>;

    DiskIoTransfer() = default;
    DiskIoTransfer(DiskIoTransfer const&) = delete;
    DiskIoTransfer& operator=(DiskIoTransfer const&) = delete;
    ~DiskIoTransfer();

    bool isRead = false;
    bool isBackground = false;
    bool promoted = false;
    //! Number of leading write tasks [0, stagedTaskCount) routed through write-behind staging;
    //! remaining write tasks [stagedTaskCount, writes.size()) execute as direct writes.
    size_t stagedTaskCount = 0;
    size_t backgroundBytes = 0;
    std::shared_ptr<DiskWriteBehindInstance> stagedInstance;
    std::atomic<size_t> unconsumedStagingBytes{0};
    DiskWriteBehindCore* writeBehind = nullptr;

    enum class FileOpsAcquireStatus : uint8_t
    {
        kOk = 0,
        kRetired = 1,
        kOutOfMemory = 2,
    };

    struct WriteTaskState
    {
        std::atomic<size_t> remainingPieces{0};
        std::atomic<bool> failedOrSkipped{false};
        std::atomic<bool> startedBeforeFailure{false};
        std::atomic<uint64_t> earliestStartOrder{0};

        void reset(size_t pieces) noexcept
        {
            remainingPieces.store(pieces, std::memory_order_relaxed);
            failedOrSkipped.store(false, std::memory_order_relaxed);
            startedBeforeFailure.store(false, std::memory_order_relaxed);
            earliestStartOrder.store(0, std::memory_order_relaxed);
        }

        void recordPhysicalStart(bool noLocalFailure, DiskWriteBehindCore& wb) noexcept
        {
            if (noLocalFailure)
            {
                startedBeforeFailure.store(true, std::memory_order_release);
                return;
            }
            uint64_t const startSeq = wb.nextOrderSeq();
            uint64_t cur = earliestStartOrder.load(std::memory_order_acquire);
            while (cur == 0 || startSeq < cur)
            {
                if (earliestStartOrder.compare_exchange_weak(
                        cur, startSeq, std::memory_order_acq_rel, std::memory_order_acquire))
                {
                    break;
                }
            }
        }
    };

    std::vector<DiskIoReadTask> reads;
    std::vector<DiskIoWriteTask> writes;
    WriteTaskState primaryWriteTaskState{};
    std::unique_ptr<WriteTaskState[]> extraWriteTaskStates;
    size_t extraWriteTaskCount = 0;
    ssize_t numBytes = 0;
    uint64_t ticket = 0;
    uint64_t submitOrder = 0;
    std::mutex untrackedFailMutex;
    std::atomic<LaunchState> launchState{LaunchState::kPending};
    std::atomic<size_t> remaining{0};
    std::atomic<bool> completed{false};
    std::atomic<bool> ok{true};
    CompleteCallback onComplete;
    DestroyCallback onDestroy;
    DiskInFlightUntrackedNodeSet inFlightUntrackedNodes;
    std::vector<DiskFileOpLease> fileOpLeases;
    bool fileOpsAcquired = false;

    [[nodiscard]] size_t numTasks() const noexcept;

    [[nodiscard]] bool hasStagedTasks() const noexcept
    {
        return stagedTaskCount > 0;
    }

    [[nodiscard]] bool ensureWriteTaskStates(size_t numWriteTasks) noexcept;

    [[nodiscard]] WriteTaskState* tryWriteTaskState(size_t task) noexcept
    {
        if (task == 0)
        {
            return &primaryWriteTaskState;
        }
        return (task - 1 < extraWriteTaskCount) ? &extraWriteTaskStates[task - 1] : nullptr;
    }

    void unlinkInFlightUntracked(bool notifyWaiters = true) noexcept;
    [[nodiscard]] FileOpsAcquireStatus acquireFileOpsFromHandles(
        std::vector<std::pair<int, std::shared_ptr<DiskFileHandle>>> const& distinctHandles) noexcept;
    [[nodiscard]] FileOpsAcquireStatus acquireFileOpsDetailed() noexcept;
    [[nodiscard]] bool acquireFileOps() noexcept;
    void releaseFileOps() noexcept;
    void finish() noexcept;
    void wait() const noexcept;
};

//! Pure-CPU async disk I/O worker pool with priority queues, staging/flush pipeline, aging,
//! writer concurrency cap, non-blocking same-slot deferral, and bounded inline fallback.
class DiskIoPoolCore
{
public:
    static constexpr size_t kUnlimitedWriters = std::numeric_limits<size_t>::max();

    explicit DiskIoPoolCore(
        ssize_t chunkBytes = kDefaultDiskIoChunkBytes, DiskWriteBehindCore* writeBehind = nullptr) noexcept;
    ~DiskIoPoolCore();

    DiskIoPoolCore(DiskIoPoolCore const&) = delete;
    DiskIoPoolCore& operator=(DiskIoPoolCore const&) = delete;

    //! Attach a write-behind core before starting workers (optional; creates none if null).
    void setWriteBehind(DiskWriteBehindCore* writeBehind) noexcept;

    //! Start up to \p numThreads worker threads with writer limit \p maxWriters (0: unlimited).
    //! If \p detach is true, worker threads are detached (process-wide singleton mode).
    size_t start(size_t numThreads, size_t maxWriters = 0, bool detach = false) noexcept;

    //! Stop and join all non-detached workers after draining in-flight work.
    void stop() noexcept;

    void delayBackground(std::chrono::steady_clock::duration delay) noexcept;
    void delayFlushes(std::chrono::steady_clock::duration delay) noexcept;
    void holdWrites(std::chrono::steady_clock::duration duration) noexcept;
    bool waitForWriteHoldWaitersForTesting(size_t count, std::chrono::steady_clock::duration timeout) noexcept;
    void setWriteHoldDeadlineForTesting(std::chrono::steady_clock::duration duration) noexcept;
    size_t setMaxWriters(size_t maxWriters) noexcept;
    [[nodiscard]] DiskIoWriteCapStats writeCapStats(bool reset) noexcept;
    void waitIdle() noexcept;
    void waitFileIdle(std::shared_ptr<DiskFileHandle> const& handle) noexcept;

    //! Testing only: after skipping \p skip pushes, make the next \p count queue push operations throw std::bad_alloc
    //! to exercise inline fallback.
    void injectQueuePushFailuresForTesting(uint64_t count, uint64_t skip = 0) noexcept;

    //! Testing only: override flush retry count and retry delay.
    void setFlushRetryPolicyForTesting(uint32_t maxAttempts, std::chrono::steady_clock::duration retryDelay) noexcept;

    void submit(std::shared_ptr<DiskIoTransfer> const& transfer) noexcept;
    void promote(std::shared_ptr<DiskIoTransfer> const& transfer) noexcept;

    //! Promote any delayed background writes targeting (\p fd, \p pos) to required write priority.
    void promoteSlot(int fd, ssize_t pos) noexcept;

    //! Drop queued/blocked flush pieces whose slots are retiring so buffers and logical quota are released immediately.
    void purgeRetiredFlushes() noexcept;

    //! Wake any pieces parked on page-slot contention (leaf lock, never nested with DiskWriteBehindCore locks).
    void onPageStateChanged() noexcept;

private:
    friend struct DiskIoPoolCoreTestPeer;

    enum class QueueKind : uint8_t
    {
        kStage = 0,
        kRead = 1,
        kWrite = 2,
        kFlush = 3,
        kBackground = 4,
    };

    struct Piece
    {
        QueueKind kind = QueueKind::kRead;
        std::shared_ptr<DiskIoTransfer> transfer;
        size_t task = 0;
        ssize_t offset = 0;
        ssize_t length = 0;
        std::chrono::steady_clock::time_point queued{};
        std::chrono::steady_clock::duration minDelay{0};

        // Flush-piece payload (only populated when kind == QueueKind::kFlush).
        // Declare flushOpLease before flushSlot/flushPage so destruction releases StagedDiskPage
        // before decrementing DiskFileHandle::activeOps.
        DiskFileOpLease flushOpLease;
        std::shared_ptr<DiskPageSlotState> flushSlot;
        std::shared_ptr<StagedDiskPage> flushPage;
        uint64_t flushSeq = 0;
        uint32_t flushAttempt = 0;
        bool isChunkedDirectFallback = false;
    };

    [[nodiscard]] static size_t normalizeMaxWriters(size_t maxWriters) noexcept;
    [[nodiscard]] static size_t reportMaxWriters(size_t maxWriters) noexcept;

    [[nodiscard]] bool canStartWriteLocked() const noexcept;
    [[nodiscard]] bool backgroundReadyLocked(std::chrono::steady_clock::time_point now) const noexcept;
    [[nodiscard]] std::list<Piece>::const_iterator firstReadyFlushLocked(
        std::chrono::steady_clock::time_point now) const noexcept;
    [[nodiscard]] std::chrono::steady_clock::time_point earliestFlushReadyAtLocked() const noexcept;
    [[nodiscard]] bool flushReadyLocked(std::chrono::steady_clock::time_point now) const noexcept;
    [[nodiscard]] bool hasWriteReadyLocked(std::chrono::steady_clock::time_point now) const noexcept;
    [[nodiscard]] bool hasWorkLocked(std::chrono::steady_clock::time_point now) const noexcept;
    void popNextPieceLocked(std::chrono::steady_clock::time_point now, std::list<Piece>& dst, bool& isWrite) noexcept;
    std::list<Piece>& queueForKindLocked(QueueKind kind) noexcept;
    std::list<Piece>& blockedQueueForKindLocked(QueueKind kind) noexcept;

    void maybeInjectQueueFailure();
    void waitWriteHold() noexcept;
    void acquireInlineWriter() noexcept;
    void releaseInlineWriter() noexcept;
    void parkBlockedPiece(std::list<Piece>& node, bool isWrite, uint64_t observedEpoch) noexcept;
    void requeueFlushPiece(std::list<Piece>& node, std::chrono::steady_clock::duration delay) noexcept;

    void requeueFlushRetry(std::list<Piece>& node) noexcept
    {
        requeueFlushPiece(node, mFlushRetryDelay);
    }

    void requeueDirectFallbackPiece(std::list<Piece>& node) noexcept;
    void finishPiece(
        std::shared_ptr<DiskIoTransfer>& transfer, size_t task, bool isWrite, bool releaseTransfer) noexcept;
    void finishFlushPiece(bool isWrite) noexcept;

    void runStageTaskWorker(std::list<Piece>& node) noexcept;
    void runStageTaskInline(std::shared_ptr<DiskIoTransfer> const& transfer, size_t task) noexcept;
    void runDirectWriteInline(std::shared_ptr<DiskIoTransfer> const& transfer, size_t task, ssize_t offset,
        ssize_t length, bool isStagedFallback = false) noexcept;
    void runReadInline(
        std::shared_ptr<DiskIoTransfer> const& transfer, size_t task, ssize_t offset, ssize_t length) noexcept;
    void runFlushInline(std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq,
        std::shared_ptr<StagedDiskPage> const& page) noexcept;

    bool executeReadPieceWorker(std::list<Piece>& node) noexcept;
    bool executeDirectWritePieceWorker(std::list<Piece>& node) noexcept;
    bool executeFlushPieceWorker(std::list<Piece>& node) noexcept;

    void runWorker() noexcept;

    ssize_t mChunkBytes;
    DiskWriteBehindCore* mWriteBehind = nullptr;

    std::mutex mMutex;
    std::condition_variable mCv;
    std::condition_variable mIdleCv;
    std::condition_variable mInlineWriterCv;
    std::condition_variable mWriteHoldCv;

    bool mStopping = false;
    bool mDetached = false;
    size_t mThreads = 0;
    size_t mMaxWriters = kUnlimitedWriters;
    size_t mWritersRunning = 0;
    size_t mPeakWriters = 0;
    size_t mInlineWriterWaiters = 0;
    size_t mInFlight = 0;
    uint64_t mReadsPastCappedWrites = 0;
    uint64_t mExpiredWriteHolds = 0;
    uint64_t mWriteHoldGeneration = 0;
    size_t mWriteHoldWaiters = 0;
    std::chrono::steady_clock::time_point mWriteHoldDeadline{};
    std::atomic<bool> mWriteHoldActive{false};
    bool mServedAgedPiece = false;
    std::chrono::steady_clock::duration mBackgroundDelay{0};
    std::chrono::steady_clock::duration mFlushDelay{0};
    uint32_t mMaxFlushAttempts = kDefaultMaxFlushAttempts;
    std::chrono::steady_clock::duration mFlushRetryDelay{std::chrono::milliseconds(5)};

    std::list<Piece> mStage;
    std::list<Piece> mReads;
    std::list<Piece> mWrites;
    std::list<Piece> mFlush;
    std::list<Piece> mBackground;

    std::list<Piece> mBlockedReads;
    std::list<Piece> mBlockedWrites;
    std::list<Piece> mBlockedFlushes;
    std::list<Piece> mBlockedBackground;

    std::vector<std::thread> mWorkers;
    std::atomic<uint64_t> mInjectedQueuePushFailures{0};
    std::atomic<uint64_t> mInjectedQueuePushSkips{0};
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
