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
#include "kv_cache_manager_v2/utils/diskIoCore.h"

#include <cuda.h>
#include <functional>
#include <memory>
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

//! Process-wide: run host <-> disk copies on a pool of \p numThreads threads. The first nonzero call sizes it.
//! Returns true if async disk I/O is active (already running or started >= 1 thread); false otherwise.
bool configureAsyncDiskIo(size_t numThreads) noexcept;

//! Register a disk cache level instance with requested write-behind quota \p requestedBytes (0: strictly bypasses
//! staging even if another instance enabled write-behind). Returns an RAII handle to pass to unregister/registerFile.
[[nodiscard]] std::shared_ptr<DiskWriteBehindInstance> registerDiskWriteBehindInstance(size_t requestedBytes);

//! Unregister a disk cache level instance; trims idle staging buffers once the last positive instance exits.
void unregisterDiskWriteBehindInstance(std::shared_ptr<DiskWriteBehindInstance> instance) noexcept;

//! Register a disk pool file descriptor and return its unique monotonic file generation (non-owning).
[[nodiscard]] uint64_t registerDiskWriteBehindFile(int fd, std::shared_ptr<DiskWriteBehindInstance> const& instance);

//! Register a disk pool file descriptor and transfer ::close(fd) ownership to the returned handle so
//! closing the descriptor is automatically deferred past any pending callback or in-flight I/O piece.
[[nodiscard]] std::shared_ptr<DiskFileHandle> registerDiskWriteBehindOwnedFile(
    int fd, std::shared_ptr<DiskWriteBehindInstance> const& instance);

//! Allocate an off-handle emergency bitmap reservation for \p slotCount slots before growing a managed disk file.
[[nodiscard]] DiskEmergencyBitmapReservation prepareDiskWriteBehindFileSlots(
    std::shared_ptr<DiskFileHandle> const& handle, size_t slotSize, size_t slotCount);

//! Commit a prepared emergency bitmap reservation (or shrink to \p reservation.slotCount) without allocating.
void commitDiskWriteBehindFileSlots(
    std::shared_ptr<DiskFileHandle> const& handle, DiskEmergencyBitmapReservation& reservation) noexcept;

//! Pre-provision (or shrink) the allocation-free per-slot emergency failure bitmap for managed \p handle.
void reserveDiskWriteBehindFileSlots(std::shared_ptr<DiskFileHandle> const& handle, size_t slotSize, size_t slotCount);

//! Atomically retire \p handle under mPageMutex before draining I/O and discarding pages.
void retireDiskWriteBehindFile(std::shared_ptr<DiskFileHandle> const& handle) noexcept;

//! Unregister a disk pool file descriptor before releasing its DiskFileHandle.
void unregisterDiskWriteBehindFile(int fd, uint64_t fileGeneration) noexcept;

//! Drain active readers/writers and drop staged/failed write-behind state for (\p fd, \p fileGeneration) at
//! pos >= \p minPos, and purge any queued flushes referencing retiring slots.
void discardDiskWriteBehindPages(int fd, ssize_t minPos, uint64_t fileGeneration = 0) noexcept;

//! Active process-wide write-behind staging cap in bytes (0 if unconfigured / disabled).
[[nodiscard]] size_t diskWriteBehindProcessCapacityBytes() noexcept;

//! Read-only host-memory budget snapshot for disk write-behind staging (production-safe).
[[nodiscard]] DiskWriteBehindHostBudgetSnapshot diskWriteBehindHostBudgetSnapshot() noexcept;

//! Whether (\p fd, \p pos) is currently known failed with no unsettled write targeting the same slot.
[[nodiscard]] bool isDiskPageKnownFailed(int fd, ssize_t pos) noexcept;

//! Consume the thread-local flag indicating that the immediately preceding copyDiskToHost / copyDiskToDisk
//! call failed at synchronous preflight rejection (independent of the global poison latch).
[[nodiscard]] bool consumeLastDiskPreflightRejected() noexcept;

//! Whether the last write to the disk page at (\p fd, \p pos) failed; reports each failure once for retained-copy
//! validation without clearing normal restore-read rejection.
[[nodiscard]] bool consumeFailedDiskWrite(int fd, ssize_t pos) noexcept;

//! Testing only: make the next \p count disk write pieces fail without writing.
void injectDiskWriteFailuresForTesting(uint64_t count) noexcept;

//! Testing only: the async I/O pool starts a background write piece only once it has been queued for \p seconds (0:
//! no delay). Promoted pieces are required writes and are not delayed.
void delayBackgroundDiskWritesForTesting(double seconds) noexcept;

//! Testing only: return async disk I/O writer concurrency cap statistics; optionally reset event counters.
[[nodiscard]] DiskIoWriteCapStats diskIoWriteCapStatsForTesting(bool reset = false) noexcept;

//! Testing only: set maximum concurrent async disk write workers (0: unlimited). Returns previous cap (0: unlimited).
size_t setDiskIoMaxWriteThreadsForTesting(size_t maxWriters) noexcept;

//! Testing only: hold async disk write pieces before writing for up to \p seconds (0: release immediately).
void holdDiskWritePiecesForTesting(double seconds) noexcept;

//! Testing only: number of pages currently held in disk write-behind staging.
[[nodiscard]] size_t diskWriteBehindPagesForTesting() noexcept;

//! Testing only: return write-behind staging, physical/logical buffer, quota, and failure counters.
[[nodiscard]] DiskWriteBehindStats diskWriteBehindStatsForTesting(bool reset = false) noexcept;

//! Testing only: override process-wide write-behind staging capacity in bytes (0: off, resets process cap).
void setDiskWriteBehindForTesting(size_t bytes) noexcept;

//! Testing only: delay write-behind flushes by \p seconds (0: no delay).
void delayDiskWriteBehindFlushesForTesting(double seconds) noexcept;

//! Whether host <-> disk copies run on the async I/O pool (configureAsyncDiskIo started it).
[[nodiscard]] bool asyncDiskIoEnabled() noexcept;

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

//! Call before closing a disk pool file: waits until the async I/O pool has no queued or running pieces, since a
//! piece for the file may still use its descriptor (and a closed descriptor number can be reused for another file).
//! The pool is process-wide, so this also waits for other managers' pieces.
void waitForDiskIo() noexcept;

//! Drain only the retired file \p handle: purges queued retired flushes and waits until all callbacks, worker pieces,
//! and synchronous operations referencing \p handle have finished, without blocking on unrelated files' I/O.
//! Falls back to waitForDiskIo() when \p handle is null.
void waitForDiskFileIo(std::shared_ptr<DiskFileHandle> const& handle) noexcept;

//! Managed DiskSlotPool callers serialize pool shrink and unused-staging cleanup under KvCacheManager::lockExclusive()
//! after synchronizing every overflow/recycled slot's CUDA ready-event (SlotAllocator::prepareFinishShrink() /
//! SlotAllocator::synchronize()), and retire/drain files through DiskSlotPool::destroy() (retireDiskWriteBehindFile() +
//! waitForDiskFileIo() + discardDiskWriteBehindPages()). Callers passing raw unregistered file descriptors directly to
//! copyDiskToDisk(), copyDiskToHost(), or copyHostToDisk() must order conflicting reads/writes to the same (fd, pos)
//! across CUDA streams themselves, and must stop submitting and drain all untracked writes targeting [minPos, ...)
//! before calling discardDiskWriteBehindPages() and reusing offsets on a live file (a DiskFileHandle lease protects
//! OS descriptor lifetime, not per-offset mutual exclusion). Before closing or reusing a raw descriptor, the
//! caller must: (1) stop submitting new disk copies targeting that descriptor, (2) synchronize or drain every CUDA
//! stream that may still have queued host callbacks for it (including safe draining after CUDA stream errors), (3) call
//! waitForDiskIo() to finish all pieces already queued in the worker pool, and only then (4) close or reuse the
//! descriptor.
CUresult copyDiskToDisk(std::vector<Task<DiskAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept;
CUresult copyDiskToHost(std::vector<Task<MemAddress, DiskAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept;
CUresult copyHostToDisk(std::vector<Task<DiskAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept;
CUresult copyHostToHost(std::vector<Task<MemAddress, MemAddress>> tasks, ssize_t numBytes, CUstream stream) noexcept;
CUresult copyHostToDevice(std::vector<Task<MemAddress, MemAddress>> const& tasks, ssize_t numBytes, CUstream stream);
CUresult copyDeviceToHost(std::vector<Task<MemAddress, MemAddress>> const& tasks, ssize_t numBytes, CUstream stream);
CUresult copyDeviceToDevice(std::vector<Task<MemAddress, MemAddress>> const& tasks, ssize_t numBytes, CUstream stream);

namespace detail
{

CUresult copyHostToDiskWithWaitFallbackFailureForTesting(std::vector<Task<DiskAddress, MemAddress>> tasks,
    ssize_t numBytes, CUstream stream, bool runSubmitImmediately,
    std::function<void()>* deferredSubmitOut = nullptr) noexcept;

} // namespace detail

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
