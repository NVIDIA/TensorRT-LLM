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

#include "kv_cache_manager_v2/coldPageCodec.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/config.h"
#include "kv_cache_manager_v2/eventSink.h"
#include "kv_cache_manager_v2/evictionController.h"
#include "kv_cache_manager_v2/lifeCycleRegistry.h"
#include "kv_cache_manager_v2/page.h"
#include "kv_cache_manager_v2/stagingBuffer.h"
#include "kv_cache_manager_v2/stats.h"
#include "kv_cache_manager_v2/storage/config.h"
#include "kv_cache_manager_v2/storage/core.h"
#include "kv_cache_manager_v2/storage/remoteIoPool.h"
#include "kv_cache_manager_v2/utils/copyUtils.h"
#include "tensorrt_llm/common/assert.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// Forward declarations.
class Page;
class StaticHostMem;
class BatchedPageCopier;
class KvCache;
class CopyEngine;
class StagingBuffer;
class StagingBufferManager;
struct BackgroundDiskWrites; // utils/copyUtils.h

using MigrationRecorder
    = std::function<void(std::vector<SharedPtr<Page>> const&, std::vector<Slot> const&, CacheLevel, CacheLevel)>;
using DropRecorder = std::function<void(std::vector<SharedPtr<Page>> const&, CacheLevel)>;

//! A dropped host page copied into slot `slot` of the host-drop ring (see StorageManager::setUpHostDropRing).
struct HostDropRingRecord
{
    std::string key;   //!< Radix block key.
    int32_t lifeCycle; //!< Life cycle of the page.
    int32_t numTokens; //!< Tokens the page holds.
    int32_t slot;      //!< Ring slot holding the copy; release it once with StorageManager::releaseHostDropSlots().
    uint64_t bytes;    //!< Bytes of the slot the copy fills.
};

struct HostDropRingInfo
{
    uint64_t address;   //!< Base address of the pinned ring.
    uint64_t slotBytes; //!< Stride between slots.
    int64_t numSlots;   //!< Number of slots.
    bool kernelCopy;    //!< True: the batched page-copy kernel; false: a host-callback memcpy on the ring's stream.
};

//! Longest teardown wait, in seconds, for ring slots a consumer still holds.
inline constexpr double kHostDropTeardownMaxWaitS = 5.0;

//! Cumulative host-drop hand-off counters, in pages.
struct HostDropStats
{
    std::atomic<int64_t> handed{0};   //!< Pages staged in the ring.
    std::atomic<int64_t> ringFull{0}; //!< Pages dropped without a hand-off: no ring slot was free, or the ring
                                      //!< closed before the consumer drained them.
    std::atomic<int64_t> errors{0};   //!< Failed hand-off calls.
};

// Immutable bidirectional mapping between lifecycles and pool groups.
class LifeCyclePoolGroupMapping
{
public:
    LifeCyclePoolGroupMapping() = default;
    explicit LifeCyclePoolGroupMapping(TypedVec<LifeCycleId, PoolGroupIndex> forward);

    [[nodiscard]] PoolGroupIndex poolGroup(LifeCycleId lifeCycle) const;
    [[nodiscard]] Span<LifeCycleId const> lifeCycles(PoolGroupIndex poolGroup) const;
    [[nodiscard]] PoolGroupIndex numPoolGroups() const noexcept;

    [[nodiscard]] TypedVec<LifeCycleId, PoolGroupIndex> const& forward() const noexcept
    {
        return mForward;
    }

private:
    TypedVec<LifeCycleId, PoolGroupIndex> mForward;
    std::vector<LifeCycleId> mInverse;
    std::vector<size_t> mPoolGroupOffsets;
};

// ---------------------------------------------------------------------------
// StorageStatistics — per-pool-group slot counts.
// ---------------------------------------------------------------------------
struct StorageMovementStatistics
{
    int64_t restoredBlocks = 0;
    int64_t evictedBlocks = 0;
    int64_t capacityDroppedBlocks = 0;
    int64_t priorityDroppedBlocks = 0;
};

struct StorageStatistics
{
    TypedVec<PoolIndex, size_t> slotSizes;
    SlotCount total;     // total slots
    SlotCount free;      // free (unallocated) slots
    SlotCount evictable; // scheduled for eviction
    // Retained disk copies: duplicates of pages that live in a hotter level, released when the level needs the room.
    SlotCount retainedCopies{0};
    StorageMovementStatistics movement{}; // cumulative storage-slot movement, never reset

    SlotCount available() const noexcept
    {
        return free + evictable + retainedCopies;
    }

    SlotCount unavailable() const noexcept
    {
        return total - available();
    }
};

// ---------------------------------------------------------------------------
// CacheLevelManager — one storage level (GPU/Host/Disk) + its eviction controller.
// ---------------------------------------------------------------------------
class CacheLevelManager
{
public:
    CacheLevelManager(TypedVec<LifeCycleId, PoolGroupIndex> const& lifeCycleGrouping, CacheLevel cacheLevel,
        CacheTierConfig const& tierConfig, TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
        TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, PooledPhysMemAllocator* gpuPhysMemAllocator = nullptr,
        HostMemBackingOptions const& options = {}, std::optional<size_t> sparseReservation = std::nullopt,
        SharedPtr<RemoteMemClient> remoteClient = nullptr);

    CacheLevel cacheLevel;
    CacheTier cacheTier;
    std::unique_ptr<CacheLevelStorage> storage;
    PerLevelEvictionController controller;

    [[nodiscard]] PoolGroupIndex numPoolGroups() const noexcept
    {
        TLLM_CHECK_DEBUG_WITH_INFO(
            storage->numPoolGroups() == controller.numPoolGroups(), "Storage and controller disagree on numPoolGroups");
        return controller.numPoolGroups();
    }
};

// ---------------------------------------------------------------------------
// StorageManager — manages all cache levels and the eviction pipeline.
// Mirrors Python's StorageManager.
// ---------------------------------------------------------------------------
class StorageManager : public std::enable_shared_from_this<StorageManager>
{
public:
    // Takes ownership of coldPageCodec immediately; nullptr selects the default lossless codec.
    StorageManager(LifeCycleRegistry const& lifeCycles, StorageConfig const& config, int tokensPerBlock,
        std::unique_ptr<IKvCacheColdPageCodec> coldPageCodec = nullptr,
        std::optional<SwaScratchReuseConfig> swaScratchReuse = std::nullopt,
        std::optional<BatchDesc> const& typicalBatch = std::nullopt, std::vector<BatchDesc> const& constraints = {},
        std::optional<std::vector<float>> const& initialPoolRatio = std::nullopt,
        std::shared_ptr<EventSink> eventSink = nullptr, float maxUtilForResume = 1.0f,
        Priority coldTierOffloadMinPriority = kDefaultColdTierOffloadMinPriority,
        std::optional<BatchDesc> const& coldTypicalBatch = std::nullopt, bool enableStats = false);
    ~StorageManager();

    StorageManager(StorageManager const&) = delete;
    StorageManager& operator=(StorageManager const&) = delete;

    void destroy();

    //! A fresh Page::visitStamp value; callers hold the manager's exclusive API lock.
    uint64_t nextVisitStamp() noexcept
    {
        return ++mVisitStamp;
    }

    // ---- Allocation -------------------------------------------------------

    // Allocate slots for all life cycles at the given cache level.
    // numSlotsPerLc[lcId] = how many slots to allocate for that life cycle.
    // Returns a vector indexed by lcId.
    // localityDomainId selects the GPU domain the slots come from; it is required when the GPU
    // tier is localized and ignored for the other tiers.
    TypedVec<LifeCycleId, std::vector<Slot>> newSlots(CacheLevel level,
        TypedVec<LifeCycleId, SlotCount> const& numSlotsPerLc, MigrationRecorder const& migrationRecorder = {},
        DropRecorder const& dropRecorder = {}, std::optional<LocalityDomainId> localityDomainId = std::nullopt);

    // A sparse life cycle allocates here too: its pages are host memory mapped into a
    // hot-level pool, not a separate level.
    TypedVec<LifeCycleId, std::vector<Slot>> newGpuSlots(TypedVec<LifeCycleId, SlotCount> const& numSlotsPerLc,
        MigrationRecorder const& migrationRecorder = {}, DropRecorder const& dropRecorder = {},
        std::optional<LocalityDomainId> localityDomainId = std::nullopt);

    // Allocate slots for a single pool group at the given cache level.
    // Returns numSlots Slot objects. Throws OutOfPagesError if allocation fails.
    std::vector<Slot> newSlotsForPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount numSlots,
        MigrationRecorder const& migrationRecorder = {}, DropRecorder const& dropRecorder = {},
        std::optional<LocalityDomainId> localityDomainId = std::nullopt);

    // Release a slot back to its pool.
    void releaseSlot(LifeCycleId lc, CacheLevel level, Slot slot);
    // Release a slot once `ticket`, the unfenced disk transfer still using it, completes.
    void releaseSlot(LifeCycleId lc, CacheLevel level, Slot slot, std::shared_ptr<DiskIoTicket> ticket,
        std::shared_ptr<BackgroundDiskWrites const> backgroundWrite = nullptr);
    // Locality domain whose memory backs a slot of this life cycle at this level; nullopt when not localized.
    [[nodiscard]] std::optional<LocalityDomainId> localityDomainOf(CacheLevel level, LifeCycleId lc, SlotId slot) const;

    //! Initialize a discarded cold slot with the codec's representation of a zero hot page.
    void initializeColdSlot(LifeCycleId lc, CacheLevel level, Slot& destination);

    // ---- Eviction ----------------------------------------------------------

    // Schedule a page for eviction (if evictable).
    void scheduleForEviction(Page& page);

    // Remove a page from the eviction queue.
    void excludeFromEviction(Page& page);

    //! Change priority only while detached from its current priority queue.
    void updatePriority(Page& page, Priority priority);
    void cancelRetentionExpiry(Page& page);
    void scheduleRetentionExpiry(Page& page);
    void refreshRetention();

    // Check if a page is evictable (optionally at a target level).
    bool isEvictable(Page const& page, std::optional<CacheLevel> level = std::nullopt) const noexcept;

    // Ensure the requested free slots exist at this level (evicting pages as needed). A remote level that fails an
    // eviction WRITE is retired and the eviction retried past it. On a localized GPU tier the pages of
    // localityDomainId are evicted first; other domains cover the rest.
    void prepareFreeSlots(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& requirements,
        MigrationRecorder const& migrationRecorder = {}, DropRecorder const& dropRecorder = {},
        std::optional<LocalityDomainId> localityDomainId = std::nullopt);

    //! Remote levels that failed since the last call, each returned once, after their evictable pages are dropped.
    //! The caller unlinks the pages still held there from the radix tree, so that reuse no longer finds them.
    [[nodiscard]] std::vector<CacheLevel> takeNewlyFailedRemoteLevels();
    //! Whether any remote level failed (a transfer, or a claim from a donor that went away). Cheap: one atomic flag
    //! per client, read without the manager lock.
    [[nodiscard]] bool anyRemoteLevelFailed() const noexcept;
    //! How many remote clients have failed; only grows. Lock-free, like anyRemoteLevelFailed().
    [[nodiscard]] size_t numFailedRemoteClients() const noexcept;

    // Force-evict pages from a level to free space.
    void forceEvict(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& minNumPages,
        DropRecorder const& dropRecorder = {}, std::optional<LocalityDomainId> localityDomainId = std::nullopt);

    // Dynamic cache level resizing. A localized GPU level is resized one domain at a time.
    void adjustCacheLevel(CacheLevel level, std::optional<size_t> newQuota,
        TypedVec<PoolGroupIndex, float> const& ratioList,
        TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> const* persistentPages);
    //! Best-effort non-relocating resize of \p level toward \p targetQuota (rounded down to the
    //! allocation granularity). Safe while ACTIVE KvCaches exist: shrinking only drops tail
    //! DROPPABLE pages (regardless of retention priority and without offloading them to colder
    //! tiers) and free slots above the highest non-droppable local slot index (respecting each pool
    //! group's minimum slot floor and optional \p extraMinSlots floor), and expanding grows tail
    //! backing without relocating pages, stepping down on allocation failure and zeroing newly
    //! exposed GPU slots before publishing them. Returns true if the level quota reached
    //! \p targetQuota or moved toward it.
    bool adjustCacheLevelBestEfforts(CacheLevel level, size_t targetQuota,
        TypedVec<PoolGroupIndex, float> const& ratioList,
        TypedVec<PoolGroupIndex, SlotCount> const& extraMinSlots = {});
    void shrinkPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount newNumSlots,
        std::vector<SharedPtr<Page>> const& persistentPages, LocalityDomainId localityDomainId = LocalityDomainId{0});
    //! Non-relocating tail shrink of one (poolGroup, localityDomain) toward \p minTargetSlots. Drops only tail
    //! DROPPABLE pages above the highest non-droppable local slot index and returns the resulting slot count.
    SlotCount shrinkPoolGroupTailNoRelocate(CacheLevel level, PoolGroupIndex pgIdx, SlotCount minTargetSlots,
        LocalityDomainId localityDomainId = LocalityDomainId{0});
    void expandPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount newNumSlots,
        LocalityDomainId localityDomainId = LocalityDomainId{0});
    //! Best-effort expand of one (poolGroup, localityDomain) toward \p targetNumSlots, stepping down on OOM.
    //! Returns the resulting slot count.
    SlotCount expandPoolGroupBestEfforts(CacheLevel level, PoolGroupIndex pgIdx, SlotCount targetNumSlots,
        LocalityDomainId localityDomainId = LocalityDomainId{0});

    // ---- Migration ---------------------------------------------------------

    // Migrate pages excluded from eviction to one destination level. Locked pages cannot move.
    // dstLocalityDomainId is required when the destination is a localized GPU tier.
    void batchedMigrate(CacheLevel dstLevel, std::vector<SharedPtr<Page>> const& pages,
        MigrationRecorder const& migrationRecorder, std::optional<LocalityDomainId> dstLocalityDomainId = std::nullopt);

    // Best-effort migration of grouped pages to a destination cache level. Returns how many pages
    // it moved off the disk tier, counted per migrated batch rather than per page. A throw reports
    // nothing, which in practice means slot preparation failed before anything moved. Pages moved
    // off a remote level are not counted: the disk prefetch statistic stays disk-only.
    // dstLocalityDomainId is required when the destination is a localized GPU tier.
    int64_t prefetch(CacheLevel dstLevel,
        TypedVec<LifeCycleId, TypedVec<CacheLevel, std::vector<SharedPtr<Page>>>> const& pages,
        std::optional<LocalityDomainId> dstLocalityDomainId = std::nullopt);

    // ---- Query helpers -----------------------------------------------------

    LifeCycleRegistry const& lifeCycles() const noexcept
    {
        return mLifeCycles;
    }

    LifeCycle const& getLifeCycle(LifeCycleId lc) const;

    LifeCycleId numLifeCycles() const noexcept
    {
        return mHotPoolGroupMapping.forward().size();
    }

    PoolGroupIndex numPoolGroups(CacheLevel level) const
    {
        return mSlotDescLists.at(level).size();
    }

    // 1 unless the GPU tier is localized.
    int numLocalityDomains() const noexcept
    {
        return mNumLocalityDomains;
    }

    PoolGroupIndex numPoolGroups() const
    {
        return numPoolGroups(kHotLevel);
    }

    TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList(CacheLevel level) const
    {
        return mSlotDescLists.at(level);
    }

    TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList() const
    {
        return slotDescList(kHotLevel);
    }

    TypedVec<LifeCycleId, PoolGroupIndex> const& lifeCycleGrouping(CacheLevel level) const
    {
        return poolGroupMapping(level).forward();
    }

    CacheLevel numCacheLevels() const noexcept
    {
        return mLevels.size();
    }

    bool isLastLevel(CacheLevel lvl) const noexcept
    {
        return lvl == numCacheLevels() - 1;
    }

    //! Whether evicted pages stop at `lvl`: the last level, or the last one above trailing failed remote levels.
    bool isLastLiveLevel(CacheLevel lvl) const noexcept
    {
        return lvl >= mLastLiveLevel;
    }

    //! Whether a cold level keeps its slots in remote memory (RemoteCacheTierConfig).
    [[nodiscard]] bool hasRemoteLevel() const noexcept
    {
        return mHasRemoteLevel;
    }

    //! Whether any configured cache tier is file-backed disk (DiskCacheTierConfig).
    [[nodiscard]] bool hasDiskLevel() const noexcept
    {
        return mHasDiskLevel;
    }

    //! Whether disk transfers stay fenced and slots return immediately (lock-step TP/PP/CP ranks).
    [[nodiscard]] bool lockStepDiskIo() const noexcept
    {
        return mLockStepDiskIo;
    }

    //! Monotonic count of disk I/O failures observed by this manager (not reset by getAndResetDiskIoStats).
    [[nodiscard]] uint64_t diskFailureCount() const noexcept
    {
        return mDiskFailureCount.load(std::memory_order_acquire);
    }

    //! Record a failed disk transfer observed outside reapDiskIo/waitForPageIo (e.g., disk snapshot copy).
    void recordDiskFailure() noexcept
    {
        mDiskFailureCount.fetch_add(1, std::memory_order_relaxed);
    }

    //! Whether any live page currently HELD/LOCKED by a cache carries ioFailed (shrink cannot evict it).
    [[nodiscard]] bool hasHeldFailedDiskPage() const noexcept;

    //! Update in-flight disk batch records when an UncommittedPage converts into a CommittedPage.
    void rebindPageInDiskBatches(Page const* oldPage, SharedPtr<Page> const& newPage) noexcept;

    //! Promote a host-only committed page (priority in [coldTierOffloadMinPriority, diskOffloadMinPriority)) to the
    //! default keep priority when a cache locks it for reuse.
    void promoteOnReuseLock(Page& page);

    //! Settle completed disk transfers: return deferred slots whose I/O landed, and mark/detach failed pages.
    void reapDiskIo();

    //! Proactively move coldest host pages to disk to keep hostReserveFraction free slots; returns moved page count.
    size_t maintainHostReserve();

    //! Returns and resets disk I/O counters since the last drain. Pass includePoolStats=false on secondary managers
    //! (draft/cross) so only the target manager drains process-wide DiskIoPool counters.
    [[nodiscard]] DiskIoStats getAndResetDiskIoStats(bool includePoolStats = true);

    //! Wait until any pending disk transfer for the given page(s) completes (settling failures immediately).
    void waitForPageIo(Page& page);
    void waitForPageIo(std::vector<SharedPtr<Page>> const& pages);

    //! Wait for every in-flight disk transfer owned by this manager and settle all deferred releases.
    //! Returns false if waiting was abandoned after a sticky CUDA context error.
    bool flushDiskIo();

    //! Release the staging leases of remote transfers that have quiesced since their deadline; returns how many
    //! remain out of use.
    size_t reapQuiescedRemoteTransfers() noexcept;

    PoolGroupIndex getPoolGroupIndex(CacheLevel level, LifeCycleId lc) const;
    PoolGroupIndex getPoolGroupIndex(LifeCycleId lc) const;
    PoolIndex numPools(CacheLevel level, PoolGroupIndex pgIdx) const;
    PoolIndex numPools(PoolGroupIndex pgIdx) const;

    // Describe every hot-tier pool group: slot count, slot descriptor and per-pool base
    // addresses. Used to configure the cold-page codec and exposed through KvCacheManager.
    TypedVec<PoolGroupIndex, PoolGroupDesc> poolGroupDescs() const;

    // Return the byte size of each pool in a pool group.
    // Precomputed at construction and returned by reference: slot sizes derive from the
    // immutable slot descriptors, so this needs no invalidation and allocates nothing. It is
    // called once per migrated/dropped page by the statistics recorders.
    TypedVec<PoolIndex, size_t> const& slotSize(CacheLevel level, PoolGroupIndex pgIdx) const
    {
        return mSlotSizes.at(level).at(pgIdx);
    }

    TypedVec<PoolIndex, size_t> const& slotSize(PoolGroupIndex pgIdx) const
    {
        return slotSize(kHotLevel, pgIdx);
    }

    // Current ratio list for a cache level (proportional to byte usage per pool group).
    TypedVec<PoolGroupIndex, float> getRatioList(CacheLevel level) const;

    // Compute lifecycle allocation weights, then project them onto a cache level's pool grouping.
    // `beamWidth` / `promptLength` describe the typical request the weights are derived from; only
    // the blocks from the prompt tail onward are replicated per beam (see KVCacheDesc).
    TypedVec<LifeCycleId, float> ratioFromLength(CacheLevel level, int tokensPerBlock, int historyLength, int capacity,
        int beamWidth = 1, int promptLength = 0) const;
    TypedVec<PoolGroupIndex, float> toPoolGroupRatio(
        CacheLevel level, TypedVec<LifeCycleId, float> const& lifeCycleRatio) const;

    // Apply the stored min_slots constraint and fixed slot counts to a ratio list for GPU level.
    TypedVec<PoolGroupIndex, float> constrainPoolGroupRatio(TypedVec<PoolGroupIndex, float> const& ratio) const;

    // Fixed slot count of each hot-tier pool group (see RegionConfig::fixedSlotCount). Ratio-based
    // sizing at construction, in adjustCacheLevel() and in tuner targets leaves these groups at that size.
    FixedSlotCounts const& fixedSlotCounts() const noexcept
    {
        return mFixedSlots;
    }

    // Byte address of a slot's buffer in GPU memory (per-layer, with offset).
    MemAddress getMemPoolBaseAddress(LayerId layerId, DataRole role) const;

    void copySlotData(LifeCycleId lifeCycle, CacheLevel dstLevel, CacheLevel srcLevel, SlotId dstSlotId,
        SlotId srcSlotId, CUstream stream, std::shared_ptr<DiskIoTicket>* outTicket = nullptr);
    // Pool group base address without per-layer offset.
    MemAddress getMemPoolBaseAddress(PoolGroupIndex pgIdx, PoolIndex poolIdx) const;

    // Address of a slot's buffer in a specific pool at a cache level.
    Address slotAddress(CacheLevel level, PoolGroupIndex pgIdx, SlotId slotId, PoolIndex poolIdx) const;

    // Cache tier for a given level.
    CacheTier cacheTier(CacheLevel level) const;

    //! The medium of one pool's pages. Prefer this to cacheTier(level): the two agree for
    //! every pool but a host-backed one of a GPU-tier group, where the level's tier names
    //! device memory for a host address.
    [[nodiscard]] CacheTier poolMedium(CacheLevel level, PoolGroupIndex pgIdx, PoolIndex poolIdx) const;

    //! Bytes `level` holds in pools whose pages are `medium`, each rounded to that
    //! medium's grain. Zero when the level has no pool of it.
    [[nodiscard]] size_t getNumBytes(CacheLevel level, CacheTier medium) const;

    //! The medium backing sparse buffers, or nullopt when no life cycle is sparse.
    //! The hot level's second medium: host pages the GPU reads through a device mapping.
    [[nodiscard]] std::optional<CacheTier> sparseBackingMedium() const;

    //! Hands the last host level's drops off: each dropped committed page is copied into a pinned ring on a dedicated
    //! stream and queued for drainHostDrops(). The ring is allocated on the first call (at most `ringBytes`, at least
    //! 16 slots), and a repeated call must pass the same size. Copies use the batched page-copy kernel where the
    //! device offers it, and a host-callback copy otherwise. A page that finds the ring full is dropped and counted
    //! in ringFull.
    //!
    //! Teardown closes the ring: nothing more is drained, undrained records move from handed to ringFull, and late
    //! releases are ignored. It waits up to kHostDropTeardownMaxWaitS for drained slots, and leaks the ring if the
    //! consumer still holds some.
    HostDropRingInfo setUpHostDropRing(size_t ringBytes);
    //! Ring records whose copies have completed, oldest first; a batch is never split. Empty once the ring is closed or
    //! KVCM2 is poisoned.
    std::vector<HostDropRingRecord> drainHostDrops(size_t maxRecords);
    //! Takes back drained records that never reached the consumer (e.g. a failed conversion), freeing their slots and
    //! counting their pages in ringFull instead of handed.
    void returnUndeliveredHostDrops(std::vector<HostDropRingRecord> const& records);
    //! Returns drained ring slots to the free list, each once; otherwise nothing is released and this throws.
    void releaseHostDropSlots(std::vector<int32_t> const& slots);

    [[nodiscard]] bool hostDropAsync() const noexcept
    {
        return mHostDropAsync.load(std::memory_order_acquire);
    }

    [[nodiscard]] HostDropStats& hostDropStats() noexcept
    {
        return mHostDropStats;
    }

    //! Hands off a committed host page destroyed outside last-level eviction. Called from ~CommittedPage while the
    //! page's block link and slot are still valid.
    void handOffDestroyedPage(Page& page);

    // NOTE: Python's get_statistics(level) returns a list over all pool groups.
    // C++ takes a single pgIdx for flexibility; the nanobind wrapper loops over
    // all pool groups to match Python's signature.
    // Summed over locality domains unless one is given.
    StorageStatistics getStatistics(CacheLevel level = kHotLevel, PoolGroupIndex pgIdx = PoolGroupIndex{0},
        std::optional<LocalityDomainId> localityDomainId = std::nullopt) const;
    TypedVec<PoolGroupIndex, float> getUtilization(
        CacheLevel level = kHotLevel, std::optional<LocalityDomainId> localityDomainId = std::nullopt) const;
    float getOverallUtilization(CacheLevel level = kHotLevel) const;

    // Pool-group slot count (number of pages).
    // Slots of locality domain 0 (the whole group when not localized).
    [[nodiscard]] SlotCount numSlots(PoolGroupIndex pgIdx, CacheLevel level = kHotLevel) const;
    // One past the highest usable slot id across all locality domains.
    SlotCount slotIndexUpperBound(PoolGroupIndex pgIdx, CacheLevel level = kHotLevel) const;
    std::vector<HalfOpenRange<SlotCount>> slotRanges(PoolGroupIndex pgIdx, CacheLevel level = kHotLevel) const;

    //! Release GPU backing, or empty GPU and HOST pools when discarding. Retain GPU virtual addresses.
    void releaseMemory(bool discard);

    //! Check that the configured cold pools can accept required GPU pages without dropping held pages.
    void validateReleaseMemory(
        std::set<Page const*> const& requiredPages, std::set<Page const*> const& retiringPages = {}) const;

    //! Restore saved HOST and GPU pool capacities, optionally zeroing GPU backing.
    void materializeMemory(bool zero);

    bool hasSavedPoolCapacities() const noexcept
    {
        return mSleepingPoolSlots.has_value();
    }

    // Layer-to-lifecycles mapping (for KvCacheManager queries); see StorageConfig::layerToLifeCycleIds().
    std::unordered_map<LayerId, std::vector<LifeCycleId>> const& layerToLifeCycleIds() const noexcept
    {
        return mLayerToLifeCycleIds;
    }

    // Per-lifecycle max slot utilization fraction (for scratch slot computation).
    Rational const& slotUtilFracMax(LifeCycleId lcId) const
    {
        return mSlotUtilFracMax.at(lcId);
    }

    // Keep-disk-copy: a committed page restored from disk keeps its (immutable) disk slot as a retained copy and
    // takes it back on its next eviction there, skipping the write. At the last level, pages whose only copy is there
    // are evicted first (least recently used first): retained copies belong to more recently used pages. Retained
    // copies are then reclaimed oldest first.

    //! Called from Page::~Page: releases the page's retained copy, if any.
    void onPageDestroyed(Page& page) noexcept;

    [[nodiscard]] SlotCount numRetainedCopies(
        CacheLevel level, std::optional<PoolGroupIndex> pgIdx = std::nullopt) const;

    //! Retained disk copy counters. With one disk tier, retained == created - reused - reclaimed - dropped.
    struct DiskCopyCounters
    {
        uint64_t retained{0};      //!< Retained copies held now.
        uint64_t created{0};       //!< Copies created: kept after a restore or written through.
        uint64_t reused{0};        //!< Evictions that took a copy's slot back instead of writing.
        uint64_t reusedPending{0}; //!< Of `reused`, copies whose write-through was still running: the eviction waited
                                   //!< for it instead of writing again. How much write-through and eviction overlap.
        uint64_t reclaimed{0};     //!< Copies released to make room, on resize, or because their write failed.
        uint64_t dropped{0};       //!< Copies released because their page was destroyed.
        uint64_t writeThroughPages{0};   //!< Pages written through.
        uint64_t writeThroughSkipped{0}; //!< Eligible pages not written through: no free disk slot, no background
                                         //!< write budget, or the tier's protected copy share is full.
    };

    [[nodiscard]] DiskCopyCounters diskCopyCounters() const noexcept;

    [[nodiscard]] bool asyncRemoteIoEnabled() const noexcept
    {
        return mRemoteIoPool != nullptr;
    }

    [[nodiscard]] size_t pageStagingBytes() const noexcept
    {
        return mPageStagingManager != nullptr ? mPageStagingManager->totalSize() : 0;
    }

    enum class RetainedCopyInsertFaultStage : uint8_t
    {
        kNone = 0,
        kListAlloc = 1,
        kMapEmplace = 2,
    };

    void setBackgroundRemoteWriteDelayForTesting(std::chrono::nanoseconds delay);
    void injectRemoteWriteFailuresForTesting(size_t count) noexcept;
    void injectRemoteAdmissionFailuresForTesting(size_t count, size_t skip = 0) noexcept;
    void injectRemoteWaitFailuresForTesting(size_t count, size_t skip = 0) noexcept;
    void injectRetainedCopyInsertFailureForTesting(
        RetainedCopyInsertFaultStage stage, size_t count, size_t skip = 0) noexcept;
    void setPoisonTeardownTimeoutForTesting(std::chrono::milliseconds timeout) noexcept;
    void waitRemoteIoIdle();

    friend class KvCacheManager;
    // White-box test introspection reaches computePoolGroupSlotsForBatch() via friendship
    // (mirrors Python's _compute_slots_for_batch).
    friend class KvCacheIntrospection;

private:
    uint64_t mVisitStamp = 0;
    using PageQueue = std::deque<SharedPtr<Page>, PoolAllocator<SharedPtr<Page>>>;
    using PagesByLifeCycle = TypedVec<LifeCycleId, PageQueue>;
    using MigrationBatchKey = std::pair<CacheLevel, LayerGroupId>;
    using SleepOffloadPlan = TypedVec<CacheLevel, TypedVec<LifeCycleId, SlotCount>>;

    //! Assign required GPU pages to free or droppable non-GPU slots, without mutation.
    SleepOffloadPlan _planSleepOffload(
        std::set<Page const*> const& requiredPages, std::set<Page const*> const& retiringPages) const;

    //! Place held pages according to the preflight plan, then offload reusable pages.
    void _offloadForSleep();

    // Minimum per-pool-group slot counts to support a BatchDesc.
    TypedVec<PoolGroupIndex, SlotCount> computePoolGroupSlotsForBatch(
        BatchDesc const& batch, int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse) const;

    TypedVec<LifeCycleId, SlotCount> computeSlotsForBatch(
        BatchDesc const& batch, int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse) const;

    // Constraint floors apply only to the hot level. Lifecycle demands remain available only as ratio weights.
    //
    // Both read the hot pool-group mapping and slot descs, so they run after those are built.
    TypedVec<PoolGroupIndex, SlotCount> computePoolGroupMinSlotsFromConstraints(
        std::vector<BatchDesc> const& constraints, int tokensPerBlock,
        std::optional<SwaScratchReuseConfig> const& swaScratchReuse, float maxUtilForResume = 1.0f) const;
    TypedVec<LifeCycleId, SlotCount> computeSlotsFromConstraints(std::vector<BatchDesc> const& constraints,
        int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse,
        float maxUtilForResume = 1.0f) const;
    TypedVec<LifeCycleId, float> ratioFromBatch(BatchDesc const& batch, int tokensPerBlock,
        std::optional<SwaScratchReuseConfig> const& swaScratchReuse, size_t deviceGranularity,
        TypedVec<PoolGroupIndex, std::vector<PoolIndex>> const& sparsePools) const;
    // Slots a typical batch weighs a life cycle with: its pages plus one optional endpoint per request.
    TypedVec<LifeCycleId, SlotCount> typicalSlotsForBatch(
        BatchDesc const& batch, int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse) const;
    // Pool-group ratio of a cold level from a typical batch: its slots at that level's slot sizes.
    TypedVec<PoolGroupIndex, float> coldPoolGroupRatioFromBatch(
        CacheLevel level, BatchDesc const& batch, int tokensPerBlock) const;
    // Project source-level lifecycle byte weights onto destination pool groups while preserving the implied
    // lifecycle slot-count proportions.
    TypedVec<PoolGroupIndex, float> projectPoolGroupRatio(
        CacheLevel srcLevel, CacheLevel dstLevel, TypedVec<LifeCycleId, float> const& srcLifeCycleRatio) const;
    //! Bytes a hot-level slot count costs, each pool rounded by hotPoolSizeGranularity() to the
    //! grain of the medium backing it -- the same measure as CacheLevelStorage::allMediaBytes(),
    //! which the resulting ratio is compared against. The storage does not exist yet here, so
    //! `sparsePools` names each group's sparse pools in place of PoolGroupBase::poolMedium().
    TypedVec<LifeCycleId, size_t> slotsToBytes(TypedVec<LifeCycleId, SlotCount> const& numSlots,
        size_t deviceGranularity, TypedVec<PoolGroupIndex, std::vector<PoolIndex>> const& sparsePools) const;

    //! Allocation granularity for a tier, decided once from its configured
    //! quota. Fixed for the tier's lifetime, so every size derived from it stays
    //! consistent with what the pools were built for.
    //!
    //! `gpuPhysMemSize` is the shared GPU allocator's unit, which every GPU level reports.
    [[nodiscard]] static size_t tierCommitUnit(CacheTierConfig const& tierConfig, size_t gpuPhysMemSize);

    //! Backing options for a tier: for a host tier, the page placement of the manager's
    //! `backing`. `gpuPhysMemSize` is the shared GPU allocator's unit, as tierCommitUnit takes it.
    [[nodiscard]] static HostMemBackingOptions tierBackingOptions(
        CacheTierConfig const& tierConfig, size_t gpuPhysMemSize, HostMemBackingConfig const& backing);

    //! `slotSizeLists` holds every pool's size. The level's quota pays for all of them bar
    //! the ones `secondBudget` names, which are host memory charged to it instead. Groups with
    //! an entry in `fixedSlots` get exactly that many slots.
    [[nodiscard]] static TypedVec<PoolGroupIndex, SlotCount> computeSlotCountForLevel(CacheTierConfig const& tierConfig,
        TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
        TypedVec<PoolGroupIndex, float> const& ratio, TypedVec<PoolGroupIndex, SlotCount> const& minSlots,
        size_t gpuPhysMemSize, std::optional<SecondaryPoolBudget> const& secondBudget = std::nullopt,
        FixedSlotCounts const& fixedSlots = {}, int numLocalityDomains = 1);
    //! For the config stage, which sizes a level before it exists: every fact it needs is
    //! named in the call rather than read off the manager.
    [[nodiscard]] static size_t minQuotaForLevel(
        TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists, size_t granularity,
        TypedVec<PoolGroupIndex, SlotCount> const& minSlots,
        std::optional<SecondaryPoolBudget> const& secondBudget = std::nullopt);

    //! The same floor for a level that exists, reading its sizes, grain, second budget and
    //! slot floors off it.
    [[nodiscard]] size_t minQuotaForLevel(CacheLevel level) const;

    //! Slot counts `quota` buys at `ratio`, for a level that exists. Fixed hot-tier groups keep
    //! their fixed slot count.
    [[nodiscard]] TypedVec<PoolGroupIndex, SlotCount> slotCountsForLevel(
        CacheLevel level, size_t quota, TypedVec<PoolGroupIndex, float> const& ratio) const;

    //! Slot floors for a level: the hot level's feasibility constraints, and elsewhere the
    //! structural one slot per pool group.
    [[nodiscard]] TypedVec<PoolGroupIndex, SlotCount> _minSlotsFor(CacheLevel level) const;

    //! The second medium's budget over `secondaryPools`, as the allocator takes it, or nullopt
    //! when no pool is named. `granularity` is the grain those pools round to; `quota` is the
    //! configured bound, if any.
    [[nodiscard]] static std::optional<SecondaryPoolBudget> _secondaryBudget(
        TypedVec<PoolGroupIndex, std::vector<PoolIndex>> secondaryPools, size_t granularity,
        std::optional<size_t> quota);

    //! The second medium's budget for a level that already exists, reading the pools and
    //! their grain off it.
    [[nodiscard]] std::optional<SecondaryPoolBudget> _secondaryBudget(CacheLevelStorage const& level) const;

    // Internal helpers.
    // Register the slot descriptors for the next cache level and derive its slot-size table.
    // This is the only mutator of mSlotDescLists/mSlotSizes, so the two cannot go out of sync.
    // Levels must be appended in order -- the hot tier first, then the cold tiers once the codec
    // has been queried -- and the returned level lets callers assert that ordering.
    CacheLevel appendLevelSlotDescList(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescs);

    [[nodiscard]] auto makeEvictionRollbackGuard(TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> const& evicted);

    void _prepareFreeSlots(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& requirements,
        MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder,
        std::optional<LocalityDomainId> localityDomainId = std::nullopt);
    //! `keepAlive` collects the pages each level accepts for migration. A frame's own containers die as an exception
    //! unwinds it, before the rollback guards of the frames above run; whoever owns `keepAlive` keeps those pages
    //! alive until then, so that the guards can put them back.
    void _prepareFreeSlots(TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>>& goals, CacheLevel lvlId,
        PagesByLifeCycle& fallenPages, std::vector<SharedPtr<Page>>& keepAlive,
        MigrationRecorder const& migrationRecorder = {}, DropRecorder const& dropRecorder = {},
        std::optional<LocalityDomainId> localityDomainId = std::nullopt);

    std::optional<std::vector<Slot>> _batchedMigrate(CacheLevel dstLevel, CacheLevel srcLevel,
        std::vector<SharedPtr<Page>> const& srcPages, bool updateSrc, MigrationRecorder const& migrationRecorder = {},
        bool defrag = false, std::optional<LocalityDomainId> dstLocalityDomainId = std::nullopt,
        std::vector<std::shared_ptr<DiskIoTicket>>* outPageTickets = nullptr);

    // The domain whose allocator serves `level`: 0 unless the level is a localized GPU tier, which
    // then requires an explicit domain. Also the eviction filter for that level, if any.
    LocalityDomainId resolveLocalityDomain(CacheLevel level, std::optional<LocalityDomainId> localityDomainId) const;
    std::optional<LocalityDomainId> localityDomainFilter(
        CacheLevel level, std::optional<LocalityDomainId> localityDomainId) const;
    // The domain of a localized GPU tier is a preference: allocation for it may draw on every domain's slots once
    // its own free and evictable slots run out.
    [[nodiscard]] bool localityDomainHint(CacheLevel level) const;
    [[nodiscard]] SlotCount allocatableSlots(CacheLevel level, PoolGroupBase const& pg, LocalityDomainId domain) const;
    std::vector<Slot> allocatePreferring(
        CacheLevel level, PoolGroupBase& pg, SlotCount numSlots, LocalityDomainId domain);
    [[nodiscard]] LayerGroupId getMigrationBatchingLayerGroupId(
        CacheLevel dstLevel, CacheLevel srcLevel, LifeCycleId lifeCycle) const;
    void submitMigrationBatch(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId batchingLayerGroupId,
        PageIndexPair const* pageIndices, size_t numPages, CUstream stream, bool requireRemoteWriteConfirm = false,
        std::vector<std::shared_ptr<DiskIoTicket>>* pageTickets = nullptr, bool fenceDisk = true,
        bool backgroundDiskWrite = false);

    void recordDiskBatch(std::vector<SharedPtr<Page>> const& pages,
        std::vector<std::shared_ptr<DiskIoTicket>> const& pageTickets, bool isRead,
        std::shared_ptr<BackgroundDiskWrites const> backgroundWrite = nullptr);
    void flushDeferredReleases(CacheLevel lvlId, PoolGroupIndex pgIdx);
    void detachFailedPage(SharedPtr<Page> const& page);
    size_t evictForHostReserve(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& numPages);

    //! The level's storage when it is a remote level (storage/remoteMem.h), else null.
    [[nodiscard]] RemoteCacheLevelStorage* remoteLevel(CacheLevel level) const;
    //! Whether `level` is a remote level whose client failed a transfer: it takes and gives up no pages.
    [[nodiscard]] bool remoteLevelFailed(CacheLevel level) const;
    //! Drop the evictable pages of every failed remote level, which could not be read back, so reuse no longer finds
    //! them. Pages a request holds stay until it lets go of them (scheduleForEviction then drops them).
    void dropPagesOfFailedRemoteLevels();
    //! The pages of `level`'s eviction queues with `status`, collected before any leaves a queue.
    [[nodiscard]] std::vector<SharedPtr<Page>> queuedPages(CacheLevel level, PageStatus status);
    //! Run one remote transfer of a migration batch and act on its outcome: stream-ordered, the enqueue's; on the
    //! host, waited for up to the transfer timeout, and a transfer not quiesced by then keeps `staging` out of use.
    //! A fault or timeout fails the client (RemoteMemError).
    void runRemoteTransfer(RemoteMemClient& client, bool write, std::vector<RemoteIo> const& ios, size_t bytes,
        CUstream stream, std::unique_ptr<StagingBuffer>& staging);
    //! Reaps completed async remote staging leases and transfers timed-out unquiesced entries to
    //! mUnquiescedRemoteTransfers. Must be called on the serialized StorageManager thread.
    void reapCompletedAsyncRemoteStaging() noexcept;
    //! Acquires a staging slice for an asynchronous remote transfer, reaping completed handles and waiting for
    //! in-flight tasks (promoting background write-through first) when staging is temporarily full.
    [[nodiscard]] std::unique_ptr<StagingBuffer> acquireAsyncRemoteStaging(size_t minBytes, size_t maxBytes,
        size_t sizeGranularity, size_t alignment, CUstream stream, RemoteMemClient const* srcClient,
        RemoteMemClient const* dstClient);
    //! Per-batch byte cap for pipelined async remote transfers so multiple workers can hold staging concurrently.
    [[nodiscard]] size_t asyncRemoteBatchCap(size_t pageBytes) const noexcept;
    //! Remaining byte budget for background remote write-through tasks.
    [[nodiscard]] size_t backgroundRemoteWriteBudget() const noexcept;
    //! The client of a remote tier's rendezvous directory, created on first use; null for any other tier.
    SharedPtr<RemoteMemClient> remoteClientFor(CacheTierConfig const& tier);
    //! Copy hot pools directly for mapped memory with the default codec. Otherwise run the codec on staging.
    void submitRemoteHotMigration(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId batchingLayerGroupId,
        PageIndexPair const* pageIndices, size_t numPages, CUstream stream, bool requireRemoteWriteConfirm = false);
    //! Copy encoded pages directly within one mapped client or between that client and local memory.
    //! Stage transfers across clients so a failed read or write retires only the affected client.
    void submitRemoteColdMigration(CacheLevel dstLevel, CacheLevel srcLevel, PoolGroupIndex dstPgIdx,
        PoolGroupIndex srcPgIdx, PageIndexPair const* pageIndices, size_t numPages, CUstream stream,
        bool requireRemoteWriteConfirm = false);

    template <typename Submit>
    bool submitColdPageCodec(PageIndexLocation location, PageIndexPair const* pageIndices, size_t numPages,
        CUstream stream, Submit&& submit);
    //! Encode hot pages (PageIndexPair::src) of `layerGroup` into cold pages at `dstBase` (PageIndexPair::dst), the
    //! cold level's base or a staging buffer; false if the codec rejects the batch.
    bool encodeColdPages(
        LayerGroupId layerGroup, void* dstBase, PageIndexPair const* pageIndices, size_t numPages, CUstream stream);
    //! The reverse of encodeColdPages: cold pages at `srcBase` (src) into hot pages (dst).
    bool decodeColdPages(LayerGroupId layerGroup, void const* srcBase, PageIndexPair const* pageIndices,
        size_t numPages, CUstream stream);

    PoolGroupBase& poolGroup(CacheLevel lvl, PoolGroupIndex pgIdx);

    LifeCyclePoolGroupMapping const& poolGroupMapping(CacheLevel level) const
    {
        TLLM_CHECK(level >= CacheLevel{0} && level < mSlotDescLists.size());
        // Every cold level uses the same encoded page layout and therefore shares one pool-group mapping.
        return level == kHotLevel ? mHotPoolGroupMapping : mColdPoolGroupMapping;
    }

    void recordMigration(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId lifeCycle, size_t numPages);
    void recordDroppedPages(std::vector<SharedPtr<Page>> const& pages, bool belowPriorityThreshold = false);
    void recordDroppedPage(Page const& page, bool belowPriorityThreshold = false);

    bool mEnableStats;
    bool const mUsesDefaultConcatCodec;
    std::map<std::pair<CacheLevel, PoolGroupIndex>, StorageMovementStatistics> mMovementStats;
    LifeCycleRegistry const& mLifeCycles;
    std::shared_ptr<EventSink> mEventSink;
    Priority mColdTierOffloadMinPriority;
    LifeCyclePoolGroupMapping mHotPoolGroupMapping;
    LifeCyclePoolGroupMapping mColdPoolGroupMapping;
    // Codec batching representative for each lifecycle.
    TypedVec<LifeCycleId, LayerGroupId> mBatchingLayerGroupIds;
    // Codec-selected PageIndexPair memory location for each lifecycle.
    TypedVec<LifeCycleId, PageIndexLocation> mPageIndexLocations;
    std::unordered_map<LayerId, std::vector<LifeCycleId>> mLayerToLifeCycleIds;

    // slot-to-page-index scale factors: [lcId][poolIdx]
    TypedVec<LifeCycleId, TypedVec<PoolIndex, int>> mSlotToPageIndices;

    // Max slot utilization fraction per lifecycle (across all layers in that lifecycle).
    TypedVec<LifeCycleId, Rational> mSlotUtilFracMax;

    // Whether SWA scratch reuse is enabled.
    std::optional<SwaScratchReuseConfig> mSwaScratchReuse;

    // Owns the configured codec and outlives the storage and staging resources declared below.
    std::unique_ptr<IKvCacheColdPageCodec> mColdPageCodec;

    // Host-drop hand-off; inert unless a connector sets up the ring.
    HostDropStats mHostDropStats;
    //! Hands off the committed host pages that eviction is about to drop from `level`, and marks every page handled
    //! so its destruction does not hand it off again. The pages must be droppable and still hold their slots.
    void _handOffEvictedPages(std::vector<SharedPtr<Page>> const& pages, CacheLevel level);
    //! _handOffEvictedPages() for `pages` alone, without the pages their destruction prunes.
    void _handOffPages(std::vector<SharedPtr<Page>> const& pages, CacheLevel level);
    //! Droppable committed host pages that destroying `pages` frees with them: destroying a page whose life cycle
    //! requires prefix coverage removes its block's subtree, and the other pages of those blocks are freed unlinked,
    //! where no hand-off can see them. Excludes pages already handed off.
    [[nodiscard]] std::vector<SharedPtr<Page>> _pagesPrunedWith(std::vector<SharedPtr<Page>> const& pages) const;
    //! Copies `pages` into free ring slots and queues them for the consumer as one batch; the rest count in ringFull.
    void _queueHostDrops(std::vector<Page*> const& pages, CacheLevel level);
    void _releaseHostDropResources();
    //! Leaks the ring and what may still access it (stream, page-index buffer, copier), for a teardown that cannot
    //! prove a consumer or a queued copy is done with them.
    void _leakHostDropResources() noexcept;

    struct HostDropBatch
    {
        //! Recorded for the consumer alone: the pages' ready events are shared with migration, which may hold their
        //! raw handles, and a query here could retire them.
        CachedCudaEvent consumerDone;
        std::vector<HostDropRingRecord> records; //!< The batch's records, one per staged page.
    };

    //! Owner of a ring slot. Only a drained slot may be released.
    enum class HostDropSlotState : uint8_t
    {
        kFree,    //!< In mHostDropFree.
        kStaged,  //!< Taken by a hand-off: being copied, or queued for the consumer.
        kDrained, //!< Returned by drainHostDrops() and not yet released.
    };

    std::mutex mHostDropMutex; //!< Guards the ring state below; never held while waiting for the API lock.
    std::unique_ptr<StaticHostMem> mHostDropRing;       //!< The pinned ring; null until set up.
    size_t mHostDropRingBytes = 0;                      //!< Size the ring was set up with.
    size_t mHostDropSlotBytes = 0;                      //!< Stride between ring slots.
    std::vector<int32_t> mHostDropFree;                 //!< Free ring slots.
    std::vector<HostDropSlotState> mHostDropSlotState;  //!< Owner of each ring slot.
    std::deque<HostDropBatch> mHostDropQueue;           //!< Staged batches the consumer has not drained.
    std::unique_ptr<CachedCudaStream> mHostDropStream;  //!< Stream the ring copies run on.
    CUcontext mHostDropCtx = nullptr;                   //!< Context the ring was set up in.
    std::unique_ptr<BatchedPageCopier> mHostDropCopier; //!< Copier for the kernel path.
    bool mHostDropKernel = false;                       //!< Whether ring copies use the batched page-copy kernel.
    CudaUniqPtr<PageIndexPair> mHostDropPairsDev;       //!< Page-index pairs the copy kernel reads.
    size_t mHostDropPairsCap = 0;                       //!< Capacity of mHostDropPairsDev, in pairs.
    std::atomic<bool> mHostDropAsync{false};            //!< Whether the ring takes drops.
    bool mHostDropClosing = false; //!< Set by teardown: nothing more is drained, and releases are lenient.
    std::condition_variable mHostDropSlotsFreed; //!< Signalled when slots are released.

    // Optional model-sized page staging is owned here and borrowed by CopyEngine.
    std::unique_ptr<StagingBufferManager> mPageStagingManager;
    std::unique_ptr<CopyEngine> mCopyEngine;
    // Pre-owned behind unique_ptr so unsafe poisoned teardown can leak the complete bundle (clients, mutexes, donors,
    // claims, unquiesced attempts, and staging leases) via .release() with zero allocations.
    std::unique_ptr<std::vector<SharedPtr<RemoteMemClient>>> mRemoteClients{
        std::make_unique<std::vector<SharedPtr<RemoteMemClient>>>()};

    // Preallocated list nodes are spliced here without allocating after transfer submission, so unquiesced transfers
    // and their staging leases can never be dropped on OOM.
    std::unique_ptr<std::list<UnquiescedRemoteTransfer>> mUnquiescedRemoteTransfers{
        std::make_unique<std::list<UnquiescedRemoteTransfer>>()};
    std::unique_ptr<RemoteIoPool> mRemoteIoPool;
    std::chrono::milliseconds mPoisonTeardownTimeout{std::chrono::seconds(2)};
    bool mHasRemoteLevel = false;
    bool mLeakPageStaging = false;
    // The deepest level that still takes pages: the last level, until trailing remote levels fail.
    CacheLevel mLastLiveLevel{0};
    // Failed remote levels takeNewlyFailedRemoteLevels() has returned.
    std::vector<CacheLevel> mRetiredRemoteLevels;

    // Get buffer attributes for a (LayerId, DataRole) pair. Throws std::out_of_range if not found.
    // Mirrors Python's get_buffer_attr().
    BufferAttr const& getBufferAttr(LayerId layerId, DataRole role) const
    {
        auto it = mBufferAttr.find(BufferId{layerId, role});
        if (it == mBufferAttr.end())
            throw std::out_of_range("Unknown buffer id");
        return it->second;
    }

    // Buffer attributes keyed by BufferId.
    std::map<BufferId, BufferAttr> mBufferAttr;

    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotDesc>> mSlotDescLists;
    // Slot sizes per (level, pool group), built from mSlotDescLists.
    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>>> mSlotSizes;
    //! Hot-level slot floors, from the batch constraints and scaled by 1/maxUtilForResume. A
    //! fixed-capacity group's floor is its fixed slot count.
    TypedVec<PoolGroupIndex, SlotCount> mHotMinSlots;
    //! Hot-level fixed slot counts, one entry per pool group.
    FixedSlotCounts mFixedSlots;

    //! Host memory the hot level's host-backed pools may take: the configured quota, or the
    //! default construction fills in when it is unset. Kept because a rebalance moves the
    //! slot counts those pools follow, so the bound has to be reapplied rather than assumed
    //! still satisfied.
    size_t mHostSparsePoolQuota = 0;

    //! Per-level pre-shrink slot counts saved by adjustCacheLevelBestEfforts when a live shrink
    //! runs, so a subsequent best-effort expand restores the exact pool groups and locality domains
    //! that actually lent memory instead of re-proportioning with the post-shrink ratio.
    std::map<CacheLevel, TypedVec<PoolGroupIndex, TypedVec<LocalityDomainId, SlotCount>>> mBestEffortRestoreTargets;

    // All GPU cache levels borrow this allocator. It must outlive mLevels.
    std::unique_ptr<PooledPhysMemAllocator> mGpuPhysMemAllocator;
    RetentionExpiryQueue mRetentionExpiries;
    int mNumLocalityDomains{1};
    TypedVec<CacheLevel, CacheLevelManager> mLevels;
    std::optional<TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>>> mSleepingPoolSlots;

    static constexpr size_t kDefaultPageStagingBytes = 64u << 20u;
    static constexpr size_t kPageStagingDepth = 3;
    static constexpr size_t kMaxIndexBatchBytes = 64u << 10u;
    static constexpr size_t kIndexStagingBytes = 256u << 10u;
    // Allocated only when a codec requests device indices; protected through codec completion.
    std::unique_ptr<StagingBufferManager> mIndexStagingManager;

    using RetainedCopyWrite = std::variant<std::monostate, std::shared_ptr<BackgroundDiskWrites const>,
        std::shared_ptr<BackgroundRemoteWrites const>>;

    struct RetainedCopy
    {
        Page* page;
        CacheLevel level;
        PoolGroupIndex pgIdx;
        Slot slot;
        // Set while a fallen page is about to take this slot back, so reclaiming skips it.
        bool reserved{false};
        // The write-through that made this copy, while it may still be running; promoted if an eviction takes the
        // copy back before it finishes. Monostate for copies kept after a restore.
        RetainedCopyWrite write;
        // Ticket of an unfenced disk transfer (write-through or restore read) still using this slot.
        std::shared_ptr<DiskIoTicket> ioTicket;
        // True for write-through copies (host -> cold); false for copies kept after a restore.
        bool isWriteThrough{false};
    };

    using RetainedCopyList = std::list<RetainedCopy>;

    void addRetainedCopy(Page& page, CacheLevel level, PoolGroupIndex pgIdx, Slot slot,
        RetainedCopyWrite write = std::monostate{}, std::shared_ptr<DiskIoTicket> ioTicket = nullptr,
        bool isWriteThrough = false);
    //! Takes \p page's retained copy at \p level back as its slot. If the copy's write is still running, it is
    //! promoted to a required write; when waitInFlight is true, waits for any in-flight unfenced transfer before
    //! returning the slot.
    [[nodiscard]] std::optional<Slot> takeRetainedCopy(Page const& page, CacheLevel level, bool waitInFlight = true,
        std::shared_ptr<DiskIoTicket>* outPendingTicket = nullptr);
    [[nodiscard]] bool hasRetainedCopy(Page const& page, CacheLevel level) const noexcept;
    //! Whether \p page has a reusable retained copy at \p level: its write is still running, or has finished
    //! without error. A copy whose write failed is released instead. A running write that later fails leaves the
    //! page where a failed required write would.
    bool validateRetainedCopy(Page const& page, CacheLevel level);
    bool reserveRetainedCopy(Page const& page, CacheLevel level, bool reserve) noexcept;
    void releaseRetainedCopies(CacheLevel level, PoolGroupIndex pgIdx, SlotCount count);
    void releaseAllRetainedCopies(std::optional<CacheLevel> level);
    void eraseRetainedCopy(RetainedCopyList::iterator iter, bool waitInFlight = false);

    struct DiskBatchRecord
    {
        bool isRead = false;
        std::vector<std::shared_ptr<DiskIoTicket>> uniqueTickets;
        std::vector<std::shared_ptr<DiskIoTicket>> pageTickets;
        std::vector<WeakPtr<Page>> pages;
        std::shared_ptr<BackgroundDiskWrites const> backgroundWrite;
    };

    struct DeferredRelease
    {
        CacheLevel level;
        PoolGroupIndex poolGroup;
        Slot slot;
        std::shared_ptr<DiskIoTicket> ticket;
        std::shared_ptr<BackgroundDiskWrites const> backgroundWrite;
    };

    bool mHasDiskLevel{false};
    bool mLockStepDiskIo{false};
    std::atomic<uint64_t> mDiskFailureCount{0};
    std::vector<DiskBatchRecord> mInflightDiskBatches;
    std::vector<DeferredRelease> mDeferredReleases;
    mutable std::vector<WeakPtr<Page>> mFailedHeldPages;
    size_t mFailedHeldPagesPruneThreshold{16};
    bool mUnfencedDiskReads{false};
    bool mUnfencedDiskWrites{false};
    bool mBackgroundDiskWrites{false};
    TypedVec<CacheLevel, float> mHostReserveFractionAt;
    TypedVec<CacheLevel, size_t> mMaxPendingWriteBytesAt;
    uint64_t mReserveEvictedPages{0};
    uint64_t mReserveDeferredShortfall{0};
    uint64_t mFailedPages{0};

    TypedVec<CacheLevel, bool> mKeepCopyAfterRestoreAt;   // per level: keepCopyAfterRestore of that disk/remote tier
    TypedVec<CacheLevel, float> mProtectedCopyFractionAt; // per level: protectedCopyFraction of that disk/remote tier
    //! Retained copies the pool group may hold ahead of pages whose only copy is at \p level.
    [[nodiscard]] SlotCount protectedCopyShare(CacheLevel level, PoolGroupIndex pgIdx) const;
    // Oldest first.
    RetainedCopyList mRetainedCopies;
    std::unordered_map<Page const*, RetainedCopyList::iterator> mRetainedByPage;
    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>> mNumRetainedCopies;
    DiskCopyCounters mDiskCopyCounters; // `retained` is filled in by diskCopyCounters()
    RetainedCopyInsertFaultStage mRetainedCopyFaultStage{RetainedCopyInsertFaultStage::kNone};
    size_t mRetainedCopyFaultSkips{0};
    size_t mRetainedCopyFaultCount{0};
    bool consumeInjectedRetainedCopyInsertFailure(RetainedCopyInsertFaultStage stage) noexcept;

    // Write-through: pages evicted GPU -> host are also copied to free disk or remote slots as retained copies, as
    // background writes. It never evicts or reclaims anything to make room.
    void writeThroughToCold(CacheLevel hostLevel, std::vector<SharedPtr<Page>> const& pages);
    // Completion event of an event-fenced write-through still reading this host page, or a null event. The caller
    // waits for it, so a pending write is promoted to a required one.
    [[nodiscard]] CachedCudaEvent pendingColdWrite(Page const& page) const;
    // Ticket of an unfenced disk write-through still reading this host page, or null. Promotes pending writes.
    [[nodiscard]] std::shared_ptr<DiskIoTicket> pendingDiskWriteTicket(Page const& page) const;
    // If the copy's write is still in flight, promote it to a required write (something is about to wait for it) and
    // return true.
    bool promoteIfPending(RetainedCopy const& copy) const;
    bool mColdWriteThrough{false};              // any disk or remote tier writes through
    TypedVec<CacheLevel, bool> mWriteThroughAt; // per level: writeThrough of that disk or remote tier
    TypedVec<CacheLevel, Priority> mDiskOffloadMinPriorityAt;
    Priority mDiskPromoteBelowPriority{0};
    Priority mDiskPromoteTargetPriority{0};
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
