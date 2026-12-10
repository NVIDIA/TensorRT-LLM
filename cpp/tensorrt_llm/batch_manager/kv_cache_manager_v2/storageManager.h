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
#include "kv_cache_manager_v2/storage/config.h"
#include "kv_cache_manager_v2/storage/core.h"
#include "kv_cache_manager_v2/virtualLevels.h"
#include "tensorrt_llm/common/assert.h"

#include <array>
#include <atomic>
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

//! A committed page that the last host-memory cache level drops, described while its slot still holds the data.
//! `address` points at the page's cold-page form in host memory and is valid only during the hook call.
struct HostDropRecord
{
    std::string key;   //!< Radix block key.
    int32_t lifeCycle; //!< Life cycle of the page.
    int32_t numTokens; //!< Tokens the page holds.
    uint64_t address;  //!< Host address of the page's cold-page form; valid only during the hook call.
    uint64_t bytes;    //!< Size of that form.
};

//! Called from inside eviction with the committed pages the last host level drops, before their slots are freed.
using HostDropHook = std::function<void(std::vector<HostDropRecord> const&)>;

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

//! Lossless ring hand-off (see StorageManager::setUpHostDropRing): when the ring has no free slot, the evicting call
//! waits for slots instead of dropping the page without a hand-off.
struct HostDropLosslessConfig
{
    bool enabled = false; //!< Wait for released slots instead of dropping pages when the ring is full.
    //! Waiting budget, in seconds, in (0, kHostDropMaxWaitS]. Within any interval of 2 x maxWaitS, all waits total at
    //! most maxWaitS; while it is spent, pages are dropped and counted in ringFull. A wait holds the exclusive API
    //! lock, so keep it short. Only capacity eviction waits; forced eviction and destroyed pages never do.
    double maxWaitS = 2.0;
    //! A wait ends once this many slots (or every page still to stage) are free; capped at half the ring.
    size_t minChunk = 64;
};

//! Upper bound of HostDropLosslessConfig::maxWaitS.
inline constexpr double kHostDropMaxWaitS = 60.0;
//! Longest teardown wait, in seconds, for ring slots a consumer still holds.
inline constexpr double kHostDropTeardownMaxWaitS = 5.0;

//! Cumulative host-drop hand-off counters, in pages.
struct HostDropStats
{
    std::atomic<int64_t> handed{0};   //!< Pages passed to the hook or staged in the ring.
    std::atomic<int64_t> ringFull{0}; //!< Pages dropped without a hand-off: no ring slot was free, or the ring
                                      //!< closed before the consumer drained them.
    std::atomic<int64_t> errors{0};   //!< Failed hand-off calls.
    std::atomic<int64_t> waits{0};    //!< Lossless ring only: waits of an evicting thread for released ring slots.
    std::atomic<int64_t> waitNs{0};   //!< Lossless ring only: their total duration.
    std::atomic<int64_t> timeouts{0}; //!< Lossless ring only: waits that spent the budget without enough slots.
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
    // Multi-format overload: coldPageCodecs[f - 1] provides the codec for CacheFormat f >= 1.
    StorageManager(LifeCycleRegistry const& lifeCycles, StorageConfig const& config, int tokensPerBlock,
        std::vector<std::unique_ptr<IKvCacheColdPageCodec>> coldPageCodecs,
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
    void shrinkPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount newNumSlots,
        std::vector<SharedPtr<Page>> const& persistentPages, LocalityDomainId localityDomainId = LocalityDomainId{0});
    void expandPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount newNumSlots,
        LocalityDomainId localityDomainId = LocalityDomainId{0});

    // ---- Migration ---------------------------------------------------------

    // Migrate pages excluded from eviction to one destination level. Locked pages cannot move.
    // dstLocalityDomainId is required when the destination is a localized GPU tier.
    //! `cause` is what the move counters book the pages under: a request taking its pages back (the default), or
    //! an algorithm's transfer.
    void batchedMigrate(CacheLevel dstLevel, std::vector<SharedPtr<Page>> const& pages,
        MigrationRecorder const& migrationRecorder, std::optional<LocalityDomainId> dstLocalityDomainId = std::nullopt,
        MoveCause cause = MoveCause::kReturn);

    //! One block of an algorithm's transfer: pages that move together or not at all.
    struct TransferItem
    {
        std::vector<SharedPtr<Page>> pages; //!< not at the destination, not LOCKED, allowed by the matrix
        bool moved = false;                 //!< set by transferPages()
    };

    //! The general move of an algorithm (transition kinds kAlgorithm / kBoth; the caller has checked the pairs).
    //! Items are served in the order given; an item whose pages do not all fit at `dstLevel` stays. With
    //! `evictDestination` the destination makes room as it does under pressure (its own unused pages fall along its
    //! chain, or are dropped where it ends); if that cannot be done, or without it, only free slots are taken. A
    //! page named by several items moves once. Returns the number of pages moved.
    size_t transferPages(CacheLevel dstLevel, std::vector<TransferItem>& items, bool evictDestination,
        MigrationRecorder const& migrationRecorder = {}, DropRecorder const& dropRecorder = {});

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

    //! All GPU cache levels whose committed attention pages are read in place (every non-hot GPU level with a
    //! compressed format != kNativeFormat).
    [[nodiscard]] std::vector<CacheLevel> const& readInPlaceLevels() const noexcept
    {
        return mReadInPlaceLevelList;
    }

    [[nodiscard]] bool hasReadInPlaceLevels() const noexcept
    {
        return !mReadInPlaceLevelList.empty();
    }

    [[nodiscard]] bool isReadInPlaceLevel(CacheLevel level) const noexcept
    {
        return level >= CacheLevel{0} && level < mReadInPlaceLevels.size() && mReadInPlaceLevels[level];
    }

    //! The first GPU read-in-place cache level, if any.
    [[nodiscard]] std::optional<CacheLevel> readInPlaceLevel() const noexcept
    {
        return mReadInPlaceLevelList.empty() ? std::nullopt : std::optional<CacheLevel>{mReadInPlaceLevelList.front()};
    }

    //! The level `page` is locked at, which is also where it goes when its request resumes: a read-in-place GPU
    //! level for a committed attention page that is at that level or at a deeper level of the same format (a plain
    //! copy brings it up); the hot level for every other page. Without any read-in-place level this is kHotLevel.
    [[nodiscard]] CacheLevel lockLevel(Page const& page) const
    {
        return hasReadInPlaceLevels() ? _inPlaceLockLevel(page) : kHotLevel;
    }

    //! Whether committed full pages of `lifeCycle` are read in place at `level`.
    [[nodiscard]] bool isReadInPlaceLifeCycle(CacheLevel level, LifeCycleId lifeCycle) const;

    //! Whether committed full pages of `lifeCycle` are read in place at any read-in-place GPU level.
    [[nodiscard]] bool isReadInPlaceLifeCycle(LifeCycleId lifeCycle) const;

    //! The kind part of isReadInPlaceLifeCycle(): every full-attention life cycle (no sliding window, not
    //! recurrent state) without a sparse pool. Pool groups below level 0 never mix the two kinds.
    [[nodiscard]] bool isReadInPlaceKind(LifeCycleId lifeCycle) const
    {
        return hasReadInPlaceLevels() && mReadInPlaceKind.at(lifeCycle);
    }

    //! The kinds of isReadInPlaceKind() from a configuration alone (the manager and planVirtualLevels() use it):
    //! per life cycle, whether it is attention without a sliding window, not recurrent state, and its pool group at
    //! level 0 (`hotGrouping` into `hotSlotDescList`) has no sparse pool.
    [[nodiscard]] static TypedVec<LifeCycleId, bool> readInPlaceKinds(LifeCycleRegistry const& lifeCycles,
        TypedVec<PoolGroupIndex, SlotDesc> const& hotSlotDescList,
        TypedVec<LifeCycleId, PoolGroupIndex> const& hotGrouping);

    // ---- Transition matrix (virtualLevels.h) and what follows from it per life cycle ------------

    //! Who may take each ordered pair of levels, and the conversion. Always present: generated from the precision
    //! list, or without one from the labels of the levels (every chain "the next level", every return to level 0).
    [[nodiscard]] LevelTransitionMatrix const& transitionMatrix() const noexcept
    {
        return mTransitions;
    }

    [[nodiscard]] Transition transition(CacheLevel srcLevel, CacheLevel dstLevel) const
    {
        return mTransitions.at(srcLevel, dstLevel);
    }

    //! Whether main's prefetch may move a page from `srcLevel` to `dstLevel` (kReturn, kAlgorithm or kBoth).
    [[nodiscard]] bool prefetchAllowed(CacheLevel dstLevel, CacheLevel srcLevel) const
    {
        return mTransitions.prefetchMay(srcLevel, dstLevel);
    }

    //! The level a page of this life cycle falls into from `level` under pressure: when the life cycle has no slots
    //! at the successor of `level`, the first kPagePressure destination of the row that holds it (the life cycle's
    //! own pressure target, which its pages take without a mark); else the first level on the chain of `level`
    //! where the life cycle has slots (levels it skips are passed by in the same call). nullopt: none, a page
    //! nobody holds is dropped and a held page stays. A page that names a target of its own takes that one.
    [[nodiscard]] std::optional<CacheLevel> pressureTarget(CacheLevel level, LifeCycleId lifeCycle) const;

    //! The level a committed full page of this life cycle at `level` is locked at when a request takes it back:
    //! the first kReturn destination of the row that is level 0 or where the life cycle is read in place; `level`
    //! itself when the page is read there. lockLevel() without a page.
    [[nodiscard]] CacheLevel returnLevel(CacheLevel level, LifeCycleId lifeCycle) const;

    //! Whether a request can take `page` back once memory pressure has put it at `level`: `level` is where the
    //! page is locked from there, or the matrix has a kReturn entry from `level` to that level. A page whose
    //! content is final (a committed full block) and a page that arrived from a peer are locked at returnLevel();
    //! a page a request can still write (an uncommitted page, a committed partial block) at level 0. Memory
    //! pressure puts a page only where this holds: a held page stays where it is (isEvictable), a page nobody
    //! holds is dropped instead. With the entries every matrix had before a method could leave out the way from
    //! a LOW level back to level 0 (LevelTransitionMatrix, V8) this is always true.
    [[nodiscard]] bool comesBackFrom(Page const& page, CacheLevel level) const;

    //! Whether an algorithm's transfer may bring `page` to `dstLevel`: the matrix has a kAlgorithm / kBoth entry
    //! for the pair, no request writes the page any more (committed and full), its layer group has slots there,
    //! and, when the caller has it locked, the caller can read it there.
    [[nodiscard]] bool transferAllowed(Page const& page, CacheLevel dstLevel, bool lockedByCaller) const;

    //! The layer groups an algorithm's transfer to `dstLevel` takes when none is named: attention layer groups
    //! that have slots there and, at the read-in-place level, are read there.
    [[nodiscard]] std::vector<LifeCycleId> transferableLayerGroups(CacheLevel dstLevel) const;

    //! Whether a running request can have a committed full page of this life cycle locked at `level`.
    [[nodiscard]] bool canLockAt(CacheLevel level, LifeCycleId lifeCycle) const
    {
        return level == kHotLevel || isReadInPlaceLifeCycle(level, lifeCycle);
    }

    // ---- Counters of what changed level, and why -------------------------------------------------

    //! Pages moved from `srcLevel` to `dstLevel` since construction, by the page's own life cycle and the cause.
    [[nodiscard]] uint64_t movedPages(
        CacheLevel srcLevel, CacheLevel dstLevel, LifeCycleId lifeCycle, MoveCause cause) const
    {
        return mHasVirtualLevels ? mMoveCounters.at(moveCounterIndex(srcLevel, dstLevel, lifeCycle, cause)) : 0;
    }

    //! Pages dropped at `level` (memory pressure with nowhere to go, or below the offload priority).
    [[nodiscard]] uint64_t droppedPages(CacheLevel level, LifeCycleId lifeCycle) const
    {
        return mHasVirtualLevels ? mDropCounters.at(toSizeT(level) * toSizeT(numLifeCycles()) + toSizeT(lifeCycle)) : 0;
    }

    // ---- A page's own pressure target (Page::pressureTarget) ------------------------------------

    //! Whether `page` may name `target` as its pressure target: the transition matrix has a pressure entry from
    //! the level the page is in to `target` (the successor of that level, or a kPagePressure entry) and the page's
    //! layer group has slots at `target`.
    [[nodiscard]] bool pressureTargetAllowed(Page const& page, CacheLevel target) const;

    //! Write the page's own pressure target; nullopt clears it (the page takes the successor of its level again).
    //! A target the page may not name (pressureTargetAllowed) is not written. Returns whether the page changed.
    //! The caller holds the manager's exclusive lock; nothing is moved and no queue changes.
    bool setPressureTarget(Page& page, std::optional<CacheLevel> target);

    //! Throws std::out_of_range when `target` is not a cache level, std::invalid_argument when no row of the
    //! transition matrix has a pressure entry into it (no page could ever name it). `what` names the caller.
    void checkPressureTarget(CacheLevel target, char const* what) const;

    // ---- Page information ---------------------------------------------------------------------

    //! Plain data about one page; `page` may be null (level -1).
    [[nodiscard]] PageInfo pageInfo(Page const* page, bool lockedByCaller = false) const;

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

    //! Physical last index. Not "end of an eviction chain": use isEvictionChainTail() or isLastLiveLevel().
    bool isLastLevel(CacheLevel lvl) const noexcept
    {
        return lvl == numCacheLevels() - 1;
    }

    //! Whether evicted pages stop at `lvl`: it ends its eviction chain, or every level after it in its chain is a
    //! failed remote level.
    bool isLastLiveLevel(CacheLevel lvl) const noexcept
    {
        return !mHasLiveSuccessor[lvl];
    }

    // ---- Level table (virtualLevels.h) ----------------------------------------

    //! Whether KVCacheManagerConfig::levelFormats was given.
    [[nodiscard]] bool hasVirtualLevels() const noexcept
    {
        return mHasVirtualLevels;
    }

    //! Storage format ID of a level. Level 0 is kNativeFormat (0). With the level table off, levels below the first
    //! report format 1 if a cold-page codec was given to the manager and format 0 otherwise.
    [[nodiscard]] CacheFormat cacheFormat(CacheLevel level) const
    {
        return mLevelFormat.at(level);
    }

    //! Number of distinct format slots allocated (0..numFormats()-1).
    [[nodiscard]] size_t numFormats() const noexcept
    {
        return mColdLayouts.size();
    }

    [[nodiscard]] LevelMemory levelMemory(CacheLevel level) const
    {
        return levelMemoryOf(cacheTier(level));
    }

    //! The memory and storage format of `level`.
    [[nodiscard]] VirtualLevel virtualLevel(CacheLevel level) const
    {
        return VirtualLevel{levelMemory(level), cacheFormat(level)};
    }

    //! Whether pages at `level` count as being on the GPU: level 0, or with the level table on any level of the
    //! GPU group. A page is offloaded when it leaves the device levels and onboarded when it enters them; a move
    //! between two device levels is neither (deviceLevelMoves()). With the level table off this is `level == 0`.
    [[nodiscard]] bool isDeviceLevel(CacheLevel level) const
    {
        return level == kHotLevel || (mHasVirtualLevels && levelMemory(level) == LevelMemory::GPU);
    }

    //! What moving a page from `srcLevel` to `dstLevel` does to its bytes (conversionBetween).
    [[nodiscard]] LevelConversion conversion(CacheLevel dstLevel, CacheLevel srcLevel) const
    {
        return mTransitions.at(srcLevel, dstLevel).op; // the conversion of the matrix entry
    }

    //! False only between a HIGH and a LOW level below level 0. Every migration entry point refuses such a pair
    //! (LogicError) before it takes a slot.
    [[nodiscard]] bool canConvert(CacheLevel dstLevel, CacheLevel srcLevel) const
    {
        return conversion(dstLevel, srcLevel) != LevelConversion::kUnsupported;
    }

    //! The level the pages evicted from `level` fall into, or nullopt when they are dropped: the kPressure / kBoth
    //! entry of its row of the transition matrix.
    [[nodiscard]] std::optional<CacheLevel> evictionSuccessor(CacheLevel level) const
    {
        return mEvictNext.at(level);
    }

    //! Whether `level` ends its eviction chain by configuration (failed remote levels are not considered).
    [[nodiscard]] bool isEvictionChainTail(CacheLevel level) const
    {
        return !mEvictNext.at(level).has_value();
    }

    //! Pages each conversion moved since construction, in total or for one layer group (the page's own, also when
    //! several layer groups share a pool group).
    [[nodiscard]] uint64_t conversionPages(LevelConversion op) const;
    [[nodiscard]] uint64_t conversionPages(LevelConversion op, LayerGroupId batchingLayerGroupId) const;

    //! Pages moved between two device levels since construction (derived from movedPages). Always zero without virtual
    //! levels.
    struct DeviceLevelMoves
    {
        uint64_t demotedPages{0};  //!< to a deeper device level (e.g., native -> compressed GPU level)
        uint64_t promotedPages{0}; //!< to a shallower device level (e.g., compressed -> native GPU level)
    };

    [[nodiscard]] DeviceLevelMoves deviceLevelMoves() const
    {
        DeviceLevelMoves result{};
        if (!mHasVirtualLevels)
        {
            return result;
        }
        for (CacheLevel src{0}; src < numCacheLevels(); ++src)
        {
            if (!isDeviceLevel(src))
            {
                continue;
            }
            for (CacheLevel dst{0}; dst < numCacheLevels(); ++dst)
            {
                if (src == dst || !isDeviceLevel(dst))
                {
                    continue;
                }
                uint64_t& bucket = src < dst ? result.demotedPages : result.promotedPages;
                for (LifeCycleId lc{0}; lc < numLifeCycles(); ++lc)
                {
                    for (size_t c = 0; c < kNumMoveCauses; ++c)
                    {
                        bucket += mMoveCounters[moveCounterIndex(src, dst, lc, static_cast<MoveCause>(c))];
                    }
                }
            }
        }
        return result;
    }

    //! Whether `level` holds pages of this pool group / layer group. False for the groups named in
    //! KVCacheManagerConfig::levelSkippedLayerGroups: they have no slots there and their pages pass it by.
    [[nodiscard]] bool holdsPoolGroup(CacheLevel level, PoolGroupIndex pgIdx) const
    {
        auto const& skipped = mSkippedPoolGroups.at(level);
        return skipped.empty() || !skipped.at(pgIdx);
    }

    //! std::out_of_range for a level or a layer group that does not exist.
    [[nodiscard]] bool holdsLayerGroup(CacheLevel level, LifeCycleId lifeCycle) const
    {
        if (lifeCycle < LifeCycleId{0} || lifeCycle >= numLifeCycles())
        {
            throw std::out_of_range("no layer group " + std::to_string(lifeCycle.value()));
        }
        return mSkippedPoolGroups.at(level).empty() || holdsPoolGroup(level, getPoolGroupIndex(level, lifeCycle));
    }

    [[nodiscard]] bool skipsAnyPoolGroup(CacheLevel level) const
    {
        return !mSkippedPoolGroups.at(level).empty();
    }

    //! Whether a cold level keeps its slots in remote memory (RemoteCacheTierConfig).
    [[nodiscard]] bool hasRemoteLevel() const noexcept
    {
        return mHasRemoteLevel;
    }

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
        SlotId srcSlotId, CUstream stream);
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

    //! Installs (or, with an empty hook, removes) the host-drop hook and returns the previous one, so the caller can
    //! destroy it outside the manager's API lock. Inert until set; KvCacheManager::shutdown() removes it. The hook
    //! runs on the evicting thread under the exclusive API lock: it must not call back into the manager.
    [[nodiscard]] HostDropHook setHostDropHook(HostDropHook hook)
    {
        std::swap(mHostDropHook, hook);
        return hook;
    }

    [[nodiscard]] bool hasHostDropHook() const noexcept
    {
        return static_cast<bool>(mHostDropHook);
    }

    //! Switches the last host level to the asynchronous hand-off: each dropped committed page is copied into a pinned
    //! ring on a dedicated stream and queued for drainHostDrops(); no hook runs on the evicting thread. The ring is
    //! allocated on the first call (at most `ringBytes`, at least 16 slots), and a repeated call must pass the same
    //! arguments. `preferKernel=false` forces the host-callback copy. With `lossless.enabled`, a full ring makes the
    //! evicting call wait for releaseHostDropSlots(), within HostDropLosslessConfig::maxWaitS, instead of dropping.
    //!
    //! Teardown closes the ring: nothing more is drained, undrained records move from handed to ringFull, and late
    //! releases are ignored. It waits up to kHostDropTeardownMaxWaitS for drained slots, and leaks the ring if the
    //! consumer still holds some.
    HostDropRingInfo setUpHostDropRing(
        size_t ringBytes, bool preferKernel, HostDropLosslessConfig const& lossless = HostDropLosslessConfig{});
    //! Ring records whose copies have completed, oldest first; a batch is never split. Empty once the ring is closed or
    //! KVCM2 is poisoned.
    std::vector<HostDropRingRecord> drainHostDrops(size_t maxRecords);
    //! Takes back drained records that never reached the consumer (e.g. a failed conversion), freeing their slots and
    //! counting their pages in ringFull instead of handed.
    void returnUndeliveredHostDrops(std::vector<HostDropRingRecord> const& records);
    //! Returns drained ring slots to the free list, each once; otherwise nothing is released and this throws. A
    //! consumer must not take the manager's lock between drainHostDrops() and this call, since a lossless wait holds
    //! it.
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

    friend class KvCacheManager;
    friend class Page;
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

    // lockLevel() with a read-in-place level configured.
    [[nodiscard]] CacheLevel _inPlaceLockLevel(Page const& page) const;

    //! Pages on their way to a level that the eviction recursion has not reached yet and that is not the next
    //! level of the chain being served: a page that takes its own pressure target, and the pages of a chain while
    //! a shallower level is served first. Owned by whoever owns `fallenPages` (it outlives the rollback guards, as
    //! `keepAlive` does). Stays empty, and allocates nothing, until a victim names a pressure target.
    struct FallThroughPages
    {
        TypedVec<CacheLevel, PagesByLifeCycle> waiting; //!< [level][life cycle]; sized when the first page waits
        size_t numWaiting = 0;
    };

    void _prepareFreeSlots(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& requirements,
        MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder,
        std::optional<LocalityDomainId> localityDomainId = std::nullopt);
    //! `keepAlive` collects the pages each level accepts for migration. A frame's own containers die as an exception
    //! unwinds it, before the rollback guards of the frames above run; whoever owns `keepAlive` keeps those pages
    //! alive until then, so that the guards can put them back. `detours`: see FallThroughPages.
    void _prepareFreeSlots(TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>>& goals, CacheLevel lvlId,
        PagesByLifeCycle& fallenPages, std::vector<SharedPtr<Page>>& keepAlive, FallThroughPages& detours,
        MigrationRecorder const& migrationRecorder = {}, DropRecorder const& dropRecorder = {},
        std::optional<LocalityDomainId> localityDomainId = std::nullopt);

    //! Where the pages leaving `level` go, called once per level of an eviction, after its victims are chosen.
    //! `fallenPages`: the pages evicted from `level` and the pages that passed it by; `successor`: the level's
    //! pressure successor (nullopt when the pages stop here). A page evicted from `level` itself that names a
    //! pressure target for which the row of `level` has a pressure entry leaves `fallenPages` and waits in
    //! `detours` for that level; every other page keeps the successor. Returns the level to serve next: the
    //! shallowest of the successor and the levels where pages wait (levels are served in index order, so every
    //! level is planned before any page moves and the eviction stays one transaction). When that is not the
    //! successor, the pages for the successor wait too.
    [[nodiscard]] std::optional<CacheLevel> _routeFallThrough(CacheLevel level, std::optional<CacheLevel> successor,
        PagesByLifeCycle& fallenPages, FallThroughPages& detours);

    //! The pages that waited for `level` join `fallenPages` (behind the pages of the chain being served).
    void _takeWaitingPages(CacheLevel level, PagesByLifeCycle& fallenPages, FallThroughPages& detours);

    std::optional<std::vector<Slot>> _batchedMigrate(CacheLevel dstLevel, CacheLevel srcLevel,
        std::vector<SharedPtr<Page>> const& srcPages, bool updateSrc, MigrationRecorder const& migrationRecorder = {},
        bool defrag = false, std::optional<LocalityDomainId> dstLocalityDomainId = std::nullopt,
        MoveCause cause = MoveCause::kPressure);

    [[nodiscard]] size_t moveCounterIndex(
        CacheLevel srcLevel, CacheLevel dstLevel, LifeCycleId lifeCycle, MoveCause cause) const
    {
        TLLM_CHECK(srcLevel >= CacheLevel{0} && srcLevel < numCacheLevels() && dstLevel >= CacheLevel{0}
            && dstLevel < numCacheLevels() && lifeCycle >= LifeCycleId{0} && lifeCycle < numLifeCycles());
        return ((toSizeT(srcLevel) * toSizeT(numCacheLevels()) + toSizeT(dstLevel)) * toSizeT(numLifeCycles())
                   + toSizeT(lifeCycle))
            * kNumMoveCauses
            + static_cast<size_t>(cause);
    }

    void countDroppedPage(Page const& page) noexcept;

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
        PageIndexPair const* pageIndices, size_t numPages, CUstream stream);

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
    //! The client of a remote tier's rendezvous directory, created on first use; null for any other tier.
    SharedPtr<RemoteMemClient> remoteClientFor(CacheTierConfig const& tier);
    //! A hot-to-remote or remote-to-hot migration: the cold-page codec runs against the page-staging buffer and the
    //! remote level's client moves the bytes. Separate from the disk path.
    void submitRemoteHotMigration(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId batchingLayerGroupId,
        PageIndexPair const* pageIndices, size_t numPages, CUstream stream);
    //! A cold-to-cold migration where either side is a remote level, through the page-staging buffer. A failed
    //! transfer on the host throws RemoteMemError before any page is pointed at its new slot.
    void submitRemoteColdMigration(CacheLevel dstLevel, CacheLevel srcLevel, PoolGroupIndex dstPgIdx,
        PoolGroupIndex srcPgIdx, PageIndexPair const* pageIndices, size_t numPages, CUstream stream);

    template <typename Submit>
    bool submitColdPageCodec(PageIndexLocation location, PageIndexPair const* pageIndices, size_t numPages,
        CUstream stream, Submit&& submit);

    //! One cold page representation, shared by every level below the first of one precision class: its codec,
    //! what the codec said about each life cycle, and the pool groups that follow from it.
    struct ColdLayout
    {
        explicit ColdLayout(std::unique_ptr<IKvCacheColdPageCodec> c)
            : codec(std::move(c))
            , maxPageBytes(0)
        {
        }

        std::unique_ptr<IKvCacheColdPageCodec> codec;
        TypedVec<LifeCycleId, LayerGroupId> batchingLayerGroupIds;   // codec batching representative per life cycle
        TypedVec<LifeCycleId, PageIndexLocation> pageIndexLocations; // codec-selected index-array location
        TypedVec<LifeCycleId, size_t> pageBytesByLifeCycle;
        size_t maxPageBytes;
        LifeCyclePoolGroupMapping poolGroupMapping;
        TypedVec<PoolGroupIndex, SlotDesc> slotDescList;
        TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> slotSizeLists;
    };

    //! The layout of a level below the first.
    [[nodiscard]] ColdLayout& coldLayout(CacheLevel level)
    {
        return *mColdLayouts.at(static_cast<size_t>(mLevelFormat[level]));
    }

    [[nodiscard]] ColdLayout const& coldLayout(CacheLevel level) const
    {
        return *mColdLayouts.at(static_cast<size_t>(mLevelFormat[level]));
    }

    //! Constructor steps, one cold layout at a time.
    void queryColdLayout(ColdLayout& layout, TypedVec<PoolGroupIndex, PoolGroupDesc> const& gpuDescs);
    void checkColdLayoutBatching(ColdLayout const& layout) const;
    void groupColdLayout(ColdLayout& layout);
    //! Throws LogicError when pages cannot be converted between the two levels' representations.
    void checkMigrationSupported(CacheLevel dstLevel, CacheLevel srcLevel) const;
    //! Throws LogicError when the transition matrix does not let main's prefetch take the pair.
    void checkPrefetchAllowed(CacheLevel dstLevel, CacheLevel srcLevel) const;

    //! Encode hot pages (PageIndexPair::src) of `layerGroup` into cold pages at `dstBase` (PageIndexPair::dst), the
    //! cold level's base or a staging buffer; false if the codec rejects the batch.
    bool encodeColdPages(ColdLayout& layout, LayerGroupId layerGroup, void* dstBase, PageIndexPair const* pageIndices,
        size_t numPages, CUstream stream);
    //! The reverse of encodeColdPages: cold pages at `srcBase` (src) into hot pages (dst).
    bool decodeColdPages(ColdLayout& layout, LayerGroupId layerGroup, void const* srcBase,
        PageIndexPair const* pageIndices, size_t numPages, CUstream stream);

    PoolGroupBase& poolGroup(CacheLevel lvl, PoolGroupIndex pgIdx);

    LifeCyclePoolGroupMapping const& poolGroupMapping(CacheLevel level) const
    {
        TLLM_CHECK(level >= CacheLevel{0} && level < mSlotDescLists.size());
        // The levels below the first of one precision class share one encoded page layout and so one mapping.
        return level == kHotLevel ? mHotPoolGroupMapping : coldLayout(level).poolGroupMapping;
    }

    void recordMigration(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId lifeCycle, size_t numPages);
    void recordDroppedPages(std::vector<SharedPtr<Page>> const& pages, bool belowPriorityThreshold = false);
    void recordDroppedPage(Page const& page, bool belowPriorityThreshold = false);

    bool mEnableStats;
    int mTokensPerBlock;
    std::map<std::pair<CacheLevel, PoolGroupIndex>, StorageMovementStatistics> mMovementStats;
    LifeCycleRegistry const& mLifeCycles;
    std::shared_ptr<EventSink> mEventSink;
    Priority mColdTierOffloadMinPriority;
    LifeCyclePoolGroupMapping mHotPoolGroupMapping;
    // Level table: whether a format list was given, and the storage format ID of every level.
    bool mHasVirtualLevels{false};
    TypedVec<CacheLevel, CacheFormat> mLevelFormat;
    std::unordered_map<LayerId, std::vector<LifeCycleId>> mLayerToLifeCycleIds;

    // slot-to-page-index scale factors: [lcId][poolIdx]
    TypedVec<LifeCycleId, TypedVec<PoolIndex, int>> mSlotToPageIndices;

    // Max slot utilization fraction per lifecycle (across all layers in that lifecycle).
    TypedVec<LifeCycleId, Rational> mSlotUtilFracMax;

    // Whether SWA scratch reuse is enabled.
    std::optional<SwaScratchReuseConfig> mSwaScratchReuse;

    // One cold layout per precision class that has a level; each owns its codec (HIGH: the lossless default one,
    // LOW: the configured one) and outlives the storage and staging resources declared below. With the level
    // table off exactly one exists, built from the codec the manager was given, or the default one.
    std::vector<std::optional<ColdLayout>> mColdLayouts;

    // Host-drop hand-off; inert unless a connector installs a hook or sets up the ring.
    HostDropHook mHostDropHook;
    HostDropStats mHostDropStats;
    void _handOffDroppedPages(std::vector<SharedPtr<Page>> const& pages, CacheLevel level);
    //! Hands off the committed host pages that eviction is about to drop from `level`, waiting for ring slots when the
    //! ring is lossless and `mayWait`, and marks every page handled so its destruction does not hand it off again. The
    //! pages must be droppable and still hold their slots.
    void _handOffEvictedPages(std::vector<SharedPtr<Page>> const& pages, CacheLevel level, bool mayWait);
    //! _handOffEvictedPages() for `pages` alone, without the pages their destruction prunes.
    void _handOffPages(std::vector<SharedPtr<Page>> const& pages, CacheLevel level, bool mayWait);
    //! Droppable committed host pages that destroying `pages` frees with them: destroying a page whose life cycle
    //! requires prefix coverage removes its block's subtree, and the other pages of those blocks are freed unlinked,
    //! where no hand-off can see them. Excludes pages already handed off.
    [[nodiscard]] std::vector<SharedPtr<Page>> _pagesPrunedWith(std::vector<SharedPtr<Page>> const& pages) const;
    //! `mayWait` allows the lossless hand-off to wait for released slots; a page destroyed outside eviction passes
    //! false, since its destructor may run anywhere.
    void _queueHostDrops(std::vector<Page*> const& pages, CacheLevel level, bool mayWait);
    //! Waits for `want` free ring slots within the lossless waiting budget. Returns with `lock` held.
    void _waitForHostDropSlots(std::unique_lock<std::mutex>& lock, size_t want);
    //! Lossless waiting budget left at `atNs`: maxWait less the waiting inside [atNs - 2 x maxWait, atNs]. Prunes
    //! older waits. The caller holds mHostDropMutex.
    [[nodiscard]] int64_t _hostDropWaitBudgetNs(int64_t atNs);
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

    //! Arguments of the setUpHostDropRing() call that allocated the ring; a repeated call must match them.
    struct HostDropRingRequest
    {
        size_t ringBytes = 0;          //!< Requested ring size.
        bool preferKernel = false;     //!< Requested copy path.
        HostDropLosslessConfig config; //!< Requested lossless configuration.
    };

    std::mutex mHostDropMutex; //!< Guards the ring state below; never held while waiting for the API lock.
    std::unique_ptr<StaticHostMem> mHostDropRing;       //!< The pinned ring; null until set up.
    HostDropRingRequest mHostDropRequest;               //!< What the ring was set up with.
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
    std::atomic<bool> mHostDropAsync{false};            //!< Whether the ring, rather than the hook, takes drops.
    bool mHostDropLossless = false;                     //!< Lossless hand-off enabled.
    int64_t mHostDropMaxWaitNs = 0;                     //!< Lossless waiting budget per window.
    size_t mHostDropMinChunk = 0;                       //!< Slots a lossless wait asks for.
    std::deque<std::pair<int64_t, int64_t>> mHostDropWaitSpans; //!< Recent lossless waits, as [start, end) in ns.
    bool mHostDropClosing = false; //!< Set by teardown: nothing more is drained, and releases are lenient.
    std::condition_variable mHostDropSlotsFreed; //!< Signalled when slots are released or the ring goes away.

    // Optional model-sized page staging is owned here and borrowed by CopyEngine.
    std::unique_ptr<StagingBufferManager> mPageStagingManager;
    std::unique_ptr<CopyEngine> mCopyEngine;
    // One remote-memory client per rendezvous directory, shared by this manager's levels that name it. The page
    // staging buffer is registered with each and deregistered before the staging is freed.
    std::vector<SharedPtr<RemoteMemClient>> mRemoteClients;

    //! A host-concluded remote transfer that had not quiesced by its deadline, and the staging lease it may still
    //! access: kept out of use until it quiesces (reapQuiescedRemoteTransfers), leaked with its client at teardown
    //! if it never does.
    struct UnquiescedRemoteTransfer
    {
        std::unique_ptr<RemoteTransferAttempt> attempt;
        std::unique_ptr<StagingBuffer> staging;
        RemoteMemClient* client;
    };

    std::vector<UnquiescedRemoteTransfer> mUnquiescedRemoteTransfers;
    bool mHasRemoteLevel = false;
    // Who may take each ordered pair of levels (virtualLevels.h). Always built.
    LevelTransitionMatrix mTransitions;
    // Per life cycle: whether it is of the kind that is read at the read-in-place level (all false without one).
    TypedVec<LifeCycleId, bool> mReadInPlaceKind;
    // Pages by (source, destination, the page's own life cycle, cause); dropped pages by (level, life cycle).
    // Plain counters, read without the manager lock.
    std::vector<uint64_t> mMoveCounters;
    std::vector<uint64_t> mDropCounters;
    // Whether any page was ever given a pressure target of its own, or a layer group has one (below). Until then the
    // eviction path does not look for one (and is, statement by statement, the path without the feature).
    bool mPressureTargetsInUse{false};
    // Per level: where its evicted pages fall (the kPressure / kBoth entry of its row of mTransitions), and whether
    // some level later in that chain still takes pages (all of them, until remote levels fail).
    LevelSuccessors mEvictNext;
    TypedVec<CacheLevel, bool> mHasLiveSuccessor;
    // Per level: the pool groups that hold no pages there (levelSkippedLayerGroups); an empty list = none.
    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, bool>> mSkippedPoolGroups;
    // Per level and life cycle: the kPagePressure destination its pages take from that level when the successor
    // holds no slots of it (pressureTarget); nullopt = the chain.
    TypedVec<CacheLevel, TypedVec<LifeCycleId, std::optional<CacheLevel>>> mLayerGroupPressureTargets;

    [[nodiscard]] std::optional<CacheLevel> layerGroupPressureTarget(CacheLevel level, LifeCycleId lifeCycle) const
    {
        return mLayerGroupPressureTargets.empty() ? std::nullopt : mLayerGroupPressureTargets.at(level).at(lifeCycle);
    }

    //! Slot floors and fixed slot counts of a level below the first: one slot at least per pool group, none at
    //! all (fixed at 0) for a skipped one. The fixed list is empty when the level skips nothing.
    [[nodiscard]] TypedVec<PoolGroupIndex, SlotCount> coldMinSlots(CacheLevel level) const;
    [[nodiscard]] FixedSlotCounts coldFixedSlots(CacheLevel level) const;
    // Pages moved by each conversion, by the page's own layer group (atomic for lock-free snapshot reads).
    std::array<std::unique_ptr<std::atomic<uint64_t>[]>, kNumLevelConversions> mConversionPages;
    size_t mConversionPageCount{0};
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

    struct RetainedCopy
    {
        Page* page;
        CacheLevel level;
        PoolGroupIndex pgIdx;
        Slot slot;
        // Set while a fallen page is about to take this slot back, so reclaiming skips it.
        bool reserved;
        // The write-through that made this copy, while it may still be running; promoted if an eviction takes the
        // copy back before it finishes. Null for copies kept after a restore.
        std::shared_ptr<BackgroundDiskWrites const> write;
    };

    using RetainedCopyList = std::list<RetainedCopy>;

    void addRetainedCopy(Page& page, CacheLevel level, PoolGroupIndex pgIdx, Slot slot,
        std::shared_ptr<BackgroundDiskWrites const> write = nullptr);
    //! Takes \p page's retained copy at \p level back as its slot. If the copy's write is still running, it is
    //! promoted to a required write; the slot's ready event orders the page after it.
    [[nodiscard]] std::optional<Slot> takeRetainedCopy(Page const& page, CacheLevel level);
    //! Whether \p page has a reusable retained copy at \p level: its write is still running, or has finished
    //! without error. A copy whose write failed is released instead. A running write that later fails leaves the
    //! page where a failed required write would.
    bool validateRetainedCopy(Page const& page, CacheLevel level);
    bool reserveRetainedCopy(Page const& page, CacheLevel level, bool reserve) noexcept;
    void releaseRetainedCopies(CacheLevel level, PoolGroupIndex pgIdx, SlotCount count);
    void releaseAllRetainedCopies(std::optional<CacheLevel> level);
    void eraseRetainedCopy(RetainedCopyList::iterator iter);

    TypedVec<CacheLevel, bool> mKeepCopyAfterRestoreAt;   // per level: keepCopyAfterRestore of that disk tier
    TypedVec<CacheLevel, float> mProtectedCopyFractionAt; // per level: protectedCopyFraction of that disk tier
    TypedVec<CacheLevel, bool> mReadInPlaceLevels;        // isReadInPlaceLevel()
    std::vector<CacheLevel> mReadInPlaceLevelList;        // readInPlaceLevels()
    //! Retained copies the pool group may hold ahead of pages whose only copy is at \p level.
    [[nodiscard]] SlotCount protectedCopyShare(CacheLevel level, PoolGroupIndex pgIdx) const;
    // Oldest first.
    RetainedCopyList mRetainedCopies;
    std::unordered_map<Page const*, RetainedCopyList::iterator> mRetainedByPage;
    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>> mNumRetainedCopies;
    DiskCopyCounters mDiskCopyCounters; // `retained` is filled in by diskCopyCounters()

    // Write-through: pages evicted GPU -> host are also copied to free disk slots as retained copies, as background
    // writes. It never evicts or reclaims anything to make room.
    void writeThroughToDisk(CacheLevel hostLevel, std::vector<SharedPtr<Page>> const& pages);
    // Completion event of a write-through still reading this host page, or a null event. The caller waits for it,
    // so a pending write is promoted to a required one.
    [[nodiscard]] CachedCudaEvent pendingDiskWrite(Page const& page) const;
    // If the copy's write is still in flight, promote it to a required write (something is about to wait for it) and
    // return true.
    bool promoteIfPending(RetainedCopy const& copy) const;
    bool mDiskWriteThrough{false};              // any disk tier writes through
    TypedVec<CacheLevel, bool> mWriteThroughAt; // per level: writeThrough of that disk tier
};

//! RAII guard that keeps pages out of the eviction queue across an allocation or transfer.
//! Destructor returns still-evictable pages to the queue unless release() transfers ownership to a formal lock.
class EvictionLock
{
public:
    explicit EvictionLock(StorageManager& storage) noexcept
        : mStorage(storage)
    {
    }

    ~EvictionLock() noexcept;

    EvictionLock(EvictionLock const&) = delete;
    EvictionLock& operator=(EvictionLock const&) = delete;

    void lock(SharedPtr<Page> page);
    void unlock();

    void release() noexcept
    {
        mPages.clear();
    }

private:
    StorageManager& mStorage;
    std::vector<SharedPtr<Page>> mPages;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
