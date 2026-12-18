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

#include "kv_cache_manager_v2/blockRadixTree.h"
#include "kv_cache_manager_v2/coldPageCodec.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/config.h"
#include "kv_cache_manager_v2/eventSink.h"
#include "kv_cache_manager_v2/kvCache.h"
#include "kv_cache_manager_v2/lifeCycleRegistry.h"
#include "kv_cache_manager_v2/movingAverage.h"
#include "kv_cache_manager_v2/stats.h"
#include "kv_cache_manager_v2/storageManager.h"
#include "kv_cache_manager_v2/utils/poison.h"
#include "kv_cache_manager_v2/utils/reentrantSharedMutex.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

class ReturnSlotReserve;

// ---------------------------------------------------------------------------
// ExpandedBuffer / AggregatedPageDesc — returned by getAggregatedPages().
// ---------------------------------------------------------------------------
struct ExpandedBuffer
{
    BufferId id;
    int expansion; // expansion factor (tokens_per_block / tokens_per_block_override)
};

struct AggregatedPageDesc
{
    MemAddress base;                     // pool base address + buffer offset
    size_t size;                         // byte span of this aggregated buffer group
    size_t stride;                       // slot size (bytes per slot in the pool group)
    LifeCycleId layerGroupId;            // pool group / life-cycle id
    std::vector<ExpandedBuffer> buffers; // constituent buffers in offset order
};

// ---------------------------------------------------------------------------
// ScratchDesc — scratch metadata for one layer group of one sequence.
// Scratch blocks store ephemeral KV data using shared coalesced slots.
// Mirrors _kv_cache_manager.py::ScratchDesc.
// ---------------------------------------------------------------------------
struct ScratchDesc
{
    HalfOpenRange<BlockOrdinal> range; // block ordinal range [beg, end)
    std::vector<int> slotIds;          // scratch slot IDs, length = ceil(numScratchBlocks / scale)

    explicit operator bool() const noexcept
    {
        return static_cast<bool>(range);
    }
};

// ---------------------------------------------------------------------------
// PageIndexConverter — convert base page index → kernel page indices.
// ---------------------------------------------------------------------------
struct PageIndexConverter
{
    int scale;
    int expansion;
    int layerOffset = 0;          // sub-page offset within coalesced slot
    int scratchPagesPerBlock = 1; // sub-pages per block for scratch allocation

    // Convert a sequence of base page indices to per-layer page indices.
    // indexMode: SHARED (default) or PER_LAYER. When scratch is active, must be PER_LAYER.
    // scratch: optional scratch descriptor from KvCache::getScratchDesc().
    // Mirrors _kv_cache_manager.py::PageIndexConverter.__call__.
    std::vector<int> operator()(std::vector<int> const& baseIndices,
        std::optional<PageIndexMode> indexMode = std::nullopt, ScratchDesc const* scratch = nullptr) const;

    // Backward-compatible single-index overload.
    std::vector<int> operator()(int baseIndex) const;
};

// ---------------------------------------------------------------------------
// KvCacheManager — top-level KV cache manager.
// Mirrors Python's KVCacheManager.
// ---------------------------------------------------------------------------
class KvCacheManager : public std::enable_shared_from_this<KvCacheManager>
{
public:
    // coldPageCodec is consumed when construction is invoked, including when construction throws; nullptr selects
    // the default lossless codec.
    explicit KvCacheManager(KVCacheManagerConfig const& config, std::shared_ptr<EventSink> eventSink = nullptr,
        std::unique_ptr<IKvCacheColdPageCodec> coldPageCodec = nullptr);
    ~KvCacheManager();

    KvCacheManager(KvCacheManager const&) = delete;
    KvCacheManager& operator=(KvCacheManager const&) = delete;

    // ---- Lifecycle --------------------------------------------------------

    void shutdown();

    // Number of not-yet-destroyed managers in this process. A manager counts from the start of its
    // construction, so one whose constructor throws is counted for the duration of that attempt.
    [[nodiscard]] static uint32_t numLiveManagers() noexcept;

    // Clear all reusable (committed) blocks from the radix tree.
    void clearReusableBlocks();

    // A handed-off chain leaves the reuse tree (no existing path calls this). For the blocks in
    // [beg, end) of each range (`blockRanges` = beg0, end0, beg1, end1, ...) along the full-block
    // token path of `tokens` under `reuseScope`, every life cycle's committed page that no request
    // holds is dropped now: its slot goes back to the pool and the tree is pruned as on eviction.
    // Dropping a full-attention (or sink) page removes its block's whole subtree, so every chain
    // below that block leaves the tree too; a caller that keeps a shared prefix starts its ranges
    // after it. A page a request holds stays with the request (counted `held`).
    struct CommittedDropCounts
    {
        int matchedBlocks{0};
        int dropped{0};
        int held{0};
        int unqueued{0};
    };

    CommittedDropCounts dropCommittedBlocks(
        ReuseScope const& reuseScope, TokenSpan tokens, bool knownNoDigest, std::vector<int> const& blockRanges);

    // For blocks [beg, end) of blockRanges along the same path, every life cycle's committed page takes priority
    // `priority`: a queued page is requeued under it (its LRU place among that priority's pages: now), a page a
    // request holds keeps it for when it is released. A block whose page is gone (evicted, or its slot borrowed)
    // is only counted among matched blocks. Counts: matched_blocks, requeued, held, unqueued, unchanged.
    struct CommittedPriorityCounts
    {
        int matchedBlocks{0};
        int requeued{0};
        int held{0};
        int unqueued{0};
        int unchanged{0};
    };

    CommittedPriorityCounts reprioritizeCommittedBlocks(ReuseScope const& reuseScope, TokenSpan tokens,
        bool knownNoDigest, std::vector<int> const& blockRanges, Priority priority);

    // External pages: GPU slots lent to an owner outside the radix tree and the KvCaches (ExternalPage in page.h,
    // StorageManager::borrowExternal and friends). Each takes the exclusive API lock. No other path calls them.
    std::vector<uint64_t> borrowExternalPages(
        LifeCycleId lifeCycle, int count, Priority priority, Priority floor, CudaStream stream);
    std::vector<bool> holdExternalPages(std::vector<uint64_t> const& tags);
    int unholdExternalPages(std::vector<uint64_t> const& tags, Priority priority, CudaStream stream);
    int releaseExternalPages(std::vector<uint64_t> const& tags, CudaStream stream);
    std::vector<uint64_t> takeRevokedExternalPages();
    std::vector<int64_t> externalPageSlotIds(std::vector<uint64_t> const& tags);
    int numExternalPages() const;
    // Pages of the hot pool group of `lifeCycle` queued for eviction below `bound` (StorageManager::numEvictableBelow):
    // with the free slots, what borrowExternalPages at floor `bound` may take.
    int numEvictablePagesBelow(LifeCycleId lifeCycle, Priority bound) const;
    // The generation words of the slots of the hot pool group of `lifeCycle` (StorageManager::externalGenerations):
    // (host address, number of slots).
    std::pair<uintptr_t, int64_t> externalPageGenerations(LifeCycleId lifeCycle);

    // ---- KvCache creation -------------------------------------------------

    // Create a new KvCache. Returned cache is SUSPENDED; call resume() with a stream.
    // input_tokens:         optional sequence to match against existing cached blocks.
    // priorityCb:           optional priority override per block.
    // expectedPromptLength: full prompt token count marking the prefill->generation boundary.
    //                       Beam expansion shares blocks entirely before this boundary and
    //                       copies the writable tail into each additional beam. For beam search,
    //                       pass the actual prompt length if inputTokens is absent or shortened
    //                       for reuse matching. Defaults to non-empty inputTokens.size(); without
    //                       either value, beam expansion uses a zero shared-prefix boundary.
    //                       Once historyLength reaches it, later capacity growth is also recorded
    //                       as generation-phase allocation stats.
    // textOnly:             per-sequence override of the text-only (digest-free) guarantee;
    //                       nullopt inherits the manager config default.
    // enableRequestStats:   collect request-local allocation and reuse statistics even when
    //                       manager-level statistics are disabled.
    // inputTokens is a non-owning view; the caller must keep the underlying buffer alive for the
    // duration of the call (matching reads it but never stores it).
    std::shared_ptr<KvCache> createKvCache(ReuseScope reuseScope = {}, TokenSpan inputTokens = {},
        std::optional<RequestIdType> id = std::nullopt, KvCache::PriorityCb priorityCb = {},
        std::optional<int> expectedPromptLength = std::nullopt, std::optional<bool> textOnly = std::nullopt,
        bool enableRequestStats = false);

    // knownNoDigest: from external text_only knowledge, never a scan (see Hasher::update).
    // Defaults false (safe: the scanning path is taken).
    BlockRadixTree::ReuseMatch matchReuse(
        ReuseScope const& reuseScope, TokenSpan inputTokens, bool knownNoDigest = false) const;
    int probeReuse(ReuseScope reuseScope = {}, TokenSpan inputTokens = {}, bool knownNoDigest = false) const;

    // Read-only, advisory key of the first full block past the reusable prefix.
    // Uses the same fresh, window-aware match as probeReuse without acquiring pages.
    std::optional<BlockKey> probeFirstNewBlockKey(
        ReuseScope reuseScope = {}, TokenSpan inputTokens = {}, bool knownNoDigest = false) const;

    //! One shared-lock match walk that also reports the depth the walk would reach with away blocks (see
    //! chainAway.h) read as present, and the first away block on the raw token path with its handle's tag.
    BlockRadixTree::AwayMatch probeAway(
        ReuseScope reuseScope = {}, TokenSpan inputTokens = {}, bool knownNoDigest = false) const;

    //! A reserve of free GPU slots for returns of moved chains, for the single movable full-attention life cycle;
    //! nullptr when the model has none (moveableFullAttentionLifeCycle). Destroy it before shutdown().
    std::shared_ptr<ReturnSlotReserve> createReturnSlotReserve(SlotCount targetSlots);

    // ---- Memory pool queries -----------------------------------------------

    // Base address of the memory pool. When indexMode is PER_LAYER, returns pool group base
    // (without per-layer offset). When SHARED, returns per-layer base (with offset baked in).
    MemAddress getMemPoolBaseAddress(
        LayerId layerId, DataRole role, std::optional<PageIndexMode> indexMode = std::nullopt) const;

    int getPageStride(LayerId layerId, DataRole role) const;
    size_t getPageIndexUpperBound(LayerId layerId, DataRole role) const;

    // Whether this buffer belongs to a sparse-attention lifecycle. Unknown buffers throw.
    bool isSparse(LayerId layerId, DataRole role) const;

    // Scale factor: base_page_index * scale → kernel page index.
    int getPageIndexScale(LayerId layerId, DataRole role) const;

    // Composite converter (scale + expansion).
    PageIndexConverter getPageIndexConverter(LayerId layerId, DataRole role) const;

    // Group a set of BufferIds into contiguous AggregatedPageDesc descriptors.
    // Mirrors Python's KVCacheManager.get_aggregated_pages().
    std::vector<AggregatedPageDesc> getAggregatedPages(std::vector<BufferId> const& buffers) const;

    TypedVec<PoolGroupIndex, PoolGroupDesc> poolGroupDescs() const;

    // ---- Query / info ------------------------------------------------------

    int tokensPerBlock() const noexcept;
    bool enablePartialMatch() const noexcept;

    // Partial commit is independent of partial matching so beam search can
    // retain full-block reuse without publishing a writable prompt tail.
    bool enablePartialCommit() const noexcept;

    bool commitMinSnapshot() const noexcept
    {
        return mConfig.commitMinSnapshot;
    }

    // Deployment-level text-only guarantee (see KVCacheManagerConfig::textOnly).
    bool textOnly() const noexcept
    {
        return mConfig.textOnly;
    }

    bool isSwaScratchReuseEnabled() const noexcept
    {
        return mConfig.enableSwaScratchReuse();
    }

    // Whether managed KV caches support the given page index mode.
    // Returns true/false for a definitive answer, nullopt for per-instance check.
    std::optional<bool> supportsIndexMode(PageIndexMode mode) const;

    bool allowSeqRebasing() const noexcept
    {
        return true;
    }

    int numLayers() const noexcept;

    std::vector<LayerId> layerIds() const;
    LayerGroupId getLayerGroupId(LayerId layerId) const;

    // Layer grouping: layers with the same lifecycle share pool allocation.
    // NOTE: the iteration order of the layer lists (and of the groups) is NOT
    // part of the API contract and may differ across backends/runs. Do not rely
    // on it to infer buffer/pool memory order — query poolGroupDescs()
    // (PoolGroupDesc::pools[i].baseAddress + coalescedBuffers) for that.
    TypedVec<LayerGroupId, std::vector<LayerId>> layerGrouping() const;

    // Iterator over all buffer identifiers. Mirrors Python's all_buffer_ids property.
    std::vector<BufferId> allBufferIds() const;

    // Sorted by CacheLevel from warm to cold. Mirrors Python's cache_tier_list property.
    TypedVec<CacheLevel, CacheTier> cacheTierList() const;

    // Get the max possible sequence length limited by GPU memory pools.
    // Mirrors Python's clamp_max_seq_len_for_mem().
    int clampMaxSeqLenForMem(int batchSize, int tokenNumUpperBound) const;

    // ---- Resize -----------------------------------------------------------

    bool resize(CacheLevel level, size_t quota, bool bestEfforts = false);
    size_t getQuota(CacheLevel level) const;

    // ---- Statistics -------------------------------------------------------

    // Independent per-pool values sampled together under the shared API lock.
    TypedVec<PoolGroupIndex, StorageStatistics> getStorageStatistics(CacheLevel cacheLevel = kHotLevel) const;
    // Pool-group numbering is level-specific; cold grouping can differ from the hot layout.
    TypedVec<LifeCycleId, PoolGroupIndex> getLifeCyclePoolGroupIndices(CacheLevel cacheLevel = kHotLevel) const;

    // Internal commit* and recordDiskPrefetchBlocks helpers require the caller's exclusive API lock.
    void commitStats(KVCacheStatsDelta const& stats, IterationStatsByLifeCycle const& iterationStatsByLifeCycle = {});
    KVCacheStatsDelta getCommittedStats() const;
    IterationStatsByLifeCycle getAndResetIterationStats();
    PeakBlockStatsByPoolGroup getAndResetIterationPeakBlockStats(CacheLevel cacheLevel);
    // Drain every level at once. The peaks are already tracked as one per-level record, so a
    // caller that wants all of them should not take that record apart one level at a time.
    PeakBlockStatsByCacheLevel getAndResetIterationPeakBlockStatsByLevel();

    void commitSsmSnapshotIterationStats(SsmSnapshotIterationStatsByLifeCycle const& statsByLifeCycle);
    SsmSnapshotIterationStatsByLifeCycle getAndResetSsmSnapshotIterationStats();

    // Per-cache-level split of the reuse block counts, committed alongside the scalar
    // iteration stats so both views cover exactly the same requests.
    void commitReusedBlocksByLevel(ReusedBlocksByLevelByLifeCycle const& byLifeCycle);
    ReusedBlocksByLevelByLifeCycle getAndResetIterationReusedBlocksByLevel();

    // Count one ACTIVE->SUSPENDED transition for the current iteration window.
    void recordRequestSuspended();
    // Count one preemption recovery for the current iteration window. Only a
    // previously-ACTIVE cache that was suspended and then successfully resumed
    // counts; a freshly-created cache is activated by its first resume(), but
    // that is an admission, not a recovery, and is not counted.
    void recordRequestResumed();
    // Add the blocks a prefetch call actually migrated off disk in the current iteration window.
    // Independent of reuse-hit attribution, which asks where matched tokens lived rather than
    // what a prefetch moved.
    void recordDiskPrefetchBlocks(int64_t numBlocks);
    // Return the number of disk-prefetched blocks since the last drain and reset it.
    int64_t getAndResetIterationDiskPrefetchBlocks();
    // Accumulate a request's initial current-residency cached-token attribution, indexed by cache
    // level, into the current iteration window. Committed alongside the scalar iteration stats so
    // both views cover exactly the same requests.
    void commitCachedTokensByLevel(CountsByLevel const& counts);
    // Return the per-cache-level cached-token counts accumulated since the last drain and reset
    // them.
    CountsByLevel getAndResetIterationCachedTokensByLevel();
    // Return {suspended, resumed} counts since the last drain and reset them.
    // Both counters track the same population, so the running
    // (suspended - resumed) total is the number of requests still parked in
    // the SUSPENDED state.
    std::pair<int64_t, int64_t> getAndResetIterationSuspendResumeStats();

    //! Cumulative counters of pages demoted by ChainDemoteHandle::demote(): destroyed while demoted, and
    //! rescued by a hold or a re-commit. Takes the shared API lock.
    [[nodiscard]] StorageManager::DemotionStats demotionStats() const;

    //! Counters of the remote host tier (level -1 when none is configured), plus the cumulative cached tokens
    //! matched at that level. Lock-free, and safe to call after shutdown (see StorageManager::remoteHostStats()).
    struct RemoteHostTierStats
    {
        StorageManager::RemoteHostStats storage;
        uint64_t hitTokens = 0;
    };

    [[nodiscard]] RemoteHostTierStats remoteHostTierStats() const noexcept;

    //! Adds cached tokens a reuse match found at the remote host level. Called when the match is made, whether or
    //! not stats are enabled (so the remote hit count can be read with iteration stats off). Lock-free.
    void recordRemoteHostHitTokens(int64_t numTokens) noexcept;

    //! Reserved address ranges (base, bytes) of the remote host tier; empty without one.
    [[nodiscard]] std::vector<std::pair<MemAddress, size_t>> remoteHostAddressRanges() const;

    // ---- Store level ----------------------------------------------------------
    //
    // A store level (DiskCacheTierConfig::store) is the last level, directly below the local host level, whose slots
    // are objects of an external store. It cannot move a page until its IO table (storeLevelIo.h) is attached.

    //! Attach the IO table (storeLevelIo.h) of the store level: checks abiVersion/structBytes, self-tests the
    //! completion ring, registers every host-level pool range and the page staging range (registerMemory), then calls
    //! configure() with the store level's pool-group slot bytes and slot counts. Throws std::invalid_argument without a
    //! store level or when one is attached; std::runtime_error("store level: <step> failed with <code>") on a non-zero
    //! table answer (ranges registered so far are unregistered first).
    void attachStoreLevelIo(std::uintptr_t table);
    //! Waits until every enqueued op was submitted and the table drained (timeoutS), then unregisters every range.
    //! Throws std::runtime_error if ops remain. Idempotent. Called by shutdown() after clearReusableBlocks().
    void detachStoreLevelIo(double timeoutS = 120.0);
    //! Keep at least `bytes` free in `level` (split by the level's current pool-group byte ratio), evicting its LRU
    //! pages one level down; returns the slots evicted. Capped by the evictable pages (never throws OutOfPagesError).
    SlotCount keepFreeBytes(CacheLevel level, size_t bytes);
    //! Store level counters plus the IO table's stats (level -1 without a store level). Takes no API lock.
    [[nodiscard]] StoreLevelStatsAll storeLevelStats() const noexcept;

    void markStatsDirty(std::optional<RequestIdType> kvCacheId);
    void clearStatsDirty(std::optional<RequestIdType> kvCacheId);
    std::unordered_set<RequestIdType> getDirtyStatsKvCacheIds() const;
    void markStatsExcluded(std::optional<RequestIdType> kvCacheId);
    void clearStatsExcluded(std::optional<RequestIdType> kvCacheId);
    bool isStatsExcluded(std::optional<RequestIdType> kvCacheId) const;

    // Mirrors Python's need_adjustment property and adjust() method.
    // All KvCaches must be suspended before calling adjust().
    bool needAdjustment() const;
    void adjust();

    // ---- Internals used by KvCache ----------------------------------------

    StorageManager& storage() noexcept
    {
        return *mStorage;
    }

    KVCacheManagerConfig const& config() const noexcept
    {
        return mConfig;
    }

    LifeCycleRegistry const& lifeCycles() const noexcept
    {
        return mLifeCycles;
    }

    BlockRadixTree& radixTree() noexcept
    {
        return *mRadixTree;
    }

    std::shared_ptr<EventSink> const& eventSink() const noexcept
    {
        return mEventSink;
    }

    // Called by KvCache constructor/destructor.
    void registerKvCache(KvCache* kvc);
    void unregisterKvCache(KvCache* kvc);

    // Moving-average updates from closed KvCaches.
    void updateAvgReusedLength(double v)
    {
        mAvgReusedLength.update(v);
    }

    void updateAvgSqrCapacity(double v)
    {
        mAvgSqrCapacity.update(v);
    }

    void updateAvgSqrHistoryLength(double v)
    {
        mAvgSqrHistoryLength.update(v);
    }

    void updateAvgBeamWidth(double v)
    {
        mAvgBeamWidth.update(v);
    }

    void updateAvgPromptLength(double v)
    {
        mAvgPromptLength.update(v);
    }

    void incrementNumSampledKvCaches()
    {
        ++mNumSampledKvCaches;
    }

    // Try to rebalance memory pool ratios based on usage statistics.
    void tryUpdateTargetRatios();

    // ---- Thread safety ----------------------------------------------------
    //
    // One ReentrantSharedMutex guards all mutable state reachable from this manager: the radix
    // tree, the storage manager and the living-KvCache set. Mutating APIs take it exclusively,
    // read-only queries take it shared.
    //
    // SCOPE: it protects state shared *between* KvCaches, not the fields of one KvCache. Each
    // KvCache is driven by its owning thread; calling into the same KvCache from two threads is
    // unsupported. So a KvCache method locks only if it reaches the manager, storage or the tree.
    //
    // See AGENTS.md ("Concurrency model") for the rationale, the granularity trade-off and the
    // rules for adding new APIs, and utils/reentrantSharedMutex.h for the lock's semantics.

    //! Exclusive lock for mutating APIs. Held by KvCache too, via its owning manager.
    [[nodiscard]] ReentrantSharedMutex::Guard lockExclusive() const
    {
        return mApiMutex.lockExclusive();
    }

    //! Shared lock for read-only queries.
    [[nodiscard]] ReentrantSharedMutex::Guard lockShared() const
    {
        return mApiMutex.lockShared();
    }

    // White-box introspection (incl. test-only auto-tuner state mutation) reaches
    // private members directly rather than widening the public API.
    friend class KvCacheIntrospection;

private:
    // First member, so the registration covers the whole lifetime: it is taken before any state
    // this manager could leave behind exists, and dropped after ~KvCacheManager has run.
    PoisonHold mPoisonHold;

    //! Guards all mutable state reachable from this manager. See the scope note above.
    mutable ReentrantSharedMutex mApiMutex;

    // Throw unless every KvCache has been closed. `api` names the caller so the message
    // points at the mistake rather than at whatever breaks later.
    void _checkNoLivingKvCaches(char const* api) const;

    void _adjustLevel(CacheLevel level, size_t quota);
    bool _needAdjustment(CacheLevel level) const;
    TypedVec<PoolGroupIndex, float> const& _getTargetRatioList(CacheLevel level) const;
    TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> _gatherLastLevelPersistentPages() const;

    PeakBlockStatsByCacheLevel _currentBlockStatsByCacheLevel() const;
    void _resetIterationPeakNumBlocks(std::optional<CacheLevel> cacheLevel = std::nullopt);
    void _updateIterationPeakNumBlocks();

    // Current per-pool-group utilization ratios for the hot and cold representations.
    TypedVec<PoolGroupIndex, float> _currentHotRatio() const;
    TypedVec<PoolGroupIndex, float> _currentColdRatios() const;

    KVCacheManagerConfig mConfig;
    LifeCycleRegistry mLifeCycles;
    std::shared_ptr<EventSink> mEventSink;
    std::shared_ptr<StorageManager> mStorage;
    std::shared_ptr<BlockRadixTree> mRadixTree;

    // Weak references to all living KvCaches.
    std::set<KvCache*> mLivingKvCaches;

    // Moving averages used for ratio rebalancing.
    MovingAverage mAvgReusedLength;
    MovingAverage mAvgSqrCapacity;
    MovingAverage mAvgSqrHistoryLength;
    // Beam search replicates only the blocks past the prompt tail, so the tuner
    // needs both the typical beam width and where that tail sits.
    MovingAverage mAvgBeamWidth;
    MovingAverage mAvgPromptLength;

    TypedVec<PoolGroupIndex, float> mTargetRatioListHot;
    TypedVec<PoolGroupIndex, float> mTargetRatioListCold;

    int mNumCreatedKvCaches{0};
    int mNumSampledKvCaches{0};
    double mLastAdjustmentTime{0.0};
    int mLastUpdateNumSampledKvCaches{0};

    KVCacheStatsDelta mCommittedStats;
    IterationStatsByLifeCycle mIterationStatsByLifeCycle;
    SsmSnapshotIterationStatsByLifeCycle mSsmSnapshotIterationStatsByLifeCycle;
    ReusedBlocksByLevelByLifeCycle mIterReusedBlocksByLevel;
    PeakBlockStatsByCacheLevel mIterationPeakNumBlocksByCacheLevel;
    std::unordered_set<RequestIdType> mDirtyStatsKvCacheIds;
    std::unordered_set<RequestIdType> mStatsExcludedKvCacheIds;
    int64_t mIterSuspendedRequests{0};
    int64_t mIterResumedRequests{0};
    int64_t mIterDiskPrefetchBlocks{0};
    CountsByLevel mIterCachedTokensByLevel;
    // Cumulative cached tokens matched at the remote host level (see remoteHostTierStats()).
    std::atomic<uint64_t> mRemoteHostHitTokens{0};
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
