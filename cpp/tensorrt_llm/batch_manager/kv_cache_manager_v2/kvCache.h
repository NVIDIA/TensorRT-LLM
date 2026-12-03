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
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/lifeCycleRegistry.h"
#include "kv_cache_manager_v2/movingAverage.h"
#include "kv_cache_manager_v2/page.h"
#include "kv_cache_manager_v2/pendingStats.h"
#include "kv_cache_manager_v2/sparseCache.h"
#include "kv_cache_manager_v2/sparseCacheKernels.h"
#include "kv_cache_manager_v2/storagePolicy.h"
#include "kv_cache_manager_v2/utils/cudaEvent.h"
#include "kv_cache_manager_v2/utils/funcGuard.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/executor/executor.h"
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// Forward declarations.
class Batch;

class KvCacheIntrospection;
class KvCacheManager;
class StorageManager;

// ---------------------------------------------------------------------------
// BlockPage — what a SeqBlock holds per (beamIndex, lifeCycleId):
//   - nullptr             → no page (block not allocated for this lifecycle/beam)
//   - SharedPageLock      → locked (ACTIVE inference)
//   - shared_ptr<PageHolder> → held (suspended, waiting for activation)
// ---------------------------------------------------------------------------
using BlockPage = std::variant<std::monostate, // nullptr
    SharedPageLock,                            // locked
    SharedPtr<PageHolder>                      // held
    >;

inline bool blockPageIsNull(BlockPage const& bp) noexcept
{
    return std::holds_alternative<std::monostate>(bp);
}

inline SharedPtr<Page> const& blockPageGetPage(BlockPage const& bp) noexcept
{
    static SharedPtr<Page> const sNull{};
    if (auto* lock = std::get_if<SharedPageLock>(&bp))
        return lock->isValid() ? lock->page() : sNull;
    if (auto* holder = std::get_if<SharedPtr<PageHolder>>(&bp))
        return holder->get() ? (*holder)->page : sNull;
    return sNull;
}

// ---------------------------------------------------------------------------
// ScratchSlots — one life cycle's scratch slot locks, and their page-index mirror.
//
// The mirror is positional: entry `i` holds the page index of the `i`th lock, which is
// what the conversion kernel reads when a block falls inside the scratch range. Every
// length change goes through this class, so the two stay in step.
//
// Entries past the live count read kBadPageIndex; zero would name slot zero.
// ---------------------------------------------------------------------------
class ScratchSlots
{
public:
    template <typename... Args>
    void emplaceBack(Args&&... args)
    {
        mSlots.emplace_back(std::forward<Args>(args)...);
        _mirrorBack();
    }

    [[nodiscard]] ScratchSlotLock popBack();

    //! Unlock every slot, drop them, and return the mirror to the sentinel, so it names no
    //! page that has gone back to the pool.
    void unlockAndClear();

    void reserve(size_t n)
    {
        mSlots.reserve(n);
    }

    //! Mirror into `buf` instead of the internal vector, seeding it from the live slots.
    //! A null `buf` reverts to the internal vector, carrying the current contents back.
    void setBuf(int32_t* buf, int len);

    //! Page indices of the live slots, in order.
    [[nodiscard]] Span<int const> indices() const;

    [[nodiscard]] size_t size() const noexcept
    {
        return mSlots.size();
    }

    [[nodiscard]] bool empty() const noexcept
    {
        return mSlots.empty();
    }

    [[nodiscard]] ScratchSlotLock const& back() const
    {
        return mSlots.back();
    }

    [[nodiscard]] ScratchSlotLock const& operator[](size_t i) const
    {
        return mSlots[i];
    }

    [[nodiscard]] auto begin() const noexcept
    {
        return mSlots.begin();
    }

    [[nodiscard]] auto end() const noexcept
    {
        return mSlots.end();
    }

private:
    void _mirrorBack();
    //! Fill [from, to) of the mirror with the sentinel; unset `to` means its end.
    void _mirrorSentinel(size_t from, std::optional<size_t> to = std::nullopt);

    std::vector<ScratchSlotLock> mSlots;
    //! Owned when the vector, borrowed when the span; the span's length is the Batch's
    //! per-row stride, so it holds sentinel past `mSlots.size()`.
    std::variant<std::vector<int32_t>, Span<int32_t>> mIndices;
};

// ---------------------------------------------------------------------------
// SeqBlock — one block-slot in a KvCache sequence.
// pages[beamIdx][lcId] tracks who holds/locks each page.
// treeBlock: non-null only for committed blocks (strong ref in rare cases).
// ---------------------------------------------------------------------------
using LifeCycleBlockPages = LifeCycleVec<BlockPage>;
using BeamBlockPages = BeamVec<LifeCycleBlockPages>;

struct SeqBlock
{
    BeamBlockPages pages;
    SharedPtr<Block> treeBlock; // non-null iff committed

    bool isCommitted() const noexcept
    {
        bool ret = treeBlock != nullptr;
        if (TLLM_UNLIKELY(gDebug))
        {
            // Committed blocks have one canonical beam; publication concerns reusable pages.
            // Request-private state stays uncommitted.
            if (ret)
            {
                TLLM_CHECK(pages.size() == BeamIndex{1});
                for (auto const& beamBlock : pages)
                    for (auto const& bp : beamBlock)
                        if (!blockPageIsNull(bp))
                        {
                            auto pg = blockPageGetPage(bp);
                            TLLM_CHECK(!pg || dynamicPointerCast<CommittedPage>(pg) || pg->isPrivate());
                        }
            }
            else
            {
                // When not committed: all non-null pages must be UncommittedPage.
                for (auto const& beamBlock : pages)
                    for (auto const& bp : beamBlock)
                        if (!blockPageIsNull(bp))
                        {
                            auto pg = blockPageGetPage(bp);
                            TLLM_CHECK(!pg || dynamicPointerCast<UncommittedPage>(pg));
                        }
            }
        }
        return ret;
    }
};

// ---------------------------------------------------------------------------
// PlannedDropHandle — tracks committed pages planned for dropping without
// owning them. Mirrors Python's PlannedDropHandle in _core/_kv_cache.py.
//
// The handle stores weak references and does not keep pages alive. Dropping it
// decrements each live page's planned-drop count and removes an already-
// droppable page from eviction tracking when no plans remain.
// ---------------------------------------------------------------------------
class PlannedDropHandle
{
public:
    // Deduplicates `pages` by identity, stores weak references, and increments
    // each page's plannedDropCount.
    //
    // The handle takes the manager's API lock here, in drop() and in ~PlannedDropHandle, so it
    // holds a strong reference: Python may collect it after the manager it was created from.
    PlannedDropHandle(KvCacheManager& manager, std::vector<CommittedPage*> const& pages);

    // Mirrors Python's __del__: applies the plan if not already dropped.
    ~PlannedDropHandle();

    PlannedDropHandle(PlannedDropHandle const&) = delete;
    PlannedDropHandle& operator=(PlannedDropHandle const&) = delete;

    // Apply this drop plan and invalidate the handle.
    //
    // A live page is removed from eviction tracking only when this is its final
    // plan and it is already droppable and queued for eviction. Calling this
    // method twice throws (translated to Python RuntimeError).
    void drop();

private:
    std::shared_ptr<KvCacheManager> mManager;
    // nullopt once dropped (mirrors Python's `_page_refs is None`).
    std::optional<std::vector<WeakPtr<CommittedPage>>> mPageRefs;
};

// Availability at a prefix claim or checkpoint, indexed by LayerGroupId.
// Describes the initial selection, not subsequent request progress.
struct ReuseGroupStatus
{
    // Lifecycle group returned by getLayerGroupId(layerId), not a physical pool index.
    LayerGroupId groupId;
    // REQUIRED constrains the prefix match; OPTIONAL is selected at resume; PRIVATE is never reused.
    ReusePolicy policy;
    // Exclusive endpoint: latest available match, or the selected OPTIONAL match after resume.
    int endpoint;
    // All state needed by this group at endpoint is available; does not imply GPU residency or selection.
    // False for an empty prefix, PRIVATE groups, or missing/discarded OPTIONAL candidates.
    bool complete;
    // Retained token ranges [begin, end), including block-rounded SWA windows and sinks.
    // SSM uses (endpoint, endpoint) for its exact state; empty when complete is false.
    std::vector<std::pair<int, int>> coverage;
    // Half-open ranges of selectable endpoints; REQUIRED has only [endpoint, endpoint + 1).
    std::vector<HalfOpenRange<int>> endpointRanges;
};

// ---------------------------------------------------------------------------
// KvCache — manages the per-sequence KV cache state.
// Mirrors Python's _KVCache.
// ---------------------------------------------------------------------------
class KvCache : public std::enable_shared_from_this<KvCache>
{
public:
    enum class Status
    {
        ACTIVE,
        SUSPENDED,
        CLOSED
    };
    enum class CommitState
    {
        ALLOWED,
        VIRTUAL_STOP,
        USER_STOP
    };

    // Priority callback: (blockOrdinal, lifeCycleId) → Priority.
    using PriorityCb = std::function<Priority(BlockOrdinal, LifeCycleId)>;

    KvCache(KvCacheManager& manager, ReuseScope reuseScope, std::optional<LocalityDomainId> localityDomainId,
        std::optional<BlockRadixTree::ReuseMatch> reuseMatch, std::optional<RequestIdType> id, PriorityCb priorityCb,
        std::optional<int> expectedPromptLength = std::nullopt, std::optional<bool> textOnly = std::nullopt,
        bool enableRequestStats = false, std::optional<executor::KvCacheRetentionConfig> retentionConfig = std::nullopt,
        bool isPrefetch = false, int optionalReuseMaxBacktrack = 0);

    ~KvCache();

    KvCache(KvCache const&) = delete;
    KvCache& operator=(KvCache const&) = delete;

    // ---- State machine -----------------------------------------------------

    // Resume: check utilization and lock active pages at their required storage levels.
    // Optionally sets a new CUDA stream; if nullopt, uses the existing one.
    // Returns false if utilization too high or out of memory.
    //
    // Refused while the cache belongs to a Batch: locking pages writes through the bound
    // Span, which is the Batch's staged row, so a member is resumed before it joins.
    bool resume(std::optional<CUstream> stream = std::nullopt,
        std::optional<std::vector<LifeCycleId>> optionalReuseGroups = std::nullopt,
        std::optional<std::map<LifeCycleId, int>> optionalReuseEndpoints = std::nullopt);

    // Suspend: detach from CUDA stream, unlock pages → PageHolder.
    //
    // Refused while the cache belongs to a Batch, for the reason resume() is.
    //
    // Returns the sparse cache arena lease, which **discards whatever the GPU cache held**.
    // A lease comes back with every entry free, so a unit whose only copy was in a cell can
    // no longer be addressed: call Batch::flushSparseUnits() first for anything worth
    // keeping.
    void suspend();

    // Close: release all blocks back to KvCacheManager.
    void close();

    // Commit or discard request-local statistics accumulated since the previous scheduler commit.
    KVCacheStatsDelta commitPendingStats();
    void discardPendingStats();

    //! Record the prompt tokens [tokenBegin, tokenEnd) as loaded by a KV connector from an external
    //! store rather than computed by the forward pass. They count as connector cached tokens, and
    //! the uncommitted allocations of the blocks they fill completely count as reused. A block the
    //! forward pass still writes part of stays a miss. Must be called before the pending stats
    //! covering those allocations are committed, so the reuse is booked when the load is accepted,
    //! before an asynchronous transfer completes.
    void recordConnectorReuse(int tokenBegin, int tokenEnd);

    // Best-effort prefetch active pages to the target cache level.
    bool prefetch(CacheLevel target);

    // ---- Capacity / history ------------------------------------------------

    //! Resize capacity and/or history length, preserving OPTIONAL recovery by default.
    //! Set completeOptionalRecovery only after submitting all recovery KV accesses on the cache stream.
    //! This reclaims stale recovery pages even at unchanged history length. Returns false on page
    //! exhaustion, rolling back capacity, history, and recovery state together.
    bool resize(std::optional<int> capacity, std::optional<int> historyLength = std::nullopt,
        bool completeOptionalRecovery = false);

    // ---- Sparse history cache ----------------------------------------------

    //! Bound on capacity - history_length: how far capacity may outrun the watermark.
    //!
    //! Derived, not declared. The cache holds a whole selection plus every unit still in
    //! flight, so whatever the reservation has above the selection width is the in-flight
    //! headroom, and that headroom in tokens is this bound. Size it through
    //! BufferConfig::maxCachedUnits.
    //!
    //! nullopt when no sparse buffer has a cache, where a bound on in-flight blocks
    //! describes nothing. The smallest bound across sparse life cycles when several differ.
    [[nodiscard]] std::optional<int> maxInputLength() const;

    // Convenience: set only capacity.
    void setCapacity(int capacity);
    //! Convenience: set only history length. Pending OPTIONAL recovery requires an explicit resize().
    void setHistoryLength(int historyLength);

    // ---- Committing tokens -------------------------------------------------

    // Commit tokens: finalises the oldest uncommitted block and makes it
    // available for reuse by other KvCaches.
    // For beam search, tokens must already be finalized and their KV data must
    // be in beam 0. Committing a full block releases the other beam pages.
    // is_end: if true, records a final reusable snapshot and stops committing.
    // This is a terminal-memory contract: callers must not perform later writes
    // to this KvCache's memory. The final live pages may be moved into the radix
    // tree instead of copied (SSM state and the last partial block).
    // ssmFromPending: take the SSM snapshot of this commit from the page reserved by
    // acquireSsmSnapshotSlot() (moved into the radix tree, no copy) instead of copying
    // the live SSM page. The pending page is released whenever this commit does not
    // record an SSM snapshot (no SSM snapshot point, block already covered, committing
    // stopped, or an exception). Cannot be combined with isEnd.
    void commit(TokenSpan tokens, bool isEnd = false, bool ssmFromPending = false);

    // Stop committing (called by close() automatically).
    void stopCommitting();

    // ---- Pending SSM snapshot page ------------------------------------------

    // Reserve a GPU SSM page for a snapshot written by the next forward step.
    //
    // The step writes the recurrent state at a commit point inside the step into this
    // page, and the following commit(..., ssmFromPending=true) that ends at that point
    // moves the page into the radix tree instead of copying the live SSM page there.
    // The page is released by that commit if it records no SSM snapshot, by
    // releaseSsmSnapshotSlot(), and on suspend(), stopCommitting() and close().
    //
    // Returns the slot id (the index space of getSsmBlockBaseIndex()), or nullopt if
    // committing has stopped or no GPU page is available, even after eviction.
    // Throws LogicError if the cache is not active, a page is already pending, or the
    // manager has no SSM life cycle.
    std::optional<int> acquireSsmSnapshotSlot();

    // Slot id of the pending SSM snapshot page, if any.
    std::optional<int> pendingSsmSnapshotSlot() const;

    // Release the pending SSM snapshot page, if any, once the work queued so far on
    // the cache stream is done. No-op without a pending page.
    void releaseSsmSnapshotSlot();

    // ---- Page index queries ------------------------------------------------

    // Get base page indices (slot_id) for beamIdx × layerGroupId.
    // Returns a non-owning Span into the page-index buffer (owned by this KvCache, or by the
    // caller when set via setBasePageIndexBuf). The span is valid until the next resize(),
    // setBasePageIndexBuf() or close(); its contents are also rewritten by suspend()/resume().
    Span<int const> getBasePageIndices(LayerGroupId lgId, BeamIndex beamIdx = kDefaultBeamIndex) const;

    // Get aggregated (slot-level) page indices for one layer group + beam.
    // Returns one entry per block; bad blocks yield kBadPageIndex.
    // If valid_only=true, bad-index blocks are skipped entirely.
    std::vector<int> getAggregatedPageIndices(
        LayerGroupId lgId, BeamIndex beamIdx = kDefaultBeamIndex, bool validOnly = false) const;

    // Prototype (level-mix). Slot indices, at the read-in-place cache level, of the blocks this request
    // reads there, one entry per block; kBadPageIndex for every other block. Such a block has no hot page:
    // its entry in the base page indices is kBadPageIndex. The entries do not change while the request is
    // active, except through moveCommittedPagesToReadInPlaceLevel(), resize() and commit().
    std::vector<int> getInPlacePageIndices(LayerGroupId lgId, BeamIndex beamIdx = kDefaultBeamIndex) const;

    // Prototype (level-mix). Move the full pages this ACTIVE request has committed, and that are still at
    // the hot level, to the read-in-place level and keep them locked there: the request goes on reading
    // them in the cold-page format and the hot level gets their slots back. A page another request still
    // locks at the hot level stays. Returns the number of pages moved; 0 without a read-in-place level.
    // The base page indices of the moved blocks become kBadPageIndex and getInPlacePageIndices() reports
    // them. Not for a member of a Batch.
    // A block that holds one of the first `keepFirstTokens` committed tokens, or one of the last
    // `keepLastTokens`, stays at the hot level; a later call moves it once it holds none of them.
    int moveCommittedPagesToReadInPlaceLevel(int keepFirstTokens = 0, int keepLastTokens = 0);

    //! What moveCommittedPagesToReadInPlaceLevel() did with the pages it was asked to move.
    struct ReadInPlaceMove
    {
        int moved = 0;          //!< read at the read-in-place level now
        int lockedByOthers = 0; //!< still at the hot level: a request outside the call has them locked there
        int noRoom = 0;         //!< still at the hot level: the read-in-place level had no room
    };

    //! The same call, saying what stayed behind and why.
    ReadInPlaceMove moveCommittedPagesToReadInPlaceLevelDetailed(int keepFirstTokens = 0, int keepLastTokens = 0);

    //! The same for several ACTIVE requests of one manager, all between two steps: a page that only these
    //! requests have locked is moved, and every one of them goes on reading it at the read-in-place level. One
    //! entry per request, in the order given; a shared page counts for each request that holds it.
    static std::vector<ReadInPlaceMove> moveCommittedPagesToReadInPlaceLevel(
        std::vector<KvCache*> const& caches, int keepFirstTokens = 0, int keepLastTokens = 0);

    //! The general page transfer of an algorithm: move the named blocks of these requests to `dstLevel`.
    //!
    //! `caches`: requests of one manager, each ACTIVE (between two steps) or SUSPENDED, none in a Batch.
    //! `blocks`: per request, strictly ascending block ordinals. `layerGroups`: empty = every layer group that can
    //! be at `dstLevel` (StorageManager::transferableLayerGroups). One TransferResult per named block.
    //!
    //! A block is atomic: its selected pages (all beams) move together or not at all. Blocks are served in the
    //! order given and what does not fit stays. A page moves only along a kAlgorithm / kBoth entry of the
    //! transition matrix, only when no request writes it any more (committed and full), and a page the request
    //! has locked only to a level where the request reads it; the request then has it locked there. A page that
    //! several requests of the call have locked, each naming the block, moves once. Nothing is done silently:
    //! every block that stays says why.
    static std::vector<std::vector<TransferResult>> transferBlocks(std::vector<KvCache*> const& caches,
        std::vector<std::vector<BlockOrdinal>> const& blocks, CacheLevel dstLevel,
        std::vector<LayerGroupId> const& layerGroups = {}, bool evictDestination = true);

    //! A hint for the traditional path (main's own mechanism, Page::claimRetention): the priority (0..100,
    //! nullopt keeps it) and how long it holds once nobody uses the page (nullopt: until it is changed) for the
    //! pages of the named blocks. Lower priorities leave a level first under pressure. Returns the pages changed.
    int setBlockRetention(std::vector<BlockOrdinal> const& blocks, std::optional<Priority> priority,
        std::optional<std::chrono::milliseconds> duration = std::nullopt,
        std::vector<LayerGroupId> const& layerGroups = {});

    //! Write the pressure target (Page::pressureTarget) of the pages of the named blocks: the level such a page
    //! goes to when memory pressure takes it out of the level it is in, instead of that level's successor.
    //! nullopt clears it. `layerGroups`: empty = every layer group. A page takes the target only when the
    //! transition matrix has a pressure entry from the page's own level to `level` and its layer group has slots
    //! there; a page for which that does not hold is left as it is. Nothing moves. Returns the pages changed.
    //! Throws std::out_of_range for a level or layer group that does not exist, std::invalid_argument when no row
    //! of the matrix has a pressure entry into `level`.
    int setBlockPressureTarget(std::vector<BlockOrdinal> const& blocks, std::optional<CacheLevel> level,
        std::vector<LayerGroupId> const& layerGroups = {});

    //! What the manager knows about the page of every block of this request, for one layer group and beam.
    std::vector<PageInfo> pageInfo(LayerGroupId layerGroup, BeamIndex beamIndex = kDefaultBeamIndex) const;

    //! resize() for a request whose blocks arrive from a peer (disaggregated serving, the generation side), some
    //! of them in the format of the read-in-place level. `inPlaceBlocks[layerGroup]`: the block ordinals, strictly
    //! ascending, whose page of that layer group arrives there (the vector may be shorter than the number of
    //! layer groups). With nothing named this IS resize(capacity, historyLength).
    //!
    //! Every block and layer group that is not named gets what resize() gives it. A named page is RESERVED at the
    //! read-in-place level instead: an uncommitted page (UncommittedPage::incoming) with a slot of that level,
    //! locked by this request, with no bytes yet. It never has a slot at the hot level: its base page index is
    //! kBadPageIndex and getInPlacePageIndices() reports its slot, which is where the peer writes. It stays where
    //! it is through suspend() and resume(), commit() makes it an ordinary committed page at the same level, and
    //! close() releases it. Each level is asked only for its own pages and makes room with its own eviction.
    //!
    //! A named block is a full block inside `historyLength` that the request has not committed, of a layer group
    //! that is read in place. A named block that exists already (the block a prefix match ended in, which resume()
    //! gave a private hot copy) is exchanged: the hot page is given up, its slot released, and the tokens the
    //! match counted in that block stop being committed tokens of this request (numCommittedTokens() goes back to
    //! the block boundary), so that nothing can commit the reserved page before its bytes arrived.
    //!
    //! Returns false when one of the two levels has no room; the request is then exactly as before the call.
    //! Throws std::invalid_argument / std::out_of_range for a block or layer group that cannot be named, and
    //! LogicError for a manager without a read-in-place level, a request that is not ACTIVE, is in a Batch, has
    //! more than one beam or has SWA scratch reuse on; nothing changes then either.
    bool resizeIncoming(std::optional<int> capacity, std::optional<int> historyLength,
        std::vector<std::vector<BlockOrdinal>> const& inPlaceBlocks);

    // Zero-copy page index buffer: copy current base indices into [buf, buf+len)
    // and arrange that future updateBasePageIndex calls write there too.
    // Pass buf=nullptr / len=0 to revert to the internal vector.
    //
    // Refused while this cache belongs to a Batch: membership binds every layer group to a
    // row of the Batch's table, and a second buffer would take the writes with it, leaving
    // that row holding whatever it held when the cache joined. Remove it from the Batch
    // first, or let the Batch be the one holding the buffer worth writing to.
    void setBasePageIndexBuf(BeamIndex beamIdx, LayerGroupId lgId, int32_t* buf, int len);

    // ---- Introspection -----------------------------------------------------

    Status status() const noexcept
    {
        return mStatus;
    }

    // Row this cache occupies in its Batch; nullopt when it belongs to none.
    std::optional<BatchRow> batchRow() const noexcept
    {
        return mBatchRow;
    }

    CommitState commitState() const noexcept
    {
        return mCommitState;
    }

    bool isActive() const noexcept
    {
        return mStatus == Status::ACTIVE;
    }

    bool isClosed() const noexcept
    {
        return mStatus == Status::CLOSED;
    }

    BlockOrdinal numBlocks() const noexcept
    {
        return mBlocks.size();
    }

    //! Changes whenever the page indices, block count, beam width or history block of this cache change.
    uint64_t pageStorageVersion() const noexcept
    {
        return mPageStorageVersion;
    }

    TypedVec<BlockOrdinal, SeqBlock> const& blocks() const noexcept
    {
        return mBlocks;
    }

    int numCommittedBlocks() const noexcept
    {
        return mNumCommittedBlocks;
    }

    int numCommittedTokens() const noexcept
    {
        return static_cast<int>(mCommittedTokens.size());
    }

    //! Reused-token counts indexed by the cache level each token's coldest required page sat on
    //! when the reuse match was taken.
    CountsByLevel const& cachedTokensByLevel() const noexcept
    {
        return mCachedTokensByLevel;
    }

    std::optional<CacheLevel> lastCachedTokenLevel() const noexcept
    {
        return mLastCachedTokenLevel;
    }

    //! Drop this sequence's staged cached-token attribution so its reuse match is not reported as a
    //! local cache hit. For traffic that is not user-visible reuse at all (KV cache size
    //! estimation), and for a disaggregated-serving generation request whose whole matched prefix
    //! the incoming transfer overwrites (a recurrent state summarizes and replaces the entire local
    //! slot).
    void dropCachedTokenAttribution();

    //! Drop only the trailing partial block from the staged attribution. A disaggregated-serving
    //! transfer overwrites the incomplete tail block of the local match while complete blocks
    //! survive, so only the tail stops counting as a local hit.
    void dropPartialBlockCachedTokenAttribution();

    std::vector<ReuseGroupStatus> const& reuseStatus() const noexcept
    {
        return mReuseStatus;
    }

    // Internal diagnostic: prefix supported by the attention pages alone,
    // before recurrent-state (SSM) snapshot pruning shortened the reuse.
    int numReusableTokensBeforeHybridPruning() const noexcept
    {
        return mNumReusableTokensBeforeHybridPruning;
    }

    int numReusableTokensBeforePruning() const noexcept
    {
        return mNumReusableTokensBeforePruning;
    }

    std::vector<TokenIdExt> const& committedTokens() const noexcept
    {
        return mCommittedTokens;
    }

    // Return the existing key at a complete committed block boundary.
    std::optional<BlockKey> committedPrefixKey(int numTokens) const;

    ReuseScope const& reuseScope() const noexcept
    {
        return mReuseScope;
    }

    std::optional<LocalityDomainId> localityDomainId() const noexcept
    {
        return mLocalityDomainId;
    }

    // Plan dropping SWA blocks needed only by the next conversation turn.
    //
    // The plan covers committed pages in each SWA life cycle's current attention
    // window. Full-attention and attention-sink blocks are excluded because
    // later turns may still need them. An SSM life cycle contributes its final block. Must be
    // called after stopCommitting(). Returns nullptr without creating a plan if
    // any required SWA page is unavailable. Mirrors Python's
    // _KVCache.plan_committed_block_drop().
    //
    // Every returned handle must be dropped -- via drop() or destruction -- before the manager is
    // shut down: applying a plan takes the manager's API lock and mutates its state.
    std::unique_ptr<PlannedDropHandle> planCommittedBlockDrop();

    int historyLength() const noexcept
    {
        return mHistoryLength;
    }

    int capacity() const noexcept
    {
        return mCapacity;
    }

    int tokensPerBlock() const noexcept
    {
        return mTokensPerBlock;
    }

    BeamIndex beamWidth() const noexcept
    {
        return mBeamWidth;
    }

    // Beam widths greater than one are generation-only. Before increasing the
    // width, the caller must resume the cache and materialize prompt storage
    // (or prepare synthetic warmup state). Expansion must happen before the first
    // generation step, never during generation. Full prompt blocks remain unmapped
    // for new beams and are shared through cache indirection; the writable tail,
    // including preallocated blocks, is copied from beam 0. The boundary is
    // expectedPromptLength from createKvCache(). Decreasing the width discards
    // the removed alternatives.
    void setBeamWidth(BeamIndex beamWidth);

    CUstream cudaStream() const;

    // A member runs on its Batch's stream; moving it would order the Batch's transfers and
    // the member's own work against different streams.
    void setCudaStream(CUstream stream)
    {
        if (mBatch != nullptr)
        {
            throw LogicError("A KvCache in a Batch runs on the Batch's stream; remove it first to move it");
        }
        _setCudaStream(stream);
    }

    // Mirrors Python's cuda_stream setter: if already on a stream AND active,
    // make the new stream wait for the old one before switching (cross-stream sync).
    void _setCudaStream(CUstream stream)
    {
        if (mCudaStream.has_value())
        {
            if (mStatus == Status::ACTIVE)
            {
                CachedCudaEvent ev(reinterpret_cast<CudaStream>(*mCudaStream));
                ev.waitInStream(reinterpret_cast<CudaStream>(stream));
            }
        }
        else
        {
            TLLM_CHECK_DEBUG(mStatus == Status::SUSPENDED && !mFinishEvent.has_value());
        }
        mCudaStream = stream;
    }

    CachedCudaEvent finishEvent() const;

    // RAII scope guard for _record_event() context manager.
    // Sets mFinishEvent on construction, clears it on destruction (= Python's finally).
    [[nodiscard]] auto recordEventScope()
    {
        TLLM_CHECK_DEBUG(!mFinishEvent.has_value());
        // When mCudaStream is nullopt the cache was never resumed — no GPU work
        // was performed, so no CUDA event synchronization is needed.  Blocks only
        // contain PageHolders (not SharedPageLocks) whose destructors do not read
        // finishEvent.  Mirrors Python's _record_event() early-return path.
        if (mCudaStream.has_value())
        {
            mFinishEvent = CachedCudaEvent(reinterpret_cast<CudaStream>(*mCudaStream));
        }
        return FuncGuard([this]() { mFinishEvent.reset(); });
    }

    // Priority for (blockOrdinal, lifeCycleId) based on the callback.
    Priority getPriority(BlockOrdinal ordinal, LifeCycleId lc) const;

    //! Retention is resolved by block start, with decode beginning after the final prompt block.
    executor::RetentionPriorityAndDuration getRetention(BlockOrdinal ordinal) const;

    //! Current priorities for the request's allocated pages in one layer group.
    std::vector<Priority> getPagePriorities(LayerGroupId layerGroupId, BeamIndex beamIndex = kDefaultBeamIndex) const;

    // Reference to StorageManager (for page acquisition/release).
    StorageManager* storageManager() const;

    KvCacheManager& manager() const noexcept
    {
        return *mManager;
    }

    // ---- SSM support --------------------------------------------------------

    // Return the slot ID for the SSM block at the given layer group / beam.
    // Returns kBadPageIndex if no SSM blocks are allocated.
    int getSsmBlockBaseIndex(LayerGroupId lgId, BeamIndex beamIdx = kDefaultBeamIndex) const;

    // ---- SWA scratch slot management ------------------------------------------

    // Block ordinal range this life cycle serves from scratch slots; empty when none of it
    // does. Read it alongside getScratchSlots(), which names the slots it covers.
    HalfOpenRange<BlockOrdinal> getSwaScratchRange(LayerGroupId lgId) const;

    // Page indices of this life cycle's scratch slots, in slot order.
    // Valid until the next scratch slot change or setScratchSlotBuf() for this life cycle.
    Span<int const> getScratchSlots(LayerGroupId lgId) const;

    // Zero-copy scratch slot buffer: copy the current indices into [buf, buf+len) and
    // arrange that future scratch slot changes write there too. Pass buf=nullptr / len=0
    // to revert to internal storage.
    //
    // Refused while this cache belongs to a Batch, which binds the buffer itself; see
    // setBasePageIndexBuf.
    void setScratchSlotBuf(LayerGroupId lgId, int32_t* buf, int len);

    // True if any lifecycle has scratch slots allocated.
    bool hasScratchSlots() const;

    // Whether SWA scratch reuse is enabled for this KvCache.
    bool isSwaScratchReuseEnabled() const noexcept;

    // Enable or disable SWA scratch reuse. Throws if the transition is invalid.
    void setEnableSwaScratchReuse(bool enable);

    // Resolved text-only status: the per-sequence override, else the manager config
    // default. When true, this sequence's tokens are known to be digest-free, letting
    // block-key hashing skip the digest scan.
    bool textOnly() const noexcept;

    // Set the per-sequence text-only override. Throws if the transition is invalid:
    // a text-only deployment (config.textOnly) forbids setting false, and setting true
    // requires the already-committed tokens to be digest-free (verified by a scan).
    void setTextOnly(bool textOnly);

    // Whether the mode is supported for one life cycle: SHARED requires that it hold no
    // scratch slots.
    bool supportsIndexMode(PageIndexMode mode, LifeCycleId lcId) const;

    // ---- Internal callbacks (called by SharedPageLock) ----------------------

    int updateBasePageIndex(BeamIndex bi, BlockOrdinal ord, LifeCycleId lc, int value);

    std::optional<RequestIdType> id; // opaque identifier (mirrors Python's id field)

private:
    friend class KvCacheIntrospection;
    friend class Batch;

    //! transferBlocks() under the manager's exclusive lock. `pagesPerBlock`, when given, receives per named block
    //! the number of pages that had to move (0 for a block that had none).
    static std::vector<std::vector<TransferResult>> _transferBlocks(std::vector<KvCache*> const& caches,
        std::vector<std::vector<BlockOrdinal>> const& blocks, CacheLevel dstLevel,
        std::vector<LayerGroupId> const& layerGroups, bool evictDestination,
        std::vector<std::vector<int>>* pagesPerBlock = nullptr);
    friend std::vector<SharedPageLock> batchedLockPages(
        KvCache& kvCache, std::vector<BatchedLockTarget> const& targets);

    // Activate: lock active pages at their required levels. mCudaStream must already be set.
    // Internal — called by resume(). Not public (mirrors Python where activate() doesn't exist).
    void activate();

    // Internal helpers.
    // Turn the per-block cache levels observed while holding the matched pages into logical token
    // counts. Called at the end of _setupForReuse, which collects them in the same walk.
    void _finalizeCachedTokensByLevel(
        int numTokens, TypedVec<BlockOrdinal, CacheLevel> const& attentionLevels, std::optional<CacheLevel> ssmLevel);
    void _setupForReuse(BlockRadixTree::ReuseMatch const& match, bool claimRetention);
    // Reconstruct the committed token sequence from a match's blocks (mirrors
    // Python's _get_matched_tokens); used when reuse-matching no longer has the
    // raw input tokens in scope.
    std::vector<TokenIdExt> _getMatchedTokens(BlockRadixTree::ReuseMatch const& match) const;
    // keepPageIndices leaves the released locks' page indices for the caller to invalidate.
    void _clearBlocks(bool keepPageIndices);
    // Copy `srcPage` into a new committed page attached to `treeBlock` for lifecycle
    // `lcIdx`, recording `numTokensInBlock` as the page's token count. Returns the page
    // now in the slot, or nullptr on OOM in all levels. No-op (returning the existing
    // page) if the block already holds a page covering at least that many tokens.
    CommittedPage* _copyPageToTreeBlock(
        SharedPtr<Block> const& treeBlock, LifeCycleId lcIdx, SharedPtr<Page> const& srcPage, int numTokensInBlock);

    // Snapshot SSM state to `treeBlock` reusable at `numTokens` committed tokens.
    // The source is the live SSM page. If `move`, the live SSM page is moved (not
    // copied) into the tree — the caller must guarantee no later writes to this
    // KvCache's memory. If `fromPending`, the source is the pending snapshot page,
    // which is moved into the tree; a pending page that the tree block does not take
    // (it already covers `numTokens`) stays pending.
    void _snapshotSsmToTreeBlock(SharedPtr<Block> const& treeBlock, LifeCycleId ssmLcId, int numTokens,
        bool move = false, bool fromPending = false);

    // Snapshot a partial (non-full) final block at `ordinal` into the radix tree,
    // copying partial attention pages and optionally the SSM snapshot (from the
    // pending snapshot page if `ssmFromPending`).
    void _snapshotPartialBlockToTree(BlockOrdinal ordinal, bool commitSsm, bool ssmFromPending = false);
    // Returns [stale_begin, stale_end) block ordinal range for a SWA lifecycle.
    HalfOpenRange<BlockOrdinal> _getStaleRange(int historyLength, LifeCycle const& lc) const;

    // Backup entry for rollback after _unlockStaleBlocks.
    struct StaleBackup
    {
        BlockOrdinal ordinal;
        BeamIndex beamIdx;
        LifeCycleId lcId;
        SharedPtr<PageHolder> holder;
    };

    // Unlock stale SWA blocks. Returns backup holders for rollback.
    std::vector<StaleBackup> _unlockStaleBlocks(int historyLength, bool advanceGroupHistory = false);

    // Re-lock previously unlocked stale blocks (rollback on OOM).
    void _lockHeldBlocks(std::vector<StaleBackup> const& backup);

    // Iterator over (ordinal, beamIdx, lcIdx) tuples for active (non-stale) pages.
    // Mirrors Python's _active_pages(). Used by activate() for efficient lock.
    struct ActivePage
    {
        BlockOrdinal ordinal;
        BeamIndex beamIdx;
        LifeCycleId lcId;
    };

    std::vector<ActivePage> _activePages() const;
    SharedPtr<Page> _page(BlockOrdinal ordinal, BeamIndex beamIdx, LifeCycleId lcId) const;

    //! Whether the new value can be taken without touching blocks. Both are asked before
    //! either is applied, so a resize that only one of them can shortcut leaves neither
    //! changed and the slow path still sees the original state.
    [[nodiscard]] bool _canShortcutCapacity(int capacity) const;
    [[nodiscard]] bool _canShortcutHistoryLength(int historyLength) const;
    bool _shouldRecordManagerStats() const;
    bool _shouldRecordRequestStats() const;
    bool _shouldRecordStats() const;
    void _refreshStatsDirtyState();
    void _recordDirectIterationStats(LifeCycleId lifeCycle, KVCacheIterationStatsDelta const& iterationStats);
    void _recordMigratedSlots(std::vector<SharedPtr<Page>> const& pages, std::vector<Slot> const& slots,
        CacheLevel srcLevel, CacheLevel dstLevel);
    void _recordDroppedPages(std::vector<SharedPtr<Page>> const& pages, CacheLevel cacheLevel);
    void _refreshGenerationAllocReady();
    void _recordResizePendingAllocations(BlockOrdinal blockBegin, BlockOrdinal blockEnd,
        TypedVec<LifeCycleId, HalfOpenRange<BlockOrdinal>> const& excludedRanges, bool countAsGeneration);
    void _subtractPendingAllocationRange(BlockOrdinal blockBegin, BlockOrdinal blockEnd);
    static bool _hasReuseSource(BlockPage const& page);
    void _decreaseCapacity(BlockOrdinal newNumBlocks);
    void _truncateBlockBeams(SeqBlock& block, BeamIndex beamWidth);
    void _appendBeams(BeamIndex oldBeamWidth, BeamIndex newBeamWidth);

    // Release stale held uncommitted pages for SWA layers after committing stops.
    // Mirrors Python's _on_stop_committing().
    void _onStopCommitting();

    // Commit a single block at ordinal `ord`.
    // `isLast` mirrors Python's is_last parameter: when True (or on VIRTUAL_STOP),
    // transitions to USER_STOP and calls _onStopCommitting() internally.
    // Caller must have recordEventScope() open so finishEvent() works.
    // `commitSsm` snapshots the current SSM state for this block; `moveSsm`
    // moves (vs copies) the live SSM page into the tree (caller must guarantee
    // no later writes to this KvCache's memory); `ssmFromPending` takes the
    // snapshot from the pending SSM snapshot page instead of the live page.
    // Mirrors Python's _commit_block.
    void _commitBlock(int ord, bool isLast, bool commitSsm = false, bool moveSsm = false, bool ssmFromPending = false);

    // Body of commit(); `ssmFromPending` is forwarded to the SSM snapshot of this commit.
    // The caller holds the API lock.
    void _commit(TokenSpan tokens, bool isEnd, bool ssmFromPending);

    // Release the pending SSM snapshot page, if any. Its lock records the cache's finish
    // event: the current one inside a recordEventScope(), else a new one on the cache stream.
    void _dropPendingSsmSnapshot();

    // Re-attach committed tree blocks of ours that the tail-prune walk detached while we
    // still referenced them (triggered by evicting an unheld SSM snapshot). Relinks the
    // chain from the deepest surviving ancestor. The evicted page stays absent, which is
    // fine: pruneMatch() truncates reuse before a block that lacks it.
    // See https://nvbugs/6625710.
    void _reattachOrphanTreeBlocks(BlockOrdinal lastOrdinal, RootBlock& root);

    struct TakenPage
    {
        SharedPtr<UncommittedPage> page;
        bool locked;
    };

    // Extract uncommitted pages from a SeqBlock, resetting block page entries.
    // Returns one TakenPage per lifecycle. Mirrors Python's _take_uncommitted_page().
    TypedVec<LifeCycleId, TakenPage> _takeUncommittedPage(SeqBlock& sb, BeamIndex beamIdx);

    // Get and validate the tree block at a committed ordinal.
    // Mirrors Python's _get_tree_block(). Asserts committed pages reference the correct block.
    SharedPtr<Block> const& _getTreeBlock(BlockOrdinal ordinal) const;

    // Comprehensive sanity check of KvCache invariants.
    // Mirrors Python's _check_sanity(). Returns true on success (asserts internally).
    bool _checkSanity() const;

    // ---- SWA scratch private helpers ------------------------------------------

    // Compute the scratch block range for a lifecycle.
    HalfOpenRange<BlockOrdinal> _getScratchRange(LifeCycle const& lc, std::optional<int> hlOverride = std::nullopt,
        std::optional<int> capOverride = std::nullopt) const;

    // Result of _takeExcessScratchSlots: excess locks, per-lc delta counts, and scratch ranges.
    struct DeltaScratchSlots
    {
        TypedVec<LifeCycleId, std::vector<ScratchSlotLock>> excess;
        TypedVec<LifeCycleId, int> deltaCnt;
        TypedVec<LifeCycleId, HalfOpenRange<BlockOrdinal>> scratchRanges;
    };

    // Compute and remove excess scratch slots for a new capacity/historyLength.
    DeltaScratchSlots _takeExcessScratchSlots(int capacity, int historyLength);

    // Recover previously taken excess scratch slots back into mScratchSlots.
    void _recoverExcessScratchSlots(TypedVec<LifeCycleId, std::vector<ScratchSlotLock>>& excess);

    // Release every GPU slot this request reserves: SWA scratch and sparse history cache.
    void _freeReservedGpuSlots();

    // Whether any lifecycle would require scratch blocks at the current state.
    bool _wouldUseSwaScratchBlocks() const;
    int _swaScratchMaxRewindLen() const;

    // Page index table management.
    // _basePageIndices[beamIdx][lcId][blockOrdinal] = slotId or BAD
    void _checkPageIndexBufferCapacity(BlockOrdinal newNumBlocks) const;
    void _resizePageIndexBuffers(BlockOrdinal newNumBlocks);
    // Set the first numBlocks entries of every page-index table to BAD.
    void _invalidateBasePageIndices(BlockOrdinal numBlocks);

    void _onPageStorageChanged() noexcept
    {
        ++mPageStorageVersion;
    }

    // Sets mHistoryLength; a move into another block changes which blocks the window holds.
    void _publishHistoryLength(int historyLength) noexcept;

    std::shared_ptr<KvCacheManager> mManager;
    ReuseScope mReuseScope;
    std::optional<LocalityDomainId> mLocalityDomainId;
    PriorityCb mPriorityCb;
    std::optional<executor::KvCacheRetentionConfig> mRetentionConfig;
    std::vector<executor::RetentionPriorityAndDuration> mPromptRetentions;
    std::optional<CUstream> mCudaStream;
    Status mStatus;
    CommitState mCommitState;
    BeamIndex mBeamWidth;
    int mCapacity;
    int mHistoryLength;
    uint64_t mPageStorageVersion = 0;
    std::optional<int> mExpectedPromptLength;
    int mNumLookupTokens = 0;
    bool mGenerationAllocReady = false;

    // Page index tables: [beamIdx][lcId] → either an internal vector or an external span.
    // Mirrors Python's IndexSeq = array.array | memoryview.
    using PageIndexBuf = std::variant<std::vector<int>, Span<int>>;
    using LifeCyclePageIndexBuffers = TypedVec<LifeCycleId, PageIndexBuf>;
    using BeamPageIndexBuffers = TypedVec<BeamIndex, LifeCyclePageIndexBuffers>;
    BeamPageIndexBuffers mBasePageIndices;

    // Set while this cache is a Batch member; the Batch clears both on removal and the
    // destructor detaches, so a dropped request cannot leave a row pointing at it.
    Batch* mBatch = nullptr;
    std::optional<BatchRow> mBatchRow;

    TypedVec<BlockOrdinal, SeqBlock> mBlocks;
    std::vector<FuncGuard<std::function<void()>>> mPartialCopyRetentionHolds;
    std::map<LifeCycleId, FuncGuard<std::function<void()>>> mOptionalPartialCopyRetentionHolds;

    std::vector<TokenIdExt> mCommittedTokens;
    // Initial current-residency provenance, observed before reused pages are held or promoted.
    CountsByLevel mCachedTokensByLevel;
    std::optional<CacheLevel> mLastCachedTokenLevel;
    // Resolved per-sequence text-only state after applying the manager default.
    bool mTextOnly = false;
    int mNumReusableTokensBeforeHybridPruning;
    int mNumReusableTokensBeforePruning;
    bool mEnableRequestStats = false;
    int mNumCommittedBlocks;
    std::optional<CachedCudaEvent> mFinishEvent;
    int mTokensPerBlock;
    Average mAvgHistoryLength;
    Average mAvgCapacity;

    // SSM pages: [beamIdx][lcId] — always initialized (empty entries = monostate).
    BeamBlockPages mSsmBlocks;
    // A locked GPU SSM page (UncommittedPage at kBadBlockOrdinal), reserved by
    // acquireSsmSnapshotSlot(), that the next forward step fills with the recurrent
    // state at a commit point inside that step. commit(..., ssmFromPending=true) moves
    // it into the radix tree. Exists only while the cache is active and committing is
    // allowed.
    std::optional<SharedPageLock> mPendingSsmSnapshot;
    bool mNeverResumed = true;

    PendingStats mPendingStats;

    std::vector<ReuseGroupStatus> mReuseStatus;
    TypedVec<LifeCycleId, std::vector<std::pair<BlockOrdinal, SharedPtr<PageHolder>>>> mOptionalCandidates;
    std::vector<LifeCycleId> mSelectedOptionalGroups;
    // Initial histories of selected OPTIONAL groups behind the REQUIRED prefix; -1 for other groups.
    // Consumed by the ordinary post-forward history update, independently of the creation-time status.
    TypedVec<LifeCycleId, int> mGroupHistoryLengths;
    bool _recoversGroup(LifeCycleId lc) const;
    void _collectReuseCandidates(
        TypedVec<LifeCycleId, std::vector<HalfOpenRange<int>>> const& endpointRanges, int maxBacktrack);
    void _selectOptionalGroups(std::map<LifeCycleId, int> const& endpoints);
    // PRIVATE and unselected OPTIONAL attention groups need fresh pages for the claimed prefix.
    bool _needsFreshPrefixPages(LifeCycleId lc) const;

    // SWA scratch slot support.
    bool mEnableSwaScratchReuse = false;
    TypedVec<LifeCycleId, ScratchSlots> mScratchSlots;

    // This request's slot in the sparse cache arenas, which addresses its cells and the
    // device-resident residency, recency and write-back scratch describing them in every
    // life cycle at once. Taken when the cache joins a Batch, returned on removal,
    // suspend() and close(). Empty unless some life cycle has its fetch path configured.
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
