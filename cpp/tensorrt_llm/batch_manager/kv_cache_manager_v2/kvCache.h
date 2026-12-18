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
#include "kv_cache_manager_v2/utils/cudaEvent.h"
#include "kv_cache_manager_v2/utils/funcGuard.h"

#include "tensorrt_llm/common/assert.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// Forward declarations.
class Batch;
class ChainAwayHandle;
class KvCacheIntrospection;
class KvCacheManager;
class StorageManager;
struct ScratchDesc;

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
// SeqBlock — one block-slot in a KvCache sequence.
// pages[beamIdx][lcId] tracks who holds/locks each page.
// treeBlock: non-null only for committed blocks (strong ref in rare cases).
// ---------------------------------------------------------------------------
using LifeCycleBlockPages = TypedVec<LifeCycleId, BlockPage>;
using BeamBlockPages = TypedVec<BeamIndex, LifeCycleBlockPages>;

struct SeqBlock
{
    BeamBlockPages pages;
    SharedPtr<Block> treeBlock; // non-null iff committed

    bool isCommitted() const noexcept
    {
        bool ret = treeBlock != nullptr;
        if (TLLM_UNLIKELY(gDebug))
        {
            // When committed: must have one canonical beam, and all non-null
            // pages must be CommittedPage.
            if (ret)
            {
                TLLM_CHECK(pages.size() == BeamIndex{1});
                for (auto const& beamBlock : pages)
                    for (auto const& bp : beamBlock)
                        if (!blockPageIsNull(bp))
                        {
                            auto pg = blockPageGetPage(bp);
                            TLLM_CHECK(!pg || dynamicPointerCast<CommittedPage>(pg));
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

// ---------------------------------------------------------------------------
// ChainDemoteHandle — weak references to the full-attention pages of one committed chain (for example one
// conversation), collected turn by turn. demote() marks the pages of the chain's subtree-closed, unheld blocks
// evict-first, so the next eviction at their level drops them before any other page (a lazy drop).
//
// Unlike PlannedDropHandle, destruction and release() never act on pages, and plannedDropCount is not touched.
// Every method takes the manager's exclusive API lock: the refcounts in utils/sharedPtr.h are non-atomic, and a
// weak reference keeps a destroyed page's allocation alive until it is released, so callers must bound the
// number of references a handle holds.
// ---------------------------------------------------------------------------
struct ChainDemoteResult
{
    int planBlocks = 0;       // distinct live, linked blocks referenced by the handle
    int demotedBlocks = 0;    // good blocks with at least one page newly demoted
    int demotedPages = 0;     // pages newly demoted
    int demotedPagesHot = 0;  // of which at kHotLevel (GPU) when demoted
    int keptSharedBlocks = 0; // a child outside this chain's blocks, or above a kept block
    int keptHeldBlocks = 0;   // some page of the block is HELD or LOCKED
};

class ChainDemoteHandle
{
public:
    // Deduplicates `pages` by identity and stores weak references.
    ChainDemoteHandle(KvCacheManager& manager, std::vector<CommittedPage*> const& pages);

    // Releases the references under the API lock. Never demotes.
    ~ChainDemoteHandle();

    ChainDemoteHandle(ChainDemoteHandle const&) = delete;
    ChainDemoteHandle& operator=(ChainDemoteHandle const&) = delete;

    //! Move `other`'s references into this handle and invalidate `other`. Both must be valid, belong to the
    //! same manager and be distinct, else LogicError. Expired references of this handle are dropped first.
    void absorb(ChainDemoteHandle& other);

    //! Demote the chain's subtree-closed, unheld blocks and invalidate the handle (LogicError if invalid).
    //! Blocks are queued tail first, so the deepest blocks are evicted first. Frees nothing.
    ChainDemoteResult demote();

    //! Invalidate the handle without touching any page (LogicError if invalid).
    void release();

    [[nodiscard]] bool valid() const noexcept;

    //! Number of stored references, live or expired; 0 when invalid.
    [[nodiscard]] int numRefs() const noexcept;

private:
    std::shared_ptr<KvCacheManager> mManager;
    // nullopt once demoted, released or absorbed.
    std::optional<std::vector<WeakPtr<CommittedPage>>> mPageRefs;
};

// Independent host metadata for one request's layer group and beam. Events retain copy readiness,
// not storage ownership: use the indices only while the request is active and its version matches.
class PageStorageSnapshot
{
public:
    uint64_t version() const noexcept
    {
        return mVersion;
    }

    std::optional<int> row() const noexcept
    {
        return mRow;
    }

    std::vector<int> const& basePageIndices() const noexcept
    {
        return mBasePageIndices;
    }

    // A missing level accompanies BAD_PAGE_INDEX. Valid indices address slots in the indicated level.
    std::vector<std::optional<CacheLevel>> const& cacheLevels() const noexcept
    {
        return mCacheLevels;
    }

    // Contiguous complete sparse history on host; stops at the first missing or GPU mapping.
    int eligibleHistoryBlocks() const noexcept
    {
        return mEligibleHistoryBlocks;
    }

    std::vector<CachedCudaEvent> const& readyEvents() const noexcept
    {
        return mReadyEvents;
    }

    // Queue copy-completion dependencies without blocking the CPU or publishing device metadata.
    void waitReady(CudaStream stream) const;

private:
    friend class KvCache;
    uint64_t mVersion = 0;
    std::optional<int> mRow;
    std::vector<int> mBasePageIndices;
    std::vector<std::optional<CacheLevel>> mCacheLevels;
    int mEligibleHistoryBlocks = 0;
    std::vector<CachedCudaEvent> mReadyEvents;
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

    KvCache(KvCacheManager& manager, ReuseScope reuseScope, std::optional<BlockRadixTree::ReuseMatch> reuseMatch,
        std::optional<RequestIdType> id, PriorityCb priorityCb, std::optional<int> expectedPromptLength = std::nullopt,
        std::optional<bool> textOnly = std::nullopt, bool enableRequestStats = false);

    ~KvCache();

    KvCache(KvCache const&) = delete;
    KvCache& operator=(KvCache const&) = delete;

    // ---- State machine -----------------------------------------------------

    // Resume: check utilization and lock active pages at their required storage levels.
    // Optionally sets a new CUDA stream; if nullopt, uses the existing one.
    // isDecoding defaults to the current phase. A cache starts in prefill and cannot return to it
    // after decode admission. Set true when admitting a suspended request directly to decode.
    // Returns false if utilization too high or out of memory.
    bool resume(std::optional<CUstream> stream = std::nullopt, std::optional<bool> isDecoding = std::nullopt);

    // Enter decode only after prefill has submitted its final KV accesses. Offloads complete sparse
    // history, deferring pages still needed on GPU by another owner. Retries deferred pages even
    // with an unchanged watermark. Returns false on host OOM.
    bool enterDecode();

    bool isDecoding() const noexcept
    {
        return mIsDecoding;
    }

    // Suspend: detach from CUDA stream, unlock pages → PageHolder.
    void suspend();

    // Close: release all blocks back to KvCacheManager.
    void close();

    // Commit or discard request-local statistics accumulated since the previous scheduler commit.
    KVCacheStatsDelta commitPendingStats();
    void discardPendingStats();

    // Best-effort prefetch active pages to the target cache level.
    bool prefetch(CacheLevel target);

    // ---- Capacity / history ------------------------------------------------

    // Resize capacity and/or history_length.
    // Returns true on success, false when the resize ran out of pages and was rolled back.
    bool resize(std::optional<int> capacity, std::optional<int> historyLength = std::nullopt);

    // Convenience: set only capacity or history length.
    void setCapacity(int capacity);
    void setHistoryLength(int historyLength);

    //! Release this ACTIVE cache's own pages of blocks [begin, end) of one attention layer group while the cache stays
    //! open, so a finished request's pages can be freed piece by piece instead of all at close: a full-attention
    //! group's once their bytes were copied off the GPU, a window (sliding-window) group's once nothing reads the
    //! request's window again, while its full-attention pages stay held. The released blocks' base page indices
    //! become BAD. A window group needs stop_committing() first (a later commit would publish blocks without their
    //! window pages) and none of its scratch slots in use; after it, resize() and resume() throw. The caller must not
    //! run the cache again: only close it (never resume, suspend or grow it). Takes the manager's exclusive lock.
    //! Returns the number of pages released.
    int releaseBlockPages(LayerGroupId layerGroupId, int begin, int end);

    //! Internal explicit demotion of complete, locked sparse history. Takes the manager's exclusive lock.
    //! Duplicate pages and pages already in host history are ignored. Does not advance history length.
    //! Caller must ensure every owner has finished the execution phase that requires these pages on GPU.
    void offloadSparsePages(std::vector<SharedPtr<Page>> const& pages);

    // CPU-side invalidation for page indices, levels, readiness, eligibility and row/buffer bindings.
    // Several changes leave one pending refresh. Acknowledging an older version never clears it.
    uint64_t pageStorageVersion() const;
    bool pageStorageDirty() const;
    // Acknowledge only after refreshing every group/beam from snapshots of this same version.
    bool acknowledgePageStorage(uint64_t version);

    // Associate a consumer's stable row with this request; nullopt detaches it. Every bind
    // requires a refresh, including reuse of the same row number by a new consumer. Close detaches it.
    // Batch members must use Batch::add/remove instead of rebinding directly.
    void bindPageStorageRow(std::optional<int> row);
    std::optional<int> pageStorageRow() const;

    // Copies raw indices (no expansion or BAD-to-zero conversion) and readiness under the API lock.
    // Eligibility is zero for prefill, inactive requests and non-sparse layer groups.
    PageStorageSnapshot getPageStorageSnapshot(LayerGroupId lgId, BeamIndex beamIdx = kDefaultBeamIndex) const;

    // Call after submitting reads on another stream, before mutating/suspending/closing this cache.
    // Joins those reads into the request stream so its normal unlock/commit fences protect storage.
    // Snapshot acquisition, read submission and this call belong to the request's owning thread.
    void recordPageStorageRead(CudaStream stream);

    // ---- Committing tokens -------------------------------------------------

    // Commit tokens: finalises the oldest uncommitted block and makes it
    // available for reuse by other KvCaches.
    // For beam search, tokens must already be finalized and their KV data must
    // be in beam 0. Committing a full block releases the other beam pages.
    // is_end: if true, records a final reusable snapshot and stops committing.
    // This is a terminal-memory contract: callers must not perform later writes
    // to this KvCache's memory. The final live pages may be moved into the radix
    // tree instead of copied (SSM state and the last partial block).
    void commit(TokenSpan tokens, bool isEnd = false);

    // Stop committing (called by close() automatically).
    void stopCommitting();

    // ---- Page index queries ------------------------------------------------

    // Get base page indices (slot_id) for beamIdx × layerGroupId.
    // Returns a non-owning Span into the page-index buffer (owned by this KvCache, or by the
    // caller when set via setBasePageIndexBuf). The span is valid until the next resize(),
    // setBasePageIndexBuf() or close(); its contents are also rewritten by suspend()/resume() and offload.
    Span<int const> getBasePageIndices(LayerGroupId lgId, BeamIndex beamIdx = kDefaultBeamIndex) const;

    // Get aggregated (slot-level) page indices for one layer group + beam.
    // Returns one entry per block; bad blocks yield kBadPageIndex.
    // If valid_only=true, bad-index blocks are skipped entirely.
    std::vector<int> getAggregatedPageIndices(
        LayerGroupId lgId, BeamIndex beamIdx = kDefaultBeamIndex, bool validOnly = false) const;

    // Zero-copy page index buffer: copy current base indices into [buf, buf+len)
    // and arrange that future updateBasePageIndex calls write there too.
    // Pass buf=nullptr / len=0 to revert to the internal vector.
    void setBasePageIndexBuf(BeamIndex beamIdx, LayerGroupId lgId, int32_t* buf, int len);

    // ---- Introspection -----------------------------------------------------

    Status status() const noexcept
    {
        return mStatus;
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

    // ---- Superseded sliding-window anchor demotion (opt-in) ----------------
    //
    // When set, close() lowers the eviction priority of the reused sliding-window pages this
    // request has superseded: committed SWA pages of the matched prefix (sink blocks excluded)
    // whose current priority is above `priority` and above what this cache's priority callback
    // gives the same (ordinal, life cycle). With an endpoint priority callback, that is an old
    // prompt endpoint's window the request extended past; the window at its own endpoint keeps
    // its priority. Such pages are evicted before other prioritized pages, but stay reusable
    // until then. Eviction order only: prefix matching, page data and attention are unchanged.
    // Per-object setting (no lock); the demotion itself runs inside close() under the exclusive
    // API lock.
    void setSupersededAnchorPriority(std::optional<Priority> priority) noexcept
    {
        mSupersededAnchorPriority = priority;
    }

    std::optional<Priority> supersededAnchorPriority() const noexcept
    {
        return mSupersededAnchorPriority;
    }

    // Number of pages close() demoted (0 before close or when disabled).
    int numDemotedAnchorPages() const noexcept
    {
        return mNumDemotedAnchorPages;
    }

    std::vector<TokenIdExt> const& committedTokens() const noexcept
    {
        return mCommittedTokens;
    }

    ReuseScope const& reuseScope() const noexcept
    {
        return mReuseScope;
    }

    // Plan dropping SWA blocks needed only by the next conversation turn.
    //
    // The plan covers committed pages in each SWA life cycle's current attention
    // window. Sparse history, full-attention, and attention-sink blocks are excluded because
    // later turns may still need them. An SSM life cycle contributes its final block. Must be
    // called after stopCommitting(). Returns nullptr without creating a plan if
    // any required SWA page is unavailable. Mirrors Python's
    // _KVCache.plan_committed_block_drop().
    //
    // Every returned handle must be dropped -- via drop() or destruction -- before the manager is
    // shut down: applying a plan takes the manager's API lock and mutates its state.
    std::unique_ptr<PlannedDropHandle> planCommittedBlockDrop();

    // Plan an idle-chain demotion of this cache's committed blocks [fromBlock, numCommittedBlocks): collects the
    // tree page of every full-attention (non-sparse, no window) life cycle, by walking the committed tree blocks
    // (no match, no hashing). Stops at the first missing or orphan tree block, or the first block without a
    // full-attention page. Must be called after stopCommitting(). Returns nullptr when the manager has a sparse or
    // SSM life cycle or no full-attention life cycle, when nothing is committed, or when nothing was collected.
    std::unique_ptr<ChainDemoteHandle> planCommittedChainDemote(int fromBlock);

    // Plan moving this cache's committed chain away (see chainAway.h): weak references to the committed tree blocks
    // [0, numCommittedBlocks) in ordinal order, stopping at the first missing or orphan block. `tag` (non-zero)
    // marks the blocks the handle releases. Must be called after stopCommitting(). Returns nullptr when the model
    // has no single movable full-attention life cycle (moveableFullAttentionLifeCycle) or nothing is committed.
    std::unique_ptr<ChainAwayHandle> planCommittedChainAway(uint64_t tag);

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

    // Mirrors Python's cuda_stream setter: if already on a stream AND active,
    // make the new stream wait for the old one before switching (cross-stream sync).
    void setCudaStream(CUstream stream)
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

    // Return scratch metadata for a layer group, or nullopt if no scratch blocks.
    std::optional<ScratchDesc> getScratchDesc(LayerGroupId lgId) const;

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

    // Whether the given page index mode is supported (SHARED requires no scratch slots).
    bool supportsIndexMode(PageIndexMode mode) const;

    // ---- Internal callbacks (called by SharedPageLock) ----------------------

    // Caller holds the manager's exclusive API lock, including when updating another owner's table.
    int updateBasePageIndex(BeamIndex bi, BlockOrdinal ord, LifeCycleId lc, int value);

    std::optional<RequestIdType> id; // opaque identifier (mirrors Python's id field)

private:
    friend class KvCacheIntrospection;
    friend class UniqPageLock;
    friend class Batch;
    friend std::vector<SharedPageLock> batchedLockPages(
        KvCache& kvCache, std::vector<BatchedLockTarget> const& targets);

    void onPageStorageChanged() noexcept;

    // Activate: lock active pages at their required levels. mCudaStream must already be set.
    // Internal — called by resume(). Not public (mirrors Python where activate() doesn't exist).
    void activate();

    // Release active locks and scratch slots without recording a scheduler suspension.
    void _deactivate();

    // Prefill and writable pages require GPU storage. Decode keeps cold sparse history on host.
    CacheLevel _lockLevel(Page const& page, BlockOrdinal ordinal) const;

    // Offload GPU pages in the supplied complete-history range and retry deferred history.
    // Pages stay on GPU until they belong to every live owner's complete decode history.
    // The candidate watermark is visible only under the exclusive API lock until offload succeeds.
    void _offloadSparseHistory(HalfOpenRange<BlockOrdinal> range, int historyLength);
    void _publishHistoryLength(int historyLength);

    // Internal helpers.
    // Turn the per-block cache levels observed while holding the matched pages into logical token
    // counts. Called at the end of _setupForReuse, which collects them in the same walk.
    void _finalizeCachedTokensByLevel(
        int numTokens, TypedVec<BlockOrdinal, CacheLevel> const& attentionLevels, std::optional<CacheLevel> ssmLevel);
    void _setupForReuse(BlockRadixTree::ReuseMatch const& match);
    // Reconstruct the committed token sequence from a match's blocks (mirrors
    // Python's _get_matched_tokens); used when reuse-matching no longer has the
    // raw input tokens in scope.
    std::vector<TokenIdExt> _getMatchedTokens(BlockRadixTree::ReuseMatch const& match) const;
    void _clearBlocks();
    // Copy `srcPage` into a new committed page attached to `treeBlock` for lifecycle
    // `lcIdx`, recording `numTokensInBlock` as the page's token count. Returns the page
    // now in the slot, or nullptr on OOM in all levels. No-op (returning the existing
    // page) if the block already holds a page covering at least that many tokens.
    CommittedPage* _copyPageToTreeBlock(
        SharedPtr<Block> const& treeBlock, LifeCycleId lcIdx, SharedPtr<Page> const& srcPage, int numTokensInBlock);

    // Snapshot live SSM state to `treeBlock` reusable at `numTokens` committed tokens.
    // If `move`, the live SSM page is moved (not copied) into the tree — the caller
    // must guarantee no later writes to this KvCache's memory.
    void _snapshotSsmToTreeBlock(
        SharedPtr<Block> const& treeBlock, LifeCycleId ssmLcId, int numTokens, bool move = false);

    // Snapshot a partial (non-full) final block at `ordinal` into the radix tree,
    // copying partial attention pages and optionally the SSM snapshot.
    void _snapshotPartialBlockToTree(BlockOrdinal ordinal, bool commitSsm);
    // Returns [stale_begin, stale_end) block ordinal range for a SWA lifecycle.
    HalfOpenRange<BlockOrdinal> _getStaleRange(int historyLength, LifeCycle const& lc) const;

    // Backup entry for rollback after _unlockStaleBlocks.
    struct StaleBackup
    {
        BlockOrdinal ordinal;
        BeamIndex beamIdx;
        LifeCycleId lcId;
        SharedPtr<PageHolder> holder;
        CacheLevel cacheLevel;
    };

    // Unlock stale SWA blocks. Returns backup holders for rollback.
    std::vector<StaleBackup> _unlockStaleBlocks(int historyLength);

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

    bool _shortcutSetHistoryLength(int historyLength);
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

    // Lower the eviction priority of superseded reused SWA pages (see setSupersededAnchorPriority).
    // Caller holds the exclusive API lock. Returns the number of pages demoted.
    int _demoteSupersededAnchors(Priority priority);

    // Release stale held uncommitted pages for SWA layers after committing stops.
    // Mirrors Python's _on_stop_committing().
    void _onStopCommitting();

    // Commit a single block at ordinal `ord`.
    // `isLast` mirrors Python's is_last parameter: when True (or on VIRTUAL_STOP),
    // transitions to USER_STOP and calls _onStopCommitting() internally.
    // Caller must have recordEventScope() open so finishEvent() works.
    // `commitSsm` snapshots the current SSM state for this block; `moveSsm`
    // moves (vs copies) the live SSM page into the tree (caller must guarantee
    // no later writes to this KvCache's memory). Mirrors Python's _commit_block.
    void _commitBlock(int ord, bool isLast, bool commitSsm = false, bool moveSsm = false);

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
    TypedVec<LifeCycleId, TakenPage> _takeUncommittedPage(
        SeqBlock& sb, BeamIndex beamIdx, std::optional<LifeCycleId> skipLc = std::nullopt);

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

    // Release all scratch slots back to storage.
    void _freeScratchSlots();

    // Whether any lifecycle would require scratch blocks at the current state.
    bool _wouldUseSwaScratchBlocks() const;
    int _swaScratchMaxRewindLen() const;

    // Page index table management.
    // _basePageIndices[beamIdx][lcId][blockOrdinal] = slotId or BAD
    void _checkPageIndexBufferCapacity(BlockOrdinal newNumBlocks) const;
    void _resizePageIndexBuffers(BlockOrdinal newNumBlocks);

    std::shared_ptr<KvCacheManager> mManager;
    ReuseScope mReuseScope;
    PriorityCb mPriorityCb;
    std::optional<CUstream> mCudaStream;
    Status mStatus;
    CommitState mCommitState;
    BeamIndex mBeamWidth;
    int mCapacity;
    int mHistoryLength;
    bool mIsDecoding = false;
    // Retry by scanning current blocks; deferred work does not retain pages or other requests.
    bool mHasDeferredSparseOffload = false;
    std::optional<int> mExpectedPromptLength;
    bool mGenerationAllocReady = false;

    // Page index tables: [beamIdx][lcId] → either an internal vector or an external span.
    // Mirrors Python's IndexSeq = array.array | memoryview.
    using PageIndexBuf = std::variant<std::vector<int>, Span<int>>;
    using LifeCyclePageIndexBuffers = TypedVec<LifeCycleId, PageIndexBuf>;
    using BeamPageIndexBuffers = TypedVec<BeamIndex, LifeCyclePageIndexBuffers>;
    BeamPageIndexBuffers mBasePageIndices;
    Batch* mPageStorageBatch = nullptr; // Non-owning; both destructors detach membership.
    uint64_t mPageStorageVersion = 0;
    bool mPageStorageDirty = true;
    std::optional<int> mPageStorageRow;

    TypedVec<BlockOrdinal, SeqBlock> mBlocks;

    std::vector<TokenIdExt> mCommittedTokens;
    // Initial current-residency provenance, observed before reused pages are held or promoted.
    CountsByLevel mCachedTokensByLevel;
    std::optional<CacheLevel> mLastCachedTokenLevel;
    // Resolved per-sequence text-only state after applying the manager default.
    bool mTextOnly = false;
    int mNumReusableTokensBeforeHybridPruning;
    int mNumReusableTokensBeforePruning;
    // Matched (reused) block count at creation; bounds the superseded-anchor demotion walk.
    int mNumMatchedBlocks = 0;
    std::optional<Priority> mSupersededAnchorPriority;
    int mNumDemotedAnchorPages = 0;
    bool mEnableRequestStats = false;
    int mNumCommittedBlocks;
    std::optional<CachedCudaEvent> mFinishEvent;
    int mTokensPerBlock;
    Average mAvgHistoryLength;
    Average mAvgCapacity;

    // SSM pages: [beamIdx][lcId] — always initialized (empty entries = monostate).
    BeamBlockPages mSsmBlocks;
    //! Pages releaseBlockPages() released: an attention block may then hold no page while active.
    int mReleasedPages = 0;
    //! releaseBlockPages() released a window group's pages: the cache may only be closed (resize and resume throw).
    bool mWindowReleased = false;
    bool mNeverResumed = true;
    bool mHasResumed = false; // Successful admission, independent of completed deferred copies.

    PendingStats mPendingStats;

    // SWA scratch slot support.
    bool mEnableSwaScratchReuse = false;
    TypedVec<LifeCycleId, std::vector<ScratchSlotLock>> mScratchSlots;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
