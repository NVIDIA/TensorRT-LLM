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
#include "kv_cache_manager_v2/evictionController.h"
#include "kv_cache_manager_v2/lifeCycleRegistry.h"
#include "kv_cache_manager_v2/storage/core.h"
#include "kv_cache_manager_v2/storagePolicy.h"
#include "kv_cache_manager_v2/utils/cudaEvent.h"
#include "kv_cache_manager_v2/utils/funcGuard.h"
#include "kv_cache_manager_v2/utils/sharedPtr.h"

#include <chrono>
#include <functional>
#include <map>
#include <optional>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// Forward declarations to break circular includes.
class StorageManager;
class KvCache;
class UncommittedPage;
class PageHolder;
class UniqPageLock;
class SharedPageLock;
class Page;
using RetentionExpiryQueue = std::multimap<std::chrono::steady_clock::time_point, WeakPtr<Page>>;

//! Why a page changed level (the move counters of the storage manager).
enum class MoveCause : uint8_t
{
    kPressure = 0,  //!< evicted along a kPressure / kBoth entry to make room
    kAlgorithm = 1, //!< an algorithm's transfer along a kAlgorithm / kBoth entry
    kReturn = 2,    //!< a request took it back along a kReturn entry (resume, reuse)
    kPrefetch = 3,  //!< main's prefetch
};
inline constexpr size_t kNumMoveCauses = 4;

//! What a general transfer did with one block (KvCache::transferBlocks, KvCacheManager::transferReuse). The first
//! that applies, in this order: kNoPage, kNotAllowed, kAlreadyThere, kBusy, kNoSpace, kMoved.
enum class TransferResult : uint8_t
{
    kMoved = 0,        //!< every selected page that was elsewhere is at the destination now
    kAlreadyThere = 1, //!< every selected page was at the destination
    kBusy = 2,         //!< a selected page is locked by a request outside the call, or by one that did not name it
    kNoSpace = 3,      //!< the destination had no room left for the pages of this block
    kNotAllowed = 4,   //!< the transition matrix has no kAlgorithm / kBoth entry for a page's level and the
                       //!< destination; or a request still writes the page (uncommitted, or not full); or the
                       //!< layer group has no slots there; or a running request could not read it there
    kNoPage = 5,       //!< the request has no such block, or no page of a selected layer group in it
};

//! What the manager knows about one page, as plain data (one per block of a query).
struct PageInfo
{
    int8_t level = -1;           //!< cache level index; -1 = no page
    uint8_t status = 2;          //!< PageStatus: 0 LOCKED (a running request reads it), 1 HELD (a suspended request
                                 //!< or a prefetch keeps it), 2 DROPPABLE (only the reuse tree has it)
    bool committed = false;      //!< in the reuse tree
    bool full = false;           //!< committed with tokens_per_block tokens
    bool lockedByCaller = false; //!< the request that asked has it locked (always false for tree queries)
    bool queued = false;         //!< in an eviction queue: memory pressure can take it
    uint8_t priority = 0;        //!< 0..100
    uint16_t numLockers = 0;     //!< requests (and beams) that share its lock; 0 when not LOCKED
    int32_t slot = -1;           //!< slot id at its level
    uint32_t bytes = 0;          //!< bytes of the page at its level
    uint64_t queuedSeq = 0;      //!< order key in its queue: within one priority the smaller leaves first; 0 = not queued
    int8_t pressureTarget = -1;  //!< the page's own pressure target (Page::pressureTarget), a cache level; -1 = none
};

//! One allocation for the pages a request creates together, with their holders and locks, so
//! that walking a request's pages stays local in memory however long the process has run.
using PageSlab = SlabArena<UncommittedPage, PageHolder, UniqPageLock>;

// ---------------------------------------------------------------------------
// Page — base class for all KV-cache pages.
// Inherits from Slot (holds slotId + readyEvent).
// Mirrors Python's Page(Slot) dataclass.
// ---------------------------------------------------------------------------
class Page : public Slot, public EnableSharedFromThis<Page>
{
public:
    StorageManager* manager;
    LifeCycleId lifeCycle;
    CacheLevel cacheLevel;
    WeakPtr<PageHolder> holder;     // empty → DROPPABLE
    std::optional<NodeRef> nodeRef; // present → scheduled for eviction
    //! Dedupes the pages of one batched call: the StorageManager::nextVisitStamp() of the last call that took it.
    uint64_t visitStamp = 0;
    //! Order key in its eviction queue (StorageManager's eviction clock when it was queued); kept when a failed
    //! eviction puts the page back at the front. Meaningful only while scheduledForEviction().
    uint64_t queuedSeq = 0;

    Page(StorageManager* mgr, LifeCycleId lc, CacheLevel level, Priority prio);

    virtual ~Page();

    virtual bool isCommitted() const = 0;

    bool isPrivate() const;

    Priority priority() const noexcept
    {
        return mPriority;
    }

    //! Apply a request claim, preserving priority when unspecified and replacing its duration.
    void claimRetention(std::optional<Priority> priority, std::optional<std::chrono::milliseconds> duration);
    //! The duration of the current claim, if any.
    [[nodiscard]] std::optional<std::chrono::milliseconds> retentionDuration() const noexcept
    {
        return mRetentionDuration;
    }

    //! The page's own pressure target: the level it goes to when memory pressure takes it out of a level whose row
    //! of the transition matrix has a pressure entry to that target. nullopt (the default), or no such entry from
    //! the level the page is in: the successor of that level. Written only by StorageManager::setPressureTarget
    //! (an algorithm, between steps); the pressure path only reads it. Kept by every move that keeps the page's
    //! precision and by the commit of the page; cleared by a move that changes the precision.
    [[nodiscard]] std::optional<CacheLevel> pressureTarget() const noexcept
    {
        return mPressureTarget < 0 ? std::nullopt : std::optional<CacheLevel>{CacheLevel{mPressureTarget}};
    }
    void inheritRetention(Page const& source);
    bool hasRetentionConsumers() const;
    FuncGuard<std::function<void()>> borrowRetentionForCopy();

    PageStatus status() const noexcept;

    // Locality domain whose memory backs this page's slot; nullopt off a localized GPU tier.
    [[nodiscard]] std::optional<LocalityDomainId> localityDomainId() const;

    bool scheduledForEviction() const noexcept
    {
        return nodeRef.has_value();
    }

    // Prevent the page from being dropped (returns/creates a PageHolder, in `slab` when given).
    SharedPtr<PageHolder> hold(PageSlab* slab = nullptr);

    // Acquire a shared lock at the current level. The caller handles any migration.
    // skip_wait: caller guarantees the page is ready on kvCache's stream.
    SharedPageLock lock(KvCache& kvCache, BeamIndex beamIndex, BlockOrdinal ordinal, LifeCycleId lifeCycle,
        bool skipWait = false, PageSlab* slab = nullptr);

private:
    friend class StorageManager;
    friend class UncommittedPage; // convertToCommitted() hands the pressure target to the committed page
    Priority mPriority;
    int8_t mPressureTarget = -1; // a cache level, or -1 = none
    int mPartialCopyHolders = 0;
    std::optional<std::chrono::milliseconds> mRetentionDuration;
    std::optional<RetentionExpiryQueue::iterator> mRetentionExpiry;
};

// ---------------------------------------------------------------------------
// CommittedPage — page associated with a Block in the radix tree.
//
// A committed page is immutable — all access after commit is read-only.
//
// We intentionally do not add a separate read event to track read completion.
// The inherited Slot::readyEvent serves double duty: after commit or migration
// it represents write completion; after UniqPageLock is destroyed it is set to
// the merged finish events of all prior readers.  This means a new reader may
// unnecessarily wait for a prior reader (read-after-read on immutable data),
// but this is functionally correct, only occurs when the lock is fully released
// between reuses, and saves one event field per committed page — a worthwhile
// tradeoff given the potentially huge number of committed pages in the system.
// ---------------------------------------------------------------------------
class CommittedPage : public Page
{
public:
    Block* block;

    // Token count recorded for this page. It is usually block->tokens.size(), but a
    // snapshot taken at an earlier token boundary may live in a block that spans more
    // tokens — see addOrGetExistingBlock() and KvCache::_snapshotPartialBlockToTree().
    //
    // Attention and SSM life cycles interpret it differently:
    //   * for attention pages, it is the number of leading tokens with valid per-token KV,
    //     so the page is reusable for any prefix up to that count (compare with `>=`);
    //   * for an SSM page, it is the exact recurrent-state checkpoint, so reuse must be
    //     truncated to exactly that boundary.
    int numTokensInBlock;

    // Number of outstanding PlannedDropHandles that intend to drop this page.
    // Mirrors Python's CommittedPage.planned_drop_count.
    int plannedDropCount{0};

    CommittedPage(StorageManager* mgr, SharedPtr<Block> blk, LifeCycleId lc, CacheLevel level, int numTokensInBlock,
        Priority prio);

    ~CommittedPage() override;

    bool isCommitted() const override
    {
        return true;
    }
};

// ---------------------------------------------------------------------------
// UncommittedPage — page associated with a live KvCache sequence.
// ---------------------------------------------------------------------------
class UncommittedPage : public Page
{
public:
    KvCache* kvCache;
    BlockOrdinal ordinal;
    BeamIndex beamIndex;
    //! Reserved for a block whose bytes arrive from a peer (disaggregated serving, KvCache::resizeIncoming): the
    //! request does not write into this page, the peer writes the whole page in the format of the level the page
    //! is at. Such a page is created at the read-in-place level and is locked there like a committed page
    //! (StorageManager::lockLevel); every other uncommitted page lives at the hot level only. The mark ends with
    //! the page: the committed page a commit makes of it is an ordinary committed page at the same level.
    bool incoming = false;

    UncommittedPage(KvCache& kvc, BlockOrdinal ord, LifeCycleId lc, CacheLevel level, BeamIndex bi = kDefaultBeamIndex);

    ~UncommittedPage() override;

    bool isCommitted() const override
    {
        return false;
    }

    // Convert this UncommittedPage into a CommittedPage and attach to `block`.
    // The UncommittedPage becomes invalid (slot transferred to CommittedPage).
    //
    // `numTokensInBlock` records the page's token count. See
    // CommittedPage::numTokensInBlock for its attention and SSM interpretations.
    // An attention page takes the retention of `retentionSource` if given (the block's page it supersedes), else its
    // own. The committed page keeps this page's pressure target (it is the same page in the same slot), or, when
    // this page has none, the one of the page it supersedes.
    SharedPtr<CommittedPage> convertToCommitted(SharedPtr<Block> block, CachedCudaEvent readyEvent,
        int numTokensInBlock, Page const* retentionSource = nullptr);
};

// ---------------------------------------------------------------------------
// PageHolder — prevents a page from being dropped (HELD status).
// Mirrors Python's _PageHolder.
// ---------------------------------------------------------------------------
class PageHolder : public EnableSharedFromThis<PageHolder>
{
public:
    explicit PageHolder(SharedPtr<Page> page);
    ~PageHolder();

    PageHolder(PageHolder const&) = delete;
    PageHolder& operator=(PageHolder const&) = delete;

    // Acquire a shared lock (creates or reuses the UniqPageLock, creating it in `slab` when given).
    SharedPageLock lock(KvCache& kvCache, BeamIndex beamIndex, BlockOrdinal ordinal, LifeCycleId lifeCycle,
        bool skipWait = false, PageSlab* slab = nullptr);

    SharedPtr<Page> page;
    WeakPtr<UniqPageLock> uniqLock; // non-null → LOCKED
};

// ---------------------------------------------------------------------------
// UniqPageLock — locks a page to prevent eviction (LOCKED status).
// Owns finish events from all SharedPageLocks it issued.
// Mirrors Python's _UniqPageLock.
// ---------------------------------------------------------------------------
class UniqPageLock : public EnableSharedFromThis<UniqPageLock>
{
public:
    explicit UniqPageLock(SharedPtr<PageHolder> holder);
    ~UniqPageLock();

    UniqPageLock(UniqPageLock const&) = delete;
    UniqPageLock& operator=(UniqPageLock const&) = delete;

    // Issue a SharedPageLock to a specific (kvCache, beam, ordinal, lifecycle).
    SharedPageLock share(
        KvCache& kvCache, BeamIndex beamIndex, BlockOrdinal ordinal, LifeCycleId lifeCycle, bool skipWait);

    SharedPtr<Page> const& page() const;

    // Append a finish event, merging when count exceeds 32 to prevent unbounded growth.
    void notifyFinish(CachedCudaEvent event);

    using FinishEvents = FinishEventVec<CachedCudaEvent>;

    SharedPtr<PageHolder> holder;
    FinishEvents finishEvents;
};

// ---------------------------------------------------------------------------
// LockOwner — identifies who holds a SharedPageLock.
// ---------------------------------------------------------------------------
struct LockOwner
{
    KvCache* kvCache;
    BeamIndex beamIndex;
    BlockOrdinal ordinal;
    LifeCycleId lifeCycle;
};

// ---------------------------------------------------------------------------
// SharedPageLock — one user's hold on an active page lock.
// Mirrors Python's _SharedPageLock.
// ---------------------------------------------------------------------------
class SharedPageLock
{
public:
    SharedPageLock(SharedPtr<UniqPageLock> uniqLock, KvCache& kvCache, BeamIndex beamIndex, BlockOrdinal ordinal,
        LifeCycleId lifeCycle, bool skipWait);

    ~SharedPageLock();

    SharedPageLock(SharedPageLock&&) noexcept;
    SharedPageLock& operator=(SharedPageLock&&) noexcept;

    SharedPageLock(SharedPageLock const&) = delete;
    SharedPageLock& operator=(SharedPageLock const&) = delete;

    // Explicitly release the lock (called by destructor if not already released). With
    // keepPageIndex the owner's page-index entry is left for the owner to invalidate in bulk.
    SharedPtr<Page> unlock(bool keepPageIndex = false);

    [[nodiscard]] SharedPtr<Page> const& page() const;

    [[nodiscard]] bool isValid() const noexcept
    {
        return mUniqLock != nullptr;
    }

private:
    // Internal helpers that update KvCache page index tables.
    void acquirePageIndex();
    void releasePageIndex();

    SharedPtr<UniqPageLock> mUniqLock;
    LockOwner mUser;
};

// ---------------------------------------------------------------------------
// BatchedLockTarget — one page to lock, named by beam, ordinal and life cycle.
// ---------------------------------------------------------------------------
struct BatchedLockTarget
{
    SharedPtr<Page> page;
    BeamIndex beamIndex;
    BlockOrdinal ordinal;
    LifeCycleId lifeCycle;
};

// ---------------------------------------------------------------------------
// batchedLockPages — restore pages to their intended levels, then lock them.
// Returns one SharedPageLock per target.
// Only promotes cold pages; GPU-to-host offload has a separate ownership handoff.
// ---------------------------------------------------------------------------
std::vector<SharedPageLock> batchedLockPages(KvCache& kvCache, std::vector<BatchedLockTarget> const& targets);

// ---------------------------------------------------------------------------
// ScratchSlotLock — manages a scratch slot for SWA prefill memory reuse.
// Wraps a Slot with owner (KvCache) and lifecycle references.
// On destruction, releases the slot back to the hot storage pool.
// Mirrors _page.py::ScratchSlotLock.
// ---------------------------------------------------------------------------
class ScratchSlotLock
{
public:
    ScratchSlotLock(Slot slot, KvCache& owner, LifeCycleId lifeCycle, bool skipWait = false);
    ~ScratchSlotLock();

    ScratchSlotLock(ScratchSlotLock&& other) noexcept;
    ScratchSlotLock& operator=(ScratchSlotLock&& other) noexcept;

    ScratchSlotLock(ScratchSlotLock const&) = delete;
    ScratchSlotLock& operator=(ScratchSlotLock const&) = delete;

    // Detach and return the slot (transfers ownership to caller).
    Slot detachSlot();

    // Release the slot back to storage manager.
    void unlock();

    Slot const& slot() const noexcept
    {
        return mSlot;
    }

private:
    Slot mSlot;
    KvCache* mOwner;
    LifeCycleId mLifeCycle;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
