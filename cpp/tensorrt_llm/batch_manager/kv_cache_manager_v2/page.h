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
    bool hostDropHandled{false}; //!< Set once eviction has handed this page off, so its destruction does not again.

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
    Priority mPriority;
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
    // own.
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
struct LockOwner
{
    KvCache* kvCache;
    BeamIndex beamIndex;
    BlockOrdinal ordinal;
    LifeCycleId lifeCycle;
    bool operator==(LockOwner const&) const = default;
};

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

    //! Record a copy ordered after page readiness, finished readers, and all live owners' prior work.
    void recordMigrationEvent(CachedCudaEvent const& event);

    //! Move the locked page to another slot at the same level (copy-based rebalancing, in place),
    //! republish its index to every owner, and return the source slot. The copy must already be
    //! fenced through recordMigrationEvent(). Caller holds the API lock.
    [[nodiscard]] Slot relocate(Slot&& slot);

    //! Every (cache, beam, ordinal, life cycle) currently holding a shared lock on this page.
    std::vector<LockOwner> const& owners() const noexcept
    {
        return mOwners;
    }

    SharedPtr<PageHolder> holder;
    FinishEvents finishEvents;

private:
    friend class SharedPageLock;
    void removeOwner(LockOwner const& owner);
    std::vector<LockOwner> mOwners;
};

// ---------------------------------------------------------------------------
// LockOwner — identifies who holds a SharedPageLock.
// ---------------------------------------------------------------------------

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

    //! In-place relocation: take over `slot` (same pool group, its data already copied there) and
    //! return the previous one for the caller to release. Scratch slot ids are read afresh from
    //! KvCache::getScratchDesc() each step, so there is no page-index buffer to republish to.
    [[nodiscard]] Slot relocate(Slot&& slot);

    Slot const& slot() const noexcept
    {
        return mSlot;
    }

    KvCache& owner() const noexcept
    {
        return *mOwner;
    }

    LifeCycleId lifeCycle() const noexcept
    {
        return mLifeCycle;
    }

private:
    Slot mSlot;
    KvCache* mOwner;
    LifeCycleId mLifeCycle;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
