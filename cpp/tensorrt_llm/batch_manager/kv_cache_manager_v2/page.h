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
#include "kv_cache_manager_v2/utils/cudaEvent.h"
#include "kv_cache_manager_v2/utils/sharedPtr.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// Forward declarations to break circular includes.
class StorageManager;
class KvCache;
class PageHolder;
class UniqPageLock;
class SharedPageLock;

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
    // PrioritizedEvictionPolicy keys a scheduled page's sub-queue by evictionPriority(), which equals
    // this value unless the page is demoted. Changing it while the page is scheduled would erase from
    // the wrong list, so change it only while the page is not scheduled (KvCacheManager::reprioritizeCommittedBlocks
    // takes it out of the queue first) or through StorageManager::setPriority(), which re-queues a scheduled page.
    Priority priority;
    WeakPtr<PageHolder> holder;     // empty → DROPPABLE
    std::optional<NodeRef> nodeRef; // present → scheduled for eviction
    // Evict-first mark set by ChainDemoteHandle::demote(). Guarded by the exclusive API lock. It changes
    // only while the page is unscheduled, or through StorageManager::demote()/undemote(), which remove the
    // page from its eviction list, flip the flag and push it back; flipping it in place would erase the page
    // from the wrong list. Implies the page is committed and was DROPPABLE when the mark was set.
    bool demoted{false};

    Page(StorageManager* mgr, LifeCycleId lc, CacheLevel level, Priority prio);

    virtual ~Page();

    virtual bool isCommitted() const = 0;

    // An ExternalPage: a GPU slot lent to an owner outside the radix tree and the KvCaches
    // (KvCacheManager::borrowExternalPages). Evictable while DROPPABLE, like a committed page.
    virtual bool isExternal() const
    {
        return false;
    }

    PageStatus status() const noexcept;

    bool scheduledForEviction() const noexcept
    {
        return nodeRef.has_value();
    }

    //! Key of the eviction list this page is scheduled in.
    [[nodiscard]] Priority evictionPriority() const noexcept
    {
        return demoted ? kPriorityDemoted : priority;
    }

    // Prevent the page from being dropped (returns/creates a PageHolder).
    SharedPtr<PageHolder> hold();

    //! Return the lock destination for read-only use, preserving pages already at the hot GPU level.
    //! Cold sparse pages use host memory; callers must force writable pages to GPU.
    [[nodiscard]] CacheLevel queryLockLevel() const;

    // Acquire a shared lock at the current level. The caller handles any migration.
    // skip_wait: caller guarantees the page is ready on kvCache's stream.
    SharedPageLock lock(
        KvCache& kvCache, BeamIndex beamIndex, BlockOrdinal ordinal, LifeCycleId lifeCycle, bool skipWait = false);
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
    SharedPtr<CommittedPage> convertToCommitted(
        SharedPtr<Block> block, CachedCudaEvent readyEvent, int numTokensInBlock);
};

// ---------------------------------------------------------------------------
// ExternalPage — one GPU slot lent to an owner outside the radix tree and the KvCaches
// (DEP-KVCM's context L1 store: KvCacheManager::borrowExternalPages).
//
// The owner names the page by `tag` and holds it HELD (its PageHolder lives in the
// StorageManager's external table) while it copies into or out of the slot. Released to
// DROPPABLE, the page sits in the eviction queue at its priority, and the eviction list owns
// it: an allocation that cannot be met otherwise evicts it like a droppable committed page
// (allocation never waits). Destroyed that way it records `tag` as revoked, which the owner
// drains at its next step boundary, and bumps the slot's generation word before the slot goes
// back to the pool (StorageManager::externalGenerations), so a reader that copies the slot
// without the owner's help sees the word change before any new owner's write lands.
// Only single-level (GPU-only) configurations lend slots: an evicted external page is
// dropped, never migrated.
// ---------------------------------------------------------------------------
class ExternalPage : public Page
{
public:
    uint64_t tag;
    // Set when the owner gives the slot back or moves it to a replacement page: no revocation.
    bool released{false};

    ExternalPage(StorageManager* mgr, LifeCycleId lc, Priority prio, uint64_t externalTag);

    ~ExternalPage() override;

    bool isCommitted() const override
    {
        return false;
    }

    bool isExternal() const override
    {
        return true;
    }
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

    // Acquire a shared lock (creates or reuses the UniqPageLock).
    SharedPageLock lock(
        KvCache& kvCache, BeamIndex beamIndex, BlockOrdinal ordinal, LifeCycleId lifeCycle, bool skipWait = false);

    SharedPtr<Page> page;
    WeakPtr<UniqPageLock> uniqLock; // non-null → LOCKED
};

//! Identifies one live SharedPageLock independently of the lock object's address.
struct LockOwner
{
    KvCache* kvCache;
    BeamIndex beamIndex;
    BlockOrdinal ordinal;
    LifeCycleId lifeCycle;

    bool operator==(LockOwner const&) const = default;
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

    //! Validate complete sparse history for every owner and prepare non-allocating completion updates.
    void prepareSparseOffload(KvCache const& requestingCache);

    //! Validate a locked host page and prepare non-allocating completion updates for shared promotion.
    void prepareSparsePromotion();

    //! Record a copy ordered after page readiness, finished readers, and all live owners' prior work.
    void recordMigrationEvent(CachedCudaEvent const& event);

    //! Publish a GPU/host handoff to every owner and return the fenced source slot. Caller holds the API lock.
    [[nodiscard]] Slot moveToCacheLevel(CacheLevel destination, Slot&& slot);

    std::vector<LockOwner> const& owners() const noexcept
    {
        return mOwners;
    }

    SharedPtr<PageHolder> holder;
    std::vector<CachedCudaEvent> finishEvents;

private:
    friend class SharedPageLock;
    void removeOwner(LockOwner const& owner);

    std::vector<LockOwner> mOwners;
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

    // Explicitly release the lock (called by destructor if not already released).
    SharedPtr<Page> unlock();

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
// BatchedLockTarget — page, owner, and intended storage level for a lock.
// ---------------------------------------------------------------------------
struct BatchedLockTarget
{
    SharedPtr<Page> page;
    BeamIndex beamIndex;
    BlockOrdinal ordinal;
    LifeCycleId lifeCycle;
    CacheLevel cacheLevel = kHotLevel;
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
// GPU-only: on destruction, releases the slot back to the GPU storage pool.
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
