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

#include "kv_cache_manager_v2/page.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/kvCache.h"        // for KvCache
#include "kv_cache_manager_v2/kvCacheManager.h"
#include "kv_cache_manager_v2/storageManager.h" // for StorageManager
#include "kv_cache_manager_v2/utils/math.h"
#include "kv_cache_manager_v2/utils/prefetch.h"

#include "tensorrt_llm/common/assert.h"

#include <algorithm>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace detail
{
std::atomic<size_t> gLiveSlabBytes{0};
} // namespace detail

size_t liveSlabBytes() noexcept
{
    return detail::gLiveSlabBytes.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

Page::Page(StorageManager* mgr, LifeCycleId lc, CacheLevel level, Priority prio)
    : manager(mgr)
    , lifeCycle(lc)
    , cacheLevel(level)
    , nodeRef(std::nullopt)
    , mPriority(prio)
{
}

bool Page::isPrivate() const
{
    return !isCommitted() && !requiresPrefixCoverage(manager->lifeCycles()[lifeCycle]);
}

Page::~Page()
{
    KVCM2_POISON_ON_EXCEPT(
        [this]()
        {
            manager->cancelRetentionExpiry(*this);
            TLLM_CHECK_DEBUG_WITH_INFO(status() == PageStatus::DROPPABLE && !scheduledForEviction(),
                "Page destroyed while still held or scheduled for eviction");
            if (hasValidSlot())
            {
                manager->onPageDestroyed(*this);
                Slot s;
                s.setSlotId(slotId());
                s.readyEvent = std::move(readyEvent);
                resetSlot();
                if (!manager->unfencedDiskIo())
                {
                    diskIoTicket.reset();
                    diskBackgroundWrite.reset();
                    pendingWriteOutTicket.reset();
                    manager->releaseSlot(lifeCycle, cacheLevel, std::move(s));
                }
                else
                {
                    auto holdTicket = std::move(diskIoTicket);
                    auto bgWrite = diskBackgroundWrite.lock();
                    diskBackgroundWrite.reset();
                    if (pendingWriteOutTicket && pendingWriteOutTicket->query() == DiskIoStatus::kPending)
                    {
                        if (holdTicket && holdTicket->query() == DiskIoStatus::kPending
                            && holdTicket != pendingWriteOutTicket)
                        {
                            if (bgWrite)
                            {
                                promoteBackgroundDiskWrites(*bgWrite);
                            }
                            static_cast<void>(holdTicket->wait());
                        }
                        holdTicket = std::move(pendingWriteOutTicket);
                        bgWrite.reset();
                    }
                    manager->releaseSlot(
                        lifeCycle, cacheLevel, std::move(s), std::move(holdTicket), std::move(bgWrite));
                }
            }
        });
}

std::optional<LocalityDomainId> Page::localityDomainId() const
{
    return hasValidSlot() ? manager->localityDomainOf(cacheLevel, lifeCycle, slotId()) : std::nullopt;
}

PageStatus Page::status() const noexcept
{
    auto h = holder.lock();
    if (!h)
        return PageStatus::DROPPABLE;
    if (h->uniqLock.expired())
        return PageStatus::HELD;
    return PageStatus::LOCKED;
}

SharedPtr<PageHolder> Page::hold(PageSlab* slab)
{
    // Return existing holder if any.
    auto h = holder.lock();
    if (h)
        return h;

    auto self = sharedFromThis();
    h = slab ? slab->makeShared<PageHolder>(self) : makeShared<PageHolder>(self);
    holder = h;

    // If we were scheduled for eviction but are no longer evictable (just got held), remove.
    if (scheduledForEviction())
    {
        if (!manager->isEvictable(*this))
        {
            manager->excludeFromEviction(*this);
            TLLM_CHECK_DEBUG(!scheduledForEviction());
        }
    }
    return h;
}

void Page::claimRetention(std::optional<Priority> priority, std::optional<std::chrono::milliseconds> duration)
{
    manager->cancelRetentionExpiry(*this);
    if (priority.has_value())
    {
        manager->updatePriority(*this, *priority);
    }
    mRetentionDuration = duration;
}

void Page::inheritRetention(Page const& source)
{
    claimRetention(source.mPriority, source.mRetentionDuration);
}

bool Page::hasRetentionConsumers() const
{
    auto const h = holder.lock();
    // A pending partial copy protects the source bytes but does not claim its retention policy.
    return h && (!h->uniqLock.expired() || h.useCount() > mPartialCopyHolders + 1);
}

FuncGuard<std::function<void()>> Page::borrowRetentionForCopy()
{
    FuncGuard<std::function<void()>> guard([self = sharedFromThis()]() { --self->mPartialCopyHolders; });
    ++mPartialCopyHolders;
    return guard;
}

SharedPageLock Page::lock(
    KvCache& kvCache, BeamIndex beamIndex, BlockOrdinal ordinal, LifeCycleId lc, bool skipWait, PageSlab* slab)
{
    return hold(slab)->lock(kvCache, beamIndex, ordinal, lc, skipWait, slab);
}

// ---------------------------------------------------------------------------
// CommittedPage
// ---------------------------------------------------------------------------

CommittedPage::CommittedPage(
    StorageManager* mgr, SharedPtr<Block> blk, LifeCycleId lc, CacheLevel level, int numTokensInBlock_, Priority prio)
    : Page(mgr, lc, level, prio)
    , block(blk.get())
    , numTokensInBlock(numTokensInBlock_)
{
    TLLM_CHECK_DEBUG(0 < numTokensInBlock_ && numTokensInBlock_ <= static_cast<int>(blk->tokens.size()));
}

CommittedPage::~CommittedPage()
{
    // A committed host page leaving outside last-level eviction is handed off while its block link and slot still
    // hold the data. Like every Block access here, it is skipped once KVCM2 is poisoned.
    if (cacheLevel != kHotLevel && block != nullptr && hasValidSlot() && !hostDropHandled && manager->hostDropAsync())
    {
        KVCM2_POISON_ON_EXCEPT([this]() { manager->handOffDestroyedPage(*this); });
    }
    if (block != nullptr)
    {
        // unlinkPage nulls storage[lc]->block (i.e. our member), so capture
        // the block pointer first. Pass `this` as the expected page: if a newer
        // page already replaced us in the slot (e.g. a larger SSM snapshot), the
        // slot is left alone and prev is nullptr — skip stale-block cleanup then.
        KVCM2_POISON_ON_EXCEPT(
            [this]()
            {
                Block* blk = block;
                auto* prev = blk->unlinkPage(lifeCycle, this);
                if (prev != nullptr)
                {
                    TLLM_CHECK_DEBUG_WITH_INFO(prev == this, "unlinkPage returned unexpected page");
                    LifeCycle const& lc = manager->lifeCycles().getLifeCycle(lifeCycle);
                    Block::clearStaleBlocksAfterPageUnlink(*blk, lifeCycle, lc);
                }
            });
    }
    // Delegate slot release to Page::~Page().
}

// ---------------------------------------------------------------------------
// UncommittedPage
// ---------------------------------------------------------------------------

UncommittedPage::UncommittedPage(KvCache& kvc, BlockOrdinal ord, LifeCycleId lc, CacheLevel level, BeamIndex bi)
    : Page(kvc.storageManager(), lc, level, kvc.getPriority(ord, lc))
    , kvCache(&kvc)
    , ordinal(ord)
    , beamIndex(bi)
{
    auto const retention = kvc.getRetention(ord);
    claimRetention(retention.retentionPriority, retention.durationMs);
}

UncommittedPage::~UncommittedPage()
{
    // Mirrors Python UncommittedPage.__del__: for attention LCs, the page must be either:
    //  - part of an SSM lifecycle (different rules),
    //  - at an ordinal beyond the current block list (block already removed),
    //  - the slot at this position is null, CommittedPage, or this page itself (self-destruction).
    // The "p == this" condition is C++-specific: std::variant destroys the old value before
    // switching to monostate, so during destruction the slot still references this page.
    if (TLLM_UNLIKELY(gDebug))
    {
        bool const isSsm = manager->lifeCycles().isSsm(lifeCycle);
        if (!isSsm)
        {
            bool blockRemoved = kvCache->blocks().size() <= ordinal;
            bool beamRemoved = !blockRemoved && kvCache->blocks()[ordinal].pages.size() <= beamIndex;
            bool pageOk = true;
            if (!blockRemoved && !beamRemoved)
            {
                auto const& bp = kvCache->blocks()[ordinal].pages[beamIndex][lifeCycle];
                // Raw pointers only: in the self-destruction case below the slot still
                // holds a SharedPtr to `this` whose use count has already reached zero.
                // Copying it (or dynamicPointerCast'ing it) would take the count 0 -> 1
                // and back to 0, re-entering this destructor until the stack overflows.
                //
                // A null page covers both an empty slot and one whose SharedPageLock has
                // already cleared mUniqLock: unlock() resets it before dropping the page
                // reference that lands here, so the slot names no page by this point.
                Page const* slotPage = blockPageGetPage(bp).get();
                pageOk = slotPage == nullptr || slotPage == this
                    || dynamic_cast<CommittedPage const*>(slotPage) != nullptr;
            }
            KVCM2_CHECK_FATAL_WITH_INFO(blockRemoved || beamRemoved || pageOk,
                "UncommittedPage destroyed but slot still holds a different uncommitted page");
        }
    }
    // Delegate slot release to Page::~Page().
}

SharedPtr<CommittedPage> UncommittedPage::convertToCommitted(
    SharedPtr<Block> blk, CachedCudaEvent readyEv, int numTokensInBlock, Page const* retentionSource)
{
    TLLM_CHECK_DEBUG(!scheduledForEviction());
    // Check before building: replacePage() below drops the superseded page, so a failure
    // in between must not lose a usable snapshot.
    TLLM_CHECK_DEBUG_WITH_INFO(blk->canReplacePage(lifeCycle, numTokensInBlock),
        "Block slot for this lifecycle already has a page covering more tokens");
    TLLM_CHECK_DEBUG_WITH_INFO(status() == PageStatus::DROPPABLE, "Release holder/lock before converting");

    // Set the ready event before transfer (matches Python: self.ready_event = ready_event).
    this->readyEvent = std::move(readyEv);

    bool const isSsm = std::holds_alternative<SsmLifeCycle>(manager->getLifeCycle(lifeCycle));
    auto const committedPriority = isSsm ? kvCache->getPriority(blk->ordinal(), lifeCycle) : priority();
    auto committed
        = makeShared<CommittedPage>(manager, blk, lifeCycle, cacheLevel, numTokensInBlock, committedPriority);
    if (isSsm)
    {
        auto const retention = kvCache->getRetention(blk->ordinal());
        committed->claimRetention(retention.retentionPriority, retention.durationMs);
    }
    else
    {
        committed->inheritRetention(retentionSource != nullptr ? *retentionSource : *this);
    }
    // Move slot id, ready event, and disk I/O tracking to the committed page; invalidate our slot.
    committed->setSlotId(slotId()); // asserts valid
    committed->readyEvent = std::move(readyEvent);
    committed->ioFailed = ioFailed;
    bool const hadDiskTickets = diskIoTicket != nullptr || pendingWriteOutTicket != nullptr;
    committed->diskIoTicket = std::move(diskIoTicket);
    committed->diskBackgroundWrite = std::move(diskBackgroundWrite);
    committed->pendingWriteOutTicket = std::move(pendingWriteOutTicket);
    diskBackgroundWrite.reset();
    if (hadDiskTickets)
    {
        manager->rebindPageInDiskBatches(this, committed);
    }
    resetSlot();
    readyEvent = CachedCudaEvent::makeNull();

    TLLM_CHECK_DEBUG(!hasValidSlot() && readyEvent.isClosed());
    TLLM_CHECK_DEBUG_WITH_INFO(committed->hasValidSlot(), "committed page must have a valid slot after transfer");

    // Register in block storage.
    blk->replacePage(lifeCycle, committed.get());

    return committed;
}

// ---------------------------------------------------------------------------
// PageHolder
// ---------------------------------------------------------------------------

PageHolder::PageHolder(SharedPtr<Page> p)
    : page(std::move(p))
{
}

PageHolder::~PageHolder()
{
    KVCM2_POISON_ON_EXCEPT(
        [this]()
        {
            TLLM_CHECK_DEBUG_WITH_INFO(uniqLock.expired(), "PageHolder destroyed while lock still active");

            page->holder.reset(); // clear back-reference
            auto const manager = page->manager;

            // If it's a committed page, schedule for eviction (if evictable).
            if (page->isCommitted())
            {
                manager->scheduleRetentionExpiry(*page);
                if (!page->scheduledForEviction())
                    manager->scheduleForEviction(*page);

                // A page that no longer sits in its block's slot (orphaned block, or replaced by a
                // page with a larger recorded token count) is unreachable for reuse, so keeping it
                // in the eviction LRU would just pin a slot until memory pressure hits.
                auto* cp = static_cast<CommittedPage*>(page.get());
                if (page->scheduledForEviction()
                    && (cp->block == nullptr || cp->block->isOrphan() || !cp->block->holdsPage(*cp)))
                {
                    manager->excludeFromEviction(*page);
                }
            }
            else
            {
                // Uncommitted page: if scheduled for eviction, remove it.
                if (page->scheduledForEviction())
                    manager->excludeFromEviction(*page);
            }
        });
}

SharedPageLock PageHolder::lock(
    KvCache& kvCache, BeamIndex beamIndex, BlockOrdinal ordinal, LifeCycleId lc, bool skipWait, PageSlab* slab)
{
    // Create or reuse UniqPageLock.
    auto ul = uniqLock.lock();
    if (!ul)
    {
        auto self = sharedFromThis();
        ul = slab ? slab->makeShared<UniqPageLock>(std::move(self)) : makeShared<UniqPageLock>(std::move(self));
        uniqLock = ul;
    }

    // Remove from eviction queue if scheduled.
    if (page->scheduledForEviction())
    {
        page->manager->excludeFromEviction(*page);
        TLLM_CHECK_DEBUG(!page->scheduledForEviction());
    }

    return ul->share(kvCache, beamIndex, ordinal, lc, skipWait);
}

// ---------------------------------------------------------------------------
// UniqPageLock
// ---------------------------------------------------------------------------

UniqPageLock::UniqPageLock(SharedPtr<PageHolder> h)
    : holder(std::move(h))
{
    if (holder->page->cacheLevel != kHotLevel)
    {
        throw LogicError("Pages can only be locked at the hot level");
    }
}

UniqPageLock::~UniqPageLock()
{
    KVCM2_POISON_ON_EXCEPT(
        [this]
        {
            Page& p = *page();
            TLLM_CHECK_DEBUG(p.cacheLevel == kHotLevel && !p.scheduledForEviction());
            // Set readyEvent to the merged finish events of all readers. For committed (read-only)
            // pages, this means the next reader will wait for prior reads to complete, which is
            // unnecessary but correct. See the CommittedPage comment in page.h for rationale.
            p.readyEvent = mergeEvents(finishEvents);

            // Clear the holder's lock reference.
            TLLM_CHECK_DEBUG(holder);
            holder->uniqLock.reset();

            // Optimized path (mirrors Python): set holder=nullptr, then check if still evictable.
            holder = nullptr;

            // If the page is not droppable (still held by someone else) and evictable,
            // schedule for eviction.
            if (p.status() != PageStatus::DROPPABLE)
            {
                auto const manager = p.manager;
                if (manager->isEvictable(p))
                    manager->scheduleForEviction(p);
            }
        });
}

void UniqPageLock::notifyFinish(CachedCudaEvent event)
{
    // A lone retired event orders nothing; overwriting it keeps a closing request's pages from
    // growing their lists.
    if (finishEvents.size() == 1 && finishEvents.front().isClosed())
    {
        finishEvents.front() = std::move(event);
        return;
    }
    finishEvents.push_back(std::move(event));
    // Avoid unbounded growth for system prompt pages shared by all requests.
    if (finishEvents.size() > 32)
    {
        CachedCudaEvent merged = mergeEvents(finishEvents);
        finishEvents.clear();
        finishEvents.push_back(std::move(merged));
    }
}

SharedPtr<Page> const& UniqPageLock::page() const
{
    TLLM_CHECK_DEBUG(holder && holder->page);
    return holder->page;
}

SharedPageLock UniqPageLock::share(
    KvCache& kvCache, BeamIndex beamIndex, BlockOrdinal ordinal, LifeCycleId lc, bool skipWait)
{
    return SharedPageLock(sharedFromThis(), kvCache, beamIndex, ordinal, lc, skipWait);
}

// ---------------------------------------------------------------------------
// SharedPageLock
// ---------------------------------------------------------------------------

SharedPageLock::SharedPageLock(SharedPtr<UniqPageLock> ul, KvCache& kvCache, BeamIndex beamIndex, BlockOrdinal ordinal,
    LifeCycleId lc, bool skipWait)
    : mUniqLock(std::move(ul))
    , mUser{&kvCache, beamIndex, ordinal, lc}
{
    if (!skipWait)
        page()->readyEvent.waitInStream(reinterpret_cast<CudaStream>(kvCache.cudaStream()));

    acquirePageIndex();
}

SharedPageLock::~SharedPageLock()
{
    if (mUniqLock)
        KVCM2_POISON_ON_EXCEPT([this]() { unlock(); });
}

SharedPageLock::SharedPageLock(SharedPageLock&& other) noexcept
    : mUniqLock(std::move(other.mUniqLock))
    , mUser(std::move(other.mUser))
{
}

SharedPageLock& SharedPageLock::operator=(SharedPageLock&& other) noexcept
{
    if (this != &other)
    {
        if (mUniqLock)
            unlock();
        mUniqLock = std::move(other.mUniqLock);
        mUser = std::move(other.mUser);
    }
    return *this;
}

SharedPtr<Page> const& SharedPageLock::page() const
{
    TLLM_CHECK_DEBUG(mUniqLock);
    return mUniqLock->page();
}

SharedPtr<Page> SharedPageLock::unlock(bool keepPageIndex)
{
    TLLM_CHECK_DEBUG(mUniqLock);

    // Record finish event from the KvCache stream.
    mUniqLock->notifyFinish(mUser.kvCache->finishEvent());

    if (!keepPageIndex)
    {
        releasePageIndex();
    }
    auto p = page(); // copy shared_ptr before reset
    mUniqLock.reset();
    return p;
}

void SharedPageLock::prefetchForRelease(int stage) const noexcept
{
    UniqPageLock const* const ul = mUniqLock.get();
    if (ul == nullptr)
    {
        return;
    }
    switch (stage)
    {
    case 0: prefetchObject(ul, sizeof(UniqPageLock)); return;
    case 1:
        prefetchObject(ul->holder.get());
        if (isExternalStorage(ul->finishEvents))
        {
            prefetchObject(ul->finishEvents.data(), ul->finishEvents.size() * sizeof(CachedCudaEvent));
        }
        return;
    case 2:
        if (ul->holder)
        {
            prefetchObject(ul->holder->page.get(), sizeof(CommittedPage));
        }
        for (auto const& event : ul->finishEvents)
        {
            event.prefetch();
        }
        return;
    case 3:
        if (!ul->holder || !ul->holder->page)
        {
            return;
        }
        ul->holder->page->readyEvent.prefetch();
        if (ul->holder->page->isCommitted())
        {
            prefetchObject(static_cast<CommittedPage const&>(*ul->holder->page).block);
        }
        return;
    case 4:
        if (ul->holder && ul->holder->page && ul->holder->page->isCommitted())
        {
            if (Block const* const block = static_cast<CommittedPage const&>(*ul->holder->page).block)
            {
                prefetchObject(block->storage.raw().data());
            }
        }
        return;
    default: return;
    }
}

void SharedPageLock::acquirePageIndex()
{
    auto* kvc = mUser.kvCache;
    auto& pg = *page();
    int old = kvc->updateBasePageIndex(
        mUser.beamIndex, mUser.ordinal, mUser.lifeCycle, slotIdToPageIndexValue(pg.slotId()));
    // Mirrors Python assertion: old base index must be BAD (prevents double-locking same slot).
    TLLM_CHECK_DEBUG_WITH_INFO(
        old == kBadPageIndex.value(), "Double-lock: page index already acquired for this (beam, ordinal, lc)");
    (void) old;
}

void SharedPageLock::releasePageIndex()
{
    if (mUser.ordinal == kBadBlockOrdinal)
    {
        // SSM state has one live page per beam and no attention page-index
        // entry. updateBasePageIndex deliberately returns BAD for this ordinal.
        auto const& lc = page()->manager->lifeCycles().getLifeCycle(mUser.lifeCycle);
        auto const* attention = std::get_if<AttnLifeCycle>(&lc);
        TLLM_CHECK_DEBUG(std::holds_alternative<SsmLifeCycle>(lc) || (attention && allowsCheckpoint(*attention)));
        return;
    }
    int oldBaseIndex
        = mUser.kvCache->updateBasePageIndex(mUser.beamIndex, mUser.ordinal, mUser.lifeCycle, kBadPageIndex.value());
    // SSM pages use kBadBlockOrdinal, for which updateBasePageIndex returns kBadPageIndex.
    int const expectedBaseIndex
        = mUser.ordinal == kBadBlockOrdinal ? kBadPageIndex.value() : slotIdToPageIndexValue(page()->slotId());
    TLLM_CHECK_DEBUG(oldBaseIndex == expectedBaseIndex);
    (void) oldBaseIndex;
    (void) expectedBaseIndex;
}

namespace
{
//! Restore all but the last batch of an eligible host prefix in at most three transfers.
//! Subtract the restored pages from requirements. The caller restores the remaining pages.
void restoreHostPagesInBatches(StorageManager& storage, std::vector<SharedPtr<Page>> const& pages,
    TypedVec<PoolGroupIndex, SlotCount>& requirements, MigrationRecorder const& onMove, DropRecorder const& onDrop)
{
    constexpr CacheLevel kHostLevel{1};
    constexpr SlotCount kMinRestorePages = 1024;
    constexpr SlotCount kMaxBatches = 4;
    if (pages.size() < slotCountToSizeT(kMinRestorePages) || !storage.isLastLevel(kHostLevel)
        || std::none_of(requirements.begin(), requirements.end(), [](SlotCount n) { return n >= kMinRestorePages; })
        || storage.numLocalityDomains() != 1 || storage.cacheTier(kHostLevel) != CacheTier::HOST_MEM
        || storage.sparseBackingMedium().has_value() || storage.hostDropAsync())
    {
        return;
    }

    std::optional<LifeCycleId> fullAttention;
    for (LifeCycleId id{0}; id < storage.numLifeCycles(); ++id)
    {
        auto const* attn = std::get_if<AttnLifeCycle>(&storage.getLifeCycle(id));
        if (!attn)
        {
            return;
        }
        if (!attn->windowSize && attn->reusePolicy == ReusePolicy::REQUIRED)
        {
            fullAttention = id;
        }
    }
    if (!fullAttention)
    {
        return;
    }
    auto const hotGroup = storage.getPoolGroupIndex(kHotLevel, *fullAttention);
    auto const numToRestore = requirements[hotGroup];
    if (numToRestore < kMinRestorePages)
    {
        return;
    }

    // Each batch must release host slots in the same pool that receives the next group of evictions.
    auto const hostGroup = storage.getPoolGroupIndex(kHostLevel, *fullAttention);
    auto const exclusive = [&](CacheLevel level, PoolGroupIndex group)
    {
        auto const& mapping = storage.lifeCycleGrouping(level);
        return std::count(mapping.begin(), mapping.end(), group) == 1;
    };
    if (!exclusive(kHotLevel, hotGroup) || !exclusive(kHostLevel, hostGroup))
    {
        return;
    }
    auto const gpuStats = storage.getStatistics(kHotLevel, hotGroup);
    if (numToRestore > gpuStats.available() || numToRestore <= gpuStats.free)
    {
        return;
    }
    auto const freeSlots = gpuStats.free + storage.getStatistics(kHostLevel, hostGroup).free;
    if (numToRestore <= freeSlots)
    {
        return;
    }

    // Use all free slots in the first batch. Limit the number of transfers when both pools are full.
    auto const width = std::max(freeSlots, divUp(numToRestore, kMaxBatches));
    std::vector<SharedPtr<Page>> batch;
    batch.reserve(slotCountToSizeT(width));
    // Reserve all other pools before the first transfer. A pool with held pages can reject the request.
    auto demand = requirements;
    demand[hotGroup] = width;
    for (auto const& page : pages)
    {
        if (page->lifeCycle != *fullAttention || page->cacheLevel != kHostLevel)
        {
            continue;
        }
        batch.push_back(page);
        if (batch.size() != slotCountToSizeT(width))
        {
            continue;
        }
        storage.prepareFreeSlots(kHotLevel, demand, onMove, onDrop);
        storage.batchedMigrate(kHotLevel, batch, onMove);
        requirements[hotGroup] -= width;
        // The caller restores the last batch with the other pools. It skips pages already on the device.
        if (requirements[hotGroup] <= width)
        {
            break;
        }
        batch.clear();
    }
}
} // namespace

// ---------------------------------------------------------------------------
// batchedLockPages
// ---------------------------------------------------------------------------

std::vector<SharedPageLock> batchedLockPages(KvCache& kvCache, std::vector<BatchedLockTarget> const& targets)
{
    auto* storeMgr = kvCache.storageManager();
    TLLM_CHECK_DEBUG(storeMgr);
    // All pages must belong to the same storage manager.
    TLLM_CHECK_DEBUG(targets.empty()
        || std::all_of(targets.begin(), targets.end(), [&](auto const& t) { return t.page->manager == storeMgr; }));

    // Shared prefixes and beams may name the same physical page more than once.
    // Reserve and migrate once per page, but issue one lock per owner below.
    //
    // Every page is locked at the hot level, whatever its pool group is made of. A sparse
    // life cycle's hot pages are host memory, but that is a property of the allocation
    // rather than of the level, so locking does not see it.
    uint64_t const visit = storeMgr->nextVisitStamp();
    std::vector<SharedPtr<Page>> pages;
    pages.reserve(targets.size());
    for (auto const& target : targets)
    {
        auto const& page = target.page;
        if (page->cacheLevel != kHotLevel && page->status() == PageStatus::LOCKED)
        {
            throw LogicError("Cannot migrate a page locked by another owner");
        }
        if (page->visitStamp != visit)
        {
            page->visitStamp = visit;
            pages.push_back(page);
        }
    }

    // Protect every destination group while any group is allocating. On failure,
    // also reschedule pages that were successfully restored to an evictable tier.
    auto reschedule = FuncGuard(
        [&]()
        {
            for (auto const& page : pages)
                if (!page->scheduledForEviction() && storeMgr->isEvictable(*page))
                    storeMgr->scheduleForEviction(*page);
        });
    for (auto const& page : pages)
        if (page->scheduledForEviction())
            storeMgr->excludeFromEviction(*page);

    MigrationRecorder const migrationRecorder
        = [&kvCache](std::vector<SharedPtr<Page>> const& pages, std::vector<Slot> const& slots, CacheLevel srcLevel,
              CacheLevel dstLevel) { kvCache._recordMigratedSlots(pages, slots, srcLevel, dstLevel); };
    DropRecorder const dropRecorder = [&kvCache](std::vector<SharedPtr<Page>> const& pages, CacheLevel cacheLevel)
    { kvCache._recordDroppedPages(pages, cacheLevel); };
    if (!pages.empty())
    {
        auto const throwIfAnyDiskPageFailed = [](std::vector<SharedPtr<Page>> const& candidatePages)
        {
            size_t const numFailed = static_cast<size_t>(std::count_if(candidatePages.begin(), candidatePages.end(),
                [](SharedPtr<Page> const& page) { return page->ioFailed; }));
            if (numFailed > 0)
            {
                throw DiskIoError("Disk transfer failed for " + std::to_string(numFailed)
                    + " KV cache page(s); refusing to resume with corrupted KV data");
            }
        };
        storeMgr->waitForPageIo(pages);
        throwIfAnyDiskPageFailed(pages);
        TypedVec<PoolGroupIndex, SlotCount> requirements(storeMgr->numPoolGroups(kHotLevel), 0);
        for (auto const& page : pages)
            if (page->cacheLevel != kHotLevel)
                ++requirements[storeMgr->getPoolGroupIndex(kHotLevel, page->lifeCycle)];
        if (kvCache.manager().config().batchHostRestores)
        {
            restoreHostPagesInBatches(*storeMgr, pages, requirements, migrationRecorder, dropRecorder);
        }
        storeMgr->prepareFreeSlots(
            kHotLevel, requirements, migrationRecorder, dropRecorder, kvCache.localityDomainId());
        storeMgr->batchedMigrate(kHotLevel, pages, migrationRecorder, kvCache.localityDomainId());
        if (storeMgr->hasDiskLevel()
            && std::any_of(
                pages.begin(), pages.end(), [](SharedPtr<Page> const& p) { return p->diskIoTicket != nullptr; }))
        {
            storeMgr->waitForPageIo(pages);
            throwIfAnyDiskPageFailed(pages);
        }
    }

    // Wait for all ready events on KvCache's stream (deduplicated).
    {
        std::vector<CUevent> readyEvents;
        readyEvents.reserve(targets.size());
        for (auto const& t : targets)
            readyEvents.push_back(t.page->readyEvent.handle());
        streamWaitEvents(reinterpret_cast<CudaStream>(kvCache.cudaStream()), std::move(readyEvents));
    }

    // Lock all pages.
    std::vector<SharedPageLock> locks;
    locks.reserve(targets.size());
    auto releaseOnFailure = FuncGuard(
        [&]()
        {
            if (locks.empty())
                return;
            if (kvCache.mFinishEvent.has_value())
                locks.clear();
            else
            {
                auto scope = kvCache.recordEventScope();
                locks.clear();
            }
        });
    for (auto const& t : targets)
        locks.emplace_back(t.page->lock(kvCache, t.beamIndex, t.ordinal, t.lifeCycle,
            /*skipWait=*/true));
    releaseOnFailure.cancel();
    return locks;
}

// ---------------------------------------------------------------------------
// ScratchSlotLock
// ---------------------------------------------------------------------------

ScratchSlotLock::ScratchSlotLock(Slot slot, KvCache& owner, LifeCycleId lifeCycle, bool skipWait)
    : mOwner(&owner)
    , mLifeCycle(lifeCycle)
{
    if (!skipWait)
    {
        slot.readyEvent.waitInStream(reinterpret_cast<CudaStream>(owner.cudaStream()));
    }
    mSlot.setSlot(slot);
}

ScratchSlotLock::~ScratchSlotLock()
{
    if (mSlot.hasValidSlot())
    {
        KVCM2_POISON_ON_EXCEPT([this]() { unlock(); });
    }
}

ScratchSlotLock::ScratchSlotLock(ScratchSlotLock&& other) noexcept
    : mSlot(std::move(other.mSlot))
    , mOwner(other.mOwner)
    , mLifeCycle(other.mLifeCycle)
{
    // Invalidate moved-from: mSlot move only transfers readyEvent, not slotId (trivially-copyable).
    other.mSlot.resetSlot();
    other.mOwner = nullptr;
}

ScratchSlotLock& ScratchSlotLock::operator=(ScratchSlotLock&& other) noexcept
{
    if (this != &other)
    {
        if (mSlot.hasValidSlot())
        {
            try
            {
                unlock();
            }
            catch (...)
            {
            }
        }
        mSlot = std::move(other.mSlot);
        other.mSlot.resetSlot(); // Invalidate moved-from slotId.
        mOwner = other.mOwner;
        mLifeCycle = other.mLifeCycle;
        other.mOwner = nullptr;
    }
    return *this;
}

Slot ScratchSlotLock::detachSlot()
{
    TLLM_CHECK_DEBUG(mSlot.hasValidSlot());
    Slot result;
    result.setSlot(mSlot);
    return result;
}

void ScratchSlotLock::unlock()
{
    TLLM_CHECK_DEBUG(mSlot.hasValidSlot());
    mSlot.readyEvent = mOwner->finishEvent();
    // Slot's implicit move leaves its optional ID engaged. Transfer ownership
    // explicitly so destruction cannot release this physical slot a second time.
    mOwner->storageManager()->releaseSlot(mLifeCycle, kHotLevel, detachSlot());
    TLLM_CHECK_DEBUG(!mSlot.hasValidSlot());
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
