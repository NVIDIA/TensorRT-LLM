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
#include "kv_cache_manager_v2/storageManager.h" // for StorageManager
#include "kv_cache_manager_v2/utils/hotCheck.h"

#include "tensorrt_llm/common/assert.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <unordered_map>
#include <utility>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{
// KV resume fast path (TLLM_KVRESUME_FAST=1, read once, default off): host bookkeeping only, same outcome.
//  (i) dedupe of shared pages with a flat open-addressing table instead of std::unordered_map (same insertion order,
//      same conflict checks); (ii) consecutive duplicate ready-event handles are not re-pushed before streamWaitEvents
//      (it removes duplicates itself: sort+unique, or stream-ordered selection), so the waits issued are the same.
bool kvresFastOn()
{
    static bool const on = []()
    {
        char const* e = std::getenv("TLLM_KVRESUME_FAST");
        bool const v1 = e != nullptr && e[0] == '1';
        bool const v2 = e != nullptr && e[0] == '2';
        if (v1)
            std::fprintf(
                stderr, "KV resume fast path engaged: TLLM_KVRESUME_FAST=1 (flat dedupe + ready-event dedupe)\n");
        if (v2)
            std::fprintf(stderr,
                "KV resume fast path engaged: TLLM_KVRESUME_FAST=2 (flat dedupe + ready-event dedupe + pooled "
                "UniqPageLock + LRU node recycle + mergeEvents scratch)\n");
        return v1 || v2;
    }();
    return on;
}

// KV resume fast path (TLLM_KVRESUME_FAST=2, superset of 1): UniqPageLock control blocks from a per-thread pool.
bool kvresFast2On()
{
    static bool const on = []()
    {
        char const* e = std::getenv("TLLM_KVRESUME_FAST");
        return e != nullptr && e[0] == '2';
    }();
    return on;
}

// Open-addressing Page* -> CacheLevel table, sized >= 2x the target count; thread_local storage reused across calls.
struct KvresFlatLevels
{
    std::vector<std::pair<Page*, CacheLevel>>& slots;
    size_t mask = 0;
    int shift = 0;

    explicit KvresFlatLevels(std::vector<std::pair<Page*, CacheLevel>>& storage, size_t n)
        : slots(storage)
    {
        size_t cap = 16;
        int bits = 4;
        while (cap < 2 * n)
        {
            cap <<= 1;
            ++bits;
        }
        slots.assign(cap, {nullptr, kHotLevel});
        mask = cap - 1;
        shift = 64 - bits;
    }

    // Returns {stored level, inserted}.
    std::pair<CacheLevel, bool> emplace(Page* p, CacheLevel level)
    {
        size_t i = static_cast<size_t>((reinterpret_cast<uint64_t>(p) * 0x9E3779B97F4A7C15ull) >> shift) & mask;
        while (true)
        {
            auto& s = slots[i];
            if (s.first == nullptr)
            {
                s = {p, level};
                return {level, true};
            }
            if (s.first == p)
                return {s.second, false};
            i = (i + 1) & mask;
        }
    }
};
} // namespace

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

Page::Page(StorageManager* mgr, LifeCycleId lc, CacheLevel level, Priority prio)
    : manager(mgr)
    , lifeCycle(lc)
    , cacheLevel(level)
    , priority(prio)
    , nodeRef(std::nullopt)
{
}

Page::~Page()
{
    KVCM2_POISON_ON_EXCEPT(
        [this]()
        {
            KVCM2_HOT_CHECK_DEBUG_WITH_INFO(status() == PageStatus::DROPPABLE && !scheduledForEviction(),
                "Page destroyed while still held or scheduled for eviction");
            if (demoted)
            {
                manager->noteDemotedPageDestroyed();
            }
            if (hasValidSlot())
            {
                Slot s;
                s.setSlotId(slotId());
                s.readyEvent = std::move(readyEvent);
                resetSlot();
                manager->releaseSlot(lifeCycle, cacheLevel, std::move(s));
            }
        });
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

SharedPtr<PageHolder> Page::hold()
{
    // Return existing holder if any.
    auto h = holder.lock();
    if (h)
        return h;

    auto self = sharedFromThis();
    // A new holder means a new user, so a demoted page goes back to its normal eviction key. Do it
    // before the holder exists: undemote() re-queues the page only while it is still evictable.
    if (TLLM_UNLIKELY(demoted))
    {
        manager->undemote(*this);
    }
    h = makeShared<PageHolder>(self);
    holder = h;

    // If we were scheduled for eviction but are no longer evictable (just got held), remove.
    if (scheduledForEviction())
    {
        if (!manager->isEvictable(*this))
        {
            manager->excludeFromEviction(*this);
            KVCM2_HOT_CHECK_DEBUG(!scheduledForEviction());
        }
    }
    return h;
}

SharedPageLock Page::lock(KvCache& kvCache, BeamIndex beamIndex, BlockOrdinal ordinal, LifeCycleId lc, bool skipWait)
{
    return hold()->lock(kvCache, beamIndex, ordinal, lc, skipWait);
}

CacheLevel Page::queryLockLevel() const
{
    if (cacheLevel == kHotLevel)
    {
        return kHotLevel;
    }
    auto const* attention = std::get_if<AttnLifeCycle>(&manager->getLifeCycle(lifeCycle));
    if (attention != nullptr && attention->isSparse && kSparseHistoryLevel < manager->numCacheLevels()
        && manager->cacheTier(kSparseHistoryLevel) == CacheTier::HOST_MEM)
    {
        return kSparseHistoryLevel;
    }
    return kHotLevel;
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
// ExternalPage
// ---------------------------------------------------------------------------

ExternalPage::ExternalPage(StorageManager* mgr, LifeCycleId lc, Priority prio, uint64_t externalTag)
    : Page(mgr, lc, kHotLevel, prio)
    , tag(externalTag)
{
}

ExternalPage::~ExternalPage()
{
    // Destroyed still owning its slot without the owner having given it back: the eviction list
    // dropped it to meet an allocation (revoked). Page::~Page() releases the slot.
    if (!released && hasValidSlot())
    {
        KVCM2_POISON_ON_EXCEPT([this]() { manager->recordRevokedExternal(tag, lifeCycle, slotId()); });
    }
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
        auto ssmLcId = manager->lifeCycles().ssmLifeCycleId();
        bool isSsm = ssmLcId.has_value() && lifeCycle == *ssmLcId;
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
    SharedPtr<Block> blk, CachedCudaEvent readyEv, int numTokensInBlock)
{
    TLLM_CHECK_DEBUG(!scheduledForEviction());
    // Check before building: replacePage() below drops the superseded page, so a failure
    // in between must not lose a usable snapshot.
    TLLM_CHECK_DEBUG_WITH_INFO(blk->canReplacePage(lifeCycle, numTokensInBlock),
        "Block slot for this lifecycle already has a page covering more tokens");
    TLLM_CHECK_DEBUG_WITH_INFO(status() == PageStatus::DROPPABLE, "Release holder/lock before converting");

    // Set the ready event before transfer (matches Python: self.ready_event = ready_event).
    this->readyEvent = std::move(readyEv);

    auto committed = makeShared<CommittedPage>(manager, blk, lifeCycle, cacheLevel, numTokensInBlock, priority);
    // Move slot id to the committed page; invalidate our slot.
    committed->setSlotId(slotId()); // asserts valid
    committed->readyEvent = std::move(readyEvent);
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
    TLLM_CHECK_DEBUG_WITH_INFO(!page->demoted, "A held page must not be demoted");
}

PageHolder::~PageHolder()
{
    KVCM2_POISON_ON_EXCEPT(
        [this]()
        {
            KVCM2_HOT_CHECK_DEBUG_WITH_INFO(uniqLock.expired(), "PageHolder destroyed while lock still active");

            page->holder.reset(); // clear back-reference
            auto const manager = page->manager;

            // If it's a committed page, schedule for eviction (if evictable).
            if (page->isCommitted())
            {
                if (!page->scheduledForEviction())
                    manager->scheduleForEviction(*page);

                // A page that no longer sits in its block's slot (orphaned block, or replaced by a
                // page with a larger recorded token count) is unreachable for reuse, so keeping it
                // in the eviction LRU would just pin a slot until memory pressure hits.
                auto* cp = static_cast<CommittedPage*>(page.get());
                if (cp->block == nullptr || cp->block->isOrphan() || !cp->block->holdsPage(*cp))
                    manager->excludeFromEviction(*page);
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
    KvCache& kvCache, BeamIndex beamIndex, BlockOrdinal ordinal, LifeCycleId lc, bool skipWait)
{
    // Create or reuse UniqPageLock.
    auto ul = uniqLock.lock();
    if (!ul)
    {
        ul = kvresFast2On() ? makeSharedPooled<UniqPageLock>(sharedFromThis())
                            : makeShared<UniqPageLock>(sharedFromThis());
        uniqLock = ul;
    }

    // Remove from eviction queue if scheduled.
    if (page->scheduledForEviction())
    {
        page->manager->excludeFromEviction(*page);
        KVCM2_HOT_CHECK_DEBUG(!page->scheduledForEviction());
    }

    return ul->share(kvCache, beamIndex, ordinal, lc, skipWait);
}

// ---------------------------------------------------------------------------
// UniqPageLock
// ---------------------------------------------------------------------------

UniqPageLock::UniqPageLock(SharedPtr<PageHolder> h)
    : holder(std::move(h))
{
    if (holder->page->cacheLevel != holder->page->queryLockLevel())
    {
        throw LogicError("Pages can only be locked on GPU or, for sparse attention, in level-1 host memory");
    }
    // Preserve readiness if the first shared lock fails before it can register an owner.
    if (!gFastPages)
    {
        finishEvents.push_back(holder->page->readyEvent);
        return;
    }
    // A complete (closed) ready event adds nothing to the merge in ~UniqPageLock(): mergeEvents() skips closed
    // events and yields the null event when none is live, which is what a closed one stands for. A freshly
    // allocated page usually has one, so skip the copy (an atomic increment now, a decrement at merge) and make room
    // for the finish event its owner's unlock adds, so that push does not reallocate.
    finishEvents.reserve(2);
    if (!holder->page->readyEvent.isClosed())
    {
        finishEvents.push_back(holder->page->readyEvent);
    }
}

UniqPageLock::~UniqPageLock()
{
    KVCM2_POISON_ON_EXCEPT(
        [this]
        {
            Page& p = *page();
            KVCM2_HOT_CHECK_DEBUG(p.cacheLevel == p.queryLockLevel() && !p.scheduledForEviction());
            KVCM2_HOT_CHECK_DEBUG(mOwners.empty());
            // Set readyEvent to the merged finish events of all readers. For committed (read-only)
            // pages, this means the next reader will wait for prior reads to complete, which is
            // unnecessary but correct. See the CommittedPage comment in page.h for rationale.
            p.readyEvent = mergeEvents(finishEvents);

            // Clear the holder's lock reference.
            KVCM2_HOT_CHECK_DEBUG(holder);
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
    finishEvents.push_back(std::move(event));
    // Avoid unbounded growth for system prompt pages shared by all requests.
    if (finishEvents.size() > 32)
    {
        CachedCudaEvent merged = mergeEvents(finishEvents);
        finishEvents.clear();
        finishEvents.push_back(std::move(merged));
    }
}

void UniqPageLock::prepareSparseOffload(KvCache const& requestingCache)
{
    Page const& p = *page();
    auto const* attn = std::get_if<AttnLifeCycle>(&p.manager->getLifeCycle(p.lifeCycle));
    if (!attn || !attn->isSparse || !p.hasValidSlot()
        || (p.cacheLevel != kHotLevel && p.cacheLevel != kSparseHistoryLevel)
        || p.manager->numCacheLevels() <= kSparseHistoryLevel
        || p.manager->cacheTier(kSparseHistoryLevel) != CacheTier::HOST_MEM)
    {
        throw LogicError("Offload requires a locked sparse attention page on GPU or in host history");
    }
    if (p.isCommitted() && static_cast<CommittedPage const&>(p).numTokensInBlock != requestingCache.tokensPerBlock())
    {
        throw LogicError("Cannot offload a partial committed page");
    }
    bool requestingOwner = false;
    for (auto const& owner : mOwners)
    {
        if (!owner.kvCache->isActive() || owner.lifeCycle != p.lifeCycle || owner.ordinal < BlockOrdinal{0}
            || owner.ordinal >= BlockOrdinal{owner.kvCache->historyLength() / owner.kvCache->tokensPerBlock()})
        {
            throw LogicError("Cannot offload a page outside an owner's complete history");
        }
        requestingOwner |= owner.kvCache == &requestingCache;
    }
    if (!requestingOwner)
    {
        throw LogicError("The offloading request must own a lock on the page");
    }
    finishEvents.reserve(1);
}

void UniqPageLock::prepareSparsePromotion()
{
    Page const& p = *page();
    if (!p.hasValidSlot() || p.cacheLevel != kSparseHistoryLevel || p.queryLockLevel() != kSparseHistoryLevel
        || mOwners.empty())
    {
        throw LogicError("Promotion requires a locked sparse host page");
    }
    for (auto const& owner : mOwners)
    {
        if (!owner.kvCache->isActive() || owner.lifeCycle != p.lifeCycle)
        {
            throw LogicError("Promotion requires active owners of the same sparse page");
        }
    }
    finishEvents.reserve(1);
}

void UniqPageLock::recordMigrationEvent(CachedCudaEvent const& event)
{
    // The copy stream already waited for every event being replaced here.
    page()->readyEvent = event;
    finishEvents.clear();
    finishEvents.push_back(event);
    // A rejected copy can change readiness without changing the source slot.
    for (auto const& owner : mOwners)
        owner.kvCache->onPageStorageChanged();
}

Slot UniqPageLock::moveToCacheLevel(CacheLevel destination, Slot&& slot)
{
    Page& p = *page();
    TLLM_CHECK_DEBUG(!p.scheduledForEviction());
    TLLM_CHECK_DEBUG((p.cacheLevel == kHotLevel && destination == kSparseHistoryLevel)
        || (p.cacheLevel == kSparseHistoryLevel && destination == kHotLevel));
    Slot source = p.exchangeSlot(std::move(slot));
    p.cacheLevel = destination;
    for (auto const& owner : mOwners)
    {
        int const old = owner.kvCache->updateBasePageIndex(
            owner.beamIndex, owner.ordinal, owner.lifeCycle, slotIdToPageIndexValue(p.slotId()));
        TLLM_CHECK_DEBUG(old == slotIdToPageIndexValue(source.slotId()));
        if (destination == kHotLevel && owner.kvCache->mIsDecoding)
        {
            // Retry even without history growth once the prefill owner releases its GPU requirement.
            owner.kvCache->mHasDeferredSparseOffload = true;
        }
        owner.kvCache->onPageStorageChanged();
    }
    return source;
}

void UniqPageLock::removeOwner(LockOwner const& owner)
{
    auto const it = std::find(mOwners.begin(), mOwners.end(), owner);
    KVCM2_HOT_CHECK_DEBUG(it != mOwners.end());
    mOwners.erase(it);
}

SharedPtr<Page> const& UniqPageLock::page() const
{
    KVCM2_HOT_CHECK_DEBUG(holder && holder->page);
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
    {
        page()->readyEvent.waitInStream(reinterpret_cast<CudaStream>(kvCache.cudaStream()));
    }

    mUniqLock->mOwners.push_back(mUser);
    auto rollbackOwner = FuncGuard([this]() { mUniqLock->removeOwner(mUser); });
    acquirePageIndex();
    rollbackOwner.cancel();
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
    KVCM2_HOT_CHECK_DEBUG(mUniqLock);
    return mUniqLock->page();
}

SharedPtr<Page> SharedPageLock::unlock()
{
    KVCM2_HOT_CHECK_DEBUG(mUniqLock);

    // Record finish event from the KvCache stream.
    mUniqLock->notifyFinish(mUser.kvCache->finishEvent());

    releasePageIndex();
    mUniqLock->removeOwner(mUser);
    auto p = page(); // copy shared_ptr before reset
    mUniqLock.reset();
    return p;
}

void SharedPageLock::acquirePageIndex()
{
    auto* kvc = mUser.kvCache;
    auto& pg = *page();
    int old = kvc->updateBasePageIndex(
        mUser.beamIndex, mUser.ordinal, mUser.lifeCycle, slotIdToPageIndexValue(pg.slotId()));
    // Mirrors Python assertion: old base index must be BAD (prevents double-locking same slot).
    KVCM2_HOT_CHECK_DEBUG_WITH_INFO(
        old == kBadPageIndex.value(), "Double-lock: page index already acquired for this (beam, ordinal, lc)");
    (void) old;
}

void SharedPageLock::releasePageIndex()
{
    int oldBaseIndex
        = mUser.kvCache->updateBasePageIndex(mUser.beamIndex, mUser.ordinal, mUser.lifeCycle, kBadPageIndex.value());
    // SSM pages use kBadBlockOrdinal, for which updateBasePageIndex returns kBadPageIndex.
    int const expectedBaseIndex
        = mUser.ordinal == kBadBlockOrdinal ? kBadPageIndex.value() : slotIdToPageIndexValue(page()->slotId());
    KVCM2_HOT_CHECK_DEBUG(oldBaseIndex == expectedBaseIndex);
    (void) oldBaseIndex;
    (void) expectedBaseIndex;
}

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
    bool const fast = kvresFastOn();
    std::unordered_map<Page*, CacheLevel> destinations;
    thread_local std::vector<std::pair<Page*, CacheLevel>> flatStorage;
    std::optional<KvresFlatLevels> flat;
    if (fast)
        flat.emplace(flatStorage, targets.size());
    TypedVec<CacheLevel, std::vector<SharedPtr<Page>>> pagesByLevel(storeMgr->numCacheLevels());
    std::vector<SharedPtr<Page>> lockedHostPages;
    for (auto const& target : targets)
    {
        auto const& page = target.page;
        CacheLevel const level = target.cacheLevel;
        if ((level != kHotLevel && level != page->queryLockLevel()) || page->cacheLevel < level)
        {
            throw LogicError("Invalid destination for page locking; offload requires a separate handoff");
        }
        bool inserted = false;
        if (fast)
        {
            auto const [stored, ins] = flat->emplace(page.get(), level);
            inserted = ins;
            if (!inserted && stored != level)
                throw LogicError("Conflicting lock levels for a shared page");
        }
        else
        {
            auto const [it, ins] = destinations.emplace(page.get(), level);
            inserted = ins;
            if (!inserted && it->second != level)
                throw LogicError("Conflicting lock levels for a shared page");
        }
        if (inserted)
        {
            pagesByLevel[level].push_back(page);
            if (page->status() == PageStatus::LOCKED && page->cacheLevel != level)
            {
                TLLM_CHECK_DEBUG(level == kHotLevel && page->cacheLevel == kSparseHistoryLevel);
                lockedHostPages.push_back(page);
            }
        }
    }

    // Protect every destination group while any group is allocating. On failure,
    // also reschedule pages that were successfully restored to an evictable tier.
    auto reschedule = FuncGuard(
        [&]()
        {
            for (auto const& pages : pagesByLevel)
                for (auto const& page : pages)
                    if (!page->scheduledForEviction() && storeMgr->isEvictable(*page))
                        storeMgr->scheduleForEviction(*page);
        });
    for (auto const& pages : pagesByLevel)
        for (auto const& page : pages)
            if (page->scheduledForEviction())
                storeMgr->excludeFromEviction(*page);

    MigrationRecorder const migrationRecorder
        = [&kvCache](std::vector<SharedPtr<Page>> const& pages, std::vector<Slot> const& slots, CacheLevel srcLevel,
              CacheLevel dstLevel) { kvCache._recordMigratedSlots(pages, slots, srcLevel, dstLevel); };
    DropRecorder const dropRecorder = [&kvCache](std::vector<SharedPtr<Page>> const& pages, CacheLevel cacheLevel)
    { kvCache._recordDroppedPages(pages, cacheLevel); };
    for (CacheLevel level{0}; level < pagesByLevel.size(); ++level)
    {
        auto const& pages = pagesByLevel[level];
        if (pages.empty())
            continue;
        TypedVec<PoolGroupIndex, SlotCount> requirements(storeMgr->numPoolGroups(level), 0);
        for (auto const& page : pages)
            if (page->cacheLevel != level)
                ++requirements[storeMgr->getPoolGroupIndex(level, page->lifeCycle)];
        storeMgr->prepareFreeSlots(level, requirements, migrationRecorder, dropRecorder);
        if (level == kHotLevel && !lockedHostPages.empty())
        {
            storeMgr->promoteSparsePages(kvCache.cudaStream(), lockedHostPages, migrationRecorder, dropRecorder);
        }
        storeMgr->batchedMigrate(level, pages, migrationRecorder, dropRecorder);
    }

    // Wait for all ready events on KvCache's stream (deduplicated).
    {
        std::vector<CUevent> readyEvents;
        readyEvents.reserve(targets.size());
        if (fast)
        {
            for (auto const& t : targets)
            {
                CUevent const h = t.page->readyEvent.handle();
                if (readyEvents.empty() || readyEvents.back() != h)
                    readyEvents.push_back(h);
            }
        }
        else
        {
            for (auto const& t : targets)
                readyEvents.push_back(t.page->readyEvent.handle());
        }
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
    mOwner->storageManager()->releaseSlot(mLifeCycle, kHotLevel, std::move(mSlot));
    TLLM_CHECK_DEBUG(!mSlot.hasValidSlot());
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
