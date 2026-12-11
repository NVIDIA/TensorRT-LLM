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

#include "kv_cache_manager_v2/chainAway.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/kvCache.h"
#include "kv_cache_manager_v2/kvCacheManager.h"
#include "kv_cache_manager_v2/page.h"
#include "kv_cache_manager_v2/storageManager.h"
#include "kv_cache_manager_v2/utils/optionalGilRelease.h"

#include "tensorrt_llm/common/assert.h"

#include <algorithm>
#include <unordered_map>
#include <utility>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

std::optional<LifeCycleId> moveableFullAttentionLifeCycle(LifeCycleRegistry const& lifeCycles)
{
    if (lifeCycles.ssmLifeCycleId().has_value())
    {
        return std::nullopt;
    }
    std::optional<LifeCycleId> full;
    for (auto const item : lifeCycles)
    {
        auto const* attn = std::get_if<AttnLifeCycle>(&item.lc);
        if (attn == nullptr || attn->isSparse)
        {
            return std::nullopt;
        }
        if (!attn->windowSize.has_value())
        {
            if (full.has_value())
            {
                return std::nullopt;
            }
            full = item.id;
        }
    }
    return full;
}

namespace
{

int levelBucket(CacheLevel level)
{
    return std::min(static_cast<int>(level.value()), 3);
}

//! Release slots to their pool. Caller holds the API lock exclusively.
void releaseToPool(StorageManager& storage, LifeCycleId lc, CacheLevel level, std::vector<Slot>& slots)
{
    for (auto& slot : slots)
    {
        if (slot.hasValidSlot())
        {
            storage.releaseSlot(lc, level, std::move(slot));
        }
    }
    slots.clear();
}

} // namespace

// ---------------------------------------------------------------------------
// ReturnDestination
// ---------------------------------------------------------------------------

ReturnDestination::ReturnDestination(std::shared_ptr<KvCacheManager> manager, LifeCycleId lifeCycle, CacheLevel level,
    std::vector<int> ordinals, std::vector<Slot> slots, std::weak_ptr<ReturnSlotReserve> reserve)
    : mManager(std::move(manager))
    , mLifeCycle(lifeCycle)
    , mLevel(level)
    , mOrdinals(std::move(ordinals))
    , mSlots(std::move(slots))
    , mReserve(std::move(reserve))
    , mFromReserve(!mReserve.expired())
{
    TLLM_CHECK(mOrdinals.size() == mSlots.size());
}

ReturnDestination::~ReturnDestination()
{
    if (mSlots.empty())
    {
        return;
    }
    KVCM2_POISON_ON_EXCEPT(
        [this]()
        {
            // Runs from tp_dealloc/GC with the GIL held; release it before waiting for the API lock.
            OptionalGilRelease const gilRelease;
            auto const apiLock = mManager->lockExclusive();
            auto reserve = mReserve.lock();
            if (reserve != nullptr)
            {
                // A writer may still be storing into these slots: never hand them out again.
                reserve->absorbDroppedLocked(std::move(mSlots));
            }
            else
            {
                releaseToPool(mManager->storage(), mLifeCycle, mLevel, mSlots);
            }
            mSlots.clear();
        });
}

std::vector<int> ReturnDestination::basePageIndices() const
{
    std::vector<int> result;
    result.reserve(mSlots.size());
    for (auto const& slot : mSlots)
    {
        result.push_back(slotIdToPageIndexValue(slot.slotId()));
    }
    return result;
}

bool ReturnDestination::pagesReady() const
{
    return std::all_of(mSlots.begin(), mSlots.end(), [](Slot const& slot) { return slot.readyEvent.queryComplete(); });
}

int ReturnDestination::numPendingEvents() const
{
    return static_cast<int>(
        std::count_if(mSlots.begin(), mSlots.end(), [](Slot const& slot) { return !slot.readyEvent.queryComplete(); }));
}

void ReturnDestination::waitInStream(CudaStream stream) const
{
    for (auto const& slot : mSlots)
    {
        slot.readyEvent.waitInStream(stream);
    }
}

std::vector<MemAddress> ReturnDestination::slotAddresses(PoolIndex poolIndex) const
{
    auto const apiLock = mManager->lockShared();
    auto& storage = mManager->storage();
    PoolGroupIndex const pgIdx = storage.getPoolGroupIndex(mLevel, mLifeCycle);
    std::vector<MemAddress> result;
    result.reserve(mSlots.size());
    for (auto const& slot : mSlots)
    {
        Address const address = storage.slotAddress(mLevel, pgIdx, slot.slotId(), poolIndex);
        auto const* mem = std::get_if<MemAddress>(&address);
        if (mem == nullptr)
        {
            throw LogicError("ReturnDestination::slotAddresses: the destination level is not addressable memory");
        }
        result.push_back(*mem);
    }
    return result;
}

// ---------------------------------------------------------------------------
// ReturnSlotReserve
// ---------------------------------------------------------------------------

ReturnSlotReserve::ReturnSlotReserve(KvCacheManager& manager, LifeCycleId lifeCycle, SlotCount targetSlots)
    : mManager(manager.shared_from_this())
    , mLifeCycle(lifeCycle)
    , mPoolGroup(manager.storage().getPoolGroupIndex(kHotLevel, lifeCycle))
    , mTarget(std::max<SlotCount>(targetSlots, 0))
{
}

ReturnSlotReserve::~ReturnSlotReserve()
{
    KVCM2_POISON_ON_EXCEPT(
        [this]()
        {
            OptionalGilRelease const gilRelease;
            auto const apiLock = mManager->lockExclusive();
            std::vector<Slot> slots;
            std::vector<Quarantined> quarantined;
            {
                std::lock_guard<std::mutex> const guard(mMutex);
                slots = std::move(mFree);
                mFree.clear();
                quarantined = std::move(mQuarantine);
                mQuarantine.clear();
            }
            auto& storage = mManager->storage();
            releaseToPool(storage, mLifeCycle, kHotLevel, slots);
            for (auto& entry : quarantined)
            {
                storage.releaseSlot(mLifeCycle, entry.level, std::move(entry.slot));
            }
        });
}

SlotCount ReturnSlotReserve::refill()
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockExclusive();
    auto& storage = mManager->storage();

    SlotCount need = 0;
    std::vector<Slot> surplus;
    {
        std::lock_guard<std::mutex> const guard(mMutex);
        need = mTarget - mOwned;
        if (need < 0)
        {
            SlotCount const n = std::min<SlotCount>(-need, static_cast<SlotCount>(mFree.size()));
            surplus.reserve(static_cast<size_t>(n));
            for (SlotCount i = 0; i < n; ++i)
            {
                surplus.push_back(std::move(mFree.back()));
                mFree.pop_back();
            }
            mOwned -= n;
            mCounters.released += static_cast<uint64_t>(n);
        }
    }
    SlotCount const numReleased = static_cast<SlotCount>(surplus.size());
    releaseToPool(storage, mLifeCycle, kHotLevel, surplus);
    if (need <= 0)
    {
        return -numReleased;
    }

    std::vector<Slot> got;
    try
    {
        got = storage.newSlotsForPoolGroup(kHotLevel, mPoolGroup, need);
    }
    catch (OutOfPagesError const&)
    {
        // Not enough evictable pages: take what is free without evicting.
        SlotCount const freeNow = storage.getStatistics(kHotLevel, mPoolGroup).free;
        SlotCount const n = std::min(need, freeNow);
        if (n > 0)
        {
            got = storage.newSlotsForPoolGroup(kHotLevel, mPoolGroup, n);
        }
    }
    SlotCount const numGot = static_cast<SlotCount>(got.size());
    {
        std::lock_guard<std::mutex> const guard(mMutex);
        std::move(got.begin(), got.end(), std::back_inserter(mFree));
        mOwned += numGot;
        mCounters.refilled += static_cast<uint64_t>(numGot);
    }
    return numGot;
}

std::unique_ptr<ReturnDestination> ReturnSlotReserve::take(
    std::vector<int> const& ordinals, bool requireReady, bool preferRuns)
{
    size_t const n = ordinals.size();
    std::vector<Slot> slots;
    slots.reserve(n);
    {
        std::lock_guard<std::mutex> const guard(mMutex);
        if (n > mFree.size())
        {
            ++mCounters.takeMisses;
            return nullptr;
        }
        if (preferRuns)
        {
            // Descending, so that the back of the free list holds the lowest ids.
            std::sort(mFree.begin(), mFree.end(),
                [](Slot const& lhs, Slot const& rhs) { return lhs.slotId() > rhs.slotId(); });
        }
        if (!requireReady)
        {
            for (size_t i = 0; i < n; ++i)
            {
                slots.push_back(std::move(mFree.back()));
                mFree.pop_back();
            }
        }
        else
        {
            // Scan from the back; ready slots are taken, the others keep their relative order.
            std::vector<size_t> picked;
            picked.reserve(n);
            for (size_t i = mFree.size(); i-- > 0 && picked.size() < n;)
            {
                if (mFree[i].readyEvent.queryComplete())
                {
                    picked.push_back(i);
                }
            }
            if (picked.size() < n)
            {
                ++mCounters.takeMisses;
                return nullptr;
            }
            std::vector<bool> taken(mFree.size(), false);
            for (size_t idx : picked)
            {
                slots.push_back(std::move(mFree[idx]));
                taken[idx] = true;
            }
            std::vector<Slot> rest;
            rest.reserve(mFree.size() - n);
            for (size_t i = 0; i < mFree.size(); ++i)
            {
                if (!taken[i])
                {
                    rest.push_back(std::move(mFree[i]));
                }
            }
            mFree = std::move(rest);
        }
        mGranted += static_cast<SlotCount>(n);
        ++mCounters.takes;
    }
    return std::make_unique<ReturnDestination>(
        mManager, mLifeCycle, kHotLevel, ordinals, std::move(slots), weak_from_this());
}

void ReturnSlotReserve::giveBack(ReturnDestination& dest)
{
    KVCM2_REJECT_IF_POISONED();
    if (dest.mSlots.empty())
    {
        return;
    }
    auto const apiLock = mManager->lockExclusive();
    if (dest.mFromReserve && dest.mReserve.lock().get() == this)
    {
        takeBackLocked(std::move(dest.mSlots));
    }
    else
    {
        releaseToPool(mManager->storage(), dest.mLifeCycle, dest.mLevel, dest.mSlots);
    }
    dest.mSlots.clear();
    dest.mOrdinals.clear();
}

void ReturnSlotReserve::quarantine(ReturnDestination& dest)
{
    KVCM2_REJECT_IF_POISONED();
    if (dest.mSlots.empty())
    {
        return;
    }
    if (dest.mLifeCycle != mLifeCycle)
    {
        throw LogicError("ReturnSlotReserve::quarantine: the destination belongs to another life cycle");
    }
    auto const apiLock = mManager->lockExclusive();
    bool const ours = dest.mFromReserve && dest.mReserve.lock().get() == this;
    SlotCount const n = static_cast<SlotCount>(dest.mSlots.size());
    {
        std::lock_guard<std::mutex> const guard(mMutex);
        for (auto& slot : dest.mSlots)
        {
            mQuarantine.push_back(Quarantined{dest.mLevel, std::move(slot)});
        }
        if (ours)
        {
            mGranted -= n;
            mOwned -= n;
        }
    }
    dest.mSlots.clear();
    dest.mOrdinals.clear();
}

ReturnSlotReserveStats ReturnSlotReserve::stats() const
{
    std::lock_guard<std::mutex> const guard(mMutex);
    ReturnSlotReserveStats result = mCounters;
    result.target = mTarget;
    result.owned = mOwned;
    result.free = static_cast<SlotCount>(mFree.size());
    result.freeReady = static_cast<SlotCount>(
        std::count_if(mFree.begin(), mFree.end(), [](Slot const& slot) { return slot.readyEvent.queryComplete(); }));
    result.granted = mGranted;
    result.quarantined = static_cast<SlotCount>(mQuarantine.size());
    return result;
}

SlotCount ReturnSlotReserve::deficit() const
{
    std::lock_guard<std::mutex> const guard(mMutex);
    return std::max<SlotCount>(mTarget - mOwned, 0);
}

SlotCount ReturnSlotReserve::target() const
{
    std::lock_guard<std::mutex> const guard(mMutex);
    return mTarget;
}

void ReturnSlotReserve::setTarget(SlotCount targetSlots)
{
    std::lock_guard<std::mutex> const guard(mMutex);
    mTarget = std::max<SlotCount>(targetSlots, 0);
}

bool ReturnSlotReserve::feedLocked(Slot& slot)
{
    std::lock_guard<std::mutex> const guard(mMutex);
    if (mOwned >= mTarget)
    {
        return false;
    }
    mFree.push_back(std::move(slot));
    ++mOwned;
    ++mCounters.fedByAway;
    return true;
}

void ReturnSlotReserve::noteLandedLocked(SlotCount numSlots)
{
    std::lock_guard<std::mutex> const guard(mMutex);
    mOwned -= numSlots;
    mGranted -= numSlots;
    mCounters.landed += static_cast<uint64_t>(numSlots);
}

void ReturnSlotReserve::takeBackLocked(std::vector<Slot>&& slots)
{
    std::lock_guard<std::mutex> const guard(mMutex);
    SlotCount const n = static_cast<SlotCount>(slots.size());
    std::move(slots.begin(), slots.end(), std::back_inserter(mFree));
    slots.clear();
    mGranted -= n;
    mCounters.givenBack += static_cast<uint64_t>(n);
}

void ReturnSlotReserve::absorbDroppedLocked(std::vector<Slot>&& slots)
{
    std::lock_guard<std::mutex> const guard(mMutex);
    SlotCount const n = static_cast<SlotCount>(slots.size());
    for (auto& slot : slots)
    {
        mQuarantine.push_back(Quarantined{kHotLevel, std::move(slot)});
    }
    slots.clear();
    mGranted -= n;
    mOwned -= n;
    mCounters.droppedUnconsumed += static_cast<uint64_t>(n);
}

// ---------------------------------------------------------------------------
// ChainAwayHandle
// ---------------------------------------------------------------------------

ChainAwayHandle::ChainAwayHandle(
    KvCacheManager& manager, std::vector<SharedPtr<Block>> const& blocks, LifeCycleId lifeCycle, uint64_t tag)
    : mManager(manager.shared_from_this())
    , mLifeCycle(lifeCycle)
    , mTag(tag)
{
    if (tag == 0)
    {
        throw LogicError("ChainAwayHandle: the tag must be non-zero");
    }
    // Exclusive: copies non-atomic refcounts of blocks reachable from the radix tree.
    auto const apiLock = mManager->lockExclusive();
    mEntries.resize(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i)
    {
        mEntries[i].block = blocks[i];
    }
}

ChainAwayHandle::~ChainAwayHandle()
{
    KVCM2_POISON_ON_EXCEPT(
        [this]()
        {
            // Runs from tp_dealloc/GC with the GIL held; release it before waiting for the API lock.
            OptionalGilRelease const gilRelease;
            auto const apiLock = mManager->lockExclusive();
            if (mState == State::kAway)
            {
                abandonLocked();
            }
            mEntries.clear();
        });
}

std::vector<SharedPtr<Block>> ChainAwayHandle::lockAttachedPrefix() const
{
    std::vector<SharedPtr<Block>> result;
    result.reserve(mEntries.size());
    for (size_t i = 0; i < mEntries.size(); ++i)
    {
        auto block = mEntries[i].block.lock();
        if (block == nullptr || block->isOrphan())
        {
            break;
        }
        bool const linked
            = i == 0 ? block->prev->type() == NodeBase::Type::kROOT_BLOCK : block->prev == result.back().get();
        if (!linked)
        {
            break;
        }
        result.push_back(std::move(block));
    }
    return result;
}

ChainAwayResult ChainAwayHandle::away(
    int minOrdinal, int endOrdinal, ReturnSlotReserve* reserve, bool relaxPartialLeaves)
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockExclusive();
    if (mState != State::kPlanned)
    {
        throw LogicError("ChainAwayHandle::away: the handle is not planned");
    }
    if (reserve != nullptr && reserve->lifeCycle() != mLifeCycle)
    {
        throw LogicError("ChainAwayHandle::away: the reserve belongs to another life cycle");
    }
    StorageManager& storage = mManager->storage();
    std::optional<CacheLevel> const storeLevel = storage.storeLevel();

    auto const blocks = lockAttachedPrefix();
    int const n = static_cast<int>(blocks.size());
    ChainAwayResult result;
    result.planBlocks = n;

    // Deepest first: a block is releasable only when its chain child is. Releasable blocks form a suffix.
    int firstGood = n;
    for (int i = n - 1; i >= 0; --i)
    {
        Block const& block = *blocks[static_cast<size_t>(i)];
        bool const held = std::any_of(block.storage.begin(), block.storage.end(),
            [](CommittedPage const* page) { return page != nullptr && page->status() != PageStatus::DROPPABLE; });
        if (held)
        {
            ++result.keptHeldBlocks;
            break;
        }
        CommittedPage const* fa = block.getPage(mLifeCycle);
        // Planned drops cover windowed and SSM pages only (planCommittedBlockDrop), so the test is on the FA page.
        if (fa == nullptr || fa->plannedDropCount != 0 || !fa->scheduledForEviction()
            || (storeLevel.has_value() && fa->cacheLevel == *storeLevel))
        {
            ++result.keptMissingBlocks;
            break;
        }
        Block const* chainChild = i + 1 < n ? blocks[static_cast<size_t>(i) + 1].get() : nullptr;
        bool closed = true;
        int partialLeaves = 0;
        for (auto const& [key, child] : block.next)
        {
            if (child.get() == chainChild)
            {
                // Classified on the previous step: reaching here means it is releasable.
                continue;
            }
            if (relaxPartialLeaves && !child->isFull() && child->next.empty())
            {
                ++partialLeaves;
                continue;
            }
            closed = false;
            break;
        }
        if (!closed)
        {
            ++result.keptSharedBlocks;
            break;
        }
        result.ignoredPartialLeafSiblings += partialLeaves;
        firstGood = i;
    }
    // Every block below a kept one is kept too: it has a kept child.

    int const beg = std::max(firstGood, std::max(minOrdinal, 0));
    int const end = endOrdinal < 0 ? n : std::min(endOrdinal, n);
    for (int i = beg; i < end; ++i)
    {
        Block& block = *blocks[static_cast<size_t>(i)];
        CommittedPage* fa = block.getPage(mLifeCycle);
        TLLM_CHECK(fa != nullptr);
        Entry& entry = mEntries[static_cast<size_t>(i)];
        entry.numTokens = fa->numTokensInBlock;
        entry.priority = fa->priority;
        CacheLevel const level = fa->cacheLevel;

        // The eviction list is the only owner of a droppable committed page; keep it alive across the exclusion.
        SharedPtr<Page> keep = fa->sharedFromThis();
        block.unlinkPage(mLifeCycle, fa); // page->block = nullptr: its destructor skips the subtree removal
        block.awayTag = mTag;
        block.awayLifeCycle = mLifeCycle;
        entry.away = true;
        storage.excludeFromEviction(*fa);
        if (level == kHotLevel && reserve != nullptr && keep.useCount() == 1)
        {
            Slot slot;
            slot.setSlotId(fa->slotId());
            slot.readyEvent = std::move(fa->readyEvent);
            fa->resetSlot();
            if (reserve->feedLocked(slot))
            {
                ++result.slotsToReserve;
            }
            else
            {
                storage.releaseSlot(mLifeCycle, level, std::move(slot));
            }
        }
        keep.reset(); // ~Page releases the slot when it was not moved into the reserve
        ++result.awayBlocks;
        ++result.awayPagesByLevel[static_cast<size_t>(levelBucket(level))];
        if (mFirstAwayOrdinal.load(std::memory_order_relaxed) < 0)
        {
            mFirstAwayOrdinal.store(i, std::memory_order_release);
        }
    }
    result.firstAwayOrdinal = mFirstAwayOrdinal.load(std::memory_order_relaxed);
    mState.store(result.awayBlocks > 0 ? State::kAway : State::kReleased, std::memory_order_release);
    if (result.awayBlocks == 0)
    {
        mEntries.clear();
    }
    return result;
}

std::vector<int> ChainAwayHandle::awayOrdinals() const
{
    auto const apiLock = mManager->lockExclusive();
    std::vector<int> result;
    if (mState != State::kAway)
    {
        return result;
    }
    auto const blocks = lockAttachedPrefix();
    for (size_t i = 0; i < blocks.size(); ++i)
    {
        if (returnDueLocked(*blocks[i], mEntries[i]))
        {
            result.push_back(static_cast<int>(i));
        }
    }
    return result;
}

std::unique_ptr<ReturnDestination> ChainAwayHandle::prepareReturn(CacheLevel level, std::vector<int> const& ordinals)
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockExclusive();
    auto& storage = mManager->storage();
    if (level.value() < 0 || level >= storage.numCacheLevels())
    {
        throw LogicError("ChainAwayHandle::prepareReturn: no such cache level");
    }
    if (storage.storeLevel().has_value() && level == *storage.storeLevel())
    {
        throw LogicError("ChainAwayHandle::prepareReturn: the store level cannot hold a return");
    }
    PoolGroupIndex const pgIdx = storage.getPoolGroupIndex(level, mLifeCycle);
    std::vector<Slot> slots;
    try
    {
        slots = storage.newSlotsForPoolGroup(level, pgIdx, static_cast<SlotCount>(ordinals.size()));
    }
    catch (OutOfPagesError const&)
    {
        return nullptr;
    }
    return std::make_unique<ReturnDestination>(
        mManager, mLifeCycle, level, ordinals, std::move(slots), std::weak_ptr<ReturnSlotReserve>{});
}

ChainLandResult ChainAwayHandle::land(
    ReturnDestination& dest, std::optional<CudaStream> copyStream, int lastBlockValid, ReturnSlotReserve* reserve)
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockExclusive();
    if (dest.mLifeCycle != mLifeCycle)
    {
        throw LogicError("ChainAwayHandle::land: the destination belongs to another life cycle");
    }
    StorageManager& storage = mManager->storage();
    ChainLandResult result;

    std::vector<Slot> slots = std::move(dest.mSlots);
    std::vector<int> ordinals = std::move(dest.mOrdinals);
    dest.mSlots.clear();
    dest.mOrdinals.clear();
    bool const reserveSlots = dest.mFromReserve && reserve != nullptr && dest.mReserve.lock().get() == reserve;

    std::vector<SharedPtr<Block>> blocks;
    if (mState == State::kAway)
    {
        blocks = lockAttachedPrefix();
    }
    int const numAttached = static_cast<int>(blocks.size());
    int const lastOrdinal = static_cast<int>(mEntries.size()) - 1;
    CachedCudaEvent const copied = copyStream.has_value() ? CachedCudaEvent(*copyStream) : CachedCudaEvent::makeNull();

    std::vector<Slot> back;
    for (size_t k = 0; k < slots.size(); ++k)
    {
        int const ord = ordinals[k];
        Slot& slot = slots[k];
        bool const inRange = mState == State::kAway && ord >= 0 && ord <= lastOrdinal;
        if (!inRange || !mEntries[static_cast<size_t>(ord)].away)
        {
            ++result.skippedNotAway;
            back.push_back(std::move(slot));
            continue;
        }
        Entry& entry = mEntries[static_cast<size_t>(ord)];
        if (ord >= numAttached)
        {
            // The node left the tree while away (an ancestor was dropped): nothing to land into.
            auto block = entry.block.lock();
            if (block != nullptr && block->awayTag == mTag)
            {
                block->awayTag = 0;
            }
            entry.away = false;
            ++result.skippedOrphan;
            back.push_back(std::move(slot));
            continue;
        }
        Block& block = *blocks[static_cast<size_t>(ord)];
        if (!returnDueLocked(block, entry))
        {
            // Another request filled the slot while away (a sibling commit or a re-attach adoption): its page wins.
            // A page there that covers fewer tokens than the recorded one is superseded below instead.
            if (block.awayTag == mTag)
            {
                block.awayTag = 0;
            }
            entry.away = false;
            ++result.skippedNotAway;
            back.push_back(std::move(slot));
            continue;
        }
        if (ord == lastOrdinal && lastBlockValid >= 0 && lastBlockValid != entry.numTokens)
        {
            block.awayTag = 0;
            entry.away = false;
            ++result.skippedLastBlock;
            back.push_back(std::move(slot));
            continue;
        }
        if (copyStream.has_value())
        {
            // The writer ordered its copy after the slot's own event, so the copy's completion dominates it.
            slot.readyEvent = copied;
        }
        auto page = makeShared<CommittedPage>(
            &storage, blocks[static_cast<size_t>(ord)], mLifeCycle, dest.mLevel, entry.numTokens, entry.priority);
        page->setSlot(slot);
        block.replacePage(mLifeCycle, page.get());
        block.awayTag = 0;
        entry.away = false;
        // The eviction list becomes the page's owner; it is queued at the back (most recently used).
        storage.scheduleForEviction(*page);
        ++result.landed;
    }

    if (result.landed > 0)
    {
        // The chain's windowed pages (the endpoint's SWA and draft windows) waited out the decode at their prefill
        // age; move them to the most-recently-used end with the landed pages, so the window is not evicted first.
        result.refreshedPages = refreshWindowedLocked(storage, blocks);
    }

    result.slotsBack = static_cast<int>(back.size());
    if (reserveSlots)
    {
        reserve->noteLandedLocked(result.landed);
        reserve->takeBackLocked(std::move(back));
    }
    else
    {
        releaseToPool(storage, mLifeCycle, dest.mLevel, back);
    }

    if (mState == State::kAway)
    {
        for (size_t i = 0; i < mEntries.size(); ++i)
        {
            Entry& entry = mEntries[i];
            if (!entry.away || static_cast<int>(i) >= numAttached)
            {
                continue;
            }
            Block& block = *blocks[i];
            if (!returnDueLocked(block, entry))
            {
                // Refilled by another request and not part of this destination: nothing is due for it any more.
                if (block.awayTag == mTag)
                {
                    block.awayTag = 0;
                }
                entry.away = false;
                continue;
            }
            ++result.stillAway;
        }
        if (result.stillAway == 0)
        {
            // Marks of nodes that left the tree are cleared with them; nothing else is outstanding.
            for (auto& entry : mEntries)
            {
                if (entry.away)
                {
                    auto block = entry.block.lock();
                    if (block != nullptr && block->awayTag == mTag)
                    {
                        block->awayTag = 0;
                    }
                    entry.away = false;
                }
            }
            mState = State::kLanded;
        }
    }
    return result;
}

bool ChainAwayHandle::returnDueLocked(Block const& block, Entry const& entry) const
{
    return entry.away && block.awayTag == mTag && block.canReplacePage(mLifeCycle, entry.numTokens);
}

int ChainAwayHandle::refreshWindowedLocked(StorageManager& storage, std::vector<SharedPtr<Block>> const& blocks) const
{
    int moved = 0;
    for (auto const& blockPtr : blocks)
    {
        Block& block = *blockPtr;
        for (LifeCycleId lc{0}; lc < block.storage.size(); ++lc)
        {
            if (lc == mLifeCycle)
            {
                continue;
            }
            CommittedPage* page = block.storage[lc];
            if (page != nullptr && page->status() == PageStatus::DROPPABLE && page->scheduledForEviction())
            {
                SharedPtr<Page> const keep = page->sharedFromThis();
                storage.excludeFromEviction(*page);
                storage.scheduleForEviction(*page);
                ++moved;
            }
        }
    }
    return moved;
}

ChainTouchResult ChainAwayHandle::touch(int fromOrdinal, int endOrdinal)
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockExclusive();
    ChainTouchResult result;
    if (mEntries.empty())
    {
        return result;
    }
    StorageManager& storage = mManager->storage();
    auto const blocks = lockAttachedPrefix();
    int const n = static_cast<int>(blocks.size());
    result.planBlocks = n;
    int const beg = std::max(fromOrdinal, 0);
    int const end = endOrdinal < 0 ? n : std::min(endOrdinal, n);
    // Same order as land(): the FA pages in ordinal order first, then the windowed pages.
    for (int i = beg; i < end; ++i)
    {
        CommittedPage* fa = blocks[static_cast<size_t>(i)]->getPage(mLifeCycle);
        if (fa != nullptr && fa->status() == PageStatus::DROPPABLE && fa->scheduledForEviction())
        {
            SharedPtr<Page> const keep = fa->sharedFromThis();
            storage.excludeFromEviction(*fa);
            storage.scheduleForEviction(*fa);
            ++result.touchedPages;
        }
    }
    result.refreshedPages = refreshWindowedLocked(storage, blocks);
    return result;
}

int ChainAwayHandle::abandonLocked()
{
    std::vector<SharedPtr<Block>> unmarked;
    for (size_t i = mEntries.size(); i-- > 0;)
    {
        Entry& entry = mEntries[i];
        if (!entry.away)
        {
            continue;
        }
        entry.away = false;
        auto block = entry.block.lock();
        if (block != nullptr && block->awayTag == mTag)
        {
            block->awayTag = 0;
            unmarked.push_back(std::move(block));
        }
    }
    // Deepest first. The prune keeps every block it detaches alive in `detached` until the end of the scope.
    std::vector<SharedPtr<Block>> detached;
    for (auto const& block : unmarked)
    {
        auto pruned = Block::pruneEmptyTail(block.get());
        std::move(pruned.begin(), pruned.end(), std::back_inserter(detached));
    }
    mState = State::kDropped;
    return static_cast<int>(unmarked.size());
}

int ChainAwayHandle::abandon()
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockExclusive();
    if (mState != State::kAway)
    {
        return 0;
    }
    return abandonLocked();
}

std::unique_ptr<ChainDemoteHandle> ChainAwayHandle::planChainDemote(int fromBlock) const
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockExclusive();
    auto const blocks = lockAttachedPrefix();
    std::vector<CommittedPage*> pages;
    for (int i = std::max(fromBlock, 0); i < static_cast<int>(blocks.size()); ++i)
    {
        CommittedPage* page = blocks[static_cast<size_t>(i)]->getPage(mLifeCycle);
        if (page == nullptr)
        {
            break;
        }
        pages.push_back(page);
    }
    if (pages.empty())
    {
        return nullptr;
    }
    return std::make_unique<ChainDemoteHandle>(*mManager, pages);
}

void ChainAwayHandle::release()
{
    auto const apiLock = mManager->lockExclusive();
    if (mState != State::kPlanned)
    {
        throw LogicError("ChainAwayHandle::release: the handle is not planned");
    }
    mEntries.clear();
    mState = State::kReleased;
}

ChainAwayHandle::State ChainAwayHandle::state() const noexcept
{
    return mState.load(std::memory_order_acquire);
}

int ChainAwayHandle::firstAwayOrdinal() const noexcept
{
    return mFirstAwayOrdinal.load(std::memory_order_acquire);
}

int ChainAwayHandle::awayTokenCount(int ordinal) const
{
    auto const apiLock = mManager->lockExclusive();
    if (ordinal < 0 || ordinal >= static_cast<int>(mEntries.size()) || !mEntries[static_cast<size_t>(ordinal)].away)
    {
        return -1;
    }
    return mEntries[static_cast<size_t>(ordinal)].numTokens;
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
