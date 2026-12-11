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

#include "kv_cache_manager_v2/storage/core.h"
#include "kv_cache_manager_v2/batchedPageCopy.h"

#include "kv_cache_manager_v2/utils/copyUtils.h"
#include "kv_cache_manager_v2/utils/funcGuard.h"

#include "tensorrt_llm/common/assert.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <ranges>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unistd.h>
#include <unordered_map>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

size_t tierAllocationGranularity(CacheTier tier, size_t quota)
{
    switch (tier)
    {
    case CacheTier::GPU_MEM:
    {
        // Device memory is mapped and unmapped in this unit and never released any other
        // way, so a large tier wants a large one: the mappings, not the bytes, are what a
        // bigger quota would otherwise multiply.
        constexpr size_t kPageSize = 2ULL << 20;
        size_t const ratio = quota / (kPageSize * 512);
        int const exponent = ratio == 0 ? 0 : std::min(4, static_cast<int>(std::log2(ratio)));
        return kPageSize << exponent;
    }
    // Host memory has no such constraint: madvise and mprotect take any page-aligned range,
    // so the unit is a fill chunk rather than a quantum and one size serves every tier. The
    // backing raises it to a page should a platform ever ask for more.
    case CacheTier::HOST_MEM: return hostMemSizeGranularity();
    case CacheTier::DISK: return kDiskPoolSizeGranularity;
    case CacheTier::REMOTE: return kRemotePoolSizeGranularity;
    default: throw std::invalid_argument("Invalid cache tier");
    }
}

// ---------------------------------------------------------------------------
// SlotIdMap
// ---------------------------------------------------------------------------

void SlotIdMap::append(size_t chunk)
{
    TLLM_CHECK_DEBUG(mChunkIndices.count(chunk) == 0);
    mChunkIndices[chunk] = mChunks.size();
    mChunks.push_back(chunk);
}

size_t SlotIdMap::pop()
{
    size_t const chunk = mChunks.back();
    mChunks.pop_back();
    mChunkIndices.erase(chunk);
    return chunk;
}

std::optional<LocalSlotIndex> SlotIdMap::localIndex(SlotId slotId) const noexcept
{
    if (slotId < SlotId{0})
    {
        return std::nullopt;
    }
    auto const chunk = static_cast<size_t>(slotId.value() / mChunkSize);
    auto const it = mChunkIndices.find(chunk);
    if (it == mChunkIndices.end())
    {
        return std::nullopt;
    }
    return LocalSlotIndex{static_cast<SlotCount>(it->second) * mChunkSize + slotId.value() % mChunkSize};
}

// ---------------------------------------------------------------------------
// SlotAllocator
// ---------------------------------------------------------------------------

SlotAllocator::SlotAllocator(
    SlotCount capacity, SlotIdMap const* slotMap, std::optional<LocalityDomainId> localityDomainId)
    : SlotAllocator(SlotWindow{SlotId{0}, SlotId{capacity}}, Growth::kAscending)
{
    mSlotMap = slotMap;
    mLocalityDomainId = localityDomainId;
}

SlotAllocator::SlotAllocator(SlotWindow window, Growth growth, Recycling recycling)
    : mWindow(window)
    , mTarget(window)
    , mIssued{window.begin, window.begin}
    , mGrowth(growth)
    , mRecycling(recycling)
    , mNumReadyRecycledSlots(0)
    , mOccupiedMask(slotCountToSizeT(window.end.value()))
{
    TLLM_CHECK_WITH_INFO(window.begin >= SlotCount{0} && !(window.end < window.begin),
        "SlotAllocator: window must be a non-negative, non-inverted range");
}

SlotAllocator::~SlotAllocator()
{
    // Mirrors Python SlotAllocator.__del__ (assert_critical checks).
    if (TLLM_UNLIKELY(gDebug))
    {
        KVCM2_CHECK_FATAL_WITH_INFO(slotCountToSizeT(mNumReadyRecycledSlots) == mRecycledSlots.size(),
            "SlotAllocator destroyed with unfinished events — did you call synchronize()?");
        KVCM2_CHECK_FATAL_WITH_INFO(
            !shrinkInProgress() && mOverflowSlots.empty(), "SlotAllocator destroyed while resize is in progress");
        KVCM2_CHECK_FATAL_WITH_INFO(
            mOccupiedMask.numSetBits() == 0, "SlotAllocator destroyed with occupied slots still in use");
        KVCM2_CHECK_FATAL_WITH_INFO(mRecycledSlots.size() == slotCountToSizeT(numActiveSlots()),
            "SlotAllocator destroyed with some slots not recycled");
    }

    // Recycled and overflow slots still carry their ids; the allocator owns them, so clear them
    // here rather than letting ~Slot report each one. A slot that escaped the allocator is not in
    // the recycle lists and is still reported.
    for (auto& slot : mRecycledSlots)
    {
        slot.resetSlot();
    }
    for (auto& slot : mOverflowSlots)
    {
        slot.resetSlot();
    }
}

SlotCount SlotAllocator::numFreeSlots() const noexcept
{
    // mIssued lies inside the target, so the rest of the target has never been handed out.
    SlotCount const neverIssued = mTarget.size() - mIssued.size();
    return slotCountValueFromSize(mRecycledSlots.size()) + neverIssued;
}

SlotCount SlotAllocator::numIssuedOutside(SlotWindow target) const noexcept
{
    // Issued ids are mIssued plus, during a shrink, the ones already counted outside mTarget.
    return mNumIssuedOutsideTarget + mIssued.size() - mIssued.intersect(target).size();
}

std::vector<SlotId> SlotAllocator::occupiedSlotIds() const
{
    std::vector<SlotId> result;
    for (SlotId id = mWindow.begin; id < mWindow.end; ++id)
    {
        if (mOccupiedMask.get(toSizeT(id)))
            result.push_back(toGlobal(id));
    }
    return result;
}

SlotId SlotAllocator::issueFreshId()
{
    TLLM_CHECK_DEBUG(mIssued.size() < mTarget.size());
    if (mIssued.empty())
    {
        // Start the run at the end of the target that fresh ids should come from.
        SlotId const anchor = mGrowth == Growth::kAscending ? mTarget.begin : mTarget.end;
        mIssued = SlotWindow{anchor, anchor};
    }
    bool const canGrowUp = mIssued.end < mTarget.end;
    bool const canGrowDown = mTarget.begin < mIssued.begin;
    bool const growUp = mGrowth == Growth::kAscending ? canGrowUp : !canGrowDown;
    if (growUp)
    {
        return mIssued.end++;
    }
    return --mIssued.begin;
}

SlotCount SlotAllocator::numOccupiedSlots() const noexcept
{
    return slotCountValueFromSize(mOccupiedMask.numSetBits());
}

Slot SlotAllocator::allocate()
{
    if (numFreeSlots() == 0)
    {
        throw OutOfPagesError("SlotAllocator: no free slots");
    }
    // Readiness only decides between a fresh id and the front recycled slot, so scan (one
    // cuEventQuery per call) only while a fresh id is left and no recycled slot is known ready.
    bool const freshAvailable = mIssued.size() < mTarget.size();
    if (freshAvailable && mNumReadyRecycledSlots == 0)
    {
        scrubEvents();
    }
    return takeFreeSlot();
}

Slot SlotAllocator::takeFreeSlot()
{
    Slot slot;
    if (mRecycling == Recycling::kReleaseOrder && !mRecycledSlots.empty())
    {
        // Ready slots form a prefix of the deque, so the front is ready iff any is.
        bool const frontIsReady = mNumReadyRecycledSlots > 0;
        slot = std::move(mRecycledSlots.front());
        mRecycledSlots.pop_front();
        TLLM_CHECK_DEBUG_WITH_INFO(slot.hasValidSlot(), "recycled slot has no valid id");
        if (frontIsReady)
        {
            --mNumReadyRecycledSlots;
        }
    }
    else if (mNumReadyRecycledSlots > 0)
    {
        TLLM_CHECK_DEBUG_WITH_INFO(!mRecycledSlots.empty(), "ready recycled slots > 0 but deque is empty");
        slot = std::move(mRecycledSlots.front());
        mRecycledSlots.pop_front();
        TLLM_CHECK_DEBUG_WITH_INFO(slot.hasValidSlot(), "ready recycled slot has no valid id");
        --mNumReadyRecycledSlots;
        TLLM_CHECK_DEBUG_WITH_INFO(slot.readyEvent.isClosed(), "ready recycled slot has non-null event");
    }
    else if (mIssued.size() < mTarget.size())
    {
        SlotId const local = issueFreshId();
        slot.setSlotId(toGlobal(local));
        if (!mFreshIdEvent.isClosed() && mFreshIdEventRange.contains(local))
        {
            slot.readyEvent = mFreshIdEvent;
        }
    }
    else
    {
        slot = std::move(mRecycledSlots.front());
        mRecycledSlots.pop_front();
        TLLM_CHECK_DEBUG_WITH_INFO(slot.hasValidSlot(), "non-ready recycled slot has no valid id");
    }
    mOccupiedMask.set(toSizeT(*toLocal(slot.slotId())));
    return slot;
}

std::vector<Slot> SlotAllocator::allocateMultiple(SlotCount numSlots)
{
    if (numSlots < 0)
    {
        throw LogicError("SlotAllocator::allocateMultiple: slot count must be non-negative");
    }
    if (numFreeSlots() < numSlots)
    {
        throw OutOfPagesError("SlotAllocator: not enough free slots");
    }
    std::vector<Slot> result;
    result.reserve(slotCountToSizeT(numSlots));
    // Slots released together share one event, so one readiness scan serves the whole batch.
    scrubEvents();
    for (SlotCount slotCount{0}; slotCount < numSlots; ++slotCount)
    {
        result.push_back(takeFreeSlot());
    }
    return result;
}

Slot SlotAllocator::takeFree(SlotId slotId)
{
    auto const local = toLocal(slotId);
    TLLM_CHECK_WITH_INFO(local.has_value() && mTarget.contains(*local) && !mOccupiedMask.get(toSizeT(*local)),
        "SlotAllocator::takeFree: id %ld is not a free id of the target window", static_cast<long>(slotId.value()));
    for (auto it = mRecycledSlots.begin(); it != mRecycledSlots.end(); ++it)
    {
        if (it->slotId() != slotId)
            continue;
        auto const index = static_cast<SlotCount>(it - mRecycledSlots.begin());
        Slot slot = std::move(*it);
        mRecycledSlots.erase(it);
        if (index < mNumReadyRecycledSlots)
            --mNumReadyRecycledSlots; // ready slots are a prefix of the deque
        mOccupiedMask.set(toSizeT(*local));
        TLLM_CHECK_DEBUG(check());
        return slot;
    }
    // Never issued: issue fresh ids up to it; the ones passed over are free, so recycle them.
    while (true)
    {
        TLLM_CHECK_WITH_INFO(mIssued.size() < mTarget.size(), "SlotAllocator::takeFree: id %ld cannot be issued",
            static_cast<long>(slotId.value()));
        SlotId const fresh = issueFreshId();
        Slot slot;
        slot.setSlotId(toGlobal(fresh));
        if (!mFreshIdEvent.isClosed() && mFreshIdEventRange.contains(fresh))
            slot.readyEvent = mFreshIdEvent;
        if (fresh == *local)
        {
            mOccupiedMask.set(toSizeT(*local));
            TLLM_CHECK_DEBUG(check());
            return slot;
        }
        if (slot.readyEvent.isClosed())
        {
            // Keep the ready slots a prefix of the deque.
            mRecycledSlots.insert(mRecycledSlots.begin() + mNumReadyRecycledSlots, std::move(slot));
            ++mNumReadyRecycledSlots;
        }
        else
        {
            mRecycledSlots.push_back(std::move(slot));
        }
    }
}

void SlotAllocator::release(Slot slot)
{
    if (!slot.hasValidSlot())
    {
        throw LogicError("SlotAllocator::release: slot has no valid id");
    }
    auto const local = toLocal(slot.slotId());
    if (!local.has_value() || !mWindow.contains(*local) || !mOccupiedMask.get(toSizeT(*local)))
    {
        // The id is not one this allocator has outstanding, so drop it rather than let the
        // rejected slot look like an unreleased one.
        slot.resetSlot();
        throw LogicError("SlotAllocator::release: slot is not occupied");
    }
    mOccupiedMask.clear(toSizeT(*local));
    if (mTarget.contains(*local))
    {
        mRecycledSlots.push_back(std::move(slot));
    }
    else
    {
        mOverflowSlots.push_back(std::move(slot));
    }
    // Readiness is scanned at the next allocation: a request releases all its slots under one
    // event, which would otherwise be queried once per slot.
    TLLM_CHECK_DEBUG(check());
}

void SlotAllocator::expand(SlotCount newNumSlots)
{
    TLLM_CHECK_DEBUG(newNumSlots > numSlots());
    expandWindow(SlotWindow{mWindow.begin, mWindow.begin + newNumSlots});
}

void SlotAllocator::expandWindow(SlotWindow window)
{
    TLLM_CHECK_DEBUG(check());
    TLLM_CHECK_DEBUG(!shrinkInProgress());
    TLLM_CHECK_WITH_INFO(window.contains(mWindow) && window != mWindow && window.begin >= SlotCount{0},
        "SlotAllocator::expandWindow: the new window must strictly contain the current one");
    if (toSizeT(window.end) > mOccupiedMask.size())
    {
        mOccupiedMask.resize(toSizeT(window.end));
    }
    mWindow = window;
    mTarget = window;
    TLLM_CHECK_DEBUG(check());
}

void SlotAllocator::prepareForShrink(SlotCount newNumSlots)
{
    TLLM_CHECK_DEBUG(newNumSlots < numSlots());
    prepareForShrinkWindow(SlotWindow{mWindow.begin, mWindow.begin + newNumSlots});
}

void SlotAllocator::prepareForShrinkWindow(SlotWindow target)
{
    TLLM_CHECK_DEBUG(check());
    TLLM_CHECK_DEBUG(!shrinkInProgress());
    TLLM_CHECK_WITH_INFO(mWindow.contains(target) && target != mWindow,
        "SlotAllocator::prepareForShrinkWindow: the target must lie strictly inside the current window");
    decltype(mRecycledSlots) newRecycled;
    SlotCount newNumReady = 0;
    SlotCount const oldNumReady = mNumReadyRecycledSlots;
    SlotCount idx = 0;
    for (auto& s : mRecycledSlots)
    {
        if (target.contains(*toLocal(s.slotId())))
        {
            if (idx < oldNumReady)
                ++newNumReady;
            newRecycled.push_back(std::move(s));
        }
        else
        {
            mOverflowSlots.push_back(std::move(s));
        }
        ++idx;
    }
    mRecycledSlots = std::move(newRecycled);
    mNumReadyRecycledSlots = newNumReady;
    // Issued ids outside the target become overflow; the run inside it stays contiguous.
    mNumIssuedOutsideTarget = numIssuedOutside(target);
    mIssued = mIssued.intersect(target);
    if (mIssued.empty())
    {
        // Disjoint: keep the (empty) run inside the target. issueFreshId() re-anchors it anyway.
        mIssued = SlotWindow{target.begin, target.begin};
    }
    mTarget = target;
    TLLM_CHECK_DEBUG(check());
}

void SlotAllocator::setFreshIdReadyEvent(SlotWindow range, CachedCudaEvent event)
{
    if (event.isClosed() || range.empty())
    {
        return;
    }
    if (!mFreshIdEvent.isClosed())
    {
        std::array<CachedCudaEvent, 2> events{std::move(mFreshIdEvent), std::move(event)};
        event = mergeEvents(events);
        range = range.hull(mFreshIdEventRange);
    }
    mFreshIdEvent = std::move(event);
    mFreshIdEventRange = range;
}

bool SlotAllocator::finishShrink(CachedCudaEvent* pendingCopies)
{
    TLLM_CHECK_DEBUG(check());
    // Every issued id outside the target has to come back before the window can shrink. An
    // underused pool (nothing issued outside the target) needs nothing back.
    SlotCount const expectedOverflow = mNumIssuedOutsideTarget;
    if (shrinkInProgress() && slotCountValueFromSize(mOverflowSlots.size()) == expectedOverflow)
    {
        // Validate uniqueness of slot IDs in overflow (debug only).
        if (TLLM_UNLIKELY(gDebug))
        {
            std::set<SlotId> ids;
            for (auto const& s : mOverflowSlots)
            {
                TLLM_CHECK(s.hasValidSlot());
                ids.insert(s.slotId());
            }
            TLLM_CHECK_WITH_INFO(ids.size() == mOverflowSlots.size(), "Duplicate slot IDs in overflow slots");
        }
        if (pendingCopies != nullptr)
        {
            // Hand the copies still reading the overflow slots on instead of waiting for them. Slots often share an
            // event: merge each distinct one once.
            std::vector<CachedCudaEvent> events;
            std::set<CUevent> seen;
            if (!pendingCopies->isClosed())
            {
                seen.insert(pendingCopies->handle());
                events.push_back(std::move(*pendingCopies));
            }
            for (auto& s : mOverflowSlots)
            {
                if (CUevent const h = s.readyEvent.handle(); h != nullptr && seen.insert(h).second)
                    events.push_back(s.readyEvent);
            }
            *pendingCopies = mergeEvents(events);
        }
        else
        {
            // Synchronize overflow events. Slots often share an event; synchronize() closes it, so
            // later slots holding the same event return immediately.
            for (auto& s : mOverflowSlots)
                s.readyEvent.synchronize();
        }
        for (auto& s : mOverflowSlots)
            s.resetSlot();
        mOverflowSlots.clear();
        mWindow = mTarget;
        mNumIssuedOutsideTarget = 0;
        scrubEvents();
        TLLM_CHECK_DEBUG(check());
        return true;
    }
    throw std::runtime_error("SlotAllocator::finishShrink: cannot finish shrink yet");
}

std::vector<SlotId> SlotAllocator::getSlotsBlockingShrink() const
{
    std::vector<SlotId> result;
    for (SlotId id = mWindow.begin; id < mWindow.end; ++id)
    {
        if (!mTarget.contains(id) && mOccupiedMask.get(toSizeT(id)))
            result.push_back(toGlobal(id));
    }
    return result;
}

void SlotAllocator::synchronize()
{
    while (slotCountToSizeT(mNumReadyRecycledSlots) != mRecycledSlots.size())
    {
        scrubEvents();
    }
}

bool SlotAllocator::check() const noexcept
{
    // Mirrors Python SlotAllocator._check(), generalized to windows.
    if (!mWindow.contains(mTarget) || !mTarget.contains(mIssued))
        return false;
    if (!shrinkInProgress() && (!mOverflowSlots.empty() || mNumIssuedOutsideTarget != 0))
        return false;
    if (mNumIssuedOutsideTarget > mWindow.size() - mTarget.size())
        return false;
    for (auto const& slot : mOverflowSlots)
    {
        if (!slot.hasValidSlot())
            return false;
        auto const id = toLocal(slot.slotId());
        if (!id.has_value() || mTarget.contains(*id) || !mWindow.contains(*id))
            return false;
    }
    SlotCount const accountedSlots = slotCountValueFromSize(mRecycledSlots.size())
        + slotCountValueFromSize(mOverflowSlots.size()) + numOccupiedSlots();
    if (accountedSlots != numActiveSlots())
        return false;
    return true;
}

void SlotAllocator::scrubEvents()
{
    if (!mFreshIdEvent.isClosed() && mFreshIdEvent.queryComplete())
    {
        mFreshIdEvent = CachedCudaEvent::makeNull();
    }
    for (size_t i = slotCountToSizeT(mNumReadyRecycledSlots); i < mRecycledSlots.size(); ++i)
    {
        if (mRecycledSlots[i].queryReady())
        {
            ++mNumReadyRecycledSlots;
        }
        else
        {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// GpuSlotPool
// ---------------------------------------------------------------------------

GpuSlotPool::GpuSlotPool(size_t slotSize, size_t vmSize, PooledPhysMemAllocator& physMemAllocator, SlotCount numSlots,
    TypedVec<LocalityDomainId, SlotIdMap> const* slotMaps)
    : SlotPoolBase(slotSize)
    , mVirtMem(vmSize, physMemAllocator)
    , mSlotMaps(slotMaps)
{
    TLLM_CHECK_DEBUG_WITH_INFO(
        vmSize % physMemAllocator.physMemSize() == 0, "vm_size must be aligned to phys_mem_size");
    TLLM_CHECK_DEBUG(
        mSlotMaps == nullptr || mSlotMaps->size() == LocalityDomainId{physMemAllocator.numLocalityDomains()});
    if (numSlots != 0)
    {
        resize(numSlots);
    }
}

size_t GpuSlotPool::computeNumPhysMem(size_t slotSize, SlotCount numSlots, size_t physMemSize) noexcept
{
    return divUp(slotCountToSizeT(numSlots) * slotSize, physMemSize);
}

SlotCount GpuSlotPool::computeNumSlots(size_t slotSize, size_t numPhysMem, size_t physMemSize) noexcept
{
    return slotCountValueFromSize(numPhysMem * physMemSize / slotSize);
}

SlotCount GpuSlotPool::numSlots() const noexcept
{
    SlotCount total = 0;
    for (LocalityDomainId localityDomainId{0}; localityDomainId < numLocalityDomains(); ++localityDomainId)
    {
        total += numSlots(localityDomainId);
    }
    return total;
}

SlotCount GpuSlotPool::numSlots(LocalityDomainId localityDomainId) const noexcept
{
    return computeNumSlots(mSlotSize, mVirtMem.numPhysMem(localityDomainId), mVirtMem.physMemSize());
}

void GpuSlotPool::destroy()
{
    mVirtMem.destroy();
}

void GpuSlotPool::resize(SlotCount newNumSlots)
{
    resize(newNumSlots, LocalityDomainId{0});
}

void GpuSlotPool::resize(SlotCount newNumSlots, LocalityDomainId localityDomainId)
{
    size_t const physSize = mVirtMem.physMemSize();
    size_t const required = computeNumPhysMem(mSlotSize, newNumSlots, physSize);
    size_t const old = mVirtMem.numPhysMem(localityDomainId);
    if (required < old)
    {
        mVirtMem.shrink(old - required, localityDomainId);
    }
    else if (required > old)
    {
        try
        {
            if (mSlotMaps == nullptr)
            {
                mVirtMem.extend(required - old, localityDomainId, old * physSize);
            }
            else
            {
                // Walk the domain's chunks in order; a chunk's bytes are a multiple of physSize in
                // every pool, so each piece maps whole physical chunks.
                auto const& slotMap = (*mSlotMaps)[localityDomainId];
                size_t const chunkBytes = slotCountToSizeT(slotMap.chunkSize()) * mSlotSize;
                size_t mapped = old * physSize;
                size_t const end = required * physSize;
                while (mapped < end)
                {
                    size_t const chunkIndex = mapped / chunkBytes;
                    size_t const offsetInChunk = mapped % chunkBytes;
                    size_t const size = std::min(end - mapped, chunkBytes - offsetInChunk);
                    size_t const offset = slotMap.chunks().at(chunkIndex) * chunkBytes + offsetInChunk;
                    mVirtMem.extend(size / physSize, localityDomainId, offset);
                    mapped += size;
                }
            }
        }
        catch (...)
        {
            size_t const added = mVirtMem.numPhysMem(localityDomainId) - old;
            if (added != 0)
            {
                mVirtMem.shrink(added, localityDomainId);
            }
            throw;
        }
    }
}

Address GpuSlotPool::slotAddress(SlotId slot) const
{
    // Slot ids may lie beyond numSlots() when domains interleave, so bound by the reservation.
    TLLM_CHECK_DEBUG_WITH_INFO(mSlotMaps == nullptr
            ? isValidSlotId(slot)
            : slot >= SlotId{0} && mSlotSize * (toSizeT(slot) + 1) <= mVirtMem.virtualBytes(),
        "GpuSlotPool::slotAddress: slot index out of bounds");
    return MemAddress(mVirtMem.address() + mSlotSize * toSizeT(slot));
}

// ---------------------------------------------------------------------------
// ArenaGpuSlotPool
// ---------------------------------------------------------------------------

ArenaGpuSlotPool::ArenaGpuSlotPool(size_t slotSize, MemAddress arenaBase, size_t arenaBytes, SlotWindow window,
    size_t granularity, CacheTier medium, HostMem const* fill)
    : SlotPoolBase(slotSize)
    , mArenaBase(arenaBase)
    , mArenaBytes(arenaBytes)
    , mGranularity(granularity)
    , mMedium(medium)
    , mFill(fill)
{
    setWindow(window);
}

void ArenaGpuSlotPool::waitSlotUsable(SlotId slot) const
{
    if (mFill != nullptr)
    {
        // Arena-relative ids: the slot ends (slot + 1) slots after the arena start.
        mFill->waitUsable(mSlotSize * (toSizeT(slot) + 1));
    }
}

void ArenaGpuSlotPool::destroy()
{
    // The memory belongs to the arena, which outlives every pool in it.
    mWindow = SlotWindow{mWindow.begin, mWindow.begin};
}

void ArenaGpuSlotPool::resize(SlotCount newNumSlots)
{
    setWindow(SlotWindow{mWindow.begin, mWindow.begin + newNumSlots});
}

void ArenaGpuSlotPool::setWindow(SlotWindow window)
{
    TLLM_CHECK_WITH_INFO(
        window.begin >= SlotCount{0} && !(window.end < window.begin) && toSizeT(window.end) <= mArenaBytes / mSlotSize,
        "ArenaGpuSlotPool::setWindow: window [%ld, %ld) does not fit an arena of %zu slots of %zu bytes",
        static_cast<long>(window.begin.value()), static_cast<long>(window.end.value()), mArenaBytes / mSlotSize,
        mSlotSize);
    mWindow = window;
}

Address ArenaGpuSlotPool::slotAddress(SlotId slot) const
{
    if (mBound)
    {
        auto const local = localId(slot);
        TLLM_CHECK_WITH_INFO(local.has_value(), "ArenaGpuSlotPool::slotAddress: group slot id %ld is not bound",
            static_cast<long>(slot.value()));
        return localAddress(*local);
    }
    TLLM_CHECK_DEBUG_WITH_INFO(isValidSlotId(slot), "ArenaGpuSlotPool::slotAddress: slot outside the pool's window");
    return MemAddress(mArenaBase + mSlotSize * toSizeT(slot));
}

MemAddress ArenaGpuSlotPool::localAddress(SlotId local) const
{
    TLLM_CHECK_DEBUG_WITH_INFO(isValidSlotId(local), "ArenaGpuSlotPool::localAddress: id outside the pool's window");
    return MemAddress(mArenaBase + mSlotSize * toSizeT(local));
}

void ArenaGpuSlotPool::bindInOrder(SlotWindow groupWindow, SlotCount groupIdBound)
{
    TLLM_CHECK_WITH_INFO(
        !mBound && groupWindow.size() == mWindow.size() && toSizeT(groupWindow.end) <= slotCountToSizeT(groupIdBound),
        "ArenaGpuSlotPool::bindInOrder: the group window must match this pool's window in size");
    mBound = true;
    mGroupToLocal.assign(slotCountToSizeT(groupIdBound), -1);
    mLocalToGroup.assign(slotCountToSizeT(slotIdUpperBound()), -1);
    for (SlotCount i = 0; i < groupWindow.size(); ++i)
    {
        bind(groupWindow.begin + i, mWindow.begin + i);
    }
}

void ArenaGpuSlotPool::rebindInOrder(SlotWindow groupWindow)
{
    TLLM_CHECK_WITH_INFO(
        mBound && groupWindow.size() == mWindow.size() && toSizeT(groupWindow.end) <= mGroupToLocal.size(),
        "ArenaGpuSlotPool::rebindInOrder: the group window must match this pool's window in size");
    std::fill(mGroupToLocal.begin(), mGroupToLocal.end(), -1);
    mLocalToGroup.assign(slotCountToSizeT(slotIdUpperBound()), -1);
    for (SlotCount i = 0; i < groupWindow.size(); ++i)
    {
        bind(groupWindow.begin + i, mWindow.begin + i);
    }
}

void ArenaGpuSlotPool::bindPositions(SlotWindow groupWindow, std::vector<SlotCount> const& positions)
{
    TLLM_CHECK_WITH_INFO(mBound && groupWindow.size() == mWindow.size()
            && slotCountValueFromSize(positions.size()) == groupWindow.size()
            && toSizeT(groupWindow.end) <= mGroupToLocal.size(),
        "ArenaGpuSlotPool::bindPositions: one position per id of a group window as large as this pool's");
    std::fill(mGroupToLocal.begin(), mGroupToLocal.end(), -1);
    mLocalToGroup.assign(slotCountToSizeT(slotIdUpperBound()), -1);
    for (size_t i = 0; i < positions.size(); ++i)
    {
        TLLM_CHECK_WITH_INFO(positions[i] >= 0 && positions[i] < groupWindow.size(),
            "ArenaGpuSlotPool::bindPositions: position %ld out of range", static_cast<long>(positions[i]));
        bind(groupWindow.begin + static_cast<SlotCount>(i), mWindow.begin + positions[i]); // checks uniqueness
    }
}

std::optional<SlotId> ArenaGpuSlotPool::localId(SlotId slot) const noexcept
{
    if (slot < SlotId{0} || toSizeT(slot) >= mGroupToLocal.size() || mGroupToLocal[toSizeT(slot)] < 0)
        return std::nullopt;
    return SlotId{mGroupToLocal[toSizeT(slot)]};
}

std::optional<SlotId> ArenaGpuSlotPool::groupId(SlotId local) const noexcept
{
    if (local < SlotId{0} || toSizeT(local) >= mLocalToGroup.size() || mLocalToGroup[toSizeT(local)] < 0)
        return std::nullopt;
    return SlotId{mLocalToGroup[toSizeT(local)]};
}

void ArenaGpuSlotPool::bind(SlotId slot, SlotId local)
{
    TLLM_CHECK_WITH_INFO(mBound && !localId(slot).has_value() && !groupId(local).has_value()
            && toSizeT(slot) < mGroupToLocal.size() && toSizeT(local) < mLocalToGroup.size(),
        "ArenaGpuSlotPool::bind: group slot id %ld or own id %ld is out of range or already bound",
        static_cast<long>(slot.value()), static_cast<long>(local.value()));
    mGroupToLocal[toSizeT(slot)] = static_cast<int32_t>(local.value());
    mLocalToGroup[toSizeT(local)] = static_cast<int32_t>(slot.value());
}

void ArenaGpuSlotPool::unbind(SlotId slot)
{
    if (auto const local = localId(slot))
    {
        mLocalToGroup[toSizeT(*local)] = -1;
        mGroupToLocal[toSizeT(slot)] = -1;
    }
}

void ArenaGpuSlotPool::swapBindings(SlotId a, SlotId b)
{
    TLLM_CHECK_WITH_INFO(mBound && a >= SlotId{0} && b >= SlotId{0} && toSizeT(a) < mGroupToLocal.size()
            && toSizeT(b) < mGroupToLocal.size(),
        "ArenaGpuSlotPool::swapBindings: group slot id out of range");
    auto const localA = localId(a);
    auto const localB = localId(b);
    unbind(a);
    unbind(b);
    if (localB)
        bind(a, *localB);
    if (localA)
        bind(b, *localA);
}

Address ArenaGpuSlotPool::baseAddress() const
{
    return mArenaBase;
}

// ---------------------------------------------------------------------------
// HostSlotPool
// ---------------------------------------------------------------------------

HostSlotPool::HostSlotPool(size_t slotSize, SlotCount numSlots, size_t vmSize, HostMemBackingOptions const& options)
    : SlotPoolBase(slotSize)
    , mCommitUnit(hostMemSizeGranularity())
    // registerUnit = slotSize: every copy here is a whole slot and the driver rejects
    // one that crosses a registration, so the backing keeps its registration bounds on
    // slot multiples -- which leaves the commit unit free of the slot size.
    //
    // waitForFill = false: the owning pool group blocks per allocation on only the range
    // it hands out, so serving can start before the whole tier is committed.
    , mHostMem(std::max(vmSize, alignedSize(numSlots)), alignedSize(numSlots),
          HostMemBackingOptions{.registerUnit = slotSize,
              .allowRemoteNumaFallback = options.allowRemoteNumaFallback,
              .useThp = options.useThp,
              .numaNode = options.numaNode},
          /*waitForFill=*/false)
{
}

void HostSlotPool::waitSlotUsable(SlotId slot) const
{
    mHostMem.waitUsable(mSlotSize * (toSizeT(slot) + 1));
}

size_t HostSlotPool::alignedSize(SlotCount numSlots) const noexcept
{
    // Rounded to the unit memory is allocated and released in, which is what
    // every size handed to HostMem must be a multiple of. Deliberately not the
    // fill chunk: the last fill step is simply short.
    return roundUp(slotCountToSizeT(numSlots) * mSlotSize, mCommitUnit);
}

SlotCount HostSlotPool::numSlots() const noexcept
{
    return slotCountValueFromSize(mHostMem.size() / mSlotSize);
}

void HostSlotPool::destroy()
{
    mHostMem.destroy();
}

void HostSlotPool::resize(SlotCount newNumSlots)
{
    mHostMem.resize(alignedSize(newNumSlots));
}

Address HostSlotPool::slotAddress(SlotId slot) const
{
    TLLM_CHECK_DEBUG_WITH_INFO(isValidSlotId(slot), "HostSlotPool::slotAddress: slot index out of bounds");
    return MemAddress(mHostMem.address() + mSlotSize * toSizeT(slot));
}

// ---------------------------------------------------------------------------
// DiskSlotPool
// ---------------------------------------------------------------------------

DiskSlotPool::DiskSlotPool(std::string const& directory, size_t slotSize, SlotCount numSlots)
    : SlotPoolBase(slotSize)
{
    // Try O_TMPFILE first, fall back to mkstemp.
    mFd = ::open(directory.c_str(), O_TMPFILE | O_RDWR | O_EXCL, 0664);
    if (mFd < 0)
    {
        if (errno == EOPNOTSUPP)
        {
            char tmpl[PATH_MAX];
            snprintf(tmpl, sizeof(tmpl), "%s/kvXXXXXX", directory.c_str());
            mFd = ::mkstemp(tmpl);
            if (mFd < 0)
            {
                throw DiskOOMError("DiskSlotPool: mkstemp failed: " + std::string(std::strerror(errno)));
            }
            ::unlink(tmpl);
        }
        else
        {
            throw DiskOOMError("DiskSlotPool: open O_TMPFILE failed: " + std::string(std::strerror(errno)));
        }
    }
    resize(numSlots);
}

DiskSlotPool::~DiskSlotPool()
{
    destroy();
}

SlotCount DiskSlotPool::numSlots() const noexcept
{
    return mNumSlots;
}

void DiskSlotPool::destroy()
{
    if (mFd != kBadFileDescriptor)
    {
        // This file's transfers are normally done by now: the pool group synchronizes its slots' ready events, which
        // are recorded after each transfer's completion wait, before destroying them. The wait guards the descriptor
        // against any piece still in flight. It is process-wide, so it also waits for other managers' disk I/O.
        waitForDiskIo();
        ::close(mFd);
        mFd = kBadFileDescriptor;
    }
    mNumSlots = SlotCount{0};
}

void DiskSlotPool::resize(SlotCount newNumSlots)
{
    // Recorded only once the file really changed size: resizeFile throws without resizing.
    resizeFile(mFd, slotCountToSizeT(newNumSlots) * mSlotSize);
    mNumSlots = newNumSlots;
}

Address DiskSlotPool::slotAddress(SlotId slot) const
{
    TLLM_CHECK_WITH_INFO(isValidSlotId(slot), "DiskSlotPool::slotAddress: slot index out of bounds");
    size_t const byteOffset = toSizeT(slot) * mSlotSize;
    TLLM_CHECK_DEBUG_WITH_INFO(byteOffset <= static_cast<size_t>(std::numeric_limits<ssize_t>::max()),
        "DiskSlotPool::slotAddress: byte offset out of range");
    return DiskAddress{mFd, static_cast<ssize_t>(byteOffset)};
}

// ---------------------------------------------------------------------------
// RemoteSlotPool
// ---------------------------------------------------------------------------

RemoteSlotPool::RemoteSlotPool(SharedPtr<RemoteMemClient> client, size_t slotSize, SlotCount numSlots)
    : SlotPoolBase(slotSize)
    , mRange(std::make_unique<RemoteRange>(std::move(client), slotSize))
{
    resize(numSlots);
}

RemoteSlotPool::~RemoteSlotPool()
{
    destroy();
}

void RemoteSlotPool::destroy()
{
    // Returns the chunks to the process's client; the claims stay with it.
    mRange.reset();
    mNumSlots = SlotCount{0};
}

void RemoteSlotPool::resize(SlotCount newNumSlots)
{
    TLLM_CHECK_WITH_INFO(mRange != nullptr, "RemoteSlotPool::resize after destroy");
    mRange->reserve(newNumSlots);
    mNumSlots = newNumSlots;
}

Address RemoteSlotPool::slotAddress(SlotId /*slot*/) const
{
    throw LogicError("RemoteSlotPool::slotAddress: remote slots have no local address; use remoteRange()");
}

RemoteRange& RemoteSlotPool::remoteRange() const
{
    TLLM_CHECK_WITH_INFO(mRange != nullptr, "RemoteSlotPool::remoteRange after destroy");
    return *mRange;
}

// ---------------------------------------------------------------------------
// PoolGroupBase
// ---------------------------------------------------------------------------

PoolGroupBase::PoolGroupBase(SlotCount numSlots)
{
    mSlotAllocators.push_back(std::make_unique<SlotAllocator>(numSlots));
}

// Window-based groups are the arena's (copy-based rebalancing), whose shrinks vacate slots by position: recycle in
// release order so that TP ranks keep identical layouts.
PoolGroupBase::PoolGroupBase(SlotWindow window, SlotAllocator::Growth growth)
{
    mSlotAllocators.push_back(std::make_unique<SlotAllocator>(window, growth, SlotAllocator::Recycling::kReleaseOrder));
}

SlotCount PoolGroupBase::getNumSlotsFromPools(LocalityDomainId /*localityDomainId*/) const noexcept
{
    if (mPools.empty())
        return 0;
    SlotCount minSlots = mPools.front()->numSlots();
    for (PoolIndex poolIdx{1}; poolIdx < mPools.size(); ++poolIdx)
    {
        minSlots = std::min(minSlots, mPools[poolIdx]->numSlots());
    }
    return minSlots;
}

PoolGroupBase::~PoolGroupBase()
{
    KVCM2_POISON_ON_EXCEPT([this]() { destroy(); });
}

SlotCount PoolGroupBase::numSlots(LocalityDomainId localityDomainId) const noexcept
{
    SlotCount n = mSlotAllocators[localityDomainId]->numSlots();
    if (TLLM_UNLIKELY(gDebug))
    {
        // Mirrors Python PoolGroupBase.num_slots: assert num_slots <= self._get_num_slots_from_pools()
        [[maybe_unused]] SlotCount poolSlots = getNumSlotsFromPools(localityDomainId);
        TLLM_CHECK_WITH_INFO(n <= poolSlots, "SlotAllocator capacity exceeds pool capacity");
    }
    return n;
}

Slot PoolGroupBase::allocate(LocalityDomainId localityDomainId)
{
    Slot slot = mSlotAllocators.at(localityDomainId)->allocate();
    // A failed fill surfaces out of _waitSlotUsable, after the slot is already taken, so it
    // is returned to the allocator before the error propagates.
    auto rollback = FuncGuard([&]() { release(std::move(slot)); });
    _waitSlotUsable(slot.slotId());
    rollback.cancel();
    return slot;
}

void PoolGroupBase::_waitSlotUsable(SlotId slot) const
{
    for (auto const& pool : mPools)
    {
        pool->waitSlotUsable(slot);
    }
}

void PoolGroupBase::waitUsable() const
{
    if (numSlots() != 0)
    {
        _waitSlotUsable(SlotId{numSlots() - 1});
    }
}

std::vector<Slot> PoolGroupBase::allocateMultiple(SlotCount numSlots, LocalityDomainId localityDomainId)
{
    if (numSlots == SlotCount{0})
    {
        return {};
    }
    std::vector<Slot> slots = mSlotAllocators.at(localityDomainId)->allocateMultiple(numSlots);
    auto rollback
        = FuncGuard([&]() { std::ranges::for_each(slots, [this](Slot& slot) { release(std::move(slot)); }); });
    // Slot ids are not returned in order, so the highest one bounds them all.
    _waitSlotUsable(std::ranges::max(slots | std::views::transform(&Slot::slotId)));
    rollback.cancel();
    return slots;
}

void PoolGroupBase::release(Slot slot)
{
    LocalityDomainId const owner = localityDomainOf(slot.slotId()).value_or(LocalityDomainId{0});
    mSlotAllocators.at(owner)->release(std::move(slot));
}

void PoolGroupBase::destroy()
{
    if (mDestroyed)
        return;
    for (auto& allocator : mSlotAllocators)
    {
        if (allocator->numSlots() != 0)
        {
            allocator->synchronize();
            allocator->prepareForShrink(0);
            allocator->finishShrink();
        }
    }
    for (auto& p : mPools)
        p->destroy();
    mDestroyed = true;
}

void PoolGroupBase::resizePools(std::optional<SlotCount> newNumSlots, LocalityDomainId localityDomainId)
{
    TLLM_CHECK_DEBUG(localityDomainId == LocalityDomainId{0});
    SlotCount n = newNumSlots.value_or(mSlotAllocators[LocalityDomainId{0}]->numSlots());
    for (auto& p : mPools)
        p->resize(n);
    // Mirrors Python PoolGroupBase.resize_pools: assert NDEBUG or self._check(True)
    // After resize, allocator capacity must not exceed pool capacity (allow mismatch).
    TLLM_CHECK_DEBUG_WITH_INFO(mSlotAllocators[LocalityDomainId{0}]->numSlots() <= getNumSlotsFromPools(),
        "After resizePools: allocator capacity exceeds pool capacity");
}

void PoolGroupBase::setPoolWindows(SlotWindow window)
{
    for (auto& p : mPools)
    {
        if (!p->isBound())
            p->setWindow(window);
    }
}

bool PoolGroupBase::hasBoundPools() const noexcept
{
    return std::any_of(mPools.begin(), mPools.end(), [](auto const& p) { return p->isBound(); });
}

ArenaGpuSlotPool& PoolGroupBase::arenaPool(PoolIndex poolIdx)
{
    auto* pool = dynamic_cast<ArenaGpuSlotPool*>(mPools.at(poolIdx).get());
    TLLM_CHECK_WITH_INFO(pool != nullptr, "PoolGroupBase::arenaPool: pool %d is not an arena pool", poolIdx.value());
    return *pool;
}

ArenaGpuSlotPool const& PoolGroupBase::arenaPool(PoolIndex poolIdx) const
{
    return const_cast<PoolGroupBase*>(this)->arenaPool(poolIdx);
}

void PoolGroupBase::swapBoundPoolBindings(SlotId dst, SlotId src)
{
    // From pool 0: in a lane group (CoReba doc 44) it is bound too.
    for (PoolIndex poolIdx{0}; poolIdx < mPools.size(); ++poolIdx)
    {
        if (mPools[poolIdx]->isBound())
            arenaPool(poolIdx).swapBindings(dst, src);
    }
}

void PoolGroupBase::completeBindings()
{
    SlotWindow const window = mSlotAllocators[LocalityDomainId{0}]->window();
    for (PoolIndex poolIdx{0}; poolIdx < mPools.size(); ++poolIdx)
    {
        if (!mPools[poolIdx]->isBound())
            continue;
        auto& pool = arenaPool(poolIdx);
        TLLM_CHECK_WITH_INFO(pool.window().size() == window.size(),
            "completeBindings: bound pool %d has %ld slots, the group %ld", poolIdx.value(),
            static_cast<long>(pool.window().size()), static_cast<long>(window.size()));
        // Ids outside the window are free, so their bindings go.
        auto const& bindings = pool.bindings();
        for (size_t id = 0; id < bindings.size(); ++id)
        {
            SlotId const slot{static_cast<SlotCount>(id)};
            if (bindings[id] >= 0 && !window.contains(slot))
                pool.unbind(slot);
        }
        // Every id inside the window gets one of the pool's ids, in order.
        SlotId local = pool.window().begin;
        for (SlotId slot = window.begin; slot < window.end; ++slot)
        {
            if (pool.localId(slot).has_value())
            {
                TLLM_CHECK_WITH_INFO(pool.window().contains(*pool.localId(slot)),
                    "completeBindings: group slot id %ld is bound outside its pool's window",
                    static_cast<long>(slot.value()));
                continue;
            }
            while (pool.groupId(local).has_value())
                ++local;
            TLLM_CHECK_WITH_INFO(
                pool.window().contains(local), "completeBindings: bound pool %d ran out of ids", poolIdx.value());
            pool.bind(slot, local);
        }
    }
}

std::vector<HalfOpenRange<SlotCount>> PoolGroupBase::slotRanges() const
{
    // The allocator's window: [0, numSlots()) except for an arena group, whose ids are arena-relative.
    SlotWindow const window = mSlotAllocators[LocalityDomainId{0}]->window();
    if (window.empty())
    {
        return {};
    }
    return {{window.begin.value(), window.end.value()}};
}

TypedVec<PoolIndex, Address> PoolGroupBase::slotAddress(SlotId slotId) const
{
    TypedVec<PoolIndex, Address> addrs;
    addrs.reserve(mPools.size());
    for (auto const& p : mPools)
        addrs.push_back(p->slotAddress(slotId));
    return addrs;
}

TypedVec<PoolIndex, size_t> PoolGroupBase::slotSize() const
{
    TypedVec<PoolIndex, size_t> sizes;
    sizes.reserve(mPools.size());
    for (auto const& p : mPools)
        sizes.push_back(p->slotSize());
    return sizes;
}

// ---------------------------------------------------------------------------
// GpuPoolGroup
// ---------------------------------------------------------------------------

size_t localityDomainChunkSlots(TypedVec<PoolIndex, size_t> const& slotSizeList, size_t physMemSize)
{
    // Includes the pools holding smaller quantization-scale buffers.
    size_t chunkSlots = 1;
    for (size_t sz : slotSizeList)
    {
        chunkSlots = std::lcm(chunkSlots, physMemSize / std::gcd(physMemSize, sz));
    }
    return chunkSlots;
}

GpuPoolGroup::GpuPoolGroup(TypedVec<LocalityDomainId, SlotCount> const& numSlots,
    TypedVec<PoolIndex, size_t> const& slotSizeList, PooledPhysMemAllocator& physMemAllocator,
    TypedVec<PoolIndex, bool> sparsity, HostMemBackingOptions const& hostOptions,
    std::optional<size_t> sparseReservation)
    : PoolGroupBase(physMemAllocator.numLocalityDomains() == 1 ? numSlots.at(LocalityDomainId{0}) : SlotCount{0})
{
    int const numLocalityDomains = physMemAllocator.numLocalityDomains();
    TLLM_CHECK_WITH_INFO(numSlots.size().value() == numLocalityDomains,
        "GpuPoolGroup: one initial slot count per locality domain is required");
    if (sparsity.empty())
    {
        sparsity = TypedVec<PoolIndex, bool>(slotSizeList.size(), false);
    }
    TLLM_CHECK_WITH_INFO(
        sparsity.size() == slotSizeList.size(), "GpuPoolGroup: one sparsity flag per pool is required");
    size_t physMemSize = physMemAllocator.physMemSize();
    // Query total GPU memory to size virtual address space (mirrors Python GpuPoolGroup).
    size_t totalGpuMem = 0;
    {
        CUdevice dev{};
        cuCheck(cuCtxGetDevice(&dev));
        cuCheck(cuDeviceTotalMem(&totalGpuMem, dev));
    }
    TLLM_CHECK_WITH_INFO(!slotSizeList.empty(), "GpuPoolGroup: slotSizeList must not be empty");
    // Every pool reserves address space for the most slots this group could ever hold: the
    // count all of device memory would buy. A slot is one row spanning every pool, and only
    // the device-backed pools draw on that memory, so they alone set the count. No quota can
    // exceed device memory, so this reservation is a bound the allocator cannot reach.
    size_t deviceSlotBytes = 0;
    for (PoolIndex p{0}; p < slotSizeList.size(); ++p)
    {
        if (!sparsity[p])
        {
            deviceSlotBytes += slotSizeList.at(p);
        }
    }
    TLLM_CHECK_WITH_INFO(deviceSlotBytes > 0,
        "GpuPoolGroup: a wholly sparse group has no device bytes per slot to size its reservation from");
    size_t const maxSlots = totalGpuMem / deviceSlotBytes;

    if (numLocalityDomains == 1)
    {
        SlotCount const initialSlots = numSlots[LocalityDomainId{0}];
        for (PoolIndex p{0}; p < slotSizeList.size(); ++p)
        {
            size_t const sz = slotSizeList.at(p);
            size_t const grain = sparsity[p] ? hostMemSizeGranularity() : physMemSize;
            size_t reserved = maxSlots * sz;
            if (sparsity[p] && sparseReservation.has_value())
            {
                reserved = std::min(reserved, *sparseReservation);
            }
            size_t const vmSize
                = std::max(roundUp(reserved, grain), roundUp(slotCountToSizeT(initialSlots) * sz, grain));
            if (sparsity[p])
            {
                // A sparse pool's pages: host memory, device-mapped, so the sparse cache fills
                // from them without a host round trip. The reservation is host address space,
                // not device, but it is as hard a bound: HostMem keeps a fixed base and rejects
                // a resize past it. maxSlots alone would keep it unreachable, but scaled by a
                // sparse slot it can exceed the address space, so `sparseReservation` caps it
                // and growth past the cap is refused.
                // Huge pages are requested only here: these pools hold the offloaded sparse history,
                // which is large, long-lived and read in bulk.
                HostMemBackingOptions sparseOptions = hostOptions;
                sparseOptions.useThp = true;
                mPools.push_back(std::make_unique<HostSlotPool>(sz, initialSlots, vmSize, sparseOptions));
                continue;
            }
            mPools.push_back(std::make_unique<GpuSlotPool>(sz, vmSize, physMemAllocator, initialSlots));
        }
        return;
    }

    TLLM_CHECK_WITH_INFO(std::ranges::none_of(sparsity, [](bool sparse) { return sparse; }),
        "GpuPoolGroup: sparse pools need a single locality domain");
    size_t const chunkSize = localityDomainChunkSlots(slotSizeList, physMemSize);
    mChunkSize = static_cast<SlotCount>(chunkSize);
    // At most one partially used chunk per domain needs extra VA padding.
    mMaxChunks = divUp(maxSlots, chunkSize) + static_cast<size_t>(numLocalityDomains);
    mChunkOwner.assign(mMaxChunks, -1);

    mSlotMaps.reserve(LocalityDomainId{numLocalityDomains});
    mSlotAllocators.clear();
    for (LocalityDomainId localityDomainId{0}; localityDomainId < numLocalityDomains; ++localityDomainId)
    {
        mSlotMaps.emplace_back(mChunkSize);
    }
    for (LocalityDomainId localityDomainId{0}; localityDomainId < numLocalityDomains; ++localityDomainId)
    {
        mSlotAllocators.push_back(
            std::make_unique<SlotAllocator>(SlotCount{0}, &mSlotMaps[localityDomainId], localityDomainId));
    }
    for (size_t sz : slotSizeList)
    {
        mPools.push_back(
            std::make_unique<GpuSlotPool>(sz, mMaxChunks * chunkSize * sz, physMemAllocator, SlotCount{0}, &mSlotMaps));
    }
    for (LocalityDomainId localityDomainId{0}; localityDomainId < numLocalityDomains; ++localityDomainId)
    {
        SlotCount const count = numSlots[localityDomainId];
        resizePools(count, localityDomainId);
        if (count != 0)
        {
            mSlotAllocators[localityDomainId]->expand(count);
        }
    }
}

GpuPoolGroup::~GpuPoolGroup()
{
    KVCM2_POISON_ON_EXCEPT([this]() { destroy(); });
}

size_t GpuPoolGroup::roundedNumBytes(CacheTier medium) const
{
    if (mSlotMaps.empty())
    {
        return PoolGroupBase::roundedNumBytes(medium);
    }
    size_t total = 0;
    for (auto const& pool : mPools)
    {
        if (pool->medium() != medium)
        {
            continue;
        }
        auto const& gpuPool = static_cast<GpuSlotPool const&>(*pool);
        for (LocalityDomainId localityDomainId{0}; localityDomainId < gpuPool.numLocalityDomains(); ++localityDomainId)
        {
            total += roundUp(
                gpuPool.slotSize() * slotCountToSizeT(gpuPool.numSlots(localityDomainId)), gpuPool.sizeGranularity());
        }
    }
    return total;
}

SlotCount GpuPoolGroup::getNumSlotsFromPools(LocalityDomainId localityDomainId) const noexcept
{
    // Only a localized group holds per-domain pools, and it has no host-backed sparse ones.
    if (mSlotMaps.empty())
        return PoolGroupBase::getNumSlotsFromPools(localityDomainId);
    SlotCount minSlots = std::numeric_limits<SlotCount>::max();
    for (auto const& pool : mPools)
    {
        minSlots = std::min(minSlots, static_cast<GpuSlotPool const&>(*pool).numSlots(localityDomainId));
    }
    return minSlots;
}

void GpuPoolGroup::resizeSlotMap(SlotCount numSlots, LocalityDomainId localityDomainId)
{
    if (mSlotMaps.empty())
    {
        return;
    }
    auto& slotMap = mSlotMaps[localityDomainId];
    size_t const numChunks = divUp(slotCountToSizeT(numSlots), slotCountToSizeT(mChunkSize));
    if (numChunks > slotMap.chunks().size() + mFreeChunks.size() + mMaxChunks - mNumChunks)
    {
        throw OutOfPagesError("GpuPoolGroup: slot ranges exceed the virtual memory reservation");
    }
    while (slotMap.chunks().size() < numChunks)
    {
        size_t chunk;
        if (!mFreeChunks.empty())
        {
            chunk = mFreeChunks.top();
            mFreeChunks.pop();
        }
        else
        {
            chunk = mNumChunks++;
        }
        slotMap.append(chunk);
        mChunkOwner[chunk] = static_cast<int8_t>(localityDomainId.value());
    }
    while (slotMap.chunks().size() > numChunks)
    {
        size_t const chunk = slotMap.pop();
        mChunkOwner[chunk] = -1;
        mFreeChunks.push(chunk);
    }
}

// Resize backing transactionally without changing issued ids or the allocator capacity.
void GpuPoolGroup::resizePools(std::optional<SlotCount> newNumSlots, LocalityDomainId localityDomainId)
{
    if (mSlotMaps.empty())
    {
        PoolGroupBase::resizePools(newNumSlots, localityDomainId);
        return;
    }
    SlotCount const target = newNumSlots.value_or(mSlotAllocators.at(localityDomainId)->numSlots());
    std::vector<SlotCount> oldCounts;
    oldCounts.reserve(mPools.stdSize());
    SlotCount oldNumSlots = 0;
    for (auto const& pool : mPools)
    {
        SlotCount const count = static_cast<GpuSlotPool const&>(*pool).numSlots(localityDomainId);
        oldCounts.push_back(count);
        oldNumSlots = std::max(oldNumSlots, count);
    }
    if (target > oldNumSlots)
    {
        resizeSlotMap(target, localityDomainId);
    }
    try
    {
        for (auto& pool : mPools)
        {
            static_cast<GpuSlotPool&>(*pool).resize(target, localityDomainId);
        }
    }
    catch (...)
    {
        for (PoolIndex poolIdx{0}; poolIdx < mPools.size(); ++poolIdx)
        {
            static_cast<GpuSlotPool&>(*mPools[poolIdx]).resize(oldCounts[toSizeT(poolIdx)], localityDomainId);
        }
        resizeSlotMap(oldNumSlots, localityDomainId);
        throw;
    }
    resizeSlotMap(target, localityDomainId);
    TLLM_CHECK_DEBUG_WITH_INFO(mSlotAllocators[localityDomainId]->numSlots() <= getNumSlotsFromPools(localityDomainId),
        "After resizePools: allocator capacity exceeds pool capacity");
}

std::vector<HalfOpenRange<SlotCount>> GpuPoolGroup::slotRanges() const
{
    if (mSlotMaps.empty())
    {
        return PoolGroupBase::slotRanges();
    }
    std::vector<HalfOpenRange<SlotCount>> ranges;
    for (LocalityDomainId localityDomainId{0}; localityDomainId < numLocalityDomains(); ++localityDomainId)
    {
        SlotCount const count = mSlotAllocators[localityDomainId]->numSlots();
        auto const& chunks = mSlotMaps[localityDomainId].chunks();
        for (size_t i = 0; i < chunks.size(); ++i)
        {
            SlotCount const size = std::min(mChunkSize, count - static_cast<SlotCount>(i) * mChunkSize);
            if (size > 0)
            {
                SlotCount const start = static_cast<SlotCount>(chunks[i]) * mChunkSize;
                ranges.emplace_back(start, start + size);
            }
        }
    }
    std::ranges::sort(ranges, {}, &HalfOpenRange<SlotCount>::beg);
    std::vector<HalfOpenRange<SlotCount>> merged;
    for (auto const& [start, end] : ranges)
    {
        if (!merged.empty() && merged.back().end == start)
        {
            merged.back().end = end;
        }
        else
        {
            merged.emplace_back(start, end);
        }
    }
    return merged;
}

GpuPoolGroup::GpuPoolGroup(TypedVec<PoolIndex, SlotWindow> const& poolWindows, SlotAllocator::Growth growth,
    TypedVec<PoolIndex, size_t> const& slotSizeList, MemAddress arenaBase, size_t arenaBytes, size_t arenaGranularity,
    bool lanes)
    : PoolGroupBase(
        lanes ? SlotWindow{SlotId{0}, SlotId{poolWindows.at(PoolIndex{0}).size()}} : poolWindows.at(PoolIndex{0}),
        lanes ? SlotAllocator::Growth::kAscending : growth)
{
    if (lanes)
    {
        TLLM_CHECK_WITH_INFO(poolWindows.size() == slotSizeList.size() && !slotSizeList.empty(),
            "GpuPoolGroup: one arena window per pool is required");
        size_t perSlot = 0;
        for (size_t const s : slotSizeList)
            perSlot += s;
        // Logical ids: at most as many as the whole arena holds of this group.
        SlotCount const groupIdBound = slotCountValueFromSize(arenaBytes / perSlot + 1);
        SlotWindow const groupWindow{SlotId{0}, SlotId{poolWindows[PoolIndex{0}].size()}};
        for (PoolIndex poolIdx{0}; poolIdx < slotSizeList.size(); ++poolIdx)
        {
            mPools.push_back(std::make_unique<ArenaGpuSlotPool>(
                slotSizeList[poolIdx], arenaBase, arenaBytes, poolWindows[poolIdx], arenaGranularity));
            arenaPool(poolIdx).bindInOrder(groupWindow, groupIdBound);
        }
        return;
    }
    TLLM_CHECK_WITH_INFO(poolWindows.size() == slotSizeList.size() && !slotSizeList.empty(),
        "GpuPoolGroup: one arena window per pool is required");
    SlotWindow const groupWindow = poolWindows[PoolIndex{0}];
    for (PoolIndex poolIdx{0}; poolIdx < slotSizeList.size(); ++poolIdx)
    {
        mPools.push_back(std::make_unique<ArenaGpuSlotPool>(
            slotSizeList[poolIdx], arenaBase, arenaBytes, poolWindows[poolIdx], arenaGranularity));
    }
    // Pool 0's ids are the group's; the other pools bind them to their own.
    SlotCount const groupIdBound = mPools[PoolIndex{0}]->slotIdUpperBound();
    for (PoolIndex poolIdx{1}; poolIdx < slotSizeList.size(); ++poolIdx)
    {
        arenaPool(poolIdx).bindInOrder(groupWindow, groupIdBound);
    }
}

// ---------------------------------------------------------------------------
// HostPoolGroup
// ---------------------------------------------------------------------------

HostPoolGroup::HostPoolGroup(SlotCount numSlots, TypedVec<PoolIndex, size_t> const& slotSizeList, size_t groupVmSize,
    HostMemBackingOptions const& options)
    : PoolGroupBase(numSlots)
{
    TLLM_CHECK_WITH_INFO(!slotSizeList.empty(), "HostPoolGroup: slotSizeList must not be empty");
    // Each pool reserves address space proportional to its slot size, so that
    // the pools can grow together up to the bound. Mirrors GpuPoolGroup, which
    // divides the device's memory the same way.
    size_t const maxSlotSize = *std::max_element(slotSizeList.begin(), slotSizeList.end());
    for (size_t sz : slotSizeList)
    {
        double const sizeRatio = static_cast<double>(sz) / static_cast<double>(maxSlotSize);
        // Rounded here because the share is scaled by a ratio and so lands anywhere, while
        // HostMem takes only whole granules. Up rather than down, and the shares may then
        // sum past groupVmSize: this is address space, which costs nothing until committed.
        auto const poolVmSize
            = roundUp(static_cast<size_t>(static_cast<double>(groupVmSize) * sizeRatio), hostMemSizeGranularity());
        mPools.push_back(std::make_unique<HostSlotPool>(sz, numSlots, poolVmSize, options));
    }
}

HostPoolGroup::HostPoolGroup(
    SlotWindow window, SlotAllocator::Growth growth, size_t slotSize, HostMem const& arena, size_t unitBytes)
    : PoolGroupBase(window, growth)
{
    // The arena is filled from its start in the background; the pool waits for the fill to pass a slot's end
    // before the slot is handed out (PoolGroupBase::allocate).
    mPools.push_back(std::make_unique<ArenaGpuSlotPool>(
        slotSize, arena.address(), arena.vmSize(), window, unitBytes, CacheTier::HOST_MEM, &arena));
}

// ---------------------------------------------------------------------------
// DiskPoolGroup
// ---------------------------------------------------------------------------

DiskPoolGroup::DiskPoolGroup(
    SlotCount numSlots, TypedVec<PoolIndex, size_t> const& slotSizeList, std::string const& directory)
    : PoolGroupBase(numSlots)
{
    for (size_t sz : slotSizeList)
    {
        mPools.push_back(std::make_unique<DiskSlotPool>(directory, sz, numSlots));
    }
}

// ---------------------------------------------------------------------------
// RemotePoolGroup
// ---------------------------------------------------------------------------

RemotePoolGroup::RemotePoolGroup(
    SlotCount numSlots, TypedVec<PoolIndex, size_t> const& slotSizeList, SharedPtr<RemoteMemClient> const& client)
    : PoolGroupBase(numSlots)
{
    for (size_t sz : slotSizeList)
    {
        mPools.push_back(std::make_unique<RemoteSlotPool>(client, sz, numSlots));
    }
}

RemoteRange& RemotePoolGroup::remoteRange(PoolIndex poolIdx) const
{
    return static_cast<RemoteSlotPool const&>(*mPools.at(poolIdx)).remoteRange();
}

// ---------------------------------------------------------------------------
// CacheLevelStorage
// ---------------------------------------------------------------------------

std::vector<Slot> CacheLevelStorage::allocateMultiple(
    PoolGroupIndex pgIdx, SlotCount numSlots, LocalityDomainId localityDomainId)
{
    return mPoolGroups.at(pgIdx)->allocateMultiple(numSlots, localityDomainId);
}

void CacheLevelStorage::release(PoolGroupIndex pgIdx, Slot slot)
{
    mPoolGroups.at(pgIdx)->release(std::move(slot));
}

SlotCount CacheLevelStorage::numFreeSlots(PoolGroupIndex pgIdx, LocalityDomainId localityDomainId) const
{
    return mPoolGroups.at(pgIdx)->numFreeSlots(localityDomainId);
}

TypedVec<PoolIndex, Address> CacheLevelStorage::slotAddress(PoolGroupIndex pgIdx, SlotId slotId) const
{
    return mPoolGroups.at(pgIdx)->slotAddress(slotId);
}

// ---------------------------------------------------------------------------
// GpuCacheLevelStorage
// ---------------------------------------------------------------------------

GpuCacheLevelStorage::GpuCacheLevelStorage(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
    TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, PooledPhysMemAllocator& physMemAllocator,
    HostMemBackingOptions const& hostOptions, std::optional<size_t> sparseReservation)
    : mPhysMemAllocator(physMemAllocator)
{
    TLLM_CHECK_WITH_INFO(slotCountList.size() == slotDescList.size(),
        "GpuCacheLevelStorage: slotCountList and slotDescList must have the same length");
    // slotCountList is per domain: StorageManager sizes it from an equal share of the quota.
    int const numLocalityDomains = mPhysMemAllocator.numLocalityDomains();
    for (PoolGroupIndex pgIdx{0}; pgIdx < slotDescList.size(); ++pgIdx)
    {
        auto const& slotDesc = slotDescList[pgIdx];
        auto const sizes = slotDesc.slotSizeList();
        TypedVec<PoolIndex, bool> sparsity;
        sparsity.reserve(sizes.size());
        for (PoolIndex pool{0}; pool < sizes.size(); ++pool)
        {
            sparsity.push_back(slotDesc.isSparse(pool));
        }
        mPoolGroups.push_back(std::make_unique<GpuPoolGroup>(
            TypedVec<LocalityDomainId, SlotCount>(LocalityDomainId{numLocalityDomains}, slotCountList[pgIdx]), sizes,
            mPhysMemAllocator, std::move(sparsity), hostOptions, sparseReservation));
    }
}

// ---------------------------------------------------------------------------
// ArenaGpuCacheLevelStorage
// ---------------------------------------------------------------------------

ArenaGpuCacheLevelStorage::ArenaGpuCacheLevelStorage(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
    size_t arenaBytes, TypedVec<PoolGroupIndex, float> const& ratioList,
    TypedVec<PoolGroupIndex, SlotCount> const& minSlots, PooledPhysMemAllocator& physMemAllocator,
    FixedSlotCounts const& fixedSlots, HostMemBackingOptions const& hostOptions,
    std::optional<size_t> sparseReservation, bool lanes)
    : mArenaBytes(arenaBytes)
    // Mapped in full now and never remapped: rebalancing only moves windows.
    , mArena(arenaBytes, physMemAllocator, arenaBytes / physMemAllocator.physMemSize())
    , mLanes(lanes)
{
    PoolGroupIndex const numPg = slotDescList.size();
    TLLM_CHECK_WITH_INFO(arenaBytes > 0 && arenaBytes % physMemAllocator.physMemSize() == 0,
        "GPU arena size %zu must be a positive multiple of %zu", arenaBytes, physMemAllocator.physMemSize());
    TLLM_CHECK_WITH_INFO(fixedSlots.empty() || fixedSlots.size() == numPg,
        "GPU arena: fixed slot counts must be empty or have one entry per pool group");
    TLLM_CHECK_WITH_INFO(ratioList.size() == numPg && minSlots.size() == numPg,
        "GPU arena: ratios and min slots must have one entry per pool group");
    mInArena = TypedVec<PoolGroupIndex, std::uint8_t>(numPg, 1);
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> sizes;
    sizes.reserve(numPg);
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        sizes.push_back(slotDescList[pgIdx].slotSizeList());
        bool const fixed = !fixedSlots.empty() && fixedSlots[pgIdx].has_value();
        mInArena[pgIdx] = fixed ? 0 : 1;
        if (!fixed)
        {
            mElastic.push_back(pgIdx);
        }
        // Sparse pools (host memory, device-mapped; sparse attention KV cache offload) live outside device
        // memory and so outside the arena. A fixed group, which never moves, can hold them in an allocation
        // of its own.
        for (PoolIndex p{0}; p < sizes[pgIdx].size(); ++p)
        {
            TLLM_CHECK_WITH_INFO(fixed || !slotDescList[pgIdx].isSparse(p),
                "Copy-based rebalancing supports sparse (host-backed) pools only in a pool group of fixed size; "
                "pool group %d pool %d is sparse",
                pgIdx.value(), p.value());
        }
    }
    TLLM_CHECK_WITH_INFO(!mElastic.empty(), "GPU arena: every pool group is fixed, so there is nothing to rebalance");

    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> elasticSizes;
    TypedVec<PoolGroupIndex, float> elasticRatios;
    TypedVec<PoolGroupIndex, SlotCount> elasticMinSlots;
    for (PoolGroupIndex const pgIdx : mElastic)
    {
        elasticSizes.push_back(sizes[pgIdx]);
        elasticRatios.push_back(ratioList[pgIdx]);
        elasticMinSlots.push_back(minSlots[pgIdx]);
    }
    auto const windows = computeArenaPoolWindows(arenaBytes, elasticSizes, elasticRatios, elasticMinSlots);
    PoolGroupIndex const numElastic{static_cast<int>(mElastic.size())};
    PoolGroupIndex position{0};
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        if (!mInArena[pgIdx])
        {
            TypedVec<PoolIndex, bool> sparsity;
            for (PoolIndex p{0}; p < sizes[pgIdx].size(); ++p)
                sparsity.push_back(slotDescList[pgIdx].isSparse(p));
            mPoolGroups.push_back(std::make_unique<GpuPoolGroup>(
                TypedVec<LocalityDomainId, SlotCount>(LocalityDomainId{1}, *fixedSlots[pgIdx]), sizes[pgIdx],
                physMemAllocator, std::move(sparsity), hostOptions, sparseReservation));
            continue;
        }
        mPoolGroups.push_back(std::make_unique<GpuPoolGroup>(windows[position], growthFor(position, numElastic),
            sizes[pgIdx], arenaBase(), arenaBytes, physMemAllocator.physMemSize(), mLanes));
        ++position;
    }
}

ArenaGpuCacheLevelStorage::~ArenaGpuCacheLevelStorage()
{
    KVCM2_POISON_ON_EXCEPT([this]() { destroy(); });
}

void ArenaGpuCacheLevelStorage::destroy()
{
    CacheLevelStorage::destroy();
    mArena.destroy();
}

size_t ArenaGpuCacheLevelStorage::fixedBytes(CacheTier medium) const
{
    size_t total = 0;
    for (PoolGroupIndex pgIdx{0}; pgIdx < mPoolGroups.size(); ++pgIdx)
    {
        if (!mInArena[pgIdx])
            total += mPoolGroups[pgIdx]->roundedNumBytes(medium);
    }
    return total;
}

TypedVec<PoolGroupIndex, SlotWindow> ArenaGpuCacheLevelStorage::windows() const
{
    TypedVec<PoolGroupIndex, SlotWindow> result;
    result.reserve(mPoolGroups.size());
    for (auto const& pg : mPoolGroups)
        result.push_back(pg->slotAllocator().window());
    return result;
}

TypedVec<PoolGroupIndex, TypedVec<PoolIndex, SlotWindow>> ArenaGpuCacheLevelStorage::poolWindows() const
{
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, SlotWindow>> result;
    result.reserve(mPoolGroups.size());
    for (PoolGroupIndex pgIdx{0}; pgIdx < mPoolGroups.size(); ++pgIdx)
    {
        auto const& pg = *mPoolGroups[pgIdx];
        TypedVec<PoolIndex, SlotWindow> pools;
        for (PoolIndex poolIdx{0}; poolIdx < pg.numPools(); ++poolIdx)
        {
            // A fixed group's pools share its slot ids, from 0.
            pools.push_back(mInArena[pgIdx] ? pg.arenaPool(poolIdx).window() : pg.slotAllocator().window());
        }
        result.push_back(std::move(pools));
    }
    return result;
}

namespace
{
SlotCount arenaMinSlotsOf(TypedVec<PoolGroupIndex, SlotCount> const& minSlots, PoolGroupIndex pgIdx)
{
    return std::max(minSlots[pgIdx], SlotCount{1});
}

// computeArenaWindows: smallest share that still yields minSlots after its step 2. Each boundary snaps
// by up to half the larger neighbouring slot size (a full one is reserved), and rounding to whole
// blocks at the two ends loses under one block each.
double singlePoolArenaFloorBytes(TypedVec<PoolGroupIndex, size_t> const& slotSizes,
    TypedVec<PoolGroupIndex, SlotCount> const& minSlots, PoolGroupIndex pgIdx)
{
    PoolGroupIndex const numPg = slotSizes.size();
    size_t const s = slotSizes[pgIdx];
    size_t margin = 2 * s;
    if (pgIdx > PoolGroupIndex{0})
        margin += std::max(s, slotSizes[pgIdx - 1]);
    if (pgIdx + 1 < numPg)
        margin += std::max(s, slotSizes[pgIdx + 1]);
    return static_cast<double>(slotCountToSizeT(arenaMinSlotsOf(minSlots, pgIdx)) * s + margin);
}

// computeArenaPoolWindows: a pool loses under one of its blocks where its share begins (rounding up
// to a whole block) and under one where it ends; the group then keeps the count every pool reaches.
double multiPoolArenaFloorBytes(
    size_t perSlot, TypedVec<PoolGroupIndex, SlotCount> const& minSlots, PoolGroupIndex pgIdx)
{
    return static_cast<double>((slotCountToSizeT(arenaMinSlotsOf(minSlots, pgIdx)) + 2) * perSlot);
}
} // namespace

size_t ArenaGpuCacheLevelStorage::minArenaBytes(TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizes,
    TypedVec<PoolGroupIndex, SlotCount> const& minSlots)
{
    PoolGroupIndex const numPg = slotSizes.size();
    TLLM_CHECK_WITH_INFO(minSlots.size() == numPg, "minArenaBytes: min slots must have one entry per pool group");
    bool const singlePools = std::all_of(
        slotSizes.begin(), slotSizes.end(), [](auto const& sizes) { return sizes.size() == PoolIndex{1}; });
    double total = 0.0;
    TypedVec<PoolGroupIndex, size_t> groupSizes;
    for (auto const& sizes : slotSizes)
        groupSizes.push_back(sizes[PoolIndex{0}]);
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        if (singlePools)
        {
            total += singlePoolArenaFloorBytes(groupSizes, minSlots, pgIdx);
        }
        else
        {
            size_t perSlot = 0;
            for (size_t const s : slotSizes[pgIdx])
                perSlot += s;
            total += multiPoolArenaFloorBytes(perSlot, minSlots, pgIdx);
        }
    }
    return static_cast<size_t>(std::ceil(total));
}

TypedVec<PoolGroupIndex, TypedVec<PoolIndex, SlotWindow>> ArenaGpuCacheLevelStorage::computePoolWindows(
    TypedVec<PoolGroupIndex, float> const& ratioList, TypedVec<PoolGroupIndex, SlotCount> const& minSlots) const
{
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> sizes;
    TypedVec<PoolGroupIndex, float> ratios;
    TypedVec<PoolGroupIndex, SlotCount> floors;
    for (PoolGroupIndex const pgIdx : mElastic)
    {
        sizes.push_back(mPoolGroups[pgIdx]->slotSize());
        ratios.push_back(ratioList.at(pgIdx));
        floors.push_back(minSlots.at(pgIdx));
    }
    auto const elastic = computeArenaPoolWindows(mArenaBytes, sizes, ratios, floors);
    auto result = poolWindows(); // fixed groups keep theirs
    for (PoolGroupIndex position{0}; position < elastic.size(); ++position)
        result[mElastic[static_cast<size_t>(position.value())]] = elastic[position];
    return result;
}

bool ArenaGpuCacheLevelStorage::hasBoundPools() const noexcept
{
    return std::any_of(mPoolGroups.begin(), mPoolGroups.end(), [](auto const& pg) { return pg->hasBoundPools(); });
}

TypedVec<PoolGroupIndex, TypedVec<PoolIndex, SlotWindow>> ArenaGpuCacheLevelStorage::computeArenaPoolWindows(
    size_t arenaBytes, TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizes,
    TypedVec<PoolGroupIndex, float> const& ratioList, TypedVec<PoolGroupIndex, SlotCount> const& minSlots)
{
    PoolGroupIndex const numPg = slotSizes.size();
    TLLM_CHECK_WITH_INFO(numPg > PoolGroupIndex{0} && ratioList.size() == numPg && minSlots.size() == numPg,
        "computeArenaPoolWindows: slot sizes, ratios and min slots must have one entry per pool group");
    bool const singlePools = std::all_of(
        slotSizes.begin(), slotSizes.end(), [](auto const& sizes) { return sizes.size() == PoolIndex{1}; });
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, SlotWindow>> result(numPg);
    if (singlePools)
    {
        TypedVec<PoolGroupIndex, size_t> groupSizes;
        for (auto const& sizes : slotSizes)
            groupSizes.push_back(sizes[PoolIndex{0}]);
        auto const windows = computeArenaWindows(arenaBytes, groupSizes, ratioList, minSlots);
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
            result[pgIdx] = TypedVec<PoolIndex, SlotWindow>{windows[pgIdx]};
        return result;
    }

    TypedVec<PoolGroupIndex, size_t> perSlot(numPg, 0);
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        TLLM_CHECK_WITH_INFO(!slotSizes[pgIdx].empty() && ratioList[pgIdx] > 0.f,
            "computeArenaPoolWindows: every group needs a pool and a positive ratio");
        for (size_t const s : slotSizes[pgIdx])
        {
            TLLM_CHECK_WITH_INFO(s > 0, "computeArenaPoolWindows: slot sizes must be positive");
            perSlot[pgIdx] += s;
        }
    }
    auto minSlotsOf = [&](PoolGroupIndex pgIdx) { return arenaMinSlotsOf(minSlots, pgIdx); };
    auto floorBytesOf = [&](PoolGroupIndex pgIdx) { return multiPoolArenaFloorBytes(perSlot[pgIdx], minSlots, pgIdx); };

    // 1. Byte share per group, pinning groups below their floor as computeArenaWindows does.
    TypedVec<PoolGroupIndex, double> share(numPg, 0.0);
    TypedVec<PoolGroupIndex, std::uint8_t> pinned(numPg, 0);
    double budget = static_cast<double>(arenaBytes);
    while (true)
    {
        double ratioSum = 0.0;
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            if (!pinned[pgIdx])
                ratioSum += static_cast<double>(ratioList[pgIdx]);
        }
        if (ratioSum == 0.0)
            break;
        bool newlyPinned = false;
        double pinnedBytes = 0.0;
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            if (pinned[pgIdx])
                continue;
            share[pgIdx] = budget * static_cast<double>(ratioList[pgIdx]) / ratioSum;
            double const floorBytes = floorBytesOf(pgIdx);
            if (share[pgIdx] < floorBytes)
            {
                share[pgIdx] = floorBytes;
                pinned[pgIdx] = 1;
                pinnedBytes += floorBytes;
                newlyPinned = true;
            }
        }
        budget -= pinnedBytes;
        if (budget < 0.0)
        {
            throw std::invalid_argument("GPU arena of " + std::to_string(arenaBytes)
                + " bytes is too small for the pool groups' min_slots constraints");
        }
        if (!newlyPinned)
            break;
    }

    // 2. Pools one after another; each takes its group's share in proportion to its slot size.
    double begin = 0.0;
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        auto const& sizes = slotSizes[pgIdx];
        TypedVec<PoolIndex, SlotId> first(sizes.size(), SlotId{0});
        SlotCount count = std::numeric_limits<SlotCount>::max();
        for (PoolIndex poolIdx{0}; poolIdx < sizes.size(); ++poolIdx)
        {
            double const s = static_cast<double>(sizes[poolIdx]);
            double const end = std::min(
                begin + share[pgIdx] * s / static_cast<double>(perSlot[pgIdx]), static_cast<double>(arenaBytes));
            first[poolIdx] = SlotId{static_cast<SlotCount>(std::ceil(begin / s))};
            auto const last = static_cast<SlotCount>(std::floor(end / s));
            count = std::min(count, std::max(SlotCount{0}, last - first[poolIdx].value()));
            begin = end;
        }
        if (count < minSlotsOf(pgIdx))
        {
            throw std::invalid_argument("GPU arena of " + std::to_string(arenaBytes) + " bytes leaves pool group "
                + std::to_string(pgIdx.value()) + " " + std::to_string(count) + " slots, below its minimum of "
                + std::to_string(minSlotsOf(pgIdx)));
        }
        for (PoolIndex poolIdx{0}; poolIdx < sizes.size(); ++poolIdx)
            result[pgIdx].push_back(SlotWindow{first[poolIdx], first[poolIdx] + count});
    }
    return result;
}

SlotAllocator::Growth ArenaGpuCacheLevelStorage::growthFor(PoolGroupIndex pgIdx, PoolGroupIndex numPoolGroups) noexcept
{
    // The last group's only moving edge is its begin; every other group's end can move.
    bool const isLast = numPoolGroups > PoolGroupIndex{1} && pgIdx == numPoolGroups - 1;
    return isLast ? SlotAllocator::Growth::kDescending : SlotAllocator::Growth::kAscending;
}

TypedVec<PoolGroupIndex, SlotWindow> ArenaGpuCacheLevelStorage::computeArenaWindows(size_t arenaBytes,
    TypedVec<PoolGroupIndex, size_t> const& slotSizes, TypedVec<PoolGroupIndex, float> const& ratioList,
    TypedVec<PoolGroupIndex, SlotCount> const& minSlots)
{
    PoolGroupIndex const numPg = slotSizes.size();
    TLLM_CHECK_WITH_INFO(numPg > PoolGroupIndex{0} && ratioList.size() == numPg && minSlots.size() == numPg,
        "computeArenaWindows: slot sizes, ratios and min slots must have one entry per pool group");
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        TLLM_CHECK_WITH_INFO(slotSizes[pgIdx] > 0 && ratioList[pgIdx] > 0.f,
            "computeArenaWindows: slot sizes and ratios must be positive");
    }
    auto minSlotsOf = [&](PoolGroupIndex pgIdx) { return arenaMinSlotsOf(minSlots, pgIdx); };
    auto floorBytesOf = [&](PoolGroupIndex pgIdx) { return singlePoolArenaFloorBytes(slotSizes, minSlots, pgIdx); };

    // 1. Byte share per group. A group whose share would not hold its minimum is pinned to its floor
    //    and the rest is shared out again, as in ratioToSlotCountList.
    TypedVec<PoolGroupIndex, double> share(numPg, 0.0);
    TypedVec<PoolGroupIndex, std::uint8_t> pinned(numPg, 0); // not bool: TypedVec wraps std::vector
    double budget = static_cast<double>(arenaBytes);
    while (true)
    {
        double ratioSum = 0.0;
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            if (!pinned[pgIdx])
                ratioSum += static_cast<double>(ratioList[pgIdx]);
        }
        if (ratioSum == 0.0)
            break; // every group is pinned
        bool newlyPinned = false;
        double pinnedBytes = 0.0;
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            if (pinned[pgIdx])
                continue;
            share[pgIdx] = budget * static_cast<double>(ratioList[pgIdx]) / ratioSum;
            double const floorBytes = floorBytesOf(pgIdx);
            if (share[pgIdx] < floorBytes)
            {
                share[pgIdx] = floorBytes;
                pinned[pgIdx] = 1;
                pinnedBytes += floorBytes;
                newlyPinned = true;
            }
        }
        budget -= pinnedBytes;
        if (budget < 0.0)
        {
            throw std::invalid_argument("GPU arena of " + std::to_string(arenaBytes)
                + " bytes is too small for the pool groups' min_slots constraints");
        }
        if (!newlyPinned)
            break;
    }

    // 2. Boundaries between neighbours, snapped to whole blocks of the larger neighbour.
    TypedVec<PoolGroupIndex, size_t> begins(numPg, 0);
    double cumulative = 0.0;
    for (PoolGroupIndex pgIdx{1}; pgIdx < numPg; ++pgIdx)
    {
        cumulative += share[pgIdx - 1];
        size_t const grid = std::max(slotSizes[pgIdx - 1], slotSizes[pgIdx]);
        auto const snapped = static_cast<size_t>(std::llround(cumulative / static_cast<double>(grid))) * grid;
        begins[pgIdx] = std::clamp(snapped, begins[pgIdx - 1], arenaBytes);
    }

    // 3. Each group takes the whole blocks between its boundaries.
    TypedVec<PoolGroupIndex, SlotWindow> windows(numPg);
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        size_t const slotSize = slotSizes[pgIdx];
        size_t const endBytes = pgIdx + 1 < numPg ? begins[pgIdx + 1] : arenaBytes;
        SlotId const begin{slotCountValueFromSize(divUp(begins[pgIdx], slotSize))};
        SlotId const end{std::max(begin.value(), slotCountValueFromSize(endBytes / slotSize))};
        windows[pgIdx] = SlotWindow{begin, end};
        if (windows[pgIdx].size() < minSlotsOf(pgIdx))
        {
            throw std::invalid_argument("GPU arena of " + std::to_string(arenaBytes) + " bytes leaves pool group "
                + std::to_string(pgIdx.value()) + " " + std::to_string(windows[pgIdx].size())
                + " slots, below its minimum of " + std::to_string(minSlotsOf(pgIdx)));
        }
    }
    return windows;
}

// ---------------------------------------------------------------------------
// HostCacheLevelStorage
// ---------------------------------------------------------------------------

HostCacheLevelStorage::HostCacheLevelStorage(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
    TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, std::optional<size_t> maxQuota,
    HostMemBackingOptions const& options)
    : mOptions(options)
    // Resolved once here so the bound the pools reserve against is the same one
    // a later resize is checked against. Quotas are quantized to the commit
    // unit before they are compared, so the bound is quantized the same way: a
    // bound that sat between two multiples would reject the very quota the
    // pools had already reserved for.
    , mMaxQuota(roundUp(maxQuota.value_or(hostTotalMemory()), hostMemSizeGranularity()))
{
    TLLM_CHECK_WITH_INFO(slotCountList.size() == slotDescList.size(),
        "HostCacheLevelStorage: slotCountList and slotDescList must have the same length");
    for (PoolGroupIndex pgIdx{0}; pgIdx < slotDescList.size(); ++pgIdx)
    {
        mPoolGroups.push_back(std::make_unique<HostPoolGroup>(
            slotCountList[pgIdx], slotDescList[pgIdx].slotSizeList(), mMaxQuota, mOptions));
    }
}

// ---------------------------------------------------------------------------
// ArenaHostCacheLevelStorage
// ---------------------------------------------------------------------------

ArenaHostCacheLevelStorage::ArenaHostCacheLevelStorage(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
    size_t arenaBytes, size_t unitBytes, TypedVec<PoolGroupIndex, float> const& ratioList,
    TypedVec<PoolGroupIndex, SlotCount> const& minSlots, HostMemBackingOptions const& options)
    : mArenaBytes(arenaBytes)
    // Committed in full now, in the background like a host pool; never resized.
    , mArena(arenaBytes, arenaBytes, HostMemBackingOptions{unitBytes, options.allowRemoteNumaFallback},
          /*waitForFill=*/false)
{
    TLLM_CHECK_WITH_INFO(arenaBytes > 0 && unitBytes > 0 && arenaBytes % unitBytes == 0,
        "Host arena size %zu must be a positive multiple of %zu", arenaBytes, unitBytes);
    TypedVec<PoolGroupIndex, size_t> sizes;
    for (auto const& slotDesc : slotDescList)
    {
        auto const sizeList = slotDesc.slotSizeList();
        TLLM_CHECK_WITH_INFO(sizeList.size() == PoolIndex{1}, "A host arena holds groups of one pool");
        sizes.push_back(sizeList[PoolIndex{0}]);
    }
    auto const windows = ArenaGpuCacheLevelStorage::computeArenaWindows(arenaBytes, sizes, ratioList, minSlots);
    for (PoolGroupIndex pgIdx{0}; pgIdx < slotDescList.size(); ++pgIdx)
    {
        mPoolGroups.push_back(std::make_unique<HostPoolGroup>(windows[pgIdx],
            ArenaGpuCacheLevelStorage::growthFor(pgIdx, slotDescList.size()), sizes[pgIdx], mArena, unitBytes));
    }
    addHostCopySplitRange(mArena.address(), arenaBytes, unitBytes);
    mSplitRangeAdded = true;
}

ArenaHostCacheLevelStorage::~ArenaHostCacheLevelStorage()
{
    KVCM2_POISON_ON_EXCEPT([this]() { destroy(); });
}

void ArenaHostCacheLevelStorage::destroy()
{
    CacheLevelStorage::destroy();
    if (mSplitRangeAdded)
    {
        removeHostCopySplitRange(mArena.address());
        mSplitRangeAdded = false;
    }
    mArena.destroy();
}

TypedVec<PoolGroupIndex, SlotWindow> ArenaHostCacheLevelStorage::windows() const
{
    TypedVec<PoolGroupIndex, SlotWindow> result;
    result.reserve(mPoolGroups.size());
    for (auto const& pg : mPoolGroups)
        result.push_back(pg->slotAllocator().window());
    return result;
}

TypedVec<PoolGroupIndex, SlotWindow> ArenaHostCacheLevelStorage::computeWindows(
    TypedVec<PoolGroupIndex, float> const& ratioList, TypedVec<PoolGroupIndex, SlotCount> const& minSlots) const
{
    TypedVec<PoolGroupIndex, size_t> sizes;
    for (auto const& pg : mPoolGroups)
        sizes.push_back(pg->slotSize()[PoolIndex{0}]);
    return ArenaGpuCacheLevelStorage::computeArenaWindows(mArenaBytes, sizes, ratioList, minSlots);
}

size_t ArenaHostCacheLevelStorage::arenaUnitBytes(size_t tierUnitBytes) noexcept
{
    // 1 GiB: a 100 GiB arena takes 100 registrations, and a 44 MB page straddles a unit with odds of 4%. Host tier
    // units are powers of two up to 32 MiB, so this is a multiple of any of them.
    constexpr size_t kArenaUnit = 1ULL << 30;
    // TLLM_KV_CACHE_MANAGER_V2_HOST_ARENA_UNIT_BYTES (tests): a small unit makes many pages straddle one. Rounded to
    // the host memory alignment.
    if (char const* value = std::getenv("TLLM_KV_CACHE_MANAGER_V2_HOST_ARENA_UNIT_BYTES");
        value != nullptr && value[0] != '\0')
    {
        size_t const unit = std::strtoull(value, nullptr, 10);
        return std::max(roundUp(unit, hostMemSizeGranularity()), hostMemSizeGranularity());
    }
    return std::max(tierUnitBytes, kArenaUnit);
}

// ---------------------------------------------------------------------------
// DiskCacheLevelStorage
// ---------------------------------------------------------------------------

DiskCacheLevelStorage::DiskCacheLevelStorage(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
    TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, std::string directory)
    : mDirectory(std::move(directory))
{
    TLLM_CHECK_WITH_INFO(slotCountList.size() == slotDescList.size(),
        "DiskCacheLevelStorage: slotCountList and slotDescList must have the same length");
    for (PoolGroupIndex pgIdx{0}; pgIdx < slotDescList.size(); ++pgIdx)
    {
        mPoolGroups.push_back(
            std::make_unique<DiskPoolGroup>(slotCountList[pgIdx], slotDescList[pgIdx].slotSizeList(), mDirectory));
    }
}

// ---------------------------------------------------------------------------
// RemoteCacheLevelStorage
// ---------------------------------------------------------------------------

RemoteCacheLevelStorage::RemoteCacheLevelStorage(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
    TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, SharedPtr<RemoteMemClient> client)
    : mClient(std::move(client))
{
    TLLM_CHECK(mClient != nullptr);
    TLLM_CHECK_WITH_INFO(slotCountList.size() == slotDescList.size(),
        "RemoteCacheLevelStorage: slotCountList and slotDescList must have the same length");
    for (PoolGroupIndex pgIdx{0}; pgIdx < slotDescList.size(); ++pgIdx)
    {
        mPoolGroups.push_back(
            std::make_unique<RemotePoolGroup>(slotCountList[pgIdx], slotDescList[pgIdx].slotSizeList(), mClient));
    }
}

RemoteRange& RemoteCacheLevelStorage::remoteRange(PoolGroupIndex pgIdx, PoolIndex poolIdx) const
{
    return static_cast<RemotePoolGroup const&>(*mPoolGroups.at(pgIdx)).remoteRange(poolIdx);
}

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------

std::unique_ptr<CacheLevelStorage> createCacheLevelStorage(CacheTierConfig const& tierCfg,
    TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList, TypedVec<PoolGroupIndex, SlotCount> const& slotCountList,
    PooledPhysMemAllocator* gpuPhysMemAllocator, HostMemBackingOptions const& options,
    std::optional<size_t> sparseReservation, SharedPtr<RemoteMemClient> remoteClient)
{
    TLLM_CHECK((cacheTierOf(tierCfg) == CacheTier::GPU_MEM) == (gpuPhysMemAllocator != nullptr));
    return std::visit(
        [&](auto const& cfg) -> std::unique_ptr<CacheLevelStorage>
        {
            using T = std::decay_t<decltype(cfg)>;
            if constexpr (std::is_same_v<T, GpuCacheTierConfig>)
            {
                return std::make_unique<GpuCacheLevelStorage>(
                    slotDescList, slotCountList, *gpuPhysMemAllocator, options, sparseReservation);
            }
            else if constexpr (std::is_same_v<T, HostCacheTierConfig>)
            {
                return std::make_unique<HostCacheLevelStorage>(slotDescList, slotCountList, cfg.maxQuota, options);
            }
            else if constexpr (std::is_same_v<T, DiskCacheTierConfig>)
            {
                return std::make_unique<DiskCacheLevelStorage>(slotDescList, slotCountList, cfg.path);
            }
            else
            {
                static_assert(std::is_same_v<T, RemoteCacheTierConfig>);
                TLLM_CHECK_WITH_INFO(remoteClient != nullptr && remoteClient->directory() == cfg.path,
                    "A remote cache level needs the client of its rendezvous directory");
                return std::make_unique<RemoteCacheLevelStorage>(slotDescList, slotCountList, std::move(remoteClient));
            }
        },
        tierCfg);
}

// ---------------------------------------------------------------------------
// CacheLevelStorage helper: grainsToSlots
// Distribute grains among pools within a pool group.
// Returns {num_slots, grains_consumed}.
// Mirrors Python CacheLevelStorage._grains_to_slots.
// ---------------------------------------------------------------------------

std::pair<SlotCount, size_t> CacheLevelStorage::grainsToSlots(size_t pgGrains,
    TypedVec<PoolIndex, size_t> const& slotSizeList, std::vector<PoolIndex> const& which, size_t granularity)
{
    TLLM_CHECK_WITH_INFO(granularity > 0, "Cache storage granularity must be positive");
    // With nothing to divide the grains between there is no slot count to find, and the
    // search below would run past SlotCount's range looking for one.
    TLLM_CHECK_WITH_INFO(!which.empty(), "grainsToSlots needs at least one pool to size against");
    // Indexed by real pool index; entries outside `which` stay zero and are never read.
    TypedVec<PoolIndex, size_t> minPoolGrains(slotSizeList.size(), 0);
    size_t minTotal = 0;
    for (PoolIndex poolIdx : which)
    {
        TLLM_CHECK_WITH_INFO(slotSizeList[poolIdx] > 0, "Cache slot size must be positive");
        minPoolGrains[poolIdx] = divUp(slotSizeList[poolIdx], granularity);
        minTotal += minPoolGrains[poolIdx];
    }
    if (pgGrains < minTotal)
        return {0, 0};

    SlotCount numSlots{std::numeric_limits<SlotCount>::max()};
    size_t remainingPgGrains = pgGrains;

    // Sort the named pools by slot size ascending. Ties may fall either way: every term
    // below is a function of the sizes alone.
    std::vector<PoolIndex> poolOrder = which;
    std::sort(poolOrder.begin(), poolOrder.end(),
        [&](PoolIndex a, PoolIndex b) { return slotSizeList[a] < slotSizeList[b]; });

    for (size_t j = 0; j < poolOrder.size(); ++j)
    {
        PoolIndex const poolIdx = poolOrder[j];
        size_t slotSz = slotSizeList[poolIdx];
        size_t poolSzSum = 0;
        for (size_t k = j; k < poolOrder.size(); ++k)
            poolSzSum += slotSizeList[poolOrder[k]];
        double poolFrac = (poolSzSum > 0) ? static_cast<double>(slotSz) / static_cast<double>(poolSzSum) : 1.0;
        size_t roundedGrains = static_cast<size_t>(std::nearbyint(static_cast<double>(remainingPgGrains) * poolFrac));
        size_t poolGrains = std::max(minPoolGrains[poolIdx], roundedGrains);
        SlotCount const poolSlots = slotCountValueFromSize(poolGrains * granularity / slotSz);
        numSlots = std::min(numSlots, poolSlots);
        TLLM_CHECK_DEBUG(poolGrains <= remainingPgGrains);
        remainingPgGrains -= poolGrains;
    }
    TLLM_CHECK_DEBUG(remainingPgGrains == 0);
    TLLM_CHECK_DEBUG(numSlots > 0);

    auto slotsToGrains = [&](SlotCount slots) { return grainsForSlots(slots, slotSizeList, which, granularity); };
    SlotCount lo = numSlots;
    SlotCount step = 1;
    SlotCount hi = lo + step;
    while (slotsToGrains(hi) <= pgGrains)
    {
        lo = hi;
        step *= 2;
        hi = lo + step;
    }
    while (lo + 1 < hi)
    {
        SlotCount const mid = lo + ((hi - lo) / 2);
        if (slotsToGrains(mid) <= pgGrains)
        {
            lo = mid;
        }
        else
        {
            hi = mid;
        }
    }
    size_t const used = slotsToGrains(lo);
    TLLM_CHECK_DEBUG(used <= pgGrains);
    TLLM_CHECK_DEBUG(slotsToGrains(lo + 1) > pgGrains);
    return {lo, used};
}

// ---------------------------------------------------------------------------
// CacheLevelStorage helper: grainsForSlots
// Compute minimum grains needed for numSlots in a pool group.
// Mirrors Python CacheLevelStorage._grains_for_slots.
// ---------------------------------------------------------------------------

size_t CacheLevelStorage::grainsForSlots(SlotCount numSlots, TypedVec<PoolIndex, size_t> const& slotSizeList,
    std::vector<PoolIndex> const& which, size_t granularity)
{
    size_t total = 0;
    for (PoolIndex poolIdx : which)
        total += divUp(slotCountToSizeT(numSlots) * slotSizeList[poolIdx], granularity);
    return total;
}

// ---------------------------------------------------------------------------
// CacheLevelStorage::ratioToSlotCountList (static)
// Mirrors Python CacheLevelStorage.ratio_to_slot_count_list.
// ---------------------------------------------------------------------------

TypedVec<PoolGroupIndex, std::vector<PoolIndex>> CacheLevelStorage::poolsPaidByQuota(
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
    std::optional<SecondaryPoolBudget> const& secondBudget)
{
    TypedVec<PoolGroupIndex, std::vector<PoolIndex>> ret;
    ret.reserve(slotSizeLists.size());
    for (PoolGroupIndex pgIdx{0}; pgIdx < slotSizeLists.size(); ++pgIdx)
    {
        auto const numPools = slotSizeLists[pgIdx].size();
        TypedVec<PoolIndex, bool> taken(numPools, false);
        if (secondBudget.has_value())
        {
            for (PoolIndex poolIdx : secondBudget->pools[pgIdx])
            {
                TLLM_CHECK_WITH_INFO(poolIdx < numPools,
                    "A second budget names pool %d of group %d, which has only %d pools", poolIdx.value(),
                    pgIdx.value(), numPools.value());
                // Naming a pool twice would charge it twice and leave the quota paying for
                // one fewer than it thinks.
                TLLM_CHECK_WITH_INFO(
                    !taken[poolIdx], "A second budget names pool %d of group %d twice", poolIdx.value(), pgIdx.value());
                taken[poolIdx] = true;
            }
        }
        std::vector<PoolIndex> paid;
        paid.reserve(toSizeT(numPools));
        for (PoolIndex poolIdx{0}; poolIdx < numPools; ++poolIdx)
        {
            if (!taken[poolIdx])
            {
                paid.push_back(poolIdx);
            }
        }
        ret.push_back(std::move(paid));
    }
    return ret;
}

namespace
{

//! Bytes one pool group holds at `slots`, each pool rounded to its own grain. This is the
//! quantity the pool ratio speaks in: what the group actually occupies, device and host
//! together.
size_t allBytesForSlots(
    TypedVec<PoolIndex, size_t> const& sizes, TypedVec<PoolIndex, size_t> const& grains, SlotCount slots)
{
    auto const n = slotCountToSizeT(slots);
    size_t total = 0;
    for (PoolIndex poolIdx{0}; poolIdx < sizes.size(); ++poolIdx)
    {
        total += roundUp(n * sizes[poolIdx], grains[poolIdx]);
    }
    return total;
}

//! Steps a group may take to correct itself before only a budget may carry it further.
constexpr int kSelfCorrectionLimit = 8;

//! Two levels within this of each other are the same level. Paired with the float32 ratio:
//! the band sits four orders of magnitude above double's own noise, so no comparison below
//! needs exact arithmetic.
constexpr double kRatioEps = 1.0 / 16777216.0;

//! The largest rung at or below `budget` bytes, which is free-run closed by construction.
//!
//! Bracketed, not galloped: `A(n) >= n * S` with `S` the summed slot size, so no count above
//! `budget / S` can fit and bisection has an upper end without searching for one.
SlotCount rungAtOrBelow(
    TypedVec<PoolIndex, size_t> const& sizes, TypedVec<PoolIndex, size_t> const& grains, size_t budget)
{
    size_t sumSizes = 0;
    for (PoolIndex poolIdx{0}; poolIdx < sizes.size(); ++poolIdx)
    {
        sumSizes += sizes[poolIdx];
    }
    TLLM_CHECK_WITH_INFO(sumSizes > 0, "A pool group must have a positive slot size");
    SlotCount lo{0};
    auto hi = slotCountValueFromSize(budget / sumSizes + 1);
    if (allBytesForSlots(sizes, grains, hi) <= budget)
    {
        return hi;
    }
    while (lo + 1 < hi)
    {
        SlotCount const mid = lo + ((hi - lo) / 2);
        if (allBytesForSlots(sizes, grains, mid) <= budget)
        {
            lo = mid;
        }
        else
        {
            hi = mid;
        }
    }
    return lo;
}

//! The most slots the grains already bought for `slots` will hold, in every pool at once.
//!
//! The counterpart of PoolGroupBase::getNumSlotsFromPools, and what makes a count
//! self-consistent: growing to it costs nothing in any medium, so it never disturbs a
//! budget.
//!
//! Every pool is in view, including ones the second budget pays for. While that budget is
//! still paying for a pool its grains are as real a cost as the quota's, so a run that held
//! one of the two fixed while the other moved would not be free.
SlotCount freeRun(TypedVec<PoolIndex, size_t> const& sizes, TypedVec<PoolIndex, size_t> const& grains, SlotCount slots)
{
    auto const n = slotCountToSizeT(slots);
    SlotCount best{std::numeric_limits<SlotCount>::max()};
    for (PoolIndex poolIdx{0}; poolIdx < sizes.size(); ++poolIdx)
    {
        auto const g = grains[poolIdx];
        auto const sz = sizes[poolIdx];
        best = std::min(best, slotCountValueFromSize(divUp(n * sz, g) * g / sz));
    }
    return best;
}

//! The most slots the grains the quota has already been charged for will hold.
//!
//! The same run over the pools the quota pays for. Once the second budget's level has
//! apportioned all of it, what is left over buys its pools at no cost anyone is accounting
//! for, so those pools no longer belong in a free run: leaving them in pins the count to
//! the bottom of the range over which the quota's own cost is flat, at a position fixed by
//! their width -- the one thing the quota does not measure -- while every slot up to the
//! top of that range is already bought and sits unused.
SlotCount freeRunOnQuota(
    TypedVec<PoolIndex, size_t> const& sizes, std::vector<PoolIndex> const& paid, size_t granularity, SlotCount slots)
{
    auto const n = slotCountToSizeT(slots);
    SlotCount best{std::numeric_limits<SlotCount>::max()};
    for (PoolIndex poolIdx : paid)
    {
        auto const sz = sizes[poolIdx];
        best = std::min(best, slotCountValueFromSize(divUp(n * sz, granularity) * granularity / sz));
    }
    return best;
}

} // namespace

TypedVec<PoolGroupIndex, SlotCount> CacheLevelStorage::ratioToSlotCountList(size_t quota,
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
    TypedVec<PoolGroupIndex, float> const& ratioList, size_t granularity,
    TypedVec<PoolGroupIndex, SlotCount> const& minSlots, std::optional<SecondaryPoolBudget> const& secondBudget,
    FixedSlotCounts const& fixedSlots)
{
    PoolGroupIndex const numPg = slotSizeLists.size();
    TLLM_CHECK_DEBUG(ratioList.size() == numPg);
    TLLM_CHECK_WITH_INFO(granularity > 0, "Cache storage granularity must be positive");
    TLLM_CHECK_WITH_INFO(fixedSlots.empty() || fixedSlots.size() == numPg,
        "ratioToSlotCountList: fixed slot counts must be empty or cover every pool group");

    if (std::ranges::any_of(fixedSlots, [](auto const& fixed) { return fixed.has_value(); }))
    {
        // Fixed groups take their exact slot count out of both budgets before anything is
        // shared; the elastic groups then divide what is left among themselves.
        auto const paid = poolsPaidByQuota(slotSizeLists, secondBudget);
        TypedVec<PoolGroupIndex, SlotCount> slotCntList(numPg, 0);
        size_t fixedQuotaBytes = 0;
        size_t fixedSecondBytes = 0;
        std::vector<PoolGroupIndex> elasticPgs;
        TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> elasticSizes;
        TypedVec<PoolGroupIndex, float> elasticRatios;
        TypedVec<PoolGroupIndex, SlotCount> elasticMinSlots;
        TypedVec<PoolGroupIndex, std::vector<PoolIndex>> elasticSecondPools;
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            if (auto const fixed = fixedSlots[pgIdx])
            {
                slotCntList[pgIdx] = *fixed;
                fixedQuotaBytes += grainsForSlots(*fixed, slotSizeLists[pgIdx], paid[pgIdx], granularity) * granularity;
                if (secondBudget.has_value())
                {
                    fixedSecondBytes += grainsForSlots(*fixed, slotSizeLists[pgIdx], secondBudget->pools[pgIdx],
                                            secondBudget->granularity)
                        * secondBudget->granularity;
                }
                continue;
            }
            elasticPgs.push_back(pgIdx);
            elasticSizes.push_back(slotSizeLists[pgIdx]);
            elasticRatios.push_back(ratioList[pgIdx]);
            elasticMinSlots.push_back(minSlots[pgIdx]);
            elasticSecondPools.push_back(
                secondBudget.has_value() ? secondBudget->pools[pgIdx] : std::vector<PoolIndex>{});
        }
        TLLM_CHECK_WITH_INFO(fixedQuotaBytes <= quota, "Insufficient quota for fixed-capacity pool groups");
        std::optional<SecondaryPoolBudget> elasticSecond;
        if (std::ranges::any_of(elasticSecondPools, [](auto const& pools) { return !pools.empty(); }))
        {
            elasticSecond = SecondaryPoolBudget{};
            elasticSecond->granularity = secondBudget->granularity;
            elasticSecond->pools = std::move(elasticSecondPools);
            if (secondBudget->quota.has_value())
            {
                TLLM_CHECK_WITH_INFO(fixedSecondBytes <= *secondBudget->quota,
                    "Insufficient second memory budget for fixed-capacity pool groups");
                elasticSecond->quota = *secondBudget->quota - fixedSecondBytes;
            }
        }
        if (!elasticPgs.empty())
        {
            auto const elastic = ratioToSlotCountList(
                quota - fixedQuotaBytes, elasticSizes, elasticRatios, granularity, elasticMinSlots, elasticSecond);
            for (size_t i = 0; i < elasticPgs.size(); ++i)
            {
                slotCntList[elasticPgs[i]] = elastic[PoolGroupIndex{static_cast<int>(i)}];
            }
        }
        return slotCntList;
    }

    bool const hasSecond = secondBudget.has_value();
    bool const bounded = hasSecond && secondBudget->quota.has_value();
    size_t const grain2 = hasSecond ? secondBudget->granularity : granularity;
    TLLM_CHECK_WITH_INFO(!hasSecond || grain2 > 0, "A second budget needs a positive granularity");

    auto const pools = poolsPaidByQuota(slotSizeLists, secondBudget);
    static std::vector<PoolIndex> const kNoPools;
    auto secondPools = [&](PoolGroupIndex pgIdx) -> std::vector<PoolIndex> const&
    { return hasSecond ? secondBudget->pools[pgIdx] : kNoPools; };

    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        TLLM_CHECK_WITH_INFO(ratioList[pgIdx] > 0.f, "ratioToSlotCountList: all ratios must be positive");
        TLLM_CHECK_WITH_INFO(!pools[pgIdx].empty(),
            "ratioToSlotCountList: pool group %d has no pool the primary quota pays for", pgIdx.value());
    }

    // One grain per pool, settled once: a pool's grain follows its medium, so the budget a
    // pool belongs to decides only which total it lands in, never how it rounds.
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> grains;
    grains.reserve(numPg);
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        TypedVec<PoolIndex, size_t> pgGrains(slotSizeLists[pgIdx].size(), granularity);
        for (PoolIndex poolIdx : secondPools(pgIdx))
        {
            pgGrains[poolIdx] = grain2;
        }
        grains.push_back(std::move(pgGrains));
    }

    auto quotaGrains = [&](PoolGroupIndex pgIdx, SlotCount slots)
    { return grainsForSlots(slots, slotSizeLists[pgIdx], pools[pgIdx], granularity); };
    auto secondGrains = [&](PoolGroupIndex pgIdx, SlotCount slots)
    { return grainsForSlots(slots, slotSizeLists[pgIdx], secondPools(pgIdx), grain2); };
    auto allBytes = [&](PoolGroupIndex pgIdx, SlotCount slots)
    { return allBytesForSlots(slotSizeLists[pgIdx], grains[pgIdx], slots); };

    size_t const budgetGrains = quota / granularity;
    size_t const budget2Grains = bounded ? *secondBudget->quota / grain2 : 0;

    // The floors are not negotiable, so they come off the top before anything is shared.
    // Snapping each to its free run costs no grain in any medium, and starting there is what
    // makes "never decrease" enough to keep them.
    TypedVec<PoolGroupIndex, SlotCount> slotCntList(numPg, 0);
    size_t floorQuota = 0;
    size_t floorSecond = 0;
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        slotCntList[pgIdx] = freeRun(slotSizeLists[pgIdx], grains[pgIdx], std::max(minSlots[pgIdx], SlotCount{0}));
        floorQuota += quotaGrains(pgIdx, slotCntList[pgIdx]);
        floorSecond += secondGrains(pgIdx, slotCntList[pgIdx]);
    }
    if (bounded)
    {
        TLLM_CHECK_WITH_INFO(floorSecond <= budget2Grains,
            "Second memory budget of %zu bytes cannot hold the %zu the batches in `constraints` need. Raise the "
            "budget or lower the constraints.",
            *secondBudget->quota, floorSecond * grain2);
    }
    TLLM_CHECK_WITH_INFO(floorQuota <= budgetGrains, "Insufficient quota to satisfy min_slots constraints");

    size_t remainingQuota = budgetGrains - floorQuota;
    size_t remainingSecond = bounded ? budget2Grains - floorSecond : 0;

    // The floors are where every rule below starts, and none of them may fall back to it.
    TypedVec<PoolGroupIndex, SlotCount> const floorSlots = slotCntList;

    // Normalised once, order-independently: a float sum that depended on the order of the
    // pool groups would carry that order into every comparison below, and the tie band
    // magnifies a last-ulp difference into a different answer.
    TypedVec<PoolGroupIndex, double> ratio(numPg, 0.0);
    {
        std::vector<double> values;
        values.reserve(toSizeT(numPg));
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            values.push_back(static_cast<double>(ratioList[pgIdx]));
        }
        std::sort(values.begin(), values.end());
        long double total = 0.0L;
        for (double v : values)
        {
            total += v;
        }
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            ratio[pgIdx] = static_cast<double>(static_cast<long double>(ratioList[pgIdx]) / total);
        }
    }

    // A level is a byte count: the all-bytes total a group of ratio 1 would be entitled to.
    // Because a group's occupied bytes and its two grain costs are the same quantity in
    // different units, this one scalar drives both budgets.
    auto nearestRung = [&](PoolGroupIndex pgIdx, size_t level)
    {
        double const target = static_cast<double>(level) * ratio[pgIdx];
        SlotCount const nLo = rungAtOrBelow(slotSizeLists[pgIdx], grains[pgIdx], static_cast<size_t>(target));
        if (nLo < floorSlots[pgIdx])
        {
            return floorSlots[pgIdx];
        }
        SlotCount const nHi = freeRun(slotSizeLists[pgIdx], grains[pgIdx], nLo + 1);
        // Of the two rungs bracketing the target take the nearer; an exact midpoint stays low.
        return 2.0 * target > static_cast<double>(allBytes(pgIdx, nLo) + allBytes(pgIdx, nHi)) ? nHi : nLo;
    };

    // Largest level whose spend fits, and whether the search ran out of headroom without
    // the spend ever exceeding the residue -- which is how "this budget cannot bind" is
    // reported. `spend` must be non-decreasing, which `nearestRung` is.
    auto highestLevelFitting = [](auto&& spend, size_t residue)
    {
        if (spend(size_t{0}) > residue)
        {
            return std::pair<size_t, bool>{0, false};
        }
        size_t lo = 0;
        size_t hi = 1;
        bool exceeded = false;
        for (int i = 0; i < 64; ++i)
        {
            if (spend(hi) > residue)
            {
                exceeded = true;
                break;
            }
            lo = hi;
            if (hi > std::numeric_limits<size_t>::max() / 2)
            {
                break;
            }
            hi *= 2;
        }
        if (!exceeded)
        {
            return std::pair<size_t, bool>{hi, true};
        }
        while (lo + 1 < hi)
        {
            size_t const mid = lo + ((hi - lo) / 2);
            if (spend(mid) <= residue)
            {
                lo = mid;
            }
            else
            {
                hi = mid;
            }
        }
        return std::pair<size_t, bool>{lo, false};
    };

    // Among the levels paying for the same amount, the lowest. They differ only for a group
    // whose cost in that budget is flat over a range of counts -- a small dense pool beside
    // a large host-backed one -- and the extra level buys such a group nothing the budget
    // pays for, while pushing it off its target ratio.
    auto leastLevelReaching = [](auto&& spend, size_t target, size_t upper)
    {
        size_t lo = 0;
        size_t hi = upper;
        while (lo < hi)
        {
            size_t const mid = lo + ((hi - lo) / 2);
            if (spend(mid) >= target)
            {
                hi = mid;
            }
            else
            {
                lo = mid + 1;
            }
        }
        return lo;
    };

    TypedVec<PoolGroupIndex, bool> onSecond(numPg, false);
    bool anyOnSecond = false;
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        onSecond[pgIdx] = !secondPools(pgIdx).empty();
        anyOnSecond = anyOnSecond || onSecond[pgIdx];
    }

    // One level for the whole host-backed class: equal levels are what an equal ratio means,
    // so holding the class at one level is what keeps the ratio within it.
    size_t level2 = 0;
    bool hasLevel2 = false;
    bool saturated2 = true;
    if (bounded && anyOnSecond)
    {
        auto spendSecond = [&](size_t level)
        {
            size_t total = 0;
            for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
            {
                if (onSecond[pgIdx])
                {
                    total += secondGrains(pgIdx, nearestRung(pgIdx, level)) - secondGrains(pgIdx, floorSlots[pgIdx]);
                }
            }
            return total;
        };
        auto const found = highestLevelFitting(spendSecond, remainingSecond);
        level2 = found.first;
        saturated2 = found.second;
        hasLevel2 = true;
    }

    auto capped = [&](PoolGroupIndex pgIdx, size_t level)
    {
        if (hasLevel2 && onSecond[pgIdx] && level > level2)
        {
            level = level2;
        }
        return nearestRung(pgIdx, level);
    };

    auto spendPrimary = [&](size_t level)
    {
        size_t total = 0;
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            total += quotaGrains(pgIdx, capped(pgIdx, level)) - quotaGrains(pgIdx, floorSlots[pgIdx]);
        }
        return total;
    };

    auto const foundPrimary = highestLevelFitting(spendPrimary, remainingQuota);
    size_t level1 = foundPrimary.first;
    if (!foundPrimary.second)
    {
        level1 = leastLevelReaching(spendPrimary, spendPrimary(level1), level1);
    }

    // The secondary binds only where the primary would have carried the class higher.
    bool const secondaryBinds = hasLevel2 && !saturated2 && level1 > level2;

    auto levelFor
        = [&](PoolGroupIndex pgIdx) { return hasLevel2 && onSecond[pgIdx] && level1 > level2 ? level2 : level1; };

    // The rung at or below the level, not the nearer one: which groups round up is a
    // comparison between groups, and a per-group rounding settles it by whichever crossing
    // the ratio's last bits happen to put first. The promotions below compare the crossings
    // against each other instead, and so can see that two are tied.
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        double const target = static_cast<double>(levelFor(pgIdx)) * ratio[pgIdx];
        SlotCount want = rungAtOrBelow(slotSizeLists[pgIdx], grains[pgIdx], static_cast<size_t>(target));
        want = std::max(want, floorSlots[pgIdx]);
        remainingQuota -= quotaGrains(pgIdx, want) - quotaGrains(pgIdx, slotCntList[pgIdx]);
        if (bounded)
        {
            remainingSecond -= secondGrains(pgIdx, want) - secondGrains(pgIdx, slotCntList[pgIdx]);
        }
        slotCntList[pgIdx] = want;
    }

    // Finish the grains the quota has already been charged for -- see freeRunOnQuota. This
    // runs once the promotions have stopped, because leftover is what the two levels did
    // not apportion, and that is not known until they have stopped spending.
    std::vector<PoolGroupIndex> classA;
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        if (onSecond[pgIdx])
        {
            classA.push_back(pgIdx);
        }
    }

    // Summed order-independently, like the ratio normaliser above: a float sum that
    // depended on the order of the pool groups would carry that order into the level below.
    double classShare = 0.0;
    {
        std::vector<double> values;
        values.reserve(classA.size());
        for (PoolGroupIndex pgIdx : classA)
        {
            values.push_back(ratio[pgIdx]);
        }
        std::sort(values.begin(), values.end());
        long double total = 0.0L;
        for (double v : values)
        {
            total += v;
        }
        classShare = static_cast<double>(total);
    }

    TypedVec<PoolGroupIndex, SlotCount> tops(numPg, 0);
    auto closePaidGrains = [&]()
    {
        bool wanted = false;
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            tops[pgIdx] = freeRunOnQuota(slotSizeLists[pgIdx], pools[pgIdx], granularity, slotCntList[pgIdx]);
            // A group the second budget names no pool of is already at its top: its free run
            // is over the quota's pools alone.
            TLLM_CHECK_DEBUG(onSecond[pgIdx] || tops[pgIdx] == slotCntList[pgIdx]);
            wanted = wanted || tops[pgIdx] > slotCntList[pgIdx];
        }
        if (!wanted)
        {
            return false;
        }
        size_t need = 0;
        for (PoolGroupIndex pgIdx : classA)
        {
            need += secondGrains(pgIdx, tops[pgIdx]) - secondGrains(pgIdx, slotCntList[pgIdx]);
        }
        if (!bounded || need <= remainingSecond)
        {
            if (bounded)
            {
                remainingSecond -= need;
            }
            for (PoolGroupIndex pgIdx : classA)
            {
                slotCntList[pgIdx] = tops[pgIdx];
            }
            return true;
        }

        // More closures are wanted than the leftover can buy. One level for the whole
        // host-backed class, Webster rounded: the rule level2 divided the budget by,
        // applied to what it did not divide, so the ratio inside that class is what decides
        // where the leftover goes. A level is a function of the groups' own data, so which
        // of them it reaches cannot depend on the order they were passed in.
        auto closureTarget = [&](PoolGroupIndex pgIdx, size_t level)
        {
            double const share = static_cast<double>(level) * ratio[pgIdx] / classShare;
            SlotCount const nLo = rungAtOrBelow(slotSizeLists[pgIdx], grains[pgIdx], static_cast<size_t>(share));
            if (nLo >= tops[pgIdx])
            {
                return tops[pgIdx];
            }
            SlotCount const nHi = freeRun(slotSizeLists[pgIdx], grains[pgIdx], nLo + 1);
            SlotCount const want
                = 2.0 * share > static_cast<double>(allBytes(pgIdx, nLo) + allBytes(pgIdx, nHi)) ? nHi : nLo;
            return std::min(tops[pgIdx], std::max(slotCntList[pgIdx], want));
        };
        auto closureSpend = [&](size_t level)
        {
            size_t total = 0;
            for (PoolGroupIndex pgIdx : classA)
            {
                total += secondGrains(pgIdx, closureTarget(pgIdx, level)) - secondGrains(pgIdx, slotCntList[pgIdx]);
            }
            return total;
        };
        size_t const level3 = highestLevelFitting(closureSpend, remainingSecond).first;
        bool moved = false;
        for (PoolGroupIndex pgIdx : classA)
        {
            SlotCount const want = closureTarget(pgIdx, level3);
            if (want > slotCntList[pgIdx])
            {
                remainingSecond -= secondGrains(pgIdx, want) - secondGrains(pgIdx, slotCntList[pgIdx]);
                slotCntList[pgIdx] = want;
                moved = true;
            }
        }
        return moved;
    };

    // Each group's next step becomes the nearer of its two rungs at its own crossing level.
    // Taking the steps in ascending crossing order is rounding to the nearest rung done
    // across the groups rather than one at a time; carrying on past the level is what spends
    // the fraction of a step the level search had to leave behind.
    TypedVec<PoolGroupIndex, int> corrections(numPg, 0);

    //! Everything that distinguishes one pool group from another, in a fixed order.
    //!
    //! Two groups agreeing on all of it are interchangeable, so the index that settles them
    //! last picks between relabelings of one answer rather than between two answers.
    //! Anything that distinguishes two groups and is missing from here is a way for the
    //! answer to depend on the order they were passed in.
    //!
    //! What a slot costs each budget leads: of two groups equally entitled to a step, the
    //! one whose slots are cheaper leaves more of the residue for whoever comes next, which
    //! is the tie-break's first rule carried from one step to the whole ladder. The slot
    //! sizes cannot say this on their own -- two groups can hold the same sizes and differ
    //! in which of them the second budget pays for, and so in what a slot costs the quota.
    struct Identity
    {
        size_t quotaRate{0};
        size_t secondRate{0};
        std::vector<size_t> sizes;
        std::vector<size_t> secondPools;
        SlotCount floor{0};

        bool operator<(Identity const& other) const
        {
            return std::tie(quotaRate, secondRate, sizes, secondPools, floor)
                < std::tie(other.quotaRate, other.secondRate, other.sizes, other.secondPools, other.floor);
        }
    };

    TypedVec<PoolGroupIndex, Identity> identities;
    identities.reserve(numPg);
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        Identity ident;
        for (PoolIndex poolIdx : pools[pgIdx])
        {
            ident.quotaRate += slotSizeLists[pgIdx][poolIdx];
        }
        for (PoolIndex poolIdx : secondPools(pgIdx))
        {
            ident.secondRate += slotSizeLists[pgIdx][poolIdx];
            ident.secondPools.push_back(toSizeT(poolIdx));
        }
        std::sort(ident.secondPools.begin(), ident.secondPools.end());
        ident.sizes.reserve(toSizeT(slotSizeLists[pgIdx].size()));
        for (PoolIndex poolIdx{0}; poolIdx < slotSizeLists[pgIdx].size(); ++poolIdx)
        {
            ident.sizes.push_back(slotSizeLists[pgIdx][poolIdx]);
        }
        ident.floor = minSlots[pgIdx];
        identities.push_back(std::move(ident));
    }

    //! One step a group could take, and everything needed to choose between them.
    struct Candidate
    {
        double crossing;
        PoolGroupIndex pgIdx;
        SlotCount next;
        bool correcting;
        size_t d1;
        size_t d2;
    };

    // A cheaper step leaves more residue for whoever follows; at an equal level the larger
    // ratio is the more entitled; the group's identity is the last canonical discriminator
    // before the index.
    auto cheaperStep = [&](Candidate const& lhs, Candidate const& rhs)
    {
        if (lhs.d1 != rhs.d1)
        {
            return lhs.d1 < rhs.d1;
        }
        if (lhs.d2 != rhs.d2)
        {
            return lhs.d2 < rhs.d2;
        }
        if (ratio[lhs.pgIdx] != ratio[rhs.pgIdx])
        {
            return ratio[lhs.pgIdx] > ratio[rhs.pgIdx];
        }
        if (identities[lhs.pgIdx] < identities[rhs.pgIdx])
        {
            return true;
        }
        if (identities[rhs.pgIdx] < identities[lhs.pgIdx])
        {
            return false;
        }
        return toSizeT(lhs.pgIdx) < toSizeT(rhs.pgIdx);
    };

    std::vector<Candidate> cands;
    cands.reserve(toSizeT(numPg));
    while (true)
    {
        size_t placed = 0;
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            placed += allBytes(pgIdx, slotCntList[pgIdx]);
        }

        cands.clear();
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            SlotCount const next = freeRun(slotSizeLists[pgIdx], grains[pgIdx], slotCntList[pgIdx] + 1);
            size_t const d1 = quotaGrains(pgIdx, next) - quotaGrains(pgIdx, slotCntList[pgIdx]);
            size_t const d2 = secondGrains(pgIdx, next) - secondGrains(pgIdx, slotCntList[pgIdx]);
            if (d1 > remainingQuota || (bounded && d2 > remainingSecond))
            {
                continue;
            }
            double const crossing = static_cast<double>(allBytes(pgIdx, slotCntList[pgIdx]) + allBytes(pgIdx, next))
                / (2.0 * ratio[pgIdx]);

            // The level at which the rest of the allocation is exactly this group's share.
            // Solving B = r * (B + rest) gives rest / (1 - r), a total that excludes the
            // group's own bytes and so does not chase itself upward. A ratio at or above one
            // leaves no rest to be consistent with; zero sends every step to the budget
            // clause, which is the right rule for a lone group and is what stops the loop.
            double const rest = static_cast<double>(placed - allBytes(pgIdx, slotCntList[pgIdx]));
            double cap = ratio[pgIdx] < 1.0 ? rest / (1.0 - ratio[pgIdx]) : 0.0;
            if (secondaryBinds && onSecond[pgIdx])
            {
                cap = std::min(cap, static_cast<double>(level2));
            }

            bool correcting = true;
            if (corrections[pgIdx] >= kSelfCorrectionLimit || crossing * (1.0 + kRatioEps) >= cap)
            {
                // Past its own share, so only the budget that sets this group's level may
                // carry it further, and only out of that budget's own residue: a class-A
                // group may not creep past its class level on device grains alone. A step
                // neither bounded budget pays for moves the group off target for nothing.
                if (secondaryBinds && onSecond[pgIdx])
                {
                    if (d2 < 1)
                    {
                        continue;
                    }
                }
                else if (d1 < 1)
                {
                    continue;
                }
                correcting = false;
            }

            cands.push_back(Candidate{crossing, pgIdx, next, correcting, d1, d2});
        }
        if (cands.empty())
        {
            // The two levels have stopped spending, so whatever the second budget still
            // holds is leftover. Closing a group out of it can make that group's next step
            // cost a quota grain, so the promotions and the closure alternate; two closures
            // never run back to back, since the second has nothing left to reach.
            if (closePaidGrains())
            {
                continue;
            }
            break;
        }

        // Everything within the ratio's own precision of the lowest crossing is tied, and
        // the tie is settled by the groups' data, so no answer depends on where a group
        // happens to sit in the list.
        double lowest = cands.front().crossing;
        for (auto const& cand : cands)
        {
            lowest = std::min(lowest, cand.crossing);
        }
        Candidate const* chosen = nullptr;
        for (auto const& cand : cands)
        {
            if (cand.crossing > lowest * (1.0 + kRatioEps))
            {
                continue;
            }
            if (chosen == nullptr || cheaperStep(cand, *chosen))
            {
                chosen = &cand;
            }
        }

        if (chosen->correcting)
        {
            ++corrections[chosen->pgIdx];
        }
        remainingQuota
            -= quotaGrains(chosen->pgIdx, chosen->next) - quotaGrains(chosen->pgIdx, slotCntList[chosen->pgIdx]);
        if (bounded)
        {
            remainingSecond
                -= secondGrains(chosen->pgIdx, chosen->next) - secondGrains(chosen->pgIdx, slotCntList[chosen->pgIdx]);
        }
        slotCntList[chosen->pgIdx] = chosen->next;
    }

    return slotCntList;
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
