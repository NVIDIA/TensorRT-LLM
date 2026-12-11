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

#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/cudaVirtMem.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/storage/config.h"
#include "kv_cache_manager_v2/storage/remoteMem.h"
#include "kv_cache_manager_v2/utils/cudaEvent.h"
#include "kv_cache_manager_v2/utils/hostMem.h"
#include "kv_cache_manager_v2/utils/math.h"
#include "kv_cache_manager_v2/utils/smallObjectPool.h"
#include "tensorrt_llm/common/assert.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <queue>
#include <ranges>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// ---------------------------------------------------------------------------
// SlotWindow — half-open range [begin, end) of slot ids a pool group owns.
//
// Ordinary pools always own [0, numSlots). With copy-based rebalancing every GPU
// pool group addresses the same arena from the same base, so its ids are
// arena-relative and the window starts wherever the group's part of the arena
// does. A rebalance moves the window; ids of slots that stay inside it are kept.
// ---------------------------------------------------------------------------
struct SlotWindow
{
    SlotId begin{0};
    SlotId end{0};

    [[nodiscard]] SlotCount size() const noexcept
    {
        return end - begin;
    }

    [[nodiscard]] bool empty() const noexcept
    {
        return !(begin < end);
    }

    [[nodiscard]] bool contains(SlotId id) const noexcept
    {
        return id >= begin && id < end;
    }

    [[nodiscard]] bool contains(SlotWindow const& other) const noexcept
    {
        return other.begin >= begin && other.end <= end;
    }

    //! Overlap of two windows. When they are disjoint the result is empty and anchored at the larger
    //! begin, which need not lie inside either window.
    [[nodiscard]] SlotWindow intersect(SlotWindow const& other) const noexcept
    {
        SlotId const b = std::max(begin, other.begin);
        SlotId const e = std::min(end, other.end);
        return b < e ? SlotWindow{b, e} : SlotWindow{b, b};
    }

    //! Smallest window covering both.
    [[nodiscard]] SlotWindow hull(SlotWindow const& other) const noexcept
    {
        return SlotWindow{std::min(begin, other.begin), std::max(end, other.end)};
    }

    bool operator==(SlotWindow const& other) const noexcept
    {
        return begin == other.begin && end == other.end;
    }

    bool operator!=(SlotWindow const& other) const noexcept
    {
        return !(*this == other);
    }
};

// ---------------------------------------------------------------------------
// Slot — represents ownership of one allocated slot in a pool group.
// Mirrors _storage/_core.py::Slot.
//
// ready_event: completes when the slot's data is safe to use.
//   - Newly allocated: completes when previous users are done.
//   - After migration: completes when the copy is done.
//   - Passed to release(): completes when current users are done.
// ---------------------------------------------------------------------------
struct Slot
{
    CachedCudaEvent readyEvent = CachedCudaEvent::makeNull();

    Slot() = default;

    ~Slot()
    {
        KVCM2_CHECK_FATAL_DEBUG_WITH_INFO(
            !hasValidSlot(), "Slot %zu destroyed without being released", toSizeT(mSlotId.value()));
    }

    // A slot id has exactly one owner: transferring a Slot empties the source, so it cannot be
    // released twice. Copying is not available for the same reason.
    Slot(Slot&& other) noexcept
        : readyEvent(std::move(other.readyEvent))
        , mSlotId(std::exchange(other.mSlotId, std::nullopt))
    {
    }

    Slot& operator=(Slot&& other) noexcept
    {
        if (this != &other)
        {
            readyEvent = std::move(other.readyEvent);
            mSlotId = std::exchange(other.mSlotId, std::nullopt);
        }
        return *this;
    }

    Slot(Slot const&) = delete;
    Slot& operator=(Slot const&) = delete;

    // Mirrors Python @property slot_id: asserts valid, returns unwrapped value.
    [[nodiscard]] SlotId slotId() const
    {
        return mSlotId.value();
    }

    [[nodiscard]] bool hasValidSlot() const noexcept
    {
        return mSlotId.has_value();
    }

    void setSlotId(SlotId id) noexcept
    {
        mSlotId = id;
    }

    void resetSlot() noexcept
    {
        mSlotId.reset();
    }

    bool queryReady()
    {
        return readyEvent.queryComplete();
    }

    // Transfer slot ownership into an empty slot. Overwriting an occupied slot would drop its
    // id without releasing it, so that is rejected rather than silently allowed by the move.
    void setSlot(Slot& src)
    {
        if (hasValidSlot())
        {
            throw LogicError("Slot::setSlot: already has a valid slot");
        }
        *this = std::move(src);
    }

    // Replace this slot, invalidate replacement, and return the previous slot.
    [[nodiscard]] Slot exchangeSlot(Slot&& replacement)
    {
        TLLM_CHECK(hasValidSlot() && replacement.hasValidSlot());
        Slot previous;
        auto replacementId = std::exchange(replacement.mSlotId, std::nullopt);
        previous.mSlotId = std::exchange(mSlotId, replacementId);
        previous.readyEvent = std::exchange(readyEvent, std::move(replacement.readyEvent));
        return previous;
    }

private:
    std::optional<SlotId> mSlotId;
};

// An allocator's own index of a slot; its SlotIdMap translates it to the global SlotId.
using LocalSlotIndex = StrongIndex<SlotCount, struct LocalSlotIndexTag>;

// ---------------------------------------------------------------------------
// SlotIdMap — maps an allocator's local slot indices onto chunks of a slot-id space shared by
// several allocators (one per locality domain), so each hands out disjoint global ids.
// Mirrors _storage/_core.py::_SlotIdMap.
// ---------------------------------------------------------------------------
class SlotIdMap
{
public:
    explicit SlotIdMap(SlotCount chunkSize)
        : mChunkSize(chunkSize)
    {
    }

    [[nodiscard]] SlotCount chunkSize() const noexcept
    {
        return mChunkSize;
    }

    [[nodiscard]] std::vector<size_t> const& chunks() const noexcept
    {
        return mChunks;
    }

    void append(size_t chunk);
    size_t pop();

    [[nodiscard]] SlotId slotId(LocalSlotIndex localIdx) const noexcept
    {
        return SlotId{static_cast<SlotCount>(mChunks[slotCountToSizeT(localIdx.value() / mChunkSize)]) * mChunkSize
            + localIdx.value() % mChunkSize};
    }

    // nullopt when slotId lies in a chunk this map does not own.
    [[nodiscard]] std::optional<LocalSlotIndex> localIndex(SlotId slotId) const noexcept;

private:
    SlotCount mChunkSize;
    std::vector<size_t> mChunks;
    std::unordered_map<size_t, size_t> mChunkIndices;
};

// ---------------------------------------------------------------------------
// SlotAllocator — manages the slot ids of one window [begin, end).
// Mirrors _storage/_core.py::SlotAllocator, generalized to windows that need not
// start at 0 and may move at either end (copy-based rebalancing).
//
// Ids are issued lazily: the ids handed out at least once form one contiguous
// run inside the target window ("issued"), and new ids extend that run at the end
// the growth direction prefers. Released ids are recycled before new ones are
// issued. A shrink sets a smaller target window first; ids outside it are
// overflow until every one of them has been released, then finishShrink() adopts
// the target.
//
// Windows, the issued run and the occupancy mask are kept in the allocator's local index
// space. Without a SlotIdMap a local index is the slot id. With one (one allocator per locality
// domain), ids are handed out from the map's chunks and translated at the interface; such an
// allocator keeps the window [0, capacity) and grows at its end, like main's capacity-based one.
// The window operations (expandWindow, prepareForShrinkWindow, setFreshIdReadyEvent) are used by
// copy-based rebalancing only, which runs without locality domains.
// ---------------------------------------------------------------------------
class SlotAllocator
{
public:
    //! Which end of the window fresh ids are taken from.
    //!
    //! Under copy-based rebalancing a window's edges move, and any block sitting
    //! next to a moving edge may have to be copied. Issuing ids away from the edge
    //! that moves keeps that region cold for as long as possible.
    enum class Growth
    {
        kAscending,  //!< from begin upward: the end edge is the one that moves
        kDescending, //!< from end downward: the begin edge is the one that moves
    };

    //! Which free slot allocate() hands out.
    enum class Recycling
    {
        //! A recycled slot whose ready event has completed, else a fresh id, else the oldest recycled slot.
        //! Avoids waiting on pending work, but which id comes back depends on GPU timing.
        kReadyFirst,
        //! The oldest recycled slot, ready or not (the caller waits on its event); fresh ids only once none is
        //! recycled. The slot layout then depends only on the sequence of allocations and releases, so ranks
        //! that process the same requests (tensor parallelism) end up with identical layouts. Copy-based
        //! rebalancing needs this: a window shrink vacates slots by position, so different layouts would
        //! become different cache contents on different ranks.
        kReleaseOrder,
    };

    explicit SlotAllocator(SlotCount capacity, SlotIdMap const* slotMap = nullptr,
        std::optional<LocalityDomainId> localityDomainId = std::nullopt);
    SlotAllocator(SlotWindow window, Growth growth, Recycling recycling = Recycling::kReadyFirst);
    ~SlotAllocator();

    [[nodiscard]] SlotCount numFreeSlots() const noexcept;
    [[nodiscard]] SlotCount numOccupiedSlots() const noexcept;

    //! Number of slots in the window (not an id bound unless the window starts at 0).
    [[nodiscard]] SlotCount numSlots() const noexcept
    {
        return mWindow.size();
    }

    [[nodiscard]] SlotWindow window() const noexcept
    {
        return mWindow;
    }

    [[nodiscard]] SlotWindow targetWindow() const noexcept
    {
        return mTarget;
    }

    [[nodiscard]] Growth growth() const noexcept
    {
        return mGrowth;
    }

    [[nodiscard]] Recycling recycling() const noexcept
    {
        return mRecycling;
    }

    [[nodiscard]] std::optional<LocalityDomainId> localityDomainId() const noexcept
    {
        return mLocalityDomainId;
    }

    // Local index of a slot this allocator issued; nullopt for a foreign slot id.
    [[nodiscard]] std::optional<LocalSlotIndex> localIndexOf(SlotId slot) const noexcept
    {
        return localIndex(slot);
    }

    // SlotId is signed, so a bare `slot < numSlots()` admits negatives. Both ends are checked
    // here so no caller has to remember the lower one.
    [[nodiscard]] bool isValidSlotId(SlotId slot) const noexcept
    {
        auto const local = toLocal(slot);
        return local.has_value() && mWindow.contains(*local);
    }

    Slot allocate();
    std::vector<Slot> allocateMultiple(SlotCount numSlots);
    void release(Slot slot);

    //! Take the free id `slotId` itself (CoReba doc 44: the id that sits at a wanted lane position). A recycled id
    //! keeps its ready event; a fresh one is issued, with any fresh ids before it recycled. Throws unless the id is
    //! free and inside the target window.
    Slot takeFree(SlotId slotId);

    //! Grow the window to newNumSlots, keeping its begin.
    void expand(SlotCount newNumSlots);
    //! Grow the window to `window`, which must contain the current one.
    void expandWindow(SlotWindow window);
    //! Start shrinking the window to newNumSlots, keeping its begin.
    void prepareForShrink(SlotCount newNumSlots);
    //! Start shrinking the window to `target`, which must lie inside the current one.
    void prepareForShrinkWindow(SlotWindow target);
    //! Adopt the target window once every overflow id is back. By default the host waits for the copies still
    //! reading the overflow slots. With `pendingCopies`, it does not: the overflow slots' events are merged into
    //! *pendingCopies instead, and whoever takes over that memory must wait on it (setFreshIdReadyEvent).
    bool finishShrink(CachedCudaEvent* pendingCopies = nullptr);
    //! Fresh ids in `range` are handed out with `event` as their ready event: the memory they name was given up by
    //! another pool group whose copies out of it may still run (copy-based rebalancing). Merges with any event
    //! already pending.
    void setFreshIdReadyEvent(SlotWindow range, CachedCudaEvent event);

    [[nodiscard]] bool shrinkInProgress() const noexcept
    {
        return mTarget != mWindow;
    }

    [[nodiscard]] std::vector<SlotId> getSlotsBlockingShrink() const;

    //! How many ids issued so far lie outside `target`; these must all be vacated before the
    //! window can shrink to it.
    [[nodiscard]] SlotCount numIssuedOutside(SlotWindow target) const noexcept;

    //! Ids currently held by a Slot (allocated and not yet released), in ascending order.
    [[nodiscard]] std::vector<SlotId> occupiedSlotIds() const;

    // Read-only accessors for debug assertions (mirrors Python's direct attribute access).
    [[nodiscard]] SlotCount numOverflowSlots() const noexcept
    {
        return slotCountValueFromSize(mOverflowSlots.size());
    }

    //! Number of ids issued at least once and still inside the window.
    [[nodiscard]] SlotCount numActiveSlots() const noexcept
    {
        return mIssued.size() + mNumIssuedOutsideTarget;
    }

    //! Issued ids outside the target window during a shrink; zero otherwise.
    [[nodiscard]] SlotCount numIssuedOutsideTarget() const noexcept
    {
        return mNumIssuedOutsideTarget;
    }

    [[nodiscard]] SlotCount targetCapacity() const noexcept
    {
        return mTarget.size();
    }

    void synchronize();

private:
    void scrubEvents();
    // Takes one free slot, preferring ready recycled ones; the caller has scanned readiness.
    Slot takeFreeSlot();
    [[nodiscard]] bool check() const noexcept;
    [[nodiscard]] SlotId issueFreshId();

    [[nodiscard]] std::optional<LocalSlotIndex> localIndex(SlotId slot) const noexcept
    {
        return mSlotMap == nullptr ? std::optional<LocalSlotIndex>{slot.value()} : mSlotMap->localIndex(slot);
    }

    [[nodiscard]] SlotId slotId(LocalSlotIndex localIdx) const noexcept
    {
        return mSlotMap == nullptr ? SlotId{localIdx.value()} : mSlotMap->slotId(localIdx);
    }

    //! A slot id in the local index space the windows and the occupancy mask use; nullopt for an id
    //! in a chunk this allocator's map does not own.
    [[nodiscard]] std::optional<SlotId> toLocal(SlotId slot) const noexcept
    {
        auto const local = localIndex(slot);
        return local.has_value() ? std::optional<SlotId>{SlotId{local->value()}} : std::nullopt;
    }

    [[nodiscard]] SlotId toGlobal(SlotId local) const noexcept
    {
        return slotId(LocalSlotIndex{local.value()});
    }

    SlotWindow mWindow;
    SlotWindow mTarget;
    //! Ids issued at least once that lie inside the target window: always one contiguous run.
    SlotWindow mIssued;
    //! Ids issued at least once that lie outside the target window (shrink in progress).
    SlotCount mNumIssuedOutsideTarget = 0;
    Growth mGrowth = Growth::kAscending;
    Recycling mRecycling = Recycling::kReadyFirst;
    SlotCount mNumReadyRecycledSlots;
    std::deque<Slot, PoolAllocator<Slot>> mRecycledSlots;
    std::vector<Slot> mOverflowSlots;
    //! Fresh ids in mFreshIdEventRange wait on mFreshIdEvent (setFreshIdReadyEvent).
    SlotWindow mFreshIdEventRange{};
    CachedCudaEvent mFreshIdEvent = CachedCudaEvent::makeNull();
    //! Indexed by local index, so sized to the window's end rather than its size.
    DynamicBitset mOccupiedMask;
    SlotIdMap const* mSlotMap = nullptr;
    std::optional<LocalityDomainId> mLocalityDomainId;
};

//! Granularity a disk pool is sized in. Disk has no allocation unit to match,
//! so this is just a rounding quantum.
inline constexpr size_t kDiskPoolSizeGranularity = size_t{2} << 20;

//! Granularity a remote pool is sized in. Its slots come in whole donated chunks, which RemoteRange
//! claims as needed, so this is only a rounding quantum.
inline constexpr size_t kRemotePoolSizeGranularity = size_t{2} << 20;

//! The grain a hot-level pool of `medium` rounds its bytes to, where
//! `deviceGranularity` is the VMM allocation granularity device pools grow in.
//!
//! For the config stage, which sizes pools before any exists to be asked. Once storage is
//! built, ask the group: PoolGroupBase::poolSizeGranularity(CacheTier). The two agree
//! because a host-backed pool commits in hostMemSizeGranularity() whatever level it is on.
inline size_t hotPoolSizeGranularity(CacheTier medium, size_t deviceGranularity) noexcept
{
    return medium == CacheTier::HOST_MEM ? hostMemSizeGranularity() : deviceGranularity;
}

//! Unit a tier of the given size allocates and releases physical memory in,
//! and therefore the quantum its pool sizes are rounded to.
//!
//! For GPU it scales with the tier: 2 MiB for small tiers, rising to 32 MiB, beyond
//! which larger units measure no faster. A resize can give memory back only in whole
//! units, so this trades that precision against the per-allocation cost.
//!
//! This is the policy. What a given StorageManager actually uses for a tier can
//! differ -- see StorageManager::tierCommitUnit -- because every GPU level
//! shares one allocator.
[[nodiscard]] size_t tierAllocationGranularity(CacheTier tier, size_t quota);

// ---------------------------------------------------------------------------
// SlotPoolBase — abstract base for a single memory pool.
// Mirrors _storage/_core.py::SlotPoolBase.
// ---------------------------------------------------------------------------
class SlotPoolBase
{
public:
    explicit SlotPoolBase(size_t slotSize)
        : mSlotSize(slotSize)
    {
    }

    virtual ~SlotPoolBase() = default;

    size_t slotSize() const noexcept
    {
        return mSlotSize;
    }

    virtual SlotCount numSlots() const noexcept = 0;

    //! First slot id of the pool: its ids are [slotBegin(), slotBegin() + numSlots()).
    [[nodiscard]] virtual SlotId slotBegin() const noexcept
    {
        return SlotId{0};
    }

    //! Exclusive bound on every slot id this pool can ever hold, at any size. Kernels index
    //! the pool from baseAddress(), so views over it must extend this far.
    [[nodiscard]] virtual SlotCount slotIdUpperBound() const noexcept
    {
        return numSlots();
    }

    // SlotId is signed, so a bare `slot < numSlots()` admits negatives, which then convert to a
    // huge size_t offset. Both ends are checked here so no caller has to remember the lower one.
    [[nodiscard]] bool isValidSlotId(SlotId slot) const noexcept
    {
        return slot >= slotBegin() && slot < slotBegin() + numSlots();
    }

    size_t numBytes() const noexcept
    {
        return mSlotSize * slotCountToSizeT(numSlots());
    }

    //! The unit this pool's backing is allocated in, and so the grain its byte total
    //! rounds to. A property of the allocator behind the pool, not of the level it
    //! sits in: two pools of one group can answer differently.
    [[nodiscard]] virtual size_t sizeGranularity() const noexcept = 0;

    //! What this pool's pages are. A group asks its pools rather than holding the answer,
    //! so a group of one tier may still hold a pool of another.
    [[nodiscard]] virtual CacheTier medium() const noexcept = 0;

    //! Block until the backing for every slot up to `slot` exists.
    //!
    //! Only a progressively filled pool has anything to wait for; the rest are backed when
    //! they are built, so this does nothing for them.
    virtual void waitSlotUsable(SlotId) const {}

    virtual void destroy() = 0;
    virtual void resize(SlotCount newNumSlots) = 0;
    virtual Address slotAddress(SlotId slot) const = 0;

    //! Address of slot id 0, from which every slot address is base + id * slotSize. For an
    //! arena pool that is the arena start, which may lie outside the pool's own window.
    [[nodiscard]] virtual Address baseAddress() const
    {
        return slotAddress(SlotId{0});
    }

    //! Move the pool to `window`. Pools that are not arena-backed always start at 0.
    virtual void setWindow(SlotWindow window)
    {
        TLLM_CHECK_WITH_INFO(window.begin == SlotId{0}, "Only arena pools have windows that do not start at 0");
        resize(window.size());
    }

    //! Whether the pool addresses its slots through its own ids, bound to the group's slot ids
    //! (see ArenaGpuSlotPool). Such a pool's window is not the group's window.
    [[nodiscard]] virtual bool isBound() const noexcept
    {
        return false;
    }

protected:
    size_t mSlotSize;
};

// ---------------------------------------------------------------------------
// GpuSlotPool — GPU virtual memory pool.
// ---------------------------------------------------------------------------
class GpuSlotPool : public SlotPoolBase
{
public:
    // slotMaps: one per locality domain when the group places each domain's backing at
    // chunk-aligned offsets of a shared slot-id space; nullptr for a single contiguous mapping.
    GpuSlotPool(size_t slotSize, size_t vmSize, PooledPhysMemAllocator& physMemAllocator, SlotCount numSlots,
        TypedVec<LocalityDomainId, SlotIdMap> const* slotMaps = nullptr);

    // Slots backed across all locality domains.
    SlotCount numSlots() const noexcept override;
    SlotCount numSlots(LocalityDomainId localityDomainId) const noexcept;
    void destroy() override;
    void resize(SlotCount newNumSlots) override;
    void resize(SlotCount newNumSlots, LocalityDomainId localityDomainId);
    Address slotAddress(SlotId slot) const override;

    //! The VMM allocation granularity, which is what this pool's mapping grows in.
    [[nodiscard]] size_t sizeGranularity() const noexcept override
    {
        return mVirtMem.physMemSize();
    }

    [[nodiscard]] CacheTier medium() const noexcept override
    {
        return CacheTier::GPU_MEM;
    }

    [[nodiscard]] int numLocalityDomains() const noexcept
    {
        return mVirtMem.numLocalityDomains();
    }

    // Merged mapped byte ranges relative to the pool base.
    [[nodiscard]] std::vector<HalfOpenRange<size_t>> mappedRanges() const
    {
        return mVirtMem.mappedRanges();
    }

    static size_t computeNumPhysMem(size_t slotSize, SlotCount numSlots, size_t physMemSize) noexcept;
    static SlotCount computeNumSlots(size_t slotSize, size_t numPhysMem, size_t physMemSize) noexcept;

private:
    VirtMem mVirtMem;
    TypedVec<LocalityDomainId, SlotIdMap> const* mSlotMaps;
};

// ---------------------------------------------------------------------------
// ArenaGpuSlotPool — a window into a GPU arena shared by every pool group.
//
// The pool owns no memory. Its slot ids are arena-relative, slot `id` lives at
// arenaBase + id * slotSize, and the pool may use only ids inside its window.
// Moving the window maps or unmaps nothing.
//
// In a group with several pools, pool 0's ids are the group's slot ids (the ids
// V2 allocates and publishes). Every other pool is *bound*: it has its own ids
// and window, and each group slot id in use is bound to one of them, so that each
// pool can sit anywhere in the arena. slotAddress() takes a group slot id and
// resolves the binding; a binding stays with its group slot id across allocation
// and release, so it changes only when a rebalance moves the pool.
// ---------------------------------------------------------------------------
class ArenaGpuSlotPool : public SlotPoolBase
{
public:
    //! `granularity` is the arena's allocation unit, the grain its bytes are counted in. `medium` is what the
    //! arena's memory is (a host arena reuses this pool type), and `fill`, when set, is a host arena filled in
    //! the background, which a slot must wait for before it is used.
    ArenaGpuSlotPool(size_t slotSize, MemAddress arenaBase, size_t arenaBytes, SlotWindow window, size_t granularity,
        CacheTier medium = CacheTier::GPU_MEM, HostMem const* fill = nullptr);

    [[nodiscard]] size_t sizeGranularity() const noexcept override
    {
        return mGranularity;
    }

    [[nodiscard]] CacheTier medium() const noexcept override
    {
        return mMedium;
    }

    void waitSlotUsable(SlotId slot) const override;

    SlotCount numSlots() const noexcept override
    {
        return mWindow.size();
    }

    SlotId slotBegin() const noexcept override
    {
        return mWindow.begin;
    }

    SlotCount slotIdUpperBound() const noexcept override
    {
        return slotCountValueFromSize(mArenaBytes / mSlotSize);
    }

    void destroy() override;
    void resize(SlotCount newNumSlots) override;
    Address slotAddress(SlotId slot) const override;
    Address baseAddress() const override;
    void setWindow(SlotWindow window) override;

    [[nodiscard]] bool isBound() const noexcept override
    {
        return mBound;
    }

    [[nodiscard]] SlotWindow window() const noexcept
    {
        return mWindow;
    }

    //! Make this a bound pool. Group slot ids [groupWindow.begin, groupWindow.end) are bound in order to
    //! this pool's window, which must have the same size; groupIdBound bounds every group slot id.
    void bindInOrder(SlotWindow groupWindow, SlotCount groupIdBound);

    //! Drop every binding of this bound pool and bind group slot ids [groupWindow.begin, groupWindow.end) in order
    //! to its window again (a lane after a relayout, CoReba doc 44).
    void rebindInOrder(SlotWindow groupWindow);

    //! Drop every binding and bind group slot id groupWindow.begin + i to window().begin + positions[i]; `positions`
    //! is a permutation of [0, groupWindow.size()) (a lane group's id -> position map, CoReba doc 44).
    void bindPositions(SlotWindow groupWindow, std::vector<SlotCount> const& positions);

    //! The pool's own id bound to group slot id `slot`, if any.
    [[nodiscard]] std::optional<SlotId> localId(SlotId slot) const noexcept;
    //! The group slot id bound to this pool's id `local`, if any.
    [[nodiscard]] std::optional<SlotId> groupId(SlotId local) const noexcept;
    //! Bind group slot id `slot` (unbound) to this pool's id `local` (unbound).
    void bind(SlotId slot, SlotId local);
    //! Drop the binding of group slot id `slot`, if any.
    void unbind(SlotId slot);
    //! Exchange the bindings of two group slot ids; either may be unbound.
    void swapBindings(SlotId a, SlotId b);

    //! Address of this pool's own id `local`, which need not be bound.
    [[nodiscard]] MemAddress localAddress(SlotId local) const;

    //! Binding table indexed by group slot id: this pool's id, or -1 where unbound.
    [[nodiscard]] std::vector<int32_t> const& bindings() const noexcept
    {
        return mGroupToLocal;
    }

private:
    MemAddress mArenaBase;
    size_t mArenaBytes;
    SlotWindow mWindow;
    size_t mGranularity;
    CacheTier mMedium = CacheTier::GPU_MEM;
    HostMem const* mFill = nullptr;
    bool mBound = false;
    std::vector<int32_t> mGroupToLocal; //!< by group slot id; -1 = unbound
    std::vector<int32_t> mLocalToGroup; //!< by own id; -1 = unbound
};

// ---------------------------------------------------------------------------
// HostSlotPool — pinned host memory pool.
// ---------------------------------------------------------------------------
class HostSlotPool : public SlotPoolBase
{
public:
    //! vmSize is the address space reserved up front, and so the bound on every
    //! later resize. Reserving it all at once is what keeps the base address
    //! fixed, as it does for GpuSlotPool.
    //!
    //! The backing memory is committed on a worker thread, so a slot may exist
    //! before it is backed. Closing that gap is the owning pool group's job: it
    //! calls waitSlotUsable() before returning a slot from allocate().
    HostSlotPool(size_t slotSize, SlotCount numSlots, size_t vmSize, HostMemBackingOptions const& options);

    SlotCount numSlots() const noexcept override;
    void destroy() override;
    void resize(SlotCount newNumSlots) override;
    Address slotAddress(SlotId slot) const override;

    size_t alignedSize(SlotCount numSlots) const noexcept;

    //! The commit unit, which alignedSize() already rounds to.
    [[nodiscard]] size_t sizeGranularity() const noexcept override
    {
        return mCommitUnit;
    }

    [[nodiscard]] CacheTier medium() const noexcept override
    {
        return CacheTier::HOST_MEM;
    }

    //! Blocks until `slot` is backed by physical memory, rethrowing the fill worker's
    //! exception if the fill failed.
    void waitSlotUsable(SlotId slot) const override;

private:
    friend class KvCacheIntrospection;

    //! Declared before mHostMem: alignedSize() reads it while building mHostMem.
    size_t mCommitUnit;
    HostMem mHostMem;
};

// ---------------------------------------------------------------------------
// DiskSlotPool — temp-file backed disk pool.
// ---------------------------------------------------------------------------
class DiskSlotPool : public SlotPoolBase
{
public:
    // directory: path under which to create the temp file.
    DiskSlotPool(std::string const& directory, size_t slotSize, SlotCount numSlots);
    ~DiskSlotPool() override;

    SlotCount numSlots() const noexcept override;
    void destroy() override;
    void resize(SlotCount newNumSlots) override;
    Address slotAddress(SlotId slot) const override;

    [[nodiscard]] size_t sizeGranularity() const noexcept override
    {
        return kDiskPoolSizeGranularity;
    }

    [[nodiscard]] CacheTier medium() const noexcept override
    {
        return CacheTier::DISK;
    }

    int fd() const noexcept
    {
        return mFd;
    }

private:
    int mFd = kBadFileDescriptor;
    // Tracks the file size, which only resize() changes: the file is created unlinked and owned
    // solely by this pool, so nothing else can grow or shrink it behind us. Held here because
    // slotAddress() bounds-checks against it on every call, and querying the file would make that
    // an lseek per page of a migration.
    SlotCount mNumSlots{0};
};

// ---------------------------------------------------------------------------
// RemoteSlotPool — slots in host memory other processes donate (remoteMem.h).
// The GPU cannot address them: their pages move through the page-staging buffer.
// ---------------------------------------------------------------------------
class RemoteSlotPool : public SlotPoolBase
{
public:
    RemoteSlotPool(SharedPtr<RemoteMemClient> client, size_t slotSize, SlotCount numSlots);
    ~RemoteSlotPool() override;

    SlotCount numSlots() const noexcept override
    {
        return mNumSlots;
    }

    [[nodiscard]] size_t sizeGranularity() const noexcept override
    {
        return kRemotePoolSizeGranularity;
    }

    void destroy() override;
    //! Growing claims more chunks and throws without resizing if none can be had; shrinking keeps them.
    void resize(SlotCount newNumSlots) override;
    //! Remote slots have no local address: their pages move through remoteRange(). Throws LogicError.
    Address slotAddress(SlotId slot) const override;

    [[nodiscard]] CacheTier medium() const noexcept override
    {
        return CacheTier::REMOTE;
    }

    [[nodiscard]] RemoteRange& remoteRange() const;

private:
    std::unique_ptr<RemoteRange> mRange;
    // The slots resize() asked for; the range may hold more (whole chunks).
    SlotCount mNumSlots{0};
};

// ---------------------------------------------------------------------------
// PoolGroupBase — manages multiple pools with mirrored slot allocation.
// Mirrors _storage/_core.py::PoolGroupBase.
// ---------------------------------------------------------------------------
class PoolGroupBase
{
public:
    explicit PoolGroupBase(SlotCount numSlots);
    PoolGroupBase(SlotWindow window, SlotAllocator::Growth growth);
    virtual ~PoolGroupBase();

    //! The tier this pool group belongs to, which is what names it to the levels above:
    //! which quota pays for it, which budget it is rebalanced within.
    //!
    //! A property of the pool group rather than of its level, because groups of one level
    //! can differ. This is not necessarily the medium of any given pool's pages -- see
    //! poolMedium().
    [[nodiscard]] virtual CacheTier cacheTier() const noexcept = 0;

    //! What one pool's pages actually are. This is cacheTier() for every pool except a
    //! host-backed pool of a GPU-tier group, where the group's tier would name device
    //! memory for a host address.
    [[nodiscard]] CacheTier poolMedium(PoolIndex poolIdx) const
    {
        return mPools.at(poolIdx)->medium();
    }

    PoolIndex numPools() const noexcept
    {
        return mPools.size();
    }

    int numLocalityDomains() const noexcept
    {
        return mSlotAllocators.size().value();
    }

    SlotCount numSlots(LocalityDomainId localityDomainId = LocalityDomainId{0}) const noexcept;

    SlotCount numFreeSlots(LocalityDomainId localityDomainId = LocalityDomainId{0}) const noexcept
    {
        return mSlotAllocators[localityDomainId]->numFreeSlots();
    }

    SlotAllocator& slotAllocator(LocalityDomainId localityDomainId = LocalityDomainId{0}) noexcept
    {
        return *mSlotAllocators[localityDomainId];
    }

    SlotAllocator const& slotAllocator(LocalityDomainId localityDomainId = LocalityDomainId{0}) const noexcept
    {
        return *mSlotAllocators[localityDomainId];
    }

    //! Allocate, then block until the slots handed back are backed.
    //!
    //! The wait is the whole of a group's fill synchronization, and this is the single
    //! point every later use of a slot passes through. Nothing downstream -- not
    //! slotAddress(), not a device mapping read from it -- waits again. A pool with no
    //! fill to wait on answers at once.
    Slot allocate(LocalityDomainId localityDomainId = LocalityDomainId{0});
    std::vector<Slot> allocateMultiple(SlotCount numSlots, LocalityDomainId localityDomainId = LocalityDomainId{0});
    // Returns the slot to the allocator of the domain that issued it.
    void release(Slot slot);
    void destroy();

    // Locality domain whose memory backs a slot id this group issued; nullopt when not localized.
    [[nodiscard]] virtual std::optional<LocalityDomainId> localityDomainOf(SlotId /*slot*/) const noexcept
    {
        return std::nullopt;
    }

    virtual void resizePools(
        std::optional<SlotCount> newNumSlots = std::nullopt, LocalityDomainId localityDomainId = LocalityDomainId{0});

    // Usable global slot ranges [begin, end), merged and sorted, excluding unmapped holes.
    virtual std::vector<HalfOpenRange<SlotCount>> slotRanges() const;

    // One past the highest usable slot id; equals numSlots() for a contiguous group.
    SlotCount slotIndexUpperBound() const
    {
        SlotCount upperBound = 0;
        for (auto const& [begin, end] : slotRanges())
        {
            upperBound = std::max(upperBound, end);
        }
        return upperBound;
    }

    //! Move every pool that uses the group's slot ids to `window`; bound pools keep their own
    //! windows. The slot allocator is moved separately, as with resizePools.
    void setPoolWindows(SlotWindow window);

    //! Address of slot id 0 of pool `poolIdx` (see SlotPoolBase::baseAddress).
    Address baseAddress(PoolIndex poolIdx) const
    {
        return mPools.at(poolIdx)->baseAddress();
    }

    //! Exclusive bound on the ids pool `poolIdx` can ever use (its own ids, if it is bound).
    SlotCount slotIdUpperBound(PoolIndex poolIdx) const noexcept
    {
        return mPools.at(poolIdx)->slotIdUpperBound();
    }

    //! Whether pool `poolIdx` has its own ids bound to the group's (see ArenaGpuSlotPool).
    bool isBoundPool(PoolIndex poolIdx) const noexcept
    {
        return mPools.at(poolIdx)->isBound();
    }

    //! Whether any pool of the group is bound.
    bool hasBoundPools() const noexcept;

    //! Pool `poolIdx` of an arena group. Throws for other kinds of pool.
    ArenaGpuSlotPool& arenaPool(PoolIndex poolIdx);
    ArenaGpuSlotPool const& arenaPool(PoolIndex poolIdx) const;

    //! Moving a block from group slot id `src` to `dst` without copying the bound pools' data:
    //! the bindings are exchanged, so the block's data in those pools stays where it is.
    void swapBoundPoolBindings(SlotId dst, SlotId src);

    //! Bind every slot id in the group's window that is unbound to a free id in each bound pool's
    //! window, and unbind every id outside it. The window must not hold more bound ids than fit.
    void completeBindings();

    //! Wait for all backing before publishing a completed memory restoration.
    void waitUsable() const;

    // Addresses for all pools at a given slot id.
    TypedVec<PoolIndex, Address> slotAddress(SlotId slotId) const;

    // Address in one pool at a given slot id. A bound pool resolves the binding, which only this
    // overload leaves unrequested when the caller needs another pool (the id may not be bound).
    Address slotAddress(SlotId slotId, PoolIndex poolIdx) const
    {
        return mPools.at(poolIdx)->slotAddress(slotId);
    }

    // Sizes per pool.
    TypedVec<PoolIndex, size_t> slotSize() const;

    //! The grain a pool of `medium` rounds its byte total to. Media of one group differ --
    //! a host-backed pool of a GPU group commits in host units, not in the device's VMM
    //! granularity -- but pools sharing a medium do not: the grain follows the medium's
    //! allocator, not the pool's slot size, which registration bounds absorb instead.
    //!
    //! Returns 0 if no pool of `medium` is here to ask.
    [[nodiscard]] size_t poolSizeGranularity(CacheTier medium) const
    {
        auto ofMedium = std::views::iota(0, mPools.size().value())
            | std::views::filter([this, medium](int pool) { return poolMedium(PoolIndex{pool}) == medium; });
        if (std::ranges::empty(ofMedium))
        {
            return 0;
        }
        return getUniformAttribute(
            ofMedium, [this](int pool) { return mPools.at(PoolIndex{pool})->sizeGranularity(); });
    }

    //! The medium of this group's pools that are not of its tier, if it has any. At most
    //! one: a group's pools are its tier's own or of a single other medium.
    //!
    //! This is the group's half of what SecondaryPoolBudget calls the second medium. Ask
    //! it rather than comparing against cacheTier() at each site: a group of the host tier
    //! has no second medium even though all its pools are host memory, and a test written
    //! as "pools that are HOST_MEM" names every one of them.
    [[nodiscard]] std::optional<CacheTier> secondaryMedium() const
    {
        auto offTier = std::views::iota(0, mPools.size().value())
            | std::views::filter([this](int pool) { return poolMedium(PoolIndex{pool}) != cacheTier(); });
        if (std::ranges::empty(offTier))
        {
            return std::nullopt;
        }
        return getUniformAttribute(offTier, [this](int pool) { return poolMedium(PoolIndex{pool}); });
    }

    //! Bytes this group would hold at `slots`, each pool rounded to its own allocator's
    //! grain. An absent `medium` counts every pool; a named one counts only its own.
    //!
    //! One slot count for every pool, though pools can report different counts: each
    //! rounds its own allocation up to its own grain, so the excess is under one grain
    //! and rounding returns the allocation whichever count is used.
    [[nodiscard]] size_t roundedBytesWith(SlotCount slots, std::optional<CacheTier> medium) const
    {
        size_t total = 0;
        for (auto const& pool : mPools)
        {
            if (medium.has_value() && pool->medium() != *medium)
            {
                continue;
            }
            total += roundUp(slotCountToSizeT(slots) * pool->slotSize(), pool->sizeGranularity());
        }
        return total;
    }

    //! Bytes this group holds now in pools whose pages are `medium`. Pools of any other
    //! medium contribute nothing.
    //!
    //! Bytes of different media are not comparable -- they are paid for from different
    //! budgets and rounded to different grains -- so every caller measuring them names the
    //! one it means. roundedNumBytes(cacheTier()) is what this group's own tier pays for;
    //! roundedNumBytes(HOST_MEM) on a GPU-tier group is what it holds in host pages besides.
    [[nodiscard]] virtual size_t roundedNumBytes(CacheTier medium) const
    {
        return roundedBytesWith(numSlots(), medium);
    }

protected:
    friend class KvCacheIntrospection;

    // Mirrors Python _get_num_slots_from_pools: min(p.num_slots for p in pools).
    [[nodiscard]] virtual SlotCount getNumSlotsFromPools(
        LocalityDomainId localityDomainId = LocalityDomainId{0}) const noexcept;

    //! Block until every pool backs the range ending just past `slot`.
    void _waitSlotUsable(SlotId slot) const;

    TypedVec<LocalityDomainId, std::unique_ptr<SlotAllocator>> mSlotAllocators;
    TypedVec<PoolIndex, std::unique_ptr<SlotPoolBase>> mPools;
    bool mDestroyed = false;
};

// Slots per locality-domain chunk: the smallest slot count that starts on a physical-page boundary in every pool
// of the group.
[[nodiscard]] size_t localityDomainChunkSlots(TypedVec<PoolIndex, size_t> const& slotSizeList, size_t physMemSize);

// ---------------------------------------------------------------------------
// GpuPoolGroup / HostPoolGroup / DiskPoolGroup
// ---------------------------------------------------------------------------

// With several locality domains the pools share one slot-id space: ids are handed out in chunks
// whose byte extent is physically aligned in every pool, each chunk backed by one domain's memory.
class GpuPoolGroup : public PoolGroupBase
{
public:
    //! `numSlots` is the initial slot count per locality domain.
    //!
    //! `sparsity`, when given, marks the pools to allocate from host memory instead of
    //! device memory. They hold a sparse buffer's pages: ordinary hot pages that are read
    //! through the sparse GPU cache rather than directly, so they are device-mapped but do
    //! not consume the tier's device budget. Sparse pools need a single locality domain.
    //!
    //! The group still reports GPU_MEM. Migration never reads the hot side's tier -- the
    //! codec path keeps only the cold side's -- and host memory is device-accessible, so a
    //! mixed group needs no second tier.
    //!
    //! `hostOptions` backs the sparse pools. One object for the whole level, so every
    //! host-backed pool commits in the same unit.
    //!
    //! `sparseReservation`, when given, caps the host address space each sparse pool
    //! reserves; a pool never reserves less than its initial slots. Unset reserves for the
    //! most slots device memory could buy, which exceeds the address space once a sparse
    //! slot is several hundred times the group's device bytes per slot.
    GpuPoolGroup(TypedVec<LocalityDomainId, SlotCount> const& numSlots, TypedVec<PoolIndex, size_t> const& slotSizeList,
        PooledPhysMemAllocator& physMemAllocator, TypedVec<PoolIndex, bool> sparsity = {},
        HostMemBackingOptions const& hostOptions = {}, std::optional<size_t> sparseReservation = std::nullopt);
    // The allocators hold pointers into mSlotMaps, so release them before the maps go away.
    ~GpuPoolGroup() override;

    //! Arena-backed group: each pool is a window into the arena at [arenaBase, arenaBase + arenaBytes).
    //! Pool 0's window is the group's; the others, all the same size, are bound pools. Device pools
    //! only; sparse (host-backed) pools are rejected by ArenaGpuCacheLevelStorage.
    //! With `lanes` (CoReba doc 44) every pool, pool 0 included, is bound in order to its window and the group's
    //! slot ids are logical, [0, n): a block's cell in pool p is that pool's window start plus its id, so a run of
    //! ids is a run in every pool. Otherwise pool 0's ids are the group's (arena-relative).
    GpuPoolGroup(TypedVec<PoolIndex, SlotWindow> const& poolWindows, SlotAllocator::Growth growth,
        TypedVec<PoolIndex, size_t> const& slotSizeList, MemAddress arenaBase, size_t arenaBytes,
        size_t arenaGranularity, bool lanes = false);

    [[nodiscard]] CacheTier cacheTier() const noexcept override
    {
        return CacheTier::GPU_MEM;
    }

    void resizePools(std::optional<SlotCount> newNumSlots = std::nullopt,
        LocalityDomainId localityDomainId = LocalityDomainId{0}) override;
    std::vector<HalfOpenRange<SlotCount>> slotRanges() const override;
    // Each domain's backing is rounded up on its own, so the sum must be too or a quota
    // round trip through totalQuota() loses slots.
    [[nodiscard]] size_t roundedNumBytes(CacheTier medium) const override;

    [[nodiscard]] std::vector<HalfOpenRange<size_t>> mappedRanges(PoolIndex poolIdx) const
    {
        auto const& pool = *mPools.at(poolIdx);
        // A sparse pool is host memory committed contiguously from its base.
        if (pool.medium() != CacheTier::GPU_MEM)
        {
            size_t const bytes = pool.numBytes();
            return bytes == 0 ? std::vector<HalfOpenRange<size_t>>{}
                              : std::vector<HalfOpenRange<size_t>>{{size_t{0}, bytes}};
        }
        return static_cast<GpuSlotPool const&>(pool).mappedRanges();
    }

    [[nodiscard]] std::optional<LocalityDomainId> localityDomainOf(SlotId slot) const noexcept override
    {
        if (mSlotMaps.empty())
        {
            return std::nullopt;
        }
        int8_t const owner = mChunkOwner[slotCountToSizeT(slot.value() / mChunkSize)];
        return owner < 0 ? std::nullopt : std::optional<LocalityDomainId>{LocalityDomainId{owner}};
    }

protected:
    SlotCount getNumSlotsFromPools(LocalityDomainId localityDomainId = LocalityDomainId{0}) const noexcept override;

private:
    // Grow or shrink a domain's chunk list to cover numSlots.
    void resizeSlotMap(SlotCount numSlots, LocalityDomainId localityDomainId);

    TypedVec<LocalityDomainId, SlotIdMap> mSlotMaps; // empty with one locality domain
    SlotCount mChunkSize{0};
    size_t mMaxChunks{0};
    size_t mNumChunks{0};
    std::priority_queue<size_t, std::vector<size_t>, std::greater<>> mFreeChunks;
    // Owning locality domain of each chunk of the slot-id space, kept in step with mSlotMaps.
    std::vector<int8_t> mChunkOwner;
};

//! Host pools are committed progressively on a background thread, so a slot may
//! be handed out before its memory is backed. PoolGroupBase::allocate waits for it.
//!
//! The wait is cheap in the steady state: fresh slot ids ascend from zero and
//! recycled slots are reused first, so the Nth fresh allocation waits only for
//! the chunk containing it, and once the fill completes every wait is a single
//! relaxed load.
class HostPoolGroup : public PoolGroupBase
{
public:
    //! groupVmSize is the address space each pool here may grow into.
    //!
    //! Pools are sized by slot-size ratio, so with more than one pool the group
    //! can reserve more than groupVmSize in total. Host groups hold exactly one
    //! pool today, which makes the two equal.
    HostPoolGroup(SlotCount numSlots, TypedVec<PoolIndex, size_t> const& slotSizeList, size_t groupVmSize,
        HostMemBackingOptions const& options = {});

    //! Arena-backed group (copy-based rebalancing): one pool, a window into `arena`, whose start is slot id 0
    //! of every group. The arena is filled from its start, so a slot is usable once the fill passes its end.
    HostPoolGroup(
        SlotWindow window, SlotAllocator::Growth growth, size_t slotSize, HostMem const& arena, size_t unitBytes);

    [[nodiscard]] CacheTier cacheTier() const noexcept override
    {
        return CacheTier::HOST_MEM;
    }
};

class DiskPoolGroup : public PoolGroupBase
{
public:
    DiskPoolGroup(SlotCount numSlots, TypedVec<PoolIndex, size_t> const& slotSizeList, std::string const& directory);

    [[nodiscard]] CacheTier cacheTier() const noexcept override
    {
        return CacheTier::DISK;
    }
};

class RemotePoolGroup : public PoolGroupBase
{
public:
    RemotePoolGroup(
        SlotCount numSlots, TypedVec<PoolIndex, size_t> const& slotSizeList, SharedPtr<RemoteMemClient> const& client);

    [[nodiscard]] CacheTier cacheTier() const noexcept override
    {
        return CacheTier::REMOTE;
    }

    //! The remote slots of pool `poolIdx`.
    [[nodiscard]] RemoteRange& remoteRange(PoolIndex poolIdx) const;
};

//! A second medium's budget over a disjoint subset of each pool group's pools.
//!
//! A slot spans every pool of its group, so one slot count drives the bytes taken in every
//! pool -- but the pools of the GPU tier are of two media, each with its own total and its
//! own allocation grain. This names the second one. `pools[pg]` lists exactly the pools
//! `quota` pays for; the rest are what the primary quota pays for, derived by
//! poolsPaidByQuota(). The two are complements: no pool is named by both, and together
//! they are all of the group's pools.
//!
//! `pools[pg]` may be empty, which is how "this group costs the second medium nothing" is
//! said. Such a group takes no share of `quota` and can never be bound by it.
struct SecondaryPoolBudget
{
    //! Bytes of the second medium, for the whole level, or unset to leave it unbounded.
    //! A budget, not a per-group maximum: how it divides between groups is what the
    //! allocator decides.
    //!
    //! `pools` is a property of the pools rather than of any budget, so a level with a
    //! second medium supplies this struct even when nothing bounds it; only `quota` says
    //! whether anything does.
    std::optional<size_t> quota;
    //! The second medium's allocation grain, which is a property of its allocator rather
    //! than of the level. Host-backed pools round to HostMem::sizeGranularity(), not to the device
    //! granularity, so charging them in device grains would over-count every one of them.
    size_t granularity = 0;
    //! The pools `quota` pays for, per pool group.
    TypedVec<PoolGroupIndex, std::vector<PoolIndex>> pools;
};

// ---------------------------------------------------------------------------
// CacheLevelStorage — manages all pool groups for one cache tier.
// Mirrors _storage/_core.py::CacheLevelStorage.
// ---------------------------------------------------------------------------
class CacheLevelStorage
{
public:
    virtual ~CacheLevelStorage() = default;

    virtual CacheTier cacheTier() const noexcept = 0;

    PoolGroupIndex numPoolGroups() const noexcept
    {
        return mPoolGroups.size();
    }

    std::vector<Slot> allocateMultiple(
        PoolGroupIndex pgIdx, SlotCount numSlots, LocalityDomainId localityDomainId = LocalityDomainId{0});
    void release(PoolGroupIndex pgIdx, Slot slot);
    SlotCount numFreeSlots(PoolGroupIndex pgIdx, LocalityDomainId localityDomainId = LocalityDomainId{0}) const;
    TypedVec<PoolIndex, Address> slotAddress(PoolGroupIndex pgIdx, SlotId slotId) const;

    // 1 unless this is a localized GPU level.
    virtual int numLocalityDomains() const noexcept
    {
        return 1;
    }

    // Additional accessors used by StorageManager and KvCacheManager.
    virtual void destroy()
    {
        for (auto& pg : mPoolGroups)
            pg->destroy();
    }

    PoolIndex numPools(PoolGroupIndex pgIdx) const
    {
        return mPoolGroups.at(pgIdx)->numPools();
    }

    SlotCount numSlots(PoolGroupIndex pgIdx, LocalityDomainId localityDomainId = LocalityDomainId{0}) const
    {
        return mPoolGroups.at(pgIdx)->numSlots(localityDomainId);
    }

    SlotCount slotIndexUpperBound(PoolGroupIndex pgIdx) const
    {
        return mPoolGroups.at(pgIdx)->slotIndexUpperBound();
    }

    std::vector<HalfOpenRange<SlotCount>> slotRanges(PoolGroupIndex pgIdx) const
    {
        return mPoolGroups.at(pgIdx)->slotRanges();
    }

    TypedVec<PoolIndex, size_t> slotSize(PoolGroupIndex pgIdx) const
    {
        auto szl = mPoolGroups.at(pgIdx)->slotSize();
        TypedVec<PoolIndex, size_t> ret;
        ret.reserve(szl.size());
        for (auto sz : szl)
            ret.push_back(sz);
        return ret;
    }

    PoolGroupBase& poolGroup(PoolGroupIndex pgIdx)
    {
        return *mPoolGroups.at(pgIdx);
    }

    PoolGroupBase const& poolGroup(PoolGroupIndex pgIdx) const
    {
        return *mPoolGroups.at(pgIdx);
    }

    //! Address of slot `slotId` of one pool, computed from the pool's base (slot id 0) so that it
    //! is defined even for ids outside the pool's window, as an arena pool's base is.
    MemAddress getBaseAddress(PoolGroupIndex pgIdx, PoolIndex poolIdx, SlotId slotId) const
    {
        auto const& pg = *mPoolGroups.at(pgIdx);
        return std::get<MemAddress>(pg.baseAddress(poolIdx)) + pg.slotSize().at(poolIdx) * toSizeT(slotId);
    }

    //! Bytes this level holds in pools whose pages are `medium`, each rounded to that
    //! medium's grain. Every group of a level is of the level's tier, so the media
    //! reachable here are this tier's own and, on a device level, the host pages its
    //! host-backed pools hold.
    //!
    //! At cacheTier() this is what the level's quota pays for. Host-backed pools of a
    //! device level fall outside it, which is the point: a rebalance given an inflated
    //! figure would hand the level more slots than the device can hold.
    [[nodiscard]] virtual size_t roundedNumBytes(CacheTier medium) const
    {
        size_t total = 0;
        for (auto const& pg : mPoolGroups)
            total += pg->roundedNumBytes(medium);
        return total;
    }

    //! The medium of this level's pools that are not of its own tier, if any group has
    //! one. At most one across the level: every group here is of the level's tier, and a
    //! group has at most one second medium.
    [[nodiscard]] std::optional<CacheTier> secondaryMedium() const
    {
        for (auto const& pg : mPoolGroups)
        {
            if (auto const medium = pg->secondaryMedium())
            {
                return medium;
            }
        }
        return std::nullopt;
    }

    //! The grain pools of `medium` round to at this level, or 0 when it has none. Groups
    //! holding that medium are held to agree, as the pools within one are.
    //!
    //! Read off a pool, for every medium alike. A host pool commits in the unit its level
    //! was configured with and a device pool in its allocator's, so asking the pool gives
    //! the quantum the quota is expressed in as well as the second medium's grain --
    //! poolSizeGranularity(cacheTier()) is the former.
    [[nodiscard]] size_t poolSizeGranularity(CacheTier medium) const
    {
        auto grainOf = [medium](auto const& pg) { return pg->poolSizeGranularity(medium); };
        auto withMedium = mPoolGroups | std::views::filter([&](auto const& pg) { return grainOf(pg) != 0; });
        if (std::ranges::empty(withMedium))
        {
            return 0;
        }
        return getUniformAttribute(withMedium, grainOf);
    }

    // Returns numSlots(localityDomainId) per pool group.
    TypedVec<PoolGroupIndex, SlotCount> slotCountList(LocalityDomainId localityDomainId = LocalityDomainId{0}) const
    {
        TypedVec<PoolGroupIndex, SlotCount> ret;
        ret.reserve(mPoolGroups.size());
        for (auto const& pg : mPoolGroups)
            ret.push_back(pg->numSlots(localityDomainId));
        return ret;
    }

    //! The pools whose pages are `medium`, as indices into slotSizeLists()[pg].
    //!
    //! For "the pools this level's quota does not pay for", pass secondaryMedium() rather
    //! than a literal: on a host level every pool is HOST_MEM, yet none of them is a
    //! second medium.
    //!
    //! The complement is what the quota pays for, which the allocator derives rather than
    //! taking: that way no pool can be charged twice or missed.
    [[nodiscard]] TypedVec<PoolGroupIndex, std::vector<PoolIndex>> poolsOfMedium(CacheTier medium) const
    {
        TypedVec<PoolGroupIndex, std::vector<PoolIndex>> ret;
        ret.reserve(mPoolGroups.size());
        for (auto const& pg : mPoolGroups)
        {
            std::vector<PoolIndex> matching;
            for (PoolIndex pool{0}; pool < pg->slotSize().size(); ++pool)
            {
                if (pg->poolMedium(pool) == medium)
                {
                    matching.push_back(pool);
                }
            }
            ret.push_back(std::move(matching));
        }
        return ret;
    }

    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> slotSizeLists() const
    {
        TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> ret;
        ret.reserve(mPoolGroups.size());
        for (auto const& pg : mPoolGroups)
        {
            auto szl = pg->slotSize();
            TypedVec<PoolIndex, size_t> sizes;
            sizes.reserve(szl.size());
            for (auto sz : szl)
                sizes.push_back(sz);
            ret.push_back(std::move(sizes));
        }
        return ret;
    }

    //! Bytes each pool group holds at `slotCounts`, every pool in its own allocator's grain.
    //!
    //! This is the measure the pool ratio speaks in, and the one the allocator divides
    //! against. Measuring a host-backed pool in device grains instead -- they differ by up
    //! to 8192x -- would put the two sides of a rebalance's comparison in different units.
    [[nodiscard]] TypedVec<PoolGroupIndex, size_t> allMediaBytes(
        TypedVec<PoolGroupIndex, SlotCount> const& slotCounts) const
    {
        TypedVec<PoolGroupIndex, size_t> ret(mPoolGroups.size(), 0);
        for (PoolGroupIndex pgIdx{0}; pgIdx < mPoolGroups.size(); ++pgIdx)
        {
            ret[pgIdx] = mPoolGroups[pgIdx]->roundedBytesWith(slotCounts[pgIdx], std::nullopt);
        }
        return ret;
    }

    //! Current ratio list: proportion of bytes per pool group.
    //!
    //! Counts every pool, host-backed ones included -- unlike the quota, which pays for
    //! the dense ones alone. The asymmetry is deliberate: this ratio is projected onto cold
    //! levels, where one pool holds dense and sparse buffers together, and it is what a
    //! rebalance compares its target against. Both sides of that comparison have to measure
    //! the same bytes or it never settles; see "The quota excludes sparse pools; the ratio
    //! counts them" in SPARSE_ATTENTION_DESIGN.md.
    [[nodiscard]] TypedVec<PoolGroupIndex, float> ratioList() const
    {
        TypedVec<PoolGroupIndex, SlotCount> counts(mPoolGroups.size(), 0);
        for (PoolGroupIndex pgIdx{0}; pgIdx < mPoolGroups.size(); ++pgIdx)
        {
            counts[pgIdx] = mPoolGroups[pgIdx]->numSlots();
        }
        auto const bytes = allMediaBytes(counts);
        TypedVec<PoolGroupIndex, float> ret(mPoolGroups.size(), 0.f);
        float total = 0.f;
        for (PoolGroupIndex pgIdx{0}; pgIdx < mPoolGroups.size(); ++pgIdx)
        {
            auto sz = static_cast<float>(bytes[pgIdx]);
            ret[pgIdx] = sz;
            total += sz;
        }
        TLLM_CHECK_DEBUG(total > 0.f);
        for (auto& r : ret)
            r /= total;
        return ret;
    }

    //! Largest quota this level may be resized to, when it has one.
    //!
    //! Unset means unbounded here: GPU and disk levels are limited by the
    //! device and the filesystem rather than by a reservation made up front.
    [[nodiscard]] virtual std::optional<size_t> maxQuota() const noexcept
    {
        return std::nullopt;
    }

    //! Divide `quota` between pool groups by `ratioList`, honouring `minSlots` as a floor,
    //! and `secondBudget` as a second medium's total over a disjoint set of the same pools.
    //!
    //! `slotSizeLists` holds every pool's size; the pools `quota` pays for are those
    //! `secondBudget->pools[pg]` does not name. A slot spans all of them, so one count per
    //! group settles both media at once.
    //!
    //! Both budgets and the floors are kept exactly; the ratio is the only soft bound. The
    //! floors come off the top rather than out of anyone's share, so no division of the rest
    //! can break one, and a group bound by either budget releases what it does not use of
    //! the other. A group named by neither budget for a medium costs that medium nothing.
    //!
    //! The two budgets can only conflict at the floors, and that condition names neither the
    //! ratio nor `quota`. It is therefore a property of the configuration: it is rejected the
    //! first time this runs, and a rebalance -- which changes both of those and none of the
    //! terms in the condition -- cannot begin to fail.
    //!
    //! With `secondBudget` unset, `quota` is the only bound and every pool is charged to it.
    //!
    //! A pool group with a fixed slot count in `fixedSlots` gets exactly that many slots, taken
    //! from both budgets first; the rest is divided among the other groups as above, and the
    //! fixed groups' ratios and floors are ignored. An empty `fixedSlots` makes every group elastic.
    //!
    //! @throws std::runtime_error when the fixed groups and the floors alone exceed either budget.
    static TypedVec<PoolGroupIndex, SlotCount> ratioToSlotCountList(size_t quota,
        TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
        TypedVec<PoolGroupIndex, float> const& ratioList, size_t granularity,
        TypedVec<PoolGroupIndex, SlotCount> const& minSlots,
        std::optional<SecondaryPoolBudget> const& secondBudget = std::nullopt, FixedSlotCounts const& fixedSlots = {});

    //! The pools `quota` pays for: every pool the second budget does not name.
    //!
    //! Derived rather than given, so the two budgets partition the group's pools by
    //! construction -- a pool cannot be charged to both, nor left to neither.
    static TypedVec<PoolGroupIndex, std::vector<PoolIndex>> poolsPaidByQuota(
        TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
        std::optional<SecondaryPoolBudget> const& secondBudget);

    // Distribute grains among the named pools of one pool group.
    // Returns {num_slots, grains_consumed}. `which` must not be empty.
    static std::pair<SlotCount, size_t> grainsToSlots(size_t pgGrains, TypedVec<PoolIndex, size_t> const& slotSizeList,
        std::vector<PoolIndex> const& which, size_t granularity);

    // Minimum grains the named pools of one pool group need for numSlots. Zero for an empty
    // `which`, which is what lets a group with no pool of a medium cost that medium nothing.
    static size_t grainsForSlots(SlotCount numSlots, TypedVec<PoolIndex, size_t> const& slotSizeList,
        std::vector<PoolIndex> const& which, size_t granularity);

protected:
    TypedVec<PoolGroupIndex, std::unique_ptr<PoolGroupBase>> mPoolGroups;
};

class GpuCacheLevelStorage : public CacheLevelStorage
{
public:
    //! Each SlotDesc declares per pool which pools are sparse, and so host-allocated.
    //! `sparseReservation` is passed to every GpuPoolGroup.
    GpuCacheLevelStorage(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
        TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, PooledPhysMemAllocator& physMemAllocator,
        HostMemBackingOptions const& hostOptions = {}, std::optional<size_t> sparseReservation = std::nullopt);

    CacheTier cacheTier() const noexcept override
    {
        return CacheTier::GPU_MEM;
    }

    int numLocalityDomains() const noexcept override
    {
        return mPhysMemAllocator.numLocalityDomains();
    }

    std::vector<HalfOpenRange<size_t>> mappedRanges(PoolGroupIndex pgIdx, PoolIndex poolIdx) const
    {
        return static_cast<GpuPoolGroup const&>(*mPoolGroups.at(pgIdx)).mappedRanges(poolIdx);
    }

private:
    PooledPhysMemAllocator& mPhysMemAllocator;
};

// ---------------------------------------------------------------------------
// ArenaGpuCacheLevelStorage — GPU level for copy-based rebalancing (CoReba).
//
// One VA range, mapped in full at construction and never remapped, holds every
// pool group. Groups are laid out in PoolGroupIndex order, each owning a window
// of arena-relative slot ids; every group's base pointer is the arena start, so
// slot `id` of a group with slot size S is at arenaBase + id * S. A rebalance
// recomputes the windows (computeArenaWindows) and moves blocks out of the parts
// that change owner; base pointers never change.
//
// A group with several pools gives each pool its own window, laid out one after
// another in pool order (computeArenaPoolWindows); pools after the first are
// bound pools (see ArenaGpuSlotPool), so each window moves on its own.
// ---------------------------------------------------------------------------
class ArenaGpuCacheLevelStorage : public CacheLevelStorage
{
public:
    //! arenaBytes must be a multiple of the allocator's physical chunk size.
    //!
    //! A group with a fixed slot count (`fixedSlots`) never resizes, so it does not live in the
    //! arena: it is an ordinary GpuPoolGroup of its own, with slot ids from 0, built as the VMM
    //! path builds it -- host-backed (sparse) pools included, from `hostOptions` and
    //! `sparseReservation`. Only fixed groups may hold sparse pools. The arena holds the other
    //! ("elastic") groups, laid out and moved among themselves; `arenaBytes` is their share of the
    //! quota. At least one group must be elastic.
    ArenaGpuCacheLevelStorage(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList, size_t arenaBytes,
        TypedVec<PoolGroupIndex, float> const& ratioList, TypedVec<PoolGroupIndex, SlotCount> const& minSlots,
        PooledPhysMemAllocator& physMemAllocator, FixedSlotCounts const& fixedSlots = {},
        HostMemBackingOptions const& hostOptions = {}, std::optional<size_t> sparseReservation = std::nullopt,
        bool lanes = false);
    //! Destroys the pool groups before the arena they point into.
    ~ArenaGpuCacheLevelStorage() override;

    CacheTier cacheTier() const noexcept override
    {
        return CacheTier::GPU_MEM;
    }

    //! The arena plus the fixed groups is the quota and cannot change size: every arena byte is
    //! paid for by the GPU tier, whatever share the windows give each group. Pools of another
    //! medium (sparse, host-backed) live only in fixed groups.
    [[nodiscard]] size_t roundedNumBytes(CacheTier medium) const override
    {
        return (medium == CacheTier::GPU_MEM ? mArenaBytes : 0) + fixedBytes(medium);
    }

    [[nodiscard]] std::optional<size_t> maxQuota() const noexcept override
    {
        return mArenaBytes + fixedBytes(CacheTier::GPU_MEM);
    }

    //! Bytes of the arena alone: the one device range the elastic groups live in.
    [[nodiscard]] size_t arenaBytes() const noexcept
    {
        return mArenaBytes;
    }

    //! Whether the group lives in the arena (elastic) rather than in an allocation of its own (fixed).
    [[nodiscard]] bool inArena(PoolGroupIndex pgIdx) const
    {
        return mInArena.at(pgIdx) != 0;
    }

    void destroy() override;

    [[nodiscard]] MemAddress arenaBase() const noexcept
    {
        return mArena.address();
    }

    //! Window of each pool group: its slot ids (pool 0's window).
    [[nodiscard]] TypedVec<PoolGroupIndex, SlotWindow> windows() const;

    //! Window of every pool, in that pool's own ids.
    [[nodiscard]] TypedVec<PoolGroupIndex, TypedVec<PoolIndex, SlotWindow>> poolWindows() const;

    //! The pool windows this arena would get for `ratioList`. Fixed groups keep their windows; the
    //! ratios of the elastic groups are their shares of the arena.
    [[nodiscard]] TypedVec<PoolGroupIndex, TypedVec<PoolIndex, SlotWindow>> computePoolWindows(
        TypedVec<PoolGroupIndex, float> const& ratioList, TypedVec<PoolGroupIndex, SlotCount> const& minSlots) const;

    //! Whether some pool group has more than one pool.
    [[nodiscard]] bool hasBoundPools() const noexcept;

    //! Whether the arena's groups are lane groups (GpuPoolGroup `lanes`, CoReba doc 44).
    [[nodiscard]] bool lanes() const noexcept
    {
        return mLanes;
    }

    //! Incremented whenever a binding of a bound pool may have changed.
    [[nodiscard]] uint64_t bindingVersion() const noexcept
    {
        return mBindingVersion;
    }

    void bumpBindingVersion() noexcept
    {
        ++mBindingVersion;
    }

    //! Split an arena of arenaBytes between pool groups laid out in index order, in proportion
    //! to ratioList (byte shares), giving every group at least minSlots slots.
    //!
    //! Each boundary is snapped to a whole block of the larger of its two neighbours' slot sizes;
    //! the other neighbour's window then stops at its last whole block before (or starts at its
    //! first whole block after) it, so a boundary wastes less than one block of the smaller size.
    //! Because the grid is fixed, a boundary that does not move leaves every block where it was.
    static TypedVec<PoolGroupIndex, SlotWindow> computeArenaWindows(size_t arenaBytes,
        TypedVec<PoolGroupIndex, size_t> const& slotSizes, TypedVec<PoolGroupIndex, float> const& ratioList,
        TypedVec<PoolGroupIndex, SlotCount> const& minSlots);

    //! computeArenaWindows for groups with any number of pools; returns every pool's window.
    //!
    //! With one pool per group this is computeArenaWindows. Otherwise the pools are laid out one
    //! after another, group by group in pool order, each group's byte share split between its
    //! pools in proportion to their slot sizes. A pool starts at its first whole block after its
    //! share begins, and all pools of a group get the same number of slots, the most every one of
    //! them fits before its share ends: a pool wastes under two of its own blocks.
    static TypedVec<PoolGroupIndex, TypedVec<PoolIndex, SlotWindow>> computeArenaPoolWindows(size_t arenaBytes,
        TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizes,
        TypedVec<PoolGroupIndex, float> const& ratioList, TypedVec<PoolGroupIndex, SlotCount> const& minSlots);

    //! Smallest arena for which computeArenaPoolWindows can give every group minSlots slots, for any
    //! ratios (the sum of the per-group floors both layouts pin groups to).
    static size_t minArenaBytes(TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizes,
        TypedVec<PoolGroupIndex, SlotCount> const& minSlots);

    //! Growth direction for the group at pgIdx: away from the boundary that moves.
    static SlotAllocator::Growth growthFor(PoolGroupIndex pgIdx, PoolGroupIndex numPoolGroups) noexcept;

private:
    //! Bytes the fixed groups hold in pools of `medium`.
    [[nodiscard]] size_t fixedBytes(CacheTier medium) const;

    size_t mArenaBytes;
    VirtMem mArena;
    uint64_t mBindingVersion = 0;
    bool mLanes = false;
    TypedVec<PoolGroupIndex, std::uint8_t> mInArena; // not bool: TypedVec wraps std::vector
    std::vector<PoolGroupIndex> mElastic;            // the arena's groups, in layout order
};

class HostCacheLevelStorage : public CacheLevelStorage
{
public:
    HostCacheLevelStorage(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
        TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, std::optional<size_t> maxQuota = std::nullopt,
        HostMemBackingOptions const& options = {});

    CacheTier cacheTier() const noexcept override
    {
        return CacheTier::HOST_MEM;
    }

    //! Always set: an unset configured maxQuota resolves to the host memory the
    //! OS reports, and the pools reserve against that resolved value. Rounded
    //! up to poolSizeGranularity(cacheTier()), which is the quantum quotas are expressed
    //! in, so the configured bound is reachable.
    [[nodiscard]] std::optional<size_t> maxQuota() const noexcept override
    {
        return mMaxQuota;
    }

private:
    HostMemBackingOptions mOptions;
    size_t mMaxQuota = 0;
};

// ---------------------------------------------------------------------------
// ArenaHostCacheLevelStorage — host level for copy-based rebalancing (CoReba).
//
// The host counterpart of ArenaGpuCacheLevelStorage, for groups of one pool (every cold level has one pool per
// group): one host range, committed and registered in full at construction (filled in the background, like a
// host pool) and never resized, holds every pool group in a window of arena-relative slot ids, laid out by
// computeArenaWindows. A rebalance moves the windows and the blocks in the parts that change owner, instead of
// releasing one pool's memory and committing (populating and registering) another's.
//
// The range is registered in units of unitBytes, which no slot size need divide, so a page can straddle two
// registrations; the range is listed with addHostCopySplitRange so that copy-engine copies are split there.
// ---------------------------------------------------------------------------
class ArenaHostCacheLevelStorage : public CacheLevelStorage
{
public:
    //! arenaBytes must be a positive multiple of unitBytes.
    ArenaHostCacheLevelStorage(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList, size_t arenaBytes,
        size_t unitBytes, TypedVec<PoolGroupIndex, float> const& ratioList,
        TypedVec<PoolGroupIndex, SlotCount> const& minSlots, HostMemBackingOptions const& options);
    //! Destroys the pool groups before the arena they point into.
    ~ArenaHostCacheLevelStorage() override;

    CacheTier cacheTier() const noexcept override
    {
        return CacheTier::HOST_MEM;
    }

    //! The arena is the quota and cannot change size. Its pools count in the registration unit, so
    //! poolSizeGranularity(HOST_MEM) is the unit.
    [[nodiscard]] size_t roundedNumBytes(CacheTier medium) const override
    {
        return medium == CacheTier::HOST_MEM ? mArenaBytes : 0;
    }

    [[nodiscard]] std::optional<size_t> maxQuota() const noexcept override
    {
        return mArenaBytes;
    }

    void destroy() override;

    [[nodiscard]] MemAddress arenaBase() const noexcept
    {
        return mArena.address();
    }

    //! Window of each pool group.
    [[nodiscard]] TypedVec<PoolGroupIndex, SlotWindow> windows() const;

    //! The windows this arena would get for `ratioList` (computeArenaWindows).
    [[nodiscard]] TypedVec<PoolGroupIndex, SlotWindow> computeWindows(
        TypedVec<PoolGroupIndex, float> const& ratioList, TypedVec<PoolGroupIndex, SlotCount> const& minSlots) const;

    //! Registration unit for an arena of a host tier whose own commit unit is tierUnitBytes: large, so that
    //! few pages straddle a unit and the arena needs few registrations, and under the per-call pinning limit.
    static size_t arenaUnitBytes(size_t tierUnitBytes) noexcept;

private:
    size_t mArenaBytes;
    HostMem mArena;
    bool mSplitRangeAdded = false;
};

class DiskCacheLevelStorage : public CacheLevelStorage
{
public:
    DiskCacheLevelStorage(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
        TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, std::string directory);

    CacheTier cacheTier() const noexcept override
    {
        return CacheTier::DISK;
    }

    std::string const& directory() const noexcept
    {
        return mDirectory;
    }

private:
    std::string mDirectory;
};

//! A level whose slots are memory other processes donate, reached through one client (remoteMem.h).
class RemoteCacheLevelStorage : public CacheLevelStorage
{
public:
    RemoteCacheLevelStorage(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
        TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, SharedPtr<RemoteMemClient> client);

    CacheTier cacheTier() const noexcept override
    {
        return CacheTier::REMOTE;
    }

    [[nodiscard]] RemoteMemClient& client() const noexcept
    {
        return *mClient;
    }

    //! The remote slots of one pool.
    [[nodiscard]] RemoteRange& remoteRange(PoolGroupIndex pgIdx, PoolIndex poolIdx) const;

private:
    SharedPtr<RemoteMemClient> mClient;
};

// Factory: create appropriate CacheLevelStorage for a given tier config.
// `sparseReservation` applies to a GPU tier only; see GpuPoolGroup. `remoteClient` is required by, and only used for,
// a remote tier: the client of its rendezvous directory.
std::unique_ptr<CacheLevelStorage> createCacheLevelStorage(CacheTierConfig const& tierCfg,
    TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList, TypedVec<PoolGroupIndex, SlotCount> const& slotCountList,
    PooledPhysMemAllocator* gpuPhysMemAllocator = nullptr, HostMemBackingOptions const& options = {},
    std::optional<size_t> sparseReservation = std::nullopt, SharedPtr<RemoteMemClient> remoteClient = nullptr);

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
