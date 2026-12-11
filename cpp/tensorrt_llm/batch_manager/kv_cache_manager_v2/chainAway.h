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

// Moving a committed chain's full-attention pages away and back (disaggregated hand-off "move" instead of "copy").
//
// A context server that has handed a prompt's KV cache to a generation server can release its own copy of the
// chain's full-attention (FA) pages while the generation server decodes, and take the bytes back when decoding
// ends. ChainAwayHandle does both halves on one committed chain:
//   - away(): releases the FA pages of the chain's unshared, idle suffix without the eviction side effects of a
//     drop (no subtree removal, no KV-cache event). The blocks stay in the radix tree, marked with the handle's
//     tag, with every windowed (SWA, draft) page untouched.
//   - land(): installs returned pages into the marked blocks as most-recently-used committed pages.
//   - abandon(): gives up on the return; marks are cleared and empty tails pruned.
// ReturnSlotReserve keeps a small set of free GPU slots of the FA pool group so that a return destination can be
// taken from any thread without the API lock; ReturnDestination owns the slots of one return until they are
// landed, given back or quarantined.

#pragma once

#include "kv_cache_manager_v2/blockRadixTree.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/lifeCycleRegistry.h"
#include "kv_cache_manager_v2/storage/config.h"
#include "kv_cache_manager_v2/storage/core.h"
#include "kv_cache_manager_v2/utils/cudaEvent.h"
#include "kv_cache_manager_v2/utils/sharedPtr.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

class ChainDemoteHandle;
class KvCacheManager;
class ReturnSlotReserve;
class StorageManager;

//! The single non-sparse, unwindowed attention life cycle, when the model has exactly one and no SSM or sparse
//! life cycle; nullopt otherwise (the hand-off move is then unsupported).
[[nodiscard]] std::optional<LifeCycleId> moveableFullAttentionLifeCycle(LifeCycleRegistry const& lifeCycles);

// ---------------------------------------------------------------------------
// ReturnDestination — the slots one return writes into, one per block ordinal.
//
// Owned by one thread at a time (hand it over through a queue). The slots carry their ready events: the release of
// the page a slot came from, or the eviction that freed it, may still be in flight, so a writer must either wait for
// pagesReady() or order its copy after waitInStream(). Destroying an unconsumed destination quarantines its slots
// (never reused) because a writer may still be storing into them.
// ---------------------------------------------------------------------------
class ReturnDestination
{
public:
    ReturnDestination(std::shared_ptr<KvCacheManager> manager, LifeCycleId lifeCycle, CacheLevel level,
        std::vector<int> ordinals, std::vector<Slot> slots, std::weak_ptr<ReturnSlotReserve> reserve);
    ~ReturnDestination();

    ReturnDestination(ReturnDestination const&) = delete;
    ReturnDestination& operator=(ReturnDestination const&) = delete;

    [[nodiscard]] CacheLevel level() const noexcept
    {
        return mLevel;
    }

    [[nodiscard]] LifeCycleId lifeCycle() const noexcept
    {
        return mLifeCycle;
    }

    //! Block ordinal per slot, in the order the caller asked for.
    [[nodiscard]] std::vector<int> const& ordinals() const noexcept
    {
        return mOrdinals;
    }

    [[nodiscard]] int numSlots() const noexcept
    {
        return static_cast<int>(mSlots.size());
    }

    //! True when the slots were taken from a ReturnSlotReserve.
    [[nodiscard]] bool fromReserve() const noexcept
    {
        return mFromReserve;
    }

    //! Base page index per slot (the numbering of KvCache::getBasePageIndices for the FA layer group).
    [[nodiscard]] std::vector<int> basePageIndices() const;

    //! Every slot's ready event has completed.
    [[nodiscard]] bool pagesReady() const;

    //! Number of slots whose ready event is still pending.
    [[nodiscard]] int numPendingEvents() const;

    //! Make `stream` wait for every pending slot event.
    void waitInStream(CudaStream stream) const;

    //! Address of each slot's buffer `poolIndex` at this destination's level. Takes the shared API lock.
    [[nodiscard]] std::vector<MemAddress> slotAddresses(PoolIndex poolIndex) const;

private:
    friend class ChainAwayHandle;
    friend class ReturnSlotReserve;

    std::shared_ptr<KvCacheManager> mManager;
    LifeCycleId mLifeCycle;
    CacheLevel mLevel;
    std::vector<int> mOrdinals;
    std::vector<Slot> mSlots;
    std::weak_ptr<ReturnSlotReserve> mReserve;
    bool mFromReserve;
};

// ---------------------------------------------------------------------------
// ReturnSlotReserve — free GPU slots of the FA pool group set aside for returns.
//
// Lock order: API lock, then the reserve mutex. The reserve mutex is a leaf: it is held only around list operations,
// never across allocation, eviction, a callback, an event emission or the acquisition of the API lock. take() and
// stats() take only the reserve mutex, so they never wait for the API lock.
//
// `owned` (free + granted slots) changes only on the thread that drives the manager (feeds from away(), refill(),
// lands, quarantines), never in take(); the amount refill() allocates is therefore a function of that thread's
// sequence of calls.
// ---------------------------------------------------------------------------
struct ReturnSlotReserveStats
{
    SlotCount target = 0;
    SlotCount owned = 0;
    SlotCount free = 0;
    SlotCount freeReady = 0;
    SlotCount granted = 0;
    SlotCount quarantined = 0;
    uint64_t takes = 0;
    uint64_t takeMisses = 0;
    uint64_t fedByAway = 0;
    uint64_t refilled = 0;
    uint64_t released = 0;
    uint64_t landed = 0;
    uint64_t givenBack = 0;
    uint64_t droppedUnconsumed = 0;
};

class ReturnSlotReserve : public std::enable_shared_from_this<ReturnSlotReserve>
{
public:
    ReturnSlotReserve(KvCacheManager& manager, LifeCycleId lifeCycle, SlotCount targetSlots);
    ~ReturnSlotReserve();

    ReturnSlotReserve(ReturnSlotReserve const&) = delete;
    ReturnSlotReserve& operator=(ReturnSlotReserve const&) = delete;

    //! Top `owned` up to the target with normal allocation (may evict), or release free slots above it. Takes the
    //! API lock. Returns the change of `owned`.
    SlotCount refill();

    //! One slot per entry of `ordinals` from the free list, or nullptr (nothing taken) when short. With
    //! `requireReady` only slots whose ready event has completed are handed out; with `preferRuns` the lowest slot
    //! ids are taken. Reserve mutex only.
    [[nodiscard]] std::unique_ptr<ReturnDestination> take(
        std::vector<int> const& ordinals, bool requireReady, bool preferRuns);

    //! Every writer of `dest` has finished: its slots go back to the free list (reserve slots) or their pool.
    void giveBack(ReturnDestination& dest);

    //! A writer of `dest` may still be storing: its slots are kept aside and never reused until shutdown.
    void quarantine(ReturnDestination& dest);

    [[nodiscard]] ReturnSlotReserveStats stats() const;

    [[nodiscard]] SlotCount deficit() const;

    [[nodiscard]] SlotCount target() const;

    void setTarget(SlotCount targetSlots);

    [[nodiscard]] LifeCycleId lifeCycle() const noexcept
    {
        return mLifeCycle;
    }

    // ---- Internal: callers hold the API lock exclusively. ----

    //! Absorb a released GPU slot while `owned` is below the target. Returns false (slot untouched) otherwise.
    bool feedLocked(Slot& slot);

    //! `numSlots` granted slots became committed pages.
    void noteLandedLocked(SlotCount numSlots);

    //! Granted slots that were not landed go back to the free list.
    void takeBackLocked(std::vector<Slot>&& slots);

    //! Slots of a destroyed, unconsumed destination.
    void absorbDroppedLocked(std::vector<Slot>&& slots);

private:
    std::shared_ptr<KvCacheManager> mManager;
    LifeCycleId mLifeCycle;
    PoolGroupIndex mPoolGroup;

    struct Quarantined
    {
        CacheLevel level;
        Slot slot;
    };

    mutable std::mutex mMutex;
    std::vector<Slot> mFree;
    std::vector<Quarantined> mQuarantine;
    SlotCount mTarget;
    SlotCount mOwned{0};
    SlotCount mGranted{0};
    ReturnSlotReserveStats mCounters;
};

// ---------------------------------------------------------------------------
// ChainAwayHandle — one committed chain whose FA pages may be released and later returned.
//
// Holds weak references to the chain's tree blocks in ordinal order and, per ordinal, the token count and priority
// of the FA page it released. Every method takes the API lock exclusively (WeakPtr::lock() touches non-atomic
// refcounts). Destroying a handle with blocks still away clears their marks (abandon()).
// ---------------------------------------------------------------------------
struct ChainAwayResult
{
    int planBlocks = 0;                    // live, attached blocks referenced by the handle
    int firstAwayOrdinal = -1;             // first released ordinal; -1 when nothing was released
    int awayBlocks = 0;
    std::array<int, 4> awayPagesByLevel{}; // released FA pages per cache level (levels >= 3 counted in [3])
    int slotsToReserve = 0;                // released GPU slots moved into the reserve
    int keptSharedBlocks = 0;              // a child outside the chain, or above a kept block
    int keptHeldBlocks = 0;                // some page of the block is HELD or LOCKED
    int keptMissingBlocks = 0;             // no FA page, a planned drop on it, or a store-level page
    int ignoredPartialLeafSiblings = 0;    // non-full leaf children not counted as sharers
};

struct ChainLandResult
{
    int landed = 0;
    int skippedNotAway = 0;   // not due any more (another request filled the slot, or never released)
    int skippedOrphan = 0;    // the block left the tree while away
    int skippedLastBlock = 0; // the last block's token count disagrees with the returned one
    int slotsBack = 0;        // slots returned to the reserve or their pool
    int refreshedPages = 0;   // windowed pages of the chain moved to the most-recently-used end
    int stillAway = 0;        // ordinals still due after this land (refilled ones are dropped from the handle)
};

struct ChainTouchResult
{
    int planBlocks = 0;     // attached blocks the handle still references
    int touchedPages = 0;   // FA pages moved to the most-recently-used end
    int refreshedPages = 0; // windowed pages of the chain moved to that end
};

class ChainAwayHandle
{
public:
    enum class State : int
    {
        kPlanned = 0,
        kAway = 1,
        kLanded = 2,
        kDropped = 3,
        kReleased = 4,
    };

    ChainAwayHandle(
        KvCacheManager& manager, std::vector<SharedPtr<Block>> const& blocks, LifeCycleId lifeCycle, uint64_t tag);
    ~ChainAwayHandle();

    ChainAwayHandle(ChainAwayHandle const&) = delete;
    ChainAwayHandle& operator=(ChainAwayHandle const&) = delete;

    //! kPlanned -> kAway (or kReleased when nothing is releasable). A block is releasable when no page in it is
    //! HELD or LOCKED, its FA page is present, scheduled for eviction, not at the store level and has no planned
    //! drop (windowed pages may carry planned drops: those plans never cover FA pages), and every child is the
    //! next releasable block of this chain or, with `relaxPartialLeaves`, a non-full leaf. Releasable blocks form
    //! a suffix; the FA pages of its ordinals in [minOrdinal, endOrdinal) (endOrdinal < 0: the whole chain) are
    //! released. A released GPU slot keeps the page's ready event and goes into `reserve` while it is below its
    //! target, else back to the pool. No KV-cache event is emitted.
    ChainAwayResult away(int minOrdinal, int endOrdinal, ReturnSlotReserve* reserve, bool relaxPartialLeaves);

    //! Ordinals still due (marked by this handle, attached to the tree, not refilled by another request); sorted.
    [[nodiscard]] std::vector<int> awayOrdinals() const;

    //! One fresh slot per ordinal at `level` for the FA life cycle (may evict). nullptr on OutOfPagesError.
    [[nodiscard]] std::unique_ptr<ReturnDestination> prepareReturn(CacheLevel level, std::vector<int> const& ordinals);

    //! Install `dest`'s slots into the marked blocks as committed pages with their recorded token count and
    //! priority, scheduled at the most-recently-used end, and move the chain's windowed pages to that end too.
    //! `copyStream`, when given, is the stream that wrote the bytes: the pages' ready event is recorded on it.
    //! `lastBlockValid` (>= 0) is checked against the recorded count of the last block of the chain; a mismatch
    //! skips that block. A block another request refilled is skipped; a shorter page there is superseded. Slots not
    //! landed go back to `reserve` (reserve slots) or their pool. Consumes `dest`.
    ChainLandResult land(
        ReturnDestination& dest, std::optional<CudaStream> copyStream, int lastBlockValid, ReturnSlotReserve* reserve);

    //! Clear the marks still held, prune empty tails, -> kDropped. Returns blocks un-marked.
    int abandon();

    //! Age the chain as if it had just landed, without landing anything: move the FA pages at ordinals in
    //! [fromOrdinal, endOrdinal) (endOrdinal < 0: to the chain's end) and then every windowed page of the attached
    //! blocks to the most-recently-used end of their levels, in the order land() schedules them. Only droppable
    //! pages scheduled for eviction move; nothing is allocated, freed, marked or unmarked, and the state does not
    //! change. Used on a pipeline stage that kept (or already landed) its copy of a chain when the first stage
    //! lands it, so that every stage's LRU order ages the chain from the same instant. A handle that references
    //! no block (released, or nothing was releasable) touches nothing.
    ChainTouchResult touch(int fromOrdinal, int endOrdinal);

    //! Idle child-chain demotion re-plan: a ChainDemoteHandle over the FA pages present at ordinals >= fromBlock;
    //! nullptr if none.
    [[nodiscard]] std::unique_ptr<ChainDemoteHandle> planChainDemote(int fromBlock) const;

    //! kPlanned -> kReleased; no page is touched.
    void release();

    [[nodiscard]] State state() const noexcept;

    [[nodiscard]] uint64_t tag() const noexcept
    {
        return mTag;
    }

    [[nodiscard]] int numBlocks() const noexcept
    {
        return static_cast<int>(mEntries.size());
    }

    [[nodiscard]] int firstAwayOrdinal() const noexcept;

    //! The recorded token count of ordinal `ordinal` when it was released, or -1.
    [[nodiscard]] int awayTokenCount(int ordinal) const;

private:
    struct Entry
    {
        WeakPtr<Block> block;
        int numTokens = 0;
        Priority priority = kPriorityDefault;
        bool away = false;
    };

    //! The ordinal of `entry` still waits for this handle's return: it is marked by this handle and its slot does not
    //! hold a page covering the recorded token count. A block another request filled (Block::replacePage clears the
    //! mark) is not due. Caller holds the API lock.
    [[nodiscard]] bool returnDueLocked(Block const& block, Entry const& entry) const;

    //! Locked blocks of the attached prefix of the chain. Caller holds the API lock.
    std::vector<SharedPtr<Block>> lockAttachedPrefix() const;

    int abandonLocked();

    //! Move the droppable, scheduled windowed pages of `blocks` to the most-recently-used end. Caller holds the API
    //! lock exclusively. Returns the pages moved.
    int refreshWindowedLocked(StorageManager& storage, std::vector<SharedPtr<Block>> const& blocks) const;

    std::shared_ptr<KvCacheManager> mManager;
    LifeCycleId mLifeCycle;
    uint64_t mTag;
    // Written under the exclusive API lock; atomic so that state() and firstAwayOrdinal() need no lock.
    std::atomic<State> mState{State::kPlanned};
    std::atomic<int> mFirstAwayOrdinal{-1};
    std::vector<Entry> mEntries;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
