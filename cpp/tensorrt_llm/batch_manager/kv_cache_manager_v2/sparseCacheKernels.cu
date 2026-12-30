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

#include "sparseCacheKernels.h"

#include "exceptions.h"

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"

#include <cassert>

#include <cub/cub.cuh>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{

//! Enforce a precondition that correct use cannot violate. A debug build names the condition.
#define KVCM2_SPARSE_REQUIRE(cond)                                                                                     \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            assert(!"KVCM2 sparse invariant violated: " #cond);                                                        \
            __trap();                                                                                                  \
        }                                                                                                              \
    } while (0)

//! Threads a copy, out-index or flush-list CTA takes. The resolve is templated on its own
//! width instead; see sparseResolveThreads().
constexpr int kThreads = 256;
//! The two widths the resolve is instantiated at. Nothing wider was ever faster at any
//! shape measured, and the narrow one must still cover the eviction histogram.
constexpr int kResolveThreadsNarrow = 256;
constexpr int kResolveThreadsWide = 512;
constexpr uint32_t kWarpSize = 32;
constexpr int32_t kWarpsPerCopyCta = kThreads / static_cast<int>(kWarpSize);
//! kBadPageIndex as a plain int32, since device code cannot use the strong typedef.
constexpr int32_t kBadPageIndexValue = kBadPageIndex.value();

//! A lease's metadata block: one SparseEntry word per entry.
//!
//! Every lease of a life cycle is the same size, so the block is arithmetic from the
//! arena's base -- the same addressing cells already use, which is why a row publishes an
//! index rather than the pointers it would imply.
__device__ inline uint32_t* leaseMetadata(SparseArenaView const& arena, SparseLeaseIndex lease)
{
    return reinterpret_cast<uint32_t*>(arena.metadataBase + static_cast<uint64_t>(lease.value()) * arena.leaseStride);
}

//! A lease's validity bytes: one per entry, one bit per chunk of the unit the entry holds.
__device__ inline uint8_t* leaseValid(SparseArenaView const& arena, SparseLeaseIndex lease)
{
    return reinterpret_cast<uint8_t*>(
        arena.metadataBase + static_cast<uint64_t>(lease.value()) * arena.leaseStride + arena.validOffset);
}

//! What the resolve knows about an entry while it is choosing victims.
constexpr uint8_t kFlagEvictable = 0; //!< Not selected this step and holding no in-flight unit.
constexpr uint8_t kFlagMatched = 1;   //!< Selected this step, so its unit stays and its age resets.
constexpr uint8_t kFlagHeld = 2;      //!< Holding in-flight data, which only this entry has.

//! Buckets the eviction histogram takes, which is the whole range of SparseEntry::staleness.
constexpr int32_t kAgeBuckets = 256;
//! The bucket a free entry falls in. No resident entry reaches it, so the free ones are
//! always given away before any unit is evicted.
constexpr int32_t kStalest = kAgeBuckets - 1;

using BlockScan = cub::BlockScan<int32_t, kThreads>;

__host__ __device__ inline size_t alignUp16(size_t bytes) noexcept
{
    return (bytes + 15U) & ~static_cast<size_t>(15U);
}

//! Byte offsets of the shared-memory regions one resolve CTA carves. Computed identically
//! on the host, which sizes the launch, and in the kernel, which carves it. Every region is
//! 16-byte aligned: flag is a byte array, so an unaligned int32 region after it faults.
struct SmemLayout
{
    size_t keys = 0;
    size_t slots = 0;
    size_t entry = 0;
    size_t flag = 0;
    size_t valid = 0;
    size_t missIdx = 0;
    size_t missOrd = 0;
    size_t missMask = 0;
    size_t partSlot = 0;
    size_t partNeed = 0;
    size_t hist = 0;
    size_t total = 0;
};

//! One-chunk multi-position serving batches have no chunk masks and keep every resident
//! entry whole. Single-position and multi-chunk layouts track per-chunk validity bytes.
__host__ __device__ [[nodiscard]] constexpr bool sparseResolveTracksValidity(
    bool hasMultipleChunks, int32_t maxInFlightUnits) noexcept
{
    return hasMultipleChunks || maxInFlightUnits <= 1;
}

//! @param required Length of the virtual list the probe walks: in-flight units first,
//! then the selection.
__host__ __device__ inline SmemLayout smemLayout(
    int32_t tableSize, int32_t entries, int32_t required, bool trackValidity) noexcept
{
    SmemLayout layout;
    size_t offset = 0;
    layout.keys = offset;
    offset = alignUp16(offset + sizeof(uint32_t) * static_cast<size_t>(tableSize));
    layout.slots = offset;
    offset = alignUp16(offset + sizeof(uint16_t) * static_cast<size_t>(tableSize));
    layout.entry = offset;
    offset = alignUp16(offset + sizeof(uint32_t) * static_cast<size_t>(entries));
    layout.flag = offset;
    offset = alignUp16(offset + sizeof(uint8_t) * static_cast<size_t>(entries));
    layout.missIdx = offset;
    offset = alignUp16(offset + sizeof(uint16_t) * static_cast<size_t>(required));
    layout.missOrd = offset;
    offset = alignUp16(offset + sizeof(int32_t) * static_cast<size_t>(required));
    if (trackValidity)
    {
        layout.valid = offset;
        offset = alignUp16(offset + sizeof(uint8_t) * static_cast<size_t>(entries));
        layout.missMask = offset;
        offset = alignUp16(offset + sizeof(uint8_t) * static_cast<size_t>(required));
        layout.partSlot = offset;
        offset = alignUp16(offset + sizeof(uint16_t) * static_cast<size_t>(required));
        layout.partNeed = offset;
        offset = alignUp16(offset + sizeof(uint8_t) * static_cast<size_t>(required));
    }
    layout.hist = offset;
    offset = alignUp16(offset + sizeof(int32_t) * static_cast<size_t>(kAgeBuckets));
    layout.total = offset;
    return layout;
}

//! At least one empty bucket and at most two-thirds occupancy. The caller
//! bounds required by the 16-bit slot range before any additions or shifts.
[[nodiscard]] constexpr int32_t probeCapacity(int32_t required) noexcept
{
    int32_t const value = required + required / 2 + 1;
    int32_t result = 1;
    while (result < value)
    {
        result <<= 1;
    }
    return result;
}

//! Programmatic dependent launch, where the hardware has it.
//!
//! Both calls are hints, not contracts: a wait with no launch dependency returns at once,
//! and a release with no dependent kernel does nothing. So a kernel carrying them is correct
//! whether or not its launch enrolled in PDL, and compiling them out below Hopper only falls
//! back to ordinary stream ordering.
__device__ inline void gridDependencyWait()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

//! Let a dependent grid start. Only sound once everything it reads from this one is written.
__device__ inline void gridDependencyRelease()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

//! Fibonacci hashing. Unit ordinals are small and dense, and identity hashing turns a dense
//! run into one long probe chain.
__device__ inline uint32_t slotOf(int32_t key, uint32_t mask) noexcept
{
    return (static_cast<uint32_t>(key) * 0x9E3779B1U) & mask;
}

constexpr int32_t kMaxTableOrdinal = SparseCacheConfig::kMaxUnitOrdinal;
constexpr int32_t kMaxTableSlot = SparseCacheConfig::kMaxCacheEntries;
static_assert(kMaxTableOrdinal < SparseEntry::kFreeOrdinal);
static_assert(kMaxTableSlot < UINT16_MAX);

//! Separate keys and slots preserve the full ordinal without a wide CAS.
//! A CTA barrier separates inserts, unique resident publication and lookup.
struct QueryTable
{
    uint32_t* keys;
    uint16_t* slots;

    __device__ void clear(int32_t position) const
    {
        keys[position] = UINT32_MAX;
        slots[position] = UINT16_MAX;
    }

    __device__ uint32_t find(int32_t ordinal, uint32_t mask) const
    {
        uint32_t pos = slotOf(ordinal, mask);
        while (keys[pos] != UINT32_MAX && keys[pos] != static_cast<uint32_t>(ordinal))
        {
            pos = (pos + 1U) & mask;
        }
        return pos;
    }

    __device__ void insert(int32_t ordinal, uint32_t mask) const
    {
        uint32_t pos = slotOf(ordinal, mask);
        auto const key = static_cast<uint32_t>(ordinal);
        while (true)
        {
            uint32_t const old = atomicCAS(keys + pos, UINT32_MAX, key);
            if (old == UINT32_MAX || old == key)
            {
                return;
            }
            pos = (pos + 1U) & mask;
        }
    }

    __device__ bool publish(int32_t ordinal, int32_t slot, uint32_t mask) const
    {
        auto const pos = find(ordinal, mask);
        if (keys[pos] == UINT32_MAX)
        {
            return false;
        }
        slots[pos] = static_cast<uint16_t>(slot);
        return true;
    }

    __device__ int32_t lookup(int32_t ordinal, uint32_t mask) const
    {
        uint16_t const slot = slots[find(ordinal, mask)];
        return slot == UINT16_MAX ? kNoSparseSlot : static_cast<int32_t>(slot);
    }
};

//! Bits of the prepare-write reduction key given to the entry index, the rest to the
//! staleness plus one -- so that zero is a key no candidate produces and can stand for a
//! block that found none.
constexpr uint32_t kVictimSlotBits = 23;
constexpr uint32_t kVictimSlotMask = (1U << kVictimSlotBits) - 1U;

__device__ inline uint32_t victimKey(uint32_t staleness, int32_t slot) noexcept
{
    return ((staleness + 1U) << kVictimSlotBits) | static_cast<uint32_t>(slot);
}

//! Reserve the in-flight span without building a selection probe index.
__global__ __launch_bounds__(kThreads) void sparsePrepareWriteKernel(SparseResolveArgs args)
{
    int32_t const row = static_cast<int32_t>(blockIdx.x);
    gridDependencyWait();
    if (args.includePartialUnits && threadIdx.x == 0)
    {
        args.work.row[row] = row;
        args.work.ordinal[row] = 0;
        args.work.slot[row] = kNoSparseSlot;
    }
    SparseLeaseIndex const lease = args.leases[row];
    if (lease == kNoSparseLease)
    {
        return;
    }

    int32_t const historyUnits = args.historyTokens[row] / args.unitTokens;
    int32_t const capacityUnits
        = sparseUnitsReached(args.capacityTokens[row], args.unitTokens, args.includePartialUnits);
    int32_t const inFlight = capacityUnits - historyUnits;
    KVCM2_SPARSE_REQUIRE(inFlight >= 0 && inFlight <= args.maxInFlightUnits);
    KVCM2_SPARSE_REQUIRE(capacityUnits <= kMaxTableOrdinal + 1);
    auto* slots = args.inFlightSlot + static_cast<ptrdiff_t>(row) * args.maxInFlightUnits;
    if (threadIdx.x == 0)
    {
        args.missCount[row] = 0;
    }
    for (int32_t i = inFlight + static_cast<int32_t>(threadIdx.x); i < args.maxInFlightUnits; i += kThreads)
    {
        slots[i] = kNoSparseSlot;
    }
    if (inFlight == 0)
    {
        return;
    }

    int32_t const entries = args.arena.entriesPerSelection;
    auto const stepAge = static_cast<uint32_t>(*args.stepAge);
    bool const rebase = SparseEntry::rebaseDue(stepAge);
    auto* entry = leaseMetadata(args.arena, lease) + static_cast<ptrdiff_t>(args.selectionSlot) * entries;
    using Reduce = cub::BlockReduce<uint32_t, kThreads>;
    __shared__ typename Reduce::TempStorage temp;

    // Protect every ordinal at or above the watermark, including slots reserved
    // by earlier iterations or by a verification step still awaiting its flush.
    for (int32_t i = 0; i < inFlight; ++i)
    {
        int32_t const target = historyUnits + i;
        uint32_t match = 0;
        uint32_t stalest = 0;
        for (int32_t s = static_cast<int32_t>(threadIdx.x); s < entries; s += kThreads)
        {
            uint32_t word = entry[s];
            if (rebase && i == 0)
            {
                word = SparseEntry::rebase(word, stepAge);
                entry[s] = word;
            }
            int32_t const ordinal = SparseEntry::ordinal(word);
            if (ordinal == target)
            {
                match = static_cast<uint32_t>(s) + 1U;
            }
            else if (ordinal < historyUnits)
            {
                auto const staleness
                    = ordinal < 0 ? static_cast<uint32_t>(kStalest) : SparseEntry::staleness(word, stepAge);
                stalest = max(stalest, victimKey(staleness, s));
            }
        }
        uint32_t const victim = Reduce(temp).Reduce(stalest, cuda::maximum<>{});
        __syncthreads();
        uint32_t const matched = Reduce(temp).Reduce(match, cuda::maximum<>{});
        if (threadIdx.x == 0)
        {
            // The reservation covers a full selection plus every in-flight unit, so a candidate
            // exists whenever the unit is not already held.
            KVCM2_SPARSE_REQUIRE(matched != 0 || victim != 0);
            auto const slot = static_cast<int32_t>(matched != 0 ? matched - 1U : (victim & kVictimSlotMask));
            entry[slot]
                = SparseEntry::pack(SparseEntry::usedByte(stepAge, matched != 0), static_cast<uint32_t>(target));
            // The model writes this unit through every chunk, and a restored prefix is copied
            // through every chunk, so the cell is complete either way.
            leaseValid(args.arena, lease)[static_cast<ptrdiff_t>(args.selectionSlot) * entries + slot]
                = static_cast<uint8_t>(args.arena.fullChunkMask());
            slots[i] = slot;
            // A newly reserved growing unit restores the host prefix its history already reached.
            if (i == 0 && matched == 0 && args.includePartialUnits && args.historyTokens[row] % args.unitTokens != 0)
            {
                args.work.ordinal[row] = historyUnits;
                args.work.slot[row] = slot;
                args.missCount[row] = 1;
            }
        }
        // Publish the chosen slot before reusing the reduction storage and rescanning.
        __syncthreads();
    }
}

//! One CTA per request row of the resolved selection.
//!
//! Shared memory is carved by hand because the probe index is sized at launch; see
//! SmemLayout for the regions and their alignment.
//!
//! `kResolveThreads` is chosen per shape by sparseResolveThreads(): every pass but the probe is a
//! stride loop over the resident set, so a wider CTA shortens the kernel wherever a
//! multiprocessor has the room to hold more warps of it.
template <int kResolveThreads>
__global__ __launch_bounds__(kResolveThreads) void sparseResolveKernel(SparseResolveArgs args, int32_t tableSize)
{
    // The threshold search below gives one thread to each histogram bucket.
    static_assert(kResolveThreads >= kAgeBuckets, "A resolve CTA must cover the eviction histogram");
    using Scan = cub::BlockScan<int32_t, kResolveThreads>;
    extern __shared__ __align__(16) unsigned char smem[];
    int32_t const selection = args.selectionSlot;
    int32_t const row = static_cast<int32_t>(blockIdx.x);
    int32_t const entries = args.arena.entriesPerSelection;
    int32_t const width = args.selectionWidth;
    uint32_t const mask = static_cast<uint32_t>(tableSize) - 1U;
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    bool const trackValidity
        = sparseResolveTracksValidity(args.arena.unitChunks > 1 || args.trackValidity, args.maxInFlightUnits);
    SmemLayout const layout = smemLayout(tableSize, entries, args.maxInFlightUnits + width, trackValidity);
    if (args.workspace == nullptr)
    {
        // Shared memory is CTA-private, so clearing it overlaps an early-releasing predecessor.
        QueryTable const smemTable{
            reinterpret_cast<uint32_t*>(smem + layout.keys), reinterpret_cast<uint16_t*>(smem + layout.slots)};
        for (int32_t i = tid; i < tableSize; i += kResolveThreads)
        {
            smemTable.clear(i);
        }
        auto* const smemHist = reinterpret_cast<int32_t*>(smem + layout.hist);
        for (int32_t b = tid; b < kAgeBuckets; b += kResolveThreads)
        {
            smemHist[b] = 0;
        }
    }
    // The preceding grid may own the selected indices, published inputs, or the shared workspace.
    gridDependencyWait();
    SparseLeaseIndex const lease = args.leases[row];
    if (lease == kNoSparseLease)
    {
        // A free row, or a member that has suspended and given its reservation back. Its
        // outputs keep whatever the caller initialised them to.
        return;
    }
    auto const stepAge = static_cast<uint32_t>(*args.stepAge);
    bool const rebase = SparseEntry::rebaseDue(stepAge);

    int32_t const historyUnits = args.historyTokens[row] / args.unitTokens;
    int32_t const capacityUnits
        = sparseUnitsReached(args.capacityTokens[row], args.unitTokens, args.includePartialUnits);
    int32_t const copyableUnits
        = sparseUnitsReached(args.historyTokens[row], args.unitTokens, args.includePartialUnits);
    int32_t const inFlight = capacityUnits - historyUnits;
    // resize() rejects a gap wider than the cache can pin, so the check cannot fire.
    KVCM2_SPARSE_REQUIRE(inFlight >= 0 && inFlight <= args.maxInFlightUnits);
    // The probe walks one virtual list: the in-flight units, which must be resident before
    // the selection takes any victim, then the selection itself.
    KVCM2_SPARSE_REQUIRE(capacityUnits <= kMaxTableOrdinal + 1);
    int32_t const required = inFlight + width;

    auto* const base = args.workspace ? args.workspace + static_cast<size_t>(row) * args.workspaceStride : smem;
    QueryTable const table{
        reinterpret_cast<uint32_t*>(base + layout.keys), reinterpret_cast<uint16_t*>(base + layout.slots)};
    auto* entryCache = reinterpret_cast<uint32_t*>(base + layout.entry);
    auto* flag = base + layout.flag;
    auto* validCache = base + layout.valid;
    auto* missIdx = reinterpret_cast<uint16_t*>(base + layout.missIdx);
    auto* missOrd = reinterpret_cast<int32_t*>(base + layout.missOrd);
    auto* missMask = base + layout.missMask;
    auto* partSlot = reinterpret_cast<uint16_t*>(base + layout.partSlot);
    auto* partNeed = base + layout.partNeed;
    auto* hist = reinterpret_cast<int32_t*>(base + layout.hist);
    // Every chunk of a unit, which is what an in-flight unit and an unmasked selection read.
    auto const chunkFull = static_cast<uint8_t>(args.arena.fullChunkMask());

    __shared__ typename Scan::TempStorage temp;
    __shared__ int32_t numMiss;
    __shared__ int32_t numCopy;
    __shared__ int32_t numResolved;
    //! Resident units that lack chunks the selection reads, and the chunk copies the call asks for.
    __shared__ int32_t numPartial;
    __shared__ int32_t numSlices;
    //! Misses with a copy to make, which precede the partial units in this row's run.
    __shared__ int32_t claimedMisses;
    __shared__ int32_t copyBase;
    // The staleness at which the misses run out, and how many of the entries holding
    // exactly that staleness are wanted. A threshold past the histogram evicts nothing.
    __shared__ int32_t thresholdStaleness;
    __shared__ int32_t neededAtThreshold;
    __shared__ int32_t takenAtThreshold;
    __shared__ int32_t victimCounter;

    // The lease's own words belong to this row's allocation, so only the selection indexes
    // them.
    uint32_t* entry = leaseMetadata(args.arena, lease) + static_cast<ptrdiff_t>(selection) * entries;
    uint8_t* validGlobal = leaseValid(args.arena, lease) + static_cast<ptrdiff_t>(selection) * entries;
    // The batch-wide arrays are indexed by row alone: the call is one selection, and every
    // buffer resolving within it shares the single result.
    auto const selectionBase = static_cast<ptrdiff_t>(row) * width;
    auto const inFlightBase = static_cast<ptrdiff_t>(row) * args.maxInFlightUnits;
    int32_t const* selected = args.selected + selectionBase;
    int32_t* outSlot = args.outSlot + selectionBase;
    int32_t* inFlightSlot = args.inFlightSlot == nullptr ? nullptr : args.inFlightSlot + inFlightBase;

    if (tid == 0)
    {
        numMiss = 0;
        numCopy = 0;
        numResolved = 0;
        numPartial = 0;
        numSlices = 0;
        claimedMisses = 0;
        thresholdStaleness = kAgeBuckets;
        neededAtThreshold = 0;
        takenAtThreshold = 0;
        victimCounter = 0;
    }
    if (args.workspace != nullptr)
    {
        for (int32_t i = tid; i < tableSize; i += kResolveThreads)
        {
            table.clear(i);
        }
        for (int32_t b = tid; b < kAgeBuckets; b += kResolveThreads)
        {
            hist[b] = 0;
        }
    }
    __syncthreads();

    // Index the required ordinals, then match the resident set against that index.
    // The index size follows the selection width rather than the cache capacity.
    for (int32_t i = tid; i < required; i += kResolveThreads)
    {
        int32_t const ord = i < inFlight ? historyUnits + i : selected[i - inFlight];
        if (ord < 0)
        {
            continue;
        }
        KVCM2_SPARSE_REQUIRE(ord <= kMaxTableOrdinal);
        table.insert(ord, mask);
    }

    // Slots past the in-flight span say "no unit in flight", so a consumer can read this
    // array without also being told how many units there are.
    for (int32_t i = tid + inFlight; i < args.maxInFlightUnits; i += kResolveThreads)
    {
        inFlightSlot[i] = kNoSparseSlot;
    }
    __syncthreads();

    // Classify the resident set against the index, and build the eviction histogram over
    // what the step may give away. The words land in shared memory on the way past: two
    // passes below read them again, and each read would otherwise cross to global memory.
    for (int32_t s = tid; s < entries; s += kResolveThreads)
    {
        uint32_t word = entry[s];
        if (rebase)
        {
            word = SparseEntry::rebase(word, stepAge);
            entry[s] = word;
        }
        entryCache[s] = word;
        if (trackValidity)
        {
            validCache[s] = validGlobal[s];
        }
        int32_t const ordinal = SparseEntry::ordinal(word);
        bool const matched = ordinal >= 0 && table.publish(ordinal, s, mask);
        bool const held = ordinal >= historyUnits;
        uint8_t const cls = matched ? kFlagMatched : (held ? kFlagHeld : kFlagEvictable);
        flag[s] = cls;
        if (cls == kFlagEvictable)
        {
            auto const staleness
                = ordinal < 0 ? static_cast<uint32_t>(kStalest) : SparseEntry::staleness(word, stepAge);
            atomicAdd(&hist[staleness], 1);
        }
    }
    __syncthreads();

    // Probe once per required unit. A hit resolves immediately; a miss is recorded against
    // its position in the virtual list and resolved once a victim is chosen.
    int32_t resolvedMine = 0;
    for (int32_t i = tid; i < required; i += kResolveThreads)
    {
        int32_t const ord = i < inFlight ? historyUnits + i : selected[i - inFlight];
        if (ord < 0)
        {
            outSlot[i - inFlight] = kNoSparseSlot;
            continue;
        }
        resolvedMine += i < inFlight ? 0 : 1;
        // The chunks this unit is read through. An in-flight unit is written whole.
        auto const want = static_cast<uint8_t>(i < inFlight || args.unitMask == nullptr
                ? chunkFull
                : (args.unitMask[selectionBase + i - inFlight] & chunkFull));
        int32_t const slot = table.lookup(ord, mask);
        if (slot != kNoSparseSlot)
        {
            (i < inFlight ? inFlightSlot[i] : outSlot[i - inFlight]) = slot;
            if (i < inFlight)
            {
                // The model writes every chunk of a live in-flight unit, so never fetch it.
                if (trackValidity && validCache[slot] != chunkFull)
                {
                    validGlobal[slot] = chunkFull;
                }
            }
            else if (ord < historyUnits)
            {
                // Resident, but the entry may hold only some of the chunks this selection reads.
                // The check reads the validity the call started with: nothing writes the bytes
                // until the pass below, after every probe.
                auto const need = trackValidity ? static_cast<uint8_t>(want & ~validCache[slot]) : uint8_t{0};
                if (need != 0)
                {
                    int32_t const j = atomicAdd(&numPartial, 1);
                    partSlot[j] = static_cast<uint16_t>(slot);
                    partNeed[j] = need;
                }
            }
        }
        else if (i < inFlight && ord < copyableUnits)
        {
            // A growing unit with a host prefix is its write preparation's to reserve, which
            // restores the prefix before the model writes. Queued here, the copy could land
            // after a token written in between.
            inFlightSlot[i] = kNoSparseSlot;
        }
        else
        {
            int32_t const j = atomicAdd(&numMiss, 1);
            missOrd[j] = ord;
            missIdx[j] = static_cast<uint16_t>(i);
            if (trackValidity)
            {
                missMask[j] = want;
            }
        }
    }
    if (resolvedMine > 0)
    {
        atomicAdd(&numResolved, resolvedMine);
    }
    __syncthreads();

    // Claim this row's run in the compacted list now that the miss set is final, so the
    // eviction loop below can write straight into it. Only complete history is copied, so
    // every claimed entry is a selected miss. Hit/miss statistics count only selected
    // entries, and are added once per row.
    {
        int32_t mine = 0;
        for (int32_t j = tid; j < numMiss; j += kResolveThreads)
        {
            mine += missOrd[j] < historyUnits ? 1 : 0;
        }
        int32_t scanned = 0;
        int32_t claimed = 0;
        Scan(temp).ExclusiveSum(mine, scanned, claimed);
        if (tid == 0)
        {
            // A resident unit lacking chunks is copied like a miss, so it joins the run after
            // the misses. A unit is one or the other, so the run never exceeds the selection
            // plus the growing unit's prefix, which is what the list is sized for.
            claimedMisses = claimed;
            int32_t const total = claimed + numPartial;
            copyBase = total > 0 ? atomicAdd(args.work.total, total) : 0;
            // The list is sized for every row missing its whole selection and, with partial
            // units, the growing unit's prefix, so a claim can only run past it if the caller
            // sized it from a different width.
            KVCM2_SPARSE_REQUIRE(copyBase + total <= args.work.capacity);
            if (args.hitMiss != nullptr)
            {
                atomicAdd(&args.hitMiss->resolved, static_cast<unsigned long long>(numResolved));
                int32_t const selectedMisses = claimed + numPartial;
                if (selectedMisses > 0)
                {
                    atomicAdd(&args.hitMiss->misses, static_cast<unsigned long long>(selectedMisses));
                }
            }
        }
    }
    __syncthreads();

    // The resident units that need chunks. Their entries are matched, so the eviction pass
    // below leaves them alone, and each names its own entry, so the writes do not overlap.
    // They become valid for the launches after this one, which is when the copy has run.
    for (int32_t j = tid; j < numPartial; j += kResolveThreads)
    {
        int32_t const slot = partSlot[j];
        validGlobal[slot] = static_cast<uint8_t>(validCache[slot] | partNeed[j]);
        auto const c = copyBase + claimedMisses + j;
        args.work.row[c] = row;
        args.work.ordinal[c] = SparseEntry::ordinal(entryCache[slot]);
        args.work.slot[c] = slot;
        if (args.work.mask != nullptr)
        {
            args.work.mask[c] = partNeed[j];
        }
        atomicAdd(&numSlices, __popc(static_cast<uint32_t>(partNeed[j])));
    }

    // Where the misses run out, walking the histogram down from its stalest bucket. One
    // thread per bucket, so the scan that totals them is the whole search.
    {
        int32_t const bucket = tid < kAgeBuckets ? hist[kStalest - tid] : 0;
        int32_t inclusive = 0;
        Scan(temp).InclusiveSum(bucket, inclusive);
        int32_t const before = inclusive - bucket;
        if (tid < kAgeBuckets && numMiss > 0 && before < numMiss && inclusive >= numMiss)
        {
            thresholdStaleness = kStalest - tid;
            neededAtThreshold = numMiss - before;
        }
    }
    __syncthreads();
    // The reservation covers a full selection plus every in-flight unit, and the in-flight
    // ones are resolved first, so there is always a cell for each remaining miss.
    KVCM2_SPARSE_REQUIRE(numMiss == 0 || thresholdStaleness < kAgeBuckets);

    // Give the misses the stalest entries. Everything staler than the threshold goes; the
    // bucket at it holds more entries than are left to fill, so those race for the places.
    for (int32_t s = tid; s < entries; s += kResolveThreads)
    {
        uint32_t const word = entryCache[s];
        uint8_t const cls = flag[s];
        if (cls == kFlagMatched)
        {
            entry[s] = SparseEntry::pack(SparseEntry::usedByte(stepAge, true), word);
            continue;
        }
        if (cls != kFlagEvictable)
        {
            continue;
        }
        auto const staleness = static_cast<int32_t>(
            SparseEntry::ordinal(word) < 0 ? static_cast<uint32_t>(kStalest) : SparseEntry::staleness(word, stepAge));
        bool victim = staleness > thresholdStaleness;
        if (!victim && staleness == thresholdStaleness)
        {
            victim = atomicAdd(&takenAtThreshold, 1) < neededAtThreshold;
        }
        if (!victim)
        {
            continue;
        }
        int32_t const j = atomicAdd(&victimCounter, 1);
        int32_t const ordinal = missOrd[j];
        int32_t const position = missIdx[j];
        entry[s] = SparseEntry::pack(SparseEntry::usedByte(stepAge, false), static_cast<uint32_t>(ordinal));
        (position < inFlight ? inFlightSlot[position] : outSlot[position - inFlight]) = s;
        // The cell holds nothing of its previous unit. An in-flight unit is whole once
        // written; a selected one holds the chunks its copy brings.
        uint8_t const chunks = !trackValidity || position < inFlight ? chunkFull : missMask[j];
        validGlobal[s] = chunks;
        // Fetch complete history only. An in-flight miss is just reserved: the one with a
        // host prefix was left to write preparation above, so no copy queued here can land
        // on a token the model writes before the fetch runs.
        if (ordinal < historyUnits)
        {
            auto const c = copyBase + atomicAdd(&numCopy, 1);
            args.work.row[c] = row;
            args.work.ordinal[c] = ordinal;
            args.work.slot[c] = s;
            if (args.work.mask != nullptr)
            {
                args.work.mask[c] = chunks;
            }
            if (position >= inFlight)
            {
                atomicAdd(&numSlices, __popc(static_cast<uint32_t>(chunks)));
            }
        }
    }
    __syncthreads();

    // The work list and the entry indices are final, so a copy may start.
    gridDependencyRelease();

    if (tid == 0)
    {
        args.missCount[row] = numCopy + numPartial;
        if (args.hitMiss != nullptr && numSlices > 0)
        {
            atomicAdd(&args.hitMiss->slices, static_cast<unsigned long long>(numSlices));
        }
    }
}

//! Copy `bytes` cooperatively, `sizeof(Vec)` per thread at a time.
//!
//! The width is the launcher's choice, made from the layout and the addresses it produces,
//! so there is no alignment test here and no tail: `bytes` divides by `sizeof(Vec)` and both
//! pointers are aligned to it.
template <typename Vec, uint32_t kCopyThreads>
__device__ inline void copyChunk(char* dst, char const* src, uint32_t bytes, uint32_t lane)
{
    auto* out = reinterpret_cast<Vec*>(dst);
    auto const* in = reinterpret_cast<Vec const*>(src);
    uint32_t const count = bytes / static_cast<uint32_t>(sizeof(Vec));
    for (uint32_t i = lane; i < count; i += kCopyThreads)
    {
        out[i] = in[i];
    }
}

//! One pool's work, with a vector width fixed at compile time.
//!
//! Split from the kernel so the width is switched on once per block: one launch covers
//! every pool, so there is no per-pool launch to template.
template <typename Vec, uint32_t kCopyThreads>
__device__ void copySparseUnitsImpl(
    SparseUnitCopyArgs const& args, SparseCopyDesc const& desc, int32_t list, int32_t globalWarp)
{
    int32_t const first = globalWarp / static_cast<int32_t>(kCopyThreads / kWarpSize);
    uint32_t const lane = threadIdx.x % kCopyThreads;
    int32_t const stride = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(kThreads / kCopyThreads);
    auto const listBase = static_cast<ptrdiff_t>(list) * args.work.capacity;
    int32_t const count = args.work.total != nullptr ? args.work.total[list] : args.work.capacity;

    for (ptrdiff_t j = first; j < count; j += stride)
    {
        auto const index = listBase + j;
        int32_t const row = args.work.row[index];
        int32_t const ordinal = args.work.ordinal[index];
        int32_t const slot = args.work.slot[index];
        if (slot == kNoSparseSlot)
        {
            continue;
        }
        // The chunks of the unit to move. A head-major page holds one chunk per head, and a
        // head reads only its own, so a fetch moves just the heads that read the unit.
        uint32_t const chunkMask = args.work.mask != nullptr ? static_cast<uint32_t>(args.work.mask[index]) : ~0U;
        if (chunkMask == 0U)
        {
            continue;
        }

        // Read per item rather than per warp: the list is dense across rows, so consecutive
        // entries need not share one. A producer's CTA claims a contiguous run, so in
        // practice a warp's items mostly do.
        SparseLeaseIndex const lease = args.leases[row];

        // A unit ordinal names a unit within a block; a cache entry names a unit within a
        // sub-slot. Both divide by the same units-per-page.
        int32_t const block = ordinal / args.unitsPerPage;
        int32_t const srcUnit = ordinal % args.unitsPerPage;
        int32_t const dstUnit = slot % args.unitsPerPage;
        if (ordinal < 0 || block >= static_cast<int32_t>(desc.numBlocks))
        {
            // Outside the extent this call was given; the warp's other items may not be.
            continue;
        }

        // The descriptor's pointer already stands at this buffer's entry, so the table
        // index is the row's run of blocks and nothing else.
        auto const page = desc.pageTable[static_cast<ptrdiff_t>(row) * desc.pageTableStride + block];
        KVCM2_SPARSE_REQUIRE(page >= 0);
        auto const hostPage = static_cast<uint64_t>(page);

        // The cold side is reached by ordinal through the page table, the hot side by
        // arithmetic from the lease: the arena hands out a contiguous run, so there is no
        // page to look up, and the buffer's own slot in the pool is already in deviceBase.
        // Direction only chooses which of the two is read.
        auto* cold = reinterpret_cast<char*>(
            desc.hostBase + hostPage * desc.hostPageStride + static_cast<uint64_t>(srcUnit) * desc.layout.unitStride);
        auto const cell = static_cast<uint64_t>(lease.value()) * desc.cellsPerLease
            + static_cast<uint64_t>(slot / args.unitsPerPage);
        auto* hot = reinterpret_cast<char*>(
            desc.deviceBase + cell * desc.cellBytes + static_cast<uint64_t>(dstUnit) * desc.layout.unitStride);
        bool const fetching = args.direction == SparseCopyDirection::kFetch;
        char const* src = fetching ? cold : hot;
        char* dst = fetching ? hot : cold;

        uint32_t firstByte = 0;
        uint32_t bytes = desc.layout.chunkBytes;
        if (!fetching && args.fromTokens != nullptr && desc.writeBackGranularity != 0)
        {
            int32_t const unitStart = ordinal * args.unitTokens;
            int32_t const firstToken = max(0, args.fromTokens[row] - unitStart);
            int32_t const lastToken = min(args.unitTokens, args.toTokens[row] - unitStart);
            if (firstToken >= lastToken)
            {
                continue;
            }
            int32_t const grain = desc.writeBackGranularity;
            int32_t const firstGroup = firstToken / grain;
            int32_t const lastGroup = (lastToken + grain - 1) / grain;
            uint32_t const groupBytes = desc.layout.chunkBytes / args.unitTokens * grain;
            firstByte = static_cast<uint32_t>(firstGroup) * groupBytes;
            bytes = static_cast<uint32_t>(lastGroup - firstGroup) * groupBytes;
        }
        for (uint32_t c = 0; c < desc.layout.numChunks; ++c)
        {
            if (((chunkMask >> c) & 1U) == 0U)
            {
                continue;
            }
            auto const offset = static_cast<uint64_t>(c) * desc.layout.chunkStride + firstByte;
            copyChunk<Vec, kCopyThreads>(dst + offset, src + offset, bytes, lane);
        }
    }
}

template <typename Vec>
__device__ void copySparseUnits(
    SparseUnitCopyArgs const& args, SparseCopyDesc const& desc, int32_t list, int32_t globalWarp)
{
    // Large host reads need enough independent loads to cover link latency. Small
    // units and dirty-token writes keep a warp per item for batch parallelism. The
    // grid gives each large item a CTA of its own; see sparseCopyGridCtas.
    if (args.direction == SparseCopyDirection::kFetch && desc.layout.chunkBytes >= kSparseCtaCopyMinChunkBytes)
    {
        copySparseUnitsImpl<Vec, kThreads>(args, desc, list, globalWarp);
    }
    else
    {
        copySparseUnitsImpl<Vec, kWarpSize>(args, desc, list, globalWarp);
    }
}

//! A warp or CTA per work item, walking the compacted list with a grid-stride loop.
//! `blockIdx.y` is the buffer, `blockIdx.x` the work.
__global__ __launch_bounds__(kThreads) void sparseUnitCopyKernel(SparseUnitCopyArgs args)
{
    // Broadcast from lane zero before anything can diverge: threadIdx.x varies within the
    // warp, so the compiler cannot otherwise see that this quotient does not, and every lane
    // must still be present for the shuffle.
    uint32_t warpInCta = threadIdx.x / kWarpSize;
    warpInCta = __shfl_sync(0xffffffffU, warpInCta, 0);
    int32_t const globalWarp = static_cast<int32_t>(blockIdx.x) * kWarpsPerCopyCta + static_cast<int32_t>(warpInCta);

    // Everything down to the dependency wait is the producer's business only in that it
    // names where to put the result: the descriptors are built once with the Batch, and the
    // buffer and list follow from the block's own coordinates. Resolving it here is what the
    // launch dependency is for -- the block is resident and addressed before the kernel it
    // waits on has finished.
    int32_t const buffer = args.bufferBase + static_cast<int32_t>(blockIdx.y);
    SparseCopyDesc const desc = args.copyDesc[buffer];
    // The buffer is this block's, so its layer -- and therefore its list -- is uniform and
    // known before any entry is read. A buffer's layer is dense from zero within its group,
    // and a multi-list caller has one list per layer of that group in the same order, so the
    // layer is the list. The index is zero whenever the caller passed one list, which is what
    // a fetch does: it resolves a single layer.
    int32_t const list = args.work.numLists > 1 ? args.arena.bufferLayer[buffer] : 0;

    // The work list and its total are the producer's, so this is as far as the block gets
    // before the kernel that fills them has run.
    gridDependencyWait();

    // Released before the copy: a PDL-enrolled successor may start once every block gets
    // here. The out-index kernel that follows a fetch or a restore is launched without PDL,
    // so it, and every later kernel that touches a cell -- attention over fetched units, or
    // the writer appending to a restored partial unit -- is ordered after this grid completes.
    gridDependencyRelease();

    switch (desc.width)
    {
    case SparseCopyWidth::kWord4: copySparseUnits<uint4>(args, desc, list, globalWarp); break;
    case SparseCopyWidth::kWord2: copySparseUnits<uint2>(args, desc, list, globalWarp); break;
    case SparseCopyWidth::kWord: copySparseUnits<uint32_t>(args, desc, list, globalWarp); break;
    case SparseCopyWidth::kByte: copySparseUnits<char>(args, desc, list, globalWarp); break;
    }
}

//! One CTA per (row, buffer).
__global__ __launch_bounds__(kThreads) void sparseOutIndexKernel(SparseOutIndexArgs args)
{
    int32_t const row = static_cast<int32_t>(blockIdx.y);
    int32_t const buffer = args.bufferBase + static_cast<int32_t>(blockIdx.x);
    auto* out = args.out
        + (static_cast<ptrdiff_t>(row) * args.outBuffers + args.outBase + blockIdx.x)
            * static_cast<ptrdiff_t>(args.selectionWidth);

    SparseLeaseIndex const lease = args.leases[row];
    bool const reserved = lease != kNoSparseLease;
    auto const base = static_cast<ptrdiff_t>(row) * args.selectionWidth;
    int32_t const slotStride = args.outSlotStride > 0 ? args.outSlotStride : args.selectionWidth;
    auto const slotBase = static_cast<ptrdiff_t>(row) * slotStride;

    // Every slot is written, so a stale index from a previous step can never be read back.
    // One pass does it, because the output is the selection's own shape: a padded slot and
    // an unreserved row both just take the sentinel here rather than needing a prior fill.
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < args.selectionWidth; i += kThreads)
    {
        int32_t const slot = reserved ? args.outSlot[slotBase + i] : kNoSparseSlot;
        // Without a selection array the slot alone says whether the entry is live, which is
        // what the write-index path passes: its in-flight list is already self-describing.
        if ((args.selected != nullptr && args.selected[base + i] < 0) || slot < 0)
        {
            out[i] = kBadPageIndexValue;
            continue;
        }

        int32_t const cell = lease.value() * args.cellsPerLease
            + args.arena.bufferSlotInPool[buffer] * args.cellsPerBuffer + slot / args.unitsPerPage;
        out[i] = cell * args.unitsPerPage + slot % args.unitsPerPage;
    }
}

//! One CTA per (layer, row). The units wanted form a contiguous ordinal range, so a scan of the
//! reverse map finds them without a probe index.
__global__ __launch_bounds__(kThreads) void sparseFlushListKernel(SparseFlushListArgs args)
{
    int32_t const row = static_cast<int32_t>(blockIdx.y);
    SparseLeaseIndex const lease = args.leases[row];
    if (lease == kNoSparseLease)
    {
        // A free row, or a member that has suspended: no reservation to write back from.
        return;
    }
    int32_t const layer = static_cast<int32_t>(blockIdx.x);
    int32_t const entries = args.arena.entriesPerSelection;

    // The row's view is staged with the watermarks and is nobody's output here, so a block
    // can address itself before waiting. The range itself is uploaded by the call that asked
    // for this write-back, so reading it is where the block has to stop.
    gridDependencyWait();

    int32_t const from = args.fromUnits[row];
    int32_t const to = args.toUnits[row];
    if (from >= to)
    {
        // This row's watermark did not move, so nothing of its crossed, but the grid is
        // sized for the widest row.
        if (threadIdx.x == 0)
        {
            args.outCount[static_cast<ptrdiff_t>(row) * args.arena.numLayers + layer] = 0;
        }
        return;
    }

    __shared__ typename BlockScan::TempStorage temp;
    // The entries scanned are the layer's selection's, which several layers may share; the
    // list claimed below is the layer's own, because the copy that consumes it walks the
    // layer's buffers and each holds its own mirror of a shared entry.
    uint32_t const* entry
        = leaseMetadata(args.arena, lease) + static_cast<ptrdiff_t>(args.arena.layerSelection[layer]) * entries;
    uint8_t const* validBytes
        = leaseValid(args.arena, lease) + static_cast<ptrdiff_t>(args.arena.layerSelection[layer]) * entries;
    auto const ordinalAt = [&](int32_t slot) { return SparseEntry::ordinal(entry[slot]); };
    // An entry holding no chunk has nothing to write back; one holding some is written back
    // through exactly those, so a stale chunk never overwrites the host page's good copy.
    auto const crossed = [&](int32_t slot)
    {
        int32_t const ord = ordinalAt(slot);
        return ord >= from && ord < to && validBytes[slot] != 0;
    };

    // Two passes over the resident set, because the run cannot be claimed until its length
    // is known and the entries are too many to stage in shared memory: a prefilling row
    // crosses as many units as its prompt holds. The set is the per-request cache, which is
    // small enough that scanning it twice costs less than staging it once.
    __shared__ int32_t count;
    __shared__ int32_t base;
    if (threadIdx.x == 0)
    {
        count = 0;
    }
    __syncthreads();

    {
        int32_t mine = 0;
        for (int32_t s = static_cast<int32_t>(threadIdx.x); s < entries; s += kThreads)
        {
            mine += crossed(s) ? 1 : 0;
        }
        int32_t scanned = 0;
        int32_t claimed = 0;
        BlockScan(temp).ExclusiveSum(mine, scanned, claimed);
        if (threadIdx.x == 0)
        {
            base = claimed > 0 ? atomicAdd(args.work.total + layer, claimed) : 0;
            // Sized from the step's token budget, which bounds how far every row's watermark
            // can move together. Running past it means the budget the Batch was given is not
            // the one the caller honoured.
            KVCM2_SPARSE_REQUIRE(base + claimed <= args.work.capacity);
            args.outCount[static_cast<ptrdiff_t>(row) * args.arena.numLayers + layer] = claimed;
        }
    }
    __syncthreads();

    auto const listBase = static_cast<ptrdiff_t>(layer) * args.work.capacity + base;
    for (int32_t s = static_cast<int32_t>(threadIdx.x); s < entries; s += kThreads)
    {
        if (!crossed(s))
        {
            continue;
        }
        auto const j = listBase + atomicAdd(&count, 1);
        args.work.row[j] = row;
        args.work.ordinal[j] = ordinalAt(s);
        args.work.slot[j] = s;
        if (args.work.mask != nullptr)
        {
            args.work.mask[j] = validBytes[s];
        }
    }

    // The list is the last thing this kernel writes, so the release only brings the copy's
    // launch forward.
    __syncthreads();
    gridDependencyRelease();
}

//! One CTA per request: linear O(Q * K) SMEM open-addressed Fibonacci-hash deduplication of
//! `[batch, qLen, topkWidth]` into `[batch, qLen * topkWidth]` (canonical earliest flat index
//! retained; duplicates/invalid entries set to -1) and `[batch, qLen, topkWidth]` remap indices.
__global__ __launch_bounds__(kThreads) void mergeVerifySelectionsKernel(
    MergeVerifySelectionsArgs args, int32_t tableSize)
{
    extern __shared__ __align__(16) unsigned char smem[];
    int32_t const req = static_cast<int32_t>(blockIdx.x);
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const width = args.qLen * args.topkWidth;
    uint32_t const mask = static_cast<uint32_t>(tableSize) - 1U;

    auto* key = reinterpret_cast<uint32_t*>(smem);
    auto* minPos = reinterpret_cast<uint32_t*>(smem + alignUp16(sizeof(uint32_t) * static_cast<size_t>(tableSize)));

    for (int32_t i = tid; i < tableSize; i += kThreads)
    {
        key[i] = UINT32_MAX;
        minPos[i] = UINT32_MAX;
    }
    __syncthreads();

    // Overlap SMEM hash table initialization with the preceding top-k producer under PDL.
    gridDependencyWait();

    int64_t const reqIdx = static_cast<int64_t>(req);
    int32_t const seqLen = args.lengths[reqIdx * args.strideL];
    int32_t const maxUnits
        = seqLen > 0 ? static_cast<int32_t>((static_cast<int64_t>(seqLen) + args.unitTokens - 1) / args.unitTokens) : 0;
    if (tid == 0)
    {
        args.units[reqIdx * args.strideU] = maxUnits;
    }

    int64_t const topkBase = reqIdx * args.strideB;
    int64_t const selBase = reqIdx * args.strideSB;
    int64_t const remapBase = reqIdx * args.strideRB;

    // Pass 1: insert every valid ordinal and atomically record its smallest flat position.
    for (int32_t pos = tid; pos < width; pos += kThreads)
    {
        int32_t const q = pos / args.topkWidth;
        int32_t const k = pos - q * args.topkWidth;
        int32_t const val
            = args.topk[topkBase + static_cast<int64_t>(q) * args.strideQ + static_cast<int64_t>(k) * args.strideK];
        if (val < 0 || val >= maxUnits)
        {
            continue;
        }
        auto const uval = static_cast<uint32_t>(val);
        uint32_t slot = slotOf(val, mask);
        uint32_t prev = atomicCAS(&key[slot], UINT32_MAX, uval);
        while (prev != UINT32_MAX && prev != uval)
        {
            slot = (slot + 1U) & mask;
            prev = atomicCAS(&key[slot], UINT32_MAX, uval);
        }
        atomicMin(&minPos[slot], static_cast<uint32_t>(pos));
    }
    __syncthreads();

    // Pass 2: emit canonical union and remap using read-only SMEM probe table.
    for (int32_t pos = tid; pos < width; pos += kThreads)
    {
        int32_t const q = pos / args.topkWidth;
        int32_t const k = pos - q * args.topkWidth;
        int32_t const val
            = args.topk[topkBase + static_cast<int64_t>(q) * args.strideQ + static_cast<int64_t>(k) * args.strideK];
        int64_t const selOff = selBase + static_cast<int64_t>(pos) * args.strideSK;
        int64_t const remapOff
            = remapBase + static_cast<int64_t>(q) * args.strideRQ + static_cast<int64_t>(k) * args.strideRK;
        if (val < 0 || val >= maxUnits)
        {
            args.selected[selOff] = -1;
            args.remap[remapOff] = -1;
            continue;
        }
        auto const uval = static_cast<uint32_t>(val);
        uint32_t slot = slotOf(val, mask);
        while (key[slot] != uval)
        {
            slot = (slot + 1U) & mask;
        }
        auto const firstPos = static_cast<int32_t>(minPos[slot]);
        args.selected[selOff] = pos == firstPos ? val : -1;
        args.remap[remapOff] = firstPos;
    }
    __syncthreads();
    gridDependencyRelease();
}

//! One CTA per Batch row `cta = blockIdx.x` (`grid = max(batch, numRows)`):
//! - Role 1 (`cta < numRows`): locates the unique live request `liveReq in [0, activeLimit)` with
//!   `batchRows[liveReq] == cta`. If found, deduplicates `topk[liveReq, :, :]` via the SMEM
//!   Fibonacci-hash table, writes `units[liveReq]` and `remap[liveReq, :, :]`, and writes the
//!   history-masked union (`val < min(maxUnits, historyUnits)`) directly into
//!   `selectedHistory[cta, :width]` (clearing `[width, selectedWidth)` to `-1`). If no live
//!   request maps to Batch row `cta`, clears `selectedHistory[cta, :selectedWidth]` to `-1`.
//! - Role 2 (`cta < batch`): if input request `cta` is inactive (`cta >= activeLimit`) or
//!   unmapped (`batchRows[cta] not in [0, numRows)`), emits exact `units[cta]` and
//!   `remap[cta, :, :]` without touching `selectedHistory`. Because live requests map to distinct
//!   valid Batch rows, Role 1 and Role 2 write strictly disjoint `units` and `remap` rows.
__global__ __launch_bounds__(kThreads) void mergeAndSelectVerifyHistoryKernel(
    MergeAndSelectVerifyHistoryArgs args, int32_t tableSize)
{
    extern __shared__ __align__(16) unsigned char smem[];
    int32_t const cta = static_cast<int32_t>(blockIdx.x);
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const width = args.qLen * args.topkWidth;
    uint32_t const mask = static_cast<uint32_t>(tableSize) - 1U;

    auto* key = reinterpret_cast<uint32_t*>(smem);
    auto* minPos = reinterpret_cast<uint32_t*>(smem + alignUp16(sizeof(uint32_t) * static_cast<size_t>(tableSize)));

    // Overlap SMEM table initialization with the preceding top-k producer under PDL.
    for (int32_t i = tid; i < tableSize; i += kThreads)
    {
        key[i] = UINT32_MAX;
        minPos[i] = UINT32_MAX;
    }
    __syncthreads();
    gridDependencyWait();

    int32_t const activeRaw = *args.activeCount;
    int32_t const activeLimit = min(max(activeRaw, 0), min(args.batch, args.numRows));

    // Role 1: CTA owns Batch row `row = cta` (0 <= cta < numRows).
    // Locate the unique live input request `liveReq in [0, activeLimit)` mapped to `row`.
    __shared__ int32_t sharedLiveReq;
    if (tid == 0)
    {
        sharedLiveReq = INT32_MAX;
    }
    __syncthreads();
    if (cta < args.numRows)
    {
        for (int32_t r = tid; r < activeLimit; r += kThreads)
        {
            if (args.batchRows[static_cast<int64_t>(r) * args.strideBR] == cta)
            {
                atomicMin(&sharedLiveReq, r);
            }
        }
    }
    __syncthreads();
    if (tid == 0 && sharedLiveReq == INT32_MAX)
    {
        sharedLiveReq = -1;
    }
    __syncthreads();

    int32_t const liveReq = sharedLiveReq;
    bool smemDirty = false;
    if (cta < args.numRows)
    {
        int64_t const selBase = static_cast<int64_t>(cta) * args.strideSB;
        if (liveReq < 0)
        {
            // No live request occupies this Batch row: clear the full selection width to -1.
            for (int32_t pos = tid; pos < args.selectedWidth; pos += kThreads)
            {
                args.selectedHistory[selBase + static_cast<int64_t>(pos) * args.strideSK] = -1;
            }
        }
        else
        {
            int64_t const reqIdx = static_cast<int64_t>(liveReq);
            int32_t const seqLen = args.lengths[reqIdx * args.strideL];
            int32_t const maxUnits = seqLen > 0
                ? static_cast<int32_t>((static_cast<int64_t>(seqLen) + args.unitTokens - 1) / args.unitTokens)
                : 0;
            int32_t const historyTokens = args.historyLengths[static_cast<int64_t>(cta) * args.strideH];
            int32_t const historyUnits = historyTokens > 0 ? historyTokens / args.unitTokens : 0;
            int32_t const histLimit = min(maxUnits, historyUnits);
            if (tid == 0)
            {
                args.units[reqIdx * args.strideU] = maxUnits;
            }

            int64_t const topkBase = reqIdx * args.strideB;
            int64_t const remapBase = reqIdx * args.strideRB;
            smemDirty = true;

            // Pass 1: deduplicate every valid ordinal (< maxUnits) and record earliest flat index.
            for (int32_t pos = tid; pos < width; pos += kThreads)
            {
                int32_t const q = pos / args.topkWidth;
                int32_t const k = pos - q * args.topkWidth;
                int32_t const val = args.topk[topkBase + static_cast<int64_t>(q) * args.strideQ
                    + static_cast<int64_t>(k) * args.strideK];
                if (val < 0 || val >= maxUnits)
                {
                    continue;
                }
                auto const uval = static_cast<uint32_t>(val);
                uint32_t slot = slotOf(val, mask);
                uint32_t prev = atomicCAS(&key[slot], UINT32_MAX, uval);
                while (prev != UINT32_MAX && prev != uval)
                {
                    slot = (slot + 1U) & mask;
                    prev = atomicCAS(&key[slot], UINT32_MAX, uval);
                }
                atomicMin(&minPos[slot], static_cast<uint32_t>(pos));
            }
            __syncthreads();

            // Pass 2: emit history-masked union into Batch row `cta` and full canonical remap.
            for (int32_t pos = tid; pos < width; pos += kThreads)
            {
                int32_t const q = pos / args.topkWidth;
                int32_t const k = pos - q * args.topkWidth;
                int32_t const val = args.topk[topkBase + static_cast<int64_t>(q) * args.strideQ
                    + static_cast<int64_t>(k) * args.strideK];
                int64_t const selOff = selBase + static_cast<int64_t>(pos) * args.strideSK;
                int64_t const remapOff
                    = remapBase + static_cast<int64_t>(q) * args.strideRQ + static_cast<int64_t>(k) * args.strideRK;
                if (val < 0 || val >= maxUnits)
                {
                    args.selectedHistory[selOff] = -1;
                    args.remap[remapOff] = -1;
                    continue;
                }
                auto const uval = static_cast<uint32_t>(val);
                uint32_t slot = slotOf(val, mask);
                while (key[slot] != uval)
                {
                    slot = (slot + 1U) & mask;
                }
                auto const firstPos = static_cast<int32_t>(minPos[slot]);
                args.selectedHistory[selOff] = (pos == firstPos && val < histLimit) ? val : -1;
                args.remap[remapOff] = firstPos;
            }
            // Clear any trailing unused width [width, selectedWidth) when Q < max_Q.
            for (int32_t pos = width + tid; pos < args.selectedWidth; pos += kThreads)
            {
                args.selectedHistory[selBase + static_cast<int64_t>(pos) * args.strideSK] = -1;
            }
        }
    }

    // Role 2: For any input request `req = cta < batch` that is NOT live-mapped to a Batch row
    // (padded CUDA-graph request or unmapped batchRows[req] == -1), emit exact `units[req]` and
    // `remap[req, :, :]` without touching `selectedHistory`. Because every live request maps to
    // a unique Batch row handled by Role 1, Role 1 and Role 2 write strictly disjoint `units`
    // and `remap` rows.
    if (cta < args.batch)
    {
        int32_t const mappedRow = cta < activeLimit ? args.batchRows[static_cast<int64_t>(cta) * args.strideBR] : -1;
        bool const handledByRole1 = cta < activeLimit && mappedRow >= 0 && mappedRow < args.numRows;
        if (!handledByRole1)
        {
            if (smemDirty)
            {
                __syncthreads();
                for (int32_t i = tid; i < tableSize; i += kThreads)
                {
                    key[i] = UINT32_MAX;
                    minPos[i] = UINT32_MAX;
                }
                __syncthreads();
            }
            int64_t const reqIdx = static_cast<int64_t>(cta);
            int32_t const seqLen = args.lengths[reqIdx * args.strideL];
            int32_t const maxUnits = seqLen > 0
                ? static_cast<int32_t>((static_cast<int64_t>(seqLen) + args.unitTokens - 1) / args.unitTokens)
                : 0;
            if (tid == 0)
            {
                args.units[reqIdx * args.strideU] = maxUnits;
            }
            int64_t const topkBase = reqIdx * args.strideB;
            int64_t const remapBase = reqIdx * args.strideRB;
            for (int32_t pos = tid; pos < width; pos += kThreads)
            {
                int32_t const q = pos / args.topkWidth;
                int32_t const k = pos - q * args.topkWidth;
                int32_t const val = args.topk[topkBase + static_cast<int64_t>(q) * args.strideQ
                    + static_cast<int64_t>(k) * args.strideK];
                if (val < 0 || val >= maxUnits)
                {
                    continue;
                }
                auto const uval = static_cast<uint32_t>(val);
                uint32_t slot = slotOf(val, mask);
                uint32_t prev = atomicCAS(&key[slot], UINT32_MAX, uval);
                while (prev != UINT32_MAX && prev != uval)
                {
                    slot = (slot + 1U) & mask;
                    prev = atomicCAS(&key[slot], UINT32_MAX, uval);
                }
                atomicMin(&minPos[slot], static_cast<uint32_t>(pos));
            }
            __syncthreads();
            for (int32_t pos = tid; pos < width; pos += kThreads)
            {
                int32_t const q = pos / args.topkWidth;
                int32_t const k = pos - q * args.topkWidth;
                int32_t const val = args.topk[topkBase + static_cast<int64_t>(q) * args.strideQ
                    + static_cast<int64_t>(k) * args.strideK];
                int64_t const remapOff
                    = remapBase + static_cast<int64_t>(q) * args.strideRQ + static_cast<int64_t>(k) * args.strideRK;
                if (val < 0 || val >= maxUnits)
                {
                    args.remap[remapOff] = -1;
                    continue;
                }
                auto const uval = static_cast<uint32_t>(val);
                uint32_t slot = slotOf(val, mask);
                while (key[slot] != uval)
                {
                    slot = (slot + 1U) & mask;
                }
                args.remap[remapOff] = static_cast<int32_t>(minPos[slot]);
            }
        }
    }

    __syncthreads();
    gridDependencyRelease();
}

} // namespace

//! Throw unless the work list is fully described.
void checkWorkList(SparseWorkList const& work, char const* api, bool allowFixed = false)
{
    TLLM_CHECK_WITH_INFO(work.row != nullptr && work.ordinal != nullptr && work.slot != nullptr
            && (work.total != nullptr || (allowFixed && work.numLists == 1)),
        std::string(api) + ": the work list's device arrays must be provided");
    TLLM_CHECK_WITH_INFO(work.capacity > 0 && work.numLists > 0,
        std::string(api) + ": the work list's capacity and list count must be positive");
}

void launchSparseOutIndices(SparseOutIndexArgs const& args, CUstream stream)
{
    TLLM_CHECK_WITH_INFO(args.numRows > 0 && args.numBuffers > 0 && args.selectionWidth > 0,
        "launchSparseOutIndices: every extent must be positive");
    TLLM_CHECK_WITH_INFO(args.leases != nullptr && args.outSlot != nullptr && args.out != nullptr,
        "launchSparseOutIndices: every device array must be provided");
    TLLM_CHECK_WITH_INFO(
        args.cellsPerBuffer > 0 && args.cellsPerLease > 0 && args.unitsPerPage > 0 && args.bufferBase >= 0,
        "launchSparseOutIndices: the cell geometry must be positive");
    TLLM_CHECK_WITH_INFO(args.outBase >= 0 && args.outBase + args.numBuffers <= args.outBuffers,
        "launchSparseOutIndices: this call's buffers must fit the output row");
    TLLM_CHECK_WITH_INFO(
        args.outSlotStride >= 0 && (args.outSlotStride == 0 || args.outSlotStride >= args.selectionWidth),
        "launchSparseOutIndices: the slot stride must cover what this call reads");

    dim3 const grid(static_cast<unsigned>(args.numBuffers), static_cast<unsigned>(args.numRows));
    sparseOutIndexKernel<<<grid, kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(args);
    TLLM_CUDA_CHECK(cudaGetLastError());
}

void launchSparseFlushList(SparseFlushListArgs const& args, CUstream stream)
{
    TLLM_CHECK_WITH_INFO(
        args.numRows > 0 && args.arena.numLayers > 0, "launchSparseFlushList: rows and layers must be positive");
    TLLM_CHECK_WITH_INFO(args.arena.layerSelection != nullptr,
        "launchSparseFlushList: the scan reads each layer's selection, so the arena must name it");
    TLLM_CHECK_WITH_INFO(
        args.leases != nullptr && args.fromUnits != nullptr && args.toUnits != nullptr && args.outCount != nullptr,
        "launchSparseFlushList: every device array must be provided");
    checkWorkList(args.work, "launchSparseFlushList");
    TLLM_CHECK_WITH_INFO(args.work.numLists == args.arena.numLayers,
        "launchSparseFlushList: a write-back needs one work list per layer");
    dim3 const grid(static_cast<unsigned>(args.arena.numLayers), static_cast<unsigned>(args.numRows));
    tensorrt_llm::common::launchWithPdlWhenEnabled(
        "sparseFlushList", sparseFlushListKernel, grid, kThreads, 0, reinterpret_cast<cudaStream_t>(stream), args);
}

SparseCopyWidth sparseCopyWidth(SelectionUnitLayout const& layout, uint64_t hostPageStride, uint64_t bufferBytes)
{
    // Sizes only. Every offset a lane adds to a base is a sum of these, so a width dividing
    // all of them leaves every access aligned relative to the base -- and the bases
    // themselves are checked once, on the host, where a misaligned pool is a configuration
    // error rather than a case to carry into the kernel.
    auto const fits = [&](uint64_t width)
    {
        auto const divides = [width](uint64_t v) { return v % width == 0; };
        return divides(hostPageStride) && divides(bufferBytes) && divides(layout.unitStride)
            && divides(layout.chunkStride) && divides(layout.chunkBytes);
    };
    if (fits(sizeof(uint4)))
    {
        return SparseCopyWidth::kWord4;
    }
    if (fits(sizeof(uint2)))
    {
        return SparseCopyWidth::kWord2;
    }
    if (fits(sizeof(uint32_t)))
    {
        return SparseCopyWidth::kWord;
    }
    return SparseCopyWidth::kByte;
}

size_t sparseCopyWidthBytes(SparseCopyWidth width) noexcept
{
    switch (width)
    {
    case SparseCopyWidth::kWord4: return sizeof(uint4);
    case SparseCopyWidth::kWord2: return sizeof(uint2);
    case SparseCopyWidth::kWord: return sizeof(uint32_t);
    case SparseCopyWidth::kByte: break;
    }
    return 1;
}

void launchSparseUnitCopy(SparseUnitCopyArgs const& args, CUstream stream)
{
    TLLM_CHECK_WITH_INFO(
        args.unitsPerPage > 0 && args.numRows > 0 && args.gridCtas > 0 && args.numBuffers > 0 && args.bufferBase >= 0,
        "launchSparseUnitCopy: rows, buffers, grid CTAs and units-per-page must be positive");
    TLLM_CHECK_WITH_INFO(args.copyDesc != nullptr && args.leases != nullptr,
        "launchSparseUnitCopy: every device array must be provided");
    TLLM_CHECK_WITH_INFO(args.unitTokens > 0 && (args.fromTokens == nullptr) == (args.toTokens == nullptr),
        "launchSparseUnitCopy: partial write-back requires paired token bounds and positive unit size");
    checkWorkList(args.work, "launchSparseUnitCopy", /*allowFixed=*/true);
    TLLM_CHECK_WITH_INFO(args.work.numLists <= 1 || args.arena.bufferLayer != nullptr,
        "launchSparseUnitCopy: a per-layer work list needs the buffer-to-layer map");

    dim3 const grid(static_cast<unsigned>(args.gridCtas), static_cast<unsigned>(args.numBuffers));
    tensorrt_llm::common::launchWithPdlWhenEnabled(
        "sparseUnitCopy", sparseUnitCopyKernel, grid, kThreads, 0, reinterpret_cast<cudaStream_t>(stream), args);
}

int32_t sparseCopyMultiprocessors(CUdevice device)
{
    int smCount = 0;
    cuCheck(cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
    return std::max(smCount, 1);
}

int32_t sparseCopyGridCtas(int32_t workCapacity, int32_t smCount, bool ctaPerItem) noexcept
{
    constexpr int32_t kCtasPerSm = 4;

    int32_t const full = std::max(smCount, 1) * kCtasPerSm;
    int32_t const itemsPerCta = ctaPerItem ? 1 : kWarpsPerCopyCta;
    int32_t const needed = workCapacity / itemsPerCta + (workCapacity % itemsPerCta != 0);
    return std::max(1, std::min(full, needed));
}

size_t sparseResolveSharedBytes(
    int32_t entriesPerSelection, int32_t selectionWidth, int32_t maxInFlightUnits, bool multiChunk)
{
    TLLM_CHECK_WITH_INFO(entriesPerSelection > 0 && entriesPerSelection <= kMaxTableSlot && selectionWidth > 0
            && maxInFlightUnits >= 0 && selectionWidth <= kMaxTableSlot - maxInFlightUnits,
        "Sparse resolve entries and required units must fit the 16-bit slot and miss indices");
    int32_t const required = maxInFlightUnits + selectionWidth;
    bool const trackValidity = sparseResolveTracksValidity(multiChunk, maxInFlightUnits);
    return smemLayout(probeCapacity(required), entriesPerSelection, required, trackValidity).total;
}

namespace
{

//! Align the CUDA runtime device with the active driver context without clobbering the caller's
//! runtime device or driver context stack across multi-GPU ranks.
class RuntimeDeviceScope
{
public:
    RuntimeDeviceScope()
    {
        cuCheck(cuCtxGetCurrent(&mSavedContext));
        TLLM_CHECK_WITH_INFO(mSavedContext != nullptr, "Sparse resolve requires a current CUDA context");
        cuCheck(cuCtxGetDevice(&mDevice));
        int runtimeDevice = -1;
        TLLM_CUDA_CHECK(cudaGetDevice(&runtimeDevice));
        if (runtimeDevice != static_cast<int>(mDevice))
        {
            TLLM_CUDA_CHECK(cudaSetDevice(static_cast<int>(mDevice)));
            mPrevDevice = runtimeDevice;
            mRestore = true;
            // Restore the caller's exact driver context if cudaSetDevice replaced it (e.g. non-primary context).
            CUcontext afterSet = nullptr;
            if (cuCtxGetCurrent(&afterSet) == CUDA_SUCCESS && afterSet != mSavedContext)
            {
                if (cuCtxPushCurrent(mSavedContext) == CUDA_SUCCESS)
                {
                    mPushedContext = true;
                }
                else
                {
                    static_cast<void>(cudaSetDevice(mPrevDevice));
                    static_cast<void>(cuCtxSetCurrent(mSavedContext));
                    mRestore = false;
                    TLLM_THROW("Sparse resolve failed to restore active CUDA context");
                }
            }
        }
    }

    ~RuntimeDeviceScope()
    {
        if (mPushedContext)
        {
            CUcontext popped = nullptr;
            static_cast<void>(cuCtxPopCurrent(&popped));
        }
        if (mRestore)
        {
            static_cast<void>(cudaSetDevice(mPrevDevice));
            // Keep the active driver context intact (e.g. an enclosing CudaContextScope).
            CUcontext afterRestore = nullptr;
            if (cuCtxGetCurrent(&afterRestore) == CUDA_SUCCESS && afterRestore != mSavedContext)
            {
                static_cast<void>(cuCtxSetCurrent(mSavedContext));
            }
        }
    }

    RuntimeDeviceScope(RuntimeDeviceScope const&) = delete;
    RuntimeDeviceScope& operator=(RuntimeDeviceScope const&) = delete;
    RuntimeDeviceScope(RuntimeDeviceScope&&) = delete;
    RuntimeDeviceScope& operator=(RuntimeDeviceScope&&) = delete;

    [[nodiscard]] CUdevice device() const noexcept
    {
        return mDevice;
    }

    [[nodiscard]] CUcontext context() const noexcept
    {
        return mSavedContext;
    }

private:
    CUcontext mSavedContext = nullptr;
    CUdevice mDevice = 0;
    int mPrevDevice = -1;
    bool mRestore = false;
    bool mPushedContext = false;
};

int querySparseResolveDynamicSharedMax(CUdevice device, void const* function)
{
    int deviceMax = 0;
    cuCheck(cuDeviceGetAttribute(&deviceMax, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device));
    // The opt-in names dynamic bytes, and what an instantiation declares statically
    // is spent from the same per-block budget, so only the rest of it can be asked
    // for. The two differ: cub's scan storage follows the thread count.
    cudaFuncAttributes attr{};
    TLLM_CUDA_CHECK(cudaFuncGetAttributes(&attr, function));
    return std::max(0, deviceMax - static_cast<int>(attr.sharedSizeBytes));
}

size_t queryKernelConfiguredDynamicSharedMax(void const* function)
{
    cudaFuncAttributes attr{};
    TLLM_CUDA_CHECK(cudaFuncGetAttributes(&attr, function));
    return static_cast<size_t>(std::max(0, attr.maxDynamicSharedSizeBytes));
}

uint64_t contextCacheKey(CUcontext context) noexcept
{
#if CUDA_VERSION >= 12000
    unsigned long long id = 0;
    if (cuCtxGetId(context, &id) == CUDA_SUCCESS)
    {
        return static_cast<uint64_t>(id);
    }
#endif
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(context));
}

struct SharedOptInRegistry
{
    std::mutex mutex;
    std::map<std::pair<uint64_t, void const*>, size_t> limits;
};

SharedOptInRegistry& sharedOptInRegistry()
{
    static SharedOptInRegistry* const registry = new SharedOptInRegistry();
    return *registry;
}

//! Opt a kernel instantiation into maximum dynamic shared memory at most once per CUDA context.
//! Must be called with the target runtime device already aligned (under RuntimeDeviceScope).
size_t ensureSparseResolveSharedOptIn(CUcontext context, CUdevice device, void const* function)
{
    auto& registry = sharedOptInRegistry();
    std::pair<uint64_t, void const*> const key{contextCacheKey(context), function};
    {
        std::lock_guard<std::mutex> const lock(registry.mutex);
        if (auto const it = registry.limits.find(key); it != registry.limits.end())
        {
            return it->second;
        }
    }
    int const maxDynamic = querySparseResolveDynamicSharedMax(device, function);
    TLLM_CUDA_CHECK(cudaFuncSetAttribute(function, cudaFuncAttributeMaxDynamicSharedMemorySize, maxDynamic));
    auto const limit = static_cast<size_t>(maxDynamic);
    std::lock_guard<std::mutex> const lock(registry.mutex);
    registry.limits[key] = limit;
    return limit;
}

//! Return whether `stream` is currently capturing a CUDA graph.
bool isStreamCapturing(CUstream stream) noexcept
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &status) == cudaSuccess
        && status != cudaStreamCaptureStatusNone;
}

//! Per-context dynamic SMEM limit query and one-time opt-in cache for a kernel function.
//! When `allowOptIn` is true, configures extended SMEM opt-in once per `(context, fn)` and caches
//! the configured limit. When `allowOptIn` is false (during CUDA graph capture), queries the
//! capturing context's actual configured allowance without mutating attributes or trusting cache.
size_t getKernelDynamicSharedLimit(CUcontext context, CUdevice device, void const* fn, bool allowOptIn)
{
    if (allowOptIn)
    {
        return ensureSparseResolveSharedOptIn(context, device, fn);
    }
    return queryKernelConfiguredDynamicSharedMax(fn);
}

size_t getMergeVerifyDynamicSharedLimit(CUcontext context, CUdevice device, bool allowOptIn)
{
    return getKernelDynamicSharedLimit(
        context, device, reinterpret_cast<void const*>(&mergeVerifySelectionsKernel), allowOptIn);
}

size_t getMergeAndSelectVerifyHistoryDynamicSharedLimit(CUcontext context, CUdevice device, bool allowOptIn)
{
    return getKernelDynamicSharedLimit(
        context, device, reinterpret_cast<void const*>(&mergeAndSelectVerifyHistoryKernel), allowOptIn);
}

} // namespace

//! Read-only query of the dynamic shared-memory limit in the current CUDA context.
size_t sparseResolveSharedLimitBytes()
{
    RuntimeDeviceScope const runtimeScope;
    int const narrowMax = querySparseResolveDynamicSharedMax(
        runtimeScope.device(), reinterpret_cast<void const*>(&sparseResolveKernel<kResolveThreadsNarrow>));
    int const wideMax = querySparseResolveDynamicSharedMax(
        runtimeScope.device(), reinterpret_cast<void const*>(&sparseResolveKernel<kResolveThreadsWide>));
    return static_cast<size_t>(std::min(narrowMax, wideMax));
}

//! Threads a resolve CTA of this shape takes.
//!
//! Every pass but the probe is a stride loop over the resident set, so doubling the CTA
//! halves the entries a thread walks. A CTA's work is one row and does not grow with its
//! width, so that only pays where the wider block raises the warps a multiprocessor holds;
//! where it does not, the wider CTA costs residency and the kernel loses more to waves than
//! the shorter loops win. The device's own occupancy answer for each instantiation -- at
//! the dynamic shared memory this shape asks for, which is what drives the count -- is
//! therefore the whole decision, and a tie goes to the narrow one, whose smaller blocks
//! leave a smaller tail on a grid that does not fill the device.
//!
//! The Batch stores the decision for all launches on this life cycle.
namespace
{

int sparseResolveThreadsImpl(size_t shared, bool allowOptIn)
{
    RuntimeDeviceScope const runtimeScope;
    void const* const narrowKernel = reinterpret_cast<void const*>(&sparseResolveKernel<kResolveThreadsNarrow>);
    void const* const wideKernel = reinterpret_cast<void const*>(&sparseResolveKernel<kResolveThreadsWide>);
    if (shared > 0)
    {
        // Opt in both instantiations before querying occupancy and before graph capture.
        size_t const configured = std::min(
            getKernelDynamicSharedLimit(runtimeScope.context(), runtimeScope.device(), narrowKernel, allowOptIn),
            getKernelDynamicSharedLimit(runtimeScope.context(), runtimeScope.device(), wideKernel, allowOptIn));
        TLLM_CHECK_WITH_INFO(shared <= configured,
            "Sparse resolve: needs " + std::to_string(shared) + " bytes SMEM (above context limit "
                + std::to_string(configured) + ")");
    }

    // The query adds the instantiation's own static shared memory to what is passed here,
    // so the figure it works from is the block's whole footprint.
    auto residentBlocks = [shared](void const* kernel, int threads)
    {
        int blocksPerSm = 0;
        TLLM_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSm, kernel, threads, shared));
        return blocksPerSm;
    };
    int const narrowWarps
        = residentBlocks(narrowKernel, kResolveThreadsNarrow) * (kResolveThreadsNarrow / static_cast<int>(kWarpSize));
    int const wideWarps
        = residentBlocks(wideKernel, kResolveThreadsWide) * (kResolveThreadsWide / static_cast<int>(kWarpSize));

    // A CTA's work is one row and does not grow with its width, so a wider one is worth
    // taking only where it raises the warps a multiprocessor holds. Where both widths reach
    // the same occupancy the narrow one wins on grid quantisation, since a row count that
    // does not fill the device leaves a smaller tail.
    return wideWarps > narrowWarps ? kResolveThreadsWide : kResolveThreadsNarrow;
}

} // namespace

int sparseResolveThreads(size_t shared)
{
    return sparseResolveThreadsImpl(shared, !isStreamCapturing(nullptr));
}

namespace
{

void launchSparseResolveImpl(SparseResolveArgs const& args, CUstream stream, bool prepared)
{
    TLLM_CHECK_WITH_INFO(args.arena.numSelections > 0 && args.arena.entriesPerSelection > 0 && args.selectionWidth >= 0
            && args.numRows > 0,
        "launchSparseResolve: rows, selections and entries must be positive");
    // A zero-width resolve reserves the write unit without reading a selection. Partial
    // units also produce a fixed, row-indexed list of host prefixes to restore.
    TLLM_CHECK_WITH_INFO(args.selectionWidth != 0 || args.maxInFlightUnits != 0,
        "launchSparseResolve: a resolve with no selection must have an in-flight span");
    TLLM_CHECK_WITH_INFO(args.selectionSlot >= 0 && args.selectionSlot < args.arena.numSelections,
        "launchSparseResolve: selectionSlot must name a selection of the life cycle");
    bool const selectionArrays = args.selectionWidth == 0 || (args.selected != nullptr && args.outSlot != nullptr);
    TLLM_CHECK_WITH_INFO(args.leases != nullptr && selectionArrays && args.missCount != nullptr
            && args.historyTokens != nullptr && args.capacityTokens != nullptr
            && (args.maxInFlightUnits <= 0 || args.inFlightSlot != nullptr),
        "launchSparseResolve: every device array must be provided");
    TLLM_CHECK_WITH_INFO(args.maxInFlightUnits >= 0, "launchSparseResolve: maxInFlightUnits must not be negative");
    TLLM_CHECK_WITH_INFO(args.stepAge != nullptr,
        "launchSparseResolve: the eviction clock is device-resident, so a captured graph reads the step's own value");
    if (args.selectionWidth > 0 || args.includePartialUnits)
    {
        bool const fixedRestore = args.selectionWidth == 0 && args.includePartialUnits;
        checkWorkList(args.work, "launchSparseResolve", fixedRestore);
        if (fixedRestore)
        {
            TLLM_CHECK_WITH_INFO(
                args.work.total == nullptr && args.work.capacity == args.numRows && args.maxInFlightUnits >= 1,
                "launchSparseResolve: partial write preparation needs one fixed restore entry per row");
        }
        TLLM_CHECK_WITH_INFO(
            args.work.numLists == 1, "launchSparseResolve: a fetch resolves one selection, so it fills one list");
    }
    TLLM_CHECK_WITH_INFO(args.unitTokens > 0, "launchSparseResolve: unitTokens must be positive");
    TLLM_CHECK_WITH_INFO(args.arena.entriesPerSelection <= kMaxTableSlot,
        "Sparse resolve: the cache holds " + std::to_string(args.arena.entriesPerSelection)
            + " entries per selection, above the " + std::to_string(kMaxTableSlot)
            + " its probe index can name; reduce max_cached_units");

    dim3 const grid(static_cast<unsigned>(args.numRows));
    if (args.selectionWidth == 0)
    {
        tensorrt_llm::common::launchWithPdlWhenEnabled("sparsePrepareWrite", sparsePrepareWriteKernel, grid,
            dim3(kThreads), 0, reinterpret_cast<cudaStream_t>(stream), args);
        return;
    }

    bool const multiChunk = args.arena.unitChunks > 1 || args.trackValidity;
    TLLM_CHECK_WITH_INFO(sparseResolveTracksValidity(multiChunk, args.maxInFlightUnits) || args.unitMask == nullptr,
        "Multi-position writes with one chunk per unit require unmasked selections");
    size_t const needed = sparseResolveSharedBytes(
        args.arena.entriesPerSelection, args.selectionWidth, args.maxInFlightUnits, multiChunk);
    TLLM_CHECK_WITH_INFO(args.workspace == nullptr
            || (args.workspaceStride >= needed && args.workspaceStride % 16 == 0
                && reinterpret_cast<uintptr_t>(args.workspace) % 16 == 0),
        "Sparse resolve requires an aligned workspace per row");
    size_t const shared = args.workspace == nullptr ? needed : 0;
    int32_t const tableSize = probeCapacity(args.selectionWidth + args.maxInFlightUnits);
    int threads = args.resolveThreads;
    if (!prepared)
    {
        bool const capturing = isStreamCapturing(stream);
        if (threads == 0)
        {
            threads = sparseResolveThreadsImpl(shared, !capturing);
        }
        else if (shared > 0)
        {
            RuntimeDeviceScope const runtimeScope;
            void const* const kernel = threads == kResolveThreadsWide
                ? reinterpret_cast<void const*>(&sparseResolveKernel<kResolveThreadsWide>)
                : reinterpret_cast<void const*>(&sparseResolveKernel<kResolveThreadsNarrow>);
            size_t const limit
                = getKernelDynamicSharedLimit(runtimeScope.context(), runtimeScope.device(), kernel, !capturing);
            TLLM_CHECK_WITH_INFO(shared <= limit,
                "Standalone sparse resolve needs " + std::to_string(shared) + " bytes SMEM (above "
                    + (capturing ? "configured pre-capture " : "device ") + "limit " + std::to_string(limit) + ")");
        }
    }
    TLLM_CHECK_WITH_INFO(threads == kResolveThreadsWide || threads == kResolveThreadsNarrow,
        "Sparse resolve requires a configured CTA width");
    if (threads == kResolveThreadsWide)
    {
        tensorrt_llm::common::launchWithPdlWhenEnabled("sparseResolve", sparseResolveKernel<kResolveThreadsWide>, grid,
            dim3(kResolveThreadsWide), shared, reinterpret_cast<cudaStream_t>(stream), args, tableSize);
        return;
    }
    tensorrt_llm::common::launchWithPdlWhenEnabled("sparseResolve", sparseResolveKernel<kResolveThreadsNarrow>, grid,
        dim3(kResolveThreadsNarrow), shared, reinterpret_cast<cudaStream_t>(stream), args, tableSize);
}

} // namespace

void launchPreparedSparseResolve(SparseResolveArgs const& args, CUstream stream)
{
    launchSparseResolveImpl(args, stream, /*prepared=*/true);
}

void launchSparseResolve(SparseResolveArgs const& args, CUstream stream)
{
    launchSparseResolveImpl(args, stream, /*prepared=*/false);
}

size_t mergeVerifySelectionsSmemBytes(int32_t width) noexcept
{
    if (width <= 0)
    {
        return 0;
    }
    if (width > kMaxTableSlot)
    {
        return std::numeric_limits<size_t>::max();
    }
    int32_t const tableSize = probeCapacity(width);
    return alignUp16(sizeof(uint32_t) * static_cast<size_t>(tableSize))
        + alignUp16(sizeof(uint32_t) * static_cast<size_t>(tableSize));
}

size_t mergeVerifySelectionsSmemLimitBytes()
{
    RuntimeDeviceScope const runtimeScope;
    // Opt into extended dynamic SMEM eagerly when not stream-capturing so a subsequent
    // cold-device CUDA-graph capture never invokes cudaFuncSetAttribute during launch.
    bool const allowOptIn = !isStreamCapturing(nullptr);
    return getMergeVerifyDynamicSharedLimit(runtimeScope.context(), runtimeScope.device(), allowOptIn);
}

void launchMergeVerifySelections(MergeVerifySelectionsArgs const& args, CUstream stream)
{
    TLLM_CHECK_WITH_INFO(args.batch >= 0 && args.qLen >= 0 && args.topkWidth >= 0 && args.unitTokens > 0,
        "launchMergeVerifySelections: extents must be non-negative and unitTokens positive");
    if (args.batch == 0 || args.qLen == 0 || args.topkWidth == 0)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(args.topk != nullptr && args.lengths != nullptr && args.selected != nullptr
            && args.units != nullptr && args.remap != nullptr,
        "launchMergeVerifySelections: every device pointer must be provided");
    int64_t const width64 = static_cast<int64_t>(args.qLen) * static_cast<int64_t>(args.topkWidth);
    TLLM_CHECK_WITH_INFO(
        width64 > 0 && width64 <= kMaxTableSlot, "launchMergeVerifySelections: width exceeds probe table capacity");
    int32_t const width = static_cast<int32_t>(width64);
    int32_t const tableSize = probeCapacity(width);
    size_t const shared = mergeVerifySelectionsSmemBytes(width);
    RuntimeDeviceScope const runtimeScope;
    bool const capturing = isStreamCapturing(stream);
    bool const allowOptIn = shared > 0 && !capturing;
    size_t const limit = getMergeVerifyDynamicSharedLimit(runtimeScope.context(), runtimeScope.device(), allowOptIn);
    TLLM_CHECK_WITH_INFO(shared <= limit,
        "launchMergeVerifySelections: needs " + std::to_string(shared) + " bytes SMEM (above "
            + (capturing ? "configured pre-capture " : "device ") + "limit " + std::to_string(limit)
            + (capturing ? "; call mergeVerifySelectionsSmemLimitBytes() or run outside CUDA graph capture first)"
                         : ")"));
    dim3 const grid(static_cast<unsigned>(args.batch));
    tensorrt_llm::common::launchWithPdlWhenEnabled("mergeVerifySelections", mergeVerifySelectionsKernel, grid,
        dim3(kThreads), shared, reinterpret_cast<cudaStream_t>(stream), args, tableSize);
}

size_t mergeAndSelectVerifyHistorySmemLimitBytes()
{
    RuntimeDeviceScope const runtimeScope;
    bool const allowOptIn = !isStreamCapturing(nullptr);
    return getMergeAndSelectVerifyHistoryDynamicSharedLimit(runtimeScope.context(), runtimeScope.device(), allowOptIn);
}

void launchMergeAndSelectVerifyHistory(MergeAndSelectVerifyHistoryArgs const& args, CUstream stream)
{
    TLLM_CHECK_WITH_INFO(args.batch >= 0 && args.numRows >= 0 && args.qLen >= 0 && args.topkWidth >= 0
            && args.selectedWidth >= 0 && args.unitTokens > 0,
        "launchMergeAndSelectVerifyHistory: extents must be non-negative and unitTokens positive");
    if (args.numRows == 0 && args.batch == 0)
    {
        return;
    }
    int64_t const width64 = static_cast<int64_t>(args.qLen) * static_cast<int64_t>(args.topkWidth);
    TLLM_CHECK_WITH_INFO(width64 > 0 && width64 <= kMaxTableSlot && width64 <= args.selectedWidth,
        "launchMergeAndSelectVerifyHistory: width must fit probe table and selectedWidth");
    TLLM_CHECK_WITH_INFO(args.topk != nullptr && args.lengths != nullptr && args.batchRows != nullptr
            && args.activeCount != nullptr && args.historyLengths != nullptr && args.selectedHistory != nullptr
            && args.units != nullptr && args.remap != nullptr,
        "launchMergeAndSelectVerifyHistory: every device pointer must be provided");
    int32_t const width = static_cast<int32_t>(width64);
    int32_t const tableSize = probeCapacity(width);
    size_t const shared = mergeVerifySelectionsSmemBytes(width);
    RuntimeDeviceScope const runtimeScope;
    bool const capturing = isStreamCapturing(stream);
    bool const allowOptIn = shared > 0 && !capturing;
    size_t const limit
        = getMergeAndSelectVerifyHistoryDynamicSharedLimit(runtimeScope.context(), runtimeScope.device(), allowOptIn);
    TLLM_CHECK_WITH_INFO(shared <= limit,
        "launchMergeAndSelectVerifyHistory: needs " + std::to_string(shared) + " bytes SMEM (above "
            + (capturing ? "configured pre-capture " : "device ") + "limit " + std::to_string(limit)
            + (capturing ? "; call mergeAndSelectVerifyHistorySmemLimitBytes() or run outside CUDA graph capture first)"
                         : ")"));
    int32_t const gridBlocks = std::max(args.numRows, args.batch);
    dim3 const grid(static_cast<unsigned>(gridBlocks));
    tensorrt_llm::common::launchWithPdlWhenEnabled("mergeAndSelectVerifyHistory", mergeAndSelectVerifyHistoryKernel,
        grid, dim3(kThreads), shared, reinterpret_cast<cudaStream_t>(stream), args, tableSize);
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
