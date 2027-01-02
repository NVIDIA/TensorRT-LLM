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

#include "kv_cache_manager_v2/sparseCache.h"

#include <cuda.h>

#include <cstddef>
#include <cstdint>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! Written to an output slot that carries no selection, i.e. selection padding.
inline constexpr int32_t kNoSparseSlot = -1;

//! Units that `tokens` reach: every whole unit, plus the growing one when the sparse cache
//! includes partial units.
//!
//! History rounds down, since a growing unit is not yet history; capacities, the copyable
//! range and a flush's end round up through this. The kernels and the host share it so that
//! device residency and host flushes agree.
[[nodiscard]] constexpr int32_t sparseUnitsReached(
    int32_t tokens, int32_t unitTokens, bool includePartialUnits) noexcept
{
    return tokens / unitTokens + static_cast<int32_t>(includePartialUnits && tokens % unitTokens != 0);
}

//! A life cycle's flush ranges hold these fields in order, each one batch wide. The host
//! stages them for a flush, and the history advance writes them on the device.
inline constexpr size_t kFlushFromUnit = 0;
inline constexpr size_t kFlushToUnit = 1;
inline constexpr size_t kFlushFromToken = 2;
inline constexpr size_t kFlushToToken = 3;
inline constexpr size_t kFlushRangeFields = 4;

//! These kernels enforce their preconditions by trapping, not by reporting: a violation is
//! a KVCM2 logic error, and the trap destroys the context, so no status could be read back.
//! A debug build names the condition before halting.

//! A list of units for the copy to move, compacted across rows.
//!
//! Each producer CTA claims a contiguous run with one `atomicAdd` on its list's counter and
//! writes its entries there, so the consumer walks a dense array: its grid follows the
//! machine rather than the worst case, and no warp is tied to a row that had no work. The
//! cost is that position no longer says which row an entry belongs to, so the entry says it.
//!
//! A fetch resolves one selection per launch and uses a single list, which every layer of
//! that selection then copies from. A write-back spans every layer of the life cycle at
//! once, so it takes one list per layer, chosen by the copied buffer's layer.
//!
//! Entry order is whatever the producer's CTAs raced to, which nothing depends on: the
//! entries name disjoint cells, so they may be applied in any order.
struct SparseWorkList
{
    //! [numLists][capacity] the row, the unit and the entry holding it.
    int32_t* row = nullptr;
    int32_t* ordinal = nullptr;
    int32_t* slot = nullptr;
    //! [numLists][capacity] the chunks of the unit to move, one bit per chunk. Null means
    //! every chunk, which is what a layout with one chunk per unit, a restore of a growing
    //! unit's prefix and any caller that predates per-chunk residency all want. A fetch
    //! names the chunks the selection needs and the cell does not yet hold; a write-back the
    //! chunks the cell holds.
    int32_t* mask = nullptr;
    //! [numLists] entries written so far. Zeroed before the producer runs; the consumer
    //! bounds its loop by it, which is why the count never crosses to the host.
    //! Null for a single fixed list of `capacity` entries: each producer overwrites its
    //! row's entry, using kNoSparseSlot when no partial-prefix restore is required.
    int32_t* total = nullptr;

    //! Entries one list holds, and the distance between consecutive lists. Zero for a single
    //! list.
    int32_t capacity = 0;
    //! Lists behind `total`, so a producer can bound the layer it indexes.
    int32_t numLists = 1;
};

//! Fetch statistics, as the device counter and as its host copy.
//!
//! The two figures the resolve produces, not the two a reader wants: `hits()` is their
//! difference and is never stored. Both count selection entries: `misses` counts the ones
//! whose unit was not resident with every chunk they read, so a unit several entries name
//! is missed by each of them though it is copied once. Partial-prefix restores are excluded
//! from both figures.
//!
//! `unsigned long long` rather than `uint64_t` because the device side accumulates with
//! `atomicAdd`, which has no overload for `unsigned long` on LP64.
//!
//! 64-bit because a step resolves millions of units per layer and a 32-bit pair would wrap.
struct SparseHitMiss
{
    //! Selection entries that named real history. Padding and in-flight units are neither
    //! hit nor miss, so neither reaches this.
    unsigned long long resolved;
    //! Of those, the ones the cache did not hold.
    unsigned long long misses;
    //! Chunk copies the misses asked for: per unit copied, one for each chunk it needed. With one
    //! chunk per unit and no unit named twice this equals `misses`; with several chunks it
    //! measures what a head-wise fetch saved.
    unsigned long long slices;

    //! Clamped, because a host copy races a running fetch and the two are separate atomics:
    //! a resolve can land between them and show a miss its selection has not been counted
    //! for yet. A diagnostic must not be able to report a negative.
    [[nodiscard]] unsigned long long hits() const noexcept
    {
        return resolved >= misses ? resolved - misses : 0;
    }
};

//! How full a request's sparse cache has been, for one life cycle.
//!
//! `peak` is the most entries one row had in use after a fetch's resolve: the entries
//! holding units the row named, the entries pinned in flight, and the entries its misses
//! took. A row needing more than `cells` cannot be resolved, so the gap between the two is
//! the room the fetches so far have left.
struct SparseCachePeakUse
{
    int32_t peak;
    int32_t cells;
};

//! One selection's resolve across a batch: turn each row's selection of unit ordinals into
//! cache entry indices, allocating entries for the units that are not resident.
//!
//! The scope is one selection, which is usually one layer: a layer's selection normally
//! depends on the previous layer's output, so they are not all known at the start of a
//! step and each gets its own call, letting the first layer's copies start as early as
//! possible. Where a model runs one indexer across several layers they are known together,
//! and those layers name one selection and resolve once between them.
//!
//! One result serves every sparse buffer of every layer in the selection, since they hold
//! the same units in mirrored cells and share one metadata row. Layouts are therefore
//! [row][...], with no buffer or layer dimension. Every array is device memory.
struct SparseResolveArgs
{
    //! [numRows] the arena slot each row holds, as Batch::sparseLeases() publishes it. A
    //! row holding kNoSparseLease has no reservation -- free, or a member that has
    //! suspended -- and is skipped.
    SparseLeaseIndex const* leases;
    //! The life cycle's arena, which every row's lease is addressed within.
    SparseArenaView arena;
    int32_t numRows;
    //! Which of the life cycle's selections this call resolves: the metadata row every
    //! sparse buffer of every layer naming that selection shares.
    int32_t selectionSlot;
    bool wideProbe = false; //!< Use the long-ordinal probe word.

    //! [numRows][selectionWidth] unit ordinals, negative where the selection is padded.
    //! An ordinal may repeat within a row: every position naming a unit resolves to the one
    //! entry holding it, and a unit that is not resident is given one entry and copied once.
    int32_t const* selected;
    //! Positions per row, uniform across requests so shapes stay static. A row carries a
    //! selection for each query its request feeds, so it may be wider than the cache has
    //! entries; what has to fit is the row's distinct units.
    int32_t selectionWidth;
    //! [numRows][selectionWidth] the chunks each selected unit is read through this call, one
    //! bit per chunk, or null for every chunk. A unit already resident is a hit only if the
    //! entry holds every chunk named here; otherwise just the missing chunks are listed for
    //! the copy. Every chunk a unit's reader reads must be named, because the attention that
    //! follows reads nothing the entry's validity bits do not cover.
    //!
    //! One CTA resolves a row, and it reads every entry's validity before any is written, so
    //! all of a row's selections are decided against the state the launch began with. The
    //! chunks the launch lists become valid for later launches, in stream order, which is
    //! after the copy that fills them.
    //!
    //! A row carrying masks names each unit once. A unit that is not resident is copied once,
    //! through the chunks of the position that took its miss on, so a second position naming
    //! it could read chunks the cell never receives; the resolve stops the device instead.
    int32_t const* unitMask = nullptr;

    //! [numRows] history length and capacity, in tokens, as Batch::watermarks() publishes
    //! them; `unitTokens` divides both to units. Taking the source and the divisor rather
    //! than the two derived counts keeps one truth, and spares the caller a conversion pass
    //! over arrays it would otherwise have to allocate.
    //!
    //! Device-resident because both move every step: a captured graph must read the current
    //! value rather than one baked in at capture.
    //!
    //! Ordinals below historyUnits are selectable history. Ordinals in
    //! [historyUnits, capacityUnits) are in flight and pinned against eviction. With
    //! includePartialUnits, write preparation restores the host prefix of the partially
    //! filled history unit when it reserves that unit's cell, before the model appends
    //! data; a selection resolve leaves that unit to it. See "Unflushed entries carry no
    //! state" in SPARSE_ATTENTION_DESIGN.md.
    int32_t const* historyTokens;
    int32_t const* capacityTokens;
    //! tokens_per_block / unitsPerPage, a per-layer-group constant.
    int32_t unitTokens;
    //! Round capacity up to a unit; write preparation restores a partial history prefix on
    //! a miss.
    bool includePartialUnits = false;

    //! [numRows][selectionWidth] entry index per selection, kNoSparseSlot where padded or
    //! where the row holds no reservation. One list serves every buffer of the layer.
    int32_t* outSlot;

    //! [numRows][maxInFlightUnits] entry index per in-flight unit, in ordinal order from
    //! historyUnits. Entries past the live count are left untouched. The model writes new
    //! KV through these, so they are resolved before the selection takes any victim.
    int32_t* inFlightSlot;
    //! Array stride, bounding capacityUnits - historyUnits. Follows from the configured in-flight token bound,
    //! so the shape stays static while the live count varies.
    int32_t maxInFlightUnits;

    //! The history units that were not resident, and the entries given to them. One list,
    //! since a call resolves one selection; every buffer of every layer naming that
    //! selection copies from it, each into its own mirror of the entry.
    //!
    //! Only complete history appears here. With includePartialUnits, write preparation
    //! restores a missing in-flight unit's nonempty host prefix through a separate fixed
    //! list indexed by row, and a selection resolve leaves that unit to it, so no copy in
    //! the compacted list lands on a token written to the unit.
    SparseWorkList work;
    //! [numRows] entries this row contributed. The copy does not read it -- it walks the
    //! compacted list -- but it is what makes a row's hit rate observable.
    int32_t* missCount;

    //! [1] the step this resolve belongs to, as a count that wraps into SparseEntry's
    //! timestamp field. Advanced once per step for the whole Batch, not once per resolve: a
    //! step runs one resolve per layer, and an entry's age is in steps.
    //!
    //! Device-resident for the reason the watermarks are: it moves every step, so a captured
    //! graph must read the current value rather than one baked in at capture.
    //!
    //! Whether the step also rebases follows from the value -- see SparseEntry::rebaseDue --
    //! so there is nothing beside it that could disagree with it.
    int32_t const* stepAge;

    //! Cumulative fetch statistics, which every row adds its own share of. Null skips it.
    //!
    //! Counted in the resolve because only the resolve can count either half: a padded
    //! selection entry is negative and an in-flight unit is not a selected-history lookup,
    //! neither of which the host can see. Both halves come from one pass, so they agree on what they count.
    //!
    //! A row adds its own contribution rather than anything reading a total afterwards. The
    //! step's counters are cleared once per publish, not per fetch, so a reader downstream
    //! would count two fetches of one layer twice.
    SparseHitMiss* hitMiss = nullptr;

    //! [1] the most entries a row has had in use after a resolve, which each row raises to
    //! its own count. Null skips it.
    //!
    //! Counted in the resolve for the reason the statistics are: a row's use is its distinct
    //! units, and a unit named twice or a padded position looks to the host like any other.
    int32_t* peakUse = nullptr;
};

//! Return the resolve's shared-memory requirement after checking it against the current
//! device's opt-in limit less the kernel's static shared memory. Used when constructing
//! the manager and before launching the kernel; also opts the kernel in to that limit.
//! Prefer a half-full probe table and allow up to two-thirds load if the preferred layout exceeds the limit.
[[nodiscard]] size_t checkedSparseResolveSharedBytes(
    int32_t entriesPerSelection, int32_t selectionWidth, int32_t maxInFlightUnits, bool wideProbe);

//! The most entries one selection's cache may hold for its resolve to fit the current
//! device with the given probe width, and at most SparseCacheConfig::kMaxCacheEntries.
//! Like the launch, it prefers the half-load probe table: the answer is the largest cache
//! beside that table when one holds the row, and otherwise the largest beside the fallback
//! table. checkedSparseResolveSharedBytes accepts every count up to it. Zero when no cache
//! fits beside a row of `selectionWidth` selected and `maxInFlightUnits` in-flight units.
[[nodiscard]] int32_t sparseResolveMaxCacheEntries(int32_t selectionWidth, int32_t maxInFlightUnits, bool wideProbe);

//! Multiprocessors `device` has, which is the one part of the grid sizing below that costs
//! a driver call and so the one part worth holding on to.
[[nodiscard]] int32_t sparseCopyMultiprocessors(CUdevice device);

//! Chunk size from which a fetch copies each work item with a whole CTA rather than a warp:
//! a host read that large needs a CTA's loads in flight to cover the link's latency.
inline constexpr uint32_t kSparseCtaCopyMinChunkBytes = 16 * 1024;

//! CTAs to give a copy: enough to fill a machine of `smCount` multiprocessors, capped by
//! what the most work items the list could ever hold occupy -- a CTA each when
//! `ctaPerItem`, as a fetch of chunks of at least kSparseCtaCopyMinChunkBytes copies them,
//! and a warp each otherwise -- since beyond that the extra CTAs would only exit.
//!
//! Fixed before a graph captures the copy, so it follows the machine rather than the step.
[[nodiscard]] int32_t sparseCopyGridCtas(int32_t workCapacity, int32_t smCount, bool ctaPerItem) noexcept;

//! Which way a unit moves between its cold page and its cache entry.
enum class SparseCopyDirection : uint8_t
{
    //! Host page -> cache entry, filling an entry the resolve allocated for a miss.
    kFetch = 0,
    //! Cache entry -> host page, writing back a unit the watermark has passed.
    kWriteBack = 1,
};

//! Vector type one pool's copy moves at a time, chosen from the layout's sizes alone.
//!
//! Sizes rather than addresses, so the width is a property of the layout and can live in a
//! descriptor built once. The two base pointers are checked against it on the host, where a
//! misaligned pool is a configuration error worth naming rather than a case to handle.
enum class SparseCopyWidth : uint8_t
{
    kByte = 0,
    kWord = 1,
    kWord2 = 2,
    kWord4 = 3,
};

//! A maximal set of consecutive buffers sharing a pool, as the buffer plan groups them.
//!
//! Host-side only: it is what the manager knows about a pool, before the Batch folds each
//! buffer's own slot and index-table entry into the per-buffer descriptors below. Buffers
//! are ordered (layer, pool), so a run never spans layers.
struct SparseCopyRun
{
    int32_t bufferBase;
    int32_t numBuffers;
    //! Base of this pool's region in the cell arena, before a buffer's slot is added.
    CUdeviceptr deviceBase;
    uint32_t bufferBytes;
    int32_t cellsPerBuffer;
    int32_t cellsPerLease;
    uint32_t hostPageStride;
    SelectionUnitLayout layout;
    SparseCopyWidth width;
};

//! One buffer's share of a copy: everything a block needs that does not vary per work item.
//!
//! Device-resident and constant for the Batch's lifetime. Every field derives from the
//! buffer plan and the index tables, both fixed at construction, so these are built and
//! uploaded once -- which is what lets a captured graph replay a copy without any host
//! write, and what lets every buffer of every pool share one launch.
//!
//! Per buffer rather than per pool so a block resolves itself in a single load, and so the
//! two indirections a pool-level descriptor needs -- the buffer's slot within its pool and
//! its entry within the page table -- can be folded in here instead of being paid per work
//! item.
//!
//! Sixteen-byte aligned and exactly four of them wide, so the load vectorises. The fields
//! are 32-bit: a page and a cell are far smaller than 4 GiB, and a lease is held as a cell
//! count because its bytes are not -- its pool holds every layer's buffers. Only their
//! products with an index need the wider type.
struct alignas(16) SparseCopyDesc
{
    //! Base this buffer's converted page indices are relative to. Shared by the buffers of
    //! one run: the converted index already carries each buffer's own offset within the
    //! coalesced page, which is why the pool's slot size plays no part and the stride below
    //! is one buffer.
    CUdeviceptr hostBase;
    //! Converted page indices, already at this buffer's entry, so a row's run of blocks is
    //! `pageTable[row * pageTableStride ...]`. Buffers that merged onto one index table
    //! share an entry and so share this pointer; buffers of one request do not.
    int32_t const* pageTable;
    //! This buffer's sub-region of its pool in the cell arena, which is the pool's base
    //! plus its slot there. A lease's cells follow at `leaseIndex * cellsPerLease` cells.
    CUdeviceptr deviceBase;

    uint32_t hostPageStride;
    uint32_t pageTableStride;
    //! Blocks a row's page table describes; an ordinal past them is outside this call.
    uint32_t numBlocks;
    //! Cells one lease takes in this pool's region. Its bytes can pass 4 GiB, so a lease's
    //! offset is formed in 64 bits from this and `cellBytes`.
    uint32_t cellsPerLease;
    //! Bytes of one cell, which is one buffer's worth of pages.
    uint32_t cellBytes;

    SelectionUnitLayout layout;

    SparseCopyWidth width;
    //! Zero retains whole-unit write-back; otherwise each chunk contains contiguous
    //! groups of this many tokens. Preserves the descriptor's 64-byte footprint.
    uint16_t writeBackGranularity = 0;
};

static_assert(sizeof(SparseCopyDesc) == 64, "A copy descriptor is meant to be four vector loads");

//! Move units between their cold pages and their cache entries.
//!
//! The default codec relocates buffer bytes verbatim, so a unit has the same internal
//! shape on both sides and one layout describes both; only the buffer's offset within a
//! page and the unit's index differ. See "Fast path: a layout value" in
//! SPARSE_ATTENTION_DESIGN.md.
//!
//! Both directions use the same addressing: the cold side is reached through the page
//! table by unit ordinal, the hot side through the cache page list by entry index. Only
//! which of the two is the source changes.
struct SparseUnitCopyArgs
{
    //! [numRows] the arena slot each row holds; a batched copy spans rows whose cells
    //! belong to different requests and so are not contiguous. kNoSparseLease means the
    //! row holds no reservation.
    SparseLeaseIndex const* leases;
    //! The life cycle's arena: where a lease's cells sit, and the per-buffer pool slots.
    SparseArenaView arena;
    int32_t numRows;

    //! One descriptor per BufferId of the life cycle, indexed by `blockIdx.y` directly.
    SparseCopyDesc const* copyDesc;

    //! The buffers this call covers: `numBuffers` of them from `bufferBase`, which for a
    //! fetch is one layer's and for a write-back is the life cycle's. Consecutive, because
    //! buffers are grouped by layer and, within a layer, by pool.
    int32_t bufferBase;
    int32_t numBuffers;

    SparseCopyDirection direction;

    //! Selection units one page holds. A life cycle's property, so every pool shares it.
    int32_t unitsPerPage;

    //! The work list: the resolve's misses when fetching, the flush list when writing back.
    //! Compacted, so a warp takes the next entry rather than the next slot of a row that may
    //! hold nothing. The pools of one layer share it, because they hold the same units.
    SparseWorkList work;

    //! CTAs along the work dimension. A work item is one warp's worth -- a selection unit is
    //! 288 bytes of NVFP4 data or 36 of scales, which is 18 or 36 lanes, so a block per item
    //! would leave most of it idle -- and the warps walk the list with a grid-stride loop.
    //! A fetch of chunks of at least kSparseCtaCopyMinChunkBytes is the exception: each of
    //! its items takes a whole CTA, and the CTAs walk the list instead.
    //!
    //! Sized from the machine, not the work: the fetch is captured in a graph, so the grid
    //! is fixed before anyone knows how many units a step will miss. The device-side total
    //! is what the loop actually follows. sparseCopyGridCtas gives the size.
    int32_t gridCtas;

    //! Optional [numRows] token bounds for partial-unit write-back. Descriptors opt
    //! into copying this range, rounded out to their contiguous token groups.
    int32_t const* fromTokens = nullptr;
    int32_t const* toTokens = nullptr;
    int32_t unitTokens = 1;
};

//! Widest vector a pool's layout admits, from its sizes alone. A layout admitting none
//! falls to bytes, so there is never a tail to handle in the kernel.
[[nodiscard]] SparseCopyWidth sparseCopyWidth(
    SelectionUnitLayout const& layout, uint64_t hostPageStride, uint64_t bufferBytes);

//! Bytes one `width` moves, for the caller that has to check its bases against it.
[[nodiscard]] size_t sparseCopyWidthBytes(SparseCopyWidth width) noexcept;

//! Launch the copies for every pool at once: the grid is `(gridCtas, numBuffers)`, where the
//! buffers of every pool form one flat range.
//!
//! One launch rather than one per pool, because nothing orders the pools against each other
//! -- their cells are disjoint and the converted table they share is read-only -- and a
//! single grid both runs them concurrently and lets every one of them carry the programmatic
//! dependency on the kernel that produced the work list.
//!
//! Enrolled in PDL when the environment enables it. The kernel resolves its pool, buffer and
//! list before waiting, so a block is resident and addressed by the time its producer drains.
void launchSparseUnitCopy(SparseUnitCopyArgs const& args, CUstream stream);

//! Turn a resolve's entry indices into the index list an attention kernel can read.
//!
//! The entry index the resolve produced is private to the cache: it names a unit within a
//! layer's partition. What a consumer needs is a value in the expanded index space,
//! `(page * buffersPerSlot + cell) * unitsPerPage + unit`.
//!
//! The result is compact -- one entry per selection slot, in the selection's own order --
//! which is the shape every sparse attention consumer takes: a token-sparse kernel reads it
//! in place of its page table, a block-sparse kernel beside one.
//!
//! The buffer dimension cannot be collapsed. A layer's buffers share the resolve but not
//! their cells, because the cache packs one buffer's entries densely across every cell of
//! the pages it reserved rather than leaving each at its nominal cell of a coalesced slot.
//! So one selection resolves to a different index per buffer.
struct SparseOutIndexArgs
{
    //! [numRows] the arena slot each row holds; a row holding kNoSparseLease is filled
    //! with kBadPageIndex and nothing else, which is what a free row should look like.
    SparseLeaseIndex const* leases;
    //! The life cycle's arena, which turns a lease into the cells its indices name.
    SparseArenaView arena;
    int32_t numRows;

    //! [numRows][selectionWidth] the ordinals selected, and the entries the resolve gave
    //! them. Negative in either array means the slot carried no selection.
    //!
    //! The write-index path passes no `selected`: its slots are the resolve's in-flight
    //! array, a row of `selectionWidth` units per request, which names its own live span.
    int32_t const* selected;
    int32_t const* outSlot;
    int32_t selectionWidth;

    //! [numRows][outBuffers][selectionWidth] written in full: entry `k` is the index
    //! holding `selected[row][k]` for the buffer, and kBadPageIndex where the selection is
    //! padded or the row holds no reservation. Padding stays where the selection put it
    //! rather than being packed out, so slot `k` of the output and slot `k` of the
    //! selection describe the same unit.
    //!
    //! One call fills `numBuffers` of the row's `outBuffers` entries, starting at `outBase`,
    //! because a call serves one pool while the caller asks for a whole layer.
    int32_t* out;
    int32_t outBuffers;
    int32_t outBase;

    //! The buffers this call writes, as for the copy.
    int32_t bufferBase;
    int32_t numBuffers;

    int32_t cellsPerBuffer;
    int32_t cellsPerLease;
    int32_t unitsPerPage;
};

//! Launch the index scatter. One CTA per (row, buffer).
void launchSparseOutIndices(SparseOutIndexArgs const& args, CUstream stream);

//! Collect the entries holding units the watermark has just passed, so they can be written
//! back to their host pages.
//!
//! Found by scanning the reverse map rather than probing: the units wanted are a contiguous
//! ordinal range, and the map has to be read in full either way.
struct SparseFlushListArgs
{
    //! [numRows] the arena slot each row holds. kNoSparseLease means the row holds no
    //! reservation and is skipped, as in the fetch.
    SparseLeaseIndex const* leases;
    //! The life cycle's arena, which every row's lease is addressed within.
    SparseArenaView arena;
    int32_t numRows;

    //! [numRows] each: the unit ordinals that row's watermark moved across, as [from, to).
    //! Device resident for the same reason the resolve's watermarks are.
    int32_t const* fromUnits;
    int32_t const* toUnits;

    //! Units to write back and the entries holding them: one list per layer, because the
    //! copy that consumes it walks buffers and a buffer belongs to one layer. Batch-owned,
    //! so one launch covering every row hands the copy one pointer -- the reservation in a
    //! row's lease is its own, but this is the step's.
    SparseWorkList work;
    //! [numRows][numLayers] entries this (row, layer) contributed, for the same reason the
    //! resolve keeps its miss count: the copy does not need it, an observer does.
    int32_t* outCount;
};

//! Launch the flush-list scan. One CTA per (layer, row).
void launchSparseFlushList(SparseFlushListArgs const& args, CUstream stream);

//! Staged in place of a row's history when the device holds the row's current value, so a
//! publish leaves it alone. A history is never negative.
inline constexpr int32_t kKeepSparseHistory = -1;

//! Advance each row's history watermark by a token count the device holds, and name the
//! units every life cycle has to write back for it.
//!
//! A step that writes several tokens per request and keeps a prefix of them produces the
//! count kept on the device. The host can then state neither the new history nor the units
//! it passes, so this reads the count, writes the ranges the flush-list scan reads, and
//! moves the watermark the resolves read.
struct SparseHistoryAdvanceArgs
{
    //! [numRows] the arena slot each row holds, kNoSparseLease for a row the last publish
    //! left free.
    SparseLeaseIndex const* leases;
    int32_t numRows;

    //! Optional [numInputs] forward-position to Batch-row map, naming members only: a row it
    //! names twice, or one holding no lease, stops the device. Without it the input is in row
    //! order, and a row holding no lease is left alone whatever `advance` holds for it.
    int32_t const* batchRows;
    int32_t numInputs;

    //! [numInputs] tokens kept, in the same order as batchRows. Zero keeps the current history.
    int32_t const* advance;

    //! [numRows] history length and capacity, in tokens, as the resolves read them. The
    //! history is advanced in place. An advance that is negative or passes the row's capacity
    //! stops the device: the tokens between were never written.
    int32_t* historyTokens;
    int32_t const* capacityTokens;

    //! [numLifeCycles] tokens one selection unit holds, zero for a life cycle with no sparse
    //! fetch path. One token count quantises differently per life cycle.
    int32_t const* unitTokens;
    int32_t numLifeCycles;

    //! [numLifeCycles][kFlushRangeFields][numRows] the unit ordinals and tokens each row's
    //! watermark crossed, in the kFlush* field order: the arrays SparseFlushListArgs::fromUnits
    //! and toUnits name per life cycle, then the token bounds. Units round down at both ends,
    //! so a life cycle that includes partial units cannot be advanced here.
    int32_t* flushRanges;
};

//! Launch the history advance: one CTA, which checks a map against a shared-memory bitmap of
//! the rows it has named, so the check costs one pass over the inputs.
void launchSparseHistoryAdvance(SparseHistoryAdvanceArgs const& args, CUstream stream);

//! Carry the staged histories into the array the resolves read, leaving a row alone where
//! the stage holds kKeepSparseHistory.
struct SparseHistoryPublishArgs
{
    //! [numRows] a row's history in tokens, or kKeepSparseHistory.
    int32_t const* staged;
    //! [numRows] the histories the resolves read.
    int32_t* historyTokens;
    int32_t numRows;
};

//! Launch the history publish. One thread per row.
void launchSparseHistoryPublish(SparseHistoryPublishArgs const& args, CUstream stream);

//! Precomputed launch parameters for sparseResolveKernel on one life cycle shape.
struct SparseResolveLaunchPlan
{
    int32_t tableSize = 0;
    size_t sharedBytes = 0;
    int threads = 0;
};

//! Validate a resolve shape, opt the current CUDA context into dynamic shared memory,
//! and precompute the launch parameters for repeated launches on this context.
[[nodiscard]] SparseResolveLaunchPlan prepareSparseResolveLaunch(
    int32_t entriesPerSelection, int32_t selectionWidth, int32_t maxInFlightUnits, bool wideProbe);

//! Launch the resolve. One CTA per row; enqueues and returns.
//!
//! Rejects shapes that are inconsistent or need more shared memory than the device allows.
void launchSparseResolve(SparseResolveArgs const& args, CUstream stream);

//! Launch a resolve with launch parameters prepared in the owning CUDA context during setup.
void launchPreparedSparseResolve(SparseResolveArgs const& args, SparseResolveLaunchPlan const& plan, CUstream stream);

//! Parameters for open-addressed shared-memory deduplication of speculative verify selections.
//!
//! Deduplicates `[batch, qLen, topkWidth]` into `[batch, qLen * topkWidth]` by keeping each
//! valid unit ordinal at its earliest flat index and setting duplicates and invalid entries to -1.
//! Writes the canonical flat index of each valid entry into `remap [batch, qLen, topkWidth]`.
struct MergeVerifySelectionsArgs
{
    int32_t const* topk = nullptr;
    int32_t const* lengths = nullptr;
    int32_t* selected = nullptr;
    int32_t* units = nullptr;
    int32_t* remap = nullptr;

    int32_t batch = 0;
    int32_t qLen = 0;
    int32_t topkWidth = 0;
    int32_t unitTokens = 1;

    int64_t strideB = 0;
    int64_t strideQ = 0;
    int64_t strideK = 0;
    int64_t strideL = 1;
    int64_t strideSB = 0;
    int64_t strideSK = 0;
    int64_t strideU = 1;
    int64_t strideRB = 0;
    int64_t strideRQ = 0;
    int64_t strideRK = 0;
};

//! Return dynamic shared memory bytes per CTA for mergeVerifySelectionsKernel at `width = qLen * topkWidth`.
[[nodiscard]] size_t mergeVerifySelectionsSmemBytes(int32_t width) noexcept;

//! Return the current context's dynamic shared-memory limit for mergeVerifySelectionsKernel.
[[nodiscard]] size_t mergeVerifySelectionsSmemLimitBytes();

//! Launch mergeVerifySelectionsKernel with one CTA per request and PDL enabled.
//! Call mergeVerifySelectionsSmemLimitBytes() or run outside graph capture first when the shape
//! needs more than 48 KiB of dynamic shared memory during CUDA graph capture.
void launchMergeVerifySelections(MergeVerifySelectionsArgs const& args, CUstream stream);

//! Parameters for fused verify deduplication and Batch-row history-unit scatter.
//!
//! Deduplicates `[batch, qLen, topkWidth]` into `remap [batch, qLen, topkWidth]`, writes each
//! live request's history-masked union (`0 <= val < min(maxUnits, historyUnits)`) into
//! `selectedHistory[batchRow, :selectedWidth]`, and fills inactive rows and trailing slots with -1.
struct MergeAndSelectVerifyHistoryArgs
{
    int32_t const* topk = nullptr;
    int32_t const* lengths = nullptr;
    int32_t const* batchRows = nullptr;
    int32_t const* activeCount = nullptr;
    int32_t const* historyLengths = nullptr;
    int32_t* selectedHistory = nullptr;
    int32_t* units = nullptr;
    int32_t* remap = nullptr;

    int32_t batch = 0;
    int32_t numRows = 0;
    int32_t qLen = 0;
    int32_t topkWidth = 0;
    int32_t selectedWidth = 0;
    int32_t unitTokens = 1;

    int64_t strideB = 0;
    int64_t strideQ = 0;
    int64_t strideK = 0;
    int64_t strideL = 1;
    int64_t strideBR = 1;
    int64_t strideH = 1;
    int64_t strideSB = 0;
    int64_t strideSK = 0;
    int64_t strideU = 1;
    int64_t strideRB = 0;
    int64_t strideRQ = 0;
    int64_t strideRK = 0;
};

//! Return the current context's dynamic shared-memory limit for mergeAndSelectVerifyHistoryKernel.
[[nodiscard]] size_t mergeAndSelectVerifyHistorySmemLimitBytes();

//! Launch mergeAndSelectVerifyHistoryKernel with one CTA per Batch row and PDL enabled.
//! Call mergeAndSelectVerifyHistorySmemLimitBytes() or run outside graph capture first when the
//! shape needs more than 48 KiB of dynamic shared memory during CUDA graph capture.
void launchMergeAndSelectVerifyHistory(MergeAndSelectVerifyHistoryArgs const& args, CUstream stream);

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
