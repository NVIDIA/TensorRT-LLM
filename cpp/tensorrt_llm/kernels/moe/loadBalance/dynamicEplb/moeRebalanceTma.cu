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
/* SM-driven unicast -> multicast copy, PTX 9.1 / CUDA 13.1 or newer.
 * One aligned TMA load handles each eligible 8 KiB logical slice. Physical
 * scratch slots include 16 bytes of padding for aligned head/tail accesses.
 *
 * Each communication warp owns a near-equal share of all whole 8 KiB slots, split into two
 * banks. A bank is one bulk group containing all of its 8 KiB slice slots.
 * A producer warp issues UC loads; its consumer warp issues MC stores.
 * Per-bank alternating tickets protect slot metadata and shared-memory reuse.
 * This permits every allocated slot to participate even when one warp owns
 * many slots, without exceeding the ISA's outstanding bulk-group limit.
 *
 * The copy runs as the second phase of one kernel whose first phase is the
 * HALO-Q scheduler that produces its plan.
 */
#include "tensorrt_llm/kernels/moe/loadBalance/dynamicEplb/moeRebalanceHaloQ.h"
#include "tensorrt_llm/kernels/moe/loadBalance/dynamicEplb/moeRebalanceHaloQKernel.cuh"
#include "tensorrt_llm/kernels/moe/loadBalance/dynamicEplb/moeRebalancePlanPolicy.h"
#include "tensorrt_llm/kernels/moe/loadBalance/dynamicEplb/moeRebalanceTma.h"
#include "tensorrt_llm/kernels/moe/loadBalance/dynamicEplb/moeRebalanceTmaGpuPlanBuilder.cuh"

#include <cuda.h>
#include <cuda/ptx>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <new>

#if CUDART_VERSION < 13010
#error "TMA multicast copy requires CUDA >= 13.1 (PTX >= 9.1)"
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#error "TMA multicast copy requires SM90 or newer"
#endif

namespace
{
constexpr unsigned kSlice = MEGAMOE_TMA_COPY_SLICE_BYTES;
constexpr unsigned kSlotControlBytes = MEGAMOE_TMA_COPY_SLOT_CONTROL_BYTES;
constexpr unsigned kSlotDataBytes = MEGAMOE_TMA_COPY_SLOT_DATA_BYTES;
constexpr unsigned kCoalesced = 4U;
constexpr unsigned kFallbackBulk = 8U;
constexpr unsigned kUnicast = 16U;

struct alignas(16) SlotControl
{
    unsigned long long barrier;
    unsigned phase;
    unsigned reserved; // head=1, tail=2, coalesced=4, fallback-has-bulk=8, unicast=16
    uint64_t fast_dst;
    unsigned fast_bytes;
    unsigned fast_padding; // first slot in each bank: even=free, odd=ready ticket
};

static_assert(kSlotControlBytes == 32, "cached consume requires 32-byte control");
static_assert(offsetof(SlotControl, fast_dst) == 16, "cached destination alignment");
static_assert(offsetof(SlotControl, fast_bytes) == 24, "cached byte-count offset");
static_assert(kSlotDataBytes == kSlice + 16, "one aligned edge of slot padding");
static_assert(sizeof(SlotControl) == kSlotControlBytes, "shared slot control ABI");
static_assert(kSlotDataBytes % 16 == 0, "TMA slot alignment");
static_assert(sizeof(MegamoeTmaCopySegment) == 4 * sizeof(uint64_t), "segment ABI");
static_assert(sizeof(MegamoeTmaCopyRange) == 10 * sizeof(uint64_t), "range ABI");
static_assert(sizeof(MegamoeTmaCopyConfig) == 88, "configuration ABI");

__device__ __forceinline__ unsigned shared_address(void const* p)
{
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void initialize_barrier(SlotControl* slot)
{
    unsigned bar = shared_address(&slot->barrier);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
    slot->phase = 0;
    slot->reserved = 0;
    slot->fast_padding = 0;
}

__device__ __forceinline__ void expect_slice(SlotControl* slot, unsigned bytes)
{
    unsigned bar = shared_address(&slot->barrier);
    unsigned long long arrival;
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %0, [%1], %2;"
                 : "=l"(arrival)
                 : "r"(bar), "r"(bytes)
                 : "memory");
    asm volatile("" ::"l"(arrival));
}

__device__ __forceinline__ void load_fragment(unsigned char* buffer, SlotControl* slot, uint64_t src, unsigned bytes)
{
    unsigned bar = shared_address(&slot->barrier);
    unsigned smem = shared_address(buffer);
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];" ::"r"(smem),
        "l"(src), "r"(bytes), "r"(bar)
        : "memory");
}

__device__ __forceinline__ void await_slice(SlotControl* slot)
{
    unsigned ready;
    unsigned bar = shared_address(&slot->barrier);
    unsigned phase = slot->phase;
    do
    {
        asm volatile(
            "{ .reg .pred p; "
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2; "
            "selp.u32 %0, 1, 0, p; }"
            : "=r"(ready)
            : "r"(bar), "r"(phase)
            : "memory");
        if (!ready)
            __nanosleep(32);
    } while (!ready);
    // Only a slot that actually issued and completed TMA advances its phase.
    slot->phase = phase ^ 1U;
}

__device__ __forceinline__ void multicast_slice(uint64_t dst, unsigned char const* buffer, unsigned bytes)
{
    unsigned smem = shared_address(buffer);
    asm volatile(
        "multimem.cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(smem), "r"(bytes)
        : "memory");
}

__device__ __forceinline__ void multicast_edge(uint64_t dst, unsigned char const* buffer, uint16_t mask)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned smem = shared_address(buffer);
    asm volatile(
        "multimem.cp.async.bulk.global.shared::cta.bulk_group.cp_mask "
        "[%0], [%1], 16, %2;" ::"l"(dst),
        "r"(smem), "h"(mask)
        : "memory");
#else
    // coalesced_copy_flags() is zero on these targets; never use .cp_mask on SM90.
    asm volatile("trap;" ::: "memory");
#endif
}

// Owner-direct unicast: the same bulk group, into one peer's mapped row.
__device__ __forceinline__ void unicast_slice(uint64_t dst, unsigned char const* buffer, unsigned bytes)
{
    unsigned smem = shared_address(buffer);
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(smem), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void unicast_edge(uint64_t dst, unsigned char const* buffer, uint16_t mask)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned smem = shared_address(buffer);
    asm volatile(
        "cp.async.bulk.global.shared::cta.bulk_group.cp_mask "
        "[%0], [%1], 16, %2;" ::"l"(dst),
        "r"(smem), "h"(mask)
        : "memory");
#else
    // coalesced_copy_flags() is zero on these targets; never use .cp_mask on SM90.
    asm volatile("trap;" ::: "memory");
#endif
}

__device__ __forceinline__ void store_slice(uint64_t dst, unsigned char const* buffer, unsigned bytes, bool unicast)
{
    if (unicast)
        unicast_slice(dst, buffer, bytes);
    else
        multicast_slice(dst, buffer, bytes);
}

__device__ __forceinline__ void store_edge(uint64_t dst, unsigned char const* buffer, uint16_t mask, bool unicast)
{
    if (unicast)
        unicast_edge(dst, buffer, mask);
    else
        multicast_edge(dst, buffer, mask);
}

// Exact 32-bit stores; the final full-write wait and READY fences cover both kinds.
__device__ __forceinline__ void store_word(uint64_t dst, unsigned value, bool unicast)
{
    if (unicast)
        asm volatile("st.global.u32 [%0], %1;" ::"l"(dst), "r"(value) : "memory");
    else
        asm volatile("multimem.st.relaxed.sys.global.u32 [%0], %1;" ::"l"(dst), "r"(value) : "memory");
}

__device__ __forceinline__ void wait_older_reads()
{
    asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
}

__device__ __forceinline__ void wait_all_reads()
{
    // Buffer reuse only requires completion of the SMEM reads. Destination
    // writes are drained separately before publishing READY.
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

__device__ __forceinline__ void wait_all_writes()
{
    // Deliberately no .read: the multicast destination writes must be complete.
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

__device__ __forceinline__ void system_publish_fence()
{
    asm volatile("fence.proxy.alias;" ::: "memory");
    asm volatile("fence.release.sys;" ::: "memory");
}

__device__ __forceinline__ void multicast_generation(uint64_t flag_mc, uint64_t generation)
{
    // The notification uses the same MC backing/UC acquire protocol as the
    // former copy-engine terminal. Publish only after all issuers' writes.
    system_publish_fence();
    asm volatile("multimem.st.release.sys.global.u64 [%0], %1;" ::"l"(flag_mc), "l"(generation) : "memory");
    asm volatile("fence.proxy.alias;" ::: "memory");
}

/* Helper residency of one layer: the expert that each rank's helper slot holds,
 * int32 [world][helper_count], -1 when unknown. Every rank keeps an identical
 * table because it changes only from the replicated HALO-Q placement. */
struct HelperResidency
{
    int* table;
    int const* placement; // HALO-Q workspace: epoch, count, six capacity-strided fields.
    int capacity;
    int helpers;
    int world;
};

// After a copy, every member of each broadcast's team holds its expert in the
// broadcast's helper slot.
__device__ __forceinline__ void update_helper_residency(HelperResidency const& residency)
{
    int const count = __ldcg(residency.placement + 1);
    int const used = count < 0 ? 0 : (count > residency.capacity ? residency.capacity : count);
    int const* fields = residency.placement + 2;
    for (int broadcast = 0; broadcast < used; ++broadcast)
    {
        int const expert = __ldcg(fields + broadcast);
        int const begin = __ldcg(fields + 2 * residency.capacity + broadcast);
        int const size = __ldcg(fields + 3 * residency.capacity + broadcast);
        int const helper = __ldcg(fields + 5 * residency.capacity + broadcast);
        if (helper < 0 || helper >= residency.helpers || begin < 0 || size <= 0 || begin + size > residency.world)
            continue;
        for (int rank = begin; rank < begin + size; ++rank)
            residency.table[rank * residency.helpers + helper] = expert;
    }
}

__device__ __forceinline__ void finish_cta_and_notify(
    unsigned* completed_ctas, uint64_t flag_mc, uint64_t generation, HelperResidency const* residency = nullptr)
{
    unsigned previous;
    // A release/acquire RMW chain combines the completed payload of all CTAs.
    // No CTA waits for another: oversubscribed grids cannot deadlock here.
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(previous) : "l"(completed_ctas) : "memory");
    if (previous == gridDim.x - 1)
    {
        // All RMWs are done. The next launch is ordered after this kernel, so
        // the last CTA can rearm the counter without a host memset each time.
        asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" ::"l"(completed_ctas) : "memory");
        multicast_generation(flag_mc, generation);
        // Every CTA read the table before joining the chain; the next copy of
        // this layer is a later kernel on the same stream.
        if (residency != nullptr)
            update_helper_residency(*residency);
    }
}

struct Slice
{
    uint64_t begin;
    uint64_t end;
    uint64_t segment_begin;
    uint64_t segment_end;
    bool unicast; // The slice's range stores to unicast destinations.
};

struct Fragment
{
    uint64_t src;
    uint64_t dst;
    unsigned bytes;
    unsigned scalar_prefix;
    unsigned bulk_bytes;
    unsigned smem_offset;
};

__device__ __forceinline__ Slice locate_slice(MegamoeTmaCopySegment const* segments, MegamoeTmaCopyRange const* ranges,
    uint64_t range_count, uint64_t ordinal, uint64_t* linearSlices = nullptr)
{
    uint64_t lo = 0, hi = range_count;
    while (lo < hi)
    {
        uint64_t mid = lo + (hi - lo) / 2;
        if (ordinal < ranges[mid].prefix_end)
            hi = mid;
        else
            lo = mid + 1;
    }
    const MegamoeTmaCopyRange range = ranges[lo];
    const uint64_t local = ordinal - (range.prefix_end - range.slice_count);
    uint64_t slice = range.first_slice + local * range.slice_stride;
    if (range.slice_divisor != 1)
    {
        // floor(n/d) from a cold-computed reciprocal; the low estimate is at
        // most one short. No runtime integer division in the TMA issue loop.
        const uint64_t estimate = __umul64hi(slice, range.slice_reciprocal);
        slice = estimate + (slice - estimate * range.slice_divisor >= range.slice_divisor);
    }
    const uint64_t begin = slice * kSlice;
    const uint64_t remaining = range.bytes - begin;
    if (linearSlices)
    {
        const uint64_t full = remaining / kSlice;
        const uint64_t count = range.prefix_end - ordinal;
        *linearSlices = range.slice_stride == 1 && range.slice_divisor == 1 ? (full < count ? full : count) : 0;
    }
    const uint64_t end = begin + (remaining < kSlice ? remaining : kSlice);
    const uint64_t segment_end = range.segment_begin + range.segment_count;
    lo = range.segment_begin;
    hi = segment_end;
    while (lo < hi)
    {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (segments[mid].virtual_begin + segments[mid].bytes <= begin)
            lo = mid + 1;
        else
            hi = mid;
    }
    return Slice{begin, end, lo, segment_end, (range.flags & MEGAMOE_TMA_COPY_RANGE_UNICAST) != 0};
}

__device__ __forceinline__ Fragment locate_fragment(Slice const& slice, MegamoeTmaCopySegment const& segment)
{
    const uint64_t begin = slice.begin > segment.virtual_begin ? slice.begin : segment.virtual_begin;
    const uint64_t segment_end = segment.virtual_begin + segment.bytes;
    const uint64_t end = slice.end < segment_end ? slice.end : segment_end;
    unsigned const bytes = static_cast<unsigned>(end - begin);
    const uint64_t offset = begin - segment.virtual_begin;
    const uint64_t src = segment.src + offset, dst = segment.dst + offset;
    // UC -> SMEM alignment depends only on the source. A differently aligned
    // MC destination can consume the staged data with exact 32-bit stores.
    unsigned prefix = static_cast<unsigned>((16U - (src & 15U)) & 15U);
    if (prefix > bytes)
        prefix = bytes;
    unsigned const bulk = (bytes - prefix) & ~15U;
    // The virtual concat is NOT a physical address space. Align each bulk
    // fragment's scratch area independently; a preceding 4/8/12-byte plane
    // must not force the next large weight onto the scalar path.
    // end_of_bulk <= align_up(fragment_virtual_end,16) <= 8192, and the
    // next fragment's aligned start is no smaller. Scratch regions are disjoint.
    unsigned const smem_offset = static_cast<unsigned>((begin - slice.begin + prefix + 15U) & ~uint64_t(15U));
    return Fragment{src, dst, bytes, prefix, bulk, smem_offset};
}

// Only a virtual slice entirely contained in one physical segment can use
// one padded, aligned TMA load. Other slices retain exact scalar edge copies.
// The NOMINAL aligned 16-byte accesses, not just their masks, must lie within
// the original source and destination intervals. No small-plane overread.
__device__ __forceinline__ unsigned coalesced_copy_flags(
    Slice const& slice, MegamoeTmaCopySegment const& segment, Fragment const& f)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (slice.begin < segment.virtual_begin || slice.end > segment.virtual_begin + segment.bytes
        || ((f.src ^ f.dst) & 15U) || segment.bytes < 16)
        return 0;
    unsigned const tail = f.bytes - f.scalar_prefix - f.bulk_bytes;
    unsigned const flags = (f.scalar_prefix ? 1U : 0U) | (tail ? 2U : 0U);
    const uint64_t first_src = f.src & ~uint64_t(15);
    const uint64_t first_dst = f.dst & ~uint64_t(15);
    const uint64_t last_src = (f.src + f.bytes - 1) & ~uint64_t(15);
    const uint64_t last_dst = (f.dst + f.bytes - 1) & ~uint64_t(15);
    // Subtraction form also avoids overflow of a one-past/rounded-up pointer.
    if (first_src < segment.src || first_dst < segment.dst || last_src < segment.src || last_dst < segment.dst
        || last_src - segment.src > segment.bytes - 16 || last_dst - segment.dst > segment.bytes - 16)
        return 0;
    return flags | kCoalesced;
#else
    return 0;
#endif
}

__device__ __forceinline__ uint16_t edge_byte_mask(unsigned begin, unsigned bytes)
{
    // begin+bytes <= 16; the shift is evaluated in 32 bits.
    return static_cast<uint16_t>(((1U << bytes) - 1U) << begin);
}

struct CopySpan
{
    uint64_t first;
    uint64_t end; // Exclusive ordinal. Prefetch advances monotonically across banks.
    uint64_t src;
    uint64_t dst;
    unsigned flags;
};

__device__ __forceinline__ void prefetch_bank(MegamoeTmaCopySegment const* segments, MegamoeTmaCopyRange const* ranges,
    uint64_t range_count, uint64_t ordinal_base, uint64_t ordinal_stride, uint64_t sequence, unsigned char* warp_buffer,
    SlotControl* warp_control, int slot_start, int count, CopySpan* span)
{
    for (int i = 0; i < count; ++i)
    {
        auto const ordinal = ordinal_base + ordinal_stride * (sequence + i);
        SlotControl* slot = warp_control + slot_start + i;
        unsigned char* slot_buffer = warp_buffer + static_cast<size_t>(slot_start + i) * kSlotDataBytes;
        if (span && ordinal < span->end)
        {
            auto const offset = (ordinal - span->first) * kSlice;
            auto const src = span->src + offset;
            auto const bytes = (src & 15U) ? kSlice + 16U : kSlice;
            slot->reserved = span->flags;
            slot->fast_dst = span->dst + offset;
            slot->fast_bytes = kSlice;
            expect_slice(slot, bytes);
            load_fragment(slot_buffer, slot, src & ~uint64_t(15), bytes);
            continue;
        }
        uint64_t linearSlices;
        const Slice slice = locate_slice(segments, ranges, range_count, ordinal, span ? &linearSlices : nullptr);
        const MegamoeTmaCopySegment first_segment = segments[slice.segment_begin];
        const Fragment first = locate_fragment(slice, first_segment);
        unsigned const fast = coalesced_copy_flags(slice, first_segment, first);
        if (fast)
        {
            // ONE aligned TMA load supplies head, body and tail. The only extra
            // storage is the final 16B of this physical slot; logical RR remains 8KiB.
            // Consume reuses the cached destination, so it also caches the store kind.
            slot->reserved = fast | (slice.unicast ? kUnicast : 0U);
            slot->fast_dst = first.dst;
            slot->fast_bytes = first.bytes;
            if (span && linearSlices && first.bytes == kSlice)
            {
                // Full slices can share a descriptor up to the end of this plane or the rank's contiguous shard.
                const uint64_t pad = (16U - (first.src & 15U)) & 15U;
                const uint64_t withinPlane
                    = (first_segment.bytes - (slice.begin - first_segment.virtual_begin) - pad) / kSlice;
                const uint64_t count = linearSlices < withinPlane ? linearSlices : withinPlane;
                *span
                    = CopySpan{ordinal, ordinal + count, first.src, first.dst, fast | (slice.unicast ? kUnicast : 0U)};
            }
            unsigned const load_bytes = (static_cast<unsigned>(first.src & 15U) + first.bytes + 15U) & ~15U;
            expect_slice(slot, load_bytes);
            load_fragment(slot_buffer, slot, first.src & ~uint64_t(15), load_bytes);
            continue;
        }
        unsigned bulk_bytes = first.bulk_bytes;
        for (uint64_t index = slice.segment_begin + 1;
             index < slice.segment_end && segments[index].virtual_begin < slice.end; ++index)
            bulk_bytes += locate_fragment(slice, segments[index]).bulk_bytes;
        slot->reserved = bulk_bytes ? kFallbackBulk : 0U;
        if (!bulk_bytes)
            continue;
        expect_slice(slot, bulk_bytes);
        if (first.bulk_bytes)
            load_fragment(slot_buffer + first.smem_offset, slot, first.src + first.scalar_prefix, first.bulk_bytes);
        for (uint64_t index = slice.segment_begin + 1;
             index < slice.segment_end && segments[index].virtual_begin < slice.end; ++index)
        {
            const Fragment f = locate_fragment(slice, segments[index]);
            if (f.bulk_bytes)
                load_fragment(slot_buffer + f.smem_offset, slot, f.src + f.scalar_prefix, f.bulk_bytes);
        }
    }
}

__device__ __forceinline__ void scalar_words(Fragment const& f, unsigned begin, unsigned end, bool unicast)
{
    for (unsigned off = begin; off < end; off += 4)
    {
        unsigned value;
        // UC means unicast. .cg avoids a stale read-only (.nc) cache.
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(f.src + off) : "memory");
        store_word(f.dst + off, value, unicast);
    }
}

__device__ __forceinline__ void staged_words(Fragment const& f, unsigned char const* buffer, bool unicast)
{
    // The slot mbarrier has completed: TMA data is visible to generic shared
    // loads. Only the source-aligned body is staged; no rounded overread.
    for (unsigned off = 0; off < f.bulk_bytes; off += 4)
    {
        unsigned value;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(value) : "r"(shared_address(buffer + off)) : "memory");
        store_word(f.dst + f.scalar_prefix + off, value, unicast);
    }
}

__device__ __forceinline__ void consume_bank(MegamoeTmaCopySegment const* segments, MegamoeTmaCopyRange const* ranges,
    uint64_t range_count, uint64_t ordinal_base, uint64_t ordinal_stride, uint64_t sequence, unsigned char* warp_buffer,
    SlotControl* warp_control, int slot_start, int count, int bank, bool* pending, int& outstanding,
    bool& unicast_issued)
{
    bool issued = false;
    for (int i = 0; i < count; ++i)
    {
        SlotControl* slot = warp_control + slot_start + i;
        unsigned const flags = slot->reserved;
        unsigned char const* slot_buffer = warp_buffer + static_cast<size_t>(slot_start + i) * kSlotDataBytes;
        if (flags & kCoalesced)
        {
            // Prefetch cached these values before issuing the TMA load.
            // No range search, segment search, or descriptor reload on consume.
            const uint64_t dst = slot->fast_dst;
            unsigned const bytes = slot->fast_bytes;
            bool const unicast = (flags & kUnicast) != 0;
            unsigned const shift = static_cast<unsigned>(dst & 15U);
            unsigned prefix = (16U - shift) & 15U;
            if (prefix > bytes)
                prefix = bytes;
            unsigned const bulk = (bytes - prefix) & ~15U;
            unsigned const tail_offset = prefix + bulk;
            const uint16_t head_mask = edge_byte_mask(shift, prefix);
            const uint16_t tail_mask = edge_byte_mask(0, bytes - tail_offset);
            await_slice(slot);
            if (bulk)
                store_slice(dst + prefix, slot_buffer + shift + prefix, bulk, unicast);
            if (flags & 1U)
                store_edge(dst & ~uint64_t(15), slot_buffer, head_mask, unicast);
            if (flags & 2U)
                store_edge(dst + tail_offset, slot_buffer + shift + tail_offset, tail_mask, unicast);
            issued = true;
            unicast_issued |= unicast;
            continue;
        }
        const Slice slice = locate_slice(segments, ranges, range_count, ordinal_base + ordinal_stride * (sequence + i));
        // Prefetch already determined whether this slice has any async data:
        // no duplicate fragment scan or second range lookup for scalar edges.
        if (flags & kFallbackBulk)
            await_slice(slot);
        unicast_issued |= slice.unicast;
        for (uint64_t index = slice.segment_begin;
             index < slice.segment_end && segments[index].virtual_begin < slice.end; ++index)
        {
            const Fragment f = locate_fragment(slice, segments[index]);
            if (f.bulk_bytes)
            {
                if (((f.dst + f.scalar_prefix) & 15U) == 0)
                {
                    store_slice(f.dst + f.scalar_prefix, slot_buffer + f.smem_offset, f.bulk_bytes, slice.unicast);
                    issued = true;
                }
                else
                {
                    // Different UC/destination alignment cannot use a bulk store.
                    // Reuse the prefetched bytes instead of serial remote loads.
                    staged_words(f, slot_buffer + f.smem_offset, slice.unicast);
                }
            }
            // These exact scalar intervals are disjoint from ALL TMA writes.
            // No intermediate group drain: the final full-write wait and fence cover them.
            scalar_words(f, 0, f.scalar_prefix, slice.unicast);
            scalar_words(f, f.scalar_prefix + f.bulk_bytes, f.bytes, slice.unicast);
        }
    }
    if (issued)
    {
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        pending[bank] = true;
        ++outstanding;
    }
}

// The two peers are the only writers of a bank ticket. Unsigned wrap is
// safe: a peer cannot publish its next ticket until the other responds.
__device__ __forceinline__ void wait_bank_ticket(unsigned const* address, unsigned expected)
{
    unsigned observed;
    do
    {
        asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];"
                     : "=r"(observed)
                     : "r"(shared_address(address))
                     : "memory");
        if (observed != expected)
            __nanosleep(32);
    } while (observed != expected);
}

__device__ __forceinline__ void publish_bank_ticket(unsigned* address, unsigned value)
{
    asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" ::"r"(shared_address(address)), "r"(value) : "memory");
}

template <bool cacheSpans = false>
__device__ __forceinline__ void tma_copy_body(MegamoeTmaCopySegment const* segments, MegamoeTmaCopyRange const* ranges,
    uint64_t range_count, uint64_t total_slices, int warps, int total_slots, unsigned* completed_ctas, uint64_t flag_mc,
    uint64_t generation, HelperResidency const* residency)
{
    if (!total_slices)
    {
        // Empty source ranks still publish READY. One tiny CTA, same kernel;
        // no descriptor upload or additional host-side notification launch.
        if (threadIdx.x == 0 && flag_mc)
            multicast_generation(flag_mc, generation);
        return;
    }
    extern __shared__ __align__(128) unsigned char smem[];
    int const physical_warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int const warp = physical_warp / 2; // logical RR worker, shared by its two warps
    bool const producer = (physical_warp & 1) == 0;
    // Warps beyond the 2 * warps copy workers only join the CTA barriers.
    bool const worker = warp < warps;
    int const slots_per_warp = megamoe_tma_warp_slot_count(total_slots, warps, warp);
    int const first_slot = megamoe_tma_warp_slot_begin(total_slots, warps, warp);
    SlotControl* control = reinterpret_cast<SlotControl*>(smem + static_cast<size_t>(total_slots) * kSlotDataBytes);
    SlotControl* warp_control = control + first_slot;
    unsigned char* warp_buffer = smem + static_cast<size_t>(first_slot) * kSlotDataBytes;
    if (worker && producer && lane == 0)
    {
        for (int slot = 0; slot < slots_per_warp; ++slot)
            initialize_barrier(warp_control + slot);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    // Elect once for the entire pipeline so ptxas can prove one TMA issuer per warp.
    if (worker && cuda::ptx::elect_sync(0xffffffffu))
    {
        // CTA/SM is the fastest-varying dimension, then warp, then sequence.
        const uint64_t ordinal_base = megamoe_tma_worker_first_slice(blockIdx.x, gridDim.x, warp);
        const uint64_t ordinal_stride = megamoe_tma_worker_slice_stride(gridDim.x, warps);
        const uint64_t tasks = ordinal_base < total_slices ? 1 + (total_slices - 1 - ordinal_base) / ordinal_stride : 0;
        int const capacity[2] = {(slots_per_warp + 1) / 2, slots_per_warp / 2};
        int const start[2] = {0, capacity[0]};
        unsigned ticket[2] = {producer ? 0U : 1U, producer ? 0U : 1U};
        uint64_t next_sequence = 0;
        if (producer)
        {
            CopySpan span{};
            // Each bank is independent: bank 1 can already be loading while
            // the consumer drains bank 0's shared-memory reads and releases it.
            for (int bank = 0; next_sequence < tasks; bank ^= 1)
            {
                const uint64_t left = tasks - next_sequence;
                int const count
                    = static_cast<int>(left < static_cast<uint64_t>(capacity[bank]) ? left : capacity[bank]);
                unsigned* handshake = &warp_control[start[bank]].fast_padding;
                wait_bank_ticket(handshake, ticket[bank]);
                prefetch_bank(segments, ranges, range_count, ordinal_base, ordinal_stride, next_sequence, warp_buffer,
                    warp_control, start[bank], count, cacheSpans ? &span : nullptr);
                // Publish generic slot metadata after all TMA loads have been
                // issued. The consumer still waits on each load's mbarrier.
                publish_bank_ticket(handshake, ticket[bank] + 1U);
                ticket[bank] += 2U;
                next_sequence += count;
            }
        }
        else
        {
            bool pending[2] = {false, false};
            bool unicast_issued = false;
            int outstanding = 0;
            int held_bank = -1;
            for (int bank = 0; next_sequence < tasks; bank ^= 1)
            {
                const uint64_t left = tasks - next_sequence;
                int const count
                    = static_cast<int>(left < static_cast<uint64_t>(capacity[bank]) ? left : capacity[bank]);
                unsigned* handshake = &warp_control[start[bank]].fast_padding;
                wait_bank_ticket(handshake, ticket[bank]);
                consume_bank(segments, ranges, range_count, ordinal_base, ordinal_stride, next_sequence, warp_buffer,
                    warp_control, start[bank], count, bank, pending, outstanding, unicast_issued);
                if (held_bank >= 0)
                {
                    // Consume both banks before releasing the older one. The
                    // producer refills it while this bank's MC reads remain
                    // outstanding; at most two read-pending groups exist.
                    if (pending[held_bank])
                    {
                        if (outstanding == 2)
                            wait_older_reads();
                        else
                            wait_all_reads(); // this bank was scalar-only
                        pending[held_bank] = false;
                        --outstanding;
                    }
                    publish_bank_ticket(&warp_control[start[held_bank]].fast_padding, ticket[held_bank] + 1U);
                    ticket[held_bank] += 2U;
                }
                held_bank = bank;
                next_sequence += count;
            }
            // The final bank has no following consume to release it. Flush
            // remaining reads and publish its final free ticket explicitly.
            if (held_bank >= 0)
            {
                if (pending[held_bank])
                    wait_all_reads();
                publish_bank_ticket(&warp_control[start[held_bank]].fast_padding, ticket[held_bank] + 1U);
            }
            // READY still covers destination completion, not merely SMEM reads.
            wait_all_writes();
            // Completed unicast bulk writes reached peer rows through the async
            // proxy; order them before the generic-proxy chain that publishes READY.
            if (unicast_issued)
                asm volatile("fence.proxy.async.global;" ::: "memory");
            // Every issuer joins through the CTA barrier and the acq_rel
            // counter chain before the final CTA publishes READY.
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && flag_mc)
        finish_cta_and_notify(completed_ctas, flag_mc, generation, residency);
}

// Per-CTA scratch is allocated once. No plan tensor is copied between kernels.
struct GpuDirectStorage
{
    MegamoeTmaGpuPlanConfig config;
    int const *ids, *levels, *owners, *workspace, *status, *grid_sync;
    int capacity;
    uint64_t max_segments;
    int* scratch;
    MegamoeTmaCopySegment* segments;
    MegamoeTmaCopyRange* ranges;
    MegamoeTmaGpuPlanResult* results;
    // Helper residency table, or null when helper slots are shared across layers.
    int* resident;
};

__device__ __forceinline__ void tma_copy_gpu_direct_body(GpuDirectStorage const& direct, int warps, int total_slots,
    unsigned* completed_ctas, uint64_t flag_mc, uint64_t generation, bool sharedPlan, unsigned long long routeTarget,
    unsigned long long spinCycles)
{
    auto const& c = direct.config;
    bool const balanced = (c.route_features & MEGAMOE_TMA_GPU_PLAN_ROUTE_BALANCED) != 0;
    const uint64_t index = sharedPlan ? 0 : blockIdx.x;
    int* plan = direct.scratch + index * (c.plan_words + 4ULL * c.helper_count);
    auto* segments = direct.segments + index * direct.max_segments;
    auto* ranges = direct.ranges + index * direct.max_segments;
    auto* result = direct.results + index;
    __shared__ int schedulerPlanReady;
    if (threadIdx.x == 0)
    {
        // A balanced issuer can start while another CTA still reports a route error.
        auto loadWord = [sharedPlan](int const* address)
        {
            if (!sharedPlan)
                return static_cast<unsigned>(*address);
            unsigned value;
            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
            return value;
        };
        bool statusOk = true;
        for (int field = 0; field < 6; ++field)
            statusOk &= loadWord(direct.status + field) == 0;
        schedulerPlanReady = statusOk && loadWord(direct.workspace) == loadWord(direct.grid_sync + 1);
        if (!schedulerPlanReady && blockIdx.x == 0)
            printf("GPU-direct in-switch copy: stale or failed scheduler plan; no READY published\n");
    }
    __syncthreads();
    if (!schedulerPlanReady)
    {
        asm volatile("trap;" ::: "memory");
        return;
    }
    // HALO-Q's existing workspace: epoch, count, six capacity-strided fields.
    int const* fields = direct.workspace + 2;
    int const cap = direct.capacity;
    tensorrt_llm::kernels::sami_copy::PlacementView placement{direct.workspace[1], cap, fields, fields + cap,
        fields + 2 * cap, fields + 3 * cap, fields + 4 * cap, fields + 5 * cap};
    // Private routing scratch, not a CPU channel: no SYS publication, extra
    // CUDA operation or scheduler-side copy of the placement outputs.
    if (!balanced)
        tensorrt_llm::kernels::sami_copy::publish_plan_channel_warp(plan, direct.ids, direct.levels, direct.owners,
            placement, c.helper_count, c.world, c.rank, c.global_experts, c.plan_abi_version, c.route_features);
    __syncthreads();
    if (balanced)
    {
        if (threadIdx.x < 32 && (!sharedPlan || blockIdx.x == 0))
        {
            // The selected builder warp derives the rank's copy ranges from the global placement. The
            // copy body has not claimed the dynamic shared memory yet, so it holds the builder's records.
            extern __shared__ __align__(128) unsigned char balanced_scratch[];
            int const count = placement.count < 0 ? 0 : placement.count;
            int const error = megamoe_tma_build_balanced_plan_warp(&c, count, cap, fields, direct.resident,
                balanced_scratch, megamoe_tma_balanced_scratch_bytes(), segments, direct.max_segments, ranges,
                direct.max_segments, result);
            if (error)
            {
                if (threadIdx.x == 0)
                    printf("GPU-direct in-switch copy: invalid balanced plan, error=%d; no READY published\n", error);
                asm volatile("trap;" ::: "memory");
            }
            // TMA loads reuse this shared memory: order the records' generic-proxy writes before them.
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
    }
    else if (threadIdx.x == 0)
    {
        megamoe_tma_build_gpu_plan(&c, plan, plan + c.plan_words, segments, direct.max_segments, ranges,
            direct.max_segments, result, direct.resident);
        // Malformed plans must never publish READY. The CUDA error surfaces at
        // the caller's normal completion check, without a host wait in submit.
        if (result->error)
        {
            printf("GPU-direct in-switch copy: invalid plan, error=%d; no READY published\n", result->error);
            asm volatile("trap;" ::: "memory");
        }
    }
    __syncthreads();
    if (sharedPlan)
    {
        // The balanced route does not write the plan channel (slot modes and outgoing records) to this scratch, so
        // its first two words publish the descriptors: CTA 0 stores the route target and the other CTAs wait for it.
        auto* descriptorEpoch = reinterpret_cast<unsigned long long*>(direct.scratch);
        if (threadIdx.x == 0)
        {
            if (blockIdx.x == 0)
            {
                asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(descriptorEpoch), "l"(routeTarget) : "memory");
            }
            else
            {
                unsigned long long observed;
                auto const start = clock64();
                do
                {
                    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                                 : "=l"(observed)
                                 : "l"(descriptorEpoch)
                                 : "memory");
                    if (clock64() - start > spinCycles)
                    {
                        printf("GPU-direct in-switch copy: descriptor publication timeout; no READY published\n");
                        asm volatile("trap;" ::: "memory");
                    }
                } while (observed != routeTarget);
            }
        }
        __syncthreads();
    }
    HelperResidency const residency{direct.resident, direct.workspace, cap, c.helper_count, c.world};
    HelperResidency const* const update = direct.resident != nullptr ? &residency : nullptr;
    if (!result->total_slices)
    {
        // Work size is device-derived, so the launch always has config.sms CTAs.
        // Empty ranks must still join the last-CTA chain before one READY store.
        if (threadIdx.x == 0)
            finish_cta_and_notify(completed_ctas, flag_mc, generation, update);
        return;
    }
    if (sharedPlan)
    {
        tma_copy_body<true>(segments, ranges, result->range_count, result->total_slices, warps, total_slots,
            completed_ctas, flag_mc, generation, update);
        return;
    }
    tma_copy_body(segments, ranges, result->range_count, result->total_slices, warps, total_slots, completed_ctas,
        flag_mc, generation, update);
}

// Scheduler arguments of the fused launch, as halo_q_scheduler_body takes them.
struct FusedSchedulerArgs
{
    int const* routes;
    int* out_slots;
    int* out_ids;
    int* out_levels;
    int* out_owners;
    unsigned long long const* peer_bases;
    int* status;
    int* partial;
    int* route_aux;
    int* grid_sync;
    int* plan;
    int* route_prefix;
    unsigned long long spin_cycles;
    int ep;
    int experts;
    int helpers;
    int local_rank;
    int route_capacity;
    int capacity;
    int route_count;
};

/* HALO-Q and the GPU-direct copy of its plan in one grid of config.sms CTAs.
 * Every CTA first takes its scheduler role (CTA 0 plans, the others write
 * routes) and then adds one to route_epoch. Route consumers on other streams
 * wait until route_epoch reaches route_target with a stream memory wait, which
 * holds no SM. The kernel runs in the remote memory-sync domain while its
 * consumers run in the default one, so the release is system-scope. Balanced
 * issuers read placement fields already published by the planner before workers
 * materialize routes. READY joins every CTA after both routes and copies finish. */
__global__ void __launch_bounds__(tensorrt_llm::kernels::kHaloQThreads, 1)
    halo_q_tma_fused_kernel(FusedSchedulerArgs const scheduler, GpuDirectStorage const direct, int warps,
        int total_slots, unsigned* completed_ctas, uint64_t flag_mc, uint64_t generation,
        unsigned long long* route_epoch, unsigned long long route_target, uint64_t const* replay_generation)
{
    if (replay_generation != nullptr)
    {
        generation = *replay_generation;
        route_target = generation * static_cast<unsigned long long>(gridDim.x);
    }
    tensorrt_llm::kernels::halo_q_scheduler_body(scheduler.routes, scheduler.out_slots, scheduler.out_ids,
        scheduler.out_levels, scheduler.out_owners, scheduler.peer_bases, scheduler.status, scheduler.partial,
        scheduler.route_aux, scheduler.grid_sync, scheduler.plan, scheduler.route_prefix, scheduler.ep,
        scheduler.experts, scheduler.helpers, scheduler.local_rank, scheduler.route_capacity,
        static_cast<int>(gridDim.x), scheduler.spin_cycles, scheduler.capacity, scheduler.route_count, direct.resident);
    bool const sharedPlan = gridDim.x == 4 && (direct.config.route_features & MEGAMOE_TMA_GPU_PLAN_ROUTE_BALANCED);
    // Orders every thread's scheduler writes before thread 0's release.
    __syncthreads();
    if (threadIdx.x == 0)
    {
        unsigned long long observed;
        asm volatile("atom.release.sys.global.add.u64 %0, [%1], 1;" : "=l"(observed) : "l"(route_epoch) : "memory");
        if (sharedPlan)
        {
            if (route_target - observed - 1 >= gridDim.x)
            {
                printf("GPU-direct in-switch copy: unexpected route epoch; no READY published\n");
                asm volatile("trap;" ::: "memory");
            }
        }
        else
        {
            long long const start = clock64();
            for (++observed; static_cast<long long>(observed - route_target) < 0;)
            {
                // A CTA that never became resident would hang the copy; fail like a stale plan.
                if (clock64() - start > static_cast<long long>(scheduler.spin_cycles))
                {
                    printf("GPU-direct in-switch copy: route epoch timeout; no READY published\n");
                    asm volatile("trap;" ::: "memory");
                }
                __nanosleep(32);
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(observed) : "l"(route_epoch) : "memory");
            }
        }
    }
    __syncthreads();
    tma_copy_gpu_direct_body(direct, warps, total_slots, completed_ctas, flag_mc, generation, sharedPlan, route_target,
        scheduler.spin_cycles);
}

} // namespace

struct MegamoeTmaCopyState
{
    MegamoeTmaCopyConfig config{};
    unsigned* completed_ctas = nullptr;
    cudaStream_t last_stream = nullptr;
    bool work_queued = false;
    cudaError_t poison = cudaSuccess;
    GpuDirectStorage direct{};
    uint64_t* direct_tables = nullptr;
    bool direct_configured = false;
    bool direct_bound = false;
    // The fused kernel, prepared by megamoe_tma_copy_bind_gpu_direct.
    void const* fused_kernel = nullptr;
    int fused_total_slots = 0;
    int fused_dynamic_bytes = 0;
    cudaLaunchAttribute fused_attributes[3]{};
    unsigned fused_attribute_count = 0;
    std::mutex submit_mutex;
};

namespace
{

// Every fused launch has one HALO-Q CTA of this size per SM.
constexpr int kFusedThreads = tensorrt_llm::kernels::kHaloQThreads;
// The largest thread block cluster the hardware co-schedules.
constexpr int kMaxClusterCtas = 8;

/* Loads the fused kernel and reserves its local memory at cold setup: doing
 * either at the first launch waits for the device, which deadlocks against
 * kernels that spin on work enqueued after that launch. Also resolves the slots
 * that fit beside both phases' static shared memory; HALO-Q reuses the same
 * dynamic allocation before the copy initializes its slots. */
cudaError_t prepare_fused_launch(MegamoeTmaCopyState& state)
{
    auto const& c = state.config;
    auto const& plan = state.direct.config;
    void const* kernel = reinterpret_cast<void const*>(&halo_q_tma_fused_kernel);
    cudaFuncAttributes attributes{};
    cudaError_t error = cudaFuncGetAttributes(&attributes, kernel);
    if (error != cudaSuccess)
        return error;
    size_t stack = 0;
    error = cudaDeviceGetLimit(&stack, cudaLimitStackSize);
    if (error == cudaSuccess && stack < attributes.localSizeBytes)
        error = cudaDeviceSetLimit(cudaLimitStackSize, attributes.localSizeBytes);
    if (error != cudaSuccess)
        return error;
    int const static_bytes = static_cast<int>(attributes.sharedSizeBytes);
    int const slots = megamoe_tma_copy_total_slots(c.device_optin_shared_bytes - static_bytes);
    int const scheduler_bytes = static_cast<int>(sizeof(int))
        * tensorrt_llm::kernels::halo_q_shared_ints(plan.world, plan.global_experts, plan.helper_count, kFusedThreads);
    int const slot_bytes = static_cast<int>((slots * (kSlotDataBytes + kSlotControlBytes) + 127) & ~127U);
    // The balanced builder keeps its records there too, before the copy claims the slots.
    int const balanced_bytes = (plan.route_features & MEGAMOE_TMA_GPU_PLAN_ROUTE_BALANCED)
        ? static_cast<int>(megamoe_tma_balanced_scratch_bytes())
        : 0;
    int const bytes = std::max(std::max(slot_bytes, scheduler_bytes), balanced_bytes);
    if (attributes.maxThreadsPerBlock < kFusedThreads || slots < 2 * c.warps
        || bytes + static_bytes > c.device_optin_shared_bytes)
        return cudaErrorInvalidConfiguration;
    error = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (error == cudaSuccess)
        error = cudaFuncSetAttribute(
            kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    int active = 0;
    if (error == cudaSuccess)
        error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, kFusedThreads, bytes);
    if (error != cudaSuccess)
        return error;
    if (active != 1)
        return cudaErrorNotSupported;
    state.fused_kernel = kernel;
    state.fused_total_slots = slots;
    state.fused_dynamic_bytes = bytes;
    // The copy's NVLink traffic runs in the remote memory-sync domain, so fences
    // and completions of kernels in the default domain do not wait for it.
    int domains = 0;
    if (cudaDeviceGetAttribute(&domains, cudaDevAttrMemSyncDomainCount, c.device) == cudaSuccess && domains >= 2)
    {
        state.fused_attributes[0].id = cudaLaunchAttributeMemSyncDomain;
        state.fused_attributes[0].val.memSyncDomain = cudaLaunchMemSyncDomainRemote;
        state.fused_attributes[1].id = cudaLaunchAttributeMemSyncDomainMap;
        state.fused_attributes[1].val.memSyncDomainMap.default_ = 0;
        state.fused_attributes[1].val.memSyncDomainMap.remote = 1;
        state.fused_attribute_count = 2;
    }
    // One cluster holds every CTA, so the kernel takes whole cluster slots and the clustered
    // kernels that run beside it on the remaining SMs can place all of their clusters.
    if (c.sms <= kMaxClusterCtas)
    {
        auto& cluster = state.fused_attributes[state.fused_attribute_count++];
        cluster.id = cudaLaunchAttributeClusterDimension;
        cluster.val.clusterDim.x = static_cast<unsigned>(c.sms);
        cluster.val.clusterDim.y = 1;
        cluster.val.clusterDim.z = 1;
    }
    return cudaSuccess;
}

} // namespace

extern "C" int megamoe_tma_copy_destroy(MegamoeTmaCopyState** state_ptr)
{
    if (!state_ptr || !*state_ptr)
        return static_cast<int>(cudaSuccess);
    MegamoeTmaCopyState* state = *state_ptr;
    cudaError_t first = cudaSuccess;
    auto record = [&first](cudaError_t error)
    {
        if (first == cudaSuccess)
            first = error;
    };
    int previous_device = -1;
    cudaError_t error = cudaGetDevice(&previous_device);
    record(error);
    if (error == cudaSuccess && previous_device != state->config.device)
    {
        error = cudaSetDevice(state->config.device);
        record(error);
    }
    if (error != cudaSuccess)
        return static_cast<int>(first); // Preserve state for a later cleanup attempt.
    // GPU-direct submissions use one stream; synchronize it before releasing
    // the bound plan storage and completion counter.
    if (state->work_queued)
        record(cudaStreamSynchronize(state->last_stream));
    if (state->direct_tables)
        record(cudaFree(state->direct_tables));
    if (state->direct.scratch)
        record(cudaFree(state->direct.scratch));
    if (state->direct.segments)
        record(cudaFree(state->direct.segments));
    if (state->direct.ranges)
        record(cudaFree(state->direct.ranges));
    if (state->direct.results)
        record(cudaFree(state->direct.results));
    if (state->direct.resident)
        record(cudaFree(state->direct.resident));
    if (state->completed_ctas)
        record(cudaFree(state->completed_ctas));
    if (previous_device != state->config.device)
        record(cudaSetDevice(previous_device));
    delete state;
    *state_ptr = nullptr;
    return static_cast<int>(first);
}

extern "C" int megamoe_tma_copy_create(uint64_t max_segments, int sms, int warps, MegamoeTmaCopyState** out)
{
    if (!out)
        return static_cast<int>(cudaErrorInvalidValue);
    *out = nullptr;
    if (!max_segments || max_segments > SIZE_MAX / (sizeof(MegamoeTmaCopySegment) + sizeof(MegamoeTmaCopyRange))
        || sms < 0 || sms > MEGAMOE_TMA_COPY_MAX_SMS || warps < 0 || warps > MEGAMOE_TMA_COPY_MAX_WARPS)
        return static_cast<int>(cudaErrorInvalidValue);
    auto* state = new (std::nothrow) MegamoeTmaCopyState;
    if (!state)
        return static_cast<int>(cudaErrorMemoryAllocation);
    auto fail = [&state](cudaError_t error)
    {
        megamoe_tma_copy_destroy(&state);
        return static_cast<int>(error);
    };
    cudaError_t error = cudaGetDevice(&state->config.device);
    if (error != cudaSuccess)
    {
        delete state;
        return static_cast<int>(error);
    }
    cudaDeviceProp prop{};
    error = cudaGetDeviceProperties(&prop, state->config.device);
    if (error != cudaSuccess)
        return fail(error);
    int runtime_version = 0, multicast_supported = 0;
    error = cudaRuntimeGetVersion(&runtime_version);
    if (error != cudaSuccess)
        return fail(error);
    if (runtime_version < 13010 || prop.major < 9)
        return fail(cudaErrorNotSupported);
    // Multicast support is exposed by the Driver API, not cudaDeviceAttr.
    CUdevice driver_device;
    CUresult driver_error = cuDeviceGet(&driver_device, state->config.device);
    if (driver_error != CUDA_SUCCESS)
        return fail(cudaErrorUnknown);
    driver_error = cuDeviceGetAttribute(&multicast_supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, driver_device);
    if (driver_error != CUDA_SUCCESS)
        return fail(driver_error == CUDA_ERROR_NOT_SUPPORTED ? cudaErrorNotSupported : cudaErrorUnknown);
    if (!multicast_supported)
        return fail(cudaErrorNotSupported);
    auto& config = state->config;
    config.abi_version = MEGAMOE_TMA_COPY_ABI_VERSION;
    config.device_sm_count = prop.multiProcessorCount;
    config.sms = megamoe_tma_copy_sm_count(sms, prop.multiProcessorCount);
    config.warps = warps ? warps : 7;
    config.threads_per_cta = kFusedThreads;
    config.slice_bytes = kSlice;
    config.max_segments = max_segments;
    config.compute_major = prop.major;
    config.compute_minor = prop.minor;
    if (!config.sms)
        return fail(cudaErrorInvalidValue);
    error = cudaDeviceGetAttribute(
        &config.device_optin_shared_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, config.device);
    if (error != cudaSuccess)
        return fail(error);
    error = cudaDeviceGetAttribute(
        &config.device_shared_bytes_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, config.device);
    if (error != cudaSuccess)
        return fail(error);
    // The fused kernel's static shared memory bounds the copy slots; binding
    // prepares its launch for the bound plan geometry.
    void const* kernel = reinterpret_cast<void const*>(&halo_q_tma_fused_kernel);
    cudaFuncAttributes attributes{};
    error = cudaFuncGetAttributes(&attributes, kernel);
    if (error != cudaSuccess)
        return fail(error);
    const size_t available = config.device_optin_shared_bytes > attributes.sharedSizeBytes
        ? config.device_optin_shared_bytes - attributes.sharedSizeBytes
        : 0;
    config.total_slots = megamoe_tma_copy_total_slots(static_cast<int>(available));
    config.max_warps = megamoe_tma_copy_max_warps(
        config.total_slots, std::min(prop.maxThreadsPerBlock, attributes.maxThreadsPerBlock));
    if (config.warps > config.max_warps)
        return fail(cudaErrorInvalidConfiguration);
    const size_t raw = static_cast<size_t>(config.total_slots) * (kSlotDataBytes + kSlotControlBytes);
    const size_t dynamic_bytes = (raw + 127) & ~size_t(127);
    if (dynamic_bytes + attributes.sharedSizeBytes <= static_cast<size_t>(config.device_shared_bytes_per_sm) / 2)
        return fail(cudaErrorNotSupported);
    config.slots_per_warp = config.total_slots / config.warps;
    config.extra_slot_warps = config.total_slots % config.warps;
    config.max_slots_per_warp = config.slots_per_warp + (config.extra_slot_warps != 0);
    config.bank0_slots_per_warp = (config.slots_per_warp + 1) / 2;
    config.bank1_slots_per_warp = config.slots_per_warp / 2;
    config.dynamic_shared_bytes = static_cast<int>(dynamic_bytes);
    error = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, config.dynamic_shared_bytes);
    if (error != cudaSuccess)
        return fail(error);
    error
        = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (error != cudaSuccess)
        return fail(error);
    error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &config.max_active_ctas_per_sm, kernel, config.threads_per_cta, config.dynamic_shared_bytes);
    if (error != cudaSuccess)
        return fail(error);
    if (config.max_active_ctas_per_sm != 1)
        return fail(cudaErrorNotSupported);
    error = cudaMalloc(reinterpret_cast<void**>(&state->completed_ctas), sizeof(unsigned));
    if (error != cudaSuccess)
        return fail(error);
    error = cudaMemset(state->completed_ctas, 0, sizeof(unsigned));
    if (error != cudaSuccess)
        return fail(error);
    // Cold initialization must be visible even when the first launch uses a
    // non-default stream. Subsequent launches rearm entirely on the GPU.
    error = cudaStreamSynchronize(nullptr);
    if (error != cudaSuccess)
        return fail(error);
    *out = state;
    return static_cast<int>(cudaSuccess);
}

extern "C" int megamoe_tma_copy_config_info(MegamoeTmaCopyState const* state, MegamoeTmaCopyConfig* out)
{
    if (!state || !out)
        return static_cast<int>(cudaErrorInvalidValue);
    *out = state->config;
    return static_cast<int>(cudaSuccess);
}

extern "C" char const* megamoe_tma_copy_error_string(int error)
{
    if (error == static_cast<int>(cudaErrorInvalidConfiguration))
        return "invalid TMA launch geometry: each communication warp requires at least "
               "two 8 KiB slices; shared-memory capacity and kernel/device thread limits apply";
    return cudaGetErrorString(static_cast<cudaError_t>(error));
}

extern "C" int megamoe_tma_copy_configure_gpu_plan(MegamoeTmaCopyState* state, MegamoeTmaGpuPlanConfig const* input)
{
    if (!state || !input)
        return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(state->submit_mutex);
    if (state->work_queued || state->direct_configured || state->direct_tables)
        return cudaErrorInvalidValue;
    auto& d = state->direct;
    auto const& c = *input;
    constexpr int external = MEGAMOE_TMA_GPU_PLAN_ROUTE_EXTERNAL;
    constexpr int unicast = MEGAMOE_TMA_GPU_PLAN_ROUTE_OWNER_UNICAST;
    constexpr int pair = MEGAMOE_TMA_GPU_PLAN_ROUTE_PAIR_MULTICAST;
    constexpr int balanced = MEGAMOE_TMA_GPU_PLAN_ROUTE_BALANCED;
    if (c.world < 2 || c.world > 32 || (c.world & 1) || c.rank < 0 || c.rank >= c.world || c.global_experts % c.world
        || c.home_count != c.global_experts / c.world || c.plan_abi_version != MEGAMOE_TMA_GPU_PLAN_ABI_VERSION
        || (c.route_features & ~MEGAMOE_TMA_GPU_PLAN_ROUTE_MASK) || c.tma_route < 0 || c.tma_route > 2
        || c.tma_source_load_percent < 1 || c.tma_source_load_percent > 199 || c.helper_count <= 0
        || c.helper_count > (INT32_MAX - 25) / 7 || c.global_experts <= 0
        || c.global_experts > MEGAMOE_TMA_GPU_PLAN_MAX_EXPERTS || c.planes <= 0 || c.planes > 32 || c.level_count <= 0
        || c.level_count > 4 || c.target_count < 0 || c.target_count > 32 || !c.src_table || !c.dst_table
        || !c.plane_bytes || ((c.route_features & external) && !c.foreign_dst_table)
        || (bool(c.route_features & unicast) != (c.uc_dst_table != nullptr))
        || (bool(c.route_features & pair) != (c.pair_dst_table != nullptr))
        || ((c.route_features & pair) && !(c.route_features & (unicast | balanced))))
        return cudaErrorInvalidValue;
    if (c.owner_stride != megamoe_tma_gpu_plan_stride(c.helper_count) || c.plan_words != 4 + 7 * c.owner_stride)
        return cudaErrorInvalidValue;
    int expected_targets = 0;
    int const min_group = megamoe_tma_gpu_plan_min_group(c.world);
    for (int level = 0; level < c.level_count; ++level)
    {
        int group = c.group_sizes[level];
        if (group < (level ? min_group : 2) || group > c.world || c.world % group || (!level && group != c.world)
            || (level && (group >= c.group_sizes[level - 1] || c.group_sizes[level - 1] % group)))
            return cudaErrorInvalidValue;
        if (level)
            expected_targets += c.world / group;
    }
    if (c.target_count != expected_targets || ((c.route_features & external) && !expected_targets)
        || (!(c.route_features & external) && c.foreign_dst_table))
        return cudaErrorInvalidValue;
    // The balanced split needs a ladder that ends in pairs, at most 16 + 1 issuers per copy and a layer's copies
    // (at most world * helpers / 2) in the builder's records; anything else would trap in every launch.
    if ((c.route_features & balanced)
        && (c.world > 16 || c.group_sizes[c.level_count - 1] != 2
            || int64_t(c.world) * c.helper_count > 2 * megamoe_gpu_plan_detail::kBalancedMaxCopies))
        return cudaErrorInvalidValue;
    uint64_t total_bytes = 0;
    for (int plane = 0; plane < c.planes; ++plane)
    {
        const uint64_t bytes = c.plane_bytes[plane];
        if (!bytes || (bytes & 3) || bytes > UINT64_MAX / c.world - total_bytes)
            return cudaErrorInvalidValue;
        total_bytes += bytes;
    }
    auto valid_address = [&](uint64_t address, int plane)
    { return address && !(address & 3) && c.plane_bytes[plane] <= UINT64_MAX - address; };
    for (uint64_t i = 0; i < uint64_t(c.global_experts) * c.planes; ++i)
        if (!valid_address(c.src_table[i], i % c.planes))
            return cudaErrorInvalidValue;
    for (uint64_t i = 0; i < uint64_t(c.level_count) * c.helper_count * c.planes; ++i)
        if (!valid_address(c.dst_table[i], i % c.planes))
            return cudaErrorInvalidValue;
    if (c.route_features & external)
    {
        uint64_t index = 0;
        for (int level = 1; level < c.level_count; ++level)
        {
            int group = c.group_sizes[level];
            for (int begin = 0; begin < c.world; begin += group)
                for (int slot = 0; slot < c.helper_count; ++slot)
                    for (int plane = 0; plane < c.planes; ++plane, ++index)
                    {
                        const uint64_t address = c.foreign_dst_table[index];
                        bool const member = c.rank >= begin && c.rank < begin + group;
                        if (member ? address != 0 : !valid_address(address, plane))
                            return cudaErrorInvalidValue;
                    }
        }
    }
    // Owner-direct unicast: every rank's helper rows as this rank maps them.
    if (c.route_features & unicast)
    {
        for (uint64_t i = 0; i < uint64_t(c.world) * c.helper_count * c.planes; ++i)
            if (!valid_address(c.uc_dst_table[i], i % c.planes))
                return cudaErrorInvalidValue;
    }
    // Pair multicast: a pair team's address per pair, helper and plane, or 0.
    if (c.route_features & pair)
    {
        for (uint64_t i = 0; i < uint64_t(c.world / 2) * c.helper_count * c.planes; ++i)
            if (c.pair_dst_table[i] && !valid_address(c.pair_dst_table[i], i % c.planes))
                return cudaErrorInvalidValue;
    }
    int device = -1;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess)
        return error;
    if (device != state->config.device)
        return cudaErrorInvalidDevice;
    auto fail = [state](cudaError_t e)
    {
        state->poison = e;
        return static_cast<int>(e);
    };
    d.config = c;
    const uint64_t sources = uint64_t(c.global_experts) * c.planes;
    const uint64_t destinations = uint64_t(c.level_count) * c.helper_count * c.planes;
    const uint64_t foreign = (c.route_features & external) ? uint64_t(c.target_count) * c.helper_count * c.planes : 0;
    const uint64_t unicast_count = (c.route_features & unicast) ? uint64_t(c.world) * c.helper_count * c.planes : 0;
    const uint64_t pair_count = (c.route_features & pair) ? uint64_t(c.world / 2) * c.helper_count * c.planes : 0;
    const uint64_t words = sources + destinations + foreign + unicast_count + pair_count + c.planes;
    if (words > SIZE_MAX / sizeof(uint64_t))
        return cudaErrorInvalidValue;
    error = cudaMalloc(reinterpret_cast<void**>(&state->direct_tables), words * sizeof(uint64_t));
    if (error != cudaSuccess)
        return fail(error);
    uint64_t* cursor = state->direct_tables;
    auto upload = [&](uint64_t const* host, uint64_t count, uint64_t const** target)
    {
        *target = count ? cursor : nullptr;
        auto e = count ? cudaMemcpy(cursor, host, count * sizeof(uint64_t), cudaMemcpyHostToDevice) : cudaSuccess;
        cursor += count;
        return e;
    };
    if ((error = upload(c.src_table, sources, &d.config.src_table)) != cudaSuccess
        || (error = upload(c.dst_table, destinations, &d.config.dst_table)) != cudaSuccess
        || (error = upload(c.foreign_dst_table, foreign, &d.config.foreign_dst_table)) != cudaSuccess
        || (error = upload(c.uc_dst_table, unicast_count, &d.config.uc_dst_table)) != cudaSuccess
        || (error = upload(c.pair_dst_table, pair_count, &d.config.pair_dst_table)) != cudaSuccess
        || (error = upload(c.plane_bytes, c.planes, &d.config.plane_bytes)) != cudaSuccess)
        return fail(error);
    auto const& config = state->config;
    const uint64_t n = config.sms;
    d.max_segments = config.max_segments;
    if (d.max_segments > SIZE_MAX / n / sizeof(MegamoeTmaCopyRange))
        return fail(cudaErrorInvalidValue);
    error = cudaMalloc(reinterpret_cast<void**>(&d.scratch), n * (c.plan_words + 4ULL * c.helper_count) * sizeof(int));
    if (error != cudaSuccess)
        return fail(error);
    if (config.sms == 4 && (c.route_features & MEGAMOE_TMA_GPU_PLAN_ROUTE_BALANCED))
    {
        error = cudaMemset(d.scratch, 0, sizeof(uint64_t));
        if (error != cudaSuccess)
            return fail(error);
    }
    error = cudaMalloc(reinterpret_cast<void**>(&d.segments), n * d.max_segments * sizeof(MegamoeTmaCopySegment));
    if (error != cudaSuccess)
        return fail(error);
    error = cudaMalloc(reinterpret_cast<void**>(&d.ranges), n * d.max_segments * sizeof(MegamoeTmaCopyRange));
    if (error != cudaSuccess)
        return fail(error);
    error = cudaMalloc(reinterpret_cast<void**>(&d.results), n * sizeof(MegamoeTmaGpuPlanResult));
    if (error != cudaSuccess)
        return fail(error);
    error = cudaMemset(d.results, 0, n * sizeof(MegamoeTmaGpuPlanResult));
    if (error != cudaSuccess)
        return fail(error);
    error = cudaStreamSynchronize(nullptr); // Cold initialization only.
    if (error != cudaSuccess)
        return fail(error);
    state->direct_configured = true;
    return cudaSuccess;
}

extern "C" int megamoe_tma_copy_bind_gpu_direct(MegamoeTmaCopyState* state, uint64_t ids, uint64_t levels,
    uint64_t owners, uint64_t workspace, uint64_t status, uint64_t grid_sync, int capacity, int helper_residency)
{
    if (!state || !ids || !levels || !owners || !workspace || !status || !grid_sync
        || (ids | levels | owners | workspace | status | grid_sync) % alignof(int) || capacity < 1
        || capacity > MEGAMOE_TMA_GPU_PLAN_MAX_BROADCASTS || (helper_residency != 0 && helper_residency != 1))
        return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(state->submit_mutex);
    if (!state->direct_configured || state->direct_bound || state->work_queued)
        return cudaErrorInvalidValue;
    int device = -1;
    auto error = cudaGetDevice(&device);
    if (error != cudaSuccess)
        return error;
    if (device != state->config.device)
        return cudaErrorInvalidDevice;
    for (auto ptr : {ids, levels, owners, workspace, status, grid_sync})
    {
        cudaPointerAttributes attr{};
        error = cudaPointerGetAttributes(&attr, reinterpret_cast<void*>(ptr));
        if (error != cudaSuccess)
            return error;
        if (attr.type != cudaMemoryTypeDevice || attr.device != device)
            return cudaErrorInvalidValue;
    }
    auto& d = state->direct;
    d.ids = reinterpret_cast<int const*>(ids);
    d.levels = reinterpret_cast<int const*>(levels);
    d.owners = reinterpret_cast<int const*>(owners);
    d.workspace = reinterpret_cast<int const*>(workspace);
    d.status = reinterpret_cast<int const*>(status);
    d.grid_sync = reinterpret_cast<int const*>(grid_sync);
    d.capacity = capacity;
    if (helper_residency)
    {
        size_t const bytes
            = sizeof(int) * static_cast<size_t>(d.config.world) * static_cast<size_t>(d.config.helper_count);
        error = cudaMalloc(reinterpret_cast<void**>(&d.resident), bytes);
        if (error == cudaSuccess)
            error = cudaMemset(d.resident, 0xFF, bytes); // -1: no expert is known to be resident.
        if (error == cudaSuccess)
            error = cudaStreamSynchronize(nullptr);      // Cold initialization only.
        if (error != cudaSuccess)
            return error;
    }
    error = prepare_fused_launch(*state);
    if (error != cudaSuccess)
        return error;
    state->direct_bound = true;
    return cudaSuccess;
}

int megamoe_tma_copy_submit_fused(MegamoeTmaCopyState* state,
    tensorrt_llm::kernels::MoeRebalanceHaloQParams const& scheduler, uint64_t* route_epoch, uint64_t route_target,
    uint64_t flag_mc, uint64_t generation, void* cuda_stream, uint64_t const* replay_generation)
{
    if (!state || !route_epoch || (reinterpret_cast<uintptr_t>(route_epoch) & 7) || !flag_mc || (flag_mc & 7)
        || !generation)
        return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(state->submit_mutex);
    if (state->poison != cudaSuccess)
        return state->poison;
    auto const& c = state->config;
    auto const& d = state->direct;
    // The copy reads the bound scheduler outputs, so the scheduler must write exactly those.
    if (!state->direct_bound || scheduler.ctas != c.sms || scheduler.threads != kFusedThreads
        || scheduler.outIds != d.ids || scheduler.outLevels != d.levels || scheduler.outOwners != d.owners
        || scheduler.planWorkspace != d.workspace || scheduler.status != d.status || scheduler.gridSync != d.grid_sync
        || scheduler.ep != d.config.world || scheduler.experts != d.config.global_experts
        || scheduler.helpers != d.config.helper_count)
        return cudaErrorInvalidValue;
    int device = -1;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess)
        return error;
    if (device != c.device)
        return cudaErrorInvalidDevice;
    auto stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    cudaStreamCaptureStatus capture;
    error = cudaStreamIsCapturing(stream, &capture);
    if (error != cudaSuccess)
        return error;
    if (capture != (replay_generation != nullptr ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone))
    {
        return cudaErrorStreamCaptureUnsupported;
    }
    // One stream orders the scheduler workspace, the plan scratch and the residency table.
    if (state->work_queued && stream != state->last_stream)
        return cudaErrorInvalidValue;
    FusedSchedulerArgs scheduler_args{scheduler.routes, scheduler.outSlots, scheduler.outIds, scheduler.outLevels,
        scheduler.outOwners, reinterpret_cast<unsigned long long const*>(scheduler.peerBases), scheduler.status,
        scheduler.partial, scheduler.routeAux, scheduler.gridSync, scheduler.planWorkspace, scheduler.routePrefix,
        static_cast<unsigned long long>(scheduler.spinCycles), scheduler.ep, scheduler.experts, scheduler.helpers,
        scheduler.localRank, scheduler.routeCapacity,
        tensorrt_llm::kernels::broadcast_capacity(scheduler.ep, scheduler.experts, scheduler.helpers),
        scheduler.validRouteCount};
    GpuDirectStorage direct = d;
    int warps = c.warps;
    int total_slots = state->fused_total_slots;
    unsigned* completed_ctas = state->completed_ctas;
    auto* epoch = reinterpret_cast<unsigned long long*>(route_epoch);
    unsigned long long target = route_target;
    void* arguments[] = {&scheduler_args, &direct, &warps, &total_slots, &completed_ctas, &flag_mc, &generation, &epoch,
        &target, &replay_generation};
    cudaLaunchConfig_t launch{};
    launch.gridDim = dim3(c.sms, 1, 1);
    launch.blockDim = dim3(kFusedThreads, 1, 1);
    launch.dynamicSmemBytes = state->fused_dynamic_bytes;
    launch.stream = stream;
    launch.attrs = state->fused_attributes;
    launch.numAttrs = state->fused_attribute_count;
    state->last_stream = stream;
    state->work_queued = true;
    error = cudaLaunchKernelExC(&launch, state->fused_kernel, arguments);
    if (error != cudaSuccess)
    {
        state->poison = error;
        return error;
    }
    return cudaSuccess;
}

namespace
{

__global__ void wait_replay_route_epoch(
    unsigned long long const* route_epoch, uint64_t const* replay_generation, unsigned ctas, uint64_t spin_cycles)
{
    if (threadIdx.x != 0)
    {
        return;
    }
    unsigned long long const target = *replay_generation * static_cast<uint64_t>(ctas);
    uint64_t const start = clock64();
    while (true)
    {
        unsigned long long observed;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(observed) : "l"(route_epoch) : "memory");
        if (observed >= target)
        {
            return;
        }
        if (clock64() - start > spin_cycles)
        {
            printf("Captured HALO-Q route epoch timed out\n");
            asm volatile("trap;" ::: "memory");
        }
        __nanosleep(32);
    }
}

} // namespace

int megamoe_tma_copy_wait_replay_routes(uint64_t const* route_epoch, uint64_t const* replay_generation, unsigned ctas,
    uint64_t spin_cycles, void* cuda_stream)
{
    if (route_epoch == nullptr || replay_generation == nullptr || ctas == 0 || spin_cycles == 0
        || cuda_stream == nullptr)
    {
        return cudaErrorInvalidValue;
    }
    wait_replay_route_epoch<<<1, 32, 0, reinterpret_cast<cudaStream_t>(cuda_stream)>>>(
        reinterpret_cast<unsigned long long const*>(route_epoch), replay_generation, ctas, spin_cycles);
    return cudaGetLastError();
}

extern "C" int megamoe_tma_copy_gpu_plan_result(MegamoeTmaCopyState* state, MegamoeTmaGpuPlanResult* result)
{
    if (!state || !result)
        return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(state->submit_mutex);
    if (!state->direct_configured)
        return cudaErrorInvalidValue;
    if (state->poison != cudaSuccess)
        return state->poison;
    int device = -1;
    auto device_error = cudaGetDevice(&device);
    if (device_error != cudaSuccess)
        return device_error;
    if (device != state->config.device)
        return cudaErrorInvalidDevice;
    if (state->work_queued)
    {
        auto error = cudaStreamSynchronize(state->last_stream);
        if (error != cudaSuccess)
        {
            state->poison = error;
            return error;
        }
    }
    return cudaMemcpy(result, state->direct.results, sizeof(*result), cudaMemcpyDeviceToHost);
}
