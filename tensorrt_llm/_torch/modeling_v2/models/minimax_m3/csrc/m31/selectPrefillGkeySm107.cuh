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

// TSEL_GKEY: the row-major prefill top-16 select (selectPrefillKeyedSm107.cuh's table) driven by group keys that the
// prefill scorer writes beside its scores: key[row][g] = the smallest ordered key (sr::regOrderedKey: larger score
// first, NaN above +inf, +0 above -0, negative NaN below -inf) of the row's scored blocks in [8 g, 8 g + 8).
//
// Served shape only: initBlocks 0, localBlocks 1, so a row of n = nValid blocks (n <= numBlocks) is blocks
// [0, n - 1) at their scores and block n - 1 forced to sr::kLocalScore; every other row (n > numBlocks) takes the
// keyed streaming body. The table is the set of valid keys among the 16 smallest (key, block) composites. Per row
// (one warp):
//   1. lane l's best = the smallest group key of groups l, l + 32, ...; lane 0 also holds the forced block's key.
//      Lane bests come from disjoint element sets, so bound = the 16th smallest lane best has at least 16 elements
//      at or below it: every pick lies in a group whose key is <= bound (or is the forced block);
//   2. the qualifying groups (key <= bound, key valid) are listed; more than kGkeyMaxGroups -> the keyed body;
//   3. their blocks are read (8 consecutive floats per group), keyed, and bound2 = the 16th smallest lane best of
//      those elements (the forced block in lane 0) narrows them the same way; the valid blocks at or below bound2
//      (at most kGkeyCap, else the keyed body) go to the keyed body's finish (sk::keyedFinish: trim to the 16 best
//      composites, ascending block order, -1 tail).
// Exact by construction: each stage keeps a superset of the 16 best composites.
//
// TSEL_GKEY_EXACT (kExact): a row past either cap takes an exact second chance instead of the keyed body (which
// streams the whole row twice). Past kGkeyCap candidates (the lane-min bound2 is loose: real rows reach 33-36) and up
// to kGkeyRankCap: every candidate's exact (key, block) rank in shared memory, the 16 of rank < 16 go to the finish.
// Past either cap otherwise (tie storms: repeated pages, quantized scores): the bound becomes the 16th smallest key
// itself (gkeyKthSmallest) and the items tied at it are cut to the ones with the smallest index, as many as the 16
// picks still need. Picks rank by (key, block), so a tied group (or block) past that cut has at least 16 composites
// ahead of it. At most 16 groups then qualify and at most 16 candidates reach the finish, so the table is the same and
// the keyed body runs only for rows longer than the launch's numBlocks.

#pragma once

#include "minimax_m3/csrc/m31/selectPrefillKeyedSm107.cuh"

namespace minimaxM31SelectGkey
{

namespace sr = minimaxM31SelectReg;
namespace sk = minimaxM31SelectKeyed;

// Pages per group key (the scorer's GROUP_KEY_PAGES).
constexpr int kGroupBlocks = 8;
constexpr int kGkeyWarps = 4;
// Qualifying groups gathered per row (16 elements per lane); more take the keyed body.
constexpr int kGkeyMaxGroups = 64;
constexpr int kGkeyElems = kGkeyMaxGroups * kGroupBlocks / 32;
// Candidates the final warp sort ranks; more take the keyed body.
constexpr int kGkeyCap = sk::kKeyedCap;
// Group keys per lane loaded per round of phases 1 and 2.
constexpr int kKeyVec = 8;
// Rows of at most this many groups keep their keys in registers between steps 1 and 2 (TSEL_GKEY_REGKEYS).
constexpr int kRegKeyGroups = 2 * 32 * kKeyVec;
// The qualifying-group list lives at scratch[kGroupList ..]; keyedFinish uses scratch[0 .. 64 + 16).
constexpr int kGroupList = 128;
// Candidates past kGkeyCap that the exact rank finish (two per lane) takes; their keys at scratch[0 ..) and blocks at
// scratch[kRankBlocks ..), beside the group list.
constexpr int kGkeyRankCap = 64;
constexpr int kRankBlocks = kGroupList + kGkeyMaxGroups;

// The 16th smallest of the 32 lanes' v (0xFFFFFFFF = absent).
__device__ __forceinline__ uint32_t gkeySixteenthSmallest(uint32_t v, int lane)
{
#pragma unroll
    for (int size = 2; size <= 16; size *= 2)
    {
#pragma unroll
        for (int stride = size / 2; stride > 0; stride /= 2)
        {
            uint32_t const pv = __shfl_xor_sync(sr::kFull, v, stride);
            bool const keepMin = ((lane & size) == 0) == ((lane & stride) == 0);
            v = keepMin ? min(pv, v) : max(pv, v);
        }
    }
    // Lanes 0 .. 15 hold their half ascending, lanes 16 .. 31 theirs descending: the smaller of each pair (l, l + 16)
    // is one of the 16 smallest, and the largest of those is the 16th smallest.
    uint32_t const pv = __shfl_xor_sync(sr::kFull, v, 16);
    return __reduce_max_sync(sr::kFull, min(pv, v));
}

// The smallest v such that at least k of the warp's values are <= v (0xFFFFFFFF when fewer than k values are below
// it), given lo <= that v <= hi; countLess(c) is this lane's number of values < c. An MSB-first bit search over the
// bits in which lo and hi differ: the largest v with fewer than k values below it.
template <typename CountLess>
__device__ __forceinline__ uint32_t gkeyKthSmallest(int k, uint32_t lo, uint32_t hi, CountLess countLess)
{
    uint32_t const diff = lo ^ hi;
    if (diff == 0u)
    {
        return lo;
    }
    int const top = 31 - __clz(diff);
    uint32_t const low = top == 31 ? 0xFFFFFFFFu : ((2u << top) - 1u);
    uint32_t res = lo & ~low;
    for (int b = top; b >= 0; --b)
    {
        uint32_t const cand = res | (1u << b);
        if (static_cast<int>(__reduce_add_sync(sr::kFull, static_cast<uint32_t>(countLess(cand)))) < k)
        {
            res = cand;
        }
    }
    return res;
}

// kFallback false (timing diagnostics only): rows past the fast path are left unwritten instead of taking the keyed
// body, whose registers then do not bound the kernel's. kKeysInRegs: TSEL_GKEY_REGKEYS (step 1).
template <int kMinBlocks, bool kFallback = true, bool kExact = true, bool kKeysInRegs = true>
__global__ void __launch_bounds__(kGkeyWarps * 32, kMinBlocks) selectPrefillRowsGkeyKernel(
    float const* __restrict__ scores, int64_t headStride, int64_t queryStride, int32_t const* __restrict__ groupKeys,
    int64_t keyHeadStride, int64_t keyQueryStride, int32_t const* __restrict__ nValid, int32_t* __restrict__ out,
    int64_t outQueryStride, int64_t outHeadStride, int numKvHeads, int numBlocks, int totalQ)
{
    __shared__ __align__(16) uint32_t sScratch[kGkeyWarps][256];
    int const warp = threadIdx.x / 32;
    int const lane = threadIdx.x % 32;
    uint32_t const ltMask = (1u << lane) - 1u;
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    int64_t const row = static_cast<int64_t>(blockIdx.x) * kGkeyWarps + warp;
    if (row >= static_cast<int64_t>(totalQ) * numKvHeads)
    {
        return;
    }
    sk::KeyedRow const r = sk::keyedRow(
        row, scores, headStride, queryStride, nValid, out, outQueryStride, outHeadStride, numKvHeads, numBlocks, 1);
    uint32_t* scratch = sScratch[warp];
    int const n = static_cast<int>(r.localStart) + 1; // nValid when it is >= 1
    if (r.len == 0 || n > numBlocks)
    {
        if constexpr (kFallback)
        {
            sk::selRowKeyed(r.src, r.len, r.localStart, 0, r.dst, scratch, lane);
        }
        return;
    }
    int const q = static_cast<int>(row / numKvHeads);
    int const head = static_cast<int>(row % numKvHeads);
    uint32_t const* keys = reinterpret_cast<uint32_t const*>(
        groupKeys + static_cast<int64_t>(head) * keyHeadStride + static_cast<int64_t>(q) * keyQueryStride);
    int const hist = n - 1; // scored blocks [0, hist); block hist is the forced local block
    int const numGroups = (hist + kGroupBlocks - 1) / kGroupBlocks;
    uint32_t const localKey = sr::regOrderedKey(sr::kLocalScore);

    // Step 2's qualifying groups (scratch[kGroupList ..]): key valid and (key < kc, or key == kc and group <= gc).
    uint32_t* glist = scratch + kGroupList;
    auto listGroups = [&](uint32_t kc, uint32_t gc)
    {
        int nq = 0;
        for (int c = 0; c < numGroups; c += 32 * kKeyVec)
        {
            uint32_t kk[kKeyVec];
#pragma unroll
            for (int i = 0; i < kKeyVec; ++i)
            {
                int const g = c + lane + 32 * i;
                kk[i] = g < numGroups ? __ldg(keys + g) : 0xFFFFFFFFu;
            }
#pragma unroll
            for (int i = 0; i < kKeyVec; ++i)
            {
                if (c + 32 * i >= numGroups)
                {
                    break;
                }
                uint32_t const g = static_cast<uint32_t>(c + lane + 32 * i);
                bool const qual = kk[i] < sr::kNegInfKey && (kk[i] < kc || (kk[i] == kc && g <= gc));
                uint32_t const m = __ballot_sync(sr::kFull, qual);
                if (qual)
                {
                    int const pos = nq + __popc(m & ltMask);
                    if (pos < kGkeyMaxGroups)
                    {
                        glist[pos] = g;
                    }
                }
                nq += __popc(m);
            }
        }
        return nq;
    };

    // 1. Lane bests and the group bound: every key load of a chunk is issued before any is used. 2. The qualifying
    // groups under that bound. With kKeysInRegs, rows of at most kRegKeyGroups groups keep their keys in registers
    // between steps 1 and 2 instead of reading them again (the same list in the same order as
    // listGroups(bound, 0xFFFFFFFF)).
    uint32_t best = lane == 0 ? localKey : 0xFFFFFFFFu;
    uint32_t bound;
    int nq = 0;
    if (kKeysInRegs && numGroups <= kRegKeyGroups)
    {
        uint32_t kr[2 * kKeyVec];
#pragma unroll
        for (int i = 0; i < 2 * kKeyVec; ++i)
        {
            int const g = lane + 32 * i;
            kr[i] = g < numGroups ? __ldg(keys + g) : 0xFFFFFFFFu;
        }
#pragma unroll
        for (int i = 0; i < 2 * kKeyVec; ++i)
        {
            best = min(best, kr[i]);
        }
        bound = gkeySixteenthSmallest(best, lane);
#pragma unroll
        for (int i = 0; i < 2 * kKeyVec; ++i)
        {
            if (32 * i >= numGroups)
            {
                break;
            }
            bool const qual = kr[i] <= bound && kr[i] < sr::kNegInfKey;
            uint32_t const m = __ballot_sync(sr::kFull, qual);
            if (qual)
            {
                int const pos = nq + __popc(m & ltMask);
                if (pos < kGkeyMaxGroups)
                {
                    glist[pos] = static_cast<uint32_t>(lane + 32 * i);
                }
            }
            nq += __popc(m);
        }
    }
    else
    {
        for (int c = 0; c < numGroups; c += 32 * kKeyVec)
        {
            uint32_t kk[kKeyVec];
#pragma unroll
            for (int i = 0; i < kKeyVec; ++i)
            {
                int const g = c + lane + 32 * i;
                kk[i] = g < numGroups ? __ldg(keys + g) : 0xFFFFFFFFu;
            }
#pragma unroll
            for (int i = 0; i < kKeyVec; ++i)
            {
                best = min(best, kk[i]);
            }
        }
        bound = gkeySixteenthSmallest(best, lane);
        nq = listGroups(bound, 0xFFFFFFFFu);
    }
    if constexpr (kExact)
    {
        if (nq > kGkeyMaxGroups)
        {
            // Exact group bound: g16 = the 16th smallest of the group keys and the forced block's; below = the items
            // under it; the tied groups kept are the (16 - below) with the smallest index (gc).
            auto countGroupsLess = [&](uint32_t cut)
            {
                int c = (lane == 0 && localKey < cut) ? 1 : 0;
                for (int g = lane; g < numGroups; g += 32)
                {
                    c += __ldg(keys + g) < cut ? 1 : 0;
                }
                return c;
            };
            uint32_t const lo = __reduce_min_sync(sr::kFull, best);
            uint32_t const g16 = gkeyKthSmallest(sr::kTopK, lo, bound, countGroupsLess);
            uint32_t gc = 0xFFFFFFFFu;
            if (g16 < sr::kNegInfKey)
            {
                int const below
                    = static_cast<int>(__reduce_add_sync(sr::kFull, static_cast<uint32_t>(countGroupsLess(g16))));
                int const need = sr::kTopK - below;
                auto countTiedBefore = [&](uint32_t cut)
                {
                    int c = 0;
                    for (int g = lane; g < numGroups; g += 32)
                    {
                        c += (__ldg(keys + g) == g16 && static_cast<uint32_t>(g) < cut) ? 1 : 0;
                    }
                    return c;
                };
                int const tied = static_cast<int>(__reduce_add_sync(
                    sr::kFull, static_cast<uint32_t>(countTiedBefore(static_cast<uint32_t>(numGroups)))));
                if (tied > need)
                {
                    gc = gkeyKthSmallest(need, 0u, static_cast<uint32_t>(numGroups - 1), countTiedBefore);
                }
            }
            __syncwarp();
            nq = listGroups(g16, gc);
        }
    }
    if (nq > kGkeyMaxGroups)
    {
        __syncwarp();
        if constexpr (kFallback)
        {
            sk::selRowKeyed(r.src, r.len, r.localStart, 0, r.dst, scratch, lane);
        }
        return;
    }
    __syncwarp();

    // 3. Their elements (8 consecutive floats per group; all loads issued first) and the element bound.
    int const nElem = nq * kGroupBlocks;
    float ev[kGkeyElems];
#pragma unroll
    for (int j = 0; j < kGkeyElems; ++j)
    {
        int const e = lane + 32 * j;
        int const b = e < nElem ? static_cast<int>(glist[e / kGroupBlocks]) * kGroupBlocks + (e % kGroupBlocks) : hist;
        ev[j] = b < hist ? __ldg(r.src + b) : __int_as_float(0xffffffff);
    }
    // Keys of the loaded elements; rounds past nElem hold none (a warp-uniform exit).
    uint32_t ek[kGkeyElems];
#pragma unroll
    for (int j = 0; j < kGkeyElems; ++j)
    {
        ek[j] = 0xFFFFFFFFu;
    }
#pragma unroll
    for (int j = 0; j < kGkeyElems; ++j)
    {
        if (32 * j >= nElem)
        {
            break;
        }
        // A slot without an element holds the all-ones pattern, whose key 0xFFFFFFFF is never a candidate.
        ek[j] = sr::regOrderedKey(ev[j]);
    }
    uint32_t lb = lane == 0 ? localKey : 0xFFFFFFFFu;
#pragma unroll
    for (int j = 0; j < kGkeyElems; ++j)
    {
        lb = min(lb, ek[j]);
    }
    uint32_t const bound2 = gkeySixteenthSmallest(lb, lane);

    // 4. The candidate blocks (composite order is decided by keyedFinish from the row's values), then the keyed finish.
    bool const localIn = lane == 0 && localKey <= bound2;
    int cnt = localIn ? 1 : 0;
#pragma unroll
    for (int j = 0; j < kGkeyElems; ++j)
    {
        cnt += (ek[j] <= bound2 && ek[j] < sr::kNegInfKey) ? 1 : 0;
    }
    int incl = cnt;
#pragma unroll
    for (int o = 1; o < 32; o *= 2)
    {
        int const up = __shfl_up_sync(sr::kFull, incl, o);
        if (lane >= o)
        {
            incl += up;
        }
    }
    int const total = __shfl_sync(sr::kFull, incl, 31);
    if (total <= kGkeyCap)
    {
        int slot = incl - cnt;
        if (localIn)
        {
            scratch[slot++] = static_cast<uint32_t>(hist);
        }
#pragma unroll
        for (int j = 0; j < kGkeyElems; ++j)
        {
            if (ek[j] <= bound2 && ek[j] < sr::kNegInfKey)
            {
                int const e = lane + 32 * j;
                scratch[slot++] = glist[e / kGroupBlocks] * kGroupBlocks + static_cast<uint32_t>(e % kGroupBlocks);
            }
        }
        __syncwarp();
        sk::keyedFinish(total, r.src, r.localStart, 0, r.dst, scratch, lane);
        return;
    }
    if constexpr (kExact)
    {
        if (total <= kGkeyRankCap)
        {
            // Exact rank of up to 64 candidates (two per lane): their keys at scratch[0 ..), blocks at
            // scratch[kRankBlocks ..) (the group list is still read); each candidate's rank is the number of composites
            // (key, block) below its own, and the 16 of rank < 16 are the picks.
            uint32_t* rkeys = scratch;
            uint32_t* rblks = scratch + kRankBlocks;
            int slot = incl - cnt;
            if (localIn)
            {
                rkeys[slot] = localKey;
                rblks[slot] = static_cast<uint32_t>(hist);
                ++slot;
            }
#pragma unroll
            for (int j = 0; j < kGkeyElems; ++j)
            {
                if (ek[j] <= bound2 && ek[j] < sr::kNegInfKey)
                {
                    int const e = lane + 32 * j;
                    rkeys[slot] = ek[j];
                    rblks[slot] = glist[e / kGroupBlocks] * kGroupBlocks + static_cast<uint32_t>(e % kGroupBlocks);
                    ++slot;
                }
            }
            __syncwarp();
            bool const has0 = lane < total;
            bool const has1 = lane + 32 < total;
            uint32_t const k0 = has0 ? rkeys[lane] : 0xFFFFFFFFu;
            uint32_t const b0 = has0 ? rblks[lane] : 0xFFFFFFFFu;
            uint32_t const k1 = has1 ? rkeys[lane + 32] : 0xFFFFFFFFu;
            uint32_t const b1 = has1 ? rblks[lane + 32] : 0xFFFFFFFFu;
            int rank0 = 0;
            int rank1 = 0;
            for (int i = 0; i < total; ++i)
            {
                uint32_t const ki = rkeys[i];
                uint32_t const bi = rblks[i];
                rank0 += (ki < k0 || (ki == k0 && bi < b0)) ? 1 : 0;
                rank1 += (ki < k1 || (ki == k1 && bi < b1)) ? 1 : 0;
            }
            bool const pick0 = has0 && rank0 < sr::kTopK;
            bool const pick1 = has1 && rank1 < sr::kTopK;
            uint32_t const m0 = __ballot_sync(sr::kFull, pick0);
            uint32_t const m1 = __ballot_sync(sr::kFull, pick1);
            __syncwarp();
            if (pick0)
            {
                scratch[__popc(m0 & ltMask)] = b0;
            }
            if (pick1)
            {
                scratch[__popc(m0) + __popc(m1 & ltMask)] = b1;
            }
            __syncwarp();
            sk::keyedFinish(__popc(m0) + __popc(m1), r.src, r.localStart, 0, r.dst, scratch, lane);
            return;
        }
        // Exact element bound: e16 = the 16th smallest of the loaded keys and the forced block's; the tied elements
        // kept are the (16 - below) with the smallest block (bc; the forced block hist is the largest).
        auto blockOf = [&](int j)
        {
            int const e = lane + 32 * j;
            return glist[e / kGroupBlocks] * kGroupBlocks + static_cast<uint32_t>(e % kGroupBlocks);
        };
        auto countElemLess = [&](uint32_t cut)
        {
            int c = (lane == 0 && localKey < cut) ? 1 : 0;
#pragma unroll
            for (int j = 0; j < kGkeyElems; ++j)
            {
                c += ek[j] < cut ? 1 : 0;
            }
            return c;
        };
        uint32_t const lo = __reduce_min_sync(sr::kFull, lb);
        uint32_t const e16 = gkeyKthSmallest(sr::kTopK, lo, bound2, countElemLess);
        uint32_t bc = 0xFFFFFFFFu;
        if (e16 < sr::kNegInfKey)
        {
            int const below = static_cast<int>(__reduce_add_sync(sr::kFull, static_cast<uint32_t>(countElemLess(e16))));
            int const need = sr::kTopK - below;
            auto countTiedBefore = [&](uint32_t cut)
            {
                int c = (lane == 0 && localKey == e16 && static_cast<uint32_t>(hist) < cut) ? 1 : 0;
#pragma unroll
                for (int j = 0; j < kGkeyElems; ++j)
                {
                    c += (ek[j] == e16 && blockOf(j) < cut) ? 1 : 0;
                }
                return c;
            };
            int const tied = static_cast<int>(
                __reduce_add_sync(sr::kFull, static_cast<uint32_t>(countTiedBefore(static_cast<uint32_t>(hist) + 1u))));
            if (tied > need)
            {
                bc = gkeyKthSmallest(need, 0u, static_cast<uint32_t>(hist), countTiedBefore);
            }
        }
        auto isCand = [&](uint32_t key, uint32_t blk)
        { return key < sr::kNegInfKey && (key < e16 || (key == e16 && blk <= bc)); };
        bool const localIn2 = lane == 0 && isCand(localKey, static_cast<uint32_t>(hist));
        int cnt2 = localIn2 ? 1 : 0;
#pragma unroll
        for (int j = 0; j < kGkeyElems; ++j)
        {
            cnt2 += (ek[j] < sr::kNegInfKey && isCand(ek[j], blockOf(j))) ? 1 : 0;
        }
        int incl2 = cnt2;
#pragma unroll
        for (int o = 1; o < 32; o *= 2)
        {
            int const up = __shfl_up_sync(sr::kFull, incl2, o);
            if (lane >= o)
            {
                incl2 += up;
            }
        }
        int const total2 = __shfl_sync(sr::kFull, incl2, 31);
        __syncwarp();
        int slot = incl2 - cnt2;
        if (localIn2)
        {
            scratch[slot++] = static_cast<uint32_t>(hist);
        }
#pragma unroll
        for (int j = 0; j < kGkeyElems; ++j)
        {
            if (ek[j] < sr::kNegInfKey && isCand(ek[j], blockOf(j)))
            {
                scratch[slot++] = blockOf(j);
            }
        }
        __syncwarp();
        sk::keyedFinish(total2, r.src, r.localStart, 0, r.dst, scratch, lane);
        return;
    }
    __syncwarp();
    if constexpr (kFallback)
    {
        sk::selRowKeyed(r.src, r.len, r.localStart, 0, r.dst, scratch, lane);
    }
}

} // namespace minimaxM31SelectGkey
