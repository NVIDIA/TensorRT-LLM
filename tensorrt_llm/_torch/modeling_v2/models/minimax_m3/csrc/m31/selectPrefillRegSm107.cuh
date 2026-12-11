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

// Prefill top-16 block select for row-major scores, one warp per (query, head) row, without the tile select's
// shared-memory staging or block-wide barrier (rows are independent).
//
// Same table as the tile select (selectPrefillTileSm103.cu) and minimax_m3_select_blocks: per row the
// clamp(nValid[query], 0, numBlocks) leading blocks, the last localBlocks of them (counted from the unclamped count)
// forced to 1e29 and the first initBlocks to 1e30 (local wins), ranked by the ascending ordered key of the float bits
// (larger score first; NaN above +inf, +0 above -0, negative NaN below -inf), ties to the smaller block; the picks
// whose key is -inf or a negative NaN dropped; the rest written in ascending block order with a -1 tail.
//
// That table is the set of valid keys (key < kNegInfKey) among the 16 smallest (key, block) pairs, so any exact top-16
// of the valid keys under (key, block) gives it. Lane l holds blocks 4 (l + 32 i) .. + 3; every float4 load of a pass
// is issued before any is used. Per row:
//   1. each lane's maximum of the forced values (NaN-propagating; a row with a NaN takes the exact radix path);
//   2. bound = the 16th largest lane maximum (at least 16 values are >= it, so the 16 best are), floored at -FLT_MAX
//      so -inf never qualifies;
//   3. only the values >= bound (about 20 per row) are keyed, as the unique composite (ordered key << 32 | block) whose
//      ascending order is the select's order;
//   4. up to 32 candidates: a warp sort of the composites gives the 16 best, a second sort of their blocks the output
//      order; up to the cap: exact rank in shared memory; more (heavy ties): an exact 4 x 8-bit radix select.
// selectPrefillRowsRegKernel keeps the whole row in registers (launches of at most kRegMaxBlocks blocks);
// selectPrefillRowsStreamKernel streams it in chunks of 128 kSelChunk blocks and re-reads it (L1 / L2) for steps 3-4,
// a fixed register footprint for any row length.

#pragma once

#include <cfloat>
#include <cstdint>
#include <cuda_runtime.h>

namespace minimaxM31SelectReg
{

constexpr int kTopK = 16;
constexpr uint32_t kFull = 0xFFFFFFFFu;
constexpr float kInitScore = 1.0e30f;
constexpr float kLocalScore = 1.0e29f;
// Keys >= kNegInfKey (-inf and every negative NaN) are never picked.
constexpr uint32_t kNegInfKey = 0xFF800000u;
constexpr uint32_t kAbsent = 0xFFFFFFFFu;
// Rows per CTA (one warp each).
constexpr int kRegWarps = 4;
// Candidates ranked in place; more take the radix select.
constexpr int kRegCap = 64;
// Widest launch (numBlocks) the register-resident kernel takes (12 float4 per lane); wider launches take the streaming
// kernel, whose fixed register footprint keeps the occupancy that long rows need.
constexpr int kRegMaxBlocks = 1536;
// float4 loads per lane in flight per chunk of the streaming kernel.
constexpr int kSelChunk = 8;
// Candidates the streaming kernel ranks in place; more take its radix select.
constexpr int kSelCap = 64;

__device__ __forceinline__ uint32_t regOrderedKey(float x)
{
    uint32_t const bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? bits : (~bits & 0x7fffffffu);
}

// float4s per lane for rows of up to numBlocks blocks: the instantiated rungs.
__host__ __device__ inline int regVecFor(int numBlocks)
{
    int const v = (numBlocks + 127) / 128;
    if (v <= 1)
        return 1;
    if (v <= 2)
        return 2;
    if (v <= 4)
        return 4;
    if (v <= 6)
        return 6;
    if (v <= 8)
        return 8;
    if (v <= 12)
        return 12;
    return 0;
}

// TSEL_REG2's rungs: regVecFor's plus 10 float4s per lane (rows of 1153 .. 1280 blocks, and 1025 .. 1152 ones, which
// regVecFor sends to 12).
__host__ __device__ inline int regVecFor2(int numBlocks)
{
    int const v = (numBlocks + 127) / 128;
    if (v == 9 || v == 10)
    {
        return 10;
    }
    return regVecFor(numBlocks);
}

__device__ __forceinline__ float regMaxNan(float a, float b)
{
    float r;
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// Forced row values of the float4 at block b: init blocks 1e30, local blocks 1e29 (local wins), blocks at or past len
// -inf (never picked: -inf is not a valid key).
__device__ __forceinline__ float4 regForce(float4 y, int b, int len, int64_t localStart, int initBlocks)
{
    if (b >= initBlocks && static_cast<int64_t>(b) + 3 < localStart && b + 3 < len)
    {
        return y;
    }
    float v[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
    for (int c = 0; c < 4; ++c)
    {
        int const bc = b + c;
        float s = v[c];
        if (bc < initBlocks)
        {
            s = kInitScore;
        }
        if (bc >= localStart)
        {
            s = kLocalScore;
        }
        v[c] = bc < len ? s : __int_as_float(0xff800000);
    }
    return make_float4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float regGet(float4 const& y, int c)
{
    return c == 0 ? y.x : c == 1 ? y.y : c == 2 ? y.z : y.w;
}

// Ascending bitonic sort of one value per lane over the warp.
template <typename T>
__device__ __forceinline__ T regWarpSortAsc(T v, int lane)
{
#pragma unroll
    for (int size = 2; size <= 32; size *= 2)
    {
#pragma unroll
        for (int stride = size / 2; stride > 0; stride /= 2)
        {
            T const pv = __shfl_xor_sync(kFull, v, stride);
            // The lower lane of an ascending pair (or the upper of a descending one) keeps the minimum.
            bool const keepMin = ((lane & size) == 0) == ((lane & stride) == 0);
            v = keepMin ? (pv < v ? pv : v) : (pv > v ? pv : v);
        }
    }
    return v;
}

// TSEL_REG2's candidate gather: every lane appends its own values >= bf as composites (ordered key << 32 | block) at
// slots taken from a shared counter, in no particular order (every later stage depends only on the set: the composites
// are unique). Per float4 position: a 4-bit hit mask and one warp vote; only positions holding a candidate in some lane
// run the append loop (one iteration per hit of the lane), instead of four ballots per position.
__device__ __forceinline__ void regAppendHits(
    float4 const& y, float bf, uint32_t block0, uint64_t* cand, uint32_t* counter, int cap)
{
    uint32_t m = (y.x >= bf ? 1u : 0u) | (y.y >= bf ? 2u : 0u) | (y.z >= bf ? 4u : 0u) | (y.w >= bf ? 8u : 0u);
    if (__any_sync(kFull, m != 0u))
    {
        while (m != 0u)
        {
            int const c = __ffs(m) - 1;
            m &= m - 1u;
            float const v = c == 0 ? y.x : c == 1 ? y.y : c == 2 ? y.z : y.w;
            uint32_t const slot = atomicAdd(counter, 1u);
            if (slot < static_cast<uint32_t>(cap))
            {
                cand[slot] = (static_cast<uint64_t>(regOrderedKey(v)) << 32) | (block0 + static_cast<uint32_t>(c));
            }
        }
    }
}

template <int kVec>
__device__ __forceinline__ int regGatherAtomic(
    float4 const (&x)[kVec], float bf, uint64_t* cand, uint32_t* counter, int cap, int lane, int blockBase)
{
    if (lane == 0)
    {
        *counter = 0u;
    }
    __syncwarp();
    // In registers each (i, c) position is a compare and a branch around the append (measured faster here than
    // regAppendHits, which the streaming select uses).
#pragma unroll
    for (int i = 0; i < kVec; ++i)
    {
#pragma unroll
        for (int c = 0; c < 4; ++c)
        {
            float const v = c == 0 ? x[i].x : c == 1 ? x[i].y : c == 2 ? x[i].z : x[i].w;
            if (v >= bf)
            {
                uint32_t const slot = atomicAdd(counter, 1u);
                if (slot < static_cast<uint32_t>(cap))
                {
                    uint32_t const b = static_cast<uint32_t>(blockBase + 4 * (lane + 32 * i) + c);
                    cand[slot] = (static_cast<uint64_t>(regOrderedKey(v)) << 32) | b;
                }
            }
        }
    }
    __syncwarp();
    return static_cast<int>(*reinterpret_cast<uint32_t volatile*>(counter));
}

// Writes the (at most 16) blocks in lanes 0 .. 15 (kNoBlock = none) ascending, -1 tail.
__device__ __forceinline__ void regWriteAscending(uint32_t blk, int32_t* __restrict__ dst, int lane)
{
    constexpr uint32_t kNoBlock = 0xFFFFFFFFu;
    uint32_t const s = regWarpSortAsc<uint32_t>(lane < kTopK ? blk : kNoBlock, lane);
    if (lane < kTopK)
    {
        dst[lane] = s == kNoBlock ? -1 : static_cast<int32_t>(s);
    }
}

// Exact path for any row: the valid keys (key < kNegInfKey) of the forced values; at most 16 of them are all picks,
// else a 4 x 8-bit radix select finds the 16th smallest, and the picks are taken in ascending block order.
template <int kVec>
__device__ __forceinline__ void selectRowRadix(
    float4 const (&x)[kVec], int32_t* __restrict__ dst, uint32_t* h, int lane)
{
    uint32_t const ltMask = (1u << lane) - 1u;
    int nValidKeys = 0;
#pragma unroll
    for (int i = 0; i < kVec; ++i)
    {
#pragma unroll
        for (int c = 0; c < 4; ++c)
        {
            nValidKeys += __popc(__ballot_sync(kFull, regOrderedKey(regGet(x[i], c)) < kNegInfKey));
        }
    }
    uint32_t prefix = 0xFFFFFFFFu;
    int remaining = kTopK;
    if (nValidKeys > kTopK)
    {
        prefix = 0;
#pragma unroll 1
        for (int pass = 0; pass < 4; ++pass)
        {
            int const shift = 24 - 8 * pass;
            uint32_t const hiMask = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int t = lane; t < 256; t += 32)
            {
                h[t] = 0;
            }
            __syncwarp();
#pragma unroll
            for (int i = 0; i < kVec; ++i)
            {
#pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    uint32_t const k = regOrderedKey(regGet(x[i], c));
                    bool const match = k < kNegInfKey && (k & hiMask) == prefix;
                    uint32_t const mm = __ballot_sync(kFull, match);
                    if (match)
                    {
                        uint32_t const digit = (k >> shift) & 0xFFu;
                        uint32_t const peers = __match_any_sync(mm, digit);
                        if ((__ffs(peers) - 1) == lane)
                        {
                            atomicAdd(&h[digit], static_cast<uint32_t>(__popc(peers)));
                        }
                    }
                }
            }
            __syncwarp();
            uint32_t cnt[8];
            uint32_t local = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t)
            {
                cnt[t] = h[lane * 8 + t];
                local += cnt[t];
            }
            uint32_t incl = local;
#pragma unroll
            for (int o = 1; o < 32; o *= 2)
            {
                uint32_t const up = __shfl_up_sync(kFull, incl, o);
                if (lane >= o)
                {
                    incl += up;
                }
            }
            uint32_t const excl = incl - local;
            bool const mine = excl < static_cast<uint32_t>(remaining) && incl >= static_cast<uint32_t>(remaining);
            int const ownerLane = __ffs(__ballot_sync(kFull, mine)) - 1;
            int digitSel = 0;
            uint32_t below = 0;
            if (lane == ownerLane)
            {
                uint32_t acc = excl;
#pragma unroll
                for (int t = 0; t < 8; ++t)
                {
                    if (acc + cnt[t] >= static_cast<uint32_t>(remaining))
                    {
                        digitSel = lane * 8 + t;
                        below = acc;
                        break;
                    }
                    acc += cnt[t];
                }
            }
            digitSel = __shfl_sync(kFull, digitSel, ownerLane);
            below = __shfl_sync(kFull, below, ownerLane);
            prefix |= static_cast<uint32_t>(digitSel) << shift;
            remaining -= static_cast<int>(below);
            __syncwarp();
        }
    }
    // Take every valid key below prefix and the first `remaining` equal to it (all valid keys when there are at most
    // 16: prefix = max, remaining = 16), in ascending block order (i, lane, c).
    int count = 0;
    int ties = 0;
#pragma unroll
    for (int i = 0; i < kVec; ++i)
    {
        uint32_t k[4];
        bool tie[4];
        uint32_t tm[4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
        {
            k[c] = regOrderedKey(regGet(x[i], c));
            tie[c] = k[c] < kNegInfKey && k[c] == prefix;
            tm[c] = __ballot_sync(kFull, tie[c]);
        }
        int tieRank
            = ties + __popc(tm[0] & ltMask) + __popc(tm[1] & ltMask) + __popc(tm[2] & ltMask) + __popc(tm[3] & ltMask);
        bool take[4];
        uint32_t km[4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
        {
            take[c] = (k[c] < kNegInfKey && k[c] < prefix) || (tie[c] && tieRank < remaining);
            tieRank += tie[c] ? 1 : 0;
            km[c] = __ballot_sync(kFull, take[c]);
        }
        int slot
            = count + __popc(km[0] & ltMask) + __popc(km[1] & ltMask) + __popc(km[2] & ltMask) + __popc(km[3] & ltMask);
        int const b = 4 * (lane + 32 * i);
#pragma unroll
        for (int c = 0; c < 4; ++c)
        {
            if (take[c])
            {
                if (slot < kTopK)
                {
                    dst[slot] = b + c;
                }
                ++slot;
            }
        }
        count += __popc(km[0]) + __popc(km[1]) + __popc(km[2]) + __popc(km[3]);
        ties += __popc(tm[0]) + __popc(tm[1]) + __popc(tm[2]) + __popc(tm[3]);
    }
    for (int r = count + lane; r < kTopK; r += 32)
    {
        dst[r] = -1;
    }
}

// One row held as x[i] = forced values of blocks 4 (lane + 32 i) .. + 3 (-inf at or past len). scratch: this warp's
// 256 shared words. Writes dst[0 .. 15].
//   - each lane's maximum (NaN-propagating); a row with a NaN takes the exact radix path;
//   - bound = the 16th largest lane maximum (at least 16 values are >= it, so the 16 best are), floored at -FLT_MAX so
//     -inf never qualifies; the values >= bound are the candidates, keyed (ordered key << 32 | block): unique, and
//     their ascending order is the select's order;
//   - up to 32 candidates: one warp sort of the composite keys gives the 16 best, a second sort of their blocks the
//     output order; up to kRegCap: exact rank in shared memory; more (heavy ties): the radix path.
template <int kVec, bool kAtomic = false>
__device__ __forceinline__ void selectRowFromRegs(
    float4 const (&x)[kVec], int32_t* __restrict__ dst, uint32_t* scratch, int lane)
{
    uint32_t const ltMask = (1u << lane) - 1u;
    float best = __int_as_float(0xff800000);
#pragma unroll
    for (int i = 0; i < kVec; ++i)
    {
        best = regMaxNan(best, regMaxNan(regMaxNan(x[i].x, x[i].y), regMaxNan(x[i].z, x[i].w)));
    }
    if (__any_sync(kFull, best != best))
    {
        selectRowRadix<kVec>(x, dst, scratch, lane);
        return;
    }
    float const bound = fmaxf(regWarpSortAsc<float>(best, lane), -FLT_MAX);
    float const bf = __shfl_sync(kFull, bound, 32 - kTopK);

    uint64_t* cand = reinterpret_cast<uint64_t*>(scratch);
    int nCand = 0;
    if constexpr (kAtomic)
    {
        // The counter word sits past the candidates and the picks (radix's histogram reuses it afterwards).
        nCand = regGatherAtomic<kVec>(x, bf, cand, scratch + 255, kRegCap, lane, 0);
    }
#pragma unroll
    for (int i = 0; i < (kAtomic ? 0 : kVec); ++i)
    {
        bool const f0 = x[i].x >= bf;
        bool const f1 = x[i].y >= bf;
        bool const f2 = x[i].z >= bf;
        bool const f3 = x[i].w >= bf;
        if (!__any_sync(kFull, f0 || f1 || f2 || f3))
        {
            continue;
        }
        uint32_t const m0 = __ballot_sync(kFull, f0);
        uint32_t const m1 = __ballot_sync(kFull, f1);
        uint32_t const m2 = __ballot_sync(kFull, f2);
        uint32_t const m3 = __ballot_sync(kFull, f3);
        int slot = nCand + __popc(m0 & ltMask) + __popc(m1 & ltMask) + __popc(m2 & ltMask) + __popc(m3 & ltMask);
        uint32_t const b = 4u * static_cast<uint32_t>(lane + 32 * i);
        bool const f[4] = {f0, f1, f2, f3};
#pragma unroll
        for (int c = 0; c < 4; ++c)
        {
            if (f[c])
            {
                if (slot < kRegCap)
                {
                    cand[slot] = (static_cast<uint64_t>(regOrderedKey(regGet(x[i], c))) << 32) | (b + c);
                }
                ++slot;
            }
        }
        nCand += __popc(m0) + __popc(m1) + __popc(m2) + __popc(m3);
    }
    __syncwarp();
    if (nCand <= 32)
    {
        uint64_t const v = regWarpSortAsc<uint64_t>(lane < nCand ? cand[lane] : ~0ull, lane);
        regWriteAscending(v == ~0ull ? 0xFFFFFFFFu : static_cast<uint32_t>(v), dst, lane);
        return;
    }
    if (nCand <= kRegCap)
    {
        uint64_t const c0 = cand[lane];
        uint64_t const c1 = lane + 32 < nCand ? cand[lane + 32] : ~0ull;
        int r0 = 0;
        int r1 = 0;
        for (int j = 0; j < nCand; ++j)
        {
            uint64_t const cj = cand[j];
            r0 += cj < c0;
            r1 += cj < c1;
        }
        // Exactly 16 have rank < 16 (the composite keys are unique); gather their blocks into lanes 0 .. 15.
        bool const s0 = r0 < kTopK;
        bool const s1 = lane + 32 < nCand && r1 < kTopK;
        uint32_t const b0 = __ballot_sync(kFull, s0);
        uint32_t const b1 = __ballot_sync(kFull, s1);
        __syncwarp();
        uint32_t* picked = scratch + 2 * kRegCap;
        if (s0)
        {
            picked[__popc(b0 & ltMask)] = static_cast<uint32_t>(c0);
        }
        if (s1)
        {
            picked[__popc(b0) + __popc(b1 & ltMask)] = static_cast<uint32_t>(c1);
        }
        __syncwarp();
        regWriteAscending(lane < kTopK ? picked[lane] : 0xFFFFFFFFu, dst, lane);
        return;
    }
    __syncwarp();
    selectRowRadix<kVec>(x, dst, scratch, lane);
}

template <int kVec, bool kAtomic = false>
__global__ void __launch_bounds__(kRegWarps * 32)
    selectPrefillRowsRegKernel(float const* __restrict__ scores, int64_t headStride, int64_t queryStride,
        int32_t const* __restrict__ nValid, int32_t* __restrict__ out, int64_t outQueryStride, int64_t outHeadStride,
        int numKvHeads, int numBlocks, int totalQ, int initBlocks, int localBlocks)
{
    // Candidate keys then blocks per warp; the radix histogram reuses the same words (256 bins).
    __shared__ __align__(16) uint32_t sScratch[kRegWarps][256];

    int const warp = threadIdx.x / 32;
    int const lane = threadIdx.x % 32;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif

    int64_t const row = static_cast<int64_t>(blockIdx.x) * kRegWarps + warp;
    if (row >= static_cast<int64_t>(totalQ) * numKvHeads)
    {
        return;
    }
    int const q = static_cast<int>(row / numKvHeads);
    int const head = static_cast<int>(row % numKvHeads);
    int const raw = nValid[q];
    int const len = max(0, min(raw, numBlocks));
    int64_t const localStart = max(static_cast<int64_t>(raw) - localBlocks, static_cast<int64_t>(0));
    float const* src = scores + static_cast<int64_t>(head) * headStride + static_cast<int64_t>(q) * queryStride;
    int32_t* dst = out + static_cast<int64_t>(q) * outQueryStride + static_cast<int64_t>(head) * outHeadStride;

    // ---- 1. load (every float4 load issued before any is used), then force ----
    // A row whose base is 16-byte aligned loads every float4 that lies inside numBlocks unconditionally (an index past
    // the row's own count reads the row base instead), so no load sits behind a branch; the rest (the tail float4 that
    // crosses numBlocks, or an unaligned row) loads scalars.
    if (len == 0)
    {
        // No valid block: an all -1 table, without reading the scores.
        if (lane < kTopK)
        {
            dst[lane] = -1;
        }
        return;
    }
    // The vector path re-reads the row base for float4s past the count, so it needs 4 valid floats there.
    bool const vec = (reinterpret_cast<uintptr_t>(src) & 15) == 0 && len >= 4;
    float4 x[kVec];
    if (vec)
    {
#pragma unroll
        for (int i = 0; i < kVec; ++i)
        {
            int const b = 4 * (lane + 32 * i);
            bool const inRow = b + 3 < len;
            x[i] = __ldg(reinterpret_cast<float4 const*>(src + (inRow ? b : 0)));
        }
    }
#pragma unroll
    for (int i = 0; i < kVec; ++i)
    {
        int const b = 4 * (lane + 32 * i);
        if (!(vec && b + 3 < len) && b < len)
        {
            x[i].x = __ldg(src + b);
            x[i].y = b + 1 < len ? __ldg(src + b + 1) : 0.f;
            x[i].z = b + 2 < len ? __ldg(src + b + 2) : 0.f;
            x[i].w = b + 3 < len ? __ldg(src + b + 3) : 0.f;
        }
        x[i] = regForce(x[i], b, len, localStart, initBlocks);
    }
    selectRowFromRegs<kVec, kAtomic>(x, dst, sScratch[warp], lane);
}

// Chunk ch of the row, forced: x[i] = blocks 4 (lane + 32 (kSelChunk ch + i)) .. + 3. With vec (a 16-byte aligned row
// of at least 4 valid blocks) every float4 inside the row's count loads unconditionally (an index past it reads the row
// base), so no load waits behind a branch; the float4 that crosses the count, or a row without vec, loads scalars.
__device__ __forceinline__ void selLoadChunk(float4 (&x)[kSelChunk], float const* __restrict__ src, bool vec, int ch,
    int len, int64_t localStart, int initBlocks, int lane)
{
    int const b0 = 4 * (lane + 32 * kSelChunk * ch);
    if (vec)
    {
#pragma unroll
        for (int i = 0; i < kSelChunk; ++i)
        {
            int const b = b0 + 128 * i;
            x[i] = __ldg(reinterpret_cast<float4 const*>(src + (b + 3 < len ? b : 0)));
        }
    }
#pragma unroll
    for (int i = 0; i < kSelChunk; ++i)
    {
        int const b = b0 + 128 * i;
        if (!(vec && b + 3 < len) && b < len)
        {
            x[i].x = __ldg(src + b);
            x[i].y = b + 1 < len ? __ldg(src + b + 1) : 0.f;
            x[i].z = b + 2 < len ? __ldg(src + b + 2) : 0.f;
            x[i].w = b + 3 < len ? __ldg(src + b + 3) : 0.f;
        }
        x[i] = regForce(x[i], b, len, localStart, initBlocks);
    }
}

// selLoadChunk for TSEL_REG2: a chunk whose blocks all lie in [0, fastEnd) (fastEnd = min(localStart, len) with
// initBlocks 0 on a vector row, else 0) loads its float4s with no per-lane checks or forcing.
__device__ __forceinline__ void selLoadChunk2(float4 (&x)[kSelChunk], float const* __restrict__ src, bool vec, int ch,
    int len, int64_t localStart, int initBlocks, int fastEnd, int lane)
{
    if (128 * kSelChunk * (ch + 1) <= fastEnd)
    {
        int const b0 = 4 * (lane + 32 * kSelChunk * ch);
#pragma unroll
        for (int i = 0; i < kSelChunk; ++i)
        {
            x[i] = __ldg(reinterpret_cast<float4 const*>(src + b0 + 128 * i));
        }
        return;
    }
    selLoadChunk(x, src, vec, ch, len, localStart, initBlocks, lane);
}

// Exact path for any row: the valid keys (key < kNegInfKey) of the forced values; at most 16 of them are all picks,
// else a 4 x 8-bit radix select finds the 16th smallest, and the picks are taken in ascending block order.
__device__ __noinline__ void selRowRadix(float const* __restrict__ src, bool vec, int len, int64_t localStart,
    int initBlocks, int32_t* __restrict__ dst, uint32_t* h, int lane)
{
    uint32_t const ltMask = (1u << lane) - 1u;
    int const nChunks = (len + 128 * kSelChunk - 1) / (128 * kSelChunk);
    float4 x[kSelChunk];
    int nValidKeys = 0;
    for (int ch = 0; ch < nChunks; ++ch)
    {
        selLoadChunk(x, src, vec, ch, len, localStart, initBlocks, lane);
#pragma unroll
        for (int i = 0; i < kSelChunk; ++i)
        {
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                nValidKeys += __popc(__ballot_sync(kFull, regOrderedKey(regGet(x[i], c)) < kNegInfKey));
            }
        }
    }
    uint32_t prefix = 0xFFFFFFFFu;
    int remaining = kTopK;
    if (nValidKeys > kTopK)
    {
        prefix = 0;
        for (int pass = 0; pass < 4; ++pass)
        {
            int const shift = 24 - 8 * pass;
            uint32_t const hiMask = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int t = lane; t < 256; t += 32)
            {
                h[t] = 0;
            }
            __syncwarp();
            for (int ch = 0; ch < nChunks; ++ch)
            {
                selLoadChunk(x, src, vec, ch, len, localStart, initBlocks, lane);
#pragma unroll
                for (int i = 0; i < kSelChunk; ++i)
                {
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        uint32_t const k = regOrderedKey(regGet(x[i], c));
                        bool const match = k < kNegInfKey && (k & hiMask) == prefix;
                        uint32_t const mm = __ballot_sync(kFull, match);
                        if (match)
                        {
                            uint32_t const digit = (k >> shift) & 0xFFu;
                            uint32_t const peers = __match_any_sync(mm, digit);
                            if ((__ffs(peers) - 1) == lane)
                            {
                                atomicAdd(&h[digit], static_cast<uint32_t>(__popc(peers)));
                            }
                        }
                    }
                }
            }
            __syncwarp();
            uint32_t cnt[8];
            uint32_t local = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t)
            {
                cnt[t] = h[lane * 8 + t];
                local += cnt[t];
            }
            uint32_t incl = local;
#pragma unroll
            for (int o = 1; o < 32; o *= 2)
            {
                uint32_t const up = __shfl_up_sync(kFull, incl, o);
                if (lane >= o)
                {
                    incl += up;
                }
            }
            uint32_t const excl = incl - local;
            bool const mine = excl < static_cast<uint32_t>(remaining) && incl >= static_cast<uint32_t>(remaining);
            int const ownerLane = __ffs(__ballot_sync(kFull, mine)) - 1;
            int digitSel = 0;
            uint32_t below = 0;
            if (lane == ownerLane)
            {
                uint32_t acc = excl;
#pragma unroll
                for (int t = 0; t < 8; ++t)
                {
                    if (acc + cnt[t] >= static_cast<uint32_t>(remaining))
                    {
                        digitSel = lane * 8 + t;
                        below = acc;
                        break;
                    }
                    acc += cnt[t];
                }
            }
            digitSel = __shfl_sync(kFull, digitSel, ownerLane);
            below = __shfl_sync(kFull, below, ownerLane);
            prefix |= static_cast<uint32_t>(digitSel) << shift;
            remaining -= static_cast<int>(below);
            __syncwarp();
        }
    }
    // Take every valid key below prefix and the first `remaining` equal to it (all valid keys when there are at most
    // 16: prefix = max, remaining = 16), in ascending block order (chunk, i, lane, c).
    int count = 0;
    int ties = 0;
    for (int ch = 0; ch < nChunks; ++ch)
    {
        selLoadChunk(x, src, vec, ch, len, localStart, initBlocks, lane);
#pragma unroll
        for (int i = 0; i < kSelChunk; ++i)
        {
            uint32_t k[4];
            bool tie[4];
            uint32_t tm[4];
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                k[c] = regOrderedKey(regGet(x[i], c));
                tie[c] = k[c] < kNegInfKey && k[c] == prefix;
                tm[c] = __ballot_sync(kFull, tie[c]);
            }
            int tieRank = ties + __popc(tm[0] & ltMask) + __popc(tm[1] & ltMask) + __popc(tm[2] & ltMask)
                + __popc(tm[3] & ltMask);
            bool take[4];
            uint32_t km[4];
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                take[c] = (k[c] < kNegInfKey && k[c] < prefix) || (tie[c] && tieRank < remaining);
                tieRank += tie[c] ? 1 : 0;
                km[c] = __ballot_sync(kFull, take[c]);
            }
            int slot = count + __popc(km[0] & ltMask) + __popc(km[1] & ltMask) + __popc(km[2] & ltMask)
                + __popc(km[3] & ltMask);
            int const b = 4 * (lane + 32 * (kSelChunk * ch + i));
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                if (take[c])
                {
                    if (slot < kTopK)
                    {
                        dst[slot] = b + c;
                    }
                    ++slot;
                }
            }
            count += __popc(km[0]) + __popc(km[1]) + __popc(km[2]) + __popc(km[3]);
            ties += __popc(tm[0]) + __popc(tm[1]) + __popc(tm[2]) + __popc(tm[3]);
        }
    }
    for (int r = count + lane; r < kTopK; r += 32)
    {
        dst[r] = -1;
    }
}

// One row (see the file comment). scratch: this warp's 256 shared words. Writes dst[0 .. 15].
template <bool kAtomic = false>
__device__ __forceinline__ void selRow(float const* __restrict__ src, int len, int64_t localStart, int initBlocks,
    int32_t* __restrict__ dst, uint32_t* scratch, int lane)
{
    uint32_t const ltMask = (1u << lane) - 1u;
    if (len == 0)
    {
        // No valid block: an all -1 table, without reading the scores.
        if (lane < kTopK)
        {
            dst[lane] = -1;
        }
        return;
    }
    // The vector path re-reads the row base for float4s past the count, so it needs 4 valid floats there.
    bool const vec = (reinterpret_cast<uintptr_t>(src) & 15) == 0 && len >= 4;
    int const nChunks = (len + 128 * kSelChunk - 1) / (128 * kSelChunk);
    int const fastEnd
        = kAtomic && vec && initBlocks == 0 ? static_cast<int>(min(localStart, static_cast<int64_t>(len))) : 0;
    float4 x[kSelChunk];
    float best = __int_as_float(0xff800000);
    for (int ch = 0; ch < nChunks; ++ch)
    {
        selLoadChunk2(x, src, vec, ch, len, localStart, initBlocks, fastEnd, lane);
#pragma unroll
        for (int i = 0; i < kSelChunk; ++i)
        {
            best = regMaxNan(best, regMaxNan(regMaxNan(x[i].x, x[i].y), regMaxNan(x[i].z, x[i].w)));
        }
    }
    if (__any_sync(kFull, best != best))
    {
        selRowRadix(src, vec, len, localStart, initBlocks, dst, scratch, lane);
        return;
    }
    float const bound = fmaxf(regWarpSortAsc<float>(best, lane), -FLT_MAX);
    float const bf = __shfl_sync(kFull, bound, 32 - kTopK);

    uint64_t* cand = reinterpret_cast<uint64_t*>(scratch);
    int nCand = 0;
    if constexpr (kAtomic)
    {
        if (lane == 0)
        {
            scratch[255] = 0u;
        }
        __syncwarp();
    }
    for (int ch = 0; ch < nChunks; ++ch)
    {
        selLoadChunk2(x, src, vec, ch, len, localStart, initBlocks, fastEnd, lane);
        if constexpr (kAtomic)
        {
            // Appends to the running counter (reset above; it spans every chunk).
#pragma unroll
            for (int i = 0; i < kSelChunk; ++i)
            {
                regAppendHits(x[i], bf, static_cast<uint32_t>(4 * (lane + 32 * (kSelChunk * ch + i))), cand,
                    scratch + 255, kSelCap);
            }
            continue;
        }
#pragma unroll
        for (int i = 0; i < kSelChunk; ++i)
        {
            bool const f0 = x[i].x >= bf;
            bool const f1 = x[i].y >= bf;
            bool const f2 = x[i].z >= bf;
            bool const f3 = x[i].w >= bf;
            if (!__any_sync(kFull, f0 || f1 || f2 || f3))
            {
                continue;
            }
            uint32_t const m0 = __ballot_sync(kFull, f0);
            uint32_t const m1 = __ballot_sync(kFull, f1);
            uint32_t const m2 = __ballot_sync(kFull, f2);
            uint32_t const m3 = __ballot_sync(kFull, f3);
            int slot = nCand + __popc(m0 & ltMask) + __popc(m1 & ltMask) + __popc(m2 & ltMask) + __popc(m3 & ltMask);
            uint32_t const b = 4u * static_cast<uint32_t>(lane + 32 * (kSelChunk * ch + i));
            bool const f[4] = {f0, f1, f2, f3};
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                if (f[c])
                {
                    if (slot < kSelCap)
                    {
                        cand[slot] = (static_cast<uint64_t>(regOrderedKey(regGet(x[i], c))) << 32) | (b + c);
                    }
                    ++slot;
                }
            }
            nCand += __popc(m0) + __popc(m1) + __popc(m2) + __popc(m3);
        }
    }
    __syncwarp();
    if constexpr (kAtomic)
    {
        nCand = static_cast<int>(*reinterpret_cast<uint32_t volatile*>(scratch + 255));
    }
    if (nCand <= 32)
    {
        uint64_t const v = regWarpSortAsc<uint64_t>(lane < nCand ? cand[lane] : ~0ull, lane);
        regWriteAscending(v == ~0ull ? 0xFFFFFFFFu : static_cast<uint32_t>(v), dst, lane);
        return;
    }
    if (nCand <= kSelCap)
    {
        uint64_t const c0 = cand[lane];
        uint64_t const c1 = lane + 32 < nCand ? cand[lane + 32] : ~0ull;
        int r0 = 0;
        int r1 = 0;
        for (int j = 0; j < nCand; ++j)
        {
            uint64_t const cj = cand[j];
            r0 += cj < c0;
            r1 += cj < c1;
        }
        // Exactly 16 have rank < 16 (the composite keys are unique); gather their blocks into lanes 0 .. 15.
        bool const s0 = r0 < kTopK;
        bool const s1 = lane + 32 < nCand && r1 < kTopK;
        uint32_t const b0 = __ballot_sync(kFull, s0);
        uint32_t const b1 = __ballot_sync(kFull, s1);
        uint32_t* picked = scratch + 2 * kSelCap;
        if (s0)
        {
            picked[__popc(b0 & ltMask)] = static_cast<uint32_t>(c0);
        }
        if (s1)
        {
            picked[__popc(b0) + __popc(b1 & ltMask)] = static_cast<uint32_t>(c1);
        }
        __syncwarp();
        regWriteAscending(lane < kTopK ? picked[lane] : 0xFFFFFFFFu, dst, lane);
        return;
    }
    __syncwarp();
    selRowRadix(src, vec, len, localStart, initBlocks, dst, scratch, lane);
}

// One warp per (query, head) row of row-major scores: element (head, block, query) at
// scores[head * headStride + block + query * queryStride].
template <bool kAtomic = false>
__global__ void __launch_bounds__(kRegWarps * 32)
    selectPrefillRowsStreamKernel(float const* __restrict__ scores, int64_t headStride, int64_t queryStride,
        int32_t const* __restrict__ nValid, int32_t* __restrict__ out, int64_t outQueryStride, int64_t outHeadStride,
        int numKvHeads, int numBlocks, int totalQ, int initBlocks, int localBlocks)
{
    // Per warp: the candidate composites (kSelCap x 8 bytes), then the picked blocks; the radix histogram reuses it.
    __shared__ __align__(16) uint32_t sScratch[kRegWarps][256];

    int const warp = threadIdx.x / 32;
    int const lane = threadIdx.x % 32;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif

    int64_t const row = static_cast<int64_t>(blockIdx.x) * kRegWarps + warp;
    if (row >= static_cast<int64_t>(totalQ) * numKvHeads)
    {
        return;
    }
    int const q = static_cast<int>(row / numKvHeads);
    int const head = static_cast<int>(row % numKvHeads);
    int const raw = nValid[q];
    int const len = max(0, min(raw, numBlocks));
    int64_t const localStart = max(static_cast<int64_t>(raw) - localBlocks, static_cast<int64_t>(0));
    float const* src = scores + static_cast<int64_t>(head) * headStride + static_cast<int64_t>(q) * queryStride;
    int32_t* dst = out + static_cast<int64_t>(q) * outQueryStride + static_cast<int64_t>(head) * outHeadStride;
    selRow<kAtomic>(src, len, localStart, initBlocks, dst, sScratch[warp], lane);
}

} // namespace minimaxM31SelectReg
