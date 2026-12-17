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

// TSEL_KEYED: the register-resident prefill top-16 row select (selectPrefillRegSm107.cuh) with a cheaper candidate
// stage; the same table for every row (same forcing, order and ties as selectRowFromRegs / selRow).
//
// Per row (one warp):
//   1. loads as selectPrefillRowsRegKernel (every load issued before any is used); forcing runs only in the 128-block
//      groups that are not inside [initBlocks, min(localStart, len)) of a 16-byte aligned row;
//   2. each lane's maximum (NaN-propagating; a row with a NaN takes the exact radix path);
//   3. bound = the 16th largest lane maximum (16-wide bitonic sorts of both halves, one compare-exchange across them,
//      a warp min of the upper 16 lanes), floored at -FLT_MAX: the same value as selectRowFromRegs';
//   4. each lane's values >= bound as a bit mask, a warp prefix sum of the counts, and the candidate blocks written to
//      shared memory at those offsets (no shared atomics, no per-position votes); more than kKeyedCap candidates take
//      selectRowFromRegs;
//   5. one candidate per lane: its key from the row's forced value, the worst ones (largest key, ties: larger block)
//      dropped by warp max reductions until 16 remain, the survivors written in ascending block order (16-wide sort).
// Rows past the register rungs (selectPrefillRowsStreamKeyedKernel): selRow's two passes over 1024-block chunks, with
// steps 3-5 (per-chunk masks and scans, chunks with no candidate skip the scan); more than kKeyedCap -> selRow.

#pragma once

#include "minimax_m3/csrc/m31/selectPrefillRegSm107.cuh"

namespace minimaxM31SelectKeyed
{

namespace sr = minimaxM31SelectReg;

// Candidates the keyed body ranks one per lane; more take the TSEL_REG2 body.
constexpr int kKeyedCap = 32;
// Register caps (__launch_bounds__ minimum CTAs per SM of kRegWarps warps): the register kernels at 64 registers (a
// full SM of warps), the streaming kernel at 64 for rows of at most kKeyedStreamTightBlocks blocks and 80 above (its
// spills grow with the row).
constexpr int kKeyedRegMinBlocks = 8;
constexpr int kKeyedStreamTightBlocks = 4096;

// Order-preserving map of a non-NaN float onto int32 (its own inverse).
__device__ __forceinline__ int keyedOrderedInt(float v)
{
    int const b = __float_as_int(v);
    return b ^ ((b >> 31) & 0x7FFFFFFF);
}

__device__ __forceinline__ float keyedFromOrderedInt(int r)
{
    return __int_as_float(r ^ ((r >> 31) & 0x7FFFFFFF));
}

// The 16th largest of the 32 lanes' v (no NaN).
__device__ __forceinline__ float keyedSixteenthLargest(float v, int lane)
{
#pragma unroll
    for (int size = 2; size <= 16; size *= 2)
    {
#pragma unroll
        for (int stride = size / 2; stride > 0; stride /= 2)
        {
            float const pv = __shfl_xor_sync(sr::kFull, v, stride);
            bool const keepMin = ((lane & size) == 0) == ((lane & stride) == 0);
            // No NaN reaches here; fminf / fmaxf may keep either zero of a +-0 pair, which no later compare tells
            // apart.
            v = keepMin ? fminf(pv, v) : fmaxf(pv, v);
        }
    }
    // Lanes 0 .. 15 now hold their half ascending, lanes 16 .. 31 theirs descending: the larger of each pair
    // (l, l + 16) is one of the 16 largest, and the smallest of those is the 16th largest.
    float const pv = __shfl_xor_sync(sr::kFull, v, 16);
    float const hi = fmaxf(pv, v);
    return keyedFromOrderedInt(__reduce_min_sync(sr::kFull, lane >= 16 ? keyedOrderedInt(hi) : 0x7FFFFFFF));
}

// Ascending bitonic sort of lanes 0 .. 15 (lanes 16 .. 31 sort their own half).
__device__ __forceinline__ uint32_t keyedSort16Asc(uint32_t v, int lane)
{
#pragma unroll
    for (int size = 2; size <= 16; size *= 2)
    {
#pragma unroll
        for (int stride = size / 2; stride > 0; stride /= 2)
        {
            uint32_t const pv = __shfl_xor_sync(sr::kFull, v, stride);
            bool const keepMin = ((lane & size) == 0) == ((lane & stride) == 0);
            v = keepMin ? (pv < v ? pv : v) : (pv > v ? pv : v);
        }
    }
    return v;
}

// Steps 4 and 5 of the keyed body: scratch[0 .. total) holds the candidate blocks (total <= kKeyedCap; every one
// valid, i.e. its forced value is not -inf or NaN); vals: the row's raw values.
__device__ __forceinline__ void keyedFinish(int total, float const* vals, int64_t localStart, int initBlocks,
    int32_t* __restrict__ dst, uint32_t* scratch, int lane)
{
    uint32_t const* list = scratch;
    bool alive = lane < total;
    uint32_t blk = 0;
    uint32_t key = 0;
    if (alive)
    {
        blk = list[lane];
        float v = vals[blk];
        if (static_cast<int>(blk) < initBlocks)
        {
            v = sr::kInitScore;
        }
        if (static_cast<int64_t>(blk) >= localStart)
        {
            v = sr::kLocalScore;
        }
        key = sr::regOrderedKey(v);
    }
    for (int left = total; left > sr::kTopK; --left)
    {
        uint32_t const worstKey = __reduce_max_sync(sr::kFull, alive ? key : 0u);
        bool const atWorst = alive && key == worstKey;
        uint32_t const worstBlk = __reduce_max_sync(sr::kFull, atWorst ? blk + 1u : 0u);
        alive = alive && !(atWorst && blk + 1u == worstBlk);
    }
    uint32_t const am = __ballot_sync(sr::kFull, alive);
    int const nAlive = __popc(am);
    uint32_t* picked = scratch + 64;
    if (alive)
    {
        picked[__popc(am & ((1u << lane) - 1u))] = blk;
    }
    __syncwarp();
    uint32_t const s = keyedSort16Asc(lane < nAlive ? picked[lane & 15] : 0xFFFFFFFFu, lane);
    if (lane < sr::kTopK)
    {
        dst[lane] = s == 0xFFFFFFFFu ? -1 : static_cast<int32_t>(s);
    }
}

// One row (see the file comment). x: the forced values (lane l holds blocks 4 (l + 32 i) .. + 3); vals: the row's raw
// values, read for the candidates' keys; scratch: this warp's 256 shared words.
template <int kVec>
__device__ __forceinline__ void selectRowKeyed(float4 const (&x)[kVec], float const* vals, int64_t localStart,
    int initBlocks, int32_t* __restrict__ dst, uint32_t* scratch, int lane)
{
    static_assert(kVec <= 16, "the hit masks hold 64 positions per lane");
    float best = __int_as_float(0xff800000);
#pragma unroll
    for (int i = 0; i < kVec; ++i)
    {
        best = sr::regMaxNan(best, sr::regMaxNan(sr::regMaxNan(x[i].x, x[i].y), sr::regMaxNan(x[i].z, x[i].w)));
    }
    if (__any_sync(sr::kFull, best != best))
    {
        sr::selectRowRadix<kVec>(x, dst, scratch, lane);
        return;
    }
    float const bf = fmaxf(keyedSixteenthLargest(best, lane), -FLT_MAX);

    uint32_t lo = 0;
    uint32_t hi = 0;
#pragma unroll
    for (int i = 0; i < kVec; ++i)
    {
        uint32_t const m
            = (x[i].x >= bf ? 1u : 0u) | (x[i].y >= bf ? 2u : 0u) | (x[i].z >= bf ? 4u : 0u) | (x[i].w >= bf ? 8u : 0u);
        if (i < 8)
        {
            lo |= m << (4 * i);
        }
        else
        {
            hi |= m << (4 * (i - 8));
        }
    }
    int const cnt = __popc(lo) + __popc(hi);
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
    if (total > kKeyedCap)
    {
        sr::selectRowFromRegs<kVec, true>(x, dst, scratch, lane);
        return;
    }
    uint32_t* list = scratch;
    int slot = incl - cnt;
    while ((lo | hi) != 0u)
    {
        int const p = lo != 0u ? __ffs(lo) - 1 : 32 + __ffs(hi) - 1;
        if (lo != 0u)
        {
            lo &= lo - 1u;
        }
        else
        {
            hi &= hi - 1u;
        }
        list[slot++] = static_cast<uint32_t>(4 * lane + 128 * (p >> 2) + (p & 3));
    }
    __syncwarp();
    keyedFinish(total, vals, localStart, initBlocks, dst, scratch, lane);
}

struct KeyedRow
{
    float const* src;
    int32_t* dst;
    int len;
    int64_t localStart;
};

__device__ __forceinline__ KeyedRow keyedRow(int64_t row, float const* __restrict__ scores, int64_t headStride,
    int64_t queryStride, int32_t const* __restrict__ nValid, int32_t* __restrict__ out, int64_t outQueryStride,
    int64_t outHeadStride, int numKvHeads, int numBlocks, int localBlocks)
{
    int q;
    int head;
    if ((numKvHeads & (numKvHeads - 1)) == 0)
    {
        int const sh = __ffs(numKvHeads) - 1;
        q = static_cast<int>(row >> sh);
        head = static_cast<int>(row & (numKvHeads - 1));
    }
    else
    {
        q = static_cast<int>(row / numKvHeads);
        head = static_cast<int>(row % numKvHeads);
    }
    int const raw = nValid[q];
    KeyedRow r;
    r.len = max(0, min(raw, numBlocks));
    r.localStart = max(static_cast<int64_t>(raw) - localBlocks, static_cast<int64_t>(0));
    r.src = scores + static_cast<int64_t>(head) * headStride + static_cast<int64_t>(q) * queryStride;
    r.dst = out + static_cast<int64_t>(q) * outQueryStride + static_cast<int64_t>(head) * outHeadStride;
    return r;
}

// selectPrefillRowsRegKernel's loads (all issued before any is used), then forcing only in the 128-block groups
// that are not inside [initBlocks, min(localStart, len)) of a 16-byte aligned row (a warp-uniform test per group);
// the scalar loads of the float4 that crosses len happen in those groups only. Same values as that kernel's.
template <int kVec>
__device__ __forceinline__ void regLoadHoisted(float4 (&x)[kVec], KeyedRow const& r, int initBlocks, int lane)
{
    bool const vec = (reinterpret_cast<uintptr_t>(r.src) & 15) == 0 && r.len >= 4;
    int const fastHi = vec ? static_cast<int>(min(r.localStart, static_cast<int64_t>(r.len))) : 0;
    if (vec)
    {
#pragma unroll
        for (int i = 0; i < kVec; ++i)
        {
            int const b = 4 * (lane + 32 * i);
            x[i] = __ldg(reinterpret_cast<float4 const*>(r.src + (b + 3 < r.len ? b : 0)));
        }
    }
#pragma unroll
    for (int i = 0; i < kVec; ++i)
    {
        int const g0 = 128 * i;
        if (g0 >= initBlocks && g0 + 128 <= fastHi)
        {
            continue;
        }
        int const b = 4 * (lane + 32 * i);
        if (!(vec && b + 3 < r.len) && b < r.len)
        {
            x[i].x = __ldg(r.src + b);
            x[i].y = b + 1 < r.len ? __ldg(r.src + b + 1) : 0.f;
            x[i].z = b + 2 < r.len ? __ldg(r.src + b + 2) : 0.f;
            x[i].w = b + 3 < r.len ? __ldg(r.src + b + 3) : 0.f;
        }
        x[i] = sr::regForce(x[i], b, r.len, r.localStart, initBlocks);
    }
}

// One warp per (query, head) row of row-major scores (selectPrefillRowsRegKernel's grid and table) with the keyed body.
template <int kVec>
__global__ void __launch_bounds__(sr::kRegWarps * 32, kKeyedRegMinBlocks)
    selectPrefillRowsRegKeyedKernel(float const* __restrict__ scores, int64_t headStride, int64_t queryStride,
        int32_t const* __restrict__ nValid, int32_t* __restrict__ out, int64_t outQueryStride, int64_t outHeadStride,
        int numKvHeads, int numBlocks, int totalQ, int initBlocks, int localBlocks)
{
    __shared__ __align__(16) uint32_t sScratch[sr::kRegWarps][256];
    int const warp = threadIdx.x / 32;
    int const lane = threadIdx.x % 32;
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    int64_t const row = static_cast<int64_t>(blockIdx.x) * sr::kRegWarps + warp;
    if (row >= static_cast<int64_t>(totalQ) * numKvHeads)
    {
        return;
    }
    KeyedRow const r = keyedRow(row, scores, headStride, queryStride, nValid, out, outQueryStride, outHeadStride,
        numKvHeads, numBlocks, localBlocks);
    if (r.len == 0)
    {
        if (lane < sr::kTopK)
        {
            r.dst[lane] = -1;
        }
        return;
    }
    float4 x[kVec];
    regLoadHoisted<kVec>(x, r, initBlocks, lane);
    selectRowKeyed<kVec>(x, r.src, r.localStart, initBlocks, r.dst, sScratch[warp], lane);
}

// The keyed body for rows past the register rungs (selRow's two passes over 1024-block chunks): pass 1 the lane
// maximum, pass 2 per-chunk hit masks and warp prefix sums appending the candidate blocks (chunks with no hit skip the
// scan); more than kKeyedCap candidates take selRow, a NaN its radix path.
__device__ __forceinline__ void selRowKeyed(float const* __restrict__ src, int len, int64_t localStart, int initBlocks,
    int32_t* __restrict__ dst, uint32_t* scratch, int lane)
{
    if (len == 0)
    {
        if (lane < sr::kTopK)
        {
            dst[lane] = -1;
        }
        return;
    }
    bool const vec = (reinterpret_cast<uintptr_t>(src) & 15) == 0 && len >= 4;
    int const nChunks = (len + 128 * sr::kSelChunk - 1) / (128 * sr::kSelChunk);
    int const fastEnd = vec && initBlocks == 0 ? static_cast<int>(min(localStart, static_cast<int64_t>(len))) : 0;
    float4 x[sr::kSelChunk];
    float best = __int_as_float(0xff800000);
    for (int ch = 0; ch < nChunks; ++ch)
    {
        sr::selLoadChunk2(x, src, vec, ch, len, localStart, initBlocks, fastEnd, lane);
#pragma unroll
        for (int i = 0; i < sr::kSelChunk; ++i)
        {
            best = sr::regMaxNan(best, sr::regMaxNan(sr::regMaxNan(x[i].x, x[i].y), sr::regMaxNan(x[i].z, x[i].w)));
        }
    }
    if (__any_sync(sr::kFull, best != best))
    {
        sr::selRowRadix(src, vec, len, localStart, initBlocks, dst, scratch, lane);
        return;
    }
    float const bf = fmaxf(keyedSixteenthLargest(best, lane), -FLT_MAX);
    uint32_t* list = scratch;
    int base = 0;
    bool over = false;
    for (int ch = 0; ch < nChunks; ++ch)
    {
        sr::selLoadChunk2(x, src, vec, ch, len, localStart, initBlocks, fastEnd, lane);
        uint32_t m = 0;
#pragma unroll
        for (int i = 0; i < sr::kSelChunk; ++i)
        {
            m |= ((x[i].x >= bf ? 1u : 0u) | (x[i].y >= bf ? 2u : 0u) | (x[i].z >= bf ? 4u : 0u)
                     | (x[i].w >= bf ? 8u : 0u))
                << (4 * i);
        }
        if (!__any_sync(sr::kFull, m != 0u))
        {
            continue;
        }
        int const cnt = __popc(m);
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
        int const tot = __shfl_sync(sr::kFull, incl, 31);
        if (base + tot > kKeyedCap)
        {
            over = true;
            break;
        }
        int slot = base + incl - cnt;
        while (m != 0u)
        {
            int const p = __ffs(m) - 1;
            m &= m - 1u;
            list[slot++] = static_cast<uint32_t>(4 * (lane + 32 * (sr::kSelChunk * ch + (p >> 2))) + (p & 3));
        }
        base += tot;
    }
    __syncwarp();
    if (over)
    {
        sr::selRow<true>(src, len, localStart, initBlocks, dst, scratch, lane);
        return;
    }
    keyedFinish(base, src, localStart, initBlocks, dst, scratch, lane);
}

// selectPrefillRowsStreamKernel's grid and table with the keyed streaming body; kMinBlocks caps the registers.
template <int kMinBlocks>
__global__ void __launch_bounds__(sr::kRegWarps * 32, kMinBlocks)
    selectPrefillRowsStreamKeyedKernel(float const* __restrict__ scores, int64_t headStride, int64_t queryStride,
        int32_t const* __restrict__ nValid, int32_t* __restrict__ out, int64_t outQueryStride, int64_t outHeadStride,
        int numKvHeads, int numBlocks, int totalQ, int initBlocks, int localBlocks)
{
    __shared__ __align__(16) uint32_t sScratch[sr::kRegWarps][256];
    int const warp = threadIdx.x / 32;
    int const lane = threadIdx.x % 32;
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    int64_t const row = static_cast<int64_t>(blockIdx.x) * sr::kRegWarps + warp;
    if (row >= static_cast<int64_t>(totalQ) * numKvHeads)
    {
        return;
    }
    KeyedRow const r = keyedRow(row, scores, headStride, queryStride, nValid, out, outQueryStride, outHeadStride,
        numKvHeads, numBlocks, localBlocks);
    selRowKeyed(r.src, r.len, r.localStart, initBlocks, r.dst, sScratch[warp], lane);
}

} // namespace minimaxM31SelectKeyed
