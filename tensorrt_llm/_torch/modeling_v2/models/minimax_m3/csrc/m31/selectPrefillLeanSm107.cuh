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

// TSEL_LEAN: the keyed register select (selectPrefillKeyedSm107.cuh) with a shorter per-row chain; the same table for
// every row (same forced values, bound, candidates, trim and ties).
//
//   1. on the rungs of up to 7 float4s per lane (rows of up to 896 blocks), the row's float4 loads are issued before
//      its valid count arrives: every float4 that lies inside the launch's numBlocks columns is loaded as a vector
//      (rows 16-byte aligned, which the launcher checks); the count then forces the values past the row (-inf), the
//      init and the local blocks, as the keyed kernel's loads do, and only a float4 that straddles numBlocks
//      (numBlocks % 4 != 0) loads its in-row floats one by one;
//   2. one rung per 128 blocks (1 .. 12 float4s per lane), so a row holds no float4 past the launch's last group;
//   3. the survivors of the trim are written in ascending block order from per-group ballots: within one 128-block
//      group the candidate list is already ascending (lane-major, then component), so a survivor's slot is the
//      survivors of the earlier groups plus those before it in its own group; no 16-wide sort.
// Wider rungs keep the keyed loads (issuing them early spills there) with steps 2 and 3; the widest at 7 CTAs per SM.
// Everything else (lane maxima, the 16th largest lane maximum as the bound, the hit masks and warp prefix sum, the
// worst-first trim with ties to the larger block, the > kKeyedCap and NaN fallbacks) is the keyed body's.

#pragma once

#include "minimax_m3/csrc/m31/selectPrefillKeyedSm107.cuh"

namespace minimaxM31SelectLean
{

namespace sr = minimaxM31SelectReg;
namespace sk = minimaxM31SelectKeyed;

// Widest rung (float4s per lane): rows of up to 12 * 128 = 1536 blocks (sr::kRegMaxBlocks).
constexpr int kLeanMaxVec = 12;

// Widest rung whose loads are issued before the row's count (step 1).
constexpr int kLeanSpecMaxVec = 7;

// float4s per lane for a launch of numBlocks blocks (0: past the register rungs).
__host__ __device__ inline int leanVecFor(int numBlocks)
{
    int const v = (numBlocks + 127) / 128;
    return v >= 1 && v <= kLeanMaxVec ? v : 0;
}

// The keyed body's steps 4 and 5 with the survivors written in ascending block order (see the file comment).
// scratch[0 .. total) holds the candidate blocks in list order (total <= kKeyedCap, every one valid).
template <int kVec>
__device__ __forceinline__ void leanFinish(int total, float const* vals, int64_t localStart, int initBlocks,
    int32_t* __restrict__ dst, uint32_t const* scratch, int lane)
{
    bool alive = lane < total;
    uint32_t blk = 0;
    uint32_t key = 0;
    if (alive)
    {
        blk = scratch[lane];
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
    uint32_t const ltMask = (1u << lane) - 1u;
    int slot;
    if constexpr (kVec == 1)
    {
        slot = __popc(__ballot_sync(sr::kFull, alive) & ltMask);
    }
    else
    {
        int const group = static_cast<int>(blk >> 7);
        slot = 0;
        int base = 0;
#pragma unroll
        for (int g = 0; g < kVec; ++g)
        {
            uint32_t const bg = __ballot_sync(sr::kFull, alive && group == g);
            if (group == g)
            {
                slot = base + __popc(bg & ltMask);
            }
            base += __popc(bg);
        }
    }
    int const nAlive = __popc(__ballot_sync(sr::kFull, alive));
    if (alive)
    {
        dst[slot] = static_cast<int32_t>(blk);
    }
    if (lane >= nAlive && lane < sr::kTopK)
    {
        dst[lane] = -1;
    }
}

// sk::selectRowKeyed, finished by leanFinish (kOrdered) or by the keyed body's 16-wide sort.
template <int kVec, bool kOrdered>
__device__ __forceinline__ void selectRowLean(float4 const (&x)[kVec], float const* vals, int64_t localStart,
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
    float const bf = fmaxf(sk::keyedSixteenthLargest(best, lane), -FLT_MAX);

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
    if (total > sk::kKeyedCap)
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
    if constexpr (kOrdered)
    {
        leanFinish<kVec>(total, vals, localStart, initBlocks, dst, scratch, lane);
    }
    else
    {
        sk::keyedFinish(total, vals, localStart, initBlocks, dst, scratch, lane);
    }
}

// One warp per (query, head) row of row-major scores (the keyed kernel's grid and table). kSpec: the row's loads are
// issued before its count (step 1; rows must be 16-byte aligned, which the launcher checks), else the keyed kernel's
// loads. kOrdered: the output order from per-group ballots (step 3), else the 16-wide sort. kMinCtas caps the
// registers (CTAs per SM).
template <int kVec, bool kSpec, bool kOrdered, int kMinCtas = sk::kKeyedRegMinBlocks>
__global__ void __launch_bounds__(sr::kRegWarps * 32, kMinCtas)
    selectPrefillRowsLeanKernel(float const* __restrict__ scores, int64_t headStride, int64_t queryStride,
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
    float4 x[kVec];
    if constexpr (!kSpec)
    {
        sk::KeyedRow const r = sk::keyedRow(row, scores, headStride, queryStride, nValid, out, outQueryStride,
            outHeadStride, numKvHeads, numBlocks, localBlocks);
        if (r.len == 0)
        {
            if (lane < sr::kTopK)
            {
                r.dst[lane] = -1;
            }
            return;
        }
        sk::regLoadHoisted<kVec>(x, r, initBlocks, lane);
        selectRowLean<kVec, kOrdered>(x, r.src, r.localStart, initBlocks, r.dst, sScratch[warp], lane);
        return;
    }
    else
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
        float const* const src
            = scores + static_cast<int64_t>(head) * headStride + static_cast<int64_t>(q) * queryStride;
        // Every float4 inside the launch's columns, before the row's count is known (step 1).
#pragma unroll
        for (int i = 0; i < kVec; ++i)
        {
            int const b = 4 * (lane + 32 * i);
            x[i] = __ldg(reinterpret_cast<float4 const*>(src + (b + 3 < numBlocks ? b : 0)));
        }
        int const raw = nValid[q];
        int32_t* const dst
            = out + static_cast<int64_t>(q) * outQueryStride + static_cast<int64_t>(head) * outHeadStride;
        int const len = max(0, min(raw, numBlocks));
        if (len == 0)
        {
            if (lane < sr::kTopK)
            {
                dst[lane] = -1;
            }
            return;
        }
        int64_t const localStart = max(static_cast<int64_t>(raw) - localBlocks, static_cast<int64_t>(0));
        int const fastHi = static_cast<int>(min(localStart, static_cast<int64_t>(len)));
#pragma unroll
        for (int i = 0; i < kVec; ++i)
        {
            int const g0 = 128 * i;
            if (g0 >= initBlocks && g0 + 128 <= fastHi)
            {
                continue;
            }
            int const b = 4 * (lane + 32 * i);
            if (b + 3 >= numBlocks && b < len)
            {
                x[i].x = __ldg(src + b);
                x[i].y = b + 1 < len ? __ldg(src + b + 1) : 0.f;
                x[i].z = b + 2 < len ? __ldg(src + b + 2) : 0.f;
                x[i].w = b + 3 < len ? __ldg(src + b + 3) : 0.f;
            }
            x[i] = sr::regForce(x[i], b, len, localStart, initBlocks);
        }
        selectRowLean<kVec, kOrdered>(x, src, localStart, initBlocks, dst, sScratch[warp], lane);
    }
}

} // namespace minimaxM31SelectLean
