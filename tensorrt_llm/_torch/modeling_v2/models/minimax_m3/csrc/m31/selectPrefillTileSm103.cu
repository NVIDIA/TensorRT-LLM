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

// MiniMax-M3.1 GB300 (sm_103) target-local copy of the #20629 prefill tile select
// (cpp/tensorrt_llm/kernels/minimaxM3/selectPrefillTile.*); namespace and op name are M3.1's.

// Prefill top-16 block select over head-major scores [num_kv_heads, num_blocks, total_q] with unit query stride.
//
// One CTA per (KV head, 8 consecutive queries). The 8 queries of one block are one 32-byte sector, so the CTA reads
// each sector it needs exactly once, as two 16-byte loads. The tile's rows are staged in shared memory as ordered keys
// of the forced scores. A long tile's key rows fill most of shared memory, so one CTA runs per SM; its loads then come
// from extra staging warps (kWideThreads from kWideMinBlocks blocks), which exit before the selection. Each of the
// first 8 warps then selects one row:
//   - the 32 lane-stride group minima are sorted in the warp and the 16th of them bounds the row's 16th smallest key,
//     so every key at or below that bound is a candidate; the candidates (compacted in ascending block order) are
//     ranked exactly by (key, block);
//   - a row with more than kMaxCand candidates (heavy ties) falls back to an exact 4 x 8-bit radix select.
// Ordering is the descending ordered key of the float bits used by minimax_m3_select_blocks, ties to the smaller
// block, so the result is the same top-16 set.
//
// On sm_107, tiles of at most kNarrowMaxBlocks blocks take selectPrefillNarrowKernel instead (same table, 8 lanes per
// row; see its comment). On sm_107 the row-major launch takes the warp-per-row selects of selectPrefillLeanSm107.cuh /
// selectPrefillKeyedSm107.cuh instead of both (same table).
//
// Row-major scores (DEP2CTX_TSEL_ROWS, invokeMinimaxM3SelectPrefillTileRows): element (head, block, query) at
// scores[head * headStride + block + query * queryStride], the layout the Q8KV8 prefill scorer writes ([T * H, pitch],
// row token * H + head) seen through a zero-copy view. Only the staging changes: the warps of tile row r load that
// row's blocks four at a time. After the staging barrier the shared memory the select reads (the keys of every block
// below the tile's longest row and the 32 stride-class minima per row) is the same as the head-major staging leaves,
// so the select phase, and the table, are the same bit for bit; see the kRowMajor branch.

#include "minimax_m3/csrc/m31/selectPrefillGkeySm107.cuh"
#include "minimax_m3/csrc/m31/selectPrefillKeyedSm107.cuh"
#include "minimax_m3/csrc/m31/selectPrefillLeanSm107.cuh"
#include "minimax_m3/csrc/m31/selectPrefillRegSm107.cuh"
#include "minimax_m3/csrc/m31/selectPrefillTileSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/common/logger.h"

#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include <mutex>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels::minimaxM31Sm103
{

namespace
{
constexpr int kTopK = 16;
constexpr int kTileQ = 8;
constexpr int kThreads = kTileQ * 32;
// From this many blocks on, the tile is staged by kWideThreads threads with kWideUnroll blocks in flight each.
constexpr int kWideMinBlocks = 2600;
constexpr int kWideThreads = 1024;
constexpr int kWideUnroll = 4;
constexpr uint32_t kFull = 0xFFFFFFFFu;
constexpr float kInitScore = 1.0e30f;
constexpr float kLocalScore = 1.0e29f;
// Keys >= kNegInfKey (-inf and every negative NaN, which orders below -inf) are invalid picks -> -1, as in
// minimax_m3_select_blocks.
constexpr uint32_t kNegInfKey = 0xFF800000u;
// Per-warp scratch: the radix histogram (256 bins) or the candidate list (keys then blocks).
constexpr int kMaxCand = 256;
constexpr int kWarpScratch = 2 * kMaxCand;
// Blocks each thread has in flight while staging a narrow tile.
constexpr int kStageUnroll = 8;

__device__ __forceinline__ uint32_t orderedKey(float x)
{
    uint32_t const bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? bits : (~bits & 0x7fffffffu);
}

// Row pitch in keys: >= num_blocks and == 4 (mod 32), so the staging writes of
// 8 rows x 4 consecutive blocks per warp hit 32 distinct banks.
__host__ __device__ __forceinline__ int rowPitch(int numBlocks)
{
    int p = (numBlocks + 31) / 32 * 32 + 4;
    return p;
}

// kNt staging threads with kUnroll blocks in flight each; warps 0 .. kTileQ - 1 select. kIlp builds each row's 32
// stride-class minima while staging (a staging thread only ever sees one class) and issues the candidate scan's
// shared-memory loads four at a time; the minima, the bound and every decision are the same as the scalar scans'.
// kRowMajor: the scores' blocks are contiguous per (head, query) row (blockStride 1, queryStride between rows); the
// head-major instantiations read blockStride and assume unit query stride (queryStride unused).
template <int kNt, int kUnroll, bool kIlp, bool kRowMajor>
__global__ void __launch_bounds__(kNt) selectPrefillTileKernel(float const* __restrict__ scores, int64_t headStride,
    int64_t blockStride, int64_t queryStride, int32_t const* __restrict__ nValid, int32_t* __restrict__ out,
    int64_t outQueryStride, int64_t outHeadStride, int numBlocks, int totalQ, int initBlocks, int localBlocks)
{
    // 16-byte aligned: the row-major staging stores four keys at a time (rowPitch keeps every row 16-byte aligned).
    extern __shared__ __align__(16) uint32_t smem[];
    __shared__ uint32_t sClassMin[kTileQ * 32]; // [row][b % 32] (kIlp)
    int const pitch = rowPitch(numBlocks);
    uint32_t* keys = smem;                      // [kTileQ][pitch]
    uint32_t* hist = smem + kTileQ * pitch;     // [kTileQ][kWarpScratch]

    int const head = blockIdx.y;
    int const q0 = blockIdx.x * kTileQ;
    int const tid = threadIdx.x;
    int const warp = tid / 32;
    int const lane = tid % 32;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif

    // ---- stage: thread loads queries 4 * jh .. 4 * jh + 3 of block b = tid / 2 + (kNt / 2) * i as one float4 ----
    if constexpr (!kRowMajor)
    {
        int const jh = tid % 2;
        int rowEnd[4];
        int64_t localStart[4];
        int tileEnd = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c)
        {
            int const q = q0 + 4 * jh + c;
            rowEnd[c] = 0;
            localStart[c] = 0;
            if (q < totalQ)
            {
                int const raw = nValid[q];
                rowEnd[c] = max(0, min(raw, numBlocks));
                localStart[c] = max(static_cast<int64_t>(raw) - localBlocks, static_cast<int64_t>(0));
            }
            tileEnd = max(tileEnd, rowEnd[c]);
        }
        tileEnd = max(tileEnd, __shfl_xor_sync(kFull, tileEnd, 1));
        if constexpr (kIlp)
        {
            if (tid < kTileQ * 32)
            {
                sClassMin[tid] = 0xFFFFFFFFu;
            }
        }
        __shared__ int sTileEnd[kNt / 32];
        if (lane == 0)
        {
            sTileEnd[warp] = tileEnd;
        }
        __syncthreads();
        tileEnd = 0;
#pragma unroll
        for (int w = 0; w < kNt / 32; ++w)
        {
            tileEnd = max(tileEnd, sTileEnd[w]);
        }
        // Two threads read a tile's 8 queries of one block, one aligned 32-byte sector, when the base and the
        // strides keep 16-byte alignment; otherwise, and for a partial last tile, they read one float at a time.
        bool const fullVec = (reinterpret_cast<uintptr_t>(scores) & 15) == 0 && ((headStride | blockStride) & 3) == 0
            && (q0 + 4 * jh + 3) < totalQ;
        float const* base = scores + static_cast<int64_t>(head) * headStride + q0 + 4 * jh;
        constexpr int kBlocksPerIter = kNt / 2;
        static_assert(kBlocksPerIter % 32 == 0, "a staging thread stays in one stride class b % 32");
        uint32_t classMin[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        for (int b0 = tid / 2; b0 < tileEnd; b0 += kBlocksPerIter * kUnroll)
        {
            float4 v[kUnroll];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u)
            {
                int const b = b0 + u * kBlocksPerIter;
                float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b < tileEnd)
                {
                    float const* p = base + static_cast<int64_t>(b) * blockStride;
                    if (fullVec)
                    {
                        x = __ldg(reinterpret_cast<float4 const*>(p));
                    }
                    else
                    {
                        x.x = b < rowEnd[0] ? __ldg(p) : 0.f;
                        x.y = b < rowEnd[1] ? __ldg(p + 1) : 0.f;
                        x.z = b < rowEnd[2] ? __ldg(p + 2) : 0.f;
                        x.w = b < rowEnd[3] ? __ldg(p + 3) : 0.f;
                    }
                }
                v[u] = x;
            }
#pragma unroll
            for (int u = 0; u < kUnroll; ++u)
            {
                int const b = b0 + u * kBlocksPerIter;
                if (b < tileEnd)
                {
                    float const vals[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        uint32_t key = kNegInfKey;
                        if (b < rowEnd[c])
                        {
                            float s = vals[c];
                            if (b < initBlocks)
                            {
                                s = kInitScore;
                            }
                            if (b >= localStart[c])
                            {
                                s = kLocalScore;
                            }
                            key = orderedKey(s);
                            if constexpr (kIlp)
                            {
                                classMin[c] = min(classMin[c], key);
                            }
                        }
                        keys[(4 * jh + c) * pitch + b] = key;
                    }
                }
            }
        }
        if constexpr (kIlp)
        {
            int const cls = (tid / 2) % 32;
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                if (classMin[c] != 0xFFFFFFFFu)
                {
                    atomicMin(&sClassMin[(4 * jh + c) * 32 + cls], classMin[c]);
                }
            }
        }
    }
    else
    {
        // ---- stage (row-major): the kWarpsPerRow warps of tile row r = warp % kTileQ load blocks 4 v .. 4 v + 3 of
        // that row as one float4, v = sub * 32 + lane + kVecPerIter * i ----
        //
        // Same shared memory as the head-major staging above, cell for cell (the select reads nothing else):
        //   - tileEnd is the same maximum of the 8 rows' clamped counts (each thread takes it from nValid itself);
        //   - for every row r and block b < tileEnd the key is kNegInfKey when b >= rowEnd[r], else the ordered key of
        //     the forced score (init, then local, from the unclamped count), by the same expressions; blocks at or
        //     past tileEnd are written by neither staging and read by no select loop (all bounded by len <= tileEnd);
        //   - a thread's vectors satisfy v = lane (mod 32), so its block 4 v + c has stride class
        //     (4 v + c) % 32 = 4 (lane % 8) + c, fixed per thread: sClassMin[r][cls] is the atomicMin (order-free on
        //     uint32) over the same key set {b < rowEnd[r], b % 32 = cls}.
        // Loads stop at rowEnd: a row's cells past its count are never read (the head-major vector load may read them).
        constexpr int kWarpsPerRow = kNt / 32 / kTileQ;
        static_assert(kWarpsPerRow >= 1 && kNt % (32 * kTileQ) == 0, "whole warps per tile row");
        constexpr int kVecPerIter = kWarpsPerRow * 32;
        int const r = warp % kTileQ;
        int const sub = warp / kTileQ;
        int rowEnd = 0;
        int64_t localStart = 0;
        int tileEnd = 0;
#pragma unroll
        for (int c = 0; c < kTileQ; ++c)
        {
            int const qc = q0 + c;
            if (qc < totalQ)
            {
                int const raw = nValid[qc];
                int const end = max(0, min(raw, numBlocks));
                tileEnd = max(tileEnd, end);
                if (c == r)
                {
                    rowEnd = end;
                    localStart = max(static_cast<int64_t>(raw) - localBlocks, static_cast<int64_t>(0));
                }
            }
        }
        if constexpr (kIlp)
        {
            if (tid < kTileQ * 32)
            {
                sClassMin[tid] = 0xFFFFFFFFu;
            }
            __syncthreads(); // every minimum is initialized before the first atomicMin below
        }
        // A row past totalQ has rowEnd 0 and loads nothing (its pointer is clamped to a real row all the same).
        float const* row = scores + static_cast<int64_t>(head) * headStride
            + static_cast<int64_t>(min(q0 + r, totalQ - 1)) * queryStride;
        bool const vec = (reinterpret_cast<uintptr_t>(row) & 15) == 0;
        uint32_t* keyRow = keys + r * pitch; // pitch == 4 (mod 32): every key row starts 16-byte aligned
        uint32_t classMin[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        int const nVec = (tileEnd + 3) / 4;
        for (int v0 = sub * 32 + lane; v0 < nVec; v0 += kVecPerIter * kUnroll)
        {
            float4 x[kUnroll];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u)
            {
                int const b = 4 * (v0 + u * kVecPerIter);
                float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b < rowEnd)
                {
                    if (vec && b + 3 < rowEnd)
                    {
                        y = __ldg(reinterpret_cast<float4 const*>(row + b));
                    }
                    else
                    {
                        y.x = __ldg(row + b);
                        y.y = b + 1 < rowEnd ? __ldg(row + b + 1) : 0.f;
                        y.z = b + 2 < rowEnd ? __ldg(row + b + 2) : 0.f;
                        y.w = b + 3 < rowEnd ? __ldg(row + b + 3) : 0.f;
                    }
                }
                x[u] = y;
            }
#pragma unroll
            for (int u = 0; u < kUnroll; ++u)
            {
                int const b = 4 * (v0 + u * kVecPerIter);
                if (b < tileEnd)
                {
                    float const vals[4] = {x[u].x, x[u].y, x[u].z, x[u].w};
                    uint32_t k[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        int const bc = b + c;
                        uint32_t key = kNegInfKey;
                        if (bc < rowEnd)
                        {
                            float s = vals[c];
                            if (bc < initBlocks)
                            {
                                s = kInitScore;
                            }
                            if (bc >= localStart)
                            {
                                s = kLocalScore;
                            }
                            key = orderedKey(s);
                            if constexpr (kIlp)
                            {
                                classMin[c] = min(classMin[c], key);
                            }
                        }
                        k[c] = key;
                    }
                    if (b + 3 < tileEnd)
                    {
                        *reinterpret_cast<uint4*>(keyRow + b) = make_uint4(k[0], k[1], k[2], k[3]);
                    }
                    else
                    {
#pragma unroll
                        for (int c = 0; c < 4; ++c)
                        {
                            if (b + c < tileEnd)
                            {
                                keyRow[b + c] = k[c];
                            }
                        }
                    }
                }
            }
        }
        if constexpr (kIlp)
        {
            int const cls = 4 * (lane % 8);
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                if (classMin[c] != 0xFFFFFFFFu)
                {
                    atomicMin(&sClassMin[r * 32 + cls + c], classMin[c]);
                }
            }
        }
    }
    __syncthreads();
    if (warp >= kTileQ)
    {
        return;
    }

    // ---- select: warp w owns query q0 + w ----
    int const q = q0 + warp;
    if (q >= totalQ)
    {
        return;
    }
    int const raw = nValid[q];
    int const len = max(0, min(raw, numBlocks));
    uint32_t const* row = keys + warp * pitch;
    uint32_t* h = hist + warp * kWarpScratch;
    int32_t* dst = out + static_cast<int64_t>(q) * outQueryStride + static_cast<int64_t>(head) * outHeadStride;

    // Threshold key K and how many keys equal to K to take (tieTake). Keys < K are all in.
    if (len > kTopK)
    {
        // Fast path. Group g = lanes' stride classes b % 32: each lane's best (smallest) key.
        // T = the 16th smallest of the 32 group bests, so at least 16 keys are <= T and the
        // row's 16th smallest key is <= T: every top-16 key (and every key tied with one) is a
        // candidate. Candidates are compacted in ascending block order and ranked exactly.
        uint32_t best = 0xFFFFFFFFu;
        bool const any = lane < len;
        if constexpr (kIlp)
        {
            best = sClassMin[warp * 32 + lane];
        }
        else
        {
            for (int b = lane; b < len; b += 32)
            {
                best = min(best, row[b]);
            }
        }
        // Ascending bitonic sort of the 32 group bests; empty groups sort last.
        uint32_t v = any ? best : 0xFFFFFFFFu;
        bool vEmpty = !any;
#pragma unroll
        for (int size = 2; size <= 32; size *= 2)
        {
#pragma unroll
            for (int stride = size / 2; stride > 0; stride /= 2)
            {
                uint32_t const pv = __shfl_xor_sync(kFull, v, stride);
                bool const pe = __shfl_xor_sync(kFull, vEmpty, stride);
                bool const up = ((lane & size) == 0) == ((lane & stride) == 0);
                // order: (empty, value); smaller first when 'up'
                bool const pLess = (!pe && vEmpty) || (pe == vEmpty && pv < v);
                bool const pGreater = (pe && !vEmpty) || (pe == vEmpty && pv > v);
                if ((up && pLess) || (!up && pGreater))
                {
                    v = pv;
                    vEmpty = pe;
                }
            }
        }
        uint32_t const bound = __shfl_sync(kFull, v, kTopK - 1);
        uint32_t* candKey = h;
        uint32_t* candBlk = h + kMaxCand;
        int nCand = 0;
        int cb0 = 0;
        if constexpr (kIlp)
        {
            for (; cb0 + 128 <= len; cb0 += 128)
            {
                uint32_t k[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    k[j] = row[cb0 + 32 * j + lane];
                }
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    bool const c = k[j] <= bound;
                    uint32_t const m = __ballot_sync(kFull, c);
                    int const slot = nCand + __popc(m & ((1u << lane) - 1u));
                    if (c && slot < kMaxCand)
                    {
                        candKey[slot] = k[j];
                        candBlk[slot] = static_cast<uint32_t>(cb0 + 32 * j + lane);
                    }
                    nCand += __popc(m);
                }
            }
        }
        for (int b0 = cb0; b0 < len; b0 += 32)
        {
            int const b = b0 + lane;
            bool const c = b < len && row[b] <= bound;
            uint32_t const m = __ballot_sync(kFull, c);
            int const slot = nCand + __popc(m & ((1u << lane) - 1u));
            if (c && slot < kMaxCand)
            {
                candKey[slot] = row[b];
                candBlk[slot] = static_cast<uint32_t>(b);
            }
            nCand += __popc(m);
        }
        __syncwarp();
        if (nCand <= kMaxCand)
        {
            // Exact rank by (key, block); candidates are already in ascending block order, so a
            // second ballot compaction of the rank < 16 ones writes the output ascending.
            int written = 0;
            for (int i0 = 0; i0 < nCand; i0 += 32)
            {
                int const i = i0 + lane;
                bool sel = false;
                uint32_t k = 0xFFFFFFFFu;
                uint32_t blk = 0;
                if (i < nCand)
                {
                    k = candKey[i];
                    blk = candBlk[i];
                    int rank = 0;
                    for (int jdx = 0; jdx < nCand; ++jdx)
                    {
                        uint32_t const kj = candKey[jdx];
                        rank += (kj < k) || (kj == k && jdx < i);
                    }
                    sel = rank < kTopK;
                }
                uint32_t const m = __ballot_sync(kFull, sel && k < kNegInfKey);
                int const slot = written + __popc(m & ((1u << lane) - 1u));
                if (sel && k < kNegInfKey)
                {
                    dst[slot] = static_cast<int32_t>(blk);
                }
                written += __popc(m);
            }
            for (int r = written + lane; r < kTopK; r += 32)
            {
                dst[r] = -1;
            }
            return;
        }
        __syncwarp();
    }

    uint32_t thresh = 0xFFFFFFFFu;
    int tieTake = kTopK;
    if (len > kTopK)
    {
        uint32_t prefix = 0;
        int remaining = kTopK; // rank (1-based) of the wanted key among keys matching prefix
#pragma unroll 1
        for (int pass = 0; pass < 4; ++pass)
        {
            int const shift = 24 - 8 * pass;
            uint32_t const hiMask = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int i = lane; i < 256; i += 32)
            {
                h[i] = 0;
            }
            __syncwarp();
            for (int b0 = 0; b0 < len; b0 += 32)
            {
                int const b = b0 + lane;
                bool const active = b < len;
                uint32_t const k = active ? row[b] : 0u;
                bool const match = active && ((k & hiMask) == prefix);
                uint32_t const digit = (k >> shift) & 0xFFu;
                uint32_t const m = __ballot_sync(kFull, match);
                if (match)
                {
                    uint32_t const peers = __match_any_sync(m, digit);
                    if ((__ffs(peers) - 1) == lane)
                    {
                        atomicAdd(&h[digit], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncwarp();
            // Find the digit holding the remaining-th smallest key: each lane owns 8 bins.
            uint32_t c[8];
            uint32_t local = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                c[i] = h[lane * 8 + i];
                local += c[i];
            }
            uint32_t incl = local;
#pragma unroll
            for (int o = 1; o < 32; o *= 2)
            {
                uint32_t const v = __shfl_up_sync(kFull, incl, o);
                if (lane >= o)
                {
                    incl += v;
                }
            }
            uint32_t const excl = incl - local;
            bool const mine = excl < static_cast<uint32_t>(remaining) && incl >= static_cast<uint32_t>(remaining);
            uint32_t const owner = __ballot_sync(kFull, mine);
            int const ownerLane = __ffs(owner) - 1;
            int digitSel = 0;
            uint32_t below = 0;
            if (lane == ownerLane)
            {
                uint32_t acc = excl;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    if (acc + c[i] >= static_cast<uint32_t>(remaining))
                    {
                        digitSel = lane * 8 + i;
                        below = acc;
                        break;
                    }
                    acc += c[i];
                }
            }
            digitSel = __shfl_sync(kFull, digitSel, ownerLane);
            below = __shfl_sync(kFull, below, ownerLane);
            prefix |= static_cast<uint32_t>(digitSel) << shift;
            remaining -= static_cast<int>(below);
            __syncwarp();
        }
        thresh = prefix;
        tieTake = remaining; // keys equal to thresh to take, smallest blocks first
    }

    // ---- collect in ascending block order ----
    // len <= 16: every valid block is a pick (thresh = max, tieTake = 16 covers all).
    int count = 0;
    int ties = 0;
    for (int b0 = 0; b0 < len && count < kTopK; b0 += 32)
    {
        int const b = b0 + lane;
        bool const active = b < len;
        uint32_t const k = active ? row[b] : 0xFFFFFFFFu;
        bool const strict = active && (len <= kTopK || k < thresh);
        bool const tie = active && len > kTopK && k == thresh;
        uint32_t const tieMask = __ballot_sync(kFull, tie);
        int const tieRank = ties + __popc(tieMask & ((1u << lane) - 1u));
        bool const take = strict || (tie && tieRank < tieTake);
        uint32_t const takeMask = __ballot_sync(kFull, take);
        int const slot = count + __popc(takeMask & ((1u << lane) - 1u));
        if (take && slot < kTopK)
        {
            dst[slot] = (k >= kNegInfKey) ? -1 : b;
        }
        count += __popc(takeMask);
        ties += __popc(tieMask);
    }
    __syncwarp();
    // Picks forced to -inf were written as -1 in place; compact the valid ids to the front, -1 tail.
    if (lane == 0)
    {
        int32_t ids[kTopK];
        int n = 0;
        int const picks = min(count, kTopK);
        for (int i = 0; i < picks; ++i)
        {
            int32_t const v = dst[i];
            if (v >= 0)
            {
                ids[n++] = v;
            }
        }
        for (int i = 0; i < kTopK; ++i)
        {
            dst[i] = i < n ? ids[i] : -1;
        }
    }
}

// ---- narrow rows: up to kNarrowMaxBlocks blocks (sm_107) ----
//
// The same table on the structure of vLLM's m3_topk narrow family (vllm-project/MSA 25c14470, Apache-2.0): kNarrowG
// lanes rank one row, each keeps its own top 8 by a sorting network, then rounds of a kNarrowG-lane max pop the
// winners. The ranks are exact: (~ordered key) << 32 | ~block, unique per row, larger is better. A lane that pops all 8
// of its kept ranks while it owns more redoes the row by an exact rescan. Short tiles leave most of
// selectPrefillTileKernel's 8 warps per CTA idle; here a CTA is kNarrowRowsPerCta queries of one KV head.
constexpr int kNarrowMaxBlocks = 128;
constexpr int kNarrowG = 8;
constexpr int kNarrowThreads = 256;
constexpr int kNarrowRowsPerCta = kNarrowThreads / kNarrowG;
constexpr uint32_t kNarrowNoBlock = 0x7FFFFFFFu;

// Real ranks are > 0 (the low half ~b is > 0 for every block), so 0 is below every rank.
__device__ __forceinline__ uint64_t narrowRank(uint32_t key, int b)
{
    return (static_cast<uint64_t>(~key) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(b));
}

__device__ __forceinline__ void narrowCswapDesc(uint64_t& a, uint64_t& b)
{
    uint64_t const x = a, y = b;
    a = x > y ? x : y;
    b = x > y ? y : x;
}

// Batcher's odd-even merge sort of 8, descending.
__device__ __forceinline__ void narrowSort8Desc(uint64_t (&a)[8])
{
    narrowCswapDesc(a[0], a[1]);
    narrowCswapDesc(a[2], a[3]);
    narrowCswapDesc(a[4], a[5]);
    narrowCswapDesc(a[6], a[7]);
    narrowCswapDesc(a[0], a[2]);
    narrowCswapDesc(a[1], a[3]);
    narrowCswapDesc(a[4], a[6]);
    narrowCswapDesc(a[5], a[7]);
    narrowCswapDesc(a[1], a[2]);
    narrowCswapDesc(a[5], a[6]);
    narrowCswapDesc(a[0], a[4]);
    narrowCswapDesc(a[1], a[5]);
    narrowCswapDesc(a[2], a[6]);
    narrowCswapDesc(a[3], a[7]);
    narrowCswapDesc(a[2], a[4]);
    narrowCswapDesc(a[3], a[5]);
    narrowCswapDesc(a[1], a[2]);
    narrowCswapDesc(a[3], a[4]);
    narrowCswapDesc(a[5], a[6]);
}

// Descending top 8 of two descending 8-lists: max(a[i], b[7 - i]) is bitonic; a 3-stage clean sorts it.
__device__ __forceinline__ void narrowTop8Merge(uint64_t (&a)[8], uint64_t const (&b)[8])
{
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        a[i] = a[i] > b[7 - i] ? a[i] : b[7 - i];
    }
#pragma unroll
    for (int k = 4; k >= 1; k >>= 1)
    {
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            if ((i & k) == 0)
            {
                narrowCswapDesc(a[i], a[i + k]);
            }
        }
    }
}

__device__ __forceinline__ uint64_t narrowGroupMax(uint64_t v, unsigned gm)
{
#pragma unroll
    for (int d = kNarrowG / 2; d; d >>= 1)
    {
        uint64_t const x = __shfl_xor_sync(gm, v, d);
        v = v > x ? v : x;
    }
    return v;
}

__device__ __forceinline__ uint64_t narrowRankAt(
    float const* __restrict__ base, int64_t blockStride, int b, int initBlocks, int64_t localStart)
{
    float s = __ldg(base + static_cast<int64_t>(b) * blockStride);
    if (b < initBlocks)
    {
        s = kInitScore;
    }
    if (b >= localStart)
    {
        s = kLocalScore;
    }
    return narrowRank(orderedKey(s), b);
}

// Lane j of a row owns blocks j, j + kNarrowG, ...; a warp reads each block's 4 consecutive queries as one 16-byte
// segment. kRowMajor (blockStride 1): only the row base moves, to query * queryStride; a row's kNarrowG lanes then read
// kNarrowG consecutive blocks as one 32-byte segment, and every rank is the same.
template <bool kRowMajor>
__global__ void __launch_bounds__(kNarrowThreads)
    selectPrefillNarrowKernel(float const* __restrict__ scores, int64_t headStride, int64_t blockStride,
        int64_t queryStride, int32_t const* __restrict__ nValid, int32_t* __restrict__ out, int64_t outQueryStride,
        int64_t outHeadStride, int numBlocks, int totalQ, int initBlocks, int localBlocks)
{
    int const head = blockIdx.y;
    int const tid = threadIdx.x;
    int const j = tid % kNarrowG;
    int const q = blockIdx.x * kNarrowRowsPerCta + tid / kNarrowG;
    unsigned const gm = 0xFFu << ((tid & 31) & ~(kNarrowG - 1));

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    if (q >= totalQ)
    {
        return; // the whole row group
    }
    int const raw = nValid[q];
    int const len = max(0, min(raw, numBlocks));
    int64_t const localStart = max(static_cast<int64_t>(raw) - localBlocks, static_cast<int64_t>(0));
    float const* base = scores + static_cast<int64_t>(head) * headStride
        + (kRowMajor ? static_cast<int64_t>(q) * queryStride : static_cast<int64_t>(q));
    int32_t* dst = out + static_cast<int64_t>(q) * outQueryStride + static_cast<int64_t>(head) * outHeadStride;
    int const mine = len > j ? (len - j + kNarrowG - 1) / kNarrowG : 0; // blocks this lane owns
    int const picks = min(len, kTopK);

    uint64_t t[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        t[i] = 0;
    }
    for (int c = 0; c < mine; c += 8)
    {
        uint64_t u[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int const b = j + kNarrowG * (c + i);
            u[i] = c + i < mine ? narrowRankAt(base, blockStride, b, initBlocks, localStart) : 0;
        }
        narrowSort8Desc(u);
        if (c == 0)
        {
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                t[i] = u[i];
            }
        }
        else
        {
            narrowTop8Merge(t, u);
        }
    }

    // Round r's winner is kept by lane r % kNarrowG in sel[r / kNarrowG].
    uint64_t sel[2] = {0, 0};
    int pops = 0;
#pragma unroll
    for (int r = 0; r < kTopK; ++r)
    {
        if (r < picks)
        {
            uint64_t const m = narrowGroupMax(t[0], gm);
            if ((r % kNarrowG) == j)
            {
                sel[r / kNarrowG] = m;
            }
            bool const won = t[0] == m;
            pops += won;
#pragma unroll
            for (int i = 0; i < 7; ++i)
            {
                t[i] = won ? t[i + 1] : t[i];
            }
            t[7] = won ? 0 : t[7];
        }
    }
    if (__any_sync(gm, pops >= 8 && mine > 8))
    {
        // Exact rescan: round 0 takes the largest rank, each later round the largest rank below the previous winner.
        // No sentinel bound: narrowRank of block 0 with key 0 (positive NaN 0x7fffffff) is UINT64_MAX.
        uint64_t prev = 0;
#pragma unroll 1
        for (int r = 0; r < picks; ++r)
        {
            uint64_t best = 0;
#pragma unroll 1
            for (int c = 0; c < mine; ++c)
            {
                uint64_t const k = narrowRankAt(base, blockStride, j + kNarrowG * c, initBlocks, localStart);
                best = ((r == 0 || k < prev) && k > best) ? k : best;
            }
            best = narrowGroupMax(best, gm);
            if ((r % kNarrowG) == j)
            {
                sel[r / kNarrowG] = best;
            }
            prev = best;
        }
    }

    // The valid picks in ascending block order, then a -1 tail.
    uint32_t e[2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
        int const r = h * kNarrowG + j;
        bool const valid = r < picks && static_cast<uint32_t>(~static_cast<uint32_t>(sel[h] >> 32)) < kNegInfKey;
        e[h] = valid ? ~static_cast<uint32_t>(sel[h]) : kNarrowNoBlock;
    }
    int pos[2] = {0, 0};
    int nValidPicks = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
#pragma unroll
        for (int s = 0; s < kNarrowG; ++s)
        {
            uint32_t const x = __shfl_sync(gm, e[h], s, kNarrowG);
            nValidPicks += x != kNarrowNoBlock;
            pos[0] += x < e[0];
            pos[1] += x < e[1];
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
        if (e[h] != kNarrowNoBlock)
        {
            dst[pos[h]] = static_cast<int32_t>(e[h]);
        }
        int const slot = h * kNarrowG + j;
        if (slot >= nValidPicks)
        {
            dst[slot] = -1;
        }
    }
}

// The launch shared by both score layouts: the same narrow / tile / wide / v2-only dispatch, on the layout's
// instantiations. kRowMajor reads queryStride (blockStride must be 1); the head-major kernels read blockStride.
template <bool kRowMajor>
cudaError_t launchSelectPrefillTile(float const* scores, int64_t headStride, int64_t blockStride, int64_t queryStride,
    int32_t const* nValidBlocks, int32_t* out, int64_t outQueryStride, int64_t outHeadStride, int32_t numKvHeads,
    int32_t numBlocks, int32_t totalQ, int32_t initBlocks, int32_t localBlocks, cudaStream_t stream, bool narrowAllowed)
{
    if (totalQ == 0 || numKvHeads == 0)
    {
        return cudaSuccess;
    }
    if (numBlocks > kMinimaxM3SelectPrefillTileMaxBlocks)
    {
        return cudaErrorInvalidValue;
    }
    // The narrow-row kernel is measured on sm_107 only; narrowAllowed = false (the TSEL_NARROW kill switch) turns it
    // off.
    static bool const narrowArch = common::getSMVersion() == 107;
    bool const narrow = narrowAllowed && narrowArch;
    static std::once_flag logged;
    std::call_once(logged,
        [narrow, narrowAllowed]
        {
            char const* const layout = kRowMajor ? " (row-major scores)" : "";
            TLLM_LOG_INFO(
                "minimaxM3SelectPrefillTile%s: v4, stride-class minima while staging, 4-wide candidate "
                "scan and 1024 staging threads from 2600 blocks",
                layout);
            if (narrow)
            {
                TLLM_LOG_INFO("minimaxM3SelectPrefillTile%s: narrow rows ENGAGED for tiles of at most %d blocks",
                    layout, kNarrowMaxBlocks);
            }
            else
            {
                TLLM_LOG_INFO("minimaxM3SelectPrefillTile%s: narrow rows NOT ENGAGED (%s)", layout,
                    narrowAllowed ? "not sm_107" : "TRTLLM_M31_DISABLE_TSEL_NARROW=1");
            }
        });
    if constexpr (kRowMajor)
    {
        // Row-major scores on sm_107 (unit block stride): one warp per (query, head) row, no shared-memory staging.
        // TSEL_LEAN (16-byte aligned rows of at most 12 float4s per lane): the keyed body with the row loads issued
        // before the row's count, a rung per 128 blocks and the output order from per-group ballots; TSEL_KEYED
        // otherwise: a bit-mask candidate gather, a warp-reduction trim and a 16-wide final sort, register rungs up to
        // kRegMaxBlocks blocks, wider rows streamed. Same table as the tile / narrow kernels below, bit for bit.
        if (narrowArch && blockStride == 1)
        {
            namespace sr = minimaxM31SelectReg;
            namespace sk = minimaxM31SelectKeyed;
            namespace sl = minimaxM31SelectLean;
            int64_t const rows = static_cast<int64_t>(totalQ) * numKvHeads;
            dim3 const grid(static_cast<unsigned>((rows + sr::kRegWarps - 1) / sr::kRegWarps));
            dim3 const block(sr::kRegWarps * 32);
            auto launchReg = [&](auto kernel, char const* name)
            {
                common::launchWithPdlWhenEnabled(name, kernel, grid, block, 0, stream, scores, headStride, queryStride,
                    nValidBlocks, out, outQueryStride, outHeadStride, numKvHeads, numBlocks, totalQ, initBlocks,
                    localBlocks);
            };
            bool const rowsAligned
                = (reinterpret_cast<uintptr_t>(scores) & 15) == 0 && headStride % 4 == 0 && queryStride % 4 == 0;
            if (rowsAligned)
            {
                bool launched = true;
                char const* const kLeanName = "minimaxM31SelectPrefillRowsLean";
                // Rungs of up to sl::kLeanSpecMaxVec float4s issue the row loads early; the widest caps the registers
                // at 7 CTAs per SM.
                static_assert(sl::kLeanSpecMaxVec == 7, "the switch below spells the rung policy out");
                switch (sl::leanVecFor(numBlocks))
                {
                case 1: launchReg(sl::selectPrefillRowsLeanKernel<1, true, true>, kLeanName); break;
                case 2: launchReg(sl::selectPrefillRowsLeanKernel<2, true, true>, kLeanName); break;
                case 3: launchReg(sl::selectPrefillRowsLeanKernel<3, true, true>, kLeanName); break;
                case 4: launchReg(sl::selectPrefillRowsLeanKernel<4, true, true>, kLeanName); break;
                case 5: launchReg(sl::selectPrefillRowsLeanKernel<5, true, true>, kLeanName); break;
                case 6: launchReg(sl::selectPrefillRowsLeanKernel<6, true, true>, kLeanName); break;
                case 7: launchReg(sl::selectPrefillRowsLeanKernel<7, true, true>, kLeanName); break;
                case 8: launchReg(sl::selectPrefillRowsLeanKernel<8, false, true>, kLeanName); break;
                case 9: launchReg(sl::selectPrefillRowsLeanKernel<9, false, true>, kLeanName); break;
                case 10: launchReg(sl::selectPrefillRowsLeanKernel<10, false, true>, kLeanName); break;
                case 11: launchReg(sl::selectPrefillRowsLeanKernel<11, false, true>, kLeanName); break;
                case 12: launchReg(sl::selectPrefillRowsLeanKernel<12, false, true, 7>, kLeanName); break;
                default: launched = false; break;
                }
                if (launched)
                {
                    return cudaGetLastError();
                }
            }
            switch (numBlocks <= sr::kRegMaxBlocks ? sr::regVecFor2(numBlocks) : 0)
            {
            case 1: launchReg(sk::selectPrefillRowsRegKeyedKernel<1>, "minimaxM3SelectPrefillRowsKeyed"); break;
            case 2: launchReg(sk::selectPrefillRowsRegKeyedKernel<2>, "minimaxM3SelectPrefillRowsKeyed"); break;
            case 4: launchReg(sk::selectPrefillRowsRegKeyedKernel<4>, "minimaxM3SelectPrefillRowsKeyed"); break;
            case 6: launchReg(sk::selectPrefillRowsRegKeyedKernel<6>, "minimaxM3SelectPrefillRowsKeyed"); break;
            case 8: launchReg(sk::selectPrefillRowsRegKeyedKernel<8>, "minimaxM3SelectPrefillRowsKeyed"); break;
            case 10: launchReg(sk::selectPrefillRowsRegKeyedKernel<10>, "minimaxM3SelectPrefillRowsKeyed"); break;
            case 12: launchReg(sk::selectPrefillRowsRegKeyedKernel<12>, "minimaxM3SelectPrefillRowsKeyed"); break;
            default:
                if (numBlocks <= sk::kKeyedStreamTightBlocks)
                {
                    launchReg(sk::selectPrefillRowsStreamKeyedKernel<8>, "minimaxM3SelectPrefillRowsStreamKeyed");
                }
                else
                {
                    launchReg(sk::selectPrefillRowsStreamKeyedKernel<6>, "minimaxM3SelectPrefillRowsStreamKeyed");
                }
                break;
            }
            return cudaGetLastError();
        }
    }
    if (narrow && numBlocks <= kNarrowMaxBlocks)
    {
        dim3 const grid((totalQ + kNarrowRowsPerCta - 1) / kNarrowRowsPerCta, numKvHeads);
        common::launchWithPdlWhenEnabled(
            kRowMajor ? "minimaxM3SelectPrefillNarrowRows" : "minimaxM3SelectPrefillNarrow",
            selectPrefillNarrowKernel<kRowMajor>, grid, dim3(kNarrowThreads), 0, stream, scores, headStride,
            blockStride, queryStride, nValidBlocks, out, outQueryStride, outHeadStride, numBlocks, totalQ, initBlocks,
            localBlocks);
        return cudaGetLastError();
    }
    size_t const smemBytes
        = (static_cast<size_t>(kTileQ) * rowPitch(numBlocks) + kTileQ * kWarpScratch) * sizeof(uint32_t);
    bool const wide = numBlocks >= kWideMinBlocks;
    auto kernel = wide ? selectPrefillTileKernel<kWideThreads, kWideUnroll, true, kRowMajor>
                       : selectPrefillTileKernel<kThreads, kStageUnroll, true, kRowMajor>;
    cudaError_t err
        = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smemBytes));
    if (err != cudaSuccess)
    {
        return err;
    }
    dim3 const grid((totalQ + kTileQ - 1) / kTileQ, numKvHeads);
    common::launchWithPdlWhenEnabled(kRowMajor ? "minimaxM3SelectPrefillTileRows" : "minimaxM3SelectPrefillTile",
        kernel, grid, dim3(wide ? kWideThreads : kThreads), smemBytes, stream, scores, headStride, blockStride,
        queryStride, nValidBlocks, out, outQueryStride, outHeadStride, numBlocks, totalQ, initBlocks, localBlocks);
    return cudaGetLastError();
}
} // namespace

cudaError_t invokeMinimaxM3SelectPrefillTile(float const* scores, int64_t headStride, int64_t blockStride,
    int32_t const* nValidBlocks, int32_t* out, int64_t outQueryStride, int64_t outHeadStride, int32_t numKvHeads,
    int32_t numBlocks, int32_t totalQ, int32_t initBlocks, int32_t localBlocks, cudaStream_t stream, bool narrow)
{
    return launchSelectPrefillTile<false>(scores, headStride, blockStride, /*queryStride=*/1, nValidBlocks, out,
        outQueryStride, outHeadStride, numKvHeads, numBlocks, totalQ, initBlocks, localBlocks, stream, narrow);
}

cudaError_t invokeMinimaxM3SelectPrefillTileRows(float const* scores, int64_t headStride, int64_t queryStride,
    int32_t const* nValidBlocks, int32_t* out, int64_t outQueryStride, int64_t outHeadStride, int32_t numKvHeads,
    int32_t numBlocks, int32_t totalQ, int32_t initBlocks, int32_t localBlocks, cudaStream_t stream, bool narrow)
{
    return launchSelectPrefillTile<true>(scores, headStride, /*blockStride=*/1, queryStride, nValidBlocks, out,
        outQueryStride, outHeadStride, numKvHeads, numBlocks, totalQ, initBlocks, localBlocks, stream, narrow);
}

cudaError_t invokeMinimaxM31SelectPrefillGkeyRows(float const* scores, int64_t headStride, int64_t queryStride,
    int32_t const* groupKeys, int64_t keyHeadStride, int64_t keyQueryStride, int32_t const* nValidBlocks, int32_t* out,
    int64_t outQueryStride, int64_t outHeadStride, int32_t numKvHeads, int32_t numBlocks, int32_t totalQ,
    cudaStream_t stream)
{
    if (totalQ == 0 || numKvHeads == 0)
    {
        return cudaSuccess;
    }
    namespace sg = minimaxM31SelectGkey;
    int64_t const rows = static_cast<int64_t>(totalQ) * numKvHeads;
    dim3 const grid(static_cast<unsigned>((rows + sg::kGkeyWarps - 1) / sg::kGkeyWarps));
    dim3 const block(sg::kGkeyWarps * 32);
    // Rows past the lane-bound caps take the exact tie-aware bound; rows of at most sg::kRegKeyGroups groups keep
    // their group keys in registers between the bound and the qualifying-group pass. Same table either way.
    common::launchWithPdlWhenEnabled("minimaxM31SelectPrefillRowsGkey",
        sg::selectPrefillRowsGkeyKernel<8, true, true, true>, grid, block, 0, stream, scores, headStride, queryStride,
        groupKeys, keyHeadStride, keyQueryStride, nValidBlocks, out, outQueryStride, outHeadStride, numKvHeads,
        numBlocks, totalQ);
    return cudaGetLastError();
}

} // namespace kernels::minimaxM31Sm103

TRTLLM_MV2_NAMESPACE_END
