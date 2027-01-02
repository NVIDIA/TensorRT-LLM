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

// DeepSeek-V4.1-Flash decode router (1..128 rows) in one launch: router GEMV, top-6 sqrt-softplus gate, and the
// SM12x decode chain's route and MXFP8 q0 for this rank's expert window (what FlashInfer's mxfp8_q0_route_triton
// writes on its decode branch), with the chain's buffer zero-filled.
//
// GEMV. 48 CTAs x 640 threads per row group (gridDim.y groups of whole 16-row tiles, at most kMaxGroups: one wave of
// one CTA per SM). CTA blockIdx.x holds 64 experts x one of kKSplit = 8 K slices of 640 (80 KB of the router weight
// in registers, loaded before griddepcontrol.wait: the weight and the gate bias are read-only for the whole forward;
// the activations, written by the PDL predecessor, are read only after it). Warp w owns experts 16 (w / 5) .. + 15 and
// k 128 (w % 5) .. + 127 of the slice and runs mma.sync m16n8k16 (fp32 accumulation) on both halves of every 16-row
// tile of its group; the 5 k-range warps of an expert pair sum in shared memory and the CTA stores one fp32 partial
// plane of [8, M, 384]. So x is read 6 times (once per expert tile) and the weight once per row group.
//
// Gate. Every CTA counts itself in (atomic counter after a __threadfence of its stores; no co-residency assumption).
// The last ones to arrive are the gate CTAs: one for all rows up to kOneGateMaxRows rows, else one per row up to
// kMaxGateCtas rows, and above that one per slice of 2, 4 or 8 rows (at most kMaxGateCtas gate CTAs). A gate CTA
// loads its rows of x (for the q0) at once, waits until the others have counted in (they are past their GEMV), sums
// its rows' 8 partial planes in order through L2 and runs gate_forward_kernel<384,6,false,false>'s body (same
// expressions and selection order: softplus with threshold 20, sqrtf, + bias, packed-key top-6, the unbiased scores
// gathered, weight = v / (sum + 1e-20f) * routeScale), one warp per row. With more than one gate CTA they meet once
// (a pair's routed row depends on every row's picks). Each places its own pairs, one warp per pair counting over every
// row's picks (the routed pairs of smaller experts, and the earlier pairs of its expert), and writes its rows' q0;
// gate CTA 0 also writes the per-expert offsets. The last gate CTA resets the counter words for the next launch
// (launches sharing them run in stream order: the next one's atomics come after its own griddepcontrol.wait). Every
// CTA triggers its dependents after its last global store, so the dependents launch only after every CTA has run, and
// the waits cannot starve.

#include "deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/moeTopKFuncs.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cstdint>
#include <math.h>

namespace cg = cooperative_groups;

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels::dsv4_fused_router
{

namespace reduce_topk = ::tensorrt_llm::kernels::reduce_topk;

namespace
{

constexpr int kBlockSize = 640;
constexpr int kNumWarps = kBlockSize / 32;                      // 20
constexpr int kChunk = 32;                                      // k per lane load group = two m16n8k16 MMAs
constexpr int kExpertsPerLane = kNumExperts / 32;               // 12
constexpr int kCtaExperts = 64;                                 // experts per CTA
constexpr int kCtaK = kHiddenDim / kKSplit;                     // 640: k per CTA
constexpr int kKRanges = kCtaK / 128;                           // 5 k-range warps per 16 experts
constexpr int kNumCtas = (kNumExperts / kCtaExperts) * kKSplit; // 48 per row group
static_assert(kKRanges * (kCtaExperts / 16) == kNumWarps, "20 warps = 4 expert pairs x 5 k ranges");
constexpr int kDirectOffsetPairs = 64; // up to this many picks each offsets word counts them directly
constexpr int kOneGateMaxRows = 3;     // up to this many rows one gate CTA routes them all
constexpr int kMaxGateCtas = 16;       // at most this many gate CTAs (larger slices above)
static_assert(kCtaExperts * kCtaK * 2 == kBlockSize * 8 * 16, "8 16-byte weight registers per thread");

// Same instruction as dsv3RouterGemm.cu mma_bf16_m16n8k16.
__device__ __forceinline__ void mmaBf16M16n8k16(float (&c)[4], uint32_t const (&a)[4], uint32_t const (&b)[2])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Read-only loads issued before the dependency wait: asm volatile keeps them ahead of the (asm volatile) wait.
__device__ __forceinline__ uint4 loadReadOnly16(void const* ptr)
{
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void gridDependencyWait()
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void triggerDependents()
{
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ uint32_t warpMaxU32(uint32_t value)
{
    uint32_t result;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(result) : "r"(value));
    return result;
}

// The fp32 division of the Triton q0 kernel (amax / 448.0 and 1.0 / sf): its PTX uses div.full.f32 for both
// (experiments/ascent/fused_router/ptx_probe.py).
__device__ __forceinline__ float kQuantDiv(float a, float b)
{
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// fp32 -> e4m3 with round-to-nearest-even and saturation (cvt.rn.satfinite.e4m3x2.f32), 4 values -> 4 bytes.
__device__ __forceinline__ uint32_t packE4m3x4(float v0, float v1, float v2, float v3)
{
    uint16_t lo;
    uint16_t hi;
    // cvt.rn.satfinite.e4m3x2.f32 d, a, b: a -> upper byte, b -> lower byte.
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v1), "f"(v0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v3), "f"(v2));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Stage 2 constants: FlashInfer moe_mxfp8_q0_route_triton (TILE_K 128 per ue8m0 exponent, 4 exponents per int32).
constexpr int kQTileK = 128;
constexpr int kQTiles = kHiddenDim / kQTileK; // 40 exponent tiles per token
constexpr int kSfPack = 4;                    // exponents per int32 scale word
constexpr int kSfBlocks = kQTiles / kSfPack;  // 10 scale words per routed row

// kSlice: the rows each gate CTA routes (the last ceil(M / kSlice) CTAs to arrive are the gate CTAs).
template <int kSlice>
__global__ __launch_bounds__(kBlockSize, 1) void dsv4FusedRouterKernel(FusedRouterParams const __grid_constant__ p)
{
    constexpr int kPairs = kSlice * kTopK; // a gate CTA's pairs, at most
    int const warpId = threadIdx.x / 32;
    int const lane = threadIdx.x % 32;
    int const g = lane / 4; // token row (A) / expert column (B) of this lane in the MMA fragments
    int const q = lane % 4; // 8-wide k sub-chunk of this lane
    int const numTokens = p.numTokens;
    int const numCtas = gridDim.x * gridDim.y;
    int const cta = blockIdx.y * gridDim.x + blockIdx.x;
    int const numSlices = (numTokens + kSlice - 1) / kSlice;
    int const totalPairs = numTokens * kTopK;
    int const eTile = blockIdx.x / kKSplit;
    int const kPart = blockIdx.x % kKSplit;       // the CTA's K slice
    int const kr = warpId % kKRanges;
    int const colBase = (warpId / kKRanges) * 16; // the warp's experts within the CTA's 64
    int const kWarp = kPart * kCtaK + kr * 128;   // the warp's first k

    __shared__ __align__(16) float smRed[kKRanges * 16 * kCtaExperts];
    __shared__ __align__(16) float smBias[kNumExperts];
    __shared__ int smSlice;
    // The route: the slice's pairs' expert, weight and rows, and the exponents of every 128-wide tile.
    __shared__ int smIds[kPairs];
    __shared__ float smWts[kPairs];
    __shared__ int smDst[kPairs];
    __shared__ int smScaleDst[kPairs];
    __shared__ uint32_t smExp[kSlice][kQTiles];
    // Every pick's local expert (-1: outside this rank's window), all rows; slice 0's per-expert counts (offsets).
    __shared__ int smLocal[kMaxRows * kTopK];
    __shared__ int smHist[kMaxLocalExperts];

    // ---- Before the wait: this lane's router weight (2 expert columns x 4 chunks of 16 bytes) and the gate bias
    // (neither is written by any kernel of the forward).
    uint4 b[8];
#pragma unroll
    for (int t = 0; t < 2; t++)
    {
        __nv_bfloat16 const* wRow
            = p.weight + static_cast<int64_t>(eTile * kCtaExperts + colBase + t * 8 + g) * kHiddenDim + kWarp + q * 8;
#pragma unroll
        for (int c = 0; c < 4; c++)
        {
            b[t * 4 + c] = loadReadOnly16(wRow + c * kChunk);
        }
    }
    if (threadIdx.x < kNumExperts / 4)
    {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\ncp.async.commit_group;\n" ::"r"(
                         static_cast<uint32_t>(__cvta_generic_to_shared(&smBias[threadIdx.x * 4]))),
                     "l"(p.bias + threadIdx.x * 4)
                     : "memory");
    }

    gridDependencyWait();

    // route_assign_decode's fills, grid-stride over every CTA, after the wait (the previous layer's FC1/FC2 read
    // these buffers): the caller's q1/sf1/out buffer and every scale_out word. The gate CTAs write the routed scale
    // words only after every CTA has arrived (fence + counter below).
    int const gtid = cta * kBlockSize + threadIdx.x;
    int const kGridThreads = numCtas * kBlockSize;
    for (int64_t i = gtid; i < p.zeroNumel; i += kGridThreads)
    {
        p.zeroBuf[i] = 0;
    }
    int const totalScale = kSfBlocks * p.paddedRows;
    for (int i = gtid; i < totalScale; i += kGridThreads)
    {
        p.scaleOut[i] = 0;
    }

    // ---- GEMV: every 16-row tile of the CTA's row group against its 64 experts x 640 k.
    uint4 const zero4 = make_uint4(0u, 0u, 0u, 0u);
    int const rowEnd = min((static_cast<int>(blockIdx.y) + 1) * p.rowsPerGroup, numTokens);
    for (int mt = blockIdx.y * p.rowsPerGroup; mt < rowEnd; mt += 16)
    {
        uint4 lo[4];
        uint4 hi[4];
        bool const vLo = mt + g < numTokens;
        bool const vHi = mt + g + 8 < numTokens;
        __nv_bfloat16 const* xLo = p.x + static_cast<int64_t>(mt + g) * kHiddenDim + kWarp + q * 8;
        __nv_bfloat16 const* xHi = xLo + 8 * kHiddenDim;
#pragma unroll
        for (int c = 0; c < 4; c++)
        {
            lo[c] = vLo ? *reinterpret_cast<uint4 const*>(xLo + c * kChunk) : zero4;
            hi[c] = vHi ? *reinterpret_cast<uint4 const*>(xHi + c * kChunk) : zero4;
        }
        // A lane's 8 consecutive k of a chunk feed k slots (2q, 2q+1, 2q+8, 2q+9) of two MMAs, in A and B alike.
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int c = 0; c < 4; c++)
        {
            uint32_t const af0[4] = {lo[c].x, hi[c].x, lo[c].y, hi[c].y};
            uint32_t const af1[4] = {lo[c].z, hi[c].z, lo[c].w, hi[c].w};
#pragma unroll
            for (int t = 0; t < 2; t++)
            {
                uint32_t const bf0[2] = {b[t * 4 + c].x, b[t * 4 + c].y};
                uint32_t const bf1[2] = {b[t * 4 + c].z, b[t * 4 + c].w};
                mmaBf16M16n8k16(acc[t], af0, bf0);
                mmaBf16M16n8k16(acc[t], af1, bf1);
            }
        }
#pragma unroll
        for (int t = 0; t < 2; t++)
        {
            int const col = colBase + t * 8 + 2 * q;
            smRed[(kr * 16 + g) * kCtaExperts + col] = acc[t][0];
            smRed[(kr * 16 + g) * kCtaExperts + col + 1] = acc[t][1];
            smRed[(kr * 16 + g + 8) * kCtaExperts + col] = acc[t][2];
            smRed[(kr * 16 + g + 8) * kCtaExperts + col + 1] = acc[t][3];
        }
        __syncthreads();
        for (int o = threadIdx.x; o < 16 * kCtaExperts; o += kBlockSize)
        {
            int const r = o / kCtaExperts;
            int const col = o % kCtaExperts;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < kKRanges; k++)
            {
                sum += smRed[(k * 16 + r) * kCtaExperts + col];
            }
            if (mt + r < numTokens)
            {
                p.logits[(static_cast<int64_t>(kPart) * numTokens + mt + r) * kNumExperts + eTile * kCtaExperts + col]
                    = sum;
            }
        }
        __syncthreads();
    }
    __threadfence(); // the partials and fills are visible device-wide before this CTA counts itself in
    __syncthreads();
    if (threadIdx.x == 0)
    {
        // The last numSlices CTAs to arrive are the gate CTAs, one per slice of rows.
        int const prev = atomicAdd(p.counter + kArrive, 1);
        int const firstGate = numCtas - numSlices;
        smSlice = prev >= firstGate ? prev - firstGate : -1;
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();
    int const slice = smSlice;
    if (slice < 0)
    {
        triggerDependents();
        return;
    }
    // A gate CTA: its rows of x for the q0 are loaded now (thread t owns columns 8 t .. 8 t + 7 of each row), so the
    // load overlaps the waits and the gate instead of following the placement.
    static_assert(kBlockSize * 8 == kHiddenDim && kSlice <= 8, "one 16-byte register per row and thread");
    int const rowBase = slice * kSlice;
    int const rows = min(kSlice, numTokens - rowBase);
    int const col = threadIdx.x * 8;
    uint4 xr[kSlice];
#pragma unroll
    for (int i = 0; i < kSlice; ++i)
    {
        xr[i] = i < rows ? *reinterpret_cast<uint4 const*>(p.x + static_cast<int64_t>(rowBase + i) * kHiddenDim + col)
                         : zero4;
    }
    if (numSlices > 1)
    {
        // The other gate CTAs are past their GEMV: wait until they have counted themselves in.
        if (threadIdx.x == 0)
        {
            while (atomicAdd(p.counter + kArrive, 0) < numCtas)
            {
                __nanosleep(32);
            }
        }
        __syncthreads();
    }

    // ---- A gate CTA: every partial is stored. gate_forward_kernel<384,6,false,false> on its slice's rows, one warp
    // per row.
    __threadfence();
    int const pairBase = rowBase * kTopK;
    auto const warp = cg::tiled_partition<32>(cg::this_thread_block()); // made by every thread of the block
    if (warpId < rows)
    {
        using RedType = reduce_topk::TopKRedType<float>;
        constexpr float kSoftplusThreshold = 20.0F;
        constexpr float kWeightEpsilon = 1e-20F;
        constexpr float minValue = -1e30f;
        int const row = rowBase + warpId;

        float raw[kExpertsPerLane];
#pragma unroll
        for (int e = 0; e < kExpertsPerLane; ++e)
        {
            // The K-slice partials in plane order.
            float v = __ldcg(p.logits + static_cast<int64_t>(row) * kNumExperts + lane + e * 32);
#pragma unroll
            for (int s = 1; s < kKSplit; ++s)
            {
                v += __ldcg(p.logits + (static_cast<int64_t>(s) * numTokens + row) * kNumExperts + lane + e * 32);
            }
            raw[e] = v;
        }
        float scores[kExpertsPerLane];
        RedType keys[kExpertsPerLane];
#pragma unroll
        for (int e = 0; e < kExpertsPerLane; ++e)
        {
            int const expertId = lane + e * 32;
            float const s = raw[e];
            float const sp = s > kSoftplusThreshold ? s : log1pf(expf(s));
            float const score = sqrtf(sp);
            scores[e] = score;
            keys[e] = RedType{score + smBias[expertId], expertId};
        }

        reduce_topk::Sort<kExpertsPerLane, RedType>::run(keys);

        int myTopkIndex = 0;
        float myTopkValue = 0.0f;
        uint64_t packedMax = 0;
#pragma unroll
        for (int k = 0; k < kTopK; ++k)
        {
            if (k > 0 && packedMax == keys[0].compValIdx)
            {
#pragma unroll
                for (int i = 0; i + 1 < kExpertsPerLane; ++i)
                {
                    keys[i] = keys[i + 1];
                }
                keys[kExpertsPerLane - 1] = RedType{minValue, lane + (kExpertsPerLane - 1) * 32};
            }
            uint32_t const scoreBits = static_cast<uint32_t>(keys[0].compValIdx >> 32);
            uint32_t const maxScoreBits = warpMaxU32(scoreBits);
            uint32_t const indexBits
                = warpMaxU32(scoreBits == maxScoreBits ? static_cast<uint32_t>(keys[0].compValIdx) : 0U);
            packedMax = (static_cast<uint64_t>(maxScoreBits) << 32) | indexBits;
            // The pick's unbiased score, from the lane that computed it.
            int const pick = RedType::kMaxIdx - static_cast<int32_t>(indexBits & 0xFFFF);
            float mine = 0.0f;
#pragma unroll
            for (int e = 0; e < kExpertsPerLane; ++e)
            {
                mine = (pick == lane + e * 32) ? scores[e] : mine;
            }
            float const value = __shfl_sync(0xffffffff, mine, pick % 32);
            if (lane == k)
            {
                myTopkIndex = pick;
                myTopkValue = value;
            }
        }
        __syncwarp();

        float const weightSum = cg::reduce(warp, myTopkValue, cg::plus<float>{});
        if (lane < kTopK)
        {
            float const weight = (myTopkValue / (weightSum + kWeightEpsilon)) * p.routeScale;
            p.outputWeights[pairBase + warpId * kTopK + lane] = weight;
            p.outIndices[pairBase + warpId * kTopK + lane] = myTopkIndex;
            smIds[warpId * kTopK + lane] = myTopkIndex;
            smWts[warpId * kTopK + lane] = weight;
        }
    }
    if (numSlices > 1)
    {
        // Every slice's picks are stored before any slice places its pairs: the gate CTAs meet here.
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0)
        {
            atomicAdd(p.counter + kMeet, 1);
            while (atomicAdd(p.counter + kMeet, 0) < numSlices)
            {
                __nanosleep(32);
            }
            __threadfence();
        }
    }
    __syncthreads();
    // route_assign_decode_kernel (remap_ids, expert_offset = slotStart): local expert = id - slotStart when in
    // [0, numLocal), else unrouted. Rows sorted by (expert, pair index): a pair's row is the number of routed pairs
    // of smaller experts plus its rank (the earlier pairs of its expert), both counted over every row's picks.
    int const numLocal = p.numLocalExperts;
    int const slicePairs = rows * kTopK;
    for (int j = threadIdx.x; j < totalPairs; j += kBlockSize)
    {
        bool const own = j >= pairBase && j < pairBase + slicePairs;
        int const e = (own ? smIds[j - pairBase] : __ldcg(p.outIndices + j)) - p.slotStart;
        smLocal[j] = (e >= 0 && e < numLocal) ? e : -1;
    }
    __syncthreads();
    // One warp per own pair counts over all picks; with few picks the other warps of slice 0 write offsets.
    constexpr int kPlaceWarps = kPairs < kNumWarps / 2 ? kPairs : kNumWarps / 2;
    if (warpId < kPlaceWarps)
    {
        for (int pp = warpId; pp < slicePairs; pp += kPlaceWarps)
        {
            int const pid = pairBase + pp;
            int const pe = smLocal[pid];
            int before = 0;
            int rank = 0;
            if (pe >= 0)
            {
                for (int j = lane; j < totalPairs; j += 32)
                {
                    int const ej = smLocal[j];
                    before += (ej >= 0 && ej < pe) ? 1 : 0;
                    rank += (ej == pe && j < pid) ? 1 : 0;
                }
                before = __reduce_add_sync(0xffffffff, before);
                rank = __reduce_add_sync(0xffffffff, rank);
            }
            if (lane == 0)
            {
                int dst = -1;
                int sdst = -1;
                if (pe >= 0)
                {
                    int const routedRow = before + rank;
                    constexpr int kAlign = 4; // SF_M_ALIGN
                    int const scaleBegin = (before + pe * (kAlign - 1)) & -kAlign;
                    p.tokenMap[routedRow] = pid / kTopK;
                    p.tokenWeights[routedRow] = smWts[pp];
                    dst = routedRow;
                    sdst = scaleBegin + rank;
                }
                p.dstRows[pid] = dst;
                p.scaleDstRows[pid] = sdst;
                smDst[pp] = dst;
                smScaleDst[pp] = sdst;
            }
        }
    }
    else if (slice == 0 && totalPairs <= kDirectOffsetPairs)
    {
        // offsets[e] = routed pairs with expert < e; offsets[numLocal] = all. Strided, so any numLocal works.
        int const t0 = kPlaceWarps * 32;
        for (int e = threadIdx.x - t0; e <= numLocal; e += kBlockSize - t0)
        {
            int count = 0;
            for (int j = 0; j < totalPairs; ++j)
            {
                int const ej = smLocal[j];
                count += (ej >= 0 && (e == numLocal || ej < e)) ? 1 : 0;
            }
            p.offsets[e] = count;
        }
    }
    __syncthreads();

    // _mxfp8_q0_route_direct_kernel: per token and 128-wide tile, amax (floor 1e-4) -> ue8m0 exponent
    // (amax / 448, rounded up, clamped to 1..254) -> e4m3 of x / 2^(exp-127), scattered to the token's routed rows.
    // amax is a max (order-free) and the rest is elementwise, so this is bitwise the per-tile kernel.
    auto exponentOf = [](float amax, float& inv)
    {
        amax = fmaxf(amax, 1.0e-4f);
        float const sf = kQuantDiv(amax, 448.0f);
        uint32_t const bitsSf = __float_as_uint(sf);
        int exp = static_cast<int>((bitsSf >> 23) & 0xFFu) + ((bitsSf & 0x7FFFFFu) != 0u ? 1 : 0);
        exp = min(max(exp, 1), 254);
        inv = kQuantDiv(1.0f, __uint_as_float(static_cast<uint32_t>(exp) << 23));
        return exp;
    };
    // The slice's rows of x (preloaded above): 16 threads per 128-wide tile, a half warp.
    int const kt = threadIdx.x / 16;
    {
#pragma unroll
        for (int i = 0; i < kSlice; ++i)
        {
            // Every row of the slice at once (rows past `rows` hold zeros and store nothing): no loop-carried branch,
            // so the rows' shuffles and stores interleave.
            int const r = i;
            bool const live = r < rows;
            __nv_bfloat162 const* hv = reinterpret_cast<__nv_bfloat162 const*>(&xr[i]);
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                amax = fmaxf(amax, fmaxf(fabsf(__low2float(hv[j])), fabsf(__high2float(hv[j]))));
            }
#pragma unroll
            for (int d = 8; d >= 1; d >>= 1)
            {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
            }
            float inv;
            int const exp = exponentOf(amax, inv);
            uint2 packed;
            packed.x = packE4m3x4(__low2float(hv[0]) * inv, __high2float(hv[0]) * inv, __low2float(hv[1]) * inv,
                __high2float(hv[1]) * inv);
            packed.y = packE4m3x4(__low2float(hv[2]) * inv, __high2float(hv[2]) * inv, __low2float(hv[3]) * inv,
                __high2float(hv[3]) * inv);
#pragma unroll
            for (int s = 0; s < kTopK; ++s)
            {
                int const d = live ? smDst[r * kTopK + s] : -1;
                if (d >= 0)
                {
                    *reinterpret_cast<uint2*>(p.qOut + static_cast<int64_t>(d) * kHiddenDim + col) = packed;
                }
            }
            if (live && (lane & 15) == 0)
            {
                smExp[r][kt] = static_cast<uint32_t>(exp);
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < slicePairs * kSfBlocks; i += kBlockSize)
    {
        int const pair = i / kSfBlocks;
        int const blk = i % kSfBlocks;
        int const sr = smScaleDst[pair];
        if (sr >= 0)
        {
            int const t = pair / kTopK;
            uint32_t const word = smExp[t][blk * 4] | (smExp[t][blk * 4 + 1] << 8) | (smExp[t][blk * 4 + 2] << 16)
                | (smExp[t][blk * 4 + 3] << 24);
            p.scaleOut[blk * p.paddedRows + sr] = static_cast<int>(word);
        }
    }
    if (slice == 0 && totalPairs > kDirectOffsetPairs)
    {
        // Many picks: offsets from per-expert counts and their exclusive prefix (after this CTA's q0, so no other
        // gate CTA waits on it).
        for (int e = threadIdx.x; e < numLocal; e += kBlockSize)
        {
            smHist[e] = 0;
        }
        __syncthreads();
        for (int j = threadIdx.x; j < totalPairs; j += kBlockSize)
        {
            int const ej = smLocal[j];
            if (ej >= 0)
            {
                atomicAdd(&smHist[ej], 1);
            }
        }
        __syncthreads();
        if (warpId == 0)
        {
            int carry = 0;
            for (int e0 = 0; e0 < numLocal; e0 += 32)
            {
                int const v = e0 + lane < numLocal ? smHist[e0 + lane] : 0;
                int incl = v;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1)
                {
                    int const n = __shfl_up_sync(0xffffffff, incl, d);
                    incl += lane >= d ? n : 0;
                }
                if (e0 + lane < numLocal)
                {
                    p.offsets[e0 + lane] = carry + incl - v;
                }
                carry += __shfl_sync(0xffffffff, incl, 31);
            }
            if (lane == 0)
            {
                p.offsets[numLocal] = carry;
            }
        }
    }
    if (threadIdx.x == 0)
    {
        if (numSlices == 1)
        {
            p.counter[kArrive] = 0; // every CTA has arrived: ready for the next launch
        }
        else if (atomicAdd(p.counter + kExit, 1) == numSlices - 1)
        {
            // Every gate CTA is past both waits.
            p.counter[kArrive] = 0;
            p.counter[kMeet] = 0;
            p.counter[kExit] = 0;
        }
    }
    __threadfence(); // the route, q0 and offsets are visible device-wide before the dependent launch is released
    __syncthreads();
    triggerDependents();
}

template <int kSlice>
void launch(FusedRouterParams const& p, int groups, cudaStream_t stream)
{
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kNumCtas, groups);
    config.blockDim = kBlockSize;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    // Always a programmatic (PDL) launch: only the read-only router weight and bias are read before
    // griddepcontrol.wait, so the launch is correct whether or not its predecessor triggers early.
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.numAttrs = 1;
    config.attrs = attrs;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, dsv4FusedRouterKernel<kSlice>, p));
}

} // namespace

void invokeDsv4FusedRouter(FusedRouterParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(params.numTokens >= 1 && params.numTokens <= kMaxRows, "dsv4 fused router: 1..128 rows");
    // Row groups of whole 16-row tiles, at most kMaxGroups.
    int const tiles = (params.numTokens + 15) / 16;
    int const tilesPerGroup = (tiles + kMaxGroups - 1) / kMaxGroups;
    FusedRouterParams p = params;
    p.rowsPerGroup = 16 * tilesPerGroup;
    int const groups = (tiles + tilesPerGroup - 1) / tilesPerGroup;
    // Gate CTAs: one for all rows up to kOneGateMaxRows (no meeting); above, one per row, but at most kMaxGateCtas
    // (slices of 2, 4 or 8 rows). Fewer gate CTAs means a shorter meeting; 16 measured best end to end at 16..128.
    int const m = params.numTokens;
    int slice = m <= kOneGateMaxRows ? m : 1;
    while (slice < 8 && (m + slice - 1) / slice > kMaxGateCtas)
    {
        slice *= 2;
    }
    switch (slice)
    {
    case 2: launch<2>(p, groups, stream); break;
    case 3: launch<3>(p, groups, stream); break;
    case 4: launch<4>(p, groups, stream); break;
    case 8: launch<8>(p, groups, stream); break;
    default: launch<1>(p, groups, stream); break;
    }
}

} // namespace kernels::dsv4_fused_router

TRTLLM_MV2_NAMESPACE_END
