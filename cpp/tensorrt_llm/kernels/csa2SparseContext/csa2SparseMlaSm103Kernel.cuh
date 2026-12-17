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

// SM103 (Blackwell Ultra, sm_103a) exact-softmax Sparse MLA engine for CSA2 context and decode.
// Strictly exact FP32 online softmax (kPScale=448.0, ex2.approx.ftz.f32, minNaN clamp, tcgen05.ld.red):
//   - csa2Sm103HalfRingKernel<kOutputMode, kWide12w>: 6x32 KiB half-slot SMEM ring for decode gen_fmha
//     (maxKeys > 128; 12w PACE=1 @ 768t or 10w PACE=2 @ 640t; deterministic launch-local partitioning,
//     zero mutable global state; BF16 / grouped MXFP8).
//   - csa2Sm103Swa2EpiKernel<kOutputMode, kZeroOnEmpty, kRing>: two epilogue warp groups for SWA-128 (512t) for
//     maxKeys <= 128 (context FP8-128/MXFP8 and decode BF16/MXFP8).
// Launches are allocation-free, multi-stream safe, and CUDA-graph capture-safe.

#pragma once

#include "tensorrt_llm/kernels/csa2SparseContext/csa2SparseContext.h"
#include "tensorrt_llm/kernels/csa2SparseContext/csa2SparseContextKernel.cuh"
#include "tensorrt_llm/kernels/mhcKernels/sm103Common.cuh"

TRTLLM_NAMESPACE_BEGIN

namespace kernels::csa2SparseContext
{

namespace sm103Detail
{

using namespace detail;

constexpr int kNumHalfSlots = 6;
constexpr int kHalfSlotBytes = 32768;
constexpr int kTokQueueShift = 4;
constexpr int kTokQueue = 1 << kTokQueueShift;
constexpr int kPace12w = 1;
constexpr int kPace10w = 2;

struct SharedStorageHalfRing
{
    uint8_t half[kNumHalfSlots][kHalfSlotBytes]; // 192 KiB (6 x 32 KiB)
    uint8_t p[2][kPBytes];                       // 16 KiB
    float rowMax[2][128], alpha[2][64], rowSum[2][128], rowMaxFinal[2][64];
    int32_t tokId[kTokQueue], tokKeys[kTokQueue];
    uint64_t tokFull[kTokQueue], tokEmpty[kTokQueue], prodReq[kTokQueue];
    uint64_t halfFull[kNumHalfSlots][2], halfEmpty[kNumHalfSlots];
    uint64_t sFull[2], sEmpty[2], pFull[2], pEmpty[2], alphaFull[2], alphaEmpty[2];
    uint64_t oReady[2][2], pvDone[2][2], oEmpty[2], statsFull[2], statsEmpty[2];
    uint32_t tmemBase;
};

// The csa2SwaRingV9Mx8 schedule shares the SWA kernel and epilogues. Its one Q and two KV windows
// fit in the same 192 KiB as three independent tiles. Each window has room for 32 more rows.
// Advance the descriptor with the window so the FP32 sum and PV keep the original key order.
constexpr int kSwaChunk = 32;
constexpr int kRingStride = (kBlockKeys + kSwaChunk) * 128;

static_assert(4 * kQChunkBytes + 8 * kRingStride == kNumSlots * kSlotBytes);

// Both producers and the two MMA warps must use the same slot and mbarrier phase for a given item.
// Static SWA cycles Q and KV through three slots. The ring reuses Q every item and each KV every other item.
struct SwaSlots
{
    int q, kv, qParity, kvParity;
};

template <bool kRing>
__device__ __forceinline__ SwaSlots swaSlots(int item)
{
    if constexpr (kRing)
    {
        return {0, 1 + (item & 1), item & 1, (item >> 1) & 1};
    }
    int const q = 2 * item, kv = q + 1;
    return {q % kNumSlots, kv % kNumSlots, (q / kNumSlots) & 1, (kv / kNumSlots) & 1};
}

struct SharedStorageSwa
{
    uint8_t slot[kNumSlots * kSlotBytes];
    uint8_t p[2][kPBytes]; // 16 KiB
    float rowMax[2][128], rowSum[2][128], rowMaxFinal[2][64];
    uint64_t slotFull[kNumSlots][4], slotEmpty[kNumSlots];
    uint64_t sFull[2], sEmpty[2], pFull[2], pEmpty[2];
    uint64_t pvDone[2][2], oEmpty[2][2], statsFull[2], statsEmpty[2];
    uint32_t tmemBase;
};

constexpr size_t kSmemBytesHalfRing = sizeof(SharedStorageHalfRing) + 1024;
constexpr size_t kSmemBytesSwaStat = sizeof(SharedStorageSwa) + 1024;

#if defined(CSA2_SPARSE_MLA_SM103_ARCH_SUPPORTED)

__device__ __forceinline__ void pdlWait()
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdlLaunchDependents()
{
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ float fmax3f(float a, float b, float c)
{
    float r;
    asm("max.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ uint64_t l2EvictFirstPolicy()
{
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void tmaLoad3dHint(
    CUtensorMap const* map, uint64_t* bar, void* dst, int c0, int c1, int c2, uint64_t hint)
{
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
        "%3, %4}], [%5], %6;" ::"r"(smemAddress(dst)),
        "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(smemAddress(bar)), "l"(hint)
        : "memory");
}

template <typename SmemT>
__device__ __forceinline__ void initCommonMbars(SmemT& sm)
{
    for (int i = 0; i < 2; ++i)
    {
        mbarInit(&sm.sFull[i], 1);
        mbarInit(&sm.sEmpty[i], 128);
        mbarInit(&sm.pFull[i], 128);
        mbarInit(&sm.pEmpty[i], 1);
        mbarInit(&sm.pvDone[i][0], 1);
        mbarInit(&sm.pvDone[i][1], 1);
        mbarInit(&sm.statsFull[i], 128);
        mbarInit(&sm.statsEmpty[i], 128);
    }
}

__device__ __forceinline__ void publishRowStats(float (*rowSum)[128], float (*rowMaxFinal)[64], uint64_t* statsEmpty,
    uint64_t* statsFull, int item, int t, int head, int keyHalf, float lRun, float mRun)
{
    int const slot = item & 1;
    if (item >= 2)
    {
        mbarWait(&statsEmpty[slot], ((item >> 1) - 1) & 1);
    }
    rowSum[slot][t] = lRun;
    if (keyHalf == 0)
    {
        rowMaxFinal[slot][head] = mRun;
    }
    mbarArrive(&statsFull[slot]);
}

template <typename SmemT>
__device__ __forceinline__ uint32_t allocTmemAndSync(SmemT& sm, int tid, int warp, int prefetchTid,
    CUtensorMap const& tmapBank, CUtensorMap const& tmapQ, CUtensorMap const& tmapTile)
{
    if (warp == 0)
    {
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smemAddress(&sm.tmemBase)),
            "r"(kTmemCols));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (tid == prefetchTid)
    {
        asm volatile("prefetch.tensormap [%0];" ::"l"(&tmapBank) : "memory");
        asm volatile("prefetch.tensormap [%0];" ::"l"(&tmapQ) : "memory");
        asm volatile("prefetch.tensormap [%0];" ::"l"(&tmapTile) : "memory");
    }
    tcFenceBefore();
    __syncthreads();
    tcFenceAfter();
    pdlWait();
    return sm.tmemBase;
}

__device__ __forceinline__ void deallocTmem(int warp, uint32_t tmemBase)
{
    tcFenceBefore();
    __syncthreads();
    if (warp == 0)
    {
        tcFenceAfter();
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmemBase), "r"(kTmemCols));
    }
}

__device__ __forceinline__ void issueQkBlock(uint32_t tmemBase, int sb, uint32_t qOff, uint32_t kAddr)
{
    constexpr uint32_t kQkDesc = mmaDescriptorF8(64, 128, 0, 0);
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        mmaWsTmemA(tmemBase + kTmemS + 64 * sb, tmemBase + kTmemQ + qOff + 8 * j,
            smemDescriptor(kAddr + j * 32, 16, 1024), kQkDesc, (qOff == 0U && j == 0) ? 0U : 1U);
    }
}

__device__ __forceinline__ void issuePvHalf(
    uint32_t tmemBase, int h, uint32_t pAddress, uint32_t vAddress, bool firstBlock, int stride = kKvChunkBytes)
{
    constexpr uint32_t kPvDesc = mmaDescriptorF8(64, 256, 0, 1);
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        mmaWsSmemA(tmemBase + kTmemO + 128 * h, smemDescriptor(pAddress + j * 32, 16, 1024),
            smemDescriptor(vAddress + j * 4096, stride, 1024), kPvDesc, (firstBlock && j == 0) ? 0U : 1U);
    }
}

__device__ __forceinline__ void copyQChunkToTmem(uint32_t tmemBase, uint32_t qAddr, int c)
{
#pragma unroll
    for (int s = 0; s < 8; ++s)
    {
        tmemCopy64x128Dup(
            tmemBase + kTmemQ + 32 * c + 4 * s, smemDescriptor(qAddr + c * kQChunkBytes + s * 16, 16, 1024));
    }
}

template <bool kZeroOnEmpty>
__device__ __forceinline__ int tokenKeyCount(KernelParams const& p, int token)
{
    int const len = __ldg(p.lens + token);
    if constexpr (kZeroOnEmpty)
    {
        return len <= 0 ? 0 : (len > p.maxKeys ? p.maxKeys : len);
    }
    return len < 1 ? 1 : (len > p.maxKeys ? p.maxKeys : len);
}

__device__ __forceinline__ int4 loadBankRows(KernelParams const& p, int token, int kBlock, int keys, int lane)
{
    int32_t const* const rowIndices = p.indices + static_cast<int64_t>(token) * p.indexStride;
    int const pos = kBlock * kBlockKeys + lane * 4;
    if (pos + 3 < keys)
    {
        return __ldg(reinterpret_cast<int4 const*>(rowIndices + pos));
    }
    // Pad tail lanes with the block's first live index so unselected bank[0] (which is a real SWA row in decode)
    // cannot inject NaN into dense PV products. Invalid live indices still clamp to 0 in sanitizeAndCheckContiguous.
    int const padRow = __ldg(rowIndices + kBlock * kBlockKeys);
    return make_int4((pos + 0 < keys) ? __ldg(rowIndices + pos + 0) : padRow,
        (pos + 1 < keys) ? __ldg(rowIndices + pos + 1) : padRow,
        (pos + 2 < keys) ? __ldg(rowIndices + pos + 2) : padRow,
        (pos + 3 < keys) ? __ldg(rowIndices + pos + 3) : padRow);
}

__device__ __forceinline__ bool sanitizeAndCheckContiguous(int4& r, int bankRows, int lane, int& base)
{
    bool const rawOk = (r.x >= 0 && r.x < bankRows);
    r.x = (r.x < 0 || r.x >= bankRows) ? 0 : r.x;
    r.y = (r.y < 0 || r.y >= bankRows) ? 0 : r.y;
    r.z = (r.z < 0 || r.z >= bankRows) ? 0 : r.z;
    r.w = (r.w < 0 || r.w >= bankRows) ? 0 : r.w;
    base = __shfl_sync(0xFFFFFFFFU, r.x, 0);
    bool const mine = rawOk && base <= bankRows - kBlockKeys && r.x == base + 4 * lane && r.y == r.x + 1
        && r.z == r.x + 2 && r.w == r.x + 3;
    return __all_sync(0xFFFFFFFFU, mine);
}

__device__ __forceinline__ uint32_t float2ToBf16x2(float2 v)
{
    __nv_bfloat162 const b = __floats2bfloat162_rn(v.x, v.y);
    return *reinterpret_cast<uint32_t const*>(&b);
}

__device__ __forceinline__ uint32_t mxfp8Exponent(float amax, float& factor)
{
    uint32_t exponent;
    if (amax <= 448.0F * 0x1p-127F)
    {
        exponent = 0U;
    }
    else if (amax <= 448.0F * 0x1p-126F)
    {
        // Avoid FTZ flushing amax / 448 in the (2^-127, 2^-126] subnormal band.
        exponent = 1U;
    }
    else
    {
        float const scale = amax * (1.0F / 448.0F);
        uint32_t const bits = __float_as_uint(scale);
        exponent = min(((bits >> 23) & 255U) + ((bits & 0x7FFFFFU) != 0U ? 1U : 0U), 254U);
    }
    factor = (amax == 0.0F) ? 0.0F : __uint_as_float((254U - exponent) << 23);
    return exponent;
}

__device__ __forceinline__ int64_t mxfp8ScaleWordByteOffset(int group, int row, int word, int sfRows)
{
    return static_cast<int64_t>(group) * sfRows * 128 + static_cast<int64_t>(row / 128) * 16384
        + static_cast<int64_t>(row & 31) * 16 + static_cast<int64_t>((row & 127) >> 5) * 4
        + static_cast<int64_t>(word) * 512;
}

template <OutputMode kOutputMode>
__device__ __forceinline__ void zeroPaddingOnce(KernelParams const& p, int t)
{
    if constexpr (kOutputMode == OutputMode::kFp8Block128)
    {
        int const blocksPerGroup = 4 * p.headsPerGroup;
        for (int row = p.numTokens + static_cast<int>(blockIdx.x); row < p.fp8ScaleRows;
             row += static_cast<int>(gridDim.x))
        {
            for (int block = t; block < kHeads * 4; block += 128)
            {
                p.fp8Scale[(block / blocksPerGroup) * p.fp8ScaleGroupStride
                    + (block % blocksPerGroup) * p.fp8ScaleBlockStride + row]
                    = 0.0F;
            }
        }
    }
    else if constexpr (kOutputMode == OutputMode::kMxfp8)
    {
        for (int row = p.numTokens + static_cast<int>(blockIdx.x); row < p.mxfp8ScaleRows;
             row += static_cast<int>(gridDim.x))
        {
            for (int i = t; i < kMxfp8OutputGroups * 32; i += 128)
            {
                *reinterpret_cast<uint32_t*>(
                    p.mxfp8Scale + mxfp8ScaleWordByteOffset(i >> 5, row, i & 31, p.mxfp8ScaleRows))
                    = 0U;
            }
        }
    }
}

template <int kHalf>
__device__ __forceinline__ void storeBf16Half(
    KernelParams const& p, float const (&o)[128], float oScale, int head, int oHalf, int token)
{
    uint16_t* const dst = p.out + static_cast<int64_t>(token) * p.outTokenStride
        + static_cast<int64_t>(head) * p.outHeadStride + 256 * kHalf + 128 * oHalf;
    float2 const s2 = make_float2(oScale, oScale);
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            int const idx = 8 * i + 2 * j;
            w[j] = float2ToBf16x2(mulF32x2(make_float2(o[idx], o[idx + 1]), s2));
        }
        asm volatile("st.global.L1::no_allocate.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst + 8 * i), "r"(w[0]),
                     "r"(w[1]), "r"(w[2]), "r"(w[3])
                     : "memory");
    }
}

template <int kHalf>
__device__ __forceinline__ void storeFp8Half(
    KernelParams const& p, float const (&o)[128], float oScale, int head, int oHalf, int token, float const* cosSin)
{
    uint32_t v[64];
    float2 const s2 = make_float2(oScale, oScale);
#pragma unroll
    for (int j = 0; j < 64; ++j)
    {
        v[j] = float2ToBf16x2(mulF32x2(make_float2(o[2 * j], o[2 * j + 1]), s2));
    }
    storeFp8Block128<kHalf>(p, v, head, oHalf, token, cosSin);
}

//! Write one O half (128 channels = 4 x 32-channel MXFP8 blocks) using the projection's quantizer.
template <int kHalf, bool kContextMx>
__device__ __forceinline__ void storeMxfp8Half(KernelParams const& p, float const (&o)[128], float const (&oMax)[4],
    float oScale, int head, int oHalf, int token, float const* cosSin)
{
    constexpr int kHeadsPerGroup = kHeads / kMxfp8OutputGroups;
    int const group = head / kHeadsPerGroup, headInGroup = head - group * kHeadsPerGroup;
    uint8_t* const dst = p.mxfp8Out + (static_cast<int64_t>(group) * p.numTokens + token) * (kHeadsPerGroup * kDim)
        + headInGroup * kDim + 256 * kHalf + 128 * oHalf;
    float2 const oScale2 = make_float2(oScale, oScale);
    // At K=4096, mxfp8_quantize selects its flush-to-zero V256 kernel from 128 rows.
    // Match its scale and data multiplies without changing attention arithmetic.
    bool const flush = kContextMx && p.numTokens >= 128;
    auto scalePair = [flush](float2 a, float2 b)
    {
        if (flush)
        {
            float2 c;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;"
                : "=l"(reinterpret_cast<uint64_t&>(c))
                : "l"(reinterpret_cast<uint64_t const&>(a)), "l"(reinterpret_cast<uint64_t const&>(b)));
            return c;
        }
        return mulF32x2(a, b);
    };
    uint32_t exponents = 0U;
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        float2 x[16];
#pragma unroll
        for (int e = 0; e < 16; ++e)
        {
            x[e] = bf16PairToFloat2(
                float2ToBf16x2(mulF32x2(make_float2(o[j * 32 + 2 * e], o[j * 32 + 2 * e + 1]), oScale2)));
        }
        bool const doRope = (kHalf == 1) && (oHalf == 1) && (j >= 2);
        float amax = doRope ? 0.0F : __bfloat162float(__float2bfloat16_rn(fabsf(oMax[j] * oScale)));
        if (doRope)
        {
#pragma unroll
            for (int e = 0; e < 16; e += 4)
            {
                float4 const c = __ldg(reinterpret_cast<float4 const*>(cosSin + (j - 2) * 16 + e));
                float4 const sn = __ldg(reinterpret_cast<float4 const*>(cosSin + 32 + (j - 2) * 16 + e));
                float const cs[4] = {c.x, c.y, c.z, c.w}, ss[4] = {sn.x, sn.y, sn.z, sn.w};
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    x[e + k] = bf16PairToFloat2(float2ToBf16x2(inverseRopePair(x[e + k].x, x[e + k].y, cs[k], ss[k])));
                    amax = fmax3f(amax, fabsf(x[e + k].x), fabsf(x[e + k].y));
                }
            }
        }
        float factor;
        uint32_t exponent;
        if constexpr (kContextMx)
        {
            // Match mxfp8_quantize, including its unit multiplier for nonzero blocks with UE8M0 code zero.
            float const scaleMax = flush && amax < 448.0F * 0x1p-126F ? 0.0F : amax;
            factor = mhc::sm103::detail::mxfp8ScaleInv(scaleMax, exponent);
        }
        else
        {
            exponent = mxfp8Exponent(amax, factor);
        }
        exponents |= exponent << (8 * j);
        float2 const factor2 = make_float2(factor, factor);
        uint32_t q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            float2 const a = scalePair(x[2 * i], factor2), b = scalePair(x[2 * i + 1], factor2);
            q[i] = toE4m3x2(a.x, a.y) | (toE4m3x2(b.x, b.y) << 16);
        }
        asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"l"(dst + 32 * j), "r"(q[0]),
                     "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(q[4]), "r"(q[5]), "r"(q[6]), "r"(q[7])
                     : "memory");
    }
    *reinterpret_cast<uint32_t*>(
        p.mxfp8Scale + mxfp8ScaleWordByteOffset(group, token, headInGroup * 4 + 2 * kHalf + oHalf, p.mxfp8ScaleRows))
        = exponents;
}

//! Writes canonical +0.0 bytes and zero scales for decode tokens with lens[t] <= 0.
template <OutputMode kOutputMode>
__device__ __forceinline__ void zeroEmptyToken(KernelParams const& p, int head, int oHalf, int token)
{
    if constexpr (kOutputMode == OutputMode::kBf16)
    {
        uint16_t* const base
            = p.out + static_cast<int64_t>(token) * p.outTokenStride + static_cast<int64_t>(head) * p.outHeadStride;
#pragma unroll
        for (int half = 0; half < 2; ++half)
        {
#pragma unroll
            for (int i = 0; i < 16; ++i)
            {
                asm volatile("st.global.L1::no_allocate.v4.b32 [%0], {0, 0, 0, 0};" ::"l"(
                    base + 256 * half + 128 * oHalf + 8 * i)
                             : "memory");
            }
        }
    }
    else if constexpr (kOutputMode == OutputMode::kMxfp8)
    {
        constexpr int kHeadsPerGroup = kHeads / kMxfp8OutputGroups;
        int const group = head / kHeadsPerGroup, headInGroup = head - group * kHeadsPerGroup;
        uint8_t* const base = p.mxfp8Out + (static_cast<int64_t>(group) * p.numTokens + token) * (kHeadsPerGroup * kDim)
            + headInGroup * kDim;
#pragma unroll
        for (int half = 0; half < 2; ++half)
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                asm volatile(
                    "st.global.v8.b32 [%0], {0, 0, 0, 0, 0, 0, 0, 0};" ::"l"(base + 256 * half + 128 * oHalf + 32 * j)
                    : "memory");
            }
            *reinterpret_cast<uint32_t*>(p.mxfp8Scale
                + mxfp8ScaleWordByteOffset(group, token, headInGroup * 4 + 2 * half + oHalf, p.mxfp8ScaleRows))
                = 0U;
        }
    }
}

template <OutputMode kOutputMode>
__device__ __forceinline__ float const* prefetchCosSin(KernelParams const& p, int oHalf, int token, int lane)
{
    if constexpr (kOutputMode != OutputMode::kBf16)
    {
        if (oHalf == 1)
        {
            float const* const cosSin = p.ropeCosSin + ropePosition(p, token) * 64;
            if (lane < 2)
            {
                asm volatile("prefetch.global.L1 [%0];" ::"l"(cosSin + 32 * lane));
            }
            return cosSin;
        }
    }
    return nullptr;
}

template <OutputMode kOutputMode, int kHalf, bool kContextMx>
__device__ __forceinline__ void loadAndStoreOutputHalf(KernelParams const& p, uint32_t oBase, uint64_t* oEmptyBar,
    float oScale, bool subnormalScale, int head, int oHalf, int token, float const* cosSin)
{
    float o[128];
    float oMax[4] = {};
#pragma unroll
    for (int c = 0; c < 4; ++c)
    {
        if constexpr (kOutputMode == OutputMode::kMxfp8)
        {
            tmemLoadRed32MaxAbs(oBase + 128 * kHalf + 32 * c, o + 32 * c, oMax[c]);
        }
        else
        {
            tmemLoad32(oBase + 128 * kHalf + 32 * c, o + 32 * c);
        }
    }
    tmemLoadWait();
    tcFenceBefore();
    mbarArrive(oEmptyBar);
    if (__any_sync(0xFFFFFFFFU, subnormalScale))
    {
        if (subnormalScale)
        {
            // Pure-FP32 exponent split: oScale was pre-boosted by 2^64 to stay normal; multiply by o[i] first, then
            // shift back by 2^-64 so large V (e.g. V=448, sink=90) brings normal BF16/MXFP8 outputs back intact.
            float2 const s2 = make_float2(oScale, oScale);
            float2 const sh2 = make_float2(0x1p-64F, 0x1p-64F);
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                oMax[c] = (oMax[c] * fabsf(oScale)) * 0x1p-64F;
#pragma unroll
                for (int i = 0; i < 32; i += 2)
                {
                    float2 const v = mulF32x2(mulF32x2(make_float2(o[32 * c + i], o[32 * c + i + 1]), s2), sh2);
                    o[32 * c + i] = v.x;
                    o[32 * c + i + 1] = v.y;
                }
            }
            oScale = 1.0F;
        }
    }
    if constexpr (kOutputMode == OutputMode::kBf16)
    {
        storeBf16Half<kHalf>(p, o, oScale, head, oHalf, token);
    }
    else if constexpr (kOutputMode == OutputMode::kFp8Block128)
    {
        storeFp8Half<kHalf>(p, o, oScale, head, oHalf, token, cosSin);
    }
    else
    {
        storeMxfp8Half<kHalf, kContextMx>(p, o, oMax, oScale, head, oHalf, token, cosSin);
    }
}

template <OutputMode kOutputMode, bool kContextMx = false, typename SmemT>
__device__ __forceinline__ void finalizeAndStoreOutput(SmemT& sm, KernelParams const& p, uint32_t oBase, int statsSlot,
    int statsPar, int pvSlot, int pvPar, uint64_t* oEmpty0, uint64_t* oEmpty1, float bmm1Nat, float bmm2, float sinkNat,
    int head, int oHalf, int token, int lane, bool prefetchEarly)
{
    float const* cosSin = prefetchEarly ? prefetchCosSin<kOutputMode>(p, oHalf, token, lane) : nullptr;
    mbarWait(&sm.statsFull[statsSlot], statsPar);
    float const l = sm.rowSum[statsSlot][head] + sm.rowSum[statsSlot][head + 64];
    float const mRaw = sm.rowMaxFinal[statsSlot][head];
    mbarArrive(&sm.statsEmpty[statsSlot]);

    float oScale = 0.0F;
    bool subnormalScale = false;
    if constexpr (kContextMx)
    {
        // Preserve the BF16 context path's separate FP32 rounding of scaled scores and sinks.
        float const m = __fmul_rn(mRaw, __ldg(p.bmm1Scale + 1));
        oScale = bmm2 / (l + kPScale * exp2Approx(__fmul_rn(sinkNat, kLog2e) - m));
    }
    else if (p.attnSinks == nullptr)
    {
        oScale = (l > 0.0F) ? (bmm2 / l) : (isnan(l) ? NAN : 0.0F);
    }
    else
    {
        // Pure-FP32 fused gap avoids both log2 pre-rounding and FP64 stalls.
        float const gapLog2 = fmaf(mRaw, bmm1Nat, -sinkNat) * kLog2e;
        if (gapLog2 >= 0.0F)
        {
            float const denom = l + kPScale * exp2Approx(-gapLog2);
            oScale = (denom > 0.0F) ? (bmm2 / denom) : (isnan(denom) ? NAN : 0.0F);
        }
        else if (gapLog2 < -100.0F)
        {
            // Combine bmm2's power-of-two exponent with gapLog2 before exp2Approx so large bmm2 (e.g. 2^100) recovers
            // subnormal sink weights (e.g. sink = 200*ln(2)); keep a +64 pre-boost if combined gain is still < 2^-100.
            int bmm2Exp = 0;
            float const bmm2Mant = frexpf(bmm2, &bmm2Exp);
            float const combLog2 = gapLog2 + static_cast<float>(bmm2Exp);
            if (combLog2 < -100.0F)
            {
                oScale = (bmm2Mant * exp2Approx(combLog2 + 64.0F)) * (1.0F / kPScale);
                subnormalScale = (oScale != 0.0F && isfinite(oScale));
            }
            else
            {
                oScale = (bmm2Mant * exp2Approx(combLog2)) * (1.0F / kPScale);
            }
        }
        else
        {
            float const pvWeight = exp2Approx(gapLog2);
            float const denom = l * pvWeight + kPScale;
            oScale = (denom > 0.0F) ? ((bmm2 * pvWeight) / denom) : (isnan(denom) ? NAN : 0.0F);
        }
    }

    mbarWait(&sm.pvDone[pvSlot][0], pvPar);
    tcFenceAfter();
    loadAndStoreOutputHalf<kOutputMode, 0, kContextMx>(
        p, oBase, oEmpty0, oScale, subnormalScale, head, oHalf, token, cosSin);

    if (!prefetchEarly)
    {
        cosSin = prefetchCosSin<kOutputMode>(p, oHalf, token, lane);
    }
    mbarWait(&sm.pvDone[pvSlot][1], pvPar);
    tcFenceAfter();
    loadAndStoreOutputHalf<kOutputMode, 1, kContextMx>(
        p, oBase, oEmpty1, oScale, subnormalScale, head, oHalf, token, cosSin);
}

__device__ __forceinline__ bool pushNextToken(SharedStorageHalfRing& sm, KernelParams const& p, int pushItem)
{
    int const qi = pushItem & (kTokQueue - 1);
    if (pushItem >= kTokQueue)
    {
        mbarWait(&sm.tokEmpty[qi], ((pushItem >> kTokQueueShift) - 1) & 1);
    }
    int const tok = static_cast<int>(blockIdx.x) + pushItem * static_cast<int>(gridDim.x);
    bool const valid = tok < p.numTokens;
    sm.tokId[qi] = valid ? tok : p.numTokens;
    sm.tokKeys[qi] = valid ? tokenKeyCount<true>(p, tok) : 0;
    mbarArrive(&sm.tokFull[qi]);
    return valid;
}

template <bool kRelease = true, bool kSyncWarp = true>
__device__ __forceinline__ void waitToken(SharedStorageHalfRing& sm, int item, int& tok, int& keys, bool releaseLeader)
{
    int const qi = item & (kTokQueue - 1);
    mbarWait(&sm.tokFull[qi], (item >> kTokQueueShift) & 1);
    tok = sm.tokId[qi];
    keys = sm.tokKeys[qi];
    if constexpr (kRelease)
    {
        if constexpr (kSyncWarp)
        {
            __syncwarp();
        }
        if (releaseLeader)
        {
            mbarArrive(&sm.tokEmpty[qi]);
        }
    }
}

__device__ __forceinline__ void rescaleStepExact(
    SharedStorageHalfRing& sm, uint32_t oBase, int head, int g, int& ag, int& r)
{
    int const asb = ag & 1;
    mbarWait(&sm.alphaFull[asb], (ag >> 1) & 1);
    float const a = sm.alpha[asb][head];
    bool const rescale = __any_sync(0xFFFFFFFFU, a != 1.0F);
    mbarArrive(&sm.alphaEmpty[asb]);
    ++ag;
    if (rescale)
    {
        float2 const a2 = make_float2(a, a);
#pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            mbarWait(&sm.pvDone[(g - 1) & 1][h], ((g - 1) >> 1) & 1);
            tcFenceAfter();
#pragma unroll
            for (int c0 = 0; c0 < 128; c0 += 64)
            {
                float o[64];
                tmemLoad32(oBase + 128 * h + c0, o);
                tmemLoad32(oBase + 128 * h + c0 + 32, o + 32);
                tmemLoadWait();
#pragma unroll
                for (int j = 0; j < 64; j += 2)
                {
                    float2 const v = mulF32x2(make_float2(o[j], o[j + 1]), a2);
                    o[j] = v.x;
                    o[j + 1] = v.y;
                }
                tmemStore32(oBase + 128 * h + c0, o);
                tmemStore32(oBase + 128 * h + c0 + 32, o + 32);
            }
            tmemStoreWait();
            tcFenceBefore();
            mbarArrive(&sm.oReady[r & 1][h]);
        }
        ++r;
    }
    else
    {
        mbarArrive(&sm.oReady[r & 1][0]);
        mbarArrive(&sm.oReady[r & 1][1]);
        ++r;
        mbarWait(&sm.pvDone[(g - 1) & 1][0], ((g - 1) >> 1) & 1);
        mbarWait(&sm.pvDone[(g - 1) & 1][1], ((g - 1) >> 1) & 1);
    }
}

//! Exact FP32 softmax row-extremum reduction (max for non-negative scale via tcgen05.ld.red, min for negative scale).
__device__ __forceinline__ float exactRowMax64(float s[64], float mA, float mB, int valid, bool negScale)
{
    if (negScale)
    {
        float m0 = INFINITY, m1 = INFINITY, m2 = INFINITY, m3 = INFINITY;
#pragma unroll
        for (int j = 0; j < 64; j += 4)
        {
            s[j + 0] = j + 0 < valid ? s[j + 0] : INFINITY;
            s[j + 1] = j + 1 < valid ? s[j + 1] : INFINITY;
            s[j + 2] = j + 2 < valid ? s[j + 2] : INFINITY;
            s[j + 3] = j + 3 < valid ? s[j + 3] : INFINITY;
            m0 = fminf(m0, s[j + 0]);
            m1 = fminf(m1, s[j + 1]);
            m2 = fminf(m2, s[j + 2]);
            m3 = fminf(m3, s[j + 3]);
        }
        return fminf(fminf(m0, m1), fminf(m2, m3));
    }
    if (valid < 64)
    {
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 64; j += 4)
        {
            s[j + 0] = j + 0 < valid ? s[j + 0] : -INFINITY;
            s[j + 1] = j + 1 < valid ? s[j + 1] : -INFINITY;
            s[j + 2] = j + 2 < valid ? s[j + 2] : -INFINITY;
            s[j + 3] = j + 3 < valid ? s[j + 3] : -INFINITY;
            m0 = fmaxf(m0, s[j + 0]);
            m1 = fmaxf(m1, s[j + 1]);
            m2 = fmaxf(m2, s[j + 2]);
            m3 = fmaxf(m3, s[j + 3]);
        }
        return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    }
    return fmaxf(mA, mB);
}

//! Exact FP32 exp2 + E4M3 P store (kPScale = 448.0). Uses a compact single-FMA fast path for normal full blocks and
//! a centered/masked fallback when partial, negative-scale, overflowing scaleLog2, or |mNew * scaleLog2| >= 64.
template <bool kSlowPath>
__device__ __forceinline__ float exactSoftmaxWritePImpl(float const s[64], float bmm1Nat, float scaleLog2,
    float mNewRaw, float mNewScaled, int valid, uint8_t* pRow, int keyHalf, int hSwiz)
{
    float2 const scale2 = make_float2(scaleLog2, scaleLog2);
    float const bias = kSlowPath ? -mNewRaw : (kLog2PScale - mNewScaled);
    float2 const bias2 = make_float2(bias, bias);
    float2 const log2PScale2 = make_float2(kLog2PScale, kLog2PScale);
    bool const infLog2Scale = kSlowPath && !isfinite(scaleLog2) && isfinite(bmm1Nat);
    float2 sums = make_float2(0.0F, 0.0F);
#pragma unroll
    for (int blk = 0; blk < 4; ++blk)
    {
        uint32_t pk[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            int const j = blk * 16 + q * 4;
            float2 x01, x23;
            if constexpr (kSlowPath)
            {
                if (infLog2Scale)
                {
                    x01 = make_float2((s[j + 0] == mNewRaw) ? kLog2PScale : -INFINITY,
                        (s[j + 1] == mNewRaw) ? kLog2PScale : -INFINITY);
                    x23 = make_float2((s[j + 2] == mNewRaw) ? kLog2PScale : -INFINITY,
                        (s[j + 3] == mNewRaw) ? kLog2PScale : -INFINITY);
                }
                else
                {
                    x01 = fmaF32x2(addF32x2(make_float2(s[j + 0], s[j + 1]), bias2), scale2, log2PScale2);
                    x23 = fmaF32x2(addF32x2(make_float2(s[j + 2], s[j + 3]), bias2), scale2, log2PScale2);
                }
            }
            else
            {
                x01 = fmaF32x2(make_float2(s[j + 0], s[j + 1]), scale2, bias2);
                x23 = fmaF32x2(make_float2(s[j + 2], s[j + 3]), scale2, bias2);
            }
            float p0 = exp2Approx(minNaN(x01.x, kLog2PScale));
            float p1 = exp2Approx(minNaN(x01.y, kLog2PScale));
            float p2 = exp2Approx(minNaN(x23.x, kLog2PScale));
            float p3 = exp2Approx(minNaN(x23.y, kLog2PScale));
            if constexpr (kSlowPath)
            {
                p0 = (j + 0 < valid) ? p0 : 0.0F;
                p1 = (j + 1 < valid) ? p1 : 0.0F;
                p2 = (j + 2 < valid) ? p2 : 0.0F;
                p3 = (j + 3 < valid) ? p3 : 0.0F;
            }
            sums = addF32x2(sums, addF32x2(make_float2(p0, p2), make_float2(p1, p3)));
            pk[q] = toE4m3x2(p0, p1) | (toE4m3x2(p2, p3) << 16);
        }
        int const unit = keyHalf * 4 + blk;
        *reinterpret_cast<uint4*>(pRow + ((unit ^ hSwiz) * 16)) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    }
    return sums.x + sums.y;
}

__device__ __forceinline__ float exactSoftmaxWriteP(float const s[64], float bmm1Nat, float scaleLog2, float mNewRaw,
    int valid, bool negScale, uint8_t* pRow, int keyHalf, int hSwiz)
{
    float const mNewScaled = mNewRaw * scaleLog2;
    if (__all_sync(0xFFFFFFFFU, valid == 64 && !negScale && isfinite(scaleLog2) && fabsf(mNewScaled) < 64.0F))
    {
        return exactSoftmaxWritePImpl<false>(s, bmm1Nat, scaleLog2, mNewRaw, mNewScaled, 64, pRow, keyHalf, hSwiz);
    }
    return exactSoftmaxWritePImpl<true>(s, bmm1Nat, scaleLog2, mNewRaw, mNewScaled, valid, pRow, keyHalf, hSwiz);
}

template <typename SmemT>
__device__ __forceinline__ float loadSAndReduceMax(SmemT& sm, uint32_t tmemBase, uint32_t laneOffset, int sb, int par,
    int valid, bool negScale, int t, int warp, float s[64])
{
    mbarWait(&sm.sFull[sb], par);
    tcFenceAfter();
    float const mA = tmemLoadRed32Max(tmemBase + laneOffset + kTmemS + 64 * sb, s);
    float const mB = tmemLoadRed32Max(tmemBase + laneOffset + kTmemS + 64 * sb + 32, s + 32);
    tmemLoadWait();
    tcFenceBefore();
    mbarArrive(&sm.sEmpty[sb]);

    float const mx = exactRowMax64(s, mA, mB, valid, negScale);
    sm.rowMax[sb][t] = mx;
    namedBarrierSync(kSoftmaxBarrier + (warp & 1), 64);
    float const peer = sm.rowMax[sb][t ^ 64];
    return negScale ? fminf(mx, peer) : fmaxf(mx, peer);
}

//! Each producer warp verifies all 126 retained rows, including noncontiguous page transitions.
__device__ __forceinline__ bool shiftedWindow(int4 prev, int4 rows, int lane)
{
    int const x = __shfl_down_sync(0xFFFFFFFFU, prev.x, 1);
    int const y = __shfl_down_sync(0xFFFFFFFFU, prev.y, 1);
    return __all_sync(
        0xFFFFFFFFU, rows.x == prev.z && rows.y == prev.w && (lane == 31 || (rows.z == x && rows.w == y)));
}

#endif // CSA2_SPARSE_MLA_SM103_ARCH_SUPPORTED

} // namespace sm103Detail

// ============================================================================================================
// KERNEL 1: SM103 Exact-Softmax Half-Slot Ring Kernel (Decode gen_fmha: 12w PACE=1 & 10w PACE=2, launch-local)
// ============================================================================================================
template <OutputMode kOutputMode, bool kWide12w>
__global__ void __launch_bounds__((kWide12w ? 768 : 640), 1)
    csa2Sm103HalfRingKernel(__grid_constant__ CUtensorMap const tmapBank, __grid_constant__ CUtensorMap const tmapQ,
        __grid_constant__ CUtensorMap const tmapTile, __grid_constant__ KernelParams const p)
{
#if defined(CSA2_SPARSE_MLA_SM103_ARCH_SUPPORTED)
    using namespace sm103Detail;
    constexpr int kProdWarps = kWide12w ? 12 : 10;
    constexpr uint32_t kSmRegs = kWide12w ? 112U : 128U;
    constexpr uint32_t kEpiRegs = kWide12w ? 192U : 184U;
    constexpr uint32_t kCtrlRegs = 32U;
    constexpr uint32_t kProdRegs = kWide12w ? 48U : 56U;
    // Empty decode tokens bypass QK/PV/softmax, so one leader per consumer warp arrives on tokEmpty.
    constexpr uint32_t kTokEmptyArrivals = 10U + kProdWarps;
    static_assert(
        (kWide12w ? (kSmRegs + kEpiRegs + kCtrlRegs + 3U * kProdRegs) : (kSmRegs + kEpiRegs + 3U * kProdRegs)) <= 480U,
        "CTA register budget exceeded");

    extern __shared__ __align__(1024) uint8_t smemRaw[];
    SharedStorageHalfRing& sm
        = *reinterpret_cast<SharedStorageHalfRing*>(smemRaw + ((1024U - (smemAddress(smemRaw) & 1023U)) & 1023U));
    int const tid = threadIdx.x;
    int const warp = tid / 32;
    int const lane = tid % 32;

    if (tid == 0)
    {
        for (int i = 0; i < kNumHalfSlots; ++i)
        {
            mbarInit(&sm.halfFull[i][0], 1);
            mbarInit(&sm.halfFull[i][1], kProdWarps);
            mbarInit(&sm.halfEmpty[i], 1);
        }
        initCommonMbars(sm);
        for (int i = 0; i < 2; ++i)
        {
            mbarInit(&sm.alphaFull[i], 128);
            mbarInit(&sm.alphaEmpty[i], 128);
            mbarInit(&sm.oReady[i][0], 128);
            mbarInit(&sm.oReady[i][1], 128);
            mbarInit(&sm.oEmpty[i], 128);
        }
        for (int i = 0; i < kTokQueue; ++i)
        {
            mbarInit(&sm.tokFull[i], 1);
            mbarInit(&sm.tokEmpty[i], kTokEmptyArrivals);
            if constexpr (kWide12w)
            {
                mbarInit(&sm.prodReq[i], 1);
            }
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    uint32_t const tmemBase = allocTmemAndSync(sm, tid, warp, kWide12w ? 32 * 12 : 32 * 9, tmapBank, tmapQ, tmapTile);

    if (warp < 4)
    {
        setMaxRegistersInc<kSmRegs>();
        int const t = tid, head = t & 63, keyHalf = t >> 6, pRowOff = (head >> 3) * 1024 + (head & 7) * 128,
                  hSwiz = head & 7;
        uint32_t const laneOffset = static_cast<uint32_t>(32 * warp) << 16;
        float const bmm1Nat = __ldg(p.bmm1Scale);
        float const scaleLog2 = __ldg(p.bmm1Scale + 1);
        bool const negScale = (scaleLog2 < 0.0F) || (scaleLog2 == 0.0F && bmm1Nat < 0.0F);
        int g = 0, ag = 0, nzItem = 0;
        for (int item = 0;; ++item)
        {
            int token, keys;
            waitToken<true>(sm, item, token, keys, lane == 0);
            if (token >= p.numTokens)
            {
                break;
            }
            int const blocks = blockCount(keys);
            if (blocks == 0)
            {
                continue;
            }
            float mRunRaw = negScale ? INFINITY : -INFINITY, lRun = 0.0F;
            for (int k = 0; k < blocks; ++k, ++g)
            {
                int const sb = g & 1;
                int const valid = max(0, min(64, keys - k * kBlockKeys - keyHalf * 64));
                float s[64];
                float const mxRaw
                    = loadSAndReduceMax(sm, tmemBase, laneOffset, sb, (g >> 1) & 1, valid, negScale, t, warp, s);

                float mNewRaw = mxRaw;
                if (k > 0)
                {
                    mNewRaw = negScale ? fminf(mRunRaw, mxRaw) : fmaxf(mRunRaw, mxRaw);
                    float const alpha = (!isfinite(scaleLog2) && isfinite(bmm1Nat))
                        ? ((mRunRaw == mNewRaw) ? 1.0F : 0.0F)
                        : exp2Approx((mRunRaw - mNewRaw) * scaleLog2);
                    lRun *= alpha;
                    int const asb = ag & 1;
                    if (ag >= 2)
                    {
                        mbarWait(&sm.alphaEmpty[asb], ((ag >> 1) - 1) & 1);
                    }
                    if (keyHalf == 0)
                    {
                        sm.alpha[asb][head] = alpha;
                    }
                    mbarArrive(&sm.alphaFull[asb]);
                    ++ag;
                }
                if (g >= 2)
                {
                    mbarWait(&sm.pEmpty[sb], ((g >> 1) - 1) & 1);
                }
                lRun += exactSoftmaxWriteP(
                    s, bmm1Nat, scaleLog2, mNewRaw, valid, negScale, sm.p[sb] + pRowOff, keyHalf, hSwiz);
                fenceProxyAsyncSmem();
                mbarArrive(&sm.pFull[sb]);
                mRunRaw = mNewRaw;
            }
            publishRowStats(
                sm.rowSum, sm.rowMaxFinal, sm.statsEmpty, sm.statsFull, nzItem, t, head, keyHalf, lRun, mRunRaw);
            ++nzItem;
        }
    }
    else if (warp < 8)
    {
        setMaxRegistersInc<kEpiRegs>();
        int const t = tid - 128, head = t & 63, oHalf = t >> 6;
        uint32_t const oBase = tmemBase + (static_cast<uint32_t>(32 * (warp - 4)) << 16) + kTmemO;
        float const bmm1Nat = __ldg(p.bmm1Scale);
        float const bmm2 = __ldg(p.bmm2Scale);
        float const sinkNat = p.attnSinks != nullptr ? __ldg(p.attnSinks + head) : -INFINITY;
        zeroPaddingOnce<kOutputMode>(p, t);

        int g = 0, ag = 0, r = 0, nzItem = 0;
        for (int item = 0;; ++item)
        {
            int token, keys;
            waitToken<false>(sm, item, token, keys, false);
            if (token >= p.numTokens)
            {
                break;
            }
            int const blocks = blockCount(keys);
            if (blocks == 0)
            {
                zeroEmptyToken<kOutputMode>(p, head, oHalf, token);
            }
            else
            {
                ++g;
                for (int k = 1; k < blocks; ++k, ++g)
                {
                    rescaleStepExact(sm, oBase, head, g, ag, r);
                }
                int const gLast = g - 1;
                finalizeAndStoreOutput<kOutputMode>(sm, p, oBase, nzItem & 1, (nzItem >> 1) & 1, gLast & 1,
                    (gLast >> 1) & 1, &sm.oEmpty[0], &sm.oEmpty[1], bmm1Nat, bmm2, sinkNat, head, oHalf, token, lane,
                    false);
                ++nzItem;
            }
            __syncwarp();
            if (lane == 0)
            {
                mbarArrive(&sm.tokEmpty[item & (kTokQueue - 1)]);
            }
        }
    }
    else
    {
        if constexpr (kWide12w)
        {
            if (warp < 12)
            {
                setMaxRegistersDec<kCtrlRegs>();
            }
            else
            {
                setMaxRegistersDec<kProdRegs>();
            }
        }
        else
        {
            setMaxRegistersDec<kProdRegs>();
        }

        if (warp == 8)
        {
            if (electOne())
            {
                int hSlot = 0, g = 0;
                uint32_t hPar = 0;
                auto advH = [&]()
                {
                    if (++hSlot == kNumHalfSlots)
                    {
                        hSlot = 0;
                        hPar ^= 1U;
                    }
                };
                for (int item = 0;; ++item)
                {
                    int token, keys;
                    waitToken<true, false>(sm, item, token, keys, true);
                    if (token >= p.numTokens)
                    {
                        break;
                    }
                    int const blocks = blockCount(keys);
                    if (blocks == 0)
                    {
                        continue;
                    }
                    uint32_t const qAddr = smemAddress(sm.half[hSlot]);
#pragma unroll
                    for (int half = 0; half < 2; ++half)
                    {
                        mbarWait(&sm.halfFull[hSlot][half], hPar);
                        tcFenceAfter();
                        copyQChunkToTmem(tmemBase, qAddr, 2 * half);
                        copyQChunkToTmem(tmemBase, qAddr, 2 * half + 1);
                    }
                    tcCommit(&sm.halfEmpty[hSlot]);
                    advH();

                    for (int k = 0; k < blocks; ++k, ++g)
                    {
                        int const sb = g & 1;
                        mbarWait(&sm.sEmpty[sb], ((g >> 1) & 1) ^ 1);
#pragma unroll
                        for (int halfIdx = 0; halfIdx < 2; ++halfIdx)
                        {
                            uint32_t const kAddr = smemAddress(sm.half[hSlot]);
#pragma unroll
                            for (int sub = 0; sub < 2; ++sub)
                            {
                                mbarWait(&sm.halfFull[hSlot][sub], hPar);
                                tcFenceAfter();
                                issueQkBlock(tmemBase, sb, (2 * halfIdx + sub) * 32U, kAddr + sub * kKvChunkBytes);
                            }
                            advH();
                        }
                        tcCommit(&sm.sFull[sb]);
                    }
                }
            }
        }
        else if (warp == (kWide12w ? 9 : 12))
        {
            if (electOne())
            {
                int hSlot = 0, g = 0, r = 0, nzItem = 0;
                for (int item = 0;; ++item)
                {
                    int token, keys;
                    waitToken<true, false>(sm, item, token, keys, true);
                    if (token >= p.numTokens)
                    {
                        break;
                    }
                    int const blocks = blockCount(keys);
                    if (blocks == 0)
                    {
                        continue;
                    }
                    hSlot = (hSlot + 1 == kNumHalfSlots) ? 0 : (hSlot + 1);
                    for (int k = 0; k < blocks; ++k, ++g)
                    {
                        int const sb = g & 1;
                        bool const first = (k == 0);
                        mbarWait(&sm.pFull[sb], (g >> 1) & 1);
                        uint32_t const pAddress = smemAddress(sm.p[sb]);
#pragma unroll
                        for (int h = 0; h < 2; ++h)
                        {
                            if (first)
                            {
                                if (nzItem > 0)
                                {
                                    mbarWait(&sm.oEmpty[h], (nzItem - 1) & 1);
                                }
                            }
                            else
                            {
                                mbarWait(&sm.oReady[r & 1][h], (r >> 1) & 1);
                            }
                            tcFenceAfter();
                            issuePvHalf(tmemBase, h, pAddress, smemAddress(sm.half[hSlot]), first);
                            tcCommit(&sm.pvDone[sb][h]);
                            tcCommit(&sm.halfEmpty[hSlot]);
                            hSlot = (hSlot + 1 == kNumHalfSlots) ? 0 : (hSlot + 1);
                        }
                        r += first ? 0 : 1;
                        tcCommit(&sm.pEmpty[sb]);
                    }
                    ++nzItem;
                }
            }
        }
        else if (kWide12w && warp < 12)
        {
            if (warp == 10 && lane == 0)
            {
                for (int pushItem = 0;; ++pushItem)
                {
                    if (pushItem >= kPace12w)
                    {
                        int const reqIdx = pushItem - kPace12w;
                        mbarWait(&sm.prodReq[reqIdx & (kTokQueue - 1)], (reqIdx >> kTokQueueShift) & 1);
                    }
                    if (!pushNextToken(sm, p, pushItem))
                    {
                        break;
                    }
                }
            }
        }
        else
        {
            int const pw = kWide12w ? (warp - 12) : (warp < 12 ? warp - 9 : warp - 10);
            bool const isP0 = (pw == 0 && lane == 0);
            int const gatherIdx = lane * kProdWarps + pw;
            int pushItem = 0, hState = 0;
            auto pushOneSync = [&]()
            {
                if constexpr (!kWide12w)
                {
                    if (isP0 && pushItem >= 0)
                    {
                        pushItem = pushNextToken(sm, p, pushItem) ? (pushItem + 1) : -1;
                    }
                }
            };
            if constexpr (!kWide12w)
            {
                for (int i = 0; i < kPace10w; ++i)
                {
                    pushOneSync();
                }
            }
            auto advHalf
                = [&]() { hState = ((hState & 7) == (kNumHalfSlots - 1)) ? ((hState & 8) ^ 8) : (hState + 1); };
            auto advanceNonEmpty = [&](int& curItem, int& curTok, int& curKeys)
            {
                while (true)
                {
                    waitToken<true>(sm, curItem, curTok, curKeys, lane == 0);
                    if (curTok >= p.numTokens || blockCount(curKeys) > 0)
                    {
                        break;
                    }
                    if constexpr (kWide12w)
                    {
                        if (isP0)
                        {
                            mbarArrive(&sm.prodReq[curItem & (kTokQueue - 1)]);
                        }
                    }
                    else
                    {
                        pushOneSync();
                    }
                    ++curItem;
                }
            };

            int item = 0, token = p.numTokens, keys = 0;
            advanceNonEmpty(item, token, keys);
            if (token < p.numTokens)
            {
                int k = 0;
                int4 rows = loadBankRows(p, token, 0, keys, lane);
                while (token < p.numTokens)
                {
                    int const blocks = blockCount(keys);
                    if constexpr (kWide12w)
                    {
                        if (k == 0 && isP0)
                        {
                            mbarArrive(&sm.prodReq[item & (kTokQueue - 1)]);
                        }
                    }
                    // Single-step non-blocking lookahead: peek only item + 1 without pushing new items, so non-empty
                    // next tokens overlap index loads with the final KV TMA while empty runs defer skipping until
                    // after the final KV TMA is issued (guaranteeing tokEmpty[item & 15] can always complete).
                    int nextToken = token, nextKeys = keys, nextItem = item, nextK = k + 1;
                    bool nextIsEmpty = false;
                    if (nextK == blocks)
                    {
                        nextItem = item + 1;
                        nextK = 0;
                        waitToken<true>(sm, nextItem, nextToken, nextKeys, lane == 0);
                        nextIsEmpty = (nextToken < p.numTokens && blockCount(nextKeys) == 0);
                    }
                    int4 const nextRows = (!nextIsEmpty && nextToken < p.numTokens)
                        ? loadBankRows(p, nextToken, nextK, nextKeys, lane)
                        : make_int4(0, 0, 0, 0);
                    if (k == 0)
                    {
                        int const hs = hState & 7;
                        mbarWait(&sm.halfEmpty[hs], static_cast<uint32_t>((hState >> 3) & 1) ^ 1U);
                        __syncwarp();
                        if (pw != 0 && lane == 0)
                        {
                            mbarArrive(&sm.halfFull[hs][1]);
                        }
                        if (isP0)
                        {
                            mbarArriveExpectTx(&sm.halfFull[hs][0], 2 * kQChunkBytes);
                            mbarArriveExpectTx(&sm.halfFull[hs][1], 2 * kQChunkBytes);
                            uint64_t const qPolicy = l2EvictFirstPolicy();
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                            {
                                tmaLoad3dHint(&tmapQ, &sm.halfFull[hs][c >> 1], sm.half[hs] + c * kQChunkBytes, 128 * c,
                                    0, token, qPolicy);
                            }
                            pushOneSync();
                        }
                        advHalf();
                    }

                    int base = 0;
                    bool const contiguous = sanitizeAndCheckContiguous(rows, p.bankRows, lane, base);
                    int const rg = gatherIdx & 31;
                    rows = make_int4(__shfl_sync(0xFFFFFFFFU, rows.x, rg), __shfl_sync(0xFFFFFFFFU, rows.y, rg),
                        __shfl_sync(0xFFFFFFFFU, rows.z, rg), __shfl_sync(0xFFFFFFFFU, rows.w, rg));

#pragma unroll
                    for (int halfIdx = 0; halfIdx < 2; ++halfIdx)
                    {
                        int const hs = hState & 7;
                        mbarWait(&sm.halfEmpty[hs], static_cast<uint32_t>((hState >> 3) & 1) ^ 1U);
                        __syncwarp();
                        if (isP0)
                        {
                            mbarArriveExpectTx(&sm.halfFull[hs][0], kKvChunkBytes);
                            mbarArriveExpectTx(&sm.halfFull[hs][1], kKvChunkBytes);
                        }
                        if (pw != 0 && lane == 0)
                        {
                            mbarArrive(&sm.halfFull[hs][1]);
                        }
                        if (contiguous)
                        {
                            if (pw == 0 && lane < 2)
                            {
                                tmaLoad2d(&tmapTile, &sm.halfFull[hs][lane], sm.half[hs] + lane * kKvChunkBytes,
                                    (2 * halfIdx + lane) * 128, base);
                            }
                        }
                        else if (gatherIdx < 64)
                        {
                            int const subCh = gatherIdx >> 5;
                            tmaGather4(&tmapBank, &sm.halfFull[hs][subCh],
                                sm.half[hs] + subCh * kKvChunkBytes + rg * 512, (2 * halfIdx + subCh) * 128, rows);
                        }
                        advHalf();
                    }

                    if (!nextIsEmpty)
                    {
                        token = nextToken;
                        k = nextK;
                        keys = nextKeys;
                        item = nextItem;
                        rows = nextRows;
                    }
                    else
                    {
                        if constexpr (kWide12w)
                        {
                            if (isP0)
                            {
                                mbarArrive(&sm.prodReq[nextItem & (kTokQueue - 1)]);
                            }
                        }
                        else
                        {
                            pushOneSync();
                        }
                        item = nextItem + 1;
                        advanceNonEmpty(item, token, keys);
                        if (token < p.numTokens)
                        {
                            k = 0;
                            rows = loadBankRows(p, token, 0, keys, lane);
                        }
                    }
                }
            }
        }
    }

    deallocTmem(warp, tmemBase);
    pdlLaunchDependents();
#else
    asm volatile("trap;");
#endif
}

// ============================================================================================================
// KERNEL 2: SM103 Exact-Softmax Static 2-Epilogue-WG SWA-128 Kernel (maxKeys <= 128, 512t)
// ============================================================================================================
template <OutputMode kOutputMode, bool kZeroOnEmpty, bool kRing = false>
__global__ void __launch_bounds__(512, 1)
    csa2Sm103Swa2EpiKernel(__grid_constant__ CUtensorMap const tmapBank, __grid_constant__ CUtensorMap const tmapQ,
        __grid_constant__ CUtensorMap const tmapTile, __grid_constant__ KernelParams const p)
{
#if defined(CSA2_SPARSE_MLA_SM103_ARCH_SUPPORTED)
    using namespace sm103Detail;
    extern __shared__ __align__(1024) uint8_t smemRaw[];
    SharedStorageSwa& sm
        = *reinterpret_cast<SharedStorageSwa*>(smemRaw + ((1024U - (smemAddress(smemRaw) & 1023U)) & 1023U));
    int const tid = threadIdx.x;
    int const warp = tid / 32;
    int const lane = tid % 32;

    constexpr bool kContextMx = !kZeroOnEmpty && kOutputMode == OutputMode::kMxfp8;
    constexpr int kStride = kRing ? kRingStride : kKvChunkBytes;
    // Each CTA owns a disjoint interval. No work counter or graph-time reset is necessary.
    int const first = kRing ? static_cast<int>(static_cast<int64_t>(p.numTokens) * blockIdx.x / gridDim.x)
                            : static_cast<int>(blockIdx.x);
    int const end
        = kRing ? static_cast<int>(static_cast<int64_t>(p.numTokens) * (blockIdx.x + 1) / gridDim.x) : p.numTokens;
    int const step = kRing ? 1 : static_cast<int>(gridDim.x);
    auto kvWindow = [&](int slot, int item)
    {
        if constexpr (kRing)
        {
            return sm.slot + 4 * kQChunkBytes + (slot - 1) * 4 * kStride + (item % kSwaChunk / 2) * 256;
        }
        return sm.slot + slot * kSlotBytes;
    };

    if (tid == 0)
    {
        for (int i = 0; i < kNumSlots; ++i)
        {
            for (int c = 0; c < 4; ++c)
            {
                mbarInit(&sm.slotFull[i][c], c == 3 ? 2 : 1);
            }
            mbarInit(&sm.slotEmpty[i], 1);
        }
        initCommonMbars(sm);
        for (int i = 0; i < 2; ++i)
        {
            mbarInit(&sm.oEmpty[i][0], 128);
            mbarInit(&sm.oEmpty[i][1], 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    uint32_t const tmemBase = allocTmemAndSync(sm, tid, warp, 32 * 14, tmapBank, tmapQ, tmapTile);

    if (warp < 4)
    {
        setMaxRegistersDec<120>();
        int const t = tid, head = t & 63, keyHalf = t >> 6;
        uint32_t const laneOffset = static_cast<uint32_t>(32 * warp) << 16;
        float const bmm1Nat = __ldg(p.bmm1Scale);
        float const scaleLog2 = __ldg(p.bmm1Scale + 1);
        bool const negScale = (scaleLog2 < 0.0F) || (scaleLog2 == 0.0F && bmm1Nat < 0.0F);
        int const pRowOff = (head >> 3) * 1024 + (head & 7) * 128, hSwiz = head & 7;
        int item = 0;
        for (int token = first; token < end; token += step)
        {
            int const keys = tokenKeyCount<kZeroOnEmpty>(p, token);
            if (keys == 0)
            {
                continue;
            }
            int const sb = item & 1;
            int valid = keys - keyHalf * 64;
            valid = valid < 0 ? 0 : (valid > 64 ? 64 : valid);
            float s[64];
            float const mxRaw
                = loadSAndReduceMax(sm, tmemBase, laneOffset, sb, (item >> 1) & 1, valid, negScale, t, warp, s);
            if (item >= 2)
            {
                mbarWait(&sm.pEmpty[sb], ((item >> 1) - 1) & 1);
            }
            // Match BF16 context before the fused MXFP8 projection. loadSAndReduceMax masked the tail.
            // At zero scale use explicit probability masking to exclude the indeterminate product 0 * infinity.
            float const rowSum = kContextMx && scaleLog2 != 0.0F
                ? exactSoftmaxWritePImpl<false>(s, bmm1Nat, scaleLog2, mxRaw, __fmul_rn(mxRaw, scaleLog2), valid,
                    sm.p[sb] + pRowOff, keyHalf, hSwiz)
                : exactSoftmaxWriteP(s, bmm1Nat, scaleLog2, mxRaw, valid, negScale, sm.p[sb] + pRowOff, keyHalf, hSwiz);
            fenceProxyAsyncSmem();
            mbarArrive(&sm.pFull[sb]);
            publishRowStats(
                sm.rowSum, sm.rowMaxFinal, sm.statsEmpty, sm.statsFull, item, t, head, keyHalf, rowSum, mxRaw);
            ++item;
        }
    }
    else if (warp < 12)
    {
        setMaxRegistersInc<176>();
        int const epiGrp = (warp < 8) ? 0 : 1;
        int const t = tid - (epiGrp == 0 ? 128 : 256);
        int const head = t & 63, oHalf = t >> 6;
        uint32_t const oBase = tmemBase + (static_cast<uint32_t>(32 * ((warp - 4) & 3)) << 16) + kTmemO;
        float const bmm1Nat = __ldg(p.bmm1Scale);
        float const bmm2 = __ldg(p.bmm2Scale);
        float const sinkNat = p.attnSinks != nullptr ? __ldg(p.attnSinks + head) : -INFINITY;
        if (epiGrp == 0)
        {
            zeroPaddingOnce<kOutputMode>(p, t);
        }

        int nzItem = 0;
        for (int token = first; token < end; token += step)
        {
            int const keys = tokenKeyCount<kZeroOnEmpty>(p, token);
            if constexpr (kZeroOnEmpty)
            {
                if (keys == 0)
                {
                    if (epiGrp == 0)
                    {
                        zeroEmptyToken<kOutputMode>(p, head, oHalf, token);
                    }
                    continue;
                }
            }
            if ((nzItem & 1) == epiGrp)
            {
                int const par = (nzItem >> 1) & 1;
                finalizeAndStoreOutput<kOutputMode, kContextMx>(sm, p, oBase, epiGrp, par, epiGrp, par,
                    &sm.oEmpty[epiGrp][0], &sm.oEmpty[epiGrp][1], bmm1Nat, bmm2, sinkNat, head, oHalf, token, lane,
                    true);
            }
            ++nzItem;
        }
    }
    else
    {
        setMaxRegistersDec<40>();
        if (warp == 12)
        {
            if (electOne())
            {
                int item = 0;
                for (int token = first; token < end; token += step)
                {
                    if (tokenKeyCount<kZeroOnEmpty>(p, token) == 0)
                    {
                        continue;
                    }
                    auto const slots = swaSlots<kRing>(item);
                    uint32_t const qAddress = smemAddress(sm.slot + slots.q * kSlotBytes);
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        mbarWait(&sm.slotFull[slots.q][c], slots.qParity);
                        tcFenceAfter();
                        copyQChunkToTmem(tmemBase, qAddress, c);
                    }
                    tcCommit(&sm.slotEmpty[slots.q]);

                    int const sb = item & 1;
                    mbarWait(&sm.sEmpty[sb], ((item >> 1) & 1) ^ 1);
                    uint32_t const kAddress = smemAddress(kvWindow(slots.kv, item));
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        mbarWait(&sm.slotFull[slots.kv][c], slots.kvParity);
                        tcFenceAfter();
                        issueQkBlock(tmemBase, sb, static_cast<uint32_t>(32 * c), kAddress + c * kStride);
                    }
                    tcCommit(&sm.sFull[sb]);
                    ++item;
                }
            }
        }
        else if (warp == 13)
        {
            if (electOne())
            {
                int item = 0;
                for (int token = first; token < end; token += step)
                {
                    if (tokenKeyCount<kZeroOnEmpty>(p, token) == 0)
                    {
                        continue;
                    }
                    int const sb = item & 1, par = (item >> 1) & 1, slot = swaSlots<kRing>(item).kv;
                    mbarWait(&sm.pFull[sb], par);
                    uint32_t const pAddress = smemAddress(sm.p[sb]), vAddress = smemAddress(kvWindow(slot, item));
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        if (item > 0)
                        {
                            mbarWait(&sm.oEmpty[(item - 1) & 1][h], ((item - 1) >> 1) & 1);
                        }
                        tcFenceAfter();
                        issuePvHalf(tmemBase, h, pAddress, vAddress + (2 * h) * kStride, true, kStride);
                        tcCommit(&sm.pvDone[sb][h]);
                    }
                    tcCommit(&sm.slotEmpty[slot]);
                    tcCommit(&sm.pEmpty[sb]);
                    ++item;
                }
            }
        }
        else
        {
            int const pw = warp - 14, producerThread = pw * 32 + lane;
            int item = 0;
            int4 older{}, newer{};
            for (int token = first; token < end; token += step)
            {
                int const keys = tokenKeyCount<kZeroOnEmpty>(p, token);
                if (keys == 0)
                {
                    continue;
                }
                auto const slots = swaSlots<kRing>(item);
                mbarWait(&sm.slotEmpty[slots.q], slots.qParity ^ 1);
                __syncwarp();
                if (pw == 1 && lane == 0)
                {
                    mbarArrive(&sm.slotFull[slots.q][3]);
                }
                if (producerThread == 0)
                {
                    uint64_t const qPolicy = l2EvictFirstPolicy();
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        mbarArriveExpectTx(&sm.slotFull[slots.q][c], kQChunkBytes);
                        tmaLoad3dHint(&tmapQ, &sm.slotFull[slots.q][c],
                            sm.slot + slots.q * kSlotBytes + c * kQChunkBytes, 128 * c, 0, token, qPolicy);
                    }
                }

                int4 r = loadBankRows(p, token, 0, keys, lane);
                int base = 0;
                bool const contiguous = sanitizeAndCheckContiguous(r, p.bankRows, lane, base);
                uint8_t* const dst = kvWindow(slots.kv, item);
                bool const reuse
                    = kRing && keys == kBlockKeys && (item % kSwaChunk) >= 2 && shiftedWindow(older, r, lane);
                older = newer;
                newer = keys == kBlockKeys ? r : make_int4(-1, -1, -1, -1);
                mbarWait(&sm.slotEmpty[slots.kv], slots.kvParity ^ 1);
                __syncwarp();
                if (producerThread == 0)
                {
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        mbarArriveExpectTx(&sm.slotFull[slots.kv][c], reuse ? 4 * 128 : kKvChunkBytes);
                    }
                }
                if (pw == 1 && lane == 0)
                {
                    mbarArrive(&sm.slotFull[slots.kv][3]);
                }
                if (reuse)
                {
                    // Gather rounds up to four rows. Rewriting the last two retained rows is safe after PV.
                    int4 const tail = make_int4(__shfl_sync(0xFFFFFFFFU, r.x, 31), __shfl_sync(0xFFFFFFFFU, r.y, 31),
                        __shfl_sync(0xFFFFFFFFU, r.z, 31), __shfl_sync(0xFFFFFFFFU, r.w, 31));
                    if (pw == 0 && lane < 4)
                    {
                        tmaGather4(&tmapBank, &sm.slotFull[slots.kv][lane],
                            dst + lane * kStride + (kBlockKeys - 4) * 128, lane * 128, tail);
                    }
                }
                else if (contiguous)
                {
                    if (pw == 0 && lane < 4)
                    {
                        tmaLoad2d(&tmapTile, &sm.slotFull[slots.kv][lane], dst + lane * kStride, lane * 128, base);
                    }
                }
                else
                {
#pragma unroll
                    for (int g = 0; g < 2; ++g)
                    {
                        int const gi = g * 64 + producerThread, rg = gi & 31, ch = gi >> 5;
                        int4 const gr = make_int4(__shfl_sync(0xFFFFFFFFU, r.x, rg), __shfl_sync(0xFFFFFFFFU, r.y, rg),
                            __shfl_sync(0xFFFFFFFFU, r.z, rg), __shfl_sync(0xFFFFFFFFU, r.w, rg));
                        tmaGather4(&tmapBank, &sm.slotFull[slots.kv][ch], dst + ch * kStride + rg * 512, ch * 128, gr);
                    }
                }
                ++item;
            }
        }
    }

    deallocTmem(warp, tmemBase);
    pdlLaunchDependents();
#else
    asm volatile("trap;");
#endif
}

} // namespace kernels::csa2SparseContext

TRTLLM_NAMESPACE_END
