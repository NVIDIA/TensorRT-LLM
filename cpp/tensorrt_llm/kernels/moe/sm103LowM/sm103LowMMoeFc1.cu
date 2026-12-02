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

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/moe/sm103LowM/sm103LowMMoe.h"
#include "tensorrt_llm/kernels/moe/sm103LowM/sm103LowMMoePtx.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cuda.h>
#include <map>
#include <mutex>
#include <tuple>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::sm103LowMMoe
{

namespace
{

constexpr int kThreads = 256;
constexpr int kNumAcc = 2;
constexpr int kTileK = 512;
constexpr int kAtoms = kTileK / 256; // 2
constexpr int kMaxDevices = 64;
constexpr size_t kMaxTmapCacheEntries = 4096;

constexpr float kLog2e = 1.4426950216293334961F;
constexpr float kRcp6 = 0.16666667163372039795F;
constexpr float kNegFltMax = -3.40282346638528859812e38F;

#if defined(__CUDA_ARCH__)

__device__ __forceinline__ float selectRacc(float const r[8], int j)
{
    float v = r[0];
    if (j == 1)
    {
        v = r[1];
    }
    else if (j == 2)
    {
        v = r[2];
    }
    else if (j == 3)
    {
        v = r[3];
    }
    else if (j == 4)
    {
        v = r[4];
    }
    else if (j == 5)
    {
        v = r[5];
    }
    else if (j == 6)
    {
        v = r[6];
    }
    else if (j == 7)
    {
        v = r[7];
    }
    return v;
}

__device__ __forceinline__ float reduxMaxAbsF32(float x)
{
    float r = 0.0F;
    asm volatile("redux.sync.max.abs.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t f32ToE4m3Byte(float x)
{
    uint32_t out = 0U;
    asm("{\n\t.reg .b16 t;\n\tcvt.rn.satfinite.e4m3x2.f32 t, 0f00000000, %1;\n\tcvt.u32.u16 %0, t;\n\t}"
        : "=r"(out)
        : "f"(x));
    return out & 0xFFU;
}

__device__ __forceinline__ float e4m3ByteToF32(uint32_t b)
{
    float out = 0.0F;
    asm("{\n\t.reg .b16 t, l, u;\n\t.reg .b32 h;\n\tcvt.u16.u32 t, %1;\n\tcvt.rn.f16x2.e4m3x2 h, t;\n\t"
        "mov.b32 {l, u}, h;\n\tcvt.f32.f16 %0, l;\n\t}"
        : "=f"(out)
        : "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t f32x2ToE2m1x2(float hi, float lo)
{
    uint32_t out = 0U;
    asm("{\n\t.reg .b8 t;\n\tcvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n\tcvt.u32.u8 %0, t;\n\t}"
        : "=r"(out)
        : "f"(hi), "f"(lo));
    return out & 0xFFU;
}

__device__ __forceinline__ float ex2Approx(float x)
{
    float y = 0.0F;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rcpApprox(float x)
{
    float y = 0.0F;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float addRnF32(float a, float b)
{
    float c = 0.0F;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}

__device__ __forceinline__ float mulRnF32(float a, float b)
{
    float c = 0.0F;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}

template <bool kHasClamp>
__device__ __forceinline__ void fc1SwigluQuantStore8x4(float xv, float a1, float c, float c1, float lim, bool isUp,
    int y, int j, int mt, int wq, int lane, int iBytes, int kGroups, uint8_t* hOut, uint8_t* hsf8x4Out)
{
    float const gate = __shfl_xor_sync(0xFFFFFFFFU, xv, 8);
    float const gc = kHasClamp ? fmaxf(fminf(gate, lim), kNegFltMax) : gate;
    float const uc = kHasClamp ? fmaxf(fminf(xv, lim), -lim) : xv;
    float const sgm = rcpApprox(addRnF32(ex2Approx(-mulRnF32(gc, c1)), 1.0F));
    float const gs = mulRnF32(gc, sgm);
    float hv = mulRnF32(mulRnF32(uc, a1), gs);
    hv = isUp ? hv : 0.0F;

    float const amax = reduxMaxAbsF32(mulRnF32(hv, c));
    uint32_t const sfb = f32ToE4m3Byte(mulRnF32(amax, kRcp6));
    float const sff = e4m3ByteToF32(sfb);
    float const osc = (sfb != 0U) ? rcpApprox(sff) : 0.0F;
    float const qv = mulRnF32(mulRnF32(hv, osc), c);

    uint32_t const b = f32x2ToE2m1x2(__shfl_down_sync(0xFFFFFFFFU, qv, 16), qv);
    uint32_t const p16 = b | (__shfl_down_sync(0xFFFFFFFFU, b, 1) << 8);
    uint32_t const p32 = p16 | (__shfl_down_sync(0xFFFFFFFFU, p16, 2) << 16);
    uint32_t const w1 = __shfl_down_sync(0xFFFFFFFFU, p32, 4);

    if (lane == 0)
    {
        int const rPerm = y * kTileN + j;
        detail::stGlobalV2B32(hOut + static_cast<int64_t>(rPerm) * iBytes + mt * 32 + wq * 8, p32, w1);
        hsf8x4Out[(static_cast<int64_t>(y) * kGroups + mt) * 32 + j * 4 + wq] = static_cast<uint8_t>(sfb);
    }
}

#endif // defined(__CUDA_ARCH__)

template <int kStages>
struct alignas(1024) Fc1Sm103Smem
{
    uint8_t sA[kStages][kAtoms * 16384];
    uint8_t sB[kStages][kAtoms * 1024];
    uint8_t sSFA[kStages][kAtoms * 2048];
    // Packed 128B-stride sSFB (4 x 128B per K=256 atom) eliminates SMEM zeroing.
    uint8_t sSFB[kStages][kAtoms * 512];
    uint8_t sSFB_tail_pad[384];
    uint64_t abFull[kStages];
    uint64_t abEmpty[kStages];
    uint64_t accFull[kNumAcc];
    uint64_t accEmpty[kNumAcc];
    uint64_t tmemBar;
    uint32_t tmemBase;
};

template <bool kUsePdl>
__global__ void __launch_bounds__(kThreads, 1)
    buildTile8TablesKernel(int32_t const* __restrict__ topkIds, int32_t mTokens, int32_t topK, int32_t localOffset,
        int32_t localNum, int32_t* __restrict__ e2p, int32_t* __restrict__ p2t, int32_t* __restrict__ ctaBatch,
        int32_t* __restrict__ ctaLimit, int32_t* __restrict__ numCtasPtr)
{
#if defined(__CUDA_ARCH__)
    __shared__ int32_t sCnt[kMaxTile8Experts];
    __shared__ int32_t sCtaOff[kMaxTile8Experts];
    __shared__ int32_t sWarpTot[16];
    __shared__ int16_t sExp[kMaxTile8Routes];
    __shared__ int16_t sSlot[kMaxTile8Routes];

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const nRoutes = mTokens * topK;

    for (int e = tid; e < kMaxTile8Experts; e += kThreads)
    {
        sCnt[e] = 0;
    }
    if (tid < 16)
    {
        sWarpTot[tid] = 0;
    }
    __syncthreads();

    if constexpr (kUsePdl)
    {
        detail::pdlWait();
    }

    for (int i = tid; i < nRoutes; i += kThreads)
    {
        int const e = topkIds[i] - localOffset;
        if (e >= 0 && e < localNum)
        {
            int const slot = atomicAdd(&sCnt[e], 1);
            sExp[i] = static_cast<int16_t>(e);
            sSlot[i] = static_cast<int16_t>(slot);
        }
        else
        {
            sExp[i] = static_cast<int16_t>(-1);
            sSlot[i] = static_cast<int16_t>(0);
        }
    }
    __syncthreads();

    // Two-level exact scan over up to 512 local experts (16 warps of 32).
    int const nt0 = (tid < localNum) ? ((sCnt[tid] + 7) >> 3) : 0;
    int inc0 = nt0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1)
    {
        int const v = __shfl_up_sync(0xFFFFFFFFU, inc0, d);
        if (lane >= d)
        {
            inc0 += v;
        }
    }
    if (lane == 31)
    {
        sWarpTot[warp] = inc0;
    }

    int const e1 = tid + 256;
    int const nt1 = (e1 < localNum) ? ((sCnt[e1] + 7) >> 3) : 0;
    int inc1 = nt1;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1)
    {
        int const v = __shfl_up_sync(0xFFFFFFFFU, inc1, d);
        if (lane >= d)
        {
            inc1 += v;
        }
    }
    if (lane == 31)
    {
        sWarpTot[8 + warp] = inc1;
    }
    __syncthreads();

    if (warp == 0)
    {
        int const wt = (lane < 16) ? sWarpTot[lane] : 0;
        int ws = wt;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1)
        {
            int const v = __shfl_up_sync(0xFFFFFFFFU, ws, d);
            if (lane >= d)
            {
                ws += v;
            }
        }
        if (lane < 16)
        {
            sWarpTot[lane] = ws - wt;
        }
        if (lane == 15)
        {
            *numCtasPtr = ws;
        }
    }
    __syncthreads();

    if (tid < localNum)
    {
        int const base = sWarpTot[warp] + inc0 - nt0;
        sCtaOff[tid] = base;
        int rem = sCnt[tid];
        for (int k = 0; k < nt0; ++k)
        {
            int const c = base + k;
            int const take = (rem > kTileN) ? kTileN : rem;
            ctaBatch[c] = tid;
            ctaLimit[c] = (c << 3) + take;
            rem -= take;
        }
    }
    if (e1 < localNum)
    {
        int const base = sWarpTot[8 + warp] + inc1 - nt1;
        sCtaOff[e1] = base;
        int rem = sCnt[e1];
        for (int k = 0; k < nt1; ++k)
        {
            int const c = base + k;
            int const take = (rem > kTileN) ? kTileN : rem;
            ctaBatch[c] = e1;
            ctaLimit[c] = (c << 3) + take;
            rem -= take;
        }
    }
    __syncthreads();

    for (int i = tid; i < nRoutes; i += kThreads)
    {
        int const e = static_cast<int>(sExp[i]);
        if (e < 0)
        {
            e2p[i] = -1;
        }
        else
        {
            int const sl = static_cast<int>(sSlot[i]);
            int const c = sCtaOff[e] + (sl >> 3);
            int const perm = (c << 3) | (sl & 7);
            e2p[i] = perm;
            p2t[perm] = i / topK;
        }
    }
    __syncthreads();
    if (tid == 0)
    {
        __threadfence();
        if constexpr (kUsePdl)
        {
            detail::pdlLaunchDependents();
        }
    }
#endif // defined(__CUDA_ARCH__)
}

template <int kStages, int kMaxRowsPerTile, bool kEvict, bool kUsePdl, int kPdlMode, bool kHasClamp>
__global__ void __launch_bounds__(kThreads, 1) fc1Sm103Kernel(CUtensorMap const __grid_constant__ tmapW31,
    uint8_t const* __restrict__ w31Sf, uint8_t const* __restrict__ xq, uint8_t const* __restrict__ xsf,
    int32_t const* __restrict__ p2t, int32_t const* __restrict__ ctaBatch, int32_t const* __restrict__ ctaLimit,
    int32_t const* __restrict__ numCtasPtr, int32_t maxCtas, int32_t hiddenSize, int32_t intermediateSize,
    float const* __restrict__ scaleC, float const* __restrict__ alpha1, float const* __restrict__ clampLim,
    uint8_t* __restrict__ hWs, uint8_t* __restrict__ hsf8x4Ws, int32_t pdlKt)
{
#if defined(__CUDA_ARCH__)
    static_assert(kStages == 4 || kStages == 5);
    static_assert(kMaxRowsPerTile == 2 || kMaxRowsPerTile == 8);

    constexpr uint32_t kSfBlockCols = 16U * kAtoms;
    constexpr uint32_t kSfaCol0 = 16U;
    constexpr uint32_t kSfbCol0 = kSfaCol0 + 2U * kSfBlockCols;
    constexpr uint32_t kTmemCols = 256U;

    int const m1Tiles = intermediateSize >> 6;
    int const k1Tiles = hiddenSize >> 9;
    int const hBytes = hiddenSize >> 1;
    int const hSfBytes = hiddenSize >> 4;
    int const iBytes = intermediateSize >> 1;
    int64_t const w31SfTileBytes = static_cast<int64_t>(hiddenSize >> 6) * 512LL;

    extern __shared__ __align__(1024) uint8_t smemRaw[];
    auto& sm = *reinterpret_cast<Fc1Sm103Smem<kStages>*>(smemRaw);

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const bidx = blockIdx.x;
    int const gdx = gridDim.x;

    // Pre-PDL setup executes while the preceding route kernel completes.
    if (warp == 0)
    {
        detail::prefetchTmap(&tmapW31);
        if (detail::electOne())
        {
#pragma unroll
            for (int s = 0; s < kStages; ++s)
            {
                detail::mbarInit(&sm.abFull[s], 1U + 32U);
                detail::mbarInit(&sm.abEmpty[s], 1U);
            }
#pragma unroll
            for (int a = 0; a < kNumAcc; ++a)
            {
                detail::mbarInit(&sm.accFull[a], 1U);
                detail::mbarInit(&sm.accEmpty[a], 128U);
            }
            detail::mbarInit(&sm.tmemBar, 32U + 128U);
            detail::mbarInitFence();
        }
    }
    __syncthreads();

    if (warp == 2)
    {
        detail::tcgen05Alloc(&sm.tmemBase, kTmemCols);
        detail::mbarArrive(&sm.tmemBar);
        detail::tcgen05Relinquish();
    }
    else if (warp >= 4)
    {
        detail::mbarArrive(&sm.tmemBar);
    }

    if constexpr (kUsePdl)
    {
        detail::pdlWait();
    }

    int nTiles = *numCtasPtr;
    if (nTiles > maxCtas)
    {
        nTiles = maxCtas;
    }
    int const totalWork = nTiles * m1Tiles;

    if (bidx >= totalWork)
    {
        if (warp == 0)
        {
            if constexpr (kUsePdl && (kPdlMode == 1 || kPdlMode == 3))
            {
                detail::pdlLaunchDependents();
            }
        }
        else if (warp == 2)
        {
            detail::tcgen05Dealloc(sm.tmemBase, kTmemCols);
        }
        return;
    }

    if (warp == 0)
    {
        int const defaultKt = (k1Tiles >= 3) ? (k1Tiles - 3) : 0;
        int const effPdlKt = (pdlKt < 0) ? defaultKt : ((pdlKt >= k1Tiles) ? (k1Tiles - 1) : pdlKt);
        uint64_t const wp = kEvict ? detail::evictFirstPolicy() : 0ULL;
        int step = 0;

        for (int u = bidx; u < totalWork; u += gdx)
        {
            int const y = u / m1Tiles;
            int const mt = u % m1Tiles;
            int const ex = ctaBatch[y];
            int const yRow = ex * (2 * intermediateSize) + mt * kTileM;
            uint8_t const* sfBase = w31Sf + (static_cast<int64_t>(ex) * m1Tiles + mt) * w31SfTileBytes;

#pragma unroll 1
            for (int kt = 0; kt < k1Tiles; ++kt)
            {
                int const idx = step % kStages;
                if (step >= kStages)
                {
                    uint32_t const ph = ((step / kStages) - 1) & 1U;
                    detail::mbarWait(&sm.abEmpty[idx], ph);
                }
                if (detail::electOne())
                {
                    constexpr uint32_t kABytes = 16384U * kAtoms;
                    constexpr uint32_t kSBytes = 2048U * kAtoms;
                    detail::mbarArriveExpectTx(&sm.abFull[idx], kABytes + kSBytes);
                    detail::tmaLoad3d<kEvict>(
                        detail::smemAddr(sm.sA[idx]), &tmapW31, &sm.abFull[idx], 0, yRow, kt * 2, wp);
                    detail::bulkLoad1d<kEvict>(detail::smemAddr(sm.sSFA[idx]),
                        sfBase + static_cast<int64_t>(kt) * kSBytes, kSBytes, &sm.abFull[idx], wp);
                }
                if constexpr (kUsePdl && kPdlMode == 3)
                {
                    if (u + gdx >= totalWork && kt == effPdlKt)
                    {
                        detail::pdlLaunchDependents();
                    }
                }
                ++step;
            }
        }
        if constexpr (kUsePdl && kPdlMode == 1)
        {
            detail::pdlLaunchDependents();
        }
    }
    else if (warp == 1)
    {
        int const row = lane >> 2;
        int const pair = lane & 3;
        int const c0 = pair << 1;
        int const c1 = c0 + 1;
        uint32_t const sw0 = static_cast<uint32_t>((c0 ^ row) << 4);
        uint32_t const sw1 = static_cast<uint32_t>((c1 ^ row) << 4);
        uint32_t const rowSbOff = static_cast<uint32_t>(row * 128);
        uint32_t const sfbLaneOff = static_cast<uint32_t>(pair * 128 + row * 16);

        int step = 0;
        for (int u = bidx; u < totalWork; u += gdx)
        {
            int const y = u / m1Tiles;
            int const r0 = y * kTileN;
            int const rows = ctaLimit[y] - r0;
            bool const valid = (row < rows);
            int const tok = valid ? p2t[r0 + row] : 0;
            uint8_t const* xRow = xq + static_cast<int64_t>(tok) * hBytes;
            uint8_t const* xsfRow = xsf + static_cast<int64_t>(tok) * hSfBytes;

#pragma unroll 1
            for (int kt = 0; kt < k1Tiles; ++kt)
            {
                int const idx = step % kStages;
                if (step >= kStages)
                {
                    uint32_t const ph = ((step / kStages) - 1) & 1U;
                    detail::mbarWait(&sm.abEmpty[idx], ph);
                }
                if (valid)
                {
#pragma unroll
                    for (int a = 0; a < kAtoms; ++a)
                    {
                        uint32_t const sbSt = detail::smemAddr(sm.sB[idx]) + a * 1024U + rowSbOff;
                        uint8_t const* src = xRow + (kt * kAtoms + a) * 128;
                        detail::cpAsync16(sbSt + sw0, src + c0 * 16);
                        detail::cpAsync16(sbSt + sw1, src + c1 * 16);
                        detail::cpAsync4(detail::smemAddr(sm.sSFB[idx]) + a * 512U + sfbLaneOff,
                            xsfRow + (kt * kAtoms + a) * 16 + pair * 4);
                    }
                }
                detail::cpAsyncArriveNoinc(&sm.abFull[idx]);
                ++step;
            }
        }
    }
    else if (warp == 2)
    {
        uint32_t const tmemBase = sm.tmemBase;
        int abStep = 0;
        int accStep = 0;

        for (int u = bidx; u < totalWork; u += gdx)
        {
            int const aidx = accStep & 1;
            if (accStep >= kNumAcc)
            {
                uint32_t const aph = ((accStep >> 1) - 1) & 1U;
                detail::mbarWait(&sm.accEmpty[aidx], aph);
            }
            uint32_t const tmemAcc = tmemBase + aidx * kTileN;

#pragma unroll 1
            for (int kt = 0; kt < k1Tiles; ++kt)
            {
                int const sidx = abStep % kStages;
                uint32_t const sph = (abStep / kStages) & 1U;
                uint32_t const sfPar = abStep & 1U;
                uint32_t const tsfaBase = tmemBase + kSfaCol0 + sfPar * kSfBlockCols;
                uint32_t const tsfbBase = tmemBase + kSfbCol0 + sfPar * kSfBlockCols;

                detail::mbarWait(&sm.abFull[sidx], sph);
                if (detail::electOne())
                {
                    uint32_t const sfaA = detail::smemAddr(sm.sSFA[sidx]);
                    uint32_t const sfbA = detail::smemAddr(sm.sSFB[sidx]);
#pragma unroll
                    for (int p = 0; p < 4 * kAtoms; ++p)
                    {
                        detail::tcgen05CpSf(tsfaBase + p * 4U, sfaA + p * 512U);
                        detail::tcgen05CpSf(tsfbBase + p * 4U, sfbA + p * 128U);
                    }
                    detail::issueMmaK256<true>(tmemAcc, detail::smemAddr(sm.sA[sidx]), detail::smemAddr(sm.sB[sidx]),
                        tsfaBase, tsfbBase, kt == 0);
                    detail::issueMmaK256<true>(tmemAcc, detail::smemAddr(sm.sA[sidx]) + 16384U,
                        detail::smemAddr(sm.sB[sidx]) + 1024U, tsfaBase + 16U, tsfbBase + 16U, false);
                    detail::tcgen05Commit(&sm.abEmpty[sidx]);
                }
                ++abStep;
            }
            if (detail::electOne())
            {
                detail::tcgen05Commit(&sm.accFull[aidx]);
            }
            ++accStep;
        }
        if (accStep >= 1)
        {
            int const last = accStep - 1;
            detail::mbarWait(&sm.accEmpty[last & 1], (last >> 1) & 1U);
        }
        if (accStep >= 2)
        {
            int const prev = accStep - 2;
            detail::mbarWait(&sm.accEmpty[prev & 1], (prev >> 1) & 1U);
        }
        detail::tcgen05Dealloc(tmemBase, kTmemCols);
    }
    else if (warp >= 4)
    {
        int const wq = warp - 4;
        bool const isUp = ((lane >> 3) & 1) == 0;

        detail::mbarWait(&sm.tmemBar, 0U);
        uint32_t const tmemBase = sm.tmemBase;
        uint32_t const tmemRowOff = static_cast<uint32_t>(wq * 32) << 16;

        int accStep = 0;
        for (int u = bidx; u < totalWork; u += gdx)
        {
            int const y = u / m1Tiles;
            int const mt = u % m1Tiles;
            int const ex = ctaBatch[y];
            int const r0 = y * kTileN;
            int const rows = ctaLimit[y] - r0;

            int const aidx = accStep & 1;
            uint32_t const aph = (accStep >> 1) & 1U;
            detail::mbarWait(&sm.accFull[aidx], aph);

            float const a1V = __ldg(alpha1 + ex);
            float const cV = __ldg(scaleC + ex);
            float const c1V = mulRnF32(a1V, kLog2e);
            float const limV = kHasClamp ? __ldg(clampLim + ex) : 0.0F;

            if constexpr (kMaxRowsPerTile == 2)
            {
                float v0 = 0.0F;
                float v1 = 0.0F;
                detail::tcgen05LdX2(tmemBase + tmemRowOff + aidx * kTileN, v0, v1);
                detail::tcgen05WaitLd();
                detail::mbarArrive(&sm.accEmpty[aidx]);
                ++accStep;

                if (rows >= 1)
                {
                    fc1SwigluQuantStore8x4<kHasClamp>(
                        v0, a1V, cV, c1V, limV, isUp, y, 0, mt, wq, lane, iBytes, m1Tiles, hWs, hsf8x4Ws);
                }
                if (rows >= 2)
                {
                    fc1SwigluQuantStore8x4<kHasClamp>(
                        v1, a1V, cV, c1V, limV, isUp, y, 1, mt, wq, lane, iBytes, m1Tiles, hWs, hsf8x4Ws);
                }
            }
            else
            {
                float rAcc[8];
                detail::tcgen05LdX8(tmemBase + tmemRowOff + aidx * kTileN, rAcc);
                detail::tcgen05WaitLd();
                detail::mbarArrive(&sm.accEmpty[aidx]);
                ++accStep;

#pragma unroll 1
                for (int j = 0; j < rows; ++j)
                {
                    fc1SwigluQuantStore8x4<kHasClamp>(selectRacc(rAcc, j), a1V, cV, c1V, limV, isUp, y, j, mt, wq, lane,
                        iBytes, m1Tiles, hWs, hsf8x4Ws);
                }
            }
        }
    }
#endif // defined(__CUDA_ARCH__)
}

CUtensorMap const& getCachedTmapW31(void const* base, int64_t rows, int64_t colsBytes, int l2Mode)
{
    static std::mutex sMutex;
    static std::map<std::tuple<int, void const*, int64_t, int64_t, int>, CUtensorMap> sCache;
    int device = 0;
    TLLM_CUDA_CHECK(cudaGetDevice(&device));
    std::lock_guard<std::mutex> const lock(sMutex);
    auto const key = std::make_tuple(device, base, rows, colsBytes, l2Mode);
    auto it = sCache.find(key);
    if (it == sCache.end())
    {
        if (sCache.size() >= kMaxTmapCacheEntries)
        {
            sCache.clear();
        }
        cuuint64_t const dims[3] = {128ULL, static_cast<cuuint64_t>(rows), static_cast<cuuint64_t>(colsBytes / 128)};
        cuuint64_t const strides[2] = {static_cast<cuuint64_t>(colsBytes), 128ULL};
        cuuint32_t const box[3] = {128U, 128U, 2U};
        CUtensorMap const tmap = detail::encodeTensorMapTiled(
            3, base, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B, detail::toL2Promotion(l2Mode));
        it = sCache.emplace(key, tmap).first;
    }
    return it->second;
}

template <int kStages, int kMaxRowsPerTile, bool kEvict, bool kUsePdl, int kPdlMode, bool kHasClamp>
void launchFc1Impl(CUtensorMap const& tmapW31, LowMFc1Params const& params, cudaStream_t stream)
{
    auto kernel = fc1Sm103Kernel<kStages, kMaxRowsPerTile, kEvict, kUsePdl, kPdlMode, kHasClamp>;
    constexpr size_t kSmemBytes = sizeof(Fc1Sm103Smem<kStages>);
    detail::ensureDynamicSmemAttr(kernel, kSmemBytes);

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<uint32_t>(params.gridCtas), 1U, 1U);
    cfg.blockDim = dim3(kThreads, 1U, 1U);
    cfg.dynamicSmemBytes = kSmemBytes;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1]{};
    if constexpr (kUsePdl)
    {
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
    }
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, tmapW31, params.w31Sf, params.xq, params.xsf, params.p2t,
        params.ctaBatch, params.ctaLimit, params.numCtasPtr, params.maxCtas, params.hiddenSize, params.intermediateSize,
        params.scaleC, params.alpha1, params.clampLim, params.hWs, params.hsf8x4Ws, params.pdlKt));
}

template <int kStages, int kMaxRowsPerTile, bool kEvict, bool kHasClamp>
void dispatchFc1Pdl(CUtensorMap const& tmapW31, LowMFc1Params const& params, cudaStream_t stream)
{
    if (!params.enablePdl || params.pdlMode == 0)
    {
        launchFc1Impl<kStages, kMaxRowsPerTile, kEvict, false, 0, kHasClamp>(tmapW31, params, stream);
    }
    else if (params.pdlMode == 1)
    {
        launchFc1Impl<kStages, kMaxRowsPerTile, kEvict, true, 1, kHasClamp>(tmapW31, params, stream);
    }
    else
    {
        launchFc1Impl<kStages, kMaxRowsPerTile, kEvict, true, 3, kHasClamp>(tmapW31, params, stream);
    }
}

template <int kStages, int kMaxRowsPerTile>
void dispatchFc1Flags(CUtensorMap const& tmapW31, LowMFc1Params const& params, cudaStream_t stream)
{
    bool const hasClamp = params.clampLim != nullptr;
    if (params.evictFirst)
    {
        if (hasClamp)
        {
            dispatchFc1Pdl<kStages, kMaxRowsPerTile, true, true>(tmapW31, params, stream);
        }
        else
        {
            dispatchFc1Pdl<kStages, kMaxRowsPerTile, true, false>(tmapW31, params, stream);
        }
    }
    else
    {
        if (hasClamp)
        {
            dispatchFc1Pdl<kStages, kMaxRowsPerTile, false, true>(tmapW31, params, stream);
        }
        else
        {
            dispatchFc1Pdl<kStages, kMaxRowsPerTile, false, false>(tmapW31, params, stream);
        }
    }
}

} // namespace

bool isSupported()
{
    static std::atomic<int> sCached[kMaxDevices]{};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess)
    {
        static_cast<void>(cudaGetLastError());
        return false;
    }
    if (device >= 0 && device < kMaxDevices)
    {
        int const known = sCached[device].load(std::memory_order_acquire);
        if (known != 0)
        {
            return known == 1;
        }
    }

    bool supported = (common::getSMVersion() == 103);
    if (supported)
    {
        cudaFuncAttributes attributes{};
        if (cudaFuncGetAttributes(&attributes, fc1Sm103Kernel<5, 8, true, true, 3, true>) != cudaSuccess)
        {
            static_cast<void>(cudaGetLastError());
            supported = false;
        }
        else
        {
            supported = attributes.sharedSizeBytes + sizeof(Fc1Sm103Smem<5>)
                <= static_cast<size_t>(common::getMaxSharedMemoryPerBlockOptin());
        }
    }
    if (device >= 0 && device < kMaxDevices)
    {
        sCached[device].store(supported ? 1 : 2, std::memory_order_release);
    }
    return supported;
}

void runBuildTile8Tables(BuildTile8TablesParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSupported(), "sm103_build_tile8_tables requires an SM103 GPU");
    TLLM_CHECK_WITH_INFO(params.numTokens >= 0 && params.topK > 0 && params.numTokens * params.topK <= kMaxTile8Routes
            && params.localNum > 0 && params.localNum <= kMaxTile8Experts,
        "sm103_build_tile8_tables: requires numTokens*topK <= %d and 0 < localNum <= %d", kMaxTile8Routes,
        kMaxTile8Experts);

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(1U, 1U, 1U);
    cfg.blockDim = dim3(kThreads, 1U, 1U);
    cfg.dynamicSmemBytes = 0U;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1]{};
    if (params.enablePdl)
    {
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, buildTile8TablesKernel<true>, params.topkIds, params.numTokens,
            params.topK, params.localOffset, params.localNum, params.e2p, params.p2t, params.ctaBatch, params.ctaLimit,
            params.numCtasPtr));
    }
    else
    {
        TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, buildTile8TablesKernel<false>, params.topkIds, params.numTokens,
            params.topK, params.localOffset, params.localNum, params.e2p, params.p2t, params.ctaBatch, params.ctaLimit,
            params.numCtasPtr));
    }
}

void runLowMFc1(LowMFc1Params const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSupported(), "sm103_lowm_moe_fc1 requires an SM103 GPU");
    TLLM_CHECK_WITH_INFO(params.hiddenSize > 0 && params.hiddenSize % kTileK == 0,
        "sm103_lowm_moe_fc1: hiddenSize (%d) must be a positive multiple of %d", params.hiddenSize, kTileK);
    TLLM_CHECK_WITH_INFO(params.intermediateSize > 0 && params.intermediateSize % 64 == 0,
        "sm103_lowm_moe_fc1: intermediateSize (%d) must be a positive multiple of 64", params.intermediateSize);
    TLLM_CHECK_WITH_INFO(params.gridCtas > 0 && params.maxCtas > 0 && params.numLocalExperts > 0,
        "sm103_lowm_moe_fc1: gridCtas, maxCtas, and numLocalExperts must be positive");

    int64_t const rows = static_cast<int64_t>(params.numLocalExperts) * 2 * params.intermediateSize;
    int64_t const colsBytes = params.hiddenSize / 2;
    CUtensorMap const& tmapW31 = getCachedTmapW31(params.w31, rows, colsBytes, params.l2Promo);

    if (params.compactM2)
    {
        dispatchFc1Flags<4, 2>(tmapW31, params, stream);
    }
    else
    {
        dispatchFc1Flags<5, 8>(tmapW31, params, stream);
    }
}

} // namespace kernels::sm103LowMMoe

TRTLLM_NAMESPACE_END
