/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "sm103DraftMoe.h"
#include "tensorrt_llm/common/envUtils.h"
#include <algorithm>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::sm103DraftMoe
{
namespace
{
constexpr int kTileM = 128;
constexpr int kTileK = 128;
constexpr int kThreads = 256;
constexpr int kNumAcc = 2;
constexpr int kHDim = 5120;
constexpr int kIPad = 640;
constexpr int kIValid = 576;
constexpr int kValidM1Tiles = (2 * kIValid) / kTileM;
constexpr int kM1Tiles = (2 * kIPad) / kTileM;
constexpr int kM2Tiles = kHDim / kTileM;
constexpr int kK1Tiles = kHDim / kTileK;
constexpr int kK2Tiles = kIPad / kTileK;
constexpr int kK2ValidTiles = (kIValid + kTileK - 1) / kTileK;
constexpr int kW1SfTileBytes = kK1Tiles * 512;
constexpr int kW2SfTileBytes = kK2Tiles * 512;
constexpr int kHSfBytes = kHDim / 32;
constexpr int kISfGroups = kIPad / 128;

constexpr float kLog2e = 1.4426950216293334961f;
constexpr float kRcp448 = 1.0f / 448.0f;
constexpr float kNegFltMax = -3.40282346638528859812e38f;

__device__ __forceinline__ uint32_t smemAddr(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

template <bool UsePdl>
__device__ __forceinline__ void pdlWait()
{
    if constexpr (UsePdl)
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
}

template <bool UsePdl>
__device__ __forceinline__ void pdlLaunchDependents()
{
    if constexpr (UsePdl)
    {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
}

__device__ __forceinline__ bool electOne()
{
    uint32_t pred;
    asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, 0xffffffff;\n\tselp.u32 %0, 1, 0, p;\n\t}" : "=r"(pred));
    return pred != 0u;
}

__device__ __forceinline__ void prefetchTmap(CUtensorMap const* tmap)
{
    asm volatile("prefetch.tensormap [%0];" ::"l"(tmap));
}

__device__ __forceinline__ void mbarInit(uint64_t* bar, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smemAddr(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarInitFence()
{
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void mbarArrive(uint64_t* bar)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smemAddr(bar)) : "memory");
}

__device__ __forceinline__ void mbarArriveExpectTx(uint64_t* bar, uint32_t txBytes)
{
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" ::"r"(smemAddr(bar)), "r"(txBytes)
                 : "memory");
}

__device__ __forceinline__ void mbarWait(uint64_t* bar, uint32_t phase)
{
    uint32_t addr = smemAddr(bar);
    asm volatile(
        "{\n\t.reg .pred P1;\n\tLAB_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 10000000;\n\t"
        "@!P1 bra LAB_WAIT_%=;\n\t}" ::"r"(addr),
        "r"(phase)
        : "memory");
}

__device__ __forceinline__ uint64_t evictFirstPolicy()
{
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ void tmaLoad2d(
    uint32_t dstSmem, CUtensorMap const* tmap, uint64_t* mbar, int32_t xElem, int32_t yRow, uint64_t policy)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%3, %4}], [%2], %5;" ::"r"(dstSmem),
        "l"(tmap), "r"(smemAddr(mbar)), "r"(xElem), "r"(yRow), "l"(policy)
        : "memory");
}

__device__ __forceinline__ void bulkLoad1d(
    uint32_t dstSmem, void const* srcGmem, uint32_t nbytes, uint64_t* mbar, uint64_t policy)
{
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1], %2, [%3], %4;" ::"r"(dstSmem),
        "l"(srcGmem), "r"(nbytes), "r"(smemAddr(mbar)), "l"(policy)
        : "memory");
}

__device__ __forceinline__ void cpAsync16(uint32_t dstSmem, void const* srcGmem)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dstSmem), "l"(srcGmem) : "memory");
}

__device__ __forceinline__ void cpAsync4(uint32_t dstSmem, void const* srcGmem)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dstSmem), "l"(srcGmem) : "memory");
}

__device__ __forceinline__ void cpAsyncArriveNoinc(uint64_t* mbar)
{
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smemAddr(mbar)) : "memory");
}

__device__ __forceinline__ uint64_t makeDescSw128(uint32_t saddr)
{
    uint64_t const lo = static_cast<uint64_t>((saddr >> 4) & 0x7FFFu) | (1ull << 16);
    uint64_t const hi = static_cast<uint64_t>(1024u >> 4) | (1ull << 14) | (2ull << 29);
    return lo | (hi << 32);
}

__device__ __forceinline__ uint64_t makeDescSf(uint32_t saddr)
{
    uint64_t const lo = static_cast<uint64_t>((saddr >> 4) & 0x7FFFu) | (1ull << 16);
    uint64_t const hi = static_cast<uint64_t>(128u >> 4) | (1ull << 14);
    return lo | (hi << 32);
}

constexpr __host__ __device__ uint32_t makeIdescMxE2m1E4m3(uint32_t m, uint32_t n, uint32_t aSfId, uint32_t bSfId)
{

    return (5u << 7) | (0u << 10) | (((n >> 3) & 0x3Fu) << 17) | (1u << 23) | (((m >> 4) & 0x1Fu) << 24)
        | ((aSfId & 3u) << 29) | ((bSfId & 3u) << 4);
}

__device__ __forceinline__ void tcgen05Alloc(uint32_t* smemTmemBase, uint32_t cols)
{
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smemAddr(smemTmemBase)), "r"(cols)
        : "memory");
}

__device__ __forceinline__ void tcgen05Relinquish()
{
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tcgen05Dealloc(uint32_t tmemBase, uint32_t cols)
{
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmemBase), "r"(cols) : "memory");
}

__device__ __forceinline__ void tcgen05CpSf(uint32_t tmemCol, uint32_t smemSfAddr)
{
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmemCol), "l"(makeDescSf(smemSfAddr))
                 : "memory");
}

__device__ __forceinline__ void tcgen05MmaMxf8f6f4(uint32_t dTmem, uint64_t aDesc, uint64_t bDesc, uint32_t idesc,
    uint32_t sfaTmem, uint32_t sfbTmem, uint32_t enableD)
{
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t}" ::"r"(dTmem),
        "l"(aDesc), "l"(bDesc), "r"(idesc), "r"(sfaTmem), "r"(sfbTmem), "r"(enableD)
        : "memory");
}

__device__ __forceinline__ void tcgen05Commit(uint64_t* mbar)
{
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smemAddr(mbar)) : "memory");
}

// A cross-warp accumulator handoff orders both MMA-to-load and load-to-MMA reuse.
__device__ __forceinline__ void waitAccumulator(uint64_t* bar, uint32_t phase)
{
    mbarWait(bar, phase);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

// cp.async.ca stages activations and scales through the generic proxy.
__device__ __forceinline__ void waitActivations(uint64_t* bar, uint32_t phase)
{
    mbarWait(bar, phase);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void tcgen05LdX8(uint32_t taddr, float v[8])
{
    uint32_t r[8];
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                 : "r"(taddr));
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        v[i] = __uint_as_float(r[i]);
    }
}

__device__ __forceinline__ void releaseAccumulator(uint64_t* empty)
{
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    mbarArrive(empty);
}

template <int TileN>
__device__ __forceinline__ void issueMmaMxK128(
    uint32_t tmemAcc, uint32_t saAddr, uint32_t sbAddr, uint32_t tsfaBase, uint32_t tsfbBase, bool firstK)
{
    uint64_t const da0 = makeDescSw128(saAddr);
    uint64_t const db0 = makeDescSw128(sbAddr);
    constexpr uint32_t id0 = makeIdescMxE2m1E4m3(kTileM, TileN, 0, 0);
    constexpr uint32_t id1 = makeIdescMxE2m1E4m3(kTileM, TileN, 1, 1);
    constexpr uint32_t id2 = makeIdescMxE2m1E4m3(kTileM, TileN, 2, 2);
    constexpr uint32_t id3 = makeIdescMxE2m1E4m3(kTileM, TileN, 3, 3);
    tcgen05MmaMxf8f6f4(tmemAcc, da0, db0, id0, tsfaBase, tsfbBase, firstK ? 0u : 1u);
    tcgen05MmaMxf8f6f4(tmemAcc, da0 + 2, db0 + 2, id1, tsfaBase, tsfbBase, 1u);
    tcgen05MmaMxf8f6f4(tmemAcc, da0 + 4, db0 + 4, id2, tsfaBase, tsfbBase, 1u);
    tcgen05MmaMxf8f6f4(tmemAcc, da0 + 6, db0 + 6, id3, tsfaBase, tsfbBase, 1u);
}

template <int TileN>
__device__ __forceinline__ void issueMmaMxK64(
    uint32_t tmemAcc, uint32_t saAddr, uint32_t sbAddr, uint32_t tsfaBase, uint32_t tsfbBase, bool firstK)
{
    uint64_t const da0 = makeDescSw128(saAddr);
    uint64_t const db0 = makeDescSw128(sbAddr);
    constexpr uint32_t id0 = makeIdescMxE2m1E4m3(kTileM, TileN, 0, 0);
    constexpr uint32_t id1 = makeIdescMxE2m1E4m3(kTileM, TileN, 1, 1);
    tcgen05MmaMxf8f6f4(tmemAcc, da0, db0, id0, tsfaBase, tsfbBase, firstK ? 0u : 1u);
    tcgen05MmaMxf8f6f4(tmemAcc, da0 + 2, db0 + 2, id1, tsfaBase, tsfbBase, 1u);
}

__device__ __forceinline__ uint32_t packBf16x2Tail(float lo, float hi)
{
    uint32_t out;
    asm("{\n\t.reg .f32 a, b;\n\t"
        "add.rn.f32 a, %1, 0f00000000;\n\t"
        "add.rn.f32 b, %2, 0f00000000;\n\t"
        "cvt.rn.satfinite.bf16x2.f32 %0, b, a;\n\t}"
        : "=r"(out)
        : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ void stGlobalV2B32(void* ptr, uint32_t w0, uint32_t w1)
{
    asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(ptr), "r"(w0), "r"(w1) : "memory");
}

__device__ __forceinline__ float reduxMaxAbsF32(float x)
{
    float r;
    asm volatile("redux.sync.max.abs.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float ex2Approx(float x)
{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rcpApprox(float x)
{
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float addRnF32(float a, float b)
{
    float c;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}

__device__ __forceinline__ float mulRnF32(float a, float b)
{
    float c;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}

__device__ __forceinline__ uint32_t f32ToE4m3Byte(float x)
{
    uint32_t out;
    asm("{\n\t.reg .b16 t;\n\tcvt.rn.satfinite.e4m3x2.f32 t, 0f00000000, %1;\n\tcvt.u32.u16 %0, t;\n\t}"
        : "=r"(out)
        : "f"(x));
    return out & 0xFFu;
}

__device__ __forceinline__ uint8_t amaxToUe8m0(float amax)
{

    float s = mulRnF32(amax, kRcp448);
    uint32_t out;
    asm("{\n\t.reg .b16 t;\n\tcvt.rp.satfinite.ue8m0x2.f32 t, 0f00000000, %1;\n\tcvt.u32.u16 %0, t;\n\t}"
        : "=r"(out)
        : "f"(s));
    return static_cast<uint8_t>(out & 0xFFu);
}

__device__ __forceinline__ float ue8m0InvF32(uint8_t e)
{
    // Byte zero encodes 2^-127. Its reciprocal is the normal FP32 value 2^127.
    if (e == 255u)
    {
        return 0.0f;
    }

    uint32_t const invExp = static_cast<uint32_t>(254u - static_cast<uint32_t>(e));
    return __uint_as_float(invExp << 23);
}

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

// Warp 0 stages packed weights and scales via TMA. Warp 1 stages activations after the PDL wait.
// Warp 2 issues the MMA operations. Warps 4 through 7 drain the two FP32 accumulators to BF16.
// The last K step consumes only 64 of the 128 padded columns.
template <int TileN, int Stages>
struct alignas(1024) DraftFc2MxSmem
{
    uint8_t sA[Stages][16384];
    uint8_t sB[Stages][TileN * 128];
    uint8_t sSFA[Stages][512];
    uint8_t sSFB[Stages][512];
    uint64_t aFull[Stages];
    uint64_t bFull[Stages];
    uint64_t abEmpty[Stages];
    uint64_t accFull[kNumAcc];
    uint64_t accEmpty[kNumAcc];
    uint64_t tmemBar;
    uint32_t tmemBase;
};

template <int TileN, int Stages, int MinBlocks, bool UsePdl>
__global__ void __launch_bounds__(kThreads, MinBlocks) draftFc2(const __grid_constant__ CUtensorMap tmapW2,
    uint8_t const* __restrict__ w2SfPtr, uint8_t const* __restrict__ actPtr, uint8_t const* __restrict__ actSfPtr,
    int32_t const* __restrict__ ctaBatch, int32_t const* __restrict__ ctaLimit, int32_t const* __restrict__ numCtasPtr,
    int32_t maxCtas, int local, __nv_bfloat16* __restrict__ outBf16)
{
    static_assert(TileN == 8);
    static_assert(Stages >= 3 && Stages <= 5);
    constexpr uint32_t kTmemCols = 32u;
    constexpr uint32_t kSfaCol0 = kNumAcc * TileN;
    constexpr uint32_t kSfbCol0 = kSfaCol0 + 8u;

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const bidx = blockIdx.x;
    int const gdx = gridDim.x;

    // All warps use the routing metadata, including the CTA exit decision.
    pdlWait<UsePdl>();
    int const nCtas = min(max(*numCtasPtr, 0), maxCtas);
    int const numTiles = nCtas * kM2Tiles;
    if (bidx >= numTiles)
    {
        if (warp == 0)
        {
            pdlLaunchDependents<UsePdl>();
        }
        return;
    }

    extern __shared__ __align__(1024) uint8_t smemRaw[];
    auto& sm = *reinterpret_cast<DraftFc2MxSmem<TileN, Stages>*>(smemRaw);

    int const y0 = bidx / kM2Tiles;
    int const mt0 = bidx % kM2Tiles;
    int const e0 = min(max(ctaBatch[y0], 0), local - 1);
    int const rows0 = min(max(ctaLimit[y0], 0) - y0 * TileN, TileN);

    if (warp == 0)
    {
        prefetchTmap(&tmapW2);
        if (electOne())
        {
#pragma unroll
            for (int s = 0; s < Stages; ++s)
            {
                mbarInit(&sm.aFull[s], 1u);
                mbarInit(&sm.bFull[s], 32u);
                mbarInit(&sm.abEmpty[s], 1u);
            }
#pragma unroll
            for (int a = 0; a < kNumAcc; ++a)
            {
                mbarInit(&sm.accFull[a], 1u);
                mbarInit(&sm.accEmpty[a], 128u);
            }
            mbarInit(&sm.tmemBar, 32u + 128u);
            mbarInitFence();
        }
    }

    {
        uint32_t* sfbU32 = reinterpret_cast<uint32_t*>(&sm.sSFB[0][0]);
        constexpr int kSfbWords = (Stages * 512) / 4;
        for (int i = tid; i < kSfbWords; i += kThreads)
        {
            sfbU32[i] = 0u;
        }
    }
    __syncthreads();

    if (warp == 0)
    {
        uint64_t const wp = evictFirstPolicy();
        int step = 0;
        for (int t = bidx; t < numTiles; t += gdx)
        {
            int const y = (t == bidx) ? y0 : (t / kM2Tiles);
            int const mt = (t == bidx) ? mt0 : (t % kM2Tiles);
            int const ex = (t == bidx) ? e0 : min(max(ctaBatch[y], 0), local - 1);
            int const yRow = ex * kHDim + mt * kTileM;
            uint8_t const* sfBase = w2SfPtr + (static_cast<int64_t>(ex) * kM2Tiles + mt) * kW2SfTileBytes;

#pragma unroll
            for (int kt = 0; kt < kK2ValidTiles; ++kt)
            {
                int const idx = step % Stages;
                if (step >= Stages)
                {
                    uint32_t const ph = ((step / Stages) - 1) & 1u;
                    mbarWait(&sm.abEmpty[idx], ph);
                }
                if (electOne())
                {
                    mbarArriveExpectTx(&sm.aFull[idx], 8192u + 512u);

                    tmaLoad2d(smemAddr(sm.sA[idx]), &tmapW2, &sm.aFull[idx], kt * 128, yRow, wp);
                    bulkLoad1d(smemAddr(sm.sSFA[idx]), sfBase + kt * 512, 512u, &sm.aFull[idx], wp);
                }
                ++step;
            }
        }
        pdlLaunchDependents<UsePdl>();
    }
    else if (warp == 1)
    {
        int step = 0;
        for (int t = bidx; t < numTiles; t += gdx)
        {
            int const y = (t == bidx) ? y0 : (t / kM2Tiles);
            int const r0 = y * TileN;
            int const rows = (t == bidx) ? rows0 : (min(max(ctaLimit[y], 0) - r0, TileN));

            uint8_t const* sfbY = actSfPtr + static_cast<int64_t>(y) * kISfGroups * (TileN * 4);

#pragma unroll
            for (int kt = 0; kt < kK2ValidTiles; ++kt)
            {
                int const idx = step % Stages;
                if (step >= Stages)
                {
                    uint32_t const ph = ((step / Stages) - 1) & 1u;
                    mbarWait(&sm.abEmpty[idx], ph);
                }

                // FC2 consumes only two K32 groups in the last K128 tile.
                bool const isTail = (kt == 4);
                int const row = lane >> 2;
                int const pair = lane & 3;
                int const c0 = pair << 1;
                int const c1 = c0 + 1;
                uint32_t const sw0 = static_cast<uint32_t>((c0 ^ row) << 4);
                uint32_t const sw1 = static_cast<uint32_t>((c1 ^ row) << 4);
                uint32_t const sbSt = smemAddr(sm.sB[idx]) + static_cast<uint32_t>(row * 128);
                if (row < rows)
                {
                    uint8_t const* hRow = actPtr + static_cast<int64_t>(r0 + row) * kIPad + kt * 128;
                    if (!isTail || c0 < 4)
                    {
                        cpAsync16(sbSt + sw0, hRow + c0 * 16);
                        cpAsync16(sbSt + sw1, hRow + c1 * 16);
                    }
                    if (pair == 0)
                    {
                        cpAsync4(smemAddr(sm.sSFB[idx]) + static_cast<uint32_t>(row * 16), sfbY + kt * 32 + row * 4);
                    }
                }
                cpAsyncArriveNoinc(&sm.bFull[idx]);
                ++step;
            }
        }
    }
    else if (warp == 2)
    {
        tcgen05Alloc(&sm.tmemBase, kTmemCols);
        mbarArrive(&sm.tmemBar);
        tcgen05Relinquish();
        uint32_t const tmemBase = sm.tmemBase;

        int abStep = 0;
        int accStep = 0;
        for (int t = bidx; t < numTiles; t += gdx)
        {
            int const aidx = accStep & 1;
            uint32_t const tmemAcc = tmemBase + static_cast<uint32_t>(aidx * TileN);
            if (accStep >= kNumAcc)
            {
                uint32_t const aph = ((accStep >> 1) - 1) & 1u;
                waitAccumulator(&sm.accEmpty[aidx], aph);
            }

#pragma unroll
            for (int kt = 0; kt < kK2ValidTiles; ++kt)
            {
                int const sidx = abStep % Stages;
                uint32_t const sph = (abStep / Stages) & 1u;
                uint32_t const sfPar = static_cast<uint32_t>(abStep & 1);
                uint32_t const tsfaBase = tmemBase + kSfaCol0 + sfPar * 4u;
                uint32_t const tsfbBase = tmemBase + kSfbCol0 + sfPar * 4u;

                mbarWait(&sm.aFull[sidx], sph);
                if (electOne())
                {
                    tcgen05CpSf(tsfaBase, smemAddr(sm.sSFA[sidx]));
                }
                waitActivations(&sm.bFull[sidx], sph);
                if (electOne())
                {
                    tcgen05CpSf(tsfbBase, smemAddr(sm.sSFB[sidx]));
                    if (kt < 4)
                    {
                        issueMmaMxK128<TileN>(
                            tmemAcc, smemAddr(sm.sA[sidx]), smemAddr(sm.sB[sidx]), tsfaBase, tsfbBase, kt == 0);
                    }
                    else
                    {
                        issueMmaMxK64<TileN>(
                            tmemAcc, smemAddr(sm.sA[sidx]), smemAddr(sm.sB[sidx]), tsfaBase, tsfbBase, false);
                    }
                    tcgen05Commit(&sm.abEmpty[sidx]);
                }
                ++abStep;
            }
            if (electOne())
            {
                tcgen05Commit(&sm.accFull[aidx]);
            }
            ++accStep;
        }
        if (accStep >= 1)
        {
            int const last = accStep - 1;
            waitAccumulator(&sm.accEmpty[last & 1], (last >> 1) & 1u);
        }
        if (accStep >= 2)
        {
            int const prev = accStep - 2;
            waitAccumulator(&sm.accEmpty[prev & 1], (prev >> 1) & 1u);
        }
        tcgen05Dealloc(tmemBase, kTmemCols);
    }
    else if (warp >= 4)
    {
        int const wq = warp - 4;
        int const row0 = wq * 32 + lane;
        int const q = row0 & 31;
        int const hcol = (row0 & ~31) + ((q & 7) << 2) + (q >> 3);
        bool const lead4 = (q < 8);

        mbarArrive(&sm.tmemBar);
        mbarWait(&sm.tmemBar, 0u);
        uint32_t const tmemBase = sm.tmemBase;
        uint32_t const tmemRowOff = static_cast<uint32_t>(wq * 32) << 16;

        int accStep = 0;
        for (int t = bidx; t < numTiles; t += gdx)
        {
            int const y = (t == bidx) ? y0 : (t / kM2Tiles);
            int const mt = (t == bidx) ? mt0 : (t % kM2Tiles);
            int const r0 = y * TileN;
            int const rows = (t == bidx) ? rows0 : (min(max(ctaLimit[y], 0) - r0, TileN));

            int const aidx = accStep & 1;
            uint32_t const aph = (accStep >> 1) & 1u;
            waitAccumulator(&sm.accFull[aidx], aph);

            int const col = mt * kTileM + hcol;
            float rAcc[8];
            tcgen05LdX8(tmemBase + tmemRowOff + static_cast<uint32_t>(aidx * 8), rAcc);
            releaseAccumulator(&sm.accEmpty[aidx]);
            ++accStep;
#pragma unroll 1
            for (int j = 0; j < rows; ++j)
            {
                float const v0 = selectRacc(rAcc, j);
                float const v1 = __shfl_down_sync(0xFFFFFFFFu, v0, 8);
                uint32_t const p0 = packBf16x2Tail(v0, v1);
                uint32_t const p1 = __shfl_down_sync(0xFFFFFFFFu, p0, 16);
                if (lead4)
                {
                    stGlobalV2B32(outBf16 + static_cast<int64_t>(r0 + j) * kHDim + col, p0, p1);
                }
            }
        }
    }
}

// FC1 streams 128 interleaved gate and up channels per tile. The epilogue applies clamped
// SwiGLU and writes E4M3 values with one UE8M0 scale per 32 channels in FC2 load order.
template <int TileN, int Stages>
struct alignas(1024) DraftFc1MxSmem
{
    uint8_t sA[Stages][16384];
    uint8_t sB[Stages][TileN * 128];
    uint8_t sSFA[Stages][512];
    uint8_t sSFB[Stages][512];
    uint64_t abFull[Stages];
    uint64_t abEmpty[Stages];
    uint64_t accFull[kNumAcc];
    uint64_t accEmpty[kNumAcc];
    uint64_t tmemBar;
    uint32_t tmemBase;
};

template <int TileN, int Stages, int MinBlocks, bool UsePdl>
__global__ void __launch_bounds__(kThreads, MinBlocks) draftFc1(const __grid_constant__ CUtensorMap tmapW1,
    uint8_t const* __restrict__ w1SfPtr, uint8_t const* __restrict__ xFp8, uint8_t const* __restrict__ xSf,
    int32_t const* __restrict__ p2t, int32_t const* __restrict__ ctaBatch, int32_t const* __restrict__ ctaLimit,
    int32_t const* __restrict__ numCtasPtr, int32_t maxCtas, int local, int tokens, float const* __restrict__ clampLim,
    uint8_t* __restrict__ hOut, uint8_t* __restrict__ hsfOut, int32_t pdlKt)
{
    static_assert(TileN == 8);
    static_assert(Stages >= 3 && Stages <= 5);
    constexpr uint32_t kTmemCols = 32u;
    constexpr uint32_t kSfaCol0 = kNumAcc * TileN;
    constexpr uint32_t kSfbCol0 = kSfaCol0 + 8u;

    extern __shared__ __align__(1024) uint8_t smemRaw[];
    auto& sm = *reinterpret_cast<DraftFc1MxSmem<TileN, Stages>*>(smemRaw);

    float* sAmax = reinterpret_cast<float*>(smemRaw + sizeof(DraftFc1MxSmem<TileN, Stages>));

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const bidx = blockIdx.x;
    int const gdx = gridDim.x;

    if (warp == 0)
    {
        prefetchTmap(&tmapW1);
        if (electOne())
        {
#pragma unroll
            for (int s = 0; s < Stages; ++s)
            {
                mbarInit(&sm.abFull[s], 1u + 32u);
                mbarInit(&sm.abEmpty[s], 1u);
            }
#pragma unroll
            for (int a = 0; a < kNumAcc; ++a)
            {
                mbarInit(&sm.accFull[a], 1u);
                mbarInit(&sm.accEmpty[a], 128u);
            }
            mbarInit(&sm.tmemBar, 32u + 128u);
            mbarInitFence();
        }
    }
    {
        uint32_t* sfbU32 = reinterpret_cast<uint32_t*>(&sm.sSFB[0][0]);
        constexpr int kSfbWords = (Stages * 512) / 4;
        for (int i = tid; i < kSfbWords; i += kThreads)
        {
            sfbU32[i] = 0u;
        }
    }
    __syncthreads();

    if (warp == 2)
    {
        tcgen05Alloc(&sm.tmemBase, kTmemCols);
        mbarArrive(&sm.tmemBar);
        tcgen05Relinquish();
    }
    else if (warp >= 4)
    {
        mbarArrive(&sm.tmemBar);
    }

    pdlWait<UsePdl>();

    int const nCtas = min(max(*numCtasPtr, 0), maxCtas);

    int const totalWork = nCtas * kValidM1Tiles;

    if (bidx >= totalWork)
    {
        if (warp == 0)
        {
            pdlLaunchDependents<UsePdl>();
        }
        else if (warp == 2)
        {
            tcgen05Dealloc(sm.tmemBase, kTmemCols);
        }
        return;
    }

    if (warp == 0)
    {
        int const effPdlKt = (pdlKt < 0) ? (kK1Tiles - 4) : ((pdlKt >= kK1Tiles) ? (kK1Tiles - 1) : pdlKt);
        uint64_t const wp = evictFirstPolicy();
        int step = 0;

        for (int u = bidx; u < totalWork; u += gdx)
        {
            int const y = u / kValidM1Tiles;
            int const mt = u % kValidM1Tiles;
            int const ex = min(max(ctaBatch[y], 0), local - 1);
            int const yRow = ex * (2 * kIPad) + mt * kTileM;
            uint8_t const* sfBase = w1SfPtr + (static_cast<int64_t>(ex) * kM1Tiles + mt) * kW1SfTileBytes;

#pragma unroll 1
            for (int kt = 0; kt < kK1Tiles; ++kt)
            {
                int const idx = step % Stages;
                if (step >= Stages)
                {
                    uint32_t const ph = ((step / Stages) - 1) & 1u;
                    mbarWait(&sm.abEmpty[idx], ph);
                }
                if (electOne())
                {
                    mbarArriveExpectTx(&sm.abFull[idx], 8192u + 512u);
                    tmaLoad2d(smemAddr(sm.sA[idx]), &tmapW1, &sm.abFull[idx], kt * 128, yRow, wp);
                    bulkLoad1d(smemAddr(sm.sSFA[idx]), sfBase + kt * 512, 512u, &sm.abFull[idx], wp);
                }
                if (u + gdx >= totalWork && kt == effPdlKt)
                {
                    pdlLaunchDependents<UsePdl>();
                }
                ++step;
            }
        }
    }
    else if (warp == 1)
    {
        int step = 0;
        for (int u = bidx; u < totalWork; u += gdx)
        {
            int const y = u / kValidM1Tiles;
            int const r0 = y * TileN;
            int const rows = min(max(ctaLimit[y], 0) - r0, TileN);

            int const row = lane >> 2;
            int const pair = lane & 3;
            int const c0 = pair << 1;
            int const c1 = c0 + 1;
            uint32_t const sw0 = static_cast<uint32_t>((c0 ^ row) << 4);
            uint32_t const sw1 = static_cast<uint32_t>((c1 ^ row) << 4);
            bool const valid = (row < rows);
            int const tok = valid ? min(max(p2t[r0 + row], 0), tokens - 1) : 0;
            uint8_t const* xRow = xFp8 + static_cast<int64_t>(tok) * kHDim;
            uint8_t const* xsfRow = xSf + static_cast<int64_t>(tok) * kHSfBytes;

#pragma unroll 1
            for (int kt = 0; kt < kK1Tiles; ++kt)
            {
                int const idx = step % Stages;
                if (step >= Stages)
                {
                    uint32_t const ph = ((step / Stages) - 1) & 1u;
                    mbarWait(&sm.abEmpty[idx], ph);
                }
                if (valid)
                {
                    uint32_t const sbSt = smemAddr(sm.sB[idx]) + static_cast<uint32_t>(row * 128);
                    uint8_t const* src = xRow + kt * 128;
                    cpAsync16(sbSt + sw0, src + c0 * 16);
                    cpAsync16(sbSt + sw1, src + c1 * 16);
                    if (pair == 0)
                    {
                        cpAsync4(smemAddr(sm.sSFB[idx]) + static_cast<uint32_t>(row * 16), xsfRow + kt * 4);
                    }
                }
                cpAsyncArriveNoinc(&sm.abFull[idx]);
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
                uint32_t const aph = ((accStep >> 1) - 1) & 1u;
                waitAccumulator(&sm.accEmpty[aidx], aph);
            }
            uint32_t const tmemAcc = tmemBase + static_cast<uint32_t>(aidx * TileN);

#pragma unroll 1
            for (int kt = 0; kt < kK1Tiles; ++kt)
            {
                int const sidx = abStep % Stages;
                uint32_t const sph = (abStep / Stages) & 1u;
                uint32_t const sfPar = static_cast<uint32_t>(abStep & 1);
                uint32_t const tsfaBase = tmemBase + kSfaCol0 + sfPar * 4u;
                uint32_t const tsfbBase = tmemBase + kSfbCol0 + sfPar * 4u;

                waitActivations(&sm.abFull[sidx], sph);
                if (electOne())
                {
                    tcgen05CpSf(tsfaBase, smemAddr(sm.sSFA[sidx]));
                    tcgen05CpSf(tsfbBase, smemAddr(sm.sSFB[sidx]));
                    issueMmaMxK128<TileN>(
                        tmemAcc, smemAddr(sm.sA[sidx]), smemAddr(sm.sB[sidx]), tsfaBase, tsfbBase, kt == 0);
                    tcgen05Commit(&sm.abEmpty[sidx]);
                }
                ++abStep;
            }
            if (electOne())
            {
                tcgen05Commit(&sm.accFull[aidx]);
            }
            ++accStep;
        }
        if (accStep >= 1)
        {
            int const last = accStep - 1;
            waitAccumulator(&sm.accEmpty[last & 1], (last >> 1) & 1u);
        }
        if (accStep >= 2)
        {
            int const prev = accStep - 2;
            waitAccumulator(&sm.accEmpty[prev & 1], (prev >> 1) & 1u);
        }
        tcgen05Dealloc(tmemBase, kTmemCols);
    }
    else if (warp >= 4)
    {
        int const wq = warp - 4;
        // The gate for each up lane is eight lanes away in the packed FC1 layout.
        bool const isUp = ((lane >> 3) & 1) == 0;
        mbarWait(&sm.tmemBar, 0u);
        uint32_t const tmemBase = sm.tmemBase;
        uint32_t const tmemRowOff = static_cast<uint32_t>(wq * 32) << 16;

        // Each pair of warps shares one block of 32 scales. Rotate the scratch slot across tiles.
        int rowSeq = 0;
        auto emitRow = [&](float xv, float lim, int y, int j, int mt)
        {
            float const gate = __shfl_xor_sync(0xFFFFFFFFu, xv, 8);
            float const gc = fmaxf(fminf(gate, lim), kNegFltMax);
            float const uc = fmaxf(fminf(xv, lim), -lim);
            float const sgm = rcpApprox(addRnF32(ex2Approx(-mulRnF32(gc, kLog2e)), 1.0f));
            float const gs = mulRnF32(gc, sgm);
            float hv = isUp ? mulRnF32(uc, gs) : 0.0f;

            float* sAmaxJ = sAmax + ((rowSeq++ & 7) << 2);
            float const wAmax = reduxMaxAbsF32(hv);
            if (lane == 0)
            {
                sAmaxJ[wq] = wAmax;
            }
            asm volatile("bar.sync 1, 128;" ::: "memory");
            float const bAmax = fmaxf(sAmaxJ[wq], sAmaxJ[wq ^ 1]);
            const uint8_t sfb = amaxToUe8m0(bAmax);
            float const invSf = ue8m0InvF32(sfb);
            uint32_t const qb = f32ToE4m3Byte(mulRnF32(hv, invSf));

            uint32_t const qbHi = __shfl_down_sync(0xFFFFFFFFu, qb, 16);
            uint32_t const p16 = qb | (qbHi << 8);
            uint32_t const p32 = p16 | (__shfl_down_sync(0xFFFFFFFFu, p16, 1) << 16);
            uint32_t const w1 = __shfl_down_sync(0xFFFFFFFFu, p32, 2);
            uint32_t const w2 = __shfl_down_sync(0xFFFFFFFFu, p32, 4);
            uint32_t const w3 = __shfl_down_sync(0xFFFFFFFFu, w1, 4);

            if (lane == 0)
            {
                int const rPerm = y * TileN + j;
                int const colBase = mt * 64 + wq * 16;
                uint32_t* dst = reinterpret_cast<uint32_t*>(hOut + static_cast<int64_t>(rPerm) * kIPad + colBase);
                stGlobalV2B32(dst, p32, w1);
                stGlobalV2B32(dst + 2, w2, w3);
                if ((wq & 1) == 0)
                {
                    int const blk32 = mt * 2 + (wq >> 1);
                    int const grp = blk32 >> 2;
                    int const sub4 = blk32 & 3;
                    hsfOut[(static_cast<int64_t>(y) * kISfGroups + grp) * (TileN * 4) + j * 4 + sub4] = sfb;
                }
            }
        };

        int accStep = 0;
        for (int u = bidx; u < totalWork; u += gdx)
        {
            int const y = u / kValidM1Tiles;
            int const mt = u % kValidM1Tiles;
            int const ex = min(max(ctaBatch[y], 0), local - 1);
            int const r0 = y * TileN;
            int const rows = min(max(ctaLimit[y], 0) - r0, TileN);
            float const lim = (clampLim != nullptr) ? __ldg(clampLim + ex) : 3.40282346638528859812e38f;

            int const aidx = accStep & 1;
            uint32_t const aph = (accStep >> 1) & 1u;
            waitAccumulator(&sm.accFull[aidx], aph);

            float rAcc[8];
            tcgen05LdX8(tmemBase + tmemRowOff + static_cast<uint32_t>(aidx * 8), rAcc);
            releaseAccumulator(&sm.accEmpty[aidx]);
            ++accStep;
#pragma unroll 1
            for (int j = 0; j < rows; ++j)
            {
                emitRow(selectRacc(rAcc, j), lim, y, j, mt);
            }
        }
    }
}

// Rank live routes by local expert and original position, splitting long runs into tiles of eight.
// A negative permutation entry means another rank owns that route.
template <bool UsePdl>
__global__ void __launch_bounds__(128, 1) buildTile8(int32_t const* __restrict__ topkIds,
    __nv_bfloat16 const* __restrict__ topkWeights, int32_t nRoutes, int32_t topK, int32_t localOffset, int32_t localNum,
    int32_t* __restrict__ e2p, int32_t* __restrict__ p2t, int32_t* __restrict__ ctaBatch,
    int32_t* __restrict__ ctaLimit, int32_t* __restrict__ numCtasPtr, __nv_bfloat16* __restrict__ wOut)
{
    constexpr unsigned kMask = 0xFFFFFFFFU;
    constexpr int kExperts = 128;
    __shared__ int counts[4][kExperts];
    __shared__ int offsets[kExperts];
    __shared__ int warpTotals[4];
    int const tid = threadIdx.x;
    int const warp = tid / 32;
    int const lane = tid % 32;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        counts[i][tid] = 0;
    }
    pdlWait<UsePdl>();
    if (tid == 0)
    {
        pdlLaunchDependents<UsePdl>();
    }
    int expert = -1;
    if (tid < nRoutes)
    {
        wOut[tid] = topkWeights[tid];
        int const id = topkIds[tid];
        if (id >= localOffset && id < localOffset + localNum)
        {
            expert = id - localOffset;
        }
    }

    // Each warp records its multiplicity per expert. Keep the input order within a tile.
    unsigned const peers = __match_any_sync(kMask, expert);
    int rank = __popc(peers & ((1U << lane) - 1U));
    __syncthreads();
    if (expert >= 0 && rank == 0)
    {
        counts[warp][expert] = __popc(peers);
    }
    __syncthreads();

    // Scan tile counts in expert order, including experts that span multiple tiles.
    int total = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        total += counts[i][tid];
    }
    int const tiles = (total + 7) / 8;
    int sum = tiles;
#pragma unroll
    for (int step = 1; step < 32; step *= 2)
    {
        int const prev = __shfl_up_sync(kMask, sum, step);
        if (lane >= step)
        {
            sum += prev;
        }
    }
    offsets[tid] = sum - tiles;
    if (lane == 31)
    {
        warpTotals[warp] = sum;
    }
    __syncthreads();

    if (tid == 0)
    {
        *numCtasPtr = warpTotals[0] + warpTotals[1] + warpTotals[2] + warpTotals[3];
    }
    if (expert < 0)
    {
        if (tid < nRoutes)
        {
            e2p[tid] = -1;
        }
        return;
    }
    int offset = offsets[expert];
    int count = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int const n = counts[i][expert];
        count += n;
        rank += i < warp ? n : 0;
        offset += i < expert / 32 ? warpTotals[i] : 0;
    }
    int const perm = offset * 8 + rank;
    e2p[tid] = perm;
    p2t[perm] = tid / topK;
    if (rank % 8 == 0)
    {
        ctaBatch[perm / 8] = expert;
        ctaLimit[perm / 8] = perm + min(8, count - rank);
    }
}

// The graph captures both tensor maps by value. Cache only descriptors, never tensor storage.
struct Maps
{
    CUtensorMap first{}, second{};
    uint8_t const *w1{}, *w2{};
    int device{-1}, local{};
};

cudaError_t encode(CUtensorMap& map, uint8_t const* base, cuuint64_t rows, cuuint64_t cols)
{
    void* entry = nullptr;
    cudaDriverEntryPointQueryResult result{};
    auto status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &result);
    if (status != cudaSuccess || !entry)
    {
        return cudaErrorNotSupported;
    }
    auto const encodeMap = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
    cuuint64_t const dims[]{cols, rows};
    cuuint64_t const strides[]{cols / 2};
    cuuint32_t const box[]{128, 128}, step[]{1, 1};
    auto const error = encodeMap(&map, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 2, const_cast<uint8_t*>(base), dims,
        strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return error == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

template <bool UsePdl>
cudaError_t launchDraftMoe(Draft const& p, cudaStream_t stream)
{
    constexpr int kCacheSlots = 8;
    static thread_local Maps maps[kCacheSlots]{};
    static thread_local int next = 0;
    Maps* selected = nullptr;
    for (auto& m : maps)
    {
        if (m.w1 == p.fc1 && m.w2 == p.fc2 && m.local == p.local && m.device == p.device)
        {
            selected = &m;
            break;
        }
    }
    constexpr int kStages = 5;
    constexpr int kFirstBytes = sizeof(DraftFc1MxSmem<8, kStages>) + 128;
    constexpr int kSecondBytes = sizeof(DraftFc2MxSmem<8, kStages>);
    auto const first = draftFc1<8, kStages, 2, UsePdl>;
    auto const second = draftFc2<8, kStages, 2, UsePdl>;
    if (!selected)
    {
        Maps m{};
        auto status = encode(m.first, p.fc1, p.local * 2 * kIPad, kHDim);
        if (status != cudaSuccess)
        {
            return status;
        }
        status = encode(m.second, p.fc2, p.local * kHDim, kIPad);
        if (status != cudaSuccess)
        {
            return status;
        }
        status = cudaFuncSetAttribute(first, cudaFuncAttributeMaxDynamicSharedMemorySize, kFirstBytes);
        if (status != cudaSuccess)
        {
            return status;
        }
        status = cudaFuncSetAttribute(second, cudaFuncAttributeMaxDynamicSharedMemorySize, kSecondBytes);
        if (status != cudaSuccess)
        {
            return status;
        }
        m.w1 = p.fc1;
        m.w2 = p.fc2;
        m.local = p.local;
        m.device = p.device;
        selected = &maps[next];
        *selected = m;
        next = (next + 1) % kCacheSlots;
    }
    cudaLaunchConfig_t cfg{};
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = UsePdl;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    if (p.permutation)
    {
        cfg.gridDim = 1;
        cfg.blockDim = 128;
        auto const error = cudaLaunchKernelEx(&cfg, buildTile8<UsePdl>, p.ids,
            static_cast<__nv_bfloat16 const*>(p.weights), p.rows * 3, 3, p.offset, p.local, p.permutation, p.tokens,
            p.experts, p.limits, p.count, static_cast<__nv_bfloat16*>(p.weightCopy));
        if (error != cudaSuccess)
        {
            return error;
        }
    }
    // At most two resident CTAs per SM. Smaller grids avoid allocating TMEM for empty tiles.
    constexpr int kMaxBlocks = 304;
    cfg.gridDim = std::min(kMaxBlocks, p.capacity * kValidM1Tiles);
    cfg.blockDim = kThreads;
    cfg.dynamicSmemBytes = kFirstBytes;
    auto const status = cudaLaunchKernelEx(&cfg, first, selected->first, p.fc1Scale, p.x, p.xScale, p.tokens, p.experts,
        p.limits, p.count, p.capacity, p.local, p.rows, p.clamp, p.hidden, p.hiddenScale, 24);
    if (status != cudaSuccess)
    {
        return status;
    }
    cfg.gridDim = std::min(kMaxBlocks, p.capacity * kM2Tiles);
    cfg.dynamicSmemBytes = kSecondBytes;
    return cudaLaunchKernelEx(&cfg, second, selected->second, p.fc2Scale, p.hidden, p.hiddenScale, p.experts, p.limits,
        p.count, p.capacity, p.local, static_cast<__nv_bfloat16*>(p.output));
}
} // namespace

cudaError_t draftMoe(Draft const& p, cudaStream_t stream)
{
    return common::getEnvEnablePDL() ? launchDraftMoe<true>(p, stream) : launchDraftMoe<false>(p, stream);
}
} // namespace kernels::sm103DraftMoe

TRTLLM_NAMESPACE_END
