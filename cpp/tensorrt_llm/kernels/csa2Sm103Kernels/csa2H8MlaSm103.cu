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

// SM103 (sm_103a) TP8 8-head CSA2 sparse decode attention (BF16 and fused inverse-RoPE + MXFP8,
// 2 CTAs/SM) and low-M PDL RMSNorm-MXFP8 (N=1280, 4 CTAs/SM) / InvRoPE-MXFP8 (N=4096, 2 CTAs/SM),
// zero register spills.

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/csa2Sm103Kernels/csa2Sm103Kernels.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mutex>
#include <type_traits>
#include <utility>

#if defined(__CUDA_ARCH__)                                                                                             \
    && (defined(__CUDA_ARCH_FEAT_SM103_ALL) || (defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ == 1030))
#define CSA2_SM103_H8_ARCH_SUPPORTED 1
#endif

TRTLLM_NAMESPACE_BEGIN

namespace kernels::csa2Sm103
{
#if defined(PLACEHOLDER_KERNELS)
bool isSupported()
{
    return false;
}

void runH8SparseDecode(H8SparseDecodeParams const&, cudaStream_t)
{
    TLLM_THROW("CSA2 SM103 H8 sparse decode requires an SM103 (sm_103a) build and GPU");
}

void runLowMMxfp8(bool, void const*, void const*, int32_t const*, float const*, void*, uint8_t*, uint8_t*, int32_t,
    int64_t, float, bool, cudaStream_t)
{
    TLLM_THROW("CSA2 SM103 low-M MXFP8 requires an SM103 (sm_103a) build and GPU");
}
#else // !defined(PLACEHOLDER_KERNELS)
namespace
{
constexpr int kKeyRowBf16 = kH8KeyRowBytes / 2, kThreads = 256, kMaxDevices = 64;
constexpr float kLog2EF = 1.4426950408889634F;
#if defined(CSA2_SM103_H8_ARCH_SUPPORTED)
__device__ __forceinline__ uint32_t smemAddr(void const* ptr)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int64_t sfRowOffset(int row, int numBlks)
{
    return static_cast<int64_t>(row / 128) * (numBlks * 128) + static_cast<int64_t>(row & 31) * 16
        + static_cast<int64_t>((row & 127) >> 5) * 4;
}

template <bool kClusterScope>
__device__ __forceinline__ void mbarWait(uint32_t addr, uint32_t parity)
{
    if constexpr (kClusterScope)
    {
        asm volatile(
            "{.reg .pred p; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; "
            "@!p bra W_%=;}" ::"r"(addr),
            "r"(parity)
            : "memory");
    }
    else
    {
        asm volatile(
            "{.reg .pred p; W_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p,[%0],%1; "
            "@!p bra W_%=;}" ::"r"(addr),
            "r"(parity)
            : "memory");
    }
}

__device__ __forceinline__ void mmaM16N8K16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%"
        "3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t packBf16x2(float lo, float hi)
{
    uint32_t w;
    asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(w) : "f"(lo), "f"(hi));
    return w;
}

__device__ __forceinline__ uint32_t mapaCluster(uint32_t addr, int rank)
{
    uint32_t res;
    asm("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(res) : "r"(addr), "r"(rank));
    return res;
}

__device__ __forceinline__ void unpackBf16x2(float dst[2], uint32_t u)
{
    dst[0] = __uint_as_float((u & 0xFFFFU) << 16);
    dst[1] = __uint_as_float(u & 0xFFFF0000U);
}

__device__ __forceinline__ float warpSum(float v)
{
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
    {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
    }
    return v;
}

__device__ __forceinline__ float exp2Approx(float x)
{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void mxfp8ExpRecip(float amax, uint32_t& expOut, float& recipOut)
{
    float const scale = __fmul_rn(amax, 1.0F / 448.0F);
    uint32_t const bits = __float_as_uint(scale), exp = ((bits >> 23) & 255U) + ((bits & 0x7FFFFFU) != 0U ? 1U : 0U);
    expOut = (scale <= 0x1p-127F) ? 0U : (exp > 254U ? 254U : exp);
    recipOut = (amax == 0.0F) ? 0.0F : __uint_as_float((254U - expOut) << 23);
}

template <bool kMax>
__device__ __forceinline__ void warpReducePair(float& a, float& b)
{
#pragma unroll
    for (int d = 4; d <= 16; d <<= 1)
    {
        float const oa = __shfl_xor_sync(0xFFFFFFFFU, a, d), ob = __shfl_xor_sync(0xFFFFFFFFU, b, d);
        a = kMax ? fmaxf(a, oa) : (a + oa);
        b = kMax ? fmaxf(b, ob) : (b + ob);
    }
}

__device__ __forceinline__ void resolveMain(
    H8SparseDecodeParams const& p, int row, int col, int32_t& outSlot, uint8_t& outKind)
{
    outSlot = -1;
    outKind = 0;
    if (col >= p.mainWidth)
    {
        return;
    }
    int64_t const off = static_cast<int64_t>(row) * p.mainIdxStride + col;
    int64_t slot = (p.flags & kH8FlagMainI64) ? static_cast<int64_t const*>(p.mainIndices)[off]
                                              : static_cast<int64_t>(static_cast<int32_t const*>(p.mainIndices)[off]);
    if (p.flags & kH8FlagMapped)
    {
        int64_t const logical = slot, req = p.requests[row], seen = p.visible[row];
        slot = -1;
        if (p.tableRows > 0 && p.tableCols > 0 && logical >= 0)
        {
            int32_t const b32 = static_cast<int32_t>(min(min(logical, p.maxPositions), int64_t{2147483647})),
                          ps32 = static_cast<int32_t>(p.pageSize);
            int64_t const page = b32 / ps32, reqC = max(int64_t{0}, min(req, static_cast<int64_t>(p.tableRows - 1))),
                          colC = max(int64_t{0}, min(page, static_cast<int64_t>(p.tableCols - 1))),
                          phys = p.table[reqC * p.tableStride + colC];
            slot = (logical < p.maxPositions && page < p.tableCols && req >= 0 && req < p.tableRows && phys >= 0
                       && logical < seen)
                ? (phys * p.pageSize + (b32 % ps32))
                : -1;
        }
    }
    if (p.slotsOut != nullptr)
    {
        p.slotsOut[static_cast<int64_t>(row) * p.mainWidth + col] = slot;
    }
    bool const ok = (slot >= 0 && slot < p.mainCap);
    outSlot = ok ? static_cast<int32_t>(slot) : -1;
    outKind = ok ? 2 : 0;
}

template <int kNumWarps, bool kIsSwa>
__device__ __forceinline__ void decodeRowsBatched(H8SparseDecodeParams const& p, int warp, int lane, uint32_t kSmem,
    int32_t const* sSlot, uint8_t const* sKind, int localOff, int count)
{
    constexpr int kBatch = kIsSwa ? 2 : 4, kWords = kIsSwa ? 4 : 2;
    constexpr uint8_t kKind = kIsSwa ? 1 : 2;
    for (int base = 0; base < count; base += kBatch * kNumWarps)
    {
        uint32_t d[kBatch][kWords], sc[kBatch];
        uint8_t kd[kBatch];
#pragma unroll
        for (int b = 0; b < kBatch; ++b)
        {
            int const idx = base + b * kNumWarps + warp, r = localOff + idx;
            kd[b] = (idx < count) ? sKind[r] : 255;
            if (kd[b] == kKind)
            {
                uint8_t const* const rowBase = (kIsSwa ? p.swaPool : p.mainPool)
                    + static_cast<int64_t>(sSlot[r]) * (kIsSwa ? p.swaStride : p.mainStride);
                uint8_t const* const src = rowBase + (kIsSwa ? 16 : 8) * lane;
                if (kIsSwa && (p.flags & kH8FlagSwaVec16))
                {
                    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3},[%4];"
                                 : "=r"(d[b][0]), "=r"(d[b][1]), "=r"(d[b][2]), "=r"(d[b][3])
                                 : "l"(src));
                }
                else if (!kIsSwa && (p.flags & kH8FlagMainVec8))
                {
                    asm volatile("ld.global.nc.L2::256B.v2.u32 {%0,%1},[%2];"
                                 : "=r"(d[b][0]), "=r"(d[b][1])
                                 : "l"(src));
                }
                else
                {
#pragma unroll
                    for (int w = 0; w < kWords; ++w)
                    {
                        asm volatile("ld.global.nc.L2::256B.u32 %0,[%1];" : "=r"(d[b][w]) : "l"(src + 4 * w));
                    }
                }
                asm volatile("ld.global.nc.L2::256B.u8 %0,[%1];"
                             : "=r"(sc[b])
                             : "l"(rowBase + (kIsSwa ? 512 + (lane >> 1) : 256 + lane)));
            }
        }
#pragma unroll
        for (int b = 0; b < kBatch; ++b)
        {
            int const idx = base + b * kNumWarps + warp;
            if (idx < count)
            {
                uint32_t const dst = kSmem + (localOff + idx) * kH8KeyRowBytes + 32 * lane;
                uint32_t o[8] = {}, h[8];
                if (kd[b] == kKind)
                {
                    float s;
                    if constexpr (kIsSwa)
                    {
                        s = __uint_as_float((sc[b] == 0U) ? 0x00400000U : (sc[b] << 23));
#pragma unroll
                        for (int w = 0; w < 4; ++w)
                        {
                            asm("{.reg .b16 lo,hi; mov.b32 {lo,hi},%2; cvt.rn.f16x2.e4m3x2 %0,lo; "
                                "cvt.rn.f16x2.e4m3x2 %1,hi;}"
                                : "=r"(h[2 * w]), "=r"(h[2 * w + 1])
                                : "r"(d[b][w]));
                        }
                    }
                    else
                    {
                        asm("{.reg .b16 bb,lo,hi; .reg .b32 tmp; cvt.u16.u32 bb,%1; cvt.rn.f16x2.e4m3x2 tmp,bb; "
                            "mov.b32 {lo,hi},tmp; cvt.f32.f16 %0,lo;}"
                            : "=f"(s)
                            : "r"(sc[b]));
#pragma unroll
                        for (int w = 0; w < 2; ++w)
                        {
                            asm("{.reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3},%4; cvt.rn.f16x2.e2m1x2 %0,b0; "
                                "cvt.rn.f16x2.e2m1x2 %1,b1; cvt.rn.f16x2.e2m1x2 %2,b2; cvt.rn.f16x2.e2m1x2 %3,b3;}"
                                : "=r"(h[4 * w]), "=r"(h[4 * w + 1]), "=r"(h[4 * w + 2]), "=r"(h[4 * w + 3])
                                : "r"(d[b][w]));
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        asm("{.reg .b16 x0,x1; .reg .f32 f0,f1; .reg .b64 p,s2; mov.b32 {x0,x1}, %1; "
                            "cvt.f32.f16 f0, x0; cvt.f32.f16 f1, x1; mov.b64 s2, {%2,%2}; mov.b64 p, {f0,f1}; "
                            "mul.rn.f32x2 p, p, s2; mov.b64 {f0,f1}, p; cvt.rn.bf16x2.f32 %0, f1, f0;}"
                            : "=r"(o[i])
                            : "r"(h[i]), "f"(s));
                    }
                }
                asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4}; st.shared.v4.u32 [%5], {%6,%7,%8,%9};" ::"r"(dst),
                             "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]), "r"(dst + 16), "r"(o[4]), "r"(o[5]), "r"(o[6]),
                             "r"(o[7])
                             : "memory");
            }
        }
    }
}
#endif // CSA2_SM103_H8_ARCH_SUPPORTED
template <int kPassMain, int kPassSwa, int kCluster>
struct SmemH8Tile
{
    static_assert(kCluster > 1, "H8 cluster kernels require kCluster in {2, 4, 8}");
    static constexpr int kPassKeys = kPassMain + kPassSwa, kKt = kPassKeys / 16;
    alignas(128) uint16_t sK[kPassKeys * kKeyRowBf16], sQ[kH8Heads * kKeyRowBf16];
    alignas(16) uint16_t sP[kH8Heads * (kPassKeys + 8)];
    alignas(16) float sTileMax[kKt * kH8Heads], sTileSum[kKt * kH8Heads];
    alignas(16) float sRunMax[kH8Heads], sRunSum[kH8Heads], sSink[kH8Heads], sRope[64];
    alignas(16) int32_t sSlot[kPassKeys];
    alignas(16) uint8_t sKind[kPassKeys];
    alignas(16) uint64_t sMbarTma, sMbarO, sMbarML;
    alignas(128) float sClusO[4096];
    alignas(16) float sClusML[kCluster * 16], sClusFac[kH8Heads * (kCluster + 1)];
};

template <int kPassMain, int kPassSwa, int kNumPasses, int kCluster, bool kOutMxfp8>
__global__ __cluster_dims__(kCluster, 1, 1)
    __launch_bounds__(kThreads, 2) void h8SparseDecodeKernel(H8SparseDecodeParams p)
{
#if defined(CSA2_SM103_H8_ARCH_SUPPORTED)
    constexpr int kPassKeys = kPassMain + kPassSwa, kKt = kPassKeys / 16, kNumWarps = kThreads / 32;
    constexpr int kPRowBf16 = kPassKeys + 8, kMainPassBytes = kPassMain * kH8KeyRowBytes;
    constexpr int kWarpsPerOwner = 8 / kCluster, kTilesPerOwner = 4 * kWarpsPerOwner, kChPerCta = kHeadDim / kCluster;
    extern __shared__ __align__(128) uint8_t smemRaw[];
    auto& sm = *reinterpret_cast<SmemH8Tile<kPassMain, kPassSwa, kCluster>*>(smemRaw);
    int const tidx = threadIdx.x, warp = tidx >> 5, lane = tidx & 31, g = lane >> 2;
    int const ha = 2 * (lane & 3), hb = ha + 1, hPair[2] = {ha, hb};
    int const rank = static_cast<int>(blockIdx.x), row = static_cast<int>(blockIdx.y);
    uint32_t const kSmem = smemAddr(sm.sK), qSmem = smemAddr(sm.sQ), pSmem = smemAddr(sm.sP);
    bool const useRowsIn = (kPassMain > 0) && (p.rowsIn != nullptr),
               useRowsOut = (kPassMain > 0) && (p.rowsOut != nullptr) && !useRowsIn;
    bool const qEarly = (p.flags & kH8FlagInputsReady) != 0U, mainEarly = (p.flags & kH8FlagMainReady) != 0U;
    if (tidx == 0)
    {
        uint32_t const mbarO = smemAddr(&sm.sMbarO);
        uint32_t const mbarML = smemAddr(&sm.sMbarML);
        asm volatile(
            "mbarrier.init.shared::cta.b64 [%0],1; mbarrier.init.shared::cta.b64 [%1],1;" ::"r"(mbarO), "r"(mbarML)
            : "memory");
        if (useRowsIn)
        {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(smemAddr(&sm.sMbarTma)) : "memory");
        }
        asm volatile(
            "fence.mbarrier_init.release.cluster; "
            "mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%2; "
            "mbarrier.arrive.expect_tx.shared::cta.b64 _,[%1],%3;" ::"r"(mbarO),
            "r"(mbarML), "r"(4096U * 4U), "r"(static_cast<uint32_t>(kCluster) * 64U)
            : "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    auto prepPass = [&](int mainColBase, int swaColBase, bool doMain, bool doSwa)
    {
        if (kPassMain > 0 && doMain && useRowsIn && tidx == 0)
        {
            uint8_t const* const src
                = p.rowsIn + (static_cast<int64_t>(row) * p.mainWidth + mainColBase) * kH8KeyRowBytes;
            asm volatile(
                "mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%3; fence.proxy.async.shared::cta; "
                "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%1],[%2],%3,[%0];" ::"r"(
                    smemAddr(&sm.sMbarTma)),
                "r"(kSmem), "l"(src), "r"(static_cast<uint32_t>(kMainPassBytes))
                : "memory");
        }
        if (kPassMain > 0 && doMain && tidx < kPassMain)
        {
            resolveMain(p, row, mainColBase + tidx, sm.sSlot[tidx], sm.sKind[tidx]);
        }
        if (kPassSwa > 0 && doSwa && tidx >= kPassMain && tidx < kPassKeys)
        {
            int const col = swaColBase + (tidx - kPassMain);
            int64_t const off = static_cast<int64_t>(row) * p.swaIdxStride + col;
            int64_t const slot = (col >= p.swaWidth)
                ? -1
                : ((p.flags & kH8FlagSwaI64) ? static_cast<int64_t const*>(p.swaIndices)[off]
                                             : static_cast<int64_t>(static_cast<int32_t const*>(p.swaIndices)[off]));
            bool const ok = (slot >= 0 && slot < p.swaCap);
            sm.sSlot[tidx] = ok ? static_cast<int32_t>(slot) : -1;
            sm.sKind[tidx] = ok ? 1 : 0;
        }
    };
    if (tidx < kH8Heads)
    {
        sm.sSink[tidx] = __ldg(p.sink + tidx) * kLog2EF;
        sm.sRunMax[tidx] = -CUDART_INF_F;
        sm.sRunSum[tidx] = 0.0F;
    }
    prepPass(rank * kNumPasses * kPassMain, rank * kNumPasses * kPassSwa, mainEarly, qEarly);
    bool const doPdl = (p.flags & kH8FlagUsePdl) != 0U, mainPrewait = mainEarly && !qEarly;
#pragma unroll
    for (int ph = 0; ph < 2; ++ph)
    {
        if (!kOutMxfp8 && doPdl && ph == (mainPrewait ? 1 : 0))
        {
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
        if (ph == (qEarly ? 0 : 1))
        {
            uint16_t const* const qp = p.q + static_cast<int64_t>(row) * (kH8Heads * kHeadDim);
            for (int c = tidx; c < 512; c += kThreads)
            {
                asm volatile(
                    "cp.async.cg.shared.global [%0],[%1],16;" ::"r"(qSmem + (c >> 6) * kH8KeyRowBytes + (c & 63) * 16),
                    "l"(qp + 8 * c)
                    : "memory");
            }
        }
        if (ph == 0 && doPdl && !(p.flags & kH8FlagPlainEdge))
        {
            asm volatile("griddepcontrol.wait;" ::: "memory");
        }
    }
    if (((p.flags & kH8FlagQRope) || (p.flags & kH8FlagORope)) && tidx < 64)
    {
        sm.sRope[tidx] = __ldg(p.qCosSin + static_cast<int64_t>(p.qPositions[row]) * 64 + tidx);
    }
    float oc[4][4] = {}, mRun[2] = {-CUDART_INF_F, -CUDART_INF_F};
    uint32_t const aLaneOff = (lane & 15) * kH8KeyRowBytes + 16 * (lane >> 4),
                   bLaneOff = (lane & 7) * kH8KeyRowBytes + 16 * ((lane >> 3) & 1),
                   pbLaneBase = pSmem + (lane & 7) * (kPRowBf16 * 2) + 16 * ((lane >> 3) & 1),
                   vLaneBase
        = kSmem + ((lane & 7) + 8 * (lane >> 4)) * kH8KeyRowBytes + 16 * ((lane >> 3) & 1) + 2 * (64 * warp);
#pragma unroll
    for (int pass = 0; pass < kNumPasses; ++pass)
    {
        int const mainColBase = (rank * kNumPasses + pass) * kPassMain,
                  swaColBase = (rank * kNumPasses + pass) * kPassSwa;
        bool const isLastPass = (pass == kNumPasses - 1);
        prepPass(mainColBase, swaColBase, pass > 0 || !mainEarly, pass > 0 || !qEarly);
        if (pass == 0)
        {
            asm volatile("cp.async.wait_all;" ::: "memory");
        }
        __syncthreads();
        if (pass == 0 && (p.flags & kH8FlagQRope))
        {
            int const pair = tidx & 31;
            uint32_t* const p32 = reinterpret_cast<uint32_t*>(sm.sQ + (tidx >> 5) * kKeyRowBf16 + 448 + 2 * pair);
            float const a = __uint_as_float((*p32 & 0xFFFFU) << 16), b = __uint_as_float(*p32 & 0xFFFF0000U),
                        c = sm.sRope[pair], sn = sm.sRope[32 + pair];
            *p32 = packBf16x2(__fmaf_rn(c, a, -__fmul_rn(sn, b)), __fmaf_rn(sn, a, __fmul_rn(c, b)));
        }
        if (kPassMain > 0 && !useRowsIn)
        {
            decodeRowsBatched<kNumWarps, false>(p, warp, lane, kSmem, sm.sSlot, sm.sKind, 0, kPassMain);
            if (useRowsOut)
            {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            }
        }
        if constexpr (kPassSwa > 0)
        {
            decodeRowsBatched<kNumWarps, true>(p, warp, lane, kSmem, sm.sSlot, sm.sKind, kPassMain, kPassSwa);
        }
        if (kPassMain > 0 && useRowsIn)
        {
            mbarWait<false>(smemAddr(&sm.sMbarTma), static_cast<uint32_t>(pass & 1));
        }
        __syncthreads();
        if (kPassMain > 0 && useRowsOut && tidx == 0)
        {
            uint8_t* const dst = p.rowsOut + (static_cast<int64_t>(row) * p.mainWidth + mainColBase) * kH8KeyRowBytes;
            asm volatile(
                "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2; cp.async.bulk.commit_group;" ::"l"(dst),
                "r"(kSmem), "r"(static_cast<uint32_t>(kMainPassBytes))
                : "memory");
        }
        float v[4] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
        if (warp < kKt)
        {
            float acc[4][4] = {};
            uint32_t const aRow = kSmem + (16 * warp) * kH8KeyRowBytes + aLaneOff, bRow = qSmem + bLaneOff;
#pragma unroll
            for (int j = 0; j < 32; ++j)
            {
                uint32_t a0, a1, a2, a3, b0, b1;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%6]; "
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%4,%5}, [%7];"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3), "=r"(b0), "=r"(b1)
                    : "r"(aRow + 32 * j), "r"(bRow + 32 * j));
                mmaM16N8K16(a0, a1, a2, a3, b0, b1, acc[j & 3]);
            }
            int const kl = 16 * warp + g;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                v[k] = (sm.sKind[kl + (k >= 2 ? 8 : 0)] != 0)
                    ? (((acc[0][k] + acc[1][k]) + (acc[2][k] + acc[3][k])) * p.scaleLog2)
                    : -CUDART_INF_F;
            }
            float wmA = fmaxf(v[0], v[2]), wmB = fmaxf(v[1], v[3]);
            warpReducePair<true>(wmA, wmB);
            if (g == 0)
            {
                sm.sTileMax[warp * kH8Heads + ha] = wmA;
                sm.sTileMax[warp * kH8Heads + hb] = wmB;
            }
        }
        __syncthreads();
        auto redKt = [&](float const* arr, int h, bool mx)
        {
            float r = arr[h];
#pragma unroll
            for (int w = 1; w < kKt; ++w)
            {
                r = mx ? fmaxf(r, arr[w * kH8Heads + h]) : (r + arr[w * kH8Heads + h]);
            }
            return r;
        };
#pragma unroll
        for (int s = 0; s < 2; ++s)
        {
            float const tm = redKt(sm.sTileMax, hPair[s], true), mn = fmaxf(mRun[s], tm);
            float const alpha
                = (tm <= -CUDART_INF_F) ? 1.0F : ((mRun[s] == -CUDART_INF_F) ? 0.0F : exp2Approx(mRun[s] - mn));
            mRun[s] = (tm > -CUDART_INF_F) ? mn : mRun[s];
            if (kNumPasses > 1 && pass > 0 && alpha != 1.0F)
            {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    oc[i][s] *= alpha;
                    oc[i][s + 2] *= alpha;
                }
            }
        }
        if (warp < kKt)
        {
            float pv[4];
            int const kl = 16 * warp + g;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                pv[k] = (v[k] > -CUDART_INF_F) ? exp2Approx(v[k] - mRun[k & 1]) : 0.0F;
                sm.sP[hPair[k & 1] * kPRowBf16 + kl + (k >= 2 ? 8 : 0)]
                    = __bfloat16_as_ushort(__float2bfloat16_rn(pv[k]));
            }
            float psA = pv[0] + pv[2], psB = pv[1] + pv[3];
            warpReducePair<false>(psA, psB);
            if (g == 0)
            {
                sm.sTileSum[warp * kH8Heads + ha] = psA;
                sm.sTileSum[warp * kH8Heads + hb] = psB;
            }
        }
        __syncthreads();
        if (isLastPass)
        {
            asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        }
        if (tidx < kH8Heads)
        {
            float const tm = redKt(sm.sTileMax, tidx, true), ts = redKt(sm.sTileSum, tidx, false);
            float rm = sm.sRunMax[tidx], rl = sm.sRunSum[tidx];
            if (tm > -CUDART_INF_F)
            {
                float const mn = fmaxf(rm, tm);
                rl = ((rm == -CUDART_INF_F) ? 0.0F : exp2Approx(rm - mn)) * rl + ts;
                rm = mn;
                sm.sRunMax[tidx] = mn;
                sm.sRunSum[tidx] = rl;
            }
            if (isLastPass)
            {
                uint32_t const mlOff = smemAddr(&sm.sClusML[(rank * kH8Heads + tidx) * 2]),
                               mbMl = smemAddr(&sm.sMbarML);
#pragma unroll
                for (int dest = 0; dest < kCluster; ++dest)
                {
                    uint32_t const dMl = mapaCluster(mlOff, dest), dMb = mapaCluster(mbMl, dest);
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0],{%1,%2},[%3];" ::"r"(dMl),
                        "f"(rm), "f"(rl), "r"(dMb)
                        : "memory");
                }
            }
        }
        uint32_t pb0[kKt], pb1[kKt];
#pragma unroll
        for (int ks = 0; ks < kKt; ++ks)
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(pb0[ks]), "=r"(pb1[ks])
                         : "r"(pbLaneBase + 32 * ks));
        }
        int const destCta = warp / kWarpsPerOwner, subW = warp % kWarpsPerOwner;
        uint32_t const mbO = mapaCluster(smemAddr(&sm.sMbarO), destCta);
#pragma unroll
        for (int half = 0; half < 2; ++half)
        {
#pragma unroll
            for (int ks = 0; ks < kKt; ++ks)
            {
#pragma unroll
                for (int i = 2 * half; i < 2 * half + 2; ++i)
                {
                    uint32_t v0, v1, v2, v3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                                 : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                                 : "r"(vLaneBase + (16 * ks) * kH8KeyRowBytes + 32 * i));
                    mmaM16N8K16(v0, v1, v2, v3, pb0[ks], pb1[ks], oc[i]);
                }
            }
            if (isLastPass)
            {
#pragma unroll
                for (int i = 2 * half; i < 2 * half + 2; ++i)
                {
                    uint32_t const d = mapaCluster(
                        smemAddr(&sm.sClusO[(rank * kTilesPerOwner + subW * 4 + i) * 128 + lane * 4]), destCta);
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];" ::"r"(
                            d),
                        "f"(oc[i][0]), "f"(oc[i][1]), "f"(oc[i][2]), "f"(oc[i][3]), "r"(mbO)
                        : "memory");
                }
            }
        }
        if (kNumPasses > 1 && !isLastPass)
        {
            if (kPassMain > 0 && useRowsOut && tidx == 0)
            {
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
            __syncthreads();
        }
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    mbarWait<true>(smemAddr(&sm.sMbarML), 0U);
    if (tidx < kH8Heads * kCluster)
    {
        constexpr uint32_t kClusMask = (kH8Heads * kCluster < 32) ? ((1U << (kH8Heads * kCluster)) - 1U) : 0xFFFFFFFFU;
        int const fh = tidx / kCluster, fsrc = tidx % kCluster, baseLane = (tidx & 31) - fsrc;
        float const rm = sm.sClusML[(fsrc * kH8Heads + fh) * 2], rl = sm.sClusML[(fsrc * kH8Heads + fh) * 2 + 1],
                    sinkLog2 = sm.sSink[fh];
        float top = fmaxf(sinkLog2, rm);
#pragma unroll
        for (int d = 1; d < kCluster; d <<= 1)
        {
            top = fmaxf(top, __shfl_xor_sync(kClusMask, top, d));
        }
        bool const fin = isfinite(top);
        float const fs = (rm > -CUDART_INF_F && fin) ? exp2Approx(rm - top) : 0.0F, part = fs * rl;
        sm.sClusFac[fh * (kCluster + 1) + fsrc] = fs;
        float den = (sinkLog2 > -CUDART_INF_F && fin) ? exp2Approx(sinkLog2 - top) : 0.0F;
#pragma unroll
        for (int k = 0; k < kCluster; ++k)
        {
            den += __shfl_sync(kClusMask, part, baseLane + k);
        }
        if (fsrc == 0)
        {
            sm.sClusFac[fh * (kCluster + 1) + kCluster] = (den > 0.0F && isfinite(den)) ? (1.0F / den) : 0.0F;
        }
    }
    __syncthreads();
    mbarWait<true>(smemAddr(&sm.sMbarO), 0U);
    int const chStart = rank * kChPerCta;
    float* const sAmax = reinterpret_cast<float*>(sm.sQ);
    int64_t const rowElemBase = static_cast<int64_t>(row) * (kH8Heads * kHeadDim), rowSfBase = sfRowOffset(row, 128);
    for (int base = 0; base < kTilesPerOwner; base += kNumWarps)
    {
        int const ti = base + warp, ch = chStart + 16 * ti + g;
        float f[4] = {}, aa = 0.0F, ab = 0.0F;
        if (ti < kTilesPerOwner)
        {
            float x[4] = {};
#pragma unroll
            for (int src = 0; src < kCluster; ++src)
            {
                float const fa = sm.sClusFac[ha * (kCluster + 1) + src], fb = sm.sClusFac[hb * (kCluster + 1) + src];
                float y0, y1, y2, y3;
                asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(y0), "=f"(y1), "=f"(y2), "=f"(y3)
                             : "r"(smemAddr(&sm.sClusO[(src * kTilesPerOwner + ti) * 128 + lane * 4])));
                x[0] = __fmaf_rn(fa, y0, x[0]);
                x[1] = __fmaf_rn(fb, y1, x[1]);
                x[2] = __fmaf_rn(fa, y2, x[2]);
                x[3] = __fmaf_rn(fb, y3, x[3]);
            }
            float const inv[2]
                = {sm.sClusFac[ha * (kCluster + 1) + kCluster], sm.sClusFac[hb * (kCluster + 1) + kCluster]};
            bool const doORope = ((p.flags & kH8FlagORope) != 0U) && (ch >= 448), isOdd = (g & 1) != 0;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                uint16_t wk = __bfloat16_as_ushort(__float2bfloat16_rn(x[k] * inv[k & 1]));
                if (doORope)
                {
                    int const pair = (ch + (k >= 2 ? 8 : 0) - 448) >> 1;
                    float const val = __uint_as_float(static_cast<uint32_t>(wk) << 16),
                                mate = __shfl_xor_sync(0xFFFFFFFFU, val, 4), cv = sm.sRope[pair],
                                sv = sm.sRope[32 + pair];
                    wk = __bfloat16_as_ushort(__float2bfloat16_rn(
                        isOdd ? __fmaf_rn(val, cv, -__fmul_rn(mate, sv)) : __fmaf_rn(val, cv, __fmul_rn(mate, sv))));
                }
                f[k] = __uint_as_float(static_cast<uint32_t>(wk) << 16);
                if constexpr (!kOutMxfp8)
                {
                    uint32_t const w32 = wk, pk = w32 | (__shfl_xor_sync(0xFFFFFFFFU, w32, 4) << 16);
                    int64_t const o = rowElemBase + hPair[k & 1] * kHeadDim + ch + (k >= 2 ? 8 : 0);
                    if ((g & 1) == 0)
                    {
                        *reinterpret_cast<uint32_t*>(p.out + o) = pk;
                    }
                }
            }
            if constexpr (kOutMxfp8)
            {
                aa = fmaxf(fabsf(f[0]), fabsf(f[2]));
                ab = fmaxf(fabsf(f[1]), fabsf(f[3]));
                warpReducePair<true>(aa, ab);
                if (g == 0)
                {
                    sAmax[warp * kH8Heads + ha] = aa;
                    sAmax[warp * kH8Heads + hb] = ab;
                }
            }
        }
        if constexpr (kOutMxfp8)
        {
            __syncthreads();
            if (ti < kTilesPerOwner)
            {
                uint32_t expH[2];
                float rcp[2];
                mxfp8ExpRecip(fmaxf(aa, sAmax[(warp ^ 1) * kH8Heads + ha]), expH[0], rcp[0]);
                mxfp8ExpRecip(fmaxf(ab, sAmax[(warp ^ 1) * kH8Heads + hb]), expH[1], rcp[1]);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    uint16_t q16;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;"
                        : "=h"(q16)
                        : "f"(0.0F), "f"(__fmul_rn(f[k], rcp[k & 1])));
                    uint32_t p4 = static_cast<uint32_t>(q16 & 0xFFU);
                    p4 |= (__shfl_xor_sync(0xFFFFFFFFU, p4, 4) << 8);
                    p4 |= (__shfl_xor_sync(0xFFFFFFFFU, p4, 8) << 16);
                    int64_t const o = rowElemBase + hPair[k & 1] * kHeadDim + ch + (k >= 2 ? 8 : 0);
                    if ((g & 3) == 0)
                    {
                        *reinterpret_cast<uint32_t*>(p.outFp8 + o) = p4;
                    }
                }
                if ((warp & 1) == 0 && g == 0)
                {
                    int const bh = (chStart + 16 * ti) >> 5, b0 = ha * 16 + bh, b1 = hb * 16 + bh;
                    p.outSf[rowSfBase + static_cast<int64_t>(b0 >> 2) * 512 + (b0 & 3)] = static_cast<uint8_t>(expH[0]);
                    p.outSf[rowSfBase + static_cast<int64_t>(b1 >> 2) * 512 + (b1 & 3)] = static_cast<uint8_t>(expH[1]);
                }
            }
            if constexpr (kTilesPerOwner > kNumWarps)
            {
                __syncthreads();
            }
        }
    }
    if constexpr (kOutMxfp8)
    {
        constexpr bool kC8 = (kChPerCta == 64);
        constexpr int kPH = kC8 ? 1 : (kChPerCta / 128);
        if (tidx < kH8Heads * kPH)
        {
            int const ph = tidx / kPH, b = ph * 16 + (chStart >> 5) + (kC8 ? 0 : (tidx % kPH) * 4);
            int64_t const off = static_cast<int64_t>(b >> 2) * 512 + (b & 3);
            for (int pr = p.rows + row; pr < p.sfRows; pr += p.rows)
            {
                *reinterpret_cast<std::conditional_t<kC8, uint16_t, uint32_t>*>(p.outSf + sfRowOffset(pr, 128) + off)
                    = 0U;
            }
        }
    }
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (kOutMxfp8 && doPdl)
    {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    if (kPassMain > 0 && useRowsOut && tidx == 0)
    {
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
#else
    asm volatile("trap;");
#endif
}

template <int kN, bool kIsNorm, bool kStoreNorm, bool kUsePdl>
__global__ void __launch_bounds__(kN / 8, kIsNorm ? 4 : 2) lowMMxfp8Sm103Kernel(uint16_t const* x,
    uint16_t const* __restrict__ w, int32_t const* positions, float const* __restrict__ cosSin,
    uint16_t* __restrict__ y, uint8_t* __restrict__ q, uint8_t* __restrict__ s, int32_t m, int64_t strideXm, float eps)
{
#if defined(CSA2_SM103_H8_ARCH_SUPPORTED)
    constexpr int kNumBlks = kN / 32;
    int const row = static_cast<int>(blockIdx.x), tidx = static_cast<int>(threadIdx.x);
    if (row >= m)
    {
        if constexpr (kUsePdl)
        {
            asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
        }
        if (tidx < kN / 128)
        {
            *reinterpret_cast<uint32_t*>(s + sfRowOffset(row, kNumBlks) + static_cast<int64_t>(tidx) * 512) = 0U;
        }
        return;
    }
    uint4 const wr = kIsNorm ? *reinterpret_cast<uint4 const*>(w + tidx * 8) : uint4{};
    __shared__ float sBuf[64];
    if constexpr (kUsePdl)
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    uint4 const xRaw = *reinterpret_cast<uint4 const*>(x + static_cast<int64_t>(row) * strideXm + tidx * 8);
    if constexpr (!kIsNorm)
    {
        if (tidx < 64)
        {
            sBuf[tidx] = __ldg(cosSin + static_cast<int64_t>(positions[row]) * 64 + tidx);
        }
        __syncthreads();
    }
    if constexpr (kUsePdl)
    {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    uint32_t const xW[4] = {xRaw.x, xRaw.y, xRaw.z, xRaw.w}, wW[4] = {wr.x, wr.y, wr.z, wr.w};
    float xv[8], sq = 0.0F, amax = 0.0F, recip = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        unpackBf16x2(xv + 2 * i, xW[i]);
        if constexpr (kIsNorm)
        {
            sq = __fmaf_rn(xv[2 * i], xv[2 * i], __fmaf_rn(xv[2 * i + 1], xv[2 * i + 1], sq));
        }
    }
    if constexpr (kIsNorm)
    {
        sq = warpSum(sq);
        if ((tidx & 31) == 0)
        {
            sBuf[tidx >> 5] = sq;
        }
        __syncthreads();
        static_assert(kN == 1280, "N=1280 expected");
        float const inv = rsqrtf((sBuf[0] + sBuf[1] + sBuf[2] + sBuf[3] + sBuf[4]) * (1.0F / 1280.0F) + eps);
        uint32_t yp[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            float wv[2];
            unpackBf16x2(wv, wW[i]);
            yp[i] = packBf16x2(
                __fmul_rn(__fmul_rn(xv[2 * i], inv), wv[0]), __fmul_rn(__fmul_rn(xv[2 * i + 1], inv), wv[1]));
            unpackBf16x2(xv + 2 * i, yp[i]);
            amax = fmaxf(amax, fmaxf(fabsf(xv[2 * i]), fabsf(xv[2 * i + 1])));
        }
        if constexpr (kStoreNorm)
        {
            *reinterpret_cast<uint4*>(y + static_cast<int64_t>(row) * kN + tidx * 8) = {yp[0], yp[1], yp[2], yp[3]};
        }
    }
    else
    {
        int const chH = (tidx & 63) * 8, pb = (chH - 448) >> 1;
#pragma unroll
        for (int p = 0; p < 4; ++p)
        {
            if (chH >= 448)
            {
                float const c = sBuf[pb + p], sn = sBuf[32 + pb + p];
                uint32_t const pk = packBf16x2(__fmaf_rn(xv[2 * p], c, __fmul_rn(xv[2 * p + 1], sn)),
                    __fmaf_rn(xv[2 * p + 1], c, -__fmul_rn(xv[2 * p], sn)));
                unpackBf16x2(xv + 2 * p, pk);
            }
            amax = fmaxf(amax, fmaxf(fabsf(xv[2 * p]), fabsf(xv[2 * p + 1])));
        }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
    uint32_t exp = 0;
    uint16_t h[4];
    mxfp8ExpRecip(amax, exp, recip);
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;"
            : "=h"(h[i])
            : "f"(__fmul_rn(xv[2 * i + 1], recip)), "f"(__fmul_rn(xv[2 * i], recip)));
    }
    *reinterpret_cast<uint2*>(q + static_cast<int64_t>(row) * kN + tidx * 8)
        = uint2{uint32_t{h[0]} | (uint32_t{h[1]} << 16), uint32_t{h[2]} | (uint32_t{h[3]} << 16)};
    if ((tidx & 3) == 0)
    {
        s[sfRowOffset(row, kNumBlks) + static_cast<int64_t>(tidx >> 4) * 512 + ((tidx >> 2) & 3)]
            = static_cast<uint8_t>(exp);
    }
#else
    asm volatile("trap;");
#endif
}

template <typename KernelFn, typename... Args>
void launchEx(dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, int clus, KernelFn fn, Args&&... args)
{
    cudaLaunchAttribute attrs[2];
    cudaLaunchConfig_t cfg{grid, block, smem, stream, attrs, 0};
    if (pdl)
    {
        attrs[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[cfg.numAttrs++].val.programmaticStreamSerializationAllowed = 1;
    }
    if (clus > 1)
    {
        attrs[cfg.numAttrs].id = cudaLaunchAttributeClusterDimension;
        attrs[cfg.numAttrs++].val.clusterDim = {static_cast<unsigned int>(clus), 1U, 1U};
    }
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, std::forward<Args>(args)...));
}

template <typename Fn>
bool prepH8(Fn fn, size_t sm, size_t maxOptin)
{
    cudaFuncAttributes a{};
    return (cudaFuncGetAttributes(&a, fn) == cudaSuccess && a.sharedSizeBytes + sm <= maxOptin
               && (sm <= 48 * 1024
                   || cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm))
                       == cudaSuccess))
        || (static_cast<void>(cudaGetLastError()), false);
}

template <int kM, int kS, int kP, int kC>
bool prepPair(size_t maxOptin)
{
    constexpr size_t kSmem = sizeof(SmemH8Tile<kM, kS, kC>);
    return prepH8(&h8SparseDecodeKernel<kM, kS, kP, kC, false>, kSmem, maxOptin)
        && prepH8(&h8SparseDecodeKernel<kM, kS, kP, kC, true>, kSmem, maxOptin);
}

template <int kM, int kS, int kP, int kC, bool kMx>
void launchH8Cfg(H8SparseDecodeParams const& params, bool pdl, cudaStream_t stream)
{
    launchEx(dim3(kC, params.rows, 1), dim3(kThreads, 1, 1), sizeof(SmemH8Tile<kM, kS, kC>), stream, pdl, kC,
        &h8SparseDecodeKernel<kM, kS, kP, kC, kMx>, params);
}

template <int kN, bool kIsNorm, bool kStoreNorm>
void launchLowMCfg(void const* x, void const* weight, int32_t const* positions, float const* cosSin, void* yOpt,
    uint8_t* qOut, uint8_t* sOut, int32_t numRows, int64_t strideXm, float eps, bool enablePdl, cudaStream_t stream)
{
    auto const fn = enablePdl ? &lowMMxfp8Sm103Kernel<kN, kIsNorm, kStoreNorm, true>
                              : &lowMMxfp8Sm103Kernel<kN, kIsNorm, kStoreNorm, false>;
    launchEx(dim3(((numRows + 127) / 128) * 128, 1, 1), dim3(kN / 8, 1, 1), 0, stream, enablePdl, 1, fn,
        static_cast<uint16_t const*>(x), static_cast<uint16_t const*>(weight), positions, cosSin,
        static_cast<uint16_t*>(yOpt), qOut, sOut, numRows, strideXm, eps);
}
} // namespace

bool isSupported()
{
    static std::array<std::atomic<int>, kMaxDevices> devState{};
    static std::mutex initMu;
    int const dev = common::getDevice();
    bool const inR = (dev >= 0 && dev < kMaxDevices);
    if (int const s = inR ? devState[dev].load(std::memory_order_acquire) : 0; s != 0)
    {
        return s > 0;
    }
    std::lock_guard<std::mutex> const lock(initMu);
    if (int const s = inR ? devState[dev].load(std::memory_order_relaxed) : 0; s != 0)
    {
        return s > 0;
    }
    bool const is103 = (common::getSMVersion() == 103);
    size_t const maxOptin = is103 ? static_cast<size_t>(common::getMaxSharedMemoryPerBlockOptin()) : 0;
    bool const ok = is103 && prepPair<64, 16, 1, 8>(maxOptin) && prepPair<64, 16, 2, 4>(maxOptin)
        && prepPair<0, 32, 1, 4>(maxOptin) && prepPair<0, 64, 1, 2>(maxOptin);
    if (inR && (ok || !is103))
    {
        devState[dev].store(ok ? 1 : -1, std::memory_order_release);
    }
    return ok;
}

void runH8SparseDecode(H8SparseDecodeParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSupported() && params.rows > 0 && params.swaWidth == 128
            && (params.mainWidth == 0 || params.mainWidth == 512),
        "CSA2 H8 requires SM103, rows>0, swaWidth=128, mainWidth in {0,512} (got rows=%d, swaWidth=%d, mainWidth=%d)",
        params.rows, params.swaWidth, params.mainWidth);
    bool const pdl = ((params.flags & kH8FlagUsePdl) != 0U) && ((params.flags & kH8FlagPlainEdge) == 0U);
    auto go = [&](auto outMx)
    {
        constexpr bool kMx = decltype(outMx)::value;
        if (params.mainWidth == 0)
        {
            params.rows <= 32 ? launchH8Cfg<0, 32, 1, 4, kMx>(params, pdl, stream)
                              : launchH8Cfg<0, 64, 1, 2, kMx>(params, pdl, stream);
        }
        else
        {
            params.rows <= 32 ? launchH8Cfg<64, 16, 1, 8, kMx>(params, pdl, stream)
                              : launchH8Cfg<64, 16, 2, 4, kMx>(params, pdl, stream);
        }
    };
    params.outMxfp8 ? go(std::true_type{}) : go(std::false_type{});
}

void runLowMMxfp8(bool isNorm1280, void const* x, void const* weight, int32_t const* positions, float const* cosSin,
    void* yOpt, uint8_t* qOut, uint8_t* sOut, int32_t numRows, int64_t strideXm, float eps, bool enablePdl,
    cudaStream_t stream)
{
    if (numRows > 0)
    {
        TLLM_CHECK_WITH_INFO(
            isSupported(), "CSA2 SM103 low-M MXFP8 requires an SM103 (sm_103a) build and GPU (rows=%d)", numRows);
        if (isNorm1280)
        {
            yOpt ? launchLowMCfg<1280, true, true>(
                x, weight, positions, cosSin, yOpt, qOut, sOut, numRows, strideXm, eps, enablePdl, stream)
                 : launchLowMCfg<1280, true, false>(
                     x, weight, positions, cosSin, yOpt, qOut, sOut, numRows, strideXm, eps, enablePdl, stream);
        }
        else
        {
            launchLowMCfg<4096, false, false>(
                x, weight, positions, cosSin, yOpt, qOut, sOut, numRows, strideXm, eps, enablePdl, stream);
        }
    }
}
#endif // defined(PLACEHOLDER_KERNELS)
} // namespace kernels::csa2Sm103

TRTLLM_NAMESPACE_END
