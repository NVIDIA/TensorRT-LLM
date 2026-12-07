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

// SM103 (sm_103a) lossless CSA2 auxiliary kernels: PrefixGatherV4, DecBank20 V3, GatherRmsNormBf16D512.

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/csa2Sm103Kernels/csa2Sm103Kernels.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits>

#if defined(__CUDA_ARCH__)                                                                                             \
    && (defined(__CUDA_ARCH_FEAT_SM103_ALL) || (defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ == 1030))
#define CSA2_SM103_AUX_ARCH_SUPPORTED 1
#endif

TRTLLM_NAMESPACE_BEGIN

namespace kernels::csa2Sm103
{
namespace
{

constexpr int32_t kSelBit = 0x40000000, kScaleMask = 0x1FF;
constexpr float kLog2e = 1.4426950408889634F;

struct alignas(32) U32x8
{
    uint32_t v[8];
};

inline int32_t pow2Shift(int64_t v)
{
    return (v > 0 && (v & (v - 1)) == 0) ? __builtin_ctzll(v) : -1;
}

#if defined(CSA2_SM103_AUX_ARCH_SUPPORTED)

__device__ __forceinline__ void stgV8(void* ptr, U32x8 const& r)
{
    asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]),
                 "r"(r.v[3]), "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7])
                 : "memory");
}

__device__ __forceinline__ uint32_t f16x2Splat(float v)
{
    __half2 const h = __float2half2_rn(v);
    return *reinterpret_cast<uint32_t const*>(&h);
}

__device__ __forceinline__ float2 e4m3x2ToF2(uint16_t raw)
{
    uint32_t h2 = 0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw));
    return __half22float2(*reinterpret_cast<__half2 const*>(&h2));
}

__device__ __forceinline__ uint32_t packFp8x4(float a0, float a1, float a2, float a3)
{
    uint32_t out = 0;
    asm("{.reg .b16 l,h; cvt.rn.satfinite.e4m3x2.f32 l,%2,%1; cvt.rn.satfinite.e4m3x2.f32 h,%4,%3; mov.b32 %0,{l,h};}"
        : "=r"(out)
        : "f"(a0), "f"(a1), "f"(a2), "f"(a3));
    return out;
}

__device__ __forceinline__ int64_t lookupSlot(int32_t const* tbl, int64_t req, int64_t pos, int32_t rows, int32_t cols,
    int64_t stride, int64_t ps, int32_t sh, int64_t maxPos, int64_t cap)
{
    if (pos < 0 || pos >= maxPos || req < 0 || req >= rows)
        return -1LL;
    int64_t const col = (sh >= 0) ? (pos >> sh) : (pos / ps), rem = (sh >= 0) ? (pos & ((1LL << sh) - 1)) : (pos % ps);
    int64_t const phys = (col < cols) ? static_cast<int64_t>(__ldg(tbl + req * stride + col)) : -1LL;
    int64_t const sl = (phys >= 0) ? ((sh >= 0) ? ((phys << sh) + rem) : (phys * ps + rem)) : -1LL;
    return (sl >= 0 && sl < cap) ? sl : -1LL;
}

__device__ __forceinline__ U32x8 decodeMainRow32(
    uint8_t const* rBase, int slane, bool qpow2, bool premul, uint32_t qpair, float quant)
{
    uint4 const m4 = __ldg(reinterpret_cast<uint4 const*>(rBase + slane * 16));
    uint32_t const sc = __ldg(reinterpret_cast<uint16_t const*>(rBase + 256 + slane * 2));
    uint32_t const ws[4] = {m4.x, m4.y, m4.z, m4.w};
    U32x8 out;
#pragma unroll
    for (int g = 0; g < 2; ++g)
    {
        uint32_t const sb = (g == 0) ? (sc & 0xFFU) : (sc >> 8);
        uint32_t gs = 0;
        if (qpow2)
        {
            asm("{.reg .b16 s; prmt.b32 %0,%1,0,0x0000; cvt.u16.u32 s,%0; cvt.rn.f16x2.e4m3x2 %0,s;}"
                : "=r"(gs)
                : "r"(sb));
            if (premul)
                asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(gs) : "r"(qpair));
        }
        float const fac = qpow2 ? 0.0F : e4m3x2ToF2(static_cast<uint16_t>(sb)).x;
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            uint32_t const src = ws[2 * g + (i >> 1)] >> (16 * (i & 1));
            uint32_t l = 0, h = 0;
            asm("{.reg .b8 a,b; cvt.u8.u32 a,%2; cvt.u8.u32 b,%3; cvt.rn.f16x2.e2m1x2 %0,a; cvt.rn.f16x2.e2m1x2 %1,b;}"
                : "=r"(l), "=r"(h)
                : "r"(src & 0xFFU), "r"((src >> 8) & 0xFFU));
            if (qpow2)
            {
                asm("mul.rn.f16x2 %0,%0,%2; mul.rn.f16x2 %1,%1,%2;" : "+r"(l), "+r"(h) : "r"(gs));
                if (!premul)
                    asm("mul.rn.f16x2 %0,%0,%2; mul.rn.f16x2 %1,%1,%2;" : "+r"(l), "+r"(h) : "r"(qpair));
                asm("{.reg .b16 x,y; cvt.rn.satfinite.e4m3x2.f16x2 x,%1; cvt.rn.satfinite.e4m3x2.f16x2 y,%2; mov.b32 "
                    "%0,{x,y};}"
                    : "=r"(out.v[4 * g + i])
                    : "r"(l), "r"(h));
            }
            else
            {
                float2 const p0 = __half22float2(*reinterpret_cast<__half2 const*>(&l)),
                             p1 = __half22float2(*reinterpret_cast<__half2 const*>(&h));
                out.v[4 * g + i] = packFp8x4(__fmul_rn(p0.x, fac) * quant, __fmul_rn(p0.y, fac) * quant,
                    __fmul_rn(p1.x, fac) * quant, __fmul_rn(p1.y, fac) * quant);
            }
        }
    }
    return out;
}

__device__ __forceinline__ int32_t findPiece(int32_t const* desc, int32_t pieces, int32_t col, int64_t val)
{
    int32_t lo = 0, hi = pieces - 1;
    while (lo < hi)
    {
        int32_t const m = (lo + hi + 1) >> 1;
        bool const ge = val >= __ldg(desc + static_cast<int64_t>(m) * 5 + col);
        lo = ge ? m : lo, hi = ge ? hi : (m - 1);
    }
    return lo;
}

__device__ __forceinline__ int64_t bcastI64(int64_t v, int32_t lane)
{
    uint32_t const lo = __shfl_sync(0xFFFFFFFFU, static_cast<uint32_t>(v), lane),
                   hi = __shfl_sync(0xFFFFFFFFU, static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32), lane);
    return static_cast<int64_t>((static_cast<uint64_t>(hi) << 32) | lo);
}

__device__ __forceinline__ int32_t resolveRow(int32_t slane, int32_t hwBase, bool active, bool zeroOnly,
    uint8_t const* pool, int64_t stride, int32_t const* pages, int64_t const* starts, int64_t const* offsets,
    int64_t row, int32_t& rh, int64_t& eh, int64_t cap, int32_t cols, int64_t pStride, int64_t pSize, int32_t pShift,
    int32_t reqN, bool isSwa, uint8_t const*& rBase)
{
    int32_t kd = 3;
    uintptr_t rb = 0;
    if (slane == 0 && active)
    {
        kd = 0;
        if (!zeroOnly)
        {
            if (rh < 0 || rh >= reqN || row >= eh)
            {
                int32_t lo = 0, hi = reqN;
                while (lo < hi)
                {
                    int32_t const c = (lo + hi) >> 1;
                    row < __ldg(offsets + c + 1) ? (hi = c) : (lo = c + 1);
                }
                rh = lo, eh = (lo < reqN) ? __ldg(offsets + lo + 1) : -1LL;
            }
            int64_t const lg = (rh < reqN) ? (row - __ldg(offsets + rh) + (isSwa ? __ldg(starts + rh) : 0LL)) : -1LL;
            if (int64_t const sl = lookupSlot(pages, rh, lg, reqN, cols, pStride, pSize, pShift, 0x7FFFFFFFLL, cap);
                sl >= 0)
                kd = 1, rb = reinterpret_cast<uintptr_t>(pool + sl * stride);
        }
    }
    rBase = reinterpret_cast<uint8_t const*>(static_cast<uintptr_t>(bcastI64(static_cast<int64_t>(rb), hwBase)));
    return __shfl_sync(0xFFFFFFFFU, kd, hwBase);
}

__device__ __forceinline__ int32_t emitBallot(
    bool ok, int64_t br, int32_t tot, uint32_t below, int32_t cap, int32_t* idx)
{
    uint32_t const b = __ballot_sync(0xFFFFFFFFU, ok);
    if (int32_t const dst = tot + __popc(b & below); ok && dst < cap)
        idx[dst] = static_cast<int32_t>(br);
    return tot + __popc(b);
}

#endif

__launch_bounds__(256) __global__
    void prefixGatherFusedV4Kernel(PrefixGatherV4Params const p, int32_t pageShift, int32_t keyBlocks)
{
#if defined(CSA2_SM103_AUX_ARCH_SUPPORTED)
    int const tid = threadIdx.x, block = blockIdx.x;
    if (block < keyBlocks)
    {
        int const klane = tid & 3, baseLane = (tid & 31) & ~3;
        int64_t const key = static_cast<int64_t>(block) * 64 + (tid >> 2);
        int64_t sl = -1LL;
        if (klane == 0 && key < p.totalKeys)
        {
            int32_t const* const dp
                = p.descriptors + static_cast<int64_t>(findPiece(p.descriptors, p.pieces, 2, key)) * 5;
            sl = lookupSlot(p.table, __ldg(dp), key - __ldg(dp + 2), p.tableRows, p.columns, p.tableStride, p.pageSize,
                pageShift, p.maxPositions, p.capacity);
        }
        sl = bcastI64(sl, baseLane);
        if (key >= p.totalKeys)
            return;
        bool const ok = sl >= 0;
        int64_t const base = ok ? ((sl >> 6) * (64LL * 17LL)) : 0LL, rw = sl & 63LL;
        *reinterpret_cast<uint4*>(p.keysOut + key * 16LL + klane * 4) = ok
            ? __ldg(reinterpret_cast<uint4 const*>(p.pages + base + rw * 16LL + klane * 4))
            : make_uint4(0U, 0U, 0U, 0U);
        if (klane == 0)
            p.scalesOut[key] = ok ? static_cast<int32_t>(__ldg(p.pages + base + 64LL * 16LL + rw)) : 0,
            p.validOut[key] = ok ? 1U : 0U;
    }
    else if (int32_t const r = (block - keyBlocks) * 256 + tid; r < p.rows)
    {
        int32_t const* const dp = p.descriptors + static_cast<int64_t>(findPiece(p.descriptors, p.pieces, 4, r)) * 5;
        int32_t const width = __ldg(dp + 1), start = __ldg(dp + 2);
        int64_t const q = static_cast<int64_t>(__ldg(dp + 3)) + (r - __ldg(dp + 4)), n = p.rows, r64 = r;
        int64_t const vis = p.visibleInt32 ? static_cast<int64_t>(__ldg(static_cast<int32_t const*>(p.visible) + q))
                                           : __ldg(static_cast<int64_t const*>(p.visible) + q);
        int32_t const end = static_cast<int32_t>(min(static_cast<int64_t>(width), max(int64_t{0}, vis)));
        p.rowsOut[r64] = start, p.rowsOut[n + r64] = start + end, p.rowsOut[2 * n + r64] = end,
        p.rowsOut[3 * n + r64] = width, p.rowsOut[4 * n + r64] = 0;
    }
#else
    asm volatile("trap;");
#endif
}

__launch_bounds__(128) __global__ void sharedCompactWlV3Kernel(SharedCompactWlV3Params const p, int32_t pageShift)
{
#if defined(CSA2_SM103_AUX_ARCH_SUPPORTED)
    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int32_t const q = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    __shared__ int32_t warpWords[4];
    int32_t mainWord = 0;
    if (q < p.count)
    {
        int64_t const req = __ldg(p.p64[0] + q), pos = __ldg(p.positions + q), swaCap = p.d[2], ps = p.d[3],
                      maxPos = p.d[4], reqN = p.d[5], cap = p.d[6], win = p.d[7];
        bool const reqOk = (reqN > 0) && (req >= 0) && (req < reqN);
        int32_t const sReq = reqOk ? static_cast<int32_t>(req) : 0, cap32 = static_cast<int32_t>(cap);
        int64_t swaStart = 0, swaBeg = 0, swaEnd = 0, mainBeg = 0, mainEnd = 0;
        if (reqOk)
        {
            int64_t const first = __ldg(p.p64[1] + sReq);
            swaStart = max(
                int64_t{0}, max(__ldg(p.p64[2] + sReq), static_cast<int64_t>(__ldg(p.positions + first)) - win + 1));
            if (q == first && lane == 0)
                p.swaStarts[sReq] = swaStart;
            swaBeg = __ldg(p.p64[3] + sReq), swaEnd = __ldg(p.p64[3] + sReq + 1);
            mainBeg = __ldg(p.p64[4] + sReq), mainEnd = __ldg(p.p64[4] + sReq + 1);
        }
        uint32_t const below = (1U << lane) - 1U;
        int32_t total = 0, *const idxRow = p.indices + static_cast<int64_t>(q) * cap;
        for (int32_t chunk = 0; chunk < p.swaWidth; chunk += 32)
        {
            int32_t const col = chunk + lane;
            int64_t const sl = (col < p.swaWidth) ? __ldg(p.swaSlots + q * p.swaRs + col * p.swaCs) : -1LL;
            int64_t const br = swaBeg + (pos - p.swaWidth + 1 + col) - swaStart;
            bool const ok
                = reqOk && (col < p.swaWidth) && (sl >= 0) && (sl < swaCap) && (br >= swaBeg) && (br < swaEnd);
            if (ok)
                p.selected[br] = 1;
            total = emitBallot(ok, br, total, below, cap32, idxRow);
        }
        int64_t const domain = mainEnd - mainBeg, limit = min(__ldg(p.p64[5] + q), maxPos);
        for (int32_t chunk = 0; chunk < p.mainWidth; chunk += 128)
        {
            int64_t ls[4], sls[4];
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                int32_t const col = chunk + 32 * u + lane;
                int64_t const off = q * p.mainRs + col * p.mainCs;
                ls[u] = (col < p.mainWidth)
                    ? (p.logicalInt64 ? __ldg(static_cast<int64_t const*>(p.mainLogical) + off)
                                      : static_cast<int64_t>(__ldg(static_cast<int32_t const*>(p.mainLogical) + off)))
                    : -1LL;
                sls[u] = (col < p.mainWidth && p.premapped) ? __ldg(p.mainSlots + q * p.slotRs + col * p.slotCs)
                                                            : lookupSlot(p.table, req, ls[u], p.tableRows, p.tableCols,
                                                                p.tableStride, ps, pageShift, limit, p.mainCapacity);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                int64_t const lg = ls[u], sl = sls[u], br = mainBeg + lg;
                bool const ok = reqOk && (lg >= 0) && (lg < domain) && (sl >= 0) && (sl < p.mainCapacity);
                if (ok)
                {
                    int32_t cur = p.selected[br];
                    if ((cur & kSelBit) == 0 && ((cur = atomicOr(p.selected + br, kSelBit)) & kSelBit) == 0)
                    {
                        uint4 const* const p4 = reinterpret_cast<uint4 const*>(p.mainPool + sl * p.mainStride + 256);
                        uint4 const a = __ldg(p4), b4 = __ldg(p4 + 1);
                        uint32_t const sw[8] = {a.x, a.y, a.z, a.w, b4.x, b4.y, b4.z, b4.w};
                        int32_t mx = -1;
#pragma unroll
                        for (int i = 0; i < 32; ++i)
                            if (int32_t const v = static_cast<int32_t>((sw[i >> 2] >> (8 * (i & 3))) & 255U); v < 127)
                                mx = max(mx, v);
                        if (int32_t const w = max(0, mx + 1); w > 0)
                            atomicOr(p.selected + br, w), mainWord = max(mainWord, w);
                        if (int32_t const pw = atomicAdd(&p.wl[2][0], 1); pw < p.wlCap && sl < 0x7FFFFFFFLL)
                            p.wl[0][pw] = static_cast<int32_t>(br), p.wl[1][pw] = static_cast<int32_t>(sl);
                        else
                            p.wl[2][3] = 1;
                    }
                    mainWord = max(mainWord, cur & kScaleMask);
                }
                total = emitBallot(ok, br, total, below, cap32, idxRow);
            }
        }
        int32_t const clamped = min(total, cap32);
        for (int32_t col = clamped + lane; col < cap32; col += 32)
            idxRow[col] = -1;
        if (lane == 0)
            idxRow[0] = (clamped < 1) ? 0 : idxRow[0], p.lengths[q] = max(clamped, 1);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mainWord = max(mainWord, __shfl_xor_sync(0xFFFFFFFFU, mainWord, off));
    if (lane == 0)
        warpWords[warp] = mainWord;
    __syncthreads();
    if (tid == 0)
        if (int32_t const val = max(max(warpWords[0], warpWords[1]), max(warpWords[2], warpWords[3])); val > 0)
            atomicMax(p.selected, val);
#else
    asm volatile("trap;");
#endif
}

__launch_bounds__(256) __global__
    void sharedDecodeWlV3Kernel(SharedDecodeWlV3Params const p, int32_t swaPageShift, int32_t mainPageShift)
{
#if defined(CSA2_SM103_AUX_ARCH_SUPPORTED)
    int const tid = threadIdx.x, hw = tid >> 4, slane = tid & 15, hwBase = (tid & 31) & 16, firstCh = slane * 32;
    int64_t const mainBase = p.d[0], swaPs = p.d[1], mainPs = p.d[2], reuse = p.d[4], par = p.d[5],
                  strideRows = static_cast<int64_t>(gridDim.x) * 16;
    int32_t const reqN = static_cast<int32_t>(p.d[3]), scaleBits = __float_as_int(__ldg(p.sc[0]));
    bool const scaleChanged = (reuse == 0) || (__ldg(p.mainScales + par) != scaleBits);
    int32_t const wlCnt = __ldg(p.wlMeta + 0), wlDec = __ldg(p.wlMeta + 1 + par), overflow = __ldg(p.wlMeta + 3);
    if (blockIdx.x == 0 && tid == 0)
    {
        float const dq = *p.sc[2], b1 = (*p.sc[1]) * dq * p.softmaxScale;
        p.mainScales[1 - par] = scaleBits, p.wlMeta[1 + (1 - par)] = wlCnt, *p.counter = 0U;
        p.bmm1Scale[0] = b1, p.bmm1Scale[1] = b1 * kLog2e, *p.bmm2Scale = dq;
    }
    float const quant = __int_as_float(scaleBits);
    uint32_t const qbits = static_cast<uint32_t>(scaleBits), qpair = f16x2Splat(quant);
    int32_t const qexp = static_cast<int32_t>((qbits >> 23) & 255U) - 127;
    bool const qpow2 = ((qbits & 0x807FFFFFU) == 0U) && (qexp >= -24) && (qexp <= 15),
               premul = qpow2 && (qexp >= -5) && (qexp <= 4);

    int32_t rh = -1;
    int64_t eh = -1;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 16 + hw; row < mainBase; row += strideRows)
    {
        uint8_t const* rBase = nullptr;
        int32_t const kd = resolveRow(slane, hwBase, row == 0 || __ldg(p.selected + row) != 0, row == 0, p.swaPool,
            p.swaStride, p.swaPages, p.p64[0], p.p64[1], row, rh, eh, p.swaCapacity, p.swaPageCols, p.swaPageStride,
            swaPs, swaPageShift, reqN, true, rBase);
        if (kd == 3)
            continue;
        U32x8 out{};
        if (kd != 0)
        {
            U32x8 w;
            asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(w.v[0]), "=r"(w.v[1]), "=r"(w.v[2]), "=r"(w.v[3])
                         : "l"(rBase + firstCh));
            asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(w.v[4]), "=r"(w.v[5]), "=r"(w.v[6]), "=r"(w.v[7])
                         : "l"(rBase + firstCh + 16));
            int32_t const sb = __ldg(rBase + 512 + slane), expEff = sb - 127 + qexp;
            float const fac = __uint_as_float(static_cast<uint32_t>(sb & 255) << 23);
            bool const fast = qpow2 && sb >= 10 && sb <= 245 && expEff >= -24 && expEff <= 15;
            uint32_t const sc2 = fast ? f16x2Splat(fac * quant) : 0U;
            if (qpow2 && expEff == 0)
                out = w;
            else
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (fast)
                        asm("{.reg .b16 a,b,x,y; .reg .b32 l,h; mov.b32 {a,b},%1; cvt.rn.f16x2.e4m3x2 l,a; "
                            "cvt.rn.f16x2.e4m3x2 h,b; mul.rn.f16x2 l,l,%2; mul.rn.f16x2 h,h,%2; "
                            "cvt.rn.satfinite.e4m3x2.f16x2 x,l; cvt.rn.satfinite.e4m3x2.f16x2 y,h; mov.b32 %0,{x,y};}"
                            : "=r"(out.v[i])
                            : "r"(w.v[i]), "r"(sc2));
                    else
                    {
                        float2 const p0 = e4m3x2ToF2(static_cast<uint16_t>(w.v[i])),
                                     p1 = e4m3x2ToF2(static_cast<uint16_t>(w.v[i] >> 16));
                        auto s
                            = [&](float x) { return __bfloat162float(__float2bfloat16_rn(__fmul_rn(x, fac))) * quant; };
                        out.v[i] = packFp8x4(s(p0.x), s(p0.y), s(p1.x), s(p1.y));
                    }
        }
        stgV8(p.bank + row * 512LL + firstCh, out);
    }

    if (!overflow)
        for (int32_t idx = (scaleChanged ? 0 : wlDec) + static_cast<int32_t>(blockIdx.x) * 16 + hw; idx < wlCnt;
             idx += static_cast<int32_t>(strideRows))
            stgV8(p.bank + static_cast<int64_t>(__ldg(p.wlRows + idx)) * 512LL + firstCh,
                decodeMainRow32(p.mainPool + static_cast<int64_t>(__ldg(p.wlSlots + idx)) * p.mainStride, slane, qpow2,
                    premul, qpair, quant));
    else if (scaleChanged || wlCnt > wlDec)
    {
        int32_t mrh = -1;
        int64_t meh = -1;
        uint8_t const* rBase = nullptr;
        for (int64_t row = mainBase + static_cast<int64_t>(blockIdx.x) * 16 + hw; row < p.rows; row += strideRows)
            if (int32_t const kd = resolveRow(slane, hwBase, (__ldg(p.selected + row) & kSelBit) != 0, false,
                    p.mainPool, p.mainStride, p.mainPages, p.p64[0], p.p64[2], row, mrh, meh, p.mainCapacity,
                    p.mainPageCols, p.mainPageStride, mainPs, mainPageShift, reqN, false, rBase);
                kd != 3)
                stgV8(p.bank + row * 512LL + firstCh,
                    (kd == 0) ? U32x8{} : decodeMainRow32(rBase, slane, qpow2, premul, qpair, quant));
    }
#else
    asm volatile("trap;");
#endif
}

__global__ void __launch_bounds__(128, 8) gatherRmsNormBf16D512Kernel(__nv_bfloat16 const* __restrict__ src,
    void const* __restrict__ indices, bool indicesInt64, __nv_bfloat16 const* __restrict__ weight,
    __nv_bfloat16* __restrict__ out, int64_t outRows, int64_t srcRowStride, float eps)
{
#if defined(CSA2_SM103_AUX_ARCH_SUPPORTED)
    int64_t const outR = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (outR >= outRows)
        return;
    int64_t const srcR = indicesInt64 ? __ldg(static_cast<int64_t const*>(indices) + outR)
                                      : static_cast<int64_t>(__ldg(static_cast<int32_t const*>(indices) + outR));
    uint64_t ef;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef));
    int const col = (threadIdx.x & 31) * 16;
    U32x8 xv, ov;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=r"(xv.v[0]), "=r"(xv.v[1]), "=r"(xv.v[2]), "=r"(xv.v[3]), "=r"(xv.v[4]), "=r"(xv.v[5]),
                 "=r"(xv.v[6]), "=r"(xv.v[7])
                 : "l"(src + srcR * srcRowStride + col), "l"(ef));
    uint4 const* const wp = reinterpret_cast<uint4 const*>(weight + col);
    uint4 const w0 = __ldg(wp), w1 = __ldg(wp + 1);
    uint32_t const wu[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float xf[16], sumSq = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        float2 const f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&xv.v[i]));
        xf[2 * i] = f2.x, xf[2 * i + 1] = f2.y, sumSq = fmaf(f2.y, f2.y, fmaf(f2.x, f2.x, sumSq));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sumSq += __shfl_xor_sync(0xFFFFFFFFU, sumSq, off);
    float const rstd = rsqrtf(sumSq * (1.0F / static_cast<float>(kHeadDim)) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        float2 const wf2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&wu[i]));
        __nv_bfloat162 const ob2 = __floats2bfloat162_rn((xf[2 * i] * rstd) * wf2.x, (xf[2 * i + 1] * rstd) * wf2.y);
        ov.v[i] = *reinterpret_cast<uint32_t const*>(&ob2);
    }
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;" ::"l"(
                     out + outR * kHeadDim + col),
                 "r"(ov.v[0]), "r"(ov.v[1]), "r"(ov.v[2]), "r"(ov.v[3]), "r"(ov.v[4]), "r"(ov.v[5]), "r"(ov.v[6]),
                 "r"(ov.v[7]), "l"(ef)
                 : "memory");
#else
    asm volatile("trap;");
#endif
}

__launch_bounds__(256) __global__ void clearSelectedWlKernel(int32_t* sel, int32_t n, int32_t* wlMeta)
{
    int32_t const tid = blockIdx.x * 256 + threadIdx.x, step = gridDim.x * 256;
    if (wlMeta && tid < 4)
        wlMeta[tid] = 0;
    for (int32_t i = tid; i < n; i += step)
        sel[i] = 0;
}

} // namespace

bool isSupported()
{
#if defined(PLACEHOLDER_KERNELS)
    return false;
#else
    static std::array<std::atomic<int>, 64> cached{};
    int const dev = common::getDevice();
    if (dev >= 0 && dev < 64)
        if (int const known = cached[dev].load(std::memory_order_acquire); known != 0)
            return known == 1;
    cudaFuncAttributes attr{};
    bool ok = common::getSMVersion() == 103 && cudaFuncGetAttributes(&attr, prefixGatherFusedV4Kernel) == cudaSuccess;
    if (!ok)
        static_cast<void>(cudaGetLastError());
    if (dev >= 0 && dev < 64)
        cached[dev].store(ok ? 1 : 2, std::memory_order_release);
    return ok;
#endif
}

void runPrefixGatherV4(PrefixGatherV4Params const& p, cudaStream_t stream)
{
    if (p.pieces <= 0 || (p.totalKeys <= 0 && p.rows <= 0))
        return;
    TLLM_CHECK_WITH_INFO(isSupported(), "CSA2 SM103 PrefixGatherV4 requires SM103");
    int64_t const kb = (p.totalKeys + 63) / 64, tb = kb + (static_cast<int64_t>(p.rows) + 255) / 256;
    TLLM_CHECK_WITH_INFO(tb <= std::numeric_limits<int32_t>::max(), "PrefixGatherV4 grid overflow");
    prefixGatherFusedV4Kernel<<<static_cast<int32_t>(tb), 256, 0, stream>>>(
        p, pow2Shift(p.pageSize), static_cast<int32_t>(kb));
    TLLM_CUDA_CHECK(cudaGetLastError());
}

void runSharedCompactWlV3(SharedCompactWlV3Params const& p, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSupported(), "CSA2 SM103 DecBank20 V3 requires SM103");
    int32_t const n = static_cast<int32_t>(p.reuseMain ? p.d[1] : p.d[0]);
    int32_t const cg = std::max(1, std::min((n + 255) / 256, 256));
    clearSelectedWlKernel<<<cg, 256, 0, stream>>>(p.selected, n, p.reuseMain ? nullptr : p.wl[2]);
    TLLM_CUDA_CHECK(cudaGetLastError());
    if (p.count > 0)
    {
        sharedCompactWlV3Kernel<<<(p.count + 3) / 4, 128, 0, stream>>>(p, pow2Shift(p.d[3]));
        TLLM_CUDA_CHECK(cudaGetLastError());
    }
}

void runSharedDecodeWlV3(SharedDecodeWlV3Params const& p, cudaStream_t stream)
{
    if (p.rows <= 0)
        return;
    TLLM_CHECK_WITH_INFO(isSupported(), "CSA2 SM103 DecBank20 V3 requires SM103");
    int32_t const g = std::min((p.rows + 15) / 16, std::max(152, common::getMultiProcessorCount() * 8));
    sharedDecodeWlV3Kernel<<<g, 256, 0, stream>>>(p, pow2Shift(p.d[1]), pow2Shift(p.d[2]));
    TLLM_CUDA_CHECK(cudaGetLastError());
}

void runGatherRmsNormBf16D512(void const* src, void const* idx, bool idx64, void const* w, void* out, int64_t n,
    int64_t stride, float eps, cudaStream_t stream)
{
    if (n <= 0)
        return;
    TLLM_CHECK_WITH_INFO(isSupported(), "CSA2 SM103 gather_rmsnorm_bf16_d512 requires SM103");
    int64_t const g = (n + 3) / 4;
    TLLM_CHECK_WITH_INFO(g <= std::numeric_limits<int32_t>::max(), "gather_rmsnorm_bf16_d512 grid overflow");
    gatherRmsNormBf16D512Kernel<<<static_cast<int32_t>(g), 128, 0, stream>>>(static_cast<__nv_bfloat16 const*>(src),
        idx, idx64, static_cast<__nv_bfloat16 const*>(w), static_cast<__nv_bfloat16*>(out), n, stride, eps);
    TLLM_CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels::csa2Sm103

TRTLLM_NAMESPACE_END
