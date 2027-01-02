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

// SM103 (sm_103a) lossless CSA2 auxiliary kernels: prefix gather, worklist shared staging, and BF16 D=512
// gather-RMSNorm.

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

using i64 = int64_t;
constexpr int32_t kSelBit = 0x40000000;
constexpr int32_t kScaleMask = 0x1FF;
constexpr int32_t kI32Max = std::numeric_limits<int32_t>::max();
constexpr float kLog2e = 1.4426950408889634F;
// Persistent decode grid cap: at least 152 blocks (one GB300 wave) and up to 8 blocks/SM to hide HBM latency.
constexpr i64 kDecodeMinPersistentBlocks = 152;
constexpr i64 kDecodeBlocksPerSm = 8;

struct alignas(32) U32x8
{
    uint32_t v[8];
};

inline int32_t pow2Shift(int64_t v)
{
    return (v > 0 && (v & (v - 1)) == 0) ? __builtin_ctzll(v) : -1;
}

#if defined(CSA2_SM103_AUX_ARCH_SUPPORTED)
__device__ __forceinline__ int32_t ldRelaxedGpu(int32_t const* p)
{
    int32_t v;
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void stRelaxedGpu(int32_t* p, int32_t v)
{
    asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void stgV8(void* ptr, U32x8 const& r)
{
    asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]),
                 "r"(r.v[3]), "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7])
                 : "memory");
}

__device__ __forceinline__ uint64_t evictFirst()
{
    uint64_t ef;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef));
    return ef;
}

__device__ __forceinline__ U32x8 loadStreaming(void const* src, uint64_t ef)
{
    U32x8 xv;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=r"(xv.v[0]), "=r"(xv.v[1]), "=r"(xv.v[2]), "=r"(xv.v[3]), "=r"(xv.v[4]), "=r"(xv.v[5]),
                 "=r"(xv.v[6]), "=r"(xv.v[7])
                 : "l"(src), "l"(ef));
    return xv;
}

__device__ __forceinline__ void storeStreaming(void* dst, U32x8 const& ov, uint64_t ef)
{
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;" ::"l"(dst),
                 "r"(ov.v[0]), "r"(ov.v[1]), "r"(ov.v[2]), "r"(ov.v[3]), "r"(ov.v[4]), "r"(ov.v[5]), "r"(ov.v[6]),
                 "r"(ov.v[7]), "l"(ef)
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

__device__ __forceinline__ i64 lookupSlot(int32_t const* tbl, i64 req, i64 pos, int32_t rows, int32_t cols, i64 stride,
    int32_t ps, int32_t sh, i64 maxPos, i64 cap)
{
    if (pos < 0 || pos >= maxPos || req < 0 || req >= rows)
    {
        return -1LL;
    }
    i64 const ps64 = static_cast<i64>(ps);
    i64 const col = (sh >= 0) ? (pos >> sh) : (pos / ps64);
    i64 const rem = (sh >= 0) ? (pos & ((1LL << sh) - 1)) : (pos % ps64);
    i64 const phys = (col < cols) ? static_cast<i64>(__ldg(tbl + req * stride + col)) : -1LL;
    i64 const sl = (phys >= 0) ? ((sh >= 0) ? ((phys << sh) + rem) : (phys * ps64 + rem)) : -1LL;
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
            {
                asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(gs) : "r"(qpair));
            }
        }
        float const fac = qpow2 ? 0.0F : e4m3x2ToF2(static_cast<uint16_t>(sb)).x;
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            uint32_t const src = ws[2 * g + (i >> 1)] >> (16 * (i & 1));
            uint32_t l = 0;
            uint32_t h = 0;
            asm("{.reg .b8 a,b; cvt.u8.u32 a,%2; cvt.u8.u32 b,%3; cvt.rn.f16x2.e2m1x2 %0,a; cvt.rn.f16x2.e2m1x2 %1,b;}"
                : "=r"(l), "=r"(h)
                : "r"(src & 0xFFU), "r"((src >> 8) & 0xFFU));
            if (qpow2)
            {
                asm("mul.rn.f16x2 %0,%0,%2; mul.rn.f16x2 %1,%1,%2;" : "+r"(l), "+r"(h) : "r"(gs));
                if (!premul)
                {
                    asm("mul.rn.f16x2 %0,%0,%2; mul.rn.f16x2 %1,%1,%2;" : "+r"(l), "+r"(h) : "r"(qpair));
                }
                asm("{.reg .b16 x,y; cvt.rn.satfinite.e4m3x2.f16x2 x,%1; cvt.rn.satfinite.e4m3x2.f16x2 y,%2; mov.b32 "
                    "%0,{x,y};}"
                    : "=r"(out.v[4 * g + i])
                    : "r"(l), "r"(h));
            }
            else
            {
                float2 const p0 = __half22float2(*reinterpret_cast<__half2 const*>(&l));
                float2 const p1 = __half22float2(*reinterpret_cast<__half2 const*>(&h));
                auto f = [&](float x) { return __fmul_rn(x, fac) * quant; };
                out.v[4 * g + i] = packFp8x4(f(p0.x), f(p0.y), f(p1.x), f(p1.y));
            }
        }
    }
    return out;
}

__device__ __forceinline__ int32_t findPiece(int32_t const* desc, int32_t pieces, int32_t col, i64 val)
{
    int32_t lo = 0;
    int32_t hi = pieces - 1;
    while (lo < hi)
    {
        int32_t const m = lo + ((hi - lo + 1) >> 1);
        if (val >= __ldg(desc + static_cast<i64>(m) * kPrefixDescWidth + col))
        {
            lo = m;
        }
        else
        {
            hi = m - 1;
        }
    }
    return lo;
}

__device__ __forceinline__ i64 bcastI64(i64 v, int32_t lane, uint32_t mask = 0xFFFFFFFFU)
{
    uint32_t const lo = __shfl_sync(mask, static_cast<uint32_t>(v), lane);
    uint32_t const hi = __shfl_sync(mask, static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32), lane);
    return static_cast<i64>((static_cast<uint64_t>(hi) << 32) | lo);
}

__device__ __forceinline__ int32_t resolveRow(int32_t slane, int32_t hwBase, bool active, bool zeroOnly,
    uint8_t const* pool, i64 stride, int32_t const* pages, i64 const* starts, i64 const* offsets, i64 row, int32_t& rh,
    i64& eh, i64 cap, int32_t cols, i64 pStride, int32_t pSize, int32_t pShift, int32_t reqN, bool isSwa,
    uint8_t const*& rBase)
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
                int32_t lo = 0;
                int32_t hi = reqN;
                while (lo < hi)
                {
                    int32_t const c = (lo + hi) >> 1;
                    if (row < __ldg(offsets + c + 1))
                    {
                        hi = c;
                    }
                    else
                    {
                        lo = c + 1;
                    }
                }
                rh = lo;
                eh = (lo < reqN) ? __ldg(offsets + lo + 1) : -1LL;
            }
            i64 const lg = (rh < reqN) ? (row - __ldg(offsets + rh) + (isSwa ? __ldg(starts + rh) : 0LL)) : -1LL;
            i64 const sl = lookupSlot(pages, rh, lg, reqN, cols, pStride, pSize, pShift, 0x7FFFFFFFLL, cap);
            if (sl >= 0)
            {
                kd = 1;
                rb = reinterpret_cast<uintptr_t>(pool + sl * stride);
            }
        }
    }
    uint32_t const hwMask = hwBase ? 0xFFFF0000U : 0x0000FFFFU;
    rBase = reinterpret_cast<uint8_t const*>(static_cast<uintptr_t>(bcastI64(static_cast<i64>(rb), hwBase, hwMask)));
    return __shfl_sync(hwMask, kd, hwBase);
}

__device__ __forceinline__ int32_t emitBallot(bool ok, i64 br, int32_t tot, uint32_t below, int32_t cap, int32_t* idx)
{
    uint32_t const b = __ballot_sync(0xFFFFFFFFU, ok);
    int32_t const dst = tot + __popc(b & below);
    if (ok && dst < cap)
    {
        idx[dst] = static_cast<int32_t>(br);
    }
    return tot + __popc(b);
}

__device__ __forceinline__ i64 prefixSlot(PrefixGatherParams const& p, i64 key, int sh, bool wholePage)
{
    int const piece = findPiece(p.descriptors, p.pieces, 2, key);
    auto const* dp = p.descriptors + static_cast<i64>(piece) * kPrefixDescWidth;
    i64 const pos = key - __ldg(dp + 2);
    if (wholePage
        && ((pos & 63) != 0 || pos + 64 > p.maxPositions
            || (piece + 1 < p.pieces && key + 64 > __ldg(dp + kPrefixDescWidth + 2))))
    {
        return -1;
    }
    return lookupSlot(
        p.table, __ldg(dp), pos, p.tableRows, p.columns, p.tableStride, p.pageSize, sh, p.maxPositions, p.capacity);
}

// Two 128-thread groups each copy one physical page. The page footer contains the 64 scale words.
__device__ __forceinline__ void gatherWide(PrefixGatherParams const& p, int sh)
{
    __shared__ i64 slots[2];
    int const group = threadIdx.x >> 7;
    int const lane = threadIdx.x & 127;
    i64 const first = static_cast<i64>(blockIdx.x) * 128 + group * 64;
    if (lane == 0)
    {
        slots[group] = sh == 6 && first + 64 <= p.totalKeys ? prefixSlot(p, first, sh, true) : -1;
    }
    __syncthreads();
    i64 const key = first + (lane >> 1);
    if (key >= p.totalKeys)
    {
        return;
    }
    // Capacity is a multiple of 64. A valid aligned slot therefore covers the entire page.
    bool const full = slots[group] >= 0;
    i64 const slot = full ? slots[group] + (lane >> 1) : prefixSlot(p, key, sh, false);
    i64 const page = (slot >> 6) * (64 * 17);
    i64 const row = slot & 63;
    int const offset = (lane & 1) * 8;
    uint64_t const policy = evictFirst();
    U32x8 const data = slot >= 0 ? loadStreaming(p.pages + page + row * 16 + offset, policy) : U32x8{};
    auto* dst = p.keysOut + key * 16 + offset;
    // Preserve the keys for MQA until the output occupies half of the GB300 L2 cache.
    constexpr i64 kStreamingKeys = (64LL << 20) / 64;
    if (p.totalKeys >= kStreamingKeys)
    {
        storeStreaming(dst, data, policy);
    }
    else
    {
        stgV8(dst, data);
    }
    if (full)
    {
        if (lane < 64)
        {
            p.scalesOut[first + lane] = __ldg(p.pages + page + 1024 + lane);
        }
        else if (lane < 80)
        {
            reinterpret_cast<uint32_t*>(p.validOut + first)[lane - 64] = 0x01010101U;
        }
    }
    else if (offset == 0)
    {
        p.scalesOut[key] = slot >= 0 ? __ldg(p.pages + page + 1024 + row) : 0;
        p.validOut[key] = slot >= 0;
    }
}

__device__ __forceinline__ uint32_t packE2m1(float const* x)
{
    uint32_t result;
    asm("{.reg .b8 a,b,c,d; cvt.rn.satfinite.e2m1x2.f32 a,%2,%1; cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;"
        "cvt.rn.satfinite.e2m1x2.f32 c,%6,%5; cvt.rn.satfinite.e2m1x2.f32 d,%8,%7; mov.b32 %0,{a,b,c,d};}"
        : "=r"(result)
        : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]), "f"(x[4]), "f"(x[5]), "f"(x[6]), "f"(x[7]));
    return result;
}

#endif

// Eight lanes process one 128-channel head. Each pair shares one UE8M0 scale.
constexpr int kIndexRopeThreads = 32 * 8;

__launch_bounds__(kIndexRopeThreads) __global__ void indexRopePackKernel(uint32_t const* query,
    int32_t const* positions, float const* cosSin, i64 numPositions, uint2* packed, uint8_t* scales)
{
#if defined(CSA2_SM103_AUX_ARCH_SUPPORTED)
    i64 const token = blockIdx.x;
    i64 const pos = positions[token];
    if (pos < 0 || pos >= numPositions)
    {
        asm volatile("trap;");
        return;
    }
    int const lane = threadIdx.x & 7;
    i64 const chunk = token * 256 + threadIdx.x;
    U32x8 const input = loadStreaming(query + chunk * 8, evictFirst());
    float x[16];
    float amax = 0.0F;
    bool nan = false;
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        float2 v = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&input.v[i]));
        if (lane >= 4)
        {
            i64 const idx = pos * 64 + (lane - 4) * 8 + i;
            float const c = cosSin[idx];
            float const s = cosSin[idx + 32];
            // Preserve the BF16 rounding boundary between MLA RoPE and index quantization.
            v = __bfloat1622float2(
                __floats2bfloat162_rn(__fmaf_rn(c, v.x, -__fmul_rn(s, v.y)), __fmaf_rn(s, v.x, __fmul_rn(c, v.y))));
        }
        x[2 * i] = v.x;
        x[2 * i + 1] = v.y;
        nan |= isnan(v.x) || isnan(v.y);
        amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
    unsigned const mask = __ballot_sync(0xFFFFFFFFU, nan);
    bool const invalid = (mask & (3U << (threadIdx.x & 30))) != 0;
    // ceil(log2(max(amax / 6, 2^-126))) with the exponent bias already included.
    uint32_t const bits = __float_as_uint(__fdiv_rn(fmaxf(amax, 6.0F * 0x1p-126F), 6.0F));
    uint32_t const code = (bits >> 23) + ((bits & 0x7FFFFFU) != 0);
    float const inv = code == 255 ? 0.0F : __uint_as_float(code == 254 ? 0x00400000U : (254U - code) << 23);
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        // Match the CuTe packer even under --use_fast_math. Scaling can bring a subnormal back into range.
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(x[i]) : "f"(x[i]), "f"(inv));
    }
    packed[chunk] = invalid ? make_uint2(0x77777777U, 0x77777777U) : make_uint2(packE2m1(x), packE2m1(x + 8));
    if ((lane & 1) == 0)
    {
        scales[chunk / 2] = invalid ? 0 : code;
    }
#else
    asm volatile("trap;");
#endif
}

template <bool kWide>
__launch_bounds__(256) __global__ void prefixGatherSm103Kernel(PrefixGatherParams const p, int32_t sh, int32_t kb)
{
#if defined(CSA2_SM103_AUX_ARCH_SUPPORTED)
    int const tid = threadIdx.x;
    int const block = blockIdx.x;
    if (block < kb)
    {
        if constexpr (kWide)
        {
            gatherWide(p, sh);
            return;
        }
        int const klane = tid & 3;
        i64 const key = static_cast<i64>(block) * 64 + (tid >> 2);
        i64 const sl = bcastI64(klane == 0 && key < p.totalKeys ? prefixSlot(p, key, sh, false) : -1, tid & 28);
        if (key >= p.totalKeys)
        {
            return;
        }
        bool const ok = sl >= 0;
        i64 const base = ok ? ((sl >> 6) * (64LL * 17LL)) : 0LL;
        i64 const rw = sl & 63LL;
        *reinterpret_cast<uint4*>(p.keysOut + key * 16LL + klane * 4) = ok
            ? __ldg(reinterpret_cast<uint4 const*>(p.pages + base + rw * 16LL + klane * 4))
            : make_uint4(0U, 0U, 0U, 0U);
        if (klane == 0)
        {
            p.scalesOut[key] = ok ? static_cast<int32_t>(__ldg(p.pages + base + 64LL * 16LL + rw)) : 0;
            p.validOut[key] = ok ? 1U : 0U;
        }
    }
    else
    {
        int32_t const r = (block - kb) * 256 + tid;
        if (r < p.rows)
        {
            int32_t const* const dp
                = p.descriptors + static_cast<i64>(findPiece(p.descriptors, p.pieces, 4, r)) * kPrefixDescWidth;
            int32_t const width = __ldg(dp + 1);
            int32_t const start = __ldg(dp + 2);
            i64 const q = static_cast<i64>(__ldg(dp + 3)) + (r - __ldg(dp + 4));
            i64 const n = p.rows;
            i64 const r64 = r;
            i64 const vis = (q >= 0 && q < p.visibleLen)
                ? (p.visibleInt32 ? static_cast<i64>(__ldg(static_cast<int32_t const*>(p.visible) + q))
                                  : __ldg(static_cast<i64 const*>(p.visible) + q))
                : 0LL;
            int32_t const end = static_cast<int32_t>(min(static_cast<i64>(width), max(i64{0}, vis)));
            p.rowsOut[r64] = start;
            p.rowsOut[n + r64] = start + end;
            p.rowsOut[2 * n + r64] = end;
            p.rowsOut[3 * n + r64] = width;
            p.rowsOut[4 * n + r64] = 0;
        }
    }
#else
    asm volatile("trap;");
#endif
}

__launch_bounds__(128) __global__
    void sharedCompactWorklistKernel(SharedCompactWorklistParams const p, int32_t pageShift)
{
#if defined(CSA2_SM103_AUX_ARCH_SUPPORTED)
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int32_t const q = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    __shared__ int32_t warpWords[4];
    int32_t mainWord = 0;
    if (q < p.count)
    {
        i64 const req = __ldg(p.p64[0] + q);
        i64 const pos = __ldg(p.positions + q);
        i64 const swaCap = p.d[2];
        int32_t const ps = static_cast<int32_t>(p.d[3]);
        i64 const maxPos = p.d[4];
        i64 const reqN = p.d[5];
        i64 const cap = p.d[6];
        i64 const win = p.d[7];
        bool reqOk = (reqN > 0) && (req >= 0) && (req < reqN);
        int32_t const sReq = reqOk ? static_cast<int32_t>(req) : 0;
        int32_t const cap32 = static_cast<int32_t>(cap);
        i64 swaStart = 0;
        i64 swaBeg = 0;
        i64 swaEnd = 0;
        i64 mainBeg = 0;
        i64 mainEnd = 0;
        if (reqOk)
        {
            i64 const first = __ldg(p.p64[1] + sReq);
            if (first >= 0 && first < p.count)
            {
                swaStart
                    = max(i64{0}, max(__ldg(p.p64[2] + sReq), static_cast<i64>(__ldg(p.positions + first)) - win + 1));
                if (q == first && lane == 0)
                {
                    p.swaStarts[sReq] = swaStart;
                }
                swaBeg = __ldg(p.p64[3] + sReq);
                swaEnd = min(__ldg(p.p64[3] + sReq + 1), p.d[1]);
                mainBeg = __ldg(p.p64[4] + sReq);
                mainEnd = (mainBeg >= p.d[1]) ? min(__ldg(p.p64[4] + sReq + 1), p.d[0]) : mainBeg;
            }
            else
            {
                reqOk = false;
            }
        }
        uint32_t const below = (1U << lane) - 1U;
        int32_t total = 0;
        int32_t* const idxRow = p.indices + static_cast<i64>(q) * cap;
        for (int32_t chunk = 0; chunk < p.swaWidth; chunk += 32)
        {
            int32_t const col = chunk + lane;
            i64 const sl = (col < p.swaWidth) ? __ldg(p.swaSlots + q * p.swaRs + col * p.swaCs) : -1LL;
            i64 const br = swaBeg + (pos - p.swaWidth + 1 + col) - swaStart;
            bool const ok
                = reqOk && col < p.swaWidth && sl >= 0 && sl < swaCap && br >= max(swaBeg, i64{1}) && br < swaEnd;
            if (ok)
            {
                stRelaxedGpu(p.selected + br, 1);
            }
            total = emitBallot(ok, br, total, below, cap32, idxRow);
        }
        i64 const domain = mainEnd - mainBeg;
        i64 const limit = min(__ldg(p.p64[5] + q), maxPos);
        for (int32_t chunk = 0; chunk < p.mainWidth; chunk += 128)
        {
            i64 ls[4];
            i64 sls[4];
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                int32_t const col = chunk + 32 * u + lane;
                i64 const off = q * p.mainRs + col * p.mainCs;
                ls[u] = (col < p.mainWidth)
                    ? (p.logicalInt64 ? __ldg(static_cast<i64 const*>(p.mainLogical) + off)
                                      : static_cast<i64>(__ldg(static_cast<int32_t const*>(p.mainLogical) + off)))
                    : -1LL;
                sls[u] = (col < p.mainWidth && p.premapped) ? __ldg(p.mainSlots + q * p.slotRs + col * p.slotCs)
                                                            : lookupSlot(p.table, req, ls[u], p.tableRows, p.tableCols,
                                                                p.tableStride, ps, pageShift, limit, p.mainCapacity);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                i64 const lg = ls[u];
                i64 const sl = sls[u];
                bool const ok = reqOk && lg >= 0 && lg < domain && sl >= 0 && sl < p.mainCapacity;
                i64 const br = ok ? (mainBeg + lg) : 0LL;
                if (ok)
                {
                    int32_t cur = ldRelaxedGpu(p.selected + br);
                    if ((cur & kSelBit) == 0)
                    {
                        cur = atomicOr(p.selected + br, kSelBit);
                        if ((cur & kSelBit) == 0)
                        {
                            uint4 const* const p4
                                = reinterpret_cast<uint4 const*>(p.mainPool + sl * p.mainStride + 256);
                            uint4 const a = __ldg(p4);
                            uint4 const b4 = __ldg(p4 + 1);
                            uint32_t const sw[8] = {a.x, a.y, a.z, a.w, b4.x, b4.y, b4.z, b4.w};
                            int32_t mx = -1;
#pragma unroll
                            for (int i = 0; i < 32; ++i)
                            {
                                int32_t const v = static_cast<int32_t>((sw[i >> 2] >> (8 * (i & 3))) & 255U);
                                if (v < 127)
                                {
                                    mx = max(mx, v);
                                }
                            }
                            int32_t const w = max(0, mx + 1);
                            if (w > 0)
                            {
                                atomicOr(p.selected + br, w);
                                mainWord = max(mainWord, w);
                            }
                            int32_t const pw = atomicAdd(&p.wl[2][0], 1);
                            if (pw < p.wlCap && sl < 0x7FFFFFFFLL)
                            {
                                p.wl[0][pw] = static_cast<int32_t>(br);
                                p.wl[1][pw] = static_cast<int32_t>(sl);
                            }
                            else
                            {
                                stRelaxedGpu(&p.wl[2][3], 1);
                            }
                        }
                    }
                    mainWord = max(mainWord, cur & kScaleMask);
                }
                total = emitBallot(ok, br, total, below, cap32, idxRow);
            }
        }
        int32_t const clamped = min(total, cap32);
        for (int32_t col = clamped + lane; col < cap32; col += 32)
        {
            idxRow[col] = -1;
        }
        if (lane == 0)
        {
            if (clamped < 1)
            {
                idxRow[0] = 0;
            }
            p.lengths[q] = max(clamped, 1);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        mainWord = max(mainWord, __shfl_xor_sync(0xFFFFFFFFU, mainWord, off));
    }
    if (lane == 0)
    {
        warpWords[warp] = mainWord;
    }
    __syncthreads();
    if (tid == 0)
    {
        int32_t const val = max(max(warpWords[0], warpWords[1]), max(warpWords[2], warpWords[3]));
        if (val > 0)
        {
            atomicMax(p.selected, val);
        }
    }
#else
    asm volatile("trap;");
#endif
}

__launch_bounds__(256) __global__
    void sharedDecodeWorklistKernel(SharedDecodeWorklistParams const p, int32_t swSh, int32_t mnSh)
{
#if defined(CSA2_SM103_AUX_ARCH_SUPPORTED)
    int const tid = threadIdx.x;
    int const hw = tid >> 4;
    int const slane = tid & 15;
    int const hwBase = (tid & 31) & 16;
    int const firstCh = slane * 32;
    i64 const mainBase = p.d[0];
    int32_t const swaPs = static_cast<int32_t>(p.d[1]);
    int32_t const mainPs = static_cast<int32_t>(p.d[2]);
    i64 const reuse = p.d[4];
    i64 const par = p.d[5];
    i64 const strideRows = static_cast<i64>(gridDim.x) * 16;
    int32_t const reqN = static_cast<int32_t>(p.d[3]);
    int32_t const scaleBits = __float_as_int(__ldg(p.sc[0]));
    bool const scaleChanged = (reuse == 0) || (__ldg(p.mainScales + par) != scaleBits);
    int32_t const wlCnt = __ldg(p.wlMeta + 0);
    int32_t const wlDec = __ldg(p.wlMeta + 1 + par);
    int32_t const overflow = __ldg(p.wlMeta + 3);
    if (blockIdx.x == 0 && tid == 0)
    {
        float const dq = *p.sc[2];
        float const b1 = (*p.sc[1]) * dq * p.softmaxScale;
        p.mainScales[1 - par] = scaleBits;
        p.wlMeta[1 + (1 - par)] = wlCnt;
        *p.counter = 0U;
        p.bmm1Scale[0] = b1;
        p.bmm1Scale[1] = b1 * kLog2e;
        *p.bmm2Scale = dq;
    }
    float const quant = __int_as_float(scaleBits);
    uint32_t const qbits = static_cast<uint32_t>(scaleBits);
    uint32_t const qpair = f16x2Splat(quant);
    int32_t const qexp = static_cast<int32_t>((qbits >> 23) & 255U) - 127;
    bool const qpow2 = ((qbits & 0x807FFFFFU) == 0U) && (qexp >= -24) && (qexp <= 15);
    bool const premul = qpow2 && (qexp >= -5) && (qexp <= 4);

    int32_t rh = -1;
    i64 eh = -1;
    for (i64 row = static_cast<i64>(blockIdx.x) * 16 + hw; row < mainBase; row += strideRows)
    {
        uint8_t const* rBase = nullptr;
        int32_t const kd = resolveRow(slane, hwBase, row == 0 || __ldg(p.selected + row) != 0, row == 0, p.swaPool,
            p.swaStride, p.swaPages, p.p64[0], p.p64[1], row, rh, eh, p.swaCapacity, p.swaPageCols, p.swaPageStride,
            swaPs, swSh, reqN, true, rBase);
        if (kd == 3)
        {
            continue;
        }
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
            int32_t const sb = __ldg(rBase + 512 + slane);
            int32_t const expEff = sb - 127 + qexp;
            float const fac = __uint_as_float(
                sb == 0 ? 0x00400000U : (sb == 255 ? 0x7FC00000U : (static_cast<uint32_t>(sb & 255) << 23)));
            bool const fast = qpow2 && sb >= 10 && sb <= 245 && expEff >= -24 && expEff <= 15;
            uint32_t const sc2 = fast ? f16x2Splat(fac * quant) : 0U;
            if (qpow2 && expEff == 0)
            {
                out = w;
            }
            else
            {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    if (fast)
                    {
                        asm("{.reg .b16 a,b,x,y; .reg .b32 l,h; mov.b32 {a,b},%1; cvt.rn.f16x2.e4m3x2 l,a; "
                            "cvt.rn.f16x2.e4m3x2 h,b; mul.rn.f16x2 l,l,%2; mul.rn.f16x2 h,h,%2; "
                            "cvt.rn.satfinite.e4m3x2.f16x2 x,l; cvt.rn.satfinite.e4m3x2.f16x2 y,h; mov.b32 %0,{x,y};}"
                            : "=r"(out.v[i])
                            : "r"(w.v[i]), "r"(sc2));
                    }
                    else
                    {
                        float2 const p0 = e4m3x2ToF2(static_cast<uint16_t>(w.v[i]));
                        float2 const p1 = e4m3x2ToF2(static_cast<uint16_t>(w.v[i] >> 16));
                        auto s
                            = [&](float x) { return __bfloat162float(__float2bfloat16_rn(__fmul_rn(x, fac))) * quant; };
                        out.v[i] = packFp8x4(s(p0.x), s(p0.y), s(p1.x), s(p1.y));
                    }
                }
            }
        }
        stgV8(p.bank + row * 512LL + firstCh, out);
    }

    bool const ovf = overflow != 0 || wlCnt < 0 || wlCnt > p.wlCap || wlDec < 0 || wlDec > p.wlCap;
    if (!ovf)
    {
        for (int32_t idx = (scaleChanged ? 0 : wlDec) + static_cast<int32_t>(blockIdx.x) * 16 + hw; idx < wlCnt;
             idx += static_cast<int32_t>(strideRows))
        {
            i64 const br = __ldg(p.wlRows + idx);
            i64 const sl = __ldg(p.wlSlots + idx);
            if (br >= 0 && br < p.rows && sl >= 0 && sl < p.mainCapacity)
            {
                stgV8(p.bank + br * 512LL + firstCh,
                    decodeMainRow32(p.mainPool + sl * p.mainStride, slane, qpow2, premul, qpair, quant));
            }
        }
    }
    else if (scaleChanged || wlCnt > wlDec || wlCnt < 0 || wlDec < 0)
    {
        int32_t mrh = -1;
        i64 meh = -1;
        uint8_t const* rBase = nullptr;
        for (i64 row = mainBase + static_cast<i64>(blockIdx.x) * 16 + hw; row < p.rows; row += strideRows)
        {
            int32_t const kd = resolveRow(slane, hwBase, (__ldg(p.selected + row) & kSelBit) != 0, false, p.mainPool,
                p.mainStride, p.mainPages, p.p64[0], p.p64[2], row, mrh, meh, p.mainCapacity, p.mainPageCols,
                p.mainPageStride, mainPs, mnSh, reqN, false, rBase);
            if (kd != 3)
            {
                stgV8(p.bank + row * 512LL + firstCh,
                    (kd == 0) ? U32x8{} : decodeMainRow32(rBase, slane, qpow2, premul, qpair, quant));
            }
        }
    }
#else
    asm volatile("trap;");
#endif
}

__global__ void __launch_bounds__(128, 8) gatherRmsNormBf16D512Kernel(__nv_bfloat16 const* __restrict__ src,
    void const* __restrict__ indices, bool indicesInt64, __nv_bfloat16 const* __restrict__ weight,
    __nv_bfloat16* __restrict__ out, i64 outRows, i64 srcRows, i64 srcRowStride, float eps)
{
#if defined(CSA2_SM103_AUX_ARCH_SUPPORTED)
    i64 const outR = static_cast<i64>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (outR >= outRows)
    {
        return;
    }
    i64 const srcR = indicesInt64 ? __ldg(static_cast<i64 const*>(indices) + outR)
                                  : static_cast<i64>(__ldg(static_cast<int32_t const*>(indices) + outR));
    if (srcR < 0 || srcR >= srcRows)
    {
        asm volatile("trap;");
    }
    uint64_t const ef = evictFirst();
    int const col = (threadIdx.x & 31) * 16;
    U32x8 const xv = loadStreaming(src + srcR * srcRowStride + col, ef);
    U32x8 ov;
    uint4 const w0 = __ldg(reinterpret_cast<uint4 const*>(weight + col));
    uint4 const w1 = __ldg(reinterpret_cast<uint4 const*>(weight + col) + 1);
    uint32_t const wu[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float xf[16];
    float sumSq = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        float2 const f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&xv.v[i]));
        xf[2 * i] = f2.x;
        xf[2 * i + 1] = f2.y;
        sumSq = fmaf(f2.y, f2.y, fmaf(f2.x, f2.x, sumSq));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        sumSq += __shfl_xor_sync(0xFFFFFFFFU, sumSq, off);
    }
    float const rstd = rsqrtf(sumSq * (1.0F / static_cast<float>(kHeadDim)) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        float2 const wf2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&wu[i]));
        __nv_bfloat162 const ob2 = __floats2bfloat162_rn((xf[2 * i] * rstd) * wf2.x, (xf[2 * i + 1] * rstd) * wf2.y);
        ov.v[i] = *reinterpret_cast<uint32_t const*>(&ob2);
    }
    storeStreaming(out + outR * kHeadDim + col, ov, ef);
#else
    asm volatile("trap;");
#endif
}

__launch_bounds__(256) __global__ void clearSelectedWlKernel(int32_t* sel, i64 n, int32_t* wlMeta)
{
    i64 const tid = static_cast<i64>(blockIdx.x) * 256 + threadIdx.x;
    if (wlMeta && tid < 4)
    {
        wlMeta[tid] = 0;
    }
    for (i64 i = tid; i < n; i += static_cast<i64>(gridDim.x) * 256)
    {
        sel[i] = 0;
    }
}

} // namespace

bool isAuxSupported()
{
#if defined(PLACEHOLDER_KERNELS)
    return false;
#else
    static std::array<std::atomic<int>, 64> cached{};
    int const dev = common::getDevice();
    if (dev >= 0 && dev < 64)
    {
        int const known = cached[dev].load(std::memory_order_acquire);
        if (known != 0)
        {
            return known == 1;
        }
    }
    cudaFuncAttributes attr{};
    bool ok = common::getSMVersion() == 103;
    if (ok)
    {
        cudaError_t const err = cudaFuncGetAttributes(&attr, prefixGatherSm103Kernel<false>);
        if (err == cudaErrorInvalidDeviceFunction || err == cudaErrorNoKernelImageForDevice
            || err == cudaErrorUnsupportedPtxVersion || err == cudaErrorInvalidPtx)
        {
            static_cast<void>(cudaGetLastError());
            ok = false;
        }
        else
        {
            TLLM_CUDA_CHECK(err);
        }
    }
    if (dev >= 0 && dev < 64)
    {
        cached[dev].store(ok ? 1 : 2, std::memory_order_release);
    }
    return ok;
#endif
}

void runIndexRopePack(void const* query, int32_t const* positions, float const* cosSin, i64 numPositions, void* packed,
    uint8_t* scales, int32_t tokens, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isAuxSupported(), "Index query packing requires SM103");
    if (tokens > 0)
    {
        indexRopePackKernel<<<tokens, kIndexRopeThreads, 0, stream>>>(
            static_cast<uint32_t const*>(query), positions, cosSin, numPositions, static_cast<uint2*>(packed), scales);
        TLLM_CUDA_CHECK(cudaGetLastError());
    }
}

void runPrefixGather(PrefixGatherParams const& params, cudaStream_t stream)
{
    if (params.pieces <= 0 || (params.totalKeys <= 0 && params.rows <= 0))
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(params.pageSize > 0, "runPrefixGather: pageSize must be positive");
    TLLM_CHECK_WITH_INFO(isAuxSupported(), "CSA2 SM103 auxiliary kernels require an SM103 GPU and an sm_103a build");
    constexpr i64 kMinWideKeys = 4096;
    // Python admits aligned gathers above the narrow kernel's 64K crossover.
    static_assert(kMinWideKeys <= 65536, "Large aligned gathers must use the wide kernel");
    bool const wide = params.totalKeys >= kMinWideKeys && reinterpret_cast<uintptr_t>(params.pages) % 32 == 0
        && reinterpret_cast<uintptr_t>(params.keysOut) % 32 == 0
        && reinterpret_cast<uintptr_t>(params.validOut) % 4 == 0;
    i64 const keysPerBlock = wide ? 128 : 64;
    i64 const kb = (params.totalKeys + keysPerBlock - 1) / keysPerBlock;
    i64 const tb = kb + (static_cast<i64>(params.rows) + 255) / 256;
    TLLM_CHECK_WITH_INFO(tb <= kI32Max, "prefixGatherSm103 grid overflow");
    auto const kernel = wide ? prefixGatherSm103Kernel<true> : prefixGatherSm103Kernel<false>;
    kernel<<<static_cast<int32_t>(tb), 256, 0, stream>>>(params, pow2Shift(params.pageSize), static_cast<int32_t>(kb));
    TLLM_CUDA_CHECK(cudaGetLastError());
}

void runSharedCompactWorklist(SharedCompactWorklistParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(
        params.d[3] > 0 && params.d[3] <= kI32Max, "runSharedCompactWorklist: mainPageSize out of int32 range");
    TLLM_CHECK_WITH_INFO(isSupported(), "CSA2 SM103 auxiliary kernels require an SM103 GPU and an sm_103a build");
    i64 const n = params.reuseMain ? params.d[1] : params.d[0];
    int32_t const cg = static_cast<int32_t>(std::max<i64>(1, std::min<i64>((n + 255) / 256, 256)));
    clearSelectedWlKernel<<<cg, 256, 0, stream>>>(params.selected, n, params.reuseMain ? nullptr : params.wl[2]);
    TLLM_CUDA_CHECK(cudaGetLastError());
    if (params.count > 0)
    {
        sharedCompactWorklistKernel<<<static_cast<int32_t>((static_cast<i64>(params.count) + 3) / 4), 128, 0, stream>>>(
            params, pow2Shift(params.d[3]));
        TLLM_CUDA_CHECK(cudaGetLastError());
    }
}

void runSharedDecodeWorklist(SharedDecodeWorklistParams const& params, cudaStream_t stream)
{
    if (params.rows <= 0)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(params.d[1] > 0 && params.d[1] <= kI32Max && params.d[2] > 0 && params.d[2] <= kI32Max,
        "runSharedDecodeWorklist: page size out of int32 range");
    TLLM_CHECK_WITH_INFO(isSupported(), "CSA2 SM103 auxiliary kernels require an SM103 GPU and an sm_103a build");
    i64 const cap = std::max<i64>(
        kDecodeMinPersistentBlocks, static_cast<i64>(common::getMultiProcessorCount()) * kDecodeBlocksPerSm);
    int32_t const blocks = static_cast<int32_t>(std::min<i64>((static_cast<i64>(params.rows) + 15) / 16, cap));
    sharedDecodeWorklistKernel<<<blocks, 256, 0, stream>>>(params, pow2Shift(params.d[1]), pow2Shift(params.d[2]));
    TLLM_CUDA_CHECK(cudaGetLastError());
}

void runGatherRmsNormBf16D512(void const* src, void const* indices, bool indicesInt64, void const* weight, void* out,
    int64_t outRows, int64_t srcRows, int64_t srcRowStride, float eps, cudaStream_t stream)
{
    if (outRows <= 0)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(isSupported(), "CSA2 SM103 auxiliary kernels require an SM103 GPU and an sm_103a build");
    i64 const g = (outRows + 3) / 4;
    TLLM_CHECK_WITH_INFO(g <= kI32Max, "gather_rmsnorm_bf16_d512_sm103 grid overflow");
    gatherRmsNormBf16D512Kernel<<<static_cast<int32_t>(g), 128, 0, stream>>>(static_cast<__nv_bfloat16 const*>(src),
        indices, indicesInt64, static_cast<__nv_bfloat16 const*>(weight), static_cast<__nv_bfloat16*>(out), outRows,
        srcRows, srcRowStride, eps);
    TLLM_CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels::csa2Sm103

TRTLLM_NAMESPACE_END
