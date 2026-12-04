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

#pragma once

#include "tensorrt_llm/common/config.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::mhc::sm103::detail
{

struct alignas(32) U32x8
{
    uint32_t w[8];
};

__device__ __forceinline__ uint64_t l2EvictFirst()
{
    uint64_t p = 0ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
#endif
    return p;
}

__device__ __forceinline__ uint64_t l2EvictLast()
{
    uint64_t p = 0ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
#endif
    return p;
}

__device__ __forceinline__ void pdlWait()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdlLaunch()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t clusterRank()
{
    uint32_t r = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
#endif
    return r;
}

__device__ __forceinline__ uint32_t cvtaShared(void const* ptr)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t mapaSharedCluster(uint32_t smemAddr, uint32_t targetRank)
{
    uint32_t out = smemAddr;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(smemAddr), "r"(targetRank));
#endif
    return out;
}

__device__ __forceinline__ void stSharedClusterF32(uint32_t clusterAddr, float val)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(clusterAddr), "f"(val) : "memory");
#endif
}

__device__ __forceinline__ void clusterArrive()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void clusterArriveRelaxed()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;");
#endif
}

__device__ __forceinline__ void clusterWait()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void prefetchL2Bulk(uint64_t addr, int32_t bytes)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(addr), "r"(bytes) : "memory");
#else
    static_cast<void>(addr);
    static_cast<void>(bytes);
#endif
}

__device__ __forceinline__ void prefetchL2Slice(int ctaId, int gridCtas, int lane, int64_t addr, int64_t bytes)
{
    if (addr == 0 || bytes <= 0)
    {
        return;
    }
    int64_t const chunk = ((bytes / gridCtas) + 127LL) & ~127LL;
    int64_t const start = static_cast<int64_t>(ctaId) * chunk;
    int64_t const end = (start + chunk < bytes) ? (start + chunk) : bytes;
    for (int64_t off = start + static_cast<int64_t>(lane) * 2048LL; off < end; off += 32LL * 2048LL)
    {
        int64_t const rem = end - off;
        int64_t const clamped = (rem < 2048LL) ? rem : 2048LL;
        int32_t const n = static_cast<int32_t>(clamped & ~15LL);
        if (n > 0)
        {
            prefetchL2Bulk(static_cast<uint64_t>(addr + off), n);
        }
    }
}

__device__ __forceinline__ uint4 ldgV4Nc(void const* ptr)
{
    uint4 r;
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint4 ldgV4NcL2(void const* ptr, uint64_t pol)
{
    uint4 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr), "l"(pol));
#else
    static_cast<void>(pol);
    r = ldgV4Nc(ptr);
#endif
    return r;
}

// Coherent L1::no_allocate 128-bit streaming load (no .nc, so ptxas will not
// hoist it across griddepcontrol.wait). Intentionally omits `volatile` and a
// `"memory"` clobber so the compiler can pipeline repeated loads inside unrolled
// fold loops; callers reading upstream PDL-produced buffers must derive `ptr`
// through `pdlDepend()` after `pdlWait()` to prevent frontend hoisting.
__device__ __forceinline__ uint4 ldgV4Na(void const* ptr)
{
    uint4 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr));
#else
    r = *reinterpret_cast<uint4 const*>(ptr);
#endif
    return r;
}

__device__ __forceinline__ uint2 ldgU64Ef(void const* ptr, uint64_t pol)
{
    uint2 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("ld.global.nc.L2::cache_hint.v2.b32 {%0,%1}, [%2], %3;" : "=r"(r.x), "=r"(r.y) : "l"(ptr), "l"(pol));
#else
    static_cast<void>(pol);
    r = *reinterpret_cast<uint2 const*>(ptr);
#endif
    return r;
}

__device__ __forceinline__ U32x8 ldgV8(void const* ptr)
{
    U32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]), "=r"(r.w[4]), "=r"(r.w[5]), "=r"(r.w[6]), "=r"(r.w[7])
        : "l"(ptr));
#else
    auto const* p = reinterpret_cast<uint4 const*>(ptr);
    uint4 const a = p[0];
    uint4 const b = p[1];
    r.w[0] = a.x;
    r.w[1] = a.y;
    r.w[2] = a.z;
    r.w[3] = a.w;
    r.w[4] = b.x;
    r.w[5] = b.y;
    r.w[6] = b.z;
    r.w[7] = b.w;
#endif
    return r;
}

__device__ __forceinline__ U32x8 ldgV8Nc(void const* ptr)
{
    U32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]), "=r"(r.w[4]), "=r"(r.w[5]), "=r"(r.w[6]), "=r"(r.w[7])
        : "l"(ptr));
#else
    r = ldgV8(ptr);
#endif
    return r;
}

__device__ __forceinline__ U32x8 ldgV8Na(void const* ptr)
{
    U32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.L1::no_allocate.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]), "=r"(r.w[4]), "=r"(r.w[5]), "=r"(r.w[6]), "=r"(r.w[7])
        : "l"(ptr));
#else
    r = ldgV8(ptr);
#endif
    return r;
}

__device__ __forceinline__ U32x8 ldgV8NcL2(void const* ptr, uint64_t pol)
{
    U32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
        : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]), "=r"(r.w[4]), "=r"(r.w[5]), "=r"(r.w[6]), "=r"(r.w[7])
        : "l"(ptr), "l"(pol));
#else
    static_cast<void>(pol);
    r = ldgV8(ptr);
#endif
    return r;
}

__device__ __forceinline__ U32x8 ldgV8Ef(void const* ptr, uint64_t pol)
{
    U32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.nc.L2::cache_hint.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
        : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]), "=r"(r.w[4]), "=r"(r.w[5]), "=r"(r.w[6]), "=r"(r.w[7])
        : "l"(ptr), "l"(pol));
#else
    static_cast<void>(pol);
    r = ldgV8(ptr);
#endif
    return r;
}

__device__ __forceinline__ void stgV2(void* ptr, uint32_t a, uint32_t b)
{
    asm volatile("st.global.v2.b32 [%0], {%1,%2};" ::"l"(ptr), "r"(a), "r"(b) : "memory");
}

__device__ __forceinline__ void stgV4(void* ptr, uint4 v)
{
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void stgV4(void* ptr, uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

__device__ __forceinline__ void stgV4L2(void* ptr, uint4 v, uint64_t pol)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z),
                 "r"(v.w), "l"(pol)
                 : "memory");
#else
    static_cast<void>(pol);
    stgV4(ptr, v);
#endif
}

__device__ __forceinline__ void stgV8(void* ptr, U32x8 const& v)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(ptr), "r"(v.w[0]), "r"(v.w[1]), "r"(v.w[2]),
                 "r"(v.w[3]), "r"(v.w[4]), "r"(v.w[5]), "r"(v.w[6]), "r"(v.w[7])
                 : "memory");
#else
    auto* p = reinterpret_cast<uint4*>(ptr);
    p[0] = make_uint4(v.w[0], v.w[1], v.w[2], v.w[3]);
    p[1] = make_uint4(v.w[4], v.w[5], v.w[6], v.w[7]);
#endif
}

__device__ __forceinline__ void stgV8L2(void* ptr, U32x8 const& v, uint64_t pol)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("st.global.L2::cache_hint.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;" ::"l"(ptr), "r"(v.w[0]),
                 "r"(v.w[1]), "r"(v.w[2]), "r"(v.w[3]), "r"(v.w[4]), "r"(v.w[5]), "r"(v.w[6]), "r"(v.w[7]), "l"(pol)
                 : "memory");
#else
    static_cast<void>(pol);
    stgV8(ptr, v);
#endif
}

// Zero-instruction SSA dependency barrier: anchors a base pointer to a preceding
// `pdlWait()` (both are `asm volatile`, so LLVM cannot reorder them) without
// marking downstream loads `volatile` or adding a `"memory"` clobber that would
// serialize instruction scheduling in inner loops.
template <typename T>
__device__ __forceinline__ T const* pdlDepend(T const* ptr)
{
    asm volatile("" : "+l"(ptr));
    return ptr;
}

// Coherent 128-bit float4 load (no .nc) for dynamic upstream PDL coefficients
// (`pre4`, `post4`, `comb`). Plain C++ dereference is `readonly` in LLVM (so it
// cannot cross `pdlWait()`'s `"memory"` clobber) while allowing burst scheduling.
__device__ __forceinline__ float4 ldgF4(float const* ptr)
{
    return *reinterpret_cast<float4 const*>(ptr);
}

__device__ __forceinline__ float bf16x2Lo(uint32_t w)
{
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float bf16x2Hi(uint32_t w)
{
    return __uint_as_float(w & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t packBf16x2(float lo, float hi)
{
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ float rsqrtApproxFtz(float x)
{
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float rcpApproxFtz(float x)
{
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fmaFtz(float a, float b, float c)
{
    float d;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}

__device__ __forceinline__ float addFtz(float a, float b)
{
    float d;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float subFtz(float a, float b)
{
    float d;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float mulFtz(float a, float b)
{
    float d;
    asm("mul.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float maxFtz(float a, float b)
{
    float d;
    asm("max.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float divFtz(float a, float b)
{
    float d;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float expFtzPos(float x)
{
    float d;
    asm("{\n\t.reg .f32 t;\n\tmul.ftz.f32 t, %1, 0f3FB8AA3B;\n\tex2.approx.ftz.f32 %0, t;\n\t}" : "=f"(d) : "f"(x));
    return d;
}

__device__ __forceinline__ float expFtzNeg(float x)
{
    float d;
    asm("{\n\t.reg .f32 t;\n\tmul.ftz.f32 t, %1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 %0, t;\n\t}" : "=f"(d) : "f"(x));
    return d;
}

__device__ __forceinline__ float sigmoidOfExp(float e)
{
    float d;
    asm("{\n\t.reg .f32 t;\n\tadd.ftz.f32 t, %1, 0f3F800000;\n\trcp.approx.ftz.f32 %0, t;\n\t}" : "=f"(d) : "f"(e));
    return d;
}

__device__ __forceinline__ void mmaM16N8K16Bf16(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t f32ToE4m3U8(float v)
{
    uint16_t pair = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, 0f00000000, %1;" : "=h"(pair) : "f"(v));
#endif
    return static_cast<uint32_t>(pair & 0xFFu);
}

__device__ __forceinline__ float e4m3U8ToF32(uint32_t code)
{
    float out = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t const pair = static_cast<uint16_t>(code & 0xFFu);
    uint32_t h2 = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(static_cast<uint16_t>(h2 & 0xFFFFu)));
#endif
    return out;
}

__device__ __forceinline__ uint32_t packE2m1x8(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7)
{
    uint32_t out = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(a0), "f"(a1), "f"(a2), "f"(a3), "f"(a4), "f"(a5), "f"(a6), "f"(a7));
#endif
    return out;
}

// Matches quantization.cuh::cvt_warp_fp16_to_fp4<__nv_bfloat16, 16, false> bit for bit.
__device__ __forceinline__ void nvfp4Quant16Exact(
    float const v[16], float globalScale, float rcp6, float rcpGs, uint32_t& sf, uint32_t& q0, uint32_t& q1)
{
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        amax = fmaxf(amax, fabsf(v[i]));
    }
    sf = f32ToE4m3U8(__fmul_rn(globalScale, __fmul_rn(amax, rcp6)));
    float const invSc = (__float_as_uint(amax) != 0u) ? rcpApproxFtz(__fmul_rn(e4m3U8ToF32(sf), rcpGs)) : 0.0f;
    q0 = packE2m1x8(__fmul_rn(v[0], invSc), __fmul_rn(v[1], invSc), __fmul_rn(v[2], invSc), __fmul_rn(v[3], invSc),
        __fmul_rn(v[4], invSc), __fmul_rn(v[5], invSc), __fmul_rn(v[6], invSc), __fmul_rn(v[7], invSc));
    q1 = packE2m1x8(__fmul_rn(v[8], invSc), __fmul_rn(v[9], invSc), __fmul_rn(v[10], invSc), __fmul_rn(v[11], invSc),
        __fmul_rn(v[12], invSc), __fmul_rn(v[13], invSc), __fmul_rn(v[14], invSc), __fmul_rn(v[15], invSc));
}

// Matches quantization.cuh::cvt_warp_fp16_to_mxfp8 bit for bit, including 0.0 and subnormals.
__device__ __forceinline__ float mxfp8ScaleInv(float amax, uint32_t& sfOut)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    float const sf = __fmul_rn(amax, rcpApproxFtz(448.0f));
    uint16_t e = 0u;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, 0f00000000, %1;" : "=h"(e) : "f"(sf));
    uint32_t const exp = static_cast<uint32_t>(e & 0xFFu);
    sfOut = exp;
    if (amax == 0.0f)
    {
        return 0.0f;
    }
    return (exp == 0u) ? 1.0f : __uint_as_float((254u - exp) << 23);
#else
    float const scaled = __fmul_rn(amax, 1.0f / 448.0f);
    uint32_t const bits = __float_as_uint(scaled);
    uint32_t exp = ((bits >> 23) & 255u) + ((bits & 0x7FFFFFu) != 0u ? 1u : 0u);
    if (scaled <= 5.877471754111438e-39f)
    {
        exp = 0u;
    }
    else if (exp > 254u)
    {
        exp = 254u;
    }
    sfOut = exp;
    if (amax == 0.0f)
    {
        return 0.0f;
    }
    return (exp == 0u) ? 1.0f : __uint_as_float((254u - exp) << 23);
#endif
}

__device__ __forceinline__ uint32_t packE4m3x4Scaled(float a0, float a1, float a2, float a3, float s)
{
    __nv_fp8x2_storage_t const lo
        = __nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(a0, s), __fmul_rn(a1, s)), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t const hi
        = __nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(a2, s), __fmul_rn(a3, s)), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ int64_t sfOffset128x4(int64_t row, int64_t colBlk, int64_t sfCols)
{
    return (row / 128) * (sfCols * 128LL) + (colBlk / 4) * 512LL + (row % 32) * 16LL + ((row % 128) / 32) * 4LL
        + (colBlk % 4);
}

__device__ __forceinline__ void e2m1x8ExactAccumF32(uint32_t word, float scale, float2 (&acc)[4])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t p0 = 0u;
    uint32_t p1 = 0u;
    uint32_t p2 = 0u;
    uint32_t p3 = 0u;
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t}\n"
        : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3)
        : "r"(word));
    float2 const sc = {scale, scale};
    acc[0] = __fadd2_rn(acc[0], __fmul2_rn(__bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&p0)), sc));
    acc[1] = __fadd2_rn(acc[1], __fmul2_rn(__bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&p1)), sc));
    acc[2] = __fadd2_rn(acc[2], __fmul2_rn(__bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&p2)), sc));
    acc[3] = __fadd2_rn(acc[3], __fmul2_rn(__bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&p3)), sc));
#else
    static_cast<void>(word);
    static_cast<void>(scale);
    static_cast<void>(acc);
#endif
}

} // namespace kernels::mhc::sm103::detail

TRTLLM_NAMESPACE_END
