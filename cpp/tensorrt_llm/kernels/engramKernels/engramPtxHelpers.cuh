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

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::engram::detail
{

//! Default upper bound (300 s) on cross-GPU spin waits before trapping with a diagnosable CUDA error.
constexpr uint64_t kEngramSpinTimeoutNs = 300ULL * 1000ULL * 1000ULL * 1000ULL;

struct alignas(32) U32x8
{
    uint32_t v[8];
};

struct alignas(16) U32x4
{
    uint32_t v[4];
};

#if !defined(PLACEHOLDER_KERNELS) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030

//! Exact widening of four packed E2M1 nibbles in the low 16 bits to four E4M3 bytes.
__device__ __forceinline__ uint32_t e2m1x4ToE4m3x4(uint32_t nibbles)
{
    uint32_t out;
    asm("{\n"
        "  .reg .b32 lo, hi, sel, sign, bit, res;\n"
        "  mov.b32 lo, 0x3C383000;\n"
        "  mov.b32 hi, 0x4C484440;\n"
        "  and.b32 sel, %1, 0x7777;\n"
        "  prmt.b32 res, lo, hi, sel;\n"
        "  and.b32 sign, %1, 0x8;\n"
        "  shl.b32 sign, sign, 4;\n"
        "  and.b32 bit, %1, 0x80;\n"
        "  shl.b32 bit, bit, 8;\n"
        "  or.b32 sign, sign, bit;\n"
        "  and.b32 bit, %1, 0x800;\n"
        "  shl.b32 bit, bit, 12;\n"
        "  or.b32 sign, sign, bit;\n"
        "  and.b32 bit, %1, 0x8000;\n"
        "  shl.b32 bit, bit, 16;\n"
        "  or.b32 sign, sign, bit;\n"
        "  or.b32 %0, res, sign;\n"
        "}\n"
        : "=r"(out)
        : "r"(nibbles));
    return out;
}

//! Exact E4M3x2 * scale -> BF16x2 conversion matching lookup.py and adp_exchange.py bit for bit.
__device__ __forceinline__ uint32_t e4m3x2ScaleToBf16x2(uint32_t pair16, float scale)
{
    uint32_t out;
    asm("{\n"
        "  .reg .b16 s, lo, hi;\n"
        "  .reg .b32 h;\n"
        "  .reg .f32 f0, f1, p0, p1;\n"
        "  cvt.u16.u32 s, %1;\n"
        "  cvt.rn.f16x2.e4m3x2 h, s;\n"
        "  mov.b32 {lo, hi}, h;\n"
        "  cvt.f32.f16 f0, lo;\n"
        "  cvt.f32.f16 f1, hi;\n"
        "  mul.rn.f32 p0, f0, %2;\n"
        "  mul.rn.f32 p1, f1, %2;\n"
        "  cvt.rn.bf16x2.f32 %0, p1, p0;\n"
        "}\n"
        : "=r"(out)
        : "r"(pair16), "f"(scale));
    return out;
}

//! Exact UE8M0 exponent code -> FP32 (code 0 is subnormal 2^-127, code 255 is NaN).
__device__ __forceinline__ float ue8m0ToF32(uint32_t code)
{
    uint32_t const bits = (code == 0U) ? 0x00400000U : ((code == 255U) ? 0x7FC00000U : (code << 23));
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint2 ldgEvictU2(void const* ptr)
{
    uint2 v;
    asm volatile("ld.global.L1::evict_first.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ldgEvictU4(void const* ptr)
{
    uint4 v;
    asm volatile("ld.global.L1::evict_first.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ldgEvictU32(void const* ptr)
{
    uint32_t v;
    asm volatile("ld.global.L1::evict_first.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint64_t ldgEvictU64(void const* ptr)
{
    uint64_t v;
    asm volatile("ld.global.L1::evict_first.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ldgNoAllocV2(void const* ptr)
{
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.b32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint64_t ldgNoAllocU64(void const* ptr)
{
    uint64_t r;
    asm volatile("ld.global.nc.L1::no_allocate.b64 %0, [%1];" : "=l"(r) : "l"(ptr));
    return r;
}

__device__ __forceinline__ U32x4 ldgNoAllocV4(void const* ptr)
{
    U32x4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ U32x8 ldgV8(void const* ptr)
{
    U32x8 r;
    asm volatile(
        "ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr));
    return r;
}

__device__ __forceinline__ U32x8 ldgNoAllocV8(void const* ptr)
{
    U32x8 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr));
    return r;
}

__device__ __forceinline__ void stgV4(void* ptr, U32x4 const& r)
{
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3])
                 : "memory");
}

__device__ __forceinline__ void stgV8(void* ptr, U32x8 const& r)
{
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]),
                 "r"(r.v[3]), "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7])
                 : "memory");
}

__device__ __forceinline__ uint64_t makeL2EvictFirstPolicy()
{
    uint64_t p = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ void prefetchL2(void const* ptr)
{
    asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr));
}

__device__ __forceinline__ uint4 ldgU4L2EvictFirst(void const* ptr, uint64_t policy)
{
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(policy));
    return r;
}

__device__ __forceinline__ void stgU4L2EvictFirst(void* ptr, uint4 r, uint64_t policy)
{
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(ptr), "r"(r.x),
                 "r"(r.y), "r"(r.z), "r"(r.w), "l"(policy)
                 : "memory");
}

__device__ __forceinline__ uint32_t ldRlxSysU32(void const* ptr)
{
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ldAcqSysU32(void const* ptr)
{
    uint32_t v;
    asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void stRelSysU32(void* ptr, uint32_t val)
{
    asm volatile("st.release.sys.global.b32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ldRlxGpuU32(void const* ptr)
{
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ldAcqGpuU32(void const* ptr)
{
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void stRlxGpuU32(void* ptr, uint32_t val)
{
    asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void stRelGpuU32(void* ptr, uint32_t val)
{
    asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint64_t ldRlxGpuU64(void const* ptr)
{
    uint64_t v;
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void stRlxGpuU64(void* ptr, uint64_t val)
{
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint32_t atomAcqRelGpuAddU32(void* ptr, uint32_t val)
{
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ void fenceAcqRelSys()
{
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ void nanoSleep(int32_t ns)
{
    if (ns > 0)
    {
        asm volatile("nanosleep.u32 %0;" ::"r"(ns));
    }
}

//! Wall-clock GPU timestamp in nanoseconds (only queried inside cold spin loops).
__device__ __forceinline__ uint64_t globalTimerNs()
{
    uint64_t ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}

__device__ __forceinline__ float2 bf2U32ToF2(uint32_t raw)
{
    return make_float2(__uint_as_float(raw << 16), __uint_as_float(raw & 0xFFFF0000U));
}

__device__ __forceinline__ uint32_t f2ToBf2U32(float2 f)
{
    __nv_bfloat162 const b = __float22bfloat162_rn(f);
    unsigned short const lo = __bfloat16_as_ushort(__low2bfloat16(b));
    unsigned short const hi = __bfloat16_as_ushort(__high2bfloat16(b));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

#endif // !defined(PLACEHOLDER_KERNELS) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030

} // namespace kernels::engram::detail

TRTLLM_NAMESPACE_END
