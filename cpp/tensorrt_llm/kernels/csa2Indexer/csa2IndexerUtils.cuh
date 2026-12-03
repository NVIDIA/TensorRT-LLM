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

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::csa2Indexer::detail
{

constexpr int kMaxDevices = 64;

__device__ __forceinline__ uint32_t smemAddr(void const* ptr)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void pdlWait(bool enable)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (enable)
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#else
    static_cast<void>(enable);
#endif
}

__device__ __forceinline__ void pdlLaunchDependents(bool enable)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (enable)
    {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#else
    static_cast<void>(enable);
#endif
}

__device__ __forceinline__ uint64_t makePolicyEvictFirst()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t pol = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0;
#endif
}

__device__ __forceinline__ void redSmemAddU32(uint32_t* addr, uint32_t val)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("red.relaxed.cta.shared::cta.add.u32 [%0], %1;" ::"r"(smemAddr(addr)), "r"(val) : "memory");
#else
    atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void redSmemAddS32(int32_t* addr, int32_t val)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("red.relaxed.cta.shared::cta.add.u32 [%0], %1;" ::"r"(smemAddr(addr)), "r"(val) : "memory");
#else
    atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ int32_t casSmemS32(int32_t* addr, int32_t cmp, int32_t val)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int32_t out = 0;
    asm volatile("atom.relaxed.cta.shared::cta.cas.b32 %0, [%1], %2, %3;"
                 : "=r"(out)
                 : "r"(smemAddr(addr)), "r"(cmp), "r"(val)
                 : "memory");
    return out;
#else
    return atomicCAS(addr, cmp, val);
#endif
}

__device__ __forceinline__ uint32_t bf16ToOrderedKey(uint32_t bits)
{
    uint32_t const b = bits & 0xFFFFu;
    return (b & 0x8000u) ? b : ((~b) & 0x7FFFu);
}

__device__ __forceinline__ uint32_t maxBf16x2U32(uint32_t a, uint32_t b)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t out = 0;
    asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
#else
    static_cast<void>(a);
    static_cast<void>(b);
    return 0;
#endif
}

__device__ __forceinline__ void mbarInit(uint64_t* mbar, uint32_t count)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smemAddr(mbar)), "r"(count) : "memory");
#else
    static_cast<void>(mbar);
    static_cast<void>(count);
#endif
}

__device__ __forceinline__ void mbarWaitParity(uint64_t* mbar, uint32_t phase)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t const addr = smemAddr(mbar);
    asm volatile(
        "{\n\t.reg .pred p;\n\tW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::
            "r"(addr),
        "r"(phase)
        : "memory");
#else
    static_cast<void>(mbar);
    static_cast<void>(phase);
#endif
}

__device__ __forceinline__ void tmaLoad1dEvictFirst(
    void* dstSmem, void const* srcGmem, uint32_t bytes, uint64_t* mbar, uint64_t pol)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t const dstAddr = smemAddr(dstSmem);
    uint32_t const mbarAddr = smemAddr(mbar);
    asm volatile(
        "mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n\t"
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%2], [%3], %1, [%0], %4;" ::"r"(
            mbarAddr),
        "r"(bytes), "r"(dstAddr), "l"(srcGmem), "l"(pol)
        : "memory");
#else
    static_cast<void>(dstSmem);
    static_cast<void>(srcGmem);
    static_cast<void>(bytes);
    static_cast<void>(mbar);
    static_cast<void>(pol);
#endif
}

__device__ __forceinline__ void stGlobalNaS32(int32_t* ptr, int32_t val)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("st.global.L1::no_allocate.s32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void stGlobalNaV4S32(void* ptr, int32_t a, int32_t b, int32_t c, int32_t d)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("st.global.L1::no_allocate.v4.s32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(a), "r"(b), "r"(c), "r"(d)
                 : "memory");
#else
    *reinterpret_cast<int4*>(ptr) = make_int4(a, b, c, d);
#endif
}

__device__ __forceinline__ uint4 ldGlobalNcV4U32(void const* ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<uint4 const*>(ptr);
#endif
}

__device__ __forceinline__ void warp0Scan256(uint32_t const* __restrict__ hist, int32_t k, int32_t pinAbove, int lane,
    int32_t& outBin, int32_t& outRem, int32_t& outExact)
{
    uint4 const v0 = reinterpret_cast<uint4 const*>(hist)[lane * 2 + 0];
    uint4 const v1 = reinterpret_cast<uint4 const*>(hist)[lane * 2 + 1];
    int32_t const total = static_cast<int32_t>((v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w));
    int32_t incl = total;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1)
    {
        int32_t const up = __shfl_up_sync(0xFFFFFFFFu, incl, s);
        if (lane >= s)
        {
            incl += up;
        }
    }
    if (k <= pinAbove)
    {
        outBin = -1;
        outRem = k;
        outExact = 1;
        return;
    }
    int32_t run = pinAbove + incl - total;
    bool const owner = (run < k) && (k <= pinAbove + incl);
    uint32_t const mask = __ballot_sync(0xFFFFFFFFu, owner);
    int const srcLane = __ffs(mask) - 1;
    int32_t found = 0;
    int32_t rem = 0;
    int32_t exact = 0;
    if (owner)
    {
        uint32_t const c[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int32_t const ci = static_cast<int32_t>(c[i]);
            if (run < k && k <= run + ci)
            {
                found = lane * 8 + i;
                rem = k - run;
                exact = (rem == ci) ? 1 : 0;
            }
            run += ci;
        }
    }
    outBin = __shfl_sync(0xFFFFFFFFu, found, srcLane);
    outRem = __shfl_sync(0xFFFFFFFFu, rem, srcLane);
    outExact = __shfl_sync(0xFFFFFFFFu, exact, srcLane);
}

template <typename KernelFn, typename... Args>
inline void launchWithPdl(
    KernelFn fn, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool enablePdl, Args... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    if (enablePdl)
    {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

} // namespace kernels::csa2Indexer::detail

TRTLLM_NAMESPACE_END
