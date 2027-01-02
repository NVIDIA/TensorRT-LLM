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
#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/common/cudaDriverWrapper.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <mutex>
#include <set>
#include <utility>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::sm103LowMMoe::detail
{

#if defined(__CUDA_ARCH__)

__device__ __forceinline__ uint32_t smemAddr(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void pdlWait()
{
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdlLaunchDependents()
{
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint4 ldGlobalCsV4(void const* ptr)
{
    uint4 v{};
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ldGlobalCaV4(void const* ptr)
{
    uint4 v{};
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mmaM16n8k16Bf16(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void fp8x4ToBf16x4S2(uint32_t x, uint32_t s2, uint32_t& o0, uint32_t& o1)
{
    asm("{\n\t"
        ".reg .b16 lo, hi;\n\t"
        "mov.b32 {lo, hi}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %1, hi;\n\t"
        "mul.rn.bf16x2 %0, %0, %3;\n\t"
        "mul.rn.bf16x2 %1, %1, %3;\n\t"
        "}"
        : "=r"(o0), "=r"(o1)
        : "r"(x), "r"(s2));
}

__device__ __forceinline__ uint32_t u8ToS2(uint32_t b)
{
    uint32_t const s = (b & 0xFFU) << 23;
    return s | (s >> 16);
}

__device__ __forceinline__ bool electOne()
{
    uint32_t pred = 0U;
    asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, 0xffffffff;\n\tselp.u32 %0, 1, 0, p;\n\t}" : "=r"(pred));
    return pred != 0U;
}

__device__ __forceinline__ void prefetchTmap(CUtensorMap const* tmap)
{
    asm volatile("prefetch.tensormap [%0];" ::"l"(tmap));
}

__device__ __forceinline__ void prefetchBulkL2(void const* ptr, uint32_t nbytes)
{
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(ptr), "r"(nbytes));
}

__device__ __forceinline__ void mbarInit(uint64_t* bar, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smemAddr(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarInitFence()
{
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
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
    uint32_t const addr = smemAddr(bar);
    asm volatile(
        "{\n\t.reg .pred P1;\n\tLAB_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 10000000;\n\t"
        "@!P1 bra LAB_WAIT_%=;\n\t}" ::"r"(addr),
        "r"(phase)
        : "memory");
}

__device__ __forceinline__ uint64_t evictFirstPolicy()
{
    uint64_t pol = 0ULL;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

template <bool kEvict>
__device__ __forceinline__ void tmaLoad2d(
    uint32_t dstSmem, CUtensorMap const* tmap, uint64_t* mbar, int32_t xByte, int32_t yRow, uint64_t policy)
{
    if constexpr (kEvict)
    {
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0], [%1, {%3, %4}], [%2], %5;" ::"r"(dstSmem),
            "l"(tmap), "r"(smemAddr(mbar)), "r"(xByte), "r"(yRow), "l"(policy)
            : "memory");
    }
    else
    {
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
            "[%0], [%1, {%3, %4}], [%2];" ::"r"(dstSmem),
            "l"(tmap), "r"(smemAddr(mbar)), "r"(xByte), "r"(yRow)
            : "memory");
    }
}

template <bool kEvict>
__device__ __forceinline__ void tmaLoad3d(
    uint32_t dstSmem, CUtensorMap const* tmap, uint64_t* mbar, int32_t c0, int32_t c1, int32_t c2, uint64_t policy)
{
    if constexpr (kEvict)
    {
        asm volatile(
            "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0], [%1, {%3, %4, %5}], [%2], %6;" ::"r"(dstSmem),
            "l"(tmap), "r"(smemAddr(mbar)), "r"(c0), "r"(c1), "r"(c2), "l"(policy)
            : "memory");
    }
    else
    {
        asm volatile(
            "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
            "[%0], [%1, {%3, %4, %5}], [%2];" ::"r"(dstSmem),
            "l"(tmap), "r"(smemAddr(mbar)), "r"(c0), "r"(c1), "r"(c2)
            : "memory");
    }
}

template <bool kEvict>
__device__ __forceinline__ void bulkLoad1d(
    uint32_t dstSmem, void const* srcGmem, uint32_t nbytes, uint64_t* mbar, uint64_t policy)
{
    if constexpr (kEvict)
    {
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0], [%1], %2, [%3], %4;" ::"r"(dstSmem),
            "l"(srcGmem), "r"(nbytes), "r"(smemAddr(mbar)), "l"(policy)
            : "memory");
    }
    else
    {
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
            "[%0], [%1], %2, [%3];" ::"r"(dstSmem),
            "l"(srcGmem), "r"(nbytes), "r"(smemAddr(mbar))
            : "memory");
    }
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
    uint64_t const lo = static_cast<uint64_t>((saddr >> 4) & 0x7FFFU) | (1ULL << 16);
    uint64_t const hi = static_cast<uint64_t>(1024U >> 4) | (1ULL << 14) | (2ULL << 29);
    return lo | (hi << 32);
}

__device__ __forceinline__ uint64_t makeDescSw32(uint32_t saddr)
{
    uint64_t const lo = static_cast<uint64_t>((saddr >> 4) & 0x7FFFU) | (1ULL << 16);
    uint64_t const hi = static_cast<uint64_t>(256U >> 4) | (1ULL << 14) | (6ULL << 29);
    return lo | (hi << 32);
}

__device__ __forceinline__ uint64_t makeDescSf(uint32_t saddr)
{
    uint64_t const lo = static_cast<uint64_t>((saddr >> 4) & 0x7FFFU) | (1ULL << 16);
    uint64_t const hi = static_cast<uint64_t>(128U >> 4) | (1ULL << 14);
    return lo | (hi << 32);
}

constexpr __host__ __device__ uint32_t makeIdescNvfp4(
    uint32_t m, uint32_t n, uint32_t kSizeBit, uint32_t aSfId, uint32_t bSfId)
{
    return (1U << 7) | (1U << 10) | (((n >> 3) & 0x3FU) << 17) | (((m >> 4) & 0x1FU) << 24) | ((aSfId & 3U) << 29)
        | ((bSfId & 3U) << 4) | ((kSizeBit & 1U) << 31);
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

__device__ __forceinline__ void tcgen05MmaNvfp4(uint32_t dTmem, uint64_t aDesc, uint64_t bDesc, uint32_t idesc,
    uint32_t sfaTmem, uint32_t sfbTmem, uint32_t enableD)
{
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n\t}" ::"r"(
            dTmem),
        "l"(aDesc), "l"(bDesc), "r"(idesc), "r"(sfaTmem), "r"(sfbTmem), "r"(enableD)
        : "memory");
}

__device__ __forceinline__ void tcgen05Commit(uint64_t* mbar)
{
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smemAddr(mbar)) : "memory");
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

__device__ __forceinline__ void tcgen05LdX2(uint32_t taddr, float& v0, float& v1)
{
    uint32_t r0 = 0U;
    uint32_t r1 = 0U;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x2.b32 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(taddr));
    v0 = __uint_as_float(r0);
    v1 = __uint_as_float(r1);
}

__device__ __forceinline__ void tcgen05WaitLd()
{
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

//! Wait for the MMA phase and order subsequent TMEM loads.
__device__ __forceinline__ void waitAccumulator(uint64_t* bar, uint32_t phase)
{
    mbarWait(bar, phase);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

//! Drain and order TMEM loads before allowing the MMA warp to reuse the stage.
__device__ __forceinline__ void releaseAccumulator(uint64_t* empty)
{
    tcgen05WaitLd();
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    mbarArrive(empty);
}

__device__ __forceinline__ void stGlobalV2B32(void* ptr, uint32_t w0, uint32_t w1)
{
    asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(ptr), "r"(w0), "r"(w1) : "memory");
}

__device__ __forceinline__ float rcpApproxFtz(float x)
{
    float y = 0.0F;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t f32ToE4m3Byte(float x)
{
    uint32_t out = 0U;
    asm("{\n\t.reg .b16 pair;\n\tcvt.rn.satfinite.e4m3x2.f32 pair, 0f00000000, %1;\n\tcvt.u32.u16 %0, pair;\n\t}"
        : "=r"(out)
        : "f"(x));
    return out & 0xFFU;
}

__device__ __forceinline__ float e4m3ByteToF32(uint32_t code)
{
    float out = 0.0F;
    asm("{\n\t.reg .b16 pair, lo, hi;\n\t.reg .b32 halves;\n\tcvt.u16.u32 pair, %1;\n\t"
        "cvt.rn.f16x2.e4m3x2 halves, pair;\n\tmov.b32 {lo, hi}, halves;\n\tcvt.f32.f16 %0, lo;\n\t}"
        : "=f"(out)
        : "r"(code));
    return out;
}

template <bool kUseU96>
__device__ __forceinline__ void issueMmaK256(
    uint32_t tmemAcc, uint32_t saAddr, uint32_t sbAddr, uint32_t tsfaBase, uint32_t tsfbBase, bool firstK)
{
    uint64_t const da0 = makeDescSw128(saAddr);
    uint64_t const db0 = makeDescSw128(sbAddr);
    uint32_t const en0 = firstK ? 0U : 1U;
    if constexpr (kUseU96)
    {
        constexpr uint32_t kId0 = makeIdescNvfp4(128U, 8U, 1U, 0U, 0U);
        constexpr uint32_t kId1 = makeIdescNvfp4(128U, 8U, 1U, 2U, 2U);
        constexpr uint32_t kId2 = makeIdescNvfp4(128U, 8U, 0U, 0U, 0U);
        tcgen05MmaNvfp4(tmemAcc, da0, db0, kId0, tsfaBase + 0U, tsfbBase + 0U, en0);
        tcgen05MmaNvfp4(tmemAcc, da0 + 3U, db0 + 3U, kId1, tsfaBase + 4U, tsfbBase + 4U, 1U);
        tcgen05MmaNvfp4(tmemAcc, da0 + 6U, db0 + 6U, kId2, tsfaBase + 12U, tsfbBase + 12U, 1U);
    }
    else
    {
        constexpr uint32_t kId64 = makeIdescNvfp4(128U, 8U, 0U, 0U, 0U);
        tcgen05MmaNvfp4(tmemAcc, da0, db0, kId64, tsfaBase + 0U, tsfbBase + 0U, en0);
        tcgen05MmaNvfp4(tmemAcc, da0 + 2U, db0 + 2U, kId64, tsfaBase + 4U, tsfbBase + 4U, 1U);
        tcgen05MmaNvfp4(tmemAcc, da0 + 4U, db0 + 4U, kId64, tsfaBase + 8U, tsfbBase + 8U, 1U);
        tcgen05MmaNvfp4(tmemAcc, da0 + 6U, db0 + 6U, kId64, tsfaBase + 12U, tsfbBase + 12U, 1U);
    }
}

#endif // defined(__CUDA_ARCH__)

inline CUtensorMapL2promotion toL2Promotion(int mode)
{
    switch (mode)
    {
    case 1: return CU_TENSOR_MAP_L2_PROMOTION_L2_64B;
    case 2: return CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
    case 3: return CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
    default: return CU_TENSOR_MAP_L2_PROMOTION_NONE;
    }
}

inline CUtensorMap encodeTensorMapTiled(int rank, void const* base, cuuint64_t const* dims, cuuint64_t const* strides,
    cuuint32_t const* box, CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promo)
{
    CUtensorMap tensorMap{};
    cuuint32_t const elemStrides[3] = {1U, 1U, 1U};
    auto const driver = common::CUDADriverWrapper::getInstance();
    TLLM_CU_CHECK(driver->cuTensorMapEncodeTiled(&tensorMap, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank,
        const_cast<void*>(base), dims, strides, box, elemStrides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2Promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return tensorMap;
}

template <typename KernelT>
inline void ensureDynamicSmemAttr(KernelT kernel, size_t smemBytes)
{
    static std::mutex sMutex;
    static std::set<std::pair<int, void const*>> sConfigured;
    int device = 0;
    TLLM_CUDA_CHECK(cudaGetDevice(&device));
    auto const key = std::make_pair(device, reinterpret_cast<void const*>(kernel));
    std::lock_guard<std::mutex> const lock(sMutex);
    if (sConfigured.find(key) == sConfigured.end())
    {
        TLLM_CUDA_CHECK(
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smemBytes)));
        sConfigured.insert(key);
    }
}

} // namespace kernels::sm103LowMMoe::detail

TRTLLM_NAMESPACE_END
