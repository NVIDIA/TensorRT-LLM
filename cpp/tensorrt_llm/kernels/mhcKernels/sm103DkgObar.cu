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
#include "tensorrt_llm/kernels/mhcKernels/sm103MhcKernels.h"

#include <cstdlib>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::mhc::sm103
{
#if !defined(PLACEHOLDER_KERNELS)
namespace
{

using u8_t = uint8_t;
using u32_t = uint32_t;
using u64_t = unsigned long long;
using i64_t = long long;

// 80 projection CTAs cover 5120 channels. Four more per token reduce the TP8 sum,
// update the residual streams and write both BF16 and NVFP4 normalized activations.
constexpr int kObCtas = 80;
constexpr int kClusterDim = 4;
constexpr int kMaxGroups = 4;
constexpr int kBlockThreads = 256;
constexpr int kRows = 6;
constexpr int kRanks = 8;
constexpr uint32_t kNegZero = 0x80000000u;
constexpr int kHidden = 5120;
constexpr int kVecs = kHidden / 8;
constexpr int kExtent = 1024;
constexpr int kTokThreads = kVecs / kClusterDim;
constexpr int kTokWarps = kTokThreads / 32;
constexpr int kTotalCtas = kObCtas + kClusterDim * kRows;

// The following BF16 round must see subnormal sums even with --use_fast_math.
__device__ __forceinline__ float addRn(float x, float y)
{
    float result;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(x), "f"(y));
    return result;
}

__device__ __forceinline__ u64_t readGlobalTimer()
{
    u64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

__device__ __forceinline__ void checkDeadline(u64_t start)
{
    // Never return an incomplete sum to the next layer.
    if (readGlobalTimer() - start >= 5000000000ULL)
    {
        asm volatile("trap;" ::: "memory");
    }
}

struct __align__(32) U32x8
{
    u32_t w[8];
};

__device__ __forceinline__ void pdlWait()
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdlLaunch()
{
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void fenceAcqRelGpu()
{
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ void fenceMbarInitCluster()
{
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void clusterArriveWait()
{
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
}

__device__ __forceinline__ u32_t smemU32addr(void const* ptr)
{
    return (u32_t) __cvta_generic_to_shared(ptr);
}

__device__ __forceinline__ void mbarInit(u32_t smem_addr, u32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarExpectTx(u32_t smem_addr, u32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void mbarWaitPhase0(u32_t smem_addr)
{
    u32_t done = 0u;
    auto const start = readGlobalTimer();
    while (!done)
    {
        checkDeadline(start);
        asm volatile(
            "{\n\t.reg .pred p;\n\t"
            "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\t"
            "selp.u32 %0, 1, 0, p;\n\t}"
            : "=r"(done)
            : "r"(smem_addr)
            : "memory");
    }
}

__device__ __forceinline__ void stAsyncDsmemF32(u32_t dst_smem, u32_t mbar_smem, u32_t cta_rank, float val)
{
    u32_t r_dst, r_mbar;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r_dst) : "r"(dst_smem), "r"(cta_rank));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r_mbar) : "r"(mbar_smem), "r"(cta_rank));
    asm volatile(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(r_dst), "f"(val), "r"(r_mbar)
        : "memory");
}

__device__ __forceinline__ void barArrive1(int threads)
{
    asm volatile("bar.arrive 1, %0;" ::"r"(threads) : "memory");
}

__device__ __forceinline__ void barSync1(int threads)
{
    asm volatile("bar.sync 1, %0;" ::"r"(threads) : "memory");
}

__device__ __forceinline__ u64_t evictFirstPol()
{
    u64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ u64_t evictLastPol()
{
    u64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint4 ldgV4NaL2256b(void const* ptr, u64_t wp)
{
    uint4 r;
    asm volatile("ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(wp));
    return r;
}

__device__ __forceinline__ uint4 ldgV4Coh(void const* ptr)
{
    uint4 r;
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr)
                 : "memory");
    return r;
}

__device__ __forceinline__ U32x8 ldgV8Coh(void const* ptr)
{
    U32x8 r;
    asm volatile(
        "ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]), "=r"(r.w[4]), "=r"(r.w[5]), "=r"(r.w[6]), "=r"(r.w[7])
        : "l"(ptr)
        : "memory");
    return r;
}

__device__ __forceinline__ float ldgF32Coh(float const* ptr)
{
    float r;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(r) : "l"(ptr));
    return r;
}

__device__ __forceinline__ float4 ldgF4Coh(float const* ptr)
{
    float4 r;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(ptr)
                 : "memory");
    return r;
}

__device__ __forceinline__ u32_t ldVolU32(u64_t addr)
{
    u32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void stVolU32(u64_t addr, u32_t v)
{
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ void ldVolV4(u64_t addr, u32_t& a, u32_t& b, u32_t& c, u32_t& d)
{
    asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(addr)
                 : "memory");
}

__device__ __forceinline__ void stGlobalV4(u64_t addr, u32_t a, u32_t b, u32_t c, u32_t d)
{
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" ::"l"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

__device__ __forceinline__ void stGlobalV4L2(u64_t addr, u32_t a, u32_t b, u32_t c, u32_t d, u64_t pol)
{
    asm volatile(
        "st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(addr), "r"(a), "r"(b), "r"(c), "r"(d), "l"(pol)
        : "memory");
}

__device__ __forceinline__ void stgV4NaVal(u64_t addr, u32_t v)
{
    asm volatile("st.global.L1::no_allocate.v4.b32 [%0], {%1,%1,%1,%1};" ::"l"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ void multimemStV4(u64_t addr, u32_t a, u32_t b, u32_t c, u32_t d)
{
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(addr), "f"(__uint_as_float(a)),
                 "f"(__uint_as_float(b)), "f"(__uint_as_float(c)), "f"(__uint_as_float(d))
                 : "memory");
}

__device__ __forceinline__ u32_t atomAcqRelGpuAddU32(u64_t addr, u32_t v)
{
    u32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(prev) : "l"(addr), "r"(v) : "memory");
    return prev;
}

__device__ __forceinline__ float bf16x2Lo(u32_t w)
{
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float bf16x2Hi(u32_t w)
{
    return __uint_as_float(w & 0xFFFF0000u);
}

__device__ __forceinline__ u32_t packBf16x2(float lo, float hi)
{
    u32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ float mulRn(float a, float b)
{
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float fmaRn(float a, float b, float c)
{
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float rsqrtCute(float x)
{
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ u32_t negZeroToZeroBf16x2(u32_t w)
{
    u32_t const lo = ((w & 0xFFFFu) == 0x8000u) ? 0u : (w & 0xFFFFu);
    u32_t const hi = ((w & 0xFFFF0000u) == 0x80000000u) ? 0u : (w & 0xFFFF0000u);
    return lo | hi;
}

__device__ __forceinline__ u32_t unpackUe8m0S2(u32_t pk, int idx)
{
    u32_t const b = (pk >> (idx * 8)) & 0xFFu;
    u32_t const sf = b == 0 ? 0x00400000u : (b == 255 ? 0x7fc00000u : b << 23);
    return sf | (sf >> 16);
}

__device__ __forceinline__ void fp8x4ToBf16x4S2(u32_t x, u32_t s2, u32_t& o0, u32_t& o1)
{
    asm("{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\tcvt.rn.bf16x2.e4m3x2 %1, hi;\n\t"
        "mul.rn.bf16x2 %0, %0, %3;\n\tmul.rn.bf16x2 %1, %1, %3;\n\t}"
        : "=r"(o0), "=r"(o1)
        : "r"(x), "r"(s2));
}

__device__ __forceinline__ void mmaM16n8k16Bf16(
    float& d0, float& d1, float& d2, float& d3, u32_t a0, u32_t a1, u32_t a2, u32_t a3, u32_t b0, u32_t b1)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ u32_t anyNeg032(u32_t w0, u32_t w1, u32_t w2, u32_t w3, u32_t w4, u32_t w5, u32_t w6,
    u32_t w7, u32_t w8, u32_t w9, u32_t w10, u32_t w11, u32_t w12, u32_t w13, u32_t w14, u32_t w15, u32_t w16,
    u32_t w17, u32_t w18, u32_t w19, u32_t w20, u32_t w21, u32_t w22, u32_t w23, u32_t w24, u32_t w25, u32_t w26,
    u32_t w27, u32_t w28, u32_t w29, u32_t w30, u32_t w31)
{
    u32_t res;
    asm("{\n\t.reg .pred p0, p1, p2, p3, p4, p5, pt;\n\t"
        "setp.eq.u32 p0, %1, 0x80000000;\n\tsetp.eq.u32 p1, %2, 0x80000000;\n\t"
        "setp.eq.u32 p2, %3, 0x80000000;\n\tsetp.eq.u32 p3, %4, 0x80000000;\n\t"
        "setp.eq.u32 p4, %5, 0x80000000;\n\tsetp.eq.u32 p5, %6, 0x80000000;\n\t"
        "setp.eq.u32 pt, %7, 0x80000000; or.pred p0, p0, pt;\n\tsetp.eq.u32 pt, %8, 0x80000000; or.pred p1, p1, pt;\n\t"
        "setp.eq.u32 pt, %9, 0x80000000; or.pred p2, p2, pt;\n\tsetp.eq.u32 pt, %10, 0x80000000; or.pred p3, p3, "
        "pt;\n\t"
        "setp.eq.u32 pt, %11, 0x80000000; or.pred p4, p4, pt;\n\tsetp.eq.u32 pt, %12, 0x80000000; or.pred p5, p5, "
        "pt;\n\t"
        "setp.eq.u32 pt, %13, 0x80000000; or.pred p0, p0, pt;\n\tsetp.eq.u32 pt, %14, 0x80000000; or.pred p1, p1, "
        "pt;\n\t"
        "setp.eq.u32 pt, %15, 0x80000000; or.pred p2, p2, pt;\n\tsetp.eq.u32 pt, %16, 0x80000000; or.pred p3, p3, "
        "pt;\n\t"
        "setp.eq.u32 pt, %17, 0x80000000; or.pred p4, p4, pt;\n\tsetp.eq.u32 pt, %18, 0x80000000; or.pred p5, p5, "
        "pt;\n\t"
        "setp.eq.u32 pt, %19, 0x80000000; or.pred p0, p0, pt;\n\tsetp.eq.u32 pt, %20, 0x80000000; or.pred p1, p1, "
        "pt;\n\t"
        "setp.eq.u32 pt, %21, 0x80000000; or.pred p2, p2, pt;\n\tsetp.eq.u32 pt, %22, 0x80000000; or.pred p3, p3, "
        "pt;\n\t"
        "setp.eq.u32 pt, %23, 0x80000000; or.pred p4, p4, pt;\n\tsetp.eq.u32 pt, %24, 0x80000000; or.pred p5, p5, "
        "pt;\n\t"
        "setp.eq.u32 pt, %25, 0x80000000; or.pred p0, p0, pt;\n\tsetp.eq.u32 pt, %26, 0x80000000; or.pred p1, p1, "
        "pt;\n\t"
        "setp.eq.u32 pt, %27, 0x80000000; or.pred p2, p2, pt;\n\tsetp.eq.u32 pt, %28, 0x80000000; or.pred p3, p3, "
        "pt;\n\t"
        "setp.eq.u32 pt, %29, 0x80000000; or.pred p4, p4, pt;\n\tsetp.eq.u32 pt, %30, 0x80000000; or.pred p5, p5, "
        "pt;\n\t"
        "setp.eq.u32 pt, %31, 0x80000000; or.pred p0, p0, pt;\n\tsetp.eq.u32 pt, %32, 0x80000000; or.pred p1, p1, "
        "pt;\n\t"
        "or.pred p0, p0, p1;\n\tor.pred p2, p2, p3;\n\tor.pred p4, p4, p5;\n\t"
        "or.pred p0, p0, p2;\n\tor.pred p0, p0, p4;\n\tselp.b32 %0, 1, 0, p0;\n\t}"
        : "=r"(res)
        : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(w4), "r"(w5), "r"(w6), "r"(w7), "r"(w8), "r"(w9), "r"(w10), "r"(w11),
        "r"(w12), "r"(w13), "r"(w14), "r"(w15), "r"(w16), "r"(w17), "r"(w18), "r"(w19), "r"(w20), "r"(w21), "r"(w22),
        "r"(w23), "r"(w24), "r"(w25), "r"(w26), "r"(w27), "r"(w28), "r"(w29), "r"(w30), "r"(w31));
    return res;
}

__device__ __forceinline__ void lamportPollV4(u64_t base_addr, i64_t rank_stride, u32_t xw[4])
{
    u32_t g0[kRanks], g1[kRanks], g2[kRanks], g3[kRanks];
    auto const start = readGlobalTimer();
    for (;;)
    {
#pragma unroll
        for (int p = 0; p < kRanks; ++p)
        {
            ldVolV4(base_addr + (i64_t) p * rank_stride, g0[p], g1[p], g2[p], g3[p]);
        }
        u32_t pending;
        {
            pending = anyNeg032(g0[0], g1[0], g2[0], g3[0], g0[1], g1[1], g2[1], g3[1], g0[2], g1[2], g2[2], g3[2],
                g0[3], g1[3], g2[3], g3[3], g0[4], g1[4], g2[4], g3[4], g0[5], g1[5], g2[5], g3[5], g0[6], g1[6], g2[6],
                g3[6], g0[7], g1[7], g2[7], g3[7]);
        }
        if (!pending)
            break;
        checkDeadline(start);
    }
    float l0 = bf16x2Lo(g0[0]), h0 = bf16x2Hi(g0[0]);
    float l1 = bf16x2Lo(g1[0]), h1 = bf16x2Hi(g1[0]);
    float l2 = bf16x2Lo(g2[0]), h2 = bf16x2Hi(g2[0]);
    float l3 = bf16x2Lo(g3[0]), h3 = bf16x2Hi(g3[0]);
#pragma unroll
    for (int p = 1; p < kRanks; ++p)
    {
        l0 = addRn(l0, bf16x2Lo(g0[p]));
        h0 = addRn(h0, bf16x2Hi(g0[p]));
        l1 = addRn(l1, bf16x2Lo(g1[p]));
        h1 = addRn(h1, bf16x2Hi(g1[p]));
        l2 = addRn(l2, bf16x2Lo(g2[p]));
        h2 = addRn(h2, bf16x2Hi(g2[p]));
        l3 = addRn(l3, bf16x2Lo(g3[p]));
        h3 = addRn(h3, bf16x2Hi(g3[p]));
    }
    xw[0] = packBf16x2(l0, h0);
    xw[1] = packBf16x2(l1, h1);
    xw[2] = packBf16x2(l2, h2);
    xw[3] = packBf16x2(l3, h3);
}

__device__ __forceinline__ u32_t mhcPost1streamF32x2(
    u32_t xw, u32_t r0w, u32_t r1w, u32_t r2w, u32_t r3w, float pj, float c0j, float c1j, float c2j, float c3j)
{
    u32_t out;
    asm("{\n\t.reg .b32 xl, xh, rl, rh;\n\t.reg .b64 vx, vr, vc, a0;\n\t.reg .f32 fl, fh;\n\t"
        "shl.b32 xl, %1, 16; and.b32 xh, %1, 0xffff0000; mov.b64 vx, {xl, xh};\n\t"
        "mov.b64 vc, {%6, %6}; mul.rn.f32x2 a0, vc, vx;\n\t"
        "shl.b32 rl, %2, 16; and.b32 rh, %2, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vc, {%7, %7}; fma.rn.f32x2 a0, vc, vr, a0;\n\t"
        "shl.b32 rl, %3, 16; and.b32 rh, %3, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vc, {%8, %8}; fma.rn.f32x2 a0, vc, vr, a0;\n\t"
        "shl.b32 rl, %4, 16; and.b32 rh, %4, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vc, {%9, %9}; fma.rn.f32x2 a0, vc, vr, a0;\n\t"
        "shl.b32 rl, %5, 16; and.b32 rh, %5, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vc, {%10, %10}; fma.rn.f32x2 a0, vc, vr, a0;\n\t"
        "mov.b64 {fl, fh}, a0; cvt.rn.bf16x2.f32 %0, fh, fl;\n\t}"
        : "=r"(out)
        : "r"(xw), "r"(r0w), "r"(r1w), "r"(r2w), "r"(r3w), "f"(pj), "f"(c0j), "f"(c1j), "f"(c2j), "f"(c3j));
    return out;
}

__device__ __forceinline__ float mhcPostCollapseV128(u64_t ro_tok_addr, i64_t col_bytes, u32_t const xw[4], uint4 r0,
    uint4 r1, uint4 r2, uint4 r3, float4 pre4, float4 post4, float4 c0, float4 c1, float4 c2, float4 c3, u32_t liw[4])
{
    u64_t const pol_last = evictLastPol();
    u32_t const rw0[4] = {r0.x, r0.y, r0.z, r0.w};
    u32_t const rw1[4] = {r1.x, r1.y, r1.z, r1.w};
    u32_t const rw2[4] = {r2.x, r2.y, r2.z, r2.w};
    u32_t const rw3[4] = {r3.x, r3.y, r3.z, r3.w};
    float cx[4], cy[4];
    u32_t nr[4];
    float sum_sq = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p)
    {
        nr[p] = mhcPost1streamF32x2(xw[p], rw0[p], rw1[p], rw2[p], rw3[p], post4.x, c0.x, c1.x, c2.x, c3.x);
        cx[p] = mulRn(pre4.x, bf16x2Lo(nr[p]));
        cy[p] = mulRn(pre4.x, bf16x2Hi(nr[p]));
    }
    stGlobalV4L2(ro_tok_addr + 0ULL * (kHidden * 2ULL) + (u64_t) col_bytes, nr[0], nr[1], nr[2], nr[3], pol_last);
#pragma unroll
    for (int p = 0; p < 4; ++p)
    {
        nr[p] = mhcPost1streamF32x2(xw[p], rw0[p], rw1[p], rw2[p], rw3[p], post4.y, c0.y, c1.y, c2.y, c3.y);
        cx[p] = fmaRn(pre4.y, bf16x2Lo(nr[p]), cx[p]);
        cy[p] = fmaRn(pre4.y, bf16x2Hi(nr[p]), cy[p]);
    }
    stGlobalV4L2(ro_tok_addr + 1ULL * (kHidden * 2ULL) + (u64_t) col_bytes, nr[0], nr[1], nr[2], nr[3], pol_last);
#pragma unroll
    for (int p = 0; p < 4; ++p)
    {
        nr[p] = mhcPost1streamF32x2(xw[p], rw0[p], rw1[p], rw2[p], rw3[p], post4.z, c0.z, c1.z, c2.z, c3.z);
        cx[p] = fmaRn(pre4.z, bf16x2Lo(nr[p]), cx[p]);
        cy[p] = fmaRn(pre4.z, bf16x2Hi(nr[p]), cy[p]);
    }
    stGlobalV4L2(ro_tok_addr + 2ULL * (kHidden * 2ULL) + (u64_t) col_bytes, nr[0], nr[1], nr[2], nr[3], pol_last);
#pragma unroll
    for (int p = 0; p < 4; ++p)
    {
        nr[p] = mhcPost1streamF32x2(xw[p], rw0[p], rw1[p], rw2[p], rw3[p], post4.w, c0.w, c1.w, c2.w, c3.w);
        float ll = fmaRn(pre4.w, bf16x2Lo(nr[p]), cx[p]);
        float lh = fmaRn(pre4.w, bf16x2Hi(nr[p]), cy[p]);
        liw[p] = packBf16x2(ll, lh);
        float fl = bf16x2Lo(liw[p]), fh = bf16x2Hi(liw[p]);
        sum_sq = fmaRn(fl, fl, sum_sq);
        sum_sq = fmaRn(fh, fh, sum_sq);
    }
    stGlobalV4L2(ro_tok_addr + 3ULL * (kHidden * 2ULL) + (u64_t) col_bytes, nr[0], nr[1], nr[2], nr[3], pol_last);
    return sum_sq;
}

__device__ __forceinline__ u32_t bf16x2Absmax4(u32_t w0, u32_t w1, u32_t w2, u32_t w3)
{
    u32_t r;
    asm("{\n\t.reg .b32 a, t;\n\t"
        "abs.bf16x2 a, %1;\n\tabs.bf16x2 t, %2;\n\tmax.bf16x2 a, a, t;\n\t"
        "abs.bf16x2 t, %3;\n\tmax.bf16x2 a, a, t;\n\tabs.bf16x2 t, %4;\n\tmax.bf16x2 %0, a, t;\n\t}"
        : "=r"(r)
        : "r"(w0), "r"(w1), "r"(w2), "r"(w3));
    return r;
}

__device__ __forceinline__ void nvfp4Block8(
    u32_t amax, u32_t other, float gscale, u32_t ow0, u32_t ow1, u32_t ow2, u32_t ow3, u32_t& fp4_w, u32_t& sf_b)
{
    float v0 = bf16x2Lo(ow0), v1 = bf16x2Hi(ow0);
    float v2 = bf16x2Lo(ow1), v3 = bf16x2Hi(ow1);
    float v4 = bf16x2Lo(ow2), v5 = bf16x2Hi(ow2);
    float v6 = bf16x2Lo(ow3), v7 = bf16x2Hi(ow3);
    asm("{\n\t.reg .b32 a, m;\n\t.reg .b16 lo, hi, mh, e, sfh;\n\t"
        ".reg .f32 r6, vmax, sf, rg, os, zero, f0, f1, f2, f3, f4, f5, f6, f7;\n\t"
        ".reg .pred z;\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "max.bf16x2 a, %3, %2;\n\tmov.b32 {lo, hi}, a;\n\tmax.bf16 mh, lo, hi;\n\t"
        "cvt.u32.u16 m, mh;\n\tshl.b32 m, m, 16;\n\tmov.b32 vmax, m;\n\t"
        "rcp.approx.ftz.f32 r6, 0f40C00000;\n\tmul.rn.f32 sf, vmax, r6;\n\tmul.rn.f32 sf, %4, sf;\n\t"
        "mov.f32 zero, 0f00000000;\n\tcvt.rn.satfinite.e4m3x2.f32 e, zero, sf;\n\t"
        "cvt.u32.u16 %1, e;\n\tand.b32 %1, %1, 255;\n\t"
        "cvt.rn.f16x2.e4m3x2 a, e;\n\tmov.b32 {sfh, lo}, a;\n\tcvt.f32.f16 sf, sfh;\n\t"
        "rcp.approx.ftz.f32 rg, %4;\n\tmul.rn.f32 os, sf, rg;\n\trcp.approx.ftz.f32 os, os;\n\t"
        "setp.eq.f32 z, vmax, zero;\n\tselp.f32 os, zero, os, z;\n\t"
        "mul.rn.f32 f0, %5, os;\n\tmul.rn.f32 f1, %6, os;\n\t"
        "mul.rn.f32 f2, %7, os;\n\tmul.rn.f32 f3, %8, os;\n\t"
        "mul.rn.f32 f4, %9, os;\n\tmul.rn.f32 f5, %10, os;\n\t"
        "mul.rn.f32 f6, %11, os;\n\tmul.rn.f32 f7, %12, os;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, f1, f0;\n\tcvt.rn.satfinite.e2m1x2.f32 b1, f3, f2;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, f5, f4;\n\tcvt.rn.satfinite.e2m1x2.f32 b3, f7, f6;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t}"
        : "=r"(fp4_w), "=r"(sf_b)
        : "r"(amax), "r"(other), "f"(gscale), "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
}

__device__ __forceinline__ void clearMnnvlDirtyParallel(u64_t own, int dirty, i64_t buf_bytes, int dirty_stages,
    u32_t cb0, u32_t cb1, u32_t cb2, u32_t cb3, i64_t gtid, i64_t gstride)
{
    if (dirty_stages == 1)
    {
        u64_t const stage = own + (u64_t) dirty * (u64_t) buf_bytes;
        i64_t const clear_v4 = (i64_t) cb0 >> 4;
        for (i64_t c = gtid; c < clear_v4; c += gstride)
        {
            stgV4NaVal(stage + (u64_t) c * 16ULL, kNegZero);
        }
    }
    else
    {
        u32_t const cbs[4] = {cb0, cb1, cb2, cb3};
#pragma unroll
        for (int s = 0; s < 4; ++s)
        {
            if (s < dirty_stages)
            {
                i64_t const stage_bytes = buf_bytes / (i64_t) dirty_stages;
                u64_t const stage = own + (u64_t) ((i64_t) dirty * dirty_stages + s) * (u64_t) stage_bytes;
                i64_t const clear_vecs = (i64_t) cbs[s] >> 4;
                for (i64_t c = gtid; c < clear_vecs; c += gstride)
                {
                    stgV4NaVal(stage + (u64_t) c * 16ULL, kNegZero);
                }
            }
        }
    }
}

__device__ __forceinline__ void advanceMnnvlFlags(u64_t flags, int cur, int M, int nranks)
{
    u32_t const nxt_cur = (cur == 2) ? 0u : (u32_t) (cur + 1);
    stVolU32(flags + 4ULL, (u32_t) cur);
    stVolU32(flags + 12ULL, 1u);
    stVolU32(flags + 16ULL, (u32_t) (M * kHidden * nranks * 2));
    stVolU32(flags + 20ULL, 0u);
    stVolU32(flags + 24ULL, 0u);
    stVolU32(flags + 28ULL, 0u);
    stVolU32(flags + 32ULL, 0u);
    fenceAcqRelGpu();
    stVolU32(flags + 0ULL, nxt_cur);
}

template <bool Publish>
__global__ void __launch_bounds__(kBlockThreads, 2) __cluster_dims__(kClusterDim, 1, 1)
    dkgObarLamportKernel(u8_t const* __restrict__ gA, u8_t const* __restrict__ gB, u8_t const* __restrict__ gS,
        u8_t const* __restrict__ gRes, float const* __restrict__ gPost, float const* __restrict__ gComb,
        float const* __restrict__ gPre, u8_t const* __restrict__ gW, u8_t* __restrict__ gResOut,
        u8_t* __restrict__ gOut, u8_t* __restrict__ gQOut, u8_t* __restrict__ gSfOut,
        float const* __restrict__ gScalePtr, u64_t own_ptr, u64_t mcast_ptr, u64_t flags_ptr, float norm_eps, int rank)
{
    pdlWait();
    int const tid = threadIdx.x;
    int const bid = blockIdx.x + (Publish ? 0 : kObCtas);
    int const warp = tid >> 5;
    int const lane = tid & 31;

    // Padded row stride 20 (16B float4-aligned) eliminates 4-way SMEM bank conflicts.
    __shared__ __align__(16) float s_red[kMaxGroups * 2 * 8 * 20];
    __shared__ u64_t s_mbar;
    __shared__ float s_all_red[kClusterDim * kTokWarps];
    __shared__ u32_t s_cur;
    __shared__ u32_t s_buf_bytes;

    u32_t const mbar_addr = smemU32addr(&s_mbar);
    if (tid == 0 && bid >= kObCtas)
    {
        mbarInit(mbar_addr, 1u);
        fenceMbarInitCluster();
    }

    if constexpr (Publish)
    {
        int const n_groups = kMaxGroups;
        int const k_cols_cta = n_groups * 16;
        int const r = lane >> 2;
        int const q = lane & 3;
        int const group = warp >> 1;
        int const kw = warp & 1;
        int const k_warp0 = kw * 512;
        bool const ob_active = (group < n_groups);

        uint4 b0[8], b1[8];
        u32_t s0_pk[2] = {0u, 0u};
        u32_t s1_pk[2] = {0u, 0u};

        if (ob_active)
        {
            int const br0 = bid * k_cols_cta + group * 16 + r;
            int const br1 = br0 + 8;
            uint4 const sv0 = ldgV4Coh(gS + (i64_t) br0 * 32 + (kw << 4));
            uint4 const sv1 = ldgV4Coh(gS + (i64_t) br1 * 32 + (kw << 4));
            u32_t const perm = (q < 2) ? 0x6420u : 0x7531u;
            s0_pk[0] = __byte_perm(sv0.x, sv0.y, perm);
            s0_pk[1] = __byte_perm(sv0.z, sv0.w, perm);
            s1_pk[0] = __byte_perm(sv1.x, sv1.y, perm);
            s1_pk[1] = __byte_perm(sv1.z, sv1.w, perm);

            u64_t const wp = evictFirstPol();
            u8_t const* p0_base = gB + (i64_t) br0 * kExtent + k_warp0 + 16 * q;
            u8_t const* p1_base = gB + (i64_t) br1 * kExtent + k_warp0 + 16 * q;
#pragma unroll
            for (int c = 0; c < 8; ++c)
            {
                b0[c] = ldgV4NaL2256b(p0_base + c * 64, wp);
                b1[c] = ldgV4NaL2256b(p1_base + c * 64, wp);
            }
        }

        if (tid == 0)
        {
            s_cur = ldVolU32(flags_ptr + 0ULL);
            s_buf_bytes = ldVolU32(flags_ptr + 8ULL);
        }

        if (ob_active)
        {
            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
            for (int c = 0; c < 8; ++c)
            {
                int const k0 = k_warp0 + c * 64 + 16 * q;
                U32x8 al = {};
                if (r < kRows)
                {
                    al = ldgV8Coh(gA + ((i64_t) r * kExtent + k0) * 2LL);
                }
                u32_t const s2_0 = unpackUe8m0S2(s0_pk[c >> 2], c & 3);
                u32_t const s2_1 = unpackUe8m0S2(s1_pk[c >> 2], c & 3);
                u32_t const raw0[4] = {b0[c].x, b0[c].y, b0[c].z, b0[c].w};
                u32_t const raw1[4] = {b1[c].x, b1[c].y, b1[c].z, b1[c].w};
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    u32_t p00, p01, p10, p11;
                    fp8x4ToBf16x4S2(raw0[j], s2_0, p00, p01);
                    fp8x4ToBf16x4S2(raw1[j], s2_1, p10, p11);
                    mmaM16n8k16Bf16(acc0, acc1, acc2, acc3, p00, p10, p01, p11, al.w[2 * j], al.w[2 * j + 1]);
                }
            }
            int const gbase = (group * 2 + kw) * 8;
            s_red[(gbase + 2 * q) * 20 + r] = acc0;
            s_red[(gbase + 2 * q + 1) * 20 + r] = acc1;
            s_red[(gbase + 2 * q) * 20 + r + 8] = acc2;
            s_red[(gbase + 2 * q + 1) * 20 + r + 8] = acc3;
        }
        __syncthreads();

        int const cur = (int) s_cur;
        i64_t const buf_bytes = (i64_t) s_buf_bytes;
        u64_t const mc_slot = mcast_ptr + (u64_t) cur * (u64_t) buf_bytes;
        i64_t const rank_vec_off = (i64_t) rank * ((i64_t) kRows * kVecs);

        int const k_tiles_cta = n_groups * 2;
        int const tot_vecs = kRows * k_tiles_cta;
        if (tid < tot_vecs)
        {
            int const lr = tid / k_tiles_cta;
            int const nt_c = tid % k_tiles_cta;
            int const g = nt_c >> 1;
            int const c_off = (nt_c & 1) * 8;
            int const vcol = bid * k_tiles_cta + nt_c;
            int const i0 = ((g * 2 + 0) * 8 + lr) * 20 + c_off;
            int const i1 = ((g * 2 + 1) * 8 + lr) * 20 + c_off;
            float4 const a0 = *reinterpret_cast<float4 const*>(&s_red[i0 + 0]);
            float4 const b0_ = *reinterpret_cast<float4 const*>(&s_red[i1 + 0]);
            float4 const a1 = *reinterpret_cast<float4 const*>(&s_red[i0 + 4]);
            float4 const b1_ = *reinterpret_cast<float4 const*>(&s_red[i1 + 4]);
            u32_t const pw0 = negZeroToZeroBf16x2(packBf16x2(addRn(a0.x, b0_.x), addRn(a0.y, b0_.y)));
            u32_t const pw1 = negZeroToZeroBf16x2(packBf16x2(addRn(a0.z, b0_.z), addRn(a0.w, b0_.w)));
            u32_t const pw2 = negZeroToZeroBf16x2(packBf16x2(addRn(a1.x, b1_.x), addRn(a1.y, b1_.y)));
            u32_t const pw3 = negZeroToZeroBf16x2(packBf16x2(addRn(a1.z, b1_.z), addRn(a1.w, b1_.w)));
            u64_t const bo = (u64_t) (rank_vec_off + (i64_t) lr * kVecs + (i64_t) vcol) * 16ULL;
            multimemStV4(mc_slot + bo, pw0, pw1, pw2, pw3);
        }
        if (tid == 0)
        {
            u32_t const prior = atomAcqRelGpuAddU32(flags_ptr + 32ULL, 1u);
            if (prior == (u32_t) (kTotalCtas - 1))
            {
                advanceMnnvlFlags(flags_ptr, cur, kRows, kRanks);
            }
        }
        pdlLaunch();
        return;
    }

    // ---- Token AR / mHC Role (bid >= kObCtas) ----
    clusterArriveWait();
    if (tid >= kTokThreads)
    {
        pdlLaunch();
        return;
    }

    int const tb = bid - kObCtas;
    int const tok = tb / kClusterDim;
    int const me = tb % kClusterDim;
    int const vi = me * kTokThreads + tid;
    i64_t const col_bytes = (i64_t) vi * 16LL;
    i64_t const tok_h_bytes = (i64_t) tok * (kHidden * 2LL);
    u64_t const res_tok_addr = (u64_t) gRes + (u64_t) tok_h_bytes * 4ULL;
    u64_t const ro_tok_addr = (u64_t) gResOut + (u64_t) tok_h_bytes * 4ULL;

    uint4 const w_bf = ldgV4Coh(gW + col_bytes);
    float const gscale = ldgF32Coh(gScalePtr);

    // Zero-barrier direct flag read (including dirty clear byte counts before bar_arrive_1 so
    // advance_mnnvl_flags cannot race with clear_mnnvl_dirty_parallel across varying M / stages).
    int const cur = (int) ldVolU32(flags_ptr + 0ULL);
    int const dirty = (int) ldVolU32(flags_ptr + 4ULL);
    i64_t const buf_bytes = (i64_t) ldVolU32(flags_ptr + 8ULL);
    int const dirty_stages = (int) ldVolU32(flags_ptr + 12ULL);
    u32_t const cb0 = ldVolU32(flags_ptr + 16ULL);
    u32_t const cb1 = (dirty_stages > 1) ? ldVolU32(flags_ptr + 20ULL) : 0u;
    u32_t const cb2 = (dirty_stages > 2) ? ldVolU32(flags_ptr + 24ULL) : 0u;
    u32_t const cb3 = (dirty_stages > 3) ? ldVolU32(flags_ptr + 28ULL) : 0u;

    if (tid >= 32)
        barArrive1(kTokThreads);
    pdlLaunch();

    // Post-PDL coherent loads of mutable Res + mHC coefs (100% hidden inside NVLink RTT).
    uint4 const r0 = ldgV4Coh((void const*) (res_tok_addr + 0ULL * (kHidden * 2ULL) + (u64_t) col_bytes));
    uint4 const r1 = ldgV4Coh((void const*) (res_tok_addr + 1ULL * (kHidden * 2ULL) + (u64_t) col_bytes));
    uint4 const r2 = ldgV4Coh((void const*) (res_tok_addr + 2ULL * (kHidden * 2ULL) + (u64_t) col_bytes));
    uint4 const r3 = ldgV4Coh((void const*) (res_tok_addr + 3ULL * (kHidden * 2ULL) + (u64_t) col_bytes));
    float4 const pre4 = ldgF4Coh(gPre + (i64_t) tok * 4LL);
    float4 const post4 = ldgF4Coh(gPost + (i64_t) tok * 4LL);
    float4 const c0 = ldgF4Coh(gComb + (i64_t) tok * 16LL + 0);
    float4 const c1 = ldgF4Coh(gComb + (i64_t) tok * 16LL + 4);
    float4 const c2 = ldgF4Coh(gComb + (i64_t) tok * 16LL + 8);
    float4 const c3 = ldgF4Coh(gComb + (i64_t) tok * 16LL + 12);

    i64_t const tot_vecs = (i64_t) kRows * kVecs;
    i64_t const idx_vec = (i64_t) tok * kVecs + (i64_t) vi;
    clearMnnvlDirtyParallel(own_ptr, dirty, buf_bytes, dirty_stages, cb0, cb1, cb2, cb3, idx_vec, tot_vecs);

    if (tid < 32)
    {
        barSync1(kTokThreads);
        if (tid == 0)
        {
            u32_t const prior = atomAcqRelGpuAddU32(flags_ptr + 32ULL, 1u);
            if (prior == (u32_t) (kTotalCtas - 1))
            {
                advanceMnnvlFlags(flags_ptr, cur, kRows, kRanks);
            }
        }
    }

    i64_t const rank_stride = (i64_t) kRows * (kHidden * 2LL);
    u64_t const cur_base = own_ptr + (u64_t) cur * (u64_t) buf_bytes + (u64_t) tok_h_bytes + (u64_t) col_bytes;
    u32_t xw[4];
    lamportPollV4(cur_base, rank_stride, xw);

    u32_t liw[4];
    float sum_sq = mhcPostCollapseV128(ro_tok_addr, col_bytes, xw, r0, r1, r2, r3, pre4, post4, c0, c1, c2, c3, liw);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);

    if (tid == 0)
        mbarExpectTx(mbar_addr, 4u * kClusterDim * kTokWarps);
    if (lane == 0)
    {
        u32_t const dst_slot = smemU32addr(&s_all_red[me * kTokWarps + warp]);
#pragma unroll
        for (int p = 0; p < kClusterDim; ++p)
        {
            stAsyncDsmemF32(dst_slot, mbar_addr, (u32_t) p, sum_sq);
        }
    }
    mbarWaitPhase0(mbar_addr);

    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < kClusterDim * kTokWarps; ++i)
        total += s_all_red[i];
    float const rstd = rsqrtCute(__fdiv_rn(total, (float) kHidden) + norm_eps);
    u32_t const ww[4] = {w_bf.x, w_bf.y, w_bf.z, w_bf.w};
    u32_t ow[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
    {
        ow[p] = packBf16x2(mulRn(mulRn(bf16x2Lo(liw[p]), rstd), bf16x2Lo(ww[p])),
            mulRn(mulRn(bf16x2Hi(liw[p]), rstd), bf16x2Hi(ww[p])));
    }
    stGlobalV4((u64_t) gOut + (u64_t) tok_h_bytes + (u64_t) col_bytes, ow[0], ow[1], ow[2], ow[3]);

    u32_t const amax = bf16x2Absmax4(ow[0], ow[1], ow[2], ow[3]);
    u32_t const other = __shfl_xor_sync(0xFFFFFFFFu, amax, 1);
    u32_t fp4_w = 0u, sf_b = 0u;
    nvfp4Block8(amax, other, gscale, ow[0], ow[1], ow[2], ow[3], fp4_w, sf_b);
    reinterpret_cast<u32_t*>(gQOut + (i64_t) tok * (kHidden / 2))[vi] = fp4_w;
    if ((vi & 1) == 0)
    {
        gSfOut[(i64_t) tok * (kHidden / 16) + (vi >> 1)] = (u8_t) sf_b;
    }
}
} // namespace
#endif

void launchDkgObarSm103(uint8_t const* latent, uint8_t const* weight, uint8_t const* scales, uint8_t const* residual,
    float const* post, float const* comb, float const* pre, uint8_t const* norm, uint8_t* residualOut, uint8_t* out,
    uint8_t* quant, uint8_t* sf, float const* globalScale, float* local, float* multicast, uint32_t* flags, float eps,
    int rank, cudaStream_t stream)
{
#if defined(PLACEHOLDER_KERNELS)
    TLLM_THROW("DKG O-B requires an SM103 build");
#else
    // Complete all local publishers before polling. Independent clusters in one grid
    // have no scheduling order, so polling CTAs could starve their own publishers.
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    auto const* pdl = std::getenv("TRTLLM_ENABLE_PDL");
    attr.val.programmaticStreamSerializationAllowed = !(pdl && pdl[0] == '0' && pdl[1] == '\0');
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kObCtas);
    config.blockDim = dim3(kBlockThreads);
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, dkgObarLamportKernel<true>, latent, weight, scales, residual, post,
        comb, pre, norm, residualOut, out, quant, sf, globalScale, reinterpret_cast<u64_t>(local),
        reinterpret_cast<u64_t>(multicast), reinterpret_cast<u64_t>(flags), eps, rank));
    config.gridDim = dim3(kTotalCtas - kObCtas);
    config.numAttrs = 0;
    config.attrs = nullptr;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, dkgObarLamportKernel<false>, latent, weight, scales, residual, post,
        comb, pre, norm, residualOut, out, quant, sf, globalScale, reinterpret_cast<u64_t>(local),
        reinterpret_cast<u64_t>(multicast), reinterpret_cast<u64_t>(flags), eps, rank));
#endif
}
} // namespace kernels::mhc::sm103

TRTLLM_NAMESPACE_END
