/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * dep_mk_join2: the decode gated residual join with the fused next Gemma prenorm
 * (``_gated_residual_after_rmsnorm_kernel`` with FUSE_NEXT_NORM, BLOCK_H 8192, 16 warps), written as a latency kernel.
 * Compiled after ``join_row.cuh``, whose ``depjoin`` helpers it uses.
 *
 * Values: thread T (0..511) of the row's CTA IS the Triton program's thread T. It owns columns [8T, 8T + 8) and
 * [4096 + 8T, 4096 + 8T + 8), keeps Triton's in-thread fma / mul tree, warp w reduces with the xor-16..1 butterfly
 * and the 16 warp sums are combined in the cross-warp tree of ``depjoin::rowSum``. Every element operation is the one
 * ``depjoin::joinRow`` replays (bitwise vs the Triton kernel). So the outputs are the Triton
 * kernel's bits by construction; ``join2.prove`` checks it at install.
 *
 * Time (what differs from the Triton program and from ``depjoin::joinRow``):
 *  - The four parameter vectors (gain, alpha, beta, next weight: 96 KB of the row's 160 KB of reads) are constant
 *    during a forward, so with DEP_MK_J2_PREWAIT they are requested before ``griddepcontrol.wait``, under the
 *    predecessor's tail when this kernel is launched with programmatic dependent launch.
 *  - The branch row and the old residual row are both requested right after the wait, so the row costs one memory
 *    round trip instead of three (branch -> reduce -> residual / alpha / beta -> reduce -> next weight).
 *  - DEP_MK_J2_LEAN 0 holds every operand in registers (about 96 registers: one CTA per SM, so rows above the SM
 *    count run in a second wave). DEP_MK_J2_LEAN 1 requests the parameter and residual lines into L1
 *    (``prefetch.global.L1``), loads them where they are used, and keeps the gained branch and the next input as
 *    packed BF16 (exact: both are BF16-rounded values), to fit 64 registers and two CTAs per SM.
 *  - DEP_MK_J2_TRIGGER 1 issues ``griddepcontrol.launch_dependents`` right after the wait (the dependent reads this
 *    kernel's outputs only after its own wait, which waits for this grid to complete); 0 issues it after the stores.
 *
 * Reads after the wait only: branch, residual (both written by earlier kernels of the step). Writes: the FP32 updated
 * residual (out of place), the next input (BF16), and with DEP_MK_J2_FEED the next input widened to FP32 (``feed``,
 * the post-attention join of ``dep_router_feed``). One CTA of 512 threads per row.
 */

#ifndef DEP_MK_J2_LEAN
#define DEP_MK_J2_LEAN 1
#endif
#ifndef DEP_MK_J2_PREWAIT
#define DEP_MK_J2_PREWAIT 1
#endif
#ifndef DEP_MK_J2_TRIGGER
#define DEP_MK_J2_TRIGGER 1
#endif
#ifndef DEP_MK_J2_FEED
#define DEP_MK_J2_FEED 0
#endif

namespace depjoin2
{
using depjoin::bf2f;
using depjoin::divFull;
using depjoin::f2bf;
using depjoin::rbf;
using depjoin::rsqrtFtz;
using depjoin::threadSumFma;
using depjoin::threadSumMul;
using depjoin::u32;
using depjoin::unpack8;
using depjoin::warpButterfly;

__device__ __forceinline__ uint4 ldcg16(void const* p)
{
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ float4 ldcg16f(void const* p)
{
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void prefetchL1(void const* p)
{
    asm volatile("prefetch.global.L1 [%0];" ::"l"(p));
}

__device__ __forceinline__ void ld8fv(float const* p, float* v)
{
    float4 const a = *reinterpret_cast<float4 const*>(p);
    float4 const b = *reinterpret_cast<float4 const*>(p + 4);
    v[0] = a.x;
    v[1] = a.y;
    v[2] = a.z;
    v[3] = a.w;
    v[4] = b.x;
    v[5] = b.y;
    v[6] = b.z;
    v[7] = b.w;
}

__device__ __forceinline__ void ldcg8fv(float const* p, float* v)
{
    float4 const a = ldcg16f(p);
    float4 const b = ldcg16f(p + 4);
    v[0] = a.x;
    v[1] = a.y;
    v[2] = a.z;
    v[3] = a.w;
    v[4] = b.x;
    v[5] = b.y;
    v[6] = b.z;
    v[7] = b.w;
}

// v holds BF16-rounded values, so the top half of each word is the value: packing is exact.
__device__ __forceinline__ uint4 packExact8(float const* v)
{
    return make_uint4((__float_as_uint(v[0]) >> 16) | (__float_as_uint(v[1]) & 0xffff0000u),
        (__float_as_uint(v[2]) >> 16) | (__float_as_uint(v[3]) & 0xffff0000u),
        (__float_as_uint(v[4]) >> 16) | (__float_as_uint(v[5]) & 0xffff0000u),
        (__float_as_uint(v[6]) >> 16) | (__float_as_uint(v[7]) & 0xffff0000u));
}

// The row total of one partial per thread over the CTA's 512 threads (Triton's tree, as depjoin::rowSum).
__device__ __forceinline__ float rowSum512(float s, float* wsum)
{
    int const w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float const v = warpButterfly(s);
    if (lane == 0)
    {
        wsum[w] = v;
    }
    __syncthreads();
    float W[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        W[i] = wsum[i];
    }
    float const a0 = __fadd_rn(__fadd_rn(W[0], W[8]), __fadd_rn(W[4], W[12]));
    float const a2 = __fadd_rn(__fadd_rn(W[2], W[10]), __fadd_rn(W[6], W[14]));
    float const a1 = __fadd_rn(__fadd_rn(W[1], W[9]), __fadd_rn(W[5], W[13]));
    float const a3 = __fadd_rn(__fadd_rn(W[3], W[11]), __fadd_rn(W[7], W[15]));
    return __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3));
}

// The next prenorm's output of 8 columns: packed BF16, and its FP32 widening in ``widened``.
__device__ __forceinline__ uint4 nextOut8(float inv2, float const* n, float const* w, float* widened)
{
    u32 p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        u32 const lo = f2bf(__fmul_rn(__fmul_rn(inv2, n[2 * k]), __fadd_rn(w[2 * k], 1.0f)));
        u32 const hi = f2bf(__fmul_rn(__fmul_rn(inv2, n[2 * k + 1]), __fadd_rn(w[2 * k + 1], 1.0f)));
        p[k] = lo | (hi << 16);
        widened[2 * k] = bf2f(lo);
        widened[2 * k + 1] = bf2f(hi);
    }
    return make_uint4(p[0], p[1], p[2], p[3]);
}

} // namespace depjoin2

extern "C" __global__ void __launch_bounds__(512, DEP_MK_J2_LEAN ? 2 : 1) dep_mk_join2(float* out,
    float const* residual, unsigned short const* branch, unsigned short const* gain, float const* alpha,
    float const* beta, float eps, unsigned short* nextOut, unsigned short const* nextW, float nextEps, float* feed)
{
    using namespace depjoin2;
    // Two buffers: the second reduction writes the other one, so the reductions need no barrier between them.
    __shared__ float wsum[2][16];
    int const T = threadIdx.x;
    long long const row = blockIdx.x;
    int const c[2] = {8 * T, 4096 + 8 * T};
    unsigned short const* br = branch + row * 8192;
    float const* rs = residual + row * 8192;
    float* o = out + row * 8192;
    unsigned short* nx = nextOut + row * 8192;

#if DEP_MK_J2_LEAN
    // Each 8-column vector a thread reads lies in one 128-byte line: one request per line and vector.
#if DEP_MK_J2_PREWAIT
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
#if DEP_MK_JOIN_HAS_GAIN
        prefetchL1(gain + c[h]);
#endif
        prefetchL1(alpha + c[h]);
        prefetchL1(beta + c[h]);
        prefetchL1(nextW + c[h]);
    }
#endif
    asm volatile("griddepcontrol.wait;" ::: "memory");
#if DEP_MK_J2_TRIGGER
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    prefetchL1(rs + c[0]);
    prefetchL1(rs + c[1]);
    uint4 xq[2] = {ldcg16(br + c[0]), ldcg16(br + c[1])};
    float x[8], y[8];
    unpack8(xq[0], x);
    unpack8(xq[1], y);
#if DEP_MK_JOIN_HAS_GAIN
    {
        float g0[8], g1[8];
        unpack8(depjoin::ld16(gain + c[0]), g0);
        unpack8(depjoin::ld16(gain + c[1]), g1);
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            x[k] = rbf(__fmul_rn(x[k], g0[k]));
            y[k] = rbf(__fmul_rn(y[k], g1[k]));
        }
        xq[0] = packExact8(x);
        xq[1] = packExact8(y);
    }
#endif
    float const inv = rsqrtFtz(__fadd_rn(divFull(rowSum512(threadSumFma(x, y), wsum[0]), 8192.0f), eps));
    float n[2][8];
#if !DEP_MK_JOIN_NORM_FP32
    uint4 nq[2];
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
        float v[8], r[8], al[8], be[8], u[8];
        unpack8(xq[h], v);
        ld8fv(rs + c[h], r);
        ld8fv(alpha + c[h], al);
        ld8fv(beta + c[h], be);
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            u[k] = __fmaf_rn(r[k], al[k], __fmul_rn(rbf(__fmul_rn(inv, v[k])), be[k]));
#if DEP_MK_JOIN_NORM_FP32
            n[h][k] = u[k];
#else
            n[h][k] = rbf(u[k]);
#endif
        }
        depjoin::st8f(o + c[h], u);
#if !DEP_MK_JOIN_NORM_FP32
        nq[h] = packExact8(n[h]);
#endif
    }
#if DEP_MK_JOIN_NORM_FP32
    float const s2 = threadSumMul(n[0], n[1]);
#else
    float const s2 = threadSumFma(n[0], n[1]);
#endif
    float const inv2 = rsqrtFtz(__fadd_rn(divFull(rowSum512(s2, wsum[1]), 8192.0f), nextEps));
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
        float m[8], w[8], f[8];
#if DEP_MK_JOIN_NORM_FP32
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            m[k] = n[h][k];
        }
#else
        unpack8(nq[h], m);
#endif
        unpack8(depjoin::ld16(nextW + c[h]), w);
        *reinterpret_cast<uint4*>(nx + c[h]) = nextOut8(inv2, m, w, f);
#if DEP_MK_J2_FEED
        depjoin::st8f(feed + row * 8192 + c[h], f);
#endif
    }
#else
    // Every operand in registers.
    float g[2][8], w[2][8], al[2][8], be[2][8];
#if DEP_MK_J2_PREWAIT
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
#if DEP_MK_JOIN_HAS_GAIN
        unpack8(depjoin::ld16(gain + c[h]), g[h]);
#endif
        unpack8(depjoin::ld16(nextW + c[h]), w[h]);
        ld8fv(alpha + c[h], al[h]);
        ld8fv(beta + c[h], be[h]);
    }
#endif
    asm volatile("griddepcontrol.wait;" ::: "memory");
#if DEP_MK_J2_TRIGGER
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    uint4 const q0 = ldcg16(br + c[0]), q1 = ldcg16(br + c[1]);
    float r[2][8];
    ldcg8fv(rs + c[0], r[0]);
    ldcg8fv(rs + c[1], r[1]);
#if !DEP_MK_J2_PREWAIT
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
#if DEP_MK_JOIN_HAS_GAIN
        unpack8(depjoin::ld16(gain + c[h]), g[h]);
#endif
        unpack8(depjoin::ld16(nextW + c[h]), w[h]);
        ld8fv(alpha + c[h], al[h]);
        ld8fv(beta + c[h], be[h]);
    }
#endif
    float x[2][8];
    unpack8(q0, x[0]);
    unpack8(q1, x[1]);
#if DEP_MK_JOIN_HAS_GAIN
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            x[h][k] = rbf(__fmul_rn(x[h][k], g[h][k]));
        }
    }
#endif
    float const inv = rsqrtFtz(__fadd_rn(divFull(rowSum512(threadSumFma(x[0], x[1]), wsum[0]), 8192.0f), eps));
    float n[2][8];
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
        float u[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            u[k] = __fmaf_rn(r[h][k], al[h][k], __fmul_rn(rbf(__fmul_rn(inv, x[h][k])), be[h][k]));
#if DEP_MK_JOIN_NORM_FP32
            n[h][k] = u[k];
#else
            n[h][k] = rbf(u[k]);
#endif
        }
        depjoin::st8f(o + c[h], u);
    }
#if DEP_MK_JOIN_NORM_FP32
    float const s2 = threadSumMul(n[0], n[1]);
#else
    float const s2 = threadSumFma(n[0], n[1]);
#endif
    float const inv2 = rsqrtFtz(__fadd_rn(divFull(rowSum512(s2, wsum[1]), 8192.0f), nextEps));
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
        float f[8];
        *reinterpret_cast<uint4*>(nx + c[h]) = nextOut8(inv2, n[h], w[h], f);
#if DEP_MK_J2_FEED
        depjoin::st8f(feed + row * 8192 + c[h], f);
#endif
    }
#endif
#if !DEP_MK_J2_TRIGGER
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
