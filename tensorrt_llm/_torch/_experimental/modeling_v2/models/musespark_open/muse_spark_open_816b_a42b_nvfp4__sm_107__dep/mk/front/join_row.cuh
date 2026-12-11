/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * dep_mk_front join row: the FFN-side gated residual join with the next pre-QKV norm for ONE row of 8192, computed by
 * 128 threads with exactly the operations, in exactly the order, of the 512-thread Triton program
 * (``_gated_residual_after_rmsnorm_kernel``, BLOCK_H 8192, 16 warps) as the TEP ``multi_request_ffn_join`` kernel
 * reproduces it:
 *   virtual thread T (0..511) owns columns [8T, 8T + 8) and [4096 + 8T, 4096 + 8T + 8); its in-thread partial is the
 *   fma tree of ``thread_sum_fma`` (or the mul / add tree of ``thread_sum_mul`` for the FP32-residual next variance);
 *   virtual warp V (0..15) = virtual threads 32 V .. 32 V + 31 reduces with the xor-16..1 butterfly; the 16 warp sums
 *   are combined in the tree of Triton's cross-warp xor-8..1 butterfly.
 * Physical thread t (0..127) runs virtual threads T = t + 128 j, j = 0..3, so its lane is T's lane and physical warp w
 * holds virtual warps w, w + 4, w + 8, w + 12: the butterflies are the same shuffles on the same values.
 *
 * Ownership: one call writes the row's FP32 updated residual, its BF16 next input and (optionally) the DFlash capture;
 * it reads the old residual, the branch row and the four parameter vectors. ``wsum`` is 32 floats of shared memory
 * private to the calling 128 threads, which synchronize with named barrier ``barId`` (128 threads).
 */

#ifndef DEP_MK_JOIN_HAS_GAIN
#define DEP_MK_JOIN_HAS_GAIN 1
#endif
#ifndef DEP_MK_JOIN_NORM_FP32
#define DEP_MK_JOIN_NORM_FP32 0
#endif

namespace depjoin
{
typedef unsigned short u16;
typedef unsigned int u32;

__device__ __forceinline__ float bf2f(u32 h)
{
    return __uint_as_float(h << 16);
}

__device__ __forceinline__ u32 f2bf(float f)
{
    unsigned short r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}

__device__ __forceinline__ float rbf(float f)
{
    return bf2f(f2bf(f));
}

__device__ __forceinline__ float divFull(float a, float b)
{
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float rsqrtFtz(float a)
{
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ void unpack8(uint4 q, float* v)
{
    v[0] = bf2f(q.x & 0xffffu);
    v[1] = bf2f(q.x >> 16);
    v[2] = bf2f(q.y & 0xffffu);
    v[3] = bf2f(q.y >> 16);
    v[4] = bf2f(q.z & 0xffffu);
    v[5] = bf2f(q.z >> 16);
    v[6] = bf2f(q.w & 0xffffu);
    v[7] = bf2f(q.w >> 16);
}

__device__ __forceinline__ uint4 pack8(float const* v)
{
    return make_uint4(f2bf(v[0]) | (f2bf(v[1]) << 16), f2bf(v[2]) | (f2bf(v[3]) << 16), f2bf(v[4]) | (f2bf(v[5]) << 16),
        f2bf(v[6]) | (f2bf(v[7]) << 16));
}

__device__ __forceinline__ uint4 ld16(void const* p)
{
    return *reinterpret_cast<uint4 const*>(p);
}

// L2-coherent load (the branch row may have been written by another SM of the same grid).
__device__ __forceinline__ uint4 ld16cg(void const* p)
{
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void ld8f(float const* p, float* v)
{
    *reinterpret_cast<float4*>(v) = *reinterpret_cast<float4 const*>(p);
    *reinterpret_cast<float4*>(v + 4) = *reinterpret_cast<float4 const*>(p + 4);
}

__device__ __forceinline__ void st8f(float* p, float const* v)
{
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

// Triton's in-thread order (fma tree): the first variance, and the BF16-first next variance.
__device__ __forceinline__ float threadSumFma(float const* x, float const* y)
{
    float const ax = __fmaf_rn(x[0], x[0], __fmul_rn(x[2], x[2])), ay = __fmaf_rn(x[1], x[1], __fmul_rn(x[3], x[3]));
    float const bx = __fmaf_rn(x[4], x[4], __fmul_rn(x[6], x[6])), by = __fmaf_rn(x[5], x[5], __fmul_rn(x[7], x[7]));
    float const cx = __fmaf_rn(y[0], y[0], __fmul_rn(y[2], y[2])), cy = __fmaf_rn(y[1], y[1], __fmul_rn(y[3], y[3]));
    float const dx = __fmaf_rn(y[4], y[4], __fmul_rn(y[6], y[6])), dy = __fmaf_rn(y[5], y[5], __fmul_rn(y[7], y[7]));
    return __fadd_rn(__fadd_rn(__fadd_rn(ax, bx), __fadd_rn(cx, dx)), __fadd_rn(__fadd_rn(ay, by), __fadd_rn(cy, dy)));
}

// The FP32-residual next variance: squares then an add tree, no fma.
__device__ __forceinline__ float threadSumMul(float const* x, float const* y)
{
    float q[16];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        q[i] = __fmul_rn(x[i], x[i]);
        q[8 + i] = __fmul_rn(y[i], y[i]);
    }
    float const ax = __fadd_rn(q[0], q[2]), ay = __fadd_rn(q[1], q[3]), bx = __fadd_rn(q[4], q[6]),
                by = __fadd_rn(q[5], q[7]);
    float const cx = __fadd_rn(q[8], q[10]), cy = __fadd_rn(q[9], q[11]), dx = __fadd_rn(q[12], q[14]),
                dy = __fadd_rn(q[13], q[15]);
    return __fadd_rn(__fadd_rn(__fadd_rn(ax, bx), __fadd_rn(cx, dx)), __fadd_rn(__fadd_rn(ay, by), __fadd_rn(cy, dy)));
}

__device__ __forceinline__ float warpButterfly(float s)
{
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
    {
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, off));
    }
    return s;
}

__device__ __forceinline__ void namedBar(int id)
{
    asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory");
}

// The row total of the four virtual partials s[j] (virtual thread t + 128 j) of the 128 calling threads.
__device__ __forceinline__ float rowSum(float const (&s)[4], float* wsum, int barId)
{
    int const t = threadIdx.x & 127;
    int const w = t >> 5, lane = t & 31;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        v[j] = warpButterfly(s[j]);
    }
    if (lane == 0)
    {
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            wsum[w + 4 * j] = v[j]; // virtual warp w + 4 j
        }
    }
    namedBar(barId);
    float W[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        W[i] = wsum[i];
    }
    namedBar(barId); // wsum is reused by the next reduction
    float const a0 = __fadd_rn(__fadd_rn(W[0], W[8]), __fadd_rn(W[4], W[12]));
    float const a2 = __fadd_rn(__fadd_rn(W[2], W[10]), __fadd_rn(W[6], W[14]));
    float const a1 = __fadd_rn(__fadd_rn(W[1], W[9]), __fadd_rn(W[5], W[13]));
    float const a3 = __fadd_rn(__fadd_rn(W[3], W[11]), __fadd_rn(W[7], W[15]));
    return __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3));
}

// One row's join. ``branch`` / ``residual`` / outputs point at the row's first element.
__device__ __forceinline__ void joinRow(float* out, float const* residual, u16 const* branch, u16 const* gain,
    float const* alpha, float const* beta, float eps, u16* nextOut, u16 const* nextW, float nextEps, u16* capture,
    float* wsum, int barId)
{
    int const t = threadIdx.x & 127;
    float x[4][8], y[4][8];
    float s[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        int const T = t + 128 * j;
        int const c0 = 8 * T, c1 = 4096 + 8 * T;
        unpack8(ld16cg(branch + c0), x[j]);
        unpack8(ld16cg(branch + c1), y[j]);
#if DEP_MK_JOIN_HAS_GAIN
        float g0[8], g1[8];
        unpack8(ld16(gain + c0), g0);
        unpack8(ld16(gain + c1), g1);
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            x[j][k] = rbf(__fmul_rn(x[j][k], g0[k]));
            y[j][k] = rbf(__fmul_rn(y[j][k], g1[k]));
        }
#endif
        s[j] = threadSumFma(x[j], y[j]);
    }
    float const inv = rsqrtFtz(__fadd_rn(divFull(rowSum(s, wsum, barId), 8192.0f), eps));
    float n0[4][8], n1[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        int const T = t + 128 * j;
        int const c0 = 8 * T, c1 = 4096 + 8 * T;
        float r0[8], r1[8], a0[8], a1[8], b0[8], b1[8], u0[8], u1[8];
        ld8f(residual + c0, r0);
        ld8f(residual + c1, r1);
        ld8f(alpha + c0, a0);
        ld8f(alpha + c1, a1);
        ld8f(beta + c0, b0);
        ld8f(beta + c1, b1);
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            u0[k] = __fmaf_rn(r0[k], a0[k], __fmul_rn(rbf(__fmul_rn(inv, x[j][k])), b0[k]));
            u1[k] = __fmaf_rn(r1[k], a1[k], __fmul_rn(rbf(__fmul_rn(inv, y[j][k])), b1[k]));
#if DEP_MK_JOIN_NORM_FP32
            n0[j][k] = u0[k];
            n1[j][k] = u1[k];
#else
            n0[j][k] = rbf(u0[k]);
            n1[j][k] = rbf(u1[k]);
#endif
        }
        st8f(out + c0, u0);
        st8f(out + c1, u1);
        if (capture != nullptr)
        {
            *reinterpret_cast<uint4*>(capture + c0) = pack8(u0);
            *reinterpret_cast<uint4*>(capture + c1) = pack8(u1);
        }
#if DEP_MK_JOIN_NORM_FP32
        s[j] = threadSumMul(n0[j], n1[j]);
#else
        s[j] = threadSumFma(n0[j], n1[j]);
#endif
    }
    float const inv2 = rsqrtFtz(__fadd_rn(divFull(rowSum(s, wsum, barId), 8192.0f), nextEps));
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        int const T = t + 128 * j;
        int const c0 = 8 * T, c1 = 4096 + 8 * T;
        float w0[8], w1[8];
        unpack8(ld16(nextW + c0), w0);
        unpack8(ld16(nextW + c1), w1);
        u32 p0[4], p1[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            p0[k] = f2bf(__fmul_rn(__fmul_rn(inv2, n0[j][2 * k]), __fadd_rn(w0[2 * k], 1.0f)))
                | (f2bf(__fmul_rn(__fmul_rn(inv2, n0[j][2 * k + 1]), __fadd_rn(w0[2 * k + 1], 1.0f))) << 16);
            p1[k] = f2bf(__fmul_rn(__fmul_rn(inv2, n1[j][2 * k]), __fadd_rn(w1[2 * k], 1.0f)))
                | (f2bf(__fmul_rn(__fmul_rn(inv2, n1[j][2 * k + 1]), __fadd_rn(w1[2 * k + 1], 1.0f))) << 16);
        }
        *reinterpret_cast<uint4*>(nextOut + c0) = make_uint4(p0[0], p0[1], p0[2], p0[3]);
        *reinterpret_cast<uint4*>(nextOut + c1) = make_uint4(p1[0], p1[1], p1[2], p1[3]);
    }
}

} // namespace depjoin

// Standalone launch for the parity test: one CTA of 128 threads per row.
extern "C" __global__ void __launch_bounds__(128)
    dep_mk_join_rows(float* out, float const* residual, unsigned short const* branch, unsigned short const* gain,
        float const* alpha, float const* beta, float eps, unsigned short* nextOut, unsigned short const* nextW,
        float nextEps, unsigned short* capture, long long captureStride)
{
    __shared__ float wsum[16];
    long long const row = blockIdx.x;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    depjoin::joinRow(out + row * 8192, residual + row * 8192, branch + row * 8192, gain, alpha, beta, eps,
        nextOut + row * 8192, nextW, nextEps, capture != nullptr ? capture + row * captureStride : nullptr, wsum, 1);
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
