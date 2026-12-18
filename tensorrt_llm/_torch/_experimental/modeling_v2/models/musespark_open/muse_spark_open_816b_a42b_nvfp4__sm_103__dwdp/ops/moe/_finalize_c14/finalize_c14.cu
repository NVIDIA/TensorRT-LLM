// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// finalize_c14.cu -- the ctx lever finalize_c14 (ctx_levers): the prefill MoE finalize of the flat chain's sparse band
// (finalize_in_workspace, kernel "sparse") as a CUDA kernel, bitwise the Triton _finalize_bf16_sparse_kernel
// (ops/moe/finalize_bf16.py, num_warps 4, BLOCK_H 4096). Port of the C14 kernel (K 8,
// cfg 4 = NS 6 / MINB 3, the exact variant; 266/266 bitwise checks vs the Triton kernel whose body the v2 sparse kernel
// is: 89-92 us vs 170-174 us at the 64,000-row prefill call). From "#ifndef FIN_X2" to the end of
// k_fincp the text is unchanged; only the host side below it is new: two instantiations (BF16 weights
// and gain; the SKIP flag off / on), a C ABI bound with ctypes (library.py beside this file), no torch headers.
//
// Per output token: for each local slot z (in slot order) with a valid gemm2 row: s = bf16(row) * (gain + 1),
// var = sum(s^2) / 4096 (Triton reduction tree), normed = s * rsqrt.approx.ftz(var + eps), acc = fma(normed, w, acc);
// store bf16(acc). Tokens without a local slot get a zero row. One 128-thread CTA = Triton's 4-warp layout; K tokens
// per CTA; an NS-stage per-thread cp.async ring; one __syncthreads per row.
//
// SKIP (ctx lever finalize_skip): the zero rows of tokens without a local slot are not
// stored. In a stock-dispatched round every filled receive slot has a local expert (its target rank is the one whose
// window holds one of its ids), unless its ids are all invalid -- which only ctx lever bcg_pad_route produces, and
// finalize_skip refuses next to it -- so a row without a local slot is an unfilled slot, which no combine reads.
//   dep8_fin_c14_abi()                    ABI version (kAbi)
//   dep8_fin_c14_last_error()             the last failure of this thread, or ""
//   dep8_fin_c14_info(out, n)             regs, local bytes, CTAs per SM, NS, MINB, dynamic smem, K (n >= 7)
//   dep8_fin_c14_info_skip(out, n)        the same for the SKIP kernel
//   dep8_fin_c14(g2, g2_stride, g2_rows, index, weights, gain, out, T, eps, stream)
//       out [T, 4096] bf16 (row stride 4096); g2 [g2_rows, >= 4096] bf16, 16-B aligned rows; index [T * 8] int32;
//       weights [T * 8] bf16; gain [4096] bf16. Returns 0 or a nonzero code (dep8_fin_c14_last_error names it).
//   dep8_fin_c14_skip(...)                the same arguments; rows without a local slot are not stored
#include <cstdint>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#ifndef FIN_X2
#define FIN_X2 1
#endif

namespace
{
constexpr int H = 4096;
constexpr int ROWB = 8192;
constexpr int NTH = 128;
constexpr int F_LAST = 2;
typedef unsigned long long u64;

__device__ __forceinline__ uint32_t su32(void const* p)
{
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ u64 pkf(float a, float b)
{
    u64 r;
    asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ u64 pku(uint32_t a, uint32_t b)
{
    u64 r;
    asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ void upk(u64 v, float& a, float& b)
{
    asm("mov.b64 {%0, %1}, %2;" : "=f"(a), "=f"(b) : "l"(v));
}
#if FIN_X2
__device__ __forceinline__ u64 mul2(u64 a, u64 b)
{
    u64 d;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
    return d;
}

__device__ __forceinline__ u64 add2(u64 a, u64 b)
{
    u64 d;
    asm("add.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
    return d;
}

__device__ __forceinline__ u64 fma2(u64 a, u64 b, u64 c)
{
    u64 d;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c));
    return d;
}
#else
__device__ __forceinline__ u64 mul2(u64 a, u64 b)
{
    float a0, a1, b0, b1;
    upk(a, a0, a1);
    upk(b, b0, b1);
    return pkf(__fmul_rn(a0, b0), __fmul_rn(a1, b1));
}

__device__ __forceinline__ u64 add2(u64 a, u64 b)
{
    float a0, a1, b0, b1;
    upk(a, a0, a1);
    upk(b, b0, b1);
    return pkf(__fadd_rn(a0, b0), __fadd_rn(a1, b1));
}

__device__ __forceinline__ u64 fma2(u64 a, u64 b, u64 c)
{
    float a0, a1, b0, b1, c0, c1;
    upk(a, a0, a1);
    upk(b, b0, b1);
    upk(c, c0, c1);
    return pkf(__fmaf_rn(a0, b0, c0), __fmaf_rn(a1, b1, c1));
}
#endif
__device__ __forceinline__ float rsqrt_approx(float x)
{
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float div_full(float a, float b)
{
    float y;
    asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

__device__ __forceinline__ void cp16(uint32_t dst, void const* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_commit()
{
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait()
{
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// bf16 pair (low half = even element) -> f32x2
__device__ __forceinline__ u64 bf2(uint32_t x)
{
    return pku(x << 16, x & 0xffff0000u);
}

__device__ __forceinline__ uint32_t to_bf2(u64 v)
{
    float a, b;
    upk(v, a, b);
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b); // .x = a (low), .y = b (high)
    return *reinterpret_cast<uint32_t*>(&h);
}

template <typename T>
__device__ __forceinline__ float ldf(T const* p);

template <>
__device__ __forceinline__ float ldf<float>(float const* p)
{
    return __ldg(p);
}

template <>
__device__ __forceinline__ float ldf<__nv_bfloat16>(__nv_bfloat16 const* p)
{
    return __bfloat162float(*p);
}

// gain pairs for elements e, e+1 of rep r, pair m
template <typename GT>
__device__ __forceinline__ void load_gain(const GT* __restrict__ normw, int t, u64 (&g)[16])
{
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int m = 0; m < 4; ++m)
        {
            int const e = r * 1024 + 8 * t + 2 * m;
            g[r * 4 + m] = pkf(__fadd_rn(ldf(normw + e), 1.0f), __fadd_rn(ldf(normw + e + 1), 1.0f));
        }
}

template <typename WT, typename GT, int NS, int MINB, bool SKIP, bool NONORM>
__global__ void __launch_bounds__(NTH, MINB) k_fincp(__nv_bfloat16 const* __restrict__ g2, long long g2_stride,
    int g2_rows, int const* __restrict__ index, const WT* __restrict__ weights, const GT* __restrict__ normw,
    __nv_bfloat16* __restrict__ out, int T, int K, float eps)
{
    extern __shared__ __align__(128) uint8_t smem[];
    int4* items = reinterpret_cast<int4*>(smem + NS * ROWB);
    __shared__ float red[2][4];
    __shared__ int s_n;
    __shared__ unsigned s_emask;
    int const t = threadIdx.x, warp = t >> 5, lane = t & 31;
    int const tok0 = blockIdx.x * K;
    int const nt = min(K, T - tok0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    if (warp == 0)
    {
        int ids[8];
        int m = 0;
        int const tk = tok0 + lane;
#pragma unroll
        for (int z = 0; z < 8; ++z)
            ids[z] = -1;
        if (lane < nt)
        {
            const int4 a = *reinterpret_cast<int4 const*>(index + (size_t) tk * 8);
            const int4 b = *reinterpret_cast<int4 const*>(index + (size_t) tk * 8 + 4);
            ids[0] = a.x;
            ids[1] = a.y;
            ids[2] = a.z;
            ids[3] = a.w;
            ids[4] = b.x;
            ids[5] = b.y;
            ids[6] = b.z;
            ids[7] = b.w;
#pragma unroll
            for (int z = 0; z < 8; ++z)
                if (ids[z] >= 0 && ids[z] < g2_rows)
                    m |= 1 << z;
        }
        int const cnt = __popc(m);
        int inc = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            int const v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o)
                inc += v;
        }
        int const last = m ? 31 - __clz(m) : -1;
        int o = inc - cnt;
#pragma unroll
        for (int z = 0; z < 8; ++z)
        {
            if ((m >> z) & 1)
            {
                float const w = ldf(weights + (size_t) tk * 8 + z);
                items[o] = make_int4(ids[z], tk, __float_as_int(w), z == last ? F_LAST : 0);
                ++o;
            }
        }
        unsigned const em = __ballot_sync(0xffffffffu, lane < nt && m == 0);
        if (lane == 31)
            s_n = inc;
        if (lane == 0)
            s_emask = em;
    }
    u64 g[16];
    if (!NONORM)
        load_gain(normw, t, g);
    __syncthreads();
    int const n = s_n;
    if (!SKIP)
    {
        unsigned em = s_emask;
        while (em)
        {
            int const q = __ffs(em) - 1;
            em &= em - 1;
            uint4* op = reinterpret_cast<uint4*>(out + (size_t) (tok0 + q) * H);
#pragma unroll
            for (int r = 0; r < 4; ++r)
                op[r * 128 + t] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const uint32_t sb = su32(smem) + t * 16;
    char const* gb = reinterpret_cast<char const*>(g2) + t * 16;
    const size_t rowbytes = (size_t) g2_stride * 2;
    auto issue = [&](int k, int stage)
    {
        if (k < n)
        {
            const char* src = gb + (size_t) items[k].x * rowbytes;
            const uint32_t dst = sb + stage * ROWB;
#pragma unroll
            for (int r = 0; r < 4; ++r)
                cp16(dst + r * 2048, src + r * 2048);
        }
        cp_commit();
    };
#pragma unroll
    for (int s = 0; s < NS; ++s)
        issue(s, s);
    u64 acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        acc[i] = 0ull;
    int par = 0, cs = 0;
    for (int k = 0; k < n; ++k)
    {
        cp_wait<NS - 1>();
        const int4 it = items[k];
        uint8_t const* src = smem + cs * ROWB + t * 16;
        u64 S[16];
#pragma unroll
        for (int r = 0; r < 4; ++r)
        {
            const uint4 v = *reinterpret_cast<uint4 const*>(src + r * 2048);
            if (NONORM)
            {
                S[r * 4 + 0] = bf2(v.x);
                S[r * 4 + 1] = bf2(v.y);
                S[r * 4 + 2] = bf2(v.z);
                S[r * 4 + 3] = bf2(v.w);
            }
            else
            {
                S[r * 4 + 0] = mul2(bf2(v.x), g[r * 4 + 0]);
                S[r * 4 + 1] = mul2(bf2(v.y), g[r * 4 + 1]);
                S[r * 4 + 2] = mul2(bf2(v.z), g[r * 4 + 2]);
                S[r * 4 + 3] = mul2(bf2(v.w), g[r * 4 + 3]);
            }
        }
        float const w = __int_as_float(it.z);
        if (NONORM)
        {
            issue(k + NS, cs);
            const u64 W2 = pkf(w, w);
#pragma unroll
            for (int i = 0; i < 16; ++i)
                acc[i] = fma2(S[i], W2, acc[i]);
        }
        else
        {
            // per-thread sum of squares: Triton/LLVM f32x2 tree (lanes = parity h)
            u64 AB[4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                const u64 A = fma2(S[r * 4 + 0], S[r * 4 + 0], mul2(S[r * 4 + 1], S[r * 4 + 1]));
                const u64 B = fma2(S[r * 4 + 2], S[r * 4 + 2], mul2(S[r * 4 + 3], S[r * 4 + 3]));
                AB[r] = add2(A, B);
            }
            const u64 P = add2(add2(AB[0], AB[1]), add2(AB[2], AB[3]));
            float p0, p1;
            upk(P, p0, p1);
            float p = __fadd_rn(p0, p1);
            // the stage's data is consumed (S depends on it): refill it now
            issue(k + NS, cs);
#pragma unroll
            for (int o = 16; o; o >>= 1)
                p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, o));
            if (lane == 0)
                red[par][warp] = p;
            __syncthreads();
            float const tot = __fadd_rn(__fadd_rn(red[par][0], red[par][2]), __fadd_rn(red[par][1], red[par][3]));
            par ^= 1;
            float const rstd = rsqrt_approx(__fadd_rn(div_full(tot, 4096.0f), eps));
            const u64 R2 = pkf(rstd, rstd), W2 = pkf(w, w);
#pragma unroll
            for (int i = 0; i < 16; ++i)
                acc[i] = fma2(mul2(S[i], R2), W2, acc[i]);
        }
        if (it.w & F_LAST)
        {
            uint4* op = reinterpret_cast<uint4*>(out + (size_t) it.y * H);
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                uint4 v;
                v.x = to_bf2(acc[r * 4 + 0]);
                v.y = to_bf2(acc[r * 4 + 1]);
                v.z = to_bf2(acc[r * 4 + 2]);
                v.w = to_bf2(acc[r * 4 + 3]);
                op[r * 128 + t] = v;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                acc[i] = 0ull;
        }
        cs = (cs + 1 == NS) ? 0 : cs + 1;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}

// ---------------------------------------------------------------- host side
constexpr int kAbi = 2;
// The served configuration: K 8 tokens per CTA, NS 6 ring stages, MINB 3 (4 CTAs per SM resident), exact variant.
constexpr int kTokensPerCta = 8;
constexpr int kStages = 6;
constexpr int kMinBlocks = 3;

// skip false: every row stored (finalize_c14); skip true: rows without a local slot not stored (finalize_skip).
void* kernel(bool skip)
{
    return skip ? (void*) k_fincp<__nv_bfloat16, __nv_bfloat16, kStages, kMinBlocks, true, false>
                : (void*) k_fincp<__nv_bfloat16, __nv_bfloat16, kStages, kMinBlocks, false, false>;
}

// FP32 routing weights (the DWDP target's top-8 routing writes float32; the Triton kernel widens any
// weight dtype to fp32 before the FMA, so the same body with ldf<float> is the same arithmetic).
void* kernel_f32w()
{
    return (void*) k_fincp<float, __nv_bfloat16, kStages, kMinBlocks, false, false>;
}

size_t smem_bytes()
{
    return (size_t) kStages * ROWB + (size_t) kTokensPerCta * 8 * 16;
}

thread_local char g_error[256] = "";

int fail(int code, char const* what)
{
    snprintf(g_error, sizeof(g_error), "%s", what);
    return code;
}

int prepare(bool skip)
{
    void* k = kernel(skip);
    cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_bytes());
    if (e == cudaSuccess)
        e = cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (e != cudaSuccess)
        return fail(2, cudaGetErrorString(e));
    return 0;
}

int info(bool skip, long long* out, int n)
{
    if (n < 7)
        return fail(1, "dep8_fin_c14_info: n < 7");
    if (int rc = prepare(skip))
        return rc;
    cudaFuncAttributes a;
    cudaError_t e = cudaFuncGetAttributes(&a, kernel(skip));
    int nb = 0;
    if (e == cudaSuccess)
        e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel(skip), NTH, smem_bytes());
    if (e != cudaSuccess)
        return fail(2, cudaGetErrorString(e));
    out[0] = a.numRegs;
    out[1] = (long long) a.localSizeBytes;
    out[2] = nb;
    out[3] = kStages;
    out[4] = kMinBlocks;
    out[5] = (long long) smem_bytes();
    out[6] = kTokensPerCta;
    return 0;
}

int launch(bool skip, void const* g2, long long g2_stride, int g2_rows, void const* index, void const* weights,
    void const* gain, void* out, int T, float eps, void* stream, bool f32w = false)
{
    if (T <= 0)
        return 0;
    if (((uintptr_t) g2 % 16) != 0 || (g2_stride * 2) % 16 != 0 || ((uintptr_t) index % 16) != 0
        || ((uintptr_t) out % 16) != 0)
        return fail(3, "dep8_fin_c14: g2 rows, index and out must be 16-B aligned");
    if (f32w)
    {
        cudaError_t e0
            = cudaFuncSetAttribute(kernel_f32w(), cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_bytes());
        if (e0 == cudaSuccess)
            e0 = cudaFuncSetAttribute(kernel_f32w(), cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (e0 != cudaSuccess)
            return fail(2, cudaGetErrorString(e0));
    }
    else if (int rc = prepare(skip))
    {
        return rc;
    }
    __nv_bfloat16 const* pg2 = (__nv_bfloat16 const*) g2;
    long long st = g2_stride;
    int rows = g2_rows;
    int const* pidx = (int const*) index;
    void const* pw = weights;
    void const* pn = gain;
    __nv_bfloat16* po = (__nv_bfloat16*) out;
    int Ti = T, Ki = kTokensPerCta;
    float e = eps;
    void* args[] = {(void*) &pg2, (void*) &st, (void*) &rows, (void*) &pidx, (void*) &pw, (void*) &pn, (void*) &po,
        (void*) &Ti, (void*) &Ki, (void*) &e};
    unsigned const grid = (unsigned) ((T + Ki - 1) / Ki);
    cudaError_t err = cudaLaunchKernel(
        f32w ? kernel_f32w() : kernel(skip), dim3(grid), dim3(NTH), args, smem_bytes(), (cudaStream_t) stream);
    if (err != cudaSuccess)
        return fail(4, cudaGetErrorString(err));
    return 0;
}
} // namespace

extern "C" int dep8_fin_c14_abi()
{
    return kAbi;
}

extern "C" char const* dep8_fin_c14_last_error()
{
    return g_error;
}

extern "C" int dep8_fin_c14_info(long long* out, int n)
{
    return info(false, out, n);
}

extern "C" int dep8_fin_c14_info_skip(long long* out, int n)
{
    return info(true, out, n);
}

extern "C" int dep8_fin_c14(void const* g2, long long g2_stride, int g2_rows, void const* index, void const* weights,
    void const* gain, void* out, int T, float eps, void* stream)
{
    return launch(false, g2, g2_stride, g2_rows, index, weights, gain, out, T, eps, stream);
}

extern "C" int dep8_fin_c14_skip(void const* g2, long long g2_stride, int g2_rows, void const* index,
    void const* weights, void const* gain, void* out, int T, float eps, void* stream)
{
    return launch(true, g2, g2_stride, g2_rows, index, weights, gain, out, T, eps, stream);
}

extern "C" int dep8_fin_c14_f32w(void const* g2, long long g2_stride, int g2_rows, void const* index,
    void const* weights, void const* gain, void* out, int T, float eps, void* stream)
{
    return launch(false, g2, g2_stride, g2_rows, index, weights, gain, out, T, eps, stream, true);
}
