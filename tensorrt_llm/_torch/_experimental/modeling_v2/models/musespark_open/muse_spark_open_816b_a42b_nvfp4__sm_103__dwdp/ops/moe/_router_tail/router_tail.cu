// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The gen router tail (ops/moe/router_tail._router_tail_kernel, Torch order, PICK, HOIST) as one CUDA kernel with the
// served Triton kernel's floating-point operations, operation for operation, and a cheaper exact top-8 selection.
//
// What is the same (the served kernel's PTX, Triton 3.8, num_warps 4, SPLITS_POW2 64 / BLOCK 64: 33..64 K splits):
//   * each logit: the split-K tile's thread holds the splits r, r+8, ..., r+56 of its column (r = lane row + 2 x warp;
//     splits >= SPLITS are the masked loads' +0.0) and sums them as ((v0+v1)+(v2+v3))+((v4+v5)+(v6+v7)); the two lane
//     rows add (shfl xor 16), then the four warps as (u0+u2)+(u1+u3); then x scale (mul). All IEEE round to nearest,
//     no contraction (add.f32x2 / add.f32 / mul.f32 in the served PTX, none fed by a multiply);
//   * the score: div.full.f32(1, ex2.approx.f32(x * -log2 e) + 1) (the served sigmoid's four instructions, as inline
//     PTX); the biased score score + bias with -0 folded to +0; the 64-bit key (order-preserving image of the biased
//     score << 32) | (255 - expert);
//   * the weights: the 8 picked unbiased scores in Torch order summed ((p0+p4)+(p2+p6))+((p1+p5)+(p3+p7)) (the served
//     [8] tensor's butterfly xor 4, 2, 1), + eps, div.rn, cvt.rn.bf16.
// What differs (exact integer work, so the same ids): the top 8 keys. The served kernel takes 8 block-wide maxima
// (two barriers each). Here the minimum L of the 8 warp maxima is a lower bound of the 8th largest key (the 8 warp
// maxima are 8 distinct keys >= L), so the top 8 are among the keys >= L (at least 8); warp 0 ranks those candidates
// by exact comparison (rank = how many candidates are greater). More than kCandCap candidates: 8 block-wide maxima, as
// served. The Torch order (picks above the 8th pick's biased score first, then the ties, each by ascending id) is the
// served key id + (above ? 0 : 256) ranked ascending.
//
// One CTA of 256 threads per row (thread = expert). PDL: the bias (a constant parameter) is read before
// griddepcontrol.wait, the partials after it and through L2 (__ldcg: the GEMM writes them while this grid may already
// run); no early trigger (dependents launch at completion), as served.
//
// C ABI (bound with ctypes by library.py):
//   dep8_router_tail_abi()          ABI version
//   dep8_router_tail_last_error()   the last failure of this thread, or ""
//   dep8_router_tail_info(out, n)   registers, local bytes, static shared bytes, CTAs per SM, candidate capacity (n >=
//   5) dep8_router_tail_t64(partials, logits, bias, selected, weights, scale, rows, splits, eps, pdl, stream)
//       partials [splits, rows, 256] fp32 dense; logits [rows, 256] fp32; bias [256] fp32; selected [rows, 8] int32;
//       weights [rows, 8] bf16; 33 <= splits <= 64. Returns 0 or a nonzero code (dep8_router_tail_last_error names it).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

namespace
{

constexpr int kAbi = 1;
constexpr int kExperts = 256;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kTile = 64; // SPLITS_POW2 of the reproduced tile
constexpr int kMinSplits = 33;
constexpr int kCandCap = 64;
constexpr unsigned kFull = 0xffffffffu;

// The served sigmoid: 1 / (1 + exp(-x)) lowered by Triton to these four instructions.
__device__ __forceinline__ float served_sigmoid(float x)
{
    float t, e, d, s;
    asm("mul.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("div.full.f32 %0, %1, %2;" : "=f"(s) : "f"(1.0f), "f"(d));
    return s;
}

// The warp's largest 64-bit key (hi, lo): the largest hi, then the largest lo among the lanes holding it.
__device__ __forceinline__ uint64_t warp_max_key(uint32_t hi, uint32_t lo)
{
    const uint32_t hmax = __reduce_max_sync(kFull, hi);
    const uint32_t lmax = __reduce_max_sync(kFull, hi == hmax ? lo : 0u);
    return ((uint64_t) hmax << 32) | lmax;
}

__global__ void __launch_bounds__(kThreads) router_tail_t64_kernel(float const* __restrict__ partials,
    float* __restrict__ logits, float const* __restrict__ bias, int* __restrict__ selected,
    __nv_bfloat16* __restrict__ weights, float scale, int rows, int splits, float eps)
{
    __shared__ float s_scores[kExperts];
    __shared__ uint64_t s_wmax[2][kWarps];
    __shared__ uint64_t s_cand[kCandCap];
    __shared__ uint64_t s_top[8];
    __shared__ int s_ids[8];
    __shared__ unsigned s_count;

    int const row = blockIdx.x;
    int const e = threadIdx.x;
    int const lane = e & 31, warp = e >> 5;
    float const b = bias[e];
    if (e == 0)
        s_count = 0u;
    asm volatile("griddepcontrol.wait;" ::: "memory");

    // (1) the split-K sum of logit e, the served tree.
    const size_t size = (size_t) rows * kExperts;
    float const* p = partials + (size_t) row * kExperts + e;
    float v[kTile];
    // __ldcg: the partials are written by the router GEMM this kernel depends on through PDL, so they are read through
    // L2 after griddepcontrol.wait. Through the read-only path (ld.global.nc, what const __restrict__ allows) a line
    // cached before the GEMM's writes -- the graph pool reuses the partials' memory layer after layer -- may be
    // returned stale; that path is only for data that does not change while the kernel runs. The same values, so the
    // same bits.
#pragma unroll
    for (int s = 0; s < kTile; ++s)
        v[s] = s < splits ? __ldcg(p + (size_t) s * size) : 0.0f;
    float t[8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
    {
        float const lo4 = __fadd_rn(__fadd_rn(v[r], v[r + 8]), __fadd_rn(v[r + 16], v[r + 24]));
        float const hi4 = __fadd_rn(__fadd_rn(v[r + 32], v[r + 40]), __fadd_rn(v[r + 48], v[r + 56]));
        t[r] = __fadd_rn(lo4, hi4);
    }
    float const u0 = __fadd_rn(t[0], t[1]), u1 = __fadd_rn(t[2], t[3]);
    float const u2 = __fadd_rn(t[4], t[5]), u3 = __fadd_rn(t[6], t[7]);
    float const logit = __fmul_rn(scale, __fadd_rn(__fadd_rn(u0, u2), __fadd_rn(u1, u3)));
    logits[(size_t) row * kExperts + e] = logit;

    // (2) score, biased score, key.
    float const score = served_sigmoid(logit);
    s_scores[e] = score;
    float ranked = __fadd_rn(score, b);
    if (ranked == 0.0f)
        ranked = 0.0f;
    const uint32_t bits = __float_as_uint(ranked);
    const uint32_t ord = (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
    const uint32_t idlo = 255u - (uint32_t) e;
    const uint64_t key = ((uint64_t) ord << 32) | idlo;

    // (3) the top 8 keys: candidates >= L, the smallest warp maximum.
    const uint64_t wm = warp_max_key(ord, idlo);
    if (lane == 0)
        s_wmax[0][warp] = wm;
    __syncthreads();
    uint64_t lower = s_wmax[0][0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w)
        lower = min(lower, s_wmax[0][w]);
    bool const cand = key >= lower;
    unsigned const ballot = __ballot_sync(kFull, cand);
    unsigned base = 0;
    if (lane == 0)
        base = atomicAdd(&s_count, (unsigned) __popc(ballot));
    base = __shfl_sync(kFull, base, 0);
    if (cand)
    {
        unsigned const pos = base + (unsigned) __popc(ballot & ((1u << lane) - 1u));
        if (pos < kCandCap)
            s_cand[pos] = key;
    }
    __syncthreads();
    unsigned const count = s_count;
    if (count <= (unsigned) kCandCap)
    {
        if (warp == 0)
        {
            for (unsigned j = lane; j < count; j += 32)
            {
                const uint64_t c = s_cand[j];
                unsigned rank = 0;
                for (unsigned i = 0; i < count; ++i)
                    rank += s_cand[i] > c ? 1u : 0u;
                if (rank < 8)
                    s_top[rank] = c;
            }
        }
    }
    else
    {
        // Many candidates: 8 block-wide maxima (the served selection), double-buffered warp maxima.
        uint64_t k = key;
        for (int r = 0; r < 8; ++r)
        {
            const uint64_t m = warp_max_key((uint32_t) (k >> 32), (uint32_t) k);
            if (lane == 0)
                s_wmax[(r + 1) & 1][warp] = m;
            __syncthreads();
            uint64_t g = s_wmax[(r + 1) & 1][0];
#pragma unroll
            for (int w = 1; w < kWarps; ++w)
                g = max(g, s_wmax[(r + 1) & 1][w]);
            if (k == g)
                k = 0;
            if (e == 0)
                s_top[r] = g;
        }
        __syncthreads();
    }
    if (warp != 0)
        return;
    __syncwarp();

    // (4) Torch order, weights, stores (lanes 0..7 hold slot lane; every lane computes its slot lane & 7).
    int const slot = lane & 7;
    const uint64_t tk = s_top[slot];
    int const id = 255 - (int) (uint32_t) (tk & 0xffffffffu);
    const uint32_t h = (uint32_t) (tk >> 32);
    const uint32_t h7 = (uint32_t) (s_top[7] >> 32);
    int const okey = id + (h > h7 ? 0 : 256);
    int pos = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        pos += __shfl_sync(kFull, okey, j) < okey ? 1 : 0;
    if (lane < 8)
        s_ids[pos] = id;
    __syncwarp();
    int const sid = s_ids[slot];
    float const picked = s_scores[sid];
    float sum = __fadd_rn(picked, __shfl_xor_sync(kFull, picked, 4));
    sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, 2));
    sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, 1));
    float const w = __fdiv_rn(picked, __fadd_rn(sum, eps));
    if (lane < 8)
    {
        selected[(size_t) row * 8 + slot] = sid;
        weights[(size_t) row * 8 + slot] = __float2bfloat16_rn(w);
    }
}

thread_local char g_error[256] = "";

int fail(int code, char const* what)
{
    snprintf(g_error, sizeof(g_error), "%s", what);
    return code;
}

} // namespace

extern "C" __attribute__((visibility("default"))) int dep8_router_tail_abi()
{
    return kAbi;
}

extern "C" __attribute__((visibility("default"))) char const* dep8_router_tail_last_error()
{
    return g_error;
}

extern "C" __attribute__((visibility("default"))) int dep8_router_tail_info(long long* out, int n)
{
    if (n < 5)
        return fail(1, "dep8_router_tail_info: n < 5");
    cudaFuncAttributes a;
    cudaError_t err = cudaFuncGetAttributes(&a, router_tail_t64_kernel);
    int ctas = 0;
    if (err == cudaSuccess)
        err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, router_tail_t64_kernel, kThreads, 0);
    if (err != cudaSuccess)
        return fail(2, cudaGetErrorString(err));
    out[0] = a.numRegs;
    out[1] = (long long) a.localSizeBytes;
    out[2] = (long long) a.sharedSizeBytes;
    out[3] = ctas;
    out[4] = kCandCap;
    return 0;
}

extern "C" __attribute__((visibility("default"))) int dep8_router_tail_t64(void const* partials, void* logits,
    void const* bias, void* selected, void* weights, float scale, int rows, int splits, float eps, int pdl,
    void* stream)
{
    if (rows <= 0)
        return 0;
    if (splits < kMinSplits || splits > kTile)
        return fail(3, "dep8_router_tail_t64: splits must be 33..64");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned) rows);
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = (cudaStream_t) stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(&cfg, router_tail_t64_kernel, (float const*) partials, (float*) logits,
        (float const*) bias, (int*) selected, (__nv_bfloat16*) weights, scale, rows, splits, eps);
    if (err != cudaSuccess)
        return fail(4, cudaGetErrorString(err));
    return 0;
}
