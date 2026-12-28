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

// Each DSpark drafter boundary's all-reduce and the add + RMSNorm after it in one launch, with the arithmetic of the
// pair it stands for: TRT-LLM's one-shot Lamport all-reduce and flashinfer's fused add + RMSNorm at hidden size 6144
// (rstd = rsqrt.approx(sum / H + eps), out = bf16((h * rstd) * (w + weightBias))).

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/csrc/draftArNormSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

namespace
{

constexpr int kH = kDraftArNormHidden;
constexpr int kWords = kH / 2;   // int32 words of one bf16 row
constexpr int kThreads = kH / 8; // one 16-byte chunk (8 columns) per thread
constexpr int kWorld = kDraftArNormWorld;
constexpr int kFiThreads = 64;   // flashinfer's threads per row at H 6144
constexpr int kFiVec = 8;        // its vector width
constexpr int kFiBlocks = 12;    // its column blocks of 64 x 8 = 512 per thread
constexpr int kEmpty = static_cast<int>(0x80000000u);

__device__ __forceinline__ int4 ld_volatile_v4(int const* p)
{
    int4 v;
    asm volatile("ld.volatile.global.v4.s32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

// The Lamport kernel's push: a word equal to 0x80000000 (its empty marker) is sent as 0.
__device__ __forceinline__ int pushed_word(uint32_t w)
{
    return static_cast<int>(w == 0x80000000u ? 0u : w);
}

__device__ __forceinline__ float bf16_lo(uint32_t w)
{
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float bf16_hi(uint32_t w)
{
    return __uint_as_float(w & 0xFFFF0000u);
}

__device__ __forceinline__ float rsqrt_approx(float x)
{
    float y;
    asm("rsqrt.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__global__ void __launch_bounds__(kThreads)
    draft_ar_norm_kernel(__nv_bfloat16 const* __restrict__ x, __nv_bfloat16* __restrict__ residual,
        __nv_bfloat16 const* __restrict__ w, float eps, float wbias, int* __restrict__ ws_uc, int* __restrict__ ws_mc,
        int* __restrict__ flags, int rank, int maxt, __nv_bfloat16* __restrict__ out)
{
    __shared__ float hs[kH];
    __shared__ float warp_sum[kFiThreads / 32];
    __shared__ float rstd_s;
    int const t = blockIdx.x;
    int const tid = threadIdx.x;
    int const c0 = tid * 8;
    int64_t const half_words = static_cast<int64_t>(maxt) * kWorld * kWords;
    // The norm weight is never written during a step: loaded ahead of the grid wait.
    uint4 const wraw = *reinterpret_cast<uint4 const*>(w + c0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    int const parity = *reinterpret_cast<int volatile*>(flags + t) & 1;
    int64_t const slot0 = parity * half_words + static_cast<int64_t>(t) * kWorld * kWords + c0 / 2;
    // Push this rank's 8 columns of the row into every rank's slot for this rank (one multicast store).
    uint4 const raw = *reinterpret_cast<uint4 const*>(x + static_cast<int64_t>(t) * kH + c0);
    *reinterpret_cast<int4*>(ws_mc + slot0 + static_cast<int64_t>(rank) * kWords)
        = make_int4(pushed_word(raw.x), pushed_word(raw.y), pushed_word(raw.z), pushed_word(raw.w));
    uint4 const rraw = *reinterpret_cast<uint4 const*>(residual + static_cast<int64_t>(t) * kH + c0);
    // Poll the four ranks' slots of these columns (a pushed word is never the empty marker).
    int* const p0 = ws_uc + slot0;
    int4 v[kWorld];
    uint32_t pending = (1u << kWorld) - 1u;
    long long spins = 0;
    while (pending != 0u)
    {
#pragma unroll
        for (int r = 0; r < kWorld; ++r)
            if ((pending >> r) & 1u)
                v[r] = ld_volatile_v4(p0 + r * kWords);
#pragma unroll
        for (int r = 0; r < kWorld; ++r)
            if (((pending >> r) & 1u) && v[r].x != kEmpty && v[r].y != kEmpty && v[r].z != kEmpty && v[r].w != kEmpty)
                pending &= ~(1u << r);
        if (++spins > (1LL << 31))
            __trap();
    }
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
        *reinterpret_cast<int4*>(p0 + r * kWords) = make_int4(kEmpty, kEmpty, kEmpty, kEmpty);
    // The Lamport sum: FP32 in rank order from rank 0's value, rounded to bf16 once.
    float acc[8];
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
    {
        uint32_t const wd[4] = {static_cast<uint32_t>(v[r].x), static_cast<uint32_t>(v[r].y),
            static_cast<uint32_t>(v[r].z), static_cast<uint32_t>(v[r].w)};
#pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            float const lo = bf16_lo(wd[q]);
            float const hi = bf16_hi(wd[q]);
            acc[2 * q] = r == 0 ? lo : __fadd_rn(acc[2 * q], lo);
            acc[2 * q + 1] = r == 0 ? hi : __fadd_rn(acc[2 * q + 1], hi);
        }
    }
    // flashinfer's add: h = x + residual in FP32, residual = bf16(h).
    __nv_bfloat16 const* rb = reinterpret_cast<__nv_bfloat16 const*>(&rraw);
    float h[8];
    __align__(16) __nv_bfloat16 ro[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        float const xs = __bfloat162float(__float2bfloat16_rn(acc[i]));
        h[i] = __fadd_rn(xs, __bfloat162float(rb[i]));
        ro[i] = __float2bfloat16_rn(h[i]);
        hs[c0 + i] = h[i];
    }
    *reinterpret_cast<uint4*>(residual + static_cast<int64_t>(t) * kH + c0) = *reinterpret_cast<uint4 const*>(ro);
    __syncthreads();
    // Every thread's poll of this call is done: rotate the CTA's call parity (read only by later grids).
    if (tid == 0)
        flags[t] = parity ^ 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    // flashinfer's sum of squares: thread j < 64 accumulates the squares of columns 8 j + e + 512 b in (b, e) order
    // with FMA, then a butterfly over each warp's 32 lanes (offsets 1..16) and the two warps' sum.
    if (tid < kFiThreads)
    {
        float s = 0.f;
#pragma unroll
        for (int b = 0; b < kFiBlocks; ++b)
#pragma unroll
            for (int e = 0; e < kFiVec; ++e)
            {
                float const hv = hs[b * (kFiThreads * kFiVec) + tid * kFiVec + e];
                s = __fmaf_rn(hv, hv, s);
            }
#pragma unroll
        for (int off = 1; off < 32; off <<= 1)
            s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, off));
        if ((tid & 31) == 0)
            warp_sum[tid >> 5] = s;
    }
    __syncthreads();
    if (tid == 0)
    {
        float const total = __fadd_rn(warp_sum[0], warp_sum[1]);
        rstd_s = rsqrt_approx(__fadd_rn(__fdiv_rn(total, static_cast<float>(kH)), eps));
    }
    __syncthreads();
    float const rstd = rstd_s;
    __nv_bfloat16 const* wb = reinterpret_cast<__nv_bfloat16 const*>(&wraw);
    __align__(16) __nv_bfloat16 y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        y[i] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(h[i], rstd), __fadd_rn(__bfloat162float(wb[i]), wbias)));
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(t) * kH + c0) = *reinterpret_cast<uint4 const*>(y);
}
} // namespace

cudaError_t launchDraftArNorm(__nv_bfloat16 const* x, __nv_bfloat16* residual, __nv_bfloat16 const* weight, float eps,
    float weightBias, int32_t* wsUc, int32_t* wsMc, int32_t* flags, int rank, int maxt, int m, __nv_bfloat16* out,
    bool pdl, cudaStream_t stream)
{
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(m));
    cfg.blockDim = dim3(kThreads);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(
        &cfg, draft_ar_norm_kernel, x, residual, weight, eps, weightBias, wsUc, wsMc, flags, rank, maxt, out);
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
