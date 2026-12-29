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

TRTLLM_NAMESPACE_BEGIN

namespace kernels::mhc::sm103
{
#if !defined(PLACEHOLDER_KERNELS)
namespace
{
// Cancellation between warp totals can produce a subnormal intermediate.
// Keep it until the BF16 cast even when compiling with --use_fast_math.
__device__ __forceinline__ float addRn(float x, float y)
{
    float result;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(x), "f"(y));
    return result;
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
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ldGlobalV8B32(void const* ptr, uint32_t (&out)[8])
{
    asm volatile(
        "ld.global.ca.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
        : "l"(ptr));
}

__device__ __forceinline__ void mmaM16n8k16Bf16(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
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
    b &= 0xffU;
    // UE8M0 includes 2^-127 and a NaN code. Duplicate the selected byte only.
    uint32_t const lane = b == 0 ? 0x0040U : (b == 255 ? 0x7fc0U : b << 7);
    return lane | (lane << 16);
}

__device__ __forceinline__ uint32_t f32x2ToBf16x2(float lo, float hi)
{
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ uint32_t swigluBf16x2Exact(
    uint32_t gate, uint32_t up, float limit_f32, uint32_t limit_bf16x2)
{
    uint32_t out;
    asm("{\n\t"
        ".reg .b16 g0, g1, u0, u1;\n\t"
        ".reg .b32 gm;\n\t"
        ".reg .f32 a0, a1, b0, b1, t0, t1, s0, s1, one;\n\t"
        "min.bf16x2 gm, %1, %4;\n\t"
        "mov.b32 {g0, g1}, gm;\n\t"
        "mov.b32 {u0, u1}, %2;\n\t"
        "cvt.f32.bf16 a0, g0;\n\t"
        "cvt.f32.bf16 a1, g1;\n\t"
        "cvt.f32.bf16 b0, u0;\n\t"
        "cvt.f32.bf16 b1, u1;\n\t"
        "min.xorsign.abs.f32 b0, b0, %3;\n\t"
        "min.xorsign.abs.f32 b1, b1, %3;\n\t"
        "mul.f32 t0, a0, 0fBFB8AA3B;\n\t"
        "mul.f32 t1, a1, 0fBFB8AA3B;\n\t"
        "ex2.approx.f32 t0, t0;\n\t"
        "ex2.approx.f32 t1, t1;\n\t"
        "add.f32 t0, t0, 0f3F800000;\n\t"
        "add.f32 t1, t1, 0f3F800000;\n\t"
        "mov.f32 one, 0f3F800000;\n\t"
        "div.full.f32 s0, one, t0;\n\t"
        "div.full.f32 s1, one, t1;\n\t"
        "mul.f32 s0, a0, s0;\n\t"
        "mul.f32 s1, a1, s1;\n\t"
        "add.f32 b0, b0, 0f00000000;\n\t"
        "add.f32 b1, b1, 0f00000000;\n\t"
        "mul.f32 s0, b0, s0;\n\t"
        "mul.f32 s1, b1, s1;\n\t"
        "cvt.rn.bf16x2.f32 %0, s1, s0;\n\t"
        "}"
        : "=r"(out)
        : "r"(gate), "r"(up), "f"(limit_f32), "r"(limit_bf16x2));
    return out;
}

template <typename KernelT, typename... Args>
void launchPdl(KernelT kernel, int grid_x, int block_x, size_t smem_bytes, cudaStream_t stream, Args... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid_x, 1, 1);
    cfg.blockDim = dim3(block_x, 1, 1);
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = isPdlEnabled();
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, args...);
    TLLM_CUDA_CHECK(err);
}

template <int kK, int kWarps, int kMinBlocks>
__global__ __launch_bounds__(kWarps * 32, kMinBlocks) void routerKernel(
    int M, int N, __nv_bfloat16 const* __restrict__ A, __nv_bfloat16 const* __restrict__ B, float* __restrict__ C)
{
    constexpr int kChunks = kK / (64 * kWarps);
    extern __shared__ __align__(16) float s_red[]; // [kWarps][8][8]

    int const bidx = blockIdx.x;
    pdlWait();
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const r = lane >> 2;
    int const q = lane & 3;
    int const n0 = bidx * 8;
    int const k_warp0 = warp * (kChunks * 64);

    uint4 wa[kChunks], wb[kChunks];
    __nv_bfloat16 const* b_r = B + int64_t(n0 + r) * kK;
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
    {
        int const k_off = k_warp0 + c * 64 + 16 * q;
        wa[c] = ldGlobalCsV4(b_r + k_off);
        wb[c] = ldGlobalCsV4(b_r + k_off + 8);
    }

    pdlLaunchDependents();
    asm volatile("" : "+l"(A)::"memory");

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
    {
        int const k_off = k_warp0 + c * 64 + 16 * q;
        uint32_t a_u32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (r < M)
            ldGlobalV8B32(A + int64_t(r) * kK + k_off, a_u32);
        mmaM16n8k16Bf16(d0, d1, d2, d3, a_u32[0], 0u, a_u32[1], 0u, wa[c].x, wa[c].y);
        mmaM16n8k16Bf16(d0, d1, d2, d3, a_u32[2], 0u, a_u32[3], 0u, wa[c].z, wa[c].w);
        mmaM16n8k16Bf16(d0, d1, d2, d3, a_u32[4], 0u, a_u32[5], 0u, wb[c].x, wb[c].y);
        mmaM16n8k16Bf16(d0, d1, d2, d3, a_u32[6], 0u, a_u32[7], 0u, wb[c].z, wb[c].w);
    }

    s_red[(warp * 8 + r) * 8 + 2 * q] = d0;
    s_red[(warp * 8 + r) * 8 + 2 * q + 1] = d1;
    __syncthreads();
    if (tid < M * 8)
    {
        int const row = tid >> 3;
        int const col = tid & 7;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w)
            sum += s_red[(w * 8 + row) * 8 + col];
        C[int64_t(row) * N + n0 + col] = sum;
    }
}

template <int kK, int kWarps, int kMinBlocks>
__global__ __launch_bounds__(kWarps * 32, kMinBlocks) void gateUpKernel(int M, int half_n, float limit_f32,
    __nv_bfloat16 const* __restrict__ A, uint8_t const* __restrict__ B, uint8_t const* __restrict__ S,
    __nv_bfloat16* __restrict__ C)
{
    constexpr int kChunks = kK / (64 * kWarps);
    uint32_t const limit_bf16x2 = f32x2ToBf16x2(limit_f32, limit_f32);
    constexpr int kSCols = kK / 32;
    constexpr int kSPack = (kChunks + 1) / 2;
    extern __shared__ __align__(16) float s_red[]; // [kWarps][8][16]

    int const bidx = blockIdx.x;
    pdlWait();
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const r = lane >> 2;
    int const q = lane & 3;
    int const out_col0 = bidx * 8;
    int const k_warp0 = warp * (kChunks * 64);

    uint4 w0_reg[kChunks], w1_reg[kChunks];
    uint32_t spack[kSPack];
    uint8_t const* gateWeight = B + int64_t(out_col0 + r) * kK;
    uint8_t const* upWeight = B + int64_t(half_n + out_col0 + r) * kK;
    uint8_t const volatile* sg = S + int64_t(out_col0 + r) * kSCols;
    uint8_t const volatile* su = S + int64_t(half_n + out_col0 + r) * kSCols;

#pragma unroll
    for (int p = 0; p < kSPack; ++p)
    {
        int const c0 = 2 * p;
        int const k0 = k_warp0 + c0 * 64 + 16 * q;
        w0_reg[c0] = ldGlobalCsV4(gateWeight + k0);
        w1_reg[c0] = ldGlobalCsV4(upWeight + k0);
        uint32_t b0 = sg[k0 >> 5];
        uint32_t b1 = su[k0 >> 5];
        uint32_t b2 = 0u, b3 = 0u;
        if (c0 + 1 < kChunks)
        {
            int const c1 = c0 + 1;
            int const k1 = k_warp0 + c1 * 64 + 16 * q;
            w0_reg[c1] = ldGlobalCsV4(gateWeight + k1);
            w1_reg[c1] = ldGlobalCsV4(upWeight + k1);
            b2 = sg[k1 >> 5];
            b3 = su[k1 >> 5];
        }
        spack[p] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    pdlLaunchDependents();
    asm volatile("" : "+l"(A)::"memory");

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
    {
        int const k_off = k_warp0 + c * 64 + 16 * q;
        uint32_t a_u32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (r < M)
            ldGlobalV8B32(A + int64_t(r) * kK + k_off, a_u32);
        uint32_t const pk = spack[c >> 1] >> ((c & 1) * 16);
        uint32_t const sc0 = u8ToS2(pk);
        uint32_t const sc1 = u8ToS2(pk >> 8);
        uint32_t const* w0p = reinterpret_cast<uint32_t const*>(&w0_reg[c]);
        uint32_t const* w1p = reinterpret_cast<uint32_t const*>(&w1_reg[c]);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            uint32_t a0, a2, a1, a3;
            fp8x4ToBf16x4S2(w0p[j], sc0, a0, a2);
            fp8x4ToBf16x4S2(w1p[j], sc1, a1, a3);
            mmaM16n8k16Bf16(d0, d1, d2, d3, a0, a1, a2, a3, a_u32[2 * j], a_u32[2 * j + 1]);
        }
    }

    s_red[(warp * 8 + 2 * q) * 16 + r] = d0;
    s_red[(warp * 8 + 2 * q + 1) * 16 + r] = d1;
    s_red[(warp * 8 + 2 * q) * 16 + (r + 8)] = d2;
    s_red[(warp * 8 + 2 * q + 1) * 16 + (r + 8)] = d3;
    __syncthreads();

    if (tid < M * 4)
    {
        int const row = tid >> 2;
        int const col2 = (tid & 3) << 1;
        float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w)
        {
            g0 = addRn(g0, s_red[(w * 8 + row) * 16 + col2]);
            g1 = addRn(g1, s_red[(w * 8 + row) * 16 + col2 + 1]);
            u0 = addRn(u0, s_red[(w * 8 + row) * 16 + 8 + col2]);
            u1 = addRn(u1, s_red[(w * 8 + row) * 16 + 8 + col2 + 1]);
        }
        *reinterpret_cast<uint32_t*>(C + int64_t(row) * half_n + out_col0 + col2)
            = swigluBf16x2Exact(f32x2ToBf16x2(g0, g1), f32x2ToBf16x2(u0, u1), limit_f32, limit_bf16x2);
    }
}
} // namespace
#endif

void launchRouterSm103(__nv_bfloat16 const* x, __nv_bfloat16 const* weight, float* out, int rows, cudaStream_t stream)
{
#if defined(PLACEHOLDER_KERNELS)
    TLLM_THROW("The low-M router requires an SM103 build");
#else
    // Match the 16 BF16 K partitions of bf16_lowm_linear.
    launchPdl(routerKernel<5120, 16, 2>, 48, 512, 16 * 8 * 8 * sizeof(float), stream, rows, 384, x, weight, out);
#endif
}

void launchGateUpSm103(__nv_bfloat16 const* x, uint8_t const* weight, uint8_t const* scales, __nv_bfloat16* out,
    int rows, float limit, cudaStream_t stream)
{
#if defined(PLACEHOLDER_KERNELS)
    TLLM_THROW("The low-M gate-up kernel requires an SM103 build");
#else
    // MXFP8 has eight K partitions. Changing the split changes rounding before SwiGLU.
    launchPdl(gateUpKernel<5120, 8, 1>, 48, 256, 8 * 8 * 16 * sizeof(float), stream, rows, 384, limit, x, weight,
        scales, out);
#endif
}
} // namespace kernels::mhc::sm103

TRTLLM_NAMESPACE_END
