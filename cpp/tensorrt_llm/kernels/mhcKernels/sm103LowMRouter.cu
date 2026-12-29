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
    // Only the PDL path selects these kernels. Each CTA waits before loading its inputs.
    attr.val.programmaticStreamSerializationAllowed = true;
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
        {
            // Keep subnormal partial sums when normal warp totals cancel under fast math.
            float const partial = s_red[(w * 8 + row) * 8 + col];
            asm("add.rn.f32 %0, %0, %1;" : "+f"(sum) : "f"(partial));
        }
        C[int64_t(row) * N + n0 + col] = sum;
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
} // namespace kernels::mhc::sm103

TRTLLM_NAMESPACE_END
