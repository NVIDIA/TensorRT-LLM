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

#include "minimax_m3/csrc/m31/routerFoldSm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cuda_fp8.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{
namespace
{

constexpr int kThreads = 256;
constexpr int kSlices = 4;

// kSlices CTAs per row (blockIdx.y), each a strided share of the row: the activation in groups of 16 E4M3 values (half
// a scale block), then the residual in groups of 8.
__global__ void __launch_bounds__(kThreads)
    routerFoldOperandKernel(uint8_t const* __restrict__ q, uint8_t const* __restrict__ sf,
        __nv_bfloat16 const* __restrict__ residual, __nv_bfloat16* __restrict__ out, int width, int hidden)
{
    int const r = blockIdx.x;
    int const scaleColTiles = (width / 32 + 3) / 4;
    __nv_bfloat16* outRow = out + static_cast<int64_t>(r) * (width + hidden);
    for (int g = blockIdx.y * kThreads + threadIdx.x; g < width / 16; g += kThreads * kSlices)
    {
        int const c0 = g * 16;
        int const blk = c0 / 32;
        int64_t const idx = (static_cast<int64_t>(r / 128) * scaleColTiles + blk / 4) * 512 + (r % 32) * 16
            + ((r % 128) / 32) * 4 + (blk % 4);
        float const scale = ldexpf(1.0f, static_cast<int>(sf[idx]) - 127);
        uint4 const raw = *reinterpret_cast<uint4 const*>(q + static_cast<int64_t>(r) * width + c0);
        uint8_t const* bytes = reinterpret_cast<uint8_t const*>(&raw);
        __align__(16) __nv_bfloat16 v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            __nv_fp8_e4m3 e;
            e.__x = bytes[i];
            v[i] = __float2bfloat16_rn(__fmul_rn(static_cast<float>(e), scale));
        }
        uint4* dst = reinterpret_cast<uint4*>(outRow + c0);
        dst[0] = reinterpret_cast<uint4 const*>(v)[0];
        dst[1] = reinterpret_cast<uint4 const*>(v)[1];
    }
    __nv_bfloat16 const* resRow = residual + static_cast<int64_t>(r) * hidden;
    for (int g = blockIdx.y * kThreads + threadIdx.x; g < hidden / 8; g += kThreads * kSlices)
    {
        *reinterpret_cast<uint4*>(outRow + width + g * 8) = *reinterpret_cast<uint4 const*>(resRow + g * 8);
    }
}

} // namespace

cudaError_t invokeRouterFoldOperand(uint8_t const* q, uint8_t const* sf, __nv_bfloat16 const* residual,
    __nv_bfloat16* out, int numRows, int width, int hidden, cudaStream_t stream)
{
    if (numRows <= 0)
    {
        return cudaSuccess;
    }
    if (width % 32 != 0 || hidden % 8 != 0)
    {
        return cudaErrorInvalidValue;
    }
    routerFoldOperandKernel<<<dim3(numRows, kSlices), kThreads, 0, stream>>>(q, sf, residual, out, width, hidden);
    return cudaGetLastError();
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
