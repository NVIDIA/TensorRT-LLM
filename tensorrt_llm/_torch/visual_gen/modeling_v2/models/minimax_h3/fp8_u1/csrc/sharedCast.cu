// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "conversion.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
TRTLLM_VG_NAMESPACE_BEGIN

namespace
{
template <int Mode>
__global__ void h3CastVec8(float* output, __nv_bfloat16 const* input, int64_t count)
{
    int64_t const first = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    int64_t const stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    int64_t const vectors = count / 8;
    for (int64_t v = first; v < vectors; v += stride)
    {
        int64_t const base = v * 8;
        if constexpr (Mode == 0)
        {
            // Scalar intrinsic control in the SAME Vec8 ownership/grid scaffold.
#pragma unroll
            for (int j = 0; j < 8; ++j)
                output[base + j] = __bfloat162float(input[base + j]);
        }
        else
        {
            uint4 raw = *reinterpret_cast<uint4 const*>(input + base);
            auto const* pair = reinterpret_cast<__nv_bfloat162 const*>(&raw);
            float2 p0 = __bfloat1622float2(pair[0]);
            float2 p1 = __bfloat1622float2(pair[1]);
            float2 p2 = __bfloat1622float2(pair[2]);
            float2 p3 = __bfloat1622float2(pair[3]);
            *reinterpret_cast<float4*>(output + base) = make_float4(p0.x, p0.y, p1.x, p1.y);
            *reinterpret_cast<float4*>(output + base + 4) = make_float4(p2.x, p2.y, p3.x, p3.y);
        }
    }
    // The same scalar intrinsic handles all0..7 tail elements; no OOB vectorload.
    for (int64_t i = vectors * 8 + first; i < count; i += stride)
        output[i] = __bfloat162float(input[i]);
}

} // namespace

cudaError_t castAttributes(cudaFuncAttributes* attr, int64_t mode)
{
    if (mode == 0)
        return cudaFuncGetAttributes(attr, h3CastVec8<0>);
    return cudaFuncGetAttributes(attr, h3CastVec8<1>);
}

cudaError_t launchCast(
    void const* input, float* output, int64_t count, int64_t mode, int64_t blocks, int64_t threads, cudaStream_t stream)
{
    auto in = static_cast<__nv_bfloat16 const*>(input);
    if (mode == 0)
        h3CastVec8<0><<<blocks, threads, 0, stream>>>(output, in, count);
    else
        h3CastVec8<1><<<blocks, threads, 0, stream>>>(output, in, count);
    return cudaGetLastError();
}

TRTLLM_VG_NAMESPACE_END
