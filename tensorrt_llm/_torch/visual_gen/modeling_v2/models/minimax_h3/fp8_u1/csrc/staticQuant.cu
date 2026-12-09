// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "conversion.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
TRTLLM_VG_NAMESPACE_BEGIN

namespace
{
constexpr int kCtaSize = 256;
constexpr int kVecSize = 8;
constexpr int kPairsPerVec = 4;

__device__ __forceinline__ float2 mulPairRn(float2 value, float factor)
{
    // Each b64 low/high word is the corresponding original FP32 component.
    // No .ftz, no intervening FP16/BF16 round, no changed F8 conversion.
    float lo, hi;
    asm("{ .reg .b64 a, b, c;\n"
        "  mov.b64 a, {%2, %3};\n"
        "  mov.b64 b, {%4, %4};\n"
        "  mul.rn.f32x2 c, a, b;\n"
        "  mov.b64 {%0, %1}, c;\n"
        "}"
        : "=f"(lo), "=f"(hi)
        : "f"(value.x), "f"(value.y), "f"(factor));
    return make_float2(lo, hi);
}

// mode0: copied native scalar arithmetic; mode1: same 1/s + packed RN;
// mode2: packed RN with an independently qualified immutable GPU RN factor.
template <int Mode>
__global__ void h3QuantVec8(
    __nv_fp8_e4m3* output, float const* inputScale, float const* inputFactor, __nv_bfloat16 const* input, int64_t numel)
{
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    float factor;
    if constexpr (Mode == 2)
    {
        factor = inputFactor[0];
    }
    else
    {
        float const s = inputScale[0];
        factor = 1.0f / s;
    }
    int64_t const vecElements = numel / kVecSize;
    int64_t const stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t vi = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x; vi < vecElements; vi += stride)
    {
        int64_t const base = vi * kVecSize;
        float4 raw = *reinterpret_cast<float4 const*>(input + base);
        __nv_bfloat162 const* pairs = reinterpret_cast<__nv_bfloat162 const*>(&raw);
        __nv_fp8x2_storage_t fp8_pairs[kPairsPerVec];
#pragma unroll
        for (int p = 0; p < kPairsPerVec; ++p)
        {
            float2 f2 = __bfloat1622float2(pairs[p]);
            if constexpr (Mode == 0)
            {
                f2.x *= factor;
                f2.y *= factor;
            }
            else
            {
                f2 = mulPairRn(f2, factor);
            }
            fp8_pairs[p] = __nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint2*>(output + base) = *reinterpret_cast<uint2 const*>(fp8_pairs);
    }
    int64_t const tailStart = vecElements * kVecSize;
    for (int64_t i = tailStart + threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x; i < numel; i += stride)
    {
        output[i] = __nv_fp8_e4m3(static_cast<float>(input[i]) * factor);
    }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <bool ExactRN>
__global__ void h3QuantFactor(float* output, float const* scales, int64_t count)
{
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    int64_t i = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (i < count)
    {
        if constexpr (ExactRN)
        {
            float factor;
            asm("div.rn.f32 %0, %1, %2;" : "=f"(factor) : "f"(1.0f), "f"(scales[i]));
            output[i] = factor;
        }
        else
        {
            output[i] = 1.0f / scales[i];
        }
    }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

cudaLaunchConfig_t launchConfig(int64_t blocks, cudaStream_t stream, bool pdl, cudaLaunchAttribute* attr)
{
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned>(blocks));
    config.blockDim = dim3(kCtaSize);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    attr->id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr->val.programmaticStreamSerializationAllowed = pdl;
    config.numAttrs = 1;
    config.attrs = attr;
    return config;
}

} // namespace

cudaError_t quantAttributes(cudaFuncAttributes* attr, int64_t mode)
{
    if (mode == 0)
        return cudaFuncGetAttributes(attr, h3QuantVec8<0>);
    if (mode == 1)
        return cudaFuncGetAttributes(attr, h3QuantVec8<1>);
    return cudaFuncGetAttributes(attr, h3QuantVec8<2>);
}

cudaError_t launchQuant(void const* input, float const* scale, float const* factor, void* output, int64_t count,
    int64_t mode, bool pdl, int64_t blocks, int64_t threads, cudaStream_t stream)
{
    cudaLaunchAttribute attr{};
    auto config = launchConfig(blocks, stream, pdl, &attr);
    config.blockDim = dim3(static_cast<unsigned>(threads));
    auto in = static_cast<__nv_bfloat16 const*>(input);
    auto out = static_cast<__nv_fp8_e4m3*>(output);
    if (mode == 0)
        return cudaLaunchKernelEx(&config, h3QuantVec8<0>, out, scale, factor, in, count);
    if (mode == 1)
        return cudaLaunchKernelEx(&config, h3QuantVec8<1>, out, scale, factor, in, count);
    return cudaLaunchKernelEx(&config, h3QuantVec8<2>, out, scale, factor, in, count);
}

cudaError_t launchFactors(
    float const* scales, float* output, int64_t count, bool exactRn, bool pdl, cudaStream_t stream)
{
    cudaLaunchAttribute attr{};
    auto config = launchConfig((count + kCtaSize - 1) / kCtaSize, stream, pdl, &attr);
    if (exactRn)
        return cudaLaunchKernelEx(&config, h3QuantFactor<true>, output, scales, count);
    return cudaLaunchKernelEx(&config, h3QuantFactor<false>, output, scales, count);
}

TRTLLM_VG_NAMESPACE_END
