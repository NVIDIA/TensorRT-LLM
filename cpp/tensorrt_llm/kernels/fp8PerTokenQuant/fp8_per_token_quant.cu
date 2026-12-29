/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/kernels/fp8PerTokenQuant/fp8_per_token_quant.cuh"
#include "vectorized_fp8_per_token_quant_kernel.cuh"
#include "warp_fp8_per_token_quant_kernel.cuh"

#include <array>
#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

TRTLLM_NAMESPACE_BEGIN

namespace kernels
{
namespace
{

inline int getCachedDeviceSmMajor()
{
    constexpr int kMaxCudaDevices = 64;
    static std::array<std::atomic<int>, kMaxCudaDevices> cachedMajor{};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxCudaDevices)
    {
        return 0;
    }
    int major = cachedMajor[device].load(std::memory_order_relaxed);
    if (major == 0)
    {
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major > 0)
        {
            cachedMajor[device].store(major, std::memory_order_relaxed);
        }
        else
        {
            return 0;
        }
    }
    return major;
}

inline int selectVectorizedPerTokenBlockSize(int hidden_size)
{
    if (hidden_size <= 2048)
    {
        return 128;
    }
    if (hidden_size >= 16384 && getCachedDeviceSmMajor() >= 9)
    {
        return 512;
    }
    return 256;
}

} // namespace

template <typename T_IN>
void invokeVectorizedPerTokenFP8Quant(
    void* output, float* scales, T_IN const* input, int hidden_size, int64_t num_tokens, cudaStream_t stream)
{
    if (num_tokens <= 0)
    {
        return;
    }
    dim3 const grid(static_cast<unsigned>(num_tokens));
    int const block_size = selectVectorizedPerTokenBlockSize(hidden_size);
    auto launch = [&](auto block_tag)
    {
        constexpr int kBlockSize = decltype(block_tag)::value;
        dim3 const block(kBlockSize);
        vllm::dynamic_per_token_scaled_fp8_quant_kernel_strided<T_IN, c10::Float8_e4m3fn, kBlockSize>
            <<<grid, block, 0, stream>>>(static_cast<c10::Float8_e4m3fn*>(output), scales, input,
                /*scale_ub=*/nullptr, hidden_size,
                /*in_row_stride=*/static_cast<int64_t>(hidden_size),
                /*out_row_stride=*/static_cast<int64_t>(hidden_size));
    };
    switch (block_size)
    {
    case 128: launch(std::integral_constant<int, 128>{}); break;
    case 512: launch(std::integral_constant<int, 512>{}); break;
    default: launch(std::integral_constant<int, 256>{}); break;
    }
}

template <typename T_IN>
void invokeWarpPerTokenFP8Quant(void* output, float* scales, T_IN const* input, int hiddenSize, int64_t numTokens,
    bool enablePdl, cudaStream_t stream)
{
    if (numTokens <= 0)
    {
        return;
    }
    constexpr int kVectorElements = 16 / sizeof(T_IN);
    if (hiddenSize % kVectorElements != 0 || reinterpret_cast<uintptr_t>(input) % 16 != 0
        || reinterpret_cast<uintptr_t>(output) % kVectorElements != 0)
    {
        invokeVectorizedPerTokenFP8Quant(output, scales, input, hiddenSize, numTokens, stream);
        return;
    }
    dim3 const grid(
        static_cast<unsigned>((numTokens + detail::kFp8QuantRowsPerBlock - 1) / detail::kFp8QuantRowsPerBlock));
    dim3 const block(detail::kFp8QuantBlockSize);
    size_t const dynamicSmemBytes = static_cast<size_t>(detail::kFp8QuantRowsPerBlock) * hiddenSize * sizeof(T_IN);
    bool const useSmem = hiddenSize > 0 && hiddenSize < detail::kFp8QuantWarpSmemMaxHiddenSize
        && dynamicSmemBytes <= detail::kFp8QuantMaxDefaultDynamicSmemBytes;
    if (useSmem)
    {
        tensorrt_llm::common::launchWithPdl("warpPerTokenFp8Quant", enablePdl,
            enablePdl ? detail::warpPerTokenFp8QuantKernel<T_IN, true, true>
                      : detail::warpPerTokenFp8QuantKernel<T_IN, false, true>,
            grid, block, dynamicSmemBytes, stream, static_cast<uint8_t*>(output), scales, input, hiddenSize, numTokens);
    }
    else
    {
        tensorrt_llm::common::launchWithPdl("warpPerTokenFp8Quant", enablePdl,
            enablePdl ? detail::warpPerTokenFp8QuantKernel<T_IN, true, false>
                      : detail::warpPerTokenFp8QuantKernel<T_IN, false, false>,
            grid, block, 0, stream, static_cast<uint8_t*>(output), scales, input, hiddenSize, numTokens);
    }
}

template void invokeWarpPerTokenFP8Quant<__nv_bfloat16>(
    void*, float*, __nv_bfloat16 const*, int, int64_t, bool, cudaStream_t);
template void invokeWarpPerTokenFP8Quant<half>(void*, float*, half const*, int, int64_t, bool, cudaStream_t);
template void invokeWarpPerTokenFP8Quant<float>(void*, float*, float const*, int, int64_t, bool, cudaStream_t);

template void invokeVectorizedPerTokenFP8Quant<__nv_bfloat16>(
    void*, float*, __nv_bfloat16 const*, int, int64_t, cudaStream_t);
template void invokeVectorizedPerTokenFP8Quant<half>(void*, float*, half const*, int, int64_t, cudaStream_t);
template void invokeVectorizedPerTokenFP8Quant<float>(void*, float*, float const*, int, int64_t, cudaStream_t);

} // namespace kernels

TRTLLM_NAMESPACE_END
