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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyKernel.h"

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

//! 16-byte loads each lane keeps in flight before it stores them.
constexpr std::uint32_t kUnroll = 4;
constexpr std::uint32_t kVectorBytes = sizeof(uint4);
//! A unit takes the 16-byte path when its source, destination and size have none of these bits set.
constexpr std::uintptr_t kVectorAlignMask = kVectorBytes - 1;

__device__ __forceinline__ uint4 loadStreaming(uint4 const* p)
{
    // The source is read once: a cache-streaming load keeps it from displacing other data in L2.
    return __ldcs(p);
}

//! One warp copies one plan unit, and the warps walk the units grid-stride. Each lane keeps kUnroll 16-byte loads in
//! flight, then stores them to the destination, which can be peer memory. The warp loads the plan entry of its next
//! unit before it copies the current unit, so the two latencies overlap.
__global__ void __launch_bounds__(kCopyKernelThreads) copyKernel(std::uint64_t const* __restrict__ srcs,
    std::uint64_t const* __restrict__ dsts, std::uint32_t const* __restrict__ sizes, std::uint32_t n)
{
    std::uint32_t const lane = threadIdx.x % kWarpSize;
    std::uint32_t const warps = (gridDim.x * blockDim.x) / kWarpSize;
    std::uint32_t unit = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
    if (unit >= n)
    {
        return;
    }
    std::uint64_t nextSrc = srcs[unit];
    std::uint64_t nextDst = dsts[unit];
    std::uint32_t nextSize = sizes[unit];
    for (; unit < n; unit += warps)
    {
        auto const* src = reinterpret_cast<char const*>(nextSrc);
        auto* dst = reinterpret_cast<char*>(nextDst);
        std::uint32_t const size = nextSize;
        std::uint32_t const next = unit + warps;
        if (next < n)
        {
            nextSrc = srcs[next];
            nextDst = dsts[next];
            nextSize = sizes[next];
        }
        auto const alignment = reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)
            | static_cast<std::uintptr_t>(size);
        if ((alignment & kVectorAlignMask) == 0U)
        {
            auto const* s4 = reinterpret_cast<uint4 const*>(src);
            auto* d4 = reinterpret_cast<uint4*>(dst);
            std::uint32_t const n4 = size / kVectorBytes;
            std::uint32_t i = lane;
            for (; i + (kUnroll - 1) * kWarpSize < n4; i += kUnroll * kWarpSize)
            {
                uint4 v[kUnroll];
#pragma unroll
                for (std::uint32_t u = 0; u < kUnroll; ++u)
                {
                    v[u] = loadStreaming(s4 + i + u * kWarpSize);
                }
#pragma unroll
                for (std::uint32_t u = 0; u < kUnroll; ++u)
                {
                    d4[i + u * kWarpSize] = v[u];
                }
            }
            for (; i < n4; i += kWarpSize)
            {
                d4[i] = loadStreaming(s4 + i);
            }
        }
        else
        {
            for (std::uint32_t i = lane; i < size; i += kWarpSize)
            {
                dst[i] = src[i];
            }
        }
    }
}

} // namespace

cudaError_t getCopyKernel(CUfunction* function)
{
    cudaFunction_t runtimeFunction = nullptr;
    cudaError_t const error = cudaGetFuncBySymbol(&runtimeFunction, reinterpret_cast<void const*>(&copyKernel));
    *function = reinterpret_cast<CUfunction>(runtimeFunction);
    return error;
}

CUresult launchCopyKernel(
    CUfunction function, CUdeviceptr plan, std::uint32_t units, std::uint32_t ctas, CUstream stream)
{
    if (units == 0)
    {
        return CUDA_SUCCESS;
    }
    auto const layout = copyPlanLayout(units);
    auto const* srcs = reinterpret_cast<std::uint64_t const*>(plan);
    auto const* dsts = reinterpret_cast<std::uint64_t const*>(plan + layout.dsts);
    auto const* sizes = reinterpret_cast<std::uint32_t const*>(plan + layout.sizes);
    void* args[] = {&srcs, &dsts, &sizes, &units};
    // The driver API reports the error of this launch and leaves the per-thread error of the runtime untouched.
    return cuLaunchKernel(function, ctas, 1, 1, kCopyKernelThreads, 1, 1, 0, stream, args, nullptr);
}

} // namespace tensorrt_llm::executor::kv_cache::direct
