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

#include <algorithm>
#include <numeric>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

constexpr std::uint32_t kWarpSize = 32;
//! 16-byte loads each lane keeps in flight before it stores them.
constexpr std::uint32_t kUnroll = 4;
constexpr std::uint32_t kVectorBytes = sizeof(uint4);

//! One warp copies one plan unit, and the warps walk the units grid-stride. Each lane keeps kUnroll 16-byte loads in
//! flight, then stores them to the destination, which can be peer memory. The source is read once, so the loads are
//! cache-streaming and do not displace other data in L2. All lanes of a warp read the same plan entry.
__global__ void __launch_bounds__(kCopyKernelThreads) copyKernel(KernelPlan const __grid_constant__ plan)
{
    std::uint32_t const lane = threadIdx.x % kWarpSize;
    std::uint32_t const warps = (gridDim.x * blockDim.x) / kWarpSize;
    for (std::uint32_t unit = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize; unit < plan.units; unit += warps)
    {
        auto const* src = reinterpret_cast<char const*>(plan.srcs[unit]);
        auto* dst = reinterpret_cast<char*>(plan.dsts[unit]);
        std::uint32_t const size = plan.sizes[unit];
        if (((plan.srcs[unit] | plan.dsts[unit] | size) & (kVectorBytes - 1)) == 0)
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
                    v[u] = __ldcs(s4 + i + u * kWarpSize);
                }
#pragma unroll
                for (std::uint32_t u = 0; u < kUnroll; ++u)
                {
                    d4[i + u * kWarpSize] = v[u];
                }
            }
            for (; i < n4; i += kWarpSize)
            {
                d4[i] = __ldcs(s4 + i);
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

CopySegments coalesce(std::vector<CopyPiece> const& pieces)
{
    CopySegments segments;
    CopyPiece const* previous = nullptr;
    for (auto const& piece : pieces)
    {
        if (piece.size == 0)
        {
            continue;
        }
        std::size_t const last = segments.sizes.size() - 1;
        // Sizes are far below 2^63, so the sums cannot overflow.
        if (previous != nullptr && piece.srcRegion == previous->srcRegion && piece.dstRegion == previous->dstRegion
            && segments.srcs[last] + segments.sizes[last] == piece.src
            && segments.dsts[last] + segments.sizes[last] == piece.dst
            && segments.sizes[last] + piece.size <= kMaxCoalescedBytes)
        {
            segments.sizes[last] += piece.size;
        }
        else
        {
            segments.srcs.push_back(piece.src);
            segments.dsts.push_back(piece.dst);
            segments.sizes.push_back(piece.size);
        }
        previous = &piece;
    }
    return segments;
}

CopyPath chooseCopyPath(DirectPeerCopyMethod method, std::uint64_t copyEngineMinBytes, CopySegments const& segments)
{
    if (segments.sizes.empty() || method == DirectPeerCopyMethod::kCOPY_ENGINE)
    {
        return CopyPath::kCopyEngine;
    }
    if (method == DirectPeerCopyMethod::kSM_KERNEL)
    {
        return CopyPath::kSmKernel;
    }
    std::uint64_t const total = std::accumulate(segments.sizes.begin(), segments.sizes.end(), std::uint64_t{0});
    return total / segments.sizes.size() >= copyEngineMinBytes ? CopyPath::kCopyEngine : CopyPath::kSmKernel;
}

std::vector<KernelPlan> buildKernelPlans(CopySegments const& segments)
{
    std::vector<KernelPlan> plans;
    for (std::size_t i = 0; i < segments.sizes.size(); ++i)
    {
        for (std::uint64_t offset = 0; offset < segments.sizes[i]; offset += kCopyKernelMaxUnitBytes)
        {
            if (plans.empty() || plans.back().units == kKernelPlanUnits)
            {
                plans.emplace_back();
            }
            auto& plan = plans.back();
            plan.srcs[plan.units] = segments.srcs[i] + offset;
            plan.dsts[plan.units] = segments.dsts[i] + offset;
            plan.sizes[plan.units] = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(kCopyKernelMaxUnitBytes, segments.sizes[i] - offset));
            ++plan.units;
        }
    }
    return plans;
}

std::uint32_t kernelCtas(std::uint32_t units, std::uint32_t maxCtas) noexcept
{
    std::uint32_t const bound = maxCtas == 0 ? kDefaultSmKernelMaxCtas : maxCtas;
    std::uint32_t const needed = (units + kCopyKernelUnitsPerCta - 1) / kCopyKernelUnitsPerCta;
    return std::max<std::uint32_t>(1, std::min(needed, bound));
}

cudaError_t getCopyKernel(CUfunction* function)
{
    cudaFunction_t runtimeFunction = nullptr;
    cudaError_t const error = cudaGetFuncBySymbol(&runtimeFunction, reinterpret_cast<void const*>(&copyKernel));
    *function = reinterpret_cast<CUfunction>(runtimeFunction);
    return error;
}

CUresult launchCopyKernel(CUfunction function, KernelPlan const& plan, std::uint32_t maxCtas, CUstream stream) noexcept
{
    void* args[] = {const_cast<KernelPlan*>(&plan)};
    // The driver API reports the error of this launch and leaves the per-thread error of the runtime untouched.
    return cuLaunchKernel(
        function, kernelCtas(plan.units, maxCtas), 1, 1, kCopyKernelThreads, 1, 1, 0, stream, args, nullptr);
}

} // namespace tensorrt_llm::executor::kv_cache::direct
