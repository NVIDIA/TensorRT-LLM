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

#include <cuda_runtime_api.h>

#include <algorithm>
#include <limits>
#include <numeric>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

constexpr std::uint32_t kWarpSize = 32;
//! 16-byte loads each lane keeps in flight before it stores them.
constexpr std::uint32_t kUnroll = 4;
constexpr std::uint32_t kVectorBytes = sizeof(uint4);

//! One warp copies `unit`. Each lane keeps kUnroll 16-byte loads in flight, then stores them to the destination, which
//! can be peer memory. The source is read once, so the loads are cache-streaming and do not displace other data in L2.
__device__ __forceinline__ void copyUnit(CopyUnit const& unit, std::uint32_t lane)
{
    if (((unit.src | unit.dst | unit.size) & (kVectorBytes - 1)) == 0)
    {
        auto const* s4 = reinterpret_cast<uint4 const*>(unit.src);
        auto* d4 = reinterpret_cast<uint4*>(unit.dst);
        auto const n4 = static_cast<std::uint32_t>(unit.size / kVectorBytes);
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
        return;
    }
    auto const* s1 = reinterpret_cast<char const*>(unit.src);
    auto* d1 = reinterpret_cast<char*>(unit.dst);
    for (std::uint32_t i = lane; i < unit.size; i += kWarpSize)
    {
        d1[i] = s1[i];
    }
}

//! One warp copies one unit, and the warps walk the units grid-stride. All lanes of a warp read the same unit. A warp
//! reads its next unit before it copies the current one, so the read overlaps the copy.
__global__ void __launch_bounds__(kCopyKernelThreads) copyKernel(CopyUnit const* __restrict__ plan, std::uint32_t units)
{
    std::uint32_t const lane = threadIdx.x % kWarpSize;
    std::uint32_t const warps = (gridDim.x * blockDim.x) / kWarpSize;
    std::uint32_t unit = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
    CopyUnit next = unit < units ? plan[unit] : CopyUnit{};
    for (; unit < units; unit += warps)
    {
        CopyUnit const current = next;
        next = unit + warps < units ? plan[unit + warps] : CopyUnit{};
        copyUnit(current, lane);
    }
}

//! Lets the calling thread make calls that another thread's CUDA graph capture in global mode refuses. Such a refusal
//! also invalidates that capture. The plan allocation and the upload from pageable memory are such calls, but they use
//! only the streams of the transport, which no capture uses.
class RelaxedCaptureMode
{
public:
    RelaxedCaptureMode() noexcept
    {
        (void) cuThreadExchangeStreamCaptureMode(&mMode);
    }

    ~RelaxedCaptureMode()
    {
        (void) cuThreadExchangeStreamCaptureMode(&mMode);
    }

    RelaxedCaptureMode(RelaxedCaptureMode const&) = delete;
    RelaxedCaptureMode& operator=(RelaxedCaptureMode const&) = delete;

private:
    CUstreamCaptureMode mMode{CU_STREAM_CAPTURE_MODE_RELAXED};
};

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

KernelPlan buildKernelPlan(CopySegments const& segments)
{
    KernelPlan plan;
    for (std::size_t i = 0; i < segments.sizes.size(); ++i)
    {
        for (std::uint64_t offset = 0; offset < segments.sizes[i]; offset += kCopyKernelMaxUnitBytes)
        {
            plan.push_back(CopyUnit{segments.srcs[i] + offset, segments.dsts[i] + offset,
                std::min<std::uint64_t>(kCopyKernelMaxUnitBytes, segments.sizes[i] - offset)});
        }
    }
    return plan;
}

std::uint32_t kernelCtas(std::uint32_t units, std::uint32_t maxCtas) noexcept
{
    std::uint32_t const needed = (units + kCopyKernelUnitsPerCta - 1) / kCopyKernelUnitsPerCta;
    return std::max<std::uint32_t>(1, std::min(needed, maxCtas));
}

std::string getCopyKernel(CUdevice device, CopyKernel* kernel)
{
    cudaFunction_t runtimeFunction = nullptr;
    cudaError_t const error = cudaGetFuncBySymbol(&runtimeFunction, reinterpret_cast<void const*>(&copyKernel));
    if (error != cudaSuccess)
    {
        return std::string("getting the SM copy kernel failed: ") + cudaGetErrorName(error);
    }
    kernel->function = reinterpret_cast<CUfunction>(runtimeFunction);
    int perSm = 0;
    CUresult result = cuDeviceGetAttribute(&perSm, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, device);
    kernel->sharedBytes = static_cast<std::uint32_t>(perSm / (kCopyKernelMaxCtasPerSm + 1) + 1);
    result = result == CUDA_SUCCESS ? cuFuncSetAttribute(kernel->function,
                 CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(kernel->sharedBytes))
                                    : result;
    if (result == CUDA_SUCCESS)
    {
        return {};
    }
    char const* name = "an unknown error";
    (void) cuGetErrorName(result, &name);
    return std::string("setting the shared memory of the SM copy kernel failed: ") + name;
}

CUresult createPlanPool(CUdevice device, CUmemoryPool* pool)
{
    CUmemPoolProps props{};
    props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    props.location.id = device;
    CUresult result = cuMemPoolCreate(pool, &props);
    // Keep every freed buffer. The pool then holds at most the plans in flight, 24 bytes for each unit. An allocation
    // on the upload stream must not wait for a free on the kernel stream (see enqueueCopyKernel).
    std::uint64_t keepAll = std::numeric_limits<std::uint64_t>::max();
    int noInternalDependencies = 0;
    result
        = result == CUDA_SUCCESS ? cuMemPoolSetAttribute(*pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &keepAll) : result;
    return result == CUDA_SUCCESS
        ? cuMemPoolSetAttribute(*pool, CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES, &noInternalDependencies)
        : result;
}

KernelLaunch enqueueCopyKernel(CopyKernel const& kernel, CUmemoryPool pool, KernelPlan const& plan,
    std::uint32_t maxCtas, CUstream uploadStream, CUstream stream) noexcept
{
    // A request has far fewer than 2^32 units of 32 KiB.
    auto units = static_cast<std::uint32_t>(plan.size());
    std::size_t bytes = plan.size() * sizeof(CopyUnit);
    RelaxedCaptureMode relaxed;
    CUdeviceptr buffer = 0;
    CUresult result = cuMemAllocFromPoolAsync(&buffer, bytes, pool, uploadStream);
    if (result != CUDA_SUCCESS)
    {
        return {result, "cuMemAllocFromPoolAsync"};
    }
    // The call reads `plan` before it returns, so the caller can free `plan` at once. Do not set
    // CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE: it breaks CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL.
    CUmemcpyAttributes attributes{};
    attributes.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL;
    attributes.srcLocHint.type = CU_MEM_LOCATION_TYPE_HOST;
    attributes.dstLocHint.type = CU_MEM_LOCATION_TYPE_DEVICE;
    auto source = reinterpret_cast<CUdeviceptr>(plan.data());
    std::size_t attributeIndex = 0;
    result = cuMemcpyBatchAsync(&buffer, &source, &bytes, 1, &attributes, &attributeIndex, 1, uploadStream);
    char const* failedCall = result == CUDA_SUCCESS ? nullptr : "cuMemcpyBatchAsync";
    CUevent uploaded = nullptr;
    if (failedCall == nullptr)
    {
        result = cuEventCreate(&uploaded, CU_EVENT_DISABLE_TIMING);
        result = result == CUDA_SUCCESS ? cuEventRecord(uploaded, uploadStream) : result;
        result = result == CUDA_SUCCESS ? cuStreamWaitEvent(stream, uploaded, 0) : result;
        failedCall = result == CUDA_SUCCESS ? nullptr : "the wait for the plan upload";
        if (uploaded != nullptr)
        {
            (void) cuEventDestroy(uploaded);
        }
    }
    if (failedCall == nullptr)
    {
        void* args[] = {&buffer, &units};
        // The driver API reports the error of this launch and leaves the per-thread error of the runtime untouched.
        result = cuLaunchKernel(kernel.function, kernelCtas(units, maxCtas), 1, 1, kCopyKernelThreads, 1, 1,
            kernel.sharedBytes, stream, args, nullptr);
        failedCall = result == CUDA_SUCCESS ? nullptr : "cuLaunchKernel";
    }
    if (failedCall != nullptr)
    {
        // After the upload in stream order.
        (void) cuMemFreeAsync(buffer, uploadStream);
        return {result, failedCall};
    }
    // A failed free only keeps the buffer in the pool. The copy is not affected.
    (void) cuMemFreeAsync(buffer, stream);
    return {};
}

} // namespace tensorrt_llm::executor::kv_cache::direct
