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

//! One warp copies `size` bytes from `src` to `dst`. Each lane keeps kUnroll 16-byte loads in flight, then stores them
//! to the destination, which can be peer memory. The source is read once, so the loads are cache-streaming and do not
//! displace other data in L2.
__device__ __forceinline__ void copyUnit(std::uint64_t src, std::uint64_t dst, std::uint64_t size, std::uint32_t lane)
{
    if (((src | dst | size) & (kVectorBytes - 1)) == 0)
    {
        auto const* s4 = reinterpret_cast<uint4 const*>(src);
        auto* d4 = reinterpret_cast<uint4*>(dst);
        auto const n4 = static_cast<std::uint32_t>(size / kVectorBytes);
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
    auto const* s1 = reinterpret_cast<char const*>(src);
    auto* d1 = reinterpret_cast<char*>(dst);
    for (std::uint32_t i = lane; i < size; i += kWarpSize)
    {
        d1[i] = s1[i];
    }
}

//! `plan` holds the `units` source addresses, then the destination addresses, then the sizes. One warp copies one
//! unit, and the warps walk the units grid-stride. All lanes of a warp read the same descriptor. A warp reads its next
//! descriptor before it copies the current unit, so the read overlaps the copy.
__global__ void __launch_bounds__(kCopyKernelThreads)
    copyKernel(std::uint64_t const* __restrict__ plan, std::uint32_t units)
{
    std::uint64_t const* const srcs = plan;
    std::uint64_t const* const dsts = srcs + units;
    std::uint64_t const* const sizes = dsts + units;
    std::uint32_t const lane = threadIdx.x % kWarpSize;
    std::uint32_t const warps = (gridDim.x * blockDim.x) / kWarpSize;
    std::uint32_t unit = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
    std::uint64_t src = 0;
    std::uint64_t dst = 0;
    std::uint64_t size = 0;
    if (unit < units)
    {
        src = srcs[unit];
        dst = dsts[unit];
        size = sizes[unit];
    }
    for (; unit < units; unit += warps)
    {
        std::uint32_t const next = unit + warps;
        std::uint64_t const nextSrc = next < units ? srcs[next] : 0;
        std::uint64_t const nextDst = next < units ? dsts[next] : 0;
        std::uint64_t const nextSize = next < units ? sizes[next] : 0;
        copyUnit(src, dst, size, lane);
        src = nextSrc;
        dst = nextDst;
        size = nextSize;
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
            plan.srcs.push_back(segments.srcs[i] + offset);
            plan.dsts.push_back(segments.dsts[i] + offset);
            plan.sizes.push_back(std::min<std::uint64_t>(kCopyKernelMaxUnitBytes, segments.sizes[i] - offset));
        }
    }
    return plan;
}

std::uint32_t kernelCtas(std::uint32_t units, std::uint32_t maxCtas) noexcept
{
    std::uint32_t const needed = (units + kCopyKernelUnitsPerCta - 1) / kCopyKernelUnitsPerCta;
    return std::max<std::uint32_t>(1, std::min(needed, maxCtas));
}

CUresult getCopyKernel(CUdevice device, CopyKernel* kernel)
{
    cudaFunction_t runtimeFunction = nullptr;
    if (cudaGetFuncBySymbol(&runtimeFunction, reinterpret_cast<void const*>(&copyKernel)) != cudaSuccess)
    {
        return CUDA_ERROR_NOT_FOUND;
    }
    kernel->function = reinterpret_cast<CUfunction>(runtimeFunction);
    int perSm = 0;
    CUresult const result
        = cuDeviceGetAttribute(&perSm, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, device);
    if (result != CUDA_SUCCESS)
    {
        return result;
    }
    kernel->sharedBytes = static_cast<std::uint32_t>(perSm / 3 + 1);
    return cuFuncSetAttribute(
        kernel->function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(kernel->sharedBytes));
}

CUresult createPlanPool(CUdevice device, CUmemoryPool* pool)
{
    CUmemPoolProps props{};
    props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    props.location.id = device;
    CUresult result = cuMemPoolCreate(pool, &props);
    if (result != CUDA_SUCCESS)
    {
        return result;
    }
    // Keep every freed buffer. Never let an allocation on the upload stream wait for a free on the kernel stream: take
    // a new buffer instead.
    std::uint64_t keepAll = std::numeric_limits<std::uint64_t>::max();
    int noInternalDependencies = 0;
    result = cuMemPoolSetAttribute(*pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &keepAll);
    result = result == CUDA_SUCCESS
        ? cuMemPoolSetAttribute(*pool, CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES, &noInternalDependencies)
        : result;
    if (result != CUDA_SUCCESS)
    {
        (void) cuMemPoolDestroy(*pool);
    }
    return result;
}

KernelLaunch enqueueCopyKernel(CopyKernel const& kernel, CUmemoryPool pool, KernelPlan const& plan,
    std::uint32_t maxCtas, CUstream uploadStream, CUstream stream) noexcept
{
    // A request has far fewer than 2^32 units of 32 KiB.
    auto units = static_cast<std::uint32_t>(plan.sizes.size());
    std::size_t const arrayBytes = units * sizeof(std::uint64_t);
    RelaxedCaptureMode relaxed;
    CUdeviceptr buffer = 0;
    CUresult result = cuMemAllocFromPoolAsync(&buffer, 3 * arrayBytes, pool, uploadStream);
    if (result != CUDA_SUCCESS)
    {
        return {result, "cuMemAllocFromPoolAsync", false};
    }
    // The buffer holds the sources, then the destinations, then the sizes.
    char const* failedCall = nullptr;
    std::uint64_t const* const arrays[] = {plan.srcs.data(), plan.dsts.data(), plan.sizes.data()};
    for (std::size_t i = 0; i < 3 && failedCall == nullptr; ++i)
    {
        result = cuMemcpyHtoDAsync(buffer + i * arrayBytes, arrays[i], arrayBytes, uploadStream);
        failedCall = result == CUDA_SUCCESS ? nullptr : "cuMemcpyHtoDAsync";
    }
    // The kernel waits for the upload. The upload does not wait for the earlier copies on `stream`.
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
        return {result, failedCall, false};
    }
    result = cuMemFreeAsync(buffer, stream);
    return {result, result == CUDA_SUCCESS ? nullptr : "cuMemFreeAsync", true};
}

} // namespace tensorrt_llm::executor::kv_cache::direct
