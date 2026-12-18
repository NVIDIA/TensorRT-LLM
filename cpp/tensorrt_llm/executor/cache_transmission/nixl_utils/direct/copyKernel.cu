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

#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyKernel.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <limits>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

constexpr std::uint32_t kWarpSize = 32;
constexpr std::uint32_t kVectorBytes = sizeof(uint4);
constexpr unsigned kAllLanes = 0xffffffffU;

//! Both kernels copy a unit whose source, destination and size are multiples of 16 bytes in 16-byte vectors.
__device__ __forceinline__ bool isAligned(CopyUnit const& unit)
{
    return ((unit.src | unit.dst | unit.size) % kVectorBytes) == 0;
}

// The register kernel.

constexpr std::uint32_t kRegisterThreads = 512;
//! 16-byte loads each lane keeps in flight before it stores them.
constexpr std::uint32_t kUnroll = 4;

//! One warp copies `unit`. For an aligned unit, each lane keeps kUnroll 16-byte loads in flight, then stores them to
//! the destination, which can be peer memory. The source is read once, so the loads are cache-streaming and do not
//! displace other data in L2. A unit that is not aligned is copied byte by byte.
__device__ __forceinline__ void copyUnit(CopyUnit const& unit, std::uint32_t lane)
{
    if (isAligned(unit))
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

//! The register kernel. One warp copies one unit, and the warps walk the units grid-stride. All lanes of a warp read
//! the same unit. A warp reads its next unit before it copies the current one, so the read overlaps the copy.
__global__ void __launch_bounds__(kRegisterThreads)
    registerCopyKernel(CopyUnit const* __restrict__ plan, std::uint32_t units)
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

// The TMA-load ring kernel.

//! Its bulk loads, mbarriers and proxy fence need compute capability 9.0.
constexpr int kRingMinComputeMajor = 9;
constexpr std::uint32_t kRingWarps = 8;
constexpr std::uint32_t kRingThreads = kRingWarps * kWarpSize;
//! Each warp copies through a ring of kSlots shared-memory slots. While the warp stores one slot to the destination,
//! bulk loads fill the other kSlots - 1 slots.
constexpr std::uint32_t kSlots = 3;
constexpr std::uint32_t kSlotBytes = 4U << 10;
//! 16-byte vectors that each lane stores from a full slot.
constexpr std::uint32_t kVectorsPerLane = kSlotBytes / kVectorBytes / kWarpSize;

static_assert(kSlotBytes % (kVectorBytes * kWarpSize) == 0, "a full slot gives every lane the same vectors");

//! The ring of one warp in shared memory.
struct Ring
{
    //! Bulk loads need 16-byte aligned shared memory.
    alignas(16) std::uint8_t data[kSlots][kSlotBytes];
    //! The mbarrier of each slot. It completes a phase when the bulk load into the slot is done.
    std::uint64_t full[kSlots];
    //! The destination and the size of the part in each slot. Lane 0 writes them.
    std::uint64_t dst[kSlots];
    std::uint32_t bytes[kSlots];
};

//! The rings of all warps, about 96 KiB. Two CTAs fit on an SM of 228 KiB. One CTA fits the 99 KiB limit of a block
//! on compute capability 12.x.
constexpr auto kRingSharedBytes = static_cast<std::uint32_t>(kRingWarps * sizeof(Ring));

//! The device code of the TMA-load ring kernel exists only for sm_90 and newer (kRingMinComputeMajor).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

__device__ __forceinline__ std::uint32_t sharedAddress(void const* pointer)
{
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(pointer));
}

//! A barrier that completes when one thread arrives and its bulk load has written the bytes that the thread expects.
__device__ __forceinline__ void initBarrier(std::uint64_t* barrier)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sharedAddress(barrier)), "r"(1U) : "memory");
}

//! Makes the initialized barriers visible to the bulk loads, which use the async proxy.
__device__ __forceinline__ void fenceBarrierInit()
{
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

//! Orders the earlier reads of shared memory by this warp before the next bulk load into it.
__device__ __forceinline__ void fenceProxyAsync()
{
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

//! Loads `bytes` from global `src` into shared `slot`. The barrier completes its phase when the bytes arrive.
__device__ __forceinline__ void bulkLoad(void* slot, std::uint64_t src, std::uint32_t bytes, std::uint64_t* barrier)
{
    std::uint32_t const bar = sharedAddress(barrier);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     sharedAddress(slot)),
                 "l"(src), "r"(bytes), "r"(bar)
                 : "memory");
}

//! Waits until `barrier` completes its phase of parity `parity`.
__device__ __forceinline__ void waitBarrier(std::uint64_t* barrier, std::uint32_t parity)
{
    std::uint32_t const bar = sharedAddress(barrier);
    std::uint32_t done = 0;
    while (done == 0)
    {
        asm volatile(
            "{\n\t.reg .pred p;\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
            "selp.b32 %0, 1, 0, p;\n\t}"
            : "=r"(done)
            : "r"(bar), "r"(parity)
            : "memory");
    }
}

//! A part of a plan unit that fits in one slot.
struct Part
{
    std::uint64_t src;
    std::uint64_t dst;
    std::uint32_t bytes;
};

//! Walks the aligned units of one warp (first, first + stride, ...) in parts of at most kSlotBytes. The walk reads the
//! descriptor of the next unit when it starts a unit, so the read is done before the walk needs it.
class PartWalk
{
public:
    __device__ PartWalk(CopyUnit const* plan, std::uint32_t units, std::uint32_t first, std::uint32_t stride)
        : mPlan{plan}
        , mUnits{units}
        , mStride{stride}
        , mNextIndex{first}
    {
        readNext();
    }

    //! The next part, or false when the warp has no more.
    __device__ bool next(Part& part)
    {
        while (mOffset == mUnit.size)
        {
            if (mNextIndex >= mUnits)
            {
                return false;
            }
            bool const aligned = isAligned(mNext);
            mSawUnaligned = mSawUnaligned || !aligned;
            mUnit = aligned ? mNext : CopyUnit{};
            mOffset = 0;
            mNextIndex += mStride;
            readNext();
        }
        part.src = mUnit.src + mOffset;
        part.dst = mUnit.dst + mOffset;
        part.bytes = static_cast<std::uint32_t>(min(std::uint64_t{kSlotBytes}, mUnit.size - mOffset));
        mOffset += part.bytes;
        return true;
    }

    //! True when the walk skipped a unit that is not aligned.
    __device__ bool sawUnaligned() const
    {
        return mSawUnaligned;
    }

private:
    __device__ void readNext()
    {
        if (mNextIndex < mUnits)
        {
            mNext = mPlan[mNextIndex];
        }
    }

    CopyUnit const* const mPlan;
    std::uint32_t const mUnits;
    std::uint32_t const mStride;
    //! The unit that the walk is in. A unit that is not aligned counts as empty.
    CopyUnit mUnit{};
    std::uint64_t mOffset{0};
    //! The next unit.
    std::uint32_t mNextIndex;
    CopyUnit mNext{};
    bool mSawUnaligned{false};
};

//! Lane 0 loads the next part of `walk`, if there is one, into `slot`, and counts it in `loaded`.
__device__ __forceinline__ void loadNext(PartWalk& walk, Ring& ring, std::uint32_t slot, std::uint32_t& loaded)
{
    Part part;
    if (walk.next(part))
    {
        // These writes come before the arrive in bulkLoad. The arrive releases them, and the wait of the other lanes
        // acquires them. The bulk load itself does not order them.
        ring.dst[slot] = part.dst;
        ring.bytes[slot] = part.bytes;
        bulkLoad(ring.data[slot], part.src, part.bytes, &ring.full[slot]);
        ++loaded;
    }
}

#endif

//! The TMA-load ring kernel. The warps walk the plan units grid-stride. In each warp, lane 0 splits the aligned units
//! into parts and loads them into the slots of the warp with bulk loads. It keeps kSlots parts ahead and writes the
//! destination and size of each part beside its slot. All lanes wait until a slot is full, then store it to the
//! destination, which can be peer memory, with 16-byte stores. Then lane 0 loads the next part into that slot. Bulk
//! loads need 16-byte aligned addresses and sizes, so after the ring the warp copies its other units byte by byte.
__global__ void __launch_bounds__(kRingThreads) ringCopyKernel(CopyUnit const* __restrict__ plan, std::uint32_t units)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(16) std::uint8_t shared[];
    std::uint32_t const lane = threadIdx.x % kWarpSize;
    std::uint32_t const warp = threadIdx.x / kWarpSize;
    std::uint32_t const first = blockIdx.x * kRingWarps + warp;
    std::uint32_t const stride = gridDim.x * kRingWarps;
    Ring& ring = reinterpret_cast<Ring*>(shared)[warp];

    // Only lane 0 walks the units. The other lanes get each part from its slot.
    PartWalk walk{plan, units, first, stride};
    std::uint32_t loaded = 0;
    if (lane == 0)
    {
        for (std::uint32_t slot = 0; slot < kSlots; ++slot)
        {
            initBarrier(&ring.full[slot]);
        }
        fenceBarrierInit();
        for (std::uint32_t slot = 0; slot < kSlots; ++slot)
        {
            loadNext(walk, ring, slot, loaded);
        }
    }
    // The other lanes wait on the barriers that lane 0 initialized.
    __syncwarp();
    // Part k goes through slot k % kSlots. Each use of a slot is one phase of its mbarrier, so the parity alternates.
    // The loop bound grows: after the warp stores a part, lane 0 loads one more part if the walk has one.
    for (std::uint32_t k = 0; k < __shfl_sync(kAllLanes, loaded, 0); ++k)
    {
        std::uint32_t const slot = k % kSlots;
        std::uint32_t const phase = (k / kSlots) % 2;
        waitBarrier(&ring.full[slot], phase);
        auto const* data = reinterpret_cast<uint4 const*>(ring.data[slot]);
        auto* dst = reinterpret_cast<uint4*>(ring.dst[slot]);
        std::uint32_t const bytes = ring.bytes[slot];
        if (bytes == kSlotBytes)
        {
            uint4 v[kVectorsPerLane];
#pragma unroll
            for (std::uint32_t q = 0; q < kVectorsPerLane; ++q)
            {
                v[q] = data[q * kWarpSize + lane];
            }
#pragma unroll
            for (std::uint32_t q = 0; q < kVectorsPerLane; ++q)
            {
                dst[q * kWarpSize + lane] = v[q];
            }
        }
        else
        {
            for (std::uint32_t i = lane; i < bytes / kVectorBytes; i += kWarpSize)
            {
                dst[i] = data[i];
            }
        }
        // Every lane has read the slot and its part.
        __syncwarp();
        if (lane == 0)
        {
            fenceProxyAsync();
            loadNext(walk, ring, slot, loaded);
        }
    }

    if (__shfl_sync(kAllLanes, walk.sawUnaligned() ? 1 : 0, 0) == 0)
    {
        return;
    }
    for (std::uint32_t index = first; index < units; index += stride)
    {
        CopyUnit const unit = plan[index];
        if (!isAligned(unit))
        {
            copyUnit(unit, lane);
        }
    }
#endif
}

//! How the plan splits a copy: `head` bytes, then `body` bytes in 16-byte vectors, then the rest. A copy whose source
//! and destination differ in their offsets from a 16-byte boundary has no body.
struct VectorSplit
{
    std::uint64_t head;
    std::uint64_t body;
};

VectorSplit splitForVectors(std::uint64_t src, std::uint64_t dst, std::uint64_t size)
{
    if ((src - dst) % kVectorBytes != 0)
    {
        return {size, 0};
    }
    std::uint64_t const head = std::min(size, (kVectorBytes - src % kVectorBytes) % kVectorBytes);
    return {head, (size - head) / kVectorBytes * kVectorBytes};
}

std::string driverErrorName(CUresult result)
{
    char const* name = "an unknown error";
    (void) cuGetErrorName(result, &name);
    return name;
}

//! Sets `kernel` to the kernel `kind` with its launch shape. Returns an empty string, or what failed.
std::string setUpKernel(CopyKernelKind kind, int sharedPerSm, CopyKernel* kernel)
{
    bool const ring = kind == CopyKernelKind::kTmaRing;
    cudaFunction_t runtimeFunction = nullptr;
    void const* const symbol
        = ring ? reinterpret_cast<void const*>(&ringCopyKernel) : reinterpret_cast<void const*>(&registerCopyKernel);
    cudaError_t error = cudaGetFuncBySymbol(&runtimeFunction, symbol);
    char const* const name = ring ? "TMA-load ring kernel" : "register kernel";
    if (error != cudaSuccess)
    {
        return std::string("getting the ") + name + " failed: " + cudaGetErrorName(error);
    }
    if (ring)
    {
        // The ring kernel has a body only in code compiled for compute_90 or newer. A device can also load code
        // compiled for an older virtual architecture, for example compute_80 PTX built into an sm_100 cubin.
        // ptxVersion is the virtual architecture of the loaded code, which __CUDA_ARCH__ follows; binaryVersion is not.
        cudaFuncAttributes attributes{};
        error = cudaFuncGetAttributes(&attributes, symbol);
        if (error != cudaSuccess)
        {
            return std::string("reading the attributes of the ") + name + " failed: " + cudaGetErrorName(error);
        }
        if (attributes.ptxVersion / 10 < kRingMinComputeMajor)
        {
            return std::string("the loaded ") + name + " is compiled for compute_"
                + std::to_string(attributes.ptxVersion) + ", which has no ring code";
        }
    }
    kernel->kind = kind;
    kernel->function = reinterpret_cast<CUfunction>(runtimeFunction);
    kernel->threads = ring ? kRingThreads : kRegisterThreads;
    auto const capBytes = static_cast<std::uint32_t>(sharedPerSm / (kCopyKernelMaxCtasPerSm + 1) + 1);
    kernel->sharedBytes = ring ? std::max(kRingSharedBytes, capBytes) : capBytes;
    CUresult const result = cuFuncSetAttribute(
        kernel->function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(kernel->sharedBytes));
    return result == CUDA_SUCCESS
        ? std::string{}
        : std::string("setting the shared memory of the ") + name + " failed: " + driverErrorName(result);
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
    std::uint64_t total = 0;
    std::uint64_t bytewise = 0;
    for (std::size_t i = 0; i < segments.sizes.size(); ++i)
    {
        total += segments.sizes[i];
        bytewise += segments.sizes[i] - splitForVectors(segments.srcs[i], segments.dsts[i], segments.sizes[i]).body;
    }
    // The SM kernel copies the bytes outside a body one at a time, far slower than the copy engine.
    if (bytewise > total / 2)
    {
        return CopyPath::kCopyEngine;
    }
    return total / segments.sizes.size() >= copyEngineMinBytes ? CopyPath::kCopyEngine : CopyPath::kSmKernel;
}

KernelPlan buildKernelPlan(CopySegments const& segments)
{
    KernelPlan plan;
    auto const addUnits = [&plan](std::uint64_t src, std::uint64_t dst, std::uint64_t size)
    {
        for (std::uint64_t offset = 0; offset < size; offset += kCopyKernelMaxUnitBytes)
        {
            plan.push_back(
                CopyUnit{src + offset, dst + offset, std::min<std::uint64_t>(kCopyKernelMaxUnitBytes, size - offset)});
        }
    };
    for (std::size_t i = 0; i < segments.sizes.size(); ++i)
    {
        std::uint64_t const src = segments.srcs[i];
        std::uint64_t const dst = segments.dsts[i];
        auto const [head, body] = splitForVectors(src, dst, segments.sizes[i]);
        addUnits(src, dst, head);
        addUnits(src + head, dst + head, body);
        addUnits(src + head + body, dst + head + body, segments.sizes[i] - head - body);
    }
    return plan;
}

std::uint32_t kernelCtas(std::uint32_t units, std::uint32_t unitsPerCta, std::uint32_t maxCtas) noexcept
{
    std::uint32_t const needed = (units + unitsPerCta - 1) / unitsPerCta;
    return std::max<std::uint32_t>(1, std::min(needed, maxCtas));
}

std::string getCopyKernel(CUdevice device, CopyKernel* kernel)
{
    int major = 0;
    int perSm = 0;
    CUresult result = cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    result = result == CUDA_SUCCESS
        ? cuDeviceGetAttribute(&perSm, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, device)
        : result;
    if (result != CUDA_SUCCESS)
    {
        return "reading the device attributes failed: " + driverErrorName(result);
    }
    if (major >= kRingMinComputeMajor)
    {
        std::string const ringError = setUpKernel(CopyKernelKind::kTmaRing, perSm, kernel);
        if (ringError.empty())
        {
            return {};
        }
        TLLM_LOG_WARNING("DirectPeerCopy: %s; the SM copy uses the register kernel", ringError.c_str());
    }
    return setUpKernel(CopyKernelKind::kRegister, perSm, kernel);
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
        result = cuLaunchKernel(kernel.function, kernelCtas(units, kernel.threads / kWarpSize, maxCtas), 1, 1,
            kernel.threads, 1, 1, kernel.sharedBytes, stream, args, nullptr);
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
