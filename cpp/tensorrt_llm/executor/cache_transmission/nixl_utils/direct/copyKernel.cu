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
constexpr std::uint32_t kRingThreads = 256;
constexpr std::uint32_t kRegisterThreads = 512;
//! The bulk loads of the TMA-load ring, its mbarriers and its proxy fence need compute capability 9.0.
constexpr int kRingMinComputeMajor = 9;
constexpr std::uint32_t kWarps = kRingThreads / kWarpSize;
constexpr std::uint32_t kVectorBytes = sizeof(uint4);
constexpr unsigned kAllLanes = 0xffffffffU;
//! Each warp copies through a ring of kSlots shared-memory slots. While the warp stores one slot to the destination,
//! bulk loads fill the other two, so each CTA keeps 64 KiB of loads in flight.
constexpr std::uint32_t kSlots = 3;
constexpr std::uint32_t kSlotBytes = 4U << 10;
//! 16-byte vectors that each lane stores from a full slot.
constexpr std::uint32_t kVectorsPerLane = kSlotBytes / kVectorBytes / kWarpSize;
constexpr std::uint32_t kAllSlots = kWarps * kSlots;
//! The slots of all warps, then for each slot its mbarrier, the destination of its piece and the size of its piece.
constexpr std::uint32_t kSharedBytes = kAllSlots * (kSlotBytes + 2 * sizeof(std::uint64_t) + sizeof(std::uint32_t));

static_assert(kSlotBytes % (kVectorBytes * kWarpSize) == 0, "a full slot gives every lane the same vectors");

//! The device code of the TMA-load ring exists only for sm_90 and newer (kRingMinComputeMajor).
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

__device__ __forceinline__ bool isAligned(CopyUnit const& unit)
{
    return ((unit.src | unit.dst | unit.size) % kVectorBytes) == 0;
}

//! A part of a plan unit that fits in one slot.
struct Piece
{
    std::uint64_t src;
    std::uint64_t dst;
    std::uint32_t bytes;
};

//! Walks the 16-byte aligned units of one warp (first, first + stride, ...) in pieces of at most kSlotBytes. The walk
//! reads the descriptor of the next unit when it starts a unit, so the read is done before the walk needs it.
class PieceWalk
{
public:
    __device__ PieceWalk(CopyUnit const* plan, std::uint32_t units, std::uint32_t first, std::uint32_t stride)
        : mPlan{plan}
        , mUnits{units}
        , mStride{stride}
        , mNextIndex{first}
    {
        readNext();
    }

    //! The next piece, or false when the warp has no more.
    __device__ bool next(Piece& piece)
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
        piece.src = mUnit.src + mOffset;
        piece.dst = mUnit.dst + mOffset;
        // Units are at most kCopyKernelMaxUnitBytes.
        piece.bytes = static_cast<std::uint32_t>(min(std::uint64_t{kSlotBytes}, mUnit.size - mOffset));
        mOffset += piece.bytes;
        return true;
    }

    //! True when the walk skipped a unit that is not 16-byte aligned.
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

//! The ring of one warp in shared memory: the data of each slot, its mbarrier, and the destination and size of the
//! piece in it.
struct Ring
{
    std::uint8_t* data;
    std::uint64_t* full;
    std::uint64_t* dsts;
    std::uint32_t* sizes;
};

//! Lane 0 loads the next piece of `walk`, if there is one, into `slot`, and counts it in `loaded`.
__device__ __forceinline__ void loadNext(PieceWalk& walk, Ring const& ring, std::uint32_t slot, std::uint32_t& loaded)
{
    Piece piece;
    if (walk.next(piece))
    {
        ring.dsts[slot] = piece.dst;
        ring.sizes[slot] = piece.bytes;
        bulkLoad(ring.data + slot * kSlotBytes, piece.src, piece.bytes, ring.full + slot);
        ++loaded;
    }
}

#endif

//! The TMA-load ring kernel. The warps walk the plan units grid-stride. In each warp, lane 0 loads the pieces of the
//! warp's aligned units into the warp's slots with bulk loads, kSlots pieces ahead, and writes the destination and size
//! of each piece beside its slot. All lanes wait until a slot is full, then store it to the destination, which can be
//! peer memory, with 16-byte stores. Then lane 0 loads the next piece into that slot. After the ring, the warp copies
//! its units that are not 16-byte aligned byte by byte.
__global__ void __launch_bounds__(kRingThreads, kCopyKernelMaxCtasPerSm)
    ringCopyKernel(CopyUnit const* __restrict__ plan, std::uint32_t units)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Bulk loads need 16-byte aligned shared memory.
    extern __shared__ __align__(16) std::uint8_t shared[];
    std::uint32_t const lane = threadIdx.x % kWarpSize;
    std::uint32_t const warp = threadIdx.x / kWarpSize;
    std::uint32_t const first = blockIdx.x * kWarps + warp;
    std::uint32_t const stride = gridDim.x * kWarps;
    Ring const ring{shared + warp * kSlots * kSlotBytes,
        reinterpret_cast<std::uint64_t*>(shared + kAllSlots * kSlotBytes) + warp * kSlots,
        reinterpret_cast<std::uint64_t*>(shared + kAllSlots * (kSlotBytes + sizeof(std::uint64_t))) + warp * kSlots,
        reinterpret_cast<std::uint32_t*>(shared + kAllSlots * (kSlotBytes + 2 * sizeof(std::uint64_t)))
            + warp * kSlots};

    // Only lane 0 walks the units. The other lanes get each piece from its slot.
    PieceWalk walk{plan, units, first, stride};
    std::uint32_t loaded = 0;
    if (lane == 0)
    {
        for (std::uint32_t slot = 0; slot < kSlots; ++slot)
        {
            initBarrier(ring.full + slot);
        }
        fenceBarrierInit();
        for (std::uint32_t slot = 0; slot < kSlots; ++slot)
        {
            loadNext(walk, ring, slot, loaded);
        }
    }
    // The other lanes wait on the barriers that lane 0 initialized.
    __syncwarp();
    for (std::uint32_t k = 0; k < __shfl_sync(kAllLanes, loaded, 0); ++k)
    {
        std::uint32_t const slot = k % kSlots;
        waitBarrier(ring.full + slot, (k / kSlots) % 2);
        auto const* data = reinterpret_cast<uint4 const*>(ring.data + slot * kSlotBytes);
        auto* dst = reinterpret_cast<uint4*>(ring.dsts[slot]);
        std::uint32_t const bytes = ring.sizes[slot];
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
        // Every lane has read the slot and its piece.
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
            auto const* src = reinterpret_cast<char const*>(unit.src);
            auto* dst = reinterpret_cast<char*>(unit.dst);
            for (std::uint32_t i = lane; i < unit.size; i += kWarpSize)
            {
                dst[i] = src[i];
            }
        }
    }
#endif
}

//! 16-byte loads each lane keeps in flight before it stores them.
constexpr std::uint32_t kUnroll = 4;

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

std::uint32_t kernelCtas(std::uint32_t units, std::uint32_t unitsPerCta, std::uint32_t maxCtas) noexcept
{
    std::uint32_t const needed = (units + unitsPerCta - 1) / unitsPerCta;
    return std::max<std::uint32_t>(1, std::min(needed, maxCtas));
}

CopyKernelKind copyKernelKindFor(int major) noexcept
{
    return major >= kRingMinComputeMajor ? CopyKernelKind::kTmaRing : CopyKernelKind::kRegister;
}

std::string getCopyKernel(CUdevice device, std::optional<CopyKernelKind> kind, CopyKernel* kernel)
{
    int major = 0;
    int perSm = 0;
    CUresult result = cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    result = result == CUDA_SUCCESS
        ? cuDeviceGetAttribute(&perSm, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, device)
        : result;
    char const* name = "an unknown error";
    if (result != CUDA_SUCCESS)
    {
        (void) cuGetErrorName(result, &name);
        return std::string("reading the compute capability failed: ") + name;
    }
    kernel->kind = kind.value_or(copyKernelKindFor(major));
    bool const ring = kernel->kind == CopyKernelKind::kTmaRing;
    if (ring && major < kRingMinComputeMajor)
    {
        return "the TMA-load copy kernel needs compute capability 9.0 or newer";
    }
    cudaFunction_t runtimeFunction = nullptr;
    void const* const symbol
        = ring ? reinterpret_cast<void const*>(&ringCopyKernel) : reinterpret_cast<void const*>(&registerCopyKernel);
    cudaError_t const error = cudaGetFuncBySymbol(&runtimeFunction, symbol);
    if (error != cudaSuccess)
    {
        return std::string("getting the SM copy kernel failed: ") + cudaGetErrorName(error);
    }
    kernel->function = reinterpret_cast<CUfunction>(runtimeFunction);
    kernel->threads = ring ? kRingThreads : kRegisterThreads;
    auto const capBytes = static_cast<std::uint32_t>(perSm / (kCopyKernelMaxCtasPerSm + 1) + 1);
    kernel->sharedBytes = ring ? std::max(kSharedBytes, capBytes) : capBytes;
    result = cuFuncSetAttribute(
        kernel->function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(kernel->sharedBytes));
    if (result == CUDA_SUCCESS)
    {
        return {};
    }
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
