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

#include "unbackedSlotMemory.h"
#include "hostAccessibleDeviceAllocator.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaDriverWrapper.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/common/nativeMemory.h"
#include "tensorrt_llm/runtime/memoryCounters.h"

#include <algorithm>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <exception>
#include <utility>

namespace tensorrt_llm::runtime
{

namespace
{

CUmemAllocationProp slotMemoryProp(int device, bool hostAccessible = false)
{
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop.allocFlags.gpuDirectRDMACapable = hostAccessible ? 1 : 0;
    return prop;
}

// Records the memory of a backed chunk in the native-memory ledger as EPLB device memory, as
// HostAccessibleDeviceAllocator records the slots it allocates.
struct SlotMemoryCreator : LocalCreator<>
{
    SlotMemoryCreator(int device, bool hostAccessible, size_t size)
        : LocalCreator<>(slotMemoryProp(device, hostAccessible), size)
        , mDevice(device)
    {
    }

    CUmemGenericAllocationHandle create() override
    {
        CUmemGenericAllocationHandle const handle = LocalCreator<>::create();
        tensorrt_llm::common::recordNativeAllocation(
            tensorrt_llm::common::nativeMemoryLabels::kEplbDevice, mDevice, static_cast<std::int64_t>(mSize));
        return handle;
    }

    void release(CUmemGenericAllocationHandle handle, bool destructing) override
    {
        LocalCreator<>::release(handle, destructing);
        tensorrt_llm::common::recordNativeRelease(
            tensorrt_llm::common::nativeMemoryLabels::kEplbDevice, mDevice, static_cast<std::int64_t>(mSize));
    }

    int mDevice;
};

// Registers the GDRCopy host mapping of a backed chunk with HostAccessibleDeviceAllocator, so EPLB's CPU copies reach
// the chunk by its device address.
struct HostMappingConfigurator : CUDAVirtualMemoryChunk::Configurator
{
    HostMappingConfigurator(CUdeviceptr address, size_t size)
        : mAddress(address)
        , mSize(size)
    {
    }

    void setup(CUmemGenericAllocationHandle) override
    {
        HostAccessibleDeviceAllocator::getInstance().mapDeviceMemory(reinterpret_cast<void*>(mAddress), mSize);
    }

    void teardown(CUmemGenericAllocationHandle, bool) override
    {
        HostAccessibleDeviceAllocator::getInstance().unmapDeviceMemory(reinterpret_cast<void*>(mAddress));
    }

    CUdeviceptr mAddress;
    size_t mSize;
};

CUmemAccessDesc slotMemoryAccess(int device)
{
    CUmemAccessDesc desc{};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device;
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return desc;
}

struct ScratchTileMapping
{
    size_t size;
    CUmemGenericAllocationHandle handle;
    std::shared_ptr<void const> owner;
};

// Maps an unbacked range with greedy power-of-two shared scratch tiles, then grants access in one cuMemSetAccess call.
struct TiledScratchConfigurator : CUDAVirtualMemoryChunk::Configurator
{
    TiledScratchConfigurator(
        CUdeviceptr address, size_t size, std::vector<ScratchTileMapping> tiles, CUmemAccessDesc const& desc)
        : mAddress(address)
        , mSize(size)
        , mTiles(std::move(tiles))
        , mDesc(desc)
    {
    }

    void setup(CUmemGenericAllocationHandle) override
    {
        size_t offset = 0;
        for (auto const& tile : mTiles)
        {
            CUresult const result = cuMemMap(mAddress + offset, tile.size, 0, tile.handle, 0);
            if (result != CUDA_SUCCESS)
            {
                if (offset > 0)
                {
                    cuMemUnmap(mAddress, offset);
                }
                TLLM_CU_CHECK(result);
            }
            offset += tile.size;
        }
        CUresult const result = cuMemSetAccess(mAddress, mSize, &mDesc, 1);
        if (result != CUDA_SUCCESS)
        {
            cuMemUnmap(mAddress, mSize);
            TLLM_CU_CHECK(result);
        }
    }

    void teardown(CUmemGenericAllocationHandle, bool) override
    {
        TLLM_CU_CHECK_FREE_RESOURCE(cuMemUnmap(mAddress, mSize));
    }

    CUdeviceptr mAddress;
    size_t mSize;
    std::vector<ScratchTileMapping> mTiles;
    CUmemAccessDesc mDesc;
};

// Keeps the shared scratch allocation alive without creating or releasing a new handle.
struct SharedCreator : CUDAVirtualMemoryChunk::Creator
{
    SharedCreator(std::shared_ptr<void const> owner, CUmemGenericAllocationHandle handle)
        : mOwner(std::move(owner))
        , mHandle(handle)
    {
    }

    CUmemGenericAllocationHandle create() override
    {
        return mHandle;
    }

    void release(CUmemGenericAllocationHandle, bool) override {}

    std::shared_ptr<void const> mOwner;
    CUmemGenericAllocationHandle mHandle;
};

// RAII device buffer used only when a coalesced backed run is partially unbacked, so the remaining live sub-ranges keep
// their contents across the remap.
struct DeviceBackup
{
    struct Segment
    {
        CUdeviceptr dst;
        size_t offset;
        size_t size;
    };

    DeviceBackup() = default;

    ~DeviceBackup()
    {
        if (buffer != nullptr)
        {
            TLLM_CUDA_CHECK_WARN(cudaFree(buffer));
        }
    }

    DeviceBackup(DeviceBackup const&) = delete;
    DeviceBackup& operator=(DeviceBackup const&) = delete;

    DeviceBackup(DeviceBackup&& other) noexcept
        : buffer(std::exchange(other.buffer, nullptr))
        , segments(std::move(other.segments))
    {
    }

    void save(std::vector<std::pair<CUdeviceptr, size_t>> const& liveRanges)
    {
        size_t total = 0;
        for (auto const& [addr, sz] : liveRanges)
        {
            total += sz;
        }
        if (total == 0)
        {
            return;
        }
        TLLM_CUDA_CHECK(cudaMalloc(&buffer, total));
        size_t off = 0;
        for (auto const& [addr, sz] : liveRanges)
        {
            TLLM_CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(buffer) + off, reinterpret_cast<void const*>(addr), sz,
                cudaMemcpyDeviceToDevice));
            segments.push_back(Segment{addr, off, sz});
            off += sz;
        }
        TLLM_CUDA_CHECK(cudaDeviceSynchronize());
    }

    void restore() const
    {
        if (buffer == nullptr)
        {
            return;
        }
        for (auto const& seg : segments)
        {
            TLLM_CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(seg.dst),
                static_cast<uint8_t const*>(buffer) + seg.offset, seg.size, cudaMemcpyDeviceToDevice));
        }
        TLLM_CUDA_CHECK(cudaDeviceSynchronize());
    }

    void* buffer = nullptr;
    std::vector<Segment> segments;
};

} // namespace

struct UnbackedSlotMemory::Scratch
{
    Scratch(CUmemAllocationProp const& prop, size_t bytes)
        : size(bytes)
    {
        TLLM_CU_CHECK(cuMemCreate(&handle, size, &prop, 0));
        MemoryCounters::getInstance().allocate(MemoryType::kGPU, size);
    }

    Scratch(Scratch const&) = delete;
    Scratch& operator=(Scratch const&) = delete;

    ~Scratch()
    {
        if (cuMemRelease(handle) != CUDA_SUCCESS)
        {
            TLLM_LOG_ERROR("Releasing the scratch of unbacked slot memory failed");
        }
        MemoryCounters::getInstance().deallocate(MemoryType::kGPU, size);
    }

    CUmemGenericAllocationHandle handle{};
    size_t size;
};

UnbackedSlotMemory& UnbackedSlotMemory::getInstance()
{
    // Never destroyed: CUDA may be torn down before static destructors run.
    static auto* instance = new UnbackedSlotMemory;
    return *instance;
}

std::shared_ptr<UnbackedSlotMemory::Scratch const> UnbackedSlotMemory::getScratchTile(size_t tierIndex) const
{
    std::shared_ptr<Scratch const> scratch = mScratch[tierIndex].lock();
    if (!scratch)
    {
        scratch
            = std::make_shared<Scratch const>(slotMemoryProp(mDevice), kScratchTileChunks[tierIndex] * mGranularity);
        mScratch[tierIndex] = scratch;
    }
    return scratch;
}

CUDAVirtualMemoryChunk UnbackedSlotMemory::mapChunk(
    CUdeviceptr address, size_t size, bool backed, bool hostAccessible) const
{
    CUDAVirtualMemoryChunk::CreatorPtr creator;
    CUDAVirtualMemoryChunk::Configurators configurators;
    if (backed)
    {
        creator = std::make_unique<SlotMemoryCreator>(mDevice, hostAccessible, size);
        configurators.push_back(std::make_unique<UnicastConfigurator>(address, size, slotMemoryAccess(mDevice)));
        if (hostAccessible)
        {
            configurators.push_back(std::make_unique<HostMappingConfigurator>(address, size));
        }
    }
    else
    {
        std::vector<ScratchTileMapping> tiles;
        size_t remaining = size;
        for (size_t tier = 0; tier < kScratchTileChunks.size() && remaining > 0; ++tier)
        {
            size_t const tileBytes = kScratchTileChunks[tier] * mGranularity;
            if (remaining < tileBytes)
            {
                continue;
            }
            auto scratch = getScratchTile(tier);
            while (remaining >= tileBytes)
            {
                tiles.push_back(ScratchTileMapping{tileBytes, scratch->handle, scratch});
                remaining -= tileBytes;
            }
        }
        TLLM_CHECK(remaining == 0 && !tiles.empty());
        creator = std::make_unique<SharedCreator>(tiles.front().owner, tiles.front().handle);
        configurators.push_back(
            std::make_unique<TiledScratchConfigurator>(address, size, std::move(tiles), slotMemoryAccess(mDevice)));
    }
    CUDAVirtualMemoryChunk chunk(std::move(creator), std::move(configurators));
    // If this throws, the chunk's destructor releases what it made.
    chunk.materialize();
    return chunk;
}

void UnbackedSlotMemory::releaseChunks(Allocation& allocation) noexcept
{
    auto releaseLogged = [](CUDAVirtualMemoryChunk& chunk)
    {
        if (chunk.status() != CUDAVirtualMemoryChunk::MATERIALIZED)
        {
            return;
        }
        try
        {
            chunk.release();
        }
        catch (std::exception const& error)
        {
            TLLM_LOG_ERROR("Releasing unbacked slot memory failed: %s", error.what());
        }
    };
    for (auto& run : allocation.runs)
    {
        releaseLogged(run.chunk);
    }
    for (auto& chunk : allocation.alwaysBacked)
    {
        releaseLogged(chunk);
    }
}

UnbackedSlotMemory::Layout UnbackedSlotMemory::plan(
    size_t slotBytes, int slotCount, std::vector<int> const& unbackedSlots)
{
    TLLM_CHECK_WITH_INFO(slotBytes > 0 && slotCount > 0, "No slots to allocate");
    int device = -1;
    TLLM_CUDA_CHECK(cudaGetDevice(&device));
    TLLM_CHECK_WITH_INFO(mDevice < 0 || mDevice == device, "Unbacked slot memory serves one device per process");
    if (mDevice < 0)
    {
        auto const prop = slotMemoryProp(device);
        TLLM_CU_CHECK(cuMemGetAllocationGranularity(&mGranularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        mDevice = device;
    }
    size_t const slots = static_cast<size_t>(slotCount);
    Layout layout{std::vector<uint8_t>(slots, 0), common::divUp(slotBytes * slots, mGranularity), {}};
    for (int slot : unbackedSlots)
    {
        TLLM_CHECK_WITH_INFO(slot >= 0 && slot < slotCount, "Unbacked slot %d is not in [0, %d)", slot, slotCount);
        layout.unbacked[slot] = 1;
    }
    layout.chunkInfo.resize(layout.chunks);
    for (size_t chunk = 0; chunk < layout.chunks; ++chunk)
    {
        size_t const first = firstSlotOfChunk(chunk, slotBytes, slots);
        size_t const last = lastSlotOfChunk(chunk, slotBytes, slots);
        bool unbackable = true;
        for (size_t slot = first; slot <= last && unbackable; ++slot)
        {
            unbackable = slot == slots || layout.unbacked[slot] != 0;
        }
        layout.chunkInfo[chunk] = ChunkInfo{static_cast<int>(first), static_cast<int>(last), unbackable};
    }
    return layout;
}

size_t UnbackedSlotMemory::firstSlotOfChunk(size_t chunk, size_t slotBytes, size_t slots) const
{
    return std::min(chunk * mGranularity / slotBytes, slots);
}

size_t UnbackedSlotMemory::lastSlotOfChunk(size_t chunk, size_t slotBytes, size_t slots) const
{
    return std::min(((chunk + 1) * mGranularity - 1) / slotBytes, slots);
}

bool UnbackedSlotMemory::savesMemory(size_t slotBytes, int slotCount, std::vector<int> const& unbackedSlots)
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto const info = plan(slotBytes, slotCount, unbackedSlots).chunkInfo;
    return std::any_of(info.begin(), info.end(), [](ChunkInfo const& chunk) { return chunk.unbackable; });
}

void* UnbackedSlotMemory::allocate(
    size_t slotBytes, int slotCount, std::vector<int> const& unbackedSlots, bool hostAccessible)
{
    TLLM_CHECK_WITH_INFO(!hostAccessible || HostAccessibleDeviceAllocator::getInstance().usesGdrCopy(),
        "Host accessible unbacked slot memory needs host accessible device memory to be GDRCopy mappings");
    std::lock_guard<std::mutex> lock(mMutex);
    auto layout = plan(slotBytes, slotCount, unbackedSlots);
    size_t const chunks = layout.chunks;
    size_t const slots = static_cast<size_t>(slotCount);

    CUdeviceptr base = 0;
    TLLM_CU_CHECK(cuMemAddressReserve(&base, chunks * mGranularity, mGranularity, 0, 0));
    Allocation allocation{
        std::shared_ptr<void>(reinterpret_cast<void*>(base),
            [size = chunks * mGranularity](void* ptr) { cuMemAddressFree(reinterpret_cast<CUdeviceptr>(ptr), size); }),
        base, std::move(layout.unbacked), std::vector<uint8_t>(slots, 0), std::move(layout.chunkInfo), {}, {},
        hostAccessible};
    try
    {
        for (size_t chunk = 0; chunk < chunks;)
        {
            bool const unbackable = allocation.chunkInfo[chunk].unbackable;
            size_t end = chunk + 1;
            while (end < chunks && allocation.chunkInfo[end].unbackable == unbackable)
            {
                ++end;
            }
            CUdeviceptr const address = base + chunk * mGranularity;
            size_t const size = (end - chunk) * mGranularity;
            if (!unbackable)
            {
                allocation.alwaysBacked.push_back(mapChunk(address, size, /*backed=*/true, hostAccessible));
            }
            else
            {
                allocation.runs.push_back(Run{
                    chunk, end - chunk, /*backed=*/false, mapChunk(address, size, /*backed=*/false, hostAccessible)});
            }
            chunk = end;
        }
    }
    catch (...)
    {
        releaseChunks(allocation);
        throw;
    }
    mAllocations.emplace(base, std::move(allocation));
    return reinterpret_cast<void*>(base);
}

void UnbackedSlotMemory::free(void* ptr) noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mAllocations.find(reinterpret_cast<CUdeviceptr>(ptr));
    if (it == mAllocations.end())
    {
        TLLM_LOG_ERROR("%p is not unbacked slot memory", ptr);
        return;
    }
    // Unlike cudaFree, cuMemUnmap does not wait for queued work, and work on any stream may use the
    // range. A tensor deleter may run with another device current.
    int current = -1;
    TLLM_CUDA_CHECK_WARN(cudaGetDevice(&current));
    if (current != mDevice)
    {
        TLLM_CUDA_CHECK_WARN(cudaSetDevice(mDevice));
    }
    // The synchronization fails during a CUDA graph capture that forbids it. Queued or captured work may then still
    // use the range, so the range stays mapped and leaks.
    cudaError_t const syncError = cudaDeviceSynchronize();
    if (syncError == cudaSuccess)
    {
        releaseChunks(it->second);
        mAllocations.erase(it);
    }
    else
    {
        TLLM_LOG_ERROR("Leaking unbacked slot memory %p because synchronizing device %d failed: %s", ptr, mDevice,
            cudaGetErrorString(syncError));
    }
    if (current != mDevice && current >= 0)
    {
        TLLM_CUDA_CHECK_WARN(cudaSetDevice(current));
    }
}

UnbackedSlotMemory::Allocation& UnbackedSlotMemory::findAllocation(void* ptr, std::vector<int> const& slots)
{
    auto it = mAllocations.find(reinterpret_cast<CUdeviceptr>(ptr));
    TLLM_CHECK_WITH_INFO(it != mAllocations.end(), "%p is not unbacked slot memory", ptr);
    auto& allocation = it->second;
    int const slotCount = static_cast<int>(allocation.unbacked.size());
    for (int slot : slots)
    {
        TLLM_CHECK_WITH_INFO(slot >= 0 && slot < slotCount && allocation.unbacked[slot] != 0,
            "Slot %d is not one of the unbacked slots of %d", slot, slotCount);
    }
    return allocation;
}

bool UnbackedSlotMemory::chunkNeedsBacked(
    Allocation const& allocation, size_t chunk, std::vector<uint8_t> const& backed)
{
    auto const& info = allocation.chunkInfo[chunk];
    if (!info.unbackable)
    {
        return true;
    }
    int const lastSlot = std::min(info.lastSlot, static_cast<int>(backed.size()) - 1);
    return std::any_of(backed.begin() + info.firstSlot, backed.begin() + lastSlot + 1,
        [](uint8_t slotBacked) { return slotBacked != 0; });
}

size_t UnbackedSlotMemory::bytesToBack(void* ptr, std::vector<int> const& slots)
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto const& allocation = findAllocation(ptr, slots);
    auto backed = allocation.backed;
    for (int slot : slots)
    {
        backed[slot] = 1;
    }
    size_t bytes = 0;
    for (auto const& run : allocation.runs)
    {
        if (run.backed)
        {
            continue;
        }
        for (size_t c = run.firstChunk; c < run.firstChunk + run.chunkCount; ++c)
        {
            if (chunkNeedsBacked(allocation, c, backed))
            {
                bytes += mGranularity;
            }
        }
    }
    return bytes;
}

bool UnbackedSlotMemory::isUnbacked(void const* address)
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto const target = reinterpret_cast<CUdeviceptr>(address);
    auto it = mAllocations.upper_bound(target);
    if (it == mAllocations.begin())
    {
        return false;
    }
    --it;
    auto const& allocation = it->second;
    if (!allocation.hostAccessible)
    {
        return false;
    }
    return std::any_of(allocation.runs.begin(), allocation.runs.end(),
        [this, base = allocation.base, target](Run const& run)
        {
            CUdeviceptr const start = base + run.firstChunk * mGranularity;
            return !run.backed && target >= start && target < start + run.chunkCount * mGranularity;
        });
}

size_t UnbackedSlotMemory::setBacked(std::vector<SlotRange> const& ranges, bool backed)
{
    std::lock_guard<std::mutex> lock(mMutex);
    std::vector<Allocation*> allocations;
    allocations.reserve(ranges.size());
    for (auto const& range : ranges)
    {
        allocations.push_back(&findAllocation(range.ptr, range.slots));
    }
    int device = -1;
    TLLM_CUDA_CHECK(cudaGetDevice(&device));
    TLLM_CHECK_WITH_INFO(
        device == mDevice, "Unbacked slot memory of device %d changed with device %d current", mDevice, device);

    std::map<Allocation*, std::vector<uint8_t>> requested;
    for (size_t i = 0; i < ranges.size(); ++i)
    {
        auto& slotsBacked = requested.try_emplace(allocations[i], allocations[i]->backed).first->second;
        for (int slot : ranges[i].slots)
        {
            slotsBacked[slot] = static_cast<uint8_t>(backed);
        }
    }

    struct SubRunSpec
    {
        size_t firstChunk;
        size_t chunkCount;
        bool backed;
    };

    // Each Replacement replaces the contiguous run range [runBegin, runEnd) of allocation->runs with targetRuns.
    // On backed==true, only unbacked runs with at least one newly backed chunk are replaced (already-backed runs stay
    // untouched). On backed==false, runs losing backed chunks plus any immediately adjacent unbacked runs are merged so
    // unbacked scratch regions coalesce back into one run across repeated failover/rejoin cycles.
    struct Replacement
    {
        Allocation* allocation;
        size_t runBegin;
        size_t runEnd;
        size_t changedBytes;
        std::vector<SubRunSpec> oldSpecs;
        std::vector<SubRunSpec> newSpecs;
        std::vector<std::pair<CUdeviceptr, size_t>> liveSubRanges;
        DeviceBackup backup;
        std::vector<Run> appliedRuns;
    };

    std::vector<Replacement> planList;
    for (auto& [allocation, slotsBacked] : requested)
    {
        auto const& runs = allocation->runs;
        size_t const nRuns = runs.size();
        std::vector<bool> runChanges(nRuns, false);
        for (size_t i = 0; i < nRuns; ++i)
        {
            auto const& run = runs[i];
            for (size_t c = run.firstChunk; c < run.firstChunk + run.chunkCount; ++c)
            {
                if (chunkNeedsBacked(*allocation, c, slotsBacked) != run.backed)
                {
                    runChanges[i] = true;
                    break;
                }
            }
        }
        // Group runs to replace.
        std::vector<bool> includeRun = runChanges;
        if (!backed)
        {
            // Merge adjacent already-unbacked runs with runs that are becoming unbacked.
            for (size_t i = 0; i < nRuns; ++i)
            {
                if (!runChanges[i])
                {
                    continue;
                }
                if (i > 0 && !runs[i - 1].backed
                    && runs[i - 1].firstChunk + runs[i - 1].chunkCount == runs[i].firstChunk)
                {
                    includeRun[i - 1] = true;
                }
                if (i + 1 < nRuns && !runs[i + 1].backed
                    && runs[i].firstChunk + runs[i].chunkCount == runs[i + 1].firstChunk)
                {
                    includeRun[i + 1] = true;
                }
            }
        }
        for (size_t i = 0; i < nRuns;)
        {
            if (!includeRun[i])
            {
                ++i;
                continue;
            }
            size_t end = i + 1;
            if (!backed)
            {
                while (end < nRuns && includeRun[end]
                    && runs[end - 1].firstChunk + runs[end - 1].chunkCount == runs[end].firstChunk)
                {
                    ++end;
                }
            }
            Replacement rep{};
            rep.allocation = allocation;
            rep.runBegin = i;
            rep.runEnd = end;
            size_t const firstChunk = runs[i].firstChunk;
            size_t const lastChunk = runs[end - 1].firstChunk + runs[end - 1].chunkCount;
            for (size_t j = i; j < end; ++j)
            {
                rep.oldSpecs.push_back(SubRunSpec{runs[j].firstChunk, runs[j].chunkCount, runs[j].backed});
                for (size_t c = runs[j].firstChunk; c < runs[j].firstChunk + runs[j].chunkCount; ++c)
                {
                    bool const want = chunkNeedsBacked(*allocation, c, slotsBacked);
                    if (want != runs[j].backed)
                    {
                        rep.changedBytes += mGranularity;
                    }
                    else if (runs[j].backed && want)
                    {
                        // A backed run is partially unbacked: preserve this live chunk's bytes across the remap.
                        CUdeviceptr const addr = allocation->base + c * mGranularity;
                        if (!rep.liveSubRanges.empty()
                            && rep.liveSubRanges.back().first + rep.liveSubRanges.back().second == addr)
                        {
                            rep.liveSubRanges.back().second += mGranularity;
                        }
                        else
                        {
                            rep.liveSubRanges.emplace_back(addr, mGranularity);
                        }
                    }
                }
            }
            // Build maximal contiguous desired sub-runs across [firstChunk, lastChunk).
            for (size_t c = firstChunk; c < lastChunk;)
            {
                bool const want = chunkNeedsBacked(*allocation, c, slotsBacked);
                size_t cEnd = c + 1;
                while (cEnd < lastChunk && chunkNeedsBacked(*allocation, cEnd, slotsBacked) == want)
                {
                    ++cEnd;
                }
                rep.newSpecs.push_back(SubRunSpec{c, cEnd - c, want});
                c = cEnd;
            }
            planList.push_back(std::move(rep));
            i = end;
        }
    }

    size_t totalBytes = 0;
    if (!planList.empty())
    {
        // Unlike cudaFree, cuMemUnmap does not wait for queued work on any stream that uses the slots.
        TLLM_CUDA_CHECK(cudaDeviceSynchronize());

        auto restoreOriginal = [this](Replacement& rep)
        {
            for (auto& run : rep.appliedRuns)
            {
                if (run.chunk.status() == CUDAVirtualMemoryChunk::MATERIALIZED)
                {
                    run.chunk.release();
                }
            }
            rep.appliedRuns.clear();
            for (size_t k = 0; k < rep.oldSpecs.size(); ++k)
            {
                auto const& spec = rep.oldSpecs[k];
                CUdeviceptr const addr = rep.allocation->base + spec.firstChunk * mGranularity;
                rep.allocation->runs[rep.runBegin + k].chunk
                    = mapChunk(addr, spec.chunkCount * mGranularity, spec.backed, rep.allocation->hostAccessible);
            }
            rep.backup.restore();
        };

        size_t applied = 0;
        try
        {
            for (; applied < planList.size(); ++applied)
            {
                auto& rep = planList[applied];
                // Save any live bytes in partially-unbacked runs before unmapping.
                rep.backup.save(rep.liveSubRanges);
                for (size_t j = rep.runBegin; j < rep.runEnd; ++j)
                {
                    rep.allocation->runs[j].chunk.release();
                }
                try
                {
                    rep.appliedRuns.reserve(rep.newSpecs.size());
                    for (auto const& spec : rep.newSpecs)
                    {
                        CUdeviceptr const addr = rep.allocation->base + spec.firstChunk * mGranularity;
                        rep.appliedRuns.push_back(Run{spec.firstChunk, spec.chunkCount, spec.backed,
                            mapChunk(
                                addr, spec.chunkCount * mGranularity, spec.backed, rep.allocation->hostAccessible)});
                    }
                    rep.backup.restore();
                }
                catch (...)
                {
                    try
                    {
                        restoreOriginal(rep);
                    }
                    catch (std::exception const& error)
                    {
                        TLLM_LOG_ERROR("Mapping unbacked slot memory back failed: %s", error.what());
                    }
                    throw;
                }
                totalBytes += rep.changedBytes;
            }
        }
        catch (...)
        {
            while (applied-- > 0)
            {
                try
                {
                    restoreOriginal(planList[applied]);
                }
                catch (std::exception const& error)
                {
                    TLLM_LOG_ERROR("Mapping unbacked slot memory back failed: %s", error.what());
                }
            }
            throw;
        }

        // Commit the new run vectors per allocation in reverse order so earlier indices stay valid.
        for (size_t k = planList.size(); k-- > 0;)
        {
            auto& rep = planList[k];
            auto& runs = rep.allocation->runs;
            auto it = runs.erase(runs.begin() + static_cast<std::ptrdiff_t>(rep.runBegin),
                runs.begin() + static_cast<std::ptrdiff_t>(rep.runEnd));
            runs.insert(
                it, std::make_move_iterator(rep.appliedRuns.begin()), std::make_move_iterator(rep.appliedRuns.end()));
        }
    }

    for (auto& [allocation, slotsBacked] : requested)
    {
        allocation->backed = std::move(slotsBacked);
    }
    return totalBytes;
}

} // namespace tensorrt_llm::runtime
