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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/regionMapping.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/fdExchange.h"

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

//! Chunks mapped between two checks for NIXL remote loads. It is also the span of each cuMemSetAccess call, so no
//! single driver call covers a whole pool.
constexpr std::size_t kChunksPerBatch = 64;
constexpr std::size_t kDefaultGranularity = 2ULL << 20;

ImportFailure cudaFailure(CudaDriverOps const& ops, char const* call, CUresult result)
{
    return ImportFailure{cuErrorName(ops, result), std::string(call) + " failed: " + cuErrorName(ops, result)};
}

//! The allocation handle of one chunk, or why there is none.
struct ChunkHandle
{
    CUmemGenericAllocationHandle handle{0};
    bool cancelled{false};
    std::optional<ImportFailure> failure;
};

//! Imports the allocation handle of each chunk of one region. Chunks are imported in order, each once.
class ChunkHandleSource
{
public:
    virtual ~ChunkHandleSource() = default;
    [[nodiscard]] virtual ChunkHandle import(std::size_t index) = 0;

protected:
    [[nodiscard]] static ChunkHandle importShareable(
        CudaDriverOps const& ops, void* shareable, CUmemAllocationHandleType type, std::size_t index)
    {
        ChunkHandle chunk;
        if (CUresult const result = ops.memImportFromShareableHandle(&chunk.handle, shareable, type);
            result != CUDA_SUCCESS)
        {
            chunk.failure = cudaFailure(ops,
                index == 0 ? "cuMemImportFromShareableHandle (first chunk)" : "cuMemImportFromShareableHandle", result);
        }
        return chunk;
    }
};

//! FABRIC: the export holds the handle of each chunk.
class FabricHandleSource final : public ChunkHandleSource
{
public:
    FabricHandleSource(CudaDriverOps const& ops, ExportedRegion const& region)
        : mOps{ops}
        , mRegion{region}
    {
    }

    [[nodiscard]] ChunkHandle import(std::size_t index) override
    {
        CUmemFabricHandle fabric{};
        static_assert(sizeof(fabric) == kFabricHandleBytes);
        std::memcpy(&fabric, mRegion.chunks[index].fabricHandle.data(), kFabricHandleBytes);
        return importShareable(mOps, &fabric, CU_MEM_HANDLE_TYPE_FABRIC, index);
    }

private:
    CudaDriverOps const& mOps;
    ExportedRegion const& mRegion;
};

//! POSIX_FD: the handle server of the exporter sends a file descriptor per chunk, up to kMaxFdsPerMessage per fetch.
class PosixFdHandleSource final : public ChunkHandleSource
{
public:
    PosixFdHandleSource(ImportContext const& context, ExportHeader const& header, ExportedRegion const& region)
        : mContext{context}
        , mHeader{header}
        , mRegion{region}
    {
    }

    //! Closes the descriptors that were fetched but not imported.
    ~PosixFdHandleSource() override
    {
        for (int fd : mFds)
        {
            if (fd >= 0)
            {
                ::close(fd);
            }
        }
    }

    PosixFdHandleSource(PosixFdHandleSource const&) = delete;
    PosixFdHandleSource& operator=(PosixFdHandleSource const&) = delete;

    [[nodiscard]] ChunkHandle import(std::size_t index) override
    {
        if (mNext == mFds.size())
        {
            if (auto chunk = fetch(index); chunk.cancelled || chunk.failure)
            {
                return chunk;
            }
        }
        int const fd = std::exchange(mFds[mNext++], -1);
        auto chunk = importShareable(mContext.device->ops(), reinterpret_cast<void*>(static_cast<std::uintptr_t>(fd)),
            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, index);
        ::close(fd);
        return chunk;
    }

private:
    //! Fetch the descriptors of the chunks from `first` on.
    [[nodiscard]] ChunkHandle fetch(std::size_t first)
    {
        mFds.clear();
        mNext = 0;
        auto const count
            = static_cast<std::uint32_t>(std::min<std::size_t>(kMaxFdsPerMessage, mRegion.chunks.size() - first));
        std::string detail;
        auto const status = fetchChunkFds(mHeader.socketAddress, mHeader.uid, mRegion.base, mRegion.epoch,
            static_cast<std::uint32_t>(first), count, mContext.fdFetchTimeout, mContext.cancelled, mFds, detail);
        ChunkHandle chunk;
        chunk.cancelled = status == FetchStatus::kCancelled;
        if (status != FetchStatus::kOk && !chunk.cancelled)
        {
            chunk.failure = ImportFailure{fetchStatusName(status), std::move(detail)};
        }
        return chunk;
    }

    ImportContext const& mContext;
    ExportHeader const& mHeader;
    ExportedRegion const& mRegion;
    std::vector<int> mFds;
    std::size_t mNext{0};
};

//! Undoes a partial import: unmaps what was mapped and frees the reservation.
class PartialImport
{
public:
    explicit PartialImport(CudaDriverOps const& ops)
        : mOps{ops}
    {
    }

    ~PartialImport()
    {
        if (mapped > 0)
        {
            (void) mOps.memUnmap(va, mapped);
        }
        if (va != 0)
        {
            (void) mOps.memAddressFree(va, reserved);
        }
    }

    PartialImport(PartialImport const&) = delete;
    PartialImport& operator=(PartialImport const&) = delete;

    //! Keep the mapping: nothing is undone.
    void commit() noexcept
    {
        va = 0;
        mapped = 0;
    }

    CUdeviceptr va{0};
    std::size_t reserved{0};
    std::size_t mapped{0};

private:
    CudaDriverOps const& mOps;
};

} // namespace

RegionMapping::RegionMapping(std::shared_ptr<DeviceContext> device, std::uint64_t remoteStart, std::uint64_t length,
    CUdeviceptr localBase, std::size_t chunks)
    : mDevice{std::move(device)}
    , mRemoteStart{remoteStart}
    , mLength{length}
    , mLocalBase{localBase}
    , mChunks{chunks}
{
}

RegionMapping::~RegionMapping()
{
    ScopedContext scope(*mDevice);
    (void) mDevice->ops().memUnmap(mLocalBase, mLength);
    (void) mDevice->ops().memAddressFree(mLocalBase, mLength);
}

ImportOutcome importRegion(ImportContext const& context, ExportHeader const& header, ExportedRegion const& region)
{
    ImportOutcome outcome;
    auto const started = std::chrono::steady_clock::now();
    auto const& ops = context.device->ops();
    auto fail = [&](ImportFailure failure)
    {
        outcome.failure = std::move(failure);
        return std::move(outcome);
    };

    // Declared first, so the context is still current while PartialImport undoes the import.
    ScopedContext scope(*context.device);
    if (!scope.ok())
    {
        return fail({"context_bind_failed", "cannot make the device context current"});
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = context.device->ordinal();
    prop.requestedHandleTypes = region.handleType == HandleType::kFabric ? CU_MEM_HANDLE_TYPE_FABRIC
                                                                         : CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    std::size_t granularity = 0;
    if (ops.memGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS
        || granularity == 0)
    {
        granularity = kDefaultGranularity;
    }
    auto const& chunks = region.chunks;
    std::uint64_t const start = chunks.front().base;
    for (auto const& chunk : chunks)
    {
        if ((chunk.base - start) % granularity != 0 || chunk.size % granularity != 0)
        {
            char detail[128];
            std::snprintf(detail, sizeof(detail), "chunk at 0x%llx (%llu B) is not aligned to %zu B",
                static_cast<unsigned long long>(chunk.base), static_cast<unsigned long long>(chunk.size), granularity);
            return fail({"invalid_chunk_layout", detail});
        }
    }
    std::size_t const length = static_cast<std::size_t>(chunks.back().base + chunks.back().size - start);

    PartialImport partial(ops);
    if (CUresult const result = ops.memAddressReserve(&partial.va, length, granularity, 0, 0); result != CUDA_SUCCESS)
    {
        partial.va = 0;
        return fail(cudaFailure(ops, "cuMemAddressReserve", result));
    }
    partial.reserved = length;

    std::unique_ptr<ChunkHandleSource> handles;
    if (region.handleType == HandleType::kFabric)
    {
        handles = std::make_unique<FabricHandleSource>(ops, region);
    }
    else
    {
        handles = std::make_unique<PosixFdHandleSource>(context, header, region);
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = context.device->ordinal();
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    std::size_t accessible = 0;
    for (std::size_t i = 0; i < chunks.size(); ++i)
    {
        if (i % kChunksPerBatch == 0 && context.yieldToRemoteLoads)
        {
            context.yieldToRemoteLoads();
        }
        if (context.cancelled && context.cancelled())
        {
            outcome.cancelled = true;
            return outcome;
        }
        auto chunk = handles->import(i);
        if (chunk.cancelled)
        {
            outcome.cancelled = true;
            return outcome;
        }
        if (chunk.failure)
        {
            return fail(std::move(*chunk.failure));
        }
        CUresult result = ops.memMap(partial.va + (chunks[i].base - start), chunks[i].size, 0, chunk.handle, 0);
        // The mapping holds its own reference to the physical memory.
        (void) ops.memRelease(chunk.handle);
        if (result != CUDA_SUCCESS)
        {
            return fail(cudaFailure(ops, "cuMemMap", result));
        }
        partial.mapped += chunks[i].size;
        if ((i + 1) % kChunksPerBatch == 0 || i + 1 == chunks.size())
        {
            result = ops.memSetAccess(partial.va + accessible, partial.mapped - accessible, &access, 1);
            if (result != CUDA_SUCCESS)
            {
                return fail(cudaFailure(ops, "cuMemSetAccess", result));
            }
            accessible = partial.mapped;
        }
    }
    outcome.mapping = std::make_unique<RegionMapping>(context.device, start, length, partial.va, chunks.size());
    partial.commit();
    outcome.milliseconds
        = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    return outcome;
}

} // namespace tensorrt_llm::executor::kv_cache::direct
