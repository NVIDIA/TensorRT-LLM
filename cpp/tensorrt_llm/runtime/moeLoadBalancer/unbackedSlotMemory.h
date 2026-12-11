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

#pragma once

#include "tensorrt_llm/runtime/virtualMemory.h"

#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace tensorrt_llm::runtime
{

//! \brief Device storage for an EPLB slot tensor whose unbacked (spare) slots hold no device memory of their own.
//!
//! The range stays fully mapped at a fixed address, because CUDA graphs capture it. It is mapped in chunks of the
//! allocation granularity. Chunks wholly inside unbacked slots form segments, each a maximal run of such chunks that
//! hold bytes of the same slots. A segment maps the shared scratch of its size, so a stray access reads or writes
//! scratch instead of faulting. Backing a set of slots unmaps only the segments holding their bytes and coalesces each
//! contiguous run of them into one allocation and mapping at the same virtual address.
class UnbackedSlotMemory
{
public:
    static UnbackedSlotMemory& getInstance();

    //! Return whether allocate() would leave at least one chunk unbacked on the current device. If it would not, every
    //! byte gets memory of its own, so a plain allocation serves as well.
    bool savesMemory(size_t slotBytes, int slotCount, std::vector<int> const& unbackedSlots);
    //! Allocate slotCount slots of slotBytes each on the current device, leaving unbackedSlots unbacked.
    void* allocate(size_t slotBytes, int slotCount, std::vector<int> const& unbackedSlots, bool hostAccessible = false);
    //! Synchronize the range's device, then unmap and release the range. If the synchronization fails, as it does
    //! during a CUDA graph capture, log an error and leak the range instead.
    void free(void* ptr) noexcept;

    struct SlotRange
    {
        void* ptr;
        std::vector<int> slots;
    };

    //! Map memory of their own (contents undefined) or the scratch at the slots and return the bytes changed.
    //! A changed mapping synchronizes the device, so no kernel may use the slots and no CUDA graph capture may run.
    //! On failure every slot keeps its state, or the process terminates if that state cannot be mapped back.
    size_t setBacked(std::vector<SlotRange> const& ranges, bool backed);

    size_t setBacked(void* ptr, std::vector<int> const& slots, bool backed)
    {
        return setBacked({SlotRange{ptr, slots}}, backed);
    }

    //! Return the device bytes that setBacked(ptr, slots, true) would map now.
    size_t bytesToBack(void* ptr, std::vector<int> const& slots);

    //! Return whether address lies in an unbacked slot of host accessible slot memory. The slot maps the scratch, which
    //! has no host mapping, until backing it maps memory of its own for the host.
    bool isUnbacked(void const* address);

private:
    struct Scratch;

    //! Per-chunk slot coverage within an allocation.
    struct ChunkInfo
    {
        int firstSlot;
        // The slot count if the chunk ends in the padding after the last slot.
        int lastSlot;
        // True iff every byte of the chunk belongs to an unbacked slot or tail padding.
        bool unbackable;
    };

    //! A run of unbackable chunks mapped in one state. An unbacked run is one segment and maps the shared scratch of
    //! its size; a backed run is one allocation over one or more contiguous segments. Runs within an allocation are
    //! sorted by firstChunk and disjoint.
    struct Run
    {
        size_t firstChunk;
        size_t chunkCount;
        bool backed;
        CUDAVirtualMemoryChunk chunk;
    };

    struct Allocation
    {
        // Declared first so that it is freed after the chunks are unmapped.
        std::shared_ptr<void> reservation;
        CUdeviceptr base;
        // Per slot, 1 if the slot was allocated unbacked.
        std::vector<uint8_t> unbacked;
        // Per slot, 1 if setBacked currently backs the unbacked slot.
        std::vector<uint8_t> backed;
        std::vector<ChunkInfo> chunkInfo;
        std::vector<Run> runs;
        // The chunks holding bytes of a slot allocated backed. They keep memory of their own for the allocation's
        // lifetime.
        std::vector<CUDAVirtualMemoryChunk> alwaysBacked;
        bool hostAccessible;
    };

    struct Layout
    {
        std::vector<uint8_t> unbacked;
        size_t chunks;
        std::vector<ChunkInfo> chunkInfo;
    };

    UnbackedSlotMemory() = default;

    //! Plan the layout of the slots on the current device, which becomes the device this instance serves.
    Layout plan(size_t slotBytes, int slotCount, std::vector<int> const& unbackedSlots);
    //! Return the first or last slot holding bytes of chunk, counting the tail as slot number slots.
    size_t firstSlotOfChunk(size_t chunk, size_t slotBytes, size_t slots) const;
    size_t lastSlotOfChunk(size_t chunk, size_t slotBytes, size_t slots) const;

    Allocation& findAllocation(void* ptr, std::vector<int> const& slots);
    //! Return whether any unbacked slot overlapping the unbackable chunk is marked in backed.
    static bool chunkNeedsBacked(Allocation const& allocation, size_t chunk, std::vector<uint8_t> const& backed);

    //! Return the end of the segment that starts at chunk, clipped to end.
    static size_t segmentEnd(std::vector<ChunkInfo> const& chunkInfo, size_t chunk, size_t end);

    //! Map [address, address + size) to memory of its own.
    CUDAVirtualMemoryChunk mapBacked(CUdeviceptr address, size_t size, bool hostAccessible) const;
    //! Map chunks [firstChunk, endChunk) of allocation, which start and end at segment boundaries, as one run of
    //! memory of its own if backed, else as one run per segment, and grant access to the range in one call.
    std::vector<Run> mapRuns(Allocation const& allocation, size_t firstChunk, size_t endChunk, bool backed) const;
    //! Return the scratch of size bytes, creating it if no segment maps it.
    std::shared_ptr<Scratch const> getScratch(size_t size) const;
    static void releaseChunks(Allocation& allocation) noexcept;

    std::mutex mMutex;
    std::map<CUdeviceptr, Allocation> mAllocations;
    int mDevice = -1;
    size_t mGranularity = 0;
    // By size, the scratch that every unbacked segment of that size maps. The runs that map it keep it alive.
    mutable std::map<size_t, std::weak_ptr<Scratch const>> mScratch;
};

} // namespace tensorrt_llm::runtime
