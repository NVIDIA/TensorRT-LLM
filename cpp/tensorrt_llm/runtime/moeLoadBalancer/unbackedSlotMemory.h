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

#include <array>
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
//! allocation granularity. Chunks wholly inside unbacked slots map shared scratch tiles, so a stray access reads or
//! writes scratch instead of faulting. Backing a set of slots coalesces each contiguous run of newly backed chunks
//! into one allocation and mapping at the same virtual address.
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

    // Shared scratch tile sizes in multiples of mGranularity, largest first, so large unbacked runs map in few
    // cuMemMap calls while small runs still allocate only a single granularity chunk.
    static constexpr std::array<size_t, 3> kScratchTileChunks = {16, 4, 1};

    //! Per-chunk slot coverage within an allocation.
    struct ChunkInfo
    {
        int firstSlot;
        // The slot count if the chunk ends in the padding after the last slot.
        int lastSlot;
        // True iff every byte of the chunk belongs to an unbacked slot or tail padding.
        bool unbackable;
    };

    //! A maximal dynamically coalesced run of unbackable chunks mapped in one state (either one backed allocation or
    //! shared scratch tiles). Runs within an allocation are sorted by firstChunk and disjoint.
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

    //! Map [address, address + size) to memory of its own if backed, else to tiled shared scratch.
    CUDAVirtualMemoryChunk mapChunk(CUdeviceptr address, size_t size, bool backed, bool hostAccessible) const;
    std::shared_ptr<Scratch const> getScratchTile(size_t tierIndex) const;
    static void releaseChunks(Allocation& allocation) noexcept;

    std::mutex mMutex;
    std::map<CUdeviceptr, Allocation> mAllocations;
    int mDevice = -1;
    size_t mGranularity = 0;
    // The chunks that map each scratch tile tier keep it alive.
    mutable std::array<std::weak_ptr<Scratch const>, kScratchTileChunks.size()> mScratch;
};

} // namespace tensorrt_llm::runtime
