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

#include "kv_cache_manager_v2/storage/config.h"
#include "kv_cache_manager_v2/utils/math.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! Describes one physical pool in the hot storage representation.
struct PoolDesc
{
    PoolIndex poolIndex{0};
    MemAddress baseAddress = 0;
    size_t slotBytes = 0;

    //! What this pool's pages actually are, which is its group's tier except for a sparse
    //! pool of the GPU tier: those are host-backed, and the group still reports GPU_MEM
    //! because its other pools are not.
    CacheTier storageMedium = CacheTier::GPU_MEM;
    // Mapped byte ranges [begin, end) relative to baseAddress; a localized pool has holes between them.
    std::vector<HalfOpenRange<size_t>> mappedRanges;
};

//! Describes where one hot sub-pool lands inside a single concatenated cold slot.
struct ColdSubPoolOffset
{
    PoolIndex hotPoolIndex{0};
    size_t coldPageOffset = 0;
    size_t hotPageBytes = 0;

    [[nodiscard]] bool operator==(ColdSubPoolOffset const& other) const noexcept = default;
};

//! Describes the cold-slot byte stride and interleaved sub-pool layout for a lifecycle group.
struct ColdPageLayout
{
    size_t coldPageBytes = 0;
    std::vector<ColdSubPoolOffset> subPoolOffsets;
};

//! Describes one pool group and the lifecycles that share its physical layout.
struct PoolGroupDesc
{
    PoolGroupIndex poolGroupIndex{0};
    SlotCount numSlots = 0;
    SlotDesc slotDesc;
    TypedVec<PoolIndex, PoolDesc> pools;
    //! Cache level that owns this pool group (kHotLevel for GPU, CacheLevel{1} for HOST_MEM, ...).
    CacheLevel cacheLevel{kHotLevel};
    //! Cold slot stride in bytes for cold pool groups (0 for hot pool groups).
    size_t coldPageBytes = 0;
    //! Interleaved hot sub-pool byte offsets inside each cold slot (empty for hot pool groups or opaque codecs).
    std::vector<ColdSubPoolOffset> coldSubPoolOffsets;
};

//! Location of the page-index array passed to encode() and decode().
enum class PageIndexLocation : int
{
    //! Indicates failure or an unknown layer group; never a valid index-array location.
    kBadLocation = -1,
    //! PageIndexPair array resides in host memory.
    kHost,
    //! PageIndexPair array resides in device memory.
    kDevice,
};

//! Source and destination page indices for one logical page conversion.
//!
//! Caller contract: both indices are non-negative and in range for their pool. KVCM2 derives them
//! from concrete allocated pages, so they are valid by construction. Implementations are entitled
//! to use them unchecked -- validating costs an O(numBasePages) scan on the eviction critical path,
//! and on the device-array path the values are not host-readable at all. A negative index
//! sign-extends into a wild device address rather than faulting cleanly, so a violation is memory
//! corruption, not a caught error.
struct alignas(8) PageIndexPair
{
    int32_t dst;
    int32_t src;
};

static_assert(sizeof(PageIndexPair) == 8);
static_assert(std::is_trivially_copyable_v<PageIndexPair>);

//! Transforms KV pages between hot multi-pool and cold single-blob representations.
class IKvCacheColdPageCodec
{
public:
    IKvCacheColdPageCodec();
    virtual ~IKvCacheColdPageCodec();

    IKvCacheColdPageCodec(IKvCacheColdPageCodec const&) = delete;
    IKvCacheColdPageCodec& operator=(IKvCacheColdPageCodec const&) = delete;

    //! Configures all hot GPU pool groups in one call. KVCM calls this method exactly once.
    //!
    //! gpuDescs points to numGpuDescs contiguous descriptors ordered by PoolGroupIndex. Each descriptor must contain
    //! the matching poolGroupIndex. Returns false when the pointer, count, or any descriptor is invalid or unsupported.
    virtual bool configure(PoolGroupDesc const* gpuDescs, PoolGroupIndex numGpuDescs) noexcept = 0;

    //! Returns the fixed cold-page size for a layer group. Zero indicates failure or an unknown layer group.
    [[nodiscard]] virtual size_t queryColdPageBytes(LayerGroupId layerGroupId) const noexcept = 0;

    //! Returns the cold slot stride and hot sub-pool byte offsets when the codec uses an addressable layout.
    [[nodiscard]] virtual std::optional<ColdPageLayout> queryColdPageLayout(LayerGroupId layerGroupId) const noexcept
    {
        (void) layerGroupId;
        return std::nullopt;
    }

    //! Returns the representative layer-group ID used for cross-lifecycle batching.
    //!
    //! KVCM may concatenate page-index arrays for lifecycles that return the same ID and issue one encode or decode
    //! call using that ID. Equal IDs promise identical codec behavior, including the algorithm, parameters,
    //! cold-page size, encoded representation, and page-index location. The returned ID must be the smallest lifecycle
    //! ID in that codec-equivalence class, and all members must belong to the same configured GPU pool group.
    //!
    //! Returns a negative layer-group ID on failure or for an unknown layer group.
    //!
    //! The default implementation returns layerGroupId, disabling cross-lifecycle batching.
    [[nodiscard]] virtual LayerGroupId getBatchingLayerGroupId(LayerGroupId layerGroupId) const noexcept;

    //! Returns the memory location of the PageIndexPair array used by both encode and decode.
    //!
    //! Lifecycles for which getBatchingLayerGroupId() returns the same ID must return the same location. Returns
    //! PageIndexLocation::kBadLocation on failure or for an unknown layer group.
    [[nodiscard]] virtual PageIndexLocation queryPageIndexLocation(LayerGroupId layerGroupId) const noexcept = 0;

    //! Direction-aware index-array location for encode (hot -> cold / D2H). Defaults to queryPageIndexLocation().
    [[nodiscard]] virtual PageIndexLocation queryEncodePageIndexLocation(LayerGroupId layerGroupId) const noexcept
    {
        return queryPageIndexLocation(layerGroupId);
    }

    //! Direction-aware index-array location for decode (cold -> hot / H2D). Defaults to queryPageIndexLocation().
    [[nodiscard]] virtual PageIndexLocation queryDecodePageIndexLocation(LayerGroupId layerGroupId) const noexcept
    {
        return queryPageIndexLocation(layerGroupId);
    }

    //! Encodes hot pages into cold pages.
    //!
    //! The cold base pointer is GPU-accessible. The index-array location is selected by queryPageIndexLocation(). Host
    //! arrays remain valid until this method returns; device arrays remain valid until work enqueued on stream
    //! completes. The pairs may have been concatenated from multiple codec-equivalent lifecycles.
    //!
    //! Every pageIndices entry must satisfy the PageIndexPair contract; passing an invalid index is
    //! undefined behaviour rather than a `false` return.
    virtual bool encode(LayerGroupId layerGroupId, void* dstBasePtr, PageIndexPair const* pageIndices,
        size_t numBasePages, cudaStream_t stream) noexcept
        = 0;

    //! Decodes cold pages into hot pages.
    //!
    //! The cold base pointer is GPU-accessible. The index-array location is selected by queryPageIndexLocation(). Host
    //! arrays remain valid until this method returns; device arrays remain valid until work enqueued on stream
    //! completes. The pairs may have been concatenated from multiple codec-equivalent lifecycles.
    //!
    //! Every pageIndices entry must satisfy the PageIndexPair contract; passing an invalid index is
    //! undefined behaviour rather than a `false` return.
    virtual bool decode(LayerGroupId layerGroupId, void const* srcBasePtr, PageIndexPair const* pageIndices,
        size_t numBasePages, cudaStream_t stream) noexcept
        = 0;
};

//! Creates the lossless default codec that concatenates hot pools into one cold-page blob.
[[nodiscard]] std::unique_ptr<IKvCacheColdPageCodec> createDefaultKvCacheColdPageCodec();

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
