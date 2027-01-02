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

#include "kv_cache_manager_v2/common.h"

#include "tensorrt_llm/common/assert.h"
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <variant>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// ---------------------------------------------------------------------------
// Cache tier configuration structs (mirrors _config.py)
// ---------------------------------------------------------------------------

struct GpuCacheTierConfig
{
    size_t quota = 0; // bytes
    // Place KV pages in per-locality-domain physical memory when the device exposes locality domains.
    bool enableLocalityDomains = false;

    [[nodiscard]] CacheTier tier() const noexcept
    {
        return CacheTier::GPU_MEM;
    }

    void validate() const
    {
        if (quota == 0)
            throw std::invalid_argument("GpuCacheTierConfig: quota must be > 0");
    }
};

struct HostCacheTierConfig
{
    size_t quota = 0; // bytes

    //! Upper bound this tier may ever be resized to, in bytes.
    //!
    //! The address range is reserved once at this size so that growing the tier
    //! only commits more of it and never moves the base address. Reserving costs
    //! address space, not memory. A resize past this bound is rejected.
    //!
    //! Defaults to the host memory the OS reports, which no allocation can
    //! exceed anyway.
    std::optional<size_t> maxQuota;

    //! Deprecated: set KVCacheManagerConfig::hostMemBacking instead. False here still makes the
    //! host memory's placement strict; the tier itself does not read it.
    bool allowRemoteNumaFallback = true;

    [[nodiscard]] CacheTier tier() const noexcept
    {
        return CacheTier::HOST_MEM;
    }

    void validate() const
    {
        if (quota == 0)
            throw std::invalid_argument("HostCacheTierConfig: quota must be > 0");
        if (maxQuota.has_value() && *maxQuota < quota)
            throw std::invalid_argument("HostCacheTierConfig: maxQuota must be >= quota");
    }
};

struct DiskCacheTierConfig
{
    size_t quota = 0; // bytes
    std::string path; // directory for temp files

    //! Upper bound of numIoThreads, matching KvCacheConfig.disk_io_threads.
    static constexpr int kMaxIoThreads = 256;

    //! Worker threads for asynchronous disk I/O, 0 to kMaxIoThreads. Process-wide: the first nonzero value starts the
    //! pool for the life of the process, and later values, including 0, do not change it. Without a pool, disk I/O is
    //! synchronous.
    int numIoThreads = 0;

    //! Keep a committed page's disk copy after a restore, so its next eviction to disk writes nothing.
    bool keepCopyAfterRestore = false;

    //! Also copy pages evicted GPU -> host to disk in the background, into free disk slots only and behind restores
    //! and required writes. Requires numIoThreads > 0 and a host tier right above this disk tier.
    bool writeThrough = false;

    //! Share of this tier's slots, 0 to 1, that retained copies (from keepCopyAfterRestore or writeThrough) may hold
    //! ahead of pages whose only copy is on disk. When the tier runs short, copies beyond the share are released
    //! before any of those pages is evicted, and write-through creates no copy beyond it. Copies within the share are
    //! released only for what evicting those pages cannot cover. 1 favors saving writes (write-bound deployments); a
    //! lower value keeps more distinct pages on disk (capacity-bound deployments).
    float protectedCopyFraction = 1.0F;

    //! Minimum target priority for pages promoted on reuse lock so promoted pages share the standard
    //! high-priority retention bucket (50) with other retained/rewind blocks.
    static constexpr Priority kMinDiskPromoteTargetPriority = 50;

    //! Minimum priority to write an unreferenced page to this disk tier. Requires a host tier right above this disk
    //! tier; otherwise a warning is logged and the threshold is disabled (treated as 0). Unreferenced pages below this
    //! priority skip disk write-through and drop instead of writing to disk unless they already have a valid retained
    //! disk copy (which keeps the no-write path). When this value exceeds max(coldTierOffloadMinPriority, 0), the
    //! eviction queues on the GPU and the host tier right above map [max(coldTierOffloadMinPriority, 0), P] (both ends
    //! included, where P = max(offloadMinPriority, kMinDiskPromoteTargetPriority), and GPU uses the largest P across
    //! enabled disk tiers) into one flat LRU bucket keyed at P so host-only pages compete by recency rather than being
    //! evicted ahead of older disk-eligible pages. Committed pages in [max(coldTierOffloadMinPriority, 0),
    //! offloadMinPriority) are promoted to P on a cache's first resume() lock or on a non-stale commit-dedup reuse
    //! lock (a request replayed via a fresh KvCache that matches the same blocks counts as a reuse lock). A private
    //! copy of a partially matched promoted page inherits the pre-promotion priority until a request explicitly claims
    //! a priority on the source page.
    Priority offloadMinPriority = 0;

    [[nodiscard]] CacheTier tier() const noexcept
    {
        return CacheTier::DISK;
    }

    void validate() const;
};

//! How a remote tier moves pages (storage/remoteTransfer.h). Donors must use the same one.
enum class RemoteTransport : int
{
    //! A NIXL transfer agent (executor::kv_cache::BaseTransferAgent): one-sided RDMA, concluded on the host.
    kNixl = 0,
    //! NVLink fabric memory mapped into this process, copied on the caller's stream.
    kFabric = 1,
};

//! Upper bound of the remote tier's timeouts: 1e6 s, as RemoteCacheConfig allows.
inline constexpr int64_t kMaxRemoteTimeoutMs = 1'000'000'000;

//! How a remote tier's pages move, apart from what memory it declares (RemoteCacheTierConfig).
struct RemoteTransferConfig
{
    RemoteTransport transport = RemoteTransport::kNixl;
    //! NIXL: how long one batch of transfers may take before the level fails (transfer_timeout_s), in (0,
    //! kMaxRemoteTimeoutMs]. Unused by FABRIC, whose copies run on the stream.
    int64_t timeoutMs = 30'000;
    //! NIXL only: the agent's backend parameters, passed as they are (e.g. UCX's {"device_list": "mlx5_0, mlx5_1"});
    //! empty uses the process's UCX environment.
    std::map<std::string, std::string> backendParams;

    bool operator==(RemoteTransferConfig const&) const = default;
};

//! Slots in host memory other processes donate (storage/remoteMem.h). Shares nothing with the disk tier.
struct RemoteCacheTierConfig
{
    size_t quota = 0; // bytes
    std::string path; // the rendezvous directory the donors publish into
    //! How long creating the level waits for donor capacity (RemoteCacheConfig.donor_wait_timeout_s), in (0,
    //! kMaxRemoteTimeoutMs].
    int64_t waitTimeoutMs = 900'000;
    //! Donors the job starts; once all have reported, a claim stops waiting. 0 if unknown.
    uint32_t expectedDonors = 0;
    //! Positive weights, one per layer group, that split the quota across layer groups instead of the hot level's
    //! ratio; normalized by the storage manager. Empty follows the hot level.
    std::vector<double> poolRatio;
    //! How the pages move.
    RemoteTransferConfig transfer;

    //! Upper bound of numIoThreads, matching DiskCacheTierConfig::kMaxIoThreads.
    static constexpr int kMaxIoThreads = 256;

    //! Worker threads for asynchronous host-concluded (NIXL) remote I/O, 0 to kMaxIoThreads. Per-manager: 0 keeps
    //! NIXL transfers synchronous on the caller thread; >0 runs a background worker pool ordered behind the caller's
    //! CUDA stream. Only valid with RemoteTransport::kNixl (fabric copies are already stream-ordered). When multiple
    //! remote levels are configured, all of them must use the same numIoThreads value.
    int numIoThreads = 0;

    //! Keep a committed page's remote copy after a restore, so its next eviction to this remote tier writes nothing.
    //! Keep false (exclusive mode) for RAM-sized remote tiers comparable in size to host memory, where retained
    //! duplicates reduce effective total capacity and prefix reuse; intended for oversized or write-limited tiers.
    bool keepCopyAfterRestore = false;

    //! Also copy pages evicted GPU -> host to this remote tier in the background, into free remote slots only and
    //! behind restores and required writes. Requires RemoteTransport::kNixl and numIoThreads > 0; like
    //! DiskCacheTierConfig::writeThrough, logs a warning and disables itself if there is no HOST_MEM tier immediately
    //! above this remote tier. Keep false (exclusive mode) for RAM-sized remote tiers where duplicate copies reduce
    //! effective capacity; async NIXL I/O (numIoThreads > 0) operates independently of writeThrough.
    bool writeThrough = false;

    //! Share of this tier's slots, 0 to 1, that retained copies (from keepCopyAfterRestore or writeThrough) may hold
    //! ahead of pages whose only copy is in this remote tier. Mirrors DiskCacheTierConfig::protectedCopyFraction;
    //! lower values (or disabling both retention options) preserve distinct blocks when capacity limits reuse.
    float protectedCopyFraction = 1.0F;

    //! Requested pinned page staging buffer size in bytes for remote transfers. 0 uses StorageManager's default
    //! (64 MiB). Larger values allow more concurrent asynchronous NIXL batches to stay in flight without stalling on
    //! staging reclamation.
    size_t stagingBufferBytes = 0;

    [[nodiscard]] CacheTier tier() const noexcept
    {
        return CacheTier::REMOTE;
    }

    void validate() const;
};

// Variant holding any tier config; an alternative's index is its CacheTier.
using CacheTierConfig
    = std::variant<GpuCacheTierConfig, HostCacheTierConfig, DiskCacheTierConfig, RemoteCacheTierConfig>;

// Helper to extract tier from a variant.
inline CacheTier cacheTierOf(CacheTierConfig const& cfg)
{
    return std::visit([](auto const& c) { return c.tier(); }, cfg);
}

inline size_t cacheTierQuota(CacheTierConfig const& cfg)
{
    return std::visit([](auto const& c) { return c.quota; }, cfg);
}

//! The configured ceiling on this tier's quota, where it has one. Only the host
//! tier reserves address space up front and so carries a maximum; the others are
//! bounded by the device or the filesystem.
inline std::optional<size_t> cacheTierMaxQuota(CacheTierConfig const& cfg)
{
    auto const* host = std::get_if<HostCacheTierConfig>(&cfg);
    return host != nullptr ? host->maxQuota : std::nullopt;
}

//! Controls whether a lifecycle participates in prefix matching and page reuse.
enum class ReusePolicy
{
    //! Commit reusable pages and require live-window coverage when matching a prefix.
    REQUIRED = 0,
    //! Keep request-local working pages; never publish or reuse them through the radix tree.
    PRIVATE = 1,
    //! Commit reusable pages without constraining the REQUIRED prefix match. The caller selects
    //! available groups at resume; missing or unselected groups use fresh pages for recomputation.
    //! These pages may be evicted independently without removing the REQUIRED prefix.
    //! Attention buffers require a sliding window.
    OPTIONAL = 2,
    //! REQUIRED for sink blocks, OPTIONAL for the sliding window: sinks constrain the prefix match and are
    //! claimed with it; the window is selected at resume, and ReuseGroupStatus::complete describes it.
    //! Attention layers only.
    SINK_REQUIRED_ONLY = 3,
};

// ---------------------------------------------------------------------------
// Buffer configuration (one buffer inside an attention or SSM layer).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// SelectionUnitLayout — where one selection unit's bytes sit inside a buffer.
//
// Buffer-relative, carrying no page offset: it describes the internal shape of the buffer,
// which is the part the model integration knows. The manager supplies the page offset from
// BufferAttr.
//
// Describes both sides of the copy: the fetch reads hot pages in ordinary slot layout and
// writes cells with the same structure, so one set of strides serves both, only the unit
// index differing. Codecs do not apply -- a codec transforms pages leaving the hot tier.
// ---------------------------------------------------------------------------
struct SelectionUnitLayout
{
    uint32_t numChunks;   //!< One per head for a head-major page; 1 otherwise.
    uint32_t chunkBytes;  //!< Contiguous bytes of one unit within one chunk.
    uint32_t chunkStride; //!< Distance between consecutive chunks.
    uint32_t unitStride;  //!< Distance between consecutive selection units.

    //! Derive the layout of a densely packed page.
    //!
    //! @param pageBytes One buffer's bytes for a whole page, i.e. BufferConfig::size.
    //! @param unitsPerPage Selection units the page holds.
    //! @param numChunks Pieces a unit is gathered from; see BufferConfig::sparseUnitChunks.
    static SelectionUnitLayout derive(size_t pageBytes, int unitsPerPage, int numChunks)
    {
        auto const chunkStride = static_cast<uint32_t>(pageBytes / static_cast<size_t>(numChunks));
        auto const chunkBytes = chunkStride / static_cast<uint32_t>(unitsPerPage);
        return SelectionUnitLayout{static_cast<uint32_t>(numChunks), chunkBytes, chunkStride, chunkBytes};
    }

    //! @param unitSize Bytes of one selection unit, i.e. size / unitsPerPage.
    void validate(size_t unitSize) const;
};

struct BufferConfig
{
    DataRole role;
    size_t size = 0; // bytes per page

    // If set, overrides tokens_per_block for this buffer.
    // Must be a divisor of KVCacheManagerConfig::tokensPerBlock.
    std::optional<int> tokensPerBlockOverride;

    bool isSparse = false; //!< Whether history uses the sparse attention lifecycle.

    //! Buffers may coalesce only when their group and expanded size match.
    //! This does not change their lifecycle or shared slot allocation.
    int coalescingGroup = 0;
    //! Pieces a selection unit is gathered from within its page. Sparse buffers only.
    //!
    //!   - **1** for a sequence-major page (`[token][head][dim]`), where a unit is one
    //!     contiguous range; also 1 for a single-head page, where the two orders coincide.
    //!   - **numHeads** for a head-major page (`[head][token][dim]`), where each head
    //!     contributes its own contiguous run.
    //!
    //! The rest of the layout follows from this, the layer's unit size and the page being
    //! densely packed, so a padded page is not expressible.
    int sparseUnitChunks = 1;

    //! Reuse policy of this buffer; nullopt inherits the layer's policy. Overrides can
    //! place buffers of one attention or SSM layer in different lifecycle groups.
    std::optional<ReusePolicy> reusePolicy;

    //! Smallest contiguous token group within each sparse chunk. Zero keeps whole-unit
    //! write-back. Token-major buffers use one; a four-token swizzle uses four.
    int sparseWriteBackGranularity = 0;

    [[nodiscard]] ReusePolicy effectiveReusePolicy(ReusePolicy layerPolicy) const noexcept
    {
        return reusePolicy.value_or(layerPolicy);
    }

    void validate() const;

    //! Where this buffer's selection units sit inside a page, given how many the layer
    //! divides a page into. Throws when the page cannot be divided as declared.
    [[nodiscard]] SelectionUnitLayout sparseLayout(int unitsPerPage) const
    {
        auto const pieces = static_cast<size_t>(sparseUnitChunks) * static_cast<size_t>(unitsPerPage);
        TLLM_CHECK_WITH_INFO(size != 0 && pieces != 0 && size % pieces == 0,
            "BufferConfig: size must divide evenly into sparseUnitChunks * units-per-page pieces");
        return SelectionUnitLayout::derive(size, unitsPerPage, sparseUnitChunks);
    }
};

// ---------------------------------------------------------------------------
// SparseCacheConfig — one layer's sparse fetch path.
//
// Every sparse buffer of a layer shares one resolve, one resident set and one recency
// order. Each Batch row's lease holds [selection][entry] metadata: layers sharing a
// selectionId share this metadata while keeping separate data cells; otherwise each
// layer has its own selection.
//
// Its presence is what configures the fetch path. A sparse buffer in a layer without it
// still gets sparse storage and locking; it simply has no GPU cache to read through.
// ---------------------------------------------------------------------------
struct SparseCacheConfig
{
    //! A probe word packs a cache slot beside a unit ordinal; both probe words use this many
    //! slot bits. Both fields reserve their all-ones value, so the compact 32-bit word's
    //! largest ordinal is two below 2^18.
    static constexpr uint32_t kProbeSlotBits = 14;
    static constexpr int32_t kMaxUnitOrdinal = static_cast<int32_t>((1U << (32 - kProbeSlotBits)) - 2U);
    //! Inclusive cap on the wide probe word's unit ordinals, chosen below what the word and
    //! SparseEntry's 24-bit ordinal could hold: 1 Mi units.
    static constexpr int32_t kMaxWideUnitOrdinal = 1 << 20;
    //! Maximum cache entries per selection supported by the sparse resolve probe.
    static constexpr int32_t kMaxCacheEntries = static_cast<int32_t>((1U << kProbeSlotBits) - 2U);

    //! At most 2^16 probe slots, at half load.
    static constexpr int32_t kMaxResolveRow = 1 << 15;

    //! Units one query selects for this layer. A request's selection row carries this many
    //! positions for each query it may feed a step.
    int numSelectedBlocks;

    //! Cells one buffer gets in a request's GPU cache, counting both populations: the
    //! history it caches and every unit still in flight.
    //!
    //! Two to four times numSelectedBlocks is the usual choice: a cache only as wide as the
    //! selection retains nothing between steps, so what it holds above the selection and
    //! the in-flight units is what survives to be hit next step. It must hold at least a
    //! full selection beside maxInFlightUnits() units, which are pinned while in flight.
    int maxCachedUnits;

    //! Original tokens one selection unit spans. A whole page is `tokensPerBlock`.
    //!
    //! Must divide KVCacheManagerConfig::tokensPerBlock; the quotient is how many units a
    //! page holds. It sets the sparse cache's granularity only: pages, page indices and
    //! index spaces all keep the manager's tokensPerBlock.
    int unitTokens;

    //! Layers whose selection is one selection, named so they can say so.
    //!
    //! A model that runs one indexer across several layers hands them all the same units
    //! every step. Naming that lets those layers share one resident set and one resolve,
    //! where otherwise each repeats the other's answer against its own copy of it.
    //!
    //! Unset means this layer selects for itself, and is read as the layer's own id -- so a
    //! layer that says nothing never shares, and no explicit id may name a layer that said
    //! nothing. Layers that do share must agree on the rest of this config.
    std::optional<int> selectionId;

    //! Cache a growing block before its last token is written. On first reservation,
    //! restore its existing prefix from host memory; each flush writes back only the tokens
    //! appended since the previous one, in the buffer's sparseWriteBackGranularity groups.
    //! False for compressed representations whose unit is produced only when complete.
    bool includePartialUnits = false;

    //! Use a wider shared-memory probe word for long unit ordinals.
    bool wideProbe = false;

    //! Largest unit ordinal this config's probe word accepts: kMaxUnitOrdinal, or
    //! kMaxWideUnitOrdinal with wideProbe.
    [[nodiscard]] int32_t maxUnitOrdinal() const noexcept
    {
        return wideProbe ? kMaxWideUnitOrdinal : kMaxUnitOrdinal;
    }

    //! The id this layer's selection goes by, which is its own when it named none.
    [[nodiscard]] int effectiveSelectionId(LayerId layerId) const noexcept
    {
        return selectionId.value_or(layerId);
    }

    //! Selection units one page holds, given the manager's tokensPerBlock.
    [[nodiscard]] int unitsPerPage(int tokensPerBlock) const
    {
        return tokensPerBlock / unitTokens;
    }

    //! Units a request can have in flight when its capacity leads its history by at most
    //! `maxInFlightTokens`. Both watermarks round down to units, so the gap spans the most
    //! units when history sits one token short of a unit boundary. A cache with partial units
    //! rounds capacity up instead, which validate() allows only for a single token in flight.
    [[nodiscard]] static constexpr int maxInFlightUnits(int maxInFlightTokens, int unitTokens) noexcept
    {
        // Rounded up after dividing, so a bound near INT_MAX cannot overflow.
        return maxInFlightTokens / unitTokens + static_cast<int>(maxInFlightTokens % unitTokens != 0);
    }

    //! `maxInFlightTokens` is KVCacheManagerConfig::sparseMaxInFlightTokens.
    void validate(int tokensPerBlock, int maxInFlightTokens) const;
};

// ---------------------------------------------------------------------------
// Layer type discriminator.
// ---------------------------------------------------------------------------

enum class LayerType : int
{
    ATTENTION = 0,
    SSM = 1,
};

// ---------------------------------------------------------------------------
// Attention layer configuration.
// ---------------------------------------------------------------------------

namespace detail
{

inline void validateNoDuplicateBufferRoles(std::vector<BufferConfig> const& buffers)
{
    std::unordered_set<DataRole> roles;
    for (auto const& buf : buffers)
    {
        TLLM_CHECK(roles.insert(buf.role).second);
    }
}

} // namespace detail

struct AttentionLayerConfig
{
    static constexpr LayerType type = LayerType::ATTENTION;

    LayerId layerId = 0;
    std::vector<BufferConfig> buffers;

    // nullopt = no sliding window.
    std::optional<int> slidingWindowSize;

    // nullopt or 0 = no sink tokens.
    std::optional<int> numSinkTokens;

    // Private working pages never constrain prefix matching or enter the tree.
    // Every buffer of an attention layer uses this policy.
    ReusePolicy reusePolicy = ReusePolicy::REQUIRED;
    //! The sparse fetch path for this layer's sparse buffers, if it has one.
    std::optional<SparseCacheConfig> sparseCache;

    [[nodiscard]] std::optional<int> windowSize() const noexcept
    {
        return slidingWindowSize;
    }

    void validate() const;
};

// ---------------------------------------------------------------------------
// SSM (State Space Model) layer configuration.
// ---------------------------------------------------------------------------

struct SsmLayerConfig
{
    static constexpr LayerType type = LayerType::SSM;

    LayerId layerId = 0;
    std::vector<BufferConfig> buffers;
    // Default policy of the layer's buffers; BufferConfig::reusePolicy may override it per buffer.
    ReusePolicy reusePolicy = ReusePolicy::REQUIRED;

    void validate() const
    {
        detail::validateNoDuplicateBufferRoles(buffers);
        for (auto const& buf : buffers)
        {
            if (buf.tokensPerBlockOverride.has_value())
            {
                throw std::invalid_argument("tokensPerBlockOverride not supported for SSM layers");
            }
            if (buf.isSparse)
            {
                throw std::invalid_argument("Sparse buffers are only supported for attention layers");
            }
            if (buf.effectiveReusePolicy(reusePolicy) == ReusePolicy::SINK_REQUIRED_ONLY)
            {
                throw std::invalid_argument("SINK_REQUIRED_ONLY is only supported for attention layers");
            }
            buf.validate();
        }
    }
};

using LayerConfig = std::variant<AttentionLayerConfig, SsmLayerConfig>;

inline std::vector<BufferConfig> const& layerBuffers(LayerConfig const& layer)
{
    return std::visit([](auto const& cfg) -> std::vector<BufferConfig> const& { return cfg.buffers; }, layer);
}

// ---------------------------------------------------------------------------
// Regions — buffers whose life cycle is declared rather than derived from a layer config.
// ---------------------------------------------------------------------------

//! What one unit of a region's allocation covers.
enum class RegionAllocationUnit : std::uint8_t
{
    kRequest,    //!< One slot per KV cache and beam, held for the cache's lifetime.
    kTokenBlock, //!< One page per token block. Not supported yet.
};

//! One buffer of a region. The layer id places the buffer in the per-layer address
//! space; the buffer's life cycle comes from its region.
struct RegionBuffer
{
    LayerId layerId = 0;
    BufferConfig buffer;
};

//! Buffers that share a life cycle of the region's own. The life cycle is never merged
//! with another one, even one whose parameters are equal.
//!
//! Only request regions with the PRIVATE reuse policy are supported: one slot per living
//! KV cache and beam, never published for reuse, returned when the cache closes. Each
//! buffer sits on a layer that has an SsmLayerConfig.
struct RegionConfig
{
    std::string name;
    RegionAllocationUnit allocationUnit = RegionAllocationUnit::kRequest;
    ReusePolicy reusePolicy = ReusePolicy::PRIVATE;
    std::vector<RegionBuffer> buffers;

    //! GPU slot count of the region's pool group. When set, the region's life cycle gets a
    //! pool group of its own with exactly this many hot-tier slots; ratio-based sizing at
    //! construction, in resize() and adjust(), and in tuner targets leaves that group at
    //! this size. A GPU quota too small to hold it is raised, as for the constraint floors.
    //! When unset, the region is sized by ratio like any other life cycle.
    std::optional<std::int64_t> fixedSlotCount;

    //! Checks of the region alone; KVCacheManagerConfig::validate() checks it against the layers.
    void validate() const;
};

// ---------------------------------------------------------------------------
// KVCacheDesc — describes one KV cache request's capacity and history length.
// Mirrors _config.py::KVCacheDesc.
// ---------------------------------------------------------------------------
struct KVCacheDesc
{
    int capacity = 0;
    int historyLength = 0;
    // Beam search does not replicate the whole cache. Blocks that lie entirely
    // inside the prompt are committed and canonicalized to beam 0 (see
    // KvCache::_appendBeams(), which skips ordinals below promptLength /
    // tokensPerBlock and every committed block); only the prompt tail onward is
    // replicated. Sizing that scales everything by beamWidth would cancel out in
    // the normalized pool ratio and leave the skew between life cycles in place,
    // so the split has to be modelled explicitly.
    int beamWidth = 1;
    int promptLength = 0;

    void validate() const
    {
        TLLM_CHECK(0 <= historyLength && historyLength <= capacity);
        TLLM_CHECK(beamWidth >= 1);
        TLLM_CHECK(0 <= promptLength);
    }

    // Value equality, mirroring the Python @dataclass(frozen=True) semantics the
    // bindings replace. Required so tests can compare descs by value.
    bool operator==(KVCacheDesc const& other) const noexcept
    {
        return capacity == other.capacity && historyLength == other.historyLength && beamWidth == other.beamWidth
            && promptLength == other.promptLength;
    }

    bool operator!=(KVCacheDesc const& other) const noexcept
    {
        return !(*this == other);
    }
};

// ---------------------------------------------------------------------------
// BatchDesc — a batch of requests that the KVCacheManager must support.
// Mirrors _config.py::BatchDesc.
// ---------------------------------------------------------------------------
struct BatchDesc
{
    std::vector<KVCacheDesc> kvCaches;
    int systemPromptLength = 0; // tokens shared by all requests (0 if no reuse)

    void validate() const
    {
        TLLM_CHECK(systemPromptLength >= 0);
        for (auto const& desc : kvCaches)
        {
            desc.validate();
        }
    }

    // Value equality, mirroring the Python @dataclass(frozen=True) semantics the
    // bindings replace. Uses KVCacheDesc::operator== elementwise.
    bool operator==(BatchDesc const& other) const noexcept
    {
        return systemPromptLength == other.systemPromptLength && kvCaches == other.kvCaches;
    }

    bool operator!=(BatchDesc const& other) const noexcept
    {
        return !(*this == other);
    }
};

// ---------------------------------------------------------------------------
// SWA scratch reuse configuration.
// ---------------------------------------------------------------------------
struct SwaScratchReuseConfig
{
    int maxRewindLen = 0;

    void validate() const
    {
        if (maxRewindLen < 0)
        {
            throw std::invalid_argument("SwaScratchReuseConfig: max_rewind_len must be non-negative");
        }
    }
};

// ---------------------------------------------------------------------------
// Pool rebalancing configuration (mirrors _config.py::PoolRebalanceConfig).
// Tunes the auto-tuner driven by KvCacheManager::needAdjustment / adjust.
// ---------------------------------------------------------------------------
struct PoolRebalanceConfig
{
    // Minimum number of sampled (closed) KvCaches observed before rebalancing is considered.
    int minSampledKvCaches = 2000;

    // Minimum time, in seconds, between successive rebalancing adjustments.
    double cooldownSecs = 120.0;

    // Number of newly sampled KvCaches between recomputations of the target pool ratios.
    int targetRatioUpdateInterval = 100;

    // How far a pool group's current ratio may drift from its target before a rebalance is
    // triggered, as a fraction of the smaller of the two. The comparison is symmetric, so
    // 0.25 means "rebalance once one of the two exceeds the other by more than 25%".
    float ratioTolerance = 0.25f;

    // Decay factor for the exponential moving averages (reused length, capacity, history
    // length) used to compute target pool ratios. Higher values react more slowly to change.
    double movingAverageDecay = 0.9999;

    void validate() const
    {
        if (minSampledKvCaches < 0)
        {
            throw std::invalid_argument("PoolRebalanceConfig: min_sampled_kv_caches must be non-negative");
        }
        if (!std::isfinite(cooldownSecs) || cooldownSecs < 0.0)
        {
            throw std::invalid_argument("PoolRebalanceConfig: cooldown_secs must be finite and non-negative");
        }
        if (targetRatioUpdateInterval <= 0)
        {
            throw std::invalid_argument("PoolRebalanceConfig: target_ratio_update_interval must be positive");
        }
        if (!std::isfinite(ratioTolerance) || ratioTolerance <= 0.0f)
        {
            throw std::invalid_argument("PoolRebalanceConfig: ratio_tolerance must be finite and > 0");
        }
        if (!std::isfinite(movingAverageDecay) || movingAverageDecay <= 0.0 || movingAverageDecay >= 1.0)
        {
            throw std::invalid_argument("PoolRebalanceConfig: moving_average_decay must be finite and in (0, 1)");
        }
    }
};

//! How the KV cache manager backs the host cache tier's memory. HostMemBacking applies it where the
//! memory is mapped; the tier takes the backed memory and does not read it.
struct HostMemBackingConfig
{
    //! The NUMA node for the pages instead of the one the GPU attaches to.
    std::optional<int> numaNode;

    //! Whether a page may come from another NUMA node when the chosen node cannot satisfy it.
    //!
    //! False keeps every page on that node, at the cost of capping the memory at one node's: a
    //! quota sized from total system memory cannot then be filled. True accepts a remote page,
    //! which the GPU reaches more slowly, rather than failing the allocation.
    //!
    //! False additionally requires that a memory policy be settable. Where the memory is
    //! mmap-backed, a container without CAP_SYS_NICE cannot set one, and the manager refuses to
    //! start rather than fall back to first touch -- which prefers the local node but takes a
    //! remote page instead of failing, and so would not be the strictness that was asked for.
    bool allowRemoteNumaFallback = true;

    void validate() const
    {
        if (numaNode && *numaNode < 0)
            throw std::invalid_argument("HostMemBackingConfig: numa_node must be >= 0");
    }
};

// ---------------------------------------------------------------------------
// Top-level KV cache manager configuration (mirrors _config.py::KVCacheManagerConfig).
// ---------------------------------------------------------------------------

struct KVCacheManagerConfig
{
    int tokensPerBlock = 0;

    // Ordered from warm (GPU) to cold (disk). First must be GPU memory.
    std::vector<CacheTierConfig> cacheTiers;

    // Layer configs (attention or SSM). Layer IDs must be unique.
    std::vector<LayerConfig> layers;

    // Regions, each with a life cycle of its own. A (layer, role) pair belongs to one layer
    // config or one region. Region life cycles are numbered after every layer life cycle,
    // in declaration order, so declaring a region never renumbers the layer groups.
    std::vector<RegionConfig> regions;

    // Suspend/resume threshold: if utilization > this, resuming will fail.
    float maxUtilForResume = 0.97f;

    // Try to reuse tokens from partially matched blocks.
    bool enablePartialReuse = true;

    // Tokens dropped from the tail of every prefix match.
    //
    // For a pool whose KV at position i is a function of tokens [0, i] this is 0: a match of
    // m tokens proves all m are reusable. Set it to D when the pool also holds state that
    // reads D tokens ahead -- one-model speculative decoding draft layers -- where a match
    // of m only describes the first m - D positions.
    //
    // Applied inside the match so a single tree walk yields the usable depth.
    int reuseMatchBackoff = 0;

    // Each match candidate is rounded down to a multiple of this after backoff and before
    // coverage validation. Must divide tokensPerBlock: whole-block KV connectors use
    // tokensPerBlock, and 1 keeps token-granular reuse.
    int reuseMatchAlignment = 1;

    // Constraint-based memory partitioning.
    std::vector<BatchDesc> constraints;   // batches that must always be supportable
    std::optional<BatchDesc> typicalStep; // typical step for initial ratio computation
    // One normalized hot-tier byte-quota weight per layer group. Cold initialization preserves the implied
    // layer-group slot-count proportions while accounting for cold page sizes. The group of a region with a
    // fixed slot count keeps its entry, which the hot tier ignores.
    std::optional<std::vector<float>> initialPoolRatio; // overrides inferred sizing inputs
    // Typical step that sizes the cold (host / disk) tiers' pool groups at cold page sizes. Unset, a cold
    // tier keeps the hot tier's per-layer-group slot-count proportions. A cold tier holds released pages
    // only, so its useful mix can differ (e.g. an idle hybrid conversation needs only its latest snapshot).
    std::optional<BatchDesc> coldTypicalStep;

    // When set, SWA layers reuse physical pages for out-of-window blocks during prefill.
    // Scratch blocks share coalesced slot sub-pages across blocks for the currently executing
    // layer, reducing peak memory. Trade-off: KV cache reuse is degraded because scratch blocks
    // have no preserved data after the step.
    std::optional<SwaScratchReuseConfig> swaScratchReuse;

    // If true, commit() records only the minimum cache snapshot reusable at the post-call
    // numCommittedTokens. Only the minimum amount of pages required for such reuse will be
    // preserved. Required when SSM layers are present.
    bool commitMinSnapshot = false;

    // Collect V2 KV cache allocation, reuse, and transfer statistics.
    bool enableStats = true;

    // Tuning for the pool rebalancing auto-tuner. Only consulted when the executor opts in.
    PoolRebalanceConfig poolRebalance;

    // Deployment-level guarantee that no request carries multi-modal content, so token
    // sequences never contain digests. Lets block-key hashing take the digest-free fast
    // path without scanning. A per-KvCache text_only override may only tighten this
    // (a text-only deployment forbids a request claiming otherwise). Default false.
    bool textOnly = false;

    // Host memory the GPU tier's host-backed pools may take, in bytes. Unset, the storage
    // manager sets it at construction to 80% of the host memory the host tiers' quotas leave,
    // and keeps that value.
    //
    // A sparse buffer's pages are host memory, so the device quota does not size them: a slot
    // spans every pool of its group, so their row count follows from the device-backed pools.
    // This only ever lowers a slot count, and pool groups share it by the same ratio that
    // divides the device quota.
    //
    // Honored exactly, as is the feasibility floor `constraints` implies; the pool ratio is
    // what gives way between them. They can only conflict if the floors alone exceed this
    // budget, which construction rejects.
    std::optional<size_t> hostSparsePoolQuota;

    // Tokens a request with a sparse fetch path may hold between its history length and its
    // capacity. Those tokens are in flight: a unit they complete has no host copy until
    // history passes it, so its GPU cache cell is pinned until then, and every layer's
    // sparse cache must hold the units this many tokens span beside a full selection.
    //
    // One is a step that writes a single token per request and keeps it. A step that writes
    // several tokens and keeps a prefix of them needs the widest gap a request reaches
    // between one history advance and the next.
    int sparseMaxInFlightTokens = 1;

    // Query tokens a request with a sparse fetch path may feed one step. A fetch takes one
    // selection row per request, this many selections of numSelectedBlocks back to back, and
    // resolves the row as one list, so every unit the request's queries name is resident
    // together.
    //
    // A cache must hold one query's selection beside the in-flight units, not the whole row:
    // the queries of a request select overlapping history, and a unit they share takes one
    // cell. A row whose distinct units outnumber the cells the cache can give them cannot be
    // resolved, and the step that fetches it is fatal to the process. A cache of this many
    // selections beside the in-flight units holds every row.
    int sparseQueriesPerRequest = 1;

    // Publish a finalized partial block for reuse when committing stops.
    // Beam search disables this while retaining full-block reuse.
    bool enablePartialCommit = true;

    // Unreferenced GPU pages below this priority are dropped instead of offloaded.
    Priority coldTierOffloadMinPriority = kDefaultColdTierOffloadMinPriority;

    HostMemBackingConfig hostMemBacking;

    //! Reuse released host slots between batches when locking a large prefix.
    bool batchHostRestores = false;

    bool enableSwaScratchReuse() const noexcept
    {
        return swaScratchReuse.has_value();
    }

    void validate() const;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
