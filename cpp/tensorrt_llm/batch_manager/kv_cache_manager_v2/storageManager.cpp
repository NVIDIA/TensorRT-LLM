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

#include "kv_cache_manager_v2/storageManager.h"
#include "kv_cache_manager_v2/batchedPageCopy.h"
#include "kv_cache_manager_v2/blockRadixTree.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/copyEngine.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/localityDomain.h"
#include "kv_cache_manager_v2/page.h"
#include "kv_cache_manager_v2/stagingBuffer.h"
#include "kv_cache_manager_v2/storage/remoteMem.h"
#include "kv_cache_manager_v2/utils/copyUtils.h"
#include "kv_cache_manager_v2/utils/cudaContextScope.h"
#include "kv_cache_manager_v2/utils/funcGuard.h"
#include "kv_cache_manager_v2/utils/hostMem.h"
#include "kv_cache_manager_v2/utils/math.h"
#include "kv_cache_manager_v2/utils/optionalGilRelease.h"
#include "kv_cache_manager_v2/utils/staticHostMem.h"
#include "tensorrt_llm/common/logger.h"

#include "tensorrt_llm/common/assert.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <variant>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// ---------------------------------------------------------------------------
// LifeCyclePoolGroupMapping
// ---------------------------------------------------------------------------

LifeCyclePoolGroupMapping::LifeCyclePoolGroupMapping(TypedVec<LifeCycleId, PoolGroupIndex> forward)
    : mForward(std::move(forward))
{
    size_t numPoolGroups = 0;
    for (PoolGroupIndex poolGroup : mForward)
    {
        TLLM_CHECK_WITH_INFO(poolGroup >= PoolGroupIndex{0}, "Pool group index must be non-negative");
        numPoolGroups = std::max(numPoolGroups, static_cast<size_t>(poolGroup.value()) + 1);
    }
    TLLM_CHECK_WITH_INFO(numPoolGroups <= static_cast<size_t>(std::numeric_limits<int>::max()), "Too many pool groups");
    TLLM_CHECK_WITH_INFO(
        mForward.stdSize() <= static_cast<size_t>(std::numeric_limits<int>::max()), "Too many lifecycles");

    mPoolGroupOffsets.assign(numPoolGroups + 1, 0);
    for (PoolGroupIndex poolGroup : mForward)
    {
        ++mPoolGroupOffsets.at(static_cast<size_t>(poolGroup.value()) + 1);
    }
    for (size_t poolGroup = 0; poolGroup < numPoolGroups; ++poolGroup)
    {
        TLLM_CHECK_WITH_INFO(mPoolGroupOffsets[poolGroup + 1] > 0, "Pool group indices must be canonical");
    }
    std::partial_sum(mPoolGroupOffsets.begin(), mPoolGroupOffsets.end(), mPoolGroupOffsets.begin());

    mInverse.resize(mForward.stdSize());
    auto next = mPoolGroupOffsets;
    for (LifeCycleId lifeCycle{0}; lifeCycle < mForward.size(); ++lifeCycle)
    {
        size_t const poolGroup = static_cast<size_t>(mForward[lifeCycle].value());
        mInverse[next[poolGroup]++] = lifeCycle;
    }
}

PoolGroupIndex LifeCyclePoolGroupMapping::poolGroup(LifeCycleId lifeCycle) const
{
    return mForward.at(lifeCycle);
}

Span<LifeCycleId const> LifeCyclePoolGroupMapping::lifeCycles(PoolGroupIndex poolGroup) const
{
    TLLM_CHECK_WITH_INFO(poolGroup >= PoolGroupIndex{0}, "Pool group index must be non-negative");
    size_t const index = static_cast<size_t>(poolGroup.value());
    size_t const begin = mPoolGroupOffsets.at(index);
    size_t const end = mPoolGroupOffsets.at(index + 1);
    return Span<LifeCycleId const>{mInverse.data() + begin, static_cast<int>(end - begin)};
}

PoolGroupIndex LifeCyclePoolGroupMapping::numPoolGroups() const noexcept
{
    return PoolGroupIndex{static_cast<int>(mPoolGroupOffsets.empty() ? 0 : mPoolGroupOffsets.size() - 1)};
}

// ---------------------------------------------------------------------------
// CacheLevelManager
// ---------------------------------------------------------------------------

CacheLevelManager::CacheLevelManager(TypedVec<LifeCycleId, PoolGroupIndex> const& lifeCycleGrouping, CacheLevel cl,
    CacheTierConfig const& tierConfig, TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
    TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, PooledPhysMemAllocator* gpuPhysMemAllocator,
    HostMemBackingOptions const& options, std::optional<size_t> sparseReservation,
    SharedPtr<RemoteMemClient> remoteClient)
    : cacheLevel(cl)
    , cacheTier(cacheTierOf(tierConfig))
    , controller(lifeCycleGrouping, cl)
{
    TLLM_CHECK((cacheTier == CacheTier::GPU_MEM) == (gpuPhysMemAllocator != nullptr));
    storage = createCacheLevelStorage(tierConfig, slotDescList, slotCountList, gpuPhysMemAllocator, options,
        sparseReservation, std::move(remoteClient));
}

// ---------------------------------------------------------------------------
// StorageManager constructor helpers
// ---------------------------------------------------------------------------

namespace
{

bool isGpuAccessibleMemory(CacheTier tier) noexcept
{
    return tier == CacheTier::GPU_MEM || tier == CacheTier::HOST_MEM;
}

bool isRemoteTier(CacheTierConfig const& tier) noexcept
{
    return std::holds_alternative<RemoteCacheTierConfig>(tier);
}

//! A remote level's own split of its quota across layer groups (RemoteCacheTierConfig::poolRatio), normalized;
//! nullopt where the level follows the hot level's ratio. Throws when the entry count is not one per layer group.
std::optional<TypedVec<LifeCycleId, float>> remotePoolRatioOf(CacheTierConfig const& tier, LifeCycleId numLifeCycles)
{
    auto const* remote = std::get_if<RemoteCacheTierConfig>(&tier);
    if (remote == nullptr || remote->poolRatio.empty())
    {
        return std::nullopt;
    }
    auto const& weights = remote->poolRatio;
    TLLM_CHECK_WITH_INFO(weights.size() == toSizeT(numLifeCycles),
        "remote pool ratio: %zu entries for %zu layer groups", weights.size(), toSizeT(numLifeCycles));
    double const sum = std::accumulate(weights.begin(), weights.end(), 0.0);
    TypedVec<LifeCycleId, float> ratio(numLifeCycles, 0.F);
    for (LifeCycleId lc{0}; lc < numLifeCycles; ++lc)
    {
        ratio[lc] = static_cast<float>(weights[toSizeT(lc)] / sum);
    }
    return ratio;
}

// The host sparse pool quota an unset configuration gets: 80% of the host memory the host
// tiers' quotas leave. Host tiers configured past physical memory leave none.
size_t defaultHostSparsePoolQuota(TypedVec<CacheLevel, CacheTierConfig> const& cacheTiers)
{
    size_t hostTierQuota = 0;
    for (auto const& tier : cacheTiers)
    {
        if (cacheTierOf(tier) == CacheTier::HOST_MEM)
        {
            hostTierQuota += cacheTierQuota(tier);
        }
    }
    size_t const total = hostTotalMemory();
    size_t const remaining = total > hostTierQuota ? total - hostTierQuota : 0;
    return remaining / 5 * 4;
}

// Compute the slot-to-page-indices scale factors.
// For each (lcId, poolIdx), scale = numBuffersInCoalescedSlot.
// Python: _slot_to_page_indices[lc_id][pool_idx] = numBuffers
TypedVec<LifeCycleId, TypedVec<PoolIndex, int>> computeSlotToPageIndices(StorageConfig const& config)
{
    LifeCycleId numLc = config.numLifeCycles();
    TypedVec<LifeCycleId, TypedVec<PoolIndex, int>> result(numLc);

    auto const& slotDescList = config.slotDescList;
    auto const& grouping = config.lifeCycleGrouping();

    for (LifeCycleId lcId{0}; lcId < result.size(); ++lcId)
    {
        PoolGroupIndex pgIdx = grouping[lcId];
        SlotDesc const& sd = slotDescList.at(pgIdx);
        // Find the variant that corresponds to this lifecycle.
        for (auto const& variant : sd.variants)
        {
            if (variant.lifeCycleId == lcId)
            {
                // Each coalesced buffer contributes its numBuffers as the scale.
                result[lcId].reserve(variant.coalescedBuffers.size());
                for (auto const& cb : variant.coalescedBuffers)
                    result[lcId].push_back(cb.numBuffers());
                break;
            }
        }
        TLLM_CHECK_WITH_INFO(!result[lcId].empty(), "Lifecycle %d has no SlotDescVariant", lcId.value());
    }
    return result;
}

SlotId toSlotId(int32_t pageIndex)
{
    TLLM_CHECK_DEBUG(pageIndex >= 0);
    return SlotId{pageIndex};
}

//! Drop a page-index buffer kept across calls (thread_local) once a large batch has grown it past 1 MiB.
void trimRetainedPageIndices(std::vector<PageIndexPair>& pageIndices)
{
    constexpr size_t kMaxRetainedPageIndexPairs = (1u << 20u) / sizeof(PageIndexPair);
    if (pageIndices.capacity() > kMaxRetainedPageIndexPairs)
    {
        std::vector<PageIndexPair>().swap(pageIndices);
    }
}

void sortFallenPagesByPriority(
    TypedVec<LifeCycleId, std::deque<SharedPtr<Page>, PoolAllocator<SharedPtr<Page>>>>& fallenPages)
{
    auto const byPriority = [](auto const& lhs, auto const& rhs) { return lhs->priority() < rhs->priority(); };
    for (auto& pages : fallenPages)
    {
        if (!std::is_sorted(pages.begin(), pages.end(), byPriority))
        {
            std::stable_sort(pages.begin(), pages.end(), byPriority);
        }
    }
}

//! Whether a page's bytes can no longer change, so a disk copy or read-in-place lock stays valid even if the page
//! was unlinked from the radix tree by a higher-precision replacement. A committed page is final once its block is
//! full: a request that commits a partial tail keeps decoding into the same slot.
bool hasFinalContent(Page const& page, int tokensPerBlock) noexcept
{
    if (!page.isCommitted())
    {
        return false;
    }
    auto const& committed = static_cast<CommittedPage const&>(page);
    return committed.numTokensInBlock >= tokensPerBlock;
}

} // namespace

template <typename Submit>
bool StorageManager::submitColdPageCodec(
    PageIndexLocation location, PageIndexPair const* pageIndices, size_t numPages, CUstream stream, Submit&& submit)
{
    if (location == PageIndexLocation::kHost || numPages == 0)
    {
        return submit(pageIndices, numPages, stream);
    }
    if (location != PageIndexLocation::kDevice || pageIndices == nullptr || !mIndexStagingManager)
    {
        return false;
    }
    TLLM_CHECK_WITH_INFO(
        numPages <= std::numeric_limits<size_t>::max() / sizeof(PageIndexPair), "Codec index array is too large");

    size_t offset = 0;
    while (offset < numPages)
    {
        size_t const remainingBytes = (numPages - offset) * sizeof(PageIndexPair);
        auto device = mIndexStagingManager->acquire(sizeof(PageIndexPair),
            std::min(remainingBytes, kMaxIndexBatchBytes), sizeof(PageIndexPair), alignof(PageIndexPair), stream);
        size_t const chunkPages = std::min(numPages - offset, device.size() / sizeof(PageIndexPair));
        TLLM_CHECK_DEBUG(chunkPages > 0);
        // The index vector is ephemeral. The helper captures it before returning while the device update remains
        // asynchronous.
        copyToDeviceSyncSource(static_cast<CUdeviceptr>(device.address()), pageIndices + offset, chunkPages, stream);

        if (!submit(reinterpret_cast<PageIndexPair const*>(device.address()), chunkPages, stream))
        {
            return false;
        }
        offset += chunkPages;
    }
    return true;
}

// ---------------------------------------------------------------------------
// StorageManager
// ---------------------------------------------------------------------------

StorageManager::StorageManager(LifeCycleRegistry const& lifeCycles, StorageConfig const& config, int tokensPerBlock,
    std::unique_ptr<IKvCacheColdPageCodec> coldPageCodec, std::optional<SwaScratchReuseConfig> swaScratchReuse,
    std::optional<BatchDesc> const& typicalBatch, std::vector<BatchDesc> const& constraints,
    std::optional<std::vector<float>> const& initialPoolRatio, std::shared_ptr<EventSink> eventSink,
    float maxUtilForResume, Priority coldTierOffloadMinPriority, std::optional<BatchDesc> const& coldTypicalBatch,
    bool enableStats)
    : StorageManager(
        lifeCycles, config, tokensPerBlock,
        [&]()
        {
            std::vector<std::unique_ptr<IKvCacheColdPageCodec>> v;
            if (coldPageCodec != nullptr)
                v.push_back(std::move(coldPageCodec));
            return v;
        }(),
        std::move(swaScratchReuse), typicalBatch, constraints, initialPoolRatio, std::move(eventSink), maxUtilForResume,
        coldTierOffloadMinPriority, coldTypicalBatch, enableStats)
{
}

StorageManager::StorageManager(LifeCycleRegistry const& lifeCycles, StorageConfig const& config, int tokensPerBlock,
    std::vector<std::unique_ptr<IKvCacheColdPageCodec>> coldPageCodecs,
    std::optional<SwaScratchReuseConfig> swaScratchReuse, std::optional<BatchDesc> const& typicalBatch,
    std::vector<BatchDesc> const& constraints, std::optional<std::vector<float>> const& initialPoolRatio,
    std::shared_ptr<EventSink> eventSink, float maxUtilForResume, Priority coldTierOffloadMinPriority,
    std::optional<BatchDesc> const& coldTypicalBatch, bool enableStats)
    : mEnableStats(enableStats)
    , mTokensPerBlock(tokensPerBlock)
    , mUsesDefaultConcatCodec(coldPageCodecs.empty() || coldPageCodecs[0] == nullptr)
    , mLifeCycles(lifeCycles)
    , mEventSink(std::move(eventSink))
    , mColdTierOffloadMinPriority(coldTierOffloadMinPriority)
    , mHotPoolGroupMapping(config.lifeCycleGrouping())
    , mSwaScratchReuse(std::move(swaScratchReuse))
{
    // Extract per-tier multi-level attributes directly from cacheTiers and compile mTransitions once as the
    // single authoritative source of truth for per-level formats, read-in-place flags, and eviction routes.
    auto const levelSpecs = extractTierLevelSpecs(config.cacheTiers);
    mUsesExplicitRouting = hasExplicitLevelSpecs(levelSpecs);
    std::vector<CacheFormat> legacyLabels;
    if (!mUsesExplicitRouting)
    {
        if (coldPageCodecs.size() > 1)
        {
            throw std::invalid_argument("Multiple cold-page codecs require setting codec_index on cache_tiers entries");
        }
        bool const codecGiven = !coldPageCodecs.empty() && coldPageCodecs[0] != nullptr;
        CacheFormat const legacyFormat = codecGiven ? 1 : kNativeFormat;
        legacyLabels.assign(config.cacheTiers.stdSize(), legacyFormat);
        legacyLabels[0] = kNativeFormat;
    }
    mTransitions = LevelTransitionMatrix(levelSpecs, legacyLabels);
    std::vector<bool> layoutUsed;
    if (mUsesExplicitRouting)
    {
        CacheFormat maxFormat = kNativeFormat;
        for (CacheLevel level{1}; level < config.cacheTiers.size(); ++level)
        {
            maxFormat = std::max(maxFormat, mTransitions.format(level));
        }
        layoutUsed.assign(static_cast<size_t>(maxFormat) + 1, false);
        for (CacheLevel level{1}; level < config.cacheTiers.size(); ++level)
        {
            layoutUsed[static_cast<size_t>(mTransitions.format(level))] = true;
        }
        for (size_t f = 1; f < layoutUsed.size(); ++f)
        {
            bool const hasCodec = (f - 1) < coldPageCodecs.size() && coldPageCodecs[f - 1] != nullptr;
            if (layoutUsed[f] && !hasCodec)
            {
                throw std::invalid_argument(
                    "Cache codec_index " + std::to_string(f - 1) + " needs a registered cold-page codec");
            }
        }
        for (size_t idx = 0; idx < coldPageCodecs.size(); ++idx)
        {
            size_t const f = idx + 1;
            if (coldPageCodecs[idx] != nullptr && (f >= layoutUsed.size() || !layoutUsed[f]))
            {
                throw std::invalid_argument(
                    "A cold-page codec was given at index " + std::to_string(idx) + " but no cache level uses it");
            }
        }
        mFormatLayouts.resize(layoutUsed.size());
        bool anyLayoutPopulated = false;
        if (layoutUsed[0])
        {
            mFormatLayouts[0].emplace(createDefaultKvCacheColdPageCodec());
            anyLayoutPopulated = true;
        }
        for (size_t f = 1; f < layoutUsed.size(); ++f)
        {
            if (layoutUsed[f])
            {
                mFormatLayouts[f].emplace(std::move(coldPageCodecs[f - 1]));
                anyLayoutPopulated = true;
            }
        }
        if (!anyLayoutPopulated)
        {
            // Keep the default lossless codec available for external connectors (KvCacheManager::coldPageCodec()).
            mFormatLayouts[0].emplace(createDefaultKvCacheColdPageCodec());
        }
    }
    else
    {
        bool const codecGiven = !coldPageCodecs.empty() && coldPageCodecs[0] != nullptr;
        CacheFormat const legacyFormat = codecGiven ? 1 : kNativeFormat;
        mFormatLayouts.resize(static_cast<size_t>(legacyFormat) + 1);
        mFormatLayouts[static_cast<size_t>(legacyFormat)].emplace(
            codecGiven ? std::move(coldPageCodecs[0]) : createDefaultKvCacheColdPageCodec());
    }
    mLayerToLifeCycleIds = config.layerToLifeCycleIds();
    mSlotToPageIndices = computeSlotToPageIndices(config);
    mBufferAttr = config.bufferAttributes();
    // Register hot tier first; cold tiers follow after codecs report their page sizes.
    TLLM_CHECK(appendLevelSlotDescList(config.slotDescList) == kHotLevel);

    if (hasReadInPlaceLevels())
    {
        mReadInPlaceKind = readInPlaceKinds(mLifeCycles, config.slotDescList, config.lifeCycleGrouping());
    }

    // A scratch slot serves one layer at a time. Reserve the largest layer share
    // across the coalesced pools of each lifecycle, retaining exact fractions.
    mSlotUtilFracMax.resize(lifeCycles.size(), Rational{0, 1});
    for (auto const& slotDesc : config.slotDescList)
    {
        for (auto const& variant : slotDesc.variants)
        {
            for (auto const& buffers : variant.coalescedBuffers)
            {
                std::unordered_map<LayerId, int> counts;
                for (auto const& buffer : buffers.bufferIds)
                {
                    ++counts[buffer.layerId];
                }
                for (auto const& [layer, count] : counts)
                {
                    Rational const fraction{count, buffers.numBuffers()};
                    auto& maximum = mSlotUtilFracMax[variant.lifeCycleId];
                    if (fraction > maximum)
                    {
                        maximum = fraction;
                    }
                }
            }
        }
    }

    auto const& hotLifeCycleGrouping = lifeCycleGrouping(kHotLevel);
    auto const& hotSlotDescList = slotDescList(kHotLevel);
    TLLM_CHECK_DEBUG(std::all_of(hotLifeCycleGrouping.begin(), hotLifeCycleGrouping.end(),
        [this](PoolGroupIndex pg) { return pg < numPoolGroups(); }));
    TLLM_CHECK_DEBUG(numPoolGroups()
        == PoolGroupIndex{static_cast<int>(
            std::set<PoolGroupIndex>(hotLifeCycleGrouping.begin(), hotLifeCycleGrouping.end()).size())});

    // Build one CacheLevelManager per tier.
    TLLM_CHECK_DEBUG(!config.cacheTiers.empty());
    bool const hasExternalTier = config.cacheTiers.size() > CacheLevel{1}
        && std::any_of(config.cacheTiers.begin() + 1, config.cacheTiers.end(),
            [](CacheTierConfig const& tierConfig) { return !isGpuAccessibleMemory(cacheTierOf(tierConfig)); });
    TLLM_CHECK_DEBUG_WITH_INFO(
        std::holds_alternative<GpuCacheTierConfig>(config.cacheTiers[kHotLevel]), "First cache tier must be GPU");

    // Every pool's size, and which of them are sparse. One array of sizes, so the two budgets
    // cannot disagree about what a pool costs; the selector only says who pays.
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> slotSizeLists;
    TypedVec<PoolGroupIndex, std::vector<PoolIndex>> sparsePools;
    slotSizeLists.reserve(hotSlotDescList.size());
    sparsePools.reserve(hotSlotDescList.size());
    for (auto const& sd : hotSlotDescList)
    {
        auto const all = sd.slotSizeList();
        std::vector<PoolIndex> sparse;
        size_t dense = 0;
        for (PoolIndex p{0}; p < all.size(); ++p)
        {
            if (sd.isSparse(p))
            {
                sparse.push_back(p);
            }
            else
            {
                ++dense;
            }
        }
        // Only the GPU tier needs this: sparsity exists at the hot level alone, so a cold
        // level's groups size entirely from their own quota.
        TLLM_CHECK_WITH_INFO(dense > 0,
            "A pool group must hold at least one non-sparse pool; a wholly sparse group has no device "
            "bytes from which to size its slots");
        slotSizeLists.push_back(all);
        sparsePools.push_back(std::move(sparse));
    }

    auto const& gpuTierConfig = std::get<GpuCacheTierConfig>(config.cacheTiers[kHotLevel]);
    size_t const gpuQuota = cacheTierQuota(config.cacheTiers[kHotLevel]);
    size_t const gpuTierGranularity = tierAllocationGranularity(CacheTier::GPU_MEM, gpuQuota);
    mNumLocalityDomains = resolveNumLocalityDomains(gpuTierConfig.enableLocalityDomains);
    if (mNumLocalityDomains > 1)
    {
        // Each domain can strand up to one partial chunk per pool group. A slot size with a small power-of-two
        // factor makes that chunk large; past this bound the split wastes more memory than locality is worth.
        size_t chunkBytes = 0;
        for (auto const& slotSizeList : slotSizeLists)
        {
            chunkBytes += localityDomainChunkSlots(slotSizeList, gpuTierGranularity)
                * std::accumulate(slotSizeList.begin(), slotSizeList.end(), size_t{0});
        }
        size_t const maxChunkBytes = std::max(gpuQuota / mNumLocalityDomains / 16, 64 * gpuTierGranularity);
        if (chunkBytes > maxChunkBytes)
        {
            TLLM_LOG_WARNING(
                "KVCacheManagerV2: locality domains disabled; the slot sizes need %zu MiB chunks per domain, above "
                "the %zu MiB limit",
                chunkBytes >> 20, maxChunkBytes >> 20);
            mNumLocalityDomains = 1;
        }
    }
    mGpuPhysMemAllocator = std::make_unique<PooledPhysMemAllocator>(gpuTierGranularity, mNumLocalityDomains);
    size_t const gpuGranularity = mGpuPhysMemAllocator->physMemSize();

    // Constraints are hot-level feasibility floors. They are scaled by
    // 1/maxUtilForResume because KvCache::resume rejects a pool group above that
    // utilization. Other levels need only the structural one-slot floor.
    mHotMinSlots
        = computePoolGroupMinSlotsFromConstraints(constraints, tokensPerBlock, mSwaScratchReuse, maxUtilForResume);

    // A fixed-capacity group's floor is its fixed size, so every quota check reserves it. Like the
    // elastic floors, it raises a GPU quota that is too small to hold all floors.
    mFixedSlots = config.fixedSlotCounts;
    if (mFixedSlots.empty())
    {
        mFixedSlots = FixedSlotCounts(numPoolGroups(), std::nullopt);
    }
    TLLM_CHECK_WITH_INFO(mFixedSlots.size() == numPoolGroups(), "Fixed slot counts must cover every pool group");
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(); ++pgIdx)
    {
        if (auto const fixed = mFixedSlots[pgIdx])
        {
            mHotMinSlots[pgIdx] = *fixed;
        }
    }

    // Derive hot-tier lifecycle byte weights. Cold initialization preserves the slot-count proportions implied by
    // those weights while accounting for the cold representation's page sizes.
    TypedVec<LifeCycleId, float> lifeCycleRatio;
    //! The slots of every life cycle the ratio was made from (none for a given ratio).
    std::optional<TypedVec<LifeCycleId, SlotCount>> ratioSlots;
    if (initialPoolRatio.has_value())
    {
        if (initialPoolRatio->size() != toSizeT(numLifeCycles()))
        {
            throw std::invalid_argument("initial_pool_ratio length must match number of layer groups");
        }
        if (std::any_of(initialPoolRatio->begin(), initialPoolRatio->end(), [](float ratio) { return ratio <= 0.0F; }))
        {
            throw std::invalid_argument("initial_pool_ratio values must be positive");
        }

        constexpr double kExpectedRatioSum = 1.0;
        constexpr double kRatioSumTolerance = 1e-6;
        double const ratioSum = std::accumulate(initialPoolRatio->begin(), initialPoolRatio->end(), 0.0);
        if (!std::isfinite(ratioSum) || std::abs(ratioSum - kExpectedRatioSum) > kRatioSumTolerance)
        {
            throw std::invalid_argument("initial_pool_ratio values must sum to 1.0");
        }
        lifeCycleRatio = TypedVec<LifeCycleId, float>(*initialPoolRatio);
    }
    else if (typicalBatch.has_value())
    {
        ratioSlots = typicalSlotsForBatch(*typicalBatch, tokensPerBlock, mSwaScratchReuse);
        lifeCycleRatio = normalizeToRatio(slotsToBytes(*ratioSlots, gpuGranularity, sparsePools));
    }
    else if (!constraints.empty())
    {
        ratioSlots = computeSlotsFromConstraints(constraints, tokensPerBlock, mSwaScratchReuse, maxUtilForResume);
        lifeCycleRatio = normalizeToRatio(slotsToBytes(*ratioSlots, gpuGranularity, sparsePools));
    }
    else
    {
        // Fallback: average history length 2048.
        BatchDesc fallback;
        fallback.kvCaches.push_back(KVCacheDesc{2049, 2048});
        ratioSlots = typicalSlotsForBatch(fallback, tokensPerBlock, mSwaScratchReuse);
        lifeCycleRatio = normalizeToRatio(slotsToBytes(*ratioSlots, gpuGranularity, sparsePools));
    }

    auto const hotRatio = toPoolGroupRatio(kHotLevel, lifeCycleRatio);

    // Checked before any level exists, so a malformed ratio fails construction before remote memory is claimed.
    mHasRemoteLevel = std::any_of(config.cacheTiers.begin(), config.cacheTiers.end(), isRemoteTier);
    TypedVec<CacheLevel, std::optional<TypedVec<LifeCycleId, float>>> remotePoolRatios;
    for (auto const& tier : config.cacheTiers)
    {
        remotePoolRatios.push_back(remotePoolRatioOf(tier, numLifeCycles()));
    }

    mLevels.reserve(config.cacheTiers.size());

    // A sparse pool's hot pages are host memory. Its bytes are excluded from the GPU quota
    // rather than sized from it: a slot spans every pool of its group, so a sparse pool's
    // row count follows from the group's device-backed pools, which the quota does size.
    // Those pages still need host memory, so an unset quota is filled in here and kept: it
    // bounds the slot counts and each sparse pool's address-space reservation alike.
    mHostSparsePoolQuota = config.hostSparsePoolQuota.has_value() ? *config.hostSparsePoolQuota
                                                                  : defaultHostSparsePoolQuota(config.cacheTiers);
    auto const hotSecondBudget = _secondaryBudget(sparsePools, hostMemSizeGranularity(), mHostSparsePoolQuota);
    // Compressed GPU levels share the GPU budget with level 0. Layer groups not read in place keep their full-budget
    // level-0 floors, and compressed levels split only the remaining compressible GPU budget.
    TypedVec<CacheLevel, std::optional<size_t>> readInPlaceQuotas(config.cacheTiers.size(), std::nullopt);
    auto const& gpuReadLevels = readInPlaceLevels();
    TypedVec<LifeCycleId, bool> readThere(numLifeCycles(), false);
    TypedVec<PoolGroupIndex, bool> readPoolGroup;
    auto hotTierConfig = config.cacheTiers[kHotLevel];
    auto whole = std::get<GpuCacheTierConfig>(hotTierConfig);
    TypedVec<PoolGroupIndex, SlotCount> hotFloors;
    auto const distributeReadQuota = [&](size_t totalReadBytes)
    {
        size_t origTotal = 0;
        for (CacheLevel const lv : gpuReadLevels)
        {
            origTotal += cacheTierQuota(config.cacheTiers[lv]);
        }
        // Reserve one allocation granule per compressed level first when budget permits, so no level rounds down
        // to zero and silently inflates aggregate GPU memory when structural minimums are enforced later.
        size_t const numRead = gpuReadLevels.size();
        size_t const basePerLevel = (totalReadBytes >= gpuGranularity * numRead) ? gpuGranularity : 0;
        size_t const extraBudget = totalReadBytes - basePerLevel * numRead;
        size_t remainingExtra = extraBudget;
        for (size_t idx = 0; idx < numRead; ++idx)
        {
            CacheLevel const lv = gpuReadLevels[idx];
            size_t const orig = cacheTierQuota(config.cacheTiers[lv]);
            size_t extra = (idx + 1 == numRead)
                ? remainingExtra
                : (origTotal > 0 ? roundDown(static_cast<size_t>(static_cast<double>(extraBudget)
                                                 * (static_cast<double>(orig) / static_cast<double>(origTotal))),
                       gpuGranularity)
                                 : 0);
            extra = std::min(extra, remainingExtra);
            readInPlaceQuotas[lv] = basePerLevel + extra;
            remainingExtra -= extra;
        }
    };
    if (!gpuReadLevels.empty())
    {
        hotFloors = mHotMinSlots;
        readPoolGroup.resize(slotSizeLists.size(), false);
        size_t const hotQuota = cacheTierQuota(hotTierConfig);
        size_t totalReadQuota = 0;
        for (CacheLevel const lv : gpuReadLevels)
        {
            totalReadQuota += cacheTierQuota(config.cacheTiers[lv]);
            TypedVec<LifeCycleId, bool> lvRead = mReadInPlaceKind;
            if (mUsesExplicitRouting && toSizeT(lv) < levelSpecs.size())
            {
                for (int layerGroup : levelSpecs[toSizeT(lv)].skipGroups)
                {
                    if (layerGroup >= 0 && layerGroup < numLifeCycles().value())
                    {
                        lvRead[LifeCycleId{layerGroup}] = false;
                    }
                }
            }
            for (LifeCycleId lc{0}; lc < numLifeCycles(); ++lc)
            {
                if (lvRead[lc])
                {
                    readThere[lc] = true;
                }
            }
        }
        whole.quota = hotQuota + totalReadQuota;
        auto const wholeSlots = computeSlotCountForLevel(whole, slotSizeLists, hotRatio, mHotMinSlots, gpuGranularity,
            hotSecondBudget, mFixedSlots, mNumLocalityDomains);
        for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
        {
            if (readThere[lifeCycle])
            {
                readPoolGroup[getPoolGroupIndex(kHotLevel, lifeCycle)] = true;
            }
        }
        TypedVec<PoolGroupIndex, SlotCount> nonReadSlots(slotSizeLists.size(), SlotCount{0});
        bool hasNonReadPoolGroup = false;
        for (PoolGroupIndex pgIdx{0}; pgIdx < slotSizeLists.size(); ++pgIdx)
        {
            if (!readPoolGroup[pgIdx] && !mFixedSlots[pgIdx].has_value())
            {
                mHotMinSlots[pgIdx] = std::max(mHotMinSlots[pgIdx], wholeSlots[pgIdx]);
                nonReadSlots[pgIdx] = mHotMinSlots[pgIdx];
                hasNonReadPoolGroup = true;
            }
        }
        size_t const wholeAligned = roundDown(whole.quota, gpuGranularity);
        size_t const needed = minQuotaForLevel(slotSizeLists, gpuGranularity, mHotMinSlots, hotSecondBudget);
        size_t const held = roundUp(hotQuota, gpuGranularity);
        size_t assignedReadTotal = totalReadQuota;
        if (needed > held)
        {
            size_t const nonReadBytes = hasNonReadPoolGroup
                ? minQuotaForLevel(slotSizeLists, gpuGranularity, nonReadSlots, hotSecondBudget)
                : 0;
            if (hasNonReadPoolGroup && nonReadBytes > 0 && whole.quota > 0 && wholeAligned > nonReadBytes)
            {
                size_t const compressibleBudget = wholeAligned - nonReadBytes;
                double const lowShare = static_cast<double>(totalReadQuota) / static_cast<double>(whole.quota);
                size_t const minReadQuota
                    = totalReadQuota > 0 ? std::min(compressibleBudget, gpuGranularity * gpuReadLevels.size()) : 0;
                size_t targetReadQuota = roundDown(static_cast<size_t>(compressibleBudget * lowShare), gpuGranularity);
                if (targetReadQuota < minReadQuota && compressibleBudget >= minReadQuota + gpuGranularity)
                {
                    targetReadQuota = minReadQuota;
                }
                size_t const newReadQuota = std::min(compressibleBudget, targetReadQuota);
                size_t const newHotQuota = wholeAligned - newReadQuota;
                if (newHotQuota > hotQuota)
                {
                    std::get<GpuCacheTierConfig>(hotTierConfig).quota = newHotQuota;
                    assignedReadTotal = newReadQuota;
                    distributeReadQuota(assignedReadTotal);
                    TLLM_LOG_INFO(
                        "KVCacheManagerV2: level 0 reserves %zu bytes for layer groups never read in place; "
                        "remaining %zu compressible bytes split hot=%zu / compressed_gpu=%zu",
                        nonReadBytes, compressibleBudget, newHotQuota - nonReadBytes, newReadQuota);
                }
            }
            size_t const curHot = roundUp(cacheTierQuota(hotTierConfig), gpuGranularity);
            if (needed > curHot)
            {
                size_t const moved = std::min(needed - curHot, assignedReadTotal);
                std::get<GpuCacheTierConfig>(hotTierConfig).quota = curHot + moved;
                assignedReadTotal -= moved;
                distributeReadQuota(assignedReadTotal);
                TLLM_LOG_INFO(
                    "KVCacheManagerV2: level 0 minimum slot requirements need %zu bytes, current quota %zu bytes; "
                    "moving %zu bytes from compressed GPU levels",
                    needed, curHot, moved);
            }
        }
    }
    // From the descriptors: the level's storage does not exist yet.
    auto gpuSlotCounts = computeSlotCountForLevel(hotTierConfig, slotSizeLists, hotRatio, mHotMinSlots, gpuGranularity,
        hotSecondBudget, mFixedSlots, mNumLocalityDomains);
    if (!gpuReadLevels.empty())
    {
        if (auto const* hotGpu = std::get_if<GpuCacheTierConfig>(&hotTierConfig);
            hotGpu != nullptr && hotGpu->maxHistorySlots.has_value() && *hotGpu->maxHistorySlots > 0)
        {
            auto capped = gpuSlotCounts;
            for (PoolGroupIndex pgIdx{0}; pgIdx < slotSizeLists.size(); ++pgIdx)
            {
                if (readPoolGroup[pgIdx] && !mFixedSlots[pgIdx].has_value())
                {
                    capped[pgIdx]
                        = std::min(gpuSlotCounts[pgIdx], std::max(mHotMinSlots[pgIdx], *hotGpu->maxHistorySlots));
                }
            }
            size_t const beforeCost = minQuotaForLevel(slotSizeLists, gpuGranularity, gpuSlotCounts, hotSecondBudget);
            size_t const cappedCost = minQuotaForLevel(slotSizeLists, gpuGranularity, capped, hotSecondBudget);
            size_t const wholeAligned = roundDown(whole.quota, gpuGranularity);
            // Always apply the logical slot cap; redistribute physical bytes whenever at least one granule is freed.
            gpuSlotCounts = std::move(capped);
            if (cappedCost < beforeCost && cappedCost < wholeAligned)
            {
                std::get<GpuCacheTierConfig>(hotTierConfig).quota = cappedCost;
                distributeReadQuota(wholeAligned - cappedCost);
            }
        }
    }
    mLevels.emplace_back(lifeCycleGrouping(kHotLevel), kHotLevel, hotTierConfig, slotDescList(kHotLevel), gpuSlotCounts,
        mGpuPhysMemAllocator.get(), HostMemBackingOptions{}, mHostSparsePoolQuota);
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(); ++pgIdx)
    {
        if (mFixedSlots[pgIdx])
        {
            TLLM_LOG_INFO(
                "KVCacheManagerV2: GPU pool group %d (region layer group %d) has a fixed capacity of %lld slots",
                pgIdx.value(), mHotPoolGroupMapping.lifeCycles(pgIdx)[0].value(),
                static_cast<long long>(gpuSlotCounts[pgIdx]));
        }
    }

    // One pass per step over the cold layouts (native format 0 first). With a single layout the codec is configured,
    // queried, and checked in the original order.
    auto const gpuDescs = poolGroupDescs();
    auto const forEachFormatLayout = [this](auto&& fn)
    {
        for (auto& layout : mFormatLayouts)
        {
            if (layout.has_value())
            {
                fn(*layout);
            }
        }
    };
    forEachFormatLayout([&](FormatLayout& layout) { queryFormatLayout(layout, gpuDescs); });

    // The page staging buffer serves every level that is not GPU-accessible, whatever its layout.
    size_t maxColdPageBytes = 0;
    forEachFormatLayout(
        [&](FormatLayout const& layout) { maxColdPageBytes = std::max(maxColdPageBytes, layout.maxPageBytes); });

    size_t requestedPageStagingBytes = 0;
    int remoteIoThreads = 0;
    for (auto const& tier : config.cacheTiers)
    {
        if (auto const* remote = std::get_if<RemoteCacheTierConfig>(&tier))
        {
            requestedPageStagingBytes = std::max(requestedPageStagingBytes, remote->stagingBufferBytes);
            remoteIoThreads = std::max(remoteIoThreads, remote->numIoThreads);
        }
    }
    size_t pageStagingBytes = 0;
    if (hasExternalTier)
    {
        TLLM_CHECK_WITH_INFO(maxColdPageBytes <= std::numeric_limits<size_t>::max() / kPageStagingDepth,
            "Cold-page staging size overflow");
        size_t const baseStagingBytes
            = requestedPageStagingBytes > 0 ? requestedPageStagingBytes : kDefaultPageStagingBytes;
        pageStagingBytes = std::max(baseStagingBytes, kPageStagingDepth * maxColdPageBytes);
    }

    forEachFormatLayout([&](FormatLayout const& layout) { checkFormatLayoutBatching(layout); });

    bool needsIndexStaging = false;
    forEachFormatLayout(
        [&](FormatLayout const& layout)
        {
            needsIndexStaging = needsIndexStaging
                || std::any_of(layout.pageIndexLocations.begin(), layout.pageIndexLocations.end(),
                    [](PageIndexLocation location) { return location == PageIndexLocation::kDevice; });
        });
    if (needsIndexStaging)
    {
        mIndexStagingManager = std::make_unique<StagingBufferManager>(kIndexStagingBytes, StagingBufferMemory::kDevice);
    }

    forEachFormatLayout([&](FormatLayout& layout) { groupFormatLayout(layout); });

    // Layer groups that skip a level: their pool group there gets no slots at all.
    mSkippedPoolGroups = TypedVec<CacheLevel, TypedVec<PoolGroupIndex, bool>>(config.cacheTiers.size());
    if (mUsesExplicitRouting)
    {
        for (CacheLevel level{1}; level < config.cacheTiers.size(); ++level)
        {
            auto const& listed = levelSpecs[toSizeT(level)].skipGroups;
            if (listed.empty())
            {
                continue;
            }
            auto const& mapping = formatLayout(level).poolGroupMapping;
            TypedVec<PoolGroupIndex, bool> skipped(mapping.numPoolGroups(), false);
            TypedVec<LifeCycleId, bool> isListed(numLifeCycles(), false);
            for (int layerGroup : listed)
            {
                if (layerGroup < 0 || layerGroup >= numLifeCycles().value())
                {
                    throw std::invalid_argument("skipped layer groups: no layer group " + std::to_string(layerGroup));
                }
                isListed[LifeCycleId{layerGroup}] = true;
                skipped[mapping.poolGroup(LifeCycleId{layerGroup})] = true;
            }
            for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
            {
                if (skipped[mapping.poolGroup(lifeCycle)] && !isListed[lifeCycle])
                {
                    throw std::invalid_argument("skipped layer groups: layer group " + std::to_string(lifeCycle.value())
                        + " shares a pool group at cache level " + std::to_string(level.value())
                        + " with a skipped one and must be listed too");
                }
            }
            if (std::all_of(skipped.begin(), skipped.end(), [](bool flag) { return flag; }))
            {
                throw std::invalid_argument(
                    "skipped layer groups: cache level " + std::to_string(level.value()) + " would hold nothing");
            }
            mSkippedPoolGroups[level] = std::move(skipped);
        }
    }

    // Every pool group needs an allocation unit of its own, so a level whose configured maximum is
    // below that total cannot be built at any size: the quota is raised to the same minimum below,
    // and would then sit above the maximum from the outset. Checked for all cold levels before any
    // of them is built, so a rejection does not leave earlier levels already allocated.
    for (CacheLevel level{1}; level < config.cacheTiers.size(); ++level)
    {
        auto const& tierConfig = config.cacheTiers[level];
        auto const maxQuota = cacheTierMaxQuota(tierConfig);
        if (!maxQuota.has_value())
        {
            continue;
        }
        size_t const granularity = tierCommitUnit(tierConfig, gpuGranularity);
        auto const& layout = formatLayout(level);
        if (size_t const minQuota = minQuotaForLevel(layout.slotSizeLists, granularity, levelMinSlots(level));
            *maxQuota < minQuota)
        {
            throw std::invalid_argument("max_quota " + std::to_string(*maxQuota) + " for cache level "
                + std::to_string(level.value()) + " is below the " + std::to_string(minQuota)
                + " bytes it needs at minimum, one allocation unit of " + std::to_string(granularity) + " per pool");
        }
    }

    // A remote level with its own pool ratio takes that share of its own bytes per layer group (layer groups that
    // share a cold pool group add up); it is a ratio of this level's bytes, so it is not projected from the hot level.
    auto const levelShareRatio = [this](CacheLevel level, TypedVec<LifeCycleId, float> const& shares)
    {
        TypedVec<PoolGroupIndex, double> weights(numPoolGroups(level), 0.0);
        for (LifeCycleId lc{0}; lc < numLifeCycles(); ++lc)
        {
            weights[getPoolGroupIndex(level, lc)] += static_cast<double>(shares[lc]);
        }
        return normalizeToRatio(weights);
    };

    // When an algorithm moves the history of the layer groups read in place into a compressed GPU level (main's mixed
    // dtype keeps it at level 0 in the low-precision page), main's split of the GPU budget gives the other layer
    // groups a larger share than one of native pages does. Those pool groups grow to that share at level 0 too, out
    // of that compressed GPU level's quota when it keeps its floors.
    std::optional<CacheLevel> algorithmReadLevel;
    if (mUsesExplicitRouting)
    {
        auto const& hotTransfer = levelSpecs[toSizeT(kHotLevel)].transfer;
        for (CacheLevel const candidate : gpuReadLevels)
        {
            if (std::find(hotTransfer.begin(), hotTransfer.end(), candidate.value()) != hotTransfer.end())
            {
                algorithmReadLevel = candidate;
                break;
            }
        }
    }
    if (algorithmReadLevel.has_value() && ratioSlots.has_value())
    {
        auto const& readLayout = formatLayout(*algorithmReadLevel);
        auto bytes = slotsToBytes(*ratioSlots, gpuGranularity, sparsePools);
        for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
        {
            if (readThere[lifeCycle])
            {
                auto const& sizes = readLayout.slotSizeLists[readLayout.poolGroupMapping.poolGroup(lifeCycle)];
                bytes[lifeCycle] = slotCountToSizeT((*ratioSlots)[lifeCycle])
                    * std::accumulate(sizes.begin(), sizes.end(), size_t{0});
            }
        }
        auto const mainSlots
            = computeSlotCountForLevel(whole, slotSizeLists, toPoolGroupRatio(kHotLevel, normalizeToRatio(bytes)),
                hotFloors, gpuGranularity, hotSecondBudget, mFixedSlots, mNumLocalityDomains);
        TypedVec<PoolGroupIndex, SlotCount> before(slotSizeLists.size(), 0);
        for (PoolGroupIndex pgIdx{0}; pgIdx < slotSizeLists.size(); ++pgIdx)
        {
            before[pgIdx] = poolGroup(kHotLevel, pgIdx).numSlots(LocalityDomainId{0});
        }
        auto after = before;
        for (PoolGroupIndex pgIdx{0}; pgIdx < slotSizeLists.size(); ++pgIdx)
        {
            if (!readPoolGroup[pgIdx] && !mFixedSlots[pgIdx].has_value())
            {
                after[pgIdx] = std::max(before[pgIdx], mainSlots[pgIdx]);
            }
        }
        size_t const grown = minQuotaForLevel(slotSizeLists, gpuGranularity, after, hotSecondBudget)
            - minQuotaForLevel(slotSizeLists, gpuGranularity, before, hotSecondBudget);
        size_t const readQuota
            = readInPlaceQuotas[*algorithmReadLevel].value_or(cacheTierQuota(config.cacheTiers[*algorithmReadLevel]));
        size_t const readFloor
            = minQuotaForLevel(readLayout.slotSizeLists, gpuGranularity, levelMinSlots(*algorithmReadLevel));
        if (grown > 0 && grown + readFloor <= readQuota)
        {
            for (PoolGroupIndex pgIdx{0}; pgIdx < slotSizeLists.size(); ++pgIdx)
            {
                if (after[pgIdx] > before[pgIdx])
                {
                    expandPoolGroup(kHotLevel, pgIdx, after[pgIdx]);
                    mHotMinSlots[pgIdx] = after[pgIdx];
                }
            }
            readInPlaceQuotas[*algorithmReadLevel] = readQuota - grown;
            TLLM_LOG_INFO(
                "KVCacheManagerV2: level 0 gives the layer groups never read in place at cache level %d the share of "
                "main's mixed split: %zu bytes of that level's quota of %zu move to level 0",
                algorithmReadLevel->value(), grown, readQuota);
        }
    }

    for (CacheLevel level{1}; level < config.cacheTiers.size(); ++level)
    {
        // The level's own layout: its slot descriptors, sizes, and pool groups differ across formats.
        auto const& layout = formatLayout(level);
        TLLM_CHECK(appendLevelSlotDescList(layout.slotDescList) == level);
        // An explicit remote pool ratio wins, then the cold typical step, then the hot level's projection.
        auto const& remotePoolRatio = remotePoolRatios[level];
        auto const coldRatio = remotePoolRatio.has_value() ? levelShareRatio(level, *remotePoolRatio)
            : coldTypicalBatch.has_value() ? coldPoolGroupRatioFromBatch(level, *coldTypicalBatch, tokensPerBlock)
                                           : projectPoolGroupRatio(kHotLevel, level, lifeCycleRatio);
        // The read-in-place level's quota less what level 0 took of it for the layer groups never read there.
        auto tierConfig = config.cacheTiers[level];
        if (readInPlaceQuotas[level].has_value())
        {
            std::get<GpuCacheTierConfig>(tierConfig).quota = *readInPlaceQuotas[level];
        }
        // No second budget: a cold group is a single pool holding whatever the codec packs
        // into it, dense and sparse buffers alike, so its quota pays for all of it.
        // A skipped pool group is fixed at no slots; the others divide the level by the same ratio as ever.
        auto slotCounts = computeSlotCountForLevel(tierConfig, layout.slotSizeLists, coldRatio, levelMinSlots(level),
            gpuGranularity, std::nullopt, levelFixedSlots(level));
        auto* gpuPhysMemAllocator
            = cacheTierOf(config.cacheTiers[level]) == CacheTier::GPU_MEM ? mGpuPhysMemAllocator.get() : nullptr;
        // The shared allocator would place this tier per domain while allocation always targets
        // domain 0 on non-hot levels, stranding the other domains' share.
        if (gpuPhysMemAllocator != nullptr && mNumLocalityDomains > 1)
        {
            throw std::invalid_argument(
                "Locality domains are supported only when the GPU tier is the hot tier; "
                "cache tier "
                + std::to_string(level.value()) + " is a GPU tier");
        }
        mLevels.emplace_back(lifeCycleGrouping(level), level, tierConfig, slotDescList(level), slotCounts,
            gpuPhysMemAllocator, tierBackingOptions(tierConfig, gpuGranularity, config.hostMemBacking), std::nullopt,
            remoteClientFor(config.cacheTiers[level]));
    }

    for (CacheLevel level{0}; level < mLevels.size(); ++level)
    {
        TLLM_CHECK_DEBUG(numPoolGroups(level) == mLevels[level].storage->numPoolGroups());
        TLLM_CHECK_DEBUG(numPoolGroups(level) == poolGroupMapping(level).numPoolGroups());
    }

    // Only a single mapped client can handle every remote migration directly.
    bool const directRemote
        = mUsesDefaultConcatCodec && mRemoteClients->size() == 1 && mRemoteClients->front()->isMapped();
    if (pageStagingBytes > 0 && !directRemote)
    {
        mPageStagingManager
            = std::make_unique<StagingBufferManager>(pageStagingBytes, StagingBufferMemory::kPinnedHost);
    }

    mCopyEngine = std::make_unique<CopyEngine>(mPageStagingManager.get());

    if (mPageStagingManager != nullptr)
    {
        for (auto const& client : *mRemoteClients)
        {
            client->registerLocal(mPageStagingManager->baseAddress(), mPageStagingManager->totalSize());
        }
    }
    if (remoteIoThreads > 0 && !RemoteIoPool::completionFlagsAvailable())
    {
        TLLM_LOG_WARNING(
            "[kvCacheManagerV2] Cannot pin completion flags for remote NIXL tiers. "
            "Using synchronous remote I/O for this manager.");
    }
    else if (remoteIoThreads > 0)
    {
        mRemoteIoPool = std::make_unique<RemoteIoPool>(remoteIoThreads);
        TLLM_LOG_INFO("[kvCacheManagerV2] async remote NIXL I/O pool enabled: num_io_threads=%d staging_bytes=%zu",
            remoteIoThreads, pageStagingBytes);
    }
    // Reserve scratch slots for default composed cross-format edges and bind per-edge transfer handlers.
    if (mTransitions.hasCrossFormatTransition())
    {
        // Reserve one level-0 scratch slot per hot pool group for default composed cross-format edges.
        auto& hotStorage = *mLevels[kHotLevel].storage;
        mTranscodeScratchSlots.resize(numPoolGroups(kHotLevel));
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(kHotLevel); ++pgIdx)
        {
            if (hotStorage.numFreeSlots(pgIdx) > 0)
            {
                auto allocated = hotStorage.allocateMultiple(pgIdx, 1);
                if (!allocated.empty())
                {
                    mTranscodeScratchSlots[pgIdx] = std::move(allocated.front());
                }
            }
        }
    }
    bindDefaultTransitionTransfers();
    // Initial live-successor state (remote tiers only exist with legacy linear chains).
    mHasLiveSuccessor = TypedVec<CacheLevel, bool>(numCacheLevels(), false);
    for (CacheLevel lv{0}; lv < numCacheLevels(); ++lv)
    {
        mHasLiveSuccessor[lv] = evictionSuccessor(lv).has_value();
    }
    // Activate per-page/alternate eviction routing whenever level 0 declares an alternate eviction target
    // (needed both for explicit per-page marks and automatic partial-block rerouting to recoverable tiers).
    mHasAlternateEvictionRoutes = mTransitions.evictionTargets(kHotLevel).size() > 1;
    // A layer group that has no slots at the successor of a level takes the first alternate eviction destination of
    // that level's row that holds it: its own pressure route, without a mark on any page (pressureTarget).
    for (CacheLevel level{0}; level < numCacheLevels(); ++level)
    {
        auto const& targets = mTransitions.evictionTargets(level);
        if (!evictionSuccessor(level).has_value() || targets.size() < 2)
        {
            continue;
        }
        for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
        {
            if (supportsLayerGroup(*evictionSuccessor(level), lifeCycle))
            {
                continue;
            }
            auto const own = std::find_if(targets.begin() + 1, targets.end(),
                [&](CacheLevel target) { return supportsLayerGroup(target, lifeCycle); });
            if (own != targets.end())
            {
                if (mLayerGroupEvictionTargets.empty())
                {
                    mLayerGroupEvictionTargets.resize(
                        numCacheLevels(), TypedVec<LifeCycleId, std::optional<CacheLevel>>(numLifeCycles()));
                }
                mLayerGroupEvictionTargets[level][lifeCycle] = *own;
                mHasAlternateEvictionRoutes = true;
            }
        }
    }
    // No chain may end in a level where a life cycle that falls into it has no slots (only a skip list can do that).
    if (std::any_of(
            mSkippedPoolGroups.begin(), mSkippedPoolGroups.end(), [](auto const& skipped) { return !skipped.empty(); }))
    {
        TypedVec<CacheLevel, std::vector<bool>> holds(numCacheLevels());
        for (CacheLevel level{0}; level < numCacheLevels(); ++level)
        {
            for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
            {
                holds[level].push_back(supportsLayerGroup(level, lifeCycle));
            }
        }
        mTransitions.validateLifeCycles(holds);
    }
    if (mUsesExplicitRouting)
    {
        mMoveCounters.assign(
            toSizeT(numCacheLevels()) * toSizeT(numCacheLevels()) * toSizeT(numLifeCycles()) * kNumMoveCauses, 0);
        mDropCounters.assign(toSizeT(numCacheLevels()) * toSizeT(numLifeCycles()), 0);
        std::string chains;
        for (CacheLevel level{0}; level < numCacheLevels(); ++level)
        {
            static constexpr char const* kTierNames[] = {"gpu", "host", "disk", "remote"};
            auto const tierIdx = std::min<size_t>(static_cast<size_t>(cacheTier(level)), std::size(kTierNames) - 1);
            chains += (level == kHotLevel ? "" : "; ") + std::to_string(level.value()) + " " + kTierNames[tierIdx]
                + ".fmt" + std::to_string(cacheFormat(level)) + " -> "
                + (evictionSuccessor(level).has_value() ? std::to_string(evictionSuccessor(level)->value())
                                                        : std::string("drop"));
            // The pressure entries a page has to name (alternate eviction targets), after the successor.
            auto const& targets = mTransitions.evictionTargets(level);
            for (size_t i = 1; i < targets.size(); ++i)
            {
                chains += (i == 1 ? " (a page that names it: " : ", ") + std::to_string(targets[i].value())
                    + (i + 1 == targets.size() ? ")" : "");
            }
        }
        TLLM_LOG_INFO("[kvCacheManagerV2] level table, level and where its evicted pages fall: %s", chains.c_str());
    }

    mNumRetainedCopies.resize(numCacheLevels());
    for (CacheLevel level{0}; level < mLevels.size(); ++level)
    {
        mNumRetainedCopies[level].resize(numPoolGroups(level), 0);
    }
    // The options are per cold (disk or remote) tier: a tier that does not set them gets neither retained copies nor
    // write-through.
    mKeepCopyAfterRestoreAt = TypedVec<CacheLevel, bool>(numCacheLevels(), false);
    mProtectedCopyFractionAt = TypedVec<CacheLevel, float>(numCacheLevels(), 1.0F);
    mWriteThroughAt = TypedVec<CacheLevel, bool>(numCacheLevels(), false);
    bool hasDiskWriteThrough = false;
    for (CacheLevel level{0}; level < config.cacheTiers.size(); ++level)
    {
        if (isReadInPlaceLevel(level))
        {
            TLLM_LOG_INFO("[kvCacheManagerV2] cache tier %d: committed attention pages are read in place",
                static_cast<int>(level.value()));
        }
        if (auto const* disk = std::get_if<DiskCacheTierConfig>(&config.cacheTiers[level]))
        {
            mKeepCopyAfterRestoreAt[level] = disk->keepCopyAfterRestore;
            mProtectedCopyFractionAt[level] = disk->protectedCopyFraction;
            // Write-through copies pages as they are evicted into the host tier right above this disk tier. Without
            // one (no host cache, or a KV connector that takes the host tier's place) it would never run.
            // "Right above" in eviction order: the host level whose evicted pages fall into this disk level.
            bool hostAbove = false;
            for (CacheLevel upper{1}; upper < level; ++upper)
            {
                hostAbove = hostAbove || (cacheTier(upper) == CacheTier::HOST_MEM && evictionSuccessor(upper) == level);
            }
            if (disk->writeThrough && !hostAbove)
            {
                TLLM_LOG_WARNING(
                    "[kvCacheManagerV2] disk tier %d: write_through needs a host tier right above it; disabled",
                    static_cast<int>(level.value()));
            }
            mWriteThroughAt[level] = disk->writeThrough && hostAbove;
            hasDiskWriteThrough = hasDiskWriteThrough || mWriteThroughAt[level];
            mColdWriteThrough = mColdWriteThrough || mWriteThroughAt[level];
            configureAsyncDiskIo(static_cast<size_t>(disk->numIoThreads)); // validate() rejects negative values
        }
        else if (auto const* remote = std::get_if<RemoteCacheTierConfig>(&config.cacheTiers[level]))
        {
            mKeepCopyAfterRestoreAt[level] = remote->keepCopyAfterRestore;
            mProtectedCopyFractionAt[level] = remote->protectedCopyFraction;
            bool const hostAbove
                = level.value() >= 1 && cacheTier(CacheLevel{level.value() - 1}) == CacheTier::HOST_MEM;
            if (remote->writeThrough && !hostAbove)
            {
                TLLM_LOG_WARNING(
                    "[kvCacheManagerV2] remote tier %d: write_through needs a host tier right above it; disabled",
                    static_cast<int>(level.value()));
            }
            bool const canWriteThrough = remote->writeThrough && hostAbove && mRemoteIoPool != nullptr
                && remote->transfer.transport == RemoteTransport::kNixl;
            if (remote->writeThrough && hostAbove && !canWriteThrough)
            {
                TLLM_LOG_WARNING(
                    "[kvCacheManagerV2] remote tier %d: write_through requires NIXL async I/O (num_io_threads > 0); "
                    "disabled",
                    static_cast<int>(level.value()));
            }
            mWriteThroughAt[level] = canWriteThrough;
            mColdWriteThrough = mColdWriteThrough || mWriteThroughAt[level];
        }
    }
    if (hasDiskWriteThrough && !asyncDiskIoEnabled())
    {
        // Write-through copies are background writes; without the I/O pool they would run on the stream's host
        // function, ahead of restores.
        TLLM_LOG_WARNING("[kvCacheManagerV2] disk write_through needs async disk I/O (num_io_threads > 0); disabled");
        for (CacheLevel level{0}; level < numCacheLevels(); ++level)
        {
            if (cacheTier(level) == CacheTier::DISK)
            {
                mWriteThroughAt[level] = false;
            }
        }
        mColdWriteThrough = std::any_of(mWriteThroughAt.begin(), mWriteThroughAt.end(), [](bool v) { return v; });
    }
    for (CacheLevel level{0}; level < numCacheLevels(); ++level)
    {
        if (mKeepCopyAfterRestoreAt[level] || mWriteThroughAt[level])
        {
            char const* const tierName = cacheTier(level) == CacheTier::REMOTE ? "remote" : "disk";
            TLLM_LOG_INFO(
                "[kvCacheManagerV2] %s tier %d: keep_copy_after_restore=%d write_through=%d "
                "protected_copy_fraction=%g",
                tierName, static_cast<int>(level.value()), static_cast<int>(mKeepCopyAfterRestoreAt[level]),
                static_cast<int>(mWriteThroughAt[level]), static_cast<double>(mProtectedCopyFractionAt[level]));
        }
    }
}

TypedVec<LifeCycleId, bool> StorageManager::readInPlaceKinds(LifeCycleRegistry const& lifeCycles,
    TypedVec<PoolGroupIndex, SlotDesc> const& hotSlotDescList, TypedVec<LifeCycleId, PoolGroupIndex> const& hotGrouping)
{
    TypedVec<LifeCycleId, bool> kinds(lifeCycles.size(), false);
    for (LifeCycleId lifeCycle{0}; lifeCycle < lifeCycles.size(); ++lifeCycle)
    {
        // Not recurrent state. Not a life cycle with a sliding window: it only keeps the newest tokens, and its
        // readers (sliding-window attention, DeepSeek-V4's compressor state) take the hot page table only.
        auto const* attn = std::get_if<AttnLifeCycle>(&lifeCycles[lifeCycle]);
        if (lifeCycles.isSsm(lifeCycle) || attn == nullptr || attn->windowSize.has_value())
        {
            continue;
        }
        // A sparse pool group reaches the kernels through its own host-backed path and is left as it is.
        auto const& hotSlotDesc = hotSlotDescList[hotGrouping[lifeCycle]];
        bool sparse = false;
        for (PoolIndex pool{0}; pool < hotSlotDesc.slotSizeList().size(); ++pool)
        {
            sparse = sparse || hotSlotDesc.isSparse(pool);
        }
        kinds[lifeCycle] = !sparse;
    }
    return kinds;
}

void StorageManager::queryFormatLayout(FormatLayout& layout, TypedVec<PoolGroupIndex, PoolGroupDesc> const& gpuDescs)
{
    IKvCacheColdPageCodec& codec = *layout.codec;
    TLLM_CHECK_WITH_INFO(
        codec.configure(gpuDescs.raw().data(), gpuDescs.size()), "Cold-page codec configuration failed");

    layout.pageBytesByLifeCycle.resize(numLifeCycles());
    layout.maxPageBytes = 0;
    layout.batchingLayerGroupIds.resize(numLifeCycles());
    layout.pageIndexLocations.resize(numLifeCycles());
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        size_t const coldPageBytes = codec.queryColdPageBytes(lifeCycle);
        TLLM_CHECK_WITH_INFO(coldPageBytes > 0, "Cold-page codec returned an invalid page size");
        layout.pageBytesByLifeCycle[lifeCycle] = coldPageBytes;
        layout.maxPageBytes = std::max(layout.maxPageBytes, coldPageBytes);

        LayerGroupId const batchingLayerGroupId = codec.getBatchingLayerGroupId(lifeCycle);
        TLLM_CHECK_WITH_INFO(batchingLayerGroupId.value() >= 0 && batchingLayerGroupId < numLifeCycles()
                && batchingLayerGroupId <= lifeCycle,
            "Cold-page codec returned an invalid batching layer-group ID");
        TLLM_CHECK_WITH_INFO(
            getPoolGroupIndex(kHotLevel, batchingLayerGroupId) == getPoolGroupIndex(kHotLevel, lifeCycle),
            "Cold-page codec batching class spans hot pool groups");
        layout.batchingLayerGroupIds[lifeCycle] = batchingLayerGroupId;

        PageIndexLocation const pageIndexLocation = codec.queryPageIndexLocation(lifeCycle);
        TLLM_CHECK_WITH_INFO(
            pageIndexLocation == PageIndexLocation::kHost || pageIndexLocation == PageIndexLocation::kDevice,
            "Cold-page codec returned an invalid page-index location");
        layout.pageIndexLocations[lifeCycle] = pageIndexLocation;
    }
}

void StorageManager::checkFormatLayoutBatching(FormatLayout const& layout) const
{
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        LayerGroupId const batchingLayerGroupId = layout.batchingLayerGroupIds[lifeCycle];
        TLLM_CHECK_WITH_INFO(layout.batchingLayerGroupIds[batchingLayerGroupId] == batchingLayerGroupId
                && layout.pageBytesByLifeCycle[batchingLayerGroupId] == layout.pageBytesByLifeCycle[lifeCycle]
                && layout.pageIndexLocations[batchingLayerGroupId] == layout.pageIndexLocations[lifeCycle],
            "Cold-page codec batching class is inconsistent");
    }
}

void StorageManager::groupFormatLayout(FormatLayout& layout)
{
    TypedVec<LifeCycleId, PoolGroupIndex> coldGrouping(numLifeCycles());
    // Life cycles with one reuse policy and one page size share a pool group. With a read-in-place level they also
    // have to be of one kind, read in place or not, even when their page bytes are equal: at any level below the
    // first, a layer group that is not read in place can then be given no slots (levelSkippedLayerGroups) without
    // taking a layer group that is read in place with it, and the other way round. Without a read-in-place level
    // the grouping is as before.
    bool const splitByReadKind = hasReadInPlaceLevels();
    std::map<std::tuple<ReusePolicy, size_t, bool>, PoolGroupIndex> coldGroupByPageBytes;
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        size_t const coldPageBytes = layout.pageBytesByLifeCycle[lifeCycle];
        bool const readKind = splitByReadKind && mReadInPlaceKind[lifeCycle];
        auto [it, inserted]
            = coldGroupByPageBytes.emplace(formatPoolGroupKey(mLifeCycles[lifeCycle], coldPageBytes, readKind),
                PoolGroupIndex{static_cast<int>(layout.slotDescList.size().value())});
        PoolGroupIndex const coldPgIdx = it->second;
        if (inserted)
        {
            layout.slotDescList.push_back(SlotDesc{});
        }
        coldGrouping[lifeCycle] = coldPgIdx;

        SlotDescVariant variant;
        variant.lifeCycleId = lifeCycle;
        variant.coalescedBuffers.push_back(
            CoalescedBuffer{coldPageBytes, std::vector<BufferId>{BufferId{-1, "__cold_page__"}}});
        layout.slotDescList[coldPgIdx].variants.push_back(std::move(variant));
    }

    if (splitByReadKind)
    {
        // A codec batching class (life cycles the codec treats alike) may now lie in two pool groups of this
        // layout, and a migration batch has one destination pool group: cut the classes along the pool groups.
        // Every member of a class names the same codec behavior, so the smallest member of each part stands for it.
        auto const codecClasses = layout.batchingLayerGroupIds;
        for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
        {
            for (LifeCycleId other{0}; other <= lifeCycle; ++other)
            {
                if (codecClasses[other] == codecClasses[lifeCycle] && coldGrouping[other] == coldGrouping[lifeCycle])
                {
                    layout.batchingLayerGroupIds[lifeCycle] = other;
                    break;
                }
            }
        }
    }

    layout.slotSizeLists.reserve(layout.slotDescList.size());
    for (auto const& desc : layout.slotDescList)
    {
        auto sizes = desc.slotSizeList();
        TLLM_CHECK_WITH_INFO(sizes.size() == PoolIndex{1}, "Cold pool groups must contain exactly one pool");
        layout.slotSizeLists.push_back(std::move(sizes));
    }

    layout.poolGroupMapping = LifeCyclePoolGroupMapping(std::move(coldGrouping));
}

void StorageManager::validatePrefetchRoute(CacheLevel dstLevel, CacheLevel srcLevel) const
{
    if (!canPrefetch(srcLevel, dstLevel))
    {
        throw LogicError("Cannot prefetch a page from cache level " + std::to_string(srcLevel.value()) + " to "
            + std::to_string(dstLevel.value()) + ": the transition matrix leaves that pair to memory pressure, or "
            + "forbids it");
    }
}

void StorageManager::registerTransitionTransfer(CacheLevel srcLevel, CacheLevel dstLevel, TransitionTransferFn fn)
{
    TLLM_CHECK_WITH_INFO(
        srcLevel >= kHotLevel && srcLevel < numCacheLevels() && dstLevel >= kHotLevel && dstLevel < numCacheLevels(),
        "registerTransitionTransfer: cache level out of range (%d -> %d)", srcLevel.value(), dstLevel.value());
    TLLM_CHECK_WITH_INFO(static_cast<bool>(fn), "registerTransitionTransfer: handler must be non-empty");
    mTransitionTransfers.at(transitionIndex(srcLevel, dstLevel)) = std::move(fn);
}

void StorageManager::bindDefaultTransitionTransfers()
{
    size_t const n = toSizeT(numCacheLevels());
    mTransitionTransfers.assign(n * n, {});
    for (CacheLevel src{0}; src < numCacheLevels(); ++src)
    {
        for (CacheLevel dst{0}; dst < numCacheLevels(); ++dst)
        {
            bool const srcIsLevel0 = src == kHotLevel;
            bool const dstIsLevel0 = dst == kHotLevel;
            TransitionTransferFn fn;
            if (srcIsLevel0 != dstIsLevel0)
            {
                fn = [this, dst, src](LayerGroupId lg, PageIndexPair const* pairs, size_t count, CUstream s)
                { submitNativeEncodedTransfer(dst, src, lg, pairs, count, s); };
            }
            else if (srcIsLevel0 || cacheFormat(src) == cacheFormat(dst))
            {
                fn = [this, dst, src](LayerGroupId lg, PageIndexPair const* pairs, size_t count, CUstream s)
                { submitRawCopyTransfer(dst, src, lg, pairs, count, s); };
            }
            else
            {
                fn = [this, dst, src](LayerGroupId lg, PageIndexPair const* pairs, size_t count, CUstream s)
                { submitComposedTranscode(dst, src, lg, pairs, count, s); };
            }
            mTransitionTransfers[transitionIndex(src, dst)] = std::move(fn);
        }
    }
}

SharedPtr<RemoteMemClient> StorageManager::remoteClientFor(CacheTierConfig const& tier)
{
    auto const* remote = std::get_if<RemoteCacheTierConfig>(&tier);
    if (remote == nullptr)
    {
        return nullptr;
    }
    RemoteMemOptions options{remote->path, remote->waitTimeoutMs, remote->expectedDonors};
    for (auto const& client : *mRemoteClients)
    {
        if (client->directory() != remote->path)
        {
            continue;
        }
        TLLM_CHECK_WITH_INFO(client->options() == options && client->transferConfig() == remote->transfer,
            "remote cache levels sharing rendezvous directory '%s' must use the same timeouts, transport, devices and "
            "expected donors",
            remote->path.c_str());
        return client;
    }
    return mRemoteClients->emplace_back(makeRemoteMemClient(std::move(options), remote->transfer));
}

RemoteCacheLevelStorage* StorageManager::remoteLevel(CacheLevel level) const
{
    auto const& lvl = mLevels.at(level);
    return lvl.cacheTier == CacheTier::REMOTE ? static_cast<RemoteCacheLevelStorage*>(lvl.storage.get()) : nullptr;
}

bool StorageManager::anyRemoteLevelFailed() const noexcept
{
    return std::any_of(
        mRemoteClients->begin(), mRemoteClients->end(), [](auto const& client) { return client->failed(); });
}

size_t StorageManager::numFailedRemoteClients() const noexcept
{
    return static_cast<size_t>(std::count_if(
        mRemoteClients->begin(), mRemoteClients->end(), [](auto const& client) { return client->failed(); }));
}

bool StorageManager::remoteLevelFailed(CacheLevel level) const
{
    // One flag per client while none has failed: this runs whenever a page is scheduled for eviction.
    if (std::none_of(
            mRemoteClients->begin(), mRemoteClients->end(), [](auto const& client) { return client->failed(); }))
    {
        return false;
    }
    auto const* const remote = remoteLevel(level);
    return remote != nullptr && remote->client().failed();
}

std::vector<SharedPtr<Page>> StorageManager::queuedPages(CacheLevel level, PageStatus status)
{
    auto& controller = mLevels.at(level).controller;
    std::vector<SharedPtr<Page>> pages;
    for (PoolGroupIndex pgIdx{0}; pgIdx < controller.numPoolGroups(); ++pgIdx)
    {
        auto next = controller.pageGenerator(pgIdx);
        while (auto const* page = next())
        {
            if ((*page)->status() == status)
            {
                pages.push_back(*page);
            }
        }
    }
    return pages;
}

void StorageManager::dropPagesOfFailedRemoteLevels()
{
    if (mRemoteIoPool != nullptr || !mUnquiescedRemoteTransfers->empty())
    {
        reapQuiescedRemoteTransfers();
    }
    for (CacheLevel level{1}; level < numCacheLevels(); ++level)
    {
        if (!remoteLevelFailed(level))
        {
            continue;
        }
        // Retained copies (from keepCopyAfterRestore or writeThrough) belong to pages living above this level.
        releaseAllRetainedCopies(level);
        auto const dropped = queuedPages(level, PageStatus::DROPPABLE);
        for (auto const& page : dropped)
        {
            excludeFromEviction(*page);
        }
        if (!dropped.empty())
        {
            TLLM_LOG_WARNING(
                "KVCM2 remote level %d failed: dropped its %zu cached page(s)", level.value(), dropped.size());
        }
        // `dropped` holds the last references: the pages leave the radix tree and release their slots here.
    }
    if (!anyRemoteLevelFailed())
    {
        return; // every eviction chain still ends where it was built to end (this runs on every prepareFreeSlots)
    }
    // Failed levels at the end of an eviction chain take no pages, so held pages of the last live level above
    // them stop being evictable: they would only fall into a level that cannot hold them.
    // Remote tiers are mutually exclusive with explicit config.levels, so failure only occurs on legacy linear chains.
    CacheLevel lastLive = kHotLevel;
    for (CacheLevel level = numCacheLevels() - 1; level > kHotLevel; --level)
    {
        if (!remoteLevelFailed(level))
        {
            lastLive = level;
            break;
        }
    }
    for (CacheLevel level{0}; level < numCacheLevels(); ++level)
    {
        bool const hasLive = mUsesExplicitRouting ? evictionSuccessor(level).has_value() : (level < lastLive);
        bool const lostItsSuccessor = mHasLiveSuccessor[level] && !hasLive;
        mHasLiveSuccessor[level] = hasLive;
        if (lostItsSuccessor && !remoteLevelFailed(level))
        {
            for (auto const& page : queuedPages(level, PageStatus::HELD))
            {
                excludeFromEviction(*page);
            }
        }
    }
}

StorageManager::~StorageManager()
{
    KVCM2_POISON_ON_EXCEPT([this]() { destroy(); });
    if (Poison::poisoned())
    {
        bool unsafeToFreeRemote = mLeakPageStaging;
        if (mRemoteIoPool != nullptr)
        {
            if (!mRemoteIoPool->tryDrainAndStop(mPoisonTeardownTimeout))
            {
                unsafeToFreeRemote = true;
                static_cast<void>(mRemoteIoPool.release());
            }
            else
            {
                reapCompletedAsyncRemoteStaging();
                mRemoteIoPool.reset();
            }
        }
        unsafeToFreeRemote = unsafeToFreeRemote || mLeakPageStaging;
        if (!unsafeToFreeRemote && mUnquiescedRemoteTransfers != nullptr && !mUnquiescedRemoteTransfers->empty())
        {
            reapQuiescedRemoteTransfers();
            if (!mUnquiescedRemoteTransfers->empty())
            {
                unsafeToFreeRemote = true;
            }
        }
        if (unsafeToFreeRemote)
        {
            // Lock-free abandon: safe even if a stuck worker holds RemoteMemClient::mMutex inside submit().
            if (mRemoteClients != nullptr)
            {
                for (auto const& client : *mRemoteClients)
                {
                    client->abandon();
                }
            }
            if (mUnquiescedRemoteTransfers != nullptr)
            {
                for (auto const& transfer : *mUnquiescedRemoteTransfers)
                {
                    if (transfer.client != nullptr)
                    {
                        transfer.client->abandon();
                    }
                }
            }
            // Release pre-owned containers without allocating: unquiesced RDMA or stuck workers may still reference
            // these attempts, staging leases, clients/mutexes/donors/claims, and pinned StaticHostMem.
            static_cast<void>(mUnquiescedRemoteTransfers.release());
            static_cast<void>(mRemoteClients.release());
            static_cast<void>(mPageStagingManager.release());
            // cuMemFree can wait for a stream blocked on the abandoned worker's completion flag.
            static_cast<void>(mIndexStagingManager.release());
        }
        // destroy() was skipped or abandoned: a consumer may still read drained ring slots and ring copies may still
        // be queued, so the ring and what they use are leaked with the rest of the teardown.
        _leakHostDropResources();
    }
}

void StorageManager::destroy()
{
    if (!mTranscodeScratchSlots.empty() && !mLevels.empty() && mLevels[kHotLevel].storage != nullptr)
    {
        for (PoolGroupIndex pgIdx{0}; pgIdx < mTranscodeScratchSlots.size(); ++pgIdx)
        {
            if (mTranscodeScratchSlots[pgIdx].hasValidSlot())
            {
                mLevels[kHotLevel].storage->release(pgIdx, std::move(mTranscodeScratchSlots[pgIdx]));
            }
        }
        mTranscodeScratchSlots.clear();
    }
    if (mRemoteIoPool != nullptr)
    {
        mRemoteIoPool->drainAndStop();
        reapCompletedAsyncRemoteStaging();
        mRemoteIoPool.reset();
    }
    // A transfer that missed its deadline gets one more transfer timeout to quiesce. One that still has not may yet
    // access its staging lease, its chunks and its client's registrations: all of them are leaked rather than reused.
    // Concurrent transfers share the same grace period, even when we check them sequentially.
    auto const drainStart = std::chrono::steady_clock::now();
    for (auto& transfer : *mUnquiescedRemoteTransfers)
    {
        auto const deadline = remoteDeadlineAfter(transfer.client->transferConfig().timeoutMs, drainStart);
        while (!queryQuiescedSafe(*transfer.attempt) && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!queryQuiescedSafe(*transfer.attempt))
        {
            transfer.client->abandon();
            static_cast<void>(transfer.attempt.release());
            static_cast<void>(transfer.staging.release());
            if (transfer.asyncStaging != nullptr)
            {
                static_cast<void>(transfer.asyncStaging->staging.release());
            }
            mLeakPageStaging = true;
            try
            {
                TLLM_LOG_ERROR(
                    "KVCM2 remote level %s: a transfer never quiesced; its staging, claims and transport are leaked",
                    transfer.client->directory().c_str());
            }
            catch (...)
            {
            }
        }
        else if (transfer.asyncStaging != nullptr
            && transfer.asyncStaging->activeOwners.fetch_sub(1, std::memory_order_acq_rel) == 1
            && transfer.asyncStaging->staging != nullptr)
        {
            if (transfer.asyncStaging->hasFinishEvent)
            {
                transfer.asyncStaging->staging->setCompletionEvent(std::move(transfer.asyncStaging->finishEvent));
            }
            transfer.asyncStaging->staging.reset();
        }
    }
    mUnquiescedRemoteTransfers->clear();
    // Before the levels go: the last level holding a client destroys it, and the staging must be deregistered first,
    // after every stream-ordered transfer that uses it has finished.
    for (auto const& client : *mRemoteClients)
    {
        client->drain();
        if (mPageStagingManager != nullptr)
        {
            client->deregisterLocal(mPageStagingManager->baseAddress(), mPageStagingManager->totalSize());
        }
    }
    mRemoteClients->clear();
    releaseAllRetainedCopies(/*level=*/std::nullopt);
    _releaseHostDropResources();
    for (auto& lvl : mLevels)
    {
        TLLM_CHECK_DEBUG(lvl.storage);
        lvl.storage->destroy();
    }
    mLevels.clear();
    mGpuPhysMemAllocator.reset();

    mIndexStagingManager.reset();
    mCopyEngine.reset();
    if (mLeakPageStaging)
    {
        static_cast<void>(mPageStagingManager.release());
    }
    mPageStagingManager.reset();
}

void StorageManager::reapCompletedAsyncRemoteStaging() noexcept
{
    if (mRemoteIoPool == nullptr)
    {
        return;
    }
    auto handles = mRemoteIoPool->takeReapableStaging();
    for (auto& handle : handles)
    {
        if (handle != nullptr && handle->staging != nullptr)
        {
            if (handle->hasFinishEvent)
            {
                handle->staging->setCompletionEvent(std::move(handle->finishEvent));
            }
            handle->staging.reset();
        }
    }
    // Splice preallocated list nodes directly without allocating so unquiesced transfers and their staging leases can
    // never be dropped on OOM.
    auto unquiesced = mRemoteIoPool->takeUnquiescedTransfers();
    mUnquiescedRemoteTransfers->splice(mUnquiescedRemoteTransfers->end(), unquiesced);
    if (size_t const skipped = mRemoteIoPool->takeQuarantinedSkipCount(); skipped > 0)
    {
        try
        {
            TLLM_LOG_WARNING(
                "KVCM2 remote level: skipped %zu asynchronous transfer(s) on quarantined staging buffer(s)", skipped);
        }
        catch (...)
        {
        }
    }
    for (auto const& client : *mRemoteClients)
    {
        client->logPendingFailure();
    }
}

size_t StorageManager::reapQuiescedRemoteTransfers() noexcept
{
    reapCompletedAsyncRemoteStaging();
    auto const quiesced = [](UnquiescedRemoteTransfer& transfer) noexcept
    {
        if (!queryQuiescedSafe(*transfer.attempt))
        {
            return false;
        }
        if (transfer.asyncStaging != nullptr)
        {
            if (transfer.asyncStaging->activeOwners.fetch_sub(1, std::memory_order_acq_rel) == 1
                && transfer.asyncStaging->staging != nullptr)
            {
                if (transfer.asyncStaging->hasFinishEvent)
                {
                    transfer.asyncStaging->staging->setCompletionEvent(std::move(transfer.asyncStaging->finishEvent));
                }
                transfer.asyncStaging->staging.reset();
            }
        }
        return true;
    };
    mUnquiescedRemoteTransfers->remove_if(quiesced);
    return mUnquiescedRemoteTransfers->size();
}

size_t StorageManager::asyncRemoteBatchCap(size_t pageBytes) const noexcept
{
    if (mPageStagingManager == nullptr || mRemoteIoPool == nullptr || pageBytes == 0)
    {
        return std::numeric_limits<size_t>::max();
    }
    size_t const slices = std::clamp<size_t>(static_cast<size_t>(mRemoteIoPool->numWorkers()) * 2u, 2u, 8u);
    size_t const sliceBytes = (mPageStagingManager->totalSize() / slices / pageBytes) * pageBytes;
    return std::max(pageBytes, sliceBytes);
}

size_t StorageManager::backgroundRemoteWriteBudget() const noexcept
{
    if (mRemoteIoPool == nullptr || mPageStagingManager == nullptr)
    {
        return 0;
    }
    // Reserve at least half of the staging buffer as headroom for restores (reads) and required writes so
    // best-effort background write-through never exhausts staging or stalls the caller thread.
    size_t const stagingBytes = mPageStagingManager->totalSize();
    size_t const maxBackgroundBytes = stagingBytes / 2;
    size_t const queued = mRemoteIoPool->backgroundWriteBytes();
    if (queued >= maxBackgroundBytes)
    {
        return 0;
    }
    size_t const freeBytes = mPageStagingManager->freeBytes();
    size_t const reserveBytes = stagingBytes - maxBackgroundBytes;
    if (freeBytes <= reserveBytes)
    {
        return 0;
    }
    return std::min(maxBackgroundBytes - queued, freeBytes - reserveBytes);
}

std::unique_ptr<StagingBuffer> StorageManager::acquireAsyncRemoteStaging(size_t minBytes, size_t maxBytes,
    size_t sizeGranularity, size_t alignment, CUstream stream, RemoteMemClient const* srcClient,
    RemoteMemClient const* dstClient)
{
    while (true)
    {
        reapQuiescedRemoteTransfers();
        if (auto staging = mPageStagingManager->tryAcquire(
                minBytes, maxBytes, sizeGranularity, alignment, std::optional<CUstream>{stream}))
        {
            return staging;
        }
        if (srcClient != nullptr)
        {
            srcClient->checkUsable();
        }
        if (dstClient != nullptr)
        {
            dstClient->checkUsable();
        }
        if (mRemoteIoPool != nullptr)
        {
            mRemoteIoPool->promoteAllBackground();
            if (mRemoteIoPool->waitForReapableOrIdle())
            {
                continue;
            }
        }
        // Nothing is in flight in the async pool; fall back to StagingBuffer constructor for standard diagnostics.
        return std::make_unique<StagingBuffer>(
            *mPageStagingManager, minBytes, maxBytes, sizeGranularity, alignment, std::optional<CUstream>{stream});
    }
}

void StorageManager::setBackgroundRemoteWriteDelayForTesting(std::chrono::nanoseconds delay)
{
    if (mRemoteIoPool != nullptr)
    {
        mRemoteIoPool->setBackgroundWriteDelayForTesting(delay);
    }
}

void StorageManager::injectRemoteWriteFailuresForTesting(size_t count) noexcept
{
    if (mRemoteIoPool != nullptr)
    {
        mRemoteIoPool->injectWriteFailuresForTesting(count);
    }
}

void StorageManager::injectRemoteAdmissionFailuresForTesting(size_t count, size_t skip) noexcept
{
    if (mRemoteIoPool != nullptr)
    {
        mRemoteIoPool->injectAdmissionFailuresForTesting(count, skip);
    }
}

void StorageManager::injectRemoteWaitFailuresForTesting(size_t count, size_t skip) noexcept
{
    if (mRemoteIoPool != nullptr)
    {
        mRemoteIoPool->injectWaitFailuresForTesting(count, skip);
    }
}

void StorageManager::injectRetainedCopyInsertFailureForTesting(
    RetainedCopyInsertFaultStage stage, size_t count, size_t skip) noexcept
{
    mRetainedCopyFaultStage = stage;
    mRetainedCopyFaultSkips = skip;
    mRetainedCopyFaultCount = count;
}

bool StorageManager::consumeInjectedRetainedCopyInsertFailure(RetainedCopyInsertFaultStage stage) noexcept
{
    if (mRetainedCopyFaultStage != stage || mRetainedCopyFaultCount == 0)
    {
        return false;
    }
    if (mRetainedCopyFaultSkips > 0)
    {
        --mRetainedCopyFaultSkips;
        return false;
    }
    --mRetainedCopyFaultCount;
    return true;
}

void StorageManager::setPoisonTeardownTimeoutForTesting(std::chrono::milliseconds timeout) noexcept
{
    mPoisonTeardownTimeout = timeout;
}

void StorageManager::waitRemoteIoIdle()
{
    if (mRemoteIoPool != nullptr)
    {
        mRemoteIoPool->waitIdle();
        reapQuiescedRemoteTransfers();
    }
}

void StorageManager::runRemoteTransfer(RemoteMemClient& client, bool write, std::vector<RemoteIo> const& ios,
    size_t bytes, CUstream stream, std::unique_ptr<StagingBuffer>& staging)
{
    // Preallocate the unquiesced tracking list node BEFORE submit() so an OOM or exception after submit() can never
    // drop the attempt or release its live staging lease.
    std::list<UnquiescedRemoteTransfer> syncUnquiescedNode;
    if (!client.streamOrdered())
    {
        syncUnquiescedNode.emplace_back();
    }
    auto attempt = client.submit(write, ios, bytes, stream);
    if (attempt == nullptr)
    {
        client.fail("KVCM2 remote level: backend returned null transfer attempt");
    }
    if (client.streamOrdered())
    {
        // Concluded at once; the staging lease, retired on the stream, is reused only after the copies have run.
        auto const outcome = attempt->poll();
        if (!outcome.has_value() || !outcome->ok())
        {
            client.fail(outcome.has_value() ? outcome->fault : "KVCM2 remote level: a transfer did not conclude");
        }
        return;
    }
    bool provenQuiesced = false;
    auto quarantineIfUnquiesced = FuncGuard(
        [&]() noexcept
        {
            if (!provenQuiesced && attempt != nullptr)
            {
                *syncUnquiescedNode.begin()
                    = UnquiescedRemoteTransfer{std::move(attempt), std::move(staging), nullptr, &client};
                mUnquiescedRemoteTransfers->splice(mUnquiescedRemoteTransfers->end(), syncUnquiescedNode);
            }
        });
    int64_t const timeoutMs = client.transferConfig().timeoutMs;
    auto const failTimeout = [&]()
    {
        // Format on the stack so OOM cannot throw before client.fail() records mFailed = true.
        char msgBuf[256];
        int const n = std::snprintf(msgBuf, sizeof(msgBuf),
            "KVCM2 remote level: a %s of %zu page(s) x %zu B timed out after %lld ms", write ? "WRITE" : "READ",
            ios.size(), bytes, static_cast<long long>(timeoutMs));
        if (n > 0)
        {
            size_t const len = std::min(static_cast<size_t>(n), sizeof(msgBuf) - 1);
            client.fail(std::string_view(msgBuf, len));
        }
        client.fail("KVCM2 remote level: remote transfer timed out");
    };
    std::optional<RemoteTransferOutcome> outcome;
    try
    {
        outcome = attempt->wait(timeoutMs);
        provenQuiesced = queryQuiescedSafe(*attempt);
    }
    catch (std::exception const& e)
    {
        provenQuiesced = queryQuiescedSafe(*attempt);
        // Run explicitly rather than relying on ~FuncGuard, which skips cleanup when KVCM2 is poisoned.
        quarantineIfUnquiesced.run();
        client.fail(e.what());
    }
    catch (...)
    {
        provenQuiesced = queryQuiescedSafe(*attempt);
        quarantineIfUnquiesced.run();
        client.fail("KVCM2 remote level: unexpected error waiting for remote transfer");
    }
    if (!provenQuiesced)
    {
        // Splice before throwing so mUnquiescedRemoteTransfers owns attempt + staging immediately, and reject even
        // outcome->ok() when !quiesced so callers never dereference the moved-from staging unique_ptr.
        quarantineIfUnquiesced.run();
        if (!outcome.has_value())
        {
            failTimeout();
        }
        if (!outcome->ok())
        {
            client.fail(outcome->fault);
        }
        client.fail("KVCM2 remote level: transfer did not quiesce after returning");
    }
    quarantineIfUnquiesced.cancel();
    if (!outcome.has_value())
    {
        failTimeout();
    }
    if (!outcome->ok())
    {
        client.fail(outcome->fault);
    }
}

// ---------------------------------------------------------------------------
// newSlots
// ---------------------------------------------------------------------------

LocalityDomainId StorageManager::resolveLocalityDomain(
    CacheLevel level, std::optional<LocalityDomainId> localityDomainId) const
{
    if (level != kHotLevel || mNumLocalityDomains == 1)
    {
        return LocalityDomainId{0};
    }
    TLLM_CHECK_WITH_INFO(localityDomainId.has_value(), "locality_domain_id is required on a localized GPU tier");
    TLLM_CHECK_WITH_INFO(*localityDomainId >= 0 && *localityDomainId < mNumLocalityDomains,
        "locality_domain_id %d out of range for %d locality domain(s)", localityDomainId->value(), mNumLocalityDomains);
    return *localityDomainId;
}

std::optional<LocalityDomainId> StorageManager::localityDomainFilter(
    CacheLevel level, std::optional<LocalityDomainId> localityDomainId) const
{
    if (level != kHotLevel || mNumLocalityDomains == 1)
    {
        return std::nullopt;
    }
    return resolveLocalityDomain(level, localityDomainId);
}

bool StorageManager::localityDomainHint(CacheLevel level) const
{
    return level == kHotLevel && mNumLocalityDomains > 1;
}

SlotCount StorageManager::allocatableSlots(CacheLevel level, PoolGroupBase const& pg, LocalityDomainId domain) const
{
    if (!localityDomainHint(level))
    {
        return pg.numFreeSlots(domain);
    }
    SlotCount total = 0;
    for (LocalityDomainId d{0}; d < pg.numLocalityDomains(); ++d)
    {
        total += pg.numFreeSlots(d);
    }
    return total;
}

std::vector<Slot> StorageManager::allocatePreferring(
    CacheLevel level, PoolGroupBase& pg, SlotCount numSlots, LocalityDomainId domain)
{
    if (!localityDomainHint(level))
    {
        return pg.allocateMultiple(numSlots, domain);
    }
    std::vector<Slot> slots = pg.allocateMultiple(std::min(numSlots, pg.numFreeSlots(domain)), domain);
    for (LocalityDomainId d{0}; d < pg.numLocalityDomains(); ++d)
    {
        SlotCount const missing = numSlots - slotCountValueFromSize(slots.size());
        if (d == domain || missing == 0)
        {
            continue;
        }
        auto more = pg.allocateMultiple(std::min(missing, pg.numFreeSlots(d)), d);
        std::move(more.begin(), more.end(), std::back_inserter(slots));
    }
    return slots;
}

TypedVec<LifeCycleId, std::vector<Slot>> StorageManager::newSlots(CacheLevel level,
    TypedVec<LifeCycleId, SlotCount> const& numSlotsPerLc, MigrationRecorder const& migrationRecorder,
    DropRecorder const& dropRecorder, std::optional<LocalityDomainId> localityDomainId)
{
    auto const& grouping = lifeCycleGrouping(level);
    TLLM_CHECK_DEBUG(numSlotsPerLc.size() == numLifeCycles());
    auto& storage = *mLevels.at(level).storage;
    LocalityDomainId const domain = resolveLocalityDomain(level, localityDomainId);

    // Aggregate by pool group.
    TypedVec<PoolGroupIndex, SlotCount> pgNumSlots(numPoolGroups(level), 0);
    for (LifeCycleId lcId{0}; lcId < numSlotsPerLc.size(); ++lcId)
    {
        SlotCount const numSlots = numSlotsPerLc[lcId];
        if (numSlots < 0)
        {
            throw LogicError("StorageManager::newSlots: slot count must be non-negative");
        }
        pgNumSlots[grouping[lcId]] += numSlots;
    }

    // Prepare free slots if needed.
    bool needMore = false;
    for (PoolGroupIndex pgIdx{0}; pgIdx < pgNumSlots.size(); ++pgIdx)
    {
        if (pgNumSlots[pgIdx] > storage.numFreeSlots(pgIdx, domain))
        {
            needMore = true;
            break;
        }
    }

    if (needMore)
    {
        prepareFreeSlots(level, pgNumSlots, migrationRecorder, dropRecorder, localityDomainId);
    }

    // A14: post-condition — free-slot counts satisfy requirements.
    for (PoolGroupIndex pgIdx{0}; pgIdx < pgNumSlots.size(); ++pgIdx)
    {
        TLLM_CHECK_DEBUG_WITH_INFO(pgNumSlots[pgIdx] <= allocatableSlots(level, poolGroup(level, pgIdx), domain),
            "Free slot count does not satisfy requirement after prepareFreeSlots");
    }

    // Allocate.
    TypedVec<LifeCycleId, std::vector<Slot>> ret(numLifeCycles());
    try
    {
        for (LifeCycleId lcId{0}; lcId < ret.size(); ++lcId)
        {
            PoolGroupIndex pg = grouping[lcId];
            ret[lcId] = allocatePreferring(level, poolGroup(level, pg), numSlotsPerLc[lcId], domain);
        }
    }
    catch (...)
    {
        for (LifeCycleId lcId{0}; lcId < ret.size(); ++lcId)
        {
            PoolGroupIndex pg = grouping[lcId];
            for (auto& s : ret[lcId])
                storage.release(pg, std::move(s));
        }
        throw;
    }
    return ret;
}

TypedVec<LifeCycleId, std::vector<Slot>> StorageManager::newGpuSlots(
    TypedVec<LifeCycleId, SlotCount> const& numSlotsPerLc, MigrationRecorder const& migrationRecorder,
    DropRecorder const& dropRecorder, std::optional<LocalityDomainId> localityDomainId)
{
    return newSlots(kHotLevel, numSlotsPerLc, migrationRecorder, dropRecorder, localityDomainId);
}

std::vector<Slot> StorageManager::newSlotsForPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount numSlots,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder,
    std::optional<LocalityDomainId> localityDomainId)
{
    if (numSlots < 0)
    {
        throw LogicError("StorageManager::newSlotsForPoolGroup: numSlots must be non-negative");
    }
    auto& storage = *mLevels.at(level).storage;
    LocalityDomainId const domain = resolveLocalityDomain(level, localityDomainId);
    if (numSlots > storage.numFreeSlots(pgIdx, domain))
    {
        TypedVec<PoolGroupIndex, SlotCount> requirements(numPoolGroups(level), 0);
        requirements.at(pgIdx) = numSlots;
        prepareFreeSlots(level, requirements, migrationRecorder, dropRecorder, localityDomainId);
    }
    TLLM_CHECK_DEBUG(numSlots <= allocatableSlots(level, poolGroup(level, pgIdx), domain));
    return allocatePreferring(level, poolGroup(level, pgIdx), numSlots, domain);
}

namespace
{

//! A failed host-drop hand-off is logged for the first kHostDropErrorLogFirst failures, then every
//! kHostDropErrorLogEvery-th.
constexpr int64_t kHostDropErrorLogFirst = 20;
constexpr int64_t kHostDropErrorLogEvery = 10000;
//! The ring has at least this many slots, whatever size is requested.
constexpr size_t kHostDropMinRingSlots = 16;
//! Ring slots are aligned to host pages.
constexpr size_t kHostDropSlotAlignment = 4096;
//! Page-index pairs one launch of the copy kernel takes.
constexpr size_t kHostDropMaxPairsPerLaunch = 16384;

void logHostDropError(char const* where, int64_t count, char const* what)
{
    if (count <= kHostDropErrorLogFirst || count % kHostDropErrorLogEvery == 0)
    {
        TLLM_LOG_WARNING(
            "KV cache host-drop hand-off failed in %s (#%lld): %s", where, static_cast<long long>(count), what);
    }
}

//! `page` as a committed page, or null.
CommittedPage const* asCommitted(Page const& page) noexcept
{
    return page.isCommitted() ? static_cast<CommittedPage const*>(&page) : nullptr;
}

std::string blockKey(CommittedPage const& page)
{
    auto const& key = page.block->key;
    return std::string(reinterpret_cast<char const*>(key.data()), key.size());
}

} // namespace

void StorageManager::_handOffEvictedPages(std::vector<SharedPtr<Page>> const& pages, CacheLevel level)
{
    _handOffPages(pages, level);
    if (!hostDropAsync())
    {
        return;
    }
    // The pages the drop prunes with it leave the cache too; hand them off in the same eviction, by level.
    std::map<CacheLevel, std::vector<SharedPtr<Page>>> prunedByLevel;
    try
    {
        for (auto& page : _pagesPrunedWith(pages))
        {
            CacheLevel const pageLevel = page->cacheLevel;
            prunedByLevel[pageLevel].push_back(std::move(page));
        }
    }
    catch (std::exception const& error)
    {
        logHostDropError("eviction", ++mHostDropStats.errors, error.what());
        return;
    }
    for (auto const& [prunedLevel, pruned] : prunedByLevel)
    {
        _handOffPages(pruned, prunedLevel);
    }
}

void StorageManager::_handOffPages(std::vector<SharedPtr<Page>> const& pages, CacheLevel level)
{
    if (cacheTier(level) == CacheTier::HOST_MEM && hostDropAsync())
    {
        try
        {
            std::vector<Page*> rawPages;
            rawPages.reserve(pages.size());
            for (auto const& page : pages)
            {
                rawPages.push_back(page.get());
            }
            _queueHostDrops(rawPages, level);
        }
        catch (std::exception const& error)
        {
            logHostDropError("eviction", ++mHostDropStats.errors, error.what());
        }
    }
    for (auto const& page : pages)
    {
        page->hostDropHandled = true;
    }
}

std::vector<SharedPtr<Page>> StorageManager::_pagesPrunedWith(std::vector<SharedPtr<Page>> const& pages) const
{
    // Mirrors ~CommittedPage: if Block::unlinkRemovesSubtree(), the block's subtree is detached and freed.
    std::vector<SharedPtr<Page>> pruned;
    std::vector<Block const*> pending;
    for (auto const& page : pages)
    {
        auto const* committed = asCommitted(*page);
        if (committed == nullptr || committed->block == nullptr || committed->block->isOrphan()
            || !Block::unlinkRemovesSubtree(*committed->block, mLifeCycles.getLifeCycle(page->lifeCycle)))
        {
            continue;
        }
        pending.push_back(committed->block);
    }
    std::unordered_set<Block const*> visited;
    while (!pending.empty())
    {
        Block const* block = pending.back();
        pending.pop_back();
        if (!visited.insert(block).second)
        {
            continue;
        }
        for (Page* const page : block->storage)
        {
            if (page != nullptr && page->isCommitted() && !page->hostDropHandled && page->cacheLevel != kHotLevel
                && page->hasValidSlot() && page->status() == PageStatus::DROPPABLE && page->scheduledForEviction()
                && cacheTier(page->cacheLevel) == CacheTier::HOST_MEM)
            {
                pruned.push_back(page->sharedFromThis());
            }
        }
        for (auto const& [key, child] : block->next)
        {
            pending.push_back(child.get());
        }
    }
    return pruned;
}

HostDropRingInfo StorageManager::setUpHostDropRing(size_t ringBytes)
{
    std::lock_guard<std::mutex> lock(mHostDropMutex);
    if (mHostDropRing)
    {
        TLLM_CHECK_WITH_INFO(ringBytes == mHostDropRingBytes,
            "setUpHostDropRing: the ring is already set up with %zu bytes, not %zu", mHostDropRingBytes, ringBytes);
    }
    else
    {
        size_t slotBytes = 0;
        for (CacheLevel level{0}; level < mLevels.size(); ++level)
        {
            if (cacheTier(level) != CacheTier::HOST_MEM)
            {
                continue;
            }
            for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(level); ++pgIdx)
            {
                slotBytes = std::max(slotBytes, slotSize(level, pgIdx).at(PoolIndex{0}));
            }
        }
        TLLM_CHECK_WITH_INFO(slotBytes > 0, "setUpHostDropRing: no host-memory cache level");
        slotBytes = (slotBytes + kHostDropSlotAlignment - 1) / kHostDropSlotAlignment * kHostDropSlotAlignment;
        size_t const numSlots = std::max(ringBytes / slotBytes, kHostDropMinRingSlots);
        // Built in locals and published only after the last allocation succeeded: a failed call leaves nothing
        // behind, and a retry starts afresh.
        CUcontext context = nullptr;
        cuCheck(cuCtxGetCurrent(&context));
        auto stream = std::make_unique<CachedCudaStream>();
        auto copier = std::make_unique<BatchedPageCopier>();
        bool const kernel = copier->kernelEnabled() && copier->pageIndexLocation() == PageIndexLocation::kDevice;
        auto pairs
            = kernel ? allocateDeviceMemory<PageIndexPair>(kHostDropMaxPairsPerLaunch) : CudaUniqPtr<PageIndexPair>{};
        // The ring first: it is the allocation a request too large fails, and the slot tables scale with it.
        auto ring = std::make_unique<StaticHostMem>(numSlots * slotBytes);
        std::vector<int32_t> freeSlots;
        freeSlots.reserve(numSlots);
        for (size_t i = numSlots; i > 0; --i)
        {
            freeSlots.push_back(static_cast<int32_t>(i - 1));
        }
        std::vector<HostDropSlotState> slotState(numSlots, HostDropSlotState::kFree);

        mHostDropCtx = context;
        mHostDropStream = std::move(stream);
        mHostDropCopier = std::move(copier);
        mHostDropKernel = kernel;
        mHostDropPairsDev = std::move(pairs);
        mHostDropPairsCap = kernel ? kHostDropMaxPairsPerLaunch : 0;
        mHostDropRing = std::move(ring);
        mHostDropSlotBytes = slotBytes;
        mHostDropFree = std::move(freeSlots);
        mHostDropSlotState = std::move(slotState);
        mHostDropRingBytes = ringBytes;
        mHostDropClosing = false;
        mHostDropAsync.store(true, std::memory_order_release);
        TLLM_LOG_INFO("KV cache host-drop ring: %zu slots x %zu B, copy=%s", numSlots, slotBytes,
            mHostDropKernel ? "kernel" : "hostfn");
    }
    return HostDropRingInfo{.address = static_cast<uint64_t>(mHostDropRing->address()),
        .slotBytes = static_cast<uint64_t>(mHostDropSlotBytes),
        .numSlots = static_cast<int64_t>(mHostDropSlotState.size()),
        .kernelCopy = mHostDropKernel};
}

std::vector<HostDropRingRecord> StorageManager::drainHostDrops(size_t maxRecords)
{
    std::vector<HostDropRingRecord> out;
    std::lock_guard<std::mutex> lock(mHostDropMutex);
    // A poisoned copy records no completion event, so its batch would read as complete too early.
    if (mHostDropCtx == nullptr || mHostDropClosing || Poison::poisoned())
    {
        return out;
    }
    // Event queries need the ring's context, and the consumer's thread may have none or another one current. The
    // scope restores the caller's context on every return path.
    CudaContextScope const context(mHostDropCtx);
    if (!context.usable())
    {
        return out;
    }
    // The batches are picked and `out` sized first, so nothing below can throw once a batch leaves the queue: a
    // drained record always reaches the caller.
    size_t ready = 0;
    size_t total = 0;
    for (auto const& batch : mHostDropQueue)
    {
        if (total > 0 && total + batch.records.size() > maxRecords)
        {
            break;
        }
        if (!batch.consumerDone.queryComplete())
        {
            break;
        }
        total += batch.records.size();
        ++ready;
    }
    out.reserve(total);
    for (size_t i = 0; i < ready; ++i)
    {
        for (auto& r : mHostDropQueue.front().records)
        {
            mHostDropSlotState[static_cast<size_t>(r.slot)] = HostDropSlotState::kDrained;
            out.push_back(std::move(r));
        }
        mHostDropQueue.pop_front();
    }
    return out;
}

void StorageManager::returnUndeliveredHostDrops(std::vector<HostDropRingRecord> const& records)
{
    int64_t returned = 0;
    {
        std::lock_guard<std::mutex> lock(mHostDropMutex);
        for (auto const& record : records)
        {
            auto const index = static_cast<size_t>(record.slot);
            if (index < mHostDropSlotState.size() && mHostDropSlotState[index] == HostDropSlotState::kDrained)
            {
                mHostDropSlotState[index] = HostDropSlotState::kFree;
                mHostDropFree.push_back(record.slot);
                ++returned;
            }
        }
    }
    mHostDropStats.handed -= returned;
    mHostDropStats.ringFull += returned;
    mHostDropSlotsFreed.notify_all();
}

void StorageManager::releaseHostDropSlots(std::vector<int32_t> const& slots)
{
    {
        std::lock_guard<std::mutex> lock(mHostDropMutex);
        if (mHostDropClosing)
        {
            // The ring is going away or gone: a consumer that finishes after teardown started may still return the
            // slots it drained, and anything else is ignored rather than raised on its thread.
            for (int32_t const slot : slots)
            {
                auto const index = static_cast<size_t>(slot);
                if (slot >= 0 && index < mHostDropSlotState.size()
                    && mHostDropSlotState[index] == HostDropSlotState::kDrained)
                {
                    mHostDropSlotState[index] = HostDropSlotState::kFree;
                }
            }
        }
        else
        {
            // Every slot is checked before any is released. A slot released twice, or before it was drained, would
            // give two dropped pages one slot, and the consumer would store one page's KV under the other's key.
            std::vector<bool> releasing(mHostDropSlotState.size(), false);
            for (int32_t const slot : slots)
            {
                TLLM_CHECK_WITH_INFO(slot >= 0 && static_cast<size_t>(slot) < mHostDropSlotState.size(),
                    "releaseHostDropSlots: %d is not a ring slot", slot);
                auto const index = static_cast<size_t>(slot);
                TLLM_CHECK_WITH_INFO(mHostDropSlotState[index] == HostDropSlotState::kDrained && !releasing[index],
                    "releaseHostDropSlots: slot %d was not drained, or is released twice", slot);
                releasing[index] = true;
            }
            for (int32_t const slot : slots)
            {
                mHostDropSlotState[static_cast<size_t>(slot)] = HostDropSlotState::kFree;
                mHostDropFree.push_back(slot);
            }
        }
    }
    mHostDropSlotsFreed.notify_all();
}

void StorageManager::_releaseHostDropResources()
{
    mHostDropAsync.store(false, std::memory_order_release);
    {
        // Close the ring first: a consumer still at work would otherwise keep draining, and holding, slots for as
        // long as this waits. Records it has not drained are dropped.
        std::lock_guard<std::mutex> lock(mHostDropMutex);
        mHostDropClosing = true;
        int64_t undrained = 0;
        for (auto const& batch : mHostDropQueue)
        {
            undrained += static_cast<int64_t>(batch.records.size());
        }
        mHostDropStats.handed -= undrained;
        mHostDropStats.ringFull += undrained;
    }
    // The consumer that releases slots may be a Python thread.
    OptionalGilRelease const gilRelease;
    std::unique_lock<std::mutex> lock(mHostDropMutex);
    if (mHostDropRing)
    {
        // Drained slots may still be read. The slot table stays, so a late release of a leaked ring's slot is a no-op.
        auto const heldByConsumer = [&]
        { return std::count(mHostDropSlotState.begin(), mHostDropSlotState.end(), HostDropSlotState::kDrained); };
        auto const maxWait = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double>(kHostDropTeardownMaxWaitS));
        if (!mHostDropSlotsFreed.wait_for(lock, maxWait, [&] { return heldByConsumer() == 0; }))
        {
            TLLM_LOG_WARNING(
                "KV cache host-drop ring: %lld slots still held by the consumer at shutdown; leaking the ring",
                static_cast<long long>(heldByConsumer()));
            static_cast<void>(mHostDropRing.release());
        }
    }
    if (mHostDropStream)
    {
        mHostDropStream->synchronize();
        mHostDropStream.reset();
    }
    mHostDropQueue.clear();
    mHostDropPairsDev.reset();
    mHostDropCopier.reset();
    mHostDropRing.reset();
    mHostDropFree.clear();
    mHostDropCtx = nullptr;
}

void StorageManager::_leakHostDropResources() noexcept
{
    mHostDropAsync.store(false, std::memory_order_release);
    static_cast<void>(mHostDropRing.release());
    static_cast<void>(mHostDropStream.release());
    static_cast<void>(mHostDropPairsDev.release());
    static_cast<void>(mHostDropCopier.release());
}

void StorageManager::_queueHostDrops(std::vector<Page*> const& pages, CacheLevel level)
{
    // The slots are released right after this returns. Each copy is queued behind its page's ready event, which then
    // becomes the copy's completion, so the slot's next owner waits for it in-stream and nothing is awaited here.
    struct Item
    {
        Page* page;
        CommittedPage const* committed;
        PoolGroupIndex pgIdx;
        size_t bytes;
        int32_t slot;
    };

    std::vector<Item> items;
    bool launched = false;

    // Takes the last free ring slot for a hand-off. The caller holds mHostDropMutex and has checked one is free.
    auto const takeSlot = [&]()
    {
        int32_t const slot = mHostDropFree.back();
        mHostDropFree.pop_back();
        mHostDropSlotState.at(static_cast<size_t>(slot)) = HostDropSlotState::kStaged;
        return slot;
    };

    // Copies `items` into their ring slots behind each page's ready event and queues them for the consumer as one
    // batch. On return the slots belong to the batch and `items` is empty.
    auto const stageItems = [&]()
    {
        if (items.empty())
        {
            return;
        }
        CUstream const stream = mHostDropStream->handle();
        std::vector<CUevent> waits;
        waits.reserve(items.size());
        for (auto const& item : items)
        {
            waits.push_back(item.page->readyEvent.handle());
        }
        streamWaitEvents(reinterpret_cast<CudaStream>(stream), std::move(waits));
        MemAddress const ringBase = mHostDropRing->address();
        std::vector<PoolGroupIndex> groups;
        for (auto const& item : items)
        {
            if (std::find(groups.begin(), groups.end(), item.pgIdx) == groups.end())
            {
                groups.push_back(item.pgIdx);
            }
        }
        for (PoolGroupIndex const pgIdx : groups)
        {
            std::vector<size_t> idx;
            for (size_t i = 0; i < items.size(); ++i)
            {
                if (items[i].pgIdx == pgIdx)
                {
                    idx.push_back(i);
                }
            }
            size_t const bytes = items[idx.front()].bytes;
            if (mHostDropKernel)
            {
                MemAddress const srcBase = std::get<MemAddress>(slotAddress(level, pgIdx, SlotId{0}, PoolIndex{0}));
                auto const pairsDev = reinterpret_cast<CUdeviceptr>(mHostDropPairsDev.get());
                size_t off = 0;
                while (off < idx.size())
                {
                    size_t const n = std::min(idx.size() - off, mHostDropPairsCap);
                    std::vector<PageIndexPair> pairs(n);
                    for (size_t j = 0; j < n; ++j)
                    {
                        auto const& item = items[idx[off + j]];
                        pairs[j] = PageIndexPair{
                            .dst = item.slot, .src = static_cast<int32_t>(toSizeT(item.page->slotId()))};
                    }
                    copyToDeviceSyncSource(pairsDev, pairs.data(), n, stream);
                    PoolCopyArgs args{};
                    args.dstBase = static_cast<CUdeviceptr>(ringBase);
                    args.srcBase = static_cast<CUdeviceptr>(srcBase);
                    args.dstStride = mHostDropSlotBytes;
                    args.srcStride = bytes;
                    args.bytesPerPage = static_cast<uint32_t>(bytes);
                    args.pairs = mHostDropPairsDev.get();
                    args.numPairs = static_cast<uint32_t>(n);
                    launched = true;
                    mHostDropCopier->launch(args, CopyDirection::kH2D, stream);
                    off += n;
                }
            }
            else
            {
                std::vector<CopyTask> tasks;
                tasks.reserve(idx.size());
                for (size_t const i : idx)
                {
                    auto const& item = items[i];
                    tasks.push_back(CopyTask{MemAddress(ringBase + static_cast<size_t>(item.slot) * mHostDropSlotBytes),
                        slotAddress(level, pgIdx, item.page->slotId(), PoolIndex{0})});
                }
                launched = true;
                mCopyEngine->transfer(CacheTier::HOST_MEM, CacheTier::HOST_MEM, bytes, tasks, stream);
            }
        }
        CachedCudaEvent const done(reinterpret_cast<CudaStream>(stream));
        HostDropBatch batch{.consumerDone = CachedCudaEvent(reinterpret_cast<CudaStream>(stream)), .records = {}};
        if (Poison::poisoned())
        {
            // The handler below synchronizes the stream and takes the chunk's slots back.
            throw LogicError("KVCM2 is poisoned: a host-drop ring copy has no completion event");
        }
        batch.records.reserve(items.size());
        for (auto const& item : items)
        {
            item.page->readyEvent = done;
            batch.records.push_back(HostDropRingRecord{.key = blockKey(*item.committed),
                .lifeCycle = static_cast<int32_t>(item.page->lifeCycle.value()),
                .numTokens = static_cast<int32_t>(item.committed->numTokensInBlock),
                .slot = item.slot,
                .bytes = static_cast<uint64_t>(item.bytes)});
        }
        {
            std::lock_guard<std::mutex> lock(mHostDropMutex);
            mHostDropQueue.push_back(std::move(batch));
        }
        mHostDropStats.handed += static_cast<int64_t>(items.size());
        items.clear();
        launched = false;
    };

    try
    {
        items.reserve(pages.size());
        int64_t ringFull = 0;
        {
            std::lock_guard<std::mutex> lock(mHostDropMutex);
            for (auto* page : pages)
            {
                auto const* committed = asCommitted(*page);
                if (committed == nullptr || committed->block == nullptr || !page->hasValidSlot())
                {
                    continue;
                }
                PoolGroupIndex const pgIdx = getPoolGroupIndex(level, page->lifeCycle);
                size_t const bytes = slotSize(level, pgIdx).at(PoolIndex{0});
                if (bytes > mHostDropSlotBytes || mHostDropFree.empty())
                {
                    ++ringFull;
                    continue;
                }
                items.push_back(
                    Item{.page = page, .committed = committed, .pgIdx = pgIdx, .bytes = bytes, .slot = takeSlot()});
            }
        }
        mHostDropStats.ringFull += ringFull;
        stageItems();
    }
    catch (std::exception const& error)
    {
        // Never give a slot to its next owner while a copy may still write it: finish the stream first, then give back
        // the slots of the batch that was not queued. If the stream cannot be shown idle, those slots stay out of
        // circulation (staged, with no batch to drain them) until teardown.
        CUresult const idle
            = launched && mHostDropStream ? cuStreamSynchronize(mHostDropStream->handle()) : CUDA_SUCCESS;
        if (idle == CUDA_SUCCESS)
        {
            std::lock_guard<std::mutex> lock(mHostDropMutex);
            for (auto const& item : items)
            {
                mHostDropSlotState.at(static_cast<size_t>(item.slot)) = HostDropSlotState::kFree;
                mHostDropFree.push_back(item.slot);
            }
        }
        else
        {
            TLLM_LOG_ERROR("KV cache host-drop ring: synchronizing a failed copy returned %d; quarantining %zu slots",
                static_cast<int>(idle), items.size());
        }
        logHostDropError("ring copy", ++mHostDropStats.errors, error.what());
    }
}

void StorageManager::handOffDestroyedPage(Page& page)
{
    // Runs inside ~CommittedPage: no shared pointers to the page may be taken here.
    try
    {
        auto const* committed = asCommitted(page);
        CacheLevel const level = page.cacheLevel;
        if (committed == nullptr || committed->block == nullptr || !page.hasValidSlot()
            || cacheTier(level) != CacheTier::HOST_MEM)
        {
            return;
        }
        if (hostDropAsync())
        {
            _queueHostDrops({&page}, level);
        }
    }
    catch (std::exception const& error)
    {
        logHostDropError("page destruction", ++mHostDropStats.errors, error.what());
    }
}

Address StorageManager::slotAddress(CacheLevel level, PoolGroupIndex pgIdx, SlotId slotId, PoolIndex poolIdx) const
{
    return mLevels.at(level).storage->slotAddress(pgIdx, slotId).at(poolIdx);
}

bool StorageManager::encodePages(FormatLayout& layout, LayerGroupId layerGroup, void* dstBase,
    PageIndexPair const* pageIndices, size_t numPages, CUstream stream)
{
    return submitColdPageCodec(layout.pageIndexLocations.at(layerGroup), pageIndices, numPages, stream,
        [&layout, layerGroup, dstBase](PageIndexPair const* submitted, size_t submittedPages, CUstream submittedStream)
        {
            return layout.codec->encode(
                layerGroup, dstBase, submitted, submittedPages, reinterpret_cast<cudaStream_t>(submittedStream));
        });
}

bool StorageManager::decodePages(FormatLayout& layout, LayerGroupId layerGroup, void const* srcBase,
    PageIndexPair const* pageIndices, size_t numPages, CUstream stream)
{
    return submitColdPageCodec(layout.pageIndexLocations.at(layerGroup), pageIndices, numPages, stream,
        [&layout, layerGroup, srcBase](PageIndexPair const* submitted, size_t submittedPages, CUstream submittedStream)
        {
            return layout.codec->decode(
                layerGroup, srcBase, submitted, submittedPages, reinterpret_cast<cudaStream_t>(submittedStream));
        });
}

void StorageManager::submitMigrationBatch(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId batchingLayerGroupId,
    PageIndexPair const* pageIndices, size_t numPages, CUstream stream, bool requireRemoteWriteConfirm)
{
    TLLM_CHECK_DEBUG(pageIndices != nullptr && numPages > 0);
    if (remoteLevel(srcLevel) != nullptr || remoteLevel(dstLevel) != nullptr)
    {
        if (srcLevel == kHotLevel || dstLevel == kHotLevel)
        {
            submitRemoteHotMigration(
                dstLevel, srcLevel, batchingLayerGroupId, pageIndices, numPages, stream, requireRemoteWriteConfirm);
        }
        else
        {
            submitRemoteColdMigration(dstLevel, srcLevel, getPoolGroupIndex(dstLevel, batchingLayerGroupId),
                getPoolGroupIndex(srcLevel, batchingLayerGroupId), pageIndices, numPages, stream,
                requireRemoteWriteConfirm);
        }
        return;
    }
    auto const& fn = mTransitionTransfers.at(transitionIndex(srcLevel, dstLevel));
    TLLM_CHECK_WITH_INFO(
        static_cast<bool>(fn), "No transfer bound for cache levels %d -> %d", srcLevel.value(), dstLevel.value());
    fn(batchingLayerGroupId, pageIndices, numPages, stream);
}

void StorageManager::submitComposedTranscode(CacheLevel dstLevel, CacheLevel srcLevel,
    LayerGroupId batchingLayerGroupId, PageIndexPair const* pageIndices, size_t numPages, CUstream stream)
{
    PoolGroupIndex const hotPgIdx = getPoolGroupIndex(kHotLevel, batchingLayerGroupId);
    TLLM_CHECK_WITH_INFO(hotPgIdx < mTranscodeScratchSlots.size() && mTranscodeScratchSlots[hotPgIdx].hasValidSlot(),
        "Transcode scratch slot unavailable for pool group %d (%d -> %d)", hotPgIdx.value(), srcLevel.value(),
        dstLevel.value());
    auto& scratch = mTranscodeScratchSlots[hotPgIdx];
    // Order this transcode after any previous user of the shared scratch slot on another stream.
    if (scratch.readyEvent.handle() != nullptr)
    {
        streamWaitEvents(reinterpret_cast<CudaStream>(stream), {scratch.readyEvent.handle()});
    }
    // Always record completion on the stream even if a later submission throws after earlier GPU work was enqueued.
    auto recordScratchDone = FuncGuard(
        [&]() noexcept
        {
            try
            {
                scratch.readyEvent = CachedCudaEvent(reinterpret_cast<CudaStream>(stream));
            }
            catch (...)
            {
            }
        });
    int const scratchSlot = static_cast<int>(scratch.slotId().value());
    for (size_t index = 0; index < numPages; ++index)
    {
        PageIndexPair const toScratch{.dst = scratchSlot, .src = pageIndices[index].src};
        PageIndexPair const fromScratch{.dst = pageIndices[index].dst, .src = scratchSlot};
        submitMigrationBatch(kHotLevel, srcLevel, batchingLayerGroupId, &toScratch, 1, stream);
        submitMigrationBatch(dstLevel, kHotLevel, batchingLayerGroupId, &fromScratch, 1, stream);
    }
}

void StorageManager::submitRawCopyTransfer(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId batchingLayerGroupId,
    PageIndexPair const* pageIndices, size_t numPages, CUstream stream)
{
    PoolGroupIndex const srcPgIdx = getPoolGroupIndex(srcLevel, batchingLayerGroupId);
    PoolGroupIndex const dstPgIdx = getPoolGroupIndex(dstLevel, batchingLayerGroupId);
    auto& srcPoolGroup = poolGroup(srcLevel, srcPgIdx);
    auto& dstPoolGroup = poolGroup(dstLevel, dstPgIdx);
    auto const srcSizes = slotSize(srcLevel, srcPgIdx);
    TLLM_CHECK_DEBUG(srcSizes == slotSize(dstLevel, dstPgIdx));
    for (PoolIndex poolIdx{0}; poolIdx < srcSizes.size(); ++poolIdx)
    {
        std::vector<CopyTask> tasks;
        tasks.reserve(numPages);
        for (size_t index = 0; index < numPages; ++index)
        {
            tasks.push_back({dstPoolGroup.slotAddress(toSlotId(pageIndices[index].dst)).at(poolIdx),
                srcPoolGroup.slotAddress(toSlotId(pageIndices[index].src)).at(poolIdx)});
        }
        // Per pool, not per group: a GPU-tier group holds device-backed pools beside
        // host-backed sparse ones, and the copy engine picks its implementation from
        // the medium. Taking the group's tier would run a device-to-device kernel over
        // host pointers -- legal, since the host memory is registered, but tuned for a
        // bandwidth it does not have.
        mCopyEngine->transfer(poolMedium(dstLevel, dstPgIdx, poolIdx), poolMedium(srcLevel, srcPgIdx, poolIdx),
            srcSizes.at(poolIdx), tasks, stream);
    }
}

void StorageManager::submitNativeEncodedTransfer(CacheLevel dstLevel, CacheLevel srcLevel,
    LayerGroupId batchingLayerGroupId, PageIndexPair const* pageIndices, size_t numPages, CUstream stream)
{
    bool const srcIsHot = srcLevel == kHotLevel;
    PoolGroupIndex const srcPgIdx = getPoolGroupIndex(srcLevel, batchingLayerGroupId);
    PoolGroupIndex const dstPgIdx = getPoolGroupIndex(dstLevel, batchingLayerGroupId);
    auto& srcPoolGroup = poolGroup(srcLevel, srcPgIdx);
    auto& dstPoolGroup = poolGroup(dstLevel, dstPgIdx);

    CacheLevel const coldLevel = srcIsHot ? dstLevel : srcLevel;
    PoolGroupIndex const coldPgIdx = srcIsHot ? dstPgIdx : srcPgIdx;
    CacheTier const coldTier = cacheTier(coldLevel);
    size_t const coldPageBytes = slotSize(coldLevel, coldPgIdx).at(PoolIndex{0});
    FormatLayout& layout = formatLayout(coldLevel);
    auto encodeBatch = [this, &layout, batchingLayerGroupId](
                           void* dstBasePtr, PageIndexPair const* indices, size_t count, CUstream batchStream)
    { return encodePages(layout, batchingLayerGroupId, dstBasePtr, indices, count, batchStream); };
    auto decodeBatch = [this, &layout, batchingLayerGroupId](
                           void const* srcBasePtr, PageIndexPair const* indices, size_t count, CUstream batchStream)
    { return decodePages(layout, batchingLayerGroupId, srcBasePtr, indices, count, batchStream); };

    if (isGpuAccessibleMemory(coldTier))
    {
        MemAddress const coldBase = mLevels.at(coldLevel).storage->getBaseAddress(coldPgIdx, PoolIndex{0}, SlotId{0});
        bool const submitted = srcIsHot
            ? encodeBatch(reinterpret_cast<void*>(coldBase), pageIndices, numPages, stream)
            : decodeBatch(reinterpret_cast<void const*>(coldBase), pageIndices, numPages, stream);
        TLLM_CHECK_WITH_INFO(submitted, "Cold-page codec rejected a migration batch");
        return;
    }

    TLLM_CHECK_WITH_INFO(coldTier == CacheTier::DISK, "Unsupported cold cache tier");
    thread_local std::vector<PageIndexPair> stagingPageIndices;
    size_t remaining = numPages;
    size_t offset = 0;
    while (remaining > 0)
    {
        size_t const maxStagingBytes = remaining > std::numeric_limits<size_t>::max() / coldPageBytes
            ? std::numeric_limits<size_t>::max()
            : coldPageBytes * remaining;
        // 16-byte alignment: the cold-page codec's copy path uses 16-byte vector accesses and
        // requires its base pointer to be 16-aligned. Nothing here needs finer granularity, so
        // this is a floor rather than a computed requirement.
        auto const staging = mPageStagingManager->acquire(coldPageBytes, maxStagingBytes, coldPageBytes, 16, stream);
        size_t const batchSize = std::min(remaining, staging.size() / coldPageBytes);
        stagingPageIndices.resize(batchSize);

        if (srcIsHot)
        {
            for (size_t index = 0; index < batchSize; ++index)
            {
                stagingPageIndices[index] = PageIndexPair{static_cast<int32_t>(index), pageIndices[offset + index].src};
            }
            TLLM_CHECK_WITH_INFO(
                encodeBatch(reinterpret_cast<void*>(staging.address()), stagingPageIndices.data(), batchSize, stream),
                "Cold-page codec rejected a migration batch");

            std::vector<CopyTask> tasks;
            tasks.reserve(batchSize);
            for (size_t index = 0; index < batchSize; ++index)
            {
                tasks.push_back({dstPoolGroup.slotAddress(toSlotId(pageIndices[offset + index].dst)).at(PoolIndex{0}),
                    Address{std::in_place_type<MemAddress>, staging.address() + index * coldPageBytes}});
            }
            mCopyEngine->transfer(CacheTier::DISK, CacheTier::HOST_MEM, coldPageBytes, tasks, stream);
        }
        else
        {
            std::vector<CopyTask> tasks;
            tasks.reserve(batchSize);
            for (size_t index = 0; index < batchSize; ++index)
            {
                tasks.push_back({Address{std::in_place_type<MemAddress>, staging.address() + index * coldPageBytes},
                    srcPoolGroup.slotAddress(toSlotId(pageIndices[offset + index].src)).at(PoolIndex{0})});
            }
            mCopyEngine->transfer(CacheTier::HOST_MEM, CacheTier::DISK, coldPageBytes, tasks, stream);
            for (size_t index = 0; index < batchSize; ++index)
            {
                stagingPageIndices[index] = PageIndexPair{pageIndices[offset + index].dst, static_cast<int32_t>(index)};
            }
            TLLM_CHECK_WITH_INFO(decodeBatch(reinterpret_cast<void const*>(staging.address()),
                                     stagingPageIndices.data(), batchSize, stream),
                "Cold-page codec rejected a migration batch");
        }

        offset += batchSize;
        remaining -= batchSize;
    }

    trimRetainedPageIndices(stagingPageIndices);
}

void StorageManager::submitRemoteHotMigration(CacheLevel dstLevel, CacheLevel srcLevel,
    LayerGroupId batchingLayerGroupId, PageIndexPair const* pageIndices, size_t numPages, CUstream stream,
    bool requireRemoteWriteConfirm)
{
    bool const srcIsHot = srcLevel == kHotLevel;
    CacheLevel const coldLevel = srcIsHot ? dstLevel : srcLevel;
    PoolGroupIndex const coldPgIdx = getPoolGroupIndex(coldLevel, batchingLayerGroupId);
    size_t const coldPageBytes = slotSize(coldLevel, coldPgIdx).at(PoolIndex{0});
    RemoteRange& range = remoteLevel(coldLevel)->remoteRange(coldPgIdx, PoolIndex{0});
    RemoteMemClient& client = range.client();
    // Before any staging lease: a failed level's unquiesced transfer may hold all of it, and the lease would then fail
    // with a plain exception instead of the RemoteMemError that costs only this request.
    client.checkUsable();
    if (mUsesDefaultConcatCodec && client.isMapped())
    {
        // Mirror the default codec's concatenation order. A custom codec can change bytes even at equal sizes.
        auto const hotGroup = getPoolGroupIndex(kHotLevel, batchingLayerGroupId);
        auto const& sizes = slotSize(kHotLevel, hotGroup);
        TLLM_CHECK(std::accumulate(sizes.begin(), sizes.end(), size_t{0}) == coldPageBytes);
        auto const hotBases = poolGroup(kHotLevel, hotGroup).slotAddress(SlotId{0});
        MappedCopyBatch batch(client, stream);
        for (size_t i = 0; i < numPages; ++i)
        {
            auto const& pair = pageIndices[i];
            auto cold = range.locate(toSlotId(srcIsHot ? pair.dst : pair.src)).second;
            auto const hotSlot = static_cast<size_t>(srcIsHot ? pair.src : pair.dst);
            for (PoolIndex pool{0}; pool < sizes.size(); ++pool)
            {
                size_t const bytes = sizes.at(pool);
                auto const hot = std::get<MemAddress>(hotBases.at(pool)) + hotSlot * bytes;
                batch.add(srcIsHot ? cold : hot, srcIsHot ? hot : cold, bytes);
                cold += bytes;
            }
        }
        batch.flush();
        return;
    }
    TLLM_CHECK_WITH_INFO(mPageStagingManager != nullptr, "The remote codec path needs page staging");
    FormatLayout& layout = formatLayout(coldLevel);
    auto encodeBatch = [this, &layout, batchingLayerGroupId](
                           void* dstBasePtr, PageIndexPair const* indices, size_t count, CUstream batchStream)
    { return encodePages(layout, batchingLayerGroupId, dstBasePtr, indices, count, batchStream); };
    auto decodeBatch = [this, &layout, batchingLayerGroupId](
                           void const* srcBasePtr, PageIndexPair const* indices, size_t count, CUstream batchStream)
    { return decodePages(layout, batchingLayerGroupId, srcBasePtr, indices, count, batchStream); };

    // Kept across calls, as the disk path's: a migration batch reuses the previous one's allocation.
    thread_local std::vector<PageIndexPair> stagingPageIndices;
    size_t remaining = numPages;
    size_t offset = 0;
    bool const streamOrdered = client.streamOrdered();
    bool const useAsyncRemoteIo = mRemoteIoPool != nullptr && !streamOrdered;
    std::vector<RemoteIo> ios;

    if (useAsyncRemoteIo)
    {
        size_t const batchCap = asyncRemoteBatchCap(coldPageBytes);
        if (srcIsHot)
        {
            // Hot -> remote (async): encode batches into pipelined staging slices and enqueue non-blocking NIXL
            // WRITEs on the stream. Reserve capacity up front so push_back cannot throw after admission. When moving
            // HELD pages (requireRemoteWriteConfirm), wait on host and confirm every leg succeeded before letting
            // _batchedMigrate release the original local slots.
            std::vector<RemoteIoTicket> pendingTickets;
            pendingTickets.reserve(numPages);
            size_t waitedCount = 0;
            bool streamWaitFailed = false;
            auto finalizePendingWritesOnUnwind = FuncGuard(
                [&]() noexcept
                {
                    if (requireRemoteWriteConfirm || streamWaitFailed)
                    {
                        for (size_t i = waitedCount; i < pendingTickets.size(); ++i)
                        {
                            mRemoteIoPool->waitOnHost(pendingTickets[i].ticket);
                        }
                        reapQuiescedRemoteTransfers();
                    }
                    else
                    {
                        for (size_t i = waitedCount; i < pendingTickets.size(); ++i)
                        {
                            try
                            {
                                if (mRemoteIoPool->waitOnStream(stream, pendingTickets[i].ticket) != CUDA_SUCCESS)
                                {
                                    streamWaitFailed = true;
                                    mRemoteIoPool->waitOnHost(pendingTickets[i].ticket);
                                }
                            }
                            catch (...)
                            {
                                streamWaitFailed = true;
                                mRemoteIoPool->waitOnHost(pendingTickets[i].ticket);
                            }
                        }
                    }
                });
            while (remaining > 0)
            {
                size_t const rawMax = remaining > std::numeric_limits<size_t>::max() / coldPageBytes
                    ? std::numeric_limits<size_t>::max()
                    : coldPageBytes * remaining;
                size_t const maxStagingBytes = std::min(rawMax, batchCap);
                auto staging = acquireAsyncRemoteStaging(
                    coldPageBytes, maxStagingBytes, coldPageBytes, 16, stream, nullptr, &client);
                MemAddress const base = staging->address();
                size_t const batchSize = std::min(remaining, staging->size() / coldPageBytes);
                auto handle = std::make_shared<AsyncRemoteStagingHandle>();
                handle->staging = std::move(staging);
                AsyncStagingSetupGuard guard(handle, stream);

                stagingPageIndices.resize(batchSize);
                for (size_t index = 0; index < batchSize; ++index)
                {
                    stagingPageIndices[index]
                        = PageIndexPair{static_cast<int32_t>(index), pageIndices[offset + index].src};
                }
                TLLM_CHECK_WITH_INFO(
                    encodeBatch(reinterpret_cast<void*>(base), stagingPageIndices.data(), batchSize, stream),
                    "Cold-page codec rejected a migration batch");
                ios.clear();
                ios.reserve(batchSize);
                for (size_t index = 0; index < batchSize; ++index)
                {
                    auto const [donor, remoteAddr] = range.locate(toSlotId(pageIndices[offset + index].dst));
                    ios.push_back(RemoteIo{base + index * coldPageBytes, donor, remoteAddr});
                }
                RemoteIoTicket sub;
                cuCheck(mRemoteIoPool->enqueueOnStream(client, /*write=*/true, std::move(ios), coldPageBytes,
                    client.transferConfig().timeoutMs, stream, handle, sub));
                pendingTickets.push_back(std::move(sub));
                guard.markNoPostTransferGpuUse();
                offset += batchSize;
                remaining -= batchSize;
            }
            if (requireRemoteWriteConfirm)
            {
                finalizePendingWritesOnUnwind.cancel();
                auto const result = mRemoteIoPool->waitForAll(pendingTickets);
                reapQuiescedRemoteTransfers();
                result.check(client, "KVCM2 remote level: asynchronous remote write failed");
            }
            else
            {
                for (; waitedCount < pendingTickets.size(); ++waitedCount)
                {
                    try
                    {
                        CUresult const res = mRemoteIoPool->waitOnStream(stream, pendingTickets[waitedCount].ticket);
                        if (res != CUDA_SUCCESS)
                        {
                            streamWaitFailed = true;
                            cuCheck(res);
                        }
                    }
                    catch (...)
                    {
                        streamWaitFailed = true;
                        throw;
                    }
                }
                finalizePendingWritesOnUnwind.cancel();
            }
        }
        else
        {
            // Remote -> hot (async): enqueue all RDMA READ legs of a wave in parallel across worker threads, wait and
            // validate every leg's per-leg success on the host, and ONLY THEN schedule GPU decodeBatch consumers.
            // On failure or unquiesced timeout, zero decodeBatch calls are enqueued on the stream.
            size_t const maxWaveBatches
                = std::clamp<size_t>(static_cast<size_t>(mRemoteIoPool->numWorkers()) * 2u, 2u, 8u);

            struct ReadBatch
            {
                std::shared_ptr<AsyncRemoteStagingHandle> handle;
                std::unique_ptr<AsyncStagingSetupGuard> guard;
                MemAddress base{0};
                size_t offset{0};
                size_t batchSize{0};
                RemoteIoTicket ticket;
            };

            while (remaining > 0)
            {
                std::vector<ReadBatch> wave;
                wave.reserve(maxWaveBatches);
                auto abortWaveOnUnwind = FuncGuard(
                    [&]() noexcept
                    {
                        for (auto& batch : wave)
                        {
                            mRemoteIoPool->waitOnHost(batch.ticket.ticket);
                            batch.guard->markNoPostTransferGpuUse();
                        }
                        wave.clear();
                        reapQuiescedRemoteTransfers();
                    });
                while (remaining > 0 && wave.size() < maxWaveBatches)
                {
                    size_t const rawMax = remaining > std::numeric_limits<size_t>::max() / coldPageBytes
                        ? std::numeric_limits<size_t>::max()
                        : coldPageBytes * remaining;
                    size_t const maxStagingBytes = std::min(rawMax, batchCap);
                    std::unique_ptr<StagingBuffer> staging;
                    if (wave.empty())
                    {
                        staging = acquireAsyncRemoteStaging(
                            coldPageBytes, maxStagingBytes, coldPageBytes, 16, stream, &client, nullptr);
                    }
                    else
                    {
                        reapQuiescedRemoteTransfers();
                        staging = mPageStagingManager->tryAcquire(
                            coldPageBytes, maxStagingBytes, coldPageBytes, 16, std::optional<CUstream>{stream});
                        if (staging == nullptr)
                        {
                            break;
                        }
                    }
                    MemAddress const base = staging->address();
                    size_t const batchSize = std::min(remaining, staging->size() / coldPageBytes);
                    auto handle = std::make_shared<AsyncRemoteStagingHandle>();
                    handle->staging = std::move(staging);
                    auto guard = std::make_unique<AsyncStagingSetupGuard>(handle, stream);
                    ios.clear();
                    ios.reserve(batchSize);
                    for (size_t index = 0; index < batchSize; ++index)
                    {
                        auto const [donor, remoteAddr] = range.locate(toSlotId(pageIndices[offset + index].src));
                        ios.push_back(RemoteIo{base + index * coldPageBytes, donor, remoteAddr});
                    }
                    RemoteIoTicket sub;
                    cuCheck(mRemoteIoPool->enqueueOnStream(client, /*write=*/false, std::move(ios), coldPageBytes,
                        client.transferConfig().timeoutMs, stream, handle, sub));
                    wave.push_back(
                        ReadBatch{std::move(handle), std::move(guard), base, offset, batchSize, std::move(sub)});
                    offset += batchSize;
                    remaining -= batchSize;
                }
                RemoteIoResult result;
                for (auto const& batch : wave)
                {
                    result.merge(mRemoteIoPool->waitForResult(batch.ticket));
                }
                abortWaveOnUnwind.cancel();
                if (!result.succeeded || client.failed())
                {
                    for (auto& batch : wave)
                    {
                        batch.guard->markNoPostTransferGpuUse();
                    }
                    wave.clear();
                    reapQuiescedRemoteTransfers();
                    result.check(client, "KVCM2 remote level: asynchronous remote read failed");
                }
                // Every READ leg in this wave has concluded, passed its memory barrier (dmb oshst + release/acquire),
                // and succeeded; it is now safe to schedule GPU decodeBatch consumers against staging.
                for (auto& batch : wave)
                {
                    stagingPageIndices.resize(batch.batchSize);
                    for (size_t index = 0; index < batch.batchSize; ++index)
                    {
                        stagingPageIndices[index]
                            = PageIndexPair{pageIndices[batch.offset + index].dst, static_cast<int32_t>(index)};
                    }
                    TLLM_CHECK_WITH_INFO(decodeBatch(reinterpret_cast<void const*>(batch.base),
                                             stagingPageIndices.data(), batch.batchSize, stream),
                        "Cold-page codec rejected a migration batch");
                    batch.guard->recordCompletionEvent();
                }
                wave.clear();
                reapQuiescedRemoteTransfers();
            }
        }
        trimRetainedPageIndices(stagingPageIndices);
        return;
    }

    while (remaining > 0)
    {
        size_t const maxStagingBytes = remaining > std::numeric_limits<size_t>::max() / coldPageBytes
            ? std::numeric_limits<size_t>::max()
            : coldPageBytes * remaining;
        ios.clear();
        if (srcIsHot)
        {
            // Hot -> remote: encode into staging on the stream, then WRITE once the encode is done.
            auto staging = std::make_unique<StagingBuffer>(*mPageStagingManager, coldPageBytes, maxStagingBytes,
                coldPageBytes, 16, std::optional<CUstream>{stream});
            MemAddress const base = staging->address();
            size_t const batchSize = std::min(remaining, staging->size() / coldPageBytes);
            stagingPageIndices.resize(batchSize);
            for (size_t index = 0; index < batchSize; ++index)
            {
                stagingPageIndices[index] = PageIndexPair{static_cast<int32_t>(index), pageIndices[offset + index].src};
            }
            TLLM_CHECK_WITH_INFO(
                encodeBatch(reinterpret_cast<void*>(base), stagingPageIndices.data(), batchSize, stream),
                "Cold-page codec rejected a migration batch");
            for (size_t index = 0; index < batchSize; ++index)
            {
                auto const [donor, remoteAddr] = range.locate(toSlotId(pageIndices[offset + index].dst));
                ios.push_back(RemoteIo{base + index * coldPageBytes, donor, remoteAddr});
            }
            // Stream-ordered, the WRITE starts when the stream has encoded the batch and the lease retires after
            // it; on the host, it waits for the encode.
            if (!streamOrdered)
            {
                cuCheck(cuStreamSynchronize(stream));
            }
            runRemoteTransfer(client, /*write=*/true, ios, coldPageBytes, stream, staging);
            offset += batchSize;
            remaining -= batchSize;
        }
        else
        {
            // Remote -> hot: READ into staging, then decode on the stream. Stream-ordered, the lease is the
            // stream's from the start and the READ begins when the stream reaches it; on the host, the lease is
            // host-synchronous and moves to the stream only after the READ has finished.
            auto staging = std::make_unique<StagingBuffer>(*mPageStagingManager, coldPageBytes, maxStagingBytes,
                coldPageBytes, 16, streamOrdered ? std::optional<CUstream>{stream} : std::nullopt);
            MemAddress const base = staging->address();
            size_t const batchSize = std::min(remaining, staging->size() / coldPageBytes);
            for (size_t index = 0; index < batchSize; ++index)
            {
                auto const [donor, remoteAddr] = range.locate(toSlotId(pageIndices[offset + index].src));
                ios.push_back(RemoteIo{base + index * coldPageBytes, donor, remoteAddr});
            }
            runRemoteTransfer(client, /*write=*/false, ios, coldPageBytes, stream, staging);
            if (!streamOrdered)
            {
                staging->setStream(stream);
            }
            stagingPageIndices.resize(batchSize);
            for (size_t index = 0; index < batchSize; ++index)
            {
                stagingPageIndices[index] = PageIndexPair{pageIndices[offset + index].dst, static_cast<int32_t>(index)};
            }
            TLLM_CHECK_WITH_INFO(
                decodeBatch(reinterpret_cast<void const*>(base), stagingPageIndices.data(), batchSize, stream),
                "Cold-page codec rejected a migration batch");
            offset += batchSize;
            remaining -= batchSize;
        }
    }
    trimRetainedPageIndices(stagingPageIndices);
}

void StorageManager::submitRemoteColdMigration(CacheLevel dstLevel, CacheLevel srcLevel, PoolGroupIndex dstPgIdx,
    PoolGroupIndex srcPgIdx, PageIndexPair const* pageIndices, size_t numPages, CUstream stream,
    bool requireRemoteWriteConfirm)
{
    auto* const srcRemote = remoteLevel(srcLevel);
    auto* const dstRemote = remoteLevel(dstLevel);
    auto const sizes = slotSize(srcLevel, srcPgIdx);
    TLLM_CHECK_DEBUG(sizes == slotSize(dstLevel, dstPgIdx));
    auto& srcGroup = poolGroup(srcLevel, srcPgIdx);
    auto& dstGroup = poolGroup(dstLevel, dstPgIdx);
    // Cold levels hold one pool per group (the codec's single cold page), but nothing here depends on it.
    for (PoolIndex poolIdx{0}; poolIdx < sizes.size(); ++poolIdx)
    {
        size_t const pageBytes = sizes.at(poolIdx);
        RemoteRange* const srcRange = srcRemote != nullptr ? &srcRemote->remoteRange(srcPgIdx, poolIdx) : nullptr;
        RemoteRange* const dstRange = dstRemote != nullptr ? &dstRemote->remoteRange(dstPgIdx, poolIdx) : nullptr;
        // Both direct and staged copies require a GPU-addressable local endpoint.
        TLLM_CHECK_WITH_INFO(srcRange != nullptr || isGpuAccessibleMemory(poolMedium(srcLevel, srcPgIdx, poolIdx)),
            "Remote level: unsupported source medium");
        TLLM_CHECK_WITH_INFO(dstRange != nullptr || isGpuAccessibleMemory(poolMedium(dstLevel, dstPgIdx, poolIdx)),
            "Remote level: unsupported destination medium");
        // Stream-ordered only if every remote side's transfers are: the legs (and the local copies) then follow one
        // another on the stream.
        bool const streamOrdered = (srcRange == nullptr || srcRange->client().streamOrdered())
            && (dstRange == nullptr || dstRange->client().streamOrdered());
        // Before any staging lease, as in submitRemoteHotMigration.
        for (RemoteRange const* remoteRange : {srcRange, dstRange})
        {
            if (remoteRange != nullptr)
            {
                remoteRange->client().checkUsable();
            }
        }
        // A single failed CUDA copy cannot identify which of two clients to retire.
        auto& client = (dstRange ? dstRange : srcRange)->client();
        bool const sameClient = !srcRange || !dstRange || &srcRange->client() == &dstRange->client();
        if (sameClient && client.isMapped())
        {
            // Cold pages are already encoded. Copy the complete representation between mapped slots.
            auto const address = [poolIdx](RemoteRange const* range, auto& group, SlotId slot) -> CUdeviceptr
            { return range ? range->locate(slot).second : std::get<MemAddress>(group.slotAddress(slot).at(poolIdx)); };
            MappedCopyBatch batch(client, stream);
            for (size_t i = 0; i < numPages; ++i)
            {
                batch.add(address(dstRange, dstGroup, toSlotId(pageIndices[i].dst)),
                    address(srcRange, srcGroup, toSlotId(pageIndices[i].src)), pageBytes);
            }
            batch.flush();
            continue;
        }
        TLLM_CHECK_WITH_INFO(mPageStagingManager != nullptr, "This remote migration needs page staging");
        bool const useAsyncRemoteIo = mRemoteIoPool != nullptr && !streamOrdered;
        std::vector<RemoteIo> ios;
        std::vector<Task<MemAddress, MemAddress>> tasks;
        size_t remaining = numPages;
        size_t offset = 0;

        if (useAsyncRemoteIo)
        {
            size_t const batchCap = asyncRemoteBatchCap(pageBytes);
            if (srcRange == nullptr && dstRange != nullptr)
            {
                // Host -> remote (async): copyHostToDevice + pipelined non-blocking NIXL WRITEs.
                // Background write-through uses best-effort tryAcquire with read headroom and never blocks or
                // promotes other background work. Required writes of HELD pages wait and confirm success on host.
                RemoteMemClient& dstClient = dstRange->client();
                bool const isBackgroundWrite = RemoteIoPool::inBackgroundWriteScope();
                size_t const reserveBytes = mPageStagingManager->totalSize() - (mPageStagingManager->totalSize() / 2);
                std::vector<RemoteIoTicket> pendingTickets;
                pendingTickets.reserve(numPages);
                size_t waitedCount = 0;
                bool streamWaitFailed = false;
                auto finalizePendingWritesOnUnwind = FuncGuard(
                    [&]() noexcept
                    {
                        if (requireRemoteWriteConfirm || streamWaitFailed)
                        {
                            for (size_t i = waitedCount; i < pendingTickets.size(); ++i)
                            {
                                mRemoteIoPool->waitOnHost(pendingTickets[i].ticket);
                            }
                            reapQuiescedRemoteTransfers();
                        }
                        else
                        {
                            for (size_t i = waitedCount; i < pendingTickets.size(); ++i)
                            {
                                try
                                {
                                    if (mRemoteIoPool->waitOnStream(stream, pendingTickets[i].ticket) != CUDA_SUCCESS)
                                    {
                                        streamWaitFailed = true;
                                        mRemoteIoPool->waitOnHost(pendingTickets[i].ticket);
                                    }
                                }
                                catch (...)
                                {
                                    streamWaitFailed = true;
                                    mRemoteIoPool->waitOnHost(pendingTickets[i].ticket);
                                }
                            }
                        }
                    });
                while (remaining > 0)
                {
                    size_t const rawMax = remaining > std::numeric_limits<size_t>::max() / pageBytes
                        ? std::numeric_limits<size_t>::max()
                        : pageBytes * remaining;
                    size_t const maxStagingBytes = std::min(rawMax, batchCap);
                    std::unique_ptr<StagingBuffer> staging;
                    if (isBackgroundWrite)
                    {
                        reapQuiescedRemoteTransfers();
                        size_t const freeBytes = mPageStagingManager->freeBytes();
                        size_t const avail = freeBytes > reserveBytes ? freeBytes - reserveBytes : 0;
                        if (avail >= pageBytes)
                        {
                            staging = mPageStagingManager->tryAcquire(pageBytes, std::min(maxStagingBytes, avail),
                                pageBytes, 16, std::optional<CUstream>{stream});
                        }
                        if (staging == nullptr)
                        {
                            throw OutOfMemoryError(
                                "KVCM2 remote write-through skipped: staging headroom reserved for reads");
                        }
                    }
                    else
                    {
                        staging = acquireAsyncRemoteStaging(
                            pageBytes, maxStagingBytes, pageBytes, 16, stream, nullptr, &dstClient);
                    }
                    size_t const batchSize = std::min(remaining, staging->size() / pageBytes);
                    MemAddress const base = staging->address();
                    auto handle = std::make_shared<AsyncRemoteStagingHandle>();
                    handle->staging = std::move(staging);
                    AsyncStagingSetupGuard guard(handle, stream);

                    tasks.clear();
                    tasks.reserve(batchSize);
                    for (size_t index = 0; index < batchSize; ++index)
                    {
                        tasks.push_back({base + index * pageBytes,
                            std::get<MemAddress>(
                                srcGroup.slotAddress(toSlotId(pageIndices[offset + index].src)).at(poolIdx))});
                    }
                    cuCheck(copyHostToDevice(tasks, static_cast<ssize_t>(pageBytes), stream));

                    ios.clear();
                    ios.reserve(batchSize);
                    for (size_t index = 0; index < batchSize; ++index)
                    {
                        auto const [donor, remoteAddr] = dstRange->locate(toSlotId(pageIndices[offset + index].dst));
                        ios.push_back(RemoteIo{base + index * pageBytes, donor, remoteAddr});
                    }
                    RemoteIoTicket sub;
                    cuCheck(mRemoteIoPool->enqueueOnStream(dstClient, /*write=*/true, std::move(ios), pageBytes,
                        dstClient.transferConfig().timeoutMs, stream, handle, sub));
                    pendingTickets.push_back(std::move(sub));
                    guard.markNoPostTransferGpuUse();
                    offset += batchSize;
                    remaining -= batchSize;
                }
                if (requireRemoteWriteConfirm)
                {
                    finalizePendingWritesOnUnwind.cancel();
                    auto const result = mRemoteIoPool->waitForAll(pendingTickets);
                    reapQuiescedRemoteTransfers();
                    result.check(dstClient, "KVCM2 remote level: asynchronous remote write failed");
                }
                else
                {
                    for (; waitedCount < pendingTickets.size(); ++waitedCount)
                    {
                        try
                        {
                            CUresult const res
                                = mRemoteIoPool->waitOnStream(stream, pendingTickets[waitedCount].ticket);
                            if (res != CUDA_SUCCESS)
                            {
                                streamWaitFailed = true;
                                cuCheck(res);
                            }
                        }
                        catch (...)
                        {
                            streamWaitFailed = true;
                            throw;
                        }
                    }
                    finalizePendingWritesOnUnwind.cancel();
                }
            }
            else if (srcRange != nullptr && dstRange == nullptr)
            {
                // Remote -> host (async): enqueue all RDMA READ legs in a wave in parallel across worker threads,
                // wait and validate every leg's success on the host, and ONLY THEN schedule GPU copyHostToDevice.
                RemoteMemClient& srcClient = srcRange->client();
                size_t const maxWaveBatches
                    = std::clamp<size_t>(static_cast<size_t>(mRemoteIoPool->numWorkers()) * 2u, 2u, 8u);

                struct ColdReadBatch
                {
                    std::shared_ptr<AsyncRemoteStagingHandle> handle;
                    std::unique_ptr<AsyncStagingSetupGuard> guard;
                    MemAddress base{0};
                    size_t offset{0};
                    size_t batchSize{0};
                    RemoteIoTicket ticket;
                };

                while (remaining > 0)
                {
                    std::vector<ColdReadBatch> wave;
                    wave.reserve(maxWaveBatches);
                    auto abortWaveOnUnwind = FuncGuard(
                        [&]() noexcept
                        {
                            for (auto& batch : wave)
                            {
                                mRemoteIoPool->waitOnHost(batch.ticket.ticket);
                                batch.guard->markNoPostTransferGpuUse();
                            }
                            wave.clear();
                            reapQuiescedRemoteTransfers();
                        });
                    while (remaining > 0 && wave.size() < maxWaveBatches)
                    {
                        size_t const rawMax = remaining > std::numeric_limits<size_t>::max() / pageBytes
                            ? std::numeric_limits<size_t>::max()
                            : pageBytes * remaining;
                        size_t const maxStagingBytes = std::min(rawMax, batchCap);
                        std::unique_ptr<StagingBuffer> staging;
                        if (wave.empty())
                        {
                            staging = acquireAsyncRemoteStaging(
                                pageBytes, maxStagingBytes, pageBytes, 16, stream, &srcClient, nullptr);
                        }
                        else
                        {
                            reapQuiescedRemoteTransfers();
                            staging = mPageStagingManager->tryAcquire(
                                pageBytes, maxStagingBytes, pageBytes, 16, std::optional<CUstream>{stream});
                            if (staging == nullptr)
                            {
                                break;
                            }
                        }
                        size_t const batchSize = std::min(remaining, staging->size() / pageBytes);
                        MemAddress const base = staging->address();
                        auto handle = std::make_shared<AsyncRemoteStagingHandle>();
                        handle->staging = std::move(staging);
                        auto guard = std::make_unique<AsyncStagingSetupGuard>(handle, stream);
                        ios.clear();
                        ios.reserve(batchSize);
                        for (size_t index = 0; index < batchSize; ++index)
                        {
                            auto const [donor, remoteAddr]
                                = srcRange->locate(toSlotId(pageIndices[offset + index].src));
                            ios.push_back(RemoteIo{base + index * pageBytes, donor, remoteAddr});
                        }
                        RemoteIoTicket sub;
                        cuCheck(mRemoteIoPool->enqueueOnStream(srcClient, /*write=*/false, std::move(ios), pageBytes,
                            srcClient.transferConfig().timeoutMs, stream, handle, sub));
                        wave.push_back(ColdReadBatch{
                            std::move(handle), std::move(guard), base, offset, batchSize, std::move(sub)});
                        offset += batchSize;
                        remaining -= batchSize;
                    }
                    RemoteIoResult result;
                    for (auto const& batch : wave)
                    {
                        result.merge(mRemoteIoPool->waitForResult(batch.ticket));
                    }
                    abortWaveOnUnwind.cancel();
                    if (!result.succeeded || srcClient.failed())
                    {
                        for (auto& batch : wave)
                        {
                            batch.guard->markNoPostTransferGpuUse();
                        }
                        wave.clear();
                        reapQuiescedRemoteTransfers();
                        result.check(srcClient, "KVCM2 remote level: asynchronous remote read failed");
                    }
                    for (auto& batch : wave)
                    {
                        tasks.clear();
                        tasks.reserve(batch.batchSize);
                        for (size_t index = 0; index < batch.batchSize; ++index)
                        {
                            tasks.push_back(
                                {std::get<MemAddress>(
                                     dstGroup.slotAddress(toSlotId(pageIndices[batch.offset + index].dst)).at(poolIdx)),
                                    batch.base + index * pageBytes});
                        }
                        cuCheck(copyHostToDevice(tasks, static_cast<ssize_t>(pageBytes), stream));
                        batch.guard->recordCompletionEvent();
                    }
                    wave.clear();
                    reapQuiescedRemoteTransfers();
                }
            }
            else
            {
                // Remote -> remote (async): validate source READ on host BEFORE enqueuing destination WRITE so a
                // failed or unquiesced read never submits a destination WRITE (even when srcClient != dstClient).
                RemoteMemClient& srcClient = srcRange->client();
                RemoteMemClient& dstClient = dstRange->client();
                while (remaining > 0)
                {
                    size_t const rawMax = remaining > std::numeric_limits<size_t>::max() / pageBytes
                        ? std::numeric_limits<size_t>::max()
                        : pageBytes * remaining;
                    size_t const maxStagingBytes = std::min(rawMax, batchCap);
                    auto staging = acquireAsyncRemoteStaging(
                        pageBytes, maxStagingBytes, pageBytes, 16, stream, &srcClient, &dstClient);
                    size_t const batchSize = std::min(remaining, staging->size() / pageBytes);
                    MemAddress const base = staging->address();
                    auto handle = std::make_shared<AsyncRemoteStagingHandle>();
                    handle->staging = std::move(staging);
                    AsyncStagingSetupGuard guard(handle, stream);

                    std::vector<RemoteIo> srcIos;
                    srcIos.reserve(batchSize);
                    std::vector<RemoteIo> dstIos;
                    dstIos.reserve(batchSize);
                    for (size_t index = 0; index < batchSize; ++index)
                    {
                        auto const [srcDonor, srcAddr] = srcRange->locate(toSlotId(pageIndices[offset + index].src));
                        srcIos.push_back(RemoteIo{base + index * pageBytes, srcDonor, srcAddr});
                        auto const [dstDonor, dstAddr] = dstRange->locate(toSlotId(pageIndices[offset + index].dst));
                        dstIos.push_back(RemoteIo{base + index * pageBytes, dstDonor, dstAddr});
                    }
                    RemoteIoTicket readSub;
                    cuCheck(mRemoteIoPool->enqueueOnStream(srcClient, /*write=*/false, std::move(srcIos), pageBytes,
                        srcClient.transferConfig().timeoutMs, stream, handle, readSub));
                    auto const readResult = mRemoteIoPool->waitForResult(readSub);
                    if (!readResult.succeeded || srcClient.failed())
                    {
                        guard.markNoPostTransferGpuUse();
                        reapQuiescedRemoteTransfers();
                        readResult.check(srcClient, "KVCM2 remote level: asynchronous remote-to-remote read failed");
                    }

                    RemoteIoTicket writeSub;
                    cuCheck(mRemoteIoPool->enqueueOnStream(dstClient, /*write=*/true, std::move(dstIos), pageBytes,
                        dstClient.transferConfig().timeoutMs, stream, handle, writeSub));
                    auto const writeResult = mRemoteIoPool->waitForResult(writeSub);
                    guard.markNoPostTransferGpuUse();
                    reapQuiescedRemoteTransfers();
                    writeResult.check(dstClient, "KVCM2 remote level: asynchronous remote-to-remote write failed");
                    offset += batchSize;
                    remaining -= batchSize;
                }
            }
            continue;
        }

        while (remaining > 0)
        {
            size_t const maxStagingBytes = remaining > std::numeric_limits<size_t>::max() / pageBytes
                ? std::numeric_limits<size_t>::max()
                : pageBytes * remaining;
            // Stream-ordered: the stream's lease, so every leg below is ordered after the range's previous users.
            // On the host: a host-synchronous lease, nothing else is using this range of staging once acquire returns.
            auto staging = std::make_unique<StagingBuffer>(*mPageStagingManager, pageBytes, maxStagingBytes, pageBytes,
                16, streamOrdered ? std::optional<CUstream>{stream} : std::nullopt);
            size_t const batchSize = std::min(remaining, staging->size() / pageBytes);
            MemAddress const base = staging->address();

            // 1. Source pages into staging.
            if (srcRange != nullptr)
            {
                ios.clear();
                for (size_t index = 0; index < batchSize; ++index)
                {
                    auto const [donor, remoteAddr] = srcRange->locate(toSlotId(pageIndices[offset + index].src));
                    ios.push_back(RemoteIo{base + index * pageBytes, donor, remoteAddr});
                }
                runRemoteTransfer(srcRange->client(), /*write=*/false, ios, pageBytes, stream, staging);
            }
            else
            {
                tasks.clear();
                for (size_t index = 0; index < batchSize; ++index)
                {
                    tasks.push_back({base + index * pageBytes,
                        std::get<MemAddress>(
                            srcGroup.slotAddress(toSlotId(pageIndices[offset + index].src)).at(poolIdx))});
                }
                // The stream already waits for the source pages' writers; the copy kernel reads host memory over C2C.
                staging->setStream(stream);
                cuCheck(copyHostToDevice(tasks, static_cast<ssize_t>(pageBytes), stream));
                if (!streamOrdered)
                {
                    cuCheck(cuStreamSynchronize(stream));
                }
            }

            // 2. Staging into the destination pages.
            if (dstRange != nullptr)
            {
                ios.clear();
                for (size_t index = 0; index < batchSize; ++index)
                {
                    auto const [donor, remoteAddr] = dstRange->locate(toSlotId(pageIndices[offset + index].dst));
                    ios.push_back(RemoteIo{base + index * pageBytes, donor, remoteAddr});
                }
                // Stream-ordered, starts when the stream has the source bytes in staging; on the host, they are there.
                runRemoteTransfer(dstRange->client(), /*write=*/true, ios, pageBytes, stream, staging);
            }
            else
            {
                tasks.clear();
                for (size_t index = 0; index < batchSize; ++index)
                {
                    tasks.push_back({std::get<MemAddress>(
                                         dstGroup.slotAddress(toSlotId(pageIndices[offset + index].dst)).at(poolIdx)),
                        base + index * pageBytes});
                }
                // On the host: the READ above has finished, so handing the lease to the stream needs no
                // synchronization. Stream-ordered: the lease is the stream's already, and the copy waits for the READ.
                staging->setStream(stream);
                cuCheck(copyHostToDevice(tasks, static_cast<ssize_t>(pageBytes), stream));
            }
            offset += batchSize;
            remaining -= batchSize;
        }
    }
}

void StorageManager::recordMigration(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId lifeCycle, size_t numPages)
{
    if (!mEnableStats || srcLevel == dstLevel)
    {
        return;
    }
    // Restore is attributed to the receiving hotter level; eviction to the departing level.
    CacheLevel const level = dstLevel < srcLevel ? dstLevel : srcLevel;
    auto& stats = mMovementStats[{level, getPoolGroupIndex(level, lifeCycle)}];
    auto& count = dstLevel < srcLevel ? stats.restoredBlocks : stats.evictedBlocks;
    count += static_cast<int64_t>(numPages);
}

void StorageManager::countDroppedPage(Page const& page) noexcept
{
    // The level counters exist with virtual levels only.
    if (mUsesExplicitRouting)
    {
        ++mDropCounters[toSizeT(page.cacheLevel) * toSizeT(numLifeCycles()) + toSizeT(page.lifeCycle)];
    }
}

void StorageManager::recordDroppedPages(std::vector<SharedPtr<Page>> const& pages, bool belowPriorityThreshold)
{
    if (mUsesExplicitRouting)
    {
        for (auto const& page : pages)
        {
            countDroppedPage(*page);
        }
    }
    if (!mEnableStats || pages.empty())
    {
        return;
    }
    // These batches are already grouped by physical pool (or a single lifecycle).
    auto const level = pages.front()->cacheLevel;
    auto const poolGroup = getPoolGroupIndex(level, pages.front()->lifeCycle);
    TLLM_CHECK_DEBUG(std::all_of(pages.begin(), pages.end(),
        [&](auto const& page)
        { return page->cacheLevel == level && getPoolGroupIndex(level, page->lifeCycle) == poolGroup; }));
    auto& stats = mMovementStats[{level, poolGroup}];
    auto& count = belowPriorityThreshold ? stats.priorityDroppedBlocks : stats.capacityDroppedBlocks;
    count += static_cast<int64_t>(pages.size());
}

void StorageManager::recordDroppedPage(Page const& page, bool belowPriorityThreshold)
{
    countDroppedPage(page);
    if (!mEnableStats)
    {
        return;
    }
    auto& stats = mMovementStats[{page.cacheLevel, getPoolGroupIndex(page.cacheLevel, page.lifeCycle)}];
    auto& count = belowPriorityThreshold ? stats.priorityDroppedBlocks : stats.capacityDroppedBlocks;
    ++count;
}

void StorageManager::copySlotData(LifeCycleId lifeCycle, CacheLevel dstLevel, CacheLevel srcLevel, SlotId dstSlotId,
    SlotId srcSlotId, CUstream stream)
{
    LayerGroupId const batchingLayerGroupId = getMigrationBatchingLayerGroupId(dstLevel, srcLevel, lifeCycle);
    PageIndexPair const pageIndex{slotIdToPageIndexValue(dstSlotId), slotIdToPageIndexValue(srcSlotId)};
    submitMigrationBatch(dstLevel, srcLevel, batchingLayerGroupId, &pageIndex, 1, stream);
    if (dstLevel < srcLevel)
    {
        recordMigration(dstLevel, srcLevel, batchingLayerGroupId, 1);
        if (mUsesExplicitRouting)
        {
            ++mMoveCounters[moveCounterIndex(srcLevel, dstLevel, lifeCycle, MoveCause::kRestore)];
        }
    }
}

CacheTier StorageManager::cacheTier(CacheLevel level) const
{
    return mLevels.at(level).cacheTier;
}

CacheTier StorageManager::poolMedium(CacheLevel level, PoolGroupIndex pgIdx, PoolIndex poolIdx) const
{
    return mLevels.at(level).storage->poolGroup(pgIdx).poolMedium(poolIdx);
}

size_t StorageManager::getNumBytes(CacheLevel level, CacheTier medium) const
{
    return mLevels.at(level).storage->roundedNumBytes(medium);
}

std::optional<CacheTier> StorageManager::sparseBackingMedium() const
{
    return mLevels.at(kHotLevel).storage->secondaryMedium();
}

void StorageManager::releaseSlot(LifeCycleId lc, CacheLevel level, Slot slot)
{
    PoolGroupIndex pg = getPoolGroupIndex(level, lc);
    mLevels.at(level).storage->release(pg, std::move(slot));
}

StorageManager::DiskCopyCounters StorageManager::diskCopyCounters() const noexcept
{
    DiskCopyCounters counters = mDiskCopyCounters;
    counters.retained = mRetainedCopies.size();
    return counters;
}

SlotCount StorageManager::numRetainedCopies(CacheLevel level, std::optional<PoolGroupIndex> pgIdx) const
{
    auto const& counts = mNumRetainedCopies.at(level);
    if (pgIdx.has_value())
    {
        return counts.at(*pgIdx);
    }
    return std::accumulate(counts.begin(), counts.end(), SlotCount{0});
}

SlotCount StorageManager::protectedCopyShare(CacheLevel level, PoolGroupIndex pgIdx) const
{
    float const fraction = mProtectedCopyFractionAt.at(level);
    SlotCount const slots = numSlots(pgIdx, level);
    return fraction >= 1.0F ? slots
                            : static_cast<SlotCount>(static_cast<double>(fraction) * static_cast<double>(slots));
}

void StorageManager::addRetainedCopy(
    Page& page, CacheLevel level, PoolGroupIndex pgIdx, Slot slot, RetainedCopyWrite write)
{
    auto releaseSlotOnThrow = FuncGuard(
        [&]() noexcept
        {
            if (slot.hasValidSlot())
            {
                mLevels.at(level).storage->release(pgIdx, std::move(slot));
            }
        });
    // With several cold levels a page may still retain a copy at another level; keep only the newest.
    if (auto it = mRetainedByPage.find(&page); it != mRetainedByPage.end())
    {
        eraseRetainedCopy(it->second);
        ++mDiskCopyCounters.reclaimed;
    }
    if (consumeInjectedRetainedCopyInsertFailure(RetainedCopyInsertFaultStage::kListAlloc))
    {
        throw std::bad_alloc();
    }
    // Allocate the list node before moving slot so a bad_alloc cannot destroy an unreleased Slot.
    RetainedCopyList node;
    node.emplace_back(RetainedCopy{&page, level, pgIdx, Slot{}, false, std::move(write)});
    node.front().slot = std::move(slot);
    try
    {
        if (consumeInjectedRetainedCopyInsertFailure(RetainedCopyInsertFaultStage::kMapEmplace))
        {
            throw std::bad_alloc();
        }
        mRetainedByPage.emplace(&page, node.begin());
    }
    catch (...)
    {
        // Restore slot to the caller-owned parameter so releaseSlotOnThrow returns it to storage cleanly.
        slot = std::move(node.front().slot);
        throw;
    }
    mRetainedCopies.splice(mRetainedCopies.end(), node);
    releaseSlotOnThrow.cancel();
    ++mNumRetainedCopies.at(level).at(pgIdx);
    ++mDiskCopyCounters.created;
}

bool StorageManager::validateRetainedCopy(Page const& page, CacheLevel level)
{
    auto it = mRetainedByPage.find(&page);
    if (it == mRetainedByPage.end() || it->second->level != level)
    {
        return false;
    }
    auto& copy = *it->second;
    // A copy whose write is still running can stand in for the page: whoever takes the slot back waits on its ready
    // event, as for any slot. Once the write has finished, the copy is usable only if it did not fail. A failure is
    // recorded before the transfer publishes completion, so a finished event means the record is in place.
    bool const finished = copy.slot.readyEvent.isClosed() || copy.slot.readyEvent.queryComplete();
    bool usable = !remoteLevelFailed(copy.level);
    if (finished && usable)
    {
        if (cacheTier(copy.level) == CacheTier::REMOTE)
        {
            if (auto const* remoteWrites = std::get_if<std::shared_ptr<BackgroundRemoteWrites const>>(&copy.write);
                remoteWrites != nullptr && *remoteWrites != nullptr && mRemoteIoPool != nullptr
                && !mRemoteIoPool->allSucceeded(**remoteWrites))
            {
                usable = false;
            }
        }
        copy.write = std::monostate{};
        if (cacheTier(copy.level) == CacheTier::DISK)
        {
            Address const address = slotAddress(copy.level, copy.pgIdx, copy.slot.slotId(), PoolIndex{0});
            if (auto const* disk = std::get_if<DiskAddress>(&address);
                disk && consumeFailedDiskWrite(disk->fd, disk->pos))
            {
                TLLM_LOG_WARNING(
                    "[kvCacheManagerV2] discarding a disk copy whose write failed; the page is written again");
                usable = false;
            }
        }
    }
    if (!usable)
    {
        eraseRetainedCopy(it->second);
        ++mDiskCopyCounters.reclaimed;
    }
    return usable;
}

std::optional<Slot> StorageManager::takeRetainedCopy(Page const& page, CacheLevel level)
{
    auto it = mRetainedByPage.find(&page);
    if (it == mRetainedByPage.end() || it->second->level != level)
    {
        return std::nullopt;
    }
    // Check again even if reserved: the write may have finished, and failed, since. A failed copy's slot goes back to
    // the pool, so the caller's room check still holds.
    if (!validateRetainedCopy(page, level))
    {
        return std::nullopt;
    }
    it = mRetainedByPage.find(&page);
    auto entry = it->second;
    // The eviction now depends on this write, so it must not wait behind other background writes.
    if (promoteIfPending(*entry))
    {
        ++mDiskCopyCounters.reusedPending;
    }
    Slot slot = std::move(entry->slot);
    --mNumRetainedCopies.at(level).at(entry->pgIdx);
    mRetainedByPage.erase(it);
    mRetainedCopies.erase(entry);
    return slot;
}

bool StorageManager::reserveRetainedCopy(Page const& page, CacheLevel level, bool reserve) noexcept
{
    auto it = mRetainedByPage.find(&page);
    if (it == mRetainedByPage.end() || it->second->level != level)
    {
        return false;
    }
    it->second->reserved = reserve;
    return true;
}

bool StorageManager::promoteIfPending(RetainedCopy const& copy) const
{
    if (copy.slot.readyEvent.isClosed() || copy.slot.readyEvent.queryComplete())
    {
        return false;
    }
    if (auto const* diskWrites = std::get_if<std::shared_ptr<BackgroundDiskWrites const>>(&copy.write);
        diskWrites != nullptr && *diskWrites != nullptr)
    {
        promoteBackgroundDiskWrites(**diskWrites);
    }
    else if (auto const* remoteWrites = std::get_if<std::shared_ptr<BackgroundRemoteWrites const>>(&copy.write);
             remoteWrites != nullptr && *remoteWrites != nullptr && mRemoteIoPool != nullptr)
    {
        mRemoteIoPool->promote(**remoteWrites);
    }
    return true;
}

void StorageManager::eraseRetainedCopy(RetainedCopyList::iterator iter)
{
    // Whoever reuses the released cold slot (or the page's host slot, below) waits for a write still in flight, so it
    // must not wait behind other background writes.
    promoteIfPending(*iter);
    // A write-through may still be reading the page's host slot, and its completion is tracked only here. Move it
    // onto the page so whoever later releases the host slot waits for it.
    if (mColdWriteThrough)
    {
        Page& page = *iter->page;
        if (page.cacheLevel != kHotLevel && cacheTier(page.cacheLevel) == CacheTier::HOST_MEM)
        {
            if (auto pending = pendingColdWrite(page); !pending.isClosed())
            {
                std::vector<CachedCudaEvent> events{page.readyEvent, std::move(pending)};
                page.readyEvent = mergeEvents(events);
            }
        }
    }
    mLevels.at(iter->level).storage->release(iter->pgIdx, std::move(iter->slot));
    --mNumRetainedCopies.at(iter->level).at(iter->pgIdx);
    mRetainedByPage.erase(iter->page);
    mRetainedCopies.erase(iter);
}

void StorageManager::releaseRetainedCopies(CacheLevel level, PoolGroupIndex pgIdx, SlotCount count)
{
    for (auto it = mRetainedCopies.begin(); it != mRetainedCopies.end() && count > 0;)
    {
        auto next = std::next(it);
        if (it->level == level && it->pgIdx == pgIdx && !it->reserved)
        {
            eraseRetainedCopy(it);
            ++mDiskCopyCounters.reclaimed;
            --count;
        }
        it = next;
    }
}

void StorageManager::releaseAllRetainedCopies(std::optional<CacheLevel> level)
{
    for (auto it = mRetainedCopies.begin(); it != mRetainedCopies.end();)
    {
        auto next = std::next(it);
        if (!level.has_value() || it->level == *level)
        {
            eraseRetainedCopy(it);
            ++mDiskCopyCounters.reclaimed;
        }
        it = next;
    }
}

void StorageManager::onPageDestroyed(Page& page) noexcept
{
    if (mRetainedByPage.empty())
    {
        return;
    }
    KVCM2_POISON_ON_EXCEPT(
        [this, &page]()
        {
            auto it = mRetainedByPage.find(&page);
            if (it != mRetainedByPage.end())
            {
                eraseRetainedCopy(it->second);
                ++mDiskCopyCounters.dropped;
            }
        });
}

CachedCudaEvent StorageManager::pendingColdWrite(Page const& page) const
{
    auto it = mRetainedByPage.find(&page);
    if (it != mRetainedByPage.end() && promoteIfPending(*it->second))
    {
        return it->second->slot.readyEvent;
    }
    return CachedCudaEvent::makeNull();
}

void StorageManager::writeThroughToCold(CacheLevel hostLevel, std::vector<SharedPtr<Page>> const& pages)
{
    // The cold level this host level's evicted pages fall into: the next level, or with a level table the next
    // level of the same precision, so the early copy is the blob the later eviction would write.
    auto const successor = evictionSuccessor(hostLevel);
    if (!successor.has_value() || cacheTier(hostLevel) != CacheTier::HOST_MEM || !mWriteThroughAt.at(*successor))
    {
        return;
    }
    CacheLevel const coldLevel = *successor;
    CacheTier const coldTier = cacheTier(coldLevel);
    if (coldTier != CacheTier::DISK && coldTier != CacheTier::REMOTE)
    {
        return;
    }
    if (coldTier == CacheTier::REMOTE)
    {
        reapQuiescedRemoteTransfers();
        if (remoteLevelFailed(coldLevel))
        {
            return;
        }
    }
    std::map<LayerGroupId, std::vector<SharedPtr<Page>>> batches;
    for (auto const& page : pages)
    {
        if (page->cacheLevel == hostLevel && hasFinalContent(*page, mTokensPerBlock)
            && mRetainedByPage.find(page.get()) == mRetainedByPage.end())
        {
            batches[getMigrationBatchingLayerGroupId(coldLevel, hostLevel, page->lifeCycle)].push_back(page);
        }
    }
    for (auto& [batchingLayerGroupId, batch] : batches)
    {
        PoolGroupIndex const pgIdx = getPoolGroupIndex(coldLevel, batchingLayerGroupId);
        // A write-through copy only saves a later write, so it never makes room: it takes free cold slots only,
        // stays within the background write budget so it cannot build up a backlog, and stays within the tier's
        // protected copy share, since a copy beyond it would be the first to go when the tier runs short.
        SlotCount const free = poolGroup(coldLevel, pgIdx).numFreeSlots();
        SlotCount const share = protectedCopyShare(coldLevel, pgIdx);
        SlotCount const copies = numRetainedCopies(coldLevel, pgIdx);
        size_t const pageBytes = slotSize(coldLevel, pgIdx).at(PoolIndex{0});
        size_t const budgetBytes
            = coldTier == CacheTier::DISK ? backgroundDiskWriteBudget() : backgroundRemoteWriteBudget();
        size_t const take = std::min({batch.size(), static_cast<size_t>(std::max<SlotCount>(free, 0)),
            static_cast<size_t>(share > copies ? share - copies : SlotCount{0}),
            pageBytes == 0 ? batch.size() : budgetBytes / pageBytes});
        mDiskCopyCounters.writeThroughSkipped += batch.size() - take;
        if (take == 0)
        {
            continue;
        }
        batch.resize(take);
        // Copy without moving. The page's ready event is left alone, so host -> GPU restores don't wait for this
        // write; its completion lives on the retained slot, and releases of the host slot merge it in
        // (pendingColdWrite).
        // The required GPU -> host eviction has already succeeded, so a failure here only costs the early copy:
        // give back the cold slots not yet retained and let these pages be written on their host -> cold eviction.
        std::optional<std::vector<Slot>> slots;
        CachedCudaEvent writeFinishEvent{CachedCudaEvent::makeNull()};
        std::shared_ptr<BackgroundDiskWrites const> diskWrites;
        std::shared_ptr<BackgroundRemoteWrites> remoteWrites;
        size_t added = 0;
        try
        {
            RetainedCopyWrite writeHandle = std::monostate{};
            if (coldTier == CacheTier::DISK)
            {
                BackgroundDiskWriteScope background;
                slots = _batchedMigrate(coldLevel, hostLevel, batch, /*updateSrc=*/false, MigrationRecorder{});
                diskWrites = background.takeWrites();
                writeHandle = diskWrites;
            }
            else
            {
                remoteWrites = std::make_shared<BackgroundRemoteWrites>();
                {
                    BackgroundRemoteWriteScope background(*remoteWrites);
                    slots = _batchedMigrate(coldLevel, hostLevel, batch, /*updateSrc=*/false, MigrationRecorder{});
                }
                writeHandle = std::shared_ptr<BackgroundRemoteWrites const>(remoteWrites);
            }
            TLLM_CHECK(slots.has_value() && slots->size() == take);
            // Preserve the common completion event before moving any Slot into addRetainedCopy so an insertion failure
            // (after std::move empties slots->at(added)) still fences that exact HOST source page.
            for (auto const& s : *slots)
            {
                if (!s.readyEvent.isClosed())
                {
                    writeFinishEvent = s.readyEvent;
                    break;
                }
            }
            for (; added < take; ++added)
            {
                addRetainedCopy(*batch[added], coldLevel, pgIdx, std::move(slots->at(added)), writeHandle);
            }
        }
        catch (std::exception const& e)
        {
            if (coldTier == CacheTier::DISK && diskWrites != nullptr)
            {
                promoteBackgroundDiskWrites(*diskWrites);
            }
            else if (coldTier == CacheTier::REMOTE && remoteWrites != nullptr && mRemoteIoPool != nullptr)
            {
                mRemoteIoPool->promote(*remoteWrites);
            }
            // Fence every host page that did not receive a RetainedCopy entry — independently of whether its cold slot
            // was already moved into and released by addRetainedCopy — so later reuse of its host slot waits for the
            // enqueued copy out of host memory before overwriting it.
            for (size_t idx = added; idx < batch.size(); ++idx)
            {
                CachedCudaEvent const& fenceEvent
                    = (slots.has_value() && idx < slots->size() && !slots->at(idx).readyEvent.isClosed())
                    ? slots->at(idx).readyEvent
                    : writeFinishEvent;
                if (!fenceEvent.isClosed())
                {
                    try
                    {
                        std::vector<CachedCudaEvent> events{batch[idx]->readyEvent, fenceEvent};
                        batch[idx]->readyEvent = mergeEvents(events);
                    }
                    catch (...)
                    {
                        static_cast<void>(cuEventSynchronize(fenceEvent.handle()));
                    }
                }
                if (slots.has_value() && idx < slots->size() && slots->at(idx).hasValidSlot())
                {
                    poolGroup(coldLevel, pgIdx).release(std::move(slots->at(idx)));
                }
            }
            mDiskCopyCounters.writeThroughSkipped += take - added;
            TLLM_LOG_WARNING("[KVCacheManagerV2] %s write-through of %zu pages skipped: %s",
                coldTier == CacheTier::REMOTE ? "Remote" : "Disk", take - added, e.what());
        }
        mDiskCopyCounters.writeThroughPages += added;
    }
}

std::optional<LocalityDomainId> StorageManager::localityDomainOf(CacheLevel level, LifeCycleId lc, SlotId slot) const
{
    return mLevels.at(level).storage->poolGroup(getPoolGroupIndex(level, lc)).localityDomainOf(slot);
}

void StorageManager::initializeColdSlot(LifeCycleId lc, CacheLevel level, Slot& destination)
{
    TLLM_CHECK(level != kHotLevel);
    PoolGroupIndex const hotGroup = getPoolGroupIndex(kHotLevel, lc);
    auto slots = newSlotsForPoolGroup(kHotLevel, hotGroup, 1);
    auto source = std::move(slots.front());
    auto releaseSource = FuncGuard([&]() { releaseSlot(lc, kHotLevel, std::move(source)); });
    TemporaryCudaStream stream({source.readyEvent.handle(), destination.readyEvent.handle()});
    auto finish = FuncGuard(
        [&]()
        {
            auto event = stream.takeFinishEvent();
            source.readyEvent = event;
            destination.readyEvent = event;
        });
    {
        auto scope = stream.enter();
        auto const sizes = slotSize(kHotLevel, hotGroup);
        for (PoolIndex pool{0}; pool < sizes.size(); ++pool)
        {
            auto const address = std::get<MemAddress>(slotAddress(kHotLevel, hotGroup, source.slotId(), pool));
            if (poolMedium(kHotLevel, hotGroup, pool) == CacheTier::HOST_MEM)
            {
                source.readyEvent.synchronize();
                std::fill_n(reinterpret_cast<std::byte*>(address), sizes[pool], std::byte{0});
            }
            else
            {
                cuCheck(cuMemsetD8Async(static_cast<CUdeviceptr>(address), 0, sizes[pool], stream.get()));
            }
        }
        copySlotData(lc, level, kHotLevel, destination.slotId(), source.slotId(), stream.get());
    }
    finish.run();
    destination.readyEvent.synchronize();
}

// ---------------------------------------------------------------------------
// isEvictable
// ---------------------------------------------------------------------------

bool StorageManager::isEvictable(Page const& page, std::optional<CacheLevel> level) const noexcept
{
    PageStatus s = page.status();
    CacheLevel lvl = level.value_or(page.cacheLevel);
    if (s == PageStatus::DROPPABLE && page.isCommitted())
    {
        // A migration batch can outlive checkpoint invalidation. Do not put
        // detached bundle members back in an LRU that would retain their slots.
        auto const& committed = static_cast<CommittedPage const&>(page);
        return committed.block && !committed.block->isOrphan() && committed.block->holdsPage(committed);
    }
    // A held page cannot drop, so it is evictable only with a level later in its chain that still takes pages.
    if (s != PageStatus::HELD || !mHasLiveSuccessor[lvl])
    {
        return false;
    }
    if (mUsesExplicitRouting)
    {
        // Only evictable when every reachable eviction destination on the chain can restore this page.
        auto dest = effectiveEvictionTarget(page, lvl);
        if (!dest.has_value())
        {
            return false;
        }
        for (int hops = 0; dest.has_value() && hops < numCacheLevels().value(); ++hops)
        {
            if (supportsLayerGroup(*dest, page.lifeCycle) && !canRestoreFrom(page, *dest))
            {
                return false;
            }
            dest = defaultEvictionTarget(*dest, page.lifeCycle);
        }
    }
    return true;
}

bool StorageManager::canRestoreFrom(Page const& page, CacheLevel level) const
{
    bool const readOnly = hasFinalContent(page, mTokensPerBlock)
        || (!page.isCommitted() && static_cast<UncommittedPage const&>(page).incoming);
    CacheLevel const lock = readOnly ? restoreLevel(level, page.lifeCycle) : kHotLevel;
    return lock == level || mTransitions.at(level, lock).allowRestore;
}

bool StorageManager::isReadInPlaceLifeCycle(CacheLevel level, LifeCycleId lifeCycle) const
{
    return isReadInPlaceLevel(level) && isReadInPlaceKind(lifeCycle) && supportsLayerGroup(level, lifeCycle);
}

CacheLevel StorageManager::restoreLevel(CacheLevel level, LifeCycleId lifeCycle) const
{
    if (!mUsesExplicitRouting || level == kHotLevel)
    {
        return kHotLevel;
    }
    if (isReadInPlaceLifeCycle(level, lifeCycle))
    {
        return level; // read where it is
    }
    // The restore entries of the row, in order: a read-in-place GPU level (reached by a plain copy from a deeper
    // level of the same format) for a life cycle that is read there, else level 0.
    for (CacheLevel const target : mTransitions.restoreTargets(level))
    {
        if (target == kHotLevel || isReadInPlaceLifeCycle(target, lifeCycle))
        {
            return target;
        }
    }
    return kHotLevel;
}

CacheLevel StorageManager::_inPlaceLockLevel(Page const& page) const
{
    // Only full committed pages and incoming disaggregated pages can be locked at a read-in-place GPU level;
    // partial committed pages and ordinary uncommitted pages always lock at level 0.
    bool const canReadInPlace = hasFinalContent(page, mTokensPerBlock)
        || (!page.isCommitted() && static_cast<UncommittedPage const&>(page).incoming);
    if (page.cacheLevel == kHotLevel || !canReadInPlace)
    {
        return kHotLevel;
    }
    return restoreLevel(page.cacheLevel, page.lifeCycle);
}

std::optional<CacheLevel> StorageManager::effectiveEvictionTarget(Page const& page, CacheLevel level) const
{
    auto dst = page.evictionTarget();
    if (!dst.has_value() || !mTransitions.canEvict(level, *dst) || !supportsLayerGroup(*dst, page.lifeCycle))
    {
        dst = defaultEvictionTarget(level, page.lifeCycle);
    }
    // Partial committed pages need a restore path back to level 0 so later turns can copy and append tokens.
    // Automatically reroute them to the first recoverable alternate eviction target (e.g. host.hi) if the default
    // target cannot restore to level 0.
    if (level == kHotLevel && page.isCommitted() && !hasFinalContent(page, mTokensPerBlock) && dst.has_value()
        && !canRestoreFrom(page, *dst))
    {
        for (CacheLevel const alt : mTransitions.evictionTargets(level))
        {
            if (supportsLayerGroup(alt, page.lifeCycle) && canRestoreFrom(page, alt))
            {
                return alt;
            }
        }
        return std::nullopt;
    }
    return dst;
}

std::optional<CacheLevel> StorageManager::defaultEvictionTarget(CacheLevel level, LifeCycleId lifeCycle) const
{
    if (auto const own = layerGroupEvictionTarget(level, lifeCycle); own.has_value())
    {
        return own;
    }
    for (auto next = evictionSuccessor(level); next.has_value(); next = evictionSuccessor(*next))
    {
        if (supportsLayerGroup(*next, lifeCycle))
        {
            return next;
        }
    }
    return std::nullopt;
}

bool StorageManager::canTransfer(Page const& page, CacheLevel dstLevel, bool lockedByCaller) const
{
    // Only move full committed pages along a declared transfer route into a level that holds this
    // layer group and can restore the page on resume (or read it in place if currently locked).
    bool const canRecover = !mUsesExplicitRouting || dstLevel == kHotLevel || canRestoreFrom(page, dstLevel);
    return page.isCommitted() && static_cast<CommittedPage const&>(page).numTokensInBlock == mTokensPerBlock
        && mTransitions.canTransfer(page.cacheLevel, dstLevel) && supportsLayerGroup(dstLevel, page.lifeCycle)
        && canRecover && (!lockedByCaller || canLockAt(dstLevel, page.lifeCycle));
}

std::vector<LifeCycleId> StorageManager::transferableLayerGroups(CacheLevel dstLevel) const
{
    std::vector<LifeCycleId> layerGroups;
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        if (!mLifeCycles.isSsm(lifeCycle) && supportsLayerGroup(dstLevel, lifeCycle)
            && (!isReadInPlaceLevel(dstLevel) || isReadInPlaceLifeCycle(dstLevel, lifeCycle)))
        {
            layerGroups.push_back(lifeCycle);
        }
    }
    return layerGroups;
}

PageInfo StorageManager::pageInfo(Page const* page, bool lockedByCaller) const
{
    PageInfo info;
    if (page == nullptr || !page->hasValidSlot())
    {
        return info;
    }
    info.level = static_cast<int8_t>(page->cacheLevel.value());
    info.status = static_cast<uint8_t>(page->status());
    info.committed = page->isCommitted();
    info.full = info.committed && static_cast<CommittedPage const*>(page)->numTokensInBlock == mTokensPerBlock;
    info.lockedByCaller = lockedByCaller;
    info.queued = page->scheduledForEviction();
    info.priority = static_cast<uint8_t>(page->priority());
    if (auto const holder = page->holder.lock(); holder)
    {
        if (auto const lock = holder->uniqLock.lock(); lock)
        {
            // One reference per SharedPageLock, plus the one taken here.
            info.numLockers = static_cast<uint16_t>(std::min(std::max(lock.useCount() - 1, 0), 0xFFFF));
        }
    }
    info.slot = static_cast<int32_t>(page->slotId().value());
    size_t bytes = 0;
    for (size_t const size : slotSize(page->cacheLevel, getPoolGroupIndex(page->cacheLevel, page->lifeCycle)))
    {
        bytes += size;
    }
    info.bytes = static_cast<uint32_t>(std::min<size_t>(bytes, 0xFFFFFFFFu));
    info.evictionTarget = page->mEvictionTarget;
    if (page->cacheLevel == kHotLevel)
    {
        info.restoreLevel = static_cast<int8_t>(kHotLevel.value());
    }
    else
    {
        bool const readOnly = hasFinalContent(*page, mTokensPerBlock)
            || (!page->isCommitted() && static_cast<UncommittedPage const*>(page)->incoming);
        CacheLevel const dest = readOnly ? restoreLevel(page->cacheLevel, page->lifeCycle) : kHotLevel;
        bool const legal = dest == page->cacheLevel || mTransitions.at(page->cacheLevel, dest).allowRestore;
        info.restoreLevel = legal ? static_cast<int8_t>(dest.value()) : int8_t{-1};
    }
    return info;
}

bool StorageManager::canSetEvictionTarget(Page const& page, CacheLevel target) const
{
    return page.hasValidSlot() && target >= CacheLevel{0} && target < numCacheLevels()
        && mTransitions.canEvict(page.cacheLevel, target) && supportsLayerGroup(target, page.lifeCycle);
}

bool StorageManager::setEvictionTarget(Page& page, std::optional<CacheLevel> target)
{
    auto const wanted = target.has_value() ? static_cast<int8_t>(target->value()) : int8_t{-1};
    if (page.mEvictionTarget == wanted || (target.has_value() && !canSetEvictionTarget(page, *target)))
    {
        return false;
    }
    page.mEvictionTarget = wanted;
    mHasAlternateEvictionRoutes = mHasAlternateEvictionRoutes || target.has_value();
    if (page.status() == PageStatus::HELD)
    {
        bool const evictable = isEvictable(page);
        if (page.scheduledForEviction() && !evictable)
        {
            excludeFromEviction(page);
        }
        else if (!page.scheduledForEviction() && evictable)
        {
            scheduleForEviction(page);
        }
    }
    return true;
}

void StorageManager::validateEvictionTarget(CacheLevel target, char const* what) const
{
    if (target < CacheLevel{0} || target >= numCacheLevels())
    {
        throw std::out_of_range(std::string(what) + ": no cache level " + std::to_string(target.value()));
    }
    for (CacheLevel src{0}; src < numCacheLevels(); ++src)
    {
        if (mTransitions.canEvict(src, target))
        {
            return;
        }
    }
    throw std::invalid_argument(std::string(what) + ": the transition matrix has no pressure entry into cache level "
        + std::to_string(target.value()) + ", so no page can name it as its pressure target");
}

// ---------------------------------------------------------------------------
// scheduleForEviction / excludeFromEviction
// ---------------------------------------------------------------------------

void StorageManager::scheduleForEviction(Page& page)
{
    // A droppable page on a failed remote level is left unscheduled, so it drops with its last reference.
    if (isEvictable(page) && !(page.status() == PageStatus::DROPPABLE && remoteLevelFailed(page.cacheLevel)))
    {
        mLevels.at(page.cacheLevel).controller.scheduleForEviction(page);
        scheduleRetentionExpiry(page);
    }
}

void StorageManager::updatePriority(Page& page, Priority priority)
{
    TLLM_CHECK_WITH_INFO(
        kPriorityMin <= priority && priority <= kPriorityMax, "Retention priority must be between 0 and 100");
    if (priority == page.mPriority)
    {
        return;
    }
    // Keep ownership across removal: a droppable page may be owned only by its queue.
    auto const keepAlive = page.sharedFromThis();
    bool const queued = page.scheduledForEviction();
    if (queued)
    {
        excludeFromEviction(page);
    }
    auto const oldPriority = page.mPriority;
    page.mPriority = priority;
    if (queued)
    {
        mLevels.at(page.cacheLevel).controller.scheduleForEviction(page);
    }
    if (mEventSink && page.isCommitted())
    {
        auto const& committed = static_cast<CommittedPage const&>(page);
        if (committed.block != nullptr && committed.block->holdsPage(committed))
        {
            mEventSink->addPriorityUpdated(committed.block->key, oldPriority, priority, page.lifeCycle);
        }
    }
}

void StorageManager::cancelRetentionExpiry(Page& page)
{
    if (page.mRetentionExpiry != mRetentionExpiries.end())
    {
        mRetentionExpiries.erase(page.mRetentionExpiry);
        page.mRetentionExpiry = mRetentionExpiries.end();
    }
}

void StorageManager::scheduleRetentionExpiry(Page& page)
{
    if (page.status() == PageStatus::DROPPABLE && page.mRetentionDuration.has_value()
        && page.priority() != kPriorityDefault && page.mRetentionExpiry == mRetentionExpiries.end())
    {
        page.mRetentionExpiry = mRetentionExpiries.emplace(
            std::chrono::steady_clock::now() + *page.mRetentionDuration, page.sharedFromThis());
    }
}

void StorageManager::refreshRetention()
{
    auto const now = std::chrono::steady_clock::now();
    while (!mRetentionExpiries.empty() && mRetentionExpiries.begin()->first <= now)
    {
        auto const page = mRetentionExpiries.begin()->second.lock();
        mRetentionExpiries.erase(mRetentionExpiries.begin());
        if (page)
        {
            page->mRetentionExpiry = mRetentionExpiries.end();
            // A prefetch may hold storage without claiming or extending its retention interval.
            updatePriority(*page, kPriorityDefault);
        }
    }
}

void StorageManager::excludeFromEviction(Page& page)
{
    TLLM_CHECK_DEBUG(page.nodeRef.has_value());
    mLevels.at(page.cacheLevel).controller.remove(*page.nodeRef);
}

[[nodiscard]] auto StorageManager::makeEvictionRollbackGuard(
    TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> const& evicted)
{
    std::vector<WeakPtr<Page>> tracker;
    tracker.reserve(std::accumulate(
        evicted.begin(), evicted.end(), size_t{0}, [](size_t acc, auto const& vec) { return acc + vec.size(); }));
    for (auto const& pages : evicted)
    {
        tracker.insert(tracker.end(), pages.begin(), pages.end());
    }
    return FuncGuard(
        [this, tracker = std::move(tracker)]()
        {
            for (auto iter = tracker.rbegin(); iter != tracker.rend(); ++iter)
            {
                auto page = iter->lock();
                if (page && page->hasValidSlot() && !page->scheduledForEviction() && isEvictable(*page))
                {
                    mLevels.at(page->cacheLevel).controller.scheduleForEviction(*page, /*evictFirst=*/true);
                }
            }
        });
}

// ---------------------------------------------------------------------------
// prepareFreeSlots
// ---------------------------------------------------------------------------

void StorageManager::prepareFreeSlots(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& requirements,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder,
    std::optional<LocalityDomainId> localityDomainId)
{
    refreshRetention();
    size_t retiredFailedClients = 0;
    for (;;)
    {
        if (size_t const failedNow = numFailedRemoteClients(); failedNow > retiredFailedClients)
        {
            dropPagesOfFailedRemoteLevels();
            retiredFailedClients = failedNow;
        }
        else if (mRemoteIoPool != nullptr || !mUnquiescedRemoteTransfers->empty())
        {
            reapQuiescedRemoteTransfers();
        }
        try
        {
            std::optional<LocalityDomainId> spillDomainId = localityDomainId;
            if (localityDomainHint(level) && localityDomainId.has_value())
            {
                // Evict the domain's own pages before taking another domain's slots, so pages land remote only once the
                // domain is full of live pages.
                LocalityDomainId const domain = resolveLocalityDomain(level, localityDomainId);
                auto const& storage = *mLevels.at(level).storage;
                auto const& ctrl = mLevels.at(level).controller;
                TypedVec<PoolGroupIndex, SlotCount> local(requirements.size(), 0);
                bool evictLocal = false;
                bool spill = false;
                for (PoolGroupIndex pgIdx{0}; pgIdx < requirements.size(); ++pgIdx)
                {
                    SlotCount const free = storage.numFreeSlots(pgIdx, domain);
                    local.at(pgIdx) = std::min(requirements.at(pgIdx), free + ctrl.numEvictablePages(pgIdx, domain));
                    evictLocal = evictLocal || local.at(pgIdx) > free;
                    spill = spill || requirements.at(pgIdx) > local.at(pgIdx);
                }
                if (evictLocal)
                {
                    _prepareFreeSlots(level, local, migrationRecorder, dropRecorder, domain);
                }
                if (!spill)
                {
                    return;
                }
                spillDomainId = std::nullopt;
            }
            _prepareFreeSlots(level, requirements, migrationRecorder, dropRecorder, spillDomainId);
            return;
        }
        catch (RemoteMemError const&)
        {
            // An eviction WRITE (or a concurrent background write on a worker thread) failed the level before
            // pointing any page at it, and the rollback guards put the evicted pages back (kept alive through the
            // unwinding by _prepareFreeSlots' keepAlive): retire the level and evict past it, instead of failing
            // whoever needed the room.
            size_t const failedNow = numFailedRemoteClients();
            if (failedNow <= retiredFailedClients)
            {
                throw;
            }
            dropPagesOfFailedRemoteLevels();
            retiredFailedClients = failedNow;
        }
    }
}

std::vector<CacheLevel> StorageManager::takeNewlyFailedRemoteLevels()
{
    std::vector<CacheLevel> levels;
    if (std::none_of(
            mRemoteClients->begin(), mRemoteClients->end(), [](auto const& client) { return client->failed(); }))
    {
        return levels;
    }
    dropPagesOfFailedRemoteLevels();
    for (CacheLevel level{1}; level < numCacheLevels(); ++level)
    {
        if (remoteLevelFailed(level)
            && std::find(mRetiredRemoteLevels.begin(), mRetiredRemoteLevels.end(), level) == mRetiredRemoteLevels.end())
        {
            mRetiredRemoteLevels.push_back(level);
            levels.push_back(level);
        }
    }
    return levels;
}

void StorageManager::_prepareFreeSlots(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& requirements,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder,
    std::optional<LocalityDomainId> localityDomainId)
{
    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>> goals(numCacheLevels());
    for (CacheLevel lvl{0}; lvl < goals.size(); ++lvl)
    {
        goals[lvl].resize(numPoolGroups(lvl), 0);
    }
    for (PoolGroupIndex pgIdx{0}; pgIdx < requirements.size(); ++pgIdx)
    {
        goals.at(level).at(pgIdx) = requirements.at(pgIdx);
    }

    PagesByLifeCycle fallenPages(numLifeCycles());
    std::vector<SharedPtr<Page>> keepAlive;
    PendingEvictions detours;
    _prepareFreeSlots(goals, level, fallenPages, keepAlive, detours, migrationRecorder, dropRecorder, localityDomainId);
    TLLM_CHECK_DEBUG_WITH_INFO(detours.numWaiting == 0, "Pages still wait for their pressure target");
}

std::optional<CacheLevel> StorageManager::_routeEvictedPages(
    CacheLevel level, std::optional<CacheLevel> successor, PagesByLifeCycle& fallenPages, PendingEvictions& detours)
{
    auto const wait = [&](CacheLevel at, LifeCycleId lifeCycle, SharedPtr<Page> page)
    {
        if (detours.waiting.empty())
        {
            detours.waiting
                = TypedVec<CacheLevel, PagesByLifeCycle>(numCacheLevels(), PagesByLifeCycle(numLifeCycles()));
        }
        detours.waiting.at(at).at(lifeCycle).push_back(std::move(page));
        ++detours.numWaiting;
    };
    // What is written on the page, else its layer group's own target: a page evicted from this level that names a
    // pressure entry of this level's row goes there. Nothing else is asked of the page.
    if (successor.has_value())
    {
        for (LifeCycleId lifeCycle{0}; lifeCycle < fallenPages.size(); ++lifeCycle)
        {
            auto& pages = fallenPages.at(lifeCycle);
            for (auto iter = pages.begin(); iter != pages.end();)
            {
                auto const target = effectiveEvictionTarget(**iter, level);
                if ((*iter)->cacheLevel == level && target.has_value() && *target != *successor
                    && mTransitions.canEvict(level, *target))
                {
                    wait(*target, lifeCycle, std::move(*iter));
                    iter = pages.erase(iter);
                }
                else
                {
                    ++iter;
                }
            }
        }
    }
    if (detours.numWaiting == 0)
    {
        return successor;
    }
    // Levels are served in index order: the shallowest of the successor and the levels where pages wait.
    std::optional<CacheLevel> next = successor;
    for (CacheLevel deeper = level + 1; deeper < numCacheLevels(); ++deeper)
    {
        auto const& waiting = detours.waiting.at(deeper);
        if (std::any_of(waiting.begin(), waiting.end(), [](auto const& pages) { return !pages.empty(); }))
        {
            if (!next.has_value() || deeper < *next)
            {
                next = deeper;
            }
            break;
        }
    }
    if (successor.has_value() && *next != *successor)
    {
        // Another level comes first: the pages of this chain wait for their own.
        for (LifeCycleId lifeCycle{0}; lifeCycle < fallenPages.size(); ++lifeCycle)
        {
            auto& pages = fallenPages.at(lifeCycle);
            for (auto& page : pages)
            {
                wait(*successor, lifeCycle, std::move(page));
            }
            pages.clear();
        }
    }
    return next;
}

void StorageManager::_mergePendingEvictions(CacheLevel level, PagesByLifeCycle& fallenPages, PendingEvictions& detours)
{
    auto& waiting = detours.waiting.at(level);
    bool any = false;
    for (LifeCycleId lifeCycle{0}; lifeCycle < waiting.size(); ++lifeCycle)
    {
        auto& pages = waiting.at(lifeCycle);
        if (pages.empty())
        {
            continue;
        }
        any = true;
        detours.numWaiting -= pages.size();
        auto& fallen = fallenPages.at(lifeCycle);
        fallen.insert(fallen.end(), std::make_move_iterator(pages.begin()), std::make_move_iterator(pages.end()));
        pages.clear();
    }
    if (any)
    {
        sortFallenPagesByPriority(fallenPages);
    }
}

void StorageManager::forceEvict(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& minNumPages,
    DropRecorder const& dropRecorder, std::optional<LocalityDomainId> localityDomainId)
{
    // Declared before the rollback guard, so that the pages they hold outlive it on failure.
    PagesByLifeCycle fallen(numLifeCycles());
    std::vector<SharedPtr<Page>> keepAlive;
    PendingEvictions detours;
    auto evicted = mLevels.at(level).controller.evict(minNumPages, localityDomainFilter(level, localityDomainId));
    auto rescheduleEvictedPagesOnFailure = makeEvictionRollbackGuard(evicted);

    if (isLastLiveLevel(level))
    {
        // Last level: all evicted pages must be DROPPABLE (they get dropped, not migrated).
        for (auto const& pages : evicted)
        {
            for (auto const& page : pages)
            {
                TLLM_CHECK_DEBUG_WITH_INFO(page->status() == PageStatus::DROPPABLE, "Corrupted eviction controller");
            }
        }
        // Forced eviction (resize, defragmentation) hands its host drops off like the capacity eviction that follows
        // it in shrinkPoolGroup.
        for (auto const& pages : evicted)
        {
            if (level != kHotLevel && !pages.empty())
            {
                _handOffEvictedPages(pages, level);
            }
        }
        if (dropRecorder)
        {
            for (auto const& pages : evicted)
            {
                if (!pages.empty())
                {
                    dropRecorder(pages, level);
                }
            }
        }
        for (auto const& pages : evicted)
        {
            recordDroppedPages(pages);
        }
        rescheduleEvictedPagesOnFailure.cancel();
        return;
    }

    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>> goals(numCacheLevels());
    for (CacheLevel lvl{0}; lvl < goals.size(); ++lvl)
    {
        goals[lvl].resize(numPoolGroups(lvl), 0);
    }
    CacheLevel nextLvl = *evictionSuccessor(level); // present: `level` has a live successor

    for (PoolGroupIndex pgIdx{0}; pgIdx < evicted.size(); ++pgIdx)
    {
        for (auto& sp : evicted.at(pgIdx))
        {
            LifeCycleId const lifeCycle = sp->lifeCycle;
            fallen.at(lifeCycle).push_back(std::move(sp));
        }
    }
    if (mHasAlternateEvictionRoutes)
    {
        // A page that names its own pressure target takes it; the level served next may then be another one.
        nextLvl = *_routeEvictedPages(level, nextLvl, fallen, detours);
    }
    sortFallenPagesByPriority(fallen);
    _prepareFreeSlots(goals, nextLvl, fallen, keepAlive, detours, MigrationRecorder{}, dropRecorder);
    TLLM_CHECK_DEBUG_WITH_INFO(detours.numWaiting == 0, "Pages still wait for their pressure target");
    rescheduleEvictedPagesOnFailure.cancel();
}

// ---------------------------------------------------------------------------
// _prepareFreeSlots (recursive)
// ---------------------------------------------------------------------------

void StorageManager::_prepareFreeSlots(TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>>& goals,
    CacheLevel lvlId, PagesByLifeCycle& fallenPages, std::vector<SharedPtr<Page>>& keepAlive, PendingEvictions& detours,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder,
    std::optional<LocalityDomainId> localityDomainId)
{
    if (detours.numWaiting != 0)
    {
        // Pages that named this level as their pressure target, or whose chain waited for a shallower level.
        _mergePendingEvictions(lvlId, fallenPages, detours);
    }
    TypedVec<LifeCycleId, std::vector<SharedPtr<Page>>> pagesToDrop(numLifeCycles());
    auto restoreBelowThreshold = FuncGuard(
        [&]()
        {
            for (auto const& pages : pagesToDrop)
            {
                for (auto iter = pages.rbegin(); iter != pages.rend(); ++iter)
                {
                    auto const& page = *iter;
                    if (page->hasValidSlot() && !page->scheduledForEviction() && isEvictable(*page))
                        mLevels.at(page->cacheLevel).controller.scheduleForEviction(*page, /*evictFirst=*/true);
                }
            }
        });
    for (auto& pages : fallenPages)
    {
        for (auto iter = pages.begin(); iter != pages.end();)
        {
            auto const& page = *iter;
            // Dropped instead of offloaded: an unreferenced page below the priority threshold that would leave
            // the device levels here (with the level table off: a level-0 page; this level is never level 0).
            // Level table: also an unreferenced page that no request could take back from this level (the matrix
            // has no return entry from here to where the page is locked: canRestoreFrom). It is dropped, as at a
            // level that ends its chain, instead of being put where it could never be used again.
            bool const belowThreshold = isDeviceLevel(page->cacheLevel) && !isDeviceLevel(lvlId)
                && page->priority() < mColdTierOffloadMinPriority;
            bool const cannotRestore
                = mUsesExplicitRouting && supportsLayerGroup(lvlId, page->lifeCycle) && !canRestoreFrom(*page, lvlId);
            if (page->status() == PageStatus::DROPPABLE && (belowThreshold || cannotRestore))
            {
                pagesToDrop.at(page->lifeCycle).push_back(std::move(*iter));
                iter = pages.erase(iter);
            }
            else
            {
                ++iter;
            }
        }
    }
    if (TLLM_UNLIKELY(gDebug))
    {
        TLLM_CHECK_WITH_INFO(goals.size() == numCacheLevels(), "goals.rows must equal numCacheLevels");
        for (CacheLevel level{0}; level < goals.size(); ++level)
        {
            TLLM_CHECK_DEBUG_WITH_INFO(
                goals[level].size() == numPoolGroups(level), "goals row must match the level's pool groups");
        }
        TLLM_CHECK_DEBUG_WITH_INFO(fallenPages.size() == numLifeCycles(), "fallenPages must be lifecycle-keyed");
        for (LifeCycleId lifeCycle{0}; lifeCycle < fallenPages.size(); ++lifeCycle)
        {
            TLLM_CHECK_DEBUG_WITH_INFO(std::all_of(fallenPages[lifeCycle].begin(), fallenPages[lifeCycle].end(),
                                           [lifeCycle](auto const& page) { return page->lifeCycle == lifeCycle; }),
                "Fallen page stored under the wrong lifecycle");
        }
    }

    TLLM_CHECK_DEBUG_WITH_INFO(std::all_of(fallenPages.begin(), fallenPages.end(),
                                   [lvlId](auto const& pages) {
                                       return std::all_of(pages.begin(), pages.end(),
                                           [lvlId](auto const& p) { return p->cacheLevel < lvlId; });
                                   }),
        "Fallen pages must come from upper cache levels");

    auto& lvl = mLevels.at(lvlId);
    auto& storage = *lvl.storage;
    auto& ctrl = lvl.controller;
    // Pages stop at the last live level: below it are only failed remote levels, which take none. The held pages
    // falling to it are reserved there, as at the last level; nothing recurses into the failed levels.
    bool const isLast = isLastLiveLevel(lvlId);
    // A failed remote level counts as full with nothing to evict: pages fall past it, or drop after the last level.
    bool const isFailed = remoteLevelFailed(lvlId);
    auto const& grouping = poolGroupMapping(lvlId);
    // No domain on a localized tier: free and evict across every domain.
    bool const anyDomain = !localityDomainId.has_value() && localityDomainHint(lvlId);
    LocalityDomainId const domain = anyDomain ? LocalityDomainId{0} : resolveLocalityDomain(lvlId, localityDomainId);
    std::optional<LocalityDomainId> const domainFilter
        = anyDomain ? std::nullopt : localityDomainFilter(lvlId, localityDomainId);
    auto const freeSlots = [&](PoolGroupIndex pgIdx) {
        return anyDomain ? allocatableSlots(lvlId, poolGroup(lvlId, pgIdx), domain)
                         : storage.numFreeSlots(pgIdx, domain);
    };

    auto countPages = [&](PoolGroupIndex pgIdx, PagesByLifeCycle const& pagesByLifeCycle)
    {
        auto const lifeCycles = grouping.lifeCycles(pgIdx);
        return std::accumulate(lifeCycles.begin(), lifeCycles.end(), SlotCount{0},
            [&](SlotCount count, LifeCycleId lifeCycle)
            { return count + slotCountValueFromSize(pagesByLifeCycle.at(lifeCycle).size()); });
    };

    // Keep-disk-copy: a fallen page whose copy is retained at this level takes that slot back, so it needs no free
    // slot here. Reserve those copies, then reclaim other retained copies only for what eviction cannot cover.
    PagesByLifeCycle keptPages(numLifeCycles());
    // Kept pages came out of the caller's fallenPages, which may hold their only references. If this frame fails
    // before accepting them, hand them back so the caller's rollback reschedules them instead of dropping them.
    bool keptPagesAccepted = false;
    auto unreserveKeptPages = FuncGuard(
        [&]()
        {
            for (LifeCycleId lifeCycle{0}; lifeCycle < keptPages.size(); ++lifeCycle)
            {
                for (auto& page : keptPages.at(lifeCycle))
                {
                    reserveRetainedCopy(*page, lvlId, /*reserve=*/false);
                    if (!keptPagesAccepted)
                    {
                        try
                        {
                            fallenPages.at(lifeCycle).push_back(std::move(page));
                        }
                        catch (std::exception const&)
                        {
                            // Out of memory while unwinding: the page is dropped, as it would be without the guard.
                        }
                    }
                }
            }
        });
    if (!isFailed && numRetainedCopies(lvlId) > 0)
    {
        for (LifeCycleId lifeCycle{0}; lifeCycle < fallenPages.size(); ++lifeCycle)
        {
            auto& pages = fallenPages.at(lifeCycle);
            PageQueue remaining;
            while (!pages.empty())
            {
                auto page = std::move(pages.front());
                pages.pop_front();
                if (validateRetainedCopy(*page, lvlId) && reserveRetainedCopy(*page, lvlId, /*reserve=*/true))
                {
                    keptPages.at(lifeCycle).push_back(std::move(page));
                }
                else
                {
                    remaining.push_back(std::move(page));
                }
            }
            pages = std::move(remaining);
        }
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(lvlId); ++pgIdx)
        {
            SlotCount const required = goals.at(lvlId).at(pgIdx) + countPages(pgIdx, fallenPages);
            // Copies beyond the tier's protected share give way first, before any page whose only copy is here.
            if (SlotCount const free = storage.numFreeSlots(pgIdx); required > free)
            {
                SlotCount const copies = numRetainedCopies(lvlId, pgIdx);
                if (SlotCount const share = protectedCopyShare(lvlId, pgIdx); copies > share)
                {
                    releaseRetainedCopies(lvlId, pgIdx, std::min(copies - share, required - free));
                }
            }
            // Within the share: a retained copy belongs to a page that still lives in a hotter level, so it is more
            // recently used than any page whose only copy is here. At the last level, evicting such a page drops it
            // without any I/O, so evict those first (LRU) and reclaim retained copies only for the shortfall. At
            // other levels evicting a page means migrating it down, which costs more than reclaiming a duplicate.
            SlotCount const available
                = storage.numFreeSlots(pgIdx) + (isLast ? ctrl.numEvictablePages(pgIdx) : SlotCount{0});
            if (required > available)
            {
                releaseRetainedCopies(lvlId, pgIdx, required - available);
            }
        }
        if (isLast)
        {
            // Held pages must fit at the last level. A reserved copy of a droppable page only saves that page a
            // write, so when held pages need the room, give the copy up: the page then falls like any other
            // droppable page and is placed only if a slot is left.
            bool movedKeptPages = false;
            for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(lvlId); ++pgIdx)
            {
                SlotCount heldNeed = goals.at(lvlId).at(pgIdx);
                for (LifeCycleId lifeCycle : grouping.lifeCycles(pgIdx))
                {
                    for (auto const& page : fallenPages.at(lifeCycle))
                    {
                        if (page->status() == PageStatus::HELD)
                        {
                            ++heldNeed;
                        }
                    }
                }
                SlotCount room = storage.numFreeSlots(pgIdx) + ctrl.numEvictablePages(pgIdx);
                for (LifeCycleId lifeCycle : grouping.lifeCycles(pgIdx))
                {
                    auto& kept = keptPages.at(lifeCycle);
                    for (auto it = kept.begin(); it != kept.end() && room < heldNeed;)
                    {
                        if ((*it)->status() == PageStatus::HELD)
                        {
                            ++it;
                            continue;
                        }
                        if (auto found = mRetainedByPage.find(it->get()); found != mRetainedByPage.end())
                        {
                            eraseRetainedCopy(found->second);
                            ++mDiskCopyCounters.reclaimed;
                            ++room;
                        }
                        fallenPages.at(lifeCycle).push_back(std::move(*it));
                        it = kept.erase(it);
                        movedKeptPages = true;
                    }
                }
            }
            if (movedKeptPages)
            {
                sortFallenPagesByPriority(fallenPages);
            }
        }
    }

    TypedVec<PoolGroupIndex, SlotCount> numToEvict(numPoolGroups(lvlId), 0);
    PagesByLifeCycle heldPages(numLifeCycles());

    for (PoolGroupIndex pgIdx{0}; pgIdx < numToEvict.size(); ++pgIdx)
    {
        SlotCount const goal = goals.at(lvlId).at(pgIdx);
        SlotCount const fallen = countPages(pgIdx, fallenPages);
        SlotCount const oldFree = isFailed ? 0 : freeSlots(pgIdx);
        SlotCount const evictableCount = isFailed ? 0 : ctrl.numEvictablePages(pgIdx, domainFilter);
        SlotCount const required = goal + fallen;
        SlotCount const shortage = required > oldFree ? required - oldFree : 0;
        numToEvict.at(pgIdx) = std::min(shortage, evictableCount);

        SlotCount fallenHeld = 0;
        if (isLast)
        {
            for (LifeCycleId lifeCycle : grouping.lifeCycles(pgIdx))
            {
                auto& pages = fallenPages.at(lifeCycle);
                auto& held = heldPages.at(lifeCycle);
                PageQueue remaining;
                while (!pages.empty())
                {
                    auto page = std::move(pages.front());
                    pages.pop_front();
                    (page->status() == PageStatus::HELD ? held : remaining).push_back(std::move(page));
                }
                pages = std::move(remaining);
            }
            fallenHeld = countPages(pgIdx, heldPages);

            if (fallenHeld > oldFree + evictableCount)
            {
                throw OutOfPagesError(
                    "Too many held pages falling to last-level cache for group " + std::to_string(pgIdx.value()));
            }
        }

        if (oldFree + evictableCount < fallenHeld + goal)
        {
            throw OutOfPagesError("Impossible to meet free-slot goal " + std::to_string(goal) + " for group "
                + std::to_string(pgIdx.value()));
        }
    }

    auto evicted = ctrl.evict(numToEvict, domainFilter);
    auto rescheduleEvictedPagesOnFailure = makeEvictionRollbackGuard(evicted);
    TypedVec<LifeCycleId, std::vector<SharedPtr<Page>>> acceptedPages(numLifeCycles());

    auto acceptFallenPages = [&](PoolGroupIndex pgIdx, SlotCount count)
    {
        auto const lifeCycles = grouping.lifeCycles(pgIdx);
        auto backPriority = [&](LifeCycleId lifeCycle) -> std::optional<Priority>
        {
            auto const& fallen = fallenPages.at(lifeCycle);
            return fallen.empty() ? std::nullopt : std::optional<Priority>{fallen.back()->priority()};
        };
        while (count > 0)
        {
            auto const bestLifeCycle = std::max_element(lifeCycles.begin(), lifeCycles.end(),
                [&](LifeCycleId lhs, LifeCycleId rhs) { return backPriority(lhs) < backPriority(rhs); });
            TLLM_CHECK_DEBUG(bestLifeCycle != lifeCycles.end() && backPriority(*bestLifeCycle).has_value());
            Priority const bestPriority = *backPriority(*bestLifeCycle);
            for (LifeCycleId lifeCycle : lifeCycles)
            {
                auto& fallen = fallenPages.at(lifeCycle);
                auto matchingBegin = std::lower_bound(fallen.begin(), fallen.end(), bestPriority,
                    [](auto const& page, Priority priority) { return page->priority() < priority; });
                SlotCount const numAccepted
                    = std::min(count, slotCountValueFromSize(std::distance(matchingBegin, fallen.end())));
                matchingBegin = fallen.end() - numAccepted;
                auto& accepted = acceptedPages.at(lifeCycle);
                accepted.insert(
                    accepted.end(), std::make_move_iterator(matchingBegin), std::make_move_iterator(fallen.end()));
                fallen.erase(matchingBegin, fallen.end());
                count -= numAccepted;
                if (count == 0)
                {
                    break;
                }
            }
        }
    };

    if (isLast && lvlId != kHotLevel)
    {
        // Every pool group's drops, and the pages they prune, are handed off before any group is cleared: clearing a
        // full-attention page prunes its subtree, which unlinks pages popped into a later group.
        std::vector<SharedPtr<Page>> dropped;
        for (auto const& ev : evicted)
        {
            dropped.insert(dropped.end(), ev.begin(), ev.end());
        }
        if (!dropped.empty())
        {
            _handOffEvictedPages(dropped, lvlId);
        }
    }

    for (PoolGroupIndex pgIdx{0}; pgIdx < evicted.size(); ++pgIdx)
    {
        auto& ev = evicted.at(pgIdx);
        SlotCount const oldFree = isFailed ? 0 : freeSlots(pgIdx);
        SlotCount const numEvicted = slotCountValueFromSize(ev.size());
        SlotCount freeAfterEviction{};

        if (isLast)
        {
            TLLM_CHECK_DEBUG_WITH_INFO(
                std::all_of(ev.begin(), ev.end(), [](auto const& p) { return p->status() == PageStatus::DROPPABLE; }),
                "Evicted page at last level must be DROPPABLE");
            if (dropRecorder && !ev.empty())
            {
                dropRecorder(ev, lvlId);
            }
            recordDroppedPages(ev);
            ev.clear();

            freeAfterEviction = isFailed ? 0 : freeSlots(pgIdx);
            TLLM_CHECK_DEBUG(freeAfterEviction >= numEvicted + oldFree);
            TLLM_CHECK_DEBUG_WITH_INFO(
                countPages(pgIdx, heldPages) <= freeAfterEviction, "held_pages count exceeds new free slot count");
        }
        else
        {
            freeAfterEviction = oldFree + numEvicted;
        }

        SlotCount const goal = goals.at(lvlId).at(pgIdx);
        SlotCount const availableAfterGoal = freeAfterEviction > goal ? freeAfterEviction - goal : 0;
        SlotCount const numHeld = isLast ? countPages(pgIdx, heldPages) : SlotCount{0};
        TLLM_CHECK_DEBUG(numHeld <= availableAfterGoal);
        SlotCount const numAccepted = std::min(availableAfterGoal - numHeld, countPages(pgIdx, fallenPages));
        acceptFallenPages(pgIdx, numAccepted);

        if (isLast)
        {
            for (LifeCycleId lifeCycle : grouping.lifeCycles(pgIdx))
            {
                auto& accepted = acceptedPages.at(lifeCycle);
                auto& held = heldPages.at(lifeCycle);
                accepted.insert(
                    accepted.end(), std::make_move_iterator(held.begin()), std::make_move_iterator(held.end()));
                held.clear();
                auto& rejected = fallenPages.at(lifeCycle);
                // Host pages the level below could not take are destroyed with `rejected`. Hand them off here, in the
                // eviction, with the rest.
                std::map<CacheLevel, std::vector<SharedPtr<Page>>> rejectedHostPages;
                for (auto const& page : rejected)
                {
                    if (page->cacheLevel != kHotLevel && cacheTier(page->cacheLevel) == CacheTier::HOST_MEM)
                    {
                        rejectedHostPages[page->cacheLevel].push_back(page);
                    }
                }
                for (auto const& [fromLevel, pages] : rejectedHostPages)
                {
                    _handOffEvictedPages(pages, fromLevel);
                }
                if (dropRecorder && !rejected.empty() && !isEvictionChainTail(lvlId))
                {
                    // Above failed trailing levels these droppable pages would have been migrated down: count them
                    // as dropped from the level they leave. At the last level, rejected pages are cleared below
                    // without a drop record.
                    std::map<CacheLevel, std::vector<SharedPtr<Page>>> byLevel;
                    for (auto const& page : rejected)
                    {
                        byLevel[page->cacheLevel].push_back(page);
                    }
                    for (auto const& [fromLevel, pages] : byLevel)
                    {
                        dropRecorder(pages, fromLevel);
                    }
                }
                for (auto const& page : rejected)
                {
                    recordDroppedPage(*page);
                }
                rejected.clear();
            }
        }
        else
        {
            // Pages evicted from this level fall before rejected incoming pages so that the latter are accepted first.
            for (auto iter = ev.rbegin(); iter != ev.rend(); ++iter)
            {
                LifeCycleId const lifeCycle = (*iter)->lifeCycle;
                fallenPages.at(lifeCycle).push_front(std::move(*iter));
            }
            ev.clear();
        }
    }

    // The accepted pages live only in this frame from here on (the eviction lists let go of them): if a migration
    // below or here throws, they would die before the rollback guards of this frame and the ones above run.
    for (auto const& pages : acceptedPages)
    {
        keepAlive.insert(keepAlive.end(), pages.begin(), pages.end());
    }
    // The next level of this level's eviction chain (present when this is not the last live level). Every page
    // still falling is a level-0 page, which any level can take, or is already in that level's precision.
    std::optional<CacheLevel> nextLvl = isLast ? std::nullopt : evictionSuccessor(lvlId);
    if (mHasAlternateEvictionRoutes)
    {
        // A page evicted here that names its own pressure target takes it; and a level where such pages wait is
        // served even when this chain ends here.
        nextLvl = _routeEvictedPages(lvlId, nextLvl, fallenPages, detours);
    }
    if (nextLvl.has_value())
    {
        sortFallenPagesByPriority(fallenPages);
        _prepareFreeSlots(
            goals, *nextLvl, fallenPages, keepAlive, detours, migrationRecorder, dropRecorder, localityDomainId);
    }

    TLLM_CHECK_DEBUG_WITH_INFO(
        std::all_of(fallenPages.begin(), fallenPages.end(), [](auto const& fp) { return fp.empty(); }),
        "All fallen pages must be consumed after level loop");

    for (LifeCycleId lifeCycle{0}; lifeCycle < keptPages.size(); ++lifeCycle)
    {
        auto& accepted = acceptedPages.at(lifeCycle);
        accepted.insert(accepted.end(), keptPages.at(lifeCycle).begin(), keptPages.at(lifeCycle).end());
    }
    keptPagesAccepted = true;

    for (PoolGroupIndex pgIdx{0}; pgIdx < grouping.numPoolGroups(); ++pgIdx)
    {
        std::map<MigrationBatchKey, std::vector<SharedPtr<Page>>> migrationBatches;
        for (LifeCycleId lifeCycle : grouping.lifeCycles(pgIdx))
        {
            auto& pages = acceptedPages.at(lifeCycle);
            for (auto& page : pages)
            {
                TLLM_CHECK_DEBUG(page->lifeCycle == lifeCycle);
                LayerGroupId const batchingLayerGroupId
                    = getMigrationBatchingLayerGroupId(lvlId, page->cacheLevel, lifeCycle);
                migrationBatches[{page->cacheLevel, batchingLayerGroupId}].push_back(std::move(page));
            }
            pages.clear();
        }
        for (auto& [batchKey, pages] : migrationBatches)
        {
            CacheLevel const srcLevel = batchKey.first;
            // A page that passed a level of its chain that did not take it moves along a pair that is not a pressure
            // entry of the matrix: booked as such (its bytes are converted once, as along the chain).
            MoveCause const cause
                = mTransitions.canEvict(srcLevel, lvlId) ? MoveCause::kEvict : MoveCause::kFallThrough;
            _batchedMigrate(lvlId, srcLevel, pages, /*updateSrc=*/true, migrationRecorder, /*defrag=*/false,
                localityDomainId, cause);
            // Pages that just left the device levels (with the level table off: level 0) for this level.
            bool const leftDevice = isDeviceLevel(srcLevel) && !isDeviceLevel(lvlId);
            if (mColdWriteThrough && leftDevice)
            {
                writeThroughToCold(lvlId, pages);
            }
            for (auto const& page : pages)
            {
                if (leftDevice && page->status() == PageStatus::DROPPABLE)
                {
                    // Offloading an unreferenced page ends its released retention interval.
                    page->claimRetention(std::nullopt, std::nullopt);
                }
                scheduleForEviction(*page);
            }
        }
    }
    rescheduleEvictedPagesOnFailure.cancel();
    if (!mUsesExplicitRouting)
    {
        if (dropRecorder)
            for (auto const& pages : pagesToDrop)
                if (!pages.empty())
                    dropRecorder(pages, kHotLevel);
        for (auto const& pages : pagesToDrop)
        {
            recordDroppedPages(pages, true);
        }
    }
    else
    {
        // With a level table these pages can come from either device level; record each level's pages apart.
        for (auto const& pages : pagesToDrop)
        {
            // ... and the pages below the priority threshold apart from the ones that had no way back.
            std::map<std::pair<CacheLevel, bool>, std::vector<SharedPtr<Page>>> byLevel;
            for (auto const& page : pages)
            {
                bool const belowThreshold = isDeviceLevel(page->cacheLevel) && !isDeviceLevel(lvlId)
                    && page->priority() < mColdTierOffloadMinPriority;
                byLevel[{page->cacheLevel, belowThreshold}].push_back(page);
            }
            for (auto const& [key, levelPages] : byLevel)
            {
                if (dropRecorder)
                {
                    dropRecorder(levelPages, key.first);
                }
                recordDroppedPages(levelPages, key.second);
            }
        }
    }
    restoreBelowThreshold.cancel();
}

// ---------------------------------------------------------------------------
// _batchedMigrate
// ---------------------------------------------------------------------------

LayerGroupId StorageManager::getMigrationBatchingLayerGroupId(
    CacheLevel dstLevel, CacheLevel srcLevel, LifeCycleId lifeCycle) const
{
    bool const srcIsHot = srcLevel == kHotLevel;
    bool const dstIsHot = dstLevel == kHotLevel;
    if (!srcIsHot && !dstIsHot && cacheFormat(srcLevel) != cacheFormat(dstLevel))
    {
        // Different cold formats can group lifecycles differently; batch cross-format edges by actual lifecycle.
        return lifeCycle;
    }
    if (srcIsHot != dstIsHot)
    {
        return formatLayout(srcIsHot ? dstLevel : srcLevel).batchingLayerGroupIds.at(lifeCycle);
    }

    auto const& srcGrouping = poolGroupMapping(srcLevel);
    auto const lifeCycles = srcGrouping.lifeCycles(srcGrouping.poolGroup(lifeCycle));
    TLLM_CHECK_DEBUG(lifeCycles.size() > 0);
    LayerGroupId const batchingLayerGroupId = lifeCycles[0];
    TLLM_CHECK_DEBUG(getPoolGroupIndex(dstLevel, batchingLayerGroupId) == getPoolGroupIndex(dstLevel, lifeCycle));
    return batchingLayerGroupId;
}

std::optional<std::vector<Slot>> StorageManager::_batchedMigrate(CacheLevel dstLevel, CacheLevel srcLevel,
    std::vector<SharedPtr<Page>> const& srcPages, bool updateSrc, MigrationRecorder const& migrationRecorder,
    bool defrag, std::optional<LocalityDomainId> dstLocalityDomainId, MoveCause cause)
{
    TLLM_CHECK_DEBUG(defrag || dstLevel != srcLevel);
    if (srcPages.empty())
    {
        if (migrationRecorder && !defrag)
        {
            migrationRecorder(srcPages, {}, srcLevel, dstLevel);
        }
        return updateSrc ? std::nullopt : std::optional<std::vector<Slot>>{std::in_place};
    }

    if (updateSrc && !defrag
        && std::any_of(
            srcPages.begin(), srcPages.end(), [](auto const& page) { return page->status() == PageStatus::LOCKED; }))
        throw LogicError("Cannot migrate a locked page between storage levels");

    SlotCount const numSlots = slotCountValueFromSize(srcPages.size());
    LifeCycleId const firstLifeCycle = srcPages.front()->lifeCycle;
    LayerGroupId const batchingLayerGroupId = getMigrationBatchingLayerGroupId(dstLevel, srcLevel, firstLifeCycle);
    PoolGroupIndex const srcPgIdx = getPoolGroupIndex(srcLevel, batchingLayerGroupId);
    PoolGroupIndex const dstPgIdx = getPoolGroupIndex(dstLevel, batchingLayerGroupId);
    TLLM_CHECK_DEBUG(std::all_of(srcPages.begin(), srcPages.end(),
        [this, srcLevel, dstLevel, srcPgIdx, dstPgIdx, batchingLayerGroupId](auto const& page)
        {
            return getPoolGroupIndex(srcLevel, page->lifeCycle) == srcPgIdx
                && getPoolGroupIndex(dstLevel, page->lifeCycle) == dstPgIdx
                && getMigrationBatchingLayerGroupId(dstLevel, srcLevel, page->lifeCycle) == batchingLayerGroupId;
        }));
    auto& srcPoolGroup = poolGroup(srcLevel, srcPgIdx);
    auto& dstPoolGroup = poolGroup(dstLevel, dstPgIdx);
    LocalityDomainId const dstDomain = resolveLocalityDomain(dstLevel, dstLocalityDomainId);

    // Keep-disk-copy: pages with a retained copy at dstLevel take that slot back and are not copied.
    std::vector<Slot> dstSlots(srcPages.size());
    std::vector<char> reusedCopy(srcPages.size(), 0);
    SlotCount numNewSlots = numSlots;
    bool const hasHeldPages = updateSrc
        && std::any_of(
            srcPages.begin(), srcPages.end(), [](auto const& page) { return page->status() == PageStatus::HELD; });
    bool const requireRemoteWriteConfirm = hasHeldPages && cacheTier(dstLevel) == CacheTier::REMOTE;
    CachedCudaEvent copyFinishEvent{CachedCudaEvent::makeNull()};
    try
    {
        if (updateSrc && !defrag && !mRetainedByPage.empty())
        {
            // HELD pages cannot be dropped: before taking any pending remote write-through copy for a HELD page,
            // promote and confirm on host that every write leg succeeded so the original local copy is never released
            // on a failed transfer.
            std::unordered_set<Page const*> confirmedPendingHeld;
            if (requireRemoteWriteConfirm && mRemoteIoPool != nullptr)
            {
                for (auto const& page : srcPages)
                {
                    if (page->status() != PageStatus::HELD)
                    {
                        continue;
                    }
                    auto it = mRetainedByPage.find(page.get());
                    if (it == mRetainedByPage.end() || it->second->level != dstLevel)
                    {
                        continue;
                    }
                    auto& copy = *it->second;
                    auto const* remoteWritesPtr
                        = std::get_if<std::shared_ptr<BackgroundRemoteWrites const>>(&copy.write);
                    if (remoteWritesPtr == nullptr || *remoteWritesPtr == nullptr)
                    {
                        continue;
                    }
                    bool const wasPending = !(copy.slot.readyEvent.isClosed() || copy.slot.readyEvent.queryComplete());
                    auto const remoteWrites = *remoteWritesPtr;
                    mRemoteIoPool->promote(*remoteWrites);
                    auto const result = mRemoteIoPool->waitForAll(remoteWrites->tickets);
                    reapQuiescedRemoteTransfers();
                    if (!result.succeeded || remoteLevelFailed(dstLevel))
                    {
                        eraseRetainedCopy(it->second);
                        ++mDiskCopyCounters.reclaimed;
                        cuCheck(result.cudaStatus);
                        if (auto* const dstRemote = remoteLevel(dstLevel))
                        {
                            dstRemote->remoteRange(dstPgIdx, PoolIndex{0}).client().checkUsable();
                        }
                        throw RemoteMemError("KVCM2 remote level: promoted background remote write failed");
                    }
                    copy.write = std::monostate{};
                    if (wasPending)
                    {
                        confirmedPendingHeld.insert(page.get());
                    }
                }
            }
            // Check for room before taking any copy: a failure after taking them would have to put them back.
            SlotCount numUsable = 0;
            for (auto const& page : srcPages)
            {
                auto it = mRetainedByPage.find(page.get());
                if (it != mRetainedByPage.end() && it->second->level == dstLevel
                    && (it->second->reserved || validateRetainedCopy(*page, dstLevel)))
                {
                    ++numUsable;
                }
            }
            if (allocatableSlots(dstLevel, dstPoolGroup, dstDomain) < numSlots - numUsable)
            {
                throw OutOfPagesError("Not enough free slots for migration");
            }
            for (std::size_t i = 0; i < srcPages.size(); ++i)
            {
                uint64_t const beforeReusedPending = mDiskCopyCounters.reusedPending;
                if (auto kept = takeRetainedCopy(*srcPages.at(i), dstLevel))
                {
                    if (confirmedPendingHeld.count(srcPages.at(i).get()) != 0
                        && mDiskCopyCounters.reusedPending == beforeReusedPending)
                    {
                        ++mDiskCopyCounters.reusedPending;
                    }
                    dstSlots.at(i) = std::move(*kept);
                    reusedCopy.at(i) = 1;
                    --numNewSlots;
                }
            }
        }
        if (allocatableSlots(dstLevel, dstPoolGroup, dstDomain) < numNewSlots)
        {
            throw OutOfPagesError("Not enough free slots for migration");
        }
        auto freshSlots = allocatePreferring(dstLevel, dstPoolGroup, numNewSlots, dstDomain);
        // A15: allocated slot count must match the request.
        TLLM_CHECK_DEBUG_WITH_INFO(slotCountValueFromSize(freshSlots.size()) == numNewSlots, "dst_slots size mismatch");
        std::size_t nextFresh = 0;
        for (std::size_t i = 0; i < srcPages.size(); ++i)
        {
            if (!reusedCopy.at(i))
            {
                dstSlots.at(i) = std::move(freshSlots.at(nextFresh++));
            }
        }
        bool const retainSrcCopy = updateSrc && !defrag && dstLevel < srcLevel
            && (cacheTier(srcLevel) == CacheTier::DISK || cacheTier(srcLevel) == CacheTier::REMOTE)
            && mKeepCopyAfterRestoreAt.at(srcLevel);
        thread_local std::vector<PageIndexPair> pageIndices;
        pageIndices.clear();
        pageIndices.reserve(srcPages.size());
        for (std::size_t i = 0; i < srcPages.size(); ++i)
        {
            TLLM_CHECK_DEBUG(defrag || !srcPages.at(i)->scheduledForEviction());
            if (reusedCopy.at(i))
            {
                continue;
            }
            pageIndices.push_back(PageIndexPair{
                slotIdToPageIndexValue(dstSlots.at(i).slotId()), slotIdToPageIndexValue(srcPages.at(i)->slotId())});
        }

        std::vector<CUevent> priorEvents;
        priorEvents.reserve(2 * srcPages.size());
        for (std::size_t i = 0; i < srcPages.size(); ++i)
        {
            priorEvents.push_back(srcPages.at(i)->readyEvent.handle());
            priorEvents.push_back(dstSlots.at(i).readyEvent.handle());
        }

        TemporaryCudaStream tempStream(std::move(priorEvents));
        auto updateReadyEvents = FuncGuard(
            [&]()
            {
                auto const finishEvent = tempStream.takeFinishEvent();
                copyFinishEvent = finishEvent;
                for (std::size_t i = 0; i < srcPages.size(); ++i)
                {
                    dstSlots.at(i).readyEvent = finishEvent;
                    // A copy that leaves the page in place (write-through) must not hold up the page; its completion
                    // lives on the destination slot.
                    if (updateSrc)
                    {
                        srcPages.at(i)->readyEvent = finishEvent;
                    }
                }
            });
        {
            auto scope = tempStream.enter();
            CUstream const stream = tempStream.get();
            if (!pageIndices.empty())
            {
                submitMigrationBatch(dstLevel, srcLevel, batchingLayerGroupId, pageIndices.data(), pageIndices.size(),
                    stream, requireRemoteWriteConfirm);
            }
        }
        updateReadyEvents.run();

        trimRetainedPageIndices(pageIndices);
        if (migrationRecorder && !defrag)
        {
            migrationRecorder(srcPages, dstSlots, srcLevel, dstLevel);
        }
        std::set<std::pair<std::string, int>> emittedCacheLevelUpdates;
        bool const emitCacheLevelUpdates
            = updateSrc && !defrag && srcLevel != dstLevel && static_cast<bool>(mEventSink);
        bool const changesFormat = cacheFormat(srcLevel) != cacheFormat(dstLevel);
        // Source slot event merged with a pending write-through, per (source event, pending write).
        std::vector<std::pair<std::pair<CUevent, CUevent>, CachedCudaEvent>> mergedPendingWrites;
        for (std::size_t i = 0; i < srcPages.size(); ++i)
        {
            if (updateSrc)
            {
                bool wasScheduled = srcPages.at(i)->scheduledForEviction();
                if (wasScheduled)
                    excludeFromEviction(*srcPages.at(i));
                // Level table: a retained disk copy holds the page in the format of its disk level. Once the
                // page lives in a level of another format it can never take that copy back, so release it here.
                if (mUsesExplicitRouting && !defrag && dstLevel != kHotLevel && !mRetainedByPage.empty())
                {
                    if (auto kept = mRetainedByPage.find(srcPages.at(i).get());
                        kept != mRetainedByPage.end() && cacheFormat(kept->second->level) != cacheFormat(dstLevel))
                    {
                        eraseRetainedCopy(kept->second);
                        ++mDiskCopyCounters.reclaimed;
                    }
                }
                // A write-through may still be reading the source host slot, so whoever reuses that slot must wait
                // for it too. Merge before exchangeSlot, so nothing that can throw runs between the exchange and the
                // level update. The pages of a batch share one finish event, so this merges once per pending write.
                std::optional<CachedCudaEvent> srcSlotReady;
                if (mColdWriteThrough && cacheTier(srcLevel) == CacheTier::HOST_MEM)
                {
                    if (auto pending = pendingColdWrite(*srcPages.at(i)); !pending.isClosed())
                    {
                        auto const key = std::make_pair(srcPages.at(i)->readyEvent.handle(), pending.handle());
                        auto merged = std::find_if(mergedPendingWrites.begin(), mergedPendingWrites.end(),
                            [&key](auto const& entry) { return entry.first == key; });
                        if (merged == mergedPendingWrites.end())
                        {
                            std::vector<CachedCudaEvent> events{srcPages.at(i)->readyEvent, std::move(pending)};
                            merged = mergedPendingWrites.emplace(mergedPendingWrites.end(), key, mergeEvents(events));
                        }
                        srcSlotReady = merged->second;
                    }
                }
                // Replace the page's source slot with its destination. The source slot is released, or kept as a
                // retained disk copy.
                Slot srcSlot = srcPages.at(i)->exchangeSlot(std::move(dstSlots.at(i)));
                srcPages.at(i)->cacheLevel = dstLevel;
                if (changesFormat)
                {
                    // The page's own pressure target names a chain of the format it had.
                    srcPages.at(i)->mEvictionTarget = -1;
                }
                if (srcSlotReady.has_value())
                {
                    srcSlot.readyEvent = std::move(*srcSlotReady);
                }
                if (retainSrcCopy && hasFinalContent(*srcPages.at(i), mTokensPerBlock))
                {
                    // The page's bytes are final, so the disk data stays valid while the page lives above.
                    addRetainedCopy(*srcPages.at(i), srcLevel, srcPgIdx, std::move(srcSlot));
                }
                else
                {
                    srcPoolGroup.release(std::move(srcSlot));
                }
                if (emitCacheLevelUpdates && srcPages.at(i)->isCommitted())
                {
                    auto const& page = static_cast<CommittedPage const&>(*srcPages.at(i));
                    Block const* block = page.block;
                    std::string const blockKey = block
                        ? std::string(reinterpret_cast<char const*>(block->key.data()), block->key.size())
                        : std::string{};
                    if (block && !block->isOrphan()
                        && emittedCacheLevelUpdates.insert({blockKey, page.lifeCycle.value()}).second)
                    {
                        mEventSink->addCacheLevelUpdated(block->key, srcLevel, dstLevel, page.lifeCycle);
                    }
                }
                if (wasScheduled)
                    scheduleForEviction(*srcPages.at(i));
            }
        }
        if (updateSrc && !defrag)
        {
            recordMigration(dstLevel, srcLevel, batchingLayerGroupId, srcPages.size());
            // Virtual levels: what changed level and why, by the page's own life cycle.
            if (mUsesExplicitRouting)
            {
                for (auto const& page : srcPages)
                {
                    ++mMoveCounters[moveCounterIndex(srcLevel, dstLevel, page->lifeCycle, cause)];
                }
            }
        }
        mDiskCopyCounters.reused += static_cast<uint64_t>(numSlots - numNewSlots);
        return updateSrc ? std::nullopt : std::optional<std::vector<Slot>>{std::move(dstSlots)};
    }
    catch (...)
    {
        // When an in-place copy (write-through, updateSrc=false) fails after enqueuing reads of source host pages on
        // tempStream, no RetainedCopy entry will be created to carry pendingColdWrite; fence every source page so
        // later reuse of its slot waits for the already-enqueued stream copy to finish.
        if (!updateSrc && !copyFinishEvent.isClosed())
        {
            std::vector<std::pair<CUevent, CachedCudaEvent>> mergedBySrcEvent;
            for (auto const& page : srcPages)
            {
                try
                {
                    CUevent const srcEv = page->readyEvent.handle();
                    auto it = std::find_if(mergedBySrcEvent.begin(), mergedBySrcEvent.end(),
                        [srcEv](auto const& entry) { return entry.first == srcEv; });
                    if (it == mergedBySrcEvent.end())
                    {
                        std::vector<CachedCudaEvent> events{page->readyEvent, copyFinishEvent};
                        it = mergedBySrcEvent.emplace(mergedBySrcEvent.end(), srcEv, mergeEvents(events));
                    }
                    page->readyEvent = it->second;
                }
                catch (...)
                {
                    static_cast<void>(cuEventSynchronize(copyFinishEvent.handle()));
                }
            }
        }
        for (auto& s : dstSlots)
        {
            // exchangeSlot transfers successful destinations into pages. An
            // event-sink or later migration failure must release only leftovers.
            if (s.hasValidSlot())
            {
                dstPoolGroup.release(std::move(s));
            }
        }
        throw;
    }
}

// ---------------------------------------------------------------------------
// batchedMigrate
// ---------------------------------------------------------------------------

void StorageManager::batchedMigrate(CacheLevel dstLevel, std::vector<SharedPtr<Page>> const& pages,
    MigrationRecorder const& migrationRecorder, std::optional<LocalityDomainId> dstLocalityDomainId, MoveCause cause)
{
    std::map<MigrationBatchKey, std::vector<SharedPtr<Page>>> groups;
    uint64_t const visit = nextVisitStamp();
    for (auto const& page : pages)
    {
        if (page->cacheLevel == dstLevel || page->visitStamp == visit)
        {
            continue;
        }
        page->visitStamp = visit;
        CacheLevel const srcLevel = page->cacheLevel;
        // Refused here, while nothing has moved yet: a batch with one page that cannot be converted moves none.
        groups[{srcLevel, getMigrationBatchingLayerGroupId(dstLevel, srcLevel, page->lifeCycle)}].push_back(page);
    }
    for (auto& [key, group] : groups)
    {
        _batchedMigrate(dstLevel, key.first, group, /*updateSrc=*/true, migrationRecorder, /*defrag=*/false,
            dstLocalityDomainId, cause);
    }
}

size_t StorageManager::transferPages(CacheLevel dstLevel, std::vector<TransferItem>& items,
    bool allowDestinationEviction, MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    TLLM_CHECK(dstLevel >= CacheLevel{0} && dstLevel < numCacheLevels());
    std::vector<SharedPtr<Page>> planned;
    // Which items fit: in the order given, against the room the destination has (with eviction: what it can free
    // too). A page that an earlier accepted item already brings takes no second slot.
    auto const plan = [&](bool withEviction)
    {
        planned.clear();
        uint64_t const visit = nextVisitStamp();
        TypedVec<PoolGroupIndex, SlotCount> room(numPoolGroups(dstLevel), 0);
        for (PoolGroupIndex pgIdx{0}; pgIdx < room.size(); ++pgIdx)
        {
            if (!supportsPoolGroup(dstLevel, pgIdx))
            {
                continue;
            }
            auto const stats = getStatistics(dstLevel, pgIdx);
            room[pgIdx] = withEviction ? stats.available() : stats.free;
        }
        TypedVec<PoolGroupIndex, SlotCount> need(room.size(), 0);
        std::vector<Page*> fresh;
        for (auto& item : items)
        {
            item.moved = false;
            std::fill(need.begin(), need.end(), SlotCount{0});
            fresh.clear();
            bool fits = true;
            for (auto const& page : item.pages)
            {
                if (page->cacheLevel == dstLevel || page->visitStamp == visit
                    || std::find(fresh.begin(), fresh.end(), page.get()) != fresh.end())
                {
                    continue;
                }
                fresh.push_back(page.get());
                PoolGroupIndex const pgIdx = getPoolGroupIndex(dstLevel, page->lifeCycle);
                fits = fits && ++need[pgIdx] <= room[pgIdx];
            }
            if (!fits)
            {
                continue;
            }
            for (auto const& page : item.pages)
            {
                if (page->cacheLevel != dstLevel && page->visitStamp != visit)
                {
                    page->visitStamp = visit;
                    --room[getPoolGroupIndex(dstLevel, page->lifeCycle)];
                    planned.push_back(page);
                }
            }
            item.moved = true;
        }
    };
    auto const run = [&](bool withEviction) -> size_t
    {
        plan(withEviction);
        if (planned.empty())
        {
            return 0;
        }
        // The pages leave the eviction queues for the length of the move: making room at the destination evicts
        // down its chain, which must not pick them up, and a migration takes pages that are in no queue. They go
        // back into the queue of the level they are at afterwards, moved or not.
        auto reschedule = FuncGuard(
            [&]()
            {
                for (auto const& page : planned)
                {
                    if (page->hasValidSlot() && !page->scheduledForEviction())
                    {
                        scheduleForEviction(*page);
                    }
                }
            });
        std::vector<CacheLevel> sourceLevels;
        sourceLevels.reserve(planned.size());
        for (auto const& page : planned)
        {
            TLLM_CHECK_WITH_INFO(page->status() != PageStatus::LOCKED, "transferPages: a locked page cannot move");
            sourceLevels.push_back(page->cacheLevel);
            if (page->scheduledForEviction())
            {
                excludeFromEviction(*page);
            }
        }
        if (withEviction)
        {
            TypedVec<PoolGroupIndex, SlotCount> requirements(numPoolGroups(dstLevel), 0);
            for (auto const& page : planned)
            {
                ++requirements[getPoolGroupIndex(dstLevel, page->lifeCycle)];
            }
            prepareFreeSlots(dstLevel, requirements, migrationRecorder, dropRecorder);
        }
        batchedMigrate(dstLevel, planned, migrationRecorder, std::nullopt, MoveCause::kTransfer);
        // As for a page that pressure pushed off the GPU: write-through sees it, and an unreferenced page ends
        // its released retention interval.
        if (!isDeviceLevel(dstLevel))
        {
            std::vector<SharedPtr<Page>> leftDevice;
            for (size_t i = 0; i < planned.size(); ++i)
            {
                if (isDeviceLevel(sourceLevels[i]) && planned[i]->cacheLevel == dstLevel)
                {
                    leftDevice.push_back(planned[i]);
                }
            }
            if (mColdWriteThrough && !leftDevice.empty())
            {
                writeThroughToCold(dstLevel, leftDevice);
            }
            for (auto const& page : leftDevice)
            {
                if (page->status() == PageStatus::DROPPABLE)
                {
                    page->claimRetention(std::nullopt, std::nullopt);
                }
            }
        }
        size_t const moved = planned.size();
        reschedule.run();
        return moved;
    };
    if (allowDestinationEviction)
    {
        try
        {
            return run(true);
        }
        catch (OutOfPagesError const&)
        {
            // The destination cannot make that room (its own pages have nowhere to go): take what its free slots
            // hold instead, as a return does (batchedLockPages).
        }
    }
    return run(false);
}

int64_t StorageManager::prefetch(CacheLevel dstLevel,
    TypedVec<LifeCycleId, TypedVec<CacheLevel, std::vector<SharedPtr<Page>>>> const& pages,
    std::optional<LocalityDomainId> dstLocalityDomainId)
{
    TypedVec<PoolGroupIndex, SlotCount> numSlotsToMigrate(numPoolGroups(dstLevel), 0);
    int64_t diskBlocksMigrated = 0;
    std::vector<SharedPtr<Page>> scheduled;

    auto reschedulePagesGuard = FuncGuard(
        [this, &scheduled]()
        {
            for (auto const& page : scheduled)
            {
                scheduleForEviction(*page);
            }
            scheduled.clear();
        });

    for (LifeCycleId lifeCycle{0}; lifeCycle < pages.size(); ++lifeCycle)
    {
        auto const& lifeCyclePages = pages.at(lifeCycle);
        for (CacheLevel level{0}; level < lifeCyclePages.size(); ++level)
        {
            auto const& levelPages = lifeCyclePages.at(level);
            TLLM_CHECK_DEBUG(level >= dstLevel || levelPages.empty());
            TLLM_CHECK_DEBUG(std::all_of(levelPages.begin(), levelPages.end(),
                [lifeCycle](auto const& page) { return page->lifeCycle == lifeCycle; }));
            if (!levelPages.empty() && level != dstLevel)
            {
                validatePrefetchRoute(dstLevel, level);
            }
            for (auto const& page : levelPages)
            {
                if (page->scheduledForEviction())
                {
                    excludeFromEviction(*page);
                    scheduled.push_back(page);
                }
                else if (isEvictable(*page, dstLevel))
                {
                    scheduled.push_back(page);
                }
                if (level != dstLevel)
                {
                    auto const dstPgIdx = getPoolGroupIndex(dstLevel, lifeCycle);
                    ++numSlotsToMigrate.at(dstPgIdx);
                }
            }
        }
    }

    prepareFreeSlots(dstLevel, numSlotsToMigrate, {}, {}, dstLocalityDomainId);
    std::map<MigrationBatchKey, std::vector<SharedPtr<Page>>> migrationGroups;
    for (LifeCycleId lifeCycle{0}; lifeCycle < pages.size(); ++lifeCycle)
    {
        auto const& lifeCyclePages = pages.at(lifeCycle);
        for (CacheLevel level = dstLevel + 1; level < numCacheLevels(); ++level)
        {
            auto const& levelPages = lifeCyclePages.at(level);
            if (levelPages.empty())
            {
                continue;
            }
            auto& group = migrationGroups[{level, getMigrationBatchingLayerGroupId(dstLevel, level, lifeCycle)}];
            group.insert(group.end(), levelPages.begin(), levelPages.end());
        }
    }
    for (auto& [migrationPath, migrationPages] : migrationGroups)
    {
        CacheLevel const srcLevel = migrationPath.first;
        _batchedMigrate(dstLevel, srcLevel, migrationPages, /*updateSrc=*/true, {}, /*defrag=*/false,
            dstLocalityDomainId, MoveCause::kPrefetch);
        // Per batch, after it landed: the pages are already grouped by source level, so this costs
        // nothing per page and never credits a batch that did not run.
        if (cacheTier(srcLevel) == CacheTier::DISK)
        {
            diskBlocksMigrated += static_cast<int64_t>(migrationPages.size());
        }
    }
    reschedulePagesGuard.run();
    return diskBlocksMigrated;
}

// ---------------------------------------------------------------------------
// Query helpers
// ---------------------------------------------------------------------------

LifeCycle const& StorageManager::getLifeCycle(LifeCycleId lc) const
{
    return mLifeCycles[lc];
}

PoolGroupIndex StorageManager::getPoolGroupIndex(CacheLevel level, LifeCycleId lc) const
{
    return poolGroupMapping(level).poolGroup(lc);
}

PoolGroupIndex StorageManager::getPoolGroupIndex(LifeCycleId lc) const
{
    return getPoolGroupIndex(kHotLevel, lc);
}

PoolIndex StorageManager::numPools(CacheLevel level, PoolGroupIndex pgIdx) const
{
    return mLevels.at(level).storage->numPools(pgIdx);
}

PoolIndex StorageManager::numPools(PoolGroupIndex pgIdx) const
{
    return numPools(kHotLevel, pgIdx);
}

CacheLevel StorageManager::appendLevelSlotDescList(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescs)
{
    CacheLevel const level = mSlotDescLists.size();
    mSlotDescLists.push_back(slotDescs);

    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> sizes;
    sizes.reserve(slotDescs.size());
    for (PoolGroupIndex pgIdx{0}; pgIdx < slotDescs.size(); ++pgIdx)
    {
        sizes.push_back(slotDescs.at(pgIdx).slotSizeList());
    }
    mSlotSizes.push_back(std::move(sizes));

    TLLM_CHECK_DEBUG(mSlotSizes.size() == mSlotDescLists.size());
    return level;
}

PoolGroupBase& StorageManager::poolGroup(CacheLevel lvl, PoolGroupIndex pgIdx)
{
    return mLevels.at(lvl).storage->poolGroup(pgIdx);
}

MemAddress StorageManager::getMemPoolBaseAddress(LayerId layerId, DataRole role) const
{
    auto it = mBufferAttr.find(BufferId{layerId, role});
    if (it == mBufferAttr.end())
        throw std::out_of_range("Unknown BufferId");
    auto const& attr = it->second;
    PoolGroupIndex pgIdx = getPoolGroupIndex(kHotLevel, attr.lifeCycleId);
    return mLevels[kHotLevel].storage->getBaseAddress(pgIdx, attr.poolIndex, SlotId{0}) + attr.offset;
}

MemAddress StorageManager::getMemPoolBaseAddress(PoolGroupIndex pgIdx, PoolIndex poolIdx) const
{
    return mLevels[kHotLevel].storage->getBaseAddress(pgIdx, poolIdx, SlotId{0});
}

TypedVec<PoolGroupIndex, PoolGroupDesc> StorageManager::poolGroupDescs() const
{
    auto const& descList = slotDescList(kHotLevel);
    auto const& gpuStorage = static_cast<GpuCacheLevelStorage const&>(*mLevels[kHotLevel].storage);
    TypedVec<PoolGroupIndex, PoolGroupDesc> result;
    result.reserve(descList.size());
    for (PoolGroupIndex pgIdx{0}; pgIdx < descList.size(); ++pgIdx)
    {
        auto const& slotSizeList = slotSize(kHotLevel, pgIdx);
        TypedVec<PoolIndex, PoolDesc> pools;
        pools.reserve(slotSizeList.size());
        for (PoolIndex poolIdx{0}; poolIdx < slotSizeList.size(); ++poolIdx)
        {
            pools.push_back(PoolDesc{poolIdx, getMemPoolBaseAddress(pgIdx, poolIdx), slotSizeList.at(poolIdx),
                poolMedium(kHotLevel, pgIdx, poolIdx), gpuStorage.mappedRanges(pgIdx, poolIdx)});
        }
        // Localized groups have unmapped holes between domains, so the slot count is the index bound.
        result.push_back(
            PoolGroupDesc{pgIdx, gpuStorage.slotIndexUpperBound(pgIdx), descList.at(pgIdx), std::move(pools)});
    }
    return result;
}

SlotCount StorageManager::numSlots(PoolGroupIndex pgIdx, CacheLevel level) const
{
    return mLevels.at(level).storage->numSlots(pgIdx);
}

SlotCount StorageManager::slotIndexUpperBound(PoolGroupIndex pgIdx, CacheLevel level) const
{
    return mLevels.at(level).storage->slotIndexUpperBound(pgIdx);
}

std::vector<HalfOpenRange<SlotCount>> StorageManager::slotRanges(PoolGroupIndex pgIdx, CacheLevel level) const
{
    return mLevels.at(level).storage->slotRanges(pgIdx);
}

StorageStatistics StorageManager::getStatistics(
    CacheLevel level, PoolGroupIndex pgIdx, std::optional<LocalityDomainId> localityDomainId) const
{
    auto const& lvl = mLevels.at(level);
    auto const domainFilter
        = localityDomainId.has_value() ? localityDomainFilter(level, localityDomainId) : std::nullopt;
    SlotCount freeSlots = 0;
    SlotCount totalSlots = 0;
    for (LocalityDomainId domain{0}; domain < lvl.storage->numLocalityDomains(); ++domain)
    {
        if (domainFilter.has_value() && domain != *domainFilter)
            continue;
        freeSlots += lvl.storage->numFreeSlots(pgIdx, domain);
        totalSlots += lvl.storage->numSlots(pgIdx, domain);
    }
    SlotCount evictable = lvl.controller.numEvictablePages(pgIdx, domainFilter);
    // Retained disk copies are duplicates the level releases when it needs the room. They are reported apart from
    // evictable pages; available() counts both.
    SlotCount retainedCopies = mNumRetainedCopies.at(level).at(pgIdx);
    auto sizes = lvl.storage->slotSize(pgIdx);
    auto const it = mMovementStats.find({level, pgIdx});
    return StorageStatistics{.slotSizes = sizes,
        .total = totalSlots,
        .free = freeSlots,
        .evictable = evictable,
        .retainedCopies = retainedCopies,
        .movement = it == mMovementStats.end() ? StorageMovementStatistics{} : it->second};
}

TypedVec<PoolGroupIndex, float> StorageManager::getUtilization(
    CacheLevel level, std::optional<LocalityDomainId> localityDomainId) const
{
    TypedVec<PoolGroupIndex, float> result;
    result.reserve(numPoolGroups(level));
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(level); ++pgIdx)
    {
        auto const s = getStatistics(level, pgIdx, localityDomainId);
        if (mUsesExplicitRouting && s.total == 0)
        {
            // Skipped pool group allocates zero slots at this level and never blocks resume.
            result.push_back(0.F);
            continue;
        }
        TLLM_CHECK_WITH_INFO(
            s.total > 0, "Pool group %d at cache level %d has zero capacity", pgIdx.value(), level.value());
        result.push_back(static_cast<float>(s.unavailable()) / static_cast<float>(s.total));
    }
    return result;
}

float StorageManager::getOverallUtilization(CacheLevel level) const
{
    float num = 0.f, den = 0.f;
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(level); ++pgIdx)
    {
        auto s = getStatistics(level, pgIdx);
        float sz = 0.f;
        for (auto v : s.slotSizes)
            sz += static_cast<float>(v);
        num += sz * static_cast<float>(s.unavailable());
        den += sz * static_cast<float>(s.total);
    }
    TLLM_CHECK_DEBUG(den > 0.f);
    return num / den;
}

// ---------------------------------------------------------------------------
// expandPoolGroup
// ---------------------------------------------------------------------------

void StorageManager::expandPoolGroup(
    CacheLevel level, PoolGroupIndex pgIdx, SlotCount newNumSlots, LocalityDomainId localityDomainId)
{
    auto& pg = poolGroup(level, pgIdx);
    TLLM_CHECK_WITH_INFO(newNumSlots > pg.numSlots(localityDomainId),
        "expandPoolGroup: target %d is not above the current %d slots of locality domain %d",
        static_cast<int>(newNumSlots), static_cast<int>(pg.numSlots(localityDomainId)), localityDomainId.value());
    pg.resizePools(newNumSlots, localityDomainId);
    pg.slotAllocator(localityDomainId).expand(newNumSlots);
}

SlotCount StorageManager::expandPoolGroupBestEfforts(
    CacheLevel level, PoolGroupIndex pgIdx, SlotCount targetNumSlots, LocalityDomainId localityDomainId)
{
    auto& pg = poolGroup(level, pgIdx);
    SlotCount const oldSlots = pg.numSlots(localityDomainId);
    if (targetNumSlots <= oldSlots)
    {
        return oldSlots;
    }

    SlotCount achieved = oldSlots;
    auto const zeroGpuSlotRange = [&](SlotCount fromLocal, SlotCount toLocal)
    {
        if (pg.cacheTier() != CacheTier::GPU_MEM || toLocal <= fromLocal)
        {
            return;
        }
        auto const& sizes = slotSize(level, pgIdx);
        auto const& allocator = pg.slotAllocator(localityDomainId);
        SlotIdMap const* slotMap = allocator.slotMap();
        bool anyGpuPool = false;
        for (PoolIndex poolIdx{0}; poolIdx < sizes.size(); ++poolIdx)
        {
            if (pg.poolMedium(poolIdx) == CacheTier::GPU_MEM)
            {
                anyGpuPool = true;
                break;
            }
        }
        if (!anyGpuPool)
        {
            return;
        }
        // Zero newly exposed GPU slots before publishing them so masked attention tails cannot
        // observe stale NaN/Inf bytes left over in recycled physical pages (e.g. FP8 KV caches).
        TemporaryCudaStream zeroStream({});
        for (PoolIndex poolIdx{0}; poolIdx < sizes.size(); ++poolIdx)
        {
            if (pg.poolMedium(poolIdx) != CacheTier::GPU_MEM)
            {
                continue;
            }
            size_t const sz = sizes[poolIdx];
            if (slotMap == nullptr)
            {
                auto const addr
                    = std::get<MemAddress>(pg.slotAddress(allocator.slotIdOf(LocalSlotIndex{fromLocal})).at(poolIdx));
                size_t const bytes = slotCountToSizeT(toLocal - fromLocal) * sz;
                cuCheck(cuMemsetD8Async(static_cast<CUdeviceptr>(addr), 0, bytes, zeroStream.get()));
                continue;
            }
            // Localized group: zero contiguous runs one SlotIdMap chunk at a time.
            SlotCount const chunkSlots = slotMap->chunkSize();
            SlotCount cur = fromLocal;
            while (cur < toLocal)
            {
                SlotCount const chunkEnd = std::min(toLocal, ((cur / chunkSlots) + 1) * chunkSlots);
                auto const addr
                    = std::get<MemAddress>(pg.slotAddress(allocator.slotIdOf(LocalSlotIndex{cur})).at(poolIdx));
                size_t const bytes = slotCountToSizeT(chunkEnd - cur) * sz;
                cuCheck(cuMemsetD8Async(static_cast<CUdeviceptr>(addr), 0, bytes, zeroStream.get()));
                cur = chunkEnd;
            }
        }
        cuCheck(cuStreamSynchronize(zeroStream.get()));
    };

    auto const tryExpand = [&](SlotCount candidate) -> bool
    {
        try
        {
            // Transactional synchronous expand: confirms host fills inside the rollback scope so a
            // failed sparse or host expansion rolls back earlier dense GPU pools and discards only
            // the speculative host tail without poisoning existing prefix slots.
            pg.tryExpandPoolsSync(candidate, localityDomainId);
            try
            {
                zeroGpuSlotRange(achieved, candidate);
                pg.slotAllocator(localityDomainId).expand(candidate);
            }
            catch (...)
            {
                pg.shrinkPoolsLive(achieved, localityDomainId);
                throw;
            }
            return true;
        }
        catch (OutOfMemoryError const&)
        {
            if (pg.cacheTier() == CacheTier::GPU_MEM && mGpuPhysMemAllocator != nullptr)
            {
                mGpuPhysMemAllocator->clear();
            }
            return false;
        }
        catch (OutOfPagesError const&)
        {
            if (pg.cacheTier() == CacheTier::GPU_MEM && mGpuPhysMemAllocator != nullptr)
            {
                mGpuPhysMemAllocator->clear();
            }
            return false;
        }
        catch (RemoteMemError const&)
        {
            return false;
        }
    };

    if (tryExpand(targetNumSlots))
    {
        return targetNumSlots;
    }

    // Binary search for the largest slot count in (oldSlots, targetNumSlots) that fits.
    // A failed tryExpand rolls back its pools transactionally without touching the allocator, so the
    // allocator stays at `achieved` while we probe higher counts.
    SlotCount hi = targetNumSlots;
    while (achieved + SlotCount{1} < hi)
    {
        SlotCount const mid = achieved + ((hi - achieved) / 2);
        if (tryExpand(mid))
        {
            achieved = mid;
        }
        else
        {
            hi = mid;
        }
    }
    return achieved;
}

void StorageManager::validateReleaseMemory(
    std::set<Page const*> const& requiredPages, std::set<Page const*> const& retiringPages) const
{
    _planSleepOffload(requiredPages, retiringPages);
}

StorageManager::SleepOffloadPlan StorageManager::_planSleepOffload(
    std::set<Page const*> const& requiredPages, std::set<Page const*> const& retiringPages) const
{
    auto pages = requiredPages;
    // Include held pages outside a living cache, without changing eviction ownership.
    for (auto const& level : mLevels)
    {
        for (PoolGroupIndex group{0}; group < level.numPoolGroups(); ++group)
        {
            auto next = level.controller.pageGenerator(group);
            while (auto const* page = next())
            {
                if ((*page)->status() == PageStatus::HELD)
                {
                    pages.insert(page->get());
                }
            }
        }
    }
    TypedVec<CacheLevel, TypedVec<LifeCycleId, SlotCount>> required(
        numCacheLevels(), TypedVec<LifeCycleId, SlotCount>(numLifeCycles(), 0));
    std::map<std::pair<CacheLevel, PoolGroupIndex>, SlotCount> reclaimable;
    // Each unreserved disk copy occupies a separate slot that prepareFreeSlots can reclaim.
    for (auto const& copy : mRetainedCopies)
    {
        if (!copy.reserved)
        {
            ++reclaimable[{copy.level, copy.pgIdx}];
        }
    }
    for (auto const* page : retiringPages)
    {
        pages.erase(page);
        // Held/locked primary slots are distinct from both droppable pages and retained disk copies.
        TLLM_CHECK_DEBUG(page->status() != PageStatus::DROPPABLE);
        if (page->hasValidSlot() && cacheTier(page->cacheLevel) != CacheTier::GPU_MEM)
        {
            ++reclaimable[{page->cacheLevel, getPoolGroupIndex(page->cacheLevel, page->lifeCycle)}];
        }
    }
    for (auto const* page : pages)
    {
        if (page->hasValidSlot() && cacheTier(page->cacheLevel) == CacheTier::GPU_MEM)
        {
            ++required.at(page->cacheLevel).at(page->lifeCycle);
        }
    }
    TypedVec<LifeCycleId, SlotCount> remaining(numLifeCycles(), 0);
    SleepOffloadPlan plan(numCacheLevels(), TypedVec<LifeCycleId, SlotCount>(numLifeCycles(), 0));
    for (CacheLevel level{0}; level < numCacheLevels(); ++level)
    {
        if (cacheTier(level) == CacheTier::GPU_MEM)
        {
            for (LifeCycleId lc{0}; lc < numLifeCycles(); ++lc)
            {
                remaining[lc] += required[level][lc];
            }
            continue;
        }
        if (remoteLevelFailed(level))
        {
            continue;
        }
        auto const& destination = mLevels.at(level);
        for (PoolGroupIndex group{0}; group < destination.numPoolGroups(); ++group)
        {
            SlotCount available = destination.storage->numFreeSlots(group) + reclaimable[{level, group}];
            auto next = destination.controller.pageGenerator(group);
            while (auto const* page = next())
            {
                if ((*page)->status() == PageStatus::DROPPABLE)
                {
                    ++available;
                }
            }
            for (LifeCycleId lc : poolGroupMapping(level).lifeCycles(group))
            {
                SlotCount const accepted = std::min(remaining[lc], available);
                plan[level][lc] = accepted;
                remaining[lc] -= accepted;
                available -= accepted;
            }
        }
    }
    if (std::any_of(remaining.begin(), remaining.end(), [](SlotCount count) { return count != 0; }))
    {
        throw OutOfPagesError("KV sleep requires more offload capacity for held pages; GPU backing is unchanged");
    }
    return plan;
}

void StorageManager::_offloadForSleep()
{
    auto const plan = _planSleepOffload({}, {});
    std::vector<SharedPtr<Page>> protectedPages;
    PagesByLifeCycle pending(numLifeCycles());
    for (auto const& level : mLevels)
    {
        for (PoolGroupIndex group{0}; group < level.numPoolGroups(); ++group)
        {
            auto next = level.controller.pageGenerator(group);
            while (auto const* page = next())
            {
                if ((*page)->status() == PageStatus::HELD)
                {
                    protectedPages.push_back(*page);
                    if (level.cacheTier == CacheTier::GPU_MEM)
                    {
                        pending[(*page)->lifeCycle].push_back(*page);
                    }
                }
            }
        }
    }
    // Keep resident and newly placed held pages out of ordinary eviction while
    // reusable pages compete for the remaining slots. Restore eligibility on failure too.
    auto restoreEviction = FuncGuard(
        [&]()
        {
            for (auto const& page : protectedPages)
            {
                if (page->hasValidSlot() && !page->scheduledForEviction())
                {
                    scheduleForEviction(*page);
                }
            }
        });
    for (auto const& page : protectedPages)
    {
        excludeFromEviction(*page);
    }

    for (CacheLevel level{0}; level < numCacheLevels(); ++level)
    {
        if (cacheTier(level) == CacheTier::GPU_MEM)
        {
            continue;
        }
        TypedVec<PoolGroupIndex, SlotCount> required(numPoolGroups(level), 0);
        for (LifeCycleId lc{0}; lc < numLifeCycles(); ++lc)
        {
            required[getPoolGroupIndex(level, lc)] += plan[level][lc];
        }
        if (std::all_of(required.begin(), required.end(), [](SlotCount count) { return count == 0; }))
        {
            continue;
        }
        prepareFreeSlots(level, required);
        for (LifeCycleId lc{0}; lc < numLifeCycles(); ++lc)
        {
            SlotCount remaining = plan[level][lc];
            auto& pages = pending[lc];
            while (remaining != 0)
            {
                TLLM_CHECK(!pages.empty() && pages.front()->cacheLevel < level);
                CacheLevel const source = pages.front()->cacheLevel;
                std::vector<SharedPtr<Page>> batch;
                while (remaining != 0 && !pages.empty() && pages.front()->cacheLevel == source)
                {
                    batch.push_back(std::move(pages.front()));
                    pages.pop_front();
                    --remaining;
                }
                _batchedMigrate(level, source, batch, /*updateSrc=*/true);
            }
        }
    }
    TLLM_CHECK(std::all_of(pending.begin(), pending.end(), [](auto const& pages) { return pages.empty(); }));

    // Only droppable GPU pages remain in the eviction queues. Keep their normal
    // priority and offload-threshold policy without displacing any held page.
    for (CacheLevel level{0}; level < numCacheLevels(); ++level)
    {
        if (cacheTier(level) != CacheTier::GPU_MEM)
        {
            continue;
        }
        TypedVec<PoolGroupIndex, SlotCount> counts(numPoolGroups(level), 0);
        for (PoolGroupIndex group{0}; group < counts.size(); ++group)
        {
            counts[group] = mLevels.at(level).controller.numEvictablePages(group);
        }
        forceEvict(level, counts);
    }
    restoreEviction.run();
}

void StorageManager::releaseMemory(bool discard)
{
    TLLM_CHECK_WITH_INFO(!mSleepingPoolSlots.has_value(), "Cache memory is already released");
    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>> slotCounts(numCacheLevels());
    if (!discard)
    {
        _offloadForSleep();
    }
    for (CacheLevel level{0}; level < numCacheLevels(); ++level)
    {
        auto& lvl = mLevels.at(level);
        if (lvl.cacheTier != CacheTier::GPU_MEM && !(discard && lvl.cacheTier == CacheTier::HOST_MEM))
        {
            continue;
        }
        slotCounts[level] = lvl.storage->slotCountList();
        for (PoolGroupIndex pgIdx{0}; pgIdx < slotCounts[level].size(); ++pgIdx)
        {
            if (poolGroup(level, pgIdx).slotAllocator().numOccupiedSlots() != 0)
            {
                throw ResourceBusyError("Cache memory still has held pages; GPU backing has not been released");
            }
        }
    }
    // Complete codec copies before any source buffer is unmapped.
    cuCheck(cuCtxSynchronize());
    if (mRemoteIoPool != nullptr)
    {
        mRemoteIoPool->promoteAllBackground();
        mRemoteIoPool->waitIdle();
        reapQuiescedRemoteTransfers();
    }
    mSleepingPoolSlots = slotCounts;
    for (CacheLevel level{0}; level < slotCounts.size(); ++level)
    {
        for (PoolGroupIndex pgIdx{0}; pgIdx < slotCounts[level].size(); ++pgIdx)
        {
            if (slotCounts[level][pgIdx] != 0)
            {
                auto& pg = poolGroup(level, pgIdx);
                auto& allocator = pg.slotAllocator();
                allocator.prepareForShrink(0);
                TLLM_CHECK(allocator.finishShrink());
                pg.resizePools(0);
            }
        }
    }
    mGpuPhysMemAllocator->clear();
}

void StorageManager::materializeMemory(bool zero)
{
    TLLM_CHECK_WITH_INFO(mSleepingPoolSlots.has_value(), "Cache memory is not released");
    auto const& slotCounts = *mSleepingPoolSlots;
    for (auto const tier : {CacheTier::HOST_MEM, CacheTier::GPU_MEM})
    {
        for (CacheLevel level{0}; level < slotCounts.size(); ++level)
        {
            if (mLevels.at(level).cacheTier != tier)
            {
                continue;
            }
            for (PoolGroupIndex pgIdx{0}; pgIdx < slotCounts[level].size(); ++pgIdx)
            {
                auto const capacity = slotCounts[level][pgIdx];
                // Completed groups survive a retry; each pool group resizes transactionally.
                if (poolGroup(level, pgIdx).numSlots() < capacity)
                {
                    expandPoolGroup(level, pgIdx, capacity);
                }
                // Surface host commit/pinning failure during wake, not during
                // the first serving allocation. Keep saved capacities on failure.
                poolGroup(level, pgIdx).waitUsable();
                // Repeat GPU zeroing on retry if an earlier attempt failed after expansion.
                if (zero && tier == CacheTier::GPU_MEM && capacity != 0)
                {
                    auto const& sizes = slotSize(level, pgIdx);
                    for (PoolIndex poolIdx{0}; poolIdx < sizes.size(); ++poolIdx)
                    {
                        if (poolMedium(level, pgIdx, poolIdx) == CacheTier::GPU_MEM)
                        {
                            auto const address = mLevels.at(level).storage->getBaseAddress(pgIdx, poolIdx, SlotId{0});
                            auto const bytes = slotCountToSizeT(capacity) * sizes[poolIdx];
                            cuCheck(cuMemsetD8(static_cast<CUdeviceptr>(address), 0, bytes));
                        }
                    }
                }
            }
        }
    }
    if (zero)
    {
        // Pool memset must finish before nonblocking codec streams initialize retained cold pages.
        cuCheck(cuCtxSynchronize());
    }
    mSleepingPoolSlots.reset();
}

// ---------------------------------------------------------------------------
// shrinkPoolGroup — mirrors Python _storage_manager.py::shrink_pool_group
// ---------------------------------------------------------------------------

void StorageManager::shrinkPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount newNumSlots,
    std::vector<SharedPtr<Page>> const& persistentPages, LocalityDomainId localityDomainId)
{
    refreshRetention();
    auto& pg = poolGroup(level, pgIdx);
    auto& allocator = pg.slotAllocator(localityDomainId);
    auto& ctrl = mLevels.at(level).controller;
    TLLM_CHECK_WITH_INFO(newNumSlots < pg.numSlots(localityDomainId),
        "shrinkPoolGroup: target %d is not below the current %d slots of locality domain %d",
        static_cast<int>(newNumSlots), static_cast<int>(pg.numSlots(localityDomainId)), localityDomainId.value());
    // Only this domain's pages and local slot indices matter; slot ids are global and interleaved.
    std::optional<LocalityDomainId> const domainFilter
        = pg.numLocalityDomains() == 1 ? std::nullopt : std::optional<LocalityDomainId>{localityDomainId};
    auto const inScope
        = [&](Page const& page) { return !domainFilter.has_value() || page.localityDomainId() == domainFilter; };
    auto const overflows = [&](Page const& page)
    {
        auto const local = allocator.localIndexOf(page.slotId());
        TLLM_CHECK_DEBUG(local.has_value());
        return local.value_or(LocalSlotIndex{0}) >= newNumSlots;
    };

    // A16: persistent_pages preconditions.
    TLLM_CHECK_DEBUG_WITH_INFO(
        persistentPages.size() <= slotCountToSizeT(newNumSlots), "Not enough slots to hold all persistent pages");
    TLLM_CHECK_WITH_INFO(std::all_of(persistentPages.begin(), persistentPages.end(),
                             [this, level, pgIdx](auto const& p)
                             { return p->cacheLevel == level && getPoolGroupIndex(level, p->lifeCycle) == pgIdx; }),
        "Persistent page cache level or pool group mismatch");

    // Fast path: when no slot id has ever been issued in the to-be-removed
    // range [newNumSlots, capacity), there is nothing to migrate.
    // numActiveSlots() is a monotone high-water mark of issued ids.
    if (allocator.numActiveSlots() <= newNumSlots)
    {
        allocator.prepareForShrink(newNumSlots);
        allocator.finishShrink();
        pg.resizePools(newNumSlots, localityDomainId);
        return;
    }

    // Find overflow pages: scheduled pages of this domain whose local index >= newNumSlots.
    auto gen = ctrl.pageGenerator(pgIdx);
    std::deque<std::pair<SlotCount, SharedPtr<Page>>> overflowSlots;
    {
        SlotCount idx = 0;
        while (auto const* page = gen())
        {
            if (!inScope(**page))
                continue;
            if (overflows(**page))
                overflowSlots.emplace_back(idx, *page);
            ++idx;
        }
    }

    // Persistent pages in overflow range.
    std::vector<SharedPtr<Page>> overflowPersistent;
    for (auto const& p : persistentPages)
    {
        if (inScope(*p) && overflows(*p))
            overflowPersistent.push_back(p);
    }
    SlotCount numOverflowPersistent = slotCountValueFromSize(overflowPersistent.size());

    // A2: RUNTIME check — persistent overflow pages must fit in the new capacity.
    if (numOverflowPersistent > newNumSlots)
    {
        throw OutOfPagesError("Not enough slots to hold all persistent pages");
    }

    // Mark the allocator for shrink.
    allocator.prepareForShrink(newNumSlots);

    // Calculate minimum number of lowest-priority pages to evict.
    // Need numEvictedOverflowSlots because evicted overflow pages won't become free,
    // because only free non-overflow slots can be used for defragmentation.
    SlotCount minNumEvicted = 0;
    SlotCount numEvictedOverflowSlots = 0;
    while (!overflowSlots.empty()
        && slotCountValueFromSize(overflowSlots.size()) + numOverflowPersistent
            > std::min(newNumSlots, overflowSlots.front().first + allocator.numFreeSlots() - numEvictedOverflowSlots))
    {
        minNumEvicted = overflowSlots.front().first + 1;
        overflowSlots.pop_front();
        ++numEvictedOverflowSlots;
    }

    // Force-evict the required pages.
    TypedVec<PoolGroupIndex, SlotCount> evictReqs(numPoolGroups(level), 0);
    evictReqs[pgIdx] = minNumEvicted;
    forceEvict(level, evictReqs, {}, domainFilter);

    // Remaining overflow pages to defragment.
    std::vector<SharedPtr<Page>> overflowPages;
    overflowPages.reserve(overflowSlots.size() + overflowPersistent.size());
    for (auto& [idx, p] : overflowSlots)
        overflowPages.push_back(p);
    for (auto& p : overflowPersistent)
        overflowPages.push_back(p);

    // Ensure free slots for the overflow pages.
    TypedVec<PoolGroupIndex, SlotCount> reqs(numPoolGroups(level), 0);
    reqs[pgIdx] = slotCountValueFromSize(overflowPages.size());
    // The eviction order captured above must remain stable through defragmentation.
    _prepareFreeSlots(level, reqs, MigrationRecorder{}, DropRecorder{}, domainFilter);

    // A17: all overflow pages must be at the expected cache level.
    TLLM_CHECK_DEBUG_WITH_INFO(std::all_of(overflowPages.begin(), overflowPages.end(),
                                   [level](auto const& p) { return p->cacheLevel == level; }),
        "Overflow page cache level mismatch");

    // Defragment: migrate overflow pages to free slots within the same level and domain.
    _batchedMigrate(
        level, level, overflowPages, /*updateSrc=*/true, MigrationRecorder{}, /*defrag=*/true, domainFilter);

    // A18: post-defrag overflow assertion — overflow slot count matches expectations.
    TLLM_CHECK_DEBUG_WITH_INFO(allocator.numOverflowSlots() == allocator.numActiveSlots() - allocator.targetCapacity(),
        "Post-defrag overflow slot count mismatch");

    // Finalize shrink and resize pools.
    allocator.finishShrink();
    pg.resizePools(newNumSlots, localityDomainId);
}

SlotCount StorageManager::shrinkPoolGroupTailNoRelocate(
    CacheLevel level, PoolGroupIndex pgIdx, SlotCount minTargetSlots, LocalityDomainId localityDomainId)
{
    refreshRetention();
    auto& pg = poolGroup(level, pgIdx);
    auto& allocator = pg.slotAllocator(localityDomainId);
    SlotCount const currentSlots = pg.numSlots(localityDomainId);
    if (minTargetSlots >= currentSlots)
    {
        return currentSlots;
    }

    // Snap `slots` upward to the largest slot count covered by the same primary-medium physical
    // chunks (capped at `currentSlots`), and also respect live host registration boundaries so a
    // shrink never unregisters and re-registers a live prefix under memory pressure.
    auto const snapShrinkCutoff = [&](SlotCount slots) -> SlotCount
    {
        SlotCount snapped = slots;
        CacheTier const primaryMedium = pg.cacheTier();
        size_t const gran = pg.poolSizeGranularity(primaryMedium);
        auto const& sizes = slotSize(level, pgIdx);
        while (snapped > 0 && snapped < currentSlots)
        {
            SlotCount next = snapped;
            SlotCount freeRunMax = currentSlots;
            for (PoolIndex poolIdx{0}; poolIdx < sizes.size(); ++poolIdx)
            {
                if (pg.poolMedium(poolIdx) != primaryMedium)
                {
                    continue;
                }
                size_t const sz = sizes[poolIdx];
                size_t const alignedBytes = roundUp(slotCountToSizeT(next) * sz, gran);
                freeRunMax = std::min(freeRunMax, slotCountValueFromSize(alignedBytes / sz));
            }
            next = std::max(next, freeRunMax);
            // Keep live CUDA host registrations intact on host tiers and sparse hot pools.
            if (next < currentSlots && pg.numLocalityDomains() == 1)
            {
                next = std::min(currentSlots, pg.safeLiveShrinkSlots(next));
            }
            if (next <= snapped)
            {
                break;
            }
            snapped = next;
        }
        return snapped;
    };

    SlotCount const activeSlots = allocator.numActiveSlots();
    if (activeSlots <= minTargetSlots)
    {
        SlotCount const safeTarget = snapShrinkCutoff(minTargetSlots);
        if (safeTarget >= currentSlots)
        {
            return currentSlots;
        }
        auto shrinkGuard = FuncGuard(
            [&]()
            {
                Poison::set("StorageManager::shrinkPoolGroupTailNoRelocate",
                    "exception left SlotAllocator and pool backing inconsistent during tail shrink");
            });
        allocator.prepareForShrink(safeTarget);
        allocator.finishShrink();
        pg.shrinkPoolsLive(safeTarget, localityDomainId);
        KVCM2_REJECT_IF_POISONED();
        shrinkGuard.cancel();
        return safeTarget;
    }

    // Collect every scheduled DROPPABLE page of this (level, pgIdx, localityDomainId) at
    // local index >= minTargetSlots. Any occupied slot in [minTargetSlots, activeSlots) that is
    // not covered by a DROPPABLE page (or by a retained copy that we drop below) is immovable
    // (HELD or LOCKED) and establishes a hard lower bound for a non-relocating tail shrink.
    std::optional<LocalityDomainId> const domainFilter
        = pg.numLocalityDomains() == 1 ? std::nullopt : std::optional<LocalityDomainId>{localityDomainId};
    auto const inScope
        = [&](Page const& page) { return !domainFilter.has_value() || page.localityDomainId() == domainFilter; };

    auto& ctrl = mLevels.at(level).controller;
    std::vector<std::pair<LocalSlotIndex, SharedPtr<Page>>> droppableTailPages;
    std::vector<bool> isDroppableTail(slotCountToSizeT(activeSlots - minTargetSlots), false);
    {
        auto gen = ctrl.pageGenerator(pgIdx);
        while (auto const* pagePtr = gen())
        {
            Page const& page = **pagePtr;
            // Only pages owned solely by the eviction queue (useCount == 1) will actually be
            // destroyed and release their slot when excluded from eviction.
            if (page.status() != PageStatus::DROPPABLE || pagePtr->useCount() != 1 || !inScope(page))
            {
                continue;
            }
            auto const local = allocator.localIndexOf(page.slotId());
            TLLM_CHECK_DEBUG(local.has_value());
            if (!local.has_value() || *local < minTargetSlots || *local >= activeSlots)
            {
                continue;
            }
            droppableTailPages.emplace_back(*local, *pagePtr);
            isDroppableTail[slotCountToSizeT(SlotCount{local->value()} - minTargetSlots)] = true;
        }
    }

    // Unreserved retained copies at this (level, pgIdx, localityDomainId) are duplicates and can
    // be dropped when they occupy tail slots; reserved copies are immovable.
    std::vector<RetainedCopyList::iterator> tailRetainedCopies;
    if (numRetainedCopies(level, pgIdx) > 0)
    {
        for (auto it = mRetainedCopies.begin(); it != mRetainedCopies.end(); ++it)
        {
            if (it->level != level || it->pgIdx != pgIdx || it->reserved)
            {
                continue;
            }
            auto const local = allocator.localIndexOf(it->slot.slotId());
            if (!local.has_value() || *local < minTargetSlots || *local >= activeSlots)
            {
                continue;
            }
            tailRetainedCopies.push_back(it);
            isDroppableTail[slotCountToSizeT(SlotCount{local->value()} - minTargetSlots)] = true;
        }
    }

    // Precompute once per block the minimum local slot in its radix-tree subtree (or -1 if any
    // page in the subtree is immovable / outside this pool group/level/domain). This lets cutoff
    // propagation run in O(N log N) without re-walking radix subtrees on every cutoff raise.
    constexpr SlotCount kImmovableSubtree = -1;
    std::unordered_map<Block const*, SlotCount> subtreeMinSlot;
    std::vector<std::pair<Block const*, bool>> dfsStack;
    auto const computeSubtreeMinSlot = [&](Block const* root) -> SlotCount
    {
        if (auto it = subtreeMinSlot.find(root); it != subtreeMinSlot.end())
        {
            return it->second;
        }
        dfsStack.clear();
        dfsStack.emplace_back(root, false);
        while (!dfsStack.empty())
        {
            auto const [curr, childrenDone] = dfsStack.back();
            dfsStack.pop_back();
            if (subtreeMinSlot.find(curr) != subtreeMinSlot.end())
            {
                continue;
            }
            if (!childrenDone)
            {
                SlotCount selfMin = activeSlots;
                bool ok = true;
                for (LifeCycleId lcIdx{0}; lcIdx < curr->storage.size(); ++lcIdx)
                {
                    CommittedPage const* other = curr->storage[lcIdx];
                    if (other == nullptr)
                    {
                        continue;
                    }
                    if (other->cacheLevel != level || getPoolGroupIndex(level, other->lifeCycle) != pgIdx
                        || other->status() != PageStatus::DROPPABLE || !inScope(*other))
                    {
                        ok = false;
                        break;
                    }
                    auto const otherLocal = allocator.localIndexOf(other->slotId());
                    if (!otherLocal.has_value() || *otherLocal < minTargetSlots || *otherLocal >= activeSlots
                        || !isDroppableTail[slotCountToSizeT(SlotCount{otherLocal->value()} - minTargetSlots)])
                    {
                        ok = false;
                        break;
                    }
                    selfMin = std::min(selfMin, SlotCount{otherLocal->value()});
                }
                if (!ok)
                {
                    subtreeMinSlot.emplace(curr, kImmovableSubtree);
                    continue;
                }
                if (curr->next.empty())
                {
                    subtreeMinSlot.emplace(curr, selfMin);
                    continue;
                }
                dfsStack.emplace_back(curr, true);
                for (auto const& [_, child] : curr->next)
                {
                    if (subtreeMinSlot.find(child.get()) == subtreeMinSlot.end())
                    {
                        dfsStack.emplace_back(child.get(), false);
                    }
                }
            }
            else
            {
                SlotCount minVal = activeSlots;
                for (LifeCycleId lcIdx{0}; lcIdx < curr->storage.size(); ++lcIdx)
                {
                    CommittedPage const* other = curr->storage[lcIdx];
                    if (other != nullptr)
                    {
                        auto const otherLocal = allocator.localIndexOf(other->slotId());
                        minVal = std::min(minVal, SlotCount{otherLocal->value()});
                    }
                }
                for (auto const& [_, child] : curr->next)
                {
                    auto const it = subtreeMinSlot.find(child.get());
                    if (it == subtreeMinSlot.end() || it->second == kImmovableSubtree)
                    {
                        minVal = kImmovableSubtree;
                        break;
                    }
                    minVal = std::min(minVal, it->second);
                }
                subtreeMinSlot.emplace(curr, minVal);
            }
        }
        return subtreeMinSlot[root];
    };

    // Collect (minDescendantSlot, candidateLocalSlot) for candidates whose unlink removes a
    // subtree. Sorting by minDescendantSlot ascending allows single-pass sweep propagation as
    // `newNumSlots` rises monotonically: once minDescendantSlot < newNumSlots, candidateLocalSlot
    // becomes immovable (raising newNumSlots to at least candidateLocalSlot + 1).
    std::vector<std::pair<SlotCount, SlotCount>> subtreeConstraints;
    for (auto const& [local, page] : droppableTailPages)
    {
        if (!page->isCommitted())
        {
            continue;
        }
        auto const& committed = static_cast<CommittedPage const&>(*page);
        Block const* blk = committed.block;
        if (blk == nullptr || blk->isOrphan())
        {
            continue;
        }
        if (!Block::unlinkRemovesSubtree(*blk, mLifeCycles.getLifeCycle(page->lifeCycle)))
        {
            continue;
        }
        SlotCount const minDesc = computeSubtreeMinSlot(blk);
        if (minDesc == kImmovableSubtree)
        {
            isDroppableTail[slotCountToSizeT(SlotCount{local.value()} - minTargetSlots)] = false;
        }
        else if (minDesc < local.value())
        {
            subtreeConstraints.emplace_back(minDesc, SlotCount{local.value()});
        }
    }
    std::sort(subtreeConstraints.begin(), subtreeConstraints.end());

    // Initial cutoff from inherently immovable occupied slots.
    SlotCount newNumSlots = minTargetSlots;
    for (SlotCount local = activeSlots - 1; local >= minTargetSlots; --local)
    {
        if (allocator.isOccupiedLocal(LocalSlotIndex{local})
            && !isDroppableTail[slotCountToSizeT(local - minTargetSlots)])
        {
            newNumSlots = local + 1;
            break;
        }
    }
    newNumSlots = snapShrinkCutoff(newNumSlots);
    if (newNumSlots >= currentSlots)
    {
        return currentSlots;
    }

    // Single linear sweep over sorted subtreeConstraints: every constraint is visited at most once.
    for (size_t idx = 0; idx < subtreeConstraints.size() && subtreeConstraints[idx].first < newNumSlots;)
    {
        SlotCount nextCutoff = newNumSlots;
        while (idx < subtreeConstraints.size() && subtreeConstraints[idx].first < newNumSlots)
        {
            SlotCount const candLocal = subtreeConstraints[idx].second;
            nextCutoff = std::max(nextCutoff, candLocal + 1);
            ++idx;
        }
        if (nextCutoff > newNumSlots)
        {
            newNumSlots = snapShrinkCutoff(nextCutoff);
            if (newNumSlots >= currentSlots)
            {
                return currentSlots;
            }
        }
    }

    // Pre-allocate all temporary drop containers BEFORE mutating `allocator`, so an OOM while
    // preparing the lists cannot leave `allocator` with a pending shrink.
    std::vector<SharedPtr<Page>> toDrop;
    toDrop.reserve(droppableTailPages.size());
    for (auto& [local, page] : droppableTailPages)
    {
        if (local >= newNumSlots)
        {
            toDrop.push_back(std::move(page));
        }
    }
    droppableTailPages.clear();

    std::vector<SharedPtr<Page>> excluded;
    excluded.reserve(toDrop.size());

    // Hand off host pages (which may allocate or copy) before touching allocator state.
    if (!toDrop.empty() && level != kHotLevel)
    {
        _handOffEvictedPages(toDrop, level);
    }

    // From prepareForShrink through shrinkPoolsLive, leaving an unfinished shrink or mismatched
    // allocator/backing capacity would corrupt future allocations and accounting. Poison KVCM2 if
    // an unexpected exception escapes before both the allocator and pool backing are updated.
    auto shrinkGuard = FuncGuard(
        [&]()
        {
            Poison::set("StorageManager::shrinkPoolGroupTailNoRelocate",
                "exception left SlotAllocator and pool backing inconsistent during tail shrink");
        });

    allocator.prepareForShrink(newNumSlots);

    // Reclaim unreserved retained copies in [newNumSlots, activeSlots).
    for (auto it : tailRetainedCopies)
    {
        auto const local = allocator.localIndexOf(it->slot.slotId());
        if (local.has_value() && *local >= newNumSlots)
        {
            eraseRetainedCopy(it);
            ++mDiskCopyCounters.reclaimed;
        }
    }

    if (!toDrop.empty())
    {
        for (auto& page : toDrop)
        {
            if (page->scheduledForEviction())
            {
                excludeFromEviction(*page);
                excluded.push_back(std::move(page));
            }
        }
        toDrop.clear();
        recordDroppedPages(excluded);
        // Dropping `excluded` destroys each DROPPABLE page (and any subtree pages pruned with it),
        // releasing its slot into `allocator`'s overflow list.
        excluded.clear();
    }

    allocator.finishShrink();
    pg.shrinkPoolsLive(newNumSlots, localityDomainId);
    KVCM2_REJECT_IF_POISONED();
    shrinkGuard.cancel();
    return newNumSlots;
}

bool StorageManager::adjustCacheLevelBestEfforts(CacheLevel level, size_t targetQuota,
    TypedVec<PoolGroupIndex, float> const& ratioList, TypedVec<PoolGroupIndex, SlotCount> const& extraMinSlots)
{
    auto& lvlStorage = *mLevels.at(level).storage;
    CacheTier const tier = lvlStorage.cacheTier();
    size_t const granularity = lvlStorage.poolSizeGranularity(tier);
    int const numDomains = lvlStorage.numLocalityDomains();
    PoolGroupIndex const numPg = lvlStorage.numPoolGroups();
    size_t const beforeQuota = lvlStorage.roundedNumBytes(tier);

    auto const hasSavedDeficit = [&]() -> bool
    {
        auto const it = mBestEffortRestoreTargets.find(level);
        if (it == mBestEffortRestoreTargets.end() || it->second.size() != numPg)
        {
            return false;
        }
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            if (level == kHotLevel && mFixedSlots[pgIdx].has_value())
            {
                continue;
            }
            for (LocalityDomainId d{0}; d < numDomains; ++d)
            {
                if (lvlStorage.numSlots(pgIdx, d) < it->second[pgIdx][d])
                {
                    return true;
                }
            }
        }
        return false;
    };
    // Round down to the allocation granularity for both single- and multi-domain levels so the
    // target stays at or below the request and repeated unaligned calls target the same value
    // (this does not guarantee the shrink reaches that target or make a repeat a no-op).
    size_t const requestedPerDomain = roundDown(targetQuota / static_cast<size_t>(numDomains), granularity);
    size_t const requestedTotal = requestedPerDomain * static_cast<size_t>(numDomains);
    if (requestedTotal == beforeQuota && !hasSavedDeficit())
    {
        return true;
    }

    size_t const minQuota = minQuotaForLevel(level);
    auto const maxQuota = lvlStorage.maxQuota();
    size_t clampedPerDomain = std::max(requestedPerDomain, minQuota);
    if (maxQuota.has_value())
    {
        clampedPerDomain = std::min(clampedPerDomain, *maxQuota);
    }

    auto const minSlots = _minSlotsFor(level);
    auto const slotSizes = lvlStorage.slotSizeLists();
    auto const secondBudget = _secondaryBudget(lvlStorage);
    FixedSlotCounts const& fixedSlots = level == kHotLevel ? mFixedSlots : FixedSlotCounts{};

    // Release GPU VMM handles even if an intermediate step throws so freed chunks are not
    // stranded in PooledPhysMemAllocator.
    auto clearGpuPool = FuncGuard(
        [&]()
        {
            if (tier == CacheTier::GPU_MEM)
            {
                TLLM_CHECK_DEBUG(mGpuPhysMemAllocator);
                mGpuPhysMemAllocator->clear();
            }
        });

    if (requestedTotal < beforeQuota)
    {
        // Build the complete pre-shrink snapshot locally and install it into
        // mBestEffortRestoreTargets BEFORE shrinking any backing, so an allocation failure cannot
        // lose the original capacities after backing has already been released.
        auto restoreIt = mBestEffortRestoreTargets.find(level);
        bool insertedSnapshot = false;
        if (restoreIt == mBestEffortRestoreTargets.end())
        {
            TypedVec<PoolGroupIndex, TypedVec<LocalityDomainId, SlotCount>> preShrinkSnapshot;
            preShrinkSnapshot.reserve(numPg);
            for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
            {
                TypedVec<LocalityDomainId, SlotCount> domainSlots;
                domainSlots.reserve(LocalityDomainId{numDomains});
                for (LocalityDomainId d{0}; d < numDomains; ++d)
                {
                    domainSlots.push_back(lvlStorage.numSlots(pgIdx, d));
                }
                preShrinkSnapshot.push_back(std::move(domainSlots));
            }
            std::tie(restoreIt, insertedSnapshot)
                = mBestEffortRestoreTargets.emplace(level, std::move(preShrinkSnapshot));
        }

        // Shrink only: per locality domain, split that domain's equal share of the request by the
        // domain's current pool-group ratio, with floors (including extraMinSlots) taken off the
        // top. A group stopped by a HELD/LOCKED tail slot, live host registration, or cross-domain
        // / cross-level / descendant-bearing chain keeps its excess for this call; a repeated call
        // re-splits by the updated ratio and cuts again down to floors.
        bool anyShrank = false;
        std::exception_ptr shrinkFailure;
        auto const recordRecoverableShrinkFailure = [&](std::exception const& e)
        {
            if (Poison::poisoned())
            {
                throw;
            }
            TLLM_LOG_WARNING(
                "Best-efforts shrink of cache level %d encountered recoverable error: %s", level.value(), e.what());
            shrinkFailure = std::current_exception();
        };
        for (LocalityDomainId localityDomainId{0}; localityDomainId < numDomains && shrinkFailure == nullptr;
             ++localityDomainId)
        {
            TypedVec<PoolGroupIndex, SlotCount> domainCounts(numPg, 0);
            TypedVec<PoolGroupIndex, SlotCount> domainFloors(numPg, 0);
            for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
            {
                SlotCount const cur = lvlStorage.numSlots(pgIdx, localityDomainId);
                domainCounts[pgIdx] = cur;
                if (level == kHotLevel && mFixedSlots[pgIdx].has_value())
                {
                    domainFloors[pgIdx] = minSlots[pgIdx];
                }
                else
                {
                    SlotCount floorSlots = minSlots[pgIdx];
                    if (pgIdx < extraMinSlots.size())
                    {
                        floorSlots = std::max(floorSlots, extraMinSlots[pgIdx]);
                    }
                    // Cap each floor at the group's current size so a floor above current capacity
                    // does not steal budget from other elastic groups during a shrink-only pass.
                    domainFloors[pgIdx] = std::min(floorSlots, cur);
                }
            }
            size_t const domainMinQuota = minQuotaForLevel(slotSizes, granularity, domainFloors, secondBudget);
            size_t const domainQuota = std::max(clampedPerDomain, domainMinQuota);
            auto const domainRatio
                = numDomains == 1 ? ratioList : normalizeToRatio(lvlStorage.allMediaBytes(domainCounts));
            auto const domainTargets = CacheLevelStorage::ratioToSlotCountList(
                domainQuota, slotSizes, domainRatio, granularity, domainFloors, secondBudget, fixedSlots);

            for (PoolGroupIndex pgIdx{0}; pgIdx < numPg && shrinkFailure == nullptr; ++pgIdx)
            {
                if (level == kHotLevel && mFixedSlots[pgIdx].has_value())
                {
                    continue;
                }
                SlotCount const prevSlots = domainCounts[pgIdx];
                SlotCount const target = domainTargets[pgIdx];
                if (target < prevSlots)
                {
                    try
                    {
                        SlotCount const newSlots
                            = shrinkPoolGroupTailNoRelocate(level, pgIdx, target, localityDomainId);
                        if (newSlots < prevSlots)
                        {
                            anyShrank = true;
                        }
                    }
                    catch (OutOfMemoryError const& e)
                    {
                        recordRecoverableShrinkFailure(e);
                    }
                    catch (OutOfPagesError const& e)
                    {
                        recordRecoverableShrinkFailure(e);
                    }
                    catch (RemoteMemError const& e)
                    {
                        recordRecoverableShrinkFailure(e);
                    }
                }
            }
        }
        clearGpuPool.run();
        size_t const afterQuota = lvlStorage.roundedNumBytes(tier);
        if (insertedSnapshot && !anyShrank && afterQuota >= beforeQuota)
        {
            mBestEffortRestoreTargets.erase(restoreIt);
        }
        if (afterQuota <= requestedTotal || afterQuota < beforeQuota)
        {
            return true;
        }
        if (shrinkFailure != nullptr)
        {
            std::rethrow_exception(shrinkFailure);
        }
        return false;
    }

    // Expand only: grow each (poolGroup, domain) upward without shrinking or relocating any group,
    // and without letting the level total exceed the effective quota budget. If an earlier
    // best-effort shrink saved per-(group, domain) pre-shrink targets, repay those deficit groups
    // first (proportionally scaled when the budget is below the saved pre-shrink total) before
    // growing any group above its saved target.
    size_t const levelBudget = clampedPerDomain * static_cast<size_t>(numDomains);
    size_t currentTotal = beforeQuota;
    auto const paidPools = CacheLevelStorage::poolsPaidByQuota(slotSizes, secondBudget);
    auto const secondaryMedium = lvlStorage.secondaryMedium();
    bool const hasSecondaryBudget = secondaryMedium.has_value() && secondBudget.has_value()
        && secondBudget->quota.has_value() && secondBudget->granularity > 0;
    size_t const secondaryLevelBudget = hasSecondaryBudget ? *secondBudget->quota : 0;
    size_t currentSecondaryTotal = hasSecondaryBudget ? lvlStorage.roundedNumBytes(*secondaryMedium) : 0;
    bool grewAnySlots = false;
    bool anyExpandFellShort = false;
    std::exception_ptr expandFailure;
    auto const recordRecoverableExpandFailure = [&](std::exception const& e)
    {
        if (Poison::poisoned())
        {
            throw;
        }
        TLLM_LOG_WARNING(
            "Best-efforts expand of cache level %d encountered recoverable error: %s", level.value(), e.what());
        expandFailure = std::current_exception();
        anyExpandFellShort = true;
    };

    auto const expandToward = [&](PoolGroupIndex pgIdx, LocalityDomainId localityDomainId, SlotCount targetSlots)
    {
        if (expandFailure != nullptr)
        {
            return;
        }
        auto const& pg = lvlStorage.poolGroup(pgIdx);
        SlotCount const currentSlots = lvlStorage.numSlots(pgIdx, localityDomainId);
        // Allow free-run slot growth when currentTotal == levelBudget (adds 0 primary-tier bytes).
        if (targetSlots <= currentSlots || currentTotal > levelBudget)
        {
            return;
        }
        size_t const curDomainBytes = pg.roundedBytesWith(currentSlots, tier);
        size_t const remainingBudget = levelBudget - currentTotal;
        size_t const maxDomainBytes = curDomainBytes + remainingBudget;
        if (pg.roundedBytesWith(targetSlots, tier) > maxDomainBytes)
        {
            auto const [cappedSlots, _] = CacheLevelStorage::grainsToSlots(
                maxDomainBytes / granularity, slotSizes[pgIdx], paidPools[pgIdx], granularity);
            targetSlots = std::min(targetSlots, cappedSlots);
        }
        size_t const curSecondaryBytes = hasSecondaryBudget ? pg.roundedBytesWith(currentSlots, *secondaryMedium) : 0;
        if (hasSecondaryBudget && !secondBudget->pools[pgIdx].empty())
        {
            if (currentSecondaryTotal > secondaryLevelBudget)
            {
                return;
            }
            size_t const remainingSecondary = secondaryLevelBudget - currentSecondaryTotal;
            size_t const maxSecondaryBytes = curSecondaryBytes + remainingSecondary;
            if (pg.roundedBytesWith(targetSlots, *secondaryMedium) > maxSecondaryBytes)
            {
                auto const [cappedSecondarySlots, _]
                    = CacheLevelStorage::grainsToSlots(maxSecondaryBytes / secondBudget->granularity, slotSizes[pgIdx],
                        secondBudget->pools[pgIdx], secondBudget->granularity);
                targetSlots = std::min(targetSlots, cappedSecondarySlots);
            }
        }
        if (targetSlots > currentSlots)
        {
            try
            {
                SlotCount const achieved = expandPoolGroupBestEfforts(level, pgIdx, targetSlots, localityDomainId);
                if (achieved < targetSlots)
                {
                    anyExpandFellShort = true;
                }
                if (achieved > currentSlots)
                {
                    grewAnySlots = true;
                }
                currentTotal += pg.roundedBytesWith(achieved, tier) - curDomainBytes;
                if (hasSecondaryBudget)
                {
                    currentSecondaryTotal += pg.roundedBytesWith(achieved, *secondaryMedium) - curSecondaryBytes;
                }
            }
            catch (OutOfMemoryError const& e)
            {
                recordRecoverableExpandFailure(e);
            }
            catch (OutOfPagesError const& e)
            {
                recordRecoverableExpandFailure(e);
            }
            catch (RemoteMemError const& e)
            {
                recordRecoverableExpandFailure(e);
            }
        }
    };

    bool repaidAllSavedTargets = true;
    auto const restoreIt = mBestEffortRestoreTargets.find(level);
    if (restoreIt != mBestEffortRestoreTargets.end() && restoreIt->second.size() == numPg)
    {
        size_t savedTotalBytes = 0;
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            auto const& pg = lvlStorage.poolGroup(pgIdx);
            for (LocalityDomainId d{0}; d < numDomains; ++d)
            {
                savedTotalBytes += pg.roundedBytesWith(restoreIt->second[pgIdx][d], tier);
            }
        }
        bool const partialRestore = levelBudget < savedTotalBytes;
        TypedVec<LocalityDomainId, TypedVec<PoolGroupIndex, SlotCount>> scaledTargetsByDomain;
        if (partialRestore)
        {
            scaledTargetsByDomain.reserve(LocalityDomainId{numDomains});
            for (LocalityDomainId d{0}; d < numDomains; ++d)
            {
                TypedVec<PoolGroupIndex, SlotCount> savedRow(numPg, 0);
                for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
                {
                    savedRow[pgIdx] = restoreIt->second[pgIdx][d];
                }
                auto const savedRatio = normalizeToRatio(lvlStorage.allMediaBytes(savedRow));
                scaledTargetsByDomain.push_back(slotCountsForLevel(level, clampedPerDomain, savedRatio));
            }
        }

        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg && expandFailure == nullptr; ++pgIdx)
        {
            if (level == kHotLevel && mFixedSlots[pgIdx].has_value())
            {
                continue;
            }
            for (LocalityDomainId localityDomainId{0}; localityDomainId < numDomains && expandFailure == nullptr;
                 ++localityDomainId)
            {
                SlotCount const savedTarget = restoreIt->second[pgIdx][localityDomainId];
                SlotCount const stepTarget = partialRestore
                    ? std::min(savedTarget, scaledTargetsByDomain[localityDomainId][pgIdx])
                    : savedTarget;
                expandToward(pgIdx, localityDomainId, stepTarget);
                if (lvlStorage.numSlots(pgIdx, localityDomainId) < savedTarget)
                {
                    repaidAllSavedTargets = false;
                }
            }
        }
        if (expandFailure == nullptr && repaidAllSavedTargets)
        {
            mBestEffortRestoreTargets.erase(restoreIt);
        }
    }

    // If all saved pre-shrink targets were restored (or none were recorded) and budget remains,
    // grow groups toward `growSlots` for requests above the prior baseline.
    if (expandFailure == nullptr && repaidAllSavedTargets && currentTotal < levelBudget)
    {
        auto const growSlots = slotCountsForLevel(level, clampedPerDomain, lvlStorage.ratioList());
        for (PoolGroupIndex pgIdx{0}; pgIdx < growSlots.size() && expandFailure == nullptr; ++pgIdx)
        {
            if (level == kHotLevel && mFixedSlots[pgIdx].has_value())
            {
                continue;
            }
            for (LocalityDomainId localityDomainId{0}; localityDomainId < numDomains && expandFailure == nullptr;
                 ++localityDomainId)
            {
                expandToward(pgIdx, localityDomainId, growSlots[pgIdx]);
            }
        }
    }
    clearGpuPool.run();
    KVCM2_REJECT_IF_POISONED();
    size_t const afterQuota = lvlStorage.roundedNumBytes(tier);
    bool const succeeded = (afterQuota <= levelBudget)
        && ((afterQuota >= requestedTotal && !anyExpandFellShort) || afterQuota > beforeQuota || grewAnySlots);
    if (succeeded)
    {
        return true;
    }
    if (expandFailure != nullptr)
    {
        std::rethrow_exception(expandFailure);
    }
    return false;
}

// ---------------------------------------------------------------------------
// adjustCacheLevel — mirrors Python _storage_manager.py::adjust_cache_level
// ---------------------------------------------------------------------------

void StorageManager::adjustCacheLevel(CacheLevel level, std::optional<size_t> newQuota,
    TypedVec<PoolGroupIndex, float> const& ratioList,
    TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> const* persistentPages)
{
    auto& lvlStorage = *mLevels.at(level).storage;
    size_t const granularity = lvlStorage.poolSizeGranularity(lvlStorage.cacheTier());
    int const numDomains = lvlStorage.numLocalityDomains();
    size_t quota;
    if (numDomains > 1)
    {
        // Slot counts and the feasibility floor are per domain. The share is taken from the
        // requested quota before any rounding, as construction does, so init and resize agree.
        size_t const requested = newQuota.value_or(lvlStorage.roundedNumBytes(lvlStorage.cacheTier()));
        quota = roundDown(requested / static_cast<size_t>(numDomains), granularity);
    }
    else
    {
        quota = newQuota.has_value() ? roundUp(newQuota.value(), granularity)
                                     : lvlStorage.roundedNumBytes(lvlStorage.cacheTier());
    }
    // Chargeable, not total: a rebalance that charged host bytes to the device budget would
    // under-size the level and evict live pages to reach it.
    size_t minQuota = minQuotaForLevel(level);
    if (quota < minQuota)
    {
        throw std::invalid_argument("Quota " + std::to_string(quota)
            + " is insufficient for min_slots constraints (requires at least " + std::to_string(minQuota) + ")");
    }
    // Rejected here rather than deeper down: a level whose address space was
    // reserved up front cannot grow past it without moving the base address,
    // and by the time a pool discovers that, some groups may already be resized.
    if (auto const maxQuota = lvlStorage.maxQuota(); maxQuota.has_value() && quota > *maxQuota)
    {
        throw std::invalid_argument("Quota " + std::to_string(quota) + " exceeds the reserved maximum of "
            + std::to_string(*maxQuota) + " for this cache level (raise the tier's max_quota)");
    }
    // Fixed hot-tier groups keep their size; only elastic groups are resized.
    auto newNumSlots = slotCountsForLevel(level, quota, ratioList);
    for (PoolGroupIndex pgIdx{0}; level == kHotLevel && pgIdx < newNumSlots.size(); ++pgIdx)
    {
        for (LocalityDomainId localityDomainId{0}; localityDomainId < numDomains; ++localityDomainId)
        {
            TLLM_CHECK_DEBUG(!mFixedSlots[pgIdx] || newNumSlots[pgIdx] == lvlStorage.numSlots(pgIdx, localityDomainId));
        }
    }

    TLLM_CHECK_DEBUG(isEvictionChainTail(level) || mUsesExplicitRouting || persistentPages == nullptr);

    // Validation succeeded and this strict resize is about to supersede the level layout.
    mBestEffortRestoreTargets.erase(level);

    // Domains are resized one at a time and a failure leaves the already resized ones at the new
    // capacity, so each (pool group, domain) pair is compared against its own current capacity:
    // a retry then only touches the pairs that are still off target.
    // Shrink first.
    for (PoolGroupIndex pgIdx{0}; pgIdx < newNumSlots.size(); ++pgIdx)
    {
        bool shrinks = false;
        for (LocalityDomainId localityDomainId{0}; localityDomainId < numDomains; ++localityDomainId)
        {
            shrinks = shrinks || newNumSlots[pgIdx] < lvlStorage.numSlots(pgIdx, localityDomainId);
        }
        // Shrinking moves or frees this group's slots. Retained copies are duplicates, so drop them rather than
        // relocate them; groups that keep or grow their size keep their copies.
        if (shrinks)
        {
            releaseRetainedCopies(level, pgIdx, numRetainedCopies(level, pgIdx));
        }
        std::vector<SharedPtr<Page>> pages;
        if (persistentPages)
            pages = (*persistentPages)[pgIdx];
        for (LocalityDomainId localityDomainId{0}; localityDomainId < numDomains; ++localityDomainId)
        {
            if (newNumSlots[pgIdx] >= lvlStorage.numSlots(pgIdx, localityDomainId))
                continue;
            if (numDomains == 1)
            {
                shrinkPoolGroup(level, pgIdx, newNumSlots[pgIdx], pages, localityDomainId);
                continue;
            }
            // The persistent list spans every domain, but each shrink only keeps its own.
            std::vector<SharedPtr<Page>> domainPages;
            for (auto const& page : pages)
            {
                if (page->localityDomainId() == std::optional<LocalityDomainId>{localityDomainId})
                    domainPages.push_back(page);
            }
            shrinkPoolGroup(level, pgIdx, newNumSlots[pgIdx], domainPages, localityDomainId);
        }
    }
    // Then expand.
    for (PoolGroupIndex pgIdx{0}; pgIdx < newNumSlots.size(); ++pgIdx)
    {
        for (LocalityDomainId localityDomainId{0}; localityDomainId < numDomains; ++localityDomainId)
        {
            if (newNumSlots[pgIdx] > lvlStorage.numSlots(pgIdx, localityDomainId))
                expandPoolGroup(level, pgIdx, newNumSlots[pgIdx], localityDomainId);
        }
    }
    if (lvlStorage.cacheTier() == CacheTier::GPU_MEM)
    {
        TLLM_CHECK_DEBUG(mGpuPhysMemAllocator);
        mGpuPhysMemAllocator->clear();
    }
}

TypedVec<PoolGroupIndex, float> StorageManager::getRatioList(CacheLevel level) const
{
    return mLevels.at(level).storage->ratioList();
}

TypedVec<LifeCycleId, float> StorageManager::ratioFromLength(
    CacheLevel level, int tokensPerBlock, int historyLength, int capacity, int beamWidth, int promptLength) const
{
    if (capacity < historyLength)
    {
        TLLM_LOG_WARNING("Bad sampling for capacity and history_length");
        capacity = historyLength;
    }

    int const numBlocks = divUp(capacity, tokensPerBlock);
    int const effBeamWidth = std::max(1, beamWidth);
    // Floors, so the block holding the prompt tail lands on the per-beam side —
    // same boundary KvCache::_appendBeams() uses.
    HalfOpenRange<BlockOrdinal> const sharedRange{0, std::min(std::max(promptLength, 0) / tokensPerBlock, numBlocks)};
    TypedVec<LifeCycleId, size_t> numBytes(numLifeCycles(), 0);
    auto const& lifeCycles = mLifeCycles.getAll();
    for (LifeCycleId lifeCycle{0}; lifeCycle < lifeCycles.size(); ++lifeCycle)
    {
        auto const poolSizes = slotSize(level, getPoolGroupIndex(level, lifeCycle));
        size_t const slotBytes = std::accumulate(poolSizes.begin(), poolSizes.end(), size_t{0});
        int numRequiredBlocks;
        if (mLifeCycles.isSsm(lifeCycle))
        {
            // One recurrent-state block per beam.
            numRequiredBlocks = effBeamWidth;
        }
        else
        {
            auto const stale = getStaleRange(lifeCycles[lifeCycle], historyLength, tokensPerBlock);
            int const nonStale = std::max(numBlocks - stale.length(), 1);
            int const nonStaleShared
                = std::min(sharedRange.length() - intersect(stale, sharedRange).length(), nonStale);
            int const nonStaleBeam = nonStale - nonStaleShared;
            numRequiredBlocks = nonStaleShared + effBeamWidth * nonStaleBeam;
        }
        numBytes[lifeCycle] = static_cast<size_t>(numRequiredBlocks) * slotBytes;
    }
    return normalizeToRatio(numBytes);
}

TypedVec<PoolGroupIndex, float> StorageManager::toPoolGroupRatio(
    CacheLevel level, TypedVec<LifeCycleId, float> const& lifeCycleRatio) const
{
    TLLM_CHECK_WITH_INFO(
        lifeCycleRatio.size() == numLifeCycles(), "Lifecycle ratio length must match the number of lifecycles");
    TypedVec<PoolGroupIndex, float> poolGroupRatio(numPoolGroups(level), 0.0F);
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        poolGroupRatio[getPoolGroupIndex(level, lifeCycle)] += lifeCycleRatio[lifeCycle];
    }
    return normalizeToRatio(poolGroupRatio);
}

TypedVec<PoolGroupIndex, float> StorageManager::coldPoolGroupRatioFromBatch(
    CacheLevel level, BatchDesc const& batch, int tokensPerBlock) const
{
    auto const numSlots = typicalSlotsForBatch(batch, tokensPerBlock, mSwaScratchReuse);
    TypedVec<PoolGroupIndex, double> weights(numPoolGroups(level), 0.0);
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        PoolGroupIndex const pgIdx = getPoolGroupIndex(level, lifeCycle);
        auto const sizes = slotSize(level, pgIdx);
        // At least one slot each, so every group gets the positive share ratioToSlotCountList requires.
        weights[pgIdx] += static_cast<double>(std::max(numSlots[lifeCycle], SlotCount{1}))
            * static_cast<double>(std::accumulate(sizes.begin(), sizes.end(), size_t{0}));
    }
    return normalizeToRatio(weights);
}

TypedVec<PoolGroupIndex, float> StorageManager::projectPoolGroupRatio(
    CacheLevel srcLevel, CacheLevel dstLevel, TypedVec<LifeCycleId, float> const& srcLifeCycleRatio) const
{
    TLLM_CHECK_WITH_INFO(
        srcLifeCycleRatio.size() == numLifeCycles(), "Lifecycle ratio length must match the number of lifecycles");
    TypedVec<PoolGroupIndex, double> dstPoolGroupWeights(numPoolGroups(dstLevel), 0.0);
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        auto bytesPerSlot = [&](CacheLevel level)
        {
            auto const sizes = slotSize(level, getPoolGroupIndex(level, lifeCycle));
            return std::accumulate(sizes.begin(), sizes.end(), size_t{0});
        };
        size_t const srcBytesPerSlot = bytesPerSlot(srcLevel);
        size_t const dstBytesPerSlot = bytesPerSlot(dstLevel);
        TLLM_CHECK_WITH_INFO(srcBytesPerSlot > 0 && dstBytesPerSlot > 0, "Cache slot size must be positive");
        dstPoolGroupWeights[getPoolGroupIndex(dstLevel, lifeCycle)] += static_cast<double>(srcLifeCycleRatio[lifeCycle])
            * static_cast<double>(dstBytesPerSlot) / static_cast<double>(srcBytesPerSlot);
    }
    return normalizeToRatio(dstPoolGroupWeights);
}

TypedVec<LifeCycleId, SlotCount> StorageManager::typicalSlotsForBatch(
    BatchDesc const& batch, int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse) const
{
    auto numSlots = computeSlotsForBatch(batch, tokensPerBlock, swaScratchReuse);
    // A soft preference, not a feasibility floor: keep one optional endpoint
    // per typical request in addition to its private working pages.
    for (auto const& [lc, lifeCycle] : mLifeCycles)
    {
        if (reusePolicy(lifeCycle) == ReusePolicy::OPTIONAL)
        {
            numSlots[lc] += slotCountValueFromSize(batch.kvCaches.size());
        }
    }
    return numSlots;
}

// ---------------------------------------------------------------------------
// computeSlotsFromConstraints
// ---------------------------------------------------------------------------

TypedVec<LifeCycleId, SlotCount> StorageManager::computeSlotsFromConstraints(std::vector<BatchDesc> const& constraints,
    int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse, float maxUtilForResume) const
{
    TLLM_CHECK_WITH_INFO(maxUtilForResume > 0.0F && maxUtilForResume <= 1.0F, "max_util_for_resume must be in (0, 1]");
    // All returned elements are positive. Constraint-derived floors include headroom
    // for the utilization gate checked by KvCache::resume.
    TypedVec<LifeCycleId, SlotCount> maxSlots(numLifeCycles(), 0);

    auto swaFloorBlocks = [tokensPerBlock](AttnLifeCycle const& lc) -> int
    {
        int window = *lc.windowSize;
        // Handle oscillation of slot count required by SWA while the window slides.
        return lc.numSinkBlocks + (window + tokensPerBlock - 2) / tokensPerBlock + 1;
    };

    // Full-attention lifecycles share the largest SWA floor: all attention
    // lifecycles see the same seq_len, so this is a valid lower bound.
    int floorNumBlocks = 1;
    for (auto const& [lcId, attn] : mLifeCycles.attentionLifeCycles())
    {
        if (attn->windowSize.has_value())
            floorNumBlocks = std::max(floorNumBlocks, swaFloorBlocks(*attn));
    }
    for (auto const& [lcIdx, lc] : mLifeCycles)
    {
        auto const* attn = std::get_if<AttnLifeCycle>(&lc);
        if (attn == nullptr)
        {
            // SSM / non-attention: 1 slot floor per life cycle.
            maxSlots[lcIdx] = 1;
        }
        else if (attn->windowSize.has_value())
        {
            maxSlots[lcIdx] = swaFloorBlocks(*attn);
        }
        else
        {
            maxSlots[lcIdx] = floorNumBlocks;
        }
    }
    for (auto const& batch : constraints)
    {
        auto slots = computeSlotsForBatch(batch, tokensPerBlock, swaScratchReuse);
        for (LifeCycleId lifeCycle{0}; lifeCycle < slots.size(); ++lifeCycle)
        {
            auto const scaledSlots = static_cast<SlotCount>(
                std::ceil(static_cast<double>(slots[lifeCycle]) / static_cast<double>(maxUtilForResume)));
            maxSlots[lifeCycle] = std::max(maxSlots[lifeCycle], scaledSlots);
        }
    }
    return maxSlots;
}

TypedVec<PoolGroupIndex, SlotCount> StorageManager::computePoolGroupMinSlotsFromConstraints(
    std::vector<BatchDesc> const& constraints, int tokensPerBlock,
    std::optional<SwaScratchReuseConfig> const& swaScratchReuse, float maxUtilForResume) const
{
    auto const lifeCycleFloors = computeSlotsFromConstraints({}, tokensPerBlock, swaScratchReuse, maxUtilForResume);
    TypedVec<PoolGroupIndex, SlotCount> maxSlots(numPoolGroups(kHotLevel), 0);
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        maxSlots[getPoolGroupIndex(kHotLevel, lifeCycle)] += lifeCycleFloors[lifeCycle];
    }

    for (auto const& batch : constraints)
    {
        auto const slots = computePoolGroupSlotsForBatch(batch, tokensPerBlock, swaScratchReuse);
        for (PoolGroupIndex poolGroup{0}; poolGroup < slots.size(); ++poolGroup)
        {
            auto const scaledSlots = static_cast<SlotCount>(
                std::ceil(static_cast<double>(slots[poolGroup]) / static_cast<double>(maxUtilForResume)));
            maxSlots[poolGroup] = std::max(maxSlots[poolGroup], scaledSlots);
        }
    }
    return maxSlots;
}

// ---------------------------------------------------------------------------
// computeSlotsForBatch
// ---------------------------------------------------------------------------

TypedVec<LifeCycleId, SlotCount> StorageManager::computeSlotsForBatch(
    BatchDesc const& batch, int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse) const
{
    TypedVec<LifeCycleId, SlotCount> numSlots(numLifeCycles(), 0);
    int sysBlocks = batch.systemPromptLength / tokensPerBlock;

    for (auto const& [lcIdx, lc] : mLifeCycles)
    {
        if (mLifeCycles.isSsm(lcIdx))
        {
            // SSM: one dedicated block per request per beam, never shared.
            // _appendBeams() gives every beam its own recurrent-state slot.
            size_t ssmBlocks = 0;
            for (auto const& kv : batch.kvCaches)
            {
                ssmBlocks += static_cast<size_t>(std::max(1, kv.beamWidth));
            }
            numSlots[lcIdx] += slotCountValueFromSize(ssmBlocks);
            continue;
        }
        // Shared sys blocks (counted once): union of non-stale sys blocks across all requests.
        HalfOpenRange<BlockOrdinal> sysRange{0, sysBlocks};
        HalfOpenRange<BlockOrdinal> staleIntersection = sysRange;
        for (auto const& kv : batch.kvCaches)
        {
            auto stale = getStaleRange(lc, kv.historyLength, tokensPerBlock);
            staleIntersection = intersect(staleIntersection, stale);
        }
        numSlots[lcIdx] += sysBlocks - staleIntersection.length();

        // Per-request unique blocks (excluding shared sys blocks already counted above).
        for (auto const& kv : batch.kvCaches)
        {
            int totalBlocks = divUp(kv.capacity, tokensPerBlock);
            auto stale = getStaleRange(lc, kv.historyLength, tokensPerBlock);
            int nonStale = totalBlocks - stale.length();
            int nonStaleSys = sysBlocks - intersect(stale, sysRange).length();
            int uniqueNonStale = std::max(0, nonStale - nonStaleSys);

            // Split into the prefix the beams share and the tail each beam owns.
            // The block holding the prompt tail is itself per-beam, so the
            // boundary floors rather than rounds up — this matches
            // _appendBeams()'s firstGenerationBlock exactly.
            int const beamWidth = std::max(1, kv.beamWidth);
            HalfOpenRange<BlockOrdinal> const sharedRange{0, std::min(kv.promptLength / tokensPerBlock, totalBlocks)};
            int const nonStaleShared = sharedRange.length() - intersect(stale, sharedRange).length();
            int const uniqueShared = std::min(std::max(0, nonStaleShared - nonStaleSys), uniqueNonStale);
            int const uniqueBeam = uniqueNonStale - uniqueShared;

            if (swaScratchReuse.has_value())
            {
                auto scratch = computeScratchRange(
                    lc, kv.historyLength, kv.capacity, tokensPerBlock, swaScratchReuse->maxRewindLen);
                int numScratch = scratch.length();
                // Scratch blocks are input blocks, so they sit in the per-beam
                // tail; only a conservative remainder can reach the shared prefix.
                int const scratchBeam = std::min(numScratch, uniqueBeam);
                int const scratchShared = std::min(numScratch - scratchBeam, uniqueShared);
                // Scratch blocks share coalesced slots: actual slots = ceil(numScratch * fracMax).
                numSlots[lcIdx] += (uniqueShared - scratchShared) + mSlotUtilFracMax[lcIdx].ceilMul(scratchShared)
                    + beamWidth * ((uniqueBeam - scratchBeam) + mSlotUtilFracMax[lcIdx].ceilMul(scratchBeam));
            }
            else
            {
                numSlots[lcIdx] += uniqueShared + beamWidth * uniqueBeam;
            }
        }
    }
    return numSlots;
}

// ---------------------------------------------------------------------------
// computePoolGroupSlotsForBatch
// ---------------------------------------------------------------------------

TypedVec<PoolGroupIndex, SlotCount> StorageManager::computePoolGroupSlotsForBatch(
    BatchDesc const& batch, int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse) const
{
    auto const slotsByLifeCycle = computeSlotsForBatch(batch, tokensPerBlock, swaScratchReuse);
    TypedVec<PoolGroupIndex, SlotCount> numSlots(numPoolGroups(kHotLevel), 0);
    for (LifeCycleId lifeCycle{0}; lifeCycle < slotsByLifeCycle.size(); ++lifeCycle)
    {
        numSlots[getPoolGroupIndex(kHotLevel, lifeCycle)] += slotsByLifeCycle[lifeCycle];
    }
    return numSlots;
}

// ---------------------------------------------------------------------------
// slotsToBytes
// ---------------------------------------------------------------------------

TypedVec<LifeCycleId, size_t> StorageManager::slotsToBytes(TypedVec<LifeCycleId, SlotCount> const& numSlots,
    size_t deviceGranularity, TypedVec<PoolGroupIndex, std::vector<PoolIndex>> const& sparsePools) const
{
    TypedVec<LifeCycleId, size_t> numBytes(numLifeCycles(), 0);
    for (LifeCycleId lifeCycle{0}; lifeCycle < numSlots.size(); ++lifeCycle)
    {
        auto const poolGroup = getPoolGroupIndex(kHotLevel, lifeCycle);
        auto const& sparse = sparsePools.at(poolGroup);
        auto const& sizes = slotSize(kHotLevel, poolGroup);
        for (PoolIndex pool{0}; pool < sizes.size(); ++pool)
        {
            auto const medium
                = std::ranges::find(sparse, pool) == sparse.end() ? CacheTier::GPU_MEM : CacheTier::HOST_MEM;
            numBytes[lifeCycle] += roundUp(
                slotCountToSizeT(numSlots[lifeCycle]) * sizes[pool], hotPoolSizeGranularity(medium, deviceGranularity));
        }
    }
    return numBytes;
}

// ---------------------------------------------------------------------------
// computeSlotCountForLevel
// ---------------------------------------------------------------------------

TypedVec<PoolGroupIndex, SlotCount> StorageManager::computeSlotCountForLevel(CacheTierConfig const& tierConfig,
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
    TypedVec<PoolGroupIndex, float> const& ratio, TypedVec<PoolGroupIndex, SlotCount> const& minSlots,
    size_t gpuPhysMemSize, std::optional<SecondaryPoolBudget> const& secondBudget, FixedSlotCounts const& fixedSlots,
    int numLocalityDomains)
{
    size_t quota = cacheTierQuota(tierConfig);
    size_t const granularity = tierCommitUnit(tierConfig, gpuPhysMemSize);
    if (cacheTierOf(tierConfig) == CacheTier::GPU_MEM && numLocalityDomains > 1)
    {
        // Each domain rounds its own backing up to the granularity, so the slot count is sized
        // per domain from an equal share of the quota rather than split after sizing.
        quota = roundDown(quota / static_cast<size_t>(numLocalityDomains), granularity);
    }
    quota = std::max(minQuotaForLevel(slotSizeLists, granularity, minSlots, secondBudget), roundUp(quota, granularity));
    return CacheLevelStorage::ratioToSlotCountList(
        quota, slotSizeLists, ratio, granularity, minSlots, secondBudget, fixedSlots);
}

//! Host-backed pools round to HostMem::sizeGranularity(), not to the device granularity, so the
//! budget is counted in that grain: charging them in device grains would over-count every
//! pool of every group by up to one device grain.
std::optional<SecondaryPoolBudget> StorageManager::_secondaryBudget(CacheLevelStorage const& level) const
{
    auto const medium = level.secondaryMedium();
    if (!medium.has_value())
    {
        // Nothing here sits outside what this level's quota pays for.
        return std::nullopt;
    }
    return _secondaryBudget(level.poolsOfMedium(*medium), level.poolSizeGranularity(*medium), mHostSparsePoolQuota);
}

std::optional<SecondaryPoolBudget> StorageManager::_secondaryBudget(
    TypedVec<PoolGroupIndex, std::vector<PoolIndex>> secondaryPools, size_t granularity, std::optional<size_t> quota)
{
    // Returned whenever the level has such a pool, bounded or not: the allocator needs to
    // know which pools this level's quota does not pay for before it needs to know whether
    // anything limits them. Only `quota` carries the latter.
    if (std::ranges::none_of(secondaryPools, [](auto const& pools) { return !pools.empty(); }))
    {
        return std::nullopt;
    }
    SecondaryPoolBudget budget;
    budget.quota = quota;
    budget.granularity = granularity;
    budget.pools = std::move(secondaryPools);
    return budget;
}

size_t StorageManager::tierCommitUnit(CacheTierConfig const& tierConfig, size_t gpuPhysMemSize)
{
    // Every GPU level shares one allocator, whose unit was derived from the hot
    // level's quota. A cold GPU level must report that unit rather than one
    // recomputed from its own quota, which is smaller and would not match the
    // chunks the allocator actually hands out.
    return cacheTierOf(tierConfig) == CacheTier::GPU_MEM
        ? gpuPhysMemSize
        : tierAllocationGranularity(cacheTierOf(tierConfig), cacheTierQuota(tierConfig));
}

HostMemBackingOptions StorageManager::tierBackingOptions(
    CacheTierConfig const& tierConfig, size_t gpuPhysMemSize, HostMemBackingConfig const& backing)
{
    HostMemBackingOptions options;
    if (auto const* host = std::get_if<HostCacheTierConfig>(&tierConfig))
    {
        // The tier's deprecated flag can only make the placement stricter.
        options.allowRemoteNumaFallback = backing.allowRemoteNumaFallback && host->allowRemoteNumaFallback;
        options.numaNode = backing.numaNode;
    }
    return options;
}

// ---------------------------------------------------------------------------
// minQuotaForLevel
// ---------------------------------------------------------------------------

TypedVec<PoolGroupIndex, SlotCount> StorageManager::levelMinSlots(CacheLevel level) const
{
    TypedVec<PoolGroupIndex, SlotCount> minSlots(formatLayout(level).slotDescList.size(), SlotCount{1});
    for (PoolGroupIndex pgIdx{0}; pgIdx < minSlots.size(); ++pgIdx)
    {
        if (!supportsPoolGroup(level, pgIdx))
        {
            minSlots[pgIdx] = 0;
        }
    }
    return minSlots;
}

FixedSlotCounts StorageManager::levelFixedSlots(CacheLevel level) const
{
    auto const& skipped = mSkippedPoolGroups.at(level);
    FixedSlotCounts fixed;
    for (PoolGroupIndex pgIdx{0}; pgIdx < skipped.size(); ++pgIdx)
    {
        fixed.push_back(skipped[pgIdx] ? std::optional<SlotCount>{0} : std::nullopt);
    }
    return fixed;
}

TypedVec<PoolGroupIndex, SlotCount> StorageManager::_minSlotsFor(CacheLevel level) const
{
    return level == kHotLevel ? mHotMinSlots : levelMinSlots(level);
}

size_t StorageManager::minQuotaForLevel(CacheLevel level) const
{
    auto const& storage = *mLevels.at(level).storage;
    return minQuotaForLevel(storage.slotSizeLists(), storage.poolSizeGranularity(storage.cacheTier()),
        _minSlotsFor(level), _secondaryBudget(storage));
}

TypedVec<PoolGroupIndex, SlotCount> StorageManager::slotCountsForLevel(
    CacheLevel level, size_t quota, TypedVec<PoolGroupIndex, float> const& ratio) const
{
    auto const& storage = *mLevels.at(level).storage;
    return CacheLevelStorage::ratioToSlotCountList(quota, storage.slotSizeLists(), ratio,
        storage.poolSizeGranularity(storage.cacheTier()), _minSlotsFor(level), _secondaryBudget(storage),
        level == kHotLevel ? mFixedSlots : levelFixedSlots(level));
}

size_t StorageManager::minQuotaForLevel(TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
    size_t granularity, TypedVec<PoolGroupIndex, SlotCount> const& minSlots,
    std::optional<SecondaryPoolBudget> const& secondBudget)
{
    auto const pools = CacheLevelStorage::poolsPaidByQuota(slotSizeLists, secondBudget);
    size_t total = 0;
    for (PoolGroupIndex pgIdx{0}; pgIdx < slotSizeLists.size(); ++pgIdx)
    {
        // Only the pools this quota pays for: a sparse pool's floor is charged to the host
        // budget instead, and counting it here would inflate the device quota's own.
        for (PoolIndex poolIdx : pools[pgIdx])
        {
            total += roundUp(slotCountToSizeT(minSlots[pgIdx]) * slotSizeLists[pgIdx][poolIdx], granularity);
        }
    }
    return total;
}

// ---------------------------------------------------------------------------
// constrainPoolGroupRatio
// ---------------------------------------------------------------------------

TypedVec<PoolGroupIndex, float> StorageManager::constrainPoolGroupRatio(
    TypedVec<PoolGroupIndex, float> const& ratio) const
{
    auto& gpuStorage = *mLevels[kHotLevel].storage;
    // Fixed groups enter at their fixed slot count, so their target matches their current share and never
    // requests an adjustment.
    auto slotCountList = slotCountsForLevel(kHotLevel, gpuStorage.roundedNumBytes(gpuStorage.cacheTier()), ratio);
    // All-bytes, each medium in its own grain -- the same measure ratioList() reports, so
    // the target this derives and the layout a rebalance then achieves are comparable. They
    // have to be: _needAdjustment treats this as a prediction of the allocator's own output
    // and re-fires until the two agree.
    return normalizeToRatio(gpuStorage.allMediaBytes(slotCountList));
}

EvictionLock::~EvictionLock() noexcept
{
    if (!mPages.empty())
    {
        KVCM2_POISON_ON_EXCEPT([this]() { unlock(); });
    }
}

void EvictionLock::lock(SharedPtr<Page> page)
{
    if (page && page->scheduledForEviction())
    {
        mStorage.excludeFromEviction(*page);
        mPages.push_back(std::move(page));
    }
}

void EvictionLock::unlock()
{
    for (auto const& page : mPages)
    {
        if (page->hasValidSlot() && !page->scheduledForEviction() && mStorage.isEvictable(*page))
        {
            mStorage.scheduleForEviction(*page);
        }
    }
    mPages.clear();
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
