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
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/copyEngine.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/kvCache.h"
#include "kv_cache_manager_v2/page.h"
#include "kv_cache_manager_v2/stagingBuffer.h"
#include "kv_cache_manager_v2/utils/hostMem.h"
#include "kv_cache_manager_v2/utils/math.h"
#include "tensorrt_llm/common/logger.h"

#include "tensorrt_llm/common/assert.h"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// The lent slots (see borrowExternal). While HELD, `holder` owns the page; queued for eviction, the
// eviction list owns it and `page` only watches it, so an eviction destroys it (~ExternalPage then
// records the tag in `revoked`).
struct StorageManager::ExternalTable
{
    struct Entry
    {
        WeakPtr<ExternalPage> page;
        SharedPtr<PageHolder> holder;
        LifeCycleId lifeCycle;
    };

    std::unordered_map<uint64_t, Entry> entries;
    std::vector<uint64_t> revoked;
    uint64_t nextTag{1};

    // Generation words per pool group (externalGenerations): one per slot.
    struct Generations
    {
        std::unique_ptr<std::atomic<uint64_t>[]> words;
        int64_t count{0};
    };

    std::unordered_map<int, Generations> generations;

    void bump(PoolGroupIndex pgIdx, SlotId slot)
    {
        auto it = generations.find(pgIdx.value());
        if (it != generations.end() && slot.value() >= 0 && static_cast<int64_t>(slot.value()) < it->second.count)
        {
            it->second.words[slot.value()].fetch_add(1, std::memory_order_release);
        }
    }
};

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
    TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, PooledPhysMemAllocator* gpuPhysMemAllocator)
    : cacheLevel(cl)
    , cacheTier(CacheTier(tierConfig.index()))
    , controller(lifeCycleGrouping, cl)
{
    TLLM_CHECK((cacheTier == CacheTier::GPU_MEM) == (gpuPhysMemAllocator != nullptr));
    storage = createCacheLevelStorage(tierConfig, slotDescList, slotCountList, gpuPhysMemAllocator);
}

size_t gpuPhysMemSize(size_t quota, int maxExponent) noexcept
{
    constexpr size_t kPageSize = 2ULL << 20;
    // Guard std::log2(0): below 1 GiB the integer ratio is 0 and the piece is one 2 MiB page.
    size_t const ratio = quota / (kPageSize * 512);
    int const exponent = ratio == 0 ? 0 : std::min(maxExponent, static_cast<int>(std::log2(ratio)));
    return kPageSize << exponent;
}

int gpuPhysMemMaxExponent()
{
    static int const exponent = []()
    {
        char const* value = std::getenv("TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB");
        if (value == nullptr || value[0] == '\0')
        {
            return 4; // 32 MiB
        }
        char* end = nullptr;
        long const mib = std::strtol(value, &end, 10);
        bool const digits = std::isdigit(static_cast<unsigned char>(value[0])) != 0 && *end == '\0';
        TLLM_CHECK_WITH_INFO(digits && mib >= 2 && mib <= 512 && (mib & (mib - 1)) == 0,
            "TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB must be a power of two from 2 to 512, got \"%s\"", value);
        int e = 0;
        while ((2L << e) < mib)
        {
            ++e;
        }
        return e;
    }();
    return exponent;
}

size_t CacheLevelManager::cacheTierGranularity(CacheTier tier, size_t quota)
{
    switch (tier)
    {
    case CacheTier::GPU_MEM: return gpuPhysMemSize(quota, gpuPhysMemMaxExponent());
    case CacheTier::HOST_MEM: return HostMem::kAlignment; // 4 KiB
    case CacheTier::DISK: return size_t{2} << 20;         // DiskCacheLevelStorage::POOL_SIZE_GRANULARITY
    default: throw std::invalid_argument("Invalid cache tier");
    }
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

void sortFallenPagesByPriority(TypedVec<LifeCycleId, std::deque<SharedPtr<Page>>>& fallenPages)
{
    for (auto& pages : fallenPages)
    {
        std::stable_sort(
            pages.begin(), pages.end(), [](auto const& lhs, auto const& rhs) { return lhs->priority < rhs->priority; });
    }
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
        detail::copyPageIndicesToDevice(
            static_cast<CUdeviceptr>(device.address()), pageIndices + offset, chunkPages, stream);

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
    float maxUtilForResume)
    : mLifeCycles(lifeCycles)
    , mEventSink(std::move(eventSink))
    , mHotPoolGroupMapping(config.lifeCycleGrouping())
    , mSwaScratchReuse(std::move(swaScratchReuse))
    , mCustomColdPageCodec(coldPageCodec != nullptr)
    , mColdPageCodec(coldPageCodec ? std::move(coldPageCodec) : createDefaultKvCacheColdPageCodec())
{
    for (CacheLevel level{0}; level < config.cacheTiers.size(); ++level)
    {
        auto const* host = std::get_if<HostCacheTierConfig>(&config.cacheTiers[level]);
        if (host != nullptr && host->isRemote())
        {
            TLLM_CHECK_WITH_INFO(!mRemoteHostLevel.has_value(), "At most one remote host tier is supported");
            mRemoteHostLevel = level;
        }
    }
    // The remote host tier holds lossless pages only: a cold-page codec (for example NVFP4 cold pages) is refused,
    // whatever it is. Without a codec argument the default lossless codec is used.
    TLLM_CHECK_WITH_INFO(!mRemoteHostLevel.has_value() || !mCustomColdPageCodec,
        "The remote host tier cannot be combined with a cold-page codec");
    std::optional<StoreTierConfig> storeConfig;
    for (CacheLevel level{0}; level < config.cacheTiers.size(); ++level)
    {
        auto const* disk = std::get_if<DiskCacheTierConfig>(&config.cacheTiers[level]);
        if (disk != nullptr && disk->isStore())
        {
            TLLM_CHECK_WITH_INFO(!mStoreLevel.has_value(), "At most one store tier is supported");
            mStoreLevel = level;
            storeConfig = disk->store;
        }
    }
    TLLM_CHECK_WITH_INFO(!mStoreLevel.has_value() || !mRemoteHostLevel.has_value(),
        "The remote host tier and the store tier are mutually exclusive");
    // Like the remote host tier, the store tier holds lossless pages only.
    TLLM_CHECK_WITH_INFO(
        !mStoreLevel.has_value() || !mCustomColdPageCodec, "The store tier cannot be combined with a cold-page codec");
    IKvCacheColdPageCodec& codec = *mColdPageCodec;
    mLayerToLifeCycleIds = config.layerToLifeCycleIds();
    mSlotToPageIndices = computeSlotToPageIndices(config);
    mBufferAttr = config.bufferAttributes();
    // The hot tier is registered up front; the cold tiers follow once the codec has told us
    // their page sizes. Nothing may read a cold level before then.
    TLLM_CHECK(appendLevelSlotDescList(config.slotDescList) == kHotLevel);

    // Compute layer attributes and slot utilization fractions for scratch support.
    mLayerAttributes = config.layerAttributes();
    mSlotUtilFracMax.resize(lifeCycles.size(), Rational{0, 1});
    for (auto const& [layerId, layerAttr] : mLayerAttributes)
    {
        LifeCycleId const lcIdx = layerAttr.lifeCycleId;
        if (layerAttr.slotUtilFracMax > mSlotUtilFracMax[lcIdx])
        {
            mSlotUtilFracMax[lcIdx] = layerAttr.slotUtilFracMax;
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
    bool const needsPageStaging = config.cacheTiers.size() > CacheLevel{1}
        && std::any_of(config.cacheTiers.begin() + 1, config.cacheTiers.end(),
            [](CacheTierConfig const& tierConfig) { return !isGpuAccessibleMemory(cacheTierOf(tierConfig)); });
    TLLM_CHECK_DEBUG_WITH_INFO(
        std::holds_alternative<GpuCacheTierConfig>(config.cacheTiers[kHotLevel]), "First cache tier must be GPU");

    // Compute slot size lists for all pool groups.
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> slotSizeLists;
    slotSizeLists.reserve(hotSlotDescList.size());
    for (auto const& sd : hotSlotDescList)
    {
        slotSizeLists.push_back(sd.slotSizeList());
    }

    size_t const gpuQuota = cacheTierQuota(config.cacheTiers[kHotLevel]);
    mGpuPhysMemAllocator = std::make_unique<PooledPhysMemAllocator>(
        CacheLevelManager::cacheTierGranularity(CacheTier::GPU_MEM, gpuQuota));
    size_t const gpuGranularity = mGpuPhysMemAllocator->physMemSize();

    // Constraints are hot-level feasibility floors. They are scaled by
    // 1/maxUtilForResume because KvCache::resume rejects a pool group above that
    // utilization. Other levels need only the structural one-slot floor.
    mMinSlots
        = computePoolGroupMinSlotsFromConstraints(constraints, tokensPerBlock, mSwaScratchReuse, maxUtilForResume);

    // Derive hot-tier lifecycle byte weights. Cold initialization preserves the slot-count proportions implied by
    // those weights while accounting for the cold representation's page sizes.
    TypedVec<LifeCycleId, float> lifeCycleRatio;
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
        lifeCycleRatio = ratioFromBatch(*typicalBatch, tokensPerBlock, mSwaScratchReuse, gpuGranularity);
    }
    else if (!constraints.empty())
    {
        auto lifeCycleSlots
            = computeSlotsFromConstraints(constraints, tokensPerBlock, mSwaScratchReuse, maxUtilForResume);
        lifeCycleRatio = normalizeToRatio(slotsToBytes(lifeCycleSlots, gpuGranularity));
    }
    else
    {
        // Fallback: average history length 2048.
        BatchDesc fallback;
        fallback.kvCaches.push_back(KVCacheDesc{2049, 2048});
        lifeCycleRatio = ratioFromBatch(fallback, tokensPerBlock, mSwaScratchReuse, gpuGranularity);
    }

    auto const hotRatio = toPoolGroupRatio(kHotLevel, lifeCycleRatio);

    mLevels.reserve(config.cacheTiers.size());

    auto gpuSlotCounts = computeSlotCountForLevel(config.cacheTiers[kHotLevel], slotSizeLists, hotRatio, mMinSlots);
    mLevels.emplace_back(lifeCycleGrouping(kHotLevel), kHotLevel, config.cacheTiers[kHotLevel], slotDescList(kHotLevel),
        gpuSlotCounts, mGpuPhysMemAllocator.get());

    auto const gpuDescs = poolGroupDescs();
    TLLM_CHECK_WITH_INFO(
        codec.configure(gpuDescs.raw().data(), gpuDescs.size()), "Cold-page codec configuration failed");

    TypedVec<LifeCycleId, size_t> coldPageBytesByLifeCycle(numLifeCycles());
    size_t maxColdPageBytes = 0;
    mBatchingLayerGroupIds.resize(numLifeCycles());
    mPageIndexLocations.resize(numLifeCycles());
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        size_t const coldPageBytes = codec.queryColdPageBytes(lifeCycle);
        TLLM_CHECK_WITH_INFO(coldPageBytes > 0, "Cold-page codec returned an invalid page size");
        coldPageBytesByLifeCycle[lifeCycle] = coldPageBytes;
        maxColdPageBytes = std::max(maxColdPageBytes, coldPageBytes);

        LayerGroupId const batchingLayerGroupId = codec.getBatchingLayerGroupId(lifeCycle);
        TLLM_CHECK_WITH_INFO(batchingLayerGroupId.value() >= 0 && batchingLayerGroupId < numLifeCycles()
                && batchingLayerGroupId <= lifeCycle,
            "Cold-page codec returned an invalid batching layer-group ID");
        TLLM_CHECK_WITH_INFO(
            getPoolGroupIndex(kHotLevel, batchingLayerGroupId) == getPoolGroupIndex(kHotLevel, lifeCycle),
            "Cold-page codec batching class spans hot pool groups");
        mBatchingLayerGroupIds[lifeCycle] = batchingLayerGroupId;

        PageIndexLocation const pageIndexLocation = codec.queryPageIndexLocation(lifeCycle);
        TLLM_CHECK_WITH_INFO(
            pageIndexLocation == PageIndexLocation::kHost || pageIndexLocation == PageIndexLocation::kDevice,
            "Cold-page codec returned an invalid page-index location");
        mPageIndexLocations[lifeCycle] = pageIndexLocation;
    }

    size_t pageStagingBytes = 0;
    if (needsPageStaging)
    {
        TLLM_CHECK_WITH_INFO(maxColdPageBytes <= std::numeric_limits<size_t>::max() / kPageStagingDepth,
            "Cold-page staging size overflow");
        pageStagingBytes = std::max(kDefaultPageStagingBytes, kPageStagingDepth * maxColdPageBytes);
        if (storeConfig.has_value() && storeConfig->stagingBytes != 0)
        {
            TLLM_CHECK_WITH_INFO(storeConfig->stagingBytes >= maxColdPageBytes,
                "Store tier staging of %zu bytes cannot hold one cold page of %zu bytes", storeConfig->stagingBytes,
                maxColdPageBytes);
            pageStagingBytes = storeConfig->stagingBytes;
        }
    }

    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        LayerGroupId const batchingLayerGroupId = mBatchingLayerGroupIds[lifeCycle];
        TLLM_CHECK_WITH_INFO(mBatchingLayerGroupIds[batchingLayerGroupId] == batchingLayerGroupId
                && coldPageBytesByLifeCycle[batchingLayerGroupId] == coldPageBytesByLifeCycle[lifeCycle]
                && mPageIndexLocations[batchingLayerGroupId] == mPageIndexLocations[lifeCycle],
            "Cold-page codec batching class is inconsistent");
    }

    bool const needsIndexStaging = std::any_of(mPageIndexLocations.begin(), mPageIndexLocations.end(),
        [](PageIndexLocation location) { return location == PageIndexLocation::kDevice; });
    if (needsIndexStaging)
    {
        mIndexStagingManager = std::make_unique<StagingBufferManager>(kIndexStagingBytes, StagingBufferMemory::kDevice);
    }

    TypedVec<LifeCycleId, PoolGroupIndex> coldGrouping(numLifeCycles());
    TypedVec<PoolGroupIndex, SlotDesc> coldSlotDescList;
    std::map<size_t, PoolGroupIndex> coldGroupByPageBytes;
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        size_t const coldPageBytes = coldPageBytesByLifeCycle[lifeCycle];
        auto [it, inserted] = coldGroupByPageBytes.emplace(
            coldPageBytes, PoolGroupIndex{static_cast<int>(coldSlotDescList.size().value())});
        PoolGroupIndex const coldPgIdx = it->second;
        if (inserted)
        {
            coldSlotDescList.push_back(SlotDesc{});
        }
        coldGrouping[lifeCycle] = coldPgIdx;

        SlotDescVariant variant;
        variant.lifeCycleId = lifeCycle;
        variant.coalescedBuffers.push_back(
            CoalescedBuffer{coldPageBytes, std::vector<BufferId>{BufferId{-1, "__cold_page__"}}});
        coldSlotDescList[coldPgIdx].variants.push_back(std::move(variant));
    }

    TypedVec<PoolGroupIndex, SlotCount> coldMinSlots(coldSlotDescList.size(), 1);

    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> coldSlotSizeLists;
    coldSlotSizeLists.reserve(coldSlotDescList.size());
    for (auto const& desc : coldSlotDescList)
    {
        auto sizes = desc.slotSizeList();
        TLLM_CHECK_WITH_INFO(sizes.size() == PoolIndex{1}, "Cold pool groups must contain exactly one pool");
        coldSlotSizeLists.push_back(std::move(sizes));
    }

    mColdPoolGroupMapping = LifeCyclePoolGroupMapping(std::move(coldGrouping));

    for (CacheLevel level{1}; level < config.cacheTiers.size(); ++level)
    {
        TLLM_CHECK(appendLevelSlotDescList(coldSlotDescList) == level);
        auto const coldRatio = projectPoolGroupRatio(kHotLevel, level, lifeCycleRatio);
        auto slotCounts
            = computeSlotCountForLevel(config.cacheTiers[level], coldSlotSizeLists, coldRatio, coldMinSlots);
        auto* gpuPhysMemAllocator
            = cacheTierOf(config.cacheTiers[level]) == CacheTier::GPU_MEM ? mGpuPhysMemAllocator.get() : nullptr;
        mLevels.emplace_back(lifeCycleGrouping(level), level, config.cacheTiers[level], slotDescList(level), slotCounts,
            gpuPhysMemAllocator);
    }

    for (CacheLevel level{0}; level < mLevels.size(); ++level)
    {
        TLLM_CHECK_DEBUG(numPoolGroups(level) == mLevels[level].storage->numPoolGroups());
        TLLM_CHECK_DEBUG(numPoolGroups(level) == poolGroupMapping(level).numPoolGroups());
    }

    if (needsPageStaging)
    {
        mPageStagingManager
            = std::make_unique<StagingBufferManager>(pageStagingBytes, StagingBufferMemory::kPinnedHost);
    }

    mCopyEngine = std::make_unique<CopyEngine>(mPageStagingManager.get());

    if (mRemoteHostLevel.has_value())
    {
        // Snapshot the fixed facts of the remote level, so the lock-free stats never touch mLevels (cleared by
        // destroy()).
        auto const& remote = static_cast<RemoteHostCacheLevelStorage const&>(*mLevels.at(*mRemoteHostLevel).storage);
        mRemoteLentBytes = remote.lentBytes();
        mRemoteNumChunks = remote.numChunks();
        mRemoteAddressRanges = remote.addressRanges();
    }
    if (mStoreLevel.has_value())
    {
        auto const& store = *mLevels.at(*mStoreLevel).storage;
        TLLM_CHECK_DEBUG(store.isStore());
        for (PoolGroupIndex pgIdx{0}; pgIdx < store.numPoolGroups(); ++pgIdx)
        {
            mStoreNumSlots += static_cast<uint64_t>(store.numSlots(pgIdx));
        }
        mStoreQuotaBytes = store.totalQuota();
        mStoreIo = std::make_shared<StoreLevel>();
    }
}

StorageManager::~StorageManager()
{
    KVCM2_POISON_ON_EXCEPT([this]() { destroy(); });
}

void StorageManager::destroy()
{
    if (mExternal && !mLevels.empty())
    {
        releaseAllExternal();
    }
    for (auto& lvl : mLevels)
    {
        TLLM_CHECK_DEBUG(lvl.storage);
        lvl.storage->destroy();
    }
    mLevels.clear();
    mGpuPhysMemAllocator.reset();

    mIndexStagingManager.reset();
    mCopyEngine.reset();
    mPageStagingManager.reset();
}

StorageManager::RemoteHostStats StorageManager::remoteHostStats() const noexcept
{
    // Reads only atomics and members fixed at construction: safe concurrently with any API call and after destroy().
    RemoteHostStats stats;
    stats.gpuKernelHostCopies = mGpuKernelHostCopies.load(std::memory_order_relaxed);
    stats.hostFunctionHostCopies = mHostFunctionHostCopies.load(std::memory_order_relaxed);
    if (!mRemoteHostLevel.has_value())
    {
        return stats;
    }
    stats.level = mRemoteHostLevel->value();
    stats.lentBytes = mRemoteLentBytes;
    stats.numChunks = mRemoteNumChunks;
    stats.demotedPages = mRemoteDemotedPages.load(std::memory_order_relaxed);
    stats.demotedBytes = mRemoteDemotedBytes.load(std::memory_order_relaxed);
    stats.promotedPages = mRemotePromotedPages.load(std::memory_order_relaxed);
    stats.promotedBytes = mRemotePromotedBytes.load(std::memory_order_relaxed);
    return stats;
}

std::vector<std::pair<MemAddress, size_t>> StorageManager::remoteHostAddressRanges() const
{
    return mRemoteAddressRanges;
}

StoreLevelStats StorageManager::storeLevelStats() const noexcept
{
    // Reads only atomics and members fixed at construction: safe concurrently with any API call and after destroy().
    StoreLevelStats stats;
    if (!mStoreLevel.has_value())
    {
        return stats;
    }
    stats.level = mStoreLevel->value();
    stats.quotaBytes = mStoreQuotaBytes;
    stats.numSlots = mStoreNumSlots;
    stats.demotedPages = mStoreDemotedPages.load(std::memory_order_relaxed);
    stats.demotedBytes = mStoreDemotedBytes.load(std::memory_order_relaxed);
    stats.promotedPages = mStorePromotedPages.load(std::memory_order_relaxed);
    stats.promotedBytes = mStorePromotedBytes.load(std::memory_order_relaxed);
    stats.promotedToGpuPages = mStorePromotedToGpuPages.load(std::memory_order_relaxed);
    stats.prefetchedPages = mStorePrefetchedPages.load(std::memory_order_relaxed);
    stats.opsEnqueued = mStoreIo->opsEnqueued();
    stats.opsSubmitted = mStoreIo->opsSubmitted();
    stats.parkedStreams = mStoreIo->numParkedStreams();
    stats.stagingFallbacks = mStoreStagingFallbacks.load(std::memory_order_relaxed);
    stats.reserveCalls = mStoreReserveCalls.load(std::memory_order_relaxed);
    stats.reserveEvictedSlots = mStoreReserveEvictedSlots.load(std::memory_order_relaxed);
    stats.reserveFailures = mStoreReserveFailures.load(std::memory_order_relaxed);
    auto const failures = mStoreIo->failureStats();
    stats.failedPutOps = failures.failedPutOps;
    stats.failedGetOps = failures.failedGetOps;
    stats.lostSlots = failures.lostSlots;
    stats.unreadableMatches = failures.unreadableMatches;
    stats.faultDegrade = mStoreIo->tracksFailures();
    return stats;
}

bool StorageManager::storePageReadable(Page const& page) const
{
    if (!isStoreLevel(page.cacheLevel) || mStoreIo == nullptr || !mStoreIo->tracksFailures() || !page.hasValidSlot())
    {
        return true;
    }
    PoolGroupIndex const pgIdx = getPoolGroupIndex(page.cacheLevel, page.lifeCycle);
    bool const readable
        = mStoreIo->slotReadable(static_cast<uint32_t>(pgIdx.value()), static_cast<uint64_t>(page.slotId().value()));
    if (!readable)
    {
        mStoreIo->noteUnreadableMatch();
    }
    return readable;
}

void StorageManager::reapStoreOps()
{
    if (mStoreIo != nullptr && mStoreIo->attached())
    {
        mStoreIo->reapCompletedOps();
    }
}

std::pair<MemAddress, size_t> StorageManager::pageStagingRange() const noexcept
{
    if (!mPageStagingManager)
    {
        return {0, 0};
    }
    return {mPageStagingManager->baseAddress(), mPageStagingManager->totalSize()};
}

SlotCount StorageManager::keepFreeBytes(CacheLevel level, size_t bytes)
{
    mStoreReserveCalls.fetch_add(1, std::memory_order_relaxed);
    auto& managed = mLevels.at(level);
    auto const ratios = managed.storage->ratioList();
    // A page evicted from `level` must fit in the last level below it: held pages (evictable above the last level)
    // cannot be dropped there, so cap each pool group at the room its last-level pool group has.
    CacheLevel const nextLevel = level + 1;
    bool const nextIsLast = nextLevel < numCacheLevels() && isLastLevel(nextLevel);
    TypedVec<PoolGroupIndex, SlotCount> nextRoom;
    if (nextIsLast)
    {
        auto const& next = mLevels.at(nextLevel);
        nextRoom.resize(numPoolGroups(nextLevel), 0);
        for (PoolGroupIndex pgIdx{0}; pgIdx < nextRoom.size(); ++pgIdx)
        {
            nextRoom[pgIdx] = next.storage->numFreeSlots(pgIdx) + next.controller.numEvictablePages(pgIdx);
        }
    }
    TypedVec<PoolGroupIndex, SlotCount> deficits(numPoolGroups(level), 0);
    SlotCount total = 0;
    for (PoolGroupIndex pgIdx{0}; pgIdx < deficits.size(); ++pgIdx)
    {
        auto const& sizes = slotSize(level, pgIdx);
        double const pageBytes = static_cast<double>(std::accumulate(sizes.begin(), sizes.end(), size_t{0}));
        auto const target = static_cast<SlotCount>(std::ceil(static_cast<double>(bytes) * ratios[pgIdx] / pageBytes));
        SlotCount deficit = std::min(std::max<SlotCount>(target - managed.storage->numFreeSlots(pgIdx), 0),
            managed.controller.numEvictablePages(pgIdx));
        if (nextIsLast && deficit > 0)
        {
            auto const lifeCycles = poolGroupMapping(level).lifeCycles(pgIdx);
            TLLM_CHECK_DEBUG(lifeCycles.size() > 0);
            SlotCount& room = nextRoom.at(getPoolGroupIndex(nextLevel, lifeCycles[0]));
            deficit = std::min(deficit, room);
            room -= deficit;
        }
        deficits[pgIdx] = deficit;
        total += deficit;
    }
    if (total == 0)
    {
        return 0;
    }
    try
    {
        forceEvict(level, deficits);
    }
    catch (OutOfPagesError const&)
    {
        // The cap above should prevent it; the reserve is an optimization, so it never fails the step.
        mStoreReserveFailures.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    mStoreReserveEvictedSlots.fetch_add(static_cast<uint64_t>(total), std::memory_order_relaxed);
    return total;
}

// ---------------------------------------------------------------------------
// newSlots
// ---------------------------------------------------------------------------

TypedVec<LifeCycleId, std::vector<Slot>> StorageManager::newSlots(CacheLevel level,
    TypedVec<LifeCycleId, SlotCount> const& numSlotsPerLc, MigrationRecorder const& migrationRecorder,
    DropRecorder const& dropRecorder)
{
    auto const& grouping = lifeCycleGrouping(level);
    TLLM_CHECK_DEBUG(numSlotsPerLc.size() == numLifeCycles());
    auto& storage = *mLevels.at(level).storage;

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
        if (pgNumSlots[pgIdx] > storage.numFreeSlots(pgIdx))
        {
            needMore = true;
            break;
        }
    }

    if (needMore)
    {
        prepareFreeSlots(level, pgNumSlots, migrationRecorder, dropRecorder);
    }

    // A14: post-condition — free-slot counts satisfy requirements.
    for (PoolGroupIndex pgIdx{0}; pgIdx < pgNumSlots.size(); ++pgIdx)
    {
        TLLM_CHECK_DEBUG_WITH_INFO(pgNumSlots[pgIdx] <= storage.numFreeSlots(pgIdx),
            "Free slot count does not satisfy requirement after prepareFreeSlots");
    }

    // Allocate.
    TypedVec<LifeCycleId, std::vector<Slot>> ret(numLifeCycles());
    try
    {
        for (LifeCycleId lcId{0}; lcId < ret.size(); ++lcId)
        {
            PoolGroupIndex pg = grouping[lcId];
            ret[lcId] = storage.allocateMultiple(pg, numSlotsPerLc[lcId]);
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
    DropRecorder const& dropRecorder)
{
    return newSlots(kHotLevel, numSlotsPerLc, migrationRecorder, dropRecorder);
}

std::vector<Slot> StorageManager::newSlotsForPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount numSlots,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    if (numSlots < 0)
    {
        throw LogicError("StorageManager::newSlotsForPoolGroup: numSlots must be non-negative");
    }
    auto& storage = *mLevels.at(level).storage;
    if (numSlots > storage.numFreeSlots(pgIdx))
    {
        TypedVec<PoolGroupIndex, SlotCount> requirements(numPoolGroups(level), 0);
        requirements.at(pgIdx) = numSlots;
        prepareFreeSlots(level, requirements, migrationRecorder, dropRecorder);
    }
    TLLM_CHECK_DEBUG(numSlots <= storage.numFreeSlots(pgIdx));
    return storage.allocateMultiple(pgIdx, numSlots);
}

Address StorageManager::slotAddress(CacheLevel level, PoolGroupIndex pgIdx, SlotId slotId, PoolIndex poolIdx) const
{
    return mLevels.at(level).storage->slotAddress(pgIdx, slotId).at(poolIdx);
}

void StorageManager::submitMigrationBatch(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId batchingLayerGroupId,
    PageIndexPair const* pageIndices, size_t numPages, CUstream stream)
{
    TLLM_CHECK_DEBUG(pageIndices != nullptr && numPages > 0);
    if (isStoreLevel(srcLevel) || isStoreLevel(dstLevel))
    {
        submitStoreBatch(dstLevel, srcLevel, batchingLayerGroupId, pageIndices, numPages, stream);
        return;
    }
    PoolGroupIndex const srcPgIdx = getPoolGroupIndex(srcLevel, batchingLayerGroupId);
    PoolGroupIndex const dstPgIdx = getPoolGroupIndex(dstLevel, batchingLayerGroupId);
    CacheTier const srcTier = cacheTier(srcLevel);
    CacheTier const dstTier = cacheTier(dstLevel);
    bool const srcIsHot = srcLevel == kHotLevel;
    bool const dstIsHot = dstLevel == kHotLevel;
    auto& srcPoolGroup = poolGroup(srcLevel, srcPgIdx);
    auto& dstPoolGroup = poolGroup(dstLevel, dstPgIdx);

    auto toSlotId = [](int32_t pageIndex)
    {
        TLLM_CHECK_DEBUG(pageIndex >= 0);
        return SlotId{pageIndex};
    };

    bool const srcIsRemote = isRemoteHostLevel(srcLevel);
    bool const dstIsRemote = isRemoteHostLevel(dstLevel);
    if (srcIsRemote != dstIsRemote)
    {
        auto const sizes = slotSize(srcLevel, srcPgIdx);
        uint64_t const pageBytes = std::accumulate(sizes.begin(), sizes.end(), uint64_t{0});
        auto& pages = dstIsRemote ? mRemoteDemotedPages : mRemotePromotedPages;
        auto& bytes = dstIsRemote ? mRemoteDemotedBytes : mRemotePromotedBytes;
        pages.fetch_add(numPages, std::memory_order_relaxed);
        bytes.fetch_add(pageBytes * numPages, std::memory_order_relaxed);
    }

    if (srcIsHot == dstIsHot)
    {
        auto const srcSizes = slotSize(srcLevel, srcPgIdx);
        TLLM_CHECK_DEBUG(srcSizes == slotSize(dstLevel, dstPgIdx));
        // Remote host memory is mapped for the GPU only: host-to-host copies touching it (demotion from the local
        // host level, promotion back to it, and defragmentation inside the remote level) run on the GPU.
        bool const remoteHost = srcIsRemote || dstIsRemote;
        for (PoolIndex poolIdx{0}; poolIdx < srcSizes.size(); ++poolIdx)
        {
            std::vector<CopyTask> tasks;
            tasks.reserve(numPages);
            for (size_t index = 0; index < numPages; ++index)
            {
                tasks.push_back({dstPoolGroup.slotAddress(toSlotId(pageIndices[index].dst)).at(poolIdx),
                    srcPoolGroup.slotAddress(toSlotId(pageIndices[index].src)).at(poolIdx)});
            }
            if (dstTier == CacheTier::HOST_MEM && srcTier == CacheTier::HOST_MEM)
            {
                (remoteHost ? mGpuKernelHostCopies : mHostFunctionHostCopies).fetch_add(1, std::memory_order_relaxed);
            }
            mCopyEngine->transfer(dstTier, srcTier, srcSizes.at(poolIdx), tasks, stream, remoteHost);
        }
        return;
    }

    CacheLevel const coldLevel = srcIsHot ? dstLevel : srcLevel;
    PoolGroupIndex const coldPgIdx = srcIsHot ? dstPgIdx : srcPgIdx;
    CacheTier const coldTier = srcIsHot ? dstTier : srcTier;

    if (isGpuAccessibleMemory(coldTier))
    {
        MemAddress const coldBase = mLevels.at(coldLevel).storage->getBaseAddress(coldPgIdx, PoolIndex{0}, SlotId{0});
        bool const submitted = srcIsHot
            ? encodeColdBatch(batchingLayerGroupId, reinterpret_cast<void*>(coldBase), pageIndices, numPages, stream)
            : decodeColdBatch(
                batchingLayerGroupId, reinterpret_cast<void const*>(coldBase), pageIndices, numPages, stream);
        TLLM_CHECK_WITH_INFO(submitted, "Cold-page codec rejected a migration batch");
        return;
    }

    TLLM_CHECK_WITH_INFO(coldTier == CacheTier::DISK, "Unsupported cold cache tier");
    size_t const coldPageBytes = slotSize(coldLevel, coldPgIdx).at(PoolIndex{0});
    auto diskHop = [this, &srcPoolGroup, &dstPoolGroup, &toSlotId, coldPageBytes](bool toCold, MemAddress stagingBase,
                       PageIndexPair const* indices, size_t count, CUstream hopStream)
    {
        std::vector<CopyTask> tasks;
        tasks.reserve(count);
        for (size_t index = 0; index < count; ++index)
        {
            Address const staged{std::in_place_type<MemAddress>, stagingBase + index * coldPageBytes};
            if (toCold)
            {
                tasks.push_back({dstPoolGroup.slotAddress(toSlotId(indices[index].dst)).at(PoolIndex{0}), staged});
            }
            else
            {
                tasks.push_back({staged, srcPoolGroup.slotAddress(toSlotId(indices[index].src)).at(PoolIndex{0})});
            }
        }
        if (toCold)
        {
            mCopyEngine->transfer(CacheTier::DISK, CacheTier::HOST_MEM, coldPageBytes, tasks, hopStream);
        }
        else
        {
            mCopyEngine->transfer(CacheTier::HOST_MEM, CacheTier::DISK, coldPageBytes, tasks, hopStream);
        }
    };
    submitStagedColdBatch(dstLevel, srcLevel, batchingLayerGroupId, pageIndices, numPages, stream, diskHop);
}

bool StorageManager::encodeColdBatch(LayerGroupId batchingLayerGroupId, void* dstBasePtr,
    PageIndexPair const* pageIndices, size_t numPages, CUstream stream)
{
    return submitColdPageCodec(mPageIndexLocations.at(batchingLayerGroupId), pageIndices, numPages, stream,
        [this, batchingLayerGroupId, dstBasePtr](
            PageIndexPair const* submittedIndices, size_t submittedPages, CUstream submittedStream)
        {
            return mColdPageCodec->encode(batchingLayerGroupId, dstBasePtr, submittedIndices, submittedPages,
                reinterpret_cast<cudaStream_t>(submittedStream));
        });
}

bool StorageManager::decodeColdBatch(LayerGroupId batchingLayerGroupId, void const* srcBasePtr,
    PageIndexPair const* pageIndices, size_t numPages, CUstream stream)
{
    return submitColdPageCodec(mPageIndexLocations.at(batchingLayerGroupId), pageIndices, numPages, stream,
        [this, batchingLayerGroupId, srcBasePtr](
            PageIndexPair const* submittedIndices, size_t submittedPages, CUstream submittedStream)
        {
            return mColdPageCodec->decode(batchingLayerGroupId, srcBasePtr, submittedIndices, submittedPages,
                reinterpret_cast<cudaStream_t>(submittedStream));
        });
}

void StorageManager::submitStagedColdBatch(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId batchingLayerGroupId,
    PageIndexPair const* pageIndices, size_t numPages, CUstream stream, ColdHop const& hop)
{
    bool const srcIsHot = srcLevel == kHotLevel;
    TLLM_CHECK_DEBUG(srcIsHot != (dstLevel == kHotLevel));
    CacheLevel const coldLevel = srcIsHot ? dstLevel : srcLevel;
    size_t const coldPageBytes
        = slotSize(coldLevel, getPoolGroupIndex(coldLevel, batchingLayerGroupId)).at(PoolIndex{0});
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
            TLLM_CHECK_WITH_INFO(encodeColdBatch(batchingLayerGroupId, reinterpret_cast<void*>(staging.address()),
                                     stagingPageIndices.data(), batchSize, stream),
                "Cold-page codec rejected a migration batch");
            hop(/*toCold=*/true, staging.address(), pageIndices + offset, batchSize, stream);
        }
        else
        {
            hop(/*toCold=*/false, staging.address(), pageIndices + offset, batchSize, stream);
            for (size_t index = 0; index < batchSize; ++index)
            {
                stagingPageIndices[index] = PageIndexPair{pageIndices[offset + index].dst, static_cast<int32_t>(index)};
            }
            TLLM_CHECK_WITH_INFO(decodeColdBatch(batchingLayerGroupId, reinterpret_cast<void const*>(staging.address()),
                                     stagingPageIndices.data(), batchSize, stream),
                "Cold-page codec rejected a migration batch");
        }

        offset += batchSize;
        remaining -= batchSize;
    }

    constexpr size_t kMaxRetainedPageIndexPairs = (1u << 20u) / sizeof(PageIndexPair);
    if (stagingPageIndices.capacity() > kMaxRetainedPageIndexPairs)
    {
        std::vector<PageIndexPair>().swap(stagingPageIndices);
    }
}

void StorageManager::submitStoreBatch(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId batchingLayerGroupId,
    PageIndexPair const* pageIndices, size_t numPages, CUstream stream)
{
    bool const toStore = isStoreLevel(dstLevel);
    if (toStore && isStoreLevel(srcLevel))
    {
        throw LogicError("store level: defragmentation is not supported");
    }
    StoreLevel& io = *mStoreIo;
    if (!io.attached())
    {
        throw LogicError("store level used before its IO was attached");
    }
    CacheLevel const storeLevel = toStore ? dstLevel : srcLevel;
    CacheLevel const otherLevel = toStore ? srcLevel : dstLevel;
    PoolGroupIndex const storePgIdx = getPoolGroupIndex(storeLevel, batchingLayerGroupId);
    size_t const pageBytes = slotSize(storeLevel, storePgIdx).at(PoolIndex{0});
    uint32_t const kind = toStore ? TLLM_KV_STORE_OP_PUT : TLLM_KV_STORE_OP_GET;

    auto& pages = toStore ? mStoreDemotedPages : mStorePromotedPages;
    auto& bytes = toStore ? mStoreDemotedBytes : mStorePromotedBytes;
    pages.fetch_add(numPages, std::memory_order_relaxed);
    bytes.fetch_add(pageBytes * numPages, std::memory_order_relaxed);

    thread_local std::vector<TllmKvStoreRow> rows;
    auto storeRows = [&](MemAddress stagingBase, PageIndexPair const* indices, size_t count, auto&& hostAddress)
    {
        rows.resize(count);
        for (size_t index = 0; index < count; ++index)
        {
            int32_t const storeSlot = toStore ? indices[index].dst : indices[index].src;
            TLLM_CHECK_DEBUG(storeSlot >= 0);
            rows[index] = TllmKvStoreRow{static_cast<uint32_t>(storePgIdx.value()), 0, static_cast<uint64_t>(storeSlot),
                static_cast<uint64_t>(hostAddress(stagingBase, indices, index))};
        }
        io.enqueue(stream, kind, rows.data(), count);
    };

    if (otherLevel != kHotLevel)
    {
        // Host level <-> store, zero copy: the rows point at the registered host-level slots.
        TLLM_CHECK_DEBUG(cacheTier(otherLevel) == CacheTier::HOST_MEM && !isRemoteHostLevel(otherLevel));
        auto& hostPoolGroup = poolGroup(otherLevel, getPoolGroupIndex(otherLevel, batchingLayerGroupId));
        TLLM_CHECK_DEBUG(
            slotSize(otherLevel, getPoolGroupIndex(otherLevel, batchingLayerGroupId)).at(PoolIndex{0}) == pageBytes);
        storeRows(0, pageIndices, numPages,
            [&](MemAddress, PageIndexPair const* indices, size_t index)
            {
                int32_t const hostSlot = toStore ? indices[index].src : indices[index].dst;
                return std::get<MemAddress>(hostPoolGroup.slotAddress(SlotId{hostSlot}).at(PoolIndex{0}));
            });
    }
    else
    {
        // GPU <-> store through the page staging buffer: the codec runs between the GPU and staging, the store op
        // between staging and the store.
        if (!toStore)
        {
            mStorePromotedToGpuPages.fetch_add(numPages, std::memory_order_relaxed);
        }
        submitStagedColdBatch(dstLevel, srcLevel, batchingLayerGroupId, pageIndices, numPages, stream,
            [&](bool toCold, MemAddress stagingBase, PageIndexPair const* indices, size_t count, CUstream)
            {
                TLLM_CHECK_DEBUG(toCold == toStore);
                static_cast<void>(toCold);
                storeRows(stagingBase, indices, count,
                    [pageBytes](MemAddress base, PageIndexPair const*, size_t index)
                    { return base + index * pageBytes; });
            });
    }

    constexpr size_t kMaxRetainedRows = (1u << 20u) / sizeof(TllmKvStoreRow);
    if (rows.capacity() > kMaxRetainedRows)
    {
        std::vector<TllmKvStoreRow>().swap(rows);
    }
}

void StorageManager::copySlotData(LifeCycleId lifeCycle, CacheLevel dstLevel, CacheLevel srcLevel, SlotId dstSlotId,
    SlotId srcSlotId, CUstream stream)
{
    LayerGroupId const batchingLayerGroupId = getMigrationBatchingLayerGroupId(dstLevel, srcLevel, lifeCycle);
    PageIndexPair const pageIndex{slotIdToPageIndexValue(dstSlotId), slotIdToPageIndexValue(srcSlotId)};
    submitMigrationBatch(dstLevel, srcLevel, batchingLayerGroupId, &pageIndex, 1, stream);
}

CacheTier StorageManager::cacheTier(CacheLevel level) const
{
    return mLevels.at(level).cacheTier;
}

void StorageManager::releaseSlot(LifeCycleId lc, CacheLevel level, Slot slot)
{
    PoolGroupIndex pg = getPoolGroupIndex(level, lc);
    if (mExternal && level == kHotLevel)
    {
        // Whatever the slot held -- a tree page evicted or dropped, a request's page, a lent page given back -- it
        // stops holding it here, before the slot can be handed out again: a reader that copied the slot on its own
        // (a readable copy, a lent page) sees the word move (externalGenerations).
        mExternal->bump(pg, slot.slotId());
    }
    mLevels.at(level).storage->release(pg, std::move(slot));
}

// ---------------------------------------------------------------------------
// isEvictable
// ---------------------------------------------------------------------------

bool StorageManager::isEvictable(Page const& page, std::optional<CacheLevel> level) const noexcept
{
    PageStatus s = page.status();
    CacheLevel lvl = level.value_or(page.cacheLevel);
    return (s == PageStatus::DROPPABLE && (page.isCommitted() || page.isExternal()))
        || (s == PageStatus::HELD && lvl < numCacheLevels() - 1);
}

// ---------------------------------------------------------------------------
// scheduleForEviction / excludeFromEviction
// ---------------------------------------------------------------------------

void StorageManager::scheduleForEviction(Page& page)
{
    if (isEvictable(page))
        mLevels.at(page.cacheLevel).controller.scheduleForEviction(page);
}

void StorageManager::excludeFromEviction(Page& page)
{
    TLLM_CHECK_DEBUG(page.nodeRef.has_value());
    mLevels.at(page.cacheLevel).controller.remove(*page.nodeRef);
}

void StorageManager::setPriority(Page& page, Priority priority)
{
    if (page.priority == priority)
    {
        return;
    }
    if (!page.scheduledForEviction())
    {
        page.priority = priority;
        return;
    }
    // The eviction queue may hold the last strong reference of a droppable page.
    auto const keepAlive = page.sharedFromThis();
    auto& controller = mLevels.at(page.cacheLevel).controller;
    controller.remove(*page.nodeRef);
    page.priority = priority;
    controller.scheduleForEviction(page);
    TLLM_CHECK_DEBUG(page.scheduledForEviction());
}

// ---------------------------------------------------------------------------
// demote / undemote
//
// Page::demoted selects the eviction list (Page::evictionPriority()), so a scheduled page is always
// removed under its old key, flipped, then pushed under the new one. The local strong reference keeps
// a DROPPABLE page alive while it is off the list, which otherwise owns it.
// ---------------------------------------------------------------------------

bool StorageManager::demote(Page& page)
{
    if (!page.isCommitted() || page.demoted || !page.scheduledForEviction() || page.status() != PageStatus::DROPPABLE)
    {
        return false;
    }
    auto const keep = page.sharedFromThis();
    excludeFromEviction(page);
    page.demoted = true;
    // Back of the demoted list: FIFO by demotion time.
    mLevels.at(page.cacheLevel).controller.scheduleForEviction(page);
    return true;
}

void StorageManager::undemote(Page& page)
{
    if (!page.demoted)
    {
        return;
    }
    if (page.scheduledForEviction())
    {
        auto const keep = page.sharedFromThis();
        excludeFromEviction(page);
        page.demoted = false;
        // Re-checks evictability and re-queues at the back of the page's own list.
        scheduleForEviction(page);
    }
    else
    {
        page.demoted = false;
    }
    ++mNumUndemotedPages;
}

// ---------------------------------------------------------------------------
// External pages
// ---------------------------------------------------------------------------

std::vector<uint64_t> StorageManager::borrowExternal(
    LifeCycleId lc, SlotCount count, Priority priority, Priority floor, CudaStream stream)
{
    if (numCacheLevels() != CacheLevel{1})
    {
        throw LogicError("borrowExternal: external pages need a single (GPU-only) cache level");
    }
    if (priority < kPriorityMin || priority > kPriorityMax)
    {
        throw LogicError("borrowExternal: priority out of range");
    }
    if (count <= 0)
    {
        return {};
    }
    if (!mExternal)
    {
        mExternal = std::make_unique<ExternalTable>();
    }
    auto& lvl = mLevels.at(kHotLevel);
    PoolGroupIndex const pgIdx = getPoolGroupIndex(kHotLevel, lc);
    SlotCount const room = lvl.storage->numFreeSlots(pgIdx) + lvl.controller.numEvictablePagesBelow(pgIdx, floor);
    if (room < count)
    {
        return {};
    }
    // prepareFreeSlots evicts the shortage lowest priority first, so only pages below `floor` go.
    std::vector<Slot> slots = newSlotsForPoolGroup(kHotLevel, pgIdx, count);
    std::vector<CUevent> previousUsers;
    previousUsers.reserve(slots.size());
    std::vector<uint64_t> tags;
    tags.reserve(slots.size());
    for (auto& slot : slots)
    {
        uint64_t const tag = mExternal->nextTag++;
        previousUsers.push_back(slot.readyEvent.handle());
        auto page = makeShared<ExternalPage>(this, lc, priority, tag);
        page->setSlot(slot);
        auto holder = page->hold();
        mExternal->entries.emplace(tag, ExternalTable::Entry{page, std::move(holder), lc});
        tags.push_back(tag);
    }
    if (stream != 0)
    {
        streamWaitEvents(stream, std::move(previousUsers));
    }
    return tags;
}

std::vector<bool> StorageManager::holdExternal(std::vector<uint64_t> const& tags)
{
    std::vector<bool> lent(tags.size(), false);
    if (!mExternal)
    {
        return lent;
    }
    for (size_t i = 0; i < tags.size(); ++i)
    {
        auto it = mExternal->entries.find(tags[i]);
        if (it == mExternal->entries.end())
        {
            continue;
        }
        auto& entry = it->second;
        if (entry.holder)
        {
            lent[i] = true;
            continue;
        }
        auto page = entry.page.lock();
        if (!page)
        {
            continue;                // revoked: the tag waits in `revoked`
        }
        entry.holder = page->hold(); // leaves the eviction queue
        lent[i] = true;
    }
    return lent;
}

SlotCount StorageManager::unholdExternal(std::vector<uint64_t> const& tags, Priority priority, CudaStream stream)
{
    if (!mExternal || tags.empty())
    {
        return 0;
    }
    if (priority < kPriorityMin || priority > kPriorityMax)
    {
        throw LogicError("unholdExternal: priority out of range");
    }
    std::optional<CachedCudaEvent> lastUse;
    if (stream != 0)
    {
        lastUse.emplace(stream);
    }
    SlotCount moved = 0;
    for (uint64_t tag : tags)
    {
        auto it = mExternal->entries.find(tag);
        if (it == mExternal->entries.end() || !it->second.holder)
        {
            continue;
        }
        auto& entry = it->second;
        auto old = entry.page.lock();
        TLLM_CHECK_DEBUG(old && old->hasValidSlot());
        // Page priorities are immutable (the eviction queue finds a page's sub-queue by it): the slot
        // moves to a fresh page queued at `priority`; the old one goes without a revocation record.
        auto fresh = makeShared<ExternalPage>(this, entry.lifeCycle, priority, tag);
        fresh->setSlot(*old);
        if (lastUse)
        {
            std::vector<CachedCudaEvent> events{fresh->readyEvent, *lastUse};
            fresh->readyEvent = mergeEvents(events);
        }
        old->released = true;
        entry.page = fresh;
        entry.holder.reset();
        scheduleForEviction(*fresh);
        ++moved;
    }
    return moved;
}

SlotCount StorageManager::releaseExternal(std::vector<uint64_t> const& tags, CudaStream stream)
{
    if (!mExternal || tags.empty())
    {
        return 0;
    }
    std::optional<CachedCudaEvent> lastUse;
    if (stream != 0)
    {
        lastUse.emplace(stream);
    }
    SlotCount released = 0;
    for (uint64_t tag : tags)
    {
        auto it = mExternal->entries.find(tag);
        if (it == mExternal->entries.end())
        {
            continue;
        }
        auto page = it->second.page.lock();
        if (page && page->hasValidSlot())
        {
            if (page->scheduledForEviction())
            {
                excludeFromEviction(*page); // `page` keeps it alive past the queue's reference
            }
            Slot slot;
            slot.setSlot(*page);
            if (lastUse)
            {
                std::vector<CachedCudaEvent> events{slot.readyEvent, *lastUse};
                slot.readyEvent = mergeEvents(events);
            }
            page->released = true;
            mExternal->bump(getPoolGroupIndex(kHotLevel, it->second.lifeCycle), slot.slotId());
            releaseSlot(it->second.lifeCycle, kHotLevel, std::move(slot));
            ++released;
        }
        it->second.holder.reset();
        mExternal->entries.erase(it);
    }
    return released;
}

std::vector<uint64_t> StorageManager::takeRevokedExternal()
{
    if (!mExternal)
    {
        return {};
    }
    std::vector<uint64_t> revoked;
    revoked.swap(mExternal->revoked);
    for (uint64_t tag : revoked)
    {
        mExternal->entries.erase(tag);
    }
    return revoked;
}

std::vector<int64_t> StorageManager::externalSlotIds(std::vector<uint64_t> const& tags) const
{
    std::vector<int64_t> ids(tags.size(), -1);
    if (!mExternal)
    {
        return ids;
    }
    for (size_t i = 0; i < tags.size(); ++i)
    {
        auto it = mExternal->entries.find(tags[i]);
        if (it == mExternal->entries.end())
        {
            continue;
        }
        auto page = it->second.page.lock();
        if (page && page->hasValidSlot())
        {
            ids[i] = static_cast<int64_t>(page->slotId().value());
        }
    }
    return ids;
}

SlotCount StorageManager::numExternalPages() const noexcept
{
    return mExternal ? static_cast<SlotCount>(mExternal->entries.size()) : 0;
}

SlotCount StorageManager::numEvictableBelow(LifeCycleId lc, Priority bound) const
{
    auto const& lvl = mLevels.at(kHotLevel);
    return lvl.controller.numEvictablePagesBelow(getPoolGroupIndex(kHotLevel, lc), bound);
}

void StorageManager::releaseAllExternal()
{
    if (!mExternal)
    {
        return;
    }
    std::vector<uint64_t> tags;
    tags.reserve(mExternal->entries.size());
    for (auto const& item : mExternal->entries)
    {
        tags.push_back(item.first);
    }
    releaseExternal(tags, 0);
    mExternal->entries.clear();
    mExternal->revoked.clear();
}

void StorageManager::recordRevokedExternal(uint64_t tag, LifeCycleId lc, SlotId slot)
{
    if (mExternal)
    {
        mExternal->bump(getPoolGroupIndex(kHotLevel, lc), slot);
        mExternal->revoked.push_back(tag);
    }
}

std::pair<uintptr_t, int64_t> StorageManager::externalGenerations(LifeCycleId lc)
{
    if (!mExternal)
    {
        mExternal = std::make_unique<ExternalTable>();
    }
    PoolGroupIndex const pgIdx = getPoolGroupIndex(kHotLevel, lc);
    auto& gens = mExternal->generations[pgIdx.value()];
    if (!gens.words)
    {
        gens.count = static_cast<int64_t>(numSlots(pgIdx, kHotLevel));
        gens.words = std::make_unique<std::atomic<uint64_t>[]>(static_cast<size_t>(gens.count));
        for (int64_t i = 0; i < gens.count; ++i)
        {
            gens.words[i].store(0, std::memory_order_relaxed);
        }
    }
    return {reinterpret_cast<uintptr_t>(gens.words.get()), gens.count};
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
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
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
    _prepareFreeSlots(goals, level, fallenPages, migrationRecorder, dropRecorder);
}

void StorageManager::forceEvict(
    CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& minNumPages, DropRecorder const& dropRecorder)
{
    auto evicted = mLevels.at(level).controller.evict(minNumPages);
    auto rescheduleEvictedPagesOnFailure = makeEvictionRollbackGuard(evicted);

    if (isLastLevel(level))
    {
        // Last level: all evicted pages must be DROPPABLE (they get dropped, not migrated).
        for (auto const& pages : evicted)
        {
            for (auto const& page : pages)
            {
                TLLM_CHECK_DEBUG_WITH_INFO(page->status() == PageStatus::DROPPABLE, "Corrupted eviction controller");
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
        rescheduleEvictedPagesOnFailure.cancel();
        return;
    }

    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>> goals(numCacheLevels());
    for (CacheLevel lvl{0}; lvl < goals.size(); ++lvl)
    {
        goals[lvl].resize(numPoolGroups(lvl), 0);
    }
    CacheLevel nextLvl = level + 1;

    PagesByLifeCycle fallen(numLifeCycles());
    for (PoolGroupIndex pgIdx{0}; pgIdx < evicted.size(); ++pgIdx)
    {
        for (auto& sp : evicted.at(pgIdx))
        {
            LifeCycleId const lifeCycle = sp->lifeCycle;
            fallen.at(lifeCycle).push_back(std::move(sp));
        }
    }
    sortFallenPagesByPriority(fallen);
    _prepareFreeSlots(goals, nextLvl, fallen, MigrationRecorder{}, dropRecorder);
    rescheduleEvictedPagesOnFailure.cancel();
}

// ---------------------------------------------------------------------------
// _prepareFreeSlots (recursive)
// ---------------------------------------------------------------------------

void StorageManager::_prepareFreeSlots(TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>>& goals,
    CacheLevel lvlId, PagesByLifeCycle& fallenPages, MigrationRecorder const& migrationRecorder,
    DropRecorder const& dropRecorder)
{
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
    bool const isLast = isLastLevel(lvlId);
    auto const& grouping = poolGroupMapping(lvlId);

    auto countPages = [&](PoolGroupIndex pgIdx, PagesByLifeCycle const& pagesByLifeCycle)
    {
        auto const lifeCycles = grouping.lifeCycles(pgIdx);
        return std::accumulate(lifeCycles.begin(), lifeCycles.end(), SlotCount{0},
            [&](SlotCount count, LifeCycleId lifeCycle)
            { return count + slotCountValueFromSize(pagesByLifeCycle.at(lifeCycle).size()); });
    };

    TypedVec<PoolGroupIndex, SlotCount> numToEvict(numPoolGroups(lvlId), 0);
    PagesByLifeCycle heldPages(numLifeCycles());

    for (PoolGroupIndex pgIdx{0}; pgIdx < numToEvict.size(); ++pgIdx)
    {
        SlotCount const goal = goals.at(lvlId).at(pgIdx);
        SlotCount const fallen = countPages(pgIdx, fallenPages);
        SlotCount const oldFree = storage.numFreeSlots(pgIdx);
        SlotCount const evictableCount = ctrl.numEvictablePages(pgIdx);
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

    auto evicted = ctrl.evict(numToEvict);
    auto rescheduleEvictedPagesOnFailure = makeEvictionRollbackGuard(evicted);
    TypedVec<LifeCycleId, std::vector<SharedPtr<Page>>> acceptedPages(numLifeCycles());

    auto acceptFallenPages = [&](PoolGroupIndex pgIdx, SlotCount count)
    {
        auto const lifeCycles = grouping.lifeCycles(pgIdx);
        auto backPriority = [&](LifeCycleId lifeCycle) -> std::optional<Priority>
        {
            auto const& fallen = fallenPages.at(lifeCycle);
            return fallen.empty() ? std::nullopt : std::optional<Priority>{fallen.back()->priority};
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
                    [](auto const& page, Priority priority) { return page->priority < priority; });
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

    for (PoolGroupIndex pgIdx{0}; pgIdx < evicted.size(); ++pgIdx)
    {
        auto& ev = evicted.at(pgIdx);
        SlotCount const oldFree = storage.numFreeSlots(pgIdx);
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
            ev.clear();

            freeAfterEviction = storage.numFreeSlots(pgIdx);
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
                fallenPages.at(lifeCycle).clear();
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

    if (!isLast)
    {
        sortFallenPagesByPriority(fallenPages);
        _prepareFreeSlots(goals, lvlId + 1, fallenPages, migrationRecorder, dropRecorder);
    }

    TLLM_CHECK_DEBUG_WITH_INFO(
        std::all_of(fallenPages.begin(), fallenPages.end(), [](auto const& fp) { return fp.empty(); }),
        "All fallen pages must be consumed after level loop");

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
            _batchedMigrate(lvlId, srcLevel, pages, /*updateSrc=*/true, migrationRecorder);
            for (auto const& page : pages)
            {
                if (!isLast || page->status() != PageStatus::HELD)
                {
                    lvl.controller.scheduleForEviction(*page);
                }
            }
        }
    }
    rescheduleEvictedPagesOnFailure.cancel();
}

// ---------------------------------------------------------------------------
// _batchedMigrate
// ---------------------------------------------------------------------------

LayerGroupId StorageManager::getMigrationBatchingLayerGroupId(
    CacheLevel dstLevel, CacheLevel srcLevel, LifeCycleId lifeCycle) const
{
    bool const srcIsHot = srcLevel == kHotLevel;
    bool const dstIsHot = dstLevel == kHotLevel;
    if (srcIsHot != dstIsHot)
    {
        return mBatchingLayerGroupIds.at(lifeCycle);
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
    bool defrag)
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

    if (dstPoolGroup.numFreeSlots() < numSlots)
        throw OutOfPagesError("Not enough free slots for migration");

    auto dstSlots = dstPoolGroup.allocateMultiple(numSlots);
    // A15: allocated slot count must match the request.
    TLLM_CHECK_DEBUG_WITH_INFO(slotCountValueFromSize(dstSlots.size()) == numSlots, "dst_slots size mismatch");
    try
    {
        thread_local std::vector<PageIndexPair> pageIndices;
        pageIndices.clear();
        pageIndices.reserve(srcPages.size());
        for (std::size_t i = 0; i < srcPages.size(); ++i)
        {
            TLLM_CHECK_DEBUG(defrag || !srcPages.at(i)->scheduledForEviction());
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
                for (std::size_t i = 0; i < srcPages.size(); ++i)
                {
                    dstSlots.at(i).readyEvent = finishEvent;
                    srcPages.at(i)->readyEvent = finishEvent;
                }
            });
        {
            auto scope = tempStream.enter();
            CUstream const stream = tempStream.get();
            submitMigrationBatch(
                dstLevel, srcLevel, batchingLayerGroupId, pageIndices.data(), pageIndices.size(), stream);
        }
        updateReadyEvents.run();
        // A stream that holds store ops is parked by the store level (once the bookkeeping below is done) instead of
        // going back to the shared pool while an op may still wait on it.
        std::optional<CachedCudaStream> storeStream;
        if (isStoreLevel(srcLevel) || isStoreLevel(dstLevel))
        {
            storeStream.emplace(tempStream.takeStream());
        }

        constexpr size_t kMaxRetainedPageIndexPairs = (1u << 20u) / sizeof(PageIndexPair);
        if (pageIndices.capacity() > kMaxRetainedPageIndexPairs)
        {
            std::vector<PageIndexPair>().swap(pageIndices);
        }
        if (migrationRecorder && !defrag)
        {
            migrationRecorder(srcPages, dstSlots, srcLevel, dstLevel);
        }
        std::set<std::pair<std::string, int>> emittedCacheLevelUpdates;
        bool const emitCacheLevelUpdates
            = updateSrc && !defrag && srcLevel != dstLevel && static_cast<bool>(mEventSink);
        for (std::size_t i = 0; i < srcPages.size(); ++i)
        {
            if (updateSrc)
            {
                bool wasScheduled = srcPages.at(i)->scheduledForEviction();
                if (wasScheduled)
                    excludeFromEviction(*srcPages.at(i));
                // Replace the page's source slot with its destination and release the source slot back to the pool.
                Slot srcSlot = srcPages.at(i)->exchangeSlot(std::move(dstSlots.at(i)));
                srcPoolGroup.release(std::move(srcSlot));
                srcPages.at(i)->cacheLevel = dstLevel;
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
        if (storeStream.has_value())
        {
            mStoreIo->parkStream(std::move(*storeStream));
        }
        return updateSrc ? std::nullopt : std::optional<std::vector<Slot>>{std::move(dstSlots)};
    }
    catch (...)
    {
        for (auto& s : dstSlots)
            dstPoolGroup.release(std::move(s));
        throw;
    }
}

// ---------------------------------------------------------------------------
// batchedMigrate
// ---------------------------------------------------------------------------

void StorageManager::batchedMigrate(CacheLevel dstLevel, std::vector<SharedPtr<Page>> const& pages,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    if (dstLevel == kHotLevel)
    {
        stageStorePagesOnHost(pages, migrationRecorder, dropRecorder);
    }
    std::map<MigrationBatchKey, std::vector<SharedPtr<Page>>> groups;
    std::set<Page*> seen;
    for (auto const& page : pages)
    {
        if (page->cacheLevel == dstLevel || !seen.insert(page.get()).second)
        {
            continue;
        }
        CacheLevel const srcLevel = page->cacheLevel;
        groups[{srcLevel, getMigrationBatchingLayerGroupId(dstLevel, srcLevel, page->lifeCycle)}].push_back(page);
    }
    for (auto& [key, group] : groups)
    {
        _batchedMigrate(dstLevel, key.first, group, /*updateSrc=*/true, migrationRecorder);
    }
}

size_t StorageManager::stageStorePagesOnHost(std::vector<SharedPtr<Page>> const& pages,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    if (!mStoreLevel.has_value())
    {
        return 0;
    }
    CacheLevel const hostLevel = *mStoreLevel - 1;
    TLLM_CHECK_DEBUG(cacheTier(hostLevel) == CacheTier::HOST_MEM && !isRemoteHostLevel(hostLevel));
    std::vector<SharedPtr<Page>> storePages;
    std::set<Page*> seen;
    TypedVec<PoolGroupIndex, SlotCount> requirements(numPoolGroups(hostLevel), 0);
    for (auto const& page : pages)
    {
        if (page->cacheLevel == *mStoreLevel && seen.insert(page.get()).second)
        {
            ++requirements.at(getPoolGroupIndex(hostLevel, page->lifeCycle));
            storePages.push_back(page);
        }
    }
    if (storePages.empty())
    {
        return 0;
    }
    try
    {
        prepareFreeSlots(hostLevel, requirements, migrationRecorder, dropRecorder);
    }
    catch (OutOfPagesError const&)
    {
        // The host level is full of pages that cannot move (held at the last level, or locked).
        mStoreStagingFallbacks.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    batchedMigrate(hostLevel, storePages, migrationRecorder);
    return storePages.size();
}

void StorageManager::offloadSparsePages(KvCache& requestingCache, std::vector<SharedPtr<Page>> const& pages,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    if (requestingCache.storageManager() != this)
    {
        throw LogicError("Offload pages and requesting cache must belong to the same manager");
    }
    _migrateLockedSparsePages(
        requestingCache.cudaStream(), kSparseHistoryLevel, pages, &requestingCache, migrationRecorder, dropRecorder);
}

void StorageManager::promoteSparsePages(CUstream stream, std::vector<SharedPtr<Page>> const& pages,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    _migrateLockedSparsePages(stream, kHotLevel, pages, nullptr, migrationRecorder, dropRecorder);
}

void StorageManager::_migrateLockedSparsePages(CUstream stream, CacheLevel dstLevel,
    std::vector<SharedPtr<Page>> const& pages, KvCache const* offloadingCache,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    CacheLevel const srcLevel = dstLevel == kHotLevel ? kSparseHistoryLevel : kHotLevel;

    struct MigrationBatch
    {
        std::vector<SharedPtr<Page>> srcPages;
        std::vector<SharedPtr<UniqPageLock>> srcPageLocks;
        std::vector<Slot> dstSlots;
        std::vector<PageIndexPair> srcDstPageIndices;
    };

    std::map<LayerGroupId, MigrationBatch> batches;
    std::set<Page*> seen;
    std::set<CUstream> ownerStreams;
    for (auto const& page : pages)
    {
        if (!page || page->manager != this)
        {
            throw LogicError("Sparse migration pages must belong to the same manager");
        }
        if (!seen.insert(page.get()).second)
        {
            continue;
        }
        auto holder = page->holder.lock();
        auto lock = holder ? holder->uniqLock.lock() : nullptr;
        if (!lock)
        {
            throw LogicError("Sparse migration requires a locked page");
        }
        if (offloadingCache)
        {
            lock->prepareSparseOffload(*offloadingCache);
        }
        else
        {
            lock->prepareSparsePromotion();
        }
        if (page->cacheLevel == dstLevel)
        {
            continue;
        }
        auto& batch = batches[getMigrationBatchingLayerGroupId(dstLevel, srcLevel, page->lifeCycle)];
        batch.srcPages.push_back(page);
        for (auto const& owner : lock->owners())
        {
            ownerStreams.insert(owner.kvCache->cudaStream());
        }
        batch.srcPageLocks.push_back(std::move(lock));
    }
    if (batches.empty())
    {
        return;
    }

    TypedVec<PoolGroupIndex, SlotCount> requirements(numPoolGroups(dstLevel), 0);
    for (auto const& [layerGroup, batch] : batches)
    {
        requirements[getPoolGroupIndex(dstLevel, layerGroup)] += slotCountValueFromSize(batch.srcPages.size());
    }
    prepareFreeSlots(dstLevel, requirements, migrationRecorder, dropRecorder);
    auto releaseDestinations = FuncGuard(
        [&]()
        {
            for (auto& [layerGroup, batch] : batches)
            {
                for (auto& slot : batch.dstSlots)
                {
                    if (slot.hasValidSlot())
                    {
                        releaseSlot(layerGroup, dstLevel, std::move(slot));
                    }
                }
            }
        });
    for (auto& [layerGroup, batch] : batches)
    {
        auto& pool = poolGroup(dstLevel, getPoolGroupIndex(dstLevel, layerGroup));
        batch.dstSlots = pool.allocateMultiple(slotCountValueFromSize(batch.srcPages.size()));
        batch.srcDstPageIndices.reserve(batch.srcPages.size());
        for (size_t i = 0; i < batch.srcPages.size(); ++i)
        {
            batch.srcDstPageIndices.push_back({.dst = slotIdToPageIndexValue(batch.dstSlots[i].slotId()),
                .src = slotIdToPageIndexValue(batch.srcPages[i]->slotId())});
        }
    }

    auto const cudaStream = reinterpret_cast<CudaStream>(stream);
    std::vector<CachedCudaEvent> ownerEvents;
    ownerEvents.reserve(ownerStreams.size());
    for (auto const ownerStream : ownerStreams)
    {
        ownerEvents.emplace_back(reinterpret_cast<CudaStream>(ownerStream));
        ownerEvents.back().waitInStream(cudaStream);
    }
    for (auto const& [layerGroup, batch] : batches)
    {
        for (size_t i = 0; i < batch.srcPages.size(); ++i)
        {
            batch.srcPages[i]->readyEvent.waitInStream(cudaStream);
            batch.dstSlots[i].readyEvent.waitInStream(cudaStream);
            for (auto const& event : batch.srcPageLocks[i]->finishEvents)
            {
                event.waitInStream(cudaStream);
            }
        }
    }

    // Install the fence even when a codec rejects after enqueueing only part of a batch.
    CachedCudaEvent completion = CachedCudaEvent::makeNull();
    auto fenceCopies = FuncGuard(
        [&]()
        {
            completion = CachedCudaEvent(cudaStream);
            for (auto& [layerGroup, batch] : batches)
            {
                for (size_t i = 0; i < batch.srcPages.size(); ++i)
                {
                    batch.dstSlots[i].readyEvent = completion;
                    batch.srcPageLocks[i]->recordMigrationEvent(completion);
                }
            }
        });
    for (auto const& [layerGroup, batch] : batches)
    {
        submitMigrationBatch(
            dstLevel, srcLevel, layerGroup, batch.srcDstPageIndices.data(), batch.srcDstPageIndices.size(), stream);
    }
    fenceCopies.run();

    // Subsequent readers on every owner's stream must observe the completed copy.
    for (auto const ownerStream : ownerStreams)
    {
        completion.waitInStream(reinterpret_cast<CudaStream>(ownerStream));
    }
    for (auto const& [layerGroup, batch] : batches)
    {
        if (migrationRecorder)
        {
            migrationRecorder(batch.srcPages, batch.dstSlots, srcLevel, dstLevel);
        }
    }
    for (auto& [layerGroup, batch] : batches)
    {
        for (size_t i = 0; i < batch.srcPages.size(); ++i)
        {
            Slot source = batch.srcPageLocks[i]->moveToCacheLevel(dstLevel, std::move(batch.dstSlots[i]));
            releaseSlot(batch.srcPages[i]->lifeCycle, srcLevel, std::move(source));
        }
    }
    if (mEventSink)
    {
        for (auto const& [layerGroup, batch] : batches)
        {
            for (auto const& page : batch.srcPages)
            {
                if (page->isCommitted())
                {
                    auto const& committed = static_cast<CommittedPage const&>(*page);
                    auto const* block = committed.block;
                    if (block && !block->isOrphan() && block->holdsPage(committed))
                    {
                        mEventSink->addCacheLevelUpdated(block->key, srcLevel, dstLevel, page->lifeCycle);
                    }
                }
            }
        }
    }
}

int64_t StorageManager::prefetch(
    CacheLevel dstLevel, TypedVec<LifeCycleId, TypedVec<CacheLevel, std::vector<SharedPtr<Page>>>> const& pages)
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

    prepareFreeSlots(dstLevel, numSlotsToMigrate);
    if (dstLevel == kHotLevel && mStoreLevel.has_value())
    {
        std::vector<SharedPtr<Page>> storePages;
        for (auto const& lifeCyclePages : pages)
        {
            auto const& levelPages = lifeCyclePages.at(*mStoreLevel);
            storePages.insert(storePages.end(), levelPages.begin(), levelPages.end());
        }
        size_t const staged = stageStorePagesOnHost(storePages, {}, {});
        mStorePrefetchedPages.fetch_add(staged, std::memory_order_relaxed);
    }
    std::map<MigrationBatchKey, std::vector<SharedPtr<Page>>> migrationGroups;
    for (LifeCycleId lifeCycle{0}; lifeCycle < pages.size(); ++lifeCycle)
    {
        auto const& lifeCyclePages = pages.at(lifeCycle);
        for (CacheLevel level = dstLevel + 1; level < numCacheLevels(); ++level)
        {
            for (auto const& page : lifeCyclePages.at(level))
            {
                // By the page's current level: a store page may have just moved to the host level.
                CacheLevel const srcLevel = page->cacheLevel;
                migrationGroups[{srcLevel, getMigrationBatchingLayerGroupId(dstLevel, srcLevel, lifeCycle)}].push_back(
                    page);
            }
        }
    }
    for (auto& [migrationPath, migrationPages] : migrationGroups)
    {
        CacheLevel const srcLevel = migrationPath.first;
        if (dstLevel == kHotLevel && srcLevel == kSparseHistoryLevel)
        {
            std::vector<SharedPtr<Page>> lockedPages;
            for (auto const& page : migrationPages)
            {
                if (page->status() == PageStatus::LOCKED)
                {
                    lockedPages.push_back(page);
                }
            }
            if (!lockedPages.empty())
            {
                TemporaryCudaStream stream({});
                auto scope = stream.enter();
                promoteSparsePages(stream.get(), lockedPages);
                std::erase_if(migrationPages, [](auto const& page) { return page->cacheLevel == kHotLevel; });
            }
        }
        _batchedMigrate(dstLevel, srcLevel, migrationPages, /*updateSrc=*/true);
        // Per batch, after it landed: the pages are already grouped by source level, so this costs
        // nothing per page and never credits a batch that did not run.
        if (isStoreLevel(srcLevel))
        {
            mStorePrefetchedPages.fetch_add(migrationPages.size(), std::memory_order_relaxed);
        }
        else if (cacheTier(srcLevel) == CacheTier::DISK)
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
    TypedVec<PoolGroupIndex, PoolGroupDesc> result;
    result.reserve(descList.size());
    for (PoolGroupIndex pgIdx{0}; pgIdx < descList.size(); ++pgIdx)
    {
        auto const& slotSizeList = slotSize(kHotLevel, pgIdx);
        TypedVec<PoolIndex, PoolDesc> pools;
        pools.reserve(slotSizeList.size());
        for (PoolIndex poolIdx{0}; poolIdx < slotSizeList.size(); ++poolIdx)
        {
            pools.push_back(PoolDesc{poolIdx, getMemPoolBaseAddress(pgIdx, poolIdx), slotSizeList.at(poolIdx)});
        }
        result.push_back(PoolGroupDesc{pgIdx, numSlots(pgIdx, kHotLevel), descList.at(pgIdx), std::move(pools)});
    }
    return result;
}

LayerAttr const& StorageManager::getLayerAttr(LayerId layerId) const
{
    auto it = mLayerAttributes.find(layerId);
    if (it == mLayerAttributes.end())
        throw std::out_of_range("Unknown LayerId for LayerAttr");
    return it->second;
}

SlotCount StorageManager::numSlots(PoolGroupIndex pgIdx, CacheLevel level) const
{
    return mLevels.at(level).storage->numSlots(pgIdx);
}

StorageStatistics StorageManager::getStatistics(CacheLevel level, PoolGroupIndex pgIdx) const
{
    auto const& lvl = mLevels.at(level);
    SlotCount freeSlots = lvl.storage->numFreeSlots(pgIdx);
    SlotCount totalSlots = lvl.storage->numSlots(pgIdx);
    SlotCount evictable = lvl.controller.numEvictablePages(pgIdx);
    auto sizes = lvl.storage->slotSize(pgIdx);
    return StorageStatistics{sizes, totalSlots, freeSlots, evictable};
}

TypedVec<PoolGroupIndex, float> StorageManager::getUtilization(CacheLevel level) const
{
    TypedVec<PoolGroupIndex, float> result;
    result.reserve(numPoolGroups(level));
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(level); ++pgIdx)
    {
        auto const s = getStatistics(level, pgIdx);
        TLLM_CHECK_WITH_INFO(s.total > 0, "getUtilization: pool group %d at level %d has zero capacity",
            static_cast<int>(pgIdx.value()), static_cast<int>(level.value()));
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

void StorageManager::expandPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount newNumSlots)
{
    auto& pg = poolGroup(level, pgIdx);
    TLLM_CHECK_DEBUG(newNumSlots > pg.numSlots());
    pg.resizePools(newNumSlots);
    pg.slotAllocator().expand(newNumSlots);
}

// ---------------------------------------------------------------------------
// shrinkPoolGroup — mirrors Python _storage_manager.py::shrink_pool_group
// ---------------------------------------------------------------------------

void StorageManager::shrinkPoolGroup(
    CacheLevel level, PoolGroupIndex pgIdx, SlotCount newNumSlots, std::vector<SharedPtr<Page>> const& persistentPages)
{
    auto& pg = poolGroup(level, pgIdx);
    auto& allocator = pg.slotAllocator();
    auto& ctrl = mLevels.at(level).controller;
    TLLM_CHECK_DEBUG(newNumSlots < pg.numSlots());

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
        pg.resizePools(newNumSlots);
        return;
    }

    // Find overflow pages: scheduled pages with slot_id >= newNumSlots.
    auto gen = ctrl.pageGenerator(pgIdx);
    std::deque<std::pair<SlotCount, SharedPtr<Page>>> overflowSlots;
    {
        SlotCount idx = 0;
        while (auto const* page = gen())
        {
            if ((*page)->slotId() >= newNumSlots)
                overflowSlots.emplace_back(idx, *page);
            ++idx;
        }
    }

    // Persistent pages in overflow range.
    std::vector<SharedPtr<Page>> overflowPersistent;
    for (auto const& p : persistentPages)
    {
        if (p->slotId() >= newNumSlots)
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
    forceEvict(level, evictReqs);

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
    prepareFreeSlots(level, reqs);

    // A17: all overflow pages must be at the expected cache level.
    TLLM_CHECK_DEBUG_WITH_INFO(std::all_of(overflowPages.begin(), overflowPages.end(),
                                   [level](auto const& p) { return p->cacheLevel == level; }),
        "Overflow page cache level mismatch");

    // Defragment: migrate overflow pages to free slots within the same level.
    _batchedMigrate(level, level, overflowPages, /*updateSrc=*/true, MigrationRecorder{}, /*defrag=*/true);

    // A18: post-defrag overflow assertion — overflow slot count matches expectations.
    TLLM_CHECK_DEBUG_WITH_INFO(allocator.numOverflowSlots() == allocator.numActiveSlots() - allocator.targetCapacity(),
        "Post-defrag overflow slot count mismatch");

    // Finalize shrink and resize pools.
    allocator.finishShrink();
    pg.resizePools(newNumSlots);
}

// ---------------------------------------------------------------------------
// adjustCacheLevel — mirrors Python _storage_manager.py::adjust_cache_level
// ---------------------------------------------------------------------------

void StorageManager::adjustCacheLevel(CacheLevel level, std::optional<size_t> newQuota,
    TypedVec<PoolGroupIndex, float> const& ratioList,
    TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> const* persistentPages)
{
    if (mStoreLevel.has_value() && (level == *mStoreLevel || level + 1 == *mStoreLevel))
    {
        // The store objects are created once for the store level's slots, and the host level is registered with the
        // store (a resize remaps it).
        throw std::invalid_argument(
            "Cache level " + std::to_string(level.value()) + " is not resizable while the store level is attached");
    }
    auto& lvlStorage = *mLevels.at(level).storage;
    auto oldNumSlots = lvlStorage.slotCountList();
    size_t quota = newQuota.has_value()
        ? roundUp(newQuota.value(), static_cast<size_t>(lvlStorage.poolSizeGranularity()))
        : lvlStorage.totalQuota();
    auto const minSlots
        = level == kHotLevel ? mMinSlots : TypedVec<PoolGroupIndex, SlotCount>(numPoolGroups(level), SlotCount{1});
    size_t minQuota = minQuotaForLevel(lvlStorage.slotSizeLists(), lvlStorage.poolSizeGranularity(), minSlots);
    if (quota < minQuota)
    {
        throw std::invalid_argument("Quota " + std::to_string(quota)
            + " is insufficient for min_slots constraints (requires at least " + std::to_string(minQuota) + ")");
    }
    if (isRemoteHostLevel(level) && quota > mRemoteLentBytes)
    {
        // Refused before any pool group shrinks: the expands would run out of lent chunks halfway.
        throw std::invalid_argument("Quota " + std::to_string(quota) + " of the remote host level exceeds the "
            + std::to_string(mRemoteLentBytes) + " bytes lent to it");
    }
    auto newNumSlots = lvlStorage.computeSlotCountList(ratioList, minSlots, quota);

    TLLM_CHECK_DEBUG(isLastLevel(level) || persistentPages == nullptr);

    // Shrink first.
    for (PoolGroupIndex pgIdx{0}; pgIdx < newNumSlots.size(); ++pgIdx)
    {
        if (newNumSlots[pgIdx] >= oldNumSlots[pgIdx])
            continue;
        std::vector<SharedPtr<Page>> pages;
        if (persistentPages)
            pages = (*persistentPages)[pgIdx];
        shrinkPoolGroup(level, pgIdx, newNumSlots[pgIdx], pages);
    }
    // Then expand.
    for (PoolGroupIndex pgIdx{0}; pgIdx < newNumSlots.size(); ++pgIdx)
    {
        if (newNumSlots[pgIdx] <= oldNumSlots[pgIdx])
            continue;
        expandPoolGroup(level, pgIdx, newNumSlots[pgIdx]);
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
    auto const ssmLcId = mLifeCycles.ssmLifeCycleId();
    auto const& lifeCycles = mLifeCycles.getAll();
    for (LifeCycleId lifeCycle{0}; lifeCycle < lifeCycles.size(); ++lifeCycle)
    {
        auto const poolSizes = slotSize(level, getPoolGroupIndex(level, lifeCycle));
        size_t const slotBytes = std::accumulate(poolSizes.begin(), poolSizes.end(), size_t{0});
        int numRequiredBlocks;
        if (ssmLcId.has_value() && lifeCycle == *ssmLcId)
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
            numRequiredBlocks = std::max(nonStaleShared + effBeamWidth * nonStaleBeam, 1);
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

TypedVec<LifeCycleId, float> StorageManager::ratioFromBatch(BatchDesc const& batch, int tokensPerBlock,
    std::optional<SwaScratchReuseConfig> const& swaScratchReuse, size_t granularity) const
{
    auto const numSlots = computeSlotsForBatch(batch, tokensPerBlock, swaScratchReuse);
    return normalizeToRatio(slotsToBytes(numSlots, granularity));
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
    auto ssmLcId = mLifeCycles.ssmLifeCycleId();
    int sysBlocks = batch.systemPromptLength / tokensPerBlock;

    for (auto const& [lcIdx, lc] : mLifeCycles)
    {
        if (ssmLcId.has_value() && lcIdx == *ssmLcId)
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

TypedVec<LifeCycleId, size_t> StorageManager::slotsToBytes(
    TypedVec<LifeCycleId, SlotCount> const& numSlots, size_t granularity) const
{
    TypedVec<LifeCycleId, size_t> numBytes(numLifeCycles(), 0);
    for (LifeCycleId lifeCycle{0}; lifeCycle < numSlots.size(); ++lifeCycle)
    {
        auto const poolGroup = getPoolGroupIndex(kHotLevel, lifeCycle);
        for (auto const poolSize : slotSize(kHotLevel, poolGroup))
        {
            numBytes[lifeCycle] += roundUp(slotCountToSizeT(numSlots[lifeCycle]) * poolSize, granularity);
        }
    }
    return numBytes;
}

TypedVec<PoolGroupIndex, size_t> StorageManager::slotsToBytes(
    TypedVec<PoolGroupIndex, SlotCount> const& numSlots, size_t granularity) const
{
    TypedVec<PoolGroupIndex, size_t> numBytes(numPoolGroups(), 0);
    for (PoolGroupIndex pgIdx{0}; pgIdx < numSlots.size(); ++pgIdx)
    {
        for (auto poolSize : slotSize(pgIdx))
        {
            numBytes[pgIdx] += roundUp(slotCountToSizeT(numSlots[pgIdx]) * poolSize, granularity);
        }
    }
    return numBytes;
}

// ---------------------------------------------------------------------------
// computeSlotCountForLevel
// ---------------------------------------------------------------------------

TypedVec<PoolGroupIndex, SlotCount> StorageManager::computeSlotCountForLevel(CacheTierConfig const& tierConfig,
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
    TypedVec<PoolGroupIndex, float> const& ratio, TypedVec<PoolGroupIndex, SlotCount> const& minSlots) const
{
    CacheTier tier = cacheTierOf(tierConfig);
    size_t quota = cacheTierQuota(tierConfig);
    auto const* host = std::get_if<HostCacheTierConfig>(&tierConfig);
    // A remote host level maps whole lent chunks, so its pools are sized in chunks.
    size_t granularity = tier == CacheTier::GPU_MEM ? mGpuPhysMemAllocator->physMemSize()
        : (host != nullptr && host->isRemote())     ? host->remote->chunkBytes
                                                    : CacheLevelManager::cacheTierGranularity(tier, quota);
    quota = std::max(minQuotaForLevel(slotSizeLists, granularity, minSlots), roundUp(quota, granularity));
    return CacheLevelStorage::ratioToSlotCountList(quota, slotSizeLists, ratio, granularity, minSlots);
}

// ---------------------------------------------------------------------------
// minQuotaForLevel
// ---------------------------------------------------------------------------

size_t StorageManager::minQuotaForLevel(TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
    size_t granularity, TypedVec<PoolGroupIndex, SlotCount> const& minSlots) const
{
    size_t total = 0;
    for (PoolGroupIndex pgIdx{0}; pgIdx < slotSizeLists.size(); ++pgIdx)
    {
        for (auto slotSize : slotSizeLists[pgIdx])
        {
            total += roundUp(slotCountToSizeT(minSlots[pgIdx]) * slotSize, granularity);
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
    size_t granularity = gpuStorage.poolSizeGranularity();
    auto slotCountList = gpuStorage.computeSlotCountList(ratio, mMinSlots);
    auto numBytes = slotsToBytes(slotCountList, granularity);
    return normalizeToRatio(numBytes);
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
