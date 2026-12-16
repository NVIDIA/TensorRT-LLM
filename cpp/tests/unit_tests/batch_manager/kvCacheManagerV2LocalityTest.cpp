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

#include "kvCacheManagerV2TestUtils.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/blockRadixTree.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/exceptions.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/localityDomain.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/core.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storageManager.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;

std::vector<SlotCount> freeSlotsPerDomain(StorageManager const& storage)
{
    std::vector<SlotCount> freeSlots;
    for (LocalityDomainId localityDomainId{0}; localityDomainId < storage.numLocalityDomains(); ++localityDomainId)
    {
        SlotCount free = 0;
        for (PoolGroupIndex pgIdx{0}; pgIdx < storage.numPoolGroups(kHotLevel); ++pgIdx)
        {
            free += storage.getStatistics(kHotLevel, pgIdx, localityDomainId).free;
        }
        freeSlots.push_back(free);
    }
    return freeSlots;
}

// ---------------------------------------------------------------------------
// SlotIdMap / SlotAllocator (no GPU)
// ---------------------------------------------------------------------------

TEST(KvCacheManagerV2LocalityTest, SlotIdMapRoundTripsAndRejectsForeignChunks)
{
    SlotIdMap map{SlotCount{4}};
    map.append(2);
    map.append(0);

    EXPECT_EQ(map.slotId(LocalSlotIndex{0}), SlotId{8});
    EXPECT_EQ(map.slotId(LocalSlotIndex{3}), SlotId{11});
    EXPECT_EQ(map.slotId(LocalSlotIndex{4}), SlotId{0});
    EXPECT_EQ(map.localIndex(SlotId{9}), LocalSlotIndex{1});
    EXPECT_EQ(map.localIndex(SlotId{3}), LocalSlotIndex{7});
    EXPECT_FALSE(map.localIndex(SlotId{4}).has_value());
    EXPECT_FALSE(map.localIndex(SlotId{-1}).has_value());

    EXPECT_EQ(map.pop(), 0U);
    EXPECT_FALSE(map.localIndex(SlotId{0}).has_value());
}

TEST(KvCacheManagerV2LocalityTest, MappedAllocatorsIssueDisjointGlobalIds)
{
    SlotIdMap map0{SlotCount{4}};
    SlotIdMap map1{SlotCount{4}};
    map0.append(0);
    map1.append(1);
    SlotAllocator alloc0{SlotCount{4}, &map0, LocalityDomainId{0}};
    SlotAllocator alloc1{SlotCount{4}, &map1, LocalityDomainId{1}};

    std::vector<Slot> slots0;
    std::vector<Slot> slots1;
    for (int i = 0; i < 4; ++i)
    {
        slots0.push_back(alloc0.allocate());
        slots1.push_back(alloc1.allocate());
    }
    std::set<SlotId> ids;
    for (auto const& slot : slots0)
    {
        EXPECT_LT(slot.slotId(), SlotId{4});
        ids.insert(slot.slotId());
    }
    for (auto const& slot : slots1)
    {
        EXPECT_GE(slot.slotId(), SlotId{4});
        ids.insert(slot.slotId());
    }
    EXPECT_EQ(ids.size(), 8U);
    EXPECT_EQ(alloc0.numFreeSlots(), 0);

    // A slot id from the other domain's chunk is foreign to this allocator; the real slot stays
    // with alloc1 and is released below.
    {
        Slot foreign;
        foreign.setSlotId(slots1[0].slotId());
        EXPECT_THROW(alloc0.release(std::move(foreign)), LogicError);
    }
    for (auto& slot : slots0)
    {
        Slot moved;
        moved.setSlot(slot);
        alloc0.release(std::move(moved));
    }
    for (auto& slot : slots1)
    {
        Slot moved;
        moved.setSlot(slot);
        alloc1.release(std::move(moved));
    }
    EXPECT_EQ(alloc0.numFreeSlots(), 4);
    EXPECT_EQ(alloc1.numFreeSlots(), 4);
    alloc0.synchronize();
    alloc1.synchronize();
    alloc0.prepareForShrink(SlotCount{0});
    EXPECT_TRUE(alloc0.finishShrink());
    alloc1.prepareForShrink(SlotCount{0});
    EXPECT_TRUE(alloc1.finishShrink());
}

TEST(KvCacheManagerV2LocalityTest, MappedAllocatorShrinksByLocalIndex)
{
    // Chunk 5 backs local indices [0, 4): global ids 20..23. Shrinking to 2 local slots must treat
    // global ids 22 and 23 as overflow, not ids >= 2.
    SlotIdMap map{SlotCount{4}};
    map.append(5);
    SlotAllocator alloc{SlotCount{4}, &map, LocalityDomainId{0}};
    auto slots = std::vector<Slot>{};
    for (int i = 0; i < 4; ++i)
    {
        slots.push_back(alloc.allocate());
    }
    for (auto& slot : slots)
    {
        Slot moved;
        moved.setSlot(slot);
        alloc.release(std::move(moved));
    }
    alloc.synchronize();
    alloc.prepareForShrink(SlotCount{2});
    EXPECT_EQ(alloc.numOverflowSlots(), 2);
    EXPECT_TRUE(alloc.finishShrink());
    EXPECT_EQ(alloc.numSlots(), 2);
    auto kept = alloc.allocate();
    EXPECT_LT(kept.slotId(), SlotId{22});
    Slot moved;
    moved.setSlot(kept);
    alloc.release(std::move(moved));
    alloc.synchronize();
    alloc.prepareForShrink(SlotCount{0});
    EXPECT_TRUE(alloc.finishShrink());
}

// ---------------------------------------------------------------------------
// Manager under TRT_LLM_MOCK_LOCALIZATION_SUPPORT=1 (GPU, ordinary device memory)
// ---------------------------------------------------------------------------

class KvCacheManagerV2MockLocalityTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        ASSERT_EQ(cudaStreamCreate(&mStream), cudaSuccess);
        mSavedMode = std::getenv("TRT_LLM_MOCK_LOCALIZATION_SUPPORT") == nullptr
            ? std::nullopt
            : std::optional<std::string>{std::getenv("TRT_LLM_MOCK_LOCALIZATION_SUPPORT")};
        setenv("TRT_LLM_MOCK_LOCALIZATION_SUPPORT", "1", 1);
    }

    void TearDown() override
    {
        if (mSavedMode.has_value())
        {
            setenv("TRT_LLM_MOCK_LOCALIZATION_SUPPORT", mSavedMode->c_str(), 1);
        }
        else
        {
            unsetenv("TRT_LLM_MOCK_LOCALIZATION_SUPPORT");
        }
        cudaStreamDestroy(mStream);
    }

    static KVCacheManagerConfig makeLocalizedConfig(bool enableLocalityDomains = true, int splitTokens = 0)
    {
        KVCacheManagerConfig config;
        config.tokensPerBlock = 32;
        GpuCacheTierConfig gpu{256ULL << 20};
        gpu.enableLocalityDomains = enableLocalityDomains;
        gpu.localityDomainSplitTokens = splitTokens;
        config.cacheTiers.emplace_back(gpu);
        for (int layerId = 0; layerId < 2; ++layerId)
        {
            AttentionLayerConfig layer;
            layer.layerId = layerId;
            layer.buffers.push_back(BufferConfig{"key", 8192, std::nullopt});
            layer.buffers.push_back(BufferConfig{"value", 8192, std::nullopt});
            config.layers.emplace_back(std::move(layer));
        }
        return config;
    }

    static std::shared_ptr<KvCache> createOn(KvCacheManager& manager, std::optional<int> localityDomainId,
        TokenSpan inputTokens = {}, std::optional<int> expectedPromptLength = std::nullopt)
    {
        return manager.createKvCache({}, inputTokens, std::nullopt, {}, expectedPromptLength, std::nullopt, false,
            std::nullopt, /*inputKnownNoDigest=*/false, std::optional<LocalityDomainId>(localityDomainId));
    }

    // The locality domain of each block's page in the only life cycle, nullopt where a beam row has none.
    static std::vector<std::optional<int>> blockDomains(
        KvCacheManager& manager, KvCache const& cache, BeamIndex beam = kDefaultBeamIndex)
    {
        std::vector<std::optional<int>> domains;
        for (int const pageIndex : cache.getBasePageIndices(LayerGroupId{0}, beam))
        {
            if (pageIndex == kBadPageIndex.value())
            {
                domains.push_back(std::nullopt);
                continue;
            }
            auto const domain = manager.storage().localityDomainOf(kHotLevel, LifeCycleId{0}, SlotId{pageIndex});
            domains.push_back(domain.has_value() ? std::optional<int>{domain->value()} : std::nullopt);
        }
        return domains;
    }

    // Split s (2 blocks of 32 tokens) of a request on domain `home` goes to (s + home) % 2.
    static std::vector<std::optional<int>> splitDomains(int home, int numBlocks, int firstBlock = 0)
    {
        std::vector<std::optional<int>> domains;
        for (int block = firstBlock; block < numBlocks; ++block)
        {
            domains.push_back((block / 2 + home) % 2);
        }
        return domains;
    }

    std::vector<TokenIdExt> tokens(int count) const
    {
        std::vector<TokenIdExt> result;
        result.reserve(count);
        for (int i = 0; i < count; ++i)
        {
            result.emplace_back(TokenId{i + 1});
        }
        return result;
    }

    void commitAndClose(KvCache& cache, std::vector<TokenIdExt> const& allTokens, int capacity)
    {
        ASSERT_TRUE(cache.resume(reinterpret_cast<CUstream>(mStream)));
        ASSERT_TRUE(cache.resize(capacity));
        int const committed = cache.numCommittedTokens();
        if (committed < static_cast<int>(allTokens.size()))
        {
            cache.commit(TokenSpan{allTokens.data() + committed, static_cast<int>(allTokens.size()) - committed});
        }
        cache.stopCommitting();
        cache.close();
    }

    cudaStream_t mStream{};
    std::optional<std::string> mSavedMode;
};

TEST_F(KvCacheManagerV2MockLocalityTest, MockReportsTwoDomainsOnlyWhenEnabled)
{
    EXPECT_EQ(std::make_shared<KvCacheManager>(makeLocalizedConfig(false))->numLocalityDomains(), 1);
    EXPECT_EQ(std::make_shared<KvCacheManager>(makeLocalizedConfig(true))->numLocalityDomains(), 2);
    EXPECT_EQ(resolveNumLocalityDomains(false), 1);
}

TEST_F(KvCacheManagerV2MockLocalityTest, SleepRejectsBeforeChangingEitherDomain)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig());
    auto first = createOn(*manager, 0);
    auto second = createOn(*manager, 1);
    ASSERT_TRUE(first->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(second->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(first->resize(64));
    ASSERT_TRUE(second->resize(64));
    auto const before = freeSlotsPerDomain(manager->storage());
    auto const version = manager->getReuseStateVersion();
    for (bool discard : {false, true})
    {
        EXPECT_THROW(manager->validateMemoryRelease(discard), tensorrt_llm::common::TllmException);
        EXPECT_THROW(manager->releaseGpuMemory(discard), tensorrt_llm::common::TllmException);
        EXPECT_TRUE(manager->isMemoryReady());
        EXPECT_TRUE(first->isActive());
        EXPECT_TRUE(second->isActive());
        EXPECT_EQ(freeSlotsPerDomain(manager->storage()), before);
        EXPECT_EQ(manager->getReuseStateVersion(), version);
    }
    EXPECT_TRUE(first->resize(96));
    EXPECT_TRUE(second->resize(96));
    first->close();
    second->close();
}

TEST_F(KvCacheManagerV2MockLocalityTest, FreeSlotsAreTrackedPerDomain)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig());
    auto const before = freeSlotsPerDomain(manager->storage());
    ASSERT_EQ(before.size(), 2U);
    EXPECT_GT(before[0], 0);
    EXPECT_EQ(before[0], before[1]);

    auto cache = createOn(*manager, 1);
    EXPECT_EQ(cache->localityDomainId(), std::optional<LocalityDomainId>{1});
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache->resize(64));
    auto const during = freeSlotsPerDomain(manager->storage());
    EXPECT_EQ(during[0], before[0]);
    EXPECT_LT(during[1], before[1]);

    cache->close();
    EXPECT_EQ(freeSlotsPerDomain(manager->storage()), before);

    EXPECT_THROW(createOn(*manager, 2), tensorrt_llm::common::TllmException);
    EXPECT_THROW(createOn(*manager, std::nullopt), tensorrt_llm::common::TllmException);
    auto plain = std::make_shared<KvCacheManager>(makeLocalizedConfig(false));
    EXPECT_THROW(createOn(*plain, 0), tensorrt_llm::common::TllmException);
}

TEST_F(KvCacheManagerV2MockLocalityTest, PageIndexUpperBoundCoversBothDomains)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig());
    auto cache0 = createOn(*manager, 0);
    auto cache1 = createOn(*manager, 1);
    ASSERT_TRUE(cache0->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache1->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache0->resize(128));
    ASSERT_TRUE(cache1->resize(128));

    auto const upperBound = static_cast<int>(manager->getPageIndexUpperBound(0, "key"));
    int maxIndex = -1;
    for (auto const* cache : {cache0.get(), cache1.get()})
    {
        for (int index : cache->getBasePageIndices(LayerGroupId{0}))
        {
            if (index != kBadPageIndex.value())
            {
                maxIndex = std::max(maxIndex, index);
            }
        }
    }
    EXPECT_GE(maxIndex, 0);
    EXPECT_LT(maxIndex, upperBound);

    // Both domains map into one address range; the mapped extents cover every page.
    size_t mappedPages = 0;
    for (auto const& [address, numPages] : manager->getMappedBufferViews(0, "key"))
    {
        EXPECT_NE(address, 0U);
        mappedPages += numPages;
    }
    EXPECT_GT(mappedPages, 0U);
    cache0->close();
    cache1->close();
}

// A slot's locality domain comes from the chunk its id falls in, so it stays right after one domain
// returns chunks and the other domain takes them over.
TEST_F(KvCacheManagerV2MockLocalityTest, SlotIdDeterminesTheLocalityDomain)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig());
    auto& storage = manager->storage();
    PoolGroupIndex const pg{0};
    LifeCycleId const lc{0};
    SlotCount const before = storage.numSlots(pg);
    storage.shrinkPoolGroup(kHotLevel, pg, SlotCount{1}, {}, LocalityDomainId{0});
    storage.expandPoolGroup(kHotLevel, pg, 2 * before, LocalityDomainId{1});
    storage.expandPoolGroup(kHotLevel, pg, before, LocalityDomainId{0});

    auto const freeBefore = freeSlotsPerDomain(storage);
    for (LocalityDomainId domain{0}; domain < storage.numLocalityDomains(); ++domain)
    {
        auto slots = storage.newSlotsForPoolGroup(kHotLevel, pg, freeBefore[domain.value()], {}, {}, domain);
        for (auto& slot : slots)
        {
            ASSERT_EQ(storage.localityDomainOf(kHotLevel, lc, slot.slotId()), std::optional<LocalityDomainId>{domain});
            storage.releaseSlot(lc, kHotLevel, std::move(slot));
        }
    }
    EXPECT_EQ(freeSlotsPerDomain(storage), freeBefore);
}

// A slot size with only a 16-byte power-of-two factor needs 2 MiB / 16 slots per chunk, about 16 GiB of address
// space but no extra memory, so both domains stay. An odd 4 MiB slot needs 2 Mi slots per chunk, about 8 TiB, and
// the manager keeps one domain rather than reserving three such chunks.
TEST_F(KvCacheManagerV2MockLocalityTest, OversizedChunkFallsBackToOneDomain)
{
    auto makeConfig = [](size_t slotSize)
    {
        KVCacheManagerConfig config;
        config.tokensPerBlock = 32;
        GpuCacheTierConfig gpu{256ULL << 20};
        gpu.enableLocalityDomains = true;
        config.cacheTiers.emplace_back(gpu);
        AttentionLayerConfig layer;
        layer.layerId = 0;
        layer.buffers.push_back(BufferConfig{"key", slotSize, std::nullopt});
        config.layers.emplace_back(std::move(layer));
        return config;
    };
    EXPECT_EQ(std::make_shared<KvCacheManager>(makeConfig(16384))->numLocalityDomains(), 2);
    EXPECT_EQ(std::make_shared<KvCacheManager>(makeConfig(8191 * 16))->numLocalityDomains(), 2);
    EXPECT_EQ(std::make_shared<KvCacheManager>(makeConfig((4 << 20) + 1))->numLocalityDomains(), 1);
}

// One 16 KiB-slot pool, 2 MiB physical grains, two domains: the per-domain share is the raw
// quota halved and rounded down to a grain, both at construction and on resize.
TEST_F(KvCacheManagerV2MockLocalityTest, QuotaIsSharedPerDomainConsistentlyOnInitAndResize)
{
    auto makeConfig = [](size_t quota)
    {
        KVCacheManagerConfig config;
        config.tokensPerBlock = 32;
        GpuCacheTierConfig gpu{quota};
        gpu.enableLocalityDomains = true;
        config.cacheTiers.emplace_back(gpu);
        AttentionLayerConfig layer;
        layer.layerId = 0;
        layer.buffers.push_back(BufferConfig{"key", 16384, std::nullopt});
        config.layers.emplace_back(std::move(layer));
        return config;
    };
    constexpr size_t kMiB = 1ULL << 20;
    constexpr SlotCount kSlotsPerGrain = 128;
    PoolGroupIndex const pg{0};

    for (auto const& [quotaMiB, grainsPerDomain] : std::vector<std::pair<size_t, SlotCount>>{{6, 1}, {7, 1}, {8, 2}})
    {
        auto manager = std::make_shared<KvCacheManager>(makeConfig(quotaMiB * kMiB));
        auto& storage = manager->storage();
        EXPECT_EQ(storage.numSlots(pg), grainsPerDomain * kSlotsPerGrain) << quotaMiB << " MiB at init";
        for (auto const& [resizeMiB, resizeGrains] : std::vector<std::pair<size_t, SlotCount>>{{8, 2}, {7, 1}, {6, 1}})
        {
            storage.adjustCacheLevel(kHotLevel, resizeMiB * kMiB, storage.getRatioList(kHotLevel), nullptr);
            EXPECT_EQ(storage.numSlots(pg), resizeGrains * kSlotsPerGrain) << resizeMiB << " MiB on resize";
            auto const free = freeSlotsPerDomain(storage);
            EXPECT_EQ(free[0], free[1]);
            EXPECT_EQ(free[0], resizeGrains * kSlotsPerGrain);
        }
    }
}

TEST_F(KvCacheManagerV2MockLocalityTest, ManagerResizeDecidesPerDomain)
{
    constexpr size_t kFullQuota = 256ULL << 20;
    constexpr size_t kMidQuota = 192ULL << 20;
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig());
    auto& storage = manager->storage();
    PoolGroupIndex const pg{0};
    auto const ratio = storage.getRatioList(kHotLevel);
    SlotCount const full = storage.numSlots(pg);
    ASSERT_TRUE(manager->resize(kHotLevel, kMidQuota));
    SlotCount const mid = storage.numSlots(pg);
    ASSERT_LT(mid, full);
    ASSERT_TRUE(manager->resize(kHotLevel, kFullQuota));
    ASSERT_EQ(storage.numSlots(pg), full);

    // Domain 0 above the target and domain 1 below it: one shrinks while the other grows.
    storage.shrinkPoolGroup(kHotLevel, pg, mid / 2, {}, LocalityDomainId{1});
    ASSERT_EQ(freeSlotsPerDomain(storage)[1], mid / 2);
    storage.adjustCacheLevel(kHotLevel, kMidQuota, ratio, nullptr);
    EXPECT_EQ(freeSlotsPerDomain(storage), (std::vector<SlotCount>{mid, mid}));

    // Domain 1 already at the target: only domain 0 moves.
    storage.shrinkPoolGroup(kHotLevel, pg, mid / 2, {}, LocalityDomainId{0});
    storage.adjustCacheLevel(kHotLevel, kMidQuota, ratio, nullptr);
    EXPECT_EQ(freeSlotsPerDomain(storage), (std::vector<SlotCount>{mid, mid}));

    EXPECT_THROW(storage.expandPoolGroup(kHotLevel, pg, mid, LocalityDomainId{0}), std::exception);
    EXPECT_THROW(storage.shrinkPoolGroup(kHotLevel, pg, mid, {}, LocalityDomainId{1}), std::exception);
    EXPECT_EQ(freeSlotsPerDomain(storage), (std::vector<SlotCount>{mid, mid}));
}

// A 3 MiB slot does not divide the 2 MiB grain, so each domain's backing rounds up on its own.
// Re-applying the reported quota must not lose slots.
TEST_F(KvCacheManagerV2MockLocalityTest, QuotaRoundTripKeepsCoarseSlots)
{
    constexpr size_t kMiB = 1ULL << 20;
    KVCacheManagerConfig config;
    config.tokensPerBlock = 32;
    GpuCacheTierConfig gpu{32 * kMiB};
    gpu.enableLocalityDomains = true;
    config.cacheTiers.emplace_back(gpu);
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", 3 * kMiB, std::nullopt});
    config.layers.emplace_back(std::move(layer));

    auto manager = std::make_shared<KvCacheManager>(config);
    auto& storage = manager->storage();
    PoolGroupIndex const pg{0};
    SlotCount const initial = storage.numSlots(pg);
    ASSERT_GT(initial, 0);
    size_t const perDomainBytes = (static_cast<size_t>(initial) * 3 * kMiB + 2 * kMiB - 1) / (2 * kMiB) * (2 * kMiB);
    EXPECT_EQ(manager->getQuota(kHotLevel), 2 * perDomainBytes);
    for (int i = 0; i < 2; ++i)
    {
        manager->adjust();
        EXPECT_EQ(storage.numSlots(pg), initial);
        EXPECT_EQ(freeSlotsPerDomain(storage), (std::vector<SlotCount>{initial, initial}));
        EXPECT_EQ(manager->getQuota(kHotLevel), 2 * perDomainBytes);
    }
}

TEST_F(KvCacheManagerV2MockLocalityTest, SecondaryGpuTierIsRejectedWhenLocalized)
{
    auto config = makeLocalizedConfig();
    config.cacheTiers.emplace_back(GpuCacheTierConfig{64ULL << 20});
    try
    {
        KvCacheManager manager(config);
        FAIL() << "a localized manager accepted a secondary GPU tier";
    }
    catch (std::invalid_argument const& e)
    {
        EXPECT_NE(std::string(e.what()).find("Locality domains"), std::string::npos) << e.what();
    }
}

TEST_F(KvCacheManagerV2MockLocalityTest, UtilizationIsReportedPerDomain)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig());
    auto& storage = manager->storage();
    auto const capacity = storage.numSlots(PoolGroupIndex{0});
    auto cache = createOn(*manager, 1);
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache->resize(static_cast<int>(capacity) / 2 * 32));

    EXPECT_FLOAT_EQ(storage.getUtilization(kHotLevel, LocalityDomainId{0}).at(PoolGroupIndex{0}), 0.f);
    EXPECT_GT(storage.getUtilization(kHotLevel, LocalityDomainId{1}).at(PoolGroupIndex{0}), 0.4f);
    EXPECT_LT(storage.getUtilization(kHotLevel).at(PoolGroupIndex{0}), 0.35f);
    cache->close();
}

TEST_F(KvCacheManagerV2MockLocalityTest, PrefixReuseCrossesDomains)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig());
    auto const all = tokens(64);
    TokenSpan const prefix{all.data(), static_cast<int>(all.size()) - 1};
    auto first = createOn(*manager, 0, prefix);
    commitAndClose(*first, all, 128);

    auto otherDomain = createOn(*manager, 1, prefix);
    EXPECT_GT(otherDomain->numCommittedTokens(), 0);
    EXPECT_EQ(manager->probeReuseDomains({}, prefix), (std::vector<int>{2, 0}));
    otherDomain->close();
}

TEST_F(KvCacheManagerV2MockLocalityTest, AllocationFallsBackToTheOtherDomain)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig());
    auto& storage = manager->storage();
    PoolGroupIndex const pg{0};
    storage.shrinkPoolGroup(kHotLevel, pg, SlotCount{1}, {}, LocalityDomainId{0});
    auto const before = freeSlotsPerDomain(storage);
    ASSERT_EQ(before[0], 1);

    // Domain 0 has one free slot; the rest of the request lands on domain 1 instead of failing.
    auto cache = createOn(*manager, 0);
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache->resize(128));
    auto const during = freeSlotsPerDomain(storage);
    EXPECT_EQ(during[0], 0);
    EXPECT_LT(during[1], before[1]);
    cache->close();
}

TEST_F(KvCacheManagerV2MockLocalityTest, AllocationEvictsItsOwnDomainBeforeSpilling)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig());
    auto& storage = manager->storage();
    storage.shrinkPoolGroup(kHotLevel, PoolGroupIndex{0}, SlotCount{4}, {}, LocalityDomainId{0});
    auto cached = createOn(*manager, 0);
    commitAndClose(*cached, tokens(128), 128);
    auto const before = freeSlotsPerDomain(storage);
    ASSERT_EQ(before[0], 0);

    // Domain 0 holds only cached pages while domain 1 is empty: the new pages replace domain 0's cache.
    auto cache = createOn(*manager, 0);
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache->resize(64));
    EXPECT_EQ(freeSlotsPerDomain(storage), before);
    cache->close();
}

TEST_F(KvCacheManagerV2MockLocalityTest, SplitTokensMustBeAWholeNumberOfBlocks)
{
    EXPECT_THROW(std::make_shared<KvCacheManager>(makeLocalizedConfig(true, 48)), tensorrt_llm::common::TllmException);
    EXPECT_EQ(std::make_shared<KvCacheManager>(makeLocalizedConfig(true, 64))->localityDomainSplitBlocks(), 2);
    EXPECT_EQ(std::make_shared<KvCacheManager>(makeLocalizedConfig(false, 64))->localityDomainSplitBlocks(), 0);
}

TEST_F(KvCacheManagerV2MockLocalityTest, PerSplitPlacementAlternatesDomains)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig(true, 64));
    for (int home : {0, 1})
    {
        auto cache = createOn(*manager, home);
        ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
        ASSERT_TRUE(cache->resize(8 * 32));
        EXPECT_EQ(blockDomains(*manager, *cache), splitDomains(home, 8));
        for (int block = 0; block < 8; ++block)
        {
            EXPECT_EQ(cache->blockLocalityDomainId(BlockOrdinal{block}), LocalityDomainId{(block / 2 + home) % 2});
        }
        cache->close();
    }
}

TEST_F(KvCacheManagerV2MockLocalityTest, PerSplitPlacementFollowsDecodeGrowth)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig(true, 64));
    auto cache = createOn(*manager, 1);
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache->resize(40));
    for (int capacity = 41; capacity <= 9 * 32; ++capacity)
    {
        ASSERT_TRUE(cache->resize(capacity));
    }
    EXPECT_EQ(blockDomains(*manager, *cache), splitDomains(1, 9));
    cache->close();
}

TEST_F(KvCacheManagerV2MockLocalityTest, PerSplitPlacementFallsBackWhenADomainIsFull)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig(true, 64));
    auto& storage = manager->storage();
    storage.shrinkPoolGroup(kHotLevel, PoolGroupIndex{0}, SlotCount{1}, {}, LocalityDomainId{1});
    auto const before = freeSlotsPerDomain(storage);
    ASSERT_EQ(before[1], 1);

    // Blocks 2, 3, 6 and 7 want domain 1, which has one slot; the other three land on domain 0.
    auto cache = createOn(*manager, 0);
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache->resize(8 * 32));
    auto const domains = blockDomains(*manager, *cache);
    EXPECT_EQ(std::count(domains.begin(), domains.end(), std::optional<int>{1}), 1);
    EXPECT_EQ(std::count(domains.begin(), domains.end(), std::optional<int>{0}), 7);
    for (int block : {0, 1, 4, 5})
    {
        EXPECT_EQ(domains[block], std::optional<int>{0});
    }
    EXPECT_EQ(freeSlotsPerDomain(storage)[1], 0);
    cache->close();
    EXPECT_EQ(freeSlotsPerDomain(storage), before);
}

TEST_F(KvCacheManagerV2MockLocalityTest, PerSplitPlacementEvictsTheTargetDomainBeforeSpilling)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig(true, 64));
    auto& storage = manager->storage();
    storage.shrinkPoolGroup(kHotLevel, PoolGroupIndex{0}, SlotCount{4}, {}, LocalityDomainId{1});
    // Home 1 puts blocks 0, 1, 4 and 5 on domain 1: four cached pages fill it.
    auto cached = createOn(*manager, 1);
    commitAndClose(*cached, tokens(6 * 32), 6 * 32);
    ASSERT_EQ(freeSlotsPerDomain(storage)[1], 0);

    // Blocks 2 and 3 of a home-0 request want domain 1 and replace its cached pages instead of spilling.
    auto cache = createOn(*manager, 0);
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache->resize(4 * 32));
    EXPECT_EQ(blockDomains(*manager, *cache), splitDomains(0, 4));
    cache->close();
}

TEST_F(KvCacheManagerV2MockLocalityTest, PerSplitPrefixReuseKeepsPagesWhereTheyAre)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig(true, 64));
    auto const all = tokens(4 * 32 + 1);
    TokenSpan const prefix{all.data(), 4 * 32};
    auto first = createOn(*manager, 0, prefix);
    commitAndClose(*first, all, 6 * 32);

    // Placed by home 0, every cached page is where a home-0 request wants it.
    auto const probe = manager->probeReuseDomains({}, prefix);
    EXPECT_GT(probe[0], 0);
    EXPECT_EQ(probe[1], 0);

    // A home-1 request reuses them across both domains; only its new blocks follow its own splits.
    auto second = createOn(*manager, 1, prefix);
    int const reusedBlocks = second->numCommittedTokens() / 32;
    ASSERT_GT(reusedBlocks, 0);
    ASSERT_TRUE(second->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(second->resize(8 * 32));
    auto const domains = blockDomains(*manager, *second);
    auto expected = splitDomains(0, reusedBlocks);
    auto const fresh = splitDomains(1, 8, reusedBlocks);
    expected.insert(expected.end(), fresh.begin(), fresh.end());
    EXPECT_EQ(domains, expected);
    second->close();
}

TEST_F(KvCacheManagerV2MockLocalityTest, PerSplitRestoreLandsOnTheSplitsDomain)
{
    auto config = makeLocalizedConfig(true, 64);
    config.cacheTiers.emplace_back(HostCacheTierConfig{64 << 20});
    auto manager = std::make_shared<KvCacheManager>(std::move(config));
    manager->storage().shrinkPoolGroup(kHotLevel, PoolGroupIndex{0}, SlotCount{2}, {}, LocalityDomainId{1});
    auto const all = tokens(4 * 32 + 1);
    TokenSpan const prefix{all.data(), 4 * 32};
    // Home 0 puts blocks 2 and 3 on domain 1 and fills it.
    auto first = createOn(*manager, 0, prefix);
    commitAndClose(*first, all, 6 * 32);
    auto const hotBefore = manager->probeReuseDomains({}, prefix);

    // A home-1 request's first split wants domain 1 and evicts the cached blocks 2 and 3 to the host tier.
    auto filler = createOn(*manager, 1);
    ASSERT_TRUE(filler->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(filler->resize(2 * 32));
    filler->close();
    ASSERT_LT(manager->probeReuseDomains({}, prefix)[0], hotBefore[0]);

    // Only the second split is cold, so the restore is one domain group: it must use that split's domain.
    auto second = createOn(*manager, 0, prefix);
    ASSERT_TRUE(second->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(second->resize(4 * 32));
    EXPECT_EQ(blockDomains(*manager, *second), splitDomains(0, 4));
    second->close();
}

TEST_F(KvCacheManagerV2MockLocalityTest, PerSplitPlacementCoversNewBeams)
{
    auto config = makeLocalizedConfig(true, 64);
    config.enablePartialCommit = false;
    auto manager = std::make_shared<KvCacheManager>(config);
    auto cache = createOn(*manager, 1, {}, /*expectedPromptLength=*/2 * 32);
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache->resize(6 * 32));
    cache->setBeamWidth(BeamIndex{2});
    EXPECT_EQ(blockDomains(*manager, *cache), splitDomains(1, 6));
    auto const beam1 = blockDomains(*manager, *cache, BeamIndex{1});
    EXPECT_EQ(std::vector<std::optional<int>>(beam1.begin() + 2, beam1.end()), splitDomains(1, 6, 2));
    ASSERT_TRUE(cache->resize(8 * 32));
    EXPECT_EQ(blockDomains(*manager, *cache, BeamIndex{1}).back(), std::optional<int>{(7 / 2 + 1) % 2});
    cache->close();
}

TEST_F(KvCacheManagerV2MockLocalityTest, PerRequestPlacementWithoutSplitTokens)
{
    auto manager = std::make_shared<KvCacheManager>(makeLocalizedConfig(true, 0));
    auto cache = createOn(*manager, 1);
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache->resize(8 * 32));
    EXPECT_EQ(blockDomains(*manager, *cache), std::vector<std::optional<int>>(8, 1));
    EXPECT_EQ(cache->blockLocalityDomainId(BlockOrdinal{3}), LocalityDomainId{1});
    cache->close();
}

} // namespace
