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
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/introspection.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/page.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/pendingStats.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/stats.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storageManager.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeConfig;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeHybridTieredConfig;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeMlaRegionConfig;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeTieredConfig;

class ReplayCacheTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        ASSERT_EQ(cudaStreamCreate(&mStream), cudaSuccess);
    }

    void TearDown() override
    {
        EXPECT_EQ(cudaStreamDestroy(mStream), cudaSuccess);
    }

    static std::vector<TokenIdExt> makeTokens(int length)
    {
        std::vector<TokenIdExt> tokens;
        for (int i = 0; i < length; ++i)
        {
            tokens.emplace_back(TokenId{i});
        }
        return tokens;
    }

    static void addWindow(KVCacheManagerConfig& config, int id, int window, ReusePolicy policy, int sinks = 0)
    {
        auto layer = std::get<AttentionLayerConfig>(config.layers.front());
        layer.layerId = id;
        layer.slidingWindowSize = window;
        layer.numSinkTokens = sinks;
        layer.reusePolicy = policy;
        config.layers.emplace_back(layer);
    }

    cudaStream_t mStream{};
};

TEST_F(ReplayCacheTest, MatchReportsTheReuseAlignmentGivesUp)
{
    // makeConfig(): 4-token blocks. Two committed blocks, matched with a 1-token backoff,
    // leave 7 reusable tokens; aligning to whole blocks rounds that down to 4.
    auto manager = std::make_shared<KvCacheManager>(makeConfig());
    std::vector<TokenIdExt> tokens;
    for (int i = 0; i < 8; ++i)
    {
        tokens.emplace_back(TokenId{i});
    }
    TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};
    {
        auto source = manager->createKvCache({}, span, 1);
        ASSERT_TRUE(source->resume(mStream));
        ASSERT_TRUE(source->resize(8));
        source->commit(span);
        source->close();
    }
    auto const& tree = manager->radixTree();
    auto const aligned = tree.match({}, span, false, false, /*backoff=*/1, false, /*alignment=*/4);
    EXPECT_EQ(aligned.numTokens, 4);
    EXPECT_EQ(aligned.numReusableTokensBeforeAlignment, 7);
    auto const unaligned = tree.match({}, span, false, false, /*backoff=*/1, false, /*alignment=*/1);
    EXPECT_EQ(unaligned.numTokens, 7);
    EXPECT_EQ(unaligned.numReusableTokensBeforeAlignment, 7);
    manager->shutdown();
}

TEST_F(ReplayCacheTest, GlobalReuseKeepsPrivateAttentionUnpublished)
{
    for (int length : {23, 24})
    {
        SCOPED_TRACE(length);
        auto config = makeConfig();
        addWindow(config, 1, 8, ReusePolicy::PRIVATE);
        auto manager = std::make_shared<KvCacheManager>(config);
        auto const globalLc = manager->getLayerGroupId(LayerId{0});
        auto const privateLc = manager->getLayerGroupId(LayerId{1});
        auto const tokens = makeTokens(length);
        TokenSpan const tokenSpan{tokens.data(), static_cast<int>(tokens.size())};
        auto first = manager->createKvCache({}, tokenSpan, 1);
        ASSERT_TRUE(first->resume(mStream));
        ASSERT_TRUE(first->resize(length));
        first->commit(tokenSpan);
        first->stopCommitting();
        auto second = manager->createKvCache({}, tokenSpan, 2);
        EXPECT_EQ(second->numCommittedTokens(), length);
        auto& storage = manager->storage();
        auto const group = storage.getPoolGroupIndex(kHotLevel, privateLc);
        auto reservations
            = storage.newSlotsForPoolGroup(kHotLevel, group, storage.getStatistics(kHotLevel, group).free);
        for (int attempt = 0; attempt < 3; ++attempt)
        {
            EXPECT_FALSE(second->resume(mStream));
            EXPECT_FALSE(second->isActive());
            EXPECT_EQ(second->numCommittedTokens(), length);
        }
        for (auto& slot : reservations)
        {
            storage.releaseSlot(privateLc, kHotLevel, std::move(slot));
        }
        ASSERT_TRUE(second->resume(mStream));
        auto firstPrivate = first->getBasePageIndices(privateLc);
        auto secondPrivate = second->getBasePageIndices(privateLc);
        EXPECT_NE(firstPrivate[5], secondPrivate[5]);
        auto firstGlobal = first->getBasePageIndices(globalLc);
        auto secondGlobal = second->getBasePageIndices(globalLc);
        EXPECT_EQ(firstGlobal[0], secondGlobal[0]);
        EXPECT_EQ(firstGlobal[5] == secondGlobal[5], length % 4 == 0);
        {
            auto match = manager->radixTree().match({}, tokenSpan, false, true);
            EXPECT_EQ(match.numTokens, length);
            for (auto const* block : match.blocks)
            {
                EXPECT_EQ(block->getPage(privateLc), nullptr);
                EXPECT_NE(block->getPage(globalLc), nullptr);
            }
        }
        second->suspend();
        ASSERT_TRUE(second->resume(mStream));
        second->close();
        first->close();
        manager->shutdown();
    }
}

TEST_F(ReplayCacheTest, ConcurrentRebaseDoesNotResurrectRetiredPages)
{
    auto const tokens = makeTokens(24);
    TokenSpan const tokenSpan{tokens.data(), static_cast<int>(tokens.size())};
    for (auto policy : {ReusePolicy::REQUIRED, ReusePolicy::PRIVATE, ReusePolicy::OPTIONAL})
    {
        SCOPED_TRACE(static_cast<int>(policy));
        auto config = makeConfig();
        if (policy != ReusePolicy::REQUIRED)
        {
            addWindow(config, 1, 8, policy);
        }
        auto manager = std::make_shared<KvCacheManager>(config);
        auto first = manager->createKvCache({}, tokenSpan, 1);
        auto second = manager->createKvCache({}, tokenSpan, 2);
        ASSERT_TRUE(first->resume(mStream));
        ASSERT_TRUE(second->resume(mStream));
        ASSERT_TRUE(first->resize(24));
        ASSERT_TRUE(second->resize(24));
        auto const globalLc = manager->getLayerGroupId(LayerId{0});
        EXPECT_NE(first->getBasePageIndices(globalLc)[5], second->getBasePageIndices(globalLc)[5]);
        first->commit(tokenSpan);
        second->commit(tokenSpan);
        EXPECT_EQ(first->getBasePageIndices(globalLc)[5], second->getBasePageIndices(globalLc)[5]);
        if (policy != ReusePolicy::REQUIRED)
        {
            auto const privateLc = manager->getLayerGroupId(LayerId{1});
            EXPECT_EQ(first->getBasePageIndices(privateLc)[5] == second->getBasePageIndices(privateLc)[5],
                policy == ReusePolicy::OPTIONAL);
        }
        second->close();
        first->close();
        manager->shutdown();
    }
}

TEST_F(ReplayCacheTest, ShrinkReleasesRetiredLocksBeforeVariantChanges)
{
    for (bool privateState : {false, true})
    {
        SCOPED_TRACE(privateState);
        auto config = makeConfig();
        addWindow(config, 1, 8, privateState ? ReusePolicy::PRIVATE : ReusePolicy::REQUIRED);
        auto manager = std::make_shared<KvCacheManager>(config);
        auto cache = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(cache->resume(mStream));
        ASSERT_TRUE(cache->resize(40));
        for (int capacity = 39; capacity >= 1; --capacity)
        {
            ASSERT_TRUE(cache->resize(capacity));
        }
        // Grow again to check that retired slots and page indices were returned.
        ASSERT_TRUE(cache->resize(40));
        cache->close();
        manager->shutdown();
    }
}

TEST_F(ReplayCacheTest, SsmSnapshotLocksDoNotUseAttentionPageIndices)
{
    auto config = makeConfig();
    config.commitMinSnapshot = true;
    SsmLayerConfig ssm;
    ssm.layerId = 1;
    ssm.buffers.push_back(BufferConfig{"state", 4096, std::nullopt});
    config.layers.emplace_back(ssm);
    auto manager = std::make_shared<KvCacheManager>(config);
    auto const tokens = makeTokens(12);
    TokenSpan const tokenSpan{tokens.data(), static_cast<int>(tokens.size())};
    auto first = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(first->resume(mStream));
    ASSERT_TRUE(first->resize(12));
    first->commit(tokenSpan);
    first->suspend();
    ASSERT_TRUE(first->resume(mStream));
    first->close();
    auto reused = manager->createKvCache({}, tokenSpan, 2);
    EXPECT_EQ(reused->numCommittedTokens(), 12);
    ASSERT_TRUE(reused->resume(mStream));
    reused->close();
    manager->shutdown();
}

TEST_F(ReplayCacheTest, MixedSsmPoliciesRestoreStateAndCopyEveryBeam)
{
    for (int length : {7, 8})
    {
        SCOPED_TRACE(length);
        auto config = makeConfig();
        config.commitMinSnapshot = true;
        config.enablePartialCommit = false;
        std::array<ReusePolicy, 4> const policies{
            ReusePolicy::REQUIRED, ReusePolicy::OPTIONAL, ReusePolicy::PRIVATE, ReusePolicy::REQUIRED};
        for (int i = 0; i < static_cast<int>(policies.size()); ++i)
        {
            SsmLayerConfig layer;
            layer.layerId = i + 1;
            layer.buffers = {BufferConfig{"state", 4096}, BufferConfig{"conv", 4096}};
            layer.reusePolicy = policies[i];
            config.layers.emplace_back(layer);
        }
        auto manager = std::make_shared<KvCacheManager>(config);
        auto const required = manager->getLayerGroupId(1);
        auto const optional = manager->getLayerGroupId(2);
        auto const privateGroup = manager->getLayerGroupId(3);
        EXPECT_EQ(required, manager->getLayerGroupId(4));
        EXPECT_NE(required, optional);
        EXPECT_NE(optional, privateGroup);
        auto const tokens = makeTokens(length);
        TokenSpan const span{tokens.data(), length};
        auto address = [&](KvCache const& cache, int layer, DataRole const& role, int beam = 0)
        {
            auto const group = manager->getLayerGroupId(layer);
            auto const slot = cache.getSsmBlockBaseIndex(group, BeamIndex{beam});
            return manager->getMemPoolBaseAddress(layer, role)
                + static_cast<size_t>(slot) * manager->getPageIndexScale(layer, role)
                * manager->getPageStride(layer, role);
        };
        auto fill = [&](KvCache const& cache, int layer, DataRole const& role, int pattern)
        {
            EXPECT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address(cache, layer, role)), pattern, 4096, mStream),
                cudaSuccess);
        };
        auto check = [&](KvCache const& cache, int layer, DataRole const& role, int beam, uint8_t pattern)
        {
            EXPECT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
            std::vector<uint8_t> data(4096);
            EXPECT_EQ(cudaMemcpy(data.data(), reinterpret_cast<void const*>(address(cache, layer, role, beam)),
                          data.size(), cudaMemcpyDeviceToHost),
                cudaSuccess);
            EXPECT_TRUE(std::all_of(data.begin(), data.end(), [pattern](uint8_t value) { return value == pattern; }));
        };
        auto source = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(source->resume(mStream));
        ASSERT_TRUE(source->resize(length));
        for (int layer = 1; layer <= 4; ++layer)
        {
            fill(*source, layer, "state", 10 + layer);
            fill(*source, layer, "conv", 20 + layer);
        }
        source->commit(span);
        source->stopCommitting();
        auto reader = manager->createKvCache({}, span, 2, {}, length);
        ASSERT_EQ(reader->numCommittedTokens(), length);
        EXPECT_TRUE(reader->reuseStatus()[required.value()].complete);
        EXPECT_TRUE(reader->reuseStatus()[optional.value()].complete);
        EXPECT_FALSE(reader->reuseStatus()[privateGroup.value()].complete);
        EXPECT_EQ(
            reader->reuseStatus()[optional.value()].coverage, (std::vector<std::pair<int, int>>{{length, length}}));
        EXPECT_THROW(reader->resume(mStream, std::vector<LifeCycleId>{privateGroup}), std::invalid_argument);
        ASSERT_TRUE(reader->resume(mStream, std::vector<LifeCycleId>{optional}));
        reader->commitPendingStats();
        auto const snapshotStats = manager->getAndResetSsmSnapshotIterationStats();
        ASSERT_EQ(snapshotStats.size(), 2);
        for (auto group : {required, optional})
        {
            ASSERT_EQ(snapshotStats.count(group), 1);
            auto const& stats = snapshotStats.at(group);
            EXPECT_EQ(stats.iterSnapshotLookups, 1);
            EXPECT_EQ(stats.iterSnapshotHits, 1);
            EXPECT_EQ(stats.iterSnapshotMisses, 0);
            EXPECT_EQ(stats.iterReusedTokens, length);
        }
        for (int layer : {1, 2, 4})
        {
            check(*reader, layer, "state", 0, 10 + layer);
            check(*reader, layer, "conv", 0, 20 + layer);
        }
        EXPECT_NE(address(*source, 3, "state"), address(*reader, 3, "state"));
        fill(*reader, 3, "state", 13);
        fill(*reader, 3, "conv", 23);
        ASSERT_TRUE(reader->resize(length + 4));
        reader->setBeamWidth(BeamIndex{3});
        for (int layer = 1; layer <= 4; ++layer)
        {
            for (int beam = 0; beam < 3; ++beam)
            {
                check(*reader, layer, "state", beam, 10 + layer);
                check(*reader, layer, "conv", beam, 20 + layer);
            }
        }
        reader->suspend();
        ASSERT_TRUE(reader->resume(mStream));
        reader->setBeamWidth(BeamIndex{1});
        reader->commitPendingStats();
        EXPECT_TRUE(manager->getAndResetSsmSnapshotIterationStats().empty());
        reader->suspend();
        reader->close();
        source->close();
        manager->shutdown();
    }
}

TEST_F(ReplayCacheTest, OptionalSsmRequiresExactEndpointAndDoesNotLimitAttentionReuse)
{
    for (auto policy : {ReusePolicy::OPTIONAL, ReusePolicy::PRIVATE})
    {
        auto config = makeConfig();
        config.commitMinSnapshot = true;
        config.layers.emplace_back(SsmLayerConfig{1, {BufferConfig{"state", 4096}}, policy});
        auto manager = std::make_shared<KvCacheManager>(config);
        auto const group = manager->getLayerGroupId(1);
        auto const tokens = makeTokens(8);
        TokenSpan const full{tokens.data(), 8};
        auto source = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(source->resume(mStream));
        ASSERT_TRUE(source->resize(8));
        source->commit(full, true);
        source->close();
        for (int length : {7, 8})
        {
            SCOPED_TRACE(length);
            auto reader = manager->createKvCache({}, TokenSpan{tokens.data(), length}, 2);
            EXPECT_EQ(reader->numCommittedTokens(), length);
            bool const available = policy == ReusePolicy::OPTIONAL && length == 8;
            EXPECT_EQ(reader->reuseStatus()[group.value()].complete, available);
            if (!available)
            {
                EXPECT_THROW(reader->resume(mStream, std::vector<LifeCycleId>{group}), std::invalid_argument);
            }
            // Unselected OPTIONAL and PRIVATE state both get writable request-local storage.
            ASSERT_TRUE(reader->resume(mStream));
            EXPECT_GE(reader->getSsmBlockBaseIndex(group), 0);
            reader->commitPendingStats();
            EXPECT_TRUE(manager->getAndResetSsmSnapshotIterationStats().empty());
            reader->suspend();
            ASSERT_TRUE(reader->resume(mStream));
            reader->commitPendingStats();
            EXPECT_TRUE(manager->getAndResetSsmSnapshotIterationStats().empty());
            reader->suspend();
            reader->close();
        }
        manager->shutdown();
    }
}

TEST_F(ReplayCacheTest, OptionalSsmEvictionPreservesRequiredPrefix)
{
    auto config = makeConfig();
    config.commitMinSnapshot = true;
    config.layers.emplace_back(SsmLayerConfig{1, {BufferConfig{"state", 4096}}, ReusePolicy::REQUIRED});
    config.layers.emplace_back(SsmLayerConfig{2, {BufferConfig{"state", 4096}}, ReusePolicy::OPTIONAL});
    auto manager = std::make_shared<KvCacheManager>(config);
    auto const optional = manager->getLayerGroupId(2);
    auto const tokens = makeTokens(8);
    TokenSpan const span{tokens.data(), 8};
    auto source = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(source->resume(mStream));
    ASSERT_TRUE(source->resize(8));
    source->commit(span, true);
    source->close();
    auto& storage = manager->storage();
    auto const pool = storage.getPoolGroupIndex(kHotLevel, optional);
    auto const stats = storage.getStatistics(kHotLevel, pool);
    auto reservations = storage.newSlotsForPoolGroup(kHotLevel, pool, stats.free + stats.evictable);
    EXPECT_EQ(manager->probeReuse({}, span), 8);
    auto reader = manager->createKvCache({}, span, 2);
    EXPECT_EQ(reader->numCommittedTokens(), 8);
    EXPECT_FALSE(reader->reuseStatus()[optional.value()].complete);
    EXPECT_FALSE(reader->resume(mStream));
    for (auto& slot : reservations)
        storage.releaseSlot(optional, kHotLevel, std::move(slot));
    ASSERT_TRUE(reader->resume(mStream));
    reader->stopCommitting();
    auto drop = reader->planCommittedBlockDrop();
    EXPECT_NE(drop, nullptr);
    if (drop)
        drop->drop();
    reader->close();
    manager->shutdown();
}

// One buffer of an SSM layer whose recurrent state is REQUIRED while its replay buffers override the
// layer's policy with PRIVATE.
struct SplitSsmBuffer
{
    LayerId layer;
    DataRole role;
    size_t size;
    bool isPrivate;
    // Distinct fill byte of this buffer.
    uint8_t pattern;
};

// Layers 1-3 each keep two REQUIRED state roles and two PRIVATE replay roles. Layer 1 also owns a
// PRIVATE role the other layers lack, like a request-wide counter stored once.
std::vector<SplitSsmBuffer> splitSsmBuffers()
{
    std::vector<SplitSsmBuffer> buffers;
    for (LayerId layer = 1; layer <= 3; ++layer)
    {
        auto const pattern = [layer](int role) { return static_cast<uint8_t>(layer * 32 + role * 4); };
        buffers.push_back({layer, "state", 4096, false, pattern(0)});
        buffers.push_back({layer, "conv", 4096, false, pattern(1)});
        buffers.push_back({layer, "old_x", 4096, true, pattern(2)});
        buffers.push_back({layer, "old_dt", 1024, true, pattern(3)});
        if (layer == 1)
        {
            buffers.push_back({layer, "count", 512, true, pattern(4)});
        }
    }
    return buffers;
}

// How makeSplitSsmConfig() declares the PRIVATE replay buffers.
enum class SplitSsmReplay
{
    kBufferOverrides, //!< BufferConfig::reusePolicy on each SSM layer.
    kRegion,          //!< One request region named "replay", sized by ratio.
    kFixedRegion,     //!< The same region with kSplitSsmFixedSlots slots.
    //! The fixed region, declared after the REQUIRED request region "recurrent", which holds the
    //! state and conv buffers; the SSM layers keep no buffers of their own.
    kRecurrentRegion,
};

constexpr std::int64_t kSplitSsmFixedSlots = 8;

std::string toString(SplitSsmReplay replay)
{
    switch (replay)
    {
    case SplitSsmReplay::kBufferOverrides: return "buffer overrides";
    case SplitSsmReplay::kRegion: return "region";
    case SplitSsmReplay::kFixedRegion: return "fixed region";
    case SplitSsmReplay::kRecurrentRegion: return "recurrent region";
    }
    return "unknown";
}

KVCacheManagerConfig makeSplitSsmConfig(bool withHostTier, SplitSsmReplay replay = SplitSsmReplay::kBufferOverrides)
{
    auto config = makeConfig();
    config.commitMinSnapshot = true;
    config.enablePartialCommit = false;
    if (withHostTier)
    {
        config.cacheTiers.emplace_back(HostCacheTierConfig{4 << 20});
    }
    bool const asRegion = replay != SplitSsmReplay::kBufferOverrides;
    bool const recurrentAsRegion = replay == SplitSsmReplay::kRecurrentRegion;
    RegionConfig recurrent{.name = "recurrent", .reusePolicy = ReusePolicy::REQUIRED};
    RegionConfig region{.name = "replay"};
    if (replay == SplitSsmReplay::kFixedRegion || recurrentAsRegion)
    {
        region.fixedSlotCount = kSplitSsmFixedSlots;
    }
    std::map<LayerId, SsmLayerConfig> layers;
    for (auto const& buffer : splitSsmBuffers())
    {
        auto& layer = layers[buffer.layer];
        layer.layerId = buffer.layer;
        if (buffer.isPrivate ? asRegion : recurrentAsRegion)
        {
            (buffer.isPrivate ? region : recurrent)
                .buffers.push_back(RegionBuffer{
                    .layerId = buffer.layer, .buffer = BufferConfig{.role = buffer.role, .size = buffer.size}});
            continue;
        }
        layer.buffers.push_back(BufferConfig{.role = buffer.role,
            .size = buffer.size,
            .reusePolicy = buffer.isPrivate ? std::optional<ReusePolicy>{ReusePolicy::PRIVATE} : std::nullopt});
    }
    for (auto& [layerId, layer] : layers)
    {
        config.layers.emplace_back(std::move(layer));
    }
    if (recurrentAsRegion)
    {
        config.regions.push_back(std::move(recurrent));
    }
    if (asRegion)
    {
        config.regions.push_back(std::move(region));
    }
    return config;
}

// Address of a buffer within the SSM page that `beam` of `cache` currently holds.
MemAddress ssmBufferAddress(KvCacheManager const& manager, KvCache const& cache, SplitSsmBuffer const& buffer, int beam)
{
    auto const slot = cache.getSsmBlockBaseIndex(manager.getBufferGroupId(buffer.layer, buffer.role), BeamIndex{beam});
    EXPECT_GE(slot, 0);
    return manager.getMemPoolBaseAddress(buffer.layer, buffer.role)
        + static_cast<size_t>(slot) * manager.getPageIndexScale(buffer.layer, buffer.role)
        * manager.getPageStride(buffer.layer, buffer.role);
}

// Fill byte of a buffer, offset by `salt` to tell writers apart.
uint8_t splitSsmPattern(SplitSsmBuffer const& buffer, int salt)
{
    return static_cast<uint8_t>(buffer.pattern + salt);
}

void fillSplitSsmBuffers(KvCacheManager const& manager, KvCache const& cache, int salt, cudaStream_t stream)
{
    for (auto const& buffer : splitSsmBuffers())
    {
        EXPECT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(ssmBufferAddress(manager, cache, buffer, 0)),
                      splitSsmPattern(buffer, salt), buffer.size, stream),
            cudaSuccess);
    }
}

TEST_F(ReplayCacheTest, SsmBufferPolicySplitsLayerAcrossGroups)
{
    auto manager = std::make_shared<KvCacheManager>(makeSplitSsmConfig(/*withHostTier=*/true));
    auto const attention = manager->getLayerGroupId(LayerId{0});
    auto const required = manager->getBufferGroupId(1, "state");
    auto const privateGroup = manager->getBufferGroupId(1, "old_x");
    EXPECT_EQ(manager->getBufferGroupId(0, "key"), attention);
    EXPECT_EQ(manager->lifeCycles().size(), LifeCycleId{3});
    EXPECT_NE(required, privateGroup);
    EXPECT_TRUE(requiresPrefixCoverage(manager->lifeCycles()[required]));
    EXPECT_TRUE(isPrivateLifeCycle(manager->lifeCycles()[privateGroup]));
    for (auto const& buffer : splitSsmBuffers())
    {
        SCOPED_TRACE(std::to_string(buffer.layer) + "/" + buffer.role);
        EXPECT_EQ(manager->getBufferGroupId(buffer.layer, buffer.role), buffer.isPrivate ? privateGroup : required);
        EXPECT_THROW(manager->getLayerGroupId(buffer.layer), tensorrt_llm::common::TllmException);
    }
    EXPECT_THROW(manager->getBufferGroupId(1, "missing"), std::out_of_range);

    EXPECT_EQ(manager->numLayers(), 4);
    auto layerIds = manager->layerIds();
    std::sort(layerIds.begin(), layerIds.end());
    EXPECT_EQ(layerIds, (std::vector<LayerId>{0, 1, 2, 3}));
    EXPECT_THROW(manager->layerGrouping(), tensorrt_llm::common::TllmException);
    auto const grouping = manager->bufferGrouping();
    ASSERT_EQ(grouping.size(), LayerGroupId{3});
    size_t count = 0;
    for (LayerGroupId group{0}; group < grouping.size(); ++group)
    {
        for (auto const& buffer : grouping[group])
        {
            EXPECT_EQ(manager->getBufferGroupId(buffer.layerId, buffer.role), group);
            ++count;
        }
    }
    EXPECT_EQ(count, manager->allBufferIds().size());
    for (auto const level : {kHotLevel, CacheLevel{1}})
    {
        EXPECT_NE(manager->storage().getPoolGroupIndex(level, required),
            manager->storage().getPoolGroupIndex(level, privateGroup));
    }

    // Each buffer's page index addresses its own lifecycle's pool: state and conv share one REQUIRED
    // pool, while the PRIVATE pools hold old_x, old_dt and count, largest first.
    std::map<DataRole, int> const scales{{"state", 6}, {"conv", 6}, {"old_x", 3}, {"old_dt", 3}, {"count", 1}};
    std::map<DataRole, int> const scratchPages{{"state", 2}, {"conv", 2}, {"old_x", 1}, {"old_dt", 1}, {"count", 1}};
    auto cache = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(cache->resume(mStream));
    ASSERT_TRUE(cache->resize(8));
    for (auto const& buffer : splitSsmBuffers())
    {
        SCOPED_TRACE(std::to_string(buffer.layer) + "/" + buffer.role);
        auto const converter = manager->getPageIndexConverter(buffer.layer, buffer.role);
        EXPECT_EQ(converter.scale, scales.at(buffer.role));
        EXPECT_EQ(converter.scale, manager->getPageIndexScale(buffer.layer, buffer.role));
        EXPECT_EQ(converter.scratchPagesPerBlock, scratchPages.at(buffer.role));
        EXPECT_EQ(manager->getPageStride(buffer.layer, buffer.role), static_cast<int>(buffer.size));
        int const slot
            = cache->getSsmBlockBaseIndex(manager->getBufferGroupId(buffer.layer, buffer.role), kDefaultBeamIndex);
        ASSERT_GE(slot, 0);
        auto const perLayerIndex = converter(std::vector<int>{slot}, PageIndexMode::PER_LAYER).at(0);
        auto const sharedIndex = converter(std::vector<int>{slot}, PageIndexMode::SHARED).at(0);
        EXPECT_EQ(manager->getMemPoolBaseAddress(buffer.layer, buffer.role, PageIndexMode::PER_LAYER)
                + static_cast<size_t>(perLayerIndex) * buffer.size,
            manager->getMemPoolBaseAddress(buffer.layer, buffer.role, PageIndexMode::SHARED)
                + static_cast<size_t>(sharedIndex) * buffer.size);
        EXPECT_EQ(ssmBufferAddress(*manager, *cache, buffer, 0),
            manager->getMemPoolBaseAddress(buffer.layer, buffer.role, PageIndexMode::SHARED)
                + static_cast<size_t>(sharedIndex) * buffer.size);
    }
    cache->close();
    manager->shutdown();
}

TEST_F(ReplayCacheTest, PrivateSsmBuffersStayOutOfSnapshotsAndFollowBeams)
{
    for (int length : {7, 8})
    {
        SCOPED_TRACE(length);
        auto manager = std::make_shared<KvCacheManager>(makeSplitSsmConfig(/*withHostTier=*/false));
        auto const required = manager->getBufferGroupId(1, "state");
        auto const privateGroup = manager->getBufferGroupId(1, "old_x");
        auto const tokens = makeTokens(length);
        TokenSpan const span{tokens.data(), length};
        auto fill = [&](KvCache const& cache, SplitSsmBuffer const& buffer, int salt)
        {
            EXPECT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(ssmBufferAddress(*manager, cache, buffer, 0)),
                          splitSsmPattern(buffer, salt), buffer.size, mStream),
                cudaSuccess);
        };
        auto check = [&](KvCache const& cache, SplitSsmBuffer const& buffer, int beam, int salt)
        {
            EXPECT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
            std::vector<uint8_t> data(buffer.size);
            EXPECT_EQ(
                cudaMemcpy(data.data(), reinterpret_cast<void const*>(ssmBufferAddress(*manager, cache, buffer, beam)),
                    data.size(), cudaMemcpyDeviceToHost),
                cudaSuccess);
            auto const pattern = splitSsmPattern(buffer, salt);
            EXPECT_TRUE(std::all_of(data.begin(), data.end(), [pattern](uint8_t value) { return value == pattern; }))
                << buffer.layer << "/" << buffer.role << " beam " << beam;
        };

        auto source = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(source->resume(mStream));
        ASSERT_TRUE(source->resize(length));
        for (auto const& buffer : splitSsmBuffers())
        {
            fill(*source, buffer, 0);
        }
        source->commit(span);
        source->stopCommitting();
        {
            auto match = manager->radixTree().match({}, span, false, true);
            ASSERT_EQ(match.numTokens, length);
            ASSERT_FALSE(match.blocks.empty());
            EXPECT_NE(match.blocks.back()->getPage(required), nullptr);
            for (auto const* block : match.blocks)
            {
                EXPECT_EQ(block->getPage(privateGroup), nullptr);
            }
        }

        // The reader restores the REQUIRED snapshot but starts from a fresh PRIVATE slot.
        auto reader = manager->createKvCache({}, span, 2, {}, length);
        ASSERT_EQ(reader->numCommittedTokens(), length);
        EXPECT_TRUE(reader->reuseStatus()[required.value()].complete);
        EXPECT_FALSE(reader->reuseStatus()[privateGroup.value()].complete);
        ASSERT_TRUE(reader->resume(mStream));
        reader->commitPendingStats();
        auto const snapshotStats = manager->getAndResetSsmSnapshotIterationStats();
        ASSERT_EQ(snapshotStats.size(), 1);
        ASSERT_EQ(snapshotStats.count(required), 1);
        EXPECT_EQ(snapshotStats.at(required).iterSnapshotHits, 1);
        for (auto const& buffer : splitSsmBuffers())
        {
            if (buffer.isPrivate)
            {
                EXPECT_NE(
                    ssmBufferAddress(*manager, *source, buffer, 0), ssmBufferAddress(*manager, *reader, buffer, 0));
                fill(*reader, buffer, 1);
            }
            else
            {
                check(*reader, buffer, 0, 0);
            }
        }

        // Beam expansion copies both lifecycles into every beam's own slot.
        ASSERT_TRUE(reader->resize(length + 4));
        reader->setBeamWidth(BeamIndex{3});
        for (int beam = 0; beam < 3; ++beam)
        {
            for (auto const& buffer : splitSsmBuffers())
            {
                check(*reader, buffer, beam, buffer.isPrivate ? 1 : 0);
                if (beam > 0)
                {
                    EXPECT_NE(ssmBufferAddress(*manager, *reader, buffer, beam),
                        ssmBufferAddress(*manager, *reader, buffer, 0));
                }
            }
        }
        reader->setBeamWidth(BeamIndex{1});
        reader->close();
        source->close();
        manager->shutdown();
    }
}

TEST_F(ReplayCacheTest, IndependentSnapshotsRequireOneCommonEndpoint)
{
    auto config = makeSplitSsmConfig(/*withHostTier=*/false, SplitSsmReplay::kRecurrentRegion);
    auto& planes = config.regions.front().buffers;
    RegionConfig extra{.name = "extra", .reusePolicy = ReusePolicy::REQUIRED};
    extra.buffers.push_back(std::move(planes.back()));
    planes.pop_back();
    config.regions.push_back(std::move(extra));

    auto manager = std::make_shared<KvCacheManager>(config);
    auto const a = manager->getRegionGroupId("recurrent");
    auto const b = manager->getRegionGroupId("extra");
    auto const tokens = makeTokens(12);
    auto source = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(source->resume(mStream));
    ASSERT_TRUE(source->resize(12));
    auto const matched = [&](int length) {
        return manager->radixTree().match({}, TokenSpan{tokens.data(), length}, false, true).numTokens;
    };
    EXPECT_FALSE(source->acquireSsmSnapshotSlot().has_value());
    auto const replay = manager->getRegionGroupId("replay");
    EXPECT_THROW(source->commitWithSnapshots(TokenSpan{tokens.data(), 4}, {replay}), LogicError);
    EXPECT_THROW(source->commitWithSnapshots(TokenSpan{tokens.data(), 4}, {a, a}), LogicError);
    EXPECT_EQ(source->numCommittedTokens(), 0);
    // A alone cannot serve any prefix. At token eight the two states agree.
    source->commitWithSnapshots(TokenSpan{tokens.data(), 4}, {a});
    EXPECT_EQ(matched(4), 0);
    fillSplitSsmBuffers(*manager, *source, 1, mStream);
    source->commit(TokenSpan{tokens.data() + 4, 4});
    EXPECT_EQ(matched(8), 8);
    // Both groups have a checkpoint in block three, but at different offsets.
    fillSplitSsmBuffers(*manager, *source, 2, mStream);
    source->commitWithSnapshots(TokenSpan{tokens.data() + 8, 2}, {b});
    EXPECT_EQ(matched(10), 8);
    source->commitWithSnapshots(TokenSpan{tokens.data() + 10, 2}, {a});
    EXPECT_EQ(matched(12), 8);
    auto reader = manager->createKvCache({}, TokenSpan{tokens.data(), 12}, 2);
    ASSERT_EQ(reader->numCommittedTokens(), 8);
    ASSERT_TRUE(reader->resume(mStream));
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    for (auto const& buffer : splitSsmBuffers())
    {
        if (!buffer.isPrivate)
        {
            uint8_t value{};
            ASSERT_EQ(cudaMemcpy(&value, reinterpret_cast<void const*>(ssmBufferAddress(*manager, *reader, buffer, 0)),
                          sizeof(value), cudaMemcpyDeviceToHost),
                cudaSuccess);
            EXPECT_EQ(value, splitSsmPattern(buffer, 1));
        }
    }
    reader->close();
    source->close();
    manager->shutdown();
}

TEST_F(ReplayCacheTest, RequiredRegionIsRestoredAtAnExactCheckpointEndpoint)
{
    // The SSM layers keep no buffers: the REQUIRED region "recurrent" is the only REQUIRED SSM lifecycle, and
    // the replay buffers are the PRIVATE region "replay".
    auto manager = std::make_shared<KvCacheManager>(
        makeSplitSsmConfig(/*withHostTier=*/false, SplitSsmReplay::kRecurrentRegion));
    auto const attention = manager->getLayerGroupId(0);
    auto const recurrent = manager->getRegionGroupId("recurrent");
    auto const replay = manager->getRegionGroupId("replay");
    ASSERT_EQ(manager->lifeCycles().requiredSsmLifeCycleId(), recurrent);
    for (auto const& buffer : splitSsmBuffers())
    {
        ASSERT_EQ(manager->getBufferGroupId(buffer.layer, buffer.role), buffer.isPrivate ? replay : recurrent);
    }
    auto const tokens = makeTokens(10);

    // Two commits leave recurrent checkpoints at tokens 8 and 10, each holding what was written before it.
    // The live state then moves on.
    auto source = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(source->resume(mStream));
    ASSERT_TRUE(source->resize(10));
    fillSplitSsmBuffers(*manager, *source, 0, mStream);
    source->commit(TokenSpan{tokens.data(), 8});
    fillSplitSsmBuffers(*manager, *source, 1, mStream);
    source->commit(TokenSpan{tokens.data() + 8, 2});
    fillSplitSsmBuffers(*manager, *source, 2, mStream);
    auto const tree = manager->radixTree().match({}, TokenSpan{tokens.data(), 10}, false, true);
    ASSERT_EQ(tree.numTokens, 10);
    ASSERT_EQ(tree.blocks.size(), BlockOrdinal{3});
    for (auto const* block : tree.blocks)
    {
        EXPECT_EQ(block->getPage(replay), nullptr);
    }

    // A reader of `length` tokens reuses `expected` of them and restores the checkpoint written with `salt`;
    // without a salt it restores none. Its replay buffers are a PRIVATE slot of its own.
    int nextId = 2;
    auto expectReuse = [&](int length, int expected, std::optional<int> salt)
    {
        SCOPED_TRACE(::testing::Message() << "length=" << length << " expected=" << expected);
        auto reader = manager->createKvCache({}, TokenSpan{tokens.data(), length}, nextId++);
        EXPECT_EQ(reader->numCommittedTokens(), expected);
        EXPECT_EQ(reader->reuseStatus()[recurrent.value()].complete, salt.has_value());
        EXPECT_FALSE(reader->reuseStatus()[replay.value()].complete);
        ASSERT_TRUE(reader->resume(mStream));
        EXPECT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        for (auto const& buffer : splitSsmBuffers())
        {
            if (buffer.isPrivate)
            {
                EXPECT_NE(
                    ssmBufferAddress(*manager, *source, buffer, 0), ssmBufferAddress(*manager, *reader, buffer, 0));
                continue;
            }
            if (!salt.has_value())
            {
                continue;
            }
            std::vector<uint8_t> data(buffer.size);
            EXPECT_EQ(
                cudaMemcpy(data.data(), reinterpret_cast<void const*>(ssmBufferAddress(*manager, *reader, buffer, 0)),
                    data.size(), cudaMemcpyDeviceToHost),
                cudaSuccess);
            auto const pattern = splitSsmPattern(buffer, *salt);
            EXPECT_TRUE(std::all_of(data.begin(), data.end(), [pattern](uint8_t value) { return value == pattern; }))
                << buffer.layer << "/" << buffer.role;
        }
        reader->close();
    };
    // Takes a page out of the tree as Block::releasePages does. A page only the tree kept is scheduled for
    // eviction; leaving it there after the unlink would keep its slot until the manager is destroyed.
    auto dropTreePage = [](Block& block, LifeCycleId lifeCycle)
    {
        CommittedPage* page = block.unlinkPage(lifeCycle);
        ASSERT_NE(page, nullptr);
        if (page->status() == PageStatus::DROPPABLE && page->scheduledForEviction())
        {
            page->manager->excludeFromEviction(*page);
        }
    };
    expectReuse(10, 10, 1);
    // No checkpoint at token 9: back off to the one at 8.
    expectReuse(9, 8, 0);
    // Without the attention page of tokens 8-9, the checkpoint at 10 lacks its attention prefix.
    dropTreePage(*tree.blocks[BlockOrdinal{2}], attention);
    expectReuse(10, 8, 0);
    // Without the checkpoint at 8 as well, no endpoint is left.
    dropTreePage(*tree.blocks[BlockOrdinal{1}], recurrent);
    expectReuse(10, 0, std::nullopt);
    source->close();
    manager->shutdown();
}

// Suspends a cache, hands its former GPU slots to other owners, and checks that resume restores every
// SSM and replay buffer elsewhere.
void checkSuspendedSsmStateSurvivesOffloadAndSlotChange(
    SplitSsmReplay replay, cudaStream_t stream, std::vector<TokenIdExt> const& tokens)
{
    SCOPED_TRACE(toString(replay));
    auto manager = std::make_shared<KvCacheManager>(makeSplitSsmConfig(/*withHostTier=*/true, replay));
    auto const required = manager->getBufferGroupId(1, "state");
    auto const privateGroup = manager->getBufferGroupId(1, "old_x");
    TokenSpan const span{tokens.data(), 8};
    auto cache = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(cache->resume(stream));
    ASSERT_TRUE(cache->resize(10));
    for (auto const& buffer : splitSsmBuffers())
    {
        EXPECT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(ssmBufferAddress(*manager, *cache, buffer, 0)),
                      splitSsmPattern(buffer, 0), buffer.size, stream),
            cudaSuccess);
    }
    cache->commit(span);
    std::map<LayerGroupId, int> oldSlots;
    for (auto const group : {required, privateGroup})
    {
        oldSlots[group] = cache->getSsmBlockBaseIndex(group);
        ASSERT_GE(oldSlots[group], 0);
    }
    cache->suspend();

    // Claim every GPU slot of both SSM pool groups. The suspended cache's held state is evicted to
    // host memory, and its former GPU slots are overwritten while this test owns them.
    auto& storage = manager->storage();
    std::vector<std::pair<LayerGroupId, Slot>> oldSlotReservations;
    for (auto const group : {required, privateGroup})
    {
        auto const pool = storage.getPoolGroupIndex(kHotLevel, group);
        auto const stats = storage.getStatistics(kHotLevel, pool);
        EXPECT_GE(stats.evictable, 1);
        auto slots = storage.newSlotsForPoolGroup(kHotLevel, pool, stats.free + stats.evictable);
        auto const coldPool = storage.getPoolGroupIndex(CacheLevel{1}, group);
        auto const coldStats = storage.getStatistics(CacheLevel{1}, coldPool);
        EXPECT_GE(coldStats.total - coldStats.free, 1);
        for (auto& slot : slots)
        {
            if (slot.slotId().value() == oldSlots[group])
            {
                oldSlotReservations.emplace_back(group, std::move(slot));
            }
            else
            {
                storage.releaseSlot(group, kHotLevel, std::move(slot));
            }
        }
    }
    ASSERT_EQ(oldSlotReservations.size(), 2);
    for (auto const& [group, slot] : oldSlotReservations)
    {
        // Offload can still be reading the recycled GPU slot on another stream.
        slot.readyEvent.waitInStream(reinterpret_cast<CudaStream>(stream));
    }
    for (auto const& buffer : splitSsmBuffers())
    {
        auto const group = manager->getBufferGroupId(buffer.layer, buffer.role);
        auto const address = manager->getMemPoolBaseAddress(buffer.layer, buffer.role)
            + static_cast<size_t>(oldSlots[group]) * manager->getPageIndexScale(buffer.layer, buffer.role)
                * manager->getPageStride(buffer.layer, buffer.role);
        EXPECT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), 0xEE, buffer.size, stream), cudaSuccess);
    }
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    ASSERT_TRUE(cache->resume(stream));
    for (auto const group : {required, privateGroup})
    {
        EXPECT_NE(cache->getSsmBlockBaseIndex(group), oldSlots[group]);
    }
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (auto const& buffer : splitSsmBuffers())
    {
        std::vector<uint8_t> data(buffer.size);
        EXPECT_EQ(cudaMemcpy(data.data(), reinterpret_cast<void const*>(ssmBufferAddress(*manager, *cache, buffer, 0)),
                      data.size(), cudaMemcpyDeviceToHost),
            cudaSuccess);
        auto const pattern = splitSsmPattern(buffer, 0);
        EXPECT_TRUE(std::all_of(data.begin(), data.end(), [pattern](uint8_t value) { return value == pattern; }))
            << buffer.layer << "/" << buffer.role;
    }
    for (auto& [group, slot] : oldSlotReservations)
    {
        storage.releaseSlot(group, kHotLevel, std::move(slot));
    }
    cache->close();
    manager->shutdown();
}

TEST_F(ReplayCacheTest, SuspendedSsmStateSurvivesOffloadAndSlotChange)
{
    for (auto const replay : {SplitSsmReplay::kBufferOverrides, SplitSsmReplay::kRegion, SplitSsmReplay::kFixedRegion,
             SplitSsmReplay::kRecurrentRegion})
    {
        checkSuspendedSsmStateSurvivesOffloadAndSlotChange(replay, mStream, makeTokens(8));
    }
}

// GPU slot count of every hot-tier pool group.
std::vector<SlotCount> hotSlotCounts(KvCacheManager const& manager)
{
    std::vector<SlotCount> counts;
    for (auto const& stats : manager.getStorageStatistics(kHotLevel))
    {
        counts.push_back(stats.total);
    }
    return counts;
}

// Hot-tier pool group of every layer group.
std::vector<int> hotPoolGroups(KvCacheManager const& manager)
{
    std::vector<int> groups;
    for (auto const poolGroup : manager.getLifeCyclePoolGroupIndices(kHotLevel))
    {
        groups.push_back(poolGroup.value());
    }
    return groups;
}

TEST_F(ReplayCacheTest, RegionLaysOutLikeItsBufferOverrides)
{
    // The same PRIVATE replay buffers, declared as per-buffer overrides and as a ratio-sized region, get the
    // same group ids, addresses and pool sizes.
    auto overrides = std::make_shared<KvCacheManager>(makeSplitSsmConfig(/*withHostTier=*/false));
    auto region = std::make_shared<KvCacheManager>(makeSplitSsmConfig(/*withHostTier=*/false, SplitSsmReplay::kRegion));
    auto const replayGroup = region->getRegionGroupId("replay");
    EXPECT_EQ(replayGroup, overrides->getBufferGroupId(1, "old_x"));
    EXPECT_THROW(static_cast<void>(region->getRegionGroupId("missing")), std::out_of_range);
    EXPECT_THROW(static_cast<void>(overrides->getRegionGroupId("replay")), std::out_of_range);
    EXPECT_EQ(std::get<SsmLifeCycle>(region->lifeCycles()[replayGroup]).regionIndex, std::optional<int>{0});
    EXPECT_EQ(region->lifeCycles().size(), overrides->lifeCycles().size());
    for (auto const& buffer : splitSsmBuffers())
    {
        SCOPED_TRACE(std::to_string(buffer.layer) + "/" + buffer.role);
        EXPECT_EQ(region->getBufferGroupId(buffer.layer, buffer.role),
            overrides->getBufferGroupId(buffer.layer, buffer.role));
        EXPECT_EQ(
            region->getPageStride(buffer.layer, buffer.role), overrides->getPageStride(buffer.layer, buffer.role));
        EXPECT_EQ(region->getPageIndexScale(buffer.layer, buffer.role),
            overrides->getPageIndexScale(buffer.layer, buffer.role));
        EXPECT_EQ(region->getPageIndexUpperBound(buffer.layer, buffer.role),
            overrides->getPageIndexUpperBound(buffer.layer, buffer.role));
    }
    EXPECT_EQ(hotPoolGroups(*region), hotPoolGroups(*overrides));
    EXPECT_EQ(hotSlotCounts(*region), hotSlotCounts(*overrides));
    region->shutdown();
    overrides->shutdown();
}

TEST_F(ReplayCacheTest, FixedRegionCapacityTakesItsSlotsBeforeRatioSizing)
{
    using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeReplayRegionConfig;
    std::map<size_t, std::vector<SlotCount>> fixedSlots;
    for (size_t const quota : {size_t{32 << 20}, size_t{64 << 20}})
    {
        SCOPED_TRACE(quota);
        auto elastic = std::make_shared<KvCacheManager>(makeReplayRegionConfig(quota, std::nullopt));
        EXPECT_EQ(hotPoolGroups(*elastic), (std::vector<int>{0, 1, 2, 2}));
        elastic->shutdown();

        auto manager = std::make_shared<KvCacheManager>(makeReplayRegionConfig(quota, 9));
        EXPECT_EQ(manager->getRegionGroupId("replay"), LifeCycleId{3});
        EXPECT_EQ(manager->getBufferGroupId(1, "old_x"), LifeCycleId{3});
        EXPECT_EQ(hotPoolGroups(*manager), (std::vector<int>{0, 1, 2, 3}));
        auto const slots = hotSlotCounts(*manager);
        ASSERT_EQ(slots.size(), 4U);
        // The supplied count at every quota; the other groups split the rest of it.
        EXPECT_EQ(slots[3], 9);
        EXPECT_EQ(manager->getQuota(kHotLevel), quota);
        EXPECT_EQ(manager->poolGroupDescs()[PoolGroupIndex{3}].numSlots, 9);
        // Both old_x buffers share each slot, at offsets 0 and 1.
        EXPECT_EQ(manager->getPageIndexUpperBound(1, "old_x"), 18U);
        EXPECT_EQ(manager->getPageIndexUpperBound(2, "old_x"), 17U);
        fixedSlots[quota] = slots;
        manager->shutdown();
    }
    for (size_t pgIdx = 0; pgIdx < 3; ++pgIdx)
    {
        EXPECT_GT(fixedSlots.at(64 << 20)[pgIdx], fixedSlots.at(32 << 20)[pgIdx]) << pgIdx;
    }

    // initialPoolRatio keeps an entry for the fixed group, which the hot tier ignores.
    std::optional<std::vector<SlotCount>> previous;
    for (float const regionWeight : {0.1F, 0.7F})
    {
        SCOPED_TRACE(regionWeight);
        auto config = makeReplayRegionConfig(32 << 20, 9);
        float const otherWeight = (1.0F - regionWeight) / 3.0F;
        config.initialPoolRatio = std::vector<float>{otherWeight, otherWeight, otherWeight, regionWeight};
        auto manager = std::make_shared<KvCacheManager>(config);
        auto const slots = hotSlotCounts(*manager);
        EXPECT_EQ(slots.at(3), 9);
        if (previous.has_value())
        {
            EXPECT_EQ(slots, *previous);
        }
        previous = slots;
        manager->shutdown();
    }
}

TEST_F(ReplayCacheTest, ResizeAndTunerLeaveFixedRegionCapacityAlone)
{
    using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeReplayRegionConfig;
    auto config = makeReplayRegionConfig(32 << 20, 9);
    config.poolRebalance.minSampledKvCaches = 4;
    config.poolRebalance.cooldownSecs = 0.0;
    config.poolRebalance.targetRatioUpdateInterval = 1;
    auto manager = std::make_shared<KvCacheManager>(config);
    EXPECT_EQ(manager->storage().getPoolGroupIndex(kHotLevel, LifeCycleId{3}), PoolGroupIndex{3});
    auto const before = hotSlotCounts(*manager);
    auto sampleCaches = [&](int count)
    {
        for (int i = 0; i < count; ++i)
        {
            auto cache = manager->createKvCache({}, {}, i);
            ASSERT_TRUE(cache->resume(mStream));
            ASSERT_TRUE(cache->resize(16));
            cache->close();
        }
    };

    // Short requests move the ratio-sized targets far from the initial 2048-token sizing. The fixed group's
    // 9 slots of 4 KiB fill one 2 MiB allocation unit, which its target must count as the current ratio
    // does, or the tuner would keep requesting adjustments that cannot change it.
    EXPECT_FLOAT_EQ(manager->storage().getRatioList(kHotLevel)[PoolGroupIndex{3}], 1.0F / 16.0F);
    sampleCaches(4);
    ASSERT_TRUE(manager->needAdjustment());
    manager->adjust();
    auto const after = hotSlotCounts(*manager);
    EXPECT_EQ(after.at(3), 9);
    EXPECT_NE(after, before);
    EXPECT_EQ(manager->getQuota(kHotLevel), size_t{32 << 20});
    EXPECT_FALSE(manager->needAdjustment());

    sampleCaches(4);
    EXPECT_FALSE(manager->needAdjustment());
    manager->adjust();
    EXPECT_EQ(hotSlotCounts(*manager), after);

    // An explicit resize moves only the ratio-sized groups.
    ASSERT_TRUE(manager->resize(kHotLevel, 48 << 20));
    auto const grown = hotSlotCounts(*manager);
    EXPECT_EQ(grown.at(3), 9);
    for (size_t pgIdx = 0; pgIdx < 3; ++pgIdx)
    {
        EXPECT_GT(grown[pgIdx], after[pgIdx]) << pgIdx;
    }
    // A quota below the floors, the fixed group among them, is refused and changes nothing.
    EXPECT_FALSE(manager->resize(kHotLevel, 2 << 20));
    EXPECT_EQ(hotSlotCounts(*manager), grown);
    EXPECT_EQ(manager->getQuota(kHotLevel), size_t{48 << 20});
    manager->shutdown();
}

TEST_F(ReplayCacheTest, FixedRegionCapacityLetsEveryOwnerResume)
{
    // The owner supplies ceil(4 / 0.8) = 5 slots for four caches: resuming the last of them finds the group
    // at exactly 80%.
    auto config = makeSplitSsmConfig(/*withHostTier=*/false, SplitSsmReplay::kFixedRegion);
    config.cacheTiers.front() = GpuCacheTierConfig{32 << 20};
    config.regions.front().fixedSlotCount = 5;
    config.maxUtilForResume = 0.8F;
    auto manager = std::make_shared<KvCacheManager>(config);
    auto& storage = manager->storage();
    auto const regionPool = storage.getPoolGroupIndex(kHotLevel, manager->getRegionGroupId("replay"));
    EXPECT_NE(regionPool, storage.getPoolGroupIndex(kHotLevel, manager->getBufferGroupId(1, "state")));
    EXPECT_EQ(storage.numSlots(regionPool), 5);

    auto check = [&](KvCache const& cache, int salt)
    {
        EXPECT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        for (auto const& buffer : splitSsmBuffers())
        {
            std::vector<uint8_t> data(buffer.size);
            EXPECT_EQ(
                cudaMemcpy(data.data(), reinterpret_cast<void const*>(ssmBufferAddress(*manager, cache, buffer, 0)),
                    data.size(), cudaMemcpyDeviceToHost),
                cudaSuccess);
            auto const pattern = splitSsmPattern(buffer, salt);
            EXPECT_TRUE(std::all_of(data.begin(), data.end(), [pattern](uint8_t value) { return value == pattern; }))
                << buffer.layer << "/" << buffer.role << " salt " << salt;
        }
    };

    std::vector<std::shared_ptr<KvCache>> caches;
    for (int i = 0; i < 4; ++i)
    {
        caches.push_back(manager->createKvCache({}, {}, i));
        ASSERT_TRUE(caches.back()->resume(mStream));
        ASSERT_TRUE(caches.back()->resize(8));
        fillSplitSsmBuffers(*manager, *caches.back(), i, mStream);
    }

    // The rebalance pattern: suspend every cache, then resume them all.
    for (auto const& cache : caches)
    {
        cache->suspend();
    }
    for (auto const& cache : caches)
    {
        ASSERT_TRUE(cache->resume(mStream));
    }
    auto const stats = storage.getStatistics(kHotLevel, regionPool);
    EXPECT_EQ(stats.total, 5);
    EXPECT_EQ(stats.free, 1);
    for (int i = 0; i < 4; ++i)
    {
        check(*caches[i], i);
    }

    // Closing a cache returns its slot.
    caches.front()->close();
    EXPECT_EQ(storage.getStatistics(kHotLevel, regionPool).free, 2);
    caches.front() = manager->createKvCache({}, {}, 4);
    ASSERT_TRUE(caches.front()->resume(mStream));
    ASSERT_TRUE(caches.front()->resize(8));
    for (auto const& cache : caches)
    {
        cache->close();
    }
    manager->shutdown();
}

TEST_F(ReplayCacheTest, FixedRegionCapacityRaisesASmallGpuQuota)
{
    // 8 MiB holds the ratio-sized layout and a 9-slot fixed group, but not 2112 slots of 4 KiB, which take
    // 5 allocation units of 2 MiB before the other groups' minimum slots. The fixed group then raises the
    // quota, as the constraint floors do, and keeps its full size.
    using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeReplayRegionConfig;
    auto small = std::make_shared<KvCacheManager>(makeReplayRegionConfig(8 << 20, 9));
    EXPECT_EQ(hotSlotCounts(*small).at(3), 9);
    small->shutdown();
    auto const manager = std::make_shared<KvCacheManager>(makeReplayRegionConfig(8 << 20, 2112));
    auto const counts = hotSlotCounts(*manager);
    EXPECT_EQ(counts.at(3), 2112);
    for (auto const count : counts)
    {
        EXPECT_GT(count, 0);
    }
    manager->shutdown();
}

TEST_F(ReplayCacheTest, PendingSsmSnapshotMovesIntoTreeWithCachePriority)
{
    auto config = makeConfig();
    config.commitMinSnapshot = true;
    SsmLayerConfig ssm;
    ssm.layerId = 1;
    ssm.buffers.push_back(BufferConfig{"state", 4096, std::nullopt});
    config.layers.emplace_back(ssm);
    auto manager = std::make_shared<KvCacheManager>(config);
    ASSERT_EQ(manager->lifeCycles().ssmLifeCycleIds().size(), 1U);
    std::optional<LifeCycleId> const ssmLc = manager->lifeCycles().ssmLifeCycleIds().front();
    auto const ssmPg = manager->storage().getPoolGroupIndex(kHotLevel, *ssmLc);
    constexpr Priority kSsmPriority = 7;
    KvCache::PriorityCb const priorityCb
        = [ssmLc](BlockOrdinal, LifeCycleId lc) { return lc == *ssmLc ? kSsmPriority : kPriorityDefault; };

    auto const tokens = makeTokens(12);
    TokenSpan const tokenSpan{tokens.data(), static_cast<int>(tokens.size())};
    auto cache = manager->createKvCache({}, {}, 1, priorityCb);
    ASSERT_TRUE(cache->resume(mStream));
    ASSERT_TRUE(cache->resize(12));
    auto const freeBefore = manager->storage().getStatistics(kHotLevel, ssmPg).free;
    auto const slot = cache->acquireSsmSnapshotSlot();
    ASSERT_TRUE(slot.has_value());
    EXPECT_EQ(cache->pendingSsmSnapshotSlot(), slot);
    EXPECT_NE(*slot, cache->getSsmBlockBaseIndex(manager->getLayerGroupId(LayerId{1})));
    EXPECT_EQ(manager->storage().getStatistics(kHotLevel, ssmPg).free, freeBefore - 1);

    ASSERT_TRUE(cache->resize(12, 8));
    cache->commit(TokenSpan{tokens.data(), 8}, /*isEnd=*/false, /*ssmFromPending=*/true);
    EXPECT_FALSE(cache->pendingSsmSnapshotSlot().has_value());
    // Moved, not copied: no further slot was taken and the tree block owns the pending slot.
    EXPECT_EQ(manager->storage().getStatistics(kHotLevel, ssmPg).free, freeBefore - 1);
    auto const match = manager->radixTree().match({}, TokenSpan{tokens.data(), 8});
    ASSERT_EQ(match.numTokens, 8);
    auto const* snapshot = match.blocks.back()->storage.at(*ssmLc);
    ASSERT_NE(snapshot, nullptr);
    EXPECT_EQ(slotIdToPageIndexValue(snapshot->slotId()), *slot);
    EXPECT_EQ(snapshot->priority(), kSsmPriority);

    ASSERT_TRUE(cache->resize(12, 12));
    cache->stopCommitting();
    cache->close();
    auto reused = manager->createKvCache({}, tokenSpan, 2);
    EXPECT_EQ(reused->numCommittedTokens(), 8);
    ASSERT_TRUE(reused->resume(mStream));
    reused->close();
    manager->shutdown();
}

TEST_F(ReplayCacheTest, PendingSsmSnapshotReleasePaths)
{
    auto config = makeConfig();
    config.commitMinSnapshot = true;
    SsmLayerConfig ssm;
    ssm.layerId = 1;
    ssm.buffers.push_back(BufferConfig{"state", 4096, std::nullopt});
    config.layers.emplace_back(ssm);
    auto manager = std::make_shared<KvCacheManager>(config);
    ASSERT_EQ(manager->lifeCycles().ssmLifeCycleIds().size(), 1U);
    std::optional<LifeCycleId> const ssmLc = manager->lifeCycles().ssmLifeCycleIds().front();
    auto const ssmPg = manager->storage().getPoolGroupIndex(kHotLevel, *ssmLc);
    auto freeSlots = [&]() { return manager->storage().getStatistics(kHotLevel, ssmPg).free; };
    auto const tokens = makeTokens(8);

    auto suspended = manager->createKvCache({}, {}, 1);
    EXPECT_THROW(suspended->acquireSsmSnapshotSlot(), LogicError);
    ASSERT_TRUE(suspended->resume(mStream));
    suspended->close();

    auto cache = manager->createKvCache({}, {}, 2);
    ASSERT_TRUE(cache->resume(mStream));
    ASSERT_TRUE(cache->resize(8, 4));
    auto const freeBefore = freeSlots();
    // No pending page to commit from.
    EXPECT_THROW(cache->commit(TokenSpan{tokens.data(), 4}, false, true), LogicError);

    ASSERT_TRUE(cache->acquireSsmSnapshotSlot().has_value());
    EXPECT_THROW(cache->acquireSsmSnapshotSlot(), LogicError);
    EXPECT_THROW(cache->commit(TokenSpan{tokens.data(), 4}, /*isEnd=*/true, true), LogicError);
    EXPECT_TRUE(cache->pendingSsmSnapshotSlot().has_value());
    cache->releaseSsmSnapshotSlot();
    EXPECT_FALSE(cache->pendingSsmSnapshotSlot().has_value());
    EXPECT_EQ(freeSlots(), freeBefore);
    cache->releaseSsmSnapshotSlot();

    // An empty commit records no snapshot and releases the page.
    ASSERT_TRUE(cache->acquireSsmSnapshotSlot().has_value());
    cache->commit(TokenSpan{tokens.data(), 0}, false, true);
    EXPECT_FALSE(cache->pendingSsmSnapshotSlot().has_value());
    EXPECT_EQ(freeSlots(), freeBefore);

    ASSERT_TRUE(cache->acquireSsmSnapshotSlot().has_value());
    cache->suspend();
    EXPECT_FALSE(cache->pendingSsmSnapshotSlot().has_value());
    ASSERT_TRUE(cache->resume(mStream));
    EXPECT_EQ(freeSlots(), freeBefore);

    ASSERT_TRUE(cache->acquireSsmSnapshotSlot().has_value());
    cache->stopCommitting();
    EXPECT_FALSE(cache->pendingSsmSnapshotSlot().has_value());
    EXPECT_EQ(freeSlots(), freeBefore);
    EXPECT_FALSE(cache->acquireSsmSnapshotSlot().has_value());
    cache->close();

    auto other = manager->createKvCache({}, {}, 3);
    ASSERT_TRUE(other->resume(mStream));
    auto const otherFreeBefore = freeSlots();
    ASSERT_TRUE(other->acquireSsmSnapshotSlot().has_value());
    other->close();
    EXPECT_EQ(freeSlots(), otherFreeBefore + 1);
    manager->shutdown();
}

// Builds a manager over `config`, whose every life cycle comes from a region, with a typical step and a
// constraint set, and checks that one cache resumes, grows to `capacity` with a page or slot in every region
// group, and closes.
void checkRegionOnlyConfigAllocates(KVCacheManagerConfig config, int capacity, cudaStream_t stream)
{
    config.typicalStep = BatchDesc{.kvCaches = {KVCacheDesc{.capacity = capacity, .historyLength = capacity / 2}}};
    config.constraints = {BatchDesc{.kvCaches = {KVCacheDesc{.capacity = capacity, .historyLength = 0}}}};
    ASSERT_NO_THROW(config.validate());
    auto manager = std::make_shared<KvCacheManager>(config);
    auto const& lifeCycles = manager->lifeCycles();
    ASSERT_EQ(lifeCycles.numRegions(), static_cast<int>(config.regions.size()));
    ASSERT_EQ(lifeCycles.size(), LifeCycleId{lifeCycles.numRegions()});
    EXPECT_FALSE(lifeCycles.requiredSsmLifeCycleId().has_value());
    for (auto const count : hotSlotCounts(*manager))
    {
        EXPECT_GT(count, 0);
    }

    auto cache = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(cache->resume(stream));
    ASSERT_TRUE(cache->resize(capacity));
    for (auto const& region : config.regions)
    {
        SCOPED_TRACE(region.name);
        auto const group = manager->getRegionGroupId(region.name);
        if (lifeCycles.isSsm(group))
        {
            EXPECT_GE(cache->getSsmBlockBaseIndex(group), 0);
            continue;
        }
        // No history yet, so no block is stale, even in a windowed group.
        auto const pages = cache->getAggregatedPageIndices(group);
        ASSERT_EQ(pages.size(), static_cast<size_t>(capacity / config.tokensPerBlock));
        for (auto const page : pages)
        {
            EXPECT_GE(page, 0);
        }
    }
    cache->close();
    manager->shutdown();
}

TEST_F(ReplayCacheTest, RegionOnlyConfigAllocates)
{
    // SSM layers with no buffers of their own; their only buffers are a PRIVATE request region's.
    auto config = makeConfig();
    config.layers.clear();
    config.commitMinSnapshot = true;
    RegionConfig region{.name = "replay"};
    for (LayerId const layerId : {0, 1})
    {
        config.layers.emplace_back(SsmLayerConfig{.layerId = layerId});
        region.buffers.push_back(
            RegionBuffer{.layerId = layerId, .buffer = BufferConfig{.role = "old_x", .size = 2048}});
    }
    config.regions.push_back(std::move(region));
    checkRegionOnlyConfigAllocates(config, 16, mStream);
    // Empty attention layers whose only buffers are three token-block regions, one of them windowed.
    checkRegionOnlyConfigAllocates(makeMlaRegionConfig(32 << 20, /*withKda=*/false), 16, mStream);
}

TEST_F(ReplayCacheTest, TokenBlockRegionFloorsFollowTheirWindows)
{
    // A windowless region takes the largest windowed floor on the manager, as a full-attention layer does:
    // the HP ring's (kMlaHpWindow + 2) / 4 + 1 = 2 blocks. The SSM state and the replay region take one slot.
    auto manager = std::make_shared<KvCacheManager>(makeMlaRegionConfig(32 << 20, /*withKda=*/true));
    auto const floors = KvCacheIntrospection::hotMinSlots(*manager);
    auto const poolGroups = manager->getLifeCyclePoolGroupIndices(kHotLevel);
    for (auto const& [name, floor] :
        std::map<std::string, SlotCount>{{"fp4_latent", 2}, {"fp8_latent", 2}, {"hp_ring", 2}, {"replay", 1}})
    {
        EXPECT_EQ(floors[poolGroups[manager->getRegionGroupId(name)]], floor) << name;
    }
    EXPECT_EQ(floors[poolGroups[manager->getBufferGroupId(1, "state")]], 1);
    manager->shutdown();
}

TEST_F(ReplayCacheTest, LosingAWindowlessRegionPageRemovesItsSubtree)
{
    // Losing the FP8 latent's committed page of block 1 removes blocks 1-3 from the tree, as for a
    // full-attention layer. Losing the HP ring's page of block 3 removes only that page.
    struct LostPage
    {
        char const* region;
        int ordinal;
        bool removesSubtree;
    };

    for (auto const& lost : {LostPage{"fp8_latent", 1, true}, LostPage{"hp_ring", 3, false}})
    {
        SCOPED_TRACE(lost.region);
        auto manager = std::make_shared<KvCacheManager>(makeMlaRegionConfig(32 << 20, /*withKda=*/false));
        auto const group = manager->getRegionGroupId(lost.region);
        auto const tokens = makeTokens(16);
        TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};
        auto source = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(source->resume(mStream));
        ASSERT_TRUE(source->resize(16));
        source->commit(span);
        auto block = source->blocks()[BlockOrdinal{lost.ordinal}].treeBlock;
        auto last = source->blocks()[BlockOrdinal{3}].treeBlock;
        source->close();
        ASSERT_EQ(manager->radixTree().match({}, span).numTokens, 16);

        // Drop the page as eviction does: once the eviction queue lets it go, its destructor unlinks it
        // from the block and clears what the loss leaves stale.
        ASSERT_NE(block->getPage(group), nullptr);
        auto page = block->getPage(group)->sharedFromThis();
        manager->storage().excludeFromEviction(*page);
        page.reset();
        EXPECT_EQ(block->getPage(group), nullptr);
        EXPECT_EQ(block->isOrphan(), lost.removesSubtree);
        EXPECT_EQ(last->isOrphan(), lost.removesSubtree);
        block.reset();
        last.reset();
        manager->shutdown();
    }
}

TEST_F(ReplayCacheTest, ConversationDropPlansSkipWindowlessRegions)
{
    // Two turns of one conversation, ending at 8 and 16 tokens. Each plan holds the HP ring's page of the
    // block its window starts in and the SSM snapshot of its last block; neither holds a latent page,
    // which every later turn passing through the block needs.
    auto manager = std::make_shared<KvCacheManager>(makeMlaRegionConfig(32 << 20, /*withKda=*/true));
    auto const tokens = makeTokens(16);
    TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};
    std::vector<std::unique_ptr<PlannedDropHandle>> plans;
    for (int const turnEnd : {8, 16})
    {
        SCOPED_TRACE(turnEnd);
        TokenSpan const turn{tokens.data(), turnEnd};
        auto cache = manager->createKvCache({}, turn, turnEnd);
        EXPECT_EQ(cache->numCommittedTokens(), turnEnd - 8);
        ASSERT_TRUE(cache->resume(mStream));
        ASSERT_TRUE(cache->resize(turnEnd));
        cache->commit(TokenSpan{tokens.data() + cache->numCommittedTokens(), turnEnd - cache->numCommittedTokens()});
        cache->stopCommitting();
        plans.push_back(cache->planCommittedBlockDrop());
        ASSERT_NE(plans.back(), nullptr);
        cache->close();
    }

    auto const match = manager->radixTree().match({}, span);
    ASSERT_EQ(match.numTokens, 16);
    auto plannedDrops = [&](LifeCycleId group)
    {
        std::vector<int> counts;
        for (auto const* block : match.blocks)
        {
            auto const* page = block->getPage(group);
            counts.push_back(page == nullptr ? -1 : page->plannedDropCount);
        }
        return counts;
    };
    EXPECT_EQ(plannedDrops(manager->getRegionGroupId("fp4_latent")), (std::vector<int>{0, 0, 0, 0}));
    EXPECT_EQ(plannedDrops(manager->getRegionGroupId("fp8_latent")), (std::vector<int>{0, 0, 0, 0}));
    auto const hp = plannedDrops(manager->getRegionGroupId("hp_ring"));
    EXPECT_EQ(hp.at(1), 1);
    EXPECT_EQ(hp.at(3), 1);
    auto const ssm = plannedDrops(manager->getBufferGroupId(1, "state"));
    EXPECT_EQ(ssm.at(1), 1);
    EXPECT_EQ(ssm.at(3), 1);
    plans.clear();
    manager->shutdown();
}

TEST_F(ReplayCacheTest, ClosingScratchCacheReleasesEverySlotExactlyOnce)
{
    auto config = makeConfig();
    config.swaScratchReuse = SwaScratchReuseConfig{};
    auto layer = std::get<AttentionLayerConfig>(config.layers.front());
    layer.slidingWindowSize = 8;
    config.layers.clear();
    for (int i = 0; i < 16; ++i)
    {
        layer.layerId = LayerId{i};
        config.layers.emplace_back(layer);
    }
    auto manager = std::make_shared<KvCacheManager>(config);
    auto const initial = manager->storage().getStatistics();
    for (int i = 0; i < 4; ++i)
    {
        auto cache = manager->createKvCache({}, {}, i);
        ASSERT_TRUE(cache->resume(mStream));
        ASSERT_TRUE(cache->resize(64));
        cache->close();
        EXPECT_EQ(manager->storage().getStatistics().free, initial.free);
    }
    manager->shutdown();
}

TEST_F(ReplayCacheTest, OptionalAndPrivateHaveIndependentGroups)
{
    auto config = makeConfig();
    config.cacheTiers.emplace_back(HostCacheTierConfig{4 << 20});
    auto& encoder = std::get<AttentionLayerConfig>(config.layers.front());
    encoder.slidingWindowSize = 8;
    encoder.reusePolicy = ReusePolicy::OPTIONAL;
    auto decoder = encoder;
    decoder.layerId = 1;
    decoder.reusePolicy = ReusePolicy::PRIVATE;
    config.layers.emplace_back(decoder);
    auto required = decoder;
    required.layerId = 2;
    required.reusePolicy = ReusePolicy::REQUIRED;
    config.layers.emplace_back(required);
    config.initialPoolRatio = std::vector<float>{0.25F, 0.5F, 0.25F};
    auto manager = std::make_shared<KvCacheManager>(config);
    EXPECT_NE(manager->getLayerGroupId(LayerId{0}), manager->getLayerGroupId(LayerId{1}));
    for (auto const level : {kHotLevel, CacheLevel{1}})
    {
        for (int first = 0; first < 3; ++first)
        {
            for (int second = first + 1; second < 3; ++second)
            {
                EXPECT_NE(manager->storage().getPoolGroupIndex(level, manager->getLayerGroupId(LayerId{first})),
                    manager->storage().getPoolGroupIndex(level, manager->getLayerGroupId(LayerId{second})));
            }
        }
    }
    manager->shutdown();
}

TEST_F(ReplayCacheTest, EndpointCollectionSkipsNonOptionalAttention)
{
    for (auto policy : {ReusePolicy::REQUIRED, ReusePolicy::SINK_REQUIRED_ONLY, ReusePolicy::OPTIONAL})
    {
        auto config = makeConfig();
        addWindow(config, 1, 8, policy, policy == ReusePolicy::SINK_REQUIRED_ONLY ? 4 : 0);
        auto manager = std::make_shared<KvCacheManager>(config);
        auto const tokens = makeTokens(8);
        TokenSpan const prefix{tokens.data(), 8};
        auto source = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(source->resume(mStream));
        ASSERT_TRUE(source->resize(8));
        source->commit(prefix, true);
        auto const match = manager->radixTree().match({}, prefix, true, true, 0, true);
        EXPECT_EQ(match.numTokens, 8);
        EXPECT_EQ(match.optionalEndpointRanges.empty(), policy != ReusePolicy::OPTIONAL);
        source->close();
        manager->shutdown();
    }
}

TEST_F(ReplayCacheTest, SingleTokenOptionalWindowsNeedOnlyTheirSinks)
{
    for (int sinks : {0, 2})
    {
        auto config = makeConfig();
        config.tokensPerBlock = 1;
        addWindow(config, 1, 1, ReusePolicy::OPTIONAL, sinks);
        auto manager = std::make_shared<KvCacheManager>(config);
        auto const optional = manager->getLayerGroupId(LayerId{1});
        auto const tokens = makeTokens(3);
        TokenSpan const prefix{tokens.data(), 3};
        auto source = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(source->resume(mStream));
        ASSERT_TRUE(source->resize(3));
        source->commit(prefix, true);
        for (int i = sinks; i < 3; ++i)
        {
            auto const& block = source->blocks()[BlockOrdinal{i}].treeBlock;
            if (auto* page = block->getPage(optional))
            {
                auto holder = page->hold();
                block->unlinkPage(optional);
            }
        }
        for (int endpoint : {1, 2, 3})
        {
            auto reader = manager->createKvCache({}, prefix, 2, {}, {}, {}, false, {}, false, std::nullopt, 3);
            ASSERT_EQ(reader->numCommittedTokens(), 3);
            ASSERT_TRUE(reader->reuseStatus()[optional.value()].complete);
            ASSERT_TRUE(reader->resume(mStream, std::nullopt, std::map<LifeCycleId, int>{{optional, endpoint}}));
            reader->close();
        }
        source->close();
        manager->shutdown();
    }
}

TEST_F(ReplayCacheTest, OptionalPartialCopyPreservesSharedRetentionAcrossAdmissionRetry)
{
    using RetentionConfig = tensorrt_llm::executor::KvCacheRetentionConfig;
    for (int endpoint : {3, 7, 8})
    {
        for (bool overridePriority : {false, true})
        {
            for (bool sharedSource : {false, true})
            {
                SCOPED_TRACE(::testing::Message()
                    << "endpoint=" << endpoint << " override=" << overridePriority << " shared=" << sharedSource);
                auto config = makeConfig();
                addWindow(config, 1, 8, ReusePolicy::OPTIONAL);
                auto manager = std::make_shared<KvCacheManager>(config);
                auto const encoder = manager->getLayerGroupId(LayerId{1});
                auto const tokens = makeTokens(8);
                TokenSpan const prefix{tokens.data(), static_cast<int>(tokens.size())};
                auto source = manager->createKvCache({}, {}, 1);
                ASSERT_TRUE(source->resume(mStream));
                ASSERT_TRUE(source->resize(8));
                source->commit(prefix, /*isEnd=*/true);
                BlockOrdinal const tail{(endpoint - 1) / 4};
                auto page = blockPageGetPage(source->blocks()[tail].pages[kDefaultBeamIndex][encoder]);
                constexpr Priority kSourcePriority = 80;
                constexpr Priority kReaderPriority = 10;
                page->claimRetention(kSourcePriority, std::chrono::milliseconds{0});
                std::optional<RetentionConfig> retention;
                if (overridePriority)
                {
                    retention.emplace(std::vector{RetentionConfig::TokenRangeRetentionConfig{0, {}, kReaderPriority}});
                }
                auto reader
                    = manager->createKvCache({}, prefix, 2, {}, {}, {}, false, retention, false, std::nullopt, 8);
                if (!sharedSource)
                    source->close();
                std::map<LifeCycleId, int> const endpoints{{encoder, endpoint}};
                auto& storage = manager->storage();
                auto const pool = storage.getPoolGroupIndex(kHotLevel, encoder);
                auto reservations
                    = storage.newSlotsForPoolGroup(kHotLevel, pool, storage.getStatistics(kHotLevel, pool).free);
                bool const partialCopy = endpoint % 4 != 0;
                Priority const expected
                    = (partialCopy && sharedSource) || !overridePriority ? kSourcePriority : kReaderPriority;
                for (int attempt = 0; attempt < 2; ++attempt)
                {
                    EXPECT_FALSE(reader->resume(mStream, std::nullopt, endpoints));
                    EXPECT_EQ(page->priority(), expected);
                }
                source->close();
                for (auto& slot : reservations)
                {
                    storage.releaseSlot(encoder, kHotLevel, std::move(slot));
                }
                ASSERT_TRUE(reader->resume(mStream, std::nullopt, endpoints));
                EXPECT_EQ(page->priority(), expected);
                EXPECT_EQ(reader->getPagePriorities(encoder)[tail.value()], expected);
                reader->close();
                manager->refreshRetention();
                // The partial reader preserves the source's expiry; a full-block claim clears it.
                EXPECT_EQ(page->priority(), partialCopy && sharedSource ? kPriorityDefault : expected);
                page.reset();
                manager->shutdown();
            }
        }
    }
}

TEST_F(ReplayCacheTest, OptionalWindowClaimsSurviveIndependentPageRemoval)
{

    struct WindowCase
    {
        int prefix;
        int tail;
        int window;
        int sinks;
        std::vector<int> ordinals;
        int optionalEnd = 0;
        bool knownNoDigest = false;
    };

    // Minimal retention before a partial tail, a single page, and a window
    // spanning three blocks with or without a separate sink.
    for (auto const& c : {WindowCase{8, 1, 2, 0, {1}}, WindowCase{8, 0, 4, 0, {1}}, WindowCase{20, 3, 10, 0, {2, 3, 4}},
             WindowCase{20, 3, 6, 4, {0, 3, 4}}, WindowCase{7, 1, 4, 0, {1}}, WindowCase{8, 0, 4, 0, {1}, 7},
             WindowCase{8, 0, 10, 0, {0}, 3}, WindowCase{7, 1, 4, 0, {1}, 0, true},
             WindowCase{8, 0, 10, 0, {0}, 3, true}})
    {
        for (int victim : c.ordinals)
        {
            SCOPED_TRACE(::testing::Message() << "window=" << c.window << " sinks=" << c.sinks << " victim=" << victim);
            auto config = makeConfig();
            config.commitMinSnapshot = true;
            for (int id = 1; id <= 2; ++id)
            {
                addWindow(config, id, id == 1 ? c.window : 3, ReusePolicy::OPTIONAL, id == 1 ? c.sinks : 0);
            }
            auto manager = std::make_shared<KvCacheManager>(config);
            auto const encoder = manager->getLayerGroupId(LayerId{1});
            auto const peer = manager->getLayerGroupId(LayerId{2});
            std::vector<LifeCycleId> const selected{encoder, peer};
            auto const tokens = makeTokens(c.prefix + c.tail);
            TokenSpan const prefix{tokens.data(), c.prefix};
            auto source = manager->createKvCache({}, {}, 1);
            ASSERT_TRUE(source->resume(mStream));
            ASSERT_TRUE(source->resize(c.prefix + c.tail));
            std::vector<int> original;
            for (int ordinal : c.ordinals)
            {
                original.push_back(source->getBasePageIndices(encoder)[ordinal]);
            }
            ASSERT_TRUE(source->resize(std::nullopt, c.prefix + c.tail));
            source->commit(TokenSpan{tokens.data(), static_cast<int>(tokens.size())});
            source->stopCommitting();
            int const optionalEnd = c.optionalEnd ? c.optionalEnd : c.prefix;
            if (c.optionalEnd)
            {
                // A partial lifecycle page can belong to a longer token-path node.
                auto* page = source->blocks()[BlockOrdinal{optionalEnd / 4}].treeBlock->getPage(encoder);
                page->numTokensInBlock = optionalEnd % 4;
                for (int ordinal = (optionalEnd + 3) / 4; ordinal < c.prefix / 4; ++ordinal)
                    source->blocks()[BlockOrdinal{ordinal}].treeBlock->unlinkPage(encoder);
            }
            auto reader = manager->createKvCache(
                {}, prefix, 2, {}, {}, {}, false, std::nullopt, c.knownNoDigest, std::nullopt, c.prefix);
            EXPECT_EQ(reader->numCommittedTokens(), c.prefix);
            ASSERT_TRUE(reader->reuseStatus()[encoder.value()].complete);
            EXPECT_EQ(reader->reuseStatus()[encoder.value()].endpoint, optionalEnd);
            std::vector<int> covered;
            for (auto const& [begin, end] : reader->reuseStatus()[encoder.value()].coverage)
            {
                for (int i = begin / 4; i < (end + 3) / 4; ++i)
                {
                    covered.push_back(i);
                }
            }
            EXPECT_EQ(covered, c.ordinals);
            // Declining the claim allocates writable pages without replacing
            // the candidates available to a later reader.
            auto declined = manager->createKvCache({}, prefix, 3);
            ASSERT_TRUE(declined->resume(mStream, std::vector<LifeCycleId>{}));
            for (size_t i = 0; i < original.size(); ++i)
            {
                EXPECT_NE(declined->getBasePageIndices(encoder)[c.ordinals[i]], original[i]);
            }
            declined->close();
            source->blocks()[BlockOrdinal{victim}].treeBlock->unlinkPage(encoder);
            source->close();
            auto missing = manager->createKvCache(
                {}, prefix, 4, {}, {}, {}, false, std::nullopt, c.knownNoDigest, std::nullopt, c.prefix);
            EXPECT_EQ(missing->numCommittedTokens(), c.prefix);
            auto const& missingStatus = missing->reuseStatus()[encoder.value()];
            std::vector<HalfOpenRange<int>> const earlierRanges = c.sinks > 0 && victim != 0
                ? std::vector<HalfOpenRange<int>>{{1, 5}}
                : std::vector<HalfOpenRange<int>>{};
            EXPECT_EQ(missingStatus.endpointRanges, earlierRanges);
            EXPECT_EQ(missingStatus.complete, !earlierRanges.empty());
            EXPECT_TRUE(missing->reuseStatus()[peer.value()].complete);
            std::map<LifeCycleId, int> const exactEndpoints{{encoder, c.prefix}, {peer, c.prefix}};
            EXPECT_THROW(missing->resume(mStream, std::nullopt, exactEndpoints), std::invalid_argument);
            EXPECT_FALSE(missing->isActive());
            ASSERT_TRUE(missing->resume(mStream, std::vector<LifeCycleId>{peer}));
            missing->close();
            // The earlier claim owns every candidate even after tree unlink.
            manager->getAndResetIterationReusedBlocksByLevel();
            if (optionalEnd < c.prefix)
                EXPECT_THROW(reader->resume(mStream, selected), std::invalid_argument);
            std::map<LifeCycleId, int> const endpoints{{encoder, optionalEnd}, {peer, c.prefix}};
            ASSERT_TRUE(reader->resume(mStream, std::nullopt, endpoints));
            reader->commitPendingStats();
            auto const reusedByLevel = manager->getAndResetIterationReusedBlocksByLevel();
            ASSERT_NE(reusedByLevel.find(encoder), reusedByLevel.end());
            EXPECT_EQ(reusedByLevel.at(encoder).full.at(kHotLevel), c.ordinals.size() - (optionalEnd % 4 != 0));
            EXPECT_EQ(countsByLevelTotal(reusedByLevel.at(encoder).partial), optionalEnd % 4 != 0);
            reader->suspend();
            ASSERT_TRUE(reader->resume(mStream));
            reader->commitPendingStats();
            EXPECT_TRUE(manager->getAndResetIterationReusedBlocksByLevel().empty());
            for (size_t i = 0; i < original.size(); ++i)
            {
                EXPECT_EQ(reader->getBasePageIndices(encoder)[c.ordinals[i]] == original[i],
                    optionalEnd % 4 == 0 || c.ordinals[i] < optionalEnd / 4);
            }
            reader->close();
            EXPECT_EQ(manager->radixTree().match({}, prefix, false, true).numTokens, c.prefix);
            manager->shutdown();
        }
    }
}

TEST_F(ReplayCacheTest, IndependentOptionalDropPreservesMigrationPeer)
{
    auto config = makeConfig();
    for (int i = 1; i <= 2; ++i)
    {
        addWindow(config, i, i == 1 ? 4 : 2, ReusePolicy::OPTIONAL);
    }
    auto manager = std::make_shared<KvCacheManager>(config);
    auto const encoder = manager->getLayerGroupId(LayerId{1});
    auto const peer = manager->getLayerGroupId(LayerId{2});
    auto const tokens = makeTokens(8);
    TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};
    auto source = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(source->resume(mStream));
    ASSERT_TRUE(source->resize(8));
    source->commit(span);
    auto block = source->blocks()[BlockOrdinal{1}].treeBlock;
    source->close();
    auto& storage = manager->storage();
    // Like a migration batch, hold a raw page after dequeueing it, without a
    // PageHolder. Dropping another group must preserve this page's tree entry.
    auto staged = block->getPage(peer)->sharedFromThis();
    storage.excludeFromEviction(*staged);
    storage.excludeFromEviction(*block->getPage(encoder));
    EXPECT_EQ(block->getPage(peer), staged.get());
    storage.scheduleForEviction(*staged);
    EXPECT_TRUE(staged->scheduledForEviction());
    // Keep cleanup safe when running the regression against the old runtime.
    if (staged->scheduledForEviction())
    {
        storage.excludeFromEviction(*staged);
    }
    staged.reset();
    EXPECT_EQ(manager->radixTree().match({}, span).numTokens, 8);
    block.reset();
    manager->shutdown();
}

TEST_F(ReplayCacheTest, DecliningOptionalClaimReleasesCapacityBeforeAllocation)
{
    auto config = makeConfig();
    config.maxUtilForResume = 1.0f;
    addWindow(config, 1, 4, ReusePolicy::OPTIONAL);
    auto manager = std::make_shared<KvCacheManager>(config);
    auto const encoder = manager->getLayerGroupId(LayerId{1});
    auto const tokens = makeTokens(8);
    TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};
    auto source = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(source->resume(mStream));
    ASSERT_TRUE(source->resize(8));
    source->commit(span);
    source->close();
    auto reader = manager->createKvCache({}, span, 2);
    ASSERT_TRUE(reader->reuseStatus()[encoder.value()].complete);
    EXPECT_EQ(reader->reuseStatus()[encoder.value()].endpointRanges, (std::vector<HalfOpenRange<int>>{{8, 9}}));
    auto& storage = manager->storage();
    auto const group = storage.getPoolGroupIndex(kHotLevel, encoder);
    TypedVec<PoolGroupIndex, SlotCount> goals(storage.numPoolGroups(kHotLevel), SlotCount{0});
    goals[group] = storage.getStatistics(kHotLevel, group).total - 1;
    storage.prepareFreeSlots(kHotLevel, goals);
    auto reservations = storage.newSlotsForPoolGroup(kHotLevel, group, storage.getStatistics(kHotLevel, group).free);
    // No host tier, no free slots: the rejected candidates are the only capacity
    // available to the request's fresh writable Encoder page.
    EXPECT_TRUE(reader->resume(mStream, std::vector<LifeCycleId>{}));
    EXPECT_EQ(reader->numCommittedTokens(), 8);
    reader->close();
    for (auto& slot : reservations)
    {
        storage.releaseSlot(encoder, kHotLevel, std::move(slot));
    }
    manager->shutdown();
}

TEST_F(ReplayCacheTest, DecliningOptionalPartialClaimOnRetryReleasesCapacityBeforeAllocation)
{
    for (int prefixLength : {7, 8})
    {
        SCOPED_TRACE(prefixLength);
        auto config = makeConfig();
        config.maxUtilForResume = 1.0f;
        addWindow(config, 1, 4, ReusePolicy::OPTIONAL);
        auto manager = std::make_shared<KvCacheManager>(config);
        auto const encoder = manager->getLayerGroupId(LayerId{1});
        auto const tokens = makeTokens(8);
        TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};
        auto source = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(source->resume(mStream));
        ASSERT_TRUE(source->resize(8));
        source->commit(span);
        source->close();
        TokenSpan const prefix{tokens.data(), prefixLength};
        auto reader
            = manager->createKvCache({}, prefix, 2, {}, {}, {}, false, {}, false, std::nullopt, prefixLength - 7);
        ASSERT_TRUE(reader->reuseStatus()[encoder.value()].complete);
        auto& storage = manager->storage();
        auto const group = storage.getPoolGroupIndex(kHotLevel, encoder);
        TypedVec<PoolGroupIndex, SlotCount> goals(storage.numPoolGroups(kHotLevel), SlotCount{0});
        goals[group] = storage.getStatistics(kHotLevel, group).total - 1;
        storage.prepareFreeSlots(kHotLevel, goals);
        auto reservations
            = storage.newSlotsForPoolGroup(kHotLevel, group, storage.getStatistics(kHotLevel, group).free);
        EXPECT_FALSE(reader->resume(mStream, std::nullopt, std::map<LifeCycleId, int>{{encoder, 7}}));
        // The rejected source is the only slot that can hold the fresh OPTIONAL page.
        EXPECT_TRUE(reader->resume(mStream, std::vector<LifeCycleId>{}));
        EXPECT_EQ(reader->numCommittedTokens(), prefixLength);
        reader->close();
        for (auto& slot : reservations)
        {
            storage.releaseSlot(encoder, kHotLevel, std::move(slot));
        }
        manager->shutdown();
    }
}

TEST_F(ReplayCacheTest, OptionalCommitAcceptsGlobalRebase)
{
    auto config = makeConfig();
    addWindow(config, 1, 4, ReusePolicy::OPTIONAL);
    auto manager = std::make_shared<KvCacheManager>(config);
    auto const encoder = manager->getLayerGroupId(LayerId{1});
    auto const tokens = makeTokens(8);
    TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};
    auto first = manager->createKvCache({}, {}, 1);
    auto second = manager->createKvCache({}, {}, 2);
    ASSERT_TRUE(first->resume(mStream));
    ASSERT_TRUE(second->resume(mStream));
    ASSERT_TRUE(first->resize(8));
    ASSERT_TRUE(second->resize(8));
    auto const slot = second->getBasePageIndices(encoder)[1];
    first->commit(span);
    auto block = first->blocks()[BlockOrdinal{1}].treeBlock;
    ASSERT_NE(block->getPage(encoder), nullptr);
    block->unlinkPage(encoder);
    second->commit(span);
    ASSERT_NE(block->getPage(encoder), nullptr);
    EXPECT_EQ(second->getBasePageIndices(encoder)[1], slot);
    second->close();
    first->close();
    block.reset();
    manager->shutdown();
}

TEST(KvCacheManagerV2StatsTest, StatsDeltaArithmetic)
{
    KVCacheStatsDelta stats{4, 3, 2, 1};
    KVCacheStatsDelta const delta{1, 2, 3, 4};
    stats.add(delta);
    EXPECT_EQ(stats.allocTotalBlocks, 5);
    EXPECT_EQ(stats.allocNewBlocks, 5);
    EXPECT_EQ(stats.reusedBlocks, 5);
    EXPECT_EQ(stats.missedBlocks, 5);

    KVCacheStatsDelta const copy = stats.copy();
    stats.subtract(delta);
    EXPECT_EQ(stats.allocTotalBlocks, 4);
    EXPECT_EQ(copy.allocTotalBlocks, 5);
    stats.clear();
    EXPECT_TRUE(stats.empty());
}

TEST(KvCacheManagerV2StatsTest, IterationStatsDeltaArithmeticAndHitRate)
{
    KVCacheIterationStatsDelta stats;
    stats.iterReusedBlocks = 3;
    stats.iterFullReusedBlocks = 2;
    stats.iterPartialReusedBlocks = 1;
    stats.iterMissedBlocks = 1;
    stats.iterOnboardBytes = 1024;
    EXPECT_DOUBLE_EQ(stats.iterCacheHitRate(), 0.75);

    KVCacheIterationStatsDelta delta = stats.copy();
    stats.add(delta);
    EXPECT_EQ(stats.iterReusedBlocks, 6);
    EXPECT_EQ(stats.iterOnboardBytes, 2048);
    stats.subtract(delta);
    EXPECT_EQ(stats.iterReusedBlocks, 3);
    stats.clear();
    EXPECT_TRUE(stats.empty());
    EXPECT_DOUBLE_EQ(stats.iterCacheHitRate(), 0.0);
}

TEST(KvCacheManagerV2StatsTest, PendingAllocationRangesAreReversibleAndScoped)
{
    PendingStats pending;
    EXPECT_TRUE(pending.recordAllocationRange(
        LifeCycleId{0}, BlockOrdinal{0}, BlockOrdinal{3}, /*beamWidth=*/2, /*countAsMissed=*/true));
    EXPECT_TRUE(pending.recordAllocationRange(LifeCycleId{1}, BlockOrdinal{3}, BlockOrdinal{5},
        /*beamWidth=*/1, /*countAsMissed=*/false, /*countAsGeneration=*/true));

    EXPECT_EQ(pending.globalStats().allocTotalBlocks, 8);
    EXPECT_EQ(pending.globalStats().allocNewBlocks, 8);
    EXPECT_EQ(pending.globalStats().missedBlocks, 6);
    EXPECT_EQ(pending.requestStats().allocTotalBlocks, 8);
    ASSERT_EQ(pending.iterationStatsByLifeCycle().size(), 2);
    EXPECT_EQ(pending.iterationStatsByLifeCycle().at(LifeCycleId{0}).iterMissedBlocks, 6);
    EXPECT_EQ(pending.iterationStatsByLifeCycle().at(LifeCycleId{1}).iterGenAllocBlocks, 2);

    EXPECT_TRUE(pending.subtractAllocationRange(BlockOrdinal{2}, BlockOrdinal{5}));
    EXPECT_EQ(pending.globalStats().allocTotalBlocks, 4);
    EXPECT_EQ(pending.globalStats().missedBlocks, 4);
    ASSERT_EQ(pending.iterationStatsByLifeCycle().size(), 1);
    EXPECT_EQ(pending.iterationStatsByLifeCycle().at(LifeCycleId{0}).iterAllocTotalBlocks, 4);

    EXPECT_TRUE(pending.subtractAllocationRange(BlockOrdinal{0}, BlockOrdinal{2}));
    EXPECT_TRUE(pending.empty());
}

TEST(KvCacheManagerV2StatsTest, PendingReuseSurvivesAllocationRollbackUntilClear)
{
    PendingStats pending;
    EXPECT_TRUE(pending.recordAllocationRange(
        LifeCycleId{0}, BlockOrdinal{0}, BlockOrdinal{1}, /*beamWidth=*/1, /*countAsMissed=*/true));
    EXPECT_TRUE(pending.recordReuse(LifeCycleId{0}, /*fullReusedBlocks=*/2, /*partialReusedBlocks=*/1));

    EXPECT_TRUE(pending.subtractAllocationRange(BlockOrdinal{0}, BlockOrdinal{1}));
    EXPECT_EQ(pending.globalStats().allocTotalBlocks, 0);
    EXPECT_EQ(pending.globalStats().reusedBlocks, 3);
    auto const& iteration = pending.iterationStatsByLifeCycle().at(LifeCycleId{0});
    EXPECT_EQ(iteration.iterReusedBlocks, 3);
    EXPECT_EQ(iteration.iterFullReusedBlocks, 2);
    EXPECT_EQ(iteration.iterPartialReusedBlocks, 1);

    pending.clear();
    EXPECT_TRUE(pending.empty());
}

TEST(KvCacheManagerV2StatsTest, PendingReuseByLevelRidesAlongWithScalarCounts)
{
    PendingStats pending;
    ReusedBlocksByLevel firstMatch;
    firstMatch.full = {2, 0, 1};
    firstMatch.partial = {0, 1, 0};
    EXPECT_TRUE(pending.recordReuse(LifeCycleId{0}, /*fullReusedBlocks=*/3, /*partialReusedBlocks=*/1, firstMatch));

    // A second match on the same life cycle accumulates element-wise.
    ReusedBlocksByLevel secondMatch;
    secondMatch.full = {1, 4, 0};
    secondMatch.partial = {0, 0, 0};
    EXPECT_TRUE(pending.recordReuse(LifeCycleId{0}, /*fullReusedBlocks=*/5, /*partialReusedBlocks=*/0, secondMatch));

    auto const& byLevel = pending.reusedBlocksByLevelByLifeCycle().at(LifeCycleId{0});
    EXPECT_EQ(byLevel.full.raw(), (std::vector<int64_t>{3, 4, 1}));
    EXPECT_EQ(byLevel.partial.raw(), (std::vector<int64_t>{0, 1, 0}));
    // The by-level split must agree with the scalar counters it rides along with.
    auto const& iteration = pending.iterationStatsByLifeCycle().at(LifeCycleId{0});
    EXPECT_EQ(std::accumulate(byLevel.full.begin(), byLevel.full.end(), int64_t{0}), iteration.iterFullReusedBlocks);
    EXPECT_EQ(
        std::accumulate(byLevel.partial.begin(), byLevel.partial.end(), int64_t{0}), iteration.iterPartialReusedBlocks);

    // Discarding the request drops the by-level split together with the scalar counters.
    pending.clear();
    EXPECT_TRUE(pending.reusedBlocksByLevelByLifeCycle().empty());
    EXPECT_TRUE(pending.empty());
}

TEST(KvCacheManagerV2StatsTest, PendingConnectorReuseSurvivesASplitAndAShrink)
{
    std::array<LifeCycleId, 2> const lifeCycles{LifeCycleId{0}, LifeCycleId{1}};
    PendingStats pending;
    for (auto const lifeCycle : lifeCycles)
    {
        EXPECT_TRUE(pending.recordAllocationRange(
            lifeCycle, BlockOrdinal{0}, BlockOrdinal{4}, /*beamWidth=*/1, /*countAsMissed=*/true));
    }

    EXPECT_TRUE(pending.recordConnectorReuse(BlockOrdinal{1}, BlockOrdinal{3}));
    EXPECT_EQ(pending.globalStats(), (KVCacheStatsDelta{8, 8, 4, 4}));
    EXPECT_EQ(pending.requestStats(), pending.globalStats());
    for (auto const lifeCycle : lifeCycles)
    {
        auto const& iteration = pending.iterationStatsByLifeCycle().at(lifeCycle);
        EXPECT_EQ(iteration.iterReusedBlocks, 2);
        EXPECT_EQ(iteration.iterFullReusedBlocks, 2);
        EXPECT_EQ(iteration.iterMissedBlocks, 2);
        EXPECT_EQ(pending.connectorReusedBlocksByLifeCycle().at(lifeCycle), 2);
    }
    // A block is rebooked at most once.
    EXPECT_FALSE(pending.recordConnectorReuse(BlockOrdinal{1}, BlockOrdinal{3}));

    // Shrinking drops each life cycle's tail from whichever category it was in. The split left the
    // segments out of position order across life cycles, so every one has to be examined.
    EXPECT_TRUE(pending.subtractAllocationRange(BlockOrdinal{2}, BlockOrdinal{4}));
    EXPECT_EQ(pending.globalStats(), (KVCacheStatsDelta{4, 4, 2, 2}));
    for (auto const lifeCycle : lifeCycles)
    {
        EXPECT_EQ(pending.connectorReusedBlocksByLifeCycle().at(lifeCycle), 1);
    }

    EXPECT_TRUE(pending.subtractAllocationRange(BlockOrdinal{0}, BlockOrdinal{2}));
    EXPECT_TRUE(pending.empty());
}

TEST(KvCacheManagerV2StatsTest, ConnectorReuseIsCommittedAsReused)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeConfig());
    auto cache = manager->createKvCache({}, {}, 17);
    ASSERT_TRUE(cache->resume(stream));
    ASSERT_TRUE(cache->resize(12));
    cache->recordConnectorReuse(0, 8);

    KVCacheStatsDelta const requestStats = cache->commitPendingStats();
    EXPECT_EQ(requestStats, (KVCacheStatsDelta{3, 3, 2, 1}));
    EXPECT_EQ(manager->getCommittedStats(), requestStats);
    auto const iterationStats = manager->getAndResetIterationStats();
    ASSERT_EQ(iterationStats.size(), 1);
    auto const& iteration = iterationStats.begin()->second;
    EXPECT_EQ(iteration.iterReusedBlocks, 2);
    EXPECT_EQ(iteration.iterFullReusedBlocks, 2);
    EXPECT_EQ(iteration.iterMissedBlocks, 1);
    auto const connectorReused = manager->getAndResetIterationConnectorReusedBlocks();
    ASSERT_EQ(connectorReused.size(), 1);
    EXPECT_EQ(connectorReused.begin()->second, 2);
    EXPECT_TRUE(manager->getAndResetIterationConnectorReusedBlocks().empty());
    EXPECT_EQ(manager->getAndResetIterationConnectorCachedTokens(), 8);
    EXPECT_EQ(manager->getAndResetIterationConnectorCachedTokens(), 0);

    // Once committed, the allocation is no longer pending and stays a miss. The tokens still count
    // as connector cached tokens.
    cache->recordConnectorReuse(8, 12);
    EXPECT_TRUE(cache->commitPendingStats().empty());
    EXPECT_TRUE(manager->getAndResetIterationConnectorReusedBlocks().empty());
    EXPECT_EQ(manager->getAndResetIterationConnectorCachedTokens(), 4);

    cache->close();
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(KvCacheManagerV2StatsTest, ConnectorReuseRebooksOnlyFullyFilledBlocks)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeConfig());
    auto cache = manager->createKvCache({}, {}, 17);
    ASSERT_TRUE(cache->resume(stream));
    ASSERT_TRUE(cache->resize(16));
    // Tokens 1..10 fill only block 1 completely; blocks 0 and 2 are partly computed locally.
    cache->recordConnectorReuse(1, 11);

    EXPECT_EQ(cache->commitPendingStats(), (KVCacheStatsDelta{4, 4, 1, 3}));
    auto const connectorReused = manager->getAndResetIterationConnectorReusedBlocks();
    ASSERT_EQ(connectorReused.size(), 1);
    EXPECT_EQ(connectorReused.begin()->second, 1);
    EXPECT_EQ(manager->getAndResetIterationConnectorCachedTokens(), 10);

    cache->close();
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(KvCacheManagerV2StatsTest, DiscardedConnectorCachedTokensAreNotCommitted)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeConfig());
    auto cache = manager->createKvCache({}, {}, 17);
    cache->recordConnectorReuse(0, 6);
    cache->discardPendingStats();
    EXPECT_TRUE(cache->commitPendingStats().empty());
    EXPECT_EQ(manager->getAndResetIterationConnectorCachedTokens(), 0);
    cache->close();
}

TEST(KvCacheManagerV2StatsTest, ManagerCommitResetAndRequestIdTracking)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeConfig());

    KVCacheStatsDelta globalStats{4, 3, 2, 1};
    KVCacheIterationStatsDelta iterationStats;
    iterationStats.iterAllocTotalBlocks = 4;
    iterationStats.iterReusedBlocks = 2;
    manager->commitStats(globalStats, {{LifeCycleId{0}, iterationStats}});

    EXPECT_EQ(manager->getCommittedStats().allocTotalBlocks, 4);
    auto firstIteration = manager->getAndResetIterationStats();
    ASSERT_EQ(firstIteration.size(), 1);
    EXPECT_EQ(firstIteration.at(LifeCycleId{0}).iterReusedBlocks, 2);
    EXPECT_TRUE(manager->getAndResetIterationStats().empty());

    manager->markStatsDirty(11);
    manager->markStatsDirty(std::nullopt);
    EXPECT_EQ(manager->getDirtyStatsKvCacheIds().count(11), 1);
    manager->markStatsExcluded(11);
    EXPECT_TRUE(manager->isStatsExcluded(11));
    EXPECT_TRUE(manager->getDirtyStatsKvCacheIds().empty());
    manager->clearStatsExcluded(11);
    EXPECT_FALSE(manager->isStatsExcluded(11));

    auto cache = manager->createKvCache({}, {}, 17, {}, 8);
    manager->markStatsDirty(17);
    EXPECT_TRUE(cache->commitPendingStats().empty());
    EXPECT_TRUE(manager->getDirtyStatsKvCacheIds().empty());
    cache->close();

    RequestIdType const cudaGraphDummyRequestId = std::numeric_limits<RequestIdType>::max();
    auto dummyCache = manager->createKvCache({}, {}, cudaGraphDummyRequestId);
    ASSERT_TRUE(dummyCache->id.has_value());
    EXPECT_EQ(*dummyCache->id, cudaGraphDummyRequestId);
    manager->markStatsDirty(cudaGraphDummyRequestId);
    EXPECT_EQ(manager->getDirtyStatsKvCacheIds(), std::unordered_set<RequestIdType>{cudaGraphDummyRequestId});
    manager->markStatsExcluded(cudaGraphDummyRequestId);
    EXPECT_TRUE(manager->isStatsExcluded(cudaGraphDummyRequestId));
    EXPECT_TRUE(manager->getDirtyStatsKvCacheIds().empty());
    dummyCache->close();
}

TEST(KvCacheManagerV2StatsTest, DisabledStatsSuppressManagerCommit)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeConfig(false));
    manager->commitStats(KVCacheStatsDelta{4, 3, 2, 1});
    EXPECT_TRUE(manager->getCommittedStats().empty());
    EXPECT_TRUE(manager->getAndResetIterationStats().empty());
}

TEST(KvCacheManagerV2StatsTest, PeakBlockStatsResetStartsNextIntervalFromCurrentSnapshot)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeTieredConfig());
    auto& storage = manager->storage();
    LifeCycleId const lifeCycle{0};

    TypedVec<LifeCycleId, SlotCount> twoSlots(LifeCycleId{1}, 2);
    auto gpuSlots = storage.newGpuSlots(twoSlots);
    manager->commitStats({});

    RootBlock& root = manager->radixTree().addOrGetExisting({});
    std::vector<SharedPtr<Page>> pages;
    NodeBase* previous = &root;
    int token = 0;
    for (auto& slot : gpuSlots[lifeCycle])
    {
        std::vector<TokenIdExt> tokens;
        for (int i = 0; i < manager->tokensPerBlock(); ++i)
        {
            tokens.emplace_back(TokenId{token++});
        }
        auto block = addOrGetExistingBlock(previous, std::move(tokens), /*knownNoDigest=*/true);
        auto page = makeShared<CommittedPage>(
            &storage, block, lifeCycle, kHotLevel, static_cast<int>(block->tokens.size()), kPriorityDefault);
        page->setSlot(slot);
        block->storage[lifeCycle] = page.get();
        storage.scheduleForEviction(*page);
        pages.push_back(page);
        previous = block.get();
    }
    manager->commitStats({});

    TypedVec<LifeCycleId, SlotCount> oneSlot(LifeCycleId{1}, 1);
    auto hostSlots = storage.newSlots(CacheLevel{1}, oneSlot);
    manager->commitStats({});
    storage.releaseSlot(lifeCycle, CacheLevel{1}, std::move(hostSlots[lifeCycle].front()));
    manager->clearReusableBlocks();
    pages.clear();

    auto primaryPeak = manager->getAndResetIterationPeakBlockStats(kHotLevel);
    auto secondaryPeak = manager->getAndResetIterationPeakBlockStats(CacheLevel{1});
    ASSERT_EQ(primaryPeak.size(), PoolGroupIndex{1});
    ASSERT_EQ(secondaryPeak.size(), PoolGroupIndex{1});
    EXPECT_EQ(primaryPeak[PoolGroupIndex{0}].available, 2);
    EXPECT_EQ(primaryPeak[PoolGroupIndex{0}].unavailable, 2);
    EXPECT_EQ(primaryPeak[PoolGroupIndex{0}].evictable, 2);
    EXPECT_EQ(secondaryPeak[PoolGroupIndex{0}].available, 2);
    EXPECT_EQ(secondaryPeak[PoolGroupIndex{0}].unavailable, 1);
    EXPECT_EQ(secondaryPeak[PoolGroupIndex{0}].evictable, 0);

    primaryPeak = manager->getAndResetIterationPeakBlockStats(kHotLevel);
    secondaryPeak = manager->getAndResetIterationPeakBlockStats(CacheLevel{1});
    EXPECT_EQ(primaryPeak[PoolGroupIndex{0}].available, 2);
    EXPECT_EQ(primaryPeak[PoolGroupIndex{0}].unavailable, 0);
    EXPECT_EQ(primaryPeak[PoolGroupIndex{0}].evictable, 0);
    EXPECT_EQ(secondaryPeak[PoolGroupIndex{0}].available, 2);
    EXPECT_EQ(secondaryPeak[PoolGroupIndex{0}].unavailable, 0);
    EXPECT_EQ(secondaryPeak[PoolGroupIndex{0}].evictable, 0);

    auto nextIntervalSlots = storage.newSlots(kHotLevel, oneSlot);
    manager->commitStats({});
    storage.releaseSlot(lifeCycle, kHotLevel, std::move(nextIntervalSlots[lifeCycle].front()));
    primaryPeak = manager->getAndResetIterationPeakBlockStats(kHotLevel);
    EXPECT_EQ(primaryPeak[PoolGroupIndex{0}].available, 2);
    EXPECT_EQ(primaryPeak[PoolGroupIndex{0}].unavailable, 1);
    EXPECT_EQ(primaryPeak[PoolGroupIndex{0}].evictable, 0);
}

TEST(KvCacheManagerV2StatsTest, MigrationAndLastTierDropRecordersReceiveExactPages)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeTieredConfig());
    auto& storage = manager->storage();
    LifeCycleId const lifeCycle{0};
    ASSERT_EQ(storage.getStatistics(kHotLevel).total, 2);
    ASSERT_EQ(storage.getStatistics(CacheLevel{1}).total, 2);

    int offloaded = 0;
    int onboarded = 0;
    int dropped = 0;
    MigrationRecorder const migrationRecorder
        = [&](std::vector<SharedPtr<Page>> const& pages, std::vector<Slot> const& slots, CacheLevel srcLevel,
              CacheLevel dstLevel)
    {
        EXPECT_EQ(pages.size(), slots.size());
        if (srcLevel == kHotLevel && dstLevel == CacheLevel{1})
        {
            offloaded += static_cast<int>(pages.size());
        }
        else if (srcLevel == CacheLevel{1} && dstLevel == kHotLevel)
        {
            onboarded += static_cast<int>(pages.size());
        }
    };
    DropRecorder const dropRecorder = [&](std::vector<SharedPtr<Page>> const& pages, CacheLevel level)
    {
        EXPECT_EQ(level, CacheLevel{1});
        dropped += static_cast<int>(pages.size());
    };

    RootBlock& root = manager->radixTree().addOrGetExisting({});
    int tokenBase = 0;
    auto makeCommittedPages = [&](std::vector<Slot> slots)
    {
        std::vector<SharedPtr<Page>> pages;
        NodeBase* previous = &root;
        for (auto& slot : slots)
        {
            std::vector<TokenIdExt> tokens;
            for (int i = 0; i < manager->tokensPerBlock(); ++i)
            {
                tokens.emplace_back(TokenId{tokenBase++});
            }
            auto block = addOrGetExistingBlock(previous, std::move(tokens), /*knownNoDigest=*/true);
            auto page = makeShared<CommittedPage>(
                &storage, block, lifeCycle, kHotLevel, static_cast<int>(block->tokens.size()), kPriorityDefault);
            page->setSlot(slot);
            block->storage[lifeCycle] = page.get();
            storage.scheduleForEviction(*page);
            pages.push_back(page);
            previous = block.get();
        }
        return pages;
    };

    TypedVec<LifeCycleId, SlotCount> twoSlots(LifeCycleId{1}, 2);
    auto initialSlots = storage.newGpuSlots(twoSlots);
    auto firstPages = makeCommittedPages(std::move(initialSlots[lifeCycle]));
    PoolGroupIndex const hotPoolGroup = storage.getPoolGroupIndex(kHotLevel, lifeCycle);
    size_t const hotPageBytes = storage.slotSize(hotPoolGroup).at(PoolIndex{0});
    std::array<uint8_t, 2> const pagePatterns{0x3C, 0xA7};
    // The offload below runs on a stream of its own, created cudaStreamNonBlocking, and the
    // freshly allocated slots carry a null readyEvent for it to wait on -- so nothing orders these
    // fills against it. They are issued on a stream this test owns and waited for here; the offload
    // would otherwise be free to read the pages before they are filled, and the restore further
    // down would compare against stale bytes.
    cudaStream_t fillStream{};
    ASSERT_EQ(cudaStreamCreate(&fillStream), cudaSuccess);
    for (size_t index = 0; index < firstPages.size(); ++index)
    {
        MemAddress const address = std::get<MemAddress>(
            storage.slotAddress(kHotLevel, hotPoolGroup, firstPages[index]->slotId(), PoolIndex{0}));
        ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), pagePatterns[index], hotPageBytes, fillStream),
            cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(fillStream), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(fillStream), cudaSuccess);

    auto temporarySlots = storage.newGpuSlots(twoSlots, migrationRecorder, dropRecorder);
    EXPECT_EQ(offloaded, 2);
    EXPECT_EQ(storage.getStatistics(kHotLevel).movement.evictedBlocks, 2);
    EXPECT_EQ(storage.getStatistics(CacheLevel{1}).movement.restoredBlocks, 0);
    EXPECT_EQ(onboarded, 0);
    EXPECT_EQ(dropped, 0);
    for (auto& slot : temporarySlots[lifeCycle])
    {
        storage.releaseSlot(lifeCycle, kHotLevel, std::move(slot));
    }

    auto cache = manager->createKvCache();
    for (BlockOrdinal ordinal{0}; ordinal < BlockOrdinal{2}; ++ordinal)
    {
        auto const& page = firstPages[toSizeT(ordinal)];
        ASSERT_TRUE(page->scheduledForEviction());
        storage.excludeFromEviction(*page);
    }
    storage.batchedMigrate(kHotLevel, firstPages, migrationRecorder);
    EXPECT_EQ(onboarded, 2);
    EXPECT_EQ(storage.getStatistics(kHotLevel).movement.restoredBlocks, 2);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (size_t index = 0; index < firstPages.size(); ++index)
    {
        MemAddress const address = std::get<MemAddress>(
            storage.slotAddress(kHotLevel, hotPoolGroup, firstPages[index]->slotId(), PoolIndex{0}));
        std::vector<uint8_t> restoredPage(hotPageBytes);
        ASSERT_EQ(cudaMemcpy(restoredPage.data(), reinterpret_cast<void const*>(address), hotPageBytes,
                      cudaMemcpyDeviceToHost),
            cudaSuccess);
        EXPECT_TRUE(std::all_of(restoredPage.begin(), restoredPage.end(),
            [expected = pagePatterns[index]](uint8_t byte) { return byte == expected; }));
    }
    for (auto const& page : firstPages)
    {
        storage.scheduleForEviction(*page);
    }

    temporarySlots = storage.newGpuSlots(twoSlots, migrationRecorder, dropRecorder);
    EXPECT_EQ(offloaded, 4);
    auto secondPages = makeCommittedPages(std::move(temporarySlots[lifeCycle]));
    (void) secondPages;
    firstPages.clear();

    auto finalSlots = storage.newGpuSlots(twoSlots, migrationRecorder, dropRecorder);
    EXPECT_EQ(offloaded, 6);
    EXPECT_EQ(onboarded, 2);
    EXPECT_EQ(dropped, 2);
    EXPECT_EQ(storage.getStatistics(kHotLevel).movement.evictedBlocks, 6);
    EXPECT_EQ(storage.getStatistics(CacheLevel{1}).movement.capacityDroppedBlocks, 2);
    EXPECT_EQ(storage.getStatistics(CacheLevel{1}).movement.priorityDroppedBlocks, 0);
    EXPECT_EQ(storage.getStatistics(kHotLevel).movement.restoredBlocks, 2);
    for (auto& slot : finalSlots[lifeCycle])
    {
        storage.releaseSlot(lifeCycle, kHotLevel, std::move(slot));
    }
    cache->close();
}

TEST(KvCacheManagerV2StatsTest, SuspendResumeIterationCountersTrackPreemptionOnly)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeConfig());
    auto cache = manager->createKvCache({}, {}, 1);

    // A freshly-created cache starts SUSPENDED and is activated by its first resume().
    // That is an admission, not a preemption recovery, so neither counter moves.
    ASSERT_TRUE(cache->resume(stream));
    auto [admittedSuspended, admittedResumed] = manager->getAndResetIterationSuspendResumeStats();
    EXPECT_EQ(admittedSuspended, 0);
    EXPECT_EQ(admittedResumed, 0);

    // A real ACTIVE->SUSPENDED->ACTIVE cycle is a preemption and does count.
    cache->suspend();
    EXPECT_FALSE(cache->isActive());
    ASSERT_TRUE(cache->resume(stream));
    EXPECT_TRUE(cache->isActive());
    auto [suspended, resumed] = manager->getAndResetIterationSuspendResumeStats();
    EXPECT_EQ(suspended, 1);
    EXPECT_EQ(resumed, 1);

    // The drain resets both counters for the next iteration window.
    auto [drainedSuspended, drainedResumed] = manager->getAndResetIterationSuspendResumeStats();
    EXPECT_EQ(drainedSuspended, 0);
    EXPECT_EQ(drainedResumed, 0);

    cache->close();
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(KvCacheManagerV2StatsTest, DisabledStatsSuppressSuspendResumeCounters)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeConfig(false));
    auto cache = manager->createKvCache({}, {}, 1);

    ASSERT_TRUE(cache->resume(stream));
    cache->suspend();
    ASSERT_TRUE(cache->resume(stream));

    auto [suspended, resumed] = manager->getAndResetIterationSuspendResumeStats();
    EXPECT_EQ(suspended, 0);
    EXPECT_EQ(resumed, 0);

    cache->close();
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Hybrid attention + SSM page-movement statistics.
//
// Iteration statistics are keyed by life cycle and must report recurrent (SSM) page
// movement alongside attention movement, otherwise KDA recurrent-state offload, onboard
// and drop are invisible to callers. The global cache-hit counters are the deliberate
// exception: they stay attention-only.
//
// The tiers below give the attention life cycle 4 GPU and 2 host slots of 1 MiB, and the
// SSM life cycle 1 GPU and 1 host slot of 2 MiB, so a second sequence evicts the first and
// a second eviction round overflows the host pool.
namespace
{
constexpr int kHybridBlocks = 3;
constexpr CacheLevel kHybridHostLevel{1};

int64_t slotBytesFor(StorageManager const& storage, CacheLevel level, LifeCycleId lifeCycle)
{
    int64_t bytes = 0;
    for (size_t const size : storage.slotSize(storage.getPoolGroupIndex(level, lifeCycle)))
    {
        bytes += static_cast<int64_t>(size);
    }
    return bytes;
}

std::vector<TokenIdExt> makeTokens(KvCacheManager const& manager, int firstToken)
{
    std::vector<TokenIdExt> tokens;
    for (int offset = 0; offset < kHybridBlocks * manager.tokensPerBlock(); ++offset)
    {
        tokens.emplace_back(TokenId{firstToken + offset});
    }
    return tokens;
}

// Fill a sequence, park it, then start a second one that needs the same slots. Returns the
// still-open second sequence so the caller can close it to trigger the onboard.
std::pair<std::shared_ptr<KvCache>, std::shared_ptr<KvCache>> evictFirstSequence(
    KvCacheManager& manager, cudaStream_t stream, int firstToken)
{
    auto const tokens = makeTokens(manager, firstToken);
    auto first = manager.createKvCache();
    EXPECT_TRUE(first->resume(reinterpret_cast<CUstream>(stream)));
    EXPECT_TRUE(first->resize(static_cast<int>(tokens.size())));
    first->commit(toSpan(tokens));
    first->suspend();

    auto second = manager.createKvCache();
    EXPECT_TRUE(second->resume(reinterpret_cast<CUstream>(stream)));
    EXPECT_TRUE(second->resize(static_cast<int>(tokens.size())));
    return {std::move(first), std::move(second)};
}
} // namespace

TEST(KvCacheManagerV2StatsTest, OffloadAndOnboardAreRecordedForAttentionAndSsmLifeCycles)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeHybridTieredConfig());
    auto& storage = manager->storage();
    LifeCycleId const attention{0};
    LifeCycleId const ssm{1};
    ASSERT_TRUE(std::holds_alternative<AttnLifeCycle>(manager->lifeCycles().getLifeCycle(attention)));
    ASSERT_FALSE(std::holds_alternative<AttnLifeCycle>(manager->lifeCycles().getLifeCycle(ssm)));

    manager->getAndResetIterationStats();
    auto [first, second] = evictFirstSequence(*manager, stream, 0);

    auto const offload = manager->getAndResetIterationStats();
    ASSERT_EQ(offload.size(), 2) << "both life cycles must report offload";
    for (LifeCycleId const lifeCycle : {attention, ssm})
    {
        auto const& stats = offload.at(lifeCycle);
        EXPECT_GT(stats.iterOffloadBlocks, 0) << "life cycle " << lifeCycle.value();
        EXPECT_EQ(stats.iterOffloadBytes, stats.iterOffloadBlocks * slotBytesFor(storage, kHotLevel, lifeCycle));
    }

    second->close();
    ASSERT_TRUE(first->resume(reinterpret_cast<CUstream>(stream)));

    auto const onboard = manager->getAndResetIterationStats();
    ASSERT_EQ(onboard.size(), 2) << "both life cycles must report onboard";
    for (LifeCycleId const lifeCycle : {attention, ssm})
    {
        auto const& stats = onboard.at(lifeCycle);
        EXPECT_GT(stats.iterOnboardBlocks, 0) << "life cycle " << lifeCycle.value();
        EXPECT_EQ(stats.iterOnboardBytes, stats.iterOnboardBlocks * slotBytesFor(storage, kHotLevel, lifeCycle));
    }

    first->close();
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(KvCacheManagerV2StatsTest, SsmOnboardLeavesGlobalAllocCountersToAttention)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeHybridTieredConfig());
    LifeCycleId const attention{0};
    LifeCycleId const ssm{1};

    manager->getAndResetIterationStats();
    auto [first, second] = evictFirstSequence(*manager, stream, 0);
    manager->getAndResetIterationStats();

    second->close();
    auto const allocTotalBefore = manager->getCommittedStats().allocTotalBlocks;
    auto const allocNewBefore = manager->getCommittedStats().allocNewBlocks;
    ASSERT_TRUE(first->resume(reinterpret_cast<CUstream>(stream)));
    auto const allocTotalDelta = manager->getCommittedStats().allocTotalBlocks - allocTotalBefore;
    auto const allocNewDelta = manager->getCommittedStats().allocNewBlocks - allocNewBefore;

    auto const onboard = manager->getAndResetIterationStats();
    ASSERT_EQ(onboard.size(), 2);
    auto const attentionOnboard = onboard.at(attention).iterAllocTotalBlocks;
    auto const ssmOnboard = onboard.at(ssm).iterAllocTotalBlocks;
    // Both life cycles onboard, so a global delta equal to the attention share alone is
    // only possible if the SSM share was excluded.
    ASSERT_GT(attentionOnboard, 0);
    ASSERT_GT(ssmOnboard, 0);
    EXPECT_EQ(allocTotalDelta, attentionOnboard);
    EXPECT_EQ(allocNewDelta, attentionOnboard);

    first->close();
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(KvCacheManagerV2StatsTest, HostDropIsRecordedForAttentionAndSsmLifeCycles)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeHybridTieredConfig());
    auto& storage = manager->storage();
    LifeCycleId const attention{0};
    LifeCycleId const ssm{1};

    // First round fills the host pools.
    auto [first, second] = evictFirstSequence(*manager, stream, 0);
    second->close();
    first->close();

    // Second round uses disjoint tokens, so nothing is reused and the host pools overflow.
    manager->getAndResetIterationStats();
    auto [third, fourth] = evictFirstSequence(*manager, stream, 1000);

    auto const dropped = manager->getAndResetIterationStats();
    ASSERT_EQ(dropped.size(), 2) << "both life cycles must report host drops";
    for (LifeCycleId const lifeCycle : {attention, ssm})
    {
        auto const& stats = dropped.at(lifeCycle);
        EXPECT_GT(stats.iterHostDroppedBlocks, 0) << "life cycle " << lifeCycle.value();
        EXPECT_EQ(stats.iterHostDroppedBytes,
            stats.iterHostDroppedBlocks * slotBytesFor(storage, kHybridHostLevel, lifeCycle));
    }

    fourth->close();
    third->close();
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(KvCacheManagerV2StatsTest, GpuOnlyCacheDoesNotCountHostDrops)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto config = makeHybridTieredConfig();
    config.cacheTiers.pop_back();
    auto manager = std::make_shared<KvCacheManager>(config);
    auto const tokens = makeTokens(*manager, 0);
    auto first = manager->createKvCache();
    ASSERT_TRUE(first->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(first->resize(static_cast<int>(tokens.size())));
    first->commit(toSpan(tokens));
    first->close();
    manager->getAndResetIterationStats();

    auto countDrops = [&]
    {
        int64_t total = 0;
        for (auto const& pool : manager->getStorageStatistics(kHotLevel))
        {
            total += pool.movement.capacityDroppedBlocks;
        }
        return total;
    };
    auto const before = countDrops();
    auto second = manager->createKvCache();
    ASSERT_TRUE(second->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(second->resize(static_cast<int>(tokens.size())));

    auto const dropped = manager->getAndResetIterationStats();
    EXPECT_GT(countDrops(), before);
    for (auto const& [lifeCycle, stats] : dropped)
    {
        EXPECT_EQ(stats.iterHostDroppedBlocks, 0) << "life cycle " << lifeCycle.value();
        EXPECT_EQ(stats.iterHostDroppedBytes, 0) << "life cycle " << lifeCycle.value();
    }
    second->close();
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

} // namespace
