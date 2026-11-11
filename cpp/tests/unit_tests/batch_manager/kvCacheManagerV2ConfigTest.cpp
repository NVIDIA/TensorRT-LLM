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
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/lifeCycleRegistry.h"
#include "kv_cache_manager_v2/storage/config.h"
#include "tensorrt_llm/common/tllmException.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <limits>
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
using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeReplayRegionConfig;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeTieredConfig;

//! The in-flight bound of a step that writes one token per request and keeps it.
constexpr int kMaxInFlightTokens = 1;

AttentionLayerConfig makeAttentionLayer(LayerId layerId, bool isSparse, size_t bufferSize = 4096)
{
    AttentionLayerConfig layer{
        .layerId = layerId, .buffers = {BufferConfig{.role = "key", .size = bufferSize, .isSparse = isSparse}}};
    if (isSparse)
    {
        layer.sparseCache = SparseCacheConfig{/*numSelectedBlocks=*/1, /*maxCachedUnits=*/2, /*unitTokens=*/4};
    }
    return layer;
}

TEST(KvCacheManagerV2ConfigTest, ExistingBufferConfigurationDefaultsToDense)
{
    BufferConfig const buffer{"key", 4096, 2};
    EXPECT_FALSE(buffer.isSparse);
    EXPECT_EQ(buffer.tokensPerBlockOverride, 2);
    EXPECT_NO_THROW(makeConfig().validate());
}

TEST(KvCacheManagerV2ConfigTest, SparseCacheCapacityRespectsProbeLimitAfterPageRounding)
{
    constexpr int kTokensPerBlock = 128;

    struct Boundary
    {
        int unitTokens;
        int maxCachedUnits;
    };

    constexpr Boundary kBoundaries[] = {{128, 16'382}, {1, 16'256}, {4, 16'352}};
    for (auto const& boundary : kBoundaries)
    {
        SCOPED_TRACE(boundary.unitTokens);
        SparseCacheConfig cache{
            .numSelectedBlocks = 2, .maxCachedUnits = boundary.maxCachedUnits, .unitTokens = boundary.unitTokens};
        EXPECT_NO_THROW(cache.validate(kTokensPerBlock, kMaxInFlightTokens));
        ++cache.maxCachedUnits;
        EXPECT_THROW(cache.validate(kTokensPerBlock, kMaxInFlightTokens), std::runtime_error);
    }
}

TEST(KvCacheManagerV2ConfigTest, SparseCacheHoldsASelectionBesideTheInFlightUnits)
{
    constexpr int kTokensPerBlock = 128;
    constexpr int kSelected = 2;

    struct Bound
    {
        int unitTokens;
        int maxInFlightTokens;
        int inFlightUnits;
    };

    // Both watermarks round down to units, so a gap of t tokens spans ceil(t / unitTokens).
    constexpr Bound kBounds[] = {{1, 1, 1}, {1, 6, 6}, {4, 1, 1}, {4, 4, 1}, {4, 5, 2}, {4, 10, 3}, {128, 10, 1}};
    for (auto const& bound : kBounds)
    {
        SCOPED_TRACE(bound.unitTokens);
        SCOPED_TRACE(bound.maxInFlightTokens);
        SparseCacheConfig cache{.numSelectedBlocks = kSelected,
            .maxCachedUnits = kSelected + bound.inFlightUnits,
            .unitTokens = bound.unitTokens};
        EXPECT_EQ(SparseCacheConfig::maxInFlightUnits(bound.maxInFlightTokens, cache.unitTokens), bound.inFlightUnits);
        EXPECT_NO_THROW(cache.validate(kTokensPerBlock, bound.maxInFlightTokens));
        --cache.maxCachedUnits;
        EXPECT_THROW(cache.validate(kTokensPerBlock, bound.maxInFlightTokens), std::runtime_error);
    }

    auto config = makeConfig();
    config.sparseMaxInFlightTokens = 0;
    EXPECT_THROW(config.validate(), AssertionError);
}

TEST(KvCacheManagerV2ConfigTest, SparseCacheFloorIsOneQuerysSelectionHoweverWideTheRow)
{
    auto config = makeConfig();
    config.tokensPerBlock = 128;
    auto layer = makeAttentionLayer(0, true);
    layer.buffers.push_back(BufferConfig{.role = "index", .size = 256});
    // Two selected units beside the one unit a token in flight spans: the floor for one query.
    layer.sparseCache = SparseCacheConfig{.numSelectedBlocks = 2, .maxCachedUnits = 3, .unitTokens = 128};
    config.layers = {layer};
    for (int const queries : {1, 2, 8})
    {
        SCOPED_TRACE(queries);
        config.sparseQueriesPerRequest = queries;
        EXPECT_NO_THROW(config.validate());
    }

    // A request feeds a step at least one query token.
    config.sparseQueriesPerRequest = 0;
    EXPECT_THROW(config.validate(), AssertionError);

    // One in-flight unit also occupies a position in the resolve row.
    config.sparseQueriesPerRequest = (SparseCacheConfig::kMaxResolveRow - 1) / 2;
    EXPECT_NO_THROW(config.validate());
    ++config.sparseQueriesPerRequest;
    EXPECT_THROW(config.validate(), std::runtime_error);
    config.sparseQueriesPerRequest = std::numeric_limits<int>::max();
    EXPECT_THROW(config.validate(), std::runtime_error);
}

TEST(KvCacheManagerV2ConfigTest, OversizedSparseCacheFailsManagerConfigValidation)
{
    auto config = makeConfig();
    config.tokensPerBlock = 128;
    auto layer = makeAttentionLayer(0, true);
    layer.buffers.push_back(BufferConfig{.role = "index", .size = 256});
    // Eight selections of 2048 tokens plus one in-flight token round to 16,512 entries.
    layer.sparseCache = SparseCacheConfig{.numSelectedBlocks = 2048, .maxCachedUnits = 16'512, .unitTokens = 1};
    config.layers = {layer};
    try
    {
        config.validate();
        FAIL() << "An oversized sparse cache must fail before manager construction";
    }
    catch (std::runtime_error const& error)
    {
        std::string const message = error.what();
        EXPECT_NE(message.find("maxCachedUnits=16512"), std::string::npos);
        EXPECT_NE(message.find("supported capacity of 16256"), std::string::npos);
        EXPECT_NE(message.find("reduce gpu_cache_factor"), std::string::npos);
    }
}

TEST(KvCacheManagerV2ConfigTest, SparseCacheCapacityValidationHandlesLargeInputs)
{
    constexpr int kTokensPerBlock = 128;
    constexpr int kIntMax = std::numeric_limits<int>::max();
    SparseCacheConfig const wide{.numSelectedBlocks = 2, .maxCachedUnits = kIntMax, .unitTokens = 1};
    EXPECT_THROW(wide.validate(kTokensPerBlock, kMaxInFlightTokens), std::runtime_error);
    // Two selected units beside the one a token in flight spans: an exact fit.
    SparseCacheConfig cache{.numSelectedBlocks = 2, .maxCachedUnits = 3, .unitTokens = 4};
    EXPECT_NO_THROW(cache.validate(kTokensPerBlock, kMaxInFlightTokens));
    // A bound near INT_MAX spans more units than any cache holds, without overflowing.
    EXPECT_EQ(SparseCacheConfig::maxInFlightUnits(kIntMax, cache.unitTokens), kIntMax / 4 + 1);
    EXPECT_THROW(cache.validate(kTokensPerBlock, kIntMax), std::runtime_error);
    // As does a selection of INT_MAX units beside the one in flight.
    cache.numSelectedBlocks = kIntMax;
    EXPECT_THROW(cache.validate(kTokensPerBlock, kMaxInFlightTokens), std::runtime_error);
}

TEST(KvCacheManagerV2ConfigTest, SparseCacheCapacityValidationRejectsNonPositivePageSize)
{
    SparseCacheConfig const cache{.numSelectedBlocks = 2, .maxCachedUnits = 4, .unitTokens = 1};
    EXPECT_THROW(cache.validate(0, kMaxInFlightTokens), std::runtime_error);
    EXPECT_THROW(cache.validate(-1, kMaxInFlightTokens), std::runtime_error);
}

TEST(KvCacheManagerV2ConfigTest, PartialSparseUnitsRequireIndependentSelections)
{
    SparseCacheConfig cache{.numSelectedBlocks = 16, .maxCachedUnits = 17, .unitTokens = 128};
    EXPECT_FALSE(cache.includePartialUnits);
    cache.includePartialUnits = true;
    EXPECT_NO_THROW(cache.validate(128, kMaxInFlightTokens));
    cache.selectionId = 1;
    EXPECT_THROW(cache.validate(128, kMaxInFlightTokens), std::runtime_error);
    cache.includePartialUnits = false;
    EXPECT_NO_THROW(cache.validate(128, kMaxInFlightTokens));
}

TEST(KvCacheManagerV2ConfigTest, PartialSparseUnitsHoldOneTokenInFlight)
{
    // A growing unit is in flight from its first token: at four tokens a unit, history 3
    // and capacity 5 span units 0 and 1, one more than a two-token bound counts.
    SparseCacheConfig cache{.numSelectedBlocks = 2, .maxCachedUnits = 4, .unitTokens = 4};
    cache.includePartialUnits = true;
    EXPECT_EQ(SparseCacheConfig::maxInFlightUnits(2, cache.unitTokens), 1);
    EXPECT_NO_THROW(cache.validate(128, 1));
    EXPECT_THROW(cache.validate(128, 2), std::runtime_error);
    // Whole units round both watermarks down, so the same span holds one unit.
    cache.includePartialUnits = false;
    EXPECT_NO_THROW(cache.validate(128, 2));
}

TEST(KvCacheManagerV2ConfigTest, ReuseMatchAlignmentMustDivideTokensPerBlock)
{
    auto config = makeConfig();
    ASSERT_EQ(config.tokensPerBlock, 4);
    EXPECT_EQ(config.reuseMatchAlignment, 1);
    for (int const alignment : {1, 2, 4})
    {
        config.reuseMatchAlignment = alignment;
        EXPECT_NO_THROW(config.validate()) << "alignment " << alignment;
    }
    for (int const alignment : {0, -4, 3, 8})
    {
        config.reuseMatchAlignment = alignment;
        EXPECT_THROW(config.validate(), AssertionError) << "alignment " << alignment;
    }
}

TEST(KvCacheManagerV2ConfigTest, OneLayerMayMixSparseAndDenseBuffers)
{
    // Sparsity picks a buffer's pool and nothing above it, so an indexer and the data it
    // selects over stay in the one layer they belong to.
    auto config = makeTieredConfig();
    for (bool const firstIsSparse : {false, true})
    {
        auto layer = makeAttentionLayer(0, firstIsSparse);
        layer.buffers.push_back(BufferConfig{.role = "value", .size = 4096, .isSparse = !firstIsSparse});
        config.layers = {layer};
        ASSERT_NO_THROW(config.validate());
        auto const storage = createStorageConfig(config);
        auto const attributes = storage.bufferAttributes();
        auto const& key = attributes.at(BufferId{0, "key"});
        auto const& value = attributes.at(BufferId{0, "value"});
        // One life cycle, one pool group, but a pool each: equal sizes do not coalesce
        // across sparsity, because the two pools differ in medium.
        EXPECT_EQ(key.lifeCycleId, value.lifeCycleId);
        EXPECT_EQ(storage.slotDescList.size(), PoolGroupIndex{1});
        EXPECT_NE(key.poolIndex, value.poolIndex);
    }
}

TEST(KvCacheManagerV2ConfigTest, SparseSsmBuffersAreRejected)
{
    auto config = makeTieredConfig();
    config.commitMinSnapshot = true;
    config.layers
        = {SsmLayerConfig{.layerId = 0, .buffers = {BufferConfig{.role = "state", .size = 4096, .isSparse = true}}}};
    EXPECT_THROW(config.validate(), std::invalid_argument);
    EXPECT_THROW(createStorageConfig(config), std::invalid_argument);
}

TEST(KvCacheManagerV2ConfigTest, SparseAndDenseLayersShareALifeCycleButNotAPool)
{
    auto config = makeTieredConfig();
    config.layers = {makeAttentionLayer(0, false), makeAttentionLayer(1, true), makeAttentionLayer(2, false),
        makeAttentionLayer(3, true)};
    ASSERT_NO_THROW(config.validate());

    LifeCycleRegistry const registry(config);
    auto const storage = createStorageConfig(config);
    auto const attributes = storage.bufferAttributes();
    auto const grouping = storage.lifeCycleGrouping();
    auto const& dense = attributes.at(BufferId{0, "key"});
    auto const& sparse = attributes.at(BufferId{1, "key"});

    // Sparsity is not part of a life cycle's identity, so layers alike in window and sinks
    // share one however their buffers are backed.
    EXPECT_EQ(registry.size(), LifeCycleId{1});
    EXPECT_EQ(storage.slotDescList.size(), PoolGroupIndex{1});
    EXPECT_EQ(dense.lifeCycleId, sparse.lifeCycleId);
    EXPECT_EQ(grouping[dense.lifeCycleId], grouping[sparse.lifeCycleId]);
    // Separate pools, because only one of them is host-backed.
    EXPECT_NE(dense.poolIndex, sparse.poolIndex);

    auto const& otherDense = attributes.at(BufferId{2, "key"});
    auto const& otherSparse = attributes.at(BufferId{3, "key"});
    EXPECT_EQ(dense.poolIndex, otherDense.poolIndex);
    EXPECT_EQ(sparse.poolIndex, otherSparse.poolIndex);
    EXPECT_EQ(otherSparse.offset, sparse.offset + sparse.size);
    EXPECT_EQ(otherDense.offset, dense.offset + dense.size);
}

TEST(KvCacheManagerV2ConfigTest, MatchingSlotShapesSharePoolsAcrossWindows)
{
    auto config = makeTieredConfig();
    config.layers.clear();
    for (LayerId layerId = 0; layerId < 4; ++layerId)
    {
        auto layer = makeAttentionLayer(layerId, layerId >= 2);
        layer.slidingWindowSize = layerId % 2 == 0 ? 128 : 256;
        config.layers.push_back(layer);
    }
    ASSERT_NO_THROW(config.validate());

    auto const storage = createStorageConfig(config);
    auto const attributes = storage.bufferAttributes();
    auto const grouping = storage.lifeCycleGrouping();
    auto poolGroup = [&](LayerId layerId) { return grouping[attributes.at(BufferId{layerId, "key"}).lifeCycleId]; };
    // Two life cycles, one per window; sparsity is not part of their identity, so layer 0
    // (dense) and layer 2 (sparse) share one. Both life cycles present the same pools --
    // a dense 4096 and a sparse 4096 -- so one pool group serves them.
    EXPECT_EQ(storage.numLifeCycles(), LifeCycleId{2});
    EXPECT_EQ(storage.slotDescList.size(), PoolGroupIndex{1});
    EXPECT_EQ(poolGroup(0), poolGroup(1));
    EXPECT_EQ(poolGroup(0), poolGroup(2));
    EXPECT_EQ(poolGroup(2), poolGroup(3));
    // Sparsity still separates the pools within that group.
    auto poolOf = [&](LayerId layerId) { return attributes.at(BufferId{layerId, "key"}).poolIndex; };
    EXPECT_NE(poolOf(0), poolOf(2));
}

TEST(KvCacheManagerV2ConfigTest, SinkRequiredOnlyWindowsShareRequiredPools)
{
    auto config = makeTieredConfig();
    auto sinkOnly = makeAttentionLayer(1, false);
    sinkOnly.slidingWindowSize = 128;
    sinkOnly.numSinkTokens = 4;
    sinkOnly.reusePolicy = ReusePolicy::SINK_REQUIRED_ONLY;
    auto optional = sinkOnly;
    optional.layerId = 2;
    optional.reusePolicy = ReusePolicy::OPTIONAL;
    config.layers = {makeAttentionLayer(0, false), sinkOnly, optional};
    ASSERT_NO_THROW(config.validate());

    auto const storage = createStorageConfig(config);
    auto const attributes = storage.bufferAttributes();
    auto const grouping = storage.lifeCycleGrouping();
    auto const& full = attributes.at(BufferId{0, "key"});
    auto const& window = attributes.at(BufferId{1, "key"});
    auto const& optionalWindow = attributes.at(BufferId{2, "key"});
    // Three life cycles of one page shape: the SINK_REQUIRED_ONLY window shares the REQUIRED
    // layer's pool group, and OPTIONAL keeps its own.
    EXPECT_EQ(storage.numLifeCycles(), LifeCycleId{3});
    EXPECT_EQ(storage.slotDescList.size(), PoolGroupIndex{2});
    EXPECT_EQ(grouping[full.lifeCycleId], grouping[window.lifeCycleId]);
    EXPECT_NE(grouping[full.lifeCycleId], grouping[optionalWindow.lifeCycleId]);
}

TEST(KvCacheManagerV2ConfigTest, SparseBuffersCoalesceBySize)
{
    // A sparse buffer's `size` is its whole page, as for any other buffer, so two of equal
    // size coalesce however finely each divides its page into selection units.
    auto config = makeTieredConfig();
    auto firstLayer = makeAttentionLayer(0, true, 4096);
    firstLayer.sparseCache = SparseCacheConfig{/*numSelectedBlocks=*/1, /*maxCachedUnits=*/2, /*unitTokens=*/2};
    config.layers = {firstLayer, makeAttentionLayer(1, true, 4096)};
    ASSERT_NO_THROW(config.validate());

    auto const storage = createStorageConfig(config);
    auto const attributes = storage.bufferAttributes();
    auto const& first = attributes.at(BufferId{0, "key"});
    auto const& second = attributes.at(BufferId{1, "key"});
    EXPECT_EQ(storage.numLifeCycles(), LifeCycleId{1});
    EXPECT_EQ(storage.slotDescList.size(), PoolGroupIndex{1});
    EXPECT_EQ(first.lifeCycleId, second.lifeCycleId);
    EXPECT_EQ(first.poolIndex, second.poolIndex);
    EXPECT_EQ(first.size, second.size);
    EXPECT_EQ(second.offset, first.offset + first.size);
    // tokensPerBlockOverride is the index converter's, and a sparse buffer does not use it.
    EXPECT_EQ(first.expansion, 1);
    EXPECT_EQ(second.expansion, 1);
}

TEST(KvCacheManagerV2ConfigTest, AttentionBufferPoliciesOverrideLayerDefault)
{
    auto config = makeConfig();
    std::get<AttentionLayerConfig>(config.layers.front()).slidingWindowSize = 8;
    auto& buffer = std::get<AttentionLayerConfig>(config.layers.front()).buffers.front();
    buffer.reusePolicy = ReusePolicy::REQUIRED;
    EXPECT_NO_THROW(config.validate());
    EXPECT_NO_THROW(createStorageConfig(config));
    for (auto const policy : {ReusePolicy::PRIVATE, ReusePolicy::OPTIONAL})
    {
        buffer.reusePolicy = policy;
        EXPECT_NO_THROW(config.validate());
        auto const storage = createStorageConfig(config);
        LifeCycleRegistry const registry(config);
        auto const attr = storage.bufferAttributes().at(BufferId{0, buffer.role});
        EXPECT_EQ(std::get<AttnLifeCycle>(registry[attr.lifeCycleId]).reusePolicy, policy);
    }
}

TEST(KvCacheManagerV2ConfigTest, OptionalAttentionRequiresSlidingWindow)
{
    auto config = makeConfig();
    auto& layer = std::get<AttentionLayerConfig>(config.layers.front());
    layer.reusePolicy = ReusePolicy::OPTIONAL;
    EXPECT_THROW(config.validate(), std::runtime_error);
    layer.slidingWindowSize = 8;
    EXPECT_NO_THROW(config.validate());

    layer.slidingWindowSize.reset();
    for (auto const policy : {ReusePolicy::REQUIRED, ReusePolicy::PRIVATE})
    {
        layer.buffers.front().reusePolicy = policy;
        EXPECT_NO_THROW(config.validate());
    }
    layer.reusePolicy = ReusePolicy::REQUIRED;
    layer.buffers.push_back(BufferConfig{.role = "value", .size = 4096, .reusePolicy = ReusePolicy::OPTIONAL});
    EXPECT_THROW(config.validate(), std::runtime_error);
    layer.slidingWindowSize = 8;
    EXPECT_NO_THROW(config.validate());
}

TEST(KvCacheManagerV2ConfigTest, SsmBufferReusePoliciesSplitLayerLifecycles)
{
    auto config = makeTieredConfig();
    config.commitMinSnapshot = true;
    for (LayerId layerId = 1; layerId <= 2; ++layerId)
    {
        config.layers.push_back(SsmLayerConfig{.layerId = layerId,
            .buffers = {BufferConfig{.role = "state", .size = 4096},
                BufferConfig{.role = "replay", .size = 2048, .reusePolicy = ReusePolicy::PRIVATE},
                BufferConfig{.role = "draft", .size = 2048, .reusePolicy = ReusePolicy::OPTIONAL}}});
    }
    // A layer-level PRIVATE layer shares the lifecycle of PRIVATE buffer overrides.
    config.layers.push_back(SsmLayerConfig{
        .layerId = 3, .buffers = {BufferConfig{.role = "replay", .size = 2048}}, .reusePolicy = ReusePolicy::PRIVATE});
    ASSERT_NO_THROW(config.validate());

    LifeCycleRegistry const registry(config);
    auto const storage = createStorageConfig(config);
    auto const attributes = storage.bufferAttributes();
    auto lifeCycle = [&](LayerId layerId, DataRole const& role) {
        return attributes.at(BufferId{layerId, role}).lifeCycleId;
    };
    auto const required = lifeCycle(1, "state");
    auto const privateLc = lifeCycle(1, "replay");
    auto const optional = lifeCycle(1, "draft");

    // Lifecycles are registered in buffer order, after the attention layer's.
    EXPECT_EQ(registry.size(), LifeCycleId{4});
    EXPECT_EQ(storage.numLifeCycles(), LifeCycleId{4});
    EXPECT_EQ(required, LifeCycleId{1});
    EXPECT_EQ(privateLc, LifeCycleId{2});
    EXPECT_EQ(optional, LifeCycleId{3});
    EXPECT_EQ(registry.ssmLifeCycleIds(), (std::vector<LifeCycleId>{required, privateLc, optional}));
    EXPECT_EQ(registry.requiredSsmLifeCycleId(), required);
    EXPECT_EQ(std::get<SsmLifeCycle>(registry[privateLc]).reusePolicy, ReusePolicy::PRIVATE);
    EXPECT_EQ(std::get<SsmLifeCycle>(registry[optional]).reusePolicy, ReusePolicy::OPTIONAL);
    EXPECT_EQ(lifeCycle(2, "state"), required);
    EXPECT_EQ(lifeCycle(2, "replay"), privateLc);
    EXPECT_EQ(lifeCycle(2, "draft"), optional);
    EXPECT_EQ(lifeCycle(3, "replay"), privateLc);

    auto const layerLifeCycles = storage.layerToLifeCycleIds();
    EXPECT_EQ(layerLifeCycles.size(), 4U);
    EXPECT_EQ(layerLifeCycles.at(0), (std::vector<LifeCycleId>{LifeCycleId{0}}));
    EXPECT_EQ(layerLifeCycles.at(1), (std::vector<LifeCycleId>{required, privateLc, optional}));
    EXPECT_EQ(layerLifeCycles.at(2), (std::vector<LifeCycleId>{required, privateLc, optional}));
    EXPECT_EQ(layerLifeCycles.at(3), (std::vector<LifeCycleId>{privateLc}));

    auto const grouping = storage.lifeCycleGrouping();
    EXPECT_NE(grouping[required], grouping[privateLc]);
    EXPECT_NE(grouping[required], grouping[optional]);
    EXPECT_NE(grouping[privateLc], grouping[optional]);
}

TEST(KvCacheManagerV2ConfigTest, RegionsKeepLayerLifecycleIdsAndBufferAttributes)
{
    // The replay-region layout against the same layers with no region: every layer buffer keeps its
    // lifecycle id and slot offset, and the region's lifecycle is numbered after all of them.
    auto const withRegion = makeReplayRegionConfig(32 << 20, std::nullopt);
    auto withoutRegion = withRegion;
    withoutRegion.regions.clear();
    ASSERT_NO_THROW(withRegion.validate());
    ASSERT_NO_THROW(withoutRegion.validate());

    LifeCycleRegistry const plain(withoutRegion);
    LifeCycleRegistry const registry(withRegion);
    ASSERT_EQ(plain.size(), LifeCycleId{3});
    ASSERT_EQ(registry.size(), LifeCycleId{4});
    for (LifeCycleId id{0}; id < plain.size(); ++id)
    {
        SCOPED_TRACE(id.value());
        EXPECT_EQ(registry[id], plain[id]);
    }
    LifeCycleId const region{3};
    EXPECT_EQ(registry.numRegions(), 1);
    EXPECT_EQ(registry.regionLifeCycleId(0), region);
    EXPECT_EQ(registry.regionLifeCycleId(std::string{"replay"}), region);
    EXPECT_THROW(static_cast<void>(registry.regionLifeCycleId(std::string{"missing"})), std::out_of_range);
    EXPECT_EQ(registry[region], (LifeCycle{SsmLifeCycle{ReusePolicy::PRIVATE, 0}}));
    EXPECT_EQ(registry.ssmLifeCycleIds(), (std::vector<LifeCycleId>{LifeCycleId{1}, region}));
    EXPECT_EQ(registry.requiredSsmLifeCycleId(), LifeCycleId{1});

    auto const plainStorage = createStorageConfig(withoutRegion);
    auto const storage = createStorageConfig(withRegion);
    auto const attributes = storage.bufferAttributes();
    for (auto const& [buffer, attr] : plainStorage.bufferAttributes())
    {
        SCOPED_TRACE(std::to_string(buffer.layerId) + "/" + buffer.role);
        auto const& other = attributes.at(buffer);
        EXPECT_EQ(other.lifeCycleId, attr.lifeCycleId);
        EXPECT_EQ(other.offset, attr.offset);
        EXPECT_EQ(other.size, attr.size);
    }
    // Both layers' old_x buffers coalesce into one region slot, in layer order.
    for (LayerId const layerId : {1, 2})
    {
        auto const& attr = attributes.at(BufferId{layerId, "old_x"});
        EXPECT_EQ(attr.lifeCycleId, region);
        EXPECT_EQ(attr.offset, layerId == 1 ? 0U : 2048U);
        EXPECT_EQ(attr.size, 2048U);
        EXPECT_EQ(storage.layerToLifeCycleIds().at(layerId), (std::vector<LifeCycleId>{LifeCycleId{1}, region}));
    }
    // A region without a fixed slot count joins the pool group of equal policy and slot sizes.
    auto const grouping = storage.lifeCycleGrouping();
    EXPECT_EQ(storage.slotDescList.size(), plainStorage.slotDescList.size());
    EXPECT_EQ(grouping[region], grouping[LifeCycleId{2}]);
    for (auto const& fixed : storage.fixedSlotCounts)
    {
        EXPECT_FALSE(fixed.has_value());
    }
}

TEST(KvCacheManagerV2ConfigTest, RegionLifecyclesAreNeverMerged)
{
    // A PRIVATE override on layer 1 gives SsmLifeCycle{PRIVATE}; two PRIVATE request regions with the same
    // policy, one fixed and one not, sit on layer 2. All three stay separate lifecycles.
    auto config = makeTieredConfig();
    config.commitMinSnapshot = true;
    config.layers.push_back(SsmLayerConfig{.layerId = 1,
        .buffers = {BufferConfig{.role = "state", .size = 4096},
            BufferConfig{.role = "replay", .size = 2048, .reusePolicy = ReusePolicy::PRIVATE}}});
    config.layers.push_back(SsmLayerConfig{.layerId = 2, .buffers = {BufferConfig{.role = "state", .size = 4096}}});
    config.regions.push_back(RegionConfig{.name = "first",
        .buffers = {RegionBuffer{.layerId = 2, .buffer = BufferConfig{.role = "replay", .size = 2048}}},
        .fixedSlotCount = 5});
    config.regions.push_back(RegionConfig{.name = "second",
        .buffers = {RegionBuffer{.layerId = 2, .buffer = BufferConfig{.role = "count", .size = 2048}}}});
    config.regions.push_back(RegionConfig{.name = "third",
        .buffers = {RegionBuffer{.layerId = 1, .buffer = BufferConfig{.role = "count", .size = 2048}}},
        .fixedSlotCount = 7});
    ASSERT_NO_THROW(config.validate());

    LifeCycleRegistry const registry(config);
    std::vector<LifeCycle> const expected{AttnLifeCycle{}, SsmLifeCycle{ReusePolicy::REQUIRED},
        SsmLifeCycle{ReusePolicy::PRIVATE}, SsmLifeCycle{ReusePolicy::PRIVATE, 0},
        SsmLifeCycle{ReusePolicy::PRIVATE, 1}, SsmLifeCycle{ReusePolicy::PRIVATE, 2}};
    ASSERT_EQ(registry.size(), LifeCycleId{static_cast<int>(expected.size())});
    for (LifeCycleId id{0}; id < registry.size(); ++id)
    {
        SCOPED_TRACE(id.value());
        EXPECT_EQ(registry[id], expected.at(id.value()));
    }

    auto const storage = createStorageConfig(config);
    auto const attributes = storage.bufferAttributes();
    EXPECT_EQ(attributes.at(BufferId{1, "replay"}).lifeCycleId, LifeCycleId{2});
    EXPECT_EQ(attributes.at(BufferId{2, "replay"}).lifeCycleId, LifeCycleId{3});
    EXPECT_EQ(attributes.at(BufferId{2, "count"}).lifeCycleId, LifeCycleId{4});
    EXPECT_EQ(attributes.at(BufferId{1, "count"}).lifeCycleId, LifeCycleId{5});

    // The override lifecycle and the unfixed region have equal policy and slot sizes and share a pool group;
    // each fixed region has one of its own, holding only its lifecycle and keeping its own count.
    auto const grouping = storage.lifeCycleGrouping();
    EXPECT_EQ(grouping[LifeCycleId{2}], grouping[LifeCycleId{4}]);
    EXPECT_NE(grouping[LifeCycleId{3}], grouping[LifeCycleId{2}]);
    EXPECT_NE(grouping[LifeCycleId{5}], grouping[LifeCycleId{2}]);
    EXPECT_NE(grouping[LifeCycleId{3}], grouping[LifeCycleId{5}]);
    ASSERT_EQ(storage.fixedSlotCounts.size(), storage.slotDescList.size());
    for (PoolGroupIndex pgIdx{0}; pgIdx < storage.slotDescList.size(); ++pgIdx)
    {
        SCOPED_TRACE(pgIdx.value());
        std::optional<SlotCount> expectedFixed;
        if (pgIdx == grouping[LifeCycleId{3}])
        {
            expectedFixed = 5;
        }
        else if (pgIdx == grouping[LifeCycleId{5}])
        {
            expectedFixed = 7;
        }
        EXPECT_EQ(storage.fixedSlotCounts[pgIdx], expectedFixed);
        if (expectedFixed.has_value())
        {
            EXPECT_EQ(storage.slotDescList[pgIdx].variants.size(), 1U);
        }
    }
}

TEST(KvCacheManagerV2ConfigTest, FixedRegionGetsAPoolGroupOfItsOwn)
{
    LifeCycleId const privateAttention{2};
    auto const elastic = createStorageConfig(makeReplayRegionConfig(32 << 20, std::nullopt));
    EXPECT_EQ(elastic.lifeCycleGrouping().raw(),
        (std::vector<PoolGroupIndex>{PoolGroupIndex{0}, PoolGroupIndex{1}, PoolGroupIndex{2}, PoolGroupIndex{2}}));

    auto config = makeReplayRegionConfig(32 << 20, 9);
    // A SINK_REQUIRED_ONLY windowed layer beside the region stays ratio-sized.
    config.layers.emplace_back(AttentionLayerConfig{.layerId = 4,
        .buffers = {BufferConfig{.role = "key", .size = 4096}},
        .slidingWindowSize = 12,
        .numSinkTokens = 4,
        .reusePolicy = ReusePolicy::SINK_REQUIRED_ONLY});
    ASSERT_NO_THROW(config.validate());
    auto const fixed = createStorageConfig(config);
    auto const grouping = fixed.lifeCycleGrouping();
    // The SINK_REQUIRED_ONLY layer is a layer lifecycle, so the region still follows every layer lifecycle.
    LifeCycleId const sinkLayer{3};
    LifeCycleId const fixedRegion{4};
    EXPECT_EQ(LifeCycleRegistry(config).regionLifeCycleId(0), fixedRegion);
    EXPECT_NE(grouping[fixedRegion], grouping[privateAttention]);
    EXPECT_NE(grouping[fixedRegion], grouping[sinkLayer]);
    EXPECT_EQ(fixed.slotDescList[grouping[fixedRegion]].variants.size(), 1U);
    EXPECT_EQ(fixed.slotDescList[grouping[fixedRegion]].slotSizeList(),
        fixed.slotDescList[grouping[privateAttention]].slotSizeList());
    ASSERT_EQ(fixed.fixedSlotCounts.size(), fixed.slotDescList.size());
    for (PoolGroupIndex pgIdx{0}; pgIdx < fixed.slotDescList.size(); ++pgIdx)
    {
        SCOPED_TRACE(pgIdx.value());
        EXPECT_EQ(fixed.fixedSlotCounts[pgIdx],
            pgIdx == grouping[fixedRegion] ? std::optional<SlotCount>{9} : std::optional<SlotCount>{});
    }
}

TEST(KvCacheManagerV2ConfigTest, TokenBlockRegionLaysOutLikeItsLayerLifecycle)
{
    // The same buffers, declared on attention layers and as a token-block region on empty attention layers,
    // get the same slot layout; only the region index tells the two life cycles apart.
    for (auto const windowSize : {std::optional<int>{}, std::optional<int>{6}})
    {
        SCOPED_TRACE(windowSize.value_or(0));
        auto layers = makeTieredConfig();
        layers.layers.clear();
        auto region = layers;
        region.regions.push_back(RegionConfig{.name = "latent",
            .allocationUnit = RegionAllocationUnit::kTokenBlock,
            .reusePolicy = ReusePolicy::REQUIRED,
            .windowSize = windowSize});
        for (LayerId const layerId : {0, 1})
        {
            std::vector<BufferConfig> const buffers{
                BufferConfig{.role = "key", .size = 4096}, BufferConfig{.role = "scale", .size = 512}};
            layers.layers.emplace_back(
                AttentionLayerConfig{.layerId = layerId, .buffers = buffers, .slidingWindowSize = windowSize});
            region.layers.emplace_back(AttentionLayerConfig{.layerId = layerId});
            for (auto const& buffer : buffers)
            {
                region.regions[0].buffers.push_back(RegionBuffer{.layerId = layerId, .buffer = buffer});
            }
        }
        ASSERT_NO_THROW(layers.validate());
        ASSERT_NO_THROW(region.validate());

        LifeCycleRegistry const registry(region);
        ASSERT_EQ(registry.size(), LifeCycleId{1});
        EXPECT_EQ(registry.regionLifeCycleId(std::string{"latent"}), LifeCycleId{0});
        EXPECT_EQ(registry[LifeCycleId{0}], (LifeCycle{AttnLifeCycle{windowSize, 0, ReusePolicy::REQUIRED, 0}}));
        EXPECT_NE(registry[LifeCycleId{0}], LifeCycleRegistry(layers)[LifeCycleId{0}]);
        EXPECT_FALSE(registry.hasSSM());

        auto const layerStorage = createStorageConfig(layers);
        auto const regionStorage = createStorageConfig(region);
        auto const regionAttributes = regionStorage.bufferAttributes();
        ASSERT_EQ(regionAttributes.size(), layerStorage.bufferAttributes().size());
        for (auto const& [buffer, attr] : layerStorage.bufferAttributes())
        {
            SCOPED_TRACE(std::to_string(buffer.layerId) + "/" + buffer.role);
            auto const& other = regionAttributes.at(buffer);
            EXPECT_EQ(other.lifeCycleId, attr.lifeCycleId);
            EXPECT_EQ(other.poolIndex, attr.poolIndex);
            EXPECT_EQ(other.offset, attr.offset);
            EXPECT_EQ(other.size, attr.size);
            EXPECT_EQ(other.expansion, attr.expansion);
            EXPECT_EQ(other.scratchPagesPerBlock, attr.scratchPagesPerBlock);
        }
        ASSERT_EQ(regionStorage.slotDescList.size(), layerStorage.slotDescList.size());
        EXPECT_EQ(regionStorage.slotDescList[PoolGroupIndex{0}].slotSizeList(),
            layerStorage.slotDescList[PoolGroupIndex{0}].slotSizeList());
        EXPECT_EQ(regionStorage.layerToLifeCycleIds(), layerStorage.layerToLifeCycleIds());
    }
}

TEST(KvCacheManagerV2ConfigTest, TokenBlockRegionsWithEqualParametersStaySeparate)
{
    // Two windowless REQUIRED token-block regions and a windowless REQUIRED attention layer have equal
    // parameters; each keeps a life cycle of its own, and the regions follow the layer life cycle.
    auto config = makeTieredConfig();
    config.layers.emplace_back(AttentionLayerConfig{.layerId = 1});
    for (char const* name : {"first", "second"})
    {
        config.regions.push_back(RegionConfig{.name = name,
            .allocationUnit = RegionAllocationUnit::kTokenBlock,
            .reusePolicy = ReusePolicy::REQUIRED,
            .buffers = {RegionBuffer{.layerId = 1, .buffer = BufferConfig{.role = name, .size = 2 << 20}}}});
    }
    ASSERT_NO_THROW(config.validate());

    LifeCycleRegistry const registry(config);
    std::vector<LifeCycle> const expected{AttnLifeCycle{}, AttnLifeCycle{std::nullopt, 0, ReusePolicy::REQUIRED, 0},
        AttnLifeCycle{std::nullopt, 0, ReusePolicy::REQUIRED, 1}};
    ASSERT_EQ(registry.size(), LifeCycleId{3});
    for (LifeCycleId id{0}; id < registry.size(); ++id)
    {
        SCOPED_TRACE(id.value());
        EXPECT_EQ(registry[id], expected.at(id.value()));
    }
    EXPECT_EQ(registry.regionLifeCycleId(std::string{"first"}), LifeCycleId{1});
    EXPECT_EQ(registry.regionLifeCycleId(std::string{"second"}), LifeCycleId{2});

    // Equal policy and slot sizes still share a pool group, as layer life cycles of different windows do.
    auto const storage = createStorageConfig(config);
    auto const attributes = storage.bufferAttributes();
    EXPECT_EQ(attributes.at(BufferId{0, "key"}).lifeCycleId, LifeCycleId{0});
    EXPECT_EQ(attributes.at(BufferId{1, "first"}).lifeCycleId, LifeCycleId{1});
    EXPECT_EQ(attributes.at(BufferId{1, "second"}).lifeCycleId, LifeCycleId{2});
    EXPECT_EQ(storage.layerToLifeCycleIds().at(1), (std::vector<LifeCycleId>{LifeCycleId{1}, LifeCycleId{2}}));
    EXPECT_EQ(storage.slotDescList.size(), PoolGroupIndex{1});
}

TEST(KvCacheManagerV2ConfigTest, RegionOnlyConfigBuildsItsStorage)
{
    // Empty attention layers host the three MLA regions and declare no buffer, so every life cycle comes
    // from a region. Adding the KDA layer puts its SSM life cycle first and the replay region last.
    using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::kMlaHpWindow;
    using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeMlaRegionConfig;
    for (bool const withKda : {false, true})
    {
        SCOPED_TRACE(withKda);
        auto const config = makeMlaRegionConfig(32 << 20, withKda);
        ASSERT_NO_THROW(config.validate());
        LifeCycleRegistry const registry(config);
        int const first = withKda ? 1 : 0;
        ASSERT_EQ(registry.size(), LifeCycleId{first + static_cast<int>(config.regions.size())});
        LifeCycleId const fp4{first};
        LifeCycleId const fp8{first + 1};
        LifeCycleId const hp{first + 2};
        EXPECT_EQ(registry[fp4], (LifeCycle{AttnLifeCycle{std::nullopt, 0, ReusePolicy::REQUIRED, 0}}));
        EXPECT_EQ(registry[fp8], (LifeCycle{AttnLifeCycle{std::nullopt, 0, ReusePolicy::REQUIRED, 1}}));
        EXPECT_EQ(registry[hp], (LifeCycle{AttnLifeCycle{kMlaHpWindow, 0, ReusePolicy::REQUIRED, 2}}));
        EXPECT_EQ(registry.attentionLifeCycles().size(), 3U);
        if (withKda)
        {
            EXPECT_EQ(registry.requiredSsmLifeCycleId(), LifeCycleId{0});
            EXPECT_EQ(registry.regionLifeCycleId(std::string{"replay"}), LifeCycleId{4});
        }
        else
        {
            EXPECT_FALSE(registry.hasSSM());
        }

        auto const storage = createStorageConfig(config);
        auto const layerLifeCycles = storage.layerToLifeCycleIds();
        EXPECT_EQ(layerLifeCycles.at(0), (std::vector<LifeCycleId>{fp4, hp}));
        EXPECT_EQ(layerLifeCycles.at(2), (std::vector<LifeCycleId>{fp4, hp}));
        EXPECT_EQ(layerLifeCycles.at(3), (std::vector<LifeCycleId>{fp8}));
        auto const attributes = storage.bufferAttributes();
        // Each FP4 layer's key and scale coalesce into the latent slot; the HP buffers fill a slot of their own.
        EXPECT_EQ(attributes.at(BufferId{0, "key"}).lifeCycleId, fp4);
        EXPECT_EQ(attributes.at(BufferId{2, "key_block_scale"}).lifeCycleId, fp4);
        EXPECT_EQ(attributes.at(BufferId{2, "mla_hp_tail"}).lifeCycleId, hp);
        EXPECT_EQ(attributes.at(BufferId{3, "key"}).lifeCycleId, fp8);
        auto const grouping = storage.lifeCycleGrouping();
        EXPECT_NE(grouping[fp4], grouping[fp8]);
        EXPECT_NE(grouping[fp4], grouping[hp]);
        EXPECT_NE(grouping[fp8], grouping[hp]);
    }
}

TEST(KvCacheManagerV2ConfigTest, InvalidRegionsAreRejected)
{
    auto const base = makeReplayRegionConfig(32 << 20, 4);
    ASSERT_NO_THROW(base.validate());
    auto const expectRejected = [&](std::string const& what, auto&& mutate)
    {
        SCOPED_TRACE(what);
        auto config = base;
        mutate(config);
        EXPECT_THROW(config.validate(), std::invalid_argument);
    };
    expectRejected("empty name", [](KVCacheManagerConfig& c) { c.regions[0].name.clear(); });
    expectRejected("token-block PRIVATE region",
        [](KVCacheManagerConfig& c) { c.regions[0].allocationUnit = RegionAllocationUnit::kTokenBlock; });
    expectRejected("attention-only policy",
        [](KVCacheManagerConfig& c) { c.regions[0].reusePolicy = ReusePolicy::SINK_REQUIRED_ONLY; });
    expectRejected("request region with a window", [](KVCacheManagerConfig& c) { c.regions[0].windowSize = 8; });
    expectRejected("no buffers", [](KVCacheManagerConfig& c) { c.regions[0].buffers.clear(); });
    for (std::int64_t const count : {0, -1})
    {
        expectRejected(
            "non-positive fixed slot count", [count](KVCacheManagerConfig& c) { c.regions[0].fixedSlotCount = count; });
    }
    expectRejected("buffer-level reuse policy",
        [](KVCacheManagerConfig& c) { c.regions[0].buffers[0].buffer.reusePolicy = ReusePolicy::PRIVATE; });
    expectRejected("tokens-per-block override",
        [](KVCacheManagerConfig& c) { c.regions[0].buffers[0].buffer.tokensPerBlockOverride = 2; });
    expectRejected("sparse buffer", [](KVCacheManagerConfig& c) { c.regions[0].buffers[0].buffer.isSparse = true; });
    expectRejected("buffer declared twice",
        [](KVCacheManagerConfig& c) { c.regions[0].buffers.push_back(c.regions[0].buffers[0]); });
    expectRejected(
        "request region on an attention layer", [](KVCacheManagerConfig& c) { c.regions[0].buffers[0].layerId = 0; });
    expectRejected("buffer on a missing layer", [](KVCacheManagerConfig& c) { c.regions[0].buffers[0].layerId = 9; });
    expectRejected(
        "buffer a layer config owns", [](KVCacheManagerConfig& c) { c.regions[0].buffers[0].buffer.role = "state"; });
    expectRejected("buffer another region owns",
        [](KVCacheManagerConfig& c)
        {
            auto other = c.regions[0];
            other.name = "other";
            c.regions.push_back(std::move(other));
        });
    expectRejected("duplicate region name",
        [](KVCacheManagerConfig& c)
        {
            auto other = c.regions[0];
            other.buffers = {RegionBuffer{.layerId = 1, .buffer = BufferConfig{.role = "count", .size = 64}}};
            c.regions.push_back(std::move(other));
        });
}

TEST(KvCacheManagerV2ConfigTest, RemoteCacheTierConfigAsyncAndStagingValidation)
{
    RemoteCacheTierConfig base;
    base.quota = 64ULL << 20U;
    base.path = std::filesystem::temp_directory_path().string();
    EXPECT_EQ(base.numIoThreads, 0);
    EXPECT_FALSE(base.keepCopyAfterRestore);
    EXPECT_FALSE(base.writeThrough);
    EXPECT_FLOAT_EQ(base.protectedCopyFraction, 1.0F);
    EXPECT_EQ(base.stagingBufferBytes, 0U);
    EXPECT_NO_THROW(base.validate());

    auto validAsync = base;
    validAsync.transfer.transport = RemoteTransport::kNixl;
    validAsync.numIoThreads = 4;
    validAsync.keepCopyAfterRestore = true;
    validAsync.writeThrough = true;
    validAsync.protectedCopyFraction = 0.5F;
    validAsync.stagingBufferBytes = 128ULL << 20U;
    EXPECT_NO_THROW(validAsync.validate());

    auto validFabricKeepCopy = base;
    validFabricKeepCopy.transfer.transport = RemoteTransport::kFabric;
    validFabricKeepCopy.keepCopyAfterRestore = true;
    validFabricKeepCopy.protectedCopyFraction = 0.0F;
    validFabricKeepCopy.stagingBufferBytes = 64ULL << 20U;
    EXPECT_NO_THROW(validFabricKeepCopy.validate());

    auto validSmallStaging = base;
    validSmallStaging.stagingBufferBytes = 4096U;
    EXPECT_NO_THROW(validSmallStaging.validate());

    auto expectInvalid = [&](std::string const& what, auto&& mutate)
    {
        SCOPED_TRACE(what);
        auto cfg = base;
        mutate(cfg);
        EXPECT_THROW(cfg.validate(), std::runtime_error);
    };

    expectInvalid("negative io threads", [](RemoteCacheTierConfig& c) { c.numIoThreads = -1; });
    expectInvalid("excessive io threads", [](RemoteCacheTierConfig& c) { c.numIoThreads = 257; });
    expectInvalid("fabric with async io threads",
        [](RemoteCacheTierConfig& c)
        {
            c.transfer.transport = RemoteTransport::kFabric;
            c.numIoThreads = 2;
        });
    expectInvalid("write_through without io threads", [](RemoteCacheTierConfig& c) { c.writeThrough = true; });
    expectInvalid("fabric with write_through",
        [](RemoteCacheTierConfig& c)
        {
            c.transfer.transport = RemoteTransport::kFabric;
            c.writeThrough = true;
        });
    expectInvalid(
        "negative protected_copy_fraction", [](RemoteCacheTierConfig& c) { c.protectedCopyFraction = -0.1F; });
    expectInvalid("protected_copy_fraction above 1", [](RemoteCacheTierConfig& c) { c.protectedCopyFraction = 1.1F; });
    expectInvalid("nan protected_copy_fraction",
        [](RemoteCacheTierConfig& c) { c.protectedCopyFraction = std::numeric_limits<float>::quiet_NaN(); });
    expectInvalid("inf protected_copy_fraction",
        [](RemoteCacheTierConfig& c) { c.protectedCopyFraction = std::numeric_limits<float>::infinity(); });

    // Multi-level remote configs must use the same numIoThreads across all remote levels.
    auto multiLevel = makeConfig();
    RemoteCacheTierConfig r1 = base;
    r1.transfer.transport = RemoteTransport::kNixl;
    r1.numIoThreads = 4;
    RemoteCacheTierConfig r2 = r1;
    multiLevel.cacheTiers.emplace_back(r1);
    multiLevel.cacheTiers.emplace_back(r2);
    EXPECT_NO_THROW(multiLevel.validate());

    auto mixedZero = multiLevel;
    std::get<RemoteCacheTierConfig>(mixedZero.cacheTiers.back()).numIoThreads = 0;
    EXPECT_THROW(mixedZero.validate(), AssertionError);

    auto mixedCounts = multiLevel;
    std::get<RemoteCacheTierConfig>(mixedCounts.cacheTiers.back()).numIoThreads = 2;
    EXPECT_THROW(mixedCounts.validate(), AssertionError);
}

TEST(KvCacheManagerV2ConfigTest, RequiredRegionIsTheOnlyRequiredSsmLifecycle)
{
    // The replay-region layout with the SSM layers' state and conv buffers moved into a REQUIRED region declared
    // first: the SSM layers keep no buffers of their own.
    auto config = makeReplayRegionConfig(32 << 20, 4);
    RegionConfig recurrent{.name = "recurrent", .reusePolicy = ReusePolicy::REQUIRED};
    for (auto& layer : config.layers)
    {
        if (auto* ssm = std::get_if<SsmLayerConfig>(&layer))
        {
            for (auto const& buffer : ssm->buffers)
            {
                recurrent.buffers.push_back(RegionBuffer{.layerId = ssm->layerId, .buffer = buffer});
            }
            ssm->buffers.clear();
        }
    }
    config.regions.insert(config.regions.begin(), std::move(recurrent));
    ASSERT_NO_THROW(config.validate());

    // Layer lifecycles 0 (full attention) and 1 (PRIVATE windowed attention), then the regions in declaration
    // order. Prefix matching gates on the REQUIRED region.
    LifeCycleRegistry const registry(config);
    LifeCycleId const recurrentLc{2};
    LifeCycleId const replayLc{3};
    ASSERT_EQ(registry.size(), LifeCycleId{4});
    EXPECT_EQ(registry.regionLifeCycleId(std::string{"recurrent"}), recurrentLc);
    EXPECT_EQ(registry[recurrentLc], (LifeCycle{SsmLifeCycle{ReusePolicy::REQUIRED, 0}}));
    EXPECT_EQ(registry.ssmLifeCycleIds(), (std::vector<LifeCycleId>{recurrentLc, replayLc}));
    EXPECT_EQ(registry.requiredSsmLifeCycleId(), recurrentLc);
    auto const storage = createStorageConfig(config);
    auto const attributes = storage.bufferAttributes();
    for (LayerId const layerId : {1, 2})
    {
        SCOPED_TRACE(layerId);
        EXPECT_EQ(storage.layerToLifeCycleIds().at(layerId), (std::vector<LifeCycleId>{recurrentLc, replayLc}));
        EXPECT_EQ(attributes.at(BufferId{layerId, "state"}).lifeCycleId, recurrentLc);
        EXPECT_EQ(attributes.at(BufferId{layerId, "conv"}).lifeCycleId, recurrentLc);
        EXPECT_EQ(attributes.at(BufferId{layerId, "old_x"}).lifeCycleId, replayLc);
    }

    // Beside it, an SSM layer buffer or a second region may take any policy but REQUIRED.
    for (auto const policy : {ReusePolicy::PRIVATE, ReusePolicy::OPTIONAL, ReusePolicy::REQUIRED})
    {
        SCOPED_TRACE(static_cast<int>(policy));
        bool const admitted = policy != ReusePolicy::REQUIRED;
        auto withLayerBuffer = config;
        std::get<SsmLayerConfig>(withLayerBuffer.layers[1])
            .buffers.push_back(BufferConfig{.role = "extra", .size = 64, .reusePolicy = policy});
        ASSERT_NO_THROW(withLayerBuffer.validate());
        auto withRegion = config;
        withRegion.regions[1].reusePolicy = policy;
        ASSERT_NO_THROW(withRegion.validate());
        for (auto const* candidate : {&withLayerBuffer, &withRegion})
        {
            if (admitted)
            {
                EXPECT_NO_THROW(LifeCycleRegistry{*candidate});
            }
            else
            {
                EXPECT_THROW(LifeCycleRegistry{*candidate}, tensorrt_llm::common::TllmException);
            }
        }
    }
}

TEST(KvCacheManagerV2ConfigTest, InvalidTokenBlockRegionsAreRejected)
{
    using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeMlaRegionConfig;
    auto const base = makeMlaRegionConfig(32 << 20, /*withKda=*/true);
    ASSERT_NO_THROW(base.validate());
    auto const expectRejected = [&](std::string const& what, auto&& mutate)
    {
        SCOPED_TRACE(what);
        auto config = base;
        mutate(config);
        EXPECT_THROW(config.validate(), std::invalid_argument);
    };
    for (auto const policy : {ReusePolicy::PRIVATE, ReusePolicy::OPTIONAL, ReusePolicy::SINK_REQUIRED_ONLY})
    {
        expectRejected("non-REQUIRED policy", [policy](KVCacheManagerConfig& c) { c.regions[2].reusePolicy = policy; });
    }
    for (int const window : {0, -1})
    {
        expectRejected("non-positive window", [window](KVCacheManagerConfig& c) { c.regions[2].windowSize = window; });
    }
    expectRejected("fixed slot count", [](KVCacheManagerConfig& c) { c.regions[0].fixedSlotCount = 4; });
    expectRejected(
        "token-block region on an SSM layer", [](KVCacheManagerConfig& c) { c.regions[0].buffers[0].layerId = 1; });
    expectRejected("buffer two regions own",
        [](KVCacheManagerConfig& c) { c.regions[2].buffers[0].buffer.role = c.regions[0].buffers[0].buffer.role; });
}

} // namespace
