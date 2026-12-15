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

// Transition matrix compilation, CacheTierConfig routing validation, and planLayerGroups tests.

#include "kvCacheManagerV2LevelTestFixture.h"

namespace
{

using namespace kvcm2_level_test;

TEST(KvCacheManagerV2LevelTableTest, RulesLevelListsAreValidated)
{
    auto const check = [](std::vector<Lv> const& levels)
    {
        std::vector<TierLevelSpec> specs;
        for (Lv level : levels)
        {
            TierLevelSpec s{.tier = tierOf(level)};
            if (precisionOf(level) != kNativeFormat)
            {
                s.codecIndex = precisionOf(level) - 1;
            }
            specs.push_back(std::move(s));
        }
        validateLevelSpecs(specs);
    };
    for (auto const& levels : allValidLevelLists())
    {
        EXPECT_NO_THROW(check(levels)) << nameOf(levels);
    }
    // Not a list of the six levels in order: two levels of one precision in a group, LOW before HIGH, a group out
    // of order, a first level that is LOW.
    EXPECT_THROW(check({Lv::kGpuHi, Lv::kGpuHi}), std::invalid_argument);
    EXPECT_THROW(check({Lv::kGpuHi, Lv::kGpuLo, Lv::kGpuLo}), std::invalid_argument);
    EXPECT_THROW(check({Lv::kGpuHi, Lv::kHostHi, Lv::kHostHi}), std::invalid_argument);
    // Generic N-level formats: distinct formats in any order within a tier (including 3+ GPU levels) are valid.
    EXPECT_NO_THROW(check({Lv::kGpuHi, Lv::kHostLo, Lv::kHostHi}));
    EXPECT_NO_THROW(validateLevelSpecs({{.tier = CacheTier::GPU_MEM}, {.tier = CacheTier::GPU_MEM, .codecIndex = 0},
        {.tier = CacheTier::GPU_MEM, .codecIndex = 1}}));
    EXPECT_THROW(validateLevelSpecs({{.tier = CacheTier::GPU_MEM}, {.tier = CacheTier::GPU_MEM, .codecIndex = -1}}),
        std::invalid_argument);
    EXPECT_THROW(check({Lv::kGpuHi, Lv::kHostLo, Lv::kHostLo}), std::invalid_argument);
    EXPECT_THROW(check({Lv::kGpuHi, Lv::kHostHi, Lv::kGpuLo}), std::invalid_argument);
    EXPECT_THROW(check({Lv::kGpuHi, Lv::kDiskHi, Lv::kHostHi}), std::invalid_argument);
    EXPECT_THROW(check({Lv::kGpuLo}), std::invalid_argument);
    // Native format at level 0, and no remote tier with explicit routes.
    EXPECT_THROW(validateLevelSpecs({{.tier = CacheTier::GPU_MEM, .codecIndex = 0}, {.tier = CacheTier::HOST_MEM}}),
        std::invalid_argument);
    EXPECT_THROW(
        validateLevelSpecs({{.tier = CacheTier::GPU_MEM}, {.tier = CacheTier::REMOTE}}), std::invalid_argument);
}

TEST(KvCacheManagerV2LevelTableTest, ConfigValidatesThePrecisionListAndTheCells)
{
    for (auto const& levels : allValidLevelLists())
    {
        EXPECT_NO_THROW(makeLevelTableConfig(levels).validate()) << nameOf(levels);
        // The base default alone (no cell of a method) is valid exactly for a list without a LOW level: nothing
        // fills a LOW level, and nothing brings a page back from one.
        auto bare = makeLevelTableConfig(levels);
        applyLevels(bare, levels, {});
        if (hasLowLevel(levels))
        {
            EXPECT_THROW(bare.validate(), std::invalid_argument) << nameOf(levels);
        }
        else
        {
            EXPECT_NO_THROW(bare.validate()) << nameOf(levels);
        }
    }
    auto twoHosts = makeTieredConfig();
    twoHosts.cacheTiers.emplace_back(HostCacheTierConfig{4 << 20});
    EXPECT_NO_THROW(twoHosts.validate());
    std::get<GpuCacheTierConfig>(twoHosts.cacheTiers[0]).evict = {1};
    EXPECT_THROW(twoHosts.validate(), std::invalid_argument);

    std::vector<Lv> const four{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
    auto config = makeLevelTableConfig(four);
    std::get<GpuCacheTierConfig>(config.cacheTiers[0]).codecIndex = 0;
    EXPECT_THROW(config.validate(), std::invalid_argument);
    config = makeLevelTableConfig(four);
    applyLevels(config, four, transferMethodCells(four));
    EXPECT_NO_THROW(config.validate());
    applyLevels(config, four, pressureWithDecodeReturnCells(four));
    EXPECT_NO_THROW(config.validate());
    applyLevels(config, four, everyCell(four, /*demoteFirst=*/true));
    EXPECT_NO_THROW(config.validate());
    std::get<GpuCacheTierConfig>(config.cacheTiers[1])
        .transfer.push_back(2); // cross-format non-hot kTranscode edge is legal
    EXPECT_NO_THROW(config.validate());
    std::get<GpuCacheTierConfig>(config.cacheTiers[1]).transfer.push_back(1); // self-loop refused
    EXPECT_THROW(config.validate(), std::invalid_argument);
}

TEST(KvCacheManagerV2LevelTableTest, LowLevelNeedsACodecAndACodecNeedsALowLevel)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    EXPECT_THROW(
        {
            auto manager = std::make_shared<KvCacheManager>(makeLevelTableConfig({Lv::kGpuHi, Lv::kHostLo}));
            (void) manager;
        },
        std::invalid_argument);
    EXPECT_THROW(
        {
            auto manager = std::make_shared<KvCacheManager>(
                makeLevelTableConfig({Lv::kGpuHi, Lv::kHostHi}), nullptr, std::make_unique<HalvingColdPageCodec>());
            (void) manager;
        },
        std::invalid_argument);
    // Without a precision list a codec is the codec of every level below the first, as before.
    EXPECT_NO_THROW({
        auto manager = std::make_shared<KvCacheManager>(
            makeLevelTableConfig({Lv::kGpuHi, Lv::kHostHi}, false), nullptr, std::make_unique<HalvingColdPageCodec>());
        EXPECT_FALSE(manager->storage().hasVirtualLevels());
        EXPECT_EQ(manager->storage().cacheFormat(CacheLevel{1}), kLow); // a label only
    });
}

TEST(KvCacheManagerV2TransitionTest, RulesTheBaseDefaultAndMainsTiers)
{
    // Main's tiers, no precision list. Traditional manager: chain gpu -> host -> disk, every return to level 0.
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi, Lv::kHostHi, Lv::kDiskHi}, {}, /*withPrecisions=*/false)),
        (Rows{". P:enc A:enc", "R:dec . P:copy", "R:dec A:copy ."}));
    // Main's cold page (no precision list, a codec: every level below level 0 is labelled LOW).
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi, Lv::kHostLo, Lv::kDiskLo}, {}, /*withPrecisions=*/false, kLow)),
        (Rows{". B:enc A:enc", "R:dec . P:copy", "R:dec A:copy ."}));

    // A precision list with only HIGH levels: the base default is main. lv0 -> lv2 -> lv4 by pressure, back to
    // lv0, prefetch lv4 -> lv2. Nothing else is defined.
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi, Lv::kHostHi})), (Rows{". P:enc", "R:dec ."}));
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi, Lv::kHostHi, Lv::kDiskHi})),
        (Rows{". P:enc -", "R:dec . P:copy", "R:dec A:copy ."}));
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi})), (Rows{"."}));

    // A list with a LOW level is NOT valid with the base default alone: no cell changes a precision, so nothing
    // fills the LOW levels and nothing brings a page back from one without a read-in-place level. One sentence
    // that names the level.
    EXPECT_NE(refusalOf({Lv::kGpuHi, Lv::kHostLo}).find("has no restore destination"), std::string::npos)
        << refusalOf({Lv::kGpuHi, Lv::kHostLo});
    EXPECT_NE(refusalOf({Lv::kGpuHi, Lv::kHostLo, Lv::kDiskLo}).find("has no restore destination"), std::string::npos);
    for (auto const& levels : std::vector<std::vector<Lv>>{{Lv::kGpuHi, Lv::kGpuLo},
             {Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo}, {Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo},
             {Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo}})
    {
        EXPECT_NE(refusalOf(levels).find("compressed GPU level with no incoming"), std::string::npos)
            << nameOf(levels) << ": " << refusalOf(levels);
    }
}

TEST(KvCacheManagerV2TransitionTest, RulesMethodCellsAndTheirRefusals)
{
    std::vector<Lv> const four{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
    std::vector<Lv> const six{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo};
    // Every cell (the mechanism tests' matrix), with single pairs changed.
    auto const with = [&](Cells cells) { return everyCellBut(four, cells); };
    // Forbid one pair, let an algorithm take the pressure pair too.
    auto matrix = matrixOf(four, with({{0, 3, kForbid}, {0, 2, kByBoth}}));
    EXPECT_EQ(render(matrix), (Rows{". A:enc B:enc -", "R:dec . - P:copy", "R:dec - . -", "R:dec R:copy - ."}));
    EXPECT_EQ(matrix.pressureSuccessor(kHotLevel), CacheLevel{2});
    // Move the pressure successor (a row has one: the old one must be given another kind).
    matrix = matrixOf(four, with({{0, 2, kByAlgorithm}, {0, 3, kByPressure}}));
    EXPECT_EQ(matrix.pressureSuccessor(kHotLevel), CacheLevel{3});
    EXPECT_EQ(render(matrix)[0], ". A:enc A:enc P:enc");
    // Take the pressure kind away: the level ends its chain.
    matrix = matrixOf(four, with({{0, 2, kByAlgorithm}}));
    EXPECT_FALSE(matrix.pressureSuccessor(kHotLevel).has_value());
    EXPECT_EQ(render(matrix)[0], ". A:enc A:enc A:enc");
    // An algorithm may decode a LOW page (the rule "an algorithm cell never decodes" is gone), and a LOW level
    // that returns to gpu.lo needs no way back to level 0.
    matrix = matrixOf(four, with({{3, 0, kByAlgorithm}, {1, 0, kByAlgorithm}}));
    EXPECT_EQ(render(matrix)[3], "A:dec R:copy - .");
    EXPECT_EQ(render(matrix)[1], "A:dec . - P:copy");
    EXPECT_EQ(render(matrixOf(four, with({{3, 0, kForbid}})))[3], "- R:copy - .");
    // The views: return destinations in the order they are tried, chains.
    matrix = matrixOf(six, everyCell(six));
    EXPECT_EQ(matrix.returnTargets(CacheLevel{5}), (std::vector<CacheLevel>{CacheLevel{1}, kHotLevel}));
    EXPECT_EQ(matrix.returnTargets(CacheLevel{4}), (std::vector<CacheLevel>{kHotLevel}));
    EXPECT_TRUE(matrix.returnTargets(kHotLevel).empty());
    EXPECT_EQ(matrix.chainOf(kHotLevel), (std::vector<CacheLevel>{CacheLevel{2}, CacheLevel{4}}));
    EXPECT_EQ(matrix.chainOf(CacheLevel{1}), (std::vector<CacheLevel>{CacheLevel{3}, CacheLevel{5}}));
    EXPECT_TRUE(matrix.prefetchMay(CacheLevel{5}, CacheLevel{3}));  // disk.lo -> host.lo
    EXPECT_TRUE(matrix.prefetchMay(CacheLevel{5}, CacheLevel{1}));  // a return entry
    EXPECT_FALSE(matrix.prefetchMay(CacheLevel{3}, CacheLevel{5})); // pressure only
    EXPECT_FALSE(matrix.prefetchMay(CacheLevel{5}, CacheLevel{2})); // no conversion
    // In the matrix of first N / last N main's prefetch finds no cell from a LOW level into level 0: nothing
    // decodes a low page that nobody asked to decode.
    matrix = matrixOf(six, transferMethodCells(six));
    EXPECT_EQ(matrix.returnTargets(CacheLevel{5}), (std::vector<CacheLevel>{CacheLevel{1}}));
    EXPECT_FALSE(matrix.prefetchMay(CacheLevel{1}, kHotLevel));
    EXPECT_FALSE(matrix.prefetchMay(CacheLevel{3}, kHotLevel));
    EXPECT_TRUE(matrix.prefetchMay(CacheLevel{3}, CacheLevel{1}));
    EXPECT_TRUE(matrix.prefetchMay(CacheLevel{2}, kHotLevel));

    auto const refuse = [&](std::vector<Lv> const& levels, Cells cells, char const* why)
    { EXPECT_THROW(matrixOf(levels, everyCellBut(levels, cells)), std::invalid_argument) << why; };
    // Cross-format non-hot edge (gpu.lo -> host.hi) is legal and bound to a composable/custom edge handler.
    EXPECT_TRUE(matrixOf(four, everyCellBut(four, {{1, 2, kByAlgorithm}})).hasCrossFormatColdEdge());
    refuse(four, {{3, 1, kByPressure}}, "V3: eviction only moves pages deeper");
    refuse(four, {{3, 0, kForbid}, {3, 1, kForbid}}, "V4: host.lo could never be used again");
    refuse(six, {{5, 3, kOnReturn}}, "V4: host.lo is not read in place");
    refuse(four, {{0, 9, kByAlgorithm}}, "not a level");
    refuse(four, {{2, 2, kByAlgorithm}}, "not a pair");
    // V1: duplicate format in same hardware tier is refused.
    EXPECT_THROW(LevelTransitionMatrix({{.tier = CacheTier::GPU_MEM}, {.tier = CacheTier::HOST_MEM, .codecIndex = 0},
                     {.tier = CacheTier::HOST_MEM, .codecIndex = 0}}),
        std::invalid_argument);

    // V6, per life cycle: a chain must not end in a level where the life cycle has no slots.
    matrix = matrixOf(four, everyCell(four)); // chains: 0 -> host.hi; gpu.lo -> host.lo
    TypedVec<CacheLevel, std::vector<bool>> holds(CacheLevel{4}, std::vector<bool>{true, true});
    EXPECT_NO_THROW(matrix.validateLifeCycles(holds));
    holds[CacheLevel{1}][1] = false; // not in gpu.lo: nothing falls into gpu.lo by pressure
    holds[CacheLevel{3}][1] = false; // nor into host.lo
    EXPECT_NO_THROW(matrix.validateLifeCycles(holds));
    holds[CacheLevel{2}][1] = false; // no slots in host.hi, where its level-0 pages fall
    EXPECT_THROW(matrix.validateLifeCycles(holds), std::invalid_argument);
}

std::vector<BlockTransferResult> transfer(std::vector<KvCache*> const& caches,
    std::vector<std::vector<int>> const& blocks, CacheLevel dstLevel, bool evictDestination = true)
{
    std::vector<std::vector<BlockOrdinal>> ordinals(blocks.size());
    for (size_t request = 0; request < blocks.size(); ++request)
    {
        for (int block : blocks[request])
        {
            ordinals[request].emplace_back(block);
        }
    }
    return KvCache::transferBlocks(caches, ordinals, dstLevel, {}, evictDestination);
}

std::vector<int> movedInts(BlockTransferResult const& r)
{
    std::vector<int> out;
    for (auto const b : r.moved)
    {
        out.push_back(b.value());
    }
    return out;
}

void makeGpuLoSmall(KVCacheManagerConfig& config)
{
    std::get<GpuCacheTierConfig>(config.cacheTiers[1]).quota = 2UL << 20;
}

TEST(KvCacheManagerV2TransitionTest, MaxHistorySlotsAndCacheLevelConfigValidation)
{
    KVCacheManagerConfig cfg;
    cfg.tokensPerBlock = 32;
    cfg.cacheTiers = {GpuCacheTierConfig{16UL << 20}, HostCacheTierConfig{16UL << 20}};
    cfg.layers = {AttentionLayerConfig{LayerId{0}, {BufferConfig{DataRole{"key"}, 1024}}}};
    EXPECT_NO_THROW(cfg.validate());

    auto& hotGpu = std::get<GpuCacheTierConfig>(cfg.cacheTiers[0]);
    hotGpu.maxHistorySlots = 0;
    EXPECT_THROW(cfg.validate(), std::invalid_argument);
    hotGpu.maxHistorySlots = -4;
    EXPECT_THROW(cfg.validate(), std::invalid_argument);
    hotGpu.maxHistorySlots = 16;
    EXPECT_NO_THROW(cfg.validate());

    std::get<GpuCacheTierConfig>(cfg.cacheTiers[0]).evict = {1};
    std::get<HostCacheTierConfig>(cfg.cacheTiers[1]).codecIndex = -1;
    std::get<HostCacheTierConfig>(cfg.cacheTiers[1]).restore = {0};
    EXPECT_THROW(cfg.validate(), std::invalid_argument);
    std::get<HostCacheTierConfig>(cfg.cacheTiers[1]).codecIndex = std::nullopt;
    std::get<GpuCacheTierConfig>(cfg.cacheTiers[0]).evict = {1, 1};
    EXPECT_THROW(cfg.validate(), std::invalid_argument);
    std::get<GpuCacheTierConfig>(cfg.cacheTiers[0]).evict = {1};
    EXPECT_NO_THROW(cfg.validate());
}

uint64_t movedBy(StorageManager const& storage, CacheLevel src, CacheLevel dst, MoveCause cause)
{
    uint64_t pages = 0;
    for (LifeCycleId lifeCycle{0}; lifeCycle < storage.numLifeCycles(); ++lifeCycle)
    {
        pages += storage.movedPages(src, dst, lifeCycle, cause);
    }
    return pages;
}

} // namespace
