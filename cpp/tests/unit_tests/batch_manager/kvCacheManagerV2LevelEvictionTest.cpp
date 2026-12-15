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

// Multi-level eviction, fall-through, skipped layer groups, quota splits, and partial-page protection tests.

#include "kvCacheManagerV2LevelTestFixture.h"

namespace
{

using namespace kvcm2_level_test;

class SinglePrecisionTest : public ::testing::TestWithParam<std::tuple<int, bool>>
{
};

TEST_P(SinglePrecisionTest, ExplicitListEqualsNoList)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto const [shape, withCodec] = GetParam();
    // GPU + host, GPU + host + disk.
    std::vector<CacheTierConfig> const tiers = shape == 0
        ? std::vector<CacheTierConfig>{GpuCacheTierConfig{kLevelQuota}, HostCacheTierConfig{kLevelQuota}}
        : std::vector<CacheTierConfig>{GpuCacheTierConfig{kLevelQuota}, HostCacheTierConfig{kLevelQuota},
            DiskCacheTierConfig{kLevelQuota, "/tmp"}};

    struct Outcome
    {
        std::vector<size_t> slotBytes;
        std::vector<SlotCount> numSlots;
        std::vector<int> successors;
        std::vector<int> afterPressure0;
        std::vector<int> afterPressure1;
        std::vector<int> afterResume;
        Ops ops{};
        size_t encoded = 0;
        size_t decoded = 0;
        bool restoredBytesOk = false;
    };

    auto const run = [&](bool withList) -> Outcome
    {
        auto config = makeLevelTableConfig({Lv::kGpuHi}, false);
        config.cacheTiers = tiers;
        if (withList)
        {
            std::vector<Lv> lvs{Lv::kGpuHi};
            lvs.push_back(withCodec ? Lv::kHostLo : Lv::kHostHi);
            if (tiers.size() > 2)
            {
                lvs.push_back(withCodec ? Lv::kDiskLo : Lv::kDiskHi);
            }
            Cells routes;
            if (withCodec)
            {
                routes.push_back({0, 1, TransitionKind::kPressure});
                for (int level = 1; level < static_cast<int>(tiers.size()); ++level)
                {
                    routes.push_back({level, 0, TransitionKind::kReturn});
                }
            }
            applyLevels(config, lvs, routes);
        }
        std::unique_ptr<HalvingColdPageCodec> codec = withCodec ? std::make_unique<HalvingColdPageCodec>() : nullptr;
        auto* codecPtr = codec.get();
        // The fixture is reused for its helpers; its own manager is replaced.
        LevelTableFixture f({Lv::kGpuHi});
        f.manager = std::make_shared<KvCacheManager>(config, nullptr, std::move(codec));
        f.storage = &f.manager->storage();
        auto& storage = *f.storage;
        EXPECT_EQ(storage.hasVirtualLevels(), withList);
        Outcome out;
        for (CacheLevel level{0}; level < storage.numCacheLevels(); ++level)
        {
            EXPECT_EQ(storage.numPoolGroups(level), PoolGroupIndex{1});
            out.slotBytes.push_back(f.pageBytes(level));
            out.numSlots.push_back(f.totalSlots(level));
        }
        for (CacheLevel level{0}; level < storage.numCacheLevels(); ++level)
        {
            auto const next = storage.evictionSuccessor(level);
            out.successors.push_back(next.has_value() ? next->value() : -1);
        }
        Sequence sequence;
        f.write(sequence, 1, 3)->close();
        f.pressure(kHotLevel);
        out.afterPressure0 = f.levelsOf(sequence);
        if (tiers.size() > 2)
        {
            f.pressure(CacheLevel{1}); // with two levels this would drop the pages: level 1 is the last one
        }
        out.afterPressure1 = f.levelsOf(sequence);
        auto reader = f.read(sequence);
        out.afterResume = f.levelsOf(sequence);
        out.restoredBytesOk = true;
        for (int block = 0; block < 3; ++block)
        {
            auto* restored = f.page(sequence, block);
            auto const bytes = restored != nullptr ? f.pageBytesOf(*restored) : std::vector<uint8_t>{};
            out.restoredBytesOk = out.restoredBytesOk
                && (withCodec ? LevelTableFixture::holds(
                        bytes, sequence.pattern(block), kPageBytes / 2, HalvingColdPageCodec::kDecodedFill)
                              : LevelTableFixture::holds(bytes, sequence.pattern(block), kPageBytes, 0));
        }
        reader->close();
        out.ops = f.ops();
        out.encoded = codecPtr != nullptr ? codecPtr->encodedPages : 0;
        out.decoded = codecPtr != nullptr ? codecPtr->decodedPages : 0;
        return out;
    };
    Outcome const without = run(false);
    Outcome const with = run(true);
    EXPECT_EQ(without.slotBytes, with.slotBytes);
    EXPECT_EQ(without.numSlots, with.numSlots);
    EXPECT_EQ(without.successors, with.successors);
    EXPECT_EQ(without.afterPressure0, with.afterPressure0);
    EXPECT_EQ(without.afterPressure1, with.afterPressure1);
    EXPECT_EQ(without.afterResume, with.afterResume);
    // The conversion counters are virtual-level bookkeeping: none runs without a list.
    EXPECT_EQ(without.ops, (Ops{0, 0, 0}));
    EXPECT_EQ(without.encoded, with.encoded);
    EXPECT_EQ(without.decoded, with.decoded);
    EXPECT_TRUE(without.restoredBytesOk);
    EXPECT_TRUE(with.restoredBytesOk);
    // And it is what the manager did before there was a list: every successor the next level, pages one level
    // down per round of pressure, back at level 0 after the resume, through the one codec.
    for (size_t level = 0; level < tiers.size(); ++level)
    {
        EXPECT_EQ(without.successors[level], level + 1 < tiers.size() ? static_cast<int>(level) + 1 : -1);
    }
    EXPECT_EQ(without.afterPressure0, (std::vector<int>{1, 1, 1}));
    EXPECT_EQ(without.afterPressure1, tiers.size() > 2 ? (std::vector<int>{2, 2, 2}) : (std::vector<int>{1, 1, 1}));
    EXPECT_EQ(without.afterResume, (std::vector<int>{0, 0, 0}));
    EXPECT_EQ(without.encoded, withCodec ? 3U : 0U);
    EXPECT_EQ(without.decoded, withCodec ? 3U : 0U);
    uint64_t const rawCopies = tiers.size() > 2 ? 3 : 0;
    EXPECT_EQ(with.ops, (Ops{rawCopies, 3, 3}));
}

// (shape, with a codec).
INSTANTIATE_TEST_SUITE_P(Shapes, SinglePrecisionTest,
    ::testing::Values(
        std::make_tuple(0, false), std::make_tuple(0, true), std::make_tuple(1, false), std::make_tuple(1, true)));

TEST(KvCacheManagerV2LevelTableTest, SkippedLayerGroupHasNoSlotsAndItsPagesPassTheLevelBy)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto const makeManager = [](std::vector<std::vector<int>> skipped)
    {
        KVCacheManagerConfig config;
        config.tokensPerBlock = 4;
        config.cacheTiers.emplace_back(GpuCacheTierConfig{16UL << 20});
        config.cacheTiers.emplace_back(GpuCacheTierConfig{8UL << 20});
        config.cacheTiers.emplace_back(HostCacheTierConfig{32UL << 20});
        if (!skipped.empty() && skipped.size() != 3)
        {
            throw std::invalid_argument("skipped layer groups: one list per cache tier");
        }
        applyLevels(
            config, {Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo}, everyCell({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo}), skipped);
        for (int layerId = 0; layerId < 2; ++layerId)
        {
            // Layer 0: full attention, 1 MiB pages. Layer 1: a sliding window, 2 MiB pages. Two life cycles, and
            // because of the sizes two pool groups at every level.
            AttentionLayerConfig layer;
            layer.layerId = layerId;
            if (layerId == 1)
            {
                layer.slidingWindowSize = 8;
            }
            layer.buffers.push_back(BufferConfig{"key", kPageBytes << layerId, std::nullopt});
            config.layers.emplace_back(std::move(layer));
        }
        return std::make_shared<KvCacheManager>(config, nullptr, std::make_unique<HalvingColdPageCodec>());
    };
    LifeCycleId const kept{0};
    LifeCycleId const skippedGroup{1};
    CacheLevel const gpuLo{1};
    CacheLevel const hostLo{2};
    auto plain = makeManager({});
    auto manager = makeManager({{}, {skippedGroup.value()}, {}});
    auto& storage = manager->storage();
    auto const slots = [](StorageManager const& s, CacheLevel level, LifeCycleId lifeCycle)
    { return s.getStatistics(level, s.getPoolGroupIndex(level, lifeCycle)).total; };
    ASSERT_NE(storage.getPoolGroupIndex(gpuLo, kept), storage.getPoolGroupIndex(gpuLo, skippedGroup));
    EXPECT_TRUE(storage.holdsLayerGroup(kHotLevel, skippedGroup));
    EXPECT_FALSE(storage.holdsLayerGroup(gpuLo, skippedGroup));
    EXPECT_TRUE(storage.holdsLayerGroup(gpuLo, kept));
    EXPECT_TRUE(storage.holdsLayerGroup(hostLo, skippedGroup));
    EXPECT_TRUE(plain->storage().holdsLayerGroup(gpuLo, skippedGroup));
    // No slots at the low GPU level for the skipped group; the kept group has the whole level (8 MiB of 512 KiB
    // pages), more than without the option; levels 0 and 2 are sized exactly as without it.
    EXPECT_GT(slots(plain->storage(), gpuLo, skippedGroup), 0);
    EXPECT_EQ(slots(storage, gpuLo, skippedGroup), 0);
    EXPECT_EQ(slots(storage, gpuLo, kept), 16);
    EXPECT_GT(slots(storage, gpuLo, kept), slots(plain->storage(), gpuLo, kept));
    for (CacheLevel level : {kHotLevel, hostLo})
    {
        for (LifeCycleId lifeCycle : {kept, skippedGroup})
        {
            EXPECT_EQ(slots(storage, level, lifeCycle), slots(plain->storage(), level, lifeCycle))
                << level.value() << " " << lifeCycle.value();
        }
    }
    EXPECT_FLOAT_EQ(storage.getUtilization(gpuLo)[storage.getPoolGroupIndex(gpuLo, skippedGroup)], 0.F);

    // Two pages of each group at level 0, then level 0 is asked for all of its slots.
    TypedVec<LifeCycleId, SlotCount> twoEach(LifeCycleId{2}, 2);
    auto hotSlots = storage.newGpuSlots(twoEach);
    std::vector<SharedPtr<CommittedPage>> pages;
    for (LifeCycleId lifeCycle : {kept, skippedGroup})
    {
        for (int i = 0; i < 2; ++i)
        {
            pages.push_back(makeCommittedPage(*manager, storage, kHotLevel, hotSlots[lifeCycle][static_cast<size_t>(i)],
                lifeCycle, /*tokenBase=*/100 * i));
        }
    }
    auto const pressure = [&](CacheLevel level)
    {
        TypedVec<PoolGroupIndex, SlotCount> goals(storage.numPoolGroups(level), SlotCount{0});
        for (PoolGroupIndex pgIdx{0}; pgIdx < goals.size(); ++pgIdx)
        {
            goals[pgIdx] = storage.getStatistics(level, pgIdx).total;
        }
        storage.prepareFreeSlots(level, goals);
    };
    pressure(kHotLevel);
    EXPECT_EQ(pages[0]->cacheLevel, gpuLo);
    EXPECT_EQ(pages[1]->cacheLevel, gpuLo);
    EXPECT_EQ(pages[2]->cacheLevel, hostLo) << "straight to the host: no hop through the low GPU level";
    EXPECT_EQ(pages[3]->cacheLevel, hostLo);
    // gpu.hi -> host.lo is not a pressure entry of the matrix: the two pages passed a level of their chain.
    EXPECT_EQ(storage.movedPages(kHotLevel, hostLo, skippedGroup, MoveCause::kFallThrough), 2U);
    EXPECT_EQ(storage.movedPages(kHotLevel, hostLo, skippedGroup, MoveCause::kPressure), 0U);
    EXPECT_EQ(storage.movedPages(kHotLevel, gpuLo, kept, MoveCause::kPressure), 2U);
    EXPECT_EQ(testOpPages(storage, LevelConversion::kEncode), 4U);
    EXPECT_EQ(testOpPages(storage, LevelConversion::kRawCopy), 0U);
    EXPECT_EQ(testOpPages(storage, LevelConversion::kRawCopy, skippedGroup), 0U);
    // The kept group goes on to the host from the low GPU level by a plain copy.
    pressure(gpuLo);
    EXPECT_EQ(pages[0]->cacheLevel, hostLo);
    EXPECT_EQ(pages[1]->cacheLevel, hostLo);
    EXPECT_EQ(testOpPages(storage, LevelConversion::kRawCopy, kept), 2U);
    EXPECT_EQ(testOpPages(storage, LevelConversion::kEncode), 4U);

    // Resizing keeps the skipped group empty at the low GPU level, and the host level keeps its own split: the
    // level that skips a group is left out of the target ratio the LOW levels share.
    ASSERT_TRUE(manager->resize(gpuLo, 16UL << 20));
    EXPECT_EQ(slots(storage, gpuLo, skippedGroup), 0);
    EXPECT_EQ(slots(storage, gpuLo, kept), 32);
    auto const keptOnHost = slots(storage, hostLo, kept);
    auto const skippedOnHost = slots(storage, hostLo, skippedGroup);
    ASSERT_TRUE(manager->resize(hostLo, 64UL << 20));
    EXPECT_EQ(slots(storage, hostLo, kept), 2 * keptOnHost);
    EXPECT_EQ(slots(storage, hostLo, skippedGroup), 2 * skippedOnHost);
    EXPECT_NO_THROW(manager->adjust());
    pages.clear();

    // Refused: a list for level 0, an unknown layer group, a level left with nothing.
    EXPECT_THROW(makeManager({{0}, {}, {}}), std::invalid_argument);
    EXPECT_THROW(makeManager({{}, {1}}), std::invalid_argument);
    EXPECT_THROW(makeManager({{}, {2}, {}}), std::invalid_argument);
    EXPECT_THROW(makeManager({{}, {0, 1}, {}}), std::invalid_argument);
}

using Rows = std::vector<std::string>;

//! One string per source level: "." for the level itself, "-" for a forbidden cell, else "<kind>:<conversion>"
//! with P pressure, A algorithm, B both, R return, T pressure for a page that names the level as its target.
Rows render(LevelTransitionMatrix const& matrix)
{
    static constexpr char const* kOps[] = {"copy", "enc", "dec", "xcd"};
    Rows rows;
    for (CacheLevel src{0}; src < matrix.numLevels(); ++src)
    {
        auto const succ = matrix.pressureSuccessor(src);
        std::string row;
        for (CacheLevel dst{0}; dst < matrix.numLevels(); ++dst)
        {
            auto const entry = matrix.at(src, dst);
            row += dst == kHotLevel ? "" : " ";
            if (src == dst)
            {
                row += ".";
            }
            else if (!entry.isAllowed())
            {
                row += "-";
            }
            else
            {
                char kind = '-';
                if (entry.allowRestore)
                {
                    kind = 'R';
                }
                else if (entry.allowEvict && entry.allowTransfer)
                {
                    kind = 'B';
                }
                else if (entry.allowEvict)
                {
                    kind = (succ.has_value() && *succ == dst) ? 'P' : 'T';
                }
                else if (entry.allowTransfer)
                {
                    kind = 'A';
                }
                auto const op
                    = testConversionBetween(src == kHotLevel, matrix.format(src), dst == kHotLevel, matrix.format(dst));
                row += std::string(1, kind) + ":" + kOps[static_cast<int>(op)];
            }
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

LevelTransitionMatrix matrixOf(
    std::vector<Lv> const& levels, Cells const& cells = {}, bool withPrecisions = true, CacheFormat label = kHigh)
{
    std::vector<CacheFormat> labels(levels.size(), label);
    if (withPrecisions)
    {
        return LevelTransitionMatrix(buildTierSpecs(levels, cells), labels);
    }
    std::vector<TierLevelSpec> plain;
    for (Lv level : levels)
    {
        plain.push_back(TierLevelSpec{.tier = tierOf(level)});
    }
    return LevelTransitionMatrix(plain, labels);
}

constexpr auto kForbid = TransitionKind::kForbidden;
constexpr auto kByPressure = TransitionKind::kPressure;
constexpr auto kByAlgorithm = TransitionKind::kAlgorithm;
constexpr auto kByBoth = TransitionKind::kBoth;
constexpr auto kOnReturn = TransitionKind::kReturn;

//! The sentence a refused matrix fails with ("" when it is accepted).
std::string refusalOf(std::vector<Lv> const& levels, Cells const& cells = {})
{
    try
    {
        matrixOf(levels, cells);
    }
    catch (std::invalid_argument const& error)
    {
        return error.what();
    }
    return "";
}

TEST(KvCacheManagerV2LevelTableTest, ALayerGroupWithoutSlotsAtTheSuccessorTakesThePagePressureDestination)
{
    // Cold page without re-quantization with a high-precision host level (gpu.hi, gpu.lo, host.hi, host.lo):
    // memory pressure quantizes the full-attention group into gpu.lo, where it is read. The sliding-window group is
    // not read there and has no slots at gpu.lo nor at host.lo: it takes the cell gpu.hi -> host.hi that a page
    // otherwise takes only with a mark, leaves the GPU as it is (lossless pack) and is never encoded.
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    std::vector<Lv> const levels{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
    LifeCycleId const kept{0};
    LifeCycleId const window{1};
    auto const makeManager = [&](std::vector<std::vector<int>> skipped)
    {
        KVCacheManagerConfig config;
        config.tokensPerBlock = 4;
        config.cacheTiers.emplace_back(GpuCacheTierConfig{16UL << 20});
        config.cacheTiers.emplace_back(GpuCacheTierConfig{8UL << 20});
        config.cacheTiers.emplace_back(HostCacheTierConfig{32UL << 20});
        config.cacheTiers.emplace_back(HostCacheTierConfig{32UL << 20});
        Cells cells = noRequantColdPageCells(levels);
        cells.push_back({0, indexOf(levels, Lv::kHostHi), TransitionKind::kPagePressure});
        applyLevels(config, levels, cells, skipped);
        for (int layerId = 0; layerId < 2; ++layerId)
        {
            AttentionLayerConfig layer;
            layer.layerId = layerId;
            if (layerId == 1)
            {
                layer.slidingWindowSize = 8;
            }
            layer.buffers.push_back(BufferConfig{"key", kPageBytes << layerId, std::nullopt});
            config.layers.emplace_back(std::move(layer));
        }
        return std::make_shared<KvCacheManager>(config, nullptr, std::make_unique<HalvingColdPageCodec>());
    };
    CacheLevel const gpuLo{1};
    CacheLevel const hostHi{2};
    CacheLevel const hostLo{3};
    auto manager = makeManager({{}, {window.value()}, {kept.value()}, {window.value()}});
    auto& storage = manager->storage();
    EXPECT_EQ(
        render(storage.transitionMatrix()), (Rows{". P:enc T:enc -", "- . - P:copy", "R:dec - . -", "- R:copy - ."}));
    EXPECT_EQ(storage.evictionSuccessor(kHotLevel), gpuLo);
    EXPECT_EQ(storage.pressureTarget(kHotLevel, kept), gpuLo);
    EXPECT_EQ(storage.pressureTarget(kHotLevel, window), hostHi) << "its layer group's own pressure target";
    EXPECT_EQ(storage.pressureTarget(gpuLo, kept), hostLo);
    EXPECT_FALSE(storage.pressureTarget(hostHi, window).has_value()) << "host.hi ends its chain";

    TypedVec<LifeCycleId, SlotCount> twoEach(LifeCycleId{2}, 2);
    auto hotSlots = storage.newGpuSlots(twoEach);
    std::vector<SharedPtr<CommittedPage>> pages;
    for (LifeCycleId lifeCycle : {kept, window})
    {
        for (int i = 0; i < 2; ++i)
        {
            pages.push_back(makeCommittedPage(*manager, storage, kHotLevel, hotSlots[lifeCycle][static_cast<size_t>(i)],
                lifeCycle, /*tokenBase=*/100 * i));
        }
    }
    auto const pressure = [&](CacheLevel level)
    {
        TypedVec<PoolGroupIndex, SlotCount> goals(storage.numPoolGroups(level), SlotCount{0});
        for (PoolGroupIndex pgIdx{0}; pgIdx < goals.size(); ++pgIdx)
        {
            goals[pgIdx] = storage.getStatistics(level, pgIdx).total;
        }
        storage.prepareFreeSlots(level, goals);
    };
    pressure(kHotLevel);
    EXPECT_EQ(pages[0]->cacheLevel, gpuLo);
    EXPECT_EQ(pages[1]->cacheLevel, gpuLo);
    EXPECT_EQ(pages[2]->cacheLevel, hostHi) << "unquantized, past gpu.lo, without a mark";
    EXPECT_EQ(pages[3]->cacheLevel, hostHi);
    EXPECT_EQ(storage.movedPages(kHotLevel, hostHi, window, MoveCause::kPressure), 2U);
    EXPECT_EQ(storage.movedPages(kHotLevel, hostLo, window, MoveCause::kFallThrough), 0U);
    EXPECT_EQ(testOpPages(storage, LevelConversion::kEncode, window), 2U);
    EXPECT_EQ(testOpPages(storage, LevelConversion::kEncode, kept), 2U);
    pressure(gpuLo);
    EXPECT_EQ(pages[0]->cacheLevel, hostLo);
    EXPECT_EQ(pages[1]->cacheLevel, hostLo);
    EXPECT_EQ(pages[2]->cacheLevel, hostHi);
    EXPECT_EQ(testOpPages(storage, LevelConversion::kRawCopy, kept), 2U);
    pages.clear();

    // A layer group that no level of its route holds is refused (V6): skipped at gpu.lo, host.hi and host.lo.
    EXPECT_THROW(makeManager({{}, {window.value()}, {window.value()}, {window.value()}}), std::invalid_argument);
    // Held at host.lo too: the page-pressure destination still comes first; nothing changes for the read group.
    auto both = makeManager({{}, {window.value()}, {}, {}});
    EXPECT_EQ(both->storage().pressureTarget(kHotLevel, window), hostHi);
    EXPECT_EQ(both->storage().pressureTarget(kHotLevel, kept), gpuLo);
}

// The base default of a level list (B1 to B4: today's engine for the built levels, never a precision change), and
// what a manager without a precision list does (main's tiers, unchanged).

TEST(KvCacheManagerV2TransitionTest, LockedFullGpuLoFallsThroughDirectlyToHost)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Cold-page chain: gpu.hi (0) -> gpu.lo (1) -> host.lo (2). When every gpu.lo slot is locked by active
    // readers, memory pressure on gpu.hi bypasses gpu.lo and encodes directly to host.lo (MoveCause::kFallThrough)
    // in one codec pass without disturbing active gpu.lo readers.
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo}, std::nullopt, makeGpuLoSmall);
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    int const lowSlots = static_cast<int>(f.totalSlots(gpuLo));
    ASSERT_GE(lowSlots, 3);

    // Fill every slot of gpu.lo with locked pages held by an active reader.
    Sequence holdSeq;
    auto holder = f.write(holdSeq, 10, lowSlots);
    std::vector<int> lowBlockIndices(lowSlots);
    for (int i = 0; i < lowSlots; ++i)
    {
        lowBlockIndices[i] = i;
    }
    ASSERT_EQ(movedInts(transfer({holder.get()}, {lowBlockIndices}, gpuLo).front()), lowBlockIndices);
    ASSERT_EQ(f.freeSlots(gpuLo), 0);
    auto const holderSlotsBefore = holder->getLevelPageIndices(gpuLo, lifeCycle);

    // Commit a separate sequence at gpu.hi and release it so its pages are evictable.
    Sequence victimSeq;
    f.write(victimSeq, 20, 4)->close();

    uint64_t const encBefore = testOpPages(*f.storage, LevelConversion::kEncode);
    uint64_t const rawBefore = testOpPages(*f.storage, LevelConversion::kRawCopy);
    uint64_t const ftBefore = f.storage->movedPages(kHotLevel, hostLo, lifeCycle, MoveCause::kFallThrough);
    uint64_t const prBefore = f.storage->movedPages(kHotLevel, hostLo, lifeCycle, MoveCause::kPressure);

    // Pressure on gpu.hi while gpu.lo is 100% locked must encode directly 0 -> 2 as kFallThrough.
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(victimSeq), (std::vector<int>(4, hostLo.value())));
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostLo, lifeCycle, MoveCause::kFallThrough) - ftBefore, 4U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostLo, lifeCycle, MoveCause::kPressure) - prBefore, 0U);
    EXPECT_EQ(testOpPages(*f.storage, LevelConversion::kEncode) - encBefore, 4U);
    EXPECT_EQ(testOpPages(*f.storage, LevelConversion::kRawCopy) - rawBefore, 0U);
    // Active gpu.lo reader keeps its exact slots undisturbed.
    EXPECT_EQ(holder->getLevelPageIndices(gpuLo, lifeCycle), holderSlotsBefore);

    holder->close();
}

TEST(KvCacheManagerV2MethodTest, ColdPageWithoutRequantizationNeverDecodes)
{
    // SCOPE item 25 (the owner): what was quantized never returns to gpu.hi; it is read in gpu.lo, falls to the
    // LOW levels below by plain copies and comes back only as far as gpu.lo, by plain copies. The page a request
    // still writes is not a page memory pressure quantizes: it waits in gpu.hi while its request is suspended.
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    std::vector<Lv> const levels{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo};
    LevelTableFixture f(levels, noRequantColdPageCells(levels));
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    EXPECT_EQ(render(f.storage->transitionMatrix()), (Rows{". P:enc -", "- . P:copy", "- R:copy ."}));
    EXPECT_TRUE(f.storage->transitionMatrix().returnTargets(gpuLo).empty());
    EXPECT_EQ(f.storage->transitionMatrix().returnTargets(hostLo), std::vector<CacheLevel>{gpuLo});
    int const tokensPerBlock = f.manager->tokensPerBlock();
    Sequence sequence;
    auto writer = f.write(sequence, 1, 4);
    // A fifth block the request still writes: uncommitted, with a byte pattern of its own.
    ASSERT_TRUE(writer->resize(5 * tokensPerBlock));
    int const writtenSlot = writer->getBasePageIndices(lifeCycle)[4];
    {
        auto const hotGroup = f.storage->getPoolGroupIndex(kHotLevel, lifeCycle);
        auto const address
            = std::get<MemAddress>(f.storage->slotAddress(kHotLevel, hotGroup, SlotId{writtenSlot}, PoolIndex{0}));
        ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), 0x77, kPageBytes, f.stream), cudaSuccess);
    }
    // The algorithm has no cell here: lowering precision is memory pressure's in this method.
    auto const disallowed = transfer({writer.get()}, {{0, 1}}, gpuLo).front();
    EXPECT_TRUE(disallowed.moved.empty());
    EXPECT_FALSE(disallowed.retry);
    writer->suspend();
    // Pressure: the four full committed pages of the suspended request go gpu.hi -> gpu.lo (quantized once). The
    // block it still writes stays in gpu.hi: nothing could bring it back from a LOW level. So level 0 cannot give
    // up ALL its slots (the shortage a level that ends its chain has for a held page), and can give up the rest.
    EXPECT_THROW(f.pressure(kHotLevel), OutOfPagesError);
    {
        TypedVec<PoolGroupIndex, SlotCount> goals(f.storage->numPoolGroups(kHotLevel), SlotCount{0});
        goals[f.storage->getPoolGroupIndex(kHotLevel, lifeCycle)] = f.totalSlots(kHotLevel) - 1;
        f.storage->prepareFreeSlots(kHotLevel, goals);
    }
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(4, gpuLo.value()));
    EXPECT_EQ(f.storage->movedPages(kHotLevel, gpuLo, lifeCycle, MoveCause::kPressure), 4U);
    EXPECT_EQ(f.codec->encodedPages, 4U);
    {
        auto const info = writer->pageInfo(lifeCycle);
        ASSERT_EQ(info.size(), 5U);
        EXPECT_EQ(info[4].level, 0) << "the block still written was not quantized";
        EXPECT_FALSE(info[4].committed);
        EXPECT_FALSE(info[4].queued) << "and memory pressure cannot choose it";
    }
    f.pressure(gpuLo);
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(4, hostLo.value()));
    EXPECT_EQ(f.storage->movedPages(gpuLo, hostLo, lifeCycle, MoveCause::kPressure), 4U);
    EXPECT_EQ(f.codec->encodedPages, 4U) << "no second quantization on the way to the host";
    // The resume: the four committed blocks come back to gpu.lo by a plain copy and are read there; the block the
    // request still writes is where it was, byte for byte. No decode, no page in gpu.hi that was low.
    ASSERT_TRUE(writer->resume(f.cuStream()));
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(4, gpuLo.value()));
    EXPECT_EQ(f.storage->movedPages(hostLo, gpuLo, lifeCycle, MoveCause::kReturn), 4U);
    EXPECT_EQ(f.storage->movedPages(hostLo, kHotLevel, lifeCycle, MoveCause::kReturn), 0U);
    EXPECT_EQ(f.storage->movedPages(gpuLo, kHotLevel, lifeCycle, MoveCause::kReturn), 0U);
    EXPECT_EQ(f.codec->decodedPages, 0U);
    EXPECT_EQ(testDeviceLevelMoves(*f.storage).promotedPages, 0U);
    auto const info = writer->pageInfo(lifeCycle);
    ASSERT_EQ(info.size(), 5U);
    EXPECT_EQ(info[4].level, 0);
    EXPECT_FALSE(info[4].committed);
    EXPECT_EQ(info[0].level, gpuLo.value());
    EXPECT_EQ(writer->getBasePageIndices(lifeCycle)[0], kBadPageIndex.value());
    ASSERT_EQ(writer->getBasePageIndices(lifeCycle)[4], writtenSlot);
    // What the request wrote before it was suspended is there, untouched (never converted).
    EXPECT_TRUE(LevelTableFixture::holds(f.slotBytes(kHotLevel, SlotId{writtenSlot}), 0x77, kPageBytes, 0x77));
    for (int block = 0; block < 4; ++block)
    {
        EXPECT_TRUE(f.storedPageIsIntact(sequence, block)) << block;
    }
    writer->close();
    // A new request reuses the prompt: plain copies into gpu.lo at most, never a decode; and pressure on gpu.lo and
    // back again quantizes nothing a second time.
    f.pressure(gpuLo);
    auto reader = f.read(sequence);
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(4, gpuLo.value()));
    EXPECT_EQ(f.codec->decodedPages, 0U);
    EXPECT_EQ(f.codec->encodedPages, 4U);
    EXPECT_EQ(testDeviceLevelMoves(*f.storage).promotedPages, 0U);
    EXPECT_EQ(movedBy(*f.storage, kHotLevel, gpuLo, MoveCause::kAlgorithm), 0U);
    reader->close();
}

TEST(KvCacheManagerV2LevelTableTest, NonReadInPlaceLayerGroupPreservesCompressibleHotBudget)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Hybrid model (e.g. Gemma-4 SWA+Full or Kimi Mamba+Attn): layer group 0 (large non-read-in-place SWA/SSM)
    // exceeds the initial hotQuota, while layer group 1 (full-attention read in gpu.lo) shares the GPU budget.
    // StorageManager must reserve group 0 in gpu.hi AND split only the remaining compressible budget between
    // gpu.hi and gpu.lo without starving group 1 down to its structural floor.
    constexpr size_t kLargeBytes = 16ULL << 20;
    constexpr size_t kSmallBytes = 1ULL << 20;
    Cells const routes{
        {0, 1, TransitionKind::kBoth},
        {0, 2, TransitionKind::kPagePressure},
        {1, 3, TransitionKind::kPressure},
        {2, 0, TransitionKind::kReturn},
        {3, 1, TransitionKind::kReturn},
    };
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo}, routes,
        [](KVCacheManagerConfig& config)
        {
            config.tokensPerBlock = 32;
            config.layers = {
                AttentionLayerConfig{LayerId{0}, {BufferConfig{DataRole{"key"}, kLargeBytes}}, 64, 0},
                AttentionLayerConfig{LayerId{1}, {BufferConfig{DataRole{"key"}, kSmallBytes}}, std::nullopt, 0},
            };
            std::get<GpuCacheTierConfig>(config.cacheTiers[0]).quota = 16ULL << 20;
            std::get<GpuCacheTierConfig>(config.cacheTiers[1]).quota = 48ULL << 20;
            std::get<HostCacheTierConfig>(config.cacheTiers[2]).quota = 128ULL << 20;
            std::get<HostCacheTierConfig>(config.cacheTiers[3]).quota = 128ULL << 20;
            std::get<GpuCacheTierConfig>(config.cacheTiers[1]).skipGroups = {0};
            std::get<HostCacheTierConfig>(config.cacheTiers[2]).skipGroups = {1};
            std::get<HostCacheTierConfig>(config.cacheTiers[3]).skipGroups = {0};
        });
    auto const hotPg0 = f.storage->getPoolGroupIndex(CacheLevel{0}, LifeCycleId{0});
    auto const hotPg1 = f.storage->getPoolGroupIndex(CacheLevel{0}, LifeCycleId{1});
    auto const loPg1 = f.storage->getPoolGroupIndex(CacheLevel{1}, LifeCycleId{1});
    EXPECT_GT(f.storage->getStatistics(CacheLevel{0}, hotPg0).total, 1);
    EXPECT_GT(f.storage->getStatistics(CacheLevel{0}, hotPg1).total, 2) << "compressible group 1 was starved in gpu.hi";
    EXPECT_GT(f.storage->getStatistics(CacheLevel{1}, loPg1).total, 2)
        << "compressible group 1 got no usable gpu.lo pool";
}

TEST(KvCacheManagerV2LevelTableTest, PartialPageAutoRoutesToHostHiAndNeverQuantizesToGpuLo)
{
    // Case A: gpu.hi -> [gpu.lo, host.hi] where gpu.lo has no restore -> 0.
    // Partial committed pages must automatically reroute to host.hi without any manual pressure_target mark.
    {
        auto cfg = makeTieredConfig(4,
            {
                GpuCacheTierConfig{.quota = 4 * kPageBytes, .evict = {1, 2}},
                GpuCacheTierConfig{.quota = 8 * (kPageBytes / 2), .codecIndex = 0},
                HostCacheTierConfig{.quota = 8 * kPageBytes, .restore = {0}},
            },
            kPageBytes);
        cfg.enablePartialMatch = true;
        cfg.maxUtilForResume = 1.0F;
        auto manager = std::make_shared<KvCacheManager>(cfg, nullptr, std::make_unique<HalvingColdPageCodec>(2));
        cudaStream_t stream{};
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

        // 2 full blocks (8 tokens) + 1 partial tail block (2 tokens).
        std::vector<TokenIdExt> const prompt{10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
        auto first = manager->createKvCache({}, {}, RequestIdType{1}, {}, std::nullopt);
        ASSERT_TRUE(first->resume(reinterpret_cast<CUstream>(stream)));
        ASSERT_TRUE(first->resize(static_cast<int>(prompt.size()), static_cast<int>(prompt.size())));
        first->commit(prompt);
        first->stopCommitting();
        first->close();

        // Fill all 4 level-0 slots to evict every committed page out of level 0.
        auto filler = manager->createKvCache({}, {}, RequestIdType{2}, {}, std::nullopt);
        ASSERT_TRUE(filler->resume(reinterpret_cast<CUstream>(stream)));
        ASSERT_TRUE(filler->resize(16, 16));
        filler->close();

        auto probe = manager->createKvCache({}, prompt, RequestIdType{3}, {}, std::nullopt);
        auto const info = probe->pageInfo(LayerGroupId{0});
        ASSERT_EQ(info.size(), 3U);
        EXPECT_EQ(info[0].level, 1); // full block -> gpu.lo
        EXPECT_EQ(info[1].level, 1); // full block -> gpu.lo
        EXPECT_EQ(info[2].level, 2); // partial block -> automatically rerouted to host.hi!
        EXPECT_FALSE(info[2].full);
        EXPECT_EQ(info[2].restoreLevel, 0);
        ASSERT_TRUE(probe->resume(reinterpret_cast<CUstream>(stream)));
        auto const resumed = probe->pageInfo(LayerGroupId{0});
        EXPECT_EQ(resumed[0].level, 1);
        EXPECT_EQ(resumed[1].level, 1);
        EXPECT_EQ(resumed[2].level, 0); // partial block copied to level 0
        probe->close();
        manager->shutdown();
        cudaStreamDestroy(stream);
    }

    // Case B: gpu.hi -> [gpu.lo] only (no restore -> 0). Partial committed pages must NEVER enter gpu.lo:
    // HELD stays resident at level 0; DROPPABLE drops cleanly rather than encoding into gpu.lo.
    {
        auto cfg = makeTieredConfig(4,
            {
                GpuCacheTierConfig{.quota = 4 * kPageBytes, .evict = {1}},
                GpuCacheTierConfig{.quota = 8 * (kPageBytes / 2), .codecIndex = 0},
            },
            kPageBytes);
        cfg.enablePartialMatch = true;
        cfg.maxUtilForResume = 1.0F;
        auto manager = std::make_shared<KvCacheManager>(cfg, nullptr, std::make_unique<HalvingColdPageCodec>(2));
        cudaStream_t stream{};
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

        std::vector<TokenIdExt> const prompt{20, 21, 22, 23, 24, 25, 26, 27, 28, 29};
        auto first = manager->createKvCache({}, {}, RequestIdType{1}, {}, std::nullopt);
        ASSERT_TRUE(first->resume(reinterpret_cast<CUstream>(stream)));
        ASSERT_TRUE(first->resize(static_cast<int>(prompt.size()), static_cast<int>(prompt.size())));
        first->commit(prompt);
        first->stopCommitting();
        first->suspend(); // HELD

        auto filler = manager->createKvCache({}, {}, RequestIdType{2}, {}, std::nullopt);
        ASSERT_TRUE(filler->resume(reinterpret_cast<CUstream>(stream)));
        ASSERT_TRUE(filler->resize(12, 12)); // evicts 2 full blocks to gpu.lo; held partial stays at level 0
        auto const heldInfo = first->pageInfo(LayerGroupId{0});
        ASSERT_EQ(heldInfo.size(), 3U);
        EXPECT_EQ(heldInfo[0].level, 1);
        EXPECT_EQ(heldInfo[1].level, 1);
        EXPECT_EQ(heldInfo[2].level, 0);
        filler->close();

        first->close(); // now DROPPABLE
        auto filler2 = manager->createKvCache({}, {}, RequestIdType{3}, {}, std::nullopt);
        ASSERT_TRUE(filler2->resume(reinterpret_cast<CUstream>(stream)));
        ASSERT_TRUE(filler2->resize(16, 16)); // drops partial page cleanly instead of encoding to gpu.lo
        filler2->close();

        auto probe = manager->createKvCache({}, prompt, RequestIdType{4}, {}, std::nullopt);
        EXPECT_EQ(probe->numCommittedTokens(), 8); // 2 full blocks survive in gpu.lo; dropped partial recomputes
        probe->close();
        manager->shutdown();
        cudaStreamDestroy(stream);
    }
}

TEST(KvCacheManagerV2LevelTableTest, PartialSnapshotUnderFullHotPoolNeverEncodesToUnrecoverableGpuLo)
{
    // P0 regression: when level 0 is full during partial snapshot creation (_copyPageToTreeBlock), the partial
    // snapshot must land in recoverable host.hi (or skip if none exists) and NEVER encode into unrecoverable gpu.lo.
    auto cfg = makeTieredConfig(4,
        {
            GpuCacheTierConfig{.quota = 3 * kPageBytes, .evict = {1, 2}},
            GpuCacheTierConfig{.quota = 8 * (kPageBytes / 2), .codecIndex = 0},
            HostCacheTierConfig{.quota = 8 * kPageBytes, .restore = {0}},
        },
        kPageBytes);
    cfg.enablePartialMatch = true;
    cfg.maxUtilForResume = 1.0F;
    auto manager = std::make_shared<KvCacheManager>(cfg, nullptr, std::make_unique<HalvingColdPageCodec>(2));
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    // Occupy all 3 level-0 slots with a request whose prompt ends on a partial tail block (10 tokens = 2 full + 2).
    std::vector<TokenIdExt> const prompt{30, 31, 32, 33, 34, 35, 36, 37, 38, 39};
    auto req = manager->createKvCache({}, {}, RequestIdType{1}, {}, std::nullopt);
    ASSERT_TRUE(req->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(req->resize(12, 10)); // 3 slots locked at level 0 -> level 0 is completely full
    req->commit(prompt);
    // Request remains active with full level 0; any partial snapshot written to the radix tree must NOT land in gpu.lo.
    auto probe = manager->createKvCache({}, prompt, RequestIdType{2}, {}, std::nullopt);
    auto const info = probe->pageInfo(LayerGroupId{0});
    for (auto const& pi : info)
    {
        if (!pi.full && pi.level >= 0)
        {
            EXPECT_NE(pi.level, 1) << "Partial snapshot must never be encoded into unrecoverable gpu.lo";
        }
    }
    probe->close();
    req->close();
    manager->shutdown();
    cudaStreamDestroy(stream);
}

} // namespace
