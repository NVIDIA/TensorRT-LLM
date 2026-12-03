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

// Level table: precision per cache level (kv_cache_manager_v2/levelTable.h and its use in the storage manager).
//
//   Rules*        the pure functions: conversion of a (destination, source) pair, valid level lists, where evicted
//                 pages fall (generated rule for both preferences, user routes), live successors.
//   everything else runs a real manager on a GPU: slot sizes per level, the conversion each migration ran, the path
//                 a page takes under pressure and on resume, the statistics, and that a precision list which only
//                 spells out what the manager does without one changes nothing.

#include "kvCacheManagerV2TestUtils.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/blockRadixTree.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/levelTable.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storageManager.h"
#include "tensorrt_llm/common/tllmException.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeTieredConfig;

constexpr CachePrecision kHigh = CachePrecision::HIGH;
constexpr CachePrecision kLow = CachePrecision::LOW;

// The six levels of the design. A level list is any subset in this order that starts with kGpuHi.
enum class Lv : int
{
    kGpuHi = 0,
    kGpuLo = 1,
    kHostHi = 2,
    kHostLo = 3,
    kDiskHi = 4,
    kDiskLo = 5,
};

constexpr std::array<Lv, 6> kAllLevels{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo};

CachePrecision precisionOf(Lv level)
{
    return static_cast<int>(level) % 2 == 0 ? kHigh : kLow;
}

CacheTier tierOf(Lv level)
{
    return level <= Lv::kGpuLo ? CacheTier::GPU_MEM : level <= Lv::kHostLo ? CacheTier::HOST_MEM : CacheTier::DISK;
}

std::string nameOf(std::vector<Lv> const& levels)
{
    static constexpr char const* kNames[] = {"gpu.hi", "gpu.lo", "host.hi", "host.lo", "disk.hi", "disk.lo"};
    std::string name;
    for (Lv level : levels)
    {
        name += (name.empty() ? "" : ",") + std::string(kNames[static_cast<int>(level)]);
    }
    return name;
}

//! Every valid level list: gpu.hi, optionally gpu.lo, and any of {}, {hi}, {lo}, {hi, lo} for host and for disk.
std::vector<std::vector<Lv>> allValidLevelLists()
{
    std::vector<std::vector<Lv>> lists;
    for (int mask = 0; mask < 32; ++mask)
    {
        std::vector<Lv> levels{Lv::kGpuHi};
        for (int bit = 0; bit < 5; ++bit)
        {
            if ((mask >> bit) & 1)
            {
                levels.push_back(kAllLevels[static_cast<size_t>(bit) + 1]);
            }
        }
        lists.push_back(std::move(levels));
    }
    return lists;
}

TypedVec<CacheLevel, CachePrecision> precisionsOf(std::vector<Lv> const& levels)
{
    TypedVec<CacheLevel, CachePrecision> precisions;
    for (Lv level : levels)
    {
        precisions.push_back(precisionOf(level));
    }
    return precisions;
}

std::vector<int> toInts(LevelSuccessors const& successors)
{
    std::vector<int> ints;
    for (auto const& next : successors)
    {
        ints.push_back(next.has_value() ? next->value() : -1);
    }
    return ints;
}

//! The index in `levels` of one of the six levels, or -1.
int indexOf(std::vector<Lv> const& levels, Lv level)
{
    auto const it = std::find(levels.begin(), levels.end(), level);
    return it == levels.end() ? -1 : static_cast<int>(it - levels.begin());
}

//! Sets the kind of one pair in a route list: replaces the entry of the pair, or appends one.
void setCell(LevelRouteConfig& routes, int src, int dst, TransitionKind kind)
{
    for (auto& entry : routes.transitions)
    {
        if (entry.src == src && entry.dst == dst)
        {
            entry.kind = kind;
            return;
        }
    }
    routes.transitions.push_back({src, dst, kind});
}

// ---------------------------------------------------------------------------
// The cells of the methods. The base default of a level list never changes a precision, so a list with a LOW
// level is valid only with the cells of a method (LevelRouteConfig::transitions). These are the cells each
// method of the framework passes, for whatever levels of `levels` are built.
// ---------------------------------------------------------------------------

//! Cold page offloading (gpu.hi, host.lo(, disk.lo)): memory pressure quantizes a level-0 page into the first LOW
//! level below the GPU; a low page is decoded back into level 0.
LevelRouteConfig coldPageOffloadingCells(std::vector<Lv> const& levels)
{
    LevelRouteConfig routes;
    bool first = true;
    for (int level = 1; level < static_cast<int>(levels.size()); ++level)
    {
        if (precisionOf(levels[static_cast<size_t>(level)]) != kLow || tierOf(levels[static_cast<size_t>(level)]) == CacheTier::GPU_MEM)
        {
            continue;
        }
        if (first)
        {
            routes.transitions.push_back({0, level, TransitionKind::kPressure});
            first = false;
        }
        routes.transitions.push_back({level, 0, TransitionKind::kReturn});
    }
    return routes;
}

//! Cold page without re-quantization (gpu.hi, gpu.lo, host.lo(, disk.lo)), the owner's rule of SCOPE item 25:
//! memory pressure quantizes a level-0 page into gpu.lo, ONCE; the page is read there, falls to the LOW levels
//! below by plain copies and comes back only as far as gpu.lo, by plain copies (the base default). The method
//! passes ONE cell, gpu.hi -> gpu.lo under pressure: no cell leads from a LOW level into gpu.hi, nothing is
//! decoded. The cell follows the pressure machinery to choose its pages: that is this method's algorithm (SCOPE
//! item 24).
LevelRouteConfig noRequantColdPageCells(std::vector<Lv> const& levels)
{
    LevelRouteConfig routes;
    routes.hotPressure = HotPressurePreference::DEMOTE_FIRST;
    routes.transitions.push_back({0, indexOf(levels, Lv::kGpuLo), TransitionKind::kPressure});
    return routes;
}

//! Memory pressure quantizes a level-0 page into gpu.lo AND every LOW level returns to level 0 decoded (what the
//! method above passed until SCOPE item 25; still a matrix a method may pass): the decode return is taken by a
//! page that is locked at level 0, which is a page a request still writes.
LevelRouteConfig pressureWithDecodeReturnCells(std::vector<Lv> const& levels)
{
    LevelRouteConfig routes;
    routes.hotPressure = HotPressurePreference::DEMOTE_FIRST;
    routes.transitions.push_back({0, indexOf(levels, Lv::kGpuLo), TransitionKind::kPressure});
    for (int level = 1; level < static_cast<int>(levels.size()); ++level)
    {
        if (precisionOf(levels[static_cast<size_t>(level)]) == kLow)
        {
            routes.transitions.push_back({level, 0, TransitionKind::kReturn});
        }
    }
    return routes;
}

//! Mixed precision first N / last N, and hot / cold: the one cell gpu.hi -> gpu.lo, taken by the algorithm.
LevelRouteConfig transferMethodCells(std::vector<Lv> const& levels)
{
    LevelRouteConfig routes;
    routes.transitions.push_back({0, indexOf(levels, Lv::kGpuLo), TransitionKind::kAlgorithm});
    return routes;
}

//! EVERY cell that has a conversion, for the tests of the MECHANISMS (conversions, counters, statistics, the
//! general transfer): they need pages in every level, moved by pressure, by an algorithm and by a request. It is
//! the matrix the first level-table build generated by itself, written out the way a method passes its cells:
//! memory pressure on level 0 goes to the first level of the preferred precision (keep precision: HIGH, else LOW;
//! demote first: LOW, else HIGH) and may be taken by an algorithm when it quantizes or fills gpu.lo; an algorithm
//! may take every other deeper pair; every level below level 0 returns to level 0, a LOW level first to gpu.lo
//! by a plain copy; prefetch between the levels below the GPU.
LevelRouteConfig everyCell(std::vector<Lv> const& levels,
    HotPressurePreference preference = HotPressurePreference::KEEP_PRECISION)
{
    LevelRouteConfig routes;
    int const count = static_cast<int>(levels.size());
    auto const precision = [&](int level) { return precisionOf(levels[static_cast<size_t>(level)]); };
    auto const firstOf = [&](int after, CachePrecision wanted)
    {
        for (int level = after + 1; level < count; ++level)
        {
            if (precision(level) == wanted)
            {
                return level;
            }
        }
        return -1;
    };
    CachePrecision const preferred = preference == HotPressurePreference::KEEP_PRECISION ? kHigh : kLow;
    int hotSuccessor = firstOf(0, preferred);
    if (hotSuccessor < 0)
    {
        hotSuccessor = firstOf(0, preferred == kHigh ? kLow : kHigh);
    }
    for (int src = 0; src < count; ++src)
    {
        int const successor = src == 0 ? hotSuccessor : firstOf(src, precision(src));
        for (int dst = 0; dst < count; ++dst)
        {
            if (src == dst)
            {
                continue;
            }
            auto const op = migrationOpBetween(dst == 0, precision(dst), src == 0, precision(src));
            if (op == MigrationOp::kUnsupported)
            {
                continue;
            }
            bool const readInPlace = levels[static_cast<size_t>(dst)] == Lv::kGpuLo;
            TransitionKind kind = TransitionKind::kAlgorithm;
            if (dst > src)
            {
                kind = dst != successor ? TransitionKind::kAlgorithm
                    : (op == MigrationOp::kEncodeLow || readInPlace) ? TransitionKind::kBoth
                                                                     : TransitionKind::kPressure;
            }
            else if (dst == 0 || (readInPlace && op == MigrationOp::kRawCopy))
            {
                kind = TransitionKind::kReturn;
            }
            routes.transitions.push_back({src, dst, kind});
        }
    }
    if (preference == HotPressurePreference::DEMOTE_FIRST && hotSuccessor > 0 && precision(hotSuccessor) == kLow)
    {
        routes.hotPressure = HotPressurePreference::DEMOTE_FIRST;
    }
    return routes;
}

//! everyCell() with single pairs changed.
LevelRouteConfig everyCellBut(std::vector<Lv> const& levels, std::vector<TransitionOverride> const& changes,
    HotPressurePreference preference = HotPressurePreference::KEEP_PRECISION)
{
    auto routes = everyCell(levels, preference);
    for (auto const& change : changes)
    {
        setCell(routes, change.src, change.dst, change.kind);
    }
    return routes;
}

// ---------------------------------------------------------------------------
// The pure rules
// ---------------------------------------------------------------------------

TEST(KvCacheManagerV2LevelTableTest, RulesConversionOfEveryPair)
{
    // (destination is level 0, destination precision, source is level 0, source precision)
    EXPECT_EQ(migrationOpBetween(true, kHigh, true, kHigh), MigrationOp::kRawCopy);
    EXPECT_EQ(migrationOpBetween(false, kHigh, true, kHigh), MigrationOp::kEncodeHigh);
    EXPECT_EQ(migrationOpBetween(false, kLow, true, kHigh), MigrationOp::kEncodeLow);
    EXPECT_EQ(migrationOpBetween(true, kHigh, false, kHigh), MigrationOp::kDecodeHigh);
    EXPECT_EQ(migrationOpBetween(true, kHigh, false, kLow), MigrationOp::kDecodeLow);
    EXPECT_EQ(migrationOpBetween(false, kHigh, false, kHigh), MigrationOp::kRawCopy);
    EXPECT_EQ(migrationOpBetween(false, kLow, false, kLow), MigrationOp::kRawCopy);
    EXPECT_EQ(migrationOpBetween(false, kLow, false, kHigh), MigrationOp::kUnsupported);
    EXPECT_EQ(migrationOpBetween(false, kHigh, false, kLow), MigrationOp::kUnsupported);
}

TEST(KvCacheManagerV2LevelTableTest, RulesLevelListsAreValidated)
{
    auto const check = [](std::vector<Lv> const& levels)
    {
        std::vector<CacheTier> tiers;
        std::vector<CachePrecision> precisions;
        for (Lv level : levels)
        {
            tiers.push_back(tierOf(level));
            precisions.push_back(precisionOf(level));
        }
        validateCacheTierPrecisions(tiers, precisions);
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
    EXPECT_THROW(check({Lv::kGpuHi, Lv::kHostLo, Lv::kHostHi}), std::invalid_argument);
    EXPECT_THROW(check({Lv::kGpuHi, Lv::kHostLo, Lv::kHostLo}), std::invalid_argument);
    EXPECT_THROW(check({Lv::kGpuHi, Lv::kHostHi, Lv::kGpuLo}), std::invalid_argument);
    EXPECT_THROW(check({Lv::kGpuHi, Lv::kDiskHi, Lv::kHostHi}), std::invalid_argument);
    EXPECT_THROW(check({Lv::kGpuLo}), std::invalid_argument);
    // One precision per tier, and no remote tier.
    EXPECT_THROW(
        validateCacheTierPrecisions({CacheTier::GPU_MEM, CacheTier::HOST_MEM}, {kHigh}), std::invalid_argument);
    EXPECT_THROW(
        validateCacheTierPrecisions({CacheTier::GPU_MEM, CacheTier::REMOTE}, {kHigh, kHigh}), std::invalid_argument);
}

TEST(KvCacheManagerV2LevelTableTest, RulesBaseDefaultSuccessorsNeverChangePrecision)
{
    for (auto const& levels : allValidLevelLists())
    {
        auto const precisions = precisionsOf(levels);
        auto const successors = defaultEvictionSuccessors(precisions);
        ASSERT_EQ(successors.size(), precisions.size());
        for (CacheLevel level{0}; level < precisions.size(); ++level)
        {
            SCOPED_TRACE(nameOf(levels) + " level " + std::to_string(level.value()));
            // The base default: the first deeper level of the level's OWN precision (level 0 is HIGH); none only
            // if there is none. Memory pressure never changes a precision.
            std::optional<CacheLevel> expected;
            for (CacheLevel next = level + 1; next < precisions.size() && !expected.has_value(); ++next)
            {
                if (precisions[next] == precisions[level])
                {
                    expected = next;
                }
            }
            EXPECT_EQ(successors[level], expected);
            if (successors[level].has_value())
            {
                EXPECT_EQ(precisions[*successors[level]], precisions[level]);
                EXPECT_GT(successors[level]->value(), level.value());
            }
        }
    }
}

TEST(KvCacheManagerV2LevelTableTest, RulesChainsOfTheBaseDefault)
{
    auto const chains = [](std::vector<Lv> const& levels) { return toInts(defaultEvictionSuccessors(precisionsOf(levels))); };
    using V = std::vector<int>;
    // Main: 0 -> host.hi -> disk.hi.
    EXPECT_EQ(chains({Lv::kGpuHi, Lv::kHostHi, Lv::kDiskHi}), (V{1, 2, -1}));
    // Only LOW levels below level 0: level 0 ends its chain (a method defines how pages get into them); the LOW
    // levels hand on among themselves.
    EXPECT_EQ(chains({Lv::kGpuHi, Lv::kHostLo, Lv::kDiskLo}), (V{-1, 2, -1}));
    EXPECT_EQ(chains({Lv::kGpuHi, Lv::kGpuLo}), (V{-1, -1}));
    EXPECT_EQ(chains({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo, Lv::kDiskLo}), (V{-1, 2, 3, -1}));
    // Four and six levels: 0 -> host.hi (-> disk.hi); gpu.lo -> host.lo (-> disk.lo).
    EXPECT_EQ(chains({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo}), (V{2, 3, -1, -1}));
    EXPECT_EQ(chains({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo}),
        (V{2, 3, 4, 5, -1, -1}));
    // A level whose precision has no deeper level ends its chain: gpu.lo above only HIGH levels.
    EXPECT_EQ(chains({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi}), (V{2, -1, -1}));
    // With only HIGH levels every successor is the next level.
    for (int numLevels = 1; numLevels <= 6; ++numLevels)
    {
        TypedVec<CacheLevel, CachePrecision> const precisions(CacheLevel{numLevels}, kHigh);
        V expected;
        for (int level = 0; level < numLevels; ++level)
        {
            expected.push_back(level + 1 < numLevels ? level + 1 : -1);
        }
        EXPECT_EQ(toInts(defaultEvictionSuccessors(precisions)), expected);
    }
}

TEST(KvCacheManagerV2LevelTableTest, RulesUserRoutes)
{
    auto const precisions = precisionsOf({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo});
    using V = std::vector<int>;
    int const kGenerated = LevelRouteConfig::kGenerated;
    int const kNone = LevelRouteConfig::kNone;
    // An empty successor list: the base default. The preference generates nothing.
    EXPECT_EQ(toInts(buildEvictionSuccessors(precisions, LevelRouteConfig{})), (V{2, 3, -1, -1}));
    EXPECT_EQ(toInts(buildEvictionSuccessors(precisions, LevelRouteConfig{HotPressurePreference::DEMOTE_FIRST, {}})),
        (V{2, 3, -1, -1}));
    // Explicit entries replace single levels: level 0 straight to host.lo, gpu.lo dropped, the rest generated.
    // (This function only reads the list; the matrix refuses 0 -> host.lo without the method's cell, below.)
    EXPECT_EQ(toInts(buildEvictionSuccessors(precisions,
                  LevelRouteConfig{HotPressurePreference::KEEP_PRECISION, {3, kNone, kGenerated, kGenerated}})),
        (V{3, -1, -1, -1}));
    EXPECT_EQ(toInts(buildEvictionSuccessors(precisions,
                  LevelRouteConfig{HotPressurePreference::KEEP_PRECISION, {kGenerated, 3, kNone, kNone}})),
        (V{2, 3, -1, -1}));
    auto const refuse = [&](std::vector<int> successor)
    {
        EXPECT_THROW(static_cast<void>(buildEvictionSuccessors(
                         precisions, LevelRouteConfig{HotPressurePreference::KEEP_PRECISION, std::move(successor)})),
            std::invalid_argument);
    };
    refuse({2, 3, -1});                                 // one entry per level
    refuse({0, kGenerated, kGenerated, kGenerated});    // not deeper
    refuse({kGenerated, kGenerated, 1, kGenerated});    // not deeper
    refuse({4, kGenerated, kGenerated, kGenerated});    // not a level
    refuse({kGenerated, 2, kGenerated, kGenerated});    // gpu.lo -> host.hi: LOW into HIGH
    refuse({kGenerated, kGenerated, 3, kGenerated});    // host.hi -> host.lo: HIGH into LOW
    refuse({kGenerated, -3, kGenerated, kGenerated});   // not a value
}

TEST(KvCacheManagerV2LevelTableTest, RulesLiveSuccessorEqualsTheOldLastLiveLevel)
{
    // With every successor the next level (no level table), "has a live successor" must be what main computed
    // from one number: lastLive = the deepest level not followed only by failed levels; a level is last when it is
    // at or below lastLive. Checked for every failure mask of 1 to 6 levels (level 0 never fails).
    for (int numLevels = 1; numLevels <= 6; ++numLevels)
    {
        TypedVec<CacheLevel, CachePrecision> const precisions(CacheLevel{numLevels}, kHigh);
        auto const successors = defaultEvictionSuccessors(precisions);
        for (int mask = 0; mask < (1 << numLevels); mask += 2)
        {
            TypedVec<CacheLevel, bool> failed(CacheLevel{numLevels}, false);
            for (int level = 1; level < numLevels; ++level)
            {
                failed[CacheLevel{level}] = ((mask >> level) & 1) != 0;
            }
            int lastLive = numLevels - 1;
            while (lastLive > 0 && failed[CacheLevel{lastLive}])
            {
                --lastLive;
            }
            auto const live = computeHasLiveSuccessor(successors, failed);
            for (int level = 0; level < numLevels; ++level)
            {
                EXPECT_EQ(!live[CacheLevel{level}], level >= lastLive)
                    << numLevels << " levels, failure mask " << mask << ", level " << level;
            }
        }
    }
    // Two chains: a failed level ends only the chain it is in.
    auto const successors = defaultEvictionSuccessors(
        precisionsOf({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo}));
    TypedVec<CacheLevel, bool> failed(CacheLevel{6}, false);
    failed[CacheLevel{5}] = true; // disk.lo
    auto const live = computeHasLiveSuccessor(successors, failed);
    EXPECT_TRUE(live[CacheLevel{0}]);  // -> host.hi
    EXPECT_TRUE(live[CacheLevel{1}]);  // gpu.lo -> host.lo
    EXPECT_TRUE(live[CacheLevel{2}]);  // host.hi -> disk.hi
    EXPECT_FALSE(live[CacheLevel{3}]); // host.lo -> disk.lo (failed)
    EXPECT_FALSE(live[CacheLevel{4}]);
    EXPECT_FALSE(live[CacheLevel{5}]);
}

// ---------------------------------------------------------------------------
// Configs and a LOW codec with a visible effect
// ---------------------------------------------------------------------------

constexpr size_t kPageBytes = 1UL << 20;
constexpr size_t kLevelQuota = 8UL << 20;

//! The LOW codec of these tests: a cold page is the first half of the hot page. A page that went through it and
//! back holds its first half and kDecodedFill in the second half; a page that only went through HIGH levels holds
//! every byte it had. Half-size slots also make a wrong layout visible in every size check.
class HalvingColdPageCodec final : public IKvCacheColdPageCodec
{
public:
    static constexpr uint8_t kDecodedFill = 0xEE;

    bool configure(PoolGroupDesc const* groups, PoolGroupIndex count) noexcept override
    {
        for (int i = 0; i < count.value(); ++i)
        {
            for (auto const& variant : groups[i].slotDesc.variants)
            {
                mLayouts.emplace(variant.lifeCycleId.value(), groups[i]);
            }
        }
        return true;
    }

    size_t queryColdPageBytes(LayerGroupId id) const noexcept override
    {
        auto const it = mLayouts.find(id.value());
        return it == mLayouts.end() ? 0 : it->second.pools[PoolIndex{0}].slotBytes / 2;
    }

    PageIndexLocation queryPageIndexLocation(LayerGroupId) const noexcept override
    {
        return PageIndexLocation::kHost;
    }

    bool encode(
        LayerGroupId id, void* cold, PageIndexPair const* indices, size_t count, cudaStream_t stream) noexcept override
    {
        encodedPages += count;
        auto const& pool = mLayouts.at(id.value()).pools[PoolIndex{0}];
        size_t const coldBytes = pool.slotBytes / 2;
        for (size_t i = 0; i < count; ++i)
        {
            auto* hotPtr = reinterpret_cast<char*>(pool.baseAddress) + indices[i].src * pool.slotBytes;
            auto* coldPtr = static_cast<char*>(cold) + indices[i].dst * coldBytes;
            if (cudaMemcpyAsync(coldPtr, hotPtr, coldBytes, cudaMemcpyDefault, stream) != cudaSuccess)
            {
                return false;
            }
        }
        return true;
    }

    bool decode(LayerGroupId id, void const* cold, PageIndexPair const* indices, size_t count,
        cudaStream_t stream) noexcept override
    {
        decodedPages += count;
        auto const& pool = mLayouts.at(id.value()).pools[PoolIndex{0}];
        size_t const coldBytes = pool.slotBytes / 2;
        for (size_t i = 0; i < count; ++i)
        {
            auto* hotPtr = reinterpret_cast<char*>(pool.baseAddress) + indices[i].dst * pool.slotBytes;
            auto const* coldPtr = static_cast<char const*>(cold) + indices[i].src * coldBytes;
            if (cudaMemcpyAsync(hotPtr, coldPtr, coldBytes, cudaMemcpyDefault, stream) != cudaSuccess
                || cudaMemsetAsync(hotPtr + coldBytes, kDecodedFill, pool.slotBytes - coldBytes, stream)
                    != cudaSuccess)
            {
                return false;
            }
        }
        return true;
    }

    size_t encodedPages = 0;
    size_t decodedPages = 0;

private:
    std::unordered_map<int, PoolGroupDesc> mLayouts;
};

bool hasLowLevel(std::vector<Lv> const& levels)
{
    return std::any_of(levels.begin(), levels.end(), [](Lv level) { return precisionOf(level) == kLow; });
}

//! One full-attention layer with a 1 MiB page; 8 MiB per level. gpu.lo is read in place. A precision list with a
//! LOW level comes with every cell (everyCell): the base default alone is not valid for it.
KVCacheManagerConfig makeLevelTableConfig(std::vector<Lv> const& levels, bool withPrecisions = true)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    for (Lv level : levels)
    {
        switch (tierOf(level))
        {
        case CacheTier::GPU_MEM:
        {
            GpuCacheTierConfig tier{kLevelQuota};
            tier.readInPlace = level == Lv::kGpuLo;
            config.cacheTiers.emplace_back(tier);
            break;
        }
        case CacheTier::HOST_MEM: config.cacheTiers.emplace_back(HostCacheTierConfig{kLevelQuota}); break;
        default: config.cacheTiers.emplace_back(DiskCacheTierConfig{kLevelQuota, "/tmp"}); break;
        }
        if (withPrecisions)
        {
            config.cacheTierPrecisions.push_back(precisionOf(level));
        }
    }
    if (withPrecisions && hasLowLevel(levels))
    {
        config.levelRoutes = everyCell(levels);
    }
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", kPageBytes, std::nullopt});
    config.layers.emplace_back(std::move(layer));
    return config;
}

//! A token sequence of whole blocks and the tree blocks its pages hang on. Block `b` is filled with pattern(b).
struct Sequence
{
    int id = 0;
    std::vector<TokenIdExt> tokens;
    std::vector<SharedPtr<Block>> blocks;

    uint8_t pattern(int block) const
    {
        return static_cast<uint8_t>(0x10 + 0x20 * id + block);
    }
};

struct LevelTableFixture
{
    static constexpr LifeCycleId kLifeCycle{0};

    explicit LevelTableFixture(std::vector<Lv> levelList, std::optional<LevelRouteConfig> routes = std::nullopt,
        std::function<void(KVCacheManagerConfig&)> const& tweak = {})
        : levels(std::move(levelList))
    {
        // Without routes: every cell (a list with a LOW level), or the base default (only HIGH levels).
        auto config = makeLevelTableConfig(levels);
        if (routes.has_value())
        {
            config.levelRoutes = std::move(routes);
        }
        if (tweak)
        {
            tweak(config);
        }
        std::unique_ptr<HalvingColdPageCodec> lowCodec;
        if (hasLowLevel(levels))
        {
            lowCodec = std::make_unique<HalvingColdPageCodec>();
            codec = lowCodec.get();
        }
        manager = std::make_shared<KvCacheManager>(config, nullptr, std::move(lowCodec));
        storage = &manager->storage();
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
        {
            throw std::runtime_error("cannot create a stream");
        }
    }

    ~LevelTableFixture()
    {
        if (stream != nullptr)
        {
            cudaStreamDestroy(stream);
        }
    }

    std::vector<Lv> levels;
    std::shared_ptr<KvCacheManager> manager;
    StorageManager* storage = nullptr;
    HalvingColdPageCodec* codec = nullptr;
    cudaStream_t stream{};
    int nextRequestId = 1;

    //! The cache level index of one of the six levels in this fixture's list.
    CacheLevel at(Lv level) const
    {
        auto const it = std::find(levels.begin(), levels.end(), level);
        EXPECT_NE(it, levels.end());
        return CacheLevel{static_cast<int>(it - levels.begin())};
    }

    CUstream cuStream() const
    {
        return reinterpret_cast<CUstream>(stream);
    }

    size_t pageBytes(CacheLevel level) const
    {
        return storage->slotSize(level, storage->getPoolGroupIndex(level, kLifeCycle)).at(PoolIndex{0});
    }

    SlotCount freeSlots(CacheLevel level) const
    {
        return storage->getStatistics(level, storage->getPoolGroupIndex(level, kLifeCycle)).free;
    }

    SlotCount totalSlots(CacheLevel level) const
    {
        return storage->getStatistics(level, storage->getPoolGroupIndex(level, kLifeCycle)).total;
    }

    //! Ask a level for all of its slots: every page that can leave it does.
    void pressure(CacheLevel level)
    {
        TypedVec<PoolGroupIndex, SlotCount> goals(storage->numPoolGroups(level), SlotCount{0});
        goals[storage->getPoolGroupIndex(level, kLifeCycle)] = totalSlots(level);
        storage->prepareFreeSlots(level, goals);
    }

    std::array<uint64_t, kNumMigrationOps> ops() const
    {
        std::array<uint64_t, kNumMigrationOps> pages{};
        for (size_t op = 0; op < kNumMigrationOps; ++op)
        {
            pages[op] = storage->migrationOpPages(static_cast<MigrationOp>(op));
        }
        return pages;
    }

    //! The conversions run since `before`, as {raw copy, encode high, encode low, decode high, decode low}.
    std::array<uint64_t, kNumMigrationOps> opsSince(std::array<uint64_t, kNumMigrationOps> const& before) const
    {
        auto pages = ops();
        for (size_t op = 0; op < kNumMigrationOps; ++op)
        {
            pages[op] -= before[op];
        }
        return pages;
    }

    //! A new request writes `numBlocks` blocks of new tokens, each page filled with its own byte, and commits
    //! them. It is returned active; `sequence` remembers the tokens and the tree blocks.
    std::shared_ptr<KvCache> write(Sequence& sequence, int id, int numBlocks)
    {
        sequence.id = id;
        int const tokensPerBlock = manager->tokensPerBlock();
        for (int token = 0; token < numBlocks * tokensPerBlock; ++token)
        {
            sequence.tokens.emplace_back(TokenId{1000 * id + token});
        }
        auto request = manager->createKvCache({}, {}, nextRequestId++);
        EXPECT_TRUE(request->resume(cuStream()));
        EXPECT_TRUE(request->resize(static_cast<int>(sequence.tokens.size())));
        auto const hotGroup = storage->getPoolGroupIndex(kHotLevel, kLifeCycle);
        for (int block = 0; block < numBlocks; ++block)
        {
            SlotId const slot{request->getBasePageIndices(kLifeCycle)[block]};
            auto const address = std::get<MemAddress>(storage->slotAddress(kHotLevel, hotGroup, slot, PoolIndex{0}));
            EXPECT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), sequence.pattern(block), kPageBytes, stream),
                cudaSuccess);
        }
        request->commit(toSpan(sequence.tokens));
        for (int block = 0; block < numBlocks; ++block)
        {
            sequence.blocks.push_back(request->blocks()[BlockOrdinal{block}].treeBlock);
        }
        return request;
    }

    //! A new request that reuses the whole sequence, resumed.
    std::shared_ptr<KvCache> read(Sequence const& sequence)
    {
        auto request = manager->createKvCache({}, toSpan(sequence.tokens), nextRequestId++);
        EXPECT_EQ(request->numCommittedTokens(), static_cast<int>(sequence.tokens.size()));
        EXPECT_TRUE(request->resume(cuStream()));
        return request;
    }

    CommittedPage* page(Sequence const& sequence, int block) const
    {
        return sequence.blocks.at(static_cast<size_t>(block))->getPage(kLifeCycle);
    }

    //! The level of every page of the sequence; -1 for a page that was dropped.
    std::vector<int> levelsOf(Sequence const& sequence) const
    {
        std::vector<int> result;
        for (size_t block = 0; block < sequence.blocks.size(); ++block)
        {
            auto const* p = page(sequence, static_cast<int>(block));
            result.push_back(p == nullptr ? -1 : p->cacheLevel.value());
        }
        return result;
    }

    //! The bytes of the slot at `level`, once everything queued on the page and on the test stream has run. Empty
    //! for a disk level.
    std::vector<uint8_t> slotBytes(CacheLevel level, SlotId slot, CachedCudaEvent const* ready = nullptr)
    {
        if (ready != nullptr)
        {
            ready->synchronize();
        }
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        auto const group = storage->getPoolGroupIndex(level, kLifeCycle);
        auto const address = storage->slotAddress(level, group, slot, PoolIndex{0});
        std::vector<uint8_t> bytes;
        auto const* memory = std::get_if<MemAddress>(&address);
        if (memory == nullptr)
        {
            return bytes;
        }
        bytes.resize(pageBytes(level));
        if (storage->cacheTier(level) == CacheTier::GPU_MEM)
        {
            EXPECT_EQ(
                cudaMemcpy(bytes.data(), reinterpret_cast<void const*>(*memory), bytes.size(), cudaMemcpyDeviceToHost),
                cudaSuccess);
        }
        else
        {
            std::memcpy(bytes.data(), reinterpret_cast<void const*>(*memory), bytes.size());
        }
        return bytes;
    }

    std::vector<uint8_t> pageBytesOf(CommittedPage& p)
    {
        return slotBytes(p.cacheLevel, p.slotId(), &p.readyEvent);
    }

    //! Whether `bytes` is `first` over its first `split` bytes and `second` after that.
    static bool holds(std::vector<uint8_t> const& bytes, uint8_t first, size_t split, uint8_t second)
    {
        return !bytes.empty() && split <= bytes.size()
            && std::all_of(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(split),
                [first](uint8_t byte) { return byte == first; })
            && std::all_of(bytes.begin() + static_cast<std::ptrdiff_t>(split), bytes.end(),
                [second](uint8_t byte) { return byte == second; });
    }

    //! A page stored at a level below the first holds the hot page (HIGH) or its first half (LOW).
    bool storedPageIsIntact(Sequence const& sequence, int block)
    {
        auto* p = page(sequence, block);
        if (p == nullptr)
        {
            return false;
        }
        auto const bytes = pageBytesOf(*p);
        if (bytes.empty())
        {
            return storage->cacheTier(p->cacheLevel) == CacheTier::DISK; // not readable here
        }
        return holds(bytes, sequence.pattern(block), bytes.size(), 0);
    }
};

using Ops = std::array<uint64_t, kNumMigrationOps>; // {raw copy, encode high, encode low, decode high, decode low}

// ---------------------------------------------------------------------------
// Config validation and construction
// ---------------------------------------------------------------------------

TEST(KvCacheManagerV2LevelTableTest, ConfigValidatesThePrecisionListAndTheRoutes)
{
    for (auto const& levels : allValidLevelLists())
    {
        EXPECT_NO_THROW(makeLevelTableConfig(levels).validate()) << nameOf(levels);
        // The base default alone (no cell of a method) is valid exactly for a list without a LOW level: nothing
        // fills a LOW level, and nothing brings a page back from one.
        auto bare = makeLevelTableConfig(levels);
        bare.levelRoutes.reset();
        if (hasLowLevel(levels))
        {
            EXPECT_THROW(bare.validate(), std::invalid_argument) << nameOf(levels);
        }
        else
        {
            EXPECT_NO_THROW(bare.validate()) << nameOf(levels);
        }
    }
    // Without a list the old (weaker) rules on tier order stay: two host tiers are still accepted.
    auto twoHosts = makeTieredConfig();
    twoHosts.cacheTiers.emplace_back(HostCacheTierConfig{4 << 20});
    EXPECT_NO_THROW(twoHosts.validate());
    twoHosts.cacheTierPrecisions = {kHigh, kHigh, kHigh};
    EXPECT_THROW(twoHosts.validate(), std::invalid_argument);

    auto config = makeLevelTableConfig({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo});
    config.cacheTierPrecisions.pop_back();
    EXPECT_THROW(config.validate(), std::invalid_argument);
    std::vector<Lv> const four{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
    config = makeLevelTableConfig(four);
    // "Demote first" is a statement of the method: without its pressure cell out of level 0 it is refused.
    config.levelRoutes = transferMethodCells(four);
    EXPECT_NO_THROW(config.validate());
    config.levelRoutes->hotPressure = HotPressurePreference::DEMOTE_FIRST;
    EXPECT_THROW(config.validate(), std::invalid_argument);
    config.levelRoutes = everyCell(four, HotPressurePreference::DEMOTE_FIRST);
    EXPECT_EQ(config.levelRoutes->hotPressure, HotPressurePreference::DEMOTE_FIRST);
    EXPECT_NO_THROW(config.validate());
    // A method's pressure cell gpu.hi -> gpu.lo (cold page without re-quantization) is a cell like any other.
    config.levelRoutes = pressureWithDecodeReturnCells(four);
    EXPECT_NO_THROW(config.validate());
    config.levelRoutes = everyCell(four, HotPressurePreference::DEMOTE_FIRST);
    config.levelRoutes->successor = {LevelRouteConfig::kGenerated, 2, LevelRouteConfig::kNone, LevelRouteConfig::kNone};
    EXPECT_THROW(config.validate(), std::invalid_argument);
    // The two switches of the first level-table build are gone: their old values are refused.
    config.levelRoutes = transferMethodCells(four);
    config.levelRoutes->definedCellsOnly = false;
    EXPECT_THROW(config.validate(), std::invalid_argument);
    config.levelRoutes = transferMethodCells(four);
    config.levelRoutes->keepPrecisionFallsIntoGpuLow = true;
    EXPECT_THROW(config.validate(), std::invalid_argument);
    // Routes need a precision list.
    config = makeLevelTableConfig({Lv::kGpuHi, Lv::kHostHi}, /*withPrecisions=*/false);
    config.levelRoutes = LevelRouteConfig{};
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
        auto manager = std::make_shared<KvCacheManager>(makeLevelTableConfig({Lv::kGpuHi, Lv::kHostHi}, false), nullptr,
            std::make_unique<HalvingColdPageCodec>());
        EXPECT_FALSE(manager->storage().hasLevelTable());
        EXPECT_EQ(manager->storage().cachePrecision(CacheLevel{1}), kLow); // a label only
    });
}

// ---------------------------------------------------------------------------
// Layout per level, for 2 to 6 levels
// ---------------------------------------------------------------------------

class LevelListTest : public ::testing::TestWithParam<std::vector<Lv>>
{
};

TEST_P(LevelListTest, SlotSizesGroupsAndSuccessorsFollowTheList)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f(GetParam());
    auto& storage = *f.storage;
    ASSERT_EQ(storage.numCacheLevels().value(), static_cast<int>(f.levels.size()));
    EXPECT_TRUE(storage.hasLevelTable());
    // The fixture's cells (everyCell): level 0 hands its pages to the first HIGH level below it, else to the first
    // LOW level; every other level to the next one of its own precision (the base default).
    auto expectedSuccessors = defaultEvictionSuccessors(precisionsOf(f.levels));
    if (!expectedSuccessors[kHotLevel].has_value() && f.levels.size() > 1)
    {
        expectedSuccessors[kHotLevel] = CacheLevel{1};
    }
    std::map<std::pair<CacheTier, CachePrecision>, SlotCount> slotsOf;
    for (CacheLevel level{0}; level < storage.numCacheLevels(); ++level)
    {
        Lv const lv = f.levels[toSizeT(level)];
        SCOPED_TRACE(nameOf(f.levels) + " level " + std::to_string(level.value()));
        EXPECT_EQ(storage.cachePrecision(level), precisionOf(lv));
        EXPECT_EQ(storage.cacheLevelGroup(level), cacheLevelGroupOf(tierOf(lv)));
        EXPECT_EQ(storage.isDeviceLevel(level), tierOf(lv) == CacheTier::GPU_MEM);
        EXPECT_EQ(storage.evictionSuccessor(level), expectedSuccessors[level]);
        EXPECT_EQ(storage.isEvictionChainTail(level), !expectedSuccessors[level].has_value());
        EXPECT_EQ(storage.isLastLiveLevel(level), !expectedSuccessors[level].has_value());
        ASSERT_EQ(storage.numPoolGroups(level), PoolGroupIndex{1});
        ASSERT_EQ(storage.slotSize(level, PoolGroupIndex{0}).size(), PoolIndex{1});
        // A HIGH level stores the whole page, a LOW level what the codec makes of it (half).
        EXPECT_EQ(f.pageBytes(level), precisionOf(lv) == kHigh ? kPageBytes : kPageBytes / 2);
        EXPECT_GT(f.totalSlots(level), 0);
        slotsOf[{tierOf(lv), precisionOf(lv)}] = f.totalSlots(level);
        for (CacheLevel other{0}; other < storage.numCacheLevels(); ++other)
        {
            Lv const otherLv = f.levels[toSizeT(other)];
            EXPECT_EQ(storage.migrationOp(level, other),
                migrationOpBetween(level == kHotLevel, precisionOf(lv), other == kHotLevel, precisionOf(otherLv)));
            bool const crossPrecision
                = level != kHotLevel && other != kHotLevel && precisionOf(lv) != precisionOf(otherLv);
            EXPECT_EQ(storage.canMigrate(level, other), !crossPrecision);
        }
    }
    // The same quota holds twice as many LOW pages as HIGH pages on the same hardware.
    for (CacheTier tier : {CacheTier::HOST_MEM, CacheTier::DISK})
    {
        if (slotsOf.count({tier, kHigh}) != 0 && slotsOf.count({tier, kLow}) != 0)
        {
            EXPECT_EQ(slotsOf.at({tier, kLow}), 2 * slotsOf.at({tier, kHigh})) << static_cast<int>(tier);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(TwoToSixLevels, LevelListTest,
    ::testing::Values(std::vector<Lv>{Lv::kGpuHi, Lv::kGpuLo}, std::vector<Lv>{Lv::kGpuHi, Lv::kHostHi},
        std::vector<Lv>{Lv::kGpuHi, Lv::kHostLo}, std::vector<Lv>{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo},
        std::vector<Lv>{Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo},
        std::vector<Lv>{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo},
        std::vector<Lv>{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskLo},
        std::vector<Lv>{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo}),
    [](::testing::TestParamInfo<std::vector<Lv>> const& info)
    {
        std::string name = nameOf(info.param);
        std::replace_if(
            name.begin(), name.end(), [](char c) { return c == '.' || c == ','; }, '_');
        return name;
    });

// ---------------------------------------------------------------------------
// Feature off: a list that only spells out what the manager does without one changes nothing
// ---------------------------------------------------------------------------

class SinglePrecisionTest : public ::testing::TestWithParam<std::tuple<int, bool>>
{
};

TEST_P(SinglePrecisionTest, ExplicitListEqualsNoList)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto const [shape, withCodec] = GetParam();
    // GPU + host, GPU + host + disk, GPU + GPU + host.
    std::vector<CacheTierConfig> const tiers = shape == 0
        ? std::vector<CacheTierConfig>{GpuCacheTierConfig{kLevelQuota}, HostCacheTierConfig{kLevelQuota}}
        : shape == 1 ? std::vector<CacheTierConfig>{GpuCacheTierConfig{kLevelQuota}, HostCacheTierConfig{kLevelQuota},
                           DiskCacheTierConfig{kLevelQuota, "/tmp"}}
                     : std::vector<CacheTierConfig>{GpuCacheTierConfig{kLevelQuota}, GpuCacheTierConfig{kLevelQuota},
                         HostCacheTierConfig{kLevelQuota}};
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
            config.cacheTierPrecisions.assign(tiers.size(), withCodec ? kLow : kHigh);
            config.cacheTierPrecisions[0] = kHigh;
            if (withCodec)
            {
                // Main's cold-page compression, written as what it is in the level framework: a method that lets
                // memory pressure quantize a level-0 page into the next level and decodes it back into level 0.
                LevelRouteConfig routes;
                routes.transitions.push_back({0, 1, TransitionKind::kPressure});
                for (int level = 1; level < static_cast<int>(tiers.size()); ++level)
                {
                    routes.transitions.push_back({level, 0, TransitionKind::kReturn});
                }
                config.levelRoutes = routes;
            }
        }
        std::unique_ptr<HalvingColdPageCodec> codec = withCodec ? std::make_unique<HalvingColdPageCodec>() : nullptr;
        auto* codecPtr = codec.get();
        // The fixture is reused for its helpers; its own manager is replaced.
        LevelTableFixture f({Lv::kGpuHi});
        f.manager = std::make_shared<KvCacheManager>(config, nullptr, std::move(codec));
        f.storage = &f.manager->storage();
        auto& storage = *f.storage;
        EXPECT_EQ(storage.hasLevelTable(), withList);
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
                && (withCodec ? LevelTableFixture::holds(bytes, sequence.pattern(block), kPageBytes / 2,
                                    HalvingColdPageCodec::kDecodedFill)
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
    EXPECT_EQ(without.ops, with.ops);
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
    EXPECT_EQ(without.ops, withCodec ? (Ops{rawCopies, 0, 3, 0, 3}) : (Ops{rawCopies, 3, 0, 3, 0}));
}

// (shape, with a codec). Two GPU tiers without a codec have no list of their own: a second GPU level is LOW.
INSTANTIATE_TEST_SUITE_P(Shapes, SinglePrecisionTest,
    ::testing::Values(std::make_tuple(0, false), std::make_tuple(0, true), std::make_tuple(1, false),
        std::make_tuple(1, true), std::make_tuple(2, true)));

// ---------------------------------------------------------------------------
// The conversion each migration runs
// ---------------------------------------------------------------------------

TEST(KvCacheManagerV2LevelTableTest, EachMigrationRunsItsConversion)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo});
    auto& storage = *f.storage;
    Sequence sequence;
    f.write(sequence, 1, 2)->close();
    auto const move = [&](int block, Lv destination, MigrationOp expected)
    {
        SCOPED_TRACE("block " + std::to_string(block) + " to level " + std::to_string(f.at(destination).value()));
        auto* p = f.page(sequence, block);
        ASSERT_NE(p, nullptr);
        ASSERT_EQ(storage.migrationOp(f.at(destination), p->cacheLevel), expected);
        auto const before = f.ops();
        size_t const encodedBefore = f.codec->encodedPages;
        size_t const decodedBefore = f.codec->decodedPages;
        // batchedMigrate takes pages that are out of the eviction queue.
        SharedPtr<Page> const shared = p->sharedFromThis();
        storage.excludeFromEviction(*p);
        storage.batchedMigrate(f.at(destination), {shared}, {});
        storage.scheduleForEviction(*p);
        EXPECT_EQ(p->cacheLevel, f.at(destination));
        Ops delta{};
        delta[static_cast<size_t>(expected)] = 1;
        EXPECT_EQ(f.opsSince(before), delta);
        // Only the two LOW conversions go through the codec given to the manager.
        EXPECT_EQ(f.codec->encodedPages - encodedBefore, expected == MigrationOp::kEncodeLow ? 1U : 0U);
        EXPECT_EQ(f.codec->decodedPages - decodedBefore, expected == MigrationOp::kDecodeLow ? 1U : 0U);
    };
    // Block 0 through the HIGH levels and back: lossless pack, plain copies, unpack. Every byte survives.
    move(0, Lv::kHostHi, MigrationOp::kEncodeHigh);
    EXPECT_TRUE(f.storedPageIsIntact(sequence, 0));
    move(0, Lv::kDiskHi, MigrationOp::kRawCopy);
    move(0, Lv::kHostHi, MigrationOp::kRawCopy);
    EXPECT_TRUE(f.storedPageIsIntact(sequence, 0));
    move(0, Lv::kGpuHi, MigrationOp::kDecodeHigh);
    EXPECT_TRUE(LevelTableFixture::holds(f.pageBytesOf(*f.page(sequence, 0)), sequence.pattern(0), kPageBytes, 0));
    // Block 1 through the LOW levels and back: one encode, plain copies between the three LOW levels, one decode.
    move(1, Lv::kGpuLo, MigrationOp::kEncodeLow);
    EXPECT_TRUE(f.storedPageIsIntact(sequence, 1));
    move(1, Lv::kHostLo, MigrationOp::kRawCopy);
    EXPECT_TRUE(f.storedPageIsIntact(sequence, 1));
    move(1, Lv::kDiskLo, MigrationOp::kRawCopy);
    move(1, Lv::kGpuLo, MigrationOp::kRawCopy);
    EXPECT_TRUE(f.storedPageIsIntact(sequence, 1));
    move(1, Lv::kGpuHi, MigrationOp::kDecodeLow);
    EXPECT_TRUE(LevelTableFixture::holds(f.pageBytesOf(*f.page(sequence, 1)), sequence.pattern(1), kPageBytes / 2,
        HalvingColdPageCodec::kDecodedFill));
    // Straight into the two disk levels and back, through the staging buffer.
    move(0, Lv::kDiskHi, MigrationOp::kEncodeHigh);
    move(0, Lv::kGpuHi, MigrationOp::kDecodeHigh);
    EXPECT_TRUE(LevelTableFixture::holds(f.pageBytesOf(*f.page(sequence, 0)), sequence.pattern(0), kPageBytes, 0));
    move(1, Lv::kDiskLo, MigrationOp::kEncodeLow);
    move(1, Lv::kGpuHi, MigrationOp::kDecodeLow);
    EXPECT_TRUE(LevelTableFixture::holds(f.pageBytesOf(*f.page(sequence, 1)), sequence.pattern(1), kPageBytes / 2,
        HalvingColdPageCodec::kDecodedFill));
    // The counters are kept per layer group; there is one here.
    EXPECT_EQ(storage.migrationOpPages(MigrationOp::kEncodeLow, LayerGroupId{0}),
        storage.migrationOpPages(MigrationOp::kEncodeLow));
    // Two of the moves were between the two GPU levels: neither an offload nor an onboard.
    EXPECT_EQ(storage.deviceLevelMoves().demotedPages, 1U);
    EXPECT_EQ(storage.deviceLevelMoves().promotedPages, 1U);
}

TEST(KvCacheManagerV2LevelTableTest, CrossPrecisionMovesAreRefusedBeforeAnythingMoves)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo});
    auto& storage = *f.storage;
    Sequence sequence;
    f.write(sequence, 1, 3)->close();
    auto const take = [&](int block) -> SharedPtr<Page>
    {
        // The reference first: the eviction queue may hold the only one to an unreferenced page.
        SharedPtr<Page> shared = f.page(sequence, block)->sharedFromThis();
        storage.excludeFromEviction(*shared);
        return shared;
    };
    auto const highPage = take(0);
    auto const lowPage = take(1);
    auto const hotPage = take(2);
    storage.batchedMigrate(f.at(Lv::kHostHi), {highPage}, {});
    storage.batchedMigrate(f.at(Lv::kGpuLo), {lowPage}, {});
    auto const before = f.ops();
    std::vector<SlotCount> freeBefore;
    for (CacheLevel level{0}; level < storage.numCacheLevels(); ++level)
    {
        freeBefore.push_back(f.freeSlots(level));
    }
    SlotId const highSlot = highPage->slotId();
    SlotId const lowSlot = lowPage->slotId();
    // HIGH -> LOW and LOW -> HIGH below level 0, alone and in a batch with a page that could move.
    EXPECT_THROW(storage.batchedMigrate(f.at(Lv::kHostLo), {highPage}, {}), LogicError);
    EXPECT_THROW(storage.batchedMigrate(f.at(Lv::kGpuLo), {highPage}, {}), LogicError);
    EXPECT_THROW(storage.batchedMigrate(f.at(Lv::kHostHi), {lowPage}, {}), LogicError);
    EXPECT_THROW(storage.batchedMigrate(f.at(Lv::kHostLo), {hotPage, highPage}, {}), LogicError);
    EXPECT_THROW(storage.batchedMigrate(f.at(Lv::kHostHi), {hotPage, lowPage}, {}), LogicError);
    EXPECT_THROW(storage.copySlotData(LevelTableFixture::kLifeCycle, f.at(Lv::kHostLo), f.at(Lv::kHostHi), SlotId{0},
                     highSlot, f.cuStream()),
        LogicError);
    EXPECT_EQ(highPage->cacheLevel, f.at(Lv::kHostHi));
    EXPECT_EQ(highPage->slotId(), highSlot);
    EXPECT_EQ(lowPage->cacheLevel, f.at(Lv::kGpuLo));
    EXPECT_EQ(lowPage->slotId(), lowSlot);
    EXPECT_EQ(hotPage->cacheLevel, kHotLevel);
    for (CacheLevel level{0}; level < storage.numCacheLevels(); ++level)
    {
        EXPECT_EQ(f.freeSlots(level), freeBefore[toSizeT(level)]) << level.value();
    }
    EXPECT_EQ(f.opsSince(before), (Ops{}));
    // The pages are still whole and still move where they can.
    EXPECT_TRUE(f.storedPageIsIntact(sequence, 0));
    EXPECT_TRUE(f.storedPageIsIntact(sequence, 1));
    storage.batchedMigrate(f.at(Lv::kHostLo), {lowPage}, {});
    EXPECT_EQ(lowPage->cacheLevel, f.at(Lv::kHostLo));
    for (auto const& p : {highPage, lowPage, hotPage})
    {
        storage.scheduleForEviction(*p);
    }
}

// ---------------------------------------------------------------------------
// The path of a page under memory pressure
// ---------------------------------------------------------------------------

TEST(KvCacheManagerV2LevelTableTest, PressureKeepsPrecisionByDefault)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo});
    auto& storage = *f.storage;
    int const hostHi = f.at(Lv::kHostHi).value();
    int const gpuLo = f.at(Lv::kGpuLo).value();
    int const hostLo = f.at(Lv::kHostLo).value();
    // Level 0 -> host.hi: the pages stay in high precision; the two LOW levels are not touched.
    Sequence high;
    f.write(high, 1, 3)->close();
    auto const lowFree = f.freeSlots(f.at(Lv::kGpuLo));
    auto const hostLoFree = f.freeSlots(f.at(Lv::kHostLo));
    auto before = f.ops();
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(high), (std::vector<int>{hostHi, hostHi, hostHi}));
    EXPECT_EQ(f.opsSince(before), (Ops{0, 3, 0, 0, 0}));
    EXPECT_EQ(f.freeSlots(f.at(Lv::kGpuLo)), lowFree);
    EXPECT_EQ(f.freeSlots(f.at(Lv::kHostLo)), hostLoFree);
    EXPECT_EQ(f.codec->encodedPages, 0U);
    for (int block = 0; block < 3; ++block)
    {
        EXPECT_TRUE(f.storedPageIsIntact(high, block)) << block;
    }
    // Pages a request put into gpu.lo fall into host.lo by a plain copy, past host.hi.
    Sequence low;
    auto writer = f.write(low, 2, 4);
    EXPECT_EQ(writer->moveCommittedPagesToReadInPlaceLevel(), 4);
    writer->close();
    EXPECT_EQ(f.levelsOf(low), (std::vector<int>{gpuLo, gpuLo, gpuLo, gpuLo}));
    before = f.ops();
    auto const hostHiFree = f.freeSlots(f.at(Lv::kHostHi));
    f.pressure(f.at(Lv::kGpuLo));
    EXPECT_EQ(f.levelsOf(low), (std::vector<int>{hostLo, hostLo, hostLo, hostLo}));
    EXPECT_EQ(f.opsSince(before), (Ops{4, 0, 0, 0, 0}));
    EXPECT_EQ(f.freeSlots(f.at(Lv::kHostHi)), hostHiFree);
    EXPECT_EQ(f.codec->encodedPages, 4U) << "encoded once, when the request moved them";
    for (int block = 0; block < 4; ++block)
    {
        EXPECT_TRUE(f.storedPageIsIntact(low, block)) << block;
    }
    // Both host levels end their chains: pressure there drops the unreferenced pages, each from its own level.
    f.pressure(f.at(Lv::kHostHi));
    EXPECT_EQ(f.levelsOf(high), (std::vector<int>{-1, -1, -1}));
    EXPECT_EQ(f.levelsOf(low), (std::vector<int>{hostLo, hostLo, hostLo, hostLo}));
    f.pressure(f.at(Lv::kHostLo));
    EXPECT_EQ(f.levelsOf(low), (std::vector<int>{-1, -1, -1, -1}));
}

TEST(KvCacheManagerV2LevelTableTest, PressureDemotesFirstWhenAsked)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // "Demote first" is a method's cell now: level 0 -> gpu.lo under pressure (everyCell writes it for this
    // preference; the preference alone is refused, see ConfigValidatesThePrecisionListAndTheRoutes).
    std::vector<Lv> const four{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
    LevelTableFixture f(four, everyCell(four, HotPressurePreference::DEMOTE_FIRST));
    int const gpuLo = f.at(Lv::kGpuLo).value();
    int const hostLo = f.at(Lv::kHostLo).value();
    EXPECT_EQ(f.storage->evictionSuccessor(kHotLevel), f.at(Lv::kGpuLo));
    Sequence sequence;
    f.write(sequence, 1, 3)->close();
    auto const hostHiFree = f.freeSlots(f.at(Lv::kHostHi));
    auto before = f.ops();
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{gpuLo, gpuLo, gpuLo}));
    EXPECT_EQ(f.opsSince(before), (Ops{0, 0, 3, 0, 0}));
    before = f.ops();
    f.pressure(f.at(Lv::kGpuLo));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{hostLo, hostLo, hostLo}));
    EXPECT_EQ(f.opsSince(before), (Ops{3, 0, 0, 0, 0}));
    EXPECT_EQ(f.codec->encodedPages, 3U) << "converted once";
    EXPECT_EQ(f.freeSlots(f.at(Lv::kHostHi)), hostHiFree) << "host.hi is not reached by pressure";
    // The move between the two GPU levels was a demotion, not an offload.
    EXPECT_EQ(f.storage->deviceLevelMoves().demotedPages, 3U);
    // Back up: to gpu.lo by a plain copy, read there.
    auto reader = f.read(sequence);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{gpuLo, gpuLo, gpuLo}));
    EXPECT_EQ(f.codec->decodedPages, 0U);
    reader->close();
}

TEST(KvCacheManagerV2LevelTableTest, UserRouteOverridesTheGeneratedRule)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Level 0 straight into host.lo; what a request put into gpu.lo is dropped under pressure there.
    // The successor list alone cannot send level 0 into a LOW level: that pressure cell lowers a precision, so a
    // method defines it.
    std::vector<Lv> const four{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
    {
        auto refused = makeLevelTableConfig(four);
        refused.levelRoutes = transferMethodCells(four);
        refused.levelRoutes->successor
            = {3, LevelRouteConfig::kNone, LevelRouteConfig::kGenerated, LevelRouteConfig::kGenerated};
        EXPECT_THROW(refused.validate(), std::invalid_argument);
    }
    LevelTableFixture f(four,
        everyCellBut(four, {{0, 2, TransitionKind::kAlgorithm}, {0, 3, TransitionKind::kBoth}, {1, 3, TransitionKind::kAlgorithm}}));
    auto& storage = *f.storage;
    int const hostLo = f.at(Lv::kHostLo).value();
    EXPECT_EQ(storage.evictionSuccessor(kHotLevel), f.at(Lv::kHostLo));
    EXPECT_FALSE(storage.evictionSuccessor(f.at(Lv::kGpuLo)).has_value());
    EXPECT_TRUE(storage.isEvictionChainTail(f.at(Lv::kGpuLo)));
    Sequence sequence;
    f.write(sequence, 1, 3)->close();
    auto const gpuLoFree = f.freeSlots(f.at(Lv::kGpuLo));
    auto const hostHiFree = f.freeSlots(f.at(Lv::kHostHi));
    auto const before = f.ops();
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{hostLo, hostLo, hostLo}));
    EXPECT_EQ(f.opsSince(before), (Ops{0, 0, 3, 0, 0})) << "encoded straight into the host level";
    EXPECT_EQ(f.freeSlots(f.at(Lv::kGpuLo)), gpuLoFree);
    EXPECT_EQ(f.freeSlots(f.at(Lv::kHostHi)), hostHiFree);
    for (int block = 0; block < 3; ++block)
    {
        EXPECT_TRUE(f.storedPageIsIntact(sequence, block)) << block;
    }
    Sequence moved;
    auto writer = f.write(moved, 2, 2);
    EXPECT_EQ(writer->moveCommittedPagesToReadInPlaceLevel(), 2);
    writer->close();
    f.pressure(f.at(Lv::kGpuLo));
    EXPECT_EQ(f.levelsOf(moved), (std::vector<int>{-1, -1})) << "gpu.lo was told to drop";
}

// ---------------------------------------------------------------------------
// Where pages go when a request resumes
// ---------------------------------------------------------------------------

// The case the level table exists for: a request keeps its first blocks in high precision and moves the rest to
// the low GPU level. Under pressure the high pages go to the HIGH host level losslessly and the low pages to the
// LOW host level unchanged. A later request gets the high pages back at level 0, byte for byte, and reads the
// low pages at the low GPU level, with no decode and no second encode.
TEST(KvCacheManagerV2LevelTableTest, HighPagesResumeAtLevel0AndLowPagesAtTheLowGpuLevel)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo});
    auto& storage = *f.storage;
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    int const gpuLo = f.at(Lv::kGpuLo).value();
    int const hostHi = f.at(Lv::kHostHi).value();
    int const hostLo = f.at(Lv::kHostLo).value();
    constexpr int kBlocks = 6;
    constexpr int kKeptBlocks = 2;
    Sequence sequence;
    auto writer = f.write(sequence, 1, kBlocks);
    EXPECT_EQ(
        writer->moveCommittedPagesToReadInPlaceLevel(kKeptBlocks * f.manager->tokensPerBlock()), kBlocks - kKeptBlocks);
    writer->close();
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, 0, gpuLo, gpuLo, gpuLo, gpuLo}));

    f.pressure(kHotLevel);
    f.pressure(f.at(Lv::kGpuLo));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{hostHi, hostHi, hostLo, hostLo, hostLo, hostLo}));
    for (int block = 0; block < kBlocks; ++block)
    {
        EXPECT_TRUE(f.storedPageIsIntact(sequence, block)) << block;
    }
    EXPECT_EQ(f.ops(), (Ops{4, 2, 4, 0, 0}));

    auto const before = f.ops();
    auto reader = f.read(sequence);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, 0, gpuLo, gpuLo, gpuLo, gpuLo}));
    EXPECT_EQ(f.opsSince(before), (Ops{4, 0, 0, 2, 0})) << "unpack the high pages, copy the low pages";
    EXPECT_EQ(f.codec->encodedPages, 4U);
    EXPECT_EQ(f.codec->decodedPages, 0U);
    auto const inPlace = reader->getInPlacePageIndices(lifeCycle);
    for (int block = 0; block < kBlocks; ++block)
    {
        SCOPED_TRACE(block);
        int const hotIndex = reader->getBasePageIndices(lifeCycle)[block];
        if (block < kKeptBlocks)
        {
            EXPECT_EQ(inPlace[block], kBadPageIndex.value());
            ASSERT_NE(hotIndex, kBadPageIndex.value());
            EXPECT_TRUE(LevelTableFixture::holds(
                f.slotBytes(kHotLevel, SlotId{hotIndex}), sequence.pattern(block), kPageBytes, 0));
        }
        else
        {
            EXPECT_EQ(hotIndex, kBadPageIndex.value());
            ASSERT_NE(inPlace[block], kBadPageIndex.value());
            EXPECT_TRUE(LevelTableFixture::holds(
                f.slotBytes(f.at(Lv::kGpuLo), SlotId{inPlace[block]}), sequence.pattern(block), kPageBytes / 2, 0));
        }
    }
    // Offloads and onboards are the moves between the GPU and the host; the four demotions are counted apart.
    EXPECT_EQ(storage.deviceLevelMoves().demotedPages, 4U);
    EXPECT_EQ(storage.deviceLevelMoves().promotedPages, 0U);
    reader->close();
}

TEST(KvCacheManagerV2LevelTableTest, SixLevelsRoundTripBothChains)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo});
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    int const gpuLo = f.at(Lv::kGpuLo).value();
    int const diskHi = f.at(Lv::kDiskHi).value();
    int const diskLo = f.at(Lv::kDiskLo).value();
    Sequence sequence;
    auto writer = f.write(sequence, 1, 4);
    EXPECT_EQ(writer->moveCommittedPagesToReadInPlaceLevel(2 * f.manager->tokensPerBlock()), 2);
    writer->close();
    // Down the two chains, to the two disk levels.
    f.pressure(kHotLevel);
    f.pressure(f.at(Lv::kGpuLo));
    f.pressure(f.at(Lv::kHostHi));
    f.pressure(f.at(Lv::kHostLo));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{diskHi, diskHi, diskLo, diskLo}));
    EXPECT_EQ(f.ops(), (Ops{2 + 2 + 2, 2, 2, 0, 0}));
    // And back: disk.hi -> level 0 (unpacked through the staging buffer), disk.lo -> gpu.lo (plain copy).
    auto const before = f.ops();
    auto reader = f.read(sequence);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, 0, gpuLo, gpuLo}));
    EXPECT_EQ(f.opsSince(before), (Ops{2, 0, 0, 2, 0}));
    EXPECT_EQ(f.codec->decodedPages, 0U);
    auto const inPlace = reader->getInPlacePageIndices(lifeCycle);
    for (int block = 0; block < 2; ++block)
    {
        EXPECT_TRUE(LevelTableFixture::holds(
            f.slotBytes(kHotLevel, SlotId{reader->getBasePageIndices(lifeCycle)[block]}), sequence.pattern(block),
            kPageBytes, 0))
            << block;
    }
    for (int block = 2; block < 4; ++block)
    {
        ASSERT_NE(inPlace[block], kBadPageIndex.value());
        EXPECT_TRUE(LevelTableFixture::holds(
            f.slotBytes(f.at(Lv::kGpuLo), SlotId{inPlace[block]}), sequence.pattern(block), kPageBytes / 2, 0))
            << block;
    }
    reader->close();
}

// No fallback: gpu.lo is a device level managed by itself. A low page that comes back and finds no room there is
// NOT decoded into level 0: the level makes what room its own unused pages give, and when that is not enough the
// lock fails as a level-0 shortage fails (resume answers false, nothing moved), and succeeds once there is room.
TEST(KvCacheManagerV2LevelTableTest, LowPagesAreNotDecodedIntoLevel0WhenTheLowGpuLevelHasNoRoom)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo},
        std::nullopt, [](KVCacheManagerConfig& config)
        {
            GpuCacheTierConfig small{2UL << 20};
            small.readInPlace = true;
            config.cacheTiers[1] = small;
        });
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLoLevel = f.at(Lv::kGpuLo);
    int const gpuLo = gpuLoLevel.value();
    int const hostLo = f.at(Lv::kHostLo).value();
    int const lowSlots = static_cast<int>(f.totalSlots(gpuLoLevel));
    ASSERT_GE(lowSlots, 3);
    ASSERT_LE(lowSlots, 6);
    // A sequence of `lowSlots` blocks, moved to gpu.lo by its request and pushed on to host.lo.
    Sequence sequence;
    auto writer = f.write(sequence, 1, lowSlots);
    EXPECT_EQ(writer->moveCommittedPagesToReadInPlaceLevel(), lowSlots);
    writer->close();
    f.pressure(gpuLoLevel);
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(static_cast<size_t>(lowSlots), hostLo));
    // Another request, still running, reads all but two slots of gpu.lo in place: they are locked there.
    Sequence other;
    auto holder = f.write(other, 2, lowSlots - 2);
    EXPECT_EQ(holder->moveCommittedPagesToReadInPlaceLevel(), lowSlots - 2);
    ASSERT_EQ(f.freeSlots(gpuLoLevel), 2);

    // The reuse needs `lowSlots` slots of gpu.lo and two are free: the resume fails. Nothing was decoded, nothing
    // moved into level 0, and the pages are where they were (the matrix does have host.lo -> level 0 as a return
    // cell here: it is taken only by a page that cannot be read in gpu.lo, never for want of room).
    auto const before = f.ops();
    auto const hotFree = f.freeSlots(kHotLevel);
    auto reader = f.manager->createKvCache({}, toSpan(sequence.tokens), f.nextRequestId++);
    EXPECT_EQ(reader->numCommittedTokens(), static_cast<int>(sequence.tokens.size()));
    EXPECT_FALSE(reader->resume(f.cuStream()));
    EXPECT_FALSE(reader->isActive());
    EXPECT_EQ(f.opsSince(before)[static_cast<size_t>(MigrationOp::kDecodeLow)], 0U);
    EXPECT_EQ(f.codec->decodedPages, 0U);
    EXPECT_EQ(f.freeSlots(kHotLevel), hotFree);
    auto const stuck = f.levelsOf(sequence);
    EXPECT_EQ(std::count(stuck.begin(), stuck.end(), 0), 0);
    EXPECT_EQ(f.storage->movedPages(f.at(Lv::kHostLo), kHotLevel, lifeCycle, MoveCause::kReturn), 0U);
    // The running request was not disturbed.
    EXPECT_EQ(f.levelsOf(other), std::vector<int>(static_cast<size_t>(lowSlots - 2), gpuLo));
    // Once the other request is gone its pages are unused, gpu.lo evicts them along its own chain (to host.lo),
    // and the same resume succeeds: every page by a plain copy, read in place.
    holder->close();
    ASSERT_TRUE(reader->resume(f.cuStream()));
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(static_cast<size_t>(lowSlots), gpuLo));
    EXPECT_EQ(f.codec->decodedPages, 0U);
    auto const inPlace = reader->getInPlacePageIndices(lifeCycle);
    for (int block = 0; block < lowSlots; ++block)
    {
        SCOPED_TRACE(block);
        EXPECT_EQ(reader->getBasePageIndices(lifeCycle)[block], kBadPageIndex.value());
        ASSERT_NE(inPlace[block], kBadPageIndex.value());
        EXPECT_TRUE(LevelTableFixture::holds(
            f.slotBytes(gpuLoLevel, SlotId{inPlace[block]}), sequence.pattern(block), kPageBytes / 2, 0));
    }
    reader->close();
}

// Several running requests share committed pages. One of them alone cannot move a page the other still reads at
// level 0; called together, the page moves once and both go on reading it at the low GPU level.
TEST(KvCacheManagerV2LevelTableTest, RequestsThatSharePagesMoveThemTogether)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo}, std::nullopt,
        [](KVCacheManagerConfig& config)
        {
            GpuCacheTierConfig small{2UL << 20};
            small.readInPlace = true;
            config.cacheTiers[1] = small;
        });
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLoLevel = f.at(Lv::kGpuLo);
    int const gpuLo = gpuLoLevel.value();
    int const lowSlots = static_cast<int>(f.totalSlots(gpuLoLevel));
    ASSERT_GE(lowSlots, 3);
    ASSERT_LE(lowSlots, 6);
    Sequence sequence;
    auto writer = f.write(sequence, 1, 2);
    auto reader = f.read(sequence);
    // Alone: both pages stay, and the call says why.
    auto const alone = writer->moveCommittedPagesToReadInPlaceLevelDetailed();
    EXPECT_EQ(alone.moved, 0);
    EXPECT_EQ(alone.lockedByOthers, 2);
    EXPECT_EQ(alone.noRoom, 0);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, 0}));
    EXPECT_NE(writer->getBasePageIndices(lifeCycle)[0], kBadPageIndex.value());
    // Together: each page is converted once and both requests read it where it went.
    auto const together = KvCache::moveCommittedPagesToReadInPlaceLevel({writer.get(), reader.get()});
    ASSERT_EQ(together.size(), 2U);
    for (auto const& move : together)
    {
        EXPECT_EQ(move.moved, 2);
        EXPECT_EQ(move.lockedByOthers, 0);
        EXPECT_EQ(move.noRoom, 0);
    }
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{gpuLo, gpuLo}));
    EXPECT_EQ(f.codec->encodedPages, 2U);
    for (auto const& request : {writer, reader})
    {
        auto const inPlace = request->getInPlacePageIndices(lifeCycle);
        for (int block = 0; block < 2; ++block)
        {
            EXPECT_EQ(request->getBasePageIndices(lifeCycle)[block], kBadPageIndex.value()) << block;
            ASSERT_EQ(inPlace[block], slotIdToPageIndexValue(f.page(sequence, block)->slotId())) << block;
            EXPECT_TRUE(LevelTableFixture::holds(
                f.slotBytes(gpuLoLevel, SlotId{inPlace[block]}), sequence.pattern(block), kPageBytes / 2, 0))
                << block;
        }
    }
    // A third request has more committed pages than gpu.lo has room for (two slots are locked): the move takes
    // what fits, block by block in order, and says how many stayed (it was all or nothing before).
    Sequence other;
    auto third = f.write(other, 2, lowSlots);
    auto const full = third->moveCommittedPagesToReadInPlaceLevelDetailed();
    EXPECT_EQ(full.moved, lowSlots - 2);
    EXPECT_EQ(full.lockedByOthers, 0);
    EXPECT_EQ(full.noRoom, 2);
    std::vector<int> expectedLevels(static_cast<size_t>(lowSlots), gpuLo);
    expectedLevels[static_cast<size_t>(lowSlots) - 1] = 0;
    expectedLevels[static_cast<size_t>(lowSlots) - 2] = 0;
    EXPECT_EQ(f.levelsOf(other), expectedLevels);
    EXPECT_EQ(third->getBasePageIndices(lifeCycle)[0], kBadPageIndex.value());
    EXPECT_NE(third->getBasePageIndices(lifeCycle)[lowSlots - 1], kBadPageIndex.value());
    third->close();
    reader->close();
    writer->close();
}

// The longest sequence the pools hold: level 0 alone as before, or, told how many blocks a request keeps at level
// 0, level 0 for those and the low GPU level for the rest.
TEST(KvCacheManagerV2LevelTableTest, SequenceLengthClampCountsBothGpuLevels)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo});
    auto& manager = *f.manager;
    int const tokensPerBlock = manager.tokensPerBlock();
    int const hot = static_cast<int>(f.totalSlots(kHotLevel));
    int const low = static_cast<int>(f.totalSlots(f.at(Lv::kGpuLo)));
    ASSERT_GE(hot, 4);
    ASSERT_GT(low, 0);
    constexpr int kNoLimit = 1 << 20;
    EXPECT_TRUE(f.storage->isReadInPlaceLifeCycle(LevelTableFixture::kLifeCycle));
    EXPECT_EQ(manager.clampMaxSeqLenForMem(1, kNoLimit), hot * tokensPerBlock);
    EXPECT_EQ(manager.clampMaxSeqLenForMem(1, kNoLimit, 2), (2 + low) * tokensPerBlock);
    EXPECT_EQ(manager.clampMaxSeqLenForMem(1, kNoLimit, 0), low * tokensPerBlock);
    // Asked to keep more blocks at level 0 than it has: level 0 is the bound again.
    EXPECT_EQ(manager.clampMaxSeqLenForMem(1, kNoLimit, hot + low + 1), hot * tokensPerBlock);
    // A batch of three: the two other requests hold one block each, at level 0.
    EXPECT_EQ(manager.clampMaxSeqLenForMem(3, kNoLimit), (hot - 2) * tokensPerBlock);
    EXPECT_EQ(manager.clampMaxSeqLenForMem(3, kNoLimit, 2), (2 + low) * tokensPerBlock);
    EXPECT_EQ(manager.clampMaxSeqLenForMem(3, kNoLimit, 0), (low - 2) * tokensPerBlock);
    EXPECT_EQ(manager.clampMaxSeqLenForMem(1, 10, 2), 10);
    // Without a read-in-place level the argument changes nothing.
    LevelTableFixture plain({Lv::kGpuHi, Lv::kHostHi});
    EXPECT_FALSE(plain.storage->isReadInPlaceLifeCycle(LevelTableFixture::kLifeCycle));
    EXPECT_EQ(plain.manager->clampMaxSeqLenForMem(1, kNoLimit, 2), plain.manager->clampMaxSeqLenForMem(1, kNoLimit));
}

TEST(KvCacheManagerV2LevelTableTest, PrefetchSkipsPagesOfTheOtherPrecision)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo});
    int const gpuLo = f.at(Lv::kGpuLo).value();
    int const hostHi = f.at(Lv::kHostHi).value();
    Sequence sequence;
    auto writer = f.write(sequence, 1, 4);
    EXPECT_EQ(writer->moveCommittedPagesToReadInPlaceLevel(2 * f.manager->tokensPerBlock()), 2);
    writer->close();
    f.pressure(kHotLevel);
    f.pressure(f.at(Lv::kGpuLo));
    // Prefetch to gpu.lo (cache level 1): the low pages come up, the high pages cannot be stored there and stay.
    EXPECT_TRUE(f.manager->prefetchReuse({}, toSpan(sequence.tokens), f.at(Lv::kGpuLo), /*knownNoDigest=*/true));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{hostHi, hostHi, gpuLo, gpuLo}));
    // Prefetch to level 0 takes every page, each by its own conversion.
    auto const before = f.ops();
    EXPECT_TRUE(f.manager->prefetchReuse({}, toSpan(sequence.tokens), kHotLevel, /*knownNoDigest=*/true));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, 0, 0, 0}));
    EXPECT_EQ(f.opsSince(before), (Ops{0, 0, 0, 2, 2}));
}

// ---------------------------------------------------------------------------
// Statistics, kept disk copies, resize
// ---------------------------------------------------------------------------

TEST(KvCacheManagerV2LevelTableTest, OffloadAndOnboardAreCountedWhenAPageLeavesOrEntersTheGpu)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Chain 0 -> gpu.lo -> host.lo, with a small gpu.lo so that requests overflow it.
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo}, std::nullopt,
        [](KVCacheManagerConfig& config)
        {
            GpuCacheTierConfig small{2UL << 20};
            small.readInPlace = true;
            config.cacheTiers[1] = small;
            config.enableStats = true;
        });
    auto& manager = *f.manager;
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    int const hostLo = f.at(Lv::kHostLo).value();
    int const lowSlots = static_cast<int>(f.totalSlots(gpuLo));
    ASSERT_EQ(f.totalSlots(kHotLevel), 8);
    ASSERT_GE(lowSlots, 4);
    ASSERT_LE(lowSlots, 6);
    auto const take = [&]()
    {
        auto stats = manager.getAndResetIterationStats();
        auto const it = stats.find(lifeCycle);
        return it == stats.end() ? KVCacheIterationStatsDelta{} : it->second.copy();
    };
    constexpr int64_t kLowBytes = static_cast<int64_t>(kPageBytes / 2);

    Sequence first;
    f.write(first, 1, 6)->close();
    static_cast<void>(take());
    // The second request needs six of the eight hot slots: four pages of the first are converted into gpu.lo.
    // They are still on the GPU, so nothing was offloaded.
    Sequence second;
    auto secondWriter = f.write(second, 2, 6);
    auto stats = take();
    EXPECT_EQ(stats.iterOffloadBlocks, 0) << "level 0 -> gpu.lo stays on the GPU";
    EXPECT_EQ(stats.iterOffloadBytes, 0);
    EXPECT_EQ(f.storage->deviceLevelMoves().demotedPages, 4U);
    secondWriter->close();
    // The third request pushes six more pages out of level 0. gpu.lo holds four of its `lowSlots`; what does not
    // fit there any more leaves the GPU for host.lo, as low pages.
    Sequence third;
    auto thirdWriter = f.write(third, 3, 6);
    stats = take();
    EXPECT_EQ(stats.iterOffloadBlocks, 10 - lowSlots);
    EXPECT_EQ(stats.iterOffloadBytes, stats.iterOffloadBlocks * kLowBytes);
    EXPECT_EQ(stats.iterOnboardBlocks, 0);
    thirdWriter->close();
    static_cast<void>(take());
    // A reader of as many blocks of the first sequence as gpu.lo has slots (a longer reuse does not fit: nothing
    // is decoded into level 0 for want of room). Its pages on the host enter the GPU again, into gpu.lo, which
    // makes room with its own unused pages. Each is one onboard of a low page; none is a new block copied in
    // level 0.
    int const reused = std::min(lowSlots, 6);
    auto const levelsBefore = f.levelsOf(first);
    int64_t const onHost = std::count(levelsBefore.begin(), levelsBefore.begin() + reused, hostLo);
    ASSERT_GT(onHost, 0);
    std::vector<TokenIdExt> const prefix(first.tokens.begin(), first.tokens.begin() + reused * manager.tokensPerBlock());
    auto reader = manager.createKvCache({}, toSpan(prefix), f.nextRequestId++);
    ASSERT_TRUE(reader->resume(f.cuStream()));
    stats = take();
    EXPECT_EQ(stats.iterOnboardBlocks, onHost);
    EXPECT_EQ(stats.iterOnboardBytes, onHost * kLowBytes);
    EXPECT_EQ(stats.iterIntraDeviceCopyBlocks, 0);
    auto const levelsAfter = f.levelsOf(first);
    for (int block = 0; block < reused; ++block)
    {
        EXPECT_EQ(levelsAfter[static_cast<size_t>(block)], gpuLo.value()) << block;
    }
    EXPECT_EQ(f.codec->decodedPages, 0U);
    reader->close();
}

TEST(KvCacheManagerV2LevelTableTest, KeptDiskCopyOfTheOtherPrecisionIsReleased)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kDiskHi}, std::nullopt,
        [](KVCacheManagerConfig& config)
        { std::get<DiskCacheTierConfig>(config.cacheTiers[3]).keepCopyAfterRestore = true; });
    auto& storage = *f.storage;
    CacheLevel const diskHi = f.at(Lv::kDiskHi);
    Sequence sequence;
    f.write(sequence, 1, 2)->close();
    f.pressure(kHotLevel);
    f.pressure(f.at(Lv::kHostHi));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{diskHi.value(), diskHi.value()}));
    // Restored to level 0, each page keeps its disk copy for its next eviction into disk.hi.
    auto reader = f.read(sequence);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, 0}));
    EXPECT_EQ(storage.numRetainedCopies(diskHi), 2);
    // The request moves block 1 to the low GPU level. It is a low page from now on and can never take the
    // high-precision copy back: the copy is released. Block 0 stays high and keeps its copy.
    auto const reclaimedBefore = storage.diskCopyCounters().reclaimed;
    EXPECT_EQ(reader->moveCommittedPagesToReadInPlaceLevel(f.manager->tokensPerBlock()), 1);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, f.at(Lv::kGpuLo).value()}));
    EXPECT_EQ(storage.numRetainedCopies(diskHi), 1);
    EXPECT_EQ(storage.diskCopyCounters().reclaimed, reclaimedBefore + 1);
    reader->close();
}

SharedPtr<CommittedPage> makeCommittedPage(KvCacheManager& manager, StorageManager& storage, CacheLevel level,
    Slot& slot, LifeCycleId lifeCycle, int tokenBase)
{
    RootBlock& root = manager.radixTree().addOrGetExisting({});
    std::vector<TokenIdExt> tokens;
    for (int token = 0; token < manager.tokensPerBlock(); ++token)
    {
        tokens.emplace_back(TokenId{tokenBase + token});
    }
    auto block = addOrGetExistingBlock(&root, std::move(tokens), /*knownNoDigest=*/true);
    auto page = makeShared<CommittedPage>(
        &storage, block, lifeCycle, level, static_cast<int>(block->tokens.size()), kPriorityDefault);
    page->setSlot(slot);
    block->storage[lifeCycle] = page.get();
    storage.scheduleForEviction(*page);
    return page;
}

// Two layer groups with pool groups of their own at every level. One of them skips the low GPU level: it gets no
// slots there, the other group gets the whole level, the other levels are sized as without the option, and under
// pressure its pages go from level 0 straight to the host while the other group's pages stop at the low GPU level.
TEST(KvCacheManagerV2LevelTableTest, SkippedLayerGroupHasNoSlotsAndItsPagesPassTheLevelBy)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto const makeManager = [](std::vector<std::vector<int>> skipped)
    {
        KVCacheManagerConfig config;
        config.tokensPerBlock = 4;
        config.cacheTiers.emplace_back(GpuCacheTierConfig{16UL << 20});
        GpuCacheTierConfig low{8UL << 20};
        low.readInPlace = true;
        config.cacheTiers.emplace_back(low);
        config.cacheTiers.emplace_back(HostCacheTierConfig{32UL << 20});
        config.cacheTierPrecisions = {kHigh, kLow, kLow};
        // Pressure on level 0 goes into gpu.lo here (the cells of "every cell").
        config.levelRoutes = everyCell({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo});
        config.cacheTierSkippedLayerGroups = std::move(skipped);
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
            pages.push_back(makeCommittedPage(*manager, storage, kHotLevel,
                hotSlots[lifeCycle][static_cast<size_t>(i)], lifeCycle, /*tokenBase=*/100 * i));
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
    EXPECT_EQ(storage.migrationOpPages(MigrationOp::kEncodeLow), 4U);
    EXPECT_EQ(storage.migrationOpPages(MigrationOp::kRawCopy), 0U);
    EXPECT_EQ(storage.migrationOpPages(MigrationOp::kRawCopy, skippedGroup), 0U);
    // The kept group goes on to the host from the low GPU level by a plain copy.
    pressure(gpuLo);
    EXPECT_EQ(pages[0]->cacheLevel, hostLo);
    EXPECT_EQ(pages[1]->cacheLevel, hostLo);
    EXPECT_EQ(storage.migrationOpPages(MigrationOp::kRawCopy, kept), 2U);
    EXPECT_EQ(storage.migrationOpPages(MigrationOp::kEncodeLow), 4U);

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

//! A LOW codec whose pages differ per life cycle (1 KiB and 2 KiB), so the LOW levels have two pool groups where
//! the HIGH levels, whose two life cycles pack to the same size, have one. It moves no bytes.
class TwoSizesColdPageCodec final : public IKvCacheColdPageCodec
{
public:
    bool configure(PoolGroupDesc const*, PoolGroupIndex) noexcept override
    {
        return true;
    }

    size_t queryColdPageBytes(LayerGroupId layerGroupId) const noexcept override
    {
        return layerGroupId == LayerGroupId{0} ? 1024 : layerGroupId == LayerGroupId{1} ? 2048 : 0;
    }

    PageIndexLocation queryPageIndexLocation(LayerGroupId) const noexcept override
    {
        return PageIndexLocation::kHost;
    }

    bool encode(LayerGroupId, void*, PageIndexPair const*, size_t, cudaStream_t) noexcept override
    {
        return true;
    }

    bool decode(LayerGroupId, void const*, PageIndexPair const*, size_t, cudaStream_t) noexcept override
    {
        return true;
    }
};

// Two life cycles whose grouping differs between the precisions: every per-level table (pool groups, slot sizes,
// ratio lists) must come from the level's own layout, also in the code that runs whenever a request closes.
TEST(KvCacheManagerV2LevelTableTest, PoolGroupsAndTargetRatiosArePerPrecision)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{4 << 20});
    config.cacheTiers.emplace_back(HostCacheTierConfig{256 << 20});
    config.cacheTiers.emplace_back(HostCacheTierConfig{256 << 20});
    config.cacheTierPrecisions = {kHigh, kHigh, kLow};
    config.levelRoutes = everyCell({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo});
    for (int layerId = 0; layerId < 2; ++layerId)
    {
        AttentionLayerConfig layer;
        layer.layerId = layerId;
        layer.slidingWindowSize = layerId == 0 ? 128 : 256;
        layer.buffers.push_back(BufferConfig{"key", 4096, std::nullopt});
        config.layers.emplace_back(std::move(layer));
    }
    config.poolRebalance.targetRatioUpdateInterval = 1;
    config.poolRebalance.minSampledKvCaches = 1;
    config.poolRebalance.cooldownSecs = 0.0;
    auto manager = std::make_shared<KvCacheManager>(config, nullptr, std::make_unique<TwoSizesColdPageCodec>());
    auto& storage = manager->storage();
    CacheLevel const hostHi{1};
    CacheLevel const hostLo{2};
    ASSERT_EQ(storage.numLifeCycles(), LifeCycleId{2});
    // HIGH: the default codec packs both life cycles to 4 KiB, one pool group. LOW: two sizes, two pool groups.
    EXPECT_EQ(storage.numPoolGroups(hostHi), PoolGroupIndex{1});
    EXPECT_EQ(storage.numPoolGroups(hostLo), PoolGroupIndex{2});
    EXPECT_EQ(storage.getPoolGroupIndex(hostHi, LifeCycleId{0}), storage.getPoolGroupIndex(hostHi, LifeCycleId{1}));
    EXPECT_NE(storage.getPoolGroupIndex(hostLo, LifeCycleId{0}), storage.getPoolGroupIndex(hostLo, LifeCycleId{1}));
    EXPECT_EQ(storage.slotSize(hostHi, PoolGroupIndex{0}).at(PoolIndex{0}), 4096U);
    EXPECT_EQ(storage.slotSize(hostLo, storage.getPoolGroupIndex(hostLo, LifeCycleId{0})).at(PoolIndex{0}), 1024U);
    EXPECT_EQ(storage.slotSize(hostLo, storage.getPoolGroupIndex(hostLo, LifeCycleId{1})).at(PoolIndex{0}), 2048U);

    // Requests that reuse a prefix close: the cold target ratios are recomputed, one list per precision.
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    std::vector<TokenIdExt> tokens;
    for (int token = 0; token < 16; ++token)
    {
        tokens.emplace_back(TokenId{token});
    }
    for (int i = 0; i < 6; ++i)
    {
        auto request = manager->createKvCache({}, i == 0 ? TokenSpan{} : toSpan(tokens), i + 1);
        ASSERT_TRUE(request->resume(reinterpret_cast<CUstream>(stream)));
        ASSERT_TRUE(request->resize(static_cast<int>(tokens.size())));
        if (i == 0)
        {
            request->commit(toSpan(tokens));
        }
        request->close();
    }
    EXPECT_FALSE(manager->needAdjustment()) << "the auto-tuner is off with a level table";
    for (CacheLevel level : {hostHi, hostLo})
    {
        EXPECT_EQ(storage.getRatioList(level).size(), storage.numPoolGroups(level)) << level.value();
        ASSERT_TRUE(manager->resize(level, size_t{512} << 20)) << level.value();
        EXPECT_EQ(manager->getQuota(level), size_t{512} << 20) << level.value();
        EXPECT_EQ(storage.getRatioList(level).size(), storage.numPoolGroups(level)) << level.value();
    }
    // An explicit adjust() still works level by level, with each level's own target list.
    EXPECT_NO_THROW(manager->adjust());
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(KvCacheManagerV2LevelTableTest, ResizeAndTargetRatiosPerPrecision)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo}, std::nullopt,
        [](KVCacheManagerConfig& config)
        {
            config.poolRebalance.targetRatioUpdateInterval = 1;
            config.poolRebalance.minSampledKvCaches = 1;
            config.poolRebalance.cooldownSecs = 0.0;
        });
    auto& manager = *f.manager;
    auto& storage = *f.storage;
    // Requests close: the per-precision target ratios are recomputed on every close.
    Sequence sequence;
    f.write(sequence, 1, 3)->close();
    for (int i = 0; i < 4; ++i)
    {
        f.read(sequence)->close();
    }
    // First version: the auto-tuner is off with a level table.
    EXPECT_FALSE(manager.needAdjustment());
    for (Lv lv : {Lv::kHostHi, Lv::kHostLo})
    {
        CacheLevel const level = f.at(lv);
        EXPECT_EQ(storage.getRatioList(level).size(), storage.numPoolGroups(level));
        auto const before = f.totalSlots(level);
        ASSERT_TRUE(manager.resize(level, 2 * kLevelQuota)) << level.value();
        EXPECT_EQ(f.totalSlots(level), 2 * before) << level.value();
        EXPECT_EQ(f.pageBytes(level), lv == Lv::kHostHi ? kPageBytes : kPageBytes / 2);
    }
}

// Disk write-through with a level table: the early copy to disk is made when a page leaves the GPU (here from the
// low GPU level into the host level), into the disk level that host level's pages fall into, and the later
// eviction takes that copy instead of writing again.
// Parameterized only to run after every other test of this program: a disk tier with I/O threads switches
// asynchronous disk I/O on for the rest of the process.
class LevelTableWriteThroughTest : public ::testing::TestWithParam<int>
{
};

TEST_P(LevelTableWriteThroughTest, FiresWhenPagesLeaveTheGpu)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo, Lv::kDiskLo}, std::nullopt,
        [](KVCacheManagerConfig& config)
        {
            auto& disk = std::get<DiskCacheTierConfig>(config.cacheTiers[3]);
            disk.writeThrough = true;
            disk.numIoThreads = 2;
        });
    auto& storage = *f.storage;
    int const gpuLo = f.at(Lv::kGpuLo).value();
    int const hostLo = f.at(Lv::kHostLo).value();
    int const diskLo = f.at(Lv::kDiskLo).value();
    Sequence sequence;
    f.write(sequence, 1, 3)->close();
    // Level 0 -> gpu.lo: the pages are still on the GPU, nothing is written through.
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{gpuLo, gpuLo, gpuLo}));
    EXPECT_EQ(storage.diskCopyCounters().writeThroughPages, 0U);
    // gpu.lo -> host.lo: they leave the GPU; each also gets a copy at disk.lo, written in the background.
    f.pressure(f.at(Lv::kGpuLo));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{hostLo, hostLo, hostLo}));
    EXPECT_EQ(storage.diskCopyCounters().writeThroughPages, 3U);
    EXPECT_EQ(storage.numRetainedCopies(f.at(Lv::kDiskLo)), 3);
    // host.lo -> disk.lo: the copies are taken back, nothing is written a second time.
    f.pressure(f.at(Lv::kHostLo));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{diskLo, diskLo, diskLo}));
    EXPECT_EQ(storage.diskCopyCounters().reused, 3U);
    EXPECT_EQ(storage.numRetainedCopies(f.at(Lv::kDiskLo)), 0);
    // And they come back from the disk to the low GPU level as they were.
    auto reader = f.read(sequence);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{gpuLo, gpuLo, gpuLo}));
    for (int block = 0; block < 3; ++block)
    {
        EXPECT_TRUE(f.storedPageIsIntact(sequence, block)) << block;
    }
    EXPECT_EQ(f.codec->encodedPages, 3U);
    EXPECT_EQ(f.codec->decodedPages, 0U);
    reader->close();
}

// ---------------------------------------------------------------------------
// The transition matrix, the general transfer, hints, page information, counters
// ---------------------------------------------------------------------------

using Rows = std::vector<std::string>;

//! One string per source level: "." for the level itself, "-" for a forbidden cell, else "<kind>:<conversion>"
//! with P pressure, A algorithm, B both, R return, T pressure for a page that names the level as its target.
Rows render(TransitionMatrix const& matrix)
{
    static constexpr char const* kKinds[] = {"-", "P", "A", "B", "R", "T"};
    static constexpr char const* kOps[] = {"copy", "pack", "enc", "unpack", "dec", "none"};
    Rows rows;
    for (CacheLevel src{0}; src < matrix.numLevels(); ++src)
    {
        std::string row;
        for (CacheLevel dst{0}; dst < matrix.numLevels(); ++dst)
        {
            auto const entry = matrix.at(src, dst);
            row += dst == kHotLevel ? "" : " ";
            if (src == dst)
            {
                row += ".";
            }
            else if (entry.kind == TransitionKind::kForbidden)
            {
                row += "-";
            }
            else
            {
                row += std::string(kKinds[static_cast<int>(entry.kind)]) + ":" + kOps[static_cast<int>(entry.op)];
            }
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

//! The matrix of a level list; gpu.lo is read in place. Without precisions every level below level 0 has `label`.
TransitionMatrix matrixOf(std::vector<Lv> const& levels, LevelRouteConfig const& routes = {},
    bool withPrecisions = true, CachePrecision label = kHigh)
{
    std::vector<CacheTier> tiers;
    std::vector<CachePrecision> precisions;
    std::vector<CachePrecision> labels;
    std::vector<bool> readInPlace;
    for (Lv level : levels)
    {
        tiers.push_back(tierOf(level));
        if (withPrecisions)
        {
            precisions.push_back(precisionOf(level));
        }
        labels.push_back(label);
        readInPlace.push_back(level == Lv::kGpuLo);
    }
    return TransitionMatrix(tiers, precisions, labels, readInPlace, routes);
}

//! Routes with the cells of a method (or of a test) over the base default.
LevelRouteConfig routesOf(HotPressurePreference preference, std::vector<TransitionOverride> transitions = {})
{
    LevelRouteConfig routes;
    routes.hotPressure = preference;
    routes.transitions = std::move(transitions);
    return routes;
}

constexpr auto kKeep = HotPressurePreference::KEEP_PRECISION;
constexpr auto kDemote = HotPressurePreference::DEMOTE_FIRST;
constexpr auto kForbid = TransitionKind::kForbidden;
constexpr auto kByPressure = TransitionKind::kPressure;
constexpr auto kByAlgorithm = TransitionKind::kAlgorithm;
constexpr auto kByBoth = TransitionKind::kBoth;
constexpr auto kOnReturn = TransitionKind::kReturn;

//! The sentence a refused matrix fails with ("" when it is accepted).
std::string refusalOf(std::vector<Lv> const& levels, LevelRouteConfig const& routes = {})
{
    try
    {
        matrixOf(levels, routes);
    }
    catch (std::invalid_argument const& error)
    {
        return error.what();
    }
    return "";
}

// The base default of a level list (B1 to B4: today's engine for the built levels, never a precision change), and
// what a manager without a precision list does (main's tiers, unchanged).
TEST(KvCacheManagerV2TransitionTest, RulesTheBaseDefaultAndMainsTiers)
{
    // Main's tiers, no precision list. Traditional manager: chain gpu -> host -> disk, every return to level 0.
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi, Lv::kHostHi, Lv::kDiskHi}, {}, /*withPrecisions=*/false)),
        (Rows{". P:pack A:pack", "R:unpack . P:copy", "R:unpack A:copy ."}));
    // Main's cold page (no precision list, a codec: every level below level 0 is labelled LOW).
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi, Lv::kHostLo, Lv::kDiskLo}, {}, /*withPrecisions=*/false, kLow)),
        (Rows{". B:enc A:enc", "R:dec . P:copy", "R:dec A:copy ."}));
    // No precision list and a read-in-place GPU tier (the prototype's tiers): the window move may fill it.
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo}, {}, /*withPrecisions=*/false)),
        (Rows{". B:pack A:pack", "R:unpack . P:copy", "R:unpack R:copy ."}));

    // A precision list with only HIGH levels: the base default is main. lv0 -> lv2 -> lv4 by pressure, back to
    // lv0, prefetch lv4 -> lv2. Nothing else is defined.
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi, Lv::kHostHi})), (Rows{". P:pack", "R:unpack ."}));
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi, Lv::kHostHi, Lv::kDiskHi})),
        (Rows{". P:pack -", "R:unpack . P:copy", "R:unpack A:copy ."}));
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi})), (Rows{"."}));

    // A list with a LOW level is NOT valid with the base default alone: no cell changes a precision, so nothing
    // fills the LOW levels and nothing brings a page back from one without a read-in-place level. One sentence
    // that names the level.
    EXPECT_NE(refusalOf({Lv::kGpuHi, Lv::kHostLo}).find("cache level 1 has no return entry"), std::string::npos)
        << refusalOf({Lv::kGpuHi, Lv::kHostLo});
    EXPECT_NE(refusalOf({Lv::kGpuHi, Lv::kHostLo, Lv::kDiskLo}).find("has no return entry"), std::string::npos);
    for (auto const& levels : std::vector<std::vector<Lv>>{{Lv::kGpuHi, Lv::kGpuLo},
             {Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo}, {Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo},
             {Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo}})
    {
        EXPECT_NE(refusalOf(levels).find("cache level 1 is a low-precision GPU level that nothing fills"),
            std::string::npos)
            << nameOf(levels) << ": " << refusalOf(levels);
    }
    // The two switches of the first level-table build are gone: there is one rule.
    LevelRouteConfig oldRule;
    oldRule.definedCellsOnly = false;
    EXPECT_NE(refusalOf({Lv::kGpuHi, Lv::kHostHi}, oldRule).find("defined_cells_only=False is gone"), std::string::npos);
    LevelRouteConfig oldKeep;
    oldKeep.keepPrecisionFallsIntoGpuLow = true;
    EXPECT_NE(refusalOf({Lv::kGpuHi, Lv::kHostHi}, oldKeep).find("keep_precision_falls_into_gpu_low=True is gone"),
        std::string::npos);
}

// Each method = the base default + the cells it declares (FRAMEWORK 3.8, cell by cell). Nothing else is in the
// matrix: the generator writes no pressure cell out of level 0 into a LOW level and no decode return by itself.
TEST(KvCacheManagerV2TransitionTest, RulesMatricesOfTheMethods)
{
    std::vector<Lv> const two{Lv::kGpuHi, Lv::kGpuLo};
    std::vector<Lv> const lowHost{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo};
    std::vector<Lv> const four{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
    std::vector<Lv> const six{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo};
    std::vector<Lv> const coldTwo{Lv::kGpuHi, Lv::kHostLo};
    std::vector<Lv> const coldThree{Lv::kGpuHi, Lv::kHostLo, Lv::kDiskLo};
    std::vector<Lv> const noRequant{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo, Lv::kDiskLo};

    // Cold page offloading: lv0 -> lv3 by pressure (quantize), lv3 -> lv5, lv3 / lv5 decoded back into lv0.
    EXPECT_EQ(render(matrixOf(coldTwo, coldPageOffloadingCells(coldTwo))), (Rows{". P:enc", "R:dec ."}));
    EXPECT_EQ(render(matrixOf(coldThree, coldPageOffloadingCells(coldThree))),
        (Rows{". P:enc -", "R:dec . P:copy", "R:dec A:copy ."}));
    // Cold page without re-quantization: pressure quantizes into lv1; low pages return to lv1 by a plain copy;
    // the decode returns are the method's, for a page a request must still write.
    // Cold page without re-quantization (SCOPE item 25): no cell from a LOW level into gpu.hi.
    EXPECT_EQ(render(matrixOf(noRequant, noRequantColdPageCells(noRequant))),
        (Rows{". P:enc - -", "- . P:copy -", "- R:copy . P:copy", "- R:copy A:copy ."}));
    EXPECT_EQ(render(matrixOf(lowHost, noRequantColdPageCells(lowHost))),
        (Rows{". P:enc -", "- . P:copy", "- R:copy ."}));
    // The same pressure cell with the decode returns a method may still pass.
    EXPECT_EQ(render(matrixOf(noRequant, pressureWithDecodeReturnCells(noRequant))),
        (Rows{". P:enc - -", "R:dec . P:copy -", "R:dec R:copy . P:copy", "R:dec R:copy A:copy ."}));
    EXPECT_EQ(render(matrixOf(lowHost, pressureWithDecodeReturnCells(lowHost))),
        (Rows{". P:enc -", "R:dec . P:copy", "R:dec R:copy ."}));
    // Mixed precision (first N / last N) and hot / cold: the algorithm defines lv0 -> lv1. No pressure cell of
    // its own, lv1 -> lv0 is not defined, pressure never changes a precision.
    EXPECT_EQ(render(matrixOf(two, transferMethodCells(two))), (Rows{". A:enc", "- ."}));
    EXPECT_EQ(render(matrixOf(four, transferMethodCells(four))),
        (Rows{". A:enc P:pack -", "- . - P:copy", "R:unpack - . -", "- R:copy - ."}));
    EXPECT_EQ(render(matrixOf(six, transferMethodCells(six))),
        (Rows{". A:enc P:pack - - -", "- . - P:copy - -", "R:unpack - . - P:copy -", "- R:copy - . - P:copy",
            "R:unpack - A:copy - . -", "- R:copy - A:copy - ."}));
    // ... with a host that holds low precision only: gpu.hi has no deeper level of its precision and ENDS its
    // chain. Nothing is quantized by memory pressure.
    auto const lowHostMatrix = matrixOf(lowHost, transferMethodCells(lowHost));
    EXPECT_EQ(render(lowHostMatrix), (Rows{". A:enc -", "- . P:copy", "- R:copy ."}));
    EXPECT_FALSE(lowHostMatrix.pressureSuccessor(kHotLevel).has_value());
    // Hot / cold may also define lv1 -> lv0 (a block that became hot again is decoded: an algorithm cell may
    // decode), and an algorithm may declare a cell the pressure path uses (it becomes "both").
    EXPECT_EQ(render(matrixOf(four, routesOf(kKeep, {{0, 1, kByAlgorithm}, {1, 0, kByAlgorithm}, {0, 2, kByBoth}}))),
        (Rows{". A:enc B:pack -", "A:dec . - P:copy", "R:unpack - . -", "- R:copy - ."}));
    // A method's pressure cell replaces the base default's of its row (a row has one successor): with gpu.hi ->
    // host.lo under pressure, gpu.hi -> host.hi is no longer defined.
    EXPECT_EQ(render(matrixOf(four, routesOf(kKeep, {{0, 1, kByAlgorithm}, {0, 3, kByPressure}, {3, 0, kOnReturn}})))[0],
        ". A:enc - P:enc");

    // FAIL FAST, one sentence each.
    // A low GPU level that no behaviour fills (V7); a return cell alone does not fill it.
    EXPECT_NE(refusalOf(two).find("low-precision GPU level that nothing fills"), std::string::npos);
    EXPECT_NE(refusalOf(four, routesOf(kKeep, {{3, 1, kOnReturn}})).find("nothing fills"), std::string::npos);
    // A level whose pages could never be used again (V4): host.lo with its only way back taken away.
    EXPECT_NE(refusalOf(lowHost, routesOf(kKeep, {{0, 1, kByAlgorithm}, {2, 1, kForbid}})).find("cache level 2 has no return entry"),
        std::string::npos);
    // A cell with no conversion code (V2): declared, it fails with a sentence that says so.
    EXPECT_NE(refusalOf(four, routesOf(kKeep, {{0, 1, kByAlgorithm}, {2, 3, kByAlgorithm}})).find("does not exist yet"),
        std::string::npos);
    EXPECT_NE(refusalOf(four, routesOf(kKeep, {{0, 1, kByAlgorithm}, {1, 2, kByAlgorithm}})).find("does not exist yet"),
        std::string::npos);
    // "Demote first" without the method's cell.
    EXPECT_NE(refusalOf(four, routesOf(kDemote, {{0, 1, kByAlgorithm}})).find("DEMOTE_FIRST without the method's cell"),
        std::string::npos);
    EXPECT_NE(refusalOf({Lv::kGpuHi, Lv::kHostHi}, routesOf(kDemote)).find("DEMOTE_FIRST without the method's cell"),
        std::string::npos);
    // The user's pressure order cannot lower a precision: that cell is a method's.
    {
        auto routes = transferMethodCells(four);
        routes.successor = {3, LevelRouteConfig::kGenerated, LevelRouteConfig::kGenerated, LevelRouteConfig::kGenerated};
        EXPECT_NE(refusalOf(four, routes).find("would let memory pressure lower a precision"), std::string::npos)
            << refusalOf(four, routes);
        routes.transitions.push_back({0, 3, kByPressure});
        routes.transitions.push_back({3, 0, kOnReturn});
        EXPECT_EQ(refusalOf(four, routes), "");
    }
    // V8: memory pressure into a LOW level that is not read in place needs the way back to level 0 from every
    // level of that chain (a page a request still writes falls along it and is never read in place). Into a
    // read-in-place level (gpu.lo) it needs none (SCOPE item 25): a page that could not be taken back from there
    // is not taken along that chain (StorageManager::comesBackFrom), so "cold page without re-quantization"
    // passes its pressure cell alone, or with any of the decode returns.
    EXPECT_EQ(refusalOf(lowHost, routesOf(kDemote, {{0, 1, kByPressure}})), "");
    EXPECT_EQ(refusalOf(noRequant, routesOf(kDemote, {{0, 1, kByPressure}, {1, 0, kOnReturn}, {2, 0, kOnReturn}})), "");
    EXPECT_NE(refusalOf(coldThree, routesOf(kKeep, {{0, 1, kByPressure}, {1, 0, kOnReturn}})).find("cache level 2 has no return entry"),
        std::string::npos);
}

// Every valid level list with every method that fits it: the matrix builds, the rules hold, and memory pressure
// changes a precision only along a cell the method passed.
TEST(KvCacheManagerV2TransitionTest, RulesHoldForEveryLevelListAndEveryMethod)
{
    int matrices = 0;
    for (auto const& levels : allValidLevelLists())
    {
        bool const hasGpuLo = indexOf(levels, Lv::kGpuLo) >= 0;
        bool const lowBelowGpu = indexOf(levels, Lv::kHostLo) >= 0 || indexOf(levels, Lv::kDiskLo) >= 0;
        bool const highBelowGpu = indexOf(levels, Lv::kHostHi) >= 0 || indexOf(levels, Lv::kDiskHi) >= 0;
        std::vector<std::pair<std::string, LevelRouteConfig>> methods{
            {"every cell", everyCell(levels)}, {"every cell, demote first", everyCell(levels, kDemote)}};
        if (!hasLowLevel(levels))
        {
            methods.emplace_back("base default", LevelRouteConfig{});
        }
        if (hasGpuLo)
        {
            methods.emplace_back("first N / last N", transferMethodCells(levels));
            methods.emplace_back("pressure into gpu.lo with decode returns", pressureWithDecodeReturnCells(levels));
            methods.emplace_back("cold page without re-quantization", noRequantColdPageCells(levels));
        }
        else if (lowBelowGpu && !highBelowGpu)
        {
            methods.emplace_back("cold page offloading", coldPageOffloadingCells(levels));
        }
        auto const precisions = precisionsOf(levels);
        for (auto const& [methodName, routes] : methods)
        {
            SCOPED_TRACE(nameOf(levels) + ", " + methodName);
            auto const matrix = matrixOf(levels, routes);
            ++matrices;
            auto const passed = [&](CacheLevel src, CacheLevel dst)
            {
                return std::any_of(routes.transitions.begin(), routes.transitions.end(),
                    [&](TransitionOverride const& cell) { return cell.src == src.value() && cell.dst == dst.value(); });
            };
            for (CacheLevel src{0}; src < matrix.numLevels(); ++src)
            {
                int pressure = 0;
                bool returns = false;
                for (CacheLevel dst{0}; dst < matrix.numLevels(); ++dst)
                {
                    auto const entry = matrix.at(src, dst);
                    if (src == dst || entry.kind == TransitionKind::kForbidden)
                    {
                        continue;
                    }
                    // V2: a conversion exists, and it is the one rule.
                    EXPECT_EQ(entry.op,
                        migrationOpBetween(dst == kHotLevel, precisions[dst], src == kHotLevel, precisions[src]));
                    EXPECT_NE(entry.op, MigrationOp::kUnsupported);
                    // B4: a cell that changes a precision exists only because the method passed it.
                    if (entry.op == MigrationOp::kEncodeLow || entry.op == MigrationOp::kDecodeLow)
                    {
                        EXPECT_TRUE(passed(src, dst)) << src.value() << " -> " << dst.value();
                    }
                    // Between the two GPU levels the base default defines no cell: one exists only because the
                    // method passed it, whatever its kind (SCOPE items 21, 22, 24).
                    if (tierOf(levels[toSizeT(src)]) == CacheTier::GPU_MEM && tierOf(levels[toSizeT(dst)]) == CacheTier::GPU_MEM)
                    {
                        EXPECT_TRUE(passed(src, dst)) << src.value() << " -> " << dst.value();
                    }
                    bool const isPressure = entry.kind == kByPressure || entry.kind == kByBoth;
                    pressure += isPressure ? 1 : 0;
                    if (isPressure)
                    {
                        EXPECT_GT(dst, src); // V3
                        EXPECT_EQ(matrix.pressureSuccessor(src), dst);
                    }
                    if (entry.kind == kOnReturn)
                    {
                        returns = true;
                        EXPECT_TRUE(dst == kHotLevel
                            || (levels[toSizeT(dst)] == Lv::kGpuLo && entry.op == MigrationOp::kRawCopy)); // V4
                    }
                    EXPECT_EQ(matrix.algorithmMay(src, dst), entry.kind == kByAlgorithm || entry.kind == kByBoth);
                }
                EXPECT_LE(pressure, 1); // V3
                if (src != kHotLevel && levels[toSizeT(src)] != Lv::kGpuLo)
                {
                    EXPECT_TRUE(returns); // V4
                }
                // Without a passed cell the successor is the base default: the next level of the own precision.
                if (auto const next = matrix.pressureSuccessor(src); next.has_value() && !passed(src, *next))
                {
                    EXPECT_EQ(next, defaultEvictionSuccessors(precisions)[src]);
                    EXPECT_EQ(precisions[*next], precisions[src]);
                }
            }
            if (methodName == "cold page without re-quantization")
            {
                // SCOPE item 25: no cell leads from a LOW level into level 0; a LOW page comes back to gpu.lo.
                for (CacheLevel level{1}; level < matrix.numLevels(); ++level)
                {
                    if (precisions[level] == kLow)
                    {
                        EXPECT_EQ(matrix.at(level, kHotLevel).kind, TransitionKind::kForbidden) << level.value();
                    }
                }
            }
            // V8: where pressure sends level-0 pages into a LOW level, the whole chain returns to level 0.
            else if (auto const first = matrix.pressureSuccessor(kHotLevel);
                first.has_value() && precisions[*first] == kLow)
            {
                EXPECT_EQ(matrix.at(*first, kHotLevel).kind, kOnReturn);
                for (CacheLevel const level : matrix.chainOf(*first))
                {
                    EXPECT_EQ(matrix.at(level, kHotLevel).kind, kOnReturn) << level.value();
                }
            }
        }
    }
    // 32 lists x 2 "every cell", 4 lists without a LOW level with the base default, 16 lists with gpu.lo x 3
    // methods, and the 3 lists gpu.hi + only LOW levels below the GPU with cold page offloading.
    EXPECT_EQ(matrices, 32 * 2 + 4 + 16 * 3 + 3);
}

// A method's entries: what they change, and one refusal per rule.
TEST(KvCacheManagerV2TransitionTest, RulesMethodCellsAndTheirRefusals)
{
    std::vector<Lv> const four{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
    std::vector<Lv> const six{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo};
    // Every cell (the mechanism tests' matrix), with single pairs changed.
    auto const with = [&](std::vector<TransitionOverride> cells) { return everyCellBut(four, cells); };
    // Forbid one pair, let an algorithm take the pressure pair too.
    auto matrix = matrixOf(four, with({{0, 3, kForbid}, {0, 2, kByBoth}}));
    EXPECT_EQ(render(matrix), (Rows{". A:enc B:pack -", "R:dec . - P:copy", "R:unpack - . -", "R:dec R:copy - ."}));
    EXPECT_EQ(matrix.pressureSuccessor(kHotLevel), CacheLevel{2});
    // Move the pressure successor (a row has one: the old one must be given another kind).
    matrix = matrixOf(four, with({{0, 2, kByAlgorithm}, {0, 3, kByPressure}}));
    EXPECT_EQ(matrix.pressureSuccessor(kHotLevel), CacheLevel{3});
    EXPECT_EQ(render(matrix)[0], ". A:enc A:pack P:enc");
    // Take the pressure kind away: the level ends its chain.
    matrix = matrixOf(four, with({{0, 2, kByAlgorithm}}));
    EXPECT_FALSE(matrix.pressureSuccessor(kHotLevel).has_value());
    EXPECT_EQ(render(matrix)[0], ". A:enc A:pack A:enc");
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
    EXPECT_TRUE(matrix.prefetchMay(CacheLevel{5}, CacheLevel{3})); // disk.lo -> host.lo
    EXPECT_TRUE(matrix.prefetchMay(CacheLevel{5}, CacheLevel{1})); // a return entry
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

    auto const refuse = [&](std::vector<Lv> const& levels, std::vector<TransitionOverride> cells, char const* why)
    { EXPECT_THROW(matrixOf(levels, everyCellBut(levels, cells)), std::invalid_argument) << why; };
    refuse(four, {{1, 2, kByAlgorithm}}, "V2: gpu.lo -> host.hi has no conversion");
    refuse(four, {{3, 1, kByPressure}}, "V3: pressure only moves pages deeper");
    refuse(four, {{0, 1, kByPressure}, {0, 3, kByPressure}}, "V3: two pressure successors");
    refuse(four, {{3, 0, kForbid}, {3, 1, kForbid}}, "V4: host.lo could never be used again");
    refuse(six, {{5, 3, kOnReturn}}, "V4: host.lo is not read in place");
    refuse(four, {{0, 9, kByAlgorithm}}, "not a level");
    refuse(four, {{2, 2, kByAlgorithm}}, "not a pair");
    // V1: the level list itself.
    EXPECT_THROW(
        TransitionMatrix({CacheTier::GPU_MEM, CacheTier::HOST_MEM, CacheTier::HOST_MEM}, {kHigh, kLow, kHigh}, {},
            {}, {}),
        std::invalid_argument);
    // Routes need a precision list.
    EXPECT_THROW(matrixOf({Lv::kGpuHi, Lv::kHostHi}, routesOf(kKeep, {{0, 1, kByBoth}}), /*withPrecisions=*/false),
        std::invalid_argument);
    EXPECT_THROW(matrixOf({Lv::kGpuHi, Lv::kHostHi}, routesOf(kDemote), /*withPrecisions=*/false),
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

std::vector<std::vector<TransferResult>> transfer(std::vector<KvCache*> const& caches,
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

using Tr = TransferResult;
using Results = std::vector<std::vector<Tr>>;

void makeGpuLoSmall(KVCacheManagerConfig& config)
{
    GpuCacheTierConfig small{2UL << 20};
    small.readInPlace = true;
    config.cacheTiers[1] = small;
}

// Every manager owns a matrix: the traditional one (no precision list), and one with four levels; the old
// accessors are views of it, and the small fixes of the verification.
TEST(KvCacheManagerV2TransitionTest, EveryManagerOwnsAMatrix)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    {
        auto manager = std::make_shared<KvCacheManager>(
            makeLevelTableConfig({Lv::kGpuHi, Lv::kHostHi, Lv::kDiskHi}, /*withPrecisions=*/false), nullptr, nullptr);
        auto const& storage = manager->storage();
        EXPECT_FALSE(storage.hasLevelTable());
        EXPECT_EQ(render(storage.transitionMatrix()),
            (Rows{". P:pack A:pack", "R:unpack . P:copy", "R:unpack A:copy ."}));
        EXPECT_EQ(storage.evictionSuccessor(kHotLevel), CacheLevel{1});
        EXPECT_EQ(storage.evictionSuccessor(CacheLevel{1}), CacheLevel{2});
        EXPECT_FALSE(storage.evictionSuccessor(CacheLevel{2}).has_value());
        EXPECT_EQ(storage.pressureTarget(kHotLevel, lifeCycle), CacheLevel{1});
        EXPECT_EQ(storage.pressureChain(kHotLevel, lifeCycle), (std::vector<CacheLevel>{CacheLevel{1}, CacheLevel{2}}));
        EXPECT_EQ(storage.returnLevel(CacheLevel{2}, lifeCycle), kHotLevel);
        EXPECT_EQ(storage.readLevels(lifeCycle), (std::vector<CacheLevel>{kHotLevel}));
        EXPECT_TRUE(storage.codecKeepsBytes(CacheLevel{1}, lifeCycle));
        EXPECT_TRUE(storage.prefetchAllowed(CacheLevel{1}, CacheLevel{2}));
        EXPECT_FALSE(storage.prefetchAllowed(CacheLevel{2}, CacheLevel{1}));
        // Small fixes: level 0 has no codec; a layer group that does not exist is an error, not "held".
        EXPECT_EQ(storage.coldPageCodec(kHotLevel), nullptr);
        EXPECT_NE(storage.coldPageCodec(CacheLevel{1}), nullptr);
        EXPECT_THROW(static_cast<void>(storage.holdsLayerGroup(CacheLevel{1}, LifeCycleId{7})), std::out_of_range);
        EXPECT_THROW(static_cast<void>(storage.codecKeepsBytes(CacheLevel{1}, LifeCycleId{7})), std::out_of_range);
    }
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo});
    EXPECT_TRUE(f.storage->hasLevelTable());
    EXPECT_EQ(render(f.storage->transitionMatrix()),
        (Rows{". A:enc P:pack A:enc", "R:dec . - P:copy", "R:unpack - . -", "R:dec R:copy - ."}));
    for (CacheLevel src{0}; src < CacheLevel{4}; ++src)
    {
        EXPECT_EQ(f.storage->evictionSuccessor(src), f.storage->transitionMatrix().pressureSuccessor(src));
        for (CacheLevel dst{0}; dst < CacheLevel{4}; ++dst)
        {
            EXPECT_EQ(f.storage->migrationOp(dst, src), f.storage->transition(src, dst).op);
        }
    }
    EXPECT_EQ(f.storage->returnLevel(f.at(Lv::kHostLo), lifeCycle), f.at(Lv::kGpuLo));
    EXPECT_EQ(f.storage->returnLevel(f.at(Lv::kHostHi), lifeCycle), kHotLevel);
    EXPECT_EQ(f.storage->returnLevel(f.at(Lv::kGpuLo), lifeCycle), f.at(Lv::kGpuLo));
    EXPECT_EQ(f.storage->readLevels(lifeCycle), (std::vector<CacheLevel>{kHotLevel, f.at(Lv::kGpuLo)}));
    EXPECT_EQ(f.storage->pressureTarget(f.at(Lv::kGpuLo), lifeCycle), f.at(Lv::kHostLo));
    EXPECT_FALSE(f.storage->pressureTarget(f.at(Lv::kHostLo), lifeCycle).has_value());
    EXPECT_TRUE(f.storage->codecKeepsBytes(f.at(Lv::kHostHi), lifeCycle)); // lossless
    EXPECT_FALSE(f.storage->codecKeepsBytes(f.at(Lv::kGpuLo), lifeCycle)); // the LOW codec says nothing: lossy
}

// The general transfer for a running request, one case per result.
TEST(KvCacheManagerV2TransitionTest, TransferReportsEveryResult)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo}, std::nullopt, makeGpuLoSmall);
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    int const lowSlots = static_cast<int>(f.totalSlots(gpuLo));
    ASSERT_GE(lowSlots, 3);
    ASSERT_LE(lowSlots, 6);
    int const tokensPerBlock = f.manager->tokensPerBlock();
    Sequence sequence;
    auto writer = f.write(sequence, 1, 4);
    ASSERT_TRUE(writer->resize(5 * tokensPerBlock)); // a fifth block the request still writes

    // MOVED: the request goes on reading blocks 0 and 1 at gpu.lo.
    EXPECT_EQ(transfer({writer.get()}, {{0, 1}}, gpuLo), (Results{{Tr::kMoved, Tr::kMoved}}));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{gpuLo.value(), gpuLo.value(), 0, 0}));
    EXPECT_EQ(f.codec->encodedPages, 2U);
    EXPECT_EQ(writer->getBasePageIndices(lifeCycle)[0], kBadPageIndex.value());
    EXPECT_EQ(writer->getInPlacePageIndices(lifeCycle)[0], slotIdToPageIndexValue(f.page(sequence, 0)->slotId()));
    EXPECT_EQ(f.page(sequence, 0)->status(), PageStatus::LOCKED);
    // ALREADY_THERE; NOT_ALLOWED: the request still writes block 4; NO_PAGE: no block 9.
    EXPECT_EQ(transfer({writer.get()}, {{0, 4, 9}}, gpuLo), (Results{{Tr::kAlreadyThere, Tr::kNotAllowed, Tr::kNoPage}}));
    // NOT_ALLOWED: gpu.hi -> host.hi belongs to memory pressure; gpu.hi -> host.lo is an algorithm's entry, but a
    // running request could not read the page there; gpu.lo -> gpu.hi is a return entry.
    EXPECT_EQ(transfer({writer.get()}, {{2}}, f.at(Lv::kHostHi)), (Results{{Tr::kNotAllowed}}));
    EXPECT_EQ(transfer({writer.get()}, {{2}}, f.at(Lv::kHostLo)), (Results{{Tr::kNotAllowed}}));
    EXPECT_EQ(transfer({writer.get()}, {{0}}, kHotLevel), (Results{{Tr::kNotAllowed}}));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{gpuLo.value(), gpuLo.value(), 0, 0}));

    // BUSY: another running request reads block 2 at level 0. The caller has it locked again where it was.
    auto reader = f.read(sequence);
    EXPECT_EQ(transfer({writer.get()}, {{2}}, gpuLo), (Results{{Tr::kBusy}}));
    EXPECT_EQ(f.levelsOf(sequence)[2], 0);
    EXPECT_NE(writer->getBasePageIndices(lifeCycle)[2], kBadPageIndex.value());
    EXPECT_EQ(f.page(sequence, 2)->status(), PageStatus::LOCKED);
    // BUSY as well when the other request is part of the call but did not name the block.
    EXPECT_EQ(transfer({writer.get(), reader.get()}, {{3}, {}}, gpuLo), (Results{{Tr::kBusy}, {}}));
    // Both name it: the page moves once and both read it at gpu.lo.
    size_t const encodedBefore = f.codec->encodedPages;
    EXPECT_EQ(transfer({writer.get(), reader.get()}, {{2}, {2}}, gpuLo), (Results{{Tr::kMoved}, {Tr::kMoved}}));
    EXPECT_EQ(f.codec->encodedPages, encodedBefore + 1);
    EXPECT_EQ(f.levelsOf(sequence)[2], gpuLo.value());
    EXPECT_EQ(reader->getInPlacePageIndices(lifeCycle)[2], writer->getInPlacePageIndices(lifeCycle)[2]);
    EXPECT_EQ(reader->getBasePageIndices(lifeCycle)[2], kBadPageIndex.value());
    reader->close();

    // NO_SPACE: three slots of gpu.lo are locked. Of a request with as many blocks as gpu.lo has slots, the first
    // ones move, in order, and the rest stays (evicting does not help: what is there is being read).
    Sequence other;
    auto second = f.write(other, 2, lowSlots);
    std::vector<int> all(static_cast<size_t>(lowSlots));
    std::vector<Tr> expected(static_cast<size_t>(lowSlots), Tr::kNoSpace);
    std::vector<int> expectedLevels(static_cast<size_t>(lowSlots), 0);
    for (int block = 0; block < lowSlots; ++block)
    {
        all[static_cast<size_t>(block)] = block;
        if (block < lowSlots - 3)
        {
            expected[static_cast<size_t>(block)] = Tr::kMoved;
            expectedLevels[static_cast<size_t>(block)] = gpuLo.value();
        }
    }
    EXPECT_EQ(transfer({second.get()}, {all}, gpuLo), (Results{expected}));
    EXPECT_EQ(f.levelsOf(other), expectedLevels);
    EXPECT_EQ(f.freeSlots(gpuLo), 0);
    // What moved, by cause.
    EXPECT_EQ(f.storage->movedPages(kHotLevel, gpuLo, lifeCycle, MoveCause::kAlgorithm), static_cast<uint64_t>(lowSlots));
    EXPECT_EQ(f.storage->movedPages(kHotLevel, gpuLo, lifeCycle, MoveCause::kPressure), 0U);
    EXPECT_EQ(f.storage->deviceLevelMoves().demotedPages, static_cast<uint64_t>(lowSlots));
    // Arguments that make no sense are errors, not results.
    EXPECT_THROW(transfer({writer.get()}, {{1, 0}}, gpuLo), std::invalid_argument);
    EXPECT_THROW(transfer({writer.get(), writer.get()}, {{0}, {0}}, gpuLo), std::invalid_argument);
    EXPECT_THROW(transfer({writer.get()}, {{0}}, CacheLevel{9}), std::out_of_range);
    second->close();
    writer->close();
    EXPECT_THROW(transfer({writer.get()}, {{0}}, gpuLo), LogicError);
}

// A suspended request: its pages go off the GPU on purpose, come back ahead of use by prefetch, and are read in
// place; memory pressure and the resume are booked under their own causes.
TEST(KvCacheManagerV2TransitionTest, SuspendedRequestIsSentAwayAndComesBack)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo});
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    Sequence sequence;
    auto writer = f.write(sequence, 1, 4);
    writer->suspend();
    // gpu.hi -> host.lo: an algorithm's entry (one encode per page, no stop in gpu.lo).
    EXPECT_EQ(transfer({writer.get()}, {{0, 1, 2, 3}}, hostLo), (Results{std::vector<Tr>(4, Tr::kMoved)}));
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(4, hostLo.value()));
    EXPECT_EQ(f.codec->encodedPages, 4U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostLo, lifeCycle, MoveCause::kAlgorithm), 4U);
    auto info = writer->pageInfo(lifeCycle);
    ASSERT_EQ(info.size(), 4U);
    EXPECT_EQ(info[0].level, hostLo.value());
    EXPECT_EQ(info[0].status, static_cast<uint8_t>(PageStatus::HELD));
    EXPECT_TRUE(info[0].committed && info[0].full);
    EXPECT_FALSE(info[0].lockedByCaller);
    EXPECT_EQ(info[0].bytes, kPageBytes / 2);
    EXPECT_FALSE(info[0].queued) << "host.lo ends its chain: a held page there cannot leave";
    // host.lo -> host.hi has no conversion; host.lo -> gpu.lo is a return entry, not an algorithm's.
    EXPECT_EQ(transfer({writer.get()}, {{0}}, f.at(Lv::kHostHi)), (Results{{Tr::kNotAllowed}}));
    EXPECT_EQ(transfer({writer.get()}, {{0}}, gpuLo), (Results{{Tr::kNotAllowed}}));
    // Ahead of use: main's prefetch may take a return entry. A plain copy into gpu.lo.
    EXPECT_TRUE(writer->prefetch(gpuLo));
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(4, gpuLo.value()));
    EXPECT_EQ(f.storage->movedPages(hostLo, gpuLo, lifeCycle, MoveCause::kPrefetch), 4U);
    // Memory pressure on gpu.lo, then the resume: both booked under their own cause.
    f.pressure(gpuLo);
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(4, hostLo.value()));
    EXPECT_EQ(f.storage->movedPages(gpuLo, hostLo, lifeCycle, MoveCause::kPressure), 4U);
    uint64_t const version = f.storage->levelCounterVersion();
    ASSERT_TRUE(writer->resume(f.cuStream()));
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(4, gpuLo.value()));
    EXPECT_EQ(f.storage->movedPages(hostLo, gpuLo, lifeCycle, MoveCause::kReturn), 4U);
    EXPECT_GT(f.storage->levelCounterVersion(), version);
    EXPECT_EQ(f.codec->decodedPages, 0U);
    for (int block = 0; block < 4; ++block)
    {
        EXPECT_TRUE(f.storedPageIsIntact(sequence, block)) << block;
    }
    info = writer->pageInfo(lifeCycle);
    EXPECT_EQ(info[0].level, gpuLo.value());
    EXPECT_EQ(info[0].status, static_cast<uint8_t>(PageStatus::LOCKED));
    EXPECT_TRUE(info[0].lockedByCaller);
    EXPECT_EQ(info[0].numLockers, 1);
    writer->close();
}

// A cell the pressure path uses is an algorithm's only when it is declared (it becomes "both").
TEST(KvCacheManagerV2TransitionTest, AnAlgorithmTakesAPressureCellOnlyWhenDeclared)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    for (bool const declared : {false, true})
    {
        // First N / last N on gpu.hi, gpu.lo, host.lo: the method's one cell, the rest is the base default.
        std::vector<Lv> const three{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo};
        auto routes = transferMethodCells(three);
        if (declared)
        {
            routes.transitions.push_back({1, 2, kByBoth}); // gpu.lo -> host.lo
        }
        LevelTableFixture f(three, routes);
        CacheLevel const gpuLo = f.at(Lv::kGpuLo);
        CacheLevel const hostLo = f.at(Lv::kHostLo);
        EXPECT_EQ(f.storage->transition(gpuLo, hostLo).kind, declared ? kByBoth : kByPressure);
        Sequence sequence;
        auto writer = f.write(sequence, 1, 2);
        EXPECT_EQ(transfer({writer.get()}, {{0, 1}}, gpuLo), (Results{{Tr::kMoved, Tr::kMoved}}));
        writer->suspend();
        EXPECT_EQ(transfer({writer.get()}, {{0, 1}}, hostLo),
            (Results{std::vector<Tr>(2, declared ? Tr::kMoved : Tr::kNotAllowed)}));
        EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(2, declared ? hostLo.value() : gpuLo.value()));
        EXPECT_EQ(f.storage->movedPages(gpuLo, hostLo, LevelTableFixture::kLifeCycle, MoveCause::kAlgorithm),
            declared ? 2U : 0U);
        writer->close();
    }
}

// Pages of the reuse tree that nobody holds: page information, the eviction order, priority hints (main's own
// retention), and the transfer of what pressure would take next or of a whole prompt.
TEST(KvCacheManagerV2TransitionTest, ReuseTreePagesTakeHintsAndMove)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo});
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    auto& manager = *f.manager;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    Sequence a;
    Sequence b;
    f.write(a, 1, 3)->close();
    f.write(b, 2, 3)->close();
    auto [tokens, info] = manager.reusePageInfo({}, toSpan(a.tokens), lifeCycle);
    EXPECT_EQ(tokens, 3 * manager.tokensPerBlock());
    ASSERT_EQ(info.size(), 3U);
    for (auto const& page : info)
    {
        EXPECT_EQ(page.level, 0);
        EXPECT_EQ(page.status, static_cast<uint8_t>(PageStatus::DROPPABLE));
        EXPECT_TRUE(page.committed && page.full && page.queued);
        EXPECT_FALSE(page.lockedByCaller);
        EXPECT_EQ(page.numLockers, 0);
        EXPECT_EQ(page.priority, kPriorityDefault);
        EXPECT_EQ(page.bytes, kPageBytes);
    }
    // A request that closes lets go of its last block first, so within a prompt the tail leaves first.
    EXPECT_LT(info[2].queuedSeq, info[1].queuedSeq);
    EXPECT_LT(info[1].queuedSeq, info[0].queuedSeq);
    auto const infoB = manager.reusePageInfo({}, toSpan(b.tokens), lifeCycle).second;
    EXPECT_LT(info[0].queuedSeq, infoB[2].queuedSeq);
    EXPECT_EQ(manager.evictionClock(), infoB[0].queuedSeq + 1);
    // The order pressure would take them in: queued longest first.
    auto queued = manager.queuedPageInfo(kHotLevel, lifeCycle, 16);
    ASSERT_EQ(queued.size(), 6U);
    EXPECT_EQ(queued[0].slot, info[2].slot);
    EXPECT_EQ(manager.queuedPageInfo(kHotLevel, lifeCycle, 2).size(), 2U);
    // A hint: prompt a is worth more. Its pages now leave after those of b.
    EXPECT_EQ(manager.setReuseRetention({}, toSpan(a.tokens), Priority{80}), 3);
    queued = manager.queuedPageInfo(kHotLevel, lifeCycle, 16);
    ASSERT_EQ(queued.size(), 6U);
    EXPECT_EQ(queued[0].slot, infoB[2].slot);
    EXPECT_EQ(queued[0].priority, kPriorityDefault);
    EXPECT_EQ(queued[5].priority, 80);
    EXPECT_THROW(manager.setReuseRetention({}, toSpan(a.tokens), Priority{101}), std::invalid_argument);
    // The next two pages pressure would take go to host.lo now (an algorithm's entry: one encode each).
    EXPECT_EQ(manager.transferEvictable(kHotLevel, lifeCycle, 2, hostLo), 2);
    EXPECT_EQ(f.levelsOf(b), (std::vector<int>{0, hostLo.value(), hostLo.value()}));
    // gpu.hi -> host.hi belongs to memory pressure: refused, not ignored.
    EXPECT_THROW(manager.transferEvictable(kHotLevel, lifeCycle, 1, f.at(Lv::kHostHi)), std::invalid_argument);
    // A whole prompt.
    auto moved = manager.transferReuse({}, toSpan(a.tokens), hostLo);
    EXPECT_EQ(moved.first, 3 * manager.tokensPerBlock());
    EXPECT_EQ(moved.second, std::vector<Tr>(3, Tr::kMoved));
    EXPECT_EQ(f.levelsOf(a), std::vector<int>(3, hostLo.value()));
    EXPECT_EQ(manager.transferReuse({}, toSpan(a.tokens), hostLo).second, std::vector<Tr>(3, Tr::kAlreadyThere));
    EXPECT_EQ(f.codec->encodedPages, 5U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostLo, lifeCycle, MoveCause::kAlgorithm), 5U);
    // A page a running request reads is BUSY: the reader of b has its first block locked at level 0 (the two that
    // were on the host came back to gpu.lo by a plain copy).
    auto reader = f.read(b);
    EXPECT_EQ(f.levelsOf(b), (std::vector<int>{0, gpuLo.value(), gpuLo.value()}));
    EXPECT_EQ(manager.transferReuse({}, toSpan(b.tokens), gpuLo).second,
        (std::vector<Tr>{Tr::kBusy, Tr::kAlreadyThere, Tr::kAlreadyThere}));
    reader->close();
    EXPECT_EQ(manager.transferReuse({}, toSpan(b.tokens), gpuLo).second,
        (std::vector<Tr>{Tr::kMoved, Tr::kAlreadyThere, Tr::kAlreadyThere}));
    EXPECT_EQ(f.codec->decodedPages, 0U);
}

// Page information and priority hints of a request's own blocks.
TEST(KvCacheManagerV2TransitionTest, PageInfoAndRetentionOfARequest)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo});
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    int const tokensPerBlock = f.manager->tokensPerBlock();
    Sequence sequence;
    auto writer = f.write(sequence, 1, 2);
    ASSERT_TRUE(writer->resize(3 * tokensPerBlock));
    auto info = writer->pageInfo(lifeCycle);
    ASSERT_EQ(info.size(), 3U);
    for (int block = 0; block < 3; ++block)
    {
        auto const& page = info[static_cast<size_t>(block)];
        EXPECT_EQ(page.level, 0) << block;
        EXPECT_EQ(page.status, static_cast<uint8_t>(PageStatus::LOCKED)) << block;
        EXPECT_EQ(page.committed, block < 2) << block;
        EXPECT_EQ(page.full, block < 2) << block;
        EXPECT_TRUE(page.lockedByCaller) << block;
        EXPECT_FALSE(page.queued) << block;
        EXPECT_EQ(page.queuedSeq, 0U) << block;
        EXPECT_EQ(page.numLockers, 1) << block;
        EXPECT_EQ(page.bytes, kPageBytes) << block;
        EXPECT_EQ(page.slot, writer->getBasePageIndices(lifeCycle)[block]) << block;
    }
    {
        auto reader = f.read(sequence);
        EXPECT_EQ(writer->pageInfo(lifeCycle)[0].numLockers, 2);
        reader->close();
    }
    // A hint on block 1 only.
    EXPECT_EQ(writer->setBlockRetention({BlockOrdinal{1}}, Priority{10}), 1);
    info = writer->pageInfo(lifeCycle);
    EXPECT_EQ(info[0].priority, kPriorityDefault);
    EXPECT_EQ(info[1].priority, 10);
    EXPECT_THROW(writer->setBlockRetention({BlockOrdinal{0}}, Priority{101}), std::invalid_argument);
    EXPECT_EQ(writer->setBlockRetention({BlockOrdinal{7}}, Priority{10}), 0);
    writer->suspend();
    info = writer->pageInfo(lifeCycle);
    for (auto const& page : info)
    {
        EXPECT_EQ(page.status, static_cast<uint8_t>(PageStatus::HELD));
        EXPECT_FALSE(page.lockedByCaller);
        EXPECT_TRUE(page.queued);
        EXPECT_GT(page.queuedSeq, 0U);
        EXPECT_EQ(page.numLockers, 0);
    }
    // Under pressure the block with the lower priority leaves first.
    auto const queued = f.manager->queuedPageInfo(kHotLevel, lifeCycle, 8);
    ASSERT_EQ(queued.size(), 3U);
    EXPECT_EQ(queued[0].slot, info[1].slot);
    EXPECT_EQ(queued[0].priority, 10);
    writer->close();
}

// What changed level and why: pressure, drops at the end of a chain, the resume. A return that finds no room
// counts nothing, because it moves nothing.
TEST(KvCacheManagerV2TransitionTest, CountersSayWhatMovedAndWhy)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo}, std::nullopt, makeGpuLoSmall);
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    int const lowSlots = static_cast<int>(f.totalSlots(gpuLo));
    ASSERT_GE(lowSlots, 3);
    ASSERT_LE(lowSlots, 6);
    auto const moved = [&](CacheLevel src, CacheLevel dst, MoveCause cause)
    { return f.storage->movedPages(src, dst, lifeCycle, cause); };
    Sequence first;
    f.write(first, 1, 6)->close();
    // Pressure on level 0: gpu.lo takes what it has room for, the rest passes on to the host in the same call.
    f.pressure(kHotLevel);
    uint64_t const intoGpuLo = static_cast<uint64_t>(std::min(lowSlots, 6));
    EXPECT_EQ(moved(kHotLevel, gpuLo, MoveCause::kPressure), intoGpuLo);
    EXPECT_EQ(moved(kHotLevel, hostLo, MoveCause::kPressure), 6U - intoGpuLo);
    f.pressure(gpuLo);
    EXPECT_EQ(moved(gpuLo, hostLo, MoveCause::kPressure), intoGpuLo);
    EXPECT_EQ(f.levelsOf(first), std::vector<int>(6, hostLo.value()));
    // A running request fills gpu.lo except for two slots.
    Sequence other;
    auto second = f.write(other, 2, lowSlots - 2);
    std::vector<int> all;
    for (int block = 0; block < lowSlots - 2; ++block)
    {
        all.push_back(block);
    }
    EXPECT_EQ(transfer({second.get()}, {all}, gpuLo), (Results{std::vector<Tr>(all.size(), Tr::kMoved)}));
    EXPECT_EQ(f.freeSlots(gpuLo), 2);
    // A reader of the first two blocks of the first prompt: two pages return to gpu.lo by a plain copy.
    std::vector<TokenIdExt> const prefix(first.tokens.begin(), first.tokens.begin() + 2 * f.manager->tokensPerBlock());
    auto reader = f.manager->createKvCache({}, toSpan(prefix), f.nextRequestId++);
    ASSERT_TRUE(reader->resume(f.cuStream()));
    EXPECT_EQ(moved(hostLo, gpuLo, MoveCause::kReturn), 2U);
    EXPECT_EQ(moved(hostLo, kHotLevel, MoveCause::kReturn), 0U);
    EXPECT_EQ(f.freeSlots(gpuLo), 0);
    // A reader of the whole prompt: gpu.lo has no room for the other four and every page there is being read.
    // The resume fails; nothing is decoded into level 0 and no counter moves.
    uint64_t const version = f.storage->levelCounterVersion();
    auto whole = f.manager->createKvCache({}, toSpan(first.tokens), f.nextRequestId++);
    EXPECT_FALSE(whole->resume(f.cuStream()));
    EXPECT_EQ(f.storage->levelCounterVersion(), version);
    EXPECT_EQ(moved(hostLo, gpuLo, MoveCause::kReturn), 2U);
    EXPECT_EQ(moved(hostLo, kHotLevel, MoveCause::kReturn), 0U);
    EXPECT_EQ(f.codec->decodedPages, 0U);
    EXPECT_EQ(moved(kHotLevel, gpuLo, MoveCause::kAlgorithm), static_cast<uint64_t>(lowSlots - 2));
    whole->close();
    reader->close();
    second->close();
    // Everything down the chain; at its end the pages nobody holds are dropped.
    EXPECT_EQ(f.storage->droppedPages(hostLo, lifeCycle), 0U);
    f.pressure(kHotLevel);
    f.pressure(gpuLo);
    f.pressure(hostLo);
    EXPECT_EQ(f.storage->droppedPages(hostLo, lifeCycle), static_cast<uint64_t>(6 + lowSlots - 2));
    EXPECT_EQ(f.storage->droppedPages(kHotLevel, lifeCycle), 0U);
    EXPECT_EQ(f.levelsOf(first), std::vector<int>(6, -1));
}

//! A second attention layer with a sliding window and the same page size as the first.
void addWindowLayer(KVCacheManagerConfig& config)
{
    AttentionLayerConfig window;
    window.layerId = 1;
    window.buffers.push_back(BufferConfig{"key", kPageBytes, std::nullopt});
    window.slidingWindowSize = 2 * config.tokensPerBlock;
    config.layers.emplace_back(std::move(window));
}

// Pool groups below level 0 keep life cycles that are read in place apart from those that are not, even when their
// pages have the same size; the rules that follow per life cycle; a chain may not end where a life cycle has no
// slots; the reader may declare what it reads in place.
TEST(KvCacheManagerV2TransitionTest, LifeCyclesReadInPlaceAndNot)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LifeCycleId const full{0};
    LifeCycleId const window{1};
    std::vector<Lv> const three{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo};
    // No read-in-place level: the two layer groups share the LOW pool group, as before.
    {
        LevelTableFixture f(three, std::nullopt,
            [](KVCacheManagerConfig& config)
            {
                addWindowLayer(config);
                std::get<GpuCacheTierConfig>(config.cacheTiers[1]).readInPlace = false;
                // A level that is not read in place cannot be a return destination: host.lo -> gpu.lo is an
                // algorithm's cell (prefetch) then.
                setCell(*config.levelRoutes, 2, 1, TransitionKind::kAlgorithm);
            });
        CacheLevel const gpuLo = f.at(Lv::kGpuLo);
        CacheLevel const hostLo = f.at(Lv::kHostLo);
        ASSERT_EQ(f.storage->numLifeCycles(), LifeCycleId{2});
        EXPECT_EQ(f.storage->numPoolGroups(gpuLo), PoolGroupIndex{1});
        EXPECT_EQ(f.storage->getPoolGroupIndex(gpuLo, full), f.storage->getPoolGroupIndex(gpuLo, window));
        EXPECT_FALSE(f.storage->isReadInPlaceLifeCycle(full));
        // Conversion counters are booked under the page's own layer group, also in a shared pool group.
        Sequence sequence;
        f.write(sequence, 1, 2)->close();
        f.pressure(kHotLevel);
        f.pressure(gpuLo);
        for (LifeCycleId const lifeCycle : {full, window})
        {
            EXPECT_EQ(f.storage->migrationOpPages(MigrationOp::kEncodeLow, lifeCycle), 2U) << lifeCycle.value();
            EXPECT_EQ(f.storage->migrationOpPages(MigrationOp::kRawCopy, lifeCycle), 2U) << lifeCycle.value();
            EXPECT_EQ(f.storage->movedPages(gpuLo, hostLo, lifeCycle, MoveCause::kPressure), 2U) << lifeCycle.value();
        }
        EXPECT_EQ(f.storage->migrationOpPages(MigrationOp::kRawCopy), 4U);
    }
    // A read-in-place level: apart in every LOW level, so the window layer group can be left out of gpu.lo alone.
    {
        LevelTableFixture f(three, std::nullopt,
            [](KVCacheManagerConfig& config)
            {
                addWindowLayer(config);
                config.cacheTierSkippedLayerGroups = {{}, {1}, {}};
            });
        CacheLevel const gpuLo = f.at(Lv::kGpuLo);
        CacheLevel const hostLo = f.at(Lv::kHostLo);
        EXPECT_EQ(f.storage->numPoolGroups(gpuLo), PoolGroupIndex{2});
        EXPECT_NE(f.storage->getPoolGroupIndex(gpuLo, full), f.storage->getPoolGroupIndex(gpuLo, window));
        EXPECT_NE(f.storage->getPoolGroupIndex(hostLo, full), f.storage->getPoolGroupIndex(hostLo, window));
        EXPECT_EQ(f.storage->getPoolGroupIndex(kHotLevel, full), f.storage->getPoolGroupIndex(kHotLevel, window));
        EXPECT_TRUE(f.storage->isReadInPlaceLifeCycle(full));
        EXPECT_FALSE(f.storage->isReadInPlaceLifeCycle(window));
        EXPECT_TRUE(f.storage->holdsLayerGroup(gpuLo, full));
        EXPECT_FALSE(f.storage->holdsLayerGroup(gpuLo, window));
        // The rules of each life cycle, from the one matrix and "has no slots there".
        EXPECT_EQ(f.storage->pressureChain(kHotLevel, full), (std::vector<CacheLevel>{gpuLo, hostLo}));
        EXPECT_EQ(f.storage->pressureChain(kHotLevel, window), (std::vector<CacheLevel>{hostLo}));
        EXPECT_EQ(f.storage->pressureTarget(kHotLevel, window), hostLo);
        EXPECT_EQ(f.storage->returnLevel(hostLo, full), gpuLo);
        EXPECT_EQ(f.storage->returnLevel(hostLo, window), kHotLevel);
        EXPECT_EQ(f.storage->readLevels(full), (std::vector<CacheLevel>{kHotLevel, gpuLo}));
        EXPECT_EQ(f.storage->readLevels(window), (std::vector<CacheLevel>{kHotLevel}));
        EXPECT_EQ(f.storage->transferableLayerGroups(gpuLo), (std::vector<LifeCycleId>{full}));
        EXPECT_EQ(f.storage->transferableLayerGroups(hostLo), (std::vector<LifeCycleId>{full, window}));
        // Under pressure the window pages pass gpu.lo by; the general transfer to gpu.lo takes the full ones only.
        Sequence sequence;
        auto writer = f.write(sequence, 1, 2);
        EXPECT_EQ(transfer({writer.get()}, {{0, 1}}, gpuLo), (Results{{Tr::kMoved, Tr::kMoved}}));
        EXPECT_EQ(f.storage->movedPages(kHotLevel, gpuLo, full, MoveCause::kAlgorithm), 2U);
        EXPECT_EQ(f.storage->movedPages(kHotLevel, gpuLo, window, MoveCause::kAlgorithm), 0U);
        writer->close();
        f.pressure(kHotLevel);
        EXPECT_EQ(f.storage->movedPages(kHotLevel, hostLo, window, MoveCause::kPressure), 2U);
        EXPECT_EQ(f.storage->movedPages(kHotLevel, gpuLo, window, MoveCause::kPressure), 0U);
    }
    // The reader declares what it reads in place: here the window layer group, and not the full one.
    {
        LevelTableFixture f(three, std::nullopt,
            [](KVCacheManagerConfig& config)
            {
                addWindowLayer(config);
                config.readInPlaceLayerGroups = std::vector<int>{1};
            });
        EXPECT_FALSE(f.storage->isReadInPlaceLifeCycle(full));
        EXPECT_TRUE(f.storage->isReadInPlaceLifeCycle(window));
        EXPECT_EQ(f.storage->numPoolGroups(f.at(Lv::kGpuLo)), PoolGroupIndex{2});
        EXPECT_EQ(f.storage->returnLevel(f.at(Lv::kHostLo), full), kHotLevel);
        EXPECT_EQ(f.storage->returnLevel(f.at(Lv::kHostLo), window), f.at(Lv::kGpuLo));
    }
    auto const build = [](std::vector<Lv> const& levels, std::optional<LevelRouteConfig> routes,
                           std::function<void(KVCacheManagerConfig&)> const& tweak)
    { LevelTableFixture f(levels, std::move(routes), tweak); };
    EXPECT_THROW(build(three, std::nullopt,
                     [](KVCacheManagerConfig& config)
                     {
                         addWindowLayer(config);
                         config.readInPlaceLayerGroups = std::vector<int>{5};
                     }),
        std::invalid_argument);
    EXPECT_THROW(build({Lv::kGpuHi, Lv::kHostLo}, std::nullopt,
                     [](KVCacheManagerConfig& config) { config.readInPlaceLayerGroups = std::vector<int>{0}; }),
        std::invalid_argument);
    // A chain may not end in a level where a life cycle that falls into it has no slots: two levels, the window
    // layer group left out of gpu.lo, and level 0 sending its pages there. Refused at construction ...
    auto const skipWindow = [](KVCacheManagerConfig& config)
    {
        addWindowLayer(config);
        config.cacheTierSkippedLayerGroups = {{}, {1}};
    };
    EXPECT_THROW(build({Lv::kGpuHi, Lv::kGpuLo}, std::nullopt, skipWindow), std::invalid_argument);
    // ... and accepted when level 0 ends its own chain (first N / last N: only the algorithm fills gpu.lo).
    EXPECT_NO_THROW(build({Lv::kGpuHi, Lv::kGpuLo}, transferMethodCells({Lv::kGpuHi, Lv::kGpuLo}), skipWindow));
}

// The owner's model on a real manager: only the cells a behaviour defined are taken, and nothing falls back. A low
// page whose return level has no room is not decoded into level 0: the resume fails, as a full level 0 fails it.
TEST(KvCacheManagerV2TransitionTest, OnlyDefinedCellsNothingFallsBack)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Mixed precision (first N / last N) with a host that holds low precision only: the algorithm defines
    // gpu.hi -> gpu.lo. Nothing else is added.
    std::vector<Lv> const three{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo};
    LevelTableFixture f(three, transferMethodCells(three), makeGpuLoSmall);
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    int const lowSlots = static_cast<int>(f.totalSlots(gpuLo));
    ASSERT_GE(lowSlots, 3);
    ASSERT_LE(lowSlots, 6);
    EXPECT_EQ(render(f.storage->transitionMatrix()), (Rows{". A:enc -", "- . P:copy", "- R:copy ."}));
    // gpu.hi has no deeper level of its precision: it ends its chain. Pressure on level 0 never enters gpu.lo and
    // never quantizes: a page nobody holds is dropped there, a held page stays.
    EXPECT_FALSE(f.storage->evictionSuccessor(kHotLevel).has_value());
    EXPECT_TRUE(f.storage->isEvictionChainTail(kHotLevel));
    Sequence dropped;
    f.write(dropped, 3, 2)->close();
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(dropped), std::vector<int>(2, -1));
    EXPECT_EQ(f.storage->droppedPages(kHotLevel, lifeCycle), 2U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, gpuLo, lifeCycle, MoveCause::kPressure), 0U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostLo, lifeCycle, MoveCause::kPressure), 0U);
    EXPECT_EQ(f.codec->encodedPages, 0U);
    // A prompt whose blocks the algorithm moved to gpu.lo; pressure there pushes them to the host, a plain copy.
    Sequence first;
    auto writer = f.write(first, 1, 2);
    EXPECT_EQ(transfer({writer.get()}, {{0, 1}}, gpuLo), (Results{{Tr::kMoved, Tr::kMoved}}));
    writer->close();
    f.pressure(gpuLo);
    EXPECT_EQ(f.levelsOf(first), std::vector<int>(2, hostLo.value()));
    EXPECT_EQ(f.codec->encodedPages, 2U);
    // A running request fills gpu.lo completely by the algorithm's transfer.
    Sequence other;
    auto second = f.write(other, 2, lowSlots);
    std::vector<int> all;
    for (int block = 0; block < lowSlots; ++block)
    {
        all.push_back(block);
    }
    EXPECT_EQ(transfer({second.get()}, {all}, gpuLo), (Results{std::vector<Tr>(all.size(), Tr::kMoved)}));
    // gpu.lo -> gpu.hi is not defined: an algorithm cannot take it, and neither can main's prefetch.
    EXPECT_EQ(transfer({second.get()}, {{0}}, kHotLevel), (Results{{Tr::kNotAllowed}}));
    EXPECT_FALSE(f.storage->prefetchAllowed(kHotLevel, gpuLo));
    EXPECT_FALSE(f.storage->prefetchAllowed(kHotLevel, hostLo));
    // The low pages of the first prompt can only return to gpu.lo, which is full of pages being read: the resume
    // fails and nothing is decoded.
    auto reader = f.manager->createKvCache({}, toSpan(first.tokens), f.nextRequestId++);
    EXPECT_FALSE(reader->resume(f.cuStream()));
    EXPECT_EQ(f.levelsOf(first), std::vector<int>(2, hostLo.value()));
    EXPECT_EQ(f.codec->decodedPages, 0U);
    EXPECT_EQ(f.storage->migrationOpPages(MigrationOp::kDecodeLow), 0U);
    // Once the other request lets go, the old eviction makes room in gpu.lo and the pages are read in place.
    second->close();
    ASSERT_TRUE(reader->resume(f.cuStream()));
    EXPECT_EQ(f.levelsOf(first), std::vector<int>(2, gpuLo.value()));
    EXPECT_EQ(f.codec->decodedPages, 0U);
    EXPECT_EQ(f.storage->movedPages(hostLo, gpuLo, lifeCycle, MoveCause::kReturn), 2U);
    reader->close();
}

// ---------------------------------------------------------------------------
// The methods on real managers: pages by cause. The matrix of each is the base default plus its own cells.
// ---------------------------------------------------------------------------

//! Pages moved from `src` to `dst` for a cause, over every layer group.
uint64_t movedBy(StorageManager const& storage, CacheLevel src, CacheLevel dst, MoveCause cause)
{
    uint64_t pages = 0;
    for (LifeCycleId lifeCycle{0}; lifeCycle < storage.numLifeCycles(); ++lifeCycle)
    {
        pages += storage.movedPages(src, dst, lifeCycle, cause);
    }
    return pages;
}

// Cold page offloading (gpu.hi, host.lo, disk.lo): the method passes gpu.hi -> host.lo under pressure (quantize)
// and host.lo / disk.lo -> gpu.hi on return (decode). Without them the layout is refused.
TEST(KvCacheManagerV2MethodTest, ColdPageOffloadingQuantizesUnderPressureAndDecodesOnReturn)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    std::vector<Lv> const levels{Lv::kGpuHi, Lv::kHostLo, Lv::kDiskLo};
    LevelTableFixture f(levels, coldPageOffloadingCells(levels));
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    CacheLevel const diskLo = f.at(Lv::kDiskLo);
    EXPECT_EQ(render(f.storage->transitionMatrix()), (Rows{". P:enc -", "R:dec . P:copy", "R:dec A:copy ."}));
    Sequence sequence;
    auto writer = f.write(sequence, 1, 3);
    writer->suspend();
    // The cell is memory pressure's alone: an algorithm cannot send the pages away.
    EXPECT_EQ(transfer({writer.get()}, {{0, 1, 2}}, hostLo), (Results{std::vector<Tr>(3, Tr::kNotAllowed)}));
    writer->close();
    f.pressure(kHotLevel);
    f.pressure(hostLo);
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(3, diskLo.value()));
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostLo, lifeCycle, MoveCause::kPressure), 3U);
    EXPECT_EQ(f.storage->movedPages(hostLo, diskLo, lifeCycle, MoveCause::kPressure), 3U);
    EXPECT_EQ(f.codec->encodedPages, 3U) << "quantized once, by memory pressure: the method defined that cell";
    auto reader = f.read(sequence);
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(3, 0));
    EXPECT_EQ(f.storage->movedPages(diskLo, kHotLevel, lifeCycle, MoveCause::kReturn), 3U);
    EXPECT_EQ(f.codec->decodedPages, 3U) << "decoded into level 0: the method defined that cell";
    EXPECT_EQ(movedBy(*f.storage, kHotLevel, hostLo, MoveCause::kAlgorithm), 0U);
    reader->close();
    // The same levels with no method cell: nothing fills host.lo and nothing brings a page back from it.
    auto bare = makeLevelTableConfig(levels);
    bare.levelRoutes.reset();
    EXPECT_THROW(std::make_shared<KvCacheManager>(bare, nullptr, std::make_unique<HalvingColdPageCodec>()),
        std::invalid_argument);
    // With the pressure cell alone a page could never come back: refused, too.
    bare.levelRoutes = routesOf(kKeep, {{0, 1, kByPressure}});
    EXPECT_THROW(std::make_shared<KvCacheManager>(bare, nullptr, std::make_unique<HalvingColdPageCodec>()),
        std::invalid_argument);
}

// Cold page without re-quantization (gpu.hi, gpu.lo, host.lo): the method passes gpu.hi -> gpu.lo under pressure
// (quantize once) and the decode returns to gpu.hi, which only a page that cannot be read in gpu.lo takes: here
// the block a suspended request still writes. (Without those returns that request was stuck; the matrix is
// refused at construction now.)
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
    EXPECT_EQ(transfer({writer.get()}, {{0, 1}}, gpuLo), (Results{{Tr::kNotAllowed, Tr::kNotAllowed}}));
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
    EXPECT_EQ(f.storage->deviceLevelMoves().promotedPages, 0U);
    auto const info = writer->pageInfo(lifeCycle);
    ASSERT_EQ(info.size(), 5U);
    EXPECT_EQ(info[4].level, 0);
    EXPECT_FALSE(info[4].committed);
    EXPECT_EQ(info[0].level, gpuLo.value());
    EXPECT_EQ(writer->getBasePageIndices(lifeCycle)[0], kBadPageIndex.value());
    ASSERT_EQ(writer->getBasePageIndices(lifeCycle)[4], writtenSlot);
    // What the request wrote before it was suspended is there, untouched (never converted).
    EXPECT_TRUE(
        LevelTableFixture::holds(f.slotBytes(kHotLevel, SlotId{writtenSlot}), 0x77, kPageBytes, 0x77));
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
    EXPECT_EQ(f.storage->deviceLevelMoves().promotedPages, 0U);
    EXPECT_EQ(movedBy(*f.storage, kHotLevel, gpuLo, MoveCause::kAlgorithm), 0U);
    reader->close();
}

// Mixed precision first N / last N with a host that holds low precision only (gpu.hi, gpu.lo, host.lo): the
// method's one cell gpu.hi -> gpu.lo is the algorithm's. Memory pressure moves nothing between the two GPU
// levels: pressure on gpu.hi touches nothing of gpu.lo and quantizes nothing (gpu.hi ends its chain here, so a
// block a suspended request still writes stays in gpu.hi); gpu.lo sends its own pages to the host by plain copies
// and gets them back by plain copies. Quantized once, never decoded.
TEST(KvCacheManagerV2MethodTest, FirstLastNWithALowHostPressureMovesNothingBetweenTheGpuLevels)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    std::vector<Lv> const levels{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo};
    LevelTableFixture f(levels, transferMethodCells(levels));
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    EXPECT_EQ(render(f.storage->transitionMatrix()), (Rows{". A:enc -", "- . P:copy", "- R:copy ."}));
    int const tokensPerBlock = f.manager->tokensPerBlock();
    Sequence sequence;
    auto writer = f.write(sequence, 1, 4);
    ASSERT_TRUE(writer->resize(5 * tokensPerBlock)); // a fifth block the request still writes
    EXPECT_EQ(transfer({writer.get()}, {{0, 1, 2, 3}}, gpuLo), (Results{std::vector<Tr>(4, Tr::kMoved)}));
    writer->suspend();
    auto const gpuLoFree = f.freeSlots(gpuLo);
    // Level 0 is asked for every slot but one: the block the suspended request still writes is held, and gpu.hi
    // ends its chain here, so that page stays (asking for all slots fails, as on main with a GPU only).
    {
        TypedVec<PoolGroupIndex, SlotCount> goals(f.storage->numPoolGroups(kHotLevel), SlotCount{0});
        goals[f.storage->getPoolGroupIndex(kHotLevel, lifeCycle)] = f.totalSlots(kHotLevel) - 1;
        f.storage->prepareFreeSlots(kHotLevel, goals);
        EXPECT_THROW(f.pressure(kHotLevel), OutOfPagesError);
    }
    EXPECT_EQ(f.freeSlots(gpuLo), gpuLoFree) << "pressure on gpu.hi does not touch gpu.lo";
    EXPECT_EQ(writer->pageInfo(lifeCycle)[4].level, 0) << "the block still written stays in gpu.hi";
    EXPECT_EQ(movedBy(*f.storage, kHotLevel, gpuLo, MoveCause::kPressure), 0U);
    EXPECT_EQ(movedBy(*f.storage, kHotLevel, hostLo, MoveCause::kPressure), 0U);
    f.pressure(gpuLo);
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(4, hostLo.value()));
    EXPECT_EQ(f.storage->movedPages(gpuLo, hostLo, lifeCycle, MoveCause::kPressure), 4U);
    ASSERT_TRUE(writer->resume(f.cuStream()));
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(4, gpuLo.value()));
    EXPECT_EQ(f.storage->movedPages(hostLo, gpuLo, lifeCycle, MoveCause::kReturn), 4U);
    EXPECT_EQ(f.codec->encodedPages, 4U) << "quantized once, by the algorithm";
    EXPECT_EQ(f.codec->decodedPages, 0U);
    for (CacheLevel const low : {gpuLo, hostLo})
    {
        EXPECT_EQ(movedBy(*f.storage, low, kHotLevel, MoveCause::kReturn), 0U);
    }
    writer->close();
}

// Mixed precision first N / last N on four levels: the method's one cell gpu.hi -> gpu.lo. Only the algorithm
// lowers a precision; memory pressure moves every page to the next level of its OWN precision, and a request gets
// it back at the shallowest level of its own precision. No decode, no quantization by pressure.
TEST(KvCacheManagerV2MethodTest, FirstLastNOnlyTheAlgorithmLowersPrecision)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    std::vector<Lv> const levels{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
    LevelTableFixture f(levels, transferMethodCells(levels));
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    CacheLevel const hostHi = f.at(Lv::kHostHi);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    EXPECT_EQ(render(f.storage->transitionMatrix()),
        (Rows{". A:enc P:pack -", "- . - P:copy", "R:unpack - . -", "- R:copy - ."}));
    // Six blocks; the algorithm keeps the first and the last one high.
    Sequence sequence;
    auto writer = f.write(sequence, 1, 6);
    EXPECT_EQ(transfer({writer.get()}, {{1, 2, 3, 4}}, gpuLo), (Results{std::vector<Tr>(4, Tr::kMoved)}));
    // Nothing else is the algorithm's: not the pressure cell, not a cell nobody defined.
    writer->suspend();
    EXPECT_EQ(transfer({writer.get()}, {{0}}, hostHi), (Results{{Tr::kNotAllowed}}));
    EXPECT_EQ(transfer({writer.get()}, {{0}}, hostLo), (Results{{Tr::kNotAllowed}}));
    EXPECT_EQ(transfer({writer.get()}, {{1}}, kHotLevel), (Results{{Tr::kNotAllowed}}));
    writer->close();
    f.pressure(kHotLevel);
    f.pressure(gpuLo);
    EXPECT_EQ(f.levelsOf(sequence),
        (std::vector<int>{hostHi.value(), hostLo.value(), hostLo.value(), hostLo.value(), hostLo.value(), hostHi.value()}));
    auto reader = f.read(sequence);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, gpuLo.value(), gpuLo.value(), gpuLo.value(), gpuLo.value(), 0}));
    // Pages by cause.
    EXPECT_EQ(f.storage->movedPages(kHotLevel, gpuLo, lifeCycle, MoveCause::kAlgorithm), 4U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostHi, lifeCycle, MoveCause::kPressure), 2U);
    EXPECT_EQ(f.storage->movedPages(gpuLo, hostLo, lifeCycle, MoveCause::kPressure), 4U);
    EXPECT_EQ(f.storage->movedPages(hostHi, kHotLevel, lifeCycle, MoveCause::kReturn), 2U);
    EXPECT_EQ(f.storage->movedPages(hostLo, gpuLo, lifeCycle, MoveCause::kReturn), 4U);
    // 0 pages quantized by pressure, 0 pages decoded into level 0.
    for (CacheLevel const low : {gpuLo, hostLo})
    {
        EXPECT_EQ(f.storage->movedPages(kHotLevel, low, lifeCycle, MoveCause::kPressure), 0U);
        EXPECT_EQ(movedBy(*f.storage, low, kHotLevel, MoveCause::kReturn), 0U);
        EXPECT_EQ(movedBy(*f.storage, low, kHotLevel, MoveCause::kPrefetch), 0U);
    }
    EXPECT_EQ(f.codec->encodedPages, 4U);
    EXPECT_EQ(f.codec->decodedPages, 0U);
    EXPECT_EQ(f.ops(), (Ops{4 + 4, 2, 4, 2, 0}));
    reader->close();
}

// The rule "an algorithm cell never decodes" is gone: a method (hot / cold) may define gpu.lo -> gpu.hi, and the
// general transfer takes it for a running request.
TEST(KvCacheManagerV2MethodTest, AMethodMayDefineTheDecodeIntoLevel0)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    std::vector<Lv> const levels{Lv::kGpuHi, Lv::kGpuLo};
    LevelTableFixture f(levels, routesOf(kKeep, {{0, 1, kByAlgorithm}, {1, 0, kByAlgorithm}}));
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    EXPECT_EQ(render(f.storage->transitionMatrix()), (Rows{". A:enc", "A:dec ."}));
    Sequence sequence;
    auto writer = f.write(sequence, 1, 3);
    EXPECT_EQ(transfer({writer.get()}, {{0, 1, 2}}, gpuLo), (Results{std::vector<Tr>(3, Tr::kMoved)}));
    EXPECT_EQ(writer->getBasePageIndices(lifeCycle)[1], kBadPageIndex.value());
    // Block 1 became hot again: the algorithm brings it back. The request reads it at level 0 from now on.
    EXPECT_EQ(transfer({writer.get()}, {{1}}, kHotLevel), (Results{{Tr::kMoved}}));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{gpuLo.value(), 0, gpuLo.value()}));
    EXPECT_EQ(f.storage->movedPages(gpuLo, kHotLevel, lifeCycle, MoveCause::kAlgorithm), 1U);
    EXPECT_EQ(f.codec->decodedPages, 1U);
    int const hotIndex = writer->getBasePageIndices(lifeCycle)[1];
    ASSERT_NE(hotIndex, kBadPageIndex.value());
    EXPECT_EQ(writer->getInPlacePageIndices(lifeCycle)[1], kBadPageIndex.value());
    EXPECT_TRUE(LevelTableFixture::holds(f.slotBytes(kHotLevel, SlotId{hotIndex}), sequence.pattern(1), kPageBytes / 2,
        HalvingColdPageCodec::kDecodedFill));
    // A request's return still does not take that cell: it is the algorithm's. A page of gpu.lo is read there.
    writer->suspend();
    ASSERT_TRUE(writer->resume(f.cuStream()));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{gpuLo.value(), 0, gpuLo.value()}));
    EXPECT_EQ(f.codec->decodedPages, 1U);
    writer->close();
}

// Six levels with first N / last N, and every kind of life cycle next to the full-history attention the method
// moves: a sliding window with sink tokens, recurrent state, a request region with a fixed slot count; and a
// request with a reuse scope of its own. Each life cycle follows the ONE matrix by its own rules: only the
// full-history pages are read in gpu.lo and moved there; everything else keeps its precision down to the disk and
// comes back to level 0 byte for byte.
TEST(KvCacheManagerV2MethodTest, SixLevelsWithSinksStateARegionAndARequestsOwnReuseScope)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    std::vector<Lv> const six{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo};
    constexpr int kRegionSlots = 3;
    constexpr size_t kSmallBytes = kPageBytes / 4;
    LevelTableFixture f(six, transferMethodCells(six),
        [](KVCacheManagerConfig& config)
        {
            for (auto& tier : config.cacheTiers)
            {
                std::visit([](auto& cfg) { cfg.quota = 24UL << 20; }, tier);
            }
            // Layer 1: a sliding window of two blocks with one block of sink tokens.
            AttentionLayerConfig window;
            window.layerId = 1;
            window.buffers.push_back(BufferConfig{"key", kSmallBytes, std::nullopt});
            window.slidingWindowSize = 2 * config.tokensPerBlock;
            window.numSinkTokens = config.tokensPerBlock;
            config.layers.emplace_back(std::move(window));
            // Layer 2: recurrent state, and a request region with a fixed slot count on the same layer.
            SsmLayerConfig state;
            state.layerId = 2;
            state.buffers.push_back(BufferConfig{"state", kSmallBytes, std::nullopt});
            config.layers.emplace_back(std::move(state));
            RegionConfig region{.name = "scratch", .fixedSlotCount = kRegionSlots};
            region.buffers.push_back(
                RegionBuffer{.layerId = 2, .buffer = BufferConfig{.role = "old_x", .size = kSmallBytes}});
            config.regions.push_back(std::move(region));
            config.commitMinSnapshot = true;
        });
    auto& manager = *f.manager;
    auto& storage = *f.storage;
    LifeCycleId const full = manager.getLayerGroupId(0);
    LifeCycleId const window = manager.getLayerGroupId(1);
    LifeCycleId const state = manager.getBufferGroupId(2, "state");
    LifeCycleId const region = storage.lifeCycles().regionLifeCycleId(0);
    ASSERT_EQ(full, LevelTableFixture::kLifeCycle);
    ASSERT_EQ(storage.numLifeCycles(), LifeCycleId{4});
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    CacheLevel const hostHi = f.at(Lv::kHostHi);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    CacheLevel const diskHi = f.at(Lv::kDiskHi);
    CacheLevel const diskLo = f.at(Lv::kDiskLo);
    std::vector<CacheLevel> const lowLevels{gpuLo, hostLo, diskLo};
    std::vector<LifeCycleId> const others{window, state, region};
    EXPECT_EQ(render(storage.transitionMatrix()),
        (Rows{". A:enc P:pack - - -", "- . - P:copy - -", "R:unpack - . - P:copy -", "- R:copy - . - P:copy",
            "R:unpack - A:copy - . -", "- R:copy - A:copy - ."}));

    // The rules of each life cycle, derived from the one matrix.
    EXPECT_TRUE(storage.isReadInPlaceLifeCycle(full));
    EXPECT_EQ(storage.readLevels(full), (std::vector<CacheLevel>{kHotLevel, gpuLo}));
    EXPECT_EQ(storage.transferableLayerGroups(gpuLo), (std::vector<LifeCycleId>{full}));
    EXPECT_EQ(storage.pressureChain(kHotLevel, full), (std::vector<CacheLevel>{hostHi, diskHi}));
    EXPECT_EQ(storage.pressureChain(gpuLo, full), (std::vector<CacheLevel>{hostLo, diskLo}));
    EXPECT_EQ(storage.returnLevel(diskLo, full), gpuLo);
    EXPECT_EQ(storage.returnLevel(diskHi, full), kHotLevel);
    for (LifeCycleId const lifeCycle : others)
    {
        SCOPED_TRACE(lifeCycle.value());
        EXPECT_FALSE(storage.isReadInPlaceLifeCycle(lifeCycle));
        EXPECT_EQ(storage.readLevels(lifeCycle), (std::vector<CacheLevel>{kHotLevel}));
        EXPECT_EQ(storage.returnLevel(hostHi, lifeCycle), kHotLevel);
        EXPECT_EQ(storage.returnLevel(diskHi, lifeCycle), kHotLevel);
    }
    // The region: a pool group of its own at level 0 with exactly the fixed slot count.
    auto const regionGroup = storage.getPoolGroupIndex(kHotLevel, region);
    for (LifeCycleId const lifeCycle : {full, window, state})
    {
        EXPECT_NE(storage.getPoolGroupIndex(kHotLevel, lifeCycle), regionGroup) << lifeCycle.value();
    }
    auto const regionTotal = [&]() { return storage.getStatistics(kHotLevel, regionGroup).total; };
    auto const regionFree = [&]() { return storage.getStatistics(kHotLevel, regionGroup).free; };
    EXPECT_EQ(regionTotal(), kRegionSlots);

    auto const movedInto = [&](LifeCycleId lifeCycle, std::vector<CacheLevel> const& destinations)
    {
        uint64_t pages = 0;
        for (CacheLevel src{0}; src < storage.numCacheLevels(); ++src)
        {
            for (CacheLevel const dst : destinations)
            {
                for (size_t cause = 0; cause < kNumMoveCauses; ++cause)
                {
                    pages += src == dst ? 0 : storage.movedPages(src, dst, lifeCycle, static_cast<MoveCause>(cause));
                }
            }
        }
        return pages;
    };
    // Where the state of a request lives at level 0.
    auto const stateAddress = [&](KvCache const& cache)
    {
        return manager.getMemPoolBaseAddress(2, "state")
            + static_cast<size_t>(cache.getSsmBlockBaseIndex(state)) * manager.getPageIndexScale(2, "state")
            * manager.getPageStride(2, "state");
    };
    auto const stateBytes = [&](KvCache const& cache)
    {
        EXPECT_EQ(cudaStreamSynchronize(f.stream), cudaSuccess);
        std::vector<uint8_t> bytes(kSmallBytes);
        EXPECT_EQ(cudaMemcpy(bytes.data(), reinterpret_cast<void const*>(stateAddress(cache)), bytes.size(),
                      cudaMemcpyDeviceToHost),
            cudaSuccess);
        return bytes;
    };

    // One request writes six blocks: the full-history pages (pattern per block), and its state. It holds one
    // slot of the region while it lives.
    constexpr int kBlocks = 6;
    int const tokensPerBlock = manager.tokensPerBlock();
    Sequence sequence;
    sequence.id = 1;
    for (int token = 0; token < kBlocks * tokensPerBlock; ++token)
    {
        sequence.tokens.emplace_back(TokenId{1000 + token});
    }
    auto writer = manager.createKvCache({}, {}, f.nextRequestId++);
    ASSERT_TRUE(writer->resume(f.cuStream()));
    ASSERT_TRUE(writer->resize(static_cast<int>(sequence.tokens.size())));
    EXPECT_EQ(regionFree(), kRegionSlots - 1);
    auto const hotGroup = storage.getPoolGroupIndex(kHotLevel, full);
    for (int block = 0; block < kBlocks; ++block)
    {
        SlotId const slot{writer->getBasePageIndices(full)[block]};
        auto const address = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotGroup, slot, PoolIndex{0}));
        ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), sequence.pattern(block), kPageBytes, f.stream),
            cudaSuccess);
    }
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(stateAddress(*writer)), 0x5A, kSmallBytes, f.stream), cudaSuccess);
    writer->commit(toSpan(sequence.tokens));
    for (int block = 0; block < kBlocks; ++block)
    {
        sequence.blocks.push_back(writer->blocks()[BlockOrdinal{block}].treeBlock);
    }
    // The window layer holds its sink block and its window, not the blocks that slid out.
    auto const windowInfo = writer->pageInfo(window);
    ASSERT_EQ(windowInfo.size(), static_cast<size_t>(kBlocks));
    EXPECT_EQ(windowInfo[0].level, 0) << "the sink block";
    EXPECT_EQ(windowInfo[kBlocks - 1].level, 0) << "the newest block";
    EXPECT_EQ(windowInfo[1].level, -1) << "slid out of the window";

    // The method moves blocks 1 to 4: only the full-history pages go, each quantized once.
    EXPECT_EQ(transfer({writer.get()}, {{1, 2, 3, 4}}, gpuLo), (Results{std::vector<Tr>(4, Tr::kMoved)}));
    EXPECT_EQ(storage.movedPages(kHotLevel, gpuLo, full, MoveCause::kAlgorithm), 4U);
    EXPECT_EQ(f.codec->encodedPages, 4U);
    for (LifeCycleId const lifeCycle : others)
    {
        EXPECT_EQ(movedInto(lifeCycle, lowLevels), 0U) << lifeCycle.value();
    }
    // A block of the window layer inside the moved range stays where it is: the transfer to gpu.lo selects the
    // layer groups read there.
    EXPECT_EQ(writer->pageInfo(window)[kBlocks - 1].level, 0);
    writer->close();
    EXPECT_EQ(regionFree(), kRegionSlots) << "a request region is the request's own: returned when it closes";
    EXPECT_EQ(regionTotal(), kRegionSlots);

    // Memory pressure on every pool group, level by level, down to the two disk levels. Every page falls to the
    // next level of its own precision; nothing is quantized.
    auto const pressureAll = [&](CacheLevel level)
    {
        TypedVec<PoolGroupIndex, SlotCount> goals(storage.numPoolGroups(level), SlotCount{0});
        for (PoolGroupIndex pgIdx{0}; pgIdx < goals.size(); ++pgIdx)
        {
            goals[pgIdx] = storage.getStatistics(level, pgIdx).total;
        }
        storage.prepareFreeSlots(level, goals);
    };
    pressureAll(kHotLevel);
    pressureAll(gpuLo);
    pressureAll(hostHi);
    pressureAll(hostLo);
    EXPECT_EQ(f.levelsOf(sequence),
        (std::vector<int>{diskHi.value(), diskLo.value(), diskLo.value(), diskLo.value(), diskLo.value(), diskHi.value()}));
    EXPECT_EQ(f.codec->encodedPages, 4U) << "memory pressure quantized nothing";
    for (LifeCycleId const lifeCycle : others)
    {
        EXPECT_EQ(movedInto(lifeCycle, lowLevels), 0U) << "life cycle " << lifeCycle.value() << " never enters a LOW level";
    }
    EXPECT_GT(movedInto(window, {hostHi}), 0U);
    EXPECT_GT(movedInto(state, {hostHi}), 0U);
    EXPECT_EQ(movedInto(region, {gpuLo, hostHi, hostLo, diskHi, diskLo}), 0U) << "a region slot does not leave level 0";
    EXPECT_EQ(regionTotal(), kRegionSlots);

    // A new request reuses the prompt: the high pages come back unpacked into level 0, the low pages by a plain
    // copy into gpu.lo, the window and the state at level 0 as they were. No decode of a LOW page.
    auto reader = manager.createKvCache({}, toSpan(sequence.tokens), f.nextRequestId++);
    EXPECT_EQ(reader->numCommittedTokens(), static_cast<int>(sequence.tokens.size()));
    ASSERT_TRUE(reader->resume(f.cuStream()));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, gpuLo.value(), gpuLo.value(), gpuLo.value(), gpuLo.value(), 0}));
    EXPECT_EQ(f.codec->decodedPages, 0U);
    EXPECT_EQ(f.codec->encodedPages, 4U);
    EXPECT_EQ(storage.movedPages(diskLo, gpuLo, full, MoveCause::kReturn), 4U);
    EXPECT_EQ(storage.movedPages(diskHi, kHotLevel, full, MoveCause::kReturn), 2U);
    for (CacheLevel const low : lowLevels)
    {
        EXPECT_EQ(movedBy(storage, low, kHotLevel, MoveCause::kReturn), 0U) << low.value();
    }
    EXPECT_EQ(reader->pageInfo(window)[0].level, 0);
    EXPECT_EQ(reader->pageInfo(window)[kBlocks - 1].level, 0);
    EXPECT_TRUE(LevelTableFixture::holds(stateBytes(*reader), 0x5A, kSmallBytes, 0)) << "the state, byte for byte";
    auto const inPlace = reader->getInPlacePageIndices(full);
    for (int block = 0; block < kBlocks; ++block)
    {
        SCOPED_TRACE(block);
        int const hotIndex = reader->getBasePageIndices(full)[block];
        if (block == 0 || block == kBlocks - 1)
        {
            ASSERT_NE(hotIndex, kBadPageIndex.value());
            EXPECT_TRUE(LevelTableFixture::holds(f.slotBytes(kHotLevel, SlotId{hotIndex}), sequence.pattern(block), kPageBytes, 0));
        }
        else
        {
            EXPECT_EQ(hotIndex, kBadPageIndex.value());
            ASSERT_NE(inPlace[block], kBadPageIndex.value());
            EXPECT_TRUE(LevelTableFixture::holds(f.slotBytes(gpuLo, SlotId{inPlace[block]}), sequence.pattern(block), kPageBytes / 2, 0));
        }
    }
    EXPECT_EQ(regionFree(), kRegionSlots - 1);
    reader->close();

    // A request with a reuse scope of its own (a salt): its blocks are another prompt for the tree. The method
    // moves them by scope and prompt; the same tokens under another scope are not touched and not found.
    ReuseScope const own{std::nullopt, std::string("request-7")};
    ReuseScope const other{std::nullopt, std::string("request-8")};
    auto salted = manager.createKvCache(own, {}, f.nextRequestId++);
    EXPECT_EQ(salted->numCommittedTokens(), 0) << "nothing of the unsalted prompt is reused";
    ASSERT_TRUE(salted->resume(f.cuStream()));
    ASSERT_TRUE(salted->resize(static_cast<int>(sequence.tokens.size())));
    salted->commit(toSpan(sequence.tokens));
    salted->close();
    EXPECT_EQ(manager.reusePageInfo(own, toSpan(sequence.tokens), full).first, static_cast<int>(sequence.tokens.size()));
    EXPECT_EQ(manager.reusePageInfo(other, toSpan(sequence.tokens), full).first, 0);
    uint64_t const movedBefore = storage.movedPages(kHotLevel, gpuLo, full, MoveCause::kAlgorithm);
    auto const byScope = manager.transferReuse(own, toSpan(sequence.tokens), gpuLo);
    EXPECT_EQ(byScope.first, static_cast<int>(sequence.tokens.size()));
    EXPECT_EQ(byScope.second, std::vector<Tr>(static_cast<size_t>(kBlocks), Tr::kMoved));
    EXPECT_EQ(storage.movedPages(kHotLevel, gpuLo, full, MoveCause::kAlgorithm), movedBefore + kBlocks);
    EXPECT_EQ(manager.transferReuse(other, toSpan(sequence.tokens), gpuLo).first, 0);
    // The unsalted prompt's pages are where the reader left them.
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, gpuLo.value(), gpuLo.value(), gpuLo.value(), gpuLo.value(), 0}));
    for (LifeCycleId const lifeCycle : others)
    {
        EXPECT_EQ(movedInto(lifeCycle, lowLevels), 0U) << lifeCycle.value();
    }
    EXPECT_EQ(f.codec->decodedPages, 0U);
}

// ---------------------------------------------------------------------------
// A page's own pressure target (TransitionKind::kPagePressure, Page::pressureTarget)
// ---------------------------------------------------------------------------

constexpr auto kByPagePressure = TransitionKind::kPagePressure;

//! Cold page with a kept window (gpu.hi, host.hi, host.lo(, disk.hi, disk.lo)): the cells of cold page offloading
//! (the successor of level 0 is host.lo, quantize; every LOW level is decoded back into level 0), and a page that
//! names host.hi goes there as it is. Everything else is the base default.
LevelRouteConfig windowRoutes(std::vector<Lv> const& levels)
{
    auto routes = routesOf(kKeep,
        {{0, indexOf(levels, Lv::kHostLo), kByPressure}, {0, indexOf(levels, Lv::kHostHi), kByPagePressure}});
    for (int level = 1; level < static_cast<int>(levels.size()); ++level)
    {
        if (precisionOf(levels[static_cast<size_t>(level)]) == kLow)
        {
            routes.transitions.push_back({level, 0, kOnReturn});
        }
    }
    return routes;
}

std::vector<BlockOrdinal> ordinalsOf(std::vector<int> const& blocks)
{
    std::vector<BlockOrdinal> ordinals;
    for (int block : blocks)
    {
        ordinals.emplace_back(block);
    }
    return ordinals;
}

std::vector<int> targetsOf(std::vector<PageInfo> const& info)
{
    std::vector<int> targets;
    for (auto const& page : info)
    {
        targets.push_back(page.pressureTarget);
    }
    return targets;
}

//! Ask `level` for `count` free slots of the fixture's layer group: pressure takes exactly what is missing.
void askFor(LevelTableFixture& f, CacheLevel level, SlotCount count)
{
    TypedVec<PoolGroupIndex, SlotCount> goals(f.storage->numPoolGroups(level), SlotCount{0});
    goals[f.storage->getPoolGroupIndex(level, LevelTableFixture::kLifeCycle)] = count;
    f.storage->prepareFreeSlots(level, goals);
}

int countAt(LevelTableFixture const& f, Sequence const& sequence, CacheLevel level)
{
    auto const levels = f.levelsOf(sequence);
    return static_cast<int>(std::count(levels.begin(), levels.end(), level.value()));
}

std::vector<int> queuedSlots(LevelTableFixture const& f, CacheLevel level)
{
    std::vector<int> slots;
    for (auto const& page : f.manager->queuedPageInfo(level, LevelTableFixture::kLifeCycle, 64))
    {
        slots.push_back(page.slot);
    }
    return slots;
}

// The matrix: a row may hold pressure entries that only a page that names them takes, next to its one successor.
TEST(KvCacheManagerV2PressureTargetTest, RulesARowMayHoldPressureEntriesAPageHasToName)
{
    std::vector<Lv> const three{Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo};
    std::vector<Lv> const five{Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo};
    std::vector<Lv> const six{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo};
    // Cold page with a kept window, without and with a disk. Below level 0: the base default.
    auto matrix = matrixOf(three, windowRoutes(three));
    EXPECT_EQ(render(matrix), (Rows{". T:pack P:enc", "R:unpack . -", "R:dec - ."}));
    EXPECT_EQ(matrix.pressureSuccessor(kHotLevel), CacheLevel{2});
    EXPECT_EQ(matrix.pressureTargets(kHotLevel), (std::vector<CacheLevel>{CacheLevel{2}, CacheLevel{1}}));
    EXPECT_TRUE(matrix.pressureTargets(CacheLevel{1}).empty());
    EXPECT_EQ(matrix.chainOf(kHotLevel), (std::vector<CacheLevel>{CacheLevel{2}}));
    EXPECT_TRUE(matrix.pressureMay(kHotLevel, CacheLevel{1}));
    EXPECT_TRUE(matrix.pressureMay(kHotLevel, CacheLevel{2}));
    EXPECT_FALSE(matrix.pressureMay(CacheLevel{1}, CacheLevel{2}));
    EXPECT_FALSE(matrix.pressureMay(CacheLevel{1}, CacheLevel{1}));
    EXPECT_FALSE(matrix.algorithmMay(kHotLevel, CacheLevel{1})) << "an algorithm's transfer does not take it";
    EXPECT_FALSE(matrix.prefetchMay(kHotLevel, CacheLevel{1}));
    EXPECT_TRUE(matrix.hasPagePressure());
    matrix = matrixOf(five, windowRoutes(five));
    EXPECT_EQ(render(matrix),
        (Rows{". T:pack P:enc - -", "R:unpack . - P:copy -", "R:dec - . - P:copy", "R:unpack A:copy - . -",
            "R:dec - A:copy - ."}));
    EXPECT_EQ(matrix.pressureTargets(kHotLevel), (std::vector<CacheLevel>{CacheLevel{2}, CacheLevel{1}}));
    EXPECT_EQ(matrix.pressureTargets(CacheLevel{1}), (std::vector<CacheLevel>{CacheLevel{3}}));
    // The order of the entries does not matter.
    EXPECT_EQ(render(matrixOf(three, routesOf(kKeep, {{2, 0, kOnReturn}, {0, 1, kByPagePressure}, {0, 2, kByPressure}}))),
        (Rows{". T:pack P:enc", "R:unpack . -", "R:dec - ."}));
    // Six levels, two rows with such an entry: a level-0 page may name host.lo (quantized on the way out), a
    // gpu.lo page may name disk.lo (past host.lo). The successors stay the base default.
    matrix = matrixOf(six, routesOf(kKeep, {{0, 1, kByAlgorithm}, {0, 3, kByPagePressure}, {1, 5, kByPagePressure}}));
    EXPECT_EQ(render(matrix),
        (Rows{". A:enc P:pack T:enc - -", "- . - P:copy - T:copy", "R:unpack - . - P:copy -", "- R:copy - . - P:copy",
            "R:unpack - A:copy - . -", "- R:copy - A:copy - ."}));
    EXPECT_EQ(matrix.pressureTargets(kHotLevel), (std::vector<CacheLevel>{CacheLevel{2}, CacheLevel{3}}));
    EXPECT_EQ(matrix.pressureTargets(CacheLevel{1}), (std::vector<CacheLevel>{CacheLevel{3}, CacheLevel{5}}));
    EXPECT_EQ(matrix.pressureSuccessor(kHotLevel), CacheLevel{2});
    EXPECT_EQ(matrix.pressureSuccessor(CacheLevel{1}), CacheLevel{3});
    // Without such an entry nothing changes.
    EXPECT_FALSE(matrixOf(six, everyCell(six)).hasPagePressure());
    EXPECT_EQ(matrixOf(six, everyCell(six)).pressureTargets(kHotLevel), (std::vector<CacheLevel>{CacheLevel{2}}));

    auto const refuse = [&](std::vector<Lv> const& levels, std::vector<TransitionOverride> cells, char const* why)
    {
        EXPECT_THROW(matrixOf(levels, routesOf(kKeep, cells)), std::invalid_argument) << why;
    };
    // host.hi was the successor of level 0; made an entry a page has to name, the row is left without a successor.
    refuse(three, {{0, 1, kByPagePressure}}, "a row with such an entry keeps its successor");
    refuse(five, {{2, 0, kByPagePressure}}, "memory pressure only moves pages deeper");
    refuse(five, {{0, 2, kByPressure}, {0, 1, kByPagePressure}, {1, 2, kByPagePressure}}, "host.hi -> host.lo has no conversion");
    refuse(three, {{0, 1, kByPressure}, {0, 2, kByPressure}}, "still one successor per row");
    refuse(three, {{0, 2, kByPressure}, {0, 1, static_cast<TransitionKind>(6)}}, "not a kind");
    try
    {
        matrixOf(three, routesOf(kKeep, {{0, 1, kByPagePressure}}));
        ADD_FAILURE() << "no successor";
    }
    catch (std::invalid_argument const& error)
    {
        EXPECT_NE(std::string(error.what()).find("no pressure successor"), std::string::npos) << error.what();
    }
    // Such an entry needs a precision list, as every route does.
    EXPECT_THROW(matrixOf({Lv::kGpuHi, Lv::kHostHi, Lv::kDiskHi},
                     routesOf(kKeep, {{0, 2, kByPagePressure}}), /*withPrecisions=*/false),
        std::invalid_argument);
}

// One eviction, two destinations: the pages that name host.hi go there as they are, every other page takes the
// successor of level 0 and is quantized. The victims are still the first pages of the queue.
TEST(KvCacheManagerV2PressureTargetTest, MarkedPagesTakeTheirTargetAndTheOthersTheSuccessorInOneEviction)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo}, windowRoutes({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo}));
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const hostHi = f.at(Lv::kHostHi);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    auto const moved = [&](CacheLevel src, CacheLevel dst, MoveCause cause)
    { return f.storage->movedPages(src, dst, lifeCycle, cause); };
    EXPECT_EQ(render(f.storage->transitionMatrix()), (Rows{". T:pack P:enc", "R:unpack . -", "R:dec - ."}));
    EXPECT_EQ(f.storage->evictionSuccessor(kHotLevel), hostLo);
    EXPECT_EQ(f.storage->pressureTarget(kHotLevel, lifeCycle), hostLo) << "the chain of a layer group is the successor's";
    ASSERT_EQ(f.totalSlots(kHotLevel), 8);

    // Nothing marked: every page takes the successor, the other pressure entry is never used.
    Sequence plain;
    f.write(plain, 1, 2)->close();
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(plain), std::vector<int>(2, hostLo.value()));
    EXPECT_EQ(moved(kHotLevel, hostHi, MoveCause::kPressure), 0U);
    EXPECT_EQ(moved(kHotLevel, hostLo, MoveCause::kPressure), 2U);
    EXPECT_EQ(f.codec->encodedPages, 2U);

    // Six blocks; the kept head and tail (blocks 0, 1 and 5) name host.hi.
    Sequence sequence;
    auto writer = f.write(sequence, 2, 6);
    EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({0, 1, 5}), hostHi), 3);
    EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({0, 1, 5}), hostHi), 0) << "already written";
    EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({9}), hostHi), 0) << "no such block";
    EXPECT_EQ(targetsOf(writer->pageInfo(lifeCycle)), (std::vector<int>{1, 1, -1, -1, -1, 1}));
    auto const lockedInfo = writer->pageInfo(lifeCycle);
    EXPECT_EQ(lockedInfo[0].level, 0) << "writing the mark moves nothing";
    EXPECT_EQ(lockedInfo[0].status, static_cast<uint8_t>(PageStatus::LOCKED));
    writer->close();
    auto const queueBefore = queuedSlots(f, kHotLevel);
    ASSERT_EQ(queueBefore.size(), 6U);
    // Level 0 has two free slots. Asked for five, it gives up the three pages at the head of its queue: a closed
    // request lets go of its last block first, so blocks 5, 4, 3. Block 5 names host.hi, the other two do not.
    ASSERT_EQ(f.freeSlots(kHotLevel), 2);
    askFor(f, kHotLevel, 5);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, 0, 0, hostLo.value(), hostLo.value(), hostHi.value()}));
    EXPECT_EQ(moved(kHotLevel, hostHi, MoveCause::kPressure), 1U);
    EXPECT_EQ(moved(kHotLevel, hostLo, MoveCause::kPressure), 2U + 2U);
    EXPECT_EQ(f.codec->encodedPages, 2U + 2U);
    EXPECT_EQ(queuedSlots(f, kHotLevel), (std::vector<int>{queueBefore[3], queueBefore[4], queueBefore[5]}))
        << "the rest of the queue keeps its order";
    // The rest of level 0.
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(sequence),
        (std::vector<int>{hostHi.value(), hostHi.value(), hostLo.value(), hostLo.value(), hostLo.value(), hostHi.value()}));
    EXPECT_EQ(moved(kHotLevel, hostHi, MoveCause::kPressure), 3U);
    EXPECT_EQ(moved(kHotLevel, hostLo, MoveCause::kPressure), 2U + 3U);
    EXPECT_EQ(f.codec->encodedPages, 2U + 3U) << "the marked pages were not quantized";
    EXPECT_EQ(f.pageBytes(hostLo), kPageBytes / 2);
    for (int block = 0; block < 6; ++block)
    {
        EXPECT_TRUE(f.storedPageIsIntact(sequence, block)) << block;
    }
    // Every block is in exactly one level: host.hi holds the three marked pages and nothing else.
    EXPECT_EQ(f.totalSlots(hostHi) - f.freeSlots(hostHi), 3);
    EXPECT_EQ(f.totalSlots(hostLo) - f.freeSlots(hostLo), 2 + 3);
    EXPECT_EQ(f.freeSlots(kHotLevel), 8);
    // The mark is still on the pages (the tree's pages now): read through the prompt.
    auto [tokens, info] = f.manager->reusePageInfo({}, toSpan(sequence.tokens), lifeCycle);
    EXPECT_EQ(tokens, 6 * f.manager->tokensPerBlock());
    EXPECT_EQ(targetsOf(info), (std::vector<int>{1, 1, -1, -1, -1, 1}));

    // A request takes them back: the high pages are unpacked (every byte), the low ones decoded (the codec's loss).
    auto reader = f.read(sequence);
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(6, 0));
    EXPECT_EQ(moved(hostHi, kHotLevel, MoveCause::kReturn), 3U);
    EXPECT_EQ(moved(hostLo, kHotLevel, MoveCause::kReturn), 3U);
    EXPECT_EQ(f.codec->decodedPages, 3U);
    for (int block = 0; block < 6; ++block)
    {
        bool const kept = block < 2 || block == 5;
        EXPECT_TRUE(LevelTableFixture::holds(f.pageBytesOf(*f.page(sequence, block)), sequence.pattern(block),
            kept ? kPageBytes : kPageBytes / 2, kept ? 0 : HalvingColdPageCodec::kDecodedFill))
            << block;
    }
    EXPECT_EQ(targetsOf(reader->pageInfo(lifeCycle)), (std::vector<int>{1, 1, -1, -1, -1, 1}));
    // Pushed out again: the same places, because the marks stayed.
    reader->close();
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(sequence),
        (std::vector<int>{hostHi.value(), hostHi.value(), hostLo.value(), hostLo.value(), hostLo.value(), hostHi.value()}));
    EXPECT_EQ(moved(kHotLevel, hostHi, MoveCause::kPressure), 6U);
    EXPECT_EQ(f.codec->encodedPages, 2U + 6U);
}

// The marks of pages nobody holds are written through the prompt; clearing gives a page back to the successor;
// and StorageManager::forceEvict (the shrink path) follows the marks as well.
TEST(KvCacheManagerV2PressureTargetTest, TheMarkIsWrittenAlongAPromptAndCleared)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo}, windowRoutes({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo}));
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    auto& manager = *f.manager;
    CacheLevel const hostHi = f.at(Lv::kHostHi);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    Sequence sequence;
    f.write(sequence, 1, 4)->close();
    EXPECT_EQ(manager.setReusePressureTarget({}, toSpan(sequence.tokens), hostHi), 4);
    EXPECT_EQ(targetsOf(manager.reusePageInfo({}, toSpan(sequence.tokens), lifeCycle).second), std::vector<int>(4, 1));
    // A shorter prompt reaches the first two blocks only: they are cleared, the other two keep the mark.
    std::vector<TokenIdExt> const head(sequence.tokens.begin(), sequence.tokens.begin() + 2 * manager.tokensPerBlock());
    EXPECT_EQ(manager.setReusePressureTarget({}, toSpan(head), std::nullopt), 2);
    EXPECT_EQ(manager.setReusePressureTarget({}, toSpan(head), std::nullopt), 0) << "nothing left to clear";
    EXPECT_EQ(targetsOf(manager.reusePageInfo({}, toSpan(sequence.tokens), lifeCycle).second),
        (std::vector<int>{-1, -1, 1, 1}));
    // The queue did not change: a mark is not a priority.
    auto const queued = manager.queuedPageInfo(kHotLevel, lifeCycle, 16);
    ASSERT_EQ(queued.size(), 4U);
    EXPECT_EQ(queued[0].slot, f.page(sequence, 3)->slotId().value());
    EXPECT_EQ(queued[0].pressureTarget, 1);
    EXPECT_EQ(queued[0].priority, kPriorityDefault);
    // forceEvict takes the two pages at the head of the queue (blocks 3 and 2, both marked), then two more.
    TypedVec<PoolGroupIndex, SlotCount> two(f.storage->numPoolGroups(kHotLevel), SlotCount{0});
    two[f.storage->getPoolGroupIndex(kHotLevel, lifeCycle)] = 2;
    f.storage->forceEvict(kHotLevel, two);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, 0, hostHi.value(), hostHi.value()}));
    f.storage->forceEvict(kHotLevel, two);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{hostLo.value(), hostLo.value(), hostHi.value(), hostHi.value()}));
    EXPECT_EQ(f.codec->encodedPages, 2U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostHi, lifeCycle, MoveCause::kPressure), 2U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostLo, lifeCycle, MoveCause::kPressure), 2U);
    // A request's own call clears as well, on the pages it has locked.
    auto reader = f.read(sequence);
    EXPECT_EQ(targetsOf(reader->pageInfo(lifeCycle)), (std::vector<int>{-1, -1, 1, 1}));
    EXPECT_EQ(reader->setBlockPressureTarget(ordinalsOf({0, 2}), std::nullopt), 1);
    EXPECT_EQ(targetsOf(reader->pageInfo(lifeCycle)), (std::vector<int>{-1, -1, -1, 1}));
    reader->close();
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{hostLo.value(), hostLo.value(), hostLo.value(), hostHi.value()}));
}

// What is refused, and what is left as it is.
TEST(KvCacheManagerV2PressureTargetTest, AnInvalidTargetIsRefused)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LifeCycleId const full{0};
    LifeCycleId const window{1};
    // Five levels; a second layer group (a sliding window, pages of another size) that holds no slots at host.hi.
    LevelTableFixture f({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo},
        windowRoutes({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo}),
        [](KVCacheManagerConfig& config)
        {
            AttentionLayerConfig layer;
            layer.layerId = 1;
            layer.slidingWindowSize = 2 * config.tokensPerBlock;
            layer.buffers.push_back(BufferConfig{"key", kPageBytes / 2, std::nullopt});
            config.layers.emplace_back(std::move(layer));
            config.cacheTierSkippedLayerGroups = {{}, {1}, {}, {1}, {}};
        });
    auto& manager = *f.manager;
    CacheLevel const hostHi = f.at(Lv::kHostHi);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    CacheLevel const diskHi = f.at(Lv::kDiskHi);
    ASSERT_EQ(f.storage->numLifeCycles(), LifeCycleId{2});
    ASSERT_FALSE(f.storage->holdsLayerGroup(hostHi, window));
    ASSERT_TRUE(f.storage->holdsLayerGroup(hostLo, window));
    Sequence sequence;
    auto writer = f.write(sequence, 1, 2);
    auto const none = std::vector<int>{-1, -1};
    // A level that does not exist; a layer group that does not exist.
    EXPECT_THROW(writer->setBlockPressureTarget(ordinalsOf({0}), CacheLevel{5}), std::out_of_range);
    EXPECT_THROW(writer->setBlockPressureTarget(ordinalsOf({0}), CacheLevel{-1}), std::out_of_range);
    EXPECT_THROW(writer->setBlockPressureTarget(ordinalsOf({0}), hostHi, {LayerGroupId{2}}), std::out_of_range);
    EXPECT_THROW(manager.setReusePressureTarget({}, toSpan(sequence.tokens), CacheLevel{5}), std::out_of_range);
    EXPECT_THROW(manager.setReusePressureTarget({}, toSpan(sequence.tokens), hostHi, {LayerGroupId{2}}), std::out_of_range);
    // A level no pressure entry leads into: nobody could ever name it.
    EXPECT_THROW(writer->setBlockPressureTarget(ordinalsOf({0}), kHotLevel), std::invalid_argument);
    EXPECT_THROW(manager.setReusePressureTarget({}, toSpan(sequence.tokens), kHotLevel), std::invalid_argument);
    EXPECT_EQ(targetsOf(writer->pageInfo(full)), none);
    // A level that pressure reaches, but not from where the page is: disk.hi is the successor of host.hi, and
    // level 0 has no pressure entry to it. The page is left as it is.
    EXPECT_FALSE(f.storage->transitionMatrix().pressureMay(kHotLevel, diskHi));
    EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({0, 1}), diskHi), 0);
    EXPECT_EQ(targetsOf(writer->pageInfo(full)), none);
    // The layer group without slots at host.hi is left as it is; the other one takes the mark.
    EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({0}), hostHi, {window}), 0);
    EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({0}), hostHi), 1);
    EXPECT_EQ(targetsOf(writer->pageInfo(full)), (std::vector<int>{1, -1}));
    EXPECT_EQ(targetsOf(writer->pageInfo(window)), none);
    EXPECT_FALSE(f.storage->pressureTargetAllowed(*f.page(sequence, 1), diskHi));
    EXPECT_TRUE(f.storage->pressureTargetAllowed(*f.page(sequence, 1), hostHi));
    EXPECT_TRUE(f.storage->pressureTargetAllowed(*f.page(sequence, 1), hostLo)) << "the successor is a pressure entry";
    // Naming the successor is allowed and changes nothing about where the page goes.
    EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({1}), hostLo, {full}), 1);
    writer->close();
    // Every pool group of level 0 is asked for all of its slots (the two layer groups have pool groups of their own).
    TypedVec<PoolGroupIndex, SlotCount> everything(f.storage->numPoolGroups(kHotLevel), SlotCount{0});
    for (PoolGroupIndex pgIdx{0}; pgIdx < everything.size(); ++pgIdx)
    {
        everything[pgIdx] = f.storage->getStatistics(kHotLevel, pgIdx).total;
    }
    f.storage->prepareFreeSlots(kHotLevel, everything);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{hostHi.value(), hostLo.value()}));
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostLo, window, MoveCause::kPressure), 2U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostHi, window, MoveCause::kPressure), 0U);
    // The page at host.hi cannot name host.hi (it is there), but it can name the successor of host.hi.
    EXPECT_EQ(manager.setReusePressureTarget({}, toSpan(sequence.tokens), hostHi, {full}), 0);
    EXPECT_EQ(targetsOf(manager.reusePageInfo({}, toSpan(sequence.tokens), full).second), (std::vector<int>{1, -1}))
        << "the mark of block 1 named the level it was quantized into: gone";
    EXPECT_EQ(manager.setReusePressureTarget({}, toSpan(sequence.tokens), diskHi, {full}), 1);
    EXPECT_EQ(targetsOf(manager.reusePageInfo({}, toSpan(sequence.tokens), full).second), (std::vector<int>{3, -1}));
    // A closed request.
    EXPECT_THROW(writer->setBlockPressureTarget(ordinalsOf({0}), hostHi), LogicError);

    // A manager without a level list (main's layout): its matrix has one pressure entry per row and no entry a page
    // has to name; the successor can be named, anything else is left alone, and eviction is what it was.
    LevelTableFixture traditional({Lv::kGpuHi, Lv::kHostHi, Lv::kDiskHi}, std::nullopt,
        [](KVCacheManagerConfig& config) { config.cacheTierPrecisions.clear(); });
    ASSERT_FALSE(traditional.storage->hasLevelTable());
    EXPECT_FALSE(traditional.storage->transitionMatrix().hasPagePressure());
    Sequence other;
    auto second = traditional.write(other, 1, 2);
    EXPECT_EQ(second->setBlockPressureTarget(ordinalsOf({0, 1}), CacheLevel{2}), 0) << "level 0 has no entry to the disk";
    EXPECT_EQ(second->setBlockPressureTarget(ordinalsOf({0}), CacheLevel{1}), 1);
    second->close();
    traditional.pressure(kHotLevel);
    EXPECT_EQ(traditional.levelsOf(other), std::vector<int>(2, 1));
}

// The life of a mark: it stays on the page through the commit of its block, suspend and resume, and every move that
// keeps the precision (down the high chain to the disk and back); a quantization ends it.
TEST(KvCacheManagerV2PressureTargetTest, TheMarkStaysWithThePageUntilItIsQuantized)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo},
        windowRoutes({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo}));
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    int const tokensPerBlock = f.manager->tokensPerBlock();
    int const hostHi = f.at(Lv::kHostHi).value();
    int const hostLo = f.at(Lv::kHostLo).value();
    int const diskHi = f.at(Lv::kDiskHi).value();
    int const diskLo = f.at(Lv::kDiskLo).value();
    auto const levelsOf = [&](KvCache const& request)
    {
        std::vector<int> levels;
        for (auto const& page : request.pageInfo(lifeCycle))
        {
            levels.push_back(page.level);
        }
        return levels;
    };
    // Two committed blocks and a third one the request still writes. Blocks 1 and 2 name host.hi.
    Sequence sequence;
    auto writer = f.write(sequence, 1, 2);
    ASSERT_TRUE(writer->resize(3 * tokensPerBlock));
    EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({1, 2}), CacheLevel{hostHi}), 2);
    auto info = writer->pageInfo(lifeCycle);
    EXPECT_FALSE(info[2].committed);
    EXPECT_EQ(targetsOf(info), (std::vector<int>{-1, 1, 1}));
    // The third block is committed: another page object in the same slot, the same mark.
    std::vector<TokenIdExt> thirdBlock;
    for (int token = 2 * tokensPerBlock; token < 3 * tokensPerBlock; ++token)
    {
        thirdBlock.emplace_back(TokenId{1000 + token});
        sequence.tokens.emplace_back(TokenId{1000 + token});
    }
    writer->commit(toSpan(thirdBlock));
    sequence.blocks.push_back(writer->blocks()[BlockOrdinal{2}].treeBlock);
    info = writer->pageInfo(lifeCycle);
    EXPECT_TRUE(info[2].committed && info[2].full);
    EXPECT_EQ(targetsOf(info), (std::vector<int>{-1, 1, 1}));
    // Suspended and pushed off the GPU: block 0 is quantized, blocks 1 and 2 keep their bytes.
    writer->suspend();
    f.pressure(kHotLevel);
    EXPECT_EQ(levelsOf(*writer), (std::vector<int>{hostLo, hostHi, hostHi}));
    EXPECT_EQ(targetsOf(writer->pageInfo(lifeCycle)), (std::vector<int>{-1, 1, 1}));
    EXPECT_EQ(f.codec->encodedPages, 1U);
    // Below level 0 the base default applies: each level hands on to the next deeper level of its precision.
    f.pressure(CacheLevel{hostHi});
    f.pressure(CacheLevel{hostLo});
    EXPECT_EQ(levelsOf(*writer), (std::vector<int>{diskLo, diskHi, diskHi}));
    EXPECT_EQ(targetsOf(writer->pageInfo(lifeCycle)), (std::vector<int>{-1, 1, 1}));
    EXPECT_EQ(f.storage->movedPages(CacheLevel{hostHi}, CacheLevel{diskHi}, lifeCycle, MoveCause::kPressure), 2U);
    EXPECT_EQ(f.storage->movedPages(CacheLevel{hostLo}, CacheLevel{diskLo}, lifeCycle, MoveCause::kPressure), 1U);
    // The resume brings everything back to level 0; the marks are there.
    ASSERT_TRUE(writer->resume(f.cuStream()));
    EXPECT_EQ(levelsOf(*writer), (std::vector<int>{0, 0, 0}));
    EXPECT_EQ(targetsOf(writer->pageInfo(lifeCycle)), (std::vector<int>{-1, 1, 1}));
    EXPECT_EQ(f.codec->decodedPages, 1U);
    EXPECT_TRUE(LevelTableFixture::holds(f.pageBytesOf(*f.page(sequence, 1)), sequence.pattern(1), kPageBytes, 0));
    // Suspended and pushed out a second time: the same places, nothing was written again.
    writer->suspend();
    f.pressure(kHotLevel);
    EXPECT_EQ(levelsOf(*writer), (std::vector<int>{hostLo, hostHi, hostHi}));
    ASSERT_TRUE(writer->resume(f.cuStream()));
    // A mark that names a LOW level does not outlive the move into it: a low page has no high chain to name.
    EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({1}), CacheLevel{hostLo}), 1);
    EXPECT_EQ(targetsOf(writer->pageInfo(lifeCycle)), (std::vector<int>{-1, hostLo, 1}));
    writer->suspend();
    f.pressure(kHotLevel);
    EXPECT_EQ(levelsOf(*writer), (std::vector<int>{hostLo, hostLo, hostHi}));
    EXPECT_EQ(targetsOf(writer->pageInfo(lifeCycle)), (std::vector<int>{-1, -1, 1}));
    ASSERT_TRUE(writer->resume(f.cuStream()));
    EXPECT_EQ(targetsOf(writer->pageInfo(lifeCycle)), (std::vector<int>{-1, -1, 1}));
    writer->close();
}

// The eviction stays one transaction: when the chain of a marked page cannot take it, nothing moves, and the pages
// that were chosen are back in the queue in their order.
TEST(KvCacheManagerV2PressureTargetTest, AnEvictionThatCannotPlaceAMarkedPageMovesNothing)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // host.hi has room for two pages and ends its chain.
    LevelTableFixture f({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo}, windowRoutes({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo}),
        [](KVCacheManagerConfig& config) { config.cacheTiers[1] = HostCacheTierConfig{2UL << 20}; });
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const hostHi = f.at(Lv::kHostHi);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    ASSERT_EQ(f.totalSlots(hostHi), 2);
    Sequence sequence;
    auto writer = f.write(sequence, 1, 6);
    EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({0, 1, 2, 3}), hostHi), 4);
    writer->suspend(); // its pages are held: they cannot be dropped
    auto const queueBefore = queuedSlots(f, kHotLevel);
    ASSERT_EQ(queueBefore.size(), 6U);
    EXPECT_THROW(f.pressure(kHotLevel), OutOfPagesError);
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(6, 0));
    EXPECT_EQ(queuedSlots(f, kHotLevel), queueBefore);
    EXPECT_EQ(f.codec->encodedPages, 0U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostHi, lifeCycle, MoveCause::kPressure), 0U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostLo, lifeCycle, MoveCause::kPressure), 0U);
    EXPECT_EQ(f.freeSlots(hostHi), 2);
    EXPECT_EQ(f.freeSlots(hostLo), f.totalSlots(hostLo));
    // Two of the four marks are taken back: now everything has a place.
    EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({2, 3}), std::nullopt), 2);
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(sequence),
        (std::vector<int>{hostHi.value(), hostHi.value(), hostLo.value(), hostLo.value(), hostLo.value(), hostLo.value()}));
    ASSERT_TRUE(writer->resume(f.cuStream()));
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(6, 0));
    writer->close();
}

// A target level that has no room for every page that names it: what does not fit goes on along the chain of that
// level, as at any level (here host.hi -> disk.hi), in the same eviction.
TEST(KvCacheManagerV2PressureTargetTest, PagesThatDoNotFitAtTheirTargetGoOnAlongItsChain)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo},
        windowRoutes({Lv::kGpuHi, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo}),
        [](KVCacheManagerConfig& config) { config.cacheTiers[1] = HostCacheTierConfig{2UL << 20}; });
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const hostHi = f.at(Lv::kHostHi);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    CacheLevel const diskHi = f.at(Lv::kDiskHi);
    ASSERT_EQ(f.totalSlots(hostHi), 2);
    Sequence sequence;
    auto writer = f.write(sequence, 1, 6);
    EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({0, 1, 2, 3}), hostHi), 4);
    writer->suspend();
    f.pressure(kHotLevel);
    auto const levels = f.levelsOf(sequence);
    EXPECT_EQ(std::count(levels.begin(), levels.begin() + 4, hostHi.value()), 2);
    EXPECT_EQ(std::count(levels.begin(), levels.begin() + 4, diskHi.value()), 2);
    EXPECT_EQ(levels[4], hostLo.value());
    EXPECT_EQ(levels[5], hostLo.value());
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostHi, lifeCycle, MoveCause::kPressure), 2U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, diskHi, lifeCycle, MoveCause::kPressure), 2U);
    EXPECT_EQ(f.storage->movedPages(kHotLevel, hostLo, lifeCycle, MoveCause::kPressure), 2U);
    EXPECT_EQ(f.codec->encodedPages, 2U);
    EXPECT_EQ(targetsOf(writer->pageInfo(lifeCycle)), (std::vector<int>{1, 1, 1, 1, -1, -1}));
    ASSERT_TRUE(writer->resume(f.cuStream()));
    EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(6, 0));
    for (int block = 0; block < 4; ++block)
    {
        EXPECT_TRUE(LevelTableFixture::holds(f.pageBytesOf(*f.page(sequence, block)), sequence.pattern(block), kPageBytes, 0))
            << block;
    }
    writer->close();
}

// Six levels, two rows with an entry a page has to name, and chains that meet: level 0 -> host.hi by default and
// -> host.lo for a page that names it; gpu.lo -> host.lo by default and -> disk.lo for a page that names it.
TEST(KvCacheManagerV2PressureTargetTest, SixLevelsEveryPageFollowsWhatIsWrittenOnIt)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo},
        routesOf(kKeep, {{0, 1, kByAlgorithm}, {0, 3, kByPagePressure}, {1, 5, kByPagePressure}}));
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    CacheLevel const hostHi = f.at(Lv::kHostHi);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    CacheLevel const diskHi = f.at(Lv::kDiskHi);
    CacheLevel const diskLo = f.at(Lv::kDiskLo);
    auto const moved = [&](CacheLevel src, CacheLevel dst)
    { return f.storage->movedPages(src, dst, lifeCycle, MoveCause::kPressure); };
    ASSERT_EQ(f.totalSlots(kHotLevel), 8);
    ASSERT_EQ(f.totalSlots(hostHi), 8);
    ASSERT_EQ(f.totalSlots(diskHi), 8);
    ASSERT_EQ(f.totalSlots(hostLo), 16);
    EXPECT_EQ(f.storage->transitionMatrix().pressureTargets(kHotLevel), (std::vector<CacheLevel>{hostHi, hostLo}));
    EXPECT_EQ(f.storage->transitionMatrix().pressureTargets(gpuLo), (std::vector<CacheLevel>{hostLo, diskLo}));

    // A: eight blocks, the last four may become low. One eviction: four to host.hi as they are, four to host.lo.
    Sequence a;
    auto request = f.write(a, 1, 8);
    EXPECT_EQ(request->setBlockPressureTarget(ordinalsOf({4, 5, 6, 7}), hostLo), 4);
    request->close();
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(a),
        (std::vector<int>{hostHi.value(), hostHi.value(), hostHi.value(), hostHi.value(), hostLo.value(), hostLo.value(),
            hostLo.value(), hostLo.value()}));
    EXPECT_EQ(moved(kHotLevel, hostHi), 4U);
    EXPECT_EQ(moved(kHotLevel, hostLo), 4U);
    EXPECT_EQ(f.codec->encodedPages, 4U);

    // B: blocks 0 to 3 go to gpu.lo by the algorithm's transfer; of those, blocks 0 and 1 name disk.lo. Blocks 4
    // and 5 (level 0) name host.lo.
    Sequence b;
    request = f.write(b, 2, 8);
    EXPECT_EQ(transfer({request.get()}, {{0, 1, 2, 3}}, gpuLo), (Results{std::vector<Tr>(4, Tr::kMoved)}));
    EXPECT_EQ(request->setBlockPressureTarget(ordinalsOf({0, 1}), diskLo), 2);
    EXPECT_EQ(request->setBlockPressureTarget(ordinalsOf({2}), hostHi), 0) << "gpu.lo has no pressure entry to host.hi";
    EXPECT_EQ(request->setBlockPressureTarget(ordinalsOf({4, 5}), hostLo), 2);
    EXPECT_EQ(request->setBlockPressureTarget(ordinalsOf({6}), diskLo), 0) << "level 0 has no pressure entry to disk.lo";
    EXPECT_EQ(targetsOf(request->pageInfo(lifeCycle)), (std::vector<int>{5, 5, -1, -1, 3, 3, -1, -1}));
    request->close();
    // Pressure on gpu.lo: two pages to host.lo (the successor), two straight to disk.lo; all plain copies.
    f.pressure(gpuLo);
    EXPECT_EQ(f.levelsOf(b),
        (std::vector<int>{diskLo.value(), diskLo.value(), hostLo.value(), hostLo.value(), 0, 0, 0, 0}));
    EXPECT_EQ(moved(gpuLo, hostLo), 2U);
    EXPECT_EQ(moved(gpuLo, diskLo), 2U);
    EXPECT_EQ(f.codec->encodedPages, 4U + 4U);
    // Pressure on level 0: two pages to host.lo (quantized), two to host.hi.
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(b),
        (std::vector<int>{diskLo.value(), diskLo.value(), hostLo.value(), hostLo.value(), hostLo.value(), hostLo.value(),
            hostHi.value(), hostHi.value()}));
    EXPECT_EQ(moved(kHotLevel, hostHi), 4U + 2U);
    EXPECT_EQ(moved(kHotLevel, hostLo), 4U + 2U);
    EXPECT_EQ(f.codec->encodedPages, 4U + 4U + 2U);

    // C: nothing marked. Its eight pages fill host.hi, whose six older pages fall on to disk.hi.
    Sequence c;
    f.write(c, 3, 8)->close();
    f.pressure(kHotLevel);
    EXPECT_EQ(countAt(f, c, hostHi), 8);
    EXPECT_EQ(countAt(f, a, diskHi), 4);
    EXPECT_EQ(countAt(f, b, diskHi), 2);
    EXPECT_EQ(moved(hostHi, diskHi), 6U);

    // D: four pages name host.lo, four do not. In one eviction: four to host.hi, which sends four of C's pages on
    // to disk.hi, which drops its two oldest pages to take them; and four to host.lo (quantized). Every level was
    // planned before a page moved.
    Sequence d;
    request = f.write(d, 4, 8);
    EXPECT_EQ(request->setBlockPressureTarget(ordinalsOf({0, 1, 2, 3}), hostLo), 4);
    request->close();
    uint64_t const droppedBefore = f.storage->droppedPages(diskHi, lifeCycle);
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(d),
        (std::vector<int>{hostLo.value(), hostLo.value(), hostLo.value(), hostLo.value(), hostHi.value(), hostHi.value(),
            hostHi.value(), hostHi.value()}));
    EXPECT_EQ(countAt(f, c, hostHi), 4);
    EXPECT_EQ(countAt(f, c, diskHi), 4);
    EXPECT_EQ(moved(hostHi, diskHi), 6U + 4U);
    EXPECT_EQ(f.storage->droppedPages(diskHi, lifeCycle), droppedBefore + 2U);
    EXPECT_EQ(countAt(f, a, diskHi) + countAt(f, b, diskHi), 4);
    EXPECT_EQ(f.totalSlots(hostLo) - f.freeSlots(hostLo), 4 + 4 + 4);
    EXPECT_EQ(f.codec->encodedPages, 4U + 4U + 2U + 4U);
    EXPECT_EQ(f.codec->decodedPages, 0U);

    // B comes back. The marks that named a LOW level from level 0 are gone (those pages were quantized); the marks
    // written on gpu.lo pages are still there (plain copies down and up).
    auto reader = f.read(b);
    EXPECT_EQ(targetsOf(reader->pageInfo(lifeCycle)), (std::vector<int>{5, 5, -1, -1, -1, -1, -1, -1}));
    reader->close();
}

// ---------------------------------------------------------------------------
// Between gpu.hi and gpu.lo (SCOPE items 21, 22 and 24): a page moves only through a cell a METHOD passes in its
// matrix. The base default defines no cell there and nothing implicit moves a page (no fallback, no room-making);
// a passed cell may have ANY kind the method declares, also one that follows the pressure machinery to choose
// its pages: that is the method's algorithm.
// ---------------------------------------------------------------------------

TEST(KvCacheManagerV2GpuLevelsTest, RulesTheBaseDefaultDefinesNoCellThereAndAPassedCellMayHaveAnyKind)
{
    std::vector<Lv> const two{Lv::kGpuHi, Lv::kGpuLo};
    std::vector<Lv> const lowHost{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo};
    std::vector<Lv> const four{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
    std::vector<Lv> const six{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo};
    CacheLevel const gpuLo{1};

    // 1. The base default. A precision list with a gpu.lo that no passed cell fills is an error ...
    for (auto const& levels : {two, lowHost, four, six})
    {
        EXPECT_NE(refusalOf(levels).find("cache level 1 is a low-precision GPU level that nothing fills"),
            std::string::npos)
            << nameOf(levels) << ": " << refusalOf(levels);
    }
    // ... and when a method fills gpu.lo from below only (host.lo -> gpu.lo as its own cell), so that it passes
    // no cell between the two GPU levels, the matrix has none there, in either direction: nothing the generator
    // writes moves a page between gpu.hi and gpu.lo, and each GPU level sends its pages down its own chain.
    for (auto const& levels : {four, six})
    {
        int const hostLo = indexOf(levels, Lv::kHostLo);
        auto const matrix = matrixOf(levels, routesOf(kKeep, {{hostLo, 1, kByAlgorithm}, {hostLo, 0, kOnReturn}}));
        EXPECT_EQ(matrix.at(kHotLevel, gpuLo).kind, kForbid) << nameOf(levels);
        EXPECT_EQ(matrix.at(gpuLo, kHotLevel).kind, kForbid) << nameOf(levels);
        EXPECT_FALSE(matrix.pressureMay(kHotLevel, gpuLo));
        EXPECT_FALSE(matrix.algorithmMay(kHotLevel, gpuLo));
        EXPECT_FALSE(matrix.algorithmMay(gpuLo, kHotLevel));
        EXPECT_FALSE(matrix.prefetchMay(gpuLo, kHotLevel));
        EXPECT_TRUE(matrix.returnTargets(gpuLo).empty());
        EXPECT_EQ(matrix.pressureSuccessor(kHotLevel), CacheLevel{indexOf(levels, Lv::kHostHi)});
        EXPECT_EQ(matrix.pressureSuccessor(gpuLo), CacheLevel{hostLo});
    }

    // 2. A passed cell of every kind is accepted, and the matrix holds exactly that kind.
    //    PRESSURE gpu.hi -> gpu.lo (cold page without re-quantization) and BOTH: gpu.lo is the successor of level
    //    0; the decode returns of the chain go with it (V8).
    auto matrix = matrixOf(lowHost, routesOf(kDemote, {{0, 1, kByPressure}, {1, 0, kOnReturn}, {2, 0, kOnReturn}}));
    EXPECT_EQ(render(matrix), (Rows{". P:enc -", "R:dec . P:copy", "R:dec R:copy ."}));
    EXPECT_EQ(matrix.pressureSuccessor(kHotLevel), gpuLo);
    EXPECT_TRUE(matrix.pressureMay(kHotLevel, gpuLo));
    EXPECT_FALSE(matrix.algorithmMay(kHotLevel, gpuLo));
    EXPECT_EQ(render(matrixOf(four, pressureWithDecodeReturnCells(four))),
        (Rows{". P:enc - -", "R:dec . - P:copy", "R:unpack - . -", "R:dec R:copy - ."}));
    matrix = matrixOf(lowHost, routesOf(kDemote, {{0, 1, kByBoth}, {1, 0, kOnReturn}, {2, 0, kOnReturn}}));
    EXPECT_EQ(render(matrix), (Rows{". B:enc -", "R:dec . P:copy", "R:dec R:copy ."}));
    EXPECT_TRUE(matrix.pressureMay(kHotLevel, gpuLo));
    EXPECT_TRUE(matrix.algorithmMay(kHotLevel, gpuLo));
    //    PAGE_PRESSURE gpu.hi -> gpu.lo: only a page that names gpu.lo takes it; the row keeps its successor.
    matrix = matrixOf(four, routesOf(kKeep, {{0, 1, kByPagePressure}}));
    EXPECT_EQ(render(matrix), (Rows{". T:enc P:pack -", "- . - P:copy", "R:unpack - . -", "- R:copy - ."}));
    EXPECT_EQ(matrix.pressureSuccessor(kHotLevel), CacheLevel{2});
    EXPECT_EQ(matrix.pressureTargets(kHotLevel), (std::vector<CacheLevel>{CacheLevel{2}, gpuLo}));
    EXPECT_FALSE(matrix.algorithmMay(kHotLevel, gpuLo));
    //    ALGORITHM, either direction (first N / last N, hot / cold).
    EXPECT_EQ(render(matrixOf(two, routesOf(kKeep, {{0, 1, kByAlgorithm}}))), (Rows{". A:enc", "- ."}));
    EXPECT_EQ(render(matrixOf(two, routesOf(kKeep, {{0, 1, kByAlgorithm}, {1, 0, kByAlgorithm}}))),
        (Rows{". A:enc", "A:dec ."}));
    //    RETURN gpu.lo -> gpu.hi: a request takes a page of gpu.lo back decoded when it cannot read it there.
    matrix = matrixOf(two, routesOf(kKeep, {{0, 1, kByAlgorithm}, {1, 0, kOnReturn}}));
    EXPECT_EQ(render(matrix), (Rows{". A:enc", "R:dec ."}));
    EXPECT_EQ(matrix.returnTargets(gpuLo), (std::vector<CacheLevel>{kHotLevel}));

    // 3. What is refused there is refused by the rules every pair has, not because of the two levels: memory
    //    pressure only moves pages to a deeper level (V3), and a request's return ends at level 0 or, by a plain
    //    copy, at a read-in-place level (V4).
    EXPECT_NE(refusalOf(two, routesOf(kKeep, {{0, 1, kByAlgorithm}, {1, 0, kByPressure}}))
                  .find("memory pressure only moves pages to a deeper level"),
        std::string::npos);
    EXPECT_NE(refusalOf(two, routesOf(kKeep, {{0, 1, kOnReturn}})).find("a page returns to level 0, or by a plain copy"),
        std::string::npos)
        << refusalOf(two, routesOf(kKeep, {{0, 1, kOnReturn}}));
    for (auto const kind : {kByPressure, kByBoth, kByPagePressure, kByAlgorithm})
    {
        // No sentence of a refusal names the two GPU levels any more.
        auto routes = kind == kByPagePressure ? routesOf(kKeep, {{0, 1, kind}})
            : kind == kByAlgorithm ? routesOf(kKeep, {{0, 1, kind}})
                                   : routesOf(kDemote, {{0, 1, kind}, {1, 0, kOnReturn}, {3, 0, kOnReturn}});
        EXPECT_EQ(refusalOf(four, routes), "") << static_cast<int>(kind);
    }
}

// A passed cell of every kind between the two GPU levels is followed, by the mover its kind names.
TEST(KvCacheManagerV2GpuLevelsTest, APassedCellOfEveryKindIsFollowed)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    // PRESSURE gpu.hi -> gpu.lo and RETURN gpu.lo -> gpu.hi (cold page without re-quantization): memory pressure
    // on level 0 quantizes the pages into gpu.lo; the request that comes back reads its committed blocks there
    // and gets the block it still writes decoded into level 0, straight from gpu.lo. An algorithm cannot take
    // the cell.
    {
        std::vector<Lv> const levels{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo};
        LevelTableFixture f(levels, pressureWithDecodeReturnCells(levels));
        CacheLevel const gpuLo = f.at(Lv::kGpuLo);
        Sequence sequence;
        auto writer = f.write(sequence, 1, 3);
        ASSERT_TRUE(writer->resize(4 * f.manager->tokensPerBlock())); // a fourth block the request still writes
        EXPECT_EQ(transfer({writer.get()}, {{0}}, gpuLo), (Results{{Tr::kNotAllowed}}));
        writer->suspend();
        f.pressure(kHotLevel);
        EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(3, gpuLo.value()));
        EXPECT_EQ(f.storage->movedPages(kHotLevel, gpuLo, lifeCycle, MoveCause::kPressure), 4U);
        EXPECT_EQ(f.codec->encodedPages, 4U);
        ASSERT_TRUE(writer->resume(f.cuStream()));
        EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(3, gpuLo.value())) << "read in place";
        EXPECT_EQ(f.storage->movedPages(gpuLo, kHotLevel, lifeCycle, MoveCause::kReturn), 1U) << "the block still written";
        EXPECT_EQ(f.codec->decodedPages, 1U);
        auto const info = writer->pageInfo(lifeCycle);
        ASSERT_EQ(info.size(), 4U);
        EXPECT_EQ(info[3].level, 0);
        EXPECT_FALSE(info[3].committed);
        EXPECT_EQ(movedBy(*f.storage, kHotLevel, gpuLo, MoveCause::kAlgorithm), 0U);
        writer->close();
    }
    // BOTH gpu.hi -> gpu.lo: the algorithm's transfer and memory pressure take the same cell; each page is
    // quantized once.
    {
        std::vector<Lv> const levels{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo};
        LevelTableFixture f(levels, routesOf(kDemote, {{0, 1, kByBoth}, {1, 0, kOnReturn}, {2, 0, kOnReturn}}));
        CacheLevel const gpuLo = f.at(Lv::kGpuLo);
        Sequence sequence;
        auto writer = f.write(sequence, 1, 4);
        EXPECT_EQ(transfer({writer.get()}, {{0, 1}}, gpuLo), (Results{{Tr::kMoved, Tr::kMoved}}));
        EXPECT_EQ(f.storage->movedPages(kHotLevel, gpuLo, lifeCycle, MoveCause::kAlgorithm), 2U);
        writer->close();
        f.pressure(kHotLevel);
        EXPECT_EQ(f.levelsOf(sequence), std::vector<int>(4, gpuLo.value()));
        EXPECT_EQ(f.storage->movedPages(kHotLevel, gpuLo, lifeCycle, MoveCause::kPressure), 2U);
        EXPECT_EQ(f.codec->encodedPages, 4U);
        EXPECT_EQ(f.codec->decodedPages, 0U);
    }
    // PAGE_PRESSURE gpu.hi -> gpu.lo: under memory pressure a page that names gpu.lo is quantized into it; every
    // other page takes the successor of level 0 (host.hi) as it is. A request reads the low pages where they are.
    {
        std::vector<Lv> const levels{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
        LevelTableFixture f(levels, routesOf(kKeep, {{0, 1, kByPagePressure}}));
        CacheLevel const gpuLo = f.at(Lv::kGpuLo);
        CacheLevel const hostHi = f.at(Lv::kHostHi);
        Sequence sequence;
        auto writer = f.write(sequence, 1, 4);
        EXPECT_EQ(writer->setBlockPressureTarget(ordinalsOf({1, 2}), gpuLo), 2);
        EXPECT_EQ(transfer({writer.get()}, {{1}}, gpuLo), (Results{{Tr::kNotAllowed}})) << "not the algorithm's cell";
        writer->close();
        f.pressure(kHotLevel);
        EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{hostHi.value(), gpuLo.value(), gpuLo.value(), hostHi.value()}));
        EXPECT_EQ(f.storage->movedPages(kHotLevel, gpuLo, lifeCycle, MoveCause::kPressure), 2U);
        EXPECT_EQ(f.storage->movedPages(kHotLevel, hostHi, lifeCycle, MoveCause::kPressure), 2U);
        EXPECT_EQ(f.codec->encodedPages, 2U);
        auto reader = f.read(sequence);
        EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, gpuLo.value(), gpuLo.value(), 0}));
        EXPECT_EQ(f.codec->decodedPages, 0U);
        reader->close();
    }
    // ALGORITHM, either direction: KvCacheManagerV2MethodTest.FirstLastNOnlyTheAlgorithmLowersPrecision and
    // AMethodMayDefineTheDecodeIntoLevel0.
    // No cell: with first N / last N only (gpu.hi -> gpu.lo ALGORITHM) nothing else moves a page between the two
    // levels: FirstLastNWithALowHostPressureMovesNothingBetweenTheGpuLevels.
}

// ---------------------------------------------------------------------------
// Pages reserved for blocks that arrive from a peer (KvCache::resizeIncoming, UncommittedPage::incoming):
// disaggregated serving, the generation side, with a read-in-place level.
// ---------------------------------------------------------------------------

//! Mixed precision by an algorithm with only the cells a behaviour defined: gpu.hi -> gpu.lo is the algorithm's
//! one cell; below the GPU the base default applies.
LevelRouteConfig incomingRoutes()
{
    return routesOf(kKeep, {{0, 1, kByAlgorithm}});
}

std::vector<int> levelsOf(std::vector<PageInfo> const& info)
{
    std::vector<int> levels;
    for (auto const& page : info)
    {
        levels.push_back(page.level);
    }
    return levels;
}

std::vector<int> toVector(Span<int const> span)
{
    return std::vector<int>(span.data(), span.data() + span.len);
}

//! What the peer does: the whole page at `slot` of `level` gets one byte value.
void fillSlot(LevelTableFixture& f, CacheLevel level, int slot, uint8_t value)
{
    auto const group = f.storage->getPoolGroupIndex(level, LevelTableFixture::kLifeCycle);
    auto const address = std::get<MemAddress>(f.storage->slotAddress(level, group, SlotId{slot}, PoolIndex{0}));
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), value, f.pageBytes(level), f.stream), cudaSuccess);
}

//! `numBlocks` whole blocks of new tokens for `sequence`.
void makeTokens(LevelTableFixture const& f, Sequence& sequence, int id, int numBlocks)
{
    sequence.id = id;
    for (int token = 0; token < numBlocks * f.manager->tokensPerBlock(); ++token)
    {
        sequence.tokens.emplace_back(TokenId{1000 * id + token});
    }
}

//! A new, resumed request without a prompt: it receives everything.
std::shared_ptr<KvCache> newReceiver(LevelTableFixture& f)
{
    auto request = f.manager->createKvCache({}, {}, f.nextRequestId++);
    EXPECT_TRUE(request->resume(f.cuStream()));
    return request;
}

//! The bytes of blocks [firstBlock, numBlocks) arrive: each page, at the level and slot the request's two tables
//! name, is filled with the block's pattern.
void arrive(LevelTableFixture& f, KvCache& request, Sequence const& sequence, int firstBlock, int numBlocks)
{
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    auto const base = toVector(request.getBasePageIndices(lifeCycle));
    auto const inPlace = request.getInPlacePageIndices(lifeCycle);
    for (int block = firstBlock; block < numBlocks; ++block)
    {
        auto const index = static_cast<size_t>(block);
        bool const low = inPlace[index] != kBadPageIndex.value();
        ASSERT_NE(low, base[index] != kBadPageIndex.value()) << "block " << block << " is in exactly one table";
        fillSlot(f, low ? *f.storage->readInPlaceLevel() : kHotLevel, low ? inPlace[index] : base[index],
            sequence.pattern(block));
    }
}

//! Commit the tokens of blocks [firstBlock, numBlocks) and remember the tree blocks.
void commitArrived(KvCache& request, Sequence& sequence, int firstBlock, int numBlocks, int tokensPerBlock)
{
    std::vector<TokenIdExt> const tokens(sequence.tokens.begin() + firstBlock * tokensPerBlock,
        sequence.tokens.begin() + numBlocks * tokensPerBlock);
    request.commit(toSpan(tokens));
    sequence.blocks.clear();
    for (int block = 0; block < numBlocks; ++block)
    {
        sequence.blocks.push_back(request.blocks()[BlockOrdinal{block}].treeBlock);
    }
}

uint64_t movedBetweenGpuLevels(LevelTableFixture const& f, CacheLevel gpuLo)
{
    uint64_t moved = 0;
    for (size_t cause = 0; cause < kNumMoveCauses; ++cause)
    {
        moved += f.storage->movedPages(kHotLevel, gpuLo, LevelTableFixture::kLifeCycle, static_cast<MoveCause>(cause));
        moved += f.storage->movedPages(gpuLo, kHotLevel, LevelTableFixture::kLifeCycle, static_cast<MoveCause>(cause));
    }
    return moved;
}

// A named page is a slot of gpu.lo and never one of level 0: a request whose level-0 part fits is admitted where a
// plain resize of the same request is not; the two page tables say where each block is written.
TEST(KvCacheManagerV2IncomingTest, ANamedPageTakesASlotOfTheReadInPlaceLevelAndNoneOfLevel0)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo}, incomingRoutes());
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    int const tokensPerBlock = f.manager->tokensPerBlock();
    SlotCount const hotTotal = f.totalSlots(kHotLevel);
    SlotCount const lowTotal = f.totalSlots(gpuLo);
    ASSERT_GE(hotTotal, 6);
    ASSERT_GE(lowTotal, 7);
    // A running request keeps all but three slots of level 0.
    Sequence other;
    auto holder = f.write(other, 1, static_cast<int>(hotTotal) - 3);
    ASSERT_EQ(f.freeSlots(kHotLevel), 3);
    // Ten blocks arrive, blocks 1 to 7 in the low format. A plain resize would need ten slots of level 0.
    {
        auto plain = newReceiver(f);
        EXPECT_FALSE(plain->resize(10 * tokensPerBlock, 10 * tokensPerBlock));
        plain->close();
    }
    auto request = newReceiver(f);
    Ops const before = f.ops();
    uint64_t const version = f.storage->levelCounterVersion();
    ASSERT_TRUE(request->resizeIncoming(10 * tokensPerBlock, 10 * tokensPerBlock, {ordinalsOf({1, 2, 3, 4, 5, 6, 7})}));
    EXPECT_EQ(request->capacity(), 10 * tokensPerBlock);
    EXPECT_EQ(request->historyLength(), 10 * tokensPerBlock);
    EXPECT_EQ(request->numBlocks(), BlockOrdinal{10});
    EXPECT_EQ(request->numCommittedTokens(), 0);
    EXPECT_EQ(f.freeSlots(kHotLevel), 0);
    EXPECT_EQ(f.freeSlots(gpuLo), lowTotal - 7);
    auto const info = request->pageInfo(lifeCycle);
    auto const base = toVector(request->getBasePageIndices(lifeCycle));
    auto const inPlace = request->getInPlacePageIndices(lifeCycle);
    ASSERT_EQ(info.size(), 10U);
    ASSERT_EQ(base.size(), 10U);
    ASSERT_EQ(inPlace.size(), 10U);
    std::vector<int> hotSlots;
    std::vector<int> lowSlots;
    for (int block = 0; block < 10; ++block)
    {
        auto const index = static_cast<size_t>(block);
        bool const low = 1 <= block && block <= 7;
        EXPECT_EQ(info[index].level, low ? gpuLo.value() : 0) << block;
        EXPECT_FALSE(info[index].committed) << block;
        EXPECT_FALSE(info[index].full) << block;
        EXPECT_EQ(info[index].status, static_cast<uint8_t>(PageStatus::LOCKED)) << block;
        EXPECT_TRUE(info[index].lockedByCaller) << block;
        EXPECT_FALSE(info[index].queued) << block;
        EXPECT_EQ(info[index].numLockers, 1) << block;
        EXPECT_EQ(info[index].bytes, low ? kPageBytes / 2 : kPageBytes) << block;
        // The level-0 table has no slot for a reserved page; the read-in-place table has it, and nothing else.
        EXPECT_EQ(base[index], low ? kBadPageIndex.value() : info[index].slot) << block;
        EXPECT_EQ(inPlace[index], low ? info[index].slot : kBadPageIndex.value()) << block;
        (low ? lowSlots : hotSlots).push_back(info[index].slot);
    }
    std::sort(hotSlots.begin(), hotSlots.end());
    std::sort(lowSlots.begin(), lowSlots.end());
    EXPECT_EQ(std::adjacent_find(hotSlots.begin(), hotSlots.end()), hotSlots.end());
    EXPECT_EQ(std::adjacent_find(lowSlots.begin(), lowSlots.end()), lowSlots.end());
    EXPECT_EQ(request->getAggregatedPageIndices(lifeCycle, kDefaultBeamIndex, /*validOnly=*/true).size(), 3U);
    // Nothing was converted, copied or moved, and the other request is where it was.
    EXPECT_EQ(f.opsSince(before), (Ops{0, 0, 0, 0, 0}));
    EXPECT_EQ(movedBetweenGpuLevels(f, gpuLo), 0U);
    EXPECT_EQ(f.storage->levelCounterVersion(), version);
    EXPECT_EQ(f.storage->droppedPages(kHotLevel, lifeCycle) + f.storage->droppedPages(gpuLo, lifeCycle), 0U);
    EXPECT_EQ(f.levelsOf(other), std::vector<int>(static_cast<size_t>(hotTotal) - 3, 0));
    // The same call again names nothing new: nothing changes.
    ASSERT_TRUE(request->resizeIncoming(10 * tokensPerBlock, 10 * tokensPerBlock, {ordinalsOf({1, 2, 3, 4, 5, 6, 7})}));
    EXPECT_EQ(request->getInPlacePageIndices(lifeCycle), inPlace);
    EXPECT_EQ(toVector(request->getBasePageIndices(lifeCycle)), base);
    EXPECT_EQ(f.freeSlots(gpuLo), lowTotal - 7);
    // An algorithm leaves a reserved page alone: it is where the algorithm would put it, and nothing may take it
    // to level 0; a level-0 page the request has not committed is not the algorithm's either.
    EXPECT_EQ(transfer({request.get()}, {{1, 8}}, gpuLo), (Results{{Tr::kAlreadyThere, Tr::kNotAllowed}}));
    EXPECT_EQ(transfer({request.get()}, {{1}}, kHotLevel), (Results{{Tr::kNotAllowed}}));
    // The request ends without its bytes: every slot is free again and nothing reached the reuse tree.
    request->close();
    EXPECT_EQ(f.freeSlots(kHotLevel), 3);
    EXPECT_EQ(f.freeSlots(gpuLo), lowTotal);
    holder->close();
}

// The life of a reserved page: the bytes arrive, a suspend and a resume keep page and bytes where they are, the
// commit keeps the level, and the next request reads the page in place. No page is converted on the way.
TEST(KvCacheManagerV2IncomingTest, ReservedPagesSurviveSuspendAndAreCommittedWhereTheyAre)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo}, incomingRoutes());
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    int const tokensPerBlock = f.manager->tokensPerBlock();
    Sequence sequence;
    makeTokens(f, sequence, 1, 6);
    auto request = newReceiver(f);
    ASSERT_TRUE(request->resizeIncoming(6 * tokensPerBlock, 6 * tokensPerBlock, {ordinalsOf({1, 2, 3, 4})}));
    std::vector<int> const expectedLevels{0, gpuLo.value(), gpuLo.value(), gpuLo.value(), gpuLo.value(), 0};
    auto const base = toVector(request->getBasePageIndices(lifeCycle));
    auto const inPlace = request->getInPlacePageIndices(lifeCycle);
    arrive(f, *request, sequence, 0, 6);

    // Suspended: held, at the same levels, and not in any eviction queue (both levels end their chains here).
    request->suspend();
    auto info = request->pageInfo(lifeCycle);
    EXPECT_EQ(levelsOf(info), expectedLevels);
    for (auto const& page : info)
    {
        EXPECT_EQ(page.status, static_cast<uint8_t>(PageStatus::HELD));
        EXPECT_FALSE(page.committed);
        EXPECT_FALSE(page.queued);
    }
    EXPECT_EQ(request->getInPlacePageIndices(lifeCycle), std::vector<int>(6, kBadPageIndex.value()));
    // Another request cannot take the slots of a suspended reservation.
    {
        auto greedy = newReceiver(f);
        std::vector<int> all;
        for (int block = 0; block < static_cast<int>(f.totalSlots(gpuLo)); ++block)
        {
            all.push_back(block);
        }
        int const tokens = static_cast<int>(all.size()) * tokensPerBlock;
        EXPECT_FALSE(greedy->resizeIncoming(tokens, tokens, {ordinalsOf(all)}));
        greedy->close();
    }
    ASSERT_TRUE(request->resume(f.cuStream()));
    EXPECT_EQ(request->getInPlacePageIndices(lifeCycle), inPlace);
    EXPECT_EQ(toVector(request->getBasePageIndices(lifeCycle)), base);
    info = request->pageInfo(lifeCycle);
    EXPECT_EQ(levelsOf(info), expectedLevels);
    for (auto const& page : info)
    {
        EXPECT_EQ(page.status, static_cast<uint8_t>(PageStatus::LOCKED));
        EXPECT_FALSE(page.committed);
    }

    // Committed like any block: the page object changes, the level, the slot and the bytes do not.
    commitArrived(*request, sequence, 0, 6, tokensPerBlock);
    EXPECT_EQ(request->numCommittedTokens(), 6 * tokensPerBlock);
    info = request->pageInfo(lifeCycle);
    EXPECT_EQ(levelsOf(info), expectedLevels);
    EXPECT_EQ(f.levelsOf(sequence), expectedLevels);
    for (int block = 0; block < 6; ++block)
    {
        auto const index = static_cast<size_t>(block);
        EXPECT_TRUE(info[index].committed && info[index].full) << block;
        EXPECT_EQ(info[index].status, static_cast<uint8_t>(PageStatus::LOCKED)) << block;
        EXPECT_TRUE(f.storedPageIsIntact(sequence, block)) << block;
    }
    EXPECT_EQ(request->getInPlacePageIndices(lifeCycle), inPlace);
    EXPECT_EQ(toVector(request->getBasePageIndices(lifeCycle)), base);
    // A second request reuses the prompt and reads the low pages where they are.
    auto reader = f.read(sequence);
    EXPECT_EQ(reader->getInPlacePageIndices(lifeCycle), inPlace);
    EXPECT_EQ(toVector(reader->getBasePageIndices(lifeCycle)), base);
    EXPECT_EQ(request->pageInfo(lifeCycle)[1].numLockers, 2);
    // An algorithm finds them where it would put them, and may now move the level-0 blocks as well.
    EXPECT_EQ(transfer({request.get(), reader.get()}, {{1, 5}, {1, 5}}, gpuLo),
        (Results{{Tr::kAlreadyThere, Tr::kMoved}, {Tr::kAlreadyThere, Tr::kMoved}}));
    EXPECT_EQ(f.codec->encodedPages, 1U) << "the one block the algorithm moved; no arrived page was encoded";
    EXPECT_EQ(f.codec->decodedPages, 0U);
    reader->close();
    request->close();
    // The pages belong to the reuse tree now, at their levels.
    EXPECT_EQ(f.levelsOf(sequence),
        (std::vector<int>{0, gpuLo.value(), gpuLo.value(), gpuLo.value(), gpuLo.value(), gpuLo.value()}));
    EXPECT_EQ(f.freeSlots(gpuLo), f.totalSlots(gpuLo) - 5);
    EXPECT_EQ(f.freeSlots(kHotLevel), f.totalSlots(kHotLevel) - 1);
}

// With a level below the GPU, a suspended reservation is an ordinary held page of its level: memory pressure sends
// it down the chain of gpu.lo as it is, the resume brings it back to gpu.lo, and the bytes that had arrived are
// still there. Level 0 pages take the chain of level 0.
TEST(KvCacheManagerV2IncomingTest, ASuspendedReservationFollowsTheChainOfItsLevel)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo}, incomingRoutes());
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    CacheLevel const hostHi = f.at(Lv::kHostHi);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    int const tokensPerBlock = f.manager->tokensPerBlock();
    EXPECT_EQ(render(f.storage->transitionMatrix()),
        (Rows{". A:enc P:pack -", "- . - P:copy", "R:unpack - . -", "- R:copy - ."}));
    Sequence sequence;
    makeTokens(f, sequence, 1, 6);
    auto request = newReceiver(f);
    ASSERT_TRUE(request->resizeIncoming(6 * tokensPerBlock, 6 * tokensPerBlock, {ordinalsOf({1, 2, 3, 4})}));
    arrive(f, *request, sequence, 0, 6);
    request->suspend();
    for (auto const& page : request->pageInfo(lifeCycle))
    {
        EXPECT_TRUE(page.queued) << "a held page of a level that has a successor can leave under pressure";
    }
    f.pressure(gpuLo);
    EXPECT_EQ(levelsOf(request->pageInfo(lifeCycle)),
        (std::vector<int>{0, hostLo.value(), hostLo.value(), hostLo.value(), hostLo.value(), 0}));
    EXPECT_EQ(f.storage->movedPages(gpuLo, hostLo, lifeCycle, MoveCause::kPressure), 4U);
    f.pressure(kHotLevel);
    EXPECT_EQ(levelsOf(request->pageInfo(lifeCycle)),
        (std::vector<int>{
            hostHi.value(), hostLo.value(), hostLo.value(), hostLo.value(), hostLo.value(), hostHi.value()}));
    EXPECT_EQ(f.freeSlots(gpuLo), f.totalSlots(gpuLo));
    ASSERT_TRUE(request->resume(f.cuStream()));
    std::vector<int> const expectedLevels{0, gpuLo.value(), gpuLo.value(), gpuLo.value(), gpuLo.value(), 0};
    EXPECT_EQ(levelsOf(request->pageInfo(lifeCycle)), expectedLevels);
    EXPECT_EQ(f.storage->movedPages(hostLo, gpuLo, lifeCycle, MoveCause::kReturn), 4U);
    EXPECT_EQ(f.storage->movedPages(hostHi, kHotLevel, lifeCycle, MoveCause::kReturn), 2U);
    EXPECT_EQ(movedBetweenGpuLevels(f, gpuLo), 0U);
    EXPECT_EQ(f.codec->encodedPages, 0U);
    EXPECT_EQ(f.codec->decodedPages, 0U);
    for (auto const& page : request->pageInfo(lifeCycle))
    {
        EXPECT_FALSE(page.committed);
        EXPECT_EQ(page.status, static_cast<uint8_t>(PageStatus::LOCKED));
    }
    commitArrived(*request, sequence, 0, 6, tokensPerBlock);
    EXPECT_EQ(f.levelsOf(sequence), expectedLevels);
    for (int block = 0; block < 6; ++block)
    {
        EXPECT_TRUE(f.storedPageIsIntact(sequence, block)) << block;
    }
    request->close();
}

// No room at one of the two levels: the answer is false and the request, both levels and every other request are
// exactly as before. Room is made by the level's own unheld pages only, here dropped (gpu.lo ends its chain).
TEST(KvCacheManagerV2IncomingTest, NoRoomAtEitherLevelChangesNothing)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo}, incomingRoutes(), makeGpuLoSmall);
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    int const tokensPerBlock = f.manager->tokensPerBlock();
    int const lowSlots = static_cast<int>(f.totalSlots(gpuLo));
    ASSERT_GE(lowSlots, 3);
    ASSERT_LE(lowSlots, 6);
    // gpu.lo is full of pages a running request reads.
    Sequence other;
    auto reader = f.write(other, 1, lowSlots);
    std::vector<int> all;
    for (int block = 0; block < lowSlots; ++block)
    {
        all.push_back(block);
    }
    ASSERT_EQ(transfer({reader.get()}, {all}, gpuLo), (Results{std::vector<Tr>(all.size(), Tr::kMoved)}));
    ASSERT_EQ(f.freeSlots(gpuLo), 0);
    SlotCount const hotFree = f.freeSlots(kHotLevel);
    auto request = newReceiver(f);
    Ops const before = f.ops();
    EXPECT_FALSE(request->resizeIncoming(3 * tokensPerBlock, 3 * tokensPerBlock, {ordinalsOf({1})}));
    EXPECT_EQ(request->capacity(), 0);
    EXPECT_EQ(request->historyLength(), 0);
    EXPECT_EQ(request->numBlocks(), BlockOrdinal{0});
    EXPECT_TRUE(request->isActive());
    EXPECT_EQ(f.freeSlots(kHotLevel), hotFree);
    EXPECT_EQ(f.freeSlots(gpuLo), 0);
    EXPECT_EQ(f.levelsOf(other), std::vector<int>(all.size(), gpuLo.value()));
    EXPECT_EQ(f.opsSince(before), (Ops{0, 0, 0, 0, 0}));
    EXPECT_EQ(f.storage->droppedPages(gpuLo, lifeCycle), 0U);
    // Suspended after the refusal, as the scheduler does: nothing is held anywhere.
    request->suspend();
    EXPECT_EQ(f.freeSlots(kHotLevel), hotFree);
    ASSERT_TRUE(request->resume(f.cuStream()));

    // The other request ends. Its pages in gpu.lo are unheld now: the level makes room with as many as it needs.
    reader->close();
    ASSERT_TRUE(request->resizeIncoming(3 * tokensPerBlock, 3 * tokensPerBlock, {ordinalsOf({1})}));
    EXPECT_EQ(f.storage->droppedPages(gpuLo, lifeCycle), 1U);
    EXPECT_EQ(f.storage->droppedPages(kHotLevel, lifeCycle), 0U);
    auto const levels = f.levelsOf(other);
    EXPECT_EQ(std::count(levels.begin(), levels.end(), gpuLo.value()), lowSlots - 1);
    EXPECT_EQ(levelsOf(request->pageInfo(lifeCycle)), (std::vector<int>{0, gpuLo.value(), 0}));
    EXPECT_EQ(f.freeSlots(kHotLevel), hotFree - 2);
    EXPECT_EQ(f.codec->decodedPages, 0U);

    // Level 0 has no room for the level-0 part of a request: false, and the slot of gpu.lo that the call had
    // taken is free again.
    Sequence filler;
    auto holder = f.write(filler, 2, static_cast<int>(f.freeSlots(kHotLevel)));
    ASSERT_EQ(f.freeSlots(kHotLevel), 0);
    request->close(); // frees one page of gpu.lo and two of level 0, which the next request does not get all of
    Sequence more;
    auto third = f.write(more, 3, 1);
    SlotCount const lowFree = f.freeSlots(gpuLo);
    uint64_t const droppedLow = f.storage->droppedPages(gpuLo, lifeCycle);
    ASSERT_EQ(f.freeSlots(kHotLevel), 1);
    auto late = newReceiver(f);
    EXPECT_FALSE(late->resizeIncoming(3 * tokensPerBlock, 3 * tokensPerBlock, {ordinalsOf({0})}));
    EXPECT_EQ(late->numBlocks(), BlockOrdinal{0});
    EXPECT_EQ(f.freeSlots(kHotLevel), 1);
    EXPECT_EQ(f.freeSlots(gpuLo), lowFree);
    EXPECT_EQ(f.storage->droppedPages(gpuLo, lifeCycle), droppedLow);
    // With two of its three blocks in the low format it fits: level 0 is asked for one page only.
    ASSERT_TRUE(late->resizeIncoming(3 * tokensPerBlock, 3 * tokensPerBlock, {ordinalsOf({0, 1})}));
    EXPECT_EQ(f.freeSlots(kHotLevel), 0);
    late->close();
    third->close();
    holder->close();
}

// Room in gpu.lo is made the way a move into gpu.lo makes it: its unheld committed pages go down its own chain.
// Nothing moves between the two GPU levels and nothing leaves level 0.
TEST(KvCacheManagerV2IncomingTest, RoomIsMadeAlongTheChainOfTheLevel)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo}, incomingRoutes(), makeGpuLoSmall);
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    CacheLevel const hostLo = f.at(Lv::kHostLo);
    int const tokensPerBlock = f.manager->tokensPerBlock();
    int const lowSlots = static_cast<int>(f.totalSlots(gpuLo));
    ASSERT_GE(lowSlots, 3);
    ASSERT_LE(lowSlots, 6);
    Sequence cached;
    auto writer = f.write(cached, 1, lowSlots);
    std::vector<int> all;
    for (int block = 0; block < lowSlots; ++block)
    {
        all.push_back(block);
    }
    ASSERT_EQ(transfer({writer.get()}, {all}, gpuLo), (Results{std::vector<Tr>(all.size(), Tr::kMoved)}));
    writer->close();
    ASSERT_EQ(f.freeSlots(gpuLo), 0);
    uint64_t const algorithmMoves = f.storage->movedPages(kHotLevel, gpuLo, lifeCycle, MoveCause::kAlgorithm);
    SlotCount const hotFree = f.freeSlots(kHotLevel);
    Sequence sequence;
    makeTokens(f, sequence, 2, lowSlots);
    auto request = newReceiver(f);
    std::vector<int> named(all.begin(), all.end() - 1); // every block but the last arrives in the low format
    int const tokens = lowSlots * tokensPerBlock;
    ASSERT_TRUE(request->resizeIncoming(tokens, tokens, {ordinalsOf(named)}));
    EXPECT_EQ(f.storage->movedPages(gpuLo, hostLo, lifeCycle, MoveCause::kPressure),
        static_cast<uint64_t>(lowSlots - 1));
    EXPECT_EQ(f.storage->droppedPages(gpuLo, lifeCycle), 0U);
    EXPECT_EQ(movedBetweenGpuLevels(f, gpuLo), algorithmMoves);
    EXPECT_EQ(f.freeSlots(kHotLevel), hotFree - 1);
    EXPECT_EQ(f.codec->decodedPages, 0U);
    auto const levels = f.levelsOf(cached);
    EXPECT_EQ(std::count(levels.begin(), levels.end(), hostLo.value()), lowSlots - 1);
    EXPECT_EQ(std::count(levels.begin(), levels.end(), gpuLo.value()), 1);
    arrive(f, *request, sequence, 0, lowSlots);
    commitArrived(*request, sequence, 0, lowSlots, tokensPerBlock);
    for (int block = 0; block < lowSlots; ++block)
    {
        EXPECT_TRUE(f.storedPageIsIntact(sequence, block)) << block;
        EXPECT_TRUE(f.storedPageIsIntact(cached, block)) << block;
    }
    request->close();
}

// The block a prefix match ended in: resume() gave the request a private level-0 copy of it. Named, it is received
// whole: the copy goes, its slot is free, the tokens the match counted in it are not committed tokens of the
// request any more, and a request that ends before the bytes arrive leaves the reuse tree as it was.
TEST(KvCacheManagerV2IncomingTest, TheBlockAPrefixMatchEndedInIsReceivedWhole)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo}, incomingRoutes());
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    int const tokensPerBlock = f.manager->tokensPerBlock();
    Sequence first;
    f.write(first, 1, 3)->close();
    // A prompt of five blocks that shares two blocks and one token with the first one.
    Sequence sequence;
    makeTokens(f, sequence, 2, 5);
    int const shared = 2 * tokensPerBlock + 1;
    std::copy(first.tokens.begin(), first.tokens.begin() + shared, sequence.tokens.begin());
    auto const lookup = [&](Sequence const& s)
    {
        auto probe = f.manager->createKvCache({}, toSpan(s.tokens), f.nextRequestId++);
        int const matched = probe->numCommittedTokens();
        probe->close();
        return matched;
    };
    ASSERT_EQ(lookup(sequence), shared);

    for (bool const arrives : {false, true})
    {
        auto request = f.manager->createKvCache({}, toSpan(sequence.tokens), f.nextRequestId++);
        ASSERT_EQ(request->numCommittedTokens(), shared);
        ASSERT_TRUE(request->resume(f.cuStream()));
        auto info = request->pageInfo(lifeCycle);
        ASSERT_EQ(info.size(), 3U);
        EXPECT_TRUE(info[1].committed);
        EXPECT_FALSE(info[2].committed) << "the private copy of the partly matched block";
        EXPECT_EQ(info[2].level, 0);
        SlotCount const hotFree = f.freeSlots(kHotLevel);
        Ops const before = f.ops();
        int const tokens = 5 * tokensPerBlock;
        // A committed block is not received, and naming it changes nothing.
        EXPECT_THROW(request->resizeIncoming(tokens, tokens, {ordinalsOf({1, 2})}), std::invalid_argument);
        EXPECT_EQ(request->numCommittedTokens(), shared);
        EXPECT_EQ(request->numBlocks(), BlockOrdinal{3});
        ASSERT_TRUE(request->resizeIncoming(tokens, tokens, {ordinalsOf({2, 3})}));
        EXPECT_EQ(request->numCommittedTokens(), 2 * tokensPerBlock) << "back at the block boundary";
        info = request->pageInfo(lifeCycle);
        EXPECT_EQ(levelsOf(info), (std::vector<int>{0, 0, gpuLo.value(), gpuLo.value(), 0}));
        EXPECT_FALSE(info[2].committed);
        EXPECT_TRUE(info[2].lockedByCaller);
        EXPECT_EQ(toVector(request->getBasePageIndices(lifeCycle))[2], kBadPageIndex.value());
        EXPECT_NE(request->getInPlacePageIndices(lifeCycle)[2], kBadPageIndex.value());
        // Level 0: the copy's slot came back, block 4 took one.
        EXPECT_EQ(f.freeSlots(kHotLevel), hotFree);
        EXPECT_EQ(f.freeSlots(gpuLo), f.totalSlots(gpuLo) - 2);
        EXPECT_EQ(f.opsSince(before), (Ops{0, 0, 0, 0, 0}));
        if (arrives)
        {
            arrive(f, *request, sequence, 2, 5);
            commitArrived(*request, sequence, 2, 5, tokensPerBlock);
            EXPECT_EQ(request->numCommittedTokens(), tokens);
            EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, 0, gpuLo.value(), gpuLo.value(), 0}));
            for (int block = 2; block < 5; ++block)
            {
                EXPECT_TRUE(f.storedPageIsIntact(sequence, block)) << block;
            }
        }
        request->close();
        // The first prompt is whole in every case; the new one is in the tree only when its bytes arrived.
        EXPECT_EQ(lookup(first), 3 * tokensPerBlock);
        EXPECT_EQ(lookup(sequence), arrives ? tokens : shared);
        if (!arrives)
        {
            EXPECT_EQ(f.freeSlots(gpuLo), f.totalSlots(gpuLo));
        }
    }
    EXPECT_EQ(f.codec->decodedPages, 0U);
    EXPECT_EQ(f.codec->encodedPages, 0U);
}

// Two requests receive the same prompt at once. The second commit finds the blocks in the tree and takes the pages
// of the first; its own reserved pages are released.
TEST(KvCacheManagerV2IncomingTest, TwoRequestsReceiveTheSameBlocks)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo}, incomingRoutes());
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    int const tokensPerBlock = f.manager->tokensPerBlock();
    Sequence sequence;
    makeTokens(f, sequence, 1, 3);
    auto one = newReceiver(f);
    auto two = newReceiver(f);
    for (auto* request : {one.get(), two.get()})
    {
        ASSERT_TRUE(request->resizeIncoming(3 * tokensPerBlock, 3 * tokensPerBlock, {ordinalsOf({0, 1})}));
        arrive(f, *request, sequence, 0, 3);
    }
    EXPECT_EQ(f.freeSlots(gpuLo), f.totalSlots(gpuLo) - 4);
    Sequence copy = sequence;
    commitArrived(*one, sequence, 0, 3, tokensPerBlock);
    commitArrived(*two, copy, 0, 3, tokensPerBlock);
    EXPECT_EQ(two->getInPlacePageIndices(lifeCycle), one->getInPlacePageIndices(lifeCycle));
    EXPECT_EQ(toVector(two->getBasePageIndices(lifeCycle)), toVector(one->getBasePageIndices(lifeCycle)));
    EXPECT_EQ(one->pageInfo(lifeCycle)[0].numLockers, 2);
    EXPECT_EQ(f.freeSlots(gpuLo), f.totalSlots(gpuLo) - 2);
    EXPECT_EQ(f.freeSlots(kHotLevel), f.totalSlots(kHotLevel) - 1);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{gpuLo.value(), gpuLo.value(), 0}));
    EXPECT_EQ(f.codec->decodedPages + f.codec->encodedPages, 0U);
    two->close();
    one->close();
}

// Every page that is not named is what resize() makes, also for a layer group with a sliding window that has no
// slots in gpu.lo, and when the request grows in two calls.
TEST(KvCacheManagerV2IncomingTest, EveryOtherPageIsWhatResizeMakes)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LifeCycleId const full{0};
    LifeCycleId const window{1};
    auto const tweak = [](KVCacheManagerConfig& config)
    {
        addWindowLayer(config);
        config.cacheTierSkippedLayerGroups = {{}, {1}};
        // Level 0 holds every page of both layer groups in either case.
        config.cacheTiers[0] = GpuCacheTierConfig{2 * kLevelQuota};
    };
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo}, incomingRoutes(), tweak);
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    int const tokensPerBlock = f.manager->tokensPerBlock();
    ASSERT_TRUE(f.storage->isReadInPlaceLifeCycle(full));
    ASSERT_FALSE(f.storage->isReadInPlaceLifeCycle(window));
    struct Shape
    {
        std::vector<int> fullLevels;
        std::vector<int> windowLevels;
        SlotCount hotUsed;
        SlotCount lowUsed;
    };
    auto const shapeOf = [&](KvCache const& request)
    {
        auto const hotStats = f.storage->getStatistics(kHotLevel, f.storage->getPoolGroupIndex(kHotLevel, full));
        return Shape{levelsOf(request.pageInfo(full)), levelsOf(request.pageInfo(window)),
            hotStats.total - hotStats.free, f.totalSlots(gpuLo) - f.freeSlots(gpuLo)};
    };
    // (capacity, history) of the first and of the second call, in tokens.
    int const cap1 = 4 * tokensPerBlock + 2;
    int const hist1 = 4 * tokensPerBlock;
    int const cap2 = 6 * tokensPerBlock;
    int const hist2 = 6 * tokensPerBlock;
    Shape plain1;
    Shape plain2;
    {
        auto request = newReceiver(f);
        ASSERT_TRUE(request->resize(cap1, hist1));
        plain1 = shapeOf(*request);
        ASSERT_TRUE(request->resize(cap2, hist2));
        plain2 = shapeOf(*request);
        request->close();
    }
    ASSERT_EQ(plain1.fullLevels, std::vector<int>(5, 0));
    ASSERT_EQ(plain2.fullLevels, std::vector<int>(6, 0));
    ASSERT_EQ(std::count(plain2.windowLevels.begin(), plain2.windowLevels.end(), 0), 4)
        << "two blocks in the window and two that left it and are kept for the commit, all at level 0";
    ASSERT_EQ(std::count(plain1.windowLevels.begin(), plain1.windowLevels.end(), -1), 2)
        << "the window layer group has no page for the blocks outside its window";
    auto request = newReceiver(f);
    // A layer group that is not read in place cannot be named.
    EXPECT_THROW(request->resizeIncoming(cap1, hist1, {{}, ordinalsOf({1})}), std::invalid_argument);
    EXPECT_EQ(request->numBlocks(), BlockOrdinal{0});
    ASSERT_TRUE(request->resizeIncoming(cap1, hist1, {ordinalsOf({1, 2})}));
    auto shape = shapeOf(*request);
    EXPECT_EQ(shape.fullLevels, (std::vector<int>{0, gpuLo.value(), gpuLo.value(), 0, 0}));
    EXPECT_EQ(shape.windowLevels, plain1.windowLevels);
    EXPECT_EQ(shape.hotUsed, plain1.hotUsed - 2);
    EXPECT_EQ(shape.lowUsed, 2);
    // The request grows: blocks 1 and 2 are reserved already, block 4 exists with a level-0 page nobody wrote
    // (exchanged), block 5 is new at level 0. The window moves on as in resize().
    ASSERT_TRUE(request->resizeIncoming(cap2, hist2, {ordinalsOf({1, 2, 4})}));
    shape = shapeOf(*request);
    EXPECT_EQ(shape.fullLevels, (std::vector<int>{0, gpuLo.value(), gpuLo.value(), 0, gpuLo.value(), 0}));
    EXPECT_EQ(shape.windowLevels, plain2.windowLevels);
    EXPECT_EQ(shape.hotUsed, plain2.hotUsed - 3);
    EXPECT_EQ(shape.lowUsed, 3);
    request->close();
    EXPECT_EQ(f.freeSlots(gpuLo), f.totalSlots(gpuLo));
}

// Two layer groups are read in place and share a pool group in gpu.lo: each is named for itself, a block outside
// the window of its layer group cannot be named, and the one pool group is asked for the pages of both.
TEST(KvCacheManagerV2IncomingTest, LayerGroupsAreNamedEachForItself)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LifeCycleId const full{0};
    LifeCycleId const window{1};
    auto const tweak = [](KVCacheManagerConfig& config)
    {
        addWindowLayer(config);
        config.readInPlaceLayerGroups = std::vector<int>{0, 1};
    };
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo}, incomingRoutes(), tweak);
    CacheLevel const gpuLo = f.at(Lv::kGpuLo);
    int const tokensPerBlock = f.manager->tokensPerBlock();
    ASSERT_TRUE(f.storage->isReadInPlaceLifeCycle(full));
    ASSERT_TRUE(f.storage->isReadInPlaceLifeCycle(window));
    ASSERT_EQ(f.storage->getPoolGroupIndex(gpuLo, full), f.storage->getPoolGroupIndex(gpuLo, window));
    int const tokens = 4 * tokensPerBlock;
    auto request = newReceiver(f);
    // With a history of four blocks the window layer group has pages for blocks 2 and 3 only.
    EXPECT_THROW(request->resizeIncoming(tokens, tokens, {ordinalsOf({1, 2}), ordinalsOf({1})}), std::invalid_argument);
    EXPECT_EQ(request->numBlocks(), BlockOrdinal{0});
    EXPECT_EQ(f.freeSlots(gpuLo), f.totalSlots(gpuLo));
    SlotCount const hotFree = f.freeSlots(kHotLevel);
    ASSERT_TRUE(request->resizeIncoming(tokens, tokens, {ordinalsOf({1, 2}), ordinalsOf({2})}));
    EXPECT_EQ(levelsOf(request->pageInfo(full)), (std::vector<int>{0, gpuLo.value(), gpuLo.value(), 0}));
    EXPECT_EQ(levelsOf(request->pageInfo(window)), (std::vector<int>{-1, -1, gpuLo.value(), 0}));
    EXPECT_EQ(f.freeSlots(gpuLo), f.totalSlots(gpuLo) - 3);
    EXPECT_EQ(f.freeSlots(kHotLevel), hotFree - 3);
    // Three reserved pages, three different slots of the one pool group; each table of level 0 has -1 there.
    std::vector<int> slots{request->getInPlacePageIndices(full)[1], request->getInPlacePageIndices(full)[2],
        request->getInPlacePageIndices(window)[2]};
    std::sort(slots.begin(), slots.end());
    EXPECT_EQ(std::adjacent_find(slots.begin(), slots.end()), slots.end());
    EXPECT_GE(slots.front(), 0);
    EXPECT_EQ(toVector(request->getBasePageIndices(window))[2], kBadPageIndex.value());
    EXPECT_NE(toVector(request->getBasePageIndices(window))[3], kBadPageIndex.value());
    EXPECT_EQ(request->getInPlacePageIndices(window)[3], kBadPageIndex.value());
    request->suspend();
    ASSERT_TRUE(request->resume(f.cuStream()));
    EXPECT_EQ(levelsOf(request->pageInfo(window)), (std::vector<int>{-1, -1, gpuLo.value(), 0}));
    request->close();
    EXPECT_EQ(f.freeSlots(gpuLo), f.totalSlots(gpuLo));
    EXPECT_EQ(f.freeSlots(kHotLevel), hotFree);
}

// What cannot be named is refused before anything changes; a manager without a read-in-place level, and any
// manager when nothing is named, has resize().
TEST(KvCacheManagerV2IncomingTest, WhatCannotBeNamedIsRefusedAndNothingNamedIsResize)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto const lifeCycle = LevelTableFixture::kLifeCycle;
    {
        LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo}, incomingRoutes());
        int const tokensPerBlock = f.manager->tokensPerBlock();
        int const tokens = 4 * tokensPerBlock;
        auto request = newReceiver(f);
        using Blocks = std::vector<std::vector<BlockOrdinal>>;
        EXPECT_THROW(request->resizeIncoming(tokens, tokens, Blocks{ordinalsOf({2, 1})}), std::invalid_argument);
        EXPECT_THROW(request->resizeIncoming(tokens, tokens, Blocks{ordinalsOf({1, 1})}), std::invalid_argument);
        EXPECT_THROW(request->resizeIncoming(tokens, tokens, Blocks{ordinalsOf({-1})}), std::invalid_argument);
        EXPECT_THROW(request->resizeIncoming(tokens, tokens, Blocks{ordinalsOf({4})}), std::invalid_argument);
        // The last block is not full inside the history: its page is still written by the request.
        EXPECT_THROW(request->resizeIncoming(tokens, tokens - 1, Blocks{ordinalsOf({3})}), std::invalid_argument);
        EXPECT_THROW(request->resizeIncoming(tokens, tokens, Blocks{{}, ordinalsOf({0})}), std::out_of_range);
        EXPECT_THROW(request->resizeIncoming(tokens - 1, tokens, Blocks{ordinalsOf({0})}), std::invalid_argument);
        EXPECT_EQ(request->numBlocks(), BlockOrdinal{0});
        EXPECT_EQ(request->capacity(), 0);
        EXPECT_EQ(f.freeSlots(kHotLevel), f.totalSlots(kHotLevel));
        EXPECT_EQ(f.freeSlots(f.at(Lv::kGpuLo)), f.totalSlots(f.at(Lv::kGpuLo)));
        // A request that is not running cannot reserve; one that is cannot shrink through this call.
        request->suspend();
        EXPECT_THROW(request->resizeIncoming(tokens, tokens, Blocks{ordinalsOf({0})}), LogicError);
        ASSERT_TRUE(request->resume(f.cuStream()));
        ASSERT_TRUE(request->resizeIncoming(tokens, tokens, Blocks{ordinalsOf({0})}));
        EXPECT_THROW(
            request->resizeIncoming(tokensPerBlock, std::nullopt, Blocks{ordinalsOf({0})}), std::invalid_argument);
        // Nothing named and no capacity: only the named exchange is asked for, here of a block that was made at
        // level 0 (the call right after a resize).
        ASSERT_TRUE(request->resizeIncoming(std::nullopt, std::nullopt, Blocks{ordinalsOf({0, 2})}));
        EXPECT_EQ(levelsOf(request->pageInfo(lifeCycle)), (std::vector<int>{1, 0, 1, 0}));
        EXPECT_EQ(f.freeSlots(kHotLevel), f.totalSlots(kHotLevel) - 2);
        request->close();
    }
    // A manager without a level list (main's tiers): nothing named is resize(), a named block has nowhere to go.
    {
        auto manager = std::make_shared<KvCacheManager>(
            makeLevelTableConfig({Lv::kGpuHi, Lv::kHostHi}, /*withPrecisions=*/false), nullptr, nullptr);
        ASSERT_FALSE(manager->storage().hasLevelTable());
        cudaStream_t stream{};
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        int const tokens = 3 * manager->tokensPerBlock();
        auto plain = manager->createKvCache({}, {}, 1);
        auto other = manager->createKvCache({}, {}, 2);
        ASSERT_TRUE(plain->resume(reinterpret_cast<CUstream>(stream)));
        ASSERT_TRUE(other->resume(reinterpret_cast<CUstream>(stream)));
        EXPECT_THROW(other->resizeIncoming(tokens, tokens, {ordinalsOf({0})}), LogicError);
        EXPECT_EQ(other->numBlocks(), BlockOrdinal{0});
        ASSERT_TRUE(plain->resize(tokens, tokens));
        ASSERT_TRUE(other->resizeIncoming(tokens, tokens, {}));
        ASSERT_TRUE(other->resizeIncoming(tokens, tokens, {{}}));
        EXPECT_EQ(levelsOf(other->pageInfo(lifeCycle)), levelsOf(plain->pageInfo(lifeCycle)));
        EXPECT_EQ(other->capacity(), plain->capacity());
        EXPECT_EQ(other->historyLength(), plain->historyLength());
        EXPECT_EQ(other->getInPlacePageIndices(lifeCycle), std::vector<int>(3, kBadPageIndex.value()));
        EXPECT_EQ(std::count(other->getBasePageIndices(lifeCycle).data(),
                      other->getBasePageIndices(lifeCycle).data() + 3, kBadPageIndex.value()),
            0);
        other->close();
        plain->close();
        cudaStreamDestroy(stream);
    }
}

INSTANTIATE_TEST_SUITE_P(RunsLast, LevelTableWriteThroughTest, ::testing::Values(0));

} // namespace
