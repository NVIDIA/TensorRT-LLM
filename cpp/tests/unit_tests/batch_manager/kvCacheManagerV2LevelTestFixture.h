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

#include "kvCacheManagerV2TestUtils.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/blockRadixTree.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storageManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/virtualLevels.h"
#include "tensorrt_llm/common/tllmException.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace kvcm2_level_test
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeTieredConfig;

// Test-local move-kind classifier derived from StorageManager::diagnosticMovedPageCount() (production code uses
// TransitionTransferFn).
enum class TestOp : size_t
{
    kRawCopy = 0,
    kEncode = 1,
    kDecode = 2,
    kTranscode = 3,
};
using LevelConversion = TestOp;
inline constexpr size_t kNumLevelConversions = 4;

inline uint64_t testOpPages(StorageManager const& storage, TestOp op, std::optional<LayerGroupId> onlyLg = std::nullopt)
{
    uint64_t total = 0;
    for (CacheLevel src{0}; src < storage.numCacheLevels(); ++src)
    {
        for (CacheLevel dst{0}; dst < storage.numCacheLevels(); ++dst)
        {
            if (src == dst)
                continue;
            TestOp const kind = (src == kHotLevel)                       ? TestOp::kEncode
                : (dst == kHotLevel)                                     ? TestOp::kDecode
                : (storage.cacheFormat(src) == storage.cacheFormat(dst)) ? TestOp::kRawCopy
                                                                         : TestOp::kTranscode;
            if (kind != op)
                continue;
            for (LifeCycleId lc{0}; lc < storage.numLifeCycles(); ++lc)
            {
                if (onlyLg.has_value() && lc != *onlyLg)
                    continue;
                for (size_t c = 0; c < kNumMoveCauses; ++c)
                    total += storage.diagnosticMovedPageCount(src, dst, lc, static_cast<MoveCause>(c));
            }
        }
    }
    return total;
}

inline TestOp testConversionBetween(bool srcHot, CacheFormat sf, bool dstHot, CacheFormat df)
{
    if (srcHot && dstHot)
        return TestOp::kRawCopy;
    if (srcHot)
        return TestOp::kEncode;
    if (dstHot)
        return TestOp::kDecode;
    return sf == df ? TestOp::kRawCopy : TestOp::kTranscode;
}

// Test-local edge shorthand converted into declarative CacheLevelConfig lists by buildLevelConfigs().
enum class TestEdge : uint8_t
{
    kForbidden = 0,
    kEvict = 1,
    kTransfer = 2,
    kBoth = 3,
    kRestore = 4,
    kPagePressure = 5,
};

struct TestCell
{
    int src;
    int dst;
    TestEdge kind;
};

using Cells = std::vector<TestCell>;
using TransitionKind = TestEdge;

inline constexpr CacheFormat kHigh = kNativeFormat;
inline constexpr CacheFormat kLow = 1;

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

inline constexpr std::array<Lv, 6> kAllLevels{
    Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo};

inline CacheFormat precisionOf(Lv level)
{
    return static_cast<int>(level) % 2 == 0 ? kHigh : kLow;
}

inline CacheTier tierOf(Lv level)
{
    return level <= Lv::kGpuLo ? CacheTier::GPU_MEM : level <= Lv::kHostLo ? CacheTier::HOST_MEM : CacheTier::DISK;
}

inline std::string nameOf(std::vector<Lv> const& levels)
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
inline std::vector<std::vector<Lv>> allValidLevelLists()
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

//! The index in `levels` of one of the six levels, or -1.
inline int indexOf(std::vector<Lv> const& levels, Lv level)
{
    auto const it = std::find(levels.begin(), levels.end(), level);
    return it == levels.end() ? -1 : static_cast<int>(it - levels.begin());
}

//! Sets the kind of one pair in a list of cells: replaces the entry of the pair, or appends one.
inline void setCell(Cells& routes, int src, int dst, TransitionKind kind)
{
    for (auto& entry : routes)
    {
        if (entry.src == src && entry.dst == dst)
        {
            entry.kind = kind;
            return;
        }
    }
    routes.push_back({src, dst, kind});
}

// ---------------------------------------------------------------------------
// The cells of the methods. The base default of a level list never changes a precision, so a list with a LOW
// level is valid only with the cells of a method (KVCacheManagerConfig::transitionCells). These are the cells each
// method of the framework passes, for whatever levels of `levels` are built.
// ---------------------------------------------------------------------------

//! Cold page without re-quantization (gpu.hi, gpu.lo, host.lo(, disk.lo)), the owner's rule of SCOPE item 25:
//! memory pressure quantizes a level-0 page into gpu.lo, ONCE; the page is read there, falls to the LOW levels
//! below by plain copies and comes back only as far as gpu.lo, by plain copies (the base default). The method
//! passes ONE cell, gpu.hi -> gpu.lo under pressure: no cell leads from a LOW level into gpu.hi, nothing is
//! decoded. The cell follows the pressure machinery to choose its pages: that is this method's algorithm (SCOPE
//! item 24).
inline Cells noRequantColdPageCells(std::vector<Lv> const& levels)
{
    Cells routes;
    routes.push_back({0, indexOf(levels, Lv::kGpuLo), TransitionKind::kEvict});
    return routes;
}

//! Memory pressure quantizes a level-0 page into gpu.lo AND every LOW level returns to level 0 decoded (what the
//! method above passed until SCOPE item 25; still a matrix a method may pass): the decode return is taken by a
//! page that is locked at level 0, which is a page a request still writes.
inline Cells pressureWithDecodeReturnCells(std::vector<Lv> const& levels)
{
    Cells routes;
    routes.push_back({0, indexOf(levels, Lv::kGpuLo), TransitionKind::kEvict});
    for (int level = 1; level < static_cast<int>(levels.size()); ++level)
    {
        if (precisionOf(levels[static_cast<size_t>(level)]) == kLow)
        {
            routes.push_back({level, 0, TransitionKind::kRestore});
        }
    }
    return routes;
}

//! Mixed precision first N / last N, and hot / cold: the one cell gpu.hi -> gpu.lo, taken by the algorithm.
inline Cells transferMethodCells(std::vector<Lv> const& levels)
{
    Cells routes;
    routes.push_back({0, indexOf(levels, Lv::kGpuLo), TransitionKind::kTransfer});
    return routes;
}

//! EVERY cell that has a conversion, for the tests of the MECHANISMS (conversions, counters, statistics, the
//! general transfer): they need pages in every level, moved by pressure, by an algorithm and by a request. It is
//! the matrix the first level-table build generated by itself, written out the way a method passes its cells:
//! memory pressure on level 0 goes to the first level of the preferred precision (keep precision: HIGH, else LOW;
//! demote first: LOW, else HIGH) and may be taken by an algorithm when it quantizes or fills gpu.lo; an algorithm
//! may take every other deeper pair; every level below level 0 returns to level 0, a LOW level first to gpu.lo
//! by a plain copy; prefetch between the levels below the GPU.
inline Cells everyCell(std::vector<Lv> const& levels, bool demoteFirst = false)
{
    Cells routes;
    int const count = static_cast<int>(levels.size());
    auto const precision = [&](int level) { return precisionOf(levels[static_cast<size_t>(level)]); };
    auto const firstOf = [&](int after, CacheFormat wanted)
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
    CacheFormat const preferred = demoteFirst ? kLow : kHigh;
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
            auto const op = testConversionBetween(src == 0, precision(src), dst == 0, precision(dst));
            if (op == LevelConversion::kTranscode)
            {
                continue;
            }
            bool const readInPlace = levels[static_cast<size_t>(dst)] == Lv::kGpuLo;
            TransitionKind kind = TransitionKind::kTransfer;
            if (dst > src)
            {
                kind = dst != successor ? TransitionKind::kTransfer
                    : ((op == LevelConversion::kEncode && precision(dst) != kHigh) || readInPlace)
                    ? TransitionKind::kBoth
                    : TransitionKind::kEvict;
            }
            else if (dst == 0 || (readInPlace && op == LevelConversion::kRawCopy))
            {
                kind = TransitionKind::kRestore;
            }
            routes.push_back({src, dst, kind});
        }
    }
    return routes;
}

//! everyCell() with single pairs changed.
inline Cells everyCellBut(std::vector<Lv> const& levels, Cells const& changes, bool demoteFirst = false)
{
    auto routes = everyCell(levels, demoteFirst);
    for (auto const& change : changes)
    {
        setCell(routes, change.src, change.dst, change.kind);
    }
    return routes;
}

//! Convert (levels, test cells, optional skip lists) into declarative std::vector<CacheLevelConfig>.
inline std::vector<TierLevelSpec> buildTierSpecs(std::vector<Lv> const& levels, Cells const& cells,
    std::vector<std::vector<int>> const& skipped = {}, bool includeBaseDefaults = true)
{
    int const n = static_cast<int>(levels.size());
    std::vector<TierLevelSpec> out(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
    {
        out[static_cast<size_t>(i)].tier = tierOf(levels[static_cast<size_t>(i)]);
        CacheFormat const fmt = precisionOf(levels[static_cast<size_t>(i)]);
        if (fmt != kNativeFormat)
        {
            out[static_cast<size_t>(i)].codecIndex = fmt - 1;
        }
        if (static_cast<size_t>(i) < skipped.size())
        {
            out[static_cast<size_t>(i)].skipGroups = skipped[static_cast<size_t>(i)];
        }
    }
    std::vector<std::vector<TestEdge>> grid(
        static_cast<size_t>(n), std::vector<TestEdge>(static_cast<size_t>(n), TestEdge::kForbidden));
    if (includeBaseDefaults)
    {
        for (int src = 0; src < n; ++src)
        {
            CacheFormat const sf = precisionOf(levels[static_cast<size_t>(src)]);
            for (int dst = src + 1; dst < n; ++dst)
            {
                if (precisionOf(levels[static_cast<size_t>(dst)]) == sf)
                {
                    grid[src][dst] = TestEdge::kEvict;
                    break;
                }
            }
            for (int dst = 0; dst < src; ++dst)
            {
                CacheFormat const df = precisionOf(levels[static_cast<size_t>(dst)]);
                if (dst == 0 && sf == kNativeFormat)
                {
                    grid[src][dst] = TestEdge::kRestore;
                }
                else if (sf == df)
                {
                    if (levels[static_cast<size_t>(dst)] == Lv::kGpuLo)
                    {
                        grid[src][dst] = TestEdge::kRestore;
                    }
                    else if (tierOf(levels[static_cast<size_t>(src)]) != CacheTier::GPU_MEM
                        && tierOf(levels[static_cast<size_t>(dst)]) != CacheTier::GPU_MEM)
                    {
                        grid[src][dst] = TestEdge::kTransfer;
                    }
                }
            }
        }
    }
    for (auto const& c : cells)
    {
        if (c.src >= 0 && c.src < n && c.dst >= 0 && c.dst < n)
        {
            if (c.kind == TestEdge::kEvict || c.kind == TestEdge::kBoth)
            {
                for (int d = 0; d < n; ++d)
                {
                    if (d != c.dst && grid[c.src][d] == TestEdge::kEvict)
                    {
                        grid[c.src][d] = TestEdge::kForbidden;
                    }
                    else if (d != c.dst && grid[c.src][d] == TestEdge::kBoth)
                    {
                        grid[c.src][d] = TestEdge::kTransfer;
                    }
                }
            }
            grid[c.src][c.dst] = c.kind;
        }
        else if (c.src >= 0 && c.src < n)
        {
            out[static_cast<size_t>(c.src)].transfer.push_back(c.dst);
        }
    }
    for (int src = 0; src < n; ++src)
    {
        auto& cfg = out[static_cast<size_t>(src)];
        for (int dst = 0; dst < n; ++dst)
        {
            if (grid[src][dst] == TestEdge::kEvict || grid[src][dst] == TestEdge::kBoth)
            {
                cfg.evict.push_back(dst);
            }
        }
        for (int dst = 0; dst < n; ++dst)
        {
            if (grid[src][dst] == TestEdge::kPagePressure)
            {
                cfg.evict.push_back(dst);
            }
            if (grid[src][dst] == TestEdge::kTransfer || grid[src][dst] == TestEdge::kBoth)
            {
                cfg.transfer.push_back(dst);
            }
            if (grid[src][dst] == TestEdge::kRestore && dst != 0)
            {
                cfg.restore.push_back(dst);
            }
        }
        if (src != 0 && grid[src][0] == TestEdge::kRestore)
        {
            cfg.restore.push_back(0);
        }
    }
    return out;
}

inline void applyTierSpecs(std::vector<CacheTierConfig>& tiers, std::vector<TierLevelSpec> const& specs)
{
    ASSERT_EQ(tiers.size(), specs.size());
    for (size_t i = 0; i < tiers.size(); ++i)
    {
        std::visit(
            [&](auto& t)
            {
                if constexpr (!std::is_same_v<std::decay_t<decltype(t)>, RemoteCacheTierConfig>)
                {
                    t.codecIndex = specs[i].codecIndex;
                    t.evict = specs[i].evict;
                    t.transfer = specs[i].transfer;
                    t.restore = specs[i].restore;
                    t.skipGroups = specs[i].skipGroups;
                }
            },
            tiers[i]);
    }
}

inline void applyLevels(KVCacheManagerConfig& config, std::vector<Lv> const& levels, Cells const& cells,
    std::vector<std::vector<int>> const& skipped = {})
{
    applyTierSpecs(config.cacheTiers, buildTierSpecs(levels, cells, skipped));
}

inline constexpr size_t kPageBytes = 1UL << 20;
inline constexpr size_t kLevelQuota = 8UL << 20;

//! The LOW codec of these tests: a cold page is the first half of the hot page. A page that went through it and
//! back holds its first half and kDecodedFill in the second half; a page that only went through HIGH levels holds
//! every byte it had. Half-size slots also make a wrong layout visible in every size check.
class HalvingColdPageCodec final : public IKvCacheColdPageCodec
{
public:
    static constexpr uint8_t kDecodedFill = 0xEE;

    explicit HalvingColdPageCodec(size_t divisor = 2, uint8_t decodedFill = kDecodedFill)
        : mDivisor(divisor)
        , mDecodedFill(decodedFill)
    {
    }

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
        return it == mLayouts.end() ? 0 : it->second.pools[PoolIndex{0}].slotBytes / mDivisor;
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
        size_t const coldBytes = pool.slotBytes / mDivisor;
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
        size_t const coldBytes = pool.slotBytes / mDivisor;
        for (size_t i = 0; i < count; ++i)
        {
            auto* hotPtr = reinterpret_cast<char*>(pool.baseAddress) + indices[i].dst * pool.slotBytes;
            auto const* coldPtr = static_cast<char const*>(cold) + indices[i].src * coldBytes;
            if (cudaMemcpyAsync(hotPtr, coldPtr, coldBytes, cudaMemcpyDefault, stream) != cudaSuccess
                || cudaMemsetAsync(hotPtr + coldBytes, mDecodedFill, pool.slotBytes - coldBytes, stream) != cudaSuccess)
            {
                return false;
            }
        }
        return true;
    }

    size_t encodedPages = 0;
    size_t decodedPages = 0;

private:
    size_t mDivisor = 2;
    uint8_t mDecodedFill = kDecodedFill;
    std::unordered_map<int, PoolGroupDesc> mLayouts;
};

inline bool hasLowLevel(std::vector<Lv> const& levels)
{
    return std::any_of(levels.begin(), levels.end(), [](Lv level) { return precisionOf(level) == kLow; });
}

//! One full-attention layer with a 1 MiB page; 8 MiB per level. gpu.lo is read in place. A precision list with a
//! LOW level comes with every cell (everyCell): the base default alone is not valid for it.
inline KVCacheManagerConfig makeLevelTableConfig(std::vector<Lv> const& levels, bool withPrecisions = true)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    for (Lv level : levels)
    {
        switch (tierOf(level))
        {
        case CacheTier::GPU_MEM: config.cacheTiers.emplace_back(GpuCacheTierConfig{kLevelQuota}); break;
        case CacheTier::HOST_MEM: config.cacheTiers.emplace_back(HostCacheTierConfig{kLevelQuota}); break;
        default: config.cacheTiers.emplace_back(DiskCacheTierConfig{kLevelQuota, "/tmp"}); break;
        }
    }
    if (withPrecisions)
    {
        applyLevels(config, levels, hasLowLevel(levels) ? everyCell(levels) : Cells{});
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

    explicit LevelTableFixture(std::vector<Lv> levelList, std::optional<Cells> routes = std::nullopt,
        std::function<void(KVCacheManagerConfig&)> const& tweak = {})
        : levels(std::move(levelList))
    {
        // Without routes: every cell (a list with a LOW level), or the base default (only HIGH levels).
        auto config = makeLevelTableConfig(levels);
        if (routes.has_value())
        {
            applyLevels(config, levels, *routes);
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

    std::array<uint64_t, kNumLevelConversions> ops() const
    {
        std::array<uint64_t, kNumLevelConversions> pages{};
        for (size_t op = 0; op < kNumLevelConversions; ++op)
        {
            pages[op] = testOpPages(*storage, static_cast<LevelConversion>(op));
        }
        return pages;
    }

    //! The conversions run since `before`, as {raw copy, encode high, encode low, decode high, decode low}.
    std::array<uint64_t, kNumLevelConversions> opsSince(std::array<uint64_t, kNumLevelConversions> const& before) const
    {
        auto pages = ops();
        for (size_t op = 0; op < kNumLevelConversions; ++op)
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

struct TestDeviceMoves
{
    uint64_t demotedPages = 0;
    uint64_t promotedPages = 0;
};

inline TestDeviceMoves testDeviceLevelMoves(StorageManager const& storage)
{
    TestDeviceMoves res{};
    for (CacheLevel src{0}; src < storage.numCacheLevels(); ++src)
    {
        if (!storage.isDeviceLevel(src))
            continue;
        for (CacheLevel dst{0}; dst < storage.numCacheLevels(); ++dst)
        {
            if (src == dst || !storage.isDeviceLevel(dst))
                continue;
            uint64_t& bucket = src < dst ? res.demotedPages : res.promotedPages;
            for (LifeCycleId lc{0}; lc < storage.numLifeCycles(); ++lc)
                for (size_t c = 0; c < kNumMoveCauses; ++c)
                    bucket += storage.diagnosticMovedPageCount(src, dst, lc, static_cast<MoveCause>(c));
        }
    }
    return res;
}

using Ops = std::array<uint64_t, kNumLevelConversions>; // {raw copy, encode high, encode low, decode high, decode low}

using Rows = std::vector<std::string>;

//! One string per source level: "." for the level itself, "-" for a forbidden cell, else "<kind>:<conversion>"
//! with P pressure, A algorithm, B both, R return, T pressure for a page that names the level as its target.
inline Rows render(LevelTransitionMatrix const& matrix)
{
    static constexpr char const* kOps[] = {"copy", "enc", "dec", "xcd"};
    Rows rows;
    for (CacheLevel src{0}; src < matrix.numLevels(); ++src)
    {
        auto const succ = matrix.defaultEvictionTarget(src);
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

inline LevelTransitionMatrix matrixOf(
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

inline constexpr auto kForbid = TransitionKind::kForbidden;
inline constexpr auto kByPressure = TransitionKind::kEvict;
inline constexpr auto kByAlgorithm = TransitionKind::kTransfer;
inline constexpr auto kByBoth = TransitionKind::kBoth;
inline constexpr auto kOnReturn = TransitionKind::kRestore;

//! The sentence a refused matrix fails with ("" when it is accepted).
inline std::string refusalOf(std::vector<Lv> const& levels, Cells const& cells = {})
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

inline std::vector<BlockTransferResult> transfer(std::vector<KvCache*> const& caches,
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

inline std::vector<int> movedInts(BlockTransferResult const& r)
{
    std::vector<int> out;
    for (auto const b : r.moved)
    {
        out.push_back(b.value());
    }
    return out;
}

inline void makeGpuLoSmall(KVCacheManagerConfig& config)
{
    std::get<GpuCacheTierConfig>(config.cacheTiers[1]).quota = 2UL << 20;
}

inline uint64_t movedBy(StorageManager const& storage, CacheLevel src, CacheLevel dst, MoveCause cause)
{
    uint64_t pages = 0;
    for (LifeCycleId lifeCycle{0}; lifeCycle < storage.numLifeCycles(); ++lifeCycle)
    {
        pages += storage.diagnosticMovedPageCount(src, dst, lifeCycle, cause);
    }
    return pages;
}

//! A committed page of one block of `lifeCycle` at `level` in `slot`, as a request's commit leaves it: in the radix
//! tree and queued for eviction.
inline SharedPtr<CommittedPage> makeCommittedPage(KvCacheManager& manager, StorageManager& storage, CacheLevel level,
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

inline KVCacheManagerConfig makeExplicitTieredConfig(
    int tokensPerBlock, std::vector<CacheTierConfig> tiers, size_t pageBytes = kPageBytes)
{
    KVCacheManagerConfig cfg;
    cfg.tokensPerBlock = tokensPerBlock;
    cfg.cacheTiers = std::move(tiers);
    cfg.layers = {AttentionLayerConfig{LayerId{0}, {BufferConfig{DataRole{"key"}, pageBytes}}}};
    cfg.maxUtilForResume = 1.0F;
    return cfg;
}

inline std::vector<TokenIdExt> makeTokenVec(int start, int count)
{
    std::vector<TokenIdExt> out;
    out.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i)
    {
        out.emplace_back(TokenId{start + i});
    }
    return out;
}

} // namespace kvcm2_level_test
