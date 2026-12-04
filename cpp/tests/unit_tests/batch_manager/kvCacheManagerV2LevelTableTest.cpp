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
//   Rules*        the pure functions: valid level lists, the transition matrix (base default, main's tiers, the
//                 cells of a method and their refusals).
//   everything else runs a real manager on a GPU: the conversion each migration runs, that a precision list which
//                 only spells out what the manager does without one changes nothing, the low GPU level read in
//                 place, the general transfer, the counters, layer groups that skip a level, a page's own
//                 pressure target, and pages that arrive from a peer.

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

//! The cells of the transition matrix a method passes (KVCacheManagerConfig::transitionCells).
using Cells = std::vector<TransitionCell>;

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

//! The index in `levels` of one of the six levels, or -1.
int indexOf(std::vector<Lv> const& levels, Lv level)
{
    auto const it = std::find(levels.begin(), levels.end(), level);
    return it == levels.end() ? -1 : static_cast<int>(it - levels.begin());
}

//! Sets the kind of one pair in a list of cells: replaces the entry of the pair, or appends one.
void setCell(Cells& routes, int src, int dst, TransitionKind kind)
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
Cells noRequantColdPageCells(std::vector<Lv> const& levels)
{
    Cells routes;
    routes.push_back({0, indexOf(levels, Lv::kGpuLo), TransitionKind::kPressure});
    return routes;
}

//! Memory pressure quantizes a level-0 page into gpu.lo AND every LOW level returns to level 0 decoded (what the
//! method above passed until SCOPE item 25; still a matrix a method may pass): the decode return is taken by a
//! page that is locked at level 0, which is a page a request still writes.
Cells pressureWithDecodeReturnCells(std::vector<Lv> const& levels)
{
    Cells routes;
    routes.push_back({0, indexOf(levels, Lv::kGpuLo), TransitionKind::kPressure});
    for (int level = 1; level < static_cast<int>(levels.size()); ++level)
    {
        if (precisionOf(levels[static_cast<size_t>(level)]) == kLow)
        {
            routes.push_back({level, 0, TransitionKind::kReturn});
        }
    }
    return routes;
}

//! Mixed precision first N / last N, and hot / cold: the one cell gpu.hi -> gpu.lo, taken by the algorithm.
Cells transferMethodCells(std::vector<Lv> const& levels)
{
    Cells routes;
    routes.push_back({0, indexOf(levels, Lv::kGpuLo), TransitionKind::kAlgorithm});
    return routes;
}

//! EVERY cell that has a conversion, for the tests of the MECHANISMS (conversions, counters, statistics, the
//! general transfer): they need pages in every level, moved by pressure, by an algorithm and by a request. It is
//! the matrix the first level-table build generated by itself, written out the way a method passes its cells:
//! memory pressure on level 0 goes to the first level of the preferred precision (keep precision: HIGH, else LOW;
//! demote first: LOW, else HIGH) and may be taken by an algorithm when it quantizes or fills gpu.lo; an algorithm
//! may take every other deeper pair; every level below level 0 returns to level 0, a LOW level first to gpu.lo
//! by a plain copy; prefetch between the levels below the GPU.
Cells everyCell(std::vector<Lv> const& levels, bool demoteFirst = false)
{
    Cells routes;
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
    CachePrecision const preferred = demoteFirst ? kLow : kHigh;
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
                kind = dst != successor                              ? TransitionKind::kAlgorithm
                    : (op == MigrationOp::kEncodeLow || readInPlace) ? TransitionKind::kBoth
                                                                     : TransitionKind::kPressure;
            }
            else if (dst == 0 || (readInPlace && op == MigrationOp::kRawCopy))
            {
                kind = TransitionKind::kReturn;
            }
            routes.push_back({src, dst, kind});
        }
    }
    return routes;
}

//! everyCell() with single pairs changed.
Cells everyCellBut(std::vector<Lv> const& levels, Cells const& changes, bool demoteFirst = false)
{
    auto routes = everyCell(levels, demoteFirst);
    for (auto const& change : changes)
    {
        setCell(routes, change.src, change.dst, change.kind);
    }
    return routes;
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
                || cudaMemsetAsync(hotPtr + coldBytes, kDecodedFill, pool.slotBytes - coldBytes, stream) != cudaSuccess)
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
        case CacheTier::GPU_MEM: config.cacheTiers.emplace_back(GpuCacheTierConfig{kLevelQuota}); break;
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
        config.transitionCells = everyCell(levels);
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
            config.transitionCells = std::move(*routes);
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

TEST(KvCacheManagerV2LevelTableTest, ConfigValidatesThePrecisionListAndTheCells)
{
    for (auto const& levels : allValidLevelLists())
    {
        EXPECT_NO_THROW(makeLevelTableConfig(levels).validate()) << nameOf(levels);
        // The base default alone (no cell of a method) is valid exactly for a list without a LOW level: nothing
        // fills a LOW level, and nothing brings a page back from one.
        auto bare = makeLevelTableConfig(levels);
        bare.transitionCells.clear();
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

    std::vector<Lv> const four{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
    auto config = makeLevelTableConfig(four);
    config.cacheTierPrecisions.pop_back();
    EXPECT_THROW(config.validate(), std::invalid_argument);
    // The cells of each method are accepted; a cell without a conversion is refused.
    config = makeLevelTableConfig(four);
    config.transitionCells = transferMethodCells(four);
    EXPECT_NO_THROW(config.validate());
    config.transitionCells = pressureWithDecodeReturnCells(four);
    EXPECT_NO_THROW(config.validate());
    config.transitionCells = everyCell(four, /*demoteFirst=*/true);
    EXPECT_NO_THROW(config.validate());
    config.transitionCells.push_back({1, 2, TransitionKind::kAlgorithm});
    EXPECT_THROW(config.validate(), std::invalid_argument);
    // Cells need a precision list.
    config = makeLevelTableConfig({Lv::kGpuHi, Lv::kHostHi}, /*withPrecisions=*/false);
    config.transitionCells = {{0, 1, TransitionKind::kPressure}};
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
        EXPECT_FALSE(manager->storage().hasLevelTable());
        EXPECT_EQ(manager->storage().cachePrecision(CacheLevel{1}), kLow); // a label only
    });
}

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
            config.cacheTierPrecisions.assign(tiers.size(), withCodec ? kLow : kHigh);
            config.cacheTierPrecisions[0] = kHigh;
            if (withCodec)
            {
                // Main's cold-page compression, written as what it is in the level framework: a method that lets
                // memory pressure quantize a level-0 page into the next level and decodes it back into level 0.
                Cells routes;
                routes.push_back({0, 1, TransitionKind::kPressure});
                for (int level = 1; level < static_cast<int>(tiers.size()); ++level)
                {
                    routes.push_back({level, 0, TransitionKind::kReturn});
                }
                config.transitionCells = routes;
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

// (shape, with a codec).
INSTANTIATE_TEST_SUITE_P(Shapes, SinglePrecisionTest,
    ::testing::Values(
        std::make_tuple(0, false), std::make_tuple(0, true), std::make_tuple(1, false), std::make_tuple(1, true)));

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
    EXPECT_TRUE(LevelTableFixture::holds(
        f.pageBytesOf(*f.page(sequence, 1)), sequence.pattern(1), kPageBytes / 2, HalvingColdPageCodec::kDecodedFill));
    // Straight into the two disk levels and back, through the staging buffer.
    move(0, Lv::kDiskHi, MigrationOp::kEncodeHigh);
    move(0, Lv::kGpuHi, MigrationOp::kDecodeHigh);
    EXPECT_TRUE(LevelTableFixture::holds(f.pageBytesOf(*f.page(sequence, 0)), sequence.pattern(0), kPageBytes, 0));
    move(1, Lv::kDiskLo, MigrationOp::kEncodeLow);
    move(1, Lv::kGpuHi, MigrationOp::kDecodeLow);
    EXPECT_TRUE(LevelTableFixture::holds(
        f.pageBytesOf(*f.page(sequence, 1)), sequence.pattern(1), kPageBytes / 2, HalvingColdPageCodec::kDecodedFill));
    // The counters are kept per layer group; there is one here.
    EXPECT_EQ(storage.migrationOpPages(MigrationOp::kEncodeLow, LayerGroupId{0}),
        storage.migrationOpPages(MigrationOp::kEncodeLow));
    // Two of the moves were between the two GPU levels: neither an offload nor an onboard.
    EXPECT_EQ(storage.deviceLevelMoves().demotedPages, 1U);
    EXPECT_EQ(storage.deviceLevelMoves().promotedPages, 1U);
}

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
    // The blocks after the first kKeptBlocks go to the low GPU level by the general transfer (an algorithm's cell).
    std::vector<BlockOrdinal> lowered;
    for (int block = kKeptBlocks; block < kBlocks; ++block)
    {
        lowered.emplace_back(block);
    }
    EXPECT_EQ(KvCache::transferBlocks({writer.get()}, {lowered}, f.at(Lv::kGpuLo)).front(),
        std::vector<TransferResult>(kBlocks - kKeptBlocks, TransferResult::kMoved));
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

//! A committed page of one block of `lifeCycle` at `level` in `slot`, as a request's commit leaves it: in the radix
//! tree and queued for eviction.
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
        config.cacheTierPrecisions = {kHigh, kLow, kLow};
        // Pressure on level 0 goes into gpu.lo here (the cells of "every cell").
        config.transitionCells = everyCell({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostLo});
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

//! The matrix of a level list; with precisions gpu.lo is read in place. Without precisions every level below
//! level 0 has `label`.
TransitionMatrix matrixOf(
    std::vector<Lv> const& levels, Cells const& cells = {}, bool withPrecisions = true, CachePrecision label = kHigh)
{
    std::vector<CacheTier> tiers;
    std::vector<CachePrecision> precisions;
    std::vector<CachePrecision> labels;
    for (Lv level : levels)
    {
        tiers.push_back(tierOf(level));
        if (withPrecisions)
        {
            precisions.push_back(precisionOf(level));
        }
        labels.push_back(label);
    }
    return TransitionMatrix(tiers, precisions, labels, cells);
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
        config.cacheTierPrecisions = {kHigh, kLow, kHigh, kLow};
        Cells cells = noRequantColdPageCells(levels);
        cells.push_back({0, indexOf(levels, Lv::kHostHi), TransitionKind::kPagePressure});
        config.transitionCells = cells;
        config.cacheTierSkippedLayerGroups = std::move(skipped);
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
    EXPECT_EQ(render(storage.transitionMatrix()),
        (Rows{". P:enc T:pack -", "- . - P:copy", "R:unpack - . -", "- R:copy - ."}));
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
    EXPECT_EQ(storage.migrationOpPages(MigrationOp::kEncodeLow, window), 0U);
    EXPECT_EQ(storage.migrationOpPages(MigrationOp::kEncodeHigh, window), 2U);
    EXPECT_EQ(storage.migrationOpPages(MigrationOp::kEncodeLow, kept), 2U);
    pressure(gpuLo);
    EXPECT_EQ(pages[0]->cacheLevel, hostLo);
    EXPECT_EQ(pages[1]->cacheLevel, hostLo);
    EXPECT_EQ(pages[2]->cacheLevel, hostHi);
    EXPECT_EQ(storage.migrationOpPages(MigrationOp::kRawCopy, kept), 2U);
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
TEST(KvCacheManagerV2TransitionTest, RulesTheBaseDefaultAndMainsTiers)
{
    // Main's tiers, no precision list. Traditional manager: chain gpu -> host -> disk, every return to level 0.
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi, Lv::kHostHi, Lv::kDiskHi}, {}, /*withPrecisions=*/false)),
        (Rows{". P:pack A:pack", "R:unpack . P:copy", "R:unpack A:copy ."}));
    // Main's cold page (no precision list, a codec: every level below level 0 is labelled LOW).
    EXPECT_EQ(render(matrixOf({Lv::kGpuHi, Lv::kHostLo, Lv::kDiskLo}, {}, /*withPrecisions=*/false, kLow)),
        (Rows{". B:enc A:enc", "R:dec . P:copy", "R:dec A:copy ."}));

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
        EXPECT_NE(
            refusalOf(levels).find("cache level 1 is a low-precision GPU level that nothing fills"), std::string::npos)
            << nameOf(levels) << ": " << refusalOf(levels);
    }
}

TEST(KvCacheManagerV2TransitionTest, RulesMethodCellsAndTheirRefusals)
{
    std::vector<Lv> const four{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo};
    std::vector<Lv> const six{Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo};
    // Every cell (the mechanism tests' matrix), with single pairs changed.
    auto const with = [&](std::vector<TransitionCell> cells) { return everyCellBut(four, cells); };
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

    auto const refuse = [&](std::vector<Lv> const& levels, std::vector<TransitionCell> cells, char const* why)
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
        TransitionMatrix({CacheTier::GPU_MEM, CacheTier::HOST_MEM, CacheTier::HOST_MEM}, {kHigh, kLow, kHigh}, {}, {}),
        std::invalid_argument);
    // Cells need a precision list.
    EXPECT_THROW(
        matrixOf({Lv::kGpuHi, Lv::kHostHi}, Cells{{0, 1, kByBoth}}, /*withPrecisions=*/false), std::invalid_argument);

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
    config.cacheTiers[1] = GpuCacheTierConfig{2UL << 20};
}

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
    EXPECT_EQ(
        transfer({writer.get()}, {{0, 4, 9}}, gpuLo), (Results{{Tr::kAlreadyThere, Tr::kNotAllowed, Tr::kNoPage}}));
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
    EXPECT_EQ(
        f.storage->movedPages(kHotLevel, gpuLo, lifeCycle, MoveCause::kAlgorithm), static_cast<uint64_t>(lowSlots));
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
    // Pressure on level 0: gpu.lo takes what it has room for, the rest passes on to the host in the same call. The
    // matrix has no entry gpu.hi -> host.lo: those pages fell through a full level of their chain, encoded once.
    f.pressure(kHotLevel);
    uint64_t const intoGpuLo = static_cast<uint64_t>(std::min(lowSlots, 6));
    EXPECT_EQ(moved(kHotLevel, gpuLo, MoveCause::kPressure), intoGpuLo);
    EXPECT_EQ(moved(kHotLevel, hostLo, MoveCause::kFallThrough), 6U - intoGpuLo);
    EXPECT_EQ(moved(kHotLevel, hostLo, MoveCause::kPressure), 0U);
    EXPECT_EQ(f.storage->migrationOpPages(MigrationOp::kEncodeLow), 6U);
    EXPECT_EQ(f.storage->migrationOpPages(MigrationOp::kRawCopy), 0U);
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
    auto whole = f.manager->createKvCache({}, toSpan(first.tokens), f.nextRequestId++);
    EXPECT_FALSE(whole->resume(f.cuStream()));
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

uint64_t movedBy(StorageManager const& storage, CacheLevel src, CacheLevel dst, MoveCause cause)
{
    uint64_t pages = 0;
    for (LifeCycleId lifeCycle{0}; lifeCycle < storage.numLifeCycles(); ++lifeCycle)
    {
        pages += storage.movedPages(src, dst, lifeCycle, cause);
    }
    return pages;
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
    EXPECT_EQ(f.storage->deviceLevelMoves().promotedPages, 0U);
    EXPECT_EQ(movedBy(*f.storage, kHotLevel, gpuLo, MoveCause::kAlgorithm), 0U);
    reader->close();
}

constexpr auto kByPagePressure = TransitionKind::kPagePressure;

//! Cold page with a kept window (gpu.hi, host.hi, host.lo(, disk.hi, disk.lo)): the cells of cold page offloading
//! (the successor of level 0 is host.lo, quantize; every LOW level is decoded back into level 0), and a page that
//! names host.hi goes there as it is. Everything else is the base default.
Cells windowRoutes(std::vector<Lv> const& levels)
{
    Cells routes{{0, indexOf(levels, Lv::kHostLo), kByPressure}, {0, indexOf(levels, Lv::kHostHi), kByPagePressure}};
    for (int level = 1; level < static_cast<int>(levels.size()); ++level)
    {
        if (precisionOf(levels[static_cast<size_t>(level)]) == kLow)
        {
            routes.push_back({level, 0, kOnReturn});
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
    EXPECT_EQ(f.storage->pressureTarget(kHotLevel, lifeCycle), hostLo)
        << "the chain of a layer group is the successor's";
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
    // Level 0 has two free slots. Asked for five, it gives up the three pages at the head of its queue: a closed
    // request lets go of its last block first, so blocks 5, 4, 3. Block 5 names host.hi, the other two do not.
    ASSERT_EQ(f.freeSlots(kHotLevel), 2);
    askFor(f, kHotLevel, 5);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, 0, 0, hostLo.value(), hostLo.value(), hostHi.value()}));
    EXPECT_EQ(moved(kHotLevel, hostHi, MoveCause::kPressure), 1U);
    EXPECT_EQ(moved(kHotLevel, hostLo, MoveCause::kPressure), 2U + 2U);
    EXPECT_EQ(f.codec->encodedPages, 2U + 2U);
    // The rest of level 0.
    f.pressure(kHotLevel);
    EXPECT_EQ(f.levelsOf(sequence),
        (std::vector<int>{
            hostHi.value(), hostHi.value(), hostLo.value(), hostLo.value(), hostLo.value(), hostHi.value()}));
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
    // The mark is still on the pages (the tree's pages now).
    std::vector<int> targets;
    for (int block = 0; block < 6; ++block)
    {
        auto const target = f.page(sequence, block)->pressureTarget();
        targets.push_back(target.has_value() ? target->value() : -1);
    }
    EXPECT_EQ(targets, (std::vector<int>{1, 1, -1, -1, -1, 1}));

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
        (std::vector<int>{
            hostHi.value(), hostHi.value(), hostLo.value(), hostLo.value(), hostLo.value(), hostHi.value()}));
    EXPECT_EQ(moved(kHotLevel, hostHi, MoveCause::kPressure), 6U);
    EXPECT_EQ(f.codec->encodedPages, 2U + 6U);
}

Cells incomingRoutes()
{
    return {{0, 1, kByAlgorithm}};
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

//! A new, resumed request without a prompt: it receives everything.
std::shared_ptr<KvCache> newReceiver(LevelTableFixture& f)
{
    auto request = f.manager->createKvCache({}, {}, f.nextRequestId++);
    EXPECT_TRUE(request->resume(f.cuStream()));
    return request;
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

} // namespace
