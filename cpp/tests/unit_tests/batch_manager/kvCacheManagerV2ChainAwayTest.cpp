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

// Moving a committed chain's full-attention pages away and back: ChainAwayHandle release classification, the sticky
// away mark, landing, abandon and orphan paths, the away-aware probe, and ReturnSlotReserve accounting and events.

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/blockRadixTree.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/chainAway.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/common.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/exceptions.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/page.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storageManager.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;

constexpr int kTokensPerBlock = 4;
constexpr LifeCycleId kFullLc{0};

//! One full-attention layer (4 KiB pages) and, optionally, one sliding-window layer of 8 tokens (8 KiB pages).
KVCacheManagerConfig makeConfig(bool withSwa, size_t gpuQuota = 4UL << 20, size_t hostQuota = 0)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = kTokensPerBlock;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{gpuQuota});
    if (hostQuota > 0)
    {
        config.cacheTiers.emplace_back(HostCacheTierConfig{hostQuota});
    }
    AttentionLayerConfig full;
    full.layerId = 0;
    full.buffers.push_back(BufferConfig{"key", 4096, std::nullopt});
    config.layers.emplace_back(std::move(full));
    if (withSwa)
    {
        AttentionLayerConfig swa;
        swa.layerId = 1;
        swa.slidingWindowSize = 8;
        swa.buffers.push_back(BufferConfig{"key", 8192, std::nullopt});
        config.layers.emplace_back(std::move(swa));
    }
    return config;
}

class KvCacheManagerV2ChainAwayTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        ASSERT_EQ(cudaStreamCreateWithFlags(&mStream, cudaStreamNonBlocking), cudaSuccess);
    }

    void TearDown() override
    {
        EXPECT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        EXPECT_EQ(cudaStreamDestroy(mStream), cudaSuccess);
    }

    CUstream stream() const
    {
        return reinterpret_cast<CUstream>(mStream);
    }

    static std::vector<TokenIdExt> makeTokens(int base, int count)
    {
        std::vector<TokenIdExt> tokens;
        tokens.reserve(count);
        for (int i = 0; i < count; ++i)
        {
            tokens.emplace_back(TokenId{base + i});
        }
        return tokens;
    }

    static std::vector<TokenIdExt> concat(std::vector<TokenIdExt> lhs, std::vector<TokenIdExt> const& rhs)
    {
        lhs.insert(lhs.end(), rhs.begin(), rhs.end());
        return lhs;
    }

    std::shared_ptr<KvCache> commitOpen(KvCacheManager& manager, std::vector<TokenIdExt> const& tokens) const
    {
        auto cache = manager.createKvCache({}, toSpan(tokens));
        EXPECT_TRUE(cache->resume(stream()));
        int const size = static_cast<int>(tokens.size());
        int const reused = cache->numCommittedTokens();
        EXPECT_TRUE(cache->resize(size));
        if (reused < size)
        {
            cache->commit(TokenSpan{tokens.data() + reused, size - reused});
        }
        cache->stopCommitting();
        return cache;
    }

    static SlotCount freeGpuSlots(KvCacheManager& manager, LifeCycleId lc = kFullLc)
    {
        auto const apiLock = manager.lockExclusive();
        auto& storage = manager.storage();
        return storage.getStatistics(kHotLevel, storage.getPoolGroupIndex(kHotLevel, lc)).free;
    }

    static int probe(KvCacheManager& manager, std::vector<TokenIdExt> const& tokens)
    {
        return manager.probeReuse({}, toSpan(tokens), /*knownNoDigest=*/true);
    }

    static BlockRadixTree::AwayMatch probeAway(KvCacheManager& manager, std::vector<TokenIdExt> const& tokens)
    {
        return manager.probeAway({}, toSpan(tokens), /*knownNoDigest=*/true);
    }

    static std::vector<int> iota(int beg, int end)
    {
        std::vector<int> v;
        for (int i = beg; i < end; ++i)
        {
            v.push_back(i);
        }
        return v;
    }

    cudaStream_t mStream{};
};

// A lone chain releases every FA page into the reserve; the probe reads the away chain as a miss and
// its virtual depth as the whole chain; landing from the reserve restores the full match.
TEST_F(KvCacheManagerV2ChainAwayTest, LoneChainAwayProbeLand)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(/*withSwa=*/false));
    auto const tokens = makeTokens(0, 6 * kTokensPerBlock);
    auto reserve = manager->createReturnSlotReserve(64);
    ASSERT_TRUE(reserve != nullptr);
    auto cache = commitOpen(*manager, tokens);
    auto handle = cache->planCommittedChainAway(7);
    ASSERT_TRUE(handle != nullptr);
    EXPECT_EQ(handle->numBlocks(), 6);
    cache->close();
    int const fullDepth = probe(*manager, tokens);
    EXPECT_GT(fullDepth, 0);

    SlotCount const freeBefore = freeGpuSlots(*manager);
    auto const r = handle->away(0, -1, reserve.get(), true);
    EXPECT_EQ(r.planBlocks, 6);
    EXPECT_EQ(r.firstAwayOrdinal, 0);
    EXPECT_EQ(r.awayBlocks, 6);
    EXPECT_EQ(r.slotsToReserve, 6);
    EXPECT_EQ(handle->state(), ChainAwayHandle::State::kAway);
    // Slots moved into the reserve, not the pool.
    EXPECT_EQ(freeGpuSlots(*manager), freeBefore);
    EXPECT_EQ(reserve->stats().owned, 6);
    EXPECT_EQ(reserve->deficit(), 58);
    EXPECT_EQ(handle->awayOrdinals(), iota(0, 6));

    EXPECT_EQ(probe(*manager, tokens), 0);
    auto const ap = probeAway(*manager, tokens);
    EXPECT_EQ(ap.realTokens, 0);
    EXPECT_EQ(ap.virtualTokens, fullDepth);
    EXPECT_EQ(ap.firstAwayOrdinal, 0);
    EXPECT_EQ(ap.awayTag, 7U);

    auto dest = reserve->take(iota(0, 6), /*requireReady=*/false, /*preferRuns=*/true);
    ASSERT_TRUE(dest != nullptr);
    EXPECT_EQ(dest->numSlots(), 6);
    EXPECT_TRUE(dest->fromReserve());
    EXPECT_EQ(reserve->stats().granted, 6);
    auto const landed = handle->land(*dest, reinterpret_cast<CudaStream>(mStream), kTokensPerBlock, reserve.get());
    EXPECT_EQ(landed.landed, 6);
    EXPECT_EQ(landed.stillAway, 0);
    EXPECT_EQ(dest->numSlots(), 0);
    EXPECT_EQ(handle->state(), ChainAwayHandle::State::kLanded);
    EXPECT_EQ(probe(*manager, tokens), fullDepth);
    auto const st = reserve->stats();
    EXPECT_EQ(st.owned, 0);
    EXPECT_EQ(st.granted, 0);
    EXPECT_EQ(st.landed, 6U);

    // Landed pages are ordinary droppable committed pages scheduled for eviction.
    {
        auto const apiLock = manager->lockExclusive();
        auto const match = manager->matchReuse({}, toSpan(tokens), true);
        for (Block* block : match.blocks)
        {
            auto* page = block->getPage(kFullLc);
            ASSERT_TRUE(page != nullptr);
            EXPECT_TRUE(page->scheduledForEviction());
            EXPECT_EQ(page->status(), PageStatus::DROPPABLE);
            EXPECT_FALSE(block->isAway());
        }
    }
    EXPECT_GT(reserve->refill(), 0);
    reserve.reset();
}

// Outstanding SWA stale-endpoint drop plans do not block the release; the plans keep their pages.
TEST_F(KvCacheManagerV2ChainAwayTest, PlannedSwaDropsDoNotBlockRelease)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(/*withSwa=*/true));
    auto const tokens = makeTokens(0, 6 * kTokensPerBlock);
    auto cache = commitOpen(*manager, tokens);
    auto dropPlan = cache->planCommittedBlockDrop();
    ASSERT_TRUE(dropPlan != nullptr);
    auto handle = cache->planCommittedChainAway(11);
    ASSERT_TRUE(handle != nullptr);
    cache->close();

    auto const r = handle->away(0, -1, nullptr, true);
    EXPECT_EQ(r.firstAwayOrdinal, 0);
    EXPECT_EQ(r.awayBlocks, 6);
    EXPECT_EQ(r.keptMissingBlocks, 0);
    {
        // The SWA window pages are untouched and still carry their plan.
        auto const apiLock = manager->lockExclusive();
        auto const raw = manager->radixTree().matchAway({}, toSpan(tokens), true);
        EXPECT_EQ(raw.firstAwayOrdinal, 0);
    }
    // Applying the stale-endpoint drop removes the SWA pages; the sticky mark keeps the away nodes.
    dropPlan->drop();
    auto const ap = probeAway(*manager, tokens);
    EXPECT_EQ(ap.firstAwayOrdinal, 0);
    EXPECT_EQ(handle->awayOrdinals(), iota(0, 6));
    // Abandon clears the marks and prunes the now-empty chain.
    EXPECT_EQ(handle->abandon(), 6);
    EXPECT_EQ(probeAway(*manager, tokens).firstAwayOrdinal, -1);
}

// A full child outside the chain keeps its parent and everything above it.
TEST_F(KvCacheManagerV2ChainAwayTest, SharedPrefixIsKept)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(false));
    auto const prefix = makeTokens(0, 2 * kTokensPerBlock);
    auto const chain = concat(prefix, makeTokens(100, 3 * kTokensPerBlock));
    auto const sibling = concat(prefix, makeTokens(500, 2 * kTokensPerBlock));
    auto cache = commitOpen(*manager, chain);
    auto handle = cache->planCommittedChainAway(3);
    cache->close();
    commitOpen(*manager, sibling)->close();

    auto const r = handle->away(0, -1, nullptr, true);
    EXPECT_EQ(r.firstAwayOrdinal, 2);
    EXPECT_EQ(r.awayBlocks, 3);
    EXPECT_EQ(r.keptSharedBlocks, 1);
    // The sibling still matches past the shared prefix.
    EXPECT_GT(probe(*manager, sibling), 2 * kTokensPerBlock);
    EXPECT_EQ(probeAway(*manager, chain).firstAwayOrdinal, 2);
    EXPECT_EQ(probeAway(*manager, chain).realTokens, 2 * kTokensPerBlock);
}

// A live cache holding the first blocks keeps them.
TEST_F(KvCacheManagerV2ChainAwayTest, HeldBlocksAreKept)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(false));
    auto const prefix = makeTokens(0, 2 * kTokensPerBlock);
    auto const chain = concat(prefix, makeTokens(100, 3 * kTokensPerBlock));
    auto cache = commitOpen(*manager, chain);
    auto handle = cache->planCommittedChainAway(5);
    cache->close();
    auto reader = manager->createKvCache({}, toSpan(prefix));
    ASSERT_TRUE(reader->resume(stream()));
    ASSERT_GT(reader->numCommittedTokens(), 0);

    auto const r = handle->away(0, -1, nullptr, true);
    EXPECT_GE(r.firstAwayOrdinal, 1);
    EXPECT_EQ(r.keptHeldBlocks, 1);
    reader->close();
    EXPECT_GT(handle->abandon(), 0);
}

// A non-full leaf sibling is not a sharer when relaxed, and is one otherwise.
TEST_F(KvCacheManagerV2ChainAwayTest, PartialLeafSibling)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(false));
    auto const chain = makeTokens(0, 4 * kTokensPerBlock);
    auto const stale = concat(makeTokens(0, 2 * kTokensPerBlock), makeTokens(900, 2));
    commitOpen(*manager, stale)->close();
    if (probe(*manager, stale) <= 2 * kTokensPerBlock)
    {
        GTEST_SKIP() << "partial blocks are not committed in this configuration";
    }
    for (bool relax : {false, true})
    {
        auto cache = commitOpen(*manager, chain);
        auto handle = cache->planCommittedChainAway(relax ? 2 : 1);
        cache->close();
        auto const r = handle->away(0, -1, nullptr, relax);
        if (relax)
        {
            EXPECT_EQ(r.firstAwayOrdinal, 0);
            EXPECT_EQ(r.ignoredPartialLeafSiblings, 1);
        }
        else
        {
            EXPECT_EQ(r.firstAwayOrdinal, 2);
            EXPECT_EQ(r.keptSharedBlocks, 1);
        }
        handle.reset(); // a destroyed away handle clears its marks
    }
}

// An ancestor dropped while away removes the subtree; land reports the orphans and gives the slots back.
TEST_F(KvCacheManagerV2ChainAwayTest, OrphanLand)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(false));
    auto const chain = makeTokens(0, 4 * kTokensPerBlock);
    auto const sibling = concat(makeTokens(0, kTokensPerBlock), makeTokens(300, kTokensPerBlock));
    auto reserve = manager->createReturnSlotReserve(16);
    auto cache = commitOpen(*manager, chain);
    auto handle = cache->planCommittedChainAway(9);
    cache->close();
    commitOpen(*manager, sibling)->close();
    auto const r = handle->away(0, -1, reserve.get(), true);
    EXPECT_EQ(r.firstAwayOrdinal, 1);
    {
        // Evict every droppable GPU page: block 0's FA page goes, and its subtree with it.
        auto const apiLock = manager->lockExclusive();
        auto& storage = manager->storage();
        TypedVec<PoolGroupIndex, SlotCount> numPages(storage.numPoolGroups(kHotLevel), 0);
        numPages[storage.getPoolGroupIndex(kHotLevel, kFullLc)]
            = storage.getStatistics(kHotLevel, storage.getPoolGroupIndex(kHotLevel, kFullLc)).evictable;
        storage.forceEvict(kHotLevel, numPages);
    }
    EXPECT_TRUE(handle->awayOrdinals().empty());
    auto dest = reserve->take(iota(1, 4), false, false);
    ASSERT_TRUE(dest != nullptr);
    auto const landed = handle->land(*dest, std::nullopt, -1, reserve.get());
    EXPECT_EQ(landed.landed, 0);
    EXPECT_EQ(landed.skippedOrphan, 3);
    EXPECT_EQ(landed.slotsBack, 3);
    EXPECT_EQ(reserve->stats().granted, 0);
    EXPECT_EQ(reserve->stats().free, 3);
}

// A sibling commit of the same tokens fills an away block; land skips it and gives the slot back.
TEST_F(KvCacheManagerV2ChainAwayTest, SiblingCommitFillsAwayBlock)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(false));
    auto const chain = makeTokens(0, 3 * kTokensPerBlock);
    auto reserve = manager->createReturnSlotReserve(16);
    auto cache = commitOpen(*manager, chain);
    auto handle = cache->planCommittedChainAway(4);
    cache->close();
    ASSERT_EQ(handle->away(0, -1, reserve.get(), true).awayBlocks, 3);
    // Re-prefill of the same chain while it is away re-commits every block.
    commitOpen(*manager, chain)->close();
    EXPECT_TRUE(handle->awayOrdinals().empty());
    auto dest = reserve->take(iota(0, 3), false, false);
    ASSERT_TRUE(dest != nullptr);
    auto const landed = handle->land(*dest, std::nullopt, -1, reserve.get());
    EXPECT_EQ(landed.landed, 0);
    EXPECT_EQ(landed.skippedNotAway, 3);
    EXPECT_EQ(handle->state(), ChainAwayHandle::State::kLanded);
}

// A follower releases only from the leader's ordinal on, capped at end_ordinal.
TEST_F(KvCacheManagerV2ChainAwayTest, MinAndEndOrdinal)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(false));
    auto const chain = makeTokens(0, 6 * kTokensPerBlock);
    auto cache = commitOpen(*manager, chain);
    auto handle = cache->planCommittedChainAway(6);
    cache->close();
    auto const r = handle->away(2, 5, nullptr, true);
    EXPECT_EQ(r.firstAwayOrdinal, 2);
    EXPECT_EQ(r.awayBlocks, 3);
    EXPECT_EQ(handle->awayOrdinals(), iota(2, 5));
    EXPECT_EQ(probe(*manager, chain), 2 * kTokensPerBlock);
}

// Host-level landing through prepareReturn; a later cache onboards it.
TEST_F(KvCacheManagerV2ChainAwayTest, HostLanding)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(false, 4UL << 20, 4UL << 20));
    auto const chain = makeTokens(0, 3 * kTokensPerBlock);
    auto cache = commitOpen(*manager, chain);
    auto handle = cache->planCommittedChainAway(8);
    cache->close();
    ASSERT_EQ(handle->away(0, -1, nullptr, true).awayBlocks, 3);
    auto dest = handle->prepareReturn(CacheLevel{1}, iota(0, 3));
    ASSERT_TRUE(dest != nullptr);
    EXPECT_FALSE(dest->fromReserve());
    EXPECT_EQ(dest->slotAddresses(PoolIndex{0}).size(), 3U);
    auto const landed = handle->land(*dest, std::nullopt, kTokensPerBlock, nullptr);
    EXPECT_EQ(landed.landed, 3);
    int const depth = probe(*manager, chain);
    EXPECT_GT(depth, 0);
    auto reader = manager->createKvCache({}, toSpan(chain));
    EXPECT_TRUE(reader->resume(stream()));
    EXPECT_EQ(reader->numCommittedTokens(), depth);
    reader->close();
}

// A slot fed while its page's ready event is pending carries the event: requireReady refuses it,
// requireReady=false returns it with the event. Also giveBack / quarantine / surplus release accounting.
TEST_F(KvCacheManagerV2ChainAwayTest, ReserveEventsAndAccounting)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(false));
    auto const chain = makeTokens(0, 2 * kTokensPerBlock);
    auto reserve = manager->createReturnSlotReserve(8);
    auto cache = commitOpen(*manager, chain);
    auto handle = cache->planCommittedChainAway(12);
    cache->close();

    // Hold the stream with a host-blocked callback, then stamp a pending event on the chain's pages.
    std::atomic<bool> go{false};
    ASSERT_EQ(cudaLaunchHostFunc(
                  mStream,
                  [](void* p)
                  {
                      auto* flag = static_cast<std::atomic<bool>*>(p);
                      while (!flag->load())
                      {
                          std::this_thread::sleep_for(std::chrono::milliseconds(1));
                      }
                  },
                  &go),
        cudaSuccess);
    {
        auto const apiLock = manager->lockExclusive();
        auto const match = manager->matchReuse({}, toSpan(chain), true);
        for (Block* block : match.blocks)
        {
            block->getPage(kFullLc)->readyEvent = CachedCudaEvent(reinterpret_cast<CudaStream>(mStream));
        }
    }
    ASSERT_EQ(handle->away(0, -1, reserve.get(), true).slotsToReserve, 2);
    EXPECT_EQ(reserve->stats().freeReady, 0);
    EXPECT_TRUE(reserve->take(iota(0, 2), /*requireReady=*/true, false) == nullptr);
    auto dest = reserve->take(iota(0, 2), /*requireReady=*/false, false);
    ASSERT_TRUE(dest != nullptr);
    EXPECT_FALSE(dest->pagesReady());
    EXPECT_EQ(dest->numPendingEvents(), 2);
    go.store(true);
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    EXPECT_TRUE(dest->pagesReady());

    reserve->giveBack(*dest);
    EXPECT_EQ(reserve->stats().free, 2);
    EXPECT_EQ(reserve->stats().granted, 0);
    auto q = reserve->take(iota(0, 1), true, false);
    ASSERT_TRUE(q != nullptr);
    reserve->quarantine(*q);
    auto st = reserve->stats();
    EXPECT_EQ(st.quarantined, 1);
    EXPECT_EQ(st.owned, 1);
    EXPECT_EQ(reserve->deficit(), 7);
    EXPECT_EQ(reserve->refill(), 7);
    reserve->setTarget(2);
    EXPECT_EQ(reserve->refill(), -6);
    EXPECT_EQ(reserve->stats().owned, 2);
    handle->abandon();
    // Destroying the reserve returns every slot, quarantined ones included.
    SlotCount const before = freeGpuSlots(*manager);
    reserve.reset();
    EXPECT_EQ(freeGpuSlots(*manager), before + 3);
}

// An unconsumed destination quarantines its slots; a destroyed away handle clears its marks.
TEST_F(KvCacheManagerV2ChainAwayTest, DestructorPaths)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(false));
    auto const chain = makeTokens(0, 3 * kTokensPerBlock);
    auto reserve = manager->createReturnSlotReserve(8);
    auto cache = commitOpen(*manager, chain);
    auto handle = cache->planCommittedChainAway(13);
    cache->close();
    ASSERT_EQ(handle->away(0, -1, reserve.get(), true).awayBlocks, 3);
    {
        auto dest = reserve->take(iota(0, 3), false, false);
        ASSERT_TRUE(dest != nullptr);
    }
    auto const st = reserve->stats();
    EXPECT_EQ(st.quarantined, 3);
    EXPECT_EQ(st.droppedUnconsumed, 3U);
    EXPECT_EQ(st.owned, 0);
    handle.reset();
    EXPECT_EQ(probeAway(*manager, chain).firstAwayOrdinal, -1);
}

// Many cycles of plan / away / take / land or abandon leave the pool and the reserve balanced.
TEST_F(KvCacheManagerV2ChainAwayTest, CyclesBalance)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(true, 16UL << 20));
    auto reserve = manager->createReturnSlotReserve(32);
    reserve->refill();
    SlotCount const baseline = freeGpuSlots(*manager);
    for (int i = 0; i < 200; ++i)
    {
        auto const chain = makeTokens(10000 * (i % 16), (2 + i % 5) * kTokensPerBlock + (i % 3));
        auto cache = commitOpen(*manager, chain);
        auto handle = cache->planCommittedChainAway(static_cast<uint64_t>(i + 1));
        cache->close();
        if (handle == nullptr)
        {
            continue;
        }
        handle->away(0, -1, reserve.get(), true);
        auto const ords = handle->awayOrdinals();
        if (ords.empty())
        {
            continue;
        }
        auto dest = reserve->take(ords, false, i % 2 == 0);
        if (dest == nullptr || i % 7 == 0)
        {
            if (dest != nullptr)
            {
                reserve->giveBack(*dest);
            }
            handle->abandon();
        }
        else
        {
            handle->land(*dest, std::nullopt, -1, reserve.get());
        }
        reserve->refill();
        auto const st = reserve->stats();
        EXPECT_EQ(st.granted, 0);
        EXPECT_EQ(st.owned, st.target);
    }
    // With every committed page dropped, the pool is back where it started (the reserve still holds its target).
    manager->clearReusableBlocks();
    EXPECT_EQ(freeGpuSlots(*manager), baseline);
    reserve.reset();
}

// touch() moves a planned chain's FA pages to the most-recently-used end, so the eviction that would have
// taken that chain first takes the other one; without the touch it takes the older chain.
TEST_F(KvCacheManagerV2ChainAwayTest, TouchMovesChainToMostRecentlyUsed)
{
    auto const older = makeTokens(0, 2 * kTokensPerBlock);
    auto const newer = makeTokens(5000, 2 * kTokensPerBlock);
    for (bool const touched : {false, true})
    {
        auto manager = std::make_shared<KvCacheManager>(makeConfig(false));
        auto cache = commitOpen(*manager, older);
        auto handle = cache->planCommittedChainAway(17);
        ASSERT_TRUE(handle != nullptr);
        cache->close();
        commitOpen(*manager, newer)->close();
        int const olderDepth = probe(*manager, older);
        int const newerDepth = probe(*manager, newer);
        ASSERT_GT(olderDepth, 0);
        ASSERT_GT(newerDepth, 0);
        if (touched)
        {
            auto const t = handle->touch(0, -1);
            EXPECT_EQ(t.planBlocks, 2);
            EXPECT_EQ(t.touchedPages, 2);
            EXPECT_EQ(t.refreshedPages, 0); // no windowed layer
            EXPECT_EQ(handle->state(), ChainAwayHandle::State::kPlanned);
        }
        {
            auto const apiLock = manager->lockExclusive();
            auto& storage = manager->storage();
            TypedVec<PoolGroupIndex, SlotCount> numPages(storage.numPoolGroups(kHotLevel), 0);
            numPages[storage.getPoolGroupIndex(kHotLevel, kFullLc)] = 2;
            storage.forceEvict(kHotLevel, numPages);
        }
        EXPECT_EQ(probe(*manager, older), touched ? olderDepth : 0);
        EXPECT_EQ(probe(*manager, newer), touched ? 0 : newerDepth);
    }
}

// touch() honours [fromOrdinal, endOrdinal), moves windowed pages, leaves a planned handle releasable, skips the
// FA pages that are away, and is a no-op on a handle that references nothing.
TEST_F(KvCacheManagerV2ChainAwayTest, TouchRangeWindowsAndStates)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(/*withSwa=*/true));
    auto const chain = makeTokens(0, 6 * kTokensPerBlock);
    auto cache = commitOpen(*manager, chain);
    auto handle = cache->planCommittedChainAway(18);
    ASSERT_TRUE(handle != nullptr);
    cache->close();

    auto const ranged = handle->touch(2, 4);
    EXPECT_EQ(ranged.planBlocks, 6);
    EXPECT_EQ(ranged.touchedPages, 2);
    EXPECT_GT(ranged.refreshedPages, 0);
    EXPECT_EQ(handle->touch(5, -1).touchedPages, 1);
    EXPECT_EQ(handle->touch(7, -1).touchedPages, 0);
    EXPECT_EQ(handle->state(), ChainAwayHandle::State::kPlanned);
    EXPECT_GT(probe(*manager, chain), 0);

    // Still releasable after a touch: every FA page is still scheduled for eviction.
    auto const r = handle->away(3, -1, nullptr, true);
    EXPECT_EQ(r.firstAwayOrdinal, 3);
    EXPECT_EQ(r.awayBlocks, 3);
    auto const away = handle->touch(0, -1);
    EXPECT_EQ(away.touchedPages, 3); // ordinals 0-2 only: 3-5 have no FA page while away
    EXPECT_EQ(handle->awayOrdinals(), iota(3, 6));
    EXPECT_EQ(handle->abandon(), 3);

    auto cache2 = commitOpen(*manager, makeTokens(9000, 2 * kTokensPerBlock));
    auto released = cache2->planCommittedChainAway(19);
    ASSERT_TRUE(released != nullptr);
    cache2->close();
    released->release();
    auto const none = released->touch(0, -1);
    EXPECT_EQ(none.planBlocks, 0);
    EXPECT_EQ(none.touchedPages, 0);
    EXPECT_EQ(none.refreshedPages, 0);
}

// Four 4,320-block chains go away through one reserve, one first and three back to back, then each takes its own
// destination and lands, again one first and three back to back. Every prompt still probes a cached prefix after.
TEST_F(KvCacheManagerV2ChainAwayTest, AwayAndLandFourLargeChains)
{
    constexpr int kBlocks = 4320;
    auto manager = std::make_shared<KvCacheManager>(makeConfig(true, 512UL << 20));
    auto reserve = manager->createReturnSlotReserve(4 * kBlocks);
    std::vector<std::unique_ptr<ChainAwayHandle>> handles;
    std::vector<std::vector<TokenIdExt>> chains;
    for (int c = 0; c < 4; ++c)
    {
        chains.push_back(makeTokens(1000000 * c, kBlocks * kTokensPerBlock));
        auto cache = commitOpen(*manager, chains.back());
        handles.push_back(cache->planCommittedChainAway(static_cast<uint64_t>(c + 1)));
        cache->close();
    }
    handles[0]->away(0, -1, reserve.get(), true);
    for (int c = 1; c < 4; ++c)
    {
        handles[c]->away(0, -1, reserve.get(), true);
    }
    std::vector<std::unique_ptr<ReturnDestination>> dests;
    for (int c = 0; c < 4; ++c)
    {
        dests.push_back(reserve->take(iota(0, kBlocks), false, true));
        ASSERT_TRUE(dests.back() != nullptr);
    }
    handles[0]->land(*dests[0], reinterpret_cast<CudaStream>(mStream), -1, reserve.get());
    for (int c = 1; c < 4; ++c)
    {
        handles[c]->land(*dests[c], reinterpret_cast<CudaStream>(mStream), -1, reserve.get());
    }
    for (auto const& chain : chains)
    {
        EXPECT_GT(probe(*manager, chain), 0);
    }
}

// A sibling (tag 18) released a shared prefix while it held it alone; a second request (tag 22) recomputes the
// prefix, and its commit fills the marked prefix blocks through the rebase path. The fill clears the sibling's mark:
// the probe of either prompt names the first block that really awaits a return, and the sibling's land skips the
// refilled blocks, gives their slots back and reaches kLanded. Pages and reserve slots balance at the end.
TEST_F(KvCacheManagerV2ChainAwayTest, RebaseRefillClearsSiblingAwayMark)
{
    for (bool const withSwa : {false, true})
    {
        for (bool const landAll : {false, true})
        {
            SCOPED_TRACE(testing::Message() << "withSwa=" << withSwa << " landAll=" << landAll);
            auto manager = std::make_shared<KvCacheManager>(makeConfig(withSwa));
            SlotCount const baseline = freeGpuSlots(*manager);
            auto const prefix = makeTokens(0, 2 * kTokensPerBlock);
            auto const chainA = concat(prefix, makeTokens(100, 2 * kTokensPerBlock));
            auto const chainB = concat(prefix, makeTokens(500, 2 * kTokensPerBlock));
            auto reserve = manager->createReturnSlotReserve(16);
            ASSERT_TRUE(reserve != nullptr);

            auto cacheA = commitOpen(*manager, chainA);
            auto handleA = cacheA->planCommittedChainAway(18);
            ASSERT_TRUE(handleA != nullptr);
            cacheA->close();
            int const fullDepth = probe(*manager, chainA);
            auto const awayA = handleA->away(0, -1, reserve.get(), true);
            ASSERT_EQ(awayA.firstAwayOrdinal, 0);
            ASSERT_EQ(awayA.awayBlocks, 4);
            ASSERT_EQ(probe(*manager, chainB), 0);

            // B misses the prefix and commits it again: blocks 0 and 1 take the rebase path.
            auto cacheB = commitOpen(*manager, chainB);
            EXPECT_EQ(cacheB->numCommittedTokens(), 4 * kTokensPerBlock);
            auto handleB = cacheB->planCommittedChainAway(22);
            ASSERT_TRUE(handleB != nullptr);
            cacheB->close();
            {
                auto const apiLock = manager->lockExclusive();
                auto const match = manager->matchReuse({}, toSpan(prefix), true);
                ASSERT_EQ(match.blocks.size(), BlockOrdinal{2});
                for (Block* block : match.blocks)
                {
                    EXPECT_FALSE(block->isAway());
                    EXPECT_FALSE(block->awaitsReturn());
                    EXPECT_TRUE(block->getPage(kFullLc) != nullptr);
                }
            }
            auto const probeA = probeAway(*manager, chainA);
            EXPECT_EQ(probeA.firstAwayOrdinal, 2);
            EXPECT_EQ(probeA.awayTag, 18U);
            EXPECT_EQ(probeA.realTokens, 2 * kTokensPerBlock);
            EXPECT_EQ(probeA.virtualTokens, fullDepth);
            EXPECT_EQ(handleA->awayOrdinals(), iota(2, 4));

            // B's own suffix goes away under its tag; the shared prefix is kept.
            auto const awayB = handleB->away(0, -1, reserve.get(), true);
            EXPECT_EQ(awayB.firstAwayOrdinal, 2);
            EXPECT_EQ(awayB.awayBlocks, 2);
            EXPECT_EQ(awayB.keptSharedBlocks, 1);
            auto const probeB = probeAway(*manager, chainB);
            EXPECT_EQ(probeB.firstAwayOrdinal, 2);
            EXPECT_EQ(probeB.awayTag, 22U);
            EXPECT_EQ(probeB.realTokens, 2 * kTokensPerBlock);
            EXPECT_EQ(probeB.virtualTokens, 4 * kTokensPerBlock);

            // A's return: either every ordinal it released (the refilled ones are skipped) or only the due ones.
            auto const ordinals = landAll ? iota(0, 4) : handleA->awayOrdinals();
            auto dest = reserve->take(ordinals, false, false);
            ASSERT_TRUE(dest != nullptr);
            auto const landed = handleA->land(*dest, std::nullopt, kTokensPerBlock, reserve.get());
            EXPECT_EQ(landed.landed, 2);
            EXPECT_EQ(landed.skippedNotAway, landAll ? 2 : 0);
            EXPECT_EQ(landed.slotsBack, landAll ? 2 : 0);
            EXPECT_EQ(landed.stillAway, 0);
            EXPECT_EQ(handleA->state(), ChainAwayHandle::State::kLanded);
            EXPECT_EQ(probe(*manager, chainA), fullDepth);
            EXPECT_EQ(probeAway(*manager, chainA).firstAwayOrdinal, -1);
            auto const st = reserve->stats();
            EXPECT_EQ(st.granted, 0);
            EXPECT_EQ(st.owned, st.free);
            EXPECT_EQ(st.landed, 2U);
            EXPECT_EQ(st.givenBack, landAll ? 2U : 0U);

            EXPECT_EQ(handleB->abandon(), 2);
            handleA.reset();
            handleB.reset();
            cacheA.reset();
            cacheB.reset();
            reserve.reset();
            manager->clearReusableBlocks();
            EXPECT_EQ(freeGpuSlots(*manager), baseline);
        }
    }
}

// A partial snapshot of a shorter prompt lands on a longer away block (the covered-sibling path of
// _snapshotPartialBlockToTree, taken by a commit that is not the end under commitMinSnapshot). The short page does
// not cover the block, so the block still awaits the return; the land supersedes the short page with the full one.
TEST_F(KvCacheManagerV2ChainAwayTest, PartialSnapshotOnAwayBlockIsSuperseded)
{
    auto config = makeConfig(false);
    config.commitMinSnapshot = true;
    auto manager = std::make_shared<KvCacheManager>(config);
    SlotCount const baseline = freeGpuSlots(*manager);
    auto const chain = makeTokens(0, 3 * kTokensPerBlock);
    std::vector<TokenIdExt> const shorter(chain.begin(), chain.begin() + kTokensPerBlock + 2);
    auto reserve = manager->createReturnSlotReserve(16);
    auto cache = commitOpen(*manager, chain);
    auto handle = cache->planCommittedChainAway(30);
    cache->close();
    int const fullDepth = probe(*manager, chain);
    ASSERT_EQ(handle->away(0, -1, reserve.get(), true).awayBlocks, 3);

    // Block 0 is refilled through the rebase path, block 1 gets a 2-token page from the partial snapshot.
    {
        auto reader = manager->createKvCache({}, toSpan(shorter));
        ASSERT_TRUE(reader->resume(stream()));
        ASSERT_EQ(reader->numCommittedTokens(), 0);
        ASSERT_TRUE(reader->resize(static_cast<int>(shorter.size())));
        reader->commit(toSpan(shorter), /*isEnd=*/false);
        reader->stopCommitting();
        reader->close();
    }
    auto const ap = probeAway(*manager, chain);
    EXPECT_EQ(ap.firstAwayOrdinal, 1);
    EXPECT_EQ(ap.awayTag, 30U);
    EXPECT_EQ(ap.realTokens, kTokensPerBlock + 2);
    EXPECT_EQ(ap.virtualTokens, fullDepth);
    EXPECT_EQ(handle->awayOrdinals(), iota(1, 3));

    auto dest = reserve->take(iota(0, 3), false, false);
    ASSERT_TRUE(dest != nullptr);
    auto const landed = handle->land(*dest, std::nullopt, kTokensPerBlock, reserve.get());
    EXPECT_EQ(landed.landed, 2);
    EXPECT_EQ(landed.skippedNotAway, 1);
    EXPECT_EQ(landed.slotsBack, 1);
    EXPECT_EQ(landed.stillAway, 0);
    EXPECT_EQ(handle->state(), ChainAwayHandle::State::kLanded);
    EXPECT_EQ(probe(*manager, chain), fullDepth);
    EXPECT_EQ(reserve->stats().granted, 0);

    handle.reset();
    reserve.reset();
    manager->clearReusableBlocks();
    EXPECT_EQ(freeGpuSlots(*manager), baseline);
}

// The re-attach adoption path (Block::adoptPagesFrom, taken when an orphan block meets an equal one in the
// tree) fills an away block's FA slot: the mark is cleared and the handle no longer counts the block, while the
// other block of the chain still awaits its return.
TEST_F(KvCacheManagerV2ChainAwayTest, AdoptionRefillClearsAwayMark)
{
    auto manager = std::make_shared<KvCacheManager>(makeConfig(/*withSwa=*/true));
    SlotCount const baseline = freeGpuSlots(*manager);
    auto const chain = makeTokens(0, 2 * kTokensPerBlock);
    auto cache = commitOpen(*manager, chain);
    auto handle = cache->planCommittedChainAway(40);
    cache->close();
    std::vector<SharedPtr<Block>> blocks;
    {
        auto const apiLock = manager->lockExclusive();
        for (Block* block : manager->matchReuse({}, toSpan(chain), true).blocks)
        {
            blocks.push_back(block->sharedFromThis());
        }
    }
    ASSERT_EQ(blocks.size(), 2U);
    ASSERT_EQ(handle->away(0, -1, nullptr, true).awayBlocks, 2);
    {
        auto const apiLock = manager->lockExclusive();
        Block& target = *blocks[0];
        ASSERT_TRUE(target.awaitsReturn());
        EXPECT_EQ(target.awayLifeCycle, kFullLc);
        auto& storage = manager->storage();
        auto slots = storage.newSlotsForPoolGroup(kHotLevel, storage.getPoolGroupIndex(kHotLevel, kFullLc), 1);
        ASSERT_EQ(slots.size(), 1U);
        // A detached copy of the block carrying a full FA page, as an orphan held by another request would.
        auto donor = makeShared<Block>(target.key, target.tokens, target.prev);
        auto page = makeShared<CommittedPage>(
            &storage, donor, kFullLc, kHotLevel, static_cast<int>(target.tokens.size()), kPriorityDefault);
        page->setSlot(slots[0]);
        donor->replacePage(kFullLc, page.get());
        storage.scheduleForEviction(*page);
        target.adoptPagesFrom(*donor);
        EXPECT_TRUE(target.holdsPage(*page));
        EXPECT_FALSE(target.isAway());
        EXPECT_FALSE(target.awaitsReturn());
        EXPECT_TRUE(blocks[1]->awaitsReturn());
    }
    EXPECT_EQ(handle->awayOrdinals(), iota(1, 2));
    auto const ap = probeAway(*manager, chain);
    EXPECT_EQ(ap.firstAwayOrdinal, 1);
    EXPECT_EQ(ap.awayTag, 40U);
    EXPECT_EQ(ap.realTokens, kTokensPerBlock);

    auto dest = handle->prepareReturn(kHotLevel, iota(0, 2));
    ASSERT_TRUE(dest != nullptr);
    auto const landed = handle->land(*dest, std::nullopt, kTokensPerBlock, nullptr);
    EXPECT_EQ(landed.landed, 1);
    EXPECT_EQ(landed.skippedNotAway, 1);
    EXPECT_EQ(landed.slotsBack, 1);
    EXPECT_EQ(handle->state(), ChainAwayHandle::State::kLanded);
    EXPECT_EQ(probe(*manager, chain), 2 * kTokensPerBlock);

    handle.reset();
    blocks.clear();
    manager->clearReusableBlocks();
    EXPECT_EQ(freeGpuSlots(*manager), baseline);
}

// A manager that no std::shared_ptr owns cannot hand out shared_from_this(); the reserve refuses it with a
// LogicError instead of std::bad_weak_ptr.
TEST_F(KvCacheManagerV2ChainAwayTest, ReserveOnUnownedManagerThrows)
{
    auto manager = std::make_unique<KvCacheManager>(makeConfig(false));
    EXPECT_THROW(manager->createReturnSlotReserve(8), LogicError);
    auto owned = std::make_shared<KvCacheManager>(makeConfig(false));
    EXPECT_TRUE(owned->createReturnSlotReserve(8) != nullptr);
}

} // namespace
