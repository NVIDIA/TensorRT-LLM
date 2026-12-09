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
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/batch.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/batchedPageCopy.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/compactEventSink.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/pageLease.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/core.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <future>
#include <memory>
#include <thread>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;

class KvCacheManagerV2ExtensionsTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
        ASSERT_EQ(cuStreamCreate(&mStream, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);
    }

    void TearDown() override
    {
        if (mStream != nullptr)
        {
            cuStreamSynchronize(mStream);
            cuStreamDestroy(mStream);
            mStream = nullptr;
        }
    }

    static std::vector<TokenIdExt> makeTokens(int start, int count)
    {
        std::vector<TokenIdExt> out;
        out.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i)
        {
            out.emplace_back(TokenId{start + i});
        }
        return out;
    }

    static BlockKey firstBlockKey(int tokensPerBlock, ReuseScope const& scope, std::vector<TokenIdExt> const& tokens)
    {
        auto gen = sequenceToBlockchainKeys(tokensPerBlock, scope, tokens.data(), tokens.size(), true);
        auto root = gen();
        EXPECT_TRUE(root.has_value());
        auto first = gen();
        EXPECT_TRUE(first.has_value());
        return first->key;
    }

    void fillGpuSlot(KvCacheManager const& mgr, int slotId, uint8_t pattern, size_t bytes, LayerId layerId = 0,
        DataRole const& role = "key") const
    {
        auto const base = mgr.getMemPoolBaseAddress(layerId, role);
        auto const stride = static_cast<size_t>(mgr.getPageStride(layerId, role));
        ASSERT_EQ(cuMemsetD8Async(
                      static_cast<CUdeviceptr>(base + static_cast<size_t>(slotId) * stride), pattern, bytes, mStream),
            CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
    }

    uint8_t readGpuSlotByte(
        KvCacheManager const& mgr, int slotId, size_t offset, LayerId layerId = 0, DataRole const& role = "key") const
    {
        auto const base = mgr.getMemPoolBaseAddress(layerId, role);
        auto const stride = static_cast<size_t>(mgr.getPageStride(layerId, role));
        uint8_t val = 0;
        EXPECT_EQ(cuMemcpyDtoHAsync(
                      &val, static_cast<CUdeviceptr>(base + static_cast<size_t>(slotId) * stride + offset), 1, mStream),
            CUDA_SUCCESS);
        EXPECT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
        return val;
    }

    CUstream mStream = nullptr;
};

// ---------------------------------------------------------------------------
// E1: Expose cold HostSlotPool to SlotRegion + ColdSubPoolOffset stride contract
// ---------------------------------------------------------------------------
TEST_F(KvCacheManagerV2ExtensionsTest, E1_ExposeHostSlotPoolAndColdSubPoolOffsets)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{16UL << 20});
    config.cacheTiers.emplace_back(HostCacheTierConfig{32UL << 20});
    AttentionLayerConfig layer;
    layer.layerId = 0;
    // Two distinct buffers of different sizes so the hot group has 2 separate sub-pools.
    layer.buffers.push_back(BufferConfig{"key", 16384, std::nullopt});
    layer.buffers.push_back(BufferConfig{"scale", 4096, std::nullopt});
    config.layers.emplace_back(std::move(layer));

    auto mgrPtr = std::make_shared<KvCacheManager>(config);
    auto& mgr = *mgrPtr;

    auto const hotDescs = mgr.poolGroupDescs(kHotLevel);
    ASSERT_EQ(hotDescs.size(), PoolGroupIndex{1});
    EXPECT_EQ(hotDescs[PoolGroupIndex{0}].cacheLevel, kHotLevel);
    EXPECT_EQ(hotDescs[PoolGroupIndex{0}].coldPageBytes, 0U);
    EXPECT_TRUE(hotDescs[PoolGroupIndex{0}].coldSubPoolOffsets.empty());
    ASSERT_EQ(hotDescs[PoolGroupIndex{0}].pools.size(), PoolIndex{2});

    auto const coldDescs = mgr.poolGroupDescs(CacheLevel{1});
    ASSERT_EQ(coldDescs.size(), PoolGroupIndex{1});
    auto const& coldPg = coldDescs[PoolGroupIndex{0}];
    EXPECT_EQ(coldPg.cacheLevel, CacheLevel{1});
    ASSERT_EQ(coldPg.pools.size(), PoolIndex{1});
    EXPECT_EQ(coldPg.pools[PoolIndex{0}].storageMedium, CacheTier::HOST_MEM);
    EXPECT_NE(coldPg.pools[PoolIndex{0}].baseAddress, 0U);
    EXPECT_EQ(coldPg.coldPageBytes, 16384U + 4096U);
    EXPECT_EQ(coldPg.pools[PoolIndex{0}].slotBytes, coldPg.coldPageBytes);
    ASSERT_EQ(coldPg.pools[PoolIndex{0}].mappedRanges.size(), 1U);
    EXPECT_EQ(coldPg.pools[PoolIndex{0}].mappedRanges[0].beg, 0U);
    EXPECT_EQ(
        coldPg.pools[PoolIndex{0}].mappedRanges[0].end, static_cast<size_t>(coldPg.numSlots) * coldPg.coldPageBytes);

    // Verify interleaved sub-pool offset contract matches ConcatKvCacheColdPageCodec.
    ASSERT_EQ(coldPg.coldSubPoolOffsets.size(), 2U);
    EXPECT_EQ(coldPg.coldSubPoolOffsets[0].hotPoolIndex, PoolIndex{0});
    EXPECT_EQ(coldPg.coldSubPoolOffsets[0].coldPageOffset, 0U);
    EXPECT_EQ(coldPg.coldSubPoolOffsets[1].hotPoolIndex, PoolIndex{1});
    EXPECT_EQ(coldPg.coldSubPoolOffsets[1].coldPageOffset, coldPg.coldSubPoolOffsets[0].hotPageBytes);
    EXPECT_EQ(
        coldPg.coldSubPoolOffsets[0].hotPageBytes + coldPg.coldSubPoolOffsets[1].hotPageBytes, coldPg.coldPageBytes);

    auto const layout = mgr.coldPageLayout(LifeCycleId{0});
    ASSERT_TRUE(layout.has_value());
    EXPECT_EQ(layout->coldPageBytes, coldPg.coldPageBytes);
    EXPECT_EQ(layout->subPoolOffsets.size(), 2U);

    // Base address of HostSlotPool remains invariant across resize().
    MemAddress const baseBefore = coldPg.pools[PoolIndex{0}].baseAddress;
    ASSERT_TRUE(mgr.resize(CacheLevel{1}, 64UL << 20));
    auto const coldDescsAfter = mgr.poolGroupDescs(CacheLevel{1});
    EXPECT_EQ(coldDescsAfter[PoolGroupIndex{0}].pools[PoolIndex{0}].baseAddress, baseBefore);
    EXPECT_GT(coldDescsAfter[PoolGroupIndex{0}].numSlots, coldPg.numSlots);

    mgr.shutdown();
}

// ---------------------------------------------------------------------------
// E2: tryLeaseByResident + ColdPagePin + PinnedColdSlot concurrent promote
// ---------------------------------------------------------------------------
TEST_F(KvCacheManagerV2ExtensionsTest, E2_ColdLeaseAndPinnedColdSlotConcurrentPromote)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    // GPU fits exactly 2 slots (4 MiB / 2 MiB); Host fits 8 slots (16 MiB / 2 MiB).
    config.cacheTiers.emplace_back(GpuCacheTierConfig{4UL << 20});
    config.cacheTiers.emplace_back(HostCacheTierConfig{16UL << 20});
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", 2UL << 20, std::nullopt});
    config.layers.emplace_back(std::move(layer));

    auto mgrPtr = std::make_shared<KvCacheManager>(config);
    auto& mgr = *mgrPtr;
    ReuseScope const scope{};
    auto const toksA = makeTokens(100, 4);
    auto const toksB = makeTokens(200, 8);
    auto const keyA = firstBlockKey(4, scope, toksA);

    // 1. Populate and commit block A on GPU with pattern 0x5A, then close request A.
    {
        auto reqA = mgr.createKvCache(scope);
        ASSERT_TRUE(reqA->resume(mStream));
        ASSERT_TRUE(reqA->resize(4, 4));
        auto const pagesA = reqA->getAggregatedPageIndices(CacheGroupId{0}, BeamIndex{0});
        ASSERT_EQ(pagesA.size(), 1U);
        fillGpuSlot(mgr, pagesA[0], 0x5A, 2UL << 20);
        reqA->commit(toSpan(toksA), /*isEnd=*/true);
        reqA->close();
    }

    // 2. Allocate 2 blocks for request B to force block A to evict GPU -> HOST_MEM.
    auto reqB = mgr.createKvCache(scope);
    ASSERT_TRUE(reqB->resume(mStream));
    ASSERT_TRUE(reqB->resize(8, 8));
    reqB->commit(toSpan(toksB), /*isEnd=*/true);
    reqB->close();

    // Verify block A now sits in HOST_MEM.
    auto const* blkA = mgr.radixTree().findBlock(keyA);
    ASSERT_NE(blkA, nullptr);
    auto const* pageA = blkA->getPage(CacheGroupId{0});
    ASSERT_NE(pageA, nullptr);
    EXPECT_EQ(pageA->cacheLevel, CacheLevel{1});

    // 3. Wrong boot_id must be rejected cleanly.
    auto const mismatch = mgr.pageLeases().tryLeaseByResident(mgr.bootId() + 1, {keyA}, {CacheGroupId{0}}, true);
    EXPECT_TRUE(mismatch.bootIdMismatch);
    EXPECT_FALSE(mismatch.leaseId.has_value());

    // 4. Remote reader leases block A directly in HOST_MEM (ColdPagePin, NO GPU promotion!).
    auto const leaseRes = mgr.pageLeases().tryLeaseByResident(mgr.bootId(), {keyA}, {CacheGroupId{0}}, true);
    EXPECT_FALSE(leaseRes.bootIdMismatch);
    ASSERT_TRUE(leaseRes.leaseId.has_value());
    ASSERT_EQ(leaseRes.entries.size(), 1U);
    EXPECT_TRUE(leaseRes.entries[0].isCold);
    EXPECT_EQ(leaseRes.entries[0].cacheLevel, CacheLevel{1});
    EXPECT_EQ(leaseRes.contiguousSpans.size(), 1U);
    EXPECT_EQ(pageA->cacheLevel, CacheLevel{1}); // Stayed cold!
    EXPECT_EQ(mgr.storage().numActiveColdPins(), 1U);

    auto const coldDescs = mgr.poolGroupDescs(CacheLevel{1});
    auto const coldAddr = coldDescs[PoolGroupIndex{0}].pools[PoolIndex{0}].baseAddress
        + static_cast<size_t>(leaseRes.entries[0].slotId.value()) * coldDescs[PoolGroupIndex{0}].coldPageBytes;
    EXPECT_EQ(*reinterpret_cast<uint8_t const*>(coldAddr), 0x5A);

    // 5. Concurrent conflict: local request C hits block A and resumes (promotes A to GPU)!
    // Must NOT throw LogicError; must keep single CommittedPage invariant and preserve old cold slot as PinnedColdSlot!
    auto reqC = mgr.createKvCache(scope, toSpan(toksA));
    ASSERT_NO_THROW(ASSERT_TRUE(reqC->resume(mStream)));
    EXPECT_EQ(pageA->cacheLevel, kHotLevel);
    EXPECT_EQ(mgr.radixTree().findBlock(keyA)->getPage(CacheGroupId{0}), pageA);
    auto const pagesC = reqC->getAggregatedPageIndices(CacheGroupId{0}, BeamIndex{0});
    ASSERT_EQ(pagesC.size(), 1U);
    EXPECT_EQ(readGpuSlotByte(mgr, pagesC[0], 0), 0x5A);

    // Original cold slot MUST remain pinned and intact (not overwritten even if more blocks evict to HOST!).
    EXPECT_EQ(mgr.storage().numActiveColdPins(), 1U);
    EXPECT_EQ(*reinterpret_cast<uint8_t const*>(coldAddr), 0x5A);

    // resize() AND sleep (releaseGpuMemory / validateMemoryRelease) must refuse while a cold lease is out.
    EXPECT_THROW(static_cast<void>(mgr.resize(CacheLevel{1}, 32UL << 20)), std::exception);
    EXPECT_THROW(mgr.validateMemoryRelease(/*discard=*/false), std::exception);
    EXPECT_THROW(mgr.releaseGpuMemory(/*discard=*/false), std::exception);

    // 6. Give back remote lease -> PinnedColdSlot released cleanly.
    auto const returned = mgr.pageLeases().giveBack({*leaseRes.leaseId});
    ASSERT_EQ(returned.size(), 1U);
    EXPECT_TRUE(returned[0]);
    EXPECT_EQ(mgr.storage().numActiveColdPins(), 0U);

    reqC->close();
    mgr.shutdown();
}

// ---------------------------------------------------------------------------
// E3: updateBlockPriorities() + P=0 zero-byte drop from GPU
// ---------------------------------------------------------------------------
TEST_F(KvCacheManagerV2ExtensionsTest, E3_UpdateBlockPrioritiesAndZeroByteDrop)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.coldTierOffloadMinPriority = 30;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{4UL << 20});  // 2 GPU slots
    config.cacheTiers.emplace_back(HostCacheTierConfig{8UL << 20}); // 4 Host slots
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", 2UL << 20, std::nullopt});
    config.layers.emplace_back(std::move(layer));

    auto sink = std::make_shared<CompactEventSink>();
    auto mgrPtr = std::make_shared<KvCacheManager>(config, sink);
    auto& mgr = *mgrPtr;
    ReuseScope const scope{};
    auto const toksA = makeTokens(10, 4);
    auto const toksB = makeTokens(20, 8);
    auto const keyA = firstBlockKey(4, scope, toksA);

    auto reqA = mgr.createKvCache(scope);
    ASSERT_TRUE(reqA->resume(mStream));
    ASSERT_TRUE(reqA->resize(4, 4));
    reqA->commit(toSpan(toksA), /*isEnd=*/true);
    // While LOCKED: updateBlockPriorities safely updates priority without evicting.
    EXPECT_EQ(mgr.updateBlockPriorities({keyA}, {CacheGroupId{0}}, 50, /*expectedMinPriority=*/30), 1U);
    EXPECT_EQ(mgr.radixTree().findBlock(keyA)->getPage(CacheGroupId{0})->priority(), 50);
    // expectedMinPriority guard skips when current priority < threshold.
    EXPECT_EQ(mgr.updateBlockPriorities({keyA}, {CacheGroupId{0}}, 0, /*expectedMinPriority=*/60), 0U);
    EXPECT_EQ(mgr.radixTree().findBlock(keyA)->getPage(CacheGroupId{0})->priority(), 50);
    reqA->close();

    // Downgrade to P=0 (below coldTierOffloadMinPriority=30) after closing.
    EXPECT_EQ(mgr.updateBlockPriorities({keyA}, {CacheGroupId{0}}, 0, /*expectedMinPriority=*/30), 1U);
    auto const gpuStatsBefore = mgr.getStorageStatistics(kHotLevel)[PoolGroupIndex{0}];
    EXPECT_EQ(gpuStatsBefore.transientSlots, 1);

    // Check CompactEventSink observed kPriorityUpdated (50 -> 0).
    auto const events = sink->drainEvents();
    bool sawPrio0 = false;
    for (auto const& ev : events)
    {
        if (ev.op == static_cast<uint8_t>(CompactEventOp::kPriorityUpdated) && ev.blockKey() == keyA && ev.priority == 0
            && ev.exactEnd == 50)
        {
            sawPrio0 = true;
        }
    }
    EXPECT_TRUE(sawPrio0);

    // Allocate 2 blocks on GPU -> block A (P=0) must be dropped directly with 0 bytes offloaded to HOST!
    auto reqB = mgr.createKvCache(scope);
    ASSERT_TRUE(reqB->resume(mStream));
    ASSERT_TRUE(reqB->resize(8, 8));
    auto const hostStats = mgr.getStorageStatistics(CacheLevel{1})[PoolGroupIndex{0}];
    EXPECT_EQ(hostStats.evictable, 0); // 0B written to Host!
    auto const gpuStatsAfter = mgr.getStorageStatistics(kHotLevel)[PoolGroupIndex{0}];
    EXPECT_GE(gpuStatsAfter.movement.priorityDroppedBlocks, 1);

    reqB->close();
    mgr.shutdown();
}

// ---------------------------------------------------------------------------
// E4: Host RetainedCopy (keepCopyAfterRestore) + zero-GPU shadow read
// ---------------------------------------------------------------------------
TEST_F(KvCacheManagerV2ExtensionsTest, E4_HostRetainedCopyAndZeroCopyReEviction)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{4UL << 20}); // 2 GPU slots
    HostCacheTierConfig hostCfg{};
    hostCfg.quota = 8UL << 20;                                     // 4 Host slots
    hostCfg.keepCopyAfterRestore = true;
    hostCfg.protectedCopyFraction = 1.0F;
    config.cacheTiers.emplace_back(hostCfg);
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", 2UL << 20, std::nullopt});
    config.layers.emplace_back(std::move(layer));

    auto mgrPtr = std::make_shared<KvCacheManager>(config);
    auto& mgr = *mgrPtr;
    ReuseScope const scope{};
    auto const toksA = makeTokens(300, 4);
    auto const toksB = makeTokens(400, 8);
    auto const toksC = makeTokens(500, 8);
    auto const keyA = firstBlockKey(4, scope, toksA);

    // 1. Write 0x3C into A, commit, close, evict A to HOST.
    {
        auto reqA = mgr.createKvCache(scope);
        ASSERT_TRUE(reqA->resume(mStream));
        ASSERT_TRUE(reqA->resize(4, 4));
        fillGpuSlot(mgr, reqA->getAggregatedPageIndices(CacheGroupId{0}, BeamIndex{0})[0], 0x3C, 2UL << 20);
        reqA->commit(toSpan(toksA), /*isEnd=*/true);
        reqA->close();
    }
    {
        auto reqB = mgr.createKvCache(scope);
        ASSERT_TRUE(reqB->resume(mStream));
        ASSERT_TRUE(reqB->resize(8, 8));
        reqB->close();
    }
    EXPECT_EQ(mgr.radixTree().findBlock(keyA)->getPage(CacheGroupId{0})->cacheLevel, CacheLevel{1});

    // 2. Restore A from HOST -> GPU: Host RetainedCopy must be retained!
    {
        auto reqA2 = mgr.createKvCache(scope, toSpan(toksA));
        ASSERT_TRUE(reqA2->resume(mStream));
        EXPECT_EQ(mgr.radixTree().findBlock(keyA)->getPage(CacheGroupId{0})->cacheLevel, kHotLevel);
        auto const hostCounters = mgr.storage().retainedCopyCounters(CacheLevel{1});
        EXPECT_EQ(hostCounters.retained, 1U);
        EXPECT_EQ(hostCounters.created, 1U);
        EXPECT_EQ(mgr.storage().diskCopyCounters().created, 0U);
        EXPECT_EQ(mgr.getStorageStatistics(CacheLevel{1})[PoolGroupIndex{0}].retainedCopies, 1);

        // E2 + E4: shadow read from HOST_MEM while page is active on GPU (zero GPU interference!).
        auto const shadowLease = mgr.pageLeases().tryLeaseByResident(
            mgr.bootId(), {keyA}, {CacheGroupId{0}}, true, /*preferColdShadow=*/true);
        ASSERT_TRUE(shadowLease.leaseId.has_value());
        ASSERT_EQ(shadowLease.entries.size(), 1U);
        EXPECT_TRUE(shadowLease.entries[0].isCold);
        EXPECT_TRUE(shadowLease.entries[0].isColdShadow);
        EXPECT_EQ(shadowLease.entries[0].cacheLevel, CacheLevel{1});
        mgr.pageLeases().giveBack({*shadowLease.leaseId});
        // Retained copy restored back after shadow unpin with balanced counters!
        EXPECT_EQ(mgr.storage().retainedCopyCounters(CacheLevel{1}).retained, 1U);
        EXPECT_EQ(mgr.storage().retainedCopyCounters(CacheLevel{1}).created, 1U);

        reqA2->close();
    }

    // 3. Re-evict A GPU -> HOST: takes retained copy back (0B copied D2H, reused == 1)!
    {
        auto reqC = mgr.createKvCache(scope);
        ASSERT_TRUE(reqC->resume(mStream));
        ASSERT_TRUE(reqC->resize(8, 8));
        reqC->close();
    }
    auto const c = mgr.storage().retainedCopyCounters(CacheLevel{1});
    EXPECT_EQ(c.reused, 1U);
    EXPECT_EQ(c.retained, c.created - c.reused - c.reclaimed - c.dropped);
    EXPECT_EQ(mgr.storage().diskCopyCounters().reused, 0U);

    // Verify restored data is still 0x3C.
    {
        auto reqA3 = mgr.createKvCache(scope, toSpan(toksA));
        ASSERT_TRUE(reqA3->resume(mStream));
        EXPECT_EQ(readGpuSlotByte(mgr, reqA3->getAggregatedPageIndices(CacheGroupId{0}, BeamIndex{0})[0], 0), 0x3C);
        reqA3->close();
    }
    mgr.shutdown();
}

// ---------------------------------------------------------------------------
// E5: Cold overflow write leases (allocate / commit / dedup / abort quarantine)
// ---------------------------------------------------------------------------
TEST_F(KvCacheManagerV2ExtensionsTest, E5_ColdOverflowLeaseLifecycle)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{4UL << 20});   // 2 GPU slots
    config.cacheTiers.emplace_back(HostCacheTierConfig{16UL << 20}); // 8 Host slots
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", 2UL << 20, std::nullopt});
    config.layers.emplace_back(std::move(layer));

    auto sink = std::make_shared<CompactEventSink>();
    auto mgrPtr = std::make_shared<KvCacheManager>(config, sink);
    auto& mgr = *mgrPtr;

    // Backpressure & quota enforcement: maxBorrowedSlots=1 refuses count=2.
    ColdOverflowQuota tightQuota{};
    tightQuota.maxBorrowedSlots = 1;
    EXPECT_FALSE(mgr.allocateColdOverflowLease(PoolGroupIndex{0}, 2, tightQuota).has_value());

    // Allocate 2 cold overflow slots directly in HostSlotPool (0 GPU usage!).
    auto const gpuFreeBefore = mgr.getStorageStatistics(kHotLevel)[PoolGroupIndex{0}].free;
    auto leaseOpt = mgr.allocateColdOverflowLease(PoolGroupIndex{0}, 2);
    ASSERT_TRUE(leaseOpt.has_value());
    EXPECT_EQ(mgr.getStorageStatistics(kHotLevel)[PoolGroupIndex{0}].free, gpuFreeBefore);
    ASSERT_EQ(leaseOpt->slotIds.size(), 2U);
    ASSERT_EQ(leaseOpt->slotAddresses.size(), 2U);
    EXPECT_EQ(leaseOpt->coldPageBytes, 2UL << 20);

    // Simulate one-sided NIXL_WRITE directly into returned HostSlotPool DRAM_SEG addresses.
    std::memset(reinterpret_cast<void*>(leaseOpt->slotAddresses[0]), 0xA1, leaseOpt->coldPageBytes);
    std::memset(reinterpret_cast<void*>(leaseOpt->slotAddresses[1]), 0xB2, leaseOpt->coldPageBytes);

    ReuseScope const scope{};
    auto const toks = makeTokens(700, 8);
    auto gen = sequenceToBlockchainKeys(4, scope, toks.data(), toks.size(), true);
    auto const rootStep = gen();
    auto const step0 = gen();
    auto const step1 = gen();

    std::vector<ColdOverflowCommitSpec> specs(2);
    specs[0].reuseScope = scope;
    specs[0].parentKey = rootStep->key;
    specs[0].blockKey = step0->key;
    specs[0].tokens.assign(toks.begin(), toks.begin() + 4);
    specs[0].cacheGroup = CacheGroupId{0};
    specs[0].priority = 35;
    specs[0].knownNoDigest = true;

    specs[1].reuseScope = scope;
    specs[1].parentKey = step0->key;
    specs[1].blockKey = step1->key;
    specs[1].tokens.assign(toks.begin() + 4, toks.end());
    specs[1].cacheGroup = CacheGroupId{0};
    specs[1].priority = 35;
    specs[1].knownNoDigest = true;

    // Must reject non-quiesced commit.
    EXPECT_THROW(mgr.commitColdOverflowLease(leaseOpt->leaseId, specs, /*quiesced=*/false), std::exception);

    // Quiesced commit mounts directly into BlockRadixTree at HOST_MEM and emits BlockStored(tier=1).
    auto const res = mgr.commitColdOverflowLease(leaseOpt->leaseId, specs, /*quiesced=*/true);
    EXPECT_EQ(res.committed, 2U);
    EXPECT_EQ(res.deduplicated, 0U);
    EXPECT_EQ(res.failed, 0U);

    auto const events = sink->drainEvents();
    int hostStored = 0;
    for (auto const& ev : events)
    {
        if (ev.op == static_cast<uint8_t>(CompactEventOp::kBlockStored) && ev.tier == 1)
        {
            ++hostStored;
        }
    }
    EXPECT_EQ(hostStored, 2);

    // Subsequent request matches and restores exact bytes written via cold overflow!
    EXPECT_EQ(mgr.probeReuse(scope, toSpan(toks), true), 8);
    {
        auto req = mgr.createKvCache(scope, toSpan(toks));
        ASSERT_TRUE(req->resume(mStream));
        auto const pages = req->getAggregatedPageIndices(CacheGroupId{0}, BeamIndex{0});
        ASSERT_EQ(pages.size(), 2U);
        EXPECT_EQ(readGpuSlotByte(mgr, pages[0], 0), 0xA1);
        EXPECT_EQ(readGpuSlotByte(mgr, pages[1], 0), 0xB2);
        req->close();
    }

    // Duplicate key commit idempotently deduplicates and returns the slot.
    auto dupLease = mgr.allocateColdOverflowLease(PoolGroupIndex{0}, 1);
    ASSERT_TRUE(dupLease.has_value());
    auto const dupRes = mgr.commitColdOverflowLease(dupLease->leaseId, {specs[0]}, /*quiesced=*/true);
    EXPECT_EQ(dupRes.committed, 0U);
    EXPECT_EQ(dupRes.deduplicated, 1U);

    // Abort with quiesced=false quarantines slots until a subsequent quiesced=true abort!
    auto abortLease = mgr.allocateColdOverflowLease(PoolGroupIndex{0}, 1);
    ASSERT_TRUE(abortLease.has_value());
    EXPECT_FALSE(mgr.abortColdOverflowLease(abortLease->leaseId, /*quiesced=*/false));
    EXPECT_EQ(mgr.storage().numQuarantinedColdOverflowLeases(), 1U);
    EXPECT_TRUE(mgr.abortColdOverflowLease(abortLease->leaseId, /*quiesced=*/true));
    EXPECT_EQ(mgr.storage().numQuarantinedColdOverflowLeases(), 0U);

    mgr.shutdown();
}

// ---------------------------------------------------------------------------
// E6: 40B zero-GIL CompactEventSink + describePrefix()
// ---------------------------------------------------------------------------
TEST_F(KvCacheManagerV2ExtensionsTest, E6_CompactEventSinkAndDescribePrefix)
{
    static_assert(sizeof(CompactKvEvent) == 40);

    auto config = test::makeHybridTieredConfig();
    CompactEventSinkConfig sinkCfg{};
    sinkCfg.workerId = 42;
    sinkCfg.bootId = 999;
    sinkCfg.dpRank = 1;
    sinkCfg.role = 2;
    sinkCfg.ringCapacity = 1024;
    sinkCfg.maxReplayBytes = 4096;
    sinkCfg.flushIntervalUs = 100;
    sinkCfg.heartbeatIntervalMs = 20;

    auto sink = std::make_shared<CompactEventSink>(sinkCfg);
    // Verify WatermarkProvider can safely query sink->getStats() without deadlocking on mConsumerMutex.
    sink->setWatermarkProvider(
        [sinkWeak = std::weak_ptr<CompactEventSink>(sink)]()
        {
            if (auto s = sinkWeak.lock())
            {
                (void) s->getStats();
            }
            return CompactEventWatermark{10, 20, 3, 2};
        });

    auto mgrPtr = std::make_shared<KvCacheManager>(config, sink);
    auto& mgr = *mgrPtr;
    ReuseScope const scope{};
    auto const toks = makeTokens(900, 8);

    auto req = mgr.createKvCache(scope);
    ASSERT_TRUE(req->resume(mStream));
    ASSERT_TRUE(req->resize(8, 8));
    req->commit(toSpan(toks), /*isEnd=*/true);

    // describePrefix must return exact 256-bit BlockKey chain + per-group coverage + SSM recovery point.
    auto const desc = mgr.describePrefix(*req);
    EXPECT_EQ(desc.bootId, mgr.bootId());
    EXPECT_EQ(desc.tokensPerBlock, 4);
    EXPECT_EQ(desc.describedTokens, 8);
    ASSERT_EQ(desc.blocks.size(), 2U);
    EXPECT_EQ(desc.blocks[0].parentKey, desc.rootKey);
    EXPECT_EQ(desc.blocks[1].parentKey, desc.blocks[0].blockKey);
    EXPECT_EQ(desc.blocks[0].tokenBegin, 0);
    EXPECT_EQ(desc.blocks[0].tokenEnd, 4);
    EXPECT_EQ(desc.blocks[1].tokenBegin, 4);
    EXPECT_EQ(desc.blocks[1].tokenEnd, 8);
    // SSM checkpoint was written at block 1 (end of sequence): legal recovery point is 8.
    ASSERT_FALSE(desc.legalRecoveryPoints.empty());
    EXPECT_EQ(desc.legalRecoveryPoints.back(), 8);

    // CompactEventSink captured BOTH attention (group 0) and SSM (group 1) with full 32B BlockKeys.
    auto const raw = sink->drainRawBytes();
    ASSERT_EQ(raw.size() % sizeof(CompactKvEvent), 0U);
    size_t const nEvents = raw.size() / sizeof(CompactKvEvent);
    ASSERT_GE(nEvents, 3U); // 2 attention blocks + 1 SSM checkpoint
    bool sawAttn = false;
    bool sawSsm = false;
    for (size_t i = 0; i < nEvents; ++i)
    {
        CompactKvEvent ev{};
        std::memcpy(&ev, raw.data() + i * sizeof(CompactKvEvent), sizeof(CompactKvEvent));
        if (ev.op == static_cast<uint8_t>(CompactEventOp::kBlockStored) && ev.group == 0
            && ev.blockKey() == desc.blocks[1].blockKey && ev.exactEnd == 8)
        {
            sawAttn = true;
        }
        if (ev.op == static_cast<uint8_t>(CompactEventOp::kBlockStored) && ev.group == 1
            && ev.blockKey() == desc.blocks[1].blockKey && ev.exactEnd == 8)
        {
            sawSsm = true;
        }
    }
    EXPECT_TRUE(sawAttn);
    EXPECT_TRUE(sawSsm);

    // Background zero-GIL publisher + heartbeat + bounded replay ring.
    std::atomic<int> receivedBatches{0};
    std::atomic<int> receivedHeartbeats{0};
    sink->startBackgroundPublisher(
        [&](CompactEventBatch const& batch)
        {
            EXPECT_EQ(batch.header.workerId, 42U);
            EXPECT_EQ(batch.header.bootId, 999U);
            EXPECT_EQ(batch.header.freeHotSlots, 10U);
            EXPECT_EQ(batch.header.queuedDemandSlots, 3U);
            if (batch.header.eventCount == 0)
            {
                ++receivedHeartbeats;
            }
            else
            {
                ++receivedBatches;
            }
        });
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    sink->stopBackgroundPublisher();
    EXPECT_GE(receivedHeartbeats.load(), 1);
    auto const stats = sink->getStats();
    EXPECT_LE(stats.replayBytes, sinkCfg.maxReplayBytes);
    EXPECT_FALSE(sink->replayFrom(1).empty());

    req->close();
    mgr.shutdown();
}

// ---------------------------------------------------------------------------
// E7: PageLeases SSM STATE + Sparse flushSparseUnits() / Batch::waitPublished()
// ---------------------------------------------------------------------------
TEST_F(KvCacheManagerV2ExtensionsTest, E7_SsmPageLeasesHotAndCold)
{
    auto config = test::makeHybridTieredConfig();
    auto mgrPtr = std::make_shared<KvCacheManager>(config);
    auto& mgr = *mgrPtr;
    ReuseScope const scope{};
    auto const toksA = makeTokens(1000, 8);

    auto reqA = mgr.createKvCache(scope);
    ASSERT_TRUE(reqA->resume(mStream));
    ASSERT_TRUE(reqA->resize(8, 8));
    reqA->commit(toSpan(toksA), /*isEnd=*/true);

    // 1. Hot PageLeases::lease() and written() now accept frozen SSM checkpoints (group 1)!
    auto const nameA = mgr.pageLeases().nameOf(*reqA);
    auto const desc = mgr.describePrefix(*reqA);
    ASSERT_EQ(desc.blocks.size(), 2U);
    auto const* blk1 = mgr.radixTree().findBlock(desc.blocks[1].blockKey);
    ASSERT_NE(blk1, nullptr);
    auto const* ssmPage = blk1->getPage(CacheGroupId{1});
    ASSERT_NE(ssmPage, nullptr);
    EXPECT_EQ(ssmPage->cacheLevel, kHotLevel);

    PageRun const ssmRun{.cacheGroup = CacheGroupId{1},
        .firstBlock = BlockOrdinal{1},
        .pageIndices = {slotIdToPageIndexValue(ssmPage->slotId())}};
    auto const written = mgr.pageLeases().written(nameA, {ssmRun});
    ASSERT_EQ(written.size(), 1U);
    EXPECT_EQ(written[0].begin, 8);
    EXPECT_EQ(written[0].end, 8);

    auto const ssmLease = mgr.pageLeases().lease(nameA, {ssmRun}, /*exclusive=*/false);
    ASSERT_TRUE(ssmLease.has_value());
    EXPECT_TRUE(mgr.pageLeases().giveBack({*ssmLease})[0]);
    reqA->close();

    // 2. Evict SSM checkpoint to HOST_MEM and lease via tryLeaseByResident() in HOST_MEM!
    auto const toksB = makeTokens(2000, 8);
    auto reqB = mgr.createKvCache(scope);
    ASSERT_TRUE(reqB->resume(mStream));
    ASSERT_TRUE(reqB->resize(8, 8));
    reqB->commit(toSpan(toksB), /*isEnd=*/true);
    reqB->close();

    EXPECT_EQ(ssmPage->cacheLevel, CacheLevel{1});
    auto const coldSsmLease = mgr.pageLeases().tryLeaseByResident(
        mgr.bootId(), {desc.blocks[1].blockKey}, {CacheGroupId{1}}, /*allowColdLevel=*/true);
    ASSERT_TRUE(coldSsmLease.leaseId.has_value());
    ASSERT_EQ(coldSsmLease.entries.size(), 1U);
    EXPECT_TRUE(coldSsmLease.entries[0].isCold);
    EXPECT_EQ(coldSsmLease.entries[0].cacheGroup, CacheGroupId{1});
    EXPECT_TRUE(mgr.pageLeases().giveBack({*coldSsmLease.leaseId})[0]);

    // 3. Exclusive lease + takeContent() succeeds on hybrid Attention + SSM cache!
    auto reqDst = mgr.createKvCache(scope);
    ASSERT_TRUE(reqDst->resume(mStream));
    ASSERT_TRUE(reqDst->resize(4, 4));
    auto const nameDst = mgr.pageLeases().nameOf(*reqDst);
    auto const attnIdx = reqDst->getAggregatedPageIndices(CacheGroupId{0}, BeamIndex{0});
    int const ssmIdx = reqDst->getSsmBlockBaseIndex(CacheGroupId{1}, BeamIndex{0});
    std::vector<PageRun> exclRuns{
        PageRun{.cacheGroup = CacheGroupId{0}, .firstBlock = BlockOrdinal{0}, .pageIndices = attnIdx},
        PageRun{.cacheGroup = CacheGroupId{1}, .firstBlock = BlockOrdinal{0}, .pageIndices = {ssmIdx}},
    };
    auto const exclLease = mgr.pageLeases().lease(nameDst, exclRuns, /*exclusive=*/true);
    ASSERT_TRUE(exclLease.has_value());
    std::vector<TokenRange> arrived{
        TokenRange{.cacheGroup = CacheGroupId{0}, .begin = 0, .end = 4},
        TokenRange{.cacheGroup = CacheGroupId{1}, .begin = 4, .end = 4},
    };
    auto const taken = mgr.pageLeases().takeContent(*exclLease, 4, arrived, /*reusable=*/true);
    ASSERT_TRUE(taken.has_value());
    EXPECT_TRUE(*taken);
    EXPECT_TRUE(mgr.pageLeases().giveBack({*exclLease})[0]);
    reqDst->close();

    mgr.shutdown();
}

TEST_F(KvCacheManagerV2ExtensionsTest, E7_SparseFlushAndBatchWaitPublishedBarrier)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{16UL << 20});
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{.role = "dense_k", .size = 4096, .isSparse = false});
    layer.buffers.push_back(BufferConfig{.role = "key", .size = 4096, .isSparse = true});
    layer.sparseCache = SparseCacheConfig{.numSelectedBlocks = 4, .maxCachedUnits = 8, .unitTokens = 4};
    config.layers.emplace_back(std::move(layer));

    auto mgrPtr = std::make_shared<KvCacheManager>(config);
    auto& mgr = *mgrPtr;
    {
        Batch batch(mgr, mStream, mgr.sparseIndexTableSpecs(), /*maxBatchSize=*/2, /*maxBlocksPerSeq=*/8);
        auto req = mgr.createKvCache({});
        ASSERT_TRUE(req->resume(mStream));
        // Seed initial prompt history [0, 4) before seating in Batch (flushedHistory initializes to 4).
        ASSERT_TRUE(req->resize(4, 4));
        auto const toks = makeTokens(3000, 4);
        req->commit(toSpan(toks), /*isEnd=*/false);
        auto const row = batch.addKvCache(*req);
        EXPECT_EQ(batch.flushedHistory(row), 4);

        // Advance one decode token (sparse maxInputLength() == 1) without flushing block 1 yet.
        ASSERT_TRUE(req->resize(5, 4));
        batch.publish();
        batch.waitPublished();
        ASSERT_TRUE(req->resize(5, 5));
        req->stopCommitting();
        batch.publish();
        batch.waitPublished();

        auto const name = mgr.pageLeases().nameOf(*req);
        auto const pages = req->getAggregatedPageIndices(CacheGroupId{0}, BeamIndex{0});
        ASSERT_EQ(pages.size(), 2U);

        // Block 0 (tokens [0, 4)) is <= flushedHistory(4) -> succeeds AND drains in-flight publish()!
        PageRun const run0{.cacheGroup = CacheGroupId{0}, .firstBlock = BlockOrdinal{0}, .pageIndices = {pages[0]}};
        auto const lease0 = mgr.pageLeases().lease(name, {run0}, /*exclusive=*/false);
        ASSERT_TRUE(lease0.has_value());
        EXPECT_TRUE(mgr.pageLeases().giveBack({*lease0})[0]);

        // Block 1 (tokens [4, 5)) exceeds flushedHistory(4) -> BOTH written() and lease() must agree & refuse!
        PageRun const run1{.cacheGroup = CacheGroupId{0}, .firstBlock = BlockOrdinal{1}, .pageIndices = {pages[1]}};
        EXPECT_TRUE(mgr.pageLeases().written(name, {run1}).empty());
        EXPECT_FALSE(mgr.pageLeases().lease(name, {run1}, /*exclusive=*/false).has_value());

        // With includePartialUnits=false and unitTokens=4, flushing through token 5 writes 0 bytes of block 1;
        // effectiveFlushed stays 4 so block 1 MUST STILL be refused!
        batch.flushSparseUnits({5, 0});
        EXPECT_FALSE(mgr.pageLeases().lease(name, {run1}, /*exclusive=*/false).has_value());

        // Advance through full unit boundary (token 8) and flush -> block 1 is now written back and safe to lease!
        for (int t = 6; t <= 8; ++t)
        {
            ASSERT_TRUE(req->resize(t, t - 1));
            batch.publish();
            batch.waitPublished();
            if (t == 8)
            {
                batch.flushSparseUnits({8, 0});
            }
            ASSERT_TRUE(req->resize(t, t));
        }
        auto const pagesFull = req->getAggregatedPageIndices(CacheGroupId{0}, BeamIndex{0});
        PageRun const run1Full{
            .cacheGroup = CacheGroupId{0}, .firstBlock = BlockOrdinal{1}, .pageIndices = {pagesFull[1]}};
        auto const lease1 = mgr.pageLeases().lease(name, {run1Full}, /*exclusive=*/false);
        ASSERT_TRUE(lease1.has_value());
        EXPECT_TRUE(mgr.pageLeases().giveBack({*lease1})[0]);

        batch.removeKvCache(*req);
        req->close();
    }
    mgr.shutdown();
}

// ---------------------------------------------------------------------------
// E8: BatchedPageCopier direction fix + SlotAllocator no HoL + async offload & watermarks
// ---------------------------------------------------------------------------
TEST_F(KvCacheManagerV2ExtensionsTest, E8_BatchedPageCopierAsymmetricDirectionIndexLocation)
{
    BatchedPageCopier copier;
    // Force asymmetric mode: D2H via Copy Engine (host pairs), H2D via Kernel (device pairs).
    copier.setUseKernelForTest(CopyDirection::kD2H, false);
    copier.setUseKernelForTest(CopyDirection::kH2D, true);
    EXPECT_EQ(copier.pageIndexLocation(CopyDirection::kD2H), PageIndexLocation::kHost);
    EXPECT_EQ(copier.pageIndexLocation(CopyDirection::kH2D), PageIndexLocation::kDevice);
    // Legacy non-directional overload must safely return kBadLocation without throwing inside noexcept.
    EXPECT_EQ(copier.pageIndexLocation(), PageIndexLocation::kBadLocation);

    constexpr size_t kPageBytes = 4096;
    constexpr size_t kNumPages = 4;
    void* devSrc = nullptr;
    void* devDst = nullptr;
    void* hostMid = nullptr;
    void* devPairs = nullptr;
    ASSERT_EQ(cudaMalloc(&devSrc, kPageBytes * kNumPages), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&devDst, kPageBytes * kNumPages), cudaSuccess);
    ASSERT_EQ(cudaMallocHost(&hostMid, kPageBytes * kNumPages), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&devPairs, sizeof(PageIndexPair) * kNumPages), cudaSuccess);

    std::vector<uint8_t> expected(kPageBytes * kNumPages);
    for (size_t i = 0; i < expected.size(); ++i)
    {
        expected[i] = static_cast<uint8_t>((i * 31 + 7) & 0xFF);
    }
    ASSERT_EQ(cudaMemcpy(devSrc, expected.data(), expected.size(), cudaMemcpyHostToDevice), cudaSuccess);

    std::vector<PageIndexPair> hostPairs{{0, 0}, {1, 1}, {2, 2}, {3, 3}};
    ASSERT_EQ(
        cudaMemcpy(devPairs, hostPairs.data(), sizeof(PageIndexPair) * kNumPages, cudaMemcpyHostToDevice), cudaSuccess);

    // D2H uses Copy Engine -> hostPairs in host memory.
    PoolCopyArgs d2hArgs{};
    d2hArgs.dstBase = reinterpret_cast<CUdeviceptr>(hostMid);
    d2hArgs.srcBase = reinterpret_cast<CUdeviceptr>(devSrc);
    d2hArgs.dstStride = kPageBytes;
    d2hArgs.srcStride = kPageBytes;
    d2hArgs.bytesPerPage = kPageBytes;
    d2hArgs.pairs = hostPairs.data();
    d2hArgs.numPairs = kNumPages;
    copier.launch(d2hArgs, CopyDirection::kD2H, mStream);

    // H2D uses Kernel -> devPairs in device memory.
    PoolCopyArgs h2dArgs{};
    h2dArgs.dstBase = reinterpret_cast<CUdeviceptr>(devDst);
    h2dArgs.srcBase = reinterpret_cast<CUdeviceptr>(hostMid);
    h2dArgs.dstStride = kPageBytes;
    h2dArgs.srcStride = kPageBytes;
    h2dArgs.bytesPerPage = kPageBytes;
    h2dArgs.pairs = reinterpret_cast<PageIndexPair const*>(devPairs);
    h2dArgs.numPairs = kNumPages;
    copier.launch(h2dArgs, CopyDirection::kH2D, mStream);

    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
    std::vector<uint8_t> actual(kPageBytes * kNumPages, 0);
    ASSERT_EQ(cudaMemcpy(actual.data(), devDst, actual.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(actual, expected);

    cudaFree(devPairs);
    cudaFreeHost(hostMid);
    cudaFree(devDst);
    cudaFree(devSrc);
}

struct StreamGate
{
    std::promise<void> started;
    std::promise<void> release;
    std::shared_future<void> releaseFuture;
};

static void CUDA_CB waitGateCallback(void* userData)
{
    auto* gate = static_cast<StreamGate*>(userData);
    gate->started.set_value();
    gate->releaseFuture.wait();
}

TEST_F(KvCacheManagerV2ExtensionsTest, E8_SlotAllocatorEliminatesHeadOfLineBlocking)
{
    CUstream slowStream = nullptr;
    ASSERT_EQ(cuStreamCreate(&slowStream, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);

    StreamGate gate{};
    gate.releaseFuture = gate.release.get_future().share();
    ASSERT_EQ(cuLaunchHostFunc(slowStream, waitGateCallback, &gate), CUDA_SUCCESS);
    // Record an event that is guaranteed NOT complete until gate.release is fulfilled.
    CachedCudaEvent pendingEv(reinterpret_cast<CudaStream>(slowStream));
    gate.started.get_future().wait();
    ASSERT_FALSE(pendingEv.queryComplete());

    SlotAllocator allocator{SlotCount{2}};
    Slot s0 = allocator.allocate();
    Slot s1 = allocator.allocate();
    EXPECT_EQ(s0.slotId(), SlotId{0});
    EXPECT_EQ(s1.slotId(), SlotId{1});

    // Release s0 FIRST with the slow unfinished event, then s1 with an already-ready (null) event.
    s0.readyEvent = pendingEv;
    allocator.release(std::move(s0));
    allocator.release(std::move(s1));

    // Next allocate() must bypass the pending head (s0) and immediately hand out ready s1 (zero HoL blocking!).
    Slot got = allocator.allocate();
    EXPECT_EQ(got.slotId(), SlotId{1});
    EXPECT_TRUE(got.readyEvent.isClosed());

    // Release gate and clean up.
    gate.release.set_value();
    allocator.release(std::move(got));
    allocator.synchronize();
    ASSERT_EQ(cuStreamSynchronize(slowStream), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamDestroy(slowStream), CUDA_SUCCESS);
}

TEST_F(KvCacheManagerV2ExtensionsTest, E8_ProactiveAsyncOffloadAndWatermarks)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.coldTierOffloadMinPriority = 30;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{8UL << 20});   // 4 GPU slots
    config.cacheTiers.emplace_back(HostCacheTierConfig{16UL << 20}); // 8 Host slots
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", 2UL << 20, std::nullopt});
    config.layers.emplace_back(std::move(layer));

    auto mgrPtr = std::make_shared<KvCacheManager>(config);
    auto& mgr = *mgrPtr;
    ReuseScope const scope{};
    auto const toks = makeTokens(4000, 12); // 3 blocks

    {
        auto req = mgr.createKvCache(scope);
        ASSERT_TRUE(req->resume(mStream));
        ASSERT_TRUE(req->resize(12, 12));
        auto const pages = req->getAggregatedPageIndices(CacheGroupId{0}, BeamIndex{0});
        for (size_t i = 0; i < pages.size(); ++i)
        {
            fillGpuSlot(mgr, pages[i], static_cast<uint8_t>(0x70 + i), 2UL << 20);
        }
        req->commit(toSpan(toks), /*isEnd=*/true);
        req->close();
    }

    // Set queuedDemandSlots watermark and downgrade block 0 to P=0.
    mgr.setQueuedDemandSlots(kHotLevel, PoolGroupIndex{0}, 5);
    auto const key0 = firstBlockKey(4, scope, toks);
    EXPECT_EQ(mgr.updateBlockPriorities({key0}, {CacheGroupId{0}}, 0), 1U);

    auto const stats = mgr.getStorageStatistics(kHotLevel)[PoolGroupIndex{0}];
    EXPECT_EQ(stats.queuedDemandSlots, 5);
    EXPECT_EQ(stats.transientSlots, 1);

    // Proactively offload up to 2 high-priority blocks (P >= 30) on low-priority mOffloadD2HStream.
    size_t const offloaded = mgr.offloadToColdAsync(PoolGroupIndex{0}, 2, /*chunkSize=*/1);
    EXPECT_EQ(offloaded, 2U);

    // Verify offloaded blocks restore with exact data intact.
    {
        auto req2 = mgr.createKvCache(scope, toSpan(toks));
        ASSERT_TRUE(req2->resume(mStream));
        auto const pages = req2->getAggregatedPageIndices(CacheGroupId{0}, BeamIndex{0});
        ASSERT_EQ(pages.size(), 3U);
        EXPECT_EQ(readGpuSlotByte(mgr, pages[0], 0), 0x70);
        EXPECT_EQ(readGpuSlotByte(mgr, pages[1], 0), 0x71);
        EXPECT_EQ(readGpuSlotByte(mgr, pages[2], 0), 0x72);
        req2->close();
    }

    mgr.shutdown();
}

// ---------------------------------------------------------------------------
// Adversarial regressions: off-context RPC thread, non-destructive E5 preflight,
// covering sibling numTokensInBlock, and E6 auto-bootId + zero duplicate partial SSM event
// ---------------------------------------------------------------------------
TEST_F(KvCacheManagerV2ExtensionsTest, Adversarial_CrossThreadNoContextAndPreflightAndPartialSsmEvents)
{
    auto config = test::makeHybridTieredConfig();
    config.enablePartialCommit = true;
    CompactEventSinkConfig sinkCfg{};
    sinkCfg.workerId = 11;
    sinkCfg.bootId = 0; // Must auto-sync to mgr.bootId().
    auto sink = std::make_shared<CompactEventSink>(sinkCfg);
    auto mgrPtr = std::make_shared<KvCacheManager>(config, sink);
    auto& mgr = *mgrPtr;
    ReuseScope const scope{};

    // 1. Partial non-terminal hybrid Attention + SSM commit: must emit SSM kBlockStored ONCE (not twice!).
    auto const partialToks = makeTokens(5000, 2);
    auto req = mgr.createKvCache(scope);
    ASSERT_TRUE(req->resume(mStream));
    ASSERT_TRUE(req->resize(2, 2));
    req->commit(toSpan(partialToks), /*isEnd=*/false);

    auto const batch = sink->drainBatch();
    ASSERT_TRUE(batch.has_value());
    EXPECT_EQ(batch->header.bootId, mgr.bootId());
    int ssmStoredCount = 0;
    for (auto const& ev : batch->events)
    {
        if (ev.op == static_cast<uint8_t>(CompactEventOp::kBlockStored) && ev.group == 1)
        {
            ++ssmStoredCount;
        }
    }
    EXPECT_EQ(ssmStoredCount, 1);

    // 2. Call tryLeaseByResident() + giveBack() from a fresh std::thread with NO CUDA context!
    auto const pdesc = mgr.describePrefix(*req);
    ASSERT_EQ(pdesc.blocks.size(), 1U);
    auto const key0 = pdesc.blocks[0].blockKey;
    std::optional<ResidentLeaseResult> offThreadRes;
    std::vector<bool> offThreadGiveBack;
    std::thread rpcThread(
        [&]()
        {
            offThreadRes
                = mgr.pageLeases().tryLeaseByResident(mgr.bootId(), {key0}, {CacheGroupId{0}, CacheGroupId{1}});
            if (offThreadRes->leaseId.has_value())
            {
                offThreadGiveBack = mgr.pageLeases().giveBack({*offThreadRes->leaseId});
            }
        });
    rpcThread.join();
    ASSERT_TRUE(offThreadRes.has_value());
    ASSERT_TRUE(offThreadRes->leaseId.has_value());
    ASSERT_EQ(offThreadRes->entries.size(), 2U);
    EXPECT_EQ(offThreadRes->entries[0].numTokensInBlock, 2);
    EXPECT_EQ(offThreadRes->entries[0].blockTokens, 2);
    ASSERT_EQ(offThreadGiveBack.size(), 1U);
    EXPECT_TRUE(offThreadGiveBack[0]);

    req->close();

    // 3. E5 non-destructive preflight validation: invalid spec rejects without destroying lease or leaking blocks.
    size_t const indexedBefore = mgr.radixTree().numIndexedBlocks();
    auto leaseOpt = mgr.allocateColdOverflowLease(PoolGroupIndex{0}, 1);
    ASSERT_TRUE(leaseOpt.has_value());
    ColdOverflowCommitSpec badSpec{};
    badSpec.reuseScope = scope;
    badSpec.tokens = makeTokens(6000, 2);
    badSpec.cacheGroup = CacheGroupId{0};
    badSpec.numTokensInBlock = 4; // > spec.tokens.size() (2) -> must throw non-destructively!
    badSpec.knownNoDigest = true;
    EXPECT_THROW(mgr.commitColdOverflowLease(leaseOpt->leaseId, {badSpec}, /*quiesced=*/true), std::exception);
    EXPECT_EQ(mgr.radixTree().numIndexedBlocks(), indexedBefore);
    // Lease must STILL be registered and abortable cleanly!
    EXPECT_TRUE(mgr.abortColdOverflowLease(leaseOpt->leaseId, /*quiesced=*/true));

    mgr.shutdown();
}

} // namespace
