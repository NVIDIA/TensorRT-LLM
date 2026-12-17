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

// Explicit block transfers, read-in-place GPU locks, multi-format transcode, custom edges, and incoming disagg tests.

#include "kvCacheManagerV2LevelTestFixture.h"

namespace
{

using namespace kvcm2_level_test;

TEST(KvCacheManagerV2LevelTableTest, EachMigrationRunsItsConversion)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    LevelTableFixture f({Lv::kGpuHi, Lv::kGpuLo, Lv::kHostHi, Lv::kHostLo, Lv::kDiskHi, Lv::kDiskLo});
    auto& storage = *f.storage;
    Sequence sequence;
    f.write(sequence, 1, 2)->close();
    auto const move = [&](int block, Lv destination, LevelConversion expected)
    {
        SCOPED_TRACE("block " + std::to_string(block) + " to level " + std::to_string(f.at(destination).value()));
        auto* p = f.page(sequence, block);
        ASSERT_NE(p, nullptr);
        CacheLevel const srcLevel = p->cacheLevel;
        auto const dstLevel = f.at(destination);
        ASSERT_EQ(testConversionBetween(srcLevel == kHotLevel, storage.cacheFormat(srcLevel), dstLevel == kHotLevel,
                      storage.cacheFormat(dstLevel)),
            expected);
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
        // Only the compressed-format conversions go through the registered codec.
        EXPECT_EQ(f.codec->encodedPages - encodedBefore,
            (expected == LevelConversion::kEncode && storage.cacheFormat(f.at(destination)) == kLow) ? 1U : 0U);
        EXPECT_EQ(f.codec->decodedPages - decodedBefore,
            (expected == LevelConversion::kDecode && storage.cacheFormat(srcLevel) == kLow) ? 1U : 0U);
    };
    // Block 0 through the HIGH levels and back: lossless pack, plain copies, unpack. Every byte survives.
    move(0, Lv::kHostHi, LevelConversion::kEncode);
    EXPECT_TRUE(f.storedPageIsIntact(sequence, 0));
    move(0, Lv::kDiskHi, LevelConversion::kRawCopy);
    move(0, Lv::kHostHi, LevelConversion::kRawCopy);
    EXPECT_TRUE(f.storedPageIsIntact(sequence, 0));
    move(0, Lv::kGpuHi, LevelConversion::kDecode);
    EXPECT_TRUE(LevelTableFixture::holds(f.pageBytesOf(*f.page(sequence, 0)), sequence.pattern(0), kPageBytes, 0));
    // Block 1 through the LOW levels and back: one encode, plain copies between the three LOW levels, one decode.
    move(1, Lv::kGpuLo, LevelConversion::kEncode);
    EXPECT_TRUE(f.storedPageIsIntact(sequence, 1));
    move(1, Lv::kHostLo, LevelConversion::kRawCopy);
    EXPECT_TRUE(f.storedPageIsIntact(sequence, 1));
    move(1, Lv::kDiskLo, LevelConversion::kRawCopy);
    move(1, Lv::kGpuLo, LevelConversion::kRawCopy);
    EXPECT_TRUE(f.storedPageIsIntact(sequence, 1));
    move(1, Lv::kGpuHi, LevelConversion::kDecode);
    EXPECT_TRUE(LevelTableFixture::holds(
        f.pageBytesOf(*f.page(sequence, 1)), sequence.pattern(1), kPageBytes / 2, HalvingColdPageCodec::kDecodedFill));
    // Straight into the two disk levels and back, through the staging buffer.
    move(0, Lv::kDiskHi, LevelConversion::kEncode);
    move(0, Lv::kGpuHi, LevelConversion::kDecode);
    EXPECT_TRUE(LevelTableFixture::holds(f.pageBytesOf(*f.page(sequence, 0)), sequence.pattern(0), kPageBytes, 0));
    move(1, Lv::kDiskLo, LevelConversion::kEncode);
    move(1, Lv::kGpuHi, LevelConversion::kDecode);
    EXPECT_TRUE(LevelTableFixture::holds(
        f.pageBytesOf(*f.page(sequence, 1)), sequence.pattern(1), kPageBytes / 2, HalvingColdPageCodec::kDecodedFill));
    // The counters are kept per layer group; there is one here.
    EXPECT_EQ(testOpPages(storage, LevelConversion::kEncode, LayerGroupId{0}),
        testOpPages(storage, LevelConversion::kEncode));
    // Two of the moves were between the two GPU levels: neither an offload nor an onboard.
    EXPECT_EQ(testDeviceLevelMoves(storage).demotedPages, 1U);
    EXPECT_EQ(testDeviceLevelMoves(storage).promotedPages, 1U);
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
    auto const tr = KvCache::transferBlocks({writer.get()}, {lowered}, f.at(Lv::kGpuLo)).front();
    EXPECT_EQ(tr.moved, lowered);
    EXPECT_FALSE(tr.retry);
    writer->close();
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, 0, gpuLo, gpuLo, gpuLo, gpuLo}));

    f.pressure(kHotLevel);
    f.pressure(f.at(Lv::kGpuLo));
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{hostHi, hostHi, hostLo, hostLo, hostLo, hostLo}));
    for (int block = 0; block < kBlocks; ++block)
    {
        EXPECT_TRUE(f.storedPageIsIntact(sequence, block)) << block;
    }
    EXPECT_EQ(f.ops(), (Ops{4, 6, 0}));

    auto const before = f.ops();
    auto reader = f.read(sequence);
    EXPECT_EQ(f.levelsOf(sequence), (std::vector<int>{0, 0, gpuLo, gpuLo, gpuLo, gpuLo}));
    EXPECT_EQ(f.opsSince(before), (Ops{4, 0, 2})) << "unpack the high pages, copy the low pages";
    EXPECT_EQ(f.codec->encodedPages, 4U);
    EXPECT_EQ(f.codec->decodedPages, 0U);
    auto const inPlace = reader->getLevelPageIndices(f.at(Lv::kGpuLo), lifeCycle);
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
    EXPECT_EQ(testDeviceLevelMoves(storage).demotedPages, 4U);
    EXPECT_EQ(testDeviceLevelMoves(storage).promotedPages, 0U);
    reader->close();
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
    { return f.storage->diagnosticMovedPageCount(src, dst, lifeCycle, cause); };
    Sequence first;
    f.write(first, 1, 6)->close();
    // Pressure on level 0: gpu.lo takes what it has room for, the rest passes on to the host in the same call. The
    // matrix has no entry gpu.hi -> host.lo: those pages fell through a full level of their chain, encoded once.
    f.pressure(kHotLevel);
    uint64_t const intoGpuLo = static_cast<uint64_t>(std::min(lowSlots, 6));
    EXPECT_EQ(moved(kHotLevel, gpuLo, MoveCause::kEvict), intoGpuLo);
    EXPECT_EQ(moved(kHotLevel, hostLo, MoveCause::kFallThrough), 6U - intoGpuLo);
    EXPECT_EQ(moved(kHotLevel, hostLo, MoveCause::kEvict), 0U);
    EXPECT_EQ(testOpPages(*f.storage, LevelConversion::kEncode), 6U);
    EXPECT_EQ(testOpPages(*f.storage, LevelConversion::kRawCopy), 0U);
    f.pressure(gpuLo);
    EXPECT_EQ(moved(gpuLo, hostLo, MoveCause::kEvict), intoGpuLo);
    EXPECT_EQ(f.levelsOf(first), std::vector<int>(6, hostLo.value()));
    // A running request fills gpu.lo except for two slots.
    Sequence other;
    auto second = f.write(other, 2, lowSlots - 2);
    std::vector<int> all;
    for (int block = 0; block < lowSlots - 2; ++block)
    {
        all.push_back(block);
    }
    EXPECT_EQ(movedInts(transfer({second.get()}, {all}, gpuLo).front()), all);
    EXPECT_EQ(f.freeSlots(gpuLo), 2);
    // A reader of the first two blocks of the first prompt: two pages return to gpu.lo by a plain copy.
    std::vector<TokenIdExt> const prefix(first.tokens.begin(), first.tokens.begin() + 2 * f.manager->tokensPerBlock());
    auto reader = f.manager->createKvCache({}, toSpan(prefix), f.nextRequestId++);
    ASSERT_TRUE(reader->resume(f.cuStream()));
    EXPECT_EQ(moved(hostLo, gpuLo, MoveCause::kRestore), 2U);
    EXPECT_EQ(moved(hostLo, kHotLevel, MoveCause::kRestore), 0U);
    EXPECT_EQ(f.freeSlots(gpuLo), 0);
    // A reader of the whole prompt: gpu.lo has no room for the other four and every page there is being read.
    // The resume fails; nothing is decoded into level 0 and no counter moves.
    auto whole = f.manager->createKvCache({}, toSpan(first.tokens), f.nextRequestId++);
    EXPECT_FALSE(whole->resume(f.cuStream()));
    EXPECT_EQ(moved(hostLo, gpuLo, MoveCause::kRestore), 2U);
    EXPECT_EQ(moved(hostLo, kHotLevel, MoveCause::kRestore), 0U);
    EXPECT_EQ(f.codec->decodedPages, 0U);
    EXPECT_EQ(moved(kHotLevel, gpuLo, MoveCause::kTransfer), static_cast<uint64_t>(lowSlots - 2));
    whole->close();
    reader->close();
    second->close();
    // Everything down the chain; at its end the pages nobody holds are dropped.
    EXPECT_EQ(f.storage->diagnosticDroppedPageCount(hostLo, lifeCycle), 0U);
    f.pressure(kHotLevel);
    f.pressure(gpuLo);
    f.pressure(hostLo);
    EXPECT_EQ(f.storage->diagnosticDroppedPageCount(hostLo, lifeCycle), static_cast<uint64_t>(6 + lowSlots - 2));
    EXPECT_EQ(f.storage->diagnosticDroppedPageCount(kHotLevel, lifeCycle), 0U);
    EXPECT_EQ(f.levelsOf(first), std::vector<int>(6, -1));
}

TEST(KvCacheManagerV2LevelTableTest, MultiFormatThreeGpuLevelsReadInPlaceSimultaneously)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // 3 virtual levels on GPU simultaneously: native (fmt 0) + 1/2 codec (fmt 1) + 1/4 codec (fmt 2).
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.cacheTiers = {
        GpuCacheTierConfig{.quota = kLevelQuota, .transfer = {1, 2}},
        GpuCacheTierConfig{.quota = kLevelQuota, .codecIndex = 0, .evict = {3}},
        GpuCacheTierConfig{.quota = kLevelQuota, .codecIndex = 1, .evict = {4}},
        HostCacheTierConfig{.quota = kLevelQuota, .codecIndex = 0, .restore = {1}},
        HostCacheTierConfig{.quota = kLevelQuota, .codecIndex = 1, .restore = {2}},
    };
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", kPageBytes, std::nullopt});
    config.layers.emplace_back(std::move(layer));

    auto codec1 = std::make_unique<HalvingColdPageCodec>(2, 0xEE);
    auto* codec1Ptr = codec1.get();
    auto codec2 = std::make_unique<HalvingColdPageCodec>(4, 0xCC);
    auto* codec2Ptr = codec2.get();
    std::vector<std::unique_ptr<IKvCacheColdPageCodec>> codecs;
    codecs.push_back(std::move(codec1));
    codecs.push_back(std::move(codec2));

    auto manager = std::make_shared<KvCacheManager>(config, nullptr, std::move(codecs));
    auto const& storage = manager->storage();
    ASSERT_EQ(storage.readInPlaceLevels(), (std::vector<CacheLevel>{CacheLevel{1}, CacheLevel{2}}));
    EXPECT_TRUE(storage.isReadInPlaceLevel(CacheLevel{1}));
    EXPECT_TRUE(storage.isReadInPlaceLevel(CacheLevel{2}));
    EXPECT_EQ(storage.cacheFormat(CacheLevel{0}), 0);
    EXPECT_EQ(storage.cacheFormat(CacheLevel{1}), 1);
    EXPECT_EQ(storage.cacheFormat(CacheLevel{2}), 2);

    // Create a 3-block sequence: keep block 0 in gpu fmt0, move block 1 -> gpu fmt1, block 2 -> gpu fmt2.
    std::vector<TokenIdExt> seq;
    for (int i = 0; i < 3 * config.tokensPerBlock; ++i)
    {
        seq.emplace_back(TokenId{7000 + i});
    }
    CUstream stream = nullptr;
    auto cache = manager->createKvCache({}, {}, RequestIdType{1});
    ASSERT_TRUE(cache->resume(stream));
    ASSERT_TRUE(cache->resize(static_cast<int>(seq.size()), static_cast<int>(seq.size())));
    cache->commit(toSpan(seq));
    ASSERT_EQ(cache->numCommittedTokens(), static_cast<int>(seq.size()));

    std::vector<KvCache*> const oneCache{cache.get()};
    auto const res1 = KvCache::transferBlocks(oneCache, {{BlockOrdinal{1}}}, CacheLevel{1});
    auto const res2 = KvCache::transferBlocks(oneCache, {{BlockOrdinal{2}}}, CacheLevel{2});
    ASSERT_EQ(movedInts(res1[0]), (std::vector<int>{1}));
    ASSERT_FALSE(res1[0].retry);
    ASSERT_EQ(movedInts(res2[0]), (std::vector<int>{2}));
    ASSERT_FALSE(res2[0].retry);
    EXPECT_EQ(codec1Ptr->encodedPages, 1U);
    EXPECT_EQ(codec2Ptr->encodedPages, 1U);
    EXPECT_EQ(codec1Ptr->decodedPages, 0U);
    EXPECT_EQ(codec2Ptr->decodedPages, 0U);

    // Verify per-level page index tables: each block appears in its own GPU level ONLY!
    auto const idx0 = cache->getAggregatedPageIndices(LayerGroupId{0});
    auto const idx1 = cache->getLevelPageIndices(CacheLevel{1}, LayerGroupId{0});
    auto const idx2 = cache->getLevelPageIndices(CacheLevel{2}, LayerGroupId{0});
    ASSERT_EQ(idx0.size(), 3U);
    EXPECT_NE(idx0[0], kBadPageIndex.value());
    EXPECT_EQ(idx0[1], kBadPageIndex.value());
    EXPECT_EQ(idx0[2], kBadPageIndex.value());
    EXPECT_EQ(idx1[0], kBadPageIndex.value());
    EXPECT_NE(idx1[1], kBadPageIndex.value());
    EXPECT_EQ(idx1[2], kBadPageIndex.value());
    EXPECT_EQ(idx2[0], kBadPageIndex.value());
    EXPECT_EQ(idx2[1], kBadPageIndex.value());
    EXPECT_NE(idx2[2], kBadPageIndex.value());

    // Suspend & resume: all 3 blocks stay locked in their respective GPU formats with ZERO decodes!
    cache->suspend();
    ASSERT_TRUE(cache->resume(stream));
    auto const info = cache->pageInfo(LayerGroupId{0});
    EXPECT_EQ(info[0].level, 0);
    EXPECT_EQ(info[1].level, 1);
    EXPECT_EQ(info[2].level, 2);
    EXPECT_EQ(codec1Ptr->decodedPages, 0U);
    EXPECT_EQ(codec2Ptr->decodedPages, 0U);
    cache->close();
    manager->shutdown();
}

TEST(KvCacheManagerV2LevelTableTest, ThreeWayCascadingTranscodeLevel0To1To2)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Genuine 3-way cascading mixed precision: level 0 (native) -> level 1 (1/2 codec) -> level 2 (1/4 codec).
    // No direct 0 -> 2 edge exists: moving 1 -> 2 runs composed kTranscode (decode fmt1 -> scratch -> encode fmt2).
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.cacheTiers = {
        GpuCacheTierConfig{.quota = kLevelQuota, .transfer = {1}},
        GpuCacheTierConfig{.quota = kLevelQuota, .codecIndex = 0, .transfer = {2}},
        GpuCacheTierConfig{.quota = kLevelQuota, .codecIndex = 1},
    };
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", kPageBytes, std::nullopt});
    config.layers.emplace_back(std::move(layer));

    auto codec1 = std::make_unique<HalvingColdPageCodec>(2, 0xEE);
    auto* codec1Ptr = codec1.get();
    auto codec2 = std::make_unique<HalvingColdPageCodec>(4, 0xCC);
    auto* codec2Ptr = codec2.get();
    std::vector<std::unique_ptr<IKvCacheColdPageCodec>> codecs;
    codecs.push_back(std::move(codec1));
    codecs.push_back(std::move(codec2));

    auto manager = std::make_shared<KvCacheManager>(config, nullptr, std::move(codecs));
    auto const& storage = manager->storage();
    ASSERT_TRUE(storage.transitionMatrix().hasCrossFormatTransition());

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto* cuStream = reinterpret_cast<CUstream>(stream);

    std::vector<TokenIdExt> seq;
    for (int i = 0; i < 2 * config.tokensPerBlock; ++i)
    {
        seq.emplace_back(TokenId{9000 + i});
    }
    auto cache = manager->createKvCache({}, {}, RequestIdType{1});
    ASSERT_TRUE(cache->resume(cuStream));
    ASSERT_TRUE(cache->resize(static_cast<int>(seq.size()), static_cast<int>(seq.size())));

    // Paint block 0 (0x42) and block 1 (0x63) at level 0 so distinct slot IDs & patterns are verified end-to-end.
    auto const hotIdx = cache->getBasePageIndices(LayerGroupId{0});
    ASSERT_NE(hotIdx[0], kBadPageIndex.value());
    ASSERT_NE(hotIdx[1], kBadPageIndex.value());
    auto const hotPg = storage.getPoolGroupIndex(kHotLevel, LifeCycleId{0});
    auto const addrHot0 = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotPg, SlotId{hotIdx[0]}, PoolIndex{0}));
    auto const addrHot1 = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotPg, SlotId{hotIdx[1]}, PoolIndex{0}));
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(addrHot0), 0x42, kPageBytes, stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(addrHot1), 0x63, kPageBytes, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cache->commit(toSpan(seq));

    // Hop 1: level 0 -> level 1 (kEncode via codec 0) for BOTH blocks (distinct slot IDs).
    auto const r1 = KvCache::transferBlocks({cache.get()}, {{BlockOrdinal{0}, BlockOrdinal{1}}}, CacheLevel{1});
    ASSERT_EQ(movedInts(r1[0]), (std::vector<int>{0, 1}));
    EXPECT_EQ(codec1Ptr->encodedPages, 2U);
    EXPECT_EQ(codec1Ptr->decodedPages, 0U);
    EXPECT_EQ(codec2Ptr->encodedPages, 0U);

    // Hop 2: level 1 -> level 2 (kTranscode: decode codec 0 -> level-0 scratch -> encode codec 1) for BOTH blocks.
    auto const r2 = KvCache::transferBlocks({cache.get()}, {{BlockOrdinal{0}, BlockOrdinal{1}}}, CacheLevel{2});
    ASSERT_EQ(movedInts(r2[0]), (std::vector<int>{0, 1}));
    EXPECT_FALSE(r2[0].retry);
    EXPECT_EQ(codec1Ptr->decodedPages, 2U);
    EXPECT_EQ(codec2Ptr->encodedPages, 2U);
    EXPECT_EQ(testOpPages(storage, LevelConversion::kTranscode), 2U);

    // Both blocks reside ONLY at level 2 with distinct slot IDs and preserve exact 0x42 / 0x63 bytes.
    auto const idx2 = cache->getLevelPageIndices(CacheLevel{2}, LayerGroupId{0});
    ASSERT_NE(idx2[0], kBadPageIndex.value());
    ASSERT_NE(idx2[1], kBadPageIndex.value());
    ASSERT_NE(idx2[0], idx2[1]);
    EXPECT_EQ(cache->getBasePageIndices(LayerGroupId{0})[0], kBadPageIndex.value());
    EXPECT_EQ(cache->getBasePageIndices(LayerGroupId{0})[1], kBadPageIndex.value());
    EXPECT_EQ(cache->getLevelPageIndices(CacheLevel{1}, LayerGroupId{0})[0], kBadPageIndex.value());
    EXPECT_EQ(cache->getLevelPageIndices(CacheLevel{1}, LayerGroupId{0})[1], kBadPageIndex.value());
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    auto const pg2 = storage.getPoolGroupIndex(CacheLevel{2}, LifeCycleId{0});
    size_t const bytes2 = storage.slotSize(CacheLevel{2}, pg2).at(PoolIndex{0});
    ASSERT_EQ(bytes2, kPageBytes / 4);
    for (auto const [blk, pat] : std::array<std::pair<int, uint8_t>, 2>{{{0, 0x42}, {1, 0x63}}})
    {
        auto const a = std::get<MemAddress>(storage.slotAddress(CacheLevel{2}, pg2, SlotId{idx2[blk]}, PoolIndex{0}));
        std::vector<uint8_t> hostBuf(bytes2, 0);
        ASSERT_EQ(
            cudaMemcpy(hostBuf.data(), reinterpret_cast<void const*>(a), bytes2, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_TRUE(std::all_of(hostBuf.begin(), hostBuf.end(), [pat](uint8_t b) { return b == pat; }))
            << "transcoded block " << blk;
    }

    auto const info = cache->pageInfo(LayerGroupId{0});
    EXPECT_EQ(info[0].level, 2);
    EXPECT_EQ(info[0].restoreLevel, 2);
    EXPECT_EQ(info[1].level, 2);
    EXPECT_EQ(info[1].restoreLevel, 2);

    // Mooncake / external-connector compatibility: coldPageCodec() stays valid on multi-codec configs.
    EXPECT_EQ(manager->coldPageCodec().queryColdPageBytes(LayerGroupId{0}), kPageBytes / 2);

    cache->close();
    manager->shutdown();
    cudaStreamDestroy(stream);
}

TEST(KvCacheManagerV2LevelTableTest, BeamExpansionRefusesUncommittedIncomingCompressedPages)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.enablePartialCommit = false;
    config.cacheTiers = {
        GpuCacheTierConfig{.quota = kLevelQuota, .transfer = {1}},
        GpuCacheTierConfig{.quota = kLevelQuota, .codecIndex = 0},
    };
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", kPageBytes, std::nullopt});
    config.layers.emplace_back(std::move(layer));

    auto manager = std::make_shared<KvCacheManager>(config, nullptr, std::make_unique<HalvingColdPageCodec>());
    // Verify GPU-only explicit config also keeps coldPageCodec() valid and non-null.
    EXPECT_EQ(manager->coldPageCodec().queryColdPageBytes(LayerGroupId{0}), kPageBytes / 2);

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto cache = manager->createKvCache({}, {}, RequestIdType{1}, {}, std::nullopt);
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(cache->resize(8, 8, false, {{BlockOrdinal{0}, BlockOrdinal{1}}}, CacheLevel{1}));
    // Expanding beam_width while uncommitted incoming pages live at compressed GPU level 1 must be refused.
    EXPECT_THROW(cache->setBeamWidth(BeamIndex{2}), LogicError);
    cache->close();
    manager->shutdown();
    cudaStreamDestroy(stream);
}

TEST(KvCacheManagerV2LevelTableTest, CustomDirectEdgeTransferGpu1ToGpu2)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.cacheTiers = {
        GpuCacheTierConfig{.quota = kLevelQuota, .transfer = {1}},
        GpuCacheTierConfig{.quota = kLevelQuota, .codecIndex = 0, .transfer = {2}},
        GpuCacheTierConfig{.quota = kLevelQuota, .codecIndex = 1},
    };
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", kPageBytes, std::nullopt});
    config.layers.emplace_back(std::move(layer));

    auto codec1 = std::make_unique<HalvingColdPageCodec>(2, 0xEE);
    auto* codec1Ptr = codec1.get();
    auto codec2 = std::make_unique<HalvingColdPageCodec>(4, 0xCC);
    auto* codec2Ptr = codec2.get();
    std::vector<std::unique_ptr<IKvCacheColdPageCodec>> codecs;
    codecs.push_back(std::move(codec1));
    codecs.push_back(std::move(codec2));

    auto manager = std::make_shared<KvCacheManager>(config, nullptr, std::move(codecs));
    auto& storage = manager->storage();
    // Register a direct GPU 1 -> GPU 2 function object that runs directly without touching level 0 or either codec!
    size_t customCalls = 0;
    storage.registerTransitionTransfer(CacheLevel{1}, CacheLevel{2},
        [&storage, &customCalls](LayerGroupId lg, PageIndexPair const* pairs, size_t n, CUstream s)
        {
            customCalls += n;
            auto const pg1 = storage.getPoolGroupIndex(CacheLevel{1}, lg);
            auto const pg2 = storage.getPoolGroupIndex(CacheLevel{2}, lg);
            size_t const bytes2 = storage.slotSize(CacheLevel{2}, pg2).at(PoolIndex{0});
            for (size_t i = 0; i < n; ++i)
            {
                auto const srcAddr
                    = std::get<MemAddress>(storage.slotAddress(CacheLevel{1}, pg1, SlotId{pairs[i].src}, PoolIndex{0}));
                auto const dstAddr
                    = std::get<MemAddress>(storage.slotAddress(CacheLevel{2}, pg2, SlotId{pairs[i].dst}, PoolIndex{0}));
                ASSERT_EQ(cudaMemcpyAsync(reinterpret_cast<void*>(dstAddr), reinterpret_cast<void const*>(srcAddr),
                              bytes2, cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(s)),
                    cudaSuccess);
            }
        });

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    std::vector<TokenIdExt> seq;
    for (int i = 0; i < config.tokensPerBlock; ++i)
        seq.emplace_back(TokenId{7700 + i});

    auto cache = manager->createKvCache({}, {}, RequestIdType{1});
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(cache->resize(config.tokensPerBlock, config.tokensPerBlock));
    int const hotSlot = cache->getBasePageIndices(LayerGroupId{0})[0];
    auto const hotPg = storage.getPoolGroupIndex(kHotLevel, LifeCycleId{0});
    auto const hotAddr = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotPg, SlotId{hotSlot}, PoolIndex{0}));
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(hotAddr), 0x5A, kPageBytes, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cache->commit(toSpan(seq));

    ASSERT_EQ(movedInts(KvCache::transferBlocks({cache.get()}, {{BlockOrdinal{0}}}, CacheLevel{1})[0]),
        (std::vector<int>{0}));
    EXPECT_EQ(codec1Ptr->encodedPages, 1U);

    // Move 1 -> 2 executes our custom direct edge handler: ZERO decode on codec 0, ZERO encode on codec 1!
    ASSERT_EQ(movedInts(KvCache::transferBlocks({cache.get()}, {{BlockOrdinal{0}}}, CacheLevel{2})[0]),
        (std::vector<int>{0}));
    EXPECT_EQ(customCalls, 1U);
    EXPECT_EQ(codec1Ptr->decodedPages, 0U);
    EXPECT_EQ(codec2Ptr->encodedPages, 0U);

    int const slot2 = cache->getLevelPageIndices(CacheLevel{2}, LayerGroupId{0})[0];
    ASSERT_NE(slot2, kBadPageIndex.value());
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    auto const pg2 = storage.getPoolGroupIndex(CacheLevel{2}, LifeCycleId{0});
    size_t const bytes2 = storage.slotSize(CacheLevel{2}, pg2).at(PoolIndex{0});
    auto const addr2 = std::get<MemAddress>(storage.slotAddress(CacheLevel{2}, pg2, SlotId{slot2}, PoolIndex{0}));
    std::vector<uint8_t> buf(bytes2, 0);
    ASSERT_EQ(
        cudaMemcpy(buf.data(), reinterpret_cast<void const*>(addr2), bytes2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::all_of(buf.begin(), buf.end(), [](uint8_t b) { return b == 0x5A; }));

    cache->close();
    manager->shutdown();
    cudaStreamDestroy(stream);
}

TEST(KvCacheManagerV2LevelTableTest, SharedPrefixUsesBeamZeroPageIndices)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Verify getLevelPageIndices() resolves shared prefix blocks against beam 0 (matching pageInfo()) and checks
    // beamIdx < mBeamWidth.
    auto cfg = makeExplicitTieredConfig(4,
        {
            GpuCacheTierConfig{.quota = 8 * kPageBytes, .transfer = {1}},
            GpuCacheTierConfig{.quota = 8 * (kPageBytes / 2), .codecIndex = 0},
        });
    cfg.enablePartialCommit = false;
    auto manager = std::make_shared<KvCacheManager>(cfg, nullptr, std::make_unique<HalvingColdPageCodec>(2));
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto const prompt = makeTokenVec(1, 8);
    auto cache = manager->createKvCache({}, {}, RequestIdType{1}, {}, std::nullopt);
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(cache->resize(8, 8));
    cache->commit(toSpan(prompt));
    auto moved = KvCache::transferBlocks({cache.get()}, {{BlockOrdinal{0}}}, CacheLevel{1});
    ASSERT_EQ(moved.size(), 1U);
    ASSERT_EQ(moved[0].moved, std::vector<BlockOrdinal>{BlockOrdinal{0}});

    cache->setBeamWidth(BeamIndex{2});
    ASSERT_TRUE(cache->resize(12, 8));
    auto const b0Lv1 = cache->getLevelPageIndices(CacheLevel{1}, LayerGroupId{0}, BeamIndex{0});
    auto const b1Lv1 = cache->getLevelPageIndices(CacheLevel{1}, LayerGroupId{0}, BeamIndex{1});
    auto const b1Info = cache->pageInfo(LayerGroupId{0}, BeamIndex{1});
    ASSERT_GE(b0Lv1.size(), 2U);
    ASSERT_EQ(b0Lv1.size(), b1Lv1.size());
    EXPECT_GE(b0Lv1[0], 0);
    EXPECT_EQ(b1Lv1[0], b0Lv1[0]);
    EXPECT_EQ(b1Lv1[0], b1Info[0].slot);
    EXPECT_THROW((void) cache->getLevelPageIndices(CacheLevel{1}, LayerGroupId{0}, BeamIndex{2}), std::out_of_range);

    cache->close();
    manager->shutdown();
    cudaStreamDestroy(stream);
}

TEST(KvCacheManagerV2LevelTableTest, RecomputedNativePageUpgradesEncodedGpuLevelOnCommit)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Request A commits block 0 and demotes it to gpu.lo; Request B recomputes block 0 in native gpu.hi and commits
    // while A is still active on gpu.lo. The radix tree must upgrade to native gpu.hi for future Request C while A
    // safely keeps its gpu.lo reference.
    auto cfg = makeExplicitTieredConfig(4,
        {
            GpuCacheTierConfig{.quota = 8 * kPageBytes, .transfer = {1}},
            GpuCacheTierConfig{.quota = 8 * (kPageBytes / 2), .codecIndex = 0},
        });
    cfg.enablePartialCommit = false;
    auto manager = std::make_shared<KvCacheManager>(cfg, nullptr, std::make_unique<HalvingColdPageCodec>(2));
    auto& storage = manager->storage();
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto const tokens = makeTokenVec(500, 4);
    auto cacheA = manager->createKvCache({}, {}, RequestIdType{1});
    auto cacheB = manager->createKvCache({}, {}, RequestIdType{2});
    ASSERT_TRUE(cacheA->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(cacheB->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(cacheA->resize(4, 4));
    ASSERT_TRUE(cacheB->resize(4, 4));

    auto const hotPg = storage.getPoolGroupIndex(kHotLevel, LifeCycleId{0});
    int const slotA = cacheA->getBasePageIndices(LayerGroupId{0})[0];
    int const slotB = cacheB->getBasePageIndices(LayerGroupId{0})[0];
    auto const addrA = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotPg, SlotId{slotA}, PoolIndex{0}));
    auto const addrB = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotPg, SlotId{slotB}, PoolIndex{0}));
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(addrA), 0x11, kPageBytes, stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(addrB), 0xBB, kPageBytes, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    // A commits block 0 and moves it to gpu.lo.
    cacheA->commit(toSpan(tokens));
    auto moved = KvCache::transferBlocks({cacheA.get()}, {{BlockOrdinal{0}}}, CacheLevel{1});
    ASSERT_EQ(moved.size(), 1U);
    ASSERT_EQ(moved[0].moved, std::vector<BlockOrdinal>{BlockOrdinal{0}});
    ASSERT_EQ(cacheA->pageInfo(LayerGroupId{0})[0].level, 1);

    // B commits its recomputed native gpu.hi block 0 while A still holds gpu.lo.
    cacheB->commit(toSpan(tokens));
    auto const infoA = cacheA->pageInfo(LayerGroupId{0});
    auto const infoB = cacheB->pageInfo(LayerGroupId{0});
    EXPECT_TRUE(infoA[0].committed);
    EXPECT_TRUE(infoA[0].full);
    EXPECT_EQ(infoA[0].level, 1);
    EXPECT_EQ(infoA[0].restoreLevel, 1);
    EXPECT_EQ(infoB[0].level, 0);

    // T1: Detached encoded reader A must survive repeated suspend()/resume() without LogicError or debug poison.
    for (int iter = 0; iter < 10; ++iter)
    {
        cacheA->suspend();
        ASSERT_TRUE(cacheA->resume(reinterpret_cast<CUstream>(stream)));
        auto const postResumeA = cacheA->pageInfo(LayerGroupId{0});
        ASSERT_EQ(postResumeA.size(), 1U);
        EXPECT_EQ(postResumeA[0].level, 1);
        EXPECT_EQ(postResumeA[0].restoreLevel, 1);
    }

    // A new Request C matching the same tokens must receive the upgraded native gpu.hi copy (0xBB).
    auto cacheC = manager->createKvCache({}, toSpan(tokens), RequestIdType{3});
    ASSERT_TRUE(cacheC->resume(reinterpret_cast<CUstream>(stream)));
    auto const infoC = cacheC->pageInfo(LayerGroupId{0});
    ASSERT_EQ(infoC.size(), 1U);
    EXPECT_EQ(infoC[0].level, 0);
    int const slotC = cacheC->getBasePageIndices(LayerGroupId{0})[0];
    auto const addrC = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotPg, SlotId{slotC}, PoolIndex{0}));
    std::vector<uint8_t> bytesC(kPageBytes, 0);
    ASSERT_EQ(cudaMemcpy(bytesC.data(), reinterpret_cast<void const*>(addrC), kPageBytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_TRUE(std::all_of(bytesC.begin(), bytesC.end(), [](uint8_t b) { return b == 0xBB; }));

    cacheC->close();
    cacheB->close();
    cacheA->close();
    auto const hotStats = manager->getStorageStatistics(kHotLevel);
    auto const loStats = manager->getStorageStatistics(CacheLevel{1});
    EXPECT_EQ(
        hotStats[PoolGroupIndex{0}].free + hotStats[PoolGroupIndex{0}].evictable, hotStats[PoolGroupIndex{0}].total);
    EXPECT_EQ(loStats[PoolGroupIndex{0}].free + loStats[PoolGroupIndex{0}].evictable, loStats[PoolGroupIndex{0}].total);

    manager->shutdown();
    cudaStreamDestroy(stream);
}

TEST(KvCacheManagerV2LevelTableTest, UpgradeEvictionQueuedEncodedPageSurvivesHostEvictionAndResume)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // T2: Request A demotes block 0 to gpu.lo and suspends (page is queued for eviction into host.lo).
    // Request B recomputes block 0 in native gpu.hi and commits (upgrading radix tree).
    // Request C fills gpu.lo to trigger eviction to host.lo, then A resumes cleanly and D sees B's native gpu.hi.
    auto cfg = makeExplicitTieredConfig(4,
        {
            GpuCacheTierConfig{.quota = 8 * kPageBytes, .transfer = {1}},
            GpuCacheTierConfig{.quota = 2 * (kPageBytes / 2), .codecIndex = 0, .evict = {2}},
            HostCacheTierConfig{.quota = 8 * (kPageBytes / 2), .codecIndex = 0, .restore = {1}},
        });
    cfg.enablePartialCommit = false;
    auto manager = std::make_shared<KvCacheManager>(cfg, nullptr, std::make_unique<HalvingColdPageCodec>(2));
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto const tokens = makeTokenVec(900, 4);
    auto cacheA = manager->createKvCache({}, {}, RequestIdType{1});
    auto cacheB = manager->createKvCache({}, {}, RequestIdType{2});
    ASSERT_TRUE(cacheA->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(cacheB->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(cacheA->resize(4, 4));
    ASSERT_TRUE(cacheB->resize(4, 4));

    cacheA->commit(toSpan(tokens));
    ASSERT_EQ(KvCache::transferBlocks({cacheA.get()}, {{BlockOrdinal{0}}}, CacheLevel{1})[0].moved,
        (std::vector<BlockOrdinal>{BlockOrdinal{0}}));
    cacheA->suspend();
    ASSERT_TRUE(cacheA->pageInfo(LayerGroupId{0})[0].queued);

    // B upgrades block 0 in radix tree while A's detached gpu.lo copy was queued for eviction.
    cacheB->commit(toSpan(tokens));
    EXPECT_EQ(cacheB->pageInfo(LayerGroupId{0})[0].level, 0);

    // C fills every gpu.lo slot, forcing A's suspended detached gpu.lo page out to host.lo.
    int const loTotal = static_cast<int>(manager->getStorageStatistics(CacheLevel{1})[PoolGroupIndex{0}].total);
    ASSERT_GE(loTotal, 2);
    auto const tokensC = makeTokenVec(1200, loTotal * 4);
    auto cacheC = manager->createKvCache({}, {}, RequestIdType{3});
    ASSERT_TRUE(cacheC->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(cacheC->resize(loTotal * 4, loTotal * 4));
    cacheC->commit(toSpan(tokensC));
    std::vector<BlockOrdinal> cBlocks;
    cBlocks.reserve(static_cast<size_t>(loTotal));
    for (int i = 0; i < loTotal; ++i)
    {
        cBlocks.emplace_back(i);
    }
    ASSERT_EQ(KvCache::transferBlocks({cacheC.get()}, {cBlocks}, CacheLevel{1})[0].moved.size(),
        static_cast<size_t>(loTotal));
    EXPECT_EQ(cacheA->pageInfo(LayerGroupId{0})[0].level, 2);
    EXPECT_EQ(cacheA->pageInfo(LayerGroupId{0})[0].restoreLevel, 1);

    // Release C so gpu.lo has room, then A must resume cleanly from host.lo -> gpu.lo!
    cacheC->close();
    ASSERT_TRUE(cacheA->resume(reinterpret_cast<CUstream>(stream)));
    EXPECT_EQ(cacheA->pageInfo(LayerGroupId{0})[0].level, 1);

    // New Request D matching tokens must still see B's upgraded native gpu.hi page.
    auto cacheD = manager->createKvCache({}, toSpan(tokens), RequestIdType{4});
    ASSERT_TRUE(cacheD->resume(reinterpret_cast<CUstream>(stream)));
    EXPECT_EQ(cacheD->pageInfo(LayerGroupId{0})[0].level, 0);

    cacheD->close();
    cacheB->close();
    cacheA->close();
    for (int lvl = 0; lvl < 3; ++lvl)
    {
        auto const st = manager->getStorageStatistics(CacheLevel{lvl});
        EXPECT_EQ(st[PoolGroupIndex{0}].free + st[PoolGroupIndex{0}].evictable, st[PoolGroupIndex{0}].total);
    }

    // H4: Close a suspended request directly while its upgraded gpu.lo page is detached and queued for eviction ->
    // its old gpu.lo slot must return to `free` (not stay stranded in `evictable`), while B stays reusable at gpu.hi.
    auto const tokens2 = makeTokenVec(2400, 4);
    auto cacheA2 = manager->createKvCache({}, {}, RequestIdType{5});
    auto cacheB2 = manager->createKvCache({}, {}, RequestIdType{6});
    ASSERT_TRUE(cacheA2->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(cacheB2->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(cacheA2->resize(4, 4));
    ASSERT_TRUE(cacheB2->resize(4, 4));
    cacheA2->commit(toSpan(tokens2));
    ASSERT_EQ(KvCache::transferBlocks({cacheA2.get()}, {{BlockOrdinal{0}}}, CacheLevel{1})[0].moved.size(), 1U);
    cacheA2->suspend();
    ASSERT_TRUE(cacheA2->pageInfo(LayerGroupId{0})[0].queued);
    auto const loBeforeUpgrade = manager->getStorageStatistics(CacheLevel{1})[PoolGroupIndex{0}];
    cacheB2->commit(toSpan(tokens2));
    // Close A2 immediately without resuming it -> detached queued gpu.lo page must be excluded and freed!
    cacheA2->close();
    auto const loAfterClose = manager->getStorageStatistics(CacheLevel{1})[PoolGroupIndex{0}];
    EXPECT_EQ(loAfterClose.free, loBeforeUpgrade.free + 1);
    EXPECT_EQ(loAfterClose.evictable, loBeforeUpgrade.evictable - 1);
    auto cacheC2 = manager->createKvCache({}, toSpan(tokens2), RequestIdType{7});
    ASSERT_TRUE(cacheC2->resume(reinterpret_cast<CUstream>(stream)));
    EXPECT_EQ(cacheC2->pageInfo(LayerGroupId{0})[0].level, 0);
    cacheC2->close();
    cacheB2->close();

    manager->shutdown();
    cudaStreamDestroy(stream);
}

} // namespace
