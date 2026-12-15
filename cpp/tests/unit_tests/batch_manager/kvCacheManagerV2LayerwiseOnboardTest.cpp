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

// Layer-wise host->GPU onboarding (StorageManager::setLayerwiseOnboard): deferral, flush ordering, the per-layer
// events, eviction of a page whose copy is pending, and resume after a suspend.
//
// Every test seeds a prompt whose page bytes are known, pushes it to the host tier, poisons the free GPU slots, and
// reads it back. A deferred copy that never ran, ran too late or copied the wrong range leaves poison behind.

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/blockRadixTree.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/coldPageCodec.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storageManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/funcGuard.h"
#include "tensorrt_llm/common/tllmException.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;
using tensorrt_llm::common::TllmException;

constexpr int kTokensPerBlock = 4;
constexpr int kNumLayers = 4;
constexpr uint8_t kPoison = 0xEE;

//! The default codec, with a log of the range decodes and a count of the whole-page decodes.
class LoggingCodec final : public IKvCacheColdPageCodec
{
public:
    struct Range
    {
        PoolIndex pool;
        size_t offset;
        size_t numBytes;
        size_t numPages;
    };

    bool configure(PoolGroupDesc const* gpuDescs, PoolGroupIndex numGpuDescs) noexcept override
    {
        return mInner->configure(gpuDescs, numGpuDescs);
    }

    size_t queryColdPageBytes(LayerGroupId layerGroupId) const noexcept override
    {
        return mInner->queryColdPageBytes(layerGroupId);
    }

    LayerGroupId getBatchingLayerGroupId(LayerGroupId layerGroupId) const noexcept override
    {
        return mInner->getBatchingLayerGroupId(layerGroupId);
    }

    PageIndexLocation queryPageIndexLocation(LayerGroupId layerGroupId) const noexcept override
    {
        return mInner->queryPageIndexLocation(layerGroupId);
    }

    bool encode(LayerGroupId layerGroupId, void* dstBasePtr, PageIndexPair const* pageIndices, size_t numBasePages,
        cudaStream_t stream) noexcept override
    {
        return mInner->encode(layerGroupId, dstBasePtr, pageIndices, numBasePages, stream);
    }

    bool decode(LayerGroupId layerGroupId, void const* srcBasePtr, PageIndexPair const* pageIndices,
        size_t numBasePages, cudaStream_t stream) noexcept override
    {
        mDecodes.fetch_add(1);
        return mInner->decode(layerGroupId, srcBasePtr, pageIndices, numBasePages, stream);
    }

    bool decodeRange(LayerGroupId layerGroupId, void const* srcBasePtr, PageIndexPair const* pageIndices,
        size_t numBasePages, PoolIndex poolIndex, size_t hotOffset, size_t numBytes,
        cudaStream_t stream) noexcept override
    {
        if (numBasePages > 0)
        {
            ranges.push_back(Range{poolIndex, hotOffset, numBytes, numBasePages});
        }
        return mInner->decodeRange(
            layerGroupId, srcBasePtr, pageIndices, numBasePages, poolIndex, hotOffset, numBytes, stream);
    }

    [[nodiscard]] int decodes() const noexcept
    {
        return mDecodes.load();
    }

    std::vector<Range> ranges;

private:
    std::unique_ptr<IKvCacheColdPageCodec> mInner = createDefaultKvCacheColdPageCodec();
    std::atomic<int> mDecodes{0};
};

//! Holds a stream in a host function until released (or a 30 s safety timeout).
class HostGate
{
public:
    ~HostGate()
    {
        release();
    }

    void block(cudaStream_t stream)
    {
        ASSERT_EQ(cudaLaunchHostFunc(stream, &HostGate::wait, this), cudaSuccess);
    }

    void release() noexcept
    {
        mReleased.store(true, std::memory_order_release);
    }

private:
    static void CUDART_CB wait(void* self)
    {
        auto* gate = static_cast<HostGate*>(self);
        auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (!gate->mReleased.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }

    std::atomic<bool> mReleased{false};
};

bool waitComplete(cudaEvent_t event, std::chrono::milliseconds timeout)
{
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline)
    {
        cudaError_t const status = cudaEventQuery(event);
        if (status == cudaSuccess)
        {
            return true;
        }
        if (status != cudaErrorNotReady)
        {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

class LayerwiseOnboardTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        ASSERT_EQ(cudaStreamCreateWithFlags(&mStream, cudaStreamNonBlocking), cudaSuccess);
    }

    void TearDown() override
    {
        if (mManager)
        {
            mManager->shutdown();
            mManager.reset();
        }
        cudaStreamSynchronize(mStream);
        cudaStreamDestroy(mStream);
    }

    static KVCacheManagerConfig config()
    {
        KVCacheManagerConfig config;
        config.tokensPerBlock = kTokensPerBlock;
        config.cacheTiers.emplace_back(GpuCacheTierConfig{4 << 20});
        config.cacheTiers.emplace_back(HostCacheTierConfig{8 << 20});
        for (int layer = 0; layer < kNumLayers; ++layer)
        {
            AttentionLayerConfig attention;
            attention.layerId = layer;
            attention.buffers.push_back(BufferConfig{"key", 4096, std::nullopt});
            attention.buffers.push_back(BufferConfig{"value", 4096, std::nullopt});
            config.layers.emplace_back(std::move(attention));
        }
        return config;
    }

    void build(int layerGroups, std::unique_ptr<IKvCacheColdPageCodec> codec = nullptr, bool enable = true)
    {
        mManager = std::make_shared<KvCacheManager>(config(), nullptr, std::move(codec));
        mLifeCycle = mManager->getLayerGroupId(LayerId{0});
        for (int layer = 1; layer < kNumLayers; ++layer)
        {
            ASSERT_EQ(mManager->getLayerGroupId(LayerId{layer}), mLifeCycle);
        }
        mPoolGroup = storage().getPoolGroupIndex(kHotLevel, mLifeCycle);
        if (enable)
        {
            mManager->setLayerwiseOnboard(true, layerGroups);
            ASSERT_TRUE(storage().hasLayerCopyPlan(mLifeCycle));
        }
    }

    StorageManager& storage()
    {
        return mManager->storage();
    }

    static uint8_t expectedByte(uint8_t base, int ordinal, int pool)
    {
        return static_cast<uint8_t>(base + ordinal * 8 + pool);
    }

    TokenSpan span(std::vector<TokenIdExt> const& tokens)
    {
        return TokenSpan{tokens.data(), static_cast<int>(tokens.size())};
    }

    static std::vector<TokenIdExt> makeTokens(int count, int first)
    {
        std::vector<TokenIdExt> tokens;
        for (int i = 0; i < count; ++i)
        {
            tokens.emplace_back(TokenId{first + i});
        }
        return tokens;
    }

    void fillSlot(SlotId slot, uint8_t base, int ordinal)
    {
        auto const sizes = storage().slotSize(mPoolGroup);
        for (int p = 0; p < sizes.size().value(); ++p)
        {
            auto const address = std::get<MemAddress>(storage().slotAddress(kHotLevel, mPoolGroup, slot, PoolIndex{p}));
            ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), expectedByte(base, ordinal, p),
                          sizes[PoolIndex{p}], mStream),
                cudaSuccess);
        }
    }

    //! Writes, commits and closes a prompt; returns its tree blocks, which keep the pages alive.
    std::vector<SharedPtr<Block>> seed(std::vector<TokenIdExt> const& tokens, uint8_t base)
    {
        auto cache = mManager->createKvCache({}, {}, RequestIdType{1000});
        EXPECT_TRUE(cache->resume(mStream));
        EXPECT_TRUE(cache->resize(static_cast<int>(tokens.size())));
        int const numBlocks = (static_cast<int>(tokens.size()) + kTokensPerBlock - 1) / kTokensPerBlock;
        for (int ordinal = 0; ordinal < numBlocks; ++ordinal)
        {
            fillSlot(SlotId{cache->getBasePageIndices(mLifeCycle)[ordinal]}, base, ordinal);
        }
        cache->commit(span(tokens));
        std::vector<SharedPtr<Block>> blocks;
        for (int ordinal = 0; ordinal < numBlocks; ++ordinal)
        {
            blocks.push_back(cache->blocks()[BlockOrdinal{ordinal}].treeBlock);
        }
        cache->close();
        EXPECT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        return blocks;
    }

    //! Pushes every evictable GPU page to the host tier.
    void offloadAll()
    {
        TypedVec<PoolGroupIndex, SlotCount> goals(storage().numPoolGroups(kHotLevel), SlotCount{0});
        goals[mPoolGroup] = storage().getStatistics(kHotLevel, mPoolGroup).total;
        storage().prepareFreeSlots(kHotLevel, goals);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }

    //! Fills every free GPU slot with kPoison.
    void poisonFreeSlots()
    {
        auto const free = storage().getStatistics(kHotLevel, mPoolGroup).free;
        auto reserved = storage().newSlotsForPoolGroup(kHotLevel, mPoolGroup, free);
        auto const sizes = storage().slotSize(mPoolGroup);
        for (auto const& slot : reserved)
        {
            slot.readyEvent.waitInStream(reinterpret_cast<CudaStream>(mStream));
            for (int p = 0; p < sizes.size().value(); ++p)
            {
                auto const address
                    = std::get<MemAddress>(storage().slotAddress(kHotLevel, mPoolGroup, slot.slotId(), PoolIndex{p}));
                ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), kPoison, sizes[PoolIndex{p}], mStream),
                    cudaSuccess);
            }
        }
        ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        for (auto& slot : reserved)
        {
            storage().releaseSlot(mLifeCycle, kHotLevel, std::move(slot));
        }
    }

    //! Whether every byte of a GPU slot's pools equals the seeded pattern (or kPoison when `poisoned`).
    bool slotHolds(SlotId slot, uint8_t base, int ordinal, bool poisoned = false)
    {
        auto const sizes = storage().slotSize(mPoolGroup);
        for (int p = 0; p < sizes.size().value(); ++p)
        {
            auto const address = std::get<MemAddress>(storage().slotAddress(kHotLevel, mPoolGroup, slot, PoolIndex{p}));
            std::vector<uint8_t> bytes(sizes[PoolIndex{p}]);
            EXPECT_EQ(
                cudaMemcpy(bytes.data(), reinterpret_cast<void const*>(address), bytes.size(), cudaMemcpyDeviceToHost),
                cudaSuccess);
            uint8_t const want = poisoned ? kPoison : expectedByte(base, ordinal, p);
            if (!std::all_of(bytes.begin(), bytes.end(), [want](uint8_t value) { return value == want; }))
            {
                return false;
            }
        }
        return true;
    }

    void expectCacheHolds(KvCache const& cache, int numBlocks, uint8_t base)
    {
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        for (int ordinal = 0; ordinal < numBlocks; ++ordinal)
        {
            EXPECT_TRUE(slotHolds(SlotId{cache.getBasePageIndices(mLifeCycle)[ordinal]}, base, ordinal))
                << "block " << ordinal;
        }
    }

    //! Seeds a prompt, offloads it and poisons the GPU slots it will come back into.
    std::vector<SharedPtr<Block>> seedOnHost(std::vector<TokenIdExt> const& tokens, uint8_t base)
    {
        auto blocks = seed(tokens, base);
        offloadAll();
        for (auto const& block : blocks)
        {
            EXPECT_EQ(block->getPage(mLifeCycle)->cacheLevel, CacheLevel{1});
        }
        poisonFreeSlots();
        return blocks;
    }

    cudaStream_t mStream{};
    std::shared_ptr<KvCacheManager> mManager;
    LifeCycleId mLifeCycle{0};
    PoolGroupIndex mPoolGroup{0};
};

// ---- Deferral ---------------------------------------------------------------------------------------------------

TEST_F(LayerwiseOnboardTest, DeferredResumeMovesNoDataUntilTheFlush)
{
    auto codec = std::make_unique<LoggingCodec>();
    auto* log = codec.get();
    build(kNumLayers, std::move(codec));
    auto const tokens = makeTokens(6 * kTokensPerBlock, 0);
    auto blocks = seedOnHost(tokens, 0x10);
    int const decodesBefore = log->decodes();

    auto reader = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(reader->resume(mStream, std::nullopt, std::nullopt, /*deferOnboard=*/true));
    EXPECT_EQ(reader->numCommittedTokens(), static_cast<int>(tokens.size()));
    EXPECT_TRUE(storage().hasPendingOnboard());
    for (auto const& block : blocks)
    {
        // Deferred pages already report the GPU level; their data is not there yet.
        EXPECT_EQ(block->getPage(mLifeCycle)->cacheLevel, kHotLevel);
        EXPECT_TRUE(storage().isOnboardPending(*block->getPage(mLifeCycle)));
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (int ordinal = 0; ordinal < 6; ++ordinal)
    {
        EXPECT_TRUE(slotHolds(SlotId{reader->getBasePageIndices(mLifeCycle)[ordinal]}, 0, 0, /*poisoned=*/true));
    }
    EXPECT_TRUE(log->ranges.empty());

    EXPECT_TRUE(mManager->flushOnboard(mStream));
    EXPECT_FALSE(mManager->flushOnboard(mStream)) << "a second flush has nothing to issue";
    EXPECT_FALSE(storage().hasPendingOnboard());
    EXPECT_TRUE(mManager->hasOnboardEvents());
    mManager->waitAllOnboard(mStream);
    EXPECT_FALSE(mManager->hasOnboardEvents());
    expectCacheHolds(*reader, 6, 0x10);
    // The migration went through the range decodes, not the whole-page decode.
    EXPECT_FALSE(log->ranges.empty());
    EXPECT_EQ(log->decodes(), decodesBefore);
    reader->close();
}

TEST_F(LayerwiseOnboardTest, WithoutDeferralOrWithoutTheSwitchResumesCopyAtOnce)
{
    build(kNumLayers, nullptr, /*enable=*/false);
    auto const tokens = makeTokens(4 * kTokensPerBlock, 100);
    seedOnHost(tokens, 0x20);
    // Deferral requested, but the manager never enabled it.
    auto reader = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(reader->resume(mStream, std::nullopt, std::nullopt, /*deferOnboard=*/true));
    EXPECT_FALSE(storage().hasPendingOnboard());
    expectCacheHolds(*reader, 4, 0x20);
    reader->close();

    // Enabled, but this resume does not ask for it.
    mManager->setLayerwiseOnboard(true, kNumLayers);
    offloadAll();
    poisonFreeSlots();
    auto again = mManager->createKvCache({}, span(tokens), RequestIdType{2});
    ASSERT_TRUE(again->resume(mStream));
    EXPECT_FALSE(storage().hasPendingOnboard());
    expectCacheHolds(*again, 4, 0x20);
    again->close();
}

TEST_F(LayerwiseOnboardTest, PartialTailIsCopiedFromTheHostSourceBeforeTheWriterRuns)
{
    build(kNumLayers);
    auto const tokens = makeTokens(5 * kTokensPerBlock + kTokensPerBlock / 2, 200);
    seedOnHost(tokens, 0x30);
    auto reader = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(reader->resume(mStream, std::nullopt, std::nullopt, /*deferOnboard=*/true));
    ASSERT_EQ(reader->numCommittedTokens(), static_cast<int>(tokens.size()));
    EXPECT_TRUE(storage().hasPendingOnboard());
    // The flush's waiter (the writer's stream) waits for the private tail copy, not for the per-layer copies.
    EXPECT_TRUE(mManager->flushOnboard(mStream));
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    EXPECT_TRUE(slotHolds(SlotId{reader->getBasePageIndices(mLifeCycle)[5]}, 0x30, 5));
    mManager->waitAllOnboard(mStream);
    expectCacheHolds(*reader, 6, 0x30);
    reader->close();
}

TEST_F(LayerwiseOnboardTest, DisablingWithCopiesPendingIsRefused)
{
    build(kNumLayers);
    auto const tokens = makeTokens(2 * kTokensPerBlock, 300);
    seedOnHost(tokens, 0x40);
    auto reader = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(reader->resume(mStream, std::nullopt, std::nullopt, /*deferOnboard=*/true));
    EXPECT_THROW(mManager->setLayerwiseOnboard(false, kNumLayers), TllmException);
    mManager->waitAllOnboard(mStream);
    mManager->setLayerwiseOnboard(false, kNumLayers);
    expectCacheHolds(*reader, 2, 0x40);
    reader->close();
}

// ---- Flush ordering: every other reader issues the copy first -----------------------------------------------------

TEST_F(LayerwiseOnboardTest, ANonDeferredLockOfAPendingPageFlushesAndWaits)
{
    build(kNumLayers);
    auto const tokens = makeTokens(4 * kTokensPerBlock, 400);
    seedOnHost(tokens, 0x50);
    auto deferred = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(deferred->resume(mStream, std::nullopt, std::nullopt, /*deferOnboard=*/true));
    ASSERT_TRUE(storage().hasPendingOnboard());

    cudaStream_t other{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking), cudaSuccess);
    FuncGuard destroyOther([&] { cudaStreamDestroy(other); });
    auto reader = mManager->createKvCache({}, span(tokens), RequestIdType{2});
    ASSERT_TRUE(reader->resume(other));
    EXPECT_FALSE(storage().hasPendingOnboard());
    // Only `other` is synchronized: it must have waited for the copies of the shared pages.
    ASSERT_EQ(cudaStreamSynchronize(other), cudaSuccess);
    for (int ordinal = 0; ordinal < 4; ++ordinal)
    {
        EXPECT_TRUE(slotHolds(SlotId{reader->getBasePageIndices(mLifeCycle)[ordinal]}, 0x50, ordinal));
    }
    reader->close();
    mManager->waitAllOnboard(mStream);
    deferred->close();
    ASSERT_EQ(cudaStreamSynchronize(other), cudaSuccess);
}

TEST_F(LayerwiseOnboardTest, ClosingBeforeTheFlushIssuesTheCopyFirst)
{
    build(kNumLayers);
    auto const tokens = makeTokens(5 * kTokensPerBlock + 1, 500);
    seedOnHost(tokens, 0x60);
    auto deferred = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(deferred->resume(mStream, std::nullopt, std::nullopt, /*deferOnboard=*/true));
    deferred->close();
    EXPECT_FALSE(storage().hasPendingOnboard());
    mManager->waitAllOnboard(mStream);
    // Offload again (reading the GPU copies) and read back.
    offloadAll();
    poisonFreeSlots();
    auto reader = mManager->createKvCache({}, span(tokens), RequestIdType{2});
    ASSERT_TRUE(reader->resume(mStream));
    expectCacheHolds(*reader, 6, 0x60);
    reader->close();
}

TEST_F(LayerwiseOnboardTest, AReleaseAfterTheFlushLeavesReadinessThatCoversTheCopy)
{
    build(kNumLayers);
    auto const tokens = makeTokens(4 * kTokensPerBlock, 450);
    auto blocks = seedOnHost(tokens, 0x58);
    cudaStream_t gated{};
    cudaStream_t other{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&gated, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking), cudaSuccess);
    cudaEvent_t marker{};
    ASSERT_EQ(cudaEventCreateWithFlags(&marker, cudaEventDisableTiming), cudaSuccess);
    HostGate gate;
    FuncGuard cleanup(
        [&]
        {
            gate.release();
            cudaStreamSynchronize(gated);
            cudaStreamSynchronize(other);
            cudaStreamDestroy(gated);
            cudaStreamDestroy(other);
            cudaEventDestroy(marker);
        });
    gate.block(gated);
    CachedCudaEvent const sourcesReady(reinterpret_cast<CudaStream>(gated));
    for (auto const& block : blocks)
    {
        block->getPage(mLifeCycle)->readyEvent = sourcesReady;
    }

    // A request is admitted, its copies are issued, and it goes away before any per-layer wait.
    auto deferred = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(deferred->resume(mStream, std::nullopt, std::nullopt, /*deferOnboard=*/true));
    ASSERT_TRUE(mManager->flushOnboard(mStream));
    deferred->close();

    // A reader that does not take the per-layer events still waits for the copy through the pages' readiness.
    auto reader = mManager->createKvCache({}, span(tokens), RequestIdType{2});
    ASSERT_TRUE(reader->resume(other));
    ASSERT_EQ(cudaEventRecord(marker, other), cudaSuccess);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(cudaEventQuery(marker), cudaErrorNotReady) << "the reader ran ahead of the copy";
    gate.release();
    EXPECT_TRUE(waitComplete(marker, std::chrono::seconds(10)));
    for (int ordinal = 0; ordinal < 4; ++ordinal)
    {
        EXPECT_TRUE(slotHolds(SlotId{reader->getBasePageIndices(mLifeCycle)[ordinal]}, 0x58, ordinal));
    }
    reader->close();
    mManager->waitAllOnboard(mStream);
}

// ---- Per-layer events -------------------------------------------------------------------------------------------

class LayerwiseOnboardEventTest : public LayerwiseOnboardTest, public ::testing::WithParamInterface<int>
{
};

TEST_P(LayerwiseOnboardEventTest, OneEventPerLayerGroupIssuedInLayerOrder)
{
    int const layerGroups = GetParam();
    auto codec = std::make_unique<LoggingCodec>();
    auto* log = codec.get();
    build(layerGroups, std::move(codec));
    auto const tokens = makeTokens(3 * kTokensPerBlock, 600);
    seedOnHost(tokens, 0x70);
    auto reader = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(reader->resume(mStream, std::nullopt, std::nullopt, /*deferOnboard=*/true));
    ASSERT_TRUE(mManager->flushOnboard(mStream));

    // Layers [0, kNumLayers) split into `layerGroups` contiguous groups; one event per group.
    std::vector<CUevent> events;
    for (int layer = 0; layer < kNumLayers; ++layer)
    {
        auto const layerEvents = storage().layerOnboardEvents(LayerId{layer});
        ASSERT_EQ(layerEvents.size(), 1U) << "layer " << layer;
        events.push_back(layerEvents.front());
    }
    for (int a = 0; a < kNumLayers; ++a)
    {
        for (int b = 0; b < kNumLayers; ++b)
        {
            bool const sameGroup = a * layerGroups / kNumLayers == b * layerGroups / kNumLayers;
            EXPECT_EQ(events[a] == events[b], sameGroup) << a << " vs " << b;
        }
    }

    // The range decodes ran in slot order within a pool (layers are laid out layer-major) and tile every pool.
    auto const sizes = storage().slotSize(mPoolGroup);
    ASSERT_FALSE(log->ranges.empty());
    TypedVec<PoolIndex, size_t> covered(sizes.size(), 0);
    TypedVec<PoolIndex, size_t> nextOffset(sizes.size(), 0);
    for (auto const& range : log->ranges)
    {
        EXPECT_EQ(range.offset, nextOffset[range.pool]) << "ranges out of layer order";
        nextOffset[range.pool] = range.offset + range.numBytes;
        covered[range.pool] += range.numBytes;
        EXPECT_EQ(range.numPages, 3U);
    }
    for (PoolIndex pool{0}; pool < sizes.size(); ++pool)
    {
        EXPECT_EQ(covered[pool], sizes[pool]);
    }
    EXPECT_LE(log->ranges.size(), static_cast<size_t>(layerGroups) * static_cast<size_t>(sizes.size().value()));

    // Each layer's reader sees its layer complete.
    for (int layer = 0; layer < kNumLayers; ++layer)
    {
        mManager->waitLayerOnboard(LayerId{layer}, mStream);
    }
    mManager->waitAllOnboard(mStream);
    EXPECT_TRUE(storage().layerOnboardEvents(LayerId{0}).empty());
    expectCacheHolds(*reader, 3, 0x70);
    reader->close();
}

INSTANTIATE_TEST_SUITE_P(LayerGroups, LayerwiseOnboardEventTest, ::testing::Values(kNumLayers, 2, 1));

TEST_F(LayerwiseOnboardTest, TheStreamSkipsTheMigrationButEachLayerWaitsForIt)
{
    build(kNumLayers);
    auto const tokens = makeTokens(6 * kTokensPerBlock, 700);
    auto blocks = seedOnHost(tokens, 0x80);

    cudaStream_t gated{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&gated, cudaStreamNonBlocking), cudaSuccess);
    std::vector<cudaStream_t> layerStreams(kNumLayers);
    std::vector<cudaEvent_t> markers(kNumLayers);
    cudaEvent_t readerMarker{};
    HostGate gate;
    FuncGuard cleanup(
        [&]
        {
            gate.release();
            cudaStreamSynchronize(gated);
            cudaStreamDestroy(gated);
            for (int layer = 0; layer < kNumLayers; ++layer)
            {
                cudaStreamSynchronize(layerStreams[layer]);
                cudaStreamDestroy(layerStreams[layer]);
                cudaEventDestroy(markers[layer]);
            }
            cudaEventDestroy(readerMarker);
        });
    for (int layer = 0; layer < kNumLayers; ++layer)
    {
        ASSERT_EQ(cudaStreamCreateWithFlags(&layerStreams[layer], cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaEventCreateWithFlags(&markers[layer], cudaEventDisableTiming), cudaSuccess);
    }
    ASSERT_EQ(cudaEventCreateWithFlags(&readerMarker, cudaEventDisableTiming), cudaSuccess);

    // The host sources are "still being written" until the gate opens.
    gate.block(gated);
    CachedCudaEvent const sourcesReady(reinterpret_cast<CudaStream>(gated));
    for (auto const& block : blocks)
    {
        block->getPage(mLifeCycle)->readyEvent = sourcesReady;
    }

    auto reader = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(reader->resume(mStream, std::nullopt, std::nullopt, /*deferOnboard=*/true));
    ASSERT_TRUE(mManager->flushOnboard(mStream));
    ASSERT_EQ(cudaEventRecord(readerMarker, mStream), cudaSuccess);
    for (int layer = 0; layer < kNumLayers; ++layer)
    {
        mManager->waitLayerOnboard(LayerId{layer}, layerStreams[layer]);
        ASSERT_EQ(cudaEventRecord(markers[layer], layerStreams[layer]), cudaSuccess);
    }
    // The request's own stream did not wait for the gated migration.
    EXPECT_TRUE(waitComplete(readerMarker, std::chrono::seconds(5)));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    for (int layer = 0; layer < kNumLayers; ++layer)
    {
        EXPECT_EQ(cudaEventQuery(markers[layer]), cudaErrorNotReady) << "layer " << layer << " ran ahead of its copy";
    }
    gate.release();
    for (int layer = 0; layer < kNumLayers; ++layer)
    {
        EXPECT_TRUE(waitComplete(markers[layer], std::chrono::seconds(10)));
    }
    mManager->waitAllOnboard(mStream);
    expectCacheHolds(*reader, 6, 0x80);
    reader->close();
}

TEST_F(LayerwiseOnboardTest, WithoutDeferralTheStreamWaitsForTheWholeMigration)
{
    build(kNumLayers);
    auto const tokens = makeTokens(4 * kTokensPerBlock, 800);
    auto blocks = seedOnHost(tokens, 0x90);
    cudaStream_t gated{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&gated, cudaStreamNonBlocking), cudaSuccess);
    cudaEvent_t marker{};
    ASSERT_EQ(cudaEventCreateWithFlags(&marker, cudaEventDisableTiming), cudaSuccess);
    HostGate gate;
    FuncGuard cleanup(
        [&]
        {
            gate.release();
            cudaStreamSynchronize(gated);
            cudaStreamDestroy(gated);
            cudaEventDestroy(marker);
        });
    gate.block(gated);
    CachedCudaEvent const sourcesReady(reinterpret_cast<CudaStream>(gated));
    for (auto const& block : blocks)
    {
        block->getPage(mLifeCycle)->readyEvent = sourcesReady;
    }
    auto reader = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(reader->resume(mStream));
    ASSERT_EQ(cudaEventRecord(marker, mStream), cudaSuccess);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(cudaEventQuery(marker), cudaErrorNotReady);
    gate.release();
    EXPECT_TRUE(waitComplete(marker, std::chrono::seconds(10)));
    expectCacheHolds(*reader, 4, 0x90);
    reader->close();
}

// ---- Eviction of a pending page -----------------------------------------------------------------------------------

TEST_F(LayerwiseOnboardTest, EvictingAPendingPageCopiesItFirst)
{
    build(kNumLayers);
    auto const tokens = makeTokens(4 * kTokensPerBlock, 900);
    auto blocks = seedOnHost(tokens, 0xA0);

    // Onboard the unlocked pages under a deferral, as a prefetch inside a deferred resume would: they sit on the GPU
    // tier, evictable, with their copies pending.
    std::vector<SharedPtr<Page>> pages;
    for (auto const& block : blocks)
    {
        pages.push_back(block->getPage(mLifeCycle)->sharedFromThis());
    }
    for (auto const& page : pages)
    {
        if (page->scheduledForEviction())
        {
            storage().excludeFromEviction(*page);
        }
    }
    storage().beginOnboardDeferral();
    storage().batchedMigrate(kHotLevel, pages, MigrationRecorder{});
    storage().endOnboardDeferral();
    for (auto const& page : pages)
    {
        ASSERT_TRUE(storage().isOnboardPending(*page));
        ASSERT_EQ(page->cacheLevel, kHotLevel);
        if (storage().isEvictable(*page))
        {
            storage().scheduleForEviction(*page);
        }
    }

    // GPU pressure evicts them back to host. Their copies are issued first, and the eviction reads the result.
    offloadAll();
    EXPECT_FALSE(storage().hasPendingOnboard());
    for (auto const& page : pages)
    {
        EXPECT_EQ(page->cacheLevel, CacheLevel{1});
    }
    mManager->waitAllOnboard(mStream);
    poisonFreeSlots();
    auto reader = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(reader->resume(mStream));
    expectCacheHolds(*reader, 4, 0xA0);
    reader->close();
}

TEST_F(LayerwiseOnboardTest, OffloadsBetweenResumeAndFlushKeepTheHostSources)
{
    build(kNumLayers);
    auto const tokens = makeTokens(6 * kTokensPerBlock, 1000);
    seedOnHost(tokens, 0xB0);
    auto deferred = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(deferred->resume(mStream, std::nullopt, std::nullopt, /*deferOnboard=*/true));
    ASSERT_TRUE(storage().hasPendingOnboard());
    // Unrelated traffic pushes other pages through GPU and host; the pending sources stay claimed.
    for (int round = 0; round < 8; ++round)
    {
        seed(makeTokens(8 * kTokensPerBlock, 5000 + round * 100), static_cast<uint8_t>(0x01 + round));
        offloadAll();
    }
    mManager->waitAllOnboard(mStream);
    expectCacheHolds(*deferred, 6, 0xB0);
    deferred->close();
}

// ---- Resume -------------------------------------------------------------------------------------------------------

TEST_F(LayerwiseOnboardTest, SuspendBeforeTheFlushThenResumeDeferredAgain)
{
    build(kNumLayers);
    auto const tokens = makeTokens(4 * kTokensPerBlock + 2, 1100);
    seedOnHost(tokens, 0xC0);
    auto cache = mManager->createKvCache({}, span(tokens), RequestIdType{1});
    ASSERT_TRUE(cache->resume(mStream, std::nullopt, std::nullopt, /*deferOnboard=*/true));
    cache->suspend();
    EXPECT_FALSE(storage().hasPendingOnboard()) << "suspend issues the copies before it unlocks";
    mManager->waitAllOnboard(mStream);
    offloadAll();
    poisonFreeSlots();
    ASSERT_TRUE(cache->resume(mStream, std::nullopt, std::nullopt, /*deferOnboard=*/true));
    EXPECT_TRUE(storage().hasPendingOnboard());
    EXPECT_TRUE(mManager->flushOnboard(mStream));
    mManager->waitAllOnboard(mStream);
    expectCacheHolds(*cache, 5, 0xC0);
    cache->close();
}

TEST_F(LayerwiseOnboardTest, ShutdownWithCopiesPendingIssuesThem)
{
    build(kNumLayers);
    auto const tokens = makeTokens(3 * kTokensPerBlock, 1200);
    auto blocks = seedOnHost(tokens, 0xD0);
    std::vector<SharedPtr<Page>> pages;
    for (auto const& block : blocks)
    {
        pages.push_back(block->getPage(mLifeCycle)->sharedFromThis());
        if (pages.back()->scheduledForEviction())
        {
            storage().excludeFromEviction(*pages.back());
        }
    }
    storage().beginOnboardDeferral();
    storage().batchedMigrate(kHotLevel, pages, MigrationRecorder{});
    storage().endOnboardDeferral();
    for (auto const& page : pages)
    {
        if (storage().isEvictable(*page))
        {
            storage().scheduleForEviction(*page);
        }
    }
    ASSERT_TRUE(storage().hasPendingOnboard());
    pages.clear();
    blocks.clear();
    // Teardown issues the pending copies (their host sources are still claimed) before the levels go.
    mManager->shutdown();
    mManager.reset();
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

} // namespace
