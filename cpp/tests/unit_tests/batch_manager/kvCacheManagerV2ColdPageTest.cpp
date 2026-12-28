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
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/blockRadixTree.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/eventSink.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/introspection.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storageManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/copyUtils.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/funcGuard.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/hostMem.h"
#include "tensorrt_llm/common/tllmException.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeConfig;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeTieredConfig;
using tensorrt_llm::common::TllmException;

KVCacheManagerConfig makeOptionalDiskConfig(bool hostTier)
{
    auto config = makeConfig();
    if (hostTier)
    {
        config.cacheTiers.emplace_back(HostCacheTierConfig{4 << 20});
    }
    config.cacheTiers.emplace_back(DiskCacheTierConfig{4 << 20, "/tmp"});
    for (int i = 1; i <= 2; ++i)
    {
        auto layer = std::get<AttentionLayerConfig>(config.layers.front());
        layer.layerId = i;
        layer.slidingWindowSize = i == 1 ? 4 : 2;
        layer.reusePolicy = ReusePolicy::OPTIONAL;
        // Unequal buffer sizes exercise multiple physical pools per page.
        layer.buffers.push_back(BufferConfig{"score", 1024, std::nullopt});
        config.layers.emplace_back(std::move(layer));
    }
    return config;
}

// A custom lossless codec using host indices and ordinary CUDA copies. Its
// padded representation deliberately differs from the default cold layout.
class OptionalTestColdPageCodec final : public IKvCacheColdPageCodec
{
public:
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
        if (it == mLayouts.end())
        {
            return 0;
        }
        size_t bytes = 64;
        for (auto const& pool : it->second.pools)
        {
            bytes += pool.slotBytes;
        }
        return bytes;
    }

    PageIndexLocation queryPageIndexLocation(LayerGroupId) const noexcept override
    {
        return PageIndexLocation::kHost;
    }

    bool encode(
        LayerGroupId id, void* cold, PageIndexPair const* indices, size_t count, cudaStream_t stream) noexcept override
    {
        ++encodeCalls;
        encodedPages += count;
        return copy(id, cold, indices, count, stream, true);
    }

    bool decode(LayerGroupId id, void const* cold, PageIndexPair const* indices, size_t count,
        cudaStream_t stream) noexcept override
    {
        ++decodeCalls;
        return copy(id, const_cast<void*>(cold), indices, count, stream, false);
    }

    int encodeCalls = 0;
    size_t encodedPages = 0;
    int decodeCalls = 0;

private:
    bool copy(LayerGroupId id, void* cold, PageIndexPair const* indices, size_t count, cudaStream_t stream,
        bool encode) noexcept
    {
        auto const it = mLayouts.find(id.value());
        if (it == mLayouts.end())
        {
            return false;
        }
        size_t const coldBytes = queryColdPageBytes(id);
        for (size_t i = 0; i < count; ++i)
        {
            auto const hotIndex = encode ? indices[i].src : indices[i].dst;
            auto const coldIndex = encode ? indices[i].dst : indices[i].src;
            size_t offset = 64;
            for (auto const& pool : it->second.pools)
            {
                auto* hotPtr = reinterpret_cast<char*>(pool.baseAddress) + hotIndex * pool.slotBytes;
                auto* coldPtr = static_cast<char*>(cold) + coldIndex * coldBytes + offset;
                auto const status = cudaMemcpyAsync(
                    encode ? coldPtr : hotPtr, encode ? hotPtr : coldPtr, pool.slotBytes, cudaMemcpyDefault, stream);
                if (status != cudaSuccess)
                {
                    return false;
                }
                offset += pool.slotBytes;
            }
        }
        return true;
    }

    std::unordered_map<int, PoolGroupDesc> mLayouts;
};

class OptionalDiskCheckpointTest : public ::testing::TestWithParam<std::tuple<bool, bool>>
{
};

TEST_P(OptionalDiskCheckpointTest, PayloadRestoreRetryAndIndependentEviction)
{
    auto const [hostTier, customCodec] = GetParam();
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    FuncGuard streamGuard([&] { cudaStreamDestroy(stream); });
    auto codec = customCodec ? std::make_unique<OptionalTestColdPageCodec>() : nullptr;
    auto* codecObserver = codec.get();
    auto manager = std::make_shared<KvCacheManager>(makeOptionalDiskConfig(hostTier), nullptr, std::move(codec));
    auto& storage = manager->storage();
    auto const global = manager->getLayerGroupId(LayerId{0});
    auto const encoder = manager->getLayerGroupId(LayerId{1});
    auto const peer = manager->getLayerGroupId(LayerId{2});
    auto const hotGroup = storage.getPoolGroupIndex(kHotLevel, encoder);
    auto const sizes = storage.slotSize(hotGroup);
    ASSERT_EQ(sizes.size(), PoolIndex{2});
    std::vector<TokenIdExt> tokens;
    for (int i = 0; i < 8; ++i)
    {
        tokens.emplace_back(TokenId{i});
    }
    TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};
    auto source = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(source->resume(stream));
    ASSERT_TRUE(source->resize(8));
    for (auto const id : {encoder, peer})
    {
        auto const slot = SlotId{source->getBasePageIndices(id)[1]};
        for (int p = 0; p < sizes.size().value(); ++p)
        {
            auto const address = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotGroup, slot, PoolIndex{p}));
            ASSERT_EQ(
                cudaMemsetAsync(reinterpret_cast<void*>(address), 31 + id.value() * 7 + p, sizes[PoolIndex{p}], stream),
                cudaSuccess);
        }
    }
    source->commit(span);
    auto block = source->blocks()[BlockOrdinal{1}].treeBlock;
    auto* globalPage = block->getPage(global);
    auto const* encoderPage = block->getPage(encoder);
    auto const* peerPage = block->getPage(peer);
    source->close();

    auto pressure = [&](CacheLevel level)
    {
        auto const group = storage.getPoolGroupIndex(level, encoder);
        TypedVec<PoolGroupIndex, SlotCount> goals(storage.numPoolGroups(level), SlotCount{0});
        goals[group] = storage.getStatistics(level, group).total;
        storage.prepareFreeSlots(level, goals);
    };
    auto const diskLevel = CacheLevel{hostTier ? 2 : 1};
    for (int level = 0; level < diskLevel.value(); ++level)
    {
        pressure(CacheLevel{level});
        for (auto const id : {encoder, peer})
        {
            ASSERT_NE(block->getPage(id), nullptr);
            EXPECT_EQ(block->getPage(id)->cacheLevel, CacheLevel{level + 1});
        }
        EXPECT_EQ(block->getPage(global), globalPage);
        EXPECT_EQ(manager->radixTree().match({}, span).numTokens, 8);
    }

    auto reader = manager->createKvCache({}, span, 2);
    ASSERT_TRUE(reader->reuseStatus()[encoder.value()].complete);
    auto reservations
        = storage.newSlotsForPoolGroup(kHotLevel, hotGroup, storage.getStatistics(kHotLevel, hotGroup).free);
    for (auto const& slot : reservations)
    {
        // Offload can still be reading the recycled GPU slots on another stream.
        slot.readyEvent.waitInStream(reinterpret_cast<CudaStream>(stream));
    }
    // Poison the entire hot Encoder group: a false restore cannot pass using
    // stale bytes from the original slot after it was offloaded to disk.
    for (int p = 0; p < sizes.size().value(); ++p)
    {
        auto const address = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotGroup, SlotId{0}, PoolIndex{p}));
        ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), 0xEE,
                      sizes[PoolIndex{p}] * storage.getStatistics(kHotLevel, hotGroup).total, stream),
            cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_FALSE(reader->resume(stream, std::vector<LifeCycleId>{encoder, peer}));
    EXPECT_FALSE(reader->isActive());
    EXPECT_EQ(reader->numCommittedTokens(), 8);
    for (auto& slot : reservations)
    {
        storage.releaseSlot(encoder, kHotLevel, std::move(slot));
    }
    ASSERT_TRUE(reader->resume(stream, std::vector<LifeCycleId>{encoder, peer}));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(block->getPage(encoder), encoderPage);
    EXPECT_EQ(block->getPage(peer), peerPage);
    for (auto const id : {encoder, peer})
    {
        auto const slot = SlotId{reader->getBasePageIndices(id)[1]};
        EXPECT_EQ(slot, block->getPage(id)->slotId());
        for (int p = 0; p < sizes.size().value(); ++p)
        {
            auto const address = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotGroup, slot, PoolIndex{p}));
            std::vector<uint8_t> bytes(sizes[PoolIndex{p}]);
            ASSERT_EQ(
                cudaMemcpy(bytes.data(), reinterpret_cast<void const*>(address), bytes.size(), cudaMemcpyDeviceToHost),
                cudaSuccess);
            EXPECT_TRUE(std::all_of(
                bytes.begin(), bytes.end(), [&](uint8_t value) { return value == 31 + id.value() * 7 + p; }));
        }
    }
    if (codecObserver)
    {
        EXPECT_GT(codecObserver->encodeCalls, 0);
        EXPECT_GT(codecObserver->decodeCalls, 0);
    }
    reader->close();
    for (int level = 0; level <= diskLevel.value(); ++level)
    {
        pressure(CacheLevel{level});
    }
    EXPECT_EQ(block->getPage(encoder), nullptr);
    EXPECT_EQ(block->getPage(peer), nullptr);
    ASSERT_EQ(block->getPage(global), globalPage);
    EXPECT_EQ(manager->radixTree().match({}, span).numTokens, 8);
    auto miss = manager->createKvCache({}, span, 3);
    ASSERT_TRUE(miss->resume(stream));
    EXPECT_EQ(miss->numCommittedTokens(), 8);
    EXPECT_FALSE(miss->reuseStatus()[encoder.value()].complete);
    miss->close();
    block.reset();
    manager->shutdown();
}

INSTANTIATE_TEST_SUITE_P(
    DefaultAndCustomCodec, OptionalDiskCheckpointTest, ::testing::Combine(::testing::Bool(), ::testing::Bool()));

KVCacheManagerConfig makeDiskTieredConfig()
{
    auto config = makeConfig();
    config.cacheTiers.emplace_back(DiskCacheTierConfig{4 << 20, "/tmp"});
    return config;
}

KVCacheManagerConfig makeGpuTieredConfig()
{
    auto config = makeTieredConfig();
    config.cacheTiers[1] = GpuCacheTierConfig{4 << 20};
    return config;
}

//! One sparse attention layer, over a hot tier and a cold tier.
//!
//! The hot pool group is host-backed because the layer is sparse; the cold tier is an
//! ordinary codec target, which is the whole point of the arrangement.
KVCacheManagerConfig makeSparseTieredConfig()
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{4 << 20});
    config.cacheTiers.emplace_back(HostCacheTierConfig{4 << 20});
    AttentionLayerConfig layer;
    layer.layerId = 0;
    BufferConfig buffer{"key", 2 << 20, std::nullopt};
    buffer.isSparse = true;
    layer.buffers.push_back(std::move(buffer));
    layer.sparseCache = SparseCacheConfig{/*numSelectedBlocks=*/1, /*maxCachedUnits=*/2, /*unitTokens=*/4};
    // A pool group sizes its slots from its device-backed pools, so a sparse layer carries
    // one -- which is also the shape a model uses.
    layer.buffers.push_back(BufferConfig{"index", 256, std::nullopt});
    config.layers.emplace_back(std::move(layer));
    BatchDesc constraint;
    constraint.kvCaches.assign(2, KVCacheDesc{/*capacity=*/16, /*historyLength=*/0});
    config.constraints.push_back(std::move(constraint));
    return config;
}

KVCacheManagerConfig makeSplitColdGroupingConfig()
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{4 << 20});
    // The host tier is distributed in units of HostMem::sizeGranularity(), so a quota
    // of only a few multiples of it cannot express a pool ratio: every group
    // rounds to the same single unit. Sized here to leave enough units for the
    // ratios these tests assert on.
    config.cacheTiers.emplace_back(HostCacheTierConfig{256 << 20});

    AttentionLayerConfig first;
    first.layerId = 0;
    first.slidingWindowSize = 128;
    first.buffers.push_back(BufferConfig{"key", 4096, std::nullopt});
    config.layers.emplace_back(std::move(first));

    AttentionLayerConfig second;
    second.layerId = 1;
    second.slidingWindowSize = 256;
    second.buffers.push_back(BufferConfig{"key", 4096, std::nullopt});
    config.layers.emplace_back(std::move(second));
    return config;
}

//! A config whose cold tier holds exactly one page.
//!
//! The host tier is allocated in whole multiples of HostMem::sizeGranularity(), so a
//! pool contains a single slot only when one page fills that unit. Tests that
//! need two pages to contend for one cold slot size the page accordingly rather
//! than shrinking the quota, which cannot go below one unit.
KVCacheManagerConfig makeSingleColdSlotConfig()
{
    KVCacheManagerConfig config = makeSplitColdGroupingConfig();
    for (auto& layer : config.layers)
    {
        std::get<AttentionLayerConfig>(layer).buffers[0].size = HostMem::sizeGranularity();
    }
    // The hot tier holds pages of the same size, so it is sized in the same
    // unit to leave room for the slots these tests allocate up front.
    config.cacheTiers[0] = GpuCacheTierConfig{8 * HostMem::sizeGranularity()};
    config.cacheTiers[1] = HostCacheTierConfig{HostMem::sizeGranularity()};
    return config;
}

class RejectingColdPageCodec final : public IKvCacheColdPageCodec
{
public:
    explicit RejectingColdPageCodec(int& destructionCount)
        : mDestructionCount(destructionCount)
    {
    }

    ~RejectingColdPageCodec() override
    {
        ++mDestructionCount;
    }

    bool configure(PoolGroupDesc const*, PoolGroupIndex) noexcept override
    {
        return false;
    }

    size_t queryColdPageBytes(LayerGroupId) const noexcept override
    {
        return 1;
    }

    PageIndexLocation queryPageIndexLocation(LayerGroupId) const noexcept override
    {
        return PageIndexLocation::kHost;
    }

    bool encode(LayerGroupId, void*, PageIndexPair const*, size_t, cudaStream_t) noexcept override
    {
        return false;
    }

    bool decode(LayerGroupId, void const*, PageIndexPair const*, size_t, cudaStream_t) noexcept override
    {
        return false;
    }

private:
    int& mDestructionCount;
};

class SplitColdPageCodec final : public IKvCacheColdPageCodec
{
public:
    explicit SplitColdPageCodec(bool batchTogether = false)
        : mBatchTogether(batchTogether)
    {
    }

    bool configure(PoolGroupDesc const*, PoolGroupIndex) noexcept override
    {
        return true;
    }

    size_t queryColdPageBytes(LayerGroupId layerGroupId) const noexcept override
    {
        if (layerGroupId == LayerGroupId{0})
            return 1024;
        if (layerGroupId == LayerGroupId{1})
            return 2048;
        return 0;
    }

    LayerGroupId getBatchingLayerGroupId(LayerGroupId layerGroupId) const noexcept override
    {
        return mBatchTogether ? LayerGroupId{0} : layerGroupId;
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

private:
    bool mBatchTogether;
};

class OversizedColdPageCodec final : public IKvCacheColdPageCodec
{
public:
    bool configure(PoolGroupDesc const*, PoolGroupIndex) noexcept override
    {
        return true;
    }

    size_t queryColdPageBytes(LayerGroupId) const noexcept override
    {
        return std::numeric_limits<size_t>::max() / 3 + 1;
    }

    PageIndexLocation queryPageIndexLocation(LayerGroupId) const noexcept override
    {
        return PageIndexLocation::kHost;
    }

    bool encode(LayerGroupId, void*, PageIndexPair const*, size_t, cudaStream_t) noexcept override
    {
        return false;
    }

    bool decode(LayerGroupId, void const*, PageIndexPair const*, size_t, cudaStream_t) noexcept override
    {
        return false;
    }
};

class MixedIndexLocationColdPageCodec final : public IKvCacheColdPageCodec
{
public:
    bool configure(PoolGroupDesc const*, PoolGroupIndex) noexcept override
    {
        return true;
    }

    size_t queryColdPageBytes(LayerGroupId) const noexcept override
    {
        return 1024;
    }

    LayerGroupId getBatchingLayerGroupId(LayerGroupId) const noexcept override
    {
        return LayerGroupId{0};
    }

    PageIndexLocation queryPageIndexLocation(LayerGroupId layerGroupId) const noexcept override
    {
        return layerGroupId == LayerGroupId{0} ? PageIndexLocation::kHost : PageIndexLocation::kDevice;
    }

    bool encode(LayerGroupId, void*, PageIndexPair const*, size_t, cudaStream_t) noexcept override
    {
        return false;
    }

    bool decode(LayerGroupId, void const*, PageIndexPair const*, size_t, cudaStream_t) noexcept override
    {
        return false;
    }
};

//! Records which life cycles were encoded and decoded, without interfering.
//!
//! Compression lives behind this interface, so "can sparse history be compressed" reduces
//! to "does a sparse life cycle's page reach the codec at all". Before sparse history moved
//! to the hot tier it could not: the codec runs on the hot/cold boundary, and that history
//! was locked on the cold side and never crossed.
class RecordingColdPageCodec final : public IKvCacheColdPageCodec
{
public:
    bool configure(PoolGroupDesc const*, PoolGroupIndex) noexcept override
    {
        return true;
    }

    size_t queryColdPageBytes(LayerGroupId) const noexcept override
    {
        return 2 << 20;
    }

    PageIndexLocation queryPageIndexLocation(LayerGroupId) const noexcept override
    {
        return PageIndexLocation::kHost;
    }

    bool encode(LayerGroupId lg, void*, PageIndexPair const*, size_t pages, cudaStream_t) noexcept override
    {
        mEncoded[lg.value()] += pages;
        return true;
    }

    bool decode(LayerGroupId lg, void const*, PageIndexPair const*, size_t pages, cudaStream_t) noexcept override
    {
        mDecoded[lg.value()] += pages;
        return true;
    }

    size_t encoded(LayerGroupId lg) const
    {
        auto const it = mEncoded.find(lg.value());
        return it == mEncoded.end() ? 0 : it->second;
    }

    size_t decoded(LayerGroupId lg) const
    {
        auto const it = mDecoded.find(lg.value());
        return it == mDecoded.end() ? 0 : it->second;
    }

private:
    std::map<int, size_t> mEncoded;
    std::map<int, size_t> mDecoded;
};

class AsyncRejectingColdPageCodec final : public IKvCacheColdPageCodec
{
public:
    enum class Operation
    {
        kEncode,
        kDecode,
    };

    explicit AsyncRejectingColdPageCodec(Operation operation)
        : mOperation(operation)
    {
    }

    bool configure(PoolGroupDesc const*, PoolGroupIndex) noexcept override
    {
        return true;
    }

    size_t queryColdPageBytes(LayerGroupId) const noexcept override
    {
        return 2 << 20;
    }

    PageIndexLocation queryPageIndexLocation(LayerGroupId) const noexcept override
    {
        return PageIndexLocation::kHost;
    }

    bool encode(LayerGroupId, void*, PageIndexPair const*, size_t, cudaStream_t stream) noexcept override
    {
        return mOperation == Operation::kEncode ? reject(stream) : true;
    }

    bool decode(LayerGroupId, void const*, PageIndexPair const*, size_t, cudaStream_t stream) noexcept override
    {
        return mOperation == Operation::kDecode ? reject(stream) : true;
    }

    bool launched() const noexcept
    {
        return mLaunched.load(std::memory_order_acquire);
    }

    void release() noexcept
    {
        mRelease.store(true, std::memory_order_release);
    }

private:
    static void CUDART_CB waitForRelease(void* data)
    {
        auto& codec = *static_cast<AsyncRejectingColdPageCodec*>(data);
        while (!codec.mRelease.load(std::memory_order_acquire))
        {
            std::this_thread::yield();
        }
    }

    bool reject(cudaStream_t stream) noexcept
    {
        bool const launched = cudaLaunchHostFunc(stream, waitForRelease, this) == cudaSuccess;
        mLaunched.store(launched, std::memory_order_release);
        return false;
    }

    Operation mOperation;
    std::atomic<bool> mLaunched{false};
    std::atomic<bool> mRelease{false};
};

SharedPtr<CommittedPage> makeCommittedPage(KvCacheManager& manager, StorageManager& storage, CacheLevel level,
    Slot& slot, LifeCycleId lifeCycle = LifeCycleId{0}, Priority priority = kPriorityDefault, int tokenBase = 0)
{
    RootBlock& root = manager.radixTree().addOrGetExisting({});
    std::vector<TokenIdExt> tokens;
    for (int token = 0; token < manager.tokensPerBlock(); ++token)
    {
        tokens.emplace_back(TokenId{tokenBase + token});
    }
    auto block = addOrGetExistingBlock(&root, std::move(tokens), /*knownNoDigest=*/true);
    auto page = makeShared<CommittedPage>(
        &storage, block, lifeCycle, level, static_cast<int>(block->tokens.size()), priority);
    page->setSlot(slot);
    block->storage[lifeCycle] = page.get();
    storage.scheduleForEviction(*page);
    return page;
}

TEST(KvCacheManagerV2ColdPageTest, ConstructionFailureDestroysCodec)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    int destructionCount = 0;
    std::unique_ptr<IKvCacheColdPageCodec> codec = std::make_unique<RejectingColdPageCodec>(destructionCount);
    EXPECT_THROW(
        {
            auto manager = std::make_shared<KvCacheManager>(makeConfig(), nullptr, std::move(codec));
            (void) manager;
        },
        TllmException);

    EXPECT_EQ(destructionCount, 1);
}

TEST(KvCacheManagerV2ColdPageTest, RejectsColdPageStagingSizeOverflow)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    EXPECT_THROW(
        {
            auto manager = std::make_shared<KvCacheManager>(
                makeDiskTieredConfig(), nullptr, std::make_unique<OversizedColdPageCodec>());
            (void) manager;
        },
        TllmException);
}

TEST(KvCacheManagerV2ColdPageTest, DoesNotSizePageStagingWithoutColdTier)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    EXPECT_NO_THROW({
        auto manager
            = std::make_shared<KvCacheManager>(makeConfig(), nullptr, std::make_unique<OversizedColdPageCodec>());
        (void) manager;
    });
}

TEST(KvCacheManagerV2ColdPageTest, ColdGpuTierSupportsSingleSlotRoundTrip)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(makeGpuTieredConfig());
    auto& storage = manager->storage();
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto streamGuard = FuncGuard([stream]() { cudaStreamDestroy(stream); });
    LifeCycleId const lifeCycle{0};
    CacheLevel const coldLevel{1};
    TypedVec<LifeCycleId, SlotCount> oneSlot(LifeCycleId{1}, 1);
    auto hotSlots = storage.newSlots(kHotLevel, oneSlot);
    auto coldSlots = storage.newSlots(coldLevel, oneSlot);
    ASSERT_EQ(hotSlots[lifeCycle].size(), 1);
    ASSERT_EQ(coldSlots[lifeCycle].size(), 1);

    Slot& hotSlot = hotSlots[lifeCycle].front();
    Slot& coldSlot = coldSlots[lifeCycle].front();
    PoolGroupIndex const hotPoolGroup = storage.getPoolGroupIndex(kHotLevel, lifeCycle);
    size_t const hotPageBytes = storage.slotSize(hotPoolGroup).at(PoolIndex{0});
    MemAddress const hotAddress
        = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotPoolGroup, hotSlot.slotId(), PoolIndex{0}));
    constexpr uint8_t kPattern = 0xA7;
    // Every operation on the hot page must be ordered against the migrations, so issue the memsets
    // on `stream` too. cudaMemset() goes to the legacy NULL stream and is asynchronous with respect
    // to the host for device memory; because `stream` is cudaStreamNonBlocking it does not
    // implicitly synchronize with the legacy stream, so a plain cudaMemset() here would be free to
    // land after the migration that is supposed to overwrite it.
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(hotAddress), kPattern, hotPageBytes, stream), cudaSuccess);

    storage.copySlotData(
        lifeCycle, coldLevel, kHotLevel, coldSlot.slotId(), hotSlot.slotId(), reinterpret_cast<CUstream>(stream));
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(hotAddress), 0, hotPageBytes, stream), cudaSuccess);
    storage.copySlotData(
        lifeCycle, kHotLevel, coldLevel, hotSlot.slotId(), coldSlot.slotId(), reinterpret_cast<CUstream>(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<uint8_t> restoredPage(hotPageBytes);
    ASSERT_EQ(cudaMemcpy(
                  restoredPage.data(), reinterpret_cast<void const*>(hotAddress), hotPageBytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_TRUE(std::all_of(restoredPage.begin(), restoredPage.end(), [](uint8_t byte) { return byte == kPattern; }));

    storage.releaseSlot(lifeCycle, coldLevel, std::move(coldSlot));
    storage.releaseSlot(lifeCycle, kHotLevel, std::move(hotSlot));
}

TEST(KvCacheManagerV2ColdPageTest, ShutdownRejectsSleepAndWake)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    for (bool released : {false, true})
    {
        SCOPED_TRACE(released);
        auto manager = std::make_shared<KvCacheManager>(makeConfig());
        if (released)
        {
            manager->releaseGpuMemory(/*discard=*/true);
        }
        manager->shutdown();
        EXPECT_NO_THROW(manager->shutdown());
        EXPECT_FALSE(manager->isMemoryReady());
        EXPECT_THROW(manager->validateMemoryRelease(/*discard=*/true), TllmException);
        EXPECT_THROW(manager->releaseGpuMemory(/*discard=*/true), TllmException);
        EXPECT_THROW(manager->materializeGpuMemory(/*zero=*/true), TllmException);
    }
}

TEST(KvCacheManagerV2ColdPageTest, DiscardSleepRejectsWithinBlockResizeUntilWake)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto streamGuard = FuncGuard([stream]() { cudaStreamDestroy(stream); });
    auto manager = std::make_shared<KvCacheManager>(makeConfig());
    auto cache = manager->createKvCache({}, {}, RequestIdType{1});
    auto closeCache = FuncGuard([&]() { cache->close(); });
    manager->markStatsExcluded(cache->id);
    ASSERT_TRUE(cache->resume(stream));
    cache->stopCommitting();
    ASSERT_TRUE(cache->resize(2, 1));

    manager->releaseGpuMemory(/*discard=*/true);
    ASSERT_EQ(cache->status(), KvCache::Status::UNMATERIALIZED);
    EXPECT_THROW(cache->resize(3, 2), LogicError);
    EXPECT_EQ(cache->capacity(), 2);
    EXPECT_EQ(cache->historyLength(), 1);

    manager->materializeGpuMemory(/*zero=*/true);
    ASSERT_TRUE(cache->isActive());
    ASSERT_TRUE(cache->resize(3, 2));
    EXPECT_EQ(cache->capacity(), 3);
    EXPECT_EQ(cache->historyLength(), 2);
}

TEST(KvCacheManagerV2ColdPageTest, SleepCapacityFailureLeavesActiveCachesUnchanged)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto streamGuard = FuncGuard([stream]() { cudaStreamDestroy(stream); });
    auto config = makeTieredConfig();
    config.cacheTiers[0] = GpuCacheTierConfig{8 << 20};
    config.cacheTiers[1] = HostCacheTierConfig{2 << 20};
    auto manager = std::make_shared<KvCacheManager>(std::move(config));
    auto cache = manager->createKvCache();
    auto closeCache = FuncGuard([&]() { cache->close(); });
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(cache->resize(8, 0));
    auto const page = blockPageGetPage(cache->blocks()[BlockOrdinal{0}].pages[kDefaultBeamIndex][LifeCycleId{0}]);
    auto const originalSlot = page->slotId();
    EXPECT_THROW(manager->validateMemoryRelease(false), OutOfPagesError);
    EXPECT_THROW(manager->releaseGpuMemory(false), OutOfPagesError);
    EXPECT_TRUE(manager->isMemoryReady());
    EXPECT_TRUE(cache->isActive());
    EXPECT_EQ(page->slotId(), originalSlot);
    EXPECT_TRUE(cache->resize(12, 0));
}

TEST(KvCacheManagerV2ColdPageTest, SleepRecoversAfterEvictionButBeforeUnmapping)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto streamGuard = FuncGuard([stream]() { cudaStreamDestroy(stream); });
    auto config = makeConfig();
    config.cacheTiers.emplace_back(HostCacheTierConfig{4 << 20});
    auto manager = std::make_shared<KvCacheManager>(std::move(config));
    auto& storage = manager->storage();
    LifeCycleId const lifeCycle{0};
    auto reserved = storage.newSlots(kHotLevel, TypedVec<LifeCycleId, SlotCount>(LifeCycleId{1}, 1));
    auto releaseReserved = FuncGuard(
        [&]()
        {
            if (!reserved[lifeCycle].empty())
            {
                storage.releaseSlot(lifeCycle, kHotLevel, std::move(reserved[lifeCycle].front()));
            }
        });
    auto cache = manager->createKvCache();
    auto closeCache = FuncGuard([&]() { cache->close(); });
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(stream)));
    ASSERT_TRUE(cache->resize(4, 0));
    auto const page = blockPageGetPage(cache->blocks()[BlockOrdinal{0}].pages[kDefaultBeamIndex][lifeCycle]);
    auto const group = storage.getPoolGroupIndex(kHotLevel, lifeCycle);
    auto address = [&]()
    {
        return reinterpret_cast<void*>(
            std::get<MemAddress>(storage.slotAddress(kHotLevel, group, page->slotId(), PoolIndex{0})));
    };
    size_t const bytes = storage.slotSize(kHotLevel, group)[PoolIndex{0}];
    ASSERT_EQ(cudaMemset(address(), 0xA7, bytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // A non-cache slot prevents unmapping after the cache's pages have been evicted.
    EXPECT_NO_THROW(manager->validateMemoryRelease(false));
    EXPECT_THROW(manager->releaseGpuMemory(false), ResourceBusyError);
    ASSERT_TRUE(manager->isMemoryReady());
    ASSERT_TRUE(cache->isActive());
    std::vector<uint8_t> payload(bytes);
    ASSERT_EQ(cudaMemcpy(payload.data(), address(), bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::all_of(payload.begin(), payload.end(), [](uint8_t byte) { return byte == 0xA7; }));

    storage.releaseSlot(lifeCycle, kHotLevel, std::move(reserved[lifeCycle].front()));
    reserved[lifeCycle].clear();
    for (int cycle = 0; cycle != 2; ++cycle)
    {
        manager->releaseGpuMemory(false);
        EXPECT_FALSE(manager->isMemoryReady());
        EXPECT_NO_THROW(manager->releaseGpuMemory(false));
        EXPECT_THROW(manager->releaseGpuMemory(true), TllmException);
        manager->materializeGpuMemory(false);
        EXPECT_NO_THROW(manager->materializeGpuMemory(false));
        EXPECT_TRUE(manager->isMemoryReady());
        EXPECT_TRUE(cache->isActive());
        ASSERT_EQ(cudaMemcpy(payload.data(), address(), bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_TRUE(std::all_of(payload.begin(), payload.end(), [](uint8_t byte) { return byte == 0xA7; }));
    }
}

TEST(KvCacheManagerV2ColdPageTest, DiscardedColdPagesRestoreTierAndDecodeToZero)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto streamGuard = FuncGuard([stream]() { cudaStreamDestroy(stream); });
    for (auto config : {makeGpuTieredConfig(), makeTieredConfig(), makeDiskTieredConfig()})
    {
        SCOPED_TRACE(config.cacheTiers.back().index());
        auto codec = std::make_unique<OptionalTestColdPageCodec>();
        auto* observer = codec.get();
        auto manager = std::make_shared<KvCacheManager>(std::move(config), nullptr, std::move(codec));
        auto cache = manager->createKvCache({}, {}, RequestIdType{1});
        auto closeCache = FuncGuard([&]() { cache->close(); });
        manager->markStatsExcluded(cache->id);
        ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(stream)));
        cache->stopCommitting();
        ASSERT_TRUE(cache->resize(4, 0));
        auto page = blockPageGetPage(cache->blocks()[BlockOrdinal{0}].pages[kDefaultBeamIndex][LifeCycleId{0}]);
        auto& storage = manager->storage();
        auto const hotGroup = storage.getPoolGroupIndex(kHotLevel, page->lifeCycle);
        auto const pageBytes = storage.slotSize(kHotLevel, hotGroup)[PoolIndex{0}];
        auto const originalAddress
            = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotGroup, page->slotId(), PoolIndex{0}));
        ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(originalAddress), 0xA7, pageBytes, stream), cudaSuccess);
        cache->suspend();
        storage.excludeFromEviction(*page);
        storage.batchedMigrate(CacheLevel{1}, {page}, {});
        storage.scheduleForEviction(*page);
        page.reset();
        manager->releaseGpuMemory(/*discard=*/true);
        manager->materializeGpuMemory(/*zero=*/true);
        auto restored = blockPageGetPage(cache->blocks()[BlockOrdinal{0}].pages[kDefaultBeamIndex][LifeCycleId{0}]);
        EXPECT_EQ(restored->cacheLevel, CacheLevel{1});
        EXPECT_EQ(observer->encodeCalls, 2);
        ASSERT_TRUE(cache->resume());
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        auto const address
            = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotGroup, restored->slotId(), PoolIndex{0}));
        std::vector<uint8_t> payload(pageBytes);
        ASSERT_EQ(cudaMemcpy(payload.data(), reinterpret_cast<void const*>(address), pageBytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
        EXPECT_TRUE(std::all_of(payload.begin(), payload.end(), [](uint8_t byte) { return byte == 0; }));
    }
}

TEST(KvCacheManagerV2ColdPageTest, DiscardSleepRestoresFullHotAndColdTiers)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto streamGuard = FuncGuard([stream]() { cudaStreamDestroy(stream); });
    for (bool sparse : {false, true})
    {
        SCOPED_TRACE(sparse ? "mixed host/GPU pools" : "dense GPU pools");
        auto config = makeTieredConfig();
        config.maxUtilForResume = 1.0f;
        std::get<AttentionLayerConfig>(config.layers.front()).buffers.front().isSparse = sparse;
        if (sparse)
        {
            // A mixed pool group has host-backed sparse data and a device-backed index.
            std::get<AttentionLayerConfig>(config.layers.front())
                .buffers.push_back(BufferConfig{"index", 2 << 20, std::nullopt});
            std::get<HostCacheTierConfig>(config.cacheTiers[1]).quota = 8 << 20;
        }
        auto manager = std::make_shared<KvCacheManager>(std::move(config));
        auto const apiLock = manager->lockExclusive();
        auto hot = manager->createKvCache({}, {}, RequestIdType{1});
        auto cold = manager->createKvCache({}, {}, RequestIdType{2});
        // Exercise hot-first cache traversal even though cold initialization needs a temporary hot slot.
        if (std::less<KvCache*>{}(cold.get(), hot.get()))
        {
            std::swap(hot, cold);
        }
        auto closeCaches = FuncGuard(
            [&]()
            {
                hot->close();
                cold->close();
            });
        manager->markStatsExcluded(hot->id);
        manager->markStatsExcluded(cold->id);
        ASSERT_TRUE(cold->resume(reinterpret_cast<CUstream>(stream)));
        cold->stopCommitting();
        ASSERT_TRUE(cold->resize(8, 8));
        cold->suspend();
        auto& storage = manager->storage();
        storage.forceEvict(kHotLevel, TypedVec<PoolGroupIndex, SlotCount>{2});
        ASSERT_TRUE(hot->resume(reinterpret_cast<CUstream>(stream)));
        hot->stopCommitting();
        ASSERT_TRUE(hot->resize(8, 0));
        ASSERT_EQ(storage.getStatistics(kHotLevel).free, 0);
        ASSERT_EQ(storage.getStatistics(CacheLevel{1}).free, 0);

        for (int cycle = 0; cycle < 3; ++cycle)
        {
            SCOPED_TRACE(cycle);
            manager->releaseGpuMemory(/*discard=*/true);
            auto const backing = KvCacheIntrospection::discardBackingBytes(*manager);
            EXPECT_EQ(backing.gpuPhysical, 0U);
            EXPECT_EQ(backing.hostCommitted, 0U);
            EXPECT_EQ(backing.hostRegistered, 0U);
            manager->materializeGpuMemory(/*zero=*/true);
            EXPECT_EQ(storage.getStatistics(kHotLevel).free, 0);
            EXPECT_EQ(storage.getStatistics(CacheLevel{1}).free, 0);
            ASSERT_TRUE(hot->isActive());
            ASSERT_EQ(cold->status(), KvCache::Status::SUSPENDED);
        }
        // Both dense and mixed sparse groups activate at the hot level.
        hot->close();
        ASSERT_TRUE(cold->resume());
    }
}

TEST(KvCacheManagerV2ColdPageTest, SleepPreflightCountsOnlyExclusiveRetirements)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto streamGuard = FuncGuard([stream]() { cudaStreamDestroy(stream); });
    auto config = makeTieredConfig();
    std::get<HostCacheTierConfig>(config.cacheTiers[1]).quota = 2 << 20; // one page
    std::get<GpuCacheTierConfig>(config.cacheTiers[0]).quota = 8 << 20;
    auto manager = std::make_shared<KvCacheManager>(std::move(config));
    auto const apiLock = manager->lockExclusive();
    auto guard = manager->createKvCache({}, {}, RequestIdType{1});
    auto padding = manager->createKvCache({}, {}, RequestIdType{2});
    auto retained = manager->createKvCache({}, {}, RequestIdType{3});
    auto closeCaches = FuncGuard(
        [&]()
        {
            guard->close();
            padding->close();
            retained->close();
        });
    EXPECT_THROW(manager->validateMemoryRelease(false, {retained}), TllmException);
    for (auto const& cache : {guard, padding, retained})
    {
        manager->markStatsExcluded(cache->id);
        cache->stopCommitting();
        ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(stream)));
        ASSERT_TRUE(cache->resize(4, 0));
    }
    guard->suspend();
    auto& storage = manager->storage();
    storage.forceEvict(kHotLevel, TypedVec<PoolGroupIndex, SlotCount>{1});
    ASSERT_EQ(storage.getStatistics(CacheLevel{1}).free, 0);

    // The guard frees the only cold slot. Padding retires too, but the third
    // internal request still needs that slot. Neither exclusion alone suffices.
    EXPECT_THROW(manager->validateMemoryRelease(false, {guard}), OutOfPagesError);
    EXPECT_THROW(manager->validateMemoryRelease(false, {padding}), OutOfPagesError);
    EXPECT_NO_THROW(manager->validateMemoryRelease(false, {guard, padding}));
    ASSERT_TRUE(retained->resize(8, 0));
    EXPECT_THROW(manager->validateMemoryRelease(false, {guard, padding, guard}), OutOfPagesError);
    ASSERT_TRUE(retained->resize(4, 0));

    for (auto const& cache : {padding, guard})
    {
        // Even when its cache will retire, an independent holder keeps a hot
        // page required or prevents a cold slot from being reclaimed.
        auto alias
            = blockPageGetPage(cache->blocks()[BlockOrdinal{0}].pages[kDefaultBeamIndex][LifeCycleId{0}])->hold();
        EXPECT_THROW(manager->validateMemoryRelease(false, {guard, padding}), OutOfPagesError);
    }
    padding->suspend();
    EXPECT_NO_THROW(manager->validateMemoryRelease(false, {guard, padding}));
    EXPECT_THROW(manager->releaseGpuMemory(false), OutOfPagesError);
    guard->close();
    padding->close();
    EXPECT_NO_THROW(manager->releaseGpuMemory(false));
    EXPECT_NO_THROW(manager->materializeGpuMemory(false));
    EXPECT_TRUE(retained->isActive());
}

TEST(KvCacheManagerV2ColdPageTest, SleepPreflightMatchesHeldFirstHostDiskPlacement)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

    struct Case
    {
        int gpuHeld;
        int hostHeld;
        int hostReusable;
        int coldGpuHeld;
        Priority reusablePriority;
        bool fits;
    };

    constexpr size_t pageBytes = 2 << 20;
    constexpr int gpuReusable = 2;
    constexpr int hostSlots = 2;
    constexpr int diskSlots = 1;
    for (auto const test : {Case{2, 0, 0, 0, 70, true}, Case{2, 0, 0, 0, 35, true}, Case{3, 0, 0, 0, 70, true},
             Case{4, 0, 0, 0, 70, false}, Case{2, 1, 0, 0, 70, true}, Case{2, 0, 2, 0, 70, true},
             Case{2, 1, 1, 0, 70, true}, Case{3, 1, 0, 0, 70, false}, Case{1, 0, 0, 1, 70, true}})
    {
        SCOPED_TRACE(::testing::Message()
            << "gpu held=" << test.gpuHeld << ", host held=" << test.hostHeld << ", host reusable=" << test.hostReusable
            << ", cold GPU held=" << test.coldGpuHeld << ", reusable priority=" << test.reusablePriority);
        auto config = makeTieredConfig();
        std::get<GpuCacheTierConfig>(config.cacheTiers[0]).quota = 6 * pageBytes;
        config.cacheTiers.resize(1);
        if (test.coldGpuHeld != 0)
        {
            config.cacheTiers.emplace_back(GpuCacheTierConfig{2 * pageBytes});
        }
        CacheLevel const hostLevel{static_cast<int>(config.cacheTiers.size())};
        config.cacheTiers.emplace_back(HostCacheTierConfig{hostSlots * pageBytes});
        config.cacheTiers.emplace_back(DiskCacheTierConfig{diskSlots * pageBytes, "/tmp"});
        auto manager = std::make_shared<KvCacheManager>(std::move(config));
        auto const apiLock = manager->lockExclusive();
        auto& storage = manager->storage();
        ASSERT_EQ(storage.getStatistics(hostLevel).total, hostSlots);
        ASSERT_EQ(storage.getStatistics(hostLevel + 1).total, diskSlots);
        std::vector<SharedPtr<PageHolder>> held;
        std::vector<WeakPtr<Page>> reusable;
        int tokenBase = 0;
        auto addPages = [&](CacheLevel level, int count, bool keep)
        {
            auto slots = storage.newSlots(level, TypedVec<LifeCycleId, SlotCount>(LifeCycleId{1}, count));
            for (auto& slot : slots[LifeCycleId{0}])
            {
                auto page = makeCommittedPage(*manager, storage, level, slot, LifeCycleId{0},
                    keep ? kPriorityDefault : test.reusablePriority, tokenBase);
                tokenBase += manager->tokensPerBlock();
                if (keep)
                {
                    held.push_back(page->hold());
                    page->readyEvent.synchronize();
                    auto const address = std::get<MemAddress>(
                        storage.slotAddress(level, PoolGroupIndex{0}, page->slotId(), PoolIndex{0}));
                    if (storage.cacheTier(level) == CacheTier::GPU_MEM)
                    {
                        ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(address), 0x2a, pageBytes), cudaSuccess);
                    }
                    else
                    {
                        std::fill_n(reinterpret_cast<std::byte*>(address), pageBytes, std::byte{0x2a});
                    }
                }
                else
                {
                    reusable.push_back(page);
                }
            }
        };
        addPages(kHotLevel, test.gpuHeld, true);
        addPages(kHotLevel, gpuReusable, false);
        addPages(hostLevel, test.hostHeld, true);
        addPages(hostLevel, test.hostReusable, false);
        if (test.coldGpuHeld != 0)
        {
            addPages(CacheLevel{1}, test.coldGpuHeld, true);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        auto const version = manager->getReuseStateVersion();
        if (!test.fits)
        {
            EXPECT_THROW(manager->validateMemoryRelease(/*discard=*/false), OutOfPagesError);
            EXPECT_THROW(manager->releaseGpuMemory(/*discard=*/false), OutOfPagesError);
            EXPECT_TRUE(manager->isMemoryReady());
            EXPECT_EQ(manager->getReuseStateVersion(), version);
            continue;
        }
        ASSERT_NO_THROW(manager->validateMemoryRelease(/*discard=*/false));
        EXPECT_EQ(manager->getReuseStateVersion(), version);
        ASSERT_NO_THROW(manager->releaseGpuMemory(/*discard=*/false));
        for (CacheLevel level{0}; level < storage.numCacheLevels(); ++level)
        {
            EXPECT_EQ(storage.getNumBytes(level, CacheTier::GPU_MEM), 0U);
        }
        for (auto const& holder : held)
        {
            EXPECT_NE(storage.cacheTier(holder->page->cacheLevel), CacheTier::GPU_MEM);
            EXPECT_EQ(holder->page->status(), PageStatus::HELD);
        }
        auto const survivors
            = std::count_if(reusable.begin(), reusable.end(), [](auto const& page) { return !page.expired(); });
        EXPECT_EQ(survivors,
            std::min(gpuReusable + test.hostReusable,
                hostSlots + diskSlots - test.gpuHeld - test.hostHeld - test.coldGpuHeld));

        ASSERT_NO_THROW(manager->materializeGpuMemory(/*zero=*/true));
        TypedVec<LifeCycleId, TypedVec<CacheLevel, std::vector<SharedPtr<Page>>>> pages(
            LifeCycleId{1}, TypedVec<CacheLevel, std::vector<SharedPtr<Page>>>(storage.numCacheLevels()));
        for (auto const& holder : held)
        {
            pages[LifeCycleId{0}][holder->page->cacheLevel].push_back(holder->page);
        }
        storage.prefetch(kHotLevel, pages);
        std::vector<uint8_t> payload(pageBytes);
        for (auto const& holder : held)
        {
            auto const& page = holder->page;
            ASSERT_EQ(page->cacheLevel, kHotLevel);
            page->readyEvent.synchronize();
            auto const address
                = std::get<MemAddress>(storage.slotAddress(kHotLevel, PoolGroupIndex{0}, page->slotId(), PoolIndex{0}));
            ASSERT_EQ(
                cudaMemcpy(payload.data(), reinterpret_cast<void const*>(address), pageBytes, cudaMemcpyDeviceToHost),
                cudaSuccess);
            EXPECT_TRUE(std::all_of(payload.begin(), payload.end(), [](uint8_t byte) { return byte == 0x2a; }));
        }
    }
}

TEST(KvCacheManagerV2ColdPageTest, FailedSleepOffloadReschedulesProtectedHeldPages)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto codec = std::make_unique<AsyncRejectingColdPageCodec>(AsyncRejectingColdPageCodec::Operation::kEncode);
    auto* codecPtr = codec.get();
    auto manager = std::make_shared<KvCacheManager>(makeTieredConfig(), nullptr, std::move(codec));
    auto releaseCodec = FuncGuard([codecPtr]() { codecPtr->release(); });
    auto const apiLock = manager->lockExclusive();
    auto& storage = manager->storage();
    auto slots = storage.newGpuSlots(TypedVec<LifeCycleId, SlotCount>(LifeCycleId{1}, 1));
    auto page = makeCommittedPage(*manager, storage, kHotLevel, slots[LifeCycleId{0}].front());
    auto holder = page->hold();
    SlotId const slot = page->slotId();

    ASSERT_NO_THROW(storage.validateReleaseMemory({}));
    EXPECT_THROW(storage.releaseMemory(/*discard=*/false), TllmException);
    ASSERT_TRUE(codecPtr->launched());
    EXPECT_EQ(page->cacheLevel, kHotLevel);
    EXPECT_EQ(page->slotId(), slot);
    EXPECT_TRUE(page->scheduledForEviction());
    EXPECT_FALSE(storage.hasSavedPoolCapacities());
    EXPECT_FALSE(page->queryReady());
    codecPtr->release();
    page->readyEvent.synchronize();
}

TEST(KvCacheManagerV2ColdPageTest, AsyncEncodeRejectionFencesRecycledColdSlotAndReschedulesSource)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto codec = std::make_unique<AsyncRejectingColdPageCodec>(AsyncRejectingColdPageCodec::Operation::kEncode);
    auto* codecPtr = codec.get();
    auto manager = std::make_shared<KvCacheManager>(makeTieredConfig(), nullptr, std::move(codec));
    auto releaseCodecGuard = FuncGuard([codecPtr]() { codecPtr->release(); });
    auto& storage = manager->storage();
    LifeCycleId const lifeCycle{0};
    CacheLevel const coldLevel{1};
    TypedVec<LifeCycleId, SlotCount> oneSlot(LifeCycleId{1}, 1);
    TypedVec<LifeCycleId, SlotCount> twoSlots(LifeCycleId{1}, 2);

    auto coldSlots = storage.newSlots(coldLevel, oneSlot);
    Slot coldBlocker = std::move(coldSlots[lifeCycle].front());
    auto hotSlots = storage.newGpuSlots(twoSlots);
    Slot hotBlocker = std::move(hotSlots[lifeCycle].back());
    auto sourcePage = makeCommittedPage(*manager, storage, kHotLevel, hotSlots[lifeCycle].front());
    SlotId const sourceSlotId = sourcePage->slotId();

    EXPECT_THROW(storage.newGpuSlots(oneSlot), TllmException);
    ASSERT_TRUE(codecPtr->launched());
    EXPECT_EQ(sourcePage->cacheLevel, kHotLevel);
    EXPECT_EQ(sourcePage->slotId(), sourceSlotId);
    EXPECT_TRUE(sourcePage->scheduledForEviction());

    auto recycledSlots = storage.newSlots(coldLevel, oneSlot);
    Slot recycledColdSlot = std::move(recycledSlots[lifeCycle].front());
    EXPECT_FALSE(recycledColdSlot.queryReady());
    EXPECT_FALSE(sourcePage->queryReady());

    codecPtr->release();
    recycledColdSlot.readyEvent.synchronize();
    storage.releaseSlot(lifeCycle, coldLevel, std::move(recycledColdSlot));
    storage.releaseSlot(lifeCycle, coldLevel, std::move(coldBlocker));
    storage.releaseSlot(lifeCycle, kHotLevel, std::move(hotBlocker));
}

TEST(KvCacheManagerV2ColdPageTest, ForceEvictFailureReschedulesFallenPage)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto codec = std::make_unique<AsyncRejectingColdPageCodec>(AsyncRejectingColdPageCodec::Operation::kEncode);
    auto* codecPtr = codec.get();
    auto config = makeSplitColdGroupingConfig();
    std::get<AttentionLayerConfig>(config.layers[1]).buffers.front().size *= 2;
    auto manager = std::make_shared<KvCacheManager>(std::move(config), nullptr, std::move(codec));
    auto releaseCodecGuard = FuncGuard([codecPtr]() { codecPtr->release(); });
    auto& storage = manager->storage();
    LifeCycleId const lifeCycle{1};
    TypedVec<LifeCycleId, SlotCount> oneSlot(LifeCycleId{2}, 1);

    auto hotSlots = storage.newGpuSlots(oneSlot);
    auto sourcePage = makeCommittedPage(*manager, storage, kHotLevel, hotSlots[lifeCycle].front(), lifeCycle, 80);
    auto lowPage
        = makeCommittedPage(*manager, storage, kHotLevel, hotSlots[LifeCycleId{0}].front(), LifeCycleId{0}, 10);
    SlotId const lowSlotId = lowPage->slotId();
    WeakPtr<CommittedPage> lowPageRef = lowPage;
    lowPage.reset();
    SlotId const sourceSlotId = sourcePage->slotId();
    TypedVec<PoolGroupIndex, SlotCount> evictOne(storage.numPoolGroups(kHotLevel), 0);
    evictOne[storage.getPoolGroupIndex(kHotLevel, lifeCycle)] = 1;
    evictOne[storage.getPoolGroupIndex(kHotLevel, LifeCycleId{0})] = 1;
    size_t dropped = 0;
    auto recordDrop = [&](std::vector<SharedPtr<Page>> const& pages, CacheLevel) { dropped += pages.size(); };

    EXPECT_THROW(storage.forceEvict(kHotLevel, evictOne, recordDrop), TllmException);
    ASSERT_TRUE(codecPtr->launched());
    EXPECT_EQ(sourcePage->cacheLevel, kHotLevel);
    EXPECT_EQ(sourcePage->slotId(), sourceSlotId);
    EXPECT_TRUE(sourcePage->scheduledForEviction());
    EXPECT_FALSE(sourcePage->queryReady());
    EXPECT_EQ(sourcePage->priority(), 80);
    EXPECT_EQ(dropped, 0);
    lowPage = lowPageRef.lock();
    ASSERT_TRUE(lowPage);
    EXPECT_EQ(lowPage->cacheLevel, kHotLevel);
    EXPECT_EQ(lowPage->slotId(), lowSlotId);
    EXPECT_TRUE(lowPage->scheduledForEviction());
    EXPECT_EQ(lowPage->priority(), 10);

    codecPtr->release();
    sourcePage->readyEvent.synchronize();
}

TEST(KvCacheManagerV2ColdPageTest, AsyncDecodeRejectionFencesRecycledGpuSlot)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto codec = std::make_unique<AsyncRejectingColdPageCodec>(AsyncRejectingColdPageCodec::Operation::kDecode);
    auto* codecPtr = codec.get();
    auto manager = std::make_shared<KvCacheManager>(makeTieredConfig(), nullptr, std::move(codec));
    auto releaseCodecGuard = FuncGuard([codecPtr]() { codecPtr->release(); });
    auto& storage = manager->storage();
    LifeCycleId const lifeCycle{0};
    CacheLevel const coldLevel{1};
    TypedVec<LifeCycleId, SlotCount> oneSlot(LifeCycleId{1}, 1);

    auto hotSlots = storage.newGpuSlots(oneSlot);
    Slot hotBlocker = std::move(hotSlots[lifeCycle].front());
    auto coldSlots = storage.newSlots(coldLevel, oneSlot);
    auto sourcePage = makeCommittedPage(*manager, storage, coldLevel, coldSlots[lifeCycle].front());
    SlotId const sourceSlotId = sourcePage->slotId();
    storage.excludeFromEviction(*sourcePage);
    auto cache = manager->createKvCache();
    EXPECT_THROW(storage.batchedMigrate(kHotLevel, {sourcePage}, {}), TllmException);
    ASSERT_TRUE(codecPtr->launched());
    EXPECT_EQ(sourcePage->cacheLevel, coldLevel);
    EXPECT_EQ(sourcePage->slotId(), sourceSlotId);

    auto recycledSlots = storage.newGpuSlots(oneSlot);
    Slot recycledGpuSlot = std::move(recycledSlots[lifeCycle].front());
    EXPECT_FALSE(recycledGpuSlot.queryReady());
    EXPECT_FALSE(sourcePage->queryReady());

    codecPtr->release();
    recycledGpuSlot.readyEvent.synchronize();
    storage.releaseSlot(lifeCycle, kHotLevel, std::move(recycledGpuSlot));
    storage.releaseSlot(lifeCycle, kHotLevel, std::move(hotBlocker));
    storage.scheduleForEviction(*sourcePage);
    cache->close();
}

TEST(KvCacheManagerV2ColdPageTest, RejectsBatchingClassWithDifferentColdPageSizes)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    EXPECT_THROW(
        {
            auto manager = std::make_shared<KvCacheManager>(
                makeSplitColdGroupingConfig(), nullptr, std::make_unique<SplitColdPageCodec>(true));
            (void) manager;
        },
        TllmException);
}

TEST(KvCacheManagerV2ColdPageTest, RejectsBatchingClassWithDifferentIndexLocations)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    EXPECT_THROW(
        {
            auto manager = std::make_shared<KvCacheManager>(
                makeSplitColdGroupingConfig(), nullptr, std::make_unique<MixedIndexLocationColdPageCodec>());
            (void) manager;
        },
        TllmException);
}

TEST(KvCacheManagerV2ColdPageTest, ColdGroupingIsIndependentOfHotGrouping)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto config = makeSplitColdGroupingConfig();
    config.initialPoolRatio = std::vector<float>{0.25F, 0.75F};
    auto codec = std::make_unique<SplitColdPageCodec>();
    auto manager = std::make_shared<KvCacheManager>(std::move(config), nullptr, std::move(codec));
    EXPECT_FALSE(codec);

    StorageManager const& storage = manager->storage();
    EXPECT_EQ(storage.numLifeCycles(), LifeCycleId{2});
    EXPECT_EQ(storage.numPoolGroups(kHotLevel), PoolGroupIndex{1});
    EXPECT_EQ(storage.numPoolGroups(CacheLevel{1}), PoolGroupIndex{2});

    PoolGroupIndex const hotGroup0 = storage.getPoolGroupIndex(kHotLevel, LifeCycleId{0});
    PoolGroupIndex const hotGroup1 = storage.getPoolGroupIndex(kHotLevel, LifeCycleId{1});
    EXPECT_EQ(hotGroup0, hotGroup1);
    EXPECT_EQ(storage.getRatioList(kHotLevel), (TypedVec<PoolGroupIndex, float>{1.0F}));

    auto const coldRatio = storage.getRatioList(CacheLevel{1});
    ASSERT_EQ(coldRatio.size(), PoolGroupIndex{2});
    constexpr float kFirstColdByteRatio = (0.25F * 1024) / (0.25F * 1024 + 0.75F * 2048);
    EXPECT_NEAR(coldRatio[PoolGroupIndex{0}], kFirstColdByteRatio, 0.01F);
    EXPECT_NEAR(coldRatio[PoolGroupIndex{1}], 1.0F - kFirstColdByteRatio, 0.01F);

    auto const firstColdSlots = storage.numSlots(PoolGroupIndex{0}, CacheLevel{1});
    auto const secondColdSlots = storage.numSlots(PoolGroupIndex{1}, CacheLevel{1});
    EXPECT_NEAR(
        static_cast<float>(firstColdSlots) / static_cast<float>(firstColdSlots + secondColdSlots), 0.25F, 0.01F);

    for (LifeCycleId lifeCycle{0}; lifeCycle < LifeCycleId{2}; ++lifeCycle)
    {
        PoolGroupIndex const coldGroup = storage.getPoolGroupIndex(CacheLevel{1}, lifeCycle);
        EXPECT_NE(coldGroup, storage.getPoolGroupIndex(CacheLevel{1}, LifeCycleId{1 - lifeCycle.value()}));
        EXPECT_EQ(storage.numPools(CacheLevel{1}, coldGroup), PoolIndex{1});
        auto const coldSlotSizes = storage.slotSize(CacheLevel{1}, coldGroup);
        ASSERT_EQ(coldSlotSizes.size(), PoolIndex{1});
        size_t const expectedBytes = lifeCycle == LifeCycleId{0} ? 1024 : 2048;
        EXPECT_EQ(coldSlotSizes.at(PoolIndex{0}), expectedBytes);
    }
}

TEST(KvCacheManagerV2ColdPageTest, SinkRequiredOnlyWindowSharesTheRequiredColdPoolGroup)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Three life cycles of one page shape. The cold tier groups them like the GPU tier: the
    // SINK_REQUIRED_ONLY window shares the REQUIRED layer's pool group, and OPTIONAL keeps its own.
    auto config = makeSplitColdGroupingConfig();
    std::get<AttentionLayerConfig>(config.layers[0]).slidingWindowSize = std::nullopt;
    auto& sinkOnly = std::get<AttentionLayerConfig>(config.layers[1]);
    sinkOnly.slidingWindowSize = 128;
    sinkOnly.numSinkTokens = 4;
    sinkOnly.reusePolicy = ReusePolicy::SINK_REQUIRED_ONLY;
    auto optionalWindow = sinkOnly;
    optionalWindow.layerId = 2;
    optionalWindow.reusePolicy = ReusePolicy::OPTIONAL;
    config.layers.emplace_back(std::move(optionalWindow));
    auto manager = std::make_shared<KvCacheManager>(std::move(config));

    // Life cycles are registered in layer order.
    auto const coldGroups = manager->getLifeCyclePoolGroupIndices(CacheLevel{1});
    ASSERT_EQ(coldGroups.size(), LifeCycleId{3});
    EXPECT_EQ(manager->storage().numPoolGroups(CacheLevel{1}), PoolGroupIndex{2});
    EXPECT_EQ(coldGroups[LifeCycleId{0}], coldGroups[LifeCycleId{1}]);
    EXPECT_NE(coldGroups[LifeCycleId{0}], coldGroups[LifeCycleId{2}]);
}

TEST(KvCacheManagerV2ColdPageTest, MigrationStatsUseColdPageBytes)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto config = makeSplitColdGroupingConfig();
    constexpr size_t kHotPageBytes = 2U << 20U;
    constexpr size_t kGpuQuota = 12U << 20U;
    auto& firstLayer = std::get<AttentionLayerConfig>(config.layers[0]);
    auto& secondLayer = std::get<AttentionLayerConfig>(config.layers[1]);
    firstLayer.buffers[0].size = kHotPageBytes;
    firstLayer.slidingWindowSize = std::nullopt;
    secondLayer.buffers[0].size = kHotPageBytes;
    secondLayer.slidingWindowSize = 8;
    config.cacheTiers[0] = GpuCacheTierConfig{kGpuQuota};
    config.initialPoolRatio = std::vector<float>{0.5F, 0.5F};

    auto manager = std::make_shared<KvCacheManager>(std::move(config), nullptr, std::make_unique<SplitColdPageCodec>());
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto streamGuard = FuncGuard([stream]() { cudaStreamDestroy(stream); });

    constexpr int kNumPages = 3;
    std::vector<TokenIdExt> tokens;
    for (int token = 0; token < kNumPages * manager->tokensPerBlock(); ++token)
    {
        tokens.emplace_back(TokenId{token});
    }

    auto first = manager->createKvCache();
    ASSERT_TRUE(first->resume(reinterpret_cast<CUstream>(stream)));
    EXPECT_TRUE(first->resize(static_cast<int>(tokens.size())));
    first->commit(toSpan(tokens));
    first->suspend();
    manager->getAndResetIterationStats();

    auto second = manager->createKvCache();
    ASSERT_TRUE(second->resume(reinterpret_cast<CUstream>(stream)));
    EXPECT_TRUE(second->resize(static_cast<int>(tokens.size())));

    auto offloadStats = manager->getAndResetIterationStats();
    ASSERT_EQ(offloadStats.size(), 2);
    EXPECT_EQ(offloadStats.at(LifeCycleId{0}).iterOffloadBlocks, kNumPages);
    EXPECT_EQ(offloadStats.at(LifeCycleId{0}).iterOffloadBytes, kNumPages * 1024);
    EXPECT_EQ(offloadStats.at(LifeCycleId{1}).iterOffloadBlocks, kNumPages);
    EXPECT_EQ(offloadStats.at(LifeCycleId{1}).iterOffloadBytes, kNumPages * 2048);

    second->close();
    ASSERT_TRUE(first->resume(reinterpret_cast<CUstream>(stream)));
    auto onboardStats = manager->getAndResetIterationStats();
    ASSERT_EQ(onboardStats.size(), 2);
    EXPECT_EQ(onboardStats.at(LifeCycleId{0}).iterOnboardBlocks, kNumPages);
    EXPECT_EQ(onboardStats.at(LifeCycleId{0}).iterOnboardBytes, kNumPages * 1024);
    constexpr int kSwaOnboardPages = 2;
    EXPECT_EQ(onboardStats.at(LifeCycleId{1}).iterOnboardBlocks, kSwaOnboardPages);
    EXPECT_EQ(onboardStats.at(LifeCycleId{1}).iterOnboardBytes, kSwaOnboardPages * 2048);
    first->close();
}

TEST(KvCacheManagerV2ColdPageTest, EvictionRoutesLifecycleQueuesToDifferentColdPoolGroups)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto manager = std::make_shared<KvCacheManager>(
        makeSplitColdGroupingConfig(), nullptr, std::make_unique<SplitColdPageCodec>());
    auto& storage = manager->storage();
    TypedVec<LifeCycleId, SlotCount> oneSlotPerLifeCycle(LifeCycleId{2}, 1);
    auto hotSlots = storage.newGpuSlots(oneSlotPerLifeCycle);
    auto firstPage = makeCommittedPage(*manager, storage, kHotLevel, hotSlots[LifeCycleId{0}].front(), LifeCycleId{0});
    auto secondPage = makeCommittedPage(*manager, storage, kHotLevel, hotSlots[LifeCycleId{1}].front(), LifeCycleId{1});

    TypedVec<PoolGroupIndex, SlotCount> evictBoth(storage.numPoolGroups(kHotLevel), 0);
    evictBoth[storage.getPoolGroupIndex(kHotLevel, LifeCycleId{0})] = 2;
    storage.forceEvict(kHotLevel, evictBoth);

    EXPECT_EQ(firstPage->cacheLevel, CacheLevel{1});
    EXPECT_EQ(secondPage->cacheLevel, CacheLevel{1});
    EXPECT_NE(storage.getPoolGroupIndex(CacheLevel{1}, firstPage->lifeCycle),
        storage.getPoolGroupIndex(CacheLevel{1}, secondPage->lifeCycle));
    EXPECT_TRUE(firstPage->scheduledForEviction());
    EXPECT_TRUE(secondPage->scheduledForEviction());
}

//! A max_quota below quota is a config that can never be satisfied: the initial
//! size would not fit the reservation. Rejecting it here names the field,
//! whereas letting it through fails later inside HostMem.
TEST(KvCacheManagerV2ColdPageTest, HostTierConfigRejectsMaxQuotaBelowQuota)
{
    HostCacheTierConfig config{size_t{256} << 20, size_t{128} << 20};
    EXPECT_THROW(config.validate(), std::invalid_argument);

    config.maxQuota = config.quota; // equal is the tightest valid bound
    EXPECT_NO_THROW(config.validate());

    config.maxQuota = std::nullopt; // unset means the host memory the OS reports
    EXPECT_NO_THROW(config.validate());
}

//! A resize past the tier's reserved maximum must be refused up front. The
//! address space was reserved once so the base address never moves, so growing
//! past it is not serviceable -- and discovering that inside a pool would leave
//! earlier pool groups already resized.
TEST(KvCacheManagerV2ColdPageTest, ResizeBeyondMaxQuotaIsRefused)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    constexpr size_t kQuota = size_t{128} << 20;
    constexpr size_t kMaxQuota = size_t{256} << 20;

    auto config = makeSplitColdGroupingConfig();
    config.cacheTiers[1] = HostCacheTierConfig{kQuota, kMaxQuota};
    auto manager = std::make_shared<KvCacheManager>(std::move(config));
    CacheLevel const coldLevel{1};

    EXPECT_TRUE(manager->resize(coldLevel, kMaxQuota, /*bestEfforts=*/false)) << "growing to the bound must work";
    auto const quotaBefore = manager->getQuota(coldLevel);
    EXPECT_FALSE(manager->resize(coldLevel, kMaxQuota * 2, /*bestEfforts=*/false)) << "growing past it must not";
    // Equality, not a bound: a refusal that had already resized some pool groups
    // would still satisfy <= kMaxQuota and go unnoticed.
    EXPECT_EQ(manager->getQuota(coldLevel), quotaBefore) << "the refused resize must not have taken effect";
}

//! A max_quota that is not a multiple of the tier's commit unit must still be
//! reachable. Every requested quota is rounded up to that unit before it is
//! compared, so a bound left unrounded would sit below the smallest quota that
//! can represent it and refuse a resize the pools have the address space for.
TEST(KvCacheManagerV2ColdPageTest, ResizeToUnalignedMaxQuotaIsAllowed)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    constexpr size_t kQuota = size_t{128} << 20;
    // One MiB past a multiple of the 2 MiB commit unit this quota resolves to.
    constexpr size_t kMaxQuota = kQuota + (size_t{1} << 20);

    auto config = makeSplitColdGroupingConfig();
    config.cacheTiers[1] = HostCacheTierConfig{kQuota, kMaxQuota};
    auto manager = std::make_shared<KvCacheManager>(std::move(config));
    CacheLevel const coldLevel{1};

    EXPECT_TRUE(manager->resize(coldLevel, kMaxQuota, /*bestEfforts=*/false))
        << "growing to an unaligned bound must work";
    EXPECT_GE(manager->getQuota(coldLevel), kMaxQuota) << "the resize must have taken effect";
}

//! Each pool group needs an allocation unit of its own, so a level with two of
//! them cannot be built below two units however small the quota is. A maximum
//! under that total is unsatisfiable: the quota is raised to the minimum at
//! construction and would then sit above the maximum, so the level comes up
//! already unable to resize to the size it reports.
TEST(KvCacheManagerV2ColdPageTest, MaxQuotaBelowTheStructuralMinimumIsRejected)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Two cold pool groups, from the two distinct sliding windows.
    size_t const kOneUnit = HostMem::sizeGranularity();

    auto makeConfig = [kOneUnit](std::optional<size_t> maxQuota)
    {
        auto config = makeSplitColdGroupingConfig();
        config.cacheTiers[1] = HostCacheTierConfig{kOneUnit, maxQuota};
        return config;
    };
    // Cold pool groups are keyed by (effectivePoolReusePolicy, cold page bytes), so the split
    // comes from the codec reporting different page sizes, not from the config
    // alone. Without it both lifecycles share one group and one unit suffices.
    auto build = [&makeConfig](std::optional<size_t> maxQuota) {
        return KvCacheManager{makeConfig(maxQuota), nullptr, std::make_unique<SplitColdPageCodec>()};
    };

    EXPECT_THROW(build(kOneUnit), std::invalid_argument) << "a maximum of one unit cannot cover two pool groups";

    // Controls: enough for both groups, and no maximum at all.
    EXPECT_NO_THROW(build(2 * kOneUnit));
    EXPECT_NO_THROW(build(std::nullopt));
}

TEST(KvCacheManagerV2ColdPageTest, FallenPagesRetainHighestPriorityAcrossLifecycleQueues)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto config = makeSingleColdSlotConfig();
    auto manager = std::make_shared<KvCacheManager>(std::move(config));
    auto& storage = manager->storage();
    CacheLevel const coldLevel{1};
    ASSERT_EQ(storage.numPoolGroups(kHotLevel), PoolGroupIndex{1});
    ASSERT_EQ(storage.numPoolGroups(coldLevel), PoolGroupIndex{1});
    ASSERT_EQ(storage.getStatistics(coldLevel).total, 1);

    TypedVec<LifeCycleId, SlotCount> oneSlotPerLifeCycle(LifeCycleId{2}, 1);
    auto hotSlots = storage.newGpuSlots(oneSlotPerLifeCycle);
    auto highPriorityPage = makeCommittedPage(
        *manager, storage, kHotLevel, hotSlots[LifeCycleId{0}].front(), LifeCycleId{0}, /*priority=*/100);
    auto lowPriorityPage = makeCommittedPage(
        *manager, storage, kHotLevel, hotSlots[LifeCycleId{1}].front(), LifeCycleId{1}, /*priority=*/1);

    TypedVec<PoolGroupIndex, SlotCount> evictBoth(storage.numPoolGroups(kHotLevel), 2);
    storage.forceEvict(kHotLevel, evictBoth);

    EXPECT_EQ(highPriorityPage->cacheLevel, coldLevel);
    EXPECT_EQ(lowPriorityPage->cacheLevel, kHotLevel);
}

TEST(KvCacheManagerV2ColdPageTest, RecursiveFallenPageMergeResortsByPriority)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto config = makeSingleColdSlotConfig();
    config.cacheTiers.emplace_back(HostCacheTierConfig{HostMem::sizeGranularity()});
    auto manager = std::make_shared<KvCacheManager>(std::move(config));
    auto& storage = manager->storage();
    CacheLevel const firstColdLevel{1};
    CacheLevel const lastColdLevel{2};
    ASSERT_EQ(storage.getStatistics(firstColdLevel).total, 1);
    ASSERT_EQ(storage.getStatistics(lastColdLevel).total, 1);

    TypedVec<LifeCycleId, SlotCount> oneSlotForSecondLifeCycle(LifeCycleId{2}, 0);
    oneSlotForSecondLifeCycle[LifeCycleId{1}] = 1;
    auto coldSlots = storage.newSlots(firstColdLevel, oneSlotForSecondLifeCycle);
    auto highestPriorityPage = makeCommittedPage(*manager, storage, firstColdLevel, coldSlots[LifeCycleId{1}].front(),
        LifeCycleId{1}, /*priority=*/100, /*tokenBase=*/0);

    TypedVec<LifeCycleId, SlotCount> oneSlotPerLifeCycle(LifeCycleId{2}, 1);
    auto hotSlots = storage.newGpuSlots(oneSlotPerLifeCycle);
    auto middlePriorityPage = makeCommittedPage(*manager, storage, kHotLevel, hotSlots[LifeCycleId{0}].front(),
        LifeCycleId{0}, /*priority=*/50, /*tokenBase=*/100);
    auto lowestPriorityPage = makeCommittedPage(*manager, storage, kHotLevel, hotSlots[LifeCycleId{1}].front(),
        LifeCycleId{1}, /*priority=*/1, /*tokenBase=*/200);

    TypedVec<PoolGroupIndex, SlotCount> evictBoth(storage.numPoolGroups(kHotLevel), 2);
    storage.forceEvict(kHotLevel, evictBoth);

    EXPECT_EQ(middlePriorityPage->cacheLevel, firstColdLevel);
    EXPECT_EQ(highestPriorityPage->cacheLevel, lastColdLevel);
    EXPECT_EQ(lowestPriorityPage->cacheLevel, kHotLevel);
}

TEST(KvCacheManagerV2ColdPageTest, SparseHistoryPassesThroughTheCodec)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto codec = std::make_unique<RecordingColdPageCodec>();
    auto* codecPtr = codec.get();
    auto manager = std::make_shared<KvCacheManager>(makeSparseTieredConfig(), nullptr, std::move(codec));
    auto& storage = manager->storage();
    LifeCycleId const lifeCycle{0};
    LayerGroupId const layerGroup{lifeCycle.value()};
    CacheLevel const coldLevel{1};
    TypedVec<LifeCycleId, SlotCount> oneSlot(LifeCycleId{1}, 1);

    // The arrangement this test is about: the sparse buffer's *hot* pages are host memory,
    // sitting in a GPU-tier group beside a device-backed pool. Without this the test would
    // pass for a dense life cycle too, and prove nothing.
    PoolGroupIndex const hotPg = storage.getPoolGroupIndex(kHotLevel, lifeCycle);
    ASSERT_EQ(storage.cacheTier(kHotLevel), CacheTier::GPU_MEM);
    auto const hotPools = storage.slotSize(kHotLevel, hotPg);
    ASSERT_EQ(hotPools.size(), PoolIndex{2}) << "a sparse pool beside a device-backed one";
    int sparsePools = 0;
    for (PoolIndex pool{0}; pool < hotPools.size(); ++pool)
    {
        // A pool whose medium differs from its level's tier is the host-backed one.
        sparsePools += storage.poolMedium(kHotLevel, hotPg, pool) != storage.cacheTier(kHotLevel) ? 1 : 0;
    }
    ASSERT_EQ(sparsePools, 1) << "exactly one of the group's pools holds host-backed pages";

    // A hot page of the sparse life cycle. Host-backed, but an ordinary hot page: locked at
    // the hot level and migratable like any other.
    auto hotSlots = storage.newSlots(kHotLevel, oneSlot);
    auto page = makeCommittedPage(*manager, storage, kHotLevel, hotSlots[lifeCycle].front());
    storage.excludeFromEviction(*page);
    EXPECT_EQ(codecPtr->encoded(layerGroup), 0U);

    // Out of the hot tier: crossing the boundary is what invokes the codec.
    storage.batchedMigrate(coldLevel, {page}, {});
    EXPECT_EQ(page->cacheLevel, coldLevel);
    EXPECT_EQ(codecPtr->encoded(layerGroup), 1U) << "sparse history must reach the codec on demotion";

    // And back, which is the decode half.
    storage.batchedMigrate(kHotLevel, {page}, {});
    EXPECT_EQ(page->cacheLevel, kHotLevel);
    EXPECT_EQ(codecPtr->decoded(layerGroup), 1U) << "sparse history must reach the codec on promotion";
    page->readyEvent.synchronize();
}

//! Best-effort resize must work while an ACTIVE KvCache exists without relocating any HELD/LOCKED
//! page: tail free slots and DROPPABLE committed pages above the highest immovable slot are
//! reclaimed and returned to the CUDA driver, while the ACTIVE cache's page indices and GPU data
//! stay intact, and best-effort expand can grow the GPU quota back while still ACTIVE.
TEST(KvCacheManagerV2ColdPageTest, BestEffortsResizeWithActiveKvCache)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    FuncGuard streamGuard([&] { cudaStreamDestroy(stream); });

    constexpr size_t kInitialQuota = size_t{64} << 20;
    constexpr size_t kShrinkTarget = size_t{16} << 20;
    constexpr size_t kSlotBufBytes = size_t{512} << 10; // 1 MiB per slot across K+V

    KVCacheManagerConfig config;
    config.tokensPerBlock = 16;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{kInitialQuota});
    AttentionLayerConfig layer;
    layer.layerId = LayerId{0};
    layer.buffers.push_back(BufferConfig{DataRole{"key"}, kSlotBufBytes});
    layer.buffers.push_back(BufferConfig{DataRole{"value"}, kSlotBufBytes});
    config.layers.emplace_back(std::move(layer));

    auto manager = std::make_shared<KvCacheManager>(std::move(config));
    auto& storage = manager->storage();
    auto const lg = manager->getLayerGroupId(LayerId{0});
    auto const pgIdx = storage.getPoolGroupIndex(kHotLevel, lg);
    auto const initialQuota = manager->getQuota(kHotLevel);
    ASSERT_GE(initialQuota, kInitialQuota);

    auto copyPages = [](Span<int const> span) { return std::vector<int>(span.begin(), span.end()); };

    // Create an ACTIVE cache holding slots at the front of the pool and stamp its first slot.
    auto active = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(active->resume(stream));
    ASSERT_TRUE(active->resize(config.tokensPerBlock * 2));
    auto const activePagesBefore = copyPages(active->getBasePageIndices(lg));
    ASSERT_EQ(activePagesBefore.size(), 2U);
    auto const slot0Addr
        = std::get<MemAddress>(storage.slotAddress(kHotLevel, pgIdx, SlotId{activePagesBefore[0]}, PoolIndex{0}));
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(slot0Addr), 0x5A, kSlotBufBytes, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    // Strict resize must still reject ACTIVE caches.
    EXPECT_THROW(manager->resize(kHotLevel, kShrinkTarget, /*bestEfforts=*/false), std::exception);

    // Commit DROPPABLE blocks into ascending slots (growing one block at a time, as in decode)
    // so tail shrink drops the tail suffix while preserving the committed prefix below the cutoff.
    std::vector<TokenIdExt> seedTokens;
    {
        auto seed = manager->createKvCache({}, {}, 2);
        ASSERT_TRUE(seed->resume(stream));
        constexpr int kSeedBlocks = 32;
        for (int b = 1; b <= kSeedBlocks; ++b)
        {
            ASSERT_TRUE(seed->resize(config.tokensPerBlock * b));
        }
        seedTokens.reserve(static_cast<size_t>(config.tokensPerBlock * kSeedBlocks));
        for (int i = 0; i < config.tokensPerBlock * kSeedBlocks; ++i)
        {
            seedTokens.emplace_back(TokenId{1000 + i});
        }
        seed->commit(TokenSpan{seedTokens.data(), static_cast<int>(seedTokens.size())});
        seed->close();
    }

    size_t const physicalBeforeShrink = KvCacheIntrospection::gpuPhysicalBytes(*manager);

    EXPECT_TRUE(manager->resize(kHotLevel, kShrinkTarget, /*bestEfforts=*/true));
    auto const shrunkQuota = manager->getQuota(kHotLevel);
    EXPECT_LT(shrunkQuota, initialQuota);
    EXPECT_LE(shrunkQuota, kShrinkTarget);

    // Physical VMM chunks must have been released back to the CUDA driver (not left cached in
    // PooledPhysMemAllocator). Measured via manager-scoped introspection to avoid external GPU noise.
    size_t const physicalAfterShrink = KvCacheIntrospection::gpuPhysicalBytes(*manager);
    EXPECT_LT(physicalAfterShrink, physicalBeforeShrink);
    EXPECT_EQ(physicalAfterShrink, shrunkQuota);

    // The ACTIVE cache's page indices and payload must be untouched.
    EXPECT_EQ(copyPages(active->getBasePageIndices(lg)), activePagesBefore);
    std::vector<uint8_t> hostBuf(kSlotBufBytes, 0);
    ASSERT_EQ(
        cudaMemcpy(hostBuf.data(), reinterpret_cast<void const*>(slot0Addr), kSlotBufBytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_TRUE(std::all_of(hostBuf.begin(), hostBuf.end(), [](uint8_t b) { return b == 0x5A; }));

    // Best-effort expand while ACTIVE must restore the original quota without relocating pages.
    EXPECT_TRUE(manager->resize(kHotLevel, initialQuota, /*bestEfforts=*/true));
    EXPECT_EQ(manager->getQuota(kHotLevel), initialQuota);
    EXPECT_EQ(copyPages(active->getBasePageIndices(lg)), activePagesBefore);
    std::fill(hostBuf.begin(), hostBuf.end(), uint8_t{0});
    ASSERT_EQ(
        cudaMemcpy(hostBuf.data(), reinterpret_cast<void const*>(slot0Addr), kSlotBufBytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_TRUE(std::all_of(hostBuf.begin(), hostBuf.end(), [](uint8_t b) { return b == 0x5A; }));

    // Pin a high slot in an ACTIVE cache and verify best-effort shrink stops above it instead of relocating.
    auto highPin = manager->createKvCache({}, {}, 3);
    ASSERT_TRUE(highPin->resume(stream));
    SlotCount const totalSlots = storage.getStatistics(kHotLevel, pgIdx).total;
    ASSERT_TRUE(highPin->resize(config.tokensPerBlock * static_cast<int>(totalSlots - 2)));
    auto const highPinPages = copyPages(highPin->getBasePageIndices(lg));
    EXPECT_FALSE(manager->resize(kHotLevel, kShrinkTarget, /*bestEfforts=*/true));
    EXPECT_EQ(manager->getQuota(kHotLevel), initialQuota);
    EXPECT_EQ(copyPages(highPin->getBasePageIndices(lg)), highPinPages);

    highPin->close();

    // Multi-group / partial-shrink & chunk-boundary free-run check:
    // Hold 19 slots total (`active` 2 + `midHold` 17 -> slots 0..18) so slot 19 sits free inside
    // the pinned 2 MiB VMM chunk [18, 20). Commit DROPPABLE blocks in ascending slot order
    // spanning slot 19 (pinned chunk) and slots >= 20 (higher chunks); shrinking below the held
    // slot must stop at the exact chunk boundary covering the held slot, preserving the committed
    // page in the pinned chunk and evicting committed pages in higher chunks.
    auto midHold = manager->createKvCache({}, {}, 4);
    ASSERT_TRUE(midHold->resume(stream));
    ASSERT_TRUE(midHold->resize(config.tokensPerBlock * 17));
    auto const midHoldPages = copyPages(midHold->getBasePageIndices(lg));

    SlotCount maxHeldSlot = 0;
    for (int idx : activePagesBefore)
    {
        maxHeldSlot = std::max(maxHeldSlot, SlotCount{idx});
    }
    for (int idx : midHoldPages)
    {
        maxHeldSlot = std::max(maxHeldSlot, SlotCount{idx});
    }
    size_t const gpuGran = tierAllocationGranularity(CacheTier::GPU_MEM, kInitialQuota);
    auto const poolSizes = storage.slotSize(kHotLevel, pgIdx);
    SlotCount expectedPinnedSlots = storage.getStatistics(kHotLevel, pgIdx).total;
    size_t expectedPartialQuota = 0;
    for (size_t sz : poolSizes)
    {
        size_t const chunkBytes = roundUp(slotCountToSizeT(maxHeldSlot + 1) * sz, gpuGran);
        expectedPinnedSlots = std::min(expectedPinnedSlots, slotCountValueFromSize(chunkBytes / sz));
        expectedPartialQuota += chunkBytes;
    }

    // Commit a chain of DROPPABLE pages in ascending slot order that starts inside the pinned
    // chunk and extends into higher chunks.
    std::vector<TokenIdExt> tailTokens;
    int expectedPreservedBlocks = 0;
    {
        auto tailSeed = manager->createKvCache({}, {}, 5);
        ASSERT_TRUE(tailSeed->resume(stream));
        constexpr int kTailBlocks = 12;
        for (int b = 1; b <= kTailBlocks; ++b)
        {
            ASSERT_TRUE(tailSeed->resize(config.tokensPerBlock * b));
        }
        auto const tailPages = copyPages(tailSeed->getBasePageIndices(lg));
        for (int idx : tailPages)
        {
            if (SlotCount{idx} < expectedPinnedSlots)
            {
                ++expectedPreservedBlocks;
            }
            else
            {
                break;
            }
        }
        ASSERT_GT(expectedPreservedBlocks, 0);
        ASSERT_LT(expectedPreservedBlocks, kTailBlocks);
        tailTokens.reserve(static_cast<size_t>(config.tokensPerBlock * kTailBlocks));
        for (int i = 0; i < config.tokensPerBlock * kTailBlocks; ++i)
        {
            tailTokens.emplace_back(TokenId{5000 + i});
        }
        tailSeed->commit(TokenSpan{tailTokens.data(), static_cast<int>(tailTokens.size())});
        tailSeed->close();
    }

    constexpr size_t kMidQuotaTarget = size_t{8} << 20;
    ASSERT_GT(expectedPartialQuota, kMidQuotaTarget);
    ASSERT_LT(expectedPartialQuota, initialQuota);
    EXPECT_TRUE(manager->resize(kHotLevel, kMidQuotaTarget, /*bestEfforts=*/true));
    auto const partialQuota = manager->getQuota(kHotLevel);
    EXPECT_EQ(partialQuota, expectedPartialQuota);
    EXPECT_EQ(storage.getStatistics(kHotLevel, pgIdx).total, expectedPinnedSlots);
    EXPECT_EQ(manager->probeReuse({}, TokenSpan{tailTokens.data(), static_cast<int>(tailTokens.size())}),
        expectedPreservedBlocks * config.tokensPerBlock);
    EXPECT_EQ(copyPages(midHold->getBasePageIndices(lg)), midHoldPages);
    EXPECT_EQ(copyPages(active->getBasePageIndices(lg)), activePagesBefore);

    // Best-effort expand back up from the partial quota while two ACTIVE caches exist.
    EXPECT_TRUE(manager->resize(kHotLevel, initialQuota, /*bestEfforts=*/true));
    EXPECT_EQ(manager->getQuota(kHotLevel), initialQuota);

    // Subtree-pruning safety: close `midHold` and synchronize `stream` so its released slots
    // (2..18) are ready for reuse before allocating `inverted`. One multi-block resize assigns
    // higher slots to earlier ordinals (parent >= cutoff, descendant < cutoff), so the parent
    // must be treated as immovable to avoid pruning descendants below the 8-slot cutoff.
    midHold->close();
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    {
        auto inverted = manager->createKvCache({}, {}, 6);
        ASSERT_TRUE(inverted->resume(stream));
        constexpr int kInvertedBlocks = 24;
        ASSERT_TRUE(inverted->resize(config.tokensPerBlock * kInvertedBlocks));
        auto const invPages = copyPages(inverted->getBasePageIndices(lg));
        ASSERT_GT(invPages.front(), invPages.back());
        ASSERT_GE(invPages.front(), 8);
        ASSERT_LT(*std::min_element(invPages.begin(), invPages.end()), 8);
        std::vector<TokenIdExt> invTokens;
        invTokens.reserve(static_cast<size_t>(config.tokensPerBlock * kInvertedBlocks));
        for (int i = 0; i < config.tokensPerBlock * kInvertedBlocks; ++i)
        {
            invTokens.emplace_back(TokenId{9000 + i});
        }
        inverted->commit(TokenSpan{invTokens.data(), static_cast<int>(invTokens.size())});
        inverted->close();

        // Target 8 MiB (8 slots): at least one descendant of block 0 sits below slot 8 while
        // block 0 sits above it, so the parent cannot be dropped without pruning the child.
        EXPECT_TRUE(manager->resize(kHotLevel, kMidQuotaTarget, /*bestEfforts=*/true));
        EXPECT_EQ(manager->probeReuse({}, TokenSpan{invTokens.data(), static_cast<int>(invTokens.size())}),
            kInvertedBlocks * config.tokensPerBlock);
        EXPECT_TRUE(manager->resize(kHotLevel, initialQuota, /*bestEfforts=*/true));
    }

    // Best-effort rounding down, constraint floor & newly-regrown GPU slot zeroing:
    // Close `active` and synchronize `stream` so its event-gated slots are immediately reusable
    // before `clearReusableBlocks()` and `active2->resize(...)` (preventing fresh tail slot ids
    // from pinning the pool above the 20-slot target under GPU contention). Then shrink with an
    // unaligned target (verifying downward quantization and idempotency), verify the hot-level
    // minBatchConstraints floor scaled by 1/maxUtilForResume, poison a tail slot, shrink past it,
    // regrow, and assert the regrown slot reads all zeros (no stale NaN/Inf bytes exposed to
    // attention tails).
    active->close();
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    manager->clearReusableBlocks();
    {
        auto active2 = manager->createKvCache({}, {}, 7);
        ASSERT_TRUE(active2->resume(stream));
        ASSERT_TRUE(active2->resize(config.tokensPerBlock * 2));
        auto const active2Pages = active2->getBasePageIndices(LayerGroupId{0});
        ASSERT_EQ(active2Pages.size(), 2U);
        for (auto const p : active2Pages)
        {
            ASSERT_LT(p, 20);
        }

        constexpr size_t kUnalignedTarget = (size_t{20} << 20) + (size_t{512} << 10);
        size_t const expectedRoundedDown = roundDown(kUnalignedTarget, gpuGran);
        EXPECT_TRUE(manager->resize(kHotLevel, kUnalignedTarget, /*bestEfforts=*/true));
        size_t const firstUnalignedQuota = manager->getQuota(kHotLevel);
        EXPECT_LE(firstUnalignedQuota, expectedRoundedDown);
        // Repeating the same unaligned target must not oscillate across a granule boundary.
        EXPECT_TRUE(manager->resize(kHotLevel, kUnalignedTarget, /*bestEfforts=*/true));
        EXPECT_EQ(manager->getQuota(kHotLevel), firstUnalignedQuota);

        // Optional hot-level minBatchConstraints floor prevents shrinking below one max-length
        // request plus maxUtilForResume headroom (ceil(24 / 0.97) == 25 slots).
        EXPECT_TRUE(manager->resize(kHotLevel, initialQuota, /*bestEfforts=*/true));
        EXPECT_EQ(manager->getQuota(kHotLevel), initialQuota);
        BatchDesc minReqBatch;
        KVCacheDesc minReqDesc;
        minReqDesc.capacity = config.tokensPerBlock * 24;
        minReqDesc.historyLength = 0;
        minReqBatch.kvCaches.push_back(minReqDesc);
        EXPECT_TRUE(manager->resize(kHotLevel, size_t{8} << 20, /*bestEfforts=*/true, {minReqBatch}));
        SlotCount const flooredSlots = storage.getStatistics(kHotLevel, pgIdx).total;
        EXPECT_GE(flooredSlots, 25);
        EXPECT_LT(manager->getQuota(kHotLevel), initialQuota);
        // Already at the floor: another shrink with the same floor refuses without dropping pages.
        EXPECT_FALSE(manager->resize(kHotLevel, size_t{8} << 20, /*bestEfforts=*/true, {minReqBatch}));
        EXPECT_EQ(storage.getStatistics(kHotLevel, pgIdx).total, flooredSlots);

        // Poison the highest slot before shrinking further, then regrow and verify zeroing.
        SlotCount const slotsBeforePoison = storage.getStatistics(kHotLevel, pgIdx).total;
        SlotId const tailSlot{slotsBeforePoison - 1};
        auto const tailAddr = std::get<MemAddress>(storage.slotAddress(kHotLevel, pgIdx, tailSlot, PoolIndex{0}));
        ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(tailAddr), 0xFF, kSlotBufBytes, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        EXPECT_TRUE(manager->resize(kHotLevel, size_t{8} << 20, /*bestEfforts=*/true));
        EXPECT_LT(storage.getStatistics(kHotLevel, pgIdx).total, slotsBeforePoison);

        EXPECT_TRUE(manager->resize(kHotLevel, initialQuota, /*bestEfforts=*/true));
        EXPECT_EQ(manager->getQuota(kHotLevel), initialQuota);
        std::vector<uint8_t> regrownBuf(kSlotBufBytes, 0xAA);
        auto const regrownAddr = std::get<MemAddress>(storage.slotAddress(kHotLevel, pgIdx, tailSlot, PoolIndex{0}));
        ASSERT_EQ(cudaMemcpy(regrownBuf.data(), reinterpret_cast<void const*>(regrownAddr), kSlotBufBytes,
                      cudaMemcpyDeviceToHost),
            cudaSuccess);
        EXPECT_TRUE(std::all_of(regrownBuf.begin(), regrownBuf.end(), [](uint8_t b) { return b == 0; }));
        active2->close();
    }

    // Asymmetric multi-pool-group shrink and restore: when group B is pinned by a live tail page
    // while group A shrinks, expanding back to the original quota must repay group A to its exact
    // pre-shrink slot count instead of re-proportioning with the skewed post-shrink ratio.
    {
        KVCacheManagerConfig twoGroupCfg;
        twoGroupCfg.tokensPerBlock = 16;
        constexpr size_t kTwoGroupQuota = size_t{32} << 20;
        twoGroupCfg.cacheTiers.emplace_back(GpuCacheTierConfig{kTwoGroupQuota});
        // Two distinct pool groups (different slot sizes -> separate hot pool groups).
        AttentionLayerConfig layerA;
        layerA.layerId = LayerId{0};
        layerA.buffers.push_back(BufferConfig{DataRole{"key"}, size_t{512} << 10});
        twoGroupCfg.layers.emplace_back(std::move(layerA));

        AttentionLayerConfig layerB;
        layerB.layerId = LayerId{1};
        layerB.slidingWindowSize = 64;
        layerB.buffers.push_back(BufferConfig{DataRole{"key"}, size_t{512} << 10});
        layerB.buffers.push_back(BufferConfig{DataRole{"value"}, size_t{512} << 10});
        twoGroupCfg.layers.emplace_back(std::move(layerB));
        twoGroupCfg.initialPoolRatio = std::vector<float>{0.5F, 0.5F};

        auto mgr2 = std::make_shared<KvCacheManager>(std::move(twoGroupCfg));
        auto const& st2 = mgr2->storage();
        ASSERT_EQ(st2.numPoolGroups(kHotLevel), PoolGroupIndex{2});
        PoolGroupIndex const pgA = st2.getPoolGroupIndex(kHotLevel, mgr2->getLayerGroupId(LayerId{0}));
        PoolGroupIndex const pgB = st2.getPoolGroupIndex(kHotLevel, mgr2->getLayerGroupId(LayerId{1}));
        ASSERT_NE(pgA, pgB);
        SlotCount const initSlotsA = st2.getStatistics(kHotLevel, pgA).total;
        SlotCount const initSlotsB = st2.getStatistics(kHotLevel, pgB).total;
        size_t const initQuota2 = mgr2->getQuota(kHotLevel);

        // Allocate all of group B so a live page sits in group B's tail while group A is smaller
        // (group B uses 1 MiB/slot, group A uses 512 KiB/slot -> allocating initSlotsB - 1 blocks
        // pins group B's tail while leaving group A's upper half free).
        auto holdB = mgr2->createKvCache({}, {}, 10);
        ASSERT_TRUE(holdB->resume(stream));
        ASSERT_TRUE(holdB->resize(16 * static_cast<int>(initSlotsB - 1)));
        EXPECT_TRUE(mgr2->resize(kHotLevel, initQuota2 / 4, /*bestEfforts=*/true));
        EXPECT_EQ(st2.getStatistics(kHotLevel, pgB).total, initSlotsB);
        EXPECT_LT(st2.getStatistics(kHotLevel, pgA).total, initSlotsA);

        // Repay back to the original quota: group A must recover its full pre-shrink slot count
        // and group B must stay at its pre-shrink slot count (not grow past initSlotsB).
        EXPECT_TRUE(mgr2->resize(kHotLevel, initQuota2, /*bestEfforts=*/true));
        EXPECT_EQ(mgr2->getQuota(kHotLevel), initQuota2);
        EXPECT_EQ(st2.getStatistics(kHotLevel, pgA).total, initSlotsA);
        EXPECT_EQ(st2.getStatistics(kHotLevel, pgB).total, initSlotsB);
        holdB->close();

        // Two-group proportional partial restore: halve both groups, then restore to the midpoint
        // (0.75 * initQuota2) and assert both groups regain ~half their deficit within one granule.
        EXPECT_TRUE(mgr2->resize(kHotLevel, initQuota2 / 2, /*bestEfforts=*/true));
        EXPECT_EQ(mgr2->getQuota(kHotLevel), initQuota2 / 2);
        SlotCount const halfSlotsA = st2.getStatistics(kHotLevel, pgA).total;
        SlotCount const halfSlotsB = st2.getStatistics(kHotLevel, pgB).total;
        EXPECT_LT(halfSlotsA, initSlotsA);
        EXPECT_LT(halfSlotsB, initSlotsB);

        size_t const threeQuarterQuota = (initQuota2 * 3) / 4;
        EXPECT_TRUE(mgr2->resize(kHotLevel, threeQuarterQuota, /*bestEfforts=*/true));
        EXPECT_EQ(mgr2->getQuota(kHotLevel), threeQuarterQuota);
        SlotCount const midSlotsA = st2.getStatistics(kHotLevel, pgA).total;
        SlotCount const midSlotsB = st2.getStatistics(kHotLevel, pgB).total;
        EXPECT_GT(midSlotsA, halfSlotsA);
        EXPECT_LT(midSlotsA, initSlotsA);
        EXPECT_GT(midSlotsB, halfSlotsB);
        EXPECT_LT(midSlotsB, initSlotsB);
        SlotCount const granSlotsA = slotCountValueFromSize(gpuGran / (size_t{512} << 10));
        SlotCount const granSlotsB = slotCountValueFromSize(gpuGran / (size_t{1} << 20));
        EXPECT_NEAR(midSlotsA, (halfSlotsA + initSlotsA) / 2, granSlotsA);
        EXPECT_NEAR(midSlotsB, (halfSlotsB + initSlotsB) / 2, granSlotsB);
        // Completing the restore still recovers both groups' exact pre-shrink slot counts.
        EXPECT_TRUE(mgr2->resize(kHotLevel, initQuota2, /*bestEfforts=*/true));
        EXPECT_EQ(st2.getStatistics(kHotLevel, pgA).total, initSlotsA);
        EXPECT_EQ(st2.getStatistics(kHotLevel, pgB).total, initSlotsB);

        // Two-group floor-before-ratio-split: request a 24 MiB total quota with a decode-step
        // minBatchConstraints batch whose full-attention group A needs 24 blocks (25 slots ->
        // 14 MiB), while SWA group B (window=64, tokensPerBlock=16) needs only ~6 slots (8 MiB).
        // Because the floor is folded into ratioToSlotCountList BEFORE splitting, group B absorbs
        // the remaining cut and the level hits the exact 24 MiB requested target instead of staying
        // at 26 MiB.
        BatchDesc floorBatch;
        KVCacheDesc floorDesc;
        floorDesc.capacity = 16 * 24;
        floorDesc.historyLength = floorDesc.capacity - 16;
        floorBatch.kvCaches.push_back(floorDesc);
        size_t const flooredTarget = size_t{24} << 20;
        EXPECT_TRUE(mgr2->resize(kHotLevel, flooredTarget, /*bestEfforts=*/true, {floorBatch}));
        EXPECT_EQ(mgr2->getQuota(kHotLevel), flooredTarget);
        EXPECT_GE(st2.getStatistics(kHotLevel, pgA).total, 25);
        EXPECT_LT(st2.getStatistics(kHotLevel, pgB).total, initSlotsB);

        // Floor exceeding a group's current size: cap each group's floor at its current capacity so
        // an oversized constraint does not steal budget from other elastic groups or throw.
        EXPECT_TRUE(mgr2->resize(kHotLevel, initQuota2, /*bestEfforts=*/true));
        BatchDesc hugeBatch;
        KVCacheDesc hugeDesc;
        hugeDesc.capacity = 16 * static_cast<int>(initSlotsA + 16);
        hugeDesc.historyLength = hugeDesc.capacity - 16;
        hugeBatch.kvCaches.push_back(hugeDesc);
        EXPECT_TRUE(mgr2->resize(kHotLevel, flooredTarget, /*bestEfforts=*/true, {hugeBatch}));
        EXPECT_EQ(st2.getStatistics(kHotLevel, pgA).total, initSlotsA);
        EXPECT_EQ(mgr2->getQuota(kHotLevel), flooredTarget);
        EXPECT_LT(st2.getStatistics(kHotLevel, pgB).total, initSlotsB);

        // Invalid minBatchConstraints (history > capacity) and non-best-effort / cold-level usage
        // must be rejected rather than silently ignored.
        BatchDesc invalidBatch;
        KVCacheDesc invalidDesc;
        invalidDesc.capacity = 16;
        invalidDesc.historyLength = 32;
        invalidBatch.kvCaches.push_back(invalidDesc);
        EXPECT_THROW(mgr2->resize(kHotLevel, flooredTarget, /*bestEfforts=*/true, {invalidBatch}), std::exception);
        EXPECT_THROW(mgr2->resize(kHotLevel, flooredTarget, /*bestEfforts=*/false, {floorBatch}), std::exception);
    }
}

//! Best-effort expand past a host tier's max_quota clamps to max_quota without failing, and
//! returns false only when already at the bound and no progress is possible.
TEST(KvCacheManagerV2ColdPageTest, BestEffortsExpandClampsToMaxQuota)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    constexpr size_t kQuota = size_t{64} << 20;
    constexpr size_t kMaxQuota = size_t{128} << 20;

    // Starting at 64 MiB registers [0, 32 MiB) and [32 MiB, 64 MiB). Expanding to 128 MiB adds two
    // 32 MiB registrations; shrinking toward 1 byte releases the aligned tail while keeping the
    // live [0, 32 MiB) registration intact without splitting/re-registering it.
    {
        auto config = makeSplitColdGroupingConfig();
        config.cacheTiers[1] = HostCacheTierConfig{kQuota, kMaxQuota};
        auto manager = std::make_shared<KvCacheManager>(std::move(config));
        auto& storage = manager->storage();
        CacheLevel const coldLevel{1};
        size_t const expectedMinQuota
            = static_cast<size_t>(storage.numPoolGroups(coldLevel).value()) * HostMem::sizeGranularity();
        ASSERT_GE(expectedMinQuota, HostMem::sizeGranularity());

        EXPECT_TRUE(manager->resize(coldLevel, kMaxQuota * 2, /*bestEfforts=*/true));
        EXPECT_EQ(manager->getQuota(coldLevel), kMaxQuota);
        EXPECT_FALSE(manager->resize(coldLevel, kMaxQuota * 2, /*bestEfforts=*/true));
        EXPECT_EQ(manager->getQuota(coldLevel), kMaxQuota);

        // Stamp a low host slot and verify its CUDA host registration and payload survive shrink.
        PoolGroupIndex const coldPg{0};
        auto const coldSlotBytes = storage.slotSize(coldLevel, coldPg).at(PoolIndex{0});
        auto const hostSlot0Addr
            = std::get<MemAddress>(storage.slotAddress(coldLevel, coldPg, SlotId{0}, PoolIndex{0}));
        std::fill_n(reinterpret_cast<uint8_t*>(hostSlot0Addr), coldSlotBytes, uint8_t{0x3C});

        EXPECT_TRUE(manager->resize(coldLevel, size_t{1}, /*bestEfforts=*/true));
        auto const minAchieved = manager->getQuota(coldLevel);
        EXPECT_GE(minAchieved, expectedMinQuota);
        EXPECT_EQ(minAchieved, HostMemBacking::commitChunkSize());
        EXPECT_LT(minAchieved, kMaxQuota);
        EXPECT_FALSE(manager->resize(coldLevel, size_t{1}, /*bestEfforts=*/true));
        EXPECT_EQ(manager->getQuota(coldLevel), minAchieved);

        unsigned int hostFlags = 0;
        EXPECT_EQ(cudaHostGetFlags(&hostFlags, reinterpret_cast<void*>(hostSlot0Addr)), cudaSuccess);
        void* devTmp = nullptr;
        ASSERT_EQ(cudaMalloc(&devTmp, coldSlotBytes), cudaSuccess);
        FuncGuard devGuard([&] { cudaFree(devTmp); });
        ASSERT_EQ(
            cudaMemcpy(devTmp, reinterpret_cast<void const*>(hostSlot0Addr), coldSlotBytes, cudaMemcpyHostToDevice),
            cudaSuccess);
        std::vector<uint8_t> readBack(coldSlotBytes, 0);
        ASSERT_EQ(cudaMemcpy(readBack.data(), devTmp, coldSlotBytes, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_TRUE(std::all_of(readBack.begin(), readBack.end(), [](uint8_t b) { return b == 0x3C; }));
    }

    // Starting at one allocation unit creates a single prefix registration covering the min_slots
    // floor, so growing to kMaxQuota and shrinking to 1 byte clamps cleanly to exact minQuota.
    {
        auto config = makeSplitColdGroupingConfig();
        size_t const oneUnit = HostMem::sizeGranularity();
        config.cacheTiers[1] = HostCacheTierConfig{oneUnit, kMaxQuota};
        auto manager = std::make_shared<KvCacheManager>(std::move(config));
        auto const& storage = manager->storage();
        CacheLevel const coldLevel{1};
        size_t const expectedMinQuota
            = static_cast<size_t>(storage.numPoolGroups(coldLevel).value()) * HostMem::sizeGranularity();
        ASSERT_EQ(expectedMinQuota, oneUnit);

        EXPECT_TRUE(manager->resize(coldLevel, kMaxQuota, /*bestEfforts=*/true));
        EXPECT_EQ(manager->getQuota(coldLevel), kMaxQuota);

        EXPECT_TRUE(manager->resize(coldLevel, size_t{1}, /*bestEfforts=*/true));
        EXPECT_EQ(manager->getQuota(coldLevel), expectedMinQuota);
        EXPECT_FALSE(manager->resize(coldLevel, size_t{1}, /*bestEfforts=*/true));
        EXPECT_EQ(manager->getQuota(coldLevel), expectedMinQuota);
    }

    // Best-effort expand on a hot GPU level with a host-backed sparse pool must stay within
    // hostSparsePoolQuota / HostMem::mVmSize instead of throwing an uncaught reservation error.
    {
        auto config = makeSparseTieredConfig();
        constexpr size_t kSparseQuota = size_t{64} << 20;
        config.hostSparsePoolQuota = kSparseQuota;
        config.cacheTiers[0] = GpuCacheTierConfig{size_t{4} << 20};
        auto manager = std::make_shared<KvCacheManager>(std::move(config));
        auto const& storage = manager->storage();
        PoolGroupIndex const hotPg{0};
        SlotCount const initialSlots = storage.getStatistics(kHotLevel, hotPg).total;
        // Requesting a much larger GPU quota must cap at hostSparsePoolQuota without throwing.
        EXPECT_NO_THROW((void) manager->resize(kHotLevel, size_t{128} << 20, /*bestEfforts=*/true));
        SlotCount const expandedSlots = storage.getStatistics(kHotLevel, hotPg).total;
        EXPECT_GE(expandedSlots, initialSlots);
        EXPECT_LE(static_cast<size_t>(expandedSlots) * (size_t{2} << 20), kSparseQuota);
        // Repeating once capped makes no further progress and returns false without throwing.
        EXPECT_FALSE(manager->resize(kHotLevel, size_t{256} << 20, /*bestEfforts=*/true));
        EXPECT_EQ(storage.getStatistics(kHotLevel, hotPg).total, expandedSlots);
    }
}

KVCacheManagerConfig makeHostDiskTierConfig(DiskCacheTierConfig disk)
{
    auto config = makeConfig();
    config.cacheTiers.emplace_back(HostCacheTierConfig{4 << 20});
    config.cacheTiers.emplace_back(std::move(disk));
    return config;
}

class KvCacheManagerV2DiskIoTest : public ::testing::Test
{
protected:
    static constexpr uint8_t kPattern = 0x5A;
    static constexpr CacheLevel kHostLevel{1};
    static constexpr CacheLevel kDiskLevel{2};

    void SetUp() override
    {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        ASSERT_EQ(cudaStreamCreate(&mStream), cudaSuccess);
        setDiskIoPausedForTesting(false);
        injectDiskIoFaultsForTesting(0, 0);
        delayBackgroundDiskWritesForTesting(0.0);
    }

    void TearDown() override
    {
        setDiskIoPausedForTesting(false);
        injectDiskIoFaultsForTesting(0, 0);
        delayBackgroundDiskWritesForTesting(0.0);
        if (mManager)
        {
            mManager->shutdown();
        }
        cudaStreamDestroy(mStream);
    }

    static DiskCacheTierConfig defaultAsyncDiskConfig()
    {
        DiskCacheTierConfig disk{4 << 20, "/tmp"};
        disk.numIoThreads = 4;
        disk.directIo = true;
        return disk;
    }

    void makeManager(DiskCacheTierConfig disk = defaultAsyncDiskConfig())
    {
        mManager = std::make_shared<KvCacheManager>(makeHostDiskTierConfig(std::move(disk)));
        mLifeCycle = mManager->getLayerGroupId(LayerId{0});
        static_cast<void>(mManager->getAndResetDiskIoStats());
    }

    StorageManager& storage()
    {
        return mManager->storage();
    }

    static TokenSpan makeTokenSpan(std::vector<TokenIdExt>& tokens, int numTokens, int firstToken = 0)
    {
        tokens.clear();
        for (int i = 0; i < numTokens; ++i)
        {
            tokens.emplace_back(TokenId{firstToken + i});
        }
        return TokenSpan{tokens.data(), numTokens};
    }

    std::vector<CommittedPage*> commitPrefix(TokenSpan tokens, int numTokens)
    {
        auto source = mManager->createKvCache({}, {}, mNextCacheId++);
        if (!source->resume(reinterpret_cast<CUstream>(mStream)) || !source->resize(numTokens))
        {
            ADD_FAILURE() << "commitPrefix failed to resume or resize source cache";
            source->close();
            return {};
        }
        auto const group = storage().getPoolGroupIndex(kHotLevel, mLifeCycle);
        auto const pageBytes = storage().slotSize(group)[PoolIndex{0}];
        auto const pageIndices = source->getBasePageIndices(mLifeCycle);
        for (int i = 0; i < numTokens / 4; ++i)
        {
            auto const address
                = std::get<MemAddress>(storage().slotAddress(kHotLevel, group, SlotId{pageIndices[i]}, PoolIndex{0}));
            uint8_t const expected = static_cast<uint8_t>(kPattern + (i & 0x3F));
            EXPECT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), expected, pageBytes, mStream), cudaSuccess);
        }
        source->commit(tokens);
        std::vector<CommittedPage*> pages;
        for (auto const& block : source->blocks())
        {
            if (block.treeBlock && block.treeBlock->getPage(mLifeCycle) != nullptr)
            {
                pages.push_back(block.treeBlock->getPage(mLifeCycle));
            }
        }
        source->close();
        return pages;
    }

    void pressure(CacheLevel level)
    {
        auto const group = storage().getPoolGroupIndex(level, mLifeCycle);
        TypedVec<PoolGroupIndex, SlotCount> goals(storage().numPoolGroups(level), SlotCount{0});
        goals[group] = storage().getStatistics(level, group).total;
        storage().prepareFreeSlots(level, goals);
    }

    cudaStream_t mStream{};
    std::shared_ptr<KvCacheManager> mManager;
    LifeCycleId mLifeCycle{0};
    int mNextCacheId{1};
};

TEST_F(KvCacheManagerV2DiskIoTest, DiskTierAlignsDefaultColdPagesToDirectIoBoundary)
{
    auto config = makeHostDiskTierConfig(defaultAsyncDiskConfig());
    // 4096 + 1024 = 5120 bytes on GPU -> aligned up to 8192 bytes on cold tiers for O_DIRECT.
    std::get<AttentionLayerConfig>(config.layers.front()).buffers.push_back(BufferConfig{"score", 1024, std::nullopt});
    mManager = std::make_shared<KvCacheManager>(std::move(config));
    mLifeCycle = mManager->getLayerGroupId(LayerId{0});

    auto const hostGroup = storage().getPoolGroupIndex(kHostLevel, mLifeCycle);
    auto const diskGroup = storage().getPoolGroupIndex(kDiskLevel, mLifeCycle);
    auto const hostSlotBytes = storage().slotSize(kHostLevel, hostGroup).at(PoolIndex{0});
    auto const diskSlotBytes = storage().slotSize(kDiskLevel, diskGroup).at(PoolIndex{0});
    EXPECT_EQ(hostSlotBytes, 8192U);
    EXPECT_EQ(diskSlotBytes, 8192U);
    EXPECT_EQ(diskSlotBytes % kDirectIoAlignment, 0U);
    mManager->shutdown();
    mManager.reset();

    // Default (directIo = false) keeps compact unaligned cold pages.
    auto bufferedDisk = defaultAsyncDiskConfig();
    bufferedDisk.directIo = false;
    auto bufferedConfig = makeHostDiskTierConfig(std::move(bufferedDisk));
    std::get<AttentionLayerConfig>(bufferedConfig.layers.front())
        .buffers.push_back(BufferConfig{"score", 1024, std::nullopt});
    mManager = std::make_shared<KvCacheManager>(std::move(bufferedConfig));
    mLifeCycle = mManager->getLayerGroupId(LayerId{0});
    EXPECT_EQ(
        storage().slotSize(kHostLevel, storage().getPoolGroupIndex(kHostLevel, mLifeCycle)).at(PoolIndex{0}), 5120U);
    EXPECT_EQ(
        storage().slotSize(kDiskLevel, storage().getPoolGroupIndex(kDiskLevel, mLifeCycle)).at(PoolIndex{0}), 5120U);
}

TEST_F(KvCacheManagerV2DiskIoTest, UnfencedPrefetchHoldsNoGpuStreamAndRestoresData)
{
    makeManager();
    auto const apiLock = mManager->lockExclusive();
    std::vector<TokenIdExt> tokens;
    auto const tokenSpan = makeTokenSpan(tokens, 8);
    auto const pages = commitPrefix(tokenSpan, 8);
    ASSERT_EQ(pages.size(), 2U);
    pressure(kHotLevel);
    pressure(kHostLevel);
    storage().flushDiskIo();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Poison freed GPU slots before restore so a skipped host->GPU copy cannot pass with stale bytes.
    {
        auto const hotGroup = storage().getPoolGroupIndex(kHotLevel, mLifeCycle);
        auto const hotFree = storage().getStatistics(kHotLevel, hotGroup).free;
        auto const hotPageBytes = storage().slotSize(hotGroup)[PoolIndex{0}];
        auto poisonSlots = storage().newGpuSlots(TypedVec<LifeCycleId, SlotCount>(LifeCycleId{1}, hotFree));
        for (auto& slot : poisonSlots[mLifeCycle])
        {
            slot.readyEvent.synchronize();
            auto const address
                = std::get<MemAddress>(storage().slotAddress(kHotLevel, hotGroup, slot.slotId(), PoolIndex{0}));
            ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), 0xDD, hotPageBytes, mStream), cudaSuccess);
        }
        ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        for (auto& slot : poisonSlots[mLifeCycle])
        {
            storage().releaseSlot(mLifeCycle, kHotLevel, std::move(slot));
        }
    }

    EXPECT_TRUE(mManager->hasDiskResidentPrefix({}, tokenSpan));

    setDiskIoPausedForTesting(true);
    auto reader = mManager->createKvCache({}, tokenSpan, mNextCacheId++);
    ASSERT_TRUE(reader->prefetch(kHostLevel));
    // Prefix still reports disk-resident while the unfenced read ticket is pending.
    EXPECT_TRUE(mManager->hasDiskResidentPrefix({}, tokenSpan));

    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (auto* page : pages)
    {
        EXPECT_NE(page->diskIoTicket, nullptr);
        bool complete = false;
        while (!(complete = page->readyEvent.queryComplete()) && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_TRUE(complete) << "a GPU stream must not wait for an unfenced host<-disk read";
    }
    EXPECT_EQ(reader->pollDiskReads(), DiskReadStatus::kPending);

    setDiskIoPausedForTesting(false);
    EXPECT_EQ(reader->pollDiskReads(/*wait=*/true), DiskReadStatus::kOk);
    EXPECT_FALSE(mManager->hasDiskResidentPrefix({}, tokenSpan));

    auto const diskGroup = storage().getPoolGroupIndex(kDiskLevel, mLifeCycle);
    auto const diskStats = storage().getStatistics(kDiskLevel, diskGroup);
    EXPECT_EQ(diskStats.free, diskStats.total);

    ASSERT_TRUE(reader->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    auto const group = storage().getPoolGroupIndex(kHotLevel, mLifeCycle);
    auto const pageBytes = storage().slotSize(group)[PoolIndex{0}];
    auto const pageIndices = reader->getBasePageIndices(mLifeCycle);
    for (int i = 0; i < 2; ++i)
    {
        auto const address
            = std::get<MemAddress>(storage().slotAddress(kHotLevel, group, SlotId{pageIndices[i]}, PoolIndex{0}));
        std::vector<uint8_t> bytes(pageBytes);
        ASSERT_EQ(cudaMemcpy(bytes.data(), reinterpret_cast<void const*>(address), pageBytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
        uint8_t const expected = static_cast<uint8_t>(kPattern + (i & 0x3F));
        EXPECT_TRUE(std::all_of(bytes.begin(), bytes.end(), [expected](uint8_t value) { return value == expected; }));
    }
    reader->close();

    auto const stats = mManager->getAndResetDiskIoStats();
    EXPECT_GE(stats.writeBytes, 2 * pageBytes);
    EXPECT_GE(stats.readBytes, 2 * pageBytes);
    EXPECT_EQ(stats.readErrors + stats.writeErrors, 0U);
    EXPECT_EQ(stats.failedPages, 0U);
}

TEST_F(KvCacheManagerV2DiskIoTest, FailedReadDetachesPagesReportsFailedAndBlocksResume)
{
    makeManager();
    auto const apiLock = mManager->lockExclusive();
    std::vector<TokenIdExt> tokens;
    auto const tokenSpan = makeTokenSpan(tokens, 8);
    ASSERT_EQ(commitPrefix(tokenSpan, 8).size(), 2U);
    pressure(kHotLevel);
    pressure(kHostLevel);
    storage().flushDiskIo();

    injectDiskIoFaultsForTesting(/*readFailures=*/1ULL << 20, /*writeFailures=*/0);
    auto reader = mManager->createKvCache({}, tokenSpan, mNextCacheId++);
    EXPECT_EQ(reader->numCommittedTokens(), 8);
    ASSERT_TRUE(reader->prefetch(kHostLevel));
    EXPECT_EQ(reader->pollDiskReads(/*wait=*/true), DiskReadStatus::kFailed);
    EXPECT_THROW(static_cast<void>(reader->resume(reinterpret_cast<CUstream>(mStream))), DiskIoError);
    EXPECT_FALSE(reader->isActive());
    reader->close();
    injectDiskIoFaultsForTesting(0, 0);

    // Failed pages were unlinked from the radix tree, so a new request recomputes them.
    auto fresh = mManager->createKvCache({}, tokenSpan, mNextCacheId++);
    EXPECT_EQ(fresh->numCommittedTokens(), 0);
    fresh->close();

    auto const failureCountBeforeDrain = mManager->diskFailureCount();
    EXPECT_GE(failureCountBeforeDrain, 1U);
    auto const stats = mManager->getAndResetDiskIoStats();
    EXPECT_EQ(stats.failedPages, 2U);
    EXPECT_GE(stats.readErrors, 1U);
    EXPECT_EQ(mManager->diskFailureCount(), failureCountBeforeDrain);
}

TEST_F(KvCacheManagerV2DiskIoTest, FailedDirectDiskResumeRejectsFullAndPartialReuse)
{
    auto config = makeHostDiskTierConfig(defaultAsyncDiskConfig());
    config.enablePartialCommit = true;
    mManager = std::make_shared<KvCacheManager>(std::move(config));
    mLifeCycle = mManager->getLayerGroupId(LayerId{0});
    static_cast<void>(mManager->getAndResetDiskIoStats());
    auto const apiLock = mManager->lockExclusive();

    // Direct DISK -> GPU full-block resume rejects failed reads without prefetch().
    std::vector<TokenIdExt> fullTokens;
    auto const fullSpan = makeTokenSpan(fullTokens, 8, /*firstToken=*/0);
    ASSERT_EQ(commitPrefix(fullSpan, 8).size(), 2U);
    pressure(kHotLevel);
    pressure(kHostLevel);
    storage().flushDiskIo();

    injectDiskIoFaultsForTesting(/*readFailures=*/1ULL << 20, /*writeFailures=*/0);
    auto fullReader = mManager->createKvCache({}, fullSpan, mNextCacheId++);
    ASSERT_EQ(fullReader->numCommittedTokens(), 8);
    EXPECT_THROW(static_cast<void>(fullReader->resume(reinterpret_cast<CUstream>(mStream))), DiskIoError);
    EXPECT_FALSE(fullReader->isActive());
    fullReader->close();
    injectDiskIoFaultsForTesting(0, 0);
    auto fullCheck = mManager->createKvCache({}, fullSpan, mNextCacheId++);
    EXPECT_EQ(fullCheck->numCommittedTokens(), 0);
    fullCheck->close();

    // Direct DISK -> GPU partial-reuse resume also rejects failed reads and never publishes partial blocks on close().
    std::vector<TokenIdExt> partialTokens;
    auto const partialSpan = makeTokenSpan(partialTokens, 8, /*firstToken=*/100);
    ASSERT_EQ(commitPrefix(partialSpan, 8).size(), 2U);
    pressure(kHotLevel);
    pressure(kHostLevel);
    storage().flushDiskIo();

    injectDiskIoFaultsForTesting(/*readFailures=*/1ULL << 20, /*writeFailures=*/0);
    auto reader = mManager->createKvCache({}, TokenSpan{partialTokens.data(), 2}, mNextCacheId++);
    ASSERT_EQ(reader->historyLength(), 2);
    EXPECT_THROW(static_cast<void>(reader->resume(reinterpret_cast<CUstream>(mStream))), DiskIoError);
    EXPECT_FALSE(reader->isActive());
    reader->close();
    injectDiskIoFaultsForTesting(0, 0);

    auto partialCheck = mManager->createKvCache({}, TokenSpan{partialTokens.data(), 2}, mNextCacheId++);
    EXPECT_EQ(partialCheck->historyLength(), 0);
    partialCheck->close();
    EXPECT_GE(mManager->getAndResetDiskIoStats().failedPages, 2U);
}

TEST_F(KvCacheManagerV2DiskIoTest, FailedFencedWriteRejectsRestore)
{
    makeManager();
    auto const apiLock = mManager->lockExclusive();
    std::vector<TokenIdExt> tokens;
    auto const tokenSpan = makeTokenSpan(tokens, 8);
    auto const pages = commitPrefix(tokenSpan, 8);
    ASSERT_EQ(pages.size(), 2U);
    pressure(kHotLevel);
    static_cast<void>(mManager->getAndResetDiskIoStats());

    // Keep the fenced host->disk write pending until resume() begins waiting on its producer ticket.
    setDiskIoPausedForTesting(true);
    injectDiskIoFaultsForTesting(/*readFailures=*/0, /*writeFailures=*/1ULL << 20);
    pressure(kHostLevel);
    ASSERT_NE(pages[0]->diskIoTicket, nullptr);
    EXPECT_EQ(pages[0]->diskIoTicket->query(), DiskReadStatus::kPending);

    auto reader = mManager->createKvCache({}, tokenSpan, mNextCacheId++);
    ASSERT_EQ(reader->numCommittedTokens(), 8);
    std::thread unpauseThread(
        []()
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            setDiskIoPausedForTesting(false);
        });
    auto joinThread = FuncGuard([&]() { unpauseThread.join(); });
    EXPECT_THROW(static_cast<void>(reader->resume(reinterpret_cast<CUstream>(mStream))), DiskIoError);
    joinThread.run();
    injectDiskIoFaultsForTesting(0, 0);
    EXPECT_FALSE(reader->isActive());
    reader->close();

    auto fresh = mManager->createKvCache({}, tokenSpan, mNextCacheId++);
    EXPECT_EQ(fresh->numCommittedTokens(), 0);
    fresh->close();
    auto const stats = mManager->getAndResetDiskIoStats();
    EXPECT_GE(stats.writeErrors, 1U);
    EXPECT_EQ(stats.readOps, 0U);
    EXPECT_GE(stats.failedPages, 1U);
    EXPECT_GE(mManager->diskFailureCount(), 1U);
}

TEST_F(KvCacheManagerV2DiskIoTest, FailedTailWriteNotPublishedOnClose)
{
    auto config = makeHostDiskTierConfig(defaultAsyncDiskConfig());
    config.enablePartialCommit = true;
    mManager = std::make_shared<KvCacheManager>(std::move(config));
    mLifeCycle = mManager->getLayerGroupId(LayerId{0});
    static_cast<void>(mManager->getAndResetDiskIoStats());
    auto const apiLock = mManager->lockExclusive();

    // Commit 1 full block (4 tokens) plus a 2-token uncommitted tail (total 6 tokens).
    std::vector<TokenIdExt> tokens;
    auto const tokenSpan = makeTokenSpan(tokens, 6, /*firstToken=*/500);
    auto cache = mManager->createKvCache({}, {}, mNextCacheId++);
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache->resize(6));
    cache->commit(tokenSpan);
    cache->suspend();

    // Evict full block + uncommitted tail from GPU -> host, then inject a write failure only when evicting to disk.
    pressure(kHotLevel);
    storage().flushDiskIo();
    injectDiskIoFaultsForTesting(/*readFailures=*/0, /*writeFailures=*/1ULL << 20);
    pressure(kHostLevel);
    storage().flushDiskIo();
    injectDiskIoFaultsForTesting(0, 0);

    // Closing the suspended cache must NOT publish the failed tail block into the radix tree.
    cache->close();
    auto probe = mManager->createKvCache({}, tokenSpan, mNextCacheId++);
    EXPECT_EQ(probe->numCommittedTokens(), 0);
    probe->close();
}

TEST_F(KvCacheManagerV2DiskIoTest, CommitSupersedesDiskTreePageWithoutReading)
{
    makeManager();
    auto const apiLock = mManager->lockExclusive();
    std::vector<TokenIdExt> tokens;
    auto const tokenSpan = makeTokenSpan(tokens, 8, /*firstToken=*/700);
    ASSERT_EQ(commitPrefix(tokenSpan, 8).size(), 2U);
    pressure(kHotLevel);
    pressure(kHostLevel);
    storage().flushDiskIo();
    static_cast<void>(mManager->getAndResetDiskIoStats());

    // With read failures injected, committing a fresh cache that computed identical tokens on GPU must supersede
    // the cold disk tree pages instead of reading them from disk.
    injectDiskIoFaultsForTesting(/*readFailures=*/1ULL << 20, /*writeFailures=*/0);
    auto fresh = mManager->createKvCache({}, {}, mNextCacheId++);
    ASSERT_TRUE(fresh->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(fresh->resize(8));
    EXPECT_NO_THROW(fresh->commit(tokenSpan));
    fresh->close();
    injectDiskIoFaultsForTesting(0, 0);

    auto const stats = mManager->getAndResetDiskIoStats();
    EXPECT_EQ(stats.readOps, 0U);
    EXPECT_EQ(stats.readErrors, 0U);
}

TEST_F(KvCacheManagerV2DiskIoTest, LockStepModeReturnsFreedSlotsImmediately)
{
    DiskCacheTierConfig disk = defaultAsyncDiskConfig();
    disk.lockStepDiskIo = true;
    makeManager(disk);
    auto const apiLock = mManager->lockExclusive();
    std::vector<TokenIdExt> tokens;
    auto const tokenSpan = makeTokenSpan(tokens, 8, /*firstToken=*/900);
    auto const pages = commitPrefix(tokenSpan, 8);
    ASSERT_EQ(pages.size(), 2U);
    pressure(kHotLevel);

    auto const diskGroup = storage().getPoolGroupIndex(kDiskLevel, mLifeCycle);
    auto const freeBefore = storage().getStatistics(kDiskLevel, diskGroup).free;
    setDiskIoPausedForTesting(true);
    pressure(kHostLevel);
    EXPECT_LT(storage().getStatistics(kDiskLevel, diskGroup).free, freeBefore);

    // Clear reusable blocks while the fenced write is still paused: in lock-step mode, destroyed pages must
    // return their disk slots immediately (ordered by readyEvent) rather than deferring on the ticket.
    std::thread unpauseThread(
        []()
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            setDiskIoPausedForTesting(false);
        });
    auto joinThread = FuncGuard([&]() { unpauseThread.join(); });
    mManager->clearReusableBlocks();
    EXPECT_EQ(storage().getStatistics(kDiskLevel, diskGroup).free, freeBefore);
    joinThread.run();
    storage().flushDiskIo();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST_F(KvCacheManagerV2DiskIoTest, MaintainHostReserveCapAndKeepOnReadZeroWriteEviction)
{
    makeManager();
    auto const& sizes = storage().slotSize(kHostLevel, storage().getPoolGroupIndex(kHostLevel, mLifeCycle));
    uint64_t const pageBytes = std::accumulate(sizes.begin(), sizes.end(), uint64_t{0});
    mManager->shutdown();
    mManager.reset();

    DiskCacheTierConfig disk = defaultAsyncDiskConfig();
    disk.hostReserveFraction = 0.5F;
    disk.maxPendingWriteBytes = 2 * pageBytes;
    disk.keepCopyAfterRestore = true;
    makeManager(disk);
    auto const apiLock = mManager->lockExclusive();
    auto const hostGroup = storage().getPoolGroupIndex(kHostLevel, mLifeCycle);
    auto const hostSlots = storage().getStatistics(kHostLevel, hostGroup).total;
    auto const reserve = static_cast<SlotCount>(std::ceil(static_cast<double>(hostSlots) * 0.5));

    int const numBlocks = static_cast<int>(hostSlots * 3 / 4);
    std::vector<TokenIdExt> tokens;
    auto const tokenSpan = makeTokenSpan(tokens, numBlocks * 4);
    ASSERT_EQ(commitPrefix(tokenSpan, numBlocks * 4).size(), static_cast<size_t>(numBlocks));
    pressure(kHotLevel);
    SlotCount const shortfall = reserve - storage().getStatistics(kHostLevel, hostGroup).free;
    ASSERT_GT(shortfall, 2);

    // Pause workers so reserve writes stay queued and verify the pending-write cap is respected.
    setDiskIoPausedForTesting(true);
    EXPECT_EQ(mManager->maintainHostReserve(), 2U);
    auto stats = mManager->getAndResetDiskIoStats();
    EXPECT_EQ(stats.reserveEvictedPages, 2U);
    EXPECT_EQ(stats.reserveDeferredPages, static_cast<uint64_t>(shortfall - 2));
    EXPECT_EQ(stats.pendingWriteBytes, disk.maxPendingWriteBytes);
    EXPECT_EQ(mManager->maintainHostReserve(), 0U);

    // Unpause and finish refilling the host reserve.
    setDiskIoPausedForTesting(false);
    for (SlotCount i = 0; i < hostSlots && storage().getStatistics(kHostLevel, hostGroup).free < reserve; ++i)
    {
        storage().flushDiskIo();
        static_cast<void>(mManager->maintainHostReserve());
    }
    storage().flushDiskIo();
    EXPECT_GE(storage().getStatistics(kHostLevel, hostGroup).free, reserve);
    EXPECT_EQ(mManager->radixTree().match({}, tokenSpan).numTokens, numBlocks * 4);

    // Push all pages to disk, restore them to host with keepCopyAfterRestore=true, then verify maintainHostReserve
    // evicts zero-write retained copies immediately even while disk workers are paused.
    pressure(kHostLevel);
    storage().flushDiskIo();
    auto reader = mManager->createKvCache({}, tokenSpan, mNextCacheId++);
    ASSERT_TRUE(reader->prefetch(kHostLevel));
    EXPECT_EQ(reader->pollDiskReads(/*wait=*/true), DiskReadStatus::kOk);
    reader->close();
    ASSERT_LT(storage().getStatistics(kHostLevel, hostGroup).free, reserve);
    static_cast<void>(mManager->getAndResetDiskIoStats());

    setDiskIoPausedForTesting(true);
    size_t const zeroWriteMoved = mManager->maintainHostReserve();
    EXPECT_GT(zeroWriteMoved, 0U);
    EXPECT_GE(storage().getStatistics(kHostLevel, hostGroup).free, reserve);
    auto const zeroWriteStats = mManager->getAndResetDiskIoStats();
    EXPECT_EQ(zeroWriteStats.reserveEvictedPages, zeroWriteMoved);
    EXPECT_EQ(zeroWriteStats.reserveDeferredPages, 0U);
    EXPECT_EQ(zeroWriteStats.pendingWriteBytes, 0U);
    setDiskIoPausedForTesting(false);
}

TEST_F(KvCacheManagerV2DiskIoTest, AdjustFlushesDiskIoThrowsOnHeldFailedPageAndStampsCooldown)
{
    auto config = makeConfig();
    config.cacheTiers[0] = GpuCacheTierConfig{16 << 20};
    config.cacheTiers.emplace_back(HostCacheTierConfig{16 << 20});
    DiskCacheTierConfig disk{16 << 20, "/tmp"};
    disk.numIoThreads = 4;
    config.cacheTiers.emplace_back(std::move(disk));
    auto swaLayer = std::get<AttentionLayerConfig>(config.layers.front());
    swaLayer.layerId = 1;
    swaLayer.slidingWindowSize = 4;
    swaLayer.buffers.front().size = 8192;
    config.layers.emplace_back(std::move(swaLayer));
    config.initialPoolRatio = std::vector<float>{0.8F, 0.2F};
    config.poolRebalance.minSampledKvCaches = 2;
    config.poolRebalance.cooldownSecs = 60.0;
    config.poolRebalance.targetRatioUpdateInterval = 100;

    mManager = std::make_shared<KvCacheManager>(config);
    mLifeCycle = mManager->getLayerGroupId(LayerId{0});
    ASSERT_EQ(storage().numPoolGroups(kHotLevel), PoolGroupIndex{2});

    auto captureTotals = [&](CacheLevel level)
    {
        std::vector<SlotCount> totals;
        auto const numGroups = storage().numPoolGroups(level);
        totals.reserve(static_cast<size_t>(numGroups.value()));
        for (PoolGroupIndex pg{0}; pg < numGroups; ++pg)
        {
            totals.push_back(storage().getStatistics(level, pg).total);
        }
        return totals;
    };
    auto const hotBefore = captureTotals(kHotLevel);
    auto const hostBefore = captureTotals(kHostLevel);

    // Commit a block and evict all pool groups from GPU -> Host -> Disk.
    std::vector<TokenIdExt> tokens;
    auto const tokenSpan = makeTokenSpan(tokens, 4, /*firstToken=*/1100);
    auto src = mManager->createKvCache({}, {}, mNextCacheId++);
    ASSERT_TRUE(src->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(src->resize(4));
    src->commit(tokenSpan);
    src->close();
    {
        auto const apiLock = mManager->lockExclusive();
        for (CacheLevel lvl : {kHotLevel, kHostLevel})
        {
            auto const numGroups = storage().numPoolGroups(lvl);
            TypedVec<PoolGroupIndex, SlotCount> goals(numGroups, SlotCount{0});
            for (PoolGroupIndex pg{0}; pg < numGroups; ++pg)
            {
                goals[pg] = storage().getStatistics(lvl, pg).total;
            }
            storage().prepareFreeSlots(lvl, goals);
        }
        storage().flushDiskIo();
    }

    // Skew the target GPU pool ratio and expire the constructor cooldown so adjust() wants to rebalance.
    KvCacheIntrospection::setNumSampledKvCaches(*mManager, 4);
    KvCacheIntrospection::setTargetRatioListGpu(
        *mManager, TypedVec<PoolGroupIndex, float>{std::vector<float>{0.2F, 0.8F}});
    KvCacheIntrospection::setLastAdjustmentTime(*mManager, 0.0);
    ASSERT_TRUE(mManager->needAdjustment());

    // Hold the committed disk page in a suspended cache, then start an async onboarding read that fails only when
    // adjust() calls flushDiskIo().
    auto holder = mManager->createKvCache({}, tokenSpan, mNextCacheId++);
    ASSERT_EQ(holder->status(), KvCache::Status::SUSPENDED);
    setDiskIoPausedForTesting(true);
    injectDiskIoFaultsForTesting(/*readFailures=*/1ULL << 20, /*writeFailures=*/0);
    auto [onboard, migrated] = mManager->startPrefetchReuse({}, tokenSpan, kHostLevel);
    ASSERT_NE(onboard, nullptr);
    EXPECT_GT(migrated, 0);
    onboard->close();

    std::thread unpauseThread(
        []()
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            setDiskIoPausedForTesting(false);
        });
    auto joinThread = FuncGuard([&]() { unpauseThread.join(); });
    EXPECT_THROW(mManager->adjust(), DiskIoError);
    joinThread.run();
    injectDiskIoFaultsForTesting(0, 0);

    // Pool sizes must remain unchanged and mLastAdjustmentTime must be stamped so needAdjustment() backs off.
    EXPECT_EQ(captureTotals(kHotLevel), hotBefore);
    EXPECT_EQ(captureTotals(kHostLevel), hostBefore);
    EXPECT_FALSE(mManager->needAdjustment());
    holder->close();
}

class RecordingLevelEventSink final : public EventSink
{
public:
    void addStoredBlock(Block const&) override {}

    void addStoredLifeCycle(Block const&, LifeCycleId) override {}

    void addRemovedBlock(Digest const&) override {}

    void addRemovedLifeCycle(Digest const&, LifeCycleId) override {}

    void addCacheLevelUpdated(Digest const&, CacheLevel oldLevel, CacheLevel newLevel, LifeCycleId) override
    {
        levelUpdates.emplace_back(oldLevel, newLevel);
    }

    std::vector<std::pair<CacheLevel, CacheLevel>> levelUpdates;
};

TEST_F(KvCacheManagerV2DiskIoTest, BypassHostForCompletedRetainedDiskCopy)
{
    DiskCacheTierConfig disk{4 << 20, "/tmp"};
    disk.numIoThreads = 4;
    disk.keepCopyAfterRestore = true;
    disk.directIo = false;

    auto eventSink = std::make_shared<RecordingLevelEventSink>();
    auto codec = std::make_unique<OptionalTestColdPageCodec>();
    auto* codecObserver = codec.get();
    mManager = std::make_shared<KvCacheManager>(makeHostDiskTierConfig(std::move(disk)), eventSink, std::move(codec));
    mLifeCycle = mManager->getLayerGroupId(LayerId{0});
    static_cast<void>(mManager->getAndResetDiskIoStats());

    std::vector<TokenIdExt> tokens;
    auto const span = makeTokenSpan(tokens, 16, /*firstToken=*/2000);
    auto pages = commitPrefix(span, 16);
    ASSERT_EQ(pages.size(), 4U);
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);

    // Move pages GPU -> Host -> Disk so Disk owns the committed copies.
    {
        auto const apiLock = mManager->lockExclusive();
        pressure(kHotLevel);
        pressure(kHostLevel);
        storage().flushDiskIo();
    }
    for (auto const* page : pages)
    {
        EXPECT_EQ(page->cacheLevel, kDiskLevel);
    }

    // Restore back to GPU while keeping retained copies on Disk.
    {
        auto reader = mManager->createKvCache({}, span, mNextCacheId++);
        ASSERT_TRUE(reader->resume(reinterpret_cast<CUstream>(mStream)));
        ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        reader->close();
    }
    EXPECT_EQ(storage().diskCopyCounters().retained, 4U);

    // Evict GPU pages: all 4 droppable pages have completed retained Disk copies and must bypass Host.
    auto const hostGroup = storage().getPoolGroupIndex(kHostLevel, mLifeCycle);
    auto const hostFreeBefore = storage().getStatistics(kHostLevel, hostGroup).free;
    auto const encodeBefore = codecObserver->encodeCalls;
    auto const reusedBefore = storage().diskCopyCounters().reused;
    static_cast<void>(mManager->getAndResetDiskIoStats());
    eventSink->levelUpdates.clear();

    {
        auto const apiLock = mManager->lockExclusive();
        pressure(kHotLevel);
        storage().flushDiskIo();
    }

    EXPECT_EQ(codecObserver->encodeCalls, encodeBefore);
    EXPECT_EQ(storage().getStatistics(kHostLevel, hostGroup).free, hostFreeBefore);
    EXPECT_EQ(storage().diskCopyCounters().reused, reusedBefore + 4U);
    auto const ioStats = mManager->getAndResetDiskIoStats();
    EXPECT_EQ(ioStats.writeBytes, 0U);
    EXPECT_EQ(ioStats.writeOps, 0U);
    for (auto const* page : pages)
    {
        EXPECT_EQ(page->cacheLevel, kDiskLevel);
    }
    size_t directTransitions = 0;
    for (auto const& [oldLvl, newLvl] : eventSink->levelUpdates)
    {
        if (oldLvl == kHotLevel && newLvl == kDiskLevel)
        {
            ++directTransitions;
        }
    }
    EXPECT_EQ(directTransitions, 4U);

    // Verify bit-exact restore from the reused Disk slots after poisoning GPU storage.
    auto const hotGroup = storage().getPoolGroupIndex(kHotLevel, mLifeCycle);
    auto const pageBytes = storage().slotSize(hotGroup)[PoolIndex{0}];
    auto const totalHotSlots = storage().getStatistics(kHotLevel, hotGroup).total;
    auto const hotBase = std::get<MemAddress>(storage().slotAddress(kHotLevel, hotGroup, SlotId{0}, PoolIndex{0}));
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(hotBase), 0xCC, pageBytes * totalHotSlots, mStream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);

    auto verifier = mManager->createKvCache({}, span, mNextCacheId++);
    ASSERT_TRUE(verifier->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    auto const pageIndices = verifier->getBasePageIndices(mLifeCycle);
    std::vector<uint8_t> hostBuf(pageBytes);
    for (size_t i = 0; i < 4U; ++i)
    {
        auto const addr
            = std::get<MemAddress>(storage().slotAddress(kHotLevel, hotGroup, SlotId{pageIndices[i]}, PoolIndex{0}));
        ASSERT_EQ(cudaMemcpy(hostBuf.data(), reinterpret_cast<void const*>(addr), pageBytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
        uint8_t const expected = static_cast<uint8_t>(kPattern + (i & 0x3F));
        EXPECT_TRUE(std::all_of(hostBuf.begin(), hostBuf.end(), [expected](uint8_t b) { return b == expected; }));
    }
    verifier->close();
}

TEST_F(KvCacheManagerV2DiskIoTest, DoesNotBypassHostForPendingWriteThroughOrHeldPages)
{
    DiskCacheTierConfig disk{4 << 20, "/tmp"};
    disk.numIoThreads = 4;
    disk.keepCopyAfterRestore = true;
    disk.writeThrough = true;
    disk.directIo = false;

    auto codec = std::make_unique<OptionalTestColdPageCodec>();
    auto* codecObserver = codec.get();
    mManager = std::make_shared<KvCacheManager>(makeHostDiskTierConfig(std::move(disk)), nullptr, std::move(codec));
    mLifeCycle = mManager->getLayerGroupId(LayerId{0});
    static_cast<void>(mManager->getAndResetDiskIoStats());

    std::vector<TokenIdExt> tokens;
    auto const span = makeTokenSpan(tokens, 16, /*firstToken=*/3000);
    auto pages = commitPrefix(span, 16);
    ASSERT_EQ(pages.size(), 4U);
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);

    // Sub-case A: pending write-through copy (kPending) must fall back to GPU -> Host without blocking.
    setDiskIoPausedForTesting(true);
    auto unpauseGuard = FuncGuard([]() { setDiskIoPausedForTesting(false); });
    {
        auto const apiLock = mManager->lockExclusive();
        pressure(kHotLevel);
    }
    EXPECT_EQ(storage().diskCopyCounters().retained, 4U);

    {
        auto reader = mManager->createKvCache({}, span, mNextCacheId++);
        ASSERT_TRUE(reader->resume(reinterpret_cast<CUstream>(mStream)));
        ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        reader->close();
    }
    auto const encodeBeforePending = codecObserver->encodeCalls;
    {
        auto const apiLock = mManager->lockExclusive();
        pressure(kHotLevel);
    }
    EXPECT_GT(codecObserver->encodeCalls, encodeBeforePending);
    for (auto const* page : pages)
    {
        EXPECT_EQ(page->cacheLevel, kHostLevel);
    }
    unpauseGuard.run();
    {
        auto const apiLock = mManager->lockExclusive();
        storage().flushDiskIo();
        pressure(kHostLevel);
        storage().flushDiskIo();
    }

    // Sub-case B: HELD suspended pages with completed retained Disk copies must still migrate GPU -> Host.
    auto holder = mManager->createKvCache({}, span, mNextCacheId++);
    ASSERT_TRUE(holder->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    holder->suspend();
    EXPECT_EQ(storage().diskCopyCounters().retained, 4U);

    auto const encodeBeforeHeld = codecObserver->encodeCalls;
    {
        auto const apiLock = mManager->lockExclusive();
        pressure(kHotLevel);
    }
    EXPECT_GT(codecObserver->encodeCalls, encodeBeforeHeld);
    for (auto const* page : pages)
    {
        EXPECT_EQ(page->cacheLevel, kHostLevel);
    }
    ASSERT_TRUE(holder->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    holder->close();
}

TEST_F(KvCacheManagerV2DiskIoTest, FullDiskHeldPressureReclaimsBypassedPagesWithoutGpuToDiskCopy)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 4;
    constexpr size_t kSlotBytes = 512ULL << 10;
    constexpr size_t kColdBytes = kSlotBytes + 64;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{16 * kSlotBytes});
    config.cacheTiers.emplace_back(HostCacheTierConfig{2 * kColdBytes});
    DiskCacheTierConfig disk{4 * kColdBytes, "/tmp"};
    disk.numIoThreads = 4;
    disk.keepCopyAfterRestore = true;
    disk.directIo = false;
    config.cacheTiers.emplace_back(std::move(disk));
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", kSlotBytes, std::nullopt});
    config.layers.emplace_back(std::move(layer));
    config.enableStats = true;

    auto codec = std::make_unique<OptionalTestColdPageCodec>();
    auto* codecObserver = codec.get();
    mManager = std::make_shared<KvCacheManager>(config, nullptr, std::move(codec));
    mLifeCycle = mManager->getLayerGroupId(LayerId{0});

    auto const hotGroup = storage().getPoolGroupIndex(kHotLevel, mLifeCycle);
    auto const hostGroup = storage().getPoolGroupIndex(kHostLevel, mLifeCycle);
    auto const diskGroup = storage().getPoolGroupIndex(kDiskLevel, mLifeCycle);
    auto const gpuTotal = storage().getStatistics(kHotLevel, hotGroup).total;
    auto const hostTotal = storage().getStatistics(kHostLevel, hostGroup).total;
    auto const diskTotal = storage().getStatistics(kDiskLevel, diskGroup).total;
    ASSERT_GE(hostTotal, 1);
    ASSERT_GE(diskTotal, 2);
    ASSERT_GE(gpuTotal, hostTotal + 2 * diskTotal);

    // Fill Disk with diskTotal committed blocks, then restore them to GPU so every Disk slot is a retained copy.
    std::vector<TokenIdExt> reuseTokens;
    auto const reuseSpan = makeTokenSpan(reuseTokens, diskTotal * 4, /*firstToken=*/4000);
    auto reusePages = commitPrefix(reuseSpan, diskTotal * 4);
    ASSERT_EQ(reusePages.size(), static_cast<size_t>(diskTotal));
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    {
        auto const apiLock = mManager->lockExclusive();
        pressure(kHotLevel);
        pressure(kHostLevel);
        storage().flushDiskIo();
    }
    {
        auto reader = mManager->createKvCache({}, reuseSpan, mNextCacheId++);
        ASSERT_TRUE(reader->resume(reinterpret_cast<CUstream>(mStream)));
        ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        reader->close();
    }
    ASSERT_EQ(storage().diskCopyCounters().retained, static_cast<uint64_t>(diskTotal));

    // Hold (hostTotal + diskTotal) GPU pages in a suspended request so hostTotal fit on Host and diskTotal must
    // displace all retained Disk copies.
    auto const heldBlocks = hostTotal + diskTotal;
    auto held = mManager->createKvCache({}, {}, mNextCacheId++);
    ASSERT_TRUE(held->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(held->resize(heldBlocks * 4));
    auto const pageBytes = storage().slotSize(hotGroup)[PoolIndex{0}];
    auto const heldIndices = held->getBasePageIndices(mLifeCycle);
    for (int i = 0; i < heldBlocks; ++i)
    {
        auto const addr
            = std::get<MemAddress>(storage().slotAddress(kHotLevel, hotGroup, SlotId{heldIndices[i]}, PoolIndex{0}));
        ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(addr), static_cast<uint8_t>(0xA0 + i), pageBytes, mStream),
            cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    held->suspend();

    size_t droppedAtHot = 0;
    DropRecorder dropRecorder = [&](std::vector<SharedPtr<Page>> const& dropped, CacheLevel level)
    {
        if (level == kHotLevel)
        {
            droppedAtHot += dropped.size();
        }
    };
    auto const encodedPagesBefore = codecObserver->encodedPages;
    {
        auto const apiLock = mManager->lockExclusive();
        TypedVec<PoolGroupIndex, SlotCount> goals(storage().numPoolGroups(kHotLevel), SlotCount{0});
        goals[hotGroup] = storage().getStatistics(kHotLevel, hotGroup).total;
        storage().prepareFreeSlots(kHotLevel, goals, {}, dropRecorder);
        storage().flushDiskIo();
    }

    // All bypassed droppable pages are dropped directly without GPU->DISK CopyEngine encoding;
    // only the HELD pages are encoded (hostTotal to Host, diskTotal to Disk).
    EXPECT_EQ(droppedAtHot, static_cast<size_t>(diskTotal));
    EXPECT_EQ(codecObserver->encodedPages - encodedPagesBefore, static_cast<size_t>(heldBlocks));
    EXPECT_EQ(storage().diskCopyCounters().retained, 0U);
    EXPECT_EQ(storage().getStatistics(kHotLevel, hotGroup).free, storage().getStatistics(kHotLevel, hotGroup).total);

    // Held pages must resume cleanly with bit-exact contents.
    ASSERT_TRUE(held->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    auto const resumedIndices = held->getBasePageIndices(mLifeCycle);
    std::vector<uint8_t> hostBuf(pageBytes);
    for (int i = 0; i < heldBlocks; ++i)
    {
        auto const addr
            = std::get<MemAddress>(storage().slotAddress(kHotLevel, hotGroup, SlotId{resumedIndices[i]}, PoolIndex{0}));
        ASSERT_EQ(cudaMemcpy(hostBuf.data(), reinterpret_cast<void const*>(addr), pageBytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
        uint8_t const expected = static_cast<uint8_t>(0xA0 + i);
        EXPECT_TRUE(std::all_of(hostBuf.begin(), hostBuf.end(), [expected](uint8_t b) { return b == expected; }));
    }
    held->close();
}

TEST_F(KvCacheManagerV2DiskIoTest, DiskOffloadMinPriorityValidation)
{
    for (int valid : {0, 1, 35, 45, 50, 100})
    {
        auto disk = defaultAsyncDiskConfig();
        disk.offloadMinPriority = valid;
        auto config = makeHostDiskTierConfig(std::move(disk));
        EXPECT_NO_THROW(config.validate());
    }
    for (int invalid : {-1, -42, 101, 200})
    {
        auto disk = defaultAsyncDiskConfig();
        disk.offloadMinPriority = invalid;
        auto config = makeHostDiskTierConfig(std::move(disk));
        EXPECT_THROW(config.validate(), std::invalid_argument);
    }
}

TEST_F(KvCacheManagerV2DiskIoTest, DiskOffloadMinPrioritySkipsWriteThroughAndDropsAtHostEviction)
{
    DiskCacheTierConfig disk{4 << 20, "/tmp"};
    disk.numIoThreads = 4;
    disk.directIo = false;
    disk.writeThrough = true;
    disk.offloadMinPriority = 45;

    auto config = makeHostDiskTierConfig(std::move(disk));
    config.coldTierOffloadMinPriority = 35;
    mManager = std::make_shared<KvCacheManager>(std::move(config));
    mLifeCycle = mManager->getLayerGroupId(LayerId{0});
    static_cast<void>(mManager->getAndResetDiskIoStats());

    std::vector<TokenIdExt> tokens;
    auto const span = makeTokenSpan(tokens, 16, /*firstToken=*/3100);
    auto source
        = mManager->createKvCache({}, {}, mNextCacheId++, [](BlockOrdinal, LifeCycleId) { return Priority{40}; });
    ASSERT_TRUE(source->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(source->resize(16));
    source->commit(span);
    std::vector<CommittedPage*> pages;
    for (auto const& block : source->blocks())
    {
        if (block.treeBlock && block.treeBlock->getPage(mLifeCycle) != nullptr)
        {
            pages.push_back(block.treeBlock->getPage(mLifeCycle));
        }
    }
    ASSERT_EQ(pages.size(), 4U);
    for (auto const* p : pages)
    {
        EXPECT_EQ(p->priority(), Priority{40});
    }
    source->close();

    // GPU -> Host eviction: priority 40 >= 35 enters Host, but < 45 skips Disk write-through.
    {
        auto const apiLock = mManager->lockExclusive();
        pressure(kHotLevel);
        storage().flushDiskIo();
    }
    EXPECT_EQ(storage().diskCopyCounters().writeThroughPages, 0U);
    for (auto const* p : pages)
    {
        EXPECT_EQ(p->cacheLevel, kHostLevel);
    }

    // Host eviction: priority 40 < 45 is dropped directly at Host with 0 Disk writes.
    size_t droppedAtHost = 0;
    DropRecorder dropRecorder = [&](std::vector<SharedPtr<Page>> const& dropped, CacheLevel level)
    {
        if (level == kHostLevel)
        {
            droppedAtHost += dropped.size();
        }
    };
    {
        auto const apiLock = mManager->lockExclusive();
        auto const hostGroup = storage().getPoolGroupIndex(kHostLevel, mLifeCycle);
        TypedVec<PoolGroupIndex, SlotCount> goals(storage().numPoolGroups(kHostLevel), SlotCount{0});
        goals[hostGroup] = storage().getStatistics(kHostLevel, hostGroup).total;
        storage().prepareFreeSlots(kHostLevel, goals, {}, dropRecorder);
        storage().flushDiskIo();
    }
    EXPECT_EQ(droppedAtHost, 4U);
    auto const ioStats = mManager->getAndResetDiskIoStats();
    EXPECT_EQ(ioStats.writeOps, 0U);
    EXPECT_EQ(ioStats.writeBytes, 0U);
    auto const diskGroup = storage().getPoolGroupIndex(kDiskLevel, mLifeCycle);
    EXPECT_EQ(storage().getStatistics(kDiskLevel, diskGroup).evictable, 0);
}

TEST_F(KvCacheManagerV2DiskIoTest, DiskOffloadMinPriorityFlatLruOrderingAndPromoteOnReuseLock)
{
    DiskCacheTierConfig disk{4 << 20, "/tmp"};
    disk.numIoThreads = 4;
    disk.directIo = false;
    disk.writeThrough = true;
    disk.offloadMinPriority = 45;

    auto config = makeHostDiskTierConfig(std::move(disk));
    config.coldTierOffloadMinPriority = 35;
    mManager = std::make_shared<KvCacheManager>(std::move(config));
    mLifeCycle = mManager->getLayerGroupId(LayerId{0});
    static_cast<void>(mManager->getAndResetDiskIoStats());

    // Commit one priority-50 block first (older), then one priority-40 block second (newer).
    std::vector<TokenIdExt> tokens50;
    auto const span50 = makeTokenSpan(tokens50, 4, /*firstToken=*/4100);
    auto c50 = mManager->createKvCache({}, {}, mNextCacheId++, [](BlockOrdinal, LifeCycleId) { return Priority{50}; });
    ASSERT_TRUE(c50->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(c50->resize(4));
    c50->commit(span50);
    auto* page50 = c50->blocks().front().treeBlock->getPage(mLifeCycle);
    ASSERT_NE(page50, nullptr);
    c50->close();

    // Evict page50 to Host first so it enters Host LRU ahead of page40.
    {
        auto const apiLock = mManager->lockExclusive();
        pressure(kHotLevel);
        storage().flushDiskIo();
    }
    EXPECT_EQ(page50->cacheLevel, kHostLevel);

    std::vector<TokenIdExt> tokens40;
    auto const span40 = makeTokenSpan(tokens40, 4, /*firstToken=*/4200);
    auto c40 = mManager->createKvCache({}, {}, mNextCacheId++, [](BlockOrdinal, LifeCycleId) { return Priority{40}; });
    ASSERT_TRUE(c40->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(c40->resize(4));
    c40->commit(span40);
    auto* page40 = c40->blocks().front().treeBlock->getPage(mLifeCycle);
    ASSERT_NE(page40, nullptr);
    c40->close();

    {
        auto const apiLock = mManager->lockExclusive();
        pressure(kHotLevel);
        storage().flushDiskIo();
    }
    EXPECT_EQ(page40->cacheLevel, kHostLevel);
    EXPECT_EQ(page40->priority(), Priority{40});

    // Evict 1 slot from Host: flat-LRU bucket [35, 50) -> 50 evicts older page50 first, not newer page40.
    {
        auto const apiLock = mManager->lockExclusive();
        auto const hostGroup = storage().getPoolGroupIndex(kHostLevel, mLifeCycle);
        auto const hostStats = storage().getStatistics(kHostLevel, hostGroup);
        TypedVec<PoolGroupIndex, SlotCount> goals(storage().numPoolGroups(kHostLevel), SlotCount{0});
        goals[hostGroup] = hostStats.free + SlotCount{1};
        storage().prepareFreeSlots(kHostLevel, goals);
        storage().flushDiskIo();
    }
    EXPECT_EQ(page50->cacheLevel, kDiskLevel);
    EXPECT_EQ(page40->cacheLevel, kHostLevel);

    // Reuse page40 via resume(): batchedLockPages() promotes committed priority 40 -> 50 while LOCKED.
    auto const wtBefore = storage().diskCopyCounters().writeThroughPages;
    {
        auto reader = mManager->createKvCache({}, span40, mNextCacheId++);
        ASSERT_TRUE(reader->resume(reinterpret_cast<CUstream>(mStream)));
        ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        EXPECT_EQ(page40->priority(), Priority{50});
        reader->close();
    }
    EXPECT_EQ(page40->priority(), Priority{50});

    // Evicting promoted page40 from GPU -> Host now triggers Disk write-through.
    {
        auto const apiLock = mManager->lockExclusive();
        pressure(kHotLevel);
        storage().flushDiskIo();
    }
    EXPECT_GT(storage().diskCopyCounters().writeThroughPages, wtBefore);
    EXPECT_EQ(page40->cacheLevel, kHostLevel);
}

TEST_F(KvCacheManagerV2DiskIoTest, DiskOffloadMinPriorityUncommittedPageNotPromotedOnPreemption)
{
    DiskCacheTierConfig disk{4 << 20, "/tmp"};
    disk.numIoThreads = 4;
    disk.directIo = false;
    disk.writeThrough = true;
    disk.offloadMinPriority = 45;

    auto config = makeHostDiskTierConfig(std::move(disk));
    config.coldTierOffloadMinPriority = 35;
    mManager = std::make_shared<KvCacheManager>(std::move(config));
    mLifeCycle = mManager->getLayerGroupId(LayerId{0});

    auto cache
        = mManager->createKvCache({}, {}, mNextCacheId++, [](BlockOrdinal, LifeCycleId) { return Priority{40}; });
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_TRUE(cache->resize(4));
    EXPECT_EQ(cache->getPagePriorities(mLifeCycle), (std::vector<Priority>{Priority{40}}));

    // Preempt (suspend) and resume uncommitted page: priority must remain 40 (not promoted to 50).
    cache->suspend();
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(mStream)));
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    EXPECT_EQ(cache->getPagePriorities(mLifeCycle), (std::vector<Priority>{Priority{40}}));
    cache->close();
}

} // namespace
