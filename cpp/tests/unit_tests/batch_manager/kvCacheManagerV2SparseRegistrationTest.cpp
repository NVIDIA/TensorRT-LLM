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

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/exceptions.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/core.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/hostMem.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <sys/mman.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;

bool initCudaContext()
{
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount <= 0)
    {
        return false;
    }
    if (cudaSetDevice(0) != cudaSuccess)
    {
        return false;
    }
    return cudaFree(nullptr) == cudaSuccess;
}

KVCacheManagerConfig makeSparseHostRegistrationConfig(size_t denseSlotBytes, size_t sparseSlotBytes, size_t gpuQuota)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 32;
    config.hostSparsePoolQuota = 64ULL << 20;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{gpuQuota});
    config.cacheTiers.emplace_back(HostCacheTierConfig{8ULL << 20});

    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{.role = "key", .size = denseSlotBytes, .isSparse = false});
    layer.buffers.push_back(BufferConfig{.role = "value", .size = sparseSlotBytes, .isSparse = true});
    layer.sparseCache
        = SparseCacheConfig{.numSelectedBlocks = 4, .maxCachedUnits = 8, .unitTokens = 32, .maxInputTokens = 1};
    config.layers.emplace_back(std::move(layer));
    return config;
}

struct PoolExtent
{
    MemAddress base = 0;
    size_t bytes = 0;
};

std::optional<PoolExtent> findPoolByMedium(KvCacheManager const& manager, CacheTier medium)
{
    auto const descs = manager.poolGroupDescs();
    for (auto const& group : descs.raw())
    {
        for (auto const& pool : group.pools.raw())
        {
            if (pool.storageMedium == medium && group.numSlots > 0 && pool.slotBytes > 0)
            {
                return PoolExtent{pool.baseAddress, static_cast<size_t>(group.numSlots) * pool.slotBytes};
            }
        }
    }
    return std::nullopt;
}

TEST(KvCacheManagerV2SparseRegistrationTest, HostSlotPoolRegistrationRangeValidation)
{
    if (!initCudaContext())
    {
        GTEST_SKIP() << "No CUDA device available";
    }

    // 16 slots * 388 KiB = 6.0625 MiB logical extent inside an 8 MiB (2 MiB aligned) committed backing.
    size_t constexpr kSlotBytes = 388ULL * 1024ULL;
    SlotCount constexpr kInitialSlots = 16;
    size_t constexpr kVmBytes = 16ULL << 20;
    size_t const logicalExtent = static_cast<size_t>(kInitialSlots) * kSlotBytes;

    HostSlotPool pool(kSlotBytes, kInitialSlots, kVmBytes, HostMemBackingOptions{});
    MemAddress const base = pool.baseAddress();
    ASSERT_NE(base, MemAddress{0});
    ASSERT_GT(pool.backingBytes(), logicalExtent);

    EXPECT_TRUE(pool.containsRegistrationRange(base, logicalExtent, kInitialSlots));
    EXPECT_TRUE(pool.containsRegistrationRange(base + 4096, logicalExtent - 4096, kInitialSlots));
    EXPECT_TRUE(pool.containsRegistrationRange(base + logicalExtent - 1, 1, kInitialSlots));

    // Reject zero address, zero size, overflow, before-base, past-logical-end, and zero active slots.
    EXPECT_FALSE(pool.containsRegistrationRange(0, 4096, kInitialSlots));
    EXPECT_FALSE(pool.containsRegistrationRange(base, 0, kInitialSlots));
    EXPECT_FALSE(pool.containsRegistrationRange(base, std::numeric_limits<size_t>::max(), kInitialSlots));
    EXPECT_FALSE(pool.containsRegistrationRange(base - 1, 4096, kInitialSlots));
    EXPECT_FALSE(pool.containsRegistrationRange(base, logicalExtent + 1, kInitialSlots));
    EXPECT_FALSE(pool.containsRegistrationRange(base, 4096, SlotCount{0}));
    EXPECT_FALSE(pool.containsRegistrationRange(base, 4096, SlotCount{-1}));
    EXPECT_FALSE(pool.containsRegistrationRange(base, 4096, std::numeric_limits<SlotCount>::max()));

    // Wait makes the entire logical extent physically backed and writable through the non-aligned tail.
    ASSERT_NO_THROW(pool.waitRegistrationRangeUsable(base, logicalExtent, kInitialSlots));
    auto* bytes = reinterpret_cast<uint8_t*>(base);
    bytes[0] = 0x5A;
    bytes[logicalExtent - 1] = 0xA5;
    EXPECT_EQ(bytes[0], 0x5A);
    EXPECT_EQ(bytes[logicalExtent - 1], 0xA5);

    EXPECT_THROW(pool.waitRegistrationRangeUsable(base, logicalExtent + 1, kInitialSlots), std::runtime_error);
    EXPECT_THROW(pool.waitRegistrationRangeUsable(base, 0, kInitialSlots), std::runtime_error);

    // After shrinking, the stale tail is rejected while the surviving extent remains valid.
    SlotCount constexpr kShrunkSlots = 8;
    size_t const shrunkExtent = static_cast<size_t>(kShrunkSlots) * kSlotBytes;
    pool.resize(kShrunkSlots);
    EXPECT_FALSE(pool.containsRegistrationRange(base, logicalExtent, kShrunkSlots));
    EXPECT_TRUE(pool.containsRegistrationRange(base, shrunkExtent, kShrunkSlots));
    EXPECT_NO_THROW(pool.waitRegistrationRangeUsable(base, shrunkExtent, kShrunkSlots));
    EXPECT_THROW(pool.waitRegistrationRangeUsable(base, logicalExtent, kShrunkSlots), std::runtime_error);

    // Destroyed pool rejects all ranges.
    pool.destroy();
    EXPECT_FALSE(pool.containsRegistrationRange(base, shrunkExtent, kShrunkSlots));
    EXPECT_THROW(pool.waitRegistrationRangeUsable(base, shrunkExtent, kShrunkSlots), std::runtime_error);
}

TEST(KvCacheManagerV2SparseRegistrationTest, ManagerWaitForSparseRegistrationLifecycleAndBounds)
{
    if (!initCudaContext())
    {
        GTEST_SKIP() << "No CUDA device available";
    }

    size_t constexpr kDenseSlotBytes = 128ULL * 1024ULL;
    size_t constexpr kSparseSlotBytes = 388ULL * 1024ULL;
    size_t constexpr kInitialGpuQuota = 8ULL << 20;

    auto manager = std::make_shared<KvCacheManager>(
        makeSparseHostRegistrationConfig(kDenseSlotBytes, kSparseSlotBytes, kInitialGpuQuota));

    auto const sparsePool = findPoolByMedium(*manager, CacheTier::HOST_MEM);
    auto const densePool = findPoolByMedium(*manager, CacheTier::GPU_MEM);
    ASSERT_TRUE(sparsePool.has_value());
    ASSERT_TRUE(densePool.has_value());

    // Empty range list succeeds on an active single-domain manager.
    EXPECT_NO_THROW(manager->waitForSparseRegistration({}));

    // Full extent, sub-range, and duplicate/overlapping ranges succeed.
    EXPECT_NO_THROW(manager->waitForSparseRegistration({{sparsePool->base, sparsePool->bytes}}));
    EXPECT_NO_THROW(manager->waitForSparseRegistration({
        {sparsePool->base, 4096},
        {sparsePool->base + 2048, 4096},
        {sparsePool->base + sparsePool->bytes - 1, 1},
    }));

    // Full extent is physically backed and readable/writable (including non-2MiB-aligned tail).
    auto* sparseBytes = reinterpret_cast<uint8_t*>(sparsePool->base);
    sparseBytes[0] = 0x3C;
    sparseBytes[sparsePool->bytes - 1] = 0xC3;
    EXPECT_EQ(sparseBytes[0], 0x3C);
    EXPECT_EQ(sparseBytes[sparsePool->bytes - 1], 0xC3);

    // Reject malformed, out-of-bounds, dense GPU, and external DRAM ranges.
    EXPECT_THROW(manager->waitForSparseRegistration({{0, 4096}}), std::runtime_error);
    EXPECT_THROW(manager->waitForSparseRegistration({{sparsePool->base, 0}}), std::runtime_error);
    EXPECT_THROW(manager->waitForSparseRegistration({{sparsePool->base, std::numeric_limits<size_t>::max()}}),
        std::runtime_error);
    EXPECT_THROW(manager->waitForSparseRegistration({{sparsePool->base - 1, 4096}}), std::runtime_error);
    EXPECT_THROW(manager->waitForSparseRegistration({{sparsePool->base, sparsePool->bytes + 1}}), std::runtime_error);
    EXPECT_THROW(manager->waitForSparseRegistration({{densePool->base, densePool->bytes}}), std::runtime_error);

    void* const externalBuf = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(externalBuf, MAP_FAILED);
    EXPECT_THROW(
        manager->waitForSparseRegistration({{reinterpret_cast<MemAddress>(externalBuf), 4096}}), std::runtime_error);
    EXPECT_EQ(::munmap(externalBuf, 4096), 0);

    // Concurrent readers share the API lock cleanly.
    std::atomic<bool> readerFailed{false};
    std::vector<std::thread> readers;
    readers.reserve(4);
    for (int t = 0; t < 4; ++t)
    {
        readers.emplace_back(
            [&]()
            {
                try
                {
                    for (int i = 0; i < 8; ++i)
                    {
                        manager->waitForSparseRegistration({{sparsePool->base, sparsePool->bytes}});
                        auto const descs = manager->poolGroupDescs();
                        if (descs.empty())
                        {
                            readerFailed.store(true);
                        }
                    }
                }
                catch (...)
                {
                    readerFailed.store(true);
                }
            });
    }
    for (auto& reader : readers)
    {
        reader.join();
    }
    EXPECT_FALSE(readerFailed.load());

    // Shrinking the hot level invalidates the old extent and accepts the shrunk extent.
    size_t const currentQuota = manager->getQuota(kHotLevel);
    ASSERT_TRUE(manager->resize(kHotLevel, currentQuota / 2));
    auto const shrunkPool = findPoolByMedium(*manager, CacheTier::HOST_MEM);
    ASSERT_TRUE(shrunkPool.has_value());
    ASSERT_LT(shrunkPool->bytes, sparsePool->bytes);
    EXPECT_THROW(manager->waitForSparseRegistration({{sparsePool->base, sparsePool->bytes}}), std::runtime_error);
    EXPECT_NO_THROW(manager->waitForSparseRegistration({{shrunkPool->base, shrunkPool->bytes}}));

    // Discard sleep rejects both non-empty and empty registration calls until materialized again.
    manager->releaseGpuMemory(/*discard=*/true);
    EXPECT_THROW(manager->waitForSparseRegistration({}), std::runtime_error);
    EXPECT_THROW(manager->waitForSparseRegistration({{shrunkPool->base, shrunkPool->bytes}}), std::runtime_error);

    manager->materializeGpuMemory(/*zero=*/true);
    auto const rematerializedPool = findPoolByMedium(*manager, CacheTier::HOST_MEM);
    ASSERT_TRUE(rematerializedPool.has_value());
    EXPECT_NO_THROW(manager->waitForSparseRegistration({{rematerializedPool->base, rematerializedPool->bytes}}));

    // Shutdown rejects registration readiness calls.
    manager->shutdown();
    EXPECT_THROW(manager->waitForSparseRegistration({}), std::runtime_error);
    EXPECT_THROW(manager->waitForSparseRegistration({{rematerializedPool->base, rematerializedPool->bytes}}),
        std::runtime_error);
}

} // namespace
