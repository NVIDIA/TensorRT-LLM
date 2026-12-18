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

// GPU physical pieces of the KV cache manager v2: their size (gpuPhysMemSize, capped by
// TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB) and, on a GPU, that a manager built from large pieces backs every page
// at its address. The GPU test reads the configured cap, so run the binary once without the variable (32 MiB pieces)
// and once with TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB=512 (128 MiB pieces for its 70 GiB quota).

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storageManager.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;

constexpr size_t kMiB = size_t{1} << 20;
constexpr size_t kGiB = size_t{1} << 30;

TEST(KvCacheManagerV2PhysPieceTest, PieceSizeFollowsTheQuotaUpToTheCap)
{
    // The default cap (exponent 4): 32 MiB.
    EXPECT_EQ(gpuPhysMemSize(0, 4), 2 * kMiB);
    EXPECT_EQ(gpuPhysMemSize(kGiB - 1, 4), 2 * kMiB);
    EXPECT_EQ(gpuPhysMemSize(kGiB, 4), 2 * kMiB);
    EXPECT_EQ(gpuPhysMemSize(2 * kGiB, 4), 4 * kMiB);
    EXPECT_EQ(gpuPhysMemSize(3 * kGiB, 4), 4 * kMiB);
    EXPECT_EQ(gpuPhysMemSize(16 * kGiB, 4), 32 * kMiB);
    EXPECT_EQ(gpuPhysMemSize(194 * kGiB, 4), 32 * kMiB);
    // The 512 MiB cap (exponent 8): a GB300 ctx rank's KV (81.8 GiB) and a gen rank's (about 194 GiB).
    EXPECT_EQ(gpuPhysMemSize(81 * kGiB + 800 * kMiB, 8), 128 * kMiB);
    EXPECT_EQ(gpuPhysMemSize(194 * kGiB, 8), 256 * kMiB);
    EXPECT_EQ(gpuPhysMemSize(600 * kGiB, 8), 512 * kMiB);
    // 512 to 1023 pieces per GPU for quotas of 1 GiB to 512 GiB.
    for (size_t const gib : {1, 2, 3, 7, 64, 100, 255, 256, 511})
    {
        size_t const pieces = gib * kGiB / gpuPhysMemSize(gib * kGiB, 8);
        EXPECT_GE(pieces, 512U) << gib << " GiB";
        EXPECT_LE(pieces, 1023U) << gib << " GiB";
    }
}

TEST(KvCacheManagerV2PhysPieceTest, TheCapComesFromTheEnvironment)
{
    char const* value = std::getenv("TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB");
    int expected = 4;
    if (value != nullptr && value[0] != '\0')
    {
        expected = 0;
        while ((2L << expected) < std::atol(value))
        {
            ++expected;
        }
    }
    EXPECT_EQ(gpuPhysMemMaxExponent(), expected);
    EXPECT_EQ(CacheLevelManager::cacheTierGranularity(CacheTier::GPU_MEM, 600 * kGiB), (2 * kMiB) << expected);
}

//! The allocation handle backing `address` (the retained reference is dropped again).
CUmemGenericAllocationHandle handleAt(uintptr_t address)
{
    CUmemGenericAllocationHandle handle{};
    EXPECT_EQ(cuMemRetainAllocationHandle(&handle, reinterpret_cast<void*>(address)), CUDA_SUCCESS)
        << std::hex << address;
    EXPECT_EQ(cuMemRelease(handle), CUDA_SUCCESS);
    return handle;
}

uint32_t pattern(size_t poolOrdinal, size_t slot)
{
    return static_cast<uint32_t>(0x5A000000U + (poolOrdinal << 22) + slot);
}

// Every pool of a manager with a large quota is built from equal pieces of the configured size laid end to end from
// the pool's base, and every slot addresses its own bytes: each slot gets its own word, then the first and last word
// of every slot at a piece boundary (and of 1,024 others) must still be its own. A cache resized across many pieces
// gets distinct, valid pages that read back what was written through the pool address.
TEST(KvCacheManagerV2PhysPieceTest, LargePiecesBackEveryPageAtItsAddress)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    ASSERT_EQ(cudaMemGetInfo(&freeBytes, &totalBytes), cudaSuccess);
    size_t const quota = std::min<size_t>(70 * kGiB, freeBytes / 2 / kGiB * kGiB);
    if (quota < 8 * kGiB)
    {
        GTEST_SKIP() << "needs 16 GiB of free GPU memory";
    }
    size_t const piece = CacheLevelManager::cacheTierGranularity(CacheTier::GPU_MEM, quota);

    KVCacheManagerConfig config;
    config.tokensPerBlock = 32;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{quota});
    AttentionLayerConfig full;
    full.layerId = 0;
    full.buffers.push_back(BufferConfig{"key", kMiB, std::nullopt});
    config.layers.emplace_back(std::move(full));
    AttentionLayerConfig window;
    window.layerId = 1;
    window.slidingWindowSize = 128;
    // 2,944 KiB, the size of a Muse Spark window page: it does not divide a piece, so slots straddle piece boundaries.
    window.buffers.push_back(BufferConfig{"key", 2944 * 1024, std::nullopt});
    config.layers.emplace_back(std::move(window));
    config.initialPoolRatio = std::vector<float>{0.8F, 0.2F};
    auto manager = std::make_shared<KvCacheManager>(std::move(config));

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    std::mt19937_64 rng(7);
    size_t poolOrdinal = 0;
    size_t numPieces = 0;
    size_t usedTotal = 0;
    for (auto const& group : manager->poolGroupDescs())
    {
        size_t const numSlots = static_cast<size_t>(group.numSlots);
        for (auto const& pool : group.pools)
        {
            uintptr_t const base = static_cast<uintptr_t>(pool.baseAddress);
            size_t const usedBytes = pool.slotBytes * numSlots;
            ASSERT_GT(usedBytes, 2 * piece) << "the test needs pools of several pieces";

            // Allocation: one handle per piece, every piece the configured size, pieces end to end.
            size_t const pieces = (usedBytes + piece - 1) / piece;
            std::set<CUmemGenericAllocationHandle> handles;
            for (size_t p = 0; p < pieces; ++p)
            {
                CUmemGenericAllocationHandle const first = handleAt(base + p * piece);
                EXPECT_EQ(handleAt(base + (p + 1) * piece - 2 * kMiB), first) << "piece " << p << " is one allocation";
                if (p > 0)
                {
                    EXPECT_NE(handleAt(base + p * piece - 2 * kMiB), first) << "piece " << p << " starts a new one";
                }
                handles.insert(first);
            }
            EXPECT_EQ(handles.size(), pieces);
            numPieces += pieces;
            usedTotal += usedBytes;
            // Rounding to whole pieces costs each pool less than one piece (the unified pool spec allows 0.75 GiB).
            EXPECT_LT(pieces * piece - usedBytes, piece);

            // Addressing: a distinct word per slot over the whole slot.
            for (size_t slot = 0; slot < numSlots; ++slot)
            {
                ASSERT_EQ(cuMemsetD32Async(base + slot * pool.slotBytes, pattern(poolOrdinal, slot), pool.slotBytes / 4,
                              reinterpret_cast<CUstream>(stream)),
                    CUDA_SUCCESS);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            std::set<size_t> probes;
            for (size_t p = 1; p < pieces; ++p)
            {
                size_t const boundary = p * piece;
                size_t const slot = boundary / pool.slotBytes; // holds the boundary's first byte
                for (size_t s : {slot - 1, slot, slot + 1})
                {
                    if (s < numSlots)
                    {
                        probes.insert(s);
                    }
                }
            }
            std::uniform_int_distribution<size_t> pick(0, numSlots - 1);
            for (int i = 0; i < 1024; ++i)
            {
                probes.insert(pick(rng));
            }
            size_t bad = 0;
            for (size_t const slot : probes)
            {
                uint32_t head = 0;
                uint32_t tail = 0;
                uintptr_t const at = base + slot * pool.slotBytes;
                ASSERT_EQ(cudaMemcpy(&head, reinterpret_cast<void*>(at), 4, cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(
                    cudaMemcpy(&tail, reinterpret_cast<void*>(at + pool.slotBytes - 4), 4, cudaMemcpyDeviceToHost),
                    cudaSuccess);
                bad += head != pattern(poolOrdinal, slot) || tail != pattern(poolOrdinal, slot);
            }
            EXPECT_EQ(bad, 0U) << "of " << probes.size() << " slots checked in pool " << poolOrdinal;
            ++poolOrdinal;
        }
    }
    EXPECT_GE(poolOrdinal, 2U);
    // The quota is split in whole pieces: what the slots do not use is at most one piece (plus a slot) per pool.
    EXPECT_GE(usedTotal + poolOrdinal * (piece + 3 * kMiB), quota);
    std::printf(
        "[ phys piece ] quota %zu GiB, piece %zu MiB, %zu pools, %zu pieces, slots use %.3f GiB "
        "(%.3f GiB not)\n",
        quota / kGiB, piece / kMiB, poolOrdinal, numPieces, static_cast<double>(usedTotal) / kGiB,
        static_cast<double>(quota - std::min(quota, usedTotal)) / kGiB);

    // A cache whose full-attention pages span many pieces: valid, distinct pages that hold what is written to them
    // through the pool address (pool base + slot * slot bytes, the address another process's mapping uses).
    auto cache = manager->createKvCache();
    ASSERT_TRUE(cache->resume(reinterpret_cast<CUstream>(stream)));
    int const blocks = static_cast<int>(std::min<size_t>(4096, 6 * piece / kMiB));
    ASSERT_TRUE(cache->resize(blocks * manager->tokensPerBlock()));
    auto const descs = manager->poolGroupDescs();
    LayerGroupId const fullGroup = manager->getLayerGroupId(0);
    auto const pages = cache->getBasePageIndices(fullGroup);
    ASSERT_EQ(pages.size(), blocks);
    std::set<int> const distinct(pages.begin(), pages.end());
    EXPECT_EQ(distinct.size(), static_cast<size_t>(pages.size()));
    PoolGroupDesc const* fullDesc = nullptr;
    for (auto const& group : descs)
    {
        if (group.pools.at(PoolIndex{0}).slotBytes == kMiB)
        {
            fullDesc = &group;
        }
    }
    ASSERT_NE(fullDesc, nullptr);
    uintptr_t const fullBase = static_cast<uintptr_t>(fullDesc->pools.at(PoolIndex{0}).baseAddress);
    for (int i = 0; i < pages.size(); ++i)
    {
        ASSERT_GE(pages[i], 0);
        ASSERT_LT(static_cast<size_t>(pages[i]), static_cast<size_t>(fullDesc->numSlots));
        uintptr_t const at = fullBase + static_cast<size_t>(pages[i]) * kMiB;
        ASSERT_EQ(
            cuMemsetD32Async(at, 0xC0DE0000U + static_cast<uint32_t>(i), kMiB / 4, reinterpret_cast<CUstream>(stream)),
            CUDA_SUCCESS);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    size_t bad = 0;
    for (int i = 0; i < pages.size(); ++i)
    {
        uint32_t tail = 0;
        uintptr_t const at = fullBase + static_cast<size_t>(pages[i]) * kMiB + kMiB - 4;
        ASSERT_EQ(cudaMemcpy(&tail, reinterpret_cast<void*>(at), 4, cudaMemcpyDeviceToHost), cudaSuccess);
        bad += tail != 0xC0DE0000U + static_cast<uint32_t>(i);
    }
    EXPECT_EQ(bad, 0U) << "of " << pages.size() << " pages";
    cache->close();
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

} // namespace
