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

#include "kvCacheManagerFabricMemoryTest.h"
#include "tensorrt_llm/batch_manager/cacheTransBuffer.h"
#include "tensorrt_llm/batch_manager/common.h"
#include "tensorrt_llm/batch_manager/kvCacheManager.h"
#include "tensorrt_llm/common/tllmDataType.h"

#include <gtest/gtest.h>

#include <vector>

using namespace tensorrt_llm::batch_manager::kv_cache_manager;
namespace tr = tensorrt_llm::runtime;

using BlocksPerWindow = std::map<SizeType32, std::tuple<SizeType32, SizeType32>>;

TEST_F(KVCacheManagerFabricMemoryTest, AllocatePoolsFallbackWhenFabricUnsupported)
{
    if (FabricMemory::supportFabricMemory())
    {
        GTEST_SKIP() << "This test targets hardware without fabric memory support";
    }

    auto constexpr numLayers = 4;
    auto constexpr numKvHeads = 2;
    auto constexpr sizePerHead = 64;
    auto constexpr tokensPerBlock = 8;
    auto constexpr blocksInPrimaryPool = 16;
    auto constexpr blocksInSecondaryPool = 0;
    auto constexpr maxNumSequences = 4;
    auto constexpr beamWidth = 1;
    auto constexpr maxAttentionWindow = tokensPerBlock * blocksInPrimaryPool;
    auto const stream = std::make_shared<tr::CudaStream>();

    auto const blocksPerWindow = BlocksPerWindow{{maxAttentionWindow, {blocksInPrimaryPool, blocksInSecondaryPool}}};

    BlockManager blockManager(std::vector(numLayers, numKvHeads), sizePerHead, tokensPerBlock, blocksPerWindow,
        maxNumSequences, stream, maxAttentionWindow, beamWidth,
        std::vector<BlockManager::SizeType32>{maxAttentionWindow}, tensorrt_llm::DataType::kHALF, 0, 0);
    blockManager.allocatePools(false);

    EXPECT_EQ(blockManager.getTokensPerBlock(), tokensPerBlock);
    EXPECT_EQ(blockManager.getMaxNumBlocks(), blocksInPrimaryPool);
    EXPECT_EQ(blockManager.getNumFreeBlocks(), blocksInPrimaryPool);

    // Pool should use regular GPU allocation, not fabric VMM
    auto primaryPool = blockManager.getPrimaryPool(0);
    EXPECT_NE(primaryPool, nullptr);
    EXPECT_GT(primaryPool->getSize(), 0);
    EXPECT_FALSE(isFabricVmmAllocation(primaryPool->data()))
        << "Pool should use regular GPU allocation when fabric memory is unsupported";

    blockManager.releasePools();
}

TEST_F(KVCacheManagerFabricMemoryTest, ReleasePoolsClearsFabricMemory)
{
    auto constexpr numLayers = 2;
    auto constexpr numKvHeads = 2;
    auto constexpr sizePerHead = 64;
    auto constexpr tokensPerBlock = 4;
    auto constexpr blocksInPrimaryPool = 8;
    auto constexpr blocksInSecondaryPool = 0;
    auto constexpr maxNumSequences = 2;
    auto constexpr beamWidth = 1;
    auto constexpr maxAttentionWindow = tokensPerBlock * blocksInPrimaryPool;
    auto const stream = std::make_shared<tr::CudaStream>();

    auto const blocksPerWindow = BlocksPerWindow{{maxAttentionWindow, {blocksInPrimaryPool, blocksInSecondaryPool}}};

    BlockManager blockManager(std::vector(numLayers, numKvHeads), sizePerHead, tokensPerBlock, blocksPerWindow,
        maxNumSequences, stream, maxAttentionWindow, beamWidth,
        std::vector<BlockManager::SizeType32>{maxAttentionWindow}, tensorrt_llm::DataType::kHALF, 0, 0);

    size_t freeBefore = 0;
    size_t freeAfterAlloc = 0;
    size_t freeAfterRelease = 0;
    size_t total = 0;

    cudaMemGetInfo(&freeBefore, &total);

    blockManager.allocatePools(false);
    cudaMemGetInfo(&freeAfterAlloc, &total);
    EXPECT_LT(freeAfterAlloc, freeBefore) << "allocatePools should consume GPU memory";

    blockManager.releasePools();
    cudaMemGetInfo(&freeAfterRelease, &total);
    EXPECT_GE(freeAfterRelease, freeBefore - (1U << 20U))
        << "releasePools should return GPU memory (within 1MB tolerance)";

    // Second cycle: verify no accumulation
    cudaMemGetInfo(&freeBefore, &total);
    blockManager.allocatePools(false);
    EXPECT_EQ(blockManager.getMaxNumBlocks(), blocksInPrimaryPool);
    blockManager.releasePools();
    cudaMemGetInfo(&freeAfterRelease, &total);
    EXPECT_GE(freeAfterRelease, freeBefore - (1U << 20U)) << "Second release should also return GPU memory";
}
