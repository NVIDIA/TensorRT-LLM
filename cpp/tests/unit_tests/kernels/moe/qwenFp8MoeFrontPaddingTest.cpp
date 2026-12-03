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

#include "qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/csrc/fp8BlockScaleMoeFront.h"
#include "routeMapPaddingCheck.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace tensorrt_llm::tests::kernels::moe_routing_padding
{
namespace
{

using tensorrt_llm::runtime::BufferManager;
using tensorrt_llm::runtime::CudaStream;
using tensorrt_llm::runtime::MemoryType;

struct QwenFrontCase
{
    int32_t numTokens;
    int32_t tileTokensDim;
};

class QwenFp8MoeFrontPaddingTest : public ::testing::TestWithParam<QwenFrontCase>
{
};

TEST_P(QwenFp8MoeFrontPaddingTest, InitializesActiveTilePaddingToNegOne)
{
#ifdef PLACEHOLDER_KERNELS
    GTEST_SKIP() << "fp8_block_scale_moe_front kernels not built for this CUDA architecture set";
#endif
    int deviceCount = 0;
    ASSERT_EQ(cudaGetDeviceCount(&deviceCount), cudaSuccess);
    if (deviceCount == 0)
    {
        GTEST_SKIP() << "No CUDA device available";
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    int major = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
    if (major != 9 && major != 10)
    {
        GTEST_SKIP() << "fp8_block_scale_moe_front test targets SM90 and SM10x";
    }

    auto const param = GetParam();
    int32_t const numTokens = param.numTokens;
    int32_t const tileTokensDim = param.tileTokensDim;
    constexpr int32_t numExperts = 512;
    constexpr int32_t topK = 10;

    int32_t const maxCtas = maxNumCtasInBatchDim(numTokens, topK, numExperts, tileTokensDim);
    int32_t const maxPermutedPadded = maxCtas * tileTokensDim;

    std::vector<__nv_bfloat16> hostScores(static_cast<size_t>(numTokens) * numExperts);
    for (int32_t t = 0; t < numTokens; ++t)
    {
        for (int32_t e = 0; e < numExperts; ++e)
        {
            float const val = std::sin(0.13f * static_cast<float>(t * 17 + e)) + 0.05f * static_cast<float>(e % 7);
            hostScores[static_cast<size_t>(t) * numExperts + e] = __float2bfloat16(val);
        }
    }

    auto stream = std::make_shared<CudaStream>();
    BufferManager bufferManager(stream);

    auto scores = bufferManager.gpu(hostScores.size(), tensorrt_llm::DataType::kBF16);
    auto topKWeights = bufferManager.gpu(static_cast<size_t>(numTokens) * topK, tensorrt_llm::DataType::kBF16);
    auto expandedToPermuted = bufferManager.gpu(static_cast<size_t>(numTokens) * topK, tensorrt_llm::DataType::kINT32);
    auto permutedToToken
        = bufferManager.gpu(static_cast<size_t>(maxPermutedPadded + 1), tensorrt_llm::DataType::kINT32);
    auto permutedIdxSize = bufferManager.gpu(1, tensorrt_llm::DataType::kINT32);
    auto ctaToBatch = bufferManager.gpu(static_cast<size_t>(maxCtas), tensorrt_llm::DataType::kINT32);
    auto ctaToMnLimit = bufferManager.gpu(static_cast<size_t>(maxCtas), tensorrt_llm::DataType::kINT32);
    auto numNonExitingCtas = bufferManager.gpu(1, tensorrt_llm::DataType::kINT32);

    bufferManager.copy(hostScores.data(), *scores, MemoryType::kCPU);
    bufferManager.setZero(*permutedToToken);
    bufferManager.setZero(*permutedIdxSize);
    bufferManager.setZero(*ctaToMnLimit);
    bufferManager.setZero(*numNonExitingCtas);

    TRTLLM_MV2_NS::kernels::fp8_block_scale_moe_front::Data data{};
    data.ptrScores = scores->data();
    data.numTokens = numTokens;
    data.numExperts = numExperts;
    data.topK = topK;
    data.tileTokensDim = tileTokensDim;
    data.localExpertsStartIdx = 0;
    data.numLocalExperts = numExperts;
    data.hiddenDim = 0;
    data.usePdl = false;
    data.ptrTopKWeights = topKWeights->data();
    data.ptrExpandedIdxToPermutedIdx = expandedToPermuted->getBufferPtr<int32_t>();
    data.ptrPermutedIdxToTokenIdx = permutedToToken->getBufferPtr<int32_t>();
    data.ptrPermutedIdxSize = permutedIdxSize->getBufferPtr<int32_t>();
    data.ptrCtaIdxXyToBatchIdx = ctaToBatch->getBufferPtr<int32_t>();
    data.ptrCtaIdxXyToMnLimit = ctaToMnLimit->getBufferPtr<int32_t>();
    data.ptrNumNonExitingCtas = numNonExitingCtas->getBufferPtr<int32_t>();

    TRTLLM_MV2_NS::kernels::fp8_block_scale_moe_front::run(data, stream->get());
    stream->synchronize();

    auto const hostPermSize = copyToHost<int32_t>(bufferManager, *stream, *permutedIdxSize);
    auto const hostNumCtas = copyToHost<int32_t>(bufferManager, *stream, *numNonExitingCtas);
    auto const hostLimits = copyToHost<int32_t>(bufferManager, *stream, *ctaToMnLimit);
    auto const hostP2t = copyToHost<int32_t>(bufferManager, *stream, *permutedToToken);

    assertActiveTilePaddingIsNegOne(numTokens, tileTokensDim, hostPermSize[0], hostNumCtas[0], hostLimits, hostP2t);
}

INSTANTIATE_TEST_SUITE_P(
    QwenFp8Front, QwenFp8MoeFrontPaddingTest, ::testing::Values(QwenFrontCase{16, 8}, QwenFrontCase{4, 16}));

} // namespace
} // namespace tensorrt_llm::tests::kernels::moe_routing_padding
