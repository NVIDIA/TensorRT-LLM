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

#include "routeMapPaddingCheck.h"
#include "tensorrt_llm/kernels/moe/trtllmGen/routing/RoutingMiniMax2SingleCta.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

namespace tensorrt_llm::tests::kernels::moeRoutingPadding
{
namespace
{

TEST(MiniMax2RoutingPaddingTest, InitializesSingleCtaPaddingToNegOne)
{
    int major = 0;
    int minor = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
    ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
    if (major != 10 || (minor != 0 && minor != 3))
    {
        GTEST_SKIP() << "MiniMax2 single-CTA routing requires SM100 or SM103";
    }

    constexpr int32_t kNumTokens = 9;
    constexpr int32_t kNumExperts = 128;
    constexpr int32_t kTopK = 4;
    constexpr int32_t kTileTokensDim = 8;
    int32_t const maxCtas = maxNumCtasInBatchDim(kNumTokens, kTopK, kNumExperts, kTileTokensDim);

    std::vector<float> hostScores(kNumTokens * kNumExperts, -20.0f);
    for (int32_t t = 0; t < kNumTokens; ++t)
    {
        std::fill_n(hostScores.begin() + t * kNumExperts, kTopK, 20.0f);
    }

    auto stream = std::make_shared<runtime::CudaStream>();
    runtime::BufferManager buffers(stream);
    auto scores = buffers.gpu(hostScores.size(), DataType::kFLOAT);
    auto bias = buffers.gpu(kNumExperts, DataType::kFLOAT);
    auto expandedToPermuted = buffers.gpu(kNumTokens * kTopK, DataType::kINT32);
    auto permutedToToken = buffers.gpu(maxCtas * kTileTokensDim, DataType::kINT32);
    auto permutedIdxSize = buffers.gpu(1, DataType::kINT32);
    auto ctaToBatch = buffers.gpu(maxCtas, DataType::kINT32);
    auto ctaToMnLimit = buffers.gpu(maxCtas, DataType::kINT32);
    auto numNonExitingCtas = buffers.gpu(1, DataType::kINT32);
    buffers.copy(hostScores.data(), *scores, runtime::MemoryType::kCPU);
    buffers.setZero(*bias);
    buffers.setZero(*permutedToToken);

    namespace routing = ::moe::dev::routing;
    using Dtype = batchedGemm::trtllm::gen::Dtype;
    routing::routingCustom::Data data{};
    data.mNumTokens = kNumTokens;
    data.mNumExperts = kNumExperts;
    data.mTopK = kTopK;
    data.mTileTokensDim = kTileTokensDim;
    data.mPaddingLog2 = 3;
    data.mNumLocalExperts = kNumExperts;
    data.mDtypeInput = Dtype::Fp32;
    data.mDtypeBias = Dtype::Fp32;
    data.mDtypeOutput = Dtype::Bfloat16;
    data.mPreprocessType = routing::RoutingPreprocessType::SigmoidBias;
    data.mPostprocessType = routing::RoutingPostprocessType::ScaledSumNormalize;
    data.mPtrScores = scores->data();
    data.mPtrRoutingBias = bias->data();
    data.mPtrExpandedIdxToPermutedIdx = expandedToPermuted->getBufferPtr<int32_t>();
    data.mPtrPermutedIdxToTokenIdx = permutedToToken->getBufferPtr<int32_t>();
    data.mPtrPermutedIdxSize = permutedIdxSize->getBufferPtr<int32_t>();
    data.mPtrCtaIdxXyToBatchIdx = ctaToBatch->getBufferPtr<int32_t>();
    data.mPtrCtaIdxXyToMnLimit = ctaToMnLimit->getBufferPtr<int32_t>();
    data.mPtrNumNonExitingCtas = numNonExitingCtas->getBufferPtr<int32_t>();
    ASSERT_TRUE(routing::routingMiniMax2SingleCta::run(data, 0, 0, stream->get()));

    assertActiveTilePaddingIsNegOne(kNumTokens, kTopK, kTileTokensDim,
        copyToHost<int32_t>(buffers, *stream, *permutedIdxSize)[0],
        copyToHost<int32_t>(buffers, *stream, *numNonExitingCtas)[0],
        copyToHost<int32_t>(buffers, *stream, *ctaToMnLimit), copyToHost<int32_t>(buffers, *stream, *permutedToToken),
        copyToHost<int32_t>(buffers, *stream, *expandedToPermuted));
}

} // namespace
} // namespace tensorrt_llm::tests::kernels::moeRoutingPadding
