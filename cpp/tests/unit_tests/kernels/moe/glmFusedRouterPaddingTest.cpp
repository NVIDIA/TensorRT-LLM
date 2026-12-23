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

#include "glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/csrc/glmMoeFusedRouter.h"
#include "routeMapPaddingCheck.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace tensorrt_llm::tests::kernels::moeRoutingPadding
{
namespace
{

using tensorrt_llm::runtime::BufferManager;
using tensorrt_llm::runtime::CudaStream;
using tensorrt_llm::runtime::MemoryType;

class GlmFusedRouterPaddingTest : public ::testing::TestWithParam<int32_t>
{
};

TEST_P(GlmFusedRouterPaddingTest, InitializesActiveTilePaddingToNegOne)
{
#ifdef PLACEHOLDER_KERNELS
    GTEST_SKIP() << "glm_moe_dsa fused router kernels not built for this CUDA architecture set";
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
    if (major != 10)
    {
        GTEST_SKIP() << "glm_moe_dsa fused router runs on SM10x only";
    }

    int32_t const numTokens = GetParam();
    constexpr int32_t kHiddenDim = 6144;
    constexpr int32_t kNumExperts = 256;
    constexpr int32_t kTopK = 8;
    constexpr int32_t kTileTokensDim = 8;
    constexpr float kRoutedScalingFactor = 2.5f;

    int32_t const maxCtas = maxNumCtasInBatchDim(numTokens, kTopK, kNumExperts, kTileTokensDim);
    int32_t const maxPermutedPadded = maxCtas * kTileTokensDim;

    std::vector<__nv_bfloat16> hostHidden(static_cast<size_t>(numTokens) * kHiddenDim);
    for (int32_t t = 0; t < numTokens; ++t)
    {
        for (int32_t h = 0; h < kHiddenDim; ++h)
        {
            float const val = 0.05f * std::sin(0.017f * static_cast<float>((t + 1) * 31 + h));
            hostHidden[static_cast<size_t>(t) * kHiddenDim + h] = __float2bfloat16(val);
        }
    }

    std::vector<__nv_bfloat16> hostWeight(static_cast<size_t>(kNumExperts) * kHiddenDim);
    for (int32_t e = 0; e < kNumExperts; ++e)
    {
        for (int32_t h = 0; h < kHiddenDim; ++h)
        {
            float const val = 0.05f * std::cos(0.011f * static_cast<float>((e + 1) * 19 + h));
            hostWeight[static_cast<size_t>(e) * kHiddenDim + h] = __float2bfloat16(val);
        }
    }

    std::vector<__nv_bfloat16> hostBias(kNumExperts);
    for (int32_t e = 0; e < kNumExperts; ++e)
    {
        hostBias[e] = __float2bfloat16(0.01f * static_cast<float>((e % 11) - 5));
    }

    constexpr int32_t kWorkspaceWords = TRTLLM_MV2_NS::kernels::glm_moe_dsa::kFusedRouterWorkspaceWords;
    std::vector<int32_t> hostWorkspace(kWorkspaceWords, static_cast<int32_t>(0x80000000u));
    for (int32_t i = kWorkspaceWords - 4; i < kWorkspaceWords; ++i)
    {
        hostWorkspace[i] = 0;
    }

    auto stream = std::make_shared<CudaStream>();
    BufferManager bufferManager(stream);

    auto hidden = bufferManager.gpu(hostHidden.size(), tensorrt_llm::DataType::kBF16);
    auto weight = bufferManager.gpu(hostWeight.size(), tensorrt_llm::DataType::kBF16);
    auto bias = bufferManager.gpu(hostBias.size(), tensorrt_llm::DataType::kBF16);
    auto workspace = bufferManager.gpu(hostWorkspace.size(), tensorrt_llm::DataType::kINT32);
    auto expertWeights = bufferManager.gpu(static_cast<size_t>(numTokens) * kTopK, tensorrt_llm::DataType::kBF16);
    auto expandedToPermuted = bufferManager.gpu(static_cast<size_t>(numTokens) * kTopK, tensorrt_llm::DataType::kINT32);
    auto permutedToToken
        = bufferManager.gpu(static_cast<size_t>(maxPermutedPadded + 1), tensorrt_llm::DataType::kINT32);
    auto permutedIdxSize = bufferManager.gpu(1, tensorrt_llm::DataType::kINT32);
    auto ctaToBatch = bufferManager.gpu(static_cast<size_t>(maxCtas), tensorrt_llm::DataType::kINT32);
    auto ctaToMnLimit = bufferManager.gpu(static_cast<size_t>(maxCtas), tensorrt_llm::DataType::kINT32);
    auto numNonExitingCtas = bufferManager.gpu(1, tensorrt_llm::DataType::kINT32);

    bufferManager.copy(hostHidden.data(), *hidden, MemoryType::kCPU);
    bufferManager.copy(hostWeight.data(), *weight, MemoryType::kCPU);
    bufferManager.copy(hostBias.data(), *bias, MemoryType::kCPU);
    bufferManager.copy(hostWorkspace.data(), *workspace, MemoryType::kCPU);
    bufferManager.setZero(*permutedToToken);
    bufferManager.setZero(*permutedIdxSize);
    bufferManager.setZero(*ctaToMnLimit);
    bufferManager.setZero(*numNonExitingCtas);

    TRTLLM_MV2_NS::kernels::glm_moe_dsa::invokeFusedRouter(hidden->data(), weight->data(), kHiddenDim,
        workspace->getBufferPtr<int32_t>(), bias->data(), batchedGemm::trtllm::gen::Dtype::Bfloat16, numTokens,
        kNumExperts, kTopK, 0, kNumExperts, kRoutedScalingFactor, kTileTokensDim,
        permutedIdxSize->getBufferPtr<int32_t>(), expandedToPermuted->getBufferPtr<int32_t>(),
        permutedToToken->getBufferPtr<int32_t>(), expertWeights->data(), ctaToBatch->getBufferPtr<int32_t>(),
        ctaToMnLimit->getBufferPtr<int32_t>(), numNonExitingCtas->getBufferPtr<int32_t>(), stream->get());
    stream->synchronize();

    auto const hostPermSize = copyToHost<int32_t>(bufferManager, *stream, *permutedIdxSize);
    auto const hostNumCtas = copyToHost<int32_t>(bufferManager, *stream, *numNonExitingCtas);
    auto const hostLimits = copyToHost<int32_t>(bufferManager, *stream, *ctaToMnLimit);
    auto const hostP2t = copyToHost<int32_t>(bufferManager, *stream, *permutedToToken);
    auto const hostExpandedToPermuted = copyToHost<int32_t>(bufferManager, *stream, *expandedToPermuted);

    assertActiveTilePaddingIsNegOne(
        numTokens, kTopK, kTileTokensDim, hostPermSize[0], hostNumCtas[0], hostLimits, hostP2t, hostExpandedToPermuted);
}

INSTANTIATE_TEST_SUITE_P(GlmFusedRouter, GlmFusedRouterPaddingTest, ::testing::Values(4, 12, 20));

} // namespace
} // namespace tensorrt_llm::tests::kernels::moeRoutingPadding
