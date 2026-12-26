/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "tests/unit_tests/kernels/moe/routing/routingTest.h"
#include "tensorrt_llm/common/tllmDataType.h"

namespace tensorrt_llm::tests::kernels::routing
{

template <typename T>
void RoutingKernelTest<T>::SetUp()
{
    mStream = std::make_shared<tensorrt_llm::runtime::CudaStream>();
    mBufferManager = std::make_shared<tensorrt_llm::runtime::BufferManager>(mStream);

    auto const device = tc::getDevice();
    cudaGetDeviceProperties(&mDeviceProp, device);
}

template <typename T>
void RoutingKernelTest<T>::TearDown()
{
}

template <typename T>
void RoutingKernelTest<T>::allocateBuffers(RoutingKernelTestParam const& param)
{
    auto const numTokens = param.numTokens;
    auto const numExperts = param.numExperts;
    auto const topK = param.topK;
    // auto const paddingLog2 = param.paddingLog2;
    auto const tileTokensDim = param.tileTokensDim;
    auto const localExpertsStartIdx = param.localExpertsStartIdx;
    auto const localExpertsStrideLog2 = param.localExpertsStrideLog2;
    auto const numLocalExperts = param.numLocalExperts;
    auto const usePdl = param.usePdl;
    auto const doSoftmaxBeforeTopK = param.doSoftmaxBeforeTopK;
    auto const normTopkProb = param.normTopkProb;
    auto const useTopKAsInput = param.useTopKAsInput;

    int64_t countsSize = 2 * numExperts;
    if (param.routingMethod == RoutingMethodType::DeepSeekV3)
    {
        countsSize = 2 * 256;
    }
    mPtrExpertCountsHost = mBufferManager->pinned(ITensor::makeShape({countsSize}), tensorrt_llm::DataType::kINT32);
    mPtrExpertCountsDevice = mBufferManager->gpu(ITensor::makeShape({countsSize}), tensorrt_llm::DataType::kINT32);

    int64_t permIdxSize = 1;
    mPtrPermutedIdxSizeHost = mBufferManager->pinned(ITensor::makeShape({permIdxSize}), tensorrt_llm::DataType::kINT32);
    mPtrPermutedIdxSizeDevice = mBufferManager->gpu(ITensor::makeShape({permIdxSize}), tensorrt_llm::DataType::kINT32);

    int64_t expIdxToPermIdxSize = numTokens * topK;
    mPtrExpandedIdxToPermutedIdxHost
        = mBufferManager->pinned(ITensor::makeShape({expIdxToPermIdxSize}), tensorrt_llm::DataType::kINT32);
    mPtrExpandedIdxToPermutedIdxDevice
        = mBufferManager->gpu(ITensor::makeShape({expIdxToPermIdxSize}), tensorrt_llm::DataType::kINT32);

    // int64_t permIdxToTokenIdxSize = (numTokens * topK + (numExperts << paddingLog2) - numExperts);
    int64_t permIdxToTokenIdxSize = (numTokens * topK + (numExperts * tileTokensDim) - numExperts);
    mPtrPermutedIdxToTokenIdxHost
        = mBufferManager->pinned(ITensor::makeShape({permIdxToTokenIdxSize}), tensorrt_llm::DataType::kINT32);
    mPtrPermutedIdxToTokenIdxDevice
        = mBufferManager->gpu(ITensor::makeShape({permIdxToTokenIdxSize}), tensorrt_llm::DataType::kINT32);

    int64_t expWeightsSize = numTokens * topK;
    mPtrTopKWeightsHost = mBufferManager->pinned(ITensor::makeShape({expWeightsSize}), TRTDataType<T>::value);
    mPtrTopKWeightsDevice = mBufferManager->gpu(ITensor::makeShape({expWeightsSize}), TRTDataType<T>::value);

    if (useTopKAsInput)
    {
        int64_t topKIdsSize = numTokens * topK;
        mPtrTopKIdsHost = mBufferManager->pinned(ITensor::makeShape({topKIdsSize}), tensorrt_llm::DataType::kINT32);
        mPtrTopKIdsDevice = mBufferManager->gpu(ITensor::makeShape({topKIdsSize}), tensorrt_llm::DataType::kINT32);
    }
    else
    {
        mPtrTopKIdsHost = nullptr;
        mPtrTopKIdsDevice = nullptr;
    }

    int64_t ctaIdxSize = numTokens * topK;
    mPtrCtaIdxXyToBatchIdxHost
        = mBufferManager->pinned(ITensor::makeShape({ctaIdxSize}), tensorrt_llm::DataType::kINT32);
    mPtrCtaIdxXyToBatchIdxDevice
        = mBufferManager->gpu(ITensor::makeShape({ctaIdxSize}), tensorrt_llm::DataType::kINT32);

    mPtrCtaIdxXyToMnLimitHost
        = mBufferManager->pinned(ITensor::makeShape({ctaIdxSize}), tensorrt_llm::DataType::kINT32);
    mPtrCtaIdxXyToMnLimitDevice = mBufferManager->gpu(ITensor::makeShape({ctaIdxSize}), tensorrt_llm::DataType::kINT32);

    int64_t numNonExitingCtasSize = 1;
    mPtrNumNonExitingCtasHost
        = mBufferManager->pinned(ITensor::makeShape({numNonExitingCtasSize}), tensorrt_llm::DataType::kINT32);
    mPtrNumNonExitingCtasDevice
        = mBufferManager->gpu(ITensor::makeShape({numNonExitingCtasSize}), tensorrt_llm::DataType::kINT32);

    int64_t idxSize = numTokens * topK * sizeof(PackedType);
    mPtrTopKPackedHost = mBufferManager->pinned(ITensor::makeShape({idxSize}), tensorrt_llm::DataType::kINT8);
    mPtrTopKPackedDevice = mBufferManager->gpu(ITensor::makeShape({idxSize}), tensorrt_llm::DataType::kINT8);
    mCurandStatesDevice
        = mBufferManager->gpu(ITensor::makeShape({numTokens, sizeof(curandState_t)}), tensorrt_llm::DataType::kINT8);
}

template <typename T>
void RoutingKernelTest<T>::setupBuffers(RoutingKernelTestParam const& param)
{
    T* scoresHostPtr = mPtrScoresHost->getBufferPtr<T>();
    initData(scoresHostPtr, param.numTokens * param.numExperts, mSeed);
    mBufferManager->copy(*mPtrScoresHost, *mPtrScoresDevice);
}

////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
void RoutingKernelTest<T>::computePermutation(RoutingKernelTestParam const& param)
{

    int32_t* expertCountsHostPtr = this->mPtrExpertCountsHost->template getBufferPtr<int32_t>();
    PackedType* expIdxHostPtr
        = reinterpret_cast<PackedType*>(this->mPtrTopKPackedHost->template getBufferPtr<int8_t>());

    auto tokenToExpertHost
        = mBufferManager->pinned(ITensor::makeShape({param.numTokens * param.topK}), tensorrt_llm::DataType::kINT32);
    auto tokenToExpertHostPtr = tokenToExpertHost->getBufferPtr<int32_t>();

    auto tokenToIdxInExpertHost
        = mBufferManager->pinned(ITensor::makeShape({param.numTokens * param.topK}), tensorrt_llm::DataType::kINT32);
    auto tokenToIdxInExpertHostPtr = tokenToIdxInExpertHost->getBufferPtr<int32_t>();

    auto expertScanCountsHost
        = mBufferManager->pinned(ITensor::makeShape({param.numExperts + 1}), tensorrt_llm::DataType::kINT32);
    auto expertScanCountsHostPtr = expertScanCountsHost->getBufferPtr<int32_t>();

    auto ctaScanCountsHost
        = mBufferManager->pinned(ITensor::makeShape({param.numExperts + 1}), tensorrt_llm::DataType::kINT32);
    auto ctaScanCountsHostPtr = ctaScanCountsHost->getBufferPtr<int32_t>();

    for (int ie = 0; ie < param.numExperts + 1; ++ie)
    {
        if (ie < param.numExperts)
        {
            expertCountsHostPtr[ie] = 0;
        }
        expertScanCountsHostPtr[ie] = 0;
        ctaScanCountsHostPtr[ie] = 0;
    }

    for (int it = 0; it < param.numTokens; ++it)
    {
        for (int ie = 0; ie < param.topK; ++ie)
        {
            int32_t index = expIdxHostPtr[it * param.topK + ie].idx;
            tokenToExpertHostPtr[it * param.topK + ie] = index;

            int32_t localExpertIdx = index - param.localExpertsStartIdx;
            bool isLocalExpert = localExpertIdx >= 0 && localExpertIdx < param.numLocalExperts
                && (localExpertIdx & ((1 << param.localExpertsStrideLog2) - 1)) == 0;
            if (index >= 0 && index < param.numExperts)
            {
                tokenToIdxInExpertHostPtr[it * param.topK + ie] = expertCountsHostPtr[index];
            }
            if (isLocalExpert)
            {
                expertCountsHostPtr[index]++;
            }
        }
    }

    // Calculate prefix sum of expert counts, padded to tileTokensDim
    for (int ie = 0; ie < param.numExperts; ++ie)
    {
        int32_t tmp;
        tmp = divUpMulTileN<int32_t>(expertCountsHostPtr[ie], param.tileTokensDim);
        expertScanCountsHostPtr[ie + 1] = expertScanCountsHostPtr[ie] + tmp;
        tmp = divUpTileN(expertCountsHostPtr[ie], param.tileTokensDim);
        ctaScanCountsHostPtr[ie + 1] = ctaScanCountsHostPtr[ie] + tmp;
    }

    // Store total size needed for permuted indices buffer
    this->mPtrPermutedIdxSizeHost->template getBufferPtr<int32_t>()[0] = expertScanCountsHostPtr[param.numExperts];
    // Store total number of CTAs needed across all experts
    this->mPtrNumNonExitingCtasHost->template getBufferPtr<int32_t>()[0] = ctaScanCountsHostPtr[param.numExperts];

    auto permutedBufferMaxSize
        = param.numTokens * param.topK + mulTileN(param.numExperts, param.tileTokensDim) - param.numExperts;
    for (int ii = 0; ii < permutedBufferMaxSize; ++ii)
        this->mPtrPermutedIdxToTokenIdxHost->template getBufferPtr<int32_t>()[ii] = -1;

    for (int tokenIdx = 0; tokenIdx < param.numTokens; tokenIdx++)
    {
        for (int k = 0; k < param.topK; k++)
        {
            int const expandedIdx = tokenIdx * param.topK + k;
            int const expert = tokenToExpertHostPtr[expandedIdx];
            auto localExpertIdx = expert - param.localExpertsStartIdx;
            auto isLocalExpert = localExpertIdx >= 0 && localExpertIdx < param.numLocalExperts
                && (localExpertIdx & ((1 << param.localExpertsStrideLog2) - 1)) == 0;

            int const offsetWithinExpert = tokenToIdxInExpertHostPtr[expandedIdx];
            int const offsetForExpert = expertScanCountsHostPtr[expert];
            int const permutedIdx = isLocalExpert ? offsetForExpert + offsetWithinExpert : int32_t{-1};
            // int const permutedIdx = offsetForExpert + offsetWithinExpert;
            this->mPtrExpandedIdxToPermutedIdxHost->template getBufferPtr<int32_t>()[expandedIdx] = permutedIdx;
            if (isLocalExpert)
            {
                this->mPtrPermutedIdxToTokenIdxHost->template getBufferPtr<int32_t>()[permutedIdx] = tokenIdx;
            }
        }
    }

    for (int ie = 0; ie < param.numExperts; ++ie)
    {
        int m = expertCountsHostPtr[ie];
        // Skip if expert isn't used
        if (m == 0)
        {
            continue;
        }

        // int32_t numCta = divUpLog2(m, param.paddingLog2);
        int32_t numCta = divUpTileN(m, param.tileTokensDim);

        const int32_t localExpertIdx = (ie - param.localExpertsStartIdx) >> param.localExpertsStrideLog2;

        for (int32_t cta = 0; cta < numCta; ++cta)
        {
            // Map CTA index to expert index and compute token range for this CTA
            this->mPtrCtaIdxXyToBatchIdxHost->template getBufferPtr<int32_t>()[ctaScanCountsHostPtr[ie] + cta]
                = localExpertIdx;
            this->mPtrCtaIdxXyToMnLimitHost->template getBufferPtr<int32_t>()[ctaScanCountsHostPtr[ie] + cta]
                = std::min(mulTileN(ctaScanCountsHostPtr[ie] + cta + 1, param.tileTokensDim),
                    mulTileN(ctaScanCountsHostPtr[ie], param.tileTokensDim) + m);
        }
    }
}

template <typename T>
void RoutingKernelTest<T>::callHostFunction(RoutingKernelTestParam const& param)
{
    computeTopKExperts(param);
    computePermutation(param);
}

////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
void RoutingKernelTest<T>::verifyExpertRoutingIndices(RoutingKernelTestParam const& param)
{

    // for permuted index, there is non-determinism, thus we check set-equality
    // for this, we go over every expert and retrieve the tokens routed to it
    // we then get the associated indexes and check set equality

    auto const expandedIdxToPermutedIdxHost
        = mBufferManager->copyFrom(*mPtrExpandedIdxToPermutedIdxDevice, MemoryType::kCPU);
    auto const hostExpToPermTest = expandedIdxToPermutedIdxHost->getBufferPtr<int32_t>();

    auto const permutedIdxToTokenIdxHost = mBufferManager->copyFrom(*mPtrPermutedIdxToTokenIdxDevice, MemoryType::kCPU);
    auto const hostPermToTokTest = permutedIdxToTokenIdxHost->getBufferPtr<int32_t>();

    mStream->synchronize();

    int32_t* expIdxToPermHostptr = mPtrExpandedIdxToPermutedIdxHost->getBufferPtr<int32_t>();
    PackedType* expIdxHostPtr = reinterpret_cast<PackedType*>(mPtrTopKPackedHost->getBufferPtr<int8_t>());

    for (int ie = 0; ie < param.numExperts; ++ie)
    {
        std::set<int32_t> permutedIdx, permutedIdxTest;
        std::set<int32_t> tokenIdx, tokenIdxTest;
        auto localExpertIdx = ie - param.localExpertsStartIdx;
        auto isLocalExpert = localExpertIdx >= 0 && localExpertIdx < param.numLocalExperts
            && (localExpertIdx & ((1 << param.localExpertsStrideLog2) - 1)) == 0;

        for (int it = 0; it < param.numTokens * param.topK; ++it)
        {
            if (expIdxHostPtr[it].idx == ie)
            {
                int const permIdx = isLocalExpert ? expIdxToPermHostptr[it] : int32_t{-1};
                permutedIdx.insert(permIdx);
                if (isLocalExpert)
                {
                    tokenIdx.insert(it / param.topK);
                }
                int const permIdxTest = hostExpToPermTest[it];
                permutedIdxTest.insert(permIdxTest);
                if (isLocalExpert)
                {
                    tokenIdxTest.insert(hostPermToTokTest[permIdxTest]);
                }
            }
        }
        EXPECT_EQ(checkSetEqual(ie, permutedIdx, permutedIdxTest, "permuted idx"), true);
        EXPECT_EQ(checkSetEqual(ie, tokenIdx, tokenIdxTest, "token idx"), true);
    }

    int32_t const permutedIdxSize = mPtrPermutedIdxSizeHost->getBufferPtr<int32_t>()[0];
    int32_t const* hostPermToTokRef = mPtrPermutedIdxToTokenIdxHost->getBufferPtr<int32_t>();
    for (int32_t ii = 0; ii < permutedIdxSize; ++ii)
    {
        if (hostPermToTokRef[ii] == -1)
        {
            EXPECT_EQ(hostPermToTokTest[ii], -1)
                << "permutedIdxToTokenIdx[" << ii << "] padding slot should be -1 but got " << hostPermToTokTest[ii];
        }
    }

    // Verify that invalid expert entries produce expandedIdxToPermutedIdx == -1.
    // The loop above only checks valid experts (0..numExperts-1) and skips invalid entries.
    if (param.hasInvalidTopKInput)
    {
        for (int it = 0; it < param.numTokens * param.topK; ++it)
        {
            int16_t const expertIdx = expIdxHostPtr[it].idx;
            bool const isInvalid = (expertIdx < 0) || (expertIdx >= param.numExperts);
            if (isInvalid)
            {
                int32_t const permIdxTest = hostExpToPermTest[it];
                EXPECT_EQ(permIdxTest, -1)
                    << "expandedIdxToPermutedIdx[" << it << "] should be -1 for invalid expertId=" << expertIdx
                    << " but got " << permIdxTest;
            }
        }
    }
}

template <typename T>
void RoutingKernelTest<T>::verifyResult(RoutingKernelTestParam const& param)
{
    auto const expertWeightsHost = mBufferManager->copyFrom(*mPtrTopKWeightsDevice, MemoryType::kCPU);
    auto const expertCountsHost = mBufferManager->copyFrom(*mPtrExpertCountsDevice, MemoryType::kCPU);
    auto const permutedIdxSizeHost = mBufferManager->copyFrom(*mPtrPermutedIdxSizeDevice, MemoryType::kCPU);
    auto const numNonExitingCtasHost = mBufferManager->copyFrom(*mPtrNumNonExitingCtasDevice, MemoryType::kCPU);
    auto const ctaIdxXyToBatchIdxHost = mBufferManager->copyFrom(*mPtrCtaIdxXyToBatchIdxDevice, MemoryType::kCPU);
    auto const ctaIdxXyToMnLimitHost = mBufferManager->copyFrom(*mPtrCtaIdxXyToMnLimitDevice, MemoryType::kCPU);

    auto const expertWeightsPtr = expertWeightsHost->getBufferPtr<T>();
    auto const expertCountsPtr = expertCountsHost->getBufferPtr<int32_t>();
    auto const permutedIdxSizePtr = permutedIdxSizeHost->getBufferPtr<int32_t>();
    auto const numNonExitingCtasPtr = numNonExitingCtasHost->getBufferPtr<int32_t>();
    auto const ctaIdxXyToBatchIdxPtr = ctaIdxXyToBatchIdxHost->getBufferPtr<int32_t>();
    auto const ctaIdxXyToMnLimitPtr = ctaIdxXyToMnLimitHost->getBufferPtr<int32_t>();

    mStream->synchronize();

    if (param.getExpWeights)
    {
        EXPECT_EQ(isClose(mPtrTopKWeightsHost->getBufferPtr<T>(), expertWeightsPtr, param.numTokens * param.topK,
                      "expert weights"),
            true);
    }
    // expert counts aren't always used, but if tokens > 8 * 1024, we are sure they are used
    if (param.numTokens > param.singleClusterTokenNum)
    {
        assertEqual(mPtrExpertCountsHost->getBufferPtr<int32_t>(), expertCountsPtr, param.numExperts, "expert counts");
        // The second half of mPtrExpertCounts is only filled by the multi-kernel offsets pipeline
        // (routingIndicesOffsetsKernel). It is NOT filled by the coop kernel or cluster kernel.
        // On SM90+, both the scores path (RoutingCustomKernels.cuh) and the post-topK path
        // (RoutingFromTopKIds.cu) may use the coop kernel instead of multi-kernel for medium
        // token counts. Skip this check whenever the coop path could have been taken.
        // The coop path requires SM90+ and numExperts <= 1024.
        bool const coopMayBeUsed = (mDeviceProp.major >= 9) && (param.numExperts <= 1024);
        bool const useMultiKernelPath = !param.useTopKAsInput && !param.useTopKPackedAsInput
            && param.routingMethod != RoutingMethodType::DeepSeekV3 && !coopMayBeUsed;
        if (useMultiKernelPath)
        {
            assertEqual(mPtrExpertCountsHost->getBufferPtr<int32_t>(), expertCountsPtr + param.numExperts,
                param.numExperts, "expert counts (2)");
        }
    }

    assertEqual(mPtrPermutedIdxSizeHost->getBufferPtr<int32_t>(), permutedIdxSizePtr, 1, "permuted idx size");
    assertEqual(mPtrNumNonExitingCtasHost->getBufferPtr<int32_t>(), numNonExitingCtasPtr, 1, "#non exiting CTAs");

    verifyExpertRoutingIndices(param);

    assertEqual(mPtrCtaIdxXyToBatchIdxHost->getBufferPtr<int32_t>(), ctaIdxXyToBatchIdxPtr,
        mPtrNumNonExitingCtasHost->getBufferPtr<int32_t>()[0], "cta idx -> batch idx");
    assertEqual(mPtrCtaIdxXyToMnLimitHost->getBufferPtr<int32_t>(), ctaIdxXyToMnLimitPtr,
        mPtrNumNonExitingCtasHost->getBufferPtr<int32_t>()[0], "cta idx -> M/N limit");
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename T>
void RoutingKernelTest<T>::runTest(RoutingKernelTestParam const& param)
{
    if (mDeviceProp.major < param.requiredComputeCapability)
    {
        GTEST_SKIP() << "Skip test due to compute capability requirement.";
    }
    // Set seed to time-based seed
    resetToTimeBasedSeed();
    // Allocate buffers
    allocateBuffers(param);
    mBufferManager->setZero(*mPtrPermutedIdxToTokenIdxDevice);
    // Setup buffers
    setupBuffers(param);
    // Call host function
    callHostFunction(param);
    if (param.useTopKAsInput)
    {
        // Set the topk_ids as input
        mBufferManager->copy(*mPtrTopKIdsHost, *mPtrTopKIdsDevice);
        mBufferManager->copy(*mPtrTopKWeightsHost, *mPtrTopKWeightsDevice);
        mStream->synchronize();
    }
    else if (param.useTopKPackedAsInput)
    {
        // Set the topk_packed as input (computed by host reference, no scores)
        mBufferManager->copy(*mPtrTopKPackedHost, *mPtrTopKPackedDevice);
        mBufferManager->copy(*mPtrTopKWeightsHost, *mPtrTopKWeightsDevice);
        mStream->synchronize();
    }
    // Retrieve the workspace size of the routing kernel.
    auto const workspaceSize = getDeviceWorkspaceSize(param);
    TensorPtr workspaceDevice
        = mBufferManager->gpu(ITensor::makeShape({static_cast<int64_t>(workspaceSize)}), tensorrt_llm::DataType::kINT8);
    // Call tested function routing
    callTestedFunction(param, workspaceDevice);
    // Verify results
    verifyResult(param);
}

template class RoutingKernelTest<float>;
template class RoutingKernelTest<__nv_bfloat16>;

} // namespace tensorrt_llm::tests::kernels::routing
