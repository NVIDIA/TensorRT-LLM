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

#include <gtest/gtest.h>

namespace tensorrt_llm::tests::kernels::moeRoutingPadding
{

void assertActiveTilePaddingIsNegOne(int32_t numTokens, int32_t topK, int32_t tileTokensDim, int32_t permutedIdxSize,
    int32_t numNonExitingCtas, std::vector<int32_t> const& ctaLimits, std::vector<int32_t> const& p2t,
    std::vector<int32_t> const& expandedToPermuted)
{
    ASSERT_GT(permutedIdxSize, 0);
    ASSERT_GT(numNonExitingCtas, 0);
    ASSERT_EQ(numNonExitingCtas * tileTokensDim, permutedIdxSize);
    ASSERT_LE(static_cast<size_t>(numNonExitingCtas), ctaLimits.size());
    ASSERT_LE(static_cast<size_t>(permutedIdxSize), p2t.size());
    ASSERT_EQ(expandedToPermuted.size(), static_cast<size_t>(numTokens) * topK);

    for (size_t expandedIdx = 0; expandedIdx < expandedToPermuted.size(); ++expandedIdx)
    {
        int32_t const permutedIdx = expandedToPermuted[expandedIdx];
        ASSERT_GE(permutedIdx, 0) << "expanded index " << expandedIdx;
        ASSERT_LT(permutedIdx, permutedIdxSize) << "expanded index " << expandedIdx;
        int32_t const tokenIdx = static_cast<int32_t>(expandedIdx / topK);
        ASSERT_EQ(p2t[permutedIdx], tokenIdx) << "expanded index " << expandedIdx << " permuted slot " << permutedIdx;
    }

    int32_t totalPaddingSlots = 0;
    for (int32_t c = 0; c < numNonExitingCtas; ++c)
    {
        int32_t const ctaStart = c * tileTokensDim;
        int32_t const ctaEnd = ctaStart + tileTokensDim;
        int32_t const mnLimit = ctaLimits[c];
        ASSERT_GT(mnLimit, ctaStart) << "cta " << c;
        ASSERT_LE(mnLimit, ctaEnd) << "cta " << c;
        for (int32_t i = ctaStart; i < mnLimit; ++i)
        {
            ASSERT_GE(p2t[i], 0) << "cta " << c << " valid slot " << i;
            ASSERT_LT(p2t[i], numTokens) << "cta " << c << " valid slot " << i;
        }
        for (int32_t i = mnLimit; i < ctaEnd; ++i)
        {
            EXPECT_EQ(p2t[i], -1) << "cta " << c << " padding slot " << i;
            ++totalPaddingSlots;
        }
    }
    ASSERT_GT(totalPaddingSlots, 0);
}

} // namespace tensorrt_llm::tests::kernels::moeRoutingPadding
