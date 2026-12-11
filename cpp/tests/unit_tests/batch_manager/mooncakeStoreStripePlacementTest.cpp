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

// The slot placement of a striped Mooncake store level (mooncake_store_worker/stripePlacement.h).

#include "tensorrt_llm/mooncake_store_worker/stripePlacement.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace
{

using tensorrt_llm::mooncake_store_worker::checkStripeWeights;
using tensorrt_llm::mooncake_store_worker::kMaxStripeSegments;
using tensorrt_llm::mooncake_store_worker::kMaxStripeWeightSum;
using tensorrt_llm::mooncake_store_worker::stripePlacement;

void expectEveryPrefixWithinItsShare(std::vector<uint8_t> const& placement, std::vector<uint64_t> const& weights)
{
    __int128 total = 0;
    for (uint64_t const weight : weights)
    {
        total += weight;
    }
    std::vector<uint64_t> counts(weights.size(), 0);
    for (size_t k = 0; k < placement.size(); ++k)
    {
        EXPECT_LT(placement[k], weights.size());
        ++counts[placement[k]];
        auto const prefix = static_cast<__int128>(k + 1);
        for (size_t i = 0; i < weights.size(); ++i)
        {
            // Never a whole slot ahead of the share: counts[i] < prefix * w_i / W + 1.
            EXPECT_LT(static_cast<__int128>(counts[i]) * total, prefix * weights[i] + total)
                << "segment " << i << " after " << k + 1 << " slots";
        }
    }
}

TEST(MooncakeStoreStripePlacementTest, EqualWeightsInterleave)
{
    EXPECT_EQ(stripePlacement(7, {1, 1, 1}), (std::vector<uint8_t>{0, 1, 2, 0, 1, 2, 0}));
    EXPECT_EQ(stripePlacement(4, {5, 5}), (std::vector<uint8_t>{0, 1, 0, 1}));
}

TEST(MooncakeStoreStripePlacementTest, WeightsSetTheShares)
{
    EXPECT_EQ(stripePlacement(6, {2, 1}), (std::vector<uint8_t>{0, 1, 0, 0, 1, 0}));
    auto const placement = stripePlacement(9, {1, 2});
    EXPECT_EQ(placement, (std::vector<uint8_t>{1, 0, 1, 1, 0, 1, 1, 0, 1}));
}

TEST(MooncakeStoreStripePlacementTest, OneSegmentTakesEverySlot)
{
    EXPECT_EQ(stripePlacement(3, {42}), (std::vector<uint8_t>{0, 0, 0}));
    EXPECT_TRUE(stripePlacement(0, {1, 2}).empty());
}

TEST(MooncakeStoreStripePlacementTest, EveryPrefixStaysWithinItsShare)
{
    // Provider-sized weights (bytes), uneven small ones, and the most segments.
    std::vector<std::vector<uint64_t>> const cases{
        {477815111680ULL, 477815111680ULL, 390842023936ULL, 477815111680ULL, 429496729600ULL},
        {5, 3, 2, 7},
        std::vector<uint64_t>(kMaxStripeSegments, 1),
    };
    for (auto const& weights : cases)
    {
        uint64_t constexpr kSlots = 20000;
        auto const placement = stripePlacement(kSlots, weights);
        expectEveryPrefixWithinItsShare(placement, weights);
        std::vector<uint64_t> counts(weights.size(), 0);
        for (uint8_t const segment : placement)
        {
            ++counts[segment];
        }
        __int128 total = 0;
        for (uint64_t const weight : weights)
        {
            total += weight;
        }
        for (size_t i = 0; i < weights.size(); ++i)
        {
            // Within one slot of the exact share (the counts sum to kSlots, none is a slot over).
            __int128 const share = static_cast<__int128>(kSlots) * weights[i];
            EXPECT_GT(static_cast<__int128>(counts[i] + 1) * total, share - total) << "segment " << i;
        }
    }
}

TEST(MooncakeStoreStripePlacementTest, BadWeightsAreRefused)
{
    EXPECT_THROW(stripePlacement(1, {}), std::invalid_argument);
    EXPECT_THROW(stripePlacement(1, {1, 0}), std::invalid_argument);
    EXPECT_THROW(stripePlacement(1, std::vector<uint64_t>(kMaxStripeSegments + 1, 1)), std::invalid_argument);
    EXPECT_THROW(checkStripeWeights({kMaxStripeWeightSum, 1}), std::invalid_argument);
    EXPECT_THROW(checkStripeWeights({UINT64_MAX, UINT64_MAX}), std::invalid_argument);
    EXPECT_NO_THROW(checkStripeWeights({kMaxStripeWeightSum / 2, kMaxStripeWeightSum / 2}));
    EXPECT_EQ(stripePlacement(2, {kMaxStripeWeightSum / 2, kMaxStripeWeightSum / 2}), (std::vector<uint8_t>{0, 1}));
}

} // namespace
