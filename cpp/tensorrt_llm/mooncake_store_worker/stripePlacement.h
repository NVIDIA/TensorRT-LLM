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

#pragma once

// The placement of a striped store level: which of its segments each slot object prefers. Header only and free of
// Mooncake and nanobind, so that a unit test can include it alone.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tensorrt_llm::mooncake_store_worker
{

//! The most segments one striped store level spreads over (a segment index fits a uint8_t).
constexpr size_t kMaxStripeSegments = 64;
//! The largest sum of stripe weights: keeps every running credit of the round-robin inside int64_t.
constexpr uint64_t kMaxStripeWeightSum = uint64_t{1} << 48;

//! Throws std::invalid_argument unless `weights` holds 1 to kMaxStripeSegments positive weights whose sum is at most
//! kMaxStripeWeightSum.
inline void checkStripeWeights(std::vector<uint64_t> const& weights)
{
    if (weights.empty() || weights.size() > kMaxStripeSegments)
    {
        throw std::invalid_argument("a stripe has 1 to 64 segments");
    }
    uint64_t sum = 0;
    for (uint64_t const weight : weights)
    {
        if (weight == 0 || weight > kMaxStripeWeightSum - sum)
        {
            throw std::invalid_argument("stripe weights must be positive and sum to at most 2^48");
        }
        sum += weight;
    }
}

//! The segment index of each of `numSlots` slots, by smooth weighted round-robin over `weights`: slot k goes to the
//! segment furthest behind its share (k + 1) * w_i / W of the first k + 1 slots, the lowest index on a tie. So the
//! slots interleave, and no segment ever holds a whole slot more than its share of any prefix of the slots: a level
//! filled from its low slots is spread from the start, and segment i holds at most ceil(numSlots * w_i / W) slots.
//!
//! Throws std::invalid_argument for weights checkStripeWeights refuses.
inline std::vector<uint8_t> stripePlacement(uint64_t numSlots, std::vector<uint64_t> const& weights)
{
    checkStripeWeights(weights);
    int64_t total = 0;
    for (uint64_t const weight : weights)
    {
        total += static_cast<int64_t>(weight);
    }
    // credit[i] = W * (share of segment i so far - its slots so far), in (-W, n * W).
    std::vector<int64_t> credit(weights.size(), 0);
    std::vector<uint8_t> placement(static_cast<size_t>(numSlots));
    for (uint64_t slot = 0; slot < numSlots; ++slot)
    {
        size_t best = 0;
        for (size_t i = 0; i < weights.size(); ++i)
        {
            credit[i] += static_cast<int64_t>(weights[i]);
            if (credit[i] > credit[best])
            {
                best = i;
            }
        }
        credit[best] -= total;
        placement[static_cast<size_t>(slot)] = static_cast<uint8_t>(best);
    }
    return placement;
}

} // namespace tensorrt_llm::mooncake_store_worker
