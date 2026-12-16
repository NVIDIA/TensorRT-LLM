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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyKernel.h"

#include <gtest/gtest.h>

using namespace tensorrt_llm::executor::kv_cache;
using namespace tensorrt_llm::executor::kv_cache::direct;

namespace
{

CopySegments segmentsOf(std::vector<std::size_t> const& sizes)
{
    CopySegments segments;
    for (auto size : sizes)
    {
        segments.srcs.push_back(0);
        segments.dsts.push_back(0);
        segments.sizes.push_back(size);
    }
    return segments;
}

} // namespace

TEST(DirectPeerCopyPlanTest, MergesOnlyWhenBothSidesAreContiguousInOneRegionOnEachSide)
{
    int const regions[2]{};
    int const mappings[2]{};
    std::vector<CopyPiece> const pieces{
        {0x1000, 0x9000, 0x100, &regions[0], &mappings[0]}, // Contiguous with the next piece: merged.
        {0x1100, 0x9100, 0x100, &regions[0], &mappings[0]},
        {0x1200, 0x9300, 0x100, &regions[0], &mappings[0]}, // Destination gap.
        {0x1300, 0x9400, 0x100, &regions[1], &mappings[0]}, // Other source region.
        {0x1400, 0x9500, 0x100, &regions[1], &mappings[1]}, // Other destination region.
        {0x1500, 0x9600, 0, &regions[1], &mappings[1]},     // Empty: dropped.
    };
    auto const segments = coalesce(pieces);
    ASSERT_EQ(segments.sizes.size(), 4U);
    EXPECT_EQ(segments.sizes[0], 0x200U);
    EXPECT_EQ(segments.srcs[1], 0x1200U);
    EXPECT_EQ(segments.srcs[2], 0x1300U);
    EXPECT_EQ(segments.dsts[3], 0x9500U);
}

TEST(DirectPeerCopyPlanTest, MergedSegmentsStopAtSixteenMiB)
{
    std::uint64_t const piece = 6ULL << 20;
    std::vector<CopyPiece> pieces;
    for (std::uint64_t i = 0; i < 3; ++i)
    {
        pieces.push_back({i * piece, 0x100000000ULL + i * piece, piece, nullptr, nullptr});
    }
    auto const segments = coalesce(pieces);
    ASSERT_EQ(segments.sizes.size(), 2U);
    EXPECT_EQ(segments.sizes[0], 12ULL << 20);
    EXPECT_EQ(segments.sizes[1], 6ULL << 20);
}

TEST(DirectPeerCopyPlanTest, AutoChoosesByAverageCoalescedSegment)
{
    std::uint64_t const threshold = 128ULL << 10;
    auto const small = segmentsOf({threshold - 16, threshold - 16});
    auto const large = segmentsOf({threshold, threshold + 16});
    EXPECT_EQ(chooseCopyPath(DirectPeerCopyMethod::kAUTO, threshold, small), CopyPath::kSmKernel);
    EXPECT_EQ(chooseCopyPath(DirectPeerCopyMethod::kAUTO, threshold, large), CopyPath::kCopyEngine);
    EXPECT_EQ(chooseCopyPath(DirectPeerCopyMethod::kCOPY_ENGINE, threshold, small), CopyPath::kCopyEngine);
    EXPECT_EQ(chooseCopyPath(DirectPeerCopyMethod::kSM_KERNEL, threshold, large), CopyPath::kSmKernel);
    // Nothing to copy needs no launch.
    EXPECT_EQ(chooseCopyPath(DirectPeerCopyMethod::kSM_KERNEL, threshold, {}), CopyPath::kCopyEngine);
}

TEST(DirectPeerCopyPlanTest, KernelPlansSplitSegmentsIntoUnits)
{
    CopySegments segments;
    segments.srcs = {0x1000, 0x100};
    segments.dsts = {0x8000, 0x200};
    segments.sizes = {2 * kCopyKernelMaxUnitBytes + 48, 8};
    auto const plans = buildKernelPlans(segments);
    ASSERT_EQ(plans.size(), 1U);
    auto const& plan = plans[0];
    ASSERT_EQ(plan.units, 4U);
    EXPECT_EQ(plan.sizes[0], kCopyKernelMaxUnitBytes);
    EXPECT_EQ(plan.srcs[1], 0x1000U + kCopyKernelMaxUnitBytes);
    EXPECT_EQ(plan.dsts[2], 0x8000U + 2 * kCopyKernelMaxUnitBytes);
    EXPECT_EQ(plan.sizes[2], 48U);
    EXPECT_EQ(plan.sizes[3], 8U);

    // A plan holds at most kKernelPlanUnits units; the next launch takes the rest.
    auto const many = buildKernelPlans(segmentsOf({std::size_t{kKernelPlanUnits + 1} * kCopyKernelMaxUnitBytes}));
    ASSERT_EQ(many.size(), 2U);
    EXPECT_EQ(many[0].units, kKernelPlanUnits);
    EXPECT_EQ(many[1].units, 1U);
}

TEST(DirectPeerCopyPlanTest, KernelCtasFollowUnitsAndBound)
{
    EXPECT_EQ(kernelCtas(1, 0), 1U);
    EXPECT_EQ(kernelCtas(kCopyKernelUnitsPerCta * 3, 0), 3U);
    EXPECT_EQ(kernelCtas(10000, 0), kDefaultSmKernelMaxCtas);
    EXPECT_EQ(kernelCtas(10000, 24), 24U);
}
