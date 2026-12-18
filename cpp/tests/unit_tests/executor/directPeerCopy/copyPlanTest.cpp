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

TEST(DirectPeerCopyPlanTest, KernelPlanSplitsSegmentsIntoUnits)
{
    CopySegments segments;
    segments.srcs = {0x1000, 0x100};
    segments.dsts = {0x8000, 0x200};
    segments.sizes = {2 * kCopyKernelMaxUnitBytes + 48, 8};
    auto const plan = buildKernelPlan(segments);
    ASSERT_EQ(plan.size(), 4U);
    EXPECT_EQ(plan[0].size, kCopyKernelMaxUnitBytes);
    EXPECT_EQ(plan[1].src, 0x1000U + kCopyKernelMaxUnitBytes);
    EXPECT_EQ(plan[2].dst, 0x8000U + 2 * kCopyKernelMaxUnitBytes);
    EXPECT_EQ(plan[2].size, 48U);
    EXPECT_EQ(plan[3].size, 8U);
}

TEST(DirectPeerCopyPlanTest, KernelPlanCopiesTheAlignedPartOfACopyInVectors)
{
    CopySegments segments;
    // Same offset 3 from a 16-byte boundary on both sides; other offsets (1 and 3); same offset 5 over two full units;
    // same offset 3, shorter than the head.
    segments.srcs = {0x1003, 0x2001, 0x3005, 0x4003};
    segments.dsts = {0x8003, 0x9003, 0xA005, 0xB003};
    segments.sizes = {100, 100, 2 * kCopyKernelMaxUnitBytes + 40, 5};
    auto const plan = buildKernelPlan(segments);
    std::vector<CopyUnit> const expected{
        {0x1003, 0x8003, 13},
        {0x1010, 0x8010, 80},
        {0x1060, 0x8060, 7},
        {0x2001, 0x9003, 100},
        {0x3005, 0xA005, 11},
        {0x3010, 0xA010, kCopyKernelMaxUnitBytes},
        {0x3010 + kCopyKernelMaxUnitBytes, 0xA010 + kCopyKernelMaxUnitBytes, kCopyKernelMaxUnitBytes},
        {0x3010 + 2 * kCopyKernelMaxUnitBytes, 0xA010 + 2 * kCopyKernelMaxUnitBytes, 16},
        {0x3020 + 2 * kCopyKernelMaxUnitBytes, 0xA020 + 2 * kCopyKernelMaxUnitBytes, 13},
        {0x4003, 0xB003, 5},
    };
    ASSERT_EQ(plan.size(), expected.size());
    for (std::size_t i = 0; i < plan.size(); ++i)
    {
        EXPECT_EQ(plan[i].src, expected[i].src) << "unit " << i;
        EXPECT_EQ(plan[i].dst, expected[i].dst) << "unit " << i;
        EXPECT_EQ(plan[i].size, expected[i].size) << "unit " << i;
    }
}

TEST(DirectPeerCopyPlanTest, AutoUsesTheCopyEngineWhenMostBytesAreNotInVectors)
{
    std::uint64_t const threshold = 128ULL << 10;
    CopySegments segments;
    // 4 KiB copies, far below the threshold. The first has other offsets on each side, the second the same offset.
    segments.srcs = {0x1001, 0x3005};
    segments.dsts = {0x9003, 0xB005};
    segments.sizes = {4096, 4096};
    // Half of the bytes, plus the head and tail of the second copy, cannot use vectors.
    EXPECT_EQ(chooseCopyPath(DirectPeerCopyMethod::kAUTO, threshold, segments), CopyPath::kCopyEngine);
    EXPECT_EQ(chooseCopyPath(DirectPeerCopyMethod::kSM_KERNEL, threshold, segments), CopyPath::kSmKernel);
    // With the same offset on each side, only the head and the tail cannot use vectors.
    segments.dsts[0] = 0x9001;
    EXPECT_EQ(chooseCopyPath(DirectPeerCopyMethod::kAUTO, threshold, segments), CopyPath::kSmKernel);
}

TEST(DirectPeerCopyPlanTest, KernelCtasFollowUnitsAndBound)
{
    EXPECT_EQ(kernelCtas(1, 8, 8), 1U);
    EXPECT_EQ(kernelCtas(8 * 3, 8, 8), 3U);
    EXPECT_EQ(kernelCtas(16 * 3, 16, 8), 3U);
    EXPECT_EQ(kernelCtas(10000, 8, 8), 8U);
    EXPECT_EQ(kernelCtas(10000, 16, 24), 24U);
}
