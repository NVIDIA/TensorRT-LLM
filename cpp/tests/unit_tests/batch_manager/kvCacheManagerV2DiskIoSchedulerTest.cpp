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

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/diskIoScheduler.h"

#include <gtest/gtest.h>

#include <chrono>
#include <deque>
#include <limits>
#include <string>

namespace
{
using namespace std::chrono_literals;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::detail::DiskIoScheduler;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::detail::parseDiskWriterLimit;

TEST(DiskIoSchedulerTest, ParsesAndNormalizesWriterLimit)
{
    EXPECT_EQ(parseDiskWriterLimit(nullptr, 4), 0U);
    for (auto const* value : {"", "0", "00", "4", "5"})
    {
        EXPECT_EQ(parseDiskWriterLimit(value, 4), 0U) << value;
    }
    EXPECT_EQ(parseDiskWriterLimit("03", 4), 3U);
    EXPECT_EQ(parseDiskWriterLimit("1", 1), 0U);
    auto const maximum = std::to_string(std::numeric_limits<size_t>::max());
    EXPECT_EQ(parseDiskWriterLimit(maximum.c_str(), 4), 0U);
    EXPECT_FALSE(parseDiskWriterLimit((maximum + "0").c_str(), 4));
    for (auto const* value : {"-1", "+1", " 1", "1 ", "1x", "0x1"})
    {
        EXPECT_FALSE(parseDiskWriterLimit(value, 4)) << value;
    }
}

struct Piece
{
    std::chrono::steady_clock::time_point queued;
};

TEST(DiskIoSchedulerTest, FullWriterLimitLetsReadsPassAndPreservesAging)
{
    DiskIoScheduler scheduler{1};
    auto const now = std::chrono::steady_clock::now();
    std::deque<Piece> reads(3, Piece{now});
    std::deque<Piece> writes{{now - 10ms}};
    std::deque<Piece> background{{now - 100ms}};
    auto const next = [&] { return scheduler.nextQueue(reads, writes, background, now, 0ms); };

    ASSERT_EQ(next(), &writes);
    writes.pop_front();
    ASSERT_EQ(next(), &reads);
    reads.pop_front();
    EXPECT_FALSE(scheduler.complete(true));
    // The overdue background write must still wait after the normal read turn.
    ASSERT_EQ(next(), &reads);
    reads.pop_front();
    EXPECT_FALSE(scheduler.complete(true));

    // A read during saturation counts as the turn between two aged writes.
    EXPECT_TRUE(scheduler.complete(false));
    ASSERT_EQ(next(), &background);
    background.pop_front();
    writes.push_back({now - 10ms});
    background.push_back({now - 100ms});
    ASSERT_EQ(next(), &reads);
    reads.pop_front();
    EXPECT_EQ(next(), nullptr);
    EXPECT_FALSE(scheduler.canStartWrite());
    EXPECT_TRUE(scheduler.complete(false));
    ASSERT_EQ(next(), &writes);
    EXPECT_TRUE(scheduler.complete(false));
}

TEST(DiskIoSchedulerTest, UnlimitedWritersStillRespectBackgroundDelayAndPromotion)
{
    DiskIoScheduler scheduler;
    auto const now = std::chrono::steady_clock::now();
    std::deque<Piece> reads;
    std::deque<Piece> writes{{now}};
    std::deque<Piece> background{{now - 100ms}};
    auto const next = [&] { return scheduler.nextQueue(reads, writes, background, now, 1s); };

    ASSERT_EQ(next(), &writes);
    writes.pop_front();
    EXPECT_EQ(next(), nullptr);
    writes.swap(background);
    ASSERT_EQ(next(), &writes);
    EXPECT_FALSE(scheduler.complete(false));
    EXPECT_FALSE(scheduler.complete(false));
}
} // namespace
