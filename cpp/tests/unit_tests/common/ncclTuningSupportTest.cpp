/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include "tensorrt_llm/common/ncclUtils.h"

#include <gtest/gtest.h>

namespace nccl_util = tensorrt_llm::common::nccl_util;

TEST(NcclTuningSupportTest, EligibilityRequiresMeasuredPlatformAndOrderedLaunches)
{
    constexpr auto supported = nccl_util::isTunedReduceScatterCommEligible;
    EXPECT_TRUE(supported(103, NCCL_VERSION(2, 31, 0), 8, true, true));
    EXPECT_TRUE(supported(103, NCCL_VERSION(2, 32, 6), 8, true, true));
    EXPECT_FALSE(supported(100, NCCL_VERSION(2, 32, 6), 8, true, true));
    EXPECT_FALSE(supported(103, NCCL_VERSION(2, 30, 99), 8, true, true));
    EXPECT_FALSE(supported(103, NCCL_VERSION(2, 32, 7), 8, true, true));
    EXPECT_FALSE(supported(103, NCCL_VERSION(2, 32, 6), 4, true, true));
    EXPECT_FALSE(supported(103, NCCL_VERSION(2, 32, 6), 16, true, true));
    EXPECT_FALSE(supported(103, NCCL_VERSION(2, 32, 6), 8, false, true));
    EXPECT_FALSE(supported(103, NCCL_VERSION(2, 32, 6), 8, true, false));
}

TEST(NcclTuningSupportTest, MessageTypeAndInclusiveOutputByteBounds)
{
    constexpr size_t kMinBytes = 2 * 1024 * 1024;
    constexpr size_t kMaxBytes = 16 * 1024 * 1024;
    EXPECT_FALSE(nccl_util::isTunedReduceScatterMessage(ncclBfloat16, kMinBytes - 2));
    EXPECT_TRUE(nccl_util::isTunedReduceScatterMessage(ncclBfloat16, kMinBytes));
    EXPECT_TRUE(nccl_util::isTunedReduceScatterMessage(ncclBfloat16, kMaxBytes));
    EXPECT_FALSE(nccl_util::isTunedReduceScatterMessage(ncclBfloat16, kMaxBytes + 2));
    EXPECT_FALSE(nccl_util::isTunedReduceScatterMessage(ncclFloat16, kMinBytes));
    EXPECT_FALSE(nccl_util::isTunedReduceScatterMessage(ncclFloat32, kMinBytes));
}
