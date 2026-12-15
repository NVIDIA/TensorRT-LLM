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

#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/common/tllmException.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <string>

#ifndef _WIN32
#include <unistd.h>

namespace
{
int checkPolicy(char const* contents, char const* policy, char const* overrideValue, bool accepted)
{
    char path[] = "/tmp/trtllm-nccl-policy-XXXXXX";
    int const descriptor = mkstemp(path);
    if (descriptor < 0)
    {
        return 2;
    }
    close(descriptor);
    {
        std::ofstream config{path};
        config << contents;
    }
    setenv("NCCL_CONF_FILE", path, 1);
    setenv("TRTLLM_NCCL_GRAPH_POLICY", policy, 1);
    unsetenv("NCCL_GRAPH_MIXING_SUPPORT");
    unsetenv("NCCL_COMM_SPLIT_SHARE_RESOURCES");
    if (overrideValue)
    {
        setenv(std::string(policy) == "split" ? "NCCL_COMM_SPLIT_SHARE_RESOURCES" : "NCCL_GRAPH_MIXING_SUPPORT",
            overrideValue, 1);
    }
    bool resolved = false;
    bool rejected = false;
    try
    {
        auto const selected = tensorrt_llm::common::getEnvNcclGraphPolicy();
        auto const expected = std::string(policy) == "auto" ? tensorrt_llm::common::NcclGraphPolicy::kAuto
            : std::string(policy) == "split"                ? tensorrt_llm::common::NcclGraphPolicy::kSplit
                                                            : tensorrt_llm::common::NcclGraphPolicy::kSync;
        resolved = selected == expected;
    }
    catch (tensorrt_llm::common::TllmException const&)
    {
        rejected = true;
    }
    unlink(path);
    return (accepted ? resolved && !rejected : rejected) ? 0 : 1;
}
} // namespace

TEST(NcclGraphPolicyDeathTest, RejectsDisabledMixingFromConfigInColdProcess)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=0\n", "auto", nullptr, false)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, AcceptsCompatibleConfigInColdProcess)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=1\n", "auto", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(
        std::exit(checkPolicy("# No graph override\n", "auto", nullptr, true)), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(
        std::exit(checkPolicy("# No graph override\n", "sync", nullptr, true)), ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, EnvironmentTakesPrecedenceOverConfig)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=0\n", "auto", "1", true)), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(
        std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=1\n", "auto", "0", false)), ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, FirstConfigDefinitionWins)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy(
                    "# comment\nNCCL_GRAPH_MIXING_SUPPORT=0\nNCCL_GRAPH_MIXING_SUPPORT=1\n", "auto", nullptr, false)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(
        std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=1\nNCCL_GRAPH_MIXING_SUPPORT=0\n", "auto", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, SyncRejectsMixingOverrideFromConfig)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=1\n", "sync", nullptr, false)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=0\n", "sync", nullptr, false)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, SplitRejectsResourceSharingFromConfig)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_COMM_SPLIT_SHARE_RESOURCES=1\n", "split", nullptr, false)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, SplitAcceptsUnsetOrIndependentResources)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        std::exit(checkPolicy("# No sharing override\n", "split", nullptr, true)), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_COMM_SPLIT_SHARE_RESOURCES=0\n", "split", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, SplitResourceSharingUsesEnvironmentPrecedence)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_COMM_SPLIT_SHARE_RESOURCES=1\n", "split", "0", true)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_COMM_SPLIT_SHARE_RESOURCES=0\n", "split", "1", false)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, SharedPoliciesAllowParentResourceSharing)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_COMM_SPLIT_SHARE_RESOURCES=1\n", "auto", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_COMM_SPLIT_SHARE_RESOURCES=1\n", "sync", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
}
#endif
