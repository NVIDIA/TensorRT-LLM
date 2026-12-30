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
#include <stdexcept>
#include <string>

#if ENABLE_MULTI_DEVICE
#include <nccl.h>
#endif

#ifndef _WIN32
#include <unistd.h>

namespace
{
enum class ConfigLocation
{
    kExplicit,
    kHome,
    kEmptyExplicit,
    kNoHome,
};

bool usesHomeEnvironment()
{
#if ENABLE_MULTI_DEVICE
    int version = 0;
    if (ncclGetVersion(&version) != ncclSuccess)
    {
        throw std::runtime_error("Cannot resolve NCCL runtime version");
    }
    return version >= NCCL_VERSION(2, 30, 0);
#else
    return true;
#endif
}

tensorrt_llm::common::NcclGraphPolicy defaultPolicy()
{
    using namespace tensorrt_llm::common;
    auto const value = std::string(kDefaultNcclGraphPolicy);
    return value == "nccl_graph_mixing" ? NcclGraphPolicy::kNcclGraphMixing
        : value == "sync"               ? NcclGraphPolicy::kSync
                                        : NcclGraphPolicy::kSplit;
}

bool policySupported(char const* policy)
{
    using namespace tensorrt_llm::common;
    return std::string(policy) == "none" || std::string(policy) == "nccl_graph_mixing"
        || (std::string(policy) == "sync" && kNcclGraphSyncSupported)
        || (std::string(policy) == "split" && kNcclGraphSplitSupported);
}

int checkPolicy(char const* contents, char const* policy, char const* overrideValue, bool accepted,
    ConfigLocation location = ConfigLocation::kExplicit, char const* homeContents = nullptr)
{
    char directory[] = "/tmp/trtllm-nccl-policy-XXXXXX";
    if (mkdtemp(directory) == nullptr)
    {
        return 2;
    }
    auto const explicitPath = std::string(directory) + "/override.conf";
    auto const homePath = std::string(directory) + "/.nccl.conf";
    {
        std::ofstream config{location == ConfigLocation::kExplicit ? explicitPath : homePath, std::ios::binary};
        config << contents;
    }
    if (homeContents)
    {
        std::ofstream config{homePath, std::ios::binary};
        config << homeContents;
    }
    setenv("HOME", directory, 1);
    if (location == ConfigLocation::kExplicit)
    {
        setenv("NCCL_CONF_FILE", explicitPath.c_str(), 1);
    }
    else if (location == ConfigLocation::kEmptyExplicit)
    {
        setenv("NCCL_CONF_FILE", "", 1);
    }
    else
    {
        unsetenv("NCCL_CONF_FILE");
    }
    if (location == ConfigLocation::kNoHome)
    {
        unsetenv("HOME");
    }
    setenv("TRTLLM_NCCL_GRAPH_POLICY", policy, 1);
    unsetenv("NCCL_GRAPH_MIXING_SUPPORT");
    unsetenv("NCCL_COMM_SPLIT_SHARE_RESOURCES");
    accepted = accepted && policySupported(policy);
    bool resolved = false;
    bool rejected = false;
    if (overrideValue)
    {
        setenv(std::string(policy) == "split" ? "NCCL_COMM_SPLIT_SHARE_RESOURCES" : "NCCL_GRAPH_MIXING_SUPPORT",
            overrideValue, 1);
    }
    try
    {
        auto const selected = tensorrt_llm::common::getEnvNcclGraphPolicy();
        auto const expected = std::string(policy) == "none" ? tensorrt_llm::common::NcclGraphPolicy::kNone
            : std::string(policy) == "nccl_graph_mixing"    ? tensorrt_llm::common::NcclGraphPolicy::kNcclGraphMixing
            : std::string(policy) == "split"                ? tensorrt_llm::common::NcclGraphPolicy::kSplit
                                                            : tensorrt_llm::common::NcclGraphPolicy::kSync;
        resolved = selected == expected;
    }
    catch (tensorrt_llm::common::TllmException const&)
    {
        rejected = true;
    }
    unlink(explicitPath.c_str());
    unlink(homePath.c_str());
    rmdir(directory);
    return (accepted ? resolved && !rejected : rejected) ? 0 : 1;
}

void setStartupPolicyEnvironment(char const* policy)
{
    setenv("NCCL_CONF_FILE", "/dev/null", 1);
    unsetenv("NCCL_GRAPH_MIXING_SUPPORT");
    unsetenv("NCCL_COMM_SPLIT_SHARE_RESOURCES");
    if (policy)
    {
        setenv("TRTLLM_NCCL_GRAPH_POLICY", policy, 1);
    }
    else
    {
        unsetenv("TRTLLM_NCCL_GRAPH_POLICY");
    }
}

bool checkStartupPolicy(char const* policy, tensorrt_llm::common::NcclGraphPolicy expected, bool checkCache = false)
{
    setStartupPolicyEnvironment(policy);
    if (policy && !policySupported(policy))
    {
        try
        {
            tensorrt_llm::common::getEnvNcclGraphPolicy();
        }
        catch (tensorrt_llm::common::TllmException const& error)
        {
            return std::string(error.what()).find("not supported by this build") != std::string::npos;
        }
        return false;
    }
    if (tensorrt_llm::common::getEnvNcclGraphPolicy() != expected)
    {
        return false;
    }
    if (checkCache)
    {
        setenv("TRTLLM_NCCL_GRAPH_POLICY", "invalid-after-startup", 1);
        setenv("NCCL_GRAPH_MIXING_SUPPORT", "0", 1);
        setenv("NCCL_COMM_SPLIT_SHARE_RESOURCES", "1", 1);
        if (tensorrt_llm::common::getEnvNcclGraphPolicy() != expected)
        {
            return false;
        }
        setStartupPolicyEnvironment(nullptr);
        return tensorrt_llm::common::getEnvNcclGraphPolicy() == expected;
    }
    return true;
}

bool rejectsStartupPolicy(char const* policy)
{
    setStartupPolicyEnvironment(policy);
    try
    {
        tensorrt_llm::common::getEnvNcclGraphPolicy();
    }
    catch (tensorrt_llm::common::TllmException const& error)
    {
        auto const message = std::string(error.what());
        return message.find("TRTLLM_NCCL_GRAPH_POLICY") != std::string::npos
            && message.find("must be") != std::string::npos && message.find(policy) != std::string::npos;
    }
    return false;
}

} // namespace

TEST(NcclGraphPolicyDeathTest, RejectsDisabledMixingFromConfigInColdProcess)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=0\n", "nccl_graph_mixing", nullptr, false)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, AcceptsCompatibleConfigInColdProcess)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=1\n", "nccl_graph_mixing", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy("# No graph override\n", "nccl_graph_mixing", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(
        std::exit(checkPolicy("# No graph override\n", "sync", nullptr, true)), ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, EnvironmentTakesPrecedenceOverConfig)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=0\n", "nccl_graph_mixing", "1", true)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=1\n", "nccl_graph_mixing", "0", false)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, FirstConfigDefinitionWins)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("# comment\nNCCL_GRAPH_MIXING_SUPPORT=0\nNCCL_GRAPH_MIXING_SUPPORT=1\n",
                    "nccl_graph_mixing", nullptr, false)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy(
                    "NCCL_GRAPH_MIXING_SUPPORT=1\nNCCL_GRAPH_MIXING_SUPPORT=0\n", "nccl_graph_mixing", nullptr, true)),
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

TEST(NcclGraphPolicyDeathTest, AcceptsCrLfConfigInColdProcess)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        std::exit(checkPolicy("# comment\r\nNCCL_GRAPH_MIXING_SUPPORT=1\r\n", "nccl_graph_mixing", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=0\r\n", "nccl_graph_mixing", nullptr, false)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, PreservesSignificantConfigWhitespace)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=1 \r\n", "nccl_graph_mixing", nullptr, false)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=1\r\r\n", "nccl_graph_mixing", nullptr, false)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT =0\r\n", "nccl_graph_mixing", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, ReadsHomeConfigInColdProcess)
{
    if (!usesHomeEnvironment())
    {
        GTEST_SKIP() << "This NCCL runtime uses the passwd home directory";
    }
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy(
                    "NCCL_GRAPH_MIXING_SUPPORT=0\n", "nccl_graph_mixing", nullptr, false, ConfigLocation::kHome)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy(
                    "NCCL_GRAPH_MIXING_SUPPORT=1\r\n", "nccl_graph_mixing", nullptr, true, ConfigLocation::kHome)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, EmptyConfigPathUsesHome)
{
    if (!usesHomeEnvironment())
    {
        GTEST_SKIP() << "This NCCL runtime uses the passwd home directory";
    }
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=0\n", "nccl_graph_mixing", nullptr, false,
                    ConfigLocation::kEmptyExplicit)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, ExplicitConfigTakesPrecedenceOverHome)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=1\n", "nccl_graph_mixing", nullptr, true,
                    ConfigLocation::kExplicit, "NCCL_GRAPH_MIXING_SUPPORT=0\n")),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, EnvironmentTakesPrecedenceOverHome)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=0\n", "nccl_graph_mixing", "1", true, ConfigLocation::kHome)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(
        std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=1\n", "nccl_graph_mixing", "0", false, ConfigLocation::kHome)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, UnsetHomeHasNoUserConfig)
{
    if (!usesHomeEnvironment())
    {
        GTEST_SKIP() << "This NCCL runtime uses the passwd home directory";
    }
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy(
                    "NCCL_GRAPH_MIXING_SUPPORT=0\n", "nccl_graph_mixing", nullptr, true, ConfigLocation::kNoHome)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, UsesConfiguredDefault)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkStartupPolicy(nullptr, defaultPolicy()) ? 0 : 1), ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, ResolvesExplicitPolicies)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkStartupPolicy("sync", tensorrt_llm::common::NcclGraphPolicy::kSync) ? 0 : 1),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(
        std::exit(
            checkStartupPolicy("nccl_graph_mixing", tensorrt_llm::common::NcclGraphPolicy::kNcclGraphMixing) ? 0 : 1),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkStartupPolicy("split", tensorrt_llm::common::NcclGraphPolicy::kSplit) ? 0 : 1),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, RejectsInvalidPoliciesWithDiagnostic)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(rejectsStartupPolicy("") ? 0 : 1), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(rejectsStartupPolicy("AUTO") ? 0 : 1), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(rejectsStartupPolicy("auto") ? 0 : 1), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(rejectsStartupPolicy("NCCL_GRAPH_MIXING") ? 0 : 1), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(rejectsStartupPolicy("unknown") ? 0 : 1), ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, CachesPolicyAfterStartup)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        std::exit(checkStartupPolicy(nullptr, defaultPolicy(), true) ? 0 : 1), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkStartupPolicy("sync", tensorrt_llm::common::NcclGraphPolicy::kSync, true) ? 0 : 1),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(
        std::exit(checkStartupPolicy("nccl_graph_mixing", tensorrt_llm::common::NcclGraphPolicy::kNcclGraphMixing, true)
                ? 0
                : 1),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkStartupPolicy("split", tensorrt_llm::common::NcclGraphPolicy::kSplit, true) ? 0 : 1),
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
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_COMM_SPLIT_SHARE_RESOURCES=1\n", "nccl_graph_mixing", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_COMM_SPLIT_SHARE_RESOURCES=1\n", "sync", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, SplitAcceptsCrLfConfigInColdProcess)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_COMM_SPLIT_SHARE_RESOURCES=0\r\n", "split", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_COMM_SPLIT_SHARE_RESOURCES=1\r\n", "split", nullptr, false)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, SplitReadsHomeConfigInColdProcess)
{
    if (!usesHomeEnvironment())
    {
        GTEST_SKIP() << "This NCCL runtime uses the passwd home directory";
    }
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        std::exit(checkPolicy("NCCL_COMM_SPLIT_SHARE_RESOURCES=1\n", "split", nullptr, false, ConfigLocation::kHome)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(
        std::exit(checkPolicy("NCCL_COMM_SPLIT_SHARE_RESOURCES=0\r\n", "split", nullptr, true, ConfigLocation::kHome)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, NvlinkDefaultBypassesProtection)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            using namespace tensorrt_llm::common;
            setStartupPolicyEnvironment(nullptr);
            configureNcclGraphDefault(true);
            std::exit(getEnvNcclGraphPolicy() == NcclGraphPolicy::kNone ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, ExplicitPolicyOverridesTopology)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            using namespace tensorrt_llm::common;
            setStartupPolicyEnvironment("nccl_graph_mixing");
            configureNcclGraphDefault(true);
            std::exit(getEnvNcclGraphPolicy() == NcclGraphPolicy::kNcclGraphMixing ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, RejectsTopologyChangeAfterPolicyFreeze)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            using namespace tensorrt_llm::common;
            setStartupPolicyEnvironment(nullptr);
            configureNcclGraphDefault(true);
            getEnvNcclGraphPolicy();
            bool rejected = false;
            try
            {
                configureNcclGraphDefault(false);
            }
            catch (tensorrt_llm::common::TllmException const&)
            {
                rejected = true;
            }
            std::exit(rejected && getEnvNcclGraphPolicy() == NcclGraphPolicy::kNone ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, NoneAcceptsExplicitDisabledMixing)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=0\n", "none", nullptr, true)),
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(checkPolicy("NCCL_GRAPH_MIXING_SUPPORT=1\n", "none", nullptr, false)),
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, TransportOverridesKeepProtection)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            using namespace tensorrt_llm::common;
            setStartupPolicyEnvironment(nullptr);
            unsetenv("NCCL_P2P_LEVEL");
            unsetenv("NCCL_ALGO");
            setenv("NCCL_P2P_DISABLE", "1", 1);
            std::exit(!ncclGraphLocalTransportAllowed(false) ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(
        {
            using namespace tensorrt_llm::common;
            setStartupPolicyEnvironment(nullptr);
            unsetenv("NCCL_P2P_LEVEL");
            unsetenv("NCCL_ALGO");
            setenv("NCCL_P2P_DISABLE", "0", 1);
            setenv("NCCL_P2P_DIRECT_DISABLE", "0", 1);
            setenv("NCCL_COLLNET_ENABLE", "0", 1);
            setenv("NCCL_MNNVL_ENABLE", "0", 1);
            std::exit(ncclGraphLocalTransportAllowed(false) && !ncclGraphLocalTransportAllowed(true) ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
}

TEST(NcclGraphPolicyDeathTest, TransportOverrideReadsConfigFile)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            using namespace tensorrt_llm::common;
            setStartupPolicyEnvironment(nullptr);
            unsetenv("NCCL_P2P_DISABLE");
            unsetenv("NCCL_P2P_LEVEL");
            unsetenv("NCCL_ALGO");
            setenv("NCCL_P2P_DIRECT_DISABLE", "0", 1);
            setenv("NCCL_COLLNET_ENABLE", "0", 1);
            char path[] = "/tmp/trtllm-nccl-transport-XXXXXX";
            int const descriptor = mkstemp(path);
            if (descriptor < 0)
            {
                std::exit(2);
            }
            close(descriptor);
            {
                std::ofstream config(path);
                config << "NCCL_P2P_DISABLE=1\n";
            }
            setenv("NCCL_CONF_FILE", path, 1);
            bool const accepted = ncclGraphLocalTransportAllowed(false);
            unlink(path);
            std::exit(!accepted ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
}

#endif
