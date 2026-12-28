/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "tensorrt_llm/executor/executor.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <optional>
#include <stdexcept>
#include <vector>

using namespace tensorrt_llm::executor;
using ::testing::ElementsAre;

TEST(KvCacheRetentionConfigTest, InitializeTest)
{
    // Invalid EOS
    EXPECT_THROW(KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(0, std::nullopt, 80),

                                            KvCacheRetentionConfig::TokenRangeRetentionConfig(64, 128, 80)},

                     30),
        std::invalid_argument);
    // Range must not have negative length
    EXPECT_THROW(KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(0, 64, 80),

                                            KvCacheRetentionConfig::TokenRangeRetentionConfig(64, 32, 80)},

                     30),
        std::invalid_argument);
    // Ranges can't overlap
    EXPECT_THROW(KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(0, 64, 80),

                                            KvCacheRetentionConfig::TokenRangeRetentionConfig(30, 128, 80)},

                     30),
        std::invalid_argument);
}

std::vector<std::optional<RetentionPriority>> getPriorities(
    std::vector<RetentionPriorityAndDuration> const& perBlockRetentions)
{
    std::vector<std::optional<RetentionPriority>> retentionPriorities;
    for (auto const& blockRetention : perBlockRetentions)
    {
        retentionPriorities.emplace_back(blockRetention.retentionPriority);
    }
    return retentionPriorities;
}

TEST(KvCacheRetentionConfigTest, BlockConfigTest)
{
    auto perBlockConfig = KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(0, 64, 80),

                                                     KvCacheRetentionConfig::TokenRangeRetentionConfig(64, 128, 50)},

        30)
                              .getPerBlockRetentionPriorityDuration(64, 256);
    ASSERT_THAT(getPriorities(perBlockConfig), ElementsAre(80, 50, std::nullopt, std::nullopt));

    perBlockConfig = KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(0, 63, 80),

                                                KvCacheRetentionConfig::TokenRangeRetentionConfig(63, 127, 30)},

        30)
                         .getPerBlockRetentionPriorityDuration(32, 127);
    ASSERT_THAT(getPriorities(perBlockConfig), ElementsAre(80, 80, 30, 30));

    perBlockConfig = KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(0, 1, 80),

                                                KvCacheRetentionConfig::TokenRangeRetentionConfig(1, 2, 5)},

        30)
                         .getPerBlockRetentionPriorityDuration(32, 128);
    ASSERT_THAT(getPriorities(perBlockConfig), ElementsAre(80, std::nullopt, std::nullopt, std::nullopt));

    perBlockConfig = KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(0, 128, 80)}, 30)

                         .getPerBlockRetentionPriorityDuration(256, 192);
    ASSERT_THAT(getPriorities(perBlockConfig), ElementsAre(80));

    perBlockConfig = KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(0, 65, 80),

                                                KvCacheRetentionConfig::TokenRangeRetentionConfig(65, 129, 30)},

        30)
                         .getPerBlockRetentionPriorityDuration(64, 192);
    ASSERT_THAT(getPriorities(perBlockConfig), ElementsAre(80, 80, 30));

    perBlockConfig
        = KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(0, 64, 80),

                                     KvCacheRetentionConfig::TokenRangeRetentionConfig(129, std::nullopt, 50)},

            30)
              .getPerBlockRetentionPriorityDuration(64, 256);
    ASSERT_THAT(getPriorities(perBlockConfig), ElementsAre(80, std::nullopt, std::nullopt, 50));

    perBlockConfig = KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(0, 64, 80),

                                                KvCacheRetentionConfig::TokenRangeRetentionConfig(66, 67, 50)},

        30)
                         .getPerBlockRetentionPriorityDuration(64, 256);
    ASSERT_THAT(getPriorities(perBlockConfig), ElementsAre(80, std::nullopt, std::nullopt, std::nullopt));

    perBlockConfig = KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(127, 193, 80)}, 30)

                         .getPerBlockRetentionPriorityDuration(64, 256);
    ASSERT_THAT(getPriorities(perBlockConfig), ElementsAre(std::nullopt, std::nullopt, 80, 80));

    perBlockConfig = KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(127, 193, 80)}, 30)

                         .getPerBlockRetentionPriorityDuration(64, 256);
    ASSERT_THAT(getPriorities(perBlockConfig), ElementsAre(std::nullopt, std::nullopt, 80, 80));

    perBlockConfig = KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(127, 193, 80)}, 30)

                         .getPerBlockRetentionPriorityDuration(64, 32);
    ASSERT_THAT(getPriorities(perBlockConfig), ElementsAre(std::nullopt));

    perBlockConfig
        = KvCacheRetentionConfig({KvCacheRetentionConfig::TokenRangeRetentionConfig(1, std::nullopt, 80)}, 30)

              .getPerBlockRetentionPriorityDuration(64, 128);
    ASSERT_THAT(getPriorities(perBlockConfig), ElementsAre(std::nullopt, 80));
}
