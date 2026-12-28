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

#include "schedulerRequestTestUtils.h"
#include "tensorrt_llm/batch_manager/capacityScheduler.h"
#include "tensorrt_llm/batch_manager/disaggTransferAdmissionController.h"

#include <gtest/gtest.h>

using namespace tensorrt_llm::batch_manager;
using tensorrt_llm::batch_manager::test::createRequest;
using tensorrt_llm::batch_manager::test::insertRequestInOrder;

TEST(CapacitySchedulerTest, DisaggTransferAdmissionDisabledPreservesCandidates)
{
    auto req0 = createRequest(10, 40, 0, std::nullopt, tensorrt_llm::executor::Request::kDefaultPriority,
        LlmRequestState::kDISAGG_GENERATION_INIT);
    auto req1 = createRequest(20, 40, 1, std::nullopt, tensorrt_llm::executor::Request::kDefaultPriority,
        LlmRequestState::kDISAGG_GENERATION_INIT);

    DisaggTransferAdmissionController controller(std::nullopt, 10);
    auto result = controller.select(RequestList{}, RequestVector{req0, req1});

    EXPECT_FALSE(controller.enabled());
    ASSERT_EQ(result.admittedRequests.size(), 2u);
    EXPECT_EQ(result.admittedRequests.at(0)->mRequestId, req0->mRequestId);
    EXPECT_EQ(result.admittedRequests.at(1)->mRequestId, req1->mRequestId);
    EXPECT_EQ(result.deferredRequestCount, 0u);
    EXPECT_FALSE(result.limitedByBudget);
    EXPECT_FALSE(result.isBlockedByActiveTransfers());
}

TEST(CapacitySchedulerTest, DisaggTransferAdmissionUsesFcfsEstimatedBlockBudget)
{
    auto activeTransferReq = createRequest(10, 40, 0, std::nullopt, tensorrt_llm::executor::Request::kDefaultPriority,
        LlmRequestState::kDISAGG_GENERATION_TRANS_IN_PROGRESS);
    auto req1 = createRequest(10, 40, 1, std::nullopt, tensorrt_llm::executor::Request::kDefaultPriority,
        LlmRequestState::kDISAGG_GENERATION_INIT);
    auto req2 = createRequest(20, 40, 2, std::nullopt, tensorrt_llm::executor::Request::kDefaultPriority,
        LlmRequestState::kDISAGG_GENERATION_INIT);
    auto req3 = createRequest(10, 40, 3, std::nullopt, tensorrt_llm::executor::Request::kDefaultPriority,
        LlmRequestState::kDISAGG_GENERATION_INIT);

    DisaggTransferAdmissionController controller(/*maxTokensInBuffer=*/30, /*tokensPerBlock=*/10);
    auto result = controller.select(RequestList{activeTransferReq}, RequestVector{req1, req2, req3});

    ASSERT_EQ(result.admittedRequests.size(), 1u);
    EXPECT_EQ(result.admittedRequests.front()->mRequestId, req1->mRequestId);
    EXPECT_EQ(result.activeTransferBlocks, 1u);
    EXPECT_EQ(result.admittedTransferBlocks, 1u);
    EXPECT_EQ(result.deferredRequestCount, 2u);
    EXPECT_TRUE(result.limitedByBudget);
    EXPECT_FALSE(result.isBlockedByActiveTransfers());
}

TEST(CapacitySchedulerTest, DisaggTransferAdmissionReportsActiveTransferBudgetBlock)
{
    auto activeTransferReq = createRequest(20, 40, 0, std::nullopt, tensorrt_llm::executor::Request::kDefaultPriority,
        LlmRequestState::kDISAGG_GENERATION_TRANS_IN_PROGRESS);
    auto pendingReq = createRequest(10, 40, 1, std::nullopt, tensorrt_llm::executor::Request::kDefaultPriority,
        LlmRequestState::kDISAGG_GENERATION_INIT);

    DisaggTransferAdmissionController controller(/*maxTokensInBuffer=*/20, /*tokensPerBlock=*/10);
    auto result = controller.select(RequestList{activeTransferReq}, RequestVector{pendingReq});

    EXPECT_TRUE(result.admittedRequests.empty());
    EXPECT_EQ(result.activeTransferBlocks, 2u);
    EXPECT_EQ(result.admittedTransferBlocks, 0u);
    EXPECT_EQ(result.deferredRequestCount, 1u);
    EXPECT_TRUE(result.limitedByBudget);
    EXPECT_TRUE(result.isBlockedByActiveTransfers());
}

TEST(CapacitySchedulerTest, DisaggTransferAdmissionAdmitsOversizedHeadWhenIdle)
{
    auto oversizedReq = createRequest(30, 40, 0, std::nullopt, tensorrt_llm::executor::Request::kDefaultPriority,
        LlmRequestState::kDISAGG_GENERATION_INIT);
    auto laterReq = createRequest(10, 40, 1, std::nullopt, tensorrt_llm::executor::Request::kDefaultPriority,
        LlmRequestState::kDISAGG_GENERATION_INIT);

    DisaggTransferAdmissionController controller(/*maxTokensInBuffer=*/10, /*tokensPerBlock=*/10);
    auto result = controller.select(RequestList{}, RequestVector{oversizedReq, laterReq});

    ASSERT_EQ(result.admittedRequests.size(), 1u);
    EXPECT_EQ(result.admittedRequests.front()->mRequestId, oversizedReq->mRequestId);
    EXPECT_EQ(result.activeTransferBlocks, 0u);
    EXPECT_EQ(result.admittedTransferBlocks, 3u);
    EXPECT_EQ(result.deferredRequestCount, 1u);
    EXPECT_TRUE(result.limitedByBudget);
    EXPECT_FALSE(result.isBlockedByActiveTransfers());
}

TEST(CapacitySchedulerTest, RequestsSortedByPriorities)
{
    RequestList activeRequests;
    insertRequestInOrder(activeRequests, createRequest(10, 20, 0, std::nullopt));
    insertRequestInOrder(activeRequests, createRequest(10, 20, 1, std::nullopt));
    insertRequestInOrder(activeRequests, createRequest(10, 20, 2, std::nullopt, 0.6));
    insertRequestInOrder(activeRequests, createRequest(10, 20, 3, std::nullopt, 0.6));
    insertRequestInOrder(activeRequests, createRequest(10, 20, 4, std::nullopt, 0.6));
    insertRequestInOrder(activeRequests, createRequest(10, 20, 5, std::nullopt, 1.0));
    insertRequestInOrder(activeRequests, createRequest(10, 20, 6, std::nullopt, 0.3));
    insertRequestInOrder(activeRequests, createRequest(10, 20, 7, std::nullopt, 0.3));
    insertRequestInOrder(activeRequests, createRequest(10, 20, 8, std::nullopt, 0.3));
    insertRequestInOrder(activeRequests, createRequest(10, 20, 9, std::nullopt, 0.6));
    insertRequestInOrder(activeRequests, createRequest(10, 20, 10, std::nullopt, 1.0));
    insertRequestInOrder(activeRequests, createRequest(10, 20, 11, std::nullopt));

    std::vector<RequestIdType> expectedOrder = {5, 10, 2, 3, 4, 9, 0, 1, 11, 6, 7, 8};

    int i = 0;
    for (auto const& a : activeRequests)
    {
        EXPECT_EQ(a->mRequestId, expectedOrder[i++]);
    }
}
