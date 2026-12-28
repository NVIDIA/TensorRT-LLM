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

#pragma once

#include "tensorrt_llm/batch_manager/common.h"
#include "tensorrt_llm/batch_manager/llmRequest.h"
#include "tensorrt_llm/executor/executor.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <vector>

namespace tensorrt_llm::batch_manager::test
{

// Insert in descending priority order, preserving arrival order for ties.
inline void insertRequestInOrder(RequestList& reqList, std::shared_ptr<LlmRequest> const& req)
{
    auto const it = std::upper_bound(std::begin(reqList), std::end(reqList), req,
        [](std::shared_ptr<LlmRequest> const& a, std::shared_ptr<LlmRequest> const& b)
        { return a->priority() > b->priority(); });
    reqList.insert(it, req);
}

inline std::shared_ptr<LlmRequest> createRequest(std::shared_ptr<std::vector<int32_t>> inputTokens,
    int32_t maxNewTokens, std::optional<uint64_t> optionalReqId, std::optional<uint64_t> loraTaskId = std::nullopt,
    tensorrt_llm::executor::PriorityType priority = tensorrt_llm::executor::Request::kDefaultPriority,
    LlmRequestState state = LlmRequestState::kCONTEXT_INIT)
{
    tensorrt_llm::executor::SamplingConfig samplingConfig;
    uint64_t reqId = optionalReqId.value_or((rand() % INT64_MAX) + 1);
    auto req = std::make_shared<LlmRequest>(reqId, maxNewTokens, inputTokens, samplingConfig, false);
    req->setPriority(priority);
    req->setState(state);

    if (loraTaskId.has_value())
    {
        req->setLoraTaskId(loraTaskId.value());
    }
    return req;
}

inline std::shared_ptr<LlmRequest> createRequest(int32_t promptLen, int32_t maxNewTokens,
    std::optional<uint64_t> optionalReqId, std::optional<uint64_t> loraTaskId = std::nullopt,
    tensorrt_llm::executor::PriorityType priority = tensorrt_llm::executor::Request::kDefaultPriority,
    LlmRequestState state = LlmRequestState::kCONTEXT_INIT)
{
    auto inputTokens = std::make_shared<std::vector<int32_t>>(promptLen, 1);
    return createRequest(inputTokens, maxNewTokens, optionalReqId, loraTaskId, priority, state);
}

} // namespace tensorrt_llm::batch_manager::test
