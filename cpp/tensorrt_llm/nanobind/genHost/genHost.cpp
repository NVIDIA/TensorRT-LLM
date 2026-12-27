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

#include "tensorrt_llm/nanobind/genHost/genHost.h"

#include "tensorrt_llm/batch_manager/llmRequest.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

namespace nb = nanobind;
namespace tb = tensorrt_llm::batch_manager;

namespace tensorrt_llm::nanobind::gen_host
{
namespace
{

//! Admit leading generation requests in scheduler order. The caller guarantees beam width 1.
//! Keep the token charge in sync with KVCacheV2Scheduler._try_schedule_generation.
//! Return the admitted count, their token charge, and the token count of the
//! first attempted allocation that failed. Python owns allocation and all
//! subsequent retries. The GIL protects request attributes and the callback.
std::tuple<size_t, int64_t, std::optional<int64_t>> scheduleGenerationPrefix(nb::list const& requests,
    int64_t maxRequests, std::optional<int64_t> maxTokens, nb::callable const& allocate, size_t startIndex)
{
    constexpr auto kGeneration = tb::LlmRequestState::kGENERATION_IN_PROGRESS;
    auto const count = requests.size();
    size_t admitted = 0;
    int64_t tokens = 0;
    std::optional<int64_t> failedTokens;
    if (maxRequests <= 0 || startIndex >= count)
    {
        return {admitted, tokens, failedTokens};
    }
    nb::str const draftAttr("py_draft_tokens");
    for (; admitted < count - startIndex && admitted < static_cast<uint64_t>(maxRequests); ++admitted)
    {
        nb::object const item = requests[startIndex + admitted];
        tb::LlmRequest const* request = nullptr;
        if (!nb::try_cast(item, request, /*convert=*/false) || request == nullptr || request->getState() != kGeneration)
        {
            break;
        }
        auto const draft = nb::getattr(item, draftAttr);
        auto const draftLength = draft.is_none() ? 0 : nb::len(draft);
        auto const remaining = maxTokens.value_or(std::numeric_limits<int64_t>::max());
        if (remaining <= tokens || draftLength >= static_cast<uint64_t>(remaining - tokens))
        {
            break;
        }
        auto const charge = 1 + static_cast<int64_t>(draftLength);
        if (!nb::cast<bool>(allocate(item)))
        {
            failedTokens = charge;
            break;
        }
        tokens += charge;
    }
    return {admitted, tokens, failedTokens};
}

} // namespace

void initBindings(nb::module_& m)
{
    m.def("schedule_generation_prefix", &scheduleGenerationPrefix, nb::arg("requests"), nb::arg("max_requests"),
        nb::arg("max_tokens").none(), nb::arg("allocate"), nb::arg("start_index") = 0);
}

} // namespace tensorrt_llm::nanobind::gen_host
