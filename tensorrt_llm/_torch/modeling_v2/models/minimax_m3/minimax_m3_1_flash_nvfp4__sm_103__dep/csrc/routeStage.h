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

#pragma once

#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdint>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! The most experts and the largest top-k the route staging kernel takes.
constexpr int kRouteStageMaxExperts = 128;
constexpr int kRouteStageMaxTopK = 32;

//! MiniMax-M3 routing (sigmoid, plus the correction bias for the choice, top-k, renormalized by the chosen sigmoid
//! scores, times routedScalingFactor) of numTokens FP32 logit rows [numTokens, numExperts], written straight into a
//! MegaMoE launch bucket's staging: expert ids (int64 or int32, by idsAreInt64) and FP32 weights of rows
//! [0, live) of numRows rows, with ids -1 and weights 0 in rows [live, numRows). live is numTokens, or
//! megaMoeLiveRows(*liveRowWord, numTokens) when liveRowWord is not null. routedIds, when not null, gets every
//! token's chosen ids as int32 [numTokens, topk] (the rows the routing returns, padding requests' rows included).
//! The ids and weights of a routed row have the bits trtllm::noaux_tc_op writes for one expert group.
cudaError_t invokeRouteStage(float const* scores, float const* bias, void* stagedIds, bool idsAreInt64,
    float* stagedWeights, int64_t idsRowStride, int64_t weightsRowStride, int32_t* routedIds,
    int32_t const* liveRowWord, int64_t numTokens, int64_t numRows, int64_t numExperts, int64_t topk,
    double routedScalingFactor, bool enablePdl, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
