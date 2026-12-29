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
namespace minimaxM31Sm103Dep
{

//! The widest expert row and the largest top-k the route staging kernel takes.
constexpr int kRouteStageMaxExperts = 128;
constexpr int kRouteStageMaxTopK = 32;

//! Routes rows [0, live) of `scores` (FP32 [>= numTokens, numExperts], contiguous) into the staging rows `idxOut` /
//! `valOut` (int64 / FP32, row strides `indicesRowStride` / `valuesRowStride`, `numRows` rows) and writes the padding
//! contract (-1 / 0) into rows [live, numRows). `live` is numTokens, or the forward's live-row count of numTokens when
//! `liveWord` (int32 [1], read on the device) is not null. With `slotOfExpert` (int32 [numExperts]) each id written
//! is the selected expert's slot; padding rows keep -1. One CTA per staging row, launched as a programmatic
//! dependent when `enablePdl`.
cudaError_t invokeRouteStage(float const* scores, float const* bias, int64_t* idxOut, float* valOut, int64_t numTokens,
    int64_t numRows, int64_t topk, int64_t numExperts, double routedScalingFactor, int64_t valuesRowStride,
    int64_t indicesRowStride, int32_t const* liveWord, int32_t const* slotOfExpert, bool enablePdl,
    cudaStream_t stream);

} // namespace minimaxM31Sm103Dep
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
