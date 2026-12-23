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

#include "RoutingKernel.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace moe::dev::routing
{
namespace routingMiniMax2SingleCta
{

//! Expert count and top-K the kernel is built for.
static constexpr int32_t kNumExperts = 128;
static constexpr int32_t kTopK = 4;
//! Token range the kernel takes; other token counts keep the routingCustom kernels.
static constexpr int32_t kMinNumTokens = 9;
static constexpr int32_t kMaxNumTokens = 32;

//! Single-CTA MiniMax2 routing for small decode batches on SM100 / SM103.
//!
//! `data` is the routingCustom::Data the runner built for MiniMax2 (SigmoidBias + ScaledSumNormalize, bf16
//! weights). The kernel takes one case: fp32 logits and fp32 bias, kNumExperts experts, top-kTopK, no fused
//! shared expert, nGroup <= 1, all experts local, logits as input (no precomputed expert ids), a power-of-two
//! tile above 1, and kMinNumTokens <= numTokens <= kMaxNumTokens.
//!
//! One CTA runs the routingCustom expert selection (its SigmoidBias + ScaledSumNormalize arithmetic and top-K
//! reduction, operation for operation, one warp per token) and writes the outputs the routingCustom kernels write
//! for these calls: the bf16 top-K weights, the CTA -> expert map, the CTA mn limits, permutedIdxSize,
//! numNonExitingCtas, expandedIdx -> permutedIdx, and permutedIdx -> tokenIdx / permutedIdx -> expandedIdx when
//! given. Rows of one expert follow token order. It launches with the PDL setting in `data.mUsePdl`, as the
//! routingCustom kernels do, and reads the routing bias before its PDL wait: the bias must be a weight, which
//! nothing in the stream before this launch may write.
//!
//! Returns true when it launched; false leaves every output untouched for routingCustom::run.
bool run(routingCustom::Data const& data, int32_t numFusedSharedExpert, int32_t nGroup, cudaStream_t stream);

} // namespace routingMiniMax2SingleCta
} // namespace moe::dev::routing
