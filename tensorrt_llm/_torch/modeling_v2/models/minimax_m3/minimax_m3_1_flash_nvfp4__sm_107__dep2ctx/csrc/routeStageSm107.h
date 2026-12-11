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

// minimax_m31_route_stage (DEP_ROUTER_STOCK_BOUNDARY's route-only stage op) for DEP2CTX_NORMQ_STAGE:
// the router-fold kernel (addRmsNormSm107 of the served PFA1 image tree) verbatim, without the decode router fold.
#pragma once

#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdint>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

//! DEP_ROUTER_STOCK_BOUNDARY: the routing part of the boundary on the stock router's logits, bit for bit what
//! noaux_tc_fp4_quantize_stage_out (+ stage_appended) writes into the live rows' first topk (+ 1) columns: the
//! single-group noaux top-k ids and weights (the stock expert tier and weight form), -1 / 0 on pad-mask rows, and with
//! appendedSlot >= 0 the slot / 1.0 in column topk (routedPerRank > 0: routed id e written as e + e / routedPerRank).
//! One warp per row; PDL: waits on its predecessor, then releases its dependents. The NVFP4 rows and the padded tail
//! come from the boundary (on dep2ctx minimax_m31_ctx_boundary_normq_out).
struct RouteStageParams
{
    float const* logits;    // [numRows, logitStride] fp32
    float const* bias;      // [numExperts] fp32
    uint8_t const* padMask; // [numRows] or null
    int32_t* topkIndices;   // [>= numRows, >= topk (+ 1)]
    float* topkWeights;     // [>= numRows, >= topk (+ 1)]
    int64_t logitStride;
    int64_t indexStride;
    int64_t weightStride;
    int numRows;
    int numExperts;
    int topk;
    int appendedSlot;
    // B18 at EP > 1: each EP rank holds its routed experts plus one copy of the always-routed shared expert at the end
    // of its range, so a routed id e becomes e + e / routedPerRank (routedPerRank = routed experts a rank) before it is
    // written; pad-mask rows keep -1. 0: the ids are written as routed.
    int routedPerRank = 0;
    double routedScalingFactor;
    bool fp32Weight;
    // DEP2CTX_ROUTER_TERMS_FOLD: with terms == 2, logits is the router GEMM's term-major partial output
    // [numRows, logitStride >= 2 * numExperts] (term t of expert j at t * numExperts + j); the kernel adds the two
    // terms as the stock reduce does ((0 + t0) + t1 in fp32, round to nearest), routes from the sum and writes the sum
    // to logitsOut [numRows, outStride] for any later reader. terms == 1: the stock behaviour (logitsOut unused).
    int terms = 1;
    float* logitsOut = nullptr;
    int64_t outStride = 0;
};

cudaError_t invokeRouteStage(RouteStageParams const& params, bool pdl, cudaStream_t stream);

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
