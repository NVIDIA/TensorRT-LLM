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

//! The router's shape: 128 experts over a 6144-wide hidden state read three times (the router weight is split into
//! three 6144-column parts).
constexpr int kRouterChainExperts = 128;
constexpr int kRouterChainHidden = 6144;
constexpr int kRouterChainTerms = 3;
//! The most rows one launch routes.
constexpr int kRouterChainMaxRows = 256;
//! Rows per spinner CTA of the counter-gated form: its row counts are multiples of this.
constexpr int kRouterChainRowsPerSpin = 8;

//! One router chain launch.
struct RouterChainStageParams
{
    void const* x;     //!< BF16 [rows, kRouterChainHidden], contiguous.
    void const* w;     //!< BF16 [kRouterChainExperts, kRouterChainHidden * kRouterChainTerms], contiguous.
    float const* bias; //!< FP32 [kRouterChainExperts].
    float* logits;     //!< FP32 [rows, kRouterChainExperts], written.
    //! Counter-gated form only: FP32 split-K partials [splitK * rows * kRouterChainExperts] and two int32 counters
    //! per row tile, zero before the first launch; each launch leaves them zero.
    float* partials;
    int* cnt1;
    int* cnt2;
    int64_t* stIdx;              //!< int64 staging ids [stRows, >= topk], row stride stIdxStride.
    float* stW;                  //!< FP32 staging weights [stRows, >= topk], row stride stWStride.
    int32_t const* liveWord;     //!< The forward's live-row word (int32 [1]), or null: every row is live.
    int32_t const* slotOfExpert; //!< int32 [kRouterChainExperts] expert -> slot, or null: ids are expert ids.
    int rows;
    int stRows;
    int stIdxStride;
    int stWStride;
    int splitK;       //!< Split-K part count S (2 .. 16); the cluster form launches clusters of S CTAs.
    int topk;         //!< 4 or 8.
    int mtRows;       //!< 0: the cluster form; 32 or 64: the counter-gated form with this many rows per tile.
    double scaling;   //!< Routed scaling factor.
    bool pdl;         //!< Launch as a programmatic dependent.
    bool l2Prefetch;  //!< Before the grid-dependency wait, ask L2 for the launch's whole router-weight part.
    bool laneWeights; //!< Cluster form: normalize and write a row's top-k weights from lanes 0 .. topk-1 at once.
};

//! Routes rows [0, rows) of x into the staging rows: FP32 logits, then the route stage's ids and weights for the
//! live rows and the padding contract (-1 / 0) for rows past the live count and for rows [rows, stRows).
cudaError_t invokeRouterChainStage(RouterChainStageParams const& params, cudaStream_t stream);

//! How many clusters of `splitK` CTAs of the cluster form can be resident at once on the current device, or -1 when
//! the query fails.
int routerChainMaxActiveClusters(int splitK);

} // namespace minimaxM31Sm103Dep
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
