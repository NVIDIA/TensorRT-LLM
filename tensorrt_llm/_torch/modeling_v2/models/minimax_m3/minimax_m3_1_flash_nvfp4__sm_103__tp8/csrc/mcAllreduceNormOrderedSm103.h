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
#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! The CTAs per token row (one cluster) and the threads per CTA; the hidden size must be a multiple of 8 * cluster with
//! at most 8 * threads columns per CTA.
constexpr int kMcArCluster = 8;
constexpr int kMcArThreads = 128;
//! The most ranks one exchange takes.
constexpr int kMcArMaxRanks = 8;

//! Operands of launchMcAllreduceNormOrdered. `wsUc` / `wsMc`: this rank's view and the multicast mapping of the
//! exchange (two parities of [maxt][world][H] bf16 words; with set B two more); `flags`: one call counter per CTA.
//! `prepushed`: 0 this grid pushes x (+ x2); 1 the producer already pushed this rank's rows; 2 as 1 and it launched
//! this grid after its pushes (no grid wait); 3 as 2 with x in set A and x2 in set B. `outB1` (with `b1Scale`,
//! `b1Qs`): the NVFP4 image m3_moe copies into its resident B tiles; `outQ` / `outSf`: the MXFP8 copy.
struct McAllreduceNormParams
{
    __nv_bfloat16 const* x{nullptr};
    __nv_bfloat16 const* x2{nullptr};
    int32_t numTokens{0};
    int32_t hidden{0};
    __nv_bfloat16 const* residual{nullptr};
    __nv_bfloat16 const* normWeight{nullptr};
    float eps{0.F};
    int32_t* wsUc{nullptr};
    int32_t* wsMc{nullptr};
    int32_t* flags{nullptr};
    int32_t rank{0};
    int32_t world{0};
    __nv_bfloat16* outNormed{nullptr};
    __nv_bfloat16* outResidual{nullptr};
    int32_t prepushed{0};
    uint32_t* outB1{nullptr};
    float const* b1Scale{nullptr};
    int32_t b1Qs{0};
    uint8_t* outQ{nullptr};
    uint8_t* outSf{nullptr};
};

//! One launch for a `maxt`-token exchange (8, 16 or 48) with epilogue options `opts` (7 or 15 at 8 tokens, 15
//! otherwise; each bit-identical: 1 residual and norm weight loaded before the poll, 2 cluster RMS exchange by
//! st.async, 4 parity rotated after the poll, 8 maximum shared-memory carveout). World 8 without set B runs the
//! straight world-8 instance. cudaErrorInvalidValue for any other (maxt, opts); cudaErrorNotSupported when the cluster
//! cannot be configured.
cudaError_t launchMcAllreduceNormOrdered(
    McAllreduceNormParams const& p, int maxt, int opts, bool pdl, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
