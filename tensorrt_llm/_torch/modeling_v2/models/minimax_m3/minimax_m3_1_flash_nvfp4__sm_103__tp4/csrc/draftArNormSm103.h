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

//! The row width and the rank count the drafter all-reduce + add + RMSNorm kernel is built for.
constexpr int kDraftArNormHidden = 6144;
constexpr int kDraftArNormWorld = 4;

//! One DSpark drafter boundary of a TP4 group: the all-reduce of each rank's bf16 partial `x` [m, 6144] and the
//! add + RMSNorm after it, in one launch (one CTA per row). Each row is pushed through the multicast workspace
//! (`wsMc` / `wsUc`: two parities of [maxt, 4, 3072] int32 words, 0x80000000 = empty; `flags` [maxt] holds each
//! row's call parity); the four ranks' values are summed in FP32 in rank order and rounded to bf16 once, `residual`
//! becomes bf16(sum + residual) in place and `out` the RMS-normed row times (`weight` + `weightBias`).
cudaError_t launchDraftArNorm(__nv_bfloat16 const* x, __nv_bfloat16* residual, __nv_bfloat16 const* weight, float eps,
    float weightBias, int32_t* wsUc, int32_t* wsMc, int32_t* flags, int rank, int maxt, int m, __nv_bfloat16* out,
    bool pdl, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
