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

#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! The most rows (tokens) one launch takes: the MMA's token columns.
constexpr int kDraftSplitkSeqMaxRows = 8;

//! `y[m, n] = x[m, k] @ w[n, k]^T` (bf16, contiguous, 16-byte aligned; 1 <= m <= 8, n % 16 == 0) in cuBLAS's
//! split-K order with K split every `split`: per split one fp32 accumulator fed by k16 MMA steps in K order, the
//! splits' partials added in split order and rounded once to bf16, all in one launch (the CTAs of a column group's
//! splits form a cluster and reduce through distributed shared memory). Built for K 6144 split every 2048;
//! cudaErrorInvalidValue for any other (k, split).
cudaError_t launchDraftSplitkSeq(__nv_bfloat16 const* w, __nv_bfloat16 const* x, __nv_bfloat16* y, int m, int n, int k,
    int split, bool pdl, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
