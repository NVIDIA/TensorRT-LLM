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
constexpr int kDraftOdSeqMaxRows = 8;

//! The drafter all-reduce a GEMV pushes its rows into: its exchange (multicast mapping, int32 words), its per-CTA call
//! counters (parity = counter & 1), this rank, the world size and the exchange's token capacity.
struct DraftOdSeqPush
{
    int* wsMc;
    int const* flags;
    int rank;
    int world;
    int maxt;
};

//! `y[m, n] = x[m, k] @ w[n, k]^T` (bf16; 1 <= m <= 8, n % 128 == 0, k 1024 or 1536) in cuBLAS's order for these
//! shapes: one fp32 accumulator per output fed by k16 MMA steps in K order. One warp per 16 output columns; its weight
//! rows are bulk-copied into shared memory before the grid dependency wait. With `push` the rows also go into every
//! rank's exchange slot of the all-reduce that follows (at the call parity of its CTA `token * 8 + column slice`,
//! read after the grid wait) and dependents are released after the pushes; without, right after the grid wait.
//! cudaErrorInvalidValue for any other k.
cudaError_t launchDraftOdSeq(__nv_bfloat16 const* w, __nv_bfloat16 const* x, __nv_bfloat16* y, int m, int n, int k,
    DraftOdSeqPush const* push, bool pdl, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
