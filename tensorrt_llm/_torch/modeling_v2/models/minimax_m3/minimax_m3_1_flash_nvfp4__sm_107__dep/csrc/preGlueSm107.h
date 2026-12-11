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
namespace minimaxM31
{

//! The largest request count of invokePreGlueHistory (the request-split table's kRequestSplitMaxBatch).
constexpr int kPreGlueMaxBatch = 1024;

//! The Q8KV4 reader's scheduler workspace in one launch (one CTA): sched[0] = 0, sched[b + 1] = the prefix sum of each
//! request's history-page count clamp(floor((seqLens[b] - 1) / page), 0, cols); with grid > 0 also the fold reader's
//! CTA page-range table into sched[batch + 1 .. batch + 1 + grid] (the request-split table's arithmetic, line for
//! line, with the skew (lateFirst, earlyWeight, lateWeight)). Integer math only: bit for bit the stock torch launches.
//! seqLens: int32 [batch], 1 <= batch <= kPreGlueMaxBatch.
cudaError_t invokePreGlueHistory(int32_t const* seqLens, int batch, int page, int cols, int grid, int lateFirst,
    int earlyWeight, int lateWeight, int32_t* sched, cudaStream_t stream);

//! out[r] = table[ids[r]] for 0 <= ids[r] < vocab, else a zero row; rows of rowVecs 16-byte vectors (16-byte aligned
//! table and out). ids: int32 (ids64 false) or int64 [rows].
cudaError_t invokePreGlueEmbed(void const* ids, bool ids64, void const* table, int64_t vocab, int rowVecs, int rows,
    void* out, cudaStream_t stream);

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
