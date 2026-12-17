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

#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdint>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

//! The speculative worker's fractional forced acceptance in one launch: bump counter[0] (int64) by one, then for each
//! request b < batch write min(baseTotal + (pool[(c * counterStride + b * slotStride) & poolMask] < frac), maxTotal)
//! into out[b] (int32), c the bumped counter. Integer arithmetic and one fp32 compare: bit for bit the in-tree draw.
//! Counter-wrap contract: the bump and the hash are two's-complement int64 arithmetic modulo 2^64, as the in-tree
//! int64 tensors compute them (counter INT64_MAX bumps to INT64_MIN; c * counterStride + b * slotStride wraps before
//! the mask), so the pool index is the same low bits at every counter value. batch <= 1024.
cudaError_t invokeForceVec(float const* pool, int64_t* counter, int32_t* out, int32_t batch, int32_t baseTotal,
    int32_t maxTotal, float frac, int64_t counterStride, int64_t slotStride, int64_t poolMask, bool usePdl,
    cudaStream_t stream);

//! The drafter's context-length refresh for stored context: for each generation request g < numGens (in order),
//! s = slots[g] (a negative slot counts from the end, as torch indexing does); if stored[s], len[s] =
//! min(positionIds[numCtxTokens + tokensPerReq * g], maxCtx). Integer arithmetic: bit for bit the in-tree where /
//! index_put lines. slots and positionIds are int32 or int64 (the *64 flags); numSlots = the length of len / stored.
cudaError_t invokeCtxLenRefresh(int64_t* ctxLen, bool const* stored, int64_t numSlots, void const* slots, bool slots64,
    void const* positionIds, bool pos64, int32_t numGens, int64_t numCtxTokens, int64_t tokensPerReq, int64_t maxCtx,
    bool usePdl, cudaStream_t stream);

//! The speculative worker's deferred KV-length rewind after the draft forward in one launch (KV_REWIND_APPLY): for
//! i < n, kvLens[i] = max(kvLens[i] - amount[i], 0), in kvLens' integer type (the in-tree ``kv_lens[nc:bs] -= amount``
//! then ``clamp_(min=0)``: the difference is taken modulo 2^width of kvLens, as torch's in-place integer sub stores it,
//! then clamped). kvLens and amount are int32 or int64 (the *64 flags), already offset to the first row. n <= 1024.
cudaError_t invokeKvRewindApply(
    void* kvLens, bool kv64, void const* amount, bool amount64, int32_t n, bool usePdl, cudaStream_t stream);

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
