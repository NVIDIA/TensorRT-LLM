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

//! The largest draft length the block verification kernels take.
constexpr int kBlockVerifyMaxDrafts = 16;
//! Vocabulary entries one CTA of the block verification kernels covers.
constexpr int kBlockVerifyChunk = 8192;

//! Draft rows of request r are `draft + srow * draftRowStride + j * draftPosStride` (srow = slotIds[r], or r when
//! slotIds is null). `target` is FP32 [batch, numDrafts + 1, vocab] contiguous, `tokens` int32 [batch, numDrafts].
//! With `probLens` (int32 [batch], or null), draft positions j >= probLens[r] are fixed proposals: their row is read as
//! the one-hot of the drafted token, never from `draft`.
struct BlockVerifyRows
{
    float const* target;
    float const* draft;
    int64_t const* slotIds;
    int64_t draftRowStride;
    int64_t draftPosStride;
    int32_t const* tokens;
    int32_t const* probLens;
    int batch;
    int numDrafts;
    int64_t vocab;
};

//! Grid (chunks, numDrafts, batch). Position j's residual max(w_{j-1} p_j - q_j, 0) (w_{-1} = 1) of every chunk; for
//! j >= 1 stored to `residual` [numDrafts - 1, batch, vocab] at (j - 1, r). Per (r, j, chunk) `flags`: 1 an entry
//! above 0, 2 a NaN entry, 4 a draft prob of row j outside [0, 1] or NaN.
cudaError_t invokeBlockResidual(BlockVerifyRows const& rows, float* residual, uint8_t* flags, cudaStream_t stream);

//! Grid (chunks, batch). Each row's accepted length L from the thresholds (`mass` FP32 [numDrafts - 1, batch], the
//! residual sums) and the acceptance uniforms of (seed, offset); `weights` [batch, vocab] gets the emitted row's
//! weights (the residual of row L, or the target row L when L = numDrafts or the residual is not usable) and
//! `acceptedLen` [batch] int32 L.
cudaError_t invokeBlockEmit(BlockVerifyRows const& rows, float const* mass, uint8_t const* flags, int64_t const* seed,
    int64_t const* offset, float* weights, int32_t* acceptedLen, cudaStream_t stream);

//! The output layout: accepted drafts, the emitted token (clamped to [0, vocab - 1]) and -1 after it, as int32
//! [batch, numDrafts + 1]; counts L + 1 as int32 [batch].
cudaError_t invokeBlockAssemble(int32_t const* tokens, int32_t const* acceptedLen, void const* emitted,
    bool emittedIsInt64, int32_t* outTokens, int32_t* outCounts, int batch, int numDrafts, int64_t vocab,
    cudaStream_t stream);

} // namespace minimaxM31Sm103Dep
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
