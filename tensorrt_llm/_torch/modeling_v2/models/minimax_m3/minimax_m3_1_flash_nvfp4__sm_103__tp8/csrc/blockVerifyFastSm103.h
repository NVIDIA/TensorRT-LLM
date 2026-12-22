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

//! The most drafts per request and the vocabulary entries one CTA covers.
constexpr int kBlockVerifyMaxDrafts = 16;
constexpr int kBlockVerifyChunk = 8192;

//! Block verification (arXiv:2403.10444, Algorithm 2) as speculative/block_verification.py computes it, bit for bit,
//! in three launches around the caller's reduction and sampler. `target` fp32 [B, K + 1, V] contiguous; the draft
//! rows are `draft[slotIds[r] * rowStride + j * posStride + v]` (`slotIds` null: row r); `tokens` int32 [B, K].
//!
//! launchBlockResidual (grid: vocab chunks x K x B): the look-ahead residual [B, K - 1, V] and, per (row, candidate
//! accepted length, chunk), `flags` [B, K, chunks] (1: an entry above 0, 2: a NaN).
cudaError_t launchBlockResidual(float const* target, float const* draft, int64_t const* slotIds, int64_t rowStride,
    int64_t posStride, int const* tokens, float* residual, uint8_t* flags, int batch, int numDrafts, int64_t vocab,
    cudaStream_t stream);

//! launchBlockEmit (grid: vocab chunks x B): from the residual masses [B, K - 1] (the sum over V of the residual), the
//! flags and the seeded acceptance uniforms, each row's accepted length L into `acceptedLen` [B] and its emitted-row
//! weights into `weights` [B, V] (the residual of row L, or the target row when L = K or when the residual's sum
//! would not be above 0).
cudaError_t launchBlockEmit(float const* target, float const* draft, int64_t const* slotIds, int64_t rowStride,
    int64_t posStride, int const* tokens, float const* mass, uint8_t const* flags, int64_t const* seed,
    int64_t const* offset, float* weights, int* acceptedLen, int batch, int numDrafts, int64_t vocab,
    cudaStream_t stream);

//! launchBlockAssemble: the accepted tokens [B, K + 1] (drafts before L, the emitted token clamped to [0, V - 1] at L,
//! -1 after) and counts [B] (L + 1). `emitted` is int32 or (`emittedIsInt64`) int64 [B].
cudaError_t launchBlockAssemble(int const* tokens, int const* acceptedLen, void const* emitted, bool emittedIsInt64,
    int* outTokens, int* outCounts, int batch, int numDrafts, int64_t vocab, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
