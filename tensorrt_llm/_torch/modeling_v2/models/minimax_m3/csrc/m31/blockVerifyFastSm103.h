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

//! The most drafts per request and the vocabulary entries one CTA covers.
constexpr int kBlockVerifyMaxDrafts = 16;
constexpr int kBlockVerifyChunk = 8192;

//! Block verification (arXiv:2403.10444, Algorithm 2) as speculative/block_verification.py computes it, bit for bit,
//! in three launches around the caller's reductions and sampler. `target` fp32 [B, K + 1, V] contiguous; the draft
//! rows are `draft[slotIds[r] * rowStride + j * posStride + v]` (`slotIds` null: row r); `tokens` int32 [B, K];
//! `probLens` int32 [B] or null: draft positions j >= probLens[r] are fixed proposals, read as the one-hot of
//! tokens[r, j] (their draft rows are not read).
//!
//! launchBlockResidual (grid: vocab chunks x K x B): the look-ahead residual [K - 1, B, V] (one contiguous [B, V]
//! slice per position, as the stock path reduces it) and, per (row, draft position, chunk), `flags` [B, K, chunks]
//! (1: an entry of the candidate emitted row's residual above 0, 2: a NaN in it, 4: the draft row is not a
//! distribution, i.e. an entry outside [0, 1] or NaN).
cudaError_t launchBlockResidual(float const* target, float const* draft, int64_t const* slotIds, int64_t rowStride,
    int64_t posStride, int const* tokens, int const* probLens, float* residual, uint8_t* flags, int batch,
    int numDrafts, int64_t vocab, cudaStream_t stream);

//! launchBlockEmit (grid: vocab chunks x B): from the residual masses [K - 1, B] (the sums over V of the residual's
//! slices), the flags and the seeded acceptance uniforms, each row's accepted length L into `acceptedLen` [B] and its
//! emitted-row weights into `weights` [B, V] (the residual of row L, or the target row when L = K or when that
//! residual is not usable: its draft row is not a distribution or its sum would not be above 0).
cudaError_t launchBlockEmit(float const* target, float const* draft, int64_t const* slotIds, int64_t rowStride,
    int64_t posStride, int const* tokens, int const* probLens, float const* mass, uint8_t const* flags,
    int64_t const* seed, int64_t const* offset, float* weights, int* acceptedLen, int batch, int numDrafts,
    int64_t vocab, cudaStream_t stream);

//! launchBlockAssemble: the accepted tokens [B, K + 1] (drafts before L, the emitted token clamped to [0, V - 1] at L,
//! -1 after) and counts [B] (L + 1). `emitted` is int32 or (`emittedIsInt64`) int64 [B].
cudaError_t launchBlockAssemble(int const* tokens, int const* acceptedLen, void const* emitted, bool emittedIsInt64,
    int* outTokens, int* outCounts, int batch, int numDrafts, int64_t vocab, cudaStream_t stream);

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
