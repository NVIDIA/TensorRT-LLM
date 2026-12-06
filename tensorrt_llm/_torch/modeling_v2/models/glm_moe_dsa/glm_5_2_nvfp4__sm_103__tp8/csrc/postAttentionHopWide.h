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

#include "glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/csrc/postAttentionHop.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace post_attention_hop
{

//! Fused post-attention hop with router logits for 9-24 rows (the wide hop).
//!
//! Same contract, arithmetic and parameters (PostAttnHopParams, ``routerWeight`` required) as the router form of
//! invokePostAttentionHop, for ``kWideMinRows <= numRows <= kWideMaxRows``: every output row (normalized hidden,
//! residual and the 256 router logits) is bit-identical to the one the 8-row hop computes for that row. Only the row
//! scheduling differs: each 8-CTA cluster collects, normalizes and multiplies up to 8 rows (the router MMA's n8 tile)
//! instead of at most 3.
//!
//! The exchange uses its own multicast workspace of ``kNumLamportBuffers`` rotating buffers of ``kWideMaxRows`` rows
//! (``kWideWorkspaceBytes``) and its own ``flags`` (same protocol state and initialization as the 8-row hop's); it
//! must not share either with the 8-row hop, whose buffers hold 8 rows.
constexpr int kWideMinRows = kMaxRows + 1;
constexpr int kWideMaxRows = 24;

//! Bytes of one wide Lamport buffer: [kWideMaxRows][kNumRanks][kHiddenDim] bf16.
constexpr size_t kWideLamportBufferBytes = size_t(kWideMaxRows) * kNumRanks * kHiddenDim * 2;
//! Bytes of the whole wide multicast workspace.
constexpr size_t kWideWorkspaceBytes = kWideLamportBufferBytes * kNumLamportBuffers;

//! Row groups of the wide hop's grid for ``numRows`` rows when ``rowSplit`` is 0 (the default plan); the grid has
//! 4 x rowGroups clusters of 8 CTAs, and every CTA must be co-resident.
int postAttentionHopWideRowGroups(int numRows, int rowSplit = 0);

//! Launch the wide hop on ``params.stream``. ``rowSplit``: 0 for the default plan, else 3 or 4 row groups (same
//! outputs). Returns the launch status.
cudaError_t invokePostAttentionHopWide(PostAttnHopParams const& params, int rowSplit = 0);

//! Most clusters of the wide hop's kernel for ``numRows`` rows that the current device can hold at once
//! (cudaOccupancyMaxActiveClusters on an idle device), or a negative value on error. The grid is co-resident iff this
//! is at least 4 x postAttentionHopWideRowGroups(numRows, rowSplit).
int postAttentionHopWideMaxActiveClusters(int numRows, int rowSplit = 0);

#ifdef TLLM_GLM_PAH_WIDE_TIMING
//! Development builds only: phase timestamps of the most recent launch, [kWideTimingMaxCtas][kWideTimingStamps] ns.
constexpr int kWideTimingMaxCtas = 128;
constexpr int kWideTimingStamps = 12;
cudaError_t copyPostAttnHopWideTiming(unsigned long long* dst, cudaStream_t stream);
#endif

} // namespace post_attention_hop

TRTLLM_MV2_NAMESPACE_END
