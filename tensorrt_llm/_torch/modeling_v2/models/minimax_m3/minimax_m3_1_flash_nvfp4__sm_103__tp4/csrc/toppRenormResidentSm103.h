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

#include <cstddef>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! FlashInfer's deterministic `top_p_renorm_probs(probs, top_p, is_deterministic=True)` of fp32 probs [rows, d] at
//! per-row fp32 top_p, bit for bit on every row (top_p >= 1 included), in one launch of rows x ctasPerRow 1024-thread
//! CTAs that keep their slice of the row in shared memory from the load to the write.
//!
//! The same integer histograms, selections and sums as FlashInfer:
//!   - pass 0 bins every element by FlashInfer's 11-bit key; the deterministic histogram (count and 64-bit mantissa
//!     sum per bucket) is integer, so the order of the shared and global atomics does not change it;
//!   - each pass's selection is FlashInfer's last-block code (warp sums by cooperative-groups reduce, the block sum,
//!     the two first-passing walks over 64 warp sums and then buckets) with each walk's running sum still one chain
//!     of adds in index order, evaluated 32 tests at a time and taking the first passing index, as the serial loop's
//!     break takes it;
//!   - the kept sum is FlashInfer's 1024 chains (chain c adds the kept values at c, c + 1024, ... in ascending order)
//!     into the same cub BlockReduce, and the output is FlashInfer's `x >= threshold ? x * (1 / sum) : 0`.
//! Passes 1 and 2 run on a list of pass 0's threshold bucket when it holds at most 6144 elements (each CTA rebuilds
//! the same integer histograms from the list), otherwise as global passes over the resident slices.
//!
//! ctasPerRow: toppRenormResidentCtasPerRow(rows, d) (8 or 16): every CTA of the grid must be resident at once (the
//! CTAs of a row wait for each other). Workspace: toppRenormResidentWorkspaceBytesPerRow() x rows bytes,
//! ZERO-initialized once, then reused as is (CUDA-graph safe; launches sharing it must be stream-ordered). Launched as
//! a programmatic dependent: every access to probs, top_p and the workspace waits for the preceding grid. Compiled with
//! --use_fast_math, as FlashInfer's JIT compiles its sampling kernels.
cudaError_t invokeToppRenormResident(float const* probs, float* out, float const* topP, int rows, int d, int ctasPerRow,
    void* workspace, cudaStream_t stream);

//! The CTAs per row of invokeToppRenormResident on the current device for [rows, d] (16 while 16 x rows fits the SM
//! count, else 8), or 0 when the grid cannot be resident (8 x rows above the SM count) or a slice exceeds shared
//! memory or the kernel's registers (d % 4 != 0 also gives 0).
int toppRenormResidentCtasPerRow(int rows, int d);

//! Workspace bytes per row of invokeToppRenormResident.
size_t toppRenormResidentWorkspaceBytesPerRow();

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
