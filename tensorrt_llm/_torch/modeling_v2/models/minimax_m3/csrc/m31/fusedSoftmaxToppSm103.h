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
namespace minimaxM31
{

//! CTAs per row of one launch; rows x this many CTAs must be co-resident on the device.
constexpr int kFusedSoftmaxToppCtasPerRow = 16;

//! Bytes of the row workspace per row. Zero-initialized once; every launch leaves it ready for the next (CUDA-graph
//! safe). Launches sharing a workspace must be stream-ordered.
size_t fusedSoftmaxToppWsBytesPerRow();

//! FlashInfer's softmax slice count (Path A) for (rows, d), or 0 when (rows, d) is outside the kernel's contract:
//! d % 4 == 0 and 24576 <= d <= 262144.
int fusedSoftmaxToppNumSlices(int rows, int d);

//! out = top_p_renorm(softmax(logits / temperatures), topP) of fp32 logits [rows, d] in one launch, bit for bit
//! minimax_m31_softmax_mc followed by minimax_m31_topp_renorm_det_v3 (FlashInfer's deterministic top_p_renorm_probs
//! on rows with topP < 1; rows with topP >= 1 keep every element, ftz(ftz(p) * norm)). logits / out contiguous and
//! 16-byte aligned; temperatures / topP fp32 [rows]; workspace holds fusedSoftmaxToppWsBytesPerRow() x rows zeroed
//! bytes. Launched as a programmatic dependent. Built with --use_fast_math, as FlashInfer's JIT builds its kernels.
//! cudaErrorInvalidValue outside the shape contract.
cudaError_t launchFusedSoftmaxTopp(float const* logits, float const* temperatures, float const* topP, float* out,
    void* workspace, int rows, int d, cudaStream_t stream);

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
