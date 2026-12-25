/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "tensorrt_llm/common/config.h"
#include <cstdint>
#include <cuda_runtime.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels
{

template <typename T_IN>
void invokeVectorizedPerTokenFP8Quant(
    void* output, float* scales, T_IN const* input, int hidden_size, int64_t num_tokens, cudaStream_t stream);

//! \brief Per-token FP8 E4M3 quantization with one warp per row and 8 rows per CTA.
//!
//! Each row's scale is max(amax / 448, 1 / (448 * 512)); values are divided with IEEE round-to-nearest.
//! With \p enablePdl (SM90+) the kernel waits on and triggers programmatic dependent launch. Falls back to
//! invokeVectorizedPerTokenFP8Quant when \p hiddenSize is not a multiple of one 16-byte vector, when \p input is
//! not 16-byte aligned, or when \p output is not aligned to one output vector (16 / sizeof(T_IN) bytes). The
//! autotuner offers it only from 16 rows (2 CTAs) per SM.
template <typename T_IN>
void invokeWarpPerTokenFP8Quant(void* output, float* scales, T_IN const* input, int hiddenSize, int64_t numTokens,
    bool enablePdl, cudaStream_t stream);

} // namespace kernels

TRTLLM_NAMESPACE_END
