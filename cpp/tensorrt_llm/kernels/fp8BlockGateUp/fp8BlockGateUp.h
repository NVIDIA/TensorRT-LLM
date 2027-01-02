/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
#include <cuda_runtime_api.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels
{
constexpr int kB300SmCount = 148;
constexpr int kGB300SmCount = 152;

namespace fp8BlockGateUp
{
// The GEMM projects both halves. SwiGLU emits one channel per gate/up pair.
constexpr uint32_t kHiddenSize = 5120;
constexpr uint32_t kIntermediateSize = 17408;
constexpr uint32_t kWeightRows = 2 * kIntermediateSize;

// Each byte of a packed scale word holds one UE8M0 exponent.
constexpr uint32_t kScaleBlock = 128;
constexpr uint32_t kChannelsPerWord = kScaleBlock * sizeof(uint32_t);
static_assert(kHiddenSize % kChannelsPerWord == 0 && kIntermediateSize % kChannelsPerWord == 0);
constexpr uint32_t kInputScaleCols = kHiddenSize / kChannelsPerWord;
constexpr uint32_t kOutputScaleCols = kIntermediateSize / kChannelsPerWord;

constexpr uint32_t kTileRows = 128;
constexpr uint32_t kClusterSize = 2;
constexpr uint32_t kRowsPerCluster = kTileRows * kClusterSize;
} // namespace fp8BlockGateUp

//! Multiply FP8 inputs by gate-first weights and quantize the SwiGLU result on SM103.
//! Weights and scales contain all gate rows followed by the corresponding up rows.
//! Both activation scale arrays use M rounded up to four as the leading dimension.
void invokeFp8BlockGateThenUp(void const* input, void const* weight, uint32_t const* inputScale,
    uint32_t const* weightScale, void* output, uint32_t* outputScale, uint32_t rows, uint32_t scaleLeadingDimension,
    int numSms, cudaStream_t stream);
} // namespace kernels

TRTLLM_NAMESPACE_END
