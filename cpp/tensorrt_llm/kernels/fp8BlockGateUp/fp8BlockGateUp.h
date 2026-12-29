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

//! Multiply FP8 input [M,5120] by interleaved Gate/Up weights [34816,5120] on SM103.
//! Each 256-row weight tile pairs 128 gate rows with the corresponding 128 up rows.
//! The epilogue writes E4M3 [M,17408] and four UE8M0 scales per column-major uint32_t.
//! Both activation scale arrays use M rounded up to four as the leading dimension.
void invokeFp8BlockGateUp(void const* input, void const* weight, uint32_t const* inputScale,
    uint32_t const* weightScale, void* output, uint32_t* outputScale, uint32_t rows, uint32_t scaleLeadingDimension,
    int numSms, cudaStream_t stream);
} // namespace kernels

TRTLLM_NAMESPACE_END
