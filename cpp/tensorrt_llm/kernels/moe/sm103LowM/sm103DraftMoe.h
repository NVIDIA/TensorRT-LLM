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

namespace kernels::sm103DraftMoe
{

struct Draft
{
    uint8_t const *x, *xScale, *fc1, *fc1Scale, *fc2, *fc2Scale;
    float const* clamp;
    int32_t const* ids;
    void const* weights;
    int32_t *permutation, *tokens, *experts, *limits, *count;
    uint8_t *hidden, *hiddenScale;
    void *output, *weightCopy;
    int32_t rows, offset, local, capacity, device;
};

//! Run the tile-8 MXFP4 x MXFP8 expert pair. The caller owns all storage.
cudaError_t draftMoe(Draft const& p, cudaStream_t stream);
} // namespace kernels::sm103DraftMoe

TRTLLM_NAMESPACE_END
