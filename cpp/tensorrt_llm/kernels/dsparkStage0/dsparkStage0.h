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

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace tensorrt_llm::kernels
{

//! One-request DeepSeek-V4.1 DSpark stage-0 preparation. All operands are contiguous.
struct DSparkStage0Params
{
    int64_t const* bonus;
    int64_t const* startPos;
    __nv_bfloat16 const* embedding;
    float const* frequencies;
    __nv_bfloat16 const* queryNope;
    float const* queryRope;
    __nv_bfloat16 const* kvNope;
    float const* kvRope;
    float const* coefficients;
    int64_t* ids;
    __nv_bfloat16* residual;
    float* mainFrequencies;
    float* blockFrequencies;
    float* mix;
    __nv_bfloat16* query;
    __nv_bfloat16* draftBlock;
    float* ropeTable;
    float* pre;
    float* post;
    float* combine;
    int64_t noise;
    int64_t vocab;
    int64_t numPositions;
    int hidden;
    int hc;
    int block;
    int heads;
    int nope;
    int rope;
    int queryRealMode;
    int queryImagMode;
    int kvRealMode;
    int kvImagMode;
};

constexpr int kDSparkStage0Storage = 8;

bool isDSparkStage0Compiled();
cudaError_t invokeDSparkStage0(DSparkStage0Params const& params, bool pdl, cudaStream_t stream);

} // namespace tensorrt_llm::kernels
