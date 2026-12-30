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
    int64_t const* bonus;           //!< Bonus token ID.
    int64_t const* startPos;        //!< First position of the block.
    __nv_bfloat16 const* embedding; //!< BF16 token embeddings.
    float const* frequencies;       //!< Interleaved cosine and sine pairs.
    __nv_bfloat16 const* queryNope; //!< Query table without RoPE.
    float const* queryRope;         //!< FP32 query table for RoPE.
    __nv_bfloat16 const* kvNope;    //!< KV table without RoPE.
    float const* kvRope;            //!< FP32 KV table for RoPE.
    float const* coefficients;      //!< Optional packed mHC coefficients.
    int64_t* ids;                   //!< Output block token IDs.
    __nv_bfloat16* residual;        //!< Output residual streams.
    float* mainFrequencies;         //!< RoPE for the first position.
    float* blockFrequencies;        //!< RoPE for all block positions.
    float* mix;                     //!< Initial residual mixing weights.
    __nv_bfloat16* query;           //!< Flattened query heads.
    __nv_bfloat16* draftBlock;      //!< KV rows with fixed storage.
    float* ropeTable;               //!< RoPE pairs with separate real and imaginary planes.
    float* pre;                     //!< Pre-mix coefficients.
    float* post;                    //!< Post-mix coefficients.
    float* combine;                 //!< Residual combination coefficients.
    int64_t noise;                  //!< Token ID for the remaining positions.
    int64_t vocab;                  //!< Vocabulary size without the sentinel.
    int64_t numPositions;           //!< Number of frequency rows.
    int hidden;                     //!< Embedding width.
    int hc;                         //!< Number of residual streams.
    int block;                      //!< Number of active block positions.
    int heads;                      //!< Number of local query heads.
    int nope;                       //!< Head dimensions without RoPE.
    int rope;                       //!< Head dimensions with RoPE.
    int queryRealMode;              //!< Real query contraction mode.
    int queryImagMode;              //!< Imaginary query contraction mode.
    int kvRealMode;                 //!< Real KV contraction mode.
    int kvImagMode;                 //!< Imaginary KV contraction mode.
};

constexpr int kDSparkStage0Storage = 8;

//! Return true when this build supports the fused SM103 kernel.
bool isDSparkStage0Compiled();
//! Launch one block of draft tokens on stream. Enable programmatic dependent launch when pdl is true.
cudaError_t invokeDSparkStage0(DSparkStage0Params const& params, bool pdl, cudaStream_t stream);

} // namespace tensorrt_llm::kernels
