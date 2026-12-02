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

#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdint>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! Compacted-candidate FP4 index scores of the CSA2 prefill indexer (ported from cz-inference-engine 217fcdc4,
//! recipes/deepseek_v41/kernels/index_cand.cu, idea 742, served as dsv41.index_scores_cand_fp4 "cuda").
//! For query row r and key column c:
//!   out[r, c] = bf16(sum_h bf16(relu(bf16(q[r, h] . dec(k[c]))) * w[r, h]))   where mask[r, c]
//!   out[r, c] = -inf                                                         elsewhere
//! with the FP32 head sum in head order from +0, the dot an FP32 mma chain over K = 128, and
//! dec(k[c]) = bf16(e2m1(code) * 2^(scale byte - 127)) (byte 0 -> scale 0). Only 8-key blocks with at least one
//! mask bit are decoded and multiplied.
struct Dsv41IndexCandParams
{
    uint16_t const* q;     //!< BF16 bits [m, h, 128], contiguous (decoded index queries)
    uint8_t const* kData;  //!< [c, 64] packed E2M1 codes (element 2j in the low nibble of byte j), 16-B aligned
    int64_t kPitch;        //!< row pitch of kData in bytes (a multiple of 16)
    uint32_t const* kScale; //!< int32 [c]: each row's four UE8M0 bytes (block b in bits 8b..8b+7)
    uint16_t const* w;     //!< BF16 bits [m, h], contiguous (the scaled index weights)
    uint8_t const* mask;   //!< bool [m, c], unit column stride
    int64_t maskStride;    //!< row stride of mask in elements
    uint16_t* out;         //!< BF16 bits [m, c], unit column stride
    int64_t outStride;     //!< row stride of out in elements
    int32_t m;
    int32_t h;             //!< 8, 16 or 32
    int32_t c;
    int32_t nbc;           //!< 8-key blocks per CTA (a multiple of 4 in [32, kDsv41IndexCandMaxNbc])
};

constexpr int32_t kDsv41IndexCandMaxNbc = 1024;
constexpr int32_t kDsv41IndexCandDefaultNbc = 512;

//! Launch on `stream`. Every column < c of every row is written exactly once.
void invokeDsv41IndexCand(Dsv41IndexCandParams const& params, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
