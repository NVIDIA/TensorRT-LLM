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

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! The producer's geometry: 16 query heads, 1 KV head and 1 index head of dim 128, rotary dim 64, page 128.
constexpr int kProducerHeadsQ = 16;
constexpr int kProducerHeadDim = 128;
constexpr int kProducerPageSize = 128;
//! Bytes of one token's NVFP4 index-K row (64 packed E2M1 bytes and 8 E4M3 scales) in the index-K page view.
constexpr int kProducerIndexKRowBytes = 72;

//! The producer's operands: the packed [T, 20 * 128] bf16 projection rows (16 q heads, k, v, index-q, index-k), the
//! FP8 q / index-q outputs, the NVFP4 K / V pools (data and scales, HND strides in bytes), the NVFP4 index-K pages
//! (`indexPageStride` bytes apart), each token's cache slot, the KV quant scales, the four RMSNorm weights and the
//! RoPE table with each token's position.
struct ProducerNvfp4IdxkParams
{
    __nv_bfloat16 const* packed;
    __nv_fp8_e4m3* qOut;
    __nv_fp8_e4m3* indexQOut;
    uint8_t* kvData;
    uint8_t* kvScale;
    uint8_t* indexK;
    int const* outCacheLoc;
    float const* kvQuantScale;
    int64_t dataPageStride, dataPlaneStride, dataHeadStride, dataTokenStride;
    int64_t scalePageStride, scalePlaneStride, scaleHeadStride;
    int64_t indexPageStride, numPages;
    int numTokens;
    float eps;
    __nv_bfloat16 const* qWeight;
    __nv_bfloat16 const* kWeight;
    __nv_bfloat16 const* indexQWeight;
    __nv_bfloat16 const* indexKWeight;
    float const* rotaryCosSin;
    int const* positionIds;
};

//! Per token: Gemma RMSNorm of every head but v with its weight and NeoX RoPE on the first 64 dims; FP8 q / index-q
//! out, K / V into the NVFP4 pool and index-K into its NVFP4 page at slot `outCacheLoc[t]`. The constant loads are
//! issued before the grid-dependency wait; `early` triggers the dependent grid on entry.
cudaError_t launchProducerNvfp4Idxk(ProducerNvfp4IdxkParams const& p, bool early, bool pdl, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
