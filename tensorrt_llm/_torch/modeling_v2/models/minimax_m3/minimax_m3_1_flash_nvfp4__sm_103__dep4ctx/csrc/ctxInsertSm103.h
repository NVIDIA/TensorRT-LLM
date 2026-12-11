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

// The context worker's token-centric NVFP4 QKV + indexer norm / RoPE / KV-insert producer.
#pragma once

#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdint>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

//! Head dimension, RoPE dimension and page size the producer is built for.
constexpr int kCtxInsertHeadDim = 128;
constexpr int kCtxInsertRotaryDim = 64;
constexpr int kCtxInsertPageSize = 128;
//! Tokens per CTA (one warp per token).
constexpr int kCtxInsertTokensPerCta = 8;

//! Arguments of the producer. packedInput is the bf16 [tokens, (Hq + 2 Hkv + Hidx + 1) * 128] five-way projection;
//! qOutput / indexQOutput are E4M3 [tokens, Hq | Hidx, 128]. The NVFP4 main cache is addressed through its strides in
//! bytes ([pages, 2, Hkv, 128, 64] packed E2M1), its E4M3 SF16 scales through scale strides ([pages, 2, Hkv, 128, 8]),
//! and the NVFP4 index-K cache as pages of 128 tokens x 64 bytes of E2M1 followed by 128 x 8 bytes of E4M3 scales.
struct CtxInsertParams
{
    void const* packedInput;
    void* qOutput;
    void* indexQOutput;
    uint8_t* kvDataCache;
    uint8_t* kvScaleCache;
    uint8_t* indexKCache;
    int const* outCacheLoc;
    float const* kvQuantScale;
    int64_t dataPageStride;
    int64_t dataPlaneStride;
    int64_t dataHeadStride;
    int64_t dataTokenStride;
    int64_t scalePageStride;
    int64_t scalePlaneStride;
    int64_t scaleHeadStride;
    int64_t indexPageStride;
    int64_t numPages;
    int numTokens;
    int numHeadsQ;
    int numHeadsKV;
    int numHeadsIndex;
    float eps;
    void const* qWeight;
    void const* kWeight;
    void const* indexQWeight;
    void const* indexKWeight;
    float const* rotaryCosSin;
    int const* positionIds;
};

//! One warp per token: the token's positions, slot, RoPE row and norm weights are loaded once and the heads of each
//! kind run back to back with four loads in flight. Outputs and every cache byte are those of the per-(token, head)
//! minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert op. With pdl the launch allows programmatic stream serialization
//! and the kernel waits on its predecessor before reading the packed input.
cudaError_t invokeCtxInsert(CtxInsertParams const& params, bool pdl, cudaStream_t stream);

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
