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

// Host side of the Cake SM120 DeepSeek-V4.1 mixed-cache sparse-MLA decode, adapted from FlashInfer
// csrc/cake_dsv4/sm_120a/cake_sparse_mla_dsv41_mixed_binding.cu at d84335d8
// (https://github.com/flashinfer-ai/flashinfer, Apache-2.0); see cakeSparseMlaDsv41Mixed.cu.

#pragma once

#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! The decode bodies this target carries, all for 16 query heads (one 16-head tile per CTA).
enum class CakeDecodeBody : int32_t
{
    kMainDefault = 0,  //!< main (SWA) cache only, exact variant `default`
    kDualDefault = 1,  //!< main + compressed cache, exact variant `default`
    kDualSaPwLqEl = 2, //!< main + compressed cache, exact variant `sa+pw+lq+el` (power-of-two pages, split only)
};

constexpr int32_t kCakeHeads = 16;
constexpr int32_t kCakeHeadDim = 512;
constexpr int32_t kCakeMainBytesPerToken = 528;
constexpr int32_t kCakeExtraBytesPerToken = 288;
constexpr int32_t kCakeCandidatesPerChunk = 64;
constexpr int32_t kCakeMaxChunksPerBlock = 16;

//! One decode call. Both pools have one row per page (page_size 1): row r of the main pool starts at
//! kvCache + r * kvStrideBytes (512 E4M3 bytes then 16 UE8M0 group-32 scale bytes), row r of the compressed pool at
//! extraKvCache + r * extraStrideBytes (256 packed E2M1 bytes then 32 E4M3 group-16 scale bytes).
struct CakeSparseMlaDsv41MixedParams
{
    __nv_bfloat16 const* q; //!< [tokens, 16, 512]
    uint8_t const* kvCache;
    int64_t kvStrideBytes;
    int32_t const* indices; //!< [tokens, topk], -1 masks a slot
    int32_t topk;
    uint8_t const* extraKvCache; //!< nullptr for kMainDefault
    int64_t extraStrideBytes;
    int32_t const* extraIndices; //!< [tokens, extraTopk]; nullptr for kMainDefault
    int32_t extraTopk;
    float const* attnSink; //!< [16] fp32
    __nv_bfloat16* output; //!< [tokens, 16, 512]
    float* outLse;         //!< [tokens, 16], base-2
    float* midOut;         //!< fp32 [tokens, 16, scratchSplits, 512] when numSplits > 1
    float* midLse;         //!< fp32 [tokens, 16, scratchSplits] when numSplits > 1
    int32_t scratchSplits; //!< size(2) of midOut / midLse
    int32_t tokens;
    CakeDecodeBody body;
    int32_t chunksPerBlock; //!< numSplits = ceil(chunks / chunksPerBlock) CTAs per token along gridDim.z
    float smScale;
    bool pdl;               //!< launch the split merge with the PDL attribute
    bool mergeTriggerFirst; //!< the merge triggers its dependents before its griddepcontrol.wait
    bool bodyTriggerEntry;  //!< the decode body triggers its dependents on entry
};

//! Candidate chunks of one token: ceil(topk / 64) + ceil(extraTopk / 64).
int32_t cakeSparseMlaDsv41MixedNumChunks(int32_t topk, int32_t extraTopk);

//! Split CTAs per token for `chunksPerBlock`: ceil(chunks / chunksPerBlock).
int32_t cakeSparseMlaDsv41MixedNumSplits(int32_t topk, int32_t extraTopk, int32_t chunksPerBlock);

//! Launch the decode body and, with more than one split, the fp32 split merge. One split writes `output` / `outLse`
//! directly. The caller validates the operands.
void invokeCakeSparseMlaDsv41MixedDecode(CakeSparseMlaDsv41MixedParams const& params, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
