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
namespace minimaxM31Sm103Dep
{

//! Arguments of the decode producer: the packed [tokens, (Hq + 2 Hkv + Hidx + 1) * 128] BF16 QKV + index rows in,
//! FP8 q / index-q out, and the step's NVFP4 K / V (packed E2M1 data + E4M3 SF16 scales, V scales in the 4x4
//! token-quad order) and NVFP4 index-K (a 9216-byte page: E2M1 rows [128, 64] then E4M3 scales [128, 8]) written at
//! each token's cache slot.
struct DecodeProducerParams
{
    __nv_bfloat16 const* packed;
    __nv_fp8_e4m3* qOut;
    __nv_fp8_e4m3* iqOut;
    uint8_t* kvData;
    uint8_t* kvScale;
    uint8_t* indexK;
    int const* outLoc;
    float const* kvQuantScale;
    __nv_bfloat16 const* qW;
    __nv_bfloat16 const* kW;
    __nv_bfloat16 const* iqW;
    __nv_bfloat16 const* ikW;
    float const* rope;
    int const* pos;
    int64_t dataPageStride, dataPlaneStride, dataHeadStride, dataTokenStride;
    int64_t scalePageStride, scalePlaneStride, scaleHeadStride;
    int64_t indexPageStride, indexTokenStride, indexScaleOffset;
    int64_t numPages;
    int numTokens, numHeadsQ, numHeadsKV, numHeadsIndex, totalHeads;
    float eps;
};

//! Lanes per head slot the producer is built for: 32 (one head slot per warp, at most kDecodeProducerL32MaxRows rows)
//! and 16 (two head slots per warp, above).
constexpr int kDecodeProducerL32MaxRows = 64;

//! The MiniMax-M3 sparse horizontal producer for an NVFP4 main KV cache and an NVFP4 index-K cache, one head slot per
//! `lanes` lanes, `block` threads per CTA, launched as a programmatic dependent. Every CTA releases its dependent
//! right after its own grid-dependency wait.
cudaError_t invokeDecodeProducer(DecodeProducerParams const& params, int lanes, int block, cudaStream_t stream);

//! Load both lane variants' kernels (so no lazy module load happens inside a CUDA graph capture).
cudaError_t warmDecodeProducer();

} // namespace minimaxM31Sm103Dep
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
