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
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

// The decode launch of the MiniMax-M3 NVFP4 QKV + indexer norm / RoPE / KV-insert producer.
//
// Same math, rounding order and cache bytes as trtllm::minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert with an NVFP4
// index-K: FP8 q and index-q, NVFP4 K/V data with E4M3 SF16 scales (V scales in the 4x4 token-quad order), NVFP4
// index-K pages of 72 bytes per token (64 data bytes, then 8 scale bytes per token at byte 8192 of the page). Slots
// below 0 or past the pool are skipped. Only the launch shape changes: L lanes own one head slot (L = 32 is the
// per-token producer's lane map, L = 16 halves the CTAs), and only launch constants are read before the PDL wait.
struct DecodeProducerParams
{
    void const* packed;     // BF16 [numTokens, totalHeads, 128]
    void* qOut;             // E4M3 [numTokens, numHeadsQ, 128]
    void* indexQOut;        // E4M3 [numTokens, numHeadsIndex, 128]
    uint8_t* kvData;        // [pages, 2, numHeadsKV, 128, 64]
    uint8_t* kvScale;       // [pages, 2, numHeadsKV, 128, 8]
    uint8_t* indexK;        // [pages, 1, 128, 72]
    int const* outCacheLoc; // [numTokens]
    float const* kvQuantScale;
    void const* qWeight;
    void const* kWeight;
    void const* indexQWeight;
    void const* indexKWeight;
    float const* rotaryCosSin; // [positions, 2, 32]
    int const* positionIds;    // [numTokens]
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
};

// Lanes per head slot this build carries.
constexpr int kDecodeProducerLanesWide = 32;
constexpr int kDecodeProducerLanesNarrow = 16;

// Launch with `lanes` (16 or 32) lanes per head slot and `block` threads per CTA (64, 128 or 256); `pdl` sets
// programmatic stream serialization. Returns the launch status.
cudaError_t launchDecodeProducer(
    DecodeProducerParams const& params, int lanes, int block, bool pdl, cudaStream_t stream);

// Loads every kernel variant of the producer, so no module loads at a first launch inside a graph capture.
cudaError_t warmDecodeProducer();

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
