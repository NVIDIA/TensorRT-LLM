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

inline constexpr int kHDim = 5120;
inline constexpr int kIPad = 640;
inline constexpr int kIValid = 576;
inline constexpr int kExperts = 128;
inline constexpr int kMaxRows = 40;
inline constexpr int kTopK = 3;
inline constexpr int kTileRows = 8;

struct Draft
{
    uint8_t const* x;           //!< E4M3 input activations.
    uint8_t const* xScale;      //!< UE8M0 scales per 32 input channels.
    uint8_t const* fc1;         //!< Packed gate and up weights.
    uint8_t const* fc1Scale;    //!< Block scales for FC1.
    uint8_t const* fc2;         //!< Packed down projection weights.
    uint8_t const* fc2Scale;    //!< Block scales for FC2.
    float const* clamp;         //!< Optional SwiGLU limit per local expert.
    int32_t const* ids;         //!< Global expert IDs in token-major order.
    int32_t* permutation;       //!< Route to padded row, null for a supplied table.
    int32_t* rowToToken;        //!< Padded row to input token.
    int32_t* experts;           //!< Local expert per tile.
    int32_t* limits;            //!< Exclusive live row limit per tile.
    int32_t* count;             //!< Number of live tiles on device.
    uint8_t* intermediate;      //!< FC1 E4M3 output in FC2 load order.
    uint8_t* intermediateScale; //!< FC1 UE8M0 output scales.
    void* output;               //!< Padded BF16 rows before finalization.
    int32_t rows;               //!< Input token count.
    int32_t offset;             //!< First global expert ID on this rank.
    int32_t local;              //!< Number of local experts.
    int32_t capacity;           //!< Upper bound on routing tiles.
    int32_t device;             //!< CUDA ordinal for tensor map caching.
    int32_t smCount;            //!< Multiprocessors visible to this device.
};

//! Run the tile-8 MXFP4 x MXFP8 expert pair. The caller owns all storage.
cudaError_t draftMoe(Draft const& p, cudaStream_t stream);
} // namespace kernels::sm103DraftMoe

TRTLLM_NAMESPACE_END
