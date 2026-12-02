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
#include <cuda.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! Routed-MoE prefill GEMMs on the SM120 native E4M3 x E2M1 block-scaled MMA, ported from cz-inference-engine
//! main 04989526 (recipes/deepseek_v41/kernels/moe_fp4_native_ws.cu, moe_fp4_native_w2.cu). Operand layouts:
//! - activations: E4M3 codes [rows, K] + raw UE8M0 bytes [rows, K/32] (row-major, contiguous);
//! - weights: packed E2M1 (low nibble = even k) read by TMA through `CUtensorMap`s that live in GLOBAL memory
//!   (2-D maps over the stored weight rows, 16U4_ALIGN16B, SWIZZLE_128B, box {128 elements, BN rows}); expert e's
//!   weight row n is map row e * expertRows + n;
//! - weight scales: TRT-LLM's stored UE8M0 bytes, read in place: per expert one 128x4-swizzled block
//!   (torch.ops.trtllm.block_scale_interleave, kernels/quantization.cuh get_sf_out_offset_128x4) of
//!   expertRows x K/32 bytes, so expert e's block starts at scale + e * expertRows * (K / 32) and row n's 4-byte word
//!   of K step kt (k32 blocks 4 kt .. 4 kt + 3) at (n / 128) * 128 * (K / 32) + kt * 512 + (n % 32) * 16
//!   + ((n % 128) / 32) * 4 of it. The scale pointer of a row-slice operand points at its first row, which must
//!   start a 128-row tile (the binding checks expertRows % 128, N % 128 and the view's offset).
//! `expertRows` (rows between consecutive experts in storage) lets the w1 / w3 operands be row-slice views of a
//! fused [E, 2N, K/2] w3_w1 stack (expertRows = 2N); a contiguous [E, N, K/2] stack has expertRows = N.
constexpr int32_t kCzieMoeMxBM = 64;     //!< pair rows per tile of the device tile table
constexpr int32_t kCzieMoeMxBK = 128;    //!< K elements per pipeline stage
constexpr int32_t kCzieMoeMxW13BN = 64;  //!< w13: h columns per item (BN rows of w1 + BN rows of w3)
constexpr int32_t kCzieMoeMxW2BN = 128;  //!< w2: output columns per item

struct CzieMoeMxW13Params
{
    CUtensorMap const* tm1;   //!< w1 (gate) map, device memory, box rows kCzieMoeMxW13BN
    CUtensorMap const* tm3;   //!< w3 (up) map, device memory, box rows kCzieMoeMxW13BN
    uint8_t const* xq;        //!< E4M3 [T, K]
    uint8_t const* xs;        //!< UE8M0 [T, K/32]
    int32_t const* rows;      //!< [P] token of sorted pair p
    int32_t const* tiles;     //!< [3 * nTiles] (expert, row start, row end) at BM 64
    uint8_t const* s1;        //!< w1 scales, swizzled (see "weight scales" above)
    uint8_t const* s3;        //!< w3 scales, swizzled
    float const* wsel;        //!< [P] route weight of sorted pair p
    uint8_t* hq;              //!< out: E4M3 [P, N]
    uint8_t* hs;              //!< out: UE8M0 [P, N/32]
    float limit;              //!< SwiGLU clamp (applied when > 0)
    int32_t n;                //!< N (inter columns of w1 / w3)
    int32_t k;                //!< K (hidden)
    int32_t expertRows;       //!< rows per expert in the w1 / w3 / s1 / s3 storage (a multiple of 128)
    int64_t nTiles;
};

struct CzieMoeMxW2Params
{
    CUtensorMap const* tm;    //!< w2 map, device memory, box rows kCzieMoeMxW2BN
    uint8_t const* hq;        //!< E4M3 [P, K] (sorted pairs, contiguous rows)
    uint8_t const* hs;        //!< UE8M0 [P, K/32]
    int32_t const* tiles;     //!< [3 * nTiles] at BM 64
    uint8_t const* s2;        //!< w2 scales, swizzled
    float* out;               //!< FP32 [P, outStride]: block nb0 + j's columns at j * 128
    int32_t n;                //!< N (full hidden width of w2)
    int32_t k;                //!< K (inter)
    int32_t expertRows;       //!< rows per expert in the w2 / s2 storage (a multiple of 128)
    int32_t nb0;              //!< first N-block of the chunk
    int32_t nbc;              //!< N-blocks in the chunk
    int32_t outStride;        //!< row stride of out (elements)
    int32_t evict;            //!< cache-hint bits (1: partial store L2 evict_last, 4: W TMA L2 evict_first)
    int64_t nTiles;
};

//! hq/hs = 1x32-FP8 quant of bf16(wsel * swiglu(bf16(x W1^T), bf16(x W3^T))) over this rank's sorted pairs:
//! czie w13_ws_epi_kernel<64, 3, HAND, RCP> (persistent grid of `numCtas`, one producer warp, 8 consumer warps,
//! 4 epilogue warps). Requires N % 64 == 0, K % 128 == 0.
void invokeCzieMoeMxW13(CzieMoeMxW13Params const& params, int32_t numCtas, cudaStream_t stream);

//! One w2 chunk: out[p, j * 128 + c] = sum_k hq[p, k] * W2[e, (nb0 + j) * 128 + c, k] in FP32 (czie w2_ws_kernel
//! <128, 3, 8>, persistent grid of `numCtas`). Requires K % 128 == 0, (K / 32) % 4 == 0.
void invokeCzieMoeMxW2Chunk(CzieMoeMxW2Params const& params, int32_t numCtas, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
