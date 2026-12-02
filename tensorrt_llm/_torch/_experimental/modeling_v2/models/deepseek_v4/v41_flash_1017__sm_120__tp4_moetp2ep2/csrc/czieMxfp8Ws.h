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
#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! Dense MXFP8 GEMM on sm_120, persistent and warp-specialized, multi-problem, ported from cz-inference-engine main
//! 217fcdc4 (recipes/deepseek_v41/kernels/mxfp8_ws.cu, idea 761 / landing 430):
//!   out[M, N] BF16 = xq[M, K] E4M3 (1x32 UE8M0 scales, 128x4-swizzled) @ w[N, K]^T E4M3 (raw 32x32 UE8M0 scales).
//! Per element ONE FP32 chain from 0, K = 32 block-scaled MMAs in ascending k, BF16 RNE.
//! Operand maps (A / W loads, out stores) are host-encoded `CUtensorMap`s passed by value in the
//! __grid_constant__ params (no device memory; the TMAs use .shared::cta destinations).
constexpr int32_t kCzieMxfp8WsBM = 128;          //!< rows per tile
constexpr int32_t kCzieMxfp8WsMaxProblems = 8;   //!< problems per launch
constexpr int32_t kCzieMxfp8WsSfaChunkBytes = 512; //!< 128 rows x 4 k-blocks: one 128x4 swizzle chunk

struct CzieMxfp8WsProblem
{
    uint8_t const* sfa;  //!< swizzled activation scales (flat), chunk (mt * K/128 + c) * 512
    uint8_t const* sfb;  //!< raw weight scales [N/32, K/32] bytes, row stride sfb_ld
    __nv_bfloat16* out;  //!< [M, N], row stride ldo (elements)
    long long sfb_ld;
    long long ldo;
    int M, N, K, MT, tile0, pad;
};

struct CzieMxfp8WsParams
{
    CUtensorMap ma[kCzieMxfp8WsMaxProblems]; //!< A [M, K] bytes, box [128 rows, BK], SWIZZLE_{BK}B
    CUtensorMap mb[kCzieMxfp8WsMaxProblems]; //!< W [N, K] bytes, box [BN rows, BK], SWIZZLE_{BK}B
    CUtensorMap mo[kCzieMxfp8WsMaxProblems]; //!< out [M, N] BF16, box [128 rows, 64 cols], SWIZZLE_128B (epi only)
    CzieMxfp8WsProblem p[kCzieMxfp8WsMaxProblems];
    int np;
    int total; //!< tiles over all problems
};

//! Whether (bn, bk, stages, epi) is one of the instantiated configs: (128, 128, 3, 0) (served), (128, 64, 4, 1),
//! (128, 128, 2, 1), (256, 128, 2, 0).
bool czieMxfp8WsConfigSupported(int32_t bn, int32_t bk, int32_t stages, bool epi);

//! Launch over params.total tiles with min(numCtas, total) persistent CTAs (numCtas: the SM count by default).
void invokeCzieMxfp8Ws(
    CzieMxfp8WsParams const& params, int32_t bn, int32_t bk, int32_t stages, bool epi, int32_t numCtas,
    cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
