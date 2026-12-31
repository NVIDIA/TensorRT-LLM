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
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! Operands of launchSparseDecodeLc8, field for field those of
//! cpp/tensorrt_llm/kernels/minimaxM31/sparseDecodeLc8Tp8.h.

struct SparseDecodeLc8Params
{
    uint8_t const* q; // e4m3 [T, 8, 128]
    int64_t q_tok, q_head;
    uint8_t const* k; // packed e2m1 [pages, 1, 128, 64]
    uint8_t const* v;
    int64_t k_blk, v_blk;
    uint8_t const* ksc; // e4m3 [pages, 1, 128, 8], token-major
    uint8_t const* vsc; // e4m3, 4x4 token-quad order
    int64_t ksc_blk, vsc_blk;
    float const* kgs;
    float const* vgs;
    int const* topk; // [T, 16] view (kv head 0)
    int64_t t_tok, t_k;
    int const* block_table;
    int64_t bt_stride;
    int const* seq_lens;
    int dql;
    float sm_scale;
    __nv_bfloat16* out; // [T, 1024]
    int64_t out_stride;
    uint8_t* q8;        // e4m3 [rows, num_sf_k_tiles * 128]
    uint8_t* sf;
    int num_sf_k_tiles;
};

//! The MiniMax-M3.1 TP8 LC8 sparse decode (NVFP4 K / V pages, 16 selected blocks per token, one 16-CTA cluster per
//! token): the library kernel's outputs bit for bit, with the cluster merge on per-owner mbarriers, the chunk weights
//! broadcast by shuffle, the K / V words loaded before use, and (`prewait`) the block-table row staged with cp.async
//! before the grid wait. `linear`: linear softmax; `mxfp8`: also write the MXFP8 copy of the output.
cudaError_t launchSparseDecodeLc8(SparseDecodeLc8Params const& prm, int numTokens, bool linear, bool mxfp8,
    bool prewait, bool pdl, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
