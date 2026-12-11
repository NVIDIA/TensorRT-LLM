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

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

//! One NVFP4 paged-KV sparse decode step on FlashInfer 0.7.5's persistent MSA decode programs (cake_msa_nvfp4_decode
//! cb6eb3a9 / f789cce3, fiMsaDecodeS{1,2}Bf16pSm107.cu) with E4M3 q in and the MXFP8 o_proj hand-off out: BF16 P in
//! the PV MMA, each softmax warp's anchor fixed at its first page pair's maximum (finite while the selection's largest
//! logit is < ~105 binades above it).
//! Geometry: head_dim 128, page 128, top-k 16, 16 q heads per KV head; one work item per (query row, KV head).

struct FiMsaDecodeParams
{
    uint8_t const* q;   //!< E4M3 [totalQ, numQHeads, 128], dense
    void const* k;      //!< packed E2M1 K [pages, numKvHeads, 128, 64] view (byte strides below)
    void const* v;      //!< packed E2M1 V, same view shape
    void const* kScale; //!< E4M3 block scales [pages, numKvHeads, 128, 8] (dense rows)
    void const* vScale; //!< E4M3 block scales (the 4x4-swizzled V layout), same view shape
    int64_t numPages;
    int64_t kTokenStride, kHeadStride, kPageStride;
    int64_t vTokenStride, vHeadStride, vPageStride;
    int64_t kScaleHeadStride, kScalePageStride;
    int64_t vScaleHeadStride, vScalePageStride;
    int const* blockTable;     //!< [batch, maxPages]
    int maxPages;
    int const* topk;           //!< [numKvHeads, totalQ, 16] block indices, -1 = none
    int const* seqLens;        //!< [batch]
    float const* kGlobalScale; //!< one float on the device
    float const* vGlobalScale; //!< one float on the device
    __nv_bfloat16* out;        //!< [totalQ, numQHeads * 128]
    uint8_t* q8;               //!< E4M3 hand-off rows [>= totalQ, numQHeads * 128], or nullptr
    uint8_t* sf;               //!< 128x4-swizzled UE8M0 scales of trtllm::mxfp8_quantize(out, true), or nullptr
    int numSfKTiles;           //!< hand-off row width / 128
    float smScale;
    int totalQ;
    int seqlenQ;
    int numQHeads;
    int numKvHeads;
    //! Release the PDL dependent at the program's start (griddepcontrol.launch_dependents); the dependent reads
    //! the outputs only after its own griddepcontrol.wait, so the outputs are the same either way.
    bool pdlTrigger;
    //! Launch with PDL behind the previous kernel of the stream (the top-k): the program runs its setup, then
    //! griddepcontrol.wait before it reads any predecessor output, so the outputs are the same either way.
    bool pdlLaunch;
};

//! The split factor FlashInfer's own policy picks for the step (cake_backend.split_factor, capped at the two programs
//! built here: 2 when every (item, split) CTA fits one wave and the block table holds at least 7 pages, else 1), or 0
//! when no built program takes it (more items than SMs: the last-round tail program is not built).
int fiMsaDecodeSplits(int totalQ, int numKvHeads, int maxPages, int smCount);

//! Launch the step with `splits` (1 or 2) on min(items * splits, smCount) CTAs; writes out (and q8 / sf when given).
cudaError_t launchFiMsaDecode(FiMsaDecodeParams const& p, int splits, int smCount, cudaStream_t stream);

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
