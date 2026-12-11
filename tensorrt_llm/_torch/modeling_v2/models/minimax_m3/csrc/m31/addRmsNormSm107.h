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
namespace minimaxM31
{

constexpr int kAddRmsNormHidden = 6144;

//! Operands of invokeAddRmsNorm; every tensor contiguous, input / residual / weight / replicas 16-byte aligned.
struct AddRmsNormParams
{
    __nv_bfloat16* input;        // [numRows, 6144]: the rows in, the normalized rows out
    __nv_bfloat16* residual;     // [numRows, 6144]: the residual in, bf16(input + residual) out; null: no residual
                                 // (RMSNORM_MXFP8: h = input, nothing written back to it, the rows go to `out`)
    __nv_bfloat16* out;          // [numRows, 6144]: the normalized rows when residual is null (input is left as is)
    __nv_bfloat16 const* weight; // [6144]
    uint64_t* q;                 // [numRows, 6144] E4M3 as words of 8 bytes, or null (no MXFP8 form)
    uint32_t* sfWords;           // the swizzled UE8M0 scales (mxfp8_rows.scale_bytes) as words; null with q
    __nv_bfloat16* replicas;     // [numRows, numReplicas * 6144], or null with numReplicas 0
    int numReplicas;
    int numRows;
    float eps;
    // NORM_L2PF: up to two byte ranges (the next GEMM's weight and weight scales, never written by this
    // kernel) that every CTA's threads split and pull into L2 with cp.async.bulk.prefetch.L2 before the PDL wait;
    // null / 0 = none.
    char const* prefetch0;
    uint64_t prefetch0Bytes;
    char const* prefetch1;
    uint64_t prefetch1Bytes;
    // NORM_LATE_TRIGGER: where the PDL dependents are released: 0 right after the wait (the default), 1 after this
    // CTA's last output store, 2 never (implicitly at grid completion). Outputs are unchanged (a dependent reads them
    // only after its own wait).
    int triggerAt = 0;
};

//! The MiniMax-M3.1 residual add + RMSNorm of BF16 rows of width 6144, bit for bit the served kernels
//! it replaces (cute_dsl_kernels add_rmsnorm_mxfp8 / add_rmsnorm_replicated / add_rmsnorm_replicated_mxfp8, and
//! FlashInfer's fused_add_rmsnorm for the plain form, q null and numReplicas 0). Per row: h = input + residual (fp32),
//! residual = bf16(h), input = bf16(h * rsqrt.approx(mean(h * h) + eps) * w), optionally its MXFP8 form (32-element
//! UE8M0 blocks, 128x4-swizzled scales, the last 128-row tile's padding rows zeroed) and numReplicas BF16 copies side
//! by side. The launch shape follows the launch table (4-CTA clusters up to 92 rows, 2-CTA up to 106, one CTA above);
//! numRows <= 65535. The MXFP8 forms need an sm_100+ arch- or family-specific build (sm_107a); elsewhere they trap.
//! PDL: waits on its predecessor and releases its dependents right after the wait (weights are read before it).
//! The prefetch ranges only warm L2 for the consumer GEMM: no output depends on them.
//! RMSNORM_MXFP8 (residual null, out set): the plain RMSNorm of input (h = input, the same sum-of-squares order),
//! out = bf16(h * rsqrt.approx(mean(h * h) + eps) * w) and its MXFP8 form: bit for bit FlashInfer's rmsnorm followed by
//! trtllm::mxfp8_quantize(out, swizzled) at width 6144; input is only read.
cudaError_t invokeAddRmsNorm(AddRmsNormParams const& params, bool pdl, cudaStream_t stream);

//! DEP_ROUTER_FOLD: the folded router's logits, written by the same launch from the partial products of the fold GEMM
//! (minimax_m3/router_fold.py): logits[r, e] = rstd_r * sum_{s < splits} sum_{t < terms} partials[s, r, t * experts +
//! e], the sums in that order, rstd the row's own (the value the normalized row is scaled by).
struct AddRmsNormFold
{
    float const* partials; // [splits, numRows, terms * experts] fp32, every element written before this launch
    float* logits;         // [numRows, experts] fp32
    int splits;
    int terms;
    int experts;
    //! NORM_FOLD_LATE_LOW: the route launch without the emit at 1..kAddRmsNormFoldLateLowLastRow rows sums the
    //! partials after its PDL wait (the caller joins the fold branch so that the wait orders them); FOLD_PLAIN_JOIN_MID
    //! sets it at NORM_FOLD_LATE_MID's rows (24..32) behind its plain join as well.
    bool lateLow = false;
};

//! NORM_FOLD_LATE_LOW's last row count (from 1); the model's gemm_provider.FOLD_LATE_LOW_ROWS must match it.
constexpr int kAddRmsNormFoldLateLowLastRow = 16;

//! invokeAddRmsNorm plus the folded router's logits (AddRmsNormFold). Every other output is bit for bit the plain
//! launch's. PDL as invokeAddRmsNorm: partials must come from work this launch fully depends on (not a PDL
//! predecessor).
cudaError_t invokeAddRmsNormFold(
    AddRmsNormParams const& params, AddRmsNormFold const& fold, bool pdl, cudaStream_t stream);

//! DEP_ROUTER_BOUNDARY: one MegaMoE stage (row r of the rows to stage row r) as noaux_tc_fp4_quantize_stage_out writes
//! it for the fold's logits and the normalized rows: the single-group noaux top-k ids and weights (sigmoid + bias, the
//! stock expert tier and weight form) in the first topk columns, -1 / 0 there on pad-mask rows and on every stage row
//! past numRows, and the NVFP4 form of the normalized BF16 rows (16-element blocks, global scale globalScale[0],
//! linear E4M3 block scales).
struct AddRmsNormRouteQuant
{
    float const* bias;        // [experts]
    float const* globalScale; // [>= 1]
    uint8_t const* padMask;   // [numRows] or null
    int32_t* topkIndices;     // [indexCapRows, >= topk]
    float* topkWeights;       // [weightCapRows, >= topk]
    uint32_t* fp4;            // [>= numRows, 6144 / 2 bytes] as words of 4 bytes
    uint8_t* sf;              // [>= numRows, 6144 / 16]
    int64_t indexStride;
    int64_t weightStride;
    int64_t fp4StrideWords;
    int64_t sfStride;
    int indexCapRows;
    int weightCapRows;
    int topk;
    double routedScalingFactor;
    bool fp32Weight; // noAuxTcRoutingWeight's weight form (the stock default), else the float expression
};

//! DEP_ROUTER_EMIT: the most ranks one launch sends to (one lane of warp 0 a peer).
constexpr int kAddRmsNormEmitMaxWorld = 32;

//! DEP_ROUTER_EMIT: the sends of the MegaMoE generation-phase token communication (the fenceless top-k exchange's
//! words and the pushers' payload), run by the route-quant norm for the rows it stages; the token communication that
//! follows publishes the payload once this launch completed. Every address is this rank's own view of a symmetric
//! buffer; rank r's copy is at that address plus peerOffset[r].
struct AddRmsNormEmit
{
    int64_t peerOffset[kAddRmsNormEmitMaxWorld];
    uint64_t* inbox; // this rank's slab of the word inbox (slot row * topk + k)
    uint32_t* act;   // this rank's E2M1 plane (rows of actRowWords words)
    uint8_t* sf;     // this rank's linear block-scale plane (rows of sfRowBytes bytes)
    int64_t actRowWords;
    int64_t sfRowBytes;
    int world;          // ranks (<= kAddRmsNormEmitMaxWorld)
    int expertsPerRank; // rank of expert e: e / expertsPerRank; e >= experts travels as experts (no rank)
    int capRows;        // the bucket's rows: rows numRows .. capRows - 1 send invalid words
    uint32_t tagWord;   // the present tag in bits 16-31 of a word
};

//! invokeAddRmsNormFold (every output bit for bit its own) that also writes rq's stage, bit for bit what
//! noaux_tc_fp4_quantize_stage_out writes for the logits and normalized rows this launch writes. Experts <= 256,
//! topk 1..32 (<= experts), no replicas, numRows <= both stage capacities. The cluster's CTA 0 routes the row.
cudaError_t invokeAddRmsNormFoldRoute(AddRmsNormParams const& params, AddRmsNormFold const& fold,
    AddRmsNormRouteQuant const& rq, bool pdl, cudaStream_t stream);

//! DEP_ROUTER_EMIT: invokeAddRmsNormFoldRoute (every output and the stage bit for bit its own) that also sends the
//! stage to the token communication's peers, as its fenceless exchange and pushers would: each row's topk ids as
//! tagged words (wire id, or experts when the id is not an expert) into every rank's inbox, invalid words for the
//! rows numRows .. capRows - 1, and the row's E2M1 and block scales into the planes of every rank its experts live on.
//! The dependent launch publishes the payload once this one completed. Every CTA of the row's cluster routes the row
//! (the same ids). Needs experts == world * expertsPerRank <= 65535, world <= 32.
cudaError_t invokeAddRmsNormFoldRouteEmit(AddRmsNormParams const& params, AddRmsNormFold const& fold,
    AddRmsNormRouteQuant const& rq, AddRmsNormEmit const& emit, bool pdl, cudaStream_t stream);

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
