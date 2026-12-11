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

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

//! FUSED_VERIFY: the speculative verify of a decode step (target softmax at the row temperature, deterministic top-p
//! renorm, chain speculative sampling against slot-indexed draft rows) straight from the target logits, without
//! materializing the [rows, vocab] probabilities. Bitwise the chain the sampler runs otherwise:
//!   softmaxMc (FlashInfer softmax Path A, Map then Reduce) -> toppRenormDetV3 (FlashInfer's deterministic
//!   top_p_renorm_probs, every row through the radix passes) -> padding rows set to uniformProb ->
//!   chainSpecSamplingMcFi (FlashInfer's deterministic chain_speculative_sampling, slot-indexed draft rows).
//! The launches (each after the first a programmatic dependent of the one before):
//!   1. Map: FlashInfer's per-slice (max, denominator) partials (softmaxMc's Map kernel), and in the last CTA of each
//!      row the Reduce prologue (the row max and 1 / denominator, softmaxMc's code);
//!   2. Hist: every element's probability, exp(x / T - max) x (1 / denominator) with softmaxMc's instructions, binned
//!      into the row's pass-0 integer histogram of the top-p radix select (count and mantissa sum per bucket, packed
//!      in one 64-bit word; integer adds, so order-free), and listed when >= 2^-15. BF16 logits are counted per
//!      16-bit pattern instead and the histogram is built from the distinct patterns (the same integers); the row's
//!      last Hist CTA then runs Select A;
//!   3. Select A (one CTA per row): FlashInfer's pass selections on those integer histograms; a row whose pass-0
//!      threshold bucket lies at or above 2^-15 runs passes 1 and 2 on its list, the threshold, then FlashInfer's 1024
//!      chain sums of the kept probabilities (chain c = the kept values at indices c, c + 1024, ... in ascending
//!      order) reduced by the same cub block sum, so the same renorm factor. Other rows are queued for Select B:
//!      clusters that split the passes (over the row, or over a BF16 row's distinct patterns) and the chain sums.
//!      Select B does not wait for the Hist / Select A grid: one cluster per row computes the row's chain values as
//!      soon as the row's Hist is past the Map and finishes the row once its Select A hands it over (unless
//!      kFusedVerifyKeepSelectBQueue: clusters take the queue slots in turn and start each row as its Select A
//!      publishes it; unless kFusedVerifyKeepSelectBWait);
//!   4. Chain: chainSpecSamplingMcFi's kernel with every target probability computed in place as (p >= threshold ?
//!      p x norm : 0) (uniformProb on padding requests), so the same acceptance draws, residual sums and tokens.
//! Compiled with --use_fast_math, as the three kernels it replaces.
//!
//! Contract: rows = batch x (numDraft + 1) <= kFusedVerifyMaxRows; vocab % 4 == 0, 24576 <= vocab <=
//! kFusedVerifyMaxVocab; logits BF16 or FP32 with a unit inner stride and a row stride ld % 4 == 0 (16-byte aligned
//! rows for FP32, 8-byte for BF16); numDraft <= 32; slot rows with strides divisible by 4; chainCtas a power of two <=
//! 32; 1 <= histCtas <= 64. Workspace: fusedVerifyWorkspaceBytes(rows, vocab, batch) bytes, 16-byte aligned,
//! ZERO-initialized once and then reused as is (every launch leaves it ready for the next; CUDA-graph safe). Launches
//! that share it must be stream-ordered.
struct FusedVerifyParams
{
    void const* logits = nullptr;
    bool logitsBf16 = true;
    int64_t ld = 0;
    //! [rows] temperature and top-p of each target row.
    float const* temperature = nullptr;
    float const* topP = nullptr;
    //! [batch, numDraft] draft tokens.
    int32_t const* draftTokenIds = nullptr;
    //! Draft probabilities: row i of request b at draftBuf + slotIds[b] * slotStride + i * posStride.
    float const* draftBuf = nullptr;
    int64_t const* slotIds = nullptr;
    int64_t slotStride = 0;
    int64_t posStride = 0;
    //! Padding requests carry slotIds[b] == dummySlot (dummySlot < 0: none); their target rows are uniformProb.
    int64_t dummySlot = -1;
    float uniformProb = 0.0f;
    //! [batch] Philox seed / offset, one entry per request (as the chain kernel reads them).
    int64_t const* seed = nullptr;
    int64_t const* offset = nullptr;
    //! [batch, numDraft + 1] tokens (accepted drafts, the corrected or bonus token, then -1) and [batch] counts.
    int32_t* outputTokenIds = nullptr;
    int32_t* outputNumTokens = nullptr;
    //! Optional [rows, vocab] FP32: the renormalized target probabilities the chain reads (oracle only).
    float* debugProbs = nullptr;
    int32_t batch = 0;
    int32_t numDraft = 0;
    int32_t vocab = 0;
};

constexpr int kFusedVerifyMaxRows = 128;
constexpr int kFusedVerifyMaxVocab = 64 * 4096;

//! Workspace bytes for rows x vocab and batch requests.
size_t fusedVerifyWorkspaceBytes(int rows, int vocab, int batch);

//! invokeFusedVerify `keep` bits: each restores the earlier form of one exact stage (the same results).
constexpr int kFusedVerifyKeepSelectBWait = 1; //!< Select B waits for the whole Hist / Select A grid
constexpr int kFusedVerifyKeepMapK4 = 2;       //!< the Map takes 4 slices per CTA at 57..64 rows too (else 2)
constexpr int kFusedVerifyKeepChainPre = 4;    //!< the Chain draws and reads the draft-token logits after the wait
constexpr int kFusedVerifyKeepChainTail = 8;   //!< the Chain's last CTA scans the tiles on one thread
constexpr int kFusedVerifyKeepListSmem = 16;   //!< Select A reads the row's list from global memory on every pass
constexpr int kFusedVerifyKeepKeyList8K = 32;  //!< a row's BF16 pattern list holds 8192 entries (else 32768)
constexpr int kFusedVerifyKeepCountLate = 64; //!< the BF16 patterns are counted after the wait on the Map (else before)
//! The radix selections' scans as FlashInfer's last-block form (thread 0 over shared memory after four block barriers);
//! otherwise each pass's warp sums come straight from the computed bucket values, the block sum only on pass 0, and
//! both scans run on registers (the same values, adds and comparisons).
constexpr int kFusedVerifyKeepSelScan = 256;
//! BF16 calls feed the rows off the list path to a queue of kSelHeavyClusters clusters; otherwise one cluster per row
//! computes its row's chain values while the row's selection runs and finishes the row once it is handed over.
constexpr int kFusedVerifyKeepSelectBQueue = 512;

cudaError_t invokeFusedVerify(
    FusedVerifyParams const& params, void* workspace, int histCtas, int chainCtas, int keep, cudaStream_t stream);

//! Microbenchmark entry: the launches of invokeFusedVerify up to and including stage `lastStage` (1 Map, 2 Hist,
//! 3 Select, 4 Chain), with variant bits (bit 0: Hist groups lanes by bucket with match_any; bit 1: plain launches
//! instead of programmatic dependents; bits 4..7: Map slices per CTA 1 / 2 / 4 / 8, 0 = invokeFusedVerify's choice;
//! bit 8: every row's Select on one CTA; bit 9: BF16 logits binned per element with a Select A launch; bit 10: rows off
//! the list path take passes 1 and 2 in Select B; bit 11: one Map block reduction per iteration; bits 12..19: Select B
//! clusters, 0 = invokeFusedVerify's choice; bits 20..23: BF16 pattern Hist CTAs per row, 0 = histCtas; bit 25: BF16
//! patterns counted before the wait on the Map; bit 26: kFusedVerifyKeepChainPre; bit 27: kFusedVerifyKeepSelectBWait;
//! bit 28: kFusedVerifyKeepChainTail; bit 29: kFusedVerifyKeepMapK4; bit 30: kFusedVerifyKeepListSmem; bit 31:
//! kFusedVerifyKeepKeyList8K; bit 3: kFusedVerifyKeepSelScan).
//! Every variant writes the same bits. Bit 24 (timing only, no results): the BF16 pattern Hist without Select A.
//! A launch that stops before stage 3, or with bit 24, leaves the workspace not ready for the next launch.
cudaError_t invokeFusedVerifyStages(FusedVerifyParams const& params, void* workspace, int histCtas, int chainCtas,
    int lastStage, int variant, cudaStream_t stream);

//! invokeFusedVerifyStages with a second variant word (bit 0: Select A runs every pass even when the entries under the
//! prefix hold one value; bit 1: the pattern passes bin pass 2 from every recorded pair; bit 2: the queue-fed Select
//! B).
cudaError_t invokeFusedVerifyStages2(FusedVerifyParams const& params, void* workspace, int histCtas, int chainCtas,
    int lastStage, int histVariant, int variant2, cudaStream_t stream);

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
