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
#include <string>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31Sm103Dep
{

//! Element types of invokeDraftDecodeStats operands.
enum class DraftDecodeStatsDtype : int
{
    kBf16 = 0,
    kE4m3 = 1,
};

//! Operands of invokeDraftDecodeStats: those of FlashInfer's trtllm_paged_attention_decode for a paged HND K / V cache
//! with a shared page table, a uniform query length per request, no sinks, block scales, skip-softmax or sparsity.
//! Strides in elements.
struct DraftDecodeStatsParams
{
    void* out;              // [sumSeqQ, numQoHeads, headDim], query's strides
    void const* query;      // [sumSeqQ, numQoHeads, headDim]: strides qStrideTokens, qStrideHeads
    void const* keyCache;   // [pages, numKvHeads, pageSize, headDim]: strides kvStrideBatch, kvStrideHeads, ...Values
    void const* valueCache; // the same shape and strides as keyCache
    void* workspace;        // FlashInfer's trtllm-gen workspace (16-byte aligned)
    int64_t workspaceBytes;
    void* counters;         // the multi-CTA KV counters (zeroed at allocation)
    int64_t counterBytes;
    int const* blockTables; // [batch, maxNumBlocksPerSeq]
    int const* seqLens;     // [batch]
    DraftDecodeStatsDtype qDtype, kvDtype, oDtype;
    int64_t batch, maxQLen, maxKvLen, numPagesInMemPool, numQoHeads, numKvHeads, headDim, pageSize;
    int64_t qStrideTokens, qStrideHeads, kvStrideKeysValues, kvStrideHeads, kvStrideBatch, maxNumBlocksPerSeq;
    int64_t sumSeqQ, windowLeft, smCount, bf16qFp8kvTransformMode;
    double bmm1Scale, bmm2Scale;
    bool enablePdl;
};

//! FlashInfer's trtllm-gen causal decode (trtllm_paged_attention_decode with an LSE requested: the same runner, kernel
//! selection, cubins, launch configuration and workspace layout) writing out, but with the softmax stats left in the
//! workspace instead of turned into a log-sum-exp by a second kernel: on return the first sumSeqQ * numQoHeads float2
//! of the workspace hold the (max, sum) of row r = token * numQoHeads + head, from which FlashInfer's LSE kernel
//! computes log2(e) * max + lg2.approx.ftz(sum). The workspace base must be 16-byte aligned (the stats then start at
//! offset 0). Returns cudaErrorInvalidValue with *error set when FlashInfer's runner rejects the operands.
cudaError_t invokeDraftDecodeStats(DraftDecodeStatsParams const& params, cudaStream_t stream, std::string* error);

} // namespace minimaxM31Sm103Dep
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
