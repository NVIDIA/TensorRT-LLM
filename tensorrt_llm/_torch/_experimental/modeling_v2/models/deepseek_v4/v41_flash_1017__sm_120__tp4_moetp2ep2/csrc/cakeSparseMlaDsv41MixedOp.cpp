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

// The operand checks are adapted from FlashInfer csrc/cake_dsv4/sm_120a/cake_sparse_mla_dsv41_mixed_binding.cu at
// d84335d8 (https://github.com/flashinfer-ai/flashinfer, Apache-2.0; Copyright (c) 2026 by FlashInfer team), whose
// tvm-ffi entry this torch op replaces for this target's calls (see cakeSparseMlaDsv41Mixed.cu).

#include "deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/cakeSparseMlaDsv41Mixed.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <optional>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

using TRTLLM_MV2_NS::kernels::CakeDecodeBody;

bool aligned(torch::Tensor const& t, int64_t bytes)
{
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
}

void checkDevice(torch::Tensor const& t, char const* name, torch::Device device, int64_t alignment)
{
    TORCH_CHECK(t.is_cuda() && t.device() == device, name, " must be on the same CUDA device as q");
    TORCH_CHECK(aligned(t, alignment), name, " must be ", alignment, "-byte aligned");
}

//! A [rows, >= rowBytes] uint8 pool, one row per page: unit byte stride, 16-byte aligned rows.
void checkPool(torch::Tensor const& t, char const* name, int64_t rowBytes, torch::Device device)
{
    checkDevice(t, name, device, 16);
    TORCH_CHECK(t.scalar_type() == at::kByte && t.dim() == 2 && t.size(0) >= 1 && t.size(1) >= rowBytes
            && t.stride(1) == 1 && t.stride(0) >= rowBytes && t.stride(0) % 16 == 0 && t.size(0) < (int64_t{1} << 31),
        name, " must be a uint8 [rows, >= ", rowBytes, "] pool with unit byte stride and 16-byte aligned rows");
}

void checkIndices(torch::Tensor const& t, char const* name, int64_t tokens, torch::Device device)
{
    checkDevice(t, name, device, 4);
    TORCH_CHECK(
        t.scalar_type() == at::kInt && t.dim() == 2 && t.size(0) == tokens && t.size(1) >= 1 && t.is_contiguous(), name,
        " must be a contiguous int32 [", tokens, ", topk] tensor with topk >= 1");
}

} // namespace

//! Cake SM120 DeepSeek-V4.1 mixed-cache sparse-MLA decode for 16 query heads:
//! output[t, h] = sink-gated softmax(q[t, h] K^T * sm_scale) V over the `indices` rows of the FP8 main (SWA) pool and,
//! for the dual bodies, the `extra_indices` rows of the FP4 compressed pool; out_lse is the base-2 log-sum-exp.
//!
//! @param q BF16 [T, 16, 512] contiguous.
//! @param kvCache uint8 [rows, >= 528] main pool (512 E4M3 + 16 UE8M0 scale bytes per row).
//! @param indices int32 [T, topk] main rows, -1 masks a slot.
//! @param extraKvCache uint8 [rows, >= 288] compressed pool (256 E2M1 + 32 E4M3 scale bytes per row); dual only.
//! @param extraIndices int32 [T, extra_topk] compressed rows, -1 masks a slot; dual only.
//! @param attnSink fp32 [>= 16] attention sink per head.
//! @param output BF16 [T, 16, 512] (written).
//! @param outLse fp32 [T, 16] (written).
//! @param midOut fp32 [T, 16, S >= num_splits, 512] split partials; required when num_splits > 1.
//! @param midLse fp32 [T, 16, S] split LSEs; required when num_splits > 1.
//! @param decodeBody 0 = main-only `default`, 1 = dual `default`, 2 = dual `sa+pw+lq+el` (split calls only).
//! @param chunksPerBlock 64-candidate chunks per CTA, in [1, 16]; num_splits = ceil(chunks / chunks_per_block).
//! @param pdl Launch the split merge with the Programmatic Dependent Launch attribute (and TRTLLM_ENABLE_PDL).
//! @param mergeTriggerFirst The merge triggers its dependents before waiting for the decode grid.
//! @param bodyTriggerEntry The decode body triggers its dependents on entry.
void cakeSparseMlaDsv41MixedDecode(torch::Tensor const& q, torch::Tensor const& kvCache, torch::Tensor const& indices,
    std::optional<torch::Tensor> const& extraKvCache, std::optional<torch::Tensor> const& extraIndices,
    torch::Tensor const& attnSink, torch::Tensor const& output, torch::Tensor const& outLse,
    std::optional<torch::Tensor> const& midOut, std::optional<torch::Tensor> const& midLse, int64_t decodeBody,
    int64_t chunksPerBlock, double smScale, bool pdl, bool mergeTriggerFirst, bool bodyTriggerEntry)
{
    namespace k = TRTLLM_MV2_NS::kernels;
    int const sm = tensorrt_llm::common::getSMVersion();
    TORCH_CHECK(sm == 120, "cake_sparse_mla_dsv41_mixed_decode requires SM120, got SM", sm);
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(1) == k::kCakeHeads
            && q.size(2) == k::kCakeHeadDim && q.is_contiguous(),
        "q must be a contiguous bf16 CUDA [tokens, ", k::kCakeHeads, ", ", k::kCakeHeadDim, "] tensor");
    torch::Device const device = q.device();
    checkDevice(q, "q", device, 16);
    int64_t const tokens = q.size(0);
    TORCH_CHECK(decodeBody >= 0 && decodeBody <= 2, "decode_body must be 0, 1 or 2, got ", decodeBody);
    auto const body = static_cast<CakeDecodeBody>(decodeBody);
    bool const dual = body != CakeDecodeBody::kMainDefault;
    TORCH_CHECK(extraKvCache.has_value() == dual && extraIndices.has_value() == dual, "decode_body ", decodeBody,
        (dual ? " needs" : " takes no"), " extra_kv_cache and extra_indices");

    TORCH_CHECK(output.scalar_type() == at::kBFloat16 && output.sizes() == q.sizes() && output.is_contiguous(),
        "output must be a contiguous bf16 tensor shaped like q");
    checkDevice(output, "output", device, 16);
    TORCH_CHECK(outLse.scalar_type() == at::kFloat && outLse.dim() == 2 && outLse.size(0) == tokens
            && outLse.size(1) == k::kCakeHeads && outLse.is_contiguous(),
        "out_lse must be a contiguous fp32 [", tokens, ", ", k::kCakeHeads, "] tensor");
    checkDevice(outLse, "out_lse", device, 4);
    checkPool(kvCache, "kv_cache", k::kCakeMainBytesPerToken, device);
    checkIndices(indices, "indices", tokens, device);
    int64_t extraTopk = 0;
    if (dual)
    {
        checkPool(*extraKvCache, "extra_kv_cache", k::kCakeExtraBytesPerToken, device);
        checkIndices(*extraIndices, "extra_indices", tokens, device);
        extraTopk = extraIndices->size(1);
    }
    TORCH_CHECK(attnSink.scalar_type() == at::kFloat && attnSink.dim() == 1 && attnSink.size(0) >= k::kCakeHeads
            && attnSink.is_contiguous(),
        "attn_sink must be a contiguous fp32 tensor with at least ", k::kCakeHeads, " entries");
    checkDevice(attnSink, "attn_sink", device, 4);
    TORCH_CHECK(chunksPerBlock >= 1 && chunksPerBlock <= k::kCakeMaxChunksPerBlock, "chunks_per_block must be in [1, ",
        k::kCakeMaxChunksPerBlock, "], got ", chunksPerBlock);
    int64_t const topk = indices.size(1);
    int32_t const numSplits = k::cakeSparseMlaDsv41MixedNumSplits(
        static_cast<int32_t>(topk), static_cast<int32_t>(extraTopk), static_cast<int32_t>(chunksPerBlock));

    float* midOutPtr = nullptr;
    float* midLsePtr = nullptr;
    int64_t scratchSplits = 1;
    if (numSplits > 1)
    {
        TORCH_CHECK(midOut.has_value() && midLse.has_value(), "num_splits = ", numSplits,
            " > 1 requires caller-owned mid_out / mid_lse scratch");
        torch::Tensor const& mo = *midOut;
        torch::Tensor const& ml = *midLse;
        TORCH_CHECK(mo.scalar_type() == at::kFloat && mo.dim() == 4 && mo.size(0) == tokens
                && mo.size(1) == k::kCakeHeads && mo.size(2) >= numSplits && mo.size(3) == k::kCakeHeadDim
                && mo.is_contiguous(),
            "mid_out must be a contiguous fp32 [", tokens, ", ", k::kCakeHeads, ", >= ", numSplits, ", ",
            k::kCakeHeadDim, "] tensor");
        checkDevice(mo, "mid_out", device, 16);
        TORCH_CHECK(ml.scalar_type() == at::kFloat && ml.dim() == 3 && ml.size(0) == tokens
                && ml.size(1) == k::kCakeHeads && ml.size(2) == mo.size(2) && ml.is_contiguous(),
            "mid_lse must be a contiguous fp32 [", tokens, ", ", k::kCakeHeads, ", ", mo.size(2), "] tensor");
        checkDevice(ml, "mid_lse", device, 4);
        midOutPtr = mo.data_ptr<float>();
        midLsePtr = ml.data_ptr<float>();
        scratchSplits = mo.size(2);
    }
    else
    {
        // Only the fp32-partials instantiation of the `sa+pw+lq+el` body is built.
        TORCH_CHECK(body != CakeDecodeBody::kDualSaPwLqEl,
            "decode_body 2 (sa+pw+lq+el) serves split calls only; this call has one split");
    }
    if (tokens == 0)
    {
        return;
    }

    k::CakeSparseMlaDsv41MixedParams params{};
    params.q = reinterpret_cast<__nv_bfloat16 const*>(q.data_ptr());
    params.kvCache = kvCache.data_ptr<uint8_t>();
    params.kvStrideBytes = kvCache.stride(0);
    params.indices = indices.data_ptr<int32_t>();
    params.topk = static_cast<int32_t>(topk);
    params.extraKvCache = dual ? extraKvCache->data_ptr<uint8_t>() : nullptr;
    params.extraStrideBytes = dual ? extraKvCache->stride(0) : 0;
    params.extraIndices = dual ? extraIndices->data_ptr<int32_t>() : nullptr;
    params.extraTopk = static_cast<int32_t>(extraTopk);
    params.attnSink = attnSink.data_ptr<float>();
    params.output = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
    params.outLse = outLse.data_ptr<float>();
    params.midOut = midOutPtr;
    params.midLse = midLsePtr;
    params.scratchSplits = static_cast<int32_t>(scratchSplits);
    params.tokens = static_cast<int32_t>(tokens);
    params.body = body;
    params.chunksPerBlock = static_cast<int32_t>(chunksPerBlock);
    params.smScale = static_cast<float>(smScale);
    params.pdl = pdl && tensorrt_llm::common::getEnvEnablePDL();
    params.mergeTriggerFirst = mergeTriggerFirst;
    params.bodyTriggerEntry = bodyTriggerEntry;
    c10::cuda::CUDAGuard const deviceGuard{device};
    k::invokeCakeSparseMlaDsv41MixedDecode(params, at::cuda::getCurrentCUDAStream(device.index()));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "cake_sparse_mla_dsv41_mixed_decode(Tensor q, Tensor kv_cache, Tensor indices, Tensor? extra_kv_cache, "
        "Tensor? extra_indices, Tensor attn_sink, Tensor(a!) output, Tensor(b!) out_lse, Tensor(c!)? mid_out, "
        "Tensor(d!)? mid_lse, int decode_body, int chunks_per_block, float sm_scale, bool pdl, "
        "bool merge_trigger_first, bool body_trigger_entry) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("cake_sparse_mla_dsv41_mixed_decode", &TRTLLM_MV2_NS::torch_ext::cakeSparseMlaDsv41MixedDecode);
}
