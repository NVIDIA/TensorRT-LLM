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

#include "minimax_m3/csrc/m31/dsparkDrafterInputsSm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>
#include <optional>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

bool isIndex(torch::Tensor const& t)
{
    return t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kInt64;
}

//! The shared input / output checks of both ops; returns n.
int64_t checkInputs(torch::Tensor const& accepted, torch::Tensor const& nacc, torch::Tensor const& slots,
    torch::Tensor const& ctxLen, torch::Tensor const& table, torch::Tensor const& maskRow, torch::Tensor const& bonus,
    torch::Tensor const& qpos, torch::Tensor const& cpos, torch::Tensor const& noise, char const* op)
{
    int64_t const n = nacc.size(0);
    TORCH_CHECK(accepted.is_cuda() && isIndex(accepted) && accepted.dim() == 2 && accepted.size(0) == n
            && accepted.stride(1) == 1,
        op, ": accepted must be int32 / int64 [n, *] with unit column stride");
    TORCH_CHECK(nacc.is_cuda() && isIndex(nacc) && nacc.dim() == 1 && nacc.is_contiguous(), op,
        ": num_accepted must be a contiguous int32 / int64 [n] CUDA tensor");
    TORCH_CHECK(slots.scalar_type() == torch::kInt64 && slots.dim() == 1 && slots.size(0) == n && slots.is_contiguous(),
        op, ": slots must be a contiguous int64 [n] tensor");
    TORCH_CHECK(ctxLen.scalar_type() == torch::kInt64 && ctxLen.dim() == 1 && ctxLen.is_contiguous(), op,
        ": ctx_len must be a contiguous int64 1-D tensor");
    TORCH_CHECK(table.is_cuda() && table.dim() == 2 && table.is_contiguous(), op, ": table must be contiguous 2-D");
    int64_t const hidden = table.size(1);
    TORCH_CHECK(maskRow.scalar_type() == table.scalar_type() && maskRow.dim() == 1 && maskRow.size(0) == hidden
            && maskRow.is_contiguous(),
        op, ": mask_row must be a contiguous [hidden] tensor of the table's dtype");
    TORCH_CHECK(bonus.scalar_type() == torch::kInt64 && bonus.is_contiguous() && bonus.numel() >= n, op,
        ": bonus must be a contiguous int64 [n] tensor");
    TORCH_CHECK(qpos.scalar_type() == torch::kInt64 && qpos.is_contiguous() && qpos.dim() == 2 && qpos.size(0) == n, op,
        ": query positions must be a contiguous int64 [n, block] tensor");
    TORCH_CHECK(cpos.scalar_type() == torch::kInt64 && cpos.is_contiguous() && cpos.dim() == 2 && cpos.size(0) == n, op,
        ": ctx positions must be a contiguous int64 [n, tokens] tensor");
    TORCH_CHECK(noise.scalar_type() == table.scalar_type() && noise.is_contiguous() && noise.dim() == 3
            && noise.size(0) == n && noise.size(1) == qpos.size(1) && noise.size(2) == hidden,
        op, ": noise must be a contiguous [n, block, hidden] tensor of the table's dtype");
    TORCH_CHECK(qpos.size(1) >= 1 && cpos.size(1) >= 1 && n <= std::numeric_limits<int32_t>::max()
            && qpos.size(1) <= std::numeric_limits<int32_t>::max()
            && cpos.size(1) <= std::numeric_limits<int32_t>::max(),
        op, ": invalid sizes");
    return n;
}

} // namespace

//! ops/dspark/dspark_drafter_inputs.drafter_inputs: bonus / qpos / cpos / noise written in place.
void minimaxM31DsparkDrafterInputs(torch::Tensor const& accepted, torch::Tensor const& nacc, torch::Tensor const& slots,
    torch::Tensor const& ctxLen, int64_t maxCtx, torch::Tensor const& table, torch::Tensor const& maskRow,
    torch::Tensor& bonus, torch::Tensor& qpos, torch::Tensor& cpos, torch::Tensor& noise)
{
    char const* op = "minimax_m31_dspark_drafter_inputs";
    int64_t const n = checkInputs(accepted, nacc, slots, ctxLen, table, maskRow, bonus, qpos, cpos, noise, op);
    if (n == 0)
        return;
    at::cuda::CUDAGuard const guard(table.device());
    TRTLLM_MV2_NS::kernels::minimaxM31::invokeDsparkDrafterInputs(accepted.data_ptr(),
        accepted.scalar_type() == torch::kInt64, accepted.stride(0), nacc.data_ptr(),
        nacc.scalar_type() == torch::kInt64, slots.data_ptr<int64_t>(), ctxLen.data_ptr<int64_t>(), maxCtx,
        table.data_ptr(), maskRow.data_ptr(), bonus.data_ptr<int64_t>(), qpos.data_ptr<int64_t>(),
        cpos.data_ptr<int64_t>(), noise.data_ptr(), table.size(1) * table.element_size(), table.size(0),
        static_cast<int32_t>(n), static_cast<int32_t>(qpos.size(1)), static_cast<int32_t>(cpos.size(1)),
        at::cuda::getCurrentCUDAStream(table.get_device()));
}

//! drafter_inputs_and_refresh: + tables[:n] / counts[:n] from src = offsets[pool_idx, :n, 0] (int32 / int64, any
//! strides), in the same launch.
void minimaxM31DsparkDrafterInputsRefresh(torch::Tensor const& accepted, torch::Tensor const& nacc,
    torch::Tensor const& slots, torch::Tensor const& ctxLen, int64_t maxCtx, torch::Tensor const& table,
    torch::Tensor const& maskRow, torch::Tensor& bonus, torch::Tensor& qpos, torch::Tensor& cpos, torch::Tensor& noise,
    torch::Tensor const& src, int64_t divisor, torch::Tensor& tables, torch::Tensor& counts)
{
    char const* op = "minimax_m31_dspark_drafter_inputs_refresh";
    int64_t const n = checkInputs(accepted, nacc, slots, ctxLen, table, maskRow, bonus, qpos, cpos, noise, op);
    TORCH_CHECK(n >= 1, op, ": needs at least one request");
    TORCH_CHECK(src.is_cuda() && isIndex(src) && src.dim() == 2 && src.size(0) == n, op,
        ": offsets rows must be an int32 / int64 [n, width] CUDA tensor");
    TORCH_CHECK(tables.scalar_type() == torch::kInt32 && tables.dim() == 2 && tables.stride(1) == 1
            && tables.size(0) >= n && tables.size(1) == src.size(1),
        op, ": tables must be int32 [>= n, width] with unit column stride");
    TORCH_CHECK(
        counts.scalar_type() == torch::kInt64 && counts.dim() == 1 && counts.is_contiguous() && counts.size(0) >= n, op,
        ": counts must be a contiguous int64 [>= n] tensor");
    TORCH_CHECK(divisor >= 1 && src.size(1) <= std::numeric_limits<int32_t>::max(), op, ": invalid divisor / width");
    at::cuda::CUDAGuard const guard(table.device());
    TRTLLM_MV2_NS::kernels::minimaxM31::invokeDsparkDrafterInputsRefresh(accepted.data_ptr(),
        accepted.scalar_type() == torch::kInt64, accepted.stride(0), nacc.data_ptr(),
        nacc.scalar_type() == torch::kInt64, slots.data_ptr<int64_t>(), ctxLen.data_ptr<int64_t>(), maxCtx,
        table.data_ptr(), maskRow.data_ptr(), bonus.data_ptr<int64_t>(), qpos.data_ptr<int64_t>(),
        cpos.data_ptr<int64_t>(), noise.data_ptr(), table.size(1) * table.element_size(), table.size(0),
        static_cast<int32_t>(n), static_cast<int32_t>(qpos.size(1)), static_cast<int32_t>(cpos.size(1)), src.data_ptr(),
        src.scalar_type() == torch::kInt64, src.stride(0), src.stride(1), tables.data_ptr<int32_t>(), tables.stride(0),
        counts.data_ptr<int64_t>(), static_cast<int32_t>(src.size(1)), divisor,
        at::cuda::getCurrentCUDAStream(table.get_device()));
}

//! drafter_inputs_bookkeep: the step's stored-context length refresh of ctx_len, then drafter_inputs, + the optional
//! KV-length rewind (kv_lens / rewind, the first n rows) and sequence-length store (seq_lens[:n] = seq_value), in one
//! launch.
void minimaxM31DsparkDrafterInputsBookkeep(torch::Tensor const& accepted, torch::Tensor const& nacc,
    torch::Tensor const& slots, torch::Tensor& ctxLen, int64_t maxCtx, torch::Tensor const& table,
    torch::Tensor const& maskRow, torch::Tensor& bonus, torch::Tensor& qpos, torch::Tensor& cpos, torch::Tensor& noise,
    torch::Tensor const& stored, torch::Tensor const& positionIds, int64_t numCtxTokens, int64_t tokensPerReq,
    int64_t refreshMaxCtx, std::optional<torch::Tensor> kvLens, std::optional<torch::Tensor> rewind,
    std::optional<torch::Tensor> seqLens, int64_t seqValue)
{
    char const* op = "minimax_m31_dspark_drafter_inputs_bookkeep";
    int64_t const n = checkInputs(accepted, nacc, slots, ctxLen, table, maskRow, bonus, qpos, cpos, noise, op);
    TORCH_CHECK(n >= 1, op, ": needs at least one request");
    TORCH_CHECK(ctxLen.is_cuda() && ctxLen.numel() >= 1, op, ": ctx_len must be a non-empty CUDA tensor");
    TORCH_CHECK(stored.scalar_type() == torch::kBool && stored.is_contiguous() && stored.numel() == ctxLen.numel(), op,
        ": stored must be a contiguous bool tensor like ctx_len");
    TORCH_CHECK(isIndex(positionIds) && positionIds.dim() == 1 && positionIds.is_contiguous() && numCtxTokens >= 0
            && tokensPerReq >= 1 && positionIds.numel() > numCtxTokens + tokensPerReq * (n - 1),
        op, ": position_ids must be a contiguous int32 / int64 vector covering every first input");
    void* kv = nullptr;
    void* rw = nullptr;
    bool kv64 = false;
    if (kvLens.has_value())
    {
        TORCH_CHECK(rewind.has_value(), op, ": kv_lens needs rewind");
        TORCH_CHECK(isIndex(*kvLens) && kvLens->dim() == 1 && (kvLens->stride(0) == 1 || kvLens->numel() == 1)
                && kvLens->numel() >= n,
            op, ": kv_lens must be a unit-stride int32 / int64 vector of >= n rows");
        TORCH_CHECK(rewind->scalar_type() == nacc.scalar_type() && rewind->is_contiguous() && rewind->numel() >= n, op,
            ": rewind must be a contiguous vector of >= n rows in num_accepted's dtype");
        kv = kvLens->data_ptr();
        rw = rewind->data_ptr();
        kv64 = kvLens->scalar_type() == torch::kInt64;
    }
    void* seq = nullptr;
    bool seq64 = false;
    if (seqLens.has_value())
    {
        TORCH_CHECK(isIndex(*seqLens) && seqLens->dim() == 1 && (seqLens->stride(0) == 1 || seqLens->numel() == 1)
                && seqLens->numel() >= n,
            op, ": seq_lens must be a unit-stride int32 / int64 vector of >= n rows");
        seq = seqLens->data_ptr();
        seq64 = seqLens->scalar_type() == torch::kInt64;
    }
    for (torch::Tensor const* t : {&stored, &positionIds})
    {
        TORCH_CHECK(t->get_device() == table.get_device(), op, ": operands on one device");
    }
    at::cuda::CUDAGuard const guard(table.device());
    TRTLLM_MV2_NS::kernels::minimaxM31::invokeDsparkDrafterInputsBookkeep(accepted.data_ptr(),
        accepted.scalar_type() == torch::kInt64, accepted.stride(0), nacc.data_ptr(),
        nacc.scalar_type() == torch::kInt64, slots.data_ptr<int64_t>(), ctxLen.data_ptr<int64_t>(), maxCtx,
        table.data_ptr(), maskRow.data_ptr(), bonus.data_ptr<int64_t>(), qpos.data_ptr<int64_t>(),
        cpos.data_ptr<int64_t>(), noise.data_ptr(), table.size(1) * table.element_size(), table.size(0),
        static_cast<int32_t>(n), static_cast<int32_t>(qpos.size(1)), static_cast<int32_t>(cpos.size(1)),
        stored.data_ptr<bool>(), ctxLen.numel(), positionIds.data_ptr(), positionIds.scalar_type() == torch::kInt64,
        numCtxTokens, tokensPerReq, refreshMaxCtx, kv, kv64, rw, seq, seq64, seqValue,
        at::cuda::getCurrentCUDAStream(table.get_device()));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_dspark_drafter_inputs(Tensor accepted, Tensor num_accepted, Tensor slots, Tensor ctx_len, "
        "int max_ctx, Tensor table, Tensor mask_row, Tensor(a!) bonus, Tensor(b!) query_positions, "
        "Tensor(c!) ctx_positions, Tensor(d!) noise) -> ()");
    m.def(
        "minimax_m31_dspark_drafter_inputs_refresh(Tensor accepted, Tensor num_accepted, Tensor slots, "
        "Tensor ctx_len, int max_ctx, Tensor table, Tensor mask_row, Tensor(a!) bonus, Tensor(b!) query_positions, "
        "Tensor(c!) ctx_positions, Tensor(d!) noise, Tensor offsets, int divisor, Tensor(e!) tables, "
        "Tensor(f!) counts) -> ()");
    m.def(
        "minimax_m31_dspark_drafter_inputs_bookkeep(Tensor accepted, Tensor num_accepted, Tensor slots, "
        "Tensor(a!) ctx_len, int max_ctx, Tensor table, Tensor mask_row, Tensor(b!) bonus, "
        "Tensor(c!) query_positions, Tensor(d!) ctx_positions, Tensor(e!) noise, Tensor stored, Tensor position_ids, "
        "int num_ctx_tokens, int tokens_per_req, int refresh_max_ctx, Tensor(f!)? kv_lens, Tensor(g!)? rewind, "
        "Tensor(h!)? seq_lens, int seq_value) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_dspark_drafter_inputs", &TRTLLM_MV2_NS::torch_ext::minimaxM31DsparkDrafterInputs);
    m.impl(
        "minimax_m31_dspark_drafter_inputs_refresh", &TRTLLM_MV2_NS::torch_ext::minimaxM31DsparkDrafterInputsRefresh);
    m.impl(
        "minimax_m31_dspark_drafter_inputs_bookkeep", &TRTLLM_MV2_NS::torch_ext::minimaxM31DsparkDrafterInputsBookkeep);
}
