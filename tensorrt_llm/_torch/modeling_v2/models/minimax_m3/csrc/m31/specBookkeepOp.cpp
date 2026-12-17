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

#include "minimax_m3/csrc/m31/specBookkeepSm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{
namespace mk = TRTLLM_MV2_NS::kernels::minimaxM31;
} // namespace

//! The fractional forced acceptance's draw in one launch (csrc/m31/specBookkeepSm107.h): counter int64
//! [>= 1] (bumped in place), pool fp32 [poolMask + 1], out int32 [>= batch] (written).
void minimaxM31ForceVec(torch::Tensor const& pool, torch::Tensor& counter, torch::Tensor& out, int64_t batch,
    int64_t baseTotal, int64_t maxTotal, double frac, int64_t counterStride, int64_t slotStride, int64_t poolMask,
    bool usePdl)
{
    TORCH_CHECK(pool.is_cuda() && pool.scalar_type() == torch::kFloat32 && pool.is_contiguous()
            && pool.numel() == poolMask + 1 && poolMask >= 0 && ((poolMask + 1) & poolMask) == 0,
        "minimax_m31_force_vec: pool must be contiguous fp32 [pool_mask + 1], a power of two");
    TORCH_CHECK(counter.is_cuda() && counter.scalar_type() == torch::kInt64 && counter.numel() >= 1,
        "minimax_m31_force_vec: counter must be int64 [>= 1]");
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kInt32 && out.is_contiguous() && batch >= 1
            && batch <= 1024 && out.numel() >= batch,
        "minimax_m31_force_vec: out must be contiguous int32 [>= batch], batch in [1, 1024]");
    TORCH_CHECK(counter.get_device() == pool.get_device() && out.get_device() == pool.get_device(),
        "minimax_m31_force_vec: operands on one device");
    at::cuda::CUDAGuard const guard(pool.device());
    cudaError_t const e = mk::invokeForceVec(pool.data_ptr<float>(), counter.data_ptr<int64_t>(),
        out.data_ptr<int32_t>(), static_cast<int32_t>(batch), static_cast<int32_t>(baseTotal),
        static_cast<int32_t>(maxTotal), static_cast<float>(frac), counterStride, slotStride, poolMask, usePdl,
        at::cuda::getCurrentCUDAStream(pool.get_device()));
    TORCH_CHECK(e == cudaSuccess, "minimax_m31_force_vec launch: ", cudaGetErrorString(e));
}

//! The drafter's stored-context length refresh in one launch: ctx_len int64 [S] (written in place), stored bool [S],
//! slots int32 / int64 [>= num_gens], position_ids int32 / int64.
void minimaxM31CtxLenRefresh(torch::Tensor& ctxLen, torch::Tensor const& stored, torch::Tensor const& slots,
    torch::Tensor const& positionIds, int64_t numGens, int64_t numCtxTokens, int64_t tokensPerReq, int64_t maxCtx,
    bool usePdl)
{
    TORCH_CHECK(ctxLen.is_cuda() && ctxLen.scalar_type() == torch::kInt64 && ctxLen.is_contiguous(),
        "minimax_m31_ctx_len_refresh: ctx_len must be contiguous int64");
    TORCH_CHECK(stored.is_cuda() && stored.scalar_type() == torch::kBool && stored.is_contiguous()
            && stored.numel() == ctxLen.numel(),
        "minimax_m31_ctx_len_refresh: stored must be contiguous bool like ctx_len");
    TORCH_CHECK(slots.is_cuda() && (slots.scalar_type() == torch::kInt64 || slots.scalar_type() == torch::kInt32)
            && slots.is_contiguous() && numGens >= 1 && slots.numel() >= numGens,
        "minimax_m31_ctx_len_refresh: slots must be contiguous int32 / int64 [>= num_gens]");
    TORCH_CHECK(positionIds.is_cuda()
            && (positionIds.scalar_type() == torch::kInt64 || positionIds.scalar_type() == torch::kInt32)
            && positionIds.is_contiguous() && numCtxTokens >= 0 && tokensPerReq >= 1
            && positionIds.numel() > numCtxTokens + tokensPerReq * (numGens - 1),
        "minimax_m31_ctx_len_refresh: position_ids must be contiguous int32 / int64 covering every first input");
    TORCH_CHECK(stored.get_device() == ctxLen.get_device() && slots.get_device() == ctxLen.get_device()
            && positionIds.get_device() == ctxLen.get_device(),
        "minimax_m31_ctx_len_refresh: operands on one device");
    at::cuda::CUDAGuard const guard(ctxLen.device());
    cudaError_t const e = mk::invokeCtxLenRefresh(ctxLen.data_ptr<int64_t>(), stored.data_ptr<bool>(), ctxLen.numel(),
        slots.data_ptr(), slots.scalar_type() == torch::kInt64, positionIds.data_ptr(),
        positionIds.scalar_type() == torch::kInt64, static_cast<int32_t>(numGens), numCtxTokens, tokensPerReq, maxCtx,
        usePdl, at::cuda::getCurrentCUDAStream(ctxLen.get_device()));
    TORCH_CHECK(e == cudaSuccess, "minimax_m31_ctx_len_refresh launch: ", cudaGetErrorString(e));
}

//! KV_REWIND_APPLY: kv_lens[i] = max(kv_lens[i] - amount[i], 0) for i < amount.numel(), in place, one launch;
//! kv_lens: an int32 / int64 view (the rows nc..bs), amount: int32 / int64 [n] (contiguous).
void minimaxM31KvRewindApply(torch::Tensor& kvLens, torch::Tensor const& amount, bool usePdl)
{
    auto const okType
        = [](torch::Tensor const& t) { return t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kInt64; };
    TORCH_CHECK(kvLens.is_cuda() && okType(kvLens) && kvLens.dim() == 1 && kvLens.stride(0) == 1,
        "minimax_m31_kv_rewind_apply: kv_lens must be a unit-stride int32 / int64 vector");
    TORCH_CHECK(amount.is_cuda() && okType(amount) && amount.dim() == 1 && amount.is_contiguous()
            && amount.numel() == kvLens.numel() && amount.numel() >= 1 && amount.numel() <= 1024,
        "minimax_m31_kv_rewind_apply: amount must be a contiguous int32 / int64 vector like kv_lens, 1..1024 rows");
    TORCH_CHECK(amount.get_device() == kvLens.get_device(), "minimax_m31_kv_rewind_apply: operands on one device");
    at::cuda::CUDAGuard const guard(kvLens.device());
    cudaError_t const e = mk::invokeKvRewindApply(kvLens.data_ptr(), kvLens.scalar_type() == torch::kInt64,
        amount.data_ptr(), amount.scalar_type() == torch::kInt64, static_cast<int32_t>(amount.numel()), usePdl,
        at::cuda::getCurrentCUDAStream(kvLens.get_device()));
    TORCH_CHECK(e == cudaSuccess, "minimax_m31_kv_rewind_apply launch: ", cudaGetErrorString(e));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_force_vec(Tensor pool, Tensor(a!) counter, Tensor(b!) out, int batch, int base_total, "
        "int max_total, float frac, int counter_stride, int slot_stride, int pool_mask, bool use_pdl) -> ()");
    m.def(
        "minimax_m31_ctx_len_refresh(Tensor(a!) ctx_len, Tensor stored, Tensor slots, Tensor position_ids, "
        "int num_gens, int num_ctx_tokens, int tokens_per_req, int max_ctx, bool use_pdl) -> ()");
    m.def("minimax_m31_kv_rewind_apply(Tensor(a!) kv_lens, Tensor amount, bool use_pdl) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_force_vec", &TRTLLM_MV2_NS::torch_ext::minimaxM31ForceVec);
    m.impl("minimax_m31_ctx_len_refresh", &TRTLLM_MV2_NS::torch_ext::minimaxM31CtxLenRefresh);
    m.impl("minimax_m31_kv_rewind_apply", &TRTLLM_MV2_NS::torch_ext::minimaxM31KvRewindApply);
}
