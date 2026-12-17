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

#include "minimax_m3/csrc/m31/fusedVerifySm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <tuple>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{
constexpr char const* kOp = "minimax_m31_fused_verify";
} // namespace

//! FUSED_VERIFY (see csrc/m31/fusedVerifySm107.h): the speculative verify of a decode step from the target
//! logits [batch x (num_draft + 1), vocab] (BF16 or FP32, unit inner stride), bitwise the softmax -> deterministic
//! top-p renorm -> padding fill -> slot-indexed chain sampling chain. Returns (output_token_ids [batch, num_draft + 1],
//! num_tokens [batch]) as minimax_m31_chain_speculative_sampling_mc_fi_slots does. workspace: a zero-initialized byte
//! buffer of minimax_m31_fused_verify_ws_bytes(), reused across calls; debug_probs (optional, [rows, vocab] FP32)
//! receives the renormalized target probabilities; keep: invokeFusedVerify's kFusedVerifyKeep* bits.
std::tuple<torch::Tensor, torch::Tensor> minimaxM31FusedVerify(torch::Tensor const& logits,
    torch::Tensor const& temperature, torch::Tensor const& topP, torch::Tensor const& draftTokenIds,
    torch::Tensor const& draftBuf, torch::Tensor const& slotIds, int64_t dummySlot, double uniformProb,
    torch::Tensor const& seed, torch::Tensor const& offset, torch::Tensor& workspace, int64_t histCtas,
    int64_t chainCtas, c10::optional<torch::Tensor> debugProbs, int64_t keep)
{
    TORCH_CHECK(
        logits.dim() == 2 && logits.stride(1) == 1, kOp, ": logits must be [rows, vocab] with unit inner stride");
    TORCH_CHECK(logits.scalar_type() == at::kBFloat16 || logits.scalar_type() == at::kFloat, kOp,
        ": logits must be BF16 or FP32");
    TORCH_CHECK(draftTokenIds.dim() == 2 && draftTokenIds.scalar_type() == at::kInt && draftTokenIds.is_contiguous(),
        kOp, ": draft_token_ids must be contiguous int32 [batch, num_draft]");
    TORCH_CHECK(draftBuf.dim() == 3 && draftBuf.scalar_type() == at::kFloat && draftBuf.is_contiguous(), kOp,
        ": draft_buf must be contiguous FP32 [slots, max_draft, >= vocab]");
    auto const batch = draftTokenIds.size(0);
    auto const numDraft = draftTokenIds.size(1);
    auto const vocab = logits.size(1);
    TORCH_CHECK(logits.size(0) == batch * (numDraft + 1), kOp, ": logits rows must be batch x (num_draft + 1)");
    TORCH_CHECK(draftBuf.size(1) >= numDraft && draftBuf.size(2) >= vocab, kOp, ": draft_buf too small");
    for (auto const* t : {&temperature, &topP})
    {
        TORCH_CHECK(
            t->dim() == 1 && t->size(0) == logits.size(0) && t->scalar_type() == at::kFloat && t->is_contiguous(), kOp,
            ": temperature / top_p must be contiguous FP32 [rows]");
    }
    TORCH_CHECK(
        slotIds.dim() == 1 && slotIds.size(0) == batch && slotIds.scalar_type() == at::kLong && slotIds.is_contiguous(),
        kOp, ": slot_ids must be contiguous int64 [batch]");
    for (auto const* t : {&seed, &offset})
    {
        TORCH_CHECK(t->dim() == 1 && t->numel() == batch && t->scalar_type() == at::kLong, kOp,
            ": seed / offset must be int64 [batch]");
    }
    TORCH_CHECK(workspace.scalar_type() == at::kByte
            && workspace.numel()
                >= static_cast<int64_t>(TRTLLM_MV2_NS::kernels::minimaxM31::fusedVerifyWorkspaceBytes(0, 0, 0))
            && reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 16 == 0,
        kOp, ": workspace too small or misaligned");
    for (at::Tensor const* t : {&temperature, &topP, &draftTokenIds, &draftBuf, &slotIds, &seed, &offset,
             static_cast<at::Tensor const*>(&workspace)})
    {
        TORCH_CHECK(t->device() == logits.device(), kOp, ": every tensor must be on the logits' device");
    }
    if (debugProbs.has_value())
    {
        TORCH_CHECK(debugProbs->scalar_type() == at::kFloat && debugProbs->is_contiguous()
                && debugProbs->size(0) == logits.size(0) && debugProbs->size(1) == vocab,
            kOp, ": debug_probs must be contiguous FP32 [rows, vocab]");
    }
    at::cuda::CUDAGuard const guard(logits.device());
    auto const intOpts = torch::TensorOptions().dtype(torch::kInt32).device(logits.device());
    torch::Tensor outTokens = torch::empty({batch, numDraft + 1}, intOpts);
    torch::Tensor outNum = torch::empty({batch}, intOpts);
    TRTLLM_MV2_NS::kernels::minimaxM31::FusedVerifyParams p{};
    p.logits = logits.data_ptr();
    p.logitsBf16 = logits.scalar_type() == at::kBFloat16;
    p.ld = logits.stride(0);
    p.temperature = temperature.data_ptr<float>();
    p.topP = topP.data_ptr<float>();
    p.draftTokenIds = draftTokenIds.data_ptr<int32_t>();
    p.draftBuf = draftBuf.data_ptr<float>();
    p.slotIds = slotIds.data_ptr<int64_t>();
    p.slotStride = draftBuf.stride(0);
    p.posStride = draftBuf.stride(1);
    p.dummySlot = dummySlot;
    p.uniformProb = static_cast<float>(uniformProb);
    p.seed = seed.data_ptr<int64_t>();
    p.offset = offset.data_ptr<int64_t>();
    p.outputTokenIds = outTokens.data_ptr<int32_t>();
    p.outputNumTokens = outNum.data_ptr<int32_t>();
    p.debugProbs = debugProbs.has_value() ? debugProbs->data_ptr<float>() : nullptr;
    p.batch = static_cast<int32_t>(batch);
    p.numDraft = static_cast<int32_t>(numDraft);
    p.vocab = static_cast<int32_t>(vocab);
    cudaError_t const err
        = TRTLLM_MV2_NS::kernels::minimaxM31::invokeFusedVerify(p, workspace.data_ptr(), static_cast<int>(histCtas),
            static_cast<int>(chainCtas), static_cast<int>(keep), at::cuda::getCurrentCUDAStream(logits.get_device()));
    TORCH_CHECK(err == cudaSuccess, kOp, ": ", cudaGetErrorString(err));
    return {outTokens, outNum};
}

int64_t minimaxM31FusedVerifyWsBytes()
{
    return static_cast<int64_t>(TRTLLM_MV2_NS::kernels::minimaxM31::fusedVerifyWorkspaceBytes(0, 0, 0));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_fused_verify(Tensor logits, Tensor temperature, Tensor top_p, Tensor draft_token_ids, "
        "Tensor draft_buf, Tensor slot_ids, int dummy_slot, float uniform_prob, Tensor seed, Tensor offset, "
        "Tensor(a!) workspace, int hist_ctas, int chain_ctas, Tensor(b!)? debug_probs=None, int keep=0) -> (Tensor, "
        "Tensor)");
    // No tensor arguments: a catch-all kernel (as the chain sampler's ws_bytes), callable without a device.
    m.def("minimax_m31_fused_verify_ws_bytes() -> int", &TRTLLM_MV2_NS::torch_ext::minimaxM31FusedVerifyWsBytes);
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_fused_verify", &TRTLLM_MV2_NS::torch_ext::minimaxM31FusedVerify);
}
