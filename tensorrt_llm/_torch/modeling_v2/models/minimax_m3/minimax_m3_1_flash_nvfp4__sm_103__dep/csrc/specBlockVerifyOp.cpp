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

// minimax_m31_dep_block_residual / _emit / _assemble: block verification in three launches plus the stock residual
// sums and the stock emitted-token sampler (specBlockVerify.cu). With prob_lens, positions at or past a row's length
// are fixed proposals, read as the one-hot of the drafted token.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/specBlockVerify.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <optional>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

namespace k = TRTLLM_MV2_NS::kernels::minimaxM31Sm103Dep;

k::BlockVerifyRows blockRows(torch::Tensor const& target, torch::Tensor const& draft,
    std::optional<torch::Tensor> const& slotIds, torch::Tensor const& tokens,
    std::optional<torch::Tensor> const& probLens)
{
    TORCH_CHECK(target.is_cuda() && target.scalar_type() == at::kFloat && target.dim() == 3 && target.is_contiguous()
            && target.size(2) % 4 == 0 && reinterpret_cast<uintptr_t>(target.data_ptr()) % 16 == 0,
        "minimax_m31_dep_block_*: target must be contiguous 16-byte aligned FP32 [B, K + 1, V], V % 4 == 0");
    int64_t const batch = target.size(0);
    int64_t const numDrafts = target.size(1) - 1;
    int64_t const vocab = target.size(2);
    TORCH_CHECK(numDrafts >= 1 && numDrafts <= k::kBlockVerifyMaxDrafts, "minimax_m31_dep_block_*: 1 <= K <= 16");
    TORCH_CHECK(draft.is_cuda() && draft.device() == target.device() && draft.scalar_type() == at::kFloat
            && draft.dim() == 3 && draft.stride(2) == 1 && draft.size(1) >= numDrafts && draft.size(2) >= vocab
            && draft.stride(0) % 4 == 0 && draft.stride(1) % 4 == 0
            && reinterpret_cast<uintptr_t>(draft.data_ptr()) % 16 == 0,
        "minimax_m31_dep_block_*: draft must be 16-byte aligned FP32 rows [*, >= K, >= V] with unit last stride");
    TORCH_CHECK(tokens.is_cuda() && tokens.device() == target.device() && tokens.scalar_type() == at::kInt
            && tokens.dim() == 2 && tokens.size(0) == batch && tokens.size(1) == numDrafts && tokens.is_contiguous(),
        "minimax_m31_dep_block_*: tokens must be contiguous int32 [B, K]");
    int64_t const* slots = nullptr;
    if (slotIds.has_value())
    {
        TORCH_CHECK(slotIds->is_cuda() && slotIds->device() == target.device() && slotIds->scalar_type() == at::kLong
                && slotIds->dim() == 1 && slotIds->size(0) == batch && slotIds->is_contiguous(),
            "minimax_m31_dep_block_*: slot_ids must be contiguous int64 [B]");
        slots = slotIds->data_ptr<int64_t>();
    }
    else
    {
        TORCH_CHECK(draft.size(0) == batch && draft.size(2) == vocab,
            "minimax_m31_dep_block_*: without slot_ids, draft must be [B, K, V]");
    }
    int32_t const* lens = nullptr;
    if (probLens.has_value())
    {
        TORCH_CHECK(probLens->is_cuda() && probLens->device() == target.device() && probLens->scalar_type() == at::kInt
                && probLens->dim() == 1 && probLens->size(0) == batch && probLens->is_contiguous(),
            "minimax_m31_dep_block_*: prob_lens must be contiguous int32 [B]");
        lens = probLens->data_ptr<int32_t>();
    }
    return k::BlockVerifyRows{target.data_ptr<float>(), draft.data_ptr<float>(), slots, draft.stride(0),
        draft.stride(1), tokens.data_ptr<int32_t>(), lens, static_cast<int>(batch), static_cast<int>(numDrafts), vocab};
}

void blockResidual(torch::Tensor const& target, torch::Tensor const& draft, std::optional<torch::Tensor> const& slotIds,
    torch::Tensor const& tokens, std::optional<torch::Tensor> const& probLens, torch::Tensor& residual,
    torch::Tensor& flags)
{
    k::BlockVerifyRows const rows = blockRows(target, draft, slotIds, tokens, probLens);
    int64_t const chunks = (rows.vocab + k::kBlockVerifyChunk - 1) / k::kBlockVerifyChunk;
    TORCH_CHECK(residual.is_cuda() && residual.device() == target.device() && residual.scalar_type() == at::kFloat
            && residual.is_contiguous() && residual.dim() == 3 && residual.size(0) == rows.numDrafts - 1
            && residual.size(1) == rows.batch && residual.size(2) == rows.vocab,
        "minimax_m31_dep_block_residual: residual must be contiguous FP32 [K - 1, B, V]");
    TORCH_CHECK(flags.is_cuda() && flags.device() == target.device() && flags.scalar_type() == at::kByte
            && flags.is_contiguous() && flags.numel() == static_cast<int64_t>(rows.batch) * rows.numDrafts * chunks,
        "minimax_m31_dep_block_residual: flags must be contiguous uint8 [B, K, chunks]");
    c10::cuda::CUDAGuard guard(target.device());
    C10_CUDA_CHECK(k::invokeBlockResidual(rows, residual.data_ptr<float>(), flags.data_ptr<uint8_t>(),
        at::cuda::getCurrentCUDAStream(target.get_device())));
}

void blockEmit(torch::Tensor const& target, torch::Tensor const& draft, std::optional<torch::Tensor> const& slotIds,
    torch::Tensor const& tokens, std::optional<torch::Tensor> const& probLens, torch::Tensor const& mass,
    torch::Tensor const& flags, torch::Tensor const& seed, torch::Tensor const& offset, torch::Tensor& weights,
    torch::Tensor& acceptedLen)
{
    k::BlockVerifyRows const rows = blockRows(target, draft, slotIds, tokens, probLens);
    int64_t const chunks = (rows.vocab + k::kBlockVerifyChunk - 1) / k::kBlockVerifyChunk;
    TORCH_CHECK(mass.is_cuda() && mass.device() == target.device() && mass.scalar_type() == at::kFloat
            && mass.is_contiguous() && mass.numel() == static_cast<int64_t>(rows.numDrafts - 1) * rows.batch,
        "minimax_m31_dep_block_emit: mass must be contiguous FP32 [K - 1, B]");
    TORCH_CHECK(flags.is_cuda() && flags.device() == target.device() && flags.scalar_type() == at::kByte
            && flags.is_contiguous() && flags.numel() == static_cast<int64_t>(rows.batch) * rows.numDrafts * chunks,
        "minimax_m31_dep_block_emit: flags must be contiguous uint8 [B, K, chunks]");
    for (torch::Tensor const* t : {&seed, &offset})
    {
        TORCH_CHECK(t->is_cuda() && t->device() == target.device() && t->scalar_type() == at::kLong && t->dim() == 1
                && t->size(0) == rows.batch && t->is_contiguous(),
            "minimax_m31_dep_block_emit: seed / offset must be contiguous int64 [B]");
    }
    TORCH_CHECK(weights.is_cuda() && weights.device() == target.device() && weights.scalar_type() == at::kFloat
            && weights.is_contiguous() && weights.dim() == 2 && weights.size(0) == rows.batch
            && weights.size(1) == rows.vocab,
        "minimax_m31_dep_block_emit: weights must be contiguous FP32 [B, V]");
    TORCH_CHECK(acceptedLen.is_cuda() && acceptedLen.device() == target.device()
            && acceptedLen.scalar_type() == at::kInt && acceptedLen.is_contiguous()
            && acceptedLen.numel() == rows.batch,
        "minimax_m31_dep_block_emit: accepted_len must be contiguous int32 [B]");
    c10::cuda::CUDAGuard guard(target.device());
    C10_CUDA_CHECK(k::invokeBlockEmit(rows, mass.data_ptr<float>(), flags.data_ptr<uint8_t>(), seed.data_ptr<int64_t>(),
        offset.data_ptr<int64_t>(), weights.data_ptr<float>(), acceptedLen.data_ptr<int32_t>(),
        at::cuda::getCurrentCUDAStream(target.get_device())));
}

void blockAssemble(torch::Tensor const& tokens, torch::Tensor const& acceptedLen, torch::Tensor const& emitted,
    int64_t vocab, torch::Tensor& outTokens, torch::Tensor& outCounts)
{
    TORCH_CHECK(tokens.is_cuda() && tokens.scalar_type() == at::kInt && tokens.dim() == 2 && tokens.is_contiguous(),
        "minimax_m31_dep_block_assemble: tokens must be contiguous int32 [B, K]");
    int64_t const batch = tokens.size(0);
    int64_t const numDrafts = tokens.size(1);
    TORCH_CHECK(acceptedLen.is_cuda() && acceptedLen.device() == tokens.device()
            && acceptedLen.scalar_type() == at::kInt && acceptedLen.is_contiguous() && acceptedLen.numel() == batch,
        "minimax_m31_dep_block_assemble: accepted_len must be contiguous int32 [B]");
    TORCH_CHECK(emitted.is_cuda() && emitted.device() == tokens.device()
            && (emitted.scalar_type() == at::kInt || emitted.scalar_type() == at::kLong) && emitted.is_contiguous()
            && emitted.numel() == batch,
        "minimax_m31_dep_block_assemble: emitted must be contiguous int32 / int64 [B]");
    TORCH_CHECK(outTokens.is_cuda() && outTokens.device() == tokens.device() && outTokens.scalar_type() == at::kInt
            && outTokens.is_contiguous() && outTokens.numel() == batch * (numDrafts + 1),
        "minimax_m31_dep_block_assemble: out_tokens must be contiguous int32 [B, K + 1]");
    TORCH_CHECK(outCounts.is_cuda() && outCounts.device() == tokens.device() && outCounts.scalar_type() == at::kInt
            && outCounts.is_contiguous() && outCounts.numel() == batch,
        "minimax_m31_dep_block_assemble: out_counts must be contiguous int32 [B]");
    c10::cuda::CUDAGuard guard(tokens.device());
    C10_CUDA_CHECK(k::invokeBlockAssemble(tokens.data_ptr<int32_t>(), acceptedLen.data_ptr<int32_t>(),
        emitted.data_ptr(), emitted.scalar_type() == at::kLong, outTokens.data_ptr<int32_t>(),
        outCounts.data_ptr<int32_t>(), static_cast<int>(batch), static_cast<int>(numDrafts), vocab,
        at::cuda::getCurrentCUDAStream(tokens.get_device())));
}

} // namespace

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_dep_block_residual(Tensor target, Tensor draft, Tensor? slot_ids, Tensor tokens, "
        "Tensor? prob_lens, Tensor(a!) residual, Tensor(b!) flags) -> ()");
    m.def(
        "minimax_m31_dep_block_emit(Tensor target, Tensor draft, Tensor? slot_ids, Tensor tokens, Tensor? prob_lens, "
        "Tensor mass, Tensor flags, Tensor seed, Tensor offset, Tensor(a!) weights, Tensor(b!) accepted_len) -> ()");
    m.def(
        "minimax_m31_dep_block_assemble(Tensor tokens, Tensor accepted_len, Tensor emitted, int vocab, "
        "Tensor(a!) out_tokens, Tensor(b!) out_counts) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_dep_block_residual", &TRTLLM_MV2_NS::torch_ext::blockResidual);
    m.impl("minimax_m31_dep_block_emit", &TRTLLM_MV2_NS::torch_ext::blockEmit);
    m.impl("minimax_m31_dep_block_assemble", &TRTLLM_MV2_NS::torch_ext::blockAssemble);
}
