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

#include "minimax_m3/csrc/m31/blockVerifyFastSm103.h"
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

void check(cudaError_t err, char const* op)
{
    TORCH_CHECK(err == cudaSuccess, op, " launch failed: ", cudaGetErrorString(err));
}

//! Whether `t` starts on a 16-byte boundary, as the kernels' `float4` accesses require.
bool aligned16(at::Tensor const& t)
{
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

//! The draft rows' slot ids (or null: the draft rows are [B, K, V]) after checking the operands every launch shares;
//! [B, K, V] from `target`.
int64_t const* draftOperands(at::Tensor const& target, at::Tensor const& draft,
    std::optional<at::Tensor> const& slotIds, at::Tensor const& tokens, int64_t& batch, int64_t& numDrafts,
    int64_t& vocab)
{
    TORCH_CHECK(target.is_cuda() && target.scalar_type() == at::kFloat && target.dim() == 3 && target.is_contiguous()
            && aligned16(target),
        "target_probs must be a contiguous, 16-byte aligned fp32 [B, K + 1, V] CUDA tensor");
    batch = target.size(0);
    numDrafts = target.size(1) - 1;
    vocab = target.size(2);
    TORCH_CHECK(numDrafts >= 1 && numDrafts <= kernels::minimaxM31::kBlockVerifyMaxDrafts && vocab % 4 == 0,
        "1..16 drafts and a vocabulary that is a multiple of 4");
    TORCH_CHECK(draft.scalar_type() == at::kFloat && draft.dim() == 3 && draft.stride(2) == 1
            && draft.size(1) >= numDrafts && draft.size(2) >= vocab && draft.stride(0) % 4 == 0
            && draft.stride(1) % 4 == 0 && aligned16(draft),
        "draft must be fp32 [rows, >= K, >= V] with unit vocabulary stride and 16-byte aligned rows");
    TORCH_CHECK(tokens.scalar_type() == at::kInt && tokens.is_contiguous() && tokens.size(0) == batch
            && tokens.size(1) == numDrafts,
        "draft_tokens must be a contiguous int32 [B, K] tensor");
    if (!slotIds.has_value())
    {
        TORCH_CHECK(draft.size(0) == batch, "without slot ids the draft rows are [B, K, V]");
        return nullptr;
    }
    TORCH_CHECK(slotIds->scalar_type() == at::kLong && slotIds->is_contiguous() && slotIds->numel() == batch,
        "slot_ids must be a contiguous int64 [B] tensor");
    return slotIds->data_ptr<int64_t>();
}

//! The rows' first fixed draft positions (or null: no fixed proposals) after checking them.
int const* fixedFrom(std::optional<at::Tensor> const& probLens, int64_t batch)
{
    if (!probLens.has_value())
    {
        return nullptr;
    }
    TORCH_CHECK(probLens->scalar_type() == at::kInt && probLens->is_contiguous() && probLens->numel() == batch,
        "prob_lens must be a contiguous int32 [B] tensor");
    return probLens->data_ptr<int>();
}

} // namespace

//! kernels::minimaxM31::launchBlockResidual into `residual` [K - 1, B, V] and `flags` [B, K, chunks].
void blockResidual(at::Tensor const& target, at::Tensor const& draft, std::optional<at::Tensor> const& slotIds,
    at::Tensor const& tokens, std::optional<at::Tensor> const& probLens, at::Tensor& residual, at::Tensor& flags)
{
    int64_t batch = 0;
    int64_t numDrafts = 0;
    int64_t vocab = 0;
    int64_t const* slots = draftOperands(target, draft, slotIds, tokens, batch, numDrafts, vocab);
    int const* fixed = fixedFrom(probLens, batch);
    int64_t const chunks
        = (vocab + kernels::minimaxM31::kBlockVerifyChunk - 1) / kernels::minimaxM31::kBlockVerifyChunk;
    TORCH_CHECK(residual.scalar_type() == at::kFloat && residual.is_contiguous() && aligned16(residual)
            && residual.numel() == batch * (numDrafts - 1) * vocab,
        "residual must be a contiguous, 16-byte aligned fp32 [K - 1, B, V] tensor");
    TORCH_CHECK(
        flags.scalar_type() == at::kByte && flags.is_contiguous() && flags.numel() == batch * numDrafts * chunks,
        "flags must be a contiguous uint8 [B, K, chunks] tensor");
    c10::cuda::CUDAGuard const deviceGuard{target.device()};
    check(kernels::minimaxM31::launchBlockResidual(target.data_ptr<float>(), draft.data_ptr<float>(), slots,
              draft.stride(0), draft.stride(1), tokens.data_ptr<int>(), fixed, residual.data_ptr<float>(),
              flags.data_ptr<uint8_t>(), static_cast<int>(batch), static_cast<int>(numDrafts), vocab,
              at::cuda::getCurrentCUDAStream(target.get_device())),
        "minimax_m31_block_residual");
}

//! kernels::minimaxM31::launchBlockEmit into `weights` [B, V] and `acceptedLen` [B].
void blockEmit(at::Tensor const& target, at::Tensor const& draft, std::optional<at::Tensor> const& slotIds,
    at::Tensor const& tokens, std::optional<at::Tensor> const& probLens, at::Tensor const& mass,
    at::Tensor const& flags, at::Tensor const& seed, at::Tensor const& offset, at::Tensor& weights,
    at::Tensor& acceptedLen)
{
    int64_t batch = 0;
    int64_t numDrafts = 0;
    int64_t vocab = 0;
    int64_t const* slots = draftOperands(target, draft, slotIds, tokens, batch, numDrafts, vocab);
    int const* fixed = fixedFrom(probLens, batch);
    TORCH_CHECK(mass.scalar_type() == at::kFloat && mass.is_contiguous() && mass.numel() == batch * (numDrafts - 1),
        "mass must be a contiguous fp32 [K - 1, B] tensor");
    TORCH_CHECK(flags.scalar_type() == at::kByte && flags.is_contiguous(), "flags must be contiguous uint8");
    TORCH_CHECK(seed.scalar_type() == at::kLong && offset.scalar_type() == at::kLong && seed.numel() == batch
            && offset.numel() == batch && seed.is_contiguous() && offset.is_contiguous(),
        "seed and offset must be contiguous int64 [B] tensors");
    TORCH_CHECK(weights.scalar_type() == at::kFloat && weights.is_contiguous() && aligned16(weights)
            && weights.numel() == batch * vocab,
        "weights must be a contiguous, 16-byte aligned fp32 [B, V] tensor");
    TORCH_CHECK(acceptedLen.scalar_type() == at::kInt && acceptedLen.is_contiguous() && acceptedLen.numel() == batch,
        "accepted_len must be a contiguous int32 [B] tensor");
    c10::cuda::CUDAGuard const deviceGuard{target.device()};
    check(kernels::minimaxM31::launchBlockEmit(target.data_ptr<float>(), draft.data_ptr<float>(), slots,
              draft.stride(0), draft.stride(1), tokens.data_ptr<int>(), fixed, mass.data_ptr<float>(),
              flags.data_ptr<uint8_t>(), seed.data_ptr<int64_t>(), offset.data_ptr<int64_t>(),
              weights.data_ptr<float>(), acceptedLen.data_ptr<int>(), static_cast<int>(batch),
              static_cast<int>(numDrafts), vocab, at::cuda::getCurrentCUDAStream(target.get_device())),
        "minimax_m31_block_emit");
}

//! kernels::minimaxM31::launchBlockAssemble into `outTokens` [B, K + 1] and `outCounts` [B].
void blockAssemble(at::Tensor const& tokens, at::Tensor const& acceptedLen, at::Tensor const& emitted,
    at::Tensor& outTokens, at::Tensor& outCounts, int64_t vocab)
{
    TORCH_CHECK(tokens.is_cuda() && tokens.scalar_type() == at::kInt && tokens.is_contiguous() && tokens.dim() == 2,
        "draft_tokens must be a contiguous int32 [B, K] CUDA tensor");
    int64_t const batch = tokens.size(0);
    int64_t const numDrafts = tokens.size(1);
    TORCH_CHECK(acceptedLen.scalar_type() == at::kInt && acceptedLen.is_contiguous() && acceptedLen.numel() == batch,
        "accepted_len must be a contiguous int32 [B] tensor");
    TORCH_CHECK((emitted.scalar_type() == at::kInt || emitted.scalar_type() == at::kLong) && emitted.is_contiguous()
            && emitted.numel() == batch,
        "emitted must be a contiguous int32 or int64 [B] tensor");
    TORCH_CHECK(outTokens.scalar_type() == at::kInt && outTokens.is_contiguous()
            && outTokens.numel() == batch * (numDrafts + 1) && outCounts.scalar_type() == at::kInt
            && outCounts.is_contiguous() && outCounts.numel() == batch,
        "out_tokens must be a contiguous int32 [B, K + 1] tensor; out_counts a contiguous int32 [B] tensor");
    c10::cuda::CUDAGuard const deviceGuard{tokens.device()};
    check(kernels::minimaxM31::launchBlockAssemble(tokens.data_ptr<int>(), acceptedLen.data_ptr<int>(),
              emitted.data_ptr(), emitted.scalar_type() == at::kLong, outTokens.data_ptr<int>(),
              outCounts.data_ptr<int>(), static_cast<int>(batch), static_cast<int>(numDrafts), vocab,
              at::cuda::getCurrentCUDAStream(tokens.get_device())),
        "minimax_m31_block_assemble");
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_block_residual(Tensor target_probs, Tensor draft, Tensor? slot_ids, Tensor draft_tokens, "
        "Tensor? prob_lens, Tensor(a!) residual, Tensor(b!) flags) -> ()");
    m.def(
        "minimax_m31_block_emit(Tensor target_probs, Tensor draft, Tensor? slot_ids, Tensor draft_tokens, "
        "Tensor? prob_lens, Tensor mass, Tensor flags, Tensor seed, Tensor offset, Tensor(a!) weights, "
        "Tensor(b!) accepted_len) -> ()");
    m.def(
        "minimax_m31_block_assemble(Tensor draft_tokens, Tensor accepted_len, Tensor emitted, "
        "Tensor(a!) out_tokens, Tensor(b!) out_counts, int vocab) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_block_residual", &TRTLLM_MV2_NS::torch_ext::blockResidual);
    m.impl("minimax_m31_block_emit", &TRTLLM_MV2_NS::torch_ext::blockEmit);
    m.impl("minimax_m31_block_assemble", &TRTLLM_MV2_NS::torch_ext::blockAssemble);
}
