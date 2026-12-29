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

#include "tensorrt_llm/kernels/speculativeDecoding/chainSpeculativeSamplingKernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <tuple>

namespace torch_ext
{

namespace tk = tensorrt_llm::kernels::speculative_decoding;

//! Returns (output_token_ids [batch, numDraft + 1], num_tokens [batch]); see
//! ChainSpeculativeSamplingParams for the semantics.
std::tuple<torch::Tensor, torch::Tensor> chain_speculative_sampling(torch::Tensor const& draftProbs,
    torch::Tensor const& draftTokenIds, torch::Tensor const& targetProbs, torch::Tensor const& seed,
    torch::Tensor const& offset)
{
    TORCH_CHECK(draftProbs.dim() == 3, "draft_probs must be [batch, numDraft, vocab]");
    TORCH_CHECK(draftTokenIds.dim() == 2, "draft_token_ids must be [batch, numDraft]");
    TORCH_CHECK(targetProbs.dim() == 3, "target_probs must be [batch, numDraft + 1, vocab]");

    auto const batchSize = draftProbs.size(0);
    auto const numDraft = draftProbs.size(1);
    auto const vocabSize = draftProbs.size(2);
    TORCH_CHECK(draftTokenIds.size(0) == batchSize && draftTokenIds.size(1) == numDraft,
        "draft_token_ids must be [batch, numDraft]");
    TORCH_CHECK(
        targetProbs.size(0) == batchSize && targetProbs.size(1) == numDraft + 1 && targetProbs.size(2) == vocabSize,
        "target_probs must be [batch, numDraft + 1, vocab]");

    for (auto const* t : {&draftProbs, &draftTokenIds, &targetProbs, &seed, &offset})
    {
        TORCH_CHECK(t->is_cuda() && t->is_contiguous(), "chain_speculative_sampling inputs must be contiguous CUDA");
    }
    TORCH_CHECK(draftProbs.scalar_type() == torch::kFloat32 && targetProbs.scalar_type() == torch::kFloat32,
        "draft_probs and target_probs must be float32");
    TORCH_CHECK(draftTokenIds.scalar_type() == torch::kInt32, "draft_token_ids must be int32");
    TORCH_CHECK(seed.scalar_type() == torch::kInt64 && offset.scalar_type() == torch::kInt64,
        "seed and offset must be int64 tensors");
    TORCH_CHECK(
        seed.numel() == batchSize && offset.numel() == batchSize, "seed and offset must hold one entry per request");

    auto outputTokenIds = torch::empty({batchSize, numDraft + 1}, draftTokenIds.options());
    auto outputNumTokens = torch::empty({batchSize}, draftTokenIds.options());

    tk::ChainSpeculativeSamplingParams params;
    params.draftProbs = draftProbs.const_data_ptr<float>();
    params.draftTokenIds = draftTokenIds.const_data_ptr<int32_t>();
    params.targetProbs = targetProbs.const_data_ptr<float>();
    params.seed = seed.const_data_ptr<int64_t>();
    params.offset = offset.const_data_ptr<int64_t>();
    params.outputTokenIds = outputTokenIds.data_ptr<int32_t>();
    params.outputNumTokens = outputNumTokens.data_ptr<int32_t>();
    params.batchSize = static_cast<int32_t>(batchSize);
    params.numDraftTokens = static_cast<int32_t>(numDraft);
    params.vocabSize = static_cast<int32_t>(vocabSize);
    tk::invokeChainSpeculativeSampling(params, at::cuda::getCurrentCUDAStream());
    return {outputTokenIds, outputNumTokens};
}

//! chain_speculative_sampling reading request r's draft rows in place at slot_probs[slot_ids[r], :numDraft, :vocab];
//! positions at or past draft_prob_lens[r] (when given) propose a point mass at their draft token.
std::tuple<torch::Tensor, torch::Tensor> chain_speculative_sampling_slots(torch::Tensor const& slotProbs,
    torch::Tensor const& slotIds, torch::Tensor const& draftTokenIds, torch::Tensor const& targetProbs,
    torch::Tensor const& seed, torch::Tensor const& offset, std::optional<torch::Tensor> const& draftProbLens)
{
    TORCH_CHECK(slotProbs.dim() == 3 && slotProbs.stride(2) == 1, "slot_probs must be [slots, maxDraft, vocab] rows");
    TORCH_CHECK(draftTokenIds.dim() == 2, "draft_token_ids must be [batch, numDraft]");
    TORCH_CHECK(targetProbs.dim() == 3, "target_probs must be [batch, numDraft + 1, vocab]");
    auto const batchSize = draftTokenIds.size(0);
    auto const numDraft = draftTokenIds.size(1);
    auto const vocabSize = targetProbs.size(2);
    TORCH_CHECK(targetProbs.size(0) == batchSize && targetProbs.size(1) == numDraft + 1,
        "target_probs must be [batch, numDraft + 1, vocab]");
    TORCH_CHECK(slotProbs.size(1) >= numDraft && slotProbs.size(2) >= vocabSize, "slot_probs rows are too small");
    TORCH_CHECK(slotIds.dim() == 1 && slotIds.size(0) == batchSize && slotIds.scalar_type() == torch::kInt64,
        "slot_ids must be [batch] int64");
    for (auto const* t : {&slotIds, &draftTokenIds, &targetProbs, &seed, &offset})
    {
        TORCH_CHECK(
            t->is_cuda() && t->is_contiguous(), "chain_speculative_sampling_slots inputs must be contiguous CUDA");
    }
    TORCH_CHECK(slotProbs.is_cuda(), "slot_probs must be a CUDA tensor");
    TORCH_CHECK(slotProbs.scalar_type() == torch::kFloat32 && targetProbs.scalar_type() == torch::kFloat32,
        "slot_probs and target_probs must be float32");
    TORCH_CHECK(draftTokenIds.scalar_type() == torch::kInt32, "draft_token_ids must be int32");
    TORCH_CHECK(seed.scalar_type() == torch::kInt64 && offset.scalar_type() == torch::kInt64,
        "seed and offset must be int64 tensors");
    TORCH_CHECK(
        seed.numel() == batchSize && offset.numel() == batchSize, "seed and offset must hold one entry per request");
    // The gathered copy this replaces is vectorized whenever the vocabulary and the target allow it; so must
    // the slot rows be, or the residual sums would round in another order.
    bool const targetVectorized
        = vocabSize % 4 == 0 && reinterpret_cast<uintptr_t>(targetProbs.const_data_ptr()) % sizeof(float4) == 0;
    TORCH_CHECK(!targetVectorized
            || (reinterpret_cast<uintptr_t>(slotProbs.const_data_ptr()) % sizeof(float4) == 0
                && slotProbs.stride(0) % 4 == 0 && slotProbs.stride(1) % 4 == 0),
        "slot_probs rows must be 16-byte aligned");

    auto outputTokenIds = torch::empty({batchSize, numDraft + 1}, draftTokenIds.options());
    auto outputNumTokens = torch::empty({batchSize}, draftTokenIds.options());

    tk::ChainSpeculativeSamplingParams params;
    params.draftProbs = slotProbs.const_data_ptr<float>();
    params.draftSlots = slotIds.const_data_ptr<int64_t>();
    params.draftSlotStride = slotProbs.stride(0);
    params.draftRowStride = slotProbs.stride(1);
    params.numSlots = slotProbs.size(0);
    if (draftProbLens.has_value())
    {
        auto const& lens = draftProbLens.value();
        TORCH_CHECK(lens.is_cuda() && lens.is_contiguous() && lens.dim() == 1 && lens.numel() >= batchSize
                && lens.scalar_type() == torch::kInt32,
            "draft_prob_lens must be a contiguous CUDA int32 vector of at least batch entries");
        params.draftProbLens = lens.const_data_ptr<int32_t>();
    }
    params.draftTokenIds = draftTokenIds.const_data_ptr<int32_t>();
    params.targetProbs = targetProbs.const_data_ptr<float>();
    params.seed = seed.const_data_ptr<int64_t>();
    params.offset = offset.const_data_ptr<int64_t>();
    params.outputTokenIds = outputTokenIds.data_ptr<int32_t>();
    params.outputNumTokens = outputNumTokens.data_ptr<int32_t>();
    params.batchSize = static_cast<int32_t>(batchSize);
    params.numDraftTokens = static_cast<int32_t>(numDraft);
    params.vocabSize = static_cast<int32_t>(vocabSize);
    tk::invokeChainSpeculativeSampling(params, at::cuda::getCurrentCUDAStream());
    return {outputTokenIds, outputNumTokens};
}

} // namespace torch_ext

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "chain_speculative_sampling(Tensor draft_probs, Tensor draft_token_ids, Tensor target_probs, "
        "Tensor seed, Tensor offset) -> (Tensor, Tensor)");
    m.def(
        "chain_speculative_sampling_slots(Tensor slot_probs, Tensor slot_ids, Tensor draft_token_ids, "
        "Tensor target_probs, Tensor seed, Tensor offset, Tensor? draft_prob_lens=None) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("chain_speculative_sampling", &torch_ext::chain_speculative_sampling);
    m.impl("chain_speculative_sampling_slots", &torch_ext::chain_speculative_sampling_slots);
}
