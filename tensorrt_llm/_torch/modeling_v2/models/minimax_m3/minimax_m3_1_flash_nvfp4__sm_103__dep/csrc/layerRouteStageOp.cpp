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

// minimax_m31_dep_route_stage: MiniMax-M3 routing written into MegaMoE staging rows (layerRouteStage.cu).

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/layerRouteStage.h"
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

void routeStage(torch::Tensor const& scores, torch::Tensor const& bias, torch::Tensor& idxOut, torch::Tensor& valOut,
    int64_t numTokens, int64_t topk, double routedScalingFactor, bool enablePdl,
    std::optional<torch::Tensor> const& liveWord, std::optional<torch::Tensor> const& slotOfExpert)
{
    namespace k = TRTLLM_MV2_NS::kernels::minimaxM31Sm103Dep;
    TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kFloat && scores.dim() == 2 && scores.is_contiguous(),
        "minimax_m31_dep_route_stage: scores must be contiguous FP32 [T, E]");
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == at::kFloat && bias.dim() == 1 && bias.is_contiguous()
            && bias.numel() == scores.size(1) && bias.device() == scores.device(),
        "minimax_m31_dep_route_stage: bias must be contiguous FP32 [E] on the scores' device");
    TORCH_CHECK(idxOut.is_cuda() && idxOut.device() == scores.device() && idxOut.scalar_type() == at::kLong
            && idxOut.dim() == 2 && idxOut.stride(1) == 1,
        "minimax_m31_dep_route_stage: idx_out must be int64 rows with unit column stride on the scores' device");
    TORCH_CHECK(valOut.is_cuda() && valOut.device() == scores.device() && valOut.scalar_type() == at::kFloat
            && valOut.dim() == 2 && valOut.stride(1) == 1,
        "minimax_m31_dep_route_stage: val_out must be FP32 rows with unit column stride on the scores' device");
    int64_t const numExperts = scores.size(1);
    int64_t const numRows = idxOut.size(0);
    TORCH_CHECK(valOut.size(0) == numRows && numTokens >= 0 && numTokens <= numRows && numTokens <= scores.size(0),
        "minimax_m31_dep_route_stage: rows");
    TORCH_CHECK(numExperts <= k::kRouteStageMaxExperts && topk >= 1 && topk <= k::kRouteStageMaxTopK
            && topk <= numExperts && idxOut.size(1) >= topk && valOut.size(1) >= topk,
        "minimax_m31_dep_route_stage: at most 128 experts and a top-k of 1 to min(32, experts)");
    TORCH_CHECK(numRows <= 1 || (idxOut.stride(0) >= topk && valOut.stride(0) >= topk),
        "minimax_m31_dep_route_stage: idx_out / val_out rows must not overlap (row stride >= topk)");
    int32_t const* word = nullptr;
    if (liveWord.has_value())
    {
        TORCH_CHECK(liveWord->is_cuda() && liveWord->scalar_type() == at::kInt && liveWord->numel() >= 1
                && liveWord->device() == scores.device(),
            "minimax_m31_dep_route_stage: live_word must be int32 [1] on the scores' device");
        word = liveWord->data_ptr<int32_t>();
    }
    int32_t const* slots = nullptr;
    if (slotOfExpert.has_value())
    {
        TORCH_CHECK(slotOfExpert->is_cuda() && slotOfExpert->device() == scores.device()
                && slotOfExpert->scalar_type() == at::kInt && slotOfExpert->dim() == 1 && slotOfExpert->is_contiguous()
                && slotOfExpert->numel() == numExperts,
            "minimax_m31_dep_route_stage: slot_of_expert must be contiguous int32 [E] on the scores' device");
        slots = slotOfExpert->data_ptr<int32_t>();
    }
    c10::cuda::CUDAGuard guard(scores.device());
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream(scores.get_device());
    C10_CUDA_CHECK(k::invokeRouteStage(scores.data_ptr<float>(), bias.data_ptr<float>(), idxOut.data_ptr<int64_t>(),
        valOut.data_ptr<float>(), numTokens, numRows, topk, numExperts, routedScalingFactor, valOut.stride(0),
        idxOut.stride(0), word, slots, enablePdl, stream));
}

} // namespace

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_dep_route_stage(Tensor scores, Tensor bias, Tensor(a!) idx_out, Tensor(b!) val_out, "
        "int num_tokens, int topk, float routed_scaling_factor, bool enable_pdl, Tensor? live_word, "
        "Tensor? slot_of_expert) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_dep_route_stage", &TRTLLM_MV2_NS::torch_ext::routeStage);
}
