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

// minimax_m31_dep_route_stage: MiniMax-M3 routing written into a MegaMoE launch bucket's staging (routeStage.h).

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/routeStage.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <optional>
#include <torch/extension.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

void minimaxM31DepRouteStage(torch::Tensor const& scores, torch::Tensor const& bias, torch::Tensor& stagedIds,
    torch::Tensor& stagedWeights, std::optional<torch::Tensor> routedIds, std::optional<torch::Tensor> liveRowWord,
    int64_t numTokens, int64_t topk, double routedScalingFactor, bool enablePdl)
{
    TORCH_CHECK(
        scores.is_cuda() && scores.scalar_type() == torch::kFloat32 && scores.dim() == 2 && scores.is_contiguous(),
        "scores must be contiguous float32 [T, E]");
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32 && bias.dim() == 1 && bias.is_contiguous()
            && bias.numel() == scores.size(1),
        "bias must be contiguous float32 [E]");
    TORCH_CHECK(stagedIds.is_cuda() && stagedIds.dim() == 2 && stagedIds.stride(1) == 1
            && (stagedIds.scalar_type() == torch::kInt64 || stagedIds.scalar_type() == torch::kInt32),
        "staged_ids must be int64 or int32 [rows, >= topk] with unit column stride");
    TORCH_CHECK(stagedWeights.is_cuda() && stagedWeights.scalar_type() == torch::kFloat32 && stagedWeights.dim() == 2
            && stagedWeights.stride(1) == 1,
        "staged_weights must be float32 [rows, >= topk] with unit column stride");
    int64_t const numExperts = scores.size(1);
    int64_t const numRows = stagedIds.size(0);
    TORCH_CHECK(
        stagedWeights.size(0) == numRows && numTokens >= 0 && numTokens <= numRows && numTokens <= scores.size(0),
        "row counts do not match");
    TORCH_CHECK(numExperts <= TRTLLM_MV2_NS::kernels::kRouteStageMaxExperts && topk >= 1
            && topk <= TRTLLM_MV2_NS::kernels::kRouteStageMaxTopK && stagedIds.size(1) >= topk
            && stagedWeights.size(1) >= topk,
        "num_experts <= 128 and 1 <= topk <= 32");
    int32_t* routedPtr = nullptr;
    if (routedIds.has_value())
    {
        TORCH_CHECK(routedIds->is_cuda() && routedIds->scalar_type() == torch::kInt32 && routedIds->is_contiguous()
                && routedIds->dim() == 2 && routedIds->size(0) >= numTokens && routedIds->size(1) == topk,
            "routed_ids must be contiguous int32 [>= num_tokens, topk]");
        routedPtr = routedIds->data_ptr<int32_t>();
    }
    int32_t const* wordPtr = nullptr;
    if (liveRowWord.has_value())
    {
        TORCH_CHECK(liveRowWord->is_cuda() && liveRowWord->scalar_type() == torch::kInt32 && liveRowWord->numel() >= 1,
            "live_row_word must be one int32 on the device");
        wordPtr = liveRowWord->data_ptr<int32_t>();
    }
    c10::cuda::CUDAGuard guard(scores.device());
    cudaError_t const err = TRTLLM_MV2_NS::kernels::invokeRouteStage(scores.data_ptr<float>(), bias.data_ptr<float>(),
        stagedIds.data_ptr(), stagedIds.scalar_type() == torch::kInt64, stagedWeights.data_ptr<float>(),
        stagedIds.stride(0), stagedWeights.stride(0), routedPtr, wordPtr, numTokens, numRows, numExperts, topk,
        routedScalingFactor, enablePdl, at::cuda::getCurrentCUDAStream(scores.get_device()));
    TORCH_CHECK(err == cudaSuccess, "minimax_m31_dep_route_stage launch failed: ", cudaGetErrorString(err));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_dep_route_stage(Tensor scores, Tensor bias, Tensor(a!) staged_ids, Tensor(b!) staged_weights, "
        "Tensor(c!)? routed_ids, Tensor? live_row_word, int num_tokens, int topk, float routed_scaling_factor, "
        "bool enable_pdl) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_dep_route_stage", &TRTLLM_MV2_NS::torch_ext::minimaxM31DepRouteStage);
}
