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

// minimax_m31_dep_router_chain_stage: the router GEMM, its split-K reduce and the top-k in one launch, written into
// MegaMoE staging rows; minimax_m31_dep_router_chain_max_active_clusters: the cluster sizes it can launch
// (layerRouterChain.cu).

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/layerRouterChain.h"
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

void routerChainStage(torch::Tensor const& x, torch::Tensor const& w, torch::Tensor const& bias, torch::Tensor& logits,
    torch::Tensor& partials, torch::Tensor& cnt1, torch::Tensor& cnt2, torch::Tensor& stIdx, torch::Tensor& stW,
    std::optional<torch::Tensor> const& liveWord, std::optional<torch::Tensor> const& slotOfExpert, int64_t splitK,
    int64_t topk, double scaling, bool pdl, int64_t mtRows, bool l2Prefetch, bool laneWeights)
{
    namespace k = TRTLLM_MV2_NS::kernels::minimaxM31Sm103Dep;
    int64_t const rows = x.size(0);
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous() && rows >= 1
            && rows <= k::kRouterChainMaxRows && x.size(1) == k::kRouterChainHidden
            && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
        "minimax_m31_dep_router_chain_stage: x must be contiguous 16-byte aligned BF16 [rows <= 256, 6144]");
    TORCH_CHECK(w.device() == x.device() && w.scalar_type() == at::kBFloat16 && w.dim() == 2 && w.is_contiguous()
            && w.size(0) == k::kRouterChainExperts && w.size(1) == k::kRouterChainHidden * k::kRouterChainTerms
            && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
        "minimax_m31_dep_router_chain_stage: w must be contiguous 16-byte aligned BF16 [128, 18432] on x's device");
    TORCH_CHECK(bias.device() == x.device() && bias.scalar_type() == at::kFloat && bias.is_contiguous()
            && bias.numel() == k::kRouterChainExperts,
        "minimax_m31_dep_router_chain_stage: bias must be contiguous FP32 [128] on x's device");
    TORCH_CHECK(logits.device() == x.device() && logits.scalar_type() == at::kFloat && logits.is_contiguous()
            && logits.dim() == 2 && logits.size(0) == rows && logits.size(1) == k::kRouterChainExperts
            && reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0,
        "minimax_m31_dep_router_chain_stage: logits must be contiguous 16-byte aligned FP32 [rows, 128] on x's device");
    TORCH_CHECK((topk == 4 || topk == 8) && splitK >= 2 && splitK <= 16,
        "minimax_m31_dep_router_chain_stage: topk 4 or 8, split_k 2 to 16");
    TORCH_CHECK(stIdx.device() == x.device() && stIdx.scalar_type() == at::kLong && stIdx.dim() == 2
            && stIdx.stride(1) == 1 && stIdx.size(0) >= rows && stIdx.size(1) >= topk
            && (stIdx.size(0) <= 1 || stIdx.stride(0) >= topk),
        "minimax_m31_dep_router_chain_stage: st_idx must be int64 [>= rows, >= topk] non-overlapping rows on x's "
        "device");
    TORCH_CHECK(stW.device() == x.device() && stW.scalar_type() == at::kFloat && stW.dim() == 2 && stW.stride(1) == 1
            && stW.size(0) == stIdx.size(0) && stW.size(1) >= topk && (stW.size(0) <= 1 || stW.stride(0) >= topk),
        "minimax_m31_dep_router_chain_stage: st_w must be FP32 [st_idx rows, >= topk] non-overlapping rows on x's "
        "device");
    k::RouterChainStageParams params{};
    if (liveWord.has_value())
    {
        TORCH_CHECK(liveWord->device() == x.device() && liveWord->scalar_type() == at::kInt && liveWord->numel() >= 1,
            "minimax_m31_dep_router_chain_stage: live_word must be int32 [1] on x's device");
        params.liveWord = liveWord->data_ptr<int32_t>();
    }
    if (slotOfExpert.has_value())
    {
        TORCH_CHECK(slotOfExpert->device() == x.device() && slotOfExpert->scalar_type() == at::kInt
                && slotOfExpert->dim() == 1 && slotOfExpert->is_contiguous()
                && slotOfExpert->numel() == k::kRouterChainExperts,
            "minimax_m31_dep_router_chain_stage: slot_of_expert must be contiguous int32 [128] on x's device");
        params.slotOfExpert = slotOfExpert->data_ptr<int32_t>();
    }
    if (mtRows != 0)
    {
        TORCH_CHECK((mtRows == 32 || mtRows == 64) && rows % k::kRouterChainRowsPerSpin == 0,
            "minimax_m31_dep_router_chain_stage: the counter-gated form takes 32 or 64 rows per tile and rows % 8 == "
            "0");
        int64_t const tiles = (rows + mtRows - 1) / mtRows;
        TORCH_CHECK(partials.device() == x.device() && partials.scalar_type() == at::kFloat && partials.is_contiguous()
                && reinterpret_cast<uintptr_t>(partials.data_ptr()) % 16 == 0
                && partials.numel() >= splitK * rows * k::kRouterChainExperts && cnt1.device() == x.device()
                && cnt1.scalar_type() == at::kInt && cnt1.is_contiguous() && cnt1.numel() >= tiles
                && cnt2.device() == x.device() && cnt2.scalar_type() == at::kInt && cnt2.is_contiguous()
                && cnt2.numel() >= tiles,
            "minimax_m31_dep_router_chain_stage: scratch must be contiguous (partials 16-byte aligned) FP32 / int32 "
            "on x's device");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(bias.data_ptr()) % 16 == 0,
            "minimax_m31_dep_router_chain_stage: the counter-gated form reads bias 16-byte aligned");
        params.partials = partials.data_ptr<float>();
        params.cnt1 = cnt1.data_ptr<int32_t>();
        params.cnt2 = cnt2.data_ptr<int32_t>();
    }
    params.x = x.data_ptr();
    params.w = w.data_ptr();
    params.bias = bias.data_ptr<float>();
    params.logits = logits.data_ptr<float>();
    params.stIdx = stIdx.data_ptr<int64_t>();
    params.stW = stW.data_ptr<float>();
    params.rows = static_cast<int>(rows);
    params.stRows = static_cast<int>(stIdx.size(0));
    params.stIdxStride = static_cast<int>(stIdx.stride(0));
    params.stWStride = static_cast<int>(stW.stride(0));
    params.splitK = static_cast<int>(splitK);
    params.topk = static_cast<int>(topk);
    params.mtRows = static_cast<int>(mtRows);
    params.scaling = scaling;
    params.pdl = pdl;
    params.l2Prefetch = l2Prefetch;
    params.laneWeights = laneWeights;
    c10::cuda::CUDAGuard guard(x.device());
    C10_CUDA_CHECK(k::invokeRouterChainStage(params, at::cuda::getCurrentCUDAStream(x.get_device())));
}

int64_t routerChainMaxActiveClusters(int64_t splitK)
{
    TORCH_CHECK(splitK >= 2 && splitK <= 16, "minimax_m31_dep_router_chain_max_active_clusters: split_k 2 to 16");
    return TRTLLM_MV2_NS::kernels::minimaxM31Sm103Dep::routerChainMaxActiveClusters(static_cast<int>(splitK));
}

} // namespace

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_dep_router_chain_stage(Tensor x, Tensor w, Tensor bias, Tensor(a!) logits, Tensor(b!) partials, "
        "Tensor(c!) cnt1, Tensor(d!) cnt2, Tensor(e!) st_idx, Tensor(f!) st_w, Tensor? live_word, "
        "Tensor? slot_of_expert, int split_k, int topk, float scaling, bool pdl, int mt_rows, bool l2_prefetch, "
        "bool lane_weights) -> ()");
    m.def("minimax_m31_dep_router_chain_max_active_clusters(int split_k) -> int");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_dep_router_chain_stage", &TRTLLM_MV2_NS::torch_ext::routerChainStage);
}

TRTLLM_MV2_LIBRARY_IMPL(CompositeExplicitAutograd, m)
{
    m.impl("minimax_m31_dep_router_chain_max_active_clusters", &TRTLLM_MV2_NS::torch_ext::routerChainMaxActiveClusters);
}
