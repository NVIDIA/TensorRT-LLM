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

#include "glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/csrc/postAttentionHopWide.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cstdlib>
#include <cstring>
#include <vector>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

namespace tk = TRTLLM_MV2_NS::post_attention_hop;

// Same switch as the native kernels: PDL is on unless TRTLLM_ENABLE_PDL=0.
bool widePdlEnabled()
{
    static bool const enabled = []()
    {
        char const* env = std::getenv("TRTLLM_ENABLE_PDL");
        return !(env != nullptr && std::strcmp(env, "0") == 0);
    }();
    return enabled;
}

void checkWideRows(at::Tensor const& t, char const* name)
{
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16, "[glm_moe_dsa_post_attention_hop_wide] ", name,
        " must be a CUDA bf16 tensor");
    TORCH_CHECK(t.is_contiguous(), "[glm_moe_dsa_post_attention_hop_wide] ", name, " must be contiguous");
    TORCH_CHECK(t.dim() >= 1 && t.size(-1) == tk::kHiddenDim, "[glm_moe_dsa_post_attention_hop_wide] ", name,
        " must have hidden size ", tk::kHiddenDim);
}

} // namespace

//! Wide post-attention hop (9-24 rows): one-shot cross-rank sum of ``input`` + residual + RMSNorm + router logits.
//! Returns ``[normed, residual_out, router_logits]``; every row is bit-identical to the 8-row hop's for that row.
//! ``uc_buffer`` / ``mc_ptr`` / ``flags`` are the wide hop's own workspace (postAttentionHopWide.h), never the 8-row
//! hop's. ``row_split``: 0 for the default plan, else 3 or 4 row groups (same outputs).
std::vector<at::Tensor> postAttentionHopWide(at::Tensor const& input, at::Tensor const& residual,
    at::Tensor const& gamma, double eps, at::Tensor const& routerWeight, at::Tensor const& ucBuffer, int64_t mcPtr,
    at::Tensor const& flags, int64_t rank, int64_t nRanks, int64_t rowSplit)
{
    checkWideRows(input, "input");
    checkWideRows(residual, "residual");
    TORCH_CHECK(residual.sizes() == input.sizes(),
        "[glm_moe_dsa_post_attention_hop_wide] residual must have the shape of input");
    checkWideRows(gamma, "gamma");
    TORCH_CHECK(gamma.dim() == 1, "[glm_moe_dsa_post_attention_hop_wide] gamma must be 1-D");
    int64_t const numRows = input.numel() / tk::kHiddenDim;
    TORCH_CHECK(numRows >= tk::kWideMinRows && numRows <= tk::kWideMaxRows,
        "[glm_moe_dsa_post_attention_hop_wide] number of rows ", numRows, " is outside the supported range [",
        tk::kWideMinRows, ", ", tk::kWideMaxRows, "]");
    TORCH_CHECK(rowSplit == 0
            || tk::postAttentionHopWideRowGroups(static_cast<int>(numRows), static_cast<int>(rowSplit)) == rowSplit,
        "[glm_moe_dsa_post_attention_hop_wide] row_split must be 0, 3 or 4, got ", rowSplit);
    TORCH_CHECK(nRanks == tk::kNumRanks, "[glm_moe_dsa_post_attention_hop_wide] only TP", tk::kNumRanks,
        " is supported, got ", nRanks);
    TORCH_CHECK(rank >= 0 && rank < nRanks, "[glm_moe_dsa_post_attention_hop_wide] invalid rank ", rank);
    TORCH_CHECK(ucBuffer.is_cuda() && ucBuffer.is_contiguous()
            && static_cast<size_t>(ucBuffer.numel() * ucBuffer.element_size()) >= tk::kWideWorkspaceBytes,
        "[glm_moe_dsa_post_attention_hop_wide] uc_buffer must be a contiguous CUDA tensor of at least ",
        tk::kWideWorkspaceBytes, " bytes");
    TORCH_CHECK(mcPtr != 0,
        "[glm_moe_dsa_post_attention_hop_wide] mc_ptr must be the multicast address of uc_buffer's workspace");
    TORCH_CHECK(flags.is_cuda() && flags.is_contiguous() && flags.scalar_type() == at::kInt && flags.numel() >= 4,
        "[glm_moe_dsa_post_attention_hop_wide] flags must be a contiguous CUDA int32 tensor with at least 4 "
        "elements");
    TORCH_CHECK(input.get_device() == ucBuffer.get_device() && input.get_device() == flags.get_device(),
        "[glm_moe_dsa_post_attention_hop_wide] all tensors must be on the same device");
    TORCH_CHECK(routerWeight.is_cuda() && routerWeight.scalar_type() == at::kBFloat16 && routerWeight.is_contiguous()
            && routerWeight.dim() == 2 && routerWeight.size(0) == tk::kNumExperts
            && routerWeight.size(1) == tk::kHiddenDim,
        "[glm_moe_dsa_post_attention_hop_wide] router_weight must be a contiguous CUDA bf16 tensor of shape [",
        tk::kNumExperts, ", ", tk::kHiddenDim, "]");

    c10::cuda::CUDAGuard const deviceGuard(input.device());
    at::Tensor normOut = at::empty_like(input);
    at::Tensor residualOut = at::empty_like(residual);
    at::Tensor routerLogits = at::empty({numRows, tk::kNumExperts}, input.options().dtype(at::kFloat));

    tk::PostAttnHopParams params;
    params.input = input.const_data_ptr();
    params.residualIn = residual.const_data_ptr();
    params.gamma = gamma.const_data_ptr();
    params.routerWeight = routerWeight.const_data_ptr();
    params.normOut = normOut.mutable_data_ptr();
    params.residualOut = residualOut.mutable_data_ptr();
    params.routerLogits = routerLogits.mutable_data_ptr<float>();
    params.ucBuffer = ucBuffer.mutable_data_ptr();
    params.mcBuffer = reinterpret_cast<void*>(mcPtr);
    params.flags = reinterpret_cast<uint32_t*>(flags.mutable_data_ptr<int32_t>());
    params.numRows = static_cast<int>(numRows);
    params.rank = static_cast<int>(rank);
    params.eps = static_cast<float>(eps);
    params.enablePdl = widePdlEnabled();
    params.stream = at::cuda::getCurrentCUDAStream(input.get_device());

    cudaError_t const status = tk::invokePostAttentionHopWide(params, static_cast<int>(rowSplit));
    TORCH_CHECK(status == cudaSuccess,
        "[glm_moe_dsa_post_attention_hop_wide] kernel launch failed: ", cudaGetErrorString(status));
    return {normOut, residualOut, routerLogits};
}

//! Setup-time query: the most clusters of the wide hop's grid for ``num_rows`` rows (and ``row_split``) the current
//! device holds at once; the grid is co-resident iff this is at least 4 x its row groups. Negative on error.
int64_t postAttentionHopWideMaxActiveClusters(int64_t numRows, int64_t rowSplit)
{
    return tk::postAttentionHopWideMaxActiveClusters(static_cast<int>(numRows), static_cast<int>(rowSplit));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "post_attention_hop_wide(Tensor input, Tensor residual, Tensor gamma, float eps, Tensor router_weight, "
        "Tensor uc_buffer, int mc_ptr, Tensor flags, int rank, int nranks, int row_split=0) -> Tensor[]");
    m.def("post_attention_hop_wide_max_active_clusters(int num_rows, int row_split=0) -> int");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("post_attention_hop_wide", &TRTLLM_MV2_NS::torch_ext::postAttentionHopWide);
}

TRTLLM_MV2_LIBRARY_IMPL(CompositeExplicitAutograd, m)
{
    m.impl("post_attention_hop_wide_max_active_clusters",
        &TRTLLM_MV2_NS::torch_ext::postAttentionHopWideMaxActiveClusters);
}
