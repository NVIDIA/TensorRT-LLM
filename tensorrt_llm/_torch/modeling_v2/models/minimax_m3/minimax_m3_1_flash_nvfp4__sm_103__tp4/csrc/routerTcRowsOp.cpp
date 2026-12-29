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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/csrc/routerTcRowsSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <vector>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

//! kernels::launchRouterTcRows: [logits] without `sfScale`, [logits, NVFP4 rows, linear scales] with it (the
//! outputs of trtllm::minimax_m3_router_tc).
std::vector<at::Tensor> routerTcRows(
    at::Tensor const& x, at::Tensor const& w, std::optional<at::Tensor> const& sfScale, bool pdl)
{
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1,
        "x must be a 2-D bf16 CUDA tensor with unit column stride");
    int64_t const m = x.size(0);
    int64_t const k = x.size(1);
    TORCH_CHECK(m >= 1 && m <= kernels::kRouterTcRowsMaxRows && w.scalar_type() == at::kFloat && w.dim() == 2
            && w.size(0) == kernels::kRouterTcRowsExperts && w.size(1) == k && w.is_contiguous()
            && w.device() == x.device() && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
        "minimax_m31_tp4_router_tc_rows takes 1..48 rows and a contiguous, 16-byte aligned fp32 [128, K] weight on x's "
        "device");
    TORCH_CHECK(k % kernels::kRouterTcRowsKMultiple == 0 && (x.stride(0) * 2) % 16 == 0 && x.data_ptr() != nullptr
            && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
        "K must be a multiple of 1024 with 16-byte aligned rows");
    c10::cuda::CUDAGuard const deviceGuard{x.device()};
    auto out = torch::empty({m, w.size(0)}, x.options().dtype(at::kFloat));
    at::Tensor q;
    at::Tensor sf;
    uint8_t* qp = nullptr;
    uint8_t* sfp = nullptr;
    float const* scp = nullptr;
    if (sfScale.has_value())
    {
        TORCH_CHECK(sfScale->scalar_type() == at::kFloat && sfScale->numel() == 1 && sfScale->device() == x.device(),
            "sf_scale must be a one-element fp32 tensor on x's device");
        q = torch::empty({m, k / 2}, x.options().dtype(at::kByte));
        sf = torch::empty({m * (k / 16)}, x.options().dtype(at::kByte));
        qp = q.data_ptr<uint8_t>();
        sfp = sf.data_ptr<uint8_t>();
        scp = sfScale->data_ptr<float>();
    }
    cudaError_t const err = kernels::launchRouterTcRows(reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
        static_cast<int>(x.stride(0)), w.data_ptr<float>(), out.data_ptr<float>(), static_cast<int>(m),
        static_cast<int>(k), qp, sfp, scp, pdl, at::cuda::getCurrentCUDAStream(x.get_device()));
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TORCH_CHECK(false, "minimax_m31_tp4_router_tc_rows launch failed: ", cudaGetErrorString(err));
    }
    if (sfScale.has_value())
    {
        return {out, q, sf};
    }
    return {out};
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("minimax_m31_tp4_router_tc_rows(Tensor x, Tensor w, Tensor? sf_scale, bool pdl) -> Tensor[]");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_tp4_router_tc_rows", &TRTLLM_MV2_NS::torch_ext::routerTcRows);
}
