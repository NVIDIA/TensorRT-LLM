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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/csrc/toppRenormResidentSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

//! kernels::invokeToppRenormResident: FlashInfer's deterministic top-p renorm of probs [rows, d] into out, bit for bit.
//! workspace: a zero-initialized byte buffer of at least rows x minimax_m31_tp4_topp_renorm_resident_ws_bytes(),
//! reused across calls; ctas_per_row: minimax_m31_tp4_topp_renorm_resident_ctas(rows, d) on probs' device.
void toppRenormResident(torch::Tensor const& probs, torch::Tensor const& topP, torch::Tensor& workspace,
    torch::Tensor& out, int64_t ctasPerRow)
{
    TORCH_CHECK(probs.is_cuda() && probs.scalar_type() == torch::kFloat32 && probs.dim() == 2 && probs.is_contiguous(),
        "minimax_m31_tp4_topp_renorm_resident: probs must be a contiguous 2-D float32 CUDA tensor");
    int64_t const rows = probs.size(0);
    int64_t const d = probs.size(1);
    TORCH_CHECK(d % 4 == 0 && reinterpret_cast<uintptr_t>(probs.data_ptr()) % 16 == 0,
        "minimax_m31_tp4_topp_renorm_resident: probs must be 16-byte aligned with a width divisible by 4");
    TORCH_CHECK(d <= std::numeric_limits<int>::max() && rows <= 65535,
        "minimax_m31_tp4_topp_renorm_resident: probs is too large (rows <= 65535, width < 2^31)");
    TORCH_CHECK(topP.is_cuda() && topP.scalar_type() == torch::kFloat32 && topP.dim() == 1 && topP.is_contiguous()
            && topP.size(0) == rows && topP.get_device() == probs.get_device(),
        "minimax_m31_tp4_topp_renorm_resident: top_p must be a contiguous float32 [rows] tensor on probs' device");
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat32 && out.dim() == 2 && out.is_contiguous()
            && out.size(0) == rows && out.size(1) == d && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0
            && out.get_device() == probs.get_device(),
        "minimax_m31_tp4_topp_renorm_resident: out must be a contiguous, 16-byte aligned float32 [rows, d] on probs' "
        "device");
    auto const wsBytesPerRow = static_cast<int64_t>(kernels::toppRenormResidentWorkspaceBytesPerRow());
    TORCH_CHECK(workspace.is_cuda() && workspace.is_contiguous() && workspace.get_device() == probs.get_device()
            && reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 16 == 0
            && workspace.numel() * workspace.element_size() >= wsBytesPerRow * rows,
        "minimax_m31_tp4_topp_renorm_resident: workspace must be a contiguous, 16-byte aligned CUDA buffer of at "
        "least ",
        wsBytesPerRow * rows, " bytes on probs' device");
    if (rows == 0 || d == 0)
    {
        return;
    }
    c10::cuda::CUDAGuard const deviceGuard{probs.device()};
    TORCH_CHECK(ctasPerRow == kernels::toppRenormResidentCtasPerRow(static_cast<int>(rows), static_cast<int>(d)),
        "minimax_m31_tp4_topp_renorm_resident: ctas_per_row must be minimax_m31_tp4_topp_renorm_resident_ctas(rows, d)"
        " (nonzero)");
    auto const stream = at::cuda::getCurrentCUDAStream(probs.get_device());
    auto const err
        = kernels::invokeToppRenormResident(probs.data_ptr<float>(), out.data_ptr<float>(), topP.data_ptr<float>(),
            static_cast<int>(rows), static_cast<int>(d), static_cast<int>(ctasPerRow), workspace.data_ptr(), stream);
    TORCH_CHECK(err == cudaSuccess, "minimax_m31_tp4_topp_renorm_resident launch failed: ", cudaGetErrorString(err));
}

//! The CTAs per row of minimax_m31_tp4_topp_renorm_resident for [rows, d] on the current device; 0 outside its
//! contract (the grid would not be resident, or a slice does not fit).
int64_t toppRenormResidentCtas(int64_t rows, int64_t d)
{
    if (rows < 1 || rows > 65535 || d < 1 || d > std::numeric_limits<int>::max())
    {
        return 0;
    }
    return kernels::toppRenormResidentCtasPerRow(static_cast<int>(rows), static_cast<int>(d));
}

//! Workspace bytes per row of minimax_m31_tp4_topp_renorm_resident.
int64_t toppRenormResidentWsBytes()
{
    return static_cast<int64_t>(kernels::toppRenormResidentWorkspaceBytesPerRow());
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_tp4_topp_renorm_resident(Tensor probs, Tensor top_p, Tensor(a!) workspace, Tensor(b!) out, "
        "int ctas_per_row) -> ()");
    // No tensor arguments: catch-all kernels, callable without a device tensor (they read the current device).
    m.def("minimax_m31_tp4_topp_renorm_resident_ctas(int rows, int d) -> int");
    m.def("minimax_m31_tp4_topp_renorm_resident_ws_bytes() -> int");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_tp4_topp_renorm_resident", &TRTLLM_MV2_NS::torch_ext::toppRenormResident);
}

TRTLLM_MV2_LIBRARY_IMPL(CompositeExplicitAutograd, m)
{
    m.impl("minimax_m31_tp4_topp_renorm_resident_ctas", &TRTLLM_MV2_NS::torch_ext::toppRenormResidentCtas);
    m.impl("minimax_m31_tp4_topp_renorm_resident_ws_bytes", &TRTLLM_MV2_NS::torch_ext::toppRenormResidentWsBytes);
}
