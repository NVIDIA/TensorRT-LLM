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

// Torch bindings of the FLUX.3 family GEMMs (kernels/visualGen/flux3), registered as vg_flux3::*. Their fakes for
// torch.compile live with the family's op entries
// (tensorrt_llm/_torch/visual_gen/modeling_v2/models/flux3/ops/_fakes.py).

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/visualGen/flux3/flux3AdalnNvfp4Sm120.h"
#include "tensorrt_llm/kernels/visualGen/flux3/flux3Fp8RowwiseGemmSm120.h"
#include "tensorrt_llm/kernels/visualGen/flux3/flux3PairResidualSm120.h"
#include "tensorrt_llm/thop/thUtils.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/EmptyTensor.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext::flux3
{

namespace
{

namespace kf = tensorrt_llm::kernels::flux3;

bool aligned(at::Tensor const& t, uintptr_t bytes)
{
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
}

int64_t swizzledSfBytes(int64_t rows, int64_t k)
{
    return (rows + 127) / 128 * 128 * ((k / 16 + 3) / 4 * 4);
}

void checkSm120(char const* op)
{
    TORCH_CHECK(tensorrt_llm::common::getSMVersion() / 10 == 12, op, " requires SM12x");
}

at::Tensor emptyBytes(int64_t bytes, at::Device device)
{
    return at::detail::empty_cuda({std::max<int64_t>(bytes, 16)}, at::ScalarType::Byte, device, std::nullopt);
}

void checkNvfp4Operand(at::Tensor const& act, at::Tensor const& weight, at::Tensor const& actSf,
    at::Tensor const& weightSf, char const* what)
{
    CHECK_INPUT(act, FLOAT4_E2M1X2);
    CHECK_INPUT(weight, FLOAT4_E2M1X2);
    CHECK_INPUT(actSf, SF_DTYPE);
    CHECK_INPUT(weightSf, SF_DTYPE);
    TORCH_CHECK(act.dim() == 2 && weight.dim() == 2, what, ": activation and weight must be matrices");
    TORCH_CHECK(act.size(1) == weight.size(1), what, ": K mismatch");
    int64_t const k = act.size(1) * 2;
    TORCH_CHECK(actSf.numel() >= swizzledSfBytes(act.size(0), k), what,
        ": activation scales shorter than the padded swizzled rectangle");
    TORCH_CHECK(weightSf.numel() >= swizzledSfBytes(weight.size(0), k), what,
        ": weight scales shorter than the padded swizzled rectangle");
}

void checkScalar(at::Tensor const& t, char const* what)
{
    CHECK_INPUT(t, at::ScalarType::Float);
    TORCH_CHECK(t.numel() == 1, what, " must hold exactly one element");
}

} // namespace

// out = x + gate[gate_index] * (attn_out(attn) + down(down_act)) as [M, N] bf16, one launch. down_act /
// attn_act: [M, K / 2] NVFP4 activations with their swizzled scales; gate: bf16 [R, N] row table;
// gate_index: uint8 or bool [M] (row 1 where true), or None (row 0). workspace: uint8, at least
// kPairResidualWorkspaceBytes, zero-filled once before its first use (outside graph capture) and then
// owned by this op. t256 / along_n pick the tile instance and the AlongN raster (bitwise equal).
at::Tensor nvfp4_pair_residual(at::Tensor const& downAct, at::Tensor const& downWeight, at::Tensor const& downActSf,
    at::Tensor const& downWeightSf, at::Tensor const& downAlpha, at::Tensor const& attnAct,
    at::Tensor const& attnWeight, at::Tensor const& attnActSf, at::Tensor const& attnWeightSf,
    at::Tensor const& attnAlpha, at::Tensor const& x, at::Tensor const& gate,
    std::optional<at::Tensor> const& gateIndex, at::Tensor& workspace, bool t256, bool alongN)
{
    checkSm120("nvfp4_pair_residual");
    checkNvfp4Operand(downAct, downWeight, downActSf, downWeightSf, "nvfp4_pair_residual (down)");
    checkNvfp4Operand(attnAct, attnWeight, attnActSf, attnWeightSf, "nvfp4_pair_residual (attn_out)");
    checkScalar(downAlpha, "down_alpha");
    checkScalar(attnAlpha, "attn_alpha");
    int64_t const m = downAct.size(0);
    int64_t const n = downWeight.size(0);
    TORCH_CHECK(attnAct.size(0) == m, "both groups must have the same M");
    TORCH_CHECK(attnWeight.size(0) == n, "both groups must have the same N");
    TORCH_CHECK(n % 128 == 0, "N must be a multiple of 128");
    TORCH_CHECK(downAct.size(1) * 2 % 128 == 0 && attnAct.size(1) * 2 % 128 == 0, "K must be a multiple of 128");
    CHECK_INPUT(x, at::ScalarType::BFloat16);
    CHECK_INPUT(gate, at::ScalarType::BFloat16);
    TORCH_CHECK(x.dim() == 2 && x.size(0) == m && x.size(1) == n, "x must be [M, N]");
    TORCH_CHECK(gate.dim() == 2 && gate.size(0) >= 1 && gate.size(1) == n, "gate must be [R, N]");
    TORCH_CHECK(aligned(x, 16) && aligned(gate, 16), "x and gate must be 16-B aligned");
    uint8_t const* index = nullptr;
    if (gateIndex.has_value())
    {
        auto const& gi = gateIndex.value();
        TORCH_CHECK(gi.is_cuda() && gi.is_contiguous(), "gate_index must be a contiguous CUDA tensor");
        TORCH_CHECK(gi.scalar_type() == at::ScalarType::Byte || gi.scalar_type() == at::ScalarType::Bool,
            "gate_index must be uint8 or bool");
        TORCH_CHECK(gi.numel() >= m, "gate_index needs one entry per row");
        TORCH_CHECK(gate.size(0) <= 255, "a gate table indexed by uint8 has at most 255 rows");
        // A bool index reads row 1 where true; a uint8 index reads row index[i] (values are not checked on the host).
        TORCH_CHECK(
            gate.size(0) >= 2, "a gate_index row picker needs a gate table of at least 2 rows, got ", gate.size(0));
        index = static_cast<uint8_t const*>(gi.data_ptr());
    }
    CHECK_INPUT(workspace, at::ScalarType::Byte);
    TORCH_CHECK(static_cast<size_t>(workspace.numel()) >= kf::kPairResidualWorkspaceBytes,
        "workspace must hold kPairResidualWorkspaceBytes");

    at::cuda::OptionalCUDAGuard const deviceGuard(device_of(downAct));
    auto const device = downAct.device();
    at::Tensor mlpY = at::detail::empty_cuda({m, n}, at::ScalarType::BFloat16, device, std::nullopt);
    at::Tensor out = at::detail::empty_cuda({m, n}, at::ScalarType::BFloat16, device, std::nullopt);
    if (m == 0)
    {
        return out;
    }
    auto stream = at::cuda::getCurrentCUDAStream(downAct.get_device());
    kf::nvfp4PairResidualSm120(downAct.const_data_ptr(), downWeight.const_data_ptr(), downActSf.const_data_ptr(),
        downWeightSf.const_data_ptr(), downAlpha.const_data_ptr<float>(), mlpY.data_ptr(), attnAct.const_data_ptr(),
        attnWeight.const_data_ptr(), attnActSf.const_data_ptr(), attnWeightSf.const_data_ptr(),
        attnAlpha.const_data_ptr<float>(), x.const_data_ptr(), gate.const_data_ptr(), index, out.data_ptr(),
        static_cast<int>(m), static_cast<int>(n), static_cast<int>(downAct.size(1) * 2),
        static_cast<int>(attnAct.size(1) * 2), workspace.data_ptr(), static_cast<size_t>(workspace.numel()), t256,
        alongN, stream);
    return out;
}

// bf16 [M, N] = BF16(sw * (sx * (a @ b^T))): a E4M3 [M, K], b E4M3 [N, K], sx fp32 [M], sw fp32 [N].
// arm: 1 = Pingpong 128x128x64, 3 = Cooperative 128x256x64, 4 = Cooperative 256x128x64.
at::Tensor fp8r_gemm(at::Tensor const& a, at::Tensor const& b, at::Tensor const& sx, at::Tensor const& sw, int64_t arm)
{
    checkSm120("fp8r_gemm");
    CHECK_INPUT(a, at::ScalarType::Float8_e4m3fn);
    CHECK_INPUT(b, at::ScalarType::Float8_e4m3fn);
    CHECK_INPUT(sx, at::ScalarType::Float);
    CHECK_INPUT(sw, at::ScalarType::Float);
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be matrices");
    int64_t const m = a.size(0);
    int64_t const k = a.size(1);
    int64_t const n = b.size(0);
    TORCH_CHECK(b.size(1) == k, "K mismatch");
    TORCH_CHECK(sx.numel() == m && sw.numel() == n, "sx must hold M and sw N scales");
    TORCH_CHECK(k % 16 == 0 && n % 8 == 0, "K must be a multiple of 16 and N of 8");
    TORCH_CHECK(arm == 1 || arm == 3 || arm == 4, "arm must be 1, 3 or 4");
    at::cuda::OptionalCUDAGuard const deviceGuard(device_of(a));
    at::Tensor d = at::detail::empty_cuda({m, n}, at::ScalarType::BFloat16, a.device(), std::nullopt);
    if (m == 0)
    {
        return d;
    }
    auto stream = at::cuda::getCurrentCUDAStream(a.get_device());
    int const mi = static_cast<int>(m);
    int const ni = static_cast<int>(n);
    int const ki = static_cast<int>(k);
    int const armi = static_cast<int>(arm);
    size_t const wsBytes
        = kf::fp8RowwiseGemmSm120(nullptr, nullptr, nullptr, nullptr, nullptr, mi, ni, ki, armi, nullptr, 0, stream);
    at::Tensor workspace = emptyBytes(static_cast<int64_t>(wsBytes), a.device());
    kf::fp8RowwiseGemmSm120(a.const_data_ptr(), b.const_data_ptr(), sx.const_data_ptr<float>(),
        sw.const_data_ptr<float>(), d.data_ptr(), mi, ni, ki, armi, static_cast<char*>(workspace.data_ptr()),
        static_cast<size_t>(workspace.numel()), stream);
    return d;
}

// LayerNorm (identity affine) + adaLN modulate + NVFP4 quantize of x [..., 3072] bf16 with the warp-
// per-row kernel. scale / shift: [1, R, D] bf16 tables (unit last stride, 16-B aligned rows); select:
// [M] bool (row 1 where true) or uint8 (row index), or None (row 0). Returns (fp4 [M, D / 2] uint8,
// sf [ceil128(M) * D / 16] uint8, 128x4-swizzled, padding rows zero).
std::tuple<at::Tensor, at::Tensor> adaln_nvfp4_warp(at::Tensor const& x, std::optional<at::Tensor> const& select,
    at::Tensor const& scale, at::Tensor const& shift, at::Tensor const& globalScale, double eps)
{
    checkSm120("adaln_nvfp4_warp");
    CHECK_INPUT(x, at::ScalarType::BFloat16);
    TORCH_CHECK(x.size(-1) == kf::kAdalnHidden, "the adaLN head serves D = 3072");
    TORCH_CHECK(aligned(x, 16), "x must be 16-B aligned");
    checkScalar(globalScale, "global_scale");
    for (auto const* t : {&scale, &shift})
    {
        TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::ScalarType::BFloat16, "scale / shift must be CUDA bf16");
        TORCH_CHECK(t->dim() == 3 && t->size(0) == 1 && t->size(2) == kf::kAdalnHidden && t->stride(2) == 1,
            "scale / shift must be [1, R, D] with a unit last stride");
        TORCH_CHECK(aligned(*t, 16), "scale / shift must be 16-B aligned");
    }
    int64_t const m = x.numel() / kf::kAdalnHidden;
    uint8_t const* sel = nullptr;
    bool selectIsIndex = false;
    if (select.has_value())
    {
        auto const& s = select.value();
        TORCH_CHECK(s.is_cuda() && s.is_contiguous() && s.numel() == m, "select must hold one entry per row");
        TORCH_CHECK(s.scalar_type() == at::ScalarType::Bool || s.scalar_type() == at::ScalarType::Byte,
            "select must be bool or uint8");
        TORCH_CHECK(
            (scale.stride(1) * 2) % 16 == 0 && (shift.stride(1) * 2) % 16 == 0, "table rows must be 16-B aligned");
        // A bool select reads row 1 where true; a uint8 select reads row select[i] (values not checked on the host).
        TORCH_CHECK(scale.size(1) >= 2 && shift.size(1) >= 2,
            "a select row picker needs scale / shift tables of at least 2 rows, got ", scale.size(1), " and ",
            shift.size(1));
        selectIsIndex = s.scalar_type() == at::ScalarType::Byte;
        sel = static_cast<uint8_t const*>(s.data_ptr());
    }
    at::cuda::OptionalCUDAGuard const deviceGuard(device_of(x));
    auto const device = x.device();
    int64_t const padded = (m + 127) / 128 * 128;
    at::Tensor fp4 = at::detail::empty_cuda({m, kf::kAdalnHidden / 2}, at::ScalarType::Byte, device, std::nullopt);
    at::Tensor sf
        = at::detail::empty_cuda({padded * (kf::kAdalnHidden / 16)}, at::ScalarType::Byte, device, std::nullopt);
    if (m == 0)
    {
        return {fp4, sf};
    }
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    kf::adalnNvfp4WarpSm120(x.const_data_ptr(), sel, selectIsIndex, scale.const_data_ptr(), shift.const_data_ptr(),
        scale.stride(1), shift.stride(1), globalScale.const_data_ptr<float>(), fp4.data_ptr<uint8_t>(),
        sf.data_ptr<uint8_t>(), static_cast<int>(m), static_cast<float>(eps), stream);
    return {fp4, sf};
}

} // namespace torch_ext::flux3

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(vg_flux3, m)
{
    m.def(
        "nvfp4_pair_residual(Tensor down_act, Tensor down_weight, Tensor down_act_sf, Tensor down_weight_sf, "
        "Tensor down_alpha, Tensor attn_act, Tensor attn_weight, Tensor attn_act_sf, Tensor attn_weight_sf, "
        "Tensor attn_alpha, Tensor x, Tensor gate, Tensor? gate_index, Tensor(a!) workspace, bool t256, "
        "bool along_n) -> Tensor");
    m.def("fp8r_gemm(Tensor a, Tensor b, Tensor sx, Tensor sw, int arm) -> Tensor");
    m.def(
        "adaln_nvfp4_warp(Tensor x, Tensor? select, Tensor scale, Tensor shift, Tensor global_scale, "
        "float eps) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(vg_flux3, CUDA, m)
{
    m.impl("nvfp4_pair_residual", &tensorrt_llm::torch_ext::flux3::nvfp4_pair_residual);
    m.impl("fp8r_gemm", &tensorrt_llm::torch_ext::flux3::fp8r_gemm);
    m.impl("adaln_nvfp4_warp", &tensorrt_llm::torch_ext::flux3::adaln_nvfp4_warp);
}
