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

// Torch bindings of the VisualGen Modeling V2 catalog GEMMs (kernels/visualGen/catalog/gemm), registered as
// vg_catalog::*. Their fakes for torch.compile live with the catalog entries
// (tensorrt_llm/_torch/visual_gen/modeling_v2/catalog/gemm/_fakes.py).

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/visualGen/catalog/gemm/gateUpSwigluNvfp4Sm120.h"
#include "tensorrt_llm/kernels/visualGen/catalog/gemm/qkvEpiFp8Sm120.h"
#include "tensorrt_llm/kernels/visualGen/common/perDevice.h"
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

namespace torch_ext::visual_gen
{

namespace
{

namespace vgk = tensorrt_llm::kernels::visual_gen;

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

// NVFP4 QKV GEMM (three planes of width W = weight.size(0) / 3) with the RMSNorm + RoPE + static-scale
// E4M3 epilogue for q/k, then the V quantize. Returns (qkv8 [3, M, W] float8_e4m3fn, scales [8] fp32,
// gemm [M, 3W] bf16 with only its v plane defined). keep_v = false lets the V quantize drop the v
// plane's L2 lines (its contents are then undefined).
std::tuple<at::Tensor, at::Tensor, at::Tensor> qkv_epi_fp8(at::Tensor const& act, at::Tensor const& weight,
    at::Tensor const& actSf, at::Tensor const& weightSf, at::Tensor const& qkvAlpha, at::Tensor const& qNorm,
    at::Tensor const& kNorm, at::Tensor const& ropeTab, at::Tensor const& ropeIdx, double smScale, bool keepV)
{
    checkSm120("qkv_epi_fp8");
    checkNvfp4Operand(act, weight, actSf, weightSf, "qkv_epi_fp8");
    CHECK_INPUT(qkvAlpha, at::ScalarType::Float);
    TORCH_CHECK(qkvAlpha.numel() == 3, "qkv_alpha must hold the three plane alphas");
    CHECK_INPUT(qNorm, at::ScalarType::BFloat16);
    CHECK_INPUT(kNorm, at::ScalarType::BFloat16);
    TORCH_CHECK(qNorm.numel() == 128 && kNorm.numel() == 128, "head_dim must be 128");
    CHECK_INPUT(ropeTab, at::ScalarType::Float);
    CHECK_INPUT(ropeIdx, at::ScalarType::Int);
    TORCH_CHECK(ropeTab.dim() == 2 && ropeTab.size(1) == 32, "rope_tab must be [entries, 32]");
    TORCH_CHECK(ropeIdx.dim() == 2 && ropeIdx.size(1) == 4, "rope_idx must be [rows, 4]");
    int64_t const m = act.size(0);
    int64_t const k = act.size(1) * 2;
    TORCH_CHECK(weight.size(0) % 3 == 0, "weight rows must be three planes");
    int64_t const n = weight.size(0) / 3;
    TORCH_CHECK(n % 128 == 0, "plane width must be a multiple of 128");
    TORCH_CHECK(k % 128 == 0, "K must be a multiple of 128");
    TORCH_CHECK(weightSf.numel() / 3 == n * (k / 16), "weight_scale must hold the three planes' scales");
    TORCH_CHECK(ropeIdx.size(0) >= m, "rope_idx rows < M");
    for (auto const* t : {&qNorm, &kNorm, &ropeTab, &ropeIdx})
    {
        TORCH_CHECK(aligned(*t, 16), "qkv_epi_fp8: 16-B alignment required");
    }

    at::cuda::OptionalCUDAGuard const deviceGuard(device_of(act));
    auto const device = act.device();
    at::Tensor qkv8 = at::detail::empty_cuda({3, m, n}, at::ScalarType::Float8_e4m3fn, device, std::nullopt);
    at::Tensor scales = at::detail::empty_cuda({8}, at::ScalarType::Float, device, std::nullopt);
    at::Tensor gemm = at::detail::empty_cuda({m, 3 * n}, at::ScalarType::BFloat16, device, std::nullopt);
    if (m == 0)
    {
        return {qkv8, scales, gemm};
    }
    auto stream = at::cuda::getCurrentCUDAStream(act.get_device());
    auto* qkv8Bytes = static_cast<uint8_t*>(qkv8.data_ptr());
    auto* vPlane = static_cast<char*>(gemm.data_ptr()) + 2 * m * n * 2;
    TORCH_CHECK(reinterpret_cast<uintptr_t>(vPlane) % 128 == 0, "the v plane must be 128-B aligned");
    int64_t const nPart = (m + 127) / 128 * (n / 128);
    at::Tensor parts = at::detail::empty_cuda({nPart}, at::ScalarType::Float, device, std::nullopt);

    int const mi = static_cast<int>(m);
    int const ni = static_cast<int>(n);
    int const ki = static_cast<int>(k);
    size_t const wsBytes = vgk::qkvEpiFp8GemmSm120(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, mi, ni, ki, nullptr, 0, stream);
    at::Tensor workspace = emptyBytes(static_cast<int64_t>(wsBytes), device);
    vgk::qkvEpiFp8GemmSm120(act.const_data_ptr(), weight.const_data_ptr(), actSf.const_data_ptr(),
        weightSf.const_data_ptr(), qkvAlpha.const_data_ptr<float>(), qNorm.const_data_ptr(), kNorm.const_data_ptr(),
        ropeTab.const_data_ptr<float>(), ropeIdx.const_data_ptr<int>(), qkv8Bytes, vPlane, parts.data_ptr<float>(), mi,
        ni, ki, static_cast<char*>(workspace.data_ptr()), static_cast<size_t>(workspace.numel()), stream);

    // One wave of 2 CTAs (512 threads each) per SM for the V quantize.
    int const smCount = vgk::smCountOf(act.get_device());
    int64_t const chunks = m * n / 8;
    int const grid = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(2 * smCount, (chunks + 511) / 512)));
    vgk::vQuantSm120(vPlane, qkv8Bytes + 2 * m * n, parts.data_ptr<float>(), static_cast<int>(nPart),
        qNorm.const_data_ptr(), kNorm.const_data_ptr(), scales.data_ptr<float>(), m * n, static_cast<float>(smScale),
        grid, !keepV, stream);
    return {qkv8, scales, gemm};
}

// gate_up NVFP4 GEMM ([value, gate]-paired, v2w-permuted weight rows) + SwiGLU + NVFP4 quantize with
// down_proj's activation global scale out_scale, into out ([ceil128(M), N / 4] uint8) and out_sf
// (ceil128(M) * N / 32 uint8, 128x4-swizzled); every row of both, padding included, is written.
void gate_up_swiglu_nvfp4(at::Tensor const& act, at::Tensor const& weight, at::Tensor const& actSf,
    at::Tensor const& weightSf, at::Tensor const& alpha, at::Tensor const& outScale, at::Tensor& out, at::Tensor& outSf)
{
    checkSm120("gate_up_swiglu_nvfp4");
    checkNvfp4Operand(act, weight, actSf, weightSf, "gate_up_swiglu_nvfp4");
    checkScalar(alpha, "alpha");
    checkScalar(outScale, "out_scale");
    CHECK_INPUT(out, at::ScalarType::Byte);
    CHECK_INPUT(outSf, at::ScalarType::Byte);
    int64_t const m = act.size(0);
    int64_t const n = weight.size(0);
    int64_t const k = act.size(1) * 2;
    TORCH_CHECK(n % 128 == 0 && k % 128 == 0, "N and K must be multiples of 128");
    TORCH_CHECK((n / 2 / 16) % 4 == 0, "N / 32 must be a multiple of 4");
    int64_t const rowsPadded = (m + 127) / 128 * 128;
    TORCH_CHECK(out.dim() == 2 && out.size(0) == rowsPadded && out.size(1) == n / 4, "out must be [ceil128(M), N / 4]");
    TORCH_CHECK(outSf.numel() == rowsPadded * (n / 32), "out_sf must hold ceil128(M) * N / 32 bytes");
    TORCH_CHECK(aligned(out, 16) && (n / 4) % 16 == 0, "out must be 16-B aligned with 16-B rows");
    if (m == 0)
    {
        return;
    }
    at::cuda::OptionalCUDAGuard const deviceGuard(device_of(act));
    auto stream = at::cuda::getCurrentCUDAStream(act.get_device());
    vgk::gateUpSwigluNvfp4Sm120(act.const_data_ptr(), weight.const_data_ptr(), actSf.const_data_ptr(),
        weightSf.const_data_ptr(), alpha.const_data_ptr<float>(), outScale.const_data_ptr<float>(),
        out.data_ptr<uint8_t>(), outSf.data_ptr<uint8_t>(), static_cast<int>(m), static_cast<int>(n),
        static_cast<int>(k), static_cast<int>(rowsPadded), stream);
}

} // namespace torch_ext::visual_gen

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(vg_catalog, m)
{
    m.def(
        "qkv_epi_fp8(Tensor act, Tensor weight, Tensor act_sf, Tensor weight_sf, Tensor qkv_alpha, "
        "Tensor q_norm, Tensor k_norm, Tensor rope_tab, Tensor rope_idx, float sm_scale, bool keep_v) "
        "-> (Tensor, Tensor, Tensor)");
    m.def(
        "gate_up_swiglu_nvfp4(Tensor act, Tensor weight, Tensor act_sf, Tensor weight_sf, Tensor alpha, "
        "Tensor out_scale, Tensor(a!) out, Tensor(b!) out_sf) -> ()");
}

TORCH_LIBRARY_IMPL(vg_catalog, CUDA, m)
{
    m.impl("qkv_epi_fp8", &tensorrt_llm::torch_ext::visual_gen::qkv_epi_fp8);
    m.impl("gate_up_swiglu_nvfp4", &tensorrt_llm::torch_ext::visual_gen::gate_up_swiglu_nvfp4);
}
