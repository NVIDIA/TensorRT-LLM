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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/csrc/mcAllreduceNormOrderedSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

//! Whether `t` lives on `device` and starts on a 16-byte boundary (the kernel's vector accesses).
bool onDeviceAligned(at::Tensor const& t, c10::Device device)
{
    return t.device() == device && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

} // namespace

//! kernels::launchMcAllreduceNormOrdered: [normed, updated residual], plus [E4M3 rows, swizzled UE8M0 scales] with
//! `quant`. `b1` (int32 words: the S1 = H / 1024 stage tiles of N1 = 4 `b1Qs` columns, then the [M][H / 16]
//! E4M3 scale bytes) and `b1Scale` (the MoE layer's fc31_input_scale, f32 [1]): also write the NVFP4 image.
std::vector<at::Tensor> mcAllreduceNormOrdered(at::Tensor const& x, std::optional<at::Tensor> const& x2,
    at::Tensor const& residual, at::Tensor const& normWeight, double eps, at::Tensor& wsUc, int64_t wsMcPtr,
    at::Tensor& flags, int64_t rank, int64_t world, int64_t cluster, bool pdl, int64_t maxt, int64_t prepushed,
    int64_t opts, std::optional<at::Tensor> const& b1, std::optional<at::Tensor> const& b1Scale, int64_t b1Qs,
    bool quant)
{
    TORCH_CHECK(cluster == kernels::kMcArCluster, "minimax_m31_tp8_mc_allreduce_norm_ordered: cluster must be ",
        kernels::kMcArCluster, ", got ", cluster);
    TORCH_CHECK(world >= 1 && world <= kernels::kMcArMaxRanks && rank >= 0 && rank < world, "invalid rank ", rank,
        " / world ", world);
    TORCH_CHECK(prepushed >= 0 && prepushed <= 3, "prepushed must be 0..3");
    TORCH_CHECK(residual.is_cuda(), "residual must be a CUDA tensor");
    c10::Device const device = residual.device();
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2 && onDeviceAligned(x, device),
        "x must be a contiguous, 16-byte aligned 2-D bf16 tensor on residual's device");
    TORCH_CHECK(residual.dim() == 2 && residual.size(0) >= 1 && residual.size(0) <= std::min<int64_t>(48, maxt)
            && residual.scalar_type() == at::kBFloat16 && residual.is_contiguous() && residual.sizes() == x.sizes()
            && onDeviceAligned(residual, device),
        "residual must be a contiguous, 16-byte aligned bf16 tensor shaped like x, 1..min(48, bucket) rows");
    int64_t const m = residual.size(0);
    int64_t const h = residual.size(1);
    TORCH_CHECK(h % (kernels::kMcArCluster * 8) == 0 && h / kernels::kMcArCluster / 8 <= kernels::kMcArThreads,
        "unsupported hidden size ", h);
    TORCH_CHECK(normWeight.scalar_type() == at::kBFloat16 && normWeight.numel() == h && normWeight.is_contiguous()
            && onDeviceAligned(normWeight, device),
        "norm_w must be a contiguous, 16-byte aligned bf16 [H] tensor on residual's device");
    // Two parities of [maxt][world][H / 2] words, and a second such set for prepushed 3.
    int64_t const wsWords = (prepushed == 3 ? 4 : 2) * maxt * world * (h / 2);
    TORCH_CHECK(wsUc.scalar_type() == at::kInt && wsUc.is_contiguous() && onDeviceAligned(wsUc, device)
            && wsUc.numel() >= wsWords,
        "ws_uc must be a contiguous, 16-byte aligned int32 tensor on residual's device of at least ", wsWords,
        " words");
    TORCH_CHECK(wsMcPtr % 16 == 0, "ws_mc_ptr must be 16-byte aligned");
    TORCH_CHECK(flags.scalar_type() == at::kInt && flags.is_contiguous() && flags.device() == device
            && flags.numel() >= maxt * kernels::kMcArCluster,
        "flags must be a contiguous int32 tensor on residual's device of at least bucket * 8 counters");
    kernels::McAllreduceNormParams p;
    if (x2.has_value())
    {
        TORCH_CHECK(x2->scalar_type() == at::kBFloat16 && x2->is_contiguous() && x2->sizes() == residual.sizes()
                && onDeviceAligned(*x2, device),
            "x2 must be a contiguous, 16-byte aligned bf16 tensor shaped like residual on its device");
        p.x2 = reinterpret_cast<__nv_bfloat16 const*>(x2->data_ptr());
    }
    if (b1.has_value())
    {
        TORCH_CHECK(b1Scale.has_value() && b1Scale->scalar_type() == at::kFloat && b1Scale->numel() == 1
                && b1Scale->device() == device,
            "b1_scale must be an f32 [1] tensor on residual's device");
        TORCH_CHECK(h % 1024 == 0 && m <= 8 && (b1Qs == 4 || b1Qs == 8) && m <= b1Qs, "b1: unsupported shape");
        int64_t const words = ((h / 1024) * 4 * b1Qs * 128 + m * (h / 16)) / 4;
        TORCH_CHECK(b1->scalar_type() == at::kInt && b1->is_contiguous() && b1->numel() >= words
                && onDeviceAligned(*b1, device),
            "b1 must be a contiguous, 16-byte aligned int32 tensor on residual's device of at least ", words, " words");
        p.outB1 = reinterpret_cast<uint32_t*>(b1->data_ptr<int32_t>());
        p.b1Scale = b1Scale->data_ptr<float>();
        p.b1Qs = static_cast<int32_t>(b1Qs);
    }
    c10::cuda::CUDAGuard const deviceGuard{residual.device()};
    auto outNormed = torch::empty_like(residual);
    auto outResidual = torch::empty_like(residual);
    TORCH_CHECK(!quant || h % 128 == 0, "MXFP8 output needs H % 128 == 0");
    auto outQ = quant ? torch::empty({m, h}, residual.options().dtype(at::kFloat8_e4m3fn)) : at::Tensor();
    auto outSf
        = quant ? torch::empty({(m + 127) / 128 * 128 * (h / 32)}, residual.options().dtype(at::kByte)) : at::Tensor();
    p.outQ = quant ? reinterpret_cast<uint8_t*>(outQ.data_ptr()) : nullptr;
    p.outSf = quant ? outSf.data_ptr<uint8_t>() : nullptr;
    p.x = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr());
    p.numTokens = static_cast<int32_t>(m);
    p.hidden = static_cast<int32_t>(h);
    p.residual = reinterpret_cast<__nv_bfloat16 const*>(residual.data_ptr());
    p.normWeight = reinterpret_cast<__nv_bfloat16 const*>(normWeight.data_ptr());
    p.eps = static_cast<float>(eps);
    p.wsUc = wsUc.data_ptr<int32_t>();
    p.wsMc = reinterpret_cast<int32_t*>(wsMcPtr);
    p.flags = flags.data_ptr<int32_t>();
    p.rank = static_cast<int32_t>(rank);
    p.world = static_cast<int32_t>(world);
    p.outNormed = reinterpret_cast<__nv_bfloat16*>(outNormed.data_ptr());
    p.outResidual = reinterpret_cast<__nv_bfloat16*>(outResidual.data_ptr());
    p.prepushed = static_cast<int32_t>(prepushed);
    cudaError_t const err = kernels::launchMcAllreduceNormOrdered(
        p, static_cast<int>(maxt), static_cast<int>(opts), pdl, at::cuda::getCurrentCUDAStream(residual.get_device()));
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TORCH_CHECK(false, "minimax_m31_tp8_mc_allreduce_norm_ordered (bucket ", maxt, ", opts ", opts,
            ") launch failed: ", cudaGetErrorString(err));
    }
    if (quant)
    {
        return {outNormed, outResidual, outQ, outSf};
    }
    return {outNormed, outResidual};
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_tp8_mc_allreduce_norm_ordered(Tensor x, Tensor? x2, Tensor residual, Tensor norm_w, float eps, "
        "Tensor(a!) ws_uc, int ws_mc_ptr, Tensor(b!) flags, int rank, int world, int cluster, bool pdl, int maxt, "
        "int prepushed, int opts, Tensor(c!)? b1, Tensor? b1_scale, int b1_qs, bool quant) -> Tensor[]");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_tp8_mc_allreduce_norm_ordered", &TRTLLM_MV2_NS::torch_ext::mcAllreduceNormOrdered);
}
