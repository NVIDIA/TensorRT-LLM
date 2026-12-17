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

// DEP_ROUTER_BOUNDARY (minimax_m31_nvfp4__sm_107__dep/router_fold.py): minimax_m31_add_rmsnorm_fold_route is
// minimax_m31_add_rmsnorm_fold (bit for bit its outputs) that also writes the MegaMoE stage the route-quant seat
// would write for its logits and normalized rows. DEP_ROUTER_EMIT: minimax_m31_add_rmsnorm_fold_route_emit also sends
// that stage to the MegaMoE token communication's peers (invokeAddRmsNormFoldRouteEmit).

#include "minimax_m3/csrc/m31/addRmsNormSm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <initializer_list>
#include <optional>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

bool aligned16(torch::Tensor const& t)
{
    return t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

} // namespace

//! minimax_m31_add_rmsnorm_fold(input, residual, weight, eps, q, sf, partials, logits, terms) that also writes
//! noaux_tc_fp4_quantize_stage_out(logits, bias, input (normalized), global_scale, topk, routed_scaling_factor, M,
//! topk_indices, topk_weights, fp4_out, sf_out, <empty stage>, pad_mask): the top-k ids and weights of the M rows (-1 /
//! 0 on pad-mask rows), -1 / 0 in the first topk columns of every stage row past M, and the NVFP4 rows with their
//! linear block scales. fp32Weight picks the routing weights' FP32 form (the route stage's NOAUX_TC_FP32 form).
//! With emit, the launch also sends the stage (invokeAddRmsNormFoldRouteEmit).
void addRmsNormFoldRouteLaunch(torch::Tensor& input, torch::Tensor& residual, torch::Tensor const& weight, double eps,
    std::optional<torch::Tensor> const& q, std::optional<torch::Tensor> const& sf, torch::Tensor const& partials,
    torch::Tensor& logits, int64_t terms, torch::Tensor const& bias, torch::Tensor const& globalScale,
    std::optional<torch::Tensor> const& padMask, int64_t topk, double routedScalingFactor, torch::Tensor& topkIndices,
    torch::Tensor& topkWeights, torch::Tensor& fp4Out, torch::Tensor& sfOut, bool pdl,
    TRTLLM_MV2_NS::kernels::minimaxM31::AddRmsNormEmit const* emit, bool foldLateLow, bool fp32Weight)
{
    constexpr int64_t kH = TRTLLM_MV2_NS::kernels::minimaxM31::kAddRmsNormHidden;
    TORCH_CHECK(input.is_cuda() && input.dim() == 2 && input.size(1) == kH && residual.sizes() == input.sizes()
            && weight.dim() == 1 && weight.size(0) == kH,
        "minimax_m31_add_rmsnorm_fold_route: input / residual [M, 6144], weight [6144]");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16 && residual.scalar_type() == at::kBFloat16
            && weight.scalar_type() == at::kBFloat16,
        "minimax_m31_add_rmsnorm_fold_route: bf16 input / residual / weight");
    TORCH_CHECK(aligned16(input) && aligned16(residual) && aligned16(weight),
        "minimax_m31_add_rmsnorm_fold_route: contiguous 16-byte-aligned input / residual / weight");
    int64_t const rows = input.size(0);
    TORCH_CHECK(rows <= 65535, "minimax_m31_add_rmsnorm_fold_route: at most 65535 rows");
    TORCH_CHECK(q.has_value() == sf.has_value(), "minimax_m31_add_rmsnorm_fold_route: q and sf come together");
    TORCH_CHECK(terms >= 1, "minimax_m31_add_rmsnorm_fold_route: terms >= 1");
    TORCH_CHECK(partials.dim() == 3 && partials.scalar_type() == at::kFloat && partials.is_contiguous()
            && partials.size(1) == rows && partials.size(0) >= 1 && partials.size(2) % terms == 0,
        "minimax_m31_add_rmsnorm_fold_route: partials must be a contiguous fp32 [S, M, terms x E]");
    int64_t const experts = partials.size(2) / terms;
    TORCH_CHECK(logits.dim() == 2 && logits.size(0) == rows && logits.size(1) == experts
            && logits.scalar_type() == at::kFloat && logits.is_contiguous(),
        "minimax_m31_add_rmsnorm_fold_route: logits must be a contiguous fp32 [M, E]");
    TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.dim() == 1 && bias.is_contiguous() && bias.numel() == experts
            && experts <= 256,
        "minimax_m31_add_rmsnorm_fold_route: bias must be a contiguous fp32 [E], E <= 256");
    TORCH_CHECK(globalScale.scalar_type() == at::kFloat && globalScale.numel() >= 1,
        "minimax_m31_add_rmsnorm_fold_route: global_scale must be fp32 with at least one element");
    TORCH_CHECK(topk >= 1 && topk <= 32 && topk <= experts, "minimax_m31_add_rmsnorm_fold_route: 1 <= topk <= 32, E");
    for (torch::Tensor const* t : {&topkIndices, &topkWeights, &fp4Out, &sfOut})
    {
        TORCH_CHECK(t->is_cuda() && t->dim() == 2 && t->stride(1) == 1 && t->size(0) >= rows,
            "minimax_m31_add_rmsnorm_fold_route: stage tensors must be 2-D, unit column stride, >= M rows");
    }
    TORCH_CHECK(topkIndices.scalar_type() == at::kInt && topkIndices.size(1) >= topk,
        "minimax_m31_add_rmsnorm_fold_route: topk_indices must be int32 with at least topk columns");
    TORCH_CHECK(topkWeights.scalar_type() == at::kFloat && topkWeights.size(1) >= topk,
        "minimax_m31_add_rmsnorm_fold_route: topk_weights must be fp32 with at least topk columns");
    TORCH_CHECK(fp4Out.element_size() == 1 && fp4Out.size(1) == kH / 2 && fp4Out.stride(0) % 4 == 0
            && reinterpret_cast<uintptr_t>(fp4Out.data_ptr()) % 4 == 0,
        "minimax_m31_add_rmsnorm_fold_route: fp4_out must hold H / 2 bytes per row, 4-byte aligned");
    TORCH_CHECK(sfOut.element_size() == 1 && sfOut.size(1) == kH / 16,
        "minimax_m31_add_rmsnorm_fold_route: sf_out must hold H / 16 bytes per row");
    TRTLLM_MV2_NS::kernels::minimaxM31::AddRmsNormParams p{};
    if (q.has_value())
    {
        int64_t const sfBytes = (rows + 127) / 128 * 128 * ((kH / 32 + 3) / 4 * 4);
        TORCH_CHECK(q->scalar_type() == at::kFloat8_e4m3fn && q->dim() == 2 && q->size(0) == rows && q->size(1) == kH
                && aligned16(*q),
            "minimax_m31_add_rmsnorm_fold_route: q must be a contiguous 16-byte-aligned E4M3 [M, 6144]");
        TORCH_CHECK(sf->scalar_type() == at::kByte && sf->is_contiguous() && sf->numel() >= sfBytes
                && reinterpret_cast<uintptr_t>(sf->data_ptr()) % 4 == 0,
            "minimax_m31_add_rmsnorm_fold_route: sf must be contiguous 4-byte-aligned uint8 of at least "
            "scale_bytes(M, 6144)");
        p.q = reinterpret_cast<uint64_t*>(q->data_ptr());
        p.sfWords = reinterpret_cast<uint32_t*>(sf->data_ptr());
    }
    uint8_t const* padPtr = nullptr;
    if (padMask.has_value())
    {
        TORCH_CHECK(padMask->scalar_type() == at::kByte && padMask->dim() == 1 && padMask->size(0) == rows
                && padMask->is_contiguous(),
            "minimax_m31_add_rmsnorm_fold_route: pad_mask must be a contiguous uint8 [M]");
        padPtr = padMask->data_ptr<uint8_t>();
    }
    for (torch::Tensor const* t : std::initializer_list<torch::Tensor const*>{
             &residual, &weight, &partials, &logits, &bias, &globalScale, &topkIndices, &topkWeights, &fp4Out, &sfOut})
    {
        TORCH_CHECK(
            t->device() == input.device(), "minimax_m31_add_rmsnorm_fold_route: every operand on input's device");
    }
    TORCH_CHECK((!q.has_value() || (q->device() == input.device() && sf->device() == input.device()))
            && (!padMask.has_value() || padMask->device() == input.device()),
        "minimax_m31_add_rmsnorm_fold_route: every operand on input's device");
    p.input = reinterpret_cast<__nv_bfloat16*>(input.data_ptr());
    p.residual = reinterpret_cast<__nv_bfloat16*>(residual.data_ptr());
    p.weight = reinterpret_cast<__nv_bfloat16 const*>(weight.data_ptr());
    p.numRows = static_cast<int>(rows);
    p.eps = static_cast<float>(eps);
    TRTLLM_MV2_NS::kernels::minimaxM31::AddRmsNormFold fold{};
    fold.partials = partials.data_ptr<float>();
    fold.logits = logits.data_ptr<float>();
    fold.splits = static_cast<int>(partials.size(0));
    fold.terms = static_cast<int>(terms);
    fold.experts = static_cast<int>(experts);
    fold.lateLow = foldLateLow;
    TRTLLM_MV2_NS::kernels::minimaxM31::AddRmsNormRouteQuant rq{};
    rq.bias = bias.data_ptr<float>();
    rq.globalScale = globalScale.data_ptr<float>();
    rq.padMask = padPtr;
    rq.topkIndices = topkIndices.data_ptr<int32_t>();
    rq.topkWeights = topkWeights.data_ptr<float>();
    rq.fp4 = reinterpret_cast<uint32_t*>(fp4Out.data_ptr());
    rq.sf = reinterpret_cast<uint8_t*>(sfOut.data_ptr());
    rq.indexStride = topkIndices.stride(0);
    rq.weightStride = topkWeights.stride(0);
    rq.fp4StrideWords = fp4Out.stride(0) / 4;
    rq.sfStride = sfOut.stride(0);
    rq.indexCapRows = static_cast<int>(topkIndices.size(0));
    rq.weightCapRows = static_cast<int>(topkWeights.size(0));
    rq.topk = static_cast<int>(topk);
    rq.routedScalingFactor = routedScalingFactor;
    rq.fp32Weight = fp32Weight;
    at::cuda::CUDAGuard const guard(input.device());
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream(input.get_device());
    cudaError_t const e = emit == nullptr
        ? TRTLLM_MV2_NS::kernels::minimaxM31::invokeAddRmsNormFoldRoute(p, fold, rq, pdl, stream)
        : TRTLLM_MV2_NS::kernels::minimaxM31::invokeAddRmsNormFoldRouteEmit(p, fold, rq, *emit, pdl, stream);
    TORCH_CHECK(e == cudaSuccess, "minimax_m31_add_rmsnorm_fold_route launch: ", cudaGetErrorString(e));
}

void minimaxM31AddRmsNormFoldRoute(torch::Tensor& input, torch::Tensor& residual, torch::Tensor const& weight,
    double eps, std::optional<torch::Tensor> q, std::optional<torch::Tensor> sf, torch::Tensor const& partials,
    torch::Tensor& logits, int64_t terms, torch::Tensor const& bias, torch::Tensor const& globalScale,
    std::optional<torch::Tensor> padMask, int64_t topk, double routedScalingFactor, torch::Tensor& topkIndices,
    torch::Tensor& topkWeights, torch::Tensor& fp4Out, torch::Tensor& sfOut, bool pdl, bool foldLateLow,
    bool fp32Weight)
{
    addRmsNormFoldRouteLaunch(input, residual, weight, eps, q, sf, partials, logits, terms, bias, globalScale, padMask,
        topk, routedScalingFactor, topkIndices, topkWeights, fp4Out, sfOut, pdl, nullptr, foldLateLow, fp32Weight);
}

//! The emit operand from the op's lists: peerOffsets[r] = rank r's address of a symmetric byte minus this rank's;
//! geometry = {inbox, act, sf (this rank's addresses), actRowBytes, sfRowBytes, world, expertsPerRank, capRows,
//! tagWord}.
TRTLLM_MV2_NS::kernels::minimaxM31::AddRmsNormEmit addRmsNormEmitOperand(
    c10::ArrayRef<int64_t> peerOffsets, c10::ArrayRef<int64_t> geometry)
{
    namespace mk = TRTLLM_MV2_NS::kernels::minimaxM31;
    TORCH_CHECK(geometry.size() == 9, "minimax_m31_add_rmsnorm_fold_route_emit: emit_geometry has 9 entries");
    int64_t const world = geometry[5];
    TORCH_CHECK(world >= 1 && world <= mk::kAddRmsNormEmitMaxWorld && peerOffsets.size() == static_cast<size_t>(world),
        "minimax_m31_add_rmsnorm_fold_route_emit: one peer offset per rank, at most ", mk::kAddRmsNormEmitMaxWorld,
        " ranks");
    TORCH_CHECK(
        geometry[3] > 0 && geometry[3] % 4 == 0 && geometry[4] > 0 && geometry[0] % 8 == 0 && geometry[1] % 4 == 0,
        "minimax_m31_add_rmsnorm_fold_route_emit: aligned inbox and planes");
    TORCH_CHECK(geometry[8] >= 0 && geometry[8] <= 0xFFFFFFFFLL,
        "minimax_m31_add_rmsnorm_fold_route_emit: the tag word is 32-bit");
    mk::AddRmsNormEmit emit{};
    for (int64_t r = 0; r < world; ++r)
    {
        emit.peerOffset[r] = peerOffsets[r];
    }
    emit.inbox = reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(geometry[0]));
    emit.act = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(geometry[1]));
    emit.sf = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(geometry[2]));
    emit.actRowWords = geometry[3] / 4;
    emit.sfRowBytes = geometry[4];
    emit.world = static_cast<int>(world);
    emit.expertsPerRank = static_cast<int>(geometry[6]);
    emit.capRows = static_cast<int>(geometry[7]);
    emit.tagWord = static_cast<uint32_t>(geometry[8]);
    return emit;
}

//! minimax_m31_add_rmsnorm_fold_route that also sends the stage to the token communication's peers (the fenceless
//! words and the payload of the rows to the ranks their experts live on; invokeAddRmsNormFoldRouteEmit). The token
//! communication launched next publishes the payload (its norm_emit form).
void minimaxM31AddRmsNormFoldRouteEmit(torch::Tensor& input, torch::Tensor& residual, torch::Tensor const& weight,
    double eps, std::optional<torch::Tensor> q, std::optional<torch::Tensor> sf, torch::Tensor const& partials,
    torch::Tensor& logits, int64_t terms, torch::Tensor const& bias, torch::Tensor const& globalScale,
    std::optional<torch::Tensor> padMask, int64_t topk, double routedScalingFactor, torch::Tensor& topkIndices,
    torch::Tensor& topkWeights, torch::Tensor& fp4Out, torch::Tensor& sfOut, c10::ArrayRef<int64_t> peerOffsets,
    c10::ArrayRef<int64_t> emitGeometry, bool pdl, bool fp32Weight)
{
    auto const emit = addRmsNormEmitOperand(peerOffsets, emitGeometry);
    addRmsNormFoldRouteLaunch(input, residual, weight, eps, q, sf, partials, logits, terms, bias, globalScale, padMask,
        topk, routedScalingFactor, topkIndices, topkWeights, fp4Out, sfOut, pdl, &emit, false, fp32Weight);
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_add_rmsnorm_fold_route(Tensor(a!) input, Tensor(b!) residual, Tensor weight, float eps, "
        "Tensor(c!)? q, Tensor(d!)? sf, Tensor partials, Tensor(e!) logits, int terms, Tensor bias, Tensor "
        "global_scale, Tensor? pad_mask, int topk, float routed_scaling_factor, Tensor(f!) topk_indices, Tensor(g!) "
        "topk_weights, Tensor(h!) fp4_out, Tensor(i!) sf_out, bool pdl=True, bool fold_late_low=False, bool "
        "fp32_weight=True) -> ()");
    m.def(
        "minimax_m31_add_rmsnorm_fold_route_emit(Tensor(a!) input, Tensor(b!) residual, Tensor weight, float eps, "
        "Tensor(c!)? q, Tensor(d!)? sf, Tensor partials, Tensor(e!) logits, int terms, Tensor bias, Tensor "
        "global_scale, Tensor? pad_mask, int topk, float routed_scaling_factor, Tensor(f!) topk_indices, Tensor(g!) "
        "topk_weights, Tensor(h!) fp4_out, Tensor(i!) sf_out, int[] peer_offsets, int[] emit_geometry, bool pdl=True, "
        "bool fp32_weight=True) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_add_rmsnorm_fold_route", &TRTLLM_MV2_NS::torch_ext::minimaxM31AddRmsNormFoldRoute);
    m.impl("minimax_m31_add_rmsnorm_fold_route_emit", &TRTLLM_MV2_NS::torch_ext::minimaxM31AddRmsNormFoldRouteEmit);
}
