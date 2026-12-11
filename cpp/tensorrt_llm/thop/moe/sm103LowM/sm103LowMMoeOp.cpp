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

#include "tensorrt_llm/kernels/moe/sm103LowM/sm103LowMMoe.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <algorithm>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>
#include <optional>
#include <torch/library.h>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

namespace sm103Moe = kernels::sm103LowMMoe;

void checkSameDevice(at::Device const& expected, at::Tensor const& tensor, char const* opName, char const* argName)
{
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == expected, opName, ": ", argName, " must be on launch device ",
        expected, " (got ", tensor.device(), ")");
}

bool sm103LowMMoeSupported()
{
    return sm103Moe::isSupported();
}

void sm103BuildTile8Tables(at::Tensor const& topkIds, int64_t localOffset, int64_t localNum, at::Tensor& e2p,
    at::Tensor& p2t, at::Tensor& ctaBatch, at::Tensor& ctaLimit, at::Tensor& numCtas, bool enablePdl)
{
    TORCH_CHECK(topkIds.is_cuda() && topkIds.scalar_type() == at::kInt && topkIds.dim() == 2 && topkIds.is_contiguous(),
        "sm103_build_tile8_tables: topk_ids must be contiguous CUDA int32 [M, top_k]");
    at::Device const dev = topkIds.device();
    checkSameDevice(dev, e2p, "sm103_build_tile8_tables", "e2p");
    checkSameDevice(dev, p2t, "sm103_build_tile8_tables", "p2t");
    checkSameDevice(dev, ctaBatch, "sm103_build_tile8_tables", "cta_batch");
    checkSameDevice(dev, ctaLimit, "sm103_build_tile8_tables", "cta_limit");
    checkSameDevice(dev, numCtas, "sm103_build_tile8_tables", "num_ctas");

    TORCH_CHECK(localNum > 0 && localNum <= sm103Moe::kMaxTile8Experts,
        "sm103_build_tile8_tables: local_num must be in (0, ", sm103Moe::kMaxTile8Experts, "]");
    int64_t const nRoutes = topkIds.numel();
    int64_t const fill = std::min<int64_t>(localNum, nRoutes);
    int64_t const reqCtas = (nRoutes == 0) ? 0 : (fill + (nRoutes - fill) / sm103Moe::kTileN);

    TORCH_CHECK(e2p.scalar_type() == at::kInt && e2p.is_contiguous() && e2p.numel() >= nRoutes,
        "sm103_build_tile8_tables: e2p must be contiguous CUDA int32 with >= M*top_k elements");
    TORCH_CHECK(p2t.scalar_type() == at::kInt && p2t.is_contiguous() && ctaBatch.scalar_type() == at::kInt
            && ctaBatch.is_contiguous() && ctaLimit.scalar_type() == at::kInt && ctaLimit.is_contiguous()
            && numCtas.scalar_type() == at::kInt && numCtas.is_contiguous() && numCtas.numel() >= 1,
        "sm103_build_tile8_tables: output tables must be contiguous CUDA int32 tensors");
    TORCH_CHECK(ctaBatch.numel() >= reqCtas && ctaLimit.numel() >= reqCtas && p2t.numel() >= reqCtas * sm103Moe::kTileN,
        "sm103_build_tile8_tables: routing table buffers are too small for required tile-8 capacity (", reqCtas,
        " CTAs)");

    c10::cuda::CUDAGuard const deviceGuard(dev);
    sm103Moe::BuildTile8TablesParams params{};
    params.topkIds = topkIds.data_ptr<int32_t>();
    params.numTokens = static_cast<int32_t>(topkIds.size(0));
    params.topK = static_cast<int32_t>(topkIds.size(1));
    params.localOffset = static_cast<int32_t>(localOffset);
    params.localNum = static_cast<int32_t>(localNum);
    params.e2p = e2p.data_ptr<int32_t>();
    params.p2t = p2t.data_ptr<int32_t>();
    params.ctaBatch = ctaBatch.data_ptr<int32_t>();
    params.ctaLimit = ctaLimit.data_ptr<int32_t>();
    params.numCtasPtr = numCtas.data_ptr<int32_t>();
    params.enablePdl = enablePdl;

    sm103Moe::runBuildTile8Tables(params, at::cuda::getCurrentCUDAStream(dev.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm103LowMMoeFc1(at::Tensor const& xq, at::Tensor const& xsf, at::Tensor const& p2t, at::Tensor const& ctaBatch,
    at::Tensor const& ctaLimit, at::Tensor const& numCtas, int64_t maxCtas, at::Tensor const& w31,
    at::Tensor const& w31Sf, at::Tensor const& scaleC, at::Tensor const& alpha1,
    std::optional<at::Tensor> const& clampLim, at::Tensor& hWs, at::Tensor& hsf8x4Ws, bool compactM2, int64_t gridCtas,
    int64_t l2Promo, bool enablePdl, int64_t pdlKt)
{
    TORCH_CHECK(w31.is_cuda() && w31.dim() == 3 && w31.scalar_type() == at::kByte && w31.is_contiguous(),
        "sm103_lowm_moe_fc1: w31 must be contiguous CUDA uint8 [E, 2*I, H/2]");
    at::Device const dev = w31.device();
    checkSameDevice(dev, xq, "sm103_lowm_moe_fc1", "xq");
    checkSameDevice(dev, xsf, "sm103_lowm_moe_fc1", "xsf");
    checkSameDevice(dev, p2t, "sm103_lowm_moe_fc1", "p2t");
    checkSameDevice(dev, ctaBatch, "sm103_lowm_moe_fc1", "cta_batch");
    checkSameDevice(dev, ctaLimit, "sm103_lowm_moe_fc1", "cta_limit");
    checkSameDevice(dev, numCtas, "sm103_lowm_moe_fc1", "num_ctas");
    checkSameDevice(dev, w31Sf, "sm103_lowm_moe_fc1", "w31_sf");
    checkSameDevice(dev, scaleC, "sm103_lowm_moe_fc1", "scale_c");
    checkSameDevice(dev, alpha1, "sm103_lowm_moe_fc1", "alpha1");
    checkSameDevice(dev, hWs, "sm103_lowm_moe_fc1", "h_ws");
    checkSameDevice(dev, hsf8x4Ws, "sm103_lowm_moe_fc1", "hsf_8x4_ws");

    TORCH_CHECK(xq.dim() == 2 && xq.scalar_type() == at::kByte && xq.is_contiguous(),
        "sm103_lowm_moe_fc1: xq must be contiguous CUDA uint8 [M, H/2]");
    TORCH_CHECK(xsf.dim() == 2 && xsf.scalar_type() == at::kByte && xsf.is_contiguous(),
        "sm103_lowm_moe_fc1: xsf must be contiguous CUDA uint8 [M, H/16]");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(xq.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(xsf.data_ptr()) % 4 == 0,
        "sm103_lowm_moe_fc1: xq must be 16-byte aligned and xsf 4-byte aligned");
    TORCH_CHECK(!compactM2 || xq.size(0) <= 2, "sm103_lowm_moe_fc1: compact_m2 requires xq.size(0) <= 2");
    TORCH_CHECK(w31Sf.scalar_type() == at::kByte && w31Sf.is_contiguous()
            && reinterpret_cast<uintptr_t>(w31Sf.data_ptr()) % 16 == 0,
        "sm103_lowm_moe_fc1: w31_sf must be 16-byte aligned contiguous CUDA uint8");
    TORCH_CHECK(p2t.scalar_type() == at::kInt && p2t.is_contiguous() && ctaBatch.scalar_type() == at::kInt
            && ctaBatch.is_contiguous() && ctaLimit.scalar_type() == at::kInt && ctaLimit.is_contiguous()
            && numCtas.scalar_type() == at::kInt && numCtas.is_contiguous() && numCtas.numel() >= 1,
        "sm103_lowm_moe_fc1: routing tables must be contiguous CUDA int32 tensors");
    TORCH_CHECK(scaleC.scalar_type() == at::kFloat && scaleC.is_contiguous() && alpha1.scalar_type() == at::kFloat
            && alpha1.is_contiguous(),
        "sm103_lowm_moe_fc1: scale_c and alpha1 must be contiguous CUDA float32 tensors");
    TORCH_CHECK(hWs.dim() == 2 && hWs.scalar_type() == at::kByte && hWs.is_contiguous()
            && hsf8x4Ws.scalar_type() == at::kByte && hsf8x4Ws.is_contiguous(),
        "sm103_lowm_moe_fc1: h_ws [rows, I/2] and hsf_8x4_ws must be contiguous CUDA uint8 tensors");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(hWs.data_ptr()) % 8 == 0,
        "sm103_lowm_moe_fc1: h_ws must be 8-byte aligned for v2.b32 stores");

    int64_t const numLocalExperts = w31.size(0);
    int64_t const hiddenSize = w31.size(2) * 2;
    int64_t const interSize = w31.size(1) / 2;
    TORCH_CHECK(maxCtas > 0 && numLocalExperts > 0 && hiddenSize > 0 && (hiddenSize % 512) == 0 && interSize > 0
            && (interSize % 64) == 0 && xq.size(1) * 2 == hiddenSize && xsf.size(0) == xq.size(0)
            && xsf.size(1) == hiddenSize / 16 && w31.size(1) == interSize * 2,
        "sm103_lowm_moe_fc1: invalid max_ctas or hidden/intermediate dimensions");
    TORCH_CHECK(p2t.numel() >= maxCtas * sm103Moe::kTileN && ctaBatch.numel() >= maxCtas && ctaLimit.numel() >= maxCtas,
        "sm103_lowm_moe_fc1: routing table buffers are smaller than max_ctas");
    TORCH_CHECK(scaleC.numel() >= numLocalExperts && alpha1.numel() >= numLocalExperts,
        "sm103_lowm_moe_fc1: scale_c/alpha1 buffers are smaller than local experts");
    TORCH_CHECK(static_cast<int64_t>(w31Sf.nbytes()) >= numLocalExperts * 2 * interSize * (hiddenSize / 16),
        "sm103_lowm_moe_fc1: w31_sf buffer is too small");
    TORCH_CHECK(hWs.size(0) >= maxCtas * sm103Moe::kTileN && hWs.size(1) == interSize / 2
            && static_cast<int64_t>(hsf8x4Ws.nbytes()) >= maxCtas * (interSize / 64) * 32,
        "sm103_lowm_moe_fc1: h_ws/hsf_8x4_ws workspace buffers are too small for max_ctas");

    float const* clampPtr = nullptr;
    if (clampLim.has_value() && clampLim->defined())
    {
        checkSameDevice(dev, *clampLim, "sm103_lowm_moe_fc1", "clamp_lim");
        TORCH_CHECK(
            clampLim->scalar_type() == at::kFloat && clampLim->is_contiguous() && clampLim->numel() >= numLocalExperts,
            "sm103_lowm_moe_fc1: clamp_lim must be contiguous CUDA float32 with >= local experts");
        clampPtr = clampLim->data_ptr<float>();
    }

    c10::cuda::CUDAGuard const deviceGuard(dev);
    sm103Moe::LowMFc1Params params{};
    params.xq = xq.data_ptr<uint8_t>();
    params.xsf = xsf.data_ptr<uint8_t>();
    params.p2t = p2t.data_ptr<int32_t>();
    params.ctaBatch = ctaBatch.data_ptr<int32_t>();
    params.ctaLimit = ctaLimit.data_ptr<int32_t>();
    params.numCtasPtr = numCtas.data_ptr<int32_t>();
    params.maxCtas = static_cast<int32_t>(maxCtas);
    params.numLocalExperts = static_cast<int32_t>(numLocalExperts);
    params.hiddenSize = static_cast<int32_t>(hiddenSize);
    params.intermediateSize = static_cast<int32_t>(interSize);
    params.w31 = w31.data_ptr<uint8_t>();
    params.w31Sf = w31Sf.data_ptr<uint8_t>();
    params.scaleC = scaleC.data_ptr<float>();
    params.alpha1 = alpha1.data_ptr<float>();
    params.clampLim = clampPtr;
    params.hWs = hWs.data_ptr<uint8_t>();
    params.hsf8x4Ws = hsf8x4Ws.data_ptr<uint8_t>();
    params.compactM2 = compactM2;
    params.gridCtas = static_cast<int32_t>(gridCtas);
    params.l2Promo = static_cast<int32_t>(l2Promo);
    params.enablePdl = enablePdl;
    params.pdlKt = static_cast<int32_t>(pdlKt);

    sm103Moe::runLowMFc1(params, at::cuda::getCurrentCUDAStream(dev.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm103LowMMoeFc2(at::Tensor const& act, at::Tensor const& actSf, at::Tensor const& w2, at::Tensor const& w2Sf,
    at::Tensor const& scale, at::Tensor const& ctaBatch, at::Tensor const& ctaLimit, at::Tensor const& numCtas,
    int64_t maxCtas, at::Tensor& out, int64_t variant, int64_t gridCtas, bool enablePdl, int64_t l2Promo, bool zeroTail)
{
    TORCH_CHECK(w2.is_cuda() && w2.dim() == 3 && w2.scalar_type() == at::kByte && w2.is_contiguous(),
        "sm103_lowm_moe_fc2: w2 must be contiguous CUDA uint8 [E, H, I/2]");
    at::Device const dev = w2.device();
    checkSameDevice(dev, act, "sm103_lowm_moe_fc2", "act");
    checkSameDevice(dev, actSf, "sm103_lowm_moe_fc2", "act_sf");
    checkSameDevice(dev, w2Sf, "sm103_lowm_moe_fc2", "w2_sf");
    checkSameDevice(dev, scale, "sm103_lowm_moe_fc2", "scale");
    checkSameDevice(dev, ctaBatch, "sm103_lowm_moe_fc2", "cta_batch");
    checkSameDevice(dev, ctaLimit, "sm103_lowm_moe_fc2", "cta_limit");
    checkSameDevice(dev, numCtas, "sm103_lowm_moe_fc2", "num_ctas");
    checkSameDevice(dev, out, "sm103_lowm_moe_fc2", "out");

    TORCH_CHECK(act.dim() == 2 && act.scalar_type() == at::kByte && act.is_contiguous()
            && actSf.scalar_type() == at::kByte && actSf.is_contiguous(),
        "sm103_lowm_moe_fc2: act [rows, I/2] and act_sf must be contiguous CUDA uint8 tensors");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(act.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(actSf.data_ptr()) % 4 == 0,
        "sm103_lowm_moe_fc2: act must be 16-byte aligned and act_sf 4-byte aligned");
    TORCH_CHECK(w2Sf.scalar_type() == at::kByte && w2Sf.is_contiguous()
            && reinterpret_cast<uintptr_t>(w2Sf.data_ptr()) % 16 == 0,
        "sm103_lowm_moe_fc2: w2_sf must be 16-byte aligned contiguous CUDA uint8");
    TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.is_contiguous(),
        "sm103_lowm_moe_fc2: scale must be contiguous CUDA float32");
    TORCH_CHECK(ctaBatch.scalar_type() == at::kInt && ctaBatch.is_contiguous() && ctaLimit.scalar_type() == at::kInt
            && ctaLimit.is_contiguous() && numCtas.scalar_type() == at::kInt && numCtas.is_contiguous()
            && numCtas.numel() >= 1,
        "sm103_lowm_moe_fc2: routing tables must be contiguous CUDA int32 tensors");
    TORCH_CHECK(out.dim() == 2 && out.scalar_type() == at::kBFloat16 && out.is_contiguous(),
        "sm103_lowm_moe_fc2: out must be contiguous CUDA bfloat16 [rows, hidden]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0,
        "sm103_lowm_moe_fc2: out must be 8-byte aligned for v2.b32 stores");
    TORCH_CHECK(variant == 0 || variant == 1, "sm103_lowm_moe_fc2: variant must be 0 (3cta) or 1 (2cta)");

    int64_t const numLocalExperts = w2.size(0);
    int64_t const hiddenSize = w2.size(1);
    int64_t const interSize = w2.size(2) * 2;
    TORCH_CHECK(maxCtas > 0 && numLocalExperts > 0 && hiddenSize > 0 && interSize >= 256,
        "sm103_lowm_moe_fc2: invalid max_ctas or weight dimensions");
    TORCH_CHECK(out.size(0) >= maxCtas * sm103Moe::kTileN && out.size(1) == hiddenSize,
        "sm103_lowm_moe_fc2: out must hold at least [max_ctas * 8, hidden]");
    TORCH_CHECK(ctaBatch.numel() >= maxCtas && ctaLimit.numel() >= maxCtas && scale.numel() >= numLocalExperts,
        "sm103_lowm_moe_fc2: routing tables or scale buffer too small");
    TORCH_CHECK(act.size(0) >= maxCtas * sm103Moe::kTileN && act.size(1) == interSize / 2
            && static_cast<int64_t>(actSf.nbytes()) >= maxCtas * (interSize / 64) * 32
            && static_cast<int64_t>(w2Sf.nbytes()) >= numLocalExperts * hiddenSize * (interSize / 16),
        "sm103_lowm_moe_fc2: act/act_sf/w2_sf buffers are too small");

    c10::cuda::CUDAGuard const deviceGuard(dev);
    sm103Moe::LowMFc2Params params{};
    params.act = act.data_ptr<uint8_t>();
    params.actSf = actSf.data_ptr<uint8_t>();
    params.w2 = w2.data_ptr<uint8_t>();
    params.w2Sf = w2Sf.data_ptr<uint8_t>();
    params.scale = scale.data_ptr<float>();
    params.ctaBatch = ctaBatch.data_ptr<int32_t>();
    params.ctaLimit = ctaLimit.data_ptr<int32_t>();
    params.numCtasPtr = numCtas.data_ptr<int32_t>();
    params.maxCtas = static_cast<int32_t>(maxCtas);
    params.numLocalExperts = static_cast<int32_t>(numLocalExperts);
    params.hiddenSize = static_cast<int32_t>(hiddenSize);
    params.intermediateSize = static_cast<int32_t>(interSize);
    params.outBf16 = out.data_ptr();
    params.variant = static_cast<sm103Moe::LowMFc2Variant>(variant);
    params.gridCtas = static_cast<int32_t>(gridCtas);
    params.enablePdl = enablePdl;
    params.l2Promo = static_cast<int32_t>(l2Promo);
    params.zeroTail = zeroTail;

    sm103Moe::runLowMFc2(params, at::cuda::getCurrentCUDAStream(dev.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm103LowMRouteQuant(at::Tensor const& parts, at::Tensor const& bias, at::Tensor const& x,
    at::Tensor const& globalScale, at::Tensor& ids, at::Tensor& weights, at::Tensor& xFp4, at::Tensor& xSf,
    std::optional<at::Tensor> const& stagedIds, std::optional<at::Tensor> const& slotOfExpert,
    std::optional<at::Tensor> const& countHist, std::optional<at::Tensor> const& countFlag,
    std::optional<at::Tensor> const& countBound, std::optional<at::Tensor> const& countRows, int64_t countRowOffset,
    std::optional<at::Tensor> const& liveRowWord, double routedScalingFactor, bool replicas, bool enablePdl,
    bool useHighM, std::optional<at::Tensor> const& xMx, std::optional<at::Tensor> const& xMxScale)
{
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
        "sm103_lowm_route_quant: x must be contiguous CUDA bfloat16 [M, H]");
    at::Device const dev = x.device();
    checkSameDevice(dev, parts, "sm103_lowm_route_quant", "parts");
    checkSameDevice(dev, bias, "sm103_lowm_route_quant", "bias");
    checkSameDevice(dev, globalScale, "sm103_lowm_route_quant", "global_scale");
    checkSameDevice(dev, ids, "sm103_lowm_route_quant", "ids");
    checkSameDevice(dev, weights, "sm103_lowm_route_quant", "weights");
    checkSameDevice(dev, xFp4, "sm103_lowm_route_quant", "x_fp4");
    checkSameDevice(dev, xSf, "sm103_lowm_route_quant", "x_sf");

    TORCH_CHECK(parts.scalar_type() == at::kFloat && (parts.dim() == 2 || parts.dim() == 3) && parts.stride(-1) == 1,
        "sm103_lowm_route_quant: parts must be CUDA float32 [M, E] or [S, M, E] with unit expert stride");
    TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.dim() == 1 && bias.is_contiguous(),
        "sm103_lowm_route_quant: bias must be contiguous CUDA float32 [E]");
    TORCH_CHECK(globalScale.scalar_type() == at::kFloat && globalScale.numel() >= 1 && globalScale.is_contiguous(),
        "sm103_lowm_route_quant: global_scale must be contiguous CUDA float32");
    TORCH_CHECK(ids.scalar_type() == at::kInt && ids.dim() == 2 && ids.is_contiguous(),
        "sm103_lowm_route_quant: ids must be contiguous CUDA int32 [M, K]");
    TORCH_CHECK((weights.scalar_type() == at::kFloat || weights.scalar_type() == at::kBFloat16) && weights.dim() == 2
            && weights.is_contiguous(),
        "sm103_lowm_route_quant: weights must be contiguous CUDA float32 or bfloat16 [bucket_rows, K]");
    TORCH_CHECK(xFp4.dim() == 2 && xFp4.is_contiguous() && xSf.dim() == 2 && xSf.scalar_type() == at::kByte
            && xSf.is_contiguous(),
        "sm103_lowm_route_quant: x_fp4 and x_sf must be 2D contiguous CUDA tensors");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 32 == 0,
        "sm103_lowm_route_quant: x data_ptr must be 32-byte aligned for 256-bit vector loads");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(parts.data_ptr()) % 8 == 0
            && reinterpret_cast<uintptr_t>(bias.data_ptr()) % 8 == 0
            && reinterpret_cast<uintptr_t>(xFp4.data_ptr()) % 8 == 0
            && reinterpret_cast<uintptr_t>(xSf.data_ptr()) % 4 == 0,
        "sm103_lowm_route_quant: parts/bias/x_fp4 must be 8-byte aligned and x_sf 4-byte aligned");

    int64_t const splits = (parts.dim() == 3) ? parts.size(0) : 1;
    int64_t const numRows = x.size(0);
    int64_t const numExperts = parts.size(-1);
    int64_t const topK = ids.size(1);
    int64_t const hiddenSize = x.size(1);
    int64_t const splitStride = (parts.dim() == 3) ? parts.stride(0) : 0;
    int64_t const rowStride = (parts.dim() == 3) ? parts.stride(1) : parts.stride(0);
    TORCH_CHECK((splitStride % 2) == 0 && (rowStride % 2) == 0,
        "sm103_lowm_route_quant: parts split/row strides must be even for float2 loads");
    int64_t const expectedBucketRows = (stagedIds.has_value() && stagedIds->defined()) ? stagedIds->size(0) : numRows;
    TORCH_CHECK(parts.size(-2) == numRows && bias.size(0) == numExperts && ids.size(0) == numRows
            && weights.size(0) >= expectedBucketRows && weights.size(1) == topK,
        "sm103_lowm_route_quant: input/output shape mismatch");
    TORCH_CHECK(xFp4.size(0) >= expectedBucketRows && xFp4.size(1) * xFp4.element_size() == hiddenSize / 2
            && xSf.size(0) >= expectedBucketRows && xSf.size(1) == hiddenSize / 16,
        "sm103_lowm_route_quant: x_fp4/x_sf shape mismatch for bucket_rows and hidden_size");

    bool const hasStaged = stagedIds.has_value() && stagedIds->defined();
    if (hasStaged)
    {
        checkSameDevice(dev, *stagedIds, "sm103_lowm_route_quant", "staged_ids");
        TORCH_CHECK(stagedIds->dim() == 2 && stagedIds->is_contiguous()
                && (stagedIds->scalar_type() == at::kInt || stagedIds->scalar_type() == at::kLong)
                && stagedIds->size(1) == topK && stagedIds->size(0) >= numRows,
            "sm103_lowm_route_quant: staged_ids must be contiguous CUDA int32/int64 [>=M, K]");
    }
    if (slotOfExpert.has_value() && slotOfExpert->defined())
    {
        checkSameDevice(dev, *slotOfExpert, "sm103_lowm_route_quant", "slot_of_expert");
        int64_t const minSlotElems = replicas ? (2 * numExperts) : numExperts;
        TORCH_CHECK(slotOfExpert->scalar_type() == at::kInt && slotOfExpert->is_contiguous()
                && slotOfExpert->numel() >= minSlotElems,
            "sm103_lowm_route_quant: slot_of_expert must be contiguous CUDA int32 with >= ", minSlotElems, " elements");
    }
    if (countHist.has_value() && countHist->defined())
    {
        checkSameDevice(dev, *countHist, "sm103_lowm_route_quant", "count_hist");
        TORCH_CHECK(countFlag.has_value() && countFlag->defined() && countBound.has_value() && countBound->defined(),
            "sm103_lowm_route_quant: count_flag and count_bound are required with count_hist");
        checkSameDevice(dev, *countFlag, "sm103_lowm_route_quant", "count_flag");
        checkSameDevice(dev, *countBound, "sm103_lowm_route_quant", "count_bound");
        TORCH_CHECK(countHist->scalar_type() == at::kInt && countHist->is_contiguous()
                && countHist->numel() >= numExperts && countFlag->scalar_type() == at::kInt && countFlag->numel() >= 1
                && countBound->scalar_type() == at::kInt && countBound->numel() >= 1,
            "sm103_lowm_route_quant: count_hist/count_flag/count_bound must be valid CUDA int32 tensors");
        if (countRows.has_value() && countRows->defined())
        {
            checkSameDevice(dev, *countRows, "sm103_lowm_route_quant", "count_rows");
            TORCH_CHECK(countRows->scalar_type() == at::kChar && countRows->is_contiguous(),
                "sm103_lowm_route_quant: count_rows must be contiguous CUDA int8");
        }
    }
    if (liveRowWord.has_value() && liveRowWord->defined())
    {
        TORCH_CHECK(hasStaged, "sm103_lowm_route_quant: live_row_word requires staged_ids");
        checkSameDevice(dev, *liveRowWord, "sm103_lowm_route_quant", "live_row_word");
        TORCH_CHECK(liveRowWord->scalar_type() == at::kInt && liveRowWord->is_contiguous() && liveRowWord->numel() == 1,
            "sm103_lowm_route_quant: live_row_word must be a single contiguous CUDA int32 element");
    }

    if (useHighM)
    {
        TORCH_CHECK((splits == 1 || splits == 2 || splits == 4) && rowStride % 4 == 0 && splitStride % 4 == 0
                && hiddenSize == 5120 && numExperts == 384 && topK == 6
                && reinterpret_cast<uintptr_t>(parts.data_ptr()) % 16 == 0
                && reinterpret_cast<uintptr_t>(bias.data_ptr()) % 16 == 0,
            "SM103 high-M RouteQuant expects aligned logits with 1, 2, or 4 splits, E=384, H=5120 and topK=6");
    }
    TORCH_CHECK(xMx.has_value() == xMxScale.has_value() && (useHighM || !xMx.has_value()),
        "RouteQuant requires both MXFP8 outputs on the high-M path");
    if (xMx.has_value())
    {
        checkSameDevice(dev, *xMx, "sm103_lowm_route_quant", "x_mx");
        checkSameDevice(dev, *xMxScale, "sm103_lowm_route_quant", "x_mx_scale");
        TORCH_CHECK(xMx->element_size() == 1 && xMx->is_contiguous() && xMx->dim() == 2 && xMx->size(0) >= numRows
                && xMx->size(1) == hiddenSize && reinterpret_cast<uintptr_t>(xMx->data_ptr()) % 16 == 0,
            "SM103 high-M RouteQuant expects aligned MXFP8 activations [>=M, H]");
        TORCH_CHECK(xMxScale->element_size() == 1 && xMxScale->is_contiguous()
                && xMxScale->numel() >= (numRows + 127) / 128 * 128 * (hiddenSize / 32)
                && reinterpret_cast<uintptr_t>(xMxScale->data_ptr()) % 4 == 0,
            "SM103 high-M RouteQuant expects aligned MXFP8 scales in 128x4 atoms");
    }

    c10::cuda::CUDAGuard const deviceGuard(dev);
    sm103Moe::LowMRouteQuantParams params{};
    params.parts = parts.data_ptr<float>();
    params.splitStride = splitStride;
    params.rowStride = rowStride;
    params.splits = static_cast<int32_t>(splits);
    params.numRows = static_cast<int32_t>(numRows);
    params.bucketRows = static_cast<int32_t>(expectedBucketRows);
    params.numExperts = static_cast<int32_t>(numExperts);
    params.topK = static_cast<int32_t>(topK);
    params.hiddenSize = static_cast<int32_t>(hiddenSize);
    params.bias = bias.data_ptr<float>();
    params.xBf16 = x.data_ptr();
    params.globalScale = globalScale.data_ptr<float>();
    params.ids = ids.data_ptr<int32_t>();
    params.weights = weights.data_ptr();
    params.weightsBf16 = (weights.scalar_type() == at::kBFloat16);
    params.xFp4 = static_cast<uint32_t*>(xFp4.data_ptr());
    params.xSf = xSf.data_ptr<uint8_t>();
    params.routedScalingFactor = static_cast<float>(routedScalingFactor);
    params.replicas = replicas;
    params.enablePdl = enablePdl;
    params.useHighM = useHighM;
    if (xMx.has_value())
    {
        params.xMx = static_cast<uint8_t*>(xMx->data_ptr());
        params.xMxScale = static_cast<uint8_t*>(xMxScale->data_ptr());
    }

    if (hasStaged)
    {
        params.stagedIds = stagedIds->data_ptr();
        params.stagedI32 = (stagedIds->scalar_type() == at::kInt);
    }
    if (slotOfExpert.has_value() && slotOfExpert->defined())
    {
        params.slotOfExpert = slotOfExpert->data_ptr<int32_t>();
    }
    if (countHist.has_value() && countHist->defined())
    {
        params.countHist = countHist->data_ptr<int32_t>();
        params.countFlag = countFlag->data_ptr<int32_t>();
        params.countBound = countBound->data_ptr<int32_t>();
        params.countRowOffset = static_cast<int32_t>(countRowOffset);
        if (countRows.has_value() && countRows->defined())
        {
            params.countRows = countRows->data_ptr<int8_t>();
            params.countRowsLen = countRows->numel();
        }
    }
    if (liveRowWord.has_value() && liveRowWord->defined())
    {
        params.liveRowWord = liveRowWord->data_ptr<int32_t>();
    }

    sm103Moe::runLowMRouteQuant(params, at::cuda::getCurrentCUDAStream(dev.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm103FastSharedFc1Swiglu(at::Tensor const& x, at::Tensor const& w13, at::Tensor const& s13, double swigluLimit,
    at::Tensor& out, bool enablePdl, bool releaseBeforeWait)
{
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous()
            && x.size(1) == sm103Moe::kFastSharedHidden,
        "sm103_fast_shared_fc1_swiglu: x must be contiguous CUDA bfloat16 [M, 5120]");
    at::Device const dev = x.device();
    checkSameDevice(dev, w13, "sm103_fast_shared_fc1_swiglu", "w13");
    checkSameDevice(dev, s13, "sm103_fast_shared_fc1_swiglu", "s13");
    checkSameDevice(dev, out, "sm103_fast_shared_fc1_swiglu", "out");

    TORCH_CHECK(w13.dim() == 2 && w13.scalar_type() == at::kByte && w13.is_contiguous()
            && w13.size(1) == sm103Moe::kFastSharedHidden && (w13.size(0) % 16) == 0,
        "sm103_fast_shared_fc1_swiglu: w13 must be contiguous CUDA uint8 [2*half_n, 5120] with half_n % 8 == 0");
    TORCH_CHECK(s13.dim() == 2 && s13.scalar_type() == at::kByte && s13.is_contiguous() && s13.size(0) == w13.size(0)
            && s13.size(1) == sm103Moe::kFastSharedHidden / 32,
        "sm103_fast_shared_fc1_swiglu: s13 must be contiguous CUDA uint8 [2*half_n, 160]");
    int64_t const halfN = w13.size(0) / 2;
    TORCH_CHECK(out.dim() == 2 && out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(0) == x.size(0)
            && out.size(1) == halfN,
        "sm103_fast_shared_fc1_swiglu: out must be contiguous CUDA bfloat16 [M, half_n]");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w13.data_ptr()) % 16 == 0,
        "sm103_fast_shared_fc1_swiglu: x and w13 data_ptr must be 16-byte aligned");
    float const limF32 = static_cast<float>(swigluLimit);
    TORCH_CHECK(std::isfinite(limF32) && limF32 > 0.0F,
        "sm103_fast_shared_fc1_swiglu: swiglu_limit must be finite and positive");

    c10::cuda::CUDAGuard const deviceGuard(dev);
    sm103Moe::FastSharedFc1Params params{};
    params.numTokens = static_cast<int32_t>(x.size(0));
    params.halfN = static_cast<int32_t>(halfN);
    params.xBf16 = x.data_ptr();
    params.w13 = w13.data_ptr<uint8_t>();
    params.s13 = s13.data_ptr<uint8_t>();
    params.swigluLimit = limF32;
    params.outBf16 = out.data_ptr();
    params.enablePdl = enablePdl;
    params.releaseBeforeWait = releaseBeforeWait;

    sm103Moe::runFastSharedFc1(params, at::cuda::getCurrentCUDAStream(dev.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor sm103FastSharedFc2Ab(
    at::Tensor const& hidden, at::Tensor const& w2, at::Tensor const& s2, int64_t ctas, bool enablePdl)
{
    constexpr char const* kOp = "sm103_fast_shared_fc2_ab";
    TORCH_CHECK(hidden.is_cuda() && hidden.dim() == 2 && hidden.scalar_type() == at::kBFloat16 && hidden.is_contiguous()
            && hidden.size(0) >= 1 && hidden.size(0) <= sm103Moe::kFastSharedFc2MaxTokens,
        kOp, ": expected contiguous CUDA bfloat16 [M, K], 1 <= M <= ", sm103Moe::kFastSharedFc2MaxTokens);
    auto const dev = hidden.device();
    checkSameDevice(dev, w2, kOp, "w2");
    checkSameDevice(dev, s2, kOp, "s2");
    auto const k = hidden.size(1);
    TORCH_CHECK(k > 0 && k <= INT32_MAX, kOp, ": invalid K");
    TORCH_CHECK(ctas > 0 && ctas <= INT32_MAX, kOp, ": invalid CTA count");
    TORCH_CHECK(w2.dim() == 2 && w2.scalar_type() == at::kFloat8_e4m3fn && w2.is_contiguous()
            && w2.size(0) == sm103Moe::kFastSharedHidden && w2.size(1) == k,
        kOp, ": expected contiguous E4M3 w2 [5120, K]");
    TORCH_CHECK(s2.dim() == 2 && s2.scalar_type() == at::kByte && s2.is_contiguous() && s2.size(0) == w2.size(0)
            && s2.size(1) == k / 32,
        kOp, ": expected contiguous uint8 s2 [5120, K/32]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(hidden.data_ptr()) % 16 == 0
            && reinterpret_cast<uintptr_t>(w2.data_ptr()) % 16 == 0,
        kOp, ": hidden and w2 must be 16-byte aligned");

    c10::cuda::CUDAGuard const deviceGuard(dev);
    auto out = at::empty({hidden.size(0), w2.size(0)}, hidden.options());
    sm103Moe::FastSharedFc2Params const params{
        .numTokens = static_cast<int32_t>(hidden.size(0)),
        .k = static_cast<int32_t>(k),
        .ctas = static_cast<int32_t>(ctas),
        .hidden = hidden.data_ptr(),
        .weights = static_cast<uint8_t const*>(w2.data_ptr()),
        .scales = s2.data_ptr<uint8_t>(),
        .out = out.data_ptr(),
        .enablePdl = enablePdl,
    };
    sm103Moe::runFastSharedFc2(params, at::cuda::getCurrentCUDAStream(dev.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

} // namespace

} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def("sm103_lowm_moe_supported() -> bool", &tensorrt_llm::torch_ext::sm103LowMMoeSupported);
    m.def(
        "sm103_build_tile8_tables(Tensor topk_ids, int local_offset, int local_num, Tensor(a!) e2p, Tensor(b!) p2t, "
        "Tensor(c!) cta_batch, Tensor(d!) cta_limit, Tensor(e!) num_ctas, bool enable_pdl=True) -> ()");
    m.def(
        "sm103_lowm_moe_fc1(Tensor xq, Tensor xsf, Tensor p2t, Tensor cta_batch, Tensor cta_limit, Tensor num_ctas, "
        "int max_ctas, Tensor w31, Tensor w31_sf, Tensor scale_c, Tensor alpha1, Tensor? clamp_lim, Tensor(a!) h_ws, "
        "Tensor(b!) hsf_8x4_ws, bool compact_m2, int grid_ctas, int l2_promo=3, bool enable_pdl=True, "
        "int pdl_kt=-1) -> ()");
    m.def(
        "sm103_lowm_moe_fc2(Tensor act, Tensor act_sf, Tensor w2, Tensor w2_sf, Tensor scale, Tensor cta_batch, "
        "Tensor cta_limit, Tensor num_ctas, int max_ctas, Tensor(a!) out, int variant, int grid_ctas, "
        "bool enable_pdl=True, int l2_promo=0, bool zero_tail=False) -> ()");
    m.def(
        "sm103_lowm_route_quant(Tensor parts, Tensor bias, Tensor x, Tensor global_scale, Tensor(a!) ids, "
        "Tensor(b!) weights, Tensor(c!) x_fp4, Tensor(d!) x_sf, Tensor(e!)? staged_ids=None, "
        "Tensor? slot_of_expert=None, Tensor(f!)? count_hist=None, Tensor? count_flag=None, Tensor? count_bound=None, "
        "Tensor? count_rows=None, int count_row_offset=0, Tensor? live_row_word=None, "
        "float routed_scaling_factor=1.0, bool replicas=False, bool enable_pdl=True, bool use_high_m=False, "
        "Tensor(g!)? x_mx=None, Tensor(h!)? x_mx_scale=None) -> ()");
    m.def(
        "sm103_fast_shared_fc1_swiglu(Tensor x, Tensor w13, Tensor s13, float swiglu_limit, Tensor(a!) out, "
        "bool enable_pdl=True, bool release_before_wait=False) -> ()");
    m.def("sm103_fast_shared_fc2_ab(Tensor hidden, Tensor w2, Tensor s2, int ctas, bool enable_pdl=True) -> Tensor");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("sm103_build_tile8_tables", &tensorrt_llm::torch_ext::sm103BuildTile8Tables);
    m.impl("sm103_lowm_moe_fc1", &tensorrt_llm::torch_ext::sm103LowMMoeFc1);
    m.impl("sm103_lowm_moe_fc2", &tensorrt_llm::torch_ext::sm103LowMMoeFc2);
    m.impl("sm103_lowm_route_quant", &tensorrt_llm::torch_ext::sm103LowMRouteQuant);
    m.impl("sm103_fast_shared_fc2_ab", &tensorrt_llm::torch_ext::sm103FastSharedFc2Ab);
    m.impl("sm103_fast_shared_fc1_swiglu", &tensorrt_llm::torch_ext::sm103FastSharedFc1Swiglu);
}
