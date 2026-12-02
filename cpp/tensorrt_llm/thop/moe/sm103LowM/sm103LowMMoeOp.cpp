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
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <optional>
#include <torch/library.h>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

namespace sm103_moe = kernels::sm103LowMMoe;

bool sm103LowMMoeSupported()
{
    return sm103_moe::isSupported();
}

void sm103BuildTile8Tables(at::Tensor const& topkIds, int64_t localOffset, int64_t localNum, at::Tensor& e2p,
    at::Tensor& p2t, at::Tensor& ctaBatch, at::Tensor& ctaLimit, at::Tensor& numCtas, bool enablePdl)
{
    TORCH_CHECK(topkIds.is_cuda() && topkIds.scalar_type() == at::kInt && topkIds.dim() == 2 && topkIds.is_contiguous(),
        "sm103_build_tile8_tables: topk_ids must be contiguous CUDA int32 [M, top_k]");
    TORCH_CHECK(e2p.is_cuda() && e2p.scalar_type() == at::kInt && e2p.is_contiguous() && e2p.numel() >= topkIds.numel(),
        "sm103_build_tile8_tables: e2p must be contiguous CUDA int32 with >= M*top_k elements");
    TORCH_CHECK(p2t.is_cuda() && p2t.scalar_type() == at::kInt && p2t.is_contiguous() && ctaBatch.is_cuda()
            && ctaBatch.scalar_type() == at::kInt && ctaBatch.is_contiguous() && ctaLimit.is_cuda()
            && ctaLimit.scalar_type() == at::kInt && ctaLimit.is_contiguous() && numCtas.is_cuda()
            && numCtas.scalar_type() == at::kInt && numCtas.is_contiguous() && numCtas.numel() >= 1,
        "sm103_build_tile8_tables: output tables must be contiguous CUDA int32 tensors");

    c10::cuda::CUDAGuard const deviceGuard(topkIds.device());
    sm103_moe::BuildTile8TablesParams params{};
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

    sm103_moe::runBuildTile8Tables(params, at::cuda::getCurrentCUDAStream(topkIds.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm103LowMMoeFc1(at::Tensor const& xq, at::Tensor const& xsf, at::Tensor const& p2t, at::Tensor const& ctaBatch,
    at::Tensor const& ctaLimit, at::Tensor const& numCtas, int64_t maxCtas, at::Tensor const& w31,
    at::Tensor const& w31Sf, at::Tensor const& scaleC, at::Tensor const& alpha1,
    std::optional<at::Tensor> const& clampLim, at::Tensor& hWs, at::Tensor& hsf8x4Ws, bool compactM2, int64_t gridCtas,
    bool evictFirst, int64_t l2Promo, bool enablePdl, int64_t pdlMode, int64_t pdlKt)
{
    TORCH_CHECK(xq.is_cuda() && xq.dim() == 2 && xq.scalar_type() == at::kByte && xq.is_contiguous(),
        "sm103_lowm_moe_fc1: xq must be contiguous CUDA uint8 [M, H/2]");
    TORCH_CHECK(xsf.is_cuda() && xsf.scalar_type() == at::kByte && xsf.is_contiguous(),
        "sm103_lowm_moe_fc1: xsf must be contiguous CUDA uint8");
    TORCH_CHECK(w31.is_cuda() && w31.dim() == 3 && w31.scalar_type() == at::kByte && w31.is_contiguous(),
        "sm103_lowm_moe_fc1: w31 must be contiguous CUDA uint8 [E, 2*I, H/2]");
    TORCH_CHECK(w31Sf.is_cuda() && w31Sf.scalar_type() == at::kByte && w31Sf.is_contiguous(),
        "sm103_lowm_moe_fc1: w31_sf must be contiguous CUDA uint8");
    TORCH_CHECK(p2t.is_cuda() && p2t.scalar_type() == at::kInt && p2t.is_contiguous() && ctaBatch.is_cuda()
            && ctaBatch.scalar_type() == at::kInt && ctaBatch.is_contiguous() && ctaLimit.is_cuda()
            && ctaLimit.scalar_type() == at::kInt && ctaLimit.is_contiguous() && numCtas.is_cuda()
            && numCtas.scalar_type() == at::kInt && numCtas.is_contiguous(),
        "sm103_lowm_moe_fc1: routing tables must be contiguous CUDA int32 tensors");
    TORCH_CHECK(scaleC.is_cuda() && scaleC.scalar_type() == at::kFloat && scaleC.is_contiguous() && alpha1.is_cuda()
            && alpha1.scalar_type() == at::kFloat && alpha1.is_contiguous(),
        "sm103_lowm_moe_fc1: scale_c and alpha1 must be contiguous CUDA float32 tensors");
    TORCH_CHECK(hWs.is_cuda() && hWs.scalar_type() == at::kByte && hWs.is_contiguous() && hsf8x4Ws.is_cuda()
            && hsf8x4Ws.scalar_type() == at::kByte && hsf8x4Ws.is_contiguous(),
        "sm103_lowm_moe_fc1: h_ws and hsf_8x4_ws must be contiguous CUDA uint8 tensors");

    float const* clampPtr = nullptr;
    if (clampLim.has_value() && clampLim->defined())
    {
        TORCH_CHECK(clampLim->is_cuda() && clampLim->scalar_type() == at::kFloat && clampLim->is_contiguous(),
            "sm103_lowm_moe_fc1: clamp_lim must be contiguous CUDA float32");
        clampPtr = clampLim->data_ptr<float>();
    }

    int64_t const hiddenSize = w31.size(2) * 2;
    int64_t const interSize = w31.size(1) / 2;
    TORCH_CHECK(xq.size(1) * 2 == hiddenSize && w31.size(1) == interSize * 2,
        "sm103_lowm_moe_fc1: hidden/intermediate dimension mismatch");

    c10::cuda::CUDAGuard const deviceGuard(w31.device());
    sm103_moe::LowMFc1Params params{};
    params.xq = xq.data_ptr<uint8_t>();
    params.xsf = xsf.data_ptr<uint8_t>();
    params.p2t = p2t.data_ptr<int32_t>();
    params.ctaBatch = ctaBatch.data_ptr<int32_t>();
    params.ctaLimit = ctaLimit.data_ptr<int32_t>();
    params.numCtasPtr = numCtas.data_ptr<int32_t>();
    params.maxCtas = static_cast<int32_t>(maxCtas);
    params.numLocalExperts = static_cast<int32_t>(w31.size(0));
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
    params.evictFirst = evictFirst;
    params.l2Promo = static_cast<int32_t>(l2Promo);
    params.enablePdl = enablePdl;
    params.pdlMode = static_cast<int32_t>(pdlMode);
    params.pdlKt = static_cast<int32_t>(pdlKt);

    sm103_moe::runLowMFc1(params, at::cuda::getCurrentCUDAStream(w31.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm103LowMMoeFc2(at::Tensor const& act, at::Tensor const& actSf, at::Tensor const& w2, at::Tensor const& w2Sf,
    at::Tensor const& scale, at::Tensor const& ctaBatch, at::Tensor const& ctaLimit, at::Tensor const& numCtas,
    int64_t maxCtas, at::Tensor& out, int64_t variant, int64_t gridCtas, bool evictFirst, bool enablePdl,
    bool releaseAfterWait, int64_t l2Promo, bool zeroTail)
{
    TORCH_CHECK(act.is_cuda() && act.scalar_type() == at::kByte && act.is_contiguous() && actSf.is_cuda()
            && actSf.scalar_type() == at::kByte && actSf.is_contiguous(),
        "sm103_lowm_moe_fc2: act and act_sf must be contiguous CUDA uint8 tensors");
    TORCH_CHECK(w2.is_cuda() && w2.dim() == 3 && w2.scalar_type() == at::kByte && w2.is_contiguous() && w2Sf.is_cuda()
            && w2Sf.scalar_type() == at::kByte && w2Sf.is_contiguous(),
        "sm103_lowm_moe_fc2: w2 and w2_sf must be contiguous CUDA uint8 tensors");
    TORCH_CHECK(scale.is_cuda() && scale.scalar_type() == at::kFloat && scale.is_contiguous(),
        "sm103_lowm_moe_fc2: scale must be contiguous CUDA float32");
    TORCH_CHECK(ctaBatch.is_cuda() && ctaBatch.scalar_type() == at::kInt && ctaBatch.is_contiguous()
            && ctaLimit.is_cuda() && ctaLimit.scalar_type() == at::kInt && ctaLimit.is_contiguous() && numCtas.is_cuda()
            && numCtas.scalar_type() == at::kInt && numCtas.is_contiguous(),
        "sm103_lowm_moe_fc2: routing tables must be contiguous CUDA int32 tensors");
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.scalar_type() == at::kBFloat16 && out.is_contiguous(),
        "sm103_lowm_moe_fc2: out must be contiguous CUDA bfloat16 [rows, hidden]");
    TORCH_CHECK(variant == 0 || variant == 1, "sm103_lowm_moe_fc2: variant must be 0 (3cta) or 1 (2cta)");

    int64_t const hiddenSize = w2.size(1);
    int64_t const interSize = w2.size(2) * 2;
    TORCH_CHECK(out.size(1) == hiddenSize, "sm103_lowm_moe_fc2: out hidden dimension mismatch");

    c10::cuda::CUDAGuard const deviceGuard(w2.device());
    sm103_moe::LowMFc2Params params{};
    params.act = act.data_ptr<uint8_t>();
    params.actSf = actSf.data_ptr<uint8_t>();
    params.w2 = w2.data_ptr<uint8_t>();
    params.w2Sf = w2Sf.data_ptr<uint8_t>();
    params.scale = scale.data_ptr<float>();
    params.ctaBatch = ctaBatch.data_ptr<int32_t>();
    params.ctaLimit = ctaLimit.data_ptr<int32_t>();
    params.numCtasPtr = numCtas.data_ptr<int32_t>();
    params.maxCtas = static_cast<int32_t>(maxCtas);
    params.numLocalExperts = static_cast<int32_t>(w2.size(0));
    params.hiddenSize = static_cast<int32_t>(hiddenSize);
    params.intermediateSize = static_cast<int32_t>(interSize);
    params.outBf16 = out.data_ptr();
    params.variant = static_cast<sm103_moe::LowMFc2Variant>(variant);
    params.gridCtas = static_cast<int32_t>(gridCtas);
    params.evictFirst = evictFirst;
    params.enablePdl = enablePdl;
    params.releaseAfterWait = releaseAfterWait;
    params.l2Promo = static_cast<int32_t>(l2Promo);
    params.zeroTail = zeroTail;

    sm103_moe::runLowMFc2(params, at::cuda::getCurrentCUDAStream(w2.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm103LowMRouteQuant(at::Tensor const& parts, at::Tensor const& bias, at::Tensor const& x,
    at::Tensor const& globalScale, at::Tensor& ids, at::Tensor& weights, at::Tensor& xFp4, at::Tensor& xSf,
    std::optional<at::Tensor> const& stagedIds, std::optional<at::Tensor> const& slotOfExpert,
    std::optional<at::Tensor> const& countHist, std::optional<at::Tensor> const& countFlag,
    std::optional<at::Tensor> const& countBound, std::optional<at::Tensor> const& countRows, int64_t countRowOffset,
    std::optional<at::Tensor> const& sharedNvfp4Sf, std::optional<at::Tensor> const& unrouted,
    double routedScalingFactor, bool replicas, bool enablePdl)
{
    TORCH_CHECK(parts.is_cuda() && parts.scalar_type() == at::kFloat && (parts.dim() == 2 || parts.dim() == 3)
            && parts.stride(-1) == 1,
        "sm103_lowm_route_quant: parts must be CUDA float32 [M, E] or [S, M, E] with unit expert stride");
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == at::kFloat && bias.dim() == 1 && bias.is_contiguous(),
        "sm103_lowm_route_quant: bias must be contiguous CUDA float32 [E]");
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
        "sm103_lowm_route_quant: x must be contiguous CUDA bfloat16 [M, H]");
    TORCH_CHECK(globalScale.is_cuda() && globalScale.scalar_type() == at::kFloat && globalScale.numel() >= 1
            && globalScale.is_contiguous(),
        "sm103_lowm_route_quant: global_scale must be contiguous CUDA float32");
    TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == at::kInt && ids.dim() == 2 && ids.is_contiguous(),
        "sm103_lowm_route_quant: ids must be contiguous CUDA int32 [M, K]");
    TORCH_CHECK(weights.is_cuda() && (weights.scalar_type() == at::kFloat || weights.scalar_type() == at::kBFloat16)
            && weights.dim() == 2 && weights.is_contiguous(),
        "sm103_lowm_route_quant: weights must be contiguous CUDA float32 or bfloat16 [bucket_rows, K]");
    TORCH_CHECK(xFp4.is_cuda() && xFp4.is_contiguous() && xSf.is_cuda() && xSf.scalar_type() == at::kByte
            && xSf.is_contiguous(),
        "sm103_lowm_route_quant: x_fp4 and x_sf must be contiguous CUDA tensors");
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
    TORCH_CHECK(
        parts.size(-2) == numRows && bias.size(0) == numExperts && ids.size(0) == numRows && weights.size(1) == topK,
        "sm103_lowm_route_quant: input/output shape mismatch");
    int64_t const expectedBucketRows = (stagedIds.has_value() && stagedIds->defined()) ? stagedIds->size(0) : numRows;
    TORCH_CHECK(static_cast<int64_t>(xFp4.nbytes()) >= expectedBucketRows * (hiddenSize / 2)
            && static_cast<int64_t>(xSf.nbytes()) >= expectedBucketRows * (hiddenSize / 16),
        "sm103_lowm_route_quant: x_fp4/x_sf buffers are too small for bucket_rows");

    c10::cuda::CUDAGuard const deviceGuard(x.device());
    sm103_moe::LowMRouteQuantParams params{};
    params.parts = parts.data_ptr<float>();
    params.splitStride = splitStride;
    params.rowStride = rowStride;
    params.splits = static_cast<int32_t>(splits);
    params.numRows = static_cast<int32_t>(numRows);
    params.bucketRows = static_cast<int32_t>(numRows);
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

    if (stagedIds.has_value() && stagedIds->defined())
    {
        TORCH_CHECK(stagedIds->is_cuda() && stagedIds->dim() == 2 && stagedIds->is_contiguous()
                && (stagedIds->scalar_type() == at::kInt || stagedIds->scalar_type() == at::kLong)
                && stagedIds->size(1) == topK && stagedIds->size(0) >= numRows && weights.size(0) >= stagedIds->size(0),
            "sm103_lowm_route_quant: staged_ids must be contiguous CUDA int32/int64 [>=M, K]");
        params.stagedIds = stagedIds->data_ptr();
        params.stagedI32 = (stagedIds->scalar_type() == at::kInt);
        params.bucketRows = static_cast<int32_t>(stagedIds->size(0));
    }
    if (slotOfExpert.has_value() && slotOfExpert->defined())
    {
        TORCH_CHECK(slotOfExpert->is_cuda() && slotOfExpert->scalar_type() == at::kInt && slotOfExpert->is_contiguous(),
            "sm103_lowm_route_quant: slot_of_expert must be contiguous CUDA int32");
        params.slotOfExpert = slotOfExpert->data_ptr<int32_t>();
    }
    if (countHist.has_value() && countHist->defined())
    {
        TORCH_CHECK(countHist->is_cuda() && countHist->scalar_type() == at::kInt && countHist->is_contiguous()
                && countFlag.has_value() && countFlag->defined() && countFlag->is_cuda()
                && countFlag->scalar_type() == at::kInt && countBound.has_value() && countBound->defined()
                && countBound->is_cuda() && countBound->scalar_type() == at::kInt,
            "sm103_lowm_route_quant: count_hist/count_flag/count_bound must be CUDA int32 tensors");
        params.countHist = countHist->data_ptr<int32_t>();
        params.countFlag = countFlag->data_ptr<int32_t>();
        params.countBound = countBound->data_ptr<int32_t>();
        params.countRowOffset = static_cast<int32_t>(countRowOffset);
        if (countRows.has_value() && countRows->defined())
        {
            TORCH_CHECK(countRows->is_cuda() && countRows->scalar_type() == at::kChar && countRows->is_contiguous(),
                "sm103_lowm_route_quant: count_rows must be contiguous CUDA int8");
            params.countRows = countRows->data_ptr<int8_t>();
            params.countRowsLen = countRows->numel();
        }
    }
    if (sharedNvfp4Sf.has_value() && sharedNvfp4Sf->defined())
    {
        TORCH_CHECK(
            sharedNvfp4Sf->is_cuda() && sharedNvfp4Sf->scalar_type() == at::kByte && sharedNvfp4Sf->is_contiguous(),
            "sm103_lowm_route_quant: shared_nvfp4_sf must be contiguous CUDA uint8");
        params.sharedNvfp4Sf = sharedNvfp4Sf->data_ptr<uint8_t>();
    }
    if (unrouted.has_value() && unrouted->defined())
    {
        TORCH_CHECK(unrouted->is_cuda() && unrouted->scalar_type() == at::kByte && unrouted->is_contiguous()
                && unrouted->numel() >= numRows,
            "sm103_lowm_route_quant: unrouted must be contiguous CUDA uint8 [>=M]");
        params.unrouted = unrouted->data_ptr<uint8_t>();
    }

    sm103_moe::runLowMRouteQuant(params, at::cuda::getCurrentCUDAStream(x.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm103FastSharedFc1Swiglu(at::Tensor const& x, at::Tensor const& w13, at::Tensor const& s13, double swigluLimit,
    at::Tensor& out, bool enablePdl, bool releaseAfterWait)
{
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous()
            && x.size(1) == sm103_moe::kFastSharedFc1Hidden,
        "sm103_fast_shared_fc1_swiglu: x must be contiguous CUDA bfloat16 [M, 5120]");
    TORCH_CHECK(w13.is_cuda() && w13.dim() == 2 && w13.scalar_type() == at::kByte && w13.is_contiguous()
            && w13.size(1) == sm103_moe::kFastSharedFc1Hidden && (w13.size(0) % 16) == 0,
        "sm103_fast_shared_fc1_swiglu: w13 must be contiguous CUDA uint8 [2*half_n, 5120] with half_n % 8 == 0");
    TORCH_CHECK(s13.is_cuda() && s13.dim() == 2 && s13.scalar_type() == at::kByte && s13.is_contiguous()
            && s13.size(0) == w13.size(0) && s13.size(1) == sm103_moe::kFastSharedFc1Hidden / 32,
        "sm103_fast_shared_fc1_swiglu: s13 must be contiguous CUDA uint8 [2*half_n, 160]");
    int64_t const halfN = w13.size(0) / 2;
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.scalar_type() == at::kBFloat16 && out.is_contiguous()
            && out.size(0) == x.size(0) && out.size(1) == halfN,
        "sm103_fast_shared_fc1_swiglu: out must be contiguous CUDA bfloat16 [M, half_n]");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w13.data_ptr()) % 16 == 0,
        "sm103_fast_shared_fc1_swiglu: x and w13 data_ptr must be 16-byte aligned");

    c10::cuda::CUDAGuard const deviceGuard(x.device());
    sm103_moe::FastSharedFc1Params params{};
    params.numTokens = static_cast<int32_t>(x.size(0));
    params.halfN = static_cast<int32_t>(halfN);
    params.xBf16 = x.data_ptr();
    params.w13 = w13.data_ptr<uint8_t>();
    params.s13 = s13.data_ptr<uint8_t>();
    params.swigluLimit = static_cast<float>(swigluLimit);
    params.outBf16 = out.data_ptr();
    params.enablePdl = enablePdl;
    params.releaseAfterWait = releaseAfterWait;

    sm103_moe::runFastSharedFc1(params, at::cuda::getCurrentCUDAStream(x.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
        "Tensor(b!) hsf_8x4_ws, bool compact_m2, int grid_ctas, bool evict_first=True, int l2_promo=3, "
        "bool enable_pdl=True, int pdl_mode=3, int pdl_kt=-1) -> ()");
    m.def(
        "sm103_lowm_moe_fc2(Tensor act, Tensor act_sf, Tensor w2, Tensor w2_sf, Tensor scale, Tensor cta_batch, "
        "Tensor cta_limit, Tensor num_ctas, int max_ctas, Tensor(a!) out, int variant, int grid_ctas, "
        "bool evict_first=True, bool enable_pdl=True, bool release_after_wait=True, int l2_promo=0, "
        "bool zero_tail=False) -> ()");
    m.def(
        "sm103_lowm_route_quant(Tensor parts, Tensor bias, Tensor x, Tensor global_scale, Tensor(a!) ids, "
        "Tensor(b!) weights, Tensor(c!) x_fp4, Tensor(d!) x_sf, Tensor(e!)? staged_ids=None, "
        "Tensor? slot_of_expert=None, Tensor(f!)? count_hist=None, Tensor? count_flag=None, Tensor? count_bound=None, "
        "Tensor? count_rows=None, int count_row_offset=0, Tensor(g!)? shared_nvfp4_sf=None, Tensor? unrouted=None, "
        "float routed_scaling_factor=1.0, bool replicas=False, bool enable_pdl=True) -> ()");
    m.def(
        "sm103_fast_shared_fc1_swiglu(Tensor x, Tensor w13, Tensor s13, float swiglu_limit, Tensor(a!) out, "
        "bool enable_pdl=True, bool release_after_wait=True) -> ()");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("sm103_build_tile8_tables", &tensorrt_llm::torch_ext::sm103BuildTile8Tables);
    m.impl("sm103_lowm_moe_fc1", &tensorrt_llm::torch_ext::sm103LowMMoeFc1);
    m.impl("sm103_lowm_moe_fc2", &tensorrt_llm::torch_ext::sm103LowMMoeFc2);
    m.impl("sm103_lowm_route_quant", &tensorrt_llm::torch_ext::sm103LowMRouteQuant);
    m.impl("sm103_fast_shared_fc1_swiglu", &tensorrt_llm::torch_ext::sm103FastSharedFc1Swiglu);
}
