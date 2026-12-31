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

#include "tensorrt_llm/kernels/engramKernels/engramKernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/from_blob.h>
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

namespace ek = kernels::engram;

bool engramSm103Supported()
{
    return ek::isSm103Supported();
}

void engramAdpHashExchange(at::Tensor const& h0, at::Tensor const& h1, int64_t stride0, int64_t stride1,
    at::Tensor& counts, at::Tensor& state, at::Tensor& ticket, at::Tensor const& peers, int64_t flagsByteBase,
    int64_t count, int64_t rank, int64_t grid, int64_t nranks, int64_t numLayers, int64_t capacity, int64_t heads,
    int64_t sleepNs, std::optional<at::Tensor> const& gathered, int64_t maxCount, bool cudaRlx)
{
    TORCH_CHECK(
        h0.is_cuda() && h1.is_cuda() && counts.is_cuda() && state.is_cuda() && ticket.is_cuda() && peers.is_cuda(),
        "engram_adp_hash_exchange: all tensor arguments must be on CUDA");
    auto const dev = h0.device();
    TORCH_CHECK(h1.device() == dev && counts.device() == dev && state.device() == dev && ticket.device() == dev
            && peers.device() == dev,
        "engram_adp_hash_exchange: all tensor arguments must be on the same CUDA device");
    TORCH_CHECK(h0.scalar_type() == at::kLong && h1.scalar_type() == at::kLong,
        "engram_adp_hash_exchange: hash tensors must be int64");
    TORCH_CHECK(h0.dim() == 2 && h1.dim() == 2 && h0.stride(1) == 1 && h1.stride(1) == 1,
        "engram_adp_hash_exchange: hash tensors must be 2D int64 with unit column stride");
    TORCH_CHECK(counts.scalar_type() == at::kInt && state.scalar_type() == at::kInt && ticket.scalar_type() == at::kInt
            && peers.scalar_type() == at::kLong,
        "engram_adp_hash_exchange: invalid metadata tensor dtypes");
    TORCH_CHECK(counts.is_contiguous() && state.is_contiguous() && ticket.is_contiguous() && peers.is_contiguous(),
        "engram_adp_hash_exchange: metadata tensors must be contiguous");
    TORCH_CHECK(
        nranks > 0 && nranks <= 32 && rank >= 0 && rank < nranks && peers.numel() >= nranks && counts.numel() >= nranks,
        "engram_adp_hash_exchange: invalid rank/nranks geometry");
    TORCH_CHECK(numLayers == 1 || numLayers == 2, "engram_adp_hash_exchange: num_layers must be 1 or 2");
    TORCH_CHECK(capacity > 0 && heads > 0 && count >= 0 && count <= capacity,
        "engram_adp_hash_exchange: invalid capacity/heads/count bounds");
    TORCH_CHECK(h0.size(0) == count && h0.size(1) == heads && h0.stride(0) == stride0,
        "engram_adp_hash_exchange: h0 shape or row stride does not match arguments");
    if (numLayers == 2)
    {
        TORCH_CHECK(h1.size(0) == count && h1.size(1) == heads && h1.stride(0) == stride1,
            "engram_adp_hash_exchange: h1 shape or row stride does not match arguments");
    }
    if (gathered.has_value())
    {
        TORCH_CHECK(gathered->is_cuda() && gathered->device() == dev && gathered->scalar_type() == at::kLong
                && gathered->is_contiguous() && gathered->dim() == 4 && maxCount >= 0 && maxCount <= capacity
                && gathered->size(0) == nranks && gathered->size(1) == numLayers && gathered->size(2) == maxCount
                && gathered->size(3) == heads,
            "engram_adp_hash_exchange: gathered must be contiguous CUDA int64 [nranks, num_layers, max_count, heads]");
    }

    c10::cuda::CUDAGuard const deviceGuard(dev);
    ek::AdpHashExchangeParams params{};
    params.h0 = h0.data_ptr<int64_t>();
    params.h1 = h1.data_ptr<int64_t>();
    params.stride0 = stride0;
    params.stride1 = stride1;
    params.gathered = (gathered.has_value() && maxCount > 0) ? gathered->data_ptr<int64_t>() : nullptr;
    params.maxCount = static_cast<int32_t>(maxCount);
    params.counts = counts.data_ptr<int32_t>();
    params.state = state.data_ptr<int32_t>();
    params.ticket = ticket.data_ptr<int32_t>();
    params.peers = reinterpret_cast<uint64_t const*>(peers.data_ptr<int64_t>());
    params.flagsByteBase = flagsByteBase;
    params.count = static_cast<int32_t>(count);
    params.rank = static_cast<int32_t>(rank);
    params.grid = static_cast<int32_t>(grid);
    params.nranks = static_cast<int32_t>(nranks);
    params.numLayers = static_cast<int32_t>(numLayers);
    params.capacity = static_cast<int32_t>(capacity);
    params.heads = static_cast<int32_t>(heads);
    params.sleepNs = static_cast<int32_t>(sleepNs);
    params.cudaRlx = cudaRlx;

    ek::runAdpHashExchange(params, at::cuda::getCurrentCUDAStream(h0.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void engramAdpOwnerPush(at::Tensor const& weight, at::Tensor const& scale, at::Tensor const& offsets,
    at::Tensor const& counts, at::Tensor const& state, at::Tensor& ticket, at::Tensor const& peers,
    int64_t rowsByteBase, int64_t flagsByteBase, int64_t maxCount, int64_t numRows, int64_t grid, int64_t rank,
    int64_t nranks, int64_t layer, int64_t numLayers, int64_t capacity, int64_t heads, int64_t localHeads,
    int64_t headStart, int64_t dim, int64_t rpt, bool mxfp4, bool cudaRlx)
{
    TORCH_CHECK(weight.is_cuda() && scale.is_cuda() && offsets.is_cuda() && counts.is_cuda() && state.is_cuda()
            && ticket.is_cuda() && peers.is_cuda(),
        "engram_adp_owner_push: all tensor arguments must be on CUDA");
    TORCH_CHECK(offsets.scalar_type() == at::kLong && counts.scalar_type() == at::kInt
            && state.scalar_type() == at::kInt && ticket.scalar_type() == at::kInt && peers.scalar_type() == at::kLong,
        "engram_adp_owner_push: invalid metadata tensor dtypes");
    TORCH_CHECK(weight.is_contiguous() && scale.is_contiguous() && offsets.is_contiguous() && counts.is_contiguous()
            && state.is_contiguous() && ticket.is_contiguous() && peers.is_contiguous(),
        "engram_adp_owner_push: all tensor arguments must be contiguous");
    TORCH_CHECK((rowsByteBase & 31) == 0, "engram_adp_owner_push: rows_byte_base must be 32-byte aligned");
    TORCH_CHECK(dim == 128 || dim == 256, "engram_adp_owner_push: dim must be 128 or 256");

    c10::cuda::CUDAGuard const deviceGuard(offsets.device());
    ek::AdpOwnerPushParams params{};
    params.weight = static_cast<uint8_t const*>(weight.data_ptr());
    params.scale = static_cast<uint8_t const*>(scale.data_ptr());
    params.offsets = offsets.data_ptr<int64_t>();
    params.counts = counts.data_ptr<int32_t>();
    params.state = state.data_ptr<int32_t>();
    params.ticket = ticket.data_ptr<int32_t>();
    params.peers = reinterpret_cast<uint64_t const*>(peers.data_ptr<int64_t>());
    params.rowsByteBase = rowsByteBase;
    params.flagsByteBase = flagsByteBase;
    params.maxCount = static_cast<int32_t>(maxCount);
    params.numRows = static_cast<int32_t>(numRows);
    params.grid = static_cast<int32_t>(grid);
    params.rank = static_cast<int32_t>(rank);
    params.nranks = static_cast<int32_t>(nranks);
    params.layer = static_cast<int32_t>(layer);
    params.numLayers = static_cast<int32_t>(numLayers);
    params.capacity = static_cast<int32_t>(capacity);
    params.heads = static_cast<int32_t>(heads);
    params.localHeads = static_cast<int32_t>(localHeads);
    params.headStart = static_cast<int32_t>(headStart);
    params.dim = static_cast<int32_t>(dim);
    params.rpt = static_cast<int32_t>(rpt);
    params.mxfp4 = mxfp4;
    params.cudaRlx = cudaRlx;

    ek::runAdpOwnerPush(params, at::cuda::getCurrentCUDAStream(offsets.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor engramAdpReceiveWait(at::Tensor const& state, at::Tensor const& peers, int64_t localRowsPtr,
    int64_t flagsByteBase, int64_t localCount, int64_t cols, int64_t rank, int64_t nranks, int64_t sleepNs,
    bool cudaRlx)
{
    TORCH_CHECK(state.is_cuda() && peers.is_cuda(), "engram_adp_receive_wait: tensors must be on CUDA");
    TORCH_CHECK(state.scalar_type() == at::kInt && peers.scalar_type() == at::kLong,
        "engram_adp_receive_wait: invalid tensor dtypes");
    TORCH_CHECK(state.is_contiguous() && peers.is_contiguous(), "engram_adp_receive_wait: tensors must be contiguous");
    TORCH_CHECK(
        state.numel() >= 1 && nranks > 0 && nranks <= 32 && rank >= 0 && rank < nranks && peers.numel() >= nranks,
        "engram_adp_receive_wait: invalid rank/nranks geometry");
    TORCH_CHECK(localRowsPtr != 0 && (localRowsPtr & 31) == 0,
        "engram_adp_receive_wait: local_rows_ptr must be non-null and 32-byte aligned");
    TORCH_CHECK(localCount >= 0 && cols > 0, "engram_adp_receive_wait: invalid output shape");

    c10::cuda::CUDAGuard const deviceGuard(state.device());
    ek::AdpReceiveWaitParams params{};
    params.state = state.data_ptr<int32_t>();
    params.peers = reinterpret_cast<uint64_t const*>(peers.data_ptr<int64_t>());
    params.flagsByteBase = flagsByteBase;
    params.rank = static_cast<int32_t>(rank);
    params.nranks = static_cast<int32_t>(nranks);
    params.sleepNs = static_cast<int32_t>(sleepNs);
    params.cudaRlx = cudaRlx;

    ek::runAdpReceiveWait(params, at::cuda::getCurrentCUDAStream(state.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto const options = at::TensorOptions().dtype(at::kBFloat16).device(state.device());
    return at::from_blob(reinterpret_cast<void*>(localRowsPtr), {localCount, cols}, options);
}

void engramFusedGateCollapseNorm(std::optional<at::Tensor> const& xPrev, at::Tensor const& hiddenIn,
    std::optional<at::Tensor> const& postMix, std::optional<at::Tensor> const& combMix,
    std::optional<at::Tensor> const& kv, at::Tensor const& gateNormProd, at::Tensor const& preMix,
    at::Tensor const& normWeight, at::Tensor& residualOut, std::optional<at::Tensor> const& yBf16,
    std::optional<at::Tensor> const& yFp8, std::optional<at::Tensor> const& ySf,
    std::optional<at::Tensor> const& tokenMask, double engramEps, double normEps, int64_t validRows,
    std::optional<at::Tensor> const& packed, std::optional<at::Tensor> const& scales,
    std::optional<at::Tensor> const& experts, int64_t numExperts)
{
    TORCH_CHECK(hiddenIn.is_cuda() && hiddenIn.scalar_type() == at::kBFloat16 && hiddenIn.is_contiguous()
            && hiddenIn.dim() == 3 && hiddenIn.size(1) == ek::kEngramHcMult
            && hiddenIn.size(2) == ek::kEngramHiddenSize,
        "engram_fused_gate_collapse_norm: hidden_in must be contiguous CUDA BF16 [B, 4, 5120]");
    int64_t const batchSize = hiddenIn.size(0);
    if (batchSize == 0)
    {
        return;
    }
    auto const dev = hiddenIn.device();
    TORCH_CHECK((reinterpret_cast<uintptr_t>(hiddenIn.data_ptr()) & 15U) == 0U,
        "engram_fused_gate_collapse_norm: hidden_in must be 16-byte aligned");
    int64_t const effValidRows = (validRows < 0) ? batchSize : validRows;
    TORCH_CHECK(effValidRows >= 0 && effValidRows <= batchSize,
        "engram_fused_gate_collapse_norm: valid_rows must satisfy 0 <= valid_rows <= B");

    bool const hasPost = xPrev.has_value();
    TORCH_CHECK(hasPost == postMix.has_value() && hasPost == combMix.has_value(),
        "engram_fused_gate_collapse_norm: x_prev, post_mix, and comb_mix must be supplied together");
    if (hasPost)
    {
        TORCH_CHECK(xPrev->is_cuda() && xPrev->device() == dev && xPrev->scalar_type() == at::kBFloat16
                && xPrev->is_contiguous() && xPrev->numel() == batchSize * ek::kEngramHiddenSize
                && (reinterpret_cast<uintptr_t>(xPrev->data_ptr()) & 15U) == 0U,
            "engram_fused_gate_collapse_norm: x_prev must be 16B-aligned contiguous CUDA BF16 [B, 5120] on hidden_in "
            "device");
        TORCH_CHECK(postMix->is_cuda() && postMix->device() == dev && postMix->scalar_type() == at::kFloat
                && postMix->is_contiguous() && postMix->numel() == batchSize * ek::kEngramHcMult,
            "engram_fused_gate_collapse_norm: post_mix must be contiguous CUDA FP32 [B, 4] on hidden_in device");
        TORCH_CHECK(combMix->is_cuda() && combMix->device() == dev && combMix->scalar_type() == at::kFloat
                && combMix->is_contiguous() && combMix->numel() == batchSize * ek::kEngramHcMult * ek::kEngramHcMult,
            "engram_fused_gate_collapse_norm: comb_mix must be contiguous CUDA FP32 [B, 16] on hidden_in device");
    }

    bool const hasKv = kv.has_value() && effValidRows > 0;
    if (hasKv)
    {
        TORCH_CHECK(kv->is_cuda() && kv->device() == dev && kv->scalar_type() == at::kBFloat16 && kv->is_contiguous()
                && kv->dim() == 2 && kv->size(0) >= effValidRows
                && kv->size(1) == (ek::kEngramHcMult + 1) * ek::kEngramHiddenSize
                && (reinterpret_cast<uintptr_t>(kv->data_ptr()) & 15U) == 0U,
            "engram_fused_gate_collapse_norm: kv must be 16B-aligned contiguous CUDA BF16 [>=valid_rows, 25600] on "
            "hidden_in device");
    }
    if (tokenMask.has_value())
    {
        TORCH_CHECK(tokenMask->is_cuda() && tokenMask->device() == dev
                && (tokenMask->scalar_type() == at::kByte || tokenMask->scalar_type() == at::kBool)
                && tokenMask->is_contiguous() && tokenMask->numel() >= effValidRows,
            "engram_fused_gate_collapse_norm: token_mask must be contiguous CUDA uint8/bool [>=valid_rows] on "
            "hidden_in device");
    }

    TORCH_CHECK(gateNormProd.is_cuda() && gateNormProd.device() == dev && gateNormProd.scalar_type() == at::kFloat
            && gateNormProd.is_contiguous() && gateNormProd.numel() == ek::kEngramHcMult * ek::kEngramHiddenSize
            && (reinterpret_cast<uintptr_t>(gateNormProd.data_ptr()) & 15U) == 0U,
        "engram_fused_gate_collapse_norm: gate_norm_prod must be 16B-aligned contiguous CUDA FP32 [4, 5120] on "
        "hidden_in device");
    TORCH_CHECK(preMix.is_cuda() && preMix.device() == dev && preMix.scalar_type() == at::kFloat
            && preMix.is_contiguous() && preMix.numel() == batchSize * ek::kEngramHcMult,
        "engram_fused_gate_collapse_norm: pre_mix must be contiguous CUDA FP32 [B, 4] on hidden_in device");
    TORCH_CHECK(normWeight.is_cuda() && normWeight.device() == dev && normWeight.scalar_type() == at::kBFloat16
            && normWeight.is_contiguous() && normWeight.numel() == ek::kEngramHiddenSize
            && (reinterpret_cast<uintptr_t>(normWeight.data_ptr()) & 15U) == 0U,
        "engram_fused_gate_collapse_norm: norm_weight must be 16B-aligned contiguous CUDA BF16 [5120] on hidden_in "
        "device");
    TORCH_CHECK(residualOut.is_cuda() && residualOut.device() == dev && residualOut.scalar_type() == at::kBFloat16
            && residualOut.is_contiguous() && residualOut.sizes() == hiddenIn.sizes()
            && (reinterpret_cast<uintptr_t>(residualOut.data_ptr()) & 15U) == 0U,
        "engram_fused_gate_collapse_norm: residual_out must be 16B-aligned contiguous CUDA BF16 [B, 4, 5120] on "
        "hidden_in device");
    auto const hiddenStart = reinterpret_cast<uintptr_t>(hiddenIn.data_ptr());
    auto const hiddenEnd = hiddenStart + static_cast<uintptr_t>(hiddenIn.nbytes());
    auto const residualStart = reinterpret_cast<uintptr_t>(residualOut.data_ptr());
    auto const residualEnd = residualStart + static_cast<uintptr_t>(residualOut.nbytes());
    TORCH_CHECK(residualEnd <= hiddenStart || hiddenEnd <= residualStart,
        "engram_fused_gate_collapse_norm: residual_out must not overlap hidden_in");

    if (yBf16.has_value())
    {
        TORCH_CHECK(yBf16->is_cuda() && yBf16->device() == dev && yBf16->scalar_type() == at::kBFloat16
                && yBf16->is_contiguous() && yBf16->numel() == batchSize * ek::kEngramHiddenSize
                && (reinterpret_cast<uintptr_t>(yBf16->data_ptr()) & 15U) == 0U,
            "engram_fused_gate_collapse_norm: y_bf16 must be 16B-aligned contiguous CUDA BF16 [B, 5120] on hidden_in "
            "device");
    }
    if (yFp8.has_value())
    {
        int64_t const paddedRows = ((batchSize + 127) / 128) * 128;
        TORCH_CHECK(yFp8->is_cuda() && yFp8->device() == dev
                && (yFp8->scalar_type() == at::kFloat8_e4m3fn || yFp8->scalar_type() == at::kByte)
                && yFp8->is_contiguous() && yFp8->numel() == batchSize * ek::kEngramHiddenSize
                && (reinterpret_cast<uintptr_t>(yFp8->data_ptr()) & 7U) == 0U,
            "engram_fused_gate_collapse_norm: y_fp8 must be 8B-aligned contiguous CUDA float8_e4m3fn/uint8 [B, 5120] "
            "on hidden_in device");
        TORCH_CHECK(ySf.has_value() && ySf->is_cuda() && ySf->device() == dev && ySf->scalar_type() == at::kByte
                && ySf->is_contiguous() && ySf->numel() >= paddedRows * ek::kEngramSfCols
                && (reinterpret_cast<uintptr_t>(ySf->data_ptr()) & 3U) == 0U,
            "engram_fused_gate_collapse_norm: y_sf must be 4B-aligned contiguous CUDA uint8 [>=ceil128(B)*160] on "
            "hidden_in device");
    }

    c10::cuda::CUDAGuard const deviceGuard(hiddenIn.device());
    ek::FusedEngramGateCollapseNormParams params{};
    if (packed || scales || experts)
    {
        auto valid = [&](std::optional<at::Tensor> const& t, at::ScalarType type)
        {
            return t && t->device() == dev && t->scalar_type() == type && t->is_contiguous()
                && (reinterpret_cast<uintptr_t>(t->data_ptr()) & 15U) == 0U;
        };
        TORCH_CHECK(hasPost, "engram_fused_gate_collapse_norm: packed inputs require x_prev, post_mix and comb_mix");
        constexpr int slots = ek::kEngramFoldSlots;
        constexpr int blocks = ek::kEngramHiddenSize / ek::kEngramFoldBlockSize;
        TORCH_CHECK(valid(packed, at::kByte)
                && packed->sizes() == at::IntArrayRef({batchSize, slots, ek::kEngramHiddenSize / 2}),
            "engram_fused_gate_collapse_norm: packed must be 16B-aligned contiguous CUDA uint8 [B, 6, 2560] on "
            "hidden_in device");
        TORCH_CHECK(valid(scales, at::kBFloat16) && scales->sizes() == at::IntArrayRef({batchSize, slots, blocks}),
            "engram_fused_gate_collapse_norm: scales must be 16B-aligned contiguous CUDA BF16 [B, 6, 320] on hidden_in "
            "device");
        TORCH_CHECK(valid(experts, at::kLong) && experts->sizes() == at::IntArrayRef({batchSize, slots}),
            "engram_fused_gate_collapse_norm: experts must be 16B-aligned contiguous CUDA int64 [B, 6] on hidden_in "
            "device");
        TORCH_CHECK(numExperts > 0 && numExperts <= INT32_MAX,
            "engram_fused_gate_collapse_norm: num_experts must be a positive int32");
        params.packed = packed->data_ptr<uint8_t>();
        params.scales = reinterpret_cast<__nv_bfloat16 const*>(scales->data_ptr());
        params.experts = experts->data_ptr<int64_t>();
        params.numExperts = static_cast<int32_t>(numExperts);
    }
    params.xPrev = hasPost ? reinterpret_cast<__nv_bfloat16 const*>(xPrev->data_ptr()) : nullptr;
    params.hiddenIn = reinterpret_cast<__nv_bfloat16 const*>(hiddenIn.data_ptr());
    params.postMixPrev = hasPost ? postMix->data_ptr<float>() : nullptr;
    params.combMixPrev = hasPost ? combMix->data_ptr<float>() : nullptr;
    params.kv = hasKv ? reinterpret_cast<__nv_bfloat16 const*>(kv->data_ptr()) : nullptr;
    params.gateNormProd = gateNormProd.data_ptr<float>();
    params.preMix = preMix.data_ptr<float>();
    params.normWeight = reinterpret_cast<__nv_bfloat16 const*>(normWeight.data_ptr());
    params.residualOut = reinterpret_cast<__nv_bfloat16*>(residualOut.data_ptr());
    params.yBf16 = yBf16.has_value() ? reinterpret_cast<__nv_bfloat16*>(yBf16->data_ptr()) : nullptr;
    params.yFp8 = yFp8.has_value() ? static_cast<uint8_t*>(yFp8->data_ptr()) : nullptr;
    params.yTiledSf = (yFp8.has_value() && ySf.has_value()) ? ySf->data_ptr<uint8_t>() : nullptr;
    params.tokenMask = tokenMask.has_value() ? static_cast<uint8_t const*>(tokenMask->data_ptr()) : nullptr;
    params.batchSize = static_cast<int32_t>(batchSize);
    params.validRows = static_cast<int32_t>(effValidRows);
    params.engramEps = static_cast<float>(engramEps);
    params.normEps = static_cast<float>(normEps);

    ek::runFusedEngramGateCollapseNorm(params, at::cuda::getCurrentCUDAStream(hiddenIn.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void engramGateSm103(at::Tensor const& hidden, at::Tensor const& kv, at::Tensor const& weightProd, at::Tensor& output,
    double eps, bool addResidual, bool usePdl)
{
    TORCH_CHECK(hidden.is_cuda() && hidden.scalar_type() == at::kBFloat16 && hidden.is_contiguous() && hidden.dim() == 3
            && hidden.size(2) == ek::kEngramHiddenSize,
        "engram_gate_sm103: hidden must be contiguous CUDA BF16 [T, HC, 5120]");
    int64_t const numTokens = hidden.size(0);
    int64_t const hcMult = hidden.size(1);
    TORCH_CHECK(hcMult > 0, "engram_gate_sm103: hc_mult must be positive");
    auto const dev = hidden.device();
    TORCH_CHECK(kv.is_cuda() && kv.device() == dev && kv.scalar_type() == at::kBFloat16 && kv.is_contiguous()
            && kv.dim() == 2 && kv.size(0) == numTokens && kv.size(1) == (hcMult + 1) * ek::kEngramHiddenSize,
        "engram_gate_sm103: kv must be contiguous CUDA BF16 [T, (HC+1)*5120] on hidden device");
    TORCH_CHECK(weightProd.is_cuda() && weightProd.device() == dev && weightProd.scalar_type() == at::kFloat
            && weightProd.is_contiguous() && weightProd.dim() == 2 && weightProd.size(0) == hcMult
            && weightProd.size(1) == ek::kEngramHiddenSize,
        "engram_gate_sm103: weight_prod must be contiguous CUDA FP32 [HC, 5120] on hidden device");
    TORCH_CHECK(output.is_cuda() && output.device() == dev && output.scalar_type() == at::kBFloat16
            && output.is_contiguous() && output.sizes() == hidden.sizes(),
        "engram_gate_sm103: output must be contiguous CUDA BF16 [T, HC, 5120] on hidden device");
    if (numTokens == 0)
    {
        return;
    }
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(hidden.data_ptr()) | reinterpret_cast<uintptr_t>(kv.data_ptr())
                     | reinterpret_cast<uintptr_t>(output.data_ptr()))
                    & 31U)
            == 0U,
        "engram_gate_sm103: hidden, kv, and output must be 32-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(weightProd.data_ptr()) & 15U) == 0U,
        "engram_gate_sm103: weight_prod must be 16-byte aligned");

    c10::cuda::CUDAGuard const deviceGuard(hidden.device());
    ek::EngramGateParams params{};
    params.hidden = reinterpret_cast<__nv_bfloat16 const*>(hidden.data_ptr());
    params.kv = reinterpret_cast<__nv_bfloat16 const*>(kv.data_ptr());
    params.weightProd = weightProd.data_ptr<float>();
    params.output = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
    params.numTokens = static_cast<int32_t>(numTokens);
    params.hcMult = static_cast<int32_t>(hcMult);
    params.eps = static_cast<float>(eps);
    params.addResidual = addResidual;
    params.usePdl = usePdl;

    ek::runEngramGate(params, at::cuda::getCurrentCUDAStream(hidden.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ep2EngramLookupDirectP2p(at::Tensor const& weight, at::Tensor const& scale, at::Tensor const& ids,
    at::Tensor const& offsets, int64_t localBasePtr, int64_t peerBasePtr, int64_t slotBytes, at::Tensor& state,
    int64_t totalTokens, int64_t r0Tokens, int64_t myRank, int64_t numHeads, int64_t headStart, int64_t localHeads,
    int64_t packedRowBytes, int64_t maxCtas, int64_t spinNs, bool mxfp4)
{
    TORCH_CHECK(weight.is_cuda() && scale.is_cuda() && ids.is_cuda() && offsets.is_cuda() && state.is_cuda(),
        "ep2_engram_lookup_direct_p2p: all tensor arguments must be on CUDA");
    TORCH_CHECK(weight.is_contiguous() && scale.is_contiguous() && ids.is_contiguous() && offsets.is_contiguous()
            && state.is_contiguous(),
        "ep2_engram_lookup_direct_p2p: all tensor arguments must be contiguous");
    TORCH_CHECK(ids.scalar_type() == at::kLong && offsets.scalar_type() == at::kLong && state.scalar_type() == at::kInt
            && state.numel() >= 2,
        "ep2_engram_lookup_direct_p2p: invalid tensor dtypes or state length");
    TORCH_CHECK(localBasePtr != 0 && peerBasePtr != 0 && slotBytes > 0 && (slotBytes & 255) == 0,
        "ep2_engram_lookup_direct_p2p: invalid symmetric peer buffer pointers or alignment");
    TORCH_CHECK(myRank == 0 || myRank == 1, "ep2_engram_lookup_direct_p2p: my_rank must be 0 or 1");
    TORCH_CHECK(numHeads > 0 && headStart >= 0 && localHeads > 0 && headStart + localHeads <= numHeads,
        "ep2_engram_lookup_direct_p2p: invalid head shard range");
    // Kernel stores 256 E4M3 value bytes + 8 UE8M0 scale bytes per local head in each packed row.
    constexpr int64_t kDirectLookupMinBytesPerHead = 256 + 8;
    int64_t const minPackedRowBytes = localHeads * kDirectLookupMinBytesPerHead;
    TORCH_CHECK(packedRowBytes >= minPackedRowBytes && (packedRowBytes & 15) == 0,
        "ep2_engram_lookup_direct_p2p: packed_row_bytes must be >= local_heads * 264 and 16-byte aligned");
    TORCH_CHECK(totalTokens >= 0 && r0Tokens >= 0 && r0Tokens <= totalTokens,
        "ep2_engram_lookup_direct_p2p: r0_tokens must satisfy 0 <= r0_tokens <= total_tokens");
    int64_t const maxRankTokens = std::max(r0Tokens, totalTokens - r0Tokens);
    TORCH_CHECK(maxRankTokens <= slotBytes / (2 * packedRowBytes),
        "ep2_engram_lookup_direct_p2p: remote write exceeds channel slot capacity");
    TORCH_CHECK(ids.dim() == 2 && ids.size(0) >= totalTokens && ids.size(1) == numHeads,
        "ep2_engram_lookup_direct_p2p: ids must be 2D [>=total_tokens, num_heads]");
    TORCH_CHECK(offsets.numel() >= localHeads, "ep2_engram_lookup_direct_p2p: offsets length must be >= local_heads");

    c10::cuda::CUDAGuard const deviceGuard(ids.device());
    ek::Ep2EngramLookupDirectP2pParams params{};
    params.weight = static_cast<uint8_t const*>(weight.data_ptr());
    params.scale = static_cast<uint8_t const*>(scale.data_ptr());
    params.ids = ids.data_ptr<int64_t>();
    params.offsets = offsets.data_ptr<int64_t>();
    params.localBase = reinterpret_cast<uint8_t*>(localBasePtr);
    params.peerBase = reinterpret_cast<uint8_t*>(peerBasePtr);
    params.slotBytes = slotBytes;
    params.state = reinterpret_cast<uint32_t*>(state.data_ptr<int32_t>());
    params.totalTokens = static_cast<int32_t>(totalTokens);
    params.r0Tokens = static_cast<int32_t>(r0Tokens);
    params.myRank = static_cast<int32_t>(myRank);
    params.numHeads = static_cast<int32_t>(numHeads);
    params.headStart = static_cast<int32_t>(headStart);
    params.localHeads = static_cast<int32_t>(localHeads);
    params.packedRowBytes = static_cast<int32_t>(packedRowBytes);
    params.maxCtas = static_cast<int32_t>(maxCtas);
    params.spinNs = static_cast<int32_t>(spinNs);
    params.mxfp4 = mxfp4;

    ek::runEp2EngramLookupDirectP2p(params, at::cuda::getCurrentCUDAStream(ids.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ep2P2pWait(int64_t localBasePtr, int64_t peerBasePtr, int64_t slotBytes, int64_t spinNs, bool autoAck,
    int64_t deviceIdx, int64_t expectedEpoch)
{
    TORCH_CHECK(localBasePtr != 0 && slotBytes > 0 && (slotBytes & 255) == 0,
        "ep2_p2p_wait: invalid local buffer pointer or slot alignment");
    c10::cuda::CUDAGuard const deviceGuard(static_cast<c10::DeviceIndex>(deviceIdx));
    ek::Ep2P2pWaitParams params{};
    params.localBase = reinterpret_cast<uint8_t*>(localBasePtr);
    params.peerBase = reinterpret_cast<uint8_t*>(peerBasePtr);
    params.slotBytes = slotBytes;
    params.spinNs = static_cast<int32_t>(spinNs);
    params.autoAck = autoAck;
    params.expectedEpoch = expectedEpoch;

    ek::runEp2P2pWait(params, at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(deviceIdx)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ep2P2pRelease(
    int64_t localBasePtr, int64_t peerBasePtr, int64_t slotBytes, int64_t deviceIdx, int64_t expectedEpoch)
{
    TORCH_CHECK(localBasePtr != 0 && slotBytes > 0 && (slotBytes & 255) == 0,
        "ep2_p2p_release: invalid local buffer pointer or slot alignment");
    c10::cuda::CUDAGuard const deviceGuard(static_cast<c10::DeviceIndex>(deviceIdx));
    ek::Ep2P2pReleaseParams params{};
    params.localBase = reinterpret_cast<uint8_t*>(localBasePtr);
    params.peerBase = reinterpret_cast<uint8_t*>(peerBasePtr);
    params.slotBytes = slotBytes;
    params.expectedEpoch = expectedEpoch;

    ek::runEp2P2pRelease(params, at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(deviceIdx)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ep2P2pExchangeV256(int64_t remoteSrcPtr, int64_t remoteBytes, int64_t localSrcPtr, int64_t localDstPtr,
    int64_t localBytes, int64_t recvDstPtr, int64_t recvBytes, int64_t localBasePtr, int64_t peerBasePtr,
    int64_t slotBytes, at::Tensor& state, int64_t pushCtas, int64_t spinNs, bool usePdl, int64_t timeoutNs)
{
    TORCH_CHECK(timeoutNs >= 0, "ep2_p2p_exchange_v256: timeout_ns must be non-negative");
    TORCH_CHECK(state.is_cuda() && state.scalar_type() == at::kInt && state.is_contiguous() && state.numel() >= 2,
        "ep2_p2p_exchange_v256: state must be contiguous CUDA int32 [>=2]");
    TORCH_CHECK(localBasePtr != 0 && peerBasePtr != 0 && slotBytes > 0 && (slotBytes & 255) == 0,
        "ep2_p2p_exchange_v256: invalid symmetric buffer pointers or slot alignment");
    TORCH_CHECK(
        remoteBytes >= 0 && localBytes >= 0 && recvBytes >= 0 && remoteBytes <= slotBytes && recvBytes <= slotBytes,
        "ep2_p2p_exchange_v256: transfer byte counts exceed channel slot capacity");

    c10::cuda::CUDAGuard const deviceGuard(state.device());
    ek::Ep2P2pExchangeParams params{};
    params.remoteSrc = reinterpret_cast<uint8_t const*>(remoteSrcPtr);
    params.remoteBytes = remoteBytes;
    params.localSrc = reinterpret_cast<uint8_t const*>(localSrcPtr);
    params.localDst = reinterpret_cast<uint8_t*>(localDstPtr);
    params.localBytes = localBytes;
    params.recvDst = reinterpret_cast<uint8_t*>(recvDstPtr);
    params.recvBytes = recvBytes;
    params.localBase = reinterpret_cast<uint8_t*>(localBasePtr);
    params.peerBase = reinterpret_cast<uint8_t*>(peerBasePtr);
    params.slotBytes = slotBytes;
    params.state = reinterpret_cast<uint32_t*>(state.data_ptr<int32_t>());
    params.pushCtas = static_cast<int32_t>(pushCtas);
    params.spinNs = static_cast<int32_t>(spinNs);
    params.usePdl = usePdl;
    params.timeoutNs = static_cast<uint64_t>(timeoutNs);

    ek::runEp2P2pExchangeV256(params, at::cuda::getCurrentCUDAStream(state.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def("engram_sm103_supported() -> bool", &tensorrt_llm::torch_ext::engramSm103Supported);
    m.def(
        "engram_adp_hash_exchange("
        "Tensor h0, Tensor h1, int stride0, int stride1, "
        "Tensor(a!) counts, Tensor(b!) state, Tensor(c!) ticket, Tensor peers, "
        "int flags_byte_base, int count, int rank, int grid, "
        "int nranks, int num_layers, int capacity, int heads, int sleep_ns=128, "
        "Tensor(d!)? gathered=None, int max_count=0, bool cuda_rlx=False) -> ()");
    m.def(
        "engram_adp_owner_push("
        "Tensor weight, Tensor scale, Tensor offsets, Tensor counts, "
        "Tensor state, Tensor(a!) ticket, Tensor peers, "
        "int rows_byte_base, int flags_byte_base, int max_count, int num_rows, "
        "int grid, int rank, int nranks, int layer, int num_layers, "
        "int capacity, int heads, int local_heads, int head_start, "
        "int dim, int rpt, bool mxfp4, bool cuda_rlx=False) -> ()");
    m.def(
        "engram_adp_receive_wait("
        "Tensor state, Tensor peers, int local_rows_ptr, int flags_byte_base, "
        "int local_count, int cols, int rank, int nranks, int sleep_ns=64, bool cuda_rlx=False) -> Tensor");
    m.def(
        // With packed inputs, x_prev must contain only the shared expert output.
        "engram_fused_gate_collapse_norm("
        "Tensor? x_prev, Tensor hidden_in, Tensor? post_mix, Tensor? comb_mix, "
        "Tensor? kv, Tensor gate_norm_prod, Tensor pre_mix, Tensor norm_weight, "
        "Tensor(a!) residual_out, Tensor(b!)? y_bf16=None, Tensor(c!)? y_fp8=None, "
        "Tensor(d!)? y_sf=None, Tensor? token_mask=None, "
        "float engram_eps=1e-5, float norm_eps=1e-6, int valid_rows=-1, Tensor? packed=None, "
        "Tensor? scales=None, Tensor? experts=None, int num_experts=0) -> ()");
    m.def(
        "engram_gate_sm103("
        "Tensor hidden, Tensor kv, Tensor weight_prod, Tensor(a!) output, "
        "float eps, bool add_residual=True, bool use_pdl=False) -> ()");
    m.def(
        "ep2_engram_lookup_direct_p2p("
        "Tensor weight, Tensor scale, Tensor ids, Tensor offsets, "
        "int local_base_ptr, int peer_base_ptr, int slot_bytes, Tensor(a!) state, "
        "int total_tokens, int r0_tokens, int my_rank, int num_heads, "
        "int head_start, int local_heads, int packed_row_bytes, "
        "int max_ctas=48, int spin_ns=16, bool mxfp4=True) -> ()");
    m.def(
        "ep2_p2p_wait("
        "int local_base_ptr, int peer_base_ptr, int slot_bytes, "
        "int spin_ns=16, bool auto_ack=False, int device_idx=0, int expected_epoch=-1) -> ()");
    m.def(
        "ep2_p2p_release("
        "int local_base_ptr, int peer_base_ptr, int slot_bytes, int device_idx=0, int expected_epoch=-1) -> ()");
    m.def(
        "ep2_p2p_exchange_v256("
        "int remote_src_ptr, int remote_bytes, int local_src_ptr, int local_dst_ptr, int local_bytes, "
        "int recv_dst_ptr, int recv_bytes, int local_base_ptr, int peer_base_ptr, int slot_bytes, "
        "Tensor(a!) state, int push_ctas=128, int spin_ns=16, bool use_pdl=True, int timeout_ns=0) -> ()");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("engram_adp_hash_exchange", &tensorrt_llm::torch_ext::engramAdpHashExchange);
    m.impl("engram_adp_owner_push", &tensorrt_llm::torch_ext::engramAdpOwnerPush);
    m.impl("engram_adp_receive_wait", &tensorrt_llm::torch_ext::engramAdpReceiveWait);
    m.impl("engram_fused_gate_collapse_norm", &tensorrt_llm::torch_ext::engramFusedGateCollapseNorm);
    m.impl("engram_gate_sm103", &tensorrt_llm::torch_ext::engramGateSm103);
    m.impl("ep2_engram_lookup_direct_p2p", &tensorrt_llm::torch_ext::ep2EngramLookupDirectP2p);
    m.impl("ep2_p2p_exchange_v256", &tensorrt_llm::torch_ext::ep2P2pExchangeV256);
}

TORCH_LIBRARY_IMPL(trtllm, CompositeExplicitAutograd, m)
{
    m.impl("ep2_p2p_wait", &tensorrt_llm::torch_ext::ep2P2pWait);
    m.impl("ep2_p2p_release", &tensorrt_llm::torch_ext::ep2P2pRelease);
}
