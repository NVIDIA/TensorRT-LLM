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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/csrc/msaCtxInsertSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <tuple>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace kernels = TRTLLM_MV2_NS::kernels::minimaxM31;

//! Torch op for the producer in msaCtxInsertSm103.h. Arguments: packed bf16 [T, (Hq + 3 Hkv + 1) * 128]
//! (Hidx == Hkv), main_cache uint8 [P, 2, Hkv, 128, 64], scale_buffers uint8 [P, 2, Hkv, 128, 8], index_k_cache
//! uint8 [P, 1, 128, 72], out_cache_loc int32 [>= T], kv_quant_scale fp32 [>= 3], bf16 norm weights [128],
//! rotary_cos_sin fp32 [positions, 2, 32], position_ids int32 [T]. Returns E4M3 q [T, Hq, 128] and
//! index_q [T, Hidx, 128].
std::tuple<torch::Tensor, torch::Tensor> minimaxM31CtxInsert(torch::Tensor const& packed, torch::Tensor& mainCache,
    torch::Tensor& scaleBuffers, torch::Tensor& indexKCache, torch::Tensor const& outCacheLoc,
    torch::Tensor const& kvQuantScale, int64_t numHeadsQ, int64_t numHeadsKV, int64_t numHeadsIndex, int64_t headDim,
    int64_t rotaryDim, double eps, torch::Tensor const& qWeight, torch::Tensor const& kWeight,
    torch::Tensor const& indexQWeight, torch::Tensor const& indexKWeight, torch::Tensor const& rotaryCosSin,
    torch::Tensor const& positionIds, bool compiled, bool enablePdl)
{
    constexpr int64_t kHD = kernels::kCtxInsertHeadDim;
    constexpr int64_t kPage = kernels::kCtxInsertPageSize;
    TORCH_CHECK(headDim == kHD && rotaryDim == kernels::kCtxInsertRotaryDim,
        "minimax_m31_ctx_insert: head_dim 128 and rotary_dim 64 only");
    TORCH_CHECK(numHeadsQ > 0 && numHeadsKV > 0 && numHeadsIndex == numHeadsKV,
        "minimax_m31_ctx_insert: positive head counts with num_heads_index == num_heads_kv");
    TORCH_CHECK(
        packed.is_cuda() && packed.scalar_type() == at::kBFloat16 && packed.dim() == 2 && packed.is_contiguous(),
        "minimax_m31_ctx_insert: packed must be a contiguous bf16 [tokens, width]");
    int64_t const numTokens = packed.size(0);
    int64_t const totalHeads = numHeadsQ + 2 * numHeadsKV + numHeadsIndex + 1;
    TORCH_CHECK(
        packed.size(1) == totalHeads * kHD, "minimax_m31_ctx_insert: packed width must be (Hq + 3 Hkv + 1) * 128");
    TORCH_CHECK(numTokens * totalHeads < (int64_t{1} << 31), "minimax_m31_ctx_insert: too many packed rows");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(packed.data_ptr()) % 8 == 0, "minimax_m31_ctx_insert: packed not 8-byte aligned");

    TORCH_CHECK(mainCache.is_cuda() && mainCache.scalar_type() == at::kByte && mainCache.dim() == 5
            && mainCache.size(1) == 2 && mainCache.size(2) == numHeadsKV && mainCache.size(3) == kPage
            && mainCache.size(4) == kHD / 2 && mainCache.stride(4) == 1 && mainCache.stride(3) == kHD / 2
            && mainCache.stride(2) == kPage * (kHD / 2) && mainCache.stride(0) % 2 == 0 && mainCache.stride(1) % 2 == 0
            && reinterpret_cast<uintptr_t>(mainCache.data_ptr()) % 2 == 0,
        "minimax_m31_ctx_insert: main_cache must be uint8 [pages, 2, Hkv, 128, 64] with packed token rows");
    int64_t const numPages = mainCache.size(0);
    TORCH_CHECK(scaleBuffers.is_cuda() && scaleBuffers.scalar_type() == at::kByte && scaleBuffers.dim() == 5
            && scaleBuffers.size(0) == numPages && scaleBuffers.size(1) == 2 && scaleBuffers.size(2) == numHeadsKV
            && scaleBuffers.size(3) == kPage && scaleBuffers.size(4) == kHD / 16 && scaleBuffers.stride(4) == 1
            && scaleBuffers.stride(3) == kHD / 16 && scaleBuffers.stride(2) == kPage * (kHD / 16),
        "minimax_m31_ctx_insert: scale_buffers must be uint8 [pages, 2, Hkv, 128, 8] with packed token rows");
    TORCH_CHECK(indexKCache.is_cuda() && indexKCache.scalar_type() == at::kByte && indexKCache.dim() == 4
            && indexKCache.size(0) == numPages && indexKCache.size(1) == 1 && indexKCache.size(2) == kPage
            && indexKCache.size(3) == kHD / 2 + kHD / 16 && indexKCache.stride(3) == 1
            && indexKCache.stride(2) == kHD / 2 + kHD / 16 && indexKCache.stride(0) % 4 == 0
            && reinterpret_cast<uintptr_t>(indexKCache.data_ptr()) % 4 == 0,
        "minimax_m31_ctx_insert: index_k_cache must be the NVFP4 index-K pages, uint8 [pages, 1, 128, 72]");
    TORCH_CHECK(outCacheLoc.is_cuda() && outCacheLoc.scalar_type() == at::kInt && outCacheLoc.is_contiguous()
            && outCacheLoc.numel() >= numTokens,
        "minimax_m31_ctx_insert: out_cache_loc must be a contiguous int32 with one slot per token");
    TORCH_CHECK(positionIds.is_cuda() && positionIds.scalar_type() == at::kInt && positionIds.is_contiguous()
            && positionIds.numel() == numTokens,
        "minimax_m31_ctx_insert: position_ids must be a contiguous int32 [tokens]");
    TORCH_CHECK(kvQuantScale.is_cuda() && kvQuantScale.scalar_type() == at::kFloat && kvQuantScale.is_contiguous()
            && kvQuantScale.numel() >= 3,
        "minimax_m31_ctx_insert: kv_quant_scale must be a contiguous fp32 with at least 3 values");
    for (torch::Tensor const* w : {&qWeight, &kWeight, &indexQWeight, &indexKWeight})
    {
        TORCH_CHECK(w->is_cuda() && w->scalar_type() == at::kBFloat16 && w->is_contiguous() && w->numel() == kHD,
            "minimax_m31_ctx_insert: norm weights must be contiguous bf16 [128]");
    }
    TORCH_CHECK(rotaryCosSin.is_cuda() && rotaryCosSin.scalar_type() == at::kFloat && rotaryCosSin.is_contiguous()
            && rotaryCosSin.dim() == 3 && rotaryCosSin.size(1) == 2
            && rotaryCosSin.size(2) == kernels::kCtxInsertRotaryDim / 2,
        "minimax_m31_ctx_insert: rotary_cos_sin must be a contiguous fp32 [positions, 2, 32]");

    auto const fp8 = packed.options().dtype(at::kFloat8_e4m3fn);
    torch::Tensor qOut = torch::empty({numTokens, numHeadsQ, kHD}, fp8);
    torch::Tensor indexQOut = torch::empty({numTokens, numHeadsIndex, kHD}, fp8);

    kernels::CtxInsertParams p{};
    p.packedInput = packed.data_ptr();
    p.qOutput = qOut.data_ptr();
    p.indexQOutput = indexQOut.data_ptr();
    p.kvDataCache = mainCache.data_ptr<uint8_t>();
    p.kvScaleCache = scaleBuffers.data_ptr<uint8_t>();
    p.indexKCache = indexKCache.data_ptr<uint8_t>();
    p.outCacheLoc = outCacheLoc.data_ptr<int32_t>();
    p.kvQuantScale = kvQuantScale.data_ptr<float>();
    p.dataPageStride = mainCache.stride(0);
    p.dataPlaneStride = mainCache.stride(1);
    p.dataHeadStride = mainCache.stride(2);
    p.dataTokenStride = mainCache.stride(3);
    p.scalePageStride = scaleBuffers.stride(0);
    p.scalePlaneStride = scaleBuffers.stride(1);
    p.scaleHeadStride = scaleBuffers.stride(2);
    p.indexPageStride = indexKCache.stride(0);
    p.numPages = numPages;
    p.numTokens = static_cast<int>(numTokens);
    p.numHeadsQ = static_cast<int>(numHeadsQ);
    p.numHeadsKV = static_cast<int>(numHeadsKV);
    p.numHeadsIndex = static_cast<int>(numHeadsIndex);
    p.eps = static_cast<float>(eps);
    p.qWeight = qWeight.data_ptr();
    p.kWeight = kWeight.data_ptr();
    p.indexQWeight = indexQWeight.data_ptr();
    p.indexKWeight = indexKWeight.data_ptr();
    p.rotaryCosSin = rotaryCosSin.data_ptr<float>();
    p.positionIds = positionIds.data_ptr<int32_t>();

    at::cuda::CUDAGuard const guard(packed.device());
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream(packed.get_device());
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    bool const tokenCentric
        = !compiled && capture == cudaStreamCaptureStatusNone && numTokens >= kernels::kCtxInsertTokenCentricMinTokens;
    cudaError_t const e = tokenCentric ? kernels::invokeCtxInsert(p, enablePdl, stream)
                                       : kernels::invokeCtxInsertPerHead(p, enablePdl, stream);
    TORCH_CHECK(e == cudaSuccess, "minimax_m31_ctx_insert launch: ", cudaGetErrorString(e));
    return {qOut, indexQOut};
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_ctx_insert(Tensor packed, Tensor(a!) main_cache, Tensor(b!) scale_buffers, "
        "Tensor(c!) index_k_cache, Tensor out_cache_loc, Tensor kv_quant_scale, int num_heads_q, int num_heads_kv, "
        "int num_heads_index, int head_dim, int rotary_dim, float eps, Tensor q_weight, Tensor k_weight, "
        "Tensor index_q_weight, Tensor index_k_weight, Tensor rotary_cos_sin, Tensor position_ids, bool compiled, "
        "bool enable_pdl=False) -> (Tensor, Tensor)");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_ctx_insert", &TRTLLM_MV2_NS::torch_ext::minimaxM31CtxInsert);
}
