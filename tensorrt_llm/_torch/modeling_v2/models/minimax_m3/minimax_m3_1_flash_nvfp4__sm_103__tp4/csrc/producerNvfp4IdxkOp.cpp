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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/csrc/producerNvfp4IdxkSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <initializer_list>
#include <vector>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

//! kernels::launchProducerNvfp4Idxk: returns (q FP8 [T, 16, 128], index_q FP8 [T, 1, 128]) and writes K / V into
//! `kvData` / `kvScale` and index-K into `indexK` at each token's slot.
std::vector<at::Tensor> producerNvfp4Idxk(at::Tensor const& packed, at::Tensor& kvData, at::Tensor& kvScale,
    at::Tensor& indexK, at::Tensor const& outCacheLoc, at::Tensor const& kvQuantScale, double eps,
    at::Tensor const& qWeight, at::Tensor const& kWeight, at::Tensor const& indexQWeight,
    at::Tensor const& indexKWeight, at::Tensor const& rotaryCosSin, at::Tensor const& positionIds, bool pdl, bool early)
{
    constexpr int64_t kHeadsQ = kernels::kProducerHeadsQ;
    constexpr int64_t kHeadDim = kernels::kProducerHeadDim;
    constexpr int64_t kPageSize = kernels::kProducerPageSize;
    constexpr int64_t kRowBytes = kernels::kProducerIndexKRowBytes;
    TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kBFloat16 && packed.dim() == 2
            && packed.size(1) == (kHeadsQ + 4) * kHeadDim && packed.is_contiguous()
            && reinterpret_cast<uintptr_t>(packed.data_ptr()) % 8 == 0,
        "producer_nvfp4_idxk: packed must be contiguous BF16 [T, 20 * 128]");
    TORCH_CHECK(kvData.scalar_type() == at::kByte && kvData.dim() == 5 && kvData.size(0) > 0 && kvData.size(1) == 2
            && kvData.size(2) == 1 && kvData.size(3) == kPageSize && kvData.size(4) == kHeadDim / 2
            && kvData.stride(4) == 1 && kvData.stride(3) == kvData.size(4)
            && kvData.stride(2) == kvData.size(3) * kvData.stride(3) && kvData.stride(1) >= kvData.stride(2)
            && kvData.stride(0) >= 2 * kvData.stride(1) && kvData.stride(0) % 2 == 0 && kvData.stride(1) % 2 == 0
            && reinterpret_cast<uintptr_t>(kvData.data_ptr()) % 2 == 0,
        "producer_nvfp4_idxk: kv_data must be the NVFP4 pool [pages, 2, 1, 128, 64] uint8, 2-byte aligned");
    TORCH_CHECK(kvScale.scalar_type() == at::kByte && kvScale.dim() == 5 && kvScale.size(0) == kvData.size(0)
            && kvScale.size(1) == 2 && kvScale.size(2) == 1 && kvScale.size(3) == kPageSize
            && kvScale.size(4) == kHeadDim / 16 && kvScale.stride(4) == 1 && kvScale.stride(3) == kvScale.size(4)
            && kvScale.stride(2) == kvScale.size(3) * kvScale.stride(3) && kvScale.stride(1) >= kvScale.stride(2)
            && kvScale.stride(0) >= 2 * kvScale.stride(1),
        "producer_nvfp4_idxk: kv_scale must be the E4M3 scale pool [pages, 2, 1, 128, 8] uint8");
    TORCH_CHECK(indexK.scalar_type() == at::kByte && indexK.dim() == 4 && indexK.size(0) == kvData.size(0)
            && indexK.size(1) == 1 && indexK.size(2) == kPageSize && indexK.size(3) == kRowBytes
            && indexK.stride(3) == 1 && indexK.stride(2) == kRowBytes && indexK.stride(0) >= kPageSize * kRowBytes
            && indexK.stride(0) % 4 == 0 && reinterpret_cast<uintptr_t>(indexK.data_ptr()) % 4 == 0,
        "producer_nvfp4_idxk: index_k must be the raw NVFP4 page [pages, 1, 128, 72] uint8");
    int64_t const numTokens = packed.size(0);
    TORCH_CHECK(
        outCacheLoc.scalar_type() == at::kInt && outCacheLoc.is_contiguous() && outCacheLoc.numel() >= numTokens,
        "producer_nvfp4_idxk: out_cache_loc must be int32 [>= T]");
    TORCH_CHECK(
        positionIds.scalar_type() == at::kInt && positionIds.is_contiguous() && positionIds.numel() >= numTokens,
        "producer_nvfp4_idxk: position_ids must be int32 [>= T]");
    TORCH_CHECK(kvQuantScale.scalar_type() == at::kFloat && kvQuantScale.is_contiguous() && kvQuantScale.numel() >= 3,
        "producer_nvfp4_idxk: kv_quant_scale must be fp32 [>= 3]");
    TORCH_CHECK(rotaryCosSin.scalar_type() == at::kFloat && rotaryCosSin.is_contiguous() && rotaryCosSin.dim() == 3
            && rotaryCosSin.size(1) == 2 && rotaryCosSin.size(2) == 32
            && reinterpret_cast<uintptr_t>(rotaryCosSin.data_ptr()) % 16 == 0,
        "producer_nvfp4_idxk: rotary_cos_sin must be fp32 [positions, 2, 32], 16-byte aligned");
    for (auto const* w : {&qWeight, &kWeight, &indexQWeight, &indexKWeight})
    {
        TORCH_CHECK(w->scalar_type() == at::kBFloat16 && w->is_contiguous() && w->numel() == kHeadDim
                && reinterpret_cast<uintptr_t>(w->data_ptr()) % 8 == 0,
            "producer_nvfp4_idxk: norm weights must be BF16 [128], 8-byte aligned");
    }
    for (at::Tensor const* t : std::initializer_list<at::Tensor const*>{&kvData, &kvScale, &indexK, &outCacheLoc,
             &kvQuantScale, &qWeight, &kWeight, &indexQWeight, &indexKWeight, &rotaryCosSin, &positionIds})
    {
        TORCH_CHECK(t->device() == packed.device(), "producer_nvfp4_idxk: every operand must be on packed's device");
    }
    c10::cuda::CUDAGuard const deviceGuard{packed.device()};
    auto const fp8 = packed.options().dtype(at::kFloat8_e4m3fn);
    auto qOut = torch::empty({numTokens, kHeadsQ, kHeadDim}, fp8);
    auto indexQOut = torch::empty({numTokens, 1, kHeadDim}, fp8);
    if (numTokens == 0)
    {
        return {qOut, indexQOut};
    }
    kernels::ProducerNvfp4IdxkParams p{};
    p.packed = reinterpret_cast<__nv_bfloat16 const*>(packed.data_ptr());
    p.qOut = reinterpret_cast<__nv_fp8_e4m3*>(qOut.data_ptr());
    p.indexQOut = reinterpret_cast<__nv_fp8_e4m3*>(indexQOut.data_ptr());
    p.kvData = kvData.data_ptr<uint8_t>();
    p.kvScale = kvScale.data_ptr<uint8_t>();
    p.indexK = indexK.data_ptr<uint8_t>();
    p.outCacheLoc = outCacheLoc.data_ptr<int>();
    p.kvQuantScale = kvQuantScale.data_ptr<float>();
    p.dataPageStride = kvData.stride(0);
    p.dataPlaneStride = kvData.stride(1);
    p.dataHeadStride = kvData.stride(2);
    p.dataTokenStride = kvData.stride(3);
    p.scalePageStride = kvScale.stride(0);
    p.scalePlaneStride = kvScale.stride(1);
    p.scaleHeadStride = kvScale.stride(2);
    p.indexPageStride = indexK.stride(0);
    p.numPages = kvData.size(0);
    p.numTokens = static_cast<int>(numTokens);
    p.eps = static_cast<float>(eps);
    p.qWeight = reinterpret_cast<__nv_bfloat16 const*>(qWeight.data_ptr());
    p.kWeight = reinterpret_cast<__nv_bfloat16 const*>(kWeight.data_ptr());
    p.indexQWeight = reinterpret_cast<__nv_bfloat16 const*>(indexQWeight.data_ptr());
    p.indexKWeight = reinterpret_cast<__nv_bfloat16 const*>(indexKWeight.data_ptr());
    p.rotaryCosSin = rotaryCosSin.data_ptr<float>();
    p.positionIds = positionIds.data_ptr<int>();
    cudaError_t const err
        = kernels::launchProducerNvfp4Idxk(p, early, pdl, at::cuda::getCurrentCUDAStream(packed.get_device()));
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TORCH_CHECK(false, "producer_nvfp4_idxk launch: ", cudaGetErrorString(err));
    }
    return {qOut, indexQOut};
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_tp4_producer_nvfp4_idxk(Tensor packed, Tensor(a!) kv_data, Tensor(b!) kv_scale, "
        "Tensor(c!) index_k, Tensor out_cache_loc, Tensor kv_quant_scale, float eps, Tensor q_weight, "
        "Tensor k_weight, Tensor index_q_weight, Tensor index_k_weight, Tensor rotary_cos_sin, Tensor position_ids, "
        "bool pdl, bool early) -> Tensor[]");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_tp4_producer_nvfp4_idxk", &TRTLLM_MV2_NS::torch_ext::producerNvfp4Idxk);
}
