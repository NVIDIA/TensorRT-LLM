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

// The decode producer op of the sm_103 dep target (decodeProducer.h): the outputs and cache bytes of
// trtllm::minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert with an NVFP4 index-K, at the decode launch shape.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/decodeProducer.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <limits>
#include <torch/extension.h>
#include <tuple>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

constexpr int64_t kHeadDim = 128;
constexpr int64_t kPageSize = 128;
constexpr int64_t kIndexKBytesPerToken = 72;

void checkCaches(torch::Tensor const& kvData, torch::Tensor const& kvScale, torch::Tensor const& indexK, int64_t hkv)
{
    TORCH_CHECK(kvData.is_cuda() && kvScale.is_cuda() && indexK.is_cuda(), "caches must be CUDA tensors");
    TORCH_CHECK(kvData.scalar_type() == at::ScalarType::Byte && kvScale.scalar_type() == at::ScalarType::Byte
            && indexK.scalar_type() == at::ScalarType::Byte,
        "kv_data_cache, kv_scale_cache and index_k_cache must be uint8 views");
    TORCH_CHECK(kvData.dim() == 5 && kvData.size(1) == 2 && kvData.size(2) == hkv && kvData.size(3) == kPageSize
            && kvData.size(4) == kHeadDim / 2,
        "kv_data_cache must be [pages, 2, num_heads_kv, 128, 64]");
    TORCH_CHECK(kvData.stride(4) == 1 && kvData.stride(3) == kHeadDim / 2
            && kvData.stride(2) == kPageSize * (kHeadDim / 2) && kvData.stride(0) % 2 == 0 && kvData.stride(1) % 2 == 0,
        "kv_data_cache must have contiguous 64-byte token rows in HND layout");
    TORCH_CHECK(kvScale.dim() == 5 && kvScale.size(0) == kvData.size(0) && kvScale.size(1) == 2
            && kvScale.size(2) == hkv && kvScale.size(3) == kPageSize && kvScale.size(4) == kHeadDim / 16,
        "kv_scale_cache must be [pages, 2, num_heads_kv, 128, 8]");
    TORCH_CHECK(kvScale.stride(4) == 1 && kvScale.stride(3) == kHeadDim / 16
            && kvScale.stride(2) == kPageSize * (kHeadDim / 16),
        "kv_scale_cache must have contiguous 8-byte token rows in HND layout");
    TORCH_CHECK(indexK.dim() == 4 && indexK.size(0) == kvData.size(0) && indexK.size(1) == 1
            && indexK.size(2) == kPageSize && indexK.size(3) == kIndexKBytesPerToken && indexK.stride(3) == 1
            && indexK.stride(2) == kIndexKBytesPerToken && indexK.stride(0) % 4 == 0,
        "index_k_cache must be NVFP4 pages [pages, 1, 128, 72]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(kvData.data_ptr()) % 2 == 0
            && reinterpret_cast<uintptr_t>(indexK.data_ptr()) % 4 == 0,
        "paged caches must start at aligned addresses for packed stores");
}

void checkWeight(torch::Tensor const& w, char const* name)
{
    TORCH_CHECK(w.is_cuda() && w.scalar_type() == at::ScalarType::BFloat16 && w.numel() == kHeadDim && w.is_contiguous()
            && reinterpret_cast<uintptr_t>(w.data_ptr()) % 8 == 0,
        name, " must be a contiguous 8-byte-aligned BF16 vector of 128 elements");
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor> minimaxM31Sm103DecodeProducer(torch::Tensor const& packed,
    torch::Tensor& kvDataCache, torch::Tensor& kvScaleCache, torch::Tensor& indexKCache,
    torch::Tensor const& outCacheLoc, torch::Tensor const& kvQuantScale, int64_t numHeadsQ, int64_t numHeadsKV,
    int64_t numHeadsIndex, double eps, torch::Tensor const& qWeight, torch::Tensor const& kWeight,
    torch::Tensor const& indexQWeight, torch::Tensor const& indexKWeight, torch::Tensor const& rotaryCosSin,
    torch::Tensor const& positionIds, int64_t lanes, int64_t block, bool enablePdl)
{
    TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::ScalarType::BFloat16 && packed.dim() == 2
            && packed.is_contiguous() && reinterpret_cast<uintptr_t>(packed.data_ptr()) % 8 == 0,
        "packed must be a contiguous 8-byte-aligned BF16 [num_tokens, width] tensor");
    TORCH_CHECK(numHeadsQ > 0 && numHeadsKV > 0 && numHeadsIndex == numHeadsKV,
        "the decode producer needs num_heads_index == num_heads_kv");
    int64_t const totalHeads = numHeadsQ + 2 * numHeadsKV + numHeadsIndex + 1;
    TORCH_CHECK(packed.size(1) == totalHeads * kHeadDim, "packed width must be (Hq + 2 Hkv + Hidx + 1) * 128");
    int64_t const numTokens = packed.size(0);
    TORCH_CHECK(numTokens * totalHeads < std::numeric_limits<int32_t>::max(), "launch geometry exceeds int32");
    checkCaches(kvDataCache, kvScaleCache, indexKCache, numHeadsKV);
    TORCH_CHECK(kvQuantScale.is_cuda() && kvQuantScale.scalar_type() == at::ScalarType::Float
            && kvQuantScale.is_contiguous() && kvQuantScale.numel() >= 3,
        "kv_quant_scale must be a contiguous FP32 tensor of at least 3 values");
    TORCH_CHECK(outCacheLoc.is_cuda() && outCacheLoc.scalar_type() == at::ScalarType::Int && outCacheLoc.is_contiguous()
            && outCacheLoc.numel() >= numTokens,
        "out_cache_loc must be a contiguous int32 tensor of at least num_tokens slots");
    TORCH_CHECK(positionIds.is_cuda() && positionIds.scalar_type() == at::ScalarType::Int && positionIds.is_contiguous()
            && positionIds.numel() == numTokens,
        "position_ids must be a contiguous int32 tensor of num_tokens values");
    TORCH_CHECK(rotaryCosSin.is_cuda() && rotaryCosSin.scalar_type() == at::ScalarType::Float
            && rotaryCosSin.is_contiguous() && rotaryCosSin.dim() == 3 && rotaryCosSin.size(1) == 2
            && rotaryCosSin.size(2) == 32 && reinterpret_cast<uintptr_t>(rotaryCosSin.data_ptr()) % 16 == 0,
        "rotary_cos_sin must be a contiguous 16-byte-aligned FP32 [positions, 2, 32] table");
    checkWeight(qWeight, "q_weight");
    checkWeight(kWeight, "k_weight");
    checkWeight(indexQWeight, "index_q_weight");
    checkWeight(indexKWeight, "index_k_weight");
    TORCH_CHECK(lanes == TRTLLM_MV2_NS::kernels::kDecodeProducerLanesWide
            || lanes == TRTLLM_MV2_NS::kernels::kDecodeProducerLanesNarrow,
        "lanes must be 16 or 32");
    TORCH_CHECK(block == 64 || block == 128 || block == 256, "block must be 64, 128 or 256");

    auto qOut = torch::empty({numTokens, numHeadsQ, kHeadDim}, packed.options().dtype(at::ScalarType::Float8_e4m3fn));
    auto indexQOut
        = torch::empty({numTokens, numHeadsIndex, kHeadDim}, packed.options().dtype(at::ScalarType::Float8_e4m3fn));
    if (numTokens == 0)
    {
        return {qOut, indexQOut};
    }

    TRTLLM_MV2_NS::kernels::DecodeProducerParams p{};
    p.packed = packed.data_ptr();
    p.qOut = qOut.data_ptr();
    p.indexQOut = indexQOut.data_ptr();
    p.kvData = static_cast<uint8_t*>(kvDataCache.data_ptr());
    p.kvScale = static_cast<uint8_t*>(kvScaleCache.data_ptr());
    p.indexK = static_cast<uint8_t*>(indexKCache.data_ptr());
    p.outCacheLoc = outCacheLoc.data_ptr<int>();
    p.kvQuantScale = kvQuantScale.data_ptr<float>();
    p.qWeight = qWeight.data_ptr();
    p.kWeight = kWeight.data_ptr();
    p.indexQWeight = indexQWeight.data_ptr();
    p.indexKWeight = indexKWeight.data_ptr();
    p.rotaryCosSin = rotaryCosSin.data_ptr<float>();
    p.positionIds = positionIds.data_ptr<int>();
    p.dataPageStride = kvDataCache.stride(0);
    p.dataPlaneStride = kvDataCache.stride(1);
    p.dataHeadStride = kvDataCache.stride(2);
    p.dataTokenStride = kvDataCache.stride(3);
    p.scalePageStride = kvScaleCache.stride(0);
    p.scalePlaneStride = kvScaleCache.stride(1);
    p.scaleHeadStride = kvScaleCache.stride(2);
    p.indexPageStride = indexKCache.stride(0);
    p.numPages = kvDataCache.size(0);
    p.numTokens = static_cast<int>(numTokens);
    p.numHeadsQ = static_cast<int>(numHeadsQ);
    p.numHeadsKV = static_cast<int>(numHeadsKV);
    p.numHeadsIndex = static_cast<int>(numHeadsIndex);
    p.eps = static_cast<float>(eps);

    auto stream = at::cuda::getCurrentCUDAStream(packed.get_device());
    C10_CUDA_CHECK(TRTLLM_MV2_NS::kernels::launchDecodeProducer(
        p, static_cast<int>(lanes), static_cast<int>(block), enablePdl, stream));
    return {qOut, indexQOut};
}

void minimaxM31Sm103DecodeProducerWarm(torch::Tensor const& anchor)
{
    TORCH_CHECK(anchor.is_cuda(), "anchor must be a CUDA tensor on the device to load the producer on");
    c10::cuda::CUDAGuard guard(anchor.device());
    C10_CUDA_CHECK(TRTLLM_MV2_NS::kernels::warmDecodeProducer());
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_sm103_decode_producer(Tensor packed, Tensor(a!) kv_data_cache, Tensor(b!) kv_scale_cache, "
        "Tensor(c!) index_k_cache, Tensor out_cache_loc, Tensor kv_quant_scale, int num_heads_q, int num_heads_kv, "
        "int num_heads_index, float eps, Tensor q_weight, Tensor k_weight, Tensor index_q_weight, Tensor "
        "index_k_weight, Tensor rotary_cos_sin, Tensor position_ids, int lanes, int block, bool enable_pdl) -> "
        "(Tensor, Tensor)");
    m.def("minimax_m31_sm103_decode_producer_warm(Tensor anchor) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_sm103_decode_producer", &TRTLLM_MV2_NS::torch_ext::minimaxM31Sm103DecodeProducer);
    m.impl("minimax_m31_sm103_decode_producer_warm", &TRTLLM_MV2_NS::torch_ext::minimaxM31Sm103DecodeProducerWarm);
}
