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

// minimax_m31_dep_decode_producer: the sparse layers' NVFP4 QKV + indexer norm / RoPE / KV-insert producer at the
// decode launch shape (attnDecodeProducer.cu). The Python side (attention/producer.py) checks every layout this file
// assumes before it calls the op; the checks here guard the launch geometry.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/attnDecodeProducer.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <initializer_list>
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

std::tuple<torch::Tensor, torch::Tensor> decodeProducer(torch::Tensor const& packed, torch::Tensor& kvData,
    torch::Tensor& kvScale, torch::Tensor& indexK, torch::Tensor const& outCacheLoc, torch::Tensor const& kvQuantScale,
    int64_t numHeadsQ, int64_t numHeadsKV, int64_t numHeadsIndex, double eps, torch::Tensor const& qWeight,
    torch::Tensor const& kWeight, torch::Tensor const& indexQWeight, torch::Tensor const& indexKWeight,
    torch::Tensor const& rotaryCosSin, torch::Tensor const& positionIds, int64_t lanes, int64_t block)
{
    namespace k = TRTLLM_MV2_NS::kernels::minimaxM31Sm103Dep;
    TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::ScalarType::BFloat16 && packed.dim() == 2
            && packed.is_contiguous(),
        "minimax_m31_dep_decode_producer: packed must be contiguous CUDA bfloat16 [tokens, width]");
    int64_t constexpr kMaxHeads = std::numeric_limits<int>::max() / (4 * kHeadDim);
    TORCH_CHECK(numHeadsQ > 0 && numHeadsQ <= kMaxHeads && numHeadsKV > 0 && numHeadsKV <= kMaxHeads
            && numHeadsIndex > 0 && numHeadsIndex <= kMaxHeads,
        "minimax_m31_dep_decode_producer: head counts must be positive and within int32");
    int64_t const totalHeads = numHeadsQ + 2 * numHeadsKV + numHeadsIndex + 1;
    TORCH_CHECK(packed.size(1) == totalHeads * kHeadDim, "minimax_m31_dep_decode_producer: packed width mismatch");
    int64_t const numTokens = packed.size(0);
    TORCH_CHECK(numTokens <= std::numeric_limits<int>::max() / totalHeads,
        "minimax_m31_dep_decode_producer: launch geometry exceeds int32");
    TORCH_CHECK(lanes == 16 || lanes == 32, "minimax_m31_dep_decode_producer: lanes must be 16 or 32");
    TORCH_CHECK(block == 64 || block == 128 || block == 256,
        "minimax_m31_dep_decode_producer: block must be 64, 128 or "
        "256");
    TORCH_CHECK(kvData.scalar_type() == at::ScalarType::Byte && kvScale.scalar_type() == at::ScalarType::Byte
            && indexK.scalar_type() == at::ScalarType::Byte,
        "minimax_m31_dep_decode_producer: caches must be uint8 views");
    TORCH_CHECK(
        kvData.dim() == 5 && kvScale.dim() == 5 && indexK.dim() == 4, "minimax_m31_dep_decode_producer: cache ranks");
    for (torch::Tensor const* t : std::initializer_list<torch::Tensor const*>{&kvData, &kvScale, &indexK, &outCacheLoc,
             &kvQuantScale, &qWeight, &kWeight, &indexQWeight, &indexKWeight, &rotaryCosSin, &positionIds})
    {
        TORCH_CHECK(t->device() == packed.device(),
            "minimax_m31_dep_decode_producer: every input must be on the device of packed");
    }
    auto qOut = torch::empty({numTokens, numHeadsQ, kHeadDim}, packed.options().dtype(at::ScalarType::Float8_e4m3fn));
    auto iqOut
        = torch::empty({numTokens, numHeadsIndex, kHeadDim}, packed.options().dtype(at::ScalarType::Float8_e4m3fn));
    if (numTokens == 0)
    {
        return {qOut, iqOut};
    }
    k::DecodeProducerParams p{};
    p.packed = reinterpret_cast<__nv_bfloat16 const*>(packed.data_ptr());
    p.qOut = reinterpret_cast<__nv_fp8_e4m3*>(qOut.data_ptr());
    p.iqOut = reinterpret_cast<__nv_fp8_e4m3*>(iqOut.data_ptr());
    p.kvData = reinterpret_cast<uint8_t*>(kvData.data_ptr());
    p.kvScale = reinterpret_cast<uint8_t*>(kvScale.data_ptr());
    p.indexK = reinterpret_cast<uint8_t*>(indexK.data_ptr());
    p.outLoc = outCacheLoc.data_ptr<int>();
    p.kvQuantScale = kvQuantScale.data_ptr<float>();
    p.qW = reinterpret_cast<__nv_bfloat16 const*>(qWeight.data_ptr());
    p.kW = reinterpret_cast<__nv_bfloat16 const*>(kWeight.data_ptr());
    p.iqW = reinterpret_cast<__nv_bfloat16 const*>(indexQWeight.data_ptr());
    p.ikW = reinterpret_cast<__nv_bfloat16 const*>(indexKWeight.data_ptr());
    p.rope = rotaryCosSin.data_ptr<float>();
    p.pos = positionIds.data_ptr<int>();
    p.dataPageStride = kvData.stride(0);
    p.dataPlaneStride = kvData.stride(1);
    p.dataHeadStride = kvData.stride(2);
    p.dataTokenStride = kvData.stride(3);
    p.scalePageStride = kvScale.stride(0);
    p.scalePlaneStride = kvScale.stride(1);
    p.scaleHeadStride = kvScale.stride(2);
    p.indexPageStride = indexK.stride(0);
    // An NVFP4 index-K page holds the E2M1 rows [128, 64] and then their E4M3 scales [128, 8].
    p.indexTokenStride = kHeadDim / 2;
    p.indexScaleOffset = kPageSize * (kHeadDim / 2);
    p.numPages = kvData.size(0);
    p.numTokens = static_cast<int>(numTokens);
    p.numHeadsQ = static_cast<int>(numHeadsQ);
    p.numHeadsKV = static_cast<int>(numHeadsKV);
    p.numHeadsIndex = static_cast<int>(numHeadsIndex);
    p.totalHeads = static_cast<int>(totalHeads);
    p.eps = static_cast<float>(eps);
    c10::cuda::CUDAGuard guard(packed.device());
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream(packed.get_device());
    C10_CUDA_CHECK(k::invokeDecodeProducer(p, static_cast<int>(lanes), static_cast<int>(block), stream));
    return {qOut, iqOut};
}

void decodeProducerWarm(torch::Tensor const& anchor)
{
    c10::cuda::CUDAGuard guard(anchor.device());
    C10_CUDA_CHECK(TRTLLM_MV2_NS::kernels::minimaxM31Sm103Dep::warmDecodeProducer());
}

} // namespace

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_dep_decode_producer(Tensor packed, Tensor(a!) kv_data_cache, Tensor(b!) kv_scale_cache, "
        "Tensor(c!) index_k_cache, Tensor out_cache_loc, Tensor kv_quant_scale, int num_heads_q, int num_heads_kv, "
        "int num_heads_index, float eps, Tensor q_weight, Tensor k_weight, Tensor index_q_weight, Tensor "
        "index_k_weight, Tensor rotary_cos_sin, Tensor position_ids, int lanes, int block) -> (Tensor, Tensor)");
    m.def("minimax_m31_dep_decode_producer_warm(Tensor anchor) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_dep_decode_producer", &TRTLLM_MV2_NS::torch_ext::decodeProducer);
    m.impl("minimax_m31_dep_decode_producer_warm", &TRTLLM_MV2_NS::torch_ext::decodeProducerWarm);
}
