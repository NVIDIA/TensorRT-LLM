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

#include "mistral_large4/mistral_large_4_nvfp4__sm_107__tp/csrc/ml4Tp4Iss.h"
#include "tensorrt_llm/common/mcastDevMemUtils.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"
#include "tensorrt_llm/runtime/mcastDeviceMemory.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace iss = TRTLLM_MV2_NS::kernels::mistral_large4::tp4;

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{
namespace
{

void checkBatch(at::Tensor const& lengths, int64_t rank, int64_t nextN)
{
    TORCH_CHECK(lengths.is_cuda() && lengths.scalar_type() == at::kInt && lengths.dim() == 1 && lengths.is_contiguous()
            && lengths.numel() >= 1 && lengths.numel() <= iss::kBatch,
        "TP4 ISS requires a CUDA int32 vector of 1..16 lengths");
    TORCH_CHECK(rank >= 0 && rank < iss::kRanks && (nextN == 1 || nextN == 4), "Invalid TP4 ISS rank or next_n");
}

bool validBuffer(at::Tensor const& buffer, int64_t rank)
{
    if (!buffer.is_cuda() || buffer.scalar_type() != at::kInt || !buffer.is_contiguous()
        || buffer.numel() != iss::kWorkspaceWords || rank < 0 || rank >= iss::kRanks)
    {
        return false;
    }
    auto* const mem = tensorrt_llm::common::findMcastDevMemBuffer(buffer.data_ptr());
    return mem && mem->getWorldSize() == iss::kRanks && mem->getRank() == static_cast<size_t>(rank)
        && mem->getMulticastPtr() && mem->getUnicastPtr(static_cast<uint32_t>(rank)) == buffer.data_ptr();
}

} // namespace

// Load-time query only. The empty probe precedes collective allocation.
int64_t tp4IssCapacity(at::Tensor const& buffer, int64_t rank)
{
    c10::cuda::CUDAGuard const guard(buffer.device());
    return buffer.numel() == 0 || validBuffer(buffer, rank) ? iss::residentRows() : 0;
}

void tp4IssPrepare(at::Tensor const& lengths, at::Tensor const& pages, at::Tensor& contexts, at::Tensor& table,
    int64_t rank, int64_t nextN, int64_t pageSize, int64_t bypass)
{
    checkBatch(lengths, rank, nextN);
    c10::cuda::CUDAGuard const guard(lengths.device());
    auto const batch = lengths.numel();
    TORCH_CHECK(pageSize == 32 || pageSize == 64, "Unsupported TP4 ISS page size");
    TORCH_CHECK(bypass >= iss::kTopK && bypass <= iss::kMaxLocalBypass && (bypass % iss::kAlignment) == 0,
        "TP4 ISS bypass must be a multiple of 128 in [2048, 131072]");
    TORCH_CHECK(pages.device() == lengths.device() && pages.scalar_type() == at::kInt && pages.dim() == 2
            && pages.size(0) == batch && pages.stride(1) == 1 && pages.size(1) > 0 && pages.size(1) <= iss::kMaxLength,
        "Expected int32 INDEX_KEY page rows");
    TORCH_CHECK(contexts.device() == lengths.device() && contexts.sizes() == lengths.sizes() && contexts.is_contiguous()
            && contexts.scalar_type() == at::kInt && table.device() == lengths.device() && table.is_contiguous()
            && table.scalar_type() == at::kInt && table.dim() == 2 && table.size(0) == batch && table.size(1) > 0
            && table.size(1) <= iss::kMaxLength,
        "Invalid TP4 ISS shard buffers");
    iss::ShardParams const params{lengths.data_ptr<int>(), pages.data_ptr<int>(), pages.stride(0),
        static_cast<int>(pages.size(1)), contexts.data_ptr<int>(), table.data_ptr<int>(),
        static_cast<int>(table.size(1)), static_cast<int>(pageSize), static_cast<int>(rank), static_cast<int>(nextN),
        static_cast<int>(bypass)};
    iss::prepare(params, static_cast<int>(batch), at::cuda::getCurrentCUDAStream());
}

void tp4IssSelect(at::Tensor const& logits, at::Tensor const& lengths, at::Tensor& out, at::Tensor& buffer,
    at::Tensor& state, at::Tensor& localBnd, int64_t rank, int64_t nextN, int64_t bypass)
{
    checkBatch(lengths, rank, nextN);
    c10::cuda::CUDAGuard const guard(lengths.device());
    auto const rows = lengths.numel() * nextN;
    TORCH_CHECK(bypass >= iss::kTopK && bypass <= iss::kMaxLocalBypass && (bypass % iss::kAlignment) == 0,
        "TP4 ISS bypass must be a multiple of 128 in [2048, 131072]");
    TORCH_CHECK(logits.device() == lengths.device() && logits.scalar_type() == at::kFloat && logits.dim() == 2
            && logits.size(0) == rows && logits.stride(1) == 1 && logits.stride(0) >= logits.size(1)
            && logits.size(1) > 0 && logits.size(1) <= iss::kMaxLength && (logits.stride(0) % 4) == 0
            && (reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16) == 0,
        "Expected 16B-aligned row-major FP32 TP4 ISS scores");
    TORCH_CHECK(out.device() == lengths.device() && out.scalar_type() == at::kInt && out.is_contiguous()
            && out.dim() == 2 && out.size(0) == rows && out.size(1) == iss::kTopK
            && (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0,
        "Expected 16B-aligned contiguous int32 [batch * next_n, 2048] output");
    TORCH_CHECK(buffer.device() == lengths.device() && validBuffer(buffer, rank) && state.device() == lengths.device()
            && state.scalar_type() == at::kInt && state.numel() == iss::kStateWords && state.is_contiguous()
            && (reinterpret_cast<uintptr_t>(state.data_ptr()) % 8) == 0 && localBnd.device() == lengths.device()
            && localBnd.scalar_type() == at::kInt && localBnd.numel() == iss::kLocalBndWords && localBnd.is_contiguous()
            && (reinterpret_cast<uintptr_t>(localBnd.data_ptr()) % 16) == 0,
        "Invalid TP4 ISS workspace");
    auto* const mem = tensorrt_llm::common::findMcastDevMemBuffer(buffer.data_ptr());
    iss::SelectParams const params{logits.data_ptr<float>(), logits.stride(0), static_cast<int>(logits.size(1)),
        lengths.data_ptr<int>(), out.data_ptr<int>(), static_cast<uint32_t*>(mem->getMulticastPtr()),
        reinterpret_cast<uint32_t*>(buffer.data_ptr()), state.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(localBnd.data_ptr()), static_cast<int>(rows), static_cast<int>(rank),
        static_cast<int>(nextN), static_cast<int>(bypass), 0ULL};
    iss::select(params, at::cuda::getCurrentCUDAStream());
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("ml4_tp4_iss_capacity(Tensor buffer, int rank) -> int");
    m.def(
        "ml4_tp4_iss_prepare(Tensor lengths, Tensor pages, Tensor(a!) contexts, Tensor(b!) table, "
        "int rank, int next_n, int page_size, int bypass=32768) -> ()");
    m.def(
        "ml4_tp4_iss_select(Tensor logits, Tensor lengths, Tensor(a!) out, Tensor(b!) buffer, Tensor(c!) state, "
        "Tensor(d!) local_bnd, int rank, int next_n, int bypass=32768) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("ml4_tp4_iss_capacity", &TRTLLM_MV2_NS::torch_ext::tp4IssCapacity);
    m.impl("ml4_tp4_iss_prepare", &TRTLLM_MV2_NS::torch_ext::tp4IssPrepare);
    m.impl("ml4_tp4_iss_select", &TRTLLM_MV2_NS::torch_ext::tp4IssSelect);
}
