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

#include "tensorrt_llm/common/cudaDriverWrapper.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/kernels/csa2Indexer/csa2Indexer.h"

#if defined(TRTLLM_CSA2_SPARSE_MQA) && !defined(PLACEHOLDER_KERNELS)
#include <deep_gemm/impls/sm100_sparse_mqa_logits.cuh>

#include <array>
#include <atomic>
#endif

TRTLLM_NAMESPACE_BEGIN

namespace kernels::csa2Indexer
{

#if defined(TRTLLM_CSA2_SPARSE_MQA) && !defined(PLACEHOLDER_KERNELS)
namespace
{

using Qk = cutlass::float_e2m1_t;
using namespace deep_gemm::layout::sparse_mqa_logits;

constexpr int kSparseBlock = 8;
constexpr int kSplitKv = 640;
constexpr int kNumQStages = 2;
constexpr int kNumKvStages = 5;
constexpr int kNumTmemStages = 5;
constexpr int kNumMathWarpGroups = 5;
using KvAccessor = deep_gemm::sparse_mqa_detail::PagedSparseKVAccessor<kIndexPageRows, kSparseBlock, Qk>;
constexpr int kThreads = get_num_threads(kNumMathWarpGroups);
constexpr int kSmemBytes
    = sizeof(SharedStorage<kBlockQ, kSparseBlock, kSplitKv, kNumQStages, kNumKvStages, kNumTmemStages, Qk>);

template <int kNumSms>
__global__ __launch_bounds__(kThreads, 1) void fp4PagedSparseMqaLogits(SparsePagedMqaParams const __grid_constant__ a,
    CUtensorMap const __grid_constant__ q, CUtensorMap const __grid_constant__ scales,
    CUtensorMap const __grid_constant__ weights)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1030
    deep_gemm::sm100_sparse_mqa_logits_core_impl<kSparseBlock, kNumQStages, kNumKvStages, kNumTmemStages,
        kNumMathWarpGroups, kNumSms, kBlockQ, false, Qk, KvAccessor, true>(a.logitsStride,
        reinterpret_cast<nv_bfloat16*>(a.logits), a.schedule, q, scales, weights, KvAccessor(a.pages, a.pageStride),
        a.tailCursor, a.blocks);
#else
    __trap();
#endif
}

CUtensorMap makeMap(void const* address, CUtensorMapDataType dtype, uint64_t cols, uint64_t rows, uint64_t stride,
    uint32_t boxRows, CUtensorMapSwizzle swizzle)
{
    CUtensorMap map{};
    uint64_t const dims[] = {cols, rows};
    uint32_t const box[] = {static_cast<uint32_t>(cols), boxRows};
    uint32_t const elementStrides[] = {1, 1};
    auto const driver = common::CUDADriverWrapper::getInstance();
    TLLM_CU_CHECK(driver->cuTensorMapEncodeTiled(&map, dtype, 2, const_cast<void*>(address), dims, &stride, box,
        elementStrides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return map;
}

template <int kNumSms>
void launchSparsePagedMqa(SparsePagedMqaParams const& params, cudaStream_t stream)
{
    static std::array<std::atomic<bool>, 64> configured{};
    int const device = common::getDevice();
    bool const cachedDevice = device >= 0 && device < static_cast<int>(configured.size());
    if (!cachedDevice || !configured[device].load(std::memory_order_acquire))
    {
        TLLM_CUDA_CHECK(cudaFuncSetAttribute(
            fp4PagedSparseMqaLogits<kNumSms>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
        if (cachedDevice)
        {
            configured[device].store(true, std::memory_order_release);
        }
    }
    auto const q = makeMap(params.q, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B, kHeadDim,
        static_cast<uint64_t>(params.rows) * kNumHeads, kHeadDim / 2, kBlockQ * kNumHeads, CU_TENSOR_MAP_SWIZZLE_64B);
    auto const scales = makeMap(params.scales, CU_TENSOR_MAP_DATA_TYPE_INT32, kNumHeads, params.rows,
        kNumHeads * sizeof(int32_t), kBlockQ, CU_TENSOR_MAP_SWIZZLE_NONE);
    auto const weights = makeMap(params.weights, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, kNumHeads, params.rows,
        params.weightStride * sizeof(uint16_t), kBlockQ, CU_TENSOR_MAP_SWIZZLE_NONE);
    common::launchWithPdl("fp4_paged_sparse_mqa_logits", params.enablePdl, fp4PagedSparseMqaLogits<kNumSms>,
        dim3(kNumSms), dim3(kThreads), kSmemBytes, stream, params, q, scales, weights);
}

} // namespace
#endif

bool sparsePagedMqaSupported()
{
#if defined(TRTLLM_CSA2_SPARSE_MQA) && !defined(PLACEHOLDER_KERNELS)
    return isSupported();
#else
    return false;
#endif
}

int64_t sparsePagedMqaScheduleBytes(int64_t rows, int64_t blocks, int64_t numSms)
{
#if defined(TRTLLM_CSA2_SPARSE_MQA) && !defined(PLACEHOLDER_KERNELS)
    constexpr int64_t kBlocksPerSplit = kSplitKv / kSparseBlock;
    auto const splits = rows * deep_gemm::math::ceil_div(blocks, kBlocksPerSplit);
    auto const entries = deep_gemm::math::align(splits, numSms);
    return sizeof(MetadataHeader) + splits * (sizeof(KVSplitHeader) + kBlocksPerSplit * sizeof(KVBlockInfo))
        + entries * sizeof(ScheduleEntry);
#else
    TLLM_THROW("Sparse paged MQA schedule sizing requires an sm_103a build with DeepGEMM");
#endif
}

void runSparsePagedMqa(SparsePagedMqaParams const& params, int32_t numSms, cudaStream_t stream)
{
#if defined(TRTLLM_CSA2_SPARSE_MQA) && !defined(PLACEHOLDER_KERNELS)
    if (numSms == 148)
    {
        launchSparsePagedMqa<148>(params, stream);
    }
    else
    {
        TLLM_CHECK_WITH_INFO(numSms == 152, "Unsupported SM count for sparse paged MQA: %d", numSms);
        launchSparsePagedMqa<152>(params, stream);
    }
#else
    TLLM_THROW("fp4_paged_sparse_mqa_logits requires an sm_103a build with DeepGEMM");
#endif
}

} // namespace kernels::csa2Indexer

TRTLLM_NAMESPACE_END
