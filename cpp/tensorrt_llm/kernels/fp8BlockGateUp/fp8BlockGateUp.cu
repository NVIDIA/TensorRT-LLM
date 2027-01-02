/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "3rdparty/deepgemm/sm100_fp8_fp4_gemm_1d1d.cuh"
#include "fp8BlockGateUp.h"
#include "tensorrt_llm/common/cudaDriverWrapper.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <cuda.h>
#include <cuda_runtime.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels
{
namespace
{
void encodeMap(cute::TmaDescriptor& output, void const* pointer, CUtensorMapDataType type, uint64_t inner,
    uint64_t outer, uint64_t stride, uint32_t boxInner, uint32_t boxOuter, CUtensorMapSwizzle swizzle)
{
    uint64_t const dimensions[2] = {inner, outer};
    uint64_t const strides[1] = {stride};
    uint32_t const box[2] = {boxInner, boxOuter};
    uint32_t const elementStrides[2] = {1, 1};
    auto const driver = common::CUDADriverWrapper::getInstance();
    TLLM_CU_CHECK(driver->cuTensorMapEncodeTiled(&output, type, 2, const_cast<void*>(pointer), dimensions, strides, box,
        elementStrides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

template <int NumSms>
void launchFp8BlockGateUp(void const* input, void const* weight, uint32_t const* inputScale,
    uint32_t const* weightScale, void* output, uint32_t* outputScale, uint32_t rows, uint32_t scaleLeadingDimension,
    cudaStream_t stream)
{
    using namespace deep_gemm;
    using namespace fp8BlockGateUp;
    using Epilogue = epilogue::transform::EpilogueIdentity;
    // A 128x256 accumulator tile produces 128 SwiGLU channels per row.
    // Each two-CTA cluster advances by the persistent grid size.
    static_assert(NumSms % kClusterSize == 0);
    constexpr uint32_t kN = kWeightRows;
    constexpr uint32_t kK = kHiddenSize;
    auto const kernel = sm103_fp8_block_gate_up_swiglu_impl<cute::UMMA::Major::K, cute::UMMA::Major::K, kScaleBlock,
        kScaleBlock, kScaleBlock, 0, kN, kK, kTileRows, 2 * kScaleBlock, kScaleBlock, 1, 128, 128, 128, 5, 2, 128, 128,
        kClusterSize, false, NumSms, false, true, GemmType::Normal, false, cutlass::float_e4m3_t, cutlass::float_e4m3_t,
        cutlass::bfloat16_t, Epilogue>;
    constexpr uint32_t kSharedMemory = 223232;
    int device = 0;
    TLLM_CUDA_CHECK(cudaGetDevice(&device));
    static thread_local int sConfiguredDevice = -1;
    if (sConfiguredDevice != device)
    {
        TLLM_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedMemory));
        sConfiguredDevice = device;
    }
    cute::TmaDescriptor a{}, b{}, sfa{}, sfb{}, result{};
    encodeMap(
        a, input, CU_TENSOR_MAP_DATA_TYPE_UINT8, kK, rows, kK, kScaleBlock, kTileRows, CU_TENSOR_MAP_SWIZZLE_128B);
    encodeMap(
        b, weight, CU_TENSOR_MAP_DATA_TYPE_UINT8, kK, kN, kK, kScaleBlock, kScaleBlock, CU_TENSOR_MAP_SWIZZLE_128B);
    encodeMap(sfa, inputScale, CU_TENSOR_MAP_DATA_TYPE_UINT32, scaleLeadingDimension, kInputScaleCols,
        scaleLeadingDimension * sizeof(uint32_t), kTileRows, 1, CU_TENSOR_MAP_SWIZZLE_NONE);
    // Each CTA loads two disjoint 128-row scale tiles from the gate and up halves.
    encodeMap(sfb, weightScale, CU_TENSOR_MAP_DATA_TYPE_UINT32, kN, kInputScaleCols, kN * sizeof(uint32_t), kScaleBlock,
        1, CU_TENSOR_MAP_SWIZZLE_NONE);
    encodeMap(result, output, CU_TENSOR_MAP_DATA_TYPE_UINT8, kIntermediateSize, rows, kIntermediateSize, kScaleBlock,
        kTileRows, CU_TENSOR_MAP_SWIZZLE_128B);
    Epilogue epilogue{};
    epilogue.sfd = outputScale;
    epilogue.sfd_stride = scaleLeadingDimension;
    epilogue.shape_m = rows;
    epilogue.shape_n = kIntermediateSize;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim = {kClusterSize, 1, 1};
    cudaLaunchConfig_t config{};
    config.gridDim = {NumSms, 1, 1};
    config.blockDim = {256, 1, 1};
    config.dynamicSmemBytes = kSharedMemory;
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    uint32_t const paddedRows = (rows + kRowsPerCluster - 1) / kRowsPerCluster * kRowsPerCluster;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, static_cast<int*>(nullptr), paddedRows, kN, kK, rows,
        static_cast<uint8_t*>(output), outputScale, scaleLeadingDimension, epilogue, a, b, sfa, sfb, result));
}
} // namespace

void invokeFp8BlockGateThenUp(void const* input, void const* weight, uint32_t const* inputScale,
    uint32_t const* weightScale, void* output, uint32_t* outputScale, uint32_t rows, uint32_t scaleLeadingDimension,
    int numSms, cudaStream_t stream)
{
    switch (numSms)
    {
    case kB300SmCount:
        return launchFp8BlockGateUp<kB300SmCount>(
            input, weight, inputScale, weightScale, output, outputScale, rows, scaleLeadingDimension, stream);
    case kGB300SmCount:
        return launchFp8BlockGateUp<kGB300SmCount>(
            input, weight, inputScale, weightScale, output, outputScale, rows, scaleLeadingDimension, stream);
    default: TLLM_THROW("Unsupported SM count for FP8 block Gate/Up: %d", numSms);
    }
}
} // namespace kernels

TRTLLM_NAMESPACE_END
