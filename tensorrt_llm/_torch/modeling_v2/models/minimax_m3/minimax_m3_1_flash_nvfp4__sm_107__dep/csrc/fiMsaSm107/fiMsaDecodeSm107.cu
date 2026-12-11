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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/csrc/fiMsaSm107/fiMsaDecodeSm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cuda.h>

#include <cmath>

#define FI_MSA_DECODE_SIG                                                                                              \
    uint8_t const *, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap,                         \
        const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap, __nv_bfloat16 *, float *, int *,     \
        int *, int *, int, int, int, int, float, float, int, uint8_t *, uint8_t *, int, float const *, float const *,  \
        int, int

// fiMsaDecodeS{1,2}Bf16pSm107.cu
extern "C" __global__ void m31_fi_msa_bf16p_nvfp4_decode_s1(FI_MSA_DECODE_SIG);
extern "C" __global__ void m31_fi_msa_bf16p_nvfp4_decode_s2(FI_MSA_DECODE_SIG);

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{
namespace
{
//! The programs' dynamic shared memory (FlashInfer's 227328 B layout), threads per CTA and their 1-CTA-per-SM
//! persistent capacity.
constexpr int kSmemBytes = 227328;
constexpr int kThreads = 512;
constexpr int kTopk = 16;

using EncodeTiledFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, cuuint64_t const*,
    cuuint64_t const*, cuuint32_t const*, cuuint32_t const*, CUtensorMapInterleave, CUtensorMapSwizzle,
    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeTiledFn encodeTiled()
{
    static EncodeTiledFn const fn = []() -> EncodeTiledFn
    {
        void* f = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &q) != cudaSuccess
            || q != cudaDriverEntryPointSuccess)
        {
            cudaGetLastError();
            return nullptr;
        }
        return reinterpret_cast<EncodeTiledFn>(f);
    }();
    return fn;
}

//! A [pages, heads, 128, 64] packed E2M1 view as the programs' 4-D map: box 64 x 128 x 1 x 1, 64-byte swizzle.
bool mapKv(CUtensorMap* tm, void const* base, int64_t pages, int heads, int64_t tokenStride, int64_t headStride,
    int64_t pageStride)
{
    cuuint64_t const dims[4] = {64, 128, static_cast<cuuint64_t>(heads), static_cast<cuuint64_t>(pages)};
    cuuint64_t const strides[3] = {
        static_cast<cuuint64_t>(tokenStride), static_cast<cuuint64_t>(headStride), static_cast<cuuint64_t>(pageStride)};
    cuuint32_t const box[4] = {64, 128, 1, 1};
    cuuint32_t const elem[4] = {1, 1, 1, 1};
    return encodeTiled()(tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, const_cast<void*>(base), dims, strides, box, elem,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
        == CUDA_SUCCESS;
}

//! A [pages, heads, 128, 8] block-scale view: each head's 1024 bytes as 4 rows of 256, box 256 x 4 x 1 x 1.
bool mapScale(CUtensorMap* tm, void const* base, int64_t pages, int heads, int64_t headStride, int64_t pageStride)
{
    cuuint64_t const dims[4] = {256, 4, static_cast<cuuint64_t>(heads), static_cast<cuuint64_t>(pages)};
    cuuint64_t const strides[3] = {256, static_cast<cuuint64_t>(headStride), static_cast<cuuint64_t>(pageStride)};
    cuuint32_t const box[4] = {256, 4, 1, 1};
    cuuint32_t const elem[4] = {1, 1, 1, 1};
    return encodeTiled()(tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, const_cast<void*>(base), dims, strides, box, elem,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
        == CUDA_SUCCESS;
}

using FiMsaKernel = decltype(&m31_fi_msa_bf16p_nvfp4_decode_s1);

//! The program for `splits`.
FiMsaKernel program(int splits)
{
    return splits == 1 ? &m31_fi_msa_bf16p_nvfp4_decode_s1 : &m31_fi_msa_bf16p_nvfp4_decode_s2;
}

cudaError_t configure()
{
    static cudaError_t err = []()
    {
        cudaError_t e = cudaSuccess;
        for (int splits : {1, 2})
        {
            if (e == cudaSuccess)
            {
                e = cudaFuncSetAttribute(reinterpret_cast<void const*>(program(splits)),
                    cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
            }
        }
        return e;
    }();
    return err;
}
} // namespace

int fiMsaDecodeSplits(int totalQ, int numKvHeads, int maxPages, int smCount)
{
    long long const items = static_cast<long long>(totalQ) * numKvHeads;
    if (items <= 0 || items > smCount)
    {
        return 0;
    }
    int const maxPairs = ((maxPages < kTopk ? maxPages : kTopk) + 1) / 2;
    return (maxPairs >= 4 && items * 2 <= smCount) ? 2 : 1;
}

cudaError_t launchFiMsaDecode(FiMsaDecodeParams const& p, int splits, int smCount, cudaStream_t stream)
{
    if (encodeTiled() == nullptr)
    {
        return cudaErrorNotSupported;
    }
    long long const items = static_cast<long long>(p.totalQ) * p.numKvHeads;
    if ((splits != 1 && splits != 2) || items <= 0 || items * splits > smCount)
    {
        return cudaErrorInvalidValue;
    }
    cudaError_t err = configure();
    if (err != cudaSuccess)
    {
        return err;
    }
    CUtensorMap mk{};
    CUtensorMap mv{};
    CUtensorMap mks{};
    CUtensorMap mvs{};
    if (!mapKv(&mk, p.k, p.numPages, p.numKvHeads, p.kTokenStride, p.kHeadStride, p.kPageStride)
        || !mapKv(&mv, p.v, p.numPages, p.numKvHeads, p.vTokenStride, p.vHeadStride, p.vPageStride)
        || !mapScale(&mks, p.kScale, p.numPages, p.numKvHeads, p.kScaleHeadStride, p.kScalePageStride)
        || !mapScale(&mvs, p.vScale, p.numPages, p.numKvHeads, p.vScaleHeadStride, p.vScalePageStride))
    {
        return cudaErrorInvalidValue;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(items * splits));
    cfg.blockDim = dim3(kThreads);
    FiMsaKernel const kernel = program(splits);
    cfg.dynamicSmemBytes = kSmemBytes;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[3];
    unsigned numAttrs = 0;
    if (splits == 2)
    {
        attrs[numAttrs].id = cudaLaunchAttributeClusterDimension;
        attrs[numAttrs].val.clusterDim.x = 2;
        attrs[numAttrs].val.clusterDim.y = 1;
        attrs[numAttrs].val.clusterDim.z = 1;
        ++numAttrs;
        attrs[numAttrs].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
        attrs[numAttrs].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
        ++numAttrs;
    }
    if (p.pdlLaunch)
    {
        attrs[numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[numAttrs].val.programmaticStreamSerializationAllowed = 1;
        ++numAttrs;
    }
    if (numAttrs > 0)
    {
        cfg.attrs = attrs;
        cfg.numAttrs = numAttrs;
    }
    // With device global scales the program multiplies this base by the K global scale.
    float const scaleLog2Base = static_cast<float>(static_cast<double>(p.smScale) / std::log(2.0));
    return cudaLaunchKernelEx(&cfg, kernel, p.q, mk, mks, mv, mvs, p.out, static_cast<float*>(nullptr),
        const_cast<int*>(p.blockTable), const_cast<int*>(p.topk), const_cast<int*>(p.seqLens), p.totalQ, p.seqlenQ,
        p.numQHeads, p.numKvHeads, scaleLog2Base, 1.F, p.maxPages, p.q8, p.sf, p.numSfKTiles, p.kGlobalScale,
        p.vGlobalScale, p.pdlTrigger ? 1 : 0, p.pdlLaunch ? 1 : 0);
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
