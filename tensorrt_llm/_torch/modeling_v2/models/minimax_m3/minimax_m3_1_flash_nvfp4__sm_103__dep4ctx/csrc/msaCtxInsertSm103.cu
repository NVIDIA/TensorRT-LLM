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

// MV2-EXCEPTION(kernel): ctxInsertPerHeadKernel is a copy of minimaxM3Nvfp4QKVIndexerNormRopeKVInsertKernel
// (cpp/tensorrt_llm/kernels/fusedQKNormRopeKernel.cu) with an NVFP4 index-K page store; the shared kernel writes an
// E4M3 index-K cache only.
//
// Both kernels share math and rounding order, so they write identical outputs and cache bytes.
#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/csrc/msaCtxInsertSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <type_traits>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{
namespace
{

constexpr int kHD = kCtxInsertHeadDim;
constexpr int kEPT = 4;
constexpr int kRot = kCtxInsertRotaryDim;
constexpr int kPage = kCtxInsertPageSize;
// Heads whose packed rows are in flight at once.
constexpr int kUnroll = 4;

__device__ __forceinline__ float rcpFtz(float a)
{
    float b;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
    return b;
}

__device__ __forceinline__ uint32_t groupMask4()
{
    uint32_t laneId = 0;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneId));
    return 0xFu << (laneId & ~3u);
}

__device__ __forceinline__ uint32_t toE2m1(float (&a)[8])
{
    uint32_t val;
    asm volatile(
        "{\n.reg .b8 byte0;\n.reg .b8 byte1;\n.reg .b8 byte2;\n.reg .b8 byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\ncvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\ncvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n}"
        : "=r"(val)
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]), "f"(a[4]), "f"(a[5]), "f"(a[6]), "f"(a[7]));
    return val;
}

// Four elements of a 16-element NVFP4 group (a quad of lanes holds the group): bf16-rounded, E4M3 scale from the
// group's max, E2M1 codes. The quad's first lane writes the scale byte.
__device__ __forceinline__ uint16_t quantFp4x4(float const (&elements)[4], float secondLevelScale, uint8_t* scaleOut)
{
    __nv_bfloat16 rounded[4];
    float localMax = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        rounded[i] = __float2bfloat16_rn(elements[i]);
        localMax = fmaxf(localMax, fabsf(__bfloat162float(rounded[i])));
    }
    uint32_t const mask = groupMask4();
    localMax = fmaxf(localMax, __shfl_xor_sync(mask, localMax, 1));
    localMax = fmaxf(localMax, __shfl_xor_sync(mask, localMax, 2));
    float const scaleValue = secondLevelScale * (localMax * rcpFtz(6.0F));
    __nv_fp8_e4m3 const encodedScale(scaleValue);
    if (scaleOut != nullptr)
    {
        *scaleOut = encodedScale.__x;
    }
    float const narrowedScale = static_cast<float>(encodedScale);
    float const outputScale = localMax != 0.0F ? rcpFtz(narrowedScale * rcpFtz(secondLevelScale)) : 0.0F;
    float quantValues[8] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        quantValues[i] = __bfloat162float(rounded[i]) * outputScale;
    }
    return static_cast<uint16_t>(toE2m1(quantValues));
}

__device__ __forceinline__ void storeFp8x4(__nv_fp8_e4m3* out, int64_t offset, float const (&e)[4])
{
    __nv_fp8x2_e4m3 const low(make_float2(e[0], e[1]));
    __nv_fp8x2_e4m3 const high(make_float2(e[2], e[3]));
    uint32_t const packed = static_cast<uint32_t>(low.__x) | (static_cast<uint32_t>(high.__x) << 16);
    *reinterpret_cast<uint32_t*>(out + offset) = packed;
}

template <int Kind>
using KindTag = std::integral_constant<int, Kind>;

// Head kinds: 0 Q, 1 K, 2 V, 3 index-Q, 4 index-K.
__global__ void __launch_bounds__(32 * kCtxInsertTokensPerCta) ctxInsertKernel(CtxInsertParams p)
{
    int const laneId = threadIdx.x % 32;
    int const tokenIdx = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (tokenIdx >= p.numTokens)
    {
        return;
    }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    auto const* packedInput = static_cast<__nv_bfloat16 const*>(p.packedInput);
    auto* qOutput = static_cast<__nv_fp8_e4m3*>(p.qOutput);
    auto* indexQOutput = static_cast<__nv_fp8_e4m3*>(p.indexQOutput);
    auto const* qWeight = static_cast<__nv_bfloat16 const*>(p.qWeight);
    auto const* kWeight = static_cast<__nv_bfloat16 const*>(p.kWeight);
    auto const* indexQWeight = static_cast<__nv_bfloat16 const*>(p.indexQWeight);
    auto const* indexKWeight = static_cast<__nv_bfloat16 const*>(p.indexKWeight);
    int const numHeadsQ = p.numHeadsQ;
    int const numHeadsKV = p.numHeadsKV;
    int const numHeadsIndex = p.numHeadsIndex;
    int const totalHeads = numHeadsQ + 2 * numHeadsKV + numHeadsIndex + 1;
    int const kBegin = numHeadsQ;
    int const vBegin = kBegin + numHeadsKV;
    int const indexQBegin = vBegin + numHeadsKV;
    int const indexKHead = indexQBegin + numHeadsIndex;
    // Index-K page: 128 tokens x 64 bytes of E2M1, then 128 tokens x 8 bytes of E4M3 scales.
    int64_t const indexTokenStride = kHD / 2;
    int64_t const indexScaleOffset = static_cast<int64_t>(kPage) * (kHD / 2);

    // 1 + weight of the four Gemma norms: [q, k, index-q, index-k][element].
    float onePlusW[4][kEPT];
#pragma unroll
    for (int i = 0; i < kEPT; ++i)
    {
        int const dim = laneId * kEPT + i;
        onePlusW[0][i] = 1.0F + __bfloat162float(qWeight[dim]);
        onePlusW[1][i] = 1.0F + __bfloat162float(kWeight[dim]);
        onePlusW[2][i] = 1.0F + __bfloat162float(indexQWeight[dim]);
        onePlusW[3][i] = 1.0F + __bfloat162float(indexKWeight[dim]);
    }
    int const positionId = p.positionIds[tokenIdx];
    int const slot = p.outCacheLoc[tokenIdx];
    int64_t const ropeRow = static_cast<int64_t>(positionId) * kRot;
    float cs[kEPT];
    float sn[kEPT];
#pragma unroll
    for (int i = 0; i < kEPT; ++i)
    {
        int const dim = laneId * kEPT + i;
        cs[i] = 0.F;
        sn[i] = 0.F;
        if (dim < kRot)
        {
            int const coefficient = dim < kRot / 2 ? dim : dim - kRot / 2;
            cs[i] = p.rotaryCosSin[ropeRow + coefficient];
            sn[i] = p.rotaryCosSin[ropeRow + kRot / 2 + coefficient];
        }
    }
    int const page = slot / kPage;
    int const withinPage = slot & (kPage - 1);
    bool const slotOk = slot >= 0 && page < p.numPages;
    float const kScale = p.kvQuantScale[1];
    float const vScale = p.kvQuantScale[2];
    uint2 const* in
        = reinterpret_cast<uint2 const*>(packedInput + static_cast<int64_t>(tokenIdx) * totalHeads * kHD) + laneId;

    auto doHead = [&](auto kindTag, int localHead, uint2 pk)
    {
        constexpr int kKind = decltype(kindTag)::value;
        float elements[kEPT];
        float sumSquares = 0.0F;
#pragma unroll
        for (int pair = 0; pair < 2; ++pair)
        {
            uint32_t const word = pair == 0 ? pk.x : pk.y;
            float2 const values = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&word));
            elements[2 * pair] = values.x;
            elements[2 * pair + 1] = values.y;
            if constexpr (kKind != 2)
            {
                // The same expression (and so the same contraction) as the per-(token, head) kernel.
                sumSquares += values.x * values.x + values.y * values.y;
            }
        }
        if constexpr (kKind != 2)
        {
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
            {
                sumSquares = sumSquares + __shfl_xor_sync(0xffffffffu, sumSquares, mask, 32);
            }
            float const rmsReciprocal = rsqrtf(sumSquares / static_cast<float>(kHD) + p.eps);
            constexpr int kWeight = kKind == 0 ? 0 : (kKind == 1 ? 1 : (kKind == 3 ? 2 : 3));
#pragma unroll
            for (int i = 0; i < kEPT; ++i)
            {
                elements[i] *= rmsReciprocal * onePlusW[kWeight][i];
            }
#pragma unroll
            for (int i = 0; i < kEPT; ++i)
            {
                int const dim = laneId * kEPT + i;
                float paired = __shfl_xor_sync(0xffffffffu, elements[i], (kRot / 2) / kEPT);
                if (dim < kRot)
                {
                    if (dim < kRot / 2)
                    {
                        paired = -paired;
                    }
                    elements[i] = fmaf(paired, sn[i], elements[i] * cs[i]);
                }
            }
        }
        if constexpr (kKind == 0)
        {
            storeFp8x4(
                qOutput, (static_cast<int64_t>(tokenIdx) * numHeadsQ + localHead) * kHD + laneId * kEPT, elements);
            return;
        }
        if constexpr (kKind == 3)
        {
            storeFp8x4(indexQOutput,
                (static_cast<int64_t>(tokenIdx) * numHeadsIndex + (localHead - indexQBegin)) * kHD + laneId * kEPT,
                elements);
            return;
        }
        if (!slotOk)
        {
            return;
        }
        if constexpr (kKind == 4)
        {
            int64_t const pageOffset = static_cast<int64_t>(page) * p.indexPageStride;
            uint8_t* scaleOut = laneId % 4 == 0
                ? p.indexKCache + pageOffset + indexScaleOffset + static_cast<int64_t>(withinPage) * 8 + laneId / 4
                : nullptr;
            uint16_t const packedFp4 = quantFp4x4(elements, 1.0F, scaleOut);
            *reinterpret_cast<uint16_t*>(
                p.indexKCache + pageOffset + static_cast<int64_t>(withinPage) * indexTokenStride + laneId * 2)
                = packedFp4;
        }
        else
        {
            int const head = kKind == 1 ? localHead - kBegin : localHead - vBegin;
            constexpr int kPlane = kKind == 2 ? 1 : 0;
            int const scaleColumn = laneId / 4;
            // V scales are stored in 4-token interleaved quads; K scales token-major.
            int64_t const scaleWithinPage = kKind == 2
                ? static_cast<int64_t>(withinPage / 4) * 32 + static_cast<int64_t>(scaleColumn) * 4 + withinPage % 4
                : static_cast<int64_t>(withinPage) * 8 + scaleColumn;
            int64_t const scaleOffset = static_cast<int64_t>(page) * p.scalePageStride
                + static_cast<int64_t>(kPlane) * p.scalePlaneStride + static_cast<int64_t>(head) * p.scaleHeadStride
                + scaleWithinPage;
            uint8_t* scaleOut = laneId % 4 == 0 ? p.kvScaleCache + scaleOffset : nullptr;
            uint16_t const packedFp4 = quantFp4x4(elements, kKind == 2 ? vScale : kScale, scaleOut);
            int64_t const dataOffset = static_cast<int64_t>(page) * p.dataPageStride
                + static_cast<int64_t>(kPlane) * p.dataPlaneStride + static_cast<int64_t>(head) * p.dataHeadStride
                + static_cast<int64_t>(withinPage) * p.dataTokenStride + laneId * 2;
            *reinterpret_cast<uint16_t*>(p.kvDataCache + dataOffset) = packedFp4;
        }
    };

    auto runHeads = [&](auto kindTag, int begin, int count)
    {
        for (int h0 = 0; h0 < count; h0 += kUnroll)
        {
            uint2 pk[kUnroll];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u)
            {
                if (h0 + u < count)
                {
                    pk[u] = __ldg(in + static_cast<int64_t>(begin + h0 + u) * (kHD / 4));
                }
            }
#pragma unroll
            for (int u = 0; u < kUnroll; ++u)
            {
                if (h0 + u < count)
                {
                    doHead(kindTag, begin + h0 + u, pk[u]);
                }
            }
        }
    };
    runHeads(KindTag<0>{}, 0, numHeadsQ);
    runHeads(KindTag<1>{}, kBegin, numHeadsKV);
    runHeads(KindTag<2>{}, vBegin, numHeadsKV);
    runHeads(KindTag<3>{}, indexQBegin, numHeadsIndex);
    runHeads(KindTag<4>{}, indexKHead, 1);
}

__global__ void __launch_bounds__(kCtxInsertPerHeadThreads) ctxInsertPerHeadKernel(CtxInsertParams p)
{
    int const warpsPerBlock = blockDim.x / 32;
    int const warpId = threadIdx.x / 32;
    int const laneId = threadIdx.x % 32;
    int const globalWarp = blockIdx.x * warpsPerBlock + warpId;
    int const totalHeads = p.numHeadsQ + 2 * p.numHeadsKV + p.numHeadsIndex + 1;
    int const tokenIdx = globalWarp / totalHeads;
    int const localHead = globalWarp % totalHeads;
    if (tokenIdx >= p.numTokens)
    {
        return;
    }

    int const kBegin = p.numHeadsQ;
    int const vBegin = kBegin + p.numHeadsKV;
    int const indexQBegin = vBegin + p.numHeadsKV;
    int const indexKHead = indexQBegin + p.numHeadsIndex;
    bool const isQ = localHead < kBegin;
    bool const isK = localHead >= kBegin && localHead < vBegin;
    bool const isV = localHead >= vBegin && localHead < indexQBegin;
    bool const isIndexQ = localHead >= indexQBegin && localHead < indexKHead;
    bool const isIndexK = localHead == indexKHead;

    auto const* packedInput = static_cast<__nv_bfloat16 const*>(p.packedInput);
    int64_t const inputOffset = (static_cast<int64_t>(tokenIdx) * totalHeads + localHead) * kHD + laneId * kEPT;
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    uint2 const packed = *reinterpret_cast<uint2 const*>(packedInput + inputOffset);

    float elements[kEPT];
    float sumSquares = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 2; ++pair)
    {
        uint32_t const word = pair == 0 ? packed.x : packed.y;
        float2 const values = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&word));
        elements[2 * pair] = values.x;
        elements[2 * pair + 1] = values.y;
        if (!isV)
        {
            sumSquares += values.x * values.x + values.y * values.y;
        }
    }

    if (!isV)
    {
        auto const* normWeight = static_cast<__nv_bfloat16 const*>(
            isQ ? p.qWeight : (isK ? p.kWeight : (isIndexQ ? p.indexQWeight : p.indexKWeight)));
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
        {
            sumSquares = sumSquares + __shfl_xor_sync(0xffffffffu, sumSquares, mask, 32);
        }
        float const rmsReciprocal = rsqrtf(sumSquares / static_cast<float>(kHD) + p.eps);
#pragma unroll
        for (int i = 0; i < kEPT; ++i)
        {
            int const dim = laneId * kEPT + i;
            elements[i] *= rmsReciprocal * (1.0F + __bfloat162float(normWeight[dim]));
        }

        __syncwarp();
        constexpr int kPairOffset = (kRot / 2) / kEPT;
        int positionId = laneId == 0 ? p.positionIds[tokenIdx] : 0;
        positionId = __shfl_sync(0xffffffffu, positionId, 0);
        int64_t const ropeRow = static_cast<int64_t>(positionId) * kRot;
#pragma unroll
        for (int i = 0; i < kEPT; ++i)
        {
            int const dim = laneId * kEPT + i;
            float paired = __shfl_xor_sync(0xffffffffu, elements[i], kPairOffset);
            if (dim < kRot)
            {
                bool const firstHalf = dim < kRot / 2;
                if (firstHalf)
                {
                    paired = -paired;
                }
                int const coefficient = firstHalf ? dim : dim - kRot / 2;
                float const cosine = p.rotaryCosSin[ropeRow + coefficient];
                float const sine = p.rotaryCosSin[ropeRow + kRot / 2 + coefficient];
                elements[i] = elements[i] * cosine + paired * sine;
            }
        }
        __syncwarp();
    }

    if (isQ)
    {
        storeFp8x4(static_cast<__nv_fp8_e4m3*>(p.qOutput),
            (static_cast<int64_t>(tokenIdx) * p.numHeadsQ + localHead) * kHD + laneId * kEPT, elements);
        return;
    }
    if (isIndexQ)
    {
        storeFp8x4(static_cast<__nv_fp8_e4m3*>(p.indexQOutput),
            (static_cast<int64_t>(tokenIdx) * p.numHeadsIndex + (localHead - indexQBegin)) * kHD + laneId * kEPT,
            elements);
        return;
    }

    int slot = laneId == 0 ? p.outCacheLoc[tokenIdx] : 0;
    slot = __shfl_sync(0xffffffffu, slot, 0);
    if (slot < 0)
    {
        return;
    }
    int const page = slot / kPage;
    if (page >= p.numPages)
    {
        return;
    }
    int const withinPage = slot & (kPage - 1);
    if (isIndexK)
    {
        int64_t const indexTokenStride = kHD / 2;
        int64_t const indexScaleOffset = static_cast<int64_t>(kPage) * (kHD / 2);
        int64_t const pageOffset = static_cast<int64_t>(page) * p.indexPageStride;
        uint8_t* scaleOut = laneId % 4 == 0
            ? p.indexKCache + pageOffset + indexScaleOffset + static_cast<int64_t>(withinPage) * 8 + laneId / 4
            : nullptr;
        uint16_t const packedFp4 = quantFp4x4(elements, 1.0F, scaleOut);
        *reinterpret_cast<uint16_t*>(
            p.indexKCache + pageOffset + static_cast<int64_t>(withinPage) * indexTokenStride + laneId * 2)
            = packedFp4;
        return;
    }

    int const head = isK ? localHead - kBegin : localHead - vBegin;
    int const plane = isV ? 1 : 0;
    int const scaleColumn = laneId / 4;
    int64_t const scaleWithinPage = isV
        ? static_cast<int64_t>(withinPage / 4) * 32 + static_cast<int64_t>(scaleColumn) * 4 + withinPage % 4
        : static_cast<int64_t>(withinPage) * 8 + scaleColumn;
    int64_t const scaleOffset = static_cast<int64_t>(page) * p.scalePageStride
        + static_cast<int64_t>(plane) * p.scalePlaneStride + static_cast<int64_t>(head) * p.scaleHeadStride
        + scaleWithinPage;
    uint8_t* scaleOut = laneId % 4 == 0 ? p.kvScaleCache + scaleOffset : nullptr;
    uint16_t const packedFp4 = quantFp4x4(elements, p.kvQuantScale[isV ? 2 : 1], scaleOut);
    int64_t const dataOffset = static_cast<int64_t>(page) * p.dataPageStride
        + static_cast<int64_t>(plane) * p.dataPlaneStride + static_cast<int64_t>(head) * p.dataHeadStride
        + static_cast<int64_t>(withinPage) * p.dataTokenStride + laneId * 2;
    *reinterpret_cast<uint16_t*>(p.kvDataCache + dataOffset) = packedFp4;
}

} // namespace

cudaError_t invokeCtxInsert(CtxInsertParams const& params, bool pdl, cudaStream_t stream)
{
    if (params.numTokens <= 0)
    {
        return cudaSuccess;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = dim3((params.numTokens + kCtxInsertTokensPerCta - 1) / kCtxInsertTokensPerCta);
    config.blockDim = dim3(32 * kCtxInsertTokensPerCta);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    config.numAttrs = 1;
    config.attrs = attrs;
    return cudaLaunchKernelEx(&config, ctxInsertKernel, params);
}

cudaError_t invokeCtxInsertPerHead(CtxInsertParams const& params, bool pdl, cudaStream_t stream)
{
    if (params.numTokens <= 0)
    {
        return cudaSuccess;
    }
    int64_t const totalWarps = static_cast<int64_t>(params.numTokens)
        * (params.numHeadsQ + 2 * params.numHeadsKV + params.numHeadsIndex + 1);
    constexpr int kWarpsPerCta = kCtxInsertPerHeadThreads / 32;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned>((totalWarps + kWarpsPerCta - 1) / kWarpsPerCta));
    config.blockDim = dim3(kCtxInsertPerHeadThreads);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    config.numAttrs = 1;
    config.attrs = attrs;
    return cudaLaunchKernelEx(&config, ctxInsertPerHeadKernel, params);
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
