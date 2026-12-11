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

// The decode launch of the MiniMax-M3 NVFP4 QKV + indexer producer (decodeProducer.h).
//
// The per-token producer runs one warp per (token, head slot). Here L lanes own one head slot (32 / L slots per
// warp). Lane j holds the per-token producer's lanes j, j + L, ... (4 values each), so its 32-lane butterfly is the
// same tree: the levels with mask >= L add the same two partial sums in registers, the rest are the same shuffles.
// The RoPE partner (lane ^ 8) is the same shuffle, the SF16 groups stay 4 adjacent lanes, and every element takes the
// same operations in the same order. Before the PDL wait only launch constants are read (the norm weight and the K/V
// quant scale); position ids and cache slots are per-step data, read after it.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/decodeProducer.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

namespace
{

constexpr int kHeadDim = 128;
constexpr int kRotaryDim = 64;
constexpr int kPageSize = 128;
// NVFP4 index-K page: 64 data bytes per token, then 8 scale bytes per token.
constexpr int64_t kIndexTokenStride = kHeadDim / 2;
constexpr int64_t kIndexScaleOffset = kPageSize * (kHeadDim / 2);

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

// Four BF16-rounded values per lane into E2M1 with one E4M3 scale per group of 4 adjacent lanes (the per-token
// producer's NVFP4 quantization).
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
    *reinterpret_cast<uint32_t*>(out + offset)
        = static_cast<uint32_t>(low.__x) | (static_cast<uint32_t>(high.__x) << 16);
}

__device__ __forceinline__ void unpack4(uint2 v, float (&e)[4])
{
    float2 const a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v.x));
    float2 const b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v.y));
    e[0] = a.x;
    e[1] = a.y;
    e[2] = b.x;
    e[3] = b.y;
}

// s + x * x + y * y: the squares of BF16 values are exact in FP32, so any contraction gives this sum.
__device__ __forceinline__ float addSquares(float s, float x, float y)
{
    return __fadd_rn(s, __fmaf_rn(x, x, __fmul_rn(y, y)));
}

// e * cos + paired * sin, contracted as the per-token producer is compiled.
__device__ __forceinline__ float rope(float e, float c, float paired, float s)
{
    return __fmaf_rn(paired, s, __fmul_rn(e, c));
}

template <int L>
__global__ void __launch_bounds__(256) decodeProducerKernel(DecodeProducerParams const p)
{
    static_assert(L == 16 || L == 32, "L must be 16 or 32");
    constexpr int R = 32 / L; // per-token producer lanes held per lane, and head slots per warp
    int const totalHeads = p.numHeadsQ + 2 * p.numHeadsKV + p.numHeadsIndex + 1;
    int const lane = threadIdx.x & 31;
    int const j = lane & (L - 1);
    int const group = lane / L;
    uint32_t const gmask = L == 32 ? 0xffffffffu : ((0xffffffffu >> (32 - L)) << (group * L));
    int const task = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * R + group;
    int const token = task / totalHeads;
    int const head = task - token * totalHeads;
    if (token >= p.numTokens)
    {
        return;
    }
    int const kBegin = p.numHeadsQ;
    int const vBegin = kBegin + p.numHeadsKV;
    int const iqBegin = vBegin + p.numHeadsKV;
    int const ikHead = iqBegin + p.numHeadsIndex;
    bool const isQ = head < kBegin;
    bool const isK = head >= kBegin && head < vBegin;
    bool const isV = head >= vBegin && head < iqBegin;
    bool const isIQ = head >= iqBegin && head < ikHead;
    bool const isIK = head == ikHead;
    bool const rotLane = !isV && (L < 32 || j < 16); // holds RoPE dims
    int const coefBase = 4 * (j & 7);

    // Before the PDL wait: launch constants only.
    uint2 weightRaw[R];
    if (!isV)
    {
        auto const* w = static_cast<__nv_bfloat16 const*>(
            isQ ? p.qWeight : (isK ? p.kWeight : (isIQ ? p.indexQWeight : p.indexKWeight)));
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            weightRaw[r] = *reinterpret_cast<uint2 const*>(w + 4 * (j + L * r));
        }
    }
    float const quantScale = (isK || isV) ? p.kvQuantScale[isV ? 2 : 1] : 1.0F;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    // After the wait: the step's packed rows, position and slot, then the RoPE row.
    auto const* src
        = static_cast<__nv_bfloat16 const*>(p.packed) + (static_cast<int64_t>(token) * totalHeads + head) * kHeadDim;
    uint2 packedRaw[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
    {
        packedRaw[r] = *reinterpret_cast<uint2 const*>(src + 4 * (j + L * r));
    }
    int const position = rotLane ? p.positionIds[token] : 0;
    int const slot = (isK || isV || isIK) ? p.outCacheLoc[token] : 0;
    float4 cosv = make_float4(0.F, 0.F, 0.F, 0.F);
    float4 sinv = cosv;
    if (rotLane)
    {
        float const* row = p.rotaryCosSin + static_cast<int64_t>(position) * kRotaryDim;
        cosv = *reinterpret_cast<float4 const*>(row + coefBase);
        sinv = *reinterpret_cast<float4 const*>(row + kRotaryDim / 2 + coefBase);
    }

    float e[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
    {
        unpack4(packedRaw[r], e[r]);
    }
    if (!isV)
    {
        float s[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            s[r] = 0.0F;
            s[r] = addSquares(s[r], e[r][0], e[r][1]);
            s[r] = addSquares(s[r], e[r][2], e[r][3]);
        }
        // Butterfly levels with mask >= L pair two sets this lane holds (r and r ^ (mask / L)).
#pragma unroll
        for (int m = 16; m >= L; m >>= 1)
        {
            float t[R];
#pragma unroll
            for (int r = 0; r < R; ++r)
            {
                t[r] = __fadd_rn(s[r], s[r ^ (m / L)]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
            {
                s[r] = t[r];
            }
        }
        float v = s[0];
#pragma unroll
        for (int m = L / 2; m >= 1; m >>= 1)
        {
            v = __fadd_rn(v, __shfl_xor_sync(gmask, v, m, 32));
        }
        float const rmsReciprocal = rsqrtf(v / static_cast<float>(kHeadDim) + p.eps);
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            float w4[4];
            unpack4(weightRaw[r], w4);
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                e[r][i] = __fmul_rn(e[r][i], __fmul_rn(rmsReciprocal, __fadd_rn(1.0F, w4[i])));
            }
        }
        float const cosArr[4] = {cosv.x, cosv.y, cosv.z, cosv.w};
        float const sinArr[4] = {sinv.x, sinv.y, sinv.z, sinv.w};
        // Set 0 holds lane j; its partner j ^ 8 is in this group. With L = 16 set 1 never rotates.
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            float paired = __shfl_xor_sync(gmask, e[0][i], 8, 32);
            if (L == 16 || j < 16)
            {
                if (j < 8)
                {
                    paired = -paired;
                }
                e[0][i] = rope(e[0][i], cosArr[i], paired, sinArr[i]);
            }
        }
    }

    if (isQ)
    {
        auto* out = static_cast<__nv_fp8_e4m3*>(p.qOut);
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            storeFp8x4(out, (static_cast<int64_t>(token) * p.numHeadsQ + head) * kHeadDim + 4 * (j + L * r), e[r]);
        }
        return;
    }
    if (isIQ)
    {
        auto* out = static_cast<__nv_fp8_e4m3*>(p.indexQOut);
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            storeFp8x4(out,
                (static_cast<int64_t>(token) * p.numHeadsIndex + (head - iqBegin)) * kHeadDim + 4 * (j + L * r), e[r]);
        }
        return;
    }
    if (slot < 0)
    {
        return;
    }
    int const page = slot / kPageSize;
    if (page >= p.numPages)
    {
        return;
    }
    int const withinPage = slot & (kPageSize - 1);
    if (isIK)
    {
        int64_t const pageOffset = static_cast<int64_t>(page) * p.indexPageStride;
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            int const a = j + L * r;
            uint8_t* scaleOut = (j & 3) == 0
                ? p.indexK + pageOffset + kIndexScaleOffset + static_cast<int64_t>(withinPage) * 8 + a / 4
                : nullptr;
            uint16_t const packedFp4 = quantFp4x4(e[r], 1.0F, scaleOut);
            *reinterpret_cast<uint16_t*>(
                p.indexK + pageOffset + static_cast<int64_t>(withinPage) * kIndexTokenStride + a * 2)
                = packedFp4;
        }
        return;
    }
    int const headKV = isK ? head - kBegin : head - vBegin;
    int const plane = isV ? 1 : 0;
#pragma unroll
    for (int r = 0; r < R; ++r)
    {
        int const a = j + L * r;
        int const scaleColumn = a / 4;
        // V scales in 4x4 token-quad order, K scales token-major.
        int64_t const scaleWithinPage = isV
            ? static_cast<int64_t>(withinPage / 4) * 32 + static_cast<int64_t>(scaleColumn) * 4 + withinPage % 4
            : static_cast<int64_t>(withinPage) * 8 + scaleColumn;
        int64_t const scaleOffset = static_cast<int64_t>(page) * p.scalePageStride
            + static_cast<int64_t>(plane) * p.scalePlaneStride + static_cast<int64_t>(headKV) * p.scaleHeadStride
            + scaleWithinPage;
        uint8_t* scaleOut = (j & 3) == 0 ? p.kvScale + scaleOffset : nullptr;
        uint16_t const packedFp4 = quantFp4x4(e[r], quantScale, scaleOut);
        int64_t const dataOffset = static_cast<int64_t>(page) * p.dataPageStride
            + static_cast<int64_t>(plane) * p.dataPlaneStride + static_cast<int64_t>(headKV) * p.dataHeadStride
            + static_cast<int64_t>(withinPage) * p.dataTokenStride + a * 2;
        *reinterpret_cast<uint16_t*>(p.kvData + dataOffset) = packedFp4;
    }
}

template <int L>
cudaError_t launchVariant(DecodeProducerParams const& p, int block, bool pdl, cudaStream_t stream)
{
    int const slotsPerCta = (block / 32) * (32 / L);
    int64_t const totalHeads = p.numHeadsQ + 2 * p.numHeadsKV + p.numHeadsIndex + 1;
    int64_t const tasks = static_cast<int64_t>(p.numTokens) * totalHeads;
    cudaLaunchConfig_t config{};
    config.gridDim = static_cast<unsigned>((tasks + slotsPerCta - 1) / slotsPerCta);
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    config.numAttrs = 1;
    config.attrs = attrs;
    return cudaLaunchKernelEx(&config, decodeProducerKernel<L>, p);
}

} // namespace

cudaError_t launchDecodeProducer(
    DecodeProducerParams const& params, int lanes, int block, bool pdl, cudaStream_t stream)
{
    if (params.numTokens <= 0)
    {
        return cudaSuccess;
    }
    if (block != 64 && block != 128 && block != 256)
    {
        return cudaErrorInvalidValue;
    }
    if (lanes == kDecodeProducerLanesWide)
    {
        return launchVariant<kDecodeProducerLanesWide>(params, block, pdl, stream);
    }
    if (lanes == kDecodeProducerLanesNarrow)
    {
        return launchVariant<kDecodeProducerLanesNarrow>(params, block, pdl, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t warmDecodeProducer()
{
    cudaFuncAttributes attr;
    cudaError_t err = cudaFuncGetAttributes(&attr, decodeProducerKernel<kDecodeProducerLanesWide>);
    if (err != cudaSuccess)
    {
        return err;
    }
    return cudaFuncGetAttributes(&attr, decodeProducerKernel<kDecodeProducerLanesNarrow>);
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
