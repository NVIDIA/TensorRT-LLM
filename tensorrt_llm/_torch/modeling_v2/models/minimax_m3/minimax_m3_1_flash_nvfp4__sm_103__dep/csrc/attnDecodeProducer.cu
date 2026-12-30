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

// The decode producer: the same math, rounding order and cache layout as the per-token NVFP4 QKV + indexer
// norm / RoPE / KV-insert producer (one warp per (token, head slot)); q / index-q FP8 bytes and every cache byte are
// identical. L lanes own one head slot (32 / L slots per warp). Lane j holds the per-token kernel's lanes j, j + L, ...
// (4 values each), so that kernel's 32-lane butterfly is the same reduction tree: its levels with mask >= L add the
// same two partial sums in registers, the rest are the same shuffles. The RoPE partner (lane ^ 8) is the same shuffle
// and the SF16 groups stay 4 adjacent lanes. Before griddepcontrol.wait only launch constants are read (the norm
// weight and the K/V quant scale); position ids and cache slots are read after it, with the packed rows.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/attnDecodeProducer.h"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31Sm103Dep
{
namespace
{

constexpr int kHD = 128;
constexpr int kRot = 64;
constexpr int kPage = 128;

__device__ __forceinline__ float rcpFtz(float a)
{
    float b;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
    return b;
}

__device__ __forceinline__ uint32_t grpMask4()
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

// Four BF16-rounded values per lane, SF16 group = 4 adjacent lanes (the per-token producer's NVFP4 quantization).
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
    uint32_t const groupMask = grpMask4();
    localMax = fmaxf(localMax, __shfl_xor_sync(groupMask, localMax, 1));
    localMax = fmaxf(localMax, __shfl_xor_sync(groupMask, localMax, 2));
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

__device__ __forceinline__ void storeFp8x4(__nv_fp8_e4m3* out, int64_t off, float const (&e)[4])
{
    __nv_fp8x2_e4m3 const low(make_float2(e[0], e[1]));
    __nv_fp8x2_e4m3 const high(make_float2(e[2], e[3]));
    *reinterpret_cast<uint32_t*>(out + off) = static_cast<uint32_t>(low.__x) | (static_cast<uint32_t>(high.__x) << 16);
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

// sumSquares += x * x + y * y: x * x and y * y of BF16 values are exact in fp32, so every contraction gives this sum.
__device__ __forceinline__ float addSq(float s, float x, float y)
{
    return __fadd_rn(s, __fmaf_rn(x, x, __fmul_rn(y, y)));
}

// e * cos + paired * sin, contracted as the per-token producer is.
__device__ __forceinline__ float ropeOp(float e, float c, float paired, float s)
{
    return __fmaf_rn(paired, s, __fmul_rn(e, c));
}

template <int L>
__global__ void __launch_bounds__(256) decodeProducerKernel(DecodeProducerParams const p)
{
    static_assert(L == 16 || L == 32, "L in {16, 32}");
    constexpr int R = 32 / L; // per-token lanes held per lane (= head slots per warp)
    int const lane = threadIdx.x & 31;
    int const j = lane & (L - 1);
    int const grp = lane / L;
    uint32_t const gmask = L == 32 ? 0xffffffffu : ((0xffffffffu >> (32 - L)) << (grp * L));
    int const task = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * R + grp;
    int const token = task / p.totalHeads;
    int const head = task - token * p.totalHeads;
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
    bool const rotLane = !isV && (L < 32 || j < 16); // holds RoPE dims (per-token lanes < 16)
    int const cb = 4 * (j & 7);                      // their RoPE coefficient base

    // Before griddepcontrol.wait: launch constants only (norm weight, K/V quant scale).
    uint2 wraw[R];
    if (!isV)
    {
        __nv_bfloat16 const* w = isQ ? p.qW : (isK ? p.kW : (isIQ ? p.iqW : p.ikW));
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            wraw[r] = *reinterpret_cast<uint2 const*>(w + 4 * (j + L * r));
        }
    }
    float const quantScale = (isK || isV) ? p.kvQuantScale[isV ? 2 : 1] : 1.0F;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Every kernel before this one has completed; the dependent reads this kernel's outputs only after its own
    // grid-dependency wait.
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
    // After the wait: this step's data; packed rows, position and slot issued together, then the RoPE row.
    __nv_bfloat16 const* src = p.packed + (static_cast<int64_t>(token) * p.totalHeads + head) * kHD;
    uint2 pk[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
    {
        pk[r] = *reinterpret_cast<uint2 const*>(src + 4 * (j + L * r));
    }
    int const posv = rotLane ? p.pos[token] : 0;
    int const slot = (isK || isV || isIK) ? p.outLoc[token] : 0;
    float4 cs = make_float4(0.F, 0.F, 0.F, 0.F);
    float4 sn = cs;
    if (rotLane)
    {
        float const* row = p.rope + static_cast<int64_t>(posv) * kRot;
        cs = *reinterpret_cast<float4 const*>(row + cb);
        sn = *reinterpret_cast<float4 const*>(row + kRot / 2 + cb);
    }

    float e[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
    {
        unpack4(pk[r], e[r]);
    }
    if (!isV)
    {
        float s[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            s[r] = 0.0F;
            s[r] = addSq(s[r], e[r][0], e[r][1]);
            s[r] = addSq(s[r], e[r][2], e[r][3]);
        }
        // The per-token butterfly (masks 16, 8, 4, 2, 1, each lane adding its partner's partial): the levels with
        // mask >= L pair two per-token lanes this lane holds (sets r and r ^ (mask / L)), the rest are the same
        // shuffles.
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
        float const rmsReciprocal = rsqrtf(v / static_cast<float>(kHD) + p.eps);
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            float w4[4];
            unpack4(wraw[r], w4);
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                e[r][i] = __fmul_rn(e[r][i], __fmul_rn(rmsReciprocal, __fadd_rn(1.0F, w4[i])));
            }
        }
        float const csv[4] = {cs.x, cs.y, cs.z, cs.w};
        float const snv[4] = {sn.x, sn.y, sn.z, sn.w};
        // Set 0 is per-token lane j; its partner lane j ^ 8 is lane j ^ 8 of this group (L = 16: set 1 never
        // rotates).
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
                e[0][i] = ropeOp(e[0][i], csv[i], paired, snv[i]);
            }
        }
    }

    if (isQ)
    {
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            storeFp8x4(p.qOut, (static_cast<int64_t>(token) * p.numHeadsQ + head) * kHD + 4 * (j + L * r), e[r]);
        }
        return;
    }
    if (isIQ)
    {
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            storeFp8x4(p.iqOut,
                (static_cast<int64_t>(token) * p.numHeadsIndex + (head - iqBegin)) * kHD + 4 * (j + L * r), e[r]);
        }
        return;
    }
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
    if (isIK)
    {
        int64_t const pageOffset = static_cast<int64_t>(page) * p.indexPageStride;
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            int const a = j + L * r;
            uint8_t* scaleOut = (j & 3) == 0
                ? p.indexK + pageOffset + p.indexScaleOffset + static_cast<int64_t>(withinPage) * 8 + a / 4
                : nullptr;
            uint16_t const packedFp4 = quantFp4x4(e[r], 1.0F, scaleOut);
            *reinterpret_cast<uint16_t*>(
                p.indexK + pageOffset + static_cast<int64_t>(withinPage) * p.indexTokenStride + a * 2)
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
cudaError_t launchVariant(DecodeProducerParams const& p, int block, cudaStream_t stream)
{
    int const slotsPerCta = (block / 32) * (32 / L);
    int64_t const tasks = static_cast<int64_t>(p.numTokens) * p.totalHeads;
    cudaLaunchConfig_t config{};
    config.gridDim = static_cast<unsigned>((tasks + slotsPerCta - 1) / slotsPerCta);
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.numAttrs = 1;
    config.attrs = attrs;
    return cudaLaunchKernelEx(&config, decodeProducerKernel<L>, p);
}

} // namespace

cudaError_t invokeDecodeProducer(DecodeProducerParams const& params, int lanes, int block, cudaStream_t stream)
{
    if (lanes == 32)
    {
        return launchVariant<32>(params, block, stream);
    }
    if (lanes == 16)
    {
        return launchVariant<16>(params, block, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t warmDecodeProducer()
{
    cudaFuncAttributes attr;
    cudaError_t err = cudaFuncGetAttributes(&attr, decodeProducerKernel<32>);
    if (err != cudaSuccess)
    {
        return err;
    }
    return cudaFuncGetAttributes(&attr, decodeProducerKernel<16>);
}

} // namespace minimaxM31Sm103Dep
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
