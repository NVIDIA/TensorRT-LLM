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

#include "minimax_m3/csrc/m31/dflashMergeLaterKeys.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cmath>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{
namespace
{

constexpr int kWarpsPerCta = 4;

__device__ __forceinline__ float warpSum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ __forceinline__ void load4(__nv_bfloat16 const* p, float f[4])
{
    uint2 const raw = *reinterpret_cast<uint2 const*>(p);
    __nv_bfloat162 const a = *reinterpret_cast<__nv_bfloat162 const*>(&raw.x);
    __nv_bfloat162 const b = *reinterpret_cast<__nv_bfloat162 const*>(&raw.y);
    float2 const fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    f[0] = fa.x;
    f[1] = fa.y;
    f[2] = fb.x;
    f[3] = fb.y;
}

__device__ __forceinline__ float rcpApproxFtz(float v)
{
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}

// Two fp32 -> two E4M3 (RN, satfinite); `lo` lands in the lower byte.
__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
#else
    __trap();
    return 0u;
#endif
}

//! The MXFP8 form of the lane's 4 values (columns 4 lane .. 4 lane + 3 of head h of row r), as mxfp8_quantize: the
//! K32 block's amax over its 8 lanes, UE8M0 = amax * rcp.approx(448) rounded toward +inf (satfinite), codes
//! E4M3(x * rcp.approx(2^e)) (zero codes at e == 0). Lanes 0 / 8 / 16 / 24 hold the head's four scales; lane 0 stores
//! them as one word. All 32 lanes call it.
__device__ __forceinline__ void storeMxfp8Head(
    float const x[4], DflashMergeMxfp8Out const& mx, int r, int h, int numHeads, int lane)
{
    float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    uint32_t const bits = __float_as_uint(m * rcpApproxFtz(448.f));
    int const ex = (bits >> 23) & 0xFF;
    int const e = min(ex > 0 ? ex + ((bits & 0x7FFFFFu) != 0) : (bits > 0x400000u ? 1 : 0), 254);
    float const inv = (e != 0 && m != 0.f) ? rcpApproxFtz(__uint_as_float(static_cast<uint32_t>(e) << 23)) : 0.f;
    uint32_t const codes = e4m3x2(x[0] * inv, x[1] * inv) | (e4m3x2(x[2] * inv, x[3] * inv) << 16);
    int64_t const width4 = static_cast<int64_t>(numHeads) * 32; // words per E4M3 row
    mx.q[r * width4 + h * 32 + lane] = codes;
    uint32_t const s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e), 8);
    uint32_t const s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e), 16);
    uint32_t const s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e), 24);
    if (lane == 0)
    {
        int64_t const word = static_cast<int64_t>(r / 128) * (numHeads * 128) + h * 128 + (r % 32) * 4 + (r % 128) / 32;
        mx.sfWords[word] = static_cast<uint32_t>(e) | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

template <bool kMx>
__global__ void __launch_bounds__(kWarpsPerCta * 32)
    mergeLaterKeysKernel(DflashMergeParams p, DflashMergeMxfp8Out mx, float ln2, bool pdl)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (pdl)
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#endif
    int const warp = blockIdx.x * kWarpsPerCta + (threadIdx.x >> 5);
    int const lane = threadIdx.x & 31;
    int const rows = p.B * p.blk;
    if (warp < rows * p.numHeads)
    {
        int const r = warp / p.numHeads;
        int const h = warp - r * p.numHeads;
        int const b = r / p.blk;
        int const j = r - b * p.blk;
        int const hk = h / p.group;
        int const kEnd = p.windowRight >= 0 ? min(p.blk - 1, j + p.windowRight) : p.blk - 1;
        int const d0 = lane * 4;
        float merged[4];
        if (j + 1 <= kEnd)
        {
            float q[4];
            load4(p.query + b * p.qB + j * p.qT + h * p.qH + d0, q);
            float logit[kDflashMergeMaxBlock];
            float m = -INFINITY;
            for (int k = j + 1; k <= kEnd; ++k)
            {
                float kk[4];
                load4(p.key + b * p.kB + k * p.kT + hk * p.kH + d0, kk);
                float part = q[0] * kk[0];
                part += q[1] * kk[1];
                part += q[2] * kk[2];
                part += q[3] * kk[3];
                logit[k] = warpSum(part) * p.scale;
                m = fmaxf(m, logit[k]);
            }
            float s = 0.f;
            float e[kDflashMergeMaxBlock];
            for (int k = j + 1; k <= kEnd; ++k)
            {
                e[k] = expf(logit[k] - m);
                s += e[k];
            }
            float const lseCausal = p.lseLog2[r * p.lseRow + h * p.lseHead] * ln2;
            float const w = 1.f / (1.f + expf(-(m + logf(s) - lseCausal)));
            float const probScale = w / s;
            __nv_bfloat16* o = p.out + r * p.outRow + h * p.outHead + d0;
            float acc[4];
            load4(o, acc);
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                acc[i] = acc[i] * (1.f - w);
            }
            for (int k = j + 1; k <= kEnd; ++k)
            {
                float vv[4];
                load4(p.value + b * p.vB + k * p.vT + hk * p.vH + d0, vv);
                float const a = probScale * e[k];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    acc[i] = acc[i] + a * vv[i];
                }
            }
            __nv_bfloat162 const lo = __floats2bfloat162_rn(acc[0], acc[1]);
            __nv_bfloat162 const hi = __floats2bfloat162_rn(acc[2], acc[3]);
            uint2 raw;
            raw.x = *reinterpret_cast<uint32_t const*>(&lo);
            raw.y = *reinterpret_cast<uint32_t const*>(&hi);
            *reinterpret_cast<uint2*>(o) = raw;
            if constexpr (kMx)
            {
                merged[0] = __low2float(lo);
                merged[1] = __high2float(lo);
                merged[2] = __low2float(hi);
                merged[3] = __high2float(hi);
            }
        }
        else if constexpr (kMx)
        {
            // No later key: the row keeps its output, quantized as it is.
            load4(p.out + r * p.outRow + h * p.outHead + d0, merged);
        }
        if constexpr (kMx)
        {
            storeMxfp8Head(merged, mx, r, h, p.numHeads, lane);
            // The scale words of the rows padding B * blk to a multiple of 128: warp (r, h) zeroes head h's word of
            // rows rows + r, rows + r + rows, ... below the padded count.
            int const padded = (rows + 127) / 128 * 128;
            if (lane == 0)
            {
                for (int pr = rows + r; pr < padded; pr += rows)
                {
                    int64_t const word = static_cast<int64_t>(pr / 128) * (p.numHeads * 128) + h * 128 + (pr % 32) * 4
                        + (pr % 128) / 32;
                    mx.sfWords[word] = 0u;
                }
            }
        }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (pdl)
    {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif
}

} // namespace

cudaError_t invokeDflashMergeLaterKeys(DflashMergeParams const& params, bool pdl, cudaStream_t stream)
{
    if (params.blk > kDflashMergeMaxBlock || params.group <= 0)
    {
        return cudaErrorInvalidValue;
    }
    int64_t const warps = static_cast<int64_t>(params.B) * params.blk * params.numHeads;
    if (warps <= 0)
    {
        return cudaSuccess;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>((warps + kWarpsPerCta - 1) / kWarpsPerCta));
    cfg.blockDim = dim3(kWarpsPerCta * 32);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    float const ln2 = static_cast<float>(std::log(2.0));
    return cudaLaunchKernelEx(&cfg, mergeLaterKeysKernel<false>, params, DflashMergeMxfp8Out{}, ln2, pdl);
}

cudaError_t invokeDflashMergeLaterKeysMxfp8(
    DflashMergeParams const& params, DflashMergeMxfp8Out const& mx, bool pdl, cudaStream_t stream)
{
    if (params.blk > kDflashMergeMaxBlock || params.group <= 0 || mx.q == nullptr || mx.sfWords == nullptr
        || params.outHead != kDflashMergeHeadDim
        || params.outRow != static_cast<int64_t>(params.numHeads) * kDflashMergeHeadDim)
    {
        return cudaErrorInvalidValue;
    }
    int64_t const warps = static_cast<int64_t>(params.B) * params.blk * params.numHeads;
    if (warps <= 0)
    {
        return cudaSuccess;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>((warps + kWarpsPerCta - 1) / kWarpsPerCta));
    cfg.blockDim = dim3(kWarpsPerCta * 32);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    float const ln2 = static_cast<float>(std::log(2.0));
    return cudaLaunchKernelEx(&cfg, mergeLaterKeysKernel<true>, params, mx, ln2, pdl);
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
