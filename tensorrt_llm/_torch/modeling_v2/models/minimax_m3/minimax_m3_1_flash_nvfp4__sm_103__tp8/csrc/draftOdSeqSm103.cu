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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/csrc/draftOdSeqSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

namespace
{

__device__ __forceinline__ void mma16816(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t smemU32(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint2 lds64(uint32_t a)
{
    uint2 r;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a));
    return r;
}

__device__ __forceinline__ void mbarWait(uint32_t bar, uint32_t parity)
{
    asm volatile(
        "{\n\t.reg .pred p;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra LAB_WAIT;\n\t}" ::"r"(bar),
        "r"(parity)
        : "memory");
}

__device__ __forceinline__ int ldVolatileS32(int const* p)
{
    int r;
    asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t canonBf16x2(uint32_t w)
{
    if ((w & 0xFFFFu) == 0x8000u)
        w &= 0xFFFF0000u;
    if ((w >> 16) == 0x8000u)
        w &= 0x0000FFFFu;
    return w;
}

__device__ __forceinline__ uint32_t packBf16(float lo, float hi)
{
    __nv_bfloat162 const b = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t const*>(&b);
}

// Shared memory: weight rows [16][2K + 32], activation rows [8][2K + 32], NB mbarriers. The strides make the fragment
// loads conflict-free.
template <int K>
struct Smem
{
    static constexpr int RS = 2 * K + 32;
    static constexpr int W = 16 * RS;
    static constexpr int X = 8 * RS;
    static constexpr int BYTES_NO_BAR = W + X;
};

template <int K, int NB, bool PUSH>
__global__ void __launch_bounds__(32) draftOdSeqKernel(__nv_bfloat16 const* __restrict__ w, __nv_bfloat16 const* x,
    __nv_bfloat16* __restrict__ y, int m, int n, DraftOdSeqPush pa)
{
    using L = Smem<K>;
    constexpr int KB = K / NB;   // k per block
    constexpr int WB = 2 * KB;   // weight bytes per row per block
    constexpr int SPB = KB / 16; // MMA steps per block
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* ws = smem;
    uint8_t* xs = smem + L::W;
    uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BYTES_NO_BAR);
    int const lane = threadIdx.x;
    int const g = lane >> 2;
    int const t = lane & 3;
    int const row0 = blockIdx.x * 16;

    if (lane == 0)
    {
        for (int j = 0; j < NB; ++j)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smemU32(bars + j)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int j = 0; j < NB; ++j)
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smemU32(bars + j)),
                         "r"(j == 0 ? 16 * NB * WB : 0)
                         : "memory");
    }
    __syncwarp();
    // The weight rows (constant): one bulk copy per row before the grid dependency wait, all on barrier 0 (the other
    // barriers complete at once). Whole rows: small copies throttle the copy engine (16 x NB copies per CTA).
    if (lane < 16)
    {
        uint8_t const* src = reinterpret_cast<uint8_t const*>(w + size_t(row0 + lane) * K);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                         smemU32(ws + lane * L::RS)),
                     "l"(src), "r"(NB * WB), "r"(smemU32(bars))
                     : "memory");
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (!PUSH)
        asm volatile("griddepcontrol.launch_dependents;");
#endif
    // The all-reduce parities of this lane's two tokens (column slice row0 / (n / 8)), read after the wait.
    int par0 = 0, par1 = 0;
    if constexpr (PUSH)
    {
        int const slice = row0 / (n / 8);
        if (2 * t < m)
            par0 = ldVolatileS32(pa.flags + (2 * t) * 8 + slice) & 1;
        if (2 * t + 1 < m)
            par1 = ldVolatileS32(pa.flags + (2 * t + 1) * 8 + slice) & 1;
    }
    // The activation (rows >= m zero-filled): two cp.async groups, the first and second half of K.
    {
        constexpr int CPR = 2 * K / 16; // 16-byte chunks per row
#pragma unroll
        for (int h = 0; h < 2; ++h)
        {
#pragma unroll
            for (int i = 0; i < 8 * (CPR / 2) / 32; ++i)
            {
                int const q = i * 32 + lane;
                int const r = q / (CPR / 2);
                int const c = h * (CPR / 2) + q % (CPR / 2);
                int const bytes = r < m ? 16 : 0;
                uint8_t const* src = reinterpret_cast<uint8_t const*>(x + size_t(r < m ? r : 0) * K) + c * 16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smemU32(xs + r * L::RS + c * 16)),
                             "l"(src), "r"(bytes)
                             : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t const xa = smemU32(xs + g * L::RS + 8 * t);
    uint32_t const wa0 = smemU32(ws + g * L::RS + 8 * t);
    uint32_t const wa1 = wa0 + 8 * L::RS;
#pragma unroll
    for (int j = 0; j < NB; ++j)
    {
        if (j == 0)
        {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncwarp();
        }
        if (j == NB / 2)
        {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
        }
        mbarWait(smemU32(bars + j), 0);
#pragma unroll
        for (int s = j * SPB; s < (j + 1) * SPB; ++s)
        {
            uint2 const b = lds64(xa + 32 * s);
            uint2 const a02 = lds64(wa0 + 32 * s);
            uint2 const a13 = lds64(wa1 + 32 * s);
            mma16816(acc, a02.x, a13.x, a02.y, a13.y, b.x, b.y);
        }
    }
    // acc: column row0 + g (c0: token 2t, c1: token 2t + 1) and row0 + g + 8 (c2, c3).
    int const t0 = 2 * t;
    int const t1 = 2 * t + 1;
    if (t0 < m)
    {
        y[size_t(t0) * n + row0 + g] = __float2bfloat16_rn(acc[0]);
        y[size_t(t0) * n + row0 + g + 8] = __float2bfloat16_rn(acc[2]);
    }
    if (t1 < m)
    {
        y[size_t(t1) * n + row0 + g] = __float2bfloat16_rn(acc[1]);
        y[size_t(t1) * n + row0 + g + 8] = __float2bfloat16_rn(acc[3]);
    }
    if constexpr (PUSH)
    {
        // Column pairs (2c, 2c + 1) live in lanes g and g ^ 1 (lane ^ 4): an even-g lane writes token 2t's words, an
        // odd-g lane token 2t + 1's, each for rows row0 + (g & ~1) and row0 + (g & ~1) + 8.
        float const p0 = __shfl_xor_sync(0xffffffffu, acc[0], 4);
        float const p1 = __shfl_xor_sync(0xffffffffu, acc[1], 4);
        float const p2 = __shfl_xor_sync(0xffffffffu, acc[2], 4);
        float const p3 = __shfl_xor_sync(0xffffffffu, acc[3], 4);
        bool const odd = (g & 1) != 0;
        int const tok = odd ? t1 : t0;
        if (tok < m)
        {
            uint32_t const wlo = odd ? packBf16(p1, acc[1]) : packBf16(acc[0], p0);
            uint32_t const whi = odd ? packBf16(p3, acc[3]) : packBf16(acc[2], p2);
            int const par = odd ? par1 : par0;
            int64_t const half = int64_t(pa.maxt) * pa.world * (n / 2);
            int64_t const base = par * half + (int64_t(tok) * pa.world + pa.rank) * (n / 2);
            int const c = row0 + (g & ~1);
            pa.wsMc[base + c / 2] = static_cast<int>(canonBf16x2(wlo));
            pa.wsMc[base + (c + 8) / 2] = static_cast<int>(canonBf16x2(whi));
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.launch_dependents;");
#endif
    }
}

template <int K, int NB, bool PUSH>
cudaError_t launchK(__nv_bfloat16 const* w, __nv_bfloat16 const* x, __nv_bfloat16* y, int m, int n,
    DraftOdSeqPush const& pa, bool pdl, cudaStream_t stream)
{
    using L = Smem<K>;
    int const smem = L::BYTES_NO_BAR + 8 * NB;
    static cudaError_t const attr
        = cudaFuncSetAttribute(draftOdSeqKernel<K, NB, PUSH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (attr != cudaSuccess)
    {
        return attr;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n / 16);
    cfg.blockDim = dim3(32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, draftOdSeqKernel<K, NB, PUSH>, w, x, y, m, n, pa);
}

template <int K, int NB>
cudaError_t dispatchK(__nv_bfloat16 const* w, __nv_bfloat16 const* x, __nv_bfloat16* y, int m, int n,
    DraftOdSeqPush const* push, bool pdl, cudaStream_t stream)
{
    if (push != nullptr)
    {
        return launchK<K, NB, true>(w, x, y, m, n, *push, pdl, stream);
    }
    return launchK<K, NB, false>(w, x, y, m, n, DraftOdSeqPush{nullptr, nullptr, 0, 1, 8}, pdl, stream);
}

} // namespace

cudaError_t launchDraftOdSeq(__nv_bfloat16 const* w, __nv_bfloat16 const* x, __nv_bfloat16* y, int m, int n, int k,
    DraftOdSeqPush const* push, bool pdl, cudaStream_t stream)
{
    if (k == 1024)
    {
        return dispatchK<1024, 4>(w, x, y, m, n, push, pdl, stream);
    }
    if (k == 1536)
    {
        return dispatchK<1536, 6>(w, x, y, m, n, push, pdl, stream);
    }
    return cudaErrorInvalidValue;
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
