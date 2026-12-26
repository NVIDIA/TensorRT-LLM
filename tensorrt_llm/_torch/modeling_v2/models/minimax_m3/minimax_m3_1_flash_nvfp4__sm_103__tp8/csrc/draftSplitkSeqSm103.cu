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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/csrc/draftSplitkSeqSm103.h"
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

// Shared memory for a split of SK k: weight rows [16][2 SK + 32] bytes, activation rows [8][2 SK + 32] bytes, the
// other splits' partials [S - 1][32 lanes][4] fp32 (used in the split-0 CTA), NB + 1 mbarriers. The 32-byte pad makes
// the 8-byte fragment loads conflict-free.
template <int SK, int S, int NB>
struct Smem
{
    static constexpr int RS = 2 * SK + 32;
    static constexpr int W = 16 * RS;
    static constexpr int X = 8 * RS;
    static constexpr int RED = (S - 1) * 32 * 16;
    static constexpr int BYTES = W + X + RED + 8 * (NB + 1);
};

// grid (N / 16, S), cluster (1, S, 1): CTA (c, s) computes columns 16c..16c+15 over k in [s * SK, (s + 1) * SK).
template <int K, int SK, int NB>
__global__ void __launch_bounds__(32) splitkSeqKernel(
    __nv_bfloat16 const* __restrict__ w, __nv_bfloat16 const* x, __nv_bfloat16* __restrict__ y, int m, int n)
{
    constexpr int S = K / SK;
    static_assert(K % SK == 0 && SK % (16 * NB) == 0, "equal splits of whole MMA steps");
    using L = Smem<SK, S, NB>;
    constexpr int CB = 2 * SK / NB;   // weight bytes per row per barrier
    constexpr int SPB = SK / 16 / NB; // MMA steps per barrier
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* ws = smem;
    uint8_t* xs = smem + L::W;
    float* red = reinterpret_cast<float*>(smem + L::W + L::X);
    uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::W + L::X + L::RED);
    uint64_t* xbar = bars + NB;
    int const lane = threadIdx.x;
    int const g = lane >> 2;
    int const t = lane & 3;
    int const col0 = blockIdx.x * 16;
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    int const k0 = int(rank) * SK;

    if (lane == 0)
    {
        for (int j = 0; j <= NB; ++j)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smemU32(bars + j)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int j = 0; j < NB; ++j)
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smemU32(bars + j)), "r"(16 * CB)
                         : "memory");
    }
    __syncwarp();
    // Distributed shared memory may be written only once every CTA of the cluster has started: arrive now, wait
    // before the partials' remote store.
    if constexpr (S > 1)
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    // The weight rows (constant), NB pieces per row, before the grid dependency wait.
    if (lane < 16)
    {
        uint8_t const* src = reinterpret_cast<uint8_t const*>(w + size_t(col0 + lane) * K + k0);
#pragma unroll
        for (int j = 0; j < NB; ++j)
            asm volatile(
                "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                    smemU32(ws + lane * L::RS + j * CB)),
                "l"(src + j * CB), "r"(CB), "r"(smemU32(bars + j))
                : "memory");
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    // The activation rows' K range (one bulk copy per row); rows >= m read as zeros.
    if (lane == 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smemU32(xbar)), "r"(m * 2 * SK)
                     : "memory");
    __syncwarp();
    if (lane < m)
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                         smemU32(xs + lane * L::RS)),
                     "l"(reinterpret_cast<uint8_t const*>(x + size_t(lane) * K + k0)), "r"(2 * SK), "r"(smemU32(xbar))
                     : "memory");
    for (int q = m * (2 * SK / 16) + lane; q < 8 * (2 * SK / 16); q += 32)
    {
        int const r = q / (2 * SK / 16);
        int const c = q - r * (2 * SK / 16);
        *reinterpret_cast<uint4*>(xs + r * L::RS + c * 16) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncwarp();
    mbarWait(smemU32(xbar), 0);
    // Lane (g, t) takes k 4t..4t+3 of each 16-k step as fragment k {2t, 2t+1, 2t+8, 2t+9} on both operands.
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t const xa = smemU32(xs + g * L::RS + 8 * t);
    uint32_t const wa0 = smemU32(ws + g * L::RS + 8 * t);
    uint32_t const wa1 = wa0 + 8 * L::RS;
#pragma unroll
    for (int j = 0; j < NB; ++j)
    {
        mbarWait(smemU32(bars + j), 0);
#pragma unroll 16
        for (int st = j * SPB; st < (j + 1) * SPB; ++st)
        {
            uint2 const b = lds64(xa + 32 * st);
            uint2 const a02 = lds64(wa0 + 32 * st);
            uint2 const a13 = lds64(wa1 + 32 * st);
            mma16816(acc, a02.x, a13.x, a02.y, a13.y, b.x, b.y);
        }
    }
    // acc: column col0 + g (c0: token 2t, c1: token 2t + 1) and col0 + g + 8 (c2, c3).
    if constexpr (S > 1)
    {
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        if (rank != 0)
        {
            uint32_t const local = smemU32(red + ((rank - 1) * 32 + lane) * 4);
            uint32_t remote;
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(remote) : "r"(local));
            asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(remote), "f"(acc[0]), "f"(acc[1]),
                         "f"(acc[2]), "f"(acc[3])
                         : "memory");
        }
        asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (rank != 0)
            return;
            // Split order: p0 + p1, then + p2, ...; one rounding to bf16 below.
#pragma unroll
        for (int j = 1; j < S; ++j)
        {
            float4 const p = *reinterpret_cast<float4 const*>(red + ((j - 1) * 32 + lane) * 4);
            acc[0] = __fadd_rn(acc[0], p.x);
            acc[1] = __fadd_rn(acc[1], p.y);
            acc[2] = __fadd_rn(acc[2], p.z);
            acc[3] = __fadd_rn(acc[3], p.w);
        }
    }
    int const t0 = 2 * t;
    int const t1 = 2 * t + 1;
    if (t0 < m)
    {
        y[size_t(t0) * n + col0 + g] = __float2bfloat16_rn(acc[0]);
        y[size_t(t0) * n + col0 + g + 8] = __float2bfloat16_rn(acc[2]);
    }
    if (t1 < m)
    {
        y[size_t(t1) * n + col0 + g] = __float2bfloat16_rn(acc[1]);
        y[size_t(t1) * n + col0 + g + 8] = __float2bfloat16_rn(acc[3]);
    }
}

template <int K, int SK, int NB>
cudaError_t launchK(
    __nv_bfloat16 const* w, __nv_bfloat16 const* x, __nv_bfloat16* y, int m, int n, bool pdl, cudaStream_t stream)
{
    constexpr int S = K / SK;
    using L = Smem<SK, S, NB>;
    // The dynamic shared memory opt-in is per device; only a successful one is remembered.
    constexpr int kMaxDevices = 64;
    static bool configured[kMaxDevices] = {};
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess)
    {
        return err;
    }
    if (device >= kMaxDevices || !configured[device])
    {
        err = cudaFuncSetAttribute(splitkSeqKernel<K, SK, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::BYTES);
        if (err != cudaSuccess)
        {
            return err;
        }
        if (device < kMaxDevices)
        {
            configured[device] = true;
        }
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n / 16, S);
    cfg.blockDim = dim3(32);
    cfg.dynamicSmemBytes = L::BYTES;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 1;
    attrs[0].val.clusterDim.y = S;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, splitkSeqKernel<K, SK, NB>, w, x, y, m, n);
}

} // namespace

cudaError_t launchDraftSplitkSeq(__nv_bfloat16 const* w, __nv_bfloat16 const* x, __nv_bfloat16* y, int m, int n, int k,
    int split, bool pdl, cudaStream_t stream)
{
    if (k == 6144 && split == 2048)
    {
        return launchK<6144, 2048, 2>(w, x, y, m, n, pdl, stream);
    }
    return cudaErrorInvalidValue;
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
