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

// The MiniMax-M3 multicast all-reduce + optional second addend + residual + RMSNorm of the TP8 decode boundaries, with
// an optional MXFP8 copy and an optional NVFP4 image of the normed rows for the MoE engine. The exchange, its workspace
// and the outputs are cpp/tensorrt_llm/kernels/minimaxM3/mcAllreduceNorm.cu's bit for bit; a CTA rotates its call
// parity only after all of its threads' polls (so a producer that releases this grid before all of its pushes never
// reads the next call's parity), and the poll tests every pending rank at once.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/csrc/mcAllreduceNormOrderedSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)                                         \
    && (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)                                     \
        || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define MINIMAX_M3_KERNELS_ENABLED 1
#else
#define MINIMAX_M3_KERNELS_ENABLED 0
#endif

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

namespace
{

constexpr int kMaxRanks = kMcArMaxRanks;

constexpr int kEmpty = static_cast<int>(0x80000000u);

#if MINIMAX_M3_KERNELS_ENABLED
__device__ __forceinline__ uint32_t canon_bf16x2(uint32_t w)
{
    if ((w & 0xFFFFu) == 0x8000u)
        w &= 0xFFFF0000u;
    if ((w >> 16) == 0x8000u)
        w &= 0x0000FFFFu;
    return w;
}

__device__ __forceinline__ float bf16_lo(uint32_t w)
{
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float rcp_approx_ftz(float a)
{
    float b;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
    return b;
}

__device__ __forceinline__ float bf16_hi(uint32_t w)
{
    return __uint_as_float(w & 0xFFFF0000u);
}

__device__ __forceinline__ int4 ld_volatile_v4(int const* p)
{
    int4 v;
    asm volatile("ld.volatile.global.v4.s32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

// The PTX m3_moe's B1 quantize issues (ops/m3_moe/m3_moe_kernel.py: _rcp, _e4m3_bits, _e4m3_to_f32, _e2m1x2), as
// side-effect-free asm (as the DSL emits them) so the compiler may schedule them.
__device__ __forceinline__ float rcp_approx_ftz_pure(float a)
{
    float b;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
    return b;
}

__device__ __forceinline__ uint32_t e4m3_bits(float x)
{
    uint32_t r;
    asm("{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, 0f00000000, %1;\ncvt.u32.u16 %0, t;\n}" : "=r"(r) : "f"(x));
    return r & 255u;
}

__device__ __forceinline__ float e4m3_to_f32(uint32_t b)
{
    float r;
    asm("{\n.reg .b16 t, l, u;\n.reg .b32 h;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 h, t;\nmov.b32 {l, u}, h;\n"
        "cvt.f32.f16 %0, l;\n}"
        : "=f"(r)
        : "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t e2m1x2(float hi, float lo)
{
    uint32_t r;
    asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\ncvt.u32.u8 %0, t;\n}" : "=r"(r) : "f"(hi), "f"(lo));
    return r & 255u;
}

// The poll: a round loads every pending slot (predicated volatile 16-byte loads), then tests all of them at once (one
// bit per rank, OR-ed as a tree) and clears them from the pending mask in one step, until nothing is pending; v[] /
// v2[] then hold every rank's words for the rank-order sum. SETB: also poll set B.
template <int KMAXW, bool SETB>
__device__ __forceinline__ void lean_poll(int4 (&v)[KMAXW], int4 (&v2)[KMAXW], int const* p0, int const* p1, int H,
    uint32_t& pending, uint32_t& pending2, long long& spins)
{
#pragma unroll
    for (int r = 0; r < KMAXW; ++r)
    {
        v[r] = make_int4(kEmpty, kEmpty, kEmpty, kEmpty);
        if constexpr (SETB)
            v2[r] = make_int4(kEmpty, kEmpty, kEmpty, kEmpty);
    }
    while ((pending | pending2) != 0u)
    {
#pragma unroll
        for (int r = 0; r < KMAXW; ++r)
        {
            if ((pending >> r) & 1u)
                v[r] = ld_volatile_v4(p0 + static_cast<int64_t>(r) * (H / 2));
            if constexpr (SETB)
                if ((pending2 >> r) & 1u)
                    v2[r] = ld_volatile_v4(p1 + static_cast<int64_t>(r) * (H / 2));
        }
        uint32_t m[KMAXW];
        uint32_t m2[KMAXW];
#pragma unroll
        for (int r = 0; r < KMAXW; ++r)
        {
            m[r] = (v[r].x != kEmpty && v[r].y != kEmpty && v[r].z != kEmpty && v[r].w != kEmpty) ? (1u << r) : 0u;
            m2[r] = 0u;
            if constexpr (SETB)
                m2[r] = (v2[r].x != kEmpty && v2[r].y != kEmpty && v2[r].z != kEmpty && v2[r].w != kEmpty) ? (1u << r)
                                                                                                           : 0u;
        }
#pragma unroll
        for (int s = 1; s < KMAXW; s *= 2)
        {
#pragma unroll
            for (int r = 0; r + s < KMAXW; r += 2 * s)
            {
                m[r] |= m[r + s];
                m2[r] |= m2[r + s];
            }
        }
        pending &= ~m[0];
        pending2 &= ~m2[0];
        if (++spins > (1LL << 31))
            __trap();
    }
}
#endif // MINIMAX_M3_KERNELS_ENABLED

// grid = min(M, MAXT) * CLUSTER CTAs, cluster (CLUSTER, 1, 1), THREADS threads.
// OPTS (each bit-identical): 1 residual + norm weight loaded at entry (before the poll); 2 cluster RMS exchange by
// st.async + mbarrier complete_tx instead of cluster.sync; 4 call parity rotated right after the poll; 8 max-smem
// carveout so the next kernel's CTAs co-reside early.
// Up to kMaxRanks ranks. WC: the world size as a compile-time constant (8: launched only with world 8 and without set
// B; the rank-order sums are straight-line code and each thread re-arms its exchange slots after its last output
// store), 0: the launch's world.
template <int CLUSTER, int THREADS, int MAXT, int OPTS, bool B1, int WC>
__global__ void __launch_bounds__(THREADS) mc_allreduce_norm_b1_kernel(__nv_bfloat16 const* __restrict__ x,
    __nv_bfloat16 const* __restrict__ x2, int M, int H, __nv_bfloat16 const* __restrict__ residual,
    __nv_bfloat16 const* __restrict__ norm_w, float eps, int* __restrict__ ws_uc, int* __restrict__ ws_mc,
    int* __restrict__ flags, int rank, int world, __nv_bfloat16* __restrict__ out_normed,
    __nv_bfloat16* __restrict__ out_residual, uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int sf_k_tiles,
    int prepushed, uint32_t* __restrict__ out_b1, float const* __restrict__ b1_scale, int b1_qs)
{
#if MINIMAX_M3_KERNELS_ENABLED
    __shared__ float warp_sq[THREADS / 32];
    __shared__ alignas(16) float cluster_sq[CLUSTER];
    __shared__ alignas(8) unsigned long long xbar;
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    if constexpr ((OPTS & 2) != 0)
    {
        if (threadIdx.x == 0)
        {
            uint32_t const b = static_cast<uint32_t>(__cvta_generic_to_shared(&xbar));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(b) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }
    int const crank = static_cast<int>(cluster.block_rank());
    int const t = blockIdx.x / CLUSTER;
    int const cols = H / CLUSTER;
    int const c0 = crank * cols + threadIdx.x * 8;
    bool const active = t < M && threadIdx.x * 8 < cols;
    int const nw = WC != 0 ? WC : world;
    int64_t const half_words = static_cast<int64_t>(MAXT) * nw * (H / 2);

    // prepushed 1: the producer (m3_mx_gemv) already pushed this rank's rows into the exchange slots; 2: and it
    // launched this grid only after its pushes (its grid wait passed), so the slots are polled without a grid wait;
    // 3: as 2, with x in set A and x2 in set B.
    // B1: the layer's NVFP4 global scale is a weight (never written during a step): loaded at entry, off the tail.
    float b1_sc = 0.f, b1_rsc = 0.f, b1_rsix = 0.f;
    if constexpr (B1)
    {
        b1_sc = *b1_scale;
        b1_rsc = rcp_approx_ftz_pure(b1_sc);
        b1_rsix = rcp_approx_ftz_pure(6.0f);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (prepushed < 2)
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    int const parity = *reinterpret_cast<int volatile*>(flags + blockIdx.x) & 1;
    uint4 rraw = make_uint4(0u, 0u, 0u, 0u);
    uint4 wraw = make_uint4(0u, 0u, 0u, 0u);
    if constexpr ((OPTS & 1) != 0)
    {
        // the residual row was written grids earlier (prepushed >= 2: the producer launched this grid only after its
        // own grid wait; otherwise the grid wait above)
        if (active)
        {
            rraw = *reinterpret_cast<uint4 const*>(residual + static_cast<int64_t>(t) * H + c0);
            wraw = *reinterpret_cast<uint4 const*>(norm_w + c0);
        }
    }
    // Push this rank's slice into every rank's buffer.
    if (active && !prepushed)
    {
        uint4 raw = *reinterpret_cast<uint4 const*>(x + static_cast<int64_t>(t) * H + c0);
        if (x2 != nullptr)
        {
            uint4 const raw2 = *reinterpret_cast<uint4 const*>(x2 + static_cast<int64_t>(t) * H + c0);
            __nv_bfloat162* a = reinterpret_cast<__nv_bfloat162*>(&raw);
            __nv_bfloat162 const* b = reinterpret_cast<__nv_bfloat162 const*>(&raw2);
#pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                float2 const fa = __bfloat1622float2(a[q]);
                float2 const fb = __bfloat1622float2(b[q]);
                a[q] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
            }
        }
        int64_t const slot = parity * half_words + (static_cast<int64_t>(t) * nw + rank) * (H / 2) + c0 / 2;
        *reinterpret_cast<int4*>(ws_mc + slot)
            = make_int4(static_cast<int>(canon_bf16x2(raw.x)), static_cast<int>(canon_bf16x2(raw.y)),
                static_cast<int>(canon_bf16x2(raw.z)), static_cast<int>(canon_bf16x2(raw.w)));
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    float s[8] = {};
    float sq = 0.f;
    if (active)
    {
        // The residual row (written grids earlier) and every rank's slot are loaded together; slots still empty are
        // re-polled. Ranks are then summed in rank order, as before.
        if constexpr ((OPTS & 1) == 0)
            rraw = *reinterpret_cast<uint4 const*>(residual + static_cast<int64_t>(t) * H + c0);
        constexpr int kMaxWorld = WC != 0 ? WC : kMaxRanks;
        int* const p0 = ws_uc + parity * half_words + static_cast<int64_t>(t) * nw * (H / 2) + c0 / 2;
        int4 v[kMaxWorld];
        int4 v2[kMaxWorld];
        constexpr bool kSetB = WC == 0;      // WC: launched only without set B
        bool const two = kSetB && prepushed == 3;
        int* const p1 = p0 + 2 * half_words; // set B
        uint32_t pending = (1u << nw) - 1u;
        uint32_t pending2 = two ? pending : 0u;
        long long spins = 0;
        lean_poll<kMaxWorld, kSetB>(v, v2, p0, p1, H, pending, pending2, spins);
#pragma unroll
        for (int r = 0; r < kMaxWorld; ++r)
        {
            if (r < nw)
            {
                // WC: re-armed after the outputs (end of the kernel)
                if constexpr (WC == 0)
                    *reinterpret_cast<int4*>(p0 + static_cast<int64_t>(r) * (H / 2))
                        = make_int4(kEmpty, kEmpty, kEmpty, kEmpty);
                uint32_t ww[4] = {static_cast<uint32_t>(v[r].x), static_cast<uint32_t>(v[r].y),
                    static_cast<uint32_t>(v[r].z), static_cast<uint32_t>(v[r].w)};
                if (two)
                {
                    *reinterpret_cast<int4*>(p1 + static_cast<int64_t>(r) * (H / 2))
                        = make_int4(kEmpty, kEmpty, kEmpty, kEmpty);
                    uint32_t const w2[4] = {static_cast<uint32_t>(v2[r].x), static_cast<uint32_t>(v2[r].y),
                        static_cast<uint32_t>(v2[r].z), static_cast<uint32_t>(v2[r].w)};
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                    {
                        __nv_bfloat162 const u
                            = __floats2bfloat162_rn(bf16_lo(ww[q]) + bf16_lo(w2[q]), bf16_hi(ww[q]) + bf16_hi(w2[q]));
                        ww[q] = *reinterpret_cast<uint32_t const*>(&u);
                    }
                }
#pragma unroll
                for (int q = 0; q < 4; ++q)
                {
                    s[2 * q] += bf16_lo(ww[q]);
                    s[2 * q + 1] += bf16_hi(ww[q]);
                }
            }
        }
        __nv_bfloat162 const* rr = reinterpret_cast<__nv_bfloat162 const*>(&rraw);
        uint32_t upd[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            float2 const rf = __bfloat1622float2(rr[q]);
            __nv_bfloat162 const u = __floats2bfloat162_rn(s[2 * q] + rf.x, s[2 * q + 1] + rf.y);
            upd[q] = *reinterpret_cast<uint32_t const*>(&u);
            float2 const uf = __bfloat1622float2(u);
            s[2 * q] = uf.x;
            s[2 * q + 1] = uf.y;
            sq += uf.x * uf.x + uf.y * uf.y;
        }
        *reinterpret_cast<uint4*>(out_residual + static_cast<int64_t>(t) * H + c0)
            = make_uint4(upd[0], upd[1], upd[2], upd[3]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((threadIdx.x & 31) == 0)
        warp_sq[threadIdx.x / 32] = sq;
    __syncthreads();
    if constexpr ((OPTS & 4) != 0)
    {
        // every CTA (active or not) rotates its call parity once all of its threads' polls are done (read only by
        // later grids): every local producer of the slot has read this call's parity by now
        if (threadIdx.x == 0)
            flags[blockIdx.x] = parity ^ 1;
    }
    if constexpr ((OPTS & 2) != 0)
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); // peers' xbar initialized (long since)
    if (threadIdx.x == 0)
    {
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < THREADS / 32; ++w)
            total += warp_sq[w];
        if constexpr ((OPTS & 2) == 0)
            for (int c = 0; c < CLUSTER; ++c)
                *cluster.map_shared_rank(&cluster_sq[crank], c) = total;
        else
        {
            uint32_t const b = static_cast<uint32_t>(__cvta_generic_to_shared(&xbar));
            uint32_t const d = static_cast<uint32_t>(__cvta_generic_to_shared(&cluster_sq[crank]));
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(CLUSTER * 4)
                         : "memory");
            for (int c = 0; c < CLUSTER; ++c)
            {
                uint32_t rd, rb;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(d), "r"(c));
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(b), "r"(c));
                asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(rd),
                             "r"(__float_as_uint(total)), "r"(rb)
                             : "memory");
            }
        }
    }
    if constexpr ((OPTS & 2) == 0)
        cluster.sync();
    else
    {
        // every peer's sum landed (st.async complete_tx on this CTA's barrier); no cluster-wide release-arrive
        uint32_t const b = static_cast<uint32_t>(__cvta_generic_to_shared(&xbar));
        uint32_t done = 0;
        while (!done)
            asm volatile(
                "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                " selp.u32 %0, 1, 0, p;\n}"
                : "=r"(done)
                : "r"(b)
                : "memory");
    }
    if (active)
    {
        float total = 0.f;
#pragma unroll
        for (int c = 0; c < CLUSTER; ++c)
            total += cluster_sq[c];
        float const inv = rsqrtf(total / static_cast<float>(H) + eps);
        if constexpr ((OPTS & 1) == 0)
            wraw = *reinterpret_cast<uint4 const*>(norm_w + c0);
        __nv_bfloat162 const* wv = reinterpret_cast<__nv_bfloat162 const*>(&wraw);
        uint32_t o[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            float2 const wf = __bfloat1622float2(wv[q]);
            __nv_bfloat162 const n = __floats2bfloat162_rn(s[2 * q] * inv * wf.x, s[2 * q + 1] * inv * wf.y);
            o[q] = *reinterpret_cast<uint32_t const*>(&n);
            float2 const nf = __bfloat1622float2(n);
            s[2 * q] = nf.x;
            s[2 * q + 1] = nf.y;
        }
        *reinterpret_cast<uint4*>(out_normed + static_cast<int64_t>(t) * H + c0) = make_uint4(o[0], o[1], o[2], o[3]);
    }
    if constexpr (B1)
    {
        // NVFP4 image of the normed rows for m3_moe's resident B tiles (its B1 and per-16 E4M3 scales), quantized
        // exactly as m3_moe's _b1_quant (fp4_quantize(normed, sf_scale, 16)): two threads hold one 16-column block.
        float vmax = fabsf(s[0]);
#pragma unroll
        for (int e = 1; e < 8; ++e)
            vmax = fmaxf(vmax, fabsf(s[e]));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 1));
        if (active)
        {
            uint32_t const sfb = e4m3_bits(__fmul_rn(b1_sc, __fmul_rn(vmax, b1_rsix)));
            float const osc = vmax != 0.f ? rcp_approx_ftz_pure(__fmul_rn(e4m3_to_f32(sfb), b1_rsc)) : 0.0f;
            uint32_t word = 0u;
#pragma unroll
            for (int z = 0; z < 4; ++z)
                word |= e2m1x2(__fmul_rn(s[2 * z + 1], osc), __fmul_rn(s[2 * z], osc)) << (8 * z);
            // m3_moe's _b1_addr(t, kb16): k-tile kt = kb16 / 16 of stage kt / 4, MMA column n = (kt % 4) qs + t,
            // 16-byte chunk (kb16 / 2) % 8 swizzled by n % 8; this thread's 8 values are the block's low or high word.
            int const kb16 = c0 >> 4;
            int const half = (c0 >> 3) & 1;
            int const kt = kb16 >> 4;
            int const n = (kt & 3) * b1_qs + t;
            int const tile_bytes = 4 * b1_qs * 128; // N1 * 128
            int const byte = (kt >> 2) * tile_bytes + n * 128 + ((((kb16 >> 1) & 7) ^ (n & 7)) * 16) + (kb16 & 1) * 8;
            out_b1[byte / 4 + half] = word;
            if (half == 0)
            {
                // the scale bytes follow the S1 = H / 1024 stage tiles, row-major [M_MAX][H / 16]
                reinterpret_cast<uint8_t*>(out_b1)[(H / 1024) * tile_bytes + t * (H / 16) + kb16]
                    = static_cast<uint8_t>(sfb);
            }
        }
    }
    if (out_q != nullptr)
    {
        // MXFP8 copy of the normed row for the next GEMM, as trtllm::mxfp8_quantize(normed, True): four threads
        // hold one 32-column scale block.
        float amax = 0.f;
        if (active)
        {
#pragma unroll
            for (int e = 0; e < 8; ++e)
                amax = fmaxf(amax, fabsf(s[e]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        if (active)
        {
            __nv_fp8_e8m0 code;
            code.__x = __nv_cvt_float_to_e8m0(amax * rcp_approx_ftz(448.0f), __NV_SATFINITE, cudaRoundPosInf);
            float const out_scale = amax != 0.f && code.__x != 0 ? rcp_approx_ftz(static_cast<float>(code)) : 0.0f;
            uint32_t packed[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                __nv_fp8x2_e4m3 const lo(make_float2(s[4 * h] * out_scale, s[4 * h + 1] * out_scale));
                __nv_fp8x2_e4m3 const hi(make_float2(s[4 * h + 2] * out_scale, s[4 * h + 3] * out_scale));
                packed[h] = static_cast<uint32_t>(lo.__x) | (static_cast<uint32_t>(hi.__x) << 16);
            }
            *reinterpret_cast<uint2*>(out_q + static_cast<int64_t>(t) * H + c0) = make_uint2(packed[0], packed[1]);
            if ((threadIdx.x & 3) == 0)
            {
                int const kb = c0 / 32;
                out_sf[static_cast<int64_t>(t / 128) * sf_k_tiles * 512 + (kb / 4) * 512 + (t % 32) * 16
                    + ((t % 128) / 32) * 4 + kb % 4]
                    = code.__x;
            }
        }
    }
    if constexpr (WC != 0)
    {
        // The slot re-arm, off the epilogue's path: these words are next polled two calls later, and their next pushes
        // come from producers that push only after a grid wait that follows this grid's completion.
        if (active)
        {
            int* const pr = ws_uc + parity * half_words + static_cast<int64_t>(t) * WC * (H / 2) + c0 / 2;
#pragma unroll
            for (int r = 0; r < WC; ++r)
                *reinterpret_cast<int4*>(pr + static_cast<int64_t>(r) * (H / 2))
                    = make_int4(kEmpty, kEmpty, kEmpty, kEmpty);
        }
    }
    if constexpr ((OPTS & 4) == 0)
    {
        __syncthreads();
        if (threadIdx.x == 0)
            flags[blockIdx.x] = parity ^ 1;
    }
#endif
}

template <int MAXT, int OPTS, bool B1>
cudaError_t launch(McAllreduceNormParams const& p, bool pdl, cudaStream_t stream)
{
    constexpr int CLUSTER = kMcArCluster;
    constexpr int THREADS = kMcArThreads;
    int const M = p.numTokens;
    int const H = p.hidden;
    auto configure = [](auto kernel)
    {
        bool ok = true;
        if constexpr ((OPTS & 8) != 0)
        {
            ok = cudaFuncSetAttribute(
                     kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared)
                == cudaSuccess;
        }
        if (!ok)
        {
            cudaGetLastError();
        }
        return ok;
    };
    bool const straight = p.world == 8 && p.prepushed != 3;
    auto kernel = straight ? mc_allreduce_norm_b1_kernel<CLUSTER, THREADS, MAXT, OPTS, B1, 8>
                           : mc_allreduce_norm_b1_kernel<CLUSTER, THREADS, MAXT, OPTS, B1, 0>;
    static bool const configured = configure(mc_allreduce_norm_b1_kernel<CLUSTER, THREADS, MAXT, OPTS, B1, 0>)
        && configure(mc_allreduce_norm_b1_kernel<CLUSTER, THREADS, MAXT, OPTS, B1, 8>);
    if (!configured)
    {
        return cudaErrorNotSupported;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((M < MAXT ? M : MAXT) * CLUSTER);
    cfg.blockDim = dim3(THREADS);
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = CLUSTER;
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, kernel, p.x, p.x2, M, H, p.residual, p.normWeight, p.eps, p.wsUc, p.wsMc, p.flags,
        p.rank, p.world, p.outNormed, p.outResidual, p.outQ, p.outSf, (H / 32 + 3) / 4, p.prepushed, p.outB1, p.b1Scale,
        p.b1Qs);
}

template <int MAXT, int OPTS>
cudaError_t launchB1(McAllreduceNormParams const& p, bool pdl, cudaStream_t stream)
{
    return p.outB1 != nullptr ? launch<MAXT, OPTS, true>(p, pdl, stream) : launch<MAXT, OPTS, false>(p, pdl, stream);
}

} // namespace

cudaError_t launchMcAllreduceNormOrdered(
    McAllreduceNormParams const& p, int maxt, int opts, bool pdl, cudaStream_t stream)
{
    if (maxt == 8 && opts == 7)
    {
        return launchB1<8, 7>(p, pdl, stream);
    }
    if (maxt == 8 && opts == 15)
    {
        return launchB1<8, 15>(p, pdl, stream);
    }
    if (maxt == 16 && opts == 15)
    {
        return launchB1<16, 15>(p, pdl, stream);
    }
    if (maxt == 48 && opts == 15)
    {
        return launchB1<48, 15>(p, pdl, stream);
    }
    return cudaErrorInvalidValue;
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
