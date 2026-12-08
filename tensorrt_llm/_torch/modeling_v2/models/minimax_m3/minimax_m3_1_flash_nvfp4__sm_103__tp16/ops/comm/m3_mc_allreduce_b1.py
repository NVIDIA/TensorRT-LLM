# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention boundary all-reduce + residual + RMSNorm that also hands the MoE engine its NVFP4 activation.

``m3_moe`` quantizes the bf16 hidden rows to NVFP4 itself on every routed CTA (its B1 build: ``_b1_quant``, a small
segment of the router head on the critical path at 8 rows). The boundary kernel before it already holds the normed rows
in registers, so here it also writes them, NVFP4-quantized exactly as ``_b1_quant`` (same PTX, same operation order),
as the image ``m3_moe`` copies into its resident B tiles and scale buffer (``b1img`` engine build). Routing is
untouched: the router GEMV still reads the bf16 rows.

The kernel is ``cpp/tensorrt_llm/kernels/minimaxM3/mcAllreduceNorm.cu``'s, verbatim, plus a B1 template flag (the
epilogue and an entry load of the layer's global scale), compiled at run time with
``torch.utils.cpp_extension.load_inline`` (outside CUDA-graph capture) and registered as
``torch.ops.trtllm.minimax_m3_mc_allreduce_norm_b1``. Its exchange protocol, workspace and outputs are the built-in
op's, bit for bit, so either kernel can serve any call.

AR2_ORDER_FIX: the same source is built with ``M3_AR_ORDER_FIX`` as
``torch.ops.trtllm.minimax_m3_mc_allreduce_norm_ordered`` (one build per process; the b1 entry then runs on it too),
whose CTAs rotate their call parity only after the whole CTA's poll, and which also takes the MXFP8 copy, so
``m3_mc_allreduce_norm_ordered`` serves every boundary call of the TP8 decode with its PDL launch. m3_moe's tail trigger
releases the MoE boundary all-reduce before its epilogue warps read the call parity (AR_PRE) and push; with the parity
rotated as soon as thread 0's own columns had arrived, a lagging engine CTA could read the next call's parity and push
one 32-channel block into the half no rank polls (a TP8 decode hang).

AR_LEAN_POLL: the build (ordered or b1, whichever this process builds) is compiled with ``M3_AR_LEAN_POLL``, whose poll
tests every pending slot of a round at once (one arrival bit per rank, OR-ed as a tree) instead of rank after rank
through the pending mask (a chain of dependent selects). Same loads, same exit condition, same words summed in rank
order: bit-identical outputs. It serves every call of the build: the attention boundary (AR1_EMIT_B1), the MoE boundary
and, under DRAFT_FAST with AR2_ORDER_FIX, the drafter's all-reduce. The world 9..16 kernels (8-token bucket, set A only;
the 16-rank expert-split MoE boundary) take the lean poll in every build: the rank-after-rank chain is twice as long at
16 ranks.

Image layout (int32 words, ``image_words(m)``): the S1 = H / 1024 stage tiles of N1 = 16 (m <= 4) or 32 columns of 128
bytes (column n = (k-tile % 4) * N1 / 4 + row, 16-byte chunk c at c ^ (n % 8)), then the [m][H / 16] E4M3 scale bytes.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

import torch

from tensorrt_llm.logger import logger

from .. import m3_mc_allreduce

_OP_NAME = "minimax_m3_mc_allreduce_norm_b1"
_ORDERED_OP_NAME = "minimax_m3_mc_allreduce_norm_ordered"
ORDER_FIX = True
LEAN_POLL = True
# AR_STRAIGHT_EPILOGUE: the build is compiled with M3_AR_STRAIGHT (its own extension name), so world-8 and world-4 calls
# without set B run the straight-line instance of that world (see the define). Outputs unchanged.
STRAIGHT = True
# AR_STRAIGHT_W16 (the ordered build): a world-16 call of m3_mc_allreduce_norm_ordered (8-token bucket, set A only) runs
# the straight-line instance of the world 9..16 kernel (option bit 16): the world size is a compile-time 16, so the
# poll, the rank-order sums and the slot re-arm are straight-line code over 16 ranks; each thread re-arms a slot right
# after it has read it, inside the rank sum (as the generic kernel; not after the output stores, as the world-8 /
# world-4 instances), so the 16 re-arm stores stay off the completion path the next kernel waits on. Same loads, the
# same sums in the same order, the same stores: outputs unchanged. Read at each call (a captured graph keeps the
# instance it was captured with).
STRAIGHT_W16 = True
_OPT_STRAIGHT_W16 = 16
_STRAIGHT_W16_LOGGED = []
# AR1_MAX_CARVEOUT: the b1 entry (the attention boundary, whose PDL dependent is the MoE engine) launches with option
# bit 8, the maximum shared-memory carveout, at every row count. With the driver's default carveout an SM running one of
# its CTAs cannot take a 184 KB engine CTA, so the engine CTAs bound for its SMs start only after it exits; with the
# maximum carveout every engine CTA is resident at its release. A launch attribute only: outputs unchanged.
AR1_MAX_CARVEOUT = True
_AR1_CARVEOUT_LOGGED = []
HIDDEN = 6144
_KT_BYTES = 128

_CUDA_SRC = r"""
// MiniMax-M3 TP8 multicast all-reduce + residual + RMSNorm of the decode boundary, with an optional NVFP4 image of
// the normed rows for the MoE engine. The kernel is cpp/tensorrt_llm/kernels/minimaxM3/mcAllreduceNorm.cu's,
// verbatim, plus a B1 template flag (the epilogue writing out_b1 and the entry load of its scale): every other
// output is bit-identical to the built-in op's.
// torch's extension build defines these; the built-in op is compiled without them (it uses intrinsics only).
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <vector>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)                                         \
    && (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)                                     \
        || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define MINIMAX_M3_KERNELS_ENABLED 1
#else
#define MINIMAX_M3_KERNELS_ENABLED 0
#endif

// M3_AR_ORDER_FIX (the ordered build, op minimax_m3_mc_allreduce_norm_ordered): with option
// 4 a CTA rotates its call parity only once every thread of the CTA has finished its poll (after the barrier before
// the cluster RMS exchange) instead of once thread 0's own poll is done, and the op also takes the MXFP8 copy
// (quant). The poll of slot (t, slice) ends only after every local producer warp that pushes into it has pushed,
// and each read the parity before its push (the push address depends on it); a producer that releases this grid
// before all of its pushes (m3_moe's tail trigger) can then never read the next call's parity. Without the define
// the source is the one before (the AR1_EMIT_B1 build).
#ifndef M3_AR_ORDER_FIX
#define M3_AR_ORDER_FIX 0
#endif

// M3_AR_LEAN_POLL (the lean-poll build): the poll tests every pending slot of a round at once
// (lean_poll) instead of rank after rank through the pending mask. Without the define the source is the one before.
#ifndef M3_AR_LEAN_POLL
#define M3_AR_LEAN_POLL 0
#endif

// M3_AR_STRAIGHT (the straight-epilogue build): a call with world 8 (or 4) and no set B
// (prepushed != 3) runs the kernel's instance of that world (WC 8 / 4): the world size is a compile-time constant (the
// rank-order sums are straight-line code with no per-rank bound or set-B branches, the poll holds WC registers) and each
// thread re-arms its WC exchange slots after its last output store instead of ahead of its rank sums. Same loads, the same sums in the same order, the same stores: outputs unchanged. Without
// the define the source is the one before.
#ifndef M3_AR_STRAIGHT
#define M3_AR_STRAIGHT 0
#endif

namespace
{

namespace cg = cooperative_groups;

[[maybe_unused]] constexpr int kEmpty = static_cast<int>(0x80000000u);
[[maybe_unused]] constexpr int kFinMaxTopk = 8; // MoE finalize: top-k rows loaded together up to this k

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
    asm("{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, 0f00000000, %1;\ncvt.u32.u16 %0, t;\n}"
        : "=r"(r)
        : "f"(x));
    return r & 255u;
}

__device__ __forceinline__ float e4m3_to_f32(uint32_t b)
{
    float r;
    asm(
        "{\n.reg .b16 t, l, u;\n.reg .b32 h;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 h, t;\nmov.b32 {l, u}, h;\n"
        "cvt.f32.f16 %0, l;\n}"
        : "=f"(r)
        : "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t e2m1x2(float hi, float lo)
{
    uint32_t r;
    asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\ncvt.u32.u8 %0, t;\n}"
        : "=r"(r)
        : "f"(hi), "f"(lo));
    return r & 255u;
}

// The lean poll: a round loads every pending slot (the same predicated volatile 16-byte loads as the poll below), then
// tests all of them at once (one bit per rank, OR-ed as a tree) and clears them from the pending mask in one step.
// The poll below tests rank after rank, a chain of dependent selects through the mask (twice as long per round at 16
// registers). Same loads, same exit condition, same words left in v[] / v2[] for the rank-order sum; it leaves nothing
// pending. SETB: also poll set B. Taken by the M3_AR_LEAN_POLL build at every world and always by the world 9..16
// kernels.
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
                m2[r] = (v2[r].x != kEmpty && v2[r].y != kEmpty && v2[r].z != kEmpty && v2[r].w != kEmpty)
                    ? (1u << r)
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

struct FinalizeArgs
{
    __nv_bfloat16 const* fc2; // [permuted rows, H] routed-expert FC2 output (null: plain input x)
    int const* perm;          // [M, topk] expanded index -> permuted row, -1 = dropped
    void const* scales;       // [M, topk] routing weights (fp32 or bf16)
    int scale_fp32;
    int topk;
};

// grid = min(M, MAXT) * CLUSTER CTAs, cluster (CLUSTER, 1, 1), THREADS threads.
// OPTS (each bit-identical): 1 residual + norm weight loaded at entry (before the poll); 2 cluster RMS exchange by
// st.async + mbarrier complete_tx instead of cluster.sync; 4 call parity rotated right after the poll; 8 max-smem
// carveout so the next kernel's CTAs co-reside early.
// KMAXW: the most ranks the poll holds in registers (8: up to TP8; 16: world 9..16, one NVLink domain). LEAN:
// lean_poll (the M3_AR_LEAN_POLL build, and always at KMAXW 16, whose kernels poll set A only). WC: the world size
// as a compile-time constant (M3_AR_STRAIGHT's 8 or 4, or AR_STRAIGHT_W16's 16 at KMAXW 16: launched only with that
// world and without set B), 0: the launch's world.
template <int CLUSTER, int THREADS, int MAXT, int OPTS, bool B1, int WC = 0, int KMAXW = 8,
    bool LEAN = (KMAXW > 8) || (M3_AR_LEAN_POLL != 0)>
__global__ void __launch_bounds__(THREADS) mc_allreduce_norm_b1_kernel(__nv_bfloat16 const* __restrict__ x,
    __nv_bfloat16 const* __restrict__ x2, FinalizeArgs fin, int M, int H, __nv_bfloat16 const* __restrict__ residual,
    __nv_bfloat16 const* __restrict__ norm_w, float eps, int* __restrict__ ws_uc, int* __restrict__ ws_mc,
    int* __restrict__ flags, int rank, int world, __nv_bfloat16* __restrict__ out_normed,
    __nv_bfloat16* __restrict__ out_residual, uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int sf_k_tiles,
    int prepushed, uint32_t* __restrict__ out_b1, float const* __restrict__ b1_scale, int b1_qs)
{
#if MINIMAX_M3_KERNELS_ENABLED
    __shared__ float warp_sq[THREADS / 32];
    __shared__ alignas(16) float cluster_sq[CLUSTER];
    __shared__ alignas(8) unsigned long long xbar;
    cg::cluster_group cluster = cg::this_cluster();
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
    int const nw = WC != 0 ? WC : world; // WC: the launch passed world WC (8 or 4; 16 for the straight world-16 call)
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
        uint4 raw;
        if (fin.fc2 != nullptr)
        {
            // MoE finalize: fp32 sum of the routing-weighted top-k expert rows plus the shared expert, rounded once.
            float f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (fin.topk <= kFinMaxTopk)
            {
                // All top-k indices and scales, then every expert-row load in flight at once, then the same in-order
                // FP32 accumulation as the loop below (one memory round trip instead of topk; bit-identical).
                int prow[kFinMaxTopk];
                float sc[kFinMaxTopk];
#pragma unroll
                for (int k = 0; k < kFinMaxTopk; ++k)
                {
                    prow[k] = -1;
                    sc[k] = 0.f;
                    if (k < fin.topk)
                    {
                        int const e = t * fin.topk + k;
                        prow[k] = fin.perm[e];
                        sc[k] = fin.scale_fp32 ? static_cast<float const*>(fin.scales)[e]
                                               : __bfloat162float(static_cast<__nv_bfloat16 const*>(fin.scales)[e]);
                    }
                }
                uint4 rv[kFinMaxTopk];
#pragma unroll
                for (int k = 0; k < kFinMaxTopk; ++k)
                {
                    if (prow[k] >= 0)
                        rv[k] = *reinterpret_cast<uint4 const*>(fin.fc2 + static_cast<int64_t>(prow[k]) * H + c0);
                }
#pragma unroll
                for (int k = 0; k < kFinMaxTopk; ++k)
                {
                    if (prow[k] < 0)
                        continue;
                    __nv_bfloat162 const* h = reinterpret_cast<__nv_bfloat162 const*>(&rv[k]);
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                    {
                        float2 const v = __bfloat1622float2(h[q]);
                        f[2 * q] += v.x * sc[k];
                        f[2 * q + 1] += v.y * sc[k];
                    }
                }
            }
            else
                for (int k = 0; k < fin.topk; ++k)
                {
                    int const e = t * fin.topk + k;
                    int const prow = fin.perm[e];
                    if (prow < 0)
                        continue;
                    float const sc = fin.scale_fp32
                        ? static_cast<float const*>(fin.scales)[e]
                        : __bfloat162float(static_cast<__nv_bfloat16 const*>(fin.scales)[e]);
                    uint4 const rv = *reinterpret_cast<uint4 const*>(fin.fc2 + static_cast<int64_t>(prow) * H + c0);
                    __nv_bfloat162 const* h = reinterpret_cast<__nv_bfloat162 const*>(&rv);
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                    {
                        float2 const v = __bfloat1622float2(h[q]);
                        f[2 * q] += v.x * sc;
                        f[2 * q + 1] += v.y * sc;
                    }
                }
            if (x2 != nullptr)
            {
                // As stock: the routed output is rounded to BF16 first, then the shared expert is added (one more
                // BF16 rounding of the FP32 sum).
                uint4 const rv = *reinterpret_cast<uint4 const*>(x2 + static_cast<int64_t>(t) * H + c0);
                __nv_bfloat162 const* h = reinterpret_cast<__nv_bfloat162 const*>(&rv);
#pragma unroll
                for (int q = 0; q < 4; ++q)
                {
                    float2 const routed = __bfloat1622float2(__floats2bfloat162_rn(f[2 * q], f[2 * q + 1]));
                    float2 const v = __bfloat1622float2(h[q]);
                    f[2 * q] = routed.x + v.x;
                    f[2 * q + 1] = routed.y + v.y;
                }
            }
            __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
            for (int q = 0; q < 4; ++q)
                o[q] = __floats2bfloat162_rn(f[2 * q], f[2 * q + 1]);
        }
        else
        {
            raw = *reinterpret_cast<uint4 const*>(x + static_cast<int64_t>(t) * H + c0);
        }
        if (fin.fc2 == nullptr && x2 != nullptr)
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
        constexpr int kMaxWorld = WC != 0 ? WC : KMAXW;
        int* const p0 = ws_uc + parity * half_words + static_cast<int64_t>(t) * nw * (H / 2) + c0 / 2;
        int4 v[kMaxWorld];
        int4 v2[kMaxWorld];
        // WC: launched only without set B; the world 9..16 kernels have no set B either (prepushed 0..2)
        constexpr bool kSetB = WC == 0 && KMAXW <= 8;
        bool const two = kSetB && prepushed == 3;
        int* const p1 = p0 + 2 * half_words; // set B
        uint32_t pending = (1u << nw) - 1u;
        uint32_t pending2 = two ? pending : 0u;
        long long spins = 0;
        if constexpr (LEAN)
            lean_poll<kMaxWorld, kSetB>(v, v2, p0, p1, H, pending, pending2, spins); // nothing left pending
        while ((pending | pending2) != 0u)
        {
#pragma unroll
            for (int r = 0; r < kMaxWorld; ++r)
            {
                if ((pending >> r) & 1u)
                    v[r] = ld_volatile_v4(p0 + static_cast<int64_t>(r) * (H / 2));
                if ((pending2 >> r) & 1u)
                    v2[r] = ld_volatile_v4(p1 + static_cast<int64_t>(r) * (H / 2));
            }
#pragma unroll
            for (int r = 0; r < kMaxWorld; ++r)
            {
                if (((pending >> r) & 1u) && v[r].x != kEmpty && v[r].y != kEmpty && v[r].z != kEmpty
                    && v[r].w != kEmpty)
                    pending &= ~(1u << r);
                if (((pending2 >> r) & 1u) && v2[r].x != kEmpty && v2[r].y != kEmpty && v2[r].z != kEmpty
                    && v2[r].w != kEmpty)
                    pending2 &= ~(1u << r);
            }
            if (++spins > (1LL << 31))
                __trap();
        }
#pragma unroll
        for (int r = 0; r < kMaxWorld; ++r)
        {
            if (r < nw)
            {
                // WC 8 / 4: re-armed after the outputs (end of the kernel); the world-16 straight instance (WC 16)
                // re-arms here, as the generic kernel
                if constexpr (WC == 0 || KMAXW > 8)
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
#if !M3_AR_ORDER_FIX
    if constexpr ((OPTS & 4) != 0)
    {
        // every CTA (active or not) rotates its call parity once its own poll is done (read only by later grids)
        if (threadIdx.x == 0)
            flags[blockIdx.x] = parity ^ 1;
    }
#endif
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((threadIdx.x & 31) == 0)
        warp_sq[threadIdx.x / 32] = sq;
    __syncthreads();
#if M3_AR_ORDER_FIX
    if constexpr ((OPTS & 4) != 0)
    {
        // every CTA (active or not) rotates its call parity once all of its threads' polls are done (read only by
        // later grids): every local producer of the slot has read this call's parity by now
        if (threadIdx.x == 0)
            flags[blockIdx.x] = parity ^ 1;
    }
#endif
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
            float const out_scale = amax != 0.f ? rcp_approx_ftz(static_cast<float>(code)) : 0.0f;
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
    if constexpr (WC != 0 && KMAXW <= 8)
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


struct ArB1Params
{
    __nv_bfloat16 const* x{nullptr};
    __nv_bfloat16 const* x2{nullptr};
    int32_t numTokens{0};
    int32_t hidden{0};
    __nv_bfloat16 const* residual{nullptr};
    __nv_bfloat16 const* normWeight{nullptr};
    float eps{0.F};
    int32_t* wsUc{nullptr};
    int32_t* wsMc{nullptr};
    int32_t* flags{nullptr};
    int32_t rank{0};
    int32_t world{0};
    __nv_bfloat16* outNormed{nullptr};
    __nv_bfloat16* outResidual{nullptr};
    int32_t prepushed{0};
    uint32_t* outB1{nullptr};
    float const* b1Scale{nullptr};
    int32_t b1Qs{0};
#if M3_AR_ORDER_FIX
    uint8_t* outQ{nullptr};
    uint8_t* outSf{nullptr};
#endif
};

template <int CLUSTER, int THREADS, int MAXT, int OPTS, bool B1, int KMAXW = 8>
void launch(ArB1Params const& p, bool pdl, cudaStream_t stream, bool straight16 = false)
{
    int const M = p.numTokens, H = p.hidden;
    TORCH_CHECK(H % (CLUSTER * 8) == 0 && H / CLUSTER / 8 <= THREADS, "unsupported hidden size ", H);
    TORCH_CHECK(M >= 1 && M <= MAXT, M, " tokens do not fit the ", MAXT, "-token bucket");
    TORCH_CHECK(p.world >= 1 && p.world <= KMAXW, "world ", p.world, " exceeds the kernel's ", KMAXW);
    TORCH_CHECK(KMAXW <= 8 || p.prepushed != 3, "the world 9..16 build has no set B (prepushed 3)");
    auto configure = [](auto kernel)
    {
        bool ok = CLUSTER <= 8
            || cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess;
        if ((OPTS & 8) != 0)
            ok = ok
                && cudaFuncSetAttribute(
                       kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared)
                    == cudaSuccess;
        if (!ok)
            cudaGetLastError();
        return ok;
    };
#if M3_AR_STRAIGHT
    // the straight-line instances (WC 8 and 4): the 8-rank build only, calls without set B
    constexpr int kW8 = KMAXW <= 8 ? 8 : 0;
    constexpr int kW4 = KMAXW <= 8 ? 4 : 0;
    bool const straight = KMAXW <= 8 && p.prepushed != 3;
    auto kernel = (straight && p.world == 8) ? mc_allreduce_norm_b1_kernel<CLUSTER, THREADS, MAXT, OPTS, B1, kW8, KMAXW>
        : (straight && p.world == 4)         ? mc_allreduce_norm_b1_kernel<CLUSTER, THREADS, MAXT, OPTS, B1, kW4, KMAXW>
                                             : mc_allreduce_norm_b1_kernel<CLUSTER, THREADS, MAXT, OPTS, B1, 0, KMAXW>;
    static bool const configured = configure(mc_allreduce_norm_b1_kernel<CLUSTER, THREADS, MAXT, OPTS, B1, 0, KMAXW>)
        && configure(mc_allreduce_norm_b1_kernel<CLUSTER, THREADS, MAXT, OPTS, B1, kW8, KMAXW>)
        && configure(mc_allreduce_norm_b1_kernel<CLUSTER, THREADS, MAXT, OPTS, B1, kW4, KMAXW>);
#else
    auto kernel = mc_allreduce_norm_b1_kernel<CLUSTER, THREADS, MAXT, OPTS, B1, 0, KMAXW>;
    static bool const configured = configure(kernel);
#endif
    if constexpr (KMAXW > 8)
    {
        // option bit 16 (AR_STRAIGHT_W16): the straight-line instance at a compile-time world of KMAXW (16)
        if (straight16)
        {
            TORCH_CHECK(p.world == KMAXW && p.prepushed != 3, "the straight world-16 instance takes world ", KMAXW,
                " without set B, not world ", p.world, " prepushed ", p.prepushed);
            kernel = mc_allreduce_norm_b1_kernel<CLUSTER, THREADS, MAXT, OPTS, B1, KMAXW, KMAXW>;
            static bool const configured16 = configure(kernel);
            TORCH_CHECK(configured16, "cluster size not supported");
        }
    }
    TORCH_CHECK(configured, "cluster size not supported");
    FinalizeArgs const fin{nullptr, nullptr, nullptr, 0, 0};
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
#if M3_AR_ORDER_FIX
    cudaError_t const err = cudaLaunchKernelEx(&cfg, kernel, p.x, p.x2, fin, M, H, p.residual, p.normWeight, p.eps,
        p.wsUc, p.wsMc, p.flags, p.rank, p.world, p.outNormed, p.outResidual, p.outQ, p.outSf, (H / 32 + 3) / 4,
        p.prepushed, p.outB1, p.b1Scale, p.b1Qs);
#else
    cudaError_t const err = cudaLaunchKernelEx(&cfg, kernel, p.x, p.x2, fin, M, H, p.residual, p.normWeight, p.eps,
        p.wsUc, p.wsMc, p.flags, p.rank, p.world, p.outNormed, p.outResidual, static_cast<uint8_t*>(nullptr),
        static_cast<uint8_t*>(nullptr), (H / 32 + 3) / 4, p.prepushed, p.outB1, p.b1Scale, p.b1Qs);
#endif
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TORCH_CHECK(false, "minimax_m3_mc_allreduce_norm_b1 launch: ", cudaGetErrorString(err));
    }
}

constexpr int kCluster = 8;
constexpr int kThreads = 128;

} // namespace

//! The built-in minimax_m3_mc_allreduce_norm without the finalize and MXFP8 modes, plus (b1) the NVFP4 image of the
//! normed rows m3_moe copies into its resident B tiles: int32 words, the S1 = H / 1024 stage tiles of N1 = 4 b1_qs
//! columns (swizzled as m3_moe's _b1_addr), then the [M_MAX][H / 16] E4M3 scale bytes; b1_scale: the layer's
//! fc31_input_scale (f32 [1]). Returns [normed, updated residual].
#if M3_AR_ORDER_FIX
//! The ordered build: as below, plus `quant` (also return the MXFP8 copy of the normed rows, E4M3 [M, H] and the
//! swizzled UE8M0 scales, as the built-in op's quant: [normed, updated residual, E4M3 rows, scale bytes]).
std::vector<torch::Tensor> minimax_m3_mc_allreduce_norm_ordered(torch::Tensor const& x,
    std::optional<torch::Tensor> const& x2, torch::Tensor const& residual, torch::Tensor const& normWeight, double eps,
    torch::Tensor& wsUc, int64_t wsMcPtr, torch::Tensor& flags, int64_t rank, int64_t world, int64_t cluster,
    bool pdl, int64_t maxt, int64_t prepushed, int64_t opts, std::optional<torch::Tensor> const& b1,
    std::optional<torch::Tensor> const& b1Scale, int64_t b1Qs, bool quant)
#else
std::vector<torch::Tensor> minimax_m3_mc_allreduce_norm_b1(torch::Tensor const& x,
    std::optional<torch::Tensor> const& x2, torch::Tensor const& residual, torch::Tensor const& normWeight, double eps,
    torch::Tensor& wsUc, int64_t wsMcPtr, torch::Tensor& flags, int64_t rank, int64_t world, int64_t cluster,
    bool pdl, int64_t maxt, int64_t prepushed, int64_t opts, std::optional<torch::Tensor> const& b1,
    std::optional<torch::Tensor> const& b1Scale, int64_t b1Qs)
#endif
{
    TORCH_CHECK(cluster == kCluster, "minimax_m3_mc_allreduce_norm_b1: only cluster 8 is built, got ", cluster);
    TORCH_CHECK(world >= 1 && world <= 16 && rank >= 0 && rank < world, "invalid rank ", rank, " / world ", world);
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2,
        "x must be a contiguous 2-D bf16 CUDA tensor");
    TORCH_CHECK(residual.dim() == 2 && residual.size(0) >= 1 && residual.size(0) <= std::min<int64_t>(48, maxt)
            && residual.scalar_type() == at::kBFloat16 && residual.is_contiguous() && residual.sizes() == x.sizes(),
        "residual must be a contiguous bf16 tensor shaped like x, 1..min(48, bucket) rows");
    TORCH_CHECK(
        normWeight.scalar_type() == at::kBFloat16 && normWeight.numel() == residual.size(1), "norm_w must be bf16 [H]");
    TORCH_CHECK(wsUc.scalar_type() == at::kInt && wsUc.is_cuda(), "ws_uc must be an int32 CUDA tensor");
    TORCH_CHECK(flags.scalar_type() == at::kInt && flags.is_contiguous() && flags.numel() >= maxt * kCluster,
        "flags must be a contiguous int32 tensor of at least bucket * 8 counters");
    int64_t const m = residual.size(0), h = residual.size(1);
    ArB1Params p;
    if (x2.has_value())
    {
        TORCH_CHECK(x2->scalar_type() == at::kBFloat16 && x2->is_contiguous() && x2->sizes() == residual.sizes(),
            "x2 must be a contiguous bf16 tensor shaped like residual");
        p.x2 = reinterpret_cast<__nv_bfloat16 const*>(x2->data_ptr());
    }
    if (b1.has_value())
    {
        TORCH_CHECK(b1Scale.has_value() && b1Scale->scalar_type() == at::kFloat && b1Scale->numel() == 1
                && b1Scale->is_cuda(),
            "b1_scale must be an f32 [1] CUDA tensor");
        TORCH_CHECK(h % 1024 == 0 && m <= 8 && (b1Qs == 4 || b1Qs == 8) && m <= b1Qs, "b1: unsupported shape");
        int64_t const words = ((h / 1024) * 4 * b1Qs * 128 + m * (h / 16)) / 4;
        TORCH_CHECK(b1->scalar_type() == at::kInt && b1->is_contiguous() && b1->numel() >= words,
            "b1 must be a contiguous int32 tensor of at least ", words, " words");
        p.outB1 = reinterpret_cast<uint32_t*>(b1->data_ptr<int32_t>());
        p.b1Scale = b1Scale->data_ptr<float>();
        p.b1Qs = static_cast<int32_t>(b1Qs);
    }
    c10::cuda::CUDAGuard const deviceGuard{residual.device()};
    auto outNormed = torch::empty_like(residual);
    auto outResidual = torch::empty_like(residual);
#if M3_AR_ORDER_FIX
    TORCH_CHECK(!quant || h % 128 == 0, "MXFP8 output needs H % 128 == 0");
    auto outQ = quant ? torch::empty({m, h}, residual.options().dtype(at::kFloat8_e4m3fn)) : torch::Tensor();
    auto outSf = quant ? torch::empty({(m + 127) / 128 * 128 * (h / 32)}, residual.options().dtype(at::kByte))
                       : torch::Tensor();
    p.outQ = quant ? reinterpret_cast<uint8_t*>(outQ.data_ptr()) : nullptr;
    p.outSf = quant ? outSf.data_ptr<uint8_t>() : nullptr;
#endif
    p.x = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr());
    p.numTokens = static_cast<int32_t>(m);
    p.hidden = static_cast<int32_t>(h);
    p.residual = reinterpret_cast<__nv_bfloat16 const*>(residual.data_ptr());
    p.normWeight = reinterpret_cast<__nv_bfloat16 const*>(normWeight.data_ptr());
    p.eps = static_cast<float>(eps);
    p.wsUc = wsUc.data_ptr<int32_t>();
    p.wsMc = reinterpret_cast<int32_t*>(wsMcPtr);
    p.flags = flags.data_ptr<int32_t>();
    p.rank = static_cast<int32_t>(rank);
    p.world = static_cast<int32_t>(world);
    p.outNormed = reinterpret_cast<__nv_bfloat16*>(outNormed.data_ptr());
    p.outResidual = reinterpret_cast<__nv_bfloat16*>(outResidual.data_ptr());
    p.prepushed = static_cast<int32_t>(prepushed);
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream(residual.get_device());
    bool const b1On = p.outB1 != nullptr;
    bool const straight16 = (opts & 16) != 0; // AR_STRAIGHT_W16: world-16 calls only
    TORCH_CHECK(!straight16 || world == 16, "option bit 16 (straight world-16 instance) at world ", world);
    if (world > 8)
    {
        // World 9..16 (one NVLink domain, e.g. TP16 on 4 GB300 trays): the 8-token bucket only, 16 poll registers,
        // the lean poll (set A only: prepushed 0..2).
        int64_t const o = opts & ~int64_t{16};
        if (maxt == 8 && o == 7)
            b1On ? launch<kCluster, kThreads, 8, 7, true, 16>(p, pdl, stream, straight16)
                 : launch<kCluster, kThreads, 8, 7, false, 16>(p, pdl, stream, straight16);
        else if (maxt == 8 && o == 15)
            b1On ? launch<kCluster, kThreads, 8, 15, true, 16>(p, pdl, stream, straight16)
                 : launch<kCluster, kThreads, 8, 15, false, 16>(p, pdl, stream, straight16);
        else
            TORCH_CHECK(false, "minimax_m3_mc_allreduce_norm_b1: world ", world, " is built for the 8-token bucket only");
    }
    else if (maxt == 8 && opts == 7)
        b1On ? launch<kCluster, kThreads, 8, 7, true>(p, pdl, stream) : launch<kCluster, kThreads, 8, 7, false>(p, pdl, stream);
    else if (maxt == 8 && opts == 15)
        b1On ? launch<kCluster, kThreads, 8, 15, true>(p, pdl, stream)
             : launch<kCluster, kThreads, 8, 15, false>(p, pdl, stream);
    else if (maxt == 16 && opts == 15)
        b1On ? launch<kCluster, kThreads, 16, 15, true>(p, pdl, stream)
             : launch<kCluster, kThreads, 16, 15, false>(p, pdl, stream);
    else if (maxt == 48 && opts == 15)
        b1On ? launch<kCluster, kThreads, 48, 15, true>(p, pdl, stream)
             : launch<kCluster, kThreads, 48, 15, false>(p, pdl, stream);
    else
        TORCH_CHECK(false, "minimax_m3_mc_allreduce_norm_b1: unsupported (bucket ", maxt, ", opts ", opts, ")");
#if M3_AR_ORDER_FIX
    if (quant)
        return {outNormed, outResidual, outQ, outSf};
#endif
    return {outNormed, outResidual};
}

#if M3_AR_ORDER_FIX
TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "minimax_m3_mc_allreduce_norm_ordered(Tensor x, Tensor? x2, Tensor residual, Tensor norm_w, float eps, "
        "Tensor(a!) ws_uc, int ws_mc_ptr, Tensor(b!) flags, int rank, int world, int cluster, bool pdl, int maxt, "
        "int prepushed, int opts, Tensor(c!)? b1, Tensor? b1_scale, int b1_qs, bool quant) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("minimax_m3_mc_allreduce_norm_ordered", &minimax_m3_mc_allreduce_norm_ordered);
}
#else
TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "minimax_m3_mc_allreduce_norm_b1(Tensor x, Tensor? x2, Tensor residual, Tensor norm_w, float eps, "
        "Tensor(a!) ws_uc, int ws_mc_ptr, Tensor(b!) flags, int rank, int world, int cluster, bool pdl, int maxt, "
        "int prepushed, int opts, Tensor(c!)? b1, Tensor? b1_scale, int b1_qs) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("minimax_m3_mc_allreduce_norm_b1", &minimax_m3_mc_allreduce_norm_b1);
}
#endif
"""  # noqa: E501

_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {}


def load(strict: bool = False) -> bool:
    """Compile (once per process; a matching build is reused) and register the op; whether it is available
    (``strict``: raise the build error instead). Must run outside CUDA-graph capture. With AR2_ORDER_FIX the ordered
    build (``M3_AR_ORDER_FIX``) is the one built, and it serves the b1 entry as well. With AR_LEAN_POLL that build is
    compiled with ``M3_AR_LEAN_POLL`` (its own extension name)."""
    with _LOCK:
        if "ok" in _STATE:
            return bool(_STATE["ok"])
        op_name = _ORDERED_OP_NAME
        what = "AR2_ORDER_FIX boundary all-reduce"
        what += " (AR_LEAN_POLL: lean poll)"
        what += " (AR_STRAIGHT_EPILOGUE: world-8 calls without set B run the straight-line build)"
        what += " (AR_STRAIGHT_W16: world-16 calls run the straight-line world-16 instance)"
        if hasattr(torch.ops.trtllm, op_name):
            _STATE["ok"] = True
            return True
        started = time.time()
        try:
            from torch.utils.cpp_extension import load_inline

            load_inline(
                name=("m31_tp8_mc_allreduce_norm_ordered") + ("_lean") + ("_straight"),
                cpp_sources="",
                cuda_sources=_CUDA_SRC,
                extra_cuda_cflags=[
                    "-O3",
                    "-std=c++20",
                    "-gencode=arch=compute_103a,code=sm_103a",
                    "-gencode=arch=compute_100a,code=sm_100a",
                ]
                + (["-DM3_AR_ORDER_FIX=1"])
                + (["-DM3_AR_LEAN_POLL=1"])
                + (["-DM3_AR_STRAIGHT=1"]),
                is_python_module=False,
                verbose=False,
            )
            ok = hasattr(torch.ops.trtllm, op_name)
        except (
            Exception
        ) as exc:  # compile or load failure: the caller keeps the built-in boundary + in-engine B1
            if strict:
                raise
            logger.warning(f"[M3 dispatch] {what}: JIT build failed: {exc}")
            ok = False
        _STATE["ok"] = ok
        if ok:
            logger.info(f"[M3 dispatch] {what}: JIT kernel ready in {time.time() - started:.1f}s")
        return ok


def b1_qs(m: int) -> int:
    """m3_moe's QS = N1 / 4 for an m-row build (N1 = 16 up to 4 rows, else 32)."""
    return 4 if m <= 4 else 8


def m3_mc_allreduce_norm_b1(
    x,
    residual,
    norm_weight,
    eps,
    workspace,
    b1: Optional[torch.Tensor],
    b1_scale: Optional[torch.Tensor],
    use_pdl=False,
    cluster=8,
    prepushed=0,
):
    """``m3_mc_allreduce.m3_mc_allreduce_norm`` (no second addend, no MXFP8 copy) that, given ``b1`` (int32, at least
    ``image_words(M)``) and ``b1_scale`` (the MoE layer's fc31_input_scale, f32 [1]), also writes the NVFP4 image of
    the normed rows into ``b1``. Returns (normed, updated_residual), or None where the built-in op would (the same on
    every rank: operands and collectively created workspace state only) or before ``load()`` succeeded."""
    if not _STATE.get("ok"):
        return None
    workspace = m3_mc_allreduce._bucket(workspace, x.shape[0])
    if workspace is None:
        return None
    if (
        x.dim() != 2
        or x.shape[0] > m3_mc_allreduce.MAX_TOKENS
        or x.dtype != torch.bfloat16
        or x.shape[1] != workspace.hidden
        or not x.is_contiguous()
        or not residual.is_contiguous()
    ):
        return None
    flags = workspace.flags_for(cluster)
    if flags is None:
        return None
    opts = m3_mc_allreduce._ar_opts(x.shape[0], workspace.max_tokens)
    opts |= 8
    if not _AR1_CARVEOUT_LOGGED:
        _AR1_CARVEOUT_LOGGED.append(True)
        logger.info(
            f"[M3 dispatch] AR1_MAX_CARVEOUT: the attention boundary all-reduce prefers the maximum shared-memory "
            f"carveout (rows={x.shape[0]}, opts {opts})"
        )
    args = (
        x,
        None,
        residual,
        norm_weight,
        float(eps),
        workspace.uc,
        workspace.mc.data_ptr(),
        flags,
        workspace.rank,
        workspace.world_size,
        cluster,
        use_pdl,
        workspace.max_tokens,
        int(prepushed),
        opts,
        b1,
        b1_scale,
        b1_qs(x.shape[0]),
    )
    outs = torch.ops.trtllm.minimax_m3_mc_allreduce_norm_ordered(*args, False)
    return outs[0], outs[1]


def m3_mc_allreduce_norm_ordered(
    x,
    residual,
    norm_weight,
    eps,
    workspace,
    use_pdl=False,
    cluster=8,
    x2=None,
    quant=False,
    prepushed=0,
):
    """``m3_mc_allreduce.m3_mc_allreduce_norm`` on the ordered build (AR2_ORDER_FIX): the same operands, outputs
    (bit for bit), MXFP8 publication and None cases (the same on every rank), or None before ``load()`` built it."""
    if not (_STATE.get("ok")):
        return None
    workspace = m3_mc_allreduce._bucket(workspace, x.shape[0])
    if workspace is None:
        return None
    if (
        x.dim() != 2
        or x.shape[0] > m3_mc_allreduce.MAX_TOKENS
        or x.dtype != torch.bfloat16
        or x.shape[1] != workspace.hidden
        or not x.is_contiguous()
        or not residual.is_contiguous()
        or (x2 is not None and (not x2.is_contiguous() or x2.shape != x.shape))
    ):
        return None
    flags = workspace.flags_for(cluster)
    if flags is None:
        return None
    opts = m3_mc_allreduce._ar_opts(x.shape[0], workspace.max_tokens)
    if workspace.world_size == 16 and workspace.max_tokens == 8 and int(prepushed) != 3:
        opts |= _OPT_STRAIGHT_W16
        if not _STRAIGHT_W16_LOGGED:
            _STRAIGHT_W16_LOGGED.append(True)
            logger.info(
                f"[M3 dispatch] AR_STRAIGHT_W16: world-16 boundary all-reduce calls run the straight-line world-16 "
                f"instance (rows={x.shape[0]}, opts {opts})"
            )
    outs = torch.ops.trtllm.minimax_m3_mc_allreduce_norm_ordered(
        x,
        x2,
        residual,
        norm_weight,
        float(eps),
        workspace.uc,
        workspace.mc.data_ptr(),
        flags,
        workspace.rank,
        workspace.world_size,
        cluster,
        use_pdl,
        workspace.max_tokens,
        int(prepushed),
        opts,
        None,
        None,
        0,
        bool(quant and x.shape[1] % 128 == 0),
    )
    if len(outs) == 4:
        from ..m3_prequant import SLOT

        SLOT.publish(outs[0], outs[2], outs[3])
    return outs[0], outs[1]


def loaded() -> bool:
    """Whether ``load()`` built and registered the op in this process."""
    return bool(_STATE.get("ok"))
