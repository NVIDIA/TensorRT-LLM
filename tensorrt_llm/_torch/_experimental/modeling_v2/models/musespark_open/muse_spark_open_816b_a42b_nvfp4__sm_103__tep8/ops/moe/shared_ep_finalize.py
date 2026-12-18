# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused expert finalize + reduction of the shared expert-parallel MoE (``shared_ep``), sparse-source two-shot.

Under ``shared_ep`` the MoE of ``d`` attention groups of ``G`` ranks (``G`` 4, 8 or 16) is one expert-parallel group
of ``N = G * d`` ranks (``ops/moe/shared_ep_assign``): every rank runs its placed experts for the rows of all ``d``
groups, so a token's output is the sum of the partials of up to ``N`` ranks, and only the token's own group (its
``G`` ranks) needs it. This
entry computes each rank's partial with ``finalize_allreduce_transport``'s arithmetic and moves the partials as a
column two-shot whose sources are only the ranks that hold one of the token's slots:

* **Partial** (the built-in's statements on its thread map: a cluster of 8 CTAs x 64 threads per token, one 16-byte
  column vector of all 8 slots per thread): per slot the thread's sum of squares of ``x * (1 + gamma)`` in word
  order, the warp's butterfly sum, the 16 warp sums of the token added from +0 in warp order (the built-in TP8 kernel's
  order above 16 tokens, ``flat``); ``scale = w * rsqrt(sum / 4096 + eps)`` (zero for a slot that is not this
  rank's); the slots accumulated in slot order from +0; the partial rounded to BF16 (RN) with -0 cleared.
* **Reduce-scatter to column owners.** The owner of a token's column vector ``v`` (8 BF16, ``v`` = 64 CTA + thread on
  the cluster map) is rank ``v G / 512`` of the token's group: its ``4096 / G`` columns (``G`` 8: CTA ``c``'s 512-column
  slice, rank ``c``; ``G`` 4: CTAs ``2 q``, ``2 q + 1``; ``G`` 16: one warp of a CTA). The owner map moves no
  arithmetic: every column's sum is the same for every ``G``. A rank that holds a slot of the token stores its partial
  slice into its slab of the owner's reduce-scatter area (unicast ``st.relaxed.sys``); a rank without one stores
  nothing.
* **Owner sum.** The owner polls the slabs of exactly the token's source ranks (``srcmask``: bit ``q`` when rank ``q``
  holds a slot of the token; every rank derives it from the step's placement, so it has at most 8 bits) and adds every
  source's partial in rank order in FP32 from +0, rounds once to BF16 with -0 cleared: the built-in sum over the ``N``
  partials, bit for bit (a rank without a slot contributes +0, which the sum does not need). The owner keeps at most 8
  sources in registers (``__fns`` of the mask), so a mask with more bits is out of contract.
* **Gather.** The owner multicasts its summed slice to its group; the group's other ranks poll it.

The other groups' tokens run on a work list: ``min((d - 1) * max_tokens, other_clusters)`` clusters (default
``max(64, (d - 1) * max_tokens / 3)``) stride over them, skip a token without a slot here by its source-mask bit, and
compute and store the partial of one with a slot (the grid is ``others + max_tokens`` clusters, not one per token of
the call).

Protocol (Lamport, sentinel word ``0x80000000``; no published word equals it, -0 halves are cleared). Each rank owns a
reduce-scatter area ``[2 buffers][N sources][max_tokens][4096]`` BF16 (a fabric allocation every domain rank maps) and
a gather area ``[2][max_tokens][4096]`` BF16 (a multicast allocation of its group). One writer and one reader per slot
per call; the reader writes the sentinel back before its grid completes. The call's buffer is the parity of a
free-running per-rank counter every call advances by exactly ``GRID_STEP`` (``finalize_allreduce_transport``'s
``red`` arrival): a rank writes buffer ``b`` of call ``n + 2`` only after its call ``n + 1`` completed, which needed
every source's call-``n + 1`` publication, made after that source's call ``n`` (resets included) completed.
Progress: publish before poll; the work-list clusters (which never wait on another rank) are dispatched first, then
the own tokens in token order on every rank, so the lowest unfinished token's clusters are resident everywhere.

Token layout of a call: group-major, ``max_tokens`` rows per group (the group's rows first, padding after: padded rows
have no slot anywhere and an empty source mask, so nothing is published or read for them). ``out`` is the own group's
``[max_tokens, 4096]`` BF16 result (padded rows unspecified).
"""

from __future__ import annotations

import ctypes
import os
from typing import Optional

import torch

from tensorrt_llm._utils import prefer_pinned

from ..comm.shared_ep_domain import GROUP, GROUP_SIZES

HIDDEN = 4096
TOP_K = 8
SENTINEL = 0x80000000
MAX_TOKENS = 128
#: Work-list clusters for the other groups' tokens (per call: (d - 1) * max_tokens tokens, a few with a slot here):
#: at least this many, a third of those tokens above (in-situ optimum on 16 and 32 ranks, 8..128 tokens per group).
OTHER_CLUSTERS = 64

SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
#define H 4096
#define SENT 0x80000000u
#define GUARD (1 << 26)
#ifndef PDL_ENTRY
#define PDL_ENTRY 0
#endif
#ifndef GROUP
#define GROUP 8
#endif
#define TOP_K 8
// The group rank owning column vector v (0..511) of a token: its 4096 / GROUP columns.
#define OWNER_OF(v) (((v) * GROUP) >> 9)

__device__ __forceinline__ void ldsys4(const char* p, u32* w) {
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "l"(p) : "memory");
}
__device__ __forceinline__ void ldrow4(const char* p, u32* w) {
  asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "l"(p) : "memory");
}
__device__ __forceinline__ void st4(char* p, u32 a, u32 b, u32 c, u32 d) {
  asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void stsys4(char* p, u32 a, u32 b, u32 c, u32 d) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d)
               : "memory");
}
__device__ __forceinline__ float bflo(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bfhi(u32 w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ u32 pack(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ u32 publishable(u32 w) {
  if ((w & 0xffffu) == 0x8000u) w &= 0xffff0000u;
  if ((w >> 16) == 0x8000u) w &= 0x0000ffffu;
  return w;
}
__device__ __forceinline__ float rsq(float x) {
  float r;
#if RSQRT_FTZ
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
#else
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
#endif
  return r;
}
__device__ __forceinline__ float warp_sum(float v) {
#if WRED_DESC
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
#else
  for (int o = 1; o < 32; o <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
#endif
  return v;
}
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ float ld_cluster_f32(const float* local, u32 cta) {
  u64 la64;
  u32 ra;
  asm("cvta.to.shared.u64 %0, %1;" : "=l"(la64) : "l"(local));
  float v;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((u32)la64), "r"(cta));
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(ra) : "memory");
  return v;
}

// This rank's BF16 partial of token row tok on the thread's column vector v (the built-in finalize's statements on
// its cluster-of-8 x 64-thread map). Cluster-uniform; leaves one cluster barrier phase open (cl_arrive done): the
// caller completes it (cl_wait) before wsum is written again or the CTA exits.
__device__ __forceinline__ void partial(const u16* __restrict__ gemm, long long row_stride, int rows,
                                        const int* __restrict__ indices, const float* __restrict__ weights,
                                        const u16* __restrict__ norm, float eps, int tok, int v, int i,
                                        float (*wsum)[8], float* tot, u32* w) {
  u32 xw[8][4];
  int idx[8];
  float wt[8];
  for (int k = 0; k < 8; ++k) {
    idx[k] = indices[tok * 8 + k];
    wt[k] = weights[tok * 8 + k];
    const bool valid = idx[k] >= 0 && idx[k] < rows;
    xw[k][0] = xw[k][1] = xw[k][2] = xw[k][3] = 0u;
    if (valid) ldrow4((const char*)(gemm + (long long)idx[k] * row_stride + v * 8), xw[k]);
  }
  float gv[8];
  {
    u32 nw[4];
    ldrow4((const char*)(norm + v * 8), nw);
    for (int m = 0; m < 4; ++m) {
      gv[2 * m] = __fadd_rn(bflo(nw[m]), 1.f);
      gv[2 * m + 1] = __fadd_rn(bfhi(nw[m]), 1.f);
    }
  }
  for (int k = 0; k < 8; ++k) {
    float s = 0.f;
    for (int m = 0; m < 4; ++m) {
      const float a = __fmul_rn(bflo(xw[k][m]), gv[2 * m]);
      const float b = __fmul_rn(bfhi(xw[k][m]), gv[2 * m + 1]);
#if FMA_SS
      s = __fmaf_rn(b, b, __fmaf_rn(a, a, s));
#else
      s = __fadd_rn(__fadd_rn(s, __fmul_rn(a, a)), __fmul_rn(b, b));
#endif
    }
    s = warp_sum(s);
    if ((i & 31) == 0) wsum[i >> 5][k] = s;
  }
  __syncthreads();
  cl_arrive();
  cl_wait();
  if (i < 8) {
    // the 16 warp sums of the token from +0 in warp order (CTA-major): the built-in flat order
    float t = 0.f;
    for (u32 q = 0; q < 8; ++q) {
      t = __fadd_rn(t, ld_cluster_f32(&wsum[0][i], q));
      t = __fadd_rn(t, ld_cluster_f32(&wsum[1][i], q));
    }
    tot[i] = t;
  }
  cl_arrive();
  __syncthreads();
  float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < 8; ++k) {
    const bool valid = idx[k] >= 0 && idx[k] < rows;
    const float sc = valid ? __fmul_rn(wt[k], rsq(__fadd_rn(__fdiv_rn(tot[k], 4096.f), eps))) : 0.f;
    for (int m = 0; m < 4; ++m) {
#if FMA_ACC
      p[2 * m] = __fmaf_rn(sc, __fmul_rn(bflo(xw[k][m]), gv[2 * m]), p[2 * m]);
      p[2 * m + 1] = __fmaf_rn(sc, __fmul_rn(bfhi(xw[k][m]), gv[2 * m + 1]), p[2 * m + 1]);
#else
      p[2 * m] = __fadd_rn(p[2 * m], __fmul_rn(sc, __fmul_rn(bflo(xw[k][m]), gv[2 * m])));
      p[2 * m + 1] = __fadd_rn(p[2 * m + 1], __fmul_rn(sc, __fmul_rn(bfhi(xw[k][m]), gv[2 * m + 1])));
#endif
    }
  }
  for (int m = 0; m < 4; ++m) w[m] = publishable(pack(p[2 * m], p[2 * m + 1]));
}

// Grid: ``others`` work-list clusters, then one cluster per own-group token (``max_tokens``), 8 CTAs x 64 threads each.
extern "C" __global__ void __launch_bounds__(64)
shared_ep_finalize(const u16* __restrict__ gemm, long long row_stride, int rows, const int* __restrict__ indices,
                   const float* __restrict__ weights, const u16* __restrict__ norm, float eps, u16* out,
                   const u64* rs_peers, char* rs_local, char* ag_mc, char* ag_local, const u32* srcmask,
                   u32* counter, int* err, int N, int D, int g, int gr, int max_tokens, int grid_shift, int others) {
  const int c = blockIdx.x & 7, j = blockIdx.x >> 3, i = threadIdx.x;
  const int v = c * 64 + i;           // column vector (8 BF16) of this thread
  const int me = g * GROUP + gr;
  __shared__ int parity;
  __shared__ float wsum[2][8];
  __shared__ float tot[8];
  if (i == 0) {
    const u32 cnt = *(volatile u32*)counter;
    parity = (int)((cnt >> grid_shift) & 1u);
    const u32 amount = (blockIdx.x == 0) ? ((1u << grid_shift) + 1u - gridDim.x) : 1u;
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(counter), "r"(amount) : "memory");
  }
  const size_t TB = (size_t)H * 2, vb = (size_t)v * 16;
#define RSOFF(src, tl_) (((size_t)(buf * NS + (src)) * max_tokens + (tl_)) * TB + vb)
#define AGOFF(tl_) (((size_t)buf * max_tokens + (tl_)) * TB + vb)
  if (j < others) {
    // The other groups' tokens, strided over the work-list clusters: a token with a slot here gets this rank's
    // partial, stored into the column owners' reduce-scatter slabs; the others are skipped.
    const int nother = (D - 1) * max_tokens;
    bool open = false;
    int buf = -1;
    for (int jj = j; jj < nother; jj += others) {
      const int og = jj / max_tokens, tl = jj % max_tokens;
      const int tg = og < g ? og : og + 1;
      const int tok = tg * max_tokens + tl;
      if (!((srcmask[tok] >> me) & 1u)) continue;
      if (open) cl_wait();
      if (buf < 0) {
        __syncthreads();
        buf = parity;
      }
      u32 w[4];
      partial(gemm, row_stride, rows, indices, weights, norm, eps, tok, v, i, wsum, tot, w);
      open = true;
      stsys4((char*)rs_peers[tg * GROUP + OWNER_OF(v)] + RSOFF(me, tl), w[0], w[1], w[2], w[3]);
    }
    if (open) cl_wait();
    return;
  }
  const int tl = j - others;
  const int tok = g * max_tokens + tl;  // row of the call: the own group's tokens
  const u32 mask = srcmask[tok];
  const bool has = (mask >> me) & 1u;
  if (mask == 0u) {
    // a padded row: no slot anywhere, nothing to publish or read; its output is zero (VALID_ROWS pads rows inside
    // the step's rows, which the caller returns)
    *reinterpret_cast<uint4*>(out + (size_t)tl * H + v * 8) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  __syncthreads();
  const int buf = parity;
  u32 w[4] = {0u, 0u, 0u, 0u};
  if (has) partial(gemm, row_stride, rows, indices, weights, norm, eps, tok, v, i, wsum, tot, w);
  const int owner = g * GROUP + OWNER_OF(v);
  const bool is_owner = OWNER_OF(v) == gr;  // CTA-uniform for GROUP <= 8, warp-uniform at 16
  if (has && !is_owner) stsys4((char*)rs_peers[owner] + RSOFF(me, tl), w[0], w[1], w[2], w[3]);
  if (is_owner) {
    // the token's sources in rank order (a token's 8 slots sit on at most 8 ranks): their partials, this rank's own
    // from registers, the others polled from their slabs
    const int nsrc = __popc(mask);  // <= TOP_K
    int src[TOP_K];
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) src[k] = k < nsrc ? (int)__fns(mask, 0u, k + 1) : 0;  // the (k+1)-th set bit
    u32 val[TOP_K][4];
    u32 stale = 0;
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
      val[k][0] = w[0]; val[k][1] = w[1]; val[k][2] = w[2]; val[k][3] = w[3];
      if (k < nsrc && src[k] != me) stale |= 1u << k;
    }
    int it = 0;
    while (stale) {
      const u32 polled = stale;
#pragma unroll
      for (int k = 0; k < TOP_K; ++k)
        if ((polled >> k) & 1u) ldsys4(rs_local + RSOFF(src[k], tl), val[k]);
      u32 ns = 0;
#pragma unroll
      for (int k = 0; k < TOP_K; ++k)
        if ((polled >> k) & 1u)
          if (val[k][0] == SENT || val[k][1] == SENT || val[k][2] == SENT || val[k][3] == SENT) ns |= 1u << k;
      stale = ns;
      if (++it > GUARD) {
        atomicOr(err, 1);
        break;
      }
    }
#pragma unroll
    for (int k = 0; k < TOP_K; ++k)
      if (k < nsrc && src[k] != me) st4(rs_local + RSOFF(src[k], tl), SENT, SENT, SENT, SENT);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
      if (k >= nsrc) break;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        acc[2 * m] = __fadd_rn(acc[2 * m], bflo(val[k][m]));
        acc[2 * m + 1] = __fadd_rn(acc[2 * m + 1], bfhi(val[k][m]));
      }
    }
    const u32 o0 = publishable(pack(acc[0], acc[1])), o1 = publishable(pack(acc[2], acc[3]));
    const u32 o2 = publishable(pack(acc[4], acc[5])), o3 = publishable(pack(acc[6], acc[7]));
    st4(ag_mc + AGOFF(tl), o0, o1, o2, o3);
    uint4 o;
    o.x = o0; o.y = o1; o.z = o2; o.w = o3;
    *reinterpret_cast<uint4*>(out + (size_t)tl * H + v * 8) = o;
  } else {
    u32 val[4] = {SENT, SENT, SENT, SENT};
    int it = 0;
    while (true) {
      ldsys4(ag_local + AGOFF(tl), val);
      if (!(val[0] == SENT || val[1] == SENT || val[2] == SENT || val[3] == SENT)) break;
      if (++it > GUARD) {
        atomicOr(err, 2);
        break;
      }
    }
    st4(ag_local + AGOFF(tl), SENT, SENT, SENT, SENT);
    uint4 o;
    o.x = val[0]; o.y = val[1]; o.z = val[2]; o.w = val[3];
    *reinterpret_cast<uint4*>(out + (size_t)tl * H + v * 8) = o;
  }
  if (has) cl_wait();
}
"""


#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE=oneshot`` (default ``twoshot``, the column two-shot above): the sparse
#: one-shot. A rank with a slot of a token stores its whole partial (the same partial, the same bits) once, through a
#: multicast address that reaches the token's group (``shared_ep_domain.SparseMcast``: its own group's object, or its
#: source pair's object with the other group, every member bound), into its slab on every one of the group's ranks;
#: every rank of the group takes the token's sources (``srcmask``; its own partial from registers, the others polled
#: from their slabs) and adds them in rank order in FP32 from +0, rounded once to BF16 with -0 cleared: the column
#: two-shot's owner sum, element for element, so the result is bitwise the two-shot's. One exchange after the last
#: source instead of two (sources -> owner -> group); a source's egress is one store per partial and a rank's ingress
#: its group's tokens' partials only, as in TEP8's one-shot transport. Thread map: one 512-thread CTA per token (thread
#: ``t`` = column vector ``t``), so the slot norms reduce with CTA barriers only (the cluster map's barriers cost
#: ~2.5 us per call at 16 / 32 ranks); the arithmetic is the cluster map's flat order statement for statement. Entry
#: trigger (``PDL_ENTRY``): waits for the expert call, then releases its dependent (the unpool's split-K GEMM stages
#: its weights while this grid waits for its sources), as TEP8's FinalizeTransport ``entry``. Slabs
#: ``[2 buffers][max_tokens][4096]`` BF16 per source; protocol, buffer parity and progress as the two-shot (one writer
#: and one reader per slot per call; the reader writes the sentinel back before its grid completes; a rank's own slab is
#: written by its multicast and never read).
SRC_1S = (
    SRC
    + r"""
// a 16-byte store through a multicast address (plain st.global, as TEP8's FinalizeTransport)
__device__ __forceinline__ void stmc4(char* p, u32 a, u32 b, u32 c, u32 d) { st4(p, a, b, c, d); }
#define SLOFF(tl_) (((size_t)buf * max_tokens + (tl_)) * TB + vb)

// One 512-thread CTA per token (thread t owns column vector t, the cluster map's CTA t / 64, thread t % 64): the 16
// warp sums of a slot are added from +0 in warp order -- the cluster kernel's flat order -- with CTA barriers only.
__device__ __forceinline__ void partial512(const u16* __restrict__ gemm, long long row_stride, int rows,
                                           const int* __restrict__ indices, const float* __restrict__ weights,
                                           const u16* __restrict__ norm, float eps, int tok, int v,
                                           float (*wsum)[8], float* tot, u32* w) {
  u32 xw[8][4];
  int idx[8];
  float wt[8];
  for (int k = 0; k < 8; ++k) {
    idx[k] = indices[tok * 8 + k];
    wt[k] = weights[tok * 8 + k];
    const bool valid = idx[k] >= 0 && idx[k] < rows;
    xw[k][0] = xw[k][1] = xw[k][2] = xw[k][3] = 0u;
    if (valid) ldrow4((const char*)(gemm + (long long)idx[k] * row_stride + v * 8), xw[k]);
  }
  float gv[8];
  {
    u32 nw[4];
    ldrow4((const char*)(norm + v * 8), nw);
    for (int m = 0; m < 4; ++m) {
      gv[2 * m] = __fadd_rn(bflo(nw[m]), 1.f);
      gv[2 * m + 1] = __fadd_rn(bfhi(nw[m]), 1.f);
    }
  }
  for (int k = 0; k < 8; ++k) {
    float s = 0.f;
    for (int m = 0; m < 4; ++m) {
      const float a = __fmul_rn(bflo(xw[k][m]), gv[2 * m]);
      const float b = __fmul_rn(bfhi(xw[k][m]), gv[2 * m + 1]);
#if FMA_SS
      s = __fmaf_rn(b, b, __fmaf_rn(a, a, s));
#else
      s = __fadd_rn(__fadd_rn(s, __fmul_rn(a, a)), __fmul_rn(b, b));
#endif
    }
    s = warp_sum(s);
    if ((v & 31) == 0) wsum[v >> 5][k] = s;
  }
  __syncthreads();
  if (v < 8) {
    float t = 0.f;
#pragma unroll
    for (int q = 0; q < 16; ++q) t = __fadd_rn(t, wsum[q][v]);
    tot[v] = t;
  }
  __syncthreads();
  float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < 8; ++k) {
    const bool valid = idx[k] >= 0 && idx[k] < rows;
    const float sc = valid ? __fmul_rn(wt[k], rsq(__fadd_rn(__fdiv_rn(tot[k], 4096.f), eps))) : 0.f;
    for (int m = 0; m < 4; ++m) {
#if FMA_ACC
      p[2 * m] = __fmaf_rn(sc, __fmul_rn(bflo(xw[k][m]), gv[2 * m]), p[2 * m]);
      p[2 * m + 1] = __fmaf_rn(sc, __fmul_rn(bfhi(xw[k][m]), gv[2 * m + 1]), p[2 * m + 1]);
#else
      p[2 * m] = __fadd_rn(p[2 * m], __fmul_rn(sc, __fmul_rn(bflo(xw[k][m]), gv[2 * m])));
      p[2 * m + 1] = __fadd_rn(p[2 * m + 1], __fmul_rn(sc, __fmul_rn(bfhi(xw[k][m]), gv[2 * m + 1])));
#endif
    }
  }
  for (int m = 0; m < 4; ++m) w[m] = publishable(pack(p[2 * m], p[2 * m + 1]));
}

#ifndef LEAN1S
#define LEAN1S 0
#endif
#if LEAN1S
// FINALIZE_LEAN: partial512's statements with the gain vector loaded before the slot indices and rows, and each
// slot's scale computed once, by thread k, next to the slot's total -- the same operations on the same operands as
// every thread's own copy (same bits) -- read back from shared memory.
__device__ __forceinline__ void partial512L(const u16* __restrict__ gemm, long long row_stride, int rows,
                                            const int* __restrict__ indices, const float* __restrict__ weights,
                                            const u16* __restrict__ norm, float eps, int tok, int v,
                                            float (*wsum)[8], float* tot, float* scs, u32* w) {
  u32 nw[4];
  ldrow4((const char*)(norm + v * 8), nw);
  u32 xw[8][4];
  int idx[8];
  float wt[8];
  bool vk[8];
  for (int k = 0; k < 8; ++k) {
    idx[k] = indices[tok * 8 + k];
    wt[k] = weights[tok * 8 + k];
    vk[k] = idx[k] >= 0 && idx[k] < rows;
    xw[k][0] = xw[k][1] = xw[k][2] = xw[k][3] = 0u;
    if (vk[k]) ldrow4((const char*)(gemm + (long long)idx[k] * row_stride + v * 8), xw[k]);
  }
  float gv[8];
  for (int m = 0; m < 4; ++m) {
    gv[2 * m] = __fadd_rn(bflo(nw[m]), 1.f);
    gv[2 * m + 1] = __fadd_rn(bfhi(nw[m]), 1.f);
  }
  // only the slots this rank holds (the same for every thread of the CTA): a slot without a row has scale 0 and
  // zero rows, so its terms are exact zeros the accumulation can skip (the partial never holds -0)
  for (int k = 0; k < 8; ++k) {
    if (!vk[k]) continue;
    float s = 0.f;
    for (int m = 0; m < 4; ++m) {
      const float a = __fmul_rn(bflo(xw[k][m]), gv[2 * m]);
      const float b = __fmul_rn(bfhi(xw[k][m]), gv[2 * m + 1]);
#if FMA_SS
      s = __fmaf_rn(b, b, __fmaf_rn(a, a, s));
#else
      s = __fadd_rn(__fadd_rn(s, __fmul_rn(a, a)), __fmul_rn(b, b));
#endif
    }
    s = warp_sum(s);
    if ((v & 31) == 0) wsum[v >> 5][k] = s;
  }
  __syncthreads();
  if (v < 8) {
    float t = 0.f;
    bool vv = false;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k == v) vv = vk[k];
    if (vv) {
#pragma unroll
      for (int q = 0; q < 16; ++q) t = __fadd_rn(t, wsum[q][v]);
    }
    tot[v] = t;
    int iv = 0;
    float wv = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k == v) { iv = idx[k]; wv = wt[k]; }
    scs[v] = (iv >= 0 && iv < rows) ? __fmul_rn(wv, rsq(__fadd_rn(__fdiv_rn(t, 4096.f), eps))) : 0.f;
  }
  __syncthreads();
  float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < 8; ++k) {
    if (!vk[k]) continue;
    const float sc = scs[k];
    for (int m = 0; m < 4; ++m) {
#if FMA_ACC
      p[2 * m] = __fmaf_rn(sc, __fmul_rn(bflo(xw[k][m]), gv[2 * m]), p[2 * m]);
      p[2 * m + 1] = __fmaf_rn(sc, __fmul_rn(bfhi(xw[k][m]), gv[2 * m + 1]), p[2 * m + 1]);
#else
      p[2 * m] = __fadd_rn(p[2 * m], __fmul_rn(sc, __fmul_rn(bflo(xw[k][m]), gv[2 * m])));
      p[2 * m + 1] = __fadd_rn(p[2 * m + 1], __fmul_rn(sc, __fmul_rn(bfhi(xw[k][m]), gv[2 * m + 1])));
#endif
    }
  }
  for (int m = 0; m < 4; ++m) w[m] = publishable(pack(p[2 * m], p[2 * m + 1]));
}
#define PARTIAL(tok_, w_) \
  partial512L(gemm, row_stride, rows, indices, weights, norm, eps, (tok_), v, wsum, tot, scs, (w_))
#else
#define PARTIAL(tok_, w_) partial512(gemm, row_stride, rows, indices, weights, norm, eps, (tok_), v, wsum, tot, (w_))
#endif

#ifndef STAMP
#define STAMP 0
#endif
#if STAMP
// MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_STAMPS: thread 0 of every CTA keeps %globaltimer at its phase edges in
// registers and writes one record of 8 words at its exit into a host-mapped ring (slot = call index % ring):
// entry, after the dependency wait, pushes / own partial published, poll done, end, (grid << 32 | others), the call
// index, the role (0 work list, 1 own token, 2 padded row). Nothing of the result changes.
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define STP(i) do { if (v == 0) st_t[(i)] = gtime(); } while (0)
#define STW(role_) do { if (v == 0) { \
    unsigned long long* r_ = stamps + ((size_t)(st_call % (u32)ring) * (size_t)slot_ctas + (size_t)blockIdx.x) * 8; \
    r_[0] = st_t[0]; r_[1] = st_t[1]; r_[2] = st_t[2]; r_[3] = st_t[3]; r_[4] = gtime(); \
    r_[5] = ((unsigned long long)gridDim.x << 32) | (unsigned)others; r_[6] = st_call; r_[7] = (role_); } } while (0)
#else
#define STP(i) do {} while (0)
#define STW(role_) do {} while (0)
#endif

#ifndef MKPF
#define MKPF 0
#endif
#ifndef MKPF_END
#define MKPF_END 0
#endif
#if MKPF
// The L2 prefetch share of CTA ``c`` of ``nc``: the whole weight contiguous (pf_rows <= 0), or the first pf_chunk
// bytes of each of the pf_splits K slices of every one of pf_rows rows (what each split-K CTA of the QKV GEMM reads
// first), chunks round-robin over the CTAs.
__device__ __forceinline__ void mkpf_issue(const char* base, long long bytes, int nrows, int splits, int chunk, int c,
                                           int nc) {
  if (bytes <= 0 || nc <= 0) return;
  if (nrows <= 0) {
    const long long per = ((bytes + nc - 1) / nc + 15) & ~15LL;
    const long long beg = (long long)c * per, end = beg + per < bytes ? beg + per : bytes;
    for (long long a = beg; a < end; a += 32768) {
      const int n = (int)(end - a < 32768 ? end - a : 32768);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + a), "r"(n) : "memory");
    }
  } else {
    const long long row_bytes = bytes / nrows, slice = row_bytes / splits;
    for (int q = c; q < nrows * splits; q += nc) {
      const long long off = (long long)(q / splits) * row_bytes + (long long)(q % splits) * slice;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + off), "r"(chunk) : "memory");
    }
  }
}
#endif
#if MKPF && (STAMP || MKPF_END == 2)
// FINALIZE_PREFETCH_AT=endlines: the same bytes as mkpf_issue, as per-thread prefetch.global.L2 hints over all threads
// of the own-token CTAs (no bulk-async operation, so nothing holds the CTA's exit)
__device__ __forceinline__ void mkpf_lines(const char* base, long long bytes, int nrows, int splits, int chunk, int c,
                                           int nc, int v) {
  if (bytes <= 0 || nc <= 0) return;
  const long long tid = (long long)c * 512 + v, nt = (long long)nc * 512;
  if (nrows <= 0) {
    const long long nl = (bytes + 127) / 128;
    for (long long l = tid; l < nl; l += nt) asm volatile("prefetch.global.L2 [%0];" ::"l"(base + l * 128) : "memory");
  } else {
    const long long row_bytes = bytes / nrows, slice = row_bytes / splits;
    const long long lpc = (chunk + 127) / 128;
    const long long nl = (long long)nrows * splits * lpc;
    for (long long l = tid; l < nl; l += nt) {
      const long long q = l / lpc, k = l % lpc;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(base + (q / splits) * row_bytes + (q % splits) * slice + k * 128)
                   : "memory");
    }
  }
}
#endif

// Grid: ``others`` work-list CTAs, then one CTA per own-group token; 512 threads each, no cluster.
extern "C" __global__ void __launch_bounds__(512)
shared_ep_finalize_1s_flat(const u16* __restrict__ gemm, long long row_stride, int rows,
                           const int* __restrict__ indices, const float* __restrict__ weights,
                           const u16* __restrict__ norm, float eps, u16* out, const u64* mc_dst, const u64* rx_src,
                           const u32* srcmask, u32* counter, int* err, int N, int D, int g, int gr, int max_tokens,
                           int grid_shift, int others, int tl_major
#if MKPF
                           , const char* pf_base, long long pf_bytes, int pf_rows, int pf_splits, int pf_chunk
#endif
#if STAMP
                           , unsigned long long* stamps, int ring, int slot_ctas, const unsigned* pf_gate
#endif
                           ) {
  const int j = blockIdx.x, v = threadIdx.x;
#if STAMP
  unsigned long long st_t[4] = {0ull, 0ull, 0ull, 0ull};
  u32 st_call = 0;
  STP(0);
#if MKPF
  // the stamp runs' prefetch switch (host-mapped; ONE read per CTA, by thread 0, before the dependency wait: reads of
  // host memory by many threads queue on the C2C link): 0 off, 1 at the publish, 2 / 3 at the end of the CTA (bulk /
  // per-thread lines); the other threads take it from shared memory after the CTA's first barrier
  __shared__ unsigned sh_pf_mode;
  const unsigned pf_mode = (v != 0) ? 0u : *(const volatile unsigned*)pf_gate;
  if (v == 0) sh_pf_mode = pf_mode;
  const bool pf_on = pf_mode != 0u;
#endif
#endif
  const int me = g * GROUP + gr;
  __shared__ int parity;
  __shared__ float wsum[16][8];
  __shared__ float tot[8];
#if LEAN1S
  __shared__ float scs[8];
#endif
#if PDL_ENTRY
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
#if STAMP
  STP(1);
  if (v == 0) {
    u32 c_;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(c_) : "l"(counter) : "memory");
    st_call = c_ >> grid_shift;
  }
#endif
#if LEAN1S
  // thread 0 reads the counter (GPU scope: only this GPU's grids add to it) and arrives without waiting for the read;
  // the parity is published after the partial, so the read overlaps it
  u32 cnt0 = 0;
  if (v == 0) {
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(cnt0) : "l"(counter) : "memory");
    const u32 amount = (blockIdx.x == 0) ? ((1u << grid_shift) + 1u - gridDim.x) : 1u;
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(counter), "r"(amount) : "memory");
  }
#else
  if (v == 0) {
    const u32 cnt = *(volatile u32*)counter;
    parity = (int)((cnt >> grid_shift) & 1u);
    const u32 amount = (blockIdx.x == 0) ? ((1u << grid_shift) + 1u - gridDim.x) : 1u;
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(counter), "r"(amount) : "memory");
  }
#endif
  const size_t TB = (size_t)H * 2, vb = (size_t)v * 16;
  if (j < others) {
    const int nother = (D - 1) * max_tokens;
    int buf = -1;
    for (int jj = j; jj < nother; jj += others) {
      // tl_major (the call's valid tokens fit one pass): token-major over the other groups, so a step's valid rows
      // (the low ones of each group) spread over the CTAs; else group-major
      const int og = tl_major ? jj % (D - 1) : jj / max_tokens, tl = tl_major ? jj / (D - 1) : jj % max_tokens;
      const int tg = og < g ? og : og + 1;
      const int tok = tg * max_tokens + tl;
      if (!((srcmask[tok] >> me) & 1u)) continue;
#if !LEAN1S
      if (buf < 0) {
        __syncthreads();
        buf = parity;
      }
#endif
      u32 w[4];
      PARTIAL(tok, w);
#if LEAN1S
      if (buf < 0) {
        if (v == 0) parity = (int)((cnt0 >> grid_shift) & 1u);
        __syncthreads();
        buf = parity;
      }
#endif
      stmc4((char*)mc_dst[tg] + SLOFF(tl), w[0], w[1], w[2], w[3]);
    }
#if STAMP
    STP(2);
    STW(0ull);
#endif
    return;
  }
  const int tl = j - others;
  const int tok = g * max_tokens + tl;
  const u32 mask = srcmask[tok];
  if (mask == 0u) {  // a padded row: its output is zero (as the two-shot's)
    *reinterpret_cast<uint4*>(out + (size_t)tl * H + v * 8) = make_uint4(0u, 0u, 0u, 0u);
#if MKPF
#if STAMP
    if (v == 0 && pf_on) mkpf_issue(pf_base, pf_bytes, pf_rows, pf_splits, pf_chunk, tl, gridDim.x - others);
#else
    if (v == 0) mkpf_issue(pf_base, pf_bytes, pf_rows, pf_splits, pf_chunk, tl, gridDim.x - others);
#endif
#endif
#if STAMP
    STW(2ull);
#endif
    return;
  }
  const bool has = (mask >> me) & 1u;
  u32 w[4] = {0u, 0u, 0u, 0u};
#if LEAN1S
  // the sources and their slab pointers once, before the partial (the stock poll reloads the pointers every round);
  // the parity after the partial, published by thread 0 behind one barrier
  const int nsrc = __popc(mask);
  int src[TOP_K];
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) src[k] = k < nsrc ? (int)__fns(mask, 0u, k + 1) : 0;
  const char* sp[TOP_K];
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) sp[k] = (k < nsrc && src[k] != me) ? (const char*)rx_src[src[k]] : nullptr;
  char* const mcp = (char*)mc_dst[g];
  if (has) PARTIAL(tok, w);
  if (v == 0) parity = (int)((cnt0 >> grid_shift) & 1u);
  __syncthreads();
  const int buf = parity;
  if (has) stmc4(mcp + SLOFF(tl), w[0], w[1], w[2], w[3]);
#define RXP(k_) (sp[k_])
#else
  __syncthreads();
  const int buf = parity;
  if (has) {
    PARTIAL(tok, w);
    stmc4((char*)mc_dst[g] + SLOFF(tl), w[0], w[1], w[2], w[3]);
  }
#endif
#if STAMP
  STP(2);
#endif
#if MKPF
  // MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_PREFETCH: this rank's partial is published; while it polls its peers
  // (the wait for the slowest source rank's experts, HBM idle), one thread asks the L2 for this CTA's share of the
  // next layer's QKV weight (immutable; nothing is read back). No value of this kernel changes.
#if STAMP
  if (v == 0 && pf_mode == 1u) mkpf_issue(pf_base, pf_bytes, pf_rows, pf_splits, pf_chunk, tl, gridDim.x - others);
#elif !MKPF_END
  if (v == 0) mkpf_issue(pf_base, pf_bytes, pf_rows, pf_splits, pf_chunk, tl, gridDim.x - others);
#endif
#endif
#if !LEAN1S
  const int nsrc = __popc(mask);
  int src[TOP_K];
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) src[k] = k < nsrc ? (int)__fns(mask, 0u, k + 1) : 0;
#define RXP(k_) ((const char*)rx_src[src[k_]])
#endif
  u32 val[TOP_K][4];
  u32 stale = 0;
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) {
    val[k][0] = w[0]; val[k][1] = w[1]; val[k][2] = w[2]; val[k][3] = w[3];
    if (k < nsrc && src[k] != me) stale |= 1u << k;
  }
  int it = 0;
  while (stale) {
    const u32 polled = stale;
#pragma unroll
    for (int k = 0; k < TOP_K; ++k)
      if ((polled >> k) & 1u) ldsys4(RXP(k) + SLOFF(tl), val[k]);
    u32 ns = 0;
#pragma unroll
    for (int k = 0; k < TOP_K; ++k)
      if ((polled >> k) & 1u)
        if (val[k][0] == SENT || val[k][1] == SENT || val[k][2] == SENT || val[k][3] == SENT) ns |= 1u << k;
    stale = ns;
    if (++it > GUARD) {
      atomicOr(err, 1);
      break;
    }
  }
#if STAMP
  STP(3);
#endif
#pragma unroll
  for (int k = 0; k < TOP_K; ++k)
    if (k < nsrc && src[k] != me) st4((char*)RXP(k) + SLOFF(tl), SENT, SENT, SENT, SENT);
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) {
    if (k >= nsrc) break;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      acc[2 * m] = __fadd_rn(acc[2 * m], bflo(val[k][m]));
      acc[2 * m + 1] = __fadd_rn(acc[2 * m + 1], bfhi(val[k][m]));
    }
  }
  uint4 o;
  o.x = publishable(pack(acc[0], acc[1]));
  o.y = publishable(pack(acc[2], acc[3]));
  o.z = publishable(pack(acc[4], acc[5]));
  o.w = publishable(pack(acc[6], acc[7]));
  *reinterpret_cast<uint4*>(out + (size_t)tl * H + v * 8) = o;
#if MKPF
  // MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_PREFETCH_AT=end: the same prefetch issued after this CTA's output store,
  // off the poll window of the rank that finishes its experts last
  // (lane 0 of every warp issues 1/16 of the CTA's share: a single thread's bulk prefetches would hold the exit)
#if STAMP
  const unsigned pf_mode_all = sh_pf_mode;  // written by thread 0 before the CTA's barriers
  if ((v & 31) == 0 && pf_mode_all == 2u)
    mkpf_issue(pf_base, pf_bytes, pf_rows, pf_splits, pf_chunk, tl * 16 + (v >> 5), (gridDim.x - others) * 16);
  if (pf_mode_all == 3u) mkpf_lines(pf_base, pf_bytes, pf_rows, pf_splits, pf_chunk, tl, gridDim.x - others, v);
#elif MKPF_END == 1
  if ((v & 31) == 0)
    mkpf_issue(pf_base, pf_bytes, pf_rows, pf_splits, pf_chunk, tl * 16 + (v >> 5), (gridDim.x - others) * 16);
#elif MKPF_END == 2
  mkpf_lines(pf_base, pf_bytes, pf_rows, pf_splits, pf_chunk, tl, gridDim.x - others, v);
#endif
#endif
#if STAMP
  STW(1ull);
#endif
}
"""
)

#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_KEEP_POLLING=1`` (default off): a poll that outlives its guard (2^26 rounds)
#: sets the error word and keeps polling instead of leaving with its slot unread (the late store would land in a slot
#: already reset, one call out of phase for a later call of that buffer). Same results whenever every source arrives.
KEEP_POLLING = (
    os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_KEEP_POLLING", "").strip() == "1"
)
if KEEP_POLLING:
    import re as _re

    _GIVE_UP = _re.compile(r"if \(\+\+it > GUARD\) \{\s*atomicOr\(err, (\d)\);\s*break;\s*\}")
    _KEEP = r"if (++it > GUARD) { atomicOr(err, \1); it = 0; }"
    SRC, _n2 = _GIVE_UP.subn(_KEEP, SRC)
    SRC_1S, _n1 = _GIVE_UP.subn(_KEEP, SRC_1S)
    assert _n2 == 2 and _n1 == 3, (_n2, _n1)


def _chk(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"shared_ep_finalize: CUDA/NVRTC error {r!r}")
    return r[1] if len(r) == 2 else r[1:]


class Kernel:
    """One NVRTC build of ``shared_ep_finalize`` for ``NS`` source slots (16 or 32: the domain's rank count rounded
    up) and attention groups of ``group`` ranks."""

    def __init__(
        self,
        device_index: int,
        ns: int,
        rsqrt_ftz: bool = False,
        wred_desc: bool = True,
        fma_ss: bool = True,
        fma_acc: bool = False,
        group: int = GROUP,
        src: str = SRC,
        entry: bytes = b"shared_ep_finalize",
        defines: tuple = (),
    ):
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        self.cu = cu
        major, minor = torch.cuda.get_device_capability(device_index)
        prog = _chk(nvrtc.nvrtcCreateProgram(src.encode(), b"shared_ep_finalize.cu", 0, [], []))
        opts = [
            f"--gpu-architecture=sm_{major}{minor}a".encode(),
            b"-std=c++17",
            b"-default-device",
            b"--fmad=false",
            f"-DNS={int(ns)}".encode(),
            f"-DGROUP={int(group)}".encode(),
            f"-DRSQRT_FTZ={int(bool(rsqrt_ftz))}".encode(),
            f"-DWRED_DESC={int(bool(wred_desc))}".encode(),
            f"-DFMA_SS={int(bool(fma_ss))}".encode(),
            f"-DFMA_ACC={int(bool(fma_acc))}".encode(),
        ] + [f"-D{d}".encode() for d in defines]
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(r[0]) != 0:
            n = _chk(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(
                "shared_ep_finalize NVRTC compile failed:\n" + log.decode(errors="replace")
            )
        n = _chk(nvrtc.nvrtcGetCUBINSize(prog))
        self.cubin = b" " * n
        _chk(nvrtc.nvrtcGetCUBIN(prog, self.cubin))
        with torch.cuda.device(device_index):
            self.module = _chk(cu.cuModuleLoadData(self.cubin))
            self.fn = _chk(cu.cuModuleGetFunction(self.module, entry))
            self.regs = int(
                _chk(
                    cu.cuFuncGetAttribute(
                        cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fn
                    )
                )
            )

    def launch(
        self,
        grid: int,
        stream: int,
        vals,
        types,
        pdl: bool = False,
        block: int = 64,
        cluster: int = 8,
    ):
        cu = self.cu
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(stream)
        attrs = []
        if cluster > 1:
            a = cu.CUlaunchAttribute()
            a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = cluster, 1, 1
            attrs.append(a)
        if pdl:
            b = cu.CUlaunchAttribute()
            b.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            b.value.programmaticStreamSerializationAllowed = 1
            attrs.append(b)
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        _chk((cu.cuLaunchKernelEx(cfg, self.fn, (vals, types), 0)[0], None))


class SharedEpFinalizeWorkspace:
    """This transport's memory and state on one rank of a shared expert-parallel domain of ``N = G * groups`` ranks.

    ``domain_comm`` is the domain's MPI communicator (rank order = domain rank, group-major: domain rank
    ``G * g + r`` is rank ``r`` of attention group ``g``); ``group_comm`` the rank's attention group (``G`` ranks:
    4, 8 or 16). Construction is collective over the domain (fabric allocations, sentinel fill, kernel build).
    """

    def __init__(
        self,
        domain_comm,
        group_comm,
        max_tokens: int = MAX_TOKENS,
        rsqrt_ftz: bool = False,
        wred_desc: bool = True,
        fma_ss: bool = True,
        fma_acc: bool = False,
        other_clusters: Optional[int] = None,
    ):
        from ..comm.shared_ep_domain import mcast_buffer

        self.n = domain_comm.Get_size()
        self.rank = domain_comm.Get_rank()
        gs = group_comm.Get_size()
        assert gs in GROUP_SIZES, f"shared_ep_finalize: attention groups of {gs} ranks"
        self.group_size = gs
        assert self.n % gs == 0 and self.n in (8, 16, 32), f"domain of {self.n} ranks"
        assert group_comm.Get_rank() == self.rank % gs
        self.groups = self.n // gs
        self.g, self.gr = divmod(self.rank, gs)
        self.max_tokens = int(max_tokens)
        self.ns = 16 if self.n <= 16 else 32
        # the other groups' tokens run on a work list of at most other_clusters clusters (most of them hold no slot
        # here and are skipped by a mask test, not by a launched cluster each)
        nother = (self.groups - 1) * self.max_tokens
        if other_clusters is None:
            other_clusters = max(OTHER_CLUSTERS, nother // 3)
        self.others = min(nother, int(other_clusters))
        self.grid = (self.others + self.max_tokens) * 8
        self.grid_shift = (self.grid - 1).bit_length()
        self.device = torch.device("cuda", torch.cuda.current_device())

        def alloc(comm, size, nbytes):
            r = comm.Get_rank()
            h = mcast_buffer(comm, nbytes)
            words = nbytes // 4
            uc = [h.get_uc_buffer(p, (words,), torch.int32, 0) for p in range(size)]
            mc = h.get_mc_buffer((words,), torch.int32, 0)
            uc[r].fill_(-(2**31))
            return h, uc, mc

        self._rs = alloc(domain_comm, self.n, 2 * self.ns * self.max_tokens * HIDDEN * 2)
        self._ag = alloc(group_comm, gs, 2 * self.max_tokens * HIDDEN * 2)
        self.rs_peers = torch.tensor(
            [t.data_ptr() for t in self._rs[1]], dtype=torch.int64, device=self.device
        )
        self.counter = torch.zeros(4, dtype=torch.int32, device=self.device)
        self.err = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.kernel = Kernel(self.device.index, self.ns, rsqrt_ftz, wred_desc, fma_ss, fma_acc, gs)
        torch.cuda.synchronize()
        domain_comm.Barrier()

    def finalize(
        self,
        gemm2_output: torch.Tensor,
        indices: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        srcmask: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``gemm2_output`` [rows, >= 4096] BF16 (this rank's expert rows), ``indices`` [groups * max_tokens, 8] int32
        (row of each (token, slot), invalid when not this rank's), ``routing_weights`` same shape FP32,
        ``norm_weight`` [4096] BF16, ``srcmask`` [groups * max_tokens] int32. Returns the own group's
        [max_tokens, 4096] BF16 sums."""
        if out is None:
            out = torch.empty((self.max_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device)
        rows = gemm2_output.shape[0]
        vp, ii, ll, ff = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
        vals = (
            gemm2_output.data_ptr(),
            int(gemm2_output.stride(0)) if rows > 1 else HIDDEN,
            rows,
            indices.data_ptr(),
            routing_weights.data_ptr(),
            norm_weight.data_ptr(),
            float(eps),
            out.data_ptr(),
            self.rs_peers.data_ptr(),
            self._rs[1][self.rank].data_ptr(),
            self._ag[2].data_ptr(),
            self._ag[1][self.gr].data_ptr(),
            srcmask.data_ptr(),
            self.counter.data_ptr(),
            self.err.data_ptr(),
            self.n,
            self.groups,
            self.g,
            self.gr,
            self.max_tokens,
            self.grid_shift,
            self.others,
        )
        types = (
            vp,
            ll,
            ii,
            vp,
            vp,
            vp,
            ff,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            ii,
            ii,
            ii,
            ii,
            ii,
            ii,
            ii,
        )
        self.kernel.launch(self.grid, torch.cuda.current_stream().cuda_stream, vals, types)
        return out


FINALIZE_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE"


def _parse_rows(spec: str) -> frozenset:
    """``"9-128"`` / ``"40,64-128"`` -> the row counts; empty / ``0`` -> none."""
    rows = set()
    for part in (spec or "").replace(" ", "").split(","):
        if part in ("", "0"):
            continue
        lo, _, hi = part.partition("-")
        rows.update(range(int(lo), int(hi or lo) + 1))
    return frozenset(rows)


#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_PREFETCH_ROWS=<rows>`` (default off): on decode steps of these group rows
#: the one-shot finalize asks the L2 for the next layer's QKV weight while it polls its peers (after its own partial is
#: published), so the next QKV GEMM reads it from L2 (the TEP8 join-side variants measured QKV
#: -1.4..-2.1 us/layer with the weight in L2). ``..._PREFETCH_FRAC=<f>`` (default 1): only the first f of each K slice
#: of every QKV row (4 slices up to 64 rows: what each split-K CTA reads first; 1 above). Scheduling only: bitwise.
PREFETCH_ROWS = _parse_rows(
    os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_PREFETCH_ROWS", "")
)
PREFETCH_FRAC = float(
    os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_PREFETCH_FRAC", "1") or 1
)
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_PREFETCH_AT=publish|end`` (default publish): where the own-token CTAs issue
#: that prefetch: after publishing their partial (into the peer poll) or after their output store (off the poll of the
#: rank whose experts finish last). Placement only: bitwise. STAMP runs switch it per phase (``_stamps_dump_loop``).
PREFETCH_AT = (
    os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_PREFETCH_AT", "publish").strip().lower()
    or "publish"
)
if PREFETCH_AT not in ("publish", "end", "endlines"):
    raise ValueError(
        f"MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_PREFETCH_AT must be publish, end or "
        f"endlines, got {PREFETCH_AT!r}"
    )
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_OTHERS=<n>`` (default off): the one-shot's work-list CTAs, at most the other
#: groups' token slots (a value >= them runs every other-group token in one pass; default max(64, a third of them)).
#: ``..._OTHERS_MIN_ROWS=<call rows>``: only on steps of at least that many call rows (groups x this group's rows; the
#: larger grid costs at small steps). The work list is rank-local (destinations and slots do not depend on it) and the
#: buffer parity uses one grid shift for both grids, so the gate may differ between groups and between calls.
OTHERS = int(os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_OTHERS", "0") or 0)
OTHERS_MIN_ROWS = int(
    os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_OTHERS_MIN_ROWS", "0") or 0
)
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_LEAN=1`` (default off): the one-shot's partial with the gain vector loaded
#: first and each slot's scale computed once per CTA (``partial512L``), and the buffer parity read after the partial's
#: barriers instead of a barrier of its own. Same operations on the same operands: bitwise the stock build.
LEAN = os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_LEAN", "").strip() == "1"
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_SOURCES=<1|2|4>`` (default 2): the one-shot's cross-group multicast objects
#: per source set of that many consecutive ranks (``SparseMcast``): fewer, larger objects at 4 (DP4: 10 per rank instead
#: of 16, the same bytes). Only the slab layout changes; the kernel reads its addresses from the object, same results.
SOURCES = int(os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_SOURCES", "2") or 2)
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_STAMPS=<path prefix>`` (default off; diagnosis only): the one-shot's STAMP
#: build. Thread 0 of every CTA writes one record per call (``STAMP_WORDS`` words: %globaltimer at entry, after the
#: dependency wait, pushes / own partial published, poll done, end; grid and work list; the call index; the role) into
#: a ring of ``..._STAMPS_RING`` calls (default 1024) in host-mapped memory; a host thread, which makes no CUDA call,
#: writes the ring at wall-clock multiples of 20 s (the same instants on every rank) to
#: ``<prefix>.r<domain rank>.rows<R>.pf<P>.t<tick>.bin`` (the newest 3 ticks of each R, P; idle rings skipped),
#: R = the newest calls' most frequent own-token row count, P = the QKV-prefetch switch: the MKPF build skips its
#: prefetch while ``<prefix>.mkpf_off`` exists. Same results.
STAMPS = os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_STAMPS", "").strip()
STAMPS_RING = int(
    os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_STAMPS_RING", "1024") or 1024
)
STAMPS_KEEP = 3
STAMP_WORDS = 8


def _stamps_dump_loop(
    path: str, ring: torch.Tensor, header: dict, gate: torch.Tensor, gate_file: str
) -> None:
    gate_end_file = gate_file.replace(".mkpf_off", ".mkpf_end")
    gate_pub_file = gate_file.replace(".mkpf_off", ".mkpf_publish")
    gate_endl_file = gate_file.replace(".mkpf_off", ".mkpf_endlines")
    """Snapshots at wall-clock multiples of 20 s (the same instants on every rank, so the rings overlap), named by the
    newest calls' own-token row count and the prefetch switch; the switch follows ``gate_file`` (present = off)."""
    import json
    import threading
    import time

    def loop():
        import numpy as np

        last = -1
        while True:
            now = time.time()
            # host memory only: no CUDA call from this thread; <prefix>.mkpf_off -> 0, <prefix>.mkpf_end -> 2 (end),
            # else the knob's placement
            default = {"end": 2, "endlines": 3}.get(PREFETCH_AT, 1)
            gate[0] = (
                0
                if os.path.exists(gate_file)
                else 3
                if os.path.exists(gate_endl_file)
                else 2
                if os.path.exists(gate_end_file)
                else 1
                if os.path.exists(gate_pub_file)
                else default
            )
            tick = int(now // 20)
            if tick == last:
                time.sleep(min(0.5, (tick + 1) * 20 - now))
                continue
            last = tick
            snap = ring.numpy().copy()
            rec = snap.reshape(header["ring"], header["slot_ctas"], STAMP_WORDS)
            calls = rec[:, :, 6]
            live = rec[:, :, 4] != 0
            newest = np.where(live, calls, -1).max(axis=1, keepdims=True)
            own = (rec[:, :, 7] == 1) & live & (calls == newest)
            counts = own.sum(axis=1)
            counts = counts[counts > 0]
            rows = int(np.bincount(counts).argmax()) if len(counts) else 0
            if rows == 0:
                continue
            stem = f"{path}.rows{rows}.pf{int(gate[0])}"
            out = f"{stem}.t{tick}.bin"
            with open(out + ".tmp", "wb") as f:
                f.write(snap.tobytes())
            os.replace(out + ".tmp", out)
            with open(out + ".json", "w") as f:
                json.dump(dict(header, t=now, tick=tick, rows=rows, prefetch=int(gate[0])), f)
            # keep the newest KEEP ticks of this (rows, switch): a common tick on every rank stays
            d, base = os.path.split(stem)
            old = sorted(
                (int(n[len(base) + 2 : -4]), n)
                for n in os.listdir(d or ".")
                if n.startswith(base + ".t") and n.endswith(".bin")
            )
            for _, n in old[:-STAMPS_KEEP]:
                for x in (n, n + ".json"):
                    try:
                        os.remove(os.path.join(d, x))
                    except OSError:
                        pass

    threading.Thread(target=loop, daemon=True).start()


class SharedEpFinalizeOneShot:
    """The sparse one-shot (``SRC_1S``) on one rank of a shared expert-parallel domain of ``N = 8 * groups`` ranks;
    the interface of ``SharedEpFinalizeWorkspace`` (``finalize``), the same result bits. ``domain_comm``: an mpi4py
    communicator or a ``SharedEpDomain`` (domain rank order, group-major). Collective over the domain."""

    def __init__(
        self,
        domain_comm,
        group_comm=None,
        max_tokens: int = MAX_TOKENS,
        rsqrt_ftz: bool = False,
        wred_desc: bool = True,
        fma_ss: bool = True,
        fma_acc: bool = False,
        other_clusters: Optional[int] = None,
        pdl: bool = True,
        sources: Optional[int] = None,
    ):
        from ..comm.shared_ep_domain import SparseMcast, group_size_of

        self.n = domain_comm.Get_size()
        self.rank = domain_comm.Get_rank()
        gs = group_comm.Get_size() if group_comm is not None else group_size_of(domain_comm, GROUP)
        assert gs in GROUP_SIZES and self.n % gs == 0 and self.n in (8, 16, 32), (
            f"domain of {self.n} ranks"
        )
        self.group_size = gs
        self.groups = self.n // gs
        self.g, self.gr = divmod(self.rank, gs)
        self.max_tokens = int(max_tokens)
        self.ns = 16 if self.n <= 16 else 32
        nother = (self.groups - 1) * self.max_tokens
        if other_clusters is None:
            other_clusters = max(OTHER_CLUSTERS, nother // 3)
        self.others = max(0, min(nother, int(other_clusters)))
        # FINALIZE_OTHERS: the larger work list (never below the default), from OTHERS_MIN_ROWS call rows
        self.others_big = max(self.others, min(nother, OTHERS)) if OTHERS > 0 else self.others
        self.others_min_rows = OTHERS_MIN_ROWS
        # one 512-thread CTA per token (CTA barriers only); one parity shift for both grids (each call advances the
        # counter by 1 << grid_shift whatever its grid, so the buffer alternates call by call)
        self.grid = self.others + self.max_tokens
        self.grid_shift = (self.others_big + self.max_tokens - 1).bit_length()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._mc = SparseMcast(
            domain_comm, 2 * self.max_tokens * HIDDEN * 2, sources=sources or SOURCES, group_size=gs
        )
        self.mc_dst = torch.tensor(self._mc.mc_dst, dtype=torch.int64, device=self.device)
        self.rx_src = torch.tensor(self._mc.rx_src, dtype=torch.int64, device=self.device)
        self._fill_sentinel()
        self.counter = torch.zeros(4, dtype=torch.int32, device=self.device)
        self.err = torch.zeros(1, dtype=torch.int32, device=self.device)
        stamp = ("STAMP=1",) if STAMPS else ()
        self.kernel = Kernel(
            self.device.index,
            self.ns,
            rsqrt_ftz,
            wred_desc,
            fma_ss,
            fma_acc,
            gs,
            src=SRC_1S,
            entry=b"shared_ep_finalize_1s_flat",
            defines=(f"PDL_ENTRY={int(bool(pdl))}", f"LEAN1S={int(LEAN)}") + stamp,
        )
        # MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_PREFETCH_ROWS: a second build that also prefetches the next layer's
        # QKV weight during the peer poll (finalize(prefetch=...)); built here, outside any capture.
        self.kernel_pf = None
        self.prefetch_rows = PREFETCH_ROWS
        if PREFETCH_ROWS:
            at_end = {"end": ("MKPF_END=1",), "endlines": ("MKPF_END=2",)}.get(PREFETCH_AT, ())
            self.kernel_pf = Kernel(
                self.device.index,
                self.ns,
                rsqrt_ftz,
                wred_desc,
                fma_ss,
                fma_acc,
                gs,
                src=SRC_1S,
                entry=b"shared_ep_finalize_1s_flat",
                defines=(f"PDL_ENTRY={int(bool(pdl))}", "MKPF=1", f"LEAN1S={int(LEAN)}")
                + stamp
                + at_end,
            )
        # FINALIZE_STAMPS: the host-mapped ring (pinned host memory is device-addressable under UVA) and its writer
        self.stamps = None
        if STAMPS:
            self.stamp_slot_ctas = self.others_big + self.max_tokens
            self.stamps = torch.zeros(
                STAMPS_RING * self.stamp_slot_ctas * STAMP_WORDS,
                dtype=torch.int64,
                pin_memory=prefer_pinned(),
            )
            self.stamp_gate = torch.ones(4, dtype=torch.int32, pin_memory=prefer_pinned())
            _stamps_dump_loop(
                f"{STAMPS}.r{self.rank}",
                self.stamps,
                dict(
                    rank=self.rank,
                    group=self.g,
                    groups=self.groups,
                    max_tokens=self.max_tokens,
                    others=self.others,
                    others_big=self.others_big,
                    ring=STAMPS_RING,
                    slot_ctas=self.stamp_slot_ctas,
                    words=STAMP_WORDS,
                    grid_shift=self.grid_shift,
                ),
                self.stamp_gate,
                f"{STAMPS}.mkpf_off",
            )
        self.pdl = bool(pdl)
        # FINALIZE_P2S: the persistent column two-shot serves this instance's calls
        self._p2s = None
        if P2S and self.max_tokens >= P2S_MIN_TOKENS:
            assert group_comm is not None, "FINALIZE_P2S needs the group communicator"
            self._p2s = SharedEpFinalizeP2S(domain_comm, group_comm, self.max_tokens, pdl=pdl)
            self.err = self._p2s.err
        torch.cuda.synchronize()
        domain_comm.Barrier()

    def _fill_sentinel(self):
        from cuda.bindings import driver as cu

        for va, nbytes in self._mc.locals:
            r = cu.cuMemsetD32(va, SENTINEL, nbytes // 4)
            if int(r[0]) != 0:
                raise RuntimeError(f"shared_ep_finalize: sentinel fill {r!r}")
        torch.cuda.synchronize()

    def finalize(
        self,
        gemm2_output: torch.Tensor,
        indices: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        srcmask: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        step_rows: Optional[int] = None,
        prefetch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """As ``SharedEpFinalizeWorkspace.finalize``. ``step_rows``: this group's rows of the step; when the other
        groups' tokens at that count fit one pass of the work list, it runs token-major (same arithmetic).
        ``prefetch``: a weight the kernel asks the L2 for during its peer poll (the prefetch build; same result)."""
        if self._p2s is not None:
            return self._p2s.finalize(
                gemm2_output, indices, routing_weights, norm_weight, eps, srcmask, out=out
            )
        if out is None:
            out = torch.empty((self.max_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device)
        rows = gemm2_output.shape[0]
        others = self.others
        if self.others_big != self.others and (
            step_rows is None or self.groups * step_rows >= self.others_min_rows
        ):
            others = self.others_big
        vp, ii, ll, ff = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
        vals = (
            gemm2_output.data_ptr(),
            int(gemm2_output.stride(0)) if rows > 1 else HIDDEN,
            rows,
            indices.data_ptr(),
            routing_weights.data_ptr(),
            norm_weight.data_ptr(),
            float(eps),
            out.data_ptr(),
            self.mc_dst.data_ptr(),
            self.rx_src.data_ptr(),
            srcmask.data_ptr(),
            self.counter.data_ptr(),
            self.err.data_ptr(),
            self.n,
            self.groups,
            self.g,
            self.gr,
            self.max_tokens,
            self.grid_shift,
            others,
            int(step_rows is not None and step_rows * (self.groups - 1) <= others),
        )
        types = (vp, ll, ii, vp, vp, vp, ff, vp, vp, vp, vp, vp, vp, ii, ii, ii, ii, ii, ii, ii, ii)
        kernel = self.kernel
        if prefetch is not None and self.kernel_pf is not None:
            nbytes = int(prefetch.numel() * prefetch.element_size())
            pf_rows, pf_splits, pf_chunk = 0, 1, 0
            if PREFETCH_FRAC < 1.0:
                pf_rows = int(prefetch.shape[0])
                pf_splits = 4 if (step_rows or self.max_tokens) <= 64 else 1
                pf_chunk = max(16, int(nbytes // pf_rows // pf_splits * PREFETCH_FRAC) // 16 * 16)
            vals = vals + (prefetch.data_ptr(), nbytes, pf_rows, pf_splits, pf_chunk)
            types = types + (vp, ll, ii, ii, ii)
            kernel = self.kernel_pf
        if self.stamps is not None:
            vals = vals + (
                self.stamps.data_ptr(),
                STAMPS_RING,
                self.stamp_slot_ctas,
                self.stamp_gate.data_ptr(),
            )
            types = types + (vp, ii, ii, vp)
        kernel.launch(
            others + self.max_tokens,
            torch.cuda.current_stream().cuda_stream,
            vals,
            types,
            pdl=self.pdl,
            block=512,
            cluster=1,
        )
        return out

    def close(self) -> None:
        """Release the multicast objects (every rank, after every rank's last call)."""
        torch.cuda.synchronize()
        self._mc.close()


#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_P2S=1`` (default off; with ``FINALIZE=oneshot``): the column two-shot as one
#: persistent wave (``SharedEpFinalizeP2S``): ``..._P2S_GRID`` CTAs of 512 threads (default: one per SM) that (1)
#: compute and store every partial this rank holds (every group's tokens, a strided share of them per CTA) into the
#: column owners' slabs, (2) sum the sources of this group's tokens on this rank's columns, in rank order (the
#: one-shot's and the two-shot's sum, same bits), and multicast them to the group, (3) gather the other owners' columns.
#: No CTA waits before all its stores are out, and a wave never needs a later CTA to become resident.
#: ``..._P2S_MIN_TOKENS``: only for calls of at least that many rows per group (``max_tokens``, the same on every rank).
#: Same results.
P2S = os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_P2S", "").strip() == "1"
P2S_GRID = int(os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_P2S_GRID", "0") or 0)
P2S_MIN_TOKENS = int(
    os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_P2S_MIN_TOKENS", "0") or 0
)
#: ``..._P2S_OCC=2``: the build for two resident CTAs per SM (``__launch_bounds__(512, 2)``); default grid then two per
#: SM.
P2S_OCC = max(1, int(os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_P2S_OCC", "1") or 1))
P2S_ITEMS = 32

SRC_P2S = (
    SRC_1S
    + r"""
#define VPO (512 / GROUP)              // column vectors of an owner
#define TBO ((size_t)VPO * 16)          // bytes of an owner's slice of a token
#define RSO(src_, tl_, cv_) ((((size_t)buf * NS + (src_)) * max_tokens + (tl_)) * TBO + (size_t)((cv_) % VPO) * 16)
#define AGO(tl_, cv_) (((size_t)buf * max_tokens + (tl_)) * (size_t)H * 2 + (size_t)(cv_) * 16)
#ifndef ITEMS
#define ITEMS 32
#endif
#ifndef P2S_MINB
#define P2S_MINB 1
#endif
// The token's slot rows and weights (two 16-byte plain loads each) and gain vector loaded by the caller; then
// partial512L's statements on them (the same operations on the same operands: same bits).
__device__ __forceinline__ void p2s_meta(const int* indices, const float* weights, int tok, int* idx, float* wt) {
  u32 a[4], b[4], x[4], y[4];
  ldrow4((const char*)(indices + tok * 8), a);
  ldrow4((const char*)(indices + tok * 8 + 4), b);
  ldrow4((const char*)(weights + tok * 8), x);
  ldrow4((const char*)(weights + tok * 8 + 4), y);
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    idx[m] = (int)a[m]; idx[4 + m] = (int)b[m];
    wt[m] = __uint_as_float(x[m]); wt[4 + m] = __uint_as_float(y[m]);
  }
}
__device__ __forceinline__ void partial512P(const u16* gemm, long long row_stride, int rows, const int* idx,
                                            const float* wt, const float* gv, float eps, int v,
                                            float (*wsum)[8], float* tot, float* scs, u32* w) {
  u32 xw[8][4];
  bool vk[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    vk[k] = idx[k] >= 0 && idx[k] < rows;
    xw[k][0] = xw[k][1] = xw[k][2] = xw[k][3] = 0u;
    if (vk[k]) ldrow4((const char*)(gemm + (long long)idx[k] * row_stride + v * 8), xw[k]);
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (!vk[k]) continue;
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const float a = __fmul_rn(bflo(xw[k][m]), gv[2 * m]);
      const float b = __fmul_rn(bfhi(xw[k][m]), gv[2 * m + 1]);
#if FMA_SS
      s = __fmaf_rn(b, b, __fmaf_rn(a, a, s));
#else
      s = __fadd_rn(__fadd_rn(s, __fmul_rn(a, a)), __fmul_rn(b, b));
#endif
    }
    s = warp_sum(s);
    if ((v & 31) == 0) wsum[v >> 5][k] = s;
  }
  __syncthreads();
  if (v < 8) {
    float t = 0.f;
    bool vv = false;
    int iv = 0;
    float wv = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k == v) { vv = vk[k]; iv = idx[k]; wv = wt[k]; }
    if (vv) {
#pragma unroll
      for (int q = 0; q < 16; ++q) t = __fadd_rn(t, wsum[q][v]);
    }
    tot[v] = t;
    scs[v] = (iv >= 0 && iv < rows) ? __fmul_rn(wv, rsq(__fadd_rn(__fdiv_rn(t, 4096.f), eps))) : 0.f;
  }
  __syncthreads();
  float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (!vk[k]) continue;
    const float sc = scs[k];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#if FMA_ACC
      p[2 * m] = __fmaf_rn(sc, __fmul_rn(bflo(xw[k][m]), gv[2 * m]), p[2 * m]);
      p[2 * m + 1] = __fmaf_rn(sc, __fmul_rn(bfhi(xw[k][m]), gv[2 * m + 1]), p[2 * m + 1]);
#else
      p[2 * m] = __fadd_rn(p[2 * m], __fmul_rn(sc, __fmul_rn(bflo(xw[k][m]), gv[2 * m])));
      p[2 * m + 1] = __fadd_rn(p[2 * m + 1], __fmul_rn(sc, __fmul_rn(bfhi(xw[k][m]), gv[2 * m + 1])));
#endif
    }
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) w[m] = publishable(pack(p[2 * m], p[2 * m + 1]));
}

// Grid: P2S_GRID persistent CTAs x 512 threads (thread v = column vector v of a token). Before the dependency wait
// only what the expert call does not write is read (plain loads): the gain vector, the source masks and the first
// token's slot rows / weights (the placement and the routing wrote them before the expert call started).
extern "C" __global__ void __launch_bounds__(512, P2S_MINB)
shared_ep_finalize_p2s(const u16* __restrict__ gemm, long long row_stride, int rows,
                       const int* indices, const float* weights,
                       const u16* norm, float eps, u16* out, const u64* rs_peers, char* rs_local,
                       char* ag_mc, char* ag_local, const u32* srcmask, u32* counter, int* err, int D, int g, int gr,
                       int max_tokens, int grid_shift) {
  const int v = threadIdx.x, c = blockIdx.x, G = gridDim.x;
  const int me = g * GROUP + gr;
  __shared__ int parity;
  __shared__ float wsum[16][8];
  __shared__ float tot[8];
  __shared__ float scs[8];
  __shared__ int items[ITEMS];
  __shared__ int wcnt[16];
  float gv[8];
  {
    u32 nw[4];
    ldrow4((const char*)(norm + v * 8), nw);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      gv[2 * m] = __fadd_rn(bflo(nw[m]), 1.f);
      gv[2 * m + 1] = __fadd_rn(bfhi(nw[m]), 1.f);
    }
  }
  // this CTA's share of the tokens with a slot here: every G-th of them in token order, from CTA c (thread v reads
  // the masks of tokens 4 v .. 4 v + 3; T <= 2048, a multiple of 4)
  const int T = D * max_tokens;
  u32 bits = 0;
  if (4 * v < T) {
    u32 m4[4];
    ldrow4((const char*)(srcmask + 4 * v), m4);
#pragma unroll
    for (int i = 0; i < 4; ++i) bits |= ((m4[i] >> me) & 1u) << i;
  }
  const int n4 = __popc(bits);
  int incl = n4;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, incl, o);
    if ((v & 31) >= o) incl += u;
  }
  if ((v & 31) == 31) wcnt[v >> 5] = incl;
  __syncthreads();
  int off = incl - n4, base = 0;
#pragma unroll
  for (int q = 0; q < 16; ++q) {
    const int n = wcnt[q];
    off += q < (v >> 5) ? n : 0;
    base += n;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if ((bits >> i) & 1u) {
      if (off % G == c) items[off / G] = 4 * v + i;
      ++off;
    }
  __syncthreads();
  const int nmine = base > c ? (base - c + G - 1) / G : 0;
  int nidx[8];
  float nwt[8];
  if (nmine > 0) p2s_meta(indices, weights, items[0], nidx, nwt);
#if PDL_ENTRY
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  if (v == 0) {
    const u32 cnt = *(volatile u32*)counter;
    parity = (int)((cnt >> grid_shift) & 1u);
    const u32 amount = (c == 0) ? ((1u << grid_shift) + 1u - (u32)G) : 1u;
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(counter), "r"(amount) : "memory");
  }
  __syncthreads();
  const int buf = parity;
  // (1) partials into the column owners' slabs of the token's group (this rank's own slab included); the next
  // token's slot rows / weights are loaded before this one's partial
  for (int k = 0; k < nmine; ++k) {
    const int tok = items[k], tg = tok / max_tokens, tl = tok % max_tokens;
    int idx[8];
    float wt[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) { idx[m] = nidx[m]; wt[m] = nwt[m]; }
    if (k + 1 < nmine) p2s_meta(indices, weights, items[k + 1], nidx, nwt);
    u32 w[4];
    partial512P(gemm, row_stride, rows, idx, wt, gv, eps, v, wsum, tot, scs, w);
    stsys4((char*)rs_peers[tg * GROUP + OWNER_OF(v)] + RSO(me, tl, v), w[0], w[1], w[2], w[3]);
  }
  // (2) this group's tokens on this rank's columns: token tl on CTA tl % G, team (tl / G) % GROUP of VPO threads
  {
    const int team = v / VPO, cv = gr * VPO + v % VPO;
    for (int tl = c + G * team; tl < max_tokens; tl += G * GROUP) {
      const u32 mask = srcmask[g * max_tokens + tl];
      if (mask == 0u) continue;
      const int nsrc = __popc(mask);  // <= TOP_K
      int src[TOP_K];
#pragma unroll
      for (int k = 0; k < TOP_K; ++k) src[k] = k < nsrc ? (int)__fns(mask, 0u, k + 1) : 0;
      u32 val[TOP_K][4];
      u32 stale = 0;
#pragma unroll
      for (int k = 0; k < TOP_K; ++k)
        if (k < nsrc) stale |= 1u << k;
      int it = 0;
      while (stale) {
        const u32 polled = stale;
#pragma unroll
        for (int k = 0; k < TOP_K; ++k)
          if ((polled >> k) & 1u) ldsys4(rs_local + RSO(src[k], tl, cv), val[k]);
        u32 ns = 0;
#pragma unroll
        for (int k = 0; k < TOP_K; ++k)
          if ((polled >> k) & 1u)
            if (val[k][0] == SENT || val[k][1] == SENT || val[k][2] == SENT || val[k][3] == SENT) ns |= 1u << k;
        stale = ns;
        if (++it > GUARD) { atomicOr(err, 1); it = 0; }
      }
#pragma unroll
      for (int k = 0; k < TOP_K; ++k)
        if (k < nsrc) st4(rs_local + RSO(src[k], tl, cv), SENT, SENT, SENT, SENT);
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < TOP_K; ++k) {
        if (k >= nsrc) break;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          acc[2 * m] = __fadd_rn(acc[2 * m], bflo(val[k][m]));
          acc[2 * m + 1] = __fadd_rn(acc[2 * m + 1], bfhi(val[k][m]));
        }
      }
      const u32 o0 = publishable(pack(acc[0], acc[1])), o1 = publishable(pack(acc[2], acc[3]));
      const u32 o2 = publishable(pack(acc[4], acc[5])), o3 = publishable(pack(acc[6], acc[7]));
      st4(ag_mc + AGO(tl, cv), o0, o1, o2, o3);
      *reinterpret_cast<uint4*>(out + (size_t)tl * H + cv * 8) = make_uint4(o0, o1, o2, o3);
    }
  }
  // (3) the other owners' columns of this CTA's tokens; a padded row (no slot anywhere) is zero
  for (int tl = c; tl < max_tokens; tl += G) {
    const u32 mask = srcmask[g * max_tokens + tl];
    uint4 o = make_uint4(0u, 0u, 0u, 0u);
    if (mask != 0u) {
      if (OWNER_OF(v) == gr) continue;  // (2) wrote this rank's columns
      u32 val[4];
      int it = 0;
      while (true) {
        ldsys4(ag_local + AGO(tl, v), val);
        if (!(val[0] == SENT || val[1] == SENT || val[2] == SENT || val[3] == SENT)) break;
        if (++it > GUARD) { atomicOr(err, 2); it = 0; }
      }
      st4(ag_local + AGO(tl, v), SENT, SENT, SENT, SENT);
      o = make_uint4(val[0], val[1], val[2], val[3]);
    }
    *reinterpret_cast<uint4*>(out + (size_t)tl * H + v * 8) = o;
  }
}
"""
)


class SharedEpFinalizeP2S:
    """``SRC_P2S`` on one rank (``FINALIZE_P2S``): its slabs (reduce-scatter ``[2][NS][max_tokens][4096 / G]`` BF16 per
    rank over the domain, gather ``[2][max_tokens][4096]`` over the group), counter and kernel; ``finalize`` as the
    one-shot's. Collective over the domain."""

    def __init__(
        self,
        domain_comm,
        group_comm,
        max_tokens: int,
        pdl: bool = True,
        grid: int = 0,
        rsqrt_ftz: bool = False,
        wred_desc: bool = True,
        fma_ss: bool = True,
        fma_acc: bool = False,
    ):
        from ..comm.shared_ep_domain import mcast_buffer

        self.n = domain_comm.Get_size()
        self.rank = domain_comm.Get_rank()
        gs = group_comm.Get_size()
        self.groups = self.n // gs
        self.g, self.gr = divmod(self.rank, gs)
        self.max_tokens = int(max_tokens)
        self.ns = 16 if self.n <= 16 else 32
        self.device = torch.device("cuda", torch.cuda.current_device())
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.grid = int(grid or P2S_GRID or sms * P2S_OCC)
        assert self.grid * P2S_ITEMS >= self.groups * self.max_tokens, (
            "P2S: too few CTAs for the call's tokens"
        )
        assert self.groups * self.max_tokens <= 2048 and self.max_tokens % 4 == 0, (
            "P2S: at most 2048 call rows, x4"
        )
        self.grid_shift = (self.grid - 1).bit_length()

        def alloc(comm, size, nbytes):
            h = mcast_buffer(comm, nbytes)
            words = nbytes // 4
            uc = [h.get_uc_buffer(p, (words,), torch.int32, 0) for p in range(size)]
            mc = h.get_mc_buffer((words,), torch.int32, 0)
            uc[comm.Get_rank()].fill_(-(2**31))
            return h, uc, mc

        self._rs = alloc(domain_comm, self.n, 2 * self.ns * self.max_tokens * (HIDDEN // gs) * 2)
        self._ag = alloc(group_comm, gs, 2 * self.max_tokens * HIDDEN * 2)
        self.rs_peers = torch.tensor(
            [t.data_ptr() for t in self._rs[1]], dtype=torch.int64, device=self.device
        )
        self.counter = torch.zeros(4, dtype=torch.int32, device=self.device)
        self.err = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.kernel = Kernel(
            self.device.index,
            self.ns,
            rsqrt_ftz,
            wred_desc,
            fma_ss,
            fma_acc,
            gs,
            src=SRC_P2S,
            entry=b"shared_ep_finalize_p2s",
            defines=(
                f"PDL_ENTRY={int(bool(pdl))}",
                "LEAN1S=1",
                f"ITEMS={P2S_ITEMS}",
                f"P2S_MINB={P2S_OCC}",
            ),
        )
        self.pdl = bool(pdl)
        torch.cuda.synchronize()
        domain_comm.Barrier()

    def finalize(
        self,
        gemm2_output: torch.Tensor,
        indices: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        srcmask: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if out is None:
            out = torch.empty((self.max_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device)
        rows = gemm2_output.shape[0]
        vp, ii, ll, ff = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
        vals = (
            gemm2_output.data_ptr(),
            int(gemm2_output.stride(0)) if rows > 1 else HIDDEN,
            rows,
            indices.data_ptr(),
            routing_weights.data_ptr(),
            norm_weight.data_ptr(),
            float(eps),
            out.data_ptr(),
            self.rs_peers.data_ptr(),
            self._rs[1][self.rank].data_ptr(),
            self._ag[2].data_ptr(),
            self._ag[1][self.gr].data_ptr(),
            srcmask.data_ptr(),
            self.counter.data_ptr(),
            self.err.data_ptr(),
            self.groups,
            self.g,
            self.gr,
            self.max_tokens,
            self.grid_shift,
        )
        types = (vp, ll, ii, vp, vp, vp, ff, vp, vp, vp, vp, vp, vp, vp, vp, ii, ii, ii, ii, ii)
        self.kernel.launch(
            self.grid,
            torch.cuda.current_stream().cuda_stream,
            vals,
            types,
            pdl=self.pdl,
            block=512,
            cluster=1,
        )
        return out
