# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""The MoE router logits and routing of the shared expert-parallel MoE (``shared_ep``): every rank routes the rows of
all ``d`` attention groups (``G`` ranks each: TEP4 / TEP8 / TEP16 groups).

``router_push``'s TP kernel (``WORLD = G``) with its exchange widened to the shared expert-parallel domain
(``N = G * d`` ranks):

* **Push** (``shared_ep_router_push``): rank ``r`` of group ``g`` computes the logits of experts ``[L r, L r + L)``
  (``L = 256 / G``) for its group's rows exactly as the TP push does (the same K tree for every ``G``, the same bits)
  and stores them once to the
  multicast address of every domain rank's gather slot (buffer, ``g * group_rows + row``, expert). The cluster-0
  leader also stores the group's valid row count for the call, tagged with the call's epoch, into every domain rank's
  header.
* **Routing** (``shared_ep_route_rows``, the push's programmatic dependent): one CTA per call row reads the row's group
  row count, then routes a valid row with the push's per-row epilogue (poll its 256 logits, reset, the routing
  method's selection, bit for bit ``_full_routing_kernel``) or marks a padded row (past its group's count: the padding
  of a smaller batch in a graph sized for ``group_rows``) ``-1`` with weight 0. Split mode (the default): the push
  only publishes and this kernel routes every row, so no CTA of the push waits and the push has no residency bound;
  on 16 and 32 ranks its chain is shorter than fused mode's. Fused mode (at most ``route_row_max`` rows per group):
  the push's CTAs route their own group's rows per row as the TP8 push does (every cluster resident), and this
  kernel the other groups' rows.

Every rank therefore holds the same ``[d * group_rows, 8]`` selection and weights (the call layout: group-major,
``group_rows`` per group), the input of ``shared_ep_assign``. The routing kernel triggers its own dependent at entry and
waits for the push before it ends, so a programmatic dependent that waits (``shared_ep_assign(pdl=True)``) sees every
row. Buffer parity: per-cluster call counters as in the TP8 push and per-CTA counters in the routing kernel; every
counter advances once per call on every rank. The header needs no reset: a reader waits for its call's epoch tag; two
parities keep a writer two calls ahead from overwriting a slot still to be read (the pool and finalize exchanges of a
layer bound how far any rank runs ahead).
"""

from __future__ import annotations

import ctypes
import os
from typing import Callable, Optional, Tuple

import torch

HIDDEN = 8192
EXPERTS = 256
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_PUSH_IDLE_EXIT=1`` (default off): in split mode the push's row blocks past the call's
#: rows (the grid is sized for ``group_rows``) exit after keeping their call counter in step instead of computing
#: logits of zero-filled rows; the published logits, the routing and every output are unchanged. ``=2``: they exit
#: before the dependency wait, so they do not hold SMs (about 100 KB of shared memory each) while the attention hop
#: runs, and the pool GEMM, the hop's other programmatic dependent, can become resident early.
IDLE_EXIT_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_PUSH_IDLE_EXIT"
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_PUSH_P16=1`` (default off): the push's K phase with 16 K parts per CTA and 4 x 4 logit
#: blocks (1.5 B of shared memory per FMA instead of 2); the same K tree per logit, so the same bits.
PUSH_P16 = os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_PUSH_P16", "").strip() == "1"
PUSH_OPTS = (b"-DP=16", b"-DEB=4") if PUSH_P16 else ()


def push_smem(cluster: int) -> int:
    """The push's dynamic shared memory: the [16][P][KP + 8] BF16 activation and [16][P][KP + 4] FP32 weight tiles."""
    parts = 16 if PUSH_P16 else 8
    kp = HIDDEN // cluster // parts
    return 16 * parts * (kp + 8) * 2 + 16 * parts * (kp + 4) * 4


TOP_K = 8
from ..comm.shared_ep_domain import GROUP, GROUP_SIZES, group_size_of  # noqa: E402

#: Groups a domain's header holds (``d`` <= 8: TEP4 x 8 on 32 ranks).
HDR_SLOTS = 8
SENTINEL_I32 = -1
BM = 16

SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#ifndef WORLD
#define WORLD 16
#endif
#ifndef CL
#define CL 16
#endif
#ifndef MAX_ROWS
#define MAX_ROWS 384
#endif
#ifndef SUB
#define SUB 4          // exact-product FMAs per leaf of the K tree
#endif
#define HID 8192
#define E 256
#define L (E / WORLD)  // experts of this rank
#define EG 16          // experts per cluster tile
#define NEG (L / EG)   // expert groups (clusters) per row block: 1 at TP16, 4 at TP4
#define BM 16          // rows per cluster tile
#define NL (BM * EG)   // 256 logits per cluster tile
#define NT 256         // threads per CTA
#ifndef P
#define P 8            // contiguous K parts of a CTA (adjacent lanes), combined by shuffles
#endif
#define RB 4           // rows of a thread's logit block
#ifndef EB
#define EB 2           // experts of a thread's logit block
#endif
#define KC (HID / CL)  // K per CTA
#define KP (KC / P)    // K per part
#define NCH (KP / 8)   // 8-element chunks per part
#define QW (KP + 4)    // padded weight part (floats): the 8 parts of an expert hit disjoint banks
#define QX (KP + 8)    // padded activation part (BF16): the 8 parts of a row hit disjoint banks
#define SENT 0xFFFFFFFFu
#ifndef HDR_SLOTS
#define HDR_SLOTS 8    // groups of a domain (the header: [2 parities][HDR_SLOTS] epoch-tagged row counts)
#endif
#ifndef TIMING
#define TIMING 0
#endif
#if TIMING
#define STAMP(i) do { if (t == 0) { u64 g_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_)); tmv[i] = g_; } } while (0)
#define FLUSH() do { if (t == 0 && timing) { for (int i_ = 0; i_ < 8; ++i_) timing[blockIdx.x * 8 + i_] = tmv[i_]; } } while (0)
#else
#define STAMP(i) do { } while (0)
#define FLUSH() do { } while (0)
#endif
static_assert(L % EG == 0 && (NCH & (NCH - 1)) == 0 && NT == (NL / (RB * EB)) * P && 8 % SUB == 0, "layout");
constexpr int ilog2(int n) { return n <= 1 ? 0 : 1 + ilog2(n / 2); }
static_assert(ilog2(NCH) < 6, "K tree depth");
#ifndef ROUTE
#define ROUTE 0
#endif
#ifndef IDLE_EXIT
#define IDLE_EXIT 0
#endif
#ifndef ROUTE_LAB
#define ROUTE_LAB 0
#endif
#if ROUTE
// The weight sum's shuffle partners (element xor distances), the routing kernel's tree for a [256] FP32 sum with 2
// elements per thread: ((p0+p1)+(p4+p5))+((p2+p3)+(p6+p7)). The lab build can try other orders.
#ifndef TREE_S0
#define TREE_S0 1
#endif
#ifndef TREE_S1
#define TREE_S1 4
#endif
#ifndef TREE_S2
#define TREE_S2 2
#endif
#define TOP_K 8
#define ROUTE_PARAMS , const float* bias, float eps, int* sel, float* wts
// tl.sigmoid at FP32, as Triton lowers it: 1 / (1 + exp(-x)), exp(y) = ex2.approx.f32(y * log2e), "/" = div.full.f32
__device__ __forceinline__ float sig_tri(float x) {
  const float y = __fmul_rn(-x, 1.44269504088896340736f);
  float e, s;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(y));
  const float d = __fadd_rn(1.0f, e);
  asm("div.full.f32 %0, %1, %2;" : "=f"(s) : "f"(1.0f), "f"(d));
  return s;
}
// _full_routing_kernel (EXPERTS 256, TORCH_ORDER off) on the [BM][E] logits tile lgb (shared), rows row0.. of the call.
// Warp w takes rows w and w + NW together (interleaved, independent chains); lane l holds experts l + 32 j. The top 8
// in 8 rounds of two warp reductions in hardware: the largest ordered ranked score (REDUX.MAX), then the lowest expert
// id among the lanes holding it (REDUX.MIN), which is the kernel's (score, 255 - id) order. Writes sel / wts rows
// [row0, min(row0 + BM, rows)).
#define NW (NT / 32)
#define RPW (BM / NW)  // rows per warp
static_assert(BM % NW == 0, "rows per warp");
__device__ __forceinline__ void route_block(const float* lgb, const float* bias_s, float eps, int row0, int rows,
                                            int* sel, float* wts, int t) {
  const int warp = t >> 5, lane = t & 31;
  if (row0 + warp >= rows) return;  // warp-uniform: the warp's first row is past the call (so are the others)
  u32 ord[RPW][8];
#pragma unroll
  for (int q = 0; q < RPW; ++q) {
    const float* rowp = lgb + (warp + q * NW) * E;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = lane + 32 * j;
      float r = __fadd_rn(sig_tri(rowp[e]), bias_s[e]);
      r = r == 0.0f ? 0.0f : r;  // signed zeros equal before the id tie-break
      const u32 b = __float_as_uint(r);
      ord[q][j] = (b >> 31) ? ~b : (b ^ 0x80000000u);
    }
  }
  u32 taken[RPW];
  int myid[RPW];
#pragma unroll
  for (int q = 0; q < RPW; ++q) { taken[q] = 0; myid[q] = 0; }
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) {
    u32 lb[RPW], lj[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) {  // this lane's best remaining: largest ord, the lowest j on a tie
      lb[q] = 0; lj[q] = 8;
#pragma unroll
      for (int j = 7; j >= 0; --j)
        if (!((taken[q] >> j) & 1u) && (lj[q] == 8 || ord[q][j] >= lb[q])) { lb[q] = ord[q][j]; lj[q] = j; }
    }
    u32 m[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) m[q] = __reduce_max_sync(0xffffffffu, lb[q]);
    u32 id[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q)
      id[q] = __reduce_min_sync(0xffffffffu, lb[q] == m[q] ? (u32)(lane + 32 * (int)lj[q]) : 0xffffffffu);
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
      if ((int)(id[q] & 31u) == lane) taken[q] |= 1u << (id[q] >> 5);
      if (lane == k) myid[q] = (int)id[q];
    }
  }
#pragma unroll
  for (int q = 0; q < RPW; ++q) {
    const int rr = warp + q * NW, grow = row0 + rr;
    const float* rowp = lgb + rr * E;
    const float p = lane < TOP_K ? sig_tri(rowp[myid[q]]) : 0.0f;
    float a = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, TREE_S0));
    a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, TREE_S1));
    a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, TREE_S2));
    const float denom = __fadd_rn(a, eps);
    if (lane < TOP_K && grow < rows) {
      sel[(long long)grow * TOP_K + lane] = myid[q];
      wts[(long long)grow * TOP_K + lane] = __fdiv_rn(p, denom);
    }
  }
}
#else
#define ROUTE_PARAMS
#endif

__device__ __forceinline__ float bf_lo(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(u32 w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint4 ld_poll(const void* p) {
  uint4 q;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
               : "l"(p) : "memory");
  return q; }
__device__ __forceinline__ void st_plain(void* p, uint4 q) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w)
               : "memory"); }
// 16-byte global -> shared copy (L2 only); src_bytes 0 zero-fills
__device__ __forceinline__ void cp16(void* sdst, const void* gsrc, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"((u32)__cvta_generic_to_shared(sdst)), "l"(gsrc), "r"(src_bytes) : "memory"); }
__device__ __forceinline__ bool stale4(uint4 q) { return (q.x == SENT) | (q.y == SENT) | (q.z == SENT) | (q.w == SENT); }
__device__ __forceinline__ u32 canon(float f) {
  const u32 b = __float_as_uint(f);
  return ((b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu)) ? 0x7fc00000u : b; }
__device__ __forceinline__ long long goff(u32 buf, int row, int col) {
  return (((long long)buf * MAX_ROWS + row) * E + col) * 4; }

#if ROUTE
// Per-row epilogue: calls of at most ROUTE_ROW_MAX rows route per row in every CTA of the cluster (CTA c: row
// 16 rb + c), instead of the leader epilogue above. Poll by 64 threads (one 16-byte vector each), then one expert per thread (sigmoid, ranked,
// ordered key into shared memory), then warp 0 selects with the same REDUX rounds and writes the row.
#ifndef ROUTE_ROW_MAX
#define ROUTE_ROW_MAX 64
#endif
static_assert(NT == E, "one expert per thread in the per-row epilogue");
__device__ __forceinline__ u32 ld_relaxed_gpu(const u32* p) {
  u32 v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v; }
__device__ __forceinline__ void route_row_cta(char* gather, u32 buf, int grow, float* out, float* scratch,
                                              const float* bias_s, float eps, int* sel, float* wts, int t) {
  float* lgr = scratch;                                  // [E] logits
  u32* ords = reinterpret_cast<u32*>(scratch + E);       // [E] ordered ranked keys
  float* scs = scratch + 2 * E;                          // [E] unbiased scores
  if (t < E / 4) {
    char* gp = gather + goff(buf, grow, 4 * t);
    uint4 q;
    do { q = ld_poll(gp); } while (stale4(q));
    st_plain(gp, make_uint4(SENT, SENT, SENT, SENT));
    st_plain(out + (long long)grow * E + 4 * t, q);
    *reinterpret_cast<uint4*>(lgr + 4 * t) = q;
  }
  __syncthreads();
  {
    const float s = sig_tri(lgr[t]);
    float r = __fadd_rn(s, bias_s[t]);
    r = r == 0.0f ? 0.0f : r;  // signed zeros equal before the id tie-break
    const u32 b = __float_as_uint(r);
    ords[t] = (b >> 31) ? ~b : (b ^ 0x80000000u);
    scs[t] = s;
  }
  __syncthreads();
  if (t >= 32) return;
  const int lane = t;
  u32 ord[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) ord[j] = ords[lane + 32 * j];
  u32 taken = 0;
  int myid = 0;
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) {
    u32 lb = 0, lj = 8;
#pragma unroll
    for (int j = 7; j >= 0; --j)
      if (!((taken >> j) & 1u) && (lj == 8 || ord[j] >= lb)) { lb = ord[j]; lj = j; }
    const u32 m = __reduce_max_sync(0xffffffffu, lb);
    const u32 id = __reduce_min_sync(0xffffffffu, lb == m ? (u32)(lane + 32 * (int)lj) : 0xffffffffu);
    if ((int)(id & 31u) == lane) taken |= 1u << (id >> 5);
    if (lane == k) myid = (int)id;
  }
  const float p = lane < TOP_K ? scs[myid] : 0.0f;
  float a = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, TREE_S0));
  a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, TREE_S1));
  a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, TREE_S2));
  const float denom = __fadd_rn(a, eps);
  if (lane < TOP_K) {
    sel[(long long)grow * TOP_K + lane] = myid;
    wts[(long long)grow * TOP_K + lane] = __fdiv_rn(p, denom);
  }
}
#endif
// A logit's K tree is one balanced binary tree over the 1024 8-element chunks of K (leaves: SUB exact-product FMAs
// from 0, the leaves of a chunk added in order; then chunks added pairwise): a thread adds its part's NCH contiguous
// chunks (binary-counter stack) for each logit of its RB x EB block, the P parts of a logit are added by shuffles
// (xor 1, 2, 4: adjacent lanes), the cluster leader adds the CL CTAs pairwise; then the multiplier. Any such split
// keeps the same tree, hence the same bits.
extern "C" __global__ void __launch_bounds__(NT)
shared_ep_router_push(const u16* x, const float* w, float scale, float* out, u32* rbcnt, char* gather,
                      char* gather_mc, int rows_arg, int rank, u64* timing ROUTE_PARAMS, int rowbase, u32* hdr_mc,
                      int hdr_slot, int group_rows, int publish_only, const int* rows_dev) {
  // The call's valid rows: rows_arg, or (rows_dev set, VALID_ROWS) the step's count at most rows_arg, read after the
  // dependency wait. Rows past it (graph padding, an idle group's dummy step) are published as padding: the header
  // carries the count, so every rank routes them -1 and no expert runs them.
  int rows = rows_arg;
#if TIMING
  u64 tmv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#endif
  extern __shared__ __align__(16) unsigned char dyn[];
  u16* xs = reinterpret_cast<u16*>(dyn);                          // [BM][P][QX] BF16
  float* ws = reinterpret_cast<float*>(dyn + BM * P * QX * 2);    // [EG][P][QW] FP32
#if ROUTE
  // TP8: the leader's routing tile ([BM][E] floats) reuses red, which CL < 16 makes smaller than that
  __shared__ __align__(16) float red[(CL * NL > BM * E) ? CL * NL : BM * E];
#else
  __shared__ __align__(16) float red[CL * NL];
#endif
  __shared__ __align__(16) float lg[NL];
  __shared__ u32 s_buf;
#if ROUTE
  static_assert(((CL * NL > BM * E) ? CL * NL : BM * E) >= BM * E, "the routing tile reuses red");
  __shared__ __align__(16) float bias_s[E];
#endif
  const int t = threadIdx.x, lane = t & 31;
  u32 crank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const int cid = blockIdx.x / CL;
  const int rb = cid / NEG, eg = cid % NEG;
  const int part = lane % P;
  const int blk = (t / 32) * (32 / P) + lane / P;     // logit block 0..31
  const int rg = blk / (EG / EB), eb = blk % (EG / EB);
  const int kb = (int)crank * KC;
  const int e0 = rank * L + eg * EG;  // first expert (row of w) of this cluster tile
#if IDLE_EXIT
  // publish-only call whose rows end before this row block (the grid is sized for group_rows, the call may carry
  // fewer): no logit to compute or publish. Keep the cluster's call counter in step (its parity is the buffer of every
  // later call) and leave; cluster-uniform, before any cluster barrier. First the blocks past the host rows (the
  // device count, VALID_ROWS, is at most rows_arg): IDLE_EXIT=2 leaves before the dependency wait, so such a block
  // holds no SM through the predecessor. Row block 0 never exits: its cluster 0 publishes the group's header (count +
  // epoch tag) that every rank's routing waits for, also for a call of 0 rows (VALID_ROWS: an idle group's dummy step).
  if (publish_only && rb > 0 && rb * BM >= rows_arg) {
#if IDLE_EXIT == 1
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    if (crank == 0 && t == 0) atomicAdd(rbcnt + cid, 1u);
    return;
  }
#endif
  STAMP(0);
  // every CTA of the cluster is running before any DSMEM store (the matching wait comes right before them)
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // the weight tile is immutable: its copy may precede the dependency wait
  for (int i = t; i < EG * (KC / 4); i += NT) {
    const int er = i / (KC / 4), k = (i % (KC / 4)) * 4;
    cp16(ws + (er * P + k / KP) * QW + k % KP, w + (long long)(e0 + er) * HID + kb + k, 16);
  }
#if ROUTE
  // the expert bias is a parameter (immutable): the leader stages it before the dependency wait as well
  if (t < E / 4) cp16(bias_s + 4 * t, bias + 4 * t, 16);  // every CTA: the per-row epilogue reads it
#endif
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (rows_dev) rows = min(max(*rows_dev, 0), rows_arg);
#if IDLE_EXIT
  // then the blocks past the device count (VALID_ROWS), known after the wait; every CTA of the cluster reads the same
  // count, so the exit stays cluster-uniform (no CTA waits on the cluster barrier), after the staged copies landed
  if (publish_only && rb > 0 && rb * BM >= rows) {
    asm volatile("cp.async.wait_all;" ::: "memory");
    if (crank == 0 && t == 0) atomicAdd(rbcnt + cid, 1u);
    return;
  }
#endif
  STAMP(1);
  if (crank == 0 && t == 0) {
    const u32 old = atomicAdd(rbcnt + cid, 1u);
    s_buf = old & 1u;
    if (cid == 0) {
      // this group's valid row count for the call, tagged with the call's epoch, into every domain rank's header
      const u32 tag = (((old & 0x7fffu) + 1u) << 16) | (u32)rows;
      asm volatile("st.global.b32 [%0], %1;" :: "l"(hdr_mc + (old & 1u) * HDR_SLOTS + hdr_slot), "r"(tag) : "memory");
    }
  }
  // the activation tile, after the wait (the predecessor wrote it); rows past the call zero-filled
  for (int i = t; i < BM * (KC / 8); i += NT) {
    const int rr = i / (KC / 8), k = (i % (KC / 8)) * 8;
    const int grow = rb * BM + rr;
    cp16(xs + (rr * P + k / KP) * QX + k % KP, x + (long long)(grow < rows ? grow : 0) * HID + kb + k,
         grow < rows ? 16 : 0);
  }
  asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  STAMP(2);
  float lvl[RB][EB][ilog2(NCH) + 1];
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    float xv[RB][8], wv[EB][8];
#pragma unroll
    for (int i = 0; i < RB; ++i) {
      const uint4 q = *reinterpret_cast<const uint4*>(xs + ((rg * RB + i) * P + part) * QX + 8 * c);
      xv[i][0] = bf_lo(q.x); xv[i][1] = bf_hi(q.x); xv[i][2] = bf_lo(q.y); xv[i][3] = bf_hi(q.y);
      xv[i][4] = bf_lo(q.z); xv[i][5] = bf_hi(q.z); xv[i][6] = bf_lo(q.w); xv[i][7] = bf_hi(q.w);
    }
#pragma unroll
    for (int j = 0; j < EB; ++j) {
      const float* src = ws + ((eb * EB + j) * P + part) * QW + 8 * c;
      const float4 wa = *reinterpret_cast<const float4*>(src), wb = *reinterpret_cast<const float4*>(src + 4);
      wv[j][0] = wa.x; wv[j][1] = wa.y; wv[j][2] = wa.z; wv[j][3] = wa.w;
      wv[j][4] = wb.x; wv[j][5] = wb.y; wv[j][6] = wb.z; wv[j][7] = wb.w;
    }
#pragma unroll
    for (int i = 0; i < RB; ++i)
#pragma unroll
      for (int j = 0; j < EB; ++j) {
        float v = 0.0f;
#pragma unroll
        for (int h = 0; h < 8 / SUB; ++h) {
          float leaf = 0.0f;
#pragma unroll
          for (int u = 0; u < SUB; ++u) leaf = __fmaf_rn(xv[i][h * SUB + u], wv[j][h * SUB + u], leaf);
          v = h == 0 ? leaf : __fadd_rn(v, leaf);
        }
#pragma unroll
        for (int b = 0; b <= ilog2(NCH); ++b) {
          if ((c >> b) & 1) {
            v = __fadd_rn(lvl[i][j][b], v);
          } else {
            lvl[i][j][b] = v;
            break;
          }
        }
      }
  }
  float pv[RB][EB];
#pragma unroll
  for (int i = 0; i < RB; ++i)
#pragma unroll
    for (int j = 0; j < EB; ++j) {
      float v = lvl[i][j][ilog2(NCH)];
#pragma unroll
      for (int m = 1; m < P; m *= 2) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
      pv[i][j] = v;
    }
  STAMP(3);
  // this CTA's partials into slots [crank][logit] of the leader's shared memory
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (part == 0) {
#pragma unroll
    for (int i = 0; i < RB; ++i)
#pragma unroll
      for (int j = 0; j < EB; ++j) {
        const u32 local = (u32)__cvta_generic_to_shared(&red[(int)crank * NL + (rg * RB + i) * EG + eb * EB + j]);
        u32 remote;
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(remote) : "r"(local));
        asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(remote), "f"(pv[i][j]) : "memory");
      }
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  STAMP(4);
#if ROUTE
  // per-row epilogue: every CTA of the row block's NEG clusters routes one row (TP8: CTA (eg, crank) takes row eg CL + crank)
  const bool per_row = !publish_only && NEG * CL == BM && rows <= ROUTE_ROW_MAX;
  if (crank != 0 && !per_row) { FLUSH(); return; }
  u32 buf = 0;
  if (crank == 0) {
#else
  if (crank != 0) { FLUSH(); return; }
#endif
  // ---- leader: the CL splits pairwise, the multiplier, publication; expert group 0 then takes the block's rows ----
  {
    float v[CL];
#pragma unroll
    for (int s = 0; s < CL; ++s) v[s] = red[s * NL + t];
#pragma unroll
    for (int span = 1; span < CL; span *= 2)
#pragma unroll
      for (int s = 0; s < CL; s += 2 * span) v[s] = __fadd_rn(v[s], v[s + span]);
    lg[t] = __fmul_rn(v[0], scale);
  }
  __syncthreads();
#if ROUTE
  buf = s_buf;
#else
  const u32 buf = s_buf;
#endif
  if (t < NL / 4) {
    const int rr = t / (EG / 4), cc = (t % (EG / 4)) * 4;
    const int grow = rb * BM + rr;
    if (grow < rows) {
      const float* src = &lg[rr * EG + cc];
      st_plain(gather_mc + goff(buf, rowbase + grow, e0 + cc),
               make_uint4(canon(src[0]), canon(src[1]), canon(src[2]), canon(src[3])));
    }
  }
#if ROUTE
  }
#endif
  STAMP(5);
#if ROUTE
  if (publish_only) {  // shared_ep_route_rows routes every row of the call
    FLUSH();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    return;
  }
  if (per_row) {
    // the buffer parity from the cluster's call counter: the leader's atomic precedes the cluster barrier (release /
    // acquire), and the next call's atomic waits for this grid (griddepcontrol.wait)
    if (crank != 0) buf = (ld_relaxed_gpu(rbcnt + cid) - 1u) & 1u;
    // the dependent (the other groups' routing) reads nothing this grid writes: let it start now
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const int grow = rb * BM + eg * CL + (int)crank;
    if (grow < rows) {
      route_row_cta(gather, buf, rowbase + grow, out, red, bias_s, eps, sel, wts, t);
    } else if (grow < group_rows && t < TOP_K) {
      sel[(long long)(rowbase + grow) * TOP_K + t] = -1;
      wts[(long long)(rowbase + grow) * TOP_K + t] = 0.0f;
    }
    FLUSH();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    return;
  }
#endif
  if (eg != 0) { FLUSH(); return; }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // the block's rows: BM x 256 FP32 = 1024 vectors, 4 per thread, all polls in flight
  constexpr int PV = BM * E / 4 / NT;
  uint4 q[PV];
  char* gp[PV];
  u32 pend = 0;
#pragma unroll
  for (int i = 0; i < PV; ++i) {
    const int v = t + i * NT;
    const int grow = rb * BM + v / (E / 4);
    gp[i] = gather + goff(buf, rowbase + (grow < rows ? grow : 0), (v % (E / 4)) * 4);
    if (grow < rows) pend |= 1u << i;
  }
  const u32 on = pend;
  while (pend) {
#pragma unroll
    for (int i = 0; i < PV; ++i)
      if ((pend >> i) & 1u) q[i] = ld_poll(gp[i]);
    u32 next = 0;
#pragma unroll
    for (int i = 0; i < PV; ++i)
      if (((pend >> i) & 1u) && stale4(q[i])) next |= 1u << i;
    pend = next;
  }
  STAMP(6);
  const uint4 S4 = make_uint4(SENT, SENT, SENT, SENT);
#pragma unroll
  for (int i = 0; i < PV; ++i) {
    if (!((on >> i) & 1u)) continue;
    const int v = t + i * NT;
    st_plain(gp[i], S4);
    st_plain(out + (long long)(rowbase + rb * BM + v / (E / 4)) * E + (v % (E / 4)) * 4, q[i]);
  }
  STAMP(7);
#if ROUTE
  // the block's rows into the (consumed) split-partial buffer, then the routing method's selection
  {
    float* lgb = red;
#pragma unroll
    for (int i = 0; i < PV; ++i) {
      if (!((on >> i) & 1u)) continue;
      const int v = t + i * NT;
      *reinterpret_cast<uint4*>(lgb + (v / (E / 4)) * E + (v % (E / 4)) * 4) = q[i];
    }
    __syncthreads();
    route_block(lgb, bias_s, eps, rowbase + rb * BM, rowbase + rows, sel, wts, t);
    for (int idx = t; idx < BM * TOP_K; idx += NT) {
      const int grow = rb * BM + idx / TOP_K;
      if (grow >= rows && grow < group_rows) {
        sel[(long long)(rowbase + grow) * TOP_K + idx % TOP_K] = -1;
        wts[(long long)(rowbase + grow) * TOP_K + idx % TOP_K] = 0.0f;
      }
    }
  }
#endif
  FLUSH();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}


#if ROUTE
// The call's rows: one CTA of E threads per row of every group but ``skip`` (-1: every group). The CTA's own call
// counter gives the call's parity and epoch; it reads the group's epoch-tagged row count, routes a valid row as the
// push's per-row epilogue does (poll, reset, the routing method's selection) and marks a padded row's slots -1.
// ``total``: the call's routed rows (the grid size).
extern "C" __global__ void __launch_bounds__(NT)
shared_ep_route_rows(char* gather, const u32* hdr, u32* cnt, float* out, const float* bias, float eps, int* sel,
                     float* wts, int skip, int group_rows, int total) {
  __shared__ __align__(16) float scratch[3 * E];
  __shared__ __align__(16) float bias_s[E];
  __shared__ u32 s_word[2];
  const int t = threadIdx.x;
  // the dependent (the placement) waits for this grid; this grid waits for the push (its PDL primary) before it
  // ends, so the placement sees both grids' rows
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  bias_s[t] = bias[t];
  // the CTA's call counter: advanced once per call (the grid is fixed per router object)
  u32 old = 0u;
  if (t == 0) old = atomicAdd(cnt + blockIdx.x, 1u);
  const int j = blockIdx.x;
  const int og0 = j / group_rows, r = j % group_rows;
  const int og = (skip >= 0 && og0 >= skip) ? og0 + 1 : og0;
  if (t == 0) {
    const u32 buf = old & 1u;
    const u32 tag = (old & 0x7fffu) + 1u;
    u32 v;
    do {
      asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(hdr + buf * HDR_SLOTS + og) : "memory");
    } while ((v >> 16) != tag);
    s_word[0] = buf;
    s_word[1] = v & 0xffffu;
  }
  __syncthreads();
  const u32 buf = s_word[0];
  const int n = (int)s_word[1];
  const int crow = og * group_rows + r;
  if (r >= n) {
    if (t < TOP_K) {
      sel[(long long)crow * TOP_K + t] = -1;
      wts[(long long)crow * TOP_K + t] = 0.0f;
    }
  } else {
    route_row_cta(gather, buf, crow, out, scratch, bias_s, eps, sel, wts, t);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
#endif
#if ROUTE_LAB
// Lab entry (one GPU, no exchange): the same routing on [rows, 256] FP32 logits from global memory, one CTA per 16-row
// block, the tile staged as the push's leader stages it.
extern "C" __global__ void __launch_bounds__(NT)
route_lab(const float* logits, const float* bias, float eps, int* sel, float* wts, int rows) {
  __shared__ __align__(16) float lgb[BM * E];
  __shared__ __align__(16) float bias_s[E];
  const int t = threadIdx.x, row0 = blockIdx.x * BM;
  if (t < E / 4) *reinterpret_cast<float4*>(bias_s + 4 * t) = *reinterpret_cast<const float4*>(bias + 4 * t);
  for (int v = t; v < BM * E / 4; v += NT) {
    const int grow = row0 + v / (E / 4);
    if (grow < rows)
      *reinterpret_cast<float4*>(lgb + 4 * v) = *reinterpret_cast<const float4*>(logits + (long long)row0 * E + 4 * v);
  }
  __syncthreads();
  route_block(lgb, bias_s, eps, row0, rows, sel, wts, t);
}
#endif
"""


def _chk(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"shared_ep_router: CUDA/NVRTC error {r!r}")
    return r[1] if len(r) == 2 else r[1:]


class SharedEpRouterPush:
    """One rank's router push and routing over a shared expert-parallel domain (collective construction).

    ``domain_comm``: the domain's MPI communicator (group-major ranks); ``group_rows``: rows per group in the call
    layout (8 x the group's maximum batch); ``group_size``: ranks per attention group (default: the domain's own,
    else 8).
    """

    def __init__(
        self,
        domain_comm,
        group_rows: int,
        cluster: int = 8,
        route_row_max: int = 64,
        split_route: bool = True,
        group_size: int = 0,
        idle_exit: Optional[int] = None,
    ):
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        from ..comm.shared_ep_domain import mcast_buffer

        self.cu = cu
        self.n = domain_comm.Get_size()
        self.rank = domain_comm.Get_rank()
        gs = int(group_size) or group_size_of(domain_comm, GROUP)
        assert gs in GROUP_SIZES, f"shared_ep_router: attention groups of {gs} ranks"
        self.group_size = gs
        assert self.n % gs == 0 and self.n // gs <= HDR_SLOTS
        self.groups = self.n // gs
        self.g, self.gr = divmod(self.rank, gs)
        self.group_rows = int(group_rows)
        self.max_rows = self.groups * self.group_rows
        self.cluster = cluster
        self.device = torch.device("cuda", torch.cuda.current_device())
        gather_bytes = 2 * self.max_rows * EXPERTS * 4
        size = gather_bytes + 2 * HDR_SLOTS * 4 + 256
        self._h = mcast_buffer(domain_comm, size)
        words = size // 4
        self._uc = self._h.get_uc_buffer(self.rank, (words,), torch.int32, 0)
        self._mc = self._h.get_mc_buffer((words,), torch.int32, 0)
        self._uc[: gather_bytes // 4].fill_(SENTINEL_I32)
        self._uc[gather_bytes // 4 :].zero_()
        self.gather, self.gather_mc = self._uc.data_ptr(), self._mc.data_ptr()
        self.hdr, self.hdr_mc = self.gather + gather_bytes, self.gather_mc + gather_bytes
        major, minor = torch.cuda.get_device_capability(self.device)
        prog = _chk(nvrtc.nvrtcCreateProgram(SRC.encode(), b"shared_ep_router.cu", 0, [], []))
        opts = [
            f"--gpu-architecture=sm_{major}{minor}".encode(),
            b"-std=c++17",
            b"-default-device",
            f"-DWORLD={gs}".encode(),
            f"-DCL={cluster}".encode(),
            f"-DMAX_ROWS={self.max_rows}".encode(),
            f"-DHDR_SLOTS={HDR_SLOTS}".encode(),
            b"-DTIMING=0",
            b"-DROUTE=1",
            f"-DROUTE_ROW_MAX={route_row_max}".encode(),
            *PUSH_OPTS,
        ]
        if idle_exit is None:
            raw = os.environ.get(IDLE_EXIT_ENV, "").strip()
            idle_exit = int(raw) if raw in ("1", "2") else 0
        self.idle_exit = int(idle_exit) if split_route else 0
        if self.idle_exit:
            opts.append(f"-DIDLE_EXIT={self.idle_exit}".encode())
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(r[0]) != 0:
            n = _chk(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(
                "shared_ep_router NVRTC compile failed:\n" + log.decode(errors="replace")
            )
        n = _chk(nvrtc.nvrtcGetCUBINSize(prog))
        cubin = b" " * n
        _chk(nvrtc.nvrtcGetCUBIN(prog, cubin))
        self.module = _chk(cu.cuModuleLoadData(cubin))
        self.fn_push = _chk(cu.cuModuleGetFunction(self.module, b"shared_ep_router_push"))
        self.fn_route = _chk(cu.cuModuleGetFunction(self.module, b"shared_ep_route_rows"))
        self.dyn_smem = push_smem(cluster)
        attr = cu.CUfunction_attribute
        if cluster > 8:
            _chk(
                (
                    cu.cuFuncSetAttribute(
                        self.fn_push, attr.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1
                    )[0],
                    None,
                )
            )
        _chk(
            (
                cu.cuFuncSetAttribute(
                    self.fn_push,
                    attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    self.dyn_smem,
                )[0],
                None,
            )
        )
        self.neg = (EXPERTS // gs) // 16
        self.clusters = (self.group_rows + BM - 1) // BM * self.neg
        self.rbcnt = torch.zeros(self.clusters, dtype=torch.int32, device=self.device)
        # split: the push only publishes and shared_ep_route_rows routes every row (no CTA of the push waits, so no
        # residency bound); fused: the push routes its group's rows per row (<= route_row_max rows, every cluster
        # resident) and shared_ep_route_rows the other groups' rows
        self.split = bool(split_route)
        assert self.split or self.group_rows <= route_row_max, (
            "fused routing keeps at most route_row_max rows resident"
        )
        # fused mode's per-row routing needs NEG * CL == 16 rows per cluster tile (TEP8 groups); other sizes split
        assert self.split or self.neg * cluster == BM, (
            "fused routing is written for groups of 8 ranks"
        )
        self.route_rows = (self.groups if self.split else self.groups - 1) * self.group_rows
        self.route_ctas = self.route_rows
        self.cnt_route = torch.zeros(max(1, self.route_ctas), dtype=torch.int32, device=self.device)
        torch.cuda.synchronize()
        domain_comm.Barrier()

    def _launch(self, fn, grid, threads, cluster, smem, vals, types, pdl=False):
        cu = self.cu
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = threads, 1, 1
        cfg.sharedMemBytes = smem
        cfg.hStream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        attrs = []
        if cluster > 1:
            a = cu.CUlaunchAttribute()
            a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = cluster, 1, 1
            attrs.append(a)
        if pdl:
            a = cu.CUlaunchAttribute()
            a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            a.value.programmaticStreamSerializationAllowed = 1
            attrs.append(a)
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        _chk((cu.cuLaunchKernelEx(cfg, fn, (vals, types), 0)[0], None))

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: float,
        bias: torch.Tensor,
        eps: float,
        rows: int,
        out: Optional[torch.Tensor] = None,
        sel: Optional[torch.Tensor] = None,
        wts: Optional[torch.Tensor] = None,
        pdl: bool = True,
        rows_dev: Optional[torch.Tensor] = None,
        after_push: Optional[Callable[[], object]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``x`` [>= rows, 8192] BF16: the own group's rows (``rows`` valid); ``weight`` [256, 8192] FP32; ``bias``
        [256] FP32. Returns the call's ``(logits [d*group_rows, 256], selected [.., 8] int32, weights [.., 8])``.
        ``pdl``: the push is its predecessor's programmatic dependent (it waits before reading ``x``); the other
        groups' routing always is the push's, and a programmatic dependent of this call that waits sees every row.
        ``rows_dev``: optional int32 device scalar, this step's valid rows (``<= rows``; read by the push after its
        dependency wait); the call's other rows are routed as padding (-1) on every rank. ``after_push``: called on
        the host between the push's launch and the routing grid's (stream work there must not break the routing's
        programmatic edge: an event record and work on another stream)."""
        dev = x.device
        if out is None:
            out = torch.empty((self.max_rows, EXPERTS), dtype=torch.float32, device=dev)
        if sel is None:
            sel = torch.empty((self.max_rows, TOP_K), dtype=torch.int32, device=dev)
        if wts is None:
            wts = torch.empty((self.max_rows, TOP_K), dtype=torch.float32, device=dev)
        vp, ff, ii = ctypes.c_void_p, ctypes.c_float, ctypes.c_int
        vals = (
            x.data_ptr(),
            weight.data_ptr(),
            float(scale),
            out.data_ptr(),
            self.rbcnt.data_ptr(),
            self.gather,
            self.gather_mc,
            int(rows),
            self.gr,
            0,
            bias.data_ptr(),
            float(eps),
            sel.data_ptr(),
            wts.data_ptr(),
            self.g * self.group_rows,
            self.hdr_mc,
            self.g,
            self.group_rows,
            int(self.split),
            0 if rows_dev is None else rows_dev.data_ptr(),
        )
        types = (vp, vp, ff, vp, vp, vp, vp, ii, ii, vp, vp, ff, vp, vp, ii, vp, ii, ii, ii, vp)
        self._launch(
            self.fn_push,
            self.clusters * self.cluster,
            256,
            self.cluster,
            self.dyn_smem,
            vals,
            types,
            pdl,
        )
        if after_push is not None:
            after_push()
        self._launch_route(out, bias, eps, sel, wts, -1 if self.split else self.g)
        return out, sel, wts

    def _launch_route(self, out, bias, eps, sel, wts, skip: int) -> None:
        """``shared_ep_route_rows`` over the call's other-group (split: all) rows, the push's programmatic dependent."""
        if not self.route_ctas:
            return
        vp, ff, ii = ctypes.c_void_p, ctypes.c_float, ctypes.c_int
        vals = (
            self.gather,
            self.hdr,
            self.cnt_route.data_ptr(),
            out.data_ptr(),
            bias.data_ptr(),
            float(eps),
            sel.data_ptr(),
            wts.data_ptr(),
            int(skip),
            self.group_rows,
            self.route_rows,
        )
        types = (vp, vp, vp, vp, vp, ff, vp, vp, ii, ii, ii)
        self._launch(self.fn_route, self.route_ctas, 256, 1, 0, vals, types, True)
