# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Route tail of a 129..256-row TEP8 decode call in one CUDA kernel (``MUSESPARK_OPEN_TEP8_ROUTE_TAIL=wide_cuda``).

After the BF16x3 router GEMM (its split-K partials), one CTA of 16 warps per row:

1. the row's split-K sum: warps 4b..4b+3 reduce logits [64 b, 64 b + 64) with the served sum program's thread layout
   (float4 loads of eight splits per thread);
2. threads 0..255 take one logit each (the multiplier, ``tl.sigmoid``'s FP32 lowering, ranked score, ordered key);
3. warp 0 selects the row's top 8 (eight warp arg-max rounds, ties to the lowest id), orders them as configured and
   writes the selection and FP32 weights; its lanes add the row's experts to the call's census (a per-layer
   control block);
4. the last CTA to arrive places the step from the census (``ring_buddy_assign``'s balanced count rule, as its wide
   program), writes every expert's local id, the CTA offsets and the CTA tables, and raises a flag;
5. every CTA's warp 0 waits for the flag and writes its row's local ids, BF16 weights and prerouted table entries
   (row positions inside an expert from per-expert counters), fences them, and releases FC1.

Every floating-point reduction reproduces the served Triton kernels' order (derived from their TTGIR layouts and
checked on device):

* ``router_gemm._router_gemm_sum_kernel`` at 38 splits ([64, 64] tile, 4 warps, sizePerThread [1, 4],
  threadsPerWarp [2, 16]): split ``s = 8 r + 2 w + y``; per (w, y) a pairwise tree over r, then ``y`` (lane xor 16),
  then warps ``(c0 + c2) + (c1 + c3)``; masked splits are ``+0.0`` as the masked load gives them; then ``* scale``;
* ``_full_routing_kernel`` default order: ``((p0+p1)+(p4+p5))+((p2+p3)+(p6+p7))`` (the router push's step A);
* ``_full_routing_kernel`` ``TORCH_ORDER``: the selection ordered above-threshold first, then by id;
  ``((p0+p4)+(p2+p6))+((p1+p5)+(p3+p7))``;
* ``tl.sigmoid`` at FP32 as Triton lowers it (``ex2.approx.f32``, ``div.full.f32``), ``div.rn`` for the weights,
  round-to-nearest-even for the BF16 weights.

The control block (one per layer, zero between calls; the last CTA to leave clears it) holds the census, the placement
it broadcasts, the CTA offsets, the per-expert row counters and the arrival / departure / flag words. Every CTA must
be resident at once (one per row, 512 threads; two per SM).
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Dict

import torch

from .ring_buddy_assign import BLOCK, EXPERTS, META_FIELDS, RANKS, TOP_K, meta_sizes

SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
#ifndef TIMING
#define TIMING 0
#endif
#if TIMING
#define STAMP(i) do { if (threadIdx.x == 0) { u64 g_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_)); \
  timing_buf[blockIdx.x * 8 + (i)] = g_; } } while (0)
#define TPARAM , u64* timing_buf
#else
#define STAMP(i) do { } while (0)
#define TPARAM
#endif
#define E 256
#define WPC 1
// S4, the placement, by mode: PLACE_RING (ring_buddy_assign's balanced count rule; window 64) or PLACE_ONLINE (the
// online replicas' min-max assignment over the layer's replica table; window 32 + R), each a warp-level function of the
// step's census. PLACE_ONLINE includes place_online.cuh (the online-replica side's port of assignKernel's steps 2-5):
//   __device__ int place_online(const int cnt[8], const int* table, int rank, int window, int loc[8],
//                               int* st_load, int* st_after, int split = 1, int member = 0, short* dest = nullptr);
// run by one full warp; lane l holds experts l + 32 q (q = 0..7): cnt = the step's slots per expert (> 0: present),
// loc = the expert's local id (own e - 32 rank, replica 32 + slot, < window when this rank runs it; anything else an
// id in [window, 256)), st_* = lanes 0..7's rank loads before / after (the stats words 0..15). A pure integer function
// of (cnt > 0, table, rank): every rank derives the same partition.
#define PLACE_RING 0
#define PLACE_ONLINE 1
#ifndef PLACE_MODE
#define PLACE_MODE PLACE_RING
#endif
#if PLACE_MODE == PLACE_ONLINE
#include "place_online.cuh"
#endif
#define C_COUNTS 0
#define C_LOCAL 256
#define C_POS 512
#define C_OFF 576
#define C_ARRIVE 640
#define C_DEPART 641
#define C_FLAG 642
__device__ __forceinline__ float sig_tri(float x) {
  const float y = __fmul_rn(-x, 1.44269504088896340736f);
  float e, s;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(y));
  const float d = __fadd_rn(1.0f, e);
  asm("div.full.f32 %0, %1, %2;" : "=f"(s) : "f"(1.0f), "f"(d));
  return s;
}
__device__ __forceinline__ float ldcg(const float* p) { return __ldcg(p); }
// FP32 -> BF16, round to nearest even (the weights are finite)
__device__ __forceinline__ unsigned short bf16_rn(float f) {
  const u32 u = __float_as_uint(f);
  return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ int ld_acq(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ int ld_cg_i(const int* p) {
  int v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }

extern "C" __global__ void __launch_bounds__(512, 2)
route_tail_wide(const float* __restrict__ partials, int splits, float scale, const float* __restrict__ bias,
                float eps, float* logits, int* sel, float* wts, int* local_ids, unsigned short* wbf, int* stats,
                int* e2p, int* p2t, int* c2b, int* c2m, int* nnc, int* tnp, int* ctl, int rows, int rank, int tile,
                int torch_order, const int* __restrict__ table, int* counts_acc, int window TPARAM) {
  // one CTA (16 warps) per row: warps 4b..4b+3 reduce logits [64 b, 64 b + 64) as the sum kernel's program does;
  // threads 0..255 then take one logit each (sigmoid, ranked, key); warp 0 selects, places, writes the row's slots
  __shared__ __align__(16) float red[4][E];
  __shared__ __align__(16) float scores[E];
  __shared__ __align__(16) float ranks_s[E];
  __shared__ __align__(16) u32 ords[E];
  __shared__ int lcnt[64];  // S5: the step's rows per local expert (window <= 64)
  const int t = threadIdx.x, lane = t & 31;
  const int row = blockIdx.x;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  STAMP(0);
  {
    const int blk = t >> 7, w = (t >> 5) & 3, y = lane >> 4, o = blk * 64 + (lane & 15) * 4;
    const long long size = (long long)rows * E;
    const float* base = partials + (long long)row * E + o;
    float4 v[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int s = 8 * r + 2 * w + y;
      v[r] = s < splits ? __ldcg(reinterpret_cast<const float4*>(base + (long long)s * size))
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float c[4];
#define TREE8(F) __fadd_rn(__fadd_rn(__fadd_rn(v[0].F, v[1].F), __fadd_rn(v[2].F, v[3].F)), \
                           __fadd_rn(__fadd_rn(v[4].F, v[5].F), __fadd_rn(v[6].F, v[7].F)))
    c[0] = TREE8(x); c[1] = TREE8(y); c[2] = TREE8(z); c[3] = TREE8(w);
#undef TREE8
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] = __fadd_rn(c[i], __shfl_xor_sync(0xffffffffu, c[i], 16));
    if (y == 0) *reinterpret_cast<float4*>(&red[w][o]) = make_float4(c[0], c[1], c[2], c[3]);
  }
  __syncthreads();
  if (t < E) {
    const float lg = __fmul_rn(__fadd_rn(__fadd_rn(red[0][t], red[2][t]), __fadd_rn(red[1][t], red[3][t])), scale);
    logits[(long long)row * E + t] = lg;
    const float sc = sig_tri(lg);
    scores[t] = sc;
    float r = __fadd_rn(sc, bias[t]);
    r = r == 0.0f ? 0.0f : r;  // signed zeros equal before the id tie-break
    ranks_s[t] = r;
    const u32 b = __float_as_uint(r);
    ords[t] = (b >> 31) ? ~b : (b ^ 0x80000000u);
  }
  __syncthreads();
  STAMP(1);
  if (t >= 32) return;
  // warp 0 from here on
  u32 ord[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) ord[q] = ords[lane + 32 * q];
  // top 8 of (ordered ranked, 255 - id): eight rounds of the largest key, ties to the lowest id
  int myid = 0;
  u32 taken = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    u32 lb = 0, lj = 8;
#pragma unroll
    for (int j = 7; j >= 0; --j)
      if (!((taken >> j) & 1u) && (lj == 8 || ord[j] >= lb)) { lb = ord[j]; lj = j; }
    const u32 m = __reduce_max_sync(0xffffffffu, lb);
    const u32 id = __reduce_min_sync(0xffffffffu, lb == m ? (u32)(lane + 32 * (int)lj) : 0xffffffffu);
    if ((int)(id & 31u) == lane) taken |= 1u << (id >> 5);
    if (lane == k) myid = (int)id;
  }
  float a, p;
  if (torch_order) {
    // above-threshold experts first, then the threshold ties, each by id (topk(sorted=False)'s gather order)
    const float mine = ranks_s[myid];
    const float thr = __shfl_sync(0xffffffffu, mine, 7);
    const int key = (mine > thr ? 0 : 256) + myid;
    int pos = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int other = __shfl_sync(0xffffffffu, key, k);
      pos += (lane < 8 && other < key) ? 1 : 0;
    }
    int idt = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const unsigned b = __ballot_sync(0xffffffffu, lane < 8 && pos == k);
      const int v = __shfl_sync(0xffffffffu, myid, __ffs(b) - 1);
      if (lane == k) idt = v;
    }
    myid = idt;
    p = lane < 8 ? scores[myid] : 0.0f;
    a = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 4));
    a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, 2));
    a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, 1));
  } else {
    p = lane < 8 ? scores[myid] : 0.0f;
    a = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 1));
    a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, 4));
    a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, 2));
  }
  const float myw = __fdiv_rn(p, __fadd_rn(a, eps));
  if (lane < 8) {
    sel[row * 8 + lane] = myid;
    wts[row * 8 + lane] = myw;
    atomicAdd(ctl + C_COUNTS + myid, 1);
  }
  STAMP(2);
  __threadfence();
  int old = 0;
  if (lane == 0) old = atomicAdd(ctl + C_ARRIVE, 1);
  const bool last = __shfl_sync(0xffffffffu, old, 0) == (int)gridDim.x - 1;
  STAMP(3);
  if (last) {
    __threadfence();
    // S3 -> S4: the census, expert e = 32 q + lane (block q, local index lane)
    int cnt[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) cnt[q] = ld_cg_i(ctl + C_COUNTS + lane + 32 * q);
    int loc[8];
    int st_load = 0, st_after = 0;
#if PLACE_MODE == PLACE_RING
    {
      unsigned word[8];
      int load[8];
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        word[q] = __ballot_sync(0xffffffffu, cnt[q] > 0);
        load[q] = __popc(word[q]);
      }
      // lane r < 8: the arcs ending at block r; T = the largest need over every arc; x[r] = the smallest flow
      int arcs[8];
      int need = 0;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        int v = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) v += ((lane - q + 8) & 7) <= n ? load[q] : 0;
        arcs[n] = v;
        const int span = n + 1;
        const int nd = span == 8 ? (v + 7) / 8 : (v + span) / (span + 1);
        need = nd > need ? nd : need;
      }
      const int tmax = (int)__reduce_max_sync(0xffffffffu, lane < 8 ? (unsigned)need : 0u);
      int xr = 0;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int v = arcs[n] - (n + 1) * tmax;
        xr = v > xr ? v : xr;
      }
      int x[8];
#pragma unroll
      for (int q = 0; q < 8; ++q) x[q] = __shfl_sync(0xffffffffu, xr, q);
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int above = __popc((word[q] >> lane) >> 1);
        const int er = (q + (above < x[q] ? 1 : 0)) & 7;
        const int e = 32 * q + lane;
        loc[q] = er == rank ? (q == rank ? lane : 32 + lane) : 64 + e % 192;
      }
      st_load = load[0];
#pragma unroll
      for (int q = 1; q < 8; ++q) if (q == lane) st_load = load[q];
      st_after = st_load - xr + __shfl_sync(0xffffffffu, xr, (lane + 7) & 7);
    }
#else
    place_online(cnt, table, rank, window, loc, &st_load, &st_after);
#endif
    // S5 (every mode): the local ids, each local expert's rows (a local id names one expert), the census cleared
    lcnt[lane] = 0;
    lcnt[32 + lane] = 0;
    __syncwarp();
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int e = 32 * q + lane;
      ctl[C_LOCAL + e] = loc[q];
      if (loc[q] < window) lcnt[loc[q]] = cnt[q];
      if (counts_acc != nullptr && cnt[q] > 0) atomicAdd(counts_acc + e, 1);
      ctl[C_COUNTS + e] = 0;
    }
    __syncwarp();
    const int own_cnt = lcnt[lane], pred_cnt = 32 + lane < window ? lcnt[32 + lane] : 0;
    const int own_t = (own_cnt + tile - 1) / tile, pred_t = (pred_cnt + tile - 1) / tile;
    int inc_o = own_t, inc_p = pred_t;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const int vo = __shfl_up_sync(0xffffffffu, inc_o, d), vp = __shfl_up_sync(0xffffffffu, inc_p, d);
      if (lane >= d) { inc_o += vo; inc_p += vp; }
    }
    const int tot_o = __shfl_sync(0xffffffffu, inc_o, 31);
    const int off_o = inc_o - own_t, off_p = tot_o + inc_p - pred_t;
    const int total = tot_o + __shfl_sync(0xffffffffu, inc_p, 31);
    ctl[C_OFF + lane] = off_o;
    ctl[C_OFF + 32 + lane] = off_p;
    ctl[C_POS + lane] = 0;
    ctl[C_POS + 32 + lane] = 0;
    __threadfence();
    __syncwarp();
    if (lane == 0) atomicExch(ctl + C_FLAG, 1);
    STAMP(4);
    // the CTA tables and stats (read by FC1 only): after the broadcast, before this CTA's release
    for (int k = 0; k < own_t; ++k) {
      const int c = off_o + k;
      c2b[c] = lane;
      c2m[c] = min((c + 1) * tile, off_o * tile + own_cnt);
    }
    for (int k = 0; k < pred_t; ++k) {
      const int c = off_p + k;
      c2b[c] = 32 + lane;
      c2m[c] = min((c + 1) * tile, off_p * tile + pred_cnt);
    }
    // the padding rows of the last tile name tokens spread over the call's rows (position % rows): FC1 gathers them
    for (int k = own_cnt; k < own_t * tile; ++k) p2t[off_o * tile + k] = (off_o * tile + k) % rows;
    for (int k = pred_cnt; k < pred_t * tile; ++k) p2t[off_p * tile + k] = (off_p * tile + k) % rows;
    if (lane == 0) { nnc[0] = total; tnp[0] = total * tile; }
    if (lane < 8) {
      stats[lane] = st_load;
      stats[8 + lane] = st_after;
    }
  } else {
    if (lane == 0) { while (ld_acq(ctl + C_FLAG) == 0) { } }
    __syncwarp();
  }
  STAMP(5);
  if (lane < 8) {
    const int loc = ld_cg_i(ctl + C_LOCAL + myid);
    const bool valid = loc < window;
    int entry = -1;
    if (valid) {
      const int pos = atomicAdd(ctl + C_POS + loc, 1);
      entry = ld_cg_i(ctl + C_OFF + loc) * tile + pos;
      p2t[entry] = row;
    }
    local_ids[row * 8 + lane] = loc;
    wbf[row * 8 + lane] = bf16_rn(myw);
    e2p[row * 8 + lane] = entry;
  }
  // FC1's prologue reads the tables before its dependency wait: every write is visible before this CTA releases
  __threadfence();
  __syncwarp();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  STAMP(6);
  if (lane == 0 && atomicAdd(ctl + C_DEPART, 1) == (int)gridDim.x - 1) {
    ctl[C_ARRIVE] = 0;
    ctl[C_DEPART] = 0;
    atomicExch(ctl + C_FLAG, 0);
  }
}
"""

CONTROL_WORDS = 1024
WPC = 1

#: ``MUSESPARK_OPEN_TEP8_ROUTE_TAIL=...,cta256``: the same kernel with NT (256) threads per row's CTA instead of 512.
#: Phase 1 runs the 512-slot program of the sum (slot ts = t + NT j, j < 512 / NT; the same lanes pair at xor 16),
#: phase 2 takes logits t, t + NT, ...; from the warp-0 part on the kernel is ``SRC``'s text. Same arithmetic, same
#: bits; a CTA of 256 threads at 64 registers (16 K) fits beside a pool slice GEMM CTA that requests only the shared
#: memory it uses (``projection_publish.POOL_GEMM_EXACT_SMEM``), where a 512-thread CTA (32 K) does not.
_PRELUDE = SRC[: SRC.index('extern "C"')]
_WARP0 = SRC[SRC.index("  STAMP(1);\n  if (t >= 32) return;") :]
SRC_NT = (
    _PRELUDE
    + r"""
extern "C" __global__ void __launch_bounds__(NT, MINB)
route_tail_wide_nt(const float* __restrict__ partials, int splits, float scale, const float* __restrict__ bias,
                   float eps, float* logits, int* sel, float* wts, int* local_ids, unsigned short* wbf, int* stats,
                   int* e2p, int* p2t, int* c2b, int* c2m, int* nnc, int* tnp, int* ctl, int rows, int rank, int tile,
                   int torch_order, const int* __restrict__ table, int* counts_acc, int window TPARAM) {
  __shared__ __align__(16) float red[4][E];
  __shared__ __align__(16) float scores[E];
  __shared__ __align__(16) float ranks_s[E];
  __shared__ __align__(16) u32 ords[E];
  __shared__ int lcnt[64];
  const int t = threadIdx.x, lane = t & 31;
  const int row = blockIdx.x;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  STAMP(0);
  {
    const long long size = (long long)rows * E;
#pragma unroll
    for (int j = 0; j < 512 / NT; ++j) {
      const int ts = t + NT * j;
      const int blk = ts >> 7, w = (ts >> 5) & 3, y = lane >> 4, o = blk * 64 + (lane & 15) * 4;
      const float* base = partials + (long long)row * E + o;
      float4 v[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int s = 8 * r + 2 * w + y;
        v[r] = s < splits ? __ldcg(reinterpret_cast<const float4*>(base + (long long)s * size))
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
      float c[4];
#define TREE8(F) __fadd_rn(__fadd_rn(__fadd_rn(v[0].F, v[1].F), __fadd_rn(v[2].F, v[3].F)), \
                           __fadd_rn(__fadd_rn(v[4].F, v[5].F), __fadd_rn(v[6].F, v[7].F)))
      c[0] = TREE8(x); c[1] = TREE8(y); c[2] = TREE8(z); c[3] = TREE8(w);
#undef TREE8
#pragma unroll
      for (int i = 0; i < 4; ++i) c[i] = __fadd_rn(c[i], __shfl_xor_sync(0xffffffffu, c[i], 16));
      if (y == 0) *reinterpret_cast<float4*>(&red[w][o]) = make_float4(c[0], c[1], c[2], c[3]);
    }
  }
  __syncthreads();
  for (int u = t; u < E; u += NT) {
    const float lg = __fmul_rn(__fadd_rn(__fadd_rn(red[0][u], red[2][u]), __fadd_rn(red[1][u], red[3][u])), scale);
    logits[(long long)row * E + u] = lg;
    const float sc = sig_tri(lg);
    scores[u] = sc;
    float r = __fadd_rn(sc, bias[u]);
    r = r == 0.0f ? 0.0f : r;  // signed zeros equal before the id tie-break
    ranks_s[u] = r;
    const u32 b = __float_as_uint(r);
    ords[u] = (b >> 31) ? ~b : (b ^ 0x80000000u);
  }
  __syncthreads();
"""
    + _WARP0
)
#: CTA sizes ``wide`` builds: 512 (``SRC``, the default) and 256 (``SRC_NT``).
THREADS = (512, 256)


def _chk(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"route_tail_cuda: CUDA/NVRTC error {r!r}")
    return r[1] if len(r) == 2 else r[1:]


class _Kernel:
    def __init__(
        self,
        device_index: int,
        timing: bool = False,
        mode: str = "ring",
        headers=(),
        threads: int = 512,
    ):
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        self.cu = cu
        self.threads = threads
        major, minor = torch.cuda.get_device_capability(device_index)
        names = [n.encode() for n, _ in headers]
        bodies = [b.encode() for _, b in headers]
        src, fname = (
            (SRC, b"route_tail_wide") if threads == 512 else (SRC_NT, b"route_tail_wide_nt")
        )
        prog = _chk(
            nvrtc.nvrtcCreateProgram(src.encode(), fname + b".cu", len(headers), bodies, names)
        )
        opts = [
            f"--gpu-architecture=sm_{major}{minor}".encode(),
            b"-std=c++17",
            b"-default-device",
            f"-DTIMING={int(bool(timing))}".encode(),
            f"-DPLACE_MODE={PLACE_MODES[mode]}".encode(),
        ]
        if threads != 512:
            opts += [f"-DNT={threads}".encode(), f"-DMINB={65536 // (64 * threads)}".encode()]
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(r[0]) != 0:
            n = _chk(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(
                "route_tail_wide NVRTC compile failed:\n" + log.decode(errors="replace")
            )
        n = _chk(nvrtc.nvrtcGetCUBINSize(prog))
        cubin = b" " * n
        _chk(nvrtc.nvrtcGetCUBIN(prog, cubin))
        with torch.cuda.device(device_index):
            self.module = _chk(cu.cuModuleLoadData(cubin))
            self.fn = _chk(cu.cuModuleGetFunction(self.module, fname))
            attr = cu.CUfunction_attribute
            self.regs = int(_chk(cu.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fn)))

    def launch(self, grid: int, stream: int, args):
        cu = self.cu
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = self.threads, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(stream)
        a = cu.CUlaunchAttribute()
        a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [a]
        cfg.numAttrs = 1
        _chk((cu.cuLaunchKernelEx(cfg, self.fn, args, 0)[0], None))


#: The placement modes the kernel builds (``PLACE_MODE``).
PLACE_MODES = {"ring": 0, "online": 1}
#: ``online``'s S4 (``place_online``), passed to NVRTC as a header.
ONLINE_HEADER = Path(__file__).resolve().parent / "_route_tail" / "place_online.cuh"


def online_headers():
    """The ``online`` build's headers for ``Placement.cuda_args``: ``(("place_online.cuh", source),)``."""
    return (("place_online.cuh", ONLINE_HEADER.read_text()),)


_KERNELS: Dict[tuple, _Kernel] = {}
_CONTROL: Dict[int, torch.Tensor] = {}


def control(device: torch.device, slot: int) -> torch.Tensor:
    buf = _CONTROL.get(device.index)
    if buf is None or buf.numel() < (slot + 1) * CONTROL_WORDS:
        new = torch.zeros(max(128, slot + 1) * CONTROL_WORDS, dtype=torch.int32, device=device)
        if buf is not None:
            new[: buf.numel()].copy_(buf)
        buf = new
        _CONTROL[device.index] = buf
    return buf[slot * CONTROL_WORDS : (slot + 1) * CONTROL_WORDS]


def wide(
    partials: torch.Tensor,
    splits: int,
    scale: float,
    bias: torch.Tensor,
    eps: float,
    torch_order: bool,
    rank: int,
    tile: int,
    slot: int,
    timing=None,
    placement=None,
    threads: int = 512,
):
    """The route tail of a call whose router GEMM wrote ``partials`` ([splits, rows, 256] FP32): ``(logits,
    selected, weights, local_ids, weights_bf16, stats, meta)``. ``placement``: a ``route_tail.Placement`` (its
    ``kind``, ``window`` and ``cuda_args()``); None is the ring buddy (window 64)."""
    rows = partials.shape[1]
    device = partials.device
    mode = "ring" if placement is None else placement.kind
    window = 2 * BLOCK if placement is None else int(placement.window)
    table, counts_acc, headers = (0, 0, ()) if placement is None else placement.cuda_args()
    assert 0 < window <= 2 * BLOCK, window
    assert threads in THREADS, threads
    key = (device.index, timing is not None, mode) + (() if threads == 512 else (threads,))
    k = _KERNELS.get(key)
    if k is None:
        k = _KERNELS[key] = _Kernel(device.index, timing is not None, mode, headers, threads)
    logits = torch.empty((rows, EXPERTS), device=device, dtype=torch.float32)
    sel = torch.empty((rows, TOP_K), device=device, dtype=torch.int32)
    wts = torch.empty_like(sel, dtype=torch.float32)
    loc = torch.empty_like(sel)
    wbf = torch.empty(sel.shape, dtype=torch.bfloat16, device=device)
    stats = torch.empty(2 * RANKS, dtype=torch.int32, device=device)
    sizes = meta_sizes(rows, window, tile)
    meta = {
        name: torch.empty(count, dtype=torch.int32, device=device) for name, count in sizes.items()
    }
    meta["e2p"] = meta["e2p"].view(rows, TOP_K)
    ctl = control(device, slot)
    vp, fl, ii = ctypes.c_void_p, ctypes.c_float, ctypes.c_int
    vals = (
        partials.data_ptr(),
        int(splits),
        float(scale),
        bias.data_ptr(),
        float(eps),
        logits.data_ptr(),
        sel.data_ptr(),
        wts.data_ptr(),
        loc.data_ptr(),
        wbf.data_ptr(),
        stats.data_ptr(),
        *(meta[n].data_ptr() for n in META_FIELDS),
        ctl.data_ptr(),
        int(rows),
        int(rank),
        int(tile),
        int(bool(torch_order)),
        int(table),
        int(counts_acc),
        int(window),
    )
    types = (
        vp,
        ii,
        fl,
        vp,
        fl,
        vp,
        vp,
        vp,
        vp,
        vp,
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
        vp,
        vp,
        ii,
    )
    if timing is not None:
        vals += (timing.data_ptr(),)
        types += (vp,)
    k.launch(rows, torch.cuda.current_stream(device).cuda_stream, (vals, types))
    meta["rows"] = rows
    meta["tile"] = tile
    return logits, sel, wts, loc, wbf, stats, meta
