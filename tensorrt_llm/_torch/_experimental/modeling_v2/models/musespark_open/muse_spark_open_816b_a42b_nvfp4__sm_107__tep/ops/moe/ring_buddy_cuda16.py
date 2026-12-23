# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""The 16-rank ring-buddy placement with the prerouted tables as one NVRTC CUDA CTA (``rb16_tables``).

``ring_buddy_assign``'s Triton program at 16-rank rings (16-expert blocks, the
32-expert two-window stack; TEP16 and the EP16 MoE of H1), rewritten on ``ring_buddy_cuda.rb_tables``' plan. The
Triton program's ``[SLOTS, RANKS]`` presence matrix and per-slot reductions grow 4x from 8 ranks / 32 rows to 16 ranks /
64 rows and further at 192 rows. Here the census is one
shared counter per expert, every per-block step is a half-warp (16 lanes = one block's experts), and every per-slot
step is a few warp instructions:

* census: ``atomicAdd`` of each slot into its expert's token counter (256 shared counters; the tile rule's token
  counts, and presence = count > 0);
* per expert (warps 0..7, half-warp = block): presence words by ``ballot``, block loads, tile-rule costs and their
  block sums (``shfl_xor`` inside the half-warp);
* flow: in every expert warp, lanes 0..15 the count rule's, 16..31 the tile rule's (``balance_ring`` / ``ring_x``:
  lane r its 16 arcs, ``T`` by a half-warp max, the pointwise smallest flow), no barrier;
* movers: the count rule's (present experts with fewer than ``x[b]`` present above) and the tile rule's (a reverse
  half-warp scan of the costs), their stay / out cost sums; every warp then picks the rule whose busiest rank costs
  less (``redux.max`` over 16 lanes);
* ids, BF16 weights (``cvt.rn.bf16.f32``), stats;
* tables: a slot's position in its expert = the expert's slots before it (five bit ballots per 32-slot chunk + an
  exclusive prefix over chunks), so an expert's rows are in token order (the Triton program's CTA atomics give arrival
  order); CTA offsets an exclusive scan of the experts' tiles (lane = local expert: the window is 32 experts);
  ``c2b`` / ``c2m`` per (expert, tile); the ``prerouted_p2t_spread_pad`` fill of each expert's last tile (optional).

Slot ``s`` = ``k * NT + thread`` (``SPT`` slots a thread, ``NT`` threads): variants (NT, SPT) cover 512 / 1024 / 2048
slots (64 / 128 / 256 rows).

Bits: ``local_ids``, BF16 weights, ``stats``, ``nnc``, ``tnp``, ``c2b`` / ``c2m`` of the ``nnc`` CTAs and the padded
``p2t`` rows equal the Triton program's; ``e2p`` / ``p2t`` are the same placement (every slot of this rank in its
expert's tiles, ``p2t`` back to the token) with an expert's rows in token order: the row-independent expert GEMMs see
the same rows.

PDL as ``rb_tables``: the first global read follows ``griddepcontrol.wait`` (``ld_dep``: ``ld.relaxed.gpu``, no
``const __restrict__``), the launch carries ``PROGRAMMATIC_STREAM_SERIALIZATION``; ``trigger`` releases the dependent
right after the wait (the ``tep8_ring_buddy_pdl`` TRIGGER). Compiled at the first eager call per variant, never under
capture (a captured call before that keeps the Triton program).
"""

from __future__ import annotations

import ctypes
from typing import Dict, List, Optional, Tuple

EXPERTS = 256
RANKS = 16
BLOCK = 16
WINDOW = 2 * BLOCK
TOP_K = 8
MAX_SLOTS = 2048
#: The ``meta_tile`` values the kernel takes.
TILES = (8, 16, 32, 64)
#: (threads, slots a thread) variants and the most slots each covers; ``variant_for`` picks the default.
VARIANTS = (
    (256, 2),
    (512, 1),
    (512, 2),
    (768, 1),
    (1024, 1),
    (256, 4),
    (512, 4),
    (768, 2),
    (1024, 2),
    (256, 8),
)
#: slots -> variant, smallest bound first (set by measurement; ``FORCE_VARIANT`` overrides for benches).
#: The fastest variant per band (single GPU, PDL + spread): <= 64 rows 512x1, 65..128 1024x1, 129..192 768x2,
#: 193..256 1024x2.
DISPATCH = ((512, (512, 1)), (1024, (1024, 1)), (1536, (768, 2)), (2048, (1024, 2)))
FORCE_VARIANT: Optional[Tuple[int, int]] = None
#: extra NVRTC defines (benches: A16_STAMP phase stamps, A16_CG weak L2 loads); part of the kernel cache key.
EXTRA_OPTS: Tuple[str, ...] = ()
#: ``MUSESPARK_OPEN_RB_SPLIT``: the placement mode of every call (0 the count / tile
#: rule, default; 1 ringsplit: the ring flow on tile loads with each block's boundary expert split at a tile edge, in
#: token order, between its owner and owner + 1; 2 owner only; 3 costsplit: the ring flow on per-piece costs A + B (tiles - 1),
#: whole experts while they fit the outflow, the boundary expert's last m tiles only when their piece cost fits). ``MODE_WORD`` (an int32 CUDA tensor, ``set_mode_word``)
#: overrides it per call from device memory (graph-safe same-boot A/B). The expert rows are the same in every mode; only
#: which window rank computes them changes.
SPLIT = int(__import__("os").environ.get("MUSESPARK_OPEN_RB_SPLIT", "0").strip() or 0)
MODE_WORD = None


def set_mode_word(word) -> None:
    """Every later call reads its placement mode from ``word`` (int32 CUDA tensor, one element; None: ``SPLIT``)."""
    global MODE_WORD
    MODE_WORD = word


SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
#ifndef NT
#define NT 1024
#endif
#ifndef SPT
#define SPT 1
#endif
#define RANKS 16
#define BLOCK 16
#define WIN 32
#define EXPERTS 256
#define NWARP (NT / 32)
#define NCH (NWARP * SPT)
#define CPL ((NCH + 31) / 32)
#define FULL 0xffffffffu
static_assert(NT >= EXPERTS && NT % 32 == 0 && NT <= 1024 && RANKS * BLOCK == EXPERTS && 2 * BLOCK == WIN && WIN == 32, "layout");
#ifdef A16_STAMP
__device__ long long g_st[16];
#define ST(n) do { if (threadIdx.x == 0) g_st[n] = clock64(); } while (0)
#else
#define ST(n)
#endif
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }
__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ u16 bf16_rn(float f) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}
// A word the PDL predecessor wrote, read after griddepcontrol.wait (coherent, never hoisted above the wait).
__device__ __forceinline__ u32 ld_dep(const void* p) {
  u32 v;
#ifdef A16_CG
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
  return v;
}
// The ring flow (balance_ring) for 16 ranks, one whole warp, two problems at once: lanes 0..15 on the block loads lo
// (the count rule), lanes 16..31 on hi (the tile rule's costs). Lane r (+16) takes its 16 arcs ending at r, the smallest
// feasible maximum T over its half's arcs (shfl_xor max inside the half), then rank r's pointwise smallest outflow.
__device__ __forceinline__ int ring_x16(const int* lo, const int* hi, int lane) {
  const int r = lane & (RANKS - 1);
  const int* ld = lane < RANKS ? lo : hi;
  int arcs[RANKS];
  int a = 0, T = 0;
#pragma unroll
  for (int n = 1; n <= RANKS; ++n) {
    a += ld[(r - n + 1 + RANKS) & (RANKS - 1)];  // the n blocks ending at r
    arcs[n - 1] = a;
    T = imax(T, n == RANKS ? (a + RANKS - 1) / RANKS : (a + n) / (n + 1));
  }
#pragma unroll
  for (int d = 8; d >= 1; d >>= 1) T = imax(T, __shfl_xor_sync(FULL, T, d));
  int xm = 0;
#pragma unroll
  for (int n = 1; n <= RANKS; ++n) xm = imax(xm, arcs[n - 1] - n * T);
  return xm;
}
// The lanes of this warp whose vm slot has the same key (0..31) as this lane's: five bit ballots (match.any is a
// multi-pass instruction; 6 ballots are 6 single-pass ones). Meaningful on vm lanes only.
__device__ __forceinline__ u32 peers_of(int key, bool vm) {
#ifdef A16_MATCH
  return __match_any_sync(FULL, vm ? key : 32 + (threadIdx.x & 31));
#else
  u32 m = __ballot_sync(FULL, vm);
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const bool on = (key >> b) & 1;
    const u32 bb = __ballot_sync(FULL, vm && on);
    m &= on ? bb : ~bb;
  }
  return m;
#endif
}
extern "C" __global__ void __launch_bounds__(NT, 1)
rb16_tables(const int* sel, const float* wts, int* local_ids, u16* wbf, int* stats, int rank, int num_slots, int tile,
            int* e2p, int* p2t, int* c2b, int* c2m, int* nnc, int* tnp, int tilew, int cost_a, int cost_b, int ctile,
            int spread, int trigger, int split, const int* modew) {
  __shared__ int s_tok[EXPERTS];         // tokens of each expert (census)
  __shared__ int s_load[RANKS];          // present experts of each block
  __shared__ int s_wload[RANKS];         // tilew: cost of each block
  __shared__ int s_x[RANKS];             // count rule: experts block b moves to rank b + 1
  __shared__ u32 s_mt[RANKS], s_mc[RANKS];  // movers of each block, tile rule / count rule
  __shared__ int s_sum[4][RANKS];        // tilew: stay / out cost of each block, tile rule then count rule
  __shared__ int s_wc[NCH][WIN + 1];     // a chunk's rows of each local expert, then their exclusive prefix over chunks
  __shared__ int s_cnt[WIN];             // rows of each local expert
  __shared__ int s_keep[EXPERTS];        // (split) tiles of each expert its owner keeps; the rest run on owner + 1
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int ts = __ffs(tile) - 1, cs = __ffs(ctile) - 1;  // tiles are powers of two (8..64)
  ST(0);
#ifdef A16_STAMP
  if (t == 0) { long long gt; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt)); g_st[14] = gt; }
#endif
  if (t < EXPERTS) s_tok[t] = 0;
  for (int q = warp; q < NCH; q += NWARP) s_wc[q][lane] = 0;
  // nothing of the predecessor's (the router push / the routing kernel) is read before this
  asm volatile("griddepcontrol.wait;" ::: "memory");
  ST(1);
  if (trigger) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // placement mode: 0 the count / tile rule (whole experts), 1 ringsplit (the ring flow on tile loads, the boundary
  // expert of each block split at a tile edge in token order), 2 owner only (block). A device word when given (written
  // stream-ordered before the forward, read after the wait), else the launch argument. Uniform over the CTA.
  const int mode = modew ? (int)ld_dep(modew) : split;
  const bool tw = tilew || mode != 0;
  int g[SPT];
  float w[SPT];
#pragma unroll
  for (int k = 0; k < SPT; ++k) {
    const int s = k * NT + t;
    const bool v = s < num_slots;
    g[k] = v ? (int)ld_dep(sel + s) : 0;
    w[k] = v ? __uint_as_float(ld_dep(wts + s)) : 0.0f;
  }
  __syncthreads();
  ST(2);
#pragma unroll
  for (int k = 0; k < SPT; ++k)
    if (k * NT + t < num_slots && g[k] >= 0) atomicAdd(&s_tok[g[k] & (EXPERTS - 1)], 1);
  __syncthreads();
  ST(3);
  // per expert: warps 0..7, half-warp = one block (lane & 15 = local index)
  const int hb = lane & 16;            // bit offset of this half-warp's block in a warp ballot
  const int ie = lane & (BLOCK - 1);   // local index of expert t in its block
  const int be = t >> 4;               // block of expert t
  const bool exw = warp < EXPERTS / 32;
  int c = 0, cost = 0, ntl = 0;  // ntl: this expert's tiles (split modes)
  u32 pres = 0u;
  if (exw) {
    c = s_tok[t];
    pres = (__ballot_sync(FULL, c > 0) >> hb) & 0xffffu;
    ntl = (c + tile - 1) >> ts;
    cost = (mode == 1 || mode == 2) ? ntl
           : mode == 3 ? (c > 0 ? cost_a + cost_b * (ntl - 1) : 0)
                       : ((tilew && c > 0) ? cost_a + cost_b * (((c + ctile - 1) >> cs) - 1) : 0);
    int bsum = cost;
#pragma unroll
    for (int d = 8; d >= 1; d >>= 1) bsum += __shfl_xor_sync(FULL, bsum, d);
    if (ie == 0) {
      s_load[be] = __popc(pres);
      s_wload[be] = bsum;
    }
  }
  __syncthreads();
  ST(4);
  if (exw) {
    // the flows, in every expert warp (no barrier): lane r the count rule's x[r], lane 16 + r the tile rule's
    const int xl = ring_x16(s_load, s_wload, lane);
    if (warp == 0 && lane < RANKS) s_x[lane] = xl;  // the stats' (read after the next barrier)
    const int xb = __shfl_sync(FULL, xl, be & (RANKS - 1));
    const int wxb = mode == 2 ? 0 : __shfl_sync(FULL, xl, RANKS + (be & (RANKS - 1)));
    ST(5);
    // the count rule's movers: the x[b] present experts of block b with the highest local index
    bool move_c = c > 0 && __popc((pres >> ie) >> 1) < xb;
    bool move_t = false;
    if (tw) {
      // the tile rule's: descending local index while the moved cost stays short of the outflow (the last one only
      // if it lands closer); after = cost of the block's experts at or above this local index
      int after = cost;
#pragma unroll
      for (int d = 1; d < BLOCK; d <<= 1) {
        const int y = __shfl_down_sync(FULL, after, d, 16);
        if (ie + d < BLOCK) after += y;
      }
      const int before = after - cost;
      move_t = cost > 0 && before < wxb && 2 * wxb >= before + after;
      if (mode != 0) {
        // ringsplit: block be sends exactly wxb tiles to be + 1, highest local index first; the boundary expert splits
        // mode 3 (costsplit): on per-piece costs (cost_a + cost_b (tiles - 1)): the whole expert when it fits the
        // outflow, else the boundary expert's last m tiles when their own piece cost cost_a + cost_b (m - 1) fits
        const int mv = mode != 3 ? imin(cost, imax(0, wxb - before))
                       : before + cost <= wxb ? ntl
                       : (wxb - before >= cost_a && ntl > 1 && cost_b > 0) ? imin(ntl - 1, 1 + (wxb - before - cost_a) / cost_b)
                                                                         : 0;
        s_keep[t] = ntl - mv;
        move_t = mv > 0;          // moved-piece mask (stats)
        move_c = ntl - mv > 0;    // kept-piece mask (stats)
      }
    }
    const u32 mt = (__ballot_sync(FULL, move_t) >> hb) & 0xffffu;
    const u32 mc = (__ballot_sync(FULL, move_c) >> hb) & 0xffffu;
    int st = move_t ? 0 : cost, sc = move_c ? 0 : cost;
#pragma unroll
    for (int d = 8; d >= 1; d >>= 1) {
      st += __shfl_xor_sync(FULL, st, d);
      sc += __shfl_xor_sync(FULL, sc, d);
    }
    if (ie == 0) {
      const int wl = s_wload[be];
      s_mt[be] = mt;
      s_mc[be] = mc;
      s_sum[0][be] = st;
      s_sum[1][be] = wl - st;
      s_sum[2][be] = sc;
      s_sum[3][be] = wl - sc;
    }
  }
  __syncthreads();
  ST(6);
  // the tile rule only where its busiest rank costs less than the count rule's (every warp, lane r = rank)
  bool take_t = false;
  if (tilew && mode == 0) {
    const int r = lane & (RANKS - 1), p = (r + RANKS - 1) & (RANKS - 1);
    const int bt = (int)__reduce_max_sync(FULL, (unsigned)(s_sum[0][r] + s_sum[1][p]));
    const int bc = (int)__reduce_max_sync(FULL, (unsigned)(s_sum[2][r] + s_sum[3][p]));
    take_t = bt < bc;
  }
  if (t < RANKS && mode != 0) {
    // (split) stats[R + r] = expert pieces on rank r: its kept pieces + its predecessor's moved ones
    const int p = (t + RANKS - 1) & (RANKS - 1);
    stats[t] = s_load[t];
    stats[RANKS + t] = __popc(s_mc[t]) + __popc(s_mt[p]);
  } else if (t < RANKS) {
    const int p = (t + RANKS - 1) & (RANKS - 1);
    const int xt = tilew ? __popc(take_t ? s_mt[t] : s_mc[t]) : s_x[t];
    const int xp = tilew ? __popc(take_t ? s_mt[p] : s_mc[p]) : s_x[p];
    stats[t] = s_load[t];
    stats[RANKS + t] = s_load[t] - xt + xp;
  }
  int loc[SPT], intra[SPT];
  const int prv = (rank + RANKS - 1) & (RANKS - 1);
  if (mode == 0) {
  #pragma unroll
    for (int k = 0; k < SPT; ++k) {
      const int s = k * NT + t;
      const bool v = s < num_slots;
      const int blk = g[k] >> 4, i = g[k] & (BLOCK - 1);
      const u32 mv = take_t ? s_mt[blk & (RANKS - 1)] : s_mc[blk & (RANKS - 1)];
      const int er = (blk + (int)((mv >> i) & 1u)) & (RANKS - 1);
      // (H1) a padded slot (selection -1: a padded row of the call layout) runs nowhere: outside every window, e2p -1
      const int local = g[k] < 0 ? 2 * BLOCK
                                 : er == rank ? (blk == rank ? i : BLOCK + i) : 2 * BLOCK + g[k] % (EXPERTS - 2 * BLOCK);
      if (v) {
        local_ids[s] = local;
        wbf[s] = bf16_rn(w[k]);
      }
      // a slot's position in its expert = the expert's slots before it (token order)
      const bool vm = v && local < WIN;
      const u32 peers = peers_of(local, vm);
      intra[k] = __popc(peers & ((1u << lane) - 1u));
      if (vm && intra[k] == 0) s_wc[k * NWARP + warp][local] = __popc(peers);
      loc[k] = vm ? local : (v ? -1 : -2);
    }
  } else {
#pragma unroll
    for (int k = 0; k < SPT; ++k) {
      const int s = k * NT + t;
      const bool v = s < num_slots;
      const int blk = g[k] >> 4, i = g[k] & (BLOCK - 1);
      // every slot of this rank's window (its block's experts and its predecessor's), computed here or not: the
      // position of a slot in its expert over ALL the expert's slots (token order) decides owner vs owner + 1
      const bool vm = v && g[k] >= 0 && (blk == rank || blk == prv);
      const int key = vm ? (blk == rank ? i : BLOCK + i) : 0;
      if (v) wbf[s] = bf16_rn(w[k]);
      const u32 peers = peers_of(key, vm);
      intra[k] = __popc(peers & ((1u << lane) - 1u));
      if (vm && intra[k] == 0) s_wc[k * NWARP + warp][key] = __popc(peers);
      loc[k] = vm ? key : (v ? -1 : -2);
    }
  }
  __syncthreads();
  ST(7);
  // per local expert e (warp w: e = w, w + NWARP, ...): exclusive prefix of its rows over the chunks, in slot order
  for (int e = warp; e < WIN; e += NWARP) {
    int vals[CPL];
    int sum = 0;
#pragma unroll
    for (int j = 0; j < CPL; ++j) {
      const int q = lane * CPL + j;
      vals[j] = q < NCH ? s_wc[q][e] : 0;
      sum += vals[j];
    }
    int inc = sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int y = __shfl_up_sync(FULL, inc, d);
      if (lane >= d) inc += y;
    }
    int run = inc - sum;
#pragma unroll
    for (int j = 0; j < CPL; ++j) {
      const int q = lane * CPL + j;
      if (q < NCH) s_wc[q][e] = run;
      run += vals[j];
    }
    if (lane == 31) s_cnt[e] = inc;
  }
  __syncthreads();
  ST(8);
  // every warp: the experts' first CTAs, an exclusive scan of their tiles (lane = local expert)
  // (split) this rank's rows of window expert `lane`: its owner keeps the first kt of the expert's rows, owner + 1 the rest
  const int kex = lane < BLOCK ? rank * BLOCK + lane : prv * BLOCK + lane - BLOCK;
  const int kt = mode != 0 ? (s_keep[kex] << ts) : 0;
  const int ce = mode == 0 ? s_cnt[lane] : (lane < BLOCK ? imin(s_cnt[lane], kt) : imax(0, s_cnt[lane] - kt));
  const int ta = (ce + tile - 1) >> ts;
  int inc = ta;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(FULL, inc, d);
    if (lane >= d) inc += y;
  }
  const int off = inc - ta;
  if (t == 31) {
    nnc[0] = inc;
    tnp[0] = inc << ts;
  }
#pragma unroll
  for (int k = 0; k < SPT; ++k) {
    const int s = k * NT + t;
    const int lk = loc[k];
    const int ok = __shfl_sync(FULL, off, lk & (WIN - 1));
    const int ktk = __shfl_sync(FULL, kt, lk & (WIN - 1));
    if (mode != 0) {
      if (lk >= -1) {
        const int pos = lk >= 0 ? s_wc[k * NWARP + warp][lk] + intra[k] : 0;
        const bool own = lk >= 0 && lk < BLOCK;
        const bool here = lk >= 0 && (own ? pos < ktk : pos >= ktk);
        if (here) {
          const int p = (ok << ts) + pos - (own ? 0 : ktk);
          e2p[s] = p;
          p2t[p] = s >> 3;
          local_ids[s] = lk;
        } else {
          e2p[s] = -1;
          local_ids[s] = g[k] < 0 ? 2 * BLOCK : 2 * BLOCK + g[k] % (EXPERTS - 2 * BLOCK);
        }
      }
      continue;
    }
    if (lk >= 0) {
      const int p = (ok << ts) + s_wc[k * NWARP + warp][lk] + intra[k];
      e2p[s] = p;
      p2t[p] = s >> 3;
    } else if (lk == -1) {
      e2p[s] = -1;
    }
  }
  // c2b / c2m one lane per (expert, tile): lane = local expert (its count / first CTA from the scan above), warp w the
  // tiles w, w + NWARP, ...; the padded rows of each expert's last tile likewise (spread)
  {
    const int tl = (ce + tile - 1) >> ts;
    for (int tt = warp; tt < tl; tt += NWARP) {
      const int cta = off + tt;
      c2b[cta] = lane;
      c2m[cta] = imin((cta + 1) << ts, (off << ts) + ce);
    }
    if (spread) {
      const int tokens = num_slots >> 3, pad = (tl << ts) - ce;
      for (int q = warp; q < pad; q += NWARP) {
        const int prow = (off << ts) + ce + q;
        p2t[prow] = prow % tokens;
      }
    }
  }
#ifdef A16_STAMP
  if (t == 0) { g_st[12] = clock64(); long long gt; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt)); g_st[15] = gt; }
#endif
}
"""


def variant_for(slots: int) -> Optional[Tuple[int, int]]:
    """The (threads, slots a thread) variant a ``slots``-slot call runs (``FORCE_VARIANT`` when set and wide
    enough), or None past ``MAX_SLOTS``."""
    if FORCE_VARIANT is not None and FORCE_VARIANT[0] * FORCE_VARIANT[1] >= slots:
        return FORCE_VARIANT
    for bound, var in DISPATCH:
        if slots <= bound:
            return var
    return None


def takes(ranks: int, balance: bool, half: bool, slots: int, tile: Optional[int]) -> bool:
    """Whether a ``ring_buddy_assign`` call is this kernel's case: the 16-rank balanced two-window placement (by
    expert count, or by tile cost) with tables (``meta_tile``) of at most ``MAX_SLOTS`` slots. Rank-uniform facts only."""
    return (
        ranks == RANKS and bool(balance) and not half and 0 < slots <= MAX_SLOTS and tile in TILES
    )


def _ring_x(load: List[int]) -> List[int]:
    t_max = 0
    for r in range(RANKS):
        arc = 0
        for n in range(1, RANKS + 1):
            arc += load[(r - n + 1 + RANKS) % RANKS]
            t_max = max(t_max, (arc + RANKS - 1) // RANKS if n == RANKS else (arc + n) // (n + 1))
    x = []
    for r in range(RANKS):
        arc = xm = 0
        for n in range(1, RANKS + 1):
            arc += load[(r - n + 1 + RANKS) % RANKS]
            xm = max(xm, arc - n * t_max)
        x.append(xm)
    return x


def model(
    flat: List[int],
    rank: int,
    tile: int,
    tilew: bool = False,
    cost: Tuple[int, int] = (20, 11),
    ctile: Optional[int] = None,
    spread: bool = False,
    mode: int = 0,
) -> Dict[str, object]:
    """The kernel's algorithm in plain Python on one call's ``flat`` (row-major ``[rows, 8]``) ids: per slot the local
    id and ``e2p``, ``p2t`` as a dict (only the entries the kernel writes), ``c2b`` / ``c2m`` of the ``nnc`` CTAs,
    ``nnc``, ``tnp`` and ``stats`` (token order within an expert; layout-independent)."""
    slots = len(flat)
    ctile = tile if ctile is None else ctile
    assert 0 < slots <= MAX_SLOTS and tile in TILES
    if mode:
        return _model_split(flat, rank, tile, mode, spread, cost)
    tok = [0] * EXPERTS
    for g in flat:
        tok[g] += 1
    pres = [sum(1 << j for j in range(BLOCK) if tok[b * BLOCK + j]) for b in range(RANKS)]
    load = [bin(p).count("1") for p in pres]
    x = _ring_x(load)
    mc = [0] * RANKS
    for b in range(RANKS):
        for j in range(BLOCK):
            if tok[b * BLOCK + j] and bin((pres[b] >> j) >> 1).count("1") < x[b]:
                mc[b] |= 1 << j
    movers = mc
    if tilew:
        costs = [cost[0] + cost[1] * ((c + ctile - 1) // ctile - 1) if c > 0 else 0 for c in tok]
        wload = [sum(costs[b * BLOCK : (b + 1) * BLOCK]) for b in range(RANKS)]
        wx = _ring_x(wload)
        mt, sums = [0] * RANKS, [[0] * RANKS for _ in range(4)]
        for b in range(RANKS):
            c_b = costs[b * BLOCK : (b + 1) * BLOCK]
            for j in range(BLOCK):
                after = sum(c_b[j:])
                before = after - c_b[j]
                if c_b[j] > 0 and before < wx[b] and 2 * wx[b] >= before + after:
                    mt[b] |= 1 << j
            sums[0][b] = sum(c_b[j] for j in range(BLOCK) if not (mt[b] >> j) & 1)
            sums[1][b] = wload[b] - sums[0][b]
            sums[2][b] = sum(c_b[j] for j in range(BLOCK) if not (mc[b] >> j) & 1)
            sums[3][b] = wload[b] - sums[2][b]
        max_t = max(sums[0][r] + sums[1][(r + RANKS - 1) % RANKS] for r in range(RANKS))
        max_c = max(sums[2][r] + sums[3][(r + RANKS - 1) % RANKS] for r in range(RANKS))
        movers = mt if max_t < max_c else mc
        xs = [bin(m).count("1") for m in movers]
        stats = load + [load[r] - xs[r] + xs[(r + RANKS - 1) % RANKS] for r in range(RANKS)]
    else:
        stats = load + [load[r] - x[r] + x[(r + RANKS - 1) % RANKS] for r in range(RANKS)]
    local = []
    for g in flat:
        blk, i = g >> 4, g & 15
        er = (blk + ((movers[blk] >> i) & 1)) % RANKS
        local.append(
            (i if blk == rank else BLOCK + i)
            if er == rank
            else 2 * BLOCK + g % (EXPERTS - 2 * BLOCK)
        )
    cnt = [0] * WINDOW
    pos = []
    for e in local:
        if e < WINDOW:
            pos.append(cnt[e])
            cnt[e] += 1
        else:
            pos.append(-1)
    tiles = [(c + tile - 1) // tile for c in cnt]
    off = [sum(tiles[:e]) for e in range(WINDOW)]
    nnc = sum(tiles)
    e2p, p2t = [], {}
    for s, e in enumerate(local):
        if e < WINDOW:
            p = off[e] * tile + pos[s]
            e2p.append(p)
            p2t[p] = s >> 3
        else:
            e2p.append(-1)
    c2b, c2m = [0] * nnc, [0] * nnc
    for e in range(WINDOW):
        for tt in range(tiles[e]):
            cta = off[e] + tt
            c2b[cta] = e
            c2m[cta] = min((cta + 1) * tile, off[e] * tile + cnt[e])
        if spread:
            for q in range(tiles[e] * tile - cnt[e]):
                prow = off[e] * tile + cnt[e] + q
                p2t[prow] = prow % (slots // 8)
    return dict(
        local=local, e2p=e2p, p2t=p2t, c2b=c2b, c2m=c2m, nnc=nnc, tnp=nnc * tile, stats=stats
    )


def _model_split(
    flat: List[int], rank: int, tile: int, mode: int, spread: bool, cost: Tuple[int, int] = (20, 11)
) -> Dict[str, object]:
    """``model`` for mode 1 (ringsplit) / 2 (owner only) / 3 (costsplit); padded slots (-1) run nowhere."""
    tok = [0] * EXPERTS
    for g in flat:
        if g >= 0:
            tok[g] += 1
    tl = [(c + tile - 1) // tile for c in tok]
    cst = [(cost[0] + cost[1] * (t - 1) if t else 0) for t in tl] if mode == 3 else tl
    wl = [sum(cst[b * BLOCK : (b + 1) * BLOCK]) for b in range(RANKS)]
    wx = _ring_x(wl) if mode in (1, 3) else [0] * RANKS
    keep = [0] * EXPERTS
    for b in range(RANKS):
        before = 0
        for j in range(BLOCK - 1, -1, -1):
            e = b * BLOCK + j
            t = tl[e]
            if mode != 3:
                mv = min(t, max(0, wx[b] - before))
            elif before + cst[e] <= wx[b]:
                mv = t
            elif wx[b] - before >= cost[0] and t > 1 and cost[1] > 0:
                mv = min(t - 1, 1 + (wx[b] - before - cost[0]) // cost[1])
            else:
                mv = 0
            keep[e] = t - mv
            before += cst[e]
    pres = [sum(1 for j in range(BLOCK) if tok[b * BLOCK + j]) for b in range(RANKS)]
    kept = [sum(1 for j in range(BLOCK) if keep[b * BLOCK + j] > 0) for b in range(RANKS)]
    moved = [
        sum(1 for j in range(BLOCK) if tl[b * BLOCK + j] - keep[b * BLOCK + j] > 0)
        for b in range(RANKS)
    ]
    stats = pres + [kept[r] + moved[(r - 1) % RANKS] for r in range(RANKS)]
    prv = (rank - 1) % RANKS
    seen = [0] * EXPERTS
    local, lpos = [], []
    for g in flat:
        if g < 0:
            local.append(2 * BLOCK)
            lpos.append(-1)
            continue
        blk, i = g // BLOCK, g % BLOCK
        pos = seen[g]
        seen[g] += 1
        kt = keep[g] * tile
        if blk == rank and pos < kt:
            local.append(i)
            lpos.append(pos)
        elif blk == prv and pos >= kt:
            local.append(BLOCK + i)
            lpos.append(pos - kt)
        else:
            local.append(2 * BLOCK + g % (EXPERTS - 2 * BLOCK))
            lpos.append(-1)
    cnt = [0] * WINDOW
    for e in local:
        if e < WINDOW:
            cnt[e] += 1
    tiles = [(c + tile - 1) // tile for c in cnt]
    off = [sum(tiles[:e]) for e in range(WINDOW)]
    nnc = sum(tiles)
    e2p, p2t = [], {}
    for s, e in enumerate(local):
        if e < WINDOW:
            p = off[e] * tile + lpos[s]
            e2p.append(p)
            p2t[p] = s >> 3
        else:
            e2p.append(-1)
    c2b, c2m = [0] * nnc, [0] * nnc
    for e in range(WINDOW):
        for tt in range(tiles[e]):
            cta = off[e] + tt
            c2b[cta] = e
            c2m[cta] = min((cta + 1) * tile, off[e] * tile + cnt[e])
        if spread:
            for q in range(tiles[e] * tile - cnt[e]):
                prow = off[e] * tile + cnt[e] + q
                p2t[prow] = prow % (len(flat) // 8)
    return dict(
        local=local,
        e2p=e2p,
        p2t=p2t,
        c2b=c2b,
        c2m=c2m,
        nnc=nnc,
        tnp=nnc * tile,
        stats=stats,
        keep=keep,
    )


def _chk(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"rb16_tables: CUDA/NVRTC error {r!r}")
    return r[1] if len(r) == 2 else r[1:]


class Kernel:
    """``rb16_tables`` compiled for one device (sm_107) and one (threads, slots a thread) variant, launched as one
    PDL-dependent CTA."""

    def __init__(self, device_index: int, nt: int, spt: int, extra: Tuple[str, ...] = ()):
        import torch
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        self.cu = cu
        self.nt, self.spt = int(nt), int(spt)
        major, minor = torch.cuda.get_device_capability(device_index)
        if (major, minor) != (10, 7):
            raise RuntimeError("rb16_tables: built for sm_107 only")
        prog = _chk(nvrtc.nvrtcCreateProgram(SRC.encode(), b"rb16_tables.cu", 0, [], []))
        opts = [
            f"--gpu-architecture=sm_{major}{minor}".encode(),
            b"-std=c++17",
            b"-default-device",
            f"-DNT={self.nt}".encode(),
            f"-DSPT={self.spt}".encode(),
        ] + [f"-D{d}".encode() for d in extra]
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(r[0]) != 0:
            n = _chk(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("rb16_tables NVRTC compile failed:\n" + log.decode(errors="replace"))
        n = _chk(nvrtc.nvrtcGetCUBINSize(prog))
        self.cubin = b" " * n
        _chk(nvrtc.nvrtcGetCUBIN(prog, self.cubin))
        with torch.cuda.device(device_index):
            self.module = _chk(cu.cuModuleLoadData(self.cubin))
            self.fn = _chk(cu.cuModuleGetFunction(self.module, b"rb16_tables"))
            attr = cu.CUfunction_attribute
            self.regs = int(_chk(cu.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fn)))
            self.local_bytes = int(
                _chk(cu.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.fn))
            )
        self._cfg: Dict[int, object] = {}

    def _config(self, stream: int):
        cfg = self._cfg.get(stream)
        if cfg is None:
            cu = self.cu
            cfg = cu.CUlaunchConfig()
            cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = 1, 1, 1
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = self.nt, 1, 1
            cfg.sharedMemBytes = 0
            cfg.hStream = cu.CUstream(stream)
            a = cu.CUlaunchAttribute()
            a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            a.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [a]
            cfg.numAttrs = 1
            self._cfg[stream] = cfg
        return cfg

    def launch(self, args: Tuple[int, ...], stream: int) -> None:
        vp, ii = ctypes.c_void_p, ctypes.c_int
        types_ = (
            vp,
            vp,
            vp,
            vp,
            vp,
            ii,
            ii,
            ii,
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
            vp,
        )
        _chk((self.cu.cuLaunchKernelEx(self._config(stream), self.fn, (args, types_), 0)[0], None))


_KERNELS: Dict[tuple, Kernel] = {}
#: (device, threads, slots a thread) where ``rb16_tables`` failed to build (the reason): those calls keep Triton.
_FAILED: Dict[tuple, str] = {}


def launch(
    selected,
    weights,
    rank: int,
    tile: int,
    local_ids,
    weights_bf16,
    stats,
    meta,
    tilew: bool = False,
    cost: Tuple[int, int] = (20, 11),
    ctile: Optional[int] = None,
    spread: bool = False,
    trigger: bool = False,
) -> bool:
    """Write ``ring_buddy_assign``'s outputs (ids, BF16 weights, stats, the ``meta`` tables) for one 16-rank call with
    ``rb16_tables``; False (nothing launched) when the variant is not compiled yet under capture or failed to build
    (the caller's Triton program then runs the call)."""
    import torch

    dev = selected.device.index
    var = variant_for(int(selected.numel()))
    if var is None or tile not in TILES or (ctile or tile) not in TILES:
        return False  # the kernel shifts by log2(tile)
    key = (dev, var[0], var[1], EXTRA_OPTS)
    k = _KERNELS.get(key)
    if k is None:
        if key in _FAILED or torch.cuda.is_current_stream_capturing():
            return False
        try:
            k = Kernel(dev, *var, extra=EXTRA_OPTS)
        except Exception as exc:  # noqa: BLE001 - a build failure keeps the Triton program
            _FAILED[key] = f"{type(exc).__name__}: {exc}"
            try:
                from tensorrt_llm.logger import logger as _logger

                _logger.warning(
                    f"[musespark_open] ring_buddy_assign: rb16_tables {var} inactive ({_FAILED[key]}); the Triton "
                    "program writes the tables"
                )
            except Exception:  # noqa: BLE001 - logging only
                pass
            return False
        _KERNELS[key] = k
        try:
            from tensorrt_llm.logger import logger as _logger

            _logger.info(
                f"[musespark_open] ring_buddy_assign: the 16-rank two-window tables run rb16_tables (one {var[0]}-thread "
                f"CUDA CTA, {var[1]} slots a thread, PDL; {k.regs} regs, {k.local_bytes} B local)"
            )
        except Exception:  # noqa: BLE001 - logging only
            pass
    args = (
        selected.data_ptr(),
        weights.data_ptr(),
        local_ids.data_ptr(),
        weights_bf16.data_ptr(),
        stats.data_ptr(),
        int(rank),
        int(selected.numel()),
        int(tile),
        meta["e2p"].data_ptr(),
        meta["p2t"].data_ptr(),
        meta["c2b"].data_ptr(),
        meta["c2m"].data_ptr(),
        meta["nnc"].data_ptr(),
        meta["tnp"].data_ptr(),
        int(bool(tilew)),
        int(cost[0]),
        int(cost[1]),
        int(ctile if ctile else tile),
        int(bool(spread)),
        int(bool(trigger)),
        int(SPLIT),
        MODE_WORD.data_ptr() if MODE_WORD is not None else 0,
    )
    k.launch(args, torch.cuda.current_stream(selected.device).cuda_stream)
    return True


def read_stamps(kernel: "Kernel") -> List[int]:
    """The A16_STAMP build's ``g_st`` (clock64 at entry / wait / each barrier / end; globaltimer ns at [14] / [15])."""
    import numpy as np

    cu = kernel.cu
    ptr, size = _chk(cu.cuModuleGetGlobal(kernel.module, b"g_st"))
    buf = np.zeros(16, dtype=np.int64)
    _chk((cu.cuMemcpyDtoH(buf.ctypes.data, ptr, size)[0], None))
    return [int(v) for v in buf]
