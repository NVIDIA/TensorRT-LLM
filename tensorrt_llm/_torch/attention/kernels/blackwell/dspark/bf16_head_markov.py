# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict-BF16 DSpark draft head and Markov block chain in one launch (SM107, TP shard, batch 1): the head GEMM
and ``DSparkMarkovChainKernel``'s packed exchange on its ``MarkovWorkspace``, differing only in FP32 summation order."""

from __future__ import annotations

import ctypes
import math
import os
import threading
import weakref
from dataclasses import dataclass
from typing import Optional

import torch

from tensorrt_llm.logger import logger

TILE_N = 16  # head / W2 rows per tile (the MMA's M)
CHUNK = 64  # K elements per TMA box
SMEM_LIMIT = 227 * 1024
MARKOV_RANK = 256
MAX_POSITIONS = 8
_KW = 4  # K-split warps per tile
_D = 2  # TMA ring slots per warp
# The TEP16 schedule (``tep16``): ring slots and their bounds, first-hop buffer shape, winners' poll sleeps (ns).
_TEP16_D, _TEP16_MAX_WARPS, _TEP16_RING_SMEM = 4, 12, 160 * 1024
_LOC_ROWS, _LOC_COLS = MAX_POSITIONS, 256
_TEP16_SLEEP_NS, _SLEEP_NS = 8, 32
_MAX_VOCAB = (1 << 18) - 1

_SRC = r"""
#include <cuda_bf16.h>
typedef unsigned int bh_u32;
typedef unsigned long long bh_u64;
typedef long long bh_i64;
typedef unsigned char bh_u8;
struct __align__(64) Bf16TmaDesc { bh_u64 raw[16]; };

#define THREADS (BH_WARPS * 32)
#define KSLICE_CTA (BH_KDIM)
#define KSLICE_W (KSLICE_CTA / BH_KW)
#define NCHUNK_W (KSLICE_W / 64)
#define KS_PAD (KSLICE_CTA + 8)
#define M_SMEM BH_M_SMEM
#define TILE_BYTES (16 * 64 * 2)
#define TILES_CTA_MAX (BH_WARPS / BH_KW)
#define MAX_NROWS_CTA (TILES_CTA_MAX * 16)
#define _TAG_MOD ((1u << 14) - 1u)
#define W2_PER_WARP (4 / BH_KW)
#define HOP1_WARPS BH_HOP1_WARPS
#define HOP1_THREADS (HOP1_WARPS * 32)

__device__ __forceinline__ bh_u32 smem_u32(const void* p) {
  return static_cast<bh_u32>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ bh_u32 get_smid() {
  bh_u32 r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r;
}
__device__ __forceinline__ bh_u64 l2_ef_policy() {
  bh_u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void mbar_init(bh_u32 bar, bh_u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(bh_u32 bar, bh_u32 parity) {
  asm volatile(
      "{\n\t.reg .pred P1;\n\tLAB_WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
      "@P1 bra DONE_%=;\n\tbra LAB_WAIT_%=;\n\tDONE_%=:\n\t}" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_expect(bh_u32 bar, bh_u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(bh_u32 dst, const void* src, bh_u32 bytes, bh_u32 bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_2d_ef(bh_u32 dst, const Bf16TmaDesc* tmap, int c0, int c1, bh_u32 bar, bh_u64 pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;"
      ::"r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_2d(bh_u32 dst, const Bf16TmaDesc* tmap, int c0, int c1, bh_u32 bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];"
      ::"r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4(bh_u32& r0, bh_u32& r1, bh_u32& r2, bh_u32& r3, bh_u32 addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* d, bh_u32 a0, bh_u32 a1, bh_u32 a2, bh_u32 a3, bh_u32 b0, bh_u32 b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int f32_to_okey(float v) {
  int bits = __float_as_int(v);
  if (bits == (int)0x80000000u) bits = 0;
  if (bits < 0) bits ^= 0x7FFFFFFF;
  if ((__float_as_int(v) & 0x7FFFFFFF) > 0x7F800000) bits = 0x7FFFFFFF;
  return bits;
}
__device__ __forceinline__ bh_i64 make_key(int okey, int gid) {
  return (static_cast<bh_i64>(okey) << 32) | (0xFFFFFFFFll - static_cast<bh_i64>(gid));
}
__device__ __forceinline__ int key_to_gid(bh_i64 k) {
  return static_cast<int>(0xFFFFFFFFu - static_cast<bh_u32>(k & 0xFFFFFFFFll));
}
__device__ __forceinline__ bh_u64 key_to_entry(bh_i64 k, bh_u32 tag) {
  bh_u32 gid = static_cast<bh_u32>(0xFFFFFFFFu - static_cast<bh_u32>(k & 0xFFFFFFFFll)) & 0x3FFFFu;
  bh_u32 okey = static_cast<bh_u32>(static_cast<bh_u64>(k) >> 32);
  return (((static_cast<bh_u64>(tag) << 18) | static_cast<bh_u64>(gid)) << 32) | static_cast<bh_u64>(okey);
}
__device__ __forceinline__ bh_i64 entry_to_key(bh_u64 e) {
  return make_key(static_cast<int>(e & 0xFFFFFFFFull), static_cast<int>((e >> 32) & 0x3FFFFull));
}
__device__ __forceinline__ int ld_acquire_gpu_s32(bh_u64 addr) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory"); return v;
}
__device__ __forceinline__ void st_release_gpu_s32(bh_u64 addr, int v) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;" ::"l"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ bh_i64 ld_relaxed_gpu_s64(bh_u64 addr) {
  bh_i64 v; asm volatile("ld.relaxed.gpu.global.s64 %0, [%1];" : "=l"(v) : "l"(addr) : "memory"); return v;
}
__device__ __forceinline__ void st_relaxed_gpu_s64(bh_u64 addr, bh_i64 v) {
  asm volatile("st.relaxed.gpu.global.s64 [%0], %1;" ::"l"(addr), "l"(v) : "memory");
}
__device__ __forceinline__ void st_relaxed_sys_u64(bh_u64 addr, bh_u64 v) {
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(addr), "l"(v) : "memory");
}
__device__ __forceinline__ bh_u64 ld_relaxed_sys_u64(bh_u64 addr) {
  bh_u64 v; asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(addr) : "memory"); return v;
}
__device__ __forceinline__ void multimem_st_u64(bh_u64 addr, bh_u64 v) {
  asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;" ::"l"(addr), "l"(v) : "memory");
}
__device__ __forceinline__ void st_relaxed_gpu_v4_zero(bh_u64 addr) {
  asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {0, 0, 0, 0};" ::"l"(addr) : "memory");
}
__device__ __forceinline__ bh_u64 ld_relaxed_gpu_u64(bh_u64 addr) {
  bh_u64 v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(addr) : "memory"); return v;
}
__device__ __forceinline__ void st_relaxed_gpu_u64(bh_u64 addr, bh_u64 v) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(addr), "l"(v) : "memory");
}

extern "C" __global__ void __launch_bounds__(THREADS, 1)
bf16_head_markov_kernel(
    const __nv_bfloat16* __restrict__ A, bh_i64 lda,
    const __grid_constant__ Bf16TmaDesc w_tmap,
    const __grid_constant__ Bf16TmaDesc w2_tmap,
    const __nv_bfloat16* __restrict__ W1,
    const bh_i64* __restrict__ bonus_ptr,
    int* __restrict__ out_tok,
    int* __restrict__ next_tok,
    const bh_i64* __restrict__ ws_table,
    const int* __restrict__ true_die,
    const int* __restrict__ slot_table,
    int M, int N, int tiles_lo, int tiles_total,
    int cap_lo, int cap_hi, int dom_lo, int pn,
    int rank, int vocab_offset, int vocab, int write_next
#if BH_LOC_L2
    // the first-hop exchange: 3 launch slots x LOC_ROWS positions x LOC_COLS CTAs of tagged entries
    , bh_u64* __restrict__ loc_buf
#endif
) {
  extern __shared__ __align__(1024) bh_u8 smem[];
  __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(smem);
  bh_u32 base_s = smem_u32(smem);
  bh_u32 ring_s = (base_s + M_SMEM * KS_PAD * 2 + 1023u) & ~1023u;
  bh_u8* ring = smem + (ring_s - base_s);
  __shared__ __align__(8) bh_u64 bars[BH_WARPS * BH_D + BH_WARPS + 1];
  __shared__ __align__(16) __nv_bfloat16 s_lat[256];
  __shared__ __align__(16) __nv_bfloat16 s_base[8][MAX_NROWS_CTA];
  __shared__ __align__(8) bh_i64 s_tkey[TILES_CTA_MAX];
  __shared__ __align__(8) bh_i64 s_rk[BH_NRANKS];
  __shared__ __align__(8) bh_i64 s_h1_raw[HOP1_THREADS];
  __shared__ __align__(8) bh_i64 s_h1_warp[HOP1_WARPS];
  __shared__ int s_tile0, s_tile1, s_uflag, s_tok[8];
  __shared__ bh_i64 s_comm_size, s_prev_clear;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q = lane & 3, r = lane >> 2;

  if (tid == 0) {
#if BH_BID_MAP
    // No die table: CTA b takes tiles [b * tiles / pn, (b + 1) * tiles / pn) of side 0
    // (tiles_lo = tiles_total, cap_lo = pn), whatever SM it runs on.
    int side = 0;
    int slot = static_cast<int>(blockIdx.x);
#else
    int sm = static_cast<int>(get_smid());
    int side = (true_die[sm] == dom_lo) ? 0 : 1;
    int slot = slot_table[sm];
#endif
    if (side == 0) {
      s_tile0 = static_cast<int>((bh_i64)slot * tiles_lo / cap_lo);
      s_tile1 = static_cast<int>((bh_i64)(slot + 1) * tiles_lo / cap_lo);
    } else {
      int tiles_hi = tiles_total - tiles_lo;
      s_tile0 = tiles_lo + static_cast<int>((bh_i64)slot * tiles_hi / cap_hi);
      s_tile1 = tiles_lo + static_cast<int>((bh_i64)(slot + 1) * tiles_hi / cap_hi);
    }
  }
  __syncthreads();

  const int tile0 = s_tile0, tile1 = s_tile1;
  const int ntiles_cta = tile1 - tile0;
  const int row0 = tile0 * 16;
  const int tile_local = warp % TILES_CTA_MAX;
  const int kw = warp / TILES_CTA_MAX;
  const int tile = tile0 + tile_local;
  const bool active = tile < tile1;
  const int k_w_base = kw * KSLICE_W;
  const int n_row0 = tile * 16;
  const int n_lo = n_row0 + r, n_hi = n_lo + 8;
  bh_u8* my_ring = ring + warp * (BH_D * TILE_BYTES);
  const bh_u32 bar0 = smem_u32(&bars[warp * BH_D]);
  const bh_u32 bar_w2 = smem_u32(&bars[BH_WARPS * BH_D + warp]);
  const bh_u32 bar_a = smem_u32(&bars[BH_WARPS * BH_D + BH_WARPS]);
  const bh_u64 pol = l2_ef_policy();

  if (lane == 0) {
#pragma unroll
    for (int d = 0; d < BH_D; ++d) mbar_init(bar0 + 8 * d, 1);
    mbar_init(bar_w2, 1);
    if (warp == 0) mbar_init(bar_a, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (active) {
#pragma unroll
      for (int d = 0; d < BH_D; ++d) {
        if (d < NCHUNK_W) {
          mbar_expect(bar0 + 8 * d, TILE_BYTES);
          tma_2d_ef(smem_u32(my_ring + d * TILE_BYTES), &w_tmap, k_w_base + d * 64, n_row0, bar0 + 8 * d, pol);
        }
      }
    }
  }
  __syncthreads();
#ifdef USE_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  if (warp == 0) {
    if (lane == 0) {
      mbar_expect(bar_a, (bh_u32)M * KSLICE_CTA * 2);
      const bh_u64 flag_addr = static_cast<bh_u64>(ws_table[BH_NRANKS]);
      const bh_u64 layout_addr = static_cast<bh_u64>(ws_table[BH_NRANKS + 1]);
      s_uflag = ld_acquire_gpu_s32(flag_addr + 8u);
      s_prev_clear = ld_relaxed_gpu_s64(layout_addr);
      s_comm_size = ld_relaxed_gpu_s64(layout_addr + 8u);
    }
    __syncwarp();
    for (int tok = lane; tok < M; tok += 32)
      bulk_g2s(smem_u32(As + tok * KS_PAD), A + (bh_i64)tok * lda, KSLICE_CTA * 2, bar_a);
  } else if (warp == 1) {
    const int btok = static_cast<int>(bonus_ptr[0]);
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (btok >= 0 && btok < vocab) {
      v = *reinterpret_cast<const uint4*>(W1 + static_cast<bh_i64>(btok) * 256 + lane * 8);
    }
    reinterpret_cast<uint4*>(s_lat)[lane] = v;
  }
  __syncthreads();

  const bh_u32 uflag = static_cast<bh_u32>(s_uflag);
  const bh_u32 tag = uflag + 1u;
  const bh_i64 comm_size = s_comm_size;
  const bh_i64 data_off = static_cast<bh_i64>(uflag % 3u) * comm_size;
  const bh_i64 prev_off = static_cast<bh_i64>((uflag + 2u) % 3u) * comm_size;
  const bh_u64 own = static_cast<bh_u64>(ws_table[rank]);
  const bh_i64 prev_clear_vecs = s_prev_clear >> 3;
  const bh_i64 rank_off = ((static_cast<bh_i64>(M) * static_cast<bh_i64>(pn) * 8ll + 15ll) & ~15ll);
#if BH_LOC_L2
  // this launch's slot; each CTA clears its column of the previous launch's slot (every row: M may change)
  bh_u64* loc_cur = loc_buf + static_cast<bh_i64>(uflag % 3u) * (LOC_ROWS * LOC_COLS);
  bh_u64* loc_prv = loc_buf + static_cast<bh_i64>((uflag + 2u) % 3u) * (LOC_ROWS * LOC_COLS);
  if (tid < LOC_ROWS) {
    st_relaxed_gpu_u64(reinterpret_cast<bh_u64>(loc_prv + tid * LOC_COLS + blockIdx.x), 0ull);
  }
#endif
  const int own_clear_v4 = static_cast<int>((rank_off + static_cast<bh_i64>(M) * BH_NRANKS * 8ll + 15ll) / 16ll);
  const bh_i64 total_clear_v4 = (prev_clear_vecs > static_cast<bh_i64>(own_clear_v4))
                                    ? prev_clear_vecs
                                    : static_cast<bh_i64>(own_clear_v4);
  for (bh_i64 c = static_cast<bh_i64>(blockIdx.x) * THREADS + tid; c < total_clear_v4;
       c += static_cast<bh_i64>(pn) * THREADS) {
    st_relaxed_gpu_v4_zero(own + prev_off + c * 16ll);
  }
  mbar_wait(bar_a, 0);

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int ldm_m = lane >> 3, ldm_row = (lane & 7) + ((ldm_m & 1) << 3), ldm_kbit = ldm_m >> 1;

  if (active) {
    const bh_u32* arow_base = (r < M) ? reinterpret_cast<const bh_u32*>(As + r * KS_PAD + k_w_base) : nullptr;
#pragma unroll 1
    for (int c = 0; c < NCHUNK_W; ++c) {
      const int slot = c % BH_D;
      const int par = (c / BH_D) & 1;
      mbar_wait(bar0 + 8 * slot, par);
      const bh_u32 stage_addr = smem_u32(my_ring + slot * TILE_BYTES);
      bh_u32 a0[4], a1[4], a2[4], a3[4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int c16 = 2 * ks + ldm_kbit;
        ldmatrix_x4(a0[ks], a1[ks], a2[ks], a3[ks], stage_addr + ldm_row * 128 + (c16 ^ (ldm_row & 7)) * 16);
      }
      __syncwarp();
      if (lane == 0) {
        if (c + BH_D < NCHUNK_W) {
          mbar_expect(bar0 + 8 * slot, TILE_BYTES);
          tma_2d_ef(stage_addr, &w_tmap, k_w_base + (c + BH_D) * 64, n_row0, bar0 + 8 * slot, pol);
        } else if (c >= NCHUNK_W - BH_D && c < NCHUNK_W - BH_D + W2_PER_WARP) {
          const int w2_idx = c - (NCHUNK_W - BH_D);
          if (w2_idx == 0) mbar_expect(bar_w2, W2_PER_WARP * TILE_BYTES);
          tma_2d(stage_addr, &w2_tmap, (kw * W2_PER_WARP + w2_idx) * 64, n_row0, bar_w2);
        }
      }
      const bh_u32* arow = arow_base ? (arow_base + c * 32) : nullptr;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const bh_u32 b0 = arow ? arow[ks * 8 + q] : 0u;
        const bh_u32 b1 = arow ? arow[ks * 8 + 4 + q] : 0u;
        mma16816(acc, a0[ks], a1[ks], a2[ks], a3[ks], b0, b1);
      }
    }
  }

  if (active) mbar_wait(bar_w2, 0);

  __syncthreads();
  float* red_smem = reinterpret_cast<float*>(As);
  if (active && kw > 0) {
    float* dst = red_smem + ((tile_local * (BH_KW - 1) + (kw - 1)) * 32 + lane) * 4;
    dst[0] = acc[0]; dst[1] = acc[1]; dst[2] = acc[2]; dst[3] = acc[3];
  }
  __syncthreads();
  if (active && kw == 0) {
#pragma unroll
    for (int k = 1; k < BH_KW; ++k) {
      const float* src = red_smem + ((tile_local * (BH_KW - 1) + (k - 1)) * 32 + lane) * 4;
      acc[0] += src[0]; acc[1] += src[1]; acc[2] += src[2]; acc[3] += src[3];
    }
    const int t0 = 2 * q, loc_lo = n_lo - row0, loc_hi = n_hi - row0;
    if (t0 < M) { s_base[t0][loc_lo] = __float2bfloat16_rn(acc[0]); s_base[t0][loc_hi] = __float2bfloat16_rn(acc[2]); }
    if (t0 + 1 < M) {
      s_base[t0 + 1][loc_lo] = __float2bfloat16_rn(acc[1]);
      s_base[t0 + 1][loc_hi] = __float2bfloat16_rn(acc[3]);
    }
  }
  __syncthreads();

  constexpr int CTA0_WARPS = (HOP1_WARPS > TILES_CTA_MAX) ? HOP1_WARPS : TILES_CTA_MAX;
  const int alive_warps = (blockIdx.x == 0) ? CTA0_WARPS : TILES_CTA_MAX;
  if (warp >= alive_warps) return;

  bh_u32 w2_base[4];
  if (warp < TILES_CTA_MAX && active) {
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      const int src_kw = kc / W2_PER_WARP;
      const int w2_idx = kc % W2_PER_WARP;
      const int src_warp = src_kw * TILES_CTA_MAX + tile_local;
      const int w2_slot = (NCHUNK_W - BH_D + w2_idx) % BH_D;
      w2_base[kc] = smem_u32(ring + (src_warp * BH_D + w2_slot) * TILE_BYTES);
    }
  }

  for (int k = 0; k < M; ++k) {
    if (warp < TILES_CTA_MAX) {
      bh_i64 my_k = make_key(f32_to_okey(__int_as_float((int)0xFF800000u)), vocab);
      if (active) {
        float dacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
          const bh_u32 saddr = w2_base[kc];
          const bh_u32* l_ptr = (r == 0) ? reinterpret_cast<const bh_u32*>(s_lat + kc * 64) : nullptr;
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            bh_u32 a0, a1, a2, a3;
            const int c16 = 2 * ks + ldm_kbit;
            ldmatrix_x4(a0, a1, a2, a3, saddr + ldm_row * 128 + (c16 ^ (ldm_row & 7)) * 16);
            const bh_u32 b0 = l_ptr ? l_ptr[ks * 8 + q] : 0u;
            const bh_u32 b1 = l_ptr ? l_ptr[ks * 8 + 4 + q] : 0u;
            mma16816(dacc, a0, a1, a2, a3, b0, b1);
          }
        }
        if (q == 0) {
          const int gid_lo = vocab_offset + n_lo;
          const int gid_hi = vocab_offset + n_hi;
          if (gid_lo < vocab) {
            float logit = __fadd_rn(__bfloat162float(s_base[k][n_lo - row0]),
                                    __bfloat162float(__float2bfloat16_rn(dacc[0])));
            my_k = make_key(f32_to_okey(logit), gid_lo);
          }
          if (gid_hi < vocab) {
            float logit = __fadd_rn(__bfloat162float(s_base[k][n_hi - row0]),
                                    __bfloat162float(__float2bfloat16_rn(dacc[2])));
            bh_i64 kh = make_key(f32_to_okey(logit), gid_hi);
            if (kh > my_k) my_k = kh;
          }
        }
      }
#pragma unroll
      for (int off = 16; off >= 4; off >>= 1) {
        bh_u32 hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<bh_u32>(static_cast<bh_u64>(my_k) >> 32), off);
        bh_u32 lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<bh_u32>(my_k), off);
        bh_i64 o = static_cast<bh_i64>((static_cast<bh_u64>(hi) << 32) | static_cast<bh_u64>(lo));
        if (o > my_k) my_k = o;
      }
      if (lane == 0) s_tkey[tile_local] = my_k;
      asm volatile("bar.sync 1, %0;" ::"n"(TILES_CTA_MAX * 32) : "memory");

      if (warp == 0 && lane == 0) {
        bh_i64 tk = s_tkey[0];
        for (int tl = 1; tl < ntiles_cta; ++tl) {
          if (s_tkey[tl] > tk) tk = s_tkey[tl];
        }
        if (blockIdx.x == 0) {
          s_h1_raw[0] = tk;
        } else {
#if BH_LOC_L2
          const bh_u64 dst_h1 = reinterpret_cast<bh_u64>(loc_cur + k * LOC_COLS + blockIdx.x);
#else
          const bh_u64 dst_h1 =
              own + data_off +
              (static_cast<bh_i64>(k) * static_cast<bh_i64>(pn) + static_cast<bh_i64>(blockIdx.x)) * 8ll;
#endif
          st_relaxed_gpu_u64(dst_h1, key_to_entry(tk, tag));
        }
      }
    }

    if (blockIdx.x == 0 && warp < HOP1_WARPS) {
      if (tid > 0 && tid < pn) {
#if BH_LOC_L2
        const bh_u64 addr = reinterpret_cast<bh_u64>(loc_cur + k * LOC_COLS + tid);
#else
        const bh_u64 addr =
            own + data_off + (static_cast<bh_i64>(k) * static_cast<bh_i64>(pn) + static_cast<bh_i64>(tid)) * 8ll;
#endif
        bh_u64 e = ld_relaxed_gpu_u64(addr);
        while (static_cast<bh_u32>((e >> 50) & _TAG_MOD) != tag) {
          e = ld_relaxed_gpu_u64(addr);
        }
        s_h1_raw[tid] = entry_to_key(e);
      } else if (tid >= pn) {
        s_h1_raw[tid] = make_key(f32_to_okey(__int_as_float((int)0xFF800000u)), vocab);
      }
      asm volatile("bar.sync 2, %0;" ::"n"(HOP1_THREADS) : "memory");
      bh_i64 wk = s_h1_raw[tid];
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        bh_u32 hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<bh_u32>(static_cast<bh_u64>(wk) >> 32), off);
        bh_u32 lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<bh_u32>(wk), off);
        bh_i64 o = static_cast<bh_i64>((static_cast<bh_u64>(hi) << 32) | static_cast<bh_u64>(lo));
        if (o > wk) wk = o;
      }
      if (lane == 0) s_h1_warp[warp] = wk;
      asm volatile("bar.sync 2, %0;" ::"n"(HOP1_THREADS) : "memory");
      if (tid == 0) {
        bh_i64 rk = s_h1_warp[0];
#pragma unroll
        for (int w_i = 1; w_i < HOP1_WARPS; ++w_i) {
          if (s_h1_warp[w_i] > rk) rk = s_h1_warp[w_i];
        }
        const bh_u64 ent = key_to_entry(rk, tag);
        const bh_i64 dst_off = data_off + rank_off + (static_cast<bh_i64>(k) * BH_NRANKS + rank) * 8ll;
#if BH_MCAST == 1
        const bh_u64 mc_buf = static_cast<bh_u64>(ws_table[BH_NRANKS + 2]);
        multimem_st_u64(mc_buf + dst_off, ent);
#else
        for (int rr = 0; rr < BH_NRANKS; ++rr)
          st_relaxed_sys_u64(static_cast<bh_u64>(ws_table[rr]) + dst_off, ent);
#endif
      }
    }

    if (warp == 0) {
      const bool is_fin = (blockIdx.x == 0);
      if (k < M - 1 || is_fin) {
        if (lane < BH_NRANKS) {
          const bh_u64 addr = own + data_off + rank_off + (static_cast<bh_i64>(k) * BH_NRANKS + lane) * 8ll;
          bh_u64 e = ld_relaxed_sys_u64(addr);
          while (static_cast<bh_u32>((e >> 50) & _TAG_MOD) != tag) {
            asm volatile("nanosleep.u32 %0;" ::"n"(BH_SLEEP_NS));
            e = ld_relaxed_sys_u64(addr);
          }
          s_rk[lane] = entry_to_key(e);
        }
        __syncwarp();
        if (lane == 0) {
          bh_i64 rk = s_rk[0];
#pragma unroll
          for (int rr = 1; rr < BH_NRANKS; ++rr) {
            if (s_rk[rr] > rk) rk = s_rk[rr];
          }
          int g = key_to_gid(rk);
          if (g >= vocab) g = -1;
          s_tok[k] = g;
        }
        __syncwarp();
        int ti = s_tok[k];
        if (k < M - 1) {
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (ti >= 0 && ti < vocab) {
            v = *reinterpret_cast<const uint4*>(W1 + static_cast<bh_i64>(ti) * 256 + lane * 8);
          }
          reinterpret_cast<uint4*>(s_lat)[lane] = v;
        } else {
          if (lane < M) {
            int tk = s_tok[lane];
            out_tok[lane] = tk;
            if (write_next) next_tok[lane + 1] = tk;
          }
          if (lane == 0 && write_next) next_tok[0] = static_cast<int>(bonus_ptr[0]);
          __syncwarp();
          if (lane == 0) {
            const bh_u64 flag_addr = static_cast<bh_u64>(ws_table[BH_NRANKS]);
            const bh_u64 layout_addr = static_cast<bh_u64>(ws_table[BH_NRANKS + 1]);
            st_relaxed_gpu_s64(layout_addr, static_cast<bh_i64>(own_clear_v4) * 8ll);
            st_release_gpu_s32(flag_addr + 8u, static_cast<int>((uflag + 1u) % _TAG_MOD));
#ifdef USE_PDL
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
          }
        }
      }
    }
    if (k < M - 1 && warp < TILES_CTA_MAX) {
      asm volatile("bar.sync 1, %0;" ::"n"(TILES_CTA_MAX * 32) : "memory");
    }
  }
}
"""

_LOCK = threading.Lock()
_KERNELS: dict = {}
_TMAPS: dict = {}
_LOGGED: set = set()
_LOC_BUFS: dict = {}


def _pdl() -> bool:
    """PDL launches: the engine's import-time ``TRTLLM_ENABLE_PDL``."""
    from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

    return TRTLLM_ENABLE_PDL


def _check(result, what: str):
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    err = result[0]
    ok = (
        err == cu.CUresult.CUDA_SUCCESS
        if isinstance(err, cu.CUresult)
        else err == nvrtc.nvrtcResult.NVRTC_SUCCESS
    )
    if not ok:
        raise RuntimeError(f"bf16_head_markov {what}: {err}")
    if len(result) == 1:
        return None
    return result[1] if len(result) == 2 else result[1:]


class _Kernel:
    """One NVRTC build of ``bf16_head_markov_kernel`` for its compile-time shape."""

    # The head's and W2's ``CUtensorMap`` parameters pass by address; every other parameter is a ctypes scalar.
    _TMAP_PARAMS = (2, 3)

    def __init__(
        self,
        device_index: int,
        k: int,
        warps: int,
        nranks: int,
        mcast: bool,
        m_smem: int,
        hop1_warps: int,
        pdl: bool,
        smem: int,
        bid_map: bool,
        ring: int = _D,
        loc_l2: bool = False,
        sleep_ns: int = _SLEEP_NS,
    ):
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        self._cu = cu
        prog = _check(
            nvrtc.nvrtcCreateProgram(_SRC.encode(), b"bf16_head_markov.cu", 0, [], []),
            "nvrtcCreateProgram",
        )
        major, minor = torch.cuda.get_device_capability(device_index)
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
        opts = [
            f"--gpu-architecture=sm_{major}{minor}a".encode(),
            b"-std=c++17",
            f"--include-path={cuda_home}/include".encode(),
            f"-DBH_KDIM={k}".encode(),
            f"-DBH_KW={_KW}".encode(),
            f"-DBH_D={ring}".encode(),
            f"-DBH_WARPS={warps}".encode(),
            f"-DBH_NRANKS={nranks}".encode(),
            f"-DBH_MCAST={int(mcast)}".encode(),
            f"-DBH_M_SMEM={m_smem}".encode(),
            f"-DBH_HOP1_WARPS={hop1_warps}".encode(),
            f"-DBH_BID_MAP={int(bid_map)}".encode(),
            f"-DBH_LOC_L2={int(loc_l2)}".encode(),
            f"-DLOC_ROWS={_LOC_ROWS}".encode(),
            f"-DLOC_COLS={_LOC_COLS}".encode(),
            f"-DBH_SLEEP_NS={sleep_ns}".encode(),
        ]
        if pdl:
            opts.append(b"-DUSE_PDL")
        if nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            size = _check(nvrtc.nvrtcGetProgramLogSize(prog), "nvrtcGetProgramLogSize")
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            nvrtc.nvrtcDestroyProgram(prog)
            raise RuntimeError("bf16_head_markov NVRTC failed:\n" + log.decode(errors="replace"))
        self.cubin = b" " * _check(nvrtc.nvrtcGetCUBINSize(prog), "nvrtcGetCUBINSize")
        _check(nvrtc.nvrtcGetCUBIN(prog, self.cubin), "nvrtcGetCUBIN")
        nvrtc.nvrtcDestroyProgram(prog)
        torch.zeros(1, device=torch.device("cuda", device_index))
        self.module = _check(cu.cuModuleLoadData(self.cubin), "cuModuleLoadData")
        self.fn = _check(
            cu.cuModuleGetFunction(self.module, b"bf16_head_markov_kernel"),
            "cuModuleGetFunction",
        )
        _check(
            cu.cuFuncSetAttribute(
                self.fn,
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem,
            ),
            "cuFuncSetAttribute",
        )
        self.threads = warps * 32
        self.smem = smem
        self.pdl = pdl

    def launch(self, grid: int, args) -> None:
        cu = self._cu
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = self.threads, 1, 1
        cfg.sharedMemBytes = self.smem
        cfg.hStream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        cfg.numAttrs = 0
        if self.pdl:
            attr = cu.CUlaunchAttribute()
            attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            attr.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [attr]
            cfg.numAttrs = 1
        ptrs = (ctypes.c_void_p * len(args))(
            *[
                a.getPtr() if i in self._TMAP_PARAMS else ctypes.addressof(a)
                for i, a in enumerate(args)
            ]
        )
        _check(cu.cuLaunchKernelEx(cfg, self.fn, ctypes.addressof(ptrs), 0), "cuLaunchKernelEx")


def _tmap(ptr: int, rows: int, cols: int, l2_256: bool):
    """A 2D BF16 TMA map of a row-major ``[rows, cols]`` matrix: 64 x 16 boxes, 128-byte swizzle."""
    key = (ptr, rows, cols, l2_256)
    tmap = _TMAPS.get(key)
    if tmap is not None:
        return tmap
    from cuda.bindings import driver as cu

    promo = (
        cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B
        if l2_256
        else cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B
    )
    res = cu.cuTensorMapEncodeTiled(
        cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2,
        ptr,
        [cu.cuuint64_t(cols), cu.cuuint64_t(rows)],
        [cu.cuuint64_t(cols * 2)],
        [cu.cuuint32_t(CHUNK), cu.cuuint32_t(TILE_N)],
        [cu.cuuint32_t(1), cu.cuuint32_t(1)],
        cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        promo,
        cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if res[0] != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled({rows}x{cols}) failed: {res[0]}")
    _TMAPS[key] = res[1]
    return res[1]


# ---------------------------------------------------------------- die-local head rows
@dataclass
class DieTopology:
    """Die of every SM (``%smid`` 0 .. SMs - 1) and each SM's index among its die's SMs."""

    true_die: torch.Tensor  # int32 [SMs]
    slot: torch.Tensor  # int32 [SMs]
    n_lo: int  # SMs of die ``dom_lo`` (the die with more SMs)
    n_hi: int
    dom_lo: int


_TOPOLOGIES: dict = {}


def _die_table_errors() -> tuple:
    """The errors of a die-table measurement where the driver, the bindings or CuTe DSL cannot run it."""
    try:
        from cutlass.base_dsl.common import DSLBaseError
    except ImportError:
        return (ImportError, RuntimeError)
    return (DSLBaseError, ImportError, RuntimeError)


def die_topology(device_index: int) -> Optional[DieTopology]:
    """The SM -> die table of a two-die device (measured once), or None (no clear table, or SM ids
    that are not exactly 0 .. SMs - 1)."""
    if device_index in _TOPOLOGIES:
        return _TOPOLOGIES[device_index]
    if torch.cuda.is_current_stream_capturing():
        return None
    topo = None
    try:
        from tensorrt_llm._torch.kernels.blackwell.rubin_die_locality import sm_die_table

        table = sm_die_table(device_index)
        sms = torch.cuda.get_device_properties(device_index).multi_processor_count
        if table is not None and len(table) == sms:
            n0, n1 = table.count(0), table.count(1)
            dom_lo = 0 if n0 >= n1 else 1
            counts = [0, 0]
            slots = []
            for die in table:
                slots.append(counts[die])
                counts[die] += 1
            dev = torch.device("cuda", device_index)
            topo = DieTopology(
                true_die=torch.tensor(table, dtype=torch.int32, device=dev),
                slot=torch.tensor(slots, dtype=torch.int32, device=dev),
                n_lo=max(n0, n1),
                n_hi=min(n0, n1),
                dom_lo=dom_lo,
            )
    except _die_table_errors() as e:  # the block-index tile map stays
        logger.warning(f"bf16_head_markov: no die table ({e!r}); block-index tile map")
        topo = None
    _TOPOLOGIES[device_index] = topo
    return topo


def _die_prop(device_index: int, die: int):
    from cuda.bindings import driver as cu

    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
    prop.location.localized.deviceId = device_index
    prop.location.localized.localityDomainId = die
    return prop


def _address_die(address: int) -> Optional[int]:
    """The locality domain the driver reports for ``address`` (None if it reports none)."""
    # (the query as rubin_die_locality resolved it at import against the installed cuda-bindings)
    from tensorrt_llm._torch.kernels.blackwell.rubin_die_locality import (
        _POINTER_LOCALITY_DOMAIN_ORDINAL as attribute,
    )

    if attribute is None:
        return None
    value = ctypes.c_int(-1)
    status = ctypes.CDLL("libcuda.so.1").cuPointerGetAttribute(
        ctypes.byref(value), ctypes.c_int(int(attribute)), ctypes.c_uint64(address)
    )
    return value.value if status == 0 and value.value >= 0 else None


class DieRowsMirror:
    """A read-only copy of a BF16 ``[N, K]`` head shard in one virtual range: rows ``[0, split_rows)``
    in memory of die ``dom_lo``, the rest in memory of the other die (bitwise the same rows)."""

    def __init__(self, weight: torch.Tensor, topo: DieTopology):
        from cuda.bindings import driver as cu

        assert weight.dim() == 2 and weight.dtype == torch.bfloat16 and weight.is_contiguous()
        dev = weight.device.index
        n, k = weight.shape
        row_bytes = k * 2
        self.n_rows, self.k_cols = n, k
        self.dom_lo = topo.dom_lo
        prop_lo, prop_hi = _die_prop(dev, topo.dom_lo), _die_prop(dev, 1 - topo.dom_lo)
        gran = int(
            _check(
                cu.cuMemGetAllocationGranularity(
                    prop_lo, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
                ),
                "cuMemGetAllocationGranularity",
            )
        )
        # Split on a row that starts a granule (and a tile): rows of one granule never straddle dies.
        unit = math.lcm(gran // math.gcd(gran, row_bytes), TILE_N)
        target = n * topo.n_lo / (topo.n_lo + topo.n_hi)
        split = max(1, min((n - 1) // unit, int(round(target / unit)))) * unit
        if not 0 < split < n:
            raise RuntimeError(f"no die split of {n} rows in units of {unit}")
        self.split_rows = split
        lo_bytes = split * row_bytes
        hi_bytes = -(-((n - split) * row_bytes) // gran) * gran
        self.nbytes = lo_bytes + hi_bytes
        handles: list = []
        state = {"va": 0, "mapped": False}
        self._finalizer = weakref.finalize(
            self, DieRowsMirror._release, state, handles, self.nbytes
        )
        handles.append(_check(cu.cuMemCreate(lo_bytes, prop_lo, 0), "cuMemCreate(lo)"))
        handles.append(_check(cu.cuMemCreate(hi_bytes, prop_hi, 0), "cuMemCreate(hi)"))
        va = int(_check(cu.cuMemAddressReserve(self.nbytes, gran, 0, 0), "cuMemAddressReserve"))
        state["va"] = va
        _check(cu.cuMemMap(va, lo_bytes, 0, handles[0], 0), "cuMemMap(lo)")
        _check(cu.cuMemMap(va + lo_bytes, hi_bytes, 0, handles[1], 0), "cuMemMap(hi)")
        state["mapped"] = True
        access = cu.CUmemAccessDesc()
        access.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = dev
        access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _check(cu.cuMemSetAccess(va, self.nbytes, [access], 1), "cuMemSetAccess")
        self.base = va
        probes = (va, va + lo_bytes - 1, va + lo_bytes, va + self.nbytes - 1)
        want = (topo.dom_lo, topo.dom_lo, 1 - topo.dom_lo, 1 - topo.dom_lo)
        got = tuple(_address_die(a) for a in probes)
        if any(g is not None and g != w for g, w in zip(got, want)):
            raise RuntimeError(f"die mirror placement {got}, requested {want}")
        raw = torch.as_tensor(self, device=weight.device)
        self.weight = raw[: n * row_bytes].view(torch.bfloat16).view(n, k)
        self.weight.copy_(weight)

    @property
    def __cuda_array_interface__(self) -> dict:
        return {"shape": (self.nbytes,), "typestr": "|u1", "data": (self.base, False), "version": 3}

    @staticmethod
    def _release(state: dict, handles: list, nbytes: int) -> None:
        from cuda.bindings import driver as cu

        if state["mapped"]:
            cu.cuMemUnmap(state["va"], nbytes)
        for handle in handles:
            cu.cuMemRelease(handle)
        if state["va"]:
            cu.cuMemAddressFree(state["va"], nbytes)


def _weight_key(weight: torch.Tensor) -> tuple:
    return (
        weight.device.index,
        weight.data_ptr(),
        tuple(weight.shape),
        None if weight.is_inference() else weight._version,
    )


_MIRRORS: dict = {}


def prepare_head(weight: torch.Tensor) -> Optional[DieRowsMirror]:
    """Build (once) the die-local mirror of a head shard; call before the KV cache is sized (it holds a
    second copy of the shard). None where the device has no die table or the mirror fails."""
    key = _weight_key(weight)
    if key in _MIRRORS:
        return _MIRRORS[key]
    mirror = None
    if not torch.cuda.is_current_stream_capturing():
        topo = die_topology(weight.device.index)
        if topo is not None:
            try:
                with torch.cuda.device(weight.device):
                    mirror = DieRowsMirror(weight, topo)
                    torch.cuda.current_stream().synchronize()
                logger.info(
                    f"bf16_head_markov: die-local mirror of the draft head shard {tuple(weight.shape)} "
                    f"(rows < {mirror.split_rows} on die {topo.dom_lo}; {mirror.nbytes >> 20} MiB)"
                )
            except (ImportError, OSError, RuntimeError) as e:
                # The original weight and the block-index map stay.
                logger.warning(
                    f"bf16_head_markov: no die-local mirror ({e!r}); block-index tile map"
                )
                mirror = None
    _MIRRORS[key] = mirror
    return mirror


def _config(
    m: int,
    n: int,
    k: int,
    sms: int,
    smem_per_sm: int,
    smem_optin: int,
    mirror,
    topo,
    ring: int = _D,
):
    """(warps, hop1 warps, dynamic smem, tiles_lo, cap_lo, cap_hi, dom_lo, bid_map, ring slots) or None. ``ring``:
    the ring slots per warp wanted, taken up to ``_TEP16_MAX_WARPS`` warps where they fit ``_TEP16_RING_SMEM``."""
    hop1_warps = -(-sms // 32)
    if not 1 <= hop1_warps <= 8:
        return None
    tiles_tot = n // TILE_N
    if mirror is not None and topo is not None:
        tiles_lo_raw = mirror.split_rows // TILE_N
        target_t = -(-tiles_tot // sms)
        lo_min = max(1, tiles_tot - target_t * topo.n_hi)
        lo_max = min(tiles_tot - 1, target_t * topo.n_lo)
        tiles_lo = max(lo_min, min(tiles_lo_raw, lo_max)) if lo_min <= lo_max else tiles_lo_raw
        max_t = max(-(-tiles_lo // topo.n_lo), -(-(tiles_tot - tiles_lo) // topo.n_hi))
        cap_lo, cap_hi, dom_lo, bid_map = topo.n_lo, topo.n_hi, topo.dom_lo, False
    else:
        tiles_lo, max_t = tiles_tot, -(-tiles_tot // sms)
        cap_lo, cap_hi, dom_lo, bid_map = sms, 1, 0, True
    warps = max_t * _KW
    if warps > 32 or warps < hop1_warps:
        return None
    a_bytes = m * (k + 8) * 2
    a_smem = (a_bytes + 1023) & ~1023
    if ring != _D and not (
        warps <= _TEP16_MAX_WARPS
        and a_smem + warps * ring * 2048 <= min(_TEP16_RING_SMEM, SMEM_LIMIT - 4096, smem_optin)
    ):
        ring = _D
    smem = a_smem + warps * ring * 2048
    # One CTA per SM: the die map gives every SM's CTA its own tiles by %smid.
    smem = max(smem, smem_per_sm // 2 + 4096)
    if smem > min(SMEM_LIMIT - 4096, smem_optin):
        return None
    return warps, hop1_warps, smem, tiles_lo, cap_lo, cap_hi, dom_lo, bid_map, ring


def markov_head(
    x: torch.Tensor,
    weight: torch.Tensor,
    w2: torch.Tensor,
    w1: torch.Tensor,
    bonus: torch.Tensor,
    table: torch.Tensor,
    *,
    rank: int,
    nranks: int,
    vocab_offset: int,
    vocab: int,
    mcast: bool,
    slot_bytes: int,
    next_tokens: bool = False,
    tep16: bool = False,
):
    """Draft tokens ``[1, M]`` (``next_tokens``: also ``[1, M + 1]``) of the draft head ``x @ weight.T`` and the Markov
    chain over this rank's shard, or None where it does not apply; every rank calls it with the same shapes."""
    if (
        x.dim() != 2
        or weight.dim() != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        # 16: the TEP16 layout's exchange over both attention replicas (dspark_markov_chain.markov_head_replicas).
        or nranks not in (2, 4, 8, 16)
        or not x.is_cuda
    ):
        return None
    m, k = x.shape
    n, wk = weight.shape
    if (
        not 2 <= m <= MAX_POSITIONS
        or k != wk
        or n % TILE_N
        or k % (_KW * CHUNK)
        or k // (_KW * CHUNK) <= _D
        or x.stride(1) != 1
        or (x.stride(0) * 2) % 16
        or not weight.is_contiguous()
        or w2.shape != (n, MARKOV_RANK)
        or w2.dtype != torch.bfloat16
        or not w2.is_contiguous()
        or w1.dim() != 2
        or w1.shape[1] != MARKOV_RANK
        or w1.dtype != torch.bfloat16
        or not w1.is_contiguous()
        or vocab > _MAX_VOCAB
        or bonus.numel() != 1
        or bonus.dtype != torch.int64
        or table.numel() < nranks + (3 if mcast else 2)
    ):
        return None
    dev = x.device.index
    props = torch.cuda.get_device_properties(dev)
    sms = props.multi_processor_count
    # The local slot [M, CTAs] and the rank slot [M, ranks] of one launch.
    if ((m * sms * 8 + 15) & ~15) + m * nranks * 8 > slot_bytes:
        return None
    mirror = _MIRRORS.get(_weight_key(weight))
    topo = _TOPOLOGIES.get(dev) if mirror is not None else None
    cfg = _config(
        m,
        n,
        k,
        sms,
        props.shared_memory_per_multiprocessor,
        props.shared_memory_per_block_optin,
        mirror,
        topo,
        ring=_TEP16_D if tep16 else _D,
    )
    if cfg is None:
        return None
    warps, hop1_warps, smem, tiles_lo, cap_lo, cap_hi, dom_lo, bid_map, ring = cfg
    loc_buf = None
    if tep16 and sms <= _LOC_COLS and m <= _LOC_ROWS:
        loc_key = (dev, table.data_ptr())
        loc_buf = _LOC_BUFS.get(loc_key)
        if loc_buf is None and not torch.cuda.is_current_stream_capturing():
            with _LOCK:
                loc_buf = _LOC_BUFS.setdefault(
                    loc_key,
                    torch.zeros(3 * _LOC_ROWS * _LOC_COLS, dtype=torch.int64, device=x.device),
                )
    loc_l2 = loc_buf is not None
    sleep_ns = _TEP16_SLEEP_NS if tep16 else _SLEEP_NS
    pdl = _pdl()
    # Allocations and row views of them are aligned, so a misaligned operand is a caller error, not a kernel choice.
    for name, t in (("x", x), ("weight", weight), ("w2", w2)):
        if t.data_ptr() % 16:
            raise ValueError(f"bf16_head_markov: {name} is not 16-byte aligned")
    key = (dev, k, warps, nranks, bool(mcast), m, hop1_warps, pdl, smem, bid_map, ring, loc_l2,
           sleep_ns)  # fmt: skip
    kern = _KERNELS.get(key)
    if kern is None:
        # Built by the first eager call (the warm-up, on every rank); a failed build raises.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"bf16_head_markov: no kernel {key} in a CUDA-graph capture; an eager call builds it"
            )
        with _LOCK:
            kern = _KERNELS.get(key)
            if kern is None:
                kern = _KERNELS[key] = _Kernel(
                    dev, k, warps, nranks, bool(mcast), m, hop1_warps, pdl, smem, bid_map, ring, loc_l2,
                    sleep_ns,
                )  # fmt: skip
    head = mirror.weight if mirror is not None else weight
    head_map = _tmap(head.data_ptr(), n, k, True)
    w2_map = _tmap(w2.data_ptr(), n, MARKOV_RANK, False)
    if topo is None:
        # Unread with the block-index tile map: any int32 table.
        topo_die = topo_slot = table
    else:
        topo_die, topo_slot = topo.true_die, topo.slot
    out = torch.empty((1, m), dtype=torch.int32, device=x.device)
    nxt = torch.empty((1, m + 1), dtype=torch.int32, device=x.device) if next_tokens else out
    args = [
        ctypes.c_uint64(x.data_ptr()),
        ctypes.c_int64(x.stride(0)),
        head_map,
        w2_map,
        ctypes.c_uint64(w1.data_ptr()),
        ctypes.c_uint64(bonus.data_ptr()),
        ctypes.c_uint64(out.data_ptr()),
        ctypes.c_uint64(nxt.data_ptr()),
        ctypes.c_uint64(table.data_ptr()),
        ctypes.c_uint64(topo_die.data_ptr()),
        ctypes.c_uint64(topo_slot.data_ptr()),
        ctypes.c_int32(m),
        ctypes.c_int32(n),
        ctypes.c_int32(tiles_lo),
        ctypes.c_int32(n // TILE_N),
        ctypes.c_int32(cap_lo),
        ctypes.c_int32(cap_hi),
        ctypes.c_int32(dom_lo),
        ctypes.c_int32(sms),
        ctypes.c_int32(rank),
        ctypes.c_int32(vocab_offset),
        ctypes.c_int32(vocab),
        ctypes.c_int32(1 if next_tokens else 0),
    ]
    if loc_l2:
        args.append(ctypes.c_uint64(loc_buf.data_ptr()))
    log_key = (m, n, k, nranks, bool(mcast), bid_map, ring, loc_l2)
    if log_key not in _LOGGED:
        _LOGGED.add(log_key)
        logger.info(
            f"DSpark draft: the strict-BF16 draft head + Markov chain run fused (M={m}, "
            f"local vocabulary {n}, K={k}, TP{nranks} rank {rank}, mcast={int(bool(mcast))}, "
            f"{'block-index tile map, original weight' if bid_map else 'die tile map, die-local mirror'}, "
            f"{warps} warps x {sms} CTAs, {ring} ring slots, first hop "
            f"{'through the local buffer' if loc_l2 else 'through the workspace'}, {sleep_ns} ns polls)"
        )
    kern.launch(sms, args)
    return (out, nxt) if next_tokens else out


__all__ = ["DieRowsMirror", "DieTopology", "die_topology", "markov_head", "prepare_head"]
