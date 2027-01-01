# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 low-M warp-MMA kernels (NVRTC) for 5- and 6-row decode projections of the DSpark draft and its target;
each part runs one ``mxfp8_lowm_linear`` signature (``QB``, ``QKVA`` and ``O_A`` sum K in another FP32 order)."""

from __future__ import annotations

import ctypes
import functools
import struct
import threading
from typing import Optional, Tuple, Union

import torch

from tensorrt_llm.logger import logger

#: The row counts it serves (an op shape boundary: the 5-row draft block and the 6-row captured rows).
ROWS = (5, 6)
#: The row counts of the target's parts (an op shape boundary: a verify step of one token and five drafts).
ONE_REQUEST_DECODE_ROWS = (6,)
ROPE_DIM = 64
#: The preferred shared-memory carveout (%) of the decode chain's NVRTC kernels, as its direct decode and mHC use.
DECODE_CHAIN_SMEM_CARVEOUT = 0

GEMM_SRC = r"""
typedef unsigned short bf16_t;
typedef unsigned char u8_t;
typedef unsigned int u32_t;
typedef long long i64_t;

#define CHUNK 64
#define GROUP 32
#define N_TILE 8
#define COLS (N_TILE * N_TILES)
#define TILES_PER_NW (N_TILES / N_WARPS)
#define CHUNKS_PER_WARP (K_EXTENT / (K_WARPS * CHUNK))
#define BLOCK_THREADS (32 * K_WARPS * N_WARPS)
#define RED_STRIDE (COLS + 1)
#define SCALE_K (K_EXTENT / GROUP)
#define SF_K_TILES ((SCALE_K + 3) / 4)

__device__ __forceinline__ void ld_cs_v4(const void* p, u32_t& a, u32_t& b, u32_t& c, u32_t& d) {
  asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p));
}

__device__ __forceinline__ void ld_ca_v8(
    const void* p,
    u32_t& r0, u32_t& r1, u32_t& r2, u32_t& r3,
    u32_t& r4, u32_t& r5, u32_t& r6, u32_t& r7) {
  asm volatile("ld.global.ca.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
                 "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7) : "l"(p));
}

// 4 E4M3 -> 4 BF16 (exact), times the BF16 scale pair s2 (a power of two: one exact rounding), as the CuTe
// kernel's `_fp8x4_to_bf16x4_s2`; the pinned form keeps a pre-wait conversion before griddepcontrol.wait.
__device__ __forceinline__ void fp8x4_to_bf16x4_s2(u32_t x, u32_t s2, u32_t& o0, u32_t& o1) {
  asm("{\n\t"
      ".reg .b16 lo, hi;\n\t"
      "mov.b32 {lo, hi}, %2;\n\t"
      "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\t"
      "cvt.rn.bf16x2.e4m3x2 %1, hi;\n\t"
      "mul.rn.bf16x2 %0, %0, %3;\n\t"
      "mul.rn.bf16x2 %1, %1, %3;\n\t"
      "}"
      : "=r"(o0), "=r"(o1) : "r"(x), "r"(s2));
}

__device__ __forceinline__ void fp8x4_to_bf16x4_s2_pinned(u32_t x, u32_t s2, u32_t& o0, u32_t& o1) {
  asm volatile("{\n\t"
      ".reg .b16 lo, hi;\n\t"
      "mov.b32 {lo, hi}, %2;\n\t"
      "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\t"
      "cvt.rn.bf16x2.e4m3x2 %1, hi;\n\t"
      "mul.rn.bf16x2 %0, %0, %3;\n\t"
      "mul.rn.bf16x2 %1, %1, %3;\n\t"
      "}"
      : "=r"(o0), "=r"(o1) : "r"(x), "r"(s2) : "memory");
}

__device__ __forceinline__ void st_bf16x2(void* p, float lo, float hi) {
  u32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  asm volatile("st.global.b32 [%0], %1;" :: "l"(p), "r"(r) : "memory");
}

__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    u32_t a0, u32_t a1, u32_t a2, u32_t a3, u32_t b0, u32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float f_mul(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float f_add(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float f_fma(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

// a * b + c as a contracting (FMA_CONTRACT=1) or a non-contracting (0) build of `a * b + c` computes it.
__device__ __forceinline__ float mad_c(float a, float b, float c) {
#if FMA_CONTRACT
  return f_fma(a, b, c);
#else
  return f_add(f_mul(a, b), c);
#endif
}

// Two BF16 of A times their gamma (FP32 product, rounded to BF16) and their squares added to sq (element 2i, then
// 2i + 1), as the CuTe kernel's `_rms_scale`.
__device__ __forceinline__ void bf16x2_gamma_sq(u32_t a_pair, u32_t g_pair, u32_t& out_pair, float& sq) {
  const float a0 = __uint_as_float(a_pair << 16);
  const float a1 = __uint_as_float(a_pair & 0xFFFF0000u);
  const float g0 = __uint_as_float(g_pair << 16);
  const float g1 = __uint_as_float(g_pair & 0xFFFF0000u);
  sq = mad_c(a0, a0, sq);
  sq = mad_c(a1, a1, sq);
  const float m0 = f_mul(a0, g0);
  const float m1 = f_mul(a1, g1);
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out_pair) : "f"(m0), "f"(m1));
}

__device__ __forceinline__ float f_div(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// The larger of a and b, NaN when either is.
__device__ __forceinline__ float f_max_nan(float a, float b) {
  float r;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// x rounded to BF16 (RN), as FP32.
__device__ __forceinline__ float f_round_bf16(float x) {
  u32_t b;
  asm("{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, %1;\n\tcvt.u32.u16 %0, h;\n\t}" : "=r"(b) : "f"(x));
  return __uint_as_float(b << 16);
}

// E2M1 nibbles of four FP32 values (saturating, RN), v0 lowest.
__device__ __forceinline__ u32_t f32x4_to_e2m1x4(float v0, float v1, float v2, float v3) {
  u32_t out;
  asm("{\n\t.reg .b8 a, b;\n\t.reg .b16 h;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 a, %2, %1;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b, %4, %3;\n\t"
      "mov.b16 h, {a, b};\n\tcvt.u32.u16 %0, h;\n\t}"
      : "=r"(out) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return out;
}

// The dependency wait; the dependents are released before it (PDL_RELEASE 0), after it (1) or by
// `pdl_release_after_stores` at the end (2).
__device__ __forceinline__ void pdl_wait() {
#if USE_PDL && PDL_RELEASE == 1
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#elif USE_PDL && PDL_RELEASE == 2
  asm volatile("griddepcontrol.wait;" ::: "memory");
#elif USE_PDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// PDL_RELEASE 2, after every thread's last store: a dependent may load the output before its own wait, and only a
// fence ahead of the trigger makes the stores visible to it (a release at exit does not); all threads fence first.
__device__ __forceinline__ void pdl_release_after_stores() {
#if USE_PDL && PDL_RELEASE == 2
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// The GEMM's CTA `bid`: output columns [bid * COLS, + COLS) of every row.
__device__ __forceinline__ void lowm_v4_cta(
    const unsigned bid,
    const bf16_t* __restrict__ gA,
    const u8_t*   __restrict__ gB,
    const u8_t*   __restrict__ gS,
    const bf16_t* __restrict__ gGamma,
    const int*    __restrict__ gPos,
    const float*  __restrict__ gCosSin,
    bf16_t*       __restrict__ gC,
    bf16_t*       __restrict__ gC2,
    int n_total,
    int split_n,
    int a_row_stride,
    float rms_eps) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int nw = (N_WARPS == 1) ? 0 : (wid / K_WARPS);
  const int kw = (N_WARPS == 1) ? wid : (wid % K_WARPS);
  const int n0 = bid * COLS;
  const int n0_nw = n0 + nw * (TILES_PER_NW * N_TILE);
  const int k_warp0 = kw * (CHUNKS_PER_WARP * CHUNK);

  // ---- weights + scales of this warp's tiles and K range (independent of the producer grid) ----
  u32_t b_raw[TILES_PER_NW][CHUNKS_PER_WARP][4];
  u32_t s2_reg[TILES_PER_NW][CHUNKS_PER_WARP];
#pragma unroll
  for (int nt = 0; nt < TILES_PER_NW; ++nt) {
    const int b_row = n0_nw + N_TILE * nt + r;
    const u8_t* brow_ptr = gB + (i64_t)b_row * K_EXTENT + k_warp0 + 16 * q;
#pragma unroll
    for (int c = 0; c < CHUNKS_PER_WARP; ++c) {
      ld_cs_v4(brow_ptr + c * CHUNK, b_raw[nt][c][0], b_raw[nt][c][1], b_raw[nt][c][2], b_raw[nt][c][3]);
      const int blk = (k_warp0 + c * CHUNK + 16 * q) / GROUP;  // this lane's 16 values share one scale
#if SCALE_SWIZZLED
      // 128-row tiles of [K/128 blocks, 32 rows, 4 row groups, 4 scales] (CUTLASS 128x4 swizzle)
      const i64_t off = (i64_t)(b_row >> 7) * ((i64_t)SF_K_TILES * 512) + (i64_t)(b_row & 31) * 16 +
                        (i64_t)((b_row & 127) >> 5) * 4 + (i64_t)(blk >> 2) * 512 + (blk & 3);
      const u32_t sb = ((u32_t)gS[off]) << 23;
#else
      const u32_t sb = ((u32_t)gS[(i64_t)b_row * SCALE_K + blk]) << 23;
#endif
      s2_reg[nt][c] = sb | (sb >> 16);  // the UE8M0 byte's FP32 bits >> 16: its BF16 bits, twice
    }
  }

#if PRE_DEQUANT
  u32_t w_pre[TILES_PER_NW][CHUNKS_PER_WARP][8];
#pragma unroll
  for (int nt = 0; nt < TILES_PER_NW; ++nt) {
#pragma unroll
    for (int c = 0; c < CHUNKS_PER_WARP; ++c) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        fp8x4_to_bf16x4_s2_pinned(b_raw[nt][c][w], s2_reg[nt][c], w_pre[nt][c][2 * w], w_pre[nt][c][2 * w + 1]);
      }
    }
  }
#endif

#if A_RMS_NORM
  u32_t g_reg[CHUNKS_PER_WARP][8];
  const bf16_t* g_base = gGamma + k_warp0 + 16 * q;
#pragma unroll
  for (int c = 0; c < CHUNKS_PER_WARP; ++c) {
    ld_ca_v8(g_base + c * CHUNK,
             g_reg[c][0], g_reg[c][1], g_reg[c][2], g_reg[c][3],
             g_reg[c][4], g_reg[c][5], g_reg[c][6], g_reg[c][7]);
  }
#endif

#if ROPE_EARLY && ROPE_HEAD > 0
  // this thread's epilogue RoPE operands (final before the producer grid starts: `gemm_defines(rope_early=True)`)
#if INDEX_PACK
  float rope_cs[2] = {0.f, 0.f};
  float rope_sn[2] = {0.f, 0.f};
  if (tid < ((M_ROWS + 3) / 4) * 32) {
    const int in_head = (n0 + 4 * (tid & 7)) % ROPE_HEAD;
    if (in_head >= ROPE_HEAD - 64) {
      const int pos = gPos[(tid >> 3) < M_ROWS ? (tid >> 3) : M_ROWS - 1];
      const int pair0 = (in_head - (ROPE_HEAD - 64)) >> 1;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        rope_cs[p] = gCosSin[(i64_t)pos * 64 + pair0 + p];
        rope_sn[p] = gCosSin[(i64_t)pos * 64 + 32 + pair0 + p];
      }
    }
  }
#else
  static_assert(M_ROWS * (COLS / 2) <= BLOCK_THREADS, "ROPE_EARLY: one epilogue item per thread");
  float rope_cs = 0.f;
  float rope_sn = 0.f;
  if (tid < M_ROWS * (COLS / 2)) {
    const int in_head = (n0 + 2 * (tid % (COLS / 2))) % ROPE_HEAD;
    if (in_head >= ROPE_HEAD - 64) {
      const int pos = gPos[tid / (COLS / 2)];
      const int pair = (in_head - (ROPE_HEAD - 64)) >> 1;
      rope_cs = gCosSin[(i64_t)pos * 64 + pair];
      rope_sn = gCosSin[(i64_t)pos * 64 + 32 + pair];
    }
  }
#endif
#endif

  pdl_wait();

  float acc[TILES_PER_NW / 2][4];
#pragma unroll
  for (int tp = 0; tp < TILES_PER_NW / 2; ++tp) {
    acc[tp][0] = 0.f; acc[tp][1] = 0.f; acc[tp][2] = 0.f; acc[tp][3] = 0.f;
  }

#if A_RMS_NORM
  float sq = 0.f;
#endif
  const bool row_valid = (r < M_ROWS);
  const bf16_t* a_base = gA + (i64_t)(row_valid ? r : 0) * a_row_stride + k_warp0 + 16 * q;

#pragma unroll
  for (int c = 0; c < CHUNKS_PER_WARP; ++c) {
    u32_t a_frag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (row_valid) {
      ld_ca_v8(a_base + c * CHUNK, a_frag[0], a_frag[1], a_frag[2], a_frag[3],
               a_frag[4], a_frag[5], a_frag[6], a_frag[7]);
    }
#if A_RMS_NORM
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      bf16x2_gamma_sq(a_frag[i], g_reg[c][i], a_frag[i], sq);
    }
#endif
#pragma unroll
    for (int tp = 0; tp < TILES_PER_NW / 2; ++tp) {
      u32_t wa[8], wb[8];
#if PRE_DEQUANT
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        wa[w] = w_pre[2 * tp][c][w];
        wb[w] = w_pre[2 * tp + 1][c][w];
      }
#else
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        fp8x4_to_bf16x4_s2(b_raw[2 * tp][c][w], s2_reg[2 * tp][c], wa[2 * w], wa[2 * w + 1]);
        fp8x4_to_bf16x4_s2(b_raw[2 * tp + 1][c][w], s2_reg[2 * tp + 1][c], wb[2 * w], wb[2 * w + 1]);
      }
#endif
      // A = the weights of tiles 2tp (rows 0-7) and 2tp + 1 (rows 8-15), B = the tokens (zeros past M_ROWS)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        mma_m16n8k16(acc[tp][0], acc[tp][1], acc[tp][2], acc[tp][3],
                     wa[2 * j], wb[2 * j], wa[2 * j + 1], wb[2 * j + 1],
                     a_frag[2 * j], a_frag[2 * j + 1]);
      }
    }
  }

  __shared__ __align__(16) float red[K_WARPS][M_ROWS][RED_STRIDE];
#if A_RMS_NORM
  __shared__ __align__(16) float row_sq[K_WARPS][M_ROWS];
  if (nw == 0) {
    sq = f_add(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 1));
    sq = f_add(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 2));
    if (q == 0 && r < M_ROWS) {
      row_sq[kw][r] = sq;
    }
  }
#endif
  const int col_nw = nw * (TILES_PER_NW * N_TILE);
#pragma unroll
  for (int tp = 0; tp < TILES_PER_NW / 2; ++tp) {
    // D = (16 columns of the tile pair) x (8 tokens): lane (r, q) holds columns 16tp + r, + 8 of tokens 2q, 2q + 1
    const int col0 = col_nw + 16 * tp + r;
    if (2 * q < M_ROWS) {
      red[kw][2 * q][col0] = acc[tp][0];
      red[kw][2 * q][col0 + 8] = acc[tp][2];
    }
    if (2 * q + 1 < M_ROWS) {
      red[kw][2 * q + 1][col0] = acc[tp][1];
      red[kw][2 * q + 1][col0 + 8] = acc[tp][3];
    }
  }
  __syncthreads();

#if INDEX_PACK
  // One E2M1 group per CTA: 8 lanes per row, 4 columns each; padding lanes repeat the last row and store nothing.
  const int head = n0 >> 7;
  const int group = (n0 & 127) >> 5;
  const int lane8 = tid & 7;
  const int row = tid >> 3;
  if (tid < ((M_ROWS + 3) / 4) * 32) {
    const int src = row < M_ROWS ? row : M_ROWS - 1;
    float vals[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float t = 0.f;
#pragma unroll
      for (int w = 0; w < K_WARPS; ++w) {
        t = f_add(t, red[w][src][4 * lane8 + j]);
      }
      vals[j] = t;
    }
#if A_RMS_NORM
    // the plain epilogue's 1/rms of the row, before the RoPE
    float ssum = 0.f;
#pragma unroll
    for (int w = 0; w < K_WARPS; ++w) {
      ssum = f_add(ssum, row_sq[w][src]);
    }
    float inv_rms;
    const float arg = mad_c(ssum, __uint_as_float(INV_K_BITS), rms_eps);
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(inv_rms) : "f"(arg));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      vals[j] = f_mul(vals[j], inv_rms);
    }
#endif
#if ROPE_HEAD > 0
    const int in_head = (n0 + 4 * lane8) % ROPE_HEAD;
    if (in_head >= ROPE_HEAD - 64) {
#if !ROPE_EARLY
      const int pos = gPos[src];
      const int pair0 = (in_head - (ROPE_HEAD - 64)) >> 1;
#endif
#pragma unroll
      for (int p = 0; p < 2; ++p) {
#if ROPE_EARLY
        const float cs = rope_cs[p];
        const float sn = rope_sn[p];
#else
        const float cs = gCosSin[(i64_t)pos * 64 + pair0 + p];
        const float sn = gCosSin[(i64_t)pos * 64 + 32 + pair0 + p];
#endif
        const float t0 = vals[2 * p];
        const float t1 = vals[2 * p + 1];
        vals[2 * p] = f_fma(t0, cs, -f_mul(t1, sn));
        vals[2 * p + 1] = f_fma(t1, cs, f_mul(t0, sn));
      }
    }
#endif
    float local_max = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      vals[j] = f_round_bf16(vals[j]);
      local_max = f_max_nan(local_max, f_max_nan(vals[j], -vals[j]));
    }
    local_max = f_max_nan(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 1));
    local_max = f_max_nan(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 2));
    local_max = f_max_nan(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 4));
    const bool group_nan = local_max != local_max;
    // ceil(log2(max(amax, 6 * 2^-126) / 6)), +inf as 128; 2^-exponent from its UE8M0 byte (byte 0: 2^-127)
    const float min_amax = __uint_as_float(0x01C00000u);
    const u32_t bits = __float_as_uint(f_div(local_max < min_amax ? min_amax : local_max, 6.0f));
    int exponent = (int)((bits >> 23) & 255u) - 127;
    if ((bits & 0x7FFFFFu) != 0u) exponent += 1;
    if (exponent > 128) exponent = 128;
    const u32_t inv_byte = (u32_t)((127 - exponent) & 255);
    const float inv_scale = exponent >= 128 ? 0.f : __uint_as_float(inv_byte == 0u ? 0x00400000u : (inv_byte << 23));
    const int scale_byte = group_nan ? 0 : ((exponent + 127) & 255);
    u32_t nibbles = f32x4_to_e2m1x4(f_mul(vals[0], inv_scale), f_mul(vals[1], inv_scale),
                                    f_mul(vals[2], inv_scale), f_mul(vals[3], inv_scale));
    if (group_nan) nibbles = 0x7777u;
    if (row < M_ROWS) {
      u8_t* data = (u8_t*)gC + (i64_t)row * (n_total >> 1) + head * 64 + group * 16 + 2 * lane8;
      *(unsigned short*)data = (unsigned short)(nibbles & 0xFFFFu);
      if (lane8 == 0) {
        ((u8_t*)gC2)[(i64_t)row * (n_total >> 5) + head * 4 + group] = (u8_t)scale_byte;
      }
    }
  }
#else
  constexpr int HALF_COLS = COLS / 2;
  for (int idx = tid; idx < M_ROWS * HALF_COLS; idx += BLOCK_THREADS) {
    const int row = idx / HALF_COLS;
    const int col2 = 2 * (idx % HALF_COLS);
    float t0 = 0.f, t1 = 0.f;
#pragma unroll
    for (int w = 0; w < K_WARPS; ++w) {
      t0 = f_add(t0, red[w][row][col2]);
      t1 = f_add(t1, red[w][row][col2 + 1]);
    }
#if A_RMS_NORM
    float ssum = 0.f;
#pragma unroll
    for (int w = 0; w < K_WARPS; ++w) {
      ssum = f_add(ssum, row_sq[w][row]);
    }
    float inv_rms;
    // 1/K as FP32 (INV_K_BITS: the host's float32(1.0 / K), as the CuTe kernel's `Float32(1.0 / self.k_extent)`)
    const float arg = mad_c(ssum, __uint_as_float(INV_K_BITS), rms_eps);
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(inv_rms) : "f"(arg));
    t0 = f_mul(t0, inv_rms);
    t1 = f_mul(t1, inv_rms);
#endif
    const int out_col = n0 + col2;
#if ROPE_HEAD > 0
    const int in_head = out_col % ROPE_HEAD;
    if (in_head >= ROPE_HEAD - 64) {
#if ROPE_EARLY
      const float cs = rope_cs;
      const float sn = rope_sn;
#else
      const int pair = (in_head - (ROPE_HEAD - 64)) >> 1;
      const int pos = gPos[row];
      const float cs = gCosSin[(i64_t)pos * 64 + pair];
      const float sn = gCosSin[(i64_t)pos * 64 + 32 + pair];
#endif
#if FMA_CONTRACT
      const float r0 = f_fma(t0, cs, -f_mul(t1, sn));
      const float r1 = f_fma(t1, cs, f_mul(t0, sn));
#else
      const float r0 = f_add(f_mul(t0, cs), -f_mul(t1, sn));
      const float r1 = f_add(f_mul(t1, cs), f_mul(t0, sn));
#endif
      t0 = r0;
      t1 = r1;
    }
#endif
    if (split_n == 0) {
      st_bf16x2(gC + (i64_t)row * n_total + out_col, t0, t1);
    } else if (out_col < split_n) {
      st_bf16x2(gC + (i64_t)row * split_n + out_col, t0, t1);
    } else {
      st_bf16x2(gC2 + (i64_t)row * (n_total - split_n) + (out_col - split_n), t0, t1);
    }
  }
#endif
}
"""

_KERNEL_SRC = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, 1)
lowm_decode_sm107_kernel(
    const bf16_t* __restrict__ gA,
    const u8_t*   __restrict__ gB,
    const u8_t*   __restrict__ gS,
    const bf16_t* __restrict__ gGamma,
    const int*    __restrict__ gPos,
    const float*  __restrict__ gCosSin,
    bf16_t*       __restrict__ gC,
    bf16_t*       __restrict__ gC2,
    int n_total,
    int split_n,
    int a_row_stride,
    float rms_eps) {
  lowm_v4_cta(blockIdx.x, gA, gB, gS, gGamma, gPos, gCosSin, gC, gC2, n_total, split_n, a_row_stride, rms_eps);
  pdl_release_after_stores();
}
"""

# part -> (n_tiles, n_warps, k_warps, pre_dequant); pre_dequant where the BF16 weights fit the registers.
_GEOMETRY = {
    "DRAFT_QB": (4, 2, 4, True),
    "MP": (4, 2, 2, False),
    "IDX_QB": (4, 2, 4, True),
    "QB": (4, 2, 10, True),
    "QKVA": (2, 1, 20, True),
    "O_A": (2, 1, 32, False),
}
_PACK_HEAD = 128  # channels of a packed index head: 64 data bytes and 4 UE8M0 scales per row


def gemm_defines(
    m_rows: int,
    k_extent: int,
    n_tiles: int,
    n_warps: int,
    k_warps: int,
    *,
    swizzled: bool = False,
    rms: bool = False,
    rope_head: int = 0,
    pre_dequant: bool = False,
    use_pdl: bool = True,
    release_after_wait: bool = False,
    release_at_exit: bool = False,
    index_pack: bool = False,
    rope_early: bool = False,
) -> dict:
    """The NVRTC defines of a ``GEMM_SRC`` build, FMA-contracted as the CuTe kernel's build. ``rope_early``: the RoPE
    positions and table are final before the producer grid starts, so their loads precede the dependency wait."""
    return {
        "M_ROWS": m_rows,
        "K_EXTENT": k_extent,
        "N_TILES": n_tiles,
        "N_WARPS": n_warps,
        "K_WARPS": k_warps,
        "SCALE_SWIZZLED": int(swizzled),
        "A_RMS_NORM": int(rms),
        "ROPE_HEAD": rope_head,
        "PRE_DEQUANT": int(pre_dequant),
        "FMA_CONTRACT": 1,
        "USE_PDL": int(use_pdl),
        "PDL_RELEASE": 1 if release_after_wait else 2 if release_at_exit else 0,
        "INDEX_PACK": int(index_pack),
        "ROPE_EARLY": int(rope_early),
        "INV_K_BITS": "0x%08xu" % struct.unpack("<I", struct.pack("<f", 1.0 / k_extent))[0],
    }


class NvrtcKernel:
    """The kernel ``name`` of the CUDA source ``src`` built by NVRTC for SM107 with ``defines``, on one device;
    ``carveout``: its preferred shared-memory carveout in percent (None: the driver's choice); ``fmad``: NVRTC may
    contract multiply-adds."""

    def __init__(
        self,
        device_index: int,
        src: str,
        name: str,
        defines: dict,
        carveout: Optional[int] = None,
        fmad: bool = False,
    ) -> None:
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        self._cu = cu
        self.name = name
        opts = [b"--gpu-architecture=sm_107a", b"--std=c++17"]
        opts += [] if fmad else [b"--fmad=false"]
        opts += [f"-D{k}={v}".encode() for k, v in defines.items()]
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), f"{name}.cu".encode(), 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram failed: {err}")
        try:
            (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                _, lsz = nvrtc.nvrtcGetProgramLogSize(prog)
                log = bytearray(lsz)
                nvrtc.nvrtcGetProgramLog(prog, log)
                raise RuntimeError(f"NVRTC compile failed: {log.decode(errors='replace')}")
            _, sz = nvrtc.nvrtcGetCUBINSize(prog)
            buf = bytearray(sz)
            nvrtc.nvrtcGetCUBIN(prog, buf)
            self.cubin = bytes(buf)
        finally:
            nvrtc.nvrtcDestroyProgram(prog)
        with torch.cuda.device(device_index):
            err, self.mod = cu.cuModuleLoadData(self.cubin)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuModuleLoadData failed: {err}")
            err, self.fn = cu.cuModuleGetFunction(self.mod, name.encode())
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuModuleGetFunction failed: {err}")
            _, self.regs = cu.cuFuncGetAttribute(
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fn
            )
            _, self.lmem = cu.cuFuncGetAttribute(
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.fn
            )
            if carveout is not None:
                (err,) = cu.cuFuncSetAttribute(
                    self.fn,
                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    int(carveout),
                )
                if err != cu.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cuFuncSetAttribute(carveout {carveout}) failed: {err}")

    def launch(
        self, grid: int, block: int, args: list, device: torch.device, use_pdl: bool
    ) -> None:
        """``grid`` CTAs of ``block`` threads on the current stream of ``device`` (``args``: ctypes values)."""
        cu = self._cu
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(torch.cuda.current_stream(device).cuda_stream)
        if use_pdl:
            attr = cu.CUlaunchAttribute()
            attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            attr.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [attr]
            cfg.numAttrs = 1
        else:
            cfg.numAttrs = 0
        (err,) = cu.cuLaunchKernelEx(cfg, self.fn, ctypes.addressof(ptrs), 0)
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"{self.name} launch failed: {err}")


_KERNELS: dict = {}
_LOCK = threading.Lock()


@functools.lru_cache(maxsize=None)
def _sm107(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (10, 7)


def _build(key: tuple) -> NvrtcKernel:
    (
        device_index,
        m,
        k,
        n_tiles,
        n_warps,
        k_warps,
        swizzled,
        rms,
        rope_head,
        pre_dequant,
        use_pdl,
        release_at_exit,
        index_pack,
        release_after_wait,
        rope_early,
    ) = key
    defines = gemm_defines(
        m,
        k,
        n_tiles,
        n_warps,
        k_warps,
        swizzled=swizzled,
        rms=rms,
        rope_head=rope_head,
        pre_dequant=pre_dequant,
        use_pdl=use_pdl,
        release_after_wait=release_after_wait,
        release_at_exit=release_at_exit,
        index_pack=index_pack,
        rope_early=rope_early,
    )
    return NvrtcKernel(
        device_index,
        GEMM_SRC + _KERNEL_SRC,
        "lowm_decode_sm107_kernel",
        defines,
        carveout=DECODE_CHAIN_SMEM_CARVEOUT,
    )


def _get_kernel(key: tuple) -> NvrtcKernel:
    """The kernel of ``key``, built at its first eager call (the warm-up, on every rank); a failed build raises, and
    so does a CUDA-graph capture before that call."""
    kern = _KERNELS.get(key)
    if kern is not None:
        return kern
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"lowm_decode_sm107: no kernel {key} in a CUDA-graph capture; an eager call builds it"
        )
    with _LOCK:
        kern = _KERNELS.get(key)
        if kern is None:
            kern = _KERNELS[key] = _build(key)
    return kern


def lowm_decode_sm107_part(
    m: int,
    n: int,
    k: int,
    split_n: int,
    rope: Optional[tuple],
    rms: bool,
    sm107_ll: bool = False,
) -> Optional[str]:
    """The part a call of this signature takes, or None (shape and flags only); ``sm107_ll`` marks a one-request decode
    call, and ``IDX_QB`` also takes the folded norm, releasing its dependents after its own wait."""
    if sm107_ll and m in ONE_REQUEST_DECODE_ROWS:
        if (n, k) == (4096, 1280) and not split_n:
            if rope is None and not rms:
                return "QB"
            if rope is not None and rope[2] == _PACK_HEAD:
                return "IDX_QB"
        if (n, k) == (1792, 5120) and split_n == 1280 and rope is None and not rms:
            return "QKVA"
    if m not in ROWS or split_n:
        return None
    if (n, k) == (4096, 1280) and rms and rope is not None and rope[2] == 512:
        return "DRAFT_QB"
    if (n, k) == (5120, 1920) and rope is None and not rms:
        return "MP"
    if sm107_ll and (n, k) == (1024, 4096) and rope is None and not rms:
        return "O_A"
    return None


def _operands_fit(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    scale_swizzled: bool,
    n_tiles: int,
    k_warps: int,
) -> bool:
    """Whether the kernel takes these activations, weights and scales (shapes, dtypes, layouts)."""
    m, k = x.shape
    n = weight.shape[0]
    if (
        k % (64 * k_warps)
        or n % (8 * n_tiles)
        or weight.shape[1] != k
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or x.stride(0) % 16
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or scale.dtype != torch.uint8
        or not scale.is_contiguous()
    ):
        return False
    if scale_swizzled:
        return scale.numel() >= swizzled_scale_bytes(n, k)
    return tuple(scale.shape) == (n, k // 32)


def swizzled_scale_bytes(n: int, k: int) -> int:
    """Bytes of the 128 x 4-tiled (CUTLASS-swizzled) UE8M0 scales of an ``[n, k]`` MXFP8 weight; the SM107
    low-M kernels' last swizzled-scale read ends there."""
    return -(-n // 128) * 128 * (-(-(k // 32) // 4) * 4)


def _check_aligned(part: str, *operands: Tuple[str, torch.Tensor, int]) -> None:
    """Raise unless every ``(name, tensor, bytes)`` operand starts on its byte boundary."""
    # Allocations and row views of them are aligned, so a misaligned operand is a caller error, not a kernel choice.
    for name, t, align in operands:
        if t.data_ptr() % align:
            raise ValueError(f"lowm_decode_sm107 {part}: {name} is not {align}-byte aligned")


def _gamma_fits(gamma: torch.Tensor, k: int, device: torch.device) -> bool:
    """Whether the kernel takes ``gamma`` as the folded norm's weight."""
    return (
        gamma.dtype == torch.bfloat16
        and gamma.is_contiguous()
        and gamma.numel() == k
        and gamma.device == device
    )


def _rope_positions(
    rope: Tuple[torch.Tensor, torch.Tensor, int], m: int, n: int, n_tiles: int
) -> Optional[torch.Tensor]:
    """The int32 positions of a RoPE ``(positions, cos_sin, head)`` the kernel takes, or None."""
    pos, cos_sin, rope_head = rope
    pos = pos.reshape(-1)
    if (
        pos.numel() < m
        or cos_sin.dtype != torch.float32
        or not cos_sin.is_contiguous()
        or cos_sin.dim() != 3
        or tuple(cos_sin.shape[1:]) != (2, ROPE_DIM // 2)
        or rope_head % (8 * n_tiles)
        or n % rope_head
    ):
        return None
    if pos.dtype != torch.int32 or not pos.is_contiguous():
        pos = pos.to(torch.int32).contiguous()
    return pos


def _rope_early(
    part: str, rope_ready: bool, rope: Optional[tuple], pos: Optional[torch.Tensor]
) -> bool:
    """Whether an ``IDX_QB`` launch loads its RoPE operands before its dependency wait: the caller's ``rope_ready``,
    and the kernel reads the caller's own positions (no conversion launched in front of it)."""
    return bool(
        part == "IDX_QB"
        and rope_ready
        and rope is not None
        and pos.data_ptr() == rope[0].data_ptr()
    )


def _launch(
    kern: NvrtcKernel,
    geometry: tuple,
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    gamma: Optional[torch.Tensor],
    pos: Optional[torch.Tensor],
    cos_sin: Optional[torch.Tensor],
    out: torch.Tensor,
    out2: torch.Tensor,
    split_n: int,
    eps: Optional[float],
    use_pdl: bool,
) -> None:
    n_tiles, n_warps, k_warps, _ = geometry
    n = weight.shape[0]
    kern.launch(
        n // (8 * n_tiles),
        32 * k_warps * n_warps,
        [
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(weight.data_ptr()),
            ctypes.c_uint64(scale.data_ptr()),
            ctypes.c_uint64(0 if gamma is None else gamma.data_ptr()),
            ctypes.c_uint64(0 if pos is None else pos.data_ptr()),
            ctypes.c_uint64(0 if cos_sin is None else cos_sin.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_uint64(out2.data_ptr()),
            ctypes.c_int32(n),
            ctypes.c_int32(split_n),
            ctypes.c_int32(int(x.stride(0))),
            ctypes.c_float(0.0 if eps is None else float(eps)),
        ],
        x.device,
        use_pdl,
    )


def lowm_decode_sm107_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    split_n: int,
    rope: Optional[Tuple[torch.Tensor, torch.Tensor, int]],
    scale_swizzled: bool,
    rms_norm: Optional[Tuple[torch.Tensor, float]],
    use_pdl: bool,
    sm107_ll: bool = False,
    release_at_exit: bool = False,
    rope_ready: bool = False,
) -> Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
    """``mxfp8_lowm_linear``'s result on a part's SM107 kernel, or None (the caller's kernel runs); a misaligned operand
    raises. ``rope_ready`` (timing only): RoPE positions and table final before the producer started (read early)."""
    if x.dim() != 2 or weight.dim() != 2 or not x.is_cuda:
        return None
    m, k = x.shape
    n = weight.shape[0]
    part = lowm_decode_sm107_part(m, n, k, split_n, rope, rms_norm is not None, sm107_ll)
    if part is None or not _sm107(
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    ):
        return None
    geometry = _GEOMETRY[part]
    n_tiles, n_warps, k_warps, pre_dequant = geometry
    if not _operands_fit(x, weight, scale, scale_swizzled, n_tiles, k_warps):
        return None
    dev = x.device
    gamma = eps = None
    if rms_norm is not None:
        gamma, eps = rms_norm
        if not _gamma_fits(gamma, k, dev):
            return None
    pos = cos_sin = None
    rope_head = 0
    if rope is not None:
        pos = _rope_positions(rope, m, n, n_tiles)
        if pos is None:
            return None
        cos_sin, rope_head = rope[1], rope[2]
    _check_aligned(
        part,
        ("x", x, 32),
        ("weight", weight, 16),
        *(() if gamma is None else (("gamma", gamma, 32),)),
    )
    key = (
        dev.index,
        m,
        k,
        n_tiles,
        n_warps,
        k_warps,
        bool(scale_swizzled),
        rms_norm is not None,
        int(rope_head),
        bool(pre_dequant),
        bool(use_pdl),
        bool(release_at_exit),
        False,
        part == "IDX_QB" and rms_norm is not None and not release_at_exit,
        _rope_early(part, rope_ready, rope, pos),
    )
    rope_early = key[-1]
    kern = _get_kernel(key)
    if split_n:
        out = torch.empty((m, split_n), dtype=torch.bfloat16, device=dev)
        out2 = torch.empty((m, n - split_n), dtype=torch.bfloat16, device=dev)
    else:
        out = out2 = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    _launch(kern, geometry, x, weight, scale, gamma, pos, cos_sin, out, out2, split_n, eps, use_pdl)
    logger.info_once(
        f"lowm_decode_sm107: {part} on the SM107 kernel (M={m}, N={n}, K={k}, {n_tiles} tiles, {n_warps} N warps x "
        f"{k_warps} K warps, {'swizzled' if scale_swizzled else 'linear'} scales, pre-wait dequant={pre_dequant}, "
        f"rope={rope_head}, RoPE operands before the wait={rope_early}, regs={kern.regs}, lmem={kern.lmem})",
        key=f"lowm_decode_sm107_{part}_{m}_{int(scale_swizzled)}_{int(bool(use_pdl))}_{int(release_at_exit)}"
        f"_{int(rope_early)}",
    )
    return (out, out2) if split_n else out


def lowm_decode_sm107_index_query(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_swizzled: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    *,
    use_pdl: bool,
    rms_norm: Optional[Tuple[torch.Tensor, float]] = None,
    rope_ready: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Packed index queries ``(int8 [M, H, 64], uint8 [M, H, 4])`` of a one-request decode step (``rms_norm``
    folded as ``IDX_QB`` folds it), or None where the caller's kernel runs; a misaligned operand raises."""
    if x.dim() != 2 or weight.dim() != 2 or not x.is_cuda:
        return None
    m, k = x.shape
    n = weight.shape[0]
    if (
        m not in ONE_REQUEST_DECODE_ROWS
        or (n, k) != (4096, 1280)
        or not _sm107(x.device.index if x.device.index is not None else torch.cuda.current_device())
    ):
        return None
    geometry = _GEOMETRY["IDX_QB"]
    n_tiles, n_warps, k_warps, pre_dequant = geometry
    if not _operands_fit(x, weight, scale_swizzled, True, n_tiles, k_warps):
        return None
    pos = _rope_positions((positions, cos_sin, _PACK_HEAD), m, n, n_tiles)
    if pos is None:
        return None
    _check_aligned("IDX_QB", ("x", x, 32), ("weight", weight, 16))
    dev = x.device
    gamma = eps = None
    if rms_norm is not None:
        gamma, eps = rms_norm
        if not _gamma_fits(gamma, k, dev):
            return None
        _check_aligned("IDX_QB", ("gamma", gamma, 32))
    key = (
        dev.index,
        m,
        k,
        n_tiles,
        n_warps,
        k_warps,
        True,
        rms_norm is not None,
        _PACK_HEAD,
        bool(pre_dequant),
        bool(use_pdl),
        False,
        True,
        rms_norm is not None,
        _rope_early("IDX_QB", rope_ready, (positions, cos_sin, _PACK_HEAD), pos),
    )
    rope_early = key[-1]
    kern = _get_kernel(key)
    heads = n // _PACK_HEAD
    data = torch.empty((m, heads, _PACK_HEAD // 2), dtype=torch.uint8, device=dev)
    scales = torch.empty((m, heads, _PACK_HEAD // 32), dtype=torch.uint8, device=dev)
    _launch(
        kern,
        geometry,
        x,
        weight,
        scale_swizzled,
        gamma,
        pos,
        cos_sin,
        data,
        scales,
        0,
        eps,
        use_pdl,
    )
    logger.info_once(
        f"lowm_decode_sm107: packed index queries on the SM107 kernel (M={m}, N={n}, K={k}, {n_tiles} tiles, "
        f"{n_warps} N warps x {k_warps} K warps, RoPE operands before the wait={rope_early}, regs={kern.regs}, "
        f"lmem={kern.lmem})",
        key=f"lowm_decode_sm107_index_query_{m}_{int(bool(use_pdl))}_{int(rope_early)}",
    )
    return data.view(torch.int8), scales


__all__ = [
    "DECODE_CHAIN_SMEM_CARVEOUT",
    "GEMM_SRC",
    "NvrtcKernel",
    "ONE_REQUEST_DECODE_ROWS",
    "ROWS",
    "gemm_defines",
    "lowm_decode_sm107_index_query",
    "lowm_decode_sm107_linear",
    "lowm_decode_sm107_part",
]
