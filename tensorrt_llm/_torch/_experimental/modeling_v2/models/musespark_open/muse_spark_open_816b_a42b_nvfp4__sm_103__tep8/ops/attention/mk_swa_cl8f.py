# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""The exact TEP8 CL8 sliding-window block and its swa_cl8f / f2 restructures for
``swa_block.py``'s TEP8 CL8 steps, under MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT=1.

Knobs, CUDA sources and the build / selection logic are a port of VR's sm_107 swa_cl8f family
(ops/attention/swa_block.py), unchanged except that the served-path
globals (build cache, SMEM sizes, the two-CTA gate) are swa_block's, and the one-wave build (swa_cl8q), the
f2 shadow and the one-request dispatch are not carried. ``tep8_function`` is the port's ``_cl8x_tep8_function``.
"""

from __future__ import annotations

import torch

from ...sm107_defaults import env as _sm107_env
from . import swa_block as _sb

#: MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT=1: the TEP8 CL8 steps (one-CTA and, under MUSESPARK_OPEN_TEP8_SWA_CL8_2CTA, the
#: two-CTA build) launch VR's exact CL8 build (``_CL8X_SRC`` = the VR swa_cl8 source, ``-DCL8_EXACT``): the
#: replaced split / ONE2 path's arithmetic at every rounding point (fp32 scaled scores, ex2.approx.ftz.f32, fp32 row
#: sums, BF16 P and V into the P.V MMA, fp32 partials and merge, div.full.f32); only the order of the sums differs.
#: NOT bit-identical to the served f16 CL8 (P in f16 there): a numerics change, gated on accuracy. K/V cache bytes are
#: the same. Needs MUSESPARK_OPEN_TEP8_SWA_CL8=1. The base of every knob below.
_TEP8_CL8_EXACT = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT", "0") == "1"
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST=1 (needs EXACT): the one-CTA TEP8 CL8 steps launch ``swa_cl8f``
#: the exact build restructured (pre-wait K/V staging, one token's q prep per CTA multicast over the
#: cluster, split combine + one bulk copy per destination, native F16 QK operands in the e4m3 emulation layout, the
#: window mask as QK init, E4M3 Q multicast). BITWISE to the exact swa_cl8 (out and the appended cache bytes).
_CL8_TEP8_FAST = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST", "0") == "1"
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_KF16=0: swa_cl8f keeps K as FP8 in SMEM and runs QK on the source's own
#: mma.m16n8k32.e4m3 (KF16 0, QE4 0: the f2 layout) instead of the native-F16 layout (the default).
#: This knob is for a device whose e4m3 MMA does not match that layout.
_CL8_TEP8_FAST_KF16 = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_KF16", "1") != "0"
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_ROW_SPLIT_MAX_REQUESTS=N (0 off; 2..CL8_TEP8_ROW_SPLIT_LIMIT): up to N
#: requests swa_cl8f runs RS 2 (two clusters per (request, KV head), four tokens each; the same bits). A step whose RS 2
#: grid does not fit one wave (GB300: 15 co-resident one-CTA clusters, so 3 requests) keeps RS 1.
_CL8_TEP8_ROW_SPLIT_MAX_REQUESTS = int(
    _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_ROW_SPLIT_MAX_REQUESTS", "0") or 0
)
CL8_TEP8_ROW_SPLIT_LIMIT = 5
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_EARLY_DEPENDENTS=1: swa_cl8f / f2 release their PDL dependents at
#: entry (-DEARLYDEP=1); the successor's griddepcontrol.wait still waits for the whole grid. Same bits.
_CL8_TEP8_EARLY_DEPENDENTS = (
    _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_EARLY_DEPENDENTS", "0") == "1"
)
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_ONE_REQUEST=1: TEP8 one-request steps (``swa_block_attention``)
#: launch swa_cl8f at RS CL8_TEP8_ONE_REQUEST_RS instead of the split / combine kernels: ORDER-ONLY vs those (K/V
#: bytes equal; the output within the order-only class).
_CL8_TEP8_FAST_ONE_REQUEST = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_ONE_REQUEST", "0") == "1"
CL8_TEP8_ONE_REQUEST_RS = 2
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_MAX_REQUESTS=N (0 = no limit): swa_cl8f / f2 only up to N requests;
#: larger CL8 steps keep the exact swa_cl8 builds.
_CL8_TEP8_FAST_MAX_REQUESTS = int(
    _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_MAX_REQUESTS", "0") or 0
)
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_POSTSTAGE=1: swa_cl8f keeps the window's cached K/V in registers
#: across griddepcontrol.wait and stages them to SMEM after it (-DPOSTSTAGE=1). Same bits.
_CL8_TEP8_FAST_POSTSTAGE = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_POSTSTAGE", "0") == "1"
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_TWO_CTA=1: the steps that take the two-CTA exact build launch f2
#: (swa_cl8f for two CTAs per SM: RS 1, FP8 K in SMEM, POSTSTAGE 0, partial staging on the K region, 100 KB). Same bits
#: as the two-CTA exact swa_cl8.
_CL8_TEP8_FAST_TWO_CTA = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_TWO_CTA", "0") == "1"
#: The PTX the replaced Triton kernels emit for ``tl.math.exp2`` and the fp32 ``/`` (VR's reading; the exact build issues
#: them at the same points).
CL8_EXACT_EX2 = "ex2.approx.ftz.f32"
CL8_EXACT_DIV = "div.full.f32"
if _CL8_TEP8_FAST and not _TEP8_CL8_EXACT:
    raise ValueError(
        "swa_block: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST needs MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT=1"
    )
if _TEP8_CL8_EXACT and _sb._TEP8_SWA_CL8 != "1":
    raise ValueError(
        "swa_block: MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT needs MUSESPARK_OPEN_TEP8_SWA_CL8=1"
    )
if (
    _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS
    and not 2 <= _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS <= CL8_TEP8_ROW_SPLIT_LIMIT
):
    raise ValueError(
        "swa_block: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_ROW_SPLIT_MAX_REQUESTS is 0 or 2..5"
    )
if (
    _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS
    or _CL8_TEP8_FAST_ONE_REQUEST
    or _CL8_TEP8_FAST_TWO_CTA
    or _CL8_TEP8_FAST_POSTSTAGE
    or _CL8_TEP8_EARLY_DEPENDENTS
    or _CL8_TEP8_FAST_MAX_REQUESTS
) and not _CL8_TEP8_FAST:
    raise ValueError(
        "swa_block: the MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_* knobs need MUSESPARK_OPEN_TEP8_SWA_CL8_FAST=1"
    )

_CL8X_SRC = r"""

typedef unsigned short u16; typedef unsigned int u32; typedef unsigned char u8;
typedef unsigned long long u64;

#define D 64
#define PG 32
#ifndef HKV
#define HKV 4  // KV heads per rank (tep4); -DHKV=2 builds tep8
#endif
#define GQ 8
#define R 64
#define S 8
#define PAGES 9
#define KEYS (PAGES * PG)
#define RM (R / S)
#define NPART S
#define WINDOW 2048
#define ROWF 68
#define NT 320
#define NTM 256  // the attention warps 0-7; warps 8-9 prep the step's new keys and values
#define SK_OFF 0                         // K: FP8 [288][64 B]
#define SV_OFF (KEYS * D)                // V: f16 [288][128 B]
#define SQ_OFF (SV_OFF + KEYS * D * 2)   // Q: FP8 [64][64 B]
#define RECV_OFF (SQ_OFF + R * D)
#define SIDS_OFF (RECV_OFF + NPART * RM * ROWF * 4)
#define WID_OFF (SIDS_OFF + 128)
#define CS_OFF (WID_OFF + 128)
#define SCR_OFF (CS_OFF + 8 * 64 * 4)          // key-half combine scratch [4][36][32] floats
#define BAR_OFF (SCR_OFF + 4 * 36 * 32 * 4)
#define RECV_BYTES (S * RM * 66 * 4)            // 8 senders x 8 rows x (64 O + m + l)
#define NEG_INF __int_as_float(0xff800000)
#ifdef CL8_POS64
typedef long long pos_t;  // int64 position ids (a compile-time variant: a runtime select costs ~2 us here)
#else
typedef int pos_t;
#endif
#ifndef CL8_ABL
#define CL8_ABL 0
#endif
// The QKV projection's output (q, k, v and the gate view) is written by the PDL predecessor while
// this grid already runs. Declared `const __restrict__`, it is data the compiler may treat as
// invariant for the whole kernel: a build with that qualifier loaded the gate through the
// read-only path (LDG.E.CONSTANT) ABOVE griddepcontrol.wait (ACQBULK) and so read the previous
// layer's gate in the engine (GSM8K 2/400). These two pointers therefore carry no __restrict__
// (plain LDG after ACQBULK, checked in the SASS).
#define LDP(p) (*(p))  // a load before the dependency wait
#ifdef CL8_INSTR
#define TSTAMP(k) do { __syncthreads(); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#define TSTAMPM(k) do { asm volatile("bar.sync 1, 256;" ::: "memory"); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#else
#define TSTAMP(k) do {} while (0)
#define TSTAMPM(k) do {} while (0)
#endif

__device__ __forceinline__ u32 sm32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u32 swz(int row, int chunk) { return (u32)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
// 64-byte rows (FP8 tiles): 16-byte chunk XOR (row / 2) % 4, conflict-free for ldmatrix's 8 rows
__device__ __forceinline__ u32 swz8(int row, int chunk) { return (u32)(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4)); }
__device__ __forceinline__ u32 ex2h2(u32 x) { u32 r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ void mma16832(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float f_add(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul_ftz(float a, float b) { float r; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_fma_ftz(float a, float b, float c) { float r; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float f_rsqrt(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float f_ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
__device__ __forceinline__ float bf16r(float x) { return bf2f(f2bf(x)); }
// two fp32 -> two E4M3 bytes, a in the low byte (RN, satfinite)
__device__ __forceinline__ u32 e4m3x2(float a, float b) { u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a)); return (u32)r; }
// two E4M3 bytes (low byte first) -> f16x2 (low half first); exact
__device__ __forceinline__ u32 e4m3x2_f16x2(u32 v) { u32 r; u16 h = (u16)v; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h)); return r; }
// two fp32 -> f16x2 (lo in the low half)
__device__ __forceinline__ u32 f16x2(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ void ldsm4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#ifdef CL8_EXACT
// CL8_EXACT: the replaced (ONE2 / split) Triton path's operations at each rounding point.
// TRITON_EX2 / TRITON_DIV: the PTX Triton emits for tl.math.exp2 / the fp32 ``/`` of those kernels.
__device__ __forceinline__ float t_ex2(float x) { float r; asm(TRITON_EX2 " %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float t_div(float a, float b) { float r; asm(TRITON_DIV " %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_sub(float a, float b) { float r; asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
// two fp32 -> bf16x2 (lo in the low half), RN: tl.Tensor.to(tl.bfloat16)
__device__ __forceinline__ u32 bf16x2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// two E4M3 bytes (low byte first) -> bf16x2 (low half first); exact (E4M3 -> f16 -> f32 -> bf16, each exact)
__device__ __forceinline__ u32 e4m3x2_bf16x2(u32 v) {
  const u32 h = e4m3x2_f16x2(v);
  float lo, hi;
  asm("{ .reg .f16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }" : "=f"(lo), "=f"(hi) : "r"(h));
  return bf16x2(lo, hi);
}
__device__ __forceinline__ void mma16816bf(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
__device__ __forceinline__ void st_async2(u32 addr, float a, float b, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(addr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void st_cluster2(u32 addr, float a, float b) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(addr), "f"(a), "f"(b) : "memory");
}

// preattn_prep's norm (+ scale) and RoPE of one thread's 16 dims (quarter `qt` = lanes 2qt, 2qt+1 of a 64-wide
// head). The head's four quarters are lanes 4k .. 4k+3 of the warp (lane ^ 1, lane ^ 2). y: BF16 values as fp32.
__device__ __forceinline__ void prep16(const float* x, float* y, float eps, float scale, const float* cs_row, int qt,
                                       int rope) {
  float sl[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float s = f_add(f_mul(x[8 * j], x[8 * j]), f_mul(x[8 * j + 1], x[8 * j + 1]));
#pragma unroll
    for (int e = 2; e < 8; ++e) s = f_add(s, f_mul(x[8 * j + e], x[8 * j + e]));
    sl[j] = s;
  }
  float u = f_add(sl[0], sl[1]);                                 // lane bit 0
  float v = f_add(u, __shfl_xor_sync(0xffffffffu, u, 1));        // lane bit 1
  float total = f_add(v, __shfl_xor_sync(0xffffffffu, v, 2));    // lane bit 2
  float inv = f_rsqrt(f_add(f_mul(total, 0.015625f), eps));
#pragma unroll
  for (int i = 0; i < 16; ++i) y[i] = bf16r(f_mul(bf16r(f_mul(x[i], inv)), scale));
  if (rope) {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const float c = cs_row[qt * 8 + p], s = cs_row[32 + qt * 8 + p];
      const float e = y[2 * p], od = y[2 * p + 1];
      y[2 * p] = bf16r(f_fma_ftz(e, c, f_mul_ftz(-od, s)));
      y[2 * p + 1] = bf16r(f_fma_ftz(od, c, f_mul_ftz(e, s)));
    }
  }
}

__device__ __forceinline__ void load16_bf16(const u16* p, float* x) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint4 v = *reinterpret_cast<const uint4*>(p + 8 * i);
    x[8 * i + 0] = bf2f(v.x); x[8 * i + 1] = bf2f(v.x >> 16);
    x[8 * i + 2] = bf2f(v.y); x[8 * i + 3] = bf2f(v.y >> 16);
    x[8 * i + 4] = bf2f(v.z); x[8 * i + 5] = bf2f(v.z >> 16);
    x[8 * i + 6] = bf2f(v.w); x[8 * i + 7] = bf2f(v.w >> 16);
  }
}

#ifdef CL8_EXACT
#define CL8_MX_OFF (BAR_OFF + 128)  // the two key halves' row maxima: 4 x 2 x 2 x 32 floats
#endif
extern "C" __global__ void __launch_bounds__(NT, 1)
swa_cl8(const u16* qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
        long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
        const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
        float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
        const u16* gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
        int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(128) u8 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, h = blockIdx.y, req = blockIdx.z;
  TSTAMP(0);
#ifdef CL8_INSTR
  if (tid == 0) { u32 sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + 9] = sm_; }
#endif

  // ---------------- before the dependency wait: graph inputs and older cache bytes only
  const int L = LDP(seq_lens + req);
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int first_page = (lo >> 5) + rank * PAGES;
  const int key0 = first_page * PG;
  const float scale = LDP(kv_scale);
  const float sb = bf16r(scale);
#ifdef CL8_EXACT
  const float dequant = t_div(1.0f, scale);  // the replaced path's 1.0 / scale
#else
  const float dequant = __fdiv_rn(1.0f, scale);
#endif
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  float* cs = reinterpret_cast<float*>(smem + CS_OFF);
  const int* btr = bt + (long long)req * bt_req_stride;
  if (tid == 0) {
    const u32 bar = sm32(smem + BAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(RECV_BYTES) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // arrive now, wait right before the first push (by then every peer's mbarrier is armed): off the critical path
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // warps 0-7: the window's cached K/V into registers, each thread loading its own pages' ids (no SMEM hand-off):
  // keys < past only; keys >= L and missing pages are zero; keys in [past, L) are the step's own (warps 8-9)
  uint4 rb[9];
  if (tid < NTM) {
    int pids[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int pl = 2 * i + (tid >> 7), kv = pl / PAGES, p = pl % PAGES, page = first_page + p;
      pids[i] = (page * PG < past) ? LDP(btr + kv * bt_kv_stride + page) : -1;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, p = pl % PAGES;
      const int key = (first_page + p) * PG + (w >> 2);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pids[i] >= 0 && key < past)
        v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pids[i] * HKV + h) * (PG * D) + w * 16));
      rb[i] = v;
    }
  } else {
    // warps 8-9: the new rows' page ids and the step's RoPE rows
    const int u = tid - NTM;
    if (u < 16) {
      const int t = u >> 1, kv = u & 1, pos = past + t, page = pos >> 5;
      int pid = -1;
      if (t < M && page >= first_page && page < first_page + PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * t + kv] = pid;
    }
    if (rope) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = k * 64 + u, t = i >> 6, c = i & 63;
        float v = 0.f;
        if (t < M) v = LDP(cos_sin + (long long)LDP(positions + req * M + t) * 64 + c);
        cs[i] = v;
      }
    }
  }
  TSTAMP(1);
  // ---------------- the dependency wait: the QKV projection (q, k, v and the gate) from here on
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();  // wpid / RoPE rows
  TSTAMP(2);
  // gate of the token this CTA merges (token `rank`): warp = query head, two columns per lane
  float gv0 = 0.f, gv1 = 0.f;
  if (rank < M && warp < 8) {
    const u32 g2 = *reinterpret_cast<const u32*>(gate + (long long)(req * M + rank) * gate_tok_stride +
                                                 (long long)(h * GQ + warp) * gate_head_stride + 2 * lane);
    gv0 = bf2f(g2); gv1 = bf2f(g2 >> 16);
  }
  // query rows: row = token * 8 + query head, four threads per row (16 dims each). The q loads are issued first,
  // the window's K/V tiles are written while they are in flight, then the prep runs.
  if (warp < 8) {
    const int row = tid >> 2, qt = tid & 3, t = row >> 3, qh = h * GQ + (row & 7);
    float x[16], y[16];
    if (t < M) {
      load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (long long)qh * q_stride + qt * 16, x);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
      const int krow = p * PG + (w >> 2), part = w & 3;
      const int key = key0 + krow;
      if (key >= past && key < L) continue;  // the step's own keys: warps 8-9 write them
      const uint4 v = rb[i];
      if (kv == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
      } else {
        uint4 a, b;
#ifdef CL8_EXACT
        a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
        b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
#else
        a.x = e4m3x2_f16x2(v.x); a.y = e4m3x2_f16x2(v.x >> 16); a.z = e4m3x2_f16x2(v.y); a.w = e4m3x2_f16x2(v.y >> 16);
        b.x = e4m3x2_f16x2(v.z); b.y = e4m3x2_f16x2(v.z >> 16); b.z = e4m3x2_f16x2(v.w); b.w = e4m3x2_f16x2(v.w >> 16);
#endif
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
      }
    }
    if (CL8_ABL == 5) {
#pragma unroll
      for (int i = 0; i < 16; ++i) y[i] = x[i];
    } else {
      prep16(x, y, prep_eps, q_scale, cs + (t < M ? t : 0) * 64, qt, rope);
    }
    u32 q8[4];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      float a = 0.f, b = 0.f;
      if (t < M) { a = bf16r(f_mul(y[2 * p], sb)); b = bf16r(f_mul(y[2 * p + 1], sb)); }
      const u32 e = e4m3x2(a, b);
      if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
    }
    *reinterpret_cast<uint4*>(smem + SQ_OFF + swz8(row, qt)) = make_uint4(q8[0], q8[1], q8[2], q8[3]);
  }
  // the step's keys (warp 8) and values (warp 9) on this CTA's pages, four lanes per token
  // the step's rows are consecutive positions on at most two pages: this CTA holds one iff it holds the first or last
  if (warp >= 8 && (wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0)) {
    const int kvsel = warp - 8, t = lane >> 2, qt = lane & 3;
    const int pid = (t < M) ? wpid[2 * t + kvsel] : -1;
    float x[16], y[16];
    if (pid >= 0) {
      load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (kvsel ? v_col0 : k_col0) + h * D + qt * 16, x);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
    prep16(x, y, prep_eps, 1.0f, cs + t * 64, qt, rope);  // keys; the value warp discards it
    if (pid >= 0) {
      u32 e8[4], w[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const float a = bf16r(f_mul(kvsel ? x[2 * p] : y[2 * p], sb));
        const float b = bf16r(f_mul(kvsel ? x[2 * p + 1] : y[2 * p + 1], sb));
        const u32 e = e4m3x2(a, b);
        if (p & 1) e8[p >> 1] |= e << 16; else e8[p >> 1] = e;
#ifdef CL8_EXACT
        w[p] = e4m3x2_bf16x2(e);
#else
        w[p] = e4m3x2_f16x2(e);
#endif
      }
      const int pos = past + t;
      u8* dst = pool + ((long long)pid * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16;
      *reinterpret_cast<uint4*>(dst) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      const int row = pos - key0;
      if (kvsel == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(row, qt)) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      } else {
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt)) = make_uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt + 1)) = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
  }
  __syncthreads();
  TSTAMP(3);

  if (warp < 8) {  // ======== attention warps
  // ---------------- S = Q K^T: warp w = row block rb (rows 16rb.., tokens 2rb, 2rb+1) x key half kh (144 keys)
  const int rb = warp & 3, kh = warp >> 2;
  const int g = lane >> 2, c4 = lane & 3, mi = lane >> 3, rin = lane & 7;  // codespell:ignore
  u32 qa[2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
  const int t_lo = 2 * rb, t_hi = t_lo + 1;
  const int qp_lo = past + t_lo, qp_hi = past + t_hi;
  // the keys row t attends: [max(lo, qp - WINDOW + 1), qp] (empty for t >= M)
  const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
  const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
  const int jhi_u = max(jhi_lo, jhi_hi);  // the union of both rows' ranges is [jlo_lo, jhi_u]
  const int kbase = key0 + kh * 144;
  float sa[18][4];
#pragma unroll
  for (int n = 0; n < 18; ++n) sa[n][0] = sa[n][1] = sa[n][2] = sa[n][3] = 0.f;
  if (CL8_ABL != 1) {
    const u32 sk = sm32(smem + SK_OFF);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        // matrices: (tile n, dims 32kk..+15), (tile n, +16..31), (tile n+1, ..), (tile n+1, ..): FP8 bytes
        const int krow = kh * 144 + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 b0, b1, b2, b3;
        ldsm4(sk + swz8(krow, 2 * kk + (mi & 1)), b0, b1, b2, b3);
        mma16832(sa[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16832(sa[n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
  }
  TSTAMPM(4);
#ifdef CL8_EXACT
  // CL8_EXACT: the replaced (ONE2 / split) path at every rounding point. sc = s * qk_scale (fp32), keys outside the
  // row's range -inf; the partition (this CTA's 288 keys) row max m = max(-1e30, max sc); p = exp2(sc - m) in fp32
  // (Triton's exp2); l = the fp32 sum of p; P rounded to bf16 for the bf16 P.V MMA (fp32 accumulate); the partial is
  // (acc * dequant, m, l). Only the order of the sums differs.
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int j = jt + 2 * c4 + e;
      float a = f_mul(sa[n][e], qk_scale), b = f_mul(sa[n][2 + e], qk_scale);
      if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) a = NEG_INF;
      if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) b = NEG_INF;
      sa[n][e] = a; sa[n][2 + e] = b;
      m_lo = fmaxf(m_lo, a); m_hi = fmaxf(m_hi, b);
    }
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  {
    // the CTA's two key halves (warps rb and rb + 4) exchange their row maxima: one max per partition
    float* mx = reinterpret_cast<float*>(smem + CL8_MX_OFF);
    mx[((rb * 2 + kh) * 2) * 32 + lane] = m_lo;
    mx[((rb * 2 + kh) * 2 + 1) * 32 + lane] = m_hi;
    asm volatile("bar.sync 1, 256;" ::: "memory");
    m_lo = fmaxf(m_lo, mx[((rb * 2 + (kh ^ 1)) * 2) * 32 + lane]);
    m_hi = fmaxf(m_hi, mx[((rb * 2 + (kh ^ 1)) * 2 + 1) * 32 + lane]);
  }
  m_lo = fmaxf(m_lo, -1.0e30f);
  m_hi = fmaxf(m_hi, -1.0e30f);
  u32 pl[18], ph[18];
  float l_lo = 0.f, l_hi = 0.f;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const float p0 = t_ex2(f_sub(sa[n][0], m_lo)), p1 = t_ex2(f_sub(sa[n][1], m_lo));
    const float p2 = t_ex2(f_sub(sa[n][2], m_hi)), p3 = t_ex2(f_sub(sa[n][3], m_hi));
    l_lo = f_add(f_add(l_lo, p0), p1);
    l_hi = f_add(f_add(l_hi, p2), p3);
    pl[n] = bf16x2(p0, p1);
    ph[n] = bf16x2(p2, p3);
  }
  l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 1)); l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 2));
  l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 1)); l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 2));
  TSTAMPM(5);
  // ---------------- O = P V over the warp's keys: bf16 P and V, fp32 accumulate
  float oa[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816bf(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816bf(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
    }
  }
  TSTAMPM(6);
  // ---------------- the two key halves share the partition's max: their P.V and row sums add
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
    scr[34 * 32] = l_lo; scr[35 * 32] = l_hi;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (kh == 0) {
    const float L_lo = f_add(l_lo, scr[34 * 32]), L_hi = f_add(l_hi, scr[35 * 32]);
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const u32 slot = sm32(recv + (rank * RM + g) * ROWF);
    const u32 bar = sm32(smem + BAR_OFF);
    const u32 ra_lo = mapa(slot, t_lo), ra_hi = mapa(slot, t_hi);
    const u32 rb_lo = mapa(bar, t_lo), rb_hi = mapa(bar, t_hi);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float o0 = f_mul(f_add(oa[n][0], scr[(4 * n + 0) * 32]), dequant);
      const float o1 = f_mul(f_add(oa[n][1], scr[(4 * n + 1) * 32]), dequant);
      const float o2 = f_mul(f_add(oa[n][2], scr[(4 * n + 2) * 32]), dequant);
      const float o3 = f_mul(f_add(oa[n][3], scr[(4 * n + 3) * 32]), dequant);
      if (t_lo < M) st_async2(ra_lo + (8 * n + 2 * c4) * 4, o0, o1, rb_lo);
      if (t_hi < M) st_async2(ra_hi + (8 * n + 2 * c4) * 4, o2, o3, rb_hi);
    }
    if (c4 == 0) {
      if (t_lo < M) st_async2(ra_lo + 64 * 4, m_lo, L_lo, rb_lo);
      if (t_hi < M) st_async2(ra_hi + 64 * 4, m_hi, L_hi, rb_hi);
    }
  }
#else
  // mask (only tiles that straddle a row's range), softmax over the warp's 144 keys; the scale (> 0) is folded
  // into the exponent: p = 2^(s * qk_scale - m * qk_scale)
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
    const bool in_lo = jt >= jlo_lo && jt + 7 <= jhi_lo, in_hi = jt >= jlo_hi && jt + 7 <= jhi_hi;
    if (!(in_lo && in_hi)) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = jt + 2 * c4 + e;
        if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) sa[n][e] = NEG_INF;
        if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) sa[n][2 + e] = NEG_INF;
      }
    }
    m_lo = fmaxf(m_lo, fmaxf(sa[n][0], sa[n][1]));
    m_hi = fmaxf(m_hi, fmaxf(sa[n][2], sa[n][3]));
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  // ONE2's m is max(-1e30, max(s * scale)); here m is kept in raw units and scaled once
  const float ms_lo = fmaxf(m_lo * qk_scale, -1.0e30f), ms_hi = fmaxf(m_hi * qk_scale, -1.0e30f);
  // P = 2^(s * scale - m) in f16 straight from the MUFU (ex2.approx.f16x2: two per op); the row sums come from the
  // P.V MMA itself (a ones column), so they are the sums of exactly the P values that weigh V
  u32 pl[18], ph[18];
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const u32 xl = f16x2(fmaf(sa[n][0], qk_scale, -ms_lo), fmaf(sa[n][1], qk_scale, -ms_lo));
    const u32 xh = f16x2(fmaf(sa[n][2], qk_scale, -ms_hi), fmaf(sa[n][3], qk_scale, -ms_hi));
    pl[n] = (CL8_ABL == 3) ? xl : ex2h2(xl);
    ph[n] = (CL8_ABL == 3) ? xh : ex2h2(xh);
  }
  const float m_lo_out = ms_lo, m_hi_out = ms_hi;
  TSTAMPM(5);
  // ---------------- O = P V over the warp's keys, plus l = P . 1 in an extra n8 tile (column 64)
  float oa[8][4], la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
    const u32 ones = (g == 0) ? 0x3C003C00u : 0u;  // B column 0 of the extra tile: two f16 1.0
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      if (CL8_ABL == 1 || CL8_ABL == 2) continue;
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
      mma16816(la, a0, a1, a2, a3, ones, ones);
    }
  }
  // row sums live in column 64 (lanes with c4 == 0): give them to the whole quad
  const float l_lo = __shfl_sync(0xffffffffu, la[0], lane & ~3), l_hi = __shfl_sync(0xffffffffu, la[2], lane & ~3);
  TSTAMPM(6);
  // ---------------- combine the two key halves of each row block in the CTA (warp rb + 4 into warp rb)
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
    scr[32 * 32] = m_lo_out; scr[33 * 32] = m_hi_out; scr[34 * 32] = l_lo; scr[35 * 32] = l_hi;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (kh == 0) {
    const float m1_lo = scr[32 * 32], m1_hi = scr[33 * 32], l1_lo = scr[34 * 32], l1_hi = scr[35 * 32];
    const float mlo = fmaxf(m_lo_out, m1_lo), mhi = fmaxf(m_hi_out, m1_hi);
    const float a_lo = f_ex2(m_lo_out - mlo), b_lo = f_ex2(m1_lo - mlo);
    const float a_hi = f_ex2(m_hi_out - mhi), b_hi = f_ex2(m1_hi - mhi);
    const float L_lo = l_lo * a_lo + l1_lo * b_lo, L_hi = l_hi * a_hi + l1_hi * b_hi;
    // push: row lo -> CTA t_lo, row hi -> CTA t_hi (only tokens < M: no CTA waits for the others)
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const u32 slot = sm32(recv + (rank * RM + g) * ROWF);
    const u32 bar = sm32(smem + BAR_OFF);
    const u32 ra_lo = mapa(slot, t_lo), ra_hi = mapa(slot, t_hi);
    const u32 rb_lo = mapa(bar, t_lo), rb_hi = mapa(bar, t_hi);
    const float dq_lo = dequant, dq_hi = dequant;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float o0 = (oa[n][0] * a_lo + scr[(4 * n + 0) * 32] * b_lo) * dq_lo;
      const float o1 = (oa[n][1] * a_lo + scr[(4 * n + 1) * 32] * b_lo) * dq_lo;
      const float o2 = (oa[n][2] * a_hi + scr[(4 * n + 2) * 32] * b_hi) * dq_hi;
      const float o3 = (oa[n][3] * a_hi + scr[(4 * n + 3) * 32] * b_hi) * dq_hi;
      if (t_lo < M) st_async2(ra_lo + (8 * n + 2 * c4) * 4, o0, o1, rb_lo);
      if (t_hi < M) st_async2(ra_hi + (8 * n + 2 * c4) * 4, o2, o3, rb_hi);
    }
    if (c4 == 0) {
      if (t_lo < M) st_async2(ra_lo + 64 * 4, mlo, L_lo, rb_lo);
      if (t_hi < M) st_async2(ra_hi + 64 * 4, mhi, L_hi, rb_hi);
    }
  }
#endif
  }  // ======== attention warps
  TSTAMP(7);
  // ---------------- merge token `rank` once its 8 partials (one per CTA) have landed: query head = warp
  if (rank < M && warp < 8 && CL8_ABL != 6) {
    const u32 bar = sm32(smem + BAR_OFF);
    u32 done = 0;
    while (!done) {
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(done) : "r"(bar) : "memory");
    }
    const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);
    float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float2 ml = *reinterpret_cast<const float2*>(recv + (s * RM + warp) * ROWF + 64);
      ms[s] = ml.x; ls[s] = ml.y;
      mmax = fmaxf(mmax, ms[s]);
    }
    float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
#ifdef CL8_EXACT
      const float w = ls[s] > 0.f ? t_ex2(f_sub(ms[s], mmax)) : 0.f;  // the replaced merge's exp2(m - m_max)
      den = f_add(den, f_mul(w, ls[s]));
#else
      const float w = ls[s] > 0.f ? f_ex2(ms[s] - mmax) : 0.f;
      den += w * ls[s];
#endif
      const float2 o = *reinterpret_cast<const float2*>(recv + (s * RM + warp) * ROWF + 2 * lane);
#ifdef CL8_EXACT
      n0 = f_add(n0, f_mul(o.x, w)); n1 = f_add(n1, f_mul(o.y, w));
#else
      n0 += o.x * w; n1 += o.y * w;
#endif
    }
#ifdef CL8_EXACT
    const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));
#else
    const float a0 = bf16r(n0 / den), a1 = bf16r(n1 / den);
#endif
    float sq = a0 * a0 + a1 * a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
    const float r0 = bf16r(a0 * inv) * bf16r(1.f / (1.f + __expf(-gv0)));
    const float r1 = bf16r(a1 * inv) * bf16r(1.f / (1.f + __expf(-gv1)));
    *reinterpret_cast<u32*>(out + (long long)(req * M + rank) * out_stride + (h * GQ + warp) * D + 2 * lane) =
        (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
  }
  TSTAMP(8);
}
"""
_CL8F_HELPERS = r"""
// ======== swa_cl8f (cl8_tep8_fast): swa_cl8's exact arithmetic, restructured (every change BITWISE: the same ops on the
// same operands, only which CTA / warp / thread runs them):
//  - the window's cached K/V tiles are loaded before griddepcontrol.wait and staged to SMEM (V as BF16) after it, behind
//    the q load (POSTSTAGE; 0 stages them before the wait);
//  - each CTA preps one token's q rows (8 lanes per row, prep16's op tree; fp32 add commutes) and multicasts the E4M3
//    rows to the cluster (st.async + a Q mbarrier) instead of every CTA prepping all 64 rows;
//  - the step's new K rows on warps 8-9 and V rows on two idle warps, 8 lanes per token;
//  - the two key halves split the combine (4 column tiles each), stage the partials per destination CTA in SMEM and
//    send them with one cp.async.bulk per destination (complete_tx on the peer's mbarrier);
//  - the gate sigmoid is computed before the partials' wait;
//  - QK runs the compiler's emulation of mma.m16n8k32.e4m3 exactly (two F16 MMAs on the low and high
//    halves, then D = C + T), on F16 operands laid out as the emulation lays them out (K converted
//    before the wait; E4M3 -> F16 is exact for every E4M3 value), and the window mask is the QK accumulators' initial value.
// RS (cl8_tep8_row_split_max_requests): 2 = two clusters per (request, KV head), 4 tokens each (grid 8 x 2 HKV x R):
// the same 288-key partitions and per-warp work, 4 attention warps per CTA, half the partial bytes; one wave to 5
// requests. EARLYDEP (cl8_tep8_early_dependents): launch_dependents at entry instead of after the dependency wait.
#ifndef RS
#define RS 1
#endif
#ifndef EARLYDEP
#define EARLYDEP 0
#endif
#ifndef KF16
#define KF16 1  // QK operands as F16 in the e4m3 mma.sync emulation's exact register layout: the same HMMAs, run natively
#endif
#ifndef QE4
#define QE4 1   // Q stays E4M3 in SMEM / the multicast; unpacked to those F16 registers after ldmatrix
#endif
#ifndef MASKINIT
#define MASKINIT 1  // the window mask as the QK accumulators' initial value (-inf / 0), computed before the wait
#endif
#ifndef POSTSTAGE
#define POSTSTAGE 0  // cached K/V stay in registers across the wait; staged to SMEM after the q load issue (served-style)
#endif
#define TPC (8 / RS)       // tokens per cluster
#define QROWS (64 / RS)    // q rows per CTA
#define NRB (4 / RS)       // 16-row blocks per CTA
#define NAW (2 * NRB)      // attention warps: row block x key half
#define MH (8 / RS)        // heads of one token this CTA merges
#define QPW (RS == 1 ? 0 : NAW)   // first Q-prep warp (MH / 4 of them)
#define VW0 (RS == 1 ? 2 : 6)     // the two V-append warps (K: warps 8-9)
#define QBAR_OFF (BAR_OFF + 16)
#define RECV_BYTES_F (S * MH * ROWF * 4)  // 8 senders x MH rows x ROWF (64 O + m + l + pad)
#undef TSTAMP
#undef TSTAMPM
#ifdef CL8_INSTR
#define TSTAMP(k) do { __syncthreads(); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#define TSTAMPM(k) do { asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory"); if (tid == 0) { u64 t_; \
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); tbuf[(blockIdx.x + 8 * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#else
#define TSTAMP(k) do {} while (0)
#define TSTAMPM(k) do {} while (0)
#endif
__device__ __forceinline__ void prep8(const float* x, float* y, float eps, float scale, const float* cs_row, int qt,
                                      int j, int rope) {
  float s = f_add(f_mul(x[0], x[0]), f_mul(x[1], x[1]));
#pragma unroll
  for (int e = 2; e < 8; ++e) s = f_add(s, f_mul(x[e], x[e]));   // prep16's sl[j]
  float u = f_add(s, __shfl_xor_sync(0xffffffffu, s, 1));         // sl[0] + sl[1]
  float v = f_add(u, __shfl_xor_sync(0xffffffffu, u, 2));         // quarters qt ^ 1
  float total = f_add(v, __shfl_xor_sync(0xffffffffu, v, 4));     // quarters qt ^ 2
  float inv = f_rsqrt(f_add(f_mul(total, 0.015625f), eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) y[i] = bf16r(f_mul(bf16r(f_mul(x[i], inv)), scale));
  if (rope) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float c = cs_row[qt * 8 + 4 * j + p], sn = cs_row[32 + qt * 8 + 4 * j + p];
      const float e = y[2 * p], od = y[2 * p + 1];
      y[2 * p] = bf16r(f_fma_ftz(e, c, f_mul_ftz(-od, sn)));
      y[2 * p + 1] = bf16r(f_fma_ftz(od, c, f_mul_ftz(e, sn)));
    }
  }
}
__device__ __forceinline__ void st_async_u2(u32 addr, u32 a, u32 b, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" :: "r"(addr), "r"(a), "r"(b), "r"(rbar) : "memory");
}

"""
_CL8F_KERNEL = r"""
#if KF16
// K [288][64 f16 permuted] and Q [64][64 f16 permuted]: 128-B rows (swz); per 32-dim chunk kk: slots 0-15 = dims with
// (d mod 4) in {0,1}, slots 16-31 = (d mod 4) in {2,3}, each in (d / 4, d mod 2) order
#undef SV_OFF
#undef SQ_OFF
#undef RECV_OFF
#define SV_OFF (KEYS * 128)
#define SQ_OFF (SV_OFF + KEYS * 128)
#define RECV_OFF (SQ_OFF + 64 * (QE4 ? 64 : 128))
#endif
#define STG_OFF (CL8_MX_OFF + 2048)  // partial staging: [8 destination CTAs][MH rows][ROWF] floats
__device__ __forceinline__ void mbar_wait0(u32 bar) {
  u32 done = 0;
  while (!done) {
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(done) : "r"(bar) : "memory");
  }
}
extern "C" __global__ void __launch_bounds__(NT, 1)
swa_cl8f(const u16* qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
        long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
        const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
        float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
        const u16* gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
        int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(128) u8 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, h = blockIdx.y / RS, req = blockIdx.z;
  const int T0 = (blockIdx.y % RS) * TPC;                 // this cluster's tokens: T0 .. T0 + TPC - 1
  const int ntok = max(0, min(M - T0, TPC));              // of them < M
  const int mt = T0 + rank / RS, mh0 = (rank % RS) * MH;  // this CTA merges token mt, heads mh0 .. mh0 + MH - 1
  // EARLYDEP: release the successor (o_proj) at entry, so its pre-wait weight streaming overlaps our predecessor too;
  // its griddepcontrol.wait still waits for this whole grid (and its memory) to complete
  if (EARLYDEP && pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  TSTAMP(0);

  // ---------------- before the dependency wait: graph inputs and older cache bytes only
  const int L = LDP(seq_lens + req);
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int first_page = (lo >> 5) + rank * PAGES;
  const int key0 = first_page * PG;
  const float scale = LDP(kv_scale);
  const float sb = bf16r(scale);
  const float dequant = t_div(1.0f, scale);  // the replaced path's 1.0 / scale
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  float* cs = reinterpret_cast<float*>(smem + CS_OFF);
  const int* btr = bt + (long long)req * bt_req_stride;
  if (tid == 0) {
    const u32 bar = sm32(smem + BAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(RECV_BYTES_F) : "memory");
    const u32 qbar = sm32(smem + QBAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(qbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(qbar), "r"(ntok * (KF16 && !QE4 ? 1024 : 512)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // warps 0-7: the window's cached K/V (keys < past) straight to SMEM (V as BF16); keys >= L and missing pages zero;
  // keys in [past, L) are the step's own (written after the wait)
  uint4 rb[9];
  if (tid < NTM) {
    int pids[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int pl = 2 * i + (tid >> 7), kv = pl / PAGES, p = pl % PAGES, page = first_page + p;
      pids[i] = (page * PG < past) ? LDP(btr + kv * bt_kv_stride + page) : -1;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, p = pl % PAGES;
      const int key = (first_page + p) * PG + (w >> 2);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pids[i] >= 0 && key < past)
        v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pids[i] * HKV + h) * (PG * D) + w * 16));
      rb[i] = v;
    }
#if !POSTSTAGE
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
      const int krow = p * PG + (w >> 2), part = w & 3;
      const int key = key0 + krow;
      if (key >= past && key < L) continue;
      const uint4 v = rb[i];
      if (kv == 0) {
#if KF16
        const int kk = part >> 1, b = part & 1;
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz(krow, 4 * kk + b)) =
            make_uint4(e4m3x2_f16x2(v.x), e4m3x2_f16x2(v.y), e4m3x2_f16x2(v.z), e4m3x2_f16x2(v.w));
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz(krow, 4 * kk + 2 + b)) =
            make_uint4(e4m3x2_f16x2(v.x >> 16), e4m3x2_f16x2(v.y >> 16), e4m3x2_f16x2(v.z >> 16), e4m3x2_f16x2(v.w >> 16));
#else
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
#endif
      } else {
        uint4 a, b;
        a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
        b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
      }
    }
#endif
    {  // Q rows of tokens >= M are zero (the served prep writes e4m3(0) there)
      const int row = tid >> 2, qt = tid & 3;
#if KF16 && !QE4
      if (row < QROWS && T0 + (row >> 3) >= M) {
        *reinterpret_cast<uint4*>(smem + SQ_OFF + swz(row, 2 * qt)) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(smem + SQ_OFF + swz(row, 2 * qt + 1)) = make_uint4(0u, 0u, 0u, 0u);
      }
#else
      if (row < QROWS && T0 + (row >> 3) >= M) *reinterpret_cast<uint4*>(smem + SQ_OFF + swz8(row, qt)) = make_uint4(0u, 0u, 0u, 0u);
#endif
    }
  } else {
    // warps 8-9: the new rows' page ids and the step's RoPE rows
    const int u = tid - NTM;
    if (u < 16) {
      const int t = u >> 1, kv = u & 1, pos = past + t, page = pos >> 5;
      int pid = -1;
      if (t < M && page >= first_page && page < first_page + PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * t + kv] = pid;
    }
    if (rope) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = k * 64 + u, t = i >> 6, c = i & 63;
        float v = 0.f;
        if (t < M) v = LDP(cos_sin + (long long)LDP(positions + req * M + t) * 64 + c);
        cs[i] = v;
      }
    }
  }
#if MASKINIT
  // the attention warps' QK accumulators start at -inf for keys outside the row's range (the mask), else 0
  float sa[18][4];
  if (warp < NAW) {
    const int rb = warp % NRB, kh = warp / NRB, c4 = lane & 3;
    const int t_lo = T0 + 2 * rb, t_hi = t_lo + 1;
    const int qp_lo = past + t_lo, qp_hi = past + t_hi;
    const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
    const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
    const int kbase = key0 + kh * 144;
#pragma unroll
    for (int n = 0; n < 18; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = kbase + 8 * n + 2 * c4 + e;
        sa[n][e] = ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) ? NEG_INF : 0.f;
        sa[n][2 + e] = ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) ? NEG_INF : 0.f;
      }
    }
  }
#endif
  TSTAMP(1);
  // ---------------- the dependency wait: the QKV projection (q, k, v and the gate) from here on
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!EARLYDEP) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer's mbarriers are armed
  __syncthreads();  // wpid / RoPE rows
  TSTAMP(2);
  // gate of the (token, head) rows this CTA merges: warp = head - mh0, two columns per lane
  float gv0 = 0.f, gv1 = 0.f;
  if (mt < M && warp < MH) {
    const u32 g2 = *reinterpret_cast<const u32*>(gate + (long long)(req * M + mt) * gate_tok_stride +
                                                 (long long)(h * GQ + mh0 + warp) * gate_head_stride + 2 * lane);
    gv0 = bf2f(g2); gv1 = bf2f(g2 >> 16);
  }
  // q rows of (token mt, heads mh0..): 8 lanes per row (8 dims each), prep16's op tree (prep8), multicast as E4M3 to
  // the cluster's 8 CTAs (st.async + Q mbarrier) at local row (mt - T0) * 8 + head
  const bool qwarp = warp >= QPW && warp < QPW + (MH >= 4 ? MH / 4 : 1) && mt < M;
#if POSTSTAGE
  uint4 qv = make_uint4(0u, 0u, 0u, 0u);
  if (qwarp) {
    const int u = tid - QPW * 32, r = min(u >> 3, MH - 1), qt = (u >> 1) & 3, j = u & 1, qh = h * GQ + mh0 + r;
    qv = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + mt) * qkv_stride + (long long)qh * q_stride + qt * 16 + 8 * j);
  }
  if (tid < NTM) {
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        const int c = i * NTM + tid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
        const int krow = p * PG + (w >> 2), part = w & 3;
        const int key = key0 + krow;
        if (key >= past && key < L) continue;
        const uint4 v = rb[i];
        if (kv == 0) {
  #if KF16
          const int kk = part >> 1, b = part & 1;
          *reinterpret_cast<uint4*>(smem + SK_OFF + swz(krow, 4 * kk + b)) =
              make_uint4(e4m3x2_f16x2(v.x), e4m3x2_f16x2(v.y), e4m3x2_f16x2(v.z), e4m3x2_f16x2(v.w));
          *reinterpret_cast<uint4*>(smem + SK_OFF + swz(krow, 4 * kk + 2 + b)) =
              make_uint4(e4m3x2_f16x2(v.x >> 16), e4m3x2_f16x2(v.y >> 16), e4m3x2_f16x2(v.z >> 16), e4m3x2_f16x2(v.w >> 16));
  #else
          *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
  #endif
        } else {
          uint4 a, b;
          a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
          b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
          *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
          *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
        }
      }
  }
#endif
  if (qwarp) {
    const int u = tid - QPW * 32, r = min(u >> 3, MH - 1), qt = (u >> 1) & 3, j = u & 1, head = mh0 + r, qh = h * GQ + head;
    float x[8], y[8];
    {
#if POSTSTAGE
      const uint4 v = qv;
      (void)qh;
#else
      const uint4 v = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + mt) * qkv_stride + (long long)qh * q_stride + qt * 16 + 8 * j);
#endif
      x[0] = bf2f(v.x); x[1] = bf2f(v.x >> 16); x[2] = bf2f(v.y); x[3] = bf2f(v.y >> 16);
      x[4] = bf2f(v.z); x[5] = bf2f(v.z >> 16); x[6] = bf2f(v.w); x[7] = bf2f(v.w >> 16);
    }
    prep8(x, y, prep_eps, q_scale, cs + mt * 64, qt, j, rope);
    u32 q8[2];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float a = bf16r(f_mul(y[2 * p], sb)), b = bf16r(f_mul(y[2 * p + 1], sb));
      const u32 e = e4m3x2(a, b);
      if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
    }
    const u32 qbar = sm32(smem + QBAR_OFF);
#if KF16 && !QE4
    const int qrow = (mt - T0) * 8 + head, kk = qt >> 1, b = qt & 1;
    const u32 dlo = sm32(smem + SQ_OFF + swz(qrow, 4 * kk + b) + 8 * j);
    const u32 dhi = sm32(smem + SQ_OFF + swz(qrow, 4 * kk + 2 + b) + 8 * j);
    const u32 l0 = e4m3x2_f16x2(q8[0]), l1 = e4m3x2_f16x2(q8[1]), h0 = e4m3x2_f16x2(q8[0] >> 16), h1 = e4m3x2_f16x2(q8[1] >> 16);
    if (u < MH * 8) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        st_async_u2(mapa(dlo, c), l0, l1, mapa(qbar, c));
        st_async_u2(mapa(dhi, c), h0, h1, mapa(qbar, c));
      }
    }
#else
    const u32 dst = sm32(smem + SQ_OFF + swz8((mt - T0) * 8 + head, qt) + 8 * j);
    if (u < MH * 8) {
#pragma unroll
      for (int c = 0; c < 8; ++c) st_async_u2(mapa(dst, c), q8[0], q8[1], mapa(qbar, c));
    }
#endif
  }
  // the step's keys (warps 8-9) and values (warps VW0, VW0 + 1) on this CTA's pages, 8 lanes per token (8 dims); only
  // the first row-split cluster writes them to the pool (every cluster to its SMEM)
  if ((warp >= 8 || warp == VW0 || warp == VW0 + 1) && (wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0)) {
    const int kvsel = warp < 8, t = ((warp & 1) << 2) + (lane >> 3), qt = (lane >> 1) & 3, j = lane & 1;
    const int pid = (t < M) ? wpid[2 * t + kvsel] : -1;
    float x[8], y[8];
    if (pid >= 0) {
      const uint4 v = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride + (kvsel ? v_col0 : k_col0) + h * D + qt * 16 + 8 * j);
      x[0] = bf2f(v.x); x[1] = bf2f(v.x >> 16); x[2] = bf2f(v.y); x[3] = bf2f(v.y >> 16);
      x[4] = bf2f(v.z); x[5] = bf2f(v.z >> 16); x[6] = bf2f(v.w); x[7] = bf2f(v.w >> 16);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = 0.f;
    }
    if (!kvsel) prep8(x, y, prep_eps, 1.0f, cs + (t < M ? t : 0) * 64, qt, j, rope);  // keys (warp-uniform branch)
    if (pid >= 0) {
      u32 e8[2], w[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float a = bf16r(f_mul(kvsel ? x[2 * p] : y[2 * p], sb));
        const float b = bf16r(f_mul(kvsel ? x[2 * p + 1] : y[2 * p + 1], sb));
        const u32 e = e4m3x2(a, b);
        if (p & 1) e8[p >> 1] |= e << 16; else e8[p >> 1] = e;
        w[p] = e4m3x2_bf16x2(e);
      }
      const int pos = past + t;
      if (T0 == 0) {
        u8* dst = pool + ((long long)pid * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16 + 8 * j;
        *reinterpret_cast<uint2*>(dst) = make_uint2(e8[0], e8[1]);
      }
      const int row = pos - key0;
      if (kvsel == 0) {
#if KF16
        const int kk = qt >> 1, b = qt & 1;
        *reinterpret_cast<uint2*>(smem + SK_OFF + swz(row, 4 * kk + b) + 8 * j) = make_uint2(e4m3x2_f16x2(e8[0]), e4m3x2_f16x2(e8[1]));
        *reinterpret_cast<uint2*>(smem + SK_OFF + swz(row, 4 * kk + 2 + b) + 8 * j) =
            make_uint2(e4m3x2_f16x2(e8[0] >> 16), e4m3x2_f16x2(e8[1] >> 16));
#else
        *reinterpret_cast<uint2*>(smem + SK_OFF + swz8(row, qt) + 8 * j) = make_uint2(e8[0], e8[1]);
#endif
      } else {
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt + j)) = make_uint4(w[0], w[1], w[2], w[3]);
      }
    }
  }
  __syncthreads();
  if (ntok > 0) mbar_wait0(sm32(smem + QBAR_OFF));
  TSTAMP(3);

  if (warp < NAW) {  // ======== attention warps
  // ---------------- S = Q K^T: warp = row block rb (local rows 16rb.., tokens T0 + 2rb, +1) x key half kh (144 keys)
  const int rb = warp % NRB, kh = warp / NRB;
  const int g = lane >> 2, c4 = lane & 3, mi = lane >> 3, rin = lane & 7;  // codespell:ignore
#if KF16 && QE4
  u32 qa[2][2][4];  // [kk][low / high 16 bits of the E4M3 words][fragment], unpacked from the E4M3 tile
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      u32 w[4];
      ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), w[0], w[1], w[2], w[3]);
#pragma unroll
      for (int f = 0; f < 4; ++f) { qa[kk][0][f] = e4m3x2_f16x2(w[f]); qa[kk][1][f] = e4m3x2_f16x2(w[f] >> 16); }
    }
  }
#elif KF16
  u32 qa[2][2][4];  // [kk][low / high 16 bits of the E4M3 words][fragment]
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        ldsm4(sq + swz(row, 4 * kk + 2 * hh + (mi >> 1)), qa[kk][hh][0], qa[kk][hh][1], qa[kk][hh][2], qa[kk][hh][3]);
  }
#else
  u32 qa[2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
#endif
  const int t_lo = T0 + 2 * rb, t_hi = t_lo + 1;
  const int qp_lo = past + t_lo, qp_hi = past + t_hi;
  const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
  const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
  const int kbase = key0 + kh * 144;
#if !MASKINIT
  float sa[18][4];
#pragma unroll
  for (int n = 0; n < 18; ++n) sa[n][0] = sa[n][1] = sa[n][2] = sa[n][3] = 0.f;
#endif
  {
    const u32 sk = sm32(smem + SK_OFF);
#if KF16
    // per k32 chunk, the compiler's emulation of mma.m16n8k32.e4m3 exactly: T = MMA(low 16 bits of the
    // E4M3 words, C = 0); T = MMA(high 16 bits, C = T); D = C + T (FADD)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        const int krow = kh * 144 + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 l0, l1, l2, l3, h0, h1, h2, h3;
        ldsm4(sk + swz(krow, 4 * kk + (mi & 1)), l0, l1, l2, l3);
        ldsm4(sk + swz(krow, 4 * kk + 2 + (mi & 1)), h0, h1, h2, h3);
        float t0[4] = {0.f, 0.f, 0.f, 0.f}, t1[4] = {0.f, 0.f, 0.f, 0.f};
        mma16816(t0, qa[kk][0][0], qa[kk][0][1], qa[kk][0][2], qa[kk][0][3], l0, l1);
        mma16816(t1, qa[kk][0][0], qa[kk][0][1], qa[kk][0][2], qa[kk][0][3], l2, l3);
        mma16816(t0, qa[kk][1][0], qa[kk][1][1], qa[kk][1][2], qa[kk][1][3], h0, h1);
        mma16816(t1, qa[kk][1][0], qa[kk][1][1], qa[kk][1][2], qa[kk][1][3], h2, h3);
#pragma unroll
        for (int i = 0; i < 4; ++i) { sa[n][i] = f_add(sa[n][i], t0[i]); sa[n + 1][i] = f_add(sa[n + 1][i], t1[i]); }
      }
    }
#else
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        const int krow = kh * 144 + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 b0, b1, b2, b3;
        ldsm4(sk + swz8(krow, 2 * kk + (mi & 1)), b0, b1, b2, b3);
        mma16832(sa[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16832(sa[n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
#endif
  }
  TSTAMPM(4);
  // the replaced (ONE2 / split) path at every rounding point: sc = s * qk_scale, keys outside the row's range -inf;
  // partition row max m = max(-1e30, max sc); p = exp2(sc - m) fp32; l = fp32 sum; bf16 P into the bf16 P.V MMA
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int j = jt + 2 * c4 + e;
      float a = f_mul(sa[n][e], qk_scale), b = f_mul(sa[n][2 + e], qk_scale);
#if !MASKINIT
      if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) a = NEG_INF;
      if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) b = NEG_INF;
#else
      (void)j;
#endif
      sa[n][e] = a; sa[n][2 + e] = b;
      m_lo = fmaxf(m_lo, a); m_hi = fmaxf(m_hi, b);
    }
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  {
    float* mx = reinterpret_cast<float*>(smem + CL8_MX_OFF);
    mx[((rb * 2 + kh) * 2) * 32 + lane] = m_lo;
    mx[((rb * 2 + kh) * 2 + 1) * 32 + lane] = m_hi;
    asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory");
    m_lo = fmaxf(m_lo, mx[((rb * 2 + (kh ^ 1)) * 2) * 32 + lane]);
    m_hi = fmaxf(m_hi, mx[((rb * 2 + (kh ^ 1)) * 2 + 1) * 32 + lane]);
  }
  m_lo = fmaxf(m_lo, -1.0e30f);
  m_hi = fmaxf(m_hi, -1.0e30f);
  u32 pl[18], ph[18];
  float l_lo = 0.f, l_hi = 0.f;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const float p0 = t_ex2(f_sub(sa[n][0], m_lo)), p1 = t_ex2(f_sub(sa[n][1], m_lo));
    const float p2 = t_ex2(f_sub(sa[n][2], m_hi)), p3 = t_ex2(f_sub(sa[n][3], m_hi));
    l_lo = f_add(f_add(l_lo, p0), p1);
    l_hi = f_add(f_add(l_hi, p2), p3);
    pl[n] = bf16x2(p0, p1);
    ph[n] = bf16x2(p2, p3);
  }
  l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 1)); l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 2));
  l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 1)); l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 2));
  TSTAMPM(5);
  float oa[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816bf(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816bf(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
    }
  }
  TSTAMPM(6);
  // ---------------- the key halves combine (each half takes 4 of the 8 column tiles; fp32 add commutes), stage the
  // partials per destination CTA, one bulk copy per destination
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    if ((n < 4) == (kh == 1)) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
  }
  scr[(kh == 1 ? 34 : 32) * 32] = l_lo; scr[(kh == 1 ? 35 : 33) * 32] = l_hi;
  asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory");
  {
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const u32 bar = sm32(smem + BAR_OFF);
    float o[4][4];
    if (kh == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 4; ++e) o[i][e] = f_mul(f_add(oa[i][e], scr[(4 * i + e) * 32]), dequant);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 4; ++e) o[i][e] = f_mul(f_add(scr[(4 * (i + 4) + e) * 32], oa[i + 4][e]), dequant);
      }
    }
    // row lo = (local token 2rb, head g) -> CTA (2rb) * RS + g / MH, row g % MH; row hi likewise for 2rb + 1
    float* stg = reinterpret_cast<float*>(smem + STG_OFF);
    float* s_lo = stg + (((2 * rb) * RS + g / MH) * MH + g % MH) * ROWF;
    float* s_hi = stg + (((2 * rb + 1) * RS + g / MH) * MH + g % MH) * ROWF;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = 8 * (kh * 4 + i) + 2 * c4;
      *reinterpret_cast<float2*>(s_lo + col) = make_float2(o[i][0], o[i][1]);
      *reinterpret_cast<float2*>(s_hi + col) = make_float2(o[i][2], o[i][3]);
    }
    if (kh == 0 && c4 == 0) {
      const float L_lo = f_add(l_lo, scr[34 * 32]), L_hi = f_add(l_hi, scr[35 * 32]);
      *reinterpret_cast<float2*>(s_lo + 64) = make_float2(m_lo, L_lo);
      *reinterpret_cast<float2*>(s_hi + 64) = make_float2(m_hi, L_hi);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory");
    if (lane < 8 / NAW) {  // destination CTA d: this CTA's partials of d's MH rows -> d's recv slot `rank`
      const int d = warp * (8 / NAW) + lane;
      if (T0 + d / RS < M) {
        const u32 src = sm32(stg + d * MH * ROWF);
        const u32 dst = mapa(sm32(recv + rank * MH * ROWF), d), mb = mapa(bar, d);
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "r"(src), "r"(MH * ROWF * 4), "r"(mb) : "memory");
      }
    }
  }
  }  // ======== attention warps
  TSTAMP(7);
  // ---------------- merge (token mt, head mh0 + warp) once its 8 partials (one per key partition) have landed
  if (mt < M && warp < MH) {
    const float sg0 = bf16r(1.f / (1.f + __expf(-gv0))), sg1 = bf16r(1.f / (1.f + __expf(-gv1)));
    mbar_wait0(sm32(smem + BAR_OFF));
    const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);
    float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float2 ml = *reinterpret_cast<const float2*>(recv + (s * MH + warp) * ROWF + 64);
      ms[s] = ml.x; ls[s] = ml.y;
      mmax = fmaxf(mmax, ms[s]);
    }
    float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float w = ls[s] > 0.f ? t_ex2(f_sub(ms[s], mmax)) : 0.f;  // the replaced merge's exp2(m - m_max)
      den = f_add(den, f_mul(w, ls[s]));
      const float2 o = *reinterpret_cast<const float2*>(recv + (s * MH + warp) * ROWF + 2 * lane);
      n0 = f_add(n0, f_mul(o.x, w)); n1 = f_add(n1, f_mul(o.y, w));
    }
    const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));
    float sq = a0 * a0 + a1 * a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
    const float r0 = bf16r(a0 * inv) * sg0;
    const float r1 = bf16r(a1 * inv) * sg1;
    *reinterpret_cast<u32*>(out + (long long)(req * M + mt) * out_stride + (h * GQ + mh0 + warp) * D + 2 * lane) =
        (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
  }
  TSTAMP(8);
}
"""
_CL8F_SRC = _CL8X_SRC.split('extern "C" __global__')[0] + _CL8F_HELPERS + _CL8F_KERNEL
_CL8F2_SRC = "#define KF16 0\n#define QE4 0\n" + _CL8F_SRC.replace(
    "__launch_bounds__(NT, 1)", "__launch_bounds__(NT, 2)"
).replace(
    "#define STG_OFF (CL8_MX_OFF + 2048)",
    "#define STG_OFF SK_OFF  // f2: the K region, dead after QK and P.V",
)
assert _CL8F_SRC.count("__launch_bounds__(NT, 1)") == 1
assert _CL8F_SRC.count("#define STG_OFF (CL8_MX_OFF + 2048)") == 1
assert _CL8X_SRC.count("__launch_bounds__(NT, 1)") == 1


def _cl8x_function(
    device: torch.device,
    pos64: bool,
    hkv: int,
    two_cta: bool = False,
    fast_rs: int = 0,
    fast2: bool = False,
):
    """A compiled exact TEP8 CL8 build (``MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT``) of ``device``: the exact
    swa_cl8 (one CTA per SM, or ``two_cta``), swa_cl8f at RS ``fast_rs``, or f2 (``fast2``). Returns the
    ``_cl8_function`` tuple (function, module, dynamic SMEM, co-resident 8-CTA clusters); ``None`` if it is not compiled
    yet and a capture is running (the caller then keeps a build of the same bits, or the served path)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (
        index,
        bool(pos64),
        int(hkv),
        "x",
        bool(two_cta),
        int(fast_rs),
        bool(fast2),
        _CL8_TEP8_EARLY_DEPENDENTS if (fast_rs or fast2) else False,
        _CL8_TEP8_FAST_POSTSTAGE if fast_rs else False,
        _CL8_TEP8_FAST_KF16 if fast_rs else False,
    )
    fn = _sb._CL8_FN.get(key)
    if fn is not None:
        return fn
    if (fast_rs and two_cta) or (fast2 and (not two_cta or fast_rs)) or int(hkv) not in (1, 2):
        # hkv 1: a TP16 rank's one KV head (``tp16_one_request_function``); every source indexes the pool and the
        # projection by -DHKV and computes one (request, KV head) per cluster.
        raise ValueError(
            "swa_block CL8 (exact port): swa_cl8f is the TEP8 one-CTA build's, f2 the two-CTA build's"
        )
    if torch.cuda.is_current_stream_capturing():
        if key not in _sb._CL8_WARNED:
            _sb._CL8_WARNED.add(key)
            _sb._cl8_log(
                "[musespark_open] swa_block CL8 (TEP8, exact port): first call of a build inside a CUDA-graph capture; "
                f"this capture keeps the path it replaces ({'f2' if fast2 else 'swa_cl8f' if fast_rs else 'swa_cl8'}"
                f"{' two-CTA' if two_cta else ''}; compile happens on an eager call)",
                warning=True,
            )
        return None
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(index)
    if fast2:
        src, name = _CL8F2_SRC, b"swa_cl8f"
    elif fast_rs:
        src = _CL8F_SRC if _CL8_TEP8_FAST_KF16 else "#define KF16 0\n#define QE4 0\n" + _CL8F_SRC
        name = b"swa_cl8f"
    elif two_cta:
        src, name = (
            _CL8X_SRC.replace("__launch_bounds__(NT, 1)", "__launch_bounds__(NT, 2)"),
            b"swa_cl8",
        )
    else:
        src, name = _CL8X_SRC, b"swa_cl8"
    smem = _sb._CL8_SMEM_2CTA if two_cta else _sb._CL8_SMEM
    prog = _sb._cl8_check(nvrtc.nvrtcCreateProgram(src.encode(), name + b".cu", 0, [], []))
    opts = [
        f"--gpu-architecture=sm_{major}{minor}".encode(),
        b"-std=c++17",
        b"-default-device",
        f"-DHKV={int(hkv)}".encode(),
    ]
    if pos64:
        opts.append(b"-DCL8_POS64")
    if fast_rs:
        opts += [
            f"-DRS={int(fast_rs)}".encode(),
            f"-DEARLYDEP={int(_CL8_TEP8_EARLY_DEPENDENTS)}".encode(),
            f"-DPOSTSTAGE={int(_CL8_TEP8_FAST_POSTSTAGE)}".encode(),
        ]
    if fast2:
        opts += [
            b"-DRS=1",
            f"-DEARLYDEP={int(_CL8_TEP8_EARLY_DEPENDENTS)}".encode(),
            b"-DPOSTSTAGE=0",
        ]
    opts += [
        b"-DCL8_EXACT",
        f'-DTRITON_EX2="{CL8_EXACT_EX2}"'.encode(),
        f'-DTRITON_DIV="{CL8_EXACT_DIV}"'.encode(),
    ]
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    n = _sb._cl8_check(nvrtc.nvrtcGetProgramLogSize(prog))
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    if int(r[0]) != 0:
        raise RuntimeError(
            "swa_block CL8 (exact port) NVRTC compile failed:\n" + log.decode(errors="replace")
        )
    n = _sb._cl8_check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * n
    _sb._cl8_check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    with torch.cuda.device(index):
        mod = _sb._cl8_check(cu.cuModuleLoadData(cubin))
        f = _sb._cl8_check(cu.cuModuleGetFunction(mod, name))
        _sb._cl8_check(
            cu.cuFuncSetAttribute(
                f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem
            )
        )
    regs = int(
        _sb._cl8_check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f))
    )
    lmem = int(
        _sb._cl8_check(
            cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)
        )
    )
    clusters = _sb._cl8_max_clusters(f, smem, hkv)
    _sb._CL8_FN[key] = (f, mod, smem, clusters)
    what = (
        "f2 (swa_cl8f two CTAs per SM, RS 1)"
        if fast2
        else f"swa_cl8f (RS {int(fast_rs)}, KF16 {int(_CL8_TEP8_FAST_KF16)}, POSTSTAGE {int(_CL8_TEP8_FAST_POSTSTAGE)})"
        if fast_rs
        else ("swa_cl8 two CTAs per SM" if two_cta else "swa_cl8")
    )
    _sb._cl8_log(
        f"[musespark_open] swa_block CL8 (TEP8, exact port): {what} compiled for sm_{major}{minor} on device {index} "
        f"(regs {regs}, local {lmem} B, smem {smem // 1024} KB, {clusters} co-resident 8-CTA clusters, "
        f"{'int64' if pos64 else 'int32'} positions, early dependents "
        f"{int(_CL8_TEP8_EARLY_DEPENDENTS) if (fast_rs or fast2) else 0})"
    )
    return _sb._CL8_FN[key]


def _cl8x_companions(device, pos64: bool, hkv: int) -> None:
    """Compile every exact TEP8 build a capture may launch, on an eager call (no-op inside a capture)."""
    if torch.cuda.is_current_stream_capturing():
        return
    _cl8x_function(device, pos64, hkv)
    if _sb._CL8_2CTA:
        _cl8x_function(device, pos64, hkv, two_cta=True)
    if _CL8_TEP8_FAST:
        _cl8x_function(device, pos64, hkv, fast_rs=1)
        if _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS or _CL8_TEP8_FAST_ONE_REQUEST:
            _cl8x_function(device, pos64, hkv, fast_rs=2)
        if _CL8_TEP8_FAST_TWO_CTA and _sb._CL8_2CTA:
            _cl8x_function(device, pos64, hkv, two_cta=True, fast2=True)
    if _TEP8_SWA_T5:
        _cl8t5_function(device, pos64, hkv)


_CL8X_LOGGED = set()

#: MUSESPARK_OPEN_TP16_SWA_CL8F_ONE_REQUEST's row split: 2 (the one-request RS) or 1.
TP16_ONE_REQUEST_RS = (1, 2)


def tp16_one_request_function(device: torch.device, pos64: bool, rs: int):
    """TP16 (one KV head per rank) one-request steps under MUSESPARK_OPEN_TP16_SWA_CL8F_ONE_REQUEST: swa_cl8f built
    with -DHKV=1 at row split ``rs`` (``rs`` clusters of 8 CTAs, ``8 / rs`` tokens each). Each cluster computes what the
    -DHKV=2 build computes for one KV head of a TEP8 rank (the same statements on that head's query rows, keys, values
    and gate). ``None`` when not compiled yet and a capture is running."""
    if rs not in TP16_ONE_REQUEST_RS:
        raise ValueError(f"swa_block: the TP16 one-request swa_cl8f row split is 1 or 2, got {rs}")
    fn = _cl8x_function(device, pos64, 1, fast_rs=rs)
    if fn is not None and ("tp16", rs) not in _CL8X_LOGGED:
        _CL8X_LOGGED.add(("tp16", rs))
        _sb._cl8_log(
            f"[musespark_open] swa_block CL8 (TP16): one-request decode steps run swa_cl8f -DHKV=1 (RS {rs}: grid 8 x "
            f"{rs} x 1)"
        )
    return fn


def tep8_function(device: torch.device, pos64: bool, hkv: int, reqs: int, t5_ok: bool = False):
    """The exact TEP8 CL8 build for a ``reqs``-request step and its row split, as ``(fn, rs, kind)``.
    The one-CTA / two-CTA choice is the served one (``_cl8_tep8_function``: two-CTA only under
    MUSESPARK_OPEN_TEP8_SWA_CL8_2CTA when the one-CTA clusters do not fit one wave); FAST replaces the one-CTA build with
    swa_cl8f (RS 2 up to ROW_SPLIT_MAX_REQUESTS when its grid fits one wave), FAST_TWO_CTA the two-CTA one with f2.
    ``(None, 1, None)`` when no exact build is compiled and a capture is running."""
    _cl8x_companions(device, pos64, hkv)
    fn = _cl8x_function(device, pos64, hkv)
    if fn is None:
        return None, 1, None
    fast_ok = _CL8_TEP8_FAST and (
        not _CL8_TEP8_FAST_MAX_REQUESTS or reqs <= _CL8_TEP8_FAST_MAX_REQUESTS
    )
    kind, rs = "swa_cl8", 1
    if _TEP8_SWA_T5 and t5_ok and reqs >= _TEP8_SWA_T5_MIN_REQUESTS:
        # The KF swa_t5 build (one wave of 4-CTA clusters at <= 16 requests)
        ft = _cl8t5_function(device, pos64, hkv)
        if ft is not None and ft[3] >= reqs * hkv:
            if (reqs, "swa_t5", 1) not in _CL8X_LOGGED:
                _CL8X_LOGGED.add((reqs, "swa_t5", 1))
                _sb._cl8_log(
                    f"[musespark_open] swa_block CL8 (TEP8, swa_t5): decode steps of {reqs} requests run swa_t5 "
                    f"(grid {ft[4][0]} x {hkv} x {reqs}, variant {_TEP8_SWA_T5_VARIANT})"
                )
            return ft, 1, "swa_t5"
    if kind == "swa_cl8" and _sb._CL8_2CTA and reqs * hkv > fn[3]:
        fn2 = _cl8x_function(device, pos64, hkv, two_cta=True)
        if fn2 is not None and fn2[3] >= reqs * hkv:
            fn, kind = fn2, "swa_cl8 two-CTA"
            if fast_ok and _CL8_TEP8_FAST_TWO_CTA:
                f2 = _cl8x_function(device, pos64, hkv, two_cta=True, fast2=True)
                if f2 is not None:
                    fn, kind = f2, "f2"
    if kind == "swa_cl8" and fast_ok:
        if _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS and reqs <= _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS:
            ff = _cl8x_function(device, pos64, hkv, fast_rs=2)
            if ff is not None and ff[3] >= 2 * hkv * reqs:
                fn, kind, rs = ff, "swa_cl8f", 2
        if kind == "swa_cl8":
            ff = _cl8x_function(device, pos64, hkv, fast_rs=1)
            if ff is not None:
                fn, kind = ff, "swa_cl8f"
    if (reqs, kind, rs) not in _CL8X_LOGGED:
        _CL8X_LOGGED.add((reqs, kind, rs))
        _sb._cl8_log(
            f"[musespark_open] swa_block CL8 (TEP8, exact port): decode steps of {reqs} requests run {kind} "
            f"(RS {rs}: grid {fn[4][0] if len(fn) > 4 else 8} x {hkv * rs} x {reqs})"
        )
    return fn, rs, kind


# ======== GB300: swa_t5, generated SWA decode candidates 6ded / bddf (swa_t5_kernel.py).
#: MUSESPARK_OPEN_SM103_TEP8_SWA_KF_T5 (default "0" = off; needs MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT=1): TEP8 CL8 decode steps of
#: MUSESPARK_OPEN_SM103_TEP8_SWA_KF_T5_MIN_REQUESTS (default 9) .. CL8_MAX_REQUESTS requests with 8 rows each, int32 positions,
#: RoPE and the unpermuted projection run swa_t5 (4-CTA clusters, tcgen05 QK / P.V) instead of the swa_cl8 / f2 builds.
#: Same precision class, order-only vs swa_cl8f (appended K/V bytes bitwise); gated by GSM8K + AL.
#: Value = a variant id of swa_t5_kernel.VARIANTS (6ded / bddf).
_TEP8_SWA_T5_VARIANT = _sm107_env("MUSESPARK_OPEN_SM103_TEP8_SWA_KF_T5", "0")
if _TEP8_SWA_T5_VARIANT not in ("0", "6ded", "bddf"):
    raise ValueError("swa_block: MUSESPARK_OPEN_SM103_TEP8_SWA_KF_T5 is 0, 6ded or bddf")
_TEP8_SWA_T5 = _TEP8_SWA_T5_VARIANT != "0"
_TEP8_SWA_T5_MIN_REQUESTS = int(_sm107_env("MUSESPARK_OPEN_SM103_TEP8_SWA_KF_T5_MIN_REQUESTS", "9"))
#: The kernel source honours the caller's eps (the original source fixed 1e-6; the
#: model's q_norm / o_head_norm eps is 1e-5).
_T5_ANY_EPS = True
if _TEP8_SWA_T5 and not _TEP8_CL8_EXACT:
    raise ValueError(
        "swa_block: MUSESPARK_OPEN_SM103_TEP8_SWA_KF_T5 needs MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT=1"
    )


def t5_layout_ok(
    qkv,
    gate,
    num_q_heads: int,
    num_kv_heads: int,
    rows: int,
    qkv_permuted: bool,
    rope,
    prep_eps: float,
    gate_eps: float,
) -> bool:
    """The geometry swa_t5's source fixes (16 query / 2 KV heads, 8 rows per request, the raw [q | gate] projection of
    row stride 2304 with the gate as its (2304, 128)-strided view, RoPE; eps 1e-6 unless the kernel source takes the
    caller's eps, ``_T5_ANY_EPS``). Rank-uniform facts only."""
    return (
        not qkv_permuted
        and bool(rope)
        and rows == 8
        and num_q_heads == 16
        and num_kv_heads == 2
        and qkv.stride(0) == 2304
        and gate is not None
        and gate.dim() == 3
        and gate.stride(0) == 2304
        and gate.stride(1) == 128
        and (
            _T5_ANY_EPS
            or (abs(float(prep_eps) - 1e-6) <= 1e-12 and abs(float(gate_eps) - 1e-6) <= 1e-12)
        )
    )


def _cl8_max_clusters_n(f, smem: int, hkv: int, cx: int, nt: int) -> int:
    """Co-resident ``cx``-CTA clusters of ``nt``-thread build ``f`` (cuOccupancyMaxActiveClusters); 0 on failure."""
    try:
        from cuda.bindings import driver as cu

        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = cx, hkv, 31
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = nt, 1, 1
        cfg.sharedMemBytes = smem
        a = cu.CUlaunchAttribute()
        a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = cx, 1, 1
        cfg.attrs = [a]
        cfg.numAttrs = 1
        return int(_sb._cl8_check(cu.cuOccupancyMaxActiveClusters(f, cfg)))
    except Exception:  # noqa: BLE001
        return 0


def _cl8t5_function(device: torch.device, pos64: bool, hkv: int):
    """The compiled swa_t5 build (KF variant of ``MUSESPARK_OPEN_SM103_TEP8_SWA_KF_T5``). Returns
    ``(function, module, dynamic SMEM, co-resident 4-CTA clusters, (4, threads))``; ``None`` if it cannot serve (int64
    positions, not 2 KV heads) or is not compiled yet and a capture is running."""
    if pos64 or int(hkv) != 2:
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, False, 2, "t5", _TEP8_SWA_T5_VARIANT)
    fn = _sb._CL8_FN.get(key)
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        if key not in _sb._CL8_WARNED:
            _sb._CL8_WARNED.add(key)
            _sb._cl8_log(
                "[musespark_open] swa_block CL8 (TEP8, swa_t5): swa_t5 first called inside a CUDA-graph capture; "
                "this capture keeps the path it replaces (compile happens on an eager call)",
                warning=True,
            )
        return None
    import ctypes

    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    from .swa_t5_kernel import VARIANTS as _T5_VARIANTS

    _T5_SRC, _T5_KERNEL = _T5_VARIANTS[_TEP8_SWA_T5_VARIANT]

    major, minor = torch.cuda.get_device_capability(index)
    prog = _sb._cl8_check(nvrtc.nvrtcCreateProgram(_T5_SRC.encode(), b"swa_t5.cu", 0, [], []))
    opts = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"-std=c++17", b"-default-device"]
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    n = _sb._cl8_check(nvrtc.nvrtcGetProgramLogSize(prog))
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    if int(r[0]) != 0:
        raise RuntimeError(
            "swa_block CL8 (swa_t5) NVRTC compile failed:\n" + log.decode(errors="replace")
        )
    n = _sb._cl8_check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * n
    _sb._cl8_check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    with torch.cuda.device(index):
        mod = _sb._cl8_check(cu.cuModuleLoadData(cubin))
        f = _sb._cl8_check(cu.cuModuleGetFunction(mod, _T5_KERNEL.encode()))
        consts = []
        for name in (b"swa_kf_smem_bytes", b"swa_kf_threads", b"swa_kf_cluster"):
            ptr, size = _sb._cl8_check(cu.cuModuleGetGlobal(mod, name))
            v = ctypes.c_int(0)
            _sb._cl8_check(cu.cuMemcpyDtoH(ctypes.addressof(v), ptr, 4))
            consts.append(int(v.value))
        smem, nt, cx = consts
        _sb._cl8_check(
            cu.cuFuncSetAttribute(
                f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem
            )
        )
    regs = int(
        _sb._cl8_check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f))
    )
    lmem = int(
        _sb._cl8_check(
            cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)
        )
    )
    clusters = _cl8_max_clusters_n(f, smem, hkv, cx, nt)
    _sb._CL8_FN[key] = (f, mod, smem, clusters, (cx, nt))
    _sb._cl8_log(
        f"[musespark_open] swa_block CL8 (TEP8, swa_t5): {_T5_KERNEL} (KF variant {_TEP8_SWA_T5_VARIANT}) compiled for "
        f"sm_{major}{minor}a on device {index} (regs {regs}, local {lmem} B, smem {smem // 1024} KB, {nt} threads, "
        f"{clusters} co-resident {cx}-CTA clusters)"
    )
    return _sb._CL8_FN[key]
