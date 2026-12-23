# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""tp4attn swa_t5 O2: the overlapped two-head swa_t5 (grid (4, HKV / 2, requests), every CTA serves KV heads 2 y and 2 y + 1).

Source = ``swa_t5_kernel.SRC_T4`` with the O2 SMEM map and kernel body (copied verbatim below; BITWISE vs the served TEP8
swa_t5 bddf at HKV 2 R 24..46, sanitizers clean). Compiled with NVRTC at -DHKV=2 (TEP8); the
cubin md5 is asserted (``CUBIN_MD5``). The bench-only debug macros (TSTAMP, O2_LATE, O2_PREP_MASK1, O2_PREP_V1,
O2_EARLYV1) are never defined here. Per-head arithmetic, partitioning, rounding points and merge association are swa_t5's; V of the
second head is staged as the KV cache's own E4M3 bytes (no re-quantization).

Routing lives in ``swa_t5o2_tep8`` (TEP8 knob ``MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2``; default off).
"""

from __future__ import annotations

import hashlib
import math

import torch

from . import swa_t5_kernel as _t5k

KERNEL = _t5k.KERNEL
CLUSTER, NTHR, ROWS, GQ, HEAD_DIM = _t5k.CLUSTER, _t5k.NTHR, 8, 8, _t5k.HEAD_DIM
_SMEM_OLD_START = "// SMEM (121,600 B = 118.75 KiB)"
_SMEM_OLD_END = "#define SMEM_BYTES (BAR_OFF + 192)\n"
_KERNEL_START = "// The QKV projection's output"

O2_DEFINES = r"""// O2 SMEM (221,632 B): K of head 0 | K of head 1 (each later the received merge shares of its head) | V BF16 (both heads in turn)
// | head 1's cached V as the KV cache's E4M3 bytes (plain [576][64 B]) | head 0's merge shares | Q0 | Q1 | row max / sums | step V
// rows of head 0 / 1 | step page ids | gate sigmoid 0 / 1 | remote row maxima 0 / 1 | barrier blocks of head 0 / 1
#define SK0_OFF 0                                   // K head 0: E4M3 [576][64 B] (swz8); then head 0's received shares
#define SK1_OFF (SK0_OFF + PPC * KEYS * 64)         // K head 1: E4M3 [576][64 B] (swz8); then head 1's received shares
#define SV_OFF (SK1_OFF + PPC * KEYS * 64)          // V: BF16 [576][128 B] (swz); head 1's shares staged here after its P.V
#define V1S_OFF (SV_OFF + PPC * KEYS * 128)         // head 1's cached V: the cache's E4M3 bytes, [576][64 B] plain (row c / 4)
#define STG0_OFF (V1S_OFF + PPC * KEYS * 64)        // head 0's merge shares [64 rows][ROWF] floats
#define SQ0_OFF (STG0_OFF + 64 * ROWF * 4)          // Q head 0: E4M3 [64][64 B] (swz8)
#define SQ1_OFF (SQ0_OFF + 64 * 64)                 // Q head 1
#define MX_OFF (SQ1_OFF + 64 * 64)                  // row maxima / sums [64][pp][cg] (both heads in turn)
#define VST0_OFF (MX_OFF + PPC * 1024)              // step V rows head 0 (E4M3 [8 tokens][64 B])
#define VST1_OFF (VST0_OFF + 8 * 64)                // step V rows head 1
#define WID_OFF (VST1_OFF + 8 * 64)                 // the step's page ids [8 tokens][K, V] (same for both heads)
#define GATE0_OFF (WID_OFF + 64)                    // sigmoid(gate) head 0 (BF16 [16][64])
#define GATE1_OFF (GATE0_OFF + 2048)                // sigmoid(gate) head 1
#define MAXB0_OFF (GATE1_OFF + 2048)                // the 8 partitions' row maxima head 0 [8][64] floats
#define MAXB1_OFF (MAXB0_OFF + 2048)                // head 1
#define BARS_OFF (MAXB1_OFF + 2048)                 // barrier block of head i at BARS_OFF + 192 i
#define HB(i) (BARS_OFF + 192 * (i))
#define BAR_(i) (HB(i))
#define QBAR_(i) (HB(i) + 8)
#define KBAR_(i) (HB(i) + 16)     // [8] (initialized, unused, as T)
#define MMABAR_(i) (HB(i) + 48)   // [2]
#define PVBAR_(i) (HB(i) + 64)    // [2]
#define CHUNK_(i) (HB(i) + 80)    // [2][3]
#define TMEM_OFF (HB(0) + 128)
#define VSTBAR_(i) (HB(i) + 160)
#define KFREE_(i) (HB(i) + 168)
#define MAXBAR_(i) (HB(i) + 176)
#define PRM_OFF (BARS_OFF + 384)                   // L, past, lo, key0 (re-read by head 1: not kept live across head 0)
#define SMEM_BYTES (BARS_OFF + 416)
#ifdef TSTAMP
#define NSLOT 32
__device__ __forceinline__ unsigned long long o2_clk() { unsigned long long c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c; }
__device__ __forceinline__ unsigned long long o2_gt() { unsigned long long c; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(c) :: "memory"); return c; }
#define TS(i) do { if (tbuf) tbuf[o2_cta * NSLOT + (i)] = o2_clk(); } while (0)
#define TSG(i) do { if (tbuf) tbuf[o2_cta * NSLOT + (i)] = o2_gt(); } while (0)
#else
#define TS(i) do { } while (0)
#define TSG(i) do { } while (0)
#endif

"""

KBODY = r"""// The QKV projection's output (q, k, v and the gate view) is written by the PDL predecessor: those two pointers carry
// no __restrict__ and are read only after griddepcontrol.wait.
extern "C" __global__ void __launch_bounds__(NTHR, 1)
swa_t5(const u16* qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
       long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
       const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
       float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
       const u16* gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
       int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(1024) u8 smem[];
  qkv_stride = QKV_STRIDE_C;
  out_stride = OUT_STRIDE_C;
  gate_tok_stride = QKV_STRIDE_C;
  gate_head_stride = 128;
  M = 8;
  q_stride = 128;
  k_col0 = K_COL0_C;
  v_col0 = V_COL0_C;
  rope = 1;
  pdl = 1;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, req = blockIdx.z;
  const int h0 = 2 * blockIdx.y, h1 = h0 + 1;
  (void)tbuf;
#ifdef TSTAMP
  const unsigned long long o2_cta = ((unsigned long long)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  if (tid == 0) { TS(0); TSG(24); if (tbuf) { u32 s_; asm volatile("mov.u32 %0, %%smid;" : "=r"(s_)); tbuf[o2_cta * NSLOT + 25] = s_; } }
#endif
  if (tid == 0 && (sm32(smem) & 1023)) __trap();  // the UMMA swizzle atoms assume a 1 KB aligned SMEM base
  // ---------------- graph inputs (allowed before the dependency wait)
  const int L = LDP(seq_lens + req);
  const float scale = LDP(kv_scale);
  const int* btr = bt + (long long)req * bt_req_stride;
  {
    const unsigned long long a0 = reinterpret_cast<unsigned long long>(btr) & ~31ull;
    const unsigned long long a1 = reinterpret_cast<unsigned long long>(btr + 2 * bt_kv_stride);
    const unsigned long long ns = (a1 - a0 + 31) >> 5, per = (ns + NWARM - 1) / NWARM;
    const unsigned long long sct = (unsigned long long)(rank + CL * blockIdx.y) * per + tid;
    if (tid < 256 && (unsigned long long)tid < per && sct < ns)  // (at most 256 sectors: the scratch is 4 KB)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                   :: "r"(sm32(smem + (tid < 128 ? GATE0_OFF + 16 * tid : MX_OFF + 16 * (tid - 128)))), "l"(a0 + (sct << 5))
                   : "memory");
  }
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int fp_cta = (lo >> 5) + rank * (PPC * PAGES);  // partition pp of this CTA: pages fp_cta + 9 pp ..
  const int key0 = fp_cta * PG;
  const float sb = bf16r(scale);
  const float dequant = t_div(1.0f, scale);
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  const int ntok = max(0, min(M - 2 * rank, 2));  // tokens this CTA merges: 2 rank, 2 rank + 1
  if (tid == 0) {
    int* prm = reinterpret_cast<int*>(smem + PRM_OFF);
    prm[0] = L; prm[1] = past; prm[2] = lo; prm[3] = key0;
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      mbar_init(sm32(smem + BAR_(hb)), 1);
      mbar_init(sm32(smem + QBAR_(hb)), 1);
#pragma unroll
      for (int i = 0; i < 8; ++i) mbar_init(sm32(smem + KBAR_(hb) + 8 * i), 1);
#pragma unroll
      for (int i = 0; i < PPC; ++i) mbar_init(sm32(smem + PVBAR_(hb) + 8 * i), 2);
#pragma unroll
      for (int i = 0; i < 6; ++i) mbar_init(sm32(smem + CHUNK_(hb) + 8 * i), 256);
      mbar_init(sm32(smem + KFREE_(hb)), CL - 1);
      mbar_init(sm32(smem + MAXBAR_(hb)), 1);
      mbar_init(sm32(smem + VSTBAR_(hb)), 64);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();  // order every local mbarrier init before any warp arms, waits on, or targets it
  if (tid == 19 * 32) {
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      mbar_expect(sm32(smem + BAR_(hb)), (CL - 1) * ntok * 8 * ROWF * 4);
      mbar_expect(sm32(smem + MAXBAR_(hb)), (CL - 1) * PPC * 64 * 4);
      mbar_expect(sm32(smem + QBAR_(hb)), M * 512);
    }
  }
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  if (warp == 15) {  // TMEM: 512 columns; partition pp at column 256 pp: S 0..143 (then O 0..63), P 144..215 (both heads in turn)
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(sm32(smem + TMEM_OFF)), "r"(512) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (warp < 16) {
    // ======== attention warps
    uint4 vr[5];
    {
      const int pp = warp >> 3;
      const int kp0 = key0 + pp * KEYS;
      const int nvp = min(PAGES, max(0, (past - kp0 + PG - 1) >> 5));  // pages holding a cached key
      u8* sk = smem + SK0_OFF + pp * KEYS * 64;
      u8* sk1 = smem + SK1_OFF + pp * KEYS * 64;
      u8* v1s = smem + V1S_OFF + pp * KEYS * 64;
      const int ptid = tid & 255;
      int pk[5], pv[5];
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        const int p = 2 * i + (ptid >> 7);
        pk[i] = pv[i] = -1;
        if (p < nvp) {
          const int* e = btr + (kp0 >> 5) + p;
          pk[i] = LDP(e);
          pv[i] = LDP(e + bt_kv_stride);
        }
      }
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        const int c = ptid + 256 * i, krow = c >> 2, chunk = c & 3, key = kp0 + krow;
        vr[i] = make_uint4(0u, 0u, 0u, 0u);
        if (c >= KEYS * 4) continue;
        if (key < past && pk[i] >= 0 && pv[i] >= 0) {
          const long long off = (krow & 31) * D + chunk * 16;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                       :: "r"(sm32(sk + swz8(krow, chunk))), "l"(pool + ((long long)pk[i] * HKV + h0) * (PG * D) + off) : "memory");
          vr[i] = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pv[i] * HKV + h0) * (PG * D) + off));
        } else if (key < past || key >= L) {
          *reinterpret_cast<uint4*>(sk + swz8(krow, chunk)) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
#ifndef O2_LATE
      // head 1's cached K (cp.async into SK1) and V (the cache's E4M3 bytes, cp.async into V1S: a pure copy) on the same page ids;
      // zeros where head 0 has a zero K row / a zero register copy of V
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        const int c = ptid + 256 * i, krow = c >> 2, chunk = c & 3, key = kp0 + krow;
        if (c >= KEYS * 4) continue;
        if (key < past && pk[i] >= 0 && pv[i] >= 0) {
          const long long off = (krow & 31) * D + chunk * 16;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                       :: "r"(sm32(sk1 + swz8(krow, chunk))), "l"(pool + ((long long)pk[i] * HKV + h1) * (PG * D) + off) : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                       :: "r"(sm32(v1s + c * 16)), "l"(pool + ((long long)pv[i] * HKV + h1) * (PG * D) + off) : "memory");
        } else {
          if (key < past || key >= L) *reinterpret_cast<uint4*>(sk1 + swz8(krow, chunk)) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(v1s + c * 16) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    }
    tc_fence_before();
    asm volatile("bar.sync 3, 512;" ::: "memory");  // the TMEM address
    tc_fence_after();
    float* mx = reinterpret_cast<float*>(smem + MX_OFF);  // [64 rows][pp][cg]
    float* lx = mx + 256;
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int hcur = hi ? h1 : h0;
      // this head's thread geometry from an opaque %tid.x: the two heads' identical address / mask arithmetic is recomputed per head
      // instead of being kept live across head 0 (register pressure); values identical to T's
      u32 tidv, cxv, cyv, czv;
      asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidv));
      asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cxv));
      asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(cyv));
      asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(czv));
      int Lh = L, pasth = past, loh = lo, key0h = key0;
      if (hi) {
        const volatile int* pr = reinterpret_cast<const volatile int*>(smem + PRM_OFF);
        Lh = pr[0]; pasth = pr[1]; loh = pr[2]; key0h = pr[3];
      }
      const int rank_ = (int)cxv, req_ = (int)czv, h0_ = 2 * (int)cyv;
      const int tid_ = (int)tidv, lane_ = tid_ & 31, warp_ = tid_ >> 5;
      const int pp = warp_ >> 3, wl = warp_ & 7, sp = wl & 3, cg = wl >> 2, hh = lane_ >> 4;
      const int row = 16 * sp + (lane_ & 15), tk = row >> 3;  // q row = token * 8 + head
      const int kp0 = key0h + pp * KEYS;
      const int ptid = tid_ & 255;
      u8* v1s = smem + V1S_OFF + pp * KEYS * 64;
      const u32 tmem = *reinterpret_cast<volatile u32*>(smem + TMEM_OFF) + 256 * pp;
      const u32 tl = tmem + ((u32)(32 * sp) << 16);  // this warp's TMEM lane quarter
      const int qp = pasth + tk;
      const int jlo = max(loh, qp - WINDOW + 1), jhi = tk < M ? qp : -1;
      const int kb = kp0 + hh * 144 + cg * 24;  // this thread's first key (chunk c: kb + 48 c ..)
      const u32 quadbar = 8 + sp;  // one 128-thread barrier per row block: its 4 warps (2 partitions x 2 column groups)
      const int cb = cg * 32 + pp * 16 + 8 * hh;
      const int mrow_t = 2 * rank_ + (warp_ >> 3), mrow_h = warp_ & 7;
      // S starts as the row's window mask (0 inside [jlo, jhi], -inf outside), here for both heads (head 1's once head 0's O has been
      // read: bar 6). (-DO2_PREP_MASK1, debug: head 1's written by the prep warps after bar 5.)
#ifdef O2_PREP_MASK1
      if (hi == 0)
#endif
      {
#pragma unroll 1  // (register pressure)
        for (int c3 = 0; c3 < 3; ++c3) {
          const int kc = kb + 48 * c3;
          const u32 ta = tl + 48 * c3 + 24 * cg;
          if (__all_sync(0xffffffffu, kc >= jlo && kc + 23 <= jhi)) {
            const u32 z[16] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            tm_st16(ta, z); tm_st8(ta + 16, z);
          } else {
            u32 mv[24];
#pragma unroll
            for (int e = 0; e < 24; ++e) mv[e] = ((unsigned)(kc + e - jlo) > (unsigned)(jhi - jlo)) ? 0xff800000u : 0u;
            tm_st16(ta, mv); tm_st8(ta + 16, mv + 16);
          }
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
      }
      if (hi == 0) {
#ifdef O2_LATE
        asm volatile("cp.async.wait_all;" ::: "memory");  // this thread's head-0 K chunks (and the warm-up) have landed
#else
        asm volatile("cp.async.wait_group 1;" ::: "memory");  // this thread's head-0 K chunks (and the warm-up) have landed
#endif
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // K is ready for QK
        if (tid == 0) TS(1);
        if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        tc_fence_before();
        asm volatile("bar.arrive 7, 640;" ::: "memory");  // cached K and the mask are ready; prep may issue QK
        if (pdl && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#ifdef O2_LATE
        {
          // head 1's cached K / V loads, issued once head 0's K has landed (page ids re-read: same addresses as above)
          u8* sk1 = smem + SK1_OFF + pp * KEYS * 64;
          const int nvp = min(PAGES, max(0, (pasth - kp0 + PG - 1) >> 5));
#pragma unroll
          for (int i = 0; i < 5; ++i) {
            const int c = ptid + 256 * i, krow = c >> 2, chunk = c & 3, key = kp0 + krow;
            if (c >= KEYS * 4) continue;
            const int p = 2 * i + (ptid >> 7);
            int pk1 = -1, pv1 = -1;
            if (p < nvp) {
              const int* e = btr + (kp0 >> 5) + p;
              pk1 = LDP(e);
              pv1 = LDP(e + bt_kv_stride);
            }
            if (key < pasth && pk1 >= 0 && pv1 >= 0) {
              const long long off = (krow & 31) * D + chunk * 16;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                           :: "r"(sm32(sk1 + swz8(krow, chunk))), "l"(pool + ((long long)pk1 * HKV + h0_ + 1) * (PG * D) + off) : "memory");
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                           :: "r"(sm32(v1s + c * 16)), "l"(pool + ((long long)pv1 * HKV + h0_ + 1) * (PG * D) + off) : "memory");
            } else {
              if (key < pasth || key >= Lh) *reinterpret_cast<uint4*>(sk1 + swz8(krow, chunk)) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(v1s + c * 16) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
          asm volatile("cp.async.commit_group;" ::: "memory");
        }
#endif
        {
          u8* sv = smem + SV_OFF + pp * KEYS * 128;
          const u8* vst = smem + VST0_OFF;
          mbar_wait0(sm32(smem + VSTBAR_(0)));
#pragma unroll
          for (int i = 0; i < 5; ++i) {
            const int c = ptid + 256 * i, vrow = c >> 2, part = c & 3, key = kp0 + vrow;
            if (c >= KEYS * 4) continue;
            const uint4 v = (key >= pasth && key < Lh)
                ? *reinterpret_cast<const uint4*>(vst + (key - pasth) * 64 + 16 * part)
                : vr[i];
            uint4 a, b;
            a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
            b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
            *reinterpret_cast<uint4*>(sv + swz(vrow, 2 * part)) = a;
            *reinterpret_cast<uint4*>(sv + swz(vrow, 2 * part + 1)) = b;
          }
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // V is ready for the chunk P.V steps
        }
      } else {
        asm volatile("cp.async.wait_all;" ::: "memory");  // this thread's head-1 K / V chunks have landed
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // K1 is ready for QK
        tc_fence_before();
        asm volatile("bar.arrive 7, 640;" ::: "memory");  // head 1: cached K and the mask are ready; prep may issue QK 1
        if (tid == 0) TS(6);
#if !defined(O2_PREP_V1) && !defined(O2_EARLYV1)
        {
          // head 1's cached V (V1S: the cache's E4M3 bytes) and step rows -> BF16, the same conversion as head 0's
          u8* sv = smem + SV_OFF + pp * KEYS * 128;
          const u8* vst = smem + VST1_OFF;
          mbar_wait0(sm32(smem + VSTBAR_(1)));
#pragma unroll 1  // (register pressure: no hoisted SMEM loads)
          for (int i = 0; i < 5; ++i) {
            const int c = ptid + 256 * i, vrow = c >> 2, part = c & 3, key = kp0 + vrow;
            if (c >= KEYS * 4) continue;
            const uint4 v = (key >= pasth && key < Lh)
                ? *reinterpret_cast<const uint4*>(vst + (key - pasth) * 64 + 16 * part)
                : *reinterpret_cast<const uint4*>(v1s + c * 16);
            uint4 a, b;
            a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
            b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
            *reinterpret_cast<uint4*>(sv + swz(vrow, 2 * part)) = a;
            *reinterpret_cast<uint4*>(sv + swz(vrow, 2 * part + 1)) = b;
          }
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // V is ready for the chunk P.V steps
          if (tid == 0) TS(7);
        }
#endif
        // ---------------- head 0's merge (row warp_ = token 2 rank_ + warp_ / 8, head warp_ % 8) while QK 1 runs
        if (mrow_t < M) {
          const u32 g2 = *reinterpret_cast<const u32*>(smem + GATE0_OFF + warp_ * 128 + lane_ * 4);
          const float sg0 = bf2f(g2), sg1 = bf2f(g2 >> 16);  // BF16(1 / (1 + exp(-gate)))
          mbar_wait0(sm32(smem + BAR_(0)));
          const float* recv = reinterpret_cast<const float*>(smem + SK0_OFF);
          const int rr = warp_;
          float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
          for (int c = 0; c < CL; ++c) {
            const float* part = c == rank_ ? reinterpret_cast<const float*>(smem + STG0_OFF) + (rank_ * 16 + rr) * ROWF
                                          : recv + (c * 16 + rr) * ROWF;
            den = f_add(den, part[64]);
            const float2 o2 = *reinterpret_cast<const float2*>(part + 2 * lane_);
            add2(n0, n1, o2.x, o2.y);
          }
          const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));
          float s0 = a0, s1 = a1;
          mul2(s0, s1, a0, a1);
          float sq = f_add(s0, s1);
#pragma unroll
          for (int of = 1; of < 32; of <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, of);
          const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
          float r0 = a0, r1 = a1;
          mul2s(r0, r1, inv);
          const u32 nr = bf16x2(r0, r1);
          r0 = bf2f(nr); r1 = bf2f(nr >> 16);
          mul2(r0, r1, sg0, sg1);
          *reinterpret_cast<u32*>(out + (long long)(req_ * M + mrow_t) * out_stride + (h0_ * GQ + mrow_h) * D + 2 * lane_) =
              bf16x2(r0, r1);
          if (warp_ < CL && warp_ != rank_ && lane_ == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        }
        if (tid == 0) TS(8);
      }
      float mrow, lrow;
      mbar_wait0(sm32(smem + MMABAR_(hi) + 8 * pp));
      __syncwarp();
      tc_fence_after();
      if (tid == 0) TS(hi ? 9 : 2);
      mrow = NEG_INF;
#pragma unroll
      for (int c3 = 0; c3 < 3; ++c3) {
        const float mr0 = tm_ld16_redmax(tl + 48 * c3 + 24 * cg);
        const float mr1 = tm_ld8_redmax(tl + 48 * c3 + 24 * cg + 16);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        mrow = fmax3(mrow, mr0, mr1);
      }
      mrow = fmaxf(mrow, __shfl_xor_sync(0xffffffffu, mrow, 16));
      if (hh == 0) mx[row * 4 + pp * 2 + cg] = mrow;
      asm volatile("bar.sync %0, 128;" :: "r"(quadbar) : "memory");
      {
        const float4 m4 = *reinterpret_cast<const float4*>(mx + row * 4);
        mrow = pp ? fmaxf(m4.z, m4.w) : fmaxf(m4.x, m4.y);  // this 288-key partition's row max
      }
      mrow = fmaxf(f_mul(mrow, qk_scale), -1.0e30f);  // m = max(-1e30, max sc)
      if (cg == 0) {
        const float m1 = __shfl_down_sync(0xffffffffu, mrow, 1), m2 = __shfl_down_sync(0xffffffffu, mrow, 2);
        const float m3 = __shfl_down_sync(0xffffffffu, mrow, 3);
        if (lane_ < 16 && (lane_ & 3) == 0) {
          const u32 off = sm32(smem + (hi ? MAXB1_OFF : MAXB0_OFF) + ((2 * rank_ + pp) * 64 + 16 * sp + lane_) * 4);
#pragma unroll
          for (int d = 1; d < CL; ++d) {
            const u32 dc = (rank_ + d) & (CL - 1);
            st_async_u4(mapa(off, dc), mrow, m1, m2, m3, mapa(sm32(smem + MAXBAR_(hi)), dc));
          }
        }
      }
      {
        float l0 = 0.f, l1 = 0.f;
        float v[24];
        tm_ld16(tl + 24 * cg, v); tm_ld8(tl + 24 * cg + 16, v + 16);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int c3 = 0; c3 < 3; ++c3) {
          u32 pk[12];
#pragma unroll
          for (int e = 0; e < 24; e += 2) {
            float a = v[e], b = v[e + 1];
            mul2s(a, b, qk_scale);  // sc = S * qk_scale (-inf outside the window)
            sub2s(a, b, mrow);
            const float p0 = t_ex2(a), p1 = t_ex2(b);
            add2(l0, l1, p0, p1);
            pk[e >> 1] = bf16x2(p0, p1);
          }
          tm_st8(tl + 144 + 24 * c3 + 12 * cg, pk); tm_st4(tl + 144 + 24 * c3 + 12 * cg + 8, pk + 8);
          if (c3 < 2) {
            tm_ld16(tl + 48 * (c3 + 1) + 24 * cg, v); tm_ld8(tl + 48 * (c3 + 1) + 24 * cg + 16, v + 16);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
          }
          asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
          tc_fence_before();
          mbar_arrive(sm32(smem + CHUNK_(hi) + 8 * (3 * pp + c3)));
        }
        lrow = f_add(l0, l1);
      }
      if (tid == 0) TS(hi ? 10 : 3);
      lrow = f_add(lrow, __shfl_xor_sync(0xffffffffu, lrow, 16));
      if (hh == 0) lx[row * 4 + pp * 2 + cg] = lrow;
      asm volatile("bar.sync %0, 128;" :: "r"(quadbar) : "memory");  // lx of this row block
      float den, w0, w1;
      {
        const float l0 = f_add(lx[row * 4], lx[row * 4 + 1]), l1 = f_add(lx[row * 4 + 2], lx[row * 4 + 3]);
        const float4 m4 = *reinterpret_cast<const float4*>(mx + row * 4);
        const float mp0 = fmaxf(f_mul(fmaxf(m4.x, m4.y), qk_scale), -1.0e30f);
        const float mp1 = fmaxf(f_mul(fmaxf(m4.z, m4.w), qk_scale), -1.0e30f);
        mbar_wait0(sm32(smem + MAXBAR_(hi)));
        const float* mb8 = reinterpret_cast<const float*>(smem + (hi ? MAXB1_OFF : MAXB0_OFF)) + row;
        float mmax = fmaxf(mp0, mp1);
#pragma unroll
        for (int s = 0; s < NPART; ++s)
          if ((s >> 1) != rank_) mmax = fmaxf(mmax, mb8[s * 64]);
        w0 = l0 > 0.f ? t_ex2(f_sub(mp0, mmax)) : 0.f;
        w1 = l1 > 0.f ? t_ex2(f_sub(mp1, mmax)) : 0.f;
        den = f_add(f_mul(w0, l0), f_mul(w1, l1));
      }
      mbar_wait0(sm32(smem + PVBAR_(hi)));
      mbar_wait0(sm32(smem + PVBAR_(hi) + 8));
      __syncwarp();
      tc_fence_after();
      if (tid == 0) TS(hi ? 11 : 4);
      float o[8];
      {
        const u32 tq = tmem - 256 * pp + ((u32)(32 * sp) << 16) + cg * 32 + pp * 16;
        float oa[8], ob[8], oc[8], od[8];
        tm_ld16x2_8(tq, oa);
        tm_ld16x2_8(tq + (16u << 16), ob);
        tm_ld16x2_8(tq + 256, oc);
        tm_ld16x2_8(tq + 256 + (16u << 16), od);
#ifdef O2_EARLYV1
        if (hi == 0) {
          asm volatile("cp.async.wait_all;" ::: "memory");  // head 1's V1S chunks of this thread have landed
        {
          // (O2_EARLYV1: while head 0's O loads are in flight) head 1's cached V (V1S: the cache's E4M3 bytes) and step rows -> BF16, the same conversion as head 0's
          u8* sv = smem + SV_OFF + pp * KEYS * 128;
          const u8* vst = smem + VST1_OFF;
          mbar_wait0(sm32(smem + VSTBAR_(1)));
#pragma unroll 1  // (register pressure: no hoisted SMEM loads)
          for (int i = 0; i < 5; ++i) {
            const int c = ptid + 256 * i, vrow = c >> 2, part = c & 3, key = kp0 + vrow;
            if (c >= KEYS * 4) continue;
            const uint4 v = (key >= pasth && key < Lh)
                ? *reinterpret_cast<const uint4*>(vst + (key - pasth) * 64 + 16 * part)
                : *reinterpret_cast<const uint4*>(v1s + c * 16);
            uint4 a, b;
            a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
            b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
            *reinterpret_cast<uint4*>(sv + swz(vrow, 2 * part)) = a;
            *reinterpret_cast<uint4*>(sv + swz(vrow, 2 * part + 1)) = b;
          }
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // V is ready for the chunk P.V steps
          if (tid == 0) TS(7);
        }
        }
#endif
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        tc_fence_before();
#ifdef O2_PREP_MASK1
        if (hi == 0) asm volatile("bar.arrive 5, 640;" ::: "memory");  // head 0's O has been read: the prep warps may write mask 1
#endif
#pragma unroll
        for (int d = 0; d < 8; d += 2) {
          float a = f_mul(f_add(oa[d], ob[d]), dequant), b = f_mul(f_add(oa[d + 1], ob[d + 1]), dequant);
          float c = f_mul(f_add(oc[d], od[d]), dequant), e = f_mul(f_add(oc[d + 1], od[d + 1]), dequant);
          mul2s(a, b, w0);
          mul2s(c, e, w1);
          add2(a, b, c, e);
          o[d] = a; o[d + 1] = b;
        }
      }
      // shares: head 0 on STG0, head 1 on the V buffer (dead after its P.V); remote row blocks to their owner's K buffer of the head
      const int stg_off = hi ? SV_OFF : STG0_OFF;
      {
        float* stg = reinterpret_cast<float*>(smem + stg_off) + row * ROWF;
        *reinterpret_cast<float4*>(stg + cb) = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(stg + cb + 4) = make_float4(o[4], o[5], o[6], o[7]);
        if (pp == 0 && cg == 0 && hh == 0) *reinterpret_cast<float4*>(stg + 64) = make_float4(den, 0.f, 0.f, 0.f);
      }
      if (sp != rank_ && 2 * sp < M) {  // warp_-uniform
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the staged rows are read by the bulk copy
        asm volatile("bar.sync %0, 128;" :: "r"(quadbar) : "memory");  // row block sp is staged
        if (pp == 0 && cg == 0 && lane_ == 0) {
          mbar_wait0(sm32(smem + KFREE_(hi)));  // the peers' K buffers of this head are free
          const u32 src = sm32(smem + stg_off + 16 * sp * ROWF * 4);
          const u32 dst = mapa(sm32(smem + (hi ? SK1_OFF : SK0_OFF) + rank_ * 16 * ROWF * 4), sp);
          const u32 mb = mapa(sm32(smem + BAR_(hi)), sp);
          asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(dst), "r"(src), "r"(16 * ROWF * 4), "r"(mb) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
      }
      asm volatile("bar.sync 6, 640;" ::: "memory");  // both partitions done with TMEM (O read) and staged; gate in SMEM
      if (tid == 0) TS(hi ? 12 : 5);
      (void)hcur;
    }
    if (warp == 15) {
      tc_fence_after();
      const u32 tmemd = *reinterpret_cast<volatile u32*>(smem + TMEM_OFF);
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmemd), "r"(512) : "memory");
    }
    // ---------------- head 1's merge
    u32 cxe, cye, cze;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cxe));
    asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(cye));
    asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(cze));
    const int rank_e = (int)cxe, req_e = (int)cze, h1_e = 2 * (int)cye + 1;
    const int mrow_t = 2 * rank_e + (warp >> 3), mrow_h = warp & 7;
    if (mrow_t < M) {
      const u32 g2 = *reinterpret_cast<const u32*>(smem + GATE1_OFF + warp * 128 + lane * 4);
      const float sg0 = bf2f(g2), sg1 = bf2f(g2 >> 16);  // BF16(1 / (1 + exp(-gate)))
      mbar_wait0(sm32(smem + BAR_(1)));
      const float* recv = reinterpret_cast<const float*>(smem + SK1_OFF);
      const int rr = warp;
      float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
      for (int c = 0; c < CL; ++c) {
        const float* part = c == rank_e ? reinterpret_cast<const float*>(smem + SV_OFF) + (rank_e * 16 + rr) * ROWF
                                      : recv + (c * 16 + rr) * ROWF;
        den = f_add(den, part[64]);
        const float2 o2 = *reinterpret_cast<const float2*>(part + 2 * lane);
        add2(n0, n1, o2.x, o2.y);
      }
      const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));
      float s0 = a0, s1 = a1;
      mul2(s0, s1, a0, a1);
      float sq = f_add(s0, s1);
#pragma unroll
      for (int of = 1; of < 32; of <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, of);
      const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
      float r0 = a0, r1 = a1;
      mul2s(r0, r1, inv);
      const u32 nr = bf16x2(r0, r1);
      r0 = bf2f(nr); r1 = bf2f(nr >> 16);
      mul2(r0, r1, sg0, sg1);
      *reinterpret_cast<u32*>(out + (long long)(req_e * M + mrow_t) * out_stride + (h1_e * GQ + mrow_h) * D + 2 * lane) =
          bf16x2(r0, r1);
      if (warp < CL && warp != rank_e && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    if (tid == 0) { TS(13); TS(14); TSG(26); }
  } else {
    // ======== prep warps
    const int u = tid - NAT;  // 0..127
    const int r = u >> 3, qt = (u >> 1) & 3, j = u & 1;
    const int qtok = 2 * rank + (r >> 3), head = r & 7, t = u >> 3;
    const bool kvw = u < 64;  // warps 16-17
    const int pos_q = qtok < M ? (int)LDP(positions + req * M + qtok) : 0;
    const int pos_k = (kvw && t < M) ? (int)LDP(positions + req * M + t) : 0;
    if (u < 16) {
      const int tt = u >> 1, kv = u & 1, pos = past + tt, page = pos >> 5;
      int pid = -1;
      if (tt < M && page >= fp_cta && page < fp_cta + PPC * PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * tt + kv] = pid;
    }
    float4 cq = make_float4(0.f, 0.f, 0.f, 0.f), sq = cq, ck = cq, sk4 = cq;
    if (rope) {
      const float* rq = cos_sin + (long long)pos_q * 64 + qt * 8 + 4 * j;
      cq = LDP(reinterpret_cast<const float4*>(rq)); sq = LDP(reinterpret_cast<const float4*>(rq + 32));
      if (kvw) {
        const float* rk = cos_sin + (long long)pos_k * 64 + qt * 8 + 4 * j;
        ck = LDP(reinterpret_cast<const float4*>(rk)); sk4 = LDP(reinterpret_cast<const float4*>(rk + 32));
      }
    }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    const int gmt = 2 * rank + (u >> 6);
    // both heads' projection rows (head 1's prefetched with head 0's)
    uint4 gvh[2], qvh[2], kvh[2], vvh[2];
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int h = hi ? h1 : h0;
      gvh[hi] = make_uint4(0u, 0u, 0u, 0u);
      if (gmt < M)
        gvh[hi] = *reinterpret_cast<const uint4*>(gate + (long long)(req * M + gmt) * gate_tok_stride +
                                                  (long long)(h * GQ + ((u >> 3) & 7)) * gate_head_stride + 8 * (u & 7));
      qvh[hi] = make_uint4(0u, 0u, 0u, 0u); kvh[hi] = qvh[hi]; vvh[hi] = qvh[hi];
      if (qtok < M) qvh[hi] = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + qtok) * qkv_stride + (long long)(h * GQ + head) * q_stride + qt * 16 + 8 * j);
      if (kvw && t < M) {
        kvh[hi] = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride + k_col0 + h * D + qt * 16 + 8 * j);
        vvh[hi] = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride + v_col0 + h * D + qt * 16 + 8 * j);
      }
    }
    asm volatile("bar.sync 4, 128;" ::: "memory");  // wpid
    const bool kvwork = wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0;  // this CTA's pages hold step keys
    if (kvw && !kvwork) { mbar_arrive(sm32(smem + VSTBAR_(0))); mbar_arrive(sm32(smem + VSTBAR_(1))); }  // (no step rows here)
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer's Q mbarriers are armed
    const int ipp = warp - 16;
    const int pipp = ipp >> 1, ih = ipp & 1;
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int h = hi ? h1 : h0;
      if (u == 0 && hi) TS(16);
      const uint4 gv4 = gvh[hi], qv = qvh[hi], kv4 = kvh[hi], vv4 = vvh[hi];
      if (qtok < M) {
        float x[8], y[8];
        unpack8(qv, x);
        prep8c(x, y, prep_eps, q_scale, cq, sq, rope);
        u32 q8[2];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const u32 ab = bf16x2(f_mul(y[2 * p], sb), f_mul(y[2 * p + 1], sb));
          const u32 e = bf16x2_e4m3x2(ab);
          if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
        }
        const u32 p0 = __shfl_down_sync(0xffffffffu, q8[0], 1), p1 = __shfl_down_sync(0xffffffffu, q8[1], 1);
        const u32 qbar = sm32(smem + QBAR_(hi));
        const u32 dst = sm32(smem + (hi ? SQ1_OFF : SQ0_OFF) + swz8(qtok * 8 + head, qt));
        if (j == 0) {
#pragma unroll
          for (int c = 0; c < CL; ++c) st_async_q4(mapa(dst, c), q8[0], q8[1], p0, p1, mapa(qbar, c));
        }
      }
      int pidv = -1;
      if (kvw && kvwork) {
        const int pidk = t < M ? wpid[2 * t] : -1;
        pidv = t < M ? wpid[2 * t + 1] : -1;
        float x[8], y[8];
        unpack8(kv4, x);
        prep8c(x, y, prep_eps, 1.0f, ck, sk4, rope);  // keys
        const int pos = past + t, krow = pos - key0;
        u32 ke[2], ve[2];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const u32 ab = bf16x2(f_mul(y[2 * p], sb), f_mul(y[2 * p + 1], sb));
          const u32 e = bf16x2_e4m3x2(ab);
          if (p & 1) ke[p >> 1] |= e << 16; else ke[p >> 1] = e;
        }
        unpack8(vv4, x);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const u32 ab = bf16x2(f_mul(x[2 * p], sb), f_mul(x[2 * p + 1], sb));
          const u32 e = bf16x2_e4m3x2(ab);
          if (p & 1) ve[p >> 1] |= e << 16; else ve[p >> 1] = e;
        }
        if (pidk >= 0)
          *reinterpret_cast<uint2*>(pool + ((long long)pidk * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16 + 8 * j) = make_uint2(ke[0], ke[1]);
        if (pidv >= 0)
          *reinterpret_cast<uint2*>(pool + ((long long)pidv * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16 + 8 * j) = make_uint2(ve[0], ve[1]);
        if (pidv >= 0) *reinterpret_cast<uint2*>(smem + (hi ? VST1_OFF : VST0_OFF) + t * 64 + qt * 16 + 8 * j) = make_uint2(ve[0], ve[1]);
        mbar_arrive(sm32(smem + VSTBAR_(hi)));  // the step's V row is in the stash
        if (pidk >= 0) *reinterpret_cast<uint2*>(smem + (hi ? SK1_OFF : SK0_OFF) + swz8(krow, qt) + 8 * j) = make_uint2(ke[0], ke[1]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      }
#ifdef O2_PREP_MASK1
      if (hi) {
        // head 1's window mask into TMEM (the same values T writes: 0 inside [jlo, jhi], -inf outside), prep warp q -> TMEM lanes
        // 32 q .. 32 q + 31 of both partitions; TMEM lane 32 q + l = row 16 q + l % 16, key half l / 16; column c = key kp0 + 144 half + c
        asm volatile("bar.sync 5, 640;" ::: "memory");  // every attention thread has read head 0's O
        tc_fence_after();
        const int qm = warp - 16;
        const u32 tb = *reinterpret_cast<volatile u32*>(smem + TMEM_OFF) + ((u32)(32 * qm) << 16);
        const int rowm = 16 * qm + (lane & 15), tkm = rowm >> 3, hhm = lane >> 4;
        const int qpm = past + tkm;
        const int jlom = max(lo, qpm - WINDOW + 1), jhim = tkm < M ? qpm : -1;
#pragma unroll 1
        for (int ppm = 0; ppm < PPC; ++ppm) {
          const int kbm = key0 + ppm * KEYS + hhm * 144;
#pragma unroll 1
          for (int c9 = 0; c9 < 9; ++c9) {
            const int kc = kbm + 16 * c9;
            u32 mv[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) mv[e] = ((unsigned)(kc + e - jlom) > (unsigned)(jhim - jlom)) ? 0xff800000u : 0u;
            tm_st16(tb + 256 * ppm + 16 * c9, mv);
          }
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
      }
#endif
      tc_fence_before();
      asm volatile("bar.sync 7, 640;" ::: "memory");
      if (ipp < 2 && lane == 0) {
        tc_fence_after();
        mbar_wait0(sm32(smem + QBAR_(hi)));
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        const u32 tmem0 = *reinterpret_cast<volatile u32*>(smem + TMEM_OFF) + 256 * ipp;
        const u32 idesc = (1u << 4) | ((144u >> 3) << 17) | ((64u >> 4) << 24);
        const u32 sk0 = sm32(smem + (hi ? SK1_OFF : SK0_OFF) + ipp * KEYS * 64);
        const u32 sqb = sm32(smem + (hi ? SQ1_OFF : SQ0_OFF));
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks)
            umma_f8(tmem0 + ((u32)(16 * h2) << 16), sw64_desc(sqb + 32 * ks),
                    sw64_desc(sk0 + h2 * 144 * 64 + 32 * ks), idesc, 1);
        }
        umma_commit(sm32(smem + MMABAR_(hi) + 8 * ipp));
        if (u == 0) TS(hi ? 17 : 15);
      }
      {
        float gx[8];
        unpack8(gv4, gx);
        u32 sgp[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float s0 = 1.f / (1.f + __expf(-gx[2 * p])), s1 = 1.f / (1.f + __expf(-gx[2 * p + 1]));
          sgp[p] = bf16x2(s0, s1);
        }
        *reinterpret_cast<uint4*>(smem + (hi ? GATE1_OFF : GATE0_OFF) + u * 16) = make_uint4(sgp[0], sgp[1], sgp[2], sgp[3]);
      }
      asm volatile("bar.arrive 6, 640;" ::: "memory");  // the gate sigmoids are in SMEM (read by the merge)
#if defined(O2_PREP_V1) && !defined(O2_EARLYV1)
      if (hi) {
        // (debug O2_PREP_V1, slower; racecheck reports hazards) head 1's cached V (V1S: the KV cache's E4M3 bytes, landed: the attention threads' cp.async.wait_all precedes their arrive
        // on bar 7, passed above) and step rows (VST1) -> BF16 into the V buffer (free: head 0's P.V completed before its O was
        // read, which precedes that arrive), the same conversion instructions as T, while the attention warps run head 0's merge and
        // head 1's softmax; done before head 1's first P.V issue (bar 12 among the prep warps)
        mbar_wait0(sm32(smem + VSTBAR_(1)));
        const u8* vst = smem + VST1_OFF;
#pragma unroll 2
        for (int k = 0; k < 2 * KEYS * 4 / 128; ++k) {
          const int idx = u + 128 * k, ppv = idx / (KEYS * 4), c = idx - ppv * (KEYS * 4);
          const int vrow = c >> 2, part = c & 3, key = key0 + ppv * KEYS + vrow;
          u8* sv = smem + SV_OFF + ppv * KEYS * 128;
          const u8* v1s = smem + V1S_OFF + ppv * KEYS * 64;
          const uint4 v = (key >= past && key < L)
              ? *reinterpret_cast<const uint4*>(vst + (key - past) * 64 + 16 * part)
              : *reinterpret_cast<const uint4*>(v1s + c * 16);
          uint4 a, b;
          a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
          b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
          *reinterpret_cast<uint4*>(sv + swz(vrow, 2 * part)) = a;
          *reinterpret_cast<uint4*>(sv + swz(vrow, 2 * part + 1)) = b;
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // V 1 is ready for the chunk P.V steps
        asm volatile("bar.sync 12, 128;" ::: "memory");  // every prep thread's V 1 rows are converted
        if (u == 0) TS(19);
      }
#endif
      if (u == 64) {
        // (an idle prep thread) both QKs of this head have read its K buffer: it may now receive the peers' shares
        mbar_wait0(sm32(smem + MMABAR_(hi)));
        mbar_wait0(sm32(smem + MMABAR_(hi) + 8));
#pragma unroll
        for (int d = 1; d < CL; ++d)
          asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                       :: "r"(mapa(sm32(smem + KFREE_(hi)), (rank + d) & (CL - 1))) : "memory");
      }
      if (pipp < 2 && lane == 0) {
        const u32 idesc = (1u << 4) | (1u << 7) | (1u << 10) | (1u << 16) | ((64u >> 3) << 17) | ((64u >> 4) << 24);
        const u32 tm = *reinterpret_cast<volatile u32*>(smem + TMEM_OFF) + 256 * pipp;
        const u32 svb = sm32(smem + SV_OFF + pipp * KEYS * 128);
#pragma unroll 1
        for (int c3 = 0; c3 < 3; ++c3) {
          mbar_wait0(sm32(smem + CHUNK_(hi) + 8 * (3 * pipp + c3)));
          tc_fence_after();
#pragma unroll
          for (int s3 = 0; s3 < 3; ++s3) {
            const int s = 3 * c3 + s3;
            umma_bf16_ts(tm + ((u32)(16 * ih) << 16), tm + ((u32)(16 * ih) << 16) + 144 + 8 * s,
                         sw128mn_desc(svb + (ih * 144 + 16 * s) * 128), idesc, s);
          }
        }
        umma_commit(sm32(smem + PVBAR_(hi) + 8 * pipp));
        if (u == 0 && hi) TS(18);
      }
      __syncwarp();
    }
  }
}

#ifdef TSTAMP
extern "C" __global__ void tl_cal(unsigned long long* o, long long n) {
  const unsigned long long g0 = o2_gt(), c0 = o2_clk();
  unsigned long long c = c0;
  while ((long long)(c - c0) < n) c = o2_clk();
  const unsigned long long g1 = o2_gt();
  o[0] = g0; o[1] = c0; o[2] = g1; o[3] = c;
}
#endif
extern "C" __global__ void swa_t5_meta(int* o) { o[0] = SMEM_BYTES; o[1] = NTHR; o[2] = CL; o[3] = PPC; o[4] = NPART; o[5] = HKV * 16 + 2; o[6] = QKV_STRIDE_C; o[7] = OUT_STRIDE_C; }
"""

#: arithmetic statements that must appear verbatim (modulo leading spaces) in both swa_t5_t4.SRC and SRC_O2 (self-test)
O2_SAME_LINES = (
    "mrow = fmaxf(f_mul(mrow, qk_scale), -1.0e30f);  // m = max(-1e30, max sc)",
    "mul2s(a, b, qk_scale);  // sc = S * qk_scale (-inf outside the window)",
    "sub2s(a, b, mrow);",
    "const float p0 = t_ex2(a), p1 = t_ex2(b);",
    "add2(l0, l1, p0, p1);",
    "pk[e >> 1] = bf16x2(p0, p1);",
    "w0 = l0 > 0.f ? t_ex2(f_sub(mp0, mmax)) : 0.f;",
    "w1 = l1 > 0.f ? t_ex2(f_sub(mp1, mmax)) : 0.f;",
    "den = f_add(f_mul(w0, l0), f_mul(w1, l1));",
    "float a = f_mul(f_add(oa[d], ob[d]), dequant), b = f_mul(f_add(oa[d + 1], ob[d + 1]), dequant);",
    "float c = f_mul(f_add(oc[d], od[d]), dequant), e = f_mul(f_add(oc[d + 1], od[d + 1]), dequant);",
    "den = f_add(den, part[64]);",
    "add2(n0, n1, o2.x, o2.y);",
    "const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));",
    "const float inv = f_rsqrt(sq * 0.015625f + gate_eps);",
    "mul2(r0, r1, sg0, sg1);",
    "a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);",
    "prep8c(x, y, prep_eps, q_scale, cq, sq, rope);",
    "prep8c(x, y, prep_eps, 1.0f, ck, sk4, rope);  // keys",
    "const u32 ab = bf16x2(f_mul(y[2 * p], sb), f_mul(y[2 * p + 1], sb));",
    "const u32 ab = bf16x2(f_mul(x[2 * p], sb), f_mul(x[2 * p + 1], sb));",
    "const float s0 = 1.f / (1.f + __expf(-gx[2 * p])), s1 = 1.f / (1.f + __expf(-gx[2 * p + 1]));",
    "const u32 idesc = (1u << 4) | ((144u >> 3) << 17) | ((64u >> 4) << 24);",
    "const u32 idesc = (1u << 4) | (1u << 7) | (1u << 10) | (1u << 16) | ((64u >> 3) << 17) | ((64u >> 4) << 24);",
    "sw128mn_desc(svb + (ih * 144 + 16 * s) * 128), idesc, s);",
    "for (int e = 0; e < 24; ++e) mv[e] = ((unsigned)(kc + e - jlo) > (unsigned)(jhi - jlo)) ? 0xff800000u : 0u;",
)


def derive_o2_source(t4_src: str) -> str:
    i0, i1 = t4_src.find(_SMEM_OLD_START), t4_src.find(_SMEM_OLD_END)
    k0 = t4_src.find(_KERNEL_START)
    if min(i0, i1, k0) < 0 or not (i0 < i1 < k0):
        raise RuntimeError("swa_t5_o2: anchors not found in swa_t5_t4.SRC")
    for a in (_SMEM_OLD_START, _SMEM_OLD_END, _KERNEL_START):
        if t4_src.count(a) != 1:
            raise RuntimeError(f"swa_t5_o2: anchor not unique: {a!r}")
    head = t4_src[:i0]
    nw_old = "#define NWARM (CL * HKV)                               // CTAs of a request sharing its block-table warm-up: 8 / 16\n"
    if head.count(nw_old) != 1:
        raise RuntimeError("swa_t5_o2: NWARM anchor")
    head = head.replace(
        nw_old,
        "#define NWARM (CL * (HKV / 2))                         // CTAs of a request sharing its block-table warm-up\n",
    )
    hdr_old = "// swa_t5_t4 (tp4attn): swa_t5 bddf with the KV heads per rank"
    if head.count(hdr_old) != 1:
        raise RuntimeError("swa_t5_o2: header anchor")
    head = head.replace(
        hdr_old, "// swa_t5_o2 (tp4attn): two KV heads per cluster, overlapped.\n" + hdr_old
    )
    helpers = t4_src[i1 + len(_SMEM_OLD_END) : k0]
    return head + O2_DEFINES + helpers + KBODY


SRC_O2 = derive_o2_source(_t5k.SRC_T4)
SRC_O2_MD5 = "988beccadad393c3d7de8e0986628f63"
SMEM_BYTES = 221664
#: The validated cubins (a different NVRTC build gives other bytes and is refused): HKV -> md5 prefix. The cubin
#: depends on the libnvrtc build the process loads, not only its version: HKV 2 is graded for the pinned
#: nvidia-cuda-nvrtc 13.5.37 (installed by docker/Dockerfile.multi; requirements.txt carries a floor only).
CUBIN_MD5 = {2: "a44c6090"}
#: (device index, hkv) -> (function, module, regs, local bytes, max active clusters, hkv, cubin md5 prefix)
_FN = {}


def compiled(device_index: int, hkv: int) -> bool:
    return (device_index, hkv) in _FN


def o2_function(device: torch.device, hkv: int):
    """The compiled O2 build at ``hkv`` (2: TEP8) on ``device``; None inside a CUDA-graph capture before the first eager call."""
    if hkv not in CUBIN_MD5:
        raise ValueError(f"swa_t5 O2: hkv must be 2, got {hkv}")
    index = device.index if device.index is not None else torch.cuda.current_device()
    fn = _FN.get((index, hkv))
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        return None
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    if tuple(torch.cuda.get_device_capability(index)) != (10, 7):
        raise RuntimeError("swa_t5 O2 is built for sm_107a only")
    if hashlib.md5(SRC_O2.encode(), usedforsecurity=False).hexdigest() != SRC_O2_MD5:
        raise RuntimeError("swa_t5 O2: source md5 mismatch")
    check = _t5k._check
    prog = check(nvrtc.nvrtcCreateProgram(SRC_O2.encode(), b"swa_t5_t4.cu", 0, [], []))
    opts = [
        f"--gpu-architecture={_t5k.ARCH}".encode(),
        b"-std=c++17",
        b"-default-device",
        f"-DHKV={hkv}".encode(),
    ]
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    n = check(nvrtc.nvrtcGetProgramLogSize(prog))
    lg = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, lg)
    if int(r[0]) != 0:
        raise RuntimeError("swa_t5 O2 NVRTC compile failed:\n" + lg.decode(errors="replace"))
    n = check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * n
    check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    md5 = hashlib.md5(cubin, usedforsecurity=False).hexdigest()[:8]
    if md5 != CUBIN_MD5[hkv]:
        raise RuntimeError(
            f"swa_t5 O2: HKV {hkv} cubin md5 {md5} is not the graded {CUBIN_MD5[hkv]}"
        )
    with torch.cuda.device(index):
        mod = check(cu.cuModuleLoadData(cubin))
        f = check(cu.cuModuleGetFunction(mod, KERNEL.encode()))
        check(
            cu.cuFuncSetAttribute(
                f,
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                SMEM_BYTES,
            )
        )
    regs = int(check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f)))
    lmem = int(
        check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f))
    )
    bps = int(check(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, NTHR, SMEM_BYTES)))
    if bps != 1:
        raise RuntimeError(f"swa_t5 O2: {bps} CTAs per SM at {SMEM_BYTES} B SMEM (needs exactly 1)")
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = CLUSTER, hkv // 2, 32
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = NTHR, 1, 1
    cfg.sharedMemBytes = SMEM_BYTES
    a1 = cu.CUlaunchAttribute()
    a1.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    a1.value.clusterDim.x, a1.value.clusterDim.y, a1.value.clusterDim.z = CLUSTER, 1, 1
    cfg.attrs = [a1]
    cfg.numAttrs = 1
    clusters = int(check(cu.cuOccupancyMaxActiveClusters(f, cfg)))
    _FN[(index, hkv)] = (f, mod, regs, lmem, clusters, hkv, md5)
    _t5k._log(
        f"[musespark_open] swa_block swa_t5 O2: HKV {hkv} compiled for {_t5k.ARCH} on device {index} (regs {regs}, local "
        f"{lmem} B, smem {SMEM_BYTES} B, cluster {CLUSTER}, {NTHR} threads, {clusters} co-resident clusters = one wave to "
        f"{clusters // (hkv // 2)} requests; cubin {md5})"
    )
    return _FN[(index, hkv)]


def launch(
    fn,
    qkv,
    kv_pool,
    bt,
    seq_lens,
    kv_scale,
    cos_sin,
    positions,
    prep_eps,
    q_scale,
    gate,
    gate_eps,
    out,
    enable_pdl,
):
    """O2 on the current stream (graph capturable): swa_t5's argument list at the build's HKV, grid (4, HKV / 2, requests)."""
    from cuda.bindings import driver as cu

    hkv = fn[5]
    hq = GQ * hkv
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = CLUSTER, hkv // 2, seq_lens.numel()
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = NTHR, 1, 1
    cfg.sharedMemBytes = SMEM_BYTES
    cfg.hStream = cu.CUstream(torch.cuda.current_stream(qkv.device).cuda_stream)
    a1 = cu.CUlaunchAttribute()
    a1.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    a1.value.clusterDim.x, a1.value.clusterDim.y, a1.value.clusterDim.z = CLUSTER, 1, 1
    attrs = [a1]
    if enable_pdl:
        a2 = cu.CUlaunchAttribute()
        a2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a2.value.programmaticStreamSerializationAllowed = 1
        attrs.append(a2)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    args = (
        qkv.data_ptr(),
        qkv.stride(0),
        kv_pool.data_ptr(),
        bt.data_ptr(),
        bt.stride(0),
        bt.stride(1),
        seq_lens.data_ptr(),
        kv_scale.data_ptr(),
        cos_sin.data_ptr(),
        positions.data_ptr(),
        float(prep_eps),
        float(q_scale),
        math.log2(math.e) / 8.0,
        out.data_ptr(),
        out.stride(0),
        gate.data_ptr(),
        gate.stride(0),
        gate.stride(1),
        float(gate_eps),
        ROWS,
        2 * HEAD_DIM,
        2 * hq * HEAD_DIM,
        2 * hq * HEAD_DIM + hkv * HEAD_DIM,
        1,
        int(bool(enable_pdl)),
        0,
    )
    _t5k._check(cu.cuLaunchKernelEx(cfg, fn[0], (args, _t5k._TYPES), 0))
    return out


__all__ = ["CUBIN_MD5", "SRC_O2", "SRC_O2_MD5", "compiled", "launch", "o2_function"]
