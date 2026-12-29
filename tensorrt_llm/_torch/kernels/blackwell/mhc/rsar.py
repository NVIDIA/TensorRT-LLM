# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501  (long lines in the kernel source below)
"""SM107 5-CTA NVRTC MoE-finalize MNNVL one-shot Lamport all-reduce + mHC boundary of the TP16 decode; it
reads earlier grids' outputs before its PDL wait, so its primary must release dependents only after its own wait.
SM103 runs it on the six-row workspaces (``MnnvlLamportAllReduce.enable_sm103_six_rows``) and waits before it reads
any input, except in its `early_routes` form behind a captured CuTe FC2, which releases it after its own wait. The
16-rank form of that schedule (`early_poll`) also reads the ring flags before its wait, issues its first peer reads
before it clears the previous epoch, re-reads each incomplete vector within the scan, and keeps at most 176 registers
per thread."""

from __future__ import annotations

import ctypes
import functools
import os
import threading
from typing import Dict, Tuple

import torch

from tensorrt_llm._utils import get_sm_version

from ..arch_source import arch_source

#: 5 CTAs per token row (one cluster)
K_CTAS = 5
#: the most token rows one launch takes (the routing tables' decode rows)
MAX_ROWS = 12
HIDDEN = 5120


@functools.lru_cache(maxsize=1)
def _cuda_home() -> str:
    return os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"


# SM103 compiles its `//@sm103` lines (no hand-over warp), other GPUs the rest (`arch_source`).
_KERNEL_SRC = r"""
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

#define K_HIDDEN 5120
#define K_VECS 640
#define K_BLK (K_VECS / K_CTAS)
#define K_WARPS (K_BLK / 32)
//@sm103
// 16 ranks: 3 CTAs per SM (a 170-register cap) for the 16 slices in flight at once (R16_INFLIGHT).
#define K_LB_MIN ((NRANKS == 16) ? 3 : ((K_CTAS == 5) ? 4 : 3))
//@else
// the K_BLK token threads and the hand-over warp
#define K_THREADS (K_BLK + 32)
// 16 ranks: 2 CTAs per SM (a 204-register cap) for the 16 slices in flight at once (R16_INFLIGHT).
#define K_LB_MIN ((NRANKS == 16) ? 2 : 3)
//@end
#ifndef R16_INFLIGHT
#define R16_INFLIGHT 16
#endif
#define K_NEG_ZERO 0x80000000u
#ifndef FC2_LAMPORT
#define FC2_LAMPORT 0
#endif
#ifndef LAMPORT_WAIT_FIRST
#define LAMPORT_WAIT_FIRST 1
#endif
#if FC2_LAMPORT && !SCALE_BF16
#error "FC2_LAMPORT reads the routing weights before the dependency wait: BF16 routing weights only"
#endif
// the word a Lamport FC2 buffer holds where FC2 has not written yet (FC2 never writes it)
#define K_FC2_SENT 0xFFFFFFFFu
#define K_TOP_WAIT (USE_PDL && !(FC2_LAMPORT && !LAMPORT_WAIT_FIRST))
#define K_LATE_WAIT (USE_PDL && FC2_LAMPORT && !LAMPORT_WAIT_FIRST)

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void fence_acq_rel_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void fence_mbar_init_cluster() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_wait_aligned() {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t b) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(a), "r"(b) : "memory");
}
// Peers' st.async complete_tx release at cluster scope.
__device__ __forceinline__ void mbar_wait_phase0_cluster(uint32_t a) {
    asm volatile(
        "{\n\t.reg .pred p;\n\tL_%=:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n\t"
        "@!p bra L_%=;\n\t}"
        :: "r"(a) : "memory");
}
__device__ __forceinline__ void st_async_dsmem_f32(
    uint32_t dst_local, uint32_t mbar_local, uint32_t peer, float v) {
    uint32_t rd, rm;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(dst_local), "r"(peer));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rm) : "r"(mbar_local), "r"(peer));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                 :: "r"(rd), "f"(v), "r"(rm) : "memory");
}
__device__ __forceinline__ void bar_arrive_1(int n) {
    asm volatile("bar.arrive 1, %0;" :: "r"(n) : "memory");
}
__device__ __forceinline__ void bar_sync_1(int n) {
    asm volatile("bar.sync 1, %0;" :: "r"(n) : "memory");
}
__device__ __forceinline__ uint64_t evict_last_pol() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint64_t evict_first_pol() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint4 ld_rel_gpu_v4_u32(uint64_t a) {
    uint4 v;
    asm volatile("ld.relaxed.gpu.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory");
    return v;
}
__device__ __forceinline__ uint4 ld_vol_v4_u32(uint64_t a) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory");
    return v;
}
__device__ __forceinline__ void st_u32(uint64_t a, uint32_t v) {
    asm volatile("st.global.b32 [%0], %1;" :: "l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void st_v2_u32(uint64_t a, uint32_t x, uint32_t y) {
    asm volatile("st.global.v2.b32 [%0], {%1,%2};" :: "l"(a), "r"(x), "r"(y) : "memory");
}
__device__ __forceinline__ uint32_t atom_acq_rel_add(uint64_t a, uint32_t v) {
    uint32_t o;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(o) : "l"(a), "r"(v) : "memory");
    return o;
}
__device__ __forceinline__ uint4 ldg_v4_nc(const void* p) {
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ldg_v4_ca_post(const void* p) {
    uint4 v;
    asm("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ldg_v4_l2(const void* p, uint64_t pol) {
    uint4 v;
    asm("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ float4 ldg_f4_ca_post(const float* p) {
    float4 v;
    asm("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ int ld_rel_gpu_s32(const int* p) {
    int v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ float ld_rel_gpu_bf16_scale(const uint8_t* p, int idx) {
    uint16_t v;
    asm volatile("ld.relaxed.gpu.global.b16 %0, [%1];"
                 : "=h"(v) : "l"(reinterpret_cast<const uint16_t*>(p) + idx));
    return __uint_as_float(((uint32_t)v) << 16);
}
__device__ __forceinline__ int ld_ca_s32_post(const int* p) {
    int v;
    asm("ld.global.ca.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ float ld_ca_scale_post(const uint8_t* p, int idx) {
#if SCALE_BF16
    uint16_t v;
    asm("ld.global.ca.u16 %0, [%1];"
        : "=h"(v) : "l"(reinterpret_cast<const uint16_t*>(p) + idx));
    return __uint_as_float(((uint32_t)v) << 16);
#else
    float v;
    asm("ld.global.ca.f32 %0, [%1];"
        : "=f"(v) : "l"(reinterpret_cast<const float*>(p) + idx));
    return v;
#endif
}
__device__ __forceinline__ void stg_v4(uint64_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "l"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void stg_v4_l2(
    uint64_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(a), "r"(x), "r"(y), "r"(z), "r"(w), "l"(pol) : "memory");
}
__device__ __forceinline__ void stg_v4_na(uint64_t a, uint32_t v) {
    asm volatile("st.global.L1::no_allocate.v4.b32 [%0], {%1,%1,%1,%1};"
                 :: "l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void stg_v8_na(uint64_t a, uint32_t v) {
    asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1,%1,%1,%1,%1,%1,%1,%1};"
                 :: "l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t neg0_to_0_fast(uint32_t w) {
    uint32_t r;
    asm("{\n\t.reg .b32 z;\n\tmov.b32 z, 0;\n\tadd.rn.bf16x2 %0, %1, z;\n\t}"
        : "=r"(r) : "r"(w));
    return r;
}
__device__ __forceinline__ float rsqrt_cute(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void moe_fma_pair_f32x2(uint32_t rw, float wk, float& a0, float& a1) {
    asm("{\n\t.reg .b32 rl, rh;\n\t.reg .b64 vr, vw, va, vd;\n\t"
        "shl.b32 rl, %2, 16; and.b32 rh, %2, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vw, {%3, %3}; mov.b64 va, {%0, %1};\n\t"
        "fma.rn.f32x2 vd, vr, vw, va;\n\t"
        "mov.b64 {%0, %1}, vd;\n\t}"
        : "+f"(a0), "+f"(a1) : "r"(rw), "f"(wk));
}
__device__ __forceinline__ void acc_fc2_row_f32x2(uint4 rv, float wk, float sum_lo[4], float sum_hi[4]) {
    moe_fma_pair_f32x2(rv.x, wk, sum_lo[0], sum_hi[0]);
    moe_fma_pair_f32x2(rv.y, wk, sum_lo[1], sum_hi[1]);
    moe_fma_pair_f32x2(rv.z, wk, sum_lo[2], sum_hi[2]);
    moe_fma_pair_f32x2(rv.w, wk, sum_lo[3], sum_hi[3]);
}
__device__ __forceinline__ uint32_t moe_add_shared_pack_f32x2(uint32_t sw, float a0, float a1) {
    uint32_t out;
#if ROUND_ROUTED
    asm("{\n\t.reg .b32 sl, sh, rl, rh, rw;\n\t.reg .b64 vs, va, vd;\n\t.reg .f32 fl, fh;\n\t"
        "shl.b32 sl, %1, 16; and.b32 sh, %1, 0xffff0000; mov.b64 vs, {sl, sh};\n\t"
        "cvt.rn.bf16x2.f32 rw, %3, %2;\n\t"
        "shl.b32 rl, rw, 16; and.b32 rh, rw, 0xffff0000; mov.b64 va, {rl, rh};\n\t"
        "add.rn.f32x2 vd, va, vs;\n\t"
        "mov.b64 {fl, fh}, vd; cvt.rn.bf16x2.f32 %0, fh, fl;\n\t}"
        : "=r"(out) : "r"(sw), "f"(a0), "f"(a1));
#else
    asm("{\n\t.reg .b32 sl, sh;\n\t.reg .b64 vs, va, vd;\n\t.reg .f32 fl, fh;\n\t"
        "shl.b32 sl, %1, 16; and.b32 sh, %1, 0xffff0000; mov.b64 vs, {sl, sh};\n\t"
        "mov.b64 va, {%2, %3};\n\t"
        "add.rn.f32x2 vd, va, vs;\n\t"
        "mov.b64 {fl, fh}, vd; cvt.rn.bf16x2.f32 %0, fh, fl;\n\t}"
        : "=r"(out) : "r"(sw), "f"(a0), "f"(a1));
#endif
    return out;
}
#if NRANKS == 8
__device__ __forceinline__ uint32_t add_rank8_f32x2(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7) {
    uint32_t out;
    asm("{\n\t.reg .b32 rl, rh;\n\t.reg .b64 acc, vr;\n\t.reg .f32 fl, fh;\n\t"
        "shl.b32 rl, %1, 16; and.b32 rh, %1, 0xffff0000; mov.b64 acc, {rl, rh};\n\t"
        "shl.b32 rl, %2, 16; and.b32 rh, %2, 0xffff0000; mov.b64 vr, {rl, rh}; add.rn.f32x2 acc, acc, vr;\n\t"
        "shl.b32 rl, %3, 16; and.b32 rh, %3, 0xffff0000; mov.b64 vr, {rl, rh}; add.rn.f32x2 acc, acc, vr;\n\t"
        "shl.b32 rl, %4, 16; and.b32 rh, %4, 0xffff0000; mov.b64 vr, {rl, rh}; add.rn.f32x2 acc, acc, vr;\n\t"
        "shl.b32 rl, %5, 16; and.b32 rh, %5, 0xffff0000; mov.b64 vr, {rl, rh}; add.rn.f32x2 acc, acc, vr;\n\t"
        "shl.b32 rl, %6, 16; and.b32 rh, %6, 0xffff0000; mov.b64 vr, {rl, rh}; add.rn.f32x2 acc, acc, vr;\n\t"
        "shl.b32 rl, %7, 16; and.b32 rh, %7, 0xffff0000; mov.b64 vr, {rl, rh}; add.rn.f32x2 acc, acc, vr;\n\t"
        "shl.b32 rl, %8, 16; and.b32 rh, %8, 0xffff0000; mov.b64 vr, {rl, rh}; add.rn.f32x2 acc, acc, vr;\n\t"
        "mov.b64 {fl, fh}, acc; cvt.rn.bf16x2.f32 %0, fh, fl;\n\t}"
        : "=r"(out)
        : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(w4), "r"(w5), "r"(w6), "r"(w7));
    return out;
}
__device__ __forceinline__ uint32_t any_neg0_32(
    uint32_t w0,  uint32_t w1,  uint32_t w2,  uint32_t w3,  uint32_t w4,  uint32_t w5,  uint32_t w6,  uint32_t w7,
    uint32_t w8,  uint32_t w9,  uint32_t w10, uint32_t w11, uint32_t w12, uint32_t w13, uint32_t w14, uint32_t w15,
    uint32_t w16, uint32_t w17, uint32_t w18, uint32_t w19, uint32_t w20, uint32_t w21, uint32_t w22, uint32_t w23,
    uint32_t w24, uint32_t w25, uint32_t w26, uint32_t w27, uint32_t w28, uint32_t w29, uint32_t w30, uint32_t w31) {
    uint32_t res;
    asm("{\n\t.reg .pred p0, p1, p2, p3, p4, p5, pt;\n\t"
        "setp.eq.u32 p0, %1, 0x80000000;\n\tsetp.eq.u32 p1, %2, 0x80000000;\n\t"
        "setp.eq.u32 p2, %3, 0x80000000;\n\tsetp.eq.u32 p3, %4, 0x80000000;\n\t"
        "setp.eq.u32 p4, %5, 0x80000000;\n\tsetp.eq.u32 p5, %6, 0x80000000;\n\t"
        "setp.eq.u32 pt, %7, 0x80000000; or.pred p0, p0, pt;\n\tsetp.eq.u32 pt, %8, 0x80000000; or.pred p1, p1, pt;\n\t"
        "setp.eq.u32 pt, %9, 0x80000000; or.pred p2, p2, pt;\n\tsetp.eq.u32 pt, %10, 0x80000000; or.pred p3, p3, pt;\n\t"
        "setp.eq.u32 pt, %11, 0x80000000; or.pred p4, p4, pt;\n\tsetp.eq.u32 pt, %12, 0x80000000; or.pred p5, p5, pt;\n\t"
        "setp.eq.u32 pt, %13, 0x80000000; or.pred p0, p0, pt;\n\tsetp.eq.u32 pt, %14, 0x80000000; or.pred p1, p1, pt;\n\t"
        "setp.eq.u32 pt, %15, 0x80000000; or.pred p2, p2, pt;\n\tsetp.eq.u32 pt, %16, 0x80000000; or.pred p3, p3, pt;\n\t"
        "setp.eq.u32 pt, %17, 0x80000000; or.pred p4, p4, pt;\n\tsetp.eq.u32 pt, %18, 0x80000000; or.pred p5, p5, pt;\n\t"
        "setp.eq.u32 pt, %19, 0x80000000; or.pred p0, p0, pt;\n\tsetp.eq.u32 pt, %20, 0x80000000; or.pred p1, p1, pt;\n\t"
        "setp.eq.u32 pt, %21, 0x80000000; or.pred p2, p2, pt;\n\tsetp.eq.u32 pt, %22, 0x80000000; or.pred p3, p3, pt;\n\t"
        "setp.eq.u32 pt, %23, 0x80000000; or.pred p4, p4, pt;\n\tsetp.eq.u32 pt, %24, 0x80000000; or.pred p5, p5, pt;\n\t"
        "setp.eq.u32 pt, %25, 0x80000000; or.pred p0, p0, pt;\n\tsetp.eq.u32 pt, %26, 0x80000000; or.pred p1, p1, pt;\n\t"
        "setp.eq.u32 pt, %27, 0x80000000; or.pred p2, p2, pt;\n\tsetp.eq.u32 pt, %28, 0x80000000; or.pred p3, p3, pt;\n\t"
        "setp.eq.u32 pt, %29, 0x80000000; or.pred p4, p4, pt;\n\tsetp.eq.u32 pt, %30, 0x80000000; or.pred p5, p5, pt;\n\t"
        "setp.eq.u32 pt, %31, 0x80000000; or.pred p0, p0, pt;\n\tsetp.eq.u32 pt, %32, 0x80000000; or.pred p1, p1, pt;\n\t"
        "or.pred p0, p0, p1;\n\tor.pred p2, p2, p3;\n\tor.pred p4, p4, p5;\n\t"
        "or.pred p0, p0, p2;\n\tor.pred p0, p0, p4;\n\tselp.b32 %0, 1, 0, p0;\n\t}"
        : "=r"(res)
        : "r"(w0),  "r"(w1),  "r"(w2),  "r"(w3),  "r"(w4),  "r"(w5),  "r"(w6),  "r"(w7),
          "r"(w8),  "r"(w9),  "r"(w10), "r"(w11), "r"(w12), "r"(w13), "r"(w14), "r"(w15),
          "r"(w16), "r"(w17), "r"(w18), "r"(w19), "r"(w20), "r"(w21), "r"(w22), "r"(w23),
          "r"(w24), "r"(w25), "r"(w26), "r"(w27), "r"(w28), "r"(w29), "r"(w30), "r"(w31));
    return res;
}
#elif NRANKS == 4
__device__ __forceinline__ uint32_t add_rank4_f32x2(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    uint32_t out;
    asm("{\n\t.reg .b32 rl, rh;\n\t.reg .b64 acc, vr;\n\t.reg .f32 fl, fh;\n\t"
        "shl.b32 rl, %1, 16; and.b32 rh, %1, 0xffff0000; mov.b64 acc, {rl, rh};\n\t"
        "shl.b32 rl, %2, 16; and.b32 rh, %2, 0xffff0000; mov.b64 vr, {rl, rh}; add.rn.f32x2 acc, acc, vr;\n\t"
        "shl.b32 rl, %3, 16; and.b32 rh, %3, 0xffff0000; mov.b64 vr, {rl, rh}; add.rn.f32x2 acc, acc, vr;\n\t"
        "shl.b32 rl, %4, 16; and.b32 rh, %4, 0xffff0000; mov.b64 vr, {rl, rh}; add.rn.f32x2 acc, acc, vr;\n\t"
        "mov.b64 {fl, fh}, acc; cvt.rn.bf16x2.f32 %0, fh, fl;\n\t}"
        : "=r"(out) : "r"(w0), "r"(w1), "r"(w2), "r"(w3));
    return out;
}
#else
__device__ __forceinline__ uint32_t add_rank2_f32x2(uint32_t w0, uint32_t w1) {
    uint32_t out;
    asm("{\n\t.reg .b32 rl, rh;\n\t.reg .b64 acc, vr;\n\t.reg .f32 fl, fh;\n\t"
        "shl.b32 rl, %1, 16; and.b32 rh, %1, 0xffff0000; mov.b64 acc, {rl, rh};\n\t"
        "shl.b32 rl, %2, 16; and.b32 rh, %2, 0xffff0000; mov.b64 vr, {rl, rh}; add.rn.f32x2 acc, acc, vr;\n\t"
        "mov.b64 {fl, fh}, acc; cvt.rn.bf16x2.f32 %0, fh, fl;\n\t}"
        : "=r"(out) : "r"(w0), "r"(w1));
    return out;
}
#endif
__device__ __forceinline__ void post_update_4s_f32x2(
    uint32_t xw, uint32_t r0w, uint32_t r1w, uint32_t r2w, uint32_t r3w,
    float4 p, float4 c0, float4 c1, float4 c2, float4 c3,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
    asm("{\n\t.reg .b32 xl, xh, rl, rh;\n\t.reg .b64 vx, vr, vc, a0, a1, a2, a3;\n\t.reg .f32 fl, fh;\n\t"
        "shl.b32 xl, %4, 16; and.b32 xh, %4, 0xffff0000; mov.b64 vx, {xl, xh};\n\t"
        "mov.b64 vc, {%9, %9};   mul.rn.f32x2 a0, vc, vx;\n\t"
        "mov.b64 vc, {%10, %10}; mul.rn.f32x2 a1, vc, vx;\n\t"
        "mov.b64 vc, {%11, %11}; mul.rn.f32x2 a2, vc, vx;\n\t"
        "mov.b64 vc, {%12, %12}; mul.rn.f32x2 a3, vc, vx;\n\t"
        "shl.b32 rl, %5, 16; and.b32 rh, %5, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vc, {%13, %13}; fma.rn.f32x2 a0, vc, vr, a0;\n\t"
        "mov.b64 vc, {%14, %14}; fma.rn.f32x2 a1, vc, vr, a1;\n\t"
        "mov.b64 vc, {%15, %15}; fma.rn.f32x2 a2, vc, vr, a2;\n\t"
        "mov.b64 vc, {%16, %16}; fma.rn.f32x2 a3, vc, vr, a3;\n\t"
        "shl.b32 rl, %6, 16; and.b32 rh, %6, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vc, {%17, %17}; fma.rn.f32x2 a0, vc, vr, a0;\n\t"
        "mov.b64 vc, {%18, %18}; fma.rn.f32x2 a1, vc, vr, a1;\n\t"
        "mov.b64 vc, {%19, %19}; fma.rn.f32x2 a2, vc, vr, a2;\n\t"
        "mov.b64 vc, {%20, %20}; fma.rn.f32x2 a3, vc, vr, a3;\n\t"
        "shl.b32 rl, %7, 16; and.b32 rh, %7, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vc, {%21, %21}; fma.rn.f32x2 a0, vc, vr, a0;\n\t"
        "mov.b64 vc, {%22, %22}; fma.rn.f32x2 a1, vc, vr, a1;\n\t"
        "mov.b64 vc, {%23, %23}; fma.rn.f32x2 a2, vc, vr, a2;\n\t"
        "mov.b64 vc, {%24, %24}; fma.rn.f32x2 a3, vc, vr, a3;\n\t"
        "shl.b32 rl, %8, 16; and.b32 rh, %8, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vc, {%25, %25}; fma.rn.f32x2 a0, vc, vr, a0;\n\t"
        "mov.b64 vc, {%26, %26}; fma.rn.f32x2 a1, vc, vr, a1;\n\t"
        "mov.b64 vc, {%27, %27}; fma.rn.f32x2 a2, vc, vr, a2;\n\t"
        "mov.b64 vc, {%28, %28}; fma.rn.f32x2 a3, vc, vr, a3;\n\t"
        "mov.b64 {fl, fh}, a0; cvt.rn.bf16x2.f32 %0, fh, fl;\n\t"
        "mov.b64 {fl, fh}, a1; cvt.rn.bf16x2.f32 %1, fh, fl;\n\t"
        "mov.b64 {fl, fh}, a2; cvt.rn.bf16x2.f32 %2, fh, fl;\n\t"
        "mov.b64 {fl, fh}, a3; cvt.rn.bf16x2.f32 %3, fh, fl;\n\t}"
        : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
        : "r"(xw), "r"(r0w), "r"(r1w), "r"(r2w), "r"(r3w),
          "f"(p.x), "f"(p.y), "f"(p.z), "f"(p.w),
          "f"(c0.x), "f"(c0.y), "f"(c0.z), "f"(c0.w),
          "f"(c1.x), "f"(c1.y), "f"(c1.z), "f"(c1.w),
          "f"(c2.x), "f"(c2.y), "f"(c2.z), "f"(c2.w),
          "f"(c3.x), "f"(c3.y), "f"(c3.z), "f"(c3.w));
}
__device__ __forceinline__ uint32_t collapse_pair_f32x2(
    uint32_t r0w, uint32_t r1w, uint32_t r2w, uint32_t r3w,
    float4 pre4, float& sum_sq) {
    uint32_t pw;
    asm("{\n\t.reg .b32 rl, rh, tmp;\n\t.reg .b64 vr, vc, a;\n\t.reg .f32 fl, fh, s;\n\t"
        "shl.b32 rl, %2, 16; and.b32 rh, %2, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vc, {%6, %6}; mul.rn.f32x2 a, vc, vr;\n\t"
        "shl.b32 rl, %3, 16; and.b32 rh, %3, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vc, {%7, %7}; fma.rn.f32x2 a, vc, vr, a;\n\t"
        "shl.b32 rl, %4, 16; and.b32 rh, %4, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vc, {%8, %8}; fma.rn.f32x2 a, vc, vr, a;\n\t"
        "shl.b32 rl, %5, 16; and.b32 rh, %5, 0xffff0000; mov.b64 vr, {rl, rh};\n\t"
        "mov.b64 vc, {%9, %9}; fma.rn.f32x2 a, vc, vr, a;\n\t"
        "mov.b64 {fl, fh}, a; cvt.rn.bf16x2.f32 tmp, fh, fl; mov.b32 %0, tmp;\n\t"
        "shl.b32 rl, tmp, 16; and.b32 rh, tmp, 0xffff0000;\n\t"
        "mov.b32 fl, rl; mov.b32 fh, rh;\n\t"
        "fma.rn.f32 s, fl, fl, %1; fma.rn.f32 %1, fh, fh, s;\n\t}"
        : "=r"(pw), "+f"(sum_sq)
        : "r"(r0w), "r"(r1w), "r"(r2w), "r"(r3w),
          "f"(pre4.x), "f"(pre4.y), "f"(pre4.z), "f"(pre4.w));
    return pw;
}
__device__ __forceinline__ uint32_t norm_out_pair_f32x2(uint32_t liw, uint32_t ww, float rstd) {
    uint32_t out;
    asm("{\n\t.reg .b32 ll, lh, wl, wh;\n\t.reg .b64 vl, vw, vr, vo;\n\t.reg .f32 fl, fh;\n\t"
        "shl.b32 ll, %1, 16; and.b32 lh, %1, 0xffff0000; mov.b64 vl, {ll, lh};\n\t"
        "shl.b32 wl, %2, 16; and.b32 wh, %2, 0xffff0000; mov.b64 vw, {wl, wh};\n\t"
        "mov.b64 vr, {%3, %3};\n\t"
        "mul.rn.f32x2 vo, vl, vr;\n\tmul.rn.f32x2 vo, vo, vw;\n\t"
        "mov.b64 {fl, fh}, vo; cvt.rn.bf16x2.f32 %0, fh, fl;\n\t}"
        : "=r"(out) : "r"(liw), "r"(ww), "f"(rstd));
    return out;
}
__device__ __forceinline__ void do_clear_dirty(
    uint64_t own, uint4 f0, uint4 f1, int64_t idx16, int64_t tot16) {
    const uint32_t dirty = f0.y;
    const uint64_t buf_b = (uint64_t)f0.z;
    const uint32_t ds = f0.w;
    if (ds == 1u) {
        const uint64_t stg = own + (uint64_t)dirty * buf_b;
        const int64_t sbytes = (int64_t)f1.x;
        const int64_t cv8 = sbytes >> 5;
        for (int64_t c = idx16; c < cv8; c += tot16) {
            stg_v8_na(stg + (uint64_t)c * 32ULL, K_NEG_ZERO);
        }
        if ((sbytes & 16LL) && idx16 == 0) {
            stg_v4_na(stg + (uint64_t)cv8 * 32ULL, K_NEG_ZERO);
        }
    } else if (ds > 1u) {
        const uint32_t ss[4] = {f1.x, f1.y, f1.z, f1.w};
#pragma unroll
        for (uint32_t s = 0; s < 4; ++s) {
            if (s < ds) {
                const uint64_t sb = buf_b / (uint64_t)ds;
                const uint64_t stg = own + ((uint64_t)dirty * ds + s) * sb;
                const int64_t cv4 = (int64_t)ss[s] >> 4;
                for (int64_t c = idx16; c < cv4; c += tot16) {
                    stg_v4_na(stg + (uint64_t)c * 16ULL, K_NEG_ZERO);
                }
            }
        }
    }
}

//@sm103
#ifdef RSAR_MAX_REGS
#define RSAR_BOUNDS __maxnreg__(RSAR_MAX_REGS)
#else
#define RSAR_BOUNDS __launch_bounds__(K_BLK, K_LB_MIN)
#endif
extern "C" __global__ RSAR_BOUNDS
//@else
extern "C" __global__ __launch_bounds__(K_THREADS, K_LB_MIN)
//@end
__cluster_dims__(K_CTAS, 1, 1)
void rsar_sm107_kernel(
    const uint8_t* __restrict__ Fc2,
    const uint8_t* __restrict__ Scales,
    const int*     __restrict__ Perm,
    const uint8_t* __restrict__ Shared,
    const uint8_t* __restrict__ Res,
    const float*   __restrict__ Post,
    const float*   __restrict__ Comb,
    const float*   __restrict__ Pre,
    const uint8_t* __restrict__ W,
    uint8_t*       __restrict__ ResOut,
    uint8_t*       __restrict__ Out,
    const int64_t* __restrict__ gTable,
    float norm_eps,
    int M,
    int rank)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = bid / K_CTAS;
    const int me = bid % K_CTAS;
    const int vi = me * K_BLK + tid;
    const int64_t col_b = (int64_t)vi * 16LL;
    const int64_t tok_hb = (int64_t)tok * (K_HIDDEN * 2LL);
    const uint8_t* res_tok = Res + tok_hb * 4LL;
    const uint64_t ro_tok = (uint64_t)ResOut + (uint64_t)(tok_hb * 4LL);

    __shared__ uint64_t s_mbar;
    __shared__ float s_all_red[K_CTAS * K_WARPS];
    const uint32_t mbar_addr = smem_u32(&s_mbar);
    if (tid == 0) {
        mbar_init(mbar_addr, 1u);
        fence_mbar_init_cluster();
    }
    // Split non-blocking cluster arrive at top; cluster wait deferred until DSMEM st.async.
    cluster_arrive_relaxed();

//@sm103
#if K_TOP_WAIT && __CUDA_ARCH__ == 1030 && !EARLY_ROUTES
    // SM103: the FC2 forms in front of this launch do not promise that earlier grids completed; wait first.
    pdl_wait();
#endif
    const uint64_t own = (uint64_t)gTable[0];
    const uint64_t mcast = (uint64_t)gTable[1];
    const uint64_t flags = (uint64_t)gTable[2];
#if EARLY_FLAGS
    // The previous boundary completed before the FC2 released this grid, and only this boundary updates the flags.
    const uint4 f0 = ld_rel_gpu_v4_u32(flags);
    const uint4 f1 = ld_rel_gpu_v4_u32(flags + 16ULL);
#endif
    const int64_t tot16 = (int64_t)M * K_VECS;
    const int64_t idx16 = (int64_t)tok * K_VECS + vi;

    // Loads of immutable norm weight and already-completed residual streams (L2::evict_first), pre-PDL on SM107
    // and with EARLY_ROUTES.
//@else
    const uint64_t own = (uint64_t)gTable[0];
    const uint64_t mcast = (uint64_t)gTable[1];
    const uint64_t flags = (uint64_t)gTable[2];

    if (tid >= K_BLK) {
        // Count the CTA in once its token threads have read the flags; the last CTA advances the ring.
#if K_TOP_WAIT
        pdl_wait();
#endif
        const uint32_t cur = ld_rel_gpu_v4_u32(flags).x;
        bar_sync_1(K_THREADS);
        if (tid == K_BLK) {
            const uint32_t prior = atom_acq_rel_add(flags + 32ULL, 1u);
            if (prior == (uint32_t)(M * K_CTAS - 1)) {
                const uint32_t nxt = (cur == 2u) ? 0u : (cur + 1u);
                st_u32(flags + 12ULL, 1u);
                stg_v4(flags + 16ULL, (uint32_t)(M * K_HIDDEN * NRANKS * 2), 0u, 0u, 0u);
                st_u32(flags + 32ULL, 0u);
                fence_acq_rel_gpu();
                st_v2_u32(flags + 0ULL, nxt, cur);
            }
        }
        return;
    }

    const int64_t tot16 = (int64_t)M * K_VECS;
    const int64_t idx16 = (int64_t)tok * K_VECS + vi;

    // Pre-PDL loads of immutable norm weight and already-completed residual streams (L2::evict_first).
//@end
    const uint4 w_bf = ldg_v4_nc(W + col_b);
    const uint64_t pol_first = evict_first_pol();
    const uint4 r0 = ldg_v4_l2(res_tok + 0LL * (K_HIDDEN * 2LL) + col_b, pol_first);
    const uint4 r1 = ldg_v4_l2(res_tok + 1LL * (K_HIDDEN * 2LL) + col_b, pol_first);
    const uint4 r2 = ldg_v4_l2(res_tok + 2LL * (K_HIDDEN * 2LL) + col_b, pol_first);
    const uint4 r3 = ldg_v4_l2(res_tok + 3LL * (K_HIDDEN * 2LL) + col_b, pol_first);

//@sm103
    // L2-coherent routing loads, pre-PDL on SM107 and with EARLY_ROUTES (the router completes before FC1 and FC2).
//@else
    // Pre-PDL L2-coherent routing loads (identical to live C9 c9_early_route: Router completes before FC1->FC2).
//@end
    const int ik = tok * TOPK;
#if SCALE_BF16
    const int p0 = ld_rel_gpu_s32(Perm + ik + 0); const float w0 = ld_rel_gpu_bf16_scale(Scales, ik + 0);
    const int p1 = ld_rel_gpu_s32(Perm + ik + 1); const float w1 = ld_rel_gpu_bf16_scale(Scales, ik + 1);
    const int p2 = ld_rel_gpu_s32(Perm + ik + 2); const float w2 = ld_rel_gpu_bf16_scale(Scales, ik + 2);
#if TOPK == 6
    const int p3 = ld_rel_gpu_s32(Perm + ik + 3); const float w3 = ld_rel_gpu_bf16_scale(Scales, ik + 3);
    const int p4 = ld_rel_gpu_s32(Perm + ik + 4); const float w4 = ld_rel_gpu_bf16_scale(Scales, ik + 4);
    const int p5 = ld_rel_gpu_s32(Perm + ik + 5); const float w5 = ld_rel_gpu_bf16_scale(Scales, ik + 5);
#endif
#endif

//@sm103
#if K_TOP_WAIT && (__CUDA_ARCH__ != 1030 || EARLY_ROUTES)
    pdl_wait();
#endif
    asm volatile("" : "+l"(Fc2), "+l"(Scales), "+l"(Perm), "+l"(Shared), "+l"(Post), "+l"(Comb), "+l"(Pre) :: "memory");
//@else
#if K_TOP_WAIT
    pdl_wait();
#endif
    asm volatile("" : "+l"(Fc2), "+l"(Scales), "+l"(Perm), "+l"(Shared), "+l"(Post), "+l"(Comb), "+l"(Pre) :: "memory");

    // this launch's ring flags; the hand-over warp counts the CTA in once every token thread has read them
    const uint4 f0 = ld_rel_gpu_v4_u32(flags);
    const uint4 f1 = ld_rel_gpu_v4_u32(flags + 16ULL);
    bar_arrive_1(K_THREADS);
//@end

#if !SCALE_BF16
    const int p0 = ld_ca_s32_post(Perm + ik + 0); const float w0 = ld_ca_scale_post(Scales, ik + 0);
    const int p1 = ld_ca_s32_post(Perm + ik + 1); const float w1 = ld_ca_scale_post(Scales, ik + 1);
    const int p2 = ld_ca_s32_post(Perm + ik + 2); const float w2 = ld_ca_scale_post(Scales, ik + 2);
#if TOPK == 6
    const int p3 = ld_ca_s32_post(Perm + ik + 3); const float w3 = ld_ca_scale_post(Scales, ik + 3);
    const int p4 = ld_ca_s32_post(Perm + ik + 4); const float w4 = ld_ca_scale_post(Scales, ik + 4);
    const int p5 = ld_ca_s32_post(Perm + ik + 5); const float w5 = ld_ca_scale_post(Scales, ik + 5);
#endif
#endif

#if FC2_LAMPORT
    // Poll each 16-byte vector until no word is K_FC2_SENT; non-local slots (p < 0) read nothing.
    uint4 rv0{}, rv1{}, rv2{};
    const uint64_t fa0 = (uint64_t)(Fc2 + (int64_t)(p0 >= 0 ? p0 : 0) * (K_HIDDEN * 2LL) + col_b);
    const uint64_t fa1 = (uint64_t)(Fc2 + (int64_t)(p1 >= 0 ? p1 : 0) * (K_HIDDEN * 2LL) + col_b);
    const uint64_t fa2 = (uint64_t)(Fc2 + (int64_t)(p2 >= 0 ? p2 : 0) * (K_HIDDEN * 2LL) + col_b);
    if (p0 >= 0) rv0 = ld_vol_v4_u32(fa0);
    if (p1 >= 0) rv1 = ld_vol_v4_u32(fa1);
    if (p2 >= 0) rv2 = ld_vol_v4_u32(fa2);
#if TOPK == 6
    uint4 rv3{}, rv4{}, rv5{};
    const uint64_t fa3 = (uint64_t)(Fc2 + (int64_t)(p3 >= 0 ? p3 : 0) * (K_HIDDEN * 2LL) + col_b);
    const uint64_t fa4 = (uint64_t)(Fc2 + (int64_t)(p4 >= 0 ? p4 : 0) * (K_HIDDEN * 2LL) + col_b);
    const uint64_t fa5 = (uint64_t)(Fc2 + (int64_t)(p5 >= 0 ? p5 : 0) * (K_HIDDEN * 2LL) + col_b);
    if (p3 >= 0) rv3 = ld_vol_v4_u32(fa3);
    if (p4 >= 0) rv4 = ld_vol_v4_u32(fa4);
    if (p5 >= 0) rv5 = ld_vol_v4_u32(fa5);
#endif
#define K_SENT4(v) (((v).x == K_FC2_SENT) | ((v).y == K_FC2_SENT) | ((v).z == K_FC2_SENT) | ((v).w == K_FC2_SENT))
    while (true) {
        bool pend = false;
        if (p0 >= 0 && K_SENT4(rv0)) { rv0 = ld_vol_v4_u32(fa0); pend = true; }
        if (p1 >= 0 && K_SENT4(rv1)) { rv1 = ld_vol_v4_u32(fa1); pend = true; }
        if (p2 >= 0 && K_SENT4(rv2)) { rv2 = ld_vol_v4_u32(fa2); pend = true; }
#if TOPK == 6
        if (p3 >= 0 && K_SENT4(rv3)) { rv3 = ld_vol_v4_u32(fa3); pend = true; }
        if (p4 >= 0 && K_SENT4(rv4)) { rv4 = ld_vol_v4_u32(fa4); pend = true; }
        if (p5 >= 0 && K_SENT4(rv5)) { rv5 = ld_vol_v4_u32(fa5); pend = true; }
#endif
        if (!pend) break;
    }
#undef K_SENT4
#else
    uint4 rv0{}, rv1{}, rv2{};
    if (p0 >= 0) rv0 = ldg_v4_ca_post(Fc2 + (int64_t)p0 * (K_HIDDEN * 2LL) + col_b);
    if (p1 >= 0) rv1 = ldg_v4_ca_post(Fc2 + (int64_t)p1 * (K_HIDDEN * 2LL) + col_b);
    if (p2 >= 0) rv2 = ldg_v4_ca_post(Fc2 + (int64_t)p2 * (K_HIDDEN * 2LL) + col_b);
#if TOPK == 6
    uint4 rv3{}, rv4{}, rv5{};
    if (p3 >= 0) rv3 = ldg_v4_ca_post(Fc2 + (int64_t)p3 * (K_HIDDEN * 2LL) + col_b);
    if (p4 >= 0) rv4 = ldg_v4_ca_post(Fc2 + (int64_t)p4 * (K_HIDDEN * 2LL) + col_b);
    if (p5 >= 0) rv5 = ldg_v4_ca_post(Fc2 + (int64_t)p5 * (K_HIDDEN * 2LL) + col_b);
#endif
#endif
#if K_LATE_WAIT
    // before any dependency wait: an L1-bypassing load of the (complete, fenced) shared-expert row
    const uint4 shv = ld_rel_gpu_v4_u32((uint64_t)(Shared + tok_hb + col_b));
#else
    const uint4 shv = ldg_v4_ca_post(Shared + tok_hb + col_b);
#endif
//@sm103
#if !EARLY_FLAGS
    const uint4 f0 = ld_rel_gpu_v4_u32(flags);
#endif
//@end

#if USE_PDL
    // Pre-push launch_dependents lets QKV-A & TC_V3=1 start pre-PDL weight preloads immediately.
    pdl_launch();
#endif

    const uint32_t cur = f0.x;
    const uint64_t buf_b = (uint64_t)f0.z;
    const uint64_t data_off = (uint64_t)cur * buf_b;
    const int64_t rank_stride = (int64_t)M * (K_HIDDEN * 2LL);

    float sum_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float sum_hi[4] = {0.f, 0.f, 0.f, 0.f};
    if (p0 >= 0) acc_fc2_row_f32x2(rv0, w0, sum_lo, sum_hi);
    if (p1 >= 0) acc_fc2_row_f32x2(rv1, w1, sum_lo, sum_hi);
    if (p2 >= 0) acc_fc2_row_f32x2(rv2, w2, sum_lo, sum_hi);
#if TOPK == 6
    if (p3 >= 0) acc_fc2_row_f32x2(rv3, w3, sum_lo, sum_hi);
    if (p4 >= 0) acc_fc2_row_f32x2(rv4, w4, sum_lo, sum_hi);
    if (p5 >= 0) acc_fc2_row_f32x2(rv5, w5, sum_lo, sum_hi);
#endif
    const uint32_t shw[4] = {shv.x, shv.y, shv.z, shv.w};
    const uint32_t pw0 = neg0_to_0_fast(moe_add_shared_pack_f32x2(shw[0], sum_lo[0], sum_hi[0]));
    const uint32_t pw1 = neg0_to_0_fast(moe_add_shared_pack_f32x2(shw[1], sum_lo[1], sum_hi[1]));
    const uint32_t pw2 = neg0_to_0_fast(moe_add_shared_pack_f32x2(shw[2], sum_lo[2], sum_hi[2]));
    const uint32_t pw3 = neg0_to_0_fast(moe_add_shared_pack_f32x2(shw[3], sum_lo[3], sum_hi[3]));

    const uint64_t slot = (uint64_t)((int64_t)rank * rank_stride + tok_hb + col_b);
    stg_v4(mcast + data_off + slot, pw0, pw1, pw2, pw3);
#if FC2_LAMPORT
    // the polled FC2 vectors back to the next FC2 (no L1 line: nothing here reads them again)
    if (p0 >= 0) stg_v4_na(fa0, K_FC2_SENT);
    if (p1 >= 0) stg_v4_na(fa1, K_FC2_SENT);
    if (p2 >= 0) stg_v4_na(fa2, K_FC2_SENT);
#if TOPK == 6
    if (p3 >= 0) stg_v4_na(fa3, K_FC2_SENT);
    if (p4 >= 0) stg_v4_na(fa4, K_FC2_SENT);
    if (p5 >= 0) stg_v4_na(fa5, K_FC2_SENT);
#endif
#endif
//@sm103

    // NVSwitch5 2-tray flight shadow: flags[4..7], lock-free warp-0 handover, coefs, 256-bit v8 clear.
#if !EARLY_FLAGS
    const uint4 f1 = ld_rel_gpu_v4_u32(flags + 16ULL);
#endif
    if (tid >= 32) bar_arrive_1(K_BLK);
    if (tid < 32) {
        bar_sync_1(K_BLK);
        if (tid == 0) {
            const uint32_t prior = atom_acq_rel_add(flags + 32ULL, 1u);
            if (prior == (uint32_t)(M * K_CTAS - 1)) {
                const uint32_t nxt = (cur == 2u) ? 0u : (cur + 1u);
                st_u32(flags + 12ULL, 1u);
                stg_v4(flags + 16ULL, (uint32_t)(M * K_HIDDEN * NRANKS * 2), 0u, 0u, 0u);
                st_u32(flags + 32ULL, 0u);
                fence_acq_rel_gpu();
                st_v2_u32(flags + 0ULL, nxt, cur);
            }
        }
    }
//@end

#if K_LATE_WAIT
    // the Lamport form waits after the publish: coefficients, ring clear and stores to allocator memory follow it
    pdl_wait();
#endif
    const float4 pre4  = ldg_f4_ca_post(Pre  + (int64_t)tok * 4LL);
    const float4 post4 = ldg_f4_ca_post(Post + (int64_t)tok * 4LL);
    const float4 c0    = ldg_f4_ca_post(Comb + (int64_t)tok * 16LL + 0);
    const float4 c1    = ldg_f4_ca_post(Comb + (int64_t)tok * 16LL + 4);
    const float4 c2    = ldg_f4_ca_post(Comb + (int64_t)tok * 16LL + 8);
    const float4 c3    = ldg_f4_ca_post(Comb + (int64_t)tok * 16LL + 12);

//@sm103
#if !EARLY_POLL
    do_clear_dirty(own, f0, f1, idx16, tot16);
#endif
//@else
    do_clear_dirty(own, f0, f1, idx16, tot16);
//@end

    // Poll all NRANKS slots, the own rank's too (multicast loopback safety).
    const uint64_t cur_base = own + data_off + (uint64_t)tok_hb + (uint64_t)col_b;
    uint32_t xw[4];
#if NRANKS == 16 && defined(R16_PEND)
    // 16 ranks: every round re-issues only the still-empty slices together; the rank-order sum is the serial poll's.
    {
        uint4 g[16];
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            g[q] = ld_vol_v4_u32(cur_base + (uint64_t)((int64_t)q * rank_stride));
        }
//@sm103
#if EARLY_POLL
        // The clear targets the previous epoch's buffer, so it can overlap the first reads of the current one.
        do_clear_dirty(own, f0, f1, idx16, tot16);
        // Re-read an incomplete vector as the scan finds it; the next pass checks the replacement.
        while (true) {
            uint32_t pending = 0u;
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                if ((g[q].x == K_NEG_ZERO) | (g[q].y == K_NEG_ZERO) | (g[q].z == K_NEG_ZERO) | (g[q].w == K_NEG_ZERO)) {
                    pending = 1u;
                    g[q] = ld_vol_v4_u32(cur_base + (uint64_t)((int64_t)q * rank_stride));
                }
            }
            if (!pending) break;
        }
#else
//@end
        while (true) {
            uint32_t pm = 0u;
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                if ((g[q].x == K_NEG_ZERO) | (g[q].y == K_NEG_ZERO) | (g[q].z == K_NEG_ZERO) | (g[q].w == K_NEG_ZERO)) {
                    pm |= (1u << q);
                }
            }
            if (pm == 0u) break;
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                if ((pm >> q) & 1u) {
                    g[q] = ld_vol_v4_u32(cur_base + (uint64_t)((int64_t)q * rank_stride));
                }
            }
        }
//@sm103
#endif
//@end
        float acc_lo[4], acc_hi[4];
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const uint32_t vw[4] = {g[q].x, g[q].y, g[q].z, g[q].w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float l = __uint_as_float(vw[p] << 16);
                const float h = __uint_as_float(vw[p] & 0xffff0000u);
                if (q == 0) {
                    acc_lo[p] = l;
                    acc_hi[p] = h;
                } else {
                    acc_lo[p] = __fadd_rn(acc_lo[p], l);
                    acc_hi[p] = __fadd_rn(acc_hi[p], h);
                }
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(xw[p]) : "f"(acc_hi[p]), "f"(acc_lo[p]));
        }
    }
#elif NRANKS == 16
    // 16 ranks (the tep16 twins' MoE-finalize boundary over 4 trays): the slices' loads are issued R16_INFLIGHT at a
    // time (16: all at once, one round trip per poll as in the 8-rank form; 8: two groups), each rank re-polled alone
    // until its slice has landed; then the FP32 sum of the 16 BF16 partial pairs in rank order 0..15 (add.rn per lane,
    // the 8-rank form's adds extended in order), rounded to BF16 once.
    {
        float acc_lo[4], acc_hi[4];
#pragma unroll
        for (int r0 = 0; r0 < 16; r0 += R16_INFLIGHT) {
            uint4 g[R16_INFLIGHT];
#pragma unroll
            for (int q = 0; q < R16_INFLIGHT; ++q) {
                g[q] = ld_vol_v4_u32(cur_base + (uint64_t)((int64_t)(r0 + q) * rank_stride));
            }
#pragma unroll
            for (int q = 0; q < R16_INFLIGHT; ++q) {
                while ((g[q].x == K_NEG_ZERO) | (g[q].y == K_NEG_ZERO) | (g[q].z == K_NEG_ZERO) |
                       (g[q].w == K_NEG_ZERO)) {
                    g[q] = ld_vol_v4_u32(cur_base + (uint64_t)((int64_t)(r0 + q) * rank_stride));
                }
            }
#pragma unroll
            for (int q = 0; q < R16_INFLIGHT; ++q) {
                const uint32_t vw[4] = {g[q].x, g[q].y, g[q].z, g[q].w};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float l = __uint_as_float(vw[p] << 16);
                    const float h = __uint_as_float(vw[p] & 0xffff0000u);
                    if (r0 + q == 0) {
                        acc_lo[p] = l;
                        acc_hi[p] = h;
                    } else {
                        acc_lo[p] = __fadd_rn(acc_lo[p], l);
                        acc_hi[p] = __fadd_rn(acc_hi[p], h);
                    }
                }
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(xw[p]) : "f"(acc_hi[p]), "f"(acc_lo[p]));
        }
    }
#elif NRANKS == 8
    uint4 g0, g1, g2, g3, g4, g5, g6, g7;
    while (true) {
        g0 = ld_vol_v4_u32(cur_base + (uint64_t)(0LL * rank_stride));
        g1 = ld_vol_v4_u32(cur_base + (uint64_t)(1LL * rank_stride));
        g2 = ld_vol_v4_u32(cur_base + (uint64_t)(2LL * rank_stride));
        g3 = ld_vol_v4_u32(cur_base + (uint64_t)(3LL * rank_stride));
        g4 = ld_vol_v4_u32(cur_base + (uint64_t)(4LL * rank_stride));
        g5 = ld_vol_v4_u32(cur_base + (uint64_t)(5LL * rank_stride));
        g6 = ld_vol_v4_u32(cur_base + (uint64_t)(6LL * rank_stride));
        g7 = ld_vol_v4_u32(cur_base + (uint64_t)(7LL * rank_stride));
        if (!any_neg0_32(
                g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w,
                g2.x, g2.y, g2.z, g2.w, g3.x, g3.y, g3.z, g3.w,
                g4.x, g4.y, g4.z, g4.w, g5.x, g5.y, g5.z, g5.w,
                g6.x, g6.y, g6.z, g6.w, g7.x, g7.y, g7.z, g7.w)) {
            break;
        }
    }
    xw[0] = add_rank8_f32x2(g0.x, g1.x, g2.x, g3.x, g4.x, g5.x, g6.x, g7.x);
    xw[1] = add_rank8_f32x2(g0.y, g1.y, g2.y, g3.y, g4.y, g5.y, g6.y, g7.y);
    xw[2] = add_rank8_f32x2(g0.z, g1.z, g2.z, g3.z, g4.z, g5.z, g6.z, g7.z);
    xw[3] = add_rank8_f32x2(g0.w, g1.w, g2.w, g3.w, g4.w, g5.w, g6.w, g7.w);
#elif NRANKS == 4
    uint4 g0, g1, g2, g3;
    while (true) {
        g0 = ld_vol_v4_u32(cur_base + (uint64_t)(0LL * rank_stride));
        g1 = ld_vol_v4_u32(cur_base + (uint64_t)(1LL * rank_stride));
        g2 = ld_vol_v4_u32(cur_base + (uint64_t)(2LL * rank_stride));
        g3 = ld_vol_v4_u32(cur_base + (uint64_t)(3LL * rank_stride));
        uint32_t pend = ((g0.x == K_NEG_ZERO) | (g0.y == K_NEG_ZERO) | (g0.z == K_NEG_ZERO) | (g0.w == K_NEG_ZERO)) |
                        ((g1.x == K_NEG_ZERO) | (g1.y == K_NEG_ZERO) | (g1.z == K_NEG_ZERO) | (g1.w == K_NEG_ZERO)) |
                        ((g2.x == K_NEG_ZERO) | (g2.y == K_NEG_ZERO) | (g2.z == K_NEG_ZERO) | (g2.w == K_NEG_ZERO)) |
                        ((g3.x == K_NEG_ZERO) | (g3.y == K_NEG_ZERO) | (g3.z == K_NEG_ZERO) | (g3.w == K_NEG_ZERO));
        if (!pend) break;
    }
    xw[0] = add_rank4_f32x2(g0.x, g1.x, g2.x, g3.x);
    xw[1] = add_rank4_f32x2(g0.y, g1.y, g2.y, g3.y);
    xw[2] = add_rank4_f32x2(g0.z, g1.z, g2.z, g3.z);
    xw[3] = add_rank4_f32x2(g0.w, g1.w, g2.w, g3.w);
#else
    uint4 g0, g1;
    while (true) {
        g0 = ld_vol_v4_u32(cur_base + (uint64_t)(0LL * rank_stride));
        g1 = ld_vol_v4_u32(cur_base + (uint64_t)(1LL * rank_stride));
        uint32_t pend = ((g0.x == K_NEG_ZERO) | (g0.y == K_NEG_ZERO) | (g0.z == K_NEG_ZERO) | (g0.w == K_NEG_ZERO)) |
                        ((g1.x == K_NEG_ZERO) | (g1.y == K_NEG_ZERO) | (g1.z == K_NEG_ZERO) | (g1.w == K_NEG_ZERO));
        if (!pend) break;
    }
    xw[0] = add_rank2_f32x2(g0.x, g1.x);
    xw[1] = add_rank2_f32x2(g0.y, g1.y);
    xw[2] = add_rank2_f32x2(g0.z, g1.z);
    xw[3] = add_rank2_f32x2(g0.w, g1.w);
#endif

    const uint32_t rw0[4] = {r0.x, r0.y, r0.z, r0.w};
    const uint32_t rw1[4] = {r1.x, r1.y, r1.z, r1.w};
    const uint32_t rw2[4] = {r2.x, r2.y, r2.z, r2.w};
    const uint32_t rw3[4] = {r3.x, r3.y, r3.z, r3.w};
    uint32_t nr0[4], nr1[4], nr2[4], nr3[4], liw[4];
    float sum_sq = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        post_update_4s_f32x2(xw[p], rw0[p], rw1[p], rw2[p], rw3[p],
                             post4, c0, c1, c2, c3,
                             nr0[p], nr1[p], nr2[p], nr3[p]);
        liw[p] = collapse_pair_f32x2(nr0[p], nr1[p], nr2[p], nr3[p], pre4, sum_sq);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    }

    cluster_wait_aligned();
    if (tid == 0) mbar_expect_tx(mbar_addr, 4u * K_CTAS * K_WARPS);
    if (lane == 0) {
        const uint32_t dst = smem_u32(&s_all_red[me * K_WARPS + warp]);
#pragma unroll
        for (int p = 0; p < K_CTAS; ++p) {
            st_async_dsmem_f32(dst, mbar_addr, (uint32_t)p, sum_sq);
        }
    }

    // Overlap ResOut L2::evict_last writeback with cluster DSMEM st.async mbarrier flight.
    const uint64_t pol_last = evict_last_pol();
    stg_v4_l2(ro_tok + 0ULL * (K_HIDDEN * 2ULL) + (uint64_t)col_b, nr0[0], nr0[1], nr0[2], nr0[3], pol_last);
    stg_v4_l2(ro_tok + 1ULL * (K_HIDDEN * 2ULL) + (uint64_t)col_b, nr1[0], nr1[1], nr1[2], nr1[3], pol_last);
    stg_v4_l2(ro_tok + 2ULL * (K_HIDDEN * 2ULL) + (uint64_t)col_b, nr2[0], nr2[1], nr2[2], nr2[3], pol_last);
    stg_v4_l2(ro_tok + 3ULL * (K_HIDDEN * 2ULL) + (uint64_t)col_b, nr3[0], nr3[1], nr3[2], nr3[3], pol_last);

    mbar_wait_phase0_cluster(mbar_addr);
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < K_CTAS * K_WARPS; ++i) total += s_all_red[i];
    const float rstd = rsqrt_cute(__fdiv_rn(total, (float)K_HIDDEN) + norm_eps);
    const uint32_t ww[4] = {w_bf.x, w_bf.y, w_bf.z, w_bf.w};
    uint32_t ow[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        ow[p] = norm_out_pair_f32x2(liw[p], ww[p], rstd);
    }
    stg_v4_l2((uint64_t)Out + (uint64_t)tok_hb + (uint64_t)col_b, ow[0], ow[1], ow[2], ow[3], pol_last);
}
"""


_LOCK = threading.Lock()
_CACHE: Dict[tuple, Tuple[object, object]] = {}


def _key(
    dev_idx: int,
    nranks: int,
    topk: int,
    scale_bf16: bool,
    use_pdl: bool,
    fc2_lamport: bool,
    early_routes: bool = False,
    early_poll: bool = False,
) -> tuple:
    return (
        int(dev_idx),
        int(nranks),
        int(topk),
        int(scale_bf16),
        int(use_pdl),
        int(fc2_lamport),
        int(early_routes),
        int(early_poll),
    )


def _compile(
    dev_idx: int,
    nranks: int,
    topk: int,
    scale_bf16: bool,
    use_pdl: bool,
    fc2_lamport: bool,
    early_routes: bool = False,
    early_poll: bool = False,
):
    if fc2_lamport and not scale_bf16:
        raise ValueError("rsar: Lamport FC2 rows take BF16 routing weights")
    if early_poll and not (
        early_routes
        and int(nranks) == 16
        and int(topk) == 6
        and scale_bf16
        and use_pdl
        and not fc2_lamport
        and get_sm_version() == 103
    ):
        raise ValueError("rsar: early polling is the SM103 16-rank top-6 early_routes form")
    key = _key(dev_idx, nranks, topk, scale_bf16, use_pdl, fc2_lamport, early_routes, early_poll)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            return hit
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        def _ck(res):
            err = res[0]
            ok = (
                err == cu.CUresult.CUDA_SUCCESS
                if isinstance(err, cu.CUresult)
                else err == nvrtc.nvrtcResult.NVRTC_SUCCESS
            )
            if not ok:
                raise RuntimeError(f"rsar CUDA/NVRTC error: {err}")
            return res[1] if len(res) == 2 else res[1:]

        sm = get_sm_version()
        src = arch_source(_KERNEL_SRC, sm)
        prog = _ck(nvrtc.nvrtcCreateProgram(src.encode(), b"rsar.cu", 0, [], []))
        opts = [
            f"--gpu-architecture=sm_{sm}a".encode(),
            b"--std=c++17",
            f"--include-path={_cuda_home()}/include".encode(),
            f"-DK_CTAS={K_CTAS}".encode(),
            f"-DNRANKS={int(nranks)}".encode(),
            f"-DTOPK={int(topk)}".encode(),
            f"-DSCALE_BF16={int(scale_bf16)}".encode(),
            b"-DROUND_ROUTED=0",
            f"-DUSE_PDL={int(use_pdl)}".encode(),
        ]
        if sm == 103:  # the SM103 lines' forms; SM107 compiles its options unchanged
            opts.append(f"-DEARLY_ROUTES={int(early_routes)}".encode())
            opts.append(f"-DEARLY_POLL={int(early_poll)}".encode())
            opts.append(f"-DEARLY_FLAGS={int(early_poll)}".encode())
        if int(nranks) == 16:  # the batched pending-only poll of the 16 slices
            opts += [b"-DR16_PEND=1"]
        if early_poll:
            # Up to 176 registers instead of the launch bounds' three CTAs per SM: six rows launch only 30 CTAs.
            opts += [b"-DRSAR_MAX_REGS=176"]
        if fc2_lamport:
            opts += [b"-DFC2_LAMPORT=1", b"-DLAMPORT_WAIT_FIRST=0"]
        rc = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]
        if rc != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            size = _ck(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            nvrtc.nvrtcDestroyProgram(prog)
            raise RuntimeError(f"rsar NVRTC failed:\n{log.decode(errors='replace')}")
        size = _ck(nvrtc.nvrtcGetCUBINSize(prog))
        cubin = b" " * size
        _ck(nvrtc.nvrtcGetCUBIN(prog, cubin))
        nvrtc.nvrtcDestroyProgram(prog)
        mod = _ck(cu.cuModuleLoadData(bytes(cubin)))
        fn = _ck(cu.cuModuleGetFunction(mod, b"rsar_sm107_kernel"))
        _CACHE[key] = (mod, fn)
        return _CACHE[key]


def rsar_fits(nranks: int, hidden: int, topk: int) -> bool:
    """Whether the kernel serves a group of `nranks` ranks at `hidden` with `topk` routed slots (setup-free, shapes and
    device only): SM107, 8 or 16 ranks, hidden 5120, top-3 (the draft) or top-6 (the target). SM103 takes it on the
    six-row workspaces only."""
    return (
        get_sm_version() == 107
        and int(nranks) in (8, 16)
        and int(hidden) == HIDDEN
        and int(topk) in (3, 6)
    )


def is_compiled(
    dev_idx: int,
    nranks: int,
    topk: int,
    scale_bf16: bool,
    use_pdl: bool,
    fc2_lamport: bool = False,
    early_routes: bool = False,
    early_poll: bool = False,
) -> bool:
    key = _key(dev_idx, nranks, topk, scale_bf16, use_pdl, fc2_lamport, early_routes, early_poll)
    return key in _CACHE


def prime(
    nranks: int,
    topk: int,
    scale_bf16: bool,
    use_pdl: bool,
    fc2_lamport: bool = False,
    early_routes: bool = False,
    early_poll: bool = False,
) -> None:
    """Compile now (load time: a CUDA-graph capture cannot)."""
    if torch.cuda.is_current_stream_capturing():
        return
    _compile(
        torch.cuda.current_device(),
        nranks,
        topk,
        scale_bf16,
        use_pdl,
        fc2_lamport,
        early_routes,
        early_poll,
    )


def rsar_forward(
    fc2: torch.Tensor,
    scales: torch.Tensor,
    perm: torch.Tensor,
    shared: torch.Tensor,
    res_flat: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    weight: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    table: torch.Tensor,
    norm_eps: float,
    m: int,
    rank: int,
    nranks: int,
    topk: int,
    scale_bf16: bool,
    use_pdl: bool,
    fc2_lamport: bool = False,
    early_routes: bool = False,
    early_poll: bool = False,
) -> None:
    """One launch over `m` token rows (16-byte aligned; `table` is the ring's [local, multicast, flags]); `fc2_lamport`
    polls and resets the Lamport FC2 rows and reads the shared row pre-wait, so fence the shared stream; `early_routes`:
    on SM103, read the norm weight, residual and routes before the PDL wait (SM107 always does); `early_poll`: its
    six-row 16-rank form that reads the peers before it clears the previous epoch."""
    from cuda.bindings import driver as cu

    if early_poll and m != 6:
        raise ValueError("rsar: early polling takes six rows")
    dev_idx = (
        res_flat.device.index if res_flat.device.index is not None else torch.cuda.current_device()
    )
    _, fn = _compile(
        dev_idx, nranks, topk, scale_bf16, use_pdl, fc2_lamport, early_routes, early_poll
    )
    args = [
        ctypes.c_uint64(fc2.data_ptr()),
        ctypes.c_uint64(scales.data_ptr()),
        ctypes.c_uint64(perm.data_ptr()),
        ctypes.c_uint64(shared.data_ptr()),
        ctypes.c_uint64(res_flat.data_ptr()),
        ctypes.c_uint64(post.data_ptr()),
        ctypes.c_uint64(comb.data_ptr()),
        ctypes.c_uint64(pre.data_ptr()),
        ctypes.c_uint64(weight.data_ptr()),
        ctypes.c_uint64(res_out.data_ptr()),
        ctypes.c_uint64(out.data_ptr()),
        ctypes.c_uint64(table.data_ptr()),
        ctypes.c_float(float(norm_eps)),
        ctypes.c_int32(int(m)),
        ctypes.c_int32(int(rank)),
    ]
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = int(m) * K_CTAS, 1, 1
    # the token threads, then (except on SM103) the hand-over warp
    threads = 640 // K_CTAS if get_sm_version() == 103 else 640 // K_CTAS + 32
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = threads, 1, 1
    cfg.sharedMemBytes = 0
    cfg.hStream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    if use_pdl:
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [attr]
        cfg.numAttrs = 1
    else:
        cfg.numAttrs = 0
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    res = cu.cuLaunchKernelEx(cfg, fn, ctypes.addressof(ptrs), 0)
    if res[0] != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"rsar launch failed: {res[0]}")
