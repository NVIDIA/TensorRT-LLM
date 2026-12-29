# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501  (long lines in the kernel source below)
"""Fused O-B + MNNVL one-shot all-reduce + mHC boundary (obar) of the tep8 decode (1..6 rows, 2, 4 or 8 ranks) on SM107,
and on SM103 on the six-row workspaces (``MnnvlLamportAllReduce.enable_sm103_six_rows``); the O-B sums K over 4 warps
on SM107 and 2 on SM103 and reads only weights before its PDL wait (the SM103 eight-rank NVFP4 build also converts them
to BF16 there, the same bits); its `early_reads` form issues the first reads of the peers' current slot before it
clears the retired one."""

from __future__ import annotations

import ctypes
import threading

import torch

from tensorrt_llm._utils import get_sm_version

from ..arch_source import arch_source
from ..lowm_decode_sm107 import DECODE_CHAIN_SMEM_CARVEOUT

#: rows of one launch; 7 and 8 rows keep the CuTe DSL boundary
MAX_ROWS = 6
HIDDEN = 5120
K = 1024
#: the ring's rows per slot
SLOT_ROWS = 24

_TYPES = r"""
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
"""

# SM103 compiles its `//@sm103` lines (one 8-column group per warp), other GPUs the rest (`arch_source`).
_OBAR_SRC = (
    _TYPES
    + r"""

constexpr int kHidden = 5120;
constexpr int kK = 1024;
//@sm103
// The O-B role's K split: OBAR_K_WARPS warps (NVRTC -D; default 4) of 64-wide chunks per 8-column group.
#ifndef OBAR_K_WARPS
#define OBAR_K_WARPS 4
#endif
constexpr int kObKWarps = OBAR_K_WARPS;
constexpr int kObKChunks = kK / (64 * kObKWarps);
// OBAR_PRE_DQ=1 (NVRTC -D; default 0): the O-B role converts its weight fragments (E4M3 x UE8M0 -> BF16) before the
// dependency wait instead of after it.
#ifndef OBAR_PRE_DQ
#define OBAR_PRE_DQ 0
#endif
//@else
// The O-B role's K split: 4 warps of 4 chunks of 64 per 8-column group.
constexpr int kObKWarps = 4;
constexpr int kObKChunks = kK / (64 * kObKWarps);
//@end
constexpr int kVecsPerRow = kHidden / 8;     // 640
static_assert((kVecsPerRow & 1) == 0, "kVecsPerRow must be even for 256-bit v8 dirty clear");
constexpr int kSfKTiles = (kK / 32 + 3) / 4; // 8 for K=1024
constexpr uint32_t kNegZero = 0x80008000u;

// ----------------------------------------------------------------------------
// PTX primitives (SM107 / sm_107a, zero FP64)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void fence_acq_rel_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
__device__ __forceinline__ void fence_mbar_init_cluster() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_wait() {
    asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void mbar_init(uint32_t smem_addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_addr), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t smem_addr, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_addr), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait_phase0(uint32_t smem_addr) {
    uint32_t done = 0u;
    while (!done) {
        asm volatile(
            "{\n\t.reg .pred p;\n\t"
            "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\t"
            "selp.u32 %0, 1, 0, p;\n\t}"
            : "=r"(done) : "r"(smem_addr) : "memory");
    }
}
__device__ __forceinline__ void st_async_dsmem_f32(
    uint32_t dst_smem, uint32_t mbar_smem, uint32_t cta_rank, float val)
{
    uint32_t r_dst, r_mbar;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r_dst) : "r"(dst_smem), "r"(cta_rank));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r_mbar) : "r"(mbar_smem), "r"(cta_rank));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                 :: "r"(r_dst), "f"(val), "r"(r_mbar) : "memory");
}
__device__ __forceinline__ void bar_arrive_1(int threads) {
    asm volatile("bar.arrive 1, %0;" :: "r"(threads) : "memory");
}
__device__ __forceinline__ void bar_sync_1(int threads) {
    asm volatile("bar.sync 1, %0;" :: "r"(threads) : "memory");
}

// Loads & stores
__device__ __forceinline__ uint4 ldg_v4_nc(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.nc.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}
__device__ __forceinline__ uint4 ldg_v4_coherent(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}
__device__ __forceinline__ void ldg_v8_coherent(const void* ptr, uint4& lo, uint4& hi) {
    asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
}
__device__ __forceinline__ uint4 ldg_v4_cs(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}
__device__ __forceinline__ float4 ldg_f4(const float* ptr) {
    float4 r;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr));
    return r;
}
__device__ __forceinline__ float ldg_f32(const float* ptr) {
    float r;
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(r) : "l"(ptr));
    return r;
}
__device__ __forceinline__ uint32_t ld_vol_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.volatile.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ void ld_vol_v4(uint64_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
    asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(addr) : "memory");
}
__device__ __forceinline__ void st_vol_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.volatile.global.b32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}
__device__ __forceinline__ void stg_v4(uint64_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "l"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void stg_v8_na_val(uint64_t addr, uint32_t v) {
    asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1,%1,%1,%1,%1,%1,%1,%1};"
                 :: "l"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void multimem_st_v4(uint64_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(addr), "f"(__uint_as_float(a)), "f"(__uint_as_float(b)),
                    "f"(__uint_as_float(c)), "f"(__uint_as_float(d)) : "memory");
}
__device__ __forceinline__ uint32_t atom_acq_rel_gpu_add_u32(uint32_t* ptr, uint32_t val) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(prev) : "l"(ptr), "r"(val) : "memory");
    return prev;
}

// Exact FP32 / BF16x2 / FP8->BF16 / MMA / NVFP4 math helpers (0 FP64)
__device__ __forceinline__ float bf16x2_lo(uint32_t w) {
    return __uint_as_float(w << 16);
}
__device__ __forceinline__ float bf16x2_hi(uint32_t w) {
    return __uint_as_float(w & 0xFFFF0000u);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}
__device__ __forceinline__ float rsqrt_cute(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ uint32_t neg_zero_to_zero_bf16x2(uint32_t w) {
    uint32_t r;
    asm("{\n\t.reg .b32 t, r;\n\t.reg .pred p;\n\tmov.b32 r, %1;\n\t"
        "and.b32 t, r, 0xffff0000;\n\tsetp.eq.b32 p, t, 0x80000000;\n\t@p and.b32 r, r, 0x0000ffff;\n\t"
        "and.b32 t, r, 0x0000ffff;\n\tsetp.eq.b32 p, t, 0x00008000;\n\t@p and.b32 r, r, 0xffff0000;\n\t"
        "mov.b32 %0, r;\n\t}"
        : "=r"(r) : "r"(w));
    return r;
}
__device__ __forceinline__ void fp8x4_to_bf16x4_s2(uint32_t x, uint32_t s2, uint32_t& o0, uint32_t& o1) {
    asm("{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\tcvt.rn.bf16x2.e4m3x2 %1, hi;\n\t"
        "mul.rn.bf16x2 %0, %0, %3;\n\tmul.rn.bf16x2 %1, %1, %3;\n\t}"
        : "=r"(o0), "=r"(o1) : "r"(x), "r"(s2));
}
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t bf16x2_absmax4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    uint32_t r;
    asm("{\n\t.reg .b32 a, t;\n\t"
        "abs.bf16x2 a, %1;\n\tabs.bf16x2 t, %2;\n\tmax.bf16x2 a, a, t;\n\t"
        "abs.bf16x2 t, %3;\n\tmax.bf16x2 a, a, t;\n\tabs.bf16x2 t, %4;\n\tmax.bf16x2 %0, a, t;\n\t}"
        : "=r"(r) : "r"(w0), "r"(w1), "r"(w2), "r"(w3));
    return r;
}
__device__ __forceinline__ void nvfp4_block_8(
    uint32_t amax, uint32_t other, float gscale,
    uint32_t ow0, uint32_t ow1, uint32_t ow2, uint32_t ow3,
    uint32_t& fp4_w, uint32_t& sf_b)
{
    float v0 = bf16x2_lo(ow0), v1 = bf16x2_hi(ow0);
    float v2 = bf16x2_lo(ow1), v3 = bf16x2_hi(ow1);
    float v4 = bf16x2_lo(ow2), v5 = bf16x2_hi(ow2);
    float v6 = bf16x2_lo(ow3), v7 = bf16x2_hi(ow3);
    asm("{\n\t.reg .b32 a, m;\n\t.reg .b16 lo, hi, mh, e, sfh;\n\t"
        ".reg .f32 r6, vmax, sf, rg, os, zero, f0, f1, f2, f3, f4, f5, f6, f7;\n\t"
        ".reg .pred z;\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "max.bf16x2 a, %3, %2;\n\tmov.b32 {lo, hi}, a;\n\tmax.bf16 mh, lo, hi;\n\t"
        "cvt.u32.u16 m, mh;\n\tshl.b32 m, m, 16;\n\tmov.b32 vmax, m;\n\t"
        "rcp.approx.ftz.f32 r6, 0f40C00000;\n\tmul.rn.f32 sf, vmax, r6;\n\tmul.rn.f32 sf, %4, sf;\n\t"
        "mov.f32 zero, 0f00000000;\n\tcvt.rn.satfinite.e4m3x2.f32 e, zero, sf;\n\t"
        "cvt.u32.u16 %1, e;\n\tand.b32 %1, %1, 255;\n\t"
        "cvt.rn.f16x2.e4m3x2 a, e;\n\tmov.b32 {sfh, lo}, a;\n\tcvt.f32.f16 sf, sfh;\n\t"
        "rcp.approx.ftz.f32 rg, %4;\n\tmul.rn.f32 os, sf, rg;\n\trcp.approx.ftz.f32 os, os;\n\t"
        "setp.eq.f32 z, vmax, zero;\n\tselp.f32 os, zero, os, z;\n\t"
        "mul.rn.f32 f0, %5, os;\n\tmul.rn.f32 f1, %6, os;\n\t"
        "mul.rn.f32 f2, %7, os;\n\tmul.rn.f32 f3, %8, os;\n\t"
        "mul.rn.f32 f4, %9, os;\n\tmul.rn.f32 f5, %10, os;\n\t"
        "mul.rn.f32 f6, %11, os;\n\tmul.rn.f32 f7, %12, os;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, f1, f0;\n\tcvt.rn.satfinite.e2m1x2.f32 b1, f3, f2;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, f5, f4;\n\tcvt.rn.satfinite.e2m1x2.f32 b3, f7, f6;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t}"
        : "=r"(fp4_w), "=r"(sf_b)
        : "r"(amax), "r"(other), "f"(gscale),
          "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
}

// SM107 packed f32x2 post-update (bitwise identical to scalar mul.rn/fma.rn)
__device__ __forceinline__ void mhc_post_4streams_f32x2(
    uint32_t xw, uint32_t r0w, uint32_t r1w, uint32_t r2w, uint32_t r3w,
    float4 post4, float4 c0, float4 c1, float4 c2, float4 c3,
    uint32_t& out0, uint32_t& out1, uint32_t& out2, uint32_t& out3)
{
    asm("{\n\t.reg .b32 xl, xh, rl, rh;\n\t.reg .b64 vx, vr, vc, a0, a1, a2, a3;\n\t"
        "shl.b32 xl, %4, 16; and.b32 xh, %4, 0xffff0000; mov.b64 vx, {xl, xh};\n\t"
        "mov.b64 vc, {%9, %9}; mul.rn.f32x2 a0, vc, vx;\n\t"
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
        ".reg .f32 fl, fh;\n\t"
        "mov.b64 {fl, fh}, a0; cvt.rn.bf16x2.f32 %0, fh, fl;\n\t"
        "mov.b64 {fl, fh}, a1; cvt.rn.bf16x2.f32 %1, fh, fl;\n\t"
        "mov.b64 {fl, fh}, a2; cvt.rn.bf16x2.f32 %2, fh, fl;\n\t"
        "mov.b64 {fl, fh}, a3; cvt.rn.bf16x2.f32 %3, fh, fl;\n\t}"
        : "=r"(out0), "=r"(out1), "=r"(out2), "=r"(out3)
        : "r"(xw), "r"(r0w), "r"(r1w), "r"(r2w), "r"(r3w),
          "f"(post4.x), "f"(post4.y), "f"(post4.z), "f"(post4.w),
          "f"(c0.x), "f"(c0.y), "f"(c0.z), "f"(c0.w),
          "f"(c1.x), "f"(c1.y), "f"(c1.z), "f"(c1.w),
          "f"(c2.x), "f"(c2.y), "f"(c2.z), "f"(c2.w),
          "f"(c3.x), "f"(c3.y), "f"(c3.z), "f"(c3.w));
}

// collapse of one BF16 pair of the 4 updated streams with pre, its squares into sum_sq: the scalar roundings, packed
__device__ __forceinline__ uint32_t collapse_pair_f32x2(
    uint32_t s0w, uint32_t s1w, uint32_t s2w, uint32_t s3w, float4 pre4, float& sum_sq)
{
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
        : "r"(s0w), "r"(s1w), "r"(s2w), "r"(s3w),
          "f"(pre4.x), "f"(pre4.y), "f"(pre4.z), "f"(pre4.w));
    return pw;
}

// (x * rstd) * w of one BF16 pair: the scalar roundings, packed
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

template <bool SCALE_SWIZZLED>
__device__ __forceinline__ uint32_t load_ue8m0_s2(const uint8_t* S, int b_row, int k0) {
    uint32_t sf;
    if constexpr (SCALE_SWIZZLED) {
        const int block = k0 >> 5;
        const int64_t off =
            static_cast<int64_t>(b_row >> 7) * (kSfKTiles * 512) +
            static_cast<int64_t>(b_row & 31) * 16 +
            static_cast<int64_t>((b_row & 127) >> 5) * 4 +
            static_cast<int64_t>(block >> 2) * 512 +
            static_cast<int64_t>(block & 3);
        sf = static_cast<uint32_t>(S[off]) << 23;
    } else {
        sf = static_cast<uint32_t>(S[static_cast<int64_t>(b_row) * 32 + (k0 >> 5)]) << 23;
    }
    return sf | (sf >> 16);
}

template <int NRANKS>
__device__ __forceinline__ void lamport_poll_v4(
//@sm103
    uint64_t base_addr, int64_t rank_stride, uint32_t xw[4]
#ifdef OBAR_EARLY_READS
    , uint32_t (&g0)[NRANKS], uint32_t (&g1)[NRANKS], uint32_t (&g2)[NRANKS], uint32_t (&g3)[NRANKS]
#endif
    )
{
#ifdef OBAR_EARLY_READS
    // The token CTA has issued one complete set of reads. Retry all ranks until every word arrives.
    while (true) {
        uint32_t pending = 0u;
        #pragma unroll
        for (int p = 0; p < NRANKS; ++p) {
            if ((g0[p] == kNegZero) | (g1[p] == kNegZero) | (g2[p] == kNegZero) | (g3[p] == kNegZero))
                pending |= 1u << p;
        }
        if (!pending) break;
        #pragma unroll
        for (int p = 0; p < NRANKS; ++p) {
            ld_vol_v4(base_addr + static_cast<int64_t>(p) * rank_stride, g0[p], g1[p], g2[p], g3[p]);
        }
    }
#else
//@else
    uint64_t base_addr, int64_t rank_stride, uint32_t xw[4])
{
//@end
    uint32_t g0[NRANKS], g1[NRANKS], g2[NRANKS], g3[NRANKS];
    while (true) {
        uint32_t pending = 0u;
        #pragma unroll
        for (int p = 0; p < NRANKS; ++p) {
            ld_vol_v4(base_addr + static_cast<int64_t>(p) * rank_stride, g0[p], g1[p], g2[p], g3[p]);
            pending |= (g0[p] == kNegZero) | (g1[p] == kNegZero) | (g2[p] == kNegZero) | (g3[p] == kNegZero);
        }
        if (!pending) break;
    }
//@sm103
#endif
//@end
    float l0 = bf16x2_lo(g0[0]), h0 = bf16x2_hi(g0[0]);
    float l1 = bf16x2_lo(g1[0]), h1 = bf16x2_hi(g1[0]);
    float l2 = bf16x2_lo(g2[0]), h2 = bf16x2_hi(g2[0]);
    float l3 = bf16x2_lo(g3[0]), h3 = bf16x2_hi(g3[0]);
    #pragma unroll
    for (int p = 1; p < NRANKS; ++p) {
        l0 += bf16x2_lo(g0[p]); h0 += bf16x2_hi(g0[p]);
        l1 += bf16x2_lo(g1[p]); h1 += bf16x2_hi(g1[p]);
        l2 += bf16x2_lo(g2[p]); h2 += bf16x2_hi(g2[p]);
        l3 += bf16x2_lo(g3[p]); h3 += bf16x2_hi(g3[p]);
    }
    xw[0] = pack_bf16x2(l0, h0);
    xw[1] = pack_bf16x2(l1, h1);
    xw[2] = pack_bf16x2(l2, h2);
    xw[3] = pack_bf16x2(l3, h3);
}

struct ObArSm107Args {
    const uint8_t* A;
    const uint8_t* B;
    const uint8_t* S;
    const uint8_t* Res;
    const float* Post;
    const float* Comb;
    const float* Pre;
    const uint8_t* W;
    uint8_t* ResOut;
    uint8_t* Out;
    uint8_t* QOut;
    uint8_t* SfOut;
    const float* ScalePtr;
    uint64_t uc_buf;
    uint64_t mc_buf;
    uint64_t slot_bytes;
    uint32_t* state; // [0]=step, [1]=arrived, [2..5]=dirty_vecs[0..3]
    float norm_eps;
    int32_t M;
    int32_t rank;
    int32_t use_pdl;
    int32_t flags; // bit0 reserved (always set: no uc_slot write beside mc_slot), bit3 plain_st_mcast (0: multimem.st)
};

template <int NRANKS>
__device__ __forceinline__ void finish_handover_compact(
    const ObArSm107Args& a, uint32_t step, uint32_t prior)
{
    if (prior == static_cast<uint32_t>(gridDim.x - 1)) {
        st_vol_u32(&a.state[2 + (step & 3u)], static_cast<uint32_t>(a.M * NRANKS * kVecsPerRow));
        st_vol_u32(&a.state[1], 0u);
        fence_acq_rel_gpu();
        st_vol_u32(&a.state[0], step + 1u);
    }
}

template <int NRANKS, bool SCALE_SWIZZLED, int OB_CTAS, int ROW_MODE>
__device__ __forceinline__ void run_ob_role_sm107(
    const ObArSm107Args& a, int bid, int tid, int warp, int lane,
    uint32_t& s_step, float* s_red_raw)
{
//@sm103
    constexpr int kColsG = 8;
    constexpr int kRowTiles = (ROW_MODE == 2) ? 2 : 1;
    constexpr bool kNeedHi = (ROW_MODE >= 1);
    constexpr int kRowsPad = (ROW_MODE == 0) ? 8 : (ROW_MODE == 1 ? 16 : 24);
    constexpr int kGroups = (OB_CTAS == 128) ? 5 : 4;
//@else
    static_assert(ROW_MODE == 0, "the latent's rows are one 8-token MMA tile");
    static_assert(OB_CTAS == 160, "four 8-column groups per CTA");
    constexpr int kColsG = 8;
    constexpr int kRowsPad = 8;
    // Each of warps 0-7 runs one MMA chain over its K quarter for a pair of 8-column groups: the weights are the
    // m16n8k16 A operand (rows r and r + 8: column r of either group), the latent rows the B operand (column n: token n).
    constexpr int kGroups = 4;
//@end
    const int tile0 = bid * kGroups;

    auto s_red = [&](int g, int kw_i, int r_i, int c_i) -> float& {
        return s_red_raw[((g * kObKWarps + kw_i) * kRowsPad + r_i) * kColsG + c_i];
    };

    const int r = lane >> 2;
    const int q = lane & 3;
//@sm103
    const int group = warp / kObKWarps;
    const int kw = warp % kObKWarps;
    const int k_warp0 = kw * (kK / kObKWarps);
    const int M = a.M;
    const bool ob_active = (group < kGroups);

    uint4 b[kObKChunks];
    uint32_t s2[kObKChunks];
    if (ob_active) {
        const int b_row = (tile0 + group) * 8 + r;
        #pragma unroll
        for (int c = 0; c < kObKChunks; ++c) {
            const int k0 = k_warp0 + c * 64 + 16 * q;
            b[c] = ldg_v4_cs(a.B + static_cast<int64_t>(b_row) * kK + k0);
            s2[c] = load_ue8m0_s2<SCALE_SWIZZLED>(a.S, b_row, k0);
        }
    }
#if OBAR_PRE_DQ
    // The weights and their scales are load-time constants (already loaded above): convert them while the
    // predecessor (O-A) still runs. The same fp8x4_to_bf16x4_s2 on the same values as below, so the MMA operands
    // and everything after them are the same bits; only when the conversions run moves.
    uint32_t wq0[kObKChunks][4], wq1[kObKChunks][4];
    // ptxas sinks the conversions to their MMAs (after the wait) unless the wait depends on them: `pin` folds every
    // converted word into bit 0, which is ORed with `a.flags` bit 0 -- always 1 (the reserved bit `obar_forward` sets)
    // -- so the wait runs exactly when `use_pdl` asks for it.
    uint32_t pin = 0u;
    if (ob_active) {
        #pragma unroll
        for (int c = 0; c < kObKChunks; ++c) {
            const uint32_t raw[4] = {b[c].x, b[c].y, b[c].z, b[c].w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                fp8x4_to_bf16x4_s2(raw[j], s2[c], wq0[c][j], wq1[c][j]);
                pin ^= wq0[c][j] ^ wq1[c][j];
            }
        }
    }
    if (a.use_pdl && (((pin | static_cast<uint32_t>(a.flags)) & 1u) != 0u)) pdl_wait();
#else
    if (a.use_pdl) pdl_wait();
#endif
    if (tid == 0) s_step = ld_vol_u32(&a.state[0]);

    if (ob_active) {
        float acc0[kRowTiles], acc1[kRowTiles], acc2[kRowTiles], acc3[kRowTiles];
        #pragma unroll
        for (int t = 0; t < kRowTiles; ++t) {
            acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f;
        }
        #pragma unroll
        for (int c = 0; c < kObKChunks; ++c) {
            const int k0 = k_warp0 + c * 64 + 16 * q;
            uint32_t w0[4], w1[4];
#if OBAR_PRE_DQ
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                w0[j] = wq0[c][j];
                w1[j] = wq1[c][j];
            }
#else
            const uint32_t raw[4] = {b[c].x, b[c].y, b[c].z, b[c].w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                fp8x4_to_bf16x4_s2(raw[j], s2[c], w0[j], w1[j]);
            }
#endif
            #pragma unroll
            for (int t = 0; t < kRowTiles; ++t) {
                const int r_lo = 16 * t + r;
                const int r_hi = 16 * t + r + 8;
                uint4 al0{0, 0, 0, 0}, al1{0, 0, 0, 0};
                uint4 ah0{0, 0, 0, 0}, ah1{0, 0, 0, 0};
                if (r_lo < M) {
                    const uint8_t* ap = a.A + (static_cast<int64_t>(r_lo) * kK + k0) * 2LL;
                    ldg_v8_coherent(ap, al0, al1);
                }
                if constexpr (kNeedHi) {
                    if (t == 0 && r_hi < M) {
                        const uint8_t* ap = a.A + (static_cast<int64_t>(r_hi) * kK + k0) * 2LL;
                        ldg_v8_coherent(ap, ah0, ah1);
                    }
                }
                const uint32_t al[8] = {al0.x, al0.y, al0.z, al0.w, al1.x, al1.y, al1.z, al1.w};
                const uint32_t ah[8] = {ah0.x, ah0.y, ah0.z, ah0.w, ah1.x, ah1.y, ah1.z, ah1.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k16_bf16(
                        acc0[t], acc1[t], acc2[t], acc3[t],
                        al[2 * j], (kNeedHi && t == 0) ? ah[2 * j] : 0u,
                        al[2 * j + 1], (kNeedHi && t == 0) ? ah[2 * j + 1] : 0u,
                        w0[j], w1[j]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < kRowTiles; ++t) {
            const int r_lo = 16 * t + r;
            const int r_hi = 16 * t + r + 8;
            if (r_lo < kRowsPad) {
                s_red(group, kw, r_lo, 2 * q)     = acc0[t];
                s_red(group, kw, r_lo, 2 * q + 1) = acc1[t];
            }
            if constexpr (kNeedHi) {
                if (t == 0 && r_hi < kRowsPad) {
                    s_red(group, kw, r_hi, 2 * q)     = acc2[t];
                    s_red(group, kw, r_hi, 2 * q + 1) = acc3[t];
                }
            }
        }
//@else
    const int pair = warp / kObKWarps;
    const int kw = warp % kObKWarps;
    const int k_warp0 = kw * (kK / kObKWarps);
    const int M = a.M;
    const bool ob_active = (2 * pair < kGroups);

    uint4 b[2][kObKChunks];
    uint32_t s2[2][kObKChunks];
    if (ob_active) {
        #pragma unroll
        for (int gi = 0; gi < 2; ++gi) {
            const int b_row = (tile0 + 2 * pair + gi) * 8 + r;
            #pragma unroll
            for (int c = 0; c < kObKChunks; ++c) {
                const int k0 = k_warp0 + c * 64 + 16 * q;
                b[gi][c] = ldg_v4_cs(a.B + static_cast<int64_t>(b_row) * kK + k0);
                s2[gi][c] = load_ue8m0_s2<SCALE_SWIZZLED>(a.S, b_row, k0);
            }
        }
    }
    if (a.use_pdl) pdl_wait();
    if (tid == 0) s_step = ld_vol_u32(&a.state[0]);

    if (ob_active) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int c = 0; c < kObKChunks; ++c) {
            const int k0 = k_warp0 + c * 64 + 16 * q;
            uint32_t w0[2][4], w1[2][4];
            #pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const uint32_t raw[4] = {b[gi][c].x, b[gi][c].y, b[gi][c].z, b[gi][c].w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    fp8x4_to_bf16x4_s2(raw[j], s2[gi][c], w0[gi][j], w1[gi][j]);
                }
            }
            uint4 al0{0, 0, 0, 0}, al1{0, 0, 0, 0};
            if (r < M) {
                ldg_v8_coherent(a.A + (static_cast<int64_t>(r) * kK + k0) * 2LL, al0, al1);
            }
            const uint32_t al[8] = {al0.x, al0.y, al0.z, al0.w, al1.x, al1.y, al1.z, al1.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                mma_m16n8k16_bf16(d0, d1, d2, d3, w0[0][j], w0[1][j], w1[0][j], w1[1][j], al[2 * j], al[2 * j + 1]);
            }
        }
        // D is (column, token): lane (r, q) holds column r of both groups for tokens 2q and 2q + 1
        s_red(2 * pair, kw, 2 * q, r) = d0;
        s_red(2 * pair, kw, 2 * q + 1, r) = d1;
        s_red(2 * pair + 1, kw, 2 * q, r) = d2;
        s_red(2 * pair + 1, kw, 2 * q + 1, r) = d3;
//@end
    }

    __syncthreads();
    const uint32_t step = s_step;
    const uint32_t cur = step & 3u;
    const uint64_t mc_slot = a.mc_buf + static_cast<uint64_t>(cur) * a.slot_bytes;
    const int64_t rank_vecs = static_cast<int64_t>(M) * kVecsPerRow;
    const int64_t rank_vec_off = static_cast<int64_t>(a.rank) * rank_vecs;
    const bool plain_st = (a.flags & 8) != 0;

    // Write only to mc_slot (never also to uc_slot): local token CTAs wait for the NVSwitch loopback before reuse.
    const int tot_vecs = M * kGroups;
    if (tid < tot_vecs) {
        const int lr = tid / kGroups;
        const int g = tid % kGroups;
        const int vcol = tile0 + g;
        float4 lo_s = *reinterpret_cast<const float4*>(&s_red(g, 0, lr, 0));
        float4 hi_s = *reinterpret_cast<const float4*>(&s_red(g, 0, lr, 4));
        #pragma unroll
        for (int kw_i = 1; kw_i < kObKWarps; ++kw_i) {
            const float4 lo_k = *reinterpret_cast<const float4*>(&s_red(g, kw_i, lr, 0));
            const float4 hi_k = *reinterpret_cast<const float4*>(&s_red(g, kw_i, lr, 4));
            lo_s.x += lo_k.x; lo_s.y += lo_k.y; lo_s.z += lo_k.z; lo_s.w += lo_k.w;
            hi_s.x += hi_k.x; hi_s.y += hi_k.y; hi_s.z += hi_k.z; hi_s.w += hi_k.w;
        }
        const uint32_t pw0 = neg_zero_to_zero_bf16x2(pack_bf16x2(lo_s.x, lo_s.y));
        const uint32_t pw1 = neg_zero_to_zero_bf16x2(pack_bf16x2(lo_s.z, lo_s.w));
        const uint32_t pw2 = neg_zero_to_zero_bf16x2(pack_bf16x2(hi_s.x, hi_s.y));
        const uint32_t pw3 = neg_zero_to_zero_bf16x2(pack_bf16x2(hi_s.z, hi_s.w));
        const uint64_t bo = static_cast<uint64_t>(rank_vec_off + static_cast<int64_t>(lr) * kVecsPerRow + vcol) * 16ULL;
        if (plain_st) {
            stg_v4(mc_slot + bo, pw0, pw1, pw2, pw3);
        } else {
            multimem_st_v4(mc_slot + bo, pw0, pw1, pw2, pw3);
        }
    }
    if (tid == 0) {
        uint32_t prior = atom_acq_rel_gpu_add_u32(&a.state[1], 1u);
        finish_handover_compact<NRANKS>(a, step, prior);
        if (a.use_pdl) pdl_launch();
    }
}

template <int NRANKS, int QUANT_MODE, bool SCALE_SWIZZLED, int OB_CTAS, int CTAS, int BLOCK_T, int ROW_MODE>
__launch_bounds__(BLOCK_T, 1)
__cluster_dims__(CTAS, 1, 1)
__global__ void obar_ll_sm107_kernel(const __grid_constant__ ObArSm107Args a) {
    constexpr int kTokThreads = 640 / CTAS;
    constexpr int kTokWarps = kTokThreads / 32;
//@sm103
    constexpr int kMaxGroups = (OB_CTAS == 128) ? 5 : 4;
//@else
    constexpr int kMaxGroups = 4;
//@end
    constexpr int kRowsPad = (ROW_MODE == 0) ? 8 : (ROW_MODE == 1 ? 16 : 24);

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int M = a.M;

    __shared__ float s_red[kMaxGroups * kObKWarps * kRowsPad * 8];
    __shared__ uint64_t s_mbar;
    __shared__ float s_all_red[CTAS * kTokWarps];
    __shared__ uint32_t s_step;

    const uint32_t mbar_addr = smem_u32addr(&s_mbar);
    if (tid == 0 && bid >= OB_CTAS) {
        mbar_init(mbar_addr, 1u);
        fence_mbar_init_cluster();
    }

    if (bid < OB_CTAS) {
        run_ob_role_sm107<NRANKS, SCALE_SWIZZLED, OB_CTAS, ROW_MODE>(a, bid, tid, warp, lane, s_step, s_red);
        return;
    }

    cluster_arrive_wait();
    if constexpr (BLOCK_T > kTokThreads) {
        if (tid >= kTokThreads) {
            if (a.use_pdl) pdl_wait();
            return;
        }
    }

    const int tb = bid - OB_CTAS;
    const int tok = tb / CTAS;
    const int me = tb % CTAS;
    const int vi = me * kTokThreads + tid;
    const int64_t col_bytes = static_cast<int64_t>(vi) * 16LL;
    const int64_t tok_h_bytes = static_cast<int64_t>(tok) * (kHidden * 2LL);
    const uint8_t* res_tok = a.Res + tok_h_bytes * 4LL;
    uint8_t* ro_tok = a.ResOut + tok_h_bytes * 4LL;

    const uint4 w_bf = ldg_v4_nc(a.W + col_bytes);
    float gscale = 0.0f;
    if constexpr (QUANT_MODE == 2) gscale = ldg_f32(a.ScalePtr);

    if (a.use_pdl) pdl_wait();

    const uint32_t step = ld_vol_u32(&a.state[0]);
    const uint32_t dirty_val = ld_vol_u32(&a.state[2 + ((step + 2u) & 3u)]);
    if (tid >= 32) bar_arrive_1(kTokThreads);

    const uint32_t cur = step & 3u;
    const uint32_t dirty = (step + 2u) & 3u;
    const int64_t tot_vecs = static_cast<int64_t>(M) * kVecsPerRow;
    const int64_t idx_vec = static_cast<int64_t>(tok) * kVecsPerRow + vi;

    const uint4 r0 = ldg_v4_coherent(res_tok + 0LL * (kHidden * 2LL) + col_bytes);
    const uint4 r1 = ldg_v4_coherent(res_tok + 1LL * (kHidden * 2LL) + col_bytes);
    const uint4 r2 = ldg_v4_coherent(res_tok + 2LL * (kHidden * 2LL) + col_bytes);
    const uint4 r3 = ldg_v4_coherent(res_tok + 3LL * (kHidden * 2LL) + col_bytes);
//@sm103
#ifdef OBAR_EARLY_READS
    const int64_t rank_stride = static_cast<int64_t>(M) * (kHidden * 2LL);
    const uint64_t cur_base = a.uc_buf + static_cast<uint64_t>(cur) * a.slot_bytes + tok_h_bytes + col_bytes;
    // The four-slot ring clears the slot two steps behind the current reads.
    uint32_t g0[NRANKS], g1[NRANKS], g2[NRANKS], g3[NRANKS];
    #pragma unroll
    for (int p = 0; p < NRANKS; ++p) {
        ld_vol_v4(cur_base + static_cast<int64_t>(p) * rank_stride, g0[p], g1[p], g2[p], g3[p]);
    }
#else
//@end
    const float4 pre4  = ldg_f4(a.Pre + static_cast<int64_t>(tok) * 4LL);
    const float4 post4 = ldg_f4(a.Post + static_cast<int64_t>(tok) * 4LL);
    const float4 c0    = ldg_f4(a.Comb + static_cast<int64_t>(tok) * 16LL + 0);
    const float4 c1    = ldg_f4(a.Comb + static_cast<int64_t>(tok) * 16LL + 4);
    const float4 c2    = ldg_f4(a.Comb + static_cast<int64_t>(tok) * 16LL + 8);
    const float4 c3    = ldg_f4(a.Comb + static_cast<int64_t>(tok) * 16LL + 12);
//@sm103
#endif
//@end

    const uint64_t dirty_slot = a.uc_buf + static_cast<uint64_t>(dirty) * a.slot_bytes;
    if (dirty_val > 0u) {
        const int64_t clear_v8 = static_cast<int64_t>(dirty_val) >> 1;
        for (int64_t c = idx_vec; c < clear_v8; c += tot_vecs) {
            stg_v8_na_val(dirty_slot + static_cast<uint64_t>(c) * 32ULL, kNegZero);
        }
    }

    if (tid < 32) {
        bar_sync_1(kTokThreads);
        if (tid == 0) {
            uint32_t prior = atom_acq_rel_gpu_add_u32(&a.state[1], 1u);
            finish_handover_compact<NRANKS>(a, step, prior);
            if (a.use_pdl) pdl_launch();
        }
    }

//@sm103
#ifdef OBAR_EARLY_READS
    const float4 pre4  = ldg_f4(a.Pre + static_cast<int64_t>(tok) * 4LL);
    const float4 post4 = ldg_f4(a.Post + static_cast<int64_t>(tok) * 4LL);
    const float4 c0    = ldg_f4(a.Comb + static_cast<int64_t>(tok) * 16LL + 0);
    const float4 c1    = ldg_f4(a.Comb + static_cast<int64_t>(tok) * 16LL + 4);
    const float4 c2    = ldg_f4(a.Comb + static_cast<int64_t>(tok) * 16LL + 8);
    const float4 c3    = ldg_f4(a.Comb + static_cast<int64_t>(tok) * 16LL + 12);
    uint32_t xw[4];
    lamport_poll_v4<NRANKS>(cur_base, rank_stride, xw, g0, g1, g2, g3);
#else
    const int64_t rank_stride = static_cast<int64_t>(M) * (kHidden * 2LL);
    const uint64_t cur_base = a.uc_buf + static_cast<uint64_t>(cur) * a.slot_bytes + tok_h_bytes + col_bytes;
    uint32_t xw[4];
    lamport_poll_v4<NRANKS>(cur_base, rank_stride, xw);
#endif
//@else
    const int64_t rank_stride = static_cast<int64_t>(M) * (kHidden * 2LL);
    const uint64_t cur_base = a.uc_buf + static_cast<uint64_t>(cur) * a.slot_bytes + tok_h_bytes + col_bytes;
    uint32_t xw[4];
    lamport_poll_v4<NRANKS>(cur_base, rank_stride, xw);
//@end

    const uint32_t rw0[4] = {r0.x, r0.y, r0.z, r0.w};
    const uint32_t rw1[4] = {r1.x, r1.y, r1.z, r1.w};
    const uint32_t rw2[4] = {r2.x, r2.y, r2.z, r2.w};
    const uint32_t rw3[4] = {r3.x, r3.y, r3.z, r3.w};
    uint32_t s0[4], s1[4], s2[4], s3[4], liw[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        mhc_post_4streams_f32x2(
            xw[p], rw0[p], rw1[p], rw2[p], rw3[p],
            post4, c0, c1, c2, c3,
            s0[p], s1[p], s2[p], s3[p]);
        liw[p] = collapse_pair_f32x2(s0[p], s1[p], s2[p], s3[p], pre4, sum_sq);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    if (tid == 0) mbar_expect_tx(mbar_addr, 4u * CTAS * kTokWarps);
    if (lane == 0) {
        uint32_t dst_slot = smem_u32addr(&s_all_red[me * kTokWarps + warp]);
        #pragma unroll
        for (int p = 0; p < CTAS; ++p) {
            st_async_dsmem_f32(dst_slot, mbar_addr, static_cast<uint32_t>(p), sum_sq);
        }
    }
    // the updated streams go out while the cluster's sums of squares are in flight
    stg_v4(reinterpret_cast<uint64_t>(ro_tok) + 0LL * (kHidden * 2LL) + col_bytes, s0[0], s0[1], s0[2], s0[3]);
    stg_v4(reinterpret_cast<uint64_t>(ro_tok) + 1LL * (kHidden * 2LL) + col_bytes, s1[0], s1[1], s1[2], s1[3]);
    stg_v4(reinterpret_cast<uint64_t>(ro_tok) + 2LL * (kHidden * 2LL) + col_bytes, s2[0], s2[1], s2[2], s2[3]);
    stg_v4(reinterpret_cast<uint64_t>(ro_tok) + 3LL * (kHidden * 2LL) + col_bytes, s3[0], s3[1], s3[2], s3[3]);
    mbar_wait_phase0(mbar_addr);

    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < CTAS * kTokWarps; ++i) total += s_all_red[i];
    const float rstd = rsqrt_cute(__fdiv_rn(total, static_cast<float>(kHidden)) + a.norm_eps);
    const uint32_t ww[4] = {w_bf.x, w_bf.y, w_bf.z, w_bf.w};
    uint32_t ow[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        ow[p] = norm_out_pair_f32x2(liw[p], ww[p], rstd);
    }
    stg_v4(reinterpret_cast<uint64_t>(a.Out) + tok_h_bytes + col_bytes, ow[0], ow[1], ow[2], ow[3]);

    if constexpr (QUANT_MODE == 2) {
        const uint32_t amax = bf16x2_absmax4(ow[0], ow[1], ow[2], ow[3]);
        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, amax, 1);
        uint32_t fp4_w = 0u, sf_b = 0u;
        nvfp4_block_8(amax, other, gscale, ow[0], ow[1], ow[2], ow[3], fp4_w, sf_b);
        reinterpret_cast<uint32_t*>(a.QOut + static_cast<int64_t>(tok) * (kHidden / 2))[vi] = fp4_w;
        if ((vi & 1) == 0) {
            a.SfOut[static_cast<int64_t>(tok) * (kHidden / 16) + (vi >> 1)] = static_cast<uint8_t>(sf_b);
        }
    }
}
"""
)


class _ObArArgs(ctypes.Structure):
    _fields_ = [
        ("A", ctypes.c_uint64), ("B", ctypes.c_uint64), ("S", ctypes.c_uint64), ("Res", ctypes.c_uint64),
        ("Post", ctypes.c_uint64), ("Comb", ctypes.c_uint64), ("Pre", ctypes.c_uint64), ("W", ctypes.c_uint64),
        ("ResOut", ctypes.c_uint64), ("Out", ctypes.c_uint64), ("QOut", ctypes.c_uint64), ("SfOut", ctypes.c_uint64),
        ("ScalePtr", ctypes.c_uint64), ("uc_buf", ctypes.c_uint64), ("mc_buf", ctypes.c_uint64),
        ("slot_bytes", ctypes.c_uint64), ("state", ctypes.c_uint64), ("norm_eps", ctypes.c_float), ("M", ctypes.c_int32),
        ("rank", ctypes.c_int32), ("use_pdl", ctypes.c_int32), ("flags", ctypes.c_int32),
    ]  # fmt: skip


# the kernel's argument layout (asserted at import: a drift fails loudly instead of corrupting arguments)
assert ctypes.sizeof(_ObArArgs) == 160

#: (O-B CTAs, CTAs per token, threads per CTA (the O-B chains use 8 of its 16 warps), row mode)
_OB_CTAS, _TOK_CTAS, _BLOCK, _ROW_MODE = 160, 4, 512, 0
#: SM103's O-B K warps per 8-column group: its SMs then hold the 160 O-B CTAs beside the token clusters in one wave
_SM103_K_WARPS = 2
#: launch flags: bit 0 reserved (always set), multimem stores (bit 3 clear)
_FLAGS = 1

_CACHE: dict = {}
_LOCK = threading.Lock()


def _block() -> int:
    """Threads per CTA: SM103's 4 column groups x `_SM103_K_WARPS` K warps, else `_BLOCK`."""
    return 4 * 32 * _SM103_K_WARPS if get_sm_version() == 103 else _BLOCK


def _name(nranks: int, quant_mode: int) -> str:
    return f"obar_ll_sm107_kernel<{nranks}, {quant_mode}, false, {_OB_CTAS}, {_TOK_CTAS}, {_block()}, {_ROW_MODE}>"


def _compile(dev_idx: int, nranks: int, quant_mode: int, early_reads: bool = False):
    """The kernel instance for (device, ranks, quantized copy, early peer reads) compiled for this GPU's architecture
    and loaded: (module, function)."""
    if early_reads and not (get_sm_version() == 103 and nranks == 8 and quant_mode == 2):
        raise ValueError("obar_sm107: the early peer reads are the SM103 eight-rank NVFP4 form")
    key = (dev_idx, nranks, quant_mode, bool(early_reads))
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            return hit
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        name = _name(nranks, quant_mode).encode()
        sm = get_sm_version()
        src = arch_source(_OBAR_SRC, sm)
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"obar_sm107.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"obar_sm107: nvrtcCreateProgram failed: {err}")
        try:
            (err,) = nvrtc.nvrtcAddNameExpression(prog, name)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"obar_sm107: nvrtcAddNameExpression failed: {err}")
            opts = [f"--gpu-architecture=sm_{sm}a".encode(), b"--std=c++17", b"-lineinfo"]
            if sm == 103:
                opts.append(f"-DOBAR_K_WARPS={_SM103_K_WARPS}".encode())
                if nranks == 8 and quant_mode == 2:
                    # the six-row TP8 boundary: convert the O-B weights while the O-A projection produces the input
                    opts.append(b"-DOBAR_PRE_DQ=1")
                if early_reads:
                    opts.append(b"-DOBAR_EARLY_READS=1")
            (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                _, size = nvrtc.nvrtcGetProgramLogSize(prog)
                log = bytearray(size)
                nvrtc.nvrtcGetProgramLog(prog, log)
                raise RuntimeError(f"obar_sm107 NVRTC failed: {log.decode(errors='replace')}")
            err, lowered = nvrtc.nvrtcGetLoweredName(prog, name)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"obar_sm107: nvrtcGetLoweredName failed: {err}")
            _, size = nvrtc.nvrtcGetCUBINSize(prog)
            cubin = bytearray(size)
            nvrtc.nvrtcGetCUBIN(prog, cubin)
        finally:
            nvrtc.nvrtcDestroyProgram(prog)
        lowered = (lowered if isinstance(lowered, bytes) else bytes(lowered)).rstrip(b"\x00")
        with torch.cuda.device(dev_idx):
            err, mod = cu.cuModuleLoadData(bytes(cubin))
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"obar_sm107: cuModuleLoadData failed: {err}")
            err, fn = cu.cuModuleGetFunction(mod, lowered)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"obar_sm107: cuModuleGetFunction failed: {err}")
            # SM107's decode chain shares one carveout; SM103's kernels keep the default
            if sm != 103:
                (err,) = cu.cuFuncSetAttribute(
                    fn,
                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    DECODE_CHAIN_SMEM_CARVEOUT,
                )
                if err != cu.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"obar_sm107: cuFuncSetAttribute failed: {err}")
        _CACHE[key] = (mod, fn)
        return _CACHE[key]


def obar_fits(nranks: int, hidden: int, k: int) -> bool:
    """Whether the kernel serves a fabric group of `nranks` ranks with an O-B of `hidden` x `k` (setup-free, shapes and
    device only): SM107, 2, 4 or 8 ranks, the 5120 x 1024 O-B shard. SM103 takes it on the six-row workspaces only."""
    return (
        get_sm_version() == 107
        and int(nranks) in (2, 4, 8)
        and int(hidden) == HIDDEN
        and int(k) == K
    )


def slot_bytes(nranks: int) -> int:
    """Bytes of one slot of the boundary's ring (`SLOT_ROWS` rows of every rank's BF16 partial, 4 KiB aligned)."""
    return (nranks * SLOT_ROWS * HIDDEN * 2 + 4095) // 4096 * 4096


def is_compiled(dev_idx: int, nranks: int, quant_mode: int, early_reads: bool = False) -> bool:
    return (dev_idx, nranks, quant_mode, bool(early_reads)) in _CACHE


def prime(nranks: int, early_reads: bool = False) -> None:
    """Compile the plain and the NVFP4-copy instances now (load time: a CUDA-graph capture cannot); `early_reads`:
    also the NVFP4 copy's early-read form."""
    if torch.cuda.is_current_stream_capturing():
        return
    for quant_mode in (0, 2):
        _compile(torch.cuda.current_device(), nranks, quant_mode)
    if early_reads:
        _compile(torch.cuda.current_device(), nranks, 2, early_reads=True)


def obar_forward(
    a_lat: torch.Tensor,
    b_w: torch.Tensor,
    s_lin: torch.Tensor,
    res: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    w: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    q_ptr: int,
    sf_ptr: int,
    scale_ptr: int,
    quant_mode: int,
    uc_buf: int,
    mc_buf: int,
    slot_bytes: int,
    state: torch.Tensor,
    norm_eps: float,
    rank: int,
    nranks: int,
    use_pdl: bool,
    early_reads: bool = False,
) -> None:
    """One launch over the `a_lat` token rows (1..`MAX_ROWS`): the O-B shard, the split boundary's operands, the
    optional NVFP4 copy (`quant_mode` 2) and the ring (`MnnvlLamportAllReduce.obar_ring`); `early_reads`: the six-row
    form that reads the peers before it clears the retired slot."""
    from cuda.bindings import driver as cu

    m = int(a_lat.shape[0])
    if early_reads and m != 6:
        raise ValueError("obar_sm107: the early peer reads take six rows")
    dev_idx = a_lat.device.index if a_lat.device.index is not None else torch.cuda.current_device()
    _, fn = _compile(dev_idx, nranks, quant_mode, early_reads)
    args = _ObArArgs(
        a_lat.data_ptr(), b_w.data_ptr(), s_lin.data_ptr(), res.data_ptr(), post.data_ptr(), comb.data_ptr(),
        pre.data_ptr(), w.data_ptr(), res_out.data_ptr(), out.data_ptr(), int(q_ptr), int(sf_ptr), int(scale_ptr),
        int(uc_buf), int(mc_buf), int(slot_bytes), state.data_ptr(), float(norm_eps), m, int(rank),
        1 if use_pdl else 0, _FLAGS,
    )  # fmt: skip
    ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(args))
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = _OB_CTAS + _TOK_CTAS * m, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = _block(), 1, 1
    cfg.sharedMemBytes = 0
    cfg.hStream = cu.CUstream(torch.cuda.current_stream(a_lat.device).cuda_stream)
    attrs = []
    if use_pdl:
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        attrs.append(attr)
    attr = cu.CUlaunchAttribute()
    attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = _TOK_CTAS, 1, 1
    attrs.append(attr)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    (err,) = cu.cuLaunchKernelEx(cfg, fn, ctypes.addressof(ptrs), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"obar_sm107 launch failed: {err}")
