// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// fuse_fmha.cuh -- the owned chunked-context FMHA of the dep8 target's global (NoPE) layers ("FUSE"), sm_107a.
// Head dim 64, 128 query heads over 16 KV heads (8 per group), paged FP8 (e4m3) K/V in pages of 32 tokens, e4m3 queries
// PRE-SCALED by the log2-form softmax scale c = s * log2(e) (the "query fold", done by the caller), BF16 output.
// Built by dep8_fuse_fmha.cu, which pins the served configuration of the knobs below before including this file.
//
// Knobs that change numerics:
//   FUSE=1  : queries pre-scaled (S' in exp2 units). With SM32 0 the softmax inner step was
//             x = rz_f16x2(S' + (POFF - m)) by ONE add.rz.ftz.f16x2.f32x2.f32x2 (SASS FHADD2) instead of
//             FFMA2 (s * c + nm) + F2FP. Requires the S accumulator in exp2 units, i.e. queries quantized upstream as
//             e4m3(Q * c), and bmm1[1] == 1.0. A precision change against a kernel that scales S in f32: not bitwise.
//   K64ID   : != 0 selects the sm_107a FP8 MMA with K = 64 per instruction. Same
//   products,
//             another accumulation grouping inside the tensor core: not bitwise to K64ID = 0, error equal to it.
//   KORD    : the order in which a unit's key tiles are processed (P = e4m3(2^(x - m + 8)) is rounded against the
//   running
//             max m of the tiles processed so far, so a key that dominates the row coarsens the P of every key
//             processed after it, down to e4m3's subnormal range or zero, while the keys processed before it keep full
//             precision): 0 = first-to-last (tile 0, 1, ..., the diagonal tile: the production kernel's order); 1 =
//             last-to-first (the diagonal tile first, tile 0 last; the former REV=1); 2 = "sink tile last": tiles 1, 2,
//             ..., the diagonal tile, then tile 0. A dominant key late in the visible
//                 range (the chunk, recent keys) is processed late, as in the production order, and an attention sink
//                 in tile 0 (BOS) is processed last, as in order 1.
//   F16C=1  : per-tile row-sum partials combined in f16, then f32.
//   SM32=1  : FP32 softmax, the stock sm_103a context kernel's recipe (its SASS: FFMA2 S * scale - m, one MUFU.EX2 f32
//   per
//             element; FUSE must not compute the softmax in a narrower format than the reference context
//             kernel): exponent argument x = fma(S', c, POFF - m c) in f32, 2^x by ex2.approx.ftz.f32 per element, P =
//             e4m3 of the f32 value (cvt.rn.satfinite.e4m3x2.f32), row sum of the f32 values in f32. Overrides FUSE's
//             f16 step and F16C. POFF defaults to log2(448) (P <= 448, the stock kernel's P scale) instead of 8.
//   LAZYF=1 : rescale factor 2^((m_old - m_new) c) computed only when the warp's running max moved.
// The others (DESC, PFAST, KVSPLIT, NSTGV, PEEL, TPGV, SUSP*, REGBAL, RSUM2) change scheduling, instruction selection
// or register allocation only:
//   RSUM2=1 : the SM32 row sum by packed f32x2 adds (add.rn.f32x2) into the same two accumulator pairs in the same
//   order
//             as the scalar adds: the same IEEE adds, half the instructions (bitwise equal to RSUM2 0).
//             The aliasing variant keeps the scalar adds.
//   REGBAL=1 (ctx lever fuse_regbal; default 0): setmaxnreg inside the role regions: warpgroup 2 (PV, QK, producer:
//             warps 8-11) gives registers back down to REGLO, the two softmax warpgroups take them up to REGHI (at
//             launch 168 x 384 = 64,512 = REGLO x 128 + 2 x REGHI x 128 for REGHI 224 / REGLO 56). Same instructions
//             and math: bitwise equal to REGBAL 0. With REGBAL 0 the
//             preprocessed kernel text is the served one: every REGBAL line below sits under #if REGBAL.
//
// Main loop: 12 warps: 0-7 softmax (2 warpgroups x 128 query rows), 8/9 = PV warp of warpgroup 0/1, 10 = one QK warp
// shared by both warpgroups, 11 = TMA producer. One P buffer per warpgroup in TMEM (separate from S, so S is released
// right after it is read), early S release, softmax (tcgen05.ld.red max, f16x2 exponent, ex2.approx.f16x2, cvt e4m3x2),
// conditional rescale of the thread's own O row, row sum on CUDA cores (f16x2 partial sums of 16 values over the f16
// 2^x before e4m3 rounding, combined per tile and accumulated in f32 across tiles).
//   * persistent static schedule over work units (request, KV head, 32 new tokens) from a host-built unit list: CTA b
//     runs units b, b + grid, b + 2 grid, ...; barriers count tiles globally so the QK warp and the producer run ahead
//     across unit boundaries;
//   * Q per unit by a 3-D TMA box (64 dims, 8 heads, 16 tokens) from q [tokens, 128, 64] (GQA packing, row
//     r = 8 * token + head), double-buffered across units; rows past the call's tokens read zeros (TMA bounds);
//   * paged K/V from the 4-D flat sub-page pool [sub-pages, 16, 32, 64] through block_tables [batch, 2, max_blocks]
//     (row 0 = K sub-page ids, row 1 = V sub-page ids), one TMA per 32-token page; pages wholly at/after kv_len are not
//     loaded; a page that ends inside kv_len has its V rows >= kv_len zeroed in SMEM before the MMA may read it (a
//     stale NaN there would poison O through 0 * NaN), and its K rows >= kv_len are masked like any key past a row's
//     limit;
//   * bottom-right chunked-causal mask (token t of a chunk sees keys [0, prefix + t]) on every tile that can hold a
//   masked
//     key for some row of the unit; rows past the chunk are computed but never stored;
//   * scale words read on the device: bmm1[1] (1.0 under FUSE), bmm2[0];
//   * epilogue: O / L * bmm2 -> BF16, written to out[token][head * 64 + d] with the caller's row stride.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>

#ifndef INSTR
#define INSTR 0 // 1 = per-warp phase clock sums (rec + 4 * grid: [grid][12 warps][8] long long)
#endif
#ifndef SM32
#define SM32 0 // 1 = FP32 softmax (f32 exponent argument, ex2.approx.ftz.f32, f32 row sum): the stock kernel's class
#endif
#ifndef POFF
#if SM32
#define POFF 8.807354922057604f // log2(448): P <= 448 (e4m3 max), the stock kernel's P scale
#else
#define POFF 8.0f // P = 2^(x - m + POFF): 8 -> P <= 256 with the exact max; 8.8 -> P <= 446 (e4m3 max 448)
#endif
#endif
#ifndef TAUL
#define TAUL                                                                                                           \
    0.0f // lazy max threshold (log2 units): keep the running max unless some row of the warp exceeds it by more
#endif
#ifndef MASKMODE
#define MASKMODE 0 // 1 = causal fix-up compiled out (timing control only; wrong on causal tiles)
#endif
// ---- scheduling knobs (all 0 = the base kernel)
#ifndef REV
#define REV 0 // legacy spelling of KORD 1 (KV tiles of a unit processed last-to-first); read only when KORD is unset
#endif
#ifndef KORD
#define KORD (REV ? 1 : 0) // key-tile order of a unit: 0 first-to-last, 1 last-to-first, 2 tiles 1 .. last, then tile 0
#endif
static_assert(KORD >= 0 && KORD <= 2, "KORD is 0, 1 or 2");
static_assert(
    !(SM32 && TAUL > 0.f), "SM32 sets P <= 448 (POFF = log2 448): a lazy max (TAUL > 0) would clamp P but not L");
#ifndef F16C
#define F16C 0 // 1 = per-tile row-sum partials combined in f16 (hadd2 x3, the fmha_mma loop), then f32
#endif
#ifndef DESC
#define DESC 0 // 1 = MMA warps use precomputed 32-bit descriptor words (one IADD per descriptor), unsigned ring math
#endif
#ifndef PFAST
#define PFAST 0 // 1 = producer fast path for tiles wholly below kv_len (no nvalid/partial bookkeeping)
#endif
#ifndef NSTGV
#define NSTGV 4 // K/V ring stages of variant 0
#endif
#ifndef KVSPLIT
#define KVSPLIT 0 // 1 = separate K-full / V-full stage barriers (QK waits for K only; PV waits for V)
#endif
#ifndef QKUNR
#define QKUNR 0 // 1 = QK warp's per-warpgroup loop fully unrolled
#endif
#ifndef SUSPQK
#define SUSPQK SUSP // wait style of the QK warp (1 = suspend-time hint, 0 = plain try_wait loop)
#endif
#ifndef SUSPPV
#define SUSPPV SUSP // wait style of the PV warps
#endif
#ifndef TPGV
#define TPGV 4 // producer block-table prefetch group (tiles)
#endif
#ifndef PEEL
#define PEEL 0 // 1 = masked KV steps of a unit run in their own loop; the hot loop has no causal branch
#endif
#ifndef LAZYF
#define LAZYF 0 // 1 = rescale factor 2^((m_old - m_new) c) computed only when the warp's max moved
#endif
#ifndef STX
#define STX 32 // P store width: 32 = one tcgen05.st x32; 8 = four x8 stores (smaller register tuples)
#endif
#ifndef FUSE
#define FUSE 0 // 1 = FHADD2 down-convert inner step on a pre-scaled S
#endif
#ifndef CTL_NOSUM
#define CTL_NOSUM 0 // 1 = timing control: no row sum (wrong output)
#endif
#ifndef RSUM2
#define RSUM2 0 // 1 = SM32 row sum by packed f32x2 adds (same adds, same order: bitwise)
#endif
#ifndef LDX
#define LDX 32 // S load width of the non-aliasing step: 32 (4 x LDTM.STAT.x32) or 128 (1 x LDTM.STAT.x128)
#endif
#ifndef ONLYV0
#define ONLYV0 1 // 1 = only variant 0 is compiled (faster builds); other variants return -20
#endif
#ifndef REGBAL
#define REGBAL 0 // 1 = setmaxnreg: warps 8-11 down to REGLO, softmax warps up to REGHI
#endif
#ifndef REGLO
#define REGLO 56
#endif
#ifndef REGHI
#define REGHI 224
#endif
#ifndef K64ID
#define K64ID 0u // != 0: the sm_107a FP8 MMA with K = 64 per instruction, selected by OR-ing this bit into the
#endif           //       instruction descriptor; QK = 1 instruction, PV = 2 instructions per 128-key tile

namespace
{

// ---------------------------------------------------------------- device helpers
__device__ __forceinline__ uint32_t su32(void const* p)
{
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ unsigned long long gtimer()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void ffma2s(float& d0, float& d1, float a0, float a1, float b, float c)
{
    asm("{.reg .b64 ra, rb, rc, rd;\n mov.b64 ra, {%2, %3};\n mov.b64 rb, {%4, %4};\n mov.b64 rc, {%5, %5};\n"
        " fma.rn.ftz.f32x2 rd, ra, rb, rc;\n mov.b64 {%0, %1}, rd;}\n"
        : "=f"(d0), "=f"(d1)
        : "f"(a0), "f"(a1), "f"(b), "f"(c));
}

__device__ __forceinline__ void fmul2s(float& d0, float& d1, float a0, float a1, float b)
{
    asm("{.reg .b64 ra, rb, rd;\n mov.b64 ra, {%2, %3};\n mov.b64 rb, {%4, %4};\n mul.rn.ftz.f32x2 rd, ra, rb;\n "
        "mov.b64 {%0, %1}, rd;}\n"
        : "=f"(d0), "=f"(d1)
        : "f"(a0), "f"(a1), "f"(b));
}

// {a0, a1} += {b0, b1}: two IEEE round-to-nearest f32 adds in one FADD2 (no ftz, as the scalar += it replaces)
__device__ __forceinline__ void fadd2acc(float& a0, float& a1, float b0, float b1)
{
    asm("{.reg .b64 ra, rb, rd;\n mov.b64 ra, {%0, %1};\n mov.b64 rb, {%2, %3};\n add.rn.f32x2 rd, ra, rb;\n mov.b64 "
        "{%0, %1}, rd;}\n"
        : "+f"(a0), "+f"(a1)
        : "f"(b0), "f"(b1));
}

__device__ __forceinline__ float ex2f(float x)
{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t ex2h2(uint32_t x)
{
    uint32_t y;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ uint32_t cvt_h2_f32(float hi, float lo)
{
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}

__device__ __forceinline__ uint32_t cvt_bf2_f32(float hi, float lo)
{
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}

__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b)
{
    uint32_t d;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ float h2sum_f32(uint32_t a)
{
    float lo, hi;
    asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;}\n"
        : "=f"(lo), "=f"(hi)
        : "r"(a));
    return lo + hi;
}

// rz_f16x2({a0, a1} + {b, b}) in one FHADD2.F16x2.F32x2.F32x2.FTZ.RZ (sm_107a; lo lane = a0, as cvt_h2_f32(a1, a0)).
// sm_103a has no f16x2 = f32x2 + f32x2 add: there the sum is truncated to f32 (add.rz.ftz.f32x2), then to f16
// (cvt.rz.f16x2.f32). Every f16 value is an f32 value, so truncating toward zero to f32 and then to f16 equals
// truncating the exact sum to f16 once (0 mismatches in 21.4 M pairs on GB300). The two forms differ where that sum is
// an f16 SUBNORMAL (|x| < 2^-14): sm_107a's FHADD2 .FTZ flushes such a result to the zero of its sign, the sm_103a
// form keeps it (every subnormal result is flushed on sm_107a, none on the
// split form). In the kernel x = S' + (POFF - m) lies there only when a score is within 2^-14 of m - POFF; ex2 then
// gives 0x3C00 (sm_107a, x = -0) vs 0x3BFF (sm_103a, x < 0): P is e4m3 1.0 either way, the f16 row-sum partial differs
// by 2^-11.
__device__ __forceinline__ uint32_t fhadd_dn(float a0, float a1, float b)
{
    uint32_t d;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030
    asm("{.reg .b64 ra, rb, rs;\n .reg .f32 s0, s1;\n mov.b64 ra, {%1, %2};\n mov.b64 rb, {%3, %3};\n"
        " add.rz.ftz.f32x2 rs, ra, rb;\n mov.b64 {s0, s1}, rs;\n cvt.rz.f16x2.f32 %0, s1, s0;}\n"
        : "=r"(d)
        : "f"(a0), "f"(a1), "f"(b));
#else
    asm("{.reg .b64 ra, rb;\n mov.b64 ra, {%1, %2};\n mov.b64 rb, {%3, %3};\n add.rz.ftz.f16x2.f32x2.f32x2 %0, ra, "
        "rb;}\n"
        : "=r"(d)
        : "f"(a0), "f"(a1), "f"(b));
#endif
    return d;
}

__device__ __forceinline__ uint32_t pack4_e4m3_f32(float a, float b, float c, float d)
{ // bytes a, b, c, d (low to high)
    uint32_t r;
    asm("{.reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n "
        "mov.b32 %0, {lo, hi};}\n"
        : "=r"(r)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return r;
}

__device__ __forceinline__ uint32_t pack4_e4m3_h2(uint32_t ab, uint32_t cd)
{
    uint32_t r;
    asm("{.reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n mov.b32 "
        "%0, {lo, hi};}\n"
        : "=r"(r)
        : "r"(ab), "r"(cd));
    return r;
}

// mbarrier
__device__ __forceinline__ void bar_init(uint32_t a, uint32_t n)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n));
}

__device__ __forceinline__ void bar_arrive_elect(uint32_t a)
{
    asm volatile(
        "{.reg .pred p;\n elect.sync _|p, 0xffffffff;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}" ::"r"(a)
        : "memory");
}

__device__ __forceinline__ void bar_arrive1(uint32_t a)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}

__device__ __forceinline__ void bar_expect_tx(uint32_t a, uint32_t tx)
{ // arrive + expect
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(tx) : "memory");
}

__device__ __forceinline__ void bar_expect_tx_only(uint32_t a, uint32_t tx)
{ // expect, no arrive
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(tx) : "memory");
}

__device__ __forceinline__ bool bar_try(uint32_t a, uint32_t ph)
{
    uint32_t ok;
    asm volatile("{.reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(ok)
                 : "r"(a), "r"(ph)
                 : "memory");
    return ok != 0;
}

__device__ __forceinline__ void bar_wait(uint32_t a, uint32_t ph)
{
    while (!bar_try(a, ph))
    {
    }
}

// try_wait with a suspend-time hint: the waiting warp is parked instead of re-issuing the probe (frees issue slots)
__device__ __forceinline__ bool bar_try_s(uint32_t a, uint32_t ph)
{
    uint32_t ok;
    asm volatile("{.reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(ok)
                 : "r"(a), "r"(ph), "r"(0x989680u)
                 : "memory");
    return ok != 0;
}
#ifndef SUSP
#define SUSP 0 // 1 = MMA-warp waits use the suspend-time hint (the producer always does)
#endif
__device__ __forceinline__ void bar_wait_s(uint32_t a, uint32_t ph)
{
    while (!bar_try_s(a, ph))
    {
    }
}

__device__ __forceinline__ void bar_wait_m(uint32_t a, uint32_t ph)
{
    if (SUSP)
        bar_wait_s(a, ph);
    else
        bar_wait(a, ph);
}

__device__ __forceinline__ void bar_wait_pv(uint32_t a, uint32_t ph)
{
    if (SUSPPV)
        bar_wait_s(a, ph);
    else
        bar_wait(a, ph);
}

__device__ __forceinline__ void bar_wait_qk(uint32_t a, uint32_t ph)
{
    if (SUSPQK)
        bar_wait_s(a, ph);
    else
        bar_wait(a, ph);
}

__device__ __forceinline__ void fence_after()
{
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void fence_before()
{
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void wait_ld()
{
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void wait_st()
{
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async()
{
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// TMEM ld/st
#define R16(o)                                                                                                         \
    "=r"(r[o + 0]), "=r"(r[o + 1]), "=r"(r[o + 2]), "=r"(r[o + 3]), "=r"(r[o + 4]), "=r"(r[o + 5]), "=r"(r[o + 6]),    \
        "=r"(r[o + 7]), "=r"(r[o + 8]), "=r"(r[o + 9]), "=r"(r[o + 10]), "=r"(r[o + 11]), "=r"(r[o + 12]),             \
        "=r"(r[o + 13]), "=r"(r[o + 14]), "=r"(r[o + 15])
#define W16(o)                                                                                                         \
    "r"(r[o + 0]), "r"(r[o + 1]), "r"(r[o + 2]), "r"(r[o + 3]), "r"(r[o + 4]), "r"(r[o + 5]), "r"(r[o + 6]),           \
        "r"(r[o + 7]), "r"(r[o + 8]), "r"(r[o + 9]), "r"(r[o + 10]), "r"(r[o + 11]), "r"(r[o + 12]), "r"(r[o + 13]),   \
        "r"(r[o + 14]), "r"(r[o + 15])

__device__ __forceinline__ void tld32(uint32_t ta, uint32_t* r)
{
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%"
        "29,%30,%31}, [%32];"
        : R16(0), R16(16)
        : "r"(ta));
}

__device__ __forceinline__ void tst32(uint32_t ta, uint32_t const* r)
{
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
        "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%"
        "30,%31,%32};" ::"r"(ta),
        W16(0), W16(16));
}

__device__ __forceinline__ void tldred32(uint32_t ta, uint32_t* r, float& m)
{
    asm volatile(
        "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%"
        "29,%30,%31}, %32, [%33];"
        : R16(0), R16(16), "=f"(m)
        : "r"(ta));
}

__device__ __forceinline__ void tldred128(uint32_t ta, uint32_t* r, float& m)
{
    asm volatile(
        "tcgen05.ld.red.sync.aligned.32x32b.x128.max.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%"
        "29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%"
        "56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%"
        "83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%"
        "108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, "
        "[%129];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]),
        "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]),
        "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]),
        "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]), "=r"(r[32]),
        "=r"(r[33]), "=r"(r[34]), "=r"(r[35]), "=r"(r[36]), "=r"(r[37]), "=r"(r[38]), "=r"(r[39]), "=r"(r[40]),
        "=r"(r[41]), "=r"(r[42]), "=r"(r[43]), "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]), "=r"(r[48]),
        "=r"(r[49]), "=r"(r[50]), "=r"(r[51]), "=r"(r[52]), "=r"(r[53]), "=r"(r[54]), "=r"(r[55]), "=r"(r[56]),
        "=r"(r[57]), "=r"(r[58]), "=r"(r[59]), "=r"(r[60]), "=r"(r[61]), "=r"(r[62]), "=r"(r[63]), "=r"(r[64]),
        "=r"(r[65]), "=r"(r[66]), "=r"(r[67]), "=r"(r[68]), "=r"(r[69]), "=r"(r[70]), "=r"(r[71]), "=r"(r[72]),
        "=r"(r[73]), "=r"(r[74]), "=r"(r[75]), "=r"(r[76]), "=r"(r[77]), "=r"(r[78]), "=r"(r[79]), "=r"(r[80]),
        "=r"(r[81]), "=r"(r[82]), "=r"(r[83]), "=r"(r[84]), "=r"(r[85]), "=r"(r[86]), "=r"(r[87]), "=r"(r[88]),
        "=r"(r[89]), "=r"(r[90]), "=r"(r[91]), "=r"(r[92]), "=r"(r[93]), "=r"(r[94]), "=r"(r[95]), "=r"(r[96]),
        "=r"(r[97]), "=r"(r[98]), "=r"(r[99]), "=r"(r[100]), "=r"(r[101]), "=r"(r[102]), "=r"(r[103]), "=r"(r[104]),
        "=r"(r[105]), "=r"(r[106]), "=r"(r[107]), "=r"(r[108]), "=r"(r[109]), "=r"(r[110]), "=r"(r[111]), "=r"(r[112]),
        "=r"(r[113]), "=r"(r[114]), "=r"(r[115]), "=r"(r[116]), "=r"(r[117]), "=r"(r[118]), "=r"(r[119]), "=r"(r[120]),
        "=r"(r[121]), "=r"(r[122]), "=r"(r[123]), "=r"(r[124]), "=r"(r[125]), "=r"(r[126]), "=r"(r[127]), "=f"(m)
        : "r"(ta));
}

// UMMA descriptors (SM100 format) and kind::f8f6f4 instruction descriptor
constexpr uint32_t SW64 = 4;

__device__ __forceinline__ uint64_t sdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t layout)
{
    uint64_t d = 0;
    d |= (uint64_t) ((saddr >> 4) & 0x3FFFu);
    d |= (uint64_t) ((lbo >> 4) & 0x3FFFu) << 16;
    d |= (uint64_t) ((sbo >> 4) & 0x3FFFu) << 32;
    d |= (uint64_t) 1u << 46;
    d |= (uint64_t) (layout & 7u) << 61;
    return d;
}

__host__ __device__ constexpr uint32_t idesc_f8(int M, int N, int bmn)
{
    return (1u << 4) | ((uint32_t) bmn << 16) | ((uint32_t) (N >> 3) << 17) | ((uint32_t) (M >> 4) << 24);
}

__device__ __forceinline__ void mma_ss(uint32_t dt, uint64_t ad, uint64_t bd, uint32_t id, uint32_t acc)
{
    asm volatile(
        "{.reg .pred p;\n setp.ne.b32 p, %4, 0;\n tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n}" ::"r"(
            dt),
        "l"(ad), "l"(bd), "r"(id), "r"(acc)
        : "memory");
}

__device__ __forceinline__ void mma_ts(uint32_t dt, uint32_t at, uint64_t bd, uint32_t id, uint32_t acc)
{
    asm volatile(
        "{.reg .pred p;\n setp.ne.b32 p, %4, 0;\n tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, p;\n}" ::
            "r"(dt),
        "r"(at), "l"(bd), "r"(id), "r"(acc)
        : "memory");
}

// descriptor as two 32-bit words: lo = start>>4 | (lbo>>4)<<16 ; hi = sbo>>4 | 1<<14 | layout<<29 (same bits as sdesc)
__host__ __device__ constexpr uint32_t dhi(uint32_t sbo, uint32_t layout)
{
    return ((sbo >> 4) & 0x3FFFu) | (1u << 14) | ((layout & 7u) << 29);
}

__device__ __forceinline__ uint32_t dlo(uint32_t saddr, uint32_t lbo)
{
    return ((saddr >> 4) & 0x3FFFu) | (((lbo >> 4) & 0x3FFFu) << 16);
}

__device__ __forceinline__ void mma_ss_w(
    uint32_t dt, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, uint32_t id, uint32_t acc)
{
    asm volatile(
        "{.reg .pred p;\n .reg .b64 da, db;\n mov.b64 da, {%1, %2};\n mov.b64 db, {%3, %4};\n setp.ne.b32 p, %6, 0;\n"
        " tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, p;\n}" ::"r"(dt),
        "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "r"(id), "r"(acc)
        : "memory");
}

__device__ __forceinline__ void mma_ts_w(
    uint32_t dt, uint32_t at, uint32_t blo, uint32_t bhi, uint32_t id, uint32_t acc)
{
    asm volatile(
        "{.reg .pred p;\n .reg .b64 db;\n mov.b64 db, {%2, %3};\n setp.ne.b32 p, %5, 0;\n"
        " tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], db, %4, p;\n}" ::"r"(dt),
        "r"(at), "r"(blo), "r"(bhi), "r"(id), "r"(acc)
        : "memory");
}

__device__ __forceinline__ void umma_commit(uint32_t bar)
{
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void tma_load_3d(uint32_t dst, void const* map, int c0, int c1, int c2, uint32_t bar)
{
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
        "[%5];" ::"r"(dst),
        "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(bar)
        : "memory");
}

__device__ __forceinline__ void tma_load_4d(uint32_t dst, void const* map, int c0, int c1, int c2, int c3, uint32_t bar)
{
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, "
        "%5}], [%6];" ::"r"(dst),
        "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar)
        : "memory");
}

} // namespace

// ---------------------------------------------------------------- kernel
struct alignas(64) OfParams
{
    CUtensorMap qmap;  // 3-D (64 B, 128 heads, tokens) e4m3, box (64, 8, 16), SWIZZLE_64B
    CUtensorMap kvmap; // 4-D (64 B, 32 tokens, 16 KV heads, sub-pages) e4m3, box (64, 32, 1, 1), SWIZZLE_64B
    int const* btab;   // [batch][2][maxb]
    int4 const* reqs;  // per request {q_off, ntok, kv_len, -}
    int4 const* units; // per unit {req, kvh, t0, -}
    float const* bmm1; // [2]
    float const* bmm2; // [1]
    uint16_t* out;     // bf16 [tokens][out_stride]
    long long* rec;    // nullable, [grid][4]
    int maxb, nunits, out_stride, flags;
};

// ALIAS = 0: P in its own TMEM columns (early S release). ALIAS = 1: P written over the first KT/4
// columns of S (production / FA4 structure): QK(j+1) waits for PV(j); needed for KT = 192 (TMEM: 2 x (192 + 48 + 64) >
// 512).
template <int KT, int NSTG, int ALIAS = 0>
struct KC
{
    static constexpr int NL = KT / 32, NP = KT / 4, NPG = KT / 32;
    static constexpr int SC = 0, PC = ALIAS ? 0 : KT, OC = ALIAS ? ((KT + 31) & ~31) : ((KT + KT / 4 + 31) & ~31),
                         WGC = (OC + 64 + 31) & ~31;
    static constexpr uint32_t QB = 8192u, QOFF = 0, SOFF = 4u * QB, STG = 2u * KT * 64u, VOFF = KT * 64u;
    static constexpr uint32_t SMEM = SOFF + NSTG * STG + 1024u;
    static_assert(2 * WGC <= 512, "TMEM");
    static_assert(K64ID == 0u || DESC, "K = 64 MMAs are issued on the descriptor-word path only");
    static_assert(!ALIAS || KORD == 0, "the aliasing variants read key tiles first-to-last only");
};

struct UInfo
{
    int req, kvh, t0, ntok, q_off, kv_len, prefix, ntile, m0;
};

template <int KT>
__device__ __forceinline__ UInfo uinfo(OfParams const& p, int u)
{
    const int4 un = __ldg(p.units + u);
    const int4 rq = __ldg(p.reqs + un.x);
    UInfo f;
    f.req = un.x;
    f.kvh = un.y;
    f.t0 = un.z;
    f.q_off = rq.x;
    f.ntok = rq.y;
    f.kv_len = rq.z;
    f.prefix = rq.z - rq.y;
    int const last = min(f.t0 + 31, f.ntok - 1);
    f.ntile = (f.prefix + last) / KT + 1; // tiles covering keys [0, prefix + last]
    f.m0 = (f.prefix + f.t0 + 1) / KT;    // first tile in which some row of the unit has a masked key
    return f;
}

// key tile read by processing step j of a unit of ntile tiles (KORD); steps past the unit (the producer's block-table
// prefetch) map to some tile of the unit, so their table reads stay inside the request's row
__device__ __forceinline__ int key_tile(int j, int ntile)
{
    if (KORD == 1)
        return ntile - 1 - j;
    if (KORD == 2)
        return j + 1 < ntile ? j + 1 : 0;
    return j;
}

template <int KT, int NSTG, int ALIAS>
__global__ void __launch_bounds__(384, 1) ofmha_kernel(const __grid_constant__ OfParams p)
{
    using C = KC<KT, NSTG, ALIAS>;
    constexpr int NL = C::NL, NP = C::NP, NPG = C::NPG;
    extern __shared__ uint8_t smem_raw[];
    __shared__ uint32_t tbase_s;
    __shared__ __align__(8) unsigned long long bF[2], bSE[2], bPF[2], bPD[2], bSF[NSTG], bSEM[NSTG], bQF[2], bQE[2], bZ,
        bVF[NSTG];
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    long long const c0 = clock64();
    long long ia[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    unsigned ic = 0;
    auto tk = [&](int slot)
    {
        if (INSTR)
        {
            const unsigned n = (unsigned) clock();
            ia[slot] += (long long) (n - ic);
            ic = n;
        }
    };
    auto tk0 = [&]()
    {
        if (INSTR)
            ic = (unsigned) clock();
    };
    unsigned long long const t0g = gtimer();
    const uint32_t sraw = su32(smem_raw), sb = (sraw + 1023u) & ~1023u;
    uint8_t* smem = smem_raw + (sb - sraw);
    // never-written ring stages must hold finite bytes (a skipped page keeps the stage's previous contents)
    for (uint32_t i = threadIdx.x; i < NSTG * C::STG / 16u; i += blockDim.x)
        reinterpret_cast<uint4*>(smem + C::SOFF)[i] = make_uint4(0u, 0u, 0u, 0u);
    fence_proxy_async();
    if (warp == 0)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(su32(&tbase_s)));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (threadIdx.x == 0)
    {
        for (int g = 0; g < 2; g++)
        {
            bar_init(su32(&bF[g]), 1);
            bar_init(su32(&bSE[g]), 4);
            bar_init(su32(&bPF[g]), 4);
            bar_init(su32(&bPD[g]), 1);
            bar_init(su32(&bQF[g]), 1);
            bar_init(su32(&bQE[g]), 1);
        }
        for (int s = 0; s < NSTG; s++)
        {
            bar_init(su32(&bSF[s]), 1);
            bar_init(su32(&bSEM[s]), 2);
            if (KVSPLIT)
                bar_init(su32(&bVF[s]), 1);
        }
        bar_init(su32(&bZ), 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    fence_before();
    __syncthreads();
    fence_after();
    const uint32_t tb = tbase_s;
    constexpr uint32_t ID_QK = idesc_f8(128, KT, 0), ID_PV = idesc_f8(128, 64, 1);
    int const G = gridDim.x;

    constexpr uint32_t DHI_K = dhi(512u, SW64);
#if REGBAL
    static_assert(REGLO % 8 == 0 && REGHI % 8 == 0 && REGLO * 128 + 2 * REGHI * 128 <= 65536, "REGBAL budget");
    if (warp >= 8)
    { // warpgroup 2 (PV, QK, producer): setmaxnreg inside the role region (placed before the role
      // dispatch, ptxas applies REGLO to every role: 832 B of spill)
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REGLO));
#endif
        if (warp == 10)
        {
            // ------------------------------------------------ QK warp (shared by both warpgroups), runs one tile ahead
            const uint32_t qlo0 = dlo(sb + C::QOFF, 16u), klo0 = dlo(sb + C::SOFF, 16u);
            auto issue = [&](int qb, int st, int g) { // lane 0
                const uint32_t S = tb + (uint32_t) (g * C::WGC) + C::SC;
                if (DESC)
                {
                    const uint32_t ql = qlo0 + (uint32_t) (qb * 2 + g) * (C::QB >> 4),
                                   kl = klo0 + (uint32_t) st * (C::STG >> 4);
                    if (K64ID != 0u)
                    { // one K = 64 instruction covers the whole 64-byte head dim
                        mma_ss_w(S, ql, DHI_K, kl, DHI_K, ID_QK | K64ID, 0u);
                    }
                    else
                    {
                        mma_ss_w(S, ql, DHI_K, kl, DHI_K, ID_QK, 0u);
                        mma_ss_w(S, ql + 2u, DHI_K, kl + 2u, DHI_K, ID_QK, 1u);
                    }
                }
                else
                {
                    const uint32_t qa = sb + C::QOFF + (uint32_t) (qb * 2 + g) * C::QB;
                    const uint32_t ka = sb + C::SOFF + (uint32_t) st * C::STG;
#pragma unroll
                    for (int kk = 0; kk < 2; kk++)
                        mma_ss(S, sdesc(qa + 32u * kk, 16u, 512u, SW64), sdesc(ka + 32u * kk, 16u, 512u, SW64), ID_QK,
                            (uint32_t) kk);
                }
                umma_commit(su32(&bF[g]));
            };
            int u = blockIdx.x;
            if (u < p.nunits)
            {
                UInfo f = uinfo<KT>(p, u);
                int ul = 0, j = 0, gt = 0;
                bar_wait(su32(&bQF[0]), 0u);
                bar_wait(su32(&bSF[0]), 0u);
                fence_after();
                if (lane == 0)
                {
                    issue(0, 0, 0);
                    issue(0, 0, 1);
                    if (f.ntile == 1)
                        umma_commit(su32(&bQE[0]));
                }
                __syncwarp();
#pragma unroll 1
                while (true)
                {
                    int u2 = u, j2 = j + 1, ul2 = ul;
                    UInfo f2 = f;
                    if (j2 == f.ntile)
                    {
                        u2 = u + G;
                        j2 = 0;
                        ul2 = ul + 1;
                        if (u2 < p.nunits)
                            f2 = uinfo<KT>(p, u2);
                    }
                    if (u2 >= p.nunits)
                        break;
                    int const gt2 = gt + 1, st2 = (int) ((unsigned) gt2 % (unsigned) NSTG);
#if QKUNR
#pragma unroll
#else
#pragma unroll 1
#endif
                    for (int g = 0; g < 2; g++)
                    {
                        tk0();
                        if (ALIAS)
                            bar_wait_qk(
                                su32(&bPD[g]), (uint32_t) (gt & 1)); // PV(gt) done: S/P columns of warpgroup g free
                        else
                            bar_wait_qk(su32(&bSE[g]), (uint32_t) (gt & 1)); // S(gt) of warpgroup g is in registers
                        tk(0);
                        if (g == 0)
                        {
                            if (j2 == 0)
                                bar_wait_qk(su32(&bQF[ul2 & 1]), (uint32_t) ((ul2 >> 1) & 1));
                            bar_wait_qk(su32(&bSF[st2]), ((unsigned) gt2 / (unsigned) NSTG) & 1u);
                        }
                        fence_after();
                        tk(1);
                        if (lane == 0)
                        {
                            issue(ul2 & 1, st2, g);
                            if (g == 1 && j2 == f2.ntile - 1)
                                umma_commit(su32(&bQE[ul2 & 1]));
                        }
                        __syncwarp();
                        tk(2);
                    }
                    u = u2;
                    j = j2;
                    ul = ul2;
                    gt = gt2;
                    f = f2;
                }
            }
        }
        else if (warp == 8 || warp == 9)
        {
            // ------------------------------------------------ PV warp of warpgroup g
            int const g = warp - 8;
            const uint32_t P = tb + (uint32_t) (g * C::WGC) + C::PC, O = tb + (uint32_t) (g * C::WGC) + C::OC;
            const uint32_t vlo0 = dlo(sb + C::SOFF + C::VOFF, 512u);
            int gt = 0;
#pragma unroll 1
            for (int u = blockIdx.x; u < p.nunits; u += G)
            {
                const UInfo f = uinfo<KT>(p, u);
#pragma unroll 1
                for (int j = 0; j < f.ntile; j++, gt++)
                {
                    tk0();
                    bar_wait_pv(su32(&bPF[g]), (uint32_t) (gt & 1));
                    if (KVSPLIT)
                        bar_wait_pv(su32(&bVF[(unsigned) gt % (unsigned) NSTG]),
                            ((unsigned) gt / (unsigned) NSTG) & 1u); // V of tile gt
                    fence_after();
                    tk(0);
                    if (lane == 0)
                    {
                        const uint32_t st = (unsigned) gt % (unsigned) NSTG;
                        if (DESC)
                        {
                            const uint32_t vl = vlo0 + st * (C::STG >> 4);
                            if (K64ID != 0u)
                            { // K = 64 keys per instruction: 16 P columns, 4 KB of V
#pragma unroll
                                for (int kk = 0; kk < NL / 2; kk++)
                                    mma_ts_w(O, P + 16u * kk, vl + 256u * kk, DHI_K, ID_PV | K64ID,
                                        (j > 0 || kk > 0) ? 1u : 0u);
                            }
                            else
                            {
#pragma unroll
                                for (int kk = 0; kk < NL; kk++)
                                    mma_ts_w(O, P + 8u * kk, vl + 128u * kk, DHI_K, ID_PV, (j > 0 || kk > 0) ? 1u : 0u);
                            }
                        }
                        else
                        {
                            const uint32_t va = sb + C::SOFF + st * C::STG + C::VOFF;
#pragma unroll
                            for (int kk = 0; kk < NL; kk++)
                                mma_ts(O, P + 8u * kk, sdesc(va + 2048u * kk, 512u, 512u, SW64), ID_PV,
                                    (j > 0 || kk > 0) ? 1u : 0u);
                        }
                        umma_commit(su32(&bPD[g]));
                        umma_commit(su32(&bSEM[st]));
                    }
                    __syncwarp();
                    tk(1);
                }
            }
        }
        else if (warp == 11)
        {
            // ------------------------------------------------ producer: Q per unit, K/V per tile (TMA per 32-token
            // page) Lane 0 only (fewer issue slots on the SMSP it shares with two softmax warps). Block-table entries
            // are prefetched one group of TPG tiles ahead into registers, so no tile waits on a dependent global load
            // (without it the producer spent about 1,580 clk per tile outside its stage wait); its waits carry the
            // suspend-time hint.
            if (lane == 0)
            {
                constexpr int TPG = TPGV;
                int gt = 0, ul = 0, zc = 0;
#pragma unroll 1
                for (int u = blockIdx.x; u < p.nunits; u += G, ul++)
                {
                    const UInfo f = uinfo<KT>(p, u);
                    int const qb = ul & 1;
                    if (ul >= 2)
                        bar_wait_s(su32(&bQE[qb]), (uint32_t) (((ul >> 1) - 1) & 1));
                    bar_expect_tx(su32(&bQF[qb]), 2u * C::QB);
                    for (int g = 0; g < 2; g++)
                        tma_load_3d(sb + C::QOFF + (uint32_t) (qb * 2 + g) * C::QB, &p.qmap, 0, 8 * f.kvh,
                            f.q_off + f.t0 + 16 * g, su32(&bQF[qb]));
                    int const* bk = p.btab + (size_t) f.req * 2 * p.maxb;
                    int const* bv = bk + p.maxb;
                    int const emax = p.maxb - 1;
                    // block-table entry of page pg of processing step j (step j reads key tile key_tile(j, ntile))
                    auto ent = [&](int j, int pg)
                    {
                        const int jt = key_tile(j, f.ntile);
                        return min(max(jt * NPG + pg, 0), emax);
                    };
                    int kc[TPG][NPG], vc[TPG][NPG], kn[TPG][NPG], vn[TPG][NPG];
#pragma unroll
                    for (int jj = 0; jj < TPG; jj++)
#pragma unroll
                        for (int pg = 0; pg < NPG; pg++)
                        {
                            int const e = ent(jj, pg), e2 = ent(TPG + jj, pg);
                            kc[jj][pg] = __ldg(bk + e);
                            vc[jj][pg] = __ldg(bv + e);
                            kn[jj][pg] = __ldg(bk + e2);
                            vn[jj][pg] = __ldg(bv + e2);
                        }
#pragma unroll 1
                    for (int jg = 0; jg < f.ntile; jg += TPG)
                    {
#pragma unroll
                        for (int jj = 0; jj < TPG; jj++)
                        {
                            int const j = jg + jj;
                            if (j >= f.ntile)
                                break;
                            int const st = (int) ((unsigned) gt % (unsigned) NSTG);
                            tk0();
                            if (gt >= NSTG)
                                bar_wait_s(su32(&bSEM[st]), (((unsigned) gt / (unsigned) NSTG) - 1u) & 1u);
                            tk(0);
                            const uint32_t dst = sb + C::SOFF + (uint32_t) st * C::STG;
                            int const key0 = key_tile(j, f.ntile) * KT;
                            const uint32_t kbar = su32(&bSF[st]), vbar = KVSPLIT ? su32(&bVF[st]) : kbar;
                            if (PFAST && key0 + KT <= f.kv_len)
                            { // every page of the tile is wholly below kv_len
                                if (KVSPLIT)
                                {
                                    bar_expect_tx(kbar, C::VOFF);
                                    bar_expect_tx(vbar, C::VOFF);
                                }
                                else
                                    bar_expect_tx(kbar, C::STG);
#pragma unroll
                                for (int pg = 0; pg < NPG; pg++)
                                {
                                    tma_load_4d(dst + 2048u * pg, &p.kvmap, 0, 0, f.kvh, kc[jj][pg], kbar);
                                    tma_load_4d(dst + C::VOFF + 2048u * pg, &p.kvmap, 0, 0, f.kvh, vc[jj][pg], vbar);
                                }
                                gt++;
                                tk(1);
                                continue;
                            }
                            int const nvalid = min(
                                NPG, (f.kv_len - key0 + 31) / 32); // pages holding at least one key < kv_len (>= 1)
                            int const rem = f.kv_len - (key0 + 32 * (nvalid - 1)); // valid keys in the last loaded page
                            bool const partial = rem < 32;
                            if (KVSPLIT)
                            {
                                bar_expect_tx(kbar, 2048u * (uint32_t) nvalid);
                                const uint32_t vb = 2048u * (uint32_t) (nvalid - (partial ? 1 : 0));
                                if (!partial)
                                    bar_expect_tx(vbar, vb);
                                else
                                    bar_expect_tx_only(vbar, vb);
                            }
                            else
                            {
                                const uint32_t bytes
                                    = 2048u * (uint32_t) nvalid + 2048u * (uint32_t) (nvalid - (partial ? 1 : 0));
                                if (!partial)
                                    bar_expect_tx(kbar, bytes);
                                else
                                    bar_expect_tx_only(kbar, bytes);
                            }
#pragma unroll
                            for (int pg = 0; pg < NPG; pg++)
                            {
                                if (pg >= nvalid)
                                    break; // pages wholly past kv_len are never loaded
                                tma_load_4d(dst + 2048u * pg, &p.kvmap, 0, 0, f.kvh, kc[jj][pg], kbar);
                                if (partial && pg == nvalid - 1)
                                {
                                    bar_expect_tx(su32(&bZ), 2048u);
                                    tma_load_4d(
                                        dst + C::VOFF + 2048u * pg, &p.kvmap, 0, 0, f.kvh, vc[jj][pg], su32(&bZ));
                                }
                                else
                                {
                                    tma_load_4d(dst + C::VOFF + 2048u * pg, &p.kvmap, 0, 0, f.kvh, vc[jj][pg], vbar);
                                }
                            }
                            if (partial)
                            { // stale V rows >= kv_len in the last page: zero them (0 * NaN would poison O), then
                              // release
                                bar_wait(su32(&bZ), (uint32_t) (zc & 1));
                                zc++;
                                uint4* vrow = reinterpret_cast<uint4*>(smem + C::SOFF + (uint32_t) st * C::STG + C::VOFF
                                    + 2048u * (nvalid - 1) + 64u * rem);
                                for (int i = 0; i < (32 - rem) * 4; i++)
                                    vrow[i] = make_uint4(0u, 0u, 0u, 0u);
                                fence_proxy_async();
                                bar_arrive1(vbar);
                            }
                            gt++;
                            tk(1);
                        }
                        // rotate the prefetch: next group -> current, load the group after it
#pragma unroll
                        for (int jj = 0; jj < TPG; jj++)
#pragma unroll
                            for (int pg = 0; pg < NPG; pg++)
                            {
                                kc[jj][pg] = kn[jj][pg];
                                vc[jj][pg] = vn[jj][pg];
                                int const e2 = ent(jg + 2 * TPG + jj, pg);
                                kn[jj][pg] = __ldg(bk + e2);
                                vn[jj][pg] = __ldg(bv + e2);
                            }
                    }
                }
            }
            __syncwarp();
#if REGBAL
        }
#endif
    }
    else
    {
#if REGBAL
        asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REGHI));
#endif
        // ------------------------------------------------ softmax warps (warp w: warpgroup w / 4, TMEM lanes 32 * (w %
        // 4) ...)
        int const g = warp >> 2, r = 32 * (warp & 3) + lane;
        const uint32_t lane_off = (uint32_t) (32 * (warp & 3)) << 16;
        const uint32_t gcol = (uint32_t) (g * C::WGC);
        const uint32_t saddr = tb + lane_off + gcol + C::SC, paddr = tb + lane_off + gcol + C::PC,
                       oaddr = tb + lane_off + gcol + C::OC;
        float const c = __ldg(p.bmm1 + 1), bm2 = __ldg(p.bmm2);
        uint32_t s[KT];
        uint32_t pw[NP];
        float mred[NL];
        int gt = 0;
#pragma unroll 1
        for (int u = blockIdx.x; u < p.nunits; u += G)
        {
            const UInfo f = uinfo<KT>(p, u);
            int const trow = f.t0 + 16 * g + (r >> 3);
            bool const valid = trow < f.ntok;
            int const pos = f.prefix + min(trow, f.ntok - 1); // this row sees keys [0, pos]
            float mrun = -1e30f, sumL = 0.f;
            auto step = [&](int j, auto mc) { // one KV step of the non-aliasing variant; mc: causal fix-up compiled in
                constexpr int MC = decltype(mc)::value; // 0 = never, 1 = always, 2 = runtime test
                tk0();
                bar_wait(su32(&bF[g]), (uint32_t) (gt & 1));
                fence_after();
                tk(0);
                const int jt = key_tile(j, f.ntile); // key tile of this step
                // one load instruction form for every tile (two different LDTM definitions of s[] merged by a branch
                // made ptxas copy the 128-register tuple every tile); causal tiles are fixed up in place.
                float mm;
                if constexpr (LDX == 128 && KT == 128)
                {
                    tldred128(saddr, s, mm);
                    wait_ld();
                }
                else
                {
#pragma unroll
                    for (int jj = 0; jj < NL; jj++)
                        tldred32(saddr + 32 * jj, s + 32 * jj, mred[jj]);
                    wait_ld();
                    mm = mred[0];
#pragma unroll
                    for (int jj = 1; jj < NL; jj++)
                        mm = fmaxf(mm, mred[jj]);
                }
                if (MASKMODE == 0 && (MC == 1 || (MC == 2 && jt >= f.m0)))
                { // causal tile: -inf past the row's last key, max over the kept values
                    const int lim = pos - jt * KT;
                    mm = -INFINITY;
#pragma unroll
                    for (int i = 0; i < KT; i++)
                    {
                        const float v = (i <= lim) ? __uint_as_float(s[i]) : -INFINITY;
                        s[i] = __float_as_uint(v);
                        mm = fmaxf(mm, v);
                    }
                }
                bar_arrive_elect(su32(&bSE[g])); // S-empty(gt)
                tk(1);
                float mnew = fmaxf(mrun, mm);
                const bool any = __any_sync(0xffffffffu, TAUL > 0.f ? ((mm - mrun) * c > TAUL) : (mnew > mrun));
                if (TAUL > 0.f && !any)
                    mnew = mrun; // lazy: P may reach 2^(POFF + TAUL)
                const float mold = mrun;
                const float fsc = LAZYF ? 1.0f : ex2f((mrun - mnew) * c);
                mrun = mnew;
                const float nm = fmaf(-mrun, c, POFF);
                uint32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
                float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f; // SM32 row-sum partials
#pragma unroll
                for (int q = 0; q < NP; q++)
                {
                    if constexpr (SM32)
                    { // FP32 softmax: x = fma(S', c, nm) (c == 1 under FUSE: exact), 2^x per element in f32
                        float x[4];
                        ffma2s(x[0], x[1], __uint_as_float(s[4 * q]), __uint_as_float(s[4 * q + 1]), c, nm);
                        ffma2s(x[2], x[3], __uint_as_float(s[4 * q + 2]), __uint_as_float(s[4 * q + 3]), c, nm);
#pragma unroll
                        for (int e = 0; e < 4; e++)
                            x[e] = ex2f(x[e]);
                        if (!CTL_NOSUM && RSUM2)
                        {
                            if (q & 1)
                            {
                                fadd2acc(f2, f3, x[0], x[1]);
                                fadd2acc(f2, f3, x[2], x[3]);
                            }
                            else
                            {
                                fadd2acc(f0, f1, x[0], x[1]);
                                fadd2acc(f0, f1, x[2], x[3]);
                            }
                        }
                        else if (!CTL_NOSUM)
                        {
                            if (q & 1)
                            {
                                f2 += x[0];
                                f3 += x[1];
                                f2 += x[2];
                                f3 += x[3];
                            }
                            else
                            {
                                f0 += x[0];
                                f1 += x[1];
                                f0 += x[2];
                                f1 += x[3];
                            }
                        }
                        pw[q] = pack4_e4m3_f32(x[0], x[1], x[2], x[3]);
                        continue;
                    }
                    uint32_t he[2];
#pragma unroll
                    for (int h = 0; h < 2; h++)
                    {
                        const int i = 4 * q + 2 * h;
                        if (FUSE)
                        { // S' already in exp2 units: x = rz_f16(S' + (POFF - m)), one FHADD2 (c == 1 by contract)
                            he[h] = ex2h2(fhadd_dn(__uint_as_float(s[i]), __uint_as_float(s[i + 1]), nm));
                        }
                        else
                        {
                            float x0, x1;
                            ffma2s(x0, x1, __uint_as_float(s[i]), __uint_as_float(s[i + 1]), c, nm);
                            he[h] = ex2h2(cvt_h2_f32(x1, x0));
                        }
                    }
                    if (!CTL_NOSUM)
                    {
                        if (q & 1)
                        {
                            h2 = q == 1 ? he[0] : hadd2(h2, he[0]);
                            h3 = q == 1 ? he[1] : hadd2(h3, he[1]);
                        }
                        else
                        {
                            h0 = q == 0 ? he[0] : hadd2(h0, he[0]);
                            h1 = q == 0 ? he[1] : hadd2(h1, he[1]);
                        }
                    }
                    pw[q] = pack4_e4m3_h2(he[0], he[1]);
                }
                float tsum = CTL_NOSUM ? 1.0f
                    : SM32             ? (f0 + f1) + (f2 + f3)
                    : F16C             ? h2sum_f32(hadd2(hadd2(h0, h1), hadd2(h2, h3)))
                                       : (h2sum_f32(h0) + h2sum_f32(h1)) + (h2sum_f32(h2) + h2sum_f32(h3));
#pragma unroll
                for (int q = 0; q < NP; q++)
                    asm volatile("" : "+r"(pw[q]));
                asm volatile("" : "+f"(tsum));
                tk(2);
                if (gt >= 1)
                    bar_wait(su32(&bPD[g]), (uint32_t) ((gt - 1) & 1)); // PV(gt-1) done: P buffer free, O settled
                fence_after();
                float fsc2 = fsc;
                if (LAZYF && any)
                    fsc2 = ex2f((mold - mnew) * c);
                if (any && j >= 1)
                { // rescale own O row
                    const float fsc = fsc2;
                    uint32_t ov[64];
                    tld32(oaddr, ov);
                    tld32(oaddr + 32, ov + 32);
                    wait_ld();
#pragma unroll
                    for (int i = 0; i < 64; i += 2)
                    {
                        float a0, a1;
                        fmul2s(a0, a1, __uint_as_float(ov[i]), __uint_as_float(ov[i + 1]), fsc);
                        ov[i] = __float_as_uint(a0);
                        ov[i + 1] = __float_as_uint(a1);
                    }
                    tst32(oaddr, ov);
                    tst32(oaddr + 32, ov + 32);
                }
                if (INSTR && any && j >= 1)
                    ia[5] += 1;
                tk(3);
                if (LAZYF)
                {
                    if (any)
                        sumL *= fsc2;
                    sumL += tsum;
                }
                else
                    sumL = fmaf(sumL, fsc, tsum);
                if constexpr (NP == 32 && STX == 8)
                {
#pragma unroll
                    for (int q = 0; q < NP; q += 8)
                        asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(
                                         paddr + (uint32_t) q),
                            "r"(pw[q]), "r"(pw[q + 1]), "r"(pw[q + 2]), "r"(pw[q + 3]), "r"(pw[q + 4]), "r"(pw[q + 5]),
                            "r"(pw[q + 6]), "r"(pw[q + 7]));
                }
                else if constexpr (NP == 32)
                    tst32(paddr, pw);
                else
                {
#pragma unroll
                    for (int q = 0; q < NP; q += 16)
                    {
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
                            "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(paddr + (uint32_t) q),
                            "r"(pw[q]), "r"(pw[q + 1]), "r"(pw[q + 2]), "r"(pw[q + 3]), "r"(pw[q + 4]), "r"(pw[q + 5]),
                            "r"(pw[q + 6]), "r"(pw[q + 7]), "r"(pw[q + 8]), "r"(pw[q + 9]), "r"(pw[q + 10]),
                            "r"(pw[q + 11]), "r"(pw[q + 12]), "r"(pw[q + 13]), "r"(pw[q + 14]), "r"(pw[q + 15]));
                    }
                }
                wait_st();
                fence_before();
                bar_arrive_elect(su32(&bPF[g])); // P-full(gt)
                tk(4);
                gt++;
            };
            if constexpr (ALIAS)
            {
#pragma unroll 1
                for (int j = 0; j < f.ntile; j++, gt++)
                {
                    tk0();
                    bar_wait(su32(&bF[g]), (uint32_t) (gt & 1));
                    fence_after();
                    tk(0);
                    {
                        // pass 1: row max (masked on causal tiles); S stays in TMEM
                        float mm = -INFINITY;
                        int const lim = pos - j * KT;
                        if (j < f.m0)
                        {
                            float mr[NL];
#pragma unroll
                            for (int k = 0; k < NL; k++)
                                tldred32(saddr + 32 * k, s + 32 * (k & 1), mr[k]);
                            wait_ld();
#pragma unroll
                            for (int k = 0; k < NL; k++)
                                mm = fmaxf(mm, mr[k]);
                        }
                        else
                        {
#pragma unroll
                            for (int k = 0; k < NL; k++)
                            {
                                tld32(saddr + 32 * k, s);
                                wait_ld();
#pragma unroll
                                for (int i = 0; i < 32; i++)
                                    if (32 * k + i <= lim)
                                        mm = fmaxf(mm, __uint_as_float(s[i]));
                            }
                        }
                        float const mnew = fmaxf(mrun, mm);
                        bool const any = __any_sync(0xffffffffu, mnew > mrun);
                        float const fsc = ex2f((mrun - mnew) * c);
                        mrun = mnew;
                        float const nm = fmaf(-mrun, c, SM32 ? POFF : 8.0f);
                        if (any && j >= 1)
                        { // O settled: F(gt) implies QK(gt) was issued after PV(gt-1) completed
                            uint32_t ov[64];
                            tld32(oaddr, ov);
                            tld32(oaddr + 32, ov + 32);
                            wait_ld();
#pragma unroll
                            for (int i = 0; i < 64; i += 2)
                            {
                                float a0, a1;
                                fmul2s(a0, a1, __uint_as_float(ov[i]), __uint_as_float(ov[i + 1]), fsc);
                                ov[i] = __float_as_uint(a0);
                                ov[i + 1] = __float_as_uint(a1);
                            }
                            tst32(oaddr, ov);
                            tst32(oaddr + 32, ov + 32);
                        }
                        // pass 2: 64-key chunks; P(k) goes to columns [8k, 8k + 8), already read
                        uint32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
                        float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f; // SM32 row-sum partials
#pragma unroll
                        for (int k2 = 0; k2 < NL; k2 += 2)
                        {
                            tld32(saddr + 32 * k2, s);
                            tld32(saddr + 32 * (k2 + 1), s + 32);
                            wait_ld();
                            if (j >= f.m0)
                            {
#pragma unroll
                                for (int i = 0; i < 64; i++)
                                    if (32 * k2 + i > lim)
                                        s[i] = __float_as_uint(-INFINITY);
                            }
#pragma unroll
                            for (int q = 0; q < 16; q++)
                            {
                                if constexpr (SM32)
                                {
                                    float x[4];
                                    ffma2s(x[0], x[1], __uint_as_float(s[4 * q]), __uint_as_float(s[4 * q + 1]), c, nm);
                                    ffma2s(x[2], x[3], __uint_as_float(s[4 * q + 2]), __uint_as_float(s[4 * q + 3]), c,
                                        nm);
#pragma unroll
                                    for (int e = 0; e < 4; e++)
                                        x[e] = ex2f(x[e]);
                                    if (q & 1)
                                    {
                                        f2 += x[0];
                                        f3 += x[1];
                                        f2 += x[2];
                                        f3 += x[3];
                                    }
                                    else
                                    {
                                        f0 += x[0];
                                        f1 += x[1];
                                        f0 += x[2];
                                        f1 += x[3];
                                    }
                                    pw[q] = pack4_e4m3_f32(x[0], x[1], x[2], x[3]);
                                    continue;
                                }
                                uint32_t he[2];
#pragma unroll
                                for (int h = 0; h < 2; h++)
                                {
                                    int const i = 4 * q + 2 * h;
                                    float x0, x1;
                                    ffma2s(x0, x1, __uint_as_float(s[i]), __uint_as_float(s[i + 1]), c, nm);
                                    he[h] = ex2h2(cvt_h2_f32(x1, x0));
                                }
                                bool const first = (k2 == 0) && (q < 2);
                                if (q & 1)
                                {
                                    h2 = first ? he[0] : hadd2(h2, he[0]);
                                    h3 = first ? he[1] : hadd2(h3, he[1]);
                                }
                                else
                                {
                                    h0 = first ? he[0] : hadd2(h0, he[0]);
                                    h1 = first ? he[1] : hadd2(h1, he[1]);
                                }
                                pw[q] = pack4_e4m3_h2(he[0], he[1]);
                            }
                            asm volatile(
                                "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
                                "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(paddr + 8u * k2),
                                "r"(pw[0]), "r"(pw[1]), "r"(pw[2]), "r"(pw[3]), "r"(pw[4]), "r"(pw[5]), "r"(pw[6]),
                                "r"(pw[7]), "r"(pw[8]), "r"(pw[9]), "r"(pw[10]), "r"(pw[11]), "r"(pw[12]), "r"(pw[13]),
                                "r"(pw[14]), "r"(pw[15]));
                        }
                        float const tsum = SM32 ? (f0 + f1) + (f2 + f3)
                                                : (h2sum_f32(h0) + h2sum_f32(h1)) + (h2sum_f32(h2) + h2sum_f32(h3));
                        sumL = fmaf(sumL, fsc, tsum);
                        wait_st();
                        fence_before();
                        bar_arrive_elect(su32(&bPF[g])); // P-full(gt)
                        continue;
                    }
                }
            }
            else if (PEEL && KORD == 1)
            {
                int const nmask = f.ntile - f.m0; // KORD 1: steps j < ntile - m0 read key tiles >= m0 (the causal ones)
                int j = 0;
#pragma unroll 1
                for (; j < nmask; j++)
                    step(j, std::integral_constant<int, 1>{});
#pragma unroll 1
                for (; j < f.ntile; j++)
                    step(j, std::integral_constant<int, 0>{});
            }
            else if (PEEL && KORD == 2)
            {
                // KORD 2: steps j < m0 - 1 read tiles 1 .. m0 - 1 (no masked key); the remaining steps read tiles m0 ..
                // ntile - 1, then tile 0, all in the fixed-up form. On tile 0 that form is exact whether it holds a
                // masked key (m0 == 0) or not: with nothing past the row's limit it keeps every value and takes the
                // same max as the loaded one.
                int const nfree = max(min(f.m0 - 1, f.ntile - 1), 0);
                int j = 0;
#pragma unroll 1
                for (; j < nfree; j++)
                    step(j, std::integral_constant<int, 0>{});
#pragma unroll 1
                for (; j < f.ntile; j++)
                    step(j, std::integral_constant<int, 1>{});
            }
            else if (PEEL && KORD == 0)
            {
                int const nfree = min(f.m0, f.ntile); // KORD 0: steps j < m0 read the tiles without a masked key
                int j = 0;
#pragma unroll 1
                for (; j < nfree; j++)
                    step(j, std::integral_constant<int, 0>{});
#pragma unroll 1
                for (; j < f.ntile; j++)
                    step(j, std::integral_constant<int, 1>{});
            }
            else
            {
#pragma unroll 1
                for (int j = 0; j < f.ntile; j++)
                    step(j, std::integral_constant<int, 2>{});
            }
            // epilogue: wait PV(last) of this unit, O / L * bmm2 -> BF16 -> out[token][head * 64 + d]
            bar_wait(su32(&bPD[g]), (uint32_t) ((gt - 1) & 1));
            fence_after();
            float const osc = bm2 / sumL;
            uint16_t* orow
                = p.out + (size_t) (f.q_off + trow) * (size_t) p.out_stride + (size_t) (8 * f.kvh + (r & 7)) * 64u;
#pragma unroll
            for (int hf = 0; hf < 2; hf++)
            {
                uint32_t ov[32];
                tld32(oaddr + 32u * hf, ov);
                wait_ld();
                uint32_t bw[16];
#pragma unroll
                for (int i = 0; i < 16; i++)
                    bw[i] = cvt_bf2_f32(__uint_as_float(ov[2 * i + 1]) * osc, __uint_as_float(ov[2 * i]) * osc);
                if (valid)
                {
                    uint4* d = reinterpret_cast<uint4*>(orow + 32 * hf);
#pragma unroll
                    for (int k = 0; k < 4; k++)
                        d[k] = make_uint4(bw[4 * k], bw[4 * k + 1], bw[4 * k + 2], bw[4 * k + 3]);
                }
            }
        }
    }
    fence_before();
    __syncthreads();
    if (threadIdx.x == 0 && p.rec)
    {
        long long* rr = p.rec + 4 * blockIdx.x;
        rr[0] = c0;
        rr[1] = clock64();
        rr[2] = (long long) t0g;
        rr[3] = (long long) gtimer();
    }
    if (INSTR && p.rec && lane == 0)
    {
        long long* ri = p.rec + 4 * gridDim.x + ((size_t) blockIdx.x * 12 + warp) * 8;
        for (int i = 0; i < 8; i++)
            ri[i] = ia[i];
    }
    fence_after();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tb));
}
