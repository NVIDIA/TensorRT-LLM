/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// DeepSeek-V4.1 routed-MoE prefill GEMMs on the native E4M3 x E2M1 block-scaled MMA of sm_120, ported from
// cz-inference-engine main 04989526 (recipes/deepseek_v41/kernels/moe_fp4_native_ws.cu: w13_ws_epi_kernel at its
// served instance <64, 3, HAND, RCP>; moe_fp4_native_w2.cu: w2_ws_kernel<128, 3, 8>). Device code is czie's, line
// for line, except:
//   * the weight row of expert e is e * expertRows + n (czie: e * N + n), so w1 / w3 can be row-slice views of
//     TRT-LLM's fused [E, 2N, K/2] w3_w1 stack (expertRows = 2N); a contiguous stack (expertRows = N) gives czie's
//     addresses;
//   * the weight scales are TRT-LLM's 128x4-swizzled UE8M0 blocks, read in place (czie: a raw [E, N, K/32] copy):
//     the producer's 4-byte scale word of weight row n and K step kt sits at sf128x4Word(n) + kt * 512 of the expert's
//     block instead of (e * N + n) * K/32 + 4 kt. Same four bytes in the same order, same smem slot, so every MMA
//     takes the same scale value as czie's (the consumers are unchanged);
//   * the probe hooks and the unserved instances (w13_native_kernel, w13_ws_kernel, epilogue modes 0..2, w2 cfgs
//     other than 0) are not ported.
//
//   W (stored [rows, K/2] packed E2M1, low nibble = even k) -> TMA CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B (global
//     packed; smem 16 nibbles per 16-byte chunk = 8 data + 8 pad bytes, the pad never written; the mbarrier counts
//     the packed bytes; 128B swizzle; the box spans 128 elements of K)
//     -> ldmatrix.m8n16.x4.b8x16.b4x16_p64 (nibble at bits [3:0] of each byte) -> one exact `<< 2` per register (the
//     MMA reads an e2m1 container at bits [5:2]) -> mma.sync m16n8k32 kind::mxf8f6f4.block_scale .scale_vec::1X
//     .e4m3.e2m1 with the stored UE8M0 weight scale.
//   A: E4M3 rows (gathered by rows[p] for w13, contiguous for w2) by cp.async 16 B, XOR-swizzled; UE8M0 bytes by
//     cp.async 4 B (one word = the 4 k32 blocks of a BK = 128 step; the MMA's byte-id picks the block). W scales: the
//     same 4-byte words by cp.async from the swizzled blocks (sf128x4Word).
//   K order: k0 ascending by BK = 128, the four K = 32 MMAs ascending, one FP32 chain per element (per matrix). The
//   e4m3 x e2m1 MMA at scale s is bitwise the e4m3 x widened-e4m3 MMA at s + 6, so every output is bitwise czie's
//   Triton tile (prefill_mx._mx_grouped_tma_kernel) at the same tile table.
//   w13 epilogue = czie moe_fp4_mx._swiglu_q_tile bit for bit; it needs IEEE expf / division: this file must be
//   compiled WITHOUT --use_fast_math (and with -O3 to match czie's build; see ops/moe/INTEGRATION_PREFILL.md).
//   Schedule: persistent grid (<= one CTA per SM), CTA b runs items b, b + grid, ... in czie's item order
//   (tile-major, nb inner); warp NCW is the producer (lane 0: W TMA + expect_tx; 32 lanes: A rows and UE8M0 words
//   by cp.async + cp.async.mbarrier.arrive.noinc), warps 0..NCW-1 consume (FULL by parity, MMAs, one EMPTY arrive
//   per warp); w13 hands each item's bf16(acc) to 4 epilogue warps through a 16 KB staging buffer.
//   TMA destination state space is .shared::cta (czie idea 480: the .shared::cluster form lowers to CALL.ABS on
//   sm_120 and raises the driver's per-thread stack to 14.6 KB); the maps live in global memory (never
//   __grid_constant__ params, same reason).

#include "deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/czieMoeMxPrefill.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

// The w13 epilogue is bitwise czie's only with IEEE expf (fast math maps it to __expf): fail the build loudly
// instead of changing the numerics silently. The default TRT-LLM build (FAST_MATH=OFF) compiles this file with
// czie's flags (-O3, no fast math).
#if defined(__USE_FAST_MATH__)
#error "czieMoeMxPrefill.cu must be compiled without --use_fast_math"
#endif

// mma kind::mxf8f6f4.block_scale, ldmatrix .b4x16_p64 and the 16U4 TMA need an sm_120 arch- or family-specific
// target (120a / 120f); the target builds ARCHS 120f.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200)                                                                  \
    && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_SPECIFIC__))
#define CZIE_MOE_MX_ENABLED 1
#else
#define CZIE_MOE_MX_ENABLED 0
#endif

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

namespace
{

constexpr int BM = kCzieMoeMxBM, BK = kCzieMoeMxBK;
constexpr int CH = BK / 16; // 16-byte smem chunks per row (16 elements each)
constexpr int NCW = 8;      // consumer warps (both kernels)
constexpr int NEW = 4;      // w13 epilogue warps

#if CZIE_MOE_MX_ENABLED

__device__ __forceinline__ int swz(int r, int ch)
{
    return ch ^ (r & 7);
} // SWIZZLE_128B, 128-byte rows

// Weight scales in TRT-LLM's 128x4 swizzle (torch.ops.trtllm.block_scale_interleave per expert, i.e.
// cpp/tensorrt_llm/kernels/quantization.cuh get_sf_out_offset_128x4): byte (n, c) of one expert's [rows, ks] UE8M0
// matrix sits at (n / 128) * (ks * 128) + (c / 4) * 512 + (n % 32) * 16 + ((n % 128) / 32) * 4 + c % 4 (ks % 4 == 0
// here, so no column padding). sf128x4Word(n, ks) = the byte offset of weight row n's 4-byte word of K step 0 (k32
// blocks 0..3); the word of K step kt (blocks 4 kt .. 4 kt + 3, BK = 128) is + kt * 512. Its bytes are blocks
// 4 kt + 0..3 in order, the same word czie's raw layout holds at n * ks + 4 kt: the MMA's byte-id picks the same scale.
__device__ __forceinline__ int64_t sf128x4Word(int n, int ks)
{
    return static_cast<int64_t>(n >> 7) * (ks << 7) + ((n & 31) << 4) + (((n >> 5) & 3) << 2);
}

__device__ __forceinline__ void mma_e2m1(float (&d)[4], uint32_t const (&a)[4], uint32_t const b0, uint32_t const b1,
    uint32_t sfa, uint32_t sfb, uint16_t bid)
{
    uint16_t const z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(bid), "h"(z), "r"(sfb),
        "h"(bid), "h"(z));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_fp4(uint32_t (&r)[4], uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b4x16_p64 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, void const* src, bool valid)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
}

__device__ __forceinline__ void cp_async16_hint(uint32_t dst, void const* src, bool valid, uint64_t pol)
{
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(valid ? 16 : 0), "l"(pol)
                 : "memory");
}

__device__ __forceinline__ void cp_async4(uint32_t dst, void const* src, bool valid)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 4 : 0)
                 : "memory");
}

// this thread's prior cp.async ops arrive on [bar] when complete; .noinc: the arrival counts toward the barrier's
// expected count (the FULL barrier expects 32 producer lanes + lane 0's expect_tx arrive)
__device__ __forceinline__ void cp_async_arrive_noinc(uint32_t bar)
{
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void cp_wait_all()
{
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_arrive_n(uint32_t bar, uint32_t n)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(n) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity)
{
    // bounded: a copy that never lands (bad map / tx count) traps instead of hanging the stream.
    // "memory": the consumer's smem reads (scale words) must not be hoisted above the wait.
    for (uint32_t it = 0;; ++it)
    {
        uint32_t done;
        asm volatile(
            "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
            : "=r"(done)
            : "r"(bar), "r"(parity)
            : "memory");
        if (done)
        {
            return;
        }
        if (it > (1u << 26))
        {
            __trap();
        }
    }
}

__device__ __forceinline__ void tma_2d(uint32_t dst, CUtensorMap const* tm, int c0, int c1, uint32_t bar)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(
            dst),
        "l"(tm), "r"(c0), "r"(c1), "r"(bar)
        : "memory");
}

__device__ __forceinline__ void tma_2d_hint(
    uint32_t dst, CUtensorMap const* tm, int c0, int c1, uint32_t bar, uint64_t pol)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], "
        "[%4], %5;\n" ::"r"(dst),
        "l"(tm), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
        : "memory");
}

__device__ __forceinline__ void st_shared_s32(uint32_t addr, int v)
{
    asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ int ld_shared_s32(uint32_t addr)
{
    int v;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void st_shared_b32(uint32_t addr, uint32_t v)
{
    asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ void ld_shared_v4(uint32_t (&r)[4], uint32_t addr)
{
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}

// FP32 pair store; evict: 0 plain st.global, 1 L2::cache_hint with an evict_last policy, 2 L1::evict_last
__device__ __forceinline__ void st_f2(float* p, float a, float b, int evict, uint64_t pol)
{
    if (evict == 1)
    {
        asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;\n" ::"l"(p), "f"(a), "f"(b), "l"(pol)
                     : "memory");
    }
    else if (evict == 2)
    {
        asm volatile("st.global.L1::evict_last.v2.f32 [%0], {%1, %2};\n" ::"l"(p), "f"(a), "f"(b) : "memory");
    }
    else
    {
        asm volatile("st.global.v2.f32 [%0], {%1, %2};\n" ::"l"(p), "f"(a), "f"(b) : "memory");
    }
}

__device__ __forceinline__ float bf16r(float x)
{
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint32_t bf16_bits(float x)
{
    return (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

// 1 / sc for sc = 2^(ex - 127) (the UE8M0 scale as FP32), built exactly from ex, bit for bit __frcp_rn(sc) for every
// ex in 0..255: ex 1..253 -> 2^(127 - ex) (normal), 254 -> 2^-127 (subnormal), 255 (sc = inf) -> +0, 0 (sc = +0) ->
// +inf. Integer ops only. q = h * (1 / sc) is then exactly __fdiv_rn(h, sc) (sc a power of two).
__device__ __forceinline__ float pow2_rcp(int ex)
{
    int const b = ex == 0 ? 0x7F800000 : (ex <= 253 ? (254 - ex) << 23 : (ex == 254 ? 0x00400000 : 0));
    return __int_as_float(b);
}

#endif // CZIE_MOE_MX_ENABLED

// ------------------------------------------------------------------------------------------------------------------
// w13: czie moe_fp4_native_ws.cu w13_ws_epi_kernel<BN = 64, STAGES = 3, HAND = true, RCP = true>
// ------------------------------------------------------------------------------------------------------------------

template <int BN>
struct W13Cfg
{
    static constexpr int WN = BN / 32;              // consumer warps along N
    static constexpr int WM = NCW / WN;             // consumer warps along M
    static constexpr int MI = BM / WM / 16;         // m16 tiles per warp
    static constexpr int W_BYTES = BN * BK;         // one of W1 / W3 per slot, unpacked (1 B per element)
    static constexpr int W_TX = BN * BK / 2;        // packed bytes the TMA counts per matrix
    static constexpr int A_BYTES = BM * BK;
    static constexpr int SW_BYTES = 2 * BN * 4;     // w1 rows then w3 rows: one u32 scale word each
    static constexpr int SA_BYTES = BM * 4;
    static constexpr int SLOT = 2 * W_BYTES + A_BYTES + SW_BYTES + SA_BYTES;
    static constexpr int A_PER_L = BM * CH / 32;    // A chunks per producer lane per slot
    static constexpr int SW_PER_L = 2 * BN / 32;    // W scale words per producer lane per slot
    static constexpr int SA_PER_L = BM / 32;        // A scale words per producer lane per slot
    static constexpr int THREADS = (NCW + 1 + NEW) * 32;
    static_assert(WN * WM == NCW && MI >= 1, "warp layout");
};

template <int BN>
struct Stg
{
    static constexpr int ROWB = BN * 2;     // BF16 bytes per staged row of one matrix
    static constexpr int CPR = ROWB / 16;   // 16-byte chunks per row
    static constexpr int MAT = BM * ROWB;   // gg (w1) matrix, then uu (w3)
    static constexpr int BYTES = 2 * MAT;
    static constexpr int PPR = BN / 16;     // 16-column pieces per row
    static constexpr int PASSES = BM * PPR / (NEW * 32);
    static_assert(CPR == 8, "w13: XOR swizzle assumes 8 chunks per staged row (BN 64)");
    static_assert(PASSES * NEW * 32 == BM * PPR, "w13: pieces per epilogue thread");
};

template <int BN, int STAGES>
constexpr int w13SmemBytes()
{
    return 1024 + STAGES * W13Cfg<BN>::SLOT + Stg<BN>::BYTES + 24 * STAGES + 32;
}

#if CZIE_MOE_MX_ENABLED

// One slot's MMAs (czie compute_slot): the four K=32 steps ascending (byte-id ks of the scale words).
template <int BN>
__device__ __forceinline__ void w13_compute_slot(float (&acc1)[W13Cfg<BN>::MI][4][4],
    float (&acc3)[W13Cfg<BN>::MI][4][4], uint32_t a_s, uint32_t w1_s, uint32_t w3_s, uint32_t const* sfw,
    uint32_t const* sfa_p, int lane, int wm, int wn, int nvalid)
{
    constexpr int MI = W13Cfg<BN>::MI;
    int const g = lane >> 2;
    int const lj = lane >> 3, lr = lane & 7;
    int const row0 = wm * MI * 16;
    // m16 sub-tiles entirely past the tile's last row (r1 - r0 = nvalid) are skipped: their rows are never stored,
    // so every stored element's MMA chain is unchanged (warp-uniform branch).
    if (row0 >= nvalid)
    {
        return;
    }
    uint32_t sfa[MI], sf1[4], sf3[4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
    {
        sfa[mi] = sfa_p[row0 + mi * 16 + (lane & 1) * 8 + g];
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
    {
        sf1[nt] = sfw[wn * 32 + nt * 8 + g];
        sf3[nt] = sfw[BN + wn * 32 + nt * 8 + g];
    }
#pragma unroll
    for (int ks = 0; ks < BK / 32; ++ks)
    {
        uint32_t a[MI][4];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
        {
            if (mi == 0 || row0 + mi * 16 < nvalid)
            {
                int const r = row0 + mi * 16 + (lj & 1) * 8 + lr;
                int const ch = 2 * ks + (lj >> 1);
                ldsm_x4(a[mi], a_s + r * BK + (swz(r, ch) << 4));
            }
        }
        uint32_t b1[4][2], b3[4][2];
#pragma unroll
        for (int np = 0; np < 2; ++np)
        {
            int const r = wn * 32 + (2 * np + (lj >> 1)) * 8 + lr;
            int const ch = 2 * ks + (lj & 1);
            uint32_t const off = r * BK + (swz(r, ch) << 4);
            // ldmatrix b4x16_p64 leaves each nibble at bits [3:0] (bits [7:4] zero); the MMA reads bits [5:2]
            uint32_t q[4];
            ldsm_x4_fp4(q, w1_s + off);
            b1[2 * np][0] = q[0] << 2;
            b1[2 * np][1] = q[1] << 2;
            b1[2 * np + 1][0] = q[2] << 2;
            b1[2 * np + 1][1] = q[3] << 2;
            ldsm_x4_fp4(q, w3_s + off);
            b3[2 * np][0] = q[0] << 2;
            b3[2 * np][1] = q[1] << 2;
            b3[2 * np + 1][0] = q[2] << 2;
            b3[2 * np + 1][1] = q[3] << 2;
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
        {
            if (mi == 0 || row0 + mi * 16 < nvalid)
            {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                {
                    mma_e2m1(acc1[mi][nt], a[mi], b1[nt][0], b1[nt][1], sfa[mi], sf1[nt], (uint16_t) ks);
                    mma_e2m1(acc3[mi][nt], a[mi], b3[nt][0], b3[nt][1], sfa[mi], sf3[nt], (uint16_t) ks);
                }
            }
        }
    }
}

// chunk c of staged row r: XOR swizzle (consumer bf16x2 stores and epilogue 16-byte loads are conflict-free)
template <int BN>
__device__ __forceinline__ uint32_t stg_off(int r, int c)
{
    return (uint32_t) (r * Stg<BN>::ROWB + ((c ^ (r & 7)) << 4));
}

// consumer side: bf16r(acc) of this warp's fragment into the staging buffer (the epilogue's first step)
template <int BN>
__device__ __forceinline__ void stage_acc(float const (&acc1)[W13Cfg<BN>::MI][4][4],
    float const (&acc3)[W13Cfg<BN>::MI][4][4], uint32_t sStg, int lane, int wm, int wn)
{
    constexpr int MI = W13Cfg<BN>::MI;
    int const g = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr)
        {
            int const row = wm * MI * 16 + mi * 16 + hr * 8 + g;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                uint32_t const off = stg_off<BN>(row, (wn * 32 + nt * 8) >> 3) + tq * 4;
                st_shared_b32(
                    sStg + off, bf16_bits(acc1[mi][nt][hr * 2]) | (bf16_bits(acc1[mi][nt][hr * 2 + 1]) << 16));
                st_shared_b32(sStg + Stg<BN>::MAT + off,
                    bf16_bits(acc3[mi][nt][hr * 2]) | (bf16_bits(acc3[mi][nt][hr * 2 + 1]) << 16));
            }
        }
}

// epilogue side (czie epi_tile<BN, RCP = true>): epilogue thread et (0..127) owns pieces et, et + 128, ...: 16
// contiguous columns of one row (one half of a 32-column scale block; lanes et and et ^ 1 hold the two halves), one
// 16-byte hq store each. Per element: clamp, __fdiv_rn silu, * u, * route weight, bf16r, amax over the 32-column
// block, pow2-ceil scale of amax * fp32(1/448), q = h * (1 / sc) (exact), clamp +-448, cvt fp8x2 SATFINITE.
template <int BN>
__device__ __forceinline__ void epi_tile(uint32_t sStg, int et, int r0, int r1, int nb, float const* __restrict__ wsel,
    uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, float limit, int N, int clamp)
{
    using S = Stg<BN>;
    int const NS = N >> 5;
#pragma unroll
    for (int ps = 0; ps < S::PASSES; ++ps)
    {
        int const piece = ps * NEW * 32 + et;
        int const row = piece / S::PPR, q4 = piece % S::PPR;
        int const p = r0 + row;
        bool const valid = p < r1;
        float const wt = valid ? wsel[p] : 0.f;
        uint32_t gw[2][4], uw[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            uint32_t const off = stg_off<BN>(row, 2 * q4 + j);
            ld_shared_v4(gw[j], sStg + off);
            ld_shared_v4(uw[j], sStg + S::MAT + off);
        }
        float h[16];
        float amax = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e)
        {
            uint32_t const wg = gw[e >> 3][(e >> 1) & 3], wu = uw[e >> 3][(e >> 1) & 3];
            float gg = __uint_as_float((e & 1) ? (wg & 0xffff0000u) : (wg << 16));
            float uu = __uint_as_float((e & 1) ? (wu & 0xffff0000u) : (wu << 16));
            if (clamp)
            {
                uu = fminf(fmaxf(uu, -limit), limit);
                gg = fminf(gg, limit);
            }
            float const silu = __fdiv_rn(gg, 1.0f + expf(-gg));
            float v = __fmul_rn(silu, uu);
            v = bf16r(__fmul_rn(wt, v));
            h[e] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, 1e-4f);
        float const sv = __fmul_rn(amax, 0.002232142857142857f);
        int const bits = __float_as_int(sv);
        int const ex = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0 ? 1 : 0);
        float const rs = pow2_rcp(ex);
        if (valid)
        {
            uint32_t o[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                float const q0 = fminf(fmaxf(__fmul_rn(h[2 * k], rs), -448.f), 448.f);
                float const q1 = fminf(fmaxf(__fmul_rn(h[2 * k + 1], rs), -448.f), 448.f);
                __nv_fp8x2_storage_t const c2
                    = __nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3);
                o[k >> 1] |= (uint32_t) c2 << (16 * (k & 1));
            }
            *reinterpret_cast<uint4*>(hq + (int64_t) p * N + nb * BN + q4 * 16) = make_uint4(o[0], o[1], o[2], o[3]);
            if ((q4 & 1) == 0)
            {
                hs[(int64_t) p * NS + nb * (BN / 32) + (q4 >> 1)] = (uint8_t) ex;
            }
        }
    }
}

#endif // CZIE_MOE_MX_ENABLED

// The producer walks items b, b + grid, b + 2 grid, ... (skipping empty tiles) and hands each item's id to the
// consumers in the item's first slot (sItem[slot], stored before lane 0's release arrive on that slot's FULL
// barrier); it ends the ring with an id of -1 (a 33-count arrive, no copies). Consumers hand each item's bf16(acc)
// to the epilogue warps (EPI_FULL / EPI_EMPTY) and start the next item's MMAs.
template <int BN, int STAGES>
__global__ void __launch_bounds__(W13Cfg<BN>::THREADS, 1) czie_moe_mx_w13_kernel(CUtensorMap const* __restrict__ tm1,
    CUtensorMap const* __restrict__ tm3, uint8_t const* __restrict__ xq, uint8_t const* __restrict__ xs,
    int32_t const* __restrict__ rows, int32_t const* __restrict__ tiles, uint8_t const* __restrict__ s1,
    uint8_t const* __restrict__ s3, float const* __restrict__ wsel, uint8_t* __restrict__ hq,
    uint8_t* __restrict__ hs, float limit, int N, int K, int NB, int ES, int clamp, int n_items)
{
#if CZIE_MOE_MX_ENABLED
    using C = W13Cfg<BN>;
    constexpr int MI = C::MI;

    extern __shared__ uint8_t smem_raw[];
    uint32_t const raw = (uint32_t) __cvta_generic_to_shared(smem_raw);
    uint32_t const base = (raw + 1023u) & ~1023u;
    uint32_t const sW = base;                             // [STAGES][2][BN][BK] (W1, W3), 1024-aligned
    uint32_t const sA = sW + STAGES * 2 * C::W_BYTES;     // [STAGES][BM][BK]
    uint32_t const sSW = sA + STAGES * C::A_BYTES;        // [STAGES][2*BN] u32
    uint32_t const sSA = sSW + STAGES * C::SW_BYTES;      // [STAGES][BM] u32
    uint32_t const sStg = sSA + STAGES * C::SA_BYTES;     // [2][BM][BN] BF16 (swizzled), 16-aligned
    uint32_t const sFull = sStg + Stg<BN>::BYTES;         // [STAGES] u64
    uint32_t const sEmpty = sFull + 8 * STAGES;           // [STAGES] u64
    uint32_t const sEpiFull = sEmpty + 8 * STAGES;        // u64
    uint32_t const sEpiEmpty = sEpiFull + 8;              // u64
    uint32_t const sItem = sEpiEmpty + 8;                 // [STAGES] s32: item id of an item's first slot
    uint32_t const sEpiItem = sItem + 4 * STAGES;         // s32: item id of the staged tile
    uint8_t* gbase = smem_raw + (base - raw);
    uint32_t const* pSW = reinterpret_cast<uint32_t const*>(gbase + (sSW - base));
    uint32_t const* pSA = reinterpret_cast<uint32_t const*>(gbase + (sSA - base));

    int const tid = threadIdx.x;
    int const lane = tid & 31, warp = tid >> 5;
    int const KS = K >> 5;
    int const KT = K / BK;

    if (tid == 0)
    {
#pragma unroll
        for (int s = 0; s < STAGES; ++s)
        {
            mbar_init(sFull + 8 * s, 32 + 1); // 32 producer lanes (cp.async noinc) + lane 0's expect_tx arrive
            mbar_init(sEmpty + 8 * s, NCW);   // one arrive per consumer warp
        }
        mbar_init(sEpiFull, NCW * 32);        // every consumer thread, after its staging stores
        mbar_init(sEpiEmpty, NEW * 32);       // every epilogue thread, after its staging loads
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
        asm volatile("fence.proxy.async.shared::cta;\n" ::);
    }
    __syncthreads();

    if (warp == NCW)
    {
        // ---------------- producer warp ----------------
        uint32_t it = 0; // k-steps issued by this CTA (all items)
        for (int item = blockIdx.x; item < n_items; item += gridDim.x)
        {
            int const tile = item / NB;
            int const nb = item - tile * NB;
            int const e = tiles[3 * tile];
            int const r0 = tiles[3 * tile + 1];
            int const r1 = tiles[3 * tile + 2];
            if (r1 <= r0)
            {
                continue;
            }
            int const wrow = e * ES + nb * BN; // czie: e * N + nb * BN
            // A: chunk idx = lane + 32 i -> row idx / CH (= lane / 8 + 4 i), 16-byte chunk idx % CH (= lane % 8)
            uint8_t const* agp[C::A_PER_L];
            uint32_t adst[C::A_PER_L];
            uint32_t avm = 0;
#pragma unroll
            for (int i = 0; i < C::A_PER_L; ++i)
            {
                int const idx = lane + 32 * i;
                int const r = idx / CH, c = idx % CH;
                bool const v = r0 + r < r1;
                avm |= (v ? 1u : 0u) << i;
                int64_t const tok = v ? rows[r0 + r] : 0;
                agp[i] = xq + tok * K + c * 16;
                adst[i] = r * BK + (swz(r, c) << 4);
            }
            uint8_t const* asp[C::SA_PER_L];
            uint32_t asm_ = 0;
#pragma unroll
            for (int j = 0; j < C::SA_PER_L; ++j)
            {
                int const r = lane + 32 * j;
                bool const v = r0 + r < r1;
                asm_ |= (v ? 1u : 0u) << j;
                int64_t const tok = v ? rows[r0 + r] : 0;
                asp[j] = xs + tok * KS;
            }
            // W scale words: expert e's swizzled block (ES * KS bytes per expert; czie: raw rows (e * N + n) * KS)
            int64_t const sbase = static_cast<int64_t>(e) * ES * KS;
            uint8_t const* wsp[C::SW_PER_L];
#pragma unroll
            for (int j = 0; j < C::SW_PER_L; ++j)
            {
                int const r = lane + 32 * j; // w1 rows [0, BN), then w3 rows [BN, 2 BN)
                wsp[j] = (r < BN ? s1 : s3) + sbase + sf128x4Word(nb * BN + (r % BN), KS);
            }
            for (int kt = 0; kt < KT; ++kt, ++it)
            {
                uint32_t const slot = it % STAGES;
                uint32_t const use = it / STAGES;
                if (use > 0)
                {
                    mbar_wait(sEmpty + 8 * slot, (use - 1) & 1); // consumers released the slot's last use
                }
                int const k0 = kt * BK;
                uint32_t const full = sFull + 8 * slot;
                if (lane == 0)
                {
                    if (kt == 0)
                    {
                        st_shared_s32(sItem + 4 * slot, item); // published by the release arrive below
                    }
                    mbar_expect_tx(full, 2 * C::W_TX);
                    tma_2d(sW + slot * 2 * C::W_BYTES, tm1, k0, wrow, full);
                    tma_2d(sW + slot * 2 * C::W_BYTES + C::W_BYTES, tm3, k0, wrow, full);
                }
                uint32_t const a_s = sA + slot * C::A_BYTES;
#pragma unroll
                for (int i = 0; i < C::A_PER_L; ++i)
                {
                    cp_async16(a_s + adst[i], agp[i] + k0, (avm >> i) & 1u);
                }
#pragma unroll
                for (int j = 0; j < C::SW_PER_L; ++j)
                {
                    cp_async4(sSW + slot * C::SW_BYTES + (lane + 32 * j) * 4, wsp[j] + (kt << 9), true);
                }
#pragma unroll
                for (int j = 0; j < C::SA_PER_L; ++j)
                {
                    cp_async4(sSA + slot * C::SA_BYTES + (lane + 32 * j) * 4, asp[j] + (k0 >> 5), (asm_ >> j) & 1u);
                }
                cp_async_arrive_noinc(full);
            }
        }
        {
            // end of work: id -1 in the next slot, completed by one 33-count arrive (no copies)
            uint32_t const slot = it % STAGES;
            uint32_t const use = it / STAGES;
            if (use > 0)
            {
                mbar_wait(sEmpty + 8 * slot, (use - 1) & 1);
            }
            if (lane == 0)
            {
                st_shared_s32(sItem + 4 * slot, -1);
                mbar_arrive_n(sFull + 8 * slot, 32 + 1);
            }
        }
        cp_wait_all(); // no thread exits with its cp.async in flight
        return;
    }

    if (warp > NCW)
    {
        // ---------------- epilogue warps NCW+1 .. NCW+NEW ----------------
        int const et = tid - (NCW + 1) * 32;
        for (uint32_t n = 0;; ++n)
        {
            mbar_wait(sEpiFull, n & 1);
            int const item = ld_shared_s32(sEpiItem);
            if (item < 0)
            {
                break;
            }
            int const tile = item / NB;
            int const nb = item - tile * NB;
            int const r0 = tiles[3 * tile + 1];
            int const r1 = tiles[3 * tile + 2];
            epi_tile<BN>(sStg, et, r0, r1, nb, wsel, hq, hs, limit, N, clamp);
            mbar_arrive(sEpiEmpty);
        }
        return;
    }

    // ---------------- consumer warps 0..NCW-1 ----------------
    int const wm = warp / C::WN, wn = warp % C::WN;
    uint32_t it = 0;
    uint32_t handed = 0; // items staged for the epilogue warps
    for (;;)
    {
        uint32_t const slot0 = it % STAGES;
        mbar_wait(sFull + 8 * slot0, (it / STAGES) & 1);
        int const item = ld_shared_s32(sItem + 4 * slot0);
        if (item < 0)
        {
            break;
        }
        int const tile = item / NB;
        int const r0 = tiles[3 * tile + 1];
        int const r1 = tiles[3 * tile + 2];
        float acc1[MI][4][4], acc3[MI][4][4];
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    acc1[i][j][c] = acc3[i][j][c] = 0.f;
                }
        for (int kt = 0; kt < KT; ++kt, ++it)
        {
            uint32_t const slot = it % STAGES;
            if (kt > 0)
            {
                mbar_wait(sFull + 8 * slot, (it / STAGES) & 1);
            }
            uint32_t const w1_s = sW + slot * 2 * C::W_BYTES;
            w13_compute_slot<BN>(acc1, acc3, sA + slot * C::A_BYTES, w1_s, w1_s + C::W_BYTES,
                pSW + slot * (C::SW_BYTES / 4), pSA + slot * (C::SA_BYTES / 4), lane, wm, wn, r1 - r0);
            __syncwarp();
            if (lane == 0)
            {
                mbar_arrive(sEmpty + 8 * slot);
            }
        }
        if (handed > 0)
        {
            mbar_wait(sEpiEmpty, (handed - 1) & 1); // the epilogue warps read the previous tile
        }
        stage_acc<BN>(acc1, acc3, sStg, lane, wm, wn);
        if (tid == 0)
        {
            st_shared_s32(sEpiItem, item);
        }
        mbar_arrive(sEpiFull);
        ++handed;
    }
    // release the epilogue warps: id -1 (after they drained the last staged tile)
    if (handed > 0)
    {
        mbar_wait(sEpiEmpty, (handed - 1) & 1);
    }
    if (tid == 0)
    {
        st_shared_s32(sEpiItem, -1);
    }
    mbar_arrive(sEpiFull);
#endif // CZIE_MOE_MX_ENABLED
}

// ------------------------------------------------------------------------------------------------------------------
// w2 chunk: czie moe_fp4_native_w2.cu w2_ws_kernel<BN = 128, STAGES = 3, NCW = 8>
// ------------------------------------------------------------------------------------------------------------------

template <int BN, int NW>
struct W2Cfg
{
    static constexpr int THREADS = (NW + 1) * 32;   // + 1 producer warp
    static constexpr int WN = BN / 32;              // consumer warps along N
    static constexpr int WM = NW / WN;              // consumer warps along M
    static constexpr int MI = BM / WM / 16;         // m16 tiles per warp
    static constexpr int W_BYTES = BN * BK;         // unpacked (1 B per element)
    static constexpr int W_TX = BN * BK / 2;        // packed bytes the TMA counts
    static constexpr int A_BYTES = BM * BK;
    static constexpr int SW_BYTES = BN * 4;         // one u32 scale word per weight row
    static constexpr int SA_BYTES = BM * 4;
    static constexpr int SLOT = W_BYTES + A_BYTES + SW_BYTES + SA_BYTES;
    static constexpr int A_PER_L = BM * CH / 32;    // A chunks per producer lane per slot
    static constexpr int SW_PER_L = BN / 32;        // W scale words per producer lane per slot
    static constexpr int SA_PER_L = BM / 32;        // A scale words per producer lane per slot
    static_assert(WN * WM == NW && MI >= 1 && WM * MI * 16 == BM, "warp layout");
};

template <int BN, int STAGES, int NW>
constexpr int w2SmemBytes()
{
    return 1024 + STAGES * W2Cfg<BN, NW>::SLOT + 24 * STAGES;
}

#if CZIE_MOE_MX_ENABLED

// One slot's MMAs: the four K=32 steps ascending (w13_compute_slot with one matrix).
template <int BN, int NW>
__device__ __forceinline__ void w2_compute_slot(float (&acc)[W2Cfg<BN, NW>::MI][4][4], uint32_t a_s, uint32_t w_s,
    uint32_t const* sfw, uint32_t const* sfa_p, int lane, int wm, int wn, int nvalid)
{
    constexpr int MI = W2Cfg<BN, NW>::MI;
    int const g = lane >> 2;
    int const lj = lane >> 3, lr = lane & 7;
    int const row0 = wm * MI * 16;
    if (row0 >= nvalid)
    {
        return;
    }
    uint32_t sfa[MI], sf[4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
    {
        sfa[mi] = sfa_p[row0 + mi * 16 + (lane & 1) * 8 + g];
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
    {
        sf[nt] = sfw[wn * 32 + nt * 8 + g];
    }
#pragma unroll
    for (int ks = 0; ks < BK / 32; ++ks)
    {
        uint32_t a[MI][4];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
        {
            if (mi == 0 || row0 + mi * 16 < nvalid)
            {
                int const r = row0 + mi * 16 + (lj & 1) * 8 + lr;
                int const ch = 2 * ks + (lj >> 1);
                ldsm_x4(a[mi], a_s + r * BK + (swz(r, ch) << 4));
            }
        }
        uint32_t b[4][2];
#pragma unroll
        for (int np = 0; np < 2; ++np)
        {
            int const r = wn * 32 + (2 * np + (lj >> 1)) * 8 + lr;
            int const ch = 2 * ks + (lj & 1);
            uint32_t q[4];
            ldsm_x4_fp4(q, w_s + r * BK + (swz(r, ch) << 4));
            b[2 * np][0] = q[0] << 2;
            b[2 * np][1] = q[1] << 2;
            b[2 * np + 1][0] = q[2] << 2;
            b[2 * np + 1][1] = q[3] << 2;
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
        {
            if (mi == 0 || row0 + mi * 16 < nvalid)
            {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                {
                    mma_e2m1(acc[mi][nt], a[mi], b[nt][0], b[nt][1], sfa[mi], sf[nt], (uint16_t) ks);
                }
            }
        }
    }
}

#endif // CZIE_MOE_MX_ENABLED

template <int BN, int STAGES, int NW>
__global__ void __launch_bounds__(W2Cfg<BN, NW>::THREADS, 1) czie_moe_mx_w2_kernel(CUtensorMap const* __restrict__ tm,
    uint8_t const* __restrict__ hq, uint8_t const* __restrict__ hs, int32_t const* __restrict__ tiles,
    uint8_t const* __restrict__ s2, float* __restrict__ out, int N, int K, int ES, int NB0, int NBC, int ON,
    int n_items, int evict)
{
#if CZIE_MOE_MX_ENABLED
    using C = W2Cfg<BN, NW>;
    constexpr int MI = C::MI;

    extern __shared__ uint8_t smem_raw[];
    uint32_t const raw = (uint32_t) __cvta_generic_to_shared(smem_raw);
    uint32_t const base = (raw + 1023u) & ~1023u;
    uint32_t const sW = base;                        // [STAGES][BN][BK], 1024-aligned
    uint32_t const sA = sW + STAGES * C::W_BYTES;    // [STAGES][BM][BK]
    uint32_t const sSW = sA + STAGES * C::A_BYTES;   // [STAGES][BN] u32
    uint32_t const sSA = sSW + STAGES * C::SW_BYTES; // [STAGES][BM] u32
    uint32_t const sFull = sSA + STAGES * C::SA_BYTES; // [STAGES] u64
    uint32_t const sEmpty = sFull + 8 * STAGES;      // [STAGES] u64
    uint32_t const sItem = sEmpty + 8 * STAGES;      // [STAGES] s32
    uint8_t* gbase = smem_raw + (base - raw);
    uint32_t const* pSW = reinterpret_cast<uint32_t const*>(gbase + (sSW - base));
    uint32_t const* pSA = reinterpret_cast<uint32_t const*>(gbase + (sSA - base));

    int const tid = threadIdx.x;
    int const lane = tid & 31, warp = tid >> 5;
    int const KS = K >> 5;
    int const KT = K / BK;
    (void) N;

    if (tid == 0)
    {
#pragma unroll
        for (int s = 0; s < STAGES; ++s)
        {
            mbar_init(sFull + 8 * s, 32 + 1);
            mbar_init(sEmpty + 8 * s, NW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
        asm volatile("fence.proxy.async.shared::cta;\n" ::);
    }
    __syncthreads();

    if (warp == NW)
    {
        // ---------------- producer warp ----------------
        // evict bits (cache hints only): 4 = W TMA L2 evict_first, 8 = A cp.async L2 evict_last
        bool const wh = (evict & 4) != 0, ah = (evict & 8) != 0;
        uint64_t wpol = 0, apol = 0;
        if (wh)
        {
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(wpol));
        }
        if (ah)
        {
            asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(apol));
        }
        uint32_t it = 0;
        for (int item = blockIdx.x; item < n_items; item += gridDim.x)
        {
            int const tile = item / NBC;
            int const nb = NB0 + (item - tile * NBC);
            int const e = tiles[3 * tile];
            int const r0 = tiles[3 * tile + 1];
            int const r1 = tiles[3 * tile + 2];
            if (r1 <= r0)
            {
                continue;
            }
            int const wrow = e * ES + nb * BN; // czie: e * N + nb * BN
            uint8_t const* agp[C::A_PER_L];
            uint32_t adst[C::A_PER_L];
            uint32_t avm = 0;
#pragma unroll
            for (int i = 0; i < C::A_PER_L; ++i)
            {
                int const idx = lane + 32 * i;
                int const r = idx / CH, c = idx % CH;
                bool const v = r0 + r < r1;
                avm |= (v ? 1u : 0u) << i;
                agp[i] = hq + (int64_t) (v ? r0 + r : r0) * K + c * 16;
                adst[i] = r * BK + (swz(r, c) << 4);
            }
            uint8_t const* asp[C::SA_PER_L];
            uint32_t asm_ = 0;
#pragma unroll
            for (int j = 0; j < C::SA_PER_L; ++j)
            {
                int const r = lane + 32 * j;
                bool const v = r0 + r < r1;
                asm_ |= (v ? 1u : 0u) << j;
                asp[j] = hs + (int64_t) (v ? r0 + r : r0) * KS;
            }
            // W scale words: expert e's swizzled block (ES * KS bytes per expert; czie: raw rows (e * N + n) * KS)
            int64_t const sbase = static_cast<int64_t>(e) * ES * KS;
            uint8_t const* wsp[C::SW_PER_L];
#pragma unroll
            for (int j = 0; j < C::SW_PER_L; ++j)
            {
                wsp[j] = s2 + sbase + sf128x4Word(nb * BN + lane + 32 * j, KS);
            }
            for (int kt = 0; kt < KT; ++kt, ++it)
            {
                uint32_t const slot = it % STAGES;
                uint32_t const use = it / STAGES;
                if (use > 0)
                {
                    mbar_wait(sEmpty + 8 * slot, (use - 1) & 1);
                }
                int const k0 = kt * BK;
                uint32_t const full = sFull + 8 * slot;
                if (lane == 0)
                {
                    if (kt == 0)
                    {
                        st_shared_s32(sItem + 4 * slot, item);
                    }
                    mbar_expect_tx(full, C::W_TX);
                    if (wh)
                    {
                        tma_2d_hint(sW + slot * C::W_BYTES, tm, k0, wrow, full, wpol);
                    }
                    else
                    {
                        tma_2d(sW + slot * C::W_BYTES, tm, k0, wrow, full);
                    }
                }
                uint32_t const a_s = sA + slot * C::A_BYTES;
                if (ah)
                {
#pragma unroll
                    for (int i = 0; i < C::A_PER_L; ++i)
                    {
                        cp_async16_hint(a_s + adst[i], agp[i] + k0, (avm >> i) & 1u, apol);
                    }
                }
                else
                {
#pragma unroll
                    for (int i = 0; i < C::A_PER_L; ++i)
                    {
                        cp_async16(a_s + adst[i], agp[i] + k0, (avm >> i) & 1u);
                    }
                }
#pragma unroll
                for (int j = 0; j < C::SW_PER_L; ++j)
                {
                    cp_async4(sSW + slot * C::SW_BYTES + (lane + 32 * j) * 4, wsp[j] + (kt << 9), true);
                }
#pragma unroll
                for (int j = 0; j < C::SA_PER_L; ++j)
                {
                    cp_async4(sSA + slot * C::SA_BYTES + (lane + 32 * j) * 4, asp[j] + (k0 >> 5), (asm_ >> j) & 1u);
                }
                cp_async_arrive_noinc(full);
            }
        }
        {
            uint32_t const slot = it % STAGES;
            uint32_t const use = it / STAGES;
            if (use > 0)
            {
                mbar_wait(sEmpty + 8 * slot, (use - 1) & 1);
            }
            if (lane == 0)
            {
                st_shared_s32(sItem + 4 * slot, -1);
                mbar_arrive_n(sFull + 8 * slot, 32 + 1);
            }
        }
        cp_wait_all();
        return;
    }

    // ---------------- consumer warps 0..NW-1 ----------------
    int const wm = warp / C::WN, wn = warp % C::WN;
    int const g = lane >> 2, tq = lane & 3;
    uint64_t pol = 0;
    int const oev = evict & 3; // partial store: 0 plain, 1 L2 evict_last hint, 2 L1::evict_last
    if (oev == 1)
    {
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    }
    uint32_t it = 0;
    for (;;)
    {
        uint32_t const slot0 = it % STAGES;
        mbar_wait(sFull + 8 * slot0, (it / STAGES) & 1);
        int const item = ld_shared_s32(sItem + 4 * slot0);
        if (item < 0)
        {
            break;
        }
        int const tile = item / NBC;
        int const nbl = item - tile * NBC;
        int const r0 = tiles[3 * tile + 1];
        int const r1 = tiles[3 * tile + 2];
        float acc[MI][4][4];
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    acc[i][j][c] = 0.f;
                }
        for (int kt = 0; kt < KT; ++kt, ++it)
        {
            uint32_t const slot = it % STAGES;
            if (kt > 0)
            {
                mbar_wait(sFull + 8 * slot, (it / STAGES) & 1);
            }
            w2_compute_slot<BN, NW>(acc, sA + slot * C::A_BYTES, sW + slot * C::W_BYTES,
                pSW + slot * (C::SW_BYTES / 4), pSA + slot * (C::SA_BYTES / 4), lane, wm, wn, r1 - r0);
            __syncwarp();
            if (lane == 0)
            {
                mbar_arrive(sEmpty + 8 * slot);
            }
        }
        // epilogue: the FP32 accumulators as they are, rows < r1 only
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr)
            {
                int const p = r0 + wm * MI * 16 + mi * 16 + hr * 8 + g;
                if (p < r1)
                {
                    float* orow = out + (int64_t) p * ON + nbl * BN + wn * 32 + tq * 2;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
                    {
                        st_f2(orow + nt * 8, acc[mi][nt][hr * 2], acc[mi][nt][hr * 2 + 1], oev, pol);
                    }
                }
            }
    }
#endif // CZIE_MOE_MX_ENABLED
}

constexpr int kW13Stages = 3;
constexpr int kW2Stages = 3;

template <typename Kernel>
void setSmem(Kernel kernel, int bytes)
{
    // cudaFuncSetAttribute is a host-side function attribute (legal during stream capture); set it on every launch
    // so each device / context of the process has it.
    TLLM_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}

} // namespace

void invokeCzieMoeMxW13(CzieMoeMxW13Params const& p, int32_t numCtas, cudaStream_t stream)
{
    constexpr int BN = kCzieMoeMxW13BN;
    constexpr int SM = w13SmemBytes<BN, kW13Stages>();
    static_assert(SM <= 101376, "czie_moe_mx_w13: shared memory");
    TLLM_CHECK_WITH_INFO(p.n % BN == 0 && p.k % BK == 0, "czie_moe_mx_w13: N must be a multiple of 64 and K of 128");
    int const nb = p.n / BN;
    int64_t const items = p.nTiles * nb;
    if (items == 0)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(items < (int64_t(1) << 31), "czie_moe_mx_w13: too many items");
    int64_t grid = numCtas > 0 ? numCtas : 1;
    if (grid > items)
    {
        grid = items;
    }
    auto kernel = czie_moe_mx_w13_kernel<BN, kW13Stages>;
    setSmem(kernel, SM);
    kernel<<<static_cast<unsigned>(grid), W13Cfg<BN>::THREADS, SM, stream>>>(p.tm1, p.tm3, p.xq, p.xs, p.rows,
        p.tiles, p.s1, p.s3, p.wsel, p.hq, p.hs, p.limit, p.n, p.k, nb, p.expertRows, p.limit > 0.f ? 1 : 0,
        static_cast<int>(items));
    TLLM_CUDA_CHECK(cudaGetLastError());
}

void invokeCzieMoeMxW2Chunk(CzieMoeMxW2Params const& p, int32_t numCtas, cudaStream_t stream)
{
    constexpr int BN = kCzieMoeMxW2BN;
    constexpr int SM = w2SmemBytes<BN, kW2Stages, NCW>();
    static_assert(SM <= 101376, "czie_moe_mx_w2: shared memory");
    TLLM_CHECK_WITH_INFO(p.k % BK == 0 && (p.k / 32) % 4 == 0, "czie_moe_mx_w2: K must be a multiple of 128");
    TLLM_CHECK_WITH_INFO(p.n % BN == 0 && p.nb0 >= 0 && p.nbc > 0 && (p.nb0 + p.nbc) * BN <= p.n
            && p.outStride >= p.nbc * BN,
        "czie_moe_mx_w2: chunk range");
    int64_t const items = p.nTiles * p.nbc;
    if (items == 0)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(items < (int64_t(1) << 31), "czie_moe_mx_w2: too many items");
    int64_t grid = numCtas > 0 ? numCtas : 1;
    if (grid > items)
    {
        grid = items;
    }
    auto kernel = czie_moe_mx_w2_kernel<BN, kW2Stages, NCW>;
    setSmem(kernel, SM);
    kernel<<<static_cast<unsigned>(grid), W2Cfg<BN, NCW>::THREADS, SM, stream>>>(p.tm, p.hq, p.hs, p.tiles, p.s2,
        p.out, p.n, p.k, p.expertRows, p.nb0, p.nbc, p.outStride, static_cast<int>(items), p.evict);
    TLLM_CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
