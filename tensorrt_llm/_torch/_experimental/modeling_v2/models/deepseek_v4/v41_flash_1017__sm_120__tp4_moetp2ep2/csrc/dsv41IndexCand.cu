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

// Compacted-candidate FP4 index scores of the CSA2 prefill indexer, ported from cz-inference-engine 217fcdc4
// (recipes/deepseek_v41/kernels/index_cand.cu v2, idea 742, served as dsv41.index_scores_cand_fp4 "cuda").
//
// out[r, c] = the unmasked score where mask[r, c], else -inf (0xFF80):
//   s_h  = dot(q[r, h, :], dec(k[c]))       BF16 x BF16 -> FP32, mma.sync m16n8k16, K = 128 in 8
//                                            ascending k16 steps into one accumulator (tl.dot's chain)
//   t_h  = bf16(max(bf16(s_h), 0) * w[r, h])  one bf16x2 multiply (RNE): w is BF16, so the exact product of
//                                            two BF16 values rounded once is the FP32 product rounded to BF16
//   acc  = (((+0 + t_0) + t_1) + ...) + t_{H-1}               FP32, in head order
//   out  = bf16(acc)
// dec(k[c]) = bf16(e2m1(code) * 2^(e - 127)) (e = the block's UE8M0 scale byte, 0 -> scale 0): the E2M1
// magnitudes by byte permutes (prmt), the sign bits by one prmt sign-replicate, and one exact bf16x2 multiply by
// the bf16 scale (every E2M1 x 2^k product is a bf16 value: no rounding, subnormal results kept).
//
// Swap-AB: the candidate keys are the MMA M dimension (16-key m-tiles), the heads N (8-head n-tiles).
// Grid (column chunks of NBC 8-key blocks, rows). Each CTA: one query row, NBC blocks:
//   1. compaction: block j is a candidate iff any of its mask bytes is set; non-candidate blocks are
//      written -inf here; candidate block ids (and their 8 mask bits) are listed in shared memory.
//   2. each warp takes steps of 4 listed blocks (32 keys): cp.async of the key rows into its own
//      double-buffered shared rows (pitch 80 B), decode to A fragments, 2 x NT x 8 MMAs, then the
//      epilogue through a shared transpose (one lane per key sums its H heads in order).
// Every column < C is written exactly once. No host syncs; q, k, w, mask read only.
//
// Changes from czie:
//   - key layout: TensorRT-LLM's gathered index prefix (gather_owner_index_keys) keeps the 64 code bytes
//     ([C, 64], 16-B aligned rows) and the 4 UE8M0 bytes (int32 [C]) apart; czie kept 68-B rows (64 codes then 4
//     scale bytes, pitch 68 or 80). The staging copies each row's codes with four 16-B cp.async and its scale
//     word with one 4-B cp.async into the same 80-B shared row czie used (codes at 0, scale word at 64), so
//     everything after the staging is czie's code;
//   - the output row stride is a parameter (czie: C).
// No fast-math dependence: the epilogue uses explicit RN intrinsics.

#include "deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/dsv41IndexCand.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// mul.rn.bf16x2 and the bf16 mma: sm_90 and newer (the target builds 120f).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define DSV41_ICAND_ENABLED 1
#else
#define DSV41_ICAND_ENABLED 0
#endif

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

namespace
{

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kD = 128;
constexpr int kSp = 80;                  // shared row pitch (bytes): 64 code bytes, the scale word at 64
constexpr int kStepKeys = 32;            // keys per warp step (4 blocks)
constexpr int kBuf = kStepKeys * kSp;    // 2560 B per buffer
constexpr uint16_t kNegInf = 0xFF80u;

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s)
{
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
    return d;
}

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b)
{
    uint32_t d = 0;
#if DSV41_ICAND_ENABLED
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
#endif
    return d;
}

__device__ __forceinline__ uint32_t lopOrAnd(uint32_t a, uint32_t b, uint32_t m) // a | (b & m)
{
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(m));
    return d;
}

// byte pair p (byte 0: codes of cols k, k+1; byte 1: k+8, k+9) -> two bf16x2 E2M1 values (unscaled)
__device__ __forceinline__ void decPair(uint32_t p, uint32_t& v0, uint32_t& v1)
{
    uint32_t const sel = p & 0x7777u;
    uint32_t const lo = prmt(0xC0800000u, 0xC0804000u, sel); // low bytes of the bf16 magnitudes
    uint32_t const hi = prmt(0x3F3F3F00u, 0x40404040u, sel); // high bytes
    // sign of nibble i as 0xFF/0x00 byte i (prmt sign-replicate mode): nibbles 0 / 2 are the msbs of
    // (p << 4)'s bytes 0 / 1, nibbles 1 / 3 the msbs of p's bytes 0 / 1
    uint32_t const s = prmt(p << 4, p, 0xD9C8u);
    uint32_t const hs = lopOrAnd(hi, s, 0x80808080u);
    v0 = prmt(lo, hs, 0x5140u);
    v1 = prmt(lo, hs, 0x7362u);
}

__device__ __forceinline__ uint32_t cvtBf16x2(float lo, float hi)
{
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}

__device__ __forceinline__ uint32_t bmax2(uint32_t a, uint32_t b)
{
    uint32_t d;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ void mma16816(float* c, uint32_t const* a, uint32_t b0, uint32_t b1)
{
#if DSV41_ICAND_ENABLED
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void cpAsync4(void* smem, void const* gmem)
{
    uint32_t const s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(s), "l"(gmem));
}

__device__ __forceinline__ void cpAsync16(void* smem, void const* gmem)
{
    uint32_t const s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}

__device__ __forceinline__ void cpCommit()
{
    asm volatile("cp.async.commit_group;");
}

__device__ __forceinline__ void cpWait1()
{
    asm volatile("cp.async.wait_group 1;" ::: "memory");
}

// Issue the cp.async copies of step `st`'s (up to 4 blocks x 8) key rows into buffer `buf`: per block, its 8 rows'
// codes as 32 16-B chunks (one per lane) and their 8 scale words (lanes 0..7). Rows past C are not staged; their
// keys are computed from stale shared bytes and never written.
__device__ __forceinline__ void stageKeys(uint8_t* buf, uint8_t const* __restrict__ kData, int64_t pitch,
    uint32_t const* __restrict__ kScale, int const* lblk, int nCand, int st, int c, int lane)
{
#pragma unroll
    for (int b = 0; b < 4; ++b)
    {
        int const li = st * 4 + b;
        if (li >= nCand)
        {
            break;
        }
        int const blk = lblk[li];
        int const r = lane >> 2;
        int const chunk = lane & 3;
        int const col = blk * 8 + r;
        if (col < c)
        {
            cpAsync16(buf + (b * 8 + r) * kSp + chunk * 16, kData + static_cast<int64_t>(col) * pitch + chunk * 16);
        }
        if (lane < 8)
        {
            int const colS = blk * 8 + lane;
            if (colS < c)
            {
                cpAsync4(buf + (b * 8 + lane) * kSp + 64, kScale + colS);
            }
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(kThreads) dsv41IndexCandKernel(Dsv41IndexCandParams const p)
{
#if DSV41_ICAND_ENABLED
    constexpr int H = NT * 8;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* bufs = smem;                                           // [kWarps][2][kBuf]
    int* lblk = reinterpret_cast<int*>(smem + kWarps * 2 * kBuf); // [nbc]
    uint8_t* lbits = reinterpret_cast<uint8_t*>(lblk + p.nbc);     // [nbc]
    __shared__ int wcount[kWarps];
    __shared__ int sTotal;

    int const C = p.c;
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const g = lane >> 2, tg = lane & 3;
    int64_t const row = blockIdx.y;
    int const nb = (C + 7) >> 3;
    int const jb0 = blockIdx.x * p.nbc;
    int const jb1 = min(nb, jb0 + p.nbc);
    uint8_t const* mrow = p.mask + row * p.maskStride;
    uint16_t* orow = p.out + row * p.outStride;

    // ---- 1. compaction (+ -inf for non-candidate blocks) ----
    if (tid == 0)
    {
        sTotal = 0;
    }
    __syncthreads();
    for (int base = jb0; base < jb1; base += kThreads)
    {
        int const j = base + tid;
        uint32_t bits = 0;
        if (j < jb1)
        {
            int const c0 = j * 8;
            if (c0 + 8 <= C && ((reinterpret_cast<uintptr_t>(mrow + c0) & 7) == 0))
            {
                uint64_t const x = *reinterpret_cast<uint64_t const*>(mrow + c0);
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    bits |= (((x >> (8 * i)) & 0xFF) != 0 ? 1u : 0u) << i;
                }
            }
            else
            {
                for (int i = 0; i < 8 && c0 + i < C; ++i)
                {
                    bits |= (mrow[c0 + i] != 0 ? 1u : 0u) << i;
                }
            }
            if (bits == 0)
            {
                uint16_t* o = orow + c0;
                if (c0 + 8 <= C && ((reinterpret_cast<uintptr_t>(o) & 15) == 0))
                {
                    *reinterpret_cast<uint4*>(o) = make_uint4(0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u);
                }
                else
                {
                    for (int i = 0; i < 8 && c0 + i < C; ++i)
                    {
                        o[i] = kNegInf;
                    }
                }
            }
        }
        bool const cand = bits != 0;
        unsigned const bal = __ballot_sync(0xffffffffu, cand);
        if (lane == 0)
        {
            wcount[warp] = __popc(bal);
        }
        __syncthreads();
        int off = sTotal;
        for (int i = 0; i < warp; ++i)
        {
            off += wcount[i];
        }
        if (cand)
        {
            int const pos = off + __popc(bal & ((1u << lane) - 1u));
            lblk[pos] = j;
            lbits[pos] = static_cast<uint8_t>(bits);
        }
        __syncthreads();
        if (tid == 0)
        {
            int t = sTotal;
            for (int i = 0; i < kWarps; ++i)
            {
                t += wcount[i];
            }
            sTotal = t;
        }
        __syncthreads();
    }
    int const nCand = sTotal;
    int const nSteps = (nCand + 3) >> 2;
    if (warp >= nSteps)
    {
        return;
    }

    // ---- q fragments (B, col-major 16x8 per n-tile and k-step) and w ----
    uint16_t const* qrow = p.q + row * static_cast<int64_t>(H * kD);
    uint32_t bq[NT][8][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
    {
        uint32_t const* qh = reinterpret_cast<uint32_t const*>(qrow + (nt * 8 + g) * kD);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk)
        {
            bq[nt][kk][0] = __ldg(qh + kk * 8 + tg);
            bq[nt][kk][1] = __ldg(qh + kk * 8 + 4 + tg);
        }
    }
    uint32_t w2[NT]; // bf16x2 (w[nt*8 + 2tg], w[nt*8 + 2tg + 1])
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
    {
        w2[nt] = *reinterpret_cast<uint32_t const*>(p.w + row * H + nt * 8 + 2 * tg);
    }

    uint8_t* wbuf = bufs + warp * 2 * kBuf;
    uint32_t const psel = static_cast<uint32_t>(tg) | (static_cast<uint32_t>(tg + 4) << 4);

    stageKeys(wbuf, p.kData, p.kPitch, p.kScale, lblk, nCand, warp, C, lane);
    cpCommit();
    int it = 0;
    for (int st = warp; st < nSteps; st += kWarps, ++it)
    {
        uint8_t* cur = wbuf + (it & 1) * kBuf;
        int const nx = st + kWarps;
        if (nx < nSteps)
        {
            stageKeys(wbuf + ((it + 1) & 1) * kBuf, p.kData, p.kPitch, p.kScale, lblk, nCand, nx, C, lane);
        }
        cpCommit();
        cpWait1();
        __syncwarp();

        float acc[2][NT][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
        {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
            {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    acc[mt][nt][i] = 0.f;
                }
            }
        }

        // scale words of this thread's 4 rows: mt*16 + g, mt*16 + g + 8
        uint32_t sw[2][2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
        {
#pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                sw[mt][h] = *reinterpret_cast<uint32_t const*>(cur + (mt * 16 + g + 8 * h) * kSp + 64);
            }
        }

#pragma unroll
        for (int kk = 0; kk < 8; ++kk)
        {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
            {
#pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    uint8_t const* rp = cur + (mt * 16 + g + 8 * h) * kSp + kk * 8;
                    uint2 const wd = *reinterpret_cast<uint2 const*>(rp);
                    uint32_t const pr = prmt(wd.x, wd.y, psel);
                    uint32_t v0, v1;
                    decPair(pr, v0, v1);
                    uint32_t const e = (sw[mt][h] >> (8 * (kk >> 1))) & 0xFFu;
                    uint32_t const s2 = e * 0x00800080u;
                    a[mt][h] = bmul2(v0, s2);     // reg 0 (row g) / reg 1 (row g + 8): cols 2tg..
                    a[mt][2 + h] = bmul2(v1, s2); // reg 2 / reg 3: cols 2tg + 8..
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
            {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                {
                    mma16816(acc[mt][nt], a[mt], bq[nt][kk][0], bq[nt][kk][1]);
                }
            }
        }
        __syncwarp(); // every lane's A reads of `cur` are done: reuse it as the transpose buffer

        // epilogue part 1: t values (bf16) into cur[key][h], pitch kSp bytes
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
        {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
            {
#pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    uint32_t const sb = bmax2(cvtBf16x2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]), 0u);
                    uint32_t const pk = bmul2(sb, w2[nt]);
                    *reinterpret_cast<uint32_t*>(cur + (mt * 16 + g + 8 * h) * kSp + (nt * 8 + 2 * tg) * 2) = pk;
                }
            }
        }
        __syncwarp();
        // part 2: lane = key; sum its H heads in order from +0
        {
            int const li = st * 4 + (lane >> 3);
            uint32_t const* tr = reinterpret_cast<uint32_t const*>(cur + lane * kSp);
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < H / 2; ++i)
            {
                uint32_t const pk = tr[i];
                s = __fadd_rn(s, __uint_as_float(pk << 16));
                s = __fadd_rn(s, __uint_as_float(pk & 0xFFFF0000u));
            }
            if (li < nCand)
            {
                int const col = lblk[li] * 8 + (lane & 7);
                if (col < C)
                {
                    bool const on = (lbits[li] >> (lane & 7)) & 1;
                    orow[col] = on ? __bfloat16_as_ushort(__float2bfloat16_rn(s)) : kNegInf;
                }
            }
        }
        __syncwarp(); // the transpose reads are done before this buffer is staged again
    }
#endif
}

} // namespace

void invokeDsv41IndexCand(Dsv41IndexCandParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(params.h == 8 || params.h == 16 || params.h == 32,
        "dsv41_index_scores_cand: heads must be 8, 16 or 32 (got %d)", params.h);
    TLLM_CHECK_WITH_INFO(params.nbc >= 32 && params.nbc <= kDsv41IndexCandMaxNbc && params.nbc % 4 == 0,
        "dsv41_index_scores_cand: unsupported nbc %d", params.nbc);
    TLLM_CHECK_WITH_INFO(params.m >= 0 && params.m < 65536 && params.c >= 0 && params.c < (1 << 30),
        "dsv41_index_scores_cand: unsupported shape m=%d c=%d", params.m, params.c);
    TLLM_CHECK_WITH_INFO(params.kPitch % 16 == 0 && (reinterpret_cast<uintptr_t>(params.kData) & 15) == 0,
        "dsv41_index_scores_cand: key codes must be 16-byte aligned rows");
    if (params.m == 0 || params.c == 0)
    {
        return;
    }
    int const nb = (params.c + 7) / 8;
    dim3 const grid((nb + params.nbc - 1) / params.nbc, params.m);
    size_t const smemBytes = kWarps * 2 * kBuf + static_cast<size_t>(params.nbc) * 5 + 16; // <= 28 KiB
    switch (params.h)
    {
    case 8: dsv41IndexCandKernel<1><<<grid, kThreads, smemBytes, stream>>>(params); break;
    case 16: dsv41IndexCandKernel<2><<<grid, kThreads, smemBytes, stream>>>(params); break;
    default: dsv41IndexCandKernel<4><<<grid, kThreads, smemBytes, stream>>>(params); break;
    }
    TLLM_CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
