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

// The MiniMax-M3 decode router chain as one launch that stages the step's routes for MegaMoE: the router GEMM of
// cat([x] * 3) against the split router weight, its ordered split-K reduce and the MiniMax-M3 top-k, writing the FP32
// logits and the route stage's outputs (layerRouteStage.cu) straight into the MegaMoE launch bucket's staging rows:
// int64 ids (the slots holding the experts under an expert placement), FP32 weights, and the padding contract (-1 / 0)
// for rows past the forward's live-row word and for the bucket's tail.
//
// * GEMM tiles (rows x experts x one split-K part): mma.sync m16n8k16 BF16 with one FP32 accumulator chained over the
//   part's k16 steps in K order, a TMA / mbarrier pipeline, x read through the cat (k % 6144), the weight loaded before
//   the grid-dependency wait. The split-K part count S of each row count is the one of cuBLAS's tactic at that row
//   count and the parts are summed in part order, as its split-K reduce does, so the logits are cuBLAS's bit for bit.
// * The reduce and the top-k (the stock single-group top-k with the same value / index key and the same
//   double-precision renormalization) run either in a cluster of S CTAs per 16-row tile through distributed shared
//   memory (the cluster form) or in spinner CTAs that wait on a row tile's GEMM CTAs (the counter-gated form, 32 or 64
//   rows per tile).
// * The cluster form's tail loads the bias, slot ids and live-row word under the GEMM main loop, loads every peer's
//   partial tile before its first add, gathers slot ids by warp shuffle, and arrives on the cluster barrier right
//   after the reduce and waits on it only before exit; each owned row's ordered reduce and its top-k run in one warp,
//   lane l holding experts 4l .. 4l + 3.
//
// Compiled without fast math: the sigmoid and the renormalization round as the stock route stage does.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/layerRouterChain.h"

#include <cooperative_groups.h>
#include <cstdint>
#include <cstdio>
#include <cub/cub.cuh>
#include <cuda.h>
#include <cuda_bf16.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31Sm103Dep
{
namespace
{

namespace cg = cooperative_groups;

constexpr int NE = kRouterChainExperts;
constexpr int HID = kRouterChainHidden;
constexpr int KTOT = kRouterChainHidden * kRouterChainTerms;
constexpr int NCHUNK = 288;
constexpr int STAGES = 12;
constexpr int THREADS = 192; // warps 0-3: MMA consumers / spinner rows, warp 4: TMA producer, warp 5: bucket tail
constexpr int NT = 32;       // experts per tile
constexpr int NTILES_N = NE / NT;
constexpr int ROWS_PER_SPIN = kRouterChainRowsPerSpin;

struct Params
{
    float const* bias;
    float* partials;
    float* logits;
    int* cnt1;
    int* cnt2;
    int M;
    int S;
    int per;
    int topk;
    double scaling;
    int pow2;
    // MegaMoE route staging: int64 ids / fp32 weights of rows [0, st_rows) with row strides, the forward's live-row
    // word (nullptr: every row live) and an expert -> slot table (nullptr: ids are expert ids).
    int64_t* st_idx;
    float* st_w;
    int32_t const* st_word;
    int32_t const* st_slots;
    int st_rows;
    int st_istride;
    int st_wstride;
    // 1: before the grid dependency wait, the producer also asks L2 for the weight tiles of the stages beyond the
    // shared-memory ring, so the whole part's weight streams while the previous kernel still runs. Prefetches change
    // no byte this kernel reads.
    int l2pf;
};

__device__ __forceinline__ uint32_t smem_u32(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void sync_main()
{
    asm volatile("bar.sync 1, 160;\n" ::: "memory");
} // warps 0-4 (not the bucket tail warp)

__device__ __forceinline__ void sync_cons()
{
    asm volatile("bar.sync 2, 128;\n" ::: "memory");
} // consumer warps 0-3

__device__ __forceinline__ void pdl_wait()
{
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

__device__ __forceinline__ void pdl_launch()
{
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma16816(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---- TMA + mbarrier ----
__device__ __forceinline__ void mbar_init(uint32_t bar, int count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}

__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity)
{
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" ::
            "r"(bar),
        "r"(parity)
        : "memory");
}

__device__ __forceinline__ void tma2d(uint32_t dst, CUtensorMap const* tm, int c0, int c1, uint32_t bar)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::
            "r"(dst),
        "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(bar)
        : "memory");
}

// L2 prefetch of one TMA box (no shared memory, no barrier): the tile's later TMA load hits L2.
__device__ __forceinline__ void tma2d_prefetch_l2(CUtensorMap const* tm, int c0, int c1)
{
    asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global [%0, {%1, %2}];\n" ::"l"(reinterpret_cast<uint64_t>(tm)),
                 "r"(c0), "r"(c1)
                 : "memory");
}

// ---- stage: split-K partial of one (row tile, expert tile, part) ----
// A tile [MT_ rows][64 k] and W tile [NT rows][64 k] per stage, 128B-swizzled TMA boxes (16B chunk ^ (row & 7)).
// The last row tile may run past M (TMA zero-fills those rows); their partial rows are not stored.
template <int MT_>
__device__ __forceinline__ void gemm_tile(Params const& p, CUtensorMap const* tm_x, CUtensorMap const* tm_w, int mt,
    int nt, int s, uint8_t* smem_raw, uint64_t* bars)
{
    constexpr int STAGE_BYTES = (MT_ + NT) * 128;
    constexpr int MI = MT_ / 32; // m16 tiles per warp
    int const t = threadIdx.x, warp = t >> 5, lane = t & 31;
    int const m0 = mt * MT_, n0 = nt * NT;
    int const c0 = s * p.per, c1 = min(c0 + p.per, NCHUNK), nc = c1 - c0;
    const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
    const uint32_t full0 = smem_u32(bars), empty0 = full0 + 8 * STAGES;
    if (t == 0)
    {
        for (int i = 0; i < STAGES; i++)
        {
            mbar_init(full0 + 8 * i, 1);
            mbar_init(empty0 + 8 * i, 4);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    sync_main();
    const uint32_t bytes = STAGE_BYTES;
    if (warp == 4)
    {
        if (lane == 0)
        { // producer
            int const pre = min(STAGES, nc);
            for (int i = 0; i < pre; i++)
            { // weights first: independent of the previous kernel
                mbar_expect(full0 + 8 * i, bytes);
                tma2d(sbase + i * STAGE_BYTES + MT_ * 128, tm_w, (c0 + i) * 64, n0, full0 + 8 * i);
            }
            if (p.l2pf)
                for (int i = pre; i < nc; i++)
                    tma2d_prefetch_l2(tm_w, (c0 + i) * 64, n0);
            pdl_wait();
            for (int i = 0; i < pre; i++)
                tma2d(sbase + i * STAGE_BYTES, tm_x, ((c0 + i) * 64) % HID, m0, full0 + 8 * i);
            for (int i = STAGES; i < nc; i++)
            {
                int const st = i % STAGES;
                mbar_wait(empty0 + 8 * st, ((i / STAGES) - 1) & 1);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                mbar_expect(full0 + 8 * st, bytes);
                tma2d(sbase + st * STAGE_BYTES + MT_ * 128, tm_w, (c0 + i) * 64, n0, full0 + 8 * st);
                tma2d(sbase + st * STAGE_BYTES, tm_x, ((c0 + i) * 64) % HID, m0, full0 + 8 * st);
            }
        }
        return;
    }
    float acc[MI][2][4];
#pragma unroll
    for (int mi = 0; mi < MI; mi++)
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 4; j++)
                acc[mi][i][j] = 0.f;
    int const wm = warp & 1, wn = warp >> 1; // warp rows [wm * MI * 16 ...), expert columns [wn * 16 ...)
    for (int i = 0; i < nc; i++)
    {
        int const st = i % STAGES;
        mbar_wait(full0 + 8 * st, (i / STAGES) & 1);
        const uint32_t aS = sbase + st * STAGE_BYTES, wS = aS + MT_ * 128;
#pragma unroll
        for (int ks = 0; ks < 4; ks++)
        {
            uint32_t b0, b1, b2, b3;
            {
                int row = wn * 16 + (lane & 7) + (lane >> 4) * 8;
                int ch = 2 * ks + ((lane >> 3) & 1);
                ldsm4(b0, b1, b2, b3, wS + row * 128 + ((ch ^ (row & 7)) << 4));
            }
#pragma unroll
            for (int mi = 0; mi < MI; mi++)
            {
                uint32_t a0, a1, a2, a3;
                int row = (wm * MI + mi) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                int ch = 2 * ks + (lane >> 4);
                ldsm4(a0, a1, a2, a3, aS + row * 128 + ((ch ^ (row & 7)) << 4));
                mma16816(acc[mi][0], a0, a1, a2, a3, b0, b1);
                mma16816(acc[mi][1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncwarp();
        if (lane == 0)
            mbar_arrive(empty0 + 8 * st); // this warp is done reading stage st
    }
    // partial -> global scratch [S][M][NE]
    int const g = lane >> 2, tq = lane & 3;
    float* part = p.partials + (size_t) s * p.M * NE;
#pragma unroll
    for (int mi = 0; mi < MI; mi++)
#pragma unroll
        for (int j = 0; j < 2; j++)
        {
            int col = n0 + wn * 16 + j * 8 + 2 * tq;
            int r0 = m0 + (wm * MI + mi) * 16 + g;
            if (r0 < p.M)
                *reinterpret_cast<float2*>(part + (size_t) r0 * NE + col) = make_float2(acc[mi][j][0], acc[mi][j][1]);
            if (r0 + 8 < p.M)
                *reinterpret_cast<float2*>(part + (size_t) (r0 + 8) * NE + col)
                    = make_float2(acc[mi][j][2], acc[mi][j][3]);
        }
}

// ---- stage: ordered sum of the S parts -> logits, then top-k, for 8 rows (two per warp, 16 lanes each) ----
// Spin-waits for the row tile's GEMM CTAs (cnt1[mt] reaches S * NTILES_N). The spinners have the highest block ids, so
// every GEMM CTA is already dispatched when one runs (in-order block dispatch) and never waits for a spinner; the wait
// traps after ~10 s.
__device__ __forceinline__ float sigmoid_accurate(float x)
{
    return 0.5f * tanhf(0.5f * x) + 0.5f;
}

// stock: static_cast<float>(scoreNorm * routedScalingFactor / (redNorm + 1e-20)) evaluated in double (FP64 is slow on
// this part). For a power-of-two scaling and red > 1e-3 the double expression is RN24(RN53(a / red)) with a = v *
// scaling exact, so it equals the single-rounded float quotient unless a / red lies within 2^-53 (relative) of a float
// rounding midpoint; that case, and anything else, takes the double path.
__device__ __forceinline__ float norm_weight(float v, float red, double scaling, int pow2)
{
    if (pow2 && red > 1e-3f)
    {
        float const a = v * static_cast<float>(scaling);
        if (a == 0.f)
            return 0.f;
        float const f = __fdiv_rn(a, red);
        const uint32_t eb = (__float_as_uint(f) >> 23) & 0xFFu;
        if (eb > 60u && eb < 250u)
        {
            float const r = fmaf(-f, red, a);                // exact remainder
            float const halfb
                = __uint_as_float(((eb - 24u) << 23)) * red; // half an ulp of f, times red (power of two: exact)
            if (fabsf(fabsf(r) - halfb) > 0x1p-50f * fabsf(a))
                return f;
        }
    }
    return static_cast<float>(v * scaling / (red + 1e-20));
}

// ---- staged outputs (MegaMoE route staging), the route stage's contract (layerRouteStage.cu) ----
// The live rows of a launch over numTokens rows under the forward's live-row word (bits 0-15: real requests R, bits
// 16-31: requests P): none when P is 0, all when R >= P or P does not divide numTokens, else numTokens / P * R.
// Verbatim m31_live_rows (layerRouteStage.cu) / live_rows.live_row_count.
__device__ __forceinline__ int64_t m31_live_rows(int32_t const word, int64_t const numTokens)
{
    int64_t const real = static_cast<int64_t>(static_cast<uint32_t>(word) & 0xFFFFu);
    int64_t const requests = static_cast<int64_t>((static_cast<uint32_t>(word) >> 16) & 0xFFFFu);
    if (requests == 0)
        return 0;
    if (real < requests && numTokens % requests == 0)
        return numTokens / requests * real;
    return numTokens;
}

__device__ __forceinline__ int64_t staged_live(Params const& p)
{
    return p.st_word == nullptr ? static_cast<int64_t>(p.M) : m31_live_rows(*p.st_word, p.M);
}

// The bucket's tail rows [M, st_rows): the padding contract, by the 32 lanes of one warp. Callers run it after the grid
// dependency wait (the buffers' previous reader is a kernel earlier in the stream).
__device__ __forceinline__ void staged_tail(Params const& p, int lane)
{
    int const n = (p.st_rows - p.M) * p.topk;
    for (int i = lane; i < n; i += 32)
    {
        const size_t row = p.M + i / p.topk;
        int const k = i % p.topk;
        p.st_idx[row * p.st_istride + k] = -1;
        p.st_w[row * p.st_wstride + k] = 0.f;
    }
}

template <int MT_, int K>
__device__ __forceinline__ void reduce_topk_rows(Params const& p, int sp, uint8_t* smem)
{
    int const t = threadIdx.x, warp = t >> 5, lane = t & 31, h = lane >> 4, sub = lane & 15;
    int const row0 = sp * ROWS_PER_SPIN, mt = row0 / MT_;
    float* sS = reinterpret_cast<float*>(smem); // [8][128] sigmoid scores
    float bi[8];
    {
        float4 b0 = __ldg(reinterpret_cast<float4 const*>(p.bias + sub * 8)),
               b1 = __ldg(reinterpret_cast<float4 const*>(p.bias + sub * 8 + 4));
        bi[0] = b0.x;
        bi[1] = b0.y;
        bi[2] = b0.z;
        bi[3] = b0.w;
        bi[4] = b1.x;
        bi[5] = b1.y;
        bi[6] = b1.z;
        bi[7] = b1.w;
    }
    if (t == 0)
    {
        // The grid dependency wait first, so the previous launch of this kernel (same counters) has finished and its
        // counter reset is visible before this spinner reads cnt1 (back-to-back launches under PDL), and the staging
        // buffers' previous reader is done before the writes below.
        pdl_wait();
        int const need = p.S * NTILES_N;
        long long t0 = clock64();
        while (true)
        {
            int v;
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p.cnt1 + mt) : "memory");
            if (v >= need)
                break;
            if (clock64() - t0 > 20000000000LL)
            {
                printf("router chain: wait for GEMM tiles timed out (mt %d, %d of %d)\n", mt, v, need);
                __trap();
            }
        }
    }
    sync_main();
    __threadfence();
    // Warps 0-3 reduce and route the spinner's 8 rows, two rows per warp; warp 4 (the GEMM tiles' TMA producer)
    // only joins the two barriers.
    if (warp < 4)
    {
        // Lean tail: the live-row count and the slot ids of experts sub * 8 .. sub * 8 + 7, loaded beside the partial
        // tiles instead of after the top-k.
        const int64_t live = staged_live(p);
        int lt_slot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (p.st_slots != nullptr)
        {
#pragma unroll
            for (int j = 0; j < 8; j++)
                lt_slot[j] = p.st_slots[sub * 8 + j];
        }
        int const rl = warp * 2 + h; // row within the 8
        const size_t grow = row0 + rl;
        float a[8];
        {
            const size_t stride = (size_t) p.M * NE;
            const size_t off = grow * NE + sub * 8;
            float4 u[16], v[16];
#pragma unroll
            for (int s = 0; s < 16; s++)
                if (s < p.S)
                {
                    u[s] = __ldcg(reinterpret_cast<float4 const*>(p.partials + s * stride + off));
                    v[s] = __ldcg(reinterpret_cast<float4 const*>(p.partials + s * stride + off + 4));
                }
            float4 x0 = u[0], x1 = v[0];
#pragma unroll
            for (int s = 1; s < 16; s++)
                if (s < p.S)
                {
                    x0.x = x0.x + u[s].x;
                    x0.y = x0.y + u[s].y;
                    x0.z = x0.z + u[s].z;
                    x0.w = x0.w + u[s].w;
                    x1.x = x1.x + v[s].x;
                    x1.y = x1.y + v[s].y;
                    x1.z = x1.z + v[s].z;
                    x1.w = x1.w + v[s].w;
                }
            *reinterpret_cast<float4*>(p.logits + off) = x0;
            *reinterpret_cast<float4*>(p.logits + off + 4) = x1;
            a[0] = x0.x;
            a[1] = x0.y;
            a[2] = x0.z;
            a[3] = x0.w;
            a[4] = x1.x;
            a[5] = x1.y;
            a[6] = x1.z;
            a[7] = x1.w;
        }
        uint32_t key[8];
#pragma unroll
        for (int j = 0; j < 8; j++)
        {
            float sg = sigmoid_accurate(a[j]);
            sS[rl * NE + sub * 8 + j] = sg;
            float sb = sg + bi[j];
            key[j] = cub::Traits<float>::TwiddleIn(reinterpret_cast<typename cub::Traits<float>::UnsignedBits&>(sb));
        }
        __syncwarp();
        const uint32_t mask = h ? 0xFFFF0000u : 0x0000FFFFu;
        int sel[K];
#pragma unroll
        for (int k = 0; k < K; k++)
        {
            uint32_t m
                = max(max(max(key[0], key[1]), max(key[2], key[3])), max(max(key[4], key[5]), max(key[6], key[7])));
            uint32_t best = __reduce_max_sync(mask, m);
            uint32_t ci = 0xFFFFu;
#pragma unroll
            for (int j = 7; j >= 0; j--)
                if (key[j] == best)
                    ci = sub * 8 + j;
            uint32_t win = __reduce_min_sync(mask, ci);
            sel[k] = static_cast<int>(win);
#pragma unroll
            for (int j = 0; j < 8; j++)
                if (win == static_cast<uint32_t>(sub * 8 + j))
                    key[j] = 0;
        }
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; k++)
            v[k] = (k < K) ? sS[rl * NE + sel[k < K ? k : 0]] : 0.f;
        float a0 = v[0] + v[4], a1 = v[1] + v[5], a2 = v[2] + v[6], a3 = v[3] + v[7];
        float red = (a0 + a2) + (a1 + a3);
        // The selected experts' slot ids, from the lane of this half-warp holding each expert (sel[k] is the same in
        // its 16 lanes).
        int lt_id[K];
#pragma unroll
        for (int k = 0; k < K; k++)
        {
            lt_id[k] = sel[k];
            if (p.st_slots != nullptr)
            {
                int const jj = sel[k] & 7;
                int mine = lt_slot[0];
#pragma unroll
                for (int j = 1; j < 8; j++)
                    if (jj == j)
                        mine = lt_slot[j];
                lt_id[k] = __shfl_sync(0xffffffffu, mine, h * 16 + (sel[k] >> 3));
            }
        }
#pragma unroll
        for (int k = 0; k < K; k++)
        {
            if (sub == k)
            {
                float fs = norm_weight(v[k], red, p.scaling, p.pow2);
                // A live row: the selected expert's id (or the slot holding it) and its weight; else -1 / 0.
                bool const on = static_cast<int64_t>(grow) < live;
                p.st_idx[grow * p.st_istride + k] = on ? static_cast<int64_t>(lt_id[k]) : int64_t{-1};
                p.st_w[grow * p.st_wstride + k] = on ? fs : 0.f;
            }
        }
    }
    sync_main();
    if (t == 0)
    {
        int done = atomicAdd(&p.cnt2[mt], 1);
        // The last row tile may hold fewer rows (M % MT_ != 0), so fewer spinners.
        int const spinners = min(MT_, p.M - mt * MT_) / ROWS_PER_SPIN;
        if (done == spinners - 1)
        {
            p.cnt1[mt] = 0;
            p.cnt2[mt] = 0;
        }
    }
}

template <int MT_, int K>
__global__ void __launch_bounds__(THREADS)
    router_chain_kernel(const __grid_constant__ CUtensorMap tm_x, const __grid_constant__ CUtensorMap tm_w, Params p)
{
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ __align__(8) uint64_t bars[2 * STAGES];
    int const mtiles = (p.M + MT_ - 1) / MT_;
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 5)
    {
        if (blockIdx.x == gridDim.x - 1)
        { // the staging bucket's tail rows, after the grid dependency wait
            pdl_wait();
            staged_tail(p, lane);
        }
        pdl_launch();
        return;
    }
    int const gemm_ctas = mtiles * NTILES_N * p.S;
    int const bid = blockIdx.x;
    if (bid < gemm_ctas)
    {
        int const mt = bid % mtiles, r = bid / mtiles, nt = r % NTILES_N, s = r / NTILES_N;
        gemm_tile<MT_>(p, &tm_x, &tm_w, mt, nt, s, smem, bars);
        if (warp < 4)
        {
            sync_cons();
            if (threadIdx.x == 0)
            {
                __threadfence(); // releases the CTA's partial stores (ordered before by the barrier) to the spinners
                atomicAdd(&p.cnt1[mt], 1);
            }
        }
    }
    else
    {
        reduce_topk_rows<MT_, K>(p, bid - gemm_ctas, smem);
    }
    pdl_launch();
}

// =====================  cluster form  =====================
// One cluster of S CTAs per 16-row tile: CTA `rank` computes split-K part `rank` for all 128 experts (A box 16 x 64, W
// box 128 x 64 per stage), the S partial tiles are reduced in part order through distributed shared memory (no global
// round trip), and the CTA owning a row (row = rank, rank + S) runs the stock top-k on it. The tile stays in the
// cluster: no counters, tags or spinners.
constexpr int CL_STAGES = 6;
constexpr int CL_STAGE_BYTES = (16 + 128) * 128; // A 2 KiB + W 16 KiB

// LaneWeights: lanes 0 .. K-1 each take one routed slot's score and id, then normalize and write together, in place of
// one lane per slot in turn.
template <int K, bool LaneWeights>
__global__ void __launch_bounds__(THREADS)
    router_cluster_kernel(const __grid_constant__ CUtensorMap tm_x, const __grid_constant__ CUtensorMap tm_w, Params p)
{
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t bars[2 * CL_STAGES];
    cg::cluster_group cl = cg::this_cluster();
    int const s = static_cast<int>(cl.block_rank()), S = p.S;
    int const mt = blockIdx.x / S, m0 = mt * 16;
    int const t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
    float* sP = reinterpret_cast<float*>(
        smem_raw + (sbase - smem_u32(smem_raw)) + CL_STAGES * CL_STAGE_BYTES); // [16][128] partial
    float* sS = sP + 16 * NE;                                                  // [16][128] sigmoid
    const uint32_t full0 = smem_u32(bars), empty0 = full0 + 8 * CL_STAGES;
    int const c0 = s * p.per, c1 = min(c0 + p.per, NCHUNK), nc = c1 - c0;
    // Lean tail: each consumer lane holds the bias and slot ids of experts lane * 4 .. lane * 4 + 3 and the live-row
    // count in registers, loaded under the GEMM main loop instead of after the reduce.
    float lt_bias[4] = {0.f, 0.f, 0.f, 0.f};
    int lt_slot[4] = {0, 0, 0, 0};
    int64_t lt_live = 0;
    bool lt_loaded = false;
    if (t == 0)
    {
        for (int i = 0; i < CL_STAGES; i++)
        {
            mbar_init(full0 + 8 * i, 1);
            mbar_init(empty0 + 8 * i, 4);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    if (warp == 4)
    {
        if (lane == 0)
        { // TMA producer
            int const pre = min(CL_STAGES, nc);
            for (int i = 0; i < pre; i++)
            { // weights first (independent of the previous kernel)
                mbar_expect(full0 + 8 * i, CL_STAGE_BYTES);
                tma2d(sbase + i * CL_STAGE_BYTES + 2048, &tm_w, (c0 + i) * 64, 0, full0 + 8 * i);
            }
            if (p.l2pf)
                for (int i = pre; i < nc; i++)
                    tma2d_prefetch_l2(&tm_w, (c0 + i) * 64, 0);
            pdl_wait();
            for (int i = 0; i < pre; i++)
                tma2d(sbase + i * CL_STAGE_BYTES, &tm_x, ((c0 + i) * 64) % HID, m0, full0 + 8 * i);
            for (int i = CL_STAGES; i < nc; i++)
            {
                int const st = i % CL_STAGES;
                mbar_wait(empty0 + 8 * st, ((i / CL_STAGES) - 1) & 1);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                mbar_expect(full0 + 8 * st, CL_STAGE_BYTES);
                tma2d(sbase + st * CL_STAGE_BYTES + 2048, &tm_w, (c0 + i) * 64, 0, full0 + 8 * st);
                tma2d(sbase + st * CL_STAGE_BYTES, &tm_x, ((c0 + i) * 64) % HID, m0, full0 + 8 * st);
            }
        }
    }
    else if (warp < 4)
    { // consumers: expert columns [warp * 32, warp * 32 + 32) of all 16 rows
        float acc[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = 0.f;
        for (int i = 0; i < nc; i++)
        {
            int const st = i % CL_STAGES;
            mbar_wait(full0 + 8 * st, (i / CL_STAGES) & 1);
            // The first full stage holds an x tile the producer loaded after its grid-dependency wait: reads issued
            // here are ordered after that wait, as the stock tail's reads after the cluster barrier are.
            if (i == 0)
            {
#pragma unroll
                for (int j = 0; j < 4; j++)
                    lt_bias[j] = __ldg(p.bias + lane * 4 + j);
                if (p.st_slots != nullptr)
                {
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        lt_slot[j] = p.st_slots[lane * 4 + j];
                }
                lt_live = staged_live(p);
                lt_loaded = true;
            }
            const uint32_t aS = sbase + st * CL_STAGE_BYTES, wS = aS + 2048;
#pragma unroll
            for (int ks = 0; ks < 4; ks++)
            {
                uint32_t a0, a1, a2, a3;
                {
                    int row = (lane & 7) + ((lane >> 3) & 1) * 8, ch = 2 * ks + (lane >> 4);
                    ldsm4(a0, a1, a2, a3, aS + row * 128 + ((ch ^ (row & 7)) << 4));
                }
#pragma unroll
                for (int h = 0; h < 2; h++)
                {
                    uint32_t b0, b1, b2, b3;
                    int row = warp * 32 + h * 16 + (lane & 7) + (lane >> 4) * 8, ch = 2 * ks + ((lane >> 3) & 1);
                    ldsm4(b0, b1, b2, b3, wS + row * 128 + ((ch ^ (row & 7)) << 4));
                    mma16816(acc[2 * h], a0, a1, a2, a3, b0, b1);
                    mma16816(acc[2 * h + 1], a0, a1, a2, a3, b2, b3);
                }
            }
            __syncwarp();
            if (lane == 0)
                mbar_arrive(empty0 + 8 * st);
        }
        int const g = lane >> 2, tq = lane & 3;
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
        {
            int const col = warp * 32 + nt * 8 + 2 * tq;
            *reinterpret_cast<float2*>(sP + g * NE + col) = make_float2(acc[nt][0], acc[nt][1]);
            *reinterpret_cast<float2*>(sP + (g + 8) * NE + col) = make_float2(acc[nt][2], acc[nt][3]);
        }
    }
    __syncwarp();        // the aligned cluster barrier needs a converged warp (the producer lane ran alone)
    cl.sync();           // all S partial tiles are in shared memory
    bool lt_reduced = false;
    bool wr_own = false; // this warp owns a live row (warp w: row s + w * S)
    float wr_acc[4] = {0.f, 0.f, 0.f, 0.f}; // its logits of experts lane * 4 .. lane * 4 + 3
    if (S >= 6)
    {                                       // at most three owned rows: every peer value is loaded before the first add
        lt_reduced = true;
        // Warp route: warp w < 3 reduces its owned row s + w * S alone, lane l holding experts 4l .. 4l + 3 (the
        // top-k's own layout): S 16-byte loads from the peers' partial tiles, all issued before the first add, then
        // per expert the same sum part 0 + part 1 + ... + part S-1. The row stays in registers for the top-k below.
        if (warp < 3)
        {
            int const row = s + warp * S;
            wr_own = row < 16 && m0 + row < p.M;
            if (wr_own)
            {
                float4 pv[16];
#pragma unroll
                for (int q = 0; q < 16; q++)
                    if (q < S)
                        pv[q] = *reinterpret_cast<float4 const*>(cl.map_shared_rank(sP, q) + row * NE + lane * 4);
                float4 a4 = pv[0];
#pragma unroll
                for (int q = 1; q < 16; q++)
                {
                    if (q < S)
                    {
                        a4.x = a4.x + pv[q].x;
                        a4.y = a4.y + pv[q].y;
                        a4.z = a4.z + pv[q].z;
                        a4.w = a4.w + pv[q].w;
                    }
                }
                *reinterpret_cast<float4*>(p.logits + (size_t) (m0 + row) * NE + lane * 4) = a4;
                wr_acc[0] = a4.x;
                wr_acc[1] = a4.y;
                wr_acc[2] = a4.z;
                wr_acc[3] = a4.w;
            }
        }
        // This CTA has read every peer tile it needs: arrive now, wait before exit (peers keep their tiles until then).
        asm volatile("barrier.cluster.arrive.release;\n" ::: "memory");
    }
    if (!lt_reduced && warp < 4)
    {
        // Ordered reduce of the S parts (part 0 + part 1 + ... + part S-1) for the rows this CTA owns.
        for (int row = s; row < 16; row += S)
        {
            if (m0 + row >= p.M)
                continue;    // padded row of the last tile
            int const e = t; // 128 consumer threads = 128 experts
            float acc = 0.f;
            for (int q = 0; q < S; q++)
            {
                float const v = cl.map_shared_rank(sP, q)[row * NE + e];
                acc = (q == 0) ? v : acc + v;
            }
            p.logits[(size_t) (m0 + row) * NE + e] = acc;
            sS[row * NE + e] = sigmoid_accurate(acc);
        }
    }
    if (warp < 4 && !lt_reduced)
        sync_cons(); // the warp route shares nothing between warps (lt_reduced is CTA-uniform)
    if (blockIdx.x == 0 && warp == 5)
    {                // the staging bucket's tail rows (after the grid dependency wait)
        pdl_wait();
        staged_tail(p, lane);
    }
    if (warp < 4 && !lt_loaded)
    { // a CTA with no K chunk never passed a full stage
#pragma unroll
        for (int j = 0; j < 4; j++)
            lt_bias[j] = __ldg(p.bias + lane * 4 + j);
        if (p.st_slots != nullptr)
        {
#pragma unroll
            for (int j = 0; j < 4; j++)
                lt_slot[j] = p.st_slots[lane * 4 + j];
        }
        lt_live = staged_live(p);
        lt_loaded = true;
    }
    const int64_t live = lt_live;
    // Top-k of the owned rows (rank, rank + S, rank + 2S, ...), one warp per row: warp w takes rank + w * S, + 4S, ...
    // For S >= 8 only warps 0 and 1 have a row.
    for (int row = s + warp * S; warp < 4 && row < 16; row += 4 * S)
    {
        if (m0 + row < p.M)
        {
            const size_t grow = m0 + row;
            uint32_t key[4];
            // Warp route: this row is the one the warp reduced (warp < 3, wr_own); its scores come from registers, the
            // same sigmoid_accurate of the same logits the shared-memory scores hold otherwise.
            float wr_sg[4];
#pragma unroll
            for (int j = 0; j < 4; j++)
                wr_sg[j] = lt_reduced ? sigmoid_accurate(wr_acc[j]) : 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++)
            {
                float sb = (lt_reduced ? wr_sg[j] : sS[row * NE + lane * 4 + j]) + lt_bias[j];
                key[j]
                    = cub::Traits<float>::TwiddleIn(reinterpret_cast<typename cub::Traits<float>::UnsignedBits&>(sb));
            }
            int sel[K];
#pragma unroll
            for (int k = 0; k < K; k++)
            {
                uint32_t m = max(max(key[0], key[1]), max(key[2], key[3]));
                uint32_t best = __reduce_max_sync(0xffffffffu, m);
                uint32_t ci = 0xFFFFu;
#pragma unroll
                for (int j = 3; j >= 0; j--)
                    if (key[j] == best)
                        ci = lane * 4 + j;
                uint32_t win = __reduce_min_sync(0xffffffffu, ci);
                sel[k] = static_cast<int>(win);
#pragma unroll
                for (int j = 0; j < 4; j++)
                    if (win == static_cast<uint32_t>(lane * 4 + j))
                        key[j] = 0;
            }
            float v[8];
            if (lt_reduced)
            { // the selected expert's score from the lane holding it (sel[k] is the same in every lane)
#pragma unroll
                for (int k = 0; k < 8; k++)
                {
                    if (k < K)
                    {
                        int const jj = sel[k] & 3;
                        float const mine = jj == 0 ? wr_sg[0] : jj == 1 ? wr_sg[1] : jj == 2 ? wr_sg[2] : wr_sg[3];
                        v[k] = __shfl_sync(0xffffffffu, mine, sel[k] >> 2);
                    }
                    else
                    {
                        v[k] = 0.f;
                    }
                }
            }
            else
            {
#pragma unroll
                for (int k = 0; k < 8; k++)
                    v[k] = (k < K) ? sS[row * NE + sel[k < K ? k : 0]] : 0.f;
            }
            float a0 = v[0] + v[4], a1 = v[1] + v[5], a2 = v[2] + v[6], a3 = v[3] + v[7];
            float red = (a0 + a2) + (a1 + a3);
            // The selected experts' slot ids, from the lane holding each expert (sel[k] is the same in every lane).
            int lt_id[K];
#pragma unroll
            for (int k = 0; k < K; k++)
            {
                lt_id[k] = sel[k];
                if (p.st_slots != nullptr)
                {
                    int const jj = sel[k] & 3;
                    int const mine = jj == 0 ? lt_slot[0] : jj == 1 ? lt_slot[1] : jj == 2 ? lt_slot[2] : lt_slot[3];
                    lt_id[k] = __shfl_sync(0xffffffffu, mine, sel[k] >> 2);
                }
            }
            if constexpr (LaneWeights)
            {
                // Lane k < K takes slot k's score and id by selects (v and lt_id are the same in every lane) and all K
                // lanes normalize and write at once.
                if (lane < K)
                {
                    float vk = v[0];
                    int idk = lt_id[0];
#pragma unroll
                    for (int k = 1; k < K; k++)
                    {
                        if (lane == k)
                        {
                            vk = v[k];
                            idk = lt_id[k];
                        }
                    }
                    float const fs = norm_weight(vk, red, p.scaling, p.pow2);
                    bool const on = static_cast<int64_t>(grow) < live;
                    p.st_idx[grow * p.st_istride + lane] = on ? static_cast<int64_t>(idk) : int64_t{-1};
                    p.st_w[grow * p.st_wstride + lane] = on ? fs : 0.f;
                }
            }
            else
            {
#pragma unroll
                for (int k = 0; k < K; k++)
                {
                    if (lane == k)
                    { // A live row: the selected expert's id (or the slot holding it) and its weight; else -1 / 0.
                        float const fs = norm_weight(v[k], red, p.scaling, p.pow2);
                        bool const on = static_cast<int64_t>(grow) < live;
                        p.st_idx[grow * p.st_istride + k] = on ? static_cast<int64_t>(lt_id[k]) : int64_t{-1};
                        p.st_w[grow * p.st_wstride + k] = on ? fs : 0.f;
                    }
                }
            }
        }
    }
    if (lt_reduced)
    {
        asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory"); // every peer has read this CTA's partial tile
        pdl_launch();
        return;
    }
    __syncwarp();
    cl.sync(); // peers have finished reading this CTA's partial tile
    pdl_launch();
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, cuuint64_t const*, cuuint64_t const*,
    cuuint32_t const*, cuuint32_t const*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
    CUtensorMapFloatOOBfill);

struct EncodeEntry
{
    EncodeFn fn;
    cudaError_t err;
};

// The driver's cuTensorMapEncodeTiled, looked up once per process (thread-safe static initialization).
EncodeEntry const& encode_entry()
{
    static EncodeEntry const entry = []
    {
        void* ptr = nullptr;
        cudaDriverEntryPointQueryResult q;
        cudaError_t const e
            = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q);
        if (e != cudaSuccess)
            return EncodeEntry{nullptr, e};
        if (ptr == nullptr || q != cudaDriverEntryPointSuccess)
            return EncodeEntry{nullptr, cudaErrorSymbolNotFound};
        return EncodeEntry{reinterpret_cast<EncodeFn>(ptr), cudaSuccess};
    }();
    return entry;
}

// A BF16 [outer][inner] tensor map with 64 x box_outer boxes, 128B-swizzled.
cudaError_t make_map(CUtensorMap& tm, void const* ptr, uint64_t inner, uint64_t outer, uint32_t box_outer)
{
    EncodeEntry const& entry = encode_entry();
    if (entry.err != cudaSuccess)
        return entry.err;
    EncodeFn const fn = entry.fn;
    cuuint64_t dims[2] = {inner, outer};
    cuuint64_t strides[1] = {inner * 2};
    cuuint32_t box[2] = {64, box_outer};
    cuuint32_t es[2] = {1, 1};
    CUresult r = fn(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return r == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

constexpr int CL_SMEM = CL_STAGES * CL_STAGE_BYTES + 2 * 16 * NE * 4 + 1024;

// The cluster kernel's launch attributes: its dynamic shared memory and non-portable cluster sizes.
template <int K, bool LaneWeights>
cudaError_t set_cluster_attributes()
{
    cudaError_t const e = cudaFuncSetAttribute(
        router_cluster_kernel<K, LaneWeights>, cudaFuncAttributeMaxDynamicSharedMemorySize, CL_SMEM);
    if (e != cudaSuccess)
        return e;
    return cudaFuncSetAttribute(
        router_cluster_kernel<K, LaneWeights>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}

// Each launcher sets its kernel's attributes once per process (thread-safe static initialization) and returns the
// setter's error, without launching, on every call if that failed.
template <int MT_, int K>
cudaError_t launch(cudaLaunchConfig_t& cfg, CUtensorMap const& tx, CUtensorMap const& tw, Params const& p)
{
    static cudaError_t const attr = cudaFuncSetAttribute(
        router_chain_kernel<MT_, K>, cudaFuncAttributeMaxDynamicSharedMemorySize, STAGES * (MT_ + NT) * 128 + 1024);
    if (attr != cudaSuccess)
        return attr;
    return cudaLaunchKernelEx(&cfg, router_chain_kernel<MT_, K>, tx, tw, p);
}

template <int K, bool LaneWeights>
cudaError_t launch_cluster(cudaLaunchConfig_t& cfg, CUtensorMap const& tx, CUtensorMap const& tw, Params const& p)
{
    static cudaError_t const attr = set_cluster_attributes<K, LaneWeights>();
    if (attr != cudaSuccess)
        return attr;
    return cudaLaunchKernelEx(&cfg, router_cluster_kernel<K, LaneWeights>, tx, tw, p);
}

} // namespace

cudaError_t invokeRouterChainStage(RouterChainStageParams const& a, cudaStream_t stream)
{
    int const M = a.rows;
    Params p = {};
    p.st_word = a.liveWord;
    p.st_slots = a.slotOfExpert;
    p.st_idx = a.stIdx;
    p.st_w = a.stW;
    p.st_rows = a.stRows;
    p.st_istride = a.stIdxStride;
    p.st_wstride = a.stWStride;
    p.bias = a.bias;
    p.logits = a.logits;
    p.M = M;
    p.S = a.splitK;
    p.per = (NCHUNK + a.splitK - 1) / a.splitK;
    p.topk = a.topk;
    p.scaling = a.scaling;
    {
        int e2;
        double m2 = frexp(a.scaling, &e2);
        p.pow2 = (m2 == 0.5) ? 1 : 0;
    }
    p.l2pf = a.l2Prefetch ? 1 : 0;
    CUtensorMap tw;
    cudaError_t err = make_map(tw, a.w, KTOT, NE, a.mtRows == 0 ? 128 : NT);
    if (err != cudaSuccess)
        return err;
    cudaLaunchConfig_t cfg = {};
    cfg.blockDim = dim3(THREADS);
    cfg.stream = stream;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = a.pdl ? 1 : 0;
    cfg.attrs = at;
    if (a.mtRows == 0)
    {
        CUtensorMap tx;
        err = make_map(tx, a.x, HID, M, 16);
        if (err != cudaSuccess)
            return err;
        cfg.gridDim = dim3(((M + 15) / 16) * a.splitK);
        cfg.dynamicSmemBytes = CL_SMEM;
        at[1].id = cudaLaunchAttributeClusterDimension;
        at[1].val.clusterDim.x = (unsigned) a.splitK;
        at[1].val.clusterDim.y = 1;
        at[1].val.clusterDim.z = 1;
        cfg.numAttrs = 2;
        if (a.laneWeights)
            return a.topk == 4 ? launch_cluster<4, true>(cfg, tx, tw, p) : launch_cluster<8, true>(cfg, tx, tw, p);
        return a.topk == 4 ? launch_cluster<4, false>(cfg, tx, tw, p) : launch_cluster<8, false>(cfg, tx, tw, p);
    }
    // Any M that is a multiple of the spinner's 8 rows: the last row tile is padded (TMA zero-fill, partial rows not
    // stored).
    int const mtiles = (M + a.mtRows - 1) / a.mtRows;
    p.partials = a.partials;
    p.cnt1 = a.cnt1;
    p.cnt2 = a.cnt2;
    CUtensorMap tx;
    err = make_map(tx, a.x, HID, M, (uint32_t) a.mtRows);
    if (err != cudaSuccess)
        return err;
    cfg.gridDim = dim3(mtiles * NTILES_N * a.splitK + M / ROWS_PER_SPIN);
    cfg.dynamicSmemBytes = STAGES * (a.mtRows + NT) * 128 + 1024;
    cfg.numAttrs = 1;
    if (a.mtRows == 32)
        return a.topk == 4 ? launch<32, 4>(cfg, tx, tw, p) : launch<32, 8>(cfg, tx, tw, p);
    return a.topk == 4 ? launch<64, 4>(cfg, tx, tw, p) : launch<64, 8>(cfg, tx, tw, p);
}

int routerChainMaxActiveClusters(int splitK)
{
    if (set_cluster_attributes<4, false>() != cudaSuccess)
    {
        cudaGetLastError();
        return -1;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned) splitK * 8);
    cfg.blockDim = dim3(THREADS);
    cfg.dynamicSmemBytes = CL_SMEM;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = (unsigned) splitK;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int n = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*) router_cluster_kernel<4, false>, &cfg);
    if (e != cudaSuccess)
    {
        cudaGetLastError();
        return -1;
    }
    return n;
}

} // namespace minimaxM31Sm103Dep
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
