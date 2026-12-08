# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MSA index score + top-16 block select of a one-request decode span with the index-K scan split by context over
the TP group, compiled at run time.

At TP8 every rank holds the whole FP8 index-K cache (one vector per token, shared by the 4 index heads) and scans all
of it for its own index head, so the scan is replicated 8 times. Here, past ``split_min_blocks`` blocks, rank ``r``
scores only blocks ``r, r + world, r + 2 * world, ...`` for all 4 index heads, keeps each (index head, query row)'s
top-16 of its blocks, and publishes those (key, block) candidates through a multicast exchange; the two ranks of
index head ``h`` merge the ``world`` lists of each of their rows into the row's top-16. Below ``split_min_blocks`` a
rank scores every block for its own head (no exchange). The choice is made on the device from the step's length, the
same on every rank, so one CUDA graph serves every context.

Exactness: each block score is the m16n8k16 FP16 product sum of the e4m3 operands (``cvt.rn.f16x2.e4m3x2``: exact)
that ``ops/m3_fused_score_select`` and the CuTe DSL scorer compute, the causal max over the block's positions, and the
select keys are the same forced, order-preserving keys. The global top-16 under (key desc, block asc) is contained in
the union of every slice's top-16 under the same order, and the merge ranks that union by the same order, so the table
equals ``m3_index_score`` + ``long_select_blocks`` bit for bit (held to it by
``tests/.../test_m3_index_split_select.py``). Only the place where the ranking happens moves.

The index-Q rows of the other 3 heads come from the exchange too: rank ``2h`` pushes head ``h``'s 8 rows right after
its grid wait, while every rank's pre-wait index-K page loads are in flight.

Exchange words carry 16 payload bits and a 16-bit call tag (the per-rank split-call epoch), so a reader never needs a
reset; two parity halves keep a fast rank's next call off words a slow rank is still reading.

The kernel is compiled with ``torch.utils.cpp_extension.load_inline`` on first use, outside CUDA-graph capture, and
registered as ``torch.ops.trtllm.minimax_m3_tp8_index_split_select``.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm.logger import logger

_OP_NAME = "minimax_m3_tp8_index_split_select"
#: Query rows per request.
MAX_DECODE_QUERY_LEN = 8
#: Index heads of the model (all of them are scored on every rank in split mode).
INDEX_HEADS = 4
#: Largest TP group the exchange is laid out for.
MAX_WORLD = 8
#: Default split threshold in blocks of 128 tokens (below it the scan stays replicated): the GB300 TP8 break-even
#: (the gain is at the longest contexts and vanishes below).
SPLIT_MIN_BLOCKS = 3200
#: int32 words of one exchange half: index-Q [4 heads][8 rows][64 words], candidates [world][32 rows][16][4 words].
Q_WORDS = INDEX_HEADS * 8 * 64
C_WORDS = MAX_WORLD * INDEX_HEADS * 8 * 16 * 4
WS_WORDS = 2 * (Q_WORDS + C_WORDS)

_CUDA_SRC = r"""
// MiniMax-M3 TP8 index score + top-16 select of one decode request with the index-K scan split by context over the
// TP group. Scoring follows cpp/tensorrt_llm/kernels/minimaxM3Tp8/fusedScoreSelect.cu (TMA page ring, m16n8k16
// FP16 MMAs of the exact e4m3 widening, causal max per block); the select keys and their (key desc, block asc)
// ranking are that kernel's. Selection runs on the last-arriving CTAs, one row each.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>

namespace
{

constexpr int kTopK = 16;
constexpr int kBlockK = 128;
constexpr int kHeadDim = 128;
constexpr int kStageBytes = kBlockK * kHeadDim;
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kThreads = kConsumerThreads + 32;
constexpr int kHeads = 4;     // index heads scored per rank in split mode
constexpr int kDql = 8;       // B-operand columns of one head's n8 tile: query rows
constexpr int kCols = kHeads * kDql;
constexpr int kMaxLocal = 64; // blocks per CTA
constexpr int kCandCap = 256;
constexpr int kNStage = 6;
constexpr int kEpiBytes = kMaxLocal * 4 * kCols * 4;
constexpr int kMaxWorld = 8;
constexpr int kQWords = kHeads * kDql * 64;
constexpr int kCWords = kMaxWorld * kHeads * kDql * kTopK * 4;
static_assert(kThreads % kTopK == 0, "a thread's local blocks must share one group m % 16");
constexpr float kInitScore = 1.0e30F;
constexpr float kLocalScore = 1.0e29F;

struct Params
{
    uint8_t const* q; // e4m3 [dql, 1, 128]: this rank's index head
    int64_t q_st;
    int32_t const* bt;
    int64_t bt_stride;
    int bt_width;
    int32_t const* seq_lens; // [1]
    int32_t const* n_valid;  // [dql]
    float* scr;              // [32][ld_scr]
    int64_t ld_scr;
    int32_t* out; // logical [dql, 1, 16]
    int64_t out_t;
    int32_t* ctr; // [4]: arrivals, exits, split epoch, -
    int32_t* x_mc; // exchange through the multicast mapping (nullptr: no split)
    int32_t const* x_uc; // this rank's copy
    int rank, world, my_head, q_writer, rank_per_head;
    int dql, max_tiles, init_blocks, local_blocks, split_min_blocks;
};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
__device__ __forceinline__ uint32_t twiddle(float x)
{
    uint32_t const bits = __float_as_uint(x);
    return bits ^ ((bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

__device__ __forceinline__ uint32_t cvt_e4m3x2(uint32_t pair16)
{
    uint32_t out;
    unsigned short const in = static_cast<unsigned short>(pair16 & 0xFFFFu);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(in));
    return out;
}

__device__ __forceinline__ void mma16816(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t smem_u32(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint32_t bar, int count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity)
{
    uint32_t done;
    do
    {
        asm volatile(
            "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
            : "=r"(done)
            : "r"(bar), "r"(parity)
            : "memory");
    } while (!done);
}

__device__ __forceinline__ void tma_load_page(
    uint32_t dst, CUtensorMap const* tmap, int page, uint32_t bar, uint64_t policy)
{
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%2, %3, %4}], [%5], %6;" ::"r"(dst),
        "l"(reinterpret_cast<uint64_t>(tmap)), "r"(0), "r"(0), "r"(page), "r"(bar), "l"(policy)
        : "memory");
}

__device__ __forceinline__ int ld_acquire(int const* p)
{
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ int ld_volatile(int const* p)
{
    int v;
    asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ int4 ld_volatile_v4(int const* p)
{
    int4 v;
    asm volatile("ld.volatile.global.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

// Exact radix select over n smem keys (fallback when the threshold bound leaves too many candidates): the indices
// of the top 16 by (key desc, index asc), -inf keys dropped, ascending, -1 tail. One warp.
__device__ void radix_emit(uint32_t const* kr, int n, uint32_t* hist, int32_t* dst, uint32_t neg_inf_key)
{
    int const lane = threadIdx.x & 31;
    uint32_t prefix = 0, mask = 0;
    int need = kTopK;
    bool exact_bin = false;
    for (int shift = 24; shift >= 0; shift -= 8)
    {
        for (int i = lane; i < 256; i += 32)
            hist[i] = 0;
        __syncwarp();
        for (int i = lane; i < n; i += 32)
        {
            uint32_t const k = kr[i];
            if ((k & mask) == prefix)
                atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncwarp();
        uint32_t c[8];
        uint32_t sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            c[j] = hist[255 - 8 * lane - j];
            sum += c[j];
        }
        uint32_t incl = sum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            uint32_t const v = __shfl_up_sync(0xFFFFFFFFu, incl, o);
            if (lane >= o)
                incl += v;
        }
        uint32_t above = incl - sum;
        int found_bin = -1;
        uint32_t found_above = 0, found_cnt = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            if (found_bin < 0 && above < static_cast<uint32_t>(need) && above + c[j] >= static_cast<uint32_t>(need))
            {
                found_bin = 255 - 8 * lane - j;
                found_above = above;
                found_cnt = c[j];
            }
            above += c[j];
        }
        unsigned const bal = __ballot_sync(0xFFFFFFFFu, found_bin >= 0);
        int const src = __ffs(bal) - 1;
        int const bin = __shfl_sync(0xFFFFFFFFu, found_bin, src);
        uint32_t const fa = __shfl_sync(0xFFFFFFFFu, found_above, src);
        uint32_t const fc = __shfl_sync(0xFFFFFFFFu, found_cnt, src);
        __syncwarp();
        need -= static_cast<int>(fa);
        prefix |= static_cast<uint32_t>(bin) << shift;
        mask |= 255u << shift;
        if (fc == static_cast<uint32_t>(need))
        {
            exact_bin = true;
            break;
        }
    }
    int emitted = 0, ties_used = 0;
    uint32_t const lt = (1u << lane) - 1u;
    for (int c0 = 0; c0 < n; c0 += 32)
    {
        int const i = c0 + lane;
        bool const valid = i < n;
        uint32_t const k = valid ? kr[i] : 0u;
        uint32_t const km = k & mask;
        bool const neg = valid && k == neg_inf_key;
        bool sel = valid && (km > prefix || (exact_bin && km == prefix));
        bool const tie = valid && !exact_bin && km == prefix;
        unsigned const tie_bal = __ballot_sync(0xFFFFFFFFu, tie);
        if (tie)
            sel = ties_used + __popc(tie_bal & lt) < need;
        ties_used += __popc(tie_bal);
        bool const out_ok = sel && !neg;
        unsigned const ob = __ballot_sync(0xFFFFFFFFu, out_ok);
        if (out_ok)
            dst[emitted + __popc(ob & lt)] = i;
        emitted += __popc(ob);
    }
    if (lane >= emitted && lane < kTopK)
        dst[lane] = -1;
    __syncwarp();
}

// (key << 32 | ~block): one 64-bit order for (key desc, block asc).
__device__ __forceinline__ uint64_t composite(uint32_t key, uint32_t blk)
{
    return (static_cast<uint64_t>(key) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - blk);
}

// Rank of v among the n composites of c (how many are larger), unrolled so the smem loads pipeline.
__device__ __forceinline__ int rank_of(uint64_t v, uint64_t const* c, int n)
{
    int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    int o = 0;
    for (; o + 8 <= n; o += 8)
    {
        uint64_t a[8];
#pragma unroll
        for (int u = 0; u < 8; ++u)
            a[u] = c[o + u];
        r0 += (a[0] > v) + (a[4] > v);
        r1 += (a[1] > v) + (a[5] > v);
        r2 += (a[2] > v) + (a[6] > v);
        r3 += (a[3] > v) + (a[7] > v);
    }
    for (; o < n; ++o)
        r0 += c[o] > v;
    return r0 + r1 + r2 + r3;
}

__device__ __forceinline__ uint32_t forced_key(float sc, int i, int init_blocks, int local_start)
{
    if (i < init_blocks)
        sc = kInitScore;
    if (i >= local_start)
        sc = kLocalScore;
    return twiddle(sc);
}

// Ascending ids of up to 16 selected (rank-ordered) entries of one row, -1 tail. sel_blk[rank] / has[rank] in smem;
// one warp.
__device__ __forceinline__ void emit_ascending(int32_t const* sel_blk, int const* has, int32_t* dst, int lane)
{
    bool const h = lane < kTopK && has[lane & 15];
    int const sk = h ? sel_blk[lane & 15] : 0x7FFFFFFF;
    int pos = 0;
#pragma unroll
    for (int l = 0; l < kTopK; ++l)
    {
        int const o = __shfl_sync(0xFFFFFFFFu, sk, l);
        pos += (o < sk) || (o == sk && l < lane);
    }
    if (lane < kTopK)
        dst[pos] = sk == 0x7FFFFFFF ? -1 : sk;
}
#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)

__global__ void __launch_bounds__(kThreads, 1)
    m3_index_split_select_kernel(__grid_constant__ CUtensorMap const tmap, Params p)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
    uint8_t* stages = smem;
    float* epi = reinterpret_cast<float*>(smem + kNStage * kStageBytes); // [kMaxLocal][4 slices][kCols]
    uint64_t* bars = reinterpret_cast<uint64_t*>(smem + kNStage * kStageBytes + kEpiBytes);
    __shared__ __align__(16) uint8_t s_q[kHeads][kDql][kHeadDim];
    __shared__ uint32_t s_gmax[kTopK];
    __shared__ int s_cnt;
    __shared__ uint64_t s_cc[kCandCap]; // candidate composites (key, block)
    __shared__ int s_nv[kDql];
    __shared__ int32_t s_sel_blk[kTopK];
    __shared__ int s_sel_has[kTopK];
    __shared__ uint32_t s_sel_key[kTopK];
    __shared__ int32_t s_radix[kTopK];
    __shared__ int s_role; // -1: done after scoring, else this CTA's selector index
    __shared__ int s_epoch;

    int const s = blockIdx.x, G = gridDim.x;
    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const g = lane >> 2, tq = lane & 3;
    uint32_t const full0 = smem_u32(bars), empty0 = smem_u32(bars + kNStage);

    if (tid == 0)
    {
        for (int i = 0; i < kNStage; ++i)
        {
            mbar_init(full0 + 8 * i, 1);
            mbar_init(empty0 + 8 * i, 4);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == kConsumerWarps && lane == 0)
        asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&tmap)) : "memory");
    __syncthreads();

    // The step's length (static for the step) decides the mode on every rank alike.
    int const seqlen = p.seq_lens[0];
    int const nb = seqlen > 0 ? min((seqlen + kBlockK - 1) / kBlockK, p.max_tiles) : 0;
    bool const split = p.x_mc != nullptr && p.world > 1 && nb >= p.split_min_blocks;
    int const base = split ? p.rank : 0, stride = split ? p.world : 1;
    int const nbr = nb > base ? (nb - base + stride - 1) / stride : 0; // this rank's blocks
    int const my = s < nbr ? (nbr - s + G - 1) / G : 0;                // this CTA's blocks: local s, s + G, ...
    int const nt = split ? kHeads : 1;                                  // n8 tiles (heads) scored

    // Before the grid wait: the pages holding only tokens older than this step.
    uint64_t policy = 0;
    int pid_first = 0;
    int issued = 0;
    if (warp == kConsumerWarps)
    {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        int const gb = base + stride * (s + lane * G);
        if (lane < min(my, kNStage))
        {
            pid_first = __ldg(p.bt + gb);
            int const stable = max(seqlen - p.dql, 0) / kBlockK;
            if (gb < stable)
            {
                mbar_expect_tx(full0 + 8 * lane, kStageBytes);
                tma_load_page(smem_u32(stages + lane * kStageBytes), &tmap, pid_first, full0 + 8 * lane, policy);
                issued = 1;
            }
        }
    }

    asm volatile("griddepcontrol.wait;" ::: "memory");

    if (tid == 0)
        s_epoch = ld_volatile(p.ctr + 2);
    if (tid < kDql)
        s_nv[tid] = tid < p.dql ? max(0, min(p.n_valid[tid], p.max_tiles)) : 0;
    __syncthreads();
    int const epoch = s_epoch;
    uint32_t const tag = (static_cast<uint32_t>(epoch & 0x7FFF) | 0x8000u) << 16;
    int const par = epoch & 1;
    int32_t* const qx_mc = split ? p.x_mc + par * (kQWords + kCWords) : nullptr;
    int32_t const* const qx_uc = p.x_uc + par * (kQWords + kCWords);
    int32_t* const cx_mc = split ? qx_mc + kQWords : nullptr;
    int32_t const* const cx_uc = qx_uc + kQWords;

    // Split: the index-Q writer of each head pushes its 8 rows (zeros past dql), tagged, into every rank's copy.
    if (split && p.q_writer && s == 0 && tid < kDql * 16)
    {
        int const row = tid / 16, c4 = tid % 16; // 4 words = 8 bytes of the row each
        uint32_t w[2] = {0u, 0u};
        if (row < p.dql)
        {
            uint2 const v = *reinterpret_cast<uint2 const*>(p.q + static_cast<int64_t>(row) * p.q_st + 8 * c4);
            w[0] = v.x;
            w[1] = v.y;
        }
        int4 o;
        o.x = static_cast<int>(tag | (w[0] & 0xFFFFu));
        o.y = static_cast<int>(tag | (w[0] >> 16));
        o.z = static_cast<int>(tag | (w[1] & 0xFFFFu));
        o.w = static_cast<int>(tag | (w[1] >> 16));
        *reinterpret_cast<int4*>(qx_mc + (p.my_head * kDql + row) * 64 + 4 * c4) = o;
    }

    if (nb == 0)
    {
        if (s == 0 && tid < p.dql * kTopK)
            p.out[static_cast<int64_t>(tid / kTopK) * p.out_t + tid % kTopK] = -1;
    }
    else if (my > 0)
    {
        if (warp == kConsumerWarps)
        {
            if (lane < min(my, kNStage) && !issued)
            {
                mbar_expect_tx(full0 + 8 * lane, kStageBytes);
                tma_load_page(smem_u32(stages + lane * kStageBytes), &tmap, pid_first, full0 + 8 * lane, policy);
            }
            if (lane == 0)
            {
                for (int j = kNStage; j < my; ++j)
                {
                    int const st = j % kNStage;
                    int const page = __ldg(p.bt + base + stride * (s + j * G));
                    mbar_wait(empty0 + 8 * st, ((j / kNStage) - 1) & 1);
                    mbar_expect_tx(full0 + 8 * st, kStageBytes);
                    tma_load_page(smem_u32(stages + st * kStageBytes), &tmap, page, full0 + 8 * st, policy);
                }
            }
        }
        else
        {
            // Index-Q of the scored heads into smem: this rank's row from p.q, or every head from the exchange.
            if (split)
            {
                for (int w = tid; w < kHeads * kDql * 16; w += kConsumerThreads)
                {
                    int4 v;
                    do
                    {
                        v = ld_volatile_v4(qx_uc + 4 * w);
                    } while ((static_cast<uint32_t>(v.x) & 0xFFFF0000u) != tag
                        || (static_cast<uint32_t>(v.y) & 0xFFFF0000u) != tag
                        || (static_cast<uint32_t>(v.z) & 0xFFFF0000u) != tag
                        || (static_cast<uint32_t>(v.w) & 0xFFFF0000u) != tag);
                    uint2 o;
                    o.x = (static_cast<uint32_t>(v.x) & 0xFFFFu) | (static_cast<uint32_t>(v.y) << 16);
                    o.y = (static_cast<uint32_t>(v.z) & 0xFFFFu) | (static_cast<uint32_t>(v.w) << 16);
                    reinterpret_cast<uint2*>(&s_q[0][0][0])[w] = o;
                }
            }
            else
            {
                for (int w = tid; w < kDql * 32; w += kConsumerThreads)
                {
                    int const row = w / 32, c = w % 32;
                    reinterpret_cast<uint32_t*>(&s_q[0][0][0])[w] = row < p.dql
                        ? *reinterpret_cast<uint32_t const*>(p.q + static_cast<int64_t>(row) * p.q_st + 4 * c)
                        : 0u;
                }
            }
            asm volatile("bar.sync 1, %0;" ::"r"(kConsumerThreads) : "memory");
            // B fragments: tile h is index head h, column g is query row g.
            uint32_t qlo[kHeads][4][2], qhi[kHeads][4][2];
#pragma unroll
            for (int h = 0; h < kHeads; ++h)
            {
                uint8_t const* qrow = &s_q[h][g][0];
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    uint32_t const w0 = h < nt ? *reinterpret_cast<uint32_t const*>(qrow + 32 * k + 4 * tq) : 0u;
                    uint32_t const w1 = h < nt ? *reinterpret_cast<uint32_t const*>(qrow + 32 * k + 16 + 4 * tq) : 0u;
                    qlo[h][k][0] = cvt_e4m3x2(w0);
                    qhi[h][k][0] = cvt_e4m3x2(w0 >> 16);
                    qlo[h][k][1] = cvt_e4m3x2(w1);
                    qhi[h][k][1] = cvt_e4m3x2(w1 >> 16);
                }
            }
            int const slice = warp & 3;
            int const q_start = seqlen - p.dql;
#pragma unroll 1
            for (int lb = warp >> 2; lb < my; lb += kConsumerWarps / 4)
            {
                int const st = lb % kNStage;
                mbar_wait(full0 + 8 * st, (lb / kNStage) & 1);
                uint8_t const* stg = stages + st * kStageBytes;
                float acc[kHeads][2][4];
#pragma unroll
                for (int h = 0; h < kHeads; ++h)
#pragma unroll
                    for (int m = 0; m < 2; ++m)
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            acc[h][m][e] = 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
#pragma unroll
                    for (int m = 0; m < 2; ++m)
                    {
                        int const ra = 32 * slice + 16 * m + g;
                        int const sw = ra & 7;
                        uint8_t const* pa = stg + ra * 128;
                        uint8_t const* pb = pa + 8 * 128;
                        uint32_t const d0 = *reinterpret_cast<uint32_t const*>(pa + (((2 * k) ^ sw) << 4) + 4 * tq);
                        uint32_t const d1 = *reinterpret_cast<uint32_t const*>(pb + (((2 * k) ^ sw) << 4) + 4 * tq);
                        uint32_t const d2
                            = *reinterpret_cast<uint32_t const*>(pa + (((2 * k + 1) ^ sw) << 4) + 4 * tq);
                        uint32_t const d3
                            = *reinterpret_cast<uint32_t const*>(pb + (((2 * k + 1) ^ sw) << 4) + 4 * tq);
                        uint32_t const l0 = cvt_e4m3x2(d0), l1 = cvt_e4m3x2(d1), l2 = cvt_e4m3x2(d2),
                                       l3 = cvt_e4m3x2(d3);
                        uint32_t const h0 = cvt_e4m3x2(d0 >> 16), h1 = cvt_e4m3x2(d1 >> 16),
                                       h2 = cvt_e4m3x2(d2 >> 16), h3 = cvt_e4m3x2(d3 >> 16);
#pragma unroll
                        for (int h = 0; h < kHeads; ++h)
                        {
                            if (h < nt)
                            {
                                mma16816(acc[h][m], l0, l1, l2, l3, qlo[h][k][0], qlo[h][k][1]);
                                mma16816(acc[h][m], h0, h1, h2, h3, qhi[h][k][0], qhi[h][k][1]);
                            }
                        }
                    }
                }
                __syncwarp();
                if (lane == 0)
                    mbar_arrive(empty0 + 8 * st);
                int const blk = base + stride * (s + lb * G);
                int const pos0 = blk * kBlockK + 32 * slice;
#pragma unroll
                for (int h = 0; h < kHeads; ++h)
                {
                    if (h < nt)
                    {
#pragma unroll
                        for (int j = 0; j < 2; ++j)
                        {
                            int const col = 2 * tq + j;
                            int const qabs = q_start + col;
                            float v = -INFINITY;
#pragma unroll
                            for (int m = 0; m < 2; ++m)
                            {
                                float const a = qabs >= pos0 + 16 * m + g ? acc[h][m][j] : -INFINITY;
                                float const c = qabs >= pos0 + 16 * m + g + 8 ? acc[h][m][2 + j] : -INFINITY;
                                v = fmaxf(v, fmaxf(a, c));
                            }
#pragma unroll
                            for (int o = 4; o < 32; o <<= 1)
                                v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
                            if (g == 0)
                                epi[(lb * 4 + slice) * kCols + h * kDql + col] = v;
                        }
                    }
                }
            }
        }
        __syncthreads();
        // Per block: max over the 4 slices, to scratch row (head * 8 + query row), local block index.
        for (int i = tid; i < my * kCols; i += kThreads)
        {
            int const lb = i / kCols, c = i % kCols;
            if (c / kDql < nt && c % kDql < p.dql)
            {
                float x = epi[(lb * 4) * kCols + c];
#pragma unroll
                for (int sl = 1; sl < 4; ++sl)
                    x = fmaxf(x, epi[(lb * 4 + sl) * kCols + c]);
                p.scr[static_cast<int64_t>(c) * p.ld_scr + s + lb * G] = x;
            }
        }
        __syncthreads();
        int const parts = min(G, nbr);
        int const rows = nt * p.dql;
        int const nsel = min(rows, parts);
        if (tid == 0)
        {
            int old;
            asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(p.ctr) : "memory");
            int const role = old - (parts - nsel);
            s_role = role >= 0 ? role : -1;
            if (role >= 0)
            {
                // A selector: wait for every scoring CTA's stores (the last arrivals are already here).
                while (ld_acquire(p.ctr) < parts)
                {
                }
            }
        }
        __syncthreads();
        int const role = s_role;
        if (role >= 0)
        {
            asm volatile("griddepcontrol.launch_dependents;");
            uint32_t* keys = reinterpret_cast<uint32_t*>(stages); // the ring is idle: [nbr] keys of the row
            uint32_t const neg_key = twiddle(-INFINITY);
#pragma unroll 1
            for (int rr = role; rr < rows; rr += nsel)
            {
                int const h = rr / p.dql, qp = rr % p.dql;
                int const c = h * kDql + qp;
                int const nvg = s_nv[qp];
                int const lst = max(nvg - p.local_blocks, 0);
                int const nloc = nvg > base ? (nvg - base + stride - 1) / stride : 0;
                if (tid < kTopK)
                {
                    s_gmax[tid] = 0u;
                    s_sel_has[tid] = 0;
                }
                if (tid == 0)
                    s_cnt = 0;
                __syncthreads();
                // Keys of the row (forced by the global block index). Thread tid holds local blocks m = tid (mod
                // kThreads), all of one group m % 16; the smallest of the 16 group maxima is a lower bound on the
                // 16th largest key (each group maximum is a key), as in the long-row selector.
                uint32_t mx = 0u;
                float const* srow = p.scr + static_cast<int64_t>(c) * p.ld_scr;
#pragma unroll 1
                for (int m0 = tid; m0 < nloc; m0 += 8 * kThreads)
                {
                    float x[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u)
                        x[u] = m0 + u * kThreads < nloc ? __ldcg(srow + m0 + u * kThreads) : 0.f;
#pragma unroll
                    for (int u = 0; u < 8; ++u)
                    {
                        int const m = m0 + u * kThreads;
                        if (m < nloc)
                        {
                            uint32_t const k = forced_key(x[u], base + stride * m, p.init_blocks, lst);
                            keys[m] = k;
                            mx = max(mx, k);
                        }
                    }
                }
                if (mx != 0u)
                    atomicMax(&s_gmax[tid % kTopK], mx);
                __syncthreads();
                uint32_t t0 = 0xFFFFFFFFu;
#pragma unroll
                for (int i = 0; i < kTopK; ++i)
                    t0 = min(t0, s_gmax[i]);
                for (int m = tid; m < nloc; m += kThreads)
                {
                    uint32_t const k = keys[m];
                    if (k >= t0 && k != 0u)
                    {
                        int const at = atomicAdd(&s_cnt, 1);
                        if (at < kCandCap)
                            s_cc[at] = composite(k, static_cast<uint32_t>(m));
                    }
                }
                __syncthreads();
                int const cn = s_cnt;
                if (cn <= kCandCap)
                {
                    // Exact rank of each candidate by (key desc, block asc), one candidate per thread.
                    if (tid < cn)
                    {
                        uint64_t const v = s_cc[tid];
                        int const rank = rank_of(v, s_cc, cn);
                        if (rank < kTopK)
                        {
                            uint32_t const kj = static_cast<uint32_t>(v >> 32);
                            s_sel_blk[rank] = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(v));
                            s_sel_key[rank] = kj;
                            s_sel_has[rank] = kj != neg_key;
                        }
                    }
                }
                else if (warp == 0)
                {
                    // Massive exact ties: the radix select's set (ascending local ids, -inf dropped).
                    uint32_t* hist = keys + ((nloc + 3) & ~3);
                    radix_emit(keys, nloc, hist, s_radix, neg_key);
                    int const m = lane < kTopK ? s_radix[lane] : -1;
                    if (lane < kTopK)
                    {
                        s_sel_has[lane] = m >= 0;
                        s_sel_blk[lane] = m >= 0 ? m : 0;
                        s_sel_key[lane] = m >= 0 ? keys[m] : 0u;
                    }
                }
                __syncthreads();
                if (warp == 0)
                {
                    if (!split)
                    {
                        emit_ascending(s_sel_blk, s_sel_has, p.out + static_cast<int64_t>(qp) * p.out_t, lane);
                    }
                    else if (lane < kTopK)
                    {
                        // Publish (key, global block) of slot lane; absent: key 0, block 0xFFFF.
                        bool const hs = s_sel_has[lane];
                        uint32_t const key = hs ? s_sel_key[lane] : 0u;
                        uint32_t const gb = hs ? static_cast<uint32_t>(base + stride * s_sel_blk[lane]) : 0xFFFFu;
                        int4 o;
                        o.x = static_cast<int>(tag | (key >> 16));
                        o.y = static_cast<int>(tag | (key & 0xFFFFu));
                        o.z = static_cast<int>(tag | (gb & 0xFFFFu));
                        o.w = static_cast<int>(tag);
                        *reinterpret_cast<int4*>(cx_mc + ((p.rank * kHeads * kDql + c) * kTopK + lane) * 4) = o;
                    }
                }
                if (split && h == p.my_head)
                {
                    // Merge this row's lists from every rank: world * 16 candidates, exact (key desc, block asc).
                    int const ncand = p.world * kTopK;
                    if (tid < kTopK)
                        s_sel_has[tid] = 0;
                    for (int j = tid; j < ncand; j += kThreads)
                    {
                        int const src = j / kTopK, slot = j % kTopK;
                        int4 v;
                        do
                        {
                            v = ld_volatile_v4(cx_uc + ((src * kHeads * kDql + c) * kTopK + slot) * 4);
                        } while ((static_cast<uint32_t>(v.x) & 0xFFFF0000u) != tag
                            || (static_cast<uint32_t>(v.y) & 0xFFFF0000u) != tag
                            || (static_cast<uint32_t>(v.z) & 0xFFFF0000u) != tag);
                        uint32_t const gb = static_cast<uint32_t>(v.z) & 0xFFFFu;
                        uint32_t const key
                            = ((static_cast<uint32_t>(v.x) & 0xFFFFu) << 16) | (static_cast<uint32_t>(v.y) & 0xFFFFu);
                        // An absent slot (block 0xFFFF, key 0) ranks below every real one; distinct per slot.
                        s_cc[j] = gb == 0xFFFFu ? static_cast<uint64_t>(j) : composite(key, gb);
                    }
                    __syncthreads();
                    if (tid < ncand)
                    {
                        uint64_t const v = s_cc[tid];
                        int const rank = rank_of(v, s_cc, ncand);
                        if (rank < kTopK)
                        {
                            uint32_t const kj = static_cast<uint32_t>(v >> 32);
                            s_sel_blk[rank] = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(v));
                            s_sel_has[rank] = kj != 0u && kj != neg_key;
                        }
                    }
                    __syncthreads();
                    if (warp == 0)
                        emit_ascending(s_sel_blk, s_sel_has, p.out + static_cast<int64_t>(qp) * p.out_t, lane);
                }
                __syncthreads();
            }
        }
    }
    // Exit: the last CTA out returns the counters to rest and, after a split call, advances the epoch.
    __syncthreads();
    if (tid == 0)
    {
        int old;
        asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(p.ctr + 1) : "memory");
        if (old == G - 1)
        {
            p.ctr[0] = 0;
            p.ctr[1] = 0;
            if (split)
                p.ctr[2] = epoch + 1;
        }
    }
#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
}

PFN_cuTensorMapEncodeTiled_v12000 encode_fn()
{
    static PFN_cuTensorMapEncodeTiled_v12000 fn = []() {
        void* ptr = nullptr;
        cudaDriverEntryPointQueryResult q;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q)
            != cudaSuccess)
            return static_cast<PFN_cuTensorMapEncodeTiled_v12000>(nullptr);
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
    }();
    return fn;
}

bool make_page_map(CUtensorMap& map, void const* base, int64_t pages, int64_t stride_row, int64_t stride_page)
{
    using Key = std::tuple<uintptr_t, int64_t, int64_t, int64_t>;
    static std::mutex mu;
    static std::map<Key, CUtensorMap> cache;
    Key const key{reinterpret_cast<uintptr_t>(base), pages, stride_row, stride_page};
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end())
    {
        map = it->second;
        return true;
    }
    auto fn = encode_fn();
    if (fn == nullptr)
        return false;
    cuuint64_t dims[3]
        = {static_cast<cuuint64_t>(kHeadDim), static_cast<cuuint64_t>(kBlockK), static_cast<cuuint64_t>(pages)};
    cuuint64_t strides[2] = {static_cast<cuuint64_t>(stride_row), static_cast<cuuint64_t>(stride_page)};
    cuuint32_t box[3] = {kHeadDim, kBlockK, 1};
    cuuint32_t estr[3] = {1, 1, 1};
    CUresult const res = fn(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(base), dims, strides, box, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (res != CUDA_SUCCESS)
        return false;
    if (cache.size() > 256)
        cache.clear();
    cache.emplace(key, map);
    return true;
}

constexpr size_t kSmemBytes = 1024 + kNStage * kStageBytes + kEpiBytes + 2 * kNStage * 8;

} // namespace

void minimax_m3_tp8_index_split_select(torch::Tensor const& idxQ, torch::Tensor const& idxKPages,
    torch::Tensor const& blockTable, torch::Tensor const& seqLens, torch::Tensor const& nValid, torch::Tensor out,
    torch::Tensor scratch, torch::Tensor counters, int64_t xMc, int64_t xUc, int64_t rank, int64_t world,
    int64_t myHead, int64_t rankPerHead, int64_t decodeQueryLen, int64_t initBlocks, int64_t localBlocks,
    int64_t maxTiles, int64_t splitMinBlocks, int64_t grid, bool usePdl)
{
    TORCH_CHECK(idxQ.is_cuda(), "idx_q must be a CUDA tensor");
    c10::cuda::CUDAGuard const deviceGuard{idxQ.device()};
    auto const* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major >= 10, "requires an SM100-family GPU");
    TORCH_CHECK(idxQ.dim() == 3 && idxQ.size(1) == 1 && idxQ.size(2) == kHeadDim && idxQ.stride(2) == 1
            && idxQ.element_size() == 1 && idxQ.stride(0) % 8 == 0
            && (reinterpret_cast<uintptr_t>(idxQ.data_ptr()) & 7) == 0,
        "idx_q must be one-byte [dql, 1, 128], unit last-dim stride, 8-byte aligned rows");
    TORCH_CHECK(idxKPages.is_cuda() && idxKPages.element_size() == 1 && idxKPages.dim() == 3
            && idxKPages.size(1) == kBlockK && idxKPages.size(2) == kHeadDim && idxKPages.stride(2) == 1
            && idxKPages.stride(1) % 16 == 0 && idxKPages.stride(0) % 16 == 0
            && (reinterpret_cast<uintptr_t>(idxKPages.data_ptr()) & 15) == 0,
        "idx_k_pages must be one-byte [num_pages, 128, 128], 16-byte aligned strides");
    TORCH_CHECK(blockTable.scalar_type() == torch::kInt32 && blockTable.dim() == 2 && blockTable.size(0) >= 1
            && blockTable.stride(1) == 1 && blockTable.size(1) >= maxTiles,
        "block_table must be int32 [>= 1, >= max_tiles] with unit last-dim stride");
    TORCH_CHECK(seqLens.scalar_type() == torch::kInt32 && seqLens.numel() == 1, "seq_lens must be int32 [1]");
    TORCH_CHECK(nValid.scalar_type() == torch::kInt32 && nValid.is_contiguous() && nValid.numel() >= decodeQueryLen,
        "n_valid must be contiguous int32 [>= dql]");
    TORCH_CHECK(decodeQueryLen >= 1 && decodeQueryLen <= kDql && idxQ.size(0) == decodeQueryLen,
        "decode_query_len must be in [1, 8] and match idx_q");
    TORCH_CHECK(out.scalar_type() == torch::kInt32 && out.dim() == 3 && out.size(0) == decodeQueryLen
            && out.size(1) == 1 && out.size(2) == kTopK && out.stride(2) == 1,
        "out must be int32 [dql, 1, 16] with unit last-dim stride");
    TORCH_CHECK(scratch.is_cuda() && scratch.scalar_type() == torch::kFloat32 && scratch.dim() == 2
            && scratch.size(0) >= kCols && scratch.size(1) >= maxTiles && scratch.stride(1) == 1,
        "scratch must be float32 [>= 32, >= max_tiles] with unit last-dim stride");
    TORCH_CHECK(counters.is_cuda() && counters.scalar_type() == torch::kInt32 && counters.is_contiguous()
            && counters.numel() >= 4,
        "counters must be contiguous int32 [>= 4], zero before the first call");
    TORCH_CHECK(world >= 1 && world <= kMaxWorld && rank >= 0 && rank < world && myHead >= 0 && myHead < kHeads,
        "bad rank / world / head");
    // Replicated below split_min_blocks (only there when no exchange is given), split by world above it.
    TORCH_CHECK(grid >= 1 && grid * kMaxLocal >= (xMc != 0 ? std::min(maxTiles, splitMinBlocks - 1) : maxTiles)
            && grid * kMaxLocal * world >= maxTiles,
        "grid too small for max_tiles");
    TORCH_CHECK(splitMinBlocks >= 1, "split_min_blocks must be positive");
    // In split mode each rank's blocks must fit its scratch row and its keys the idle ring (plus radix histograms).
    TORCH_CHECK(((maxTiles + 3) & ~int64_t{3}) * 4 + 1024 <= kNStage * kStageBytes, "max_tiles too large for the ring");
    Params p{};
    p.q = reinterpret_cast<uint8_t const*>(idxQ.data_ptr());
    p.q_st = idxQ.stride(0);
    p.bt = blockTable.data_ptr<int32_t>();
    p.bt_stride = blockTable.stride(0);
    p.bt_width = static_cast<int>(blockTable.size(1));
    p.seq_lens = seqLens.data_ptr<int32_t>();
    p.n_valid = nValid.data_ptr<int32_t>();
    p.scr = scratch.data_ptr<float>();
    p.ld_scr = scratch.stride(0);
    p.out = out.data_ptr<int32_t>();
    p.out_t = out.stride(0);
    p.ctr = counters.data_ptr<int32_t>();
    p.x_mc = reinterpret_cast<int32_t*>(xMc);
    p.x_uc = reinterpret_cast<int32_t const*>(xUc != 0 ? xUc : reinterpret_cast<int64_t>(counters.data_ptr()));
    p.rank = static_cast<int>(rank);
    p.world = static_cast<int>(world);
    p.my_head = static_cast<int>(myHead);
    p.rank_per_head = static_cast<int>(rankPerHead);
    p.q_writer = static_cast<int>(rank % rankPerHead == 0);
    p.dql = static_cast<int>(decodeQueryLen);
    p.max_tiles = static_cast<int>(maxTiles);
    p.init_blocks = static_cast<int>(initBlocks);
    p.local_blocks = static_cast<int>(localBlocks);
    p.split_min_blocks = static_cast<int>(splitMinBlocks);
    CUtensorMap map;
    TORCH_CHECK(make_page_map(map, idxKPages.data_ptr(), idxKPages.size(0), idxKPages.stride(1), idxKPages.stride(0)),
        "cannot encode the index-K TMA descriptor");
    static cudaError_t const configured = cudaFuncSetAttribute(
        m3_index_split_select_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
    TORCH_CHECK(configured == cudaSuccess, "cannot configure the kernel: ", cudaGetErrorString(configured));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(grid));
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = kSmemBytes;
    cfg.stream = at::cuda::getCurrentCUDAStream(idxQ.get_device());
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = usePdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t const err = cudaLaunchKernelEx(&cfg, m3_index_split_select_kernel, map, p);
    TORCH_CHECK(err == cudaSuccess, "minimax_m3_tp8_index_split_select launch failed: ", cudaGetErrorString(err));
}

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "minimax_m3_tp8_index_split_select(Tensor idx_q, Tensor idx_k_pages, Tensor block_table, Tensor seq_lens, "
        "Tensor n_valid, Tensor(a!) out, Tensor(b!) scratch, Tensor(c!) counters, int x_mc, int x_uc, int rank, "
        "int world, int my_head, int rank_per_head, int decode_query_len, int init_blocks, int local_blocks, "
        "int max_tiles, int split_min_blocks, int grid, bool use_pdl) -> ()");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("minimax_m3_tp8_index_split_select", &minimax_m3_tp8_index_split_select);
}
"""

_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {}


def load(strict: bool = False) -> bool:
    """Compile (once per process; a matching build is reused) and register the op; whether it is available
    (``strict``: raise the build error instead). Must run outside CUDA-graph capture."""
    with _LOCK:
        if "ok" in _STATE:
            return bool(_STATE["ok"])
        if hasattr(torch.ops.trtllm, _OP_NAME):
            _STATE["ok"] = True
            return True
        started = time.time()
        try:
            from torch.utils.cpp_extension import load_inline

            load_inline(
                name="m31_tp8_index_split_select",
                cpp_sources="",
                cuda_sources=_CUDA_SRC,
                extra_cuda_cflags=[
                    "-O3",
                    "-std=c++20",
                    "-gencode=arch=compute_103a,code=sm_103a",
                    "-gencode=arch=compute_100a,code=sm_100a",
                ],
                is_python_module=False,
                verbose=False,
            )
            ok = hasattr(torch.ops.trtllm, _OP_NAME)
        except Exception as exc:  # compile or load failure: the caller keeps the scorer + selector
            if strict:
                raise
            logger.warning(f"[M3 dispatch] IDXSPLIT index-K context split: JIT build failed: {exc}")
            ok = False
        _STATE["ok"] = ok
        if ok:
            logger.info(
                f"[M3 dispatch] IDXSPLIT index-K context split: JIT kernel ready in {time.time() - started:.1f}s"
            )
        return ok


@dataclass(eq=False)
class IndexSplitWorkspace:
    """The exchange (two halves behind one multicast mapping), the zeroed counters and the scratch of one TP rank."""

    uc: Optional[torch.Tensor]
    mc: Optional[torch.Tensor]
    handle: Any
    comm: Any
    counters: torch.Tensor
    scratch: torch.Tensor
    rank: int
    world: int
    my_head: int
    rank_per_head: int
    grid: int


_WORKSPACES: Dict[Any, Optional[IndexSplitWorkspace]] = {}


def _make_workspace(mapping, device: torch.device, max_tiles: int) -> Optional[IndexSplitWorkspace]:
    """Collective over the TP group (every rank, outside capture): the multicast exchange plus per-rank buffers."""
    from tensorrt_llm._torch.distributed.ops import (
        _make_mnnvl_mcast_buffer,
        _mnnvl_workspace_all_succeeded,
    )
    from tensorrt_llm._utils import mpi_comm

    world, rank = int(mapping.tp_size), int(mapping.tp_rank)
    session = mpi_comm()
    session_group = session.Get_group()
    group = session_group.Incl(mapping.tp_group)
    session_group.Free()
    comm = session.Create_group(group)
    group.Free()
    # Every rank must have the kernel; otherwise every rank keeps the scorer + selector.
    ok = not torch.cuda.is_current_stream_capturing() and load()
    if not _mnnvl_workspace_all_succeeded(comm, ok):
        comm.Free()
        logger.warning(
            "[M3 dispatch] IDXSPLIT index-K context split: unavailable on some rank; scorer + selector"
        )
        return None
    handle = _make_mnnvl_mcast_buffer(comm, WS_WORDS * 4, mapping, mapping.is_multi_node())
    uc = handle.get_uc_buffer(rank, (WS_WORDS,), torch.int32, 0)
    mc = handle.get_mc_buffer((WS_WORDS,), torch.int32, 0)
    uc.zero_()
    torch.cuda.synchronize()
    if not _mnnvl_workspace_all_succeeded(comm, True):
        raise RuntimeError("the index split workspace failed on another rank")
    rank_per_head = max(world // INDEX_HEADS, 1)
    return IndexSplitWorkspace(
        uc=uc,
        mc=mc,
        handle=handle,
        comm=comm,
        counters=torch.zeros(4, dtype=torch.int32, device=device),
        scratch=torch.empty(
            (INDEX_HEADS * 8, (max_tiles + 3) // 4 * 4), dtype=torch.float32, device=device
        ),
        rank=rank,
        world=world,
        my_head=rank // rank_per_head,
        rank_per_head=rank_per_head,
        grid=int(torch.cuda.get_device_properties(device).multi_processor_count),
    )


def _workspace_key(mapping, device: torch.device, max_tiles: int):
    return (int(mapping.tp_size), int(mapping.tp_rank), str(device), int(max_tiles))


def workspace_attempted(mapping, device: torch.device, max_tiles: int) -> bool:
    """Whether this rank already tried to create the workspace (a None from get_workspace is then final)."""
    return _workspace_key(mapping, device, max_tiles) in _WORKSPACES


def get_workspace(mapping, device: torch.device, max_tiles: int) -> Optional[IndexSplitWorkspace]:
    """The process-wide workspace of this TP group (created collectively on first eager use); None while capturing
    before creation."""
    key = _workspace_key(mapping, device, max_tiles)
    if key not in _WORKSPACES:
        if torch.cuda.is_current_stream_capturing():
            return None
        _WORKSPACES[key] = _make_workspace(mapping, device, max_tiles)
    return _WORKSPACES[key]


def table_tiles(max_tiles: int, block_table) -> int:
    """The blocks the kernel is sized for: ``max_tiles`` (the metadata's worst-case tile bound, which the proxy plan
    pads above the block table's width, e.g. 8320 for 8196-block rows) capped at the block-table row's width. A
    sequence never spans more blocks than its row holds, so the cap removes only tiles past every sequence's end and
    the table is unchanged."""
    return min(int(max_tiles), int(block_table.shape[-1]))


def supported(
    idx_q,
    idx_k_pages,
    block_table,
    rows: int,
    decode_query_len: int,
    num_index_heads: int,
    num_kv_heads: int,
    max_tiles: int,
    world: int,
    attention_dp: bool = False,
) -> Optional[str]:
    """None when the kernel takes this span, else the reason it does not. ``max_tiles`` is ``table_tiles(...)``. Under
    attention DP the ranks run different batches, so they cannot meet in the exchange: never taken there."""
    if attention_dp:
        return "attention DP (the ranks run different batches)"
    if int(block_table.shape[-1]) < max_tiles:
        return f"a block-table row of {int(block_table.shape[-1])} blocks (fewer than {max_tiles})"
    if rows != 1:
        return f"{rows} requests (it takes 1)"
    if idx_q.dtype != torch.float8_e4m3fn or idx_k_pages.dtype != torch.float8_e4m3fn:
        return "the index Q / index-K cache is not FP8"
    if idx_q.dim() != 3 or idx_q.stride(-1) != 1 or idx_q.stride(0) % 8 or idx_q.data_ptr() % 8:
        return "the index Q rows are not 8-byte aligned"
    if (num_index_heads, num_kv_heads) != (1, 1):
        return f"{num_index_heads} index heads / {num_kv_heads} KV heads per rank (it takes 1 / 1)"
    if world != MAX_WORLD:
        return f"TP {world} (it is laid out for TP {MAX_WORLD})"
    if not 1 <= decode_query_len <= MAX_DECODE_QUERY_LEN:
        return f"{decode_query_len} query rows"
    if ((max_tiles + 3) // 4 * 4) * 4 + 1024 > 6 * 16384:
        return f"{max_tiles} blocks do not fit the select's staging"
    return None


def index_split_select(
    idx_q,
    idx_k_pages,
    block_table,
    seq_lens,
    n_valid,
    ws: IndexSplitWorkspace,
    *,
    decode_query_len: int,
    init_blocks: int,
    local_blocks: int,
    max_tiles: int,
    split_min_blocks: int = SPLIT_MIN_BLOCKS,
    use_pdl: Optional[bool] = None,
):
    """The [total_q, 1, 16] table of this rank's KV head."""
    out = torch.empty((1, int(idx_q.shape[0]), 16), dtype=torch.int32, device=idx_q.device).permute(
        1, 0, 2
    )
    torch.ops.trtllm.minimax_m3_tp8_index_split_select(
        idx_q,
        idx_k_pages,
        block_table,
        seq_lens,
        n_valid,
        out,
        ws.scratch,
        ws.counters,
        0 if ws.mc is None else int(ws.mc.data_ptr()),
        0 if ws.uc is None else int(ws.uc.data_ptr()),
        ws.rank,
        ws.world,
        ws.my_head,
        ws.rank_per_head,
        int(decode_query_len),
        int(init_blocks),
        int(local_blocks),
        int(max_tiles),
        int(split_min_blocks),
        ws.grid,
        get_env_enable_pdl() if use_pdl is None else bool(use_pdl),
    )
    return out
