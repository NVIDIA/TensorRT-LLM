# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LC8_JIT: the M3.1 TP8 LC8 sparse decode (the SYNC3 softmax) compiled at run time from its source.

``_LC8_BODY`` is the kernel with its configure and launch helpers, and ``_PARAMS`` its operand struct. Built once per
process with torch's cpp_extension, outside CUDA-graph capture (``prebuild``), without fast math.

The variants the decode runs are compile-time edits of the same text (``_VARIANT_EDITS``; every anchor must match
exactly once), each bitwise the base kernel:

* The mbarrier merge: the cluster's partial exchange completes on per-owner mbarriers. Each CTA
  pushes its 16 x 64 normalized partials and its LSEs with ``st.async ... mbarrier::complete_tx`` into the owner's
  mbarrier, and each owner waits only for its own 16 x (64 + 1) words instead of the full cluster barrier. Same
  values, same slots, same merge order: bitwise. The mbarrier lives in the kernel's reserved ``recv_l`` words, so
  shared memory (and residency: 3 CTAs / 21 clusters per SM set) is the library's.
* The shuffle merge (on the mbarrier merge): the owner's merge computes each of the 16 chunk
  weights once per warp, on lane ``c % 16``, and hands the 8 weights of the warp's half to its threads by shuffle.
  Every thread used to compute all 16 exponentials, the sum and its 8 divisions itself, through a local-memory array
  (the dynamic chunk index), serially. Same maximum, exponentials, in-order sum, divisions and in-order products:
  bitwise.
* The lean dequant (on the shuffle merge): the shuffle-merge kernel with its K / V loads
  and dequantization reworked, same values. Every K / V word and scale is loaded into registers before any of them is
  used (the V dequantization used to come first and issue its own loads, and ptxas issued about half of the K loads
  only after it had waited for V, so they landed a round trip late, inside qk); each pair of K scale bytes is
  converted once and broadcast per k-step from its fp16 half (the same scale the duplicated byte gave); and the byte
  extractions drop the "& 0xFF" the e2m1 conversion's own u8 truncation already does. Same conversions, products and
  MMAs: bitwise.
"""

from __future__ import annotations

import functools
import hashlib
import os
import time
from typing import Dict

import torch

from tensorrt_llm.logger import logger

ITEM = "LC8_JIT"
MBAR_ITEM = "LC8_MBAR_MERGE"
SHFL_ITEM = "LC8_SHFL_MERGE"
LEAN_ITEM = "LC8_LEAN_DEQUANT"
# Read once at import, so every rank and every step of a process sees the same setting.
LC8_JIT = True
LC8_MBAR_MERGE = True
# The shuffle-merge kernel is compiled only under its switch (the translation unit is otherwise unchanged).
BUILD_SHFL_MERGE = True
LC8_SHFL_MERGE = True
# The lean-dequant kernel (on the shuffle-merge text) is compiled only under its switch.
BUILD_LEAN_DEQUANT = True
LC8_LEAN_DEQUANT = True
# The variant each call takes (a bench may change it between graphs).
MODE: Dict[str, bool] = {"mbar": True, "shfl": True, "lean": True}
_logged: set = set()


def _log_once(key: str, message: str, warn: bool = False) -> None:
    if key not in _logged:
        _logged.add(key)
        (logger.warning if warn else logger.info)(message)


_LC8_BODY = r"""
constexpr int kDim = 128;
constexpr int kPage = 128;
constexpr int kTopk = 16;
constexpr int kThreads = 128;
constexpr int kPitch = kDim + 8; // halves per smem row: 272 B, conflict-free ldmatrix
[[maybe_unused]] constexpr float kNegInf = -__builtin_huge_valf();
constexpr int kHeads8 = 8;
constexpr int kHalfDim = kDim / 2;
constexpr int kBtCap = 8192; // block-table entries staged in shared memory (8192 x 128 = 1M tokens)

using Params = MinimaxM31Tp8SparseDecodeLc8Params;

struct Smem8
{
    __half qs[kHeads8 * kPitch];
    __half vs[kPage * kPitch];
    __half ps[kHeads8 * kPitch]; // P^T: [head][token]
    float recv[kTopk][kHalfDim]; // (head rank / 2, dims (rank % 2) * 64 + [0, 64)) partials of the 16 CTAs
    float recv_lse[kTopk];       // Reserved shared-memory layout for the kernel.
    float recv_l[kTopk];         // Reserved shared-memory layout for the kernel.
    float part[kHalfDim];
    float red[4][kHeads8];
};

template <bool PREWAIT>
constexpr size_t smemBytes()
{
    return PREWAIT ? sizeof(Smem8) + kBtCap * sizeof(int) : sizeof(Smem8);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
__device__ __forceinline__ uint32_t smem_u32(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t byte)
{
    uint32_t out;
    asm("{\n .reg .b8 s;\n cvt.u8.u32 s, %1;\n cvt.rn.f16x2.e2m1x2 %0, s;\n}" : "=r"(out) : "r"(byte));
    return out;
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t pair)
{
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return out;
}

__device__ __forceinline__ float ex2(float x)
{
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float lg2(float x)
{
    float y;
    asm("lg2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma(float (&c)[4], uint32_t const (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cluster_sync()
{
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t map_cluster(void const* local, uint32_t rank)
{
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
}

__device__ __forceinline__ void st_cluster_f32(uint32_t addr, float a)
{
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(addr), "f"(a) : "memory");
}

// One packed NVFP4 row (64 bytes, 128 values) with its 8 E4M3 scales -> 128 fp16 values in smem.
__device__ __forceinline__ void dequant_row(__half* dst, uint8_t const* packed, uint8_t const (&sc)[8], bool valid)
{
    uint4 const* src = reinterpret_cast<uint4 const*>(packed);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
#pragma unroll
    for (int c = 0; c < 4; ++c)
    {
        uint4 w = valid ? __ldg(src + c) : make_uint4(0, 0, 0, 0);
        uint32_t words[4] = {w.x, w.y, w.z, w.w};
        // 16 bytes = 32 values = scale columns 2c and 2c + 1.
#pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            uint8_t const s = valid ? sc[2 * c + h] : 0;
            uint32_t const sh = e4m3x2_to_f16x2(static_cast<uint16_t>(s | (s << 8)));
            __half2 const scale = *reinterpret_cast<__half2 const*>(&sh);
#pragma unroll
            for (int j = 0; j < 2; ++j)
            {
                uint32_t const word = words[2 * h + j];
#pragma unroll
                for (int b = 0; b < 4; ++b)
                {
                    uint32_t const v2 = e2m1x2_to_f16x2((word >> (8 * b)) & 0xFF);
                    __half2 const x = __hmul2(*reinterpret_cast<__half2 const*>(&v2), scale);
                    d[c * 16 + h * 8 + j * 4 + b] = *reinterpret_cast<uint32_t const*>(&x);
                }
            }
        }
    }
}

// q: 8 heads x 128 e4m3 -> fp16; threads 0..63 = (head, 16-value chunk).
__device__ __forceinline__ void load_q(Smem8& s, Params const& p, int tok, int tid)
{
    if (tid < kHeads8 * 8)
    {
        int const h = tid >> 3;
        int const c = (tid & 7) * 16;
        uint4 const w = *reinterpret_cast<uint4 const*>(p.q + tok * p.q_tok + h * p.q_head + c);
        uint32_t const words[4] = {w.x, w.y, w.z, w.w};
        uint32_t* d = reinterpret_cast<uint32_t*>(s.qs + h * kPitch + c);
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            d[2 * i] = e4m3x2_to_f16x2(static_cast<uint16_t>(words[i] & 0xFFFF));
            d[2 * i + 1] = e4m3x2_to_f16x2(static_cast<uint16_t>(words[i] >> 16));
        }
    }
}
#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)

template <bool LINEAR, bool MXFP8, bool PREWAIT>
__global__ void __launch_bounds__(kThreads) m31_tp8_lc8_attn_kernel(__grid_constant__ Params const p)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    extern __shared__ __align__(128) uint8_t smem_raw[];
    Smem8& s = *reinterpret_cast<Smem8*>(smem_raw);
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const g = lane >> 2;
    int const qd = lane & 3;
    int const tok = blockIdx.x / kTopk;
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));

    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if constexpr (!PREWAIT)
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;");
    }

    int const req = tok / p.dql;
    int const qoff = tok - req * p.dql;
    int const seq = p.seq_lens[req];
    int const kv_len = max(seq - p.dql + qoff + 1, 0);
    int const nblocks = (kv_len + kPage - 1) / kPage;
    int const real_topk = min(kTopk, nblocks);

    // The request's block-table row, staged before the grid dependency (written before the graph runs).
    int* const s_bt = reinterpret_cast<int*>(smem_raw + sizeof(Smem8));
    bool bt_smem = false;
    if constexpr (PREWAIT)
    {
        int const nbt = (max(seq, 0) + kPage - 1) / kPage;
        bt_smem = nbt <= kBtCap;
        if (bt_smem)
        {
            for (int i = tid; i < nbt; i += kThreads)
            {
                s_bt[i] = __ldg(p.block_table + req * p.bt_stride + i);
            }
        }
        load_q(s, p, tok, tid);
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;");
    }
    int blk = static_cast<int>(rank) < real_topk ? p.topk[tok * p.t_tok + rank * p.t_k] : -1;
    bool const active = blk >= 0;
    if constexpr (PREWAIT)
    {
        __syncthreads(); // s_bt and the q rows are complete
    }
    else
    {
        load_q(s, p, tok, tid);
    }

    // Lane holds heads 2 * qd + {0, 1}; acc[mt]: dims warp * 32 + mt * 16 + g + {0, 8}.
    float m_row[2] = {kNegInf, kNegInf};
    float l_row[2] = {0.F, 0.F};
    float acc[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            acc[j][i] = 0.F;

    // K rows n = warp * 32 + j * 8 + g stay packed in registers. As the MMA A operand, m-tile mt takes rows
    // j = 2 mt (row g) and 2 mt + 1 (row g + 8); k-step ks takes packed bytes 8 ks + qd and 8 ks + 4 + qd.
    uint32_t kw[4][16];
    uint2 ksc[4];
    if (active)
    {
        int64_t const page = bt_smem ? s_bt[blk] : p.block_table[req * p.bt_stride + blk];
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            int const n = warp * 32 + j * 8 + g;
            bool const valid = blk * kPage + n < kv_len;
            uint4 const* src = reinterpret_cast<uint4 const*>(p.k + page * p.k_blk + n * 64);
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                uint4 const w = valid ? __ldg(src + c) : make_uint4(0, 0, 0, 0);
                kw[j][4 * c] = w.x;
                kw[j][4 * c + 1] = w.y;
                kw[j][4 * c + 2] = w.z;
                kw[j][4 * c + 3] = w.w;
            }
            ksc[j] = valid ? __ldg(reinterpret_cast<uint2 const*>(p.ksc + page * p.ksc_blk + n * 8)) : make_uint2(0, 0);
        }
        bool const valid = blk * kPage + tid < kv_len;
        uint8_t vsc[8];
        if (valid)
        {
            uint8_t const* vb = p.vsc + page * p.vsc_blk + (tid >> 2) * 32 + (tid & 3);
#pragma unroll
            for (int c = 0; c < 8; ++c)
                vsc[c] = __ldg(vb + 4 * c);
        }
        dequant_row(s.vs + tid * kPitch, p.v + page * p.v_blk + tid * 64, vsc, valid);
    }
    __syncthreads();

    if (active)
    {
        float const scale_log2 = p.sm_scale * 1.4426950409F * __ldg(p.kgs);
        int const q4 = qd * 8;
        // S^T = K q^T for this warp's 32 tokens: rows (tokens) g / g + 8 of each m-tile, columns (heads) 2 qd + {0, 1}.
        float sacc[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                sacc[j][i] = 0.F;
#pragma unroll
        for (int ks2 = 0; ks2 < kDim / 16; ks2 += 2)
        {
            uint32_t bq[4];
            ldsm_x4(bq, smem_u32(s.qs + (lane & 7) * kPitch + ks2 * 16 + (lane >> 3) * 8));
#pragma unroll
            for (int u = 0; u < 2; ++u)
            {
                int const ks = ks2 + u;
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                {
                    uint32_t a[4];
#pragma unroll
                    for (int hi = 0; hi < 2; ++hi)
                    {
                        int const j = 2 * mt + hi;
                        uint32_t const scw = ks < 4 ? ksc[j].x : ksc[j].y;
                        uint8_t const sc = static_cast<uint8_t>(scw >> (8 * (ks & 3)));
                        uint32_t const sh = e4m3x2_to_f16x2(static_cast<uint16_t>(sc | (sc << 8)));
                        __half2 const scale = *reinterpret_cast<__half2 const*>(&sh);
                        uint32_t const r0 = e2m1x2_to_f16x2((kw[j][2 * ks] >> q4) & 0xFF);
                        uint32_t const r1 = e2m1x2_to_f16x2((kw[j][2 * ks + 1] >> q4) & 0xFF);
                        __half2 const h0 = __hmul2(*reinterpret_cast<__half2 const*>(&r0), scale);
                        __half2 const h1 = __hmul2(*reinterpret_cast<__half2 const*>(&r1), scale);
                        a[hi] = *reinterpret_cast<uint32_t const*>(&h0);
                        a[2 + hi] = *reinterpret_cast<uint32_t const*>(&h1);
                    }
                    mma(sacc[mt], a, bq[2 * u], bq[2 * u + 1]);
                }
            }
        }
        float mloc[2] = {kNegInf, kNegInf};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                int const t = warp * 32 + mt * 16 + g + 8 * (i >> 1);
                float const v = blk * kPage + t < kv_len ? 0.F + sacc[mt][i] * scale_log2 : kNegInf;
                sacc[mt][i] = v;
                mloc[i & 1] = fmaxf(mloc[i & 1], v);
            }
#pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            mloc[e] = fmaxf(mloc[e], __shfl_xor_sync(0xffffffff, mloc[e], 4));
            mloc[e] = fmaxf(mloc[e], __shfl_xor_sync(0xffffffff, mloc[e], 8));
            mloc[e] = fmaxf(mloc[e], __shfl_xor_sync(0xffffffff, mloc[e], 16));
        }
        if (g == 0)
        {
            s.red[warp][2 * qd] = mloc[0];
            s.red[warp][2 * qd + 1] = mloc[1];
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            int const h = 2 * qd + e;
            m_row[e] = fmaxf(fmaxf(s.red[0][h], s.red[1][h]), fmaxf(s.red[2][h], s.red[3][h]));
        }
        float lloc[2] = {0.F, 0.F};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                float const pv = ex2(sacc[mt][i] - m_row[i & 1]);
                lloc[i & 1] += pv;
                int const t = warp * 32 + mt * 16 + g + 8 * (i >> 1);
                s.ps[(2 * qd + (i & 1)) * kPitch + t] = __float2half_rn(pv);
            }
#pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            lloc[e] += __shfl_xor_sync(0xffffffff, lloc[e], 4);
            lloc[e] += __shfl_xor_sync(0xffffffff, lloc[e], 8);
            lloc[e] += __shfl_xor_sync(0xffffffff, lloc[e], 16);
        }
        __syncthreads(); // row-max reads of red done before it is reused; ps complete
        if (g == 0)
        {
            s.red[warp][2 * qd] = lloc[0];
            s.red[warp][2 * qd + 1] = lloc[1];
        }
        // O^T[warp's 32 dims, 8 heads] = V^T P^T over all 128 tokens.
#pragma unroll
        for (int kk = 0; kk < kPage; kk += 32)
        {
            uint32_t b[4];
            ldsm_x4(b, smem_u32(s.ps + (lane & 7) * kPitch + kk + (lane >> 3) * 8));
#pragma unroll
            for (int u = 0; u < 2; ++u)
            {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                {
                    uint32_t a[4];
                    int const t = kk + u * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                    int const d = warp * 32 + mt * 16 + ((lane >> 3) & 1) * 8;
                    ldsm_x4_t(a, smem_u32(s.vs + t * kPitch + d));
                    mma(acc[mt], a, b[2 * u], b[2 * u + 1]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            int const h = 2 * qd + e;
            l_row[e] = (s.red[0][h] + s.red[1][h]) + (s.red[2][h] + s.red[3][h]);
        }
    }

    // Normalize; push (head, dim) to CTA 2 * head + dim / 64, slot recv[rank][dim % 64], plus each head's LSE (log2)
    // Reserved shared-memory layout for the kernel.
    // stores, made visible by the cluster barrier.
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    {
        float const vgs = __ldg(p.vgs);
        float scale[2], lse[2];
#pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            if constexpr (LINEAR)
            {
                scale[e] = l_row[e] > 0.F ? 1.0F / l_row[e] : 0.F;
                lse[e] = l_row[e] > 0.F ? m_row[e] + lg2(l_row[e]) : kNegInf;
            }
            else
            {
                float const lse_i = active ? m_row[e] + lg2(ex2(kNegInf - m_row[e]) + l_row[e]) : kNegInf;
                scale[e] = lse_i > kNegInf ? ex2(m_row[e] - lse_i) : 0.F;
                lse[e] = lse_i;
            }
            scale[e] = scale[e] * vgs;
        }
        uint32_t dst[2];
#pragma unroll
        for (int e = 0; e < 2; ++e)
            dst[e] = map_cluster(&s.recv[rank][0], (2 * qd + e) * 2 + (warp >> 1));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                int const dl = (warp & 1) * 32 + mt * 16 + g + 8 * (i >> 1);
                st_cluster_f32(dst[i & 1] + dl * 4, acc[mt][i] * scale[i & 1]);
            }
        if (warp == 0 && g == 0)
        {
#pragma unroll
            for (int e = 0; e < 2; ++e)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
                {
                    st_cluster_f32(map_cluster(&s.recv_lse[rank], (2 * qd + e) * 2 + hf), lse[e]);
                }
        }
    }
    cluster_sync();

    // CTA `rank` merges head rank / 2, dims (rank % 2) * 64 + dl; thread = (chunk half, dl).
    int const h = static_cast<int>(rank) >> 1;
    int const dh = static_cast<int>(rank) & 1;
    int const dl = tid & (kHalfDim - 1);
    int const hc = tid >> 6;
    float o = 0.F;
    {
        float lse_c[kTopk];
        float lse_max = kNegInf;
#pragma unroll
        for (int c = 0; c < kTopk; ++c)
        {
            lse_c[c] = s.recv_lse[c];
            lse_max = fmaxf(lse_max, lse_c[c]);
        }
        lse_max = lse_max == kNegInf ? 0.F : lse_max;
        float denom = 0.F;
#pragma unroll
        for (int c = 0; c < kTopk; ++c)
        {
            lse_c[c] = ex2(lse_c[c] - lse_max);
            denom += lse_c[c];
        }
        denom = denom > 0.F ? denom : 1.F;
#pragma unroll
        for (int c = 0; c < kTopk / 2; ++c)
        {
            int const cc = hc * (kTopk / 2) + c;
            o += s.recv[cc][dl] * __fdiv_rn(lse_c[cc], denom);
        }
    }
    if (hc)
        s.part[dl] = o;
    __syncthreads();
    if (!hc)
    {
        o += s.part[dl];

        int const col = h * kDim + dh * kHalfDim + dl;
        __nv_bfloat16 const ob = __float2bfloat16_rn(o);
        p.out[tok * p.out_stride + col] = ob;
        if constexpr (MXFP8)
        {
            float const x = __bfloat162float(ob);
            float amax = fabsf(x);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            float rcp;
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp) : "f"(448.0F));
            float const sfv = amax * rcp;
            int const bits = __float_as_int(sfv);
            int e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0);
            e = min(e, 254);
            float const qs = amax != 0.F ? __int_as_float((254 - e) << 23) : 0.F;
            float const xq = x * qs;
            uint16_t q2;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q2) : "f"(0.F), "f"(xq));
            p.q8[static_cast<int64_t>(tok) * (p.num_sf_k_tiles * 128) + col] = static_cast<uint8_t>(q2 & 0xFF);
            if (lane == 0)
            {
                int const k_sf = col / 32;
                int64_t const off = static_cast<int64_t>(tok / 128) * p.num_sf_k_tiles * 512 + (k_sf / 4) * 512
                    + (tok % 32) * 16 + ((tok % 128) / 32) * 4 + k_sf % 4;
                p.sf[off] = static_cast<uint8_t>(e);
            }
        }
    }
#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
}

template <bool LINEAR, bool MXFP8, bool PREWAIT>
cudaError_t configure()
{
    auto kernel = m31_tp8_lc8_attn_kernel<LINEAR, MXFP8, PREWAIT>;
    cudaError_t err = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smemBytes<PREWAIT>()));
    if (err != cudaSuccess)
    {
        return err;
    }
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}

template <bool LINEAR, bool MXFP8, bool PREWAIT>
cudaError_t launch(Params const& prm, int num_tokens, bool use_pdl, cudaStream_t stream)
{
    // Kernel attributes are set once per process, on the first launch (outside CUDA-graph capture: warmup runs
    // every variant eagerly first).
    static cudaError_t const configured = configure<LINEAR, MXFP8, PREWAIT>();
    if (configured != cudaSuccess)
    {
        return configured;
    }
    auto kernel = m31_tp8_lc8_attn_kernel<LINEAR, MXFP8, PREWAIT>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(num_tokens * kTopk);
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = smemBytes<PREWAIT>();
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = kTopk;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = use_pdl ? 1 : 0;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, kernel, prm);
}

template <bool LINEAR, bool MXFP8>
cudaError_t launchPrewait(Params const& prm, int num_tokens, bool prewait, bool use_pdl, cudaStream_t stream)
{
    return prewait ? launch<LINEAR, MXFP8, true>(prm, num_tokens, use_pdl, stream)
                   : launch<LINEAR, MXFP8, false>(prm, num_tokens, use_pdl, stream);
}
"""

_PARAMS = r"""
// The kernel's operands.
struct MinimaxM31Tp8SparseDecodeLc8Params
{
    uint8_t const* q; // e4m3 [T, 8, 128]
    int64_t q_tok, q_head;
    uint8_t const* k; // packed e2m1 [pages, 1, 128, 64]
    uint8_t const* v;
    int64_t k_blk, v_blk;
    uint8_t const* ksc; // e4m3 [pages, 1, 128, 8], token-major
    uint8_t const* vsc; // e4m3, 4x4 token-quad order
    int64_t ksc_blk, vsc_blk;
    float const* kgs;
    float const* vgs;
    int const* topk; // [T, 16] view (kv head 0)
    int64_t t_tok, t_k;
    int const* block_table;
    int64_t bt_stride;
    int const* seq_lens;
    int dql;
    float sm_scale;
    __nv_bfloat16* out; // [T, 1024]
    int64_t out_stride;
    uint8_t* q8;        // e4m3 [rows, num_sf_k_tiles * 128]
    uint8_t* sf;
    int num_sf_k_tiles;
};
"""

# (anchor, replacement) pairs applied to _LC8_BODY for the variants; each anchor must occur exactly once.
_VARIANT_EDITS = (
    (
        """__device__ __forceinline__ void st_cluster_f32(uint32_t addr, float a)
{
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(addr), "f"(a) : "memory");
}
""",
        """__device__ __forceinline__ void st_cluster_f32(uint32_t addr, float a)
{
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(addr), "f"(a) : "memory");
}

// MBAR merge: the bytes one owner receives, 16 CTAs x (64 partials + 1 LSE) words.
constexpr uint32_t kMergeBytes = kTopk * (kHalfDim + 1) * sizeof(float);
static_assert(offsetof(Smem8, recv_l) % 8 == 0, "the merge mbarrier lives in recv_l");

// A DSMEM store that completes its 4 bytes on the owner's mbarrier.
__device__ __forceinline__ void st_async_f32(uint32_t addr, float a, uint32_t bar)
{
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(addr),
        "r"(__float_as_uint(a)), "r"(bar)
        : "memory");
}

// Every thread of the owner waits for the phase its pushes complete (phase 0: one use per launch).
__device__ __forceinline__ void merge_bar_wait(uint32_t bar)
{
    uint32_t done = 0;
    while (!done)
    {
        asm volatile(
            "{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n selp.u32 "
            "%0, 1, 0, p;\\n}"
            : "=r"(done)
            : "r"(bar)
            : "memory");
    }
}
""",
    ),
    (
        """    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if constexpr (!PREWAIT)
""",
        """    if constexpr (kMbarMerge)
    {
        // MBAR merge: this CTA's mbarrier, initialized and armed for its kMergeBytes before the cluster arrive, so
        // every peer's pushes (after its cluster wait) find it.
        if (tid == 0)
        {
            uint32_t const bar = smem_u32(&s.recv_l[0]);
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            asm volatile(
                "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(kMergeBytes) : "memory");
        }
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if constexpr (!PREWAIT)
""",
    ),
    (
        """        uint32_t dst[2];
#pragma unroll
        for (int e = 0; e < 2; ++e)
            dst[e] = map_cluster(&s.recv[rank][0], (2 * qd + e) * 2 + (warp >> 1));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                int const dl = (warp & 1) * 32 + mt * 16 + g + 8 * (i >> 1);
                st_cluster_f32(dst[i & 1] + dl * 4, acc[mt][i] * scale[i & 1]);
            }
        if (warp == 0 && g == 0)
        {
#pragma unroll
            for (int e = 0; e < 2; ++e)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
                {
                    st_cluster_f32(map_cluster(&s.recv_lse[rank], (2 * qd + e) * 2 + hf), lse[e]);
                }
        }
    }
    cluster_sync();
""",
        """        uint32_t dst[2];
#pragma unroll
        for (int e = 0; e < 2; ++e)
            dst[e] = map_cluster(&s.recv[rank][0], (2 * qd + e) * 2 + (warp >> 1));
        if constexpr (kMbarMerge)
        {
            uint32_t bar[2];
#pragma unroll
            for (int e = 0; e < 2; ++e)
                bar[e] = map_cluster(&s.recv_l[0], (2 * qd + e) * 2 + (warp >> 1));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    int const dl = (warp & 1) * 32 + mt * 16 + g + 8 * (i >> 1);
                    st_async_f32(dst[i & 1] + dl * 4, acc[mt][i] * scale[i & 1], bar[i & 1]);
                }
        }
        else
        {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    int const dl = (warp & 1) * 32 + mt * 16 + g + 8 * (i >> 1);
                    st_cluster_f32(dst[i & 1] + dl * 4, acc[mt][i] * scale[i & 1]);
                }
        }
        if (warp == 0 && g == 0)
        {
#pragma unroll
            for (int e = 0; e < 2; ++e)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
                {
                    uint32_t const owner = (2 * qd + e) * 2 + hf;
                    if constexpr (kMbarMerge)
                    {
                        st_async_f32(
                            map_cluster(&s.recv_lse[rank], owner), lse[e], map_cluster(&s.recv_l[0], owner));
                    }
                    else
                    {
                        st_cluster_f32(map_cluster(&s.recv_lse[rank], owner), lse[e]);
                    }
                }
        }
    }
    if constexpr (kMbarMerge)
    {
        // This owner's 16 x (64 + 1) words have landed (acquire at cluster scope). A peer may exit before every
        // owner merged: all of its incoming words completed on its own mbarrier first.
        merge_bar_wait(smem_u32(&s.recv_l[0]));
    }
    else
    {
        cluster_sync();
    }
""",
    ),
)


def apply_edits(text: str, edits) -> str:
    """``text`` with every (anchor, replacement) applied; each anchor must occur exactly once."""
    for anchor, replacement in edits:
        count = text.count(anchor)
        if count != 1:
            raise RuntimeError(f"LC8 JIT edit anchor found {count} times: {anchor[:60]!r}")
        text = text.replace(anchor, replacement)
    return text


# Shuffle merge (variant 2): one anchored edit of the merge (shared by the library and mbarrier-merge texts).
_SHFL_EDITS = (
    (
        """    {
        float lse_c[kTopk];
        float lse_max = kNegInf;
#pragma unroll
        for (int c = 0; c < kTopk; ++c)
        {
            lse_c[c] = s.recv_lse[c];
            lse_max = fmaxf(lse_max, lse_c[c]);
        }
        lse_max = lse_max == kNegInf ? 0.F : lse_max;
        float denom = 0.F;
#pragma unroll
        for (int c = 0; c < kTopk; ++c)
        {
            lse_c[c] = ex2(lse_c[c] - lse_max);
            denom += lse_c[c];
        }
        denom = denom > 0.F ? denom : 1.F;
#pragma unroll
        for (int c = 0; c < kTopk / 2; ++c)
        {
            int const cc = hc * (kTopk / 2) + c;
            o += s.recv[cc][dl] * __fdiv_rn(lse_c[cc], denom);
        }
    }
""",
        """    {
        // Lane c % 16 of each warp computes chunk c's weight once: the same maximum (in order), exponential, sum (in
        // order, from 0) and division every thread used to compute for all 16 chunks. The warp's half hc is uniform
        // (warps 0-1: chunks 0-7, warps 2-3: chunks 8-15); its threads take the 8 weights by shuffle and accumulate
        // the products in the same order.
        float lse_max = kNegInf;
#pragma unroll
        for (int c = 0; c < kTopk; ++c)
            lse_max = fmaxf(lse_max, s.recv_lse[c]);
        lse_max = lse_max == kNegInf ? 0.F : lse_max;
        float const e = ex2(s.recv_lse[lane & (kTopk - 1)] - lse_max);
        float denom = 0.F;
#pragma unroll
        for (int c = 0; c < kTopk; ++c)
            denom += __shfl_sync(0xffffffffu, e, c);
        denom = denom > 0.F ? denom : 1.F;
        float const wgt = __fdiv_rn(e, denom);
#pragma unroll
        for (int c = 0; c < kTopk / 2; ++c)
        {
            int const cc = hc * (kTopk / 2) + c;
            o += s.recv[cc][dl] * __shfl_sync(0xffffffffu, wgt, cc);
        }
    }
""",
    ),
)

# Lean dequant (variant 3): anchored edits of the shuffle-merge text (the K / V loads into registers up front, V
# dequantized from them in place, then the K dequantization with one conversion per scale pair and no redundant byte
# masks).
_LEAN_EDITS = (
    (
        "// q: 8 heads x 128 e4m3 -> fp16; threads 0..63 = (head, 16-value chunk).\n",
        """// dequant_row with the packed words already in registers: the same conversions and products (the e2m1
// conversion truncates its operand to the byte itself).
__device__ __forceinline__ void dequant_row_regs(__half* dst, uint4 const (&wv)[4], uint8_t const (&sc)[8], bool valid)
{
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
#pragma unroll
    for (int c = 0; c < 4; ++c)
    {
        uint4 w = wv[c];
        uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            uint8_t const s = valid ? sc[2 * c + h] : 0;
            uint32_t const sh = e4m3x2_to_f16x2(static_cast<uint16_t>(s | (s << 8)));
            __half2 const scale = *reinterpret_cast<__half2 const*>(&sh);
#pragma unroll
            for (int j = 0; j < 2; ++j)
            {
                uint32_t const word = words[2 * h + j];
#pragma unroll
                for (int b = 0; b < 4; ++b)
                {
                    uint32_t const v2 = e2m1x2_to_f16x2(word >> (8 * b));
                    __half2 const x = __hmul2(*reinterpret_cast<__half2 const*>(&v2), scale);
                    d[c * 16 + h * 8 + j * 4 + b] = *reinterpret_cast<uint32_t const*>(&x);
                }
            }
        }
    }
}

// q: 8 heads x 128 e4m3 -> fp16; threads 0..63 = (head, 16-value chunk).
""",
    ),
    (
        "    uint32_t kw[4][16];\n    uint2 ksc[4];\n",
        "    uint32_t kw[4][16];\n    uint2 ksc[4];\n    uint4 vw[4];\n    uint8_t vsc[8];\n    bool vvalid = false;\n",
    ),
    (
        """        bool const valid = blk * kPage + tid < kv_len;
        uint8_t vsc[8];
        if (valid)
        {
            uint8_t const* vb = p.vsc + page * p.vsc_blk + (tid >> 2) * 32 + (tid & 3);
#pragma unroll
            for (int c = 0; c < 8; ++c)
                vsc[c] = __ldg(vb + 4 * c);
        }
        dequant_row(s.vs + tid * kPitch, p.v + page * p.v_blk + tid * 64, vsc, valid);
    }
    __syncthreads();
""",
        """        vvalid = blk * kPage + tid < kv_len;
        if (vvalid)
        {
            uint8_t const* vb = p.vsc + page * p.vsc_blk + (tid >> 2) * 32 + (tid & 3);
#pragma unroll
            for (int c = 0; c < 8; ++c)
                vsc[c] = __ldg(vb + 4 * c);
        }
        uint4 const* vsrc = reinterpret_cast<uint4 const*>(p.v + page * p.v_blk + tid * 64);
#pragma unroll
        for (int c = 0; c < 4; ++c)
            vw[c] = vvalid ? __ldg(vsrc + c) : make_uint4(0, 0, 0, 0);
    }
    if (active)
    {
        dequant_row_regs(s.vs + tid * kPitch, vw, vsc, vvalid);
    }
    __syncthreads();
""",
    ),
    (
        """                        uint32_t const scw = ks < 4 ? ksc[j].x : ksc[j].y;
                        uint8_t const sc = static_cast<uint8_t>(scw >> (8 * (ks & 3)));
                        uint32_t const sh = e4m3x2_to_f16x2(static_cast<uint16_t>(sc | (sc << 8)));
                        __half2 const scale = *reinterpret_cast<__half2 const*>(&sh);
                        uint32_t const r0 = e2m1x2_to_f16x2((kw[j][2 * ks] >> q4) & 0xFF);
                        uint32_t const r1 = e2m1x2_to_f16x2((kw[j][2 * ks + 1] >> q4) & 0xFF);
""",
        """                        uint32_t const scw = ks < 4 ? ksc[j].x : ksc[j].y;
                        // Scale bytes of k-steps 2p and 2p + 1 converted together; this k-step's half broadcast.
                        uint32_t const sh2 = e4m3x2_to_f16x2(static_cast<uint16_t>(scw >> (16 * ((ks >> 1) & 1))));
                        __half2 const sc2 = *reinterpret_cast<__half2 const*>(&sh2);
                        __half2 const scale = (ks & 1) ? __high2half2(sc2) : __low2half2(sc2);
                        uint32_t const r0 = e2m1x2_to_f16x2(kw[j][2 * ks] >> q4);
                        uint32_t const r1 = e2m1x2_to_f16x2(kw[j][2 * ks + 1] >> q4);
""",
    ),
)

# (variant, namespace, edit lists applied to the mbarrier text); variants 2 and 3 are built only under their switches.
_VARIANTS = ((1, "mb", ()), (2, "sh", ("shfl",)), (3, "ln", ("shfl", "lean")))


def _variants():
    return [v for v in _VARIANTS if (not v[2]) or ("lean" not in v[2]) or ("lean" in v[2])]


_HOST = r"""
namespace
{

void checkBytes(torch::Tensor const& t, char const* name)
{
    TORCH_CHECK(t.is_cuda() && t.element_size() == 1, "lc8_jit: ", name,
        " must be a one-byte CUDA view (uint8 / e4m3 / packed e2m1)");
}

template <typename P, typename L>
cudaError_t dispatch(P const& prm, int tokens, bool linear, bool mxfp8, bool prewait, bool usePdl, cudaStream_t stream,
    L launchPrewait)
{
    // invokeMinimaxM31Tp8SparseDecodeLc8's branches.
    if (linear)
    {
        return mxfp8 ? launchPrewait(std::true_type{}, std::true_type{}, prm, tokens, prewait, usePdl, stream)
                     : launchPrewait(std::true_type{}, std::false_type{}, prm, tokens, prewait, usePdl, stream);
    }
    return mxfp8 ? launchPrewait(std::false_type{}, std::true_type{}, prm, tokens, prewait, usePdl, stream)
                 : launchPrewait(std::false_type{}, std::false_type{}, prm, tokens, prewait, usePdl, stream);
}

#define M31_LC8_JIT_LAUNCHER(NS)                                                                                       \
    [](auto lin, auto mx, auto const& prm, int tokens, bool prewait, bool usePdl, cudaStream_t stream) {               \
        return NS::launchPrewait<decltype(lin)::value, decltype(mx)::value>(prm, tokens, prewait, usePdl, stream);     \
    }

} // namespace

void lc8_jit(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor k_block_scale,
    torch::Tensor v_block_scale, torch::Tensor k_global_scale, torch::Tensor v_global_scale, torch::Tensor topk,
    torch::Tensor block_table, torch::Tensor seq_lens, torch::Tensor out, torch::Tensor q8, torch::Tensor sf,
    bool mxfp8, int64_t num_sf_k_tiles, int64_t decode_query_len, double sm_scale, bool linear_softmax, bool use_pdl,
    bool prewait, int64_t variant)
{
    using namespace m31_lc8_jit;
    // minimaxM31Tp8SparseDecodeLc8's checks.
    TORCH_CHECK(q.is_cuda(), "lc8_jit: q must be a CUDA tensor");
    c10::cuda::CUDAGuard const deviceGuard{q.device()};
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 10, "lc8_jit requires an SM100-family GPU");
    checkBytes(q, "q");
    checkBytes(k, "k");
    checkBytes(v, "v");
    checkBytes(k_block_scale, "k_block_scale");
    checkBytes(v_block_scale, "v_block_scale");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == 8 && q.size(2) == 128 && q.stride(2) == 1,
        "lc8_jit: q must be [T, 8, 128] with unit last-dim stride");
    TORCH_CHECK(k_global_scale.scalar_type() == torch::kFloat32 && v_global_scale.scalar_type() == torch::kFloat32,
        "lc8_jit: global scales must be float32");
    TORCH_CHECK(topk.scalar_type() == torch::kInt32 && topk.dim() == 2 && topk.size(1) == 16,
        "lc8_jit: topk must be int32 [T, 16]");
    TORCH_CHECK(block_table.scalar_type() == torch::kInt32 && seq_lens.scalar_type() == torch::kInt32,
        "lc8_jit: block_table and seq_lens must be int32");
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.dim() == 2 && out.size(0) == q.size(0)
            && out.size(1) == 8 * 128 && out.stride(1) == 1,
        "lc8_jit: out must be bfloat16 [T, 1024] with unit last-dim stride");
    if (mxfp8)
    {
        checkBytes(q8, "q8");
        checkBytes(sf, "sf");
    }
    TORCH_CHECK(variant == 0 || variant == 1 || (M31_LC8_SH && variant == 2) || (M31_LC8_LN && variant == 3),
        "lc8_jit: variant must be 0 (base kernel), 1 (mbarrier merge), 2 (mbarrier merge + shuffle merge) or 3 "
        "(2 + lean dequant)");

    MinimaxM31Tp8SparseDecodeLc8Params prm{};
    prm.q = reinterpret_cast<uint8_t const*>(q.data_ptr());
    prm.q_tok = q.stride(0);
    prm.q_head = q.stride(1);
    prm.k = reinterpret_cast<uint8_t const*>(k.data_ptr());
    prm.v = reinterpret_cast<uint8_t const*>(v.data_ptr());
    prm.k_blk = k.stride(0);
    prm.v_blk = v.stride(0);
    prm.ksc = reinterpret_cast<uint8_t const*>(k_block_scale.data_ptr());
    prm.vsc = reinterpret_cast<uint8_t const*>(v_block_scale.data_ptr());
    prm.ksc_blk = k_block_scale.stride(0);
    prm.vsc_blk = v_block_scale.stride(0);
    prm.kgs = k_global_scale.data_ptr<float>();
    prm.vgs = v_global_scale.data_ptr<float>();
    prm.topk = topk.data_ptr<int>();
    prm.t_tok = topk.stride(0);
    prm.t_k = topk.stride(1);
    prm.block_table = block_table.data_ptr<int>();
    prm.bt_stride = block_table.stride(0);
    prm.seq_lens = seq_lens.data_ptr<int>();
    prm.dql = static_cast<int>(decode_query_len);
    prm.sm_scale = static_cast<float>(sm_scale);
    prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    prm.out_stride = out.stride(0);
    prm.q8 = mxfp8 ? reinterpret_cast<uint8_t*>(q8.data_ptr()) : nullptr;
    prm.sf = mxfp8 ? reinterpret_cast<uint8_t*>(sf.data_ptr()) : nullptr;
    prm.num_sf_k_tiles = static_cast<int>(num_sf_k_tiles);

    auto const stream = at::cuda::getCurrentCUDAStream(q.get_device());
    int const tokens = static_cast<int>(q.size(0));
    cudaError_t err;
    if (variant == 0)
    {
        err = dispatch(prm, tokens, linear_softmax, mxfp8, prewait, use_pdl, stream, M31_LC8_JIT_LAUNCHER(lib));
    }
#if M31_LC8_SH
    else if (variant == 2)
    {
        err = dispatch(prm, tokens, linear_softmax, mxfp8, prewait, use_pdl, stream, M31_LC8_JIT_LAUNCHER(sh));
    }
#endif
#if M31_LC8_LN
    else if (variant == 3)
    {
        err = dispatch(prm, tokens, linear_softmax, mxfp8, prewait, use_pdl, stream, M31_LC8_JIT_LAUNCHER(ln));
    }
#endif
    else
    {
        err = dispatch(prm, tokens, linear_softmax, mxfp8, prewait, use_pdl, stream, M31_LC8_JIT_LAUNCHER(mb));
    }
    TORCH_CHECK(err == cudaSuccess, "lc8_jit launch failed: ", cudaGetErrorString(err));
}

std::vector<int64_t> lc8_jit_info(int64_t variant, bool linear, bool mxfp8)
{
    // [dynamic smem bytes, registers, local bytes, max active 16-CTA clusters] of the prewait kernel of a variant.
    using namespace m31_lc8_jit;
    void const* fn = nullptr;
    size_t smem = 0;
#define M31_LC8_JIT_PICK(NS)                                                                                           \
    do                                                                                                                 \
    {                                                                                                                  \
        smem = NS::smemBytes<true>();                                                                                  \
        if (linear)                                                                                                    \
            fn = mxfp8 ? (void const*) NS::m31_tp8_lc8_attn_kernel<true, true, true>                                   \
                       : (void const*) NS::m31_tp8_lc8_attn_kernel<true, false, true>;                                 \
        else                                                                                                           \
            fn = mxfp8 ? (void const*) NS::m31_tp8_lc8_attn_kernel<false, true, true>                                  \
                       : (void const*) NS::m31_tp8_lc8_attn_kernel<false, false, true>;                                \
    } while (0)
    if (variant == 0)
    {
        M31_LC8_JIT_PICK(lib);
    }
#if M31_LC8_SH
    else if (variant == 2)
    {
        M31_LC8_JIT_PICK(sh);
    }
#endif
#if M31_LC8_LN
    else if (variant == 3)
    {
        M31_LC8_JIT_PICK(ln);
    }
#endif
    else
    {
        M31_LC8_JIT_PICK(mb);
    }
#undef M31_LC8_JIT_PICK
    cudaFuncAttributes attr{};
    TORCH_CHECK(cudaFuncGetAttributes(&attr, fn) == cudaSuccess, "lc8_jit_info: cudaFuncGetAttributes");
    TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem))
            == cudaSuccess && cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess,
        "lc8_jit_info: cudaFuncSetAttribute");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(8 * 16);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute a[1];
    a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = 16;
    a[0].val.clusterDim.y = 1;
    a[0].val.clusterDim.z = 1;
    cfg.attrs = a;
    cfg.numAttrs = 1;
    int clusters = 0;
    TORCH_CHECK(cudaOccupancyMaxActiveClusters(&clusters, fn, &cfg) == cudaSuccess,
        "lc8_jit_info: cudaOccupancyMaxActiveClusters");
    return {static_cast<int64_t>(smem), attr.numRegs, static_cast<int64_t>(attr.localSizeBytes), clusters};
}
"""  # noqa: E501

_CPP = r"""
#include <torch/extension.h>
#include <vector>
void lc8_jit(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor k_block_scale,
    torch::Tensor v_block_scale, torch::Tensor k_global_scale, torch::Tensor v_global_scale, torch::Tensor topk,
    torch::Tensor block_table, torch::Tensor seq_lens, torch::Tensor out, torch::Tensor q8, torch::Tensor sf,
    bool mxfp8, int64_t num_sf_k_tiles, int64_t decode_query_len, double sm_scale, bool linear_softmax, bool use_pdl,
    bool prewait, int64_t variant);
std::vector<int64_t> lc8_jit_info(int64_t variant, bool linear, bool mxfp8);
"""


def cuda_source() -> str:
    """The translation unit: the library's kernel verbatim (namespace ``lib``) and the mbarrier-merge variant
    (namespace ``mb``)."""
    parts = [
        "#include <cuda_bf16.h>\n#include <cuda_fp16.h>\n#include <cuda_runtime.h>\n#include <cstddef>\n"
        "#include <cstdint>\n#include <type_traits>\n#include <vector>\n#include <torch/extension.h>\n"
        "#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAGuard.h>\n\nnamespace m31_lc8_jit\n{\n",
        _PARAMS,
        "\nnamespace lib\n{\nnamespace\n{\n\n"
        + _LC8_BODY
        + "\n} // namespace\n} // namespace lib\n",
    ]
    body_mb = apply_edits(_LC8_BODY, _VARIANT_EDITS)
    edit_lists = {"shfl": _SHFL_EDITS, "lean": _LEAN_EDITS}
    for _, ns, lists in _variants():
        body = body_mb
        for name in lists:
            body = apply_edits(body, edit_lists[name])
        parts.append(
            f"\nnamespace {ns}\n{{\nconstexpr bool kMbarMerge = true;\nnamespace\n{{\n\n{body}\n}} // namespace\n"
            f"}} // namespace {ns}\n"
        )
    parts.append("\n} // namespace m31_lc8_jit\n")
    parts.append(f"\n#define M31_LC8_SH {1}\n")
    parts.append("#define M31_LC8_LN 1\n")
    parts.append(_HOST)
    return "".join(parts)


@functools.lru_cache(maxsize=1)
def _extension():
    """Build (once per process, outside capture) and return the extension, or None."""
    from torch.utils import cpp_extension

    major, minor = torch.cuda.get_device_capability()
    cuda = cuda_source()
    flags = ["-O3", "-std=c++20", "--expt-relaxed-constexpr"]
    digest = hashlib.sha256(
        "\0".join([_CPP, cuda, *flags, f"{major}{minor}a"]).encode()
    ).hexdigest()[:12]
    previous = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}a"
    start = time.perf_counter()
    try:
        ext = cpp_extension.load_inline(
            name=f"m31_lc8_jit_{digest}",
            cpp_sources=_CPP,
            cuda_sources=cuda,
            functions=["lc8_jit", "lc8_jit_info"],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=flags,
            verbose=False,
        )
    except Exception as err:  # noqa: BLE001
        _log_once(
            "build",
            f"[M3 dispatch] {ITEM} not taken: the LC8 copy failed to build ({err})",
            warn=True,
        )
        return None
    finally:
        if previous is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = previous
    info = {v: list(ext.lc8_jit_info(v, False, True)) for v in [0] + [n for n, _, _ in _variants()]}
    _log_once(
        "built",
        f"[M3 prebuild] {ITEM}: LC8 sparse decode compiled at run time in {time.perf_counter() - start:.1f} s "
        f"(prewait kernel [smem bytes, regs, local bytes, co-resident 16-clusters] per variant {info})",
    )
    return ext


def ready() -> bool:
    """Whether the copy is usable now: built, or buildable (outside capture)."""
    if _extension.cache_info().currsize:
        return _extension() is not None
    if torch.cuda.is_current_stream_capturing():
        return False
    return _extension() is not None


def prebuild() -> bool:
    """Compile the copy before the executor's warmup (outside capture); False if it failed to build."""
    return ready()


def op(
    q,
    k,
    v,
    k_block_scale,
    v_block_scale,
    k_global_scale,
    v_global_scale,
    topk,
    block_table,
    seq_lens,
    out,
    q8,
    sf,
    num_sf_k_tiles,
    decode_query_len,
    sm_scale,
    linear_softmax,
    use_pdl,
    prewait,
    one_div=False,
):
    """``torch.ops.trtllm.minimax_m31_tp8_sparse_decode_lc8`` from the run-time compiled copy (same arguments)."""
    if one_div:
        raise ValueError("lc8_jit: one_div is not part of this copy")
    variant = 1 if MODE["mbar"] else 0
    if MODE["mbar"]:
        _log_once("mbar", f"[M3 dispatch] {MBAR_ITEM}: LC8 merges on per-owner mbarriers")
        if MODE.get("shfl"):
            variant = 2
            _log_once(
                "shfl",
                f"[M3 dispatch] {SHFL_ITEM}: LC8 merges with per-lane chunk weights broadcast by shuffle "
                f"(rows={int(q.shape[0])}, prewait={bool(prewait)})",
            )
            if MODE.get("lean"):
                variant = 3
                _log_once(
                    "lean",
                    f"[M3 dispatch] {LEAN_ITEM}: LC8 loads its K / V words up front and dequantizes K with paired "
                    f"scale conversions (rows={int(q.shape[0])}, prewait={bool(prewait)})",
                )
    mxfp8 = q8 is not None
    _extension().lc8_jit(
        q,
        k,
        v,
        k_block_scale,
        v_block_scale,
        k_global_scale,
        v_global_scale,
        topk,
        block_table,
        seq_lens,
        out,
        q8 if mxfp8 else q,
        sf if mxfp8 else q,
        mxfp8,
        int(num_sf_k_tiles),
        int(decode_query_len),
        float(sm_scale),
        bool(linear_softmax),
        bool(use_pdl),
        bool(prewait),
        int(variant),
    )


__all__ = [
    "BUILD_LEAN_DEQUANT",
    "BUILD_SHFL_MERGE",
    "ITEM",
    "LC8_JIT",
    "LC8_MBAR_MERGE",
    "LC8_LEAN_DEQUANT",
    "LC8_SHFL_MERGE",
    "LEAN_ITEM",
    "MODE",
    "SHFL_ITEM",
    "op",
    "prebuild",
    "ready",
]
