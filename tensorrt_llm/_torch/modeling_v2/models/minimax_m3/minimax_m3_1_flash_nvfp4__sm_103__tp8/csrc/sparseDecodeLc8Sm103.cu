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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/csrc/sparseDecodeLc8Sm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

namespace
{

constexpr int kDim = 128;
constexpr int kPage = 128;
constexpr int kTopk = 16;
constexpr int kThreads = 128;
constexpr int kPitch = kDim + 8; // halves per smem row: 272 B, conflict-free ldmatrix
[[maybe_unused]] constexpr float kNegInf = -__builtin_huge_valf();
constexpr int kHeads8 = 8;
constexpr int kHalfDim = kDim / 2;
constexpr int kBtCap = 8192; // block-table entries staged in shared memory (8192 x 128 = 1M tokens)

using Params = SparseDecodeLc8Params;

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

__device__ __forceinline__ uint32_t map_cluster(void const* local, uint32_t rank)
{
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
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
            "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n selp.u32 "
            "%0, 1, 0, p;\n}"
            : "=r"(done)
            : "r"(bar)
            : "memory");
    }
}

// One packed NVFP4 row (128 values) with its 8 E4M3 scales, the packed words already in registers -> 128 fp16 values in
// smem (the e2m1 conversion truncates its operand to the byte itself).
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

    // MBAR merge: this CTA's mbarrier, initialized and armed for its kMergeBytes before the cluster arrive, so
    // every peer's pushes (after its cluster wait) find it.
    if (tid == 0)
    {
        uint32_t const bar = smem_u32(&s.recv_l[0]);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(kMergeBytes) : "memory");
    }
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
            // ASYNC_TABLE_STAGE: no register round trip, so the grid wait below does not wait for these.
            for (int i = tid; i < nbt; i += kThreads)
            {
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(smem_u32(s_bt + i)),
                             "l"(p.block_table + req * p.bt_stride + i)
                             : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        load_q(s, p, tok, tid);
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;");
    }
    int blk = static_cast<int>(rank) < real_topk ? p.topk[tok * p.t_tok + rank * p.t_k] : -1;
    bool const active = blk >= 0;
    if constexpr (PREWAIT)
    {
        asm volatile("cp.async.wait_all;" ::: "memory"); // this thread's s_bt entries have landed
        __syncthreads();                                 // s_bt and the q rows are complete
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
    uint4 vw[4];
    uint8_t vsc[8];
    bool vvalid = false;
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
        vvalid = blk * kPage + tid < kv_len;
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
                        // Scale bytes of k-steps 2p and 2p + 1 converted together; this k-step's half broadcast.
                        uint32_t const sh2 = e4m3x2_to_f16x2(static_cast<uint16_t>(scw >> (16 * ((ks >> 1) & 1))));
                        __half2 const sc2 = *reinterpret_cast<__half2 const*>(&sh2);
                        __half2 const scale = (ks & 1) ? __high2half2(sc2) : __low2half2(sc2);
                        uint32_t const r0 = e2m1x2_to_f16x2(kw[j][2 * ks] >> q4);
                        uint32_t const r1 = e2m1x2_to_f16x2(kw[j][2 * ks + 1] >> q4);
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
        if (warp == 0 && g == 0)
        {
#pragma unroll
            for (int e = 0; e < 2; ++e)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
                {
                    uint32_t const owner = (2 * qd + e) * 2 + hf;
                    st_async_f32(map_cluster(&s.recv_lse[rank], owner), lse[e], map_cluster(&s.recv_l[0], owner));
                }
        }
    }
    // This owner's 16 x (64 + 1) words have landed (acquire at cluster scope). A peer may exit before every
    // owner merged: all of its incoming words completed on its own mbarrier first.
    merge_bar_wait(smem_u32(&s.recv_l[0]));

    // CTA `rank` merges head rank / 2, dims (rank % 2) * 64 + dl; thread = (chunk half, dl).
    int const h = static_cast<int>(rank) >> 1;
    int const dh = static_cast<int>(rank) & 1;
    int const dl = tid & (kHalfDim - 1);
    int const hc = tid >> 6;
    float o = 0.F;
    {
        // Lane c % 16 of each warp computes chunk c's weight once: the same maximum (in order), exponential, sum (in
        // order, from 0) and division every thread would otherwise compute for all 16 chunks. The warp's half hc is
        // uniform (warps 0-1: chunks 0-7, warps 2-3: chunks 8-15); its threads take the 8 weights by shuffle and
        // accumulate the products in the same order.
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
    // Kernel attributes are set once per device, on its first launch (outside CUDA-graph capture: warmup runs every
    // variant eagerly first); a failed setup is retried on the next launch.
    constexpr int kMaxDevices = 64;
    static bool configured[kMaxDevices] = {};
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess)
    {
        return err;
    }
    if (device >= kMaxDevices || !configured[device])
    {
        err = configure<LINEAR, MXFP8, PREWAIT>();
        if (err != cudaSuccess)
        {
            return err;
        }
        if (device < kMaxDevices)
        {
            configured[device] = true;
        }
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

} // namespace

cudaError_t launchSparseDecodeLc8(SparseDecodeLc8Params const& prm, int numTokens, bool linear, bool mxfp8,
    bool prewait, bool pdl, cudaStream_t stream)
{
    if (linear)
    {
        return mxfp8 ? launchPrewait<true, true>(prm, numTokens, prewait, pdl, stream)
                     : launchPrewait<true, false>(prm, numTokens, prewait, pdl, stream);
    }
    return mxfp8 ? launchPrewait<false, true>(prm, numTokens, prewait, pdl, stream)
                 : launchPrewait<false, false>(prm, numTokens, prewait, pdl, stream);
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
