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

// Exact radix select of the CSA2 indexer tail, ported from cz-inference-engine 04989526
// (recipes/deepseek_v41/kernels/index_select.cu, served as dsv41.index_select "cuda": version 3, coarse pick,
// plain shared atomics, 512 / 1024 threads, 2-CTA clusters for decode rows wider than 16384 columns).
//
// Per row: keys = ATen's radix map of the BF16 bits (x ^ (sign ? 0xFFFF : 0x8000), NaN -> 0xFFFF), columns
// >= lens take -inf's key 0x007F. T = the k-th largest key; the selected set is every key > T plus the first
// `need` (lowest-index) keys == T, written in ascending column order.
//   load + pass 1: the CTA's slice of the row -> radix keys in shared memory, histogram of key bits [15:5]
//   pick         : 64 coarse bins of 32, then the fine bin, by every warp on its own
//   pass 2       : histogram of key bits [4:0] among keys whose bits [15:5] are T's (32 bins)
//   emit         : per-thread contiguous runs, one block scan, ascending positions.
// A row is split over a cluster of CL CTAs; histograms and per-CTA counts are combined through distributed
// shared memory. Slices wider than the shared-memory budget run the global re-read kernel ("v1").
//
// Changes from czie (output contract of TensorRT-LLM's CSA2 finalize_selection_):
//   - int32 output with a row stride (czie: int64 contiguous); no boolean candidate mask input (the caller
//     writes -inf scores instead; -inf and the masked key are the same key 0x007F, so the selection is the same);
//   - optional positions map: the emitted value of column j is positions[row][j] (published candidates);
//   - selected -inf entries (T == 0x007F: fewer than k finite scores) are written as -1 after all finite
//     selections (czie wrote -1 in column order only for columns >= lens).
// The selected set is czie's bit for bit. Integer-only arithmetic: no fast-math dependence.

#include "deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/dsv41IndexSelect.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <atomic>
#include <cstdint>
#include <cuda_runtime.h>

// Thread-block clusters, distributed shared memory and griddepcontrol: sm_90 and newer (the target builds 120f).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define DSV41_ISEL_ENABLED 1
#else
#define DSV41_ISEL_ENABLED 0
#endif

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

namespace
{

using Params = Dsv41IndexSelectParams;

constexpr int kHB = 2048;           // bins over key bits [15:5]
constexpr int kLB = 32;             // bins over key bits [4:0]
constexpr uint32_t kNegKey = 0x007Fu;
constexpr int kV1Threads = 512;
constexpr int kV1Warps = kV1Threads / 32;
constexpr int kV1Per = kHB / kV1Threads; // bins per thread (descending order)
constexpr int kV1Items = 8;              // elements per lane per emit tile
constexpr int kV1Tile = kV1Threads * kV1Items;

__device__ __forceinline__ uint32_t radixKey(uint32_t v)
{
    uint32_t const key = (v & 0x8000u) ? (v ^ 0xFFFFu) : (v ^ 0x8000u);
    return ((v & 0x7FFFu) > 0x7F80u) ? 0xFFFFu : key;
}

__device__ __forceinline__ int64_t rowLen(Params const& p, int64_t row)
{
    return p.lens != nullptr ? p.lens[row * p.lensStride] : static_cast<int64_t>(p.c);
}

__device__ __forceinline__ int32_t emitValue(Params const& p, int64_t row, int col)
{
    if (p.positions == nullptr)
    {
        return col;
    }
    int64_t prow = static_cast<int64_t>(p.posRow0) + row;
    if (prow > static_cast<int64_t>(p.posRows) - 1)
    {
        prow = static_cast<int64_t>(p.posRows) - 1;
    }
    return p.positions[prow * p.posStride + col];
}

__device__ __forceinline__ void clusterBarrier()
{
#if DSV41_ISEL_ENABLED
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void clusterArrive()
{
#if DSV41_ISEL_ENABLED
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void clusterWait()
{
#if DSV41_ISEL_ENABLED
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}

template <int CL>
__device__ __forceinline__ int clusterRank()
{
    int rank = 0;
#if DSV41_ISEL_ENABLED
    if constexpr (CL > 1)
    {
        unsigned n, r;
        asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(n));
        asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
        if (n != static_cast<unsigned>(CL))
        {
            __trap(); // launched without the cluster this split needs
        }
        rank = static_cast<int>(r);
    }
#endif
    return rank;
}

// generic address of the same shared-memory object in cluster CTA `rank`
template <typename T>
__device__ __forceinline__ T const* remote(T const* p, unsigned rank)
{
    uint64_t r = 0;
#if DSV41_ISEL_ENABLED
    asm volatile("mapa.u64 %0, %1, %2;" : "=l"(r) : "l"(p), "r"(rank));
#endif
    return reinterpret_cast<T const*>(r);
}

// value of int `p` (this CTA's shared memory) in cluster CTA `rank`
__device__ __forceinline__ int ldCluster(int const* p, unsigned rank)
{
    int v = 0;
#if DSV41_ISEL_ENABLED
    uint32_t const a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    uint32_t ra;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(rank));
    asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v) : "r"(ra));
#endif
    return v;
}

template <int CL>
__device__ __forceinline__ void csync()
{
    if constexpr (CL > 1)
    {
        clusterBarrier();
    }
    else
    {
        __syncthreads();
    }
}

// inclusive scan of v over the block's threads in thread order; ws: >= kV1Warps ints of smem
__device__ __forceinline__ int blockInclScanV1(int v, int* ws)
{
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        int const u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o)
        {
            v += u;
        }
    }
    if (lane == 31)
    {
        ws[warp] = v;
    }
    __syncthreads();
    if (warp == 0)
    {
        int t = lane < kV1Warps ? ws[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            int const u = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o)
            {
                t += u;
            }
        }
        if (lane < kV1Warps)
        {
            ws[lane] = t;
        }
    }
    __syncthreads();
    int const r = v + (warp > 0 ? ws[warp - 1] : 0);
    __syncthreads();
    return r;
}

__device__ __forceinline__ int blockSumV1(int v, int* ws)
{
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    if (lane == 0)
    {
        ws[warp] = v;
    }
    __syncthreads();
    int t = 0;
#pragma unroll
    for (int w = 0; w < kV1Warps; ++w)
    {
        t += ws[w];
    }
    __syncthreads();
    return t;
}

// ---- v1: keys re-read from global memory in every pass (slices beyond the shared-memory budget).
template <int CL>
__global__ void __launch_bounds__(kV1Threads) dsv41IndexSelectV1Kernel(Params p, int per)
{
#if DSV41_ISEL_ENABLED
    __shared__ int h1[kHB];
    __shared__ int h2[kLB];
    __shared__ int ws[2 * kV1Warps];
    __shared__ int bc[2];   // hb, g1 (count above hb's bin)
    __shared__ int mine[2]; // this CTA's (#key > T, #key == T), read by later ranks
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const rank = clusterRank<CL>();
    int64_t const row = blockIdx.y;
    int const c = p.c, k = p.k;
    int64_t const ln = rowLen(p, row);
    uint16_t const* srow = p.score + row * p.scoreStride;
    int const lo = min(c, rank * per), hi = min(c, lo + per);
    int const n = hi - lo;

    for (int b = tid; b < kHB; b += kV1Threads)
    {
        h1[b] = 0;
    }
    if (tid < kLB)
    {
        h2[tid] = 0;
    }
    __syncthreads();
    auto keyOf = [&](int jl) -> uint32_t
    {
        int const j = lo + jl;
        return j < ln ? radixKey(srow[j]) : kNegKey;
    };

    // ---- pass 1: bits [15:5]; -inf keys counted per warp (heavy ties: masked tails)
    {
        int neg = 0;
#pragma unroll 8
        for (int j = tid; j < n; j += kV1Threads)
        {
            uint32_t const key = keyOf(j);
            if (key == kNegKey)
            {
                ++neg;
            }
            else
            {
                atomicAdd(&h1[key >> 5], 1);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            neg += __shfl_xor_sync(0xffffffffu, neg, o);
        }
        if (lane == 0 && neg)
        {
            atomicAdd(&h1[kNegKey >> 5], neg);
        }
    }
    csync<CL>();
    // thread t owns bins kHB-1-(kV1Per*t+q), q < kV1Per (descending), summed over the cluster
    int loc[kV1Per], cnt[kV1Per];
    int s = 0;
#pragma unroll
    for (int q = 0; q < kV1Per; ++q)
    {
        int const b = kHB - 1 - (kV1Per * tid + q);
        loc[q] = h1[b];
        cnt[q] = loc[q];
    }
    if constexpr (CL > 1)
    {
#pragma unroll
        for (int q = 0; q < kV1Per; ++q)
        {
            cnt[q] = 0;
        }
#pragma unroll
        for (int r = 0; r < CL; ++r)
        {
            int const* rh = remote(h1, static_cast<unsigned>(r));
#pragma unroll
            for (int q = 0; q < kV1Per; ++q)
            {
                cnt[q] += rh[kHB - 1 - (kV1Per * tid + q)];
            }
        }
    }
#pragma unroll
    for (int q = 0; q < kV1Per; ++q)
    {
        s += cnt[q];
    }
    int const incl = blockInclScanV1(s, ws);
    int const excl = incl - s;
    if (excl < k && incl >= k)
    {
        int acc = excl;
#pragma unroll
        for (int q = 0; q < kV1Per; ++q)
        {
            if (acc + cnt[q] >= k)
            {
                bc[0] = kHB - 1 - (kV1Per * tid + q);
                bc[1] = acc;
                break;
            }
            acc += cnt[q];
        }
    }
    __syncthreads();
    int const hb = bc[0], g1 = bc[1];
    int part = 0;
#pragma unroll
    for (int q = 0; q < kV1Per; ++q)
    {
        part += (kHB - 1 - (kV1Per * tid + q)) > hb ? loc[q] : 0;
    }
    int const myGt1 = blockSumV1(part, ws);

    // ---- pass 2: bits [4:0] among keys with bits [15:5] == hb
    {
        int nneg = 0; // hb is -inf's bin: count those keys per warp too
#pragma unroll 8
        for (int j = tid; j < n; j += kV1Threads)
        {
            uint32_t const key = keyOf(j);
            if (static_cast<int>(key >> 5) == hb)
            {
                if (key == kNegKey)
                {
                    ++nneg;
                }
                else
                {
                    atomicAdd(&h2[key & 31u], 1);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            nneg += __shfl_xor_sync(0xffffffffu, nneg, o);
        }
        if (lane == 0 && nneg)
        {
            atomicAdd(&h2[kNegKey & 31u], nneg);
        }
    }
    csync<CL>();
    int T, need, baseGt = 0, baseEq = 0;
    {
        // every warp computes the same thing (no extra sync); lane l owns bin 31 - l
        int const b = kLB - 1 - lane;
        int const l2 = h2[b];
        int v = l2;
        if constexpr (CL > 1)
        {
            v = 0;
#pragma unroll
            for (int r = 0; r < CL; ++r)
            {
                v += remote(h2, static_cast<unsigned>(r))[b];
            }
        }
        int in2 = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            int const u = __shfl_up_sync(0xffffffffu, in2, o);
            if (lane >= o)
            {
                in2 += u;
            }
        }
        int const k2 = k - g1;
        unsigned const hit = __ballot_sync(0xffffffffu, in2 >= k2);
        int const L = __ffs(hit) - 1; // first lane (highest bin) reaching k2
        int const lb = kLB - 1 - L;
        int const g2 = __shfl_sync(0xffffffffu, in2 - v, L);
        T = (hb << 5) | lb;
        need = k - g1 - g2;
        int gt2 = lane < L ? l2 : 0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            gt2 += __shfl_xor_sync(0xffffffffu, gt2, o);
        }
        int const eqL = __shfl_sync(0xffffffffu, l2, L);
        if (CL > 1 && tid == 0)
        {
            mine[0] = myGt1 + gt2;
            mine[1] = eqL;
        }
    }
    if constexpr (CL > 1)
    {
        clusterBarrier();
        for (int r = 0; r < rank; ++r)
        {
            int const* o = remote(mine, static_cast<unsigned>(r));
            baseGt += o[0];
            baseEq += o[1];
        }
    }
    // T == -inf's key: fewer than k finite scores. The finite ones (key > T) take the leading positions in column
    // order; the selected -inf entries are the -1 tail [k - need, k).
    bool const negT = T == static_cast<int>(kNegKey);

    // ---- emit: warp w of a tile takes the contiguous run [t0 + 256 w, t0 + 256 (w + 1))
    int32_t* orow = p.out + row * p.outStride;
    unsigned const lt = (1u << lane) - 1u;
    int carryGt = baseGt, carryEq = baseEq;
    for (int t0 = 0; t0 < n; t0 += kV1Tile)
    {
        unsigned gtm[kV1Items], eqm[kV1Items];
        int wg = 0, we = 0;
        int const seg = t0 + warp * (32 * kV1Items);
#pragma unroll
        for (int i = 0; i < kV1Items; ++i)
        {
            int const j = seg + i * 32 + lane;
            bool const valid = j < n;
            int const key = valid ? static_cast<int>(keyOf(j)) : -1;
            gtm[i] = __ballot_sync(0xffffffffu, key > T);
            eqm[i] = __ballot_sync(0xffffffffu, key == T);
            wg += __popc(gtm[i]);
            we += __popc(eqm[i]);
        }
        if (lane == 0)
        {
            ws[warp] = wg;
            ws[kV1Warps + warp] = we;
        }
        __syncthreads();
        int pg = carryGt, pe = carryEq, tg = 0, te = 0;
#pragma unroll
        for (int w = 0; w < kV1Warps; ++w)
        {
            int const a = ws[w], e = ws[kV1Warps + w];
            if (w < warp)
            {
                pg += a;
                pe += e;
            }
            tg += a;
            te += e;
        }
        __syncthreads();
        if (wg | we)
        {
#pragma unroll
            for (int i = 0; i < kV1Items; ++i)
            {
                bool const isGt = (gtm[i] >> lane) & 1u, isEq = (eqm[i] >> lane) & 1u;
                int const eb = pe + __popc(eqm[i] & lt);
                int const col = lo + seg + i * 32 + lane;
                if (isGt)
                {
                    orow[pg + __popc(gtm[i] & lt) + (negT ? 0 : min(eb, need))] = emitValue(p, row, col);
                }
                else if (isEq && !negT && eb < need)
                {
                    orow[pg + __popc(gtm[i] & lt) + eb] = emitValue(p, row, col);
                }
                pg += __popc(gtm[i]);
                pe += __popc(eqm[i]);
            }
        }
        carryGt += tg;
        carryEq += te;
    }
    if (negT && rank == 0)
    {
        for (int i = k - need + tid; i < k; i += kV1Threads)
        {
            orow[i] = -1;
        }
    }
    if constexpr (CL > 1)
    {
        clusterBarrier(); // keep this CTA's smem alive for readers
    }
#endif
}

// ---- v3: shared-memory slice, coarse 64-bin pick, contiguous-run pass 2 and emit (czie branch 281).
// PDL (czie idea 641): every CTA zeroes its shared histograms, then griddepcontrol.wait (before the first global
// read of score / lens / positions and before any global write), then launch_dependents at once. Without the
// programmatic launch attribute the wait returns at once.
template <int CL, int NT, bool PDL>
__global__ void __launch_bounds__(NT) dsv41IndexSelectV3Kernel(Params p, int per)
{
#if DSV41_ISEL_ENABLED
    constexpr int W = NT / 32;
    constexpr int U = 4; // 16-B loads in flight per thread
    extern __shared__ __align__(16) uint16_t sk[];
    __shared__ int h1[kHB];
    __shared__ int h2[kLB];
    __shared__ int ws2[2 * W];
    __shared__ int hc[kHB / 32]; // sums of 32 bins
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const rank = clusterRank<CL>();
    if constexpr (PDL)
    {
        for (int b = tid; b < kHB; b += NT)
        {
            h1[b] = 0;
        }
        if (tid < kLB)
        {
            h2[tid] = 0;
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    int64_t const row = blockIdx.y;
    int const c = p.c, k = p.k;
    int64_t const ln = rowLen(p, row);
    uint16_t const* srow = p.score + row * p.scoreStride;
    int const lo = min(c, rank * per), hi = min(c, lo + per);
    int const n = hi - lo;

    if constexpr (!PDL)
    {
        for (int b = tid; b < kHB; b += NT)
        {
            h1[b] = 0;
        }
        if (tid < kLB)
        {
            h2[tid] = 0;
        }
    }

    uint16_t const* sp = srow + lo;
    bool const vec = (reinterpret_cast<uintptr_t>(sp) & 15) == 0;
    int const nv = vec ? (n >> 3) : 0;
    uint4 const* sv = reinterpret_cast<uint4 const*>(sp);
    uint4 x[U];
    auto fetch = [&](int v0)
    {
#pragma unroll
        for (int u = 0; u < U; ++u)
        {
            int const v = v0 + u * NT + tid;
            x[u] = v < nv ? __ldg(sv + v) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    if (nv > 0)
    {
        fetch(0); // first loads in flight across the init barrier
    }
    __syncthreads();

    // ---- load + pass 1
    int neg = 0;
    auto add = [&](uint32_t key, bool valid)
    {
        if (valid)
        {
            if (key == kNegKey)
            {
                ++neg;
            }
            else
            {
                atomicAdd(&h1[key >> 5], 1);
            }
        }
    };
    for (int v0 = 0; v0 < nv; v0 += NT * U) // block-uniform trip count
    {
        uint4 xc[U];
#pragma unroll
        for (int u = 0; u < U; ++u)
        {
            xc[u] = x[u];
        }
        if (v0 + NT * U < nv)
        {
            fetch(v0 + NT * U);
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
        {
            int const v = v0 + u * NT + tid;
            bool const valid = v < nv;
            uint32_t const w[4] = {xc[u].x, xc[u].y, xc[u].z, xc[u].w};
            uint32_t o[4];
            int const j0 = lo + v * 8;
#pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                uint32_t a = radixKey(w[q] & 0xFFFFu), b = radixKey(w[q] >> 16);
                int const ja = j0 + 2 * q;
                a = ja < ln ? a : kNegKey;
                b = ja + 1 < ln ? b : kNegKey;
                o[q] = a | (b << 16);
                add(a, valid);
                add(b, valid);
            }
            if (valid)
            {
                reinterpret_cast<uint4*>(sk)[v] = make_uint4(o[0], o[1], o[2], o[3]);
            }
        }
    }
    {
        int const done = nv << 3;
        for (int j0 = done; j0 < n; j0 += NT) // block-uniform (scalar tail / unaligned rows)
        {
            int const j = j0 + tid;
            bool const valid = j < n;
            uint32_t key = 0u;
            if (valid)
            {
                key = lo + j < ln ? radixKey(srow[lo + j]) : kNegKey;
                sk[j] = static_cast<uint16_t>(key);
            }
            add(key, valid);
        }
        int const pad = ((n + 7) & ~7);
        if (tid < 8 && n + tid < pad)
        {
            sk[n + tid] = 0;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        neg += __shfl_xor_sync(0xffffffffu, neg, o);
    }
    if (lane == 0 && neg)
    {
        atomicAdd(&h1[kNegKey >> 5], neg);
    }
    int hb, g1, preGt1 = 0; // preGt1: lower ranks' keys in bins above hb
    {
        // 64 coarse bins of 32 (smem), then every warp picks hb on its own (no broadcast barrier):
        // coarse level over the cluster's 64 sums, fine level over the 32 bins of the chosen one.
        __syncthreads();
        for (int cb = warp; cb < kHB / 32; cb += W)
        {
            int v = h1[cb * 32 + lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                v += __shfl_xor_sync(0xffffffffu, v, o);
            }
            if (lane == 0)
            {
                hc[cb] = v;
            }
        }
        csync<CL>();
        int const ia = 63 - 2 * lane, ib = 62 - 2 * lane; // lane l: coarse bins 63-2l, 62-2l (descending)
        int ca = hc[ia], cbv = hc[ib], pa = 0, pb = 0;
        if constexpr (CL > 1)
        {
            int xa[CL], xb[CL];
#pragma unroll
            for (int r = 0; r < CL; ++r)
            {
                if (r == rank)
                {
                    continue;
                }
                xa[r] = ldCluster(&hc[ia], static_cast<unsigned>(r));
                xb[r] = ldCluster(&hc[ib], static_cast<unsigned>(r));
            }
#pragma unroll
            for (int r = 0; r < CL; ++r)
            {
                if (r == rank)
                {
                    continue;
                }
                ca += xa[r];
                cbv += xb[r];
                if (r < rank)
                {
                    pa += xa[r];
                    pb += xb[r];
                }
            }
        }
        int const s2 = ca + cbv;
        int inc = s2;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            int const u = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o)
            {
                inc += u;
            }
        }
        int const L = __ffs(__ballot_sync(0xffffffffu, inc >= k)) - 1;
        int const exL = __shfl_sync(0xffffffffu, inc - s2, L), aL = __shfl_sync(0xffffffffu, ca, L);
        bool const first = exL + aL >= k;
        int const C = first ? 63 - 2 * L : 62 - 2 * L;
        int const above = first ? exL : exL + aL;
        if constexpr (CL > 1)
        {
            int pp = lane < L ? pa + pb : 0;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                pp += __shfl_xor_sync(0xffffffffu, pp, o);
            }
            preGt1 = pp + (first ? 0 : __shfl_sync(0xffffffffu, pa, L));
        }
        int const fb = C * 32 + 31 - lane; // lane l: bin C*32 + 31 - l (descending)
        int v = h1[fb], pv = 0;
        if constexpr (CL > 1)
        {
            int xv[CL];
#pragma unroll
            for (int r = 0; r < CL; ++r)
            {
                if (r != rank)
                {
                    xv[r] = ldCluster(&h1[fb], static_cast<unsigned>(r));
                }
            }
#pragma unroll
            for (int r = 0; r < CL; ++r)
            {
                if (r == rank)
                {
                    continue;
                }
                v += xv[r];
                if (r < rank)
                {
                    pv += xv[r];
                }
            }
        }
        int in2 = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            int const u = __shfl_up_sync(0xffffffffu, in2, o);
            if (lane >= o)
            {
                in2 += u;
            }
        }
        int const L2 = __ffs(__ballot_sync(0xffffffffu, above + in2 >= k)) - 1;
        hb = C * 32 + 31 - L2;
        g1 = above + __shfl_sync(0xffffffffu, in2 - v, L2);
        if constexpr (CL > 1)
        {
            int pq = lane < L2 ? pv : 0;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                pq += __shfl_xor_sync(0xffffffffu, pq, o);
            }
            preGt1 += pq;
        }
        (void) pa;
        (void) pb;
        (void) pv;
    }
    (void) preGt1;

    // ---- pass 2 over this thread's contiguous run
    int const R = (((n + NT - 1) / NT) + 7) & ~7;
    int const jr = tid * R;
    int const je = min(n, jr + R);
    uint4 const* sk4 = reinterpret_cast<uint4 const*>(sk);
    {
        int nneg = 0;
        for (int j = jr; j < je; j += 8)
        {
            uint4 const v = sk4[j >> 3];
            uint32_t const w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int e = 0; e < 8; ++e)
            {
                uint32_t const key = (w[e >> 1] >> ((e & 1) * 16)) & 0xFFFFu;
                if (j + e < je && static_cast<int>(key >> 5) == hb)
                {
                    if (key == kNegKey)
                    {
                        ++nneg;
                    }
                    else
                    {
                        atomicAdd(&h2[key & 31u], 1);
                    }
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            nneg += __shfl_xor_sync(0xffffffffu, nneg, o);
        }
        if (lane == 0 && nneg)
        {
            atomicAdd(&h2[kNegKey & 31u], nneg);
        }
    }
    csync<CL>();

    // ---- T, need and this CTA's bases (every warp the same; lane l owns bin 31 - l)
    int T, need, baseGt = 0, baseEq = 0;
    {
        int const b = kLB - 1 - lane;
        int v = h2[b], pre = 0;
        if constexpr (CL > 1)
        {
            int x2[CL];
#pragma unroll
            for (int r = 0; r < CL; ++r)
            {
                if (r != rank)
                {
                    x2[r] = ldCluster(&h2[b], static_cast<unsigned>(r));
                }
            }
#pragma unroll
            for (int r = 0; r < CL; ++r)
            {
                if (r == rank)
                {
                    continue;
                }
                v += x2[r];
                if (r < rank)
                {
                    pre += x2[r];
                }
            }
        }
        int in2 = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            int const u = __shfl_up_sync(0xffffffffu, in2, o);
            if (lane >= o)
            {
                in2 += u;
            }
        }
        int const k2 = k - g1;
        unsigned const hit = __ballot_sync(0xffffffffu, in2 >= k2);
        int const L = __ffs(hit) - 1;
        int const lb = kLB - 1 - L;
        int const g2 = __shfl_sync(0xffffffffu, in2 - v, L);
        T = (hb << 5) | lb;
        need = k - g1 - g2;
        if constexpr (CL > 1)
        {
            int gp = lane < L ? pre : 0;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                gp += __shfl_xor_sync(0xffffffffu, gp, o);
            }
            baseEq = __shfl_sync(0xffffffffu, pre, L);
            baseGt = preGt1 + gp;
            clusterArrive(); // done reading the cluster's smem; wait at exit
        }
        (void) pre;
    }
    bool const negT = T == static_cast<int>(kNegKey);

    // ---- emit: count over the run, one block scan, write
    int gt = 0, eq = 0;
    for (int j = jr; j < je; j += 8)
    {
        uint4 const v = sk4[j >> 3];
        uint32_t const w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 8; ++e)
        {
            int const key = static_cast<int>((w[e >> 1] >> ((e & 1) * 16)) & 0xFFFFu);
            bool const ok = j + e < je;
            gt += (ok && key > T) ? 1 : 0;
            eq += (ok && key == T) ? 1 : 0;
        }
    }
    int pg, pe;
    {
        int ig = gt, ie = eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            int const ug = __shfl_up_sync(0xffffffffu, ig, o), ue = __shfl_up_sync(0xffffffffu, ie, o);
            if (lane >= o)
            {
                ig += ug;
                ie += ue;
            }
        }
        if (lane == 31)
        {
            ws2[warp] = ig;
            ws2[W + warp] = ie;
        }
        __syncthreads();
        int ag = 0, ae = 0;
#pragma unroll
        for (int w = 0; w < W; ++w)
        {
            if (w < warp)
            {
                ag += ws2[w];
                ae += ws2[W + w];
            }
        }
        pg = baseGt + ag + ig - gt;
        pe = baseEq + ae + ie - eq;
    }
    int32_t* orow = p.out + row * p.outStride;
    if (gt > 0 || (!negT && eq > 0 && pe < need))
    {
        for (int j = jr; j < je; j += 8)
        {
            uint4 const v = sk4[j >> 3];
            uint32_t const w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int e = 0; e < 8; ++e)
            {
                int const key = static_cast<int>((w[e >> 1] >> ((e & 1) * 16)) & 0xFFFFu);
                if (j + e < je)
                {
                    int const col = lo + j + e;
                    if (key > T)
                    {
                        orow[negT ? pg : pg + min(pe, need)] = emitValue(p, row, col);
                        ++pg;
                    }
                    else if (key == T)
                    {
                        if (!negT && pe < need)
                        {
                            orow[pg + pe] = emitValue(p, row, col);
                        }
                        ++pe;
                    }
                }
            }
        }
    }
    if (negT && rank == 0)
    {
        for (int i = k - need + tid; i < k; i += NT)
        {
            orow[i] = -1;
        }
    }
    if constexpr (CL > 1)
    {
        clusterWait();
    }
#endif
}

using KernelFn = void (*)(Params, int);

// One cudaFuncSetAttribute per kernel instance and device (bit d of `configured`).
void configureSmem(KernelFn kernel, std::atomic<uint64_t>& configured)
{
    int device = 0;
    TLLM_CUDA_CHECK(cudaGetDevice(&device));
    uint64_t const bit = device < 64 ? (uint64_t{1} << device) : 0;
    if (bit != 0 && (configured.load(std::memory_order_acquire) & bit) != 0)
    {
        return;
    }
    TLLM_CUDA_CHECK(cudaFuncSetAttribute(
        reinterpret_cast<void const*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, kDsv41IndexSelectSmemMax));
    configured.fetch_or(bit, std::memory_order_acq_rel);
}

void launch(KernelFn kernel, Params const& p, int per, int cluster, int threads, int smem, bool pdlAttr,
    cudaStream_t stream)
{
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(cluster, p.m, 1);
    cfg.blockDim = dim3(threads, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    int na = 0;
    if (cluster > 1)
    {
        attr[na].id = cudaLaunchAttributeClusterDimension;
        attr[na].val.clusterDim.x = cluster;
        attr[na].val.clusterDim.y = 1;
        attr[na].val.clusterDim.z = 1;
        ++na;
    }
    if (pdlAttr)
    {
        attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
    }
    cfg.attrs = attr;
    cfg.numAttrs = na;
    cudaError_t const err = cudaLaunchKernelEx(&cfg, kernel, p, per);
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TLLM_CUDA_CHECK(err);
    }
}

template <int CL, int NT, bool PDL>
void launchV3(Params const& p, int per, bool pdlAttr, cudaStream_t stream)
{
    static std::atomic<uint64_t> configured{0};
    KernelFn const kernel = dsv41IndexSelectV3Kernel<CL, NT, PDL>;
    configureSmem(kernel, configured);
    launch(kernel, p, per, CL, NT, ((per * 2 + 15) / 16) * 16, PDL && pdlAttr, stream);
}

template <int CL>
void launchV1(Params const& p, int per, cudaStream_t stream)
{
    launch(dsv41IndexSelectV1Kernel<CL>, p, per, CL, kV1Threads, 0, false, stream);
}

template <int CL>
void dispatch(Params const& p, int per, bool smem, int threads, bool pdl, cudaStream_t stream)
{
    if (!smem)
    {
        launchV1<CL>(p, per, stream);
    }
    else if (threads == 1024)
    {
        launchV3<CL, 1024, false>(p, per, false, stream);
    }
    else if (pdl)
    {
        launchV3<CL, 512, true>(p, per, true, stream);
    }
    else
    {
        launchV3<CL, 512, false>(p, per, false, stream);
    }
}

} // namespace

bool isDsv41IndexSelectSupported(int32_t cluster, int32_t threads)
{
    return (cluster == 1 || cluster == 2 || cluster == 4 || cluster == 8) && (threads == 512 || threads == 1024);
}

void invokeDsv41IndexSelect(
    Dsv41IndexSelectParams const& params, int32_t cluster, int32_t threads, bool pdl, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isDsv41IndexSelectSupported(cluster, threads),
        "dsv41_index_select: unsupported cluster %d / threads %d", cluster, threads);
    TLLM_CHECK_WITH_INFO(params.m >= 0 && params.m < 65536 && params.c < (1 << 30) && params.k > 0
            && params.k <= params.c,
        "dsv41_index_select: unsupported shape m=%d c=%d k=%d", params.m, params.c, params.k);
    TLLM_CHECK_WITH_INFO(params.positions == nullptr || params.posRows > 0, "dsv41_index_select: empty positions");
    if (params.m == 0)
    {
        return;
    }
    // slice per CTA, a multiple of 8 columns (16-byte aligned starts when the row is)
    int64_t const per64 = ((static_cast<int64_t>(params.c) + cluster - 1) / cluster + 7) / 8 * 8;
    int const per = static_cast<int>(per64);
    bool const smem = per64 * 2 <= kDsv41IndexSelectSmemMax;
    switch (cluster)
    {
    case 1: dispatch<1>(params, per, smem, threads, pdl, stream); break;
    case 2: dispatch<2>(params, per, smem, threads, pdl, stream); break;
    case 4: dispatch<4>(params, per, smem, threads, pdl, stream); break;
    default: dispatch<8>(params, per, smem, threads, pdl, stream); break;
    }
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
