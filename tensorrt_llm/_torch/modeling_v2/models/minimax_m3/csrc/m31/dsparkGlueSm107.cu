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

// DSPARK_GLUE_CPP: C++ / CUDA replacements of two DSpark drafter Triton kernels (see dsparkGlueSm107.h for the exact
// contracts). The kernel bodies are the ones gated in SpecTail's DGLUE oracle / MB (bitwise vs the
// Triton kernels on every output; _advance 15.9 -> 7.1 us at the in-model block-table width).
// ADV_PAR (advance-only + read-view copy; median -0.93 us vs the Triton pair), ADV_ONE (the two in one launch)
// and the drafter block's q / k RMSNorm + RoPE (+ paged K / V append) (VAR 1 / pre 0 / PDL / 4 warps),
// both bitwise vs the Triton kernels they replace on R1; the Triton kernels are deleted.

#include "minimax_m3/csrc/m31/dsparkGlueSm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <cstdlib>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

namespace
{

constexpr int kAdvThreads = 1024;
constexpr int kAdvUnroll = 8;
constexpr int kIdxThreads = 256;

template <typename NaccT>
__global__ void __launch_bounds__(kAdvThreads) dsparkAdvanceKernel(int64_t const* __restrict__ slots,
    int64_t const* __restrict__ rows, NaccT const* __restrict__ nacc, int64_t* __restrict__ ctxLen,
    int64_t const* __restrict__ counts, int64_t const* __restrict__ basePages, int32_t const* __restrict__ tables,
    int32_t* __restrict__ readView, int64_t* __restrict__ out, int64_t width, int64_t tablesStride, int64_t readStride,
    int64_t maxCtx, int64_t dummySlot, int64_t page, int64_t blockSize)
{
    __shared__ int64_t sRebase;
    __shared__ int64_t sRow;
    int64_t const r = blockIdx.x;
    if (threadIdx.x == 0)
    {
        int64_t const slot = slots[r];
        int64_t const row = rows[r];
        bool const isDummy = slot == dummySlot;
        int64_t newLen = min(ctxLen[slot] + static_cast<int64_t>(nacc[r]), maxCtx);
        if (!isDummy)
        {
            ctxLen[slot] = newLen;
        }
        if (r == 0)
        {
            ctxLen[dummySlot] = 0;
        }
        newLen = isDummy ? 0 : newLen;
        int64_t const allocated = max(counts[row] * page - blockSize, int64_t{0});
        int64_t const numCtx = min(newLen, allocated);
        int64_t const base = basePages[slot];
        sRebase = min(base, numCtx / page);
        out[r] = max(numCtx - base * page, int64_t{0});
        sRow = row;
    }
    __syncthreads();
    int64_t const rebase = sRebase;
    int32_t const* src = tables + sRow * tablesStride;
    int32_t* dst = readView + sRow * readStride;
    int64_t const last = width - 1;
    int64_t j = threadIdx.x;
    for (; j + (kAdvUnroll - 1) * kAdvThreads < width; j += kAdvUnroll * kAdvThreads)
    {
        int32_t v[kAdvUnroll];
#pragma unroll
        for (int u = 0; u < kAdvUnroll; ++u)
        {
            v[u] = __ldg(src + min(j + u * kAdvThreads + rebase, last));
        }
#pragma unroll
        for (int u = 0; u < kAdvUnroll; ++u)
        {
            dst[j + u * kAdvThreads] = v[u];
        }
    }
    for (; j < width; j += kAdvThreads)
    {
        dst[j] = __ldg(src + min(j + rebase, last));
    }
}

template <typename CtxT, typename BidT, typename QT>
__global__ void __launch_bounds__(kIdxThreads) dsparkIndicesKernel(CtxT const* __restrict__ numCtx,
    BidT const* __restrict__ batchIdx, QT const* __restrict__ qpos, int64_t q0, int64_t q1,
    int32_t* __restrict__ seqlens, int32_t* __restrict__ batchOut, int32_t* __restrict__ after,
    int32_t* __restrict__ indptr, int32_t* __restrict__ last, int32_t* __restrict__ append, int32_t* __restrict__ qflat,
    int32_t B, int32_t block, int32_t pagesPerSlot, int32_t pageSize)
{
    for (int32_t b = threadIdx.x; b <= B; b += blockDim.x)
    {
        indptr[b] = b * pagesPerSlot;
        if (b < B)
        {
            int32_t const s = static_cast<int32_t>(numCtx[b]);
            seqlens[b] = s;
            batchOut[b] = static_cast<int32_t>(batchIdx[b]);
            int32_t const a = s + block;
            after[b] = a;
            int32_t m = (a - 1) % pageSize;
            m = m < 0 ? m + pageSize : m; // torch's floored modulo for a positive divisor
            last[b] = m + 1;
        }
    }
    for (int32_t t = threadIdx.x; t < B * block; t += blockDim.x)
    {
        int32_t const rb = t / block;
        int32_t const j = t - rb * block;
        append[t] = static_cast<int32_t>(numCtx[rb]) + j;
        qflat[t] = static_cast<int32_t>(qpos[rb * q0 + j * q1]);
    }
}

template <typename CtxT, typename BidT>
void launchIndices(CtxT const* numCtx, BidT const* batchIdx, void const* qpos, bool qposIs64, int64_t q0, int64_t q1,
    int32_t* seqlens, int32_t* batchOut, int32_t* after, int32_t* indptr, int32_t* last, int32_t* append,
    int32_t* qflat, int32_t B, int32_t block, int32_t pagesPerSlot, int32_t pageSize, cudaStream_t stream)
{
    if (qposIs64)
    {
        dsparkIndicesKernel<CtxT, BidT, int64_t><<<1, kIdxThreads, 0, stream>>>(numCtx, batchIdx,
            static_cast<int64_t const*>(qpos), q0, q1, seqlens, batchOut, after, indptr, last, append, qflat, B, block,
            pagesPerSlot, pageSize);
    }
    else
    {
        dsparkIndicesKernel<CtxT, BidT, int32_t><<<1, kIdxThreads, 0, stream>>>(numCtx, batchIdx,
            static_cast<int32_t const*>(qpos), q0, q1, seqlens, batchOut, after, indptr, last, append, qflat, B, block,
            pagesPerSlot, pageSize);
    }
}

template <typename CtxT>
void launchIndicesBid(CtxT const* numCtx, void const* batchIdx, bool batchIdxIs64, void const* qpos, bool qposIs64,
    int64_t q0, int64_t q1, int32_t* seqlens, int32_t* batchOut, int32_t* after, int32_t* indptr, int32_t* last,
    int32_t* append, int32_t* qflat, int32_t B, int32_t block, int32_t pagesPerSlot, int32_t pageSize,
    cudaStream_t stream)
{
    if (batchIdxIs64)
    {
        launchIndices(numCtx, static_cast<int64_t const*>(batchIdx), qpos, qposIs64, q0, q1, seqlens, batchOut, after,
            indptr, last, append, qflat, B, block, pagesPerSlot, pageSize, stream);
    }
    else
    {
        launchIndices(numCtx, static_cast<int32_t const*>(batchIdx), qpos, qposIs64, q0, q1, seqlens, batchOut, after,
            indptr, last, append, qflat, B, block, pagesPerSlot, pageSize, stream);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// ADV_PAR: advance-only (one thread per request) + read-view copy (grid (n, column chunks)).
// ---------------------------------------------------------------------------------------------------------------------

constexpr int kParThreads = 128; // p1w4: 4 warps per CTA in both launches
constexpr int kParItems = 4;     // columns per thread in the copy launch
constexpr int kParCols = kParThreads * kParItems;

__device__ __forceinline__ void pdlWaitThenRelease()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    // Wait for the predecessor grid (its writes visible), then release the dependents (they wait themselves).
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

cudaLaunchConfig_t pdlLaunchConfig(
    dim3 grid, dim3 block, bool enablePdl, cudaStream_t stream, cudaLaunchAttribute* attr)
{
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = enablePdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cfg;
}

template <typename NaccT>
__global__ void __launch_bounds__(kParThreads) dsparkAdvanceOnlyKernel(int64_t const* __restrict__ slots,
    int64_t const* __restrict__ rows, NaccT const* __restrict__ nacc, int64_t* ctxLen,
    int64_t const* __restrict__ counts, int64_t const* __restrict__ basePages, int64_t* __restrict__ out,
    int64_t* __restrict__ rebase, int64_t n, int64_t maxCtx, int64_t dummySlot, int64_t page, int64_t blockSize)
{
    pdlWaitThenRelease();
    int64_t const r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= n)
    {
        return;
    }
    int64_t const slot = slots[r];
    int64_t const row = rows[r];
    bool const isDummy = slot == dummySlot;
    int64_t newLen = min(ctxLen[slot] + static_cast<int64_t>(nacc[r]), maxCtx);
    if (!isDummy)
    {
        ctxLen[slot] = newLen;
    }
    if (r == 0)
    {
        ctxLen[dummySlot] = 0;
    }
    newLen = isDummy ? 0 : newLen;
    int64_t const allocated = max(counts[row] * page - blockSize, int64_t{0});
    int64_t const numCtx = min(newLen, allocated);
    int64_t const base = basePages[slot];
    rebase[r] = min(base, numCtx / page);
    out[r] = max(numCtx - base * page, int64_t{0});
}

__global__ void __launch_bounds__(kParThreads) dsparkReadViewKernel(int64_t const* __restrict__ rows,
    int64_t const* __restrict__ rebase, int32_t const* __restrict__ tables, int32_t* __restrict__ readView,
    int64_t width, int64_t tablesStride, int64_t readStride)
{
    pdlWaitThenRelease();
    int64_t const r = blockIdx.x;
    int64_t const c0 = static_cast<int64_t>(blockIdx.y) * kParCols;
    int64_t const c1 = min(c0 + kParCols, width);
    int64_t const row = rows[r];
    int64_t const rb = rebase[r];
    int64_t const last = width - 1;
    int32_t const* src = tables + row * tablesStride;
    int32_t* dst = readView + row * readStride;
    int32_t v[kParItems];
#pragma unroll
    for (int i = 0; i < kParItems; ++i)
    {
        int64_t const j = c0 + threadIdx.x + i * kParThreads;
        if (j < c1)
        {
            v[i] = src[min(j + rb, last)];
        }
    }
#pragma unroll
    for (int i = 0; i < kParItems; ++i)
    {
        int64_t const j = c0 + threadIdx.x + i * kParThreads;
        if (j < c1)
        {
            dst[j] = v[i];
        }
    }
}

// ADV_ONE: the advance and the read-view copy in one launch, grid (n, column chunks). Every CTA of a request computes
// the rebase from the request's context length as it was before the step; the last CTA of the request to have read it
// (an arrival count per request, left at zero for the next launch) stores the advanced length.
template <typename NaccT>
__global__ void __launch_bounds__(kParThreads) dsparkAdvanceOneKernel(int64_t const* __restrict__ slots,
    int64_t const* __restrict__ rows, NaccT const* __restrict__ nacc, int64_t* ctxLen,
    int64_t const* __restrict__ counts, int64_t const* __restrict__ basePages, int32_t const* __restrict__ tables,
    int32_t* __restrict__ readView, int64_t* __restrict__ out, int32_t* arrive, int64_t width, int64_t tablesStride,
    int64_t readStride, int64_t maxCtx, int64_t dummySlot, int64_t page, int64_t blockSize)
{
    __shared__ int64_t sRebase;
    __shared__ int64_t sRow;
    pdlWaitThenRelease();
    int64_t const r = blockIdx.x;
    if (threadIdx.x == 0)
    {
        int64_t const slot = slots[r];
        int64_t const row = rows[r];
        bool const isDummy = slot == dummySlot;
        int64_t const advanced = min(ctxLen[slot] + static_cast<int64_t>(nacc[r]), maxCtx);
        int64_t const newLen = isDummy ? 0 : advanced;
        int64_t const allocated = max(counts[row] * page - blockSize, int64_t{0});
        int64_t const numCtx = min(newLen, allocated);
        int64_t const base = basePages[slot];
        sRebase = min(base, numCtx / page);
        sRow = row;
        if (blockIdx.y == 0)
        {
            out[r] = max(numCtx - base * page, int64_t{0});
            if (r == 0)
            {
                ctxLen[dummySlot] = 0; // the dummy slot's length is never read back (its rows read 0)
            }
        }
        // The read of ctxLen[slot] above is complete before the arrival; the last arrival stores after every CTA
        // of the request has read.
        __threadfence();
        if (atomicAdd(arrive + r, 1) == static_cast<int32_t>(gridDim.y) - 1)
        {
            __threadfence();
            if (!isDummy)
            {
                ctxLen[slot] = advanced;
            }
            arrive[r] = 0;
        }
    }
    __syncthreads();
    int64_t const rb = sRebase;
    int64_t const c0 = static_cast<int64_t>(blockIdx.y) * kParCols;
    int64_t const c1 = min(c0 + kParCols, width);
    int64_t const last = width - 1;
    int32_t const* src = tables + sRow * tablesStride;
    int32_t* dst = readView + sRow * readStride;
    int32_t v[kParItems];
#pragma unroll
    for (int i = 0; i < kParItems; ++i)
    {
        int64_t const j = c0 + threadIdx.x + i * kParThreads;
        if (j < c1)
        {
            v[i] = src[min(j + rb, last)];
        }
    }
#pragma unroll
    for (int i = 0; i < kParItems; ++i)
    {
        int64_t const j = c0 + threadIdx.x + i * kParThreads;
        if (j < c1)
        {
            dst[j] = v[i];
        }
    }
}

// ADV_IDX: dsparkAdvanceOneKernel plus the drafter forward's index prelude (dsparkIndicesKernel) of the same requests.
// The first CTA of request r (blockIdx.y == 0), which stores out[r], also writes the prelude's per-request entries from
// that value and the request's row (the indices kernel reads both back from out / rows), and its first qblock threads
// the request's qblock append / query positions. Every expression is the two kernels' own.
template <typename NaccT, typename QT>
__global__ void __launch_bounds__(kParThreads) dsparkAdvanceOneIdxKernel(int64_t const* __restrict__ slots,
    int64_t const* __restrict__ rows, NaccT const* __restrict__ nacc, int64_t* ctxLen,
    int64_t const* __restrict__ counts, int64_t const* __restrict__ basePages, int32_t const* __restrict__ tables,
    int32_t* __restrict__ readView, int64_t* __restrict__ out, int32_t* arrive, int64_t width, int64_t tablesStride,
    int64_t readStride, int64_t maxCtx, int64_t dummySlot, int64_t page, int64_t blockSize, QT const* __restrict__ qpos,
    int64_t q0, int64_t q1, int32_t* __restrict__ seqlens, int32_t* __restrict__ batchOut, int32_t* __restrict__ after,
    int32_t* __restrict__ indptr, int32_t* __restrict__ lastLen, int32_t* __restrict__ append,
    int32_t* __restrict__ qflat, int32_t qblock, int32_t pagesPerSlot, int32_t pageSize)
{
    __shared__ int64_t sRebase;
    __shared__ int64_t sRow;
    __shared__ int32_t sSeq;
    pdlWaitThenRelease();
    int64_t const r = blockIdx.x;
    if (threadIdx.x == 0)
    {
        int64_t const slot = slots[r];
        int64_t const row = rows[r];
        bool const isDummy = slot == dummySlot;
        int64_t const advanced = min(ctxLen[slot] + static_cast<int64_t>(nacc[r]), maxCtx);
        int64_t const newLen = isDummy ? 0 : advanced;
        int64_t const allocated = max(counts[row] * page - blockSize, int64_t{0});
        int64_t const numCtx = min(newLen, allocated);
        int64_t const base = basePages[slot];
        sRebase = min(base, numCtx / page);
        sRow = row;
        if (blockIdx.y == 0)
        {
            int64_t const numOut = max(numCtx - base * page, int64_t{0});
            out[r] = numOut;
            if (r == 0)
            {
                ctxLen[dummySlot] = 0; // the dummy slot's length is never read back (its rows read 0)
            }
            // dsparkIndicesKernel's per-request lines for b = r, from the value just stored and the request's row.
            int32_t const b = static_cast<int32_t>(r);
            int32_t const s = static_cast<int32_t>(numOut);
            indptr[b] = b * pagesPerSlot;
            if (r == 0)
            {
                int32_t const B = static_cast<int32_t>(gridDim.x);
                indptr[B] = B * pagesPerSlot;
            }
            seqlens[b] = s;
            batchOut[b] = static_cast<int32_t>(row);
            int32_t const a = s + qblock;
            after[b] = a;
            int32_t m = (a - 1) % pageSize;
            m = m < 0 ? m + pageSize : m; // torch's floored modulo for a positive divisor
            lastLen[b] = m + 1;
            sSeq = s;
        }
        // The read of ctxLen[slot] above is complete before the arrival; the last arrival stores after every CTA
        // of the request has read.
        __threadfence();
        if (atomicAdd(arrive + r, 1) == static_cast<int32_t>(gridDim.y) - 1)
        {
            __threadfence();
            if (!isDummy)
            {
                ctxLen[slot] = advanced;
            }
            arrive[r] = 0;
        }
    }
    __syncthreads();
    if (blockIdx.y == 0)
    {
        int32_t const rb = static_cast<int32_t>(r);
        for (int32_t j = threadIdx.x; j < qblock; j += kParThreads)
        {
            int32_t const t = rb * qblock + j;
            append[t] = sSeq + j;
            qflat[t] = static_cast<int32_t>(qpos[rb * q0 + j * q1]);
        }
    }
    int64_t const rb = sRebase;
    int64_t const c0 = static_cast<int64_t>(blockIdx.y) * kParCols;
    int64_t const c1 = min(c0 + kParCols, width);
    int64_t const last = width - 1;
    int32_t const* src = tables + sRow * tablesStride;
    int32_t* dst = readView + sRow * readStride;
    int32_t v[kParItems];
#pragma unroll
    for (int i = 0; i < kParItems; ++i)
    {
        int64_t const j = c0 + threadIdx.x + i * kParThreads;
        if (j < c1)
        {
            v[i] = src[min(j + rb, last)];
        }
    }
#pragma unroll
    for (int i = 0; i < kParItems; ++i)
    {
        int64_t const j = c0 + threadIdx.x + i * kParThreads;
        if (j < c1)
        {
            dst[j] = v[i];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// q / k RMSNorm + partial NeoX RoPE (+ paged HND K / V append). Every float op is inline PTX (nothing contracted or
// reordered), so the bits are the Triton kernel's (and flashinfer's) independent of the compile flags.
// ---------------------------------------------------------------------------------------------------------------------

constexpr int kQknrHeadDim = 128;
constexpr int kQknrWarps = 4;

__device__ __forceinline__ float qknrAdd(float a, float b)
{
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float qknrMul(float a, float b)
{
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float qknrFma(float a, float b, float c)
{
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float qknrRsqrt(float a)
{
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float qknrF(__nv_bfloat16 v)
{
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 qknrBf(float v)
{
    return __float2bfloat16_rn(v);
}

//! The per-lane arithmetic, shared by both load paths. e8: this lane's 8 contiguous elements for the sum of squares
//! (lanes 0..15); xe / we: the elements / weights at [d0, d0 + 4); xae / wae and xbe / wbe: the RoPE pair halves at
//! [i0, i0 + 4) and [half + i0, half + i0 + 4); cv / sv: cos / sin at the pair index. Writes the 4 outputs.
__device__ __forceinline__ void qknrLane(int lane, int d0, int half, bool roped, float eps, __nv_bfloat16 const* e8,
    __nv_bfloat16 const* xe, __nv_bfloat16 const* we, __nv_bfloat16 const* xae, __nv_bfloat16 const* xbe,
    __nv_bfloat16 const* wae, __nv_bfloat16 const* wbe, float const* cv, float const* sv, __nv_bfloat16* outv)
{
    // 16 partial sums (lanes 0..15), each of 8 contiguous squares, sequential from 0.
    float s = 0.f;
    if (lane < 16)
    {
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            float const x = qknrF(e8[j]);
            s = qknrAdd(s, qknrMul(x, x));
        }
    }
    // Pair tree: s8[k] = s[2k] + s[2k + 1] (lanes 2k), s4 (lanes 4k), s2 (lanes 8k), total (lane 0).
    float const s8 = qknrAdd(s, __shfl_down_sync(0xffffffffu, s, 1));
    float const s4 = qknrAdd(s8, __shfl_down_sync(0xffffffffu, s8, 2));
    float const s2 = qknrAdd(s4, __shfl_down_sync(0xffffffffu, s4, 4));
    float const total = __shfl_sync(0xffffffffu, qknrAdd(s2, __shfl_down_sync(0xffffffffu, s2, 8)), 0);
    float const rstd = qknrRsqrt(qknrAdd(qknrMul(total, 1.0f / kQknrHeadDim), eps));
#pragma unroll
    for (int e = 0; e < 4; ++e)
    {
        if (!roped)
        {
            outv[e] = qknrBf(qknrMul(qknrMul(qknrF(xe[e]), rstd), qknrF(we[e])));
        }
        else
        {
            float const x1 = qknrF(qknrBf(qknrMul(qknrMul(qknrF(xae[e]), rstd), qknrF(wae[e]))));
            float const x2 = qknrF(qknrBf(qknrMul(qknrMul(qknrF(xbe[e]), rstd), qknrF(wbe[e]))));
            outv[e] = d0 < half ? qknrBf(qknrFma(x1, cv[e], qknrMul(-x2, sv[e])))
                                : qknrBf(qknrFma(x2, cv[e], qknrMul(x1, sv[e])));
        }
    }
}

//! DRAFT_KV_FP8: 4 bf16 values -> 4 packed E4M3 bytes, round-to-nearest-even, saturating (scale 1.0).
__device__ __forceinline__ uint32_t qknrFp8x4(__nv_bfloat16 const* v)
{
    __nv_fp8x2_storage_t const lo = __nv_cvt_float2_to_fp8x2(
        make_float2(__bfloat162float(v[0]), __bfloat162float(v[1])), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t const hi = __nv_cvt_float2_to_fp8x2(
        make_float2(__bfloat162float(v[2]), __bfloat162float(v[3])), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

//! One warp per (row t, head h); lane l owns output elements [4 l, 4 l + 4). kVec: unconditional read-only vector
//! loads with lane-clamped in-bounds indices; else element loads (any alignment, same bits). Every load that does not
//! read the predecessor's output is issued before the PDL wait. The norm weights, the position's cos / sin row and (K
//! heads, with the append) the page-table chain batch_indices -> kv_indptr -> kv_indices are written before the step's
//! drafter layers run, so under PDL they overlap the qkv GEMM instead of following its rows; only the qkv row (and the
//! V column) is read after the wait.
template <bool kVec>
__global__ void __launch_bounds__(32 * kQknrWarps) dsparkQkNormRopePreWaitKernel(__nv_bfloat16 const* __restrict__ qkv,
    int64_t qkvStride, int32_t const* __restrict__ pos, float const* __restrict__ cs, int64_t csStride,
    __nv_bfloat16 const* __restrict__ wq, __nv_bfloat16 const* __restrict__ wk, __nv_bfloat16* __restrict__ qOut,
    __nv_bfloat16* __restrict__ kOut, float epsQ, float epsK, void* __restrict__ cacheRaw, int64_t cachePageStride,
    void const* bidx, void const* apos, void const* kvi, void const* kvp, int32_t idx64, int64_t vCol, int32_t T,
    int32_t HQ, int32_t HKV, int32_t half, int32_t ps, bool store, bool cacheFp8, uint8_t* __restrict__ qFp8Out)
{
    int const lane = threadIdx.x & 31;
    int64_t const prog = static_cast<int64_t>(blockIdx.x) * kQknrWarps + (threadIdx.x >> 5);
    int const H = HQ + HKV;
    if (prog >= static_cast<int64_t>(T) * H)
    {
        return;
    }
    int64_t const t = prog / H;
    int const h = static_cast<int>(prog % H);
    bool const isQ = h < HQ;
    __nv_bfloat16 const* base = qkv + t * qkvStride + static_cast<int64_t>(h) * kQknrHeadDim;
    __nv_bfloat16 const* w = isQ ? wq : wk;
    float const eps = isQ ? epsQ : epsK;
    int const d0 = lane * 4;
    bool const roped = d0 < 2 * half;
    int const i0 = d0 < half ? d0 : d0 - half;
    int const ic = roped ? i0 : 0;
    bool const append = store && !isQ;

    // Pre-wait: the operands the predecessor grid does not write.
    int64_t kOff = 0;
    int64_t vOff = 0;
    if (append)
    {
        int64_t const hk = h - HQ;
        auto ld = [&](void const* ptr, int bit, int64_t k) -> int64_t
        {
            return ((idx64 >> bit) & 1) ? static_cast<int64_t const*>(ptr)[k]
                                        : static_cast<int64_t>(static_cast<int32_t const*>(ptr)[k]);
        };
        int64_t const b = ld(bidx, 0, t);
        int64_t const p = ld(apos, 1, t);
        int64_t const page = ld(kvi, 2, ld(kvp, 3, b) + p / ps);
        int64_t const slot = p % ps;
        kOff = page * cachePageStride + (hk * ps + slot) * kQknrHeadDim;
        vOff = page * cachePageStride + ((HKV + hk) * ps + slot) * kQknrHeadDim;
    }

    alignas(8) __nv_bfloat16 outv[4];
    if constexpr (kVec)
    {
        uint2 const ws = __ldg(reinterpret_cast<uint2 const*>(w + d0));
        uint2 const wa = __ldg(reinterpret_cast<uint2 const*>(w + ic));
        uint2 const wb = __ldg(reinterpret_cast<uint2 const*>(w + half + ic));
        float const* csr = cs + static_cast<int64_t>(__ldg(pos + t)) * csStride;
        float4 const cs4 = __ldg(reinterpret_cast<float4 const*>(csr + ic));
        float4 const sn4 = __ldg(reinterpret_cast<float4 const*>(csr + half + ic));
        pdlWaitThenRelease();
        int const ls = lane & 15;
        uint4 sraw = __ldg(reinterpret_cast<uint4 const*>(base + ls * 8));
        uint2 const xs = __ldg(reinterpret_cast<uint2 const*>(base + d0));
        uint2 const xa = __ldg(reinterpret_cast<uint2 const*>(base + ic));
        uint2 const xb = __ldg(reinterpret_cast<uint2 const*>(base + half + ic));
        if (lane >= 16)
        {
            sraw = make_uint4(0u, 0u, 0u, 0u);
        }
        float const cv[4] = {cs4.x, cs4.y, cs4.z, cs4.w};
        float const sv[4] = {sn4.x, sn4.y, sn4.z, sn4.w};
        qknrLane(lane, d0, half, roped, eps, reinterpret_cast<__nv_bfloat16 const*>(&sraw),
            reinterpret_cast<__nv_bfloat16 const*>(&xs), reinterpret_cast<__nv_bfloat16 const*>(&ws),
            reinterpret_cast<__nv_bfloat16 const*>(&xa), reinterpret_cast<__nv_bfloat16 const*>(&xb),
            reinterpret_cast<__nv_bfloat16 const*>(&wa), reinterpret_cast<__nv_bfloat16 const*>(&wb), cv, sv, outv);
    }
    else
    {
        __nv_bfloat16 e8[8], xe[4], we[4], xae[4], xbe[4], wae[4], wbe[4];
        float cv[4], sv[4];
        float const* csr = cs + static_cast<int64_t>(pos[t]) * csStride;
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            we[e] = w[d0 + e];
            wae[e] = w[ic + e];
            wbe[e] = w[half + ic + e];
            cv[e] = csr[ic + e];
            sv[e] = csr[half + ic + e];
        }
        pdlWaitThenRelease();
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            e8[j] = lane < 16 ? base[lane * 8 + j] : __float2bfloat16_rn(0.f);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            xe[e] = base[d0 + e];
            xae[e] = base[ic + e];
            xbe[e] = base[half + ic + e];
        }
        qknrLane(lane, d0, half, roped, eps, e8, xe, we, xae, xbe, wae, wbe, cv, sv, outv);
    }

    __nv_bfloat16* obase = isQ ? qOut + (t * HQ + h) * kQknrHeadDim : kOut + (t * HKV + (h - HQ)) * kQknrHeadDim;
    if constexpr (kVec)
    {
        *reinterpret_cast<uint2*>(obase + d0) = *reinterpret_cast<uint2 const*>(outv);
    }
    else
    {
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            obase[d0 + e] = outv[e];
        }
    }
    if (isQ && qFp8Out != nullptr)
    {
        *reinterpret_cast<uint32_t*>(qFp8Out + (t * HQ + h) * kQknrHeadDim + d0) = qknrFp8x4(outv);
    }
    if (append)
    {
        int64_t const hk = h - HQ;
        __nv_bfloat16 const* vsrc = qkv + t * qkvStride + vCol + hk * kQknrHeadDim;
        if (cacheFp8)
        {
            uint8_t* cache8 = static_cast<uint8_t*>(cacheRaw);
            __nv_bfloat16 vv[4];
#pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                vv[e] = vsrc[d0 + e];
            }
            *reinterpret_cast<uint32_t*>(cache8 + kOff + d0) = qknrFp8x4(outv);
            *reinterpret_cast<uint32_t*>(cache8 + vOff + d0) = qknrFp8x4(vv);
            return;
        }
        __nv_bfloat16* cache = static_cast<__nv_bfloat16*>(cacheRaw);
        __nv_bfloat16* kdst = cache + kOff;
        __nv_bfloat16* vdst = cache + vOff;
        if constexpr (kVec)
        {
            *reinterpret_cast<uint2*>(kdst + d0) = *reinterpret_cast<uint2 const*>(outv);
            *reinterpret_cast<uint2*>(vdst + d0) = *reinterpret_cast<uint2 const*>(vsrc + d0);
        }
        else
        {
#pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                kdst[d0 + e] = outv[e];
                vdst[d0 + e] = vsrc[d0 + e];
            }
        }
    }
}

} // namespace

void invokeDsparkAdvance(int64_t const* slots, int64_t const* rows, void const* nacc, bool naccIs64, int64_t* ctxLen,
    int64_t const* counts, int64_t const* basePages, int32_t const* tables, int32_t* readView, int64_t* out, int64_t n,
    int64_t width, int64_t tablesStride, int64_t readStride, int64_t maxCtx, int64_t dummySlot, int64_t page,
    int64_t blockSize, cudaStream_t stream)
{
    if (n <= 0)
    {
        return;
    }
    if (naccIs64)
    {
        dsparkAdvanceKernel<int64_t><<<static_cast<unsigned>(n), kAdvThreads, 0, stream>>>(slots, rows,
            static_cast<int64_t const*>(nacc), ctxLen, counts, basePages, tables, readView, out, width, tablesStride,
            readStride, maxCtx, dummySlot, page, blockSize);
    }
    else
    {
        dsparkAdvanceKernel<int32_t><<<static_cast<unsigned>(n), kAdvThreads, 0, stream>>>(slots, rows,
            static_cast<int32_t const*>(nacc), ctxLen, counts, basePages, tables, readView, out, width, tablesStride,
            readStride, maxCtx, dummySlot, page, blockSize);
    }
}

void invokeDsparkIndices(void const* numCtx, bool numCtxIs64, void const* batchIdx, bool batchIdxIs64, void const* qpos,
    bool qposIs64, int64_t q0, int64_t q1, int32_t* seqlens, int32_t* batchOut, int32_t* after, int32_t* indptr,
    int32_t* last, int32_t* append, int32_t* qflat, int32_t B, int32_t block, int32_t pagesPerSlot, int32_t pageSize,
    cudaStream_t stream)
{
    if (numCtxIs64)
    {
        launchIndicesBid(static_cast<int64_t const*>(numCtx), batchIdx, batchIdxIs64, qpos, qposIs64, q0, q1, seqlens,
            batchOut, after, indptr, last, append, qflat, B, block, pagesPerSlot, pageSize, stream);
    }
    else
    {
        launchIndicesBid(static_cast<int32_t const*>(numCtx), batchIdx, batchIdxIs64, qpos, qposIs64, q0, q1, seqlens,
            batchOut, after, indptr, last, append, qflat, B, block, pagesPerSlot, pageSize, stream);
    }
}

cudaError_t invokeDsparkAdvancePar(int64_t const* slots, int64_t const* rows, void const* nacc, bool naccIs64,
    int64_t* ctxLen, int64_t const* counts, int64_t const* basePages, int32_t const* tables, int32_t* readView,
    int64_t* out, int64_t* rebase, int64_t n, int64_t width, int64_t tablesStride, int64_t readStride, int64_t maxCtx,
    int64_t dummySlot, int64_t page, int64_t blockSize, bool enablePdl, cudaStream_t stream)
{
    if (n <= 0)
    {
        return cudaSuccess;
    }
    if (page < 1 || width < 0 || (width + kParCols - 1) / kParCols > 65535)
    {
        return cudaErrorInvalidValue;
    }
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = pdlLaunchConfig(
        dim3(static_cast<unsigned>((n + kParThreads - 1) / kParThreads)), dim3(kParThreads), enablePdl, stream, attr);
    cudaError_t err = naccIs64
        ? cudaLaunchKernelEx(&cfg, dsparkAdvanceOnlyKernel<int64_t>, slots, rows, static_cast<int64_t const*>(nacc),
            ctxLen, counts, basePages, out, rebase, n, maxCtx, dummySlot, page, blockSize)
        : cudaLaunchKernelEx(&cfg, dsparkAdvanceOnlyKernel<int32_t>, slots, rows, static_cast<int32_t const*>(nacc),
            ctxLen, counts, basePages, out, rebase, n, maxCtx, dummySlot, page, blockSize);
    if (err != cudaSuccess || width == 0)
    {
        return err; // width 0: the advance still runs, the copy is empty (as the Triton pair)
    }
    cfg = pdlLaunchConfig(dim3(static_cast<unsigned>(n), static_cast<unsigned>((width + kParCols - 1) / kParCols)),
        dim3(kParThreads), enablePdl, stream, attr);
    return cudaLaunchKernelEx(&cfg, dsparkReadViewKernel, static_cast<int64_t const*>(rows),
        static_cast<int64_t const*>(rebase), tables, readView, width, tablesStride, readStride);
}

cudaError_t invokeDsparkAdvanceOne(int64_t const* slots, int64_t const* rows, void const* nacc, bool naccIs64,
    int64_t* ctxLen, int64_t const* counts, int64_t const* basePages, int32_t const* tables, int32_t* readView,
    int64_t* out, int32_t* arrive, int64_t n, int64_t width, int64_t tablesStride, int64_t readStride, int64_t maxCtx,
    int64_t dummySlot, int64_t page, int64_t blockSize, bool enablePdl, cudaStream_t stream)
{
    if (n <= 0)
    {
        return cudaSuccess;
    }
    int64_t const chunks = std::max<int64_t>((width + kParCols - 1) / kParCols, 1);
    if (page < 1 || width < 0 || chunks > 65535 || n > 0x7fffffff)
    {
        return cudaErrorInvalidValue;
    }
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = pdlLaunchConfig(
        dim3(static_cast<unsigned>(n), static_cast<unsigned>(chunks)), dim3(kParThreads), enablePdl, stream, attr);
    return naccIs64 ? cudaLaunchKernelEx(&cfg, dsparkAdvanceOneKernel<int64_t>, slots, rows,
               static_cast<int64_t const*>(nacc), ctxLen, counts, basePages, tables, readView, out, arrive, width,
               tablesStride, readStride, maxCtx, dummySlot, page, blockSize)
                    : cudaLaunchKernelEx(&cfg, dsparkAdvanceOneKernel<int32_t>, slots, rows,
                        static_cast<int32_t const*>(nacc), ctxLen, counts, basePages, tables, readView, out, arrive,
                        width, tablesStride, readStride, maxCtx, dummySlot, page, blockSize);
}

namespace
{

template <typename NaccT>
cudaError_t launchAdvanceOneIdx(cudaLaunchConfig_t const& cfg, int64_t const* slots, int64_t const* rows,
    void const* nacc, int64_t* ctxLen, int64_t const* counts, int64_t const* basePages, int32_t const* tables,
    int32_t* readView, int64_t* out, int32_t* arrive, int64_t width, int64_t tablesStride, int64_t readStride,
    int64_t maxCtx, int64_t dummySlot, int64_t page, int64_t blockSize, void const* qpos, bool qposIs64, int64_t q0,
    int64_t q1, int32_t* seqlens, int32_t* batchOut, int32_t* after, int32_t* indptr, int32_t* lastLen, int32_t* append,
    int32_t* qflat, int32_t qblock, int32_t pagesPerSlot, int32_t pageSize)
{
    auto const* n = static_cast<NaccT const*>(nacc);
    return qposIs64 ? cudaLaunchKernelEx(&cfg, dsparkAdvanceOneIdxKernel<NaccT, int64_t>, slots, rows, n, ctxLen,
               counts, basePages, tables, readView, out, arrive, width, tablesStride, readStride, maxCtx, dummySlot,
               page, blockSize, static_cast<int64_t const*>(qpos), q0, q1, seqlens, batchOut, after, indptr, lastLen,
               append, qflat, qblock, pagesPerSlot, pageSize)
                    : cudaLaunchKernelEx(&cfg, dsparkAdvanceOneIdxKernel<NaccT, int32_t>, slots, rows, n, ctxLen,
                        counts, basePages, tables, readView, out, arrive, width, tablesStride, readStride, maxCtx,
                        dummySlot, page, blockSize, static_cast<int32_t const*>(qpos), q0, q1, seqlens, batchOut, after,
                        indptr, lastLen, append, qflat, qblock, pagesPerSlot, pageSize);
}

} // namespace

cudaError_t invokeDsparkAdvanceOneIdx(int64_t const* slots, int64_t const* rows, void const* nacc, bool naccIs64,
    int64_t* ctxLen, int64_t const* counts, int64_t const* basePages, int32_t const* tables, int32_t* readView,
    int64_t* out, int32_t* arrive, int64_t n, int64_t width, int64_t tablesStride, int64_t readStride, int64_t maxCtx,
    int64_t dummySlot, int64_t page, int64_t blockSize, void const* qpos, bool qposIs64, int64_t q0, int64_t q1,
    int32_t* seqlens, int32_t* batchOut, int32_t* after, int32_t* indptr, int32_t* lastLen, int32_t* append,
    int32_t* qflat, int32_t qblock, int32_t pagesPerSlot, int32_t pageSize, bool enablePdl, cudaStream_t stream)
{
    if (n <= 0)
    {
        return cudaSuccess;
    }
    int64_t const chunks = std::max<int64_t>((width + kParCols - 1) / kParCols, 1);
    if (page < 1 || width < 0 || chunks > 65535 || n > 0x7fffffff || qblock < 1 || pagesPerSlot < 1 || pageSize < 1
        || n * qblock > 0x7fffffff)
    {
        return cudaErrorInvalidValue;
    }
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = pdlLaunchConfig(
        dim3(static_cast<unsigned>(n), static_cast<unsigned>(chunks)), dim3(kParThreads), enablePdl, stream, attr);
    auto const launch = naccIs64 ? launchAdvanceOneIdx<int64_t> : launchAdvanceOneIdx<int32_t>;
    return launch(cfg, slots, rows, nacc, ctxLen, counts, basePages, tables, readView, out, arrive, width, tablesStride,
        readStride, maxCtx, dummySlot, page, blockSize, qpos, qposIs64, q0, q1, seqlens, batchOut, after, indptr,
        lastLen, append, qflat, qblock, pagesPerSlot, pageSize);
}

cudaError_t invokeDsparkQkNormRope(__nv_bfloat16 const* qkv, int64_t qkvStride, int32_t const* pos, float const* cs,
    int64_t csStride, __nv_bfloat16 const* wq, __nv_bfloat16 const* wk, __nv_bfloat16* qOut, __nv_bfloat16* kOut,
    float epsQ, float epsK, void* cache, int64_t cachePageStride, void const* bidx, void const* apos, void const* kvi,
    void const* kvp, int32_t idx64, int64_t vCol, int32_t T, int32_t HQ, int32_t HKV, int32_t half, int32_t ps,
    bool store, bool enablePdl, cudaStream_t stream, bool cacheFp8, uint8_t* qFp8Out)
{
    if (T <= 0)
    {
        return cudaSuccess;
    }
    if (half < 4 || 2 * half > kQknrHeadDim || half % 4 != 0 || HQ < 0 || HKV < 1 || (store && ps < 1))
    {
        return cudaErrorInvalidValue; // the 4-element lane groups need 4-aligned RoPE pair groups
    }
    auto misaligned = [](void const* p, uintptr_t mask) { return (reinterpret_cast<uintptr_t>(p) & mask) != 0; };
    // The vector path's loads / stores: 16-B qkv rows (uint4), 16-B cos / sin rows (float4), 8-B weights, outputs,
    // V columns and cache rows (uint2). Anything else takes the element-load instantiation (same bits).
    bool const vec = !misaligned(qkv, 15) && (qkvStride & 7) == 0 && !misaligned(cs, 15) && (csStride & 3) == 0
        && (vCol & 3) == 0 && !misaligned(wq, 7) && !misaligned(wk, 7) && !misaligned(qOut, 7) && !misaligned(kOut, 7)
        && (!store || (!misaligned(cache, 7) && (cachePageStride & 3) == 0));
    // DRAFT_KV_FP8: the E4M3 stores are 4-byte words (4 elements per lane).
    if ((store && cacheFp8 && (misaligned(cache, 3) || (cachePageStride & 3) != 0)) || misaligned(qFp8Out, 3))
    {
        return cudaErrorInvalidValue;
    }
    int64_t const progs = static_cast<int64_t>(T) * (HQ + HKV);
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = pdlLaunchConfig(dim3(static_cast<unsigned>((progs + kQknrWarps - 1) / kQknrWarps)),
        dim3(32 * kQknrWarps), enablePdl, stream, attr);
    auto const kernel = vec ? dsparkQkNormRopePreWaitKernel<true> : dsparkQkNormRopePreWaitKernel<false>;
    return cudaLaunchKernelEx(&cfg, kernel, qkv, qkvStride, pos, cs, csStride, wq, wk, qOut, kOut, epsQ, epsK, cache,
        cachePageStride, bidx, apos, kvi, kvp, idx64, vCol, T, HQ, HKV, half, ps, store, cacheFp8, qFp8Out);
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
