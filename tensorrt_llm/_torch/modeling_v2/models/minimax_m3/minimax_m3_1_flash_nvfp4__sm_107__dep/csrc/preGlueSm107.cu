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

// The decode step's pre-trunk glue as one launch each (formerly compiled at run time): the Q8KV4 reader's scheduler
// workspace and the masked embedding gather. See preGlueSm107.h for the contracts.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/csrc/preGlueSm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{
namespace
{

constexpr int kHistThreads = 1024;
constexpr int kEmbThreads = 256;

__device__ __forceinline__ long long cumWeight(long long x, long long first, long long ew, long long lw)
{
    return x <= first ? x * ew : first * ew + (x - first) * lw;
}

__device__ __forceinline__ long long ctasWithin(long long y, long long first, long long ew, long long lw)
{
    long long const early = first * ew;
    return y <= early ? y / ew : first + (y - early) / lw;
}

// One CTA. sched: int32 [batch + 1 (+ grid + 1 when grid > 0)].
__global__ void __launch_bounds__(kHistThreads) preGlueHistoryKernel(int32_t const* __restrict__ seqLens, int batch,
    int page, int cols, int grid, int lateFirst, int earlyWeight, int lateWeight, int32_t* __restrict__ sched)
{
    __shared__ long long ends[kPreGlueMaxBatch];
    __shared__ long long ctaEnd[kPreGlueMaxBatch];
    __shared__ int hist[kPreGlueMaxBatch];
    for (int b = threadIdx.x; b < batch; b += blockDim.x)
    {
        int const h = seqLens[b] - 1;
        // torch.div(..., rounding_mode="floor") on int32, then clamp_(min=0, max=cols)
        int q = h / page;
        if ((h % page != 0) && (h < 0))
            q -= 1;
        q = q < 0 ? 0 : q;
        q = q > cols ? cols : q;
        hist[b] = q;
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        int run = 0;
        sched[0] = 0;
        for (int b = 0; b < batch; ++b)
        {
            run += hist[b];
            sched[b + 1] = run;
            ends[b] = run;
        }
    }
    if (grid <= 0)
        return;
    __syncthreads();
    int32_t* out = sched + batch + 1;
    long long const total = ends[batch - 1];
    long long const divisor = total > 0 ? total : 1;
    long long const first = lateFirst;
    long long const ew = earlyWeight;
    long long const lw = lateWeight;
    long long const totalWeight = cumWeight(grid, first, ew, lw);
    for (int b = threadIdx.x; b < batch; b += blockDim.x)
        ctaEnd[b] = ctasWithin(ends[b] * totalWeight / divisor, first, ew, lw);
    __syncthreads();
    for (int w = threadIdx.x; w <= grid; w += blockDim.x)
    {
        int lo = 0;
        int hi = batch;
        while (lo < hi)
        {
            int const mid = (lo + hi) / 2;
            if (ctaEnd[mid] <= w)
                lo = mid + 1;
            else
                hi = mid;
        }
        int const b = lo;
        long long const c0 = b > 0 ? ctaEnd[b - 1] : 0;
        long long const start = b > 0 ? ends[b - 1] : 0;
        int const cur = b < batch ? b : batch - 1;
        long long const w0 = cumWeight(c0, first, ew, lw);
        long long const span = cumWeight(ctaEnd[cur], first, ew, lw) - w0;
        long long const weight = span > 1 ? span : 1;
        long long const pages = ends[cur] - start > 0 ? ends[cur] - start : 0;
        long long pg = start + (cumWeight(w, first, ew, lw) - w0) * pages / weight;
        if (w == c0 && c0 > 0)
        {
            lo = 0;
            hi = batch;
            while (lo < hi)
            {
                int const mid = (lo + hi) / 2;
                if (ctaEnd[mid] < c0)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            pg = ends[lo < batch ? lo : batch - 1];
        }
        else if (w == c0)
        {
            pg = 0;
        }
        if (w == grid)
            pg = total;
        out[w] = static_cast<int32_t>(pg);
    }
}

// grid (ceil(rowVecs / 256), rows): out[r] = table[id[r]] for 0 <= id < vocab, else a zero row. 16-byte vectors.
__global__ void __launch_bounds__(kEmbThreads) preGlueEmbedKernel(void const* __restrict__ ids, bool ids64,
    uint4 const* __restrict__ table, int64_t vocab, int rowVecs, uint4* __restrict__ out)
{
    int const r = blockIdx.y;
    int const v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= rowVecs)
        return;
    int64_t const id
        = ids64 ? static_cast<int64_t const*>(ids)[r] : static_cast<int64_t>(static_cast<int32_t const*>(ids)[r]);
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (id >= 0 && id < vocab)
        val = table[id * rowVecs + v];
    out[static_cast<int64_t>(r) * rowVecs + v] = val;
}

} // namespace

cudaError_t invokePreGlueHistory(int32_t const* seqLens, int batch, int page, int cols, int grid, int lateFirst,
    int earlyWeight, int lateWeight, int32_t* sched, cudaStream_t stream)
{
    if (batch < 1 || batch > kPreGlueMaxBatch || page < 1 || (grid > 0 && (earlyWeight < 1 || lateWeight < 1)))
    {
        return cudaErrorInvalidValue;
    }
    preGlueHistoryKernel<<<1, kHistThreads, 0, stream>>>(
        seqLens, batch, page, cols, grid, lateFirst, earlyWeight, lateWeight, sched);
    return cudaGetLastError();
}

cudaError_t invokePreGlueEmbed(void const* ids, bool ids64, void const* table, int64_t vocab, int rowVecs, int rows,
    void* out, cudaStream_t stream)
{
    if (rows == 0 || rowVecs == 0)
    {
        return cudaSuccess;
    }
    if (rows < 0 || rows > 65535 || rowVecs < 0)
    {
        return cudaErrorInvalidValue;
    }
    dim3 const grid((rowVecs + kEmbThreads - 1) / kEmbThreads, rows);
    preGlueEmbedKernel<<<grid, kEmbThreads, 0, stream>>>(
        ids, ids64, static_cast<uint4 const*>(table), vocab, rowVecs, static_cast<uint4*>(out));
    return cudaGetLastError();
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
