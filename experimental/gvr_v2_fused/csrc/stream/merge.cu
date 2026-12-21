/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "launch.cuh"
#include "refine.cuh"
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

using gvrV2Fused::detail::kThreads;
using gvrV2Fused::detail::launch;

namespace
{
constexpr int kProposalBins = 512, kMaxCandidates = 5120;

__device__ __forceinline__ unsigned bin(float v)
{
    return 255 - __float2int_rd(fminf(255.F, fmaxf(-256.F, v * 64.F)));
}

__device__ __forceinline__ int prefix(int x, int* totals)
{
    auto lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
#pragma unroll
    for (int d = 1; d < 32; d *= 2)
    {
        int q = __shfl_up_sync(~0U, x, d);
        if (lane >= d)
        {
            x += q;
        }
    }
    if (lane == 31)
    {
        totals[warp] = x;
    }
    __syncthreads();
    return x + __reduce_add_sync(~0U, lane < warp ? totals[lane] : 0);
}

// Estimate the row threshold from three ranks of the sampled scores.
template <int Width>
__global__ __launch_bounds__(kThreads) void propose(float const* __restrict__ dense, int const* __restrict__ tiles,
    int const* __restrict__ ends, float* __restrict__ thresholds, int* __restrict__ flags, int width, float target,
    int extent)
{
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    int r = blockIdx.x, tid = threadIdx.x;
    __shared__ int hist[kProposalBins], sums[kThreads / 32], chosen[3];
    hist[tid * 2] = 0;
    hist[tid * 2 + 1] = 0;
    if (tid < 3)
    {
        chosen[tid] = 255;
    }
    if (tid == 0 && !(r % 4))
    {
        flags[r / 4] = 0;
    }
    __syncthreads();
    int n = ends[r];
    int valid = min(width, max(0, __float2int_ru(static_cast<float>(n) * width / extent - .5F)));
    if constexpr (Width == 0)
    {
        for (int i = 0; i < width; i += kThreads)
        {
            float v = dense[r * width + i + tid];
            if (i + tid < valid)
            {
                atomicAdd(hist + bin(v), 1);
            }
        }
    }
    else
    {
        float4 const* p = reinterpret_cast<float4 const*>(dense + r * Width);
        float4 v[Width / (kThreads * 4)];
#pragma unroll
        for (int j = 0; j < Width / (kThreads * 4); j++)
        {
            v[j] = p[j * kThreads + tid];
        }
#pragma unroll
        for (int j = 0; j < Width / (kThreads * 4); j++)
        {
            int i = (j * kThreads + tid) * 4;
            if (i + 0 < valid)
            {
                atomicAdd(hist + bin(v[j].x), 1);
            }
            if (i + 1 < valid)
            {
                atomicAdd(hist + bin(v[j].y), 1);
            }
            if (i + 2 < valid)
            {
                atomicAdd(hist + bin(v[j].z), 1);
            }
            if (i + 3 < valid)
            {
                atomicAdd(hist + bin(v[j].w), 1);
            }
        }
    }
    __syncthreads();
    int x = hist[2 * tid], y = hist[2 * tid + 1];
    int p = prefix(x + y, sums);
    int rank = max(1, __float2int_rn((target * .5F) * static_cast<float>(valid) / static_cast<float>(max(1, n))));
#pragma unroll
    for (int k = 0; k < 3; ++k)
    {
        int need = rank << k;
        if (p >= need && p - (x + y) < need)
        {
            chosen[k] = 255 - 2 * tid - (p - y < need);
        }
    }
    __syncthreads();
    if (tid == 0)
    {
        thresholds[r] = valid > 0 ? (chosen[0] + 2 * chosen[1] + chosen[2] + 2) * (1.F / 256.F) : -INFINITY;
    }
}

__device__ __forceinline__ int reserve(int* p, bool take)
{
    auto mask = __ballot_sync(~0U, take);
    int start = 0;
    if (mask)
    {
        if ((threadIdx.x % 32) == 0)
        {
            start = atomicAdd(p, __popc(mask));
        }
        start = __shfl_sync(~0U, start, 0);
    }
    unsigned lower;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lower));
    return start + __popc(mask & lower);
}

// The queue contains groups of four queries. Only the first failed row enqueues its group.
__device__ __forceinline__ void fail(int r, int* counts, int* flags, int* queue)
{
    if (threadIdx.x == 0)
    {
        counts[r] = 0;
        if (atomicExch(flags + r / 4, 1) == 0)
        {
            queue[atomicAdd(queue, 1) + 1] = r / 4;
        }
    }
}

__global__ __launch_bounds__(kThreads) void selectBanks(int2 const* __restrict__ banks, int const* __restrict__ ends,
    int* __restrict__ ids, int* __restrict__ counts, int* __restrict__ flags, int* __restrict__ queue,
    float const* __restrict__ tau, int splits, int span)
{
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    int const r = blockIdx.x, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int const end = ends[r], m = gridDim.x;
    int* out = ids + r * 512;
    if (end <= 512)
    {
        out[tid] = tid < end ? tid : -1;
        out[tid + 256] = tid + 256 < end ? tid + 256 : -1;
        if (tid == 0)
        {
            counts[r] = 512;
        }
        return;
    }
    __shared__ int hist[kProposalBins], sums[kThreads / 32], cutoff, bigger, total, overflow, nw, ne;
    __shared__ int2 data[kMaxCandidates], crossing[256];
    __shared__ int base[256], length[256];
    int stride = 8 + span * 8;
    float const thresh = tau[r];
    auto bucket = [&](int y) { return __float2int_rz(__saturatef(1.0F - (__int_as_float(y) - thresh)) * 511.F); };
    hist[tid * 2] = 0;
    hist[tid * 2 + 1] = 0;
    if (tid == 0)
    {
        total = 0;
        overflow = 0;
        nw = 0;
        ne = 0;
    }
    __syncthreads();
    if (tid < 8 * splits)
    {
        int n = banks[(tid / 8 * m + r) * stride + tid % 8].x;
        if (n > span || n < 0)
        {
            atomicExch(&overflow, 1);
        }
        length[tid] = n;
        base[tid] = atomicAdd(&total, n);
    }
    __syncthreads();
    int num = total;
    if (overflow || num < 512 || num > kMaxCandidates)
    {
        fail(r, counts, flags, queue);
        return;
    }
    for (int part = 0; part < splits; part++)
    {
        int b = part * 8 + warp;
        int count = length[b], off = base[b];
        int2 const* p = banks + (part * m + r) * stride + 8 + warp * span;
        for (int i = lane; i < count; i += 32)
        {
            int2 v = p[i];
            data[off + i] = v;
            atomicAdd(&hist[bucket(v.y)], 1);
        }
    }
    __syncthreads();
    int x = hist[2 * tid], y = hist[2 * tid + 1];
    int p = prefix(x + y, sums);
    if (p >= 512 && p - (x + y) < 512)
    {
        cutoff = tid * 2 + (p - y < 512);
        bigger = p - y - ((p - y >= 512) ? x : 0);
    }
    __syncthreads();
    int cut = cutoff, above = bigger, eq = hist[cut];
    if (eq > 256 && above + eq != 512)
    {
        fail(r, counts, flags, queue);
        return;
    }
    for (int j = 0; j < num; j += kThreads)
    {
        int i = j + tid;
        int2 v = i < num ? data[i] : make_int2(-1, 0);
        int z = i < num ? bucket(v.y) : kProposalBins;
        bool take = z < cut || (z == cut && above + eq == 512);
        int idx = reserve(&nw, take);
        if (take)
        {
            out[idx] = v.x;
        }
        if (above + eq != 512)
        {
            int ci = reserve(&ne, z == cut);
            if (z == cut)
            {
                crossing[ci] = v;
            }
        }
    }
    __syncthreads();
    if (above + eq != 512 && tid < eq)
    {
        int2 me = crossing[tid];
        int rank = above;
        float v = __int_as_float(me.y);
#pragma unroll 4
        for (int j = 0; j < eq; ++j)
        {
            int2 it = crossing[j];
            float q = __int_as_float(it.y);
            rank += q > v || (q == v && it.x < me.x);
        }
        if (rank < 512)
        {
            out[rank] = me.x;
        }
    }
    if (tid == 0)
    {
        counts[r] = 512;
    }
}

// Two warps read each candidate bank. Queue the group if the boundary bin needs more than one warp.
template <int Items>
__global__ __launch_bounds__(512) void direct(int2 const* __restrict__ banks, int const* __restrict__ ends,
    int* __restrict__ ids, int* __restrict__ counts, int* __restrict__ flags, int* __restrict__ queue,
    float const* __restrict__ tau, int splits, int span)
{
    using namespace gvrV2Fused::detail;
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    int r = blockIdx.x, t = threadIdx.x, lane = t % 32, b = t / 64;
    int n = ends[r], *out = ids + r * 512;
    if (n <= 512)
    {
        out[t] = t < n ? t : -1;
        if (t == 0)
        {
            counts[r] = 512;
        }
        return;
    }
    int stride = 8 + 8 * span;
    int2 const* row = banks + r * stride;
    float thresh = tau[r];
    int count = lane < 8 ? row[lane].x : 0;
    int total = __reduce_add_sync(~0U, count), maxb = __reduce_max_sync(~0U, count);
    count = __shfl_sync(~0U, count, b);
    if (total < 512 || maxb > min(span, Items * 64))
    {
        fail(r, counts, flags, queue);
        return;
    }
    int4 const* p = reinterpret_cast<int4 const*>(row + 8 + b * span);
    __shared__ RefineScratch scratch;
    scratch.histogram[t] = 0;
    int2 x[Items];
#pragma unroll
    for (int j = 0; j < Items / 2; ++j)
    {
        int const q = (t % 64) + j * 64;
        int4 v = q * 2 < count ? p[q] : make_int4(-1, 0, -1, 0);
        x[2 * j] = make_int2(v.y, v.x);
        x[2 * j + 1] = make_int2(v.w, v.z);
    }
    __syncthreads();
    int bin[Items], ticket[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j)
    {
        float v = __int_as_float(x[j].x);
        bin[j] = __float2int_rz(__saturatef(1.F - 1.6F * (v - thresh)) * 511.F);
        ticket[j] = 4096;
        if ((t % 64) * 2 + (j / 2) * 128 + j % 2 < count)
        {
            ticket[j] = atomicAdd(scratch.histogram + bin[j], 1);
        }
    }
    __syncthreads();
    auto cut = scan<512>(scratch, 512);
    if (cut.size > 32 && cut.size + cut.above != 512)
    {
        fail(r, counts, flags, queue);
        return;
    }
    bool rank = cut.size + cut.above != 512;
#pragma unroll
    for (int j = 0; j < Items; ++j)
    {
        int order = scratch.histogram[bin[j]] + ticket[j];
        if (order < 512)
        {
            out[order] = x[j].y;
        }
        if (rank && static_cast<unsigned>(order - cut.above) < static_cast<unsigned>(cut.size))
        {
            scratch.boundary[order - cut.above] = x[j];
        }
    }
    if (rank)
    {
        __syncthreads();
        rankBoundary<512>(scratch, cut.size, 512 - cut.above, out + cut.above);
    }
    if (t == 0)
    {
        counts[r] = 512;
    }
}

// Compact adjacent 16-entry subranges of each bank into warp groups.
template <int Items, int Step>
__global__ __launch_bounds__(512) void mid(int2 const* __restrict__ banks, int const* __restrict__ ends,
    int* __restrict__ ids, int* __restrict__ counts, int* __restrict__ flags, int* __restrict__ queue,
    float const* __restrict__ tau, int splits, int span)
{
    using namespace gvrV2Fused::detail;
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    int r = blockIdx.x, t = threadIdx.x, lane = t % 32;
    int n = ends[r], *out = ids + r * 512;
    if (n <= 512)
    {
        out[t] = t < n ? t : -1;
        if (t == 0)
        {
            counts[r] = 512;
        }
        return;
    }
    int stride = 8 + 8 * span;
    float thresh = tau[r];
    __shared__ RefineScratch scratch;
    __shared__ int2 ranges[2 * 512 * Items / Step];
    __shared__ int flags2[2];
    int bank = (t / 8 * gridDim.x + r) * stride;
    int count = t < 8 * splits ? banks[bank + t % 8].x : 0;
    scratch.histogram[t] = 0;
    if (t < 64)
    {
        int chunks = (count + Step - 1) / Step;
        int meta = (count << 16) + chunks;
        int sum = __reduce_add_sync(~0U, meta);
        bool over = __any_sync(~0U, count > span || count < 0);
        if (!lane)
        {
            flags2[t / 32] = over ? -1 : sum;
        }
#pragma unroll
        for (int delta = 1; delta < 32; delta *= 2)
        {
            int a = __shfl_up_sync(~0U, chunks, delta);
            if (lane >= delta)
            {
                chunks += a;
            }
        }
        int shift = t >= 32 ? 512 * Items / Step : 0;
        int chunk = shift + chunks - (meta & 65535);
        for (int j = 0; j < count && chunk < (512 * Items / Step + shift); j += Step)
        {
            ranges[chunk++] = make_int2(bank + 8 + t % 8 * span + j, count - j);
        }
    }
    __syncthreads();
    int m0 = flags2[0], m1 = flags2[1], n0 = m0 & 65535, n1 = m1 & 65535;
    if (m0 < 0 || m1 < 0 || ((m0 + m1) >> 16) < 512 || n0 + n1 > 512 * Items / Step)
    {
        fail(r, counts, flags, queue);
        return;
    }
    int2 x[Items];
#pragma unroll
    for (int j = 0; j < Items; j += 2)
    {
        int c = (t + 512 * (j / 2)) / (Step / 2);
        int loc = c < n0 ? c : c + 512 * Items / Step - n0;
        int2 ptr = c < n0 + n1 ? ranges[loc] : make_int2(0, 0);
        int i = 2 * (t % (Step / 2));
        bool inc = i < ptr.y;
        int4 v = inc ? *reinterpret_cast<int4 const*>(banks + ptr.x + i) : make_int4(-1, 0, -1, 0);
        x[j] = make_int2(v.y, v.x);
        x[j + 1] = make_int2(v.w, i + 1 < ptr.y ? v.z : -1);
    }
    int bin[Items], ticket[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j)
    {
        float v = __int_as_float(x[j].x);
        bin[j] = __float2int_rz(__saturatef(1.F - 1.6F * (v - thresh)) * 511.F);
        ticket[j] = 8192;
        if (x[j].y >= 0)
        {
            ticket[j] = atomicAdd(scratch.histogram + bin[j], 1);
        }
    }
    __syncthreads();
    auto cut = scan<512>(scratch, 512);
    if (cut.size > 32 && cut.size + cut.above != 512)
    {
        fail(r, counts, flags, queue);
        return;
    }
    bool rank = cut.size + cut.above != 512;
#pragma unroll
    for (int j = 0; j < Items; ++j)
    {
        int order = scratch.histogram[bin[j]] + ticket[j];
        if (order < 512)
        {
            out[order] = x[j].y;
        }
        if (rank && static_cast<unsigned>(order - cut.above) < static_cast<unsigned>(cut.size))
        {
            scratch.boundary[order - cut.above] = x[j];
        }
    }
    if (rank)
    {
        __syncthreads();
        rankBoundary<512>(scratch, cut.size, 512 - cut.above, out + cut.above);
    }
    if (t == 0)
    {
        counts[r] = 512;
    }
}

// Refine wide boundary bins one radix digit at a time, down to the last mantissa bit.
template <int Items, int Step>
__global__ __launch_bounds__(512) void compact(int2 const* __restrict__ banks, int const* __restrict__ ends,
    int* __restrict__ ids, int* __restrict__ counts, int* __restrict__ flags, int* __restrict__ queue,
    float const* __restrict__ tau, int splits, int span)
{
    using namespace gvrV2Fused::detail;
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    int r = blockIdx.x, t = threadIdx.x;
    int n = ends[r], *out = ids + r * 512;
    if (n <= 512)
    {
        out[t] = t < n ? t : -1;
        if (t == 0)
        {
            counts[r] = 512;
        }
        return;
    }
    int stride = 8 + 8 * span;
    float thresh = tau[r];
    __shared__ RefineScratch scratch;
    __shared__ int2 ranges[512 * Items / Step];
    __shared__ int total, nchunks, overflow;
    int bank = t < 8 * splits ? (t / 8 * gridDim.x + r) * stride : 0;
    int count = t < 8 * splits ? banks[bank + t % 8].x : 0;
    scratch.histogram[t] = 0;
    if (!t)
    {
        total = 0;
        nchunks = 0;
        overflow = 0;
    }
    __syncthreads();
    if (t < 8 * splits)
    {
        if (count > span || count < 0)
        {
            atomicExch(&overflow, 1);
        }
        atomicAdd(&total, count);
        int chunk = atomicAdd(&nchunks, (count + Step - 1) / Step);
        for (int j = 0; j < count && chunk < 512 * Items / Step; j += Step)
        {
            ranges[chunk++] = make_int2(bank + 8 + t % 8 * span + j, count - j);
        }
    }
    __syncthreads();
    if (overflow || total < 512 || nchunks > 512 * Items / Step)
    {
        fail(r, counts, flags, queue);
        return;
    }
    int2 x[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j)
    {
        int c = (t + 512 * j) / Step;
        int2 ptr = c < nchunks ? ranges[c] : make_int2(0, 0);
        bool inc = t % Step < ptr.y;
        int2 v = inc ? banks[ptr.x + t % Step] : make_int2(-1, 0);
        x[j] = make_int2(v.y, v.x);
    }
    int bin[Items], ticket[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j)
    {
        float v = __int_as_float(x[j].x);
        bin[j] = __float2int_rz(__saturatef(1.F - 1.6F * (v - thresh)) * 511.F);
        ticket[j] = 8192;
        if (x[j].y >= 0)
        {
            ticket[j] = atomicAdd(scratch.histogram + bin[j], 1);
        }
    }
    __syncthreads();
    int remaining = 512;
#pragma unroll 1
    for (int pass = 0; pass <= 4; ++pass)
    {
        auto cut = scan<512>(scratch, remaining);
        int need = remaining - cut.above;
        bool all = pass == 4 || cut.size == need;
        bool rank = !all && cut.size <= 32;
#pragma unroll
        for (int j = 0; j < Items; ++j)
        {
            int order = scratch.histogram[bin[j]] + ticket[j];
            if (order < cut.above || (all && order < remaining))
            {
                out[order] = x[j].y;
            }
            if (rank && static_cast<unsigned>(order - cut.above) < static_cast<unsigned>(cut.size))
            {
                scratch.boundary[order - cut.above] = x[j];
            }
        }
        if (all || rank)
        {
            if (rank)
            {
                __syncthreads();
                rankBoundary<512>(scratch, cut.size, need, out + cut.above);
            }
            break;
        }
        remaining = need;
        out += cut.above;
        __syncthreads();
        scratch.histogram[t] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Items; ++j)
        {
            bool inc = ticket[j] != 8192 && bin[j] == cut.bin;
            bin[j] = (descendingKey(x[j].x) >> ((3 - pass) * 9)) & 511;
            ticket[j] = inc ? atomicAdd(scratch.histogram + bin[j], 1) : 8192;
        }
        __syncthreads();
    }
    if (t == 0)
    {
        counts[r] = 512;
    }
}

} // namespace

extern "C" int rat_propose(cudaStream_t stream, int rows, float* dense, int* tiles, int* ends, float* thresholds,
    int* flags, int width, float target, int extent)
{
    if (width == 1024)
    {
        return launch(rows, stream, propose<1024>, dense, tiles, ends, thresholds, flags, width, target, extent);
    }
    if (width == 2048)
    {
        return launch(rows, stream, propose<2048>, dense, tiles, ends, thresholds, flags, width, target, extent);
    }
    if (width == 4096)
    {
        return launch(rows, stream, propose<4096>, dense, tiles, ends, thresholds, flags, width, target, extent);
    }
    return launch(rows, stream, propose<0>, dense, tiles, ends, thresholds, flags, width, target, extent);
}

extern "C" int rat_select(cudaStream_t stream, int rows, int2* banks, int* ends, int* ids, int* counts, int* flags,
    int* queue, float* tau, int splits, int span)
{
    if (splits == 1 && span == 256)
    {
        return launch<512>(rows, stream, direct<4>, banks, ends, ids, counts, flags, queue, tau, splits, span);
    }
    if (splits == 1 && span == 384)
    {
        return launch<512>(rows, stream, direct<6>, banks, ends, ids, counts, flags, queue, tau, splits, span);
    }
    if (splits == 1)
    {
        return launch<512>(rows, stream, direct<8>, banks, ends, ids, counts, flags, queue, tau, splits, span);
    }
    if (rows <= 256 && splits > 1)
    {
        return launch<512>(rows, stream, compact<12, 16>, banks, ends, ids, counts, flags, queue, tau, splits, span);
    }
    if (splits <= 4)
    {
        return launch<512>(rows, stream, mid<6, 16>, banks, ends, ids, counts, flags, queue, tau, splits, span);
    }
    if (splits <= 8)
    {
        return launch<512>(rows, stream, mid<8, 16>, banks, ends, ids, counts, flags, queue, tau, splits, span);
    }
    if (splits <= 20)
    {
        return launch<512>(rows, stream, compact<12, 16>, banks, ends, ids, counts, flags, queue, tau, splits, span);
    }
    return launch(rows, stream, selectBanks, banks, ends, ids, counts, flags, queue, tau, splits, span);
}

namespace
{
// Sample keys at evenly spaced interval midpoints. Transpose the scale factors into the MMA layout.
template <class Weight>
__global__ void gather(int width, int samples, int4 const* __restrict__ keys, int const* __restrict__ sf,
    int4* __restrict__ shortK, int* __restrict__ sampleScales, int4* __restrict__ banks, int rows, int cols, int m,
    int n, Weight const* __restrict__ weights, float* __restrict__ preparedWeights, int* __restrict__ preparedScales,
    int* __restrict__ counts, float* __restrict__ tau, int* __restrict__ queue, int* __restrict__ flags)
{
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    int idx = blockIdx.x * kThreads + threadIdx.x;
    if (idx < 4 * rows)
    {
        banks[idx / 4 * (cols / 2) + idx % 4] = make_int4(0, 0, 0, 0);
    }
    if (idx < m * 32)
    {
        preparedWeights[idx] = static_cast<float>(weights[idx]) * .5F;
    }
    if (idx < n)
    {
        int p = idx / 128 * 128 + (idx % 4) * 32 + (idx % 128) / 4;
        preparedScales[idx] = p < width ? sf[p] : 0;
    }
    if (idx < m)
    {
        counts[idx] = 0;
        tau[idx] = -INFINITY;
    }
    if (idx == 0)
    {
        queue[0] = 0;
        flags[0] = 0;
    }
    if (idx < samples * 4)
    {
        int pos = ((2 * (idx / 4) + 1) * static_cast<std::int64_t>(width)) / (2 * samples);
        shortK[idx] = keys[pos * 4 + idx % 4];
    }
    if (idx < samples)
    {
        int dst = idx / 128 * 128 + idx % 32 * 4 + idx % 128 / 32;
        int pos = ((2 * idx + 1) * static_cast<std::int64_t>(width)) / (2 * samples);
        sampleScales[dst] = sf[pos];
    }
}
} // namespace

extern "C" int rat_gather(cudaStream_t stream, int width, int samples, int4* keys, int* sf, int4* sk, int* ssf,
    int4* banks, int rows, int cols, int m, int n, int kind, void* weights, float* preparedWeights, int* preparedScales,
    int* counts, float* tau, int* queue, int* flags)
{
    int grid = (max(max(samples * 4, rows * 4), max(m * 32, n)) + kThreads - 1) / kThreads;
    if (kind == 0)
    {
        return launch(grid, stream, gather<float>, width, samples, keys, sf, sk, ssf, banks, rows, cols, m, n,
            static_cast<float*>(weights), preparedWeights, preparedScales, counts, tau, queue, flags);
    }
    if (kind == 1)
    {
        return launch(grid, stream, gather<__nv_bfloat16>, width, samples, keys, sf, sk, ssf, banks, rows, cols, m, n,
            static_cast<__nv_bfloat16*>(weights), preparedWeights, preparedScales, counts, tau, queue, flags);
    }
    if (kind == 2)
    {
        return launch(grid, stream, gather<__half>, width, samples, keys, sf, sk, ssf, banks, rows, cols, m, n,
            static_cast<__half*>(weights), preparedWeights, preparedScales, counts, tau, queue, flags);
    }
    return -1;
}
