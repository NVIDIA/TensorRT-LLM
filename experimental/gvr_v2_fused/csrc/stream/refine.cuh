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

#pragma once

#include <cuda_runtime.h>

namespace gvrV2Fused
{
namespace detail
{
constexpr int kBinBits = 9;
constexpr int kBins = 1 << kBinBits;
constexpr int kWarpTotalSlots = 32;
constexpr unsigned kFullWarp = 0xFFFFFFFFU;

struct Crossing
{
    int bin;
    int above;
    int size;
};

struct RefineScratch
{
    alignas(16) int histogram[kBins];
    alignas(16) int warpTotals[kWarpTotalSlots];
    Crossing cut;
    int2 boundary[32];
};

// Map all finite floats to descending keys, preserving every mantissa bit.
__device__ __forceinline__ unsigned descendingKey(int bits)
{
    return static_cast<unsigned>(bits) ^ (bits < 0 ? 0U : 0x7FFFFFFFU);
}

// A standalone CTA processes one row. The inlined epilogue assigns one row to each group of 128 math threads.
template <int Threads>
__device__ __forceinline__ int rowThread()
{
    static_assert(Threads == 128 || Threads == 512);
    if constexpr (Threads == 128)
    {
        return threadIdx.x % 128;
    }
    return threadIdx.x;
}

template <int Threads>
__device__ __forceinline__ void syncRows()
{
    if constexpr (Threads == 128)
    {
        // Barrier 12 includes all four math groups. The producer warps do not participate.
        asm volatile("barrier.cta.sync 12, 512;" ::: "memory");
    }
    else
    {
        __syncthreads();
    }
}

// Replace each bucket count with its initial output cursor. Each warp computes its offset from the warp totals.
template <int Threads>
__device__ __forceinline__ Crossing scan(RefineScratch& scratch, int target)
{
    constexpr int kPerThread = kBins / Threads;
    int const tid = rowThread<Threads>();
    int const lane = tid % 32;
    int const warp = tid / 32;
    auto* const ptr = scratch.histogram + tid * kPerThread;
    int count[kPerThread];
    int total = 0;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i)
    {
        count[i] = ptr[i];
        total += count[i];
    }
    int const warpTotal = __reduce_add_sync(kFullWarp, total);
    if (lane == 0)
    {
        scratch.warpTotals[warp] = warpTotal;
    }
    syncRows<Threads>();
    int const earlier = lane < warp ? scratch.warpTotals[lane] : 0;
    int const base = __reduce_add_sync(kFullWarp, earlier);
    int prefix = total;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2)
    {
        int const lower = __shfl_up_sync(kFullWarp, prefix, delta);
        if (lane >= delta)
        {
            prefix += lower;
        }
    }
    int offset = prefix - total + base;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i)
    {
        ptr[i] = offset;
        if (offset < target && offset + count[i] >= target)
        {
            scratch.cut = {tid * kPerThread + i, offset, count[i]};
        }
        offset += count[i];
    }
    syncRows<Threads>();
    return scratch.cut;
}

template <int Threads>
__device__ __forceinline__ void rankBoundary(RefineScratch const& scratch, int size, int need, int* output)
{
    int const tid = rowThread<Threads>();
    int const lane = tid % 32;
    int const warp = tid / 32;
    if (size == 2 && need == 1)
    {
        if (tid == 0)
        {
            auto const a = scratch.boundary[0];
            auto const b = scratch.boundary[1];
            unsigned const ka = descendingKey(a.x);
            unsigned const kb = descendingKey(b.x);
            output[0] = ka < kb || (ka == kb && a.y < b.y) ? a.y : b.y;
        }
        return;
    }
    int2 const other = scratch.boundary[lane < size ? lane : 0];
    unsigned const key = descendingKey(other.x);
    for (int i = warp; i < size; i += Threads / 32)
    {
        unsigned const current = __shfl_sync(kFullWarp, key, i);
        int const id = __shfl_sync(kFullWarp, other.y, i);
        bool const higher = key < current || (key == current && other.y < id);
        int const rank = __popc(__ballot_sync(kFullWarp, lane < size && higher));
        if (lane == 0 && rank < need)
        {
            output[rank] = id;
        }
    }
}
} // namespace detail
} // namespace gvrV2Fused
