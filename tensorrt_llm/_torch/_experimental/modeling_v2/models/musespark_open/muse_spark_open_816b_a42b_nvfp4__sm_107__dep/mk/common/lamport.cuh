/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The Lamport data-as-flag protocol of the TEP megakernel, for single-reader buffers.
//
// Every 32-bit word of a polled buffer starts as kEmpty (0x80000000, FP32 -0.0). A producer
// stores lamport(w): a payload equal to kEmpty is stored as +0, so a stored word is never
// kEmpty. The reader polls exactly the words it reads, with all its loads in flight at once,
// leaves the loop only when the whole warp has its words (warpAll: a lane that exits alone
// splits the warp for the rest of the kernel), and writes kEmpty back after the read
// (self-clear), so the buffer is empty again before its producer's next launch. The payload
// domain must treat -0.0 and +0 alike (an FP32 / BF16 pair whose -0.0 is folded to +0).
//
// Multi-reader readiness needs per-(layer, tile) counters instead.

#pragma once

#include "common/ptx.cuh"

namespace dep_mk
{

constexpr uint32_t kEmpty = 0x80000000u;

__device__ __forceinline__ bool warpAll(bool ok)
{
    return __all_sync(0xffffffffu, ok);
}

__device__ __forceinline__ uint32_t lamport(uint32_t w)
{
    return w == kEmpty ? 0u : w;
}

__device__ __forceinline__ uint4 lamport4(uint4 v)
{
    return make_uint4(lamport(v.x), lamport(v.y), lamport(v.z), lamport(v.w));
}

__device__ __forceinline__ bool full4(uint4 v)
{
    return (v.x != kEmpty) & (v.y != kEmpty) & (v.z != kEmpty) & (v.w != kEmpty);
}

__device__ __forceinline__ uint4 emptyVec()
{
    return make_uint4(kEmpty, kEmpty, kEmpty, kEmpty);
}

// Poll kN 16-byte vectors at a[i] until every lane of the warp holds non-empty words in all of
// them (all loads in flight per round), then clear them (reader self-clear). Whole warp only.
template <int kN>
__device__ __forceinline__ void pollVecs(uint4 (&v)[kN], uint8_t* const (&a)[kN], bool clear = true)
{
    bool ok;
    do
    {
#pragma unroll
        for (int i = 0; i < kN; ++i)
        {
            v[i] = ldPoll128(a[i]);
        }
        ok = true;
#pragma unroll
        for (int i = 0; i < kN; ++i)
        {
            ok &= full4(v[i]);
        }
    } while (!warpAll(ok));
    if (clear)
    {
#pragma unroll
        for (int i = 0; i < kN; ++i)
        {
            st128(a[i], emptyVec());
        }
    }
}

// Wait until a 32-bit counter reaches `target` (acquire); one lane polls, the warp follows.
__device__ __forceinline__ void waitCount(uint32_t const* counter, uint32_t target)
{
    if ((threadIdx.x & 31) == 0)
    {
        while (ldAcquire(counter) < target)
        {
            __nanosleep(32);
        }
    }
    __syncwarp();
}

} // namespace dep_mk
