# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Softmax + deterministic top-p renorm of the speculative verify's probs on sm_103 in one launch, compiled at run
time.

The reference this kernel reproduces is two launches: FlashInfer's softmax Map kernel (rows x numSlices CTAs), then a
persistent deterministic top-p renorm (rows x 16 CTAs, the MiniMax-M3 family's TOPP_DET v3 renorm with its keep-all
rule at top_p >= 1) that re-reads the probs from global memory in each phase and sums FlashInfer's 1024 apply chains.
At the verify's shape (8 rows x 200064) both launches are latency bound. Here one launch (rows x 16 co-resident CTAs,
the reference's device-scope barriers and row workspace layout) does both:

* CTA c computes the Map slices c and c + 16 (FlashInfer's slice split) and publishes their partials;
* CTA c owns chains [64c, 64c + 64), i.e. the elements e with (e mod 1024) / 64 == c, loads them once, computes
  their probs and keeps them in registers to the renorm write; its chain sums need no other CTA's elements.

The result is meant to be bit for bit the reference's:

* Map partials: per slice, the Map kernel's per-thread code on the same float4s in the same threads, then the same
  cub block reductions (the max and the final sum of the CTA's two slices reduce as one float2; each component sees
  the scalar reduction's operations in its order, and max is exact);
* the reduce prologue (FlashInfer ``OnlineSoftmaxReduceKernel``) verbatim, on the same partials in the same threads;
* each prob from the raw logit by the renorm's own expression;
* radix passes: integer histograms (order-free, exact) merged as the reference's two-copy merge, the same candidate
  list rule (order-free), and the reference selection (FlashInfer air top-p last-block selection) with every add,
  compare and skip of its two scans in index order;
* apply: chain t (elements t, t + 1024, ... in index order) summed serially from 0 over the kept values, the 1024
  chain sums reduced by the same cub block sum, the same norm and the same renorm write.

``m31_fused_probs.prebuild`` checks the result against the installed sampler overrides before arming it.

Contract: sm_103, fp32, d % 4 == 0, 24576 <= d <= 262144, rows x 16 <= SMs (co-resident CTAs); the caller keeps the
two-step path elsewhere. Compiled with --use_fast_math, as the reference kernels are.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict

import torch

from tensorrt_llm.logger import logger

OP_NAME = "minimax_m31_fused_softmax_topp_one"
WS_OP_NAME = "minimax_m31_fused_softmax_topp_one_ws_bytes"
SUPPORTS_OP_NAME = "minimax_m31_fused_softmax_topp_one_supports"
CTAS_PER_ROW = 16


_CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda/atomic>
#include <cuda/std/limits>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

#include <cub/cub.cuh>

namespace m31_fused_probs_one
{
namespace
{

// ---------------------------------------------------------------------------------------------------------------------
// Vendored from FlashInfer (v0.6.15; identical in v0.6.18): include/flashinfer/utils.cuh (ceil_div, round_up),
// include/flashinfer/sampling.cuh (MaxReduceOp, Float2SoftmaxReduceOp, PartialSoftmaxResult) and
// include/flashinfer/vec_dtypes.cuh (vec_t<float, vec_size>: only the members the kernels below use; cast_load /
// cast_store are the same-type branch of FlashInfer's cast_load_impl / cast_store_impl, i.e. load / store).
// Copyright (c) 2023-2026 by FlashInfer team, licensed under the Apache License, Version 2.0. Copied verbatim
// (formatting kept) so that the element order, the float4 accesses and the reduction operators are FlashInfer's own;
// FlashInfer's headers are not on the TensorRT-LLM C++ include path.
// ---------------------------------------------------------------------------------------------------------------------
namespace fi
{
// clang-format off
#define FLASHINFER_INLINE inline __attribute__((always_inline)) __device__

template <typename T1, typename T2>
__forceinline__ __device__ __host__ constexpr T1 ceil_div(const T1 x, const T2 y) noexcept {
  return (x + y - 1) / y;
}

template <typename T1, typename T2>
__forceinline__ __device__ __host__ constexpr T1 round_up(const T1 x, const T2 y) noexcept {
  return ceil_div(x, y) * y;
}

using MaxReduceOp = cuda::maximum<>;

struct Float2SoftmaxReduceOp {
  __device__ __forceinline__ float2 operator()(const float2& a, const float2& b) const {
    if (isinf(a.x)) return b;
    if (isinf(b.x)) return a;

    float new_max = max(a.x, b.x);
    float new_denom = a.y * __expf(a.x - new_max) + b.y * __expf(b.x - new_max);
    return make_float2(new_max, new_denom);
  }
};

struct PartialSoftmaxResult {
  float max_val;
  float denominator;
};

template <typename float_t, size_t vec_size>
struct vec_t;

// float x 4 or more
template <size_t vec_size>
struct vec_t<float, vec_size> {
  static_assert(vec_size % 4 == 0, "Invalid vector size");
  float4 data[vec_size / 4];

  FLASHINFER_INLINE float& operator[](size_t i) { return ((float*)(data))[i]; }
  FLASHINFER_INLINE const float& operator[](size_t i) const { return ((const float*)(data))[i]; }
  FLASHINFER_INLINE void fill(float val) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      data[i] = make_float4(val, val, val, val);
    }
  }
  FLASHINFER_INLINE void load(const float* ptr) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      data[i] = ((float4*)ptr)[i];
    }
  }
  FLASHINFER_INLINE void store(float* ptr) const {
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      ((float4*)ptr)[i] = data[i];
    }
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T* ptr) {
    static_assert(std::is_same_v<T, float>, "only the same-type branch of cast_load_impl is vendored");
    load(ptr);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T* ptr) const {
    static_assert(std::is_same_v<T, float>, "only the same-type branch of cast_store_impl is vendored");
    store(ptr);
  }
};

#undef FLASHINFER_INLINE
// clang-format on
} // namespace fi

// ---------------------------------------------------------------------------------------------------------------------
// Vendored from FlashInfer, include/flashinfer/air_top_p.cuh (FlashInfer v0.6.15; identical in v0.6.18), namespace
// flashinfer::sampling::air_top_p. Copyright (c) 2026 by FlashInfer team, licensed under the Apache License,
// Version 2.0. Copied verbatim (only the pieces this kernel uses; formatting kept) so that the bucket keys, masks
// and the deterministic histogram -> float conversion are FlashInfer's own; FlashInfer's headers are not on the
// TensorRT-LLM C++ include path.
// ---------------------------------------------------------------------------------------------------------------------
namespace fi_air_top_p
{
// clang-format off
static constexpr int BITS_PER_PASS = 11;
static constexpr int NUM_BUCKETS = 1 << BITS_PER_PASS;

template <typename T>
static constexpr int NUM_PASSES = (sizeof(T) * 8 + BITS_PER_PASS - 1) / BITS_PER_PASS;

template <typename T>
__device__ int constexpr calcStartBit(int pass) {
  int startBit = static_cast<int>(sizeof(T) * 8) - (pass + 1) * BITS_PER_PASS;
  return startBit < 0 ? 0 : startBit;
}

template <typename T>
__device__ uint32_t constexpr calcMask(int pass) {
  int numBits = calcStartBit<T>(pass - 1) - calcStartBit<T>(pass);
  return (1 << numBits) - 1;
}

template <typename T>
__device__ typename cub::Traits<T>::UnsignedBits twiddleIn(T key, bool selectMin) {
  auto bits = reinterpret_cast<typename cub::Traits<T>::UnsignedBits&>(key);
  bits = cub::Traits<T>::TwiddleIn(bits);
  if (!selectMin) bits = ~bits;
  return bits;
}

template <typename T>
__device__ T twiddleOut(typename cub::Traits<T>::UnsignedBits bits, bool selectMin) {
  if (!selectMin) bits = ~bits;
  bits = cub::Traits<T>::TwiddleOut(bits);
  return reinterpret_cast<T&>(bits);
}

__device__ inline uint32_t calcMantissa(float value) {
  union {
    uint32_t bits;
    float value;
  } input;
  input.value = value;
  constexpr uint32_t numMantissa = 23;
  return input.bits & ((1u << numMantissa) - 1);
}

__device__ inline uint32_t calcExponent(float value) {
  union {
    uint32_t bits;
    float value;
  } input;
  input.value = value;
  constexpr uint32_t numMantissa = 23;
  return input.bits & ~((1u << numMantissa) - 1);
}

__device__ inline float calcFloatValue(uint32_t count, uint32_t exponent, uint64_t bitSum) {
  constexpr uint32_t numTotalBits = 64;
  constexpr uint32_t numMantissa = 23;
  uint64_t extraInMantissa = (bitSum >> numMantissa);
  extraInMantissa = (exponent == 0) ? extraInMantissa : extraInMantissa + count;
  uint32_t numExtra = numTotalBits - __clzll(extraInMantissa);
  int numNorm = (exponent == 0) ? 0 : -1;
  exponent = exponent + ((numExtra + numNorm) << numMantissa);
  uint32_t mantissa;
  if (extraInMantissa != 0) {
    int numMove = numMantissa - (numExtra - 1);
    uint32_t mask = (1u << (numExtra - 1)) - 1;
    extraInMantissa = extraInMantissa & mask;
    if (numMove > 0) {
      extraInMantissa = extraInMantissa << numMove;
      mask = (1u << numMantissa) - 1;
      mantissa = ((bitSum & mask) >> (numExtra - 1)) | extraInMantissa;
    } else {
      mantissa = extraInMantissa >> (-1 * numMove);
    }
  } else {
    mantissa = bitSum;
  }
  uint32_t bitFloat = exponent | mantissa;
  return reinterpret_cast<float&>(bitFloat);
}

// clang-format on
} // namespace fi_air_top_p

// ---------------------------------------------------------------------------------------------------------------------
// End of the vendored FlashInfer code.
// ---------------------------------------------------------------------------------------------------------------------

namespace fa = fi_air_top_p;
namespace cg = cooperative_groups;

constexpr int kThreads = 1024;                 // the reference kernels' block size (Map and renorm)
constexpr uint32_t kMapVec = 4;
constexpr int kBuckets = fa::NUM_BUCKETS;      // 2048
constexpr int kPasses = fa::NUM_PASSES<float>; // 3
constexpr int kCopies = 4;                     // privatized pass histograms
constexpr int kG = 16;                         // CTAs per row
constexpr int kChainsPerCta = kThreads / kG;   // 64: CTA c owns chains [64c, 64c + 64)
constexpr int kRunVecs = kChainsPerCta / 4;    // float4s of one CTA's run in a 1024-element block
constexpr int kVecs = 4;                       // float4s per thread: M x 16 <= 4096, i.e. d <= 262144
constexpr int kSlice = 8192;                   // FlashInfer OnlineSoftmax DEFAULT_SLICE_SIZE
constexpr int kSlicesPerCta = 2;               // Map slices c and c + 16: numSlices <= 32
constexpr int kItersPerSlice = 2;              // ceil(8192 / (1024 x 4))
constexpr int kMapVecs = kSlicesPerCta * kItersPerSlice;
constexpr int kScratchBytes = 32768;
constexpr size_t kDynSmemBytes = static_cast<size_t>(kCopies) * kBuckets * 3 * sizeof(unsigned); // 96 KB
constexpr int kCandMax = (kCopies - 1) * kBuckets * 3;                                               // 18432
constexpr int kSyncMap = kPasses + 1;          // the Map partials' barrier
constexpr int kSyncs = kPasses + 2;
constexpr int kMaxRuns = kVecs * kThreads / kRunVecs; // 256
constexpr int kUnroll = 4;

static_assert(kPasses == 3, "float radix passes");
static_assert(static_cast<size_t>(kMaxRuns) * kChainsPerCta * sizeof(float) <= kDynSmemBytes, "stage fits");


// One row's persistent state. Zero once; every launch leaves it zeroed except the arrival counters, which only grow.
struct __align__(16) RowWorkspace
{
    unsigned long long hist[kPasses][kBuckets];
    int cnt[kPasses][kBuckets];
    float chain[kThreads]; // the norm's 32 warp sums (first 32 entries)
    unsigned long long arrive[kSyncs];
    float cand[kCandMax];
    unsigned nCand;
    int pad[3];
    fi::PartialSoftmaxResult part[kG * kSlicesPerCta];
};

struct Float2MaxOp
{
    __device__ __forceinline__ float2 operator()(float2 const& a, float2 const& b) const
    {
        fi::MaxReduceOp const op{};
        return make_float2(op(a.x, b.x), op(a.y, b.y));
    }
};

struct Float4MaxOp
{
    __device__ __forceinline__ float4 operator()(float4 const& a, float4 const& b) const
    {
        fi::MaxReduceOp const op{};
        return make_float4(op(a.x, b.x), op(a.y, b.y), op(a.z, b.z), op(a.w, b.w));
    }
};

struct Float2SumOp
{
    __device__ __forceinline__ float2 operator()(float2 const& a, float2 const& b) const
    {
        return make_float2(a.x + b.x, a.y + b.y);
    }
};

// An opaque copy: the renorm's softmax transform is compiled from the raw logit, as in the reference renorm kernel.
__device__ __forceinline__ float opaque(float x)
{
    asm volatile("" : "+f"(x));
    return x;
}

// The reference barrier (TOPP_DET v3): each CTA adds kThreads / G, so every launch adds exactly kThreads per sync it runs.
// The CTA's writes are ordered by __syncthreads and then by thread 0's device-scope release fence before its arrival
// (cumulative), and the waiting is thread 0's acquire loads then __syncthreads: a fence in one thread instead of all.
__device__ __forceinline__ void allArrive(RowWorkspace* w, int G, int si)
{
    __syncthreads();
    if (threadIdx.x == 0)
    {
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_device);
        unsigned long long const step = static_cast<unsigned long long>(kThreads / G);
        unsigned long long const old = atomicAdd(&w->arrive[si], step);
        unsigned long long const target = (old / kThreads + 1) * kThreads;
        cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> ref(w->arrive[si]);
        while (ref.load(cuda::memory_order_acquire) < target)
        {
        }
    }
    __syncthreads();
}

// CTA 0 clears pass `pass`'s global histograms once every CTA of the row has finished reading them (as the reference does).
__device__ __forceinline__ void clearPass(RowWorkspace* w, int pass)
{
    if (blockIdx.x == 0)
    {
        for (int i = threadIdx.x; i < kBuckets; i += blockDim.x)
        {
            w->hist[pass][i] = 0;
            w->cnt[pass][i] = 0;
        }
    }
}

// The reference renorm's split 32-bit histogram add (histAdd2), verbatim.
__device__ __forceinline__ void histAdd2(
    float x, bool valid, int pass, unsigned kbits, int sb, uint32_t mask, int psb, int lane, unsigned* myCopy)
{
    auto const bits = fa::twiddleIn(x, false);
    bool const ok = valid && (pass == 0 || ((bits >> psb) << psb) == kbits);
    int const b = ok ? static_cast<int>((bits >> sb) & mask) : -1;
    unsigned const m = ok ? fa::calcMantissa(x) : 0u;
    int const b0 = __shfl_sync(0xffffffffu, b, 0);
    if (__all_sync(0xffffffffu, b == b0))
    {
        if (b0 >= 0)
        {
            unsigned const sl = __reduce_add_sync(0xffffffffu, m & 0xFFFu);
            unsigned const sh = __reduce_add_sync(0xffffffffu, m >> 12);
            if (lane == 0)
            {
                atomicAdd(myCopy + b0, 32u);
                atomicAdd(myCopy + kBuckets + b0, sl);
                atomicAdd(myCopy + 2 * kBuckets + b0, sh);
            }
        }
    }
    else if (ok)
    {
        atomicAdd(myCopy + b, 1u);
        atomicAdd(myCopy + kBuckets + b, m & 0xFFFu);
        atomicAdd(myCopy + 2 * kBuckets + b, m >> 12);
    }
}

// The reference warp-aggregated append of pass 0's threshold-bucket members to the row's candidate list, verbatim.
__device__ __forceinline__ void candAppend(
    float x, bool valid, unsigned kbits, int sb0, int lane, RowWorkspace* w, int cap)
{
    bool const match = valid && (((fa::twiddleIn(x, false) >> sb0) << sb0) == kbits);
    unsigned const bal = __ballot_sync(0xffffffffu, match);
    if (bal)
    {
        int const leader = __ffs(bal) - 1;
        unsigned base = 0;
        if (lane == leader)
        {
            base = atomicAdd(&w->nCand, static_cast<unsigned>(__popc(bal)));
        }
        base = __shfl_sync(0xffffffffu, base, leader);
        if (match)
        {
            unsigned const pos = base + __popc(bal & ((1u << lane) - 1u));
            if (pos < static_cast<unsigned>(cap))
            {
                w->cand[pos] = x;
            }
        }
    }
}

// FlashInfer's last-block selection (air_top_p.cuh AirTopPRenormRadixKernel, IsDeterministic branch) on the row's
// integer histograms of `pass` (kGlobal: the row workspace's, read with __ldcg): the reference selectPassOn with the same histogram ->
// float conversion, the same warp and block reductions and the same two walks; only how the walks are evaluated
// differs (see below): every partial sum and every compare is the reference loop's.
template <bool kGlobal>
__device__ __forceinline__ void selectPass(unsigned long long const* hist, int const* cnt, int pass, float p,
    float* histVal, int* cntS, float* sSum, unsigned* sKbits)
{
    constexpr int WARP_SIZE = 32;
    constexpr int WARP_COUNT = kBuckets / WARP_SIZE;
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    __shared__ __align__(16) float warpSum[WARP_COUNT];
    __shared__ cuda::atomic<float, cuda::thread_scope_block> blockSum;
    for (int i = threadIdx.x; i < kBuckets; i += blockDim.x)
    {
        unsigned long long value = kGlobal ? __ldcg(&hist[i]) : hist[i];
        int count = kGlobal ? __ldcg(&cnt[i]) : cnt[i];
        cntS[i] = count;
        if (count != 0)
        {
            uint32_t sb = fa::calcStartBit<float>(pass);
            uint32_t bv = *sKbits;
            if (pass == 0)
            {
                bv = i << sb;
            }
            histVal[i] = fa::calcFloatValue(
                static_cast<uint32_t>(count), fa::calcExponent(fa::twiddleOut<float>(bv, false)), value);
        }
        else
        {
            histVal[i] = 0.0f;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kBuckets; i += blockDim.x)
    {
        cg::reduce_store_async(warp, warpSum + i / WARP_SIZE, histVal[i], cg::plus<float>{});
    }
    __syncthreads();
    if (threadIdx.x < WARP_SIZE)
    {
        cg::reduce_store_async(warp, blockSum, warpSum[threadIdx.x], cg::plus<float>{});
        cg::reduce_update_async(warp, blockSum, warpSum[threadIdx.x + WARP_SIZE], cg::plus<float>{});
    }
    __syncthreads();
    // The reference walk (thread 0):
    //   for (i = 0; i < 64; i++) if (warpSum[i]) { targetStep = i; if ((prev + warpSum[i]) >= currentSum) break;
    //                                               prev += warpSum[i]; }
    //   for (i = targetStep * 32; i < 2048; i++) if (cntS[i]) { targetIdx = i;
    //                                               if ((prev + histVal[i]) >= currentSum) break; prev += histVal[i]; }
    // Its running sum before index i is the in-order sum of the values before i (a skipped zero adds +0.0f to a
    // non-negative sum, which changes nothing): lane 0 computes those prefixes as one chain of adds into shared memory,
    // then the warp evaluates every index's test (prefix + value >= currentSum, the same add) at once and takes the
    // first index that passes, as the break does. The rest of the second walk (past the target warp) is the reference
    // loop.
    __shared__ float pre[WARP_COUNT + 1];
    if (threadIdx.x < WARP_SIZE)
    {
        int const lane = threadIdx.x;
        // blockSum is complete after the __syncthreads above: a relaxed load reads the same value.
        float const currentSum = pass == 0 ? blockSum.load(cuda::std::memory_order_relaxed) * p : *sSum;
        if (lane == 0)
        {
            float run = 0.0f;
#pragma unroll
            for (int q = 0; q < WARP_COUNT / 4; q++)
            {
                float4 const v4 = reinterpret_cast<float4 const*>(warpSum)[q];
                pre[4 * q] = run;
                run = run + v4.x;
                pre[4 * q + 1] = run;
                run = run + v4.y;
                pre[4 * q + 2] = run;
                run = run + v4.z;
                pre[4 * q + 3] = run;
                run = run + v4.w;
            }
            pre[WARP_COUNT] = run;
        }
        __syncwarp();
        float const w0 = warpSum[lane], w1 = warpSum[lane + WARP_SIZE];
        unsigned const nz0 = __ballot_sync(0xffffffffu, w0 != 0.0f || w0 != w0);
        unsigned const nz1 = __ballot_sync(0xffffffffu, w1 != 0.0f || w1 != w1);
        // `if (w)` is true for any non-zero or NaN value.
        unsigned const hit0 = __ballot_sync(0xffffffffu, (w0 != 0.0f || w0 != w0) && (pre[lane] + w0) >= currentSum);
        unsigned const hit1
            = __ballot_sync(0xffffffffu, (w1 != 0.0f || w1 != w1) && (pre[lane + WARP_SIZE] + w1) >= currentSum);
        unsigned long long const nz = (static_cast<unsigned long long>(nz1) << 32) | nz0;
        unsigned long long const hit = (static_cast<unsigned long long>(hit1) << 32) | hit0;
        int targetStep;
        float prev;
        if (hit != 0ull)
        {
            targetStep = __ffsll(static_cast<long long>(hit)) - 1;
            prev = pre[targetStep];
        }
        else
        {
            targetStep = nz != 0ull ? 63 - __clzll(static_cast<long long>(nz)) : 0;
            prev = pre[WARP_COUNT];
        }
        // The second walk over the target warp's 32 buckets (histVal is 0.0f where cntS is 0).
        int const i0 = targetStep * WARP_SIZE;
        __syncwarp();
        if (lane == 0)
        {
            float run = prev;
#pragma unroll
            for (int q = 0; q < WARP_SIZE / 4; q++)
            {
                float4 const h4 = reinterpret_cast<float4 const*>(histVal + i0)[q];
                pre[4 * q] = run;
                run = run + h4.x;
                pre[4 * q + 1] = run;
                run = run + h4.y;
                pre[4 * q + 2] = run;
                run = run + h4.z;
                pre[4 * q + 3] = run;
                run = run + h4.w;
            }
            pre[WARP_SIZE] = run;
        }
        __syncwarp();
        float const h = histVal[i0 + lane];
        int const c = cntS[i0 + lane];
        unsigned const nzc = __ballot_sync(0xffffffffu, c != 0);
        unsigned const hitc = __ballot_sync(0xffffffffu, c != 0 && (pre[lane] + h) >= currentSum);
        if (lane == 0)
        {
            int targetIdx = 0;
            if (hitc != 0u)
            {
                targetIdx = i0 + __ffs(static_cast<int>(hitc)) - 1;
                prev = pre[targetIdx - i0];
            }
            else
            {
                if (nzc != 0u)
                {
                    targetIdx = i0 + 31 - __clz(static_cast<int>(nzc));
                }
                prev = pre[WARP_SIZE];
                for (int i = i0 + WARP_SIZE; i < kBuckets; i++)
                {
                    if (cntS[i])
                    {
                        targetIdx = i;
                        if ((prev + histVal[i]) >= currentSum)
                        {
                            break;
                        }
                        prev += histVal[i];
                    }
                }
            }
            *sSum = currentSum - prev;
            unsigned kb = pass == 0 ? 0u : *sKbits;
            *sKbits = kb | (static_cast<unsigned>(targetIdx) << fa::calcStartBit<float>(pass));
        }
    }
    __syncthreads();
}


// One launch per call, rows x 16 CTAs (co-resident, as the reference renorm requires), meeting at the reference's
// device-scope barriers. The arithmetic is the reference pair's (FlashInfer's softmax Map kernel, then the
// deterministic renorm with two-copy histograms): each value is computed by the same expression from the same operands, every
// float reduction runs in the same order, and only integer (order-free) sums and data placement change. CTA c computes
// the Map slices c and c + 16, and owns chains [64c, 64c + 64): the elements e with (e mod 1024) / 64 == c, which it
// holds in registers from the softmax transform to the renorm write. See the module docstring.
template <bool kPdl>
__global__ void __launch_bounds__(kThreads, 1) fusedSoftmaxToppOneKernel(float const* __restrict__ logits,
    float* __restrict__ out, float const* __restrict__ topP, float const* __restrict__ temps, int d, int numSlices,
    RowWorkspace* ws, int keepAllAtOne)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __shared__ __align__(16) unsigned char smem[kScratchBytes];
    extern __shared__ __align__(16) unsigned char dyn[];
    unsigned* c32 = reinterpret_cast<unsigned*>(dyn);
    int const row = blockIdx.y;
    int const G = gridDim.x; // kG
    int const cta = blockIdx.x;
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    RowWorkspace* w = ws + row;
    float const* rowIn = logits + static_cast<size_t>(row) * d;
    float* rowOut = out + static_cast<size_t>(row) * d;
    int const mRuns = (d + kThreads - 1) / kThreads;
    __shared__ float sSum;
    __shared__ unsigned sKbits;
    if (tid == 0)
    {
        sSum = 0.0f;
        sKbits = 0u;
    }
    if constexpr (kPdl)
    {
        cudaGridDependencySynchronize();
    }
    __syncthreads();

    // This CTA's elements: float4 f = tid + 1024 u is run m = f / 16, float4 q = f % 16 of it, element
    // e = 1024 m + 64 c + 4 q. And its Map slices' float4s, as the Map kernel's threads read them.
    float4 x[kVecs];
    bool vld[kVecs];
#pragma unroll
    for (int u = 0; u < kVecs; ++u)
    {
        int const f = tid + kThreads * u;
        int const e = (f / kRunVecs) * kThreads + cta * kChainsPerCta + 4 * (f % kRunVecs);
        vld[u] = f / kRunVecs < mRuns && e < d;
        x[u] = vld[u] ? *reinterpret_cast<float4 const*>(rowIn + e) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    uint32_t const ud = static_cast<uint32_t>(d);
    uint32_t const nsl = static_cast<uint32_t>(numSlices);
    uint32_t const vec_alignment_elems = alignof(fi::vec_t<float, kMapVec>) / sizeof(float);
    uint32_t const slice_stride = fi::round_up(fi::ceil_div(ud, nsl), vec_alignment_elems);
    uint32_t sliceSize[kSlicesPerCta];
    float4 y[kMapVecs];
    bool yv[kMapVecs];
#pragma unroll
    for (int s = 0; s < kSlicesPerCta; ++s)
    {
        uint32_t const by = static_cast<uint32_t>(cta + s * G);
        uint32_t const slice_start = by * slice_stride;
        bool const have = by < nsl && slice_start < ud;
        sliceSize[s] = have ? min((by + 1) * slice_stride, ud) - slice_start : 0u;
#pragma unroll
        for (int i = 0; i < kItersPerSlice; ++i)
        {
            int const v = s * kItersPerSlice + i;
            yv[v] = have && (i * kThreads + tid) * kMapVec < sliceSize[s];
            y[v] = yv[v] ? *reinterpret_cast<float4 const*>(rowIn + slice_start + (i * kThreads + tid) * kMapVec)
                         : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    float const temperature = temps[row];
    float const p = topP[row];

    // ---- Map (FlashInfer OnlineSoftmaxMapKernel<1024, 4, float>) for both slices at once: the per-thread code is the
    // Map kernel's, per slice; the block max and the final block sum reduce both slices' values as one float2 (each
    // component sees the scalar reduction's operations in its order; max is exact).
    {
        const float inv_temp = (temperature == 0.f) ? 0.f : 1.f / temperature;
        __shared__ typename cub::BlockReduce<float2, kThreads>::TempStorage reduce2;
        __shared__ typename cub::BlockReduce<float4, kThreads>::TempStorage reduce4;
        __shared__ float2 s_den2;
        __shared__ float4 s_max4;
        float running_max[kSlicesPerCta];
        float threadlocal_running_denominator[kSlicesPerCta];
#pragma unroll
        for (int s = 0; s < kSlicesPerCta; ++s)
        {
            running_max[s] = -cuda::std::numeric_limits<float>::infinity();
            threadlocal_running_denominator[s] = 0.0f;
        }
        uint32_t const iters0 = fi::ceil_div(sliceSize[0], kThreads * kMapVec);
        uint32_t const iters1 = fi::ceil_div(sliceSize[1], kThreads * kMapVec);
        uint32_t const iters = max(iters0, iters1);
        // The per-iteration block maxes do not depend on earlier iterations: all four (two slices x two iterations)
        // reduce in one float4 max (exact), then each iteration's update runs in order with its own.
        fi::vec_t<float, kMapVec> logits_vec[kItersPerSlice][kSlicesPerCta];
        float thread_max[kItersPerSlice][kSlicesPerCta];
#pragma unroll
        for (uint32_t i = 0; i < kItersPerSlice; ++i)
        {
#pragma unroll
            for (int s = 0; s < kSlicesPerCta; ++s)
            {
                logits_vec[i][s].fill(-cuda::std::numeric_limits<float>::infinity());
                int const v = s * kItersPerSlice + static_cast<int>(i);
                if (yv[v])
                {
                    logits_vec[i][s].data[0] = y[v];
                }
                thread_max[i][s] = -cuda::std::numeric_limits<float>::infinity();
#pragma unroll
                for (uint32_t j = 0; j < kMapVec; ++j)
                {
                    logits_vec[i][s][j] *= inv_temp;
                    thread_max[i][s] = max(thread_max[i][s], logits_vec[i][s][j]);
                }
            }
        }
        float4 block_max4 = cub::BlockReduce<float4, kThreads>(reduce4).Reduce(
            make_float4(thread_max[0][0], thread_max[0][1], thread_max[1][0], thread_max[1][1]), Float4MaxOp{});
        if (tid == 0)
            s_max4 = block_max4;
        __syncthreads();
        block_max4 = s_max4;
        float const block_maxes_all[kItersPerSlice][kSlicesPerCta]
            = {{block_max4.x, block_max4.y}, {block_max4.z, block_max4.w}};
#pragma unroll
        for (uint32_t i = 0; i < kItersPerSlice; ++i)
        {
            if (i < iters)
            {
#pragma unroll
                for (int s = 0; s < kSlicesPerCta; ++s)
                {
                    float const block_max = block_maxes_all[i][s];
                    uint32_t const its = s == 0 ? iters0 : iters1;
                    // if block_max is -inf, then this block contains all -inf values, so we can skip updating
                    if (i < its && !isinf(block_max))
                    {
                        float threadlocal_sum = 0.0f;
#pragma unroll
                        for (uint32_t j = 0; j < kMapVec; ++j)
                        {
                            threadlocal_sum += __expf(logits_vec[i][s][j] - block_max);
                        }
                        float new_max = max(running_max[s], block_max);
                        threadlocal_running_denominator[s]
                            = threadlocal_running_denominator[s] * __expf(running_max[s] - new_max)
                            + threadlocal_sum * __expf(block_max - new_max);
                        running_max[s] = new_max;
                    }
                }
            }
        }
        float2 running_denominator2 = cub::BlockReduce<float2, kThreads>(reduce2).Reduce(
            make_float2(threadlocal_running_denominator[0], threadlocal_running_denominator[1]), Float2SumOp{});
        if (tid == 0)
            s_den2 = running_denominator2;
        __syncthreads();
        running_denominator2 = s_den2;
        if (tid == 0)
        {
            if (sliceSize[0] != 0)
            {
                w->part[cta] = {running_max[0], running_denominator2.x};
            }
            if (sliceSize[1] != 0)
            {
                w->part[cta + G] = {running_max[1], running_denominator2.y};
            }
        }
    }
    allArrive(w, G, kSyncMap);

    // ---- Reduce prologue (FlashInfer OnlineSoftmaxReduceKernel<1024, 4, float>), verbatim, on the row's partials.
    float inv_temp = 0.0f;
    float final_max = 0.0f;
    float inv_denominator = 0.0f;
    {
        inv_temp = (temperature == 0.f) ? 0.f : 1.f / temperature;
        // numSlices <= 32: only warp 0 holds partials. Its warp reduction is the block reduction's first warp
        // aggregate; the other 31 are reduce_op over (-inf, 0) = (-inf, 0), and reduce_op(t, (-inf, 0)) is (-inf, 0)
        // when t.x is infinite and t otherwise, so the block result is that, computed without the other warps.
        __shared__ typename cub::WarpReduce<float2>::TempStorage reducePair;
        __shared__ float sMax, sDen;
        const fi::Float2SoftmaxReduceOp reduce_op;
        if (tid < 32)
        {
            float2 thread_aggregate = make_float2(-cuda::std::numeric_limits<float>::infinity(), 0.0f);
            for (uint32_t i = tid; i < static_cast<uint32_t>(numSlices); i += kThreads)
            {
                fi::PartialSoftmaxResult partial;
                partial.max_val = __ldcg(&w->part[i].max_val);
                partial.denominator = __ldcg(&w->part[i].denominator);
                float2 partial_pair = make_float2(partial.max_val, partial.denominator);
                thread_aggregate = reduce_op(thread_aggregate, partial_pair);
            }
            float2 block_result = cub::WarpReduce<float2>(reducePair).Reduce(thread_aggregate, reduce_op);
            if (tid == 0)
            {
                if (isinf(block_result.x))
                {
                    block_result = make_float2(-cuda::std::numeric_limits<float>::infinity(), 0.0f);
                }
                sMax = block_result.x;
                sDen = block_result.y;
            }
        }
        __syncthreads();
        final_max = sMax;
        inv_denominator = 1.0f / sDen;
        __syncthreads();
    }
    bool const keepAll = keepAllAtOne != 0 && p >= 1.0f;

    // ---- The renorm's softmax transform (pass 0's, from the raw logit): x now holds the probs.
#pragma unroll
    for (int u = 0; u < kVecs; ++u)
    {
        float lv[4] = {opaque(x[u].x), opaque(x[u].y), opaque(x[u].z), opaque(x[u].w)};
        float pv[4];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
        {
            lv[jj] *= inv_temp;
            float pr = __expf(static_cast<float>(lv[jj]) - final_max) * inv_denominator;
            pv[jj] = static_cast<float>(pr);
        }
        x[u] = make_float4(pv[0], pv[1], pv[2], pv[3]);
    }

    // ---- Radix passes (the reference renorm's, kHist 2), on the registers.
    unsigned kbits = 0;
    for (int pass = 0; pass < (keepAll ? 0 : kPasses); ++pass)
    {
        for (int i = tid; i < kCopies * kBuckets * 3; i += kThreads)
        {
            c32[i] = 0u;
        }
        __syncthreads();
        unsigned* myC32 = c32 + ((tid >> 5) % kCopies) * kBuckets * 3;
        int const sb = fa::calcStartBit<float>(pass);
        uint32_t const mask = fa::calcMask<float>(pass);
        int const psb = pass == 0 ? 0 : fa::calcStartBit<float>(pass - 1);
#pragma unroll
        for (int u = 0; u < kVecs; ++u)
        {
            histAdd2(x[u].x, vld[u], pass, kbits, sb, mask, psb, lane, myC32);
            histAdd2(x[u].y, vld[u], pass, kbits, sb, mask, psb, lane, myC32);
            histAdd2(x[u].z, vld[u], pass, kbits, sb, mask, psb, lane, myC32);
            histAdd2(x[u].w, vld[u], pass, kbits, sb, mask, psb, lane, myC32);
        }
        __syncthreads();
        unsigned long long* hs = reinterpret_cast<unsigned long long*>(smem);           // 16 KB
        int* cs = reinterpret_cast<int*>(smem + kBuckets * sizeof(unsigned long long)); // 8 KB
        for (int i = tid; i < kBuckets; i += kThreads)
        {
            unsigned long long h = 0;
            int c = 0;
#pragma unroll
            for (int k = 0; k < kCopies; ++k)
            {
                unsigned const* ck = c32 + k * kBuckets * 3;
                h += (static_cast<unsigned long long>(ck[2 * kBuckets + i]) << 12)
                    + static_cast<unsigned long long>(ck[kBuckets + i]);
                c += static_cast<int>(ck[i]);
            }
            hs[i] = h;
            cs[i] = c;
        }
        __syncthreads();
        for (int i = tid; i < kBuckets; i += kThreads)
        {
            if (hs[i] != 0)
            {
                atomicAdd(&w->hist[pass][i], hs[i]);
            }
            if (cs[i] != 0)
            {
                atomicAdd(&w->cnt[pass][i], cs[i]);
            }
        }
        allArrive(w, G, pass);
        if (pass > 0)
        {
            clearPass(w, pass - 1); // every CTA finished selecting pass - 1 before arriving here
        }
        selectPass<true>(w->hist[pass], w->cnt[pass], pass, p, reinterpret_cast<float*>(smem),
            reinterpret_cast<int*>(smem + kBuckets * sizeof(float)), &sSum, &sKbits);
        kbits = sKbits;
        if (pass == 0)
        {
            int const sb0 = fa::calcStartBit<float>(0);
            int const nCand = reinterpret_cast<int const*>(smem + kBuckets * sizeof(float))[kbits >> sb0];
            if (nCand <= kCandMax)
            {
#pragma unroll
                for (int u = 0; u < kVecs; ++u)
                {
                    candAppend(x[u].x, vld[u], kbits, sb0, lane, w, kCandMax);
                    candAppend(x[u].y, vld[u], kbits, sb0, lane, w, kCandMax);
                    candAppend(x[u].z, vld[u], kbits, sb0, lane, w, kCandMax);
                    candAppend(x[u].w, vld[u], kbits, sb0, lane, w, kCandMax);
                }
                allArrive(w, G, 1);
                clearPass(w, 0); // every CTA finished selecting pass 0 before arriving here
                float* candS = reinterpret_cast<float*>(c32 + 3 * kBuckets);
                for (int i = tid; i < nCand; i += kThreads)
                {
                    candS[i] = __ldcg(&w->cand[i]);
                }
                __syncthreads();
                for (int lp = 1; lp < kPasses; ++lp)
                {
                    for (int i = tid; i < kBuckets; i += kThreads)
                    {
                        c32[i] = 0u;
                        c32[kBuckets + i] = 0u;
                        c32[2 * kBuckets + i] = 0u;
                    }
                    __syncthreads();
                    int const lsb = fa::calcStartBit<float>(lp);
                    uint32_t const lmask = fa::calcMask<float>(lp);
                    int const lpsb = fa::calcStartBit<float>(lp - 1);
                    for (int i = tid; i < nCand; i += kThreads)
                    {
                        float const xv = candS[i];
                        auto const bits = fa::twiddleIn(xv, false);
                        if (((bits >> lpsb) << lpsb) == kbits)
                        {
                            int const b = static_cast<int>((bits >> lsb) & lmask);
                            unsigned const m = fa::calcMantissa(xv);
                            atomicAdd(c32 + b, 1u);
                            atomicAdd(c32 + kBuckets + b, m & 0xFFFu);
                            atomicAdd(c32 + 2 * kBuckets + b, m >> 12);
                        }
                    }
                    __syncthreads();
                    unsigned long long* h64
                        = reinterpret_cast<unsigned long long*>(smem + 2 * kBuckets * sizeof(float));
                    for (int i = tid; i < kBuckets; i += kThreads)
                    {
                        h64[i] = (static_cast<unsigned long long>(c32[2 * kBuckets + i]) << 12)
                            + static_cast<unsigned long long>(c32[kBuckets + i]);
                    }
                    __syncthreads();
                    selectPass<false>(h64, reinterpret_cast<int const*>(c32), lp, p, reinterpret_cast<float*>(smem),
                        reinterpret_cast<int*>(smem + kBuckets * sizeof(float)), &sSum, &sKbits);
                    kbits = sKbits;
                }
                break;
            }
        }
    }

    // ---- Apply (FlashInfer AirTopPRenormApplyKernel): the threshold; this CTA's 64 chain sums of the kept values in
    // FlashInfer's order (chain t: elements t, t + 1024, ..., in index order, from 0), staged as [run][64] in shared
    // memory; the cub block sum of the 1024 chains; the renorm write.
    float const thr = keepAll ? -INFINITY : fa::twiddleOut<float>(kbits, false);
    // Staged as [run][64]: the kept values, with 0.0f for a value the chain skips (below the threshold, or past d).
    // Adding +0.0f leaves the chain sum (+0.0f or positive) unchanged, so each chain is the reference's
    // `if (i < d && val >= thr) acc += val` over m in order, as one chain of adds.
    float4* stage4 = reinterpret_cast<float4*>(dyn);
#pragma unroll
    for (int u = 0; u < kVecs; ++u)
    {
        int const f = tid + kThreads * u;
        if (f / kRunVecs < mRuns)
        {
            float4 s;
            s.x = (vld[u] && x[u].x >= thr) ? x[u].x : 0.0f;
            s.y = (vld[u] && x[u].y >= thr) ? x[u].y : 0.0f;
            s.z = (vld[u] && x[u].z >= thr) ? x[u].z : 0.0f;
            s.w = (vld[u] && x[u].w >= thr) ? x[u].w : 0.0f;
            stage4[f] = s;
        }
    }
    __syncthreads();
    if (tid < kChainsPerCta)
    {
        float const* sp = reinterpret_cast<float const*>(dyn) + tid;
        float acc = 0.0f;
        constexpr int kB = 16;
        int m = 0;
        for (; m + kB <= mRuns; m += kB)
        {
            float v[kB];
#pragma unroll
            for (int k = 0; k < kB; ++k)
            {
                v[k] = sp[(m + k) * kChainsPerCta];
            }
#pragma unroll
            for (int k = 0; k < kB; ++k)
            {
                acc += v[k];
            }
        }
        for (; m < mRuns; ++m)
        {
            acc += sp[m * kChainsPerCta];
        }
        // The norm's cub block sum over the 1024 chains (thread t holds chain t) is a warp sum per 32 chains, then
        // warp aggregates 1..31 added in order to warp 0's. This CTA's chains are that block's warps 2c and 2c + 1:
        // their warp sums (the same cub warp reduction) are published here, and every CTA adds the 32 in order.
        typedef cub::WarpReduce<float> WarpSum;
        __shared__ typename WarpSum::TempStorage wsum[kChainsPerCta / 32];
        float const wagg = WarpSum(wsum[tid / 32]).Sum(acc);
        if (lane == 0)
        {
            w->chain[cta * (kChainsPerCta / 32) + tid / 32] = wagg;
        }
    }
    allArrive(w, G, kPasses);
    if (!keepAll)
    {
        clearPass(w, kPasses - 1); // every CTA finished the last selection before arriving here
    }
    __shared__ float sNorm;
    if (tid == 0)
    {
        float4 a[kThreads / 32 / 4];
#pragma unroll
        for (int q = 0; q < kThreads / 32 / 4; ++q)
        {
            a[q] = __ldcg(reinterpret_cast<float4 const*>(w->chain) + q);
        }
        float totalSum = a[0].x;
#pragma unroll
        for (int q = 0; q < kThreads / 32 / 4; ++q)
        {
            if (q > 0)
            {
                totalSum = totalSum + a[q].x;
            }
            totalSum = totalSum + a[q].y;
            totalSum = totalSum + a[q].z;
            totalSum = totalSum + a[q].w;
        }
        sNorm = (totalSum > 1e-8f) ? (1.0f / totalSum) : 1.0f;
    }
    __syncthreads();
    if (cta == 0 && tid == 0)
    {
        w->nCand = 0; // every CTA copied the list before arriving at the norm barrier
    }
    if constexpr (kPdl)
    {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    float const norm = sNorm;
#pragma unroll
    for (int u = 0; u < kVecs; ++u)
    {
        if (vld[u])
        {
            int const f = tid + kThreads * u;
            int const e = (f / kRunVecs) * kThreads + cta * kChainsPerCta + 4 * (f % kRunVecs);
            float4 r;
            r.x = (x[u].x >= thr) ? static_cast<float>(static_cast<float>(x[u].x) * norm) : 0.0f;
            r.y = (x[u].y >= thr) ? static_cast<float>(static_cast<float>(x[u].y) * norm) : 0.0f;
            r.z = (x[u].z >= thr) ? static_cast<float>(static_cast<float>(x[u].z) * norm) : 0.0f;
            r.w = (x[u].w >= thr) ? static_cast<float>(static_cast<float>(x[u].w) * norm) : 0.0f;
            *reinterpret_cast<float4*>(rowOut + e) = r;
        }
    }
#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
}

} // namespace

//! numSlices of FlashInfer's Path A split; 0 when (rows, d) is outside this kernel's contract.
int numSlicesFor(int64_t rows, int64_t d)
{
    if (rows < 1 || rows > 65535 || d < 24576 || d % 4 != 0)
    {
        return 0;
    }
    int64_t const ns = (d + kSlice - 1) / kSlice;
    int64_t const runs = (d + kThreads - 1) / kThreads;
    if (ns > static_cast<int64_t>(kG) * kSlicesPerCta || runs * kRunVecs > static_cast<int64_t>(kVecs) * kThreads)
    {
        return 0;
    }
    return static_cast<int>(ns);
}

template <bool kPdl>
cudaError_t launchOne(float const* logits, float* out, float const* topP, float const* temps, int rows, int d,
    int numSlices, void* ws, bool keepAllAtOne, cudaStream_t stream)
{
    auto* kernel = fusedSoftmaxToppOneKernel<kPdl>;
    cudaError_t const e
        = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kDynSmemBytes));
    if (e != cudaSuccess)
    {
        return e;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(kG), static_cast<unsigned>(rows));
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = kDynSmemBytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = kPdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, logits, out, topP, temps, d, numSlices, static_cast<RowWorkspace*>(ws),
        keepAllAtOne ? 1 : 0);
}

void fusedSoftmaxToppOne(torch::Tensor const& logits, torch::Tensor const& temperatures, torch::Tensor const& topP,
    torch::Tensor& out, torch::Tensor& workspace, bool keepAllAtOne, bool pdl)
{
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.scalar_type() == at::kFloat && logits.is_contiguous()
            && reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0,
        "minimax_m31_fused_softmax_topp_one: logits must be a contiguous, 16-byte aligned fp32 [rows, d] tensor");
    int64_t const rows = logits.size(0);
    int64_t const d = logits.size(1);
    int const ns = numSlicesFor(rows, d);
    TORCH_CHECK(ns > 0, "minimax_m31_fused_softmax_topp_one: (rows, d) outside the kernel's contract");
    TORCH_CHECK(rows * kG <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
        "minimax_m31_fused_softmax_topp_one: rows x 16 CTAs must be co-resident");
    for (auto const* t : {&temperatures, &topP})
    {
        TORCH_CHECK(t->dim() == 1 && t->size(0) == rows && t->scalar_type() == at::kFloat && t->is_contiguous()
                && t->device() == logits.device(),
            "minimax_m31_fused_softmax_topp_one: temperatures and top_p must be contiguous fp32 [rows] tensors");
    }
    TORCH_CHECK(out.sizes() == logits.sizes() && out.scalar_type() == at::kFloat && out.is_contiguous()
            && out.device() == logits.device() && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
        "minimax_m31_fused_softmax_topp_one: out must be a contiguous, 16-byte aligned fp32 tensor like logits");
    TORCH_CHECK(workspace.is_cuda() && workspace.is_contiguous() && workspace.device() == logits.device()
            && reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 16 == 0
            && static_cast<size_t>(workspace.nbytes()) >= sizeof(RowWorkspace) * static_cast<size_t>(rows),
        "minimax_m31_fused_softmax_topp_one: workspace must hold ", sizeof(RowWorkspace), " bytes per row");
    c10::cuda::CUDAGuard const guard(logits.device());
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream(logits.get_device());
    cudaError_t const err = pdl
        ? launchOne<true>(logits.data_ptr<float>(), out.data_ptr<float>(), topP.data_ptr<float>(),
            temperatures.data_ptr<float>(), static_cast<int>(rows), static_cast<int>(d), ns, workspace.data_ptr(),
            keepAllAtOne, stream)
        : launchOne<false>(logits.data_ptr<float>(), out.data_ptr<float>(), topP.data_ptr<float>(),
            temperatures.data_ptr<float>(), static_cast<int>(rows), static_cast<int>(d), ns, workspace.data_ptr(),
            keepAllAtOne, stream);
    TORCH_CHECK(err == cudaSuccess, "minimax_m31_fused_softmax_topp_one: ", cudaGetErrorString(err));
}

int64_t fusedSoftmaxToppOneWsBytes()
{
    return static_cast<int64_t>(sizeof(RowWorkspace));
}

int64_t fusedSoftmaxToppOneSupports(int64_t rows, int64_t d)
{
    return numSlicesFor(rows, d) > 0 ? 1 : 0;
}

} // namespace m31_fused_probs_one

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "minimax_m31_fused_softmax_topp_one(Tensor logits, Tensor temperatures, Tensor top_p, Tensor(a!) out, "
        "Tensor(b!) workspace, bool keep_all_at_one, bool pdl) -> ()");
    m.def("minimax_m31_fused_softmax_topp_one_ws_bytes() -> int", &m31_fused_probs_one::fusedSoftmaxToppOneWsBytes);
    m.def("minimax_m31_fused_softmax_topp_one_supports(int rows, int d) -> int",
        &m31_fused_probs_one::fusedSoftmaxToppOneSupports);
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("minimax_m31_fused_softmax_topp_one", &m31_fused_probs_one::fusedSoftmaxToppOne);
}
"""  # noqa: E501

_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {}


def load(strict: bool = False) -> bool:
    """Compile (once per process; a matching build in TORCH_EXTENSIONS_DIR is reused) and register the op; whether it
    is available (``strict``: raise the build error instead). Must run outside CUDA-graph capture."""
    with _LOCK:
        if "ok" in _STATE:
            return bool(_STATE["ok"])
        started = time.time()
        ok = hasattr(torch.ops.trtllm, OP_NAME)
        if not ok:
            try:
                from torch.utils.cpp_extension import load_inline

                load_inline(
                    name="m31_fused_probs_one",
                    cpp_sources="",
                    cuda_sources=_CUDA_SRC,
                    extra_cuda_cflags=[
                        "-O3",
                        "-std=c++20",
                        "--use_fast_math",
                        "-gencode=arch=compute_103a,code=sm_103a",
                    ],
                    is_python_module=False,
                    verbose=False,
                )
                ok = hasattr(torch.ops.trtllm, OP_NAME)
            except Exception as exc:  # compile or load failure: the caller keeps the two-step path
                if strict:
                    raise
                logger.warning(
                    f"Fused verify probs: one-launch kernel build failed, two-step path kept: {exc}"
                )
                ok = False
        if ok:
            logger.info(
                f"Fused verify probs: one-launch kernel ready in {time.time() - started:.1f}s"
            )
        _STATE["ok"] = ok
        return ok


def ws_bytes_per_row() -> int:
    """Row workspace bytes (zeroed once; every launch leaves it ready for the next)."""
    return int(getattr(torch.ops.trtllm, WS_OP_NAME)())


def supports(rows: int, vocab: int) -> bool:
    """Whether (rows, vocab) is inside the kernel's shape contract (co-residency is the caller's check)."""
    key = (int(rows), int(vocab))
    ok = _STATE.get(key)
    if ok is None:
        ok = _STATE[key] = bool(getattr(torch.ops.trtllm, SUPPORTS_OP_NAME)(int(rows), int(vocab)))
    return ok


def run(logits, temperatures, top_p, out, workspace, keep_all_at_one: bool, pdl: bool) -> None:
    """The one-launch op on prepared fp32 tensors (see the module contract)."""
    getattr(torch.ops.trtllm, OP_NAME)(
        logits, temperatures, top_p, out, workspace, keep_all_at_one, pdl
    )
