/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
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

// The two-request (9 to 16 rows) deterministic top-p renorm of the tp4 spec sampler: FlashInfer's
// top_p_renorm_probs(is_deterministic=True) bit for bit, as the family's toppRenormDetV3Sm103.cu computes it, in a
// kernel that keeps each CTA's slice of the row in shared memory (one global read and one write per element), bins in
// 32-bit shared counters and runs FlashInfer's selection walks 32 tests at a time. The family kernel re-reads the row
// from global memory in every pass, bins in 64-bit shared atomics and walks its 2048 buckets serially, which at
// top_p = 1 visits them all. Contract: toppRenormResidentSm103.h. Compiled with --use_fast_math (set on this source in
// models/minimax_m3/csrc/CMakeLists.txt), as FlashInfer's JIT compiles it.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/csrc/toppRenormResidentSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda/atomic>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>

#include <cub/cub.cuh>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

namespace
{

// ---------------------------------------------------------------------------------------------------------------------
// Vendored from FlashInfer, include/flashinfer/air_top_p.cuh, namespace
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

constexpr int kThreads = 1024;
constexpr int kBuckets = fa::NUM_BUCKETS;
constexpr int kPasses = fa::NUM_PASSES<float>;
constexpr int kCopies = 2;               // privatized pass histograms per CTA
constexpr int kHistWords = 3 * kBuckets; // [count | mantissa & 0xfff | mantissa >> 12] per bucket
constexpr int kCandMax = kHistWords;     // the candidate list, in the second histogram copy's space
constexpr int kMaxQuads = 8;             // float4 per thread of the resident slice
static_assert(kBuckets == 2 * kThreads, "the selection loads two buckets per thread");
static_assert(kCopies >= 2, "the candidate list lives in the second histogram copy");

//! One row's state, persistent across launches (zeroed once). Pass 0's histograms alternate by launch parity (the
//! parity of the pass-0 barrier's launch count), so each launch clears the other parity for the next one; passes 1
//! and 2 (global only when the list overflows) and the list are cleared one barrier after their last read.
struct RowWorkspace
{
    unsigned long long hist[kPasses][kBuckets];
    int cnt[kPasses][kBuckets];
    unsigned long long hist0[2][kBuckets];
    int cnt0[2][kBuckets];
    float chain[kThreads];
    unsigned long long arrive[kPasses + 1]; // pass 0, the list or pass 1, pass 2, the norm
    float cand[kCandMax];
    unsigned nCand;
    unsigned pad[3];
};

//! The CTAs of a row wait for each other. Each launch adds kThreads to a counter in total, whatever the CTA count, so
//! the counters only grow and need no reset.
__device__ __forceinline__ void allArrive(RowWorkspace* w, int G, int si)
{
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
    {
        unsigned long long const step = static_cast<unsigned long long>(kThreads / G);
        unsigned long long const old = atomicAdd(&w->arrive[si], step);
        unsigned long long const target = (old / kThreads + 1) * kThreads;
        cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> ref(w->arrive[si]);
        while (ref.load(cuda::memory_order_acquire) < target)
        {
            __nanosleep(20);
        }
    }
    __syncthreads();
}

//! FlashInfer's last-block selection of `pass` (the deterministic branch of air_top_p.cuh) on the pass's integer
//! histogram. The warp sums and the block sum are FlashInfer's cooperative-groups reductions. FlashInfer then walks
//! the 64 warp sums and the buckets from the selected warp group serially, keeping a running sum `prev` and breaking at
//! the first nonzero entry with prev + value >= currentSum. Warp 0 computes the same running sums (one chain of adds
//! in index order; zero entries add +0, the identity, where FlashInfer skips them) and tests 32 entries per ballot;
//! the first passing index is the loop's break, and with none the loop's end state is the last nonzero entry.
template <bool kGlobal>
__device__ __forceinline__ void selectPass(unsigned long long const* hist, int const* cnt, int pass, float p,
    float* histVal, int* cntS, unsigned* nzBits, float* warpSum, float* pre,
    cuda::atomic<float, cuda::thread_scope_block>& blockSum, float* sSum, unsigned* sKbits)
{
    constexpr int WARP_SIZE = 32;
    constexpr int WARP_COUNT = kBuckets / WARP_SIZE;
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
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
        unsigned const nz = __ballot_sync(0xffffffffu, count != 0);
        if ((threadIdx.x & (WARP_SIZE - 1)) == 0)
        {
            nzBits[i / WARP_SIZE] = nz;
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
    if (threadIdx.x < WARP_SIZE)
    {
        int const lane = threadIdx.x;
        float currentSum = pass == 0 ? static_cast<float>(blockSum) * p : *sSum;
        // Walk 1: pre[j] = warpSum[0] + ... + warpSum[j - 1], added in FlashInfer's order.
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
        float const w0 = warpSum[lane];
        float const w1 = warpSum[lane + WARP_SIZE];
        bool const t0 = w0 != 0.0f;
        bool const t1 = w1 != 0.0f;
        unsigned long long const nz
            = (static_cast<unsigned long long>(__ballot_sync(0xffffffffu, t1)) << 32) | __ballot_sync(0xffffffffu, t0);
        unsigned long long const hit = (static_cast<unsigned long long>(__ballot_sync(
                                            0xffffffffu, t1 && (pre[lane + WARP_SIZE] + w1) >= currentSum))
                                           << 32)
            | __ballot_sync(0xffffffffu, t0 && (pre[lane] + w0) >= currentSum);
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
        // Walk 2: from bucket targetStep * 32 on, over the 32-bucket groups holding a nonzero count (an all-zero group
        // changes neither the running sum nor the loop's state).
        unsigned long long chunks
            = (static_cast<unsigned long long>(__ballot_sync(0xffffffffu, nzBits[lane + WARP_SIZE] != 0u)) << 32)
            | __ballot_sync(0xffffffffu, nzBits[lane] != 0u);
        chunks &= ~0ull << targetStep;
        int targetIdx = 0;
        __syncwarp();
        while (chunks != 0ull)
        {
            int const c = __ffsll(static_cast<long long>(chunks)) - 1;
            chunks &= chunks - 1ull;
            int const i0 = c * WARP_SIZE;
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
            unsigned const hitc
                = __ballot_sync(0xffffffffu, cntS[i0 + lane] != 0 && (pre[lane] + histVal[i0 + lane]) >= currentSum);
            if (hitc != 0u)
            {
                int const k = __ffs(static_cast<int>(hitc)) - 1;
                targetIdx = i0 + k;
                prev = pre[k];
                break;
            }
            targetIdx = i0 + 31 - __clz(static_cast<int>(nzBits[c]));
            prev = pre[WARP_SIZE];
            __syncwarp();
        }
        if (lane == 0)
        {
            *sSum = currentSum - prev;
            unsigned kb = pass == 0 ? 0u : *sKbits;
            *sKbits = kb | (static_cast<unsigned>(targetIdx) << fa::calcStartBit<float>(pass));
        }
    }
    __syncthreads();
}

//! One element into a [count | lo | hi] histogram copy (b < 0: none). A warp whose 32 elements share a bucket adds
//! them as one set of atomics.
__device__ __forceinline__ void histAdd(unsigned* copy, int b, unsigned m, int lane)
{
    int const b0 = __shfl_sync(0xffffffffu, b, 0);
    if (__all_sync(0xffffffffu, b == b0))
    {
        if (b0 >= 0)
        {
            unsigned const sl = __reduce_add_sync(0xffffffffu, m & 0xfffu);
            unsigned const sh = __reduce_add_sync(0xffffffffu, m >> 12);
            if (lane == 0)
            {
                atomicAdd(copy + b0, 32u);
                atomicAdd(copy + kBuckets + b0, sl);
                atomicAdd(copy + 2 * kBuckets + b0, sh);
            }
        }
    }
    else if (b >= 0)
    {
        atomicAdd(copy + b, 1u);
        atomicAdd(copy + kBuckets + b, m & 0xfffu);
        atomicAdd(copy + 2 * kBuckets + b, m >> 12);
    }
}

//! Bucket i of the CTA's copies: the count and FlashInfer's 64-bit mantissa sum. A copy's lo word sums at most
//! 2^12 - 1 per element and its hi word 2^11 - 1, so neither wraps below 2^20 elements per CTA.
__device__ __forceinline__ void mergeBucket(unsigned const* H, int i, unsigned& c, unsigned long long& h)
{
    c = 0;
    h = 0;
#pragma unroll
    for (int k = 0; k < kCopies; ++k)
    {
        unsigned const* cp = H + k * kHistWords;
        c += cp[i];
        h += (static_cast<unsigned long long>(cp[2 * kBuckets + i]) << 12) + cp[kBuckets + i];
    }
}

//! Grid (G, rows), G in {8, 16}: CTA g holds chains [g * 1024 / G, (g + 1) * 1024 / G) of its row (the elements
//! 1024 k + chain) in shared memory from the load to the write.
__global__ void __launch_bounds__(kThreads, 1) toppRenormResidentKernel(
    float const* __restrict__ probs, float* __restrict__ out, float const* __restrict__ topP, int d, RowWorkspace* ws)
{
    extern __shared__ __align__(16) unsigned char dyn[];
    __shared__ __align__(16) float histVal[kBuckets];
    __shared__ __align__(16) int cntS[kBuckets];
    __shared__ __align__(16) unsigned long long h64[kBuckets];
    __shared__ __align__(16) float warpSum[kBuckets / 32];
    __shared__ __align__(16) float pre[kBuckets / 32 + 4];
    __shared__ unsigned nzBits[kBuckets / 32];
    __shared__ cuda::atomic<float, cuda::thread_scope_block> blockSum;
    __shared__ float sSum;
    __shared__ unsigned sKbits;
    __shared__ float sNorm;
    typedef cub::BlockReduce<float, kThreads> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp;

    int const G = gridDim.x;
    int const cta = blockIdx.x;
    int const row = blockIdx.y;
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const cpc = kThreads / G; // chains per CTA
    int const c0 = cta * cpc;
    int const K = (d + kThreads - 1) / kThreads;
    int const qpr = cpc / 4; // float4 per 1024-element row step
    int const Q = K * qpr;
    // S: the slice, float4 q = (step k, quad j) at q = k * qpr + j; H: the histogram copies.
    float* S = reinterpret_cast<float*>(dyn);
    float4* S4 = reinterpret_cast<float4*>(dyn);
    unsigned* H = reinterpret_cast<unsigned*>(dyn + static_cast<size_t>(K) * cpc * sizeof(float));
    RowWorkspace* w = ws + row;
    float const* in = probs + static_cast<size_t>(row) * d;
    float* o = out + static_cast<size_t>(row) * d;

    for (int i = tid; i < kCopies * kHistWords; i += kThreads)
    {
        H[i] = 0u;
    }
    if (tid == 0)
    {
        sSum = 0.0f;
        sKbits = 0u;
    }
    cudaGridDependencySynchronize();
    // A partial count of this launch's arrivals does not change the quotient, so every CTA reads the same parity.
    int const par = static_cast<int>((__ldcg(&w->arrive[0]) / kThreads) & 1ull);
    for (int i = cta * kThreads + tid; i < kBuckets; i += G * kThreads)
    {
        w->hist0[par ^ 1][i] = 0;
        w->cnt0[par ^ 1][i] = 0;
    }
    float const p = topP[row];
    __syncthreads();

    // Load the slice (every load in flight at once), keep it and bin pass 0.
    float4 v[kMaxQuads];
    bool vld[kMaxQuads];
#pragma unroll
    for (int u = 0; u < kMaxQuads; ++u)
    {
        int const q = tid + u * kThreads;
        int const k = q / qpr;
        int const i = k * kThreads + c0 + 4 * (q - k * qpr);
        vld[u] = q < Q && i < d;
        v[u] = vld[u] ? __ldcs(reinterpret_cast<float4 const*>(in + i)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int u = 0; u < kMaxQuads; ++u)
    {
        int const q = tid + u * kThreads;
        if (q < Q)
        {
            S4[q] = v[u];
        }
    }
    {
        unsigned* myH = H + ((tid >> 5) % kCopies) * kHistWords;
#pragma unroll
        for (int u = 0; u < kMaxQuads; ++u)
        {
            if (u * kThreads < Q) // warp-uniform
            {
                float const e[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    int const b = vld[u] ? static_cast<int>(fa::twiddleIn(e[j], false) >> 21) : -1;
                    histAdd(myH, b, fa::calcMantissa(e[j]), lane);
                }
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < kBuckets; i += kThreads)
    {
        unsigned c;
        unsigned long long h;
        mergeBucket(H, i, c, h);
        if (c != 0u)
        {
            atomicAdd(&w->cnt0[par][i], static_cast<int>(c));
        }
        if (h != 0ull)
        {
            atomicAdd(&w->hist0[par][i], h);
        }
    }
    allArrive(w, G, 0);
    selectPass<true>(w->hist0[par], w->cnt0[par], 0, p, histVal, cntS, nzBits, warpSum, pre, blockSum, &sSum, &sKbits);
    unsigned kbits = sKbits;
    bool globalPasses = false;
    int const nB = cntS[kbits >> 21];
    if (nB <= kCandMax)
    {
        // List pass 0's threshold bucket from the resident slices; every CTA then runs passes 1 and 2 on the list.
        for (int q0 = 0; q0 < Q; q0 += kThreads)
        {
            int const q = q0 + tid;
            float4 const x4 = q < Q ? S4[q] : make_float4(0.f, 0.f, 0.f, 0.f);
            int const k = q / qpr;
            bool const valid = q < Q && k * kThreads + c0 + 4 * (q - k * qpr) < d;
            float const e[4] = {x4.x, x4.y, x4.z, x4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                bool const match = valid && ((fa::twiddleIn(e[j], false) >> 21) << 21) == kbits;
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
                        w->cand[base + __popc(bal & ((1u << lane) - 1u))] = e[j];
                    }
                }
            }
        }
        allArrive(w, G, 1);
        float* L = reinterpret_cast<float*>(H + kHistWords);
        for (int i = tid; i < nB; i += kThreads)
        {
            L[i] = __ldcg(&w->cand[i]);
        }
        for (int lp = 1; lp < kPasses; ++lp)
        {
            for (int i = tid; i < kHistWords; i += kThreads)
            {
                H[i] = 0u;
            }
            __syncthreads();
            int const lsb = fa::calcStartBit<float>(lp);
            uint32_t const lmask = fa::calcMask<float>(lp);
            int const lpsb = fa::calcStartBit<float>(lp - 1);
            for (int i = tid; i < nB; i += kThreads)
            {
                float const x = L[i];
                auto const bits = fa::twiddleIn(x, false);
                if (((bits >> lpsb) << lpsb) == kbits)
                {
                    int const b = static_cast<int>((bits >> lsb) & lmask);
                    unsigned const m = fa::calcMantissa(x);
                    atomicAdd(H + b, 1u);
                    atomicAdd(H + kBuckets + b, m & 0xfffu);
                    atomicAdd(H + 2 * kBuckets + b, m >> 12);
                }
            }
            __syncthreads();
            for (int i = tid; i < kBuckets; i += kThreads)
            {
                h64[i] = (static_cast<unsigned long long>(H[2 * kBuckets + i]) << 12) + H[kBuckets + i];
            }
            __syncthreads();
            selectPass<false>(h64, reinterpret_cast<int const*>(H), lp, p, histVal, cntS, nzBits, warpSum, pre,
                blockSum, &sSum, &sKbits);
            kbits = sKbits;
        }
    }
    else
    {
        // The bucket is too large to list: global passes 1 and 2 over the resident slices.
        globalPasses = true;
        for (int lp = 1; lp < kPasses; ++lp)
        {
            for (int i = tid; i < kCopies * kHistWords; i += kThreads)
            {
                H[i] = 0u;
            }
            __syncthreads();
            int const lsb = fa::calcStartBit<float>(lp);
            uint32_t const lmask = fa::calcMask<float>(lp);
            int const lpsb = fa::calcStartBit<float>(lp - 1);
            unsigned* myH = H + ((tid >> 5) % kCopies) * kHistWords;
            for (int q0 = 0; q0 < Q; q0 += kThreads)
            {
                int const q = q0 + tid;
                float4 const x4 = q < Q ? S4[q] : make_float4(0.f, 0.f, 0.f, 0.f);
                int const k = q / qpr;
                bool const valid = q < Q && k * kThreads + c0 + 4 * (q - k * qpr) < d;
                float const e[4] = {x4.x, x4.y, x4.z, x4.w};
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    auto const bits = fa::twiddleIn(e[j], false);
                    bool const ok = valid && ((bits >> lpsb) << lpsb) == kbits;
                    histAdd(myH, ok ? static_cast<int>((bits >> lsb) & lmask) : -1, fa::calcMantissa(e[j]), lane);
                }
            }
            __syncthreads();
            for (int i = tid; i < kBuckets; i += kThreads)
            {
                unsigned c;
                unsigned long long h;
                mergeBucket(H, i, c, h);
                if (c != 0u)
                {
                    atomicAdd(&w->cnt[lp][i], static_cast<int>(c));
                }
                if (h != 0ull)
                {
                    atomicAdd(&w->hist[lp][i], h);
                }
            }
            allArrive(w, G, lp);
            if (lp > 1 && cta == 0)
            {
                for (int i = tid; i < kBuckets; i += kThreads)
                {
                    w->hist[lp - 1][i] = 0;
                    w->cnt[lp - 1][i] = 0;
                }
            }
            selectPass<true>(
                w->hist[lp], w->cnt[lp], lp, p, histVal, cntS, nzBits, warpSum, pre, blockSum, &sSum, &sKbits);
            kbits = sKbits;
        }
    }

    // FlashInfer's apply: chain c sums the kept values at c, c + 1024, ... in ascending order; the cub block sum of
    // the 1024 chains; then the renormed write.
    float const thr = fa::twiddleOut<float>(kbits, false);
    if (tid < cpc)
    {
        float acc = 0.0f;
        int const kFull = (d - c0 - tid + kThreads - 1) / kThreads; // the k with 1024 k + c0 + tid < d
#pragma unroll 8
        for (int k = 0; k < kFull; ++k)
        {
            float const x = S[k * cpc + tid];
            if (x >= thr)
            {
                acc += x;
            }
        }
        w->chain[c0 + tid] = acc;
    }
    allArrive(w, G, kPasses);
    if (cta == 0)
    {
        if (globalPasses)
        {
            for (int i = tid; i < kBuckets; i += kThreads)
            {
                w->hist[kPasses - 1][i] = 0;
                w->cnt[kPasses - 1][i] = 0;
            }
        }
        if (tid == 0)
        {
            w->nCand = 0;
        }
    }
    {
        float const totalSum = BlockReduce(temp).Sum(__ldcg(&w->chain[tid]));
        if (tid == 0)
        {
            sNorm = (totalSum > 1e-8f) ? (1.0f / totalSum) : 1.0f;
        }
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
    float const norm = sNorm;
    for (int q0 = 0; q0 < Q; q0 += kThreads)
    {
        int const q = q0 + tid;
        if (q < Q)
        {
            int const k = q / qpr;
            int const i = k * kThreads + c0 + 4 * (q - k * qpr);
            if (i < d)
            {
                float4 const x4 = S4[q];
                float4 r;
                r.x = (x4.x >= thr) ? x4.x * norm : 0.0f;
                r.y = (x4.y >= thr) ? x4.y * norm : 0.0f;
                r.z = (x4.z >= thr) ? x4.z * norm : 0.0f;
                r.w = (x4.w >= thr) ? x4.w * norm : 0.0f;
                __stcs(reinterpret_cast<float4*>(o + i), r);
            }
        }
    }
}

size_t dynSmemBytes(int d, int G)
{
    int const K = (d + kThreads - 1) / kThreads;
    return static_cast<size_t>(K) * (kThreads / G) * sizeof(float) + kCopies * kHistWords * sizeof(unsigned);
}

//! The device's dynamic shared-memory budget for the kernel (its opt-in limit less the static part), set on the
//! kernel once per device; 0 on error.
size_t dynSmemBudget()
{
    static std::once_flag once[64];
    static size_t budget[64] = {};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess)
    {
        return 0;
    }
    std::call_once(once[device % 64],
        [device]
        {
            int optin = 0;
            cudaFuncAttributes attrs{};
            if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess
                || cudaFuncGetAttributes(&attrs, toppRenormResidentKernel) != cudaSuccess
                || static_cast<size_t>(optin) <= attrs.sharedSizeBytes)
            {
                return;
            }
            size_t const dyn = static_cast<size_t>(optin) - attrs.sharedSizeBytes;
            if (cudaFuncSetAttribute(
                    toppRenormResidentKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dyn))
                == cudaSuccess)
            {
                budget[device % 64] = dyn;
            }
        });
    return budget[device % 64];
}

bool fits(int rows, int d, int G, int sms)
{
    int const K = (d + kThreads - 1) / kThreads;
    return G * rows <= sms && K * (kThreads / G) <= 4 * kMaxQuads * kThreads && dynSmemBytes(d, G) <= dynSmemBudget();
}

} // namespace

cudaError_t invokeToppRenormResident(float const* probs, float* out, float const* topP, int rows, int d, int ctasPerRow,
    void* workspace, cudaStream_t stream)
{
    if (rows <= 0 || d <= 0)
    {
        return cudaSuccess;
    }
    int device = 0;
    int sms = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err == cudaSuccess)
    {
        err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    }
    if (err != cudaSuccess)
    {
        return err;
    }
    if ((ctasPerRow != 8 && ctasPerRow != 16) || d % 4 != 0 || !fits(rows, d, ctasPerRow, sms))
    {
        return cudaErrorInvalidValue;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(ctasPerRow), static_cast<unsigned>(rows));
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = dynSmemBytes(d, ctasPerRow);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(
        &cfg, toppRenormResidentKernel, probs, out, topP, d, static_cast<RowWorkspace*>(workspace));
}

int toppRenormResidentCtasPerRow(int rows, int d)
{
    int device = 0;
    int sms = 0;
    if (rows <= 0 || d <= 0 || d % 4 != 0 || cudaGetDevice(&device) != cudaSuccess
        || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
    {
        return 0;
    }
    for (int G = 16; G >= 8; G /= 2)
    {
        if (G * rows <= sms)
        {
            return fits(rows, d, G, sms) ? G : 0;
        }
    }
    return 0;
}

size_t toppRenormResidentWorkspaceBytesPerRow()
{
    return sizeof(RowWorkspace);
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
