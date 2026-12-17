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

// FUSED_VERIFY: see fusedVerifySm107.h for the contract. The Map body, the softmax reduce prologue and the probability
// expression are softmaxMcSm103.cu's; the radix bucket keys, pass selection and chain sums are
// toppRenormDetV3Sm103.cu's; the acceptance kernel is chainSpecSamplingMcFiSm107.cu's with the target probabilities
// computed in place. Compiled with --use_fast_math (set on this source in kernels/CMakeLists.txt), as those three
// sources are.

#include "minimax_m3/csrc/m31/fusedVerifySm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda/atomic>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <cub/cub.cuh>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

namespace fusedverify
{

// ---------------------------------------------------------------------------------------------------------------------
// Vendored from FlashInfer (v0.6.15; identical in v0.6.18): include/flashinfer/utils.cuh (ceil_div, round_up),
// include/flashinfer/sampling.cuh (MaxReduceOp, Float2SoftmaxReduceOp, PartialSoftmaxResult) and
// include/flashinfer/vec_dtypes.cuh (vec_t<float, vec_size>: only the members used here). Copyright (c) 2023-2026 by
// FlashInfer team, licensed under the Apache License, Version 2.0. The same copy as softmaxMcSm103.cu's.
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
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T* ptr) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, __nv_bfloat16>,
                  "only the same-type branch and the BF16 widening of cast_load_impl are vendored");
    if constexpr (std::is_same_v<T, float>) {
      load(ptr);
    } else {
#pragma unroll
      for (size_t i = 0; i < vec_size / 4; ++i) {
        const uint2 raw = ((const uint2*)ptr)[i];
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        data[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
      }
    }
  }
};

#undef FLASHINFER_INLINE
// clang-format on
} // namespace fi

// ---------------------------------------------------------------------------------------------------------------------
// Vendored from FlashInfer, include/flashinfer/air_top_p.cuh (FlashInfer v0.6.15; identical in v0.6.18), namespace
// flashinfer::sampling::air_top_p. Copyright (c) 2026 by FlashInfer team, licensed under the Apache License,
// Version 2.0. The same copy as toppRenormDetV3Sm103.cu's (bucket keys, masks and the deterministic histogram ->
// float conversion).
// ---------------------------------------------------------------------------------------------------------------------
namespace fa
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
} // namespace fa

// ---------------------------------------------------------------------------------------------------------------------
// End of the vendored FlashInfer code.
// ---------------------------------------------------------------------------------------------------------------------

namespace cg = cooperative_groups;

constexpr uint32_t kThreads = 1024;
constexpr uint32_t kVec = 4;
constexpr uint32_t kSlice = 8192; // softmaxMc's slice (kSoftmaxMcSliceSize)
constexpr int kBuckets = fa::NUM_BUCKETS;
constexpr int kPasses = fa::NUM_PASSES<float>;
constexpr int kMaxSlices = (kFusedVerifyMaxVocab + kSlice - 1) / kSlice;
// Elements >= 2^-15 (a pass-0 bucket edge) are listed; probabilities summing to 1 hold at most 2^15 of them.
constexpr int kListMax = 32768;
constexpr float kListMin = 3.0517578125e-05f; // 2^-15
// The BF16 Hist records each CTA's present logit-pattern pairs (pair index << 32 | the pair's two 16-bit counts): up to
// kKeyListMax entries a CTA, and up to kRowKeyListMax a row (the row's CTAs each add their own entries, so the same
// pair can appear once per CTA); a row off the list path takes its passes 1 and 2 from them (a row with more entries,
// or with a CTA over its own cap, re-reads the row in Select B). kRowKeyListMax holds the entries of a row binned by 13
// CTAs (16 rows a call on 212 SMs) of realistic logits; the earlier row cap (kKeyListMax) is kept as an option.
constexpr int kKeyListMax = 8192;
constexpr int kRowKeyListMax = 32768;
// Kept lists up to this length are counting-sorted into chains in shared memory; longer ones re-read the row.
constexpr int kSortKept = 8192;
// Pass-0 histogram word: the bucket's element count above bit 44, its mantissa sum below (a row holds < 2^20
// elements of < 2^23 mantissa each, so the sum stays below 2^43).
constexpr int kCountShift = 44;
constexpr unsigned long long kMsumMask = (1ull << kCountShift) - 1ull;
// Hist: toppRenormDetV3's pass-0 binning (8 privatized copies, each bucket's mantissa sum as two 32-bit counters).
constexpr int kHistThreads = 1024;
constexpr int kHistCopies = 8;
// Chain kernel (chainSpecSamplingMcFiSm107.cu's constants).
constexpr int32_t kChainVec = 4;
constexpr int32_t kTileSize = static_cast<int32_t>(kThreads) * kChainVec;
constexpr int32_t kMaxTiles = kFusedVerifyMaxVocab / kTileSize;
constexpr int32_t kMaxDraft = 32;
constexpr int32_t kChainWarps = static_cast<int32_t>(kThreads) / 32;

//! One row's persistent state: zero once, left zeroed by every launch except the grow-only arrival counters.
struct RowState
{
    unsigned long long hist[kBuckets];
    unsigned long long mapArrive;
    unsigned long long histArrive;
    unsigned nList;
    unsigned nKeys; // entries in the row's logit-pattern list (BF16 Hist)
    float maxVal;
    float invDen;
    float thr;
    float norm;
    unsigned selKbits; // a queued row's selection so far (Select A -> Select B)
    float selSum;
    int selPass;       // the first pass Select B runs for a queued row (1, or kPasses when Select A ran them all)
    unsigned histGo;   // row-bound Select B: the row's Hist is past the Map (its CTA 0 sets it; Select B clears it)
    unsigned selState; // row-bound Select B: 1 queued (selKbits / selSum / selPass), 2 finished by Select A
};

//! The rows Select A leaves to Select B (zeroed once; Select B's last cluster leaves it zeroed). Streamed (Select B
//! starts each row as its Select A publishes it): slot i holds the row + 1 once published (0 until then), tails counts
//! the rows whose Select A has finished, next hands the slots to the clusters.
struct HeavyQueue
{
    unsigned count;
    unsigned done;
    int rows[kFusedVerifyMaxRows];
    unsigned next;
    unsigned tails;
    unsigned srows[kFusedVerifyMaxRows];
};

//! One request's chain state (chainSpecSamplingMcFiSm107.cu's RowWorkspace): per chunk and FlashInfer warp, the warp's
//! residual sum and last index with mass (-1 if none); per FlashInfer thread lane, its residual sum over all chunks.
struct ChainState
{
    float warpSum[kMaxTiles][kChainWarps];
    int32_t warpLast[kMaxTiles][kChainWarps];
    float laneSum[kThreads];
    unsigned arrive;
    int32_t pad[3];
};

struct Layout
{
    size_t rows = 0;
    size_t partials = 0;
    size_t lval = 0;
    size_t lidx = 0;
    size_t keys = 0;
    size_t chain = 0;
    size_t queue = 0;
    size_t total = 0;
};

constexpr size_t alignUp(size_t x)
{
    return (x + 255) & ~size_t{255};
}

// Fixed capacities, so every launch finds a row's or request's state at the same address whatever its shape.
constexpr Layout layout()
{
    Layout l;
    l.rows = 0;
    l.partials = alignUp(l.rows + sizeof(RowState) * kFusedVerifyMaxRows);
    l.lval = alignUp(l.partials + sizeof(fi::PartialSoftmaxResult) * kFusedVerifyMaxRows * kMaxSlices);
    l.lidx = alignUp(l.lval + sizeof(float) * kFusedVerifyMaxRows * kListMax);
    l.keys = alignUp(l.lidx + sizeof(int) * kFusedVerifyMaxRows * kListMax);
    l.chain = alignUp(l.keys + sizeof(unsigned long long) * kFusedVerifyMaxRows * kRowKeyListMax);
    l.queue = alignUp(l.chain + sizeof(ChainState) * kFusedVerifyMaxRows);
    l.total = alignUp(l.queue + sizeof(HeavyQueue));
    return l;
}

struct Ws
{
    RowState* rows;
    fi::PartialSoftmaxResult* partials;
    float* lval;
    int* lidx;
    unsigned long long* keys;
    ChainState* chain;
    HeavyQueue* queue;
    //! The selections take selectPassFast's scans (false: kFusedVerifyKeepSelScan's form).
    bool fastScan;
    //! Select A ends the passes once the entries under the selected prefix hold one value (selectUnique).
    bool uniq;
    //! Select A's pattern passes: pass 2 bins only the pattern pairs pass 1 found under its prefix.
    bool keySub;
    //! Row-bound Select B (fusedVerifySelectBoundKernel): Select A hands each row over through its row state.
    bool bound;
};

inline Ws wsOf(void* base)
{
    constexpr Layout l = layout();
    auto* b = static_cast<unsigned char*>(base);
    return Ws{reinterpret_cast<RowState*>(b + l.rows), reinterpret_cast<fi::PartialSoftmaxResult*>(b + l.partials),
        reinterpret_cast<float*>(b + l.lval), reinterpret_cast<int*>(b + l.lidx),
        reinterpret_cast<unsigned long long*>(b + l.keys), reinterpret_cast<ChainState*>(b + l.chain),
        reinterpret_cast<HeavyQueue*>(b + l.queue), true, true, true, false};
}

__device__ __forceinline__ bool isPadding(FusedVerifyParams const& p, int32_t request)
{
    return p.dummySlot >= 0 && p.slotIds[request] == p.dummySlot;
}

// Programmatic dependent launch: every kernel lets the next one launch at its start, and waits for the previous one
// before its first read of that kernel's outputs (no-ops on a plain launch).
__device__ __forceinline__ void pdlTrigger()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void pdlWait()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ unsigned loadAcquire(unsigned* ptr)
{
    return cuda::atomic_ref<unsigned, cuda::thread_scope_device>(*ptr).load(cuda::memory_order_acquire);
}

__device__ __forceinline__ void storeRelease(unsigned* ptr, unsigned value)
{
    cuda::atomic_ref<unsigned, cuda::thread_scope_device>(*ptr).store(value, cuda::memory_order_release);
}

__device__ __forceinline__ float invTemperature(float const* temperatureArr, int64_t row)
{
    float temperature = temperatureArr[row];
    return (temperature == 0.f) ? 0.f : 1.f / temperature;
}

// The softmax probability of the 4 logits at `ptr`, softmaxMcReduceWriteKernel's write-loop expression.
template <typename InT>
__device__ __forceinline__ void probs4(InT const* ptr, float invTemp, float finalMax, float invDen, float (&out)[4])
{
    fi::vec_t<float, kVec> logitsVec;
    logitsVec.cast_load(ptr);
#pragma unroll
    for (uint32_t j = 0; j < kVec; ++j)
    {
        // __fmul_rn, not *: it must not be contracted into an FMA (the stock softmax kernels' arithmetic).
        logitsVec[j] = __fmul_rn(static_cast<float>(logitsVec[j]), invTemp);
        float p = __expf(static_cast<float>(logitsVec[j]) - finalMax) * invDen;
        out[j] = static_cast<float>(p);
    }
}

// The same for one logit.
template <typename InT>
__device__ __forceinline__ float prob1(InT const* ptr, float invTemp, float finalMax, float invDen)
{
    float x;
    if constexpr (std::is_same_v<InT, float>)
    {
        x = *ptr;
    }
    else
    {
        x = __bfloat162float(*ptr);
    }
    x = __fmul_rn(x, invTemp); // not contracted into an FMA, as probs4
    float p = __expf(static_cast<float>(x) - finalMax) * invDen;
    return static_cast<float>(p);
}

// One vector of 4 logits as loaded (BF16: 8 bytes, FP32: 16 bytes), and its probabilities with probs4's arithmetic.
template <typename InT>
struct Raw4;

template <>
struct Raw4<float>
{
    using T = float4;
};

template <>
struct Raw4<__nv_bfloat16>
{
    using T = uint2;
};

template <typename InT>
__device__ __forceinline__ typename Raw4<InT>::T loadRaw4(InT const* ptr)
{
    return *reinterpret_cast<typename Raw4<InT>::T const*>(ptr);
}

template <typename InT>
__device__ __forceinline__ typename Raw4<InT>::T zeroRaw4()
{
    typename Raw4<InT>::T r{};
    return r;
}

template <typename InT>
__device__ __forceinline__ void probsRaw4(
    typename Raw4<InT>::T raw, float invTemp, float finalMax, float invDen, float (&out)[4])
{
    fi::vec_t<float, kVec> logitsVec;
    if constexpr (std::is_same_v<InT, float>)
    {
        logitsVec.data[0] = raw;
    }
    else
    {
        float2 const lo = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&raw.x));
        float2 const hi = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&raw.y));
        logitsVec.data[0] = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
#pragma unroll
    for (uint32_t j = 0; j < kVec; ++j)
    {
        // __fmul_rn, not *: it must not be contracted into an FMA (the stock softmax kernels' arithmetic).
        logitsVec[j] = __fmul_rn(static_cast<float>(logitsVec[j]), invTemp);
        float p = __expf(static_cast<float>(logitsVec[j]) - finalMax) * invDen;
        out[j] = static_cast<float>(p);
    }
}

// A warp's adds of one element slot into shared integer histograms (toppRenormDetV3's adaptive form): one aggregated
// add when every lane holds the same bucket, otherwise one add per eligible lane. b < 0: the lane adds nothing.
__device__ __forceinline__ void binWarp(unsigned long long* hist, int* cnt, int b, unsigned m, int lane)
{
    int const b0 = __shfl_sync(0xffffffffu, b, 0);
    if (__all_sync(0xffffffffu, b == b0))
    {
        if (b0 >= 0)
        {
            unsigned const s = __reduce_add_sync(0xffffffffu, m);
            if (lane == 0)
            {
                atomicAdd(hist + b0, static_cast<unsigned long long>(s));
                atomicAdd(cnt + b0, 32);
            }
        }
    }
    else if (b >= 0)
    {
        atomicAdd(hist + b, static_cast<unsigned long long>(m));
        atomicAdd(cnt + b, 1);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. Map (softmaxMcMapKernelK's body), then the row's Reduce prologue in its last CTA.
// ---------------------------------------------------------------------------------------------------------------------
template <int K>
struct VecK
{
    float v[K];
};

template <int K>
struct VecKMax
{
    __device__ __forceinline__ VecK<K> operator()(VecK<K> const& a, VecK<K> const& b) const
    {
        VecK<K> r;
#pragma unroll
        for (int k = 0; k < K; ++k)
        {
            r.v[k] = fi::MaxReduceOp{}(a.v[k], b.v[k]);
        }
        return r;
    }
};

template <int K>
struct VecKSum
{
    __device__ __forceinline__ VecK<K> operator()(VecK<K> const& a, VecK<K> const& b) const
    {
        VecK<K> r;
#pragma unroll
        for (int k = 0; k < K; ++k)
        {
            r.v[k] = a.v[k] + b.v[k];
        }
        return r;
    }
};

// kOneMax: a slice spans at most two kThreads x kVec iterations, so both iterations' loads are issued at once and their
// block maxima come from one block reduction (each component reduced as before); the per-thread arithmetic is
// unchanged.
template <typename InT, int K, bool kOneMax>
__global__ void __launch_bounds__(kThreads)
    fusedVerifyMapKernel(FusedVerifyParams const params, Ws const ws, uint32_t numSlices)
{
    InT const* logits = static_cast<InT const*>(params.logits);
    size_t const ld = static_cast<size_t>(params.ld);
    uint32_t const d = static_cast<uint32_t>(params.vocab);
    uint32_t const bx = blockIdx.x;
    uint32_t const by0 = blockIdx.y * K;
    uint32_t const tx = threadIdx.x;
    fi::PartialSoftmaxResult* partials = ws.partials;

    __shared__ union
    {
        typename cub::BlockReduce<VecK<K>, kThreads>::TempStorage reduce;
        typename cub::BlockReduce<VecK<2 * K>, kThreads>::TempStorage reduce2;
        typename cub::BlockReduce<float2, kThreads>::TempStorage reducePair;
    } temp;

    __shared__ VecK<K> s_red;
    __shared__ VecK<2 * K> s_red2;
    __shared__ int sLast;
    pdlTrigger();
    if (isPadding(params, static_cast<int32_t>(bx) / (params.numDraft + 1)))
    {
        return; // the padding requests' rows take uniformProb; their whole row of CTAs skips
    }
    {
        // softmaxMcMapKernelK<InT, K>
        float temperature = params.temperature[bx];
        float const inv_temp = (temperature == 0.f) ? 0.f : 1.f / temperature;
        uint32_t const vec_alignment_elems = alignof(fi::vec_t<float, kVec>) / sizeof(float);
        uint32_t const slice_stride = fi::round_up(fi::ceil_div(d, numSlices), vec_alignment_elems);
        uint32_t slice_start[K];
        uint32_t slice_size[K];
        uint32_t iters = 0;
#pragma unroll
        for (int k = 0; k < K; ++k)
        {
            uint32_t const by = by0 + k;
            slice_start[k] = by * slice_stride;
            slice_size[k]
                = (by < numSlices && slice_start[k] < d) ? min((by + 1) * slice_stride, d) - slice_start[k] : 0;
            iters = max(iters, fi::ceil_div(slice_size[k], kThreads * kVec));
        }
        float running_max[K];
        float threadlocal_running_denominator[K];
#pragma unroll
        for (int k = 0; k < K; ++k)
        {
            running_max[k] = -cuda::std::numeric_limits<float>::infinity();
            threadlocal_running_denominator[k] = 0.0f;
        }
        if constexpr (kOneMax)
        {
            static_assert(kSlice <= 2 * kThreads * kVec, "a slice spans at most two iterations");
            fi::vec_t<float, kVec> lv[2][K];
            VecK<2 * K> tmax;
#pragma unroll
            for (uint32_t i = 0; i < 2; ++i)
            {
#pragma unroll
                for (int k = 0; k < K; ++k)
                {
                    lv[i][k].fill(-cuda::std::numeric_limits<float>::infinity());
                    if (i < iters && (i * kThreads + tx) * kVec < slice_size[k])
                    {
                        lv[i][k].cast_load(logits + bx * ld + slice_start[k] + (i * kThreads + tx) * kVec);
                    }
                }
            }
#pragma unroll
            for (uint32_t i = 0; i < 2; ++i)
            {
#pragma unroll
                for (int k = 0; k < K; ++k)
                {
                    tmax.v[i * K + k] = -cuda::std::numeric_limits<float>::infinity();
#pragma unroll
                    for (uint32_t j = 0; j < kVec; ++j)
                    {
                        lv[i][k][j] = __fmul_rn(static_cast<float>(lv[i][k][j]), inv_temp);
                        tmax.v[i * K + k] = max(tmax.v[i * K + k], lv[i][k][j]);
                    }
                }
            }
            VecK<2 * K> bmax = cub::BlockReduce<VecK<2 * K>, kThreads>(temp.reduce2).Reduce(tmax, VecKMax<2 * K>{});
            if (tx == 0)
            {
                s_red2 = bmax;
            }
            __syncthreads();
            bmax = s_red2;
#pragma unroll
            for (uint32_t i = 0; i < 2; ++i)
            {
                if (i >= iters)
                {
                    break;
                }
#pragma unroll
                for (int k = 0; k < K; ++k)
                {
                    float const bm = bmax.v[i * K + k];
                    if (!isinf(bm))
                    {
                        float threadlocal_sum = 0.0f;
#pragma unroll
                        for (uint32_t j = 0; j < kVec; ++j)
                        {
                            threadlocal_sum += __expf(lv[i][k][j] - bm);
                        }
                        float new_max = max(running_max[k], bm);
                        threadlocal_running_denominator[k]
                            = threadlocal_running_denominator[k] * __expf(running_max[k] - new_max)
                            + threadlocal_sum * __expf(bm - new_max);
                        running_max[k] = new_max;
                    }
                }
            }
        }
        for (uint32_t i = 0; !kOneMax && i < iters; ++i)
        {
            fi::vec_t<float, kVec> logits_vec[K];
            VecK<K> thread_max;
#pragma unroll
            for (int k = 0; k < K; ++k)
            {
                logits_vec[k].fill(-cuda::std::numeric_limits<float>::infinity());
                if ((i * kThreads + tx) * kVec < slice_size[k])
                {
                    logits_vec[k].cast_load(logits + bx * ld + slice_start[k] + (i * kThreads + tx) * kVec);
                }
            }
#pragma unroll
            for (int k = 0; k < K; ++k)
            {
                thread_max.v[k] = -cuda::std::numeric_limits<float>::infinity();
#pragma unroll
                for (uint32_t j = 0; j < kVec; ++j)
                {
                    logits_vec[k][j] = __fmul_rn(static_cast<float>(logits_vec[k][j]), inv_temp);
                    thread_max.v[k] = max(thread_max.v[k], logits_vec[k][j]);
                }
            }
            VecK<K> block_max = cub::BlockReduce<VecK<K>, kThreads>(temp.reduce).Reduce(thread_max, VecKMax<K>{});
            if (tx == 0)
            {
                s_red = block_max;
            }
            __syncthreads();
            block_max = s_red;
#pragma unroll
            for (int k = 0; k < K; ++k)
            {
                if (!isinf(block_max.v[k]))
                {
                    float threadlocal_sum = 0.0f;
#pragma unroll
                    for (uint32_t j = 0; j < kVec; ++j)
                    {
                        threadlocal_sum += __expf(logits_vec[k][j] - block_max.v[k]);
                    }
                    float new_max = max(running_max[k], block_max.v[k]);
                    threadlocal_running_denominator[k]
                        = threadlocal_running_denominator[k] * __expf(running_max[k] - new_max)
                        + threadlocal_sum * __expf(block_max.v[k] - new_max);
                    running_max[k] = new_max;
                }
            }
        }
        VecK<K> den;
#pragma unroll
        for (int k = 0; k < K; ++k)
        {
            den.v[k] = threadlocal_running_denominator[k];
        }
        __syncthreads();
        den = cub::BlockReduce<VecK<K>, kThreads>(temp.reduce).Reduce(den, VecKSum<K>{});
        if (tx == 0)
        {
#pragma unroll
            for (int k = 0; k < K; ++k)
            {
                if (slice_size[k] > 0)
                {
                    partials[bx * numSlices + by0 + k] = {running_max[k], den.v[k]};
                }
            }
        }
    }
    // Arrival: CTA c adds kThreads / G (+ 1 when c < kThreads % G), so a launch adds exactly kThreads per row whatever
    // its G; the CTA completing a multiple of kThreads is the row's last.
    RowState* rs = ws.rows + bx;
    if (tx == 0)
    {
        uint32_t const G = gridDim.y;
        unsigned long long const add
            = static_cast<unsigned long long>(kThreads / G + (blockIdx.y < kThreads % G ? 1 : 0));
        __threadfence();
        unsigned long long const old = cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>(rs->mapArrive)
                                           .fetch_add(add, cuda::memory_order_acq_rel);
        sLast = ((old + add) % kThreads) == 0;
    }
    __syncthreads();
    if (!sLast)
    {
        return;
    }
    // softmaxMcReduceWriteKernel's prologue: the row's max and 1 / denominator.
    __shared__ float s_max, s_den;
    fi::Float2SoftmaxReduceOp const reduce_op;
    float2 thread_aggregate = make_float2(-cuda::std::numeric_limits<float>::infinity(), 0.0f);
    for (uint32_t i = tx; i < numSlices; i += kThreads)
    {
        fi::PartialSoftmaxResult const* pp = partials + bx * numSlices + i;
        float2 partial_pair = make_float2(__ldcg(&pp->max_val), __ldcg(&pp->denominator));
        thread_aggregate = reduce_op(thread_aggregate, partial_pair);
    }
    float2 block_result = cub::BlockReduce<float2, kThreads>(temp.reducePair).Reduce(thread_aggregate, reduce_op);
    if (tx == 0)
    {
        s_max = block_result.x;
        s_den = block_result.y;
    }
    __syncthreads();
    if (tx == 0)
    {
        float const final_max = s_max;
        float const inv_denominator = 1.0f / s_den;
        rs->maxVal = final_max;
        rs->invDen = inv_denominator;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Hist: the pass-0 histogram of every probability and the list of those >= 2^-15.
// ---------------------------------------------------------------------------------------------------------------------
constexpr size_t histSmemBytes()
{
    return static_cast<size_t>(kHistCopies) * kBuckets * 3 * sizeof(unsigned);
}

// kMatch: lanes holding the same bucket add once per group (match_any) instead of toppRenormDetV3's all-or-each form.
template <typename InT, bool kMatch>
__global__ void __launch_bounds__(kHistThreads, 1) fusedVerifyHistKernel(FusedVerifyParams const params, Ws const ws)
{
    extern __shared__ __align__(16) unsigned char dyn[];
    unsigned* hiS = reinterpret_cast<unsigned*>(dyn);
    unsigned* loS = hiS + kHistCopies * kBuckets;
    unsigned* cnS = loS + kHistCopies * kBuckets;
    int const row = blockIdx.y;
    int const C = gridDim.x;
    int const cta = blockIdx.x;
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    pdlTrigger();
    if (isPadding(params, row / (params.numDraft + 1)))
    {
        return;
    }
    for (int i = tid; i < 3 * kHistCopies * kBuckets; i += kHistThreads)
    {
        hiS[i] = 0u;
    }
    RowState* rs = ws.rows + row;
    float const invTemp = invTemperature(params.temperature, row);
    InT const* in = static_cast<InT const*>(params.logits) + static_cast<size_t>(row) * params.ld;
    float* lval = ws.lval + static_cast<size_t>(row) * kListMax;
    int* lidx = ws.lidx + static_cast<size_t>(row) * kListMax;
    int const n4 = params.vocab / 4;
    int const v0 = static_cast<int>((static_cast<int64_t>(n4) * cta) / C);
    int const v1 = static_cast<int>((static_cast<int64_t>(n4) * (cta + 1)) / C);
    // The logits precede the Map (stream order): the first vector loads before the wait.
    int const first = v0 + tid;
    typename Raw4<InT>::T next = first < v1 ? loadRaw4(in + 4 * static_cast<size_t>(first)) : zeroRaw4<InT>();
    pdlWait();
    float const finalMax = __ldcg(&rs->maxVal);
    float const invDen = __ldcg(&rs->invDen);
    int const copy = (tid >> 5) % kHistCopies;
    unsigned* myHi = hiS + copy * kBuckets;
    unsigned* myLo = loS + copy * kBuckets;
    unsigned* myCn = cnS + copy * kBuckets;
    int const sb = fa::calcStartBit<float>(0);
    uint32_t const mask = fa::calcMask<float>(0);
    __syncthreads();
    // Warp-uniform trip count (masked lanes), one vector loaded ahead.
    for (int j0 = v0 + (tid - lane); j0 < v1; j0 += kHistThreads)
    {
        int const j = j0 + lane;
        bool const valid = j < v1;
        typename Raw4<InT>::T const cur = next;
        next = j + kHistThreads < v1 ? loadRaw4(in + 4 * static_cast<size_t>(j + kHistThreads)) : zeroRaw4<InT>();
        float e[4];
        probsRaw4<InT>(cur, invTemp, finalMax, invDen, e);
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            float const x = e[k];
            bool const want = valid && x >= kListMin;
            unsigned const lm = __ballot_sync(0xffffffffu, want);
            if (lm)
            {
                int const leader = __ffs(lm) - 1;
                unsigned base = 0;
                if (lane == leader)
                {
                    base = atomicAdd(&rs->nList, static_cast<unsigned>(__popc(lm)));
                }
                base = __shfl_sync(0xffffffffu, base, leader);
                if (want)
                {
                    unsigned const slot = base + __popc(lm & ((1u << lane) - 1u));
                    if (slot < static_cast<unsigned>(kListMax))
                    {
                        lval[slot] = x;
                        lidx[slot] = 4 * j + k;
                    }
                }
            }
            auto const bits = fa::twiddleIn(x, false);
            int const b = valid ? static_cast<int>((bits >> sb) & mask) : -1;
            unsigned const m = valid ? fa::calcMantissa(x) : 0u;
            if constexpr (kMatch)
            {
                unsigned const grp = __match_any_sync(0xffffffffu, b);
                if (b >= 0)
                {
                    unsigned const sh = __reduce_add_sync(grp, m >> 11);
                    unsigned const sl = __reduce_add_sync(grp, m & 0x7ffu);
                    if (lane == __ffs(grp) - 1)
                    {
                        atomicAdd(myHi + b, sh);
                        atomicAdd(myLo + b, sl);
                        atomicAdd(myCn + b, static_cast<unsigned>(__popc(grp)));
                    }
                }
            }
            else
            {
                int const b0 = __shfl_sync(0xffffffffu, b, 0);
                if (__all_sync(0xffffffffu, b == b0))
                {
                    if (b0 >= 0)
                    {
                        unsigned const sh = __reduce_add_sync(0xffffffffu, m >> 11);
                        unsigned const sl = __reduce_add_sync(0xffffffffu, m & 0x7ffu);
                        if (lane == 0)
                        {
                            atomicAdd(myHi + b0, sh);
                            atomicAdd(myLo + b0, sl);
                            atomicAdd(myCn + b0, 32u);
                        }
                    }
                }
                else if (valid)
                {
                    atomicAdd(myHi + b, m >> 11);
                    atomicAdd(myLo + b, m & 0x7ffu);
                    atomicAdd(myCn + b, 1u);
                }
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < kBuckets; i += kHistThreads)
    {
        unsigned long long h = 0ull;
        unsigned long long c = 0ull;
#pragma unroll
        for (int k = 0; k < kHistCopies; ++k)
        {
            h += (static_cast<unsigned long long>(hiS[k * kBuckets + i]) << 11) + loS[k * kBuckets + i];
            c += cnS[k * kBuckets + i];
        }
        if (c != 0ull)
        {
            atomicAdd(&rs->hist[i], (c << kCountShift) + h);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2b. Hist for BF16 logits: every probability is a function of its logit's 16 bits, so the pass-0 integer histogram is
// the sum over the distinct logits of their count times their probability's bucket and mantissa (integer adds, so the
// same histogram as binning every element). One shared add per element into a 16-bit counter per logit pattern, then
// one pass over the 65536 patterns. A CTA's elements fit the 16-bit counters in sub-ranges of kKeyRange elements; a
// wrap is detected on the add's old value and the CTA then rebuilds its histogram sub-range by sub-range.
// ---------------------------------------------------------------------------------------------------------------------
constexpr int kKeyWords = 65536 / 2;
constexpr int kKeyRange = 65535;
// A CTA bins at most this many elements (its weighted 32-bit mantissa-part sums stay below 2^32).
constexpr int kKeyCtaMax = 131072;

// The key table and the three bucket arrays (zeroed by every CTA), then the pattern-pair staging.
constexpr size_t histKeyZeroBytes()
{
    return static_cast<size_t>(kKeyWords) * sizeof(unsigned) + 3 * static_cast<size_t>(kBuckets) * sizeof(unsigned);
}

constexpr size_t histKeySmemBytes()
{
    return histKeyZeroBytes() + static_cast<size_t>(kKeyListMax) * sizeof(unsigned long long);
}

// x * invTemp >= this (in logit units) holds for every element whose probability can reach 2^-15: the listed elements
// are decided on their exact probability, this only skips the computation for the others.
__device__ __forceinline__ float listLogitFloor(float invTemp, float finalMax, float invDen)
{
    if (!(invTemp > 0.0f))
    {
        return -cuda::std::numeric_limits<float>::infinity();
    }
    float const lnInv = logf(invDen);
    float s = finalMax - 10.397207708399179f - lnInv; // log(2^-15 / invDen) above the max
    s -= 1.0f + 1.0e-5f * (fabsf(finalMax) + fabsf(lnInv));
    float x = s / invTemp;
    x -= 1.0e-5f * fabsf(x);
    return isnan(x) ? -cuda::std::numeric_limits<float>::infinity() : x;
}

// The 16-bit counter adds of one element slot (no old values: a wrap shows in the scan's count total).
__device__ __forceinline__ void keyAdd(unsigned* tab, unsigned key, bool valid, int lane)
{
    unsigned const key0 = __shfl_sync(0xffffffffu, key, 0);
    unsigned add;
    unsigned k;
    bool doAdd;
    if (__all_sync(0xffffffffu, valid && key == key0))
    {
        k = key0;
        add = 32u;
        doAdd = lane == 0;
    }
    else
    {
        k = key;
        add = 1u;
        doAdd = valid;
    }
    if (doAdd)
    {
        atomicAdd(tab + (k >> 1), add << ((k & 1u) << 4));
    }
}

// Over the elements [4 * v0, 4 * v1) of a BF16 row: with kCount, bin them into the key table; with kList, list those
// >= 2^-15 (next: this thread's first vector, loaded by the caller).
template <bool kList, bool kCount>
__device__ __forceinline__ void keyElementPass(uint2 const* in4, int v0, int v1, uint2 next, unsigned* tab,
    float xFloor, float invTemp, float finalMax, float invDen, RowState* rs, float* lval, int* lidx)
{
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    for (int j0 = v0 + (tid - lane); j0 < v1; j0 += kHistThreads)
    {
        int const j = j0 + lane;
        bool const valid = j < v1;
        uint2 const cur = next;
        next = j + kHistThreads < v1 ? in4[j + kHistThreads] : make_uint2(0u, 0u);
        unsigned const keys[4] = {cur.x & 0xffffu, cur.x >> 16, cur.y & 0xffffu, cur.y >> 16};
        if constexpr (kList)
        {
            bool cand = false;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                cand |= valid && __uint_as_float(keys[k] << 16) >= xFloor;
            }
            if (__any_sync(0xffffffffu, cand))
            {
                float e[4];
                probsRaw4<__nv_bfloat16>(cur, invTemp, finalMax, invDen, e);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    bool const want = cand && valid && e[k] >= kListMin;
                    unsigned const lm = __ballot_sync(0xffffffffu, want);
                    if (lm)
                    {
                        int const leader = __ffs(lm) - 1;
                        unsigned base = 0;
                        if (lane == leader)
                        {
                            base = atomicAdd(&rs->nList, static_cast<unsigned>(__popc(lm)));
                        }
                        base = __shfl_sync(0xffffffffu, base, leader);
                        if (want)
                        {
                            unsigned const slot = base + __popc(lm & ((1u << lane) - 1u));
                            if (slot < static_cast<unsigned>(kListMax))
                            {
                                lval[slot] = e[k];
                                lidx[slot] = 4 * j + k;
                            }
                        }
                    }
                }
            }
        }
        if constexpr (kCount)
        {
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                keyAdd(tab, keys[k], valid, lane);
            }
        }
    }
}

// One pattern's bucket and weighted mantissa parts (count c; bucket -1 when absent).
__device__ __forceinline__ void keyBin(
    unsigned key, unsigned c, float invTemp, float finalMax, float invDen, int& b, unsigned& wh, unsigned& wl)
{
    __nv_bfloat16 const xb = __ushort_as_bfloat16(static_cast<unsigned short>(key));
    float const x = prob1(&xb, invTemp, finalMax, invDen);
    auto const bits = fa::twiddleIn(x, false);
    unsigned const m = fa::calcMantissa(x);
    b = c != 0u ? static_cast<int>((bits >> fa::calcStartBit<float>(0)) & fa::calcMask<float>(0)) : -1;
    wh = c * (m >> 11);
    wl = c * (m & 0x7ffu);
}

// Fold the key table into the bucket histograms (count, mantissa >> 11, mantissa & 0x7ff per bucket), one table word
// (two patterns) per lane, and stage each present word as (word index << 32 | word) at stage[*stageN] (up to
// kKeyListMax; *stageN counts them all); with rezero, leave the table zeroed.
__device__ __forceinline__ unsigned keyScan(unsigned* tab, unsigned* hiS, unsigned* loS, unsigned* cnS,
    unsigned long long* stage, unsigned* stageN, float invTemp, float finalMax, float invDen, bool rezero)
{
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    unsigned counted = 0u;
    constexpr int kUnroll = 4;
    for (int base = 0; base < kKeyWords; base += kHistThreads * kUnroll)
    {
        unsigned w[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
        {
            w[u] = tab[base + u * kHistThreads + tid];
        }
        if (rezero)
        {
#pragma unroll
            for (int u = 0; u < kUnroll; ++u)
            {
                tab[base + u * kHistThreads + tid] = 0u;
            }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
        {
            unsigned const present = __ballot_sync(0xffffffffu, w[u] != 0u);
            if (present == 0u)
            {
                continue;
            }
            unsigned const idx = static_cast<unsigned>(base + u * kHistThreads + tid);
            unsigned slot0 = 0u;
            if (lane == 0)
            {
                slot0 = atomicAdd(stageN, static_cast<unsigned>(__popc(present)));
            }
            slot0 = __shfl_sync(0xffffffffu, slot0, 0);
            if (w[u] != 0u)
            {
                unsigned const slot = slot0 + __popc(present & ((1u << lane) - 1u));
                if (slot < static_cast<unsigned>(kKeyListMax))
                {
                    stage[slot] = (static_cast<unsigned long long>(idx) << 32) | w[u];
                }
            }
            unsigned const c0 = w[u] & 0xffffu;
            unsigned const c1 = w[u] >> 16;
            counted += c0 + c1;
            int b0;
            int b1;
            unsigned wh0;
            unsigned wl0;
            unsigned wh1;
            unsigned wl1;
            keyBin(2u * idx, c0, invTemp, finalMax, invDen, b0, wh0, wl0);
            keyBin(2u * idx + 1u, c1, invTemp, finalMax, invDen, b1, wh1, wl1);
            // Absent patterns add nothing (c = 0): one aggregated add when every present pattern of the warp holds the
            // same bucket.
            int const bw = __shfl_sync(0xffffffffu, b0 >= 0 ? b0 : b1, __ffs(present) - 1);
            bool const same = (b0 < 0 || b0 == bw) && (b1 < 0 || b1 == bw);
            if (__all_sync(0xffffffffu, same))
            {
                unsigned const sh = __reduce_add_sync(0xffffffffu, wh0 + wh1);
                unsigned const sl = __reduce_add_sync(0xffffffffu, wl0 + wl1);
                unsigned const sc = __reduce_add_sync(0xffffffffu, c0 + c1);
                if (lane == 0)
                {
                    atomicAdd(hiS + bw, sh);
                    atomicAdd(loS + bw, sl);
                    atomicAdd(cnS + bw, sc);
                }
            }
            else if (b0 >= 0 && b0 == b1)
            {
                atomicAdd(hiS + b0, wh0 + wh1);
                atomicAdd(loS + b0, wl0 + wl1);
                atomicAdd(cnS + b0, c0 + c1);
            }
            else
            {
                if (b0 >= 0)
                {
                    atomicAdd(hiS + b0, wh0);
                    atomicAdd(loS + b0, wl0);
                    atomicAdd(cnS + b0, c0);
                }
                if (b1 >= 0)
                {
                    atomicAdd(hiS + b1, wh1);
                    atomicAdd(loS + b1, wl1);
                    atomicAdd(cnS + b1, c1);
                }
            }
        }
    }
    return counted;
}

// Bin the recorded pattern pairs [e0, e1) of a BF16 row whose pass-(lp - 1) prefix is kbits into the pass-lp
// histograms: each pattern adds its count and count x mantissa, as binning its elements one by one would. One
// aggregated add when every binned pattern of the warp falls in the same bucket (the p = 0 bucket of a top_p 1 row
// holds thousands of patterns). kSmem: keys is a shared-memory copy of the list.
template <bool kSmem>
__device__ __forceinline__ void keyListPass(unsigned long long const* keys, int e0, int e1, float invTemp,
    float finalMax, float invDen, unsigned kbits, int lp, unsigned long long* hs, int* cs)
{
    int const lane = static_cast<int>(threadIdx.x) & 31;
    int const lsb = fa::calcStartBit<float>(lp);
    uint32_t const lmask = fa::calcMask<float>(lp);
    int const lpsb = fa::calcStartBit<float>(lp - 1);
    for (int i0 = e0 + static_cast<int>(threadIdx.x) - lane; i0 < e1; i0 += static_cast<int>(blockDim.x))
    {
        int const i = i0 + lane;
        unsigned long long const e = i < e1 ? (kSmem ? keys[i] : __ldcg(keys + i)) : 0ull;
        unsigned const idx = static_cast<unsigned>(e >> 32);
        unsigned const w = static_cast<unsigned>(e);
        int b[2];
        unsigned c[2];
        unsigned long long v[2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            c[h] = (w >> (16 * h)) & 0xffffu;
            __nv_bfloat16 const xb = __ushort_as_bfloat16(static_cast<unsigned short>(2u * idx + h));
            float const x = prob1(&xb, invTemp, finalMax, invDen);
            auto const bits = fa::twiddleIn(x, false);
            bool const in = c[h] != 0u && ((bits >> lpsb) << lpsb) == kbits;
            b[h] = in ? static_cast<int>((bits >> lsb) & lmask) : -1;
            c[h] = in ? c[h] : 0u;
            v[h] = static_cast<unsigned long long>(c[h]) * fa::calcMantissa(x);
        }
        unsigned const any = __ballot_sync(0xffffffffu, b[0] >= 0 || b[1] >= 0);
        if (any == 0u)
        {
            continue;
        }
        int const bw = __shfl_sync(0xffffffffu, b[0] >= 0 ? b[0] : b[1], __ffs(any) - 1);
        bool const same = (b[0] < 0 || b[0] == bw) && (b[1] < 0 || b[1] == bw);
        if (__all_sync(0xffffffffu, same))
        {
            // A lane's count x mantissa sum is < 2^41: 20-bit low parts and the high parts both fit 32-bit warp sums.
            unsigned long long const lv = v[0] + v[1];
            unsigned const hi = __reduce_add_sync(0xffffffffu, static_cast<unsigned>(lv >> 20));
            unsigned const lo = __reduce_add_sync(0xffffffffu, static_cast<unsigned>(lv & 0xfffffull));
            unsigned const cc = __reduce_add_sync(0xffffffffu, c[0] + c[1]);
            if (lane == 0)
            {
                atomicAdd(hs + bw, (static_cast<unsigned long long>(hi) << 20) + lo);
                atomicAdd(cs + bw, static_cast<int>(cc));
            }
        }
        else if (b[0] >= 0 && b[0] == b[1])
        {
            atomicAdd(hs + b[0], v[0] + v[1]);
            atomicAdd(cs + b[0], static_cast<int>(c[0] + c[1]));
        }
        else
        {
#pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                if (b[h] >= 0)
                {
                    atomicAdd(hs + b[h], v[h]);
                    atomicAdd(cs + b[h], static_cast<int>(c[h]));
                }
            }
        }
    }
}

// keyListPass that also folds the twiddled value bits of the binned patterns into *uMin / *uMax (shared; the caller
// presets them) and, with sub, appends every entry that bins a pattern to sub[*subN] (up to subCap; *subN counts all).
template <bool kSmem>
__device__ __forceinline__ void keyListPassU(unsigned long long const* keys, int e0, int e1, float invTemp,
    float finalMax, float invDen, unsigned kbits, int lp, unsigned long long* hs, int* cs, unsigned* uMin,
    unsigned* uMax, unsigned long long* sub, unsigned* subN, unsigned subCap)
{
    int const lane = static_cast<int>(threadIdx.x) & 31;
    int const lsb = fa::calcStartBit<float>(lp);
    uint32_t const lmask = fa::calcMask<float>(lp);
    int const lpsb = fa::calcStartBit<float>(lp - 1);
    unsigned mn = ~0u;
    unsigned mx = 0u;
    for (int i0 = e0 + static_cast<int>(threadIdx.x) - lane; i0 < e1; i0 += static_cast<int>(blockDim.x))
    {
        int const i = i0 + lane;
        unsigned long long const e = i < e1 ? (kSmem ? keys[i] : __ldcg(keys + i)) : 0ull;
        unsigned const idx = static_cast<unsigned>(e >> 32);
        unsigned const w = static_cast<unsigned>(e);
        int b[2];
        unsigned c[2];
        unsigned long long v[2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            c[h] = (w >> (16 * h)) & 0xffffu;
            __nv_bfloat16 const xb = __ushort_as_bfloat16(static_cast<unsigned short>(2u * idx + h));
            float const x = prob1(&xb, invTemp, finalMax, invDen);
            auto const bits = fa::twiddleIn(x, false);
            bool const in = c[h] != 0u && ((bits >> lpsb) << lpsb) == kbits;
            b[h] = in ? static_cast<int>((bits >> lsb) & lmask) : -1;
            c[h] = in ? c[h] : 0u;
            v[h] = static_cast<unsigned long long>(c[h]) * fa::calcMantissa(x);
            mn = in ? min(mn, static_cast<unsigned>(bits)) : mn;
            mx = in ? max(mx, static_cast<unsigned>(bits)) : mx;
        }
        unsigned const any = __ballot_sync(0xffffffffu, b[0] >= 0 || b[1] >= 0);
        if (any == 0u)
        {
            continue;
        }
        if (sub != nullptr)
        {
            unsigned base = 0u;
            if (lane == 0)
            {
                base = atomicAdd(subN, static_cast<unsigned>(__popc(any)));
            }
            base = __shfl_sync(0xffffffffu, base, 0);
            if ((any >> lane) & 1u)
            {
                unsigned const slot = base + __popc(any & ((1u << lane) - 1u));
                if (slot < subCap)
                {
                    sub[slot] = e;
                }
            }
        }
        int const bw = __shfl_sync(0xffffffffu, b[0] >= 0 ? b[0] : b[1], __ffs(any) - 1);
        bool const same = (b[0] < 0 || b[0] == bw) && (b[1] < 0 || b[1] == bw);
        if (__all_sync(0xffffffffu, same))
        {
            unsigned long long const lv = v[0] + v[1];
            unsigned const hi = __reduce_add_sync(0xffffffffu, static_cast<unsigned>(lv >> 20));
            unsigned const lo = __reduce_add_sync(0xffffffffu, static_cast<unsigned>(lv & 0xfffffull));
            unsigned const cc = __reduce_add_sync(0xffffffffu, c[0] + c[1]);
            if (lane == 0)
            {
                atomicAdd(hs + bw, (static_cast<unsigned long long>(hi) << 20) + lo);
                atomicAdd(cs + bw, static_cast<int>(cc));
            }
        }
        else if (b[0] >= 0 && b[0] == b[1])
        {
            atomicAdd(hs + b[0], v[0] + v[1]);
            atomicAdd(cs + b[0], static_cast<int>(c[0] + c[1]));
        }
        else
        {
#pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                if (b[h] >= 0)
                {
                    atomicAdd(hs + b[h], v[h]);
                    atomicAdd(cs + b[h], static_cast<int>(c[h]));
                }
            }
        }
    }
    mn = __reduce_min_sync(0xffffffffu, mn);
    mx = __reduce_max_sync(0xffffffffu, mx);
    if (lane == 0)
    {
        atomicMin(uMin, mn);
        atomicMax(uMax, mx);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Select: toppRenormDetV3's pass selections, threshold and chain sums, one CTA per row.
// ---------------------------------------------------------------------------------------------------------------------

// toppRenormDetV3Sm103.cu's selectPassOn<false> (FlashInfer's IsDeterministic last-block selection) on integer
// histograms; load(i, value, count) returns bucket i's mantissa sum and element count.
// selectPassOf's selection with the same values in the same order and fewer block barriers: each thread reduces the
// two bucket values it computed (its warp's buckets, the operands and reduction of selectPassOf's warp sums), the block
// sum is formed on pass 0 only (later passes start from *sSum), and thread 0 runs both scans on registers (the 64 warp
// sums, then the target warp's 32 buckets, loaded up front, and on past them as selectPassOf does): the same sequential
// adds and comparisons, so the same prefix, target bucket and remaining sum.
template <typename Load>
__device__ __forceinline__ void selectPassFast(
    Load const& load, int pass, float p, float* histVal, int* cntS, float* sSum, unsigned* sKbits)
{
    constexpr int WARP_SIZE = 32;
    constexpr int WARP_COUNT = kBuckets / WARP_SIZE;
    static_assert(WARP_COUNT == 64 && kBuckets == 2 * kThreads, "two buckets per thread, 64 warp sums");
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    __shared__ __align__(16) float warpSum[WARP_COUNT];
    __shared__ cuda::atomic<float, cuda::thread_scope_block> blockSum;
    uint32_t const sb = fa::calcStartBit<float>(pass);
    uint32_t const kbPrev = *sKbits;
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
        int const i = static_cast<int>(threadIdx.x) + h * static_cast<int>(kThreads);
        unsigned long long value = 0ull;
        int count = 0;
        load(i, value, count);
        cntS[i] = count;
        float v = 0.0f;
        if (count != 0)
        {
            uint32_t const bv = pass == 0 ? (static_cast<uint32_t>(i) << sb) : kbPrev;
            v = fa::calcFloatValue(
                static_cast<uint32_t>(count), fa::calcExponent(fa::twiddleOut<float>(bv, false)), value);
        }
        histVal[i] = v;
        cg::reduce_store_async(warp, warpSum + i / WARP_SIZE, v, cg::plus<float>{});
    }
    __syncthreads();
    if (pass == 0)
    {
        if (threadIdx.x < WARP_SIZE)
        {
            cg::reduce_store_async(warp, blockSum, warpSum[threadIdx.x], cg::plus<float>{});
            cg::reduce_update_async(warp, blockSum, warpSum[threadIdx.x + WARP_SIZE], cg::plus<float>{});
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        float const currentSum = pass == 0 ? static_cast<float>(blockSum) * p : *sSum;
        float w[WARP_COUNT];
#pragma unroll
        for (int u = 0; u < WARP_COUNT; u += 4)
        {
            *reinterpret_cast<float4*>(w + u) = *reinterpret_cast<float4 const*>(warpSum + u);
        }
        float prev = 0.0f;
        int targetStep = 0;
        bool found = false;
#pragma unroll
        for (int u = 0; u < WARP_COUNT; ++u)
        {
            bool const take = !found && w[u] != 0.0f;
            float const s = prev + w[u];
            targetStep = take ? u : targetStep;
            bool const hit = take && s >= currentSum;
            found = found || hit;
            prev = (take && !hit) ? s : prev;
        }
        float hv[WARP_SIZE];
        int nv[WARP_SIZE];
        int const b0 = targetStep * WARP_SIZE;
#pragma unroll
        for (int u = 0; u < WARP_SIZE; u += 4)
        {
            *reinterpret_cast<float4*>(hv + u) = *reinterpret_cast<float4 const*>(histVal + b0 + u);
            *reinterpret_cast<int4*>(nv + u) = *reinterpret_cast<int4 const*>(cntS + b0 + u);
        }
        int targetIdx = 0;
        found = false;
#pragma unroll
        for (int u = 0; u < WARP_SIZE; ++u)
        {
            bool const take = !found && nv[u] != 0;
            float const s = prev + hv[u];
            targetIdx = take ? b0 + u : targetIdx;
            bool const hit = take && s >= currentSum;
            found = found || hit;
            prev = (take && !hit) ? s : prev;
        }
        // selectPassOf's bucket scan runs on past the target warp when its sequential sum falls short of the warp
        // sum's (other rounding): the same here.
        for (int i = b0 + WARP_SIZE; i < kBuckets && !found; ++i)
        {
            if (cntS[i] != 0)
            {
                targetIdx = i;
                if ((prev + histVal[i]) >= currentSum)
                {
                    found = true;
                }
                else
                {
                    prev += histVal[i];
                }
            }
        }
        *sSum = currentSum - prev;
        unsigned kb = pass == 0 ? 0u : *sKbits;
        *sKbits = kb | (static_cast<unsigned>(targetIdx) << sb);
    }
    __syncthreads();
}

template <typename Load>
__device__ __forceinline__ void selectPassOf(
    Load const& load, int pass, float p, float* histVal, int* cntS, float* sSum, unsigned* sKbits, bool fast = false)
{
    if (fast)
    {
        selectPassFast(load, pass, p, histVal, cntS, sSum, sKbits);
        return;
    }
    constexpr int WARP_SIZE = 32;
    constexpr int WARP_COUNT = kBuckets / WARP_SIZE;
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    __shared__ __align__(16) float warpSum[WARP_COUNT];
    __shared__ cuda::atomic<float, cuda::thread_scope_block> blockSum;
    for (int i = threadIdx.x; i < kBuckets; i += blockDim.x)
    {
        unsigned long long value = 0ull;
        int count = 0;
        load(i, value, count);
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
    if (threadIdx.x == 0)
    {
        float currentSum = pass == 0 ? static_cast<float>(blockSum) * p : *sSum;
        float prev = 0;
        int targetStep = 0;
        // The same scans, read 8 entries at a time (one vector load each) so the loads do not wait on the adds.
        constexpr int kChunk = 8;
        bool found = false;
        for (int i0 = 0; i0 < WARP_COUNT && !found; i0 += kChunk)
        {
            float w[kChunk];
            *reinterpret_cast<float4*>(w) = *reinterpret_cast<float4 const*>(warpSum + i0);
            *reinterpret_cast<float4*>(w + 4) = *reinterpret_cast<float4 const*>(warpSum + i0 + 4);
#pragma unroll
            for (int u = 0; u < kChunk; ++u)
            {
                if (!found && w[u])
                {
                    targetStep = i0 + u;
                    if ((prev + w[u]) >= currentSum)
                    {
                        found = true;
                    }
                    else
                    {
                        prev += w[u];
                    }
                }
            }
        }
        int targetIdx = 0;
        found = false;
        for (int i0 = targetStep * WARP_SIZE; i0 < kBuckets && !found; i0 += kChunk)
        {
            float h[kChunk];
            int n[kChunk];
            *reinterpret_cast<float4*>(h) = *reinterpret_cast<float4 const*>(histVal + i0);
            *reinterpret_cast<float4*>(h + 4) = *reinterpret_cast<float4 const*>(histVal + i0 + 4);
            *reinterpret_cast<int4*>(n) = *reinterpret_cast<int4 const*>(cntS + i0);
            *reinterpret_cast<int4*>(n + 4) = *reinterpret_cast<int4 const*>(cntS + i0 + 4);
#pragma unroll
            for (int u = 0; u < kChunk; ++u)
            {
                if (!found && n[u])
                {
                    targetIdx = i0 + u;
                    if ((prev + h[u]) >= currentSum)
                    {
                        found = true;
                    }
                    else
                    {
                        prev += h[u];
                    }
                }
            }
        }
        *sSum = currentSum - prev;
        unsigned kb = pass == 0 ? 0u : *sKbits;
        *sKbits = kb | (static_cast<unsigned>(targetIdx) << fa::calcStartBit<float>(pass));
    }
    __syncthreads();
}

// The same on this CTA's shared-memory integer histograms.
__device__ __forceinline__ void selectPass(unsigned long long const* hist, int const* cnt, int pass, float p,
    float* histVal, int* cntS, float* sSum, unsigned* sKbits, bool fast = false)
{
    selectPassOf(
        [&](int i, unsigned long long& value, int& count)
        {
            value = hist[i];
            count = cnt[i];
        },
        pass, p, histVal, cntS, sSum, sKbits, fast);
}

constexpr size_t selectSmemBytes()
{
    return kBuckets * (sizeof(unsigned long long) + sizeof(int) + sizeof(float) + sizeof(int))
        + 2 * kThreads * sizeof(int) + kSortKept * (sizeof(float) + sizeof(int));
}

// Vectors per thread in flight on the row passes, and scalars per thread in flight on the chain pass.
constexpr int kRowUnroll = 4;
constexpr int kChainUnroll = 16;

// Bin the elements [4 * v0, 4 * v1) of the row whose pass-(lp - 1) prefix is kbits into the pass-lp histograms
// (FlashInfer's integer histograms, as toppRenormDetV3's global passes build them).
template <typename InT>
__device__ __forceinline__ void rowPass(InT const* in, int v0, int v1, float invTemp, float finalMax, float invDen,
    unsigned kbits, int lp, unsigned long long* hs, int* cs)
{
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const lsb = fa::calcStartBit<float>(lp);
    uint32_t const lmask = fa::calcMask<float>(lp);
    int const lpsb = fa::calcStartBit<float>(lp - 1);
    for (int j0 = v0 + tid - lane; j0 < v1; j0 += static_cast<int>(kThreads) * kRowUnroll)
    {
        typename Raw4<InT>::T raw[kRowUnroll];
#pragma unroll
        for (int u = 0; u < kRowUnroll; ++u)
        {
            int const j = j0 + lane + u * static_cast<int>(kThreads);
            raw[u] = j < v1 ? loadRaw4(in + 4 * static_cast<size_t>(j)) : zeroRaw4<InT>();
        }
#pragma unroll
        for (int u = 0; u < kRowUnroll; ++u)
        {
            int const j = j0 + lane + u * static_cast<int>(kThreads);
            bool const valid = j < v1;
            float e[4];
            probsRaw4<InT>(raw[u], invTemp, finalMax, invDen, e);
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                auto const bits = fa::twiddleIn(e[k], false);
                bool const ok = valid && ((bits >> lpsb) << lpsb) == kbits;
                binWarp(
                    hs, cs, ok ? static_cast<int>((bits >> lsb) & lmask) : -1, ok ? fa::calcMantissa(e[k]) : 0u, lane);
            }
        }
    }
}

// Copy n entries of lists the other CTAs wrote (L2 loads, several in flight per thread) to shared memory.
template <typename T, typename U>
__device__ __forceinline__ void stageLists(T* dstA, T const* srcA, U* dstB, U const* srcB, int n)
{
    constexpr int kInFlight = 8;
    for (int i0 = static_cast<int>(threadIdx.x); i0 < n; i0 += static_cast<int>(kThreads) * kInFlight)
    {
        T a[kInFlight];
        U b[kInFlight];
#pragma unroll
        for (int u = 0; u < kInFlight; ++u)
        {
            int const i = i0 + u * static_cast<int>(kThreads);
            a[u] = i < n ? __ldcg(srcA + i) : T{};
            if (dstB != nullptr)
            {
                b[u] = i < n ? __ldcg(srcB + i) : U{};
            }
        }
#pragma unroll
        for (int u = 0; u < kInFlight; ++u)
        {
            int const i = i0 + u * static_cast<int>(kThreads);
            if (i < n)
            {
                dstA[i] = a[u];
                if (dstB != nullptr)
                {
                    dstB[i] = b[u];
                }
            }
        }
    }
}

// One row's Select on this CTA (kThreads threads, selectSmemBytes() of dynamic shared memory at dyn), after the row's
// histogram and list are complete. kSplit (Select A): a row off the list path is queued for Select B instead, with its
// pass-0 selection, or with keyPasses and the row's patterns recorded (BF16 Hist) its final selection (passes 1 and 2
// binned from the patterns here); stream: published in its streamed slot (selectTail counts the row afterwards).
// stash: stashBytes of free shared memory (16-byte aligned) that holds a copy of the row's list (or pattern list) when
// it fits, so that the passes after the copy read shared memory (the same entries, binned by integer adds and kept in
// index order: the same results). With ws.bound (row-bound Select B) a queued row is handed over through its row
// state (selState 1) and a finished one marked (selState 2).
template <typename InT, bool kSplit>
__device__ __forceinline__ void selectRow(FusedVerifyParams const& params, Ws const& ws, int const row,
    unsigned char* dyn, bool const keyPasses = false, bool const stream = false, unsigned char* stash = nullptr,
    int const stashBytes = 0, unsigned const keyCap = static_cast<unsigned>(kKeyListMax))
{
    unsigned long long* hs = reinterpret_cast<unsigned long long*>(dyn);
    int* cs = reinterpret_cast<int*>(hs + kBuckets);
    float* histVal = reinterpret_cast<float*>(cs + kBuckets);
    int* cntS = reinterpret_cast<int*>(histVal + kBuckets);
    int* chainCount = cntS + kBuckets;
    int* chainStart = chainCount + kThreads;
    float* kv = reinterpret_cast<float*>(chainStart + kThreads);
    int* ki = reinterpret_cast<int*>(kv + kSortKept);
    __shared__ float sSum;
    __shared__ unsigned sKbits;
    __shared__ unsigned sNList;
    __shared__ int nK;
    __shared__ unsigned sUMin;
    __shared__ unsigned sUMax;
    __shared__ unsigned sSubN;
    using BlockScan = cub::BlockScan<int, kThreads>;
    __shared__ typename BlockScan::TempStorage scanTemp;
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    RowState* rs = ws.rows + row;
    for (int i = tid; i < kBuckets; i += kThreads)
    {
        unsigned long long const h = __ldcg(&rs->hist[i]);
        hs[i] = h & kMsumMask;
        cs[i] = static_cast<int>(h >> kCountShift);
        rs->hist[i] = 0ull;
    }
    if (tid == 0)
    {
        sSum = 0.0f;
        sKbits = 0u;
        sNList = __ldcg(&rs->nList);
        rs->nList = 0u;
        nK = 0;
    }
    __syncthreads();
    float const p = params.topP[row];
    selectPass(hs, cs, 0, p, histVal, cntS, &sSum, &sKbits, ws.fastScan);
    unsigned kbits = sKbits;
    unsigned const nL = sNList;
    float const lowEdge = fa::twiddleOut<float>(kbits | ((1u << fa::calcStartBit<float>(0)) - 1u), false);
    bool const listPath = nL <= static_cast<unsigned>(kListMax) && lowEdge >= kListMin;
    if (tid == 0 && (listPath || !kSplit))
    {
        rs->nKeys = 0u; // only Select B reads the pattern list
    }
    if (kSplit && !listPath)
    {
        int firstPass = 1;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>)
        {
            unsigned const nKeys = __ldcg(&rs->nKeys);
            if (keyPasses && nKeys > 0u && nKeys <= keyCap)
            {
                unsigned long long const* keys = ws.keys + static_cast<size_t>(row) * kRowKeyListMax;
                float const finalMax = __ldcg(&rs->maxVal);
                float const invDen = __ldcg(&rs->invDen);
                float const invTemp = invTemperature(params.temperature, row);
                unsigned long long* const sKeys = reinterpret_cast<unsigned long long*>(stash);
                bool const staged
                    = static_cast<size_t>(nKeys) * sizeof(unsigned long long) <= static_cast<size_t>(stashBytes);
                if (staged)
                {
                    stageLists<unsigned long long, int>(sKeys, keys, nullptr, nullptr, static_cast<int>(nKeys));
                }
                // keySub: pass 1 copies the pairs it bins to the chain-sort buffer (free on this path); pass 2 bins
                // from that copy when complete (the other pairs bin nothing under the longer prefix).
                unsigned long long* const sub = reinterpret_cast<unsigned long long*>(kv);
                constexpr unsigned kSubCap = static_cast<unsigned>(kSortKept);
                bool fromSub = false;
                for (int lp = 1; lp < kPasses; ++lp)
                {
                    for (int i = tid; i < kBuckets; i += kThreads)
                    {
                        hs[i] = 0ull;
                        cs[i] = 0;
                    }
                    if (tid == 0)
                    {
                        sUMin = ~0u;
                        sUMax = 0u;
                        if (lp == 1)
                        {
                            sSubN = 0u;
                        }
                    }
                    __syncthreads();
                    if (ws.uniq || ws.keySub)
                    {
                        unsigned long long* const s1 = (ws.keySub && lp == 1) ? sub : nullptr;
                        if (fromSub)
                        {
                            keyListPassU<true>(sub, 0, static_cast<int>(sSubN), invTemp, finalMax, invDen, kbits, lp,
                                hs, cs, &sUMin, &sUMax, nullptr, nullptr, 0u);
                        }
                        else if (staged)
                        {
                            keyListPassU<true>(sKeys, 0, static_cast<int>(nKeys), invTemp, finalMax, invDen, kbits, lp,
                                hs, cs, &sUMin, &sUMax, s1, &sSubN, kSubCap);
                        }
                        else
                        {
                            keyListPassU<false>(keys, 0, static_cast<int>(nKeys), invTemp, finalMax, invDen, kbits, lp,
                                hs, cs, &sUMin, &sUMax, s1, &sSubN, kSubCap);
                        }
                    }
                    else if (staged)
                    {
                        keyListPass<true>(
                            sKeys, 0, static_cast<int>(nKeys), invTemp, finalMax, invDen, kbits, lp, hs, cs);
                    }
                    else
                    {
                        keyListPass<false>(
                            keys, 0, static_cast<int>(nKeys), invTemp, finalMax, invDen, kbits, lp, hs, cs);
                    }
                    __syncthreads();
                    if (ws.uniq && sUMin == sUMax)
                    {
                        kbits = sUMin; // one value under the prefix: every later pass selects its bits
                        break;
                    }
                    selectPass(hs, cs, lp, p, histVal, cntS, &sSum, &sKbits, ws.fastScan);
                    kbits = sKbits;
                    fromSub = ws.keySub && sSubN <= kSubCap;
                }
                firstPass = kPasses;
            }
        }
        if (tid == 0 && ws.bound)
        {
            rs->selKbits = kbits;
            rs->selSum = sSum;
            rs->selPass = firstPass;
            storeRelease(&rs->selState, 1u);
        }
        else if (tid == 0)
        {
            rs->selKbits = kbits;
            rs->selSum = sSum;
            rs->selPass = firstPass;
            unsigned const slot = atomicAdd(&ws.queue->count, 1u);
            if (slot < static_cast<unsigned>(kFusedVerifyMaxRows))
            {
                // (a staged microbenchmark launch without Select B keeps counting)
                if (stream)
                {
                    storeRelease(&ws.queue->srows[slot], static_cast<unsigned>(row) + 1u);
                }
                else
                {
                    ws.queue->rows[slot] = row;
                }
            }
        }
        return;
    }
    int const nList = static_cast<int>(min(nL, static_cast<unsigned>(kListMax)));
    float const* lval = ws.lval + static_cast<size_t>(row) * kListMax;
    int const* lidx = ws.lidx + static_cast<size_t>(row) * kListMax;
    bool const staged
        = listPath && static_cast<size_t>(nList) * (sizeof(float) + sizeof(int)) <= static_cast<size_t>(stashBytes);
    float* const sVal = reinterpret_cast<float*>(stash);
    int* const sIdx = reinterpret_cast<int*>(stash) + nList;
    if (staged)
    {
        stageLists<float, int>(sVal, lval, sIdx, lidx, nList);
    }
    auto const listVal = [&](int i) { return staged ? sVal[i] : __ldcg(&lval[i]); };
    auto const listIdx = [&](int i) { return staged ? sIdx[i] : __ldcg(&lidx[i]); };
    InT const* in = static_cast<InT const*>(params.logits) + static_cast<size_t>(row) * params.ld;
    float const finalMax = __ldcg(&rs->maxVal);
    float const invDen = __ldcg(&rs->invDen);
    float const invTemp = invTemperature(params.temperature, row);
    int const d = params.vocab;
    int const n4 = d / 4;
    for (int lp = 1; lp < kPasses; ++lp)
    {
        for (int i = tid; i < kBuckets; i += kThreads)
        {
            hs[i] = 0ull;
            cs[i] = 0;
        }
        if (tid == 0)
        {
            sUMin = ~0u;
            sUMax = 0u;
        }
        __syncthreads();
        bool const uniq = ws.uniq && listPath;
        if (listPath)
        {
            // Every element of the pass-0 threshold bucket and above is listed: the same integer histograms.
            int const lsb = fa::calcStartBit<float>(lp);
            uint32_t const lmask = fa::calcMask<float>(lp);
            int const lpsb = fa::calcStartBit<float>(lp - 1);
            unsigned mn = ~0u;
            unsigned mx = 0u;
            for (int i = tid; i < nList; i += kThreads)
            {
                float const x = listVal(i);
                auto const bits = fa::twiddleIn(x, false);
                if (((bits >> lpsb) << lpsb) == kbits)
                {
                    int const b = static_cast<int>((bits >> lsb) & lmask);
                    atomicAdd(hs + b, static_cast<unsigned long long>(fa::calcMantissa(x)));
                    atomicAdd(cs + b, 1);
                    mn = min(mn, static_cast<unsigned>(bits));
                    mx = max(mx, static_cast<unsigned>(bits));
                }
            }
            if (uniq)
            {
                mn = __reduce_min_sync(0xffffffffu, mn);
                mx = __reduce_max_sync(0xffffffffu, mx);
                if (lane == 0)
                {
                    atomicMin(&sUMin, mn);
                    atomicMax(&sUMax, mx);
                }
            }
        }
        else
        {
            rowPass(in, 0, n4, invTemp, finalMax, invDen, kbits, lp, hs, cs);
        }
        __syncthreads();
        if (uniq && sUMin == sUMax)
        {
            // Every listed entry under the prefix holds one value: this pass and the later ones each have one
            // non-empty bucket, which the selection takes whatever the sums, so the threshold is that value.
            kbits = sUMin;
            break;
        }
        selectPass(hs, cs, lp, p, histVal, cntS, &sSum, &sKbits, ws.fastScan);
        kbits = sKbits;
    }
    float const thr = fa::twiddleOut<float>(kbits, false);
    // Chain tid: the kept values at indices tid, tid + 1024, ... in ascending order, accumulated from 0.
    float acc = 0.0f;
    bool sorted = false;
    if (listPath)
    {
        // Counting sort of the kept list members by chain, then each chain in index order.
        chainCount[tid] = 0;
        __syncthreads();
        for (int i = tid; i < nList; i += kThreads)
        {
            if (listVal(i) >= thr)
            {
                atomicAdd(&chainCount[listIdx(i) & (static_cast<int>(kThreads) - 1)], 1);
                atomicAdd(&nK, 1);
            }
        }
        __syncthreads();
        sorted = nK <= kSortKept;
        if (sorted)
        {
            int const myCount = chainCount[tid];
            int myStart = 0;
            BlockScan(scanTemp).ExclusiveSum(myCount, myStart);
            chainStart[tid] = myStart;
            __syncthreads();
            chainCount[tid] = myStart; // the scatter cursor
            __syncthreads();
            for (int i = tid; i < nList; i += kThreads)
            {
                float const x = listVal(i);
                if (x >= thr)
                {
                    int const idx = listIdx(i);
                    int const slot = atomicAdd(&chainCount[idx & (static_cast<int>(kThreads) - 1)], 1);
                    kv[slot] = x;
                    ki[slot] = idx;
                }
            }
            __syncthreads();
            int const s0 = chainStart[tid];
            int const s1 = s0 + myCount;
            for (int a = s0 + 1; a < s1; ++a)
            {
                int const key = ki[a];
                float const val = kv[a];
                int b = a - 1;
                while (b >= s0 && ki[b] > key)
                {
                    ki[b + 1] = ki[b];
                    kv[b + 1] = kv[b];
                    --b;
                }
                ki[b + 1] = key;
                kv[b + 1] = val;
            }
            for (int a = s0; a < s1; ++a)
            {
                acc += kv[a];
            }
        }
    }
    if (!sorted)
    {
        for (int k0 = 0; k0 * static_cast<int>(kThreads) < d; k0 += kChainUnroll)
        {
            InT raw[kChainUnroll];
#pragma unroll
            for (int u = 0; u < kChainUnroll; ++u)
            {
                int const i = tid + (k0 + u) * static_cast<int>(kThreads);
                raw[u] = i < d ? in[i] : InT{};
            }
#pragma unroll
            for (int u = 0; u < kChainUnroll; ++u)
            {
                int const i = tid + (k0 + u) * static_cast<int>(kThreads);
                if (i < d)
                {
                    float const val = prob1(raw + u, invTemp, finalMax, invDen);
                    if (val >= thr)
                    {
                        acc += val;
                    }
                }
            }
        }
    }
    typedef cub::BlockReduce<float, kThreads> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp;
    float const totalSum = BlockReduce(temp).Sum(acc);
    if (tid == 0)
    {
        rs->thr = thr;
        rs->norm = (totalSum > 1e-8f) ? (1.0f / totalSum) : 1.0f;
        if (ws.bound && kSplit)
        {
            storeRelease(&rs->selState, 2u);
        }
    }
    (void) lane;
}

// Streamed Select B: after a row's selectRow (thread 0 wrote its results or published it), count the row as finished.
__device__ __forceinline__ void selectTail(Ws const& ws)
{
    if (threadIdx.x == 0)
    {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device>(ws.queue->tails)
            .fetch_add(1u, cuda::memory_order_release);
    }
}

template <typename InT, bool kSplit, bool kStream>
__global__ void __launch_bounds__(kThreads, 1) fusedVerifySelectKernel(FusedVerifyParams const params, Ws const ws)
{
    extern __shared__ __align__(16) unsigned char dyn[];
    int const row = blockIdx.x;
    pdlTrigger();
    if (isPadding(params, row / (params.numDraft + 1)))
    {
        return; // Map and Hist skipped the row: its histogram and list stay empty
    }
    pdlWait();
    selectRow<InT, kSplit>(params, ws, row, dyn, false, kStream);
    if constexpr (kStream)
    {
        selectTail(ws);
    }
}

//! fusedVerifyHistKeyKernel modes.
constexpr int kHistTail = 1;       // the row's last CTA runs Select A
constexpr int kHistTailPasses = 2; // ... and passes 1 and 2 of a row off the list path, from the recorded patterns
constexpr int kHistCountEarly = 4; // count the patterns before the wait on the Map, list after it
constexpr int kHistStream = 8;     // Select B streams the rows the tails queue
constexpr int kHistListSmem = 16;  // Select A copies the row's list (or pattern list) to the free shared memory
constexpr int kHistKeyRow = 32;    // the row's pattern list holds up to kRowKeyListMax entries (else kKeyListMax)
constexpr int kHistBound = 64;     // row-bound Select B: CTA 0 marks the row past the Map; the tail hands over by state

// The tail's shared memory past Select A's own: the Hist body's key table and staging are free by then.
static_assert(histKeySmemBytes() > selectSmemBytes() && selectSmemBytes() % 16 == 0);
constexpr int kListSmemBytes = static_cast<int>(histKeySmemBytes() - selectSmemBytes());

__global__ void __launch_bounds__(kHistThreads, 1)
    fusedVerifyHistKeyKernel(FusedVerifyParams const params, Ws const ws, int const mode)
{
    extern __shared__ __align__(16) unsigned char dyn[];
    unsigned* tab = reinterpret_cast<unsigned*>(dyn);
    unsigned* hiS = tab + kKeyWords;
    unsigned* loS = hiS + kBuckets;
    unsigned* cnS = loS + kBuckets;
    unsigned long long* stage = reinterpret_cast<unsigned long long*>(cnS + kBuckets);
    __shared__ unsigned sCounted;
    __shared__ unsigned sStageN;
    __shared__ unsigned sKeyBase;
    __shared__ int sLast;
    int const row = blockIdx.y;
    int const C = gridDim.x;
    int const cta = blockIdx.x;
    int const tid = threadIdx.x;
    pdlTrigger();
    if (isPadding(params, row / (params.numDraft + 1)))
    {
        return;
    }
    for (int i = tid; i < static_cast<int>(histKeyZeroBytes() / sizeof(uint4)); i += kHistThreads)
    {
        reinterpret_cast<uint4*>(dyn)[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid == 0)
    {
        sCounted = 0u;
        sStageN = 0u;
    }
    RowState* rs = ws.rows + row;
    float const invTemp = invTemperature(params.temperature, row);
    uint2 const* in4 = reinterpret_cast<uint2 const*>(
        static_cast<__nv_bfloat16 const*>(params.logits) + static_cast<size_t>(row) * params.ld);
    float* lval = ws.lval + static_cast<size_t>(row) * kListMax;
    int* lidx = ws.lidx + static_cast<size_t>(row) * kListMax;
    int const n4 = params.vocab / 4;
    int const v0 = static_cast<int>((static_cast<int64_t>(n4) * cta) / C);
    int const v1 = static_cast<int>((static_cast<int64_t>(n4) * (cta + 1)) / C);
    int const first = v0 + tid;
    // The logits precede the Map (stream order): they load before the wait, and with kHistCountEarly the pattern
    // counts (which need nothing of the Map's) are taken before it too.
    uint2 const next = first < v1 ? in4[first] : make_uint2(0u, 0u);
    bool const early = (mode & kHistCountEarly) != 0;
    if (early)
    {
        __syncthreads();
        keyElementPass<false, true>(in4, v0, v1, next, tab, 0.0f, 0.0f, 0.0f, 0.0f, rs, lval, lidx);
    }
    pdlWait();
    if ((mode & kHistBound) != 0 && cta == 0 && tid == 0)
    {
        storeRelease(&rs->histGo, 1u);
    }
    float const finalMax = __ldcg(&rs->maxVal);
    float const invDen = __ldcg(&rs->invDen);
    float const xFloor = listLogitFloor(invTemp, finalMax, invDen);
    __syncthreads();
    if (early)
    {
        uint2 const nx = first < v1 ? in4[first] : make_uint2(0u, 0u);
        keyElementPass<true, false>(in4, v0, v1, nx, tab, xFloor, invTemp, finalMax, invDen, rs, lval, lidx);
    }
    else
    {
        keyElementPass<true, true>(in4, v0, v1, next, tab, xFloor, invTemp, finalMax, invDen, rs, lval, lidx);
    }
    __syncthreads();
    unsigned counted = keyScan(tab, hiS, loS, cnS, stage, &sStageN, invTemp, finalMax, invDen, false);
    counted = __reduce_add_sync(0xffffffffu, counted);
    if ((tid & 31) == 0)
    {
        atomicAdd(&sCounted, counted);
    }
    __syncthreads();
    // A 16-bit counter that wrapped (one pattern more than kKeyRange times in this CTA) leaves the counts short of the
    // CTA's elements: rebuild from zero, kKeyRange elements (kKeyRange / 4 vectors, rounded down) at a time.
    if (sCounted != 4u * static_cast<unsigned>(v1 - v0))
    {
        for (int i = tid; i < static_cast<int>(histKeyZeroBytes() / sizeof(uint4)); i += kHistThreads)
        {
            reinterpret_cast<uint4*>(dyn)[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        if (tid == 0)
        {
            sStageN = 0u;
        }
        constexpr int kSub = kKeyRange / 4;
        for (int s0 = v0; s0 < v1; s0 += kSub)
        {
            int const s1 = min(v1, s0 + kSub);
            uint2 const nx = s0 + tid < s1 ? in4[s0 + tid] : make_uint2(0u, 0u);
            keyElementPass<false, true>(in4, s0, s1, nx, tab, 0.0f, invTemp, finalMax, invDen, rs, lval, lidx);
            __syncthreads();
            keyScan(tab, hiS, loS, cnS, stage, &sStageN, invTemp, finalMax, invDen, true);
            __syncthreads();
        }
    }
    __syncthreads();
    // A CTA over its own stage cap left entries out: it pushes the row over its cap (the row re-reads in Select B).
    unsigned const rowCap
        = (mode & kHistKeyRow) ? static_cast<unsigned>(kRowKeyListMax) : static_cast<unsigned>(kKeyListMax);
    if (tid == 0)
    {
        sKeyBase = atomicAdd(&rs->nKeys, sStageN > static_cast<unsigned>(kKeyListMax) ? rowCap + 1u : sStageN);
    }
    for (int i = tid; i < kBuckets; i += kHistThreads)
    {
        unsigned long long const c = cnS[i];
        if (c != 0ull)
        {
            unsigned long long const h = (static_cast<unsigned long long>(hiS[i]) << 11) + loS[i];
            atomicAdd(&rs->hist[i], (c << kCountShift) + h);
        }
    }
    __syncthreads();
    {
        unsigned const base = sKeyBase;
        unsigned long long* keys = ws.keys + static_cast<size_t>(row) * kRowKeyListMax;
        unsigned const n = min(sStageN, static_cast<unsigned>(kKeyListMax));
        for (unsigned i = tid; i < n && base + i < rowCap; i += kHistThreads)
        {
            keys[base + i] = stage[i];
        }
    }
    if ((mode & kHistTail) == 0)
    {
        return;
    }
    // Arrival (Map's form: the launch adds kHistThreads per row); the row's last CTA runs its Select.
    __threadfence();
    __syncthreads();
    if (tid == 0)
    {
        unsigned long long const add
            = static_cast<unsigned long long>(kHistThreads / C + (cta < kHistThreads % C ? 1 : 0));
        unsigned long long const old = cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>(rs->histArrive)
                                           .fetch_add(add, cuda::memory_order_acq_rel);
        sLast = ((old + add) % kHistThreads) == 0;
    }
    __syncthreads();
    if (!sLast)
    {
        return;
    }
    __threadfence();
    bool const stream = (mode & kHistStream) != 0;
    bool const listSmem = (mode & kHistListSmem) != 0;
    selectRow<__nv_bfloat16, true>(params, ws, row, dyn, (mode & kHistTailPasses) != 0, stream,
        listSmem ? dyn + selectSmemBytes() : nullptr, listSmem ? kListSmemBytes : 0, rowCap);
    if (stream && (mode & kHistBound) == 0)
    {
        selectTail(ws);
    }
}

// Select B: the queued rows (off the list path) on clusters of kSelCluster CTAs, each cluster looping over the queue
// from its index. Per row, the two row passes split across the ranks (each rank bins a slice of the row into its own
// histograms; the selections read the sums over the ranks: integer adds, order-free) and so do the 1024 chain sums
// (each chain is still accumulated in index order from 0: S warps load its elements, then add them warp to warp in
// index order); rank 0 reduces the 1024 chain sums as fusedVerifySelectKernel does. The results are that kernel's
// bit for bit. The last cluster to finish leaves the queue empty.
constexpr int kSelCluster = 8;
// Variant bit 27 (and invokeFusedVerify's kFusedVerifyKeepSelectBWait): Select B waits for the whole Hist / Select A
// grid, then takes the queue in slot order.
constexpr int kVariantSelectBWait = 0x8000000;
// Variant bit 29 (and invokeFusedVerify's kFusedVerifyKeepMapK4): the Map takes four slices per CTA in the 64-row
// class.
constexpr int kVariantMapK4 = 0x20000000;
// Variant bit 26 (kFusedVerifyKeepChainPre): the Chain draws and reads the draft-token logits after the wait, one row
// at a time. Bit 28 (kFusedVerifyKeepChainTail): the Chain's last CTA scans the tiles on one thread. Bit 30
// (kFusedVerifyKeepListSmem): Select A in the Hist tail reads the row's list (or pattern list) from global memory on
// every pass.
constexpr int kVariantKeepChainPre = 0x4000000;
constexpr int kVariantKeepChainTail = 0x10000000;
constexpr int kVariantKeepListSmem = 0x40000000;
// Variant bit 31 (kFusedVerifyKeepKeyList8K): a row's pattern list holds at most kKeyListMax entries.
constexpr int kVariantKeepKeyList8K = static_cast<int>(0x80000000u);
// Variant bit 25 (invokeFusedVerify's default; kFusedVerifyKeepCountLate keeps the late count): the BF16 pattern Hist
// counts the patterns before the wait on the Map (they need only the logits) and lists after it.
constexpr int kVariantCountEarly = 0x2000000;
// Variant bit 3 (kFusedVerifyKeepSelScan): the selections' original scans (thread 0 reading shared memory chunk by
// chunk after four block barriers) instead of selectPassFast.
constexpr int kVariantKeepSelScan = 0x8;
// invokeFusedVerifyStages2's second variant word (microbenchmark only; bit 3 above clears both too): bit 0 keeps every
// pass when the entries under the prefix hold one value, bit 1 bins pass 2 of the pattern passes from every pair.
constexpr int kVariant2NoUniq = 0x1;
constexpr int kVariant2NoKeySub = 0x2;
// Bit 2: the queue-fed Select B (kSelHeavyClusters clusters) instead of one cluster per row.
constexpr int kVariant2NoBound = 0x4;
// Select B clusters (invokeFusedVerify's choice).
constexpr int kSelHeavyClusters = 24;
// Chain elements per thread on the split chain sums.
constexpr int kChainPer = (kFusedVerifyMaxVocab / static_cast<int>(kThreads) + kSelCluster - 1) / kSelCluster;

constexpr size_t selectHeavySmemBytes()
{
    return 2 * kBuckets * (sizeof(unsigned long long) + sizeof(int)) + kBuckets * (sizeof(float) + sizeof(int))
        + kThreads * sizeof(float);
}

// The next queued row for this cluster when Select B streams (thread 0 of rank 0): the cluster takes the next slot and
// waits until a Select A publishes a row in it, or until every row's Select A has finished without filling it (-1).
// rows: the call's non-padding rows (each counts itself once in tails).
__device__ __forceinline__ int streamedRow(HeavyQueue* queue, unsigned const rows)
{
    unsigned const slot = atomicAdd(&queue->next, 1u);
    while (true)
    {
        if (slot < static_cast<unsigned>(kFusedVerifyMaxRows))
        {
            unsigned const v = loadAcquire(&queue->srows[slot]);
            if (v != 0u)
            {
                queue->srows[slot] = 0u;
                return static_cast<int>(v - 1u);
            }
        }
        if (loadAcquire(&queue->tails) >= rows)
        {
            // Every Select A has finished: its publication precedes its count, so the slot's row (if any) is visible.
            if (slot < min(loadAcquire(&queue->count), static_cast<unsigned>(kFusedVerifyMaxRows)))
            {
                continue;
            }
            return -1;
        }
        __nanosleep(64);
    }
}

template <typename InT, bool kStream>
__global__ void __launch_bounds__(kThreads, 1) fusedVerifySelectHeavyKernel(FusedVerifyParams const params, Ws const ws)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
    __trap();
#else
    extern __shared__ __align__(16) unsigned char dyn[];
    // Pass 1 and pass 2 bin into separate buffers: other ranks may still read the pass-1 sums while this rank bins
    // pass 2.
    unsigned long long* hs1 = reinterpret_cast<unsigned long long*>(dyn);
    int* cs1 = reinterpret_cast<int*>(hs1 + kBuckets);
    unsigned long long* hs2 = reinterpret_cast<unsigned long long*>(cs1 + kBuckets);
    int* cs2 = reinterpret_cast<int*>(hs2 + kBuckets);
    float* histVal = reinterpret_cast<float*>(cs2 + kBuckets);
    int* cntS = reinterpret_cast<int*>(histVal + kBuckets);
    float* chainAcc = reinterpret_cast<float*>(cntS + kBuckets);
    __shared__ float sSum;
    __shared__ unsigned sKbits;
    __shared__ unsigned sCount;
    __shared__ int sPass;
    __shared__ int sRow;
    using BlockReduce = cub::BlockReduce<float, kThreads>;
    __shared__ typename BlockReduce::TempStorage reduceTemp;
    cg::cluster_group cluster = cg::this_cluster();
    int const S = static_cast<int>(cluster.num_blocks());
    int const rank = static_cast<int>(cluster.block_rank());
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const d = params.vocab;
    int const n4 = d / 4;
    int const v0 = static_cast<int>((static_cast<int64_t>(n4) * rank) / S);
    int const v1 = static_cast<int>((static_cast<int64_t>(n4) * (rank + 1)) / S);
    // Chains: this rank's kThreads / S; warp w takes chain block w % cblocks (32 chains, one per lane) and part
    // w / cblocks of each chain's elements.
    int const cpr = static_cast<int>(kThreads) / S;
    int const cblocks = cpr / 32;
    int const warpId = tid >> 5;
    int const part = warpId / cblocks;
    int const local = (warpId % cblocks) * 32 + lane;
    int const c = rank * cpr + local;
    int const nk = (d - c + static_cast<int>(kThreads) - 1) / static_cast<int>(kThreads);
    int const per = ((d + static_cast<int>(kThreads) - 1) / static_cast<int>(kThreads) + S - 1) / S;
    int const k0 = part * per;
    pdlTrigger();
    unsigned count = 0u;
    unsigned rowsLive = 0u;
    if constexpr (kStream)
    {
        // No wait on the Hist / Select A grid: rows start as their Select A publishes them.
        int const b = tid;
        bool const padReq = b < params.batch && isPadding(params, b);
        int const pads = __syncthreads_count(padReq);
        rowsLive = static_cast<unsigned>((params.batch - pads) * (params.numDraft + 1));
        // Every rank has started before rank 0 writes into its shared memory.
        cluster.sync();
    }
    else
    {
        pdlWait();
        if (tid == 0)
        {
            sCount = min(__ldcg(&ws.queue->count), static_cast<unsigned>(kFusedVerifyMaxRows));
        }
        __syncthreads();
        count = sCount;
    }
    for (unsigned q = blockIdx.y;; q += gridDim.y)
    {
        int row = -1;
        if constexpr (kStream)
        {
            if (rank == 0 && tid == 0)
            {
                int const r = streamedRow(ws.queue, rowsLive);
                for (int k = 0; k < S; ++k)
                {
                    *cluster.map_shared_rank(&sRow, k) = r;
                }
            }
            cluster.sync();
            row = sRow;
        }
        else
        {
            row = q < count ? __ldcg(&ws.queue->rows[q]) : -1;
        }
        if (row < 0)
        {
            break;
        }
        RowState* rs = ws.rows + row;
        if (tid == 0)
        {
            sKbits = __ldcg(&rs->selKbits);
            sSum = __ldcg(&rs->selSum);
            sPass = __ldcg(&rs->selPass);
        }
        __syncthreads();
        unsigned kbits = sKbits;
        float const p = params.topP[row];
        InT const* in = static_cast<InT const*>(params.logits) + static_cast<size_t>(row) * params.ld;
        float const finalMax = __ldcg(&rs->maxVal);
        float const invDen = __ldcg(&rs->invDen);
        float const invTemp = invTemperature(params.temperature, row);
        // The passes Select A left (none when it binned them from the row's patterns).
        for (int lp = sPass; lp < kPasses; ++lp)
        {
            unsigned long long* hb = lp == 1 ? hs1 : hs2;
            int* cb = lp == 1 ? cs1 : cs2;
            for (int i = tid; i < kBuckets; i += kThreads)
            {
                hb[i] = 0ull;
                cb[i] = 0;
            }
            __syncthreads();
            rowPass(in, v0, v1, invTemp, finalMax, invDen, kbits, lp, hb, cb);
            cluster.sync();
            selectPassOf(
                [&](int i, unsigned long long& value, int& cnt)
                {
                    for (int r = 0; r < S; ++r)
                    {
                        value += *cluster.map_shared_rank(hb + i, r);
                        cnt += *cluster.map_shared_rank(cb + i, r);
                    }
                },
                lp, p, histVal, cntS, &sSum, &sKbits, ws.fastScan);
            kbits = sKbits;
        }
        float const thr = fa::twiddleOut<float>(kbits, false);
        // Every warp computes its part's kept values first; only the ordered adds wait on the previous part.
        float val[kChainPer];
        unsigned kept = 0u;
        static_assert(kChainPer <= 32, "one keep bit per chain element");
#pragma unroll
        for (int u = 0; u < kChainPer; ++u)
        {
            int const k = k0 + u;
            InT const raw = (u < per && k < nk) ? in[c + k * static_cast<int>(kThreads)] : InT{};
            val[u] = prob1(&raw, invTemp, finalMax, invDen);
            kept |= (u < per && k < nk && val[u] >= thr) ? (1u << u) : 0u;
        }
        for (int t = 0; t < S; ++t)
        {
            if (part == t)
            {
                float a = t == 0 ? 0.0f : chainAcc[local];
#pragma unroll
                for (int u = 0; u < kChainPer; ++u)
                {
                    if ((kept >> u) & 1u)
                    {
                        a = __fadd_rn(a, val[u]);
                    }
                }
                chainAcc[local] = a;
            }
            __syncthreads();
        }
        cluster.sync();
        if (rank == 0)
        {
            float const a = *cluster.map_shared_rank(chainAcc + (tid % cpr), tid / cpr);
            float const totalSum = BlockReduce(reduceTemp).Sum(a);
            if (tid == 0)
            {
                rs->thr = thr;
                rs->norm = (totalSum > 1e-8f) ? (1.0f / totalSum) : 1.0f;
            }
        }
        // The other ranks keep their chain sums (and the next row's buffers) until rank 0 has read them.
        cluster.sync();
        if (rank == 0 && tid == 0)
        {
            rs->nKeys = 0u;
        }
    }
    if (rank == 0 && tid == 0)
    {
        // Every rank of every cluster read the count before its cluster's rank 0 gets here.
        __threadfence();
        unsigned const prev = atomicAdd(&ws.queue->done, 1u);
        if (prev == gridDim.y - 1)
        {
            ws.queue->count = 0u;
            ws.queue->done = 0u;
            if constexpr (kStream)
            {
                ws.queue->next = 0u;
                ws.queue->tails = 0u;
            }
        }
    }
#endif
}

// Row-bound Select B (BF16 pattern Hist): cluster q takes row q. It starts as soon as the row's Hist is past the Map
// and computes the row's chain values (fusedVerifySelectHeavyKernel's split) while the row's Select A still runs; when
// Select A hands the row over (selState 1) it runs the passes left, then only the kept mask, the ordered adds and the
// reduction remain; a row Select A finished (selState 2) ends the cluster. Same instructions per value and the same
// order as fusedVerifySelectHeavyKernel, so the same bits. The cluster clears the row's hand-over state.
template <typename InT>
__global__ void __launch_bounds__(kThreads, 1) fusedVerifySelectBoundKernel(FusedVerifyParams const params, Ws const ws)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
    __trap();
#else
    extern __shared__ __align__(16) unsigned char dyn[];
    unsigned long long* hs1 = reinterpret_cast<unsigned long long*>(dyn);
    int* cs1 = reinterpret_cast<int*>(hs1 + kBuckets);
    unsigned long long* hs2 = reinterpret_cast<unsigned long long*>(cs1 + kBuckets);
    int* cs2 = reinterpret_cast<int*>(hs2 + kBuckets);
    float* histVal = reinterpret_cast<float*>(cs2 + kBuckets);
    int* cntS = reinterpret_cast<int*>(histVal + kBuckets);
    float* chainAcc = reinterpret_cast<float*>(cntS + kBuckets);
    __shared__ float sSum;
    __shared__ unsigned sKbits;
    __shared__ int sPass;
    __shared__ unsigned sState;
    using BlockReduce = cub::BlockReduce<float, kThreads>;
    __shared__ typename BlockReduce::TempStorage reduceTemp;
    cg::cluster_group cluster = cg::this_cluster();
    int const S = static_cast<int>(cluster.num_blocks());
    int const rank = static_cast<int>(cluster.block_rank());
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const row = blockIdx.y;
    int const d = params.vocab;
    int const n4 = d / 4;
    int const v0 = static_cast<int>((static_cast<int64_t>(n4) * rank) / S);
    int const v1 = static_cast<int>((static_cast<int64_t>(n4) * (rank + 1)) / S);
    int const cpr = static_cast<int>(kThreads) / S;
    int const cblocks = cpr / 32;
    int const warpId = tid >> 5;
    int const part = warpId / cblocks;
    int const local = (warpId % cblocks) * 32 + lane;
    int const c = rank * cpr + local;
    int const nk = (d - c + static_cast<int>(kThreads) - 1) / static_cast<int>(kThreads);
    int const per = ((d + static_cast<int>(kThreads) - 1) / static_cast<int>(kThreads) + S - 1) / S;
    int const k0 = part * per;
    pdlTrigger();
    if (isPadding(params, row / (params.numDraft + 1)))
    {
        return; // the Hist skipped the row (uniform over the cluster)
    }
    RowState* rs = ws.rows + row;
    InT const* in = static_cast<InT const*>(params.logits) + static_cast<size_t>(row) * params.ld;
    // The logits precede the launches: this rank's chain elements load before any wait.
    InT raw[kChainPer];
#pragma unroll
    for (int u = 0; u < kChainPer; ++u)
    {
        int const k = k0 + u;
        raw[u] = (u < per && k < nk) ? in[c + k * static_cast<int>(kThreads)] : InT{};
    }
    if (tid == 0)
    {
        while (loadAcquire(&rs->histGo) == 0u)
        {
            __nanosleep(64);
        }
    }
    __syncthreads();
    float const finalMax = __ldcg(&rs->maxVal);
    float const invDen = __ldcg(&rs->invDen);
    float const invTemp = invTemperature(params.temperature, row);
    float val[kChainPer];
#pragma unroll
    for (int u = 0; u < kChainPer; ++u)
    {
        val[u] = prob1(raw + u, invTemp, finalMax, invDen);
    }
    if (tid == 0)
    {
        unsigned st;
        while ((st = loadAcquire(&rs->selState)) == 0u)
        {
            __nanosleep(64);
        }
        sState = st;
        if (st == 1u)
        {
            sKbits = __ldcg(&rs->selKbits);
            sSum = __ldcg(&rs->selSum);
            sPass = __ldcg(&rs->selPass);
        }
    }
    __syncthreads();
    if (sState == 1u)
    {
        unsigned kbits = sKbits;
        float const p = params.topP[row];
        for (int lp = sPass; lp < kPasses; ++lp)
        {
            unsigned long long* hb = lp == 1 ? hs1 : hs2;
            int* cb = lp == 1 ? cs1 : cs2;
            for (int i = tid; i < kBuckets; i += kThreads)
            {
                hb[i] = 0ull;
                cb[i] = 0;
            }
            __syncthreads();
            rowPass(in, v0, v1, invTemp, finalMax, invDen, kbits, lp, hb, cb);
            cluster.sync();
            selectPassOf(
                [&](int i, unsigned long long& value, int& cnt)
                {
                    for (int r = 0; r < S; ++r)
                    {
                        value += *cluster.map_shared_rank(hb + i, r);
                        cnt += *cluster.map_shared_rank(cb + i, r);
                    }
                },
                lp, p, histVal, cntS, &sSum, &sKbits, ws.fastScan);
            kbits = sKbits;
        }
        float const thr = fa::twiddleOut<float>(kbits, false);
        unsigned kept = 0u;
#pragma unroll
        for (int u = 0; u < kChainPer; ++u)
        {
            int const k = k0 + u;
            kept |= (u < per && k < nk && val[u] >= thr) ? (1u << u) : 0u;
        }
        for (int t = 0; t < S; ++t)
        {
            if (part == t)
            {
                float a = t == 0 ? 0.0f : chainAcc[local];
#pragma unroll
                for (int u = 0; u < kChainPer; ++u)
                {
                    if ((kept >> u) & 1u)
                    {
                        a = __fadd_rn(a, val[u]);
                    }
                }
                chainAcc[local] = a;
            }
            __syncthreads();
        }
        cluster.sync();
        if (rank == 0)
        {
            float const a = *cluster.map_shared_rank(chainAcc + (tid % cpr), tid / cpr);
            float const totalSum = BlockReduce(reduceTemp).Sum(a);
            if (tid == 0)
            {
                rs->thr = thr;
                rs->norm = (totalSum > 1e-8f) ? (1.0f / totalSum) : 1.0f;
                rs->nKeys = 0u;
            }
        }
    }
    // Every rank has read the hand-over state (and rank 0 the chain sums) before rank 0 clears it.
    cluster.sync();
    if (rank == 0 && tid == 0)
    {
        rs->histGo = 0u;
        rs->selState = 0u;
    }
#endif
}

// The renormalized target probabilities of one row (oracle only).
template <typename InT>
__global__ void __launch_bounds__(kThreads) fusedVerifyDebugProbsKernel(FusedVerifyParams const params, Ws const ws)
{
    int const row = blockIdx.y;
    pdlTrigger();
    pdlWait();
    bool const pad = isPadding(params, row / (params.numDraft + 1));
    RowState const* rs = ws.rows + row;
    float const finalMax = pad ? 0.f : __ldcg(&rs->maxVal);
    float const invDen = pad ? 0.f : __ldcg(&rs->invDen);
    float const thr = pad ? 0.f : __ldcg(&rs->thr);
    float const norm = pad ? 0.f : __ldcg(&rs->norm);
    float const invTemp = invTemperature(params.temperature, row);
    InT const* in = static_cast<InT const*>(params.logits) + static_cast<size_t>(row) * params.ld;
    float* out = params.debugProbs + static_cast<size_t>(row) * params.vocab;
    int const n4 = params.vocab / 4;
    for (int j = blockIdx.x * kThreads + threadIdx.x; j < n4; j += gridDim.x * kThreads)
    {
        float e[4];
        if (pad)
        {
            e[0] = e[1] = e[2] = e[3] = params.uniformProb;
        }
        else
        {
            probs4(in + 4 * static_cast<size_t>(j), invTemp, finalMax, invDen, e);
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                e[k] = (e[k] >= thr) ? e[k] * norm : 0.0f;
            }
        }
        reinterpret_cast<float4*>(out)[j] = make_float4(e[0], e[1], e[2], e[3]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. Chain: chainSpecSamplingMcFiKernel with the target probabilities computed in place.
// ---------------------------------------------------------------------------------------------------------------------

// FlashInfer's DeterministicInclusiveSum (include/flashinfer/sampling.cuh, FlashInfer v0.6.18). Copyright (c) 2024 by
// FlashInfer team, licensed under the Apache License, Version 2.0. The same copy as chainSpecSamplingMcFiSm107.cu's.
// clang-format off
__device__ __forceinline__ void deterministicInclusiveSum(const float* in_data, float* out_data,
                                                          float* smem_prefix_sum) {
  constexpr uint32_t VEC_SIZE = kChainVec;
  constexpr uint32_t BLOCK_THREADS = kThreads;
  float thread_data[VEC_SIZE];
  float thread_sum = 0;
#pragma unroll
  for (uint32_t i = 0; i < VEC_SIZE; ++i) {
    thread_sum += in_data[i];
    thread_data[i] = thread_sum;
  }

  float thread_exclusive_prefix_sum = thread_sum;

#pragma unroll
  for (uint32_t offset = 1; offset < 32; offset *= 2) {
    float tmp = __shfl_up_sync(0xffffffff, thread_exclusive_prefix_sum, offset);
    if ((threadIdx.x + 1) % (offset * 2) == 0) {
      thread_exclusive_prefix_sum += tmp;
    }
  }

  float warp_sum = __shfl_sync(0xffffffff, thread_exclusive_prefix_sum, threadIdx.x | 0xffffffff);
  if (threadIdx.x % 32 == 31) {
    thread_exclusive_prefix_sum = 0;
  }

#pragma unroll
  for (uint32_t offset = 16; offset >= 1; offset /= 2) {
    float tmp = __shfl_xor_sync(0xffffffff, thread_exclusive_prefix_sum, offset);
    if ((threadIdx.x + 1) % (offset * 2) == 0) {
      thread_exclusive_prefix_sum = tmp + thread_exclusive_prefix_sum;
    }
    if ((threadIdx.x + 1) % (offset * 2) == offset) {
      thread_exclusive_prefix_sum = tmp;
    }
  }

  smem_prefix_sum[threadIdx.x / 32] = warp_sum;
  __syncthreads();

  if (threadIdx.x < 32) {
    float warp_exclusive_prefix_sum =
        (threadIdx.x < BLOCK_THREADS / 32) ? smem_prefix_sum[threadIdx.x] : 0;

#pragma unroll
    for (uint32_t offset = 1; offset < 32; offset *= 2) {
      float tmp = __shfl_up_sync(0xffffffff, warp_exclusive_prefix_sum, offset);
      if ((threadIdx.x + 1) % (offset * 2) == 0) {
        warp_exclusive_prefix_sum += tmp;
      }
    }

    if (threadIdx.x % 32 == 31) {
      warp_exclusive_prefix_sum = 0;
    }

#pragma unroll
    for (uint32_t offset = 16; offset >= 1; offset /= 2) {
      float tmp = __shfl_xor_sync(0xffffffff, warp_exclusive_prefix_sum, offset);
      if ((threadIdx.x + 1) % (offset * 2) == 0) {
        warp_exclusive_prefix_sum = tmp + warp_exclusive_prefix_sum;
      }
      if ((threadIdx.x + 1) % (offset * 2) == offset) {
        warp_exclusive_prefix_sum = tmp;
      }
    }
    if (threadIdx.x < BLOCK_THREADS / 32) {
      smem_prefix_sum[threadIdx.x] = warp_exclusive_prefix_sum;
    }
  }
  __syncthreads();

#pragma unroll
  for (uint32_t i = 0; i < VEC_SIZE; ++i) {
    out_data[i] = smem_prefix_sum[threadIdx.x / 32] + thread_exclusive_prefix_sum + thread_data[i];
  }
}

// clang-format on

//! One target row's renorm inputs (padding: uniform).
struct TargetRow
{
    float invTemp;
    float finalMax;
    float invDen;
    float thr;
    float norm;
    bool pad;
    float uniform;
};

__device__ __forceinline__ TargetRow targetRow(FusedVerifyParams const& params, Ws const& ws, int64_t row, bool pad)
{
    TargetRow t{};
    t.pad = pad;
    t.uniform = params.uniformProb;
    if (!pad)
    {
        RowState const* rs = ws.rows + row;
        t.invTemp = invTemperature(params.temperature, row);
        t.finalMax = __ldcg(&rs->maxVal);
        t.invDen = __ldcg(&rs->invDen);
        t.thr = __ldcg(&rs->thr);
        t.norm = __ldcg(&rs->norm);
    }
    return t;
}

// The probability toppRenormDetV3 writes (the uniform fill on padding rows).
__device__ __forceinline__ float renorm(TargetRow const& t, float p)
{
    return (p >= t.thr) ? p * t.norm : 0.0f;
}

template <typename InT>
__device__ __forceinline__ float targetProb1(TargetRow const& t, InT const* rowPtr, uint32_t v)
{
    if (t.pad)
    {
        return t.uniform;
    }
    return renorm(t, prob1(rowPtr + v, t.invTemp, t.finalMax, t.invDen));
}

// loadResidual of chainSpecSamplingMcFiSm107.cu on the computed target probabilities.
template <typename InT>
__device__ __forceinline__ void loadResidual(TargetRow const& t, InT const* rowPtr, float const* draft, uint32_t base,
    uint32_t vocabSize, float (&relu)[kChainVec])
{
    float4 q = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (base < vocabSize)
    {
        if (t.pad)
        {
            q = make_float4(t.uniform, t.uniform, t.uniform, t.uniform);
        }
        else
        {
            float e[4];
            probs4(rowPtr + base, t.invTemp, t.finalMax, t.invDen, e);
            q = make_float4(renorm(t, e[0]), renorm(t, e[1]), renorm(t, e[2]), renorm(t, e[3]));
        }
        if (draft != nullptr)
        {
            d = *reinterpret_cast<float4 const*>(draft + base);
        }
    }
    relu[0] = max(q.x - d.x, 0.0f);
    relu[1] = max(q.y - d.y, 0.0f);
    relu[2] = max(q.z - d.z, 0.0f);
    relu[3] = max(q.w - d.w, 0.0f);
}

__device__ __forceinline__ float const* draftRow(FusedVerifyParams const& params, int64_t request, int32_t i)
{
    return params.draftBuf + params.slotIds[request] * params.slotStride + i * params.posStride;
}

//! The Chain kernel. kPre: the request's Philox uniforms and the target logits at the draft tokens (inputs of the call)
//! are read before the wait on the selections, every target row's renorm inputs load in one round, and one warp vote
//! finds the first rejected draft. kTail: the last CTA's tile scan is one running sum in tile order read by one warp
//! vote, and the outputs are written in parallel. Each form takes the same draws, sums and compares as the other.
template <typename InT, bool kPre, bool kTail>
__global__ void __launch_bounds__(kThreads, 1) fusedVerifyChainKernel(FusedVerifyParams const params, Ws const ws)
{
    using BlockReduce = cub::BlockReduce<float, kThreads, cub::BLOCK_REDUCE_WARP_REDUCTIONS>;
    using WarpReduce = cub::WarpReduce<float, 32>;
    static_assert(kMaxTiles <= 64 && kMaxDraft <= 32, "one warp votes over the tiles (two per lane) and the drafts");

    __shared__ union
    {
        typename BlockReduce::TempStorage reduce;
        float scan[kThreads / 32];
    } tempStorage;

    __shared__ float sTarget[kMaxDraft];
    __shared__ float sDraft[kMaxDraft];
    __shared__ float sUniform[kMaxDraft + 2];
    __shared__ TargetRow sRow[kMaxDraft + 1];
    __shared__ int32_t sPos;
    __shared__ float sU;
    __shared__ typename WarpReduce::TempStorage warpStorage[kChainWarps];
    __shared__ float4 sStage[kThreads];
    __shared__ int32_t sIsLast;
    __shared__ float sTileSum[kMaxTiles];
    __shared__ int32_t sTileLastOf[kMaxTiles];
    __shared__ float sRunning[kMaxTiles];
    __shared__ int32_t sChunk;
    __shared__ float sAggregate;
    __shared__ float sThreshold;
    __shared__ int32_t sLastValid;
    __shared__ int32_t sWinner;

    int64_t const row = blockIdx.y; // the request
    int32_t const G = static_cast<int32_t>(gridDim.x);
    int32_t const cta = static_cast<int32_t>(blockIdx.x);
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const numDraft = params.numDraft;
    uint32_t const vocabSize = static_cast<uint32_t>(params.vocab);
    ChainState* w = ws.chain + row;
    bool const pad = isPadding(params, static_cast<int32_t>(row));
    InT const* logits = static_cast<InT const*>(params.logits);

    // 1. FlashInfer's draws, identical in every CTA of the request. The draft rows precede the fused launches: their
    // probabilities load before the wait.
    if constexpr (kPre)
    {
        int32_t token = 0;
        float draftProb = 0.0f;
        InT raw{};
        if (tid < numDraft)
        {
            token = params.draftTokenIds[row * numDraft + tid];
            token = min(max(token, 0), static_cast<int32_t>(vocabSize) - 1);
            draftProb = draftRow(params, row, tid)[token];
            // So do the logits.
            raw = logits[(row * (numDraft + 1) + tid) * params.ld + token];
        }
        if (tid == 0)
        {
            // FlashInfer's draws in order: one per draft up to the first rejected one, one per later draft, then the
            // residual's (numDraft + 1 in all when every draft is accepted, numDraft + 2 otherwise).
            curandStatePhilox4_32_10_t state;
            curand_init(static_cast<unsigned long long>(params.seed[row]), static_cast<unsigned long long>(row),
                static_cast<unsigned long long>(params.offset[row]), &state);
            for (int32_t i = 0; i < numDraft + 2; ++i)
            {
                sUniform[i] = curand_uniform(&state);
            }
        }
        pdlWait();
        float target = 0.0f;
        if (tid <= numDraft)
        {
            TargetRow const t = targetRow(params, ws, row * (numDraft + 1) + tid, pad);
            sRow[tid] = t;
            if (tid < numDraft)
            {
                target = t.pad ? t.uniform : renorm(t, prob1(&raw, t.invTemp, t.finalMax, t.invDen));
            }
        }
        if (tid < 32)
        {
            __syncwarp();
            // The walk stops at the first draft with !(u x q_draft < q_target).
            bool const reject = tid < numDraft && !(sUniform[tid] * draftProb < target);
            unsigned const rejected = __ballot_sync(0xffffffffu, reject);
            if (tid == 0)
            {
                int32_t const pos = rejected != 0u ? __ffs(static_cast<int>(rejected)) - 1 : numDraft;
                sPos = pos;
                sU = sUniform[pos < numDraft ? numDraft + 1 : numDraft];
            }
        }
    }
    else
    {
        int32_t token = 0;
        if (tid < numDraft)
        {
            token = params.draftTokenIds[row * numDraft + tid];
            token = min(max(token, 0), static_cast<int32_t>(vocabSize) - 1);
            sDraft[tid] = draftRow(params, row, tid)[token];
        }
        // The Philox state (seed / offset precede the fused launches) is set up before the wait too.
        curandStatePhilox4_32_10_t state;
        if (tid == 0)
        {
            curand_init(static_cast<unsigned long long>(params.seed[row]), static_cast<unsigned long long>(row),
                static_cast<unsigned long long>(params.offset[row]), &state);
        }
        pdlWait();
        if (tid < numDraft)
        {
            int64_t const trow = row * (numDraft + 1) + tid;
            TargetRow const t = targetRow(params, ws, trow, pad);
            sTarget[tid] = targetProb1(t, logits + trow * params.ld, static_cast<uint32_t>(token));
        }
        __syncthreads();
        if (tid == 0)
        {
            int32_t pos = numDraft;
            for (int32_t i = 0; i < numDraft; ++i)
            {
                float const u = curand_uniform(&state);
                if (!(u * sDraft[i] < sTarget[i]))
                {
                    pos = i;
                    break;
                }
            }
            for (int32_t i = pos; i < numDraft; ++i)
            {
                curand_uniform(&state);
            }
            sPos = pos;
            sU = curand_uniform(&state);
        }
    }
    __syncthreads();

    int32_t const pos = sPos;
    int64_t const trow = row * (numDraft + 1) + pos;
    TargetRow const target = kPre ? sRow[pos] : targetRow(params, ws, trow, pad);
    InT const* rowPtr = logits + trow * params.ld;
    float const* draft = pos < numDraft ? draftRow(params, row, pos) : nullptr;
    int32_t const numTiles = static_cast<int32_t>((vocabSize + kTileSize - 1) / kTileSize);

    // 2. This CTA's thread lanes over every chunk (chainSpecSamplingMcFiSm107.cu's order). FlashInfer sums the residual
    //    per thread lane across the chunks in chunk order and reduces the 1024 lane sums once (the total); its scan
    //    reduces each chunk with a block Sum, i.e. per warp a cub warp Sum of the thread's ThreadReduce, then the 32
    //    warp sums in warp order. Every CTA writes the warp sums of its lanes per chunk and each lane's chunk-ordered
    //    sum, and the tail finishes both reductions.
    int32_t const lanesPerCta = static_cast<int32_t>(kThreads) / G;
    int32_t const laneInCta = tid % lanesPerCta;
    int32_t const sub = tid / lanesPerCta;
    int32_t const lane = cta * lanesPerCta + laneInCta;
    float laneSum = 0.0f;
    for (int32_t first = 0; first < numTiles; first += G)
    {
        int32_t const tile = first + sub;
        float relu[kChainVec] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (tile < numTiles)
        {
            uint32_t const base = static_cast<uint32_t>(tile) * kTileSize + static_cast<uint32_t>(lane) * kChainVec;
            loadResidual(target, rowPtr, draft, base, vocabSize, relu);
            int32_t localLast = -1;
#pragma unroll
            for (int32_t j = 0; j < kChainVec; ++j)
            {
                if (relu[j] > 0.0f && base + j < vocabSize)
                {
                    localLast = static_cast<int32_t>(base + j);
                }
            }
            float const warpSum = WarpReduce(warpStorage[tid / 32]).Sum(cub::ThreadReduce(relu, ::cuda::std::plus<>{}));
            int32_t const warpLast = __reduce_max_sync(0xffffffffu, localLast);
            if (tid % 32 == 0)
            {
                w->warpSum[tile][lane / 32] = warpSum;
                w->warpLast[tile][lane / 32] = warpLast;
            }
        }
        sStage[tid] = make_float4(relu[0], relu[1], relu[2], relu[3]);
        __syncthreads();
        if (sub == 0)
        {
            for (int32_t s = 0; s < G && first + s < numTiles; ++s)
            {
                float4 const r = sStage[s * lanesPerCta + laneInCta];
                laneSum += r.x;
                laneSum += r.y;
                laneSum += r.z;
                laneSum += r.w;
            }
        }
        __syncthreads();
    }
    if (sub == 0)
    {
        w->laneSum[lane] = laneSum;
    }
    __syncthreads();

    // 3. Arrival; the last CTA of the request runs FlashInfer's tail.
    if (tid == 0)
    {
        unsigned const add = static_cast<unsigned>(kThreads / G);
        __threadfence();
        unsigned const prev = cuda::atomic_ref<unsigned, cuda::thread_scope_device>(w->arrive).fetch_add(
            add, cuda::memory_order_acq_rel);
        sIsLast = ((prev + add) % static_cast<unsigned>(kThreads)) == 0;
    }
    __syncthreads();
    if (!sIsLast)
    {
        return;
    }
    float const total = BlockReduce(tempStorage.reduce).Sum(__ldcg(&w->laneSum[tid]));
    if (tid < numTiles)
    {
        float tileSum = __ldcg(&w->warpSum[tid][0]);
        int32_t tileLast = __ldcg(&w->warpLast[tid][0]);
        for (int32_t k = 1; k < kChainWarps; ++k)
        {
            tileSum = tileSum + __ldcg(&w->warpSum[tid][k]);
            tileLast = max(tileLast, __ldcg(&w->warpLast[tid][k]));
        }
        sTileSum[tid] = tileSum;
        sTileLastOf[tid] = tileLast;
    }
    __syncthreads();
    if constexpr (kTail)
    {
        if (tid == 0)
        {
            // FlashInfer's running sum over the tiles in order (at each tile its aggregate + local); the threshold
            // scales the lane-ordered total.
            float running = 0.0f;
#pragma unroll 16
            for (int32_t tile = 0; tile < numTiles; ++tile)
            {
                running += sTileSum[tile];
                sRunning[tile] = running;
            }
            sThreshold = sU * total;
        }
        __syncthreads();
        if (tid < 32)
        {
            float const u = sThreshold;
            // The chunk: the first tile whose running sum passes u.
            unsigned const lo = __ballot_sync(0xffffffffu, tid < numTiles && sRunning[tid] > u);
            unsigned const hi = __ballot_sync(0xffffffffu, tid + 32 < numTiles && sRunning[tid + 32] > u);
            int32_t const chunk
                = lo != 0u ? __ffs(static_cast<int>(lo)) - 1 : (hi != 0u ? 31 + __ffs(static_cast<int>(hi)) : -1);
            // The last tile with mass up to the chunk (every tile without one): a tile's last index lies inside the
            // tile, so the largest.
            int32_t const limit = chunk >= 0 ? chunk : numTiles - 1;
            int32_t const a = tid <= limit ? sTileLastOf[tid] : -1;
            int32_t const b = tid + 32 <= limit ? sTileLastOf[tid + 32] : -1;
            int32_t const lastValid = __reduce_max_sync(0xffffffffu, max(a, b));
            if (tid == 0)
            {
                sChunk = chunk;
                sAggregate = chunk > 0 ? sRunning[chunk - 1] : 0.0f;
                sLastValid = lastValid;
                sWinner = static_cast<int32_t>(vocabSize);
            }
        }
    }
    else
    {
        if (tid == 0)
        {
            float const u = sU * total;
            float aggregate = 0.0f;
            int32_t chunk = -1;
            int32_t lastValid = -1;
            for (int32_t tile = 0; tile < numTiles; ++tile)
            {
                float const local = sTileSum[tile];
                if (aggregate + local > u)
                {
                    chunk = tile;
                }
                if (sTileLastOf[tile] != -1)
                {
                    lastValid = sTileLastOf[tile];
                }
                if (chunk >= 0)
                {
                    break;
                }
                aggregate += local;
            }
            sChunk = chunk;
            sAggregate = aggregate;
            sThreshold = u;
            sLastValid = lastValid;
            sWinner = static_cast<int32_t>(vocabSize);
        }
    }
    __syncthreads();
    if (sChunk >= 0)
    {
        uint32_t const base = static_cast<uint32_t>(sChunk) * kTileSize + static_cast<uint32_t>(tid) * kChainVec;
        float relu[kChainVec];
        loadResidual(target, rowPtr, draft, base, vocabSize, relu);
        float probGt[kChainVec];
        bool valid[kChainVec];
#pragma unroll
        for (int32_t j = 0; j < kChainVec; ++j)
        {
            probGt[j] = relu[j] > 0.0f ? relu[j] : 0;
            valid[j] = relu[j] > 0.0f && base + j < vocabSize;
        }
        float inclusive[kChainVec];
        deterministicInclusiveSum(probGt, inclusive, tempStorage.scan);
        float const aggregate = sAggregate;
        float const u = sThreshold;
#pragma unroll
        for (int32_t j = 0; j < kChainVec; ++j)
        {
            if ((inclusive[j] + aggregate > u) && valid[j])
            {
                atomicMin(&sWinner, static_cast<int32_t>(base + j));
                break;
            }
        }
    }
    __syncthreads();
    if constexpr (kTail)
    {
        if (tid <= numDraft)
        {
            int32_t value = -1;
            if (tid < pos)
            {
                value = params.draftTokenIds[row * numDraft + tid];
            }
            else if (tid == pos)
            {
                value = sWinner;
                if (value == static_cast<int32_t>(vocabSize))
                {
                    value = sLastValid;
                }
            }
            params.outputTokenIds[row * (numDraft + 1) + tid] = value;
            if (tid == 0)
            {
                params.outputNumTokens[row] = pos + 1;
            }
        }
    }
    else
    {
        if (tid == 0)
        {
            int32_t token = sWinner;
            if (token == static_cast<int32_t>(vocabSize))
            {
                token = sLastValid;
            }
            int32_t* out = params.outputTokenIds + row * (numDraft + 1);
            for (int32_t i = 0; i < pos; ++i)
            {
                out[i] = params.draftTokenIds[row * numDraft + i];
            }
            out[pos] = token;
            for (int32_t i = pos + 1; i <= numDraft; ++i)
            {
                out[i] = -1;
            }
            params.outputNumTokens[row] = pos + 1;
        }
    }
}

// One launch, as a programmatic dependent of the preceding kernel when pdl.
template <typename Kernel>
cudaError_t launchEx(Kernel kernel, dim3 grid, unsigned threads, size_t smem, bool pdl, cudaStream_t stream,
    FusedVerifyParams const& params, Ws const& ws)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, params, ws);
}

template <typename InT, bool kMatch>
cudaError_t launchHist(
    FusedVerifyParams const& params, Ws const& ws, int histCtas, int rows, bool pdl, cudaStream_t stream)
{
    constexpr size_t histSmem = histSmemBytes();
    static cudaError_t const histAttr = cudaFuncSetAttribute(
        fusedVerifyHistKernel<InT, kMatch>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(histSmem));
    if (histAttr != cudaSuccess)
    {
        return histAttr;
    }
    return launchEx(fusedVerifyHistKernel<InT, kMatch>,
        dim3(static_cast<unsigned>(histCtas), static_cast<unsigned>(rows)), kHistThreads, histSmem, pdl, stream, params,
        ws);
}

cudaError_t launchHistKey(
    FusedVerifyParams const& params, Ws const& ws, int ctas, int rows, int mode, bool pdl, cudaStream_t stream)
{
    constexpr size_t smem = histKeySmemBytes();
    static cudaError_t const attr = cudaFuncSetAttribute(
        fusedVerifyHistKeyKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    if (attr != cudaSuccess)
    {
        return attr;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(ctas), static_cast<unsigned>(rows));
    cfg.blockDim = dim3(kHistThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, fusedVerifyHistKeyKernel, params, ws, mode);
}

// Key Hist CTAs per row: the call's Hist CTA count, at least enough that no CTA bins more than kKeyCtaMax elements.
inline int histKeyCtas(int histCtas, int vocab, int variant)
{
    int const forced = (variant >> 20) & 0xf;
    int const c = forced > 0 ? forced : histCtas;
    return std::max(c, (vocab + kKeyCtaMax - 1) / kKeyCtaMax);
}

template <typename InT, bool kSplit, bool kStream>
cudaError_t launchSelect(FusedVerifyParams const& params, Ws const& ws, int rows, bool pdl, cudaStream_t stream)
{
    constexpr size_t smem = selectSmemBytes();
    static cudaError_t const attr = cudaFuncSetAttribute(fusedVerifySelectKernel<InT, kSplit, kStream>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    if (attr != cudaSuccess)
    {
        return attr;
    }
    return launchEx(fusedVerifySelectKernel<InT, kSplit, kStream>, dim3(static_cast<unsigned>(rows)), kThreads, smem,
        pdl, stream, params, ws);
}

template <typename InT>
cudaError_t launchSelectBound(FusedVerifyParams const& params, Ws const& ws, int rows, bool pdl, cudaStream_t stream)
{
    constexpr size_t smem = selectHeavySmemBytes();
    static cudaError_t const attr = cudaFuncSetAttribute(
        fusedVerifySelectBoundKernel<InT>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    if (attr != cudaSuccess)
    {
        return attr;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(kSelCluster), static_cast<unsigned>(rows));
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = static_cast<unsigned>(kSelCluster);
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = pdl ? 2 : 1;
    return cudaLaunchKernelEx(&cfg, fusedVerifySelectBoundKernel<InT>, params, ws);
}

template <typename InT, bool kStream>
cudaError_t launchSelectHeavy(
    FusedVerifyParams const& params, Ws const& ws, int clusters, bool pdl, cudaStream_t stream)
{
    constexpr size_t smem = selectHeavySmemBytes();
    static cudaError_t const attr = cudaFuncSetAttribute(fusedVerifySelectHeavyKernel<InT, kStream>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    if (attr != cudaSuccess)
    {
        return attr;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(kSelCluster), static_cast<unsigned>(clusters));
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = static_cast<unsigned>(kSelCluster);
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = pdl ? 2 : 1;
    return cudaLaunchKernelEx(&cfg, fusedVerifySelectHeavyKernel<InT, kStream>, params, ws);
}

template <typename InT>
cudaError_t launchAll(FusedVerifyParams const& params, Ws const& wsIn, int histCtas, int chainCtas, int lastStage,
    int histVariant, int variant2, cudaStream_t stream)
{
    int const rows = params.batch * (params.numDraft + 1);
    uint32_t const slices = fi::ceil_div(static_cast<uint32_t>(params.vocab), kSlice);
    // softmax_mc's Map slices per CTA (bitwise at every count): one up to 12 rows, two in the 64-row class (57..64
    // rows; kVariantMapK4 keeps four there), else four.
    int const mapOverride = (histVariant >> 4) & 0xf;
    bool const mapK2 = rows > 56 && rows <= 64 && (histVariant & kVariantMapK4) == 0;
    int const mapK = mapOverride == 1 || mapOverride == 2 || mapOverride == 4 || mapOverride == 8
        ? mapOverride
        : (rows <= 12 ? 1 : (mapK2 ? 2 : 4));
    bool const pdl = (histVariant & 2) == 0;
    Ws ws = wsIn;
    ws.fastScan = (histVariant & kVariantKeepSelScan) == 0;
    ws.uniq = (histVariant & kVariantKeepSelScan) == 0 && (variant2 & kVariant2NoUniq) == 0;
    ws.keySub = (histVariant & kVariantKeepSelScan) == 0 && (variant2 & kVariant2NoKeySub) == 0;
    dim3 const mapGrid(static_cast<unsigned>(rows), (slices + mapK - 1) / mapK);
    if (histVariant & 0x800)
    {
        // Variant bit 11: one block reduction per iteration for the maxima.
        switch (mapK)
        {
        case 1: fusedVerifyMapKernel<InT, 1, false><<<mapGrid, kThreads, 0, stream>>>(params, ws, slices); break;
        case 2: fusedVerifyMapKernel<InT, 2, false><<<mapGrid, kThreads, 0, stream>>>(params, ws, slices); break;
        case 8: fusedVerifyMapKernel<InT, 8, false><<<mapGrid, kThreads, 0, stream>>>(params, ws, slices); break;
        default: fusedVerifyMapKernel<InT, 4, false><<<mapGrid, kThreads, 0, stream>>>(params, ws, slices); break;
        }
    }
    else
    {
        switch (mapK)
        {
        case 1: fusedVerifyMapKernel<InT, 1, true><<<mapGrid, kThreads, 0, stream>>>(params, ws, slices); break;
        case 2: fusedVerifyMapKernel<InT, 2, true><<<mapGrid, kThreads, 0, stream>>>(params, ws, slices); break;
        case 8: fusedVerifyMapKernel<InT, 8, true><<<mapGrid, kThreads, 0, stream>>>(params, ws, slices); break;
        default: fusedVerifyMapKernel<InT, 4, true><<<mapGrid, kThreads, 0, stream>>>(params, ws, slices); break;
        }
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || lastStage < 2)
    {
        return err;
    }
    // BF16 logits: Hist bins by logit pattern and each row's last Hist CTA runs Select A (variant bit 9 keeps the
    // per-element binning and the Select A launch; bit 8 also keeps every row's Select on Select A).
    bool const keyPath = std::is_same_v<InT, __nv_bfloat16> && (histVariant & 0x301) == 0;
    // Select B streams the queued rows (starts each as its Select A publishes it) unless kVariantSelectBWait (or a
    // timing-only Hist without Select A).
    bool const streamB = (histVariant & kVariantSelectBWait) == 0 && (histVariant & (0x100 | 0x1000000)) == 0;
    // Row-bound Select B (default on the BF16 pattern path with a streamed Select B; variant2 bit 2 keeps the queue).
    bool const boundB = keyPath && streamB && (variant2 & kVariant2NoBound) == 0;
    ws.bound = boundB;
    if (keyPath)
    {
        // Variant bit 10: rows off the list path take their passes 1 and 2 in Select B (over the row); bit 24: no
        // Select A in the Hist tail (timing only); bit 25: the patterns are counted before the wait on the Map.
        int const mode = ((histVariant & 0x1000000) ? 0 : kHistTail) | ((histVariant & 0x400) ? 0 : kHistTailPasses)
            | ((histVariant & kVariantCountEarly) ? kHistCountEarly : 0) | (streamB ? kHistStream : 0)
            | (boundB ? kHistBound : 0) | ((histVariant & kVariantKeepListSmem) ? 0 : kHistListSmem)
            | ((histVariant & kVariantKeepKeyList8K) ? 0 : kHistKeyRow);
        err = launchHistKey(params, ws, histKeyCtas(histCtas, params.vocab, histVariant), rows, mode, pdl, stream);
    }
    else
    {
        err = (histVariant & 1) ? launchHist<InT, true>(params, ws, histCtas, rows, pdl, stream)
                                : launchHist<InT, false>(params, ws, histCtas, rows, pdl, stream);
    }
    if (err != cudaSuccess || lastStage < 3)
    {
        return err;
    }
    // Select: A (one CTA per row) queues the rows off the list path for B (kSelHeavyClusters clusters); variant
    // bit 8 keeps every row on A.
    int const heavyOverride = (histVariant >> 12) & 0xff;
    if (histVariant & 0x100)
    {
        err = launchSelect<InT, false, false>(params, ws, rows, pdl, stream);
    }
    else
    {
        if (!keyPath)
        {
            err = streamB ? launchSelect<InT, true, true>(params, ws, rows, pdl, stream)
                          : launchSelect<InT, true, false>(params, ws, rows, pdl, stream);
        }
        if (err == cudaSuccess && boundB)
        {
            err = launchSelectBound<InT>(params, ws, rows, pdl, stream);
        }
        else if (err == cudaSuccess)
        {
            int const clusters = heavyOverride > 0 ? heavyOverride : kSelHeavyClusters;
            err = streamB ? launchSelectHeavy<InT, true>(params, ws, clusters, pdl, stream)
                          : launchSelectHeavy<InT, false>(params, ws, clusters, pdl, stream);
        }
    }
    if (err != cudaSuccess || lastStage < 4)
    {
        return err;
    }
    if (params.debugProbs != nullptr)
    {
        err = launchEx(fusedVerifyDebugProbsKernel<InT>, dim3(4, static_cast<unsigned>(rows)), kThreads, 0, pdl, stream,
            params, ws);
        if (err != cudaSuccess)
        {
            return err;
        }
    }
    bool const chainPre = (histVariant & kVariantKeepChainPre) == 0;
    bool const chainTail = (histVariant & kVariantKeepChainTail) == 0;
    auto const chain = chainPre
        ? (chainTail ? fusedVerifyChainKernel<InT, true, true> : fusedVerifyChainKernel<InT, true, false>)
        : (chainTail ? fusedVerifyChainKernel<InT, false, true> : fusedVerifyChainKernel<InT, false, false>);
    return launchEx(chain, dim3(static_cast<unsigned>(chainCtas), static_cast<unsigned>(params.batch)), kThreads, 0,
        pdl, stream, params, ws);
}

} // namespace fusedverify

size_t fusedVerifyWorkspaceBytes(int /*rows*/, int /*vocab*/, int /*batch*/)
{
    return fusedverify::layout().total;
}

cudaError_t invokeFusedVerifyStages(FusedVerifyParams const& params, void* workspace, int histCtas, int chainCtas,
    int lastStage, int histVariant, cudaStream_t stream)
{
    return invokeFusedVerifyStages2(params, workspace, histCtas, chainCtas, lastStage, histVariant, 0, stream);
}

cudaError_t invokeFusedVerifyStages2(FusedVerifyParams const& params, void* workspace, int histCtas, int chainCtas,
    int lastStage, int histVariant, int variant2, cudaStream_t stream)
{
    int const rows = params.batch * (params.numDraft + 1);
    if (params.batch <= 0)
    {
        return cudaSuccess;
    }
    if (rows > kFusedVerifyMaxRows || params.numDraft < 0 || params.numDraft > fusedverify::kMaxDraft
        || params.vocab < 24576 || params.vocab % 4 != 0 || params.vocab > kFusedVerifyMaxVocab
        || params.ld < params.vocab || params.ld % 4 != 0 || workspace == nullptr || histCtas < 1 || histCtas > 64
        || chainCtas < 1 || chainCtas > fusedverify::kChainWarps || fusedverify::kChainWarps % chainCtas != 0
        || params.slotStride % 4 != 0 || params.posStride % 4 != 0)
    {
        return cudaErrorInvalidValue;
    }
    fusedverify::Ws const ws = fusedverify::wsOf(workspace);
    return params.logitsBf16
        ? fusedverify::launchAll<__nv_bfloat16>(
            params, ws, histCtas, chainCtas, lastStage, histVariant, variant2, stream)
        : fusedverify::launchAll<float>(params, ws, histCtas, chainCtas, lastStage, histVariant, variant2, stream);
}

cudaError_t invokeFusedVerify(
    FusedVerifyParams const& params, void* workspace, int histCtas, int chainCtas, int keep, cudaStream_t stream)
{
    int const variant = ((keep & kFusedVerifyKeepSelScan) ? fusedverify::kVariantKeepSelScan : 0)
        | ((keep & kFusedVerifyKeepSelectBWait) ? fusedverify::kVariantSelectBWait : 0)
        | ((keep & kFusedVerifyKeepMapK4) ? fusedverify::kVariantMapK4 : 0)
        | ((keep & kFusedVerifyKeepChainPre) ? fusedverify::kVariantKeepChainPre : 0)
        | ((keep & kFusedVerifyKeepChainTail) ? fusedverify::kVariantKeepChainTail : 0)
        | ((keep & kFusedVerifyKeepListSmem) ? fusedverify::kVariantKeepListSmem : 0)
        | ((keep & kFusedVerifyKeepKeyList8K) ? fusedverify::kVariantKeepKeyList8K : 0)
        | ((keep & kFusedVerifyKeepCountLate) ? 0 : fusedverify::kVariantCountEarly);
    int const variant2 = (keep & kFusedVerifyKeepSelectBQueue) ? fusedverify::kVariant2NoBound : 0;
    return invokeFusedVerifyStages2(params, workspace, histCtas, chainCtas, 4, variant, variant2, stream);
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
