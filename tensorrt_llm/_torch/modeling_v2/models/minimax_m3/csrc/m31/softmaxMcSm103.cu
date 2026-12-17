/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2023-2024 by FlashInfer team.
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

// FlashInfer softmax(logits, temperature) Path A with the Reduce kernel's
// write pass spread over many CTAs per row. See softmaxMcSm103.h for the contract. Compiled with --use_fast_math (set
// on this source in kernels/CMakeLists.txt), as FlashInfer's JIT compiles it.

#include "minimax_m3/csrc/m31/softmaxMcSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cuda/std/limits>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <cub/cub.cuh>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

namespace
{

// ---------------------------------------------------------------------------------------------------------------------
// Vendored from FlashInfer: include/flashinfer/utils.cuh (ceil_div, round_up),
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
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, __nv_bfloat16>,
                  "only the same-type branch and the BF16 widening of cast_load_impl are vendored");
    if constexpr (std::is_same_v<T, float>) {
      load(ptr);
    } else {
      // BF16 logits, widened exactly (as FlashInfer's vec_cast<float, nv_bfloat16>): one 8-byte load per 4 values.
#pragma unroll
      for (size_t i = 0; i < vec_size / 4; ++i) {
        const uint2 raw = ((const uint2*)ptr)[i];
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        data[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
      }
    }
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

// FlashInfer's OnlineSoftmax on sm_80+ (DISPATCH_COMPUTE_CAP_NUM_THREADS) and vec_size = gcd(16 / sizeof(float), d)
// = 4 for d % 4 == 0.
constexpr uint32_t kThreads = 1024;
constexpr uint32_t kVec = 4;

// FlashInfer OnlineSoftmaxMapKernel<1024, 4, float>: the same body (the shared temp storage is static instead of
// FlashInfer's dynamic OnlineSoftmaxTempStorage union; no PDL griddepcontrol, as the launches here are plain).
// InT: float (FlashInfer's) or __nv_bfloat16 (each value widened exactly on load, then the same arithmetic); ld: the
// logits' row stride in elements (d for a contiguous matrix).
template <typename InT>
__global__ void __launch_bounds__(kThreads) softmaxMcMapKernel(InT const* logits, fi::PartialSoftmaxResult* partials,
    float const* temperature_arr, float temperature_val, uint32_t d, uint32_t num_slices, size_t ld)
{
    // clang-format off
  const uint32_t bx = blockIdx.x;
  const uint32_t by = blockIdx.y;  // slice index
  const uint32_t tx = threadIdx.x;
  float temperature = temperature_arr == nullptr ? temperature_val : temperature_arr[bx];
  const float inv_temp = (temperature == 0.f) ? 0.f : 1.f / temperature;
  const uint32_t vec_alignment_elems = alignof(fi::vec_t<float, kVec>) / sizeof(float);
  const uint32_t slice_stride = fi::round_up(fi::ceil_div(d, num_slices), vec_alignment_elems);
  const uint32_t slice_start = by * slice_stride;
  const uint32_t slice_size = min((by + 1) * slice_stride, d) - slice_start;
  if (slice_start >= d) return;
  __shared__ typename cub::BlockReduce<float, kThreads>::TempStorage reduce;
  __shared__ float s_max, s_den;
  fi::vec_t<float, kVec> logits_vec;
  float running_max = -cuda::std::numeric_limits<float>::infinity();
  float running_denominator = 0.0f;
  float threadlocal_running_denominator = 0.0f;
#pragma unroll 2
  for (uint32_t i = 0; i < fi::ceil_div(slice_size, kThreads * kVec); ++i) {
    logits_vec.fill(-cuda::std::numeric_limits<float>::infinity());
    if ((i * kThreads + tx) * kVec < slice_size) {
      logits_vec.cast_load(logits + bx * ld + slice_start + (i * kThreads + tx) * kVec);
    }
    float thread_max = -cuda::std::numeric_limits<float>::infinity();
#pragma unroll
    for (uint32_t j = 0; j < kVec; ++j) {
      // __fmul_rn, not *: it must not be contracted into an FMA (FlashInfer's OnlineSoftmax arithmetic).
      logits_vec[j] = __fmul_rn(static_cast<float>(logits_vec[j]), inv_temp);
      thread_max = max(thread_max, logits_vec[j]);
    }
    float block_max = cub::BlockReduce<float, kThreads>(reduce).Reduce(thread_max, fi::MaxReduceOp{});
    if (tx == 0) s_max = block_max;
    __syncthreads();
    block_max = s_max;
    // if block_max is -inf, then this block contains all -inf values, so we can skip updating
    if (!isinf(block_max)) {
      float threadlocal_sum = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < kVec; ++j) {
        threadlocal_sum += __expf(logits_vec[j] - block_max);
      }
      float new_max = max(running_max, block_max);
      threadlocal_running_denominator = threadlocal_running_denominator * __expf(running_max - new_max) +
                                        threadlocal_sum * __expf(block_max - new_max);
      running_max = new_max;
    }
  }
  running_denominator = cub::BlockReduce<float, kThreads>(reduce).Sum(threadlocal_running_denominator);
  if (tx == 0) s_den = running_denominator;
  __syncthreads();
  running_denominator = s_den;
  if (tx == 0) {
    partials[bx * num_slices + by] = {running_max, running_denominator};
  }
    // clang-format on
}

// SOFTMAX_MAPK: K slices of one row per CTA (grid rows x ceil(slices / K)), each slice's partial bitwise the one
// softmaxMcMapKernel writes. Every thread holds, for each of the K slices, exactly the values and per-thread running
// state it holds for that slice in softmaxMcMapKernel; the K block reductions of an iteration run as ONE cub
// BlockReduce of a K-vector with the component-wise operator, the same algorithm (warp shuffle-down tree, then the
// warp aggregates folded in warp order) on every component, so each component is the scalar reduction's value (fp32
// add and max are commutative, so the shuffle's operand order does not matter). An iteration past a slice's end
// loads -inf for that slice, its block max is -inf and the slice skips the update, as the scalar kernel, which runs
// no such iteration. K loads in flight per thread instead of one.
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

template <typename InT, int K>
__global__ void __launch_bounds__(kThreads) softmaxMcMapKernelK(InT const* logits, fi::PartialSoftmaxResult* partials,
    float const* temperature_arr, float temperature_val, uint32_t d, uint32_t num_slices, size_t ld)
{
    uint32_t const bx = blockIdx.x;
    uint32_t const by0 = blockIdx.y * K; // first slice of this CTA
    uint32_t const tx = threadIdx.x;
    float temperature = temperature_arr == nullptr ? temperature_val : temperature_arr[bx];
    float const inv_temp = (temperature == 0.f) ? 0.f : 1.f / temperature;
    uint32_t const vec_alignment_elems = alignof(fi::vec_t<float, kVec>) / sizeof(float);
    uint32_t const slice_stride = fi::round_up(fi::ceil_div(d, num_slices), vec_alignment_elems);
    uint32_t slice_start[K];
    uint32_t slice_size[K];
    uint32_t iters = 0;
#pragma unroll
    for (int k = 0; k < K; ++k)
    {
        uint32_t const by = by0 + k;
        slice_start[k] = by * slice_stride;
        // A slice past the row's end (or past num_slices) is empty: no elements, no partial.
        slice_size[k] = (by < num_slices && slice_start[k] < d) ? min((by + 1) * slice_stride, d) - slice_start[k] : 0;
        iters = max(iters, fi::ceil_div(slice_size[k], kThreads * kVec));
    }
    __shared__ typename cub::BlockReduce<VecK<K>, kThreads>::TempStorage reduce;
    __shared__ VecK<K> s_red;
    float running_max[K];
    float threadlocal_running_denominator[K];
#pragma unroll
    for (int k = 0; k < K; ++k)
    {
        running_max[k] = -cuda::std::numeric_limits<float>::infinity();
        threadlocal_running_denominator[k] = 0.0f;
    }
    for (uint32_t i = 0; i < iters; ++i)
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
                // __fmul_rn, not *: as the single-slice Map (FlashInfer's OnlineSoftmax arithmetic).
                logits_vec[k][j] = __fmul_rn(static_cast<float>(logits_vec[k][j]), inv_temp);
                thread_max.v[k] = max(thread_max.v[k], logits_vec[k][j]);
            }
        }
        VecK<K> block_max = cub::BlockReduce<VecK<K>, kThreads>(reduce).Reduce(thread_max, VecKMax<K>{});
        if (tx == 0)
        {
            s_red = block_max;
        }
        __syncthreads();
        block_max = s_red;
#pragma unroll
        for (int k = 0; k < K; ++k)
        {
            // An all -inf slice tile (also every tile past the slice's end) skips the update.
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
        // s_red is read by every thread above before the next iteration's tx == 0 store: the next Reduce's internal
        // barrier orders them.
    }
    VecK<K> den;
#pragma unroll
    for (int k = 0; k < K; ++k)
    {
        den.v[k] = threadlocal_running_denominator[k];
    }
    __syncthreads(); // the shared temp storage is reused
    den = cub::BlockReduce<VecK<K>, kThreads>(reduce).Reduce(den, VecKSum<K>{});
    if (tx == 0)
    {
#pragma unroll
        for (int k = 0; k < K; ++k)
        {
            if (slice_size[k] > 0)
            {
                partials[bx * num_slices + by0 + k] = {running_max[k], den.v[k]};
            }
        }
    }
}

// FlashInfer OnlineSoftmaxReduceKernel<1024, 4, float> with its write loop split over gridDim.y CTAs per row: the
// prologue (the partials' reduction) is FlashInfer's, unchanged, in every CTA of the row.
template <typename InT>
__global__ void __launch_bounds__(kThreads)
    softmaxMcReduceWriteKernel(InT const* logits, float* output, fi::PartialSoftmaxResult const* partials,
        float const* temperature_arr, float temperature_val, uint32_t d, uint32_t num_slices, size_t ld)
{
    // clang-format off
  const uint32_t bx = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  float temperature = temperature_arr == nullptr ? temperature_val : temperature_arr[bx];
  const float inv_temp = (temperature == 0.f) ? 0.f : 1.f / temperature;
  __shared__ typename cub::BlockReduce<float2, kThreads>::TempStorage reduce_pair;
  __shared__ float s_max, s_den;
  const fi::Float2SoftmaxReduceOp reduce_op;
  float2 thread_aggregate = make_float2(-cuda::std::numeric_limits<float>::infinity(), 0.0f);
  for (uint32_t i = tx; i < num_slices; i += kThreads) {
    fi::PartialSoftmaxResult partial = partials[bx * num_slices + i];
    float2 partial_pair = make_float2(partial.max_val, partial.denominator);
    thread_aggregate = reduce_op(thread_aggregate, partial_pair);
  }
  float2 block_result = cub::BlockReduce<float2, kThreads>(reduce_pair).Reduce(thread_aggregate, reduce_op);
  if (tx == 0) {
    s_max = block_result.x;
    s_den = block_result.y;
  }
  __syncthreads();
  const float final_max = s_max;
  const float inv_denominator = 1.0f / s_den;
  // FlashInfer's write loop iterates i over ceil_div(d, 1024 * 4) tiles of 4096 elements; this CTA takes tiles
  // i = blockIdx.y, blockIdx.y + gridDim.y, ... (elementwise, so the split does not change any value).
  fi::vec_t<float, kVec> logits_vec;
  fi::vec_t<float, kVec> prob_vec;
  for (uint32_t i = blockIdx.y; i < fi::ceil_div(d, kThreads * kVec); i += gridDim.y) {
    logits_vec.fill(-cuda::std::numeric_limits<float>::infinity());
    if ((i * kThreads + tx) * kVec < d) {
      logits_vec.cast_load(logits + bx * ld + (i * kThreads + tx) * kVec);
    }
#pragma unroll
    for (uint32_t j = 0; j < kVec; ++j) {
      // __fmul_rn, not *: it must not be contracted into an FMA (FlashInfer's OnlineSoftmax arithmetic).
      logits_vec[j] = __fmul_rn(static_cast<float>(logits_vec[j]), inv_temp);
      float p = __expf(static_cast<float>(logits_vec[j]) - final_max) * inv_denominator;
      prob_vec[j] = static_cast<float>(p);
    }
    if ((i * kThreads + tx) * kVec < d) {
      prob_vec.cast_store(output + bx * d + (i * kThreads + tx) * kVec);
    }
  }
    // clang-format on
}

uint32_t numSlices(int d)
{
    return fi::ceil_div(static_cast<uint32_t>(d), static_cast<uint32_t>(kSoftmaxMcSliceSize));
}

} // namespace

namespace
{

template <typename InT>
cudaError_t launchMap(cudaLaunchConfig_t& cfg, int mapK, InT const* logits, fi::PartialSoftmaxResult* part,
    float const* temperatureArr, float temperatureVal, uint32_t d, uint32_t slices, size_t ld)
{
    if (mapK <= 1)
    {
        return cudaLaunchKernelEx(
            &cfg, softmaxMcMapKernel<InT>, logits, part, temperatureArr, temperatureVal, d, slices, ld);
    }
    cfg.gridDim.y = (slices + mapK - 1) / mapK;
    switch (mapK)
    {
    case 2:
        return cudaLaunchKernelEx(
            &cfg, softmaxMcMapKernelK<InT, 2>, logits, part, temperatureArr, temperatureVal, d, slices, ld);
    case 4:
        return cudaLaunchKernelEx(
            &cfg, softmaxMcMapKernelK<InT, 4>, logits, part, temperatureArr, temperatureVal, d, slices, ld);
    case 8:
        return cudaLaunchKernelEx(
            &cfg, softmaxMcMapKernelK<InT, 8>, logits, part, temperatureArr, temperatureVal, d, slices, ld);
    default: return cudaErrorInvalidValue;
    }
}

template <typename InT>
cudaError_t launchSoftmaxMc(InT const* logits, size_t ld, float* out, float const* temperatureArr, float temperatureVal,
    int rows, int d, int writeCtas, void* partials, cudaStream_t stream, int mapK = 1)
{
    if (rows <= 0 || d <= 0)
    {
        return cudaSuccess;
    }
    if (d % static_cast<int>(kVec) != 0 || ld < static_cast<size_t>(d) || ld % kVec != 0 || writeCtas < 1
        || writeCtas > 65535 || rows > 65535)
    {
        return cudaErrorInvalidValue;
    }
    uint32_t const slices = numSlices(d);
    auto* part = static_cast<fi::PartialSoftmaxResult*>(partials);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(rows), slices);
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaError_t const err
        = launchMap(cfg, mapK, logits, part, temperatureArr, temperatureVal, static_cast<uint32_t>(d), slices, ld);
    if (err != cudaSuccess)
    {
        return err;
    }
    cfg.gridDim = dim3(static_cast<unsigned>(rows), static_cast<unsigned>(writeCtas));
    return cudaLaunchKernelEx(&cfg, softmaxMcReduceWriteKernel<InT>, logits, out,
        static_cast<fi::PartialSoftmaxResult const*>(part), temperatureArr, temperatureVal, static_cast<uint32_t>(d),
        slices, ld);
}

} // namespace

cudaError_t invokeSoftmaxMc(float const* logits, float* out, float const* temperatureArr, float temperatureVal,
    int rows, int d, int writeCtas, void* partials, cudaStream_t stream)
{
    return launchSoftmaxMc(
        logits, static_cast<size_t>(d), out, temperatureArr, temperatureVal, rows, d, writeCtas, partials, stream);
}

cudaError_t invokeSoftmaxMcBf16(__nv_bfloat16 const* logits, size_t ld, float* out, float const* temperatureArr,
    float temperatureVal, int rows, int d, int writeCtas, void* partials, cudaStream_t stream)
{
    return launchSoftmaxMc(logits, ld, out, temperatureArr, temperatureVal, rows, d, writeCtas, partials, stream);
}

cudaError_t invokeSoftmaxMcK(float const* logits, float* out, float const* temperatureArr, float temperatureVal,
    int rows, int d, int writeCtas, int mapSlicesPerCta, void* partials, cudaStream_t stream)
{
    return launchSoftmaxMc(logits, static_cast<size_t>(d), out, temperatureArr, temperatureVal, rows, d, writeCtas,
        partials, stream, mapSlicesPerCta);
}

cudaError_t invokeSoftmaxMcBf16K(__nv_bfloat16 const* logits, size_t ld, float* out, float const* temperatureArr,
    float temperatureVal, int rows, int d, int writeCtas, int mapSlicesPerCta, void* partials, cudaStream_t stream)
{
    return launchSoftmaxMc(
        logits, ld, out, temperatureArr, temperatureVal, rows, d, writeCtas, partials, stream, mapSlicesPerCta);
}

size_t softmaxMcPartialsBytes(int rows, int d)
{
    if (rows <= 0 || d <= 0)
    {
        return 0;
    }
    return static_cast<size_t>(rows) * numSlices(d) * sizeof(fi::PartialSoftmaxResult);
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
