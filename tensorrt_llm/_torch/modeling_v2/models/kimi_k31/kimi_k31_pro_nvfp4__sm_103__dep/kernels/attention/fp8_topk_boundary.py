# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA classifier for the Kimi FP8 prefill indexer, compiled and cached by TVM FFI."""

CUDA_SOURCE = r"""
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <cmath>
#include <cstdint>

namespace
{
constexpr int kBanks = 8;
constexpr int kThreads = kBanks * 32;
constexpr int kBins = 1024;
constexpr int kTopK = 2048;
constexpr int kBoundaryCapacity = 256;

__device__ int reserve(unsigned int mask, int* count, int lane)
{
    int first = 0;
    if (lane == 0)
    {
        first = atomicAdd(count, __popc(mask));
    }
    return __shfl_sync(0xffffffffU, first, 0) + __popc(mask & ((1U << lane) - 1U));
}

// Each of the eight warps reads one bank of (column, FP32 score) pairs from the filter.
__global__ void classifyBoundary(uint64_t const* entries, int stride, int const* totals, float const* thresholds,
    float const* sampleBounds, float const* errors, int* indices, int* boundary, int* sizes, int prefix)
{
    __shared__ int histogram[kBins];
    __shared__ int count[kBanks];
    __shared__ int crossing;
    __shared__ int above;
    __shared__ int near;
    __shared__ int invalid;

    int const row = blockIdx.x;
    int const tid = threadIdx.x;
    int const lane = tid % 32;
    int const bank = tid / 32;
    int const length = prefix + row + 1;
    if (length <= kTopK)
    {
        for (int i = tid; i < kTopK; i += kThreads)
        {
            indices[row * kTopK + i] = i < length ? i : -1;
        }
        if (tid == 0)
        {
            sizes[2 * row + 1] = 0;
        }
        return;
    }
    auto const* header = entries + static_cast<int64_t>(row) * stride;
    int const capacity = (stride - kBanks) / kBanks;
    if (tid < kBanks)
    {
        count[tid] = static_cast<int>(header[tid]);
    }
    if (tid == 0)
    {
        above = 0;
        near = 0;
        invalid = 0;
    }
    for (int i = tid; i < kBins; i += kThreads)
    {
        histogram[i] = 0;
    }
    __syncthreads();

    if (tid == 0)
    {
        int sum = 0;
        for (int i = 0; i < kBanks; ++i)
        {
            sum += count[i];
        }
        if (sum < kTopK || sum != totals[row])
        {
            atomicExch(&invalid, 1);
        }
    }
    float const floor = thresholds[row];
    float const upper = sampleBounds[row];
    float const step = (upper - floor) / kBins;
    float const inv = 1.0F / step;
    float const error = errors[row];
    int const n = count[bank];
    if (n < 0 || n > capacity || totals[row] < kTopK || !isfinite(floor) || !(step > 0.0F) || !isfinite(inv)
        || !isfinite(upper) || !isfinite(error))
    {
        if (lane == 0)
        {
            atomicExch(&invalid, 1);
        }
    }
    __syncthreads();
    if (invalid)
    {
        if (tid == 0)
        {
            sizes[2 * row + 1] = -1;
        }
        return;
    }

    auto const* data = header + kBanks + bank * capacity;
    for (int j = lane; j < n; j += 32)
    {
        uint64_t const entry = data[j];
        float const score = __uint_as_float(static_cast<unsigned int>(entry >> 32));
        if (!isfinite(score))
        {
            atomicExch(&invalid, 1);
        }
        int const bin = min(kBins - 1, max(0, __float2int_rd((score - floor) * inv)));
        atomicAdd(&histogram[bin], 1);
    }
    __syncthreads();
    if (bank == 0)
    {
        int higher = 0;
        for (int end = kBins; end > 0; end -= 32)
        {
            int const bin = end - 1 - lane;
            int const size = histogram[bin];
            int sum = size;
            for (int delta = 1; delta < 32; delta *= 2)
            {
                int const previous = __shfl_up_sync(0xffffffffU, sum, delta);
                if (lane >= delta)
                {
                    sum += previous;
                }
            }
            if (higher + sum >= kTopK && higher + sum - size < kTopK)
            {
                crossing = bin;
            }
            higher += __shfl_sync(0xffffffffU, sum, 31);
            if (higher >= kTopK)
            {
                break;
            }
        }
    }
    __syncthreads();
    float const lo = fmaf(static_cast<float>(crossing), step, floor);
    float const hi = fmaf(static_cast<float>(crossing + 1), step, floor);
    // The exact cutoff is within one error bound of the crossing bin. A second bound covers each candidate.
    // Extend by a bin and by the rounding error of the two FP32 bin endpoints.
    float const guard = 2.0F * error + step + 0x1p-20F * fmaxf(fabsf(floor), fabsf(upper));
    bool const unsafe = invalid || crossing == kBins - 1 || !(lo > floor + guard);
    if (!unsafe)
    {
        for (int offset = 0; offset < n; offset += 32)
        {
            int const j = offset + lane;
            uint64_t entry = 0;
            if (j < n)
            {
                entry = data[j];
            }
            float const score = __uint_as_float(static_cast<unsigned int>(entry >> 32));
            bool const keep = j < n && score > hi + guard;
            bool const refine = j < n && !keep && score >= lo - guard;
            unsigned int mask = __ballot_sync(0xffffffffU, keep);
            if (mask)
            {
                int const pos = reserve(mask, &above, lane);
                if (keep && pos < kTopK)
                {
                    indices[row * kTopK + pos] = static_cast<int>(entry);
                }
            }
            mask = __ballot_sync(0xffffffffU, refine);
            if (mask)
            {
                int const pos = reserve(mask, &near, lane);
                if (refine && pos < kBoundaryCapacity)
                {
                    boundary[row * kBoundaryCapacity + pos] = static_cast<int>(entry);
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0)
    {
        sizes[2 * row] = above;
        sizes[2 * row + 1] = unsafe || above > kTopK || above + near < kTopK || near > kBoundaryCapacity ? -1 : near;
    }
}

using tvm::ffi::TensorView;

void classify(TensorView entries, TensorView totals, TensorView thresholds, TensorView samples, TensorView errors,
    TensorView indices, TensorView boundary, TensorView sizes, int prefix)
{
    auto const device = indices.device();
    auto const stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(device.device_type, device.device_id));
    classifyBoundary<<<indices.size(0), kThreads, 0, stream>>>(static_cast<uint64_t const*>(entries.data_ptr()),
        static_cast<int>(entries.size(1)), static_cast<int const*>(totals.data_ptr()),
        static_cast<float const*>(thresholds.data_ptr()), static_cast<float const*>(samples.data_ptr()),
        static_cast<float const*>(errors.data_ptr()), static_cast<int*>(indices.data_ptr()),
        static_cast<int*>(boundary.data_ptr()), static_cast<int*>(sizes.data_ptr()), prefix);
    auto const error = cudaGetLastError();
    TVM_FFI_ICHECK(error == cudaSuccess) << cudaGetErrorString(error);
}
} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(classify, classify);
"""
