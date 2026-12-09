// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Independent indexing/control kernel, not the split-K MMA implementation that was timed.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace
{
constexpr int M = 4, N = 3088, K = 2048;

// x[M,K], weight[N,K] contiguous (the transpose-view of logical [K,N]), y[M,N].
// Lanes in the last, inactive half read a valid weight row but never publish a column.
template <int Tile>
__global__ void projection(__nv_bfloat16 const* x, __nv_bfloat16 const* weight, __nv_bfloat16* y)
{
    int const start = blockIdx.x * Tile;
    int const live = min(Tile, N - start);
    int const lane = threadIdx.x, row = threadIdx.y;
    int const source = start + lane % live;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k)
        acc = __fmaf_rn(__bfloat162float(x[row * K + k]), __bfloat162float(weight[source * K + k]), acc);
    if (lane < live)
        y[row * N + start + lane] = __float2bfloat16_rn(acc);
}
} // namespace

// Raw-buffer ABI: caller supplies separate allocations of the stated sizes, one device, one stream.
// No PDL, ABI descriptor, bias, hidden padding, model hook, or performance equivalence is implied.
extern "C" cudaError_t compare_projection_tile(
    int tile, __nv_bfloat16 const* x, __nv_bfloat16 const* w, __nv_bfloat16* y, cudaStream_t stream)
{
    if (!x || !w || !y || (tile != 16 && tile != 32))
        return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(y)) & 31u)
        return cudaErrorInvalidValue;
    if (tile == 16)
        projection<16><<<N / 16, dim3(16, M), 0, stream>>>(x, w, y);
    else
        projection<32><<<(N + 31) / 32, dim3(32, M), 0, stream>>>(x, w, y);
    return cudaGetLastError();
}
