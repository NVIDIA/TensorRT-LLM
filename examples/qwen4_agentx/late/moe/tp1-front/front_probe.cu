// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Standalone adapter for tiny_front.cuh. This is not the runner used for the historical timings.
#include <cooperative_groups.h>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace front_probe
{
namespace cg = cooperative_groups;

struct Buffer
{
    void* data;
    size_t bytes;
};

struct Args
{
    int rows, tile;
    Buffer scores, x, fc1, top_weights, expanded, inverse, extent, expert, limit, tiles, codes, scales;
};

namespace
{
struct Data
{
    void const *ptrScores, *ptrHiddenBf16, *ptrTinyFc1;
    void *ptrTopKWeights, *ptrHiddenFp8;
    float* ptrHiddenScale;
    int *ptrExpandedIdxToPermutedIdx, *ptrPermutedIdxToTokenIdx, *ptrPermutedIdxSize;
    int *ptrCtaIdxXyToBatchIdx, *ptrCtaIdxXyToMnLimit, *ptrNumNonExitingCtas;
    int tileTokensDim;
    bool usePdl;
};

// Independent reference adapter: ignore all lanes beyond top-k, including their placeholder scores.
namespace routing
{
__device__ __forceinline__ __nv_bfloat16 calcSoftmax(cg::thread_block_tile<32>, __nv_bfloat16 score, int lane, int k)
{
    float const v = lane < k ? __bfloat162float(score) : -CUDART_INF_F;
    float hi = v;
    for (int bit = 16; bit; bit >>= 1)
        hi = fmaxf(hi, __shfl_xor_sync(~0u, hi, bit));
    float const z = expf(v - hi);
    float sum = z;
    for (int bit = 16; bit; bit >>= 1)
        sum += __shfl_xor_sync(~0u, sum, bit);
    return __float2bfloat16_rn(z / sum);
}
} // namespace routing

__device__ __forceinline__ void quantizeGroup(uint4 input, __nv_fp8_e4m3* codes, float* scale, int lane)
{
    unsigned words[] = {input.x, input.y, input.z, input.w};
    float x[8], peak = 0.0f;
    for (int i = 0; i < 8; ++i)
    {
        unsigned bits = (words[i / 2] >> ((i % 2) * 16)) & 65535u;
        x[i] = __uint_as_float(bits << 16);
        peak = fmaxf(peak, fabsf(x[i]));
    }
    for (int bit = 8; bit; bit >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, bit, 16));
    float const gain = 448.0f / fmaxf(peak, __bfloat162float(__float2bfloat16_rn(1e-10f)));
    if (!lane)
        *scale = 1.0f / gain;
    for (int i = 0; i < 8; ++i)
        codes[i] = __nv_fp8_e4m3(x[i] * gain);
}

#include "tiny_front.cuh"

bool fits(Buffer b, size_t bytes, size_t alignment)
{
    return b.data && b.bytes >= bytes && reinterpret_cast<uintptr_t>(b.data) % alignment == 0;
}

int* integers(Buffer b)
{
    return static_cast<int*>(b.data);
}
} // namespace

// Caller owns non-overlapping contiguous device buffers on the current SM103 device; inputs must be finite.
// Only active tiles and entries below the corresponding limit are defined. No allocation or model registration.
extern "C" cudaError_t launch_tiny_front(Args const* a, cudaStream_t stream)
{
    if (!a || (a->rows != 1 && a->rows != 4)
        || (a->tile != 8 && a->tile != 16 && a->tile != 32 && a->tile != 64 && a->tile != 128))
        return cudaErrorInvalidValue;
    const size_t m = a->rows, slots = m * 8;
    if (!fits(a->scores, m * 256 * 2, 2) || !fits(a->x, m * 2048 * 2, 16)
        || !fits(a->fc1, size_t(256) * 1024 * 2048, 16) || !fits(a->top_weights, slots * 2, 2)
        || !fits(a->codes, m * 2048, 8) || !fits(a->scales, m * 16 * 4, 4) || !fits(a->expanded, slots * 4, 4)
        || !fits(a->inverse, slots * a->tile * 4, 4) || !fits(a->extent, 4, 4) || !fits(a->expert, slots * 4, 4)
        || !fits(a->limit, slots * 4, 4) || !fits(a->tiles, 4, 4))
        return cudaErrorInvalidValue;
    int dev;
    cudaDeviceProp prop{};
    auto err = cudaGetDevice(&dev);
    if (err != cudaSuccess)
        return err;
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess)
        return err;
    if (prop.major != 10 || prop.minor != 3)
        return cudaErrorNotSupported;
    Data p{a->scores.data, a->x.data, a->fc1.data, a->top_weights.data, a->codes.data,
        static_cast<float*>(a->scales.data), integers(a->expanded), integers(a->inverse), integers(a->extent),
        integers(a->expert), integers(a->limit), integers(a->tiles), a->tile, true};
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.stream = stream;
    cfg.gridDim = dim3(1 + a->rows);
    cfg.blockDim = dim3(256);
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    if (m == 1)
        return cudaLaunchKernelEx(&cfg, tiny_tp1::tp1ExpertFront<1>, p);
    return cudaLaunchKernelEx(&cfg, tiny_tp1::tp1ExpertFront<4>, p);
}
} // namespace front_probe
