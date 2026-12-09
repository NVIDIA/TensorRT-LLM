// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Standalone experimental BF16 head, not integrated into TRT-LLM. No unpacked weight workspace.
#include "tile_words.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace packed_vocab
{
constexpr unsigned H = 2048, V = 248320, Warps = 8, Block = 32 * Warps;
static_assert(V % Warps == 0 && H == 8 * tile_words);

template <int M, bool Encoded>
__global__ void __launch_bounds__(Block) head(uint8_t const* __restrict__ matrix, uint32_t const* __restrict__ index,
    uint16_t const* __restrict__ x, uint16_t* __restrict__ logits, bool pdl)
{
    static_assert(M == 1 || M == 4);
    __shared__ __align__(16) uint16_t hidden[M * H];
    unsigned const lane = threadIdx.x % 32, row = blockIdx.x * Warps + threadIdx.x / 32;
    // Static weights are independent of the previous token; the activation is not.
    if (pdl)
        asm volatile("griddepcontrol.wait;" ::: "memory");
    for (unsigned j = threadIdx.x; j < M * H / 8; j += Block)
    {
        reinterpret_cast<uint4*>(hidden)[j] = reinterpret_cast<uint4 const*>(x)[j];
    }
    __syncthreads();
    float acc[M]{};
#pragma unroll
    for (unsigned tile = 0; tile < H / tile_words; tile++)
    {
        const uint32_t idx = row * (H / tile_words) + tile;
        uint8_t const* src;
        unsigned b = 0;
        if constexpr (Encoded)
        {
            uint32_t entry = lane == 0 ? index[idx] : 0;
            entry = __shfl_sync(0xffffffffu, entry, 0);
            b = entry >> 25;
            src = matrix + (static_cast<size_t>(entry & offset_mask) << 5);
        }
        else
        {
            src = matrix + size_t(idx) * 2 * tile_words;
        }
        uint32_t raw[4]{};
        uint32_t low = 0, high = 0, codes = 0;
        if (b)
        {
            const uint2 v = reinterpret_cast<uint2 const*>(src)[lane];
            low = v.x;
            high = v.y;
            codes = reinterpret_cast<uint32_t const*>(src + tile_words)[lane];
        }
        else
        {
            const uint4 v = reinterpret_cast<uint4 const*>(src)[lane];
            raw[0] = v.x;
            raw[1] = v.y;
            raw[2] = v.z;
            raw[3] = v.w;
        }
#pragma unroll
        for (unsigned k = 0; k < group_words; k++)
        {
            float const w = __uint_as_float(unsigned(b ? packed_lane(b, low, high, codes, k) : raw_lane(raw, k)) << 16);
#pragma unroll
            for (unsigned m = 0; m < M; m++)
            {
                float const xv
                    = __uint_as_float(unsigned(hidden[m * H + tile * tile_words + lane * group_words + k]) << 16);
                acc[m] = __fmaf_rn(w, xv, acc[m]);
            }
        }
    }
#pragma unroll
    for (unsigned m = 0; m < M; m++)
    {
#pragma unroll
        for (unsigned delta = 16; delta; delta >>= 1)
        {
            float const other = __shfl_down_sync(0xffffffffu, acc[m], delta);
            if (lane < delta)
                acc[m] = __fadd_rn(acc[m], other);
        }
        if (lane == 0)
            logits[m * V + row] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[m]));
    }
    __syncthreads();
    if (pdl)
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <int M, bool Compressed>
cudaError_t launch(
    uint8_t const* matrix, uint32_t const* index, uint16_t const* x, uint16_t* logits, cudaStream_t stream, bool pdl)
{
    if (!matrix || !x || !logits || (Compressed && !index))
        return cudaErrorInvalidValue;
    cudaLaunchConfig_t c{};
    c.gridDim = dim3(V / Warps);
    c.blockDim = dim3(Block);
    c.stream = stream;
    cudaLaunchAttribute a{};
    a.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a.val.programmaticStreamSerializationAllowed = 1;
    if (pdl)
    {
        c.attrs = &a;
        c.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&c, head<M, Compressed>, matrix, index, x, logits, pdl);
}
} // namespace packed_vocab

// A caller must separately validate SM103, [V,H]/[M,H]/[M,V], alignment, type, identity and the packed buffer sizes.
extern "C" cudaError_t packed_vocab_probe(int m, bool compressed, uint8_t const* w, uint32_t const* h,
    uint16_t const* x, uint16_t* y, cudaStream_t stream, bool pdl)
{
    if (m == 1)
        return compressed ? packed_vocab::launch<1, true>(w, h, x, y, stream, pdl)
                          : packed_vocab::launch<1, false>(w, h, x, y, stream, pdl);
    if (m == 4)
        return compressed ? packed_vocab::launch<4, true>(w, h, x, y, stream, pdl)
                          : packed_vocab::launch<4, false>(w, h, x, y, stream, pdl);
    return cudaErrorInvalidValue;
}
