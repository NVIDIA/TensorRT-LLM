// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Post-AllGather layout only. No collective, model registration or approximate vocabulary filtering.
#include <cstdint>
#include <cuda_runtime.h>

namespace
{
constexpr int Rows = 4, Ranks = 4, LocalVocab = 62080, Words = Rows * Ranks * LocalVocab;

__global__ void reorder_widen(uint16_t const* gathered, float* logits)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Words)
        return;
    int r = i / LocalVocab % Ranks, m = i / (Ranks * LocalVocab), c = i % LocalVocab;
    // Bit widening preserves the sign of zero and the BF16 NaN payload; this is not arithmetic conversion.
    logits[i] = __uint_as_float(uint32_t(gathered[(r * Rows + m) * LocalVocab + c]) << 16);
}
} // namespace

// Inputs: contiguous [rank,row,column] BF16; separate [row,rank,column] FP32 result on the same device.
extern "C" cudaError_t widen_four_gathered_shards(uint16_t const* gathered, float* logits, cudaStream_t stream)
{
    if (!gathered || !logits)
        return cudaErrorInvalidValue;
    reorder_widen<<<(Words + 255) / 256, 256, 0, stream>>>(gathered, logits);
    return cudaGetLastError();
}
