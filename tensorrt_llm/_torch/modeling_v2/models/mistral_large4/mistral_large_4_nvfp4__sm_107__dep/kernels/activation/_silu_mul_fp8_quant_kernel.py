# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel for SM107 DEP fused SwiGLU and R128c4 1x128 FP8 UE8M0 quantization."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._fp8_dg_prologue_kernels import (
    quantize_k128_ue8m0_exponents,
    r128c4_scale_word_index,
    round_bf16,
)

__all__ = ["silu_mul_fp8_quant_r128c4_kernel"]


@triton.jit
def silu_mul_fp8_quant_r128c4_kernel(
    x_ptr,  # bf16 [M, 2N] contiguous
    codes_ptr,  # e4m3 [M, N] contiguous
    scale_i32_ptr,  # int32 view of uint8 R128c4 [ceil(M / 128) * 128 * (N // 128)]
    rows,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    BLOCKS: tl.constexpr = BLOCK_N // 128
    NUM_BLOCKS: tl.constexpr = N // 128
    b_base = tile * BLOCKS
    kb = b_base + tl.arange(0, BLOCKS)
    word = r128c4_scale_word_index(row, kb, NUM_BLOCKS)
    if USE_PDL:
        gdc_wait()
    if row < rows:
        c0 = tile * BLOCK_N
        cols = c0 + tl.arange(0, BLOCK_N)
        x_row = x_ptr + row_i64 * (2 * N)
        gate = tl.load(x_row + cols, eviction_policy="evict_first").to(tl.float32)
        up = tl.load(x_row + N + cols, eviction_policy="evict_first").to(tl.float32)
        act = round_bf16((gate * tl.sigmoid(gate)) * up)
        y = tl.reshape(act, [BLOCKS, 128])
        codes, exponent = quantize_k128_ue8m0_exponents(y, BLOCKS)
        cols2 = tl.reshape(cols, [BLOCKS, 128])
        tl.store(codes_ptr + row_i64 * N + cols2, codes)
        tl.store(scale_i32_ptr + word, exponent * 0x01010101)
    else:
        tl.store(scale_i32_ptr + word, tl.zeros([BLOCKS], dtype=tl.int32))
