# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel for fused LayerNorm + K128 UE8M0 R128c4 FP8 activation quantization (SM107 DEP)."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait

from ._mxfp8_quant_triton import quantize_k128_ue8m0, r128c4_scale_word_index, round_bf16


@triton.jit
def layer_norm_fp8_quantize_kernel(
    x_ptr,  # bf16 [rows, N], unit stride over N
    x_st,
    w_ptr,  # [N]
    b_ptr,  # [N]
    codes_ptr,  # e4m3 [rows, N], contiguous
    scale_ptr,  # int32 words of the uint8 R128c4 scale, [ceil(rows / 128) * 128 * N / 128]
    rows,
    N,
    eps,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    BLOCKS: tl.constexpr = BLOCK_N // 128
    kb = tl.arange(0, BLOCKS)
    word = r128c4_scale_word_index(row, kb, N // 128)
    if USE_PDL:
        gdc_wait()
    if row < rows:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_ptr + row * x_st + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xbar = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
        rstd = 1 / tl.sqrt(var + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = (x - mean) * rstd
        y = tl.reshape(round_bf16(x_hat * w + b), [BLOCKS, 128])
        codes, scale_word = quantize_k128_ue8m0(y, BLOCKS)
        cols2 = tl.reshape(cols, [BLOCKS, 128])
        tl.store(codes_ptr + row * N + cols2, codes, mask=cols2 < N)
        tl.store(scale_ptr + word, scale_word, mask=kb < N // 128)
    else:
        tl.store(scale_ptr + word, tl.zeros([BLOCKS], tl.int32), mask=kb < N // 128)
