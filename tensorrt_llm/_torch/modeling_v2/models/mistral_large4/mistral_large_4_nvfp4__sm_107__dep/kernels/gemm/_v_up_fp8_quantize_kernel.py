# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel for fused per-head MLA V up-projection + K128 UE8M0 R128c4 FP8 quantization."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait

from ._mxfp8_quant_triton import quantize_k128_ue8m0, r128c4_scale_word_index, round_bf16


@triton.jit
def v_up_fp8_quantize_kernel(
    lat_ptr,  # bf16 [rows, heads, KV], unit stride over KV
    lat_st_m,
    lat_st_h,
    v_ptr,  # bf16 [heads, KV, V], any strides
    v_st_h,
    v_st_k,
    v_st_n,
    codes_ptr,  # e4m3 [rows, heads * V], contiguous
    scale_ptr,  # int32 words of the uint8 R128c4 scale, [ceil(rows / 128) * 128 * heads]
    rows,
    padded,
    heads,
    KV: tl.constexpr,
    V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    h = tl.program_id(0)
    m_blk = tl.program_id(1)
    m = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.arange(0, V)
    live = m < rows
    word = r128c4_scale_word_index(m, h, heads)
    if USE_PDL:
        gdc_wait()
    acc = tl.zeros([BLOCK_M, V], dtype=tl.float32)
    for k0 in range(0, KV, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            lat_ptr + m[:, None].to(tl.int64) * lat_st_m + h * lat_st_h + k[None, :],
            mask=live[:, None],
            other=0.0,
        )
        b = tl.load(v_ptr + h * v_st_h + k[:, None] * v_st_k + n[None, :] * v_st_n)
        acc = tl.dot(a, b, acc)
    y = round_bf16(acc)
    codes, scale_word = quantize_k128_ue8m0(y, BLOCK_M)
    tl.store(
        codes_ptr + m[:, None].to(tl.int64) * (heads * V) + h * V + n[None, :],
        codes,
        mask=live[:, None],
    )
    tl.store(scale_ptr + word, tl.where(live, scale_word, 0))
    # Last active M-block zeroes any remaining R128c4 padding scale rows up to `padded`,
    # keeping the grid at cdiv(rows, BLOCK_M).
    if m_blk == tl.num_programs(1) - 1:
        z = tl.zeros([BLOCK_M], dtype=tl.int32)
        pad_start = (m_blk + 1) * BLOCK_M
        for pm in range(pad_start, padded, BLOCK_M):
            pm_idx = pm + tl.arange(0, BLOCK_M)
            pword = r128c4_scale_word_index(pm_idx, h, heads)
            tl.store(scale_ptr + pword, z)
