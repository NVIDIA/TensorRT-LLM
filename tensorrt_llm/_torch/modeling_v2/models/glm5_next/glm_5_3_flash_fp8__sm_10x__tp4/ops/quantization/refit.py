# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Block-FP8 weight conversion into preallocated GLM refit operands."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ...checkpoint import BLOCK


@triton.jit
def _refit_block_fp8(
    src,
    dst,
    scales,
    src_row_stride,
    src_col_stride,
    width,
    BLOCK_SIZE: tl.constexpr,
):
    block_row = tl.program_id(0)
    block_col = tl.program_id(1)
    rows = block_row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    cols = block_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offsets = rows[:, None] * src_row_stride + cols[None, :] * src_col_stride
    data = tl.load(src + offsets).to(tl.float32)
    limit = 448.0
    peak = tl.max(tl.abs(data), axis=None)
    # PyTorch divides by the scalar limit via its rounded reciprocal.
    scale = tl.where(peak > 0.0, peak * (1.0 / 448.0), 1.0)
    tl.store(scales + block_row * (width // BLOCK_SIZE) + block_col, scale)
    codes = tl.clamp(data * tl.div_rn(1.0, scale), -limit, limit)
    tl.store(dst + rows[:, None] * width + cols[None, :], codes)


def quantize_into(src: torch.Tensor, dst: torch.Tensor, scales: torch.Tensor) -> None:
    """Convert a possibly strided [N, K] rank slice to E4M3 with FP32 [N/128, K/128] scales."""
    n, k = src.shape
    if n % BLOCK or k % BLOCK or dst.shape != src.shape or scales.shape != (n // BLOCK, k // BLOCK):
        raise ValueError(f"Invalid block-FP8 refit shapes {src.shape}, {dst.shape}, {scales.shape}")
    if src.is_cuda and src.device == dst.device and dst.is_contiguous() and scales.is_contiguous():
        _refit_block_fp8[(n // BLOCK, k // BLOCK)](
            src, dst, scales, src.stride(0), src.stride(1), k, BLOCK_SIZE=BLOCK, num_warps=8
        )
        return

    blocks = src.float().reshape(n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    limit = torch.finfo(torch.float8_e4m3fn).max
    amax = blocks.abs().amax(dim=(1, 3))
    scale = torch.where(amax > 0, amax / limit, 1.0)
    scaled = blocks * scale.reciprocal()[:, None, :, None]
    dst.copy_(scaled.clamp_(-limit, limit).reshape(n, k))
    scales.copy_(scale)
