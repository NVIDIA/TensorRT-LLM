# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton butterfly gated RMSNorm kernel for GDP outputs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

MAX_HEAD_DIM = 64


@triton.jit
def _gated_rmsnorm(
    x,
    z,
    weight,
    out,
    x_stride,
    z_stride,
    HEADS: tl.constexpr,
    DV: tl.constexpr,
    LEVELS: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    col = tl.arange(0, DV)
    channel = head * DV + col
    value = tl.load(x + row * x_stride + channel).to(tl.float32)
    gate = tl.load(z + row * z_stride + channel).to(tl.float32)
    scale = tl.load(weight + channel).to(tl.float32)
    gated = value * tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    squares = gated * gated
    for level in tl.static_range(LEVELS):
        squares += tl.gather(squares, col ^ ((DV // 2) >> level), axis=0)
    normalized = gated * libdevice.rsqrt(squares * (1.0 / DV) + EPS)
    tl.store(out + (row * HEADS + head) * DV + col, normalized * scale)


def supports_gated_rmsnorm(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor) -> bool:
    if not (x.is_cuda and x.ndim == 3 and z.ndim == 2):
        return False
    rows, heads, dv = x.shape
    return (
        x.dtype == z.dtype == weight.dtype == torch.bfloat16
        and 2 <= dv <= MAX_HEAD_DIM
        and dv & (dv - 1) == 0
        and x.is_contiguous()
        and z.shape == (rows, heads * dv)
        and z.stride(1) == 1
        and weight.shape == (heads * dv,)
        and weight.is_contiguous()
        and z.device == weight.device == x.device
    )


def gated_rmsnorm(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[rows, heads * dv]`` BF16 output for ``x`` of ``[rows, heads, dv]`` and gate ``z``."""
    rows, heads, dv = x.shape
    out = torch.empty((rows, heads * dv), dtype=x.dtype, device=x.device)
    if rows:
        _gated_rmsnorm[(rows, heads)](
            x,
            z,
            weight,
            out,
            x.stride(0),
            z.stride(0),
            HEADS=heads,
            DV=dv,
            LEVELS=dv.bit_length() - 1,
            EPS=float(eps),
            num_warps=1,
            enable_fp_fusion=False,
        )
    return out
