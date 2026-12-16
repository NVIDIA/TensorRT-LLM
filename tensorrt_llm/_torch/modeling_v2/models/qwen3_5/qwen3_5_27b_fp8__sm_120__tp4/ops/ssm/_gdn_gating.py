# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused GDN gate: ``g = -exp(A_log) * softplus(a + dt_bias)`` (fp32, log space) and the torch reference."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _gating_kernel(
    g,
    A_log,
    a,
    dt_bias,
    stride_a_row,
    NUM_HEADS: tl.constexpr,
    beta: tl.constexpr,
    threshold: tl.constexpr,
    BLK_HEADS: tl.constexpr,
):
    i_b, i_d = tl.program_id(0), tl.program_id(1)
    head_off = i_d * BLK_HEADS + tl.arange(0, BLK_HEADS)
    mask = head_off < NUM_HEADS
    blk_A_log = tl.load(A_log + head_off, mask=mask)
    blk_a = tl.load(a + i_b * stride_a_row + head_off, mask=mask)
    blk_bias = tl.load(dt_bias + head_off, mask=mask)
    x = blk_a.to(tl.float32) + blk_bias.to(tl.float32)
    softplus_x = tl.where(beta * x <= threshold, (1 / beta) * libdevice.log1p(tl.exp(beta * x)), x)
    blk_g = -tl.exp(blk_A_log.to(tl.float32)) * softplus_x
    tl.store(g + i_b * NUM_HEADS + head_off, blk_g.to(g.dtype.element_ty), mask=mask)


def gdn_gating(A_log: torch.Tensor, a: torch.Tensor, dt_bias: torch.Tensor) -> torch.Tensor:
    """``a`` ``[rows, HV]`` (a row-strided view is fine) -> fp32 ``g`` ``[rows, HV]``."""
    rows, heads = a.shape
    g = torch.empty(rows, heads, dtype=torch.float32, device=a.device)
    _gating_kernel[(rows, triton.cdiv(heads, 8))](
        g, A_log, a, dt_bias, a.stride(0), heads, 1.0, 20.0, 8, num_warps=1
    )
    return g


def gdn_gating_reference(
    A_log: torch.Tensor, a: torch.Tensor, dt_bias: torch.Tensor
) -> torch.Tensor:
    x = a.double() + dt_bias.double()
    return -A_log.double().exp() * torch.nn.functional.softplus(x)
