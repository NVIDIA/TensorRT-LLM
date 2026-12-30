# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gated RMSNorm per 64-wide head for SM90 in Triton (``gdp_gated_rmsnorm``'s contract).

    y = silu(z) x,   out = RN_bf16(y / sqrt(mean(y^2) + eps) weight)   per (row, head), in FP32

``gdp.py`` runs the same arithmetic in its epilogue when one program holds a whole head; this
kernel is the standalone placement and the public entry.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .gdp import rn_bf16

DV = 64
_BLOCK_ROWS = 16


@triton.jit
def _gated_rmsnorm_kernel(
    x,
    z,
    weight,
    out,
    state_indices,
    valid_len,
    rows,
    sx_row,
    sz_row,
    so_row,
    eps,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    MASKED: tl.constexpr,
    TOKENS: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    head = tl.program_id(1)
    col = head * D + tl.arange(0, D)
    inside = row < rows
    r64 = row.to(tl.int64)[:, None]
    if MASKED:
        # Rows r * TOKENS + t of padding requests and of tokens t >= valid_len[r] are stored as +0.
        request = row // TOKENS
        live = (
            inside
            & (tl.load(state_indices + request, mask=inside, other=NULL_BLOCK_ID) > NULL_BLOCK_ID)
            & (row % TOKENS < tl.load(valid_len + request, mask=inside, other=0))
        )
    else:
        live = inside
    xv = tl.load(x + r64 * sx_row + col[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    zv = tl.load(z + r64 * sz_row + col[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    y = xv * (zv / (1.0 + tl.exp(-zv)))
    inv = 1.0 / tl.sqrt(tl.sum(y * y, axis=1) / D + eps)
    w = tl.load(weight + col).to(tl.float32)
    result = tl.where(live[:, None], y * inv[:, None] * w[None, :], 0.0)
    tl.store(out + r64 * so_row + col[None, :], rn_bf16(result), mask=inside[:, None])


def _flat(t: torch.Tensor) -> torch.Tensor:
    return t if t.dim() == 2 else t.flatten(1)


def gdp_gated_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """The gated RMSNorm of ``gdp_conv_replay_kernels.gdp_gated_rmsnorm``, on any CUDA device.

    x, z: BF16 [rows, heads, 64] or [rows, 64 * heads] with unit stride over each row's values; weight:
    contiguous BF16 [64 * heads]; out: like x (allocated if None; may be x itself). enable_pdl is
    accepted for the contract and ignored (the launch is ordinary). Returns out.
    """
    del enable_pdl
    shape = tuple(x.shape)
    if x.dim() == 3 and shape[2] == DV and shape[1] > 0:
        heads = shape[1]
    elif x.dim() == 2 and shape[1] % DV == 0 and shape[1] > 0:
        heads = shape[1] // DV
    else:
        raise ValueError(
            "gdp_gated_rmsnorm x must be BF16 [rows, heads, 64] or [rows, 64 * heads] with heads >= 1"
        )
    rows = shape[0]

    def ok(t):
        return (
            isinstance(t, torch.Tensor)
            and t.dtype == torch.bfloat16
            and t.device == x.device
            and tuple(t.shape) in ((rows, DV * heads), (rows, heads, DV))
            and t.stride(-1) == 1
            and (t.dim() == 2 or t.stride(1) == DV)
        )

    if x.device.type != "cuda":
        raise ValueError("gdp_gated_rmsnorm x must be a CUDA tensor")
    if out is None:
        out = torch.empty(shape, dtype=torch.bfloat16, device=x.device)
    for name, t in (("x", x), ("z", z), ("out", out)):
        if not ok(t):
            raise ValueError(
                f"gdp_gated_rmsnorm {name} must be a BF16 [{rows}, {heads}, 64] (or "
                f"[{rows}, {DV * heads}]) tensor on x's device with unit stride over each row's values"
            )
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dtype != torch.bfloat16
        or tuple(weight.shape) != (DV * heads,)
        or not weight.is_contiguous()
        or weight.device != x.device
    ):
        raise ValueError(
            f"gdp_gated_rmsnorm weight must be a contiguous BF16 [{DV * heads}] tensor on x's device"
        )
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps < 0.0
    ):
        raise ValueError("gdp_gated_rmsnorm eps must be a finite float >= 0")
    if rows:
        launch_gated_rmsnorm(_flat(x), _flat(z), weight, _flat(out), float(eps), heads)
    return out


def launch_gated_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    heads: int,
    *,
    rows_of: tuple | None = None,
) -> None:
    """Launch on [rows, 64 * heads] views (unit column stride); no checks.

    rows_of: (state_indices, valid_len, tokens, null_block_id) stores +0 into the rows of padding
    requests and of tokens >= valid_len instead of normalizing them.
    """
    rows = x.shape[0]
    masked = rows_of is not None
    state_indices, valid_len, tokens, null_block_id = rows_of if masked else (x, x, 1, -1)
    _gated_rmsnorm_kernel[(triton.cdiv(rows, _BLOCK_ROWS), heads)](
        x,
        z,
        weight,
        out,
        state_indices,
        valid_len,
        rows,
        x.stride(0),
        z.stride(0),
        out.stride(0),
        eps,
        D=DV,
        BLOCK_ROWS=_BLOCK_ROWS,
        MASKED=masked,
        TOKENS=int(tokens),
        NULL_BLOCK_ID=int(null_block_id),
        num_warps=2,
    )
