# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 row RMSNorm with optional BF16 residual addends."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.dense.act_quant import NONE
from ...kernels.dense.rms_norm import launch_row_rms_norm, supports_row_rms_norm


def _rms_norm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    addends: tuple[torch.Tensor, ...] = (),
    keep_sum: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    row = x.to(torch.bfloat16)
    if len(addends) == 1:
        row = row + addends[0]
    elif len(addends) == 2:
        row = row + (addends[0] + addends[1])
    inv = torch.rsqrt(row.float().square().mean(dim=-1, keepdim=True) + eps)
    normed = (row.float() * inv).to(torch.bfloat16) * weight
    if out is not None:
        out.copy_(normed)
        normed = out
    return (normed, row) if keep_sum else normed


class RowRmsNorm(OpWrapper):
    """Apply BF16 RMSNorm to a 2-D tensor with up to two fused BF16 residual addends."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="single decode token with BF16 input and no addend",
            spec=dict(rows=1, width=512, dtype=torch.bfloat16, addends=0, keep_sum=False),
        ),
        Cell(
            why="decode batch with FP32 input rounded to BF16 before norm",
            spec=dict(rows=8, width=1024, dtype=torch.float32, addends=0, keep_sum=False),
        ),
        Cell(
            why="prefill rows with one residual addend and returned sum",
            spec=dict(rows=64, width=1024, dtype=torch.bfloat16, addends=1, keep_sum=True),
        ),
        Cell(
            why="wide row exceeding register-keep limit with two residual addends",
            spec=dict(rows=16, width=4096, dtype=torch.bfloat16, addends=2, keep_sum=True),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        addends: tuple[torch.Tensor, ...] = (),
        keep_sum: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        normed, summed, _, _ = launch_row_rms_norm(
            x, weight, eps, addends=addends, keep_sum=keep_sum, out=out, quant=NONE
        )
        return (normed, summed) if keep_sum else normed

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        addends: tuple[torch.Tensor, ...] = (),
        keep_sum: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute reference RMSNorm matching ATen rounding points."""
        return _rms_norm_ref(x, weight, eps, addends=addends, keep_sum=keep_sum, out=out)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        addends: tuple[torch.Tensor, ...] = (),
        keep_sum: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> None:
        assert supports_row_rms_norm(x, weight, addends=addends, out=out, quant=NONE), (
            f"unsupported row_rms_norm inputs: x={tuple(x.shape)} {x.dtype}, "
            f"weight={tuple(weight.shape)} {weight.dtype}, addends={len(addends)}"
        )
        assert not (keep_sum and not addends), "keep_sum requires at least one addend"
        assert eps >= 0.0, "eps must be non-negative"


row_rms_norm = RowRmsNorm()
