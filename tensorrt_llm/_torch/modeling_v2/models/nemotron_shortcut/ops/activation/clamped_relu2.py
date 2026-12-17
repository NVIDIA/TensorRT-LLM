# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Soft-clamped squared ReLU activation on BF16 tensors with optional per-row FP32 scale."""

from __future__ import annotations

import math
from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.dense.act_quant import NONE
from ...kernels.dense.clamped_relu2 import launch_clamped_relu2


def _clamped_relu2_ref(
    x: torch.Tensor,
    clamp: float,
    row_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    y = (clamp * torch.tanh(x.float() / clamp)).to(torch.bfloat16).relu().square()
    if row_scale is not None:
        y = (y.float() * row_scale.unsqueeze(-1)).to(torch.bfloat16)
    return y


class ClampedRelu2(OpWrapper):
    """Apply ``(clamp * tanh(x / clamp)).to(bf16).relu().square()`` with optional FP32 row scale."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode batch with exact clamp=7.0 and no row scale",
            spec=dict(rows=4, cols=512, clamp=7.0, scaled=False),
        ),
        Cell(
            why="prefill rows with per-row FP32 routing scale",
            spec=dict(rows=37, cols=1024, clamp=7.0, scaled=True),
        ),
        Cell(
            why="zero-row tensor passes through cleanly",
            spec=dict(rows=0, cols=512, clamp=7.0, scaled=False),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        clamp: float,
        row_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        res = launch_clamped_relu2(x, clamp, row_scale=row_scale, quant=NONE)
        if res is not None:
            return res[0]
        return _clamped_relu2_ref(x, clamp, row_scale=row_scale)

    def reference(
        self,
        x: torch.Tensor,
        clamp: float,
        row_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute reference soft-clamped squared ReLU in ATen order."""
        return _clamped_relu2_ref(x, clamp, row_scale=row_scale)

    def is_valid(
        self,
        x: torch.Tensor,
        clamp: float,
        row_scale: Optional[torch.Tensor] = None,
    ) -> None:
        assert x.dtype == torch.bfloat16 and x.ndim >= 2, "x must be a >=2D BF16 tensor"
        assert math.isfinite(clamp) and clamp > 0.0, "clamp must be finite and positive"
        if row_scale is not None:
            assert row_scale.dtype == torch.float32 and row_scale.shape == x.shape[:-1], (
                "row_scale must be FP32 with shape x.shape[:-1]"
            )


clamped_relu2 = ClampedRelu2()
