# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 row RMSNorm with explicit static per-tensor FP8 quantized output."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.dense.act_quant import FP8
from ...kernels.dense.rms_norm import launch_row_rms_norm, supports_row_rms_norm
from .row_rms_norm import _rms_norm_ref


def _quantize_fp8_ref(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, scale)
    return packed


class RowRmsNormFp8(OpWrapper):
    """Apply BF16 RMSNorm and also return static per-tensor FP8 E4M3 quantized rows.

    ``fp8_scale`` is the static FP8 dequantization scale: normalized values are divided by
    ``fp8_scale`` before E4M3 rounding (``code = e4m3(y / fp8_scale)``).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode batch producing BF16 and FP8 outputs",
            spec=dict(rows=4, width=512, dtype=torch.bfloat16),
        ),
        Cell(
            why="prefill rows with FP32 input and wide row count",
            spec=dict(rows=64, width=2048, dtype=torch.float32),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        fp8_scale: torch.Tensor,
        addends: tuple[torch.Tensor, ...] = (),
        out: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normed, _, q_data, _ = launch_row_rms_norm(
            x,
            weight,
            eps,
            addends=addends,
            keep_sum=False,
            out=out,
            quant=FP8,
            q_scale=fp8_scale,
        )
        return normed, q_data

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        fp8_scale: torch.Tensor,
        addends: tuple[torch.Tensor, ...] = (),
        out: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute BF16 RMSNorm and matching static FP8 E4M3 quantization."""
        normed = _rms_norm_ref(x, weight, eps, addends=addends, keep_sum=False, out=out)
        return normed, _quantize_fp8_ref(normed, fp8_scale)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        fp8_scale: torch.Tensor,
        addends: tuple[torch.Tensor, ...] = (),
        out: Optional[torch.Tensor] = None,
    ) -> None:
        assert supports_row_rms_norm(
            x, weight, addends=addends, out=out, quant=FP8, q_scale=fp8_scale
        ), (
            f"unsupported row_rms_norm_fp8 inputs: x={tuple(x.shape)} {x.dtype}, "
            f"fp8_scale={tuple(fp8_scale.shape)} {fp8_scale.dtype}"
        )
        assert eps >= 0.0, "eps must be non-negative"


row_rms_norm_fp8 = RowRmsNormFp8()
