# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared-expert MLP of two rowwise W8A8 projections, with its middle in one launch.

``fp8_rowwise_relu2_mlp`` computes ``down(clamped_relu2_table(up(x)))`` with the bits of the
three ops. The fused path serves the TP4 shared expert when its up projection splits K on the
small-M kernel (``mlp_plan``). On that path, one kernel runs the split reduction, the relu2
table and the per-token quantization of the down projection's input. Other shapes run the three
ops.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..moe import soft_clamped_relu2
from .kernels.mlp import RELU2_QUANT_MAX_BLOCK_N, rowwise_relu2_quant
from .kernels.w8a8 import rowwise_small_m
from .relu2 import clamped_relu2_table
from .w8a8 import _sm_count, fp8_rowwise_mm, rowwise_plan

__all__ = [
    "FUSED_UP_FEATURES",
    "Fp8RowwiseRelu2MlpSm90",
    "fp8_rowwise_relu2_mlp",
    "mlp_plan",
]


def _quantize_tokens(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # MV2-EXCEPTION(op): per-token activation quantization is the operand preparation of the
    # FP8 GEMM, the call of fp8_rowwise_mm.
    return torch.ops.tensorrt_llm.vectorized_per_token_fp8_quant(x.contiguous())


#: Up-projection widths (low, high] of the fused path. Of the checkpoint's shared experts, this
#: range covers TP4 (1792 columns). TP8 (896), TP2 (3584) and attention-DP TP1 (7168) run the
#: three ops.
FUSED_UP_FEATURES = (1024, RELU2_QUANT_MAX_BLOCK_N)


def mlp_plan(
    rows: int, up_features: int, k: int, down_features: int, sm_count: int
) -> tuple[int, int] | None:
    """K splits of the up and down projections of the fused MLP, or None for the three ops.

    The fused middle needs an up projection of a width in FUSED_UP_FEATURES that ``rowwise_plan``
    splits on the small-M kernel (at least two splits). The down projection must run on the
    small-M kernel too. At the checkpoint's shapes, only the TP4 shared expert (N = 1792,
    K = 5632) of decode steps up to 64 rows qualifies. Other shared-expert widths (TP8, TP2,
    attention-DP TP1), prefill rows and an unsplit up projection run the ops.
    """
    low, high = FUSED_UP_FEATURES
    if rows == 0 or not low < up_features <= high:
        return None
    up_kernel, up_splits = rowwise_plan(rows, up_features, k, sm_count)
    if up_kernel != "small_m" or up_splits < 2:
        return None
    down_kernel, down_splits = rowwise_plan(rows, down_features, up_features, sm_count)
    if down_kernel != "small_m":
        return None
    return up_splits, down_splits


class Fp8RowwiseRelu2MlpSm90(OpWrapper):
    """``down(clamped_relu2(up(x)))`` of two rowwise E4M3 projections, with the ops' bits.

    ``x`` is [rows, K] BF16. Each weight is [features padded to 16, K of its input] E4M3 with
    [1, features padded to 16] FP32 row scales (``w8a8.rowwise_rows``). The output is
    [rows, down_features] BF16. ``table`` is ``relu2.relu2_table``. The reference puts
    ``moe.soft_clamped_relu2`` between two ``fp8_rowwise_mm`` references and ignores ``table``.
    The fused path (``kernels.mlp``) keeps the arithmetic of ``fp8_rowwise_mm``, then
    ``clamped_relu2_table``, then ``fp8_rowwise_mm``. Shapes that ``mlp_plan`` refuses run these
    ops. No kernel uses atomics. The CELLS name their path for a 132-SM GPU.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP4 shared expert of a seven-candidate verify step: the up projection splits K "
            "8 ways over 28 N tiles, the fused middle quantizes 1792 columns and the down "
            "projection keeps K = 1792 whole over 88 N tiles; floor and tie rows",
            spec=dict(rows=7, up=1792, k=5632, down=5632, fused=True, edges=True),
        ),
        Cell(
            why="TP4 shared expert of a one-token decode step, fused",
            spec=dict(rows=1, up=1792, k=5632, down=5632, fused=True),
        ),
        Cell(
            why="TP8 shared expert of a five-row verify step: 896 columns, below "
            "FUSED_UP_FEATURES, split K 8 ways but run the ops",
            spec=dict(rows=5, up=896, k=5632, down=5632, fused=False),
        ),
        Cell(
            why="64 rows, the most that split K at the TP4 width, fused",
            spec=dict(rows=64, up=1792, k=5632, down=5632, fused=True),
        ),
        Cell(
            why="attention-DP (TP1) shared expert: 7168 columns exceed the fused row, the ops run",
            spec=dict(rows=7, up=7168, k=5632, down=5632, fused=False),
        ),
        Cell(
            why="TP4 prefill rows past the small-M bound run torch._scaled_mm and the ops",
            spec=dict(rows=129, up=1792, k=5632, down=5632, fused=False),
        ),
        Cell(
            why="an up projection whose K = 1792 has 7 steps of 256 keeps K whole, the ops run",
            spec=dict(rows=3, up=1792, k=1792, down=1792, fused=False),
        ),
        Cell(
            why="65 rows split the TP4 up projection, but the down projection over 88 N tiles "
            "at K = 1792 runs torch._scaled_mm, so the ops run",
            spec=dict(rows=65, up=1792, k=5632, down=5632, fused=False),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        up_features: int,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        down_features: int,
        clamp: float,
        table: torch.Tensor,
    ) -> torch.Tensor:
        rows, k = x.shape
        plan = mlp_plan(rows, up_features, k, down_features, _sm_count(x.device)) if rows else None
        if plan is None:
            h = fp8_rowwise_mm(x, up_weight, up_scales, up_features)
            h = clamped_relu2_table(h, clamp, table)
            return fp8_rowwise_mm(h, down_weight, down_scales, down_features)
        up_splits, down_splits = plan
        q_x, x_scales = _quantize_tokens(x)
        q_h, h_scales = rowwise_relu2_quant(
            q_x, x_scales.view(-1), up_weight, up_scales.view(-1), up_features, up_splits, table
        )
        return rowwise_small_m(
            q_h, h_scales, down_weight, down_scales.view(-1), down_features, down_splits
        )

    def reference(
        self,
        x: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        up_features: int,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        down_features: int,
        clamp: float,
        table: torch.Tensor,
    ) -> torch.Tensor:
        h = fp8_rowwise_mm.reference(x, up_weight, up_scales, up_features)
        h = soft_clamped_relu2(h, clamp)
        return fp8_rowwise_mm.reference(h, down_weight, down_scales, down_features)

    def is_valid(
        self,
        x: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        up_features: int,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        down_features: int,
        clamp: float,
        table: torch.Tensor,
    ) -> None:
        fp8_rowwise_mm.is_valid(x, up_weight, up_scales, up_features)
        assert down_weight.ndim == 2 and down_weight.shape[1] == up_features, (
            "the down projection reads the up projection's columns"
        )
        h = torch.empty((x.shape[0], up_features), dtype=x.dtype, device="meta")
        fp8_rowwise_mm.is_valid(h, down_weight, down_scales, down_features)
        clamped_relu2_table.is_valid(h, clamp, table)
        assert clamp > 0, "the activation divides by the clamp"


fp8_rowwise_relu2_mlp = Fp8RowwiseRelu2MlpSm90()
