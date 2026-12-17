# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Soft-clamped squared ReLU with explicit static per-tensor FP8 quantized output."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.dense.act_quant import FP8
from ...kernels.dense.clamped_relu2 import launch_clamped_relu2, supports_clamped_relu2
from .clamped_relu2 import _clamped_relu2_ref


class ClampedRelu2Fp8(OpWrapper):
    """Apply soft-clamped squared ReLU and also return static per-tensor FP8 E4M3 codes."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode batch producing BF16 and FP8 outputs",
            spec=dict(rows=8, cols=512, clamp=7.0),
        ),
        Cell(
            why="prefill batch with wide columns",
            spec=dict(rows=64, cols=2048, clamp=7.0),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        clamp: float,
        q_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res = launch_clamped_relu2(x, clamp, quant=FP8, q_scale=q_scale)
        if res is not None:
            return res[0], res[1]
        y = _clamped_relu2_ref(x, clamp)
        packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(y, q_scale)
        return y, packed

    def reference(
        self,
        x: torch.Tensor,
        clamp: float,
        q_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute reference soft-clamped squared ReLU and static FP8 E4M3 quantization."""
        y = _clamped_relu2_ref(x, clamp)
        packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(y, q_scale)
        return y, packed

    def is_valid(
        self,
        x: torch.Tensor,
        clamp: float,
        q_scale: torch.Tensor,
    ) -> None:
        assert supports_clamped_relu2(x, clamp, quant=FP8, q_scale=q_scale), (
            f"unsupported clamped_relu2_fp8 inputs: x={tuple(x.shape)} {x.dtype}, "
            f"clamp={clamp}, q_scale={tuple(q_scale.shape)} {q_scale.dtype}"
        )


clamped_relu2_fp8 = ClampedRelu2Fp8()
