# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 row RMSNorm with explicit NVFP4 packed codes and 128x4-swizzled scales."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ...kernels.dense.act_quant import NVFP4
from ...kernels.dense.rms_norm import launch_row_rms_norm, supports_row_rms_norm
from .row_rms_norm import _rms_norm_ref


class RowRmsNormNvfp4(OpWrapper):
    """Apply BF16 RMSNorm and also return NVFP4 packed codes and swizzled E4M3 scales.

    ``nvfp4_scale`` is the NVFP4 global encoding scale: each 16-element block scale multiplies
    its block maximum by ``nvfp4_scale / 6`` (``block_scale = e4m3(nvfp4_scale * amax / 6)``).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode batch with padding rows in the 128-row scale tile",
            spec=dict(rows=17, width=512, dtype=torch.bfloat16),
        ),
        Cell(
            why="multi-tile prefill batch with FP32 input",
            spec=dict(rows=135, width=2048, dtype=torch.float32),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        nvfp4_scale: torch.Tensor,
        addends: tuple[torch.Tensor, ...] = (),
        out: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normed, _, q_data, q_sf = launch_row_rms_norm(
            x,
            weight,
            eps,
            addends=addends,
            keep_sum=False,
            out=out,
            quant=NVFP4,
            q_scale=nvfp4_scale,
        )
        return normed, q_data, q_sf

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        nvfp4_scale: torch.Tensor,
        addends: tuple[torch.Tensor, ...] = (),
        out: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute BF16 RMSNorm and matching NVFP4 quantization."""
        normed = _rms_norm_ref(x, weight, eps, addends=addends, keep_sum=False, out=out)
        q_data, q_sf = fp4_quantize(normed, nvfp4_scale, 16)
        return normed, q_data, q_sf

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        nvfp4_scale: torch.Tensor,
        addends: tuple[torch.Tensor, ...] = (),
        out: Optional[torch.Tensor] = None,
    ) -> None:
        assert supports_row_rms_norm(
            x, weight, addends=addends, out=out, quant=NVFP4, q_scale=nvfp4_scale
        ), (
            f"unsupported row_rms_norm_nvfp4 inputs: x={tuple(x.shape)} {x.dtype}, "
            f"nvfp4_scale={tuple(nvfp4_scale.shape)} {nvfp4_scale.dtype}"
        )
        assert eps >= 0.0, "eps must be non-negative"


row_rms_norm_nvfp4 = RowRmsNormNvfp4()
