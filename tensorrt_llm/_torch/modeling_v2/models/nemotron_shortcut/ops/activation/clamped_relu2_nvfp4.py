# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Soft-clamped squared ReLU with explicit NVFP4 packed codes and swizzled E4M3 scales."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ...kernels.dense.act_quant import NVFP4
from ...kernels.dense.clamped_relu2 import launch_clamped_relu2, supports_clamped_relu2
from .clamped_relu2 import _clamped_relu2_ref


class ClampedRelu2Nvfp4(OpWrapper):
    """Apply soft-clamped squared ReLU and also return NVFP4 codes and swizzled E4M3 scales.

    ``nvfp4_scale`` is the NVFP4 global encoding scale: each 16-element block scale multiplies
    its block maximum by ``nvfp4_scale / 6`` (``block_scale = e4m3(nvfp4_scale * amax / 6)``).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode batch with padding rows in 128-row scale swizzle",
            spec=dict(rows=17, cols=512, clamp=7.0),
        ),
        Cell(
            why="multi-tile prefill batch",
            spec=dict(rows=135, cols=2048, clamp=7.0),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        clamp: float,
        nvfp4_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        res = launch_clamped_relu2(x, clamp, quant=NVFP4, q_scale=nvfp4_scale)
        if res is not None:
            return res[0], res[1], res[2]
        y = _clamped_relu2_ref(x, clamp)
        q_data, q_sf = fp4_quantize(y, nvfp4_scale, 16)
        return y, q_data, q_sf

    def reference(
        self,
        x: torch.Tensor,
        clamp: float,
        nvfp4_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute reference soft-clamped squared ReLU and NVFP4 quantization."""
        y = _clamped_relu2_ref(x, clamp)
        q_data, q_sf = fp4_quantize(y, nvfp4_scale, 16)
        return y, q_data, q_sf

    def is_valid(
        self,
        x: torch.Tensor,
        clamp: float,
        nvfp4_scale: torch.Tensor,
    ) -> None:
        assert supports_clamped_relu2(x, clamp, quant=NVFP4, q_scale=nvfp4_scale), (
            f"unsupported clamped_relu2_nvfp4 inputs: x={tuple(x.shape)} {x.dtype}, "
            f"clamp={clamp}, nvfp4_scale={tuple(nvfp4_scale.shape)} {nvfp4_scale.dtype}"
        )


clamped_relu2_nvfp4 = ClampedRelu2Nvfp4()
