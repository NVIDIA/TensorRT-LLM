# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight views for Hopper FP8 (native) and NVFP4 (W4A16) projections and experts."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..ops.gemm.fp8 import fp8_projection_sm90
from ..ops.gemm.nvfp4_w4a16 import nvfp4_w4a16_experts, nvfp4_w4a16_mm

__all__ = ["Fp8Projection", "Nvfp4W4A16Projection", "grouped_nvfp4_w4a16_experts"]


@dataclass
class Fp8Projection:
    weight: torch.Tensor
    input_scale: torch.Tensor
    weight_scale: torch.Tensor

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, self.weight.shape[0]))
        return fp8_projection_sm90(x, self.weight, self.input_scale, self.weight_scale)


@dataclass
class Nvfp4W4A16Projection:
    """Packed linear NVFP4 weights executed as W4A16 (BF16 activations) on SM90."""

    weight: torch.Tensor
    block_scales: torch.Tensor
    weight_scale_2: torch.Tensor
    out_features: int

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, self.out_features))
        return nvfp4_w4a16_mm(x, self.weight, self.block_scales, self.weight_scale_2)


def grouped_nvfp4_w4a16_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: Nvfp4W4A16Projection,
    down: Nvfp4W4A16Projection,
    ep_rank: int,
    clamp: float,
) -> torch.Tensor:
    """Run active-only W4A16 NVFP4 dequantization followed by ungated grouped experts."""
    return nvfp4_w4a16_experts(
        x,
        expert_ids,
        scores,
        up.weight,
        up.block_scales,
        up.weight_scale_2,
        down.weight,
        down.block_scales,
        down.weight_scale_2,
        ep_rank,
        clamp,
    )
