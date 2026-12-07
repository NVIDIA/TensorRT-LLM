# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight views for linear MXFP8 projections and experts executed as W8A16 on Hopper (SM90)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..ops.gemm.mxfp8_w8a16 import mxfp8_w8a16_experts, mxfp8_w8a16_mm

__all__ = ["Mxfp8W8A16Projection", "grouped_mxfp8_w8a16_experts"]


@dataclass
class Mxfp8W8A16Projection:
    """Linear E4M3 weights + UE8M0 block scales executed as W8A16 (BF16 activations) on SM90."""

    weight: torch.Tensor
    block_scales: torch.Tensor
    out_features: int

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, self.out_features))
        return mxfp8_w8a16_mm(x, self.weight, self.block_scales)


def grouped_mxfp8_w8a16_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: Mxfp8W8A16Projection,
    down: Mxfp8W8A16Projection,
    ep_rank: int,
    clamp: float,
) -> torch.Tensor:
    """Run active-only W8A16 MXFP8 dequantization followed by ungated grouped experts."""
    return mxfp8_w8a16_experts(
        x,
        expert_ids,
        scores,
        up.weight,
        up.block_scales,
        down.weight,
        down.block_scales,
        ep_rank,
        clamp,
    )
