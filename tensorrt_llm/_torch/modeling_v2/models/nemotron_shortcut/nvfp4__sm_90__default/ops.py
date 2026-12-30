# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight views for Hopper FP8 and NVFP4 (linear or Marlin W4A16) projections and experts."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..ops.gemm.fp8 import fp8_projection_sm90
from ..ops.gemm.nvfp4_marlin import (
    Nvfp4MarlinTcMoeWorkspace,
    Nvfp4MarlinWgmmaMoeConfig,
    nvfp4_marlin_experts,
    nvfp4_marlin_mm,
)
from ..ops.gemm.nvfp4_sm90_fp8_small_m import fp8_small_m_projection
from ..ops.gemm.nvfp4_sm90_large_m import nvfp4_sm90_large_m_mm
from ..ops.gemm.nvfp4_sm90_tc_dense import nvfp4_tc_dense_mm
from ..ops.gemm.nvfp4_w4a16 import nvfp4_w4a16_experts, nvfp4_w4a16_mm

__all__ = [
    "Fp8Projection",
    "Fp8SmallMProjection",
    "Nvfp4MarlinExpertBank",
    "Nvfp4MarlinLargeMProjection",
    "Nvfp4MarlinProjection",
    "Nvfp4TcDenseLargeMProjection",
    "Nvfp4TcDenseProjection",
    "Nvfp4W4A16Projection",
    "grouped_nvfp4_marlin_experts",
    "grouped_nvfp4_w4a16_experts",
]


@dataclass
class Fp8Projection:
    weight: torch.Tensor
    input_scale: torch.Tensor
    weight_scale: torch.Tensor

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return fp8_projection_sm90(x, self.weight, self.input_scale, self.weight_scale)


@dataclass
class Fp8SmallMProjection:
    """One to three calibrated FP8 projections of the same input, outputs side by side.

    Steps with at most ``max_rows`` tokens run them in one kernel; the other steps run
    `Fp8Projection` for each weight. Both quantize the input with each weight's input scale.
    """

    weights: tuple[torch.Tensor, ...]
    input_scales: tuple[torch.Tensor, ...]
    weight_scales: tuple[torch.Tensor, ...]
    max_rows: int

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return fp8_small_m_projection(
            x, self.weights, self.input_scales, self.weight_scales, self.max_rows
        )


@dataclass
class Nvfp4TcDenseProjection:
    """A dense NVFP4 weight whose steps with at most ``max_rows`` tokens run the TC kernel.

    The kernel reads the linear layout. The other steps run Marlin W4A16 when the Marlin
    fields are set, or else linear W4A16.
    """

    weight: torch.Tensor
    block_scales: torch.Tensor
    weight_scale_2: torch.Tensor
    max_rows: int
    marlin_weight: torch.Tensor | None = None
    marlin_scale: torch.Tensor | None = None
    marlin_global_scale: torch.Tensor | None = None
    size_n_pad: int = 0
    size_k_pad: int = 0

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return nvfp4_tc_dense_mm(
            x,
            self.weight,
            self.block_scales,
            self.weight_scale_2,
            self.max_rows,
            self.marlin_weight,
            self.marlin_scale,
            self.marlin_global_scale,
            self.size_n_pad,
            self.size_k_pad,
        )


@dataclass
class Nvfp4TcDenseLargeMProjection(Nvfp4TcDenseProjection):
    """`Nvfp4TcDenseProjection` of a Marlin part whose steps with at least ``large_m_rows`` tokens
    decode the Marlin weight to BF16 in ``large_m_workspace`` and multiply with cuBLAS."""

    large_m_rows: int = 0
    large_m_workspace: torch.Tensor | None = None

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return nvfp4_tc_dense_mm(
            x,
            self.weight,
            self.block_scales,
            self.weight_scale_2,
            self.max_rows,
            self.marlin_weight,
            self.marlin_scale,
            self.marlin_global_scale,
            self.size_n_pad,
            self.size_k_pad,
            large_m_rows=self.large_m_rows,
            large_m_workspace=self.large_m_workspace,
        )


@dataclass
class Nvfp4W4A16Projection:
    """Packed linear NVFP4 weights executed as W4A16 (BF16 activations) on SM90."""

    weight: torch.Tensor
    block_scales: torch.Tensor
    weight_scale_2: torch.Tensor

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return nvfp4_w4a16_mm(x, self.weight, self.block_scales, self.weight_scale_2)


def grouped_nvfp4_w4a16_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: Nvfp4W4A16Projection,
    down: Nvfp4W4A16Projection,
    ep_rank: int,
    clamp: float,
    *,
    batch_invariant: bool = False,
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
        batch_invariant=batch_invariant,
    )


@dataclass
class Nvfp4MarlinProjection:
    """Marlin-packed NVFP4 weights executed as fused W4A16 (BF16 activations) on SM90."""

    weight: torch.Tensor
    scale: torch.Tensor
    global_scale: torch.Tensor
    size_n: int
    size_k: int
    size_n_pad: int
    size_k_pad: int

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return nvfp4_marlin_mm(
            x,
            self.weight,
            self.scale,
            self.global_scale,
            self.size_n,
            self.size_k,
            self.size_n_pad,
            self.size_k_pad,
        )


@dataclass
class Nvfp4MarlinLargeMProjection(Nvfp4MarlinProjection):
    """`Nvfp4MarlinProjection` whose steps with at least ``min_rows`` tokens decode the weight to
    BF16 in ``workspace``, a buffer that every such projection shares, and multiply with cuBLAS."""

    min_rows: int
    workspace: torch.Tensor

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return nvfp4_sm90_large_m_mm(
            x,
            self.weight,
            self.scale,
            self.global_scale,
            self.size_n,
            self.size_k,
            self.size_n_pad,
            self.size_k_pad,
            self.min_rows,
            self.workspace,
        )


@dataclass
class Nvfp4MarlinExpertBank:
    """Marlin MoE-packed NVFP4 expert bank: int64 weights, int32 scales, BF16 global scales."""

    weight: torch.Tensor
    scale: torch.Tensor
    global_scale: torch.Tensor


def grouped_nvfp4_marlin_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: Nvfp4MarlinExpertBank,
    down: Nvfp4MarlinExpertBank,
    ep_rank: int,
    clamp: float,
    *,
    workspace: torch.Tensor,
    tc_workspace: Nvfp4MarlinTcMoeWorkspace | None,
    wgmma: Nvfp4MarlinWgmmaMoeConfig | None,
) -> torch.Tensor:
    """Run ungated routed experts on the Marlin banks.

    With a TC workspace, steps with few tokens run the TC kernels. With a WGMMA config, steps
    with many tokens run the WGMMA kernels. The other steps run the Marlin kernels.
    """
    return nvfp4_marlin_experts(
        x,
        expert_ids,
        scores,
        up.weight,
        up.scale,
        up.global_scale,
        down.weight,
        down.scale,
        down.global_scale,
        workspace,
        tc_workspace,
        ep_rank,
        clamp,
        wgmma,
    )
