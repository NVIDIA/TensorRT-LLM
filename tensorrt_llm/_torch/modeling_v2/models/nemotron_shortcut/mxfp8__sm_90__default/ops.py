# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight views of the Hopper (SM90) MXFP8 ModelCore: W8A16 and W8A8 projections and experts."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..ops.gemm.mxfp8_w8a16 import mxfp8_w8a16_experts, mxfp8_w8a16_mm
from .w8a8 import (
    W8A16Kernels,
    fp8_block128_experts,
    fp8_rowwise_mm,
    prepare_rowwise_w8a16,
    rowwise_w8a16_kernel,
)

__all__ = [
    "Fp8Block128ExpertBank",
    "Fp8RowwiseProjection",
    "Mxfp8W8A16Projection",
    "grouped_fp8_block128_experts",
    "grouped_mxfp8_w8a16_experts",
]


@dataclass
class Mxfp8W8A16Projection:
    """Linear E4M3 weights + UE8M0 block scales executed as W8A16 (BF16 activations) on SM90."""

    weight: torch.Tensor
    block_scales: torch.Tensor

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return mxfp8_w8a16_mm(x, self.weight, self.block_scales)


@dataclass
class Fp8RowwiseProjection:
    """Power-of-two rowwise E4M3 weights executed with per-token E4M3 activations (W8A8).

    With ``small_m_w8a16``, the calls of up to 16 rows that the W8A16 kernels take run on them
    with BF16 activations instead (``runs_w8a16``). The view compiles those kernels when it is
    built and passes them with each call.
    """

    #: [rows padded to 16, K] E4M3.
    weight: torch.Tensor
    #: [1, rows padded to 16] FP32; padding rows hold 1.
    row_scales: torch.Tensor
    #: Logical rows (N), the output features of ``apply``.
    out_features: int
    #: Run calls of up to 16 rows on the W8A16 kernels (BF16 activations); the load-time choice
    #: of ``weights.ROWWISE_W8A16_SMALL_M_ENV``, which the decoder passes when it builds the view.
    small_m_w8a16: bool = False
    #: The W8A16 kernels by row count (``w8a8.prepare_rowwise_w8a16``), compiled when the view
    #: is built; empty without ``small_m_w8a16`` and for a weight on the host.
    w8a16_kernels: W8A16Kernels = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # The view is built at load: compile its W8A16 kernels now, before warmup and capture.
        if self.small_m_w8a16 and self.weight.is_cuda:
            self.w8a16_kernels = prepare_rowwise_w8a16(self.weight, self.out_features)
        else:
            self.w8a16_kernels = ()

    def runs_w8a16(self, rows: int) -> bool:
        """Whether ``apply`` runs a call of ``rows`` rows on the W8A16 kernels (``rowwise_plan``)."""
        if not self.small_m_w8a16:
            return False
        return rowwise_w8a16_kernel(rows, self.out_features, self.weight.shape[1]) is not None

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return fp8_rowwise_mm(
            x,
            self.weight,
            self.row_scales,
            self.out_features,
            small_m_w8a16=self.small_m_w8a16,
            w8a16_kernels=self.w8a16_kernels,
        )


@dataclass
class Fp8Block128ExpertBank:
    """Routed-expert slots in power-of-two 128 x 128 block-scaled E4M3 (W8A8)."""

    #: [slots, N, K] E4M3.
    weight: torch.Tensor
    #: [slots, N // 128, K // 128] FP32.
    block_scales: torch.Tensor


def grouped_mxfp8_w8a16_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: Mxfp8W8A16Projection,
    down: Mxfp8W8A16Projection,
    ep_rank: int,
    clamp: float,
    *,
    batch_invariant: bool = False,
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
        batch_invariant=batch_invariant,
    )


def grouped_fp8_block128_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: Fp8Block128ExpertBank,
    down: Fp8Block128ExpertBank,
    ep_rank: int,
    clamp: float,
) -> torch.Tensor:
    """Run ungated routed experts on 128 x 128 block-scaled E4M3 slots (W8A8)."""
    return fp8_block128_experts(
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
