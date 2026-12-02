# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFly2's confidence head: one logit per corrected draft row, before the sigmoid.

``confidence = corrected @ confidence_proj.T + confidence_bias``, with the checkpoint's BF16
``[1, hidden]`` projection and ``[1]`` bias.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul


class DflyConfidence(OpWrapper):
    """``corrected`` ``[rows, hidden]`` -> ``[rows]`` logits in ``corrected.dtype``."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one draft request, the per-step decode shape",
            spec=dict(rows=1, dtype=torch.bfloat16),
        ),
        Cell(
            why="the largest CUDA-graph batch: 64 draft requests",
            spec=dict(rows=64, dtype=torch.bfloat16),
        ),
    )

    def __call__(
        self,
        corrected: torch.Tensor,
        confidence_proj: torch.Tensor,
        confidence_bias: torch.Tensor,
    ) -> torch.Tensor:
        return F.linear(corrected, confidence_proj, confidence_bias).squeeze(-1)

    def reference(
        self,
        corrected: torch.Tensor,
        confidence_proj: torch.Tensor,
        confidence_bias: torch.Tensor,
    ) -> torch.Tensor:
        """fp32 throughout, rounded once."""
        with true_fp32_matmul():
            confidence = corrected.float() @ confidence_proj.float().t() + confidence_bias.float()
        return confidence.squeeze(-1).to(corrected.dtype)

    def is_valid(
        self,
        corrected: torch.Tensor,
        confidence_proj: torch.Tensor,
        confidence_bias: torch.Tensor,
    ) -> None:
        # A [hidden] projection or a [rows] bias broadcasts into a plausible wrong logit.
        width = corrected.shape[-1]
        assert confidence_proj.shape == (1, width), (
            f"confidence_proj must be [1, {width}]; got {tuple(confidence_proj.shape)}"
        )
        assert confidence_bias.shape == (1,), (
            f"confidence_bias must be [1]; got {tuple(confidence_bias.shape)}"
        )


dfly_confidence = DflyConfidence()
