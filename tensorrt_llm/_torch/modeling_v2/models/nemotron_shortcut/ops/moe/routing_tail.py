# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for ATen-ordered selected expert sigmoid weighting."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe.routing_tail import MAX_TOPK, selected_weights_launch, supports_selected_weights


class RoutingTail(OpWrapper):
    """Compute ATen-ordered normalized sigmoid weights for preselected top-k expert ids."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(why="single-expert decode topk=1", spec=dict(rows=4, experts=128, topk=1)),
        Cell(why="non-power-of-two topk=6", spec=dict(rows=32, experts=128, topk=6)),
        Cell(why="power-of-two topk=8", spec=dict(rows=64, experts=128, topk=8)),
        Cell(why="max supported topk=32", spec=dict(rows=16, experts=128, topk=32)),
    )
    note = (
        "Accepts contiguous or row-strided FP32 logits and int64 expert ids for 1 <= topk <= 32. "
        "Matches PyTorch butterfly reduction order bitwise."
    )

    def __call__(
        self,
        logits: torch.Tensor,
        ids: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return selected_weights_launch(logits, ids, scale)

    def reference(
        self,
        logits: torch.Tensor,
        ids: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.sigmoid(logits).gather(1, ids)
        if ids.shape[1] > 1:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return weights * scale, ids.int()

    def is_valid(
        self,
        logits: torch.Tensor,
        ids: torch.Tensor,
        scale: float,
    ) -> None:
        assert supports_selected_weights(logits, ids)
        assert 1 <= ids.shape[1] <= MAX_TOPK
        assert isinstance(scale, (int, float))


routing_tail = RoutingTail()
