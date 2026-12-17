# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for fused MoE router GEMM, top-k selection, and weighting."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe.router import _BLOCK_E, MAX_TOPK, fused_router_launch, supports_fused_router
from ...moe import routing_weights


class FusedRouter(OpWrapper):
    ARCHS = frozenset(Arch)
    CELLS = (
        Cell(
            why="single-token decode GEMV path", spec=dict(rows=1, hidden=1024, experts=128, topk=6)
        ),
        Cell(
            why="small-batch decode GEMV path topk=1",
            spec=dict(rows=3, hidden=1024, experts=128, topk=1),
        ),
        Cell(
            why="medium-batch decode GEMV path",
            spec=dict(rows=64, hidden=1024, experts=128, topk=8),
        ),
        Cell(
            why="cuBLAS prefill path above MAX_GEMV_ROWS",
            spec=dict(rows=200, hidden=1024, experts=128, topk=6),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        router: torch.Tensor,
        bias: torch.Tensor,
        topk: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return fused_router_launch(x, router, bias, topk, scale)

    def reference(
        self,
        x: torch.Tensor,
        router: torch.Tensor,
        bias: torch.Tensor,
        topk: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = x.float() @ router.float()
        return routing_weights(logits, bias, topk, scale)

    def is_valid(
        self,
        x: torch.Tensor,
        router: torch.Tensor,
        bias: torch.Tensor,
        topk: int,
        scale: float,
    ) -> None:
        assert supports_fused_router(x, router, bias, topk)
        assert router.shape[1] >= _BLOCK_E and 1 <= topk <= MAX_TOPK
        assert isinstance(scale, (int, float))


fused_router = FusedRouter()
