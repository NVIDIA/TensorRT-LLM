# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for fused MoE router GEMM, top-k selection, and weighting."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe.router import _BLOCK_E, MAX_TOPK, fused_router_launch, supports_fused_router
from .routing_tail import routing_tail


class FusedRouter(OpWrapper):
    """Compute MoE router logits, top-k expert ids, and ATen-ordered normalized sigmoid weights."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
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
            why="512-expert top-10 GEMV path with BLOCK_T=128 and 8 warps",
            spec=dict(rows=96, hidden=1024, experts=512, topk=10),
        ),
        Cell(
            why="ragged empty K split, non-pow2 rows, block_e=16",
            spec=dict(rows=100, hidden=3100, experts=16, topk=16),
        ),
        Cell(
            why="MAX_GEMV_ROWS boundary with 256 experts",
            spec=dict(rows=128, hidden=512, experts=256, topk=8),
        ),
        Cell(
            why="cuBLAS prefill path just above MAX_GEMV_ROWS",
            spec=dict(rows=129, hidden=1024, experts=128, topk=6),
        ),
    )
    note = (
        "Expects column-major router weights whose transpose is contiguous. "
        "Matches pure-PyTorch top-k sigmoid routing weights bitwise for identical logits."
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
        ids = torch.topk(logits + bias, topk, dim=-1, sorted=False).indices
        return routing_tail.reference(logits, ids, scale)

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
