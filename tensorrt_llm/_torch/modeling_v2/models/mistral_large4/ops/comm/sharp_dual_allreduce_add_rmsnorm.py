# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 NVLink-5 SHARP dual-addend post-MoE AllReduce + Residual + RMSNorm OpWrapper."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._ml4_sharp_allreduce import (
    _HIDDEN,
    SharpARWorkspace,
    build_sharp_ar_workspace,
    sharp_dual_allreduce_add_rmsnorm,
)

__all__ = [
    "SharpDualAllreduceAddRmsnorm",
    "SharpARWorkspace",
    "build_sharp_ar_workspace",
    "sharp_dual_allreduce_add_rmsnorm_op",
]


class SharpDualAllreduceAddRmsnorm(OpWrapper):
    """Fused ``(routed + shared) -> TP4 SHARP/Lamport AllReduce -> + residual -> RMSNorm``."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP4 post-MoE one-shot Lamport dual AR (M=32)",
            spec=dict(world=4, rows=32, hidden=_HIDDEN, eps=1e-5),
        ),
        Cell(
            why="TP4 post-MoE two-shot SHARP dual AR (M=512)",
            spec=dict(world=4, rows=512, hidden=_HIDDEN, eps=1e-5),
        ),
        Cell(
            why="TP4 post-MoE tiled SHARP dual AR (M=8192)",
            spec=dict(world=4, rows=8192, hidden=_HIDDEN, eps=1e-5),
        ),
    )

    def __call__(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        workspace: SharpARWorkspace,
        *,
        mode: str = "auto",
    ) -> torch.Tensor:
        return sharp_dual_allreduce_add_rmsnorm(
            workspace,
            routed,
            shared,
            residual,
            weight,
            mode=mode,
        )

    def reference(
        self,
        routed_partials: Sequence[torch.Tensor],
        shared_partials: Sequence[torch.Tensor],
        residual: torch.Tensor,
        weight: torch.Tensor,
        workspace: SharpARWorkspace,
        *,
        mode: str = "auto",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del mode
        acc = torch.zeros(residual.shape, dtype=torch.float32, device=residual.device)
        for r, s in zip(routed_partials, shared_partials):
            acc += (r.float() + s.float()).to(torch.bfloat16).float()
        new_res = (acc + residual.float()).to(torch.bfloat16)
        x = new_res.double()
        inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + workspace.eps)
        return (x * inv_rms * weight.double()).to(torch.bfloat16), new_res

    def is_valid(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        workspace: SharpARWorkspace,
        *,
        mode: str = "auto",
    ) -> None:
        del mode
        if routed.shape != shared.shape or routed.shape != residual.shape:
            raise ValueError("routed, shared, and residual shapes must match")
        if routed.dim() != 2 or routed.shape[1] != _HIDDEN or weight.shape != (_HIDDEN,):
            raise ValueError(f"hidden width must equal {_HIDDEN}")
        if routed.shape[0] > workspace.max_rows:
            raise ValueError(
                f"rows {routed.shape[0]} exceeds workspace capacity {workspace.max_rows}"
            )


sharp_dual_allreduce_add_rmsnorm_op = SharpDualAllreduceAddRmsnorm()
