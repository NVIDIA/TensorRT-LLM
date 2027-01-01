# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused TP4 dual-addend SHARP/Lamport all-reduce with residual add and RMSNorm."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._ml4_sharp_allreduce import (
    SharpARWorkspace as SharpARWorkspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._ml4_sharp_allreduce import (
    build_sharp_ar_workspace as build_sharp_ar_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._ml4_sharp_allreduce import (
    run_sharp_dual_allreduce_add_rmsnorm,
)

_HIDDEN = 6144
_ML4_SHARP = dict(world_size=4, hidden=_HIDDEN, eps=1e-5, max_rows=8192)


class SharpDualAllreduceAddRmsnorm(OpWrapper):
    """Fuse ``(routed + shared) -> TP4 AllReduce -> residual add -> RMSNorm``."""

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode SHARP crossover at 32 tokens (Lamport dual-addend path)",
            spec=dict(**_ML4_SHARP, rows=32),
        ),
        Cell(
            why="decode verify batch at 64 tokens (Lamport dual-addend path)",
            spec=dict(**_ML4_SHARP, rows=64),
        ),
        Cell(
            why="prefill chunk at 512 tokens (single-tile 2-shot SHARP path)",
            spec=dict(**_ML4_SHARP, rows=512),
        ),
        Cell(
            why="prefill chunk at 2048 tokens (full-tile 2-shot SHARP path)",
            spec=dict(**_ML4_SHARP, rows=2048),
        ),
        Cell(
            why="max supported prefill chunk at 8192 tokens (4-tile 2-shot SHARP path)",
            spec=dict(**_ML4_SHARP, rows=8192),
        ),
    )

    def __call__(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        workspace: SharpARWorkspace,
    ) -> torch.Tensor:
        return run_sharp_dual_allreduce_add_rmsnorm(
            workspace, routed, shared, residual, weight, out
        )

    def is_valid(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        workspace: SharpARWorkspace,
    ) -> bool:
        if workspace is None or workspace.world != 4:
            return False
        for t in (routed, shared, residual, weight, out):
            if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dtype != torch.bfloat16:
                return False
            if not t.is_contiguous():
                return False
        if routed.dim() != 2 or routed.shape[1] != _HIDDEN:
            return False
        if (
            shared.shape != routed.shape
            or residual.shape != routed.shape
            or out.shape != routed.shape
        ):
            return False
        if weight.shape != (_HIDDEN,):
            return False
        return 0 <= routed.shape[0] <= workspace.max_rows

    def reference(
        self,
        routed: Sequence[torch.Tensor] | torch.Tensor,
        shared: Sequence[torch.Tensor] | torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor | None = None,
        workspace: SharpARWorkspace | None = None,
        *,
        eps: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del out
        routed_list = (routed,) if isinstance(routed, torch.Tensor) else tuple(routed)
        shared_list = (shared,) if isinstance(shared, torch.Tensor) else tuple(shared)
        if len(routed_list) != len(shared_list):
            raise ValueError("routed and shared must have the same number of ranks")
        acc = torch.zeros(residual.shape, dtype=torch.float32, device=residual.device)
        for r_part, s_part in zip(routed_list, shared_list):
            acc += (r_part.float() + s_part.float()).to(torch.bfloat16).float()
        new_residual = (acc + residual.float()).to(torch.bfloat16)
        x = new_residual.double()
        norm_eps = workspace.eps if eps is None and workspace is not None else (eps or 1e-5)
        inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm_eps)
        norm = (x * inv_rms * weight.double()).to(torch.bfloat16)
        return norm, new_residual


sharp_dual_allreduce_add_rmsnorm = SharpDualAllreduceAddRmsnorm()
