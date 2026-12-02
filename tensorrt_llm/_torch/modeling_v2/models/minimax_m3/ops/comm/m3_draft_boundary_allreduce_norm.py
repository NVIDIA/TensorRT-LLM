# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kept separate: the sm_107 tp8 ModelCore's m3_draft_boundary_allreduce_norm computes the same boundary, but only on
# its multicast kernel (at most 8 rows, the carveout option, an error when the kernel declines); this one serves the
# sm_107 tp2 / tp4 drafters, takes the multicast form up to the plan's mc_rows and the built-in all-reduce + FlashInfer
# add + RMSNorm above, through the ModelCore's adapter passed in the plan.
"""A layer boundary of the MiniMax-M3 Eagle3 drafter's fused draft loop as one collective op: the all-reduce of the
rank's projection output, the residual add and the next RMSNorm, at the drafter's stock rounding.

    h       = bf16(sum_r x_r)                    the plain all-reduce, BF16 out
    s       = fp32(h) + fp32(residual)
    updated = bf16(s)
    normed  = bf16(rmsnorm(s) * norm_w)          the norm of the unrounded FP32 sum (FlashInfer fused_add_rmsnorm)

Two kernels compute it; the op picks one by the call's rows against a boundary the ModelCore fixes at load
(``DraftBoundaryPlan``): up to ``mc_rows`` rows the ModelCore's multicast all-reduce + residual + RMSNorm in its
drafter form (the row kernel with opts bit 16: FlashInfer's reduction order on the unrounded FP32 sum, so bitwise the
stock path), fed by the projection's push when ``pushed`` (prepushed 2); above them the stock path itself, the
built-in all-reduce (``m3_allreduce``) and then FlashInfer's fused add + RMSNorm. The multicast kernel is the
ModelCore's (``plan.multicast``, its ``ops/m3_mc_allreduce.m3_mc_allreduce_norm``): an argument, as the built-in
communicator is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)

from .m3_allreduce import m3_allreduce

# The drafter form runs on the multicast workspace's 8-token bucket only (the adapters decline it elsewhere).
DRAFTER_BUCKET = 8  # capacity: fixed: the drafter form's bucket


@dataclass(frozen=True)
class DraftBoundaryPlan:
    """What a ModelCore fixes at load for its drafter boundary (``M3DraftBoundaryAllreduceNorm.build``).

    ``workspace``: the multicast workspaces the ModelCore built at load (``McBuckets``); ``push_target``: the 8-token
    bucket's exchange as the projections' push epilogue takes it (multicast words, flags, rank, world, max tokens);
    ``multicast``: the ModelCore's multicast adapter; ``allreduce``: the drafter's built-in communicator. The plan holds
    references to the ModelCore's state; the op keeps none.
    """

    mc_rows: int
    workspace: Any
    push_target: Optional[tuple]
    multicast: Callable[..., Any]
    allreduce: Any
    eps: float
    pdl: bool


class DraftBoundaryDeclined(RuntimeError):
    """The multicast kernel declined operands the plan routes to it (the same on every rank: shapes and layouts)."""


class M3DraftBoundaryAllreduceNorm(OpWrapper):
    """The drafter boundary (module docstring). Returns (normed, updated)."""

    ARCHS = frozenset({Arch.SM_107})

    # The sm_107 TP2 / TP4 drafter boundaries (hidden 6144, the drafter config's eps): the multicast drafter form
    # up to 8 rows (DRAFT_MC_AR), the stock path above (a first pass of 3 to 8 requests, 12 to 32 rows). ``world``
    # names the group the cell is certified on.
    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=f"world {world}: {why}", spec=dict(world=world, m=m, mc_rows=8))
        for world in (2, 4)
        for why, m in (
            ("one draft row (a later pass of one request), multicast", 1),
            ("the first pass of one request (4 rows), multicast", 4),
            ("the multicast form's last row (a later pass of 8 requests)", 8),
            ("the built-in path's first row (a first pass of 3 requests, 12 rows)", 12),
            ("the widest fused first pass (8 requests, 32 rows), built-in", 32),
        )
    )

    note = """
    `reference` sums every rank's rows in fp32 in rank order and rounds once (the all-reduce's BF16 output), adds the
    residual in fp32 and normalizes that unrounded sum. The multicast drafter form and the built-in all-reduce sum the
    ranks in their own order; the ModelCore's rank matrix holds both paths bit for bit to the stock path under every
    all-reduce strategy.
    """

    @staticmethod
    def build(
        *,
        mc_rows: int,
        workspace: Any,
        multicast: Callable[..., Any],
        allreduce: Any,
        eps: float,
        pdl: bool,
    ) -> DraftBoundaryPlan:
        """The plan a ModelCore builds once at load, on every rank (``workspace`` was created collectively). The
        multicast rows must fit the drafter form's 8-token bucket, whose flags must exist."""
        push_target = None
        if mc_rows:
            if mc_rows > DRAFTER_BUCKET:
                raise ValueError(
                    f"the drafter boundary is planned up to {mc_rows} rows, its bucket holds {DRAFTER_BUCKET}"
                )
            bucket = workspace.for_tokens(mc_rows)
            flags = None if bucket is None else bucket.flags_for(8)
            if bucket is None or bucket.max_tokens != DRAFTER_BUCKET or flags is None:
                raise ValueError("the multicast workspace has no 8-token bucket with its flags")
            if bucket.world_size != allreduce.mapping.tp_size:
                raise ValueError(
                    f"the multicast workspace spans {bucket.world_size} ranks, the all-reduce "
                    f"{allreduce.mapping.tp_size}"
                )
            push_target = (
                bucket.mc.data_ptr(),
                flags.data_ptr(),
                bucket.rank,
                bucket.world_size,
                bucket.max_tokens,
            )
        return DraftBoundaryPlan(
            mc_rows=int(mc_rows),
            workspace=workspace,
            push_target=push_target,
            multicast=multicast,
            allreduce=allreduce,
            eps=float(eps),
            pdl=bool(pdl),
        )

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        plan: DraftBoundaryPlan,
        pushed: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.shape[0] <= plan.mc_rows:
            out = plan.multicast(
                x.contiguous(),
                residual.contiguous(),
                norm_w,
                plan.eps,
                plan.workspace,
                use_pdl=plan.pdl,
                drafter_norm=True,
                prepushed=2 if pushed else 0,
            )
            if out is None:
                raise DraftBoundaryDeclined(
                    f"the multicast drafter boundary declined {tuple(x.shape)} rows the plan routes to it"
                )
            return out
        return flashinfer_fused_add_rmsnorm(
            m3_allreduce(x, plan.allreduce, None), residual, norm_w, plan.eps
        )

    def reference(
        self,
        xs: Sequence[torch.Tensor],
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        plan: DraftBoundaryPlan,
        pushed: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The boundary the group computes. The documented collective exception: every rank's ``x`` in rank order,
        not the calling rank's. ``pushed`` only says where the multicast form reads the rows from; ignored."""
        total = torch.zeros(xs[0].shape, dtype=torch.float32, device=xs[0].device)
        for x in xs:
            total = total + x.float()
        h = total.to(xs[0].dtype)
        s = h.float() + residual.float()
        normed = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + plan.eps) * norm_w.float()
        return normed.to(xs[0].dtype), s.to(xs[0].dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        plan: DraftBoundaryPlan,
        pushed: bool = False,
    ) -> None:
        """Inputs either kernel takes and answers wrongly."""
        # Both kernels read the norm weight as H packed elements and add the residual row by row as packed [rows, H].
        assert norm_w.is_contiguous() and norm_w.numel() == x.shape[-1], (
            "norm_w must be H contiguous elements"
        )
        assert residual.shape == x.shape, (
            f"residual {tuple(residual.shape)} must match x {tuple(x.shape)}"
        )
        # A push fills the multicast form's exchange; the built-in path never reads it, so pushed rows past the
        # multicast rows would be reduced from x instead (the projection pushes only where the plan takes them).
        assert not pushed or x.shape[0] <= plan.mc_rows, (
            "pushed rows past the multicast form's rows"
        )


m3_draft_boundary_allreduce_norm = M3DraftBoundaryAllreduceNorm()
