# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kept separate: the family m3_draft_boundary_allreduce_norm (sm_107 tp2 / tp4) computes the same boundary with a
# built-in all-reduce path past its multicast rows; this one runs this ModelCore's TP8 multicast kernel only (every
# fused-loop boundary here has at most 8 rows), with the carveout option the final-norm boundary drops.
"""A boundary of the Eagle3 drafter layer in the fused draft loop, over the TP8 group, as one collective op: the
all-reduce of the rank's projection output, the residual add and the next RMSNorm at the drafter's (in-tree) rounding.

    reduced = bf16(sum_r x_r)                          (ranks summed in fp32, rank order: the in-tree BF16 all-reduce)
    s       = residual + reduced                       (fp32)
    updated = bf16(s)
    normed  = bf16(rmsnorm(s) * norm_w)                (the unrounded sum, as FlashInfer's fused add + RMSNorm)

The kernel is this target's multicast all-reduce + RMSNorm (``ops/m3_mc_allreduce``, the TP8 build) with the drafter
rounding (epilogue option 16) on the 8-token bucket of the workspace the ModelCore built at load: every boundary of the
fused draft loop has at most 8 rows (its passes run 1..2 requests: 4 rows each on pass 0, one on the later passes).
``pushed``: the projection before it already pushed its rows into the exchange (prepushed 2), so the kernel reads
the pushed words instead of ``x``; ``carveout`` False drops the max-smem carveout (the down -> final-norm boundary,
right before the draft step). The adapter picks the bucket's epilogue options by rows (every option bit-identical).

The interface follows the generic boundary collective's (``ops/comm/m3_boundary_allreduce_norm``): a plan the
ModelCore builds at load and a ``reference`` over every rank's input.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....ops.comm.reference import boundary
from .. import m3_mc_allreduce as _mc

#: The most rows a drafter boundary takes: the multicast kernel's drafter rounding runs on its 8-token bucket only.
MAX_ROWS = 8  # capacity: fixed: the drafter rounding's bucket

#: The drafter's hidden size (replicated on every rank).
_H = 6144


@dataclass(frozen=True)
class DraftBoundaryPlan:
    """What the ModelCore fixes at load for the drafter boundaries: ``workspace``, the multicast workspaces it built
    (``McBuckets``; the drafter's hidden size is the target's, so they are the decode boundaries' own), and the
    drafter's RMSNorm ``eps``. The plan holds references to the ModelCore's state; the op keeps none."""

    workspace: Any
    eps: float


class DraftBoundaryDeclined(RuntimeError):
    """The multicast kernel declined a drafter boundary's operands (the same on every rank: shapes and layouts)."""


class M3DraftBoundaryAllreduceNormSm107Tp8(OpWrapper):
    """``(normed, updated)`` of a fused-draft-loop boundary (see the module docstring), on the multicast kernel with
    the drafter rounding; raises ``DraftBoundaryDeclined`` if the kernel declines the operands."""

    ARCHS = frozenset({Arch.SM_107})

    # Both boundaries of every draft pass of the TP8 fused loop (hidden 6144, the drafter's eps): pass 0 of one /
    # two requests (4 / 8 rows) and the later passes (1 / 2 rows); the post-attention boundary keeps the carveout, the
    # final-norm one drops it.
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"{why} at {m} rows, {'post-attention (carveout)' if carveout else 'final norm (no carveout)'}",
            spec=dict(m=m, hidden=_H, carveout=carveout, pushed=False),
        )
        for why, m in (
            ("a later pass of one request", 1),
            ("a later pass of two requests", 2),
            ("pass 0 of one request", 4),
            ("pass 0 of two requests", 8),
        )
        for carveout in (True, False)
    )

    note = """
    A collective: `reference` takes every rank's `x` in rank order and computes the drafter's stock boundary once
    (`ops/comm/reference.boundary` with `drafter=True`: the BF16 all-reduce, then the fp32 residual add whose
    unrounded sum is normalized); each rank compares its outputs. The updated residual is held bit for bit, the norm
    within one bf16 step on a tiny fraction of elements (the kernel's RMS statistic is an fp32 tree). The pushed mode
    reads the words a split-K projection pushed (the same words the kernel would push itself); its producer's push is
    certified with that producer (`spec/test_modeling_v2_m3_lowm_splitk.py`), so the cells run unpushed. Certified on
    the TP8 group (8 ranks over two trays, MPI) and on 2 / 4 ranks of one tray.
    """

    @staticmethod
    def build(*, workspace: Any, eps: float) -> DraftBoundaryPlan:
        """The plan the ModelCore builds once at load. The workspace must have the 8-token bucket the drafter rounding
        runs on."""
        if workspace is None or not any(ws.max_tokens == MAX_ROWS for ws in workspace.workspaces):
            raise ValueError(
                f"the drafter boundary needs the multicast workspace's {MAX_ROWS}-token bucket"
            )
        return DraftBoundaryPlan(workspace=workspace, eps=float(eps))

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        plan: DraftBoundaryPlan,
        pdl: bool,
        carveout: bool,
        pushed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused = _mc.m3_mc_allreduce_norm(
            x.contiguous(),
            residual.contiguous(),
            norm_w,
            plan.eps,
            plan.workspace,
            use_pdl=pdl,
            drafter_norm=True,
            carveout=carveout,
            prepushed=2 if pushed else 0,
        )
        if fused is None:
            raise DraftBoundaryDeclined(
                "the multicast all-reduce + RMSNorm declined a drafter boundary: "
                + _mc.decline_reason(x, residual, plan.workspace)
            )
        return fused

    def reference(
        self,
        xs: Sequence[torch.Tensor],
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        plan: DraftBoundaryPlan,
        pdl: bool,
        carveout: bool,
        pushed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The boundary the group computes, from every rank's ``x`` in rank order (a collective's reference takes the
        group's inputs). ``pdl``, ``carveout`` and ``pushed`` change only the launch and where the rows are read."""
        return boundary(list(xs), residual, norm_w, plan.eps, quant=False, drafter=True)

    def is_valid(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        plan: DraftBoundaryPlan,
        pdl: bool,
        carveout: bool,
        pushed: bool,
    ) -> None:
        """Inputs the kernel takes and answers wrongly; operands it declines raise on every rank alike."""
        h = x.shape[-1]
        # The kernel reads the norm weight as H packed elements: a strided view, or another width, is other memory.
        assert norm_w.is_contiguous() and norm_w.numel() == h, (
            f"norm_w must be {h} contiguous elements, got {tuple(norm_w.shape)} contiguous={norm_w.is_contiguous()}"
        )
        # The residual is added row by row as packed [rows, H].
        assert residual.shape == x.shape, (
            f"residual {tuple(residual.shape)} must match x {tuple(x.shape)}"
        )
        # Past the 8-token bucket the adapter would pick a wider bucket, which has no drafter rounding (it declines).
        assert x.shape[0] <= MAX_ROWS, (
            f"{x.shape[0]} rows: the drafter boundary takes at most {MAX_ROWS}"
        )


m3_draft_boundary_allreduce_norm = M3DraftBoundaryAllreduceNormSm107Tp8()
