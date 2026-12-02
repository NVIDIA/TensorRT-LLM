# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This ModelCore's layer-boundary collective: the family's boundary op (``ops/comm/m3_boundary_allreduce_norm``) over
its own TP8 multicast kernel (``kernels/m3_mc_allreduce``: the token bucket and the epilogue options by rows, the MXFP8
copy published to ``m3_prequant.SLOT``) and the built-in fused all-reduce.

The plan is fixed at load (``build_plan``): 32 multicast rows at the decode layer's boundaries (the multicast kernel's
certified rows, ``DECODE_MAX_TOKENS``), 8 at the generic layers' (``GENERIC_MC_AR_MAX_TOKENS``); a decline goes to the
family's miss report (``kernels/m3_report.missed``: raises under ``modeling_v2='require'``, else the built-in
all-reduce). This entry also reports every multicast call it makes (``m3_report.taken``, the engagement line
``MC_ALLREDUCE_PATH``).
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell

from ....kernels import m3_report
from ....ops.comm.m3_boundary_allreduce_norm import (
    BoundaryPlan,
    M3BoundaryAllreduceNormBase,
    builtin,
    on_declined,
    takes_multicast,
)
from ...kernels import m3_mc_allreduce

__all__ = ["BoundaryPlan", "MC_ALLREDUCE_PATH", "build_plan", "m3_boundary_allreduce_norm"]

#: The engagement-line path of the multicast boundary (modeling's MC_ALLREDUCE.path).
MC_ALLREDUCE_PATH = "mc_allreduce_norm"


def _missed(rows: int, reason: str) -> None:
    m3_report.missed(MC_ALLREDUCE_PATH, rows, reason)


def build_plan(mapping, hidden: int, allreduce, eps: float, mc_max_rows: int) -> BoundaryPlan:
    """The plan of one kind of boundary, made once at load, outside any CUDA-graph capture and at the same point on
    every TP rank (the multicast workspace is created collectively on first use). Raises when the workspace or its
    8-CTA call counters cannot be made (every rank raises: the creation is collective)."""
    workspace = m3_mc_allreduce.get_workspace(mapping, hidden) if mc_max_rows else None
    if mc_max_rows and (
        workspace is None or any(ws.flags_for(8) is None for ws in workspace.workspaces)
    ):
        raise RuntimeError(
            "the multicast all-reduce workspace of the layer boundaries could not be created at load"
        )
    return M3BoundaryAllreduceNormBase.build(
        mc_rows=mc_max_rows,
        mc_folded_rows=mc_max_rows,
        workspace=workspace,
        allreduce=allreduce,
        eps=eps,
        on_decline=_missed,
    )


class M3BoundaryAllreduceNormM31Tp8(M3BoundaryAllreduceNormBase):
    """``(normed, updated)`` of the family boundary. Up to the plan's multicast rows (and always with ``prepushed``,
    which only the decode layer's producers at most 8 rows arm) the multicast all-reduce + RMSNorm: one kernel that
    also adds ``x2`` and, with ``quant``, publishes the MXFP8 copy of ``normed`` to ``m3_prequant.SLOT`` for the next
    MXFP8 projection. ``prepushed`` 2: a producer already pushed ``x`` into the exchange. Past the bound: ``x.add_(x2)``
    (in place) and the built-in fused all-reduce; ``quant`` publishes nothing there (the next projection quantizes its
    bf16 input itself). A declined multicast call goes to the plan's miss policy, then the built-in all-reduce; a
    declined prepushed call raises (the pushed rows would be lost)."""

    ARCHS = frozenset({Arch.SM_107})

    # The shapes this ModelCore runs (hidden 6144, TP8; certified on 4 ranks of one tray and on the TP8 group over
    # two trays). ``mc_rows`` is the plan's bound: 32 at the decode layer, 8 at the generic layers.
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"world {world}: {why}",
            spec=dict(world=world, m=m, x2=x2, mc_rows=b, mc_folded_rows=b, quant=q, prepushed=p),
        )
        for world in (4, 8)
        for why, m, b, x2, q, p in (
            (
                "multicast: a one-request decode step's attention boundary (8-token bucket), x only",
                1, 32, False, False, 0,
            ),
            (
                "multicast: the attention boundary whose 8 rows the o_proj GEMV pushed (prepushed 2)",
                8, 32, False, False, 2,
            ),
            (
                "multicast: two DSpark verifies (16 rows, 16-token bucket) at the MoE boundary, shared + "
                "routed added in-kernel, MXFP8 copy for the next QKV",
                16, 32, True, True, 0,
            ),
            (
                "multicast: four DSpark verifies (32 rows, the decode bound, 48-token bucket), MXFP8 copy",
                32, 32, True, True, 0,
            ),
            (
                "multicast at the generic bound: an 8-row mixed step's MoE boundary, shared + routed",
                8, 8, True, False, 0,
            ),
            (
                "built-in: five DSpark verifies (40 rows, the wide decode plan) at the MoE boundary, x2 added first",
                40, 32, True, True, 0,
            ),
            ("built-in: eight DSpark verifies (64 rows, the decode step bound), x only", 64, 32, False, False, 0),
            (
                "built-in past the generic bound: a 9-row mixed step's MoE boundary, shared + routed",
                9, 8, True, False, 0,
            ),
            ("built-in: a prefill chunk (2048 rows), x only", 2048, 8, False, False, 0),
        )
    )  # fmt: skip

    def __call__(
        self,
        x: torch.Tensor,
        x2: Optional[torch.Tensor],
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        plan: BoundaryPlan,
        pdl: bool,
        quant: bool = False,
        prepushed: int = 0,
    ):
        rows = x.shape[0]
        if prepushed or takes_multicast(rows, x2 is not None, plan):
            fused = m3_mc_allreduce.m3_mc_allreduce_norm(
                x,
                residual.contiguous(),
                norm_w,
                plan.eps,
                plan.workspace,
                use_pdl=pdl,
                x2=x2,
                quant=quant,
                prepushed=prepushed,
            )
            if fused is not None:
                m3_report.taken(
                    MC_ALLREDUCE_PATH,
                    rows,
                    (f"prepushed {prepushed}" if prepushed else "x + x2" if x2 is not None else "x")
                    + (", MXFP8 copy" if quant else ""),
                )
                return fused
            on_declined(m3_mc_allreduce, x, x2, residual, plan, prepushed)
        return builtin(x, x2, residual, norm_w, plan)

    def is_valid(
        self,
        x: torch.Tensor,
        x2: Optional[torch.Tensor],
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        plan: BoundaryPlan,
        pdl: bool,
        quant: bool = False,
        prepushed: int = 0,
    ) -> None:
        super().is_valid(x, x2, residual, norm_w, plan, pdl, quant=quant, prepushed=prepushed)
        # Pushed rows live in one bucket's exchange: a producer armed for another bucket pushed into slots this call
        # never polls, and the call waits forever.
        assert not prepushed or x.shape[0] <= 8, "producers push only into the 8-token bucket"


m3_boundary_allreduce_norm = M3BoundaryAllreduceNormM31Tp8()
