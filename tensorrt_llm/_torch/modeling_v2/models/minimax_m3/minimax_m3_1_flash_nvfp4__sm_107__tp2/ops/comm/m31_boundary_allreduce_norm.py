# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode layer boundary of the M3.1 tp2 ModelCore: the family's boundary op
(``ops/comm/m3_boundary_allreduce_norm``) over this ModelCore's own multicast kernel (``kernels/m3_mc_allreduce``: its
8 / 16 / 48-row workspaces and its epilogue-option table) and the built-in fused all-reduce.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell

from ....ops.comm.m3_boundary_allreduce_norm import (
    BoundaryPlan,
    M3BoundaryAllreduceNormBase,
    builtin,
    on_declined,
    takes_multicast,
)
from ...kernels import m3_mc_allreduce


def _cell(why: str, m: int, **spec) -> Cell:
    """A decode boundary's cell at the plan's bound (48 rows, this target's ``DECODE_MAX_TOKENS``)."""
    return Cell(
        why=f"world 2: {why}", spec=dict(world=2, m=m, mc_rows=48, mc_folded_rows=48, **spec)
    )


class M31BoundaryAllReduceNorm(M3BoundaryAllreduceNormBase):
    """``updated = residual + sum_ranks(x)``, ``normed = rmsnorm(updated) * norm_w``; returns ``(normed, updated,
    capture_written)``.

    Up to the plan's multicast rows the multicast all-reduce + RMSNorm kernel over the plan's workspace (the
    ``McBuckets`` built at load): ``quant`` also publishes the normed rows' MXFP8 copy to ``m3_prequant.SLOT`` for the
    next MXFP8 projection, ``capture`` = (out, fc_norm weight, eps) also writes the Eagle3 capture norm (then
    ``capture_written``), ``prepushed`` = 2 reduces rows a producer already pushed into the bucket's exchange (set A).
    Above the bound, and where the multicast kernel declines the operands, the built-in fused all-reduce (the plan's
    AUTO communicator). A decline (never on a served step: the workspaces are built at load and the operands are the
    layer's own) goes to the plan's miss policy first (raise under modeling_v2='require', else log once); with
    ``prepushed`` it raises (the pushed rows cannot be reduced by another collective).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        _cell("multicast, one row: the 8-row bucket's first", 1),
        _cell("multicast, eight rows: the 8-row bucket's last", 8),
        _cell("multicast, nine rows: the 16-row bucket", 9),
        _cell("multicast, 48 rows: the bound, the 48-row bucket's last", 48),
        _cell(
            "multicast with the next QKV's MXFP8 copy (an MoE boundary of a 2-request DSpark verify)",
            16,
            quant=True,
        ),
        _cell(
            "multicast over rows a producer pushed (the o_proj / dense down GEMV, the MoE engine)",
            8,
            prepushed=2,
        ),
        _cell("built-in all-reduce, 49 rows: the first past the bound", 49),
        _cell("built-in all-reduce, 448 rows: the widest decode-kernel step", 448),
        _cell(
            "the multicast kernel declines (no workspace): the miss policy, then the built-in all-reduce",
            8,
            declined=True,
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        x2: Optional[torch.Tensor],
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        plan: BoundaryPlan,
        pdl: bool,
        quant: bool = False,
        capture: Optional[tuple] = None,
        prepushed: int = 0,
    ):
        if takes_multicast(x.shape[0], x2 is not None, plan):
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
                carveout=True,
                capture=capture,
            )
            if fused is not None:
                return fused[0], fused[1], capture is not None
            on_declined(m3_mc_allreduce, x, x2, residual, plan, prepushed)
        normed, updated = builtin(x, x2, residual, norm_w, plan)
        return normed, updated, False


m31_boundary_allreduce_norm = M31BoundaryAllReduceNorm()
