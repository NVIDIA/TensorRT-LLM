# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): same code as minimax_m3_nvfp4__sm_107__tp2/ops/comm/m3_boundary_allreduce_norm.py except
# CELLS (this target's generic boundaries: multicast up to 8 rows, worlds 4 and 8); not moved to the family because it
# calls this ModelCore's own multicast adapter (``..m3_mc_allreduce``: the TP8 copy of the kernel and its workspaces),
# which differs between the ModelCores.
"""This ModelCore's layer-boundary collective: the family's boundary op (``ops/comm/m3_boundary_allreduce_norm``)
over its own sm_107 TP8 multicast kernel (``ops/m3_mc_allreduce``: the 8 / 16 / 48-token workspaces) and the built-in
fused all-reduce.

    partial_r = bf16(x_r + x2_r)                     (x_r alone without a second addend)
    updated   = bf16(residual + sum_r partial_r)
    normed    = bf16(rmsnorm(updated) * norm_w)

The multicast kernel rounds the cross-rank sum to bf16 before the residual add; the family reference rounds once, and
the family test's bands (the built-in all-reduce entry's) hold both.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell

from ....ops.comm.m3_boundary_allreduce_norm import (
    BoundaryPlan,
    M3BoundaryAllreduceNormBase,
    builtin,
    declined,
    takes_multicast,
)
from .. import m3_mc_allreduce

__all__ = ["BoundaryPlan", "MC_ROWS", "m3_boundary_allreduce_norm"]

#: The decode buckets' first: the most rows this target's generic boundaries run on the multicast kernel (alone and
#: with the second addend); wider steps take the built-in all-reduce.
MC_ROWS = 8  # capacity: fixed: the multicast kernel's certified generic rows


class M3BoundaryAllreduceNormSm107Tp8(M3BoundaryAllreduceNormBase):
    """The sm_107 TP8 boundary: ``m3_mc_allreduce.m3_mc_allreduce_norm`` (this ModelCore's multicast adapter) up to the
    plan's rows (never in a compiled trace with ``traced_builtin``), raising if it declines the operands; otherwise
    ``x2`` added into ``x`` (in place) and the built-in fused all-reduce. Returns (normed, updated)."""

    ARCHS = frozenset({Arch.SM_107})

    # This target's generic boundaries (hidden 6144, eps 1e-6): multicast up to 8 rows, the built-in kernel above (the
    # second addend is not used by them; its cell pins the folded path of the interface). Certified on the TP8 group
    # (two trays) and on 4 ranks of one tray.
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"world {world}: {why}",
            spec=dict(world=world, m=m, x2=x2, mc_rows=MC_ROWS, mc_folded_rows=MC_ROWS),
        )
        for world in (4, 8)
        for why, m, x2 in (
            ("the multicast kernel: a one-token step on the generic layer", 1, False),
            ("the multicast kernel's last row count: a short prefill chunk (8 tokens)", 8, False),
            ("the multicast kernel with the second addend folded in (8 rows)", 8, True),
            (
                "the built-in all-reduce's first row count, past the multicast kernel's (9 rows)",
                9,
                False,
            ),
            (
                "the built-in all-reduce on a wide decode step: eight requests verifying 1 + 3",
                32,
                False,
            ),
            ("the built-in all-reduce on a prefill chunk", 2048, False),
        )
    )

    def __call__(
        self,
        x: torch.Tensor,
        x2: Optional[torch.Tensor],
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        plan: BoundaryPlan,
        pdl: bool,
    ):
        if takes_multicast(x.shape[0], x2 is not None, plan):
            fused = m3_mc_allreduce.m3_mc_allreduce_norm(
                x, residual.contiguous(), norm_w, plan.eps, plan.workspace, use_pdl=pdl, x2=x2
            )
            if fused is None:
                raise declined(m3_mc_allreduce, x, x2, residual, plan)
            return fused
        return builtin(x, x2, residual, norm_w, plan)


m3_boundary_allreduce_norm = M3BoundaryAllreduceNormSm107Tp8()
