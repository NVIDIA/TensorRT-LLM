# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): same code as minimax_m3_nvfp4__sm_107__tp8/ops/comm/m3_boundary_allreduce_norm.py except
# CELLS (this target's boundaries: multicast up to 48 rows, world 2); not moved to the family because it calls this
# ModelCore's own multicast adapter (``..m3_mc_allreduce``: the TP2 build of the kernel and its workspaces), which
# differs between the ModelCores.
"""This ModelCore's layer-boundary collective: the family's boundary op (``ops/comm/m3_boundary_allreduce_norm``)
over its own sm_107 tp2 multicast kernel (``minimax_m3_sm107_tp2_mc_allreduce_norm``, reached through
``ops/m3_mc_allreduce``) and the built-in fused all-reduce."""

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


class M3BoundaryAllreduceNormSm107Tp2(M3BoundaryAllreduceNormBase):
    """The sm_107 tp2 boundary: ``m3_mc_allreduce.m3_mc_allreduce_norm`` (this ModelCore's multicast adapter: the
    8 / 16 / 48-token workspaces, bitwise the stock all-reduce + fused residual RMSNorm) up to the plan's rows on an
    eager step, the built-in fused all-reduce above and in a compiled trace (``traced_builtin``). Returns (normed,
    updated)."""

    ARCHS = frozenset({Arch.SM_107})

    # The tp2 boundary (hidden 6144, 2 ranks, eps 1e-6): multicast up to 48 rows with or without the second addend
    # (MC_AR_MAX_TOKENS / MC_AR_FOLDED_MAX_TOKENS), the built-in kernel above.
    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=f"world 2: {why}", spec=dict(world=2, m=m, x2=x2, mc_rows=48, mc_folded_rows=48))
        for why, m, x2 in (
            ("one decode row, multicast", 1, False),
            ("the 8-token bucket's last row", 8, False),
            (
                "shared + routed folded into the multicast kernel at 24 rows (the 9..32-row MoE)",
                24,
                True,
            ),
            ("the multicast kernel's last row", 48, False),
            ("the built-in kernel's first row", 49, False),
            ("a 64-row generation step on the built-in kernel", 64, False),
            ("a prefill chunk on the built-in kernel", 2048, False),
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


m3_boundary_allreduce_norm = M3BoundaryAllreduceNormSm107Tp2()
