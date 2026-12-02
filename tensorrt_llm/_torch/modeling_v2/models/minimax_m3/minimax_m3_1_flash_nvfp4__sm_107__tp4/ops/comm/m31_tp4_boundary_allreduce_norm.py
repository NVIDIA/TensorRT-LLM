# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layer boundary of the M3.1 tp4 ModelCore: the family's boundary op (``ops/comm/m3_boundary_allreduce_norm``)
over this ModelCore's own multicast kernel (``kernels/m3_mc_allreduce``: the one-shot 8-CTA cluster form up to the
plan's ``cluster_rows``, the row kernel above, the 8 / 16 / 48-token buckets) and the built-in fused all-reduce.

Up to the plan's multicast rows: the multicast all-reduce + (second addend) + RMSNorm; with ``quant`` it also
publishes the normed rows' MXFP8 copy for the next projection, with ``capture`` it writes the Eagle3 capture norm;
``prepushed`` 2 reduces rows a producer already pushed into the bucket's exchange, set A: the o_proj / dense down
GEMV, the MoE engine, the hoisted block. A multicast decline raises: every rank builds the same operands, so a decline
is a wiring error, not a step to fall back on, and pushed rows have no other collective. Above it, the built-in fused
all-reduce: the MNNVL strategy up to the plan's ``mnnvl_rows``, else the AUTO one. The plans are the ModelCore's,
fixed at load: the decode boundaries' (the multicast kernel's 48 rows, no MNNVL rows) and the prefill boundaries' (no
multicast, PREFILL-MNNVL's 8192 rows).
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
from ...kernels import m3_mc_allreduce


def _decode(why: str, m: int, **spec) -> Cell:
    """A decode boundary's cell: the multicast bound 48, the cluster form up to 8 rows, no MNNVL rows."""
    return Cell(
        why=f"world 4: {why}",
        spec=dict(world=4, m=m, mc_rows=48, mc_folded_rows=48, cluster_rows=8, **spec),
    )


def _prefill(why: str, m: int, **spec) -> Cell:
    """A prefill boundary's cell: no multicast, MNNVL up to 8192 rows (PREFILL-MNNVL)."""
    return Cell(
        why=f"world 4: {why}",
        spec=dict(world=4, m=m, mc_rows=0, mc_folded_rows=0, mnnvl_rows=8192, **spec),
    )


class M31Tp4BoundaryAllreduceNorm(M3BoundaryAllreduceNormBase):
    """``(normed, updated)`` of the family boundary; ``x`` is consumed (the built-in path adds ``x2`` into it in
    place)."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS = (
        _decode("1-request decode: the one-shot 8-CTA cluster form of the multicast kernel", 1),
        _decode(
            "8-row decode MoE boundary: the cluster form's last rows, with the next QKV's MXFP8 copy",
            8,
            quant=True,
        ),
        _decode(
            "8 rows a producer already pushed (prepushed 2: the MoE engine), with the next QKV's MXFP8 copy",
            8,
            prepushed=2,
            quant=True,
        ),
        _decode(
            "16-row decode: the row kernel in the 16-token bucket, shared + routed folded in (x2)",
            16,
            x2=True,
        ),
        _decode(
            "48-row decode: the multicast kernel's last rows (48-token bucket), x2 and the MXFP8 copy",
            48,
            x2=True,
            quant=True,
        ),
        _decode(
            "49-row decode (VR-BANDS): the first row past the multicast, the AUTO all-reduce, x2 added first",
            49,
            x2=True,
        ),
        _decode("64-row decode: the widest decode step, AUTO", 64),
        _prefill(
            "an 8-row prefill: below the multicast's rows a prefill boundary still takes MNNVL", 8
        ),
        _prefill("a 2048-row prefill chunk: MNNVL", 2048),
    )

    note = """
    The multicast kernel is bitwise to the updated residual of the stock rounding points (the ranks' partials summed in
    fp32 in rank order and rounded, the residual added and rounded again) and within one bf16 step of the normed rows
    (its RMS statistic is a tree of fp32 partial sums); the built-in strategies may round the cross-rank sum before
    the residual add: the test's bands are the family all-reduce matrix's. The capture norm is certified by the
    multicast kernel's own matrix, not by these cells.

    Not certified: a prefill boundary above the plan's ``mnnvl_rows`` (8192 rows), the AUTO all-reduce. In the 4-rank
    harness an 8256-row call disagreed with `reference` (updated residual off by 130869 bf16 ulps on an MNNVL workspace
    grown inside the call, 1023 ulps on one sized for 8256 rows up front); the cause is not established (the harness,
    or the engine's MNNVL two-shot at that size, which the AUTO all-reduce tries first). No served configuration of
    this ModelCore reaches it (max_num_tokens 8192 in the accuracy and kernel-sequence configurations): it needs an
    engine-level check of MNNVL above 8192 rows.
    """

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
        rows = x.shape[0]
        if takes_multicast(rows, x2 is not None, plan):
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
                oneshot_cluster=rows <= plan.cluster_rows,
                carveout=True,
                capture=capture,
            )
            if fused is None:
                raise declined(m3_mc_allreduce, x, x2, residual, plan)
            return fused
        return builtin(x, x2, residual, norm_w, plan)


m31_tp4_boundary_allreduce_norm = M31Tp4BoundaryAllreduceNorm()
