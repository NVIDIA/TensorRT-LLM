# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layer boundary of a tensor-parallel MiniMax-M3 decoder as one collective op: the all-reduce of the rank's
partial (and its second addend), the residual add and the next RMSNorm.

    partial_r = bf16(x_r + x2_r)                     (x_r alone without a second addend)
    updated   = bf16(residual + sum_r partial_r)
    normed    = bf16(rmsnorm(updated) * norm_w)

Two kernels compute it; the op picks one by the call's rows against a boundary the ModelCore fixes at load
(``build``): the low-latency multicast all-reduce + RMSNorm up to ``mc_rows`` rows (``mc_folded_rows`` with the second
addend folded into the kernel), the runtime's fused all-reduce + residual + RMSNorm (``AllReduce`` with
``RESIDUAL_RMS_NORM``) above: at the MNNVL strategy up to ``mnnvl_rows`` rows when the plan names an MNNVL
communicator (the M3.1 tp4 prefill boundaries), else the plan's own communicator. With ``traced_builtin`` a compiled
trace takes the built-in kernel at every row count, so the trace neither specializes nor guards on the row bound.

The multicast kernel differs by ModelCore (its build and its workspace module): each entry is a subclass whose
``__call__`` names its kernel. This file holds the sm_103 entry (the family's multicast adapter ``ops/m3_mc_allreduce``,
used by the sm_103 tp4 and tp8 ModelCores); a ModelCore with its own multicast kernel subclasses
``M3BoundaryAllreduceNormBase`` in its own ``ops/comm/`` with the same ``__call__`` signature (plus the keyword options
its kernel takes: ``quant``, ``capture``, ``prepushed``) and the helpers below. The entries: sm_103 (here), M3 sm_107
tp2 and tp8, M3.1 sm_107 tp2, tp4 and tp8; one multi-rank test drives every entry's cells
(``tests/.../minimax_m3/ops/comm/test_modeling_v2_m3_boundary_allreduce_norm.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import torch

from tensorrt_llm._torch.distributed import AllReduceFusionOp, AllReduceParams
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.utils import is_torch_compiling

from .. import m3_mc_allreduce


@dataclass(frozen=True)
class BoundaryPlan:
    """What a ModelCore fixes at load for its boundary collective (``M3BoundaryAllreduceNormBase.build``).

    ``workspace``: the multicast workspaces the ModelCore built at load (``McBuckets``); ``allreduce``: the built-in
    communicator it built. The plan holds references to the ModelCore's state; the op keeps none.
    """

    mc_rows: int
    mc_folded_rows: int
    workspace: Any
    allreduce: Any
    eps: float
    traced_builtin: bool
    #: A second built-in communicator at the MNNVL strategy and the rows up to which it serves (0: none): the M3.1 tp4
    #: prefill boundaries take it up to PREFILL-MNNVL's 8192 rows.
    mnnvl_allreduce: Any = None
    mnnvl_rows: int = 0
    #: The rows up to which the multicast kernel runs its one-shot 8-CTA cluster form (the M3.1 tp4 adapter's
    #: ``oneshot_cluster``); 0 where the entry's kernel has no such form.
    cluster_rows: int = 0
    #: What a multicast decline does: None raises ``BoundaryDeclined``; a callable (the ModelCore's miss policy, which
    #: raises under ``modeling_v2='require'``) is told ``(rows, reason)`` and the call takes the built-in all-reduce.
    #: Rows a producer already pushed always raise (no other collective reduces them).
    on_decline: Optional[Callable[[int, str], None]] = None


class BoundaryDeclined(RuntimeError):
    """The multicast kernel declined operands the plan routes to it (the same on every rank: shapes and layouts)."""


def takes_multicast(rows: int, folded: bool, plan: BoundaryPlan) -> bool:
    """Whether a call of ``rows`` rows (``folded``: with a second addend) runs the multicast kernel under ``plan``."""
    if plan.traced_builtin and is_torch_compiling():
        return False
    return rows <= (plan.mc_folded_rows if folded else plan.mc_rows)


def builtin(x: torch.Tensor, x2: Optional[torch.Tensor], residual, norm_w, plan: BoundaryPlan):
    """The built-in fused all-reduce + residual + RMSNorm (at the MNNVL strategy up to ``plan.mnnvl_rows`` rows); a
    second addend is added into ``x`` first (in place)."""
    if x2 is not None:
        x = x.add_(x2)
    # A plan without MNNVL rows compares no row count here (a compiled trace neither guards nor specializes on it).
    comm = (
        plan.mnnvl_allreduce
        if plan.mnnvl_rows and x.shape[0] <= plan.mnnvl_rows
        else plan.allreduce
    )
    return comm(
        x,
        all_reduce_params=AllReduceParams(
            fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
            residual=residual,
            norm_weight=norm_w,
            eps=plan.eps,
            trigger_completion_at_end=False,
        ),
    )


def declined(adapter, x, x2, residual, plan: BoundaryPlan) -> BoundaryDeclined:
    return BoundaryDeclined(
        "the multicast all-reduce + RMSNorm declined a call the boundary routes to it: "
        + adapter.decline_reason(x, residual, plan.workspace, x2=x2)
    )


def on_declined(adapter, x, x2, residual, plan: BoundaryPlan, prepushed: int = 0) -> None:
    """A multicast decline under ``plan``'s policy: raise (no policy, or pushed rows), else report it to the policy;
    the caller then takes the built-in all-reduce."""
    if plan.on_decline is None or prepushed:
        raise declined(adapter, x, x2, residual, plan)
    plan.on_decline(x.shape[0], adapter.decline_reason(x, residual, plan.workspace, x2=x2))


class M3BoundaryAllreduceNormBase(OpWrapper):
    """The boundary collective's contract: ``build``, ``reference`` and ``is_valid``; subclasses add the kernel."""

    note = """
    `reference` sums every rank's partial in fp32 in rank order, adds the residual and rounds once, then normalizes in
    fp32 and rounds once. The multicast kernels round the residual sum once (sm_103) or round the cross-rank sum
    first, as the built-in all-reduce may (sm_107); the norm's statistic is a tree of fp32 partial sums. The test's
    bands are the built-in all-reduce entry's (`m3_allreduce`): the residual sum within 2.5 bf16 ulps at its operands'
    magnitude, the normed rows within 2 ulps of the norm of the op's own residual sum.
    """

    @staticmethod
    def build(
        *,
        mc_rows: int,
        mc_folded_rows: int,
        workspace: Any,
        allreduce: Any,
        eps: float,
        traced_builtin: bool = False,
        mnnvl_allreduce: Any = None,
        mnnvl_rows: int = 0,
        cluster_rows: int = 0,
        on_decline: Optional[Callable[[int, str], None]] = None,
    ) -> BoundaryPlan:
        """The plan a ModelCore builds once at load. The multicast rows must fit the workspace's widest bucket and its
        exchange the communicator's group, or the call would poll another group's slots; MNNVL rows need the MNNVL
        communicator."""
        widest = 0 if workspace is None else max(ws.max_tokens for ws in workspace.workspaces)
        if max(mc_rows, mc_folded_rows) > widest:
            raise ValueError(
                f"the multicast all-reduce is planned up to {max(mc_rows, mc_folded_rows)} rows, its workspace holds "
                f"{widest}"
            )
        if (
            workspace is not None
            and workspace.workspaces[0].world_size != allreduce.mapping.tp_size
        ):
            raise ValueError(
                f"the multicast workspace spans {workspace.workspaces[0].world_size} ranks, the all-reduce "
                f"{allreduce.mapping.tp_size}"
            )
        if mnnvl_rows and mnnvl_allreduce is None:
            raise ValueError(
                f"the plan routes up to {mnnvl_rows} rows to an MNNVL all-reduce it does not have"
            )
        return BoundaryPlan(
            mc_rows=int(mc_rows),
            mc_folded_rows=int(mc_folded_rows),
            workspace=workspace,
            allreduce=allreduce,
            eps=float(eps),
            traced_builtin=bool(traced_builtin),
            mnnvl_allreduce=mnnvl_allreduce,
            mnnvl_rows=int(mnnvl_rows),
            cluster_rows=int(cluster_rows),
            on_decline=on_decline,
        )

    def reference(
        self,
        xs: Sequence[torch.Tensor],
        x2s: Optional[Sequence[torch.Tensor]],
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        plan: BoundaryPlan,
        pdl: bool,
        quant: bool = False,
        capture: Optional[tuple] = None,
        prepushed: int = 0,
    ):
        """The boundary the group computes. The documented collective exception: every rank's ``x`` (and ``x2``) in
        rank order, not the calling rank's (with ``prepushed`` the rows the producers pushed). Each rank's partial is
        ``bf16(x + x2)`` (``x`` alone without ``x2``), as both kernels form it. ``pdl`` changes only launch overlap;
        ``quant`` (the normed rows' MXFP8 copy, a function of the op's own normed rows), ``capture`` (the Eagle3
        capture norm, certified by the multicast kernel's own matrix) and ``prepushed`` (how the rows reach the
        exchange) do not change the result: ignored."""
        total = torch.zeros(xs[0].shape, dtype=torch.float32, device=xs[0].device)
        for r, x in enumerate(xs):
            partial = x if x2s is None else (x.float() + x2s[r].float()).to(x.dtype)
            total = total + partial.float()
        updated = (total + residual.float()).to(xs[0].dtype)
        h = updated.float()
        normed = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + plan.eps) * norm_w.float()
        return normed.to(xs[0].dtype), updated

    def is_valid(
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
    ) -> None:
        """Inputs either kernel takes and answers wrongly. Shapes and layouts the multicast kernel declines raise
        ``BoundaryDeclined`` on every rank alike, so they are not repeated here."""
        h = x.shape[-1]
        # Both kernels read the norm weight as H packed elements: a strided view, or one of another width, is read
        # as other memory.
        assert norm_w.is_contiguous() and norm_w.numel() == h, (
            f"norm_w must be {h} contiguous elements, got {tuple(norm_w.shape)} contiguous={norm_w.is_contiguous()}"
        )
        # The built-in kernel adds the residual row by row as packed [rows, H]; another shape is broadcast or read past.
        assert residual.shape == x.shape, (
            f"residual {tuple(residual.shape)} must match x {tuple(x.shape)}"
        )
        # The second addend is added into x element by element (in place on the built-in path, in the kernel on the
        # multicast path): another shape broadcasts.
        assert x2 is None or x2.shape == x.shape, (
            f"x2 {tuple(x2.shape)} must match x {tuple(x.shape)}"
        )
        # Rows a producer pushed into the multicast exchange and then routed past the multicast bound are left there:
        # the built-in all-reduce does not read them, and the bucket's next multicast call would sum them in.
        assert not prepushed or x.shape[0] <= (
            plan.mc_folded_rows if x2 is not None else plan.mc_rows
        ), (
            f"{x.shape[0]} pushed rows take the built-in all-reduce (multicast bound "
            f"{plan.mc_folded_rows if x2 is not None else plan.mc_rows})"
        )


class M3BoundaryAllreduceNormSm103(M3BoundaryAllreduceNormBase):
    """The sm_103 boundary: ``m3_mc_allreduce.m3_mc_allreduce_norm`` (the family's multicast adapter over
    ``m3_mc_allreduce_norm_sm103``: bucket and epilogue options by rows, the 8 / 16 / 48-token workspaces) up to the
    plan's rows, the built-in fused all-reduce above. Returns (normed, updated)."""

    ARCHS = frozenset({Arch.SM_103})

    # The sm_103 tp4 / tp8 boundary (hidden 6144, eps 1e-6): multicast up to 8 rows, 48 with the second addend
    # (MC_AR_MAX_TOKENS, m3_mc_allreduce.MAX_TOKENS of both ModelCores). Each side of both boundaries, and the
    # built-in kernel's prefill and decode widths. ``world`` names the group the cell is certified on.
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"world {world}: {why}",
            spec=dict(world=world, m=m, x2=x2, mc_rows=8, mc_folded_rows=48),
        )
        for world in (4, 8)
        for why, m, x2 in (
            ("one decode row, multicast", 1, False),
            ("the multicast kernel's last row without a second addend", 8, False),
            ("the built-in kernel's first row without a second addend", 9, False),
            ("shared + routed folded into the multicast kernel, 13 rows", 13, True),
            ("the multicast kernel's last folded row", 48, True),
            ("the built-in kernel's first row with the second addend added in place", 49, True),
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


m3_boundary_allreduce_norm_sm103 = M3BoundaryAllreduceNormSm103()
