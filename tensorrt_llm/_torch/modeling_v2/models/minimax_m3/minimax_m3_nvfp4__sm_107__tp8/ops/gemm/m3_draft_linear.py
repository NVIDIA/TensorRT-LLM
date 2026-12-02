# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kept separate: the same product as the family m3_draft_linear (the sm_107 tp2 / tp4 drafters') and the sm_103 tp8
# ModelCore's m3_draft_linear, but not the same op: this one calls this ModelCore's m3_draft_lowm on the (N, K, rows)
# plan its worker builds at load and pushes only on split-K calls (``pushes`` tells the boundary); the family op takes
# the tp2 / tp4 DraftLinearTable and returns whether it pushed, the sm_103 tp8 copy has no push.
"""One BF16 linear of the TP8 Eagle3 drafter, ``x @ weight^T``, on the kernel its shape takes.

Two kernels compute it; the op picks one per call by the projection's (N, K), the call's rows and the activation's
layout against a plan the ModelCore builds at load (``DraftLinearPlan``, modeling's ``M3Eagle3Draft.prebuild_linears``):
FlashInfer's fixed-tactic low-M kernels (``m3_draft_lowm``: direct SIMT ``d``, or this target's copy of the split-K
tensor-core kernel ``s``) on the (N, K, rows) the plan lists -- the rows its tactic table certifies, each compiled
before warmup -- and the in-tree cuBLAS GEMM (``m3_bf16_linear``) on every other call (more rows, an uncovered
projection, a strided activation).

A split-K call can also push its rows into a drafter boundary all-reduce's exchange (``push``: the boundary bucket's
multicast words, flags, rank, world and bucket tokens, built at load); ``pushes`` says whether a call with that target
does, so the boundary that follows runs prepushed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_bf16_linear import m3_bf16_linear

from .m3_draft_lowm import m3_draft_lowm


@dataclass(frozen=True)
class DraftLinearPlan:
    """What the ModelCore fixes at load for the drafter's linears: ``lowm`` maps every (N, K, rows) whose low-M kernel
    was compiled before warmup to its (kind, tactic); ``pdl`` is the launch attribute, read once at load."""

    lowm: Mapping[Tuple[int, int, int], Tuple[str, tuple]]
    pdl: bool


def _lowm(
    x: torch.Tensor, weight: torch.Tensor, plan: DraftLinearPlan
) -> Optional[Tuple[str, tuple]]:
    """The low-M (kind, tactic) of this call, or None for cuBLAS. The low-M kernels read ``x`` as a packed [M, K]
    matrix (the first pass's fc may read a column window of the captured states: cuBLAS takes strides)."""
    if x.dim() != 2 or not x.is_contiguous():
        return None
    n, k = weight.shape
    return plan.lowm.get((n, k, int(x.shape[0])))


class M3DraftLinear(OpWrapper):
    """``out`` [M, N] BF16 = ``x`` [M, K] BF16 @ ``weight`` [N, K]^T BF16 with FP32 accumulation, rounded once:
    the low-M kernel the plan lists for (N, K, M), else cuBLAS. ``push`` (optional): the split-K kernel also writes the
    rows into a drafter boundary all-reduce's exchange (``pushes`` tells the caller whether it did)."""

    ARCHS = frozenset({Arch.SM_107})

    # The TP8 drafter's projections at the rows its steps run: the fused draft loop's pass 0 at one request (4 rows) and
    # its later passes (1 row) on the low-M kernels; two requests (8 / 2 rows), the first pass's fc over the verify rows
    # and the in-tree draft loop's wider steps on cuBLAS. ``lowm`` names the path the plan gives the cell.
    CELLS: tuple[Cell, ...] = (
        Cell(why="qkv at 1 row: low-M direct", spec=dict(nk=(1280, 12288), m=1, lowm="d")),
        Cell(why="qkv at 4 rows: low-M direct", spec=dict(nk=(1280, 12288), m=4, lowm="d")),
        Cell(
            why="qkv at 8 rows (two requests' pass 0): cuBLAS",
            spec=dict(nk=(1280, 12288), m=8, lowm=None),
        ),
        Cell(why="o_proj at 1 row: low-M split-K", spec=dict(nk=(6144, 1024), m=1, lowm="s")),
        Cell(why="o_proj at 4 rows: low-M split-K", spec=dict(nk=(6144, 1024), m=4, lowm="s")),
        Cell(
            why="o_proj at 2 rows (two requests' later pass): cuBLAS",
            spec=dict(nk=(6144, 1024), m=2, lowm=None),
        ),
        Cell(why="gate_up at 1 row: low-M direct", spec=dict(nk=(4608, 6144), m=1, lowm="d")),
        Cell(why="gate_up at 4 rows: low-M direct", spec=dict(nk=(4608, 6144), m=4, lowm="d")),
        Cell(why="down at 1 row: low-M split-K", spec=dict(nk=(6144, 2304), m=1, lowm="s")),
        Cell(why="down at 4 rows: low-M split-K", spec=dict(nk=(6144, 2304), m=4, lowm="s")),
        Cell(why="down at 8 rows: cuBLAS", spec=dict(nk=(6144, 2304), m=8, lowm=None)),
        Cell(
            why="fc over the 4 verify rows of one request: cuBLAS",
            spec=dict(nk=(6144, 18432), m=4, lowm=None),
        ),
        Cell(
            why="o_proj at 4 rows over a strided activation: cuBLAS",
            spec=dict(nk=(6144, 1024), m=4, lowm=None, strided=True),
        ),
    )

    note = """
    Both kernels multiply the same BF16 operands with FP32 accumulation and round once; they differ only in the
    summation order, held to the fp64 reference within the `m3_draft_lowm` / `m3_bf16_linear` band. The push is
    certified with the split-K copy (`spec/test_modeling_v2_m3_lowm_splitk.py`) and the drafter boundary all-reduce
    (`comm/test_modeling_v2_m3_draft_boundary_allreduce_norm.py`); the cells run without it.
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        plan: DraftLinearPlan,
        push: Optional[tuple] = None,
    ) -> torch.Tensor:
        lowm = _lowm(x, weight, plan)
        if lowm is None:
            return m3_bf16_linear(x, weight)
        kind, tactic = lowm
        out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
        return m3_draft_lowm(
            x, weight, out, kind, tactic, plan.pdl, True, push if kind == "s" else None
        )

    @staticmethod
    def pushes(
        x: torch.Tensor, weight: torch.Tensor, plan: DraftLinearPlan, push: Optional[tuple]
    ) -> bool:
        """Whether ``__call__`` with these arguments pushes its rows (a split-K low-M call given a push target)."""
        lowm = _lowm(x, weight, plan)
        return push is not None and lowm is not None and lowm[0] == "s"

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        plan: DraftLinearPlan,
        push: Optional[tuple] = None,
    ) -> torch.Tensor:
        """bf16(x @ weight^T) summed in fp64 and rounded once; ``plan`` and ``push`` choose only the kernel."""
        return (x.double() @ weight.double().t()).to(torch.bfloat16)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        plan: DraftLinearPlan,
        push: Optional[tuple] = None,
    ) -> None:
        # The low-M kernels index the weight densely as [N, K]; cuBLAS takes strides, but both are given the packed
        # checkpoint shard.
        assert weight.dim() == 2 and weight.is_contiguous() and weight.dtype == torch.bfloat16, (
            "weight must be a contiguous BF16 [N, K] matrix"
        )
        assert x.dtype == torch.bfloat16 and x.shape[-1] == weight.shape[1], (
            "x must be BF16 [M, K] of the weight's K"
        )
        # A push target given to a call the plan routes to a kernel that does not push would leave the boundary waiting
        # for rows nobody writes: the caller asks ``pushes`` and runs the boundary prepushed only then.
        lowm = _lowm(x, weight, plan)
        if lowm is not None:
            m3_draft_lowm.is_valid(
                x,
                weight,
                torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device),
                lowm[0],
                lowm[1],
                plan.pdl,
                True,
                push if lowm[0] == "s" else None,
            )


m3_draft_linear = M3DraftLinear()
