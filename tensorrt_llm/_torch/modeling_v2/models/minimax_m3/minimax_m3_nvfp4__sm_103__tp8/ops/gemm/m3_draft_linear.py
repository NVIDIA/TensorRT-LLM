# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kept separate: the same product as the family m3_draft_linear (sm_107 tp2 / tp4) and the sm_107 tp8 ModelCore's
# m3_draft_linear, but not the same op: this one calls this ModelCore's own sm_103 m3_draft_lowm with its constant
# tactic table and has no boundary push; the sm_107 copies take a load-time table or plan and push into the drafter
# boundary all-reduce.
"""A BF16 linear of the TP8 Eagle3 drafter (fc, QKV, o_proj, gate_up, down): FlashInfer's fixed-tactic low-M kernel
on the rows its tactic table serves, else the BF16 GEMM."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .m3_bf16_linear import m3_bf16_linear
from .m3_draft_lowm import _NAMES, TACTICS, m3_draft_lowm, tactic_for

__all__ = ["m3_draft_linear"]


def _cells() -> tuple:
    """Per drafter linear: the first and the last row of its low-M table (the table's first and last tactic), and
    the first row past it (the BF16 GEMM); the fc also at 32 rows (the in-tree first pass of 8 requests x 4 verify
    rows) and at a strided window (the BF16 GEMM reads it in place)."""
    cells = []
    for (n, k), table in TACTICS.items():
        last = table[-1][0]
        for m in sorted({1, last}):
            kind = tactic_for(n, k, m)[0]
            cells.append(
                Cell(
                    why=f"{_NAMES[(n, k)]}, {m} row(s): the low-M {kind} kernel",
                    spec=dict(n=n, k=k, m=m, strided=False),
                )
            )
        cells.append(
            Cell(
                why=f"{_NAMES[(n, k)]}, {last + 1} rows: past the table, the BF16 GEMM",
                spec=dict(n=n, k=k, m=last + 1, strided=False),
            )
        )
    cells.append(
        Cell(
            why="fc, 32 rows (8 requests' verify rows): the BF16 GEMM",
            spec=dict(n=6144, k=18432, m=32, strided=False),
        )
    )
    cells.append(
        Cell(
            why="o_proj, 2 rows of a column window: the BF16 GEMM",
            spec=dict(n=6144, k=1024, m=2, strided=True),
        )
    )
    return tuple(cells)


class M3DraftLinear(OpWrapper):
    """``[M, N]`` BF16 = ``x`` [M, K] (BF16) @ ``weight`` [N, K]^T (BF16), FP32 accumulation, one BF16 rounding.

    A dense 2-D ``x`` whose rows the weight's (N, K) table serves (``m3_draft_lowm.tactic_for``: the TP8 drafter's
    shards, 1 to 2 / 3 / 8 rows) runs that row count's FlashInfer low-M kernel (``m3_draft_lowm``; every served call
    is compiled at load, ``modeling._prebuild_draft_lowm``); any other ``x`` (more rows, another shape, a strided
    view the low-M kernels would read as packed) runs the BF16 GEMM (``m3_bf16_linear``: cuBLAS). The table is a
    constant of the ModelCore.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = _cells()

    note = """
    Both paths multiply the same BF16 operands (exact products in fp32) and round once to BF16; they differ from the
    reference (fp64 sum) only by the fp32 summation order, far below half a BF16 ulp.
    """

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, use_pdl: bool) -> torch.Tensor:
        n, k = weight.shape
        m = x.shape[0]
        served = tactic_for(n, k, m) if x.dim() == 2 and x.is_contiguous() else None
        if served is None:
            return m3_bf16_linear(x, weight)
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        return m3_draft_lowm(x, weight, out, served[0], served[1], use_pdl)

    def reference(self, x: torch.Tensor, weight: torch.Tensor, use_pdl: bool) -> torch.Tensor:
        """bf16(x @ weight^T) summed in fp64 and rounded once; ``use_pdl`` only sets a launch attribute."""
        return (x.double() @ weight.double().t()).to(torch.bfloat16)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, use_pdl: bool) -> None:
        # The low-M kernels take BF16 operands only and read the weight densely.
        assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16, (x.dtype, weight.dtype)
        assert weight.dim() == 2 and weight.is_contiguous(), (
            "weight must be a contiguous [N, K] matrix"
        )
        assert x.shape[-1] == weight.shape[1], (x.shape, weight.shape)


m3_draft_linear = M3DraftLinear()
