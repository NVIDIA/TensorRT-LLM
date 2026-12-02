# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kept separate: the same product as the sm_107 tp8 and sm_103 tp8 ModelCores' own m3_draft_linear (low-M kernel at the
# shapes a table fixes at load, cuBLAS otherwise), but not the same op: this one runs the sm_107 tp2 / tp4 drafters'
# low-M entry and push-capable tactics through their DraftLinearTable and returns whether it pushed; the sm_107 tp8
# copy takes a (N, K, rows) plan and pushes on split-K only, the sm_103 tp8 copy has a constant table and no push.
# Merging them is one load-time plan for three Eagle3 workers, not a parameter.
"""A BF16 projection of the MiniMax-M3 Eagle3 drafter (fc, qkv, o_proj, gate_up, down; not the head).

    out = bf16(x @ w^T)        x [M, K] BF16, w [N, K] BF16, FP32 accumulation, one rounding

Two kernels compute it; the op picks one by the call's shape against a table the ModelCore fixes at load
(``DraftLinearTable``): FlashInfer's fixed-tactic low-M kernels (the ModelCore's ``M3DraftLowM`` entry: the direct
SIMT kernel or the split-K tensor-core kernel at the tactic of its (N, K) table) at the ((N, K), M) the ModelCore
certified and compiled before warmup, on a contiguous activation; cuBLAS (``m3_bf16_linear``) on every other call (more
rows than the table holds, or the first pass's fc on a column window of the captured hidden states, which cuBLAS reads
in place).

The o_proj and down projection of the fused draft loop can also push their rows into the drafter boundary all-reduce's
exchange (``push``: the boundary's plan, ``ops/comm/m3_draft_boundary_allreduce_norm``): a low-M launch of a kind the
table says can push (``DraftLinearTable.pushes``), at rows the boundary's multicast form takes, writes the boundary's
canonical exchange words besides ``out``; the boundary then runs prepushed. The op returns whether it pushed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, FrozenSet, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .m3_bf16_linear import m3_bf16_linear

NK = Tuple[int, int]


@dataclass(frozen=True)
class DraftLinearTable:
    """What a ModelCore fixes at load for its drafter projections (``M3Eagle3Draft.prebuild_linears``).

    ``lowm``: the ModelCore's low-M GEMM entry (``ops/gemm/m3_draft_lowm.M3DraftLowM``); ``tactic_for(n, k, m)``: its
    (kind, tactic); ``keys``: the ((N, K), M) the ModelCore certified and compiled before warmup; ``pushes(kind,
    tactic)``: whether that launch carries the boundary push epilogue; ``pdl``: the launch's PDL attribute.
    """

    lowm: Any
    tactic_for: Callable[[int, int, int], Optional[Tuple[str, tuple]]]
    keys: FrozenSet[Tuple[NK, int]]
    pushes: Callable[[str, tuple], bool]
    pdl: bool


# The TP2 / TP4 drafter shards (hidden 6144, 48 query and 8 KV heads of 128, intermediate 18432) and the replicated fc
# over three captured layers: qkv [(48 + 2 x 8) x 128 / tp, 2 x 6144], o_proj [6144, 48 x 128 / tp], gate_up
# [2 x 18432 / tp, 6144], down [6144, 18432 / tp], fc [6144, 3 x 6144].
_SHAPES = {
    2: {"qkv": (4608, 12288), "o": (6144, 4096), "gu": (18432, 6144), "dn": (6144, 9216)},
    4: {"qkv": (2304, 12288), "o": (6144, 2048), "gu": (9216, 6144), "dn": (6144, 4608)},
}
_FC = (6144, 18432)


def _cells(tp: int, lowm_rows: Tuple[Tuple[str, int], ...]) -> Tuple[Cell, ...]:
    shapes = dict(_SHAPES[tp], fc=_FC)
    low = tuple(
        Cell(
            why=f"tp{tp} {name} at {m} rows: the low-M kernel",
            spec=dict(tp=tp, nk=shapes[name], m=m, strided=False),
        )
        for name, m in lowm_rows
    )
    return low + (
        Cell(
            why=f"tp{tp} qkv at 32 rows (8 requests x 4 verify rows): past the low-M table, cuBLAS",
            spec=dict(tp=tp, nk=shapes["qkv"], m=32, strided=False),
        ),
        Cell(
            why=f"tp{tp} down at 8 rows (a later pass of 8 requests): past the low-M table, cuBLAS",
            spec=dict(tp=tp, nk=shapes["dn"], m=8, strided=False),
        ),
        Cell(
            why=f"tp{tp} fc at 4 rows on a column window of the captured states (row stride 4 x 6144): cuBLAS",
            spec=dict(tp=tp, nk=_FC, m=4, strided=True),
        ),
    )


class M3DraftLinear(OpWrapper):
    """``x @ w^T`` of a drafter projection: the low-M kernel at the table's shapes, cuBLAS otherwise (module
    docstring). Returns (out [M, N] BF16, whether the rows were pushed into ``push``'s exchange)."""

    ARCHS = frozenset({Arch.SM_107})

    # Every row count the ModelCores' DRAFT_LOWM tables certify (TP4: 1 and 4 rows on qkv, o_proj, gate_up and down,
    # 1 on the fc; TP2: the same but gate_up at 1 row only), and the cuBLAS side: rows past the table and a strided fc.
    CELLS_BY_TP = {
        2: _cells(
            2,
            (
                ("qkv", 1),
                ("qkv", 4),
                ("o", 1),
                ("o", 4),
                ("gu", 1),
                ("dn", 1),
                ("dn", 4),
                ("fc", 1),
            ),
        ),
        4: _cells(
            4,
            (
                ("qkv", 1),
                ("qkv", 4),
                ("o", 1),
                ("o", 4),
                ("gu", 1),
                ("gu", 4),
                ("dn", 1),
                ("dn", 4),
                ("fc", 1),
            ),
        ),
    }
    CELLS: tuple[Cell, ...] = tuple(cell for cells in CELLS_BY_TP.values() for cell in cells)

    note = """
    Both kernels multiply the same BF16 operands with FP32 accumulation and round once; they differ in summation
    order only. `reference` sums in fp64 and rounds once; the test's band is the low-M entry's (two units of the row
    scale per element, 0.1 ulp RMS). The push epilogue writes the exchange words of `out` (the push-words tests of the
    ModelCores hold it); it does not change `out`.
    """

    def __call__(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        table: DraftLinearTable,
        push: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, bool]:
        m = x.shape[0]
        n, k = w.shape
        if ((n, k), m) not in table.keys or not x.is_contiguous():
            return m3_bf16_linear(x, w), False
        kind, tactic = table.tactic_for(n, k, m)
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        ar = None
        if push is not None and m <= push.mc_rows and table.pushes(kind, tactic):
            ar = push.push_target
        table.lowm(x, w, out, kind, tactic, table.pdl, True, ar)
        return out, ar is not None

    def reference(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        table: DraftLinearTable,
        push: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, bool]:
        """bf16(x @ w^T) summed in fp64 and rounded once; ``table`` and ``push`` only choose the kernel and whether it
        also writes the exchange (the second item is False: the reference pushes nothing)."""
        return (x.double() @ w.double().t()).to(torch.bfloat16), False

    def is_valid(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        table: DraftLinearTable,
        push: Optional[Any] = None,
    ) -> None:
        """Both kernels take BF16 operands only (another dtype is read as BF16 bits by the low-M kernels); the low-M
        kernels index ``w`` densely."""
        assert x.dim() == 2 and x.dtype == torch.bfloat16, "x must be a BF16 [M, K] matrix"
        assert w.dim() == 2 and w.dtype == torch.bfloat16 and w.is_contiguous(), (
            "w must be a contiguous BF16 [N, K] matrix"
        )
        assert x.shape[1] == w.shape[1], f"x has {x.shape[1]} columns, w {w.shape[1]}"


m3_draft_linear = M3DraftLinear()
