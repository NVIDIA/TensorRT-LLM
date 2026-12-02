# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dense MLP's SwiGLU-OAI activation of the MiniMax-M3 sm_107 TP2, TP4 and TP8 targets, the kernel picked by rows:
the C++ ``swiglu_oai`` launch of the target's TP width (PDL, early release) on the rows its cells certify, the Triton
``silu_and_mul`` on every other step. Each target binds its TP width once at load
(``functools.partial(m3_dense_swiglu_oai, tp_size=...)``)."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.utils import is_torch_compiling

from ..gemm.m3_dense_swiglu import m3_dense_swiglu
from .m3_silu_and_mul import m3_silu_and_mul

#: The dense MLP's intermediate per rank at each TP width this op is certified at (its gate_up output is 2 x this wide).
_D_BY_TP = {2: 6144, 4: 3072, 8: 1536}
#: The most rows the C++ launch takes at each width (that width's ``m3_dense_swiglu`` cells' widest); the Triton kernel
#: runs beyond.
CPP_MAX_ROWS = {
    tp: max(cell.spec["rows"] for cell in m3_dense_swiglu.CELLS_BY_TP[tp]) for tp in _D_BY_TP
}


def _cells(tp: int) -> tuple[Cell, ...]:
    d = _D_BY_TP[tp]
    return (
        Cell(why=f"TP{tp}: the C++ launch, one decode token", spec=dict(tp=tp, rows=1, d=d)),
        Cell(
            why=f"TP{tp}: the C++ launch's last row count, two requests verifying 1 + 3 rows",
            spec=dict(tp=tp, rows=8, d=d),
        ),
        Cell(
            why=f"TP{tp}: the Triton kernel's first row count past the C++ launch",
            spec=dict(tp=tp, rows=9, d=d),
        ),
        Cell(
            why=f"TP{tp}: the Triton kernel at eight requests verifying 1 + 3 rows",
            spec=dict(tp=tp, rows=32, d=d),
        ),
    )


class M3DenseSwigluOai(OpWrapper):
    """``min(g, limit) * sigmoid(alpha * min(g, limit)) * (clamp(u, -limit, limit) + beta)`` of a bf16 [rows, 2d]
    gate | up tensor, rounded once to bf16. Up to ``CPP_MAX_ROWS[tp_size]`` rows (eager or on a CUDA graph) the C++
    launch (``m3_dense_swiglu`` at ``tp_size``: PDL with an early release, so the down GEMV stages its weights during
    it; it hard-codes limit 7, alpha 1.702, beta 1 and declines anything else); every other step, a compiled trace and
    a declined operand the Triton ``m3_silu_and_mul``. The two are bit-identical.

    ``tp_size`` (2, 4 or 8) is fixed per target at load (each binds it with ``functools.partial``): it names the C++
    registration (``minimax_m3_sm107_tp{2,4,8}_swiglu_oai``) and picks ``CPP_MAX_ROWS[tp_size]``. Each cell names the
    width it was driven at (``spec["tp"]``).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = _cells(2) + _cells(4) + _cells(8)

    note = """
    The C++ launch is bit for bit the Triton kernel (``m3_dense_swiglu``'s contract); both compute in fp32 and round
    once, so they sit within one bf16 step of ``m3_silu_and_mul.reference`` (the band of that entry's test).
    """

    def __call__(
        self,
        gu: torch.Tensor,
        limit: Optional[float],
        alpha: Optional[float],
        beta: Optional[float],
        use_pdl: bool,
        tp_size: int,
    ) -> torch.Tensor:
        if not is_torch_compiling() and gu.shape[0] <= CPP_MAX_ROWS[tp_size]:
            act = m3_dense_swiglu(gu, limit, alpha, beta, use_pdl, tp_size=tp_size)
            if act is not None:
                return act
        return m3_silu_and_mul(gu, limit, alpha, beta)

    def reference(
        self,
        gu: torch.Tensor,
        limit: Optional[float],
        alpha: Optional[float],
        beta: Optional[float],
        use_pdl: bool,
        tp_size: int,
    ) -> torch.Tensor:
        """``m3_silu_and_mul.reference`` (fp32, one rounding); ``use_pdl`` and ``tp_size`` only say which C++ launch
        runs and how."""
        return m3_silu_and_mul.reference(gu, limit, alpha, beta)

    def is_valid(
        self,
        gu: torch.Tensor,
        limit: Optional[float],
        alpha: Optional[float],
        beta: Optional[float],
        use_pdl: bool,
        tp_size: int,
    ) -> None:
        assert gu.dtype == torch.bfloat16 and gu.dim() == 2, "gu: bf16 [rows, 2d]"
        assert gu.stride(-1) == 1, "the gate/up halves are read from contiguous rows"


m3_dense_swiglu_oai = M3DenseSwigluOai()
