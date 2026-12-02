# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kept separate: differs from the M3.1 TP4 op in the C++ launch it calls (this ModelCore's TP8
# ``minimax_m3_sm107_tp8_swiglu_oai`` through its own ``ops/gemm/m3_dense_swiglu``, certified at 1..8 rows, where TP4
# calls the family ``m31_dense_swiglu``) and in when it falls back (other activation constants here; a compiled trace
# there: this deployment declines torch.compile at routing), so the two wrap different launches.
"""The dense MLP's SwiGLU-OAI activation at TP8, the kernel picked by rows: this target's C++ ``swiglu_oai`` launch
(PDL, early release) on the rows its cells certify, the family's ``silu_and_mul`` (its native row-grid op at the
SwiGLU-OAI constants) on every other step."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....kernels import m3_report
from ....ops.activation.m31_silu_and_mul import m31_silu_and_mul
from ..gemm.m3_dense_swiglu import ALPHA, BETA, LIMIT, m3_dense_swiglu

#: The most rows the C++ launch takes (its cells' widest); the family op runs beyond.
CPP_MAX_ROWS = max(cell.spec["rows"] for cell in m3_dense_swiglu.CELLS)
#: The engagement line of the C++ launch (the target's DENSE_SWIGLU_CPP_PATH).
CPP_PATH = "m3_dense_swiglu"

#: The dense MLP's intermediate per rank at TP8 (gate | up is 2 x 1536 wide).
_D = 1536


class M3DenseSwigluOai(OpWrapper):
    """``min(g, limit) * sigmoid(alpha * min(g, limit)) * (clamp(u, -limit, limit) + beta)`` of a bf16 [rows, 2d]
    gate | up tensor, rounded once to bf16.

    Up to ``CPP_MAX_ROWS`` rows at the dense layers' constants (limit 7, alpha 1.702, beta 1): the C++ launch
    (``m3_dense_swiglu``: PDL with an early release, so the down GEMV stages its weights during it; it declines a
    layout it does not take with None). Every other step, other constants and a declined operand: the family's
    ``m31_silu_and_mul`` with ``native_vec`` (at the SwiGLU-OAI constants the native row-grid op, else the Triton
    ``silu_and_mul``). All of them are bit for bit the Triton kernel."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="the C++ launch: one decode token", spec=dict(rows=1, d=_D)),
        Cell(why="the C++ launch's last row count (8 rows)", spec=dict(rows=8, d=_D)),
        Cell(why="the family op's first row count past the C++ launch", spec=dict(rows=9, d=_D)),
        Cell(
            why="the family op at eight DSpark verifies (64 rows, the widest decode step)",
            spec=dict(rows=64, d=_D),
        ),
    )

    note = """
    The C++ launch and the family op are both bit for bit the Triton kernel (their contracts); all compute in fp32 and
    round once, so they sit within one bf16 step of ``m31_silu_and_mul.reference`` (the band of that entry's test).
    ``use_pdl`` only says how the C++ kernel launches.
    """

    def __call__(
        self,
        gu: torch.Tensor,
        limit: Optional[float],
        alpha: Optional[float],
        beta: Optional[float],
        use_pdl: bool,
    ) -> torch.Tensor:
        rows = int(gu.shape[0])
        if rows > CPP_MAX_ROWS:
            m3_report.uncovered(CPP_PATH, f"{rows} rows, past its certified {CPP_MAX_ROWS}")
        elif (alpha, limit, beta) != (ALPHA, LIMIT, BETA):
            m3_report.uncovered(CPP_PATH, f"activation parameters {(alpha, limit, beta)}")
        else:
            act = m3_dense_swiglu(gu, limit, alpha, beta, use_pdl)
            if act is not None:
                m3_report.taken(CPP_PATH, rows, "dense swigluoai")
                return act
            m3_report.uncovered(CPP_PATH, "the gate_up layout")
        return m31_silu_and_mul(gu, limit, alpha, beta, native_vec=True)

    def reference(
        self,
        gu: torch.Tensor,
        limit: Optional[float],
        alpha: Optional[float],
        beta: Optional[float],
        use_pdl: bool,
    ) -> torch.Tensor:
        """``m31_silu_and_mul.reference`` (fp32, one rounding); ``use_pdl`` only says how the C++ kernel launches."""
        return m31_silu_and_mul.reference(gu, limit, alpha, beta, True)

    def is_valid(
        self,
        gu: torch.Tensor,
        limit: Optional[float],
        alpha: Optional[float],
        beta: Optional[float],
        use_pdl: bool,
    ) -> None:
        assert gu.dtype == torch.bfloat16 and gu.dim() == 2, "gu: bf16 [rows, 2d]"
        assert gu.stride(-1) == 1, "the gate/up halves are read from contiguous rows"


m3_dense_swiglu_oai = M3DenseSwigluOai()
