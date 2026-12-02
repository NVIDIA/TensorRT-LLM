# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dense MLP's SwiGLU-OAI activation at TP4, the kernel picked by rows: this target's C++ ``swiglu_oai`` launch
(PDL, early release) on the rows its TP4 cells certify, the family's ``silu_and_mul`` (its native row-grid op at the
SwiGLU-OAI constants) on every other step."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.utils import is_torch_compiling

from ....kernels import m3_report
from ....ops.activation.m31_silu_and_mul import m31_silu_and_mul
from ....ops.gemm.m31_dense_swiglu import m3_dense_swiglu

#: The most rows the C++ launch takes here (its TP4 cells' widest); the family op runs beyond.
CPP_MAX_ROWS = max(cell.spec["rows"] for cell in m3_dense_swiglu.CELLS_BY_TP[4])
#: The engagement line of the C++ launch (the target's DENSE_SWIGLU_CPP_PATH).
CPP_PATH = "m3_dense_swiglu"

#: The dense MLP's intermediate per rank at TP4 (gate | up is 2 x 3072 wide).
_D = 3072


class M3DenseSwigluOai(OpWrapper):
    """``min(g, limit) * sigmoid(alpha * min(g, limit)) * (clamp(u, -limit, limit) + beta)`` of a bf16 [rows, 2d]
    gate | up tensor, rounded once to bf16.

    Up to ``CPP_MAX_ROWS`` rows (eager or on a CUDA graph, not under torch.compile): the C++ launch
    (``m3_dense_swiglu``: PDL with an early release, so the down GEMV stages its weights during it; it hard-codes limit
    7, alpha 1.702, beta 1 and declines anything else, or a layout it does not take, with None). Every other step, a
    compiled trace and a declined operand: the family's ``m31_silu_and_mul`` with ``native_vec`` (at the SwiGLU-OAI
    constants the native row-grid op, else the Triton ``silu_and_mul``). All of them are bit for bit the Triton
    kernel."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="the C++ launch: one decode token", spec=dict(rows=1, d=_D)),
        Cell(
            why="the C++ launch's last row count: one DSpark K7 verify (1 request x 8 rows)",
            spec=dict(rows=8, d=_D),
        ),
        Cell(why="the family op's first row count past the C++ launch", spec=dict(rows=9, d=_D)),
        Cell(
            why="the family op at eight DSpark K7 verifies (64 rows, the widest decode step)",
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
        if not is_torch_compiling():
            if rows > CPP_MAX_ROWS:
                m3_report.uncovered(
                    CPP_PATH,
                    f"the dense swigluoai op: {rows} rows, past its certified {CPP_MAX_ROWS}",
                )
            else:
                act = m3_dense_swiglu(gu, limit, alpha, beta, use_pdl)
                if act is not None:
                    m3_report.taken(CPP_PATH, rows)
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
