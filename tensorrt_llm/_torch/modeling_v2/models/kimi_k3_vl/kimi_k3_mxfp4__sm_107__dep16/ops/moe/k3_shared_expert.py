# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 decode shared expert (``kernels/moe/shared_expert.py``): the gate/up GEMM with SiTU and the down GEMM,
each a persistent CuTe DSL GEMM on a capped grid."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.moe import shared_expert as _shared

HIDDEN = _shared.HIDDEN
INTER = _shared.INTER
#: Rows up to which the CuTe DSL shared expert runs, and its CTA cap.
MAX_ROWS = 32
CTAS = 128


def situ_reference(
    g: torch.Tensor, u: torch.Tensor, gate_cap: float, linear_cap: float
) -> torch.Tensor:
    """``gate_cap * tanh(g / gate_cap) * sigmoid(g) * linear_cap * tanh(u / linear_cap)`` in FP32."""
    g, u = g.float(), u.float()
    return (
        gate_cap
        * torch.tanh(g / gate_cap)
        * torch.sigmoid(g)
        * (linear_cap * torch.tanh(u / linear_cap))
    )


def _rows(rows: int, why: str) -> Cell:
    return Cell(why=why, spec=dict(rows=rows, ctas=CTAS))


_CELLS: tuple[Cell, ...] = (
    _rows(1, "one decode token: MMA N 8"),
    _rows(8, "last count of MMA N 8"),
    _rows(16, "MMA N 16"),
    _rows(32, "the last count the CuTe DSL shared expert serves: MMA N 32"),
)


class K3MoeSharedGateUp(OpWrapper):
    """``h = situ(bf16(x @ Wg^T), bf16(x @ Wu^T))`` rounded to BF16, for BF16 ``x [M, 7168]`` and ``w_gate_up [12288,
    7168] = [Wg; Wu]``, on at most ``ctas`` CTAs; written into ``h [M, 6144]`` and returned. SiTU runs in FP32 on the
    BF16-rounded GEMM outputs with the instruction sequence of the engine's Triton ``situ_and_mul``."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = _CELLS
    note = """
    Gate/up units cover 64 output columns of both halves: two MMA M=64 share the activation stage. A K split above one
    sums its FP32 partials in a global workspace in split order (deterministic for a given (ctas, M)); the counters
    return to zero in every launch. The GEMM sums K in another order than cuBLAS. Launched with PDL: the weights stream
    from launch, the activation loads wait on the grid dependency.
    """

    def __call__(
        self,
        x: torch.Tensor,
        w_gate_up: torch.Tensor,
        h: torch.Tensor,
        ctas: int,
        gate_cap: float,
        linear_cap: float,
    ) -> torch.Tensor:
        _shared.gate_up(x, w_gate_up, h, ctas=ctas, gate_cap=gate_cap, linear_cap=linear_cap)
        return h

    def reference(
        self,
        x: torch.Tensor,
        w_gate_up: torch.Tensor,
        h: torch.Tensor,
        ctas: int,
        gate_cap: float,
        linear_cap: float,
    ) -> torch.Tensor:
        """FP32 products (TF32 off) rounded to BF16, SiTU in FP32, rounded once (``h`` and ``ctas`` are not read)."""
        with true_fp32_matmul():
            gu = (x.float() @ w_gate_up.float().t()).to(torch.bfloat16)
        return situ_reference(gu[:, :INTER], gu[:, INTER:], gate_cap, linear_cap).to(torch.bfloat16)


class K3MoeSharedDown(OpWrapper):
    """``y = bf16(h @ w_down^T)`` for BF16 ``h [M, 6144]`` and ``w_down [7168, 6144]`` on at most ``ctas`` CTAs;
    written into ``y [M, 7168]`` and returned."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = _CELLS
    note = """
    Output tiles of 128 columns; the K split and its reduction as in the gate/up GEMM. Launched with PDL.
    """

    def __call__(
        self, h: torch.Tensor, w_down: torch.Tensor, y: torch.Tensor, ctas: int
    ) -> torch.Tensor:
        _shared.down(h, w_down, y, ctas=ctas)
        return y

    def reference(
        self, h: torch.Tensor, w_down: torch.Tensor, y: torch.Tensor, ctas: int
    ) -> torch.Tensor:
        """The FP32 product (TF32 off) rounded once (``y`` and ``ctas`` are not read)."""
        with true_fp32_matmul():
            return (h.float() @ w_down.float().t()).to(torch.bfloat16)


k3_moe_shared_gate_up = K3MoeSharedGateUp()
k3_moe_shared_down = K3MoeSharedDown()
