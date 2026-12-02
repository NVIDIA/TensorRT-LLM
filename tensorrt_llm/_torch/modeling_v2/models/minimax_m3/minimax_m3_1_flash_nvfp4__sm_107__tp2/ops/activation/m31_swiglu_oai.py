# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SwiGLU-OAI activation of an MXFP8 MLP's gate_up output (the shared expert and the dense MLP): the family's
native ``minimax_m31_swiglu_oai_vec`` with its vector count by rows (NATIVE_SWIGLU), else the family's Triton
``silu_and_mul`` (bit for bit the same) on operands the native op does not take."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.utils import is_torch_compiling

from ....native import family_ops
from ....ops.activation.m31_silu_and_mul import m31_silu_and_mul

#: The model's SwiGLU-OAI constants (clamp limit, alpha, the up offset beta) the native op is built for.
NATIVE_CONSTANTS = (7.0, 1.702, 1.0)
#: The native op's vectors per thread by rows: 1 up to this many rows, 2 up to ``NATIVE_NV2_MAX_ROWS``, 4 above.
NATIVE_NV1_MAX_ROWS = 2048  # capacity: measured: the one-vector grid's rows
NATIVE_NV2_MAX_ROWS = 8192  # capacity: measured: the two-vector grid's rows


def native_nv(rows: int) -> int:
    """The native op's vectors per thread at ``rows`` rows."""
    return 1 if rows <= NATIVE_NV1_MAX_ROWS else (2 if rows <= NATIVE_NV2_MAX_ROWS else 4)


def native_takes(gu: torch.Tensor, limit: float, alpha: float, beta: float) -> bool:
    """Whether the native op takes ``gu`` (a contiguous 2-D bf16 tensor, the model's constants, outside
    the engine's compiled dispatch, on a build that carries it)."""
    return not (
        is_torch_compiling()
        or (limit, alpha, beta) != NATIVE_CONSTANTS
        or gu.dim() != 2
        or gu.dtype != torch.bfloat16
        or not gu.is_contiguous()
        or getattr(family_ops(), "minimax_m31_swiglu_oai_vec", None) is None
    )


class M31SwigluOai(OpWrapper):
    """``act = g * sigmoid(alpha * g) * (u + beta)`` with ``g = min(gate, limit)``, ``u = clamp(up, -limit, limit)`` of
    ``gu = [gate | up]`` [rows, 2I] bf16, rounded once to bf16 (the contract of the family's ``silu_and_mul``
    SwiGLU-OAI). The native op runs where it takes the operands (``native_takes``) with ``native_nv``'s vectors per
    thread, PDL-launched with ``use_pdl``; else the Triton kernel."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the shared expert of a one-token decode step (TP2 intermediate 1536)",
            spec=dict(rows=1, inter=1536),
        ),
        Cell(
            why="the dense MLP of a four-request DSpark verify (32 rows, TP2 intermediate 6144)",
            spec=dict(rows=32, inter=6144),
        ),
        Cell(
            why="the one-vector grid's last rows: a 2048-row prefill chunk of the shared expert",
            spec=dict(rows=2048, inter=1536),
        ),
        Cell(
            why="the two-vector grid's first rows: a 2049-row prefill of the dense MLP",
            spec=dict(rows=2049, inter=6144),
        ),
    )

    note = """
    Both kernels compute in fp32 and round once: bit for bit each other (the family's native op is certified against
    the Triton kernel); within one bf16 step of the fp32 reference (the fast sigmoid's last bits).
    """

    def __call__(
        self, gu: torch.Tensor, limit: float, alpha: float, beta: float, use_pdl: bool
    ) -> torch.Tensor:
        if native_takes(gu, limit, alpha, beta):
            return family_ops().minimax_m31_swiglu_oai_vec(gu, use_pdl, native_nv(int(gu.shape[0])))
        return m31_silu_and_mul(gu, limit, alpha, beta, native_vec=False)

    def reference(
        self, gu: torch.Tensor, limit: float, alpha: float, beta: float, use_pdl: bool
    ) -> torch.Tensor:
        """SwiGLU-OAI in fp32, one rounding to bf16; ``use_pdl`` only says how the kernel launches."""
        gate, up = gu.float().chunk(2, dim=-1)
        gate = gate.clamp(max=limit)
        up = up.clamp(-limit, limit)
        return (gate * torch.sigmoid(alpha * gate) * (up + beta)).to(gu.dtype)


m31_swiglu_oai = M31SwigluOai()
