# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention output's per-head RMSNorm and BF16 sigmoid gate above 128 rows: the built-in CuTe kernel.

The built-in model's ``apply_output_gate`` composes this from torch above 128 rows (the
weightless ``RMSNorm`` module over 64-wide heads, then ``x * sigmoid(gate)``), or, under
``MUSESPARK_OPEN_LARGE_NORM_GATE``, runs the image's CuTe ``rmsnorm_gate``
(``tensorrt_llm/_torch/cute_dsl_kernels/blackwell/rmsnorm_gate.py``), which reproduces
that composition bit for bit (flashinfer's H64 RMSNorm summation order, the BF16 roundings
of the norm output, the sigmoid and the product). This entry calls that kernel, so the
dep8 target owns the band instead of an environment switch.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

HEAD_DIM = 64
#: At or below this many rows the band is ``norm_gate_retiled``.
MIN_ROWS = 129


class RmsnormGate(OpWrapper):
    """``out = bf16(bf16(rmsnorm(x)) * bf16(sigmoid(gate)))`` per 64-wide head, CuTe DSL.

    ``attention_output`` is ``[rows, heads * 64]`` BF16, unit last stride, row stride a
    multiple of 8, 16-byte aligned; ``gate`` is ``[rows, heads * 64]`` or ``[rows, heads,
    64]`` BF16 with the same alignment. Returns a fresh contiguous tensor. The kernel
    raises ``ValueError`` on anything else.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="the first row count of the band (129)", spec=dict(rows=129)),
        Cell(why="a prefill CUDA-graph bucket (1,792 rows)", spec=dict(rows=1792)),
        Cell(why="a 1,600-token context chunk", spec=dict(rows=1600)),
        Cell(why="the 8,000-token context step (5 x 1,600 per rank)", spec=dict(rows=8000)),
        Cell(
            why="NaN, infinity and zero heads: the same bits as the built-in torch composition",
            spec=dict(rows=256, special=True),
        ),
    )

    note = """
    Bitwise the built-in model's torch composition above 128 rows (its test compares the
    two on every cell); the kernel's own docstring states the reduction order it pins.
    Called by the dep8 target's ``attention_norm_gate`` fast path on every attention
    output above 128 rows: context steps and prefill CUDA-graph buckets of 256 rows and up.
    The kernel compiles once per head count and keeps the row count dynamic.
    """

    def __call__(
        self, attention_output: torch.Tensor, gate: torch.Tensor, eps: float
    ) -> torch.Tensor:
        from tensorrt_llm._torch.cute_dsl_kernels.blackwell.rmsnorm_gate import rmsnorm_gate

        return rmsnorm_gate(attention_output, gate, eps)

    def reference(
        self, attention_output: torch.Tensor, gate: torch.Tensor, eps: float
    ) -> torch.Tensor:
        """fp32, rounded to BF16 where the op rounds: the norm output, the sigmoid, the product."""
        rows, width = attention_output.shape
        heads = width // HEAD_DIM
        x = attention_output.reshape(rows, heads, HEAD_DIM).float()
        g = gate.reshape(rows, heads, HEAD_DIM).float()
        normed = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(torch.bfloat16)
        sigmoid = torch.sigmoid(g).to(torch.bfloat16)
        return (normed.float() * sigmoid.float()).to(torch.bfloat16).reshape(rows, width)

    def is_valid(self, attention_output: torch.Tensor, gate: torch.Tensor, eps: float) -> None:
        """At or below 128 rows the built-in model runs its Triton kernel, which differs from
        this composition on a few elements per million (its band is ``norm_gate_retiled``)."""
        rows = attention_output.shape[0]
        if rows < MIN_ROWS:
            raise ValueError(f"rmsnorm_gate is the band above {MIN_ROWS - 1} rows, got {rows}")


rmsnorm_gate = RmsnormGate()
