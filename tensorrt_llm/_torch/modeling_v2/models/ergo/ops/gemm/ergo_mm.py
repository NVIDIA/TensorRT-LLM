# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo's bf16 projections: `x @ weight` on one of two GEMM kernels, by the step.

A decode step projects one row a request, or a speculative step its anchor and draft tokens: a
dozen rows against a weight of thousands of columns. FlashInfer's CuTe DSL kernel for that shape
is one launch with no library dispatch around it, which is what a step replayed from a CUDA
graph is made of. Every other step, an eager one or one of more rows, runs cuBLAS
(`gemm/cublas_mm`).

The operands are `gemm/cublas_mm`'s: `x` `[T, K]` and the weight as the column-major `[K, N]`
view a stored `[N, K]` weight's `.t()` is.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm


class ErgoMm(OpWrapper):
    """`x` `[T, K]` bf16, `weight` `[K, N]` bf16 column-major -> `x @ weight`, `[T, N]` bf16,
    accumulated in fp32.

    `small_rows` is the largest step the small-batch kernel takes, fixed by the ModelCore at
    load. A cell's `captured` says whether its call is captured into a CUDA graph.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one decode token through a TP4 rank's qkv projection",
            spec=dict(m=1, k=8192, n=2560, captured=True),
        ),
        Cell(
            why="a speculative decode step through a TP4 rank's attention output projection",
            spec=dict(m=9, k=2048, n=8192, captured=True),
        ),
        Cell(
            why="the largest step sent here, through the shared expert's down projection",
            spec=dict(m=16, k=2048, n=8192, captured=True),
        ),
        Cell(
            why="one decode token through a TP8 rank's qkv projection",
            spec=dict(m=1, k=8192, n=1280, captured=True),
        ),
        Cell(
            why="a speculative decode step through a TP8 rank's attention output projection",
            spec=dict(m=9, k=1024, n=8192, captured=True),
        ),
        Cell(
            why="the largest step, through a TP8 rank's share of the dense block's up projection",
            spec=dict(m=16, k=8192, n=4096, captured=True),
        ),
        Cell(
            why="one decode token through the whole qkv projection, under attention DP",
            spec=dict(m=1, k=8192, n=10240, captured=True),
        ),
        Cell(
            why="a speculative decode step through the whole dense block, up, under attention DP",
            spec=dict(m=9, k=8192, n=32768, captured=True),
        ),
        Cell(
            why="the largest step through the whole dense block, down, under attention DP",
            spec=dict(m=16, k=32768, n=8192, captured=True),
        ),
        # The cuBLAS steps: an eager one of any size, and a captured one past `small_rows`.
        Cell(
            why="one decode token run eager, through a TP4 rank's qkv projection: cuBLAS",
            spec=dict(m=1, k=8192, n=2560, captured=False),
        ),
        Cell(
            why="a speculative decode step run eager, through a TP4 rank's shared expert, up",
            spec=dict(m=9, k=8192, n=2048, captured=False),
        ),
        Cell(
            why="a captured verify step of 8 requests, 72 rows: past the small kernel's bound",
            spec=dict(m=72, k=2048, n=8192, captured=True),
        ),
        Cell(
            why="a 2048-row prefill chunk through a TP4 rank's share of the dense block, up",
            spec=dict(m=2048, k=8192, n=8192, captured=False),
        ),
        Cell(
            why="a max_num_tokens prefill chunk, 16384 rows, through a TP4 rank's qkv projection",
            spec=dict(m=16384, k=8192, n=2560, captured=False),
        ),
    )

    note = """
    The small-batch kernel launches with programmatic dependent launch on, which its
    neighbours in a captured graph are written for. An eager call of it pays the kernel's
    Python dispatch on every step, more than the kernel saves, so an eager step runs cuBLAS
    whatever its size.
    """

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, small_rows: int) -> torch.Tensor:
        if x.shape[0] <= small_rows and torch.cuda.is_current_stream_capturing():
            from flashinfer.gemm import mm_bf16

            return mm_bf16(x, weight, pdl=True, backend="cute-dsl")
        return cublas_mm(x, weight)

    def reference(self, x: torch.Tensor, weight: torch.Tensor, small_rows: int) -> torch.Tensor:
        """fp32-accumulated, TF32 off -- see `true_fp32_matmul`. `small_rows` does not change
        the value."""
        with true_fp32_matmul():
            return (x.float() @ weight.float()).to(x.dtype)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, small_rows: int) -> None:
        assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16, (
            "both operands are bf16"
        )
        assert x.dim() == 2 and x.is_contiguous(), "x must be dense row-major [T, K]"
        assert weight.stride(0) == 1 and weight.stride(1) == weight.shape[0], (
            "weight must be dense column-major [K, N] (e.g. a stored weight's .t())"
        )


ergo_mm = ErgoMm()
