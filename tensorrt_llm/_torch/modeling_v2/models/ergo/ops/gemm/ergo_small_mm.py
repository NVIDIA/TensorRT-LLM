# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A bf16 projection of a few rows on FlashInfer's small-batch GEMM kernel.

A decode step projects one row a request, or a speculative step its anchor and draft tokens: a
dozen rows against a weight of thousands of columns. FlashInfer's CuTe DSL kernel for that shape
is one launch with no library dispatch around it, which is what a step replayed from a CUDA
graph is made of.

The operands are `gemm/cublas_mm`'s: `x` `[T, K]` and the weight as the column-major `[K, N]`
view a stored `[N, K]` weight's `.t()` is, so a ModelCore passes either entry the same tensors.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul


class ErgoSmallMm(OpWrapper):
    """`x` `[T, K]` bf16, `weight` `[K, N]` bf16 column-major -> `x @ weight`, `[T, N]` bf16,
    accumulated in fp32."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one decode token through a TP4 rank's qkv projection",
            spec=dict(m=1, k=8192, n=2560),
        ),
        Cell(
            why="a speculative decode step through a TP4 rank's attention output projection",
            spec=dict(m=9, k=2048, n=8192),
        ),
        Cell(
            why="the largest step sent here, through the shared expert's down projection",
            spec=dict(m=16, k=2048, n=8192),
        ),
        Cell(
            why="one decode token through a TP8 rank's qkv projection",
            spec=dict(m=1, k=8192, n=1280),
        ),
        Cell(
            why="a speculative decode step through a TP8 rank's attention output projection",
            spec=dict(m=9, k=1024, n=8192),
        ),
        Cell(
            why="the largest step, through a TP8 rank's share of the dense block's up projection",
            spec=dict(m=16, k=8192, n=4096),
        ),
        Cell(
            why="one decode token through the whole qkv projection, under attention DP",
            spec=dict(m=1, k=8192, n=10240),
        ),
        Cell(
            why="a speculative decode step through the whole dense block, up, under attention DP",
            spec=dict(m=9, k=8192, n=32768),
        ),
        Cell(
            why="the largest step through the whole dense block, down, under attention DP",
            spec=dict(m=16, k=32768, n=8192),
        ),
    )

    note = """
    The kernel launches with programmatic dependent launch on, which its neighbours in a
    captured graph are written for. An eager call pays the kernel's Python dispatch on every
    step, more than the kernel saves: a ModelCore uses `gemm/cublas_mm` there.
    """

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        from flashinfer.gemm import mm_bf16

        return mm_bf16(x, weight, pdl=True, backend="cute-dsl")

    def reference(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """fp32-accumulated, TF32 off -- see `true_fp32_matmul`."""
        with true_fp32_matmul():
            return (x.float() @ weight.float()).to(x.dtype)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16, (
            "both operands are bf16"
        )
        assert x.dim() == 2 and x.is_contiguous(), "x must be dense row-major [T, K]"
        assert weight.stride(0) == 1 and weight.stride(1) == weight.shape[0], (
            "weight must be dense column-major [K, N] (e.g. a stored weight's .t())"
        )


ergo_small_mm = ErgoSmallMm()
