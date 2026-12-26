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

#: The largest step the small-batch kernel is certified at: its largest cell below. A
#: ModelCore passes it as `small_rows`.
SMALL_ROWS = 16


class ErgoMm(OpWrapper):
    """`x` `[T, K]` bf16, `weight` `[K, N]` bf16 column-major -> `x @ weight`, `[T, N]` bf16,
    accumulated in fp32.

    `small_rows` is the largest step the small-batch kernel takes, fixed by the ModelCore at
    load. `captured` is whether the step runs for a CUDA graph: its warm-up forwards and its
    capture, `attn_metadata.is_cuda_graph` in a ModelCore. `enable_pdl` is whether the
    small-batch kernel launches with programmatic dependent launch: the `TRTLLM_ENABLE_PDL`
    switch, which a ModelCore reads once at load.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        # The small-batch kernel: a captured step of at most `small_rows` rows. One cell a
        # row count or a width the ModelCore's layouts reach; every shape compiles once.
        Cell(
            why="one decode token through a TP4 rank's qkv projection",
            spec=dict(m=1, k=8192, n=2560, captured=True),
        ),
        Cell(
            why="a speculative decode step through a TP8 rank's attention output projection",
            spec=dict(m=9, k=1024, n=8192, captured=True),
        ),
        Cell(
            why="a speculative decode step through the whole dense block, up, under attention DP",
            spec=dict(m=9, k=8192, n=32768, captured=True),
        ),
        Cell(
            why="the largest step through the whole dense block, down, under attention DP",
            spec=dict(m=SMALL_ROWS, k=32768, n=8192, captured=True),
        ),
        # The cuBLAS steps, one cell for each way a step gets there: an eager one, and a
        # captured one past `small_rows`. `gemm/cublas_mm`'s own cells certify the kernel at
        # this ModelCore's prefill shapes.
        Cell(
            why="one decode token run eager through a TP4 rank's qkv projection: the first "
            "cell's step outside a CUDA graph",
            spec=dict(m=1, k=8192, n=2560, captured=False),
        ),
        Cell(
            why="a captured verify step of 8 requests, 72 rows: past the small kernel's bound",
            spec=dict(m=72, k=2048, n=8192, captured=True),
        ),
    )

    note = """
    The small-batch kernel launches with programmatic dependent launch, which its
    neighbours in a captured graph are written for, unless `enable_pdl` is false. An eager
    call of it pays the kernel's
    Python dispatch on every step, more than the kernel saves, so a step outside a CUDA graph
    runs cuBLAS whatever its size. The kernel compiles on its first call at a shape: the
    engine's warm-up forward before a capture makes that call, outside the capture.
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        small_rows: int,
        captured: bool,
        enable_pdl: bool,
    ) -> torch.Tensor:
        if captured and x.shape[0] <= small_rows:
            from flashinfer.gemm import mm_bf16

            return mm_bf16(x, weight, pdl=enable_pdl, backend="cute-dsl")
        return cublas_mm(x, weight)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        small_rows: int,
        captured: bool,
        enable_pdl: bool,
    ) -> torch.Tensor:
        """fp32-accumulated, TF32 off -- see `true_fp32_matmul`. `small_rows`, `captured` and
        `enable_pdl` do not change the value."""
        with true_fp32_matmul():
            return (x.float() @ weight.float()).to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        small_rows: int,
        captured: bool,
        enable_pdl: bool,
    ) -> None:
        assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16, (
            "both operands are bf16"
        )
        assert x.dim() == 2 and x.is_contiguous(), "x must be dense row-major [T, K]"
        assert weight.stride(0) == 1 and weight.stride(1) == weight.shape[0], (
            "weight must be dense column-major [K, N] (e.g. a stored weight's .t())"
        )


ergo_mm = ErgoMm()
