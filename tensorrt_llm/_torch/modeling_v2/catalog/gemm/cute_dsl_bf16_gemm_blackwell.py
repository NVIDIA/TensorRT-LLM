# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell CuTe DSL BF16 GEMM (`trtllm::cute_dsl_bf16_gemm_blackwell`)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul


class CuteDslBf16GemmBlackwell(OpWrapper):
    """``output = input @ weight.T`` in place on ``output`` via CuTe DSL on SM100/SM103."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode M=1 BF16 projection, BF16 output",
            spec=dict(m=1, n=512, k=2048, out_dtype=torch.bfloat16),
        ),
        Cell(
            why="mid-batch M=64 BF16 projection, BF16 output",
            spec=dict(m=64, n=1024, k=4096, out_dtype=torch.bfloat16),
        ),
        Cell(
            why="prefill M=512 BF16 projection, FP32 output",
            spec=dict(m=512, n=1024, k=2048, out_dtype=torch.float32),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.cute_dsl_bf16_gemm_blackwell`` (``CuteDSLBf16BlackwellGemmRunner``),
    which writes into caller-owned ``output`` and autotunes across Blackwell CuTe DSL persistent
    BF16 MMA tiles. Operands must be contiguous 16-byte-aligned 2D tensors with ``K % 16 == 0``
    and ``N % 8 == 0``.
    """

    def __call__(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        use_tvm_ffi: bool = True,
    ) -> torch.Tensor:
        torch.ops.trtllm.cute_dsl_bf16_gemm_blackwell(
            input, weight, output, use_tvm_ffi=use_tvm_ffi
        )
        return output

    def reference(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        use_tvm_ffi: bool = True,
    ) -> torch.Tensor:
        """Exact FP32 matmul (TF32 off) cast to ``output.dtype``."""
        with true_fp32_matmul():
            return (input.float() @ weight.float().t()).to(output.dtype)

    def is_valid(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        use_tvm_ffi: bool = True,
    ) -> None:
        assert input.dim() == 2 and weight.dim() == 2 and output.dim() == 2, (
            "input, weight, and output must be 2D"
        )
        m, k = input.shape
        n, wk = weight.shape
        assert wk == k, f"K mismatch: input has {k}, weight has {wk}"
        assert output.shape == (m, n), f"output shape must be ({m}, {n}), got {tuple(output.shape)}"
        assert input.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16, (
            "input and weight must be bfloat16"
        )
        assert output.dtype in (torch.bfloat16, torch.float32), (
            f"output must be bfloat16 or float32, got {output.dtype}"
        )
        assert k % 16 == 0 and n % 8 == 0, f"requires K % 16 == 0 and N % 8 == 0, got K={k}, N={n}"
        assert all(t.is_cuda and t.is_contiguous() for t in (input, weight, output)), (
            "input, weight, and output must be contiguous CUDA tensors"
        )
        assert input.device == weight.device == output.device, "tensors must share CUDA device"
        assert all(t.data_ptr() % 16 == 0 for t in (input, weight, output)), (
            "input, weight, and output must be 16-byte aligned"
        )


cute_dsl_bf16_gemm_blackwell = CuteDslBf16GemmBlackwell()
