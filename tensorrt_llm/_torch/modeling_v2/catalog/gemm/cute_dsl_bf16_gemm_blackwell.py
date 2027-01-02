# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell CuTe DSL BF16 GEMM (`trtllm::cute_dsl_bf16_gemm_blackwell`)."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import (
    GemmWeightLayout,
    GemmWeights,
    assert_gemm_weights_match_layout,
    build_bf16_gemm_weight_layout,
)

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

    @staticmethod
    def weight_layout() -> GemmWeightLayout:
        """Expected ``GemmWeightLayout`` (BF16 row-major ``[N, K]``, ``N % 8 == 0``, ``K % 16 == 0``)."""
        return build_bf16_gemm_weight_layout(
            dtype=torch.bfloat16, n_align=8, k_align=16, ptr_align=16
        )

    def __call__(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        output: torch.Tensor,
        use_tvm_ffi: bool = True,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            weight = weights.weight
        assert weight is not None, "weight (or GemmWeights bundle) is required"
        torch.ops.trtllm.cute_dsl_bf16_gemm_blackwell(
            input, weight, output, use_tvm_ffi=use_tvm_ffi
        )
        return output

    def reference(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        output: torch.Tensor,
        use_tvm_ffi: bool = True,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        """Exact FP32 matmul (TF32 off) cast to ``output.dtype``."""
        del use_tvm_ffi
        if weights is not None:
            weight = weights.weight
        assert weight is not None, "weight (or GemmWeights bundle) is required"
        with true_fp32_matmul():
            return (input.float() @ weight.float().t()).to(output.dtype)

    def is_valid(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        output: torch.Tensor,
        use_tvm_ffi: bool = True,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> None:
        del use_tvm_ffi
        assert input.dim() == 2 and output.dim() == 2, "input and output must be 2D"
        m, k = input.shape
        assert input.dtype == torch.bfloat16, "input must be bfloat16"
        assert output.dtype in (torch.bfloat16, torch.float32), (
            f"output must be bfloat16 or float32, got {output.dtype}"
        )
        assert input.is_cuda and input.is_contiguous() and input.data_ptr() % 16 == 0
        assert output.is_cuda and output.is_contiguous() and output.data_ptr() % 16 == 0
        expected = CuteDslBf16GemmBlackwell.weight_layout()
        assert_gemm_weights_match_layout(expected, weight=weight, hidden_size=k, weights=weights)
        w = weights.weight if weights is not None else weight
        assert w is not None and w.device == input.device == output.device
        assert output.shape == (m, w.shape[0]), (
            f"output shape must be ({m}, {w.shape[0]}), got {tuple(output.shape)}"
        )


cute_dsl_bf16_gemm_blackwell = CuteDslBf16GemmBlackwell()
