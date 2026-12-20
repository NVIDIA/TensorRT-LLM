# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL NVFP4 dense persistent GEMM + GELU(tanh) epilogue (``trtllm::cute_dsl_nvfp4_dense_gemm_gelu_blackwell``)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper
from .cute_dsl_nvfp4_dense_gemm_swiglu_blackwell import _dequant_nvfp4_swizzled


class CuteDslNvfp4DenseGemmGeluBlackwell(OpWrapper):
    """Fused NVFP4 dense GEMM + optional per-N bias + GELU(tanh) activation ``[M, N]`` BF16."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=64 bias-free dense GELU(tanh) projection (K=256, N=512)",
            spec=dict(m=64, k=256, n=512, bias=False),
        ),
        Cell(
            why="M=128 dense GELU(tanh) projection with BF16 per-N bias (K=256, N=512)",
            spec=dict(m=128, k=256, n=512, bias=True),
        ),
        Cell(
            why="M=256 wide prefill dense GELU(tanh) projection with bias (K=512, N=2048)",
            spec=dict(m=256, k=512, n=2048, bias=True),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_gelu_blackwell``. Requires NVFP4 packed
    ``input [M, K / 2]`` and ``weight [N, K / 2]``, ``K % 128 == 0``, 128x4 swizzled E4M3 scales,
    FP32 ``alpha``, optional BF16 ``bias [N]``, and ``output_dtype == torch.bfloat16``.
    """

    def __call__(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        bias: Optional[torch.Tensor] = None,
        use_tvm_ffi: bool = True,
    ) -> torch.Tensor:
        return torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_gelu_blackwell(
            input,
            weight,
            input_scale,
            weight_scale,
            alpha,
            output_dtype,
            bias,
            use_tvm_ffi,
        )

    def reference(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        bias: Optional[torch.Tensor] = None,
        use_tvm_ffi: bool = True,
    ) -> torch.Tensor:
        del use_tvm_ffi
        a = _dequant_nvfp4_swizzled(input, input_scale)
        b = _dequant_nvfp4_swizzled(weight, weight_scale)
        acc = (a @ b.t()) * alpha.float()
        if bias is not None:
            acc = acc + bias.float()
        return F.gelu(acc, approximate="tanh").to(output_dtype)

    def is_valid(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        bias: Optional[torch.Tensor] = None,
        use_tvm_ffi: bool = True,
    ) -> None:
        del use_tvm_ffi
        assert input.dim() == 2 and weight.dim() == 2
        m, half_k = input.shape
        n, w_half_k = weight.shape
        assert m > 0 and half_k == w_half_k and (half_k * 2) % 128 == 0, (
            f"requires matching K % 128 == 0, got input {tuple(input.shape)} and weight {tuple(weight.shape)}"
        )
        assert n > 0 and output_dtype == torch.bfloat16, (
            f"requires positive N and bfloat16 output, got n={n} output_dtype={output_dtype}"
        )
        if bias is not None:
            assert bias.shape == (n,) and bias.dtype == torch.bfloat16 and bias.is_cuda, (
                f"bias must be CUDA bfloat16 ({n},), got {tuple(bias.shape)} {bias.dtype}"
            )
        assert alpha.dtype == torch.float32 and alpha.numel() >= 1
        assert all(
            t.is_cuda and t.is_contiguous() and t.data_ptr() % 16 == 0
            for t in (input, weight, input_scale, weight_scale)
        )


cute_dsl_nvfp4_dense_gemm_gelu_blackwell = CuteDslNvfp4DenseGemmGeluBlackwell()
