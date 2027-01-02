# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL NVFP4 dense persistent GEMM + GELU(tanh) epilogue (``trtllm::cute_dsl_nvfp4_dense_gemm_gelu_blackwell``)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import (
    GemmWeightLayout,
    GemmWeights,
    assert_gemm_weights_match_layout,
    build_nvfp4_gemm_weight_layout,
)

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

    @staticmethod
    def weight_layout(*, bias_dtype: Optional[torch.dtype] = None) -> GemmWeightLayout:
        """Expected ``GemmWeightLayout`` (row-major NVFP4 ``[N, K/2]`` + 128x4 scales + optional bias)."""
        return build_nvfp4_gemm_weight_layout(
            is_swiglu=False, bias_dtype=bias_dtype, n_align=1, k_align=128, ptr_align=16
        )

    def __call__(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        input_scale: torch.Tensor,
        weight_scale: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        bias: Optional[torch.Tensor] = None,
        use_tvm_ffi: bool = True,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
            if alpha is None:
                alpha = weights.alpha
            if bias is None:
                bias = weights.bias
        assert weight is not None and weight_scale is not None and alpha is not None, (
            "weight, weight_scale, and alpha (or GemmWeights bundle) are required"
        )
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
        weight: Optional[torch.Tensor],
        input_scale: torch.Tensor,
        weight_scale: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        bias: Optional[torch.Tensor] = None,
        use_tvm_ffi: bool = True,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        del use_tvm_ffi
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
            if alpha is None:
                alpha = weights.alpha
            if bias is None:
                bias = weights.bias
        assert weight is not None and weight_scale is not None and alpha is not None
        a = _dequant_nvfp4_swizzled(input, input_scale)
        b = _dequant_nvfp4_swizzled(weight, weight_scale)
        acc = (a @ b.t()) * alpha.float()
        if bias is not None:
            acc = acc + bias.float()
        return F.gelu(acc, approximate="tanh").to(output_dtype)

    def is_valid(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        input_scale: torch.Tensor,
        weight_scale: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        bias: Optional[torch.Tensor] = None,
        use_tvm_ffi: bool = True,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> None:
        del use_tvm_ffi
        if weights is not None:
            if alpha is None:
                alpha = weights.alpha
            if bias is None:
                bias = weights.bias
        assert input.dim() == 2, "input must be 2D"
        m, half_k = input.shape
        k = half_k * 2
        assert m > 0 and k % 128 == 0, f"requires K % 128 == 0, got input {tuple(input.shape)}"
        assert output_dtype == torch.bfloat16, (
            f"requires bfloat16 output, got output_dtype={output_dtype}"
        )
        assert alpha is not None and alpha.dtype == torch.float32 and alpha.numel() >= 1
        assert input.is_cuda and input.is_contiguous() and input.data_ptr() % 16 == 0
        assert (
            input_scale.is_cuda and input_scale.is_contiguous() and input_scale.data_ptr() % 16 == 0
        )
        expected_layout = CuteDslNvfp4DenseGemmGeluBlackwell.weight_layout(
            bias_dtype=torch.bfloat16 if bias is not None else None
        )
        assert_gemm_weights_match_layout(
            expected_layout,
            weight=weight,
            weight_scale=weight_scale,
            bias=bias,
            hidden_size=k,
            weights=weights,
        )


cute_dsl_nvfp4_dense_gemm_gelu_blackwell = CuteDslNvfp4DenseGemmGeluBlackwell()
