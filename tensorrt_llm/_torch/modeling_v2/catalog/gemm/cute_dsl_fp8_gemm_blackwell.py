# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell CuTe DSL 1x128 x 128x128 FP8 blockwise GEMM (`trtllm::cute_dsl_fp8_gemm_blackwell`)."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import (
    GemmWeightLayout,
    GemmWeights,
    assert_gemm_weights_match_layout,
    build_fp8_block_2d_weight_layout,
)

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul

_BLOCK = 128


def _ceil_blocks(n: int) -> int:
    return (n + _BLOCK - 1) // _BLOCK


class CuteDslFp8GemmBlackwell(OpWrapper):
    """``(input * input_scale) @ (weight * weight_scale).T`` in BF16.

    ``input`` is ``float8_e4m3fn [M, K]``, ``input_scale`` is K-block-major ``float32
    [ceil(K/128), M]`` (matching ``fp8_quantize_1x128`` on SM100/SM103), ``weight`` is
    ``float8_e4m3fn [N, K]``, and ``weight_scale`` is ``float32 [ceil(N/128), ceil(K/128)]``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="M=1 single decode row", spec=dict(m=1, n=1024, k=4096)),
        Cell(why="M=200 one full and one partial 128-row tile", spec=dict(m=200, n=2048, k=4096)),
        Cell(
            why="N not a multiple of 128 (partial weight scale tile)",
            spec=dict(m=64, n=576, k=1536),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell`` (``Sm100BlockwiseGemmKernel``).
    The kernel reads all four operands through raw pointers with fixed dense layouts without
    checking shapes against each other; ``is_valid`` enforces matching shapes, K-block-major
    ``input_scale``, 16-byte alignment, and ``output_dtype == torch.bfloat16``.
    """

    @staticmethod
    def weight_layout() -> GemmWeightLayout:
        """Expected ``GemmWeightLayout`` (E4M3 ``[N, K]`` + FP32 ``[ceil(N/128), ceil(K/128)]``)."""
        return build_fp8_block_2d_weight_layout(
            block_size=_BLOCK, n_align=8, k_align=16, ptr_align=16
        )

    def __call__(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        input_scale: torch.Tensor,
        weight_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
        assert weight is not None and weight_scale is not None, (
            "weight and weight_scale (or GemmWeights bundle) are required"
        )
        return torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell(
            input,
            weight,
            input_scale,
            weight_scale,
            output_dtype=output_dtype,
            use_tvm_ffi=use_tvm_ffi,
        )

    def reference(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        input_scale: torch.Tensor,
        weight_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        del use_tvm_ffi
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
        assert weight is not None and weight_scale is not None
        n, k = weight.shape
        a = input.float() * input_scale.float().t().repeat_interleave(_BLOCK, dim=1)[:, :k]
        w = (
            weight.float()
            * weight_scale.float()
            .repeat_interleave(_BLOCK, dim=0)[:n]
            .repeat_interleave(_BLOCK, dim=1)[:, :k]
        )
        with true_fp32_matmul():
            return (a @ w.t()).to(output_dtype)

    def is_valid(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        input_scale: torch.Tensor,
        weight_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> None:
        del use_tvm_ffi
        assert output_dtype == torch.bfloat16, f"requires bfloat16 output, got {output_dtype}"
        assert input.dim() == 2, "input must be 2D"
        m, k = input.shape
        assert min(m, k) > 0 and input.dtype == torch.float8_e4m3fn
        assert input_scale.dtype == torch.float32
        assert input_scale.shape == (_ceil_blocks(k), m), (
            f"input_scale must be ({_ceil_blocks(k)}, {m}), got {tuple(input_scale.shape)}"
        )
        assert (
            input.is_cuda
            and input.is_contiguous()
            and input_scale.is_cuda
            and input_scale.is_contiguous()
        )
        assert input.data_ptr() % 16 == 0 and input_scale.data_ptr() % 16 == 0
        expected_layout = CuteDslFp8GemmBlackwell.weight_layout()
        assert_gemm_weights_match_layout(
            expected_layout,
            weight=weight,
            weight_scale=weight_scale,
            hidden_size=k,
            weights=weights,
        )


cute_dsl_fp8_gemm_blackwell = CuteDslFp8GemmBlackwell()
