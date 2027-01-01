# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for static-FP8 linear projections from pre-quantized E4M3 activations."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


def cublas_fp8_aligned(n: int, k: int) -> bool:
    """Check the output row stride and the transposed weight column stride."""
    return n % 16 == 0 and k % 16 == 0


class Fp8PreqProjection(OpWrapper):
    """Run cuBLAS scaled FP8 GEMM on pre-quantized E4M3 activations and E4M3 weights."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="decode projection from producer-quantized E4M3 input to BF16",
            spec=dict(rows=8, in_features=256, out_features=512, out_dtype=torch.bfloat16),
        ),
        Cell(
            why="prefill LM-head shard projection to FP32",
            spec=dict(rows=64, in_features=256, out_features=1024, out_dtype=torch.float32),
        ),
    )

    def __call__(
        self,
        x_fp8: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        if x_fp8.shape[0] == 0:
            return x_fp8.new_empty((0, weight.shape[0]), dtype=out_dtype)
        return torch.ops.trtllm.cublas_scaled_mm(
            x_fp8,
            weight.t(),
            scale_a=input_scale,
            scale_b=weight_scale,
            bias=None,
            out_dtype=out_dtype,
            output_buffer_kind=0,
            group=None,
        )

    def reference(
        self,
        x_fp8: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        scale = input_scale.float() * weight_scale.float()
        return ((x_fp8.float() @ weight.float().t()) * scale).to(out_dtype)

    def is_valid(
        self,
        x_fp8: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        assert x_fp8.is_cuda and weight.is_cuda and input_scale.is_cuda and weight_scale.is_cuda
        assert x_fp8.dtype == torch.float8_e4m3fn and weight.dtype == torch.float8_e4m3fn
        assert x_fp8.ndim == 2 and weight.ndim == 2
        assert x_fp8.is_contiguous() and weight.is_contiguous()
        assert x_fp8.shape[1] == weight.shape[1] and cublas_fp8_aligned(*weight.shape)
        assert input_scale.dtype == torch.float32 and input_scale.numel() == 1
        assert weight_scale.dtype == torch.float32 and weight_scale.numel() == 1
        assert out_dtype in (torch.bfloat16, torch.float16, torch.float32)


fp8_preq_projection = Fp8PreqProjection()
