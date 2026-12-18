# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for FlashInfer CuTe-DSL NVFP4 GEMM with PDL support."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

try:
    from flashinfer.gemm import mm_fp4 as _fi_mm_fp4
except ImportError:
    _fi_mm_fp4 = None


def nvfp4_fi_gemm_supported(
    packed: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    block_scales: torch.Tensor,
    out_dtype: torch.dtype,
) -> bool:
    """Return True when the FlashInfer CuTe-DSL NVFP4 GEMM path supports this shape."""
    if (
        _fi_mm_fp4 is None
        or out_dtype != torch.bfloat16
        or not packed.is_cuda
        or torch.cuda.get_device_capability(packed.device) not in ((10, 0), (10, 3))
    ):
        return False
    m, half_k = packed.shape
    padded_n = weight.shape[0]
    if m == 0 or half_k % 16 != 0 or padded_n % 128 != 0:
        return False
    sf_k = half_k // 8
    padded_m = ((m + 127) // 128) * 128
    return scales.numel() == padded_m * sf_k and block_scales.numel() == padded_n * sf_k


class Nvfp4FiGemm(OpWrapper):
    """Run FlashInfer CuTe-DSL NVFP4 GEMM with PDL on pre-quantized E2M1 activations."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="decode NVFP4 projection using FlashInfer CuTe-DSL GEMM",
            spec=dict(rows=32, in_features=256, out_features=256),
        ),
        Cell(
            why="prefill NVFP4 projection with non-128-multiple row count",
            spec=dict(rows=135, in_features=512, out_features=256),
        ),
    )

    def __call__(
        self,
        packed: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        block_scales: torch.Tensor,
        alpha: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        if packed.shape[0] == 0:
            return packed.new_empty((0, weight.shape[0]), dtype=out_dtype)
        if nvfp4_fi_gemm_supported(packed, weight, scales, block_scales, out_dtype):
            half_k = packed.shape[1]
            padded_n = weight.shape[0]
            sf_k = half_k // 8
            return _fi_mm_fp4(
                packed,
                weight.t(),
                scales.view(torch.float8_e4m3fn).view(-1, sf_k),
                block_scales.view(torch.float8_e4m3fn).view(padded_n, sf_k).t(),
                alpha,
                out_dtype,
                block_size=16,
                use_8x4_sf_layout=False,
                backend="cute-dsl",
                use_nvfp4=True,
                enable_pdl=True,
            )
        return nvfp4_gemm(packed, weight, scales, block_scales, alpha, out_dtype)

    def reference(
        self,
        packed: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        block_scales: torch.Tensor,
        alpha: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        return nvfp4_gemm.reference(packed, weight, scales, block_scales, alpha, out_dtype)

    def is_valid(
        self,
        packed: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        block_scales: torch.Tensor,
        alpha: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        nvfp4_gemm.is_valid(packed, weight, scales, block_scales, alpha, out_dtype)


nvfp4_fi_gemm = Nvfp4FiGemm()
