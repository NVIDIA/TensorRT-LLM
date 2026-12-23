# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for Rubin SM107 tuned NVFP4 projection GEMM."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

from ...kernels.rubin_tcgen05 import tuned_nvfp4_gemm_sm107


class RubinNvfp4Gemm(OpWrapper):
    """Run Rubin SM107 tuned NVFP4 GEMM (FlashInfer cuDNN / CuTe-DSL) on pre-quantized E2M1 rows."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="decode NVFP4 projection on SM107",
            spec=dict(rows=32, in_features=256, out_features=256),
        ),
        Cell(
            why="mixed prefill NVFP4 projection with non-128-multiple row count on SM107",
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
        return tuned_nvfp4_gemm_sm107(packed, weight, scales, block_scales, alpha, out_dtype)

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


rubin_nvfp4_gemm = RubinNvfp4Gemm()
