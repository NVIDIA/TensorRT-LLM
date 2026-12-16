# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-expert calibrated NVFP4 GEMMs over masked rows."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.archs import SERVED_ARCHS

from .block_scaled import nvfp4_roundtrip


class Nvfp4MaskedGemm(OpWrapper):
    """Project each expert's active prefix; inactive output rows are unspecified."""

    ARCHS = SERVED_ARCHS
    CELLS = (
        Cell(
            why="64-value K tile with empty experts and distinct calibration scalars",
            spec=dict(rows=7, k=64),
        ),
        Cell(why="a complete 128-row masked expert tile", spec=dict(rows=128)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        counts: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        inverse: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        from flashinfer.gemm import grouped_gemm_nt_masked
        from flashinfer.quantization.fp4_quantization import scaled_fp4_grouped_quantize

        # MV2-EXCEPTION(op): grouped quantization prepares this GEMM's packed operand;
        # sharing row counts and expert calibration is required for masked rows.
        if x.shape[-1] < weight.shape[-1] * 2:
            x = F.pad(x, (0, weight.shape[-1] * 2 - x.shape[-1]))
        lhs = scaled_fp4_grouped_quantize(x, counts, inverse, nvfp4_4over6=None)
        experts, n, half_k = weight.shape
        sf = scales.view(torch.float8_e4m3fn).view(experts, n // 128, half_k // 32, 32, 4, 4)
        out = x.new_empty((experts, x.shape[1], n))
        grouped_gemm_nt_masked(
            lhs,
            (weight.permute(1, 2, 0), sf.permute(3, 4, 1, 5, 2, 0)),
            out.permute(1, 2, 0),
            counts,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=16,
            alpha=alpha,
            alpha_dtype="float32",
        )
        return out

    def reference(
        self,
        x: torch.Tensor,
        counts: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        inverse: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        out = x.new_zeros((*x.shape[:2], weight.shape[1]))
        for expert, count in enumerate(counts.tolist()):
            if count:
                act = nvfp4_roundtrip(
                    F.pad(x[expert, :count], (0, weight.shape[-1] * 2 - x.shape[-1])),
                    inverse[expert],
                )
                matrix = nvfp4_gemm._dequantize(weight[expert], scales[expert])
                out[expert, :count] = ((act @ matrix.T) * alpha[expert]).to(x.dtype)
        return out

    def is_valid(
        self,
        x: torch.Tensor,
        counts: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        inverse: torch.Tensor,
        alpha: torch.Tensor,
    ) -> None:
        assert weight.dtype == scales.dtype == torch.uint8, (
            "NVFP4 operands contain packed E2M1/E4M3 bytes"
        )
        assert x.dtype == torch.bfloat16, "masked NVFP4 GEMM consumes BF16 rows"
        assert inverse.dtype == alpha.dtype == torch.float32, "calibration is read as FP32"
        assert weight.shape[1] % 128 == 0 and weight.shape[2] % 32 == 0, (
            "grouped scales require N padding to 128 and K padding to 64"
        )
        assert counts.dtype == torch.int32, "the grouped kernel reads int32 row counts"
        assert bool(((counts >= 0) & (counts <= x.shape[1])).all()), (
            "active rows must fit their expert tile"
        )
        assert x.shape[-1] <= weight.shape[-1] * 2, "logical activations cannot exceed physical K"
        assert alpha.data_ptr() % 16 == 0, "NVFP4 GEMM loads aligned FP32 calibration vectors"


nvfp4_masked_gemm = Nvfp4MaskedGemm()
