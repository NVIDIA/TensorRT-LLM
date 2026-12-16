# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 dense and grouped GEMMs with explicit E4M3 weights and UE8M0 scales."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.archs import SERVED_ARCHS

from .block_scaled import mxfp8_dequantize, mxfp8_roundtrip


class Mxfp8Gemm(OpWrapper):
    """Multiply quantized rows by an MXFP8 matrix with 128x4-swizzled scales."""

    ARCHS = SERVED_ARCHS
    CELLS = (
        Cell(why="decode matrix with nonuniform UE8M0 weight scales", spec=dict(rows=1)),
        Cell(why="prefill spans two activation-scale swizzle row tiles", spec=dict(rows=129)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.ops.trtllm.flashinfer_mm_mxfp8(x, x_scale, weight, weight_scale, dtype)

    def reference(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return (mxfp8_dequantize(x, x_scale) @ mxfp8_dequantize(weight, weight_scale).T).to(dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        dtype: torch.dtype,
    ) -> None:
        assert x.dtype == weight.dtype == torch.float8_e4m3fn, "the GEMM reads E4M3 operands"
        assert x_scale.dtype == weight_scale.dtype == torch.uint8, (
            "MXFP8 scale storage must contain UE8M0 bytes"
        )
        assert x.shape[-1] == weight.shape[-1] and weight.shape[-1] % 128 == 0, (
            "MXFP8 operands require the same padded K"
        )
        assert x.is_contiguous() and weight.is_contiguous(), "the GEMM consumes row-major operands"


class Mxfp8MaskedGemm(OpWrapper):
    """Project each group's active prefix; inactive output rows are unspecified."""

    ARCHS = SERVED_ARCHS
    CELLS = (
        Cell(why="empty and partially populated experts share one masked batch", spec=dict(rows=7)),
        Cell(why="a complete 128-row masked expert tile", spec=dict(rows=128)),
    )

    def __call__(
        self, x: torch.Tensor, counts: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor
    ) -> torch.Tensor:
        from flashinfer.gemm import grouped_gemm_nt_masked
        from flashinfer.quantization.fp8_quantization import mxfp8_grouped_quantize

        # MV2-EXCEPTION(op): grouped quantization prepares the masked GEMM's operand
        # and scale layout; counts must be shared so unused rows are never consumed.
        lhs = mxfp8_grouped_quantize(x.contiguous(), counts, backend="cuda")
        experts, n, k = weight.shape
        sf = scales.view(experts, n // 128, k // 128, 32, 4, 4)
        out = x.new_empty((experts, x.shape[1], n))
        grouped_gemm_nt_masked(
            lhs,
            (weight.permute(1, 2, 0), sf.permute(3, 4, 1, 5, 2, 0)),
            out.permute(1, 2, 0),
            counts,
            ab_dtype="float8_e4m3fn",
            sf_dtype="float8_e8m0fnu",
            c_dtype="bfloat16",
            sf_vec_size=32,
        )
        return out

    def reference(
        self, x: torch.Tensor, counts: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor
    ) -> torch.Tensor:
        out = x.new_zeros((*x.shape[:2], weight.shape[1]))
        for expert, count in enumerate(counts.tolist()):
            if count:
                act = mxfp8_roundtrip(x[expert, :count])
                out[expert, :count] = (act @ mxfp8_dequantize(weight[expert], scales[expert]).T).to(
                    x.dtype
                )
        return out

    def is_valid(
        self, x: torch.Tensor, counts: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor
    ) -> None:
        assert weight.dtype == torch.float8_e4m3fn and scales.dtype == torch.uint8, (
            "the grouped GEMM reads E4M3/UE8M0 bytes"
        )
        assert x.dtype == torch.bfloat16, "grouped quantization consumes BF16 rows"
        assert weight.shape[-2] % 128 == weight.shape[-1] % 128 == 0, (
            "grouped scale layout requires N/K padding to 128"
        )
        assert x.shape[-1] <= weight.shape[-1], "logical activations cannot exceed padded K"
        assert counts.dtype == torch.int32, "the grouped kernel reads int32 row counts"
        assert bool(((counts >= 0) & (counts <= x.shape[1])).all()), (
            "active rows must fit their expert tile"
        )


mxfp8_gemm = Mxfp8Gemm()
mxfp8_masked_gemm = Mxfp8MaskedGemm()
