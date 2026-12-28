# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibrated per-tensor E4M3 projection."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.archs import SM10X_ARCHS


def _fp8_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[0]))
    packed = (x.float() / input_scale.float()).clamp(-448, 448).to(torch.float8_e4m3fn)
    return ((packed.float() @ weight.float().T) * input_scale.float() * weight_scale.float()).to(
        x.dtype
    )


class Fp8Projection(OpWrapper):
    """Project BF16 rows using E4M3 weights and explicit scalar calibration."""

    ARCHS = SM10X_ARCHS
    CELLS = (
        Cell(why="single-token calibrated output projection", spec=dict(rows=1)),
        Cell(why="non-tile-aligned prefill rows use the same calibration", spec=dict(rows=129)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[0]))
        # MV2-EXCEPTION(op): activation quantization is the calibrated GEMM's required
        # operand preparation; both stages use the same explicit per-tensor scale.
        packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
            x.contiguous(), input_scale
        )
        return torch.ops.trtllm.cublas_scaled_mm(
            packed,
            weight.t(),
            scale_a=input_scale,
            scale_b=weight_scale,
            bias=None,
            out_dtype=x.dtype,
            output_buffer_kind=0,
            group=None,
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        return _fp8_reference(x, weight, input_scale, weight_scale)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> None:
        assert input_scale.numel() == weight_scale.numel() == 1, (
            "the projection uses scalar calibration"
        )
        assert weight.dtype == torch.float8_e4m3fn, "the GEMM reads E4M3 weights"


class Fp8ProjectionSm90(OpWrapper):
    """Hopper calibrated E4M3 projection with full FP32 accumulation (use_fast_accum=False)."""

    ARCHS = frozenset({Arch.SM_90})
    CELLS = (
        *Fp8Projection.CELLS,
        Cell(
            why="K=4096 random projection exposes Hopper fast_accum drift vs full FP32 accumulation",
            spec=dict(rows=16, n=1024, k=4096, random=True, batch_check_rows=135),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[0]))
        # MV2-EXCEPTION(op): activation quantization is the calibrated GEMM's required
        # operand preparation; both stages use the same explicit per-tensor scale.
        packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
            x.contiguous(), input_scale
        )
        return torch._scaled_mm(
            packed,
            weight.t(),
            scale_a=input_scale,
            scale_b=weight_scale,
            out_dtype=x.dtype,
            use_fast_accum=False,
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        return _fp8_reference(x, weight, input_scale, weight_scale)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> None:
        assert x.ndim == 2 and x.dtype == torch.bfloat16
        assert weight.ndim == 2 and weight.dtype == torch.float8_e4m3fn
        assert weight.is_contiguous()
        assert x.shape[1] == weight.shape[1]
        assert weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0, (
            "Hopper scaled_mm requires 16-element row and column alignment"
        )
        assert input_scale.numel() == weight_scale.numel() == 1, (
            "the projection uses scalar calibration"
        )


fp8_projection = Fp8Projection()
fp8_projection_sm90 = Fp8ProjectionSm90()
