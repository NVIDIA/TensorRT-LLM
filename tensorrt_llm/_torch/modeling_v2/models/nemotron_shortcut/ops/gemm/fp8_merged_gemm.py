# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Merged FP8 projection GEMM with per-segment weight scales and two-way output split."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.gemm.fp8_merged import (
    CUBLAS_RESCALE_MAX_ROWS,
    MAX_ROWS,
    MergedFp8Weights,
    make_merged_fp8_scales,
    pack_merged_fp8_weights,
    run_merged_fp8,
)

__all__ = [
    "CUBLAS_RESCALE_MAX_ROWS",
    "MAX_ROWS",
    "Fp8MergedGemm",
    "MergedFp8Weights",
    "fp8_merged_gemm",
    "make_merged_fp8_scales",
    "pack_merged_fp8_weights",
]


def _round_fp64_to_bf16(x: torch.Tensor) -> torch.Tensor:
    """Round FP64 values directly to BF16 with single-step IEEE-754 RNE rounding."""
    bits = x.view(torch.int64)
    sign = (bits >> 48) & 0x8000
    exp64 = (bits >> 52) & 0x7FF
    frac64 = bits & ((1 << 52) - 1)
    bf16_exp = exp64 - 896

    norm_mant = frac64 >> 45
    norm_rem = frac64 & ((1 << 45) - 1)
    norm_half = 1 << 44
    norm_inc = (norm_rem > norm_half) | ((norm_rem == norm_half) & ((norm_mant & 1) == 1))
    norm_out = sign | (((bf16_exp << 7) | norm_mant) + norm_inc.to(torch.int64))

    sig = (1 << 52) | frac64
    shift = (942 - exp64).clamp(46, 55)
    sub_mant = sig >> shift
    sub_half = torch.ones_like(shift) << (shift - 1)
    sub_rem = sig & ((sub_half << 1) - 1)
    sub_inc = (sub_rem > sub_half) | ((sub_rem == sub_half) & ((sub_mant & 1) == 1))
    sub_out = torch.where(exp64 == 0, sign, sign | (sub_mant + sub_inc.to(torch.int64)))

    is_special = exp64 == 0x7FF
    nan_out = sign | 0x7FC0 | ((frac64 >> 45) & 0x3F)
    inf_out = sign | 0x7F80
    special_out = torch.where(frac64 != 0, nan_out, inf_out)

    out = torch.where(bf16_exp <= 0, sub_out, norm_out)
    out = torch.where(bf16_exp >= 255, inf_out, out)
    out = torch.where(is_special, special_out, out)
    return out.to(torch.int16).view(torch.bfloat16)


def _fp8_merged_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    input_scale: torch.Tensor,
    split_out: int,
    segment_rows: tuple[int, ...],
    x_fp8: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[0] == 0:
        return (
            torch.empty((0, split_out), dtype=x.dtype, device=x.device),
            torch.empty((0, weight.shape[0] - split_out), dtype=x.dtype, device=x.device),
        )
    scale_a = input_scale.float().reshape(())
    if x_fp8 is None:
        fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
        x_q = (x.float() / scale_a).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    else:
        x_q = x_fp8
    scale_a64 = input_scale.double().reshape(())
    ws64 = weight_scales.reshape(-1).double()
    x_q_f = x_q.float()
    parts = []
    offset = 0
    with true_fp32_matmul():
        for i, sr in enumerate(segment_rows):
            dot = (x_q_f @ weight[offset : offset + sr].float().t()).double()
            scaled = (dot * scale_a64) * ws64[i]
            parts.append(
                _round_fp64_to_bf16(scaled) if x.dtype == torch.bfloat16 else scaled.to(x.dtype)
            )
            offset += sr
    full = torch.cat(parts, dim=-1)
    return full[:, :split_out].contiguous(), full[:, split_out:].contiguous()


class Fp8MergedGemm(OpWrapper):
    """Run concatenated FP8 projections with per-segment weight scales and split at ``split_out``.

    The low-M CuTe DSL path (``rows <= MAX_ROWS``) multiplies ``input_scale * weight_scale`` in
    FP32 and assumes their product stays finite in FP32; the cuBLAS rescale-split path widens the
    epilogue scaling to FP64 with single-step rounding to BF16.

    Returns ``None`` when the caller should fall back to separate projections:
    - ``rows > CUBLAS_RESCALE_MAX_ROWS``
    - ``rows > MAX_ROWS`` with ``x_fp8 is None`` (medium-M cuBLAS path requires pre-quantized FP8)
    - ``x`` requires grad with autograd enabled, ``torch.compiler.is_compiling()``, or ``x`` is
      not contiguous BF16
    - the required low-M CuTe DSL kernel is not yet compiled during CUDA graph capture
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode batch M=1 through low-M warp-MMA merged FP8 kernel",
            spec=dict(rows=1, k=512, segment_rows=(256, 128, 128), split_out=384, preq=False),
        ),
        Cell(
            why="decode batch M=8 through low-M warp-MMA merged FP8 kernel",
            spec=dict(rows=8, k=512, segment_rows=(256, 128, 128), split_out=384, preq=False),
        ),
        Cell(
            why="decode batch M=24 spanning the second low-M row tile",
            spec=dict(rows=24, k=512, segment_rows=(256, 128, 128), split_out=384, preq=False),
        ),
        Cell(
            why="medium batch M=64 through single-GEMM cuBLAS + fused segment rescale-split",
            spec=dict(rows=64, k=512, segment_rows=(256, 128, 128), split_out=384, preq=True),
        ),
        Cell(
            why="zero rows returns empty split tensors",
            spec=dict(rows=0, k=512, segment_rows=(256, 128, 128), split_out=384, preq=False),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scales: torch.Tensor,
        input_scale: torch.Tensor,
        ws0: torch.Tensor,
        scales_rel: torch.Tensor,
        split_out: int,
        segment_rows: tuple[int, ...],
        x_fp8: Optional[torch.Tensor] = None,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        return run_merged_fp8(
            x,
            weight,
            weight_scales,
            input_scale,
            ws0,
            scales_rel,
            split_out,
            segment_rows,
            x_fp8=x_fp8,
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scales: torch.Tensor,
        input_scale: torch.Tensor,
        ws0: torch.Tensor,
        scales_rel: torch.Tensor,
        split_out: int,
        segment_rows: tuple[int, ...],
        x_fp8: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute reference per-segment scaled FP8 matmul in true FP32; ignores ws0 and scales_rel."""
        return _fp8_merged_ref(
            x, weight, weight_scales, input_scale, split_out, segment_rows, x_fp8=x_fp8
        )

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scales: torch.Tensor,
        input_scale: torch.Tensor,
        ws0: torch.Tensor,
        scales_rel: torch.Tensor,
        split_out: int,
        segment_rows: tuple[int, ...],
        x_fp8: Optional[torch.Tensor] = None,
    ) -> None:
        assert x.ndim == 2 and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous(), (
            "x must be a contiguous 2-D CUDA BF16 tensor"
        )
        assert not x.requires_grad, "x must not require gradients for inference FP8 merged GEMM"
        assert (
            weight.ndim == 2
            and weight.is_cuda
            and weight.device == x.device
            and weight.dtype == torch.float8_e4m3fn
            and weight.is_contiguous()
        ), "weight must be a contiguous 2-D CUDA FP8 E4M3 tensor on the input device"
        assert weight.shape[1] == x.shape[1], "weight K must match x.shape[1]"
        assert segment_rows and all(r > 0 for r in segment_rows), (
            "segment_rows must contain positive widths"
        )
        assert sum(segment_rows) == weight.shape[0], "segment_rows must sum to weight.shape[0]"
        assert 0 < split_out < weight.shape[0], "split_out must lie inside (0, weight.shape[0])"
        assert (
            weight_scales.is_cuda
            and weight_scales.device == x.device
            and weight_scales.dtype == torch.float32
            and weight_scales.is_contiguous()
            and weight_scales.numel() == len(segment_rows)
        ), "weight_scales must be contiguous CUDA FP32 on the input device matching segment_rows"
        assert (
            input_scale.is_cuda
            and input_scale.device == x.device
            and input_scale.dtype == torch.float32
            and input_scale.numel() == 1
        ), "input_scale must be a 1-element CUDA FP32 tensor on the input device"
        assert (
            ws0.is_cuda
            and ws0.device == x.device
            and ws0.dtype == torch.float32
            and ws0.numel() == 1
        ), "ws0 must be a 1-element CUDA FP32 tensor on the input device"
        assert (
            scales_rel.is_cuda
            and scales_rel.device == x.device
            and scales_rel.dtype == torch.float32
            and scales_rel.is_contiguous()
            and scales_rel.shape == (weight.shape[0],)
        ), "scales_rel must be contiguous CUDA FP32[weight.shape[0]] on the input device"
        if x_fp8 is not None:
            assert (
                x_fp8.is_cuda
                and x_fp8.device == x.device
                and x_fp8.shape == x.shape
                and x_fp8.dtype == torch.float8_e4m3fn
                and x_fp8.is_contiguous()
            ), "x_fp8 must be a contiguous CUDA FP8 E4M3 tensor matching x shape and device"


fp8_merged_gemm = Fp8MergedGemm()
