# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``x @ weight.T`` for an FP8 block-scaled weight on SM120: per-token UE8M0 activation
quantization, then the 128x128 block-scaled GEMM.

The weight is the checkpoint's e4m3 ``[N, K]`` with fp32 ``[ceil(N/128), ceil(K/128)]`` block
scales, re-smoothed once at load to power-of-two scales (`resmooth_weight`) because the SM120
kernel reads UE8M0 scales.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm.quantization.utils.fp8_utils import (
    inverse_transform_sf,
    per_token_quant_and_transform,
    resmooth_to_fp8_e8m0,
    transform_sf_into_required_layout,
)

BLOCK = 128


def resmooth_weight(
    weight: torch.Tensor, weight_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load-time: re-quantize ``weight`` (e4m3 ``[N, K]``) so every 128x128 block scale is a
    power of two. Returns the new ``(weight, weight_scale)``, the scale still fp32
    ``[ceil(N/128), K/128]`` (what `dequantize_weight` reads); `kernel_scale` packs it for the GEMM."""
    return resmooth_to_fp8_e8m0(weight, weight_scale)


def kernel_scale(weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """Load-time: the re-smoothed fp32 scales in the int32 UE8M0 layout the GEMM reads."""
    return transform_sf_into_required_layout(
        weight_scale, mn=weight.shape[0], k=weight.shape[1], recipe=(1, 128, 128), is_sfa=False
    )


def dequantize_weight(weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """fp32 ``[N, K]`` from the e4m3 weight and its 128x128 block scales."""
    n, k = weight.shape
    s = weight_scale.repeat_interleave(BLOCK, 0)[:n].repeat_interleave(BLOCK, 1)[:, :k]
    return weight.float() * s


def supports(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> bool:
    n, k = weight.shape
    return (
        torch.cuda.get_device_capability() == (12, 0)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.dim() == 2
        and x.shape[1] == k
        and weight.dtype == torch.float8_e4m3fn
        and weight_scale.dtype == torch.int32
        and k % BLOCK == 0
    )


def _cell(why: str, m: int, n: int, k: int) -> Cell:
    return Cell(why=why, spec=dict(m=m, n=n, k=k))


class Fp8BlockScaleMm(OpWrapper):
    """``x`` bf16 ``[M, K]`` (dense), ``weight`` e4m3 ``[N, K]``, ``weight_scale`` the
    `kernel_scale` int32 UE8M0 layout of re-smoothed scales; a fresh bf16 ``[M, N]``."""

    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        _cell("decode M=1, per-rank in_proj_qkvz (4096 rows)", 1, 4096, 5120),
        _cell("decode M=4, MTP-3 verify of one request", 4, 4096, 5120),
        _cell("decode M=8, two requests", 8, 4096, 5120),
        _cell("per-rank MLP gate_up, M=4", 4, 8704, 5120),
        _cell("per-rank MLP down, M=4 (K=4352)", 4, 5120, 4352),
        _cell("prefill, M=2048", 2048, 4096, 5120),
    )

    note = """
    Metadata consumed: none.

    Preconditions: SM120, bf16 dense `x`, K a multiple of 128, `weight_scale` re-smoothed to powers of
    two (`resmooth_weight`). `supports` states them; the op does not check them.

    Numerics: activation quantized per token per 128 columns to e4m3 with a power-of-two scale, then the
    block-scaled GEMM; the reference is the exact fp32 product of the dequantized operands, so the
    tolerance covers the activation's e4m3 rounding.
    """

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        xq, xs = per_token_quant_and_transform(x)
        return torch.ops.trtllm.fp8_block_scaling_gemm(xq, weight, xs, weight_scale)

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        """fp32 product with the weight dequantized from its packed scales."""
        n, k = weight.shape
        grid = inverse_transform_sf(weight_scale, n, k)
        with true_fp32_matmul():
            return (x.float() @ dequantize_weight(weight, grid).t()).to(x.dtype)

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> None:
        assert supports(x, weight, weight_scale), (
            "x must be dense bf16 [M, K] on SM120 with K a multiple of 128 and a matching "
            "fp32 block-scale grid"
        )


fp8_block_scale_mm = Fp8BlockScaleMm()
