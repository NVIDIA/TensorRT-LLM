# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM prequantized FP8 block-scale Swap-AB GEMM (`trtllm::fp8_prequantized_swap_ab_gemm`)."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import (
    GemmWeightLayout,
    GemmWeights,
    assert_gemm_weights_match_layout,
    build_fp8_deepgemm_ue8m0_weight_layout,
)

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul


def _per_element_scale(scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    shifts = torch.tensor((0, 8, 16, 24), dtype=torch.int32, device=scale.device)
    exponent = ((scale.unsqueeze(-1) >> shifts) & 0xFF).reshape(rows, -1)[:, : k // 128]
    return (exponent << 23).view(torch.float32).repeat_interleave(128, dim=1)


class Fp8PrequantizedSwapAbGemm(OpWrapper):
    """``(activation * a_scale) @ (weight * w_scale).T`` via DeepGEMM ``fp8_gemm_nt``.

    ``activation`` is ``float8_e4m3fn [M, K]`` paired with packed ``int32`` MN-major 1x128 UE8M0
    scales (from ``fp8_quantize_1x128_packed_ue8m0(..., use_r128c4_layout=False)`` or
    ``silu_and_mul_fp8_quantize_1x128_packed_ue8m0``). ``weight`` is ``float8_e4m3fn [N, K]``
    with packed ``int32`` MN-major 128x128 UE8M0 scales.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=1 decode row, 128-aligned K",
            spec=dict(m=1, n=1024, k=4096, disable_ue8m0_cast=True),
        ),
        Cell(
            why="M=17 crossing 16-row DeepGEMM tile window, K=768 partial int32 scale word",
            spec=dict(m=17, n=1536, k=768, disable_ue8m0_cast=True),
        ),
        Cell(
            why="M=256 prefill-sized batch, disable_ue8m0_cast=False on packed int32 scales",
            spec=dict(m=256, n=2048, k=4096, disable_ue8m0_cast=False),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.fp8_prequantized_swap_ab_gemm`` (DeepGEMM ``fp8_gemm_nt``).
    Requires ``output_dtype == torch.bfloat16``, ``K % 128 == 0``, ``N % 128 == 0``, and
    MN-major ``int32`` packed UE8M0 scales (``scale.stride(-2) == 1`` when ``rows > 1``).
    """

    @staticmethod
    def weight_layout() -> GemmWeightLayout:
        """Expected ``GemmWeightLayout`` (E4M3 ``[N, K]`` + MN-major packed int32 UE8M0 scales)."""
        return build_fp8_deepgemm_ue8m0_weight_layout(n_align=128, k_align=128, ptr_align=1)

    def __call__(
        self,
        activation: torch.Tensor,
        activation_scale: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        disable_ue8m0_cast: bool = False,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
        assert weight is not None and weight_scale is not None, (
            "weight and weight_scale (or GemmWeights bundle) are required"
        )
        return torch.ops.trtllm.fp8_prequantized_swap_ab_gemm(
            activation,
            activation_scale,
            weight,
            weight_scale,
            output_dtype=output_dtype,
            disable_ue8m0_cast=disable_ue8m0_cast,
        )

    def reference(
        self,
        activation: torch.Tensor,
        activation_scale: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        disable_ue8m0_cast: bool = False,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        del disable_ue8m0_cast
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
        assert weight is not None and weight_scale is not None
        m, k = activation.shape
        n = weight.shape[0]
        a = activation.float() * _per_element_scale(activation_scale, m, k)
        w = weight.float() * _per_element_scale(weight_scale, n, k)
        with true_fp32_matmul():
            return (a @ w.t()).to(output_dtype)

    def is_valid(
        self,
        activation: torch.Tensor,
        activation_scale: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        disable_ue8m0_cast: bool = False,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> None:
        del disable_ue8m0_cast
        assert output_dtype == torch.bfloat16, f"requires bfloat16 output, got {output_dtype}"
        assert activation.dim() == 2, "activation must be 2D"
        m, k = activation.shape
        assert min(m, k) > 0 and k % 128 == 0, (
            f"requires positive M and K % 128 == 0, got ({m}, {k})"
        )
        assert activation.dtype == torch.float8_e4m3fn
        assert activation_scale.dtype == torch.int32, (
            "activation_scale and weight_scale must be packed int32 UE8M0 tensors"
        )
        assert activation_scale.dim() == 2 and activation.stride(-1) == 1
        assert activation.is_cuda and activation_scale.is_cuda
        expected_layout = Fp8PrequantizedSwapAbGemm.weight_layout()
        assert_gemm_weights_match_layout(
            expected_layout,
            weight=weight,
            weight_scale=weight_scale,
            hidden_size=k,
            weights=weights,
        )


fp8_prequantized_swap_ab_gemm = Fp8PrequantizedSwapAbGemm()
