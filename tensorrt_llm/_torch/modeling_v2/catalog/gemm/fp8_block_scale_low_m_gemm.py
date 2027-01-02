# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Low-M BF16 x UE8M0 block-scale FP8 GEMM (`trtllm::fp8_block_scale_low_m_gemm`)."""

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

_MAX_M = 256


def _unpack_weight_scales(weight_scale: torch.Tensor, n: int, k: int) -> torch.Tensor:
    shifts = torch.tensor((0, 8, 16, 24), dtype=torch.int32, device=weight_scale.device)
    exp = ((weight_scale.unsqueeze(-1) >> shifts) & 0xFF).reshape(n, -1)[:, : k // 128]
    return (exp << 23).view(torch.float32).repeat_interleave(128, dim=1)


class Fp8BlockScaleLowMGemm(OpWrapper):
    """``bf16((input (* gate)) @ dequant(weight, weight_scale).T)`` (+ optional ``sigmoid``).

    ``input`` is BF16 ``[M, K]`` (``1 <= M <= 256``), ``weight`` is ``float8_e4m3fn [N, K]``,
    and ``weight_scale`` is packed ``int32`` UE8M0 scales (``pack_block_scale_from_mxfp8_layout``
    or ``transform_sf_into_required_layout(..., recipe=(1, 128, 128), is_sfa=False)``).
    Quantizes activations internally to MXFP8 (1x32 UE8M0) in-kernel.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="M=1 decode row without gate or sigmoid", spec=dict(m=1, n=512, k=2048)),
        Cell(
            why="M=8 with gate multiplication (sigmoid_gate * input)",
            spec=dict(m=8, n=512, k=4096, use_gate=True),
        ),
        Cell(
            why="M=32 with fused sigmoid output epilogue",
            spec=dict(m=32, n=512, k=2048, use_sigmoid=True),
        ),
        Cell(
            why="M=128 mid-M regime",
            spec=dict(m=128, n=1024, k=2048),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.fp8_block_scale_low_m_gemm``. Supports ``1 <= M <= 256``,
    ``K % 128 == 0``, ``N % 128 == 0``, contiguous BF16 ``input``, contiguous E4M3 ``weight``,
    and MN-major ``int32`` ``weight_scale``.
    """

    @staticmethod
    def weight_layout() -> GemmWeightLayout:
        """Expected ``GemmWeightLayout`` (E4M3 ``[N, K]`` + MN-major packed int32 UE8M0 scales)."""
        return build_fp8_deepgemm_ue8m0_weight_layout(n_align=128, k_align=128, ptr_align=1)

    def __call__(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        gate: Optional[torch.Tensor] = None,
        sigmoid: bool = False,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
        assert weight is not None and weight_scale is not None, (
            "weight and weight_scale (or GemmWeights bundle) are required"
        )
        return torch.ops.trtllm.fp8_block_scale_low_m_gemm(
            input,
            weight,
            weight_scale,
            gate=gate,
            sigmoid=sigmoid,
        )

    def reference(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        gate: Optional[torch.Tensor] = None,
        sigmoid: bool = False,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
        assert weight is not None and weight_scale is not None
        n, k = weight.shape
        x = input.float() if gate is None else (input.float() * gate.float())
        w = weight.float() * _unpack_weight_scales(weight_scale, n, k)
        with true_fp32_matmul():
            out = x @ w.t()
        if sigmoid:
            out = torch.sigmoid(out)
        return out.to(torch.bfloat16)

    def is_valid(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        gate: Optional[torch.Tensor] = None,
        sigmoid: bool = False,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> None:
        del sigmoid
        assert input.dim() == 2, "input must be 2D"
        m, k = input.shape
        assert 0 < m <= _MAX_M, f"requires 1 <= M <= {_MAX_M}, got {m}"
        assert k > 0 and k % 128 == 0, f"requires K % 128 == 0, got {k}"
        assert input.dtype == torch.bfloat16
        assert input.is_cuda and input.is_contiguous()
        if gate is not None:
            assert gate.shape == input.shape and gate.dtype == torch.bfloat16, (
                f"gate.shape {tuple(gate.shape)} / dtype {gate.dtype} must match input "
                f"{tuple(input.shape)} bfloat16"
            )
            assert gate.is_cuda and gate.is_contiguous()
        expected_layout = Fp8BlockScaleLowMGemm.weight_layout()
        assert_gemm_weights_match_layout(
            expected_layout,
            weight=weight,
            weight_scale=weight_scale,
            hidden_size=k,
            weights=weights,
        )


fp8_block_scale_low_m_gemm = Fp8BlockScaleLowMGemm()
