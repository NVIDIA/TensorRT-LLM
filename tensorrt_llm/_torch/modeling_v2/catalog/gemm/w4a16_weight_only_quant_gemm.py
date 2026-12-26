# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUTLASS W4A16 (INT4 weight-only) GEMM (`trtllm::weight_only_quant_gemm`)."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import (
    GemmWeightLayout,
    GemmWeights,
    assert_gemm_weights_match_layout,
    build_w4a16_weight_only_gemm_weight_layout,
)

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul

_WEIGHT_DTYPE = torch.quint4x2


class W4a16WeightOnlyQuantGemm(OpWrapper):
    """``activation @ dequant(weight, weight_scale)`` for BF16/FP16 activations and INT4 weights.

    Wraps ``torch.ops.trtllm.weight_only_quant_gemm`` fixed to ``torch.quint4x2`` (W4A16)
    per-column weight quantization: ``weight`` is the CUTLASS-preprocessed ``int8`` tensor
    produced by ``_symmetric_quantize_last_axis_of_batched_matrix(..., torch.quint4x2)``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode M=7 BF16 x INT4 weight-only projection",
            spec=dict(m=7, k=2048, n=1024, dtype=torch.bfloat16),
        ),
        Cell(
            why="mid-batch M=64 FP16 x INT4 weight-only projection",
            spec=dict(m=64, k=4096, n=1024, dtype=torch.float16),
        ),
        Cell(
            why="prefill M=512 BF16 x INT4 weight-only projection",
            spec=dict(m=512, k=1024, n=1024, dtype=torch.bfloat16),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.weight_only_quant_gemm`` with ``weight_dtype=torch.quint4x2``.
    Because ``weight`` is packed in CUTLASS's tile-interleaved INT4 layout, ``reference``
    raises ``NotImplementedError`` and the unit test computes the exact FP32 reference from
    the unpacked INT8 weights prior to CUTLASS packing.
    """

    @staticmethod
    def weight_layout(*, act_dtype: torch.dtype = torch.bfloat16) -> GemmWeightLayout:
        """Expected ``GemmWeightLayout`` (CUTLASS preprocessed W4A16 ``int8 [K, N/2]`` + ``[N]`` scales)."""
        return build_w4a16_weight_only_gemm_weight_layout(
            act_dtype=act_dtype, n_align=64, k_align=64
        )

    def __call__(
        self,
        activation: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype | None = None,
        output_buffer_kind: int = 0,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
        assert weight is not None and weight_scale is not None, (
            "weight and weight_scale (or GemmWeights bundle) are required"
        )
        out_dt = output_dtype if output_dtype is not None else activation.dtype
        return torch.ops.trtllm.weight_only_quant_gemm(
            activation,
            weight,
            _WEIGHT_DTYPE,
            weight_scale,
            out_dt,
            output_buffer_kind,
        )

    def reference(
        self,
        activation: torch.Tensor,
        weight_unpacked: torch.Tensor,
        weight_scale: Optional[torch.Tensor] = None,
        output_dtype: torch.dtype | None = None,
        output_buffer_kind: int = 0,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        """Documented mirroring exception: takes unpacked ``int8`` ``[K, N]`` weights before CUTLASS packing."""
        del output_buffer_kind
        if weights is not None and weight_scale is None:
            weight_scale = weights.weight_scale
        assert weight_scale is not None
        out_dt = output_dtype if output_dtype is not None else activation.dtype
        with true_fp32_matmul():
            return (activation.float() @ (weight_unpacked.float() * weight_scale.float())).to(
                out_dt
            )

    def is_valid(
        self,
        activation: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype | None = None,
        output_buffer_kind: int = 0,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> None:
        del output_buffer_kind
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
        assert activation.dim() == 2, "activation must be 2D"
        m, k = activation.shape
        assert min(m, k) > 0 and k % 64 == 0, f"requires K % 64 == 0 and M > 0, got ({m}, {k})"
        assert activation.dtype in (torch.bfloat16, torch.float16)
        out_dt = output_dtype if output_dtype is not None else activation.dtype
        assert out_dt == activation.dtype, "output_dtype must match activation.dtype"
        assert activation.is_cuda and activation.is_contiguous()
        assert weight is not None and weight_scale is not None
        assert weight_scale.dtype == activation.dtype, (
            f"weight_scale dtype {weight_scale.dtype} must match activation {activation.dtype}"
        )
        expected_layout = W4a16WeightOnlyQuantGemm.weight_layout(act_dtype=activation.dtype)
        assert_gemm_weights_match_layout(
            expected_layout,
            weight=weight,
            weight_scale=weight_scale,
            hidden_size=k,
            out_features=weight_scale.shape[0],
            weights=weights,
        )


w4a16_weight_only_quant_gemm = W4a16WeightOnlyQuantGemm()
