# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL NVFP4 dense persistent GEMM + SwiGLU epilogue (``trtllm::cute_dsl_nvfp4_dense_gemm_swiglu_blackwell``)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import (
    GemmWeightLayout,
    GemmWeights,
    assert_gemm_weights_match_layout,
    build_nvfp4_gemm_weight_layout,
)
from tensorrt_llm._torch.utils import unswizzle_sf

from .._op import Arch, Cell, OpWrapper

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _dequant_nvfp4_swizzled(packed: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    rows, half_k = packed.shape
    k = half_k * 2
    u8 = packed.view(torch.uint8)
    table = _E2M1.to(u8.device)
    lo = (u8 & 0xF).long()
    hi = ((u8 >> 4) & 0xF).long()
    lo_v = torch.where((lo & 8) != 0, -table[lo & 7], table[lo & 7])
    hi_v = torch.where((hi & 8) != 0, -table[hi & 7], table[hi & 7])
    vals = torch.stack((lo_v, hi_v), dim=-1).reshape(rows, k)
    pad_rows = (rows + 127) // 128 * 128
    sf_lin = (
        unswizzle_sf(sf, pad_rows, k)[:rows].view(torch.uint8).view(torch.float8_e4m3fn).float()
    )
    return vals * sf_lin.repeat_interleave(16, dim=-1)


class CuteDslNvfp4DenseGemmSwigluBlackwell(OpWrapper):
    """Fused NVFP4 dense GEMM + SwiGLU activation ``[M, inter]`` BF16 for Blackwell.

    Expects ``weight [2 * inter, K / 2]`` (and its ``weight_scale``) to be gate/up-interleaved
    along dim 0 with ``group_size=64`` (matching ``GatedMLP``'s NVFP4 storage).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=64 small-M BF16-out dense SwiGLU projection (K=256, inter=512)",
            spec=dict(m=64, k=256, inter=512),
        ),
        Cell(
            why="M=128 tile boundary dense SwiGLU projection (K=256, inter=512)",
            spec=dict(m=128, k=256, inter=512),
        ),
        Cell(
            why="M=256 prefill dense SwiGLU projection (K=512, inter=1024)",
            spec=dict(m=256, k=512, inter=1024),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_swiglu_blackwell``. Requires ``input
    [M, K / 2]`` and interleaved ``weight [2 * inter, K / 2]`` (packed NVFP4), ``inter % 64 == 0``,
    ``K % 128 == 0``, 128x4 swizzled E4M3 scales, FP32 scalar ``alpha``, and ``output_dtype ==
    torch.bfloat16``.
    """

    @staticmethod
    def weight_layout(*, interleave_group: int = 64) -> GemmWeightLayout:
        """Expected ``GemmWeightLayout`` (group-64 interleaved ``[up ; gate]`` NVFP4 + 128x4 scales)."""
        return build_nvfp4_gemm_weight_layout(
            is_swiglu=True, interleave_group=interleave_group, k_align=128, ptr_align=16
        )

    def __call__(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        input_scale: torch.Tensor,
        weight_scale: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
            if alpha is None:
                alpha = weights.alpha
        assert weight is not None and weight_scale is not None and alpha is not None, (
            "weight, weight_scale, and alpha (or GemmWeights bundle) are required"
        )
        return torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_swiglu_blackwell(
            input,
            weight,
            input_scale,
            weight_scale,
            alpha,
            output_dtype,
            use_tvm_ffi,
        )

    def reference(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        input_scale: torch.Tensor,
        weight_scale: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        del use_tvm_ffi
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
            if alpha is None:
                alpha = weights.alpha
        assert weight is not None and weight_scale is not None and alpha is not None
        a = _dequant_nvfp4_swizzled(input, input_scale)
        b_il = _dequant_nvfp4_swizzled(weight, weight_scale)
        n2, k = b_il.shape
        inter = n2 // 2
        b_blocks = b_il.view(inter // 64, 2, 64, k)
        w_up = b_blocks[:, 0].reshape(inter, k)
        w_gate = b_blocks[:, 1].reshape(inter, k)
        up = (a @ w_up.t()) * alpha.float()
        gate = (a @ w_gate.t()) * alpha.float()
        return (up * F.silu(gate)).to(output_dtype)

    def is_valid(
        self,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        input_scale: torch.Tensor,
        weight_scale: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> None:
        del use_tvm_ffi
        if weights is not None and alpha is None:
            alpha = weights.alpha
        assert input.dim() == 2, "input must be 2D"
        m, half_k = input.shape
        k = half_k * 2
        assert m > 0 and k % 128 == 0, f"requires positive M and K % 128 == 0, got ({m}, {k})"
        assert output_dtype == torch.bfloat16, f"output_dtype must be bfloat16, got {output_dtype}"
        assert alpha is not None and alpha.dtype == torch.float32 and alpha.numel() >= 1
        assert input.is_cuda and input.is_contiguous() and input.data_ptr() % 16 == 0
        assert (
            input_scale.is_cuda and input_scale.is_contiguous() and input_scale.data_ptr() % 16 == 0
        )
        expected_layout = CuteDslNvfp4DenseGemmSwigluBlackwell.weight_layout()
        assert_gemm_weights_match_layout(
            expected_layout,
            weight=weight,
            weight_scale=weight_scale,
            hidden_size=k,
            weights=weights,
        )


cute_dsl_nvfp4_dense_gemm_swiglu_blackwell = CuteDslNvfp4DenseGemmSwigluBlackwell()
