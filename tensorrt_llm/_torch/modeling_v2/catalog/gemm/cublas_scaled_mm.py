# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 per-tensor scaled GEMM with optional bias, tanh-GELU epilogue, and e4m3 output via cuBLASLt."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import (
    GemmWeightLayout,
    GemmWeights,
    assert_gemm_weights_match_layout,
    build_fp8_per_tensor_col_major_weight_layout,
)

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul

_E4M3_MAX = 448.0


class CublasScaledMm(OpWrapper):
    """`(mat_a * scale_a) @ (mat_b * scale_b) (+ bias)`, optional tanh-GELU, optional e4m3 output.

    `mat_a` is row-major `[M, K]` float8_e4m3fn; `mat_b` is column-major `[K, N]`
    float8_e4m3fn (e.g. a stored `[N, K]` weight's `.t()`). `scale_a` and `scale_b` are
    scalar float32 `[1]` per-tensor scales. With `epilogue=1`, applies `F.gelu(..., approximate="tanh")`
    after the optional `bias`. When `out_dtype == torch.float8_e4m3fn`, `d_scale` (`[1]`
    float32) scales the result before saturating to e4m3.

    Fusion boundary: scaled FP8 matmul, optional bias, optional tanh-GELU, and optional output quant.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="default epilogue, decode 1 token, bf16 out, no bias",
            spec=dict(m=1, k=4096, n=2560, out_dtype=torch.bfloat16, bias=False, epilogue=0),
        ),
        Cell(
            why="SM103 exact-m LUT config (m=224), bf16 out, no bias",
            spec=dict(m=224, k=4096, n=2560, out_dtype=torch.bfloat16, bias=False, epilogue=0),
        ),
        Cell(
            why="prefill m=2048, fp16 out, no bias",
            spec=dict(m=2048, k=2048, n=1536, out_dtype=torch.float16, bias=False, epilogue=0),
        ),
        Cell(
            why="default epilogue with bf16 bias, m=65 (non-tile row count)",
            spec=dict(m=65, k=3072, n=2048, out_dtype=torch.bfloat16, bias=True, epilogue=0),
        ),
        Cell(
            why="tanh-GELU + bias epilogue to bf16, m=33",
            spec=dict(m=33, k=3072, n=3072, out_dtype=torch.bfloat16, bias=True, epilogue=1),
        ),
        Cell(
            why="tanh-GELU + bias epilogue quantized via d_scale to e4m3, m=129",
            spec=dict(m=129, k=3072, n=3072, out_dtype=torch.float8_e4m3fn, bias=True, epilogue=1),
        ),
    )

    note = """
    Preconditions enforced by the op: CUDA 2-D float8_e4m3fn `mat_a` `[M, K]` (unit
    column stride) and `mat_b` `[K, N]` (unit row stride, `mat_b.stride(1) % 16 == 0`);
    `epilogue` in `{0, 1}`; `d_scale` float32 `[1]` iff `out_dtype == float8_e4m3fn`.

    Silent hazards guarded in `is_valid`:
    - `scale_a` or `scale_b` with `numel() != 1`: `cublas_scaled_mm_out` allows `[M]` /
      `[N]` shapes on the default path, but `setScaleDescriptors` only binds scalar
      pointers, silently applying `[0]` to every row/column
    - non-dense outer strides (`mat_a.stride(0) != K` or `mat_b.stride(1) != K`) on the
      `epilogue == 0` and `d_scale is None` path: `cublas_gemm_caller` passes `K` as
      `lda`/`ldb` instead of reading tensor strides
    """

    @staticmethod
    def weight_layout(*, bias_dtype: Optional[torch.dtype] = None) -> GemmWeightLayout:
        """Expected ``GemmWeightLayout`` (column-major E4M3 ``mat_b [K, N]`` + FP32 scalar ``scale_b``)."""
        return build_fp8_per_tensor_col_major_weight_layout(bias_dtype=bias_dtype)

    def __call__(
        self,
        mat_a: torch.Tensor,
        mat_b: Optional[torch.Tensor],
        scale_a: torch.Tensor,
        scale_b: Optional[torch.Tensor],
        bias: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        output_buffer_kind: int = 0,
        group: Optional[list[int]] = None,
        epilogue: int = 0,
        d_scale: Optional[torch.Tensor] = None,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            mat_b = weights.weight
            scale_b = weights.alpha if weights.alpha is not None else weights.weight_scale
            if bias is None:
                bias = weights.bias
        assert mat_b is not None and scale_b is not None, (
            "mat_b and scale_b (or GemmWeights bundle) are required"
        )
        return torch.ops.trtllm.cublas_scaled_mm(
            mat_a,
            mat_b,
            scale_a,
            scale_b,
            bias,
            out_dtype,
            output_buffer_kind,
            group,
            epilogue,
            d_scale,
        )

    def reference(
        self,
        mat_a: torch.Tensor,
        mat_b: Optional[torch.Tensor],
        scale_a: torch.Tensor,
        scale_b: Optional[torch.Tensor],
        bias: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        output_buffer_kind: int = 0,
        group: Optional[list[int]] = None,
        epilogue: int = 0,
        d_scale: Optional[torch.Tensor] = None,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        """True-fp32 scaled product, optional bias, optional tanh-GELU, optional d_scale -> out_dtype."""
        del output_buffer_kind, group
        if weights is not None:
            mat_b = weights.weight
            scale_b = weights.alpha if weights.alpha is not None else weights.weight_scale
            if bias is None:
                bias = weights.bias
        assert mat_b is not None and scale_b is not None
        with true_fp32_matmul():
            acc = (mat_a.float() * scale_a.float().reshape(())) @ (
                mat_b.float() * scale_b.float().reshape(())
            )
        if bias is not None:
            acc = acc + bias.float()
        if epilogue == 1:
            acc = F.gelu(acc, approximate="tanh")
        dt = out_dtype or mat_a.dtype
        if dt == torch.float8_e4m3fn:
            assert d_scale is not None
            return (acc * d_scale.float().reshape(())).clamp(-_E4M3_MAX, _E4M3_MAX).to(dt)
        return acc.to(dt)

    def is_valid(
        self,
        mat_a: torch.Tensor,
        mat_b: Optional[torch.Tensor],
        scale_a: torch.Tensor,
        scale_b: Optional[torch.Tensor],
        bias: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        output_buffer_kind: int = 0,
        group: Optional[list[int]] = None,
        epilogue: int = 0,
        d_scale: Optional[torch.Tensor] = None,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> None:
        del output_buffer_kind, group
        if weights is not None:
            mat_b = weights.weight
            scale_b = weights.alpha if weights.alpha is not None else weights.weight_scale
            if bias is None:
                bias = weights.bias
        assert mat_b is not None and scale_b is not None, (
            "mat_b and scale_b (or GemmWeights bundle) are required"
        )
        assert scale_a.numel() == 1 and scale_b.numel() == 1, (
            "scale_a and scale_b must be scalar [1] per-tensor scales; vector scales only read [0]"
        )
        assert scale_a.dtype == torch.float32 and scale_b.dtype == torch.float32, (
            "scale_a and scale_b must have dtype torch.float32"
        )
        expected_layout = CublasScaledMm.weight_layout(
            bias_dtype=bias.dtype if bias is not None else None
        )
        assert_gemm_weights_match_layout(
            expected_layout,
            weight=mat_b,
            weight_scale=scale_b,
            bias=bias,
            hidden_size=mat_a.shape[1],
            out_features=mat_b.shape[1],
            weights=weights,
        )
        if epilogue == 0 and d_scale is None:
            k = mat_a.shape[1]
            assert mat_a.shape[0] <= 1 or mat_a.stride(0) == k, (
                f"mat_a outer stride {mat_a.stride(0)} must equal K={k} on default path"
            )
            assert mat_b.shape[1] <= 1 or mat_b.stride(1) == k, (
                f"mat_b outer stride {mat_b.stride(1)} must equal K={k} on default path"
            )


cublas_scaled_mm = CublasScaledMm()
