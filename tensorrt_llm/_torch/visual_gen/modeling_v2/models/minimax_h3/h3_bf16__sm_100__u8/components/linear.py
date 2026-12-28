# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._utils import get_sm_version

from ...components.linear import Linear as _BaseLinear
from ...components.linear import TensorParallelSubgroup, projection_shard_bounds, shard_bounds
from ...components.linear import TensorParallelSum as _BaseTensorParallelSum
from ..ops.linear import (
    H3_TO_OUT_K,
    H3_TO_OUT_MAX_ROWS,
    H3_TO_OUT_MIN_ROWS,
    H3_TO_OUT_N,
    cublaslt_pinned_bf16_linear,
    h3_cublaslt_pin_active,
    register_h3_to_out_tunable_tactic,
)

_U8_CUBLASLT_BF16_OUT_FEATURES = 5376
_U8_CUBLASLT_BF16_IN_FEATURES = frozenset((7168, 14336))
_U8_CUBLASLT_BF16_MIN_ROWS = 1024
_U8_CUBLASLT_BF16_MAX_ROWS = 65536


def prefer_cublaslt_bf16_gemm(in_features: int, out_features: int, x: torch.Tensor) -> bool:
    """Return True when SM100 BF16 GEMM should use pinned cuBLASLt instead of QuACK."""
    if (
        out_features != _U8_CUBLASLT_BF16_OUT_FEATURES
        or in_features not in _U8_CUBLASLT_BF16_IN_FEATURES
        or x.ndim < 2
        or x.shape[-1] == 0
        or not x.is_cuda
        or not torch.cuda.is_available()
        or get_sm_version() != 100
    ):
        return False
    rows = (
        x.shape[0]
        if x.ndim == 2
        else (x.shape[0] * x.shape[1] if x.ndim == 3 else x.numel() // x.shape[-1])
    )
    return _U8_CUBLASLT_BF16_MIN_ROWS <= rows <= _U8_CUBLASLT_BF16_MAX_ROWS


class TensorParallelSum(_BaseTensorParallelSum):
    """Target-local TensorParallelSum exposing ``process_group`` for TP text encoder helpers."""

    @property
    def process_group(self):
        return self._process_group


class Linear(_BaseLinear):
    """U8 BF16 SM100 Linear using pinned cuBLASLt BF16 GEMM dispatch."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.use_cublaslt_pinned_bf16 = self._cublaslt_pinned_bf16_eligible()

    def _cublaslt_pinned_bf16_eligible(self) -> bool:
        has_active_bias = self.has_bias and (self.tp_mode != "row" or self.tp_rank == 0)
        return bool(
            not self.has_any_quant
            and not has_active_bias
            and h3_cublaslt_pin_active(self.in_features, self.out_features)
        )

    def _prefer_cublaslt_bf16_gemm(self, x: torch.Tensor) -> bool:
        return prefer_cublaslt_bf16_gemm(self.in_features, self.out_features, x)

    def disable_quantization(self):
        super().disable_quantization()
        self.use_cublaslt_pinned_bf16 = self._cublaslt_pinned_bf16_eligible()

    def forward(self, x: torch.Tensor | tuple) -> torch.Tensor:
        if (
            isinstance(x, torch.Tensor)
            and not self.has_any_quant
            and self._prefer_cublaslt_bf16_gemm(x)
        ):
            bias = self.bias if self.tp_mode != "row" or self.tp_rank == 0 else None
            if (
                self.use_cublaslt_pinned_bf16
                and bias is None
                and x.dtype == torch.bfloat16
                and self.weight.dtype == torch.bfloat16
                and x.shape[-1] == self.in_features
            ):
                y = cublaslt_pinned_bf16_linear(x, self.weight)
            else:
                if (
                    not torch.compiler.is_compiling()
                    and bias is None
                    and x.dtype == torch.bfloat16
                    and self.weight.dtype == torch.bfloat16
                ):
                    rows = (
                        x.shape[0]
                        if x.ndim == 2
                        else (x.shape[0] * x.shape[1] if x.ndim == 3 else x.numel() // x.shape[-1])
                    )
                    if (
                        self.in_features == H3_TO_OUT_K
                        and self.out_features == H3_TO_OUT_N
                        and x.shape[-1] == H3_TO_OUT_K
                        and H3_TO_OUT_MIN_ROWS <= rows <= H3_TO_OUT_MAX_ROWS
                    ):
                        register_h3_to_out_tunable_tactic(rows)
                y = F.linear(x, self.weight, bias)
            if self.all_reduce is not None:
                y = self.all_reduce(y)
            return y
        return super().forward(x)


__all__ = [
    "Linear",
    "TensorParallelSubgroup",
    "TensorParallelSum",
    "prefer_cublaslt_bf16_gemm",
    "projection_shard_bounds",
    "shard_bounds",
]
