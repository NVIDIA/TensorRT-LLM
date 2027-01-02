# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 GEMM strategy specialization for the MiniMax-H3 SM100 Ulysses-8 target."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..components.linear import Linear
from ..components.linear_strategies import H3Bf16LinearStrategy
from ..ops.linear import (
    H3_TO_OUT_K,
    H3_TO_OUT_MAX_ROWS,
    H3_TO_OUT_MIN_ROWS,
    H3_TO_OUT_N,
    prefer_cublaslt_bf16_gemm,
    register_h3_to_out_tunable_tactic,
)


class H3U8Bf16LinearStrategy(H3Bf16LinearStrategy):
    """Ulysses-8 BF16 strategy preferring cuBLASLt + pinned ``to_out`` TunableOp tactic."""

    def forward(
        self, linear: Linear, x: torch.Tensor | tuple, bias: torch.Tensor | None
    ) -> torch.Tensor:
        assert isinstance(x, torch.Tensor)
        if prefer_cublaslt_bf16_gemm(linear.in_features, linear.out_features, x):
            if (
                linear.out_features == H3_TO_OUT_N
                and linear.in_features == H3_TO_OUT_K
                and not torch.compiler.is_compiling()
            ):
                rows = x.shape[0] if x.ndim == 2 else x.numel() // x.shape[-1]
                if H3_TO_OUT_MIN_ROWS <= rows <= H3_TO_OUT_MAX_ROWS:
                    register_h3_to_out_tunable_tactic(rows)
            return F.linear(x, linear.weight, bias)
        return super().forward(linear, x, bias)


def install_u8_linear_strategy(linear: Linear) -> None:
    """Replace an unquantized BF16 ``Linear``'s strategy with ``H3U8Bf16LinearStrategy``."""
    if isinstance(linear.strategy, H3Bf16LinearStrategy) and not isinstance(
        linear.strategy, H3U8Bf16LinearStrategy
    ):
        linear.strategy = H3U8Bf16LinearStrategy(linear)
