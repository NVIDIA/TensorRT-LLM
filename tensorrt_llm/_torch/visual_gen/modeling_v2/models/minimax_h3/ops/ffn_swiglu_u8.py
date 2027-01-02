# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for MiniMax-H3 Ulysses-8 specialized SM100 CuTe-DSL FFN SwiGLU."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..kernels.ffn_swiglu_cute_u8 import (
    I_DIM,
    K_DIM,
    ffn_swiglu_cute_u8,
    ffn_swiglu_cute_u8_available,
    ffn_swiglu_cute_u8_rows_ok,
    ffn_swiglu_cute_u8_shape_ok,
)
from .ffn_swiglu import h3_gate_up_swiglu


class H3U8GateUpSwiGLU(OpWrapper):
    """Ulysses-8 SM100 CuTe-DSL L2-aware fused ``gate_up_proj + SwiGLU`` with shared fallback."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Ulysses-8 sharded MiniMax-H3 FFN shape (SM100 CuTe-DSL L2-aware kernel)",
            dict(tokens=4720, hidden=K_DIM, intermediate=I_DIM),
        ),
    )

    def available(self, device: torch.device | None = None) -> bool:
        return ffn_swiglu_cute_u8_available() or h3_gate_up_swiglu.available(device)

    def supports_projection(self, proj) -> bool:
        has_bias = (
            proj.has_bias if hasattr(proj, "has_bias") else getattr(proj, "bias", None) is not None
        )
        if proj.has_any_quant or proj.tp_size != 1 or has_bias:
            return False
        if hasattr(proj, "in_features") and hasattr(proj, "out_features"):
            in_features, out_features = proj.in_features, proj.out_features
        else:
            out_features, in_features = proj.weight.shape
        if out_features % 2 != 0:
            return False
        return ffn_swiglu_cute_u8_shape_ok(
            (out_features, in_features), in_features
        ) or h3_gate_up_swiglu.supports_projection(proj)

    def can_use_u8(self, x: torch.Tensor, weight: torch.Tensor) -> bool:
        rows = x.shape[0] if x.ndim == 2 else (x.numel() // x.shape[-1] if x.shape[-1] else 0)
        return (
            ffn_swiglu_cute_u8_available()
            and ffn_swiglu_cute_u8_shape_ok(weight.shape, x.shape[-1])
            and ffn_swiglu_cute_u8_rows_ok(rows)
        )

    def can_use(self, *, enabled: bool, weight: torch.Tensor, x: torch.Tensor) -> bool:
        if (
            not enabled
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or weight.device != x.device
        ):
            return False
        if self.can_use_u8(x, weight):
            return True
        return h3_gate_up_swiglu.can_use(enabled=enabled, weight=weight, x=x)

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.can_use_u8(x, weight):
            return ffn_swiglu_cute_u8(x, weight)
        return h3_gate_up_swiglu(x, weight)

    def reference(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return h3_gate_up_swiglu.reference(x, weight)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        h3_gate_up_swiglu.is_valid(x, weight)


h3_u8_gate_up_swiglu = H3U8GateUpSwiGLU()
