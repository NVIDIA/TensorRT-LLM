# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 fused BF16 gate_up projection + SwiGLU op wrapper with SM100 R4 backend dispatch."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm.logger import logger

from .....catalog.gemm.gate_up_swiglu_quack import (
    gate_up_swiglu_quack_available as _catalog_quack_available,
)
from .....catalog.gemm.gate_up_swiglu_quack import gate_up_swiglu_quack_bf16 as quack_gate_up_swiglu
from .....catalog.gemm.gate_up_swiglu_quack import gate_up_swiglu_quack_shape_ok
from ..kernels.ffn_swiglu_cute import (
    I_DIM,
    K_DIM,
    VALID_SCHEDULES,
    ffn_swiglu_cute,
    ffn_swiglu_cute_available,
    ffn_swiglu_cute_shape_ok,
    plan_ffn_swiglu_launch,
    resolve_ffn_swiglu_schedule,
    set_ffn_swiglu_schedule,
)
from ..kernels.ffn_swiglu_cute_u8 import (
    ffn_swiglu_cute_u8,
    ffn_swiglu_cute_u8_available,
    ffn_swiglu_cute_u8_rows_ok,
    ffn_swiglu_cute_u8_shape_ok,
)

__all__ = [
    "H3GateUpSwiGLU",
    "VALID_SCHEDULES",
    "gate_up_swiglu_quack_available",
    "gate_up_swiglu_quack_bf16",
    "h3_gate_up_swiglu",
    "plan_ffn_swiglu_launch",
    "resolve_ffn_swiglu_schedule",
    "set_ffn_swiglu_schedule",
]

_quack_failed = False


def gate_up_swiglu_quack_available() -> bool:
    return not _quack_failed and _catalog_quack_available()


# Keep the BF16 fallback inside the compiled op boundary.
@torch.library.custom_op(
    "trtllm::minimax_h3_v2_gate_up_swiglu_u4", mutates_args=(), device_types="cuda"
)
def gate_up_swiglu_quack_bf16(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    global _quack_failed
    if not _quack_failed:
        try:
            return quack_gate_up_swiglu(x, weight)
        except Exception as exc:
            _quack_failed = True
            logger.warning(f"QuACK gemm_act failed. Using unfused BF16 SwiGLU: {exc}")
    gate, up = F.linear(x, weight).chunk(2, dim=-1)
    return F.silu(gate) * up


@gate_up_swiglu_quack_bf16.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0] // 2))


class H3GateUpSwiGLU(OpWrapper):
    """Fused BF16 ``gate_up_proj + SwiGLU`` dispatching SM100 H3 CuTe-DSL with QuACK fallback."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Released MiniMax-H3 FFN shape (SM100 CuTe-DSL R4 zero-dead-row kernel)",
            dict(tokens=257, hidden=K_DIM, intermediate=I_DIM),
        ),
        Cell(
            "Ulysses-4 pacing rank-3 FFN shape (M=9472, 0 dead rows)",
            dict(tokens=9472, hidden=K_DIM, intermediate=I_DIM),
        ),
        Cell(
            "Ulysses-8 sharded MiniMax-H3 FFN shape (SM100 CuTe-DSL interleaved CLC kernel)",
            dict(tokens=4720, hidden=K_DIM, intermediate=I_DIM),
        ),
        Cell(
            "Non-H3 BF16 shape (catalog QuACK SwiGLU fallback)",
            dict(tokens=133, hidden=256, intermediate=200),
        ),
    )

    def available(self) -> bool:
        return (
            ffn_swiglu_cute_u8_available()
            or ffn_swiglu_cute_available()
            or gate_up_swiglu_quack_available()
        )

    def supports_projection(self, proj) -> bool:
        """Check load-invariant projection preconditions once at load time."""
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
        return (
            ffn_swiglu_cute_u8_shape_ok((out_features, in_features), in_features)
            or ffn_swiglu_cute_shape_ok((out_features, in_features), in_features)
            or gate_up_swiglu_quack_shape_ok(in_features, out_features // 2)
        )

    def can_use_u8(self, x: torch.Tensor, weight: torch.Tensor) -> bool:
        """Return True when the Ulysses-8 sharded SM100 CuTe-DSL kernel handles ``(x, weight)``."""
        rows = x.shape[0] if x.ndim == 2 else (x.numel() // x.shape[-1] if x.shape[-1] else 0)
        return (
            ffn_swiglu_cute_u8_available()
            and ffn_swiglu_cute_u8_shape_ok(weight.shape, x.shape[-1])
            and ffn_swiglu_cute_u8_rows_ok(rows)
        )

    def can_use(self, *, enabled: bool, weight: torch.Tensor, x: torch.Tensor) -> bool:
        """Check dynamic per-step tensor preconditions for fused BF16 gate_up + SwiGLU."""
        if (
            not enabled
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.ndim < 2
            or torch.is_grad_enabled()
            or weight.dtype != torch.bfloat16
            or weight.device != x.device
        ):
            return False
        if self.can_use_u8(x, weight):
            return True
        if ffn_swiglu_cute_available() and ffn_swiglu_cute_shape_ok(weight.shape, x.shape[-1]):
            return True
        return gate_up_swiglu_quack_available() and gate_up_swiglu_quack_shape_ok(
            x.shape[-1], weight.shape[0] // 2
        )

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.can_use_u8(x, weight):
            return ffn_swiglu_cute_u8(x, weight)
        if ffn_swiglu_cute_available() and ffn_swiglu_cute_shape_ok(weight.shape, x.shape[-1]):
            return ffn_swiglu_cute(x, weight)
        return gate_up_swiglu_quack_bf16(x, weight)

    def reference(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        gate_w, up_w = weight.float().chunk(2, dim=0)
        with true_fp32_matmul():
            gate = F.linear(x.float(), gate_w)
            up = F.linear(x.float(), up_w)
        return (F.silu(gate) * up).to(x.dtype)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        assert x.is_cuda and weight.device == x.device
        assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
        assert x.ndim == 2 and weight.ndim == 2 and weight.shape[1] == x.shape[1]
        assert weight.shape[0] % 2 == 0
        assert gate_up_swiglu_quack_shape_ok(x.shape[1], weight.shape[0] // 2)


h3_gate_up_swiglu = H3GateUpSwiGLU()
