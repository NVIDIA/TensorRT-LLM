# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Token-major gated RMS normalization with optional static FP8 quantization."""

from __future__ import annotations

from typing import Optional

import torch

# Registers `torch.ops.trtllm.rms_norm_gated_token_major`.
import tensorrt_llm._torch.modules.mamba.layernorm_gated as _layernorm_gated  # noqa: F401

from .._op import Arch, Cell, OpWrapper


class RmsNormGatedTokenMajor(OpWrapper):
    """`rmsnorm(x) * weight * gate(z)`, reading `z` from a 3-D token-major `[T, heads, N]` view.

    Row `r = t * heads + h` of `x` (`[T * heads, N]`) is paired with `z[t, h, :]`.
    `gate(v)` is `v * sigmoid(v)` for `gate_activation="silu"` (GDN) or `sigmoid(v)` for
    `"sigmoid"` (KDA). When `fp8_scale` (a scalar float32 tensor `[1]`) is provided, the
    normalized gated output is rounded to `x.dtype` and quantized to `float8_e4m3fn` by
    multiplying by `1 / fp8_scale[0]`.

    Returns a newly allocated contiguous `[T * heads, N]` tensor in `x.dtype` (or
    `float8_e4m3fn` when `fp8_scale` is given).

    Fusion boundary: per-row RMSNorm, weight scale, gate activation, and optional static FP8 quant.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="silu gate (GDN) with token-major column-slice z (stride > heads * N)",
            spec=dict(
                tokens=64,
                heads=16,
                width=128,
                dtype=torch.bfloat16,
                eps=1e-5,
                gate_activation="silu",
                z_extra=2560,
                fp8_scale=None,
            ),
        ),
        Cell(
            why="sigmoid gate (KDA) with token-major column-slice z, non-multiple-of-4 rows (7 x 6)",
            spec=dict(
                tokens=7,
                heads=6,
                width=128,
                dtype=torch.bfloat16,
                eps=1e-5,
                gate_activation="sigmoid",
                z_extra=768,
                fp8_scale=None,
            ),
        ),
        Cell(
            why="multi-row kernel at row width 256, packed z",
            spec=dict(
                tokens=48,
                heads=4,
                width=256,
                dtype=torch.bfloat16,
                eps=1e-6,
                gate_activation="sigmoid",
                z_extra=0,
                fp8_scale=None,
            ),
        ),
        Cell(
            why="generic single-row fallback (width=96 non-power-of-two)",
            spec=dict(
                tokens=32,
                heads=4,
                width=96,
                dtype=torch.bfloat16,
                eps=1e-5,
                gate_activation="silu",
                z_extra=0,
                fp8_scale=None,
            ),
        ),
        Cell(
            why="fused static FP8 output quantization (fp8_scale=2.0)",
            spec=dict(
                tokens=64,
                heads=16,
                width=128,
                dtype=torch.bfloat16,
                eps=1e-5,
                gate_activation="sigmoid",
                z_extra=0,
                fp8_scale=2.0,
            ),
        ),
    )

    note = """
    Registered when `tensorrt_llm._torch.modules.mamba.layernorm_gated` is imported.
    Uses the 4-row-per-program multi-row Triton kernel when `x.stride(-1) == 1`,
    `z.stride(2) == 1`, `z.stride(1) == N`, and `N` is a power of two <= 256; falls back
    to the generic single-row Triton kernel on a packed `z` copy otherwise.

    Silent hazards guarded in `is_valid`:
    - `weight.shape != (x.shape[-1],)`: the multi-row kernel loads `weight[:N]` unmasked
      (truncates longer weights and reads out of bounds on shorter ones)
    - `fp8_scale.numel() != 1` or non-float32 `fp8_scale`: kernel reads `[0]` only and widens silently
    """

    def __call__(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        fp8_scale: Optional[torch.Tensor] = None,
        gate_activation: str = "silu",
    ) -> torch.Tensor:
        return torch.ops.trtllm.rms_norm_gated_token_major(
            x, z, weight, eps, fp8_scale, gate_activation
        )

    def reference(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        fp8_scale: Optional[torch.Tensor] = None,
        gate_activation: str = "silu",
    ) -> torch.Tensor:
        """fp32 norm before gate, gate read token-major, optional round-then-fp8 quant."""
        rows, width = x.shape
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()
        zf = z.reshape(rows, width).float()
        gate = torch.sigmoid(zf)
        if gate_activation != "sigmoid":
            gate = gate * zf
        y = y * gate
        if fp8_scale is None:
            return y.to(x.dtype)
        return (
            (y.to(x.dtype).float() * (1.0 / fp8_scale.float().reshape(())))
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )

    def is_valid(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        fp8_scale: Optional[torch.Tensor] = None,
        gate_activation: str = "silu",
    ) -> None:
        assert weight.shape == (x.shape[-1],), (
            f"weight must be 1-D of length {x.shape[-1]}, got {tuple(weight.shape)} "
            "(multi-row kernel reads weight[:N] unmasked)"
        )
        if fp8_scale is not None:
            assert fp8_scale.numel() == 1, f"fp8_scale must have 1 element, got {fp8_scale.numel()}"
            assert fp8_scale.dtype == torch.float32, (
                f"fp8_scale must be float32, got {fp8_scale.dtype}"
            )
            assert fp8_scale.device == x.device, "fp8_scale must be on x's device"


rms_norm_gated_token_major = RmsNormGatedTokenMajor()
