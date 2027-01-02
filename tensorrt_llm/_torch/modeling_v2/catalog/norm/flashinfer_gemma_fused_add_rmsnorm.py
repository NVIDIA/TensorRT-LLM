# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-place Gemma-style fused residual add + RMS normalization (`1 + w`) via flashinfer."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class FlashinferGemmaFusedAddRmsnorm(OpWrapper):
    """`residual += x; x = rmsnorm(residual) * (1 + weight)`, in place, returns `(x, residual)`.

    Both tensors are mutated and returned so the caller sees what changed without extra
    allocations. The residual sum and `(1 + weight)` are evaluated in fp32 and rounded once
    on store.

    Fusion boundary: residual add, RMS normalization, and `(1 + w)` biased weight only.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode 1 token, contiguous [1, 5120] bf16",
            spec=dict(shape=(1, 5120), dtype=torch.bfloat16, eps=1e-6),
        ),
        Cell(
            why="decode batch 32, contiguous [32, 5120] bf16",
            spec=dict(shape=(32, 5120), dtype=torch.bfloat16, eps=1e-6),
        ),
        Cell(
            why="prefill 2048 tokens, contiguous [2048, 5120] bf16",
            spec=dict(shape=(2048, 5120), dtype=torch.bfloat16, eps=1e-6),
        ),
        Cell(
            why="fp16 input support, [128, 2560]",
            spec=dict(shape=(128, 2560), dtype=torch.float16, eps=1e-6),
        ),
    )

    note = """
    Registered only when flashinfer is importable (`IS_FLASHINFER_AVAILABLE`).
    PDL is controlled by `TRTLLM_ENABLE_PDL` on each call.

    Silent hazards guarded in `is_valid`:
    - `float8_e4m3fn` / `float8_e5m2` inputs are accepted by the DSL dtype table and
      return plausible fp8 values
    - `x` and `residual` aliasing the same buffer causes mid-kernel overwrite
    - non-unit inner stride on `x` or `residual`
    """

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        torch.ops.trtllm.flashinfer_gemma_fused_add_rmsnorm(x, residual, weight, eps)
        return x, residual

    def reference(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(x_out, residual_out)` evaluated in fp32 without mutating inputs."""
        h = x.float() + residual.float()
        normed = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (normed * (1.0 + weight.float())).to(x.dtype), h.to(residual.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> None:
        assert x.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2), (
            f"{x.dtype} is accepted by the kernel's dtype table; dequantize before normalizing"
        )
        assert x.stride(-1) == 1 and residual.stride(-1) == 1, (
            f"the normalized dim must be contiguous; got strides {x.stride(-1)} and {residual.stride(-1)}"
        )
        assert x.data_ptr() != residual.data_ptr(), (
            "x and residual must be distinct buffers; the op writes both in place"
        )


flashinfer_gemma_fused_add_rmsnorm = FlashinferGemmaFusedAddRmsnorm()
