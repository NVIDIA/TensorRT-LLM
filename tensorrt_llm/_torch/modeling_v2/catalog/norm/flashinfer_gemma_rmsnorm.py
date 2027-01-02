# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gemma-style RMS normalization (weight applied as `1 + w`) via the flashinfer kernel."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class FlashinferGemmaRmsnorm(OpWrapper):
    """`x / sqrt(mean(x^2, -1) + eps) * (1 + weight)`, one op call, new tensor out.

    The reduction, `1 + weight`, and product run in fp32 inside the kernel with one
    rounding to `x.dtype` on store. `x` is 2-D `[T, H]` or 3-D `[B, heads, D]`,
    normalized over the last dim; `x` is not mutated.

    Fusion boundary: normalization and the `(1 + w)` biased weight only. No residual add
    (`flashinfer_gemma_fused_add_rmsnorm`), no quantization; plain `w` is `flashinfer_rmsnorm`.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode 1 token, contiguous [1, 5120] bf16",
            spec=dict(shape=(1, 5120), dtype=torch.bfloat16, eps=1e-6),
        ),
        Cell(
            why="prefill 2048 tokens, contiguous [2048, 5120] bf16",
            spec=dict(shape=(2048, 5120), dtype=torch.bfloat16, eps=1e-6),
        ),
        Cell(
            why="row-strided stream slice: [64, 2560] at row stride 10240 (strided kernel)",
            spec=dict(
                shape=(64, 2560), row_width=10240, col_offset=2560, dtype=torch.bfloat16, eps=1e-6
            ),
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
    - `float8_e4m3fn` / `float8_e5m2` are present in the DSL dtype table and return
      plausible fp8 outputs instead of raising; callers must dequantize first
    """

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        return torch.ops.trtllm.flashinfer_gemma_rmsnorm(x, weight, eps)

    def reference(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        """fp32 throughout, `(1 + w)` formed in fp32, one rounding to `x.dtype`."""
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (normed * (1.0 + weight.float())).to(x.dtype)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
        assert x.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2), (
            f"{x.dtype} is accepted by the kernel's dtype table and returns a plausible fp8 result; "
            "dequantize before normalizing"
        )


flashinfer_gemma_rmsnorm = FlashinferGemmaRmsnorm()
