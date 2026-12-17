# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gated tanh-GELU activation via the flashinfer gelu_tanh_and_mul kernel."""

from __future__ import annotations

import torch
from torch.nn import functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class FlashinferGeluTanhAndMul(OpWrapper):
    """`gelu_tanh(x[..., :d]) * x[..., d:]` with `d = x.shape[-1] // 2`, new tensor out.

    Takes `[..., 2 * d]` where the first half is the gate and the second half is the
    linear up projection, computes `gelu(..., approximate="tanh") * up` in fp32, and
    rounds once to `x.dtype` on store.

    Fusion boundary: activation and elementwise multiply only.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode single token, narrow intermediate 2 x 1536 bf16",
            spec=dict(shape=(1, 3072), dtype=torch.bfloat16),
        ),
        Cell(
            why="prefill batch across grid tiling, 2048 x (2 x 2048) bf16",
            spec=dict(shape=(2048, 4096), dtype=torch.bfloat16),
        ),
        Cell(
            why="wide dense intermediate exceeding 1024-thread pass, 16 x (2 x 18432) bf16",
            spec=dict(shape=(16, 36864), dtype=torch.bfloat16),
        ),
        Cell(
            why="fp16 input support, 64 x (2 x 1536)",
            spec=dict(shape=(64, 3072), dtype=torch.float16),
        ),
    )

    note = """
    Registered only when flashinfer is importable (`IS_FLASHINFER_AVAILABLE`).
    Metadata consumed: none. Controlled by `TRTLLM_ENABLE_PDL` on each call.

    Silent hazards guarded in `is_valid`:
    - `x.shape[-1] // 2` must be a non-zero multiple of 16-byte vectors (for bf16/fp16,
      a half of 24 bytes passes the row-level 16-byte check but faults on the second half)
    - `x` must be contiguous (the kernel ignores strides and indexes `r * width`)
    - `x.data_ptr()` must be 16-byte aligned (misaligned base faults in CUDA)
    """

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.trtllm.flashinfer_gelu_tanh_and_mul(x)

    def reference(self, x: torch.Tensor) -> torch.Tensor:
        """fp32-accumulated tanh-GELU times up, rounded once to `x.dtype`."""
        gate, up = x.float().chunk(2, dim=-1)
        return (F.gelu(gate, approximate="tanh") * up).to(x.dtype)

    def is_valid(self, x: torch.Tensor) -> None:
        width = x.shape[-1]
        assert width % 2 == 0, f"x.shape[-1] must be even to split in half; got {width}"
        half_bytes = (width // 2) * x.element_size()
        assert half_bytes % 16 == 0, (
            f"x.shape[-1] // 2 must be a whole number of 16-byte vectors; {width} halves to {half_bytes} bytes"
        )
        assert half_bytes >= 16, (
            f"x.shape[-1] // 2 must hold at least one 16-byte vector; got {half_bytes} bytes"
        )
        assert x.is_contiguous(), (
            f"x must be contiguous; got strides {tuple(x.stride())} for shape {tuple(x.shape)}"
        )
        assert x.data_ptr() % 16 == 0, (
            f"x must start 16-byte aligned; offset is {x.data_ptr() % 16} bytes"
        )


flashinfer_gelu_tanh_and_mul = FlashinferGeluTanhAndMul()
