# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SwiGLU + 1x128 FP8 packed UE8M0 quantization (`silu_and_mul_fp8_quantize_1x128_packed_ue8m0`)."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper
from .fp8_quantize_1x128_packed_ue8m0 import (
    E4M3_MAX,
    block_exponents,
    pack_mn_major_scales,
    pack_r128c4_scales,
)

_BLOCK = 128


class SiluAndMulFp8Quantize1x128PackedUe8m0(OpWrapper):
    """Fused clamped SwiGLU + dynamic 1x128 FP8 quantization with packed UE8M0 block scales.

    Given `input` `[M, 2N]` bfloat16 (`[gate | up]`):

        gate, up = input[:, :N], input[:, N:]
        if swiglu_limit is not None:
            gate = min(gate, swiglu_limit)
            up   = clamp(up, -swiglu_limit, swiglu_limit)
        h = bf16(silu(gate) * up)
        return fp8_quantize_1x128_packed_ue8m0(h, use_r128c4_layout)

    Fusion boundary: optional SwiGLU clamp, SwiGLU, intermediate bf16 rounding, and 1x128
    UE8M0 FP8 quantization with scale packing.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="MN-major DeepGEMM layout, M=3, N=256, unclamped",
            spec=dict(m=3, n=256, swiglu_limit=None, use_r128c4_layout=False),
        ),
        Cell(
            why="MN-major DeepGEMM layout, M=7, N=512 with swiglu_limit=7.0",
            spec=dict(m=7, n=512, swiglu_limit=7.0, use_r128c4_layout=False),
        ),
        Cell(
            why="MN-major DeepGEMM layout, prefill M=1024, N=2304 with swiglu_limit=10.0",
            spec=dict(m=1024, n=2304, swiglu_limit=10.0, use_r128c4_layout=False),
        ),
        Cell(
            why="R128c4 layout, M=1, N=128, unclamped",
            spec=dict(m=1, n=128, swiglu_limit=None, use_r128c4_layout=True),
        ),
        Cell(
            why="R128c4 layout, M=32, N=1536 with swiglu_limit=10.0",
            spec=dict(m=32, n=1536, swiglu_limit=10.0, use_r128c4_layout=True),
        ),
    )

    note = """
    Preconditions enforced by the op: SM100-family GPU; 2-D contiguous CUDA bfloat16 `input`
    with even `input.shape[1] = 2 * N`; `N % 128 == 0` when `use_r128c4_layout=True`,
    `N % 16 == 0` when `False`.

    Silent hazards guarded in `is_valid`:
    - `swiglu_limit <= 0`: the C++ op checks `swigluLimit.value() > 0.0` and silently
      disables clamping when given 0 or a negative value
    - `input.shape[0] > 0`: `M == 0` returns empty allocations without launching cleanly
      in MN-major scale wrapping
    - `input.data_ptr() % 16 == 0`: kernel uses 16-byte/32-byte vector loads
    """

    def __call__(
        self,
        input: torch.Tensor,
        swiglu_limit: Optional[float] = None,
        use_r128c4_layout: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(
            input, swiglu_limit, use_r128c4_layout
        )

    def reference(
        self,
        input: torch.Tensor,
        swiglu_limit: Optional[float] = None,
        use_r128c4_layout: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Clamped SwiGLU rounded to bfloat16, then exact 1x128 UE8M0 quantization."""
        gate, up = input.float().chunk(2, dim=-1)
        if swiglu_limit is not None and swiglu_limit > 0.0:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(-swiglu_limit, swiglu_limit)
        swiglu = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16)
        e = block_exponents(swiglu)
        s = torch.ldexp(torch.ones_like(e, dtype=torch.float64), e)
        q = (swiglu.double() / s.repeat_interleave(_BLOCK, dim=1)[:, : swiglu.shape[1]]).float()
        codes = q.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        scale = pack_r128c4_scales(e) if use_r128c4_layout else pack_mn_major_scales(e)
        return codes, scale

    def is_valid(
        self,
        input: torch.Tensor,
        swiglu_limit: Optional[float] = None,
        use_r128c4_layout: bool = True,
    ) -> None:
        if swiglu_limit is not None:
            assert swiglu_limit > 0.0, (
                f"swiglu_limit={swiglu_limit} is silently treated as unclamped by the kernel; pass None"
            )
        assert input.shape[0] > 0, "M must be positive"
        assert input.data_ptr() % 16 == 0, (
            f"input must be 16-byte aligned; offset is {input.data_ptr() % 16}"
        )


silu_and_mul_fp8_quantize_1x128_packed_ue8m0 = SiluAndMulFp8Quantize1x128PackedUe8m0()
