# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic 1x128 block-wise FP8 quantization: bf16 -> e4m3 data + transposed fp32 block scales."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper

#: Block width along the columns.
BLOCK = 128

#: Largest finite float8_e4m3fn magnitude.
E4M3_MAX = 448.0

#: The kernel's block amax floor, rounded to bfloat16.
AMAX_FLOOR = float(torch.tensor(1e-10, dtype=torch.bfloat16))


def block_scales(input: torch.Tensor, use_ue8m0: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """`(quant_scale, dequant_scale)`, each `[T, ceil(H/128)]` fp32."""
    t, n = input.shape
    nb = (n + BLOCK - 1) // BLOCK
    mag = torch.nn.functional.pad(input.abs(), (0, nb * BLOCK - n))
    amax = mag.reshape(t, nb, BLOCK).amax(dim=2).float().clamp(min=AMAX_FLOOR)
    qs = E4M3_MAX / amax
    if not use_ue8m0:
        return qs, 1.0 / qs
    raw = 1.0 / qs
    mant, exp = torch.frexp(raw)
    ds = torch.ldexp(torch.ones_like(raw), torch.where(mant == 0.5, exp - 1, exp))
    return 1.0 / ds, ds


class Fp8Quantize1x128(OpWrapper):
    """Quantize a bf16 `[T, H]` matrix to float8_e4m3fn with one fp32 scale per 1x128 block.

    On SM100/SM103/SM107 returns `(data [T, H] float8_e4m3fn, scales [ceil(H/128), T] fp32)`.
    Note that `scales` is TRANSPOSED (`[NB, T]`, K-block-major), which `fp8_block_scale_moe_runner`
    and blockwise GEMMs consume directly. With `use_ue8m0=True`, scales are rounded up to a
    power of two.

    Fusion boundary: per-block amax reduction, scaling, e4m3 rounding, and `[NB, T]` layout.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode 1 row at hidden 2560, plain scale",
            spec=dict(rows=1, cols=2560, use_ue8m0=False),
        ),
        Cell(
            why="rows == H/128 (20 at 2560): square scale buffer boundary",
            spec=dict(rows=20, cols=2560, use_ue8m0=False),
        ),
        Cell(
            why="non-multiple-of-4 row count (5 rows) triggering compacting scale copy",
            spec=dict(rows=5, cols=4096, use_ue8m0=False),
        ),
        Cell(
            why="prefill chunk 2048 rows at width 4096, plain scale",
            spec=dict(rows=2048, cols=4096, use_ue8m0=False),
        ),
        Cell(
            why="UE8M0 power-of-two scale mode at 64 rows x 2560",
            spec=dict(rows=64, cols=2560, use_ue8m0=True),
        ),
        Cell(
            why="short tail block (cols % 128 != 0, cols=144 % 16 == 0)",
            spec=dict(rows=16, cols=144, use_ue8m0=False),
        ),
    )

    note = """
    Preconditions enforced by the op: 2-D contiguous CUDA bfloat16 `input` with
    `input.shape[1] % 16 == 0`. `isSM100Family()` selects the transposed `[ceil(K/128), T]`
    scale layout; earlier architectures return a 1-D padded scale buffer instead.
    """

    def __call__(
        self,
        input: torch.Tensor,
        use_ue8m0: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.fp8_quantize_1x128(input, use_ue8m0)

    def reference(
        self,
        input: torch.Tensor,
        use_ue8m0: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(data, scales[ceil(H/128), T])` from fp32 scaling rounded to e4m3."""
        qs, ds = block_scales(input, use_ue8m0)
        cols = qs.repeat_interleave(BLOCK, dim=1)[:, : input.shape[1]]
        data = (input.float() * cols).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        return data, ds.t().contiguous()


fp8_quantize_1x128 = Fp8Quantize1x128()
