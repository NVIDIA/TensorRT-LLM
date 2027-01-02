# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Clamped squared ReLU of the NVFP4 SM90 MLP activations in one kernel."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.nvfp4_sm90_fused.clamped_relu2 import nvfp4_clamped_relu2_kernel
from ...moe import soft_clamped_relu2
from ..spans import plain_bits

__all__ = ["nvfp4_sm90_clamped_relu2", "warm_up_clamped_relu2"]

_BLOCK = 2048


def _reciprocal(clamp: float) -> float:
    """`1 / clamp` in double precision, as torch computes it on the host for `x / clamp`.

    The kernel receives it as an FP32 argument, the same rounding torch applies before its FP32
    product. A zero clamp gives an infinity of its sign, as the C++ division does.
    """
    clamp = float(clamp)
    return 1.0 / clamp if clamp != 0.0 else math.copysign(math.inf, clamp)


class Nvfp4Sm90ClampedRelu2(OpWrapper):
    """`bf16(relu(bf16(clamp * tanh(x / clamp)))^2)`, the family `soft_clamped_relu2`, for BF16 x.

    Each element rounds where the family code rounds. Like torch, the op divides by the clamp as
    the FP32 product with the reciprocal of the clamp, which it computes on the host in double
    precision and rounds to FP32 (`_reciprocal`). libdevice tanh gives torch's tanh on the same
    quotient, so the result is bit for bit the PyTorch expression for every clamp. NaN inputs
    stay NaN.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS = (
        Cell(
            why="MTP-4 verify rows of the TP4 MLP intermediate width 22528 / 4",
            spec=dict(rows=5, width=5632),
        ),
        Cell(why="one row of the TP4 shared-expert width 7168 / 4", spec=dict(rows=1, width=1792)),
        Cell(
            why="attention-DP rows of the whole shared-expert width",
            spec=dict(rows=80, width=7168),
        ),
        Cell(
            why="a prefill chunk with a partial last block",
            spec=dict(rows=333, width=5632),
        ),
        Cell(
            why="an element count that is not a multiple of 16: the other kernel variant",
            spec=dict(rows=3, width=1409),
        ),
        Cell(
            why="activations beyond the clamp, which saturate",
            spec=dict(rows=3, width=1792, clamp=0.125),
        ),
        Cell(
            why="a clamp whose reciprocal rounds in FP32",
            spec=dict(rows=5, width=5632, clamp=7.0),
        ),
        Cell(why="NaN inputs stay NaN", spec=dict(rows=2, width=1792, nan=True)),
        Cell(
            why="every BF16 value, infinities and NaNs included, for the checkpoint clamp 16",
            spec=dict(every_bf16=True, clamp=16.0),
        ),
        *(
            Cell(
                why=f"every BF16 value for the clamp {clamp}, whose FP32 reciprocal is exact",
                spec=dict(every_bf16=True, clamp=clamp),
            )
            for clamp in (1.0, 8.0)
        ),
        *(
            Cell(
                why=f"every BF16 value for the clamp {clamp}, whose FP32 reciprocal rounds",
                spec=dict(every_bf16=True, clamp=clamp),
            )
            for clamp in (3.0, 7.0, 10.0, 20.0)
        ),
        Cell(
            why="every BF16 value for the clamp 0.125, which saturates most values",
            spec=dict(every_bf16=True, clamp=0.125),
        ),
        Cell(
            why="every finite BF16 value for 4096 clamps from 0.5 to 64: a quotient one FP32 "
            "unit off moves an output only on a rare BF16 rounding tie",
            spec=dict(
                every_bf16=True, finite=True, clamp_scan=dict(count=4096, low=0.5, high=64.0)
            ),
            seed=0,
        ),
    )

    note = """
    Triton, elementwise over the flattened activations; `warm_up_clamped_relu2` compiles the
    variants of the widths a deployment runs at load, so a CUDA graph capture compiles nothing.
    The op allocates its output on the current stream and reads nothing back to the host.
    """

    def __call__(self, x: torch.Tensor, clamp: float) -> torch.Tensor:
        """Apply the clamped squared ReLU elementwise; returns a new BF16 tensor."""
        if x.numel() == 0:
            return soft_clamped_relu2(x, clamp)
        src = x if x.is_contiguous() else x.contiguous()
        out = torch.empty_like(src)
        n = src.numel()
        nvfp4_clamped_relu2_kernel[(triton.cdiv(n, _BLOCK),)](
            src, out, n, clamp, _reciprocal(clamp), BLOCK=_BLOCK, num_warps=4
        )
        return out

    def reference(self, x: torch.Tensor, clamp: float) -> torch.Tensor:
        """The family PyTorch expression `soft_clamped_relu2`."""
        return soft_clamped_relu2(x, clamp)

    def is_valid(self, x: torch.Tensor, clamp: float) -> None:
        # The kernel loads and stores BF16; other dtypes would be read as BF16 bits.
        if x.dtype != torch.bfloat16:
            raise ValueError("x must be BF16")
        # The op gives the kernel a contiguous `x` as it is, and the kernel reads its stored bits.
        assert plain_bits(x), "the kernel reads the stored bits: no negated or conjugated view"


nvfp4_sm90_clamped_relu2 = Nvfp4Sm90ClampedRelu2()


def warm_up_clamped_relu2(widths: Iterable[int], device: torch.device) -> None:
    """Compile the kernel variants that activations of `widths` columns launch, at load.

    Triton specializes the element count and the input pointer on 16-byte alignment. Each width
    runs 1 and 16 rows on aligned and 1-element-offset views.
    """
    with torch.cuda.device(device):
        for width in sorted(set(widths)):
            for rows in (1, 16):
                numel = rows * width
                buf = torch.zeros(numel + 1, dtype=torch.bfloat16, device=device)
                nvfp4_sm90_clamped_relu2(buf[:numel].view(rows, width), 1.0)
                nvfp4_sm90_clamped_relu2(buf[1:].view(rows, width), 1.0)
