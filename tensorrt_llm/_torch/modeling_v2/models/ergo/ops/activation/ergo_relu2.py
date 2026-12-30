# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo's feed-forward activation, `relu(x)^2`, in place.

The dense block and the shared expert are `(relu(x @ up^T))^2 @ down^T`. The square is taken in
fp32 and rounded once to the activation dtype. One kernel replaces the cast, the relu, the
square and the cast back.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..residual.ergo_gated_residual import _start_row

# Warps per program. One program holds one row.
_ROW_WARPS = 16


@triton.jit
def _relu2_kernel(
    x_ptr, row_stride, WIDTH: tl.constexpr, BLOCK_W: tl.constexpr, USE_PDL: tl.constexpr = False
):
    """`relu(x)^2` of one row in fp32, rounded once, in place."""
    # The fused prefill router already starts its row before calling this helper.
    _start_row(USE_PDL)
    # 64-bit: `row * row_stride` passes 2**31 elements from 65537 rows of the 32768-wide
    # dense intermediate.
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_W)
    mask = offs < WIDTH
    ptr = x_ptr + row * row_stride + offs
    x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
    # The default drops a NaN to 0.0 where torch.relu propagates it.
    x = tl.maximum(x, 0.0, propagate_nan=tl.PropagateNan.ALL)
    tl.store(ptr, x * x, mask=mask)


class ErgoRelu2(OpWrapper):
    """`x` `[T, W]` in the activation dtype -> `x`, each value replaced by `relu(x)^2` squared in
    fp32 and rounded once."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the shared expert's intermediate on a TP4 rank at a prefill step",
            spec=dict(tokens=257, width=2048),
        ),
        Cell(
            why="the dense block's intermediate on a TP4 rank, one decode token",
            spec=dict(tokens=1, width=8192),
        ),
        Cell(
            why="the dense block's whole intermediate under attention DP",
            spec=dict(tokens=9, width=32768),
        ),
    )

    note = """
    In place: the caller's tensor is the result. The result is the same bits as
    `torch.square(torch.relu(x.float())).to(x.dtype)`, a NaN included.
    """

    def __call__(self, x: torch.Tensor, *, enable_pdl: bool = False) -> torch.Tensor:
        """With PDL, wait for the up projection and release the down projection's prologue."""
        width = x.shape[-1]
        _relu2_kernel[(x.shape[0],)](
            x,
            x.stride(0),
            WIDTH=width,
            BLOCK_W=triton.next_power_of_2(width),
            USE_PDL=enable_pdl,
            num_warps=_ROW_WARPS,
            launch_pdl=enable_pdl,
        )
        return x

    def reference(self, x: torch.Tensor, *, enable_pdl: bool = False) -> torch.Tensor:
        """A new tensor; `x` is not written."""
        return torch.square(torch.relu(x.float())).to(x.dtype)

    def is_valid(self, x: torch.Tensor, *, enable_pdl: bool = False) -> None:
        assert x.dim() == 2 and x.stride(1) == 1, "x is [T, W] with dense rows"
        assert x.shape[0] <= 1 or x.stride(0) >= x.shape[1], (
            "rows do not overlap: a program writes its row while the others read theirs"
        )


ergo_relu2 = ErgoRelu2()
