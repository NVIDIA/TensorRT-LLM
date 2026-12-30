# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP16 decode shared expert split between the two attention replicas (SM107)."""

from __future__ import annotations

from typing import Tuple

import torch

from tensorrt_llm._torch.kernels.blackwell.shared_expert_split_sm107 import (
    ROWS as SPLIT_ROWS,  # noqa: F401
)
from tensorrt_llm._torch.kernels.blackwell.shared_expert_split_sm107 import (
    shared_expert_split_sm107,
    shared_expert_split_sm107_fits,
    shared_expert_split_sm107_prime,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


def shared_split_ranges(width: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """`(start, width)` of each replica's columns of a `width`-wide piece: 32-column groups, the first replica the
    larger part (288 -> 160 + 128)."""
    first = -(-width // 64) * 32
    return (0, first), (first, width - first)


def shared_split_fits(rows: int, hidden: int, width: int, limit: float) -> bool:
    """Whether a step of `rows` tokens takes the split over a `width`-column range (shapes and the clamp only, so every
    rank decides alike)."""
    return shared_expert_split_sm107_fits(rows, hidden, width, limit)


def shared_split_prime(device: torch.device, rows: int, width: int, limit: float) -> None:
    """Compile the split's kernels for `rows` tokens over `width` columns (load time, never under capture)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    shared_expert_split_sm107_prime(index, rows, width, limit)


class SharedExpertSplit(OpWrapper):
    """`W2[:, c] swiglu(W13[c] x)` over piece columns `[start, start + width)`: this replica's bf16 `[m, H]` partial;
    E4M3 weights with UE8M0 scales; `release_at_exit`: the down launch releases dependents only at its exit."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="TP16 LL decode, first replica: columns 0..159 of the 288-wide piece (320 with its padding)",
            spec=dict(m=6, piece=320, start=0, width=160),
        ),
        Cell(
            why="TP16 LL decode, second replica: columns 160..287 of the piece",
            spec=dict(m=6, piece=320, start=160, width=128),
        ),
        Cell(
            why="TP16 LL decode, second replica, ahead of a boundary that reads the row before its wait",
            spec=dict(m=6, piece=320, start=160, width=128, release_at_exit=True),
        ),
    )
    note = (
        "FP32 products of the exactly dequantized weights; the gate, up and SwiGLU round to bf16 as the low-M piece "
        "path's do, and the output rounds once. The two ranges sum to the piece path's partial within bf16 rounding."
    )

    def __call__(
        self,
        x: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        limit: float,
        start: int,
        width: int,
        release_at_exit: bool = False,
    ) -> torch.Tensor:
        return shared_expert_split_sm107(x, w13, s13, w2, s2, limit, start, width, release_at_exit)

    def reference(
        self,
        x: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        limit: float,
        start: int,
        width: int,
        release_at_exit: bool = False,
    ) -> torch.Tensor:
        """fp32 products of the dequantized weights; gate, up and the intermediate rounded to bf16 as the kernels'."""

        def deq(w, s):
            return (
                w.float()
                * torch.exp2(s.float() - 127).repeat_interleave(32, dim=1)[:, : w.shape[1]]
            )

        p = w13.shape[0] // 2
        gate_rows, up_rows = slice(start, start + width), slice(p + start, p + start + width)
        gate = (x.float() @ deq(w13[gate_rows], s13[gate_rows]).t()).to(torch.bfloat16).float()
        up = (x.float() @ deq(w13[up_rows], s13[up_rows]).t()).to(torch.bfloat16).float()
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        h = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16).float()
        w2c = deq(w2[:, start : start + width], s2[:, start // 32 : (start + width) // 32])
        return (h @ w2c.t()).to(torch.bfloat16)

    def is_valid(
        self,
        x: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        limit: float,
        start: int,
        width: int,
        release_at_exit: bool = False,
    ) -> None:
        m, h = x.shape
        p = w13.shape[0] // 2
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 32 == 0, (
            "bf16 rows, contiguous, 32-byte aligned (the activation loads are 32 bytes wide)"
        )
        assert shared_split_fits(m, h, width, limit), (
            "six rows of 5120, 32-column ranges, a BF16 clamp"
        )
        assert w13.dtype == w2.dtype == torch.float8_e4m3fn and s13.dtype == s2.dtype == torch.uint8
        assert (
            w13.is_contiguous()
            and s13.is_contiguous()
            and w2.is_contiguous()
            and s2.is_contiguous()
        )
        assert w13.shape == (2 * p, h) and s13.shape == (2 * p, h // 32)
        assert w2.shape == (h, p) and s2.shape == (h, p // 32)
        assert start % 32 == 0 and 0 <= start and start + width <= p, (
            "a 32-column range inside the piece"
        )


shared_expert_split = SharedExpertSplit()
