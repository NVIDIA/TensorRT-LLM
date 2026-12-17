# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inkling 2's vision rotary: an axial 2-D RoPE over the whole head, in interleaved pairs.

A row at patch-grid position (row, column) rotates the channel pairs `(2i, 2i + 1)` of each head:
the first quarter of the head's pairs by `column * f_j`, the second quarter by `row * f_j`, with
`f_j = theta ** (-2j / (D / 2))` for `j < D / 4`, `D` the head width. The class token sits at
(0, 0) and a patch at (row + 1, column + 1), so the class token is not rotated.

    out_{2i}     = x_{2i} cos(a_i) - x_{2i+1} sin(a_i)
    out_{2i+1}   = x_{2i+1} cos(a_i) + x_{2i} sin(a_i)

in fp32, rounded to bf16, as the reference implementation does.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


def _angles(positions: torch.Tensor, head_dim: int, theta: float, dtype) -> torch.Tensor:
    """Each row's rotation angle per channel, `[S, head_dim]`: column angles, then row angles,
    each repeated for its channel pair."""
    quarter = head_dim // 4
    inv_freq = 1.0 / (
        theta
        ** (torch.arange(0, 2 * quarter, 2, dtype=dtype, device=positions.device) / (2 * quarter))
    )
    freqs = positions[..., None].to(dtype) * inv_freq  # [S, 2 (row, column), quarter]
    return torch.cat([freqs[:, 1], freqs[:, 0]], dim=-1).repeat_interleave(2, dim=-1)


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    pairs = x.view(*x.shape[:-1], -1, 2)
    turned = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    return x * cos + turned * sin


class Inkling2VisionRope(OpWrapper):
    """`q`, `k` `[S, H, D]` bf16 and `positions` `[S, 2]` int64 (row, column) on the device ->
    `(q, k)` rotated, new bf16 tensors; see the module docstring."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one 2 x 3-tile image with its class token at (0, 0)",
            spec=dict(grids=((2, 3),), heads=16, head_dim=64),
        ),
        Cell(
            why="a 1080p image: positions up to 54 x 96, the largest angles",
            spec=dict(grids=((27, 48),), heads=16, head_dim=64),
        ),
    )

    note = """
    The angles are fp32 products of fp32 positions and frequencies, as in the reference; `theta`
    is the checkpoint's 10000. q and k are rotated alike; v is not an argument.
    """

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor, theta: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        angles = _angles(positions, q.shape[-1], theta, torch.float32)[:, None]
        cos, sin = angles.cos(), angles.sin()
        return (
            _rotate(q.float(), cos, sin).to(torch.bfloat16),
            _rotate(k.float(), cos, sin).to(torch.bfloat16),
        )

    def reference(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor, theta: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """fp64 angles and products, one bf16 rounding."""
        angles = _angles(positions, q.shape[-1], theta, torch.float64)[:, None]
        cos, sin = angles.cos(), angles.sin()
        return (
            _rotate(q.double(), cos, sin).to(torch.bfloat16),
            _rotate(k.double(), cos, sin).to(torch.bfloat16),
        )

    def is_valid(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor, theta: float
    ) -> None:
        assert q.dtype == k.dtype == torch.bfloat16 and q.dim() == 3, "q and k are bf16 [S, H, D]"
        assert q.shape == k.shape, "q and k share [S, H, D]"
        assert q.shape[-1] % 4 == 0, "a head splits into a row half and a column half of pairs"
        assert positions.shape == (q.shape[0], 2) and not positions.is_floating_point(), (
            "positions are integer [S, 2] (row, column)"
        )


inkling2_vision_rope = Inkling2VisionRope()
