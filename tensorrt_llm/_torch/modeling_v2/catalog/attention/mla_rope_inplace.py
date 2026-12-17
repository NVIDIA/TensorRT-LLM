# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-place rotary embedding on the trailing rope dimensions of MLA heads."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class MlaRopeInplace(OpWrapper):
    """Apply rotary position embedding in place to the trailing `rope_dim` elements of `data`.

    `data` is contiguous `[num_tokens, num_heads, nope_dim + rope_dim]` (bf16 or fp16);
    `position_ids` is contiguous int32 `[num_tokens]`; `cos_sin_cache` is contiguous fp32
    `[max_positions, 2, rope_dim // 2]` (`[:, 0, :]` cos, `[:, 1, :]` sin). `inverse=True`
    rotates backward (`-sin`). `is_neox=False` rotates adjacent `(2j, 2j+1)` interleaved pairs;
    `is_neox=True` rotates split halves `(j, j + rope_dim // 2)`. Returns `data`.

    Fusion boundary: in-place RoPE rotation over the trailing `rope_dim` slice of each head.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="64 query heads, head dim 512 (nope 448 + rope 64), interleaved forward bf16",
            spec=dict(
                n=128,
                heads=64,
                nope_dim=448,
                rope_dim=64,
                dtype=torch.bfloat16,
                inverse=False,
                is_neox=False,
            ),
        ),
        Cell(
            why="64 query heads, head dim 512, interleaved inverse bf16",
            spec=dict(
                n=128,
                heads=64,
                nope_dim=448,
                rope_dim=64,
                dtype=torch.bfloat16,
                inverse=True,
                is_neox=False,
            ),
        ),
        Cell(
            why="32 index heads, head dim 128 (nope 64 + rope 64), NeoX forward bf16",
            spec=dict(
                n=64,
                heads=32,
                nope_dim=64,
                rope_dim=64,
                dtype=torch.bfloat16,
                inverse=False,
                is_neox=True,
            ),
        ),
        Cell(
            why="8 heads, pure RoPE (nope_dim=0, rope_dim=64), NeoX inverse fp16",
            spec=dict(
                n=32,
                heads=8,
                nope_dim=0,
                rope_dim=64,
                dtype=torch.float16,
                inverse=True,
                is_neox=True,
            ),
        ),
    )

    note = """
    Preconditions enforced by the op: CUDA contiguous `data` (`[T, H, nope + rope]`, bf16/fp16),
    contiguous int32 `position_ids` `[T]`, contiguous fp32 `cos_sin_cache` `[P, 2, rope/2]`,
    `rope_dim % 4 == 0`.

    Silent hazards guarded in `is_valid`:
    - `position_ids` outside `[0, cos_sin_cache.size(0))` reads out of bounds on device
    - `rope_dim` / `nope_dim` alignment: 16-byte vector loads require `data.data_ptr() % 16 == 0`,
      `(nope_dim * element_size) % 16 == 0`, and `(active_elts * element_size) % 16 == 0`
      where `active_elts = rope_dim // 2` for `is_neox=True` else `rope_dim`
    """

    def __call__(
        self,
        data: torch.Tensor,
        position_ids: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        num_heads: int,
        nope_dim: int,
        rope_dim: int,
        inverse: bool,
        is_neox: bool,
    ) -> torch.Tensor:
        torch.ops.trtllm.mla_rope_inplace(
            data, position_ids, cos_sin_cache, num_heads, nope_dim, rope_dim, inverse, is_neox
        )
        return data

    def reference(
        self,
        data: torch.Tensor,
        position_ids: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        num_heads: int,
        nope_dim: int,
        rope_dim: int,
        inverse: bool,
        is_neox: bool,
    ) -> torch.Tensor:
        """fp32 rotary transform of the trailing `rope_dim` slice, leaving input unmutated."""
        cs = cos_sin_cache[position_ids.long()]  # [T, 2, rope_dim // 2]
        c = cs[:, 0, :].unsqueeze(1)
        s = cs[:, 1, :].unsqueeze(1)
        if inverse:
            s = -s
        tail = data[..., nope_dim:].float()
        if is_neox:
            half = rope_dim // 2
            x1, x2 = tail[..., :half], tail[..., half:]
            rot = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
        else:
            pairs = tail.unflatten(-1, (rope_dim // 2, 2))
            x1, x2 = pairs[..., 0], pairs[..., 1]
            rot = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
        out = data.clone()
        out[..., nope_dim:] = rot.to(data.dtype)
        return out

    def is_valid(
        self,
        data: torch.Tensor,
        position_ids: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        num_heads: int,
        nope_dim: int,
        rope_dim: int,
        inverse: bool,
        is_neox: bool,
    ) -> None:
        assert data.data_ptr() % 16 == 0, "data must be 16-byte aligned for vector loads"
        elt_size = data.element_size()
        assert nope_dim >= 0 and (nope_dim * elt_size) % 16 == 0, (
            f"nope_dim * element_size ({nope_dim * elt_size}) must be a non-negative multiple of 16 bytes"
        )
        active_elts = (rope_dim // 2) if is_neox else rope_dim
        assert rope_dim > 0 and (active_elts * elt_size) % 16 == 0, (
            f"active rope elements ({active_elts} x {elt_size}B) must be a positive multiple of 16 bytes"
        )
        if position_ids.numel() > 0:
            pmin = int(position_ids.min())
            pmax = int(position_ids.max())
            assert 0 <= pmin and pmax < cos_sin_cache.shape[0], (
                f"position_ids [{pmin}, {pmax}] outside [0, {cos_sin_cache.shape[0]})"
            )


mla_rope_inplace = MlaRopeInplace()
