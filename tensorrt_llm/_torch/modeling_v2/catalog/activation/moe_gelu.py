# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tile-aware non-gated erf-GELU over MoE permuted activations via `trtllm::moe_gelu`."""

from __future__ import annotations

import math

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper

_SQRT_2 = math.sqrt(2.0)


class MoeGelu(OpWrapper):
    """Non-gated exact (erf) GELU over MoE permuted tiles: `0.5 * x * (1 + erf(x / sqrt(2)))`.

    `input` is `[num_tiles * tile_tokens_dim, interm_size]` (bfloat16 or float16);
    `tile_idx_to_mn_limit` is CUDA int32 `[num_tiles]` giving each tile's exclusive upper
    permuted-row limit; `num_non_exiting_tiles` is CUDA int32 `[1]`. Rows at or above
    `tile_idx_to_mn_limit[tile_idx]` or outside `num_non_exiting_tiles[0] * tile_tokens_dim`
    are skipped (their output slots remain uninitialized).

    Fusion boundary: elementwise erf-GELU over permuted MoE tiles only.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ragged active tiles with exiting trailing tiles, tile_tokens_dim=128 bf16",
            spec=dict(
                num_tiles=8,
                tile_tokens_dim=128,
                interm_size=1024,
                active_tiles=5,
                limits=(128, 200, 384, 410, 640, 640, 768, 896),
                dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="all tiles active and full, wide intermediate 4096 bf16",
            spec=dict(
                num_tiles=4,
                tile_tokens_dim=128,
                interm_size=4096,
                active_tiles=4,
                limits=(128, 256, 384, 512),
                dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="fp16 permuted activations with partial tile fill, tile_tokens_dim=64",
            spec=dict(
                num_tiles=4,
                tile_tokens_dim=64,
                interm_size=512,
                active_tiles=3,
                limits=(64, 97, 150, 192),
                dtype=torch.float16,
            ),
        ),
    )

    note = """
    Preconditions enforced by the op: 2-D `input` (bf16/fp16) with `input.size(0) ==
    tile_tokens_dim * tile_idx_to_mn_limit.size(0)`; 1-D int32 `tile_idx_to_mn_limit`;
    1-element int32 `num_non_exiting_tiles`.

    Silent hazards guarded in `is_valid`:
    - CPU `tile_idx_to_mn_limit` or `num_non_exiting_tiles` (the op passes raw host
      pointers to the CUDA kernel, causing garbage output or illegal memory access)
    - non-contiguous `input`, `tile_idx_to_mn_limit`, or `num_non_exiting_tiles`
    - `input.shape[1]` not a multiple of 16-byte vector elements (8 for bf16/fp16) or
      unaligned `input.data_ptr()`
    """

    def __call__(
        self,
        input: torch.Tensor,
        tile_idx_to_mn_limit: torch.Tensor,
        num_non_exiting_tiles: torch.Tensor,
        tile_tokens_dim: int,
    ) -> torch.Tensor:
        return torch.ops.trtllm.moe_gelu(
            input, tile_idx_to_mn_limit, num_non_exiting_tiles, tile_tokens_dim
        )

    def reference(
        self,
        input: torch.Tensor,
        tile_idx_to_mn_limit: torch.Tensor,
        num_non_exiting_tiles: torch.Tensor,
        tile_tokens_dim: int,
    ) -> torch.Tensor:
        """Exact erf-GELU in fp64 rounded to `input.dtype` on active rows; masked rows zeroed."""
        rows = input.shape[0]
        row_idx = torch.arange(rows, device=input.device, dtype=torch.int32)
        tile_idx = row_idx // tile_tokens_dim
        max_rows = int(num_non_exiting_tiles.item()) * tile_tokens_dim
        active = (row_idx < max_rows) & (row_idx < tile_idx_to_mn_limit[tile_idx])
        x64 = input.double()
        gelu = (0.5 * x64 * torch.erfc(-x64 / _SQRT_2)).to(input.dtype)
        return torch.where(active.unsqueeze(-1), gelu, torch.zeros_like(gelu))

    def is_valid(
        self,
        input: torch.Tensor,
        tile_idx_to_mn_limit: torch.Tensor,
        num_non_exiting_tiles: torch.Tensor,
        tile_tokens_dim: int,
    ) -> None:
        assert input.is_cuda and input.is_contiguous(), "input must be a contiguous CUDA tensor"
        assert input.data_ptr() % 16 == 0, "input must be 16-byte aligned"
        elems_per_vec = 16 // input.element_size()
        assert input.shape[-1] % elems_per_vec == 0, (
            f"input.shape[-1] ({input.shape[-1]}) must be a multiple of {elems_per_vec}"
        )
        assert tile_idx_to_mn_limit.is_cuda and tile_idx_to_mn_limit.is_contiguous(), (
            "tile_idx_to_mn_limit must be a contiguous CUDA tensor (host pointers fault)"
        )
        assert num_non_exiting_tiles.is_cuda and num_non_exiting_tiles.is_contiguous(), (
            "num_non_exiting_tiles must be a contiguous CUDA tensor (host pointers fault)"
        )
        assert tile_idx_to_mn_limit.device == input.device, (
            "tile_idx_to_mn_limit must match input device"
        )
        assert num_non_exiting_tiles.device == input.device, (
            "num_non_exiting_tiles must match input device"
        )
        assert tile_tokens_dim > 0, "tile_tokens_dim must be positive"


moe_gelu = MoeGelu()
