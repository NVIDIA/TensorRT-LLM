# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inkling 2's vision embedding: images' tiles to the vision transformer's input sequence.

A tile (one text token, `merge x merge` patches) is cut into its patches; a patch's values (pixel
rows, pixel columns, channels) go through the patch embedding, a linear layer without bias, and
get the learned `side x side` position grid bilinearly interpolated to the image's patch grid
(half-pixel centers, out-of-range taps clamped to the edge: `F.interpolate(mode="bilinear",
align_corners=False)` of the grid, read at each patch). An image's sequence is its class token
(`class_embedding + cls_position_embedding`, summed by the caller) and then its patches, tiles
row-major and each tile's patches row-major: the order the merger consumes them in. Images follow
one another.

`patch_positions` gives each patch's row and column in its image's patch grid in that order; the
2-D rotary reads them too.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._utils import maybe_pin_memory


def tile_grids(grid_thw: torch.Tensor) -> list[tuple[int, int]]:
    """Each image's tile rows and columns, from the processor's host `image_grid_thw` `[I, 3]`."""
    grids = []
    for frames, rows, cols in grid_thw.tolist():
        assert frames == 1 and rows >= 1 and cols >= 1, (
            f"an image's grid is (1, rows, cols); got {grid_thw.tolist()}"
        )
        grids.append((int(rows), int(cols)))
    return grids


def patch_positions(grids: Sequence[tuple[int, int]], merge: int) -> torch.Tensor:
    """Each patch's (row, column) in its image's patch grid, int64 `[patches, 2]` on the host, in
    sequence order: tiles row-major, a tile's `merge x merge` patches row-major."""
    inner = torch.arange(merge)
    parts = []
    for rows, cols in grids:
        shape = (rows, cols, merge, merge)
        r = torch.arange(rows)[:, None, None, None] * merge + inner[None, None, :, None]
        c = torch.arange(cols)[None, :, None, None] * merge + inner[None, None, None, :]
        parts.append(torch.stack((r.expand(shape).reshape(-1), c.expand(shape).reshape(-1)), 1))
    return torch.cat(parts)


def _axis_taps(index: torch.Tensor, size: int, side: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear taps into a `side`-long grid axis for positions `index` of an axis `size` long:
    `[n, 2]` int64 taps (clamped to the grid) and `[n, 2]` fp32 weights."""
    src = (index.float() + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    offsets = torch.arange(2)
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)
    weights = (1 - (src[:, None] - floor[:, None] - offsets).abs()).clamp(min=0)
    return taps, weights


def interpolation_taps(
    grids: Sequence[tuple[int, int]], merge: int, side: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """For every patch in sequence order, the 4 rows of the flattened position grid it reads,
    `[patches, 4]` int64, and their weights, `[patches, 4]` fp32, on the host."""
    indices, weights = [], []
    for rows, cols in grids:
        pos = patch_positions([(rows, cols)], merge)
        row_taps, row_w = _axis_taps(pos[:, 0], rows * merge, side)
        col_taps, col_w = _axis_taps(pos[:, 1], cols * merge, side)
        indices.append((row_taps[:, :, None] * side + col_taps[:, None, :]).reshape(-1, 4))
        weights.append((row_w[:, :, None] * col_w[:, None, :]).reshape(-1, 4))
    return torch.cat(indices), torch.cat(weights)


def _patches(pixel_values: torch.Tensor, merge: int) -> torch.Tensor:
    """Tiles `[N, tile, tile, C]` as their patches' flattened values `[N * merge**2, patch**2 * C]`,
    in sequence order."""
    n, tile, _, channels = pixel_values.shape
    patch = tile // merge
    return (
        pixel_values.reshape(n, merge, patch, merge, patch, channels)
        .transpose(2, 3)
        .reshape(n * merge * merge, patch * patch * channels)
    )


class Inkling2VisionEmbed(OpWrapper):
    """`pixel_values` `[N, tile, tile, C]` bf16 (N tiles), the host `grid_thw` `[I, 3]`,
    `patch_weight` `[hidden, patch**2 * C]`, `position_table` `[side**2, hidden]`, `cls` `[hidden]`
    (all bf16) -> the sequence `[N * merge**2 + I, hidden]` bf16; see the module docstring.

    The patch embedding is a bf16 GEMM with fp32 accumulation. The position term is the weighted
    sum of its 4 grid rows in fp32, rounded to bf16 and added to the rounded patch embedding, as
    the reference implementation adds them."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one tile: the smallest image", spec=dict(grids=((1, 1),))),
        Cell(
            why="a 1080p image (27 x 48 tiles): the grid stretched past 32 on both axes",
            spec=dict(grids=((27, 48),)),
        ),
        Cell(
            why="three images of mixed sizes in one call, one narrower than the grid",
            spec=dict(grids=((3, 5), (1, 2), (9, 4))),
        ),
    )

    note = """
    The tile values are the processor's normalized pixels, bf16, channels last. The class token
    takes no position term beyond `cls_position_embedding`, which the caller has added. The
    interpolation weights are those of transformers' `get_vision_interpolation_indices_and_weights`
    (bilinear, align_corners False, border clamp) in fp32.
    """

    def __call__(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        patch_weight: torch.Tensor,
        position_table: torch.Tensor,
        cls: torch.Tensor,
        merge: int,
        side: int,
    ) -> torch.Tensor:
        grids = tile_grids(grid_thw)
        device = pixel_values.device
        patches = cublas_mm(_patches(pixel_values, merge), patch_weight.t())
        indices, weights = interpolation_taps(grids, merge, side)
        indices = maybe_pin_memory(indices).to(device, non_blocking=True)
        weights = maybe_pin_memory(weights).to(device, non_blocking=True)
        position = (position_table[indices].float() * weights[:, :, None]).sum(1)
        patches = patches + position.to(torch.bfloat16)
        lengths = [rows * cols * merge * merge for rows, cols in grids]
        out = torch.empty(
            sum(lengths) + len(grids), patches.shape[1], dtype=torch.bfloat16, device=device
        )
        start = row = 0
        for n in lengths:
            out[row] = cls
            out[row + 1 : row + 1 + n] = patches[start : start + n]
            start += n
            row += n + 1
        return out

    def reference(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        patch_weight: torch.Tensor,
        position_table: torch.Tensor,
        cls: torch.Tensor,
        merge: int,
        side: int,
    ) -> torch.Tensor:
        """Per image: fp32 patch GEMM; the grid resized with `F.interpolate` to the patch grid and
        read in sequence order; the class token first. One bf16 rounding at the end."""
        hidden = patch_weight.shape[0]
        grid = position_table.float().reshape(side, side, hidden).permute(2, 0, 1)[None]
        with true_fp32_matmul():
            patches = _patches(pixel_values, merge).float() @ patch_weight.float().t()
        out = []
        start = 0
        for rows, cols in tile_grids(grid_thw):
            height, width = rows * merge, cols * merge
            resized = F.interpolate(
                grid, size=(height, width), mode="bilinear", align_corners=False
            )
            positions = patch_positions([(rows, cols)], merge)
            position = resized[0][:, positions[:, 0], positions[:, 1]].t()
            n = height * width
            out.append(cls.float()[None])
            out.append(patches[start : start + n] + position)
            start += n
        return torch.cat(out).to(torch.bfloat16)

    def is_valid(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        patch_weight: torch.Tensor,
        position_table: torch.Tensor,
        cls: torch.Tensor,
        merge: int,
        side: int,
    ) -> None:
        assert pixel_values.dtype == torch.bfloat16 and pixel_values.dim() == 4, (
            "pixel_values are bf16 tiles [N, tile, tile, C]"
        )
        n, tile, tile_w, channels = pixel_values.shape
        assert tile == tile_w and tile % merge == 0, "square tiles of merge x merge patches"
        assert not grid_thw.is_cuda, "grid_thw stays on the host"
        grids = tile_grids(grid_thw)
        assert sum(r * c for r, c in grids) == n, "grid_thw describes every tile"
        patch = tile // merge
        assert patch_weight.shape == (patch_weight.shape[0], patch * patch * channels), (
            "patch_weight is [hidden, patch * patch * C]"
        )
        assert position_table.shape == (side * side, patch_weight.shape[0]), (
            "position_table is the flattened [side * side, hidden] grid"
        )
        assert cls.shape == (patch_weight.shape[0],), "cls is one [hidden] row"


inkling2_vision_embed = Inkling2VisionEmbed()
