# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the inkling2_vision_embed entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.inkling2.ops.vision.inkling2_vision_embed import (
    inkling2_vision_embed as op,
)
from tensorrt_llm._torch.modeling_v2.models.inkling2.ops.vision.inkling2_vision_embed import (
    patch_positions,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "inkling2_vision_embed requires a CUDA device"

HIDDEN, MERGE, SIDE, PATCH, TILE = 1024, 2, 32, 20, 40


def _build(grids, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    tiles = sum(rows * cols for rows, cols in grids)
    width = PATCH * PATCH * 3
    # The processor's normalized pixels, the checkpoint's magnitudes for the rest.
    pixels = (2 * torch.rand(tiles, TILE, TILE, 3, generator=g, device="cuda") - 1).to(
        torch.bfloat16
    )
    grid_thw = torch.tensor([[1, rows, cols] for rows, cols in grids])
    patch_weight = (torch.randn(HIDDEN, width, generator=g, device="cuda") / width**0.5).to(
        torch.bfloat16
    )
    table = (0.2 * torch.randn(SIDE * SIDE, HIDDEN, generator=g, device="cuda")).to(torch.bfloat16)
    cls = (0.02 * torch.randn(HIDDEN, generator=g, device="cuda")).to(torch.bfloat16)
    return pixels, grid_thw, patch_weight, table, cls, MERGE, SIDE


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    grids = cell.spec["grids"]
    args = _build(grids, zlib.crc32(cell.why.encode()) % 2**31)
    out = op(*args)
    ref = op.reference(*args)
    rows = sum(r * c for r, c in grids) * MERGE * MERGE + len(grids)
    assert out.shape == ref.shape == (rows, HIDDEN)
    # The op rounds three times (the patch embedding, the position term, their sum), the
    # reference once: each element within one bf16 spacing of the row's scale (2 units here), and
    # an RMS of three roundings (measured 0.72 units at these cells).
    assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=1.0)


def test_a_class_token_leads_each_image():
    pixels, grid_thw, patch_weight, table, cls, merge, side = _build(((2, 1), (1, 3)), 1)
    out = op(pixels, grid_thw, patch_weight, table, cls, merge, side)
    first = 1 + 2 * 1 * merge * merge
    assert torch.equal(out[0], cls) and torch.equal(out[first], cls)
    assert not torch.equal(out[1], cls)


def test_patches_follow_the_mergers_order():
    """Within a tile the patches are row-major: patch (0, 1) of tile 0 is the tile's top-right
    20x20 pixels, which the reference reads from the same place."""
    positions = patch_positions([(2, 3)], MERGE)
    assert positions[:4].tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert positions[4:8].tolist() == [[0, 2], [0, 3], [1, 2], [1, 3]]
    assert positions[12:16].tolist() == [[2, 0], [2, 1], [3, 0], [3, 1]]


def test_the_position_term_is_the_resized_grid_and_not_its_transpose():
    """A 1 x 3-tile image reads a 2 x 6 patch grid: transposing rows and columns of the grid
    moves the result far past the cell tolerance."""
    pixels, grid_thw, patch_weight, table, cls, merge, side = _build(((1, 3),), 2)
    out = op(pixels, grid_thw, patch_weight, table, cls, merge, side)
    transposed = table.reshape(side, side, HIDDEN).transpose(0, 1).reshape(side * side, HIDDEN)
    wrong = op.reference(pixels, grid_thw, patch_weight, transposed, cls, merge, side)
    assert (out.float() - wrong.float()).abs().mean() > 0.05


def test_guard_refuses_a_grid_that_misses_tiles():
    pixels, grid_thw, patch_weight, table, cls, merge, side = _build(((2, 2),), 3)
    with pytest.raises(AssertionError, match="every tile"):
        with validating(op):
            op(pixels[:3], grid_thw, patch_weight, table, cls, merge, side)
