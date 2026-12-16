# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tile a long DSpark page-table row across the GPU and reduce its valid extent."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

DRAFT_PAGE_TILE = 128


@triton.jit
def _decode_draft_page_tiles(
    offsets,
    table,
    extents,
    columns: tl.constexpr,
    stride: tl.constexpr,
    divisor: tl.constexpr,
    block_offset: tl.constexpr,
    tile: tl.constexpr,
):
    chunk = tl.program_id(0)
    col = chunk * tile + tl.arange(0, tile)
    mask = col < columns
    encoded = tl.load(offsets + col.to(tl.int64) * stride, mask=mask, other=0).to(tl.int64)
    valid = mask & (encoded >= block_offset)
    relative = tl.where(valid, encoded - block_offset, 0)
    tl.store(table + col, (relative // divisor).to(tl.int32), mask=mask)
    end = tl.max(tl.where(valid, col + 1, 0), axis=0)
    tl.store(extents + chunk, end)


@triton.jit
def _reduce_draft_page_extent(extents, count, chunks: tl.constexpr, block: tl.constexpr):
    idx = tl.arange(0, block)
    ends = tl.load(extents + idx, mask=idx < chunks, other=0)
    tl.store(count, tl.max(ends, axis=0))


def draft_page_row_chunks(columns: int) -> int:
    """Number of tiled chunks (and int32 scratch elements) for a row of ``columns`` pages."""
    return triton.cdiv(columns, DRAFT_PAGE_TILE) if columns > 0 else 0


def decode_draft_page_row(
    offsets: torch.Tensor,
    table: torch.Tensor,
    count: torch.Tensor,
    divisor: int,
    block_offset: int,
    extents: torch.Tensor | None = None,
) -> None:
    """Decode one row into contiguous page IDs and the position past its last backed page."""
    columns = offsets.numel()
    if columns == 0:
        count[0] = 0
        return
    chunks = draft_page_row_chunks(columns)
    if extents is None or extents.numel() < chunks:
        extents = torch.empty(chunks, dtype=torch.int32, device=offsets.device)
    _decode_draft_page_tiles[(chunks,)](
        offsets,
        table,
        extents,
        columns,
        offsets.stride(0),
        int(divisor),
        int(block_offset),
        DRAFT_PAGE_TILE,
    )
    _reduce_draft_page_extent[(1,)](extents, count, chunks, triton.next_power_of_2(chunks))
