# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bitwise five-layer DFlash2 window copy from managed FP8 pages to a private ring."""

import torch
import triton
import triton.language as tl


@triton.jit
def _ring_row_offset(layer, layer_stride, page, page_stride, row, row_stride):
    return (
        tl.cast(layer, tl.int64) * layer_stride
        + tl.cast(page, tl.int64) * page_stride
        + tl.cast(row, tl.int64) * row_stride
    )


@triton.jit(do_not_specialize=["first_position", "length", "slot"])
def _copy_seed(
    p0,
    p1,
    p2,
    p3,
    p4,
    ring,
    table,
    page_ids,
    first_position,
    length,
    slot,
    src_page_stride,
    src_row_stride,
    dst_layer_stride,
    dst_page_stride,
    dst_row_stride,
    table_stride,
    RING_ROWS: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    layer = tl.program_id(1)
    source = p0
    if layer == 1:
        source = p1
    elif layer == 2:
        source = p2
    elif layer == 3:
        source = p3
    elif layer == 4:
        source = p4

    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, COLS)
    valid_row = row < length
    first = tl.cast(first_position, tl.int64)
    position = first + row
    page = tl.load(page_ids + (position // 64 - first // 64), valid_row, 0).to(tl.int64)
    ring_row = position % RING_ROWS
    dst_page = tl.load(
        table + tl.cast(slot, tl.int64) * table_stride + ring_row // 32, valid_row, 0
    )
    src_offset = page * src_page_stride + (position % 64) * src_row_stride
    dst_offset = _ring_row_offset(
        layer, dst_layer_stride, dst_page, dst_page_stride, ring_row % 32, dst_row_stride
    )
    mask = valid_row[:, None] & (col[None, :] < 576)
    value = tl.load(source + src_offset[:, None] + col[None, :], mask, 0)
    tl.store(ring + dst_offset[:, None] + col[None, :], value, mask)


def copy_draft_ring(pools, ring, table, page_ids, first, length, slot):
    """Launch on the current execution stream with physical IDs for only the live source pages."""
    _copy_seed[(triton.cdiv(length, 4), 5)](
        *(p.view(torch.uint8) for p in pools),
        ring.view(torch.uint8),
        table,
        page_ids,
        first,
        length,
        slot,
        pools[0].stride(0),
        pools[0].stride(1),
        ring.stride(0),
        ring.stride(1),
        ring.stride(4),
        table.stride(0),
        RING_ROWS=1056,
        ROWS=4,
        COLS=1024,
        num_warps=4,
    )
