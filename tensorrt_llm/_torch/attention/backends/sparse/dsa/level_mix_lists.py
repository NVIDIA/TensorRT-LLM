# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix, DSA generation: the two index lists a two-source attention kernel reads in place.

The PrimTS D576 sparse MLA kernel (``BatchSparseMLADecodePagedTSWrapper`` with ``kv_cache_format="fp8"`` and
``extra_kv_cache_format="nvfp4.fp8rope"``) takes two KV pools and, per query row, one index list and one live
length for each. With level mix the pools are the two GPU cache levels:

- primary: the level-0 pool as rows of 576 FP8 bytes (512 NoPE + 64 RoPE);
- extra: the read-in-place pool as 352-byte ``fp8rope`` records.

``two_level_lists`` splits each query row's top-k (KV positions) by the level the position's block is in and
writes each list without gaps, so that the kernel reads exactly the selected rows, each where it lies. Nothing
of the KV is read or written here.

The row numbers do not contain the layer: ``page * rows per page + token in block``. The caller hands the
kernel each layer's own view of the two pools (the pool from the layer's first row on), so the layers of one
indexer group, which share a top-k, share one pair of lists.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _two_level_lists_kernel(
    request_ptr,
    position_ptr,
    position_stride,
    primary_ptr,
    primary_stride,
    extra_ptr,
    extra_stride,
    primary_len_ptr,
    extra_len_ptr,
    count_ptr,
    table0_ptr,
    table0_stride,
    table1_ptr,
    table1_stride,
    num_requests,
    max_blocks,
    width,
    level0_page_rows,
    level0_rows,
    level1_page_rows,
    level1_rows,
    weight,
    TOKENS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One program per query row: split the row's selection into two gap-free row lists.

    Entry ``k`` of the row is KV position ``position[k]`` of batch request ``request``; its block is
    ``position // TOKENS``.

    - Block in level 0 (``table0 >= 0``): row ``slot * level0_page_rows + token in block`` goes to ``primary``.
    - Block in the read-in-place level (``table0 < 0``, ``table1 >= 0``): row ``slot * level1_page_rows +
      token in block`` goes to ``extra``.
    - Neither (or a row past the pool): the entry is in no list. Counted in ``count[2]``.

    Each list keeps the selection order and is followed by -1 up to ``width``. ``count[0]`` / ``count[1]``
    grow by ``weight`` times the rows listed for level 0 / the read-in-place level, ``count[2]`` by the selected
    positions that are in neither.
    """
    row = tl.program_id(0).to(tl.int64)
    request = tl.load(request_ptr + row)
    cols = tl.arange(0, BLOCK_K)
    in_row = cols < width
    position = tl.load(position_ptr + row * position_stride + cols, mask=in_row, other=-1)
    selected = in_row & (position >= 0)
    block = position // TOKENS
    token = (position % TOKENS).to(tl.int64)
    valid = selected & (block < max_blocks) & (request >= 0) & (request < num_requests)
    request64 = request.to(tl.int64)
    page0 = tl.load(table0_ptr + request64 * table0_stride + block, mask=valid, other=-1)
    page1 = tl.load(table1_ptr + request64 * table1_stride + block, mask=valid, other=-1)
    row0 = page0.to(tl.int64) * level0_page_rows + token
    row1 = page1.to(tl.int64) * level1_page_rows + token
    in0 = valid & (page0 >= 0) & (row0 < level0_rows)
    in1 = valid & (page0 < 0) & (page1 >= 0) & (row1 < level1_rows)
    rank0 = tl.cumsum(in0.to(tl.int32), axis=0) - 1
    rank1 = tl.cumsum(in1.to(tl.int32), axis=0) - 1
    count0 = tl.sum(in0.to(tl.int32), axis=0)
    count1 = tl.sum(in1.to(tl.int32), axis=0)

    # The tail of each list first, then its rows: the two stores of a list never touch the same entry, so the
    # threads of the program need no order between them.
    tl.store(primary_ptr + row * primary_stride + cols, -1, mask=in_row & (cols >= count0))
    tl.store(extra_ptr + row * extra_stride + cols, -1, mask=in_row & (cols >= count1))
    tl.store(primary_ptr + row * primary_stride + rank0, row0.to(tl.int32), mask=in0)
    tl.store(extra_ptr + row * extra_stride + rank1, row1.to(tl.int32), mask=in1)
    tl.store(primary_len_ptr + row, count0)
    tl.store(extra_len_ptr + row, count1)
    missing = tl.sum((selected & ~(in0 | in1)).to(tl.int32), axis=0)
    tl.atomic_add(count_ptr, (count0 * weight).to(tl.int64))
    tl.atomic_add(count_ptr + 1, (count1 * weight).to(tl.int64))
    tl.atomic_add(count_ptr + 2, missing.to(tl.int64))


@triton.jit
def _compact_rows_kernel(
    index_ptr,
    index_stride,
    out_ptr,
    out_stride,
    length_ptr,
    width,
    num_pool_rows,
    BLOCK_K: tl.constexpr,
):
    """One program per query row: the row's non-negative entries first, in order, then -1; and their number."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_K)
    in_row = cols < width
    index = tl.load(index_ptr + row * index_stride + cols, mask=in_row, other=-1)
    listed = in_row & (index >= 0) & (index < num_pool_rows)
    rank = tl.cumsum(listed.to(tl.int32), axis=0) - 1
    count = tl.sum(listed.to(tl.int32), axis=0)
    # Disjoint entries, as in _two_level_lists_kernel.
    tl.store(out_ptr + row * out_stride + cols, -1, mask=in_row & (cols >= count))
    tl.store(out_ptr + row * out_stride + rank, index, mask=listed)
    tl.store(length_ptr + row, count)


def compact_row_list(
    indices: torch.Tensor, out: torch.Tensor, lengths: torch.Tensor, num_pool_rows: int
) -> None:
    """Remove the gaps of a row list: one GPU cache level, read by the two-source kernel as its first source.

    Args:
        indices: ``[query rows, k]`` int32, rows contiguous: pool rows, -1 (anywhere) for none.
        out: ``[>= query rows, k]`` int32, rows contiguous: receives each row's pool rows in order, then -1.
        lengths: ``[>= query rows]`` int32, contiguous: receives the number of pool rows of each query row.
        num_pool_rows: Rows of the pool; an entry at or past it is not listed.
    """
    num_rows, width = indices.shape
    if num_rows == 0 or width == 0:
        return
    assert indices.dtype == out.dtype == lengths.dtype == torch.int32
    assert indices.stride(1) == 1 and out.stride(1) == 1 and lengths.is_contiguous()
    assert out.shape[0] >= num_rows and out.shape[1] >= width and lengths.numel() >= num_rows
    _compact_rows_kernel[(num_rows,)](
        indices,
        indices.stride(0),
        out,
        out.stride(0),
        lengths,
        width,
        num_pool_rows,
        BLOCK_K=triton.next_power_of_2(width),
    )


def two_level_lists(
    requests: torch.Tensor,
    positions: torch.Tensor,
    table0: torch.Tensor,
    table1: torch.Tensor,
    primary: torch.Tensor,
    primary_lengths: torch.Tensor,
    extra: torch.Tensor,
    extra_lengths: torch.Tensor,
    counts: torch.Tensor,
    *,
    tokens_per_block: int,
    level0_page_rows: int,
    level0_rows: int,
    level1_page_rows: int,
    level1_rows: int,
    weight: int = 1,
) -> None:
    """Split a generation step's top-k into the level-0 row list and the read-in-place row list.

    Args:
        requests: ``[query rows]`` int32, contiguous: the batch row of each query row's request.
        positions: ``[query rows, k]`` int32, rows contiguous: the KV positions each query row selected, -1 for
            none.
        table0: ``[requests, blocks]`` int32: the block's slot in level 0, negative if not there.
        table1: ``[requests, blocks]`` int32: the block's slot in the read-in-place level, negative if not
            there.
        primary: ``[>= query rows, k]`` int32, rows contiguous: receives, per query row, the level-0 rows
            ``slot * level0_page_rows + token in block`` of its selected positions, in selection order, then -1.
        primary_lengths: ``[>= query rows]`` int32, contiguous: receives the number of rows in each list.
        extra: as ``primary``, for the read-in-place rows ``slot * level1_page_rows + token in block``.
        extra_lengths: as ``primary_lengths``.
        counts: ``[3]`` int64: grows by ``weight`` x the rows listed for level 0, ``weight`` x the rows listed
            for the read-in-place level, and the selected positions that are in neither level.
        tokens_per_block: Tokens per block.
        level0_page_rows: Rows from one level-0 slot to the next.
        level0_rows: Rows the kernel may read from its level-0 source; a row at or past it is not listed.
        level1_page_rows: Rows (records) from one read-in-place slot to the next.
        level1_rows: Rows the kernel may read from its read-in-place source.
        weight: Layers that read these lists (an indexer group shares them).
    """
    num_rows, width = positions.shape
    if num_rows == 0 or width == 0:
        return
    assert requests.dtype == positions.dtype == primary.dtype == extra.dtype == torch.int32
    assert table0.dtype == table1.dtype == torch.int32 and counts.dtype == torch.int64
    assert primary_lengths.dtype == extra_lengths.dtype == torch.int32
    assert requests.is_contiguous() and requests.numel() >= num_rows
    assert positions.stride(1) == 1 and primary.stride(1) == 1 and extra.stride(1) == 1
    assert primary.shape[0] >= num_rows and extra.shape[0] >= num_rows
    assert primary.shape[1] >= width and extra.shape[1] >= width
    assert primary_lengths.is_contiguous() and extra_lengths.is_contiguous()
    assert primary_lengths.numel() >= num_rows and extra_lengths.numel() >= num_rows
    assert table0.stride(1) == 1 and table1.stride(1) == 1 and counts.numel() >= 3
    _two_level_lists_kernel[(num_rows,)](
        requests,
        positions,
        positions.stride(0),
        primary,
        primary.stride(0),
        extra,
        extra.stride(0),
        primary_lengths,
        extra_lengths,
        counts,
        table0,
        table0.stride(0),
        table1,
        table1.stride(0),
        min(table0.shape[0], table1.shape[0]),
        min(table0.shape[1], table1.shape[1]),
        width,
        level0_page_rows,
        level0_rows,
        level1_page_rows,
        level1_rows,
        weight,
        TOKENS=tokens_per_block,
        BLOCK_K=triton.next_power_of_2(width),
    )
