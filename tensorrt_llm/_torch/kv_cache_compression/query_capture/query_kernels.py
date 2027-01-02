# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Copy selected native Q bytes from token-major projections into KVCC slots."""

import torch
import triton
import triton.language as tl

from tensorrt_llm.math_utils import ceil_div

from .attention_sources import QueryKey

_BLOCK = 4096


@triton.jit(do_not_specialize=["limit", "slot_rows", "ring", "span_count"])
def _store_query_rows_kernel(
    src,
    dst,
    indices,
    pitch,
    limit,
    slot_rows,
    ring,
    span_count,
    ROW_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # X covers all row tiles, including prompts longer than the CUDA Y dimension.
    tiles: tl.constexpr = tl.cdiv(ROW_BYTES, BLOCK)
    program = tl.program_id(0)
    row = program // tiles
    span = tl.program_id(1) + tl.program_id(2) * tl.num_programs(1)
    if span >= span_count:
        return
    p = indices + span * 4
    count = tl.load(p + 3)
    if row >= count:
        return
    source = tl.load(p + 1)
    if source + count > limit:
        return
    slot = tl.load(p).to(tl.int64)
    start = tl.load(p + 2)
    # Verification rows live beyond the ring until sampling accepts them.
    target = start + row
    target = tl.where((start < ring) & (target >= ring), target - ring, target)
    read = (source.to(tl.int64) + row) * pitch
    write = (slot * slot_rows + target) * ROW_BYTES
    col = program % tiles * BLOCK + tl.arange(0, BLOCK)
    q = src.to(tl.pointer_type(tl.uint8))
    out = dst.to(tl.pointer_type(tl.uint8))
    value = tl.load(q + read + col, mask=col < ROW_BYTES)
    tl.store(out + write + col, value, mask=col < ROW_BYTES)


class QueryBufferView:
    """View KVCC storage and launch row copies in the producer's native format."""

    def __init__(
        self,
        key: QueryKey,
        column: int,
        buffer_id: int,
        data: torch.Tensor,
        dtype: torch.dtype,
        capacity: int,
        rows_per_slot: int,
        ring_size: int,
    ) -> None:
        self.key, self.field_column, self.buffer_id = key, column, buffer_id
        end = capacity * rows_per_slot
        heads, dim = data.shape[1:]
        # An alternate dtype can share the native allocation without changing its slot pitch.
        rows = data[:end].view(dtype).view(capacity, -1, heads, dim)
        self.flat_rows = rows.flatten(0, 1)
        self.rings = rows[:, :ring_size]
        self.slots = self.rings.unbind(0)
        width = data.size(0) - end
        self.ordered_rows = data[end:].view(dtype).view(-1, heads, dim)[:width] if width else None
        self._slot_stride, self._ring_size = rows.size(1), ring_size
        self._row_elements = heads * dim
        self._element_bytes = dtype.itemsize
        self._row_bytes = self._row_elements * self._element_bytes
        self._tiles_per_row = ceil_div(self._row_bytes, _BLOCK)

    def matches_layout(self, query: torch.Tensor) -> bool:
        """Allow token-major Q or the Q prefix of a pitched QKV projection."""
        rows = self.flat_rows
        if query.device != rows.device or query.ndim not in (2, 3):
            return False
        strides = query.stride()
        if strides[0] < self._row_elements:
            return False
        if query.ndim == 2:
            return strides[1] == 1 and query.size(1) >= self._row_elements
        return query.shape[1:] == rows.shape[1:] and strides[1:] == rows.stride()[1:]

    def window(self, slot: int, start: int, length: int) -> torch.Tensor:
        """Only a wrapped window needs the reserved scratch rows."""
        rows = self.slots[slot]
        if length == self._ring_size and not start:
            return rows
        end = start + length
        if end <= self._ring_size:
            return rows[start:end]
        return torch.cat((rows[start:], rows[: end - self._ring_size]), out=self.ordered_rows)

    def store_rows(
        self,
        query: torch.Tensor,
        indices: torch.Tensor,
        max_rows: int,
        span_count: int | None = None,
    ) -> None:
        """Launch once per field, splitting oversized batches across CUDA Y and Z."""
        count = indices.size(0) if span_count is None else span_count
        grid_y = min(count, 65535)
        grid = (max_rows * self._tiles_per_row, grid_y, ceil_div(count, grid_y))
        _store_query_rows_kernel[grid](
            query,
            self.rings,
            indices,
            query.stride(0) * self._element_bytes,
            query.size(0),
            self._slot_stride,
            self._ring_size,
            count,
            self._row_bytes,
            _BLOCK,
        )
