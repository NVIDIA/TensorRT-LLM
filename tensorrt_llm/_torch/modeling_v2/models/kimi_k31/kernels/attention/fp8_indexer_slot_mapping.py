# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Byte addresses of the FP8 index keys and FP32 scales in a cached context batch."""

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=["length", "columns", "row_stride", "request", "begin"],
    do_not_specialize_on_alignment=["length", "columns", "row_stride", "request", "begin"],
)
def _fp8_indexer_slot_mapping(table, keys, scales, length, columns, row_stride, request, begin):
    pos = tl.program_id(0).to(tl.int64) * 512 + tl.arange(0, 512)
    live = pos < length
    col = tl.minimum(pos // 64, columns - 1)
    page = tl.load(table + request.to(tl.int64) * row_stride + col, mask=live, other=0).to(tl.int64)
    base = page * (64 * (128 + 4))
    lane = pos % 64
    tl.store(keys + begin + pos, base + lane * 128, mask=live)
    tl.store(scales + begin + pos, base + 64 * 128 + lane * 4, mask=live)


def fp8_indexer_slot_mapping(
    table: torch.Tensor, lengths: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each request's first `length` tokens using its current physical page table."""
    keys = torch.empty(sum(lengths), dtype=torch.int64, device=table.device)
    scales = torch.empty_like(keys)
    begin = 0
    for request, length in enumerate(lengths):
        if length:
            _fp8_indexer_slot_mapping[(triton.cdiv(length, 512),)](
                table, keys, scales, length, table.shape[1], table.stride(0), request, begin
            )
            begin += length
    return keys, scales
