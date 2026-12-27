# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode a draft KV pool's encoded block offsets into pool block indices and per-row block extents."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec.draft_block_table import (
    decode_draft_page_row as _decode_draft_page_row,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec.draft_block_table import (
    draft_page_row_chunks,
)
from tensorrt_llm._torch.speculative.spec_tail_kernels import (
    decode_draft_block_table as _decode_draft_block_table,
)

# Minimum row width at which single-row decoding tiles across chunks instead of
# running one Triton program across the full row.
_TILED_SINGLE_ROW_MIN_BLOCKS = 4096


class DecodeDraftBlockTable(OpWrapper):
    """Write `table[i, j] = max(src[i, j] - block_offset, 0) // divisor` (int32) and `counts[i]` =
    one past the last `j` with `src[i, j] >= block_offset`, 0 when none (int64), for every row i of
    `src`, in place; returns None.

    `src` is [rows, blocks] (any strides, any integer dtype; entries below `block_offset` are
    unused slots); `table` is [>= rows, blocks] with a unit inner stride, `counts` [>= rows]. Rows
    of `table` and `counts` past `rows` are left as they are.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"{rows} rows x {blocks} blocks, divisor {divisor}, offset {block_offset}: {why}",
            spec=dict(
                rows=rows,
                blocks=blocks,
                divisor=divisor,
                table_rows=table_rows,
                block_offset=block_offset,
            ),
        )
        for rows, blocks, divisor, table_rows, block_offset, why in (
            (1, 64, 2, 8, 0, "one decode request, K/V pair pool (kv_factor 2)"),
            (16, 257, 2, 64, 0, "a decode batch just past 32k context over 128-token pages"),
            (64, 1024, 2, 64, 0, "64 slots x 128k context over 128-token pages"),
            (8, 40, 1, 32, 0, "kv_factor 1 pool, a block count that is not a power of two"),
            (
                2,
                4100,
                2,
                4,
                0,
                "more than 2048 blocks: the kernel loops over its 2048-wide row block",
            ),
            (
                1,
                16388,
                5,
                2,
                3,
                "single-row long page table tiled across chunks with nonzero layer offset",
            ),
        )
    )
    note = """
    The DFlash / DSpark workers of Kimi K3.1 call it once per step, before the
    drafter runs, when the drafter's context K / V lives in a draft KV pool or
    shared target KV manager offsets (not the standalone unified draft cache and
    not the private arena): `src` is that pool's plane-0 rows of the TRTLLM
    metadata's block offsets, `divisor` the pool's kv factor, `block_offset` the
    layer's K-buffer offset within each physical slot, and `table` / `counts`
    the worker's persistent block-table buffers (fixed addresses, so a captured
    graph keeps reading them).

    Multi-row or short-row batches run one Triton program per row; single-row
    tables with at least 4096 blocks tile across 128-column chunks and reduce
    the valid extent in a second launch (reusing caller-supplied `extents`
    scratch when provided). Integer arithmetic only, exact and deterministic.
    Compiles on first use (warm outside CUDA-graph capture). No internal state.

    ARCHS lists only what was driven: sm_103 (GB300) and sm_107 (VR200).
    """

    def __call__(
        self,
        src: torch.Tensor,
        divisor: int,
        table: torch.Tensor,
        counts: torch.Tensor,
        block_offset: int = 0,
        extents: torch.Tensor | None = None,
    ) -> None:
        rows, blocks = src.shape
        if rows == 0:
            return
        if blocks == 0:
            counts[:rows].zero_()
            return
        if (
            rows == 1
            and blocks >= _TILED_SINGLE_ROW_MIN_BLOCKS
            and table.shape[-1] == blocks
            and table.stride(-1) == 1
        ):
            _decode_draft_page_row(src[0], table[0], counts, divisor, block_offset, extents=extents)
            return
        _decode_draft_block_table(src, divisor, table, counts, block_offset=block_offset)

    def reference(
        self,
        src: torch.Tensor,
        divisor: int,
        table: torch.Tensor,
        counts: torch.Tensor,
        block_offset: int = 0,
        extents: torch.Tensor | None = None,
    ) -> None:
        """Writes the same rows of `table` and `counts` with torch ops."""
        del extents
        rows, blocks = src.shape
        if rows == 0:
            return
        if blocks == 0:
            counts[:rows].zero_()
            return
        encoded = src.to(torch.int64)
        valid = encoded >= block_offset
        relative = torch.where(valid, encoded - block_offset, torch.zeros_like(encoded))
        table[:rows] = torch.div(relative, divisor, rounding_mode="floor").to(table.dtype)
        # One past the last backed entry, as positions are indexed from entry 0.
        ends = torch.arange(1, blocks + 1, device=encoded.device).expand_as(encoded)
        extent = torch.where(valid, ends, torch.zeros_like(ends))
        counts[:rows] = extent.max(dim=1).values.to(counts.dtype)

    def is_valid(
        self,
        src: torch.Tensor,
        divisor: int,
        table: torch.Tensor,
        counts: torch.Tensor,
        block_offset: int = 0,
        extents: torch.Tensor | None = None,
    ) -> None:
        # One program per row of `src` writes row `i` of `table` and entry `i` of `counts`
        # unguarded: shorter outputs are written past their end.
        rows, blocks = src.shape
        assert table.shape[0] >= rows and counts.shape[0] >= rows, (
            f"table ({table.shape[0]} rows) and counts ({counts.shape[0]}) must cover the "
            f"{rows} rows of src"
        )
        assert table.shape[-1] == blocks and table.stride(-1) == 1, (
            f"table must match src width {blocks} with unit inner stride "
            f"(got shape={tuple(table.shape)}, stride={table.stride(-1)})"
        )
        assert divisor > 0, "divisor must be positive"
        if extents is not None:
            assert extents.dtype == torch.int32 and extents.device == src.device, (
                f"extents must be int32 on {src.device} "
                f"(got dtype={extents.dtype}, device={extents.device})"
            )


decode_draft_block_table = DecodeDraftBlockTable()


def alloc_decode_draft_block_extents(blocks: int, device: torch.device) -> torch.Tensor | None:
    """Allocate persistent int32 scratch for tiled single-row page-table decode when eligible."""
    if blocks < _TILED_SINGLE_ROW_MIN_BLOCKS:
        return None
    return torch.empty(draft_page_row_chunks(blocks), dtype=torch.int32, device=device)
