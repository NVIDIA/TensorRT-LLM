# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-row hole flags of an index owner's decode descriptors in one launch (`full_logits_sm107.hole_rows`)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

_NATIVE_ROWS = 64  # rows of a native index page


class Csa2IndexerHoles(OpWrapper):
    """`holes [n] int32`: 1 where a row's first `ceil(visible / 64)` pages (at most `cap`) include an unmapped one;
    `valid` `[n, cap]` bool and `visible` `[n]` int32 come from `csa2_indexer_descriptors`."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="TP16 LL decode: one request of six rows over a long history, every page mapped",
            spec=dict(rows=6, pages=4096, first=262013, unmapped=()),
        ),
        Cell(
            why="TP16 LL decode: an unmapped page that only the last two rows see",
            spec=dict(rows=6, pages=4096, first=262013, unmapped=("boundary",)),
        ),
        Cell(
            why="unmapped pages only past every row's keys (no hole), one row's page 0 unmapped",
            spec=dict(rows=8, pages=640, first=30000, unmapped=("past",), zero_page_row=7),
        ),
        Cell(
            why="rows not 16-byte aligned (99 pages): the byte loads; a row without visible keys",
            spec=dict(rows=6, pages=99, first=5052, unmapped=("boundary", "past"), empty_row=2),
        ),
        Cell(
            why="visible lengths past the table: the flags stop at its last page",
            spec=dict(rows=4, pages=48, first=4000, unmapped=("last",)),
        ),
    )
    note = "Integer flags: every cell is compared bit for bit with the reference."

    def __call__(self, valid: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.kernels.full_logits_sm107 import (
            hole_rows,
        )

        return hole_rows(valid, visible)

    def reference(self, valid: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        """A row's visible pages as a column mask, then any unmapped one among them."""
        pages = (visible.long().clamp(min=0) + _NATIVE_ROWS - 1) // _NATIVE_ROWS
        cols = torch.arange(valid.shape[1], device=valid.device)
        return ((cols[None, :] < pages[:, None]) & ~valid).any(1).to(torch.int32)

    def is_valid(self, valid: torch.Tensor, visible: torch.Tensor) -> None:
        assert valid.dtype == torch.bool and valid.dim() == 2 and valid.stride(1) == 1, (
            "row-major [rows, pages] bool page validity"
        )
        assert visible.dtype == torch.int32 and visible.shape == (valid.shape[0],), (
            "one int32 visible length per row"
        )
        assert visible.is_contiguous() and visible.device == valid.device

    @staticmethod
    def prepare(device: torch.device) -> None:
        """Build the kernel when this device loads the model."""
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.kernels.full_logits_sm107 import (
            hole_rows_prime,
        )

        hole_rows_prime(device.index if device.index is not None else torch.cuda.current_device())


csa2_indexer_holes = Csa2IndexerHoles()
