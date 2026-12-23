# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The generation rows' top-16 block select, written token-major into the plan's table.

Between the Q8KV4 index score and the sparse decode attention, one kernel (`minimax_m31_tp8_select_token_major`,
csrc/attnSelectTokenMajor.cu) runs MSA's forced-tail top-16 selection (the same selected set, ties included), sorts the
16 ids ascending with -1 last, and writes them token-major `[rows, heads, 16]` into a persistent table made here
(`new_table`). The select launches as a programmatic dependent of the score kernel: it reads the scores after its
grid-dependency wait.
"""

from __future__ import annotations

import torch

TOPK = 16


def _op():
    from .. import native_ops

    return native_ops.minimax_m31_tp8_select_token_major


def new_table(rows: int, heads: int, device: torch.device) -> torch.Tensor:
    """A persistent [rows, heads, 16] int32 table, -1 filled."""
    return torch.full((rows, heads, TOPK), -1, dtype=torch.int32, device=device)


def select_token_major(
    scores: torch.Tensor,
    num_valid_pages: torch.Tensor,
    out: torch.Tensor,
    *,
    rows: int,
    heads: int,
    release_dependents: bool,
) -> torch.Tensor:
    """Forced-tail top-16 per (head, row), sorted ascending (-1 last), written token-major into `out`.

    Args:
        scores: [heads, rows, max_pages] FP32 Q8KV4 proxy scores (row stride = max_pages).
        num_valid_pages: [heads, rows] int32, the shared plan's per-row valid pages (the row's own page included).
        out: [rows, heads, 16] int32, contiguous.
        release_dependents: Release the dependent grid right after the grid-dependency wait (it reads `out` after
            its own wait, which waits for the select to complete).
    """
    _op()(
        scores.view(-1, scores.shape[-1]),
        num_valid_pages.view(-1),
        out,
        int(rows),
        int(heads),
        bool(release_dependents),
    )
    return out


__all__ = ["TOPK", "new_table", "select_token_major"]
