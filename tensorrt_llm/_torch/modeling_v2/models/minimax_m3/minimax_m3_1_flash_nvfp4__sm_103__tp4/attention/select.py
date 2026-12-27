# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): the MiniMax-M3.1 sm_103 DEP ModelCore's attention/select.py with a `release_dependents`
# argument and a table registry that holds its tables strongly; a ModelCore cannot import a sibling.
"""The generation rows' top-16 block select, written token-major into the table the decode attention reads.

Between the Q8KV4 index score and the Q8KV4 sparse attention, one kernel (`minimax_m31_tp4_select_token_major`,
csrc/attnSelectTokenMajor.cu) runs MSA's forced-tail top-16 selection (the same selected set, ties included), sorts the
16 ids ascending with -1 last, and writes them token-major `[rows, heads, 16]` into a persistent table made here
(`new_table`). The decode attention plan is bound to that table by address (`registered_table`), so no copy runs
between the select and the attention. The select launches as a programmatic dependent of the score kernel: it reads
its row lengths before its grid-dependency wait and the scores after it.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

TOPK = 16

# The token-major tables of the Q8KV4 indexer plans, by address. They live as long as their plan (the metadata's plan
# cache), so the decode attention may bind a plan to one of them.
_TABLES: Dict[int, torch.Tensor] = {}


def _op():
    from .. import native_ops

    return native_ops.minimax_m31_tp4_select_token_major


def new_table(rows: int, heads: int, device: torch.device) -> torch.Tensor:
    """A persistent [rows, heads, 16] int32 table (-1 filled) registered for in-place binding."""
    table = torch.full((rows, heads, TOPK), -1, dtype=torch.int32, device=device)
    _TABLES[table.data_ptr()] = table
    return table


def registered_table(topk_token_major: torch.Tensor) -> Optional[torch.Tensor]:
    """The registered table this tensor is exactly (same address and shape, contiguous int32), else None."""
    table = _TABLES.get(topk_token_major.data_ptr())
    if (
        table is None
        or not topk_token_major.is_contiguous()
        or topk_token_major.dtype != torch.int32
        or tuple(topk_token_major.shape) != tuple(table.shape)
    ):
        return None
    return table


def select_token_major(
    scores: torch.Tensor,
    num_valid_pages: torch.Tensor,
    out: torch.Tensor,
    *,
    rows: int,
    heads: int,
    release_dependents: bool = False,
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


__all__ = ["TOPK", "new_table", "registered_table", "select_token_major"]
