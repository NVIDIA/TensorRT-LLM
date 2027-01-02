# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The generation requests' row schedule of a step in one launch (Triton): ``GenerationRows``'s positions, visible
lengths and repeated block tables, integer for integer what its torch expressions compute.

Request ``b`` of ``B`` with KV length ``kv[b]`` after the step owns rows ``b * T .. b * T + T - 1``: positions
``[B, T]`` = ``kv[b] - T + t``, visible ``[B * T]`` = the position plus one, and tables ``[B * T, pages]`` = its block
table on each of its rows. With ``T = 1`` the tables are the block tables themselves (no copy).
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Table entries one program copies per loop iteration.
TABLE_BLOCK = 1024


@triton.jit(
    do_not_specialize=["pages", "table_stride"],
    do_not_specialize_on_alignment=["kv_lens", "tables"],
)
def _generation_rows_kernel(
    kv_lens,  # [B] int32
    tables,  # [B, table_stride] int64
    positions,  # [B, T] int64
    visible,  # [B * T] int64
    out_tables,  # [B * T, pages] int64 (unwritten when not COPY_TABLES)
    pages,
    table_stride,
    T: tl.constexpr,
    TP: tl.constexpr,
    COPY_TABLES: tl.constexpr,
    TABLE_BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    t = tl.arange(0, TP)
    live = t < T
    pos = tl.load(kv_lens + b).to(tl.int64) - T + t
    tl.store(positions + b * T + t, pos, mask=live)
    tl.store(visible + b * T + t, pos + 1, mask=live)
    if COPY_TABLES:
        src = tables + b.to(tl.int64) * table_stride
        for start in range(0, pages, TABLE_BLOCK):
            col = start + tl.arange(0, TABLE_BLOCK)
            m = col < pages
            row = tl.load(src + col, mask=m)
            for k in tl.static_range(T):
                tl.store(out_tables + (b * T + k).to(tl.int64) * pages + col, row, mask=m)


class GenerationRowsOp(OpWrapper):
    """``(positions [B, T], visible [B * T], tables [B * T, pages])`` of ``B`` generation requests with KV lengths
    ``kv_lens`` (``[B]`` int32) and block tables ``tables`` (``[B, pages]`` int64, rows contiguous) at ``T`` rows
    each: ``(kv - T)[:, None] + arange(T)``, its ``+ 1`` flattened, and ``tables.repeat_interleave(T, 0)`` (``tables``
    itself for ``T = 1``)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a decode step of 28 requests verifying MTP-3 windows, 2048 pages per table",
            spec=dict(requests=28, tokens=4, pages=2048),
        ),
        Cell(
            why="a later draft pass: one row per request, the tables shared, not copied",
            spec=dict(requests=16, tokens=1, pages=257),
        ),
        Cell(
            why="MTP-4 windows and a table width that is no multiple of the copy block",
            spec=dict(requests=3, tokens=5, pages=1500),
        ),
    )

    def __call__(
        self, kv_lens: torch.Tensor, tables: torch.Tensor, tokens: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        requests, pages = tables.shape
        device = kv_lens.device
        positions = torch.empty((requests, tokens), dtype=torch.int64, device=device)
        visible = torch.empty(requests * tokens, dtype=torch.int64, device=device)
        copy = tokens > 1
        out_tables = (
            torch.empty((requests * tokens, pages), dtype=tables.dtype, device=device)
            if copy
            else tables
        )
        if requests:
            _generation_rows_kernel[(requests,)](
                kv_lens,
                tables,
                positions,
                visible,
                out_tables,
                pages,
                tables.stride(0),
                T=tokens,
                TP=triton.next_power_of_2(tokens),
                COPY_TABLES=copy,
                TABLE_BLOCK=TABLE_BLOCK,
                num_warps=4,
            )
        return positions, visible, out_tables

    def reference(
        self, kv_lens: torch.Tensor, tables: torch.Tensor, tokens: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``GenerationRows.build``'s torch expressions."""
        steps = torch.arange(tokens, device=kv_lens.device)
        positions = (kv_lens - tokens).unsqueeze(1) + steps
        visible = (positions + 1).reshape(-1)
        return positions, visible, tables.repeat_interleave(tokens, dim=0)

    def is_valid(self, kv_lens: torch.Tensor, tables: torch.Tensor, tokens: int) -> None:
        assert kv_lens.dtype == torch.int32 and kv_lens.shape[0] == tables.shape[0]
        assert tables.dim() == 2 and tables.stride(1) == 1 and tables.dtype == torch.int64
        assert tokens >= 1


generation_rows = GenerationRowsOp()
