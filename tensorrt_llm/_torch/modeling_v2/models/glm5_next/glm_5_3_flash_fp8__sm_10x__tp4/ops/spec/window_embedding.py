# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MTP layer's token embedding of a draft step's input ids in one launch (Triton): ``embedding(where(ids == -1, 0,
ids), table)``. The rejection sampler leaves ``-1`` in the unused tail of each verification window; those rows embed
token 0, as the masked fill and the embedding the op replaces compute them. A row copy, so the result is the torch
expression's bit for bit.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Table columns one program copies per loop iteration.
BLOCK = 2048


@triton.jit(do_not_specialize=["hidden"], do_not_specialize_on_alignment=["ids"])
def _window_embedding_kernel(ids, table, out, hidden, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    token = tl.load(ids + r)
    token = tl.where(token == -1, 0, token).to(tl.int64)
    src = table + token * hidden
    dst = out + r.to(tl.int64) * hidden
    for start in range(0, hidden, BLOCK):
        col = start + tl.arange(0, BLOCK)
        m = col < hidden
        tl.store(dst + col, tl.load(src + col, mask=m), mask=m)


class WindowEmbedding(OpWrapper):
    """``torch.nn.functional.embedding(ids.masked_fill(ids == -1, 0), table)`` for ``[n]`` int32 / int64 ``ids`` and a
    contiguous ``[vocab, hidden]`` table; ids other than -1 must be in range, as for the embedding."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the first draft step of 28 MTP-3 windows, some tails -1",
            spec=dict(rows=112, vocab=154880, hidden=4096, holes=(3, 7, 50, 111)),
        ),
        Cell(
            why="a later draft step of one request: one draft token",
            spec=dict(rows=1, vocab=154880, hidden=4096, holes=()),
        ),
    )

    def __call__(self, ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        rows = ids.shape[0]
        hidden = table.shape[1]
        out = torch.empty((rows, hidden), dtype=table.dtype, device=table.device)
        if rows:
            _window_embedding_kernel[(rows,)](ids, table, out, hidden, BLOCK=BLOCK, num_warps=4)
        return out

    def reference(self, ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.embedding(ids.masked_fill(ids == -1, 0), table)

    def is_valid(self, ids: torch.Tensor, table: torch.Tensor) -> None:
        assert ids.dim() == 1 and ids.is_contiguous() and ids.dtype in (torch.int32, torch.int64)
        assert table.dim() == 2 and table.is_contiguous()


window_embedding = WindowEmbedding()
