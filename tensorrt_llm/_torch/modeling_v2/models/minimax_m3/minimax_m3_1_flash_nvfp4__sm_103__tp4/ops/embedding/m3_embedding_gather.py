# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decode step's token-embedding gather in one launch, bit for bit `m3_embedding`.

`m3_embedding` (`pre_comm_embedding_ops` over the replicated table) masks the ids, gathers with `F.embedding` and
zero-fills the masked rows: several small launches (the id mask's element-wise kernels, the `index_select` and the
`masked_fill_`). Here one Triton launch copies each row's 16-bit words from the table (`out[r] = table[ids[r]]`)
and writes a zero row for an id outside `[0, V)`, as `masked_fill_(mask, 0)` does. The words are moved as int16,
so every bit pattern (NaNs included) is the table's, and a masked row is +0.0 like the stock path's fill: the output
equals `m3_embedding`'s bit for bit for every input.

The decode target takes it where the fused embedding + first norm (`m3_embedding_firstnorm`, 1..8 rows) does not:
the first layer then normalizes the gathered rows itself. Both id dtypes compile once at build (`warm_up`), outside
capture; a call whose ids are not a contiguous 1-D int32 / int64 CUDA tensor on a 16-byte boundary, or whose table /
output is not contiguous bf16, is declined (the caller runs `m3_embedding`).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

BLOCK = 1024  # 16-bit words per program: 4 warps x 32 lanes x 8 words (one 16-byte vector per lane)


@triton.jit(do_not_specialize=["vocab"])
def _gather_rows_kernel(ids, table, out, vocab, H: tl.constexpr, BLOCK_: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_ + tl.arange(0, BLOCK_)
    tok = tl.load(ids + row).to(tl.int64)
    valid = (tok >= 0) & (tok < vocab)
    src = tl.where(valid, tok, 0)
    keep = col < H
    words = tl.load(table + src * H + col, mask=keep & valid, other=0)
    tl.store(out + row.to(tl.int64) * H + col, words, mask=keep)


def declines(ids: torch.Tensor, table: torch.Tensor) -> Optional[str]:
    """Why the gather does not take these operands (None: it does)."""
    if ids.dim() != 1 or ids.dtype not in (torch.int32, torch.int64) or not ids.is_cuda:
        return "ids are not 1-D int32 / int64 on the device"
    if not ids.is_contiguous() or ids.data_ptr() % 16 != 0:
        return "ids are not contiguous on a 16-byte boundary"
    if table.dtype != torch.bfloat16 or table.dim() != 2 or not table.is_contiguous():
        return "the table is not a contiguous 2-D bf16 tensor"
    if table.device != ids.device or table.data_ptr() % 16 != 0 or table.shape[1] % 8 != 0:
        return "the table is not on the ids' device in whole 16-byte rows"
    return None


def gather(
    ids: torch.Tensor, table: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """`table[ids]` with a zero row for an id outside `[0, V)`, into `out` (bf16 [rows, H], made if None)."""
    rows, hidden = int(ids.shape[0]), int(table.shape[1])
    if out is None:
        out = torch.empty(rows, hidden, dtype=table.dtype, device=table.device)
    if rows:
        _gather_rows_kernel[(rows, triton.cdiv(hidden, BLOCK))](
            ids,
            table.view(torch.int16),
            out.view(torch.int16),
            int(table.shape[0]),
            H=hidden,
            BLOCK_=BLOCK,
            num_warps=4,
        )
    return out


def warm_up(table: torch.Tensor) -> None:
    """Compile both id dtypes outside capture (16-byte aligned ids, as every call it takes)."""
    assert not torch.cuda.is_current_stream_capturing()
    for dtype in (torch.int32, torch.int64):
        ids = torch.zeros(16, dtype=dtype, device=table.device)
        gather(ids, table)
