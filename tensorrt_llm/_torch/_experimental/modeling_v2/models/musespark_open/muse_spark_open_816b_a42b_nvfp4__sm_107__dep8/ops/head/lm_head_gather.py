# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vocab-parallel head, step 1 of 3: every rank's LM-head input rows into every rank's X buffer.

The dep8 target's ``vocab_parallel_head`` keeps vocab rows ``[r*V/8, (r+1)*V/8)`` of the LM
head on rank ``r``. Per round each rank writes its ``rows`` (<= ``slot_rows``) hidden rows --
selected in the kernel the way ``LogitsProcessor`` selects them (mode 0: rows
``row_off + i``; mode 1: the last token of sequence ``row_off + i`` from the int32
``seq_lens``; mode 2: row ``idx[row_off + i]``) -- into slot ``me`` of every rank's X region
of the symmetric MNNVL workspace (``[tp][slot_rows][H]`` BF16) and flags them per (source,
chunk); the kernel ends when every source's chunks have arrived here, so after it the local
X holds the rows of all ``tp`` ranks. Then the GEMM (``Y = X @ W_shard^T``) and
``lm_head_exchange``.

A collective: every rank of the TP group launches it once per round with the same
``slot_rows``; a rank with no rows launches it with ``rows`` 0.
"""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Row-selection modes of the gather kernel.
MODE_ROWS, MODE_SEQ_LENS, MODE_INDEX = 0, 1, 2

#: The certified cases, driven end to end (gather, GEMM, exchange) on the 8 ranks of two nodes
#: of four (``test_modeling_v2_lm_head_vp.py``): each rank's rows, rounds of 32 slot rows.
CELLS: Tuple[Cell, ...] = (
    Cell(
        why="the decode step: 32 rows on every rank, one round", spec=dict(rows=(32,) * 8, mode=1)
    ),
    Cell(
        why="8 rows per rank, one round (the smallest bitwise row count)",
        spec=dict(rows=(8,) * 8, mode=1),
    ),
    Cell(
        why="uneven rows per rank (32, 1, 7, 32, 16, 3, 24, 9), one round",
        spec=dict(rows=(32, 1, 7, 32, 16, 3, 24, 9), mode=1),
    ),
    Cell(
        why="two ranks with no rows (they take part with 0 rows)",
        spec=dict(rows=(32, 0, 16, 32, 0, 8, 24, 9), mode=1),
    ),
    Cell(
        why="R = 2 rounds: 40 rows on rank 0 (sequence index mode)",
        spec=dict(rows=(40, 8, 8, 8, 8, 8, 8, 8), mode=2),
    ),
    Cell(
        why="R = 4 rounds: context logits of 100 rows on rank 5 (row mode)",
        spec=dict(rows=(32, 3, 0, 9, 16, 100, 1, 8), mode=0),
    ),
)


class LmHeadGather(OpWrapper):
    """Gather every rank's head input rows into the local X buffer; returns its ``[tp * slot_rows, H]`` view."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = CELLS

    note = """
    Metadata consumed: ``seq_lens`` (mode 1, int32, contiguous; the kernel takes the
    inclusive prefix sum) or ``idx`` (mode 2, int64 row indices). The kernel
    (``_lm_head/lm_head_vp.cu`` ``lmvp_gather_kernel``, ``nchunk`` x ``tp`` CTAs of 256) is
    launched without PDL; every CTA stores and flags before it waits for its peers, so
    all CTAs must be co-resident (``nchunk * tp`` <= SM count). Flags carry a per-call
    epoch kept in the workspace header, so every rank must make the same sequence of
    calls. ``workspace`` is the head's ``SimpleNamespace``: ``lib`` (``_lm_head.library``),
    ``ws0`` (segment 0's address), ``ws_stride``, ``x_off``, ``tp``, ``me``,
    ``gather_chunks``, ``timeout`` (clock64 cycles; a peer silent that long traps), ``x``
    (the local ``[tp * cap, H]`` BF16 view).

    Numerics: a copy.
    """

    def __call__(
        self,
        hidden: torch.Tensor,
        mode: int,
        seq_lens: Optional[torch.Tensor],
        idx: Optional[torch.Tensor],
        row_off: int,
        rows: int,
        slot_rows: int,
        workspace: SimpleNamespace,
    ) -> torch.Tensor:
        lib = workspace.lib
        g = lib.GatherArgs()
        g.hidden = hidden.data_ptr()
        g.hidden_ld = hidden.stride(0) if hidden.dim() > 1 else hidden.shape[-1]
        g.seq_lens = seq_lens.data_ptr() if seq_lens is not None else None
        g.idx = idx.data_ptr() if idx is not None else None
        g.row_off = row_off
        g.mode, g.rows, g.S, g.H = mode, rows, slot_rows, hidden.shape[-1]
        g.ws0, g.ws_stride, g.x_off = workspace.ws0, workspace.ws_stride, workspace.x_off
        g.tp, g.me = workspace.tp, workspace.me
        g.nchunk, g.pad, g.timeout = min(workspace.gather_chunks, slot_rows), 0, workspace.timeout
        rc = lib.lib.dep8_lmvp_gather(
            ctypes.byref(g), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        )
        if rc != 0:
            raise RuntimeError(f"[musespark_open] dep8 lm_head_gather: launch failed ({rc})")
        return workspace.x[: workspace.tp * slot_rows]

    def reference(
        self,
        hidden: torch.Tensor,
        mode: int,
        seq_lens: Optional[torch.Tensor],
        idx: Optional[torch.Tensor],
        row_off: int,
        rows: int,
        slot_rows: int,
        workspace: SimpleNamespace,
    ) -> torch.Tensor:
        """This rank's slot: the ``rows`` selected rows (a collective: the full X is the slots of
        every rank in rank order, each given by its own rank's ``reference``)."""
        if mode == MODE_ROWS:
            index = torch.arange(row_off, row_off + rows, device=hidden.device)
        elif mode == MODE_SEQ_LENS:
            index = (torch.cumsum(seq_lens.long(), dim=0) - 1)[row_off : row_off + rows]
        else:
            index = idx[row_off : row_off + rows]
        return hidden.reshape(-1, hidden.shape[-1])[index]

    def is_valid(
        self,
        hidden: torch.Tensor,
        mode: int,
        seq_lens: Optional[torch.Tensor],
        idx: Optional[torch.Tensor],
        row_off: int,
        rows: int,
        slot_rows: int,
        workspace: SimpleNamespace,
    ) -> None:
        if hidden.dtype != torch.bfloat16 or hidden.stride(-1) != 1 or hidden.shape[-1] % 8:
            raise ValueError("hidden must be BF16 [*, H] with unit inner stride and H % 8 == 0")
        if not 0 <= rows <= slot_rows:
            raise ValueError(f"rows {rows} outside 0..{slot_rows}")
        if mode == MODE_SEQ_LENS and (seq_lens is None or seq_lens.dtype != torch.int32):
            raise ValueError("mode 1 takes int32 seq_lens")
        if mode == MODE_INDEX and (idx is None or idx.dtype != torch.int64):
            raise ValueError("mode 2 takes int64 row indices")


lm_head_gather = LmHeadGather()
