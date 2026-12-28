# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batched SM107 TP4 indexer operations. Each row is a request-local causal selection."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._hist_topk import TOPK, load_dsa_native_ops, shard_size
from .hist_topk import ordered_keys

BYPASS = 32_768
MAX_LOCAL_BYPASS = 131_072
SHARD_ALIGN = 128
MAX_LENGTH = 1_048_584
MAX_BATCH = 16
MAX_ROWS = MAX_BATCH * 4
NUM_BUFFERS = 3
LEVELS = 3
HIST_WORDS = 2048 + 64
BOUNDARY_CAP = 4096
HIST_REGION_WORDS = MAX_ROWS * 4 * HIST_WORDS
OUT_REGION_WORDS = MAX_ROWS * TOPK
BND_REGION_WORDS = MAX_ROWS * BOUNDARY_CAP * 2
BUFFER_WORDS = LEVELS * HIST_REGION_WORDS + OUT_REGION_WORDS + BND_REGION_WORDS
WORKSPACE_WORDS = NUM_BUFFERS * BUFFER_WORDS
STATE_HEADER_WORDS = 4
ROW_STATE_WORDS = 8
STATE_WORDS = STATE_HEADER_WORDS + MAX_ROWS * ROW_STATE_WORDS
LOCAL_BND_WORDS = MAX_ROWS * BOUNDARY_CAP * 2


def row_epochs(state: torch.Tensor, rows: int = MAX_ROWS) -> torch.Tensor:
    """Decode the per-row uint64 exchange epoch (arrivals >> 3) from the device state tensor."""
    raw = state[STATE_HEADER_WORDS : STATE_HEADER_WORDS + rows * ROW_STATE_WORDS].view(
        rows, ROW_STATE_WORDS
    )
    arrivals = raw[:, :2].contiguous().view(torch.int64).squeeze(-1)
    return arrivals >> 3


_CASES = (
    Cell(
        why="Single-step identity, local radix, threshold and an unaligned final page",
        spec=dict(
            page_size=64,
            next_n=1,
            lengths=(1, 63, 64, 65, 2048, 2049, 32768, 32769, 131073),
        ),
    ),
    Cell(
        why="Low-M verification, earlier ranks must score all the way to the shard boundary",
        spec=dict(page_size=32, next_n=4, lengths=(32769, 1048576)),
    ),
    Cell(
        why="Full graph bucket, padding, saturated bins and the maximum DSpark tail",
        spec=dict(
            page_size=32,
            next_n=4,
            lengths=(0, 1, 2051, 32768, 32769, 524800, 524801, MAX_LENGTH) + (1,) * 8,
        ),
    ),
)


class Tp4IssPrepare(OpWrapper):
    """Slice INDEX_KEY pages and include the causal lookahead needed by the MQA scorer."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = _CASES

    def __call__(
        self,
        lengths: torch.Tensor,
        pages: torch.Tensor,
        contexts: torch.Tensor,
        table: torch.Tensor,
        rank: int,
        next_n: int,
        page_size: int,
        bypass: int = BYPASS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        load_dsa_native_ops().ml4_tp4_iss_prepare(
            lengths, pages, contexts, table, rank, next_n, page_size, bypass
        )
        return contexts, table

    def reference(
        self,
        lengths: torch.Tensor,
        pages: torch.Tensor,
        contexts: torch.Tensor,
        table: torch.Tensor,
        rank: int,
        next_n: int,
        page_size: int,
        bypass: int = BYPASS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        expected = torch.ones_like(contexts)
        mapped = torch.zeros_like(table)
        for b, length in enumerate(lengths.tolist()):
            begin, end = 0, max(0, length)
            if length > bypass:
                width = shard_size(length, 4)
                begin = rank * width
                end = min(length, begin + width + next_n - 1)
            expected[b] = max(1, end - begin)
            first, last = begin // page_size, -(-end // page_size)
            if last > first:
                mapped[b, : last - first] = pages[b, first:last]
        return expected, mapped

    def is_valid(
        self,
        lengths: torch.Tensor,
        pages: torch.Tensor,
        contexts: torch.Tensor,
        table: torch.Tensor,
        rank: int,
        next_n: int,
        page_size: int,
        bypass: int = BYPASS,
    ) -> None:
        if not (0 <= rank < 4) or next_n not in (1, 4):
            raise ValueError(f"tp4_iss_prepare: invalid rank={rank} or next_n={next_n}")
        if page_size not in (32, 64):
            raise ValueError(f"tp4_iss_prepare: unsupported page_size={page_size}")
        if not (TOPK <= bypass <= MAX_LOCAL_BYPASS and bypass % SHARD_ALIGN == 0):
            raise ValueError(f"tp4_iss_prepare: invalid bypass={bypass}")
        if (
            lengths.dim() != 1
            or lengths.dtype != torch.int32
            or not (1 <= lengths.numel() <= MAX_BATCH)
        ):
            raise ValueError(f"tp4_iss_prepare: invalid lengths {lengths.dtype} {lengths.shape}")
        batch = lengths.numel()
        if (
            pages.dim() != 2
            or pages.dtype != torch.int32
            or pages.shape[0] != batch
            or pages.stride(1) != 1
        ):
            raise ValueError(f"tp4_iss_prepare: invalid pages {pages.dtype} {pages.shape}")
        if tuple(contexts.shape) != (batch,) or contexts.dtype != torch.int32:
            raise ValueError("tp4_iss_prepare: invalid contexts buffer")
        if table.dim() != 2 or table.shape[0] != batch or table.dtype != torch.int32:
            raise ValueError("tp4_iss_prepare: invalid table buffer")


class Tp4IssSelect(OpWrapper):
    """Exact top-2048 set by FP32 bit order, then larger global token, identical on every rank."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = _CASES

    def __call__(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        buffer: torch.Tensor,
        state: torch.Tensor,
        local_bnd: torch.Tensor,
        rank: int,
        next_n: int,
        bypass: int = BYPASS,
    ) -> torch.Tensor:
        load_dsa_native_ops().ml4_tp4_iss_select(
            logits, lengths, out, buffer, state, local_bnd, rank, next_n, bypass
        )
        return out

    def reference(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        buffer: torch.Tensor,
        state: torch.Tensor,
        local_bnd: torch.Tensor,
        rank: int,
        next_n: int,
        bypass: int = BYPASS,
    ) -> torch.Tensor:
        """Use replicated, unsharded scores as the oracle. Return sorted token IDs and -1 tails."""
        del buffer, state, local_bnd, rank, bypass
        expected = torch.full_like(out, -1)
        for b, length in enumerate(lengths.tolist()):
            for i in range(next_n):
                row = b * next_n + i
                n = max(0, length - next_n + i + 1)
                tokens = torch.arange(n, device=out.device, dtype=torch.int64)
                if n <= TOPK:
                    expected[row, :n] = tokens
                else:
                    keys = (ordered_keys(logits[row, :n]) << 21) | tokens
                    winners = keys.topk(TOPK).indices
                    expected[row] = winners.sort().values
        return expected

    def is_valid(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        buffer: torch.Tensor,
        state: torch.Tensor,
        local_bnd: torch.Tensor,
        rank: int,
        next_n: int,
        bypass: int = BYPASS,
    ) -> None:
        if not (0 <= rank < 4) or next_n not in (1, 4):
            raise ValueError(f"tp4_iss_select: invalid rank={rank} or next_n={next_n}")
        if not (TOPK <= bypass <= MAX_LOCAL_BYPASS and bypass % SHARD_ALIGN == 0):
            raise ValueError(f"tp4_iss_select: invalid bypass={bypass}")
        if (
            lengths.dim() != 1
            or lengths.dtype != torch.int32
            or not (1 <= lengths.numel() <= MAX_BATCH)
        ):
            raise ValueError(f"tp4_iss_select: invalid lengths {lengths.dtype} {lengths.shape}")
        rows = lengths.numel() * next_n
        if (
            logits.dim() != 2
            or logits.dtype != torch.float32
            or logits.shape[0] != rows
            or logits.stride(1) != 1
            or logits.stride(0) % 4 != 0
        ):
            raise ValueError(f"tp4_iss_select: invalid logits {logits.dtype} {logits.shape}")
        if tuple(out.shape) != (rows, TOPK) or out.dtype != torch.int32 or not out.is_contiguous():
            raise ValueError(f"tp4_iss_select: invalid out {out.dtype} {out.shape}")
        if buffer.dtype != torch.int32 or buffer.numel() != WORKSPACE_WORDS:
            raise ValueError("tp4_iss_select: invalid multicast workspace buffer")
        if state.dtype != torch.int32 or state.numel() != STATE_WORDS:
            raise ValueError("tp4_iss_select: invalid state buffer")
        if local_bnd.dtype != torch.int32 or local_bnd.numel() != LOCAL_BND_WORDS:
            raise ValueError("tp4_iss_select: invalid local boundary buffer")


tp4_iss_prepare = Tp4IssPrepare()
tp4_iss_select = Tp4IssSelect()
