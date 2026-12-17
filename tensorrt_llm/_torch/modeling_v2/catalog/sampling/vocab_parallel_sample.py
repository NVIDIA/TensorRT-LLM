# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gumbel-max temperature sampling over vocab-sharded logits without AllGather."""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch

from tensorrt_llm._torch.speculative.vocab_parallel import (
    _MAX_VOCAB,
    _local_sample_kernel,
    _PairExchange,
    _select_tokens,
)

from .._op import Arch, Cell, OpWrapper

_MASK32 = 0xFFFFFFFF
_PHILOX_KEY_A = 0x9E3779B9
_PHILOX_KEY_B = 0xBB67AE85
_PHILOX_ROUND_A = 0xD2511F53
_PHILOX_ROUND_B = 0xCD9E8D57


def _mul32(a: torch.Tensor, b: int) -> tuple[torch.Tensor, torch.Tensor]:
    a_lo, a_hi = a & 0xFFFF, a >> 16
    b_lo, b_hi = b & 0xFFFF, b >> 16
    p0, p1, p2, p3 = a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi
    mid = (p0 >> 16) + (p1 & 0xFFFF) + (p2 & 0xFFFF)
    high = p3 + (p1 >> 16) + (p2 >> 16) + (mid >> 16)
    low = ((mid & 0xFFFF) << 16) | (p0 & 0xFFFF)
    return high & _MASK32, low & _MASK32


def _philox4x32(
    seed: torch.Tensor, c0: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor, c3: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    k0, k1 = seed & _MASK32, (seed >> 32) & _MASK32
    for _ in range(10):
        hi_b, lo_b = _mul32(c2, _PHILOX_ROUND_B)
        hi_a, lo_a = _mul32(c0, _PHILOX_ROUND_A)
        c0, c1, c2, c3 = hi_b ^ c1 ^ k0, lo_b, hi_a ^ c3 ^ k1, lo_a
        k0 = (k0 + _PHILOX_KEY_A) & _MASK32
        k1 = (k1 + _PHILOX_KEY_B) & _MASK32
    return c0, c1, c2, c3


def gumbel_scores(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    greedy_threshold: float,
) -> torch.Tensor:
    """``[rows, vocab]`` float32 scores whose row argmax is the Philox Gumbel-max sample."""
    rows, vocab = logits.shape
    device = logits.device
    x = logits.float()
    temperatures = temperatures[:rows].float()
    greedy = temperatures <= greedy_threshold
    inv_t = 1.0 / torch.where(greedy, torch.ones_like(temperatures), temperatures)
    groups = torch.arange((vocab + 3) // 4, dtype=torch.int64, device=device)
    seed = seeds[:rows].to(torch.int64).view(rows, 1)
    offset = offsets[:rows].to(torch.int64).view(rows, 1)
    lanes = _philox4x32(
        seed,
        groups.view(1, -1),
        offset & _MASK32,
        (offset >> 32) & _MASK32,
        torch.zeros_like(offset),
    )
    bits = torch.stack(lanes, dim=-1).reshape(rows, -1)[:, :vocab]
    u = ((bits >> 9).to(torch.float32) + 0.5) * (1.0 / 8388608.0)
    noise = -torch.log(-torch.log(u))
    return torch.where(greedy.view(rows, 1), x, x * inv_t.view(rows, 1) + noise)


class VocabParallelSample(OpWrapper):
    """Temperature-only draw per row from vocab-sharded logits via the Philox Gumbel-max trick."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP1 full vocab, T=1.0 BF16",
            spec=dict(
                tp_size=1,
                rows=16,
                vocab=163840,
                dtype=torch.bfloat16,
                temperature=1.0,
                greedy_rows=0,
            ),
        ),
        Cell(
            why="TP4 verify batch, T=0.8 with mixed greedy rows",
            spec=dict(
                tp_size=4,
                rows=32,
                vocab=163840,
                dtype=torch.bfloat16,
                temperature=0.8,
                greedy_rows=8,
            ),
        ),
        Cell(
            why="TP8 decode batch, FP32 shard logits",
            spec=dict(
                tp_size=8,
                rows=16,
                vocab=131072,
                dtype=torch.float32,
                temperature=1.2,
                greedy_rows=4,
            ),
        ),
    )

    note = """
    Wraps ``tensorrt_llm._torch.speculative.vocab_parallel._select_tokens`` with
    ``_local_sample_kernel``. Requires ``local.shape[-1] % 4 == 0`` when ``tp_rank > 0`` so
    Philox 4-lane alignment matches global column indices, and ``tp_size * local.shape[-1] < 2**24``.
    """

    def __call__(
        self,
        local: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        greedy_threshold: float,
        all_reduce: Optional[Callable[[torch.Tensor], torch.Tensor]],
        tp_size: int,
        tp_rank: int,
        out_dtype: torch.dtype = torch.int64,
    ) -> torch.Tensor:
        return _select_tokens(
            _local_sample_kernel,
            local,
            (temperatures, seeds, offsets, greedy_threshold),
            tp_rank * local.shape[-1],
            _PairExchange(all_reduce, tp_size, tp_rank),
            out_dtype,
        )

    def reference(
        self,
        per_rank_local: Sequence[torch.Tensor],
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        greedy_threshold: float,
        all_reduce: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        tp_size: Optional[int] = None,
        tp_rank: Optional[int] = None,
        out_dtype: torch.dtype = torch.int64,
    ) -> torch.Tensor:
        del all_reduce, tp_size, tp_rank
        full = torch.cat([s.float() for s in per_rank_local], dim=-1)
        scores = gumbel_scores(full, temperatures, seeds, offsets, greedy_threshold)
        return torch.argmax(scores, dim=-1).to(out_dtype)

    def is_valid(
        self,
        local: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        greedy_threshold: float,
        all_reduce: Optional[Callable[[torch.Tensor], torch.Tensor]],
        tp_size: int,
        tp_rank: int,
        out_dtype: torch.dtype = torch.int64,
    ) -> None:
        del greedy_threshold
        assert local.dim() == 2 and local.shape[0] > 0 and local.shape[1] > 0
        rows, shard = local.shape
        assert local.dtype in (torch.float16, torch.bfloat16, torch.float32)
        assert out_dtype in (torch.int32, torch.int64)
        assert local.is_cuda and local.stride(-1) == 1
        assert temperatures.shape[0] >= rows and seeds.shape[0] >= rows and offsets.shape[0] >= rows
        assert tp_size >= 1 and 0 <= tp_rank < tp_size
        assert tp_size == 1 or all_reduce is not None, "tp_size > 1 requires all_reduce"
        assert tp_rank == 0 or shard % 4 == 0, (
            "shard width must be divisible by 4 for Philox alignment"
        )
        assert tp_size * shard < _MAX_VOCAB


vocab_parallel_sample = VocabParallelSample()
