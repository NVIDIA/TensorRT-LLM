# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Greedy token selection over vocab-sharded LM-head logits without AllGather."""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch

from tensorrt_llm._torch.speculative.vocab_parallel import (
    _MAX_VOCAB,
    _local_argmax_kernel,
    _PairExchange,
    _select_tokens,
)

from .._op import Arch, Cell, OpWrapper


class VocabParallelArgmax(OpWrapper):
    """``argmax(cat(local_0, ..., local_{tp-1}, -1), -1)`` from this rank's shard alone.

    Exchanges one ``(value, global_index)`` float32 pair per row across the TP group via
    ``all_reduce`` (sum), matching ``torch.argmax`` over gathered logits bit-for-bit including
    tie-breaking (lowest global index) and NaN propagation.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP1 full vocab (no exchange), BF16 logits",
            spec=dict(
                tp_size=1,
                rows=16,
                vocab=163840,
                dtype=torch.bfloat16,
                out_dtype=torch.int64,
                mode="randn",
            ),
        ),
        Cell(
            why="TP4 verify batch, BF16 logits",
            spec=dict(
                tp_size=4,
                rows=40,
                vocab=163840,
                dtype=torch.bfloat16,
                out_dtype=torch.int64,
                mode="randn",
            ),
        ),
        Cell(
            why="TP8 equal-max ties across ranks (lowest global index wins)",
            spec=dict(
                tp_size=8,
                rows=24,
                vocab=131072,
                dtype=torch.bfloat16,
                out_dtype=torch.int64,
                mode="ties",
            ),
        ),
        Cell(
            why="TP4 NaN rows and FP32 shard with int32 output",
            spec=dict(
                tp_size=4,
                rows=16,
                vocab=131072,
                dtype=torch.float32,
                out_dtype=torch.int32,
                mode="nan",
            ),
        ),
    )

    note = """
    Wraps ``tensorrt_llm._torch.speculative.vocab_parallel._select_tokens`` with
    ``_local_argmax_kernel``. Requires ``tp_size * local.shape[-1] < 2**24`` so global token
    indices remain exact in float32, and ``all_reduce`` must perform an exact sum (never a
    low-precision reduction or BF16 Lamport workspace that conflicts with FP32).
    """

    def __call__(
        self,
        local: torch.Tensor,
        all_reduce: Optional[Callable[[torch.Tensor], torch.Tensor]],
        tp_size: int,
        tp_rank: int,
        out_dtype: torch.dtype = torch.int64,
    ) -> torch.Tensor:
        return _select_tokens(
            _local_argmax_kernel,
            local,
            (),
            tp_rank * local.shape[-1],
            _PairExchange(all_reduce, tp_size, tp_rank),
            out_dtype,
        )

    def reference(
        self,
        per_rank_local: Sequence[torch.Tensor],
        all_reduce: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        tp_size: Optional[int] = None,
        tp_rank: Optional[int] = None,
        out_dtype: torch.dtype = torch.int64,
    ) -> torch.Tensor:
        del all_reduce, tp_size, tp_rank
        full = torch.cat([s.float() for s in per_rank_local], dim=-1)
        return torch.argmax(full, dim=-1).to(out_dtype)

    def is_valid(
        self,
        local: torch.Tensor,
        all_reduce: Optional[Callable[[torch.Tensor], torch.Tensor]],
        tp_size: int,
        tp_rank: int,
        out_dtype: torch.dtype = torch.int64,
    ) -> None:
        assert local.dim() == 2 and local.shape[0] > 0 and local.shape[1] > 0
        assert local.dtype in (torch.float16, torch.bfloat16, torch.float32)
        assert out_dtype in (torch.int32, torch.int64)
        assert local.is_cuda and local.stride(-1) == 1
        assert tp_size >= 1 and 0 <= tp_rank < tp_size
        assert tp_size == 1 or all_reduce is not None, "tp_size > 1 requires all_reduce"
        assert tp_size * local.shape[1] < _MAX_VOCAB, (
            f"vocab {tp_size * local.shape[1]} exceeds 24-bit float32 exact index range ({_MAX_VOCAB})"
        )


vocab_parallel_argmax = VocabParallelArgmax()
