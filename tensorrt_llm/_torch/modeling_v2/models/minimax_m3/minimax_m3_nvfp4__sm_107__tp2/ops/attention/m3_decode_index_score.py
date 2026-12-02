# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The per-index-head block maxima of a non-identity sparse decode step, the kernel picked by the request count: this
target's CuTe DSL scorer (``m3_index_score``) at each covered count's schedule, the in-tree CuTe DSL scorer
(``cute_dsl_minimax_m3_index_decode_score``) beyond."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .. import m3_index_score as _kernel
from .m3_index_score import m3_index_score

#: The most requests this target's scorer takes (the measured in-model crossover); the in-tree scorer runs beyond.
INDEX_SCORE_MAX_REQUESTS = 8  # capacity: fixed: measured in-model crossover
#: The wide target's 9..48-request buckets: (most requests, CTAs per request).
INDEX_SCORE_WIDE_SPLITS = ((10, 127), (13, 97), (17, 74), (23, 55), (31, 41), (39, 32), (48, 26))
#: CTAs per request of this target's scorer at each request count (Rubin TP2, 2 index heads, 165,521 tokens behind a
#: 58 MB PDL producer: 1 request 3.27 us at 1536 CTAs against the in-tree 256-CTA scorer's 6.07; 2 requests 4.97 us
#: at 768 against 6.71).
INDEX_SCORE_SPLIT_K: Mapping[int, int] = MappingProxyType(
    {1: 1536, 2: 768, 3: 424, 4: 318, 5: 254, 6: 212, 7: 181, 8: 159}
    | {r: next(s for hi, s in INDEX_SCORE_WIDE_SPLITS if r <= hi) for r in range(9, 49)}
)
#: Up to this many requests the scorer issues its first tiles right after the grid wait (every count it covers).
INDEX_SCORE_EARLY_MAX_REQUESTS = 48  # capacity: fixed: measured early-issue crossover


def index_score_schedule(requests: int) -> Tuple[int, bool]:
    """The index scorer's (CTAs per request, early issue) at this many requests (a covered request count)."""
    return INDEX_SCORE_SPLIT_K[requests], requests <= INDEX_SCORE_EARLY_MAX_REQUESTS


def in_tree_scorer():
    """The in-tree CuTe DSL index scorer's runner (importing it registers ``cute_dsl_minimax_m3_index_decode_score``);
    imported on first use, as the CuTe DSL ops are."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        CuteDSLMiniMaxM3IndexDecodeScoreRunner,
    )

    return CuteDSLMiniMaxM3IndexDecodeScoreRunner


class M3DecodeIndexScore(OpWrapper):
    """``score[h, t, j]`` (fp32, the transposed view of the [heads, blocks, tokens] selector buffer) = the causal max of
    ``idx_q[t, h] . index_k[block_table[b, j], p]`` over the positions ``p`` of block ``j`` of request
    ``b = t // max_decode_query_len`` (the contract of ``m3_index_score``). Up to ``INDEX_SCORE_MAX_REQUESTS``
    requests this target's scorer runs at ``index_score_schedule``'s CTAs per request and early issue (compiled before
    warmup by the target, else on first use); beyond, the in-tree scorer at its own 256-CTA split. Returns ``score``.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="this target's scorer: one request verifying 1 + 3 rows over 165521 tokens (1536 CTAs)",
            spec=dict(seq_lens=(165521,), qlen=4),
        ),
        Cell(
            why="this target's scorer at its last request count: eight requests of mixed lengths, one row each",
            spec=dict(seq_lens=(165521, 129, 4000, 20000, 65536, 300, 1000, 8193), qlen=1),
        ),
        Cell(
            why="the in-tree scorer's first request count: nine requests decoding one row each",
            spec=dict(seq_lens=(129, 4000, 20000, 65536, 300, 1000, 8193, 16384, 165521), qlen=1),
        ),
        Cell(
            why="the in-tree scorer on a wide verify: twelve requests verifying 1 + 3 rows (48 rows)",
            spec=dict(
                seq_lens=(165521, 4000, 20000, 65536, 300, 1000, 8193, 16384, 129) + (2048,) * 3,
                qlen=4,
            ),
        ),
    )

    note = """
    Both scorers sum the 128 exact fp32 products of a block row in their own k-split order: within a few fp32 ulps of
    the fp64-free reference matmul, and bit for bit each other (``m3_index_score``'s test holds that).
    """

    def __call__(
        self,
        idx_q: torch.Tensor,
        index_k: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        score: torch.Tensor,
        max_decode_query_len: int,
    ) -> torch.Tensor:
        requests = int(seq_lens.shape[0])
        if requests <= INDEX_SCORE_MAX_REQUESTS:
            split_k, early = index_score_schedule(requests)
            return m3_index_score(
                idx_q,
                index_k,
                block_table,
                seq_lens,
                score,
                max_decode_query_len,
                split_k,
                early,
                runner=_kernel.IndexScoreRunner,
            )
        in_tree_scorer()  # registers the op
        torch.ops.trtllm.cute_dsl_minimax_m3_index_decode_score(
            idx_q, index_k, block_table, seq_lens, score, max_decode_query_len
        )
        return score

    def reference(
        self,
        idx_q: torch.Tensor,
        index_k: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        score: torch.Tensor,
        max_decode_query_len: int,
    ) -> torch.Tensor:
        """``m3_index_score.reference``: the fp32 [heads, total_q, blocks] scores (``-inf`` where nothing is
        written); ``score`` only says where the kernels write."""
        return m3_index_score.reference(
            idx_q,
            index_k,
            block_table,
            seq_lens,
            score,
            max_decode_query_len,
            0,
            False,
            runner=_kernel.IndexScoreRunner,
        )

    def is_valid(
        self,
        idx_q: torch.Tensor,
        index_k: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        score: torch.Tensor,
        max_decode_query_len: int,
    ) -> None:
        m3_index_score.is_valid(
            idx_q,
            index_k,
            block_table,
            seq_lens,
            score,
            max_decode_query_len,
            0,
            False,
            runner=_kernel.IndexScoreRunner,
        )


m3_decode_index_score = M3DecodeIndexScore()
