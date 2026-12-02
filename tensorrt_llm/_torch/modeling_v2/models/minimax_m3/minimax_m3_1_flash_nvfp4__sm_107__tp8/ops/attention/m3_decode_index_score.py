# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The per-index-head block maxima of a non-identity sparse decode step, the kernel picked by the request count: this
target's CuTe DSL scorer (``m3_index_score``) at the request counts in ``INDEX_SCORE_SPLIT_K`` (each count's CTAs per
request, with the early issue up to ``INDEX_SCORE_EARLY_MAX_REQUESTS``), the in-tree CuTe DSL scorer
(``cute_dsl_minimax_m3_index_decode_score``, 256 CTAs per request) beyond. The siblings' ``m3_decode_index_score``
(M3.1 tp4: T2SC + the family scorer; M3.1 tp2: T2SC + split-512 + in-tree) choose among other scorers, so they are
separate ops."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....kernels import m3_report
from .m3_index_score import m3_index_score

__all__ = [
    "INDEX_SCORE_EARLY_MAX_REQUESTS",
    "INDEX_SCORE_PATH",
    "INDEX_SCORE_SPLIT_K",
    "in_tree_scorer",
    "index_score_schedule",
    "m3_decode_index_score",
]

#: The target's INDEX_SCORE_SPLIT_K: the request counts this target's scorer takes and its CTAs per request at each. At
#: one request the split is one wave of CTAs (1272 = 212 SMs x 6 resident at this CTA's shared memory).
INDEX_SCORE_SPLIT_K: Mapping[int, int] = MappingProxyType(
    {1: 1272, 2: 768}
)  # capacity: fixed: measured splits per request count
#: The target's INDEX_SCORE_EARLY_MAX_REQUESTS: up to this many requests the scorer issues Q and the first K tile right
#: after its grid wait and prefetches one older block per CTA into L2 before it (timing only).
INDEX_SCORE_EARLY_MAX_REQUESTS = 2  # capacity: fixed: the early-issue requests
#: The engagement-line path the target reported (INDEX_SCORE.path).
INDEX_SCORE_PATH = "m3_index_score"


def index_score_schedule(requests: int) -> Tuple[int, bool]:
    """This target's scorer's (CTAs per request, early issue) at a request count in ``INDEX_SCORE_SPLIT_K``."""
    return INDEX_SCORE_SPLIT_K[requests], requests <= INDEX_SCORE_EARLY_MAX_REQUESTS


def in_tree_scorer():
    """The in-tree CuTe DSL index scorer's runner (importing it registers ``cute_dsl_minimax_m3_index_decode_score``);
    imported on first use, as the CuTe DSL ops are."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        CuteDSLMiniMaxM3IndexDecodeScoreRunner,
    )

    return CuteDSLMiniMaxM3IndexDecodeScoreRunner


class M3DecodeIndexScore(OpWrapper):
    """The [heads, blocks, tokens] fp32 selector buffer ``score`` (the metadata store's view), written in place and
    returned: ``score[h, j, t]`` = the causal max of ``idx_q[t, h] . index_k[block_table[b, j], p]`` over the positions
    ``p`` of block ``j`` of request ``b = t // max_decode_query_len`` (the contract of ``m3_index_score``), for
    ``j < ceil(seq_lens[b] / 128)``; no other entry is written.

    At a request count in ``INDEX_SCORE_SPLIT_K`` this target's scorer runs at ``index_score_schedule`` (its keys are
    compiled before warmup and checked at load); beyond, the in-tree CuTe DSL scorer (its keys at the decode query
    lengths are compiled before warmup too).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="own scorer: one request decoding one row over 65536 tokens (1272 CTAs, early issue)",
            spec=dict(seq_lens=(65536,), qlen=1, blocks=512),
        ),
        Cell(
            why="own scorer: one DSpark verify (8 rows) over 165521 tokens (1294 blocks, 1272 CTAs)",
            spec=dict(seq_lens=(165521,), qlen=8, blocks=1294),
        ),
        Cell(
            why="own scorer: two DSpark verifies over 16384 and 4000 tokens (768 CTAs each)",
            spec=dict(seq_lens=(16384, 4000), qlen=8, blocks=129),
        ),
        Cell(
            why="in-tree scorer: four requests decoding one row each, mixed lengths",
            spec=dict(seq_lens=(16384, 129, 4000, 9000), qlen=1, blocks=129),
        ),
        Cell(
            why="in-tree scorer: four DSpark verifies (32 rows) of mixed lengths",
            spec=dict(seq_lens=(16384, 129, 4000, 9000), qlen=8, blocks=129),
        ),
        Cell(
            why="in-tree scorer: eight DSpark verifies (64 rows, the decode step bound) over up to 1294 blocks",
            spec=dict(
                seq_lens=(165521, 129, 4000, 20000, 65536, 300, 1000, 8193), qlen=8, blocks=1294
            ),
        ),
    )

    note = """
    Both scorers sum the 128 exact fp32 products of a block row in their own k-split order: within a few fp32 ulps of
    the reference matmul (this target's scorer is held to the in-tree one bit for bit by its own test).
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
        if requests in INDEX_SCORE_SPLIT_K:
            split_k, early = index_score_schedule(requests)
            m3_index_score(
                idx_q,
                index_k,
                block_table,
                seq_lens,
                score.transpose(1, 2),
                max_decode_query_len,
                split_k,
                early,
            )
            m3_report.taken(INDEX_SCORE_PATH, requests)
        else:
            m3_report.uncovered(
                INDEX_SCORE_PATH,
                f"{requests} requests, past {max(INDEX_SCORE_SPLIT_K)}: the in-tree CuTe DSL scorer",
            )
            in_tree_scorer()  # registers the op
            torch.ops.trtllm.cute_dsl_minimax_m3_index_decode_score(
                idx_q,
                index_k,
                block_table,
                seq_lens,
                score.transpose(1, 2),
                max_decode_query_len,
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
        """``m3_index_score.reference`` as the [heads, blocks, tokens] buffer (``-inf`` where nothing is written);
        ``score`` gives the width."""
        return m3_index_score.reference(
            idx_q,
            index_k,
            block_table,
            seq_lens,
            score.transpose(1, 2),
            max_decode_query_len,
            0,
            False,
        ).transpose(1, 2)

    def is_valid(
        self,
        idx_q: torch.Tensor,
        index_k: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        score: torch.Tensor,
        max_decode_query_len: int,
    ) -> None:
        assert score.dim() == 3 and score.dtype == torch.float32, (
            "score: fp32 [heads, blocks, tokens]"
        )
        assert score.shape[0] == idx_q.shape[1] and score.shape[2] == idx_q.shape[0], (
            "score must hold every index head and query row"
        )
        assert idx_q.shape[0] == seq_lens.shape[0] * max_decode_query_len, (
            "every request carries max_decode_query_len query rows: the scorers index request b's rows from "
            "b * max_decode_query_len"
        )
        blocks_needed = (int(seq_lens.max()) + 127) // 128 if seq_lens.numel() else 0
        assert score.shape[1] >= blocks_needed and block_table.shape[1] >= blocks_needed, (
            "the selector buffer and the block table must cover the longest request's blocks (the scorers do not "
            "bound-check them)"
        )


m3_decode_index_score = M3DecodeIndexScore()
