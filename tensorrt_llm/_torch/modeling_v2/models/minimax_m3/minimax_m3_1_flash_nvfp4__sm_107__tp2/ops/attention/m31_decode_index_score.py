# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The per-index-head block maxima of a non-identity sparse decode step over the FP8 index-K cache, the kernel picked
by the step's requests and rows: T2SC (this target's copy of the TP2 / TP8 scorer) up to 4 requests, the in-tree CuTe
DSL scorer from 5 requests on steps of 33 rows or more, the family's split-512 scorer on the 5+-request steps of at
most 32 rows. All three write the same scores bit for bit."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....ops.attention.m31_index_score import SPLIT_K as INDEX_SCORE_SPLIT_K
from ....ops.attention.m31_index_score import m3_index_score
from .m3_index_score_t2sc import m3_index_score_t2sc

# The MSA index scorer (ops/attention/m3_index_score) prefetches the older index-K pages into L2 before its grid wait
# at every batch; up to this many requests it also issues Q and the first K tile right after the wait and caps that
# prefetch at one block per CTA (larger batches are bandwidth bound, where the extra early tiles only crowd the
# prefetch). On SM107 TP4 the 2-request step kept the early schedule (measured with the producer's trigger at its exit
# at small steps, where the scorer no longer overlaps the producer, and the capped prefetch shortens its exposed
# pre-wait stream). In-model, locked memory clock, tactic- and FlashInfer-pinned, A and B in one job, both orders:
# -260 us per decode step at 2 requests against the early schedule at 1 request only (replay period at the 323K P90
# request; -82 mean of draws), flat at 1 / 4 / 8. Timing only: the tiles are read after the wait.
INDEX_SCORE_EARLY_MAX_REQUESTS = 2  # capacity: fixed: measured early-issue crossover
# T2SC: up to 2 requests the sparse decode scores with this target's copy of the sm_107 TP2 / TP8 scorer
# (kernels/m3_index_score_t2sc; ops/attention/m3_index_score_t2sc), whose split is chosen per request count and which
# TMA-loads an all-old first block before its grid wait; the scores are bit-identical
# to the in-tree scorer. TP4 has the TP8 target's per-rank indexer geometry (1 index head over the replicated index-K
# of its KV group), where this schedule is ~100 us per decode step faster at 1 request than split 512 without the
# prestage (TP8 in-model, greedy early column, both orders). Wider steps keep the sm_103-derived scorer above.
# At 1 request the split is one wave of CTAs (1272 = 212 SMs x 6 resident at this CTA's shared memory): at the
# 1-index-head geometry (57-layer chain behind the producer, scores and the selection bitwise) -0.03 / -0.27 / +0.06 us
# per layer at 165K / 323K / 500K tokens against 1536.
INDEX_SCORE_T2SC_SPLIT2_DEFAULT = (
    768  # capacity: fixed: measured 2-request split (r7 knob not adopted)
)
INDEX_SCORE_T2SC_SPLIT_K_B12: Mapping[int, int] = MappingProxyType(
    {1: 1272, 2: INDEX_SCORE_T2SC_SPLIT2_DEFAULT}
)  # capacity: fixed: measured splits per request count
# T2SC_WIDE (TP2 W4): 3 and 4 requests (24 / 32 K7 rows) also score on T2SC instead of the sm_103-derived split-512
# scorer (m3_index_score otherwise takes 3 and 4 requests on every sparse layer). Same kernel, the same scores
# bit for bit (a split only assigns whole KV blocks to CTAs; each block's max is computed by one CTA as before). What
# changes at 3 / 4 requests: the split and the early selector release (T2SC's early_trigger); the early tile issue
# and the prestage stay off (INDEX_SCORE_EARLY_MAX_REQUESTS). DESK splits, pending the scorer MB sweep: the measured
# 2-request winner's total grid (2 x 768 = 1536 CTAs) at 3 (512 per request) and 4 (384) requests.
INDEX_SCORE_T2SC_SPLIT_K_WIDE: Mapping[int, int] = MappingProxyType(
    {3: 512, 4: 384}
)  # capacity: fixed: per-request-count splits (desk, MB-gated)
INDEX_SCORE_T2SC_SPLIT_K: Mapping[int, int] = MappingProxyType(
    {
        **INDEX_SCORE_T2SC_SPLIT_K_B12,
        **INDEX_SCORE_T2SC_SPLIT_K_WIDE,
    }
)  # capacity: fixed: the splits per covered request count
# TP2 WIDE: from this many requests, a step of TP2_WIDE_MIN_ROWS rows or more scores on the in-tree CuTe DSL scorer
# (its own 256-CTA split): the same scores bit for bit; steps of at most 32 rows keep the split-512 scorer.
INDEX_SCORE_INTREE_MIN_REQUESTS = (
    5  # capacity: fixed: measured crossover (4 requests = 32 rows stays as is)
)
TP2_WIDE_MIN_ROWS = (
    33  # capacity: fixed: TP2 WIDE rule: steps of <= 32 rows keep the baseline dispatch bit for bit
)


def index_score_t2sc_schedule(requests: int) -> Tuple[int, bool]:
    """T2SC's (CTAs per request, early issue) at this many requests (a request count in INDEX_SCORE_T2SC_SPLIT_K)."""
    return INDEX_SCORE_T2SC_SPLIT_K[requests], requests <= INDEX_SCORE_EARLY_MAX_REQUESTS


def in_tree_scorer():
    """The in-tree CuTe DSL index scorer's runner (importing it registers ``cute_dsl_minimax_m3_index_decode_score``);
    imported on first use, as the CuTe DSL ops are."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        CuteDSLMiniMaxM3IndexDecodeScoreRunner,
    )

    return CuteDSLMiniMaxM3IndexDecodeScoreRunner


def scorer_path(requests: int, rows: int) -> str:
    """The scorer a step of ``requests`` requests and ``rows`` query rows runs (``"t2sc"``, ``"in_tree"``,
    ``"split512"``)."""
    if requests in INDEX_SCORE_T2SC_SPLIT_K:
        return "t2sc"
    if requests >= INDEX_SCORE_INTREE_MIN_REQUESTS and rows >= TP2_WIDE_MIN_ROWS:
        return "in_tree"
    return "split512"


class M31DecodeIndexScore(OpWrapper):
    """``score[h, t, j]`` (fp32, the transposed view of the [heads, blocks, tokens] selector buffer) = the causal max of
    ``idx_q[t, h] . index_k[block_table[b, j], p]`` over the positions ``p`` of block ``j`` of request
    ``b = t // max_decode_query_len`` (the contract of ``m3_index_score``). ``scorer_path`` picks the kernel by the
    step's requests and rows: T2SC at ``index_score_t2sc_schedule``'s CTAs per request and early issue up to 4
    requests; from 5 requests the in-tree scorer (256-CTA split) on steps of 33 rows or more, else the split-512 scorer
    with the prefetching schedule. Every kernel is compiled before warmup by the target (else on first use). Returns
    ``score``."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="T2SC at one request: the DSpark verify (1 + 7 rows) over 20000 tokens, 1272 CTAs, early issue",
            spec=dict(seq_lens=(20000,), qlen=8),
        ),
        Cell(
            why="T2SC at its last request count: four DSpark verifies (32 rows) of mixed lengths, 384 CTAs each",
            spec=dict(seq_lens=(165521, 129, 4000, 8193), qlen=8),
        ),
        Cell(
            why="the split-512 scorer: eight requests decoding one row each (no speculation), mixed lengths",
            spec=dict(seq_lens=(300, 1500, 2049, 4096, 5000, 7777, 8192, 33001), qlen=1),
        ),
        Cell(
            why="the split-512 scorer at its widest: 32 requests decoding one row each",
            spec=dict(seq_lens=tuple(129 + 997 * j for j in range(32)), qlen=1),
        ),
        Cell(
            why="the in-tree scorer's first step: five DSpark verifies (40 rows)",
            spec=dict(seq_lens=(165521, 4000, 20000, 300, 1000), qlen=8),
        ),
        Cell(
            why="the in-tree scorer on a wide step: sixteen DSpark verifies (128 rows) of mixed lengths",
            spec=dict(seq_lens=tuple(129 + 2311 * j for j in range(16)), qlen=8),
        ),
    )

    note = """
    The three scorers sum the 128 exact fp32 products of a block row in their own k-split order: within a few fp32
    ulps of the reference matmul, and bit for bit each other (``m3_index_score_t2sc``'s test holds T2SC to the in-tree
    scorer).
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
        requests, rows = int(seq_lens.shape[0]), int(idx_q.shape[0])
        path = scorer_path(requests, rows)
        if path == "t2sc":
            split_k, early = index_score_t2sc_schedule(requests)
            return m3_index_score_t2sc(
                idx_q,
                index_k,
                block_table,
                seq_lens,
                score,
                max_decode_query_len,
                split_k,
                early,
            )
        if path == "in_tree":
            in_tree_scorer()  # registers the op
            torch.ops.trtllm.cute_dsl_minimax_m3_index_decode_score(
                idx_q, index_k, block_table, seq_lens, score, max_decode_query_len
            )
            return score
        return m3_index_score(
            idx_q,
            index_k,
            block_table,
            seq_lens,
            score,
            max_decode_query_len,
            INDEX_SCORE_SPLIT_K,
            requests <= INDEX_SCORE_EARLY_MAX_REQUESTS,
        )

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
            INDEX_SCORE_SPLIT_K,
            False,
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
            INDEX_SCORE_SPLIT_K,
            False,
        )


m31_decode_index_score = M31DecodeIndexScore()
