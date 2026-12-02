# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The per-index-head block maxima of a non-identity sparse decode step, the kernel picked by the request count: up to
two requests this target's copy of the sm_107 TP2 / TP8 scorer (T2SC, ``m3_index_score_t2sc``) at the count's split
and prestage, beyond the sm_103-derived scorer (``m3_index_score``) at its fixed split."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .. import m3_index_score as _kernel
from .m3_index_score import SPLIT_K, m3_index_score
from .m3_index_score_t2sc import m3_index_score_t2sc

#: T2SC's CTAs per request at each request count it takes. TP4 has the TP8 target's per-rank indexer geometry (1 index
#: head over the replicated index-K of its KV group), where this schedule is ~100 us per decode step faster at 1 request
#: than split 512 without the prestage (TP8 in-model, greedy early column, both orders). At 1 request the split is one
#: wave of CTAs (1272 = 212 SMs x 6 resident at this CTA's shared memory): at the 1-index-head geometry (57-layer chain
#: behind the producer, scores and the selection bitwise) -0.03 / -0.27 / +0.06 us per layer at 165K / 323K / 500K
#: tokens against 1536.
T2SC_SPLIT_K: Mapping[int, int] = MappingProxyType(
    {1: 1272, 2: 768}
)  # capacity: fixed: measured splits per request count
#: Up to this many requests the scorer issues Q and the first K tile right after its grid wait and caps the older-page
#: L2 prefetch at one block per CTA (larger batches are bandwidth bound). On Rubin TP4 the 2-request step keeps the
#: early schedule (-260 us per decode step at 2 requests against 1 at the 323K P90 request; flat at 1 / 4 / 8). Timing
#: only: the tiles are read after the wait.
EARLY_MAX_REQUESTS = 2  # capacity: fixed: measured early-issue crossover


def t2sc_schedule(requests: int) -> Tuple[int, bool]:
    """T2SC's (CTAs per request, early issue) at this many requests (a request count in ``T2SC_SPLIT_K``)."""
    return T2SC_SPLIT_K[requests], requests <= EARLY_MAX_REQUESTS


class M3DecodeIndexScore(OpWrapper):
    """``score[h, t, j]`` (fp32, the transposed view of the [heads, blocks, tokens] selector buffer) = the causal max of
    ``idx_q[t, h] . index_k[block_table[b, j], p]`` over the positions ``p`` of block ``j`` of request
    ``b = t // max_decode_query_len`` (the contract of ``m3_index_score``). At a request count in ``T2SC_SPLIT_K``
    T2SC runs at ``t2sc_schedule``; at every other count the sm_103-derived scorer at ``SPLIT_K`` CTAs per request
    (early issue up to ``EARLY_MAX_REQUESTS``). Both are compiled before warmup by the target (else on first use).
    Returns ``score``.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="T2SC: one request verifying 1 + 3 rows over 165521 tokens (1272 CTAs)",
            spec=dict(seq_lens=(165521,), qlen=4),
        ),
        Cell(
            why="T2SC's last request count: two requests verifying 1 + 3 rows (768 CTAs each)",
            spec=dict(seq_lens=(165521, 20000), qlen=4),
        ),
        Cell(
            why="the sm_103-derived scorer's first request count: three verifies of mixed lengths",
            spec=dict(seq_lens=(20000, 3000, 129), qlen=4),
        ),
        Cell(
            why="the sm_103-derived scorer at eight requests decoding one row each, mixed lengths",
            spec=dict(seq_lens=(300, 1500, 2049, 4096, 5000, 7777, 8192, 33001), qlen=1),
        ),
    )

    note = """
    Both scorers sum the 128 exact fp32 products of a block row in their own k-split order: within a few fp32 ulps of
    the reference matmul, and bit for bit the in-tree scorer (each scorer's own test holds that).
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
        if requests in T2SC_SPLIT_K:
            split_k, early = t2sc_schedule(requests)
            return m3_index_score_t2sc(
                idx_q, index_k, block_table, seq_lens, score, max_decode_query_len, split_k, early
            )
        return m3_index_score(
            idx_q,
            index_k,
            block_table,
            seq_lens,
            score,
            max_decode_query_len,
            SPLIT_K,
            requests <= EARLY_MAX_REQUESTS,
            runner=_kernel.IndexScoreRunner,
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
        """``m3_index_score_t2sc.reference``: the fp32 [heads, total_q, blocks] scores (``-inf`` where nothing is
        written); ``score`` only says where the kernels write, the split and the early issue change no score."""
        return m3_index_score_t2sc.reference(
            idx_q, index_k, block_table, seq_lens, score, max_decode_query_len, 0, False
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
        m3_index_score_t2sc.is_valid(
            idx_q, index_k, block_table, seq_lens, score, max_decode_query_len, 0, False
        )


m3_decode_index_score = M3DecodeIndexScore()
