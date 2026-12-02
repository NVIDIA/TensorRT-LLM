# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The per-index-head block maxima of a non-identity sparse decode step, the kernel and the selector buffer's layout
picked by the request count: this target's T2SC scorer (``m3_index_score_t2sc``) at each covered count's schedule,
writing the buffer token-major where the long-row selects read it; the family's scorer (``m3_index_score``) beyond."""

from __future__ import annotations

from types import MappingProxyType
from typing import List, Mapping, Sequence, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....kernels import m3_report
from ....ops.attention.m31_index_score import SPLIT_K as INDEX_SCORE_SPLIT_K
from ....ops.attention.m31_index_score import m3_index_score
from .m3_index_score_t2sc import m3_index_score_t2sc

__all__ = [
    "INDEX_SCORE_EARLY_MAX_REQUESTS",
    "INDEX_SCORE_PATH",
    "INDEX_SCORE_SPLIT_K",
    "INDEX_SCORE_T2SC_PATH",
    "INDEX_SCORE_T2SC_SPLIT_K",
    "T2SC_TOKEN_MAJOR_BLOCKS",
    "index_score_t2sc_schedule",
    "m3_decode_index_score",
    "max_score_token_major",
    "scorer_keys",
    "t2sc_token_major",
]

#: The target's INDEX_SCORE_EARLY_MAX_REQUESTS: up to this many requests the scorer issues Q and the first K tile right
#: after its grid wait and caps the pre-wait prefetch at one block per CTA (timing only).
INDEX_SCORE_EARLY_MAX_REQUESTS = 2  # capacity: fixed: measured early-issue crossover
#: The target's INDEX_SCORE_T2SC_SPLIT_K: the request counts T2SC takes and its CTAs per request at each.
INDEX_SCORE_T2SC_SPLIT_K: Mapping[int, int] = MappingProxyType(
    {1: 1272, 2: 768}
)  # capacity: fixed: measured splits per request count
#: The target's T2SC_TOKEN_MAJOR_BLOCKS: the selector widths whose select (FSEL, the DSL select) reads any strides.
T2SC_TOKEN_MAJOR_BLOCKS = (129, 9216)  # capacity: fixed: the FSEL / DSL select widths
#: The engagement-line paths the target reported (INDEX_SCORE_T2SC_PATH.path, INDEX_SCORE.path).
INDEX_SCORE_T2SC_PATH = "m3_index_score_t2sc"
INDEX_SCORE_PATH = "m3_index_score"


def index_score_t2sc_schedule(requests: int) -> Tuple[int, bool]:
    """T2SC's (CTAs per request, early issue) at this many requests (a request count in INDEX_SCORE_T2SC_SPLIT_K)."""
    return INDEX_SCORE_T2SC_SPLIT_K[requests], requests <= INDEX_SCORE_EARLY_MAX_REQUESTS


def t2sc_token_major(requests: int, num_index_heads: int, num_kv_heads: int, blocks: int) -> bool:
    """Whether this step's selector buffer is backed token-major (T2SC_TOKEN_MAJOR): the T2SC scorer covers the
    request count, one index head per KV head (no head reduction reads the buffer), and the select that reads it is
    FSEL or the DSL select (``T2SC_TOKEN_MAJOR_BLOCKS``)."""
    lo, hi = T2SC_TOKEN_MAJOR_BLOCKS
    return (
        requests in INDEX_SCORE_T2SC_SPLIT_K
        and num_index_heads == num_kv_heads
        and lo <= blocks <= hi
    )


def max_score_token_major(max_score: torch.Tensor) -> torch.Tensor:
    """``max_score`` (a contiguous [heads, blocks, tokens] view of the metadata store's prefix) reinterpreted as the
    same logical tensor backed token-major: the same memory viewed [heads, tokens, blocks], permuted to
    [heads, blocks, tokens]."""
    heads, blocks, tokens = max_score.shape
    assert max_score.is_contiguous()
    return max_score.view(-1).view(heads, tokens, blocks).permute(0, 2, 1)


def scorer_keys(
    dtype: torch.dtype, num_heads: int, head_dim: int, query_lens: Sequence[int], max_requests: int
) -> List[Tuple[str, tuple]]:
    """(runner, compile key) of every launch this op can make at ``query_lens`` and 1..``max_requests`` requests:
    ``"t2sc"`` keys live in ``kernels/m3_index_score_t2sc.IndexScoreRunner.kernel_cache`` (this target's), ``"family"``
    keys in the family ``kernels/m3_index_score.IndexScoreRunner.kernel_cache``. The target compiles them before
    warmup and checks them once at load; ``__call__`` looks no kernel up (the scorer ops compile a missing key)."""
    keys: List[Tuple[str, tuple]] = []
    for qlen in sorted(set(int(q) for q in query_lens)):
        for requests in range(1, max_requests + 1):
            if requests in INDEX_SCORE_T2SC_SPLIT_K:
                split_k, early = index_score_t2sc_schedule(requests)
                key = ("t2sc", (dtype, num_heads, qlen, head_dim, split_k, early))
            else:
                early = requests <= INDEX_SCORE_EARLY_MAX_REQUESTS
                key = ("family", (dtype, num_heads, qlen, head_dim, INDEX_SCORE_SPLIT_K, early))
            if key not in keys:
                keys.append(key)
    return keys


class M3DecodeIndexScore(OpWrapper):
    """The logical [heads, blocks, tokens] fp32 selector buffer this op wrote: ``score[h, j, t]`` = the causal max of
    ``idx_q[t, h] . index_k[block_table[b, j], p]`` over the positions ``p`` of block ``j`` of request
    ``b = t // max_decode_query_len`` (the contract of ``m3_index_score``), for ``j < ceil(seq_lens[b] / 128)``; no
    other entry is written.

    ``score`` is the metadata store's contiguous [heads, blocks, tokens] view. At a request count in
    ``INDEX_SCORE_T2SC_SPLIT_K`` this target's T2SC scorer runs at ``index_score_t2sc_schedule``; there, with one index
    head per KV head and a selector width in ``T2SC_TOKEN_MAJOR_BLOCKS``, the same memory is written token-major and
    the returned view is its [heads, blocks, tokens] permutation (the selects read any strides). At other request
    counts the family scorer runs at ``INDEX_SCORE_SPLIT_K`` CTAs per request, with the early issue up to
    ``INDEX_SCORE_EARLY_MAX_REQUESTS`` requests, and the input view is returned.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="T2SC, block-major: one request decoding one row over the accuracy runs' 4096-token prompts "
            "(32 blocks, below the long-row selects)",
            spec=dict(seq_lens=(4096,), qlen=1, blocks=32, kv_heads=1),
        ),
        Cell(
            why="T2SC, token-major: one request verifying 1 + 7 rows (DSpark K7) over 165521 tokens (1294 blocks, "
            "1272 CTAs)",
            spec=dict(seq_lens=(165521,), qlen=8, blocks=1294, kv_heads=1),
        ),
        Cell(
            why="T2SC, token-major: two K7 verifies over 16384 and 4000 tokens at the 16384-token engine's 129-block "
            "width (768 CTAs each)",
            spec=dict(seq_lens=(16384, 4000), qlen=8, blocks=129, kv_heads=1),
        ),
        Cell(
            why="family scorer: four K7 verifies of mixed lengths at the 129-block width (prefetch schedule)",
            spec=dict(seq_lens=(16384, 129, 4000, 9000), qlen=8, blocks=129, kv_heads=1),
        ),
        Cell(
            why="family scorer: eight K7 verifies (64 rows) of mixed lengths over 1294 blocks",
            spec=dict(
                seq_lens=(165521, 129, 4000, 20000, 65536, 300, 1000, 8193),
                qlen=8,
                blocks=1294,
                kv_heads=1,
            ),
        ),
        Cell(
            why="family scorer: 64 K7 verifies (512 rows, the widest decode step) at the 129-block width",
            spec=dict(
                seq_lens=tuple(256 + 255 * r for r in range(64)), qlen=8, blocks=129, kv_heads=1
            ),
        ),
    )

    note = """
    Both scorers sum the 128 exact fp32 products of a block row in their own k-split order: within a few fp32 ulps of
    the reference matmul, and bit for bit each other (the T2SC test holds that). The token-major backing is a layout
    of the same scores (no arithmetic). The keys this op launches (`scorer_keys`) are compiled before warmup by the
    target and checked once at load.
    """

    def __call__(
        self,
        idx_q: torch.Tensor,
        index_k: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        score: torch.Tensor,
        max_decode_query_len: int,
        num_kv_heads: int,
    ) -> torch.Tensor:
        requests = int(seq_lens.shape[0])
        num_tokens = int(idx_q.shape[0])
        if t2sc_token_major(requests, int(idx_q.shape[1]), num_kv_heads, int(score.shape[1])):
            # T2SC_TOKEN_MAJOR: the same store prefix viewed token-major (the select reads its row contiguously).
            score = max_score_token_major(score)
            m3_report.taken(
                "T2SC_TOKEN_MAJOR", num_tokens, "the selector buffer is backed token-major"
            )
        if requests in INDEX_SCORE_T2SC_SPLIT_K:
            split_k, early = index_score_t2sc_schedule(requests)
            m3_index_score_t2sc(
                idx_q,
                index_k,
                block_table,
                seq_lens,
                score.transpose(1, 2),
                max_decode_query_len,
                split_k,
                early,
            )
            m3_report.taken(INDEX_SCORE_T2SC_PATH, requests)
        else:
            early = requests <= INDEX_SCORE_EARLY_MAX_REQUESTS
            m3_index_score(
                idx_q,
                index_k,
                block_table,
                seq_lens,
                score.transpose(1, 2),
                max_decode_query_len,
                INDEX_SCORE_SPLIT_K,
                early,
            )
            m3_report.taken(INDEX_SCORE_PATH, requests)
        return score

    def reference(
        self,
        idx_q: torch.Tensor,
        index_k: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        score: torch.Tensor,
        max_decode_query_len: int,
        num_kv_heads: int,
    ) -> torch.Tensor:
        """``m3_index_score.reference`` as the logical [heads, blocks, tokens] buffer (``-inf`` where nothing is
        written); ``score`` gives the width, ``num_kv_heads`` only the layout."""
        return m3_index_score.reference(
            idx_q,
            index_k,
            block_table,
            seq_lens,
            score.transpose(1, 2),
            max_decode_query_len,
            INDEX_SCORE_SPLIT_K,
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
        num_kv_heads: int,
    ) -> None:
        assert score.is_contiguous() and score.dim() == 3, (
            "score must be the store's contiguous [heads, blocks, tokens] view (the token-major backing reuses it)"
        )
        assert score.shape[0] == idx_q.shape[1] and score.shape[2] == idx_q.shape[0], (
            "score must hold every index head and query row"
        )
        assert num_kv_heads >= 1 and idx_q.shape[1] % num_kv_heads == 0, (
            "the index heads must split evenly over the KV heads"
        )
        m3_index_score_t2sc.is_valid(
            idx_q,
            index_k,
            block_table,
            seq_lens,
            score.transpose(1, 2),
            max_decode_query_len,
            0,
            False,
        )


m3_decode_index_score = M3DecodeIndexScore()
