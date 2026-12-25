# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ZMQ-free logprob entry splitting and CSR flattening shared by ZMQ and direct gRPC paths."""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from typing import SupportsFloat, SupportsIndex

__all__ = [
    "extract_row_logprobs_csr",
    "pick_out_of_topk_fallback",
    "split_logprob_entry",
]

_MISSING = object()


def _coerce_logprob_float(value: object) -> float:
    if type(value) is float:
        return value
    if isinstance(value, bool):
        raise TypeError(f"Unsupported boolean logprob value: {value!r}")
    if isinstance(value, (int, float, numbers.Real, SupportsFloat, SupportsIndex)):
        return float(value)
    raise TypeError(f"Unsupported logprob value: {value!r}")


def _is_scalar_logprob(value: object) -> bool:
    return not isinstance(value, bool) and (
        isinstance(value, (int, float, numbers.Real))
        or (isinstance(value, SupportsFloat) and getattr(value, "ndim", 0) == 0)
    )


def pick_out_of_topk_fallback(
    raw_items: Sequence[tuple[int, float, int]],
) -> tuple[int, float, int]:
    """Choose the target ``(tid, lp, rank)`` from ``raw_items`` when the target token is absent."""
    n_items = len(raw_items)
    if n_items >= 2:
        # 1. Rank strictly > n_items is unconditionally out-of-top-k.
        for it in raw_items:
            if it[2] > n_items:
                return it
        # 2. Duplicate rank marks an appended out-of-top-k target tied with a top-k candidate.
        seen_ranks: set[int] = set()
        for it in raw_items:
            if it[2] > 0:
                if it[2] in seen_ranks:
                    return it
                seen_ranks.add(it[2])
        # 3. Rank == n_items covers out-of-top-k rank == k + 1 while remaining lossless for
        #    pure top-k dicts (decode restores ranks 1..n_items).
        for it in raw_items:
            if it[2] == n_items:
                return it
    return raw_items[0]


def split_logprob_entry(
    entry: Mapping[int | str, object], target_tid: int
) -> tuple[int, float, int, list[tuple[int, float]]]:
    """Split a native ``{token_id: Logprob}`` entry into ``(tid, sampled_lp, rank, topk_cands)``.

    Native logprob dicts store up to ``k`` top-k candidates (ranks ``1..k``) plus the
    sampled/target token if it fell outside top-k (rank ``> k``, or tied with a top-k candidate).
    Keeping only the in-top-k candidates in ``topk_cands`` lets the columnar decoder reconstruct
    exact ``1..k`` ranks for the top-k entries and restore the out-of-top-k target token with its
    full-vocab ``sampled_rank``.
    """
    chosen_lp = float("nan")
    chosen_rank = 0
    found_target = False
    raw_items: list[tuple[int, float, int]] = []
    for cid, lp_obj in entry.items():
        cid_i = int(cid)
        lp_attr = getattr(lp_obj, "logprob", _MISSING)
        if lp_attr is not _MISSING:
            lp_val = _coerce_logprob_float(lp_attr)
            rk_val = int(getattr(lp_obj, "rank", 0) or 0)
        else:
            lp_val = _coerce_logprob_float(lp_obj)
            rk_val = 0
        if cid_i == target_tid:
            found_target = True
            chosen_lp = lp_val
            chosen_rank = rk_val
        raw_items.append((cid_i, lp_val, rk_val))
    if not found_target and raw_items:
        fallback = pick_out_of_topk_fallback(raw_items)
        target_tid = fallback[0]
        chosen_lp = fallback[1]
        chosen_rank = fallback[2]

    # When the entry holds only the target token (k=0), omit topk_cands so the decoder
    # restores {target_tid: Logprob(sampled_lp, chosen_rank)} from the sampled/rank columns.
    if len(raw_items) == 1 and raw_items[0][0] == target_tid and chosen_rank != 0:
        return target_tid, chosen_lp, chosen_rank, []

    # Separate in-top-k candidates from an appended out-of-top-k target token.
    non_target_count = sum(1 for cid_i, _, _ in raw_items if cid_i != target_tid)
    target_outside_topk = chosen_rank > 0 and chosen_rank > non_target_count + 1
    if not target_outside_topk and non_target_count > 0:
        non_target_ranks = [rk for cid_i, _, rk in raw_items if cid_i != target_tid and rk > 0]
        if len(non_target_ranks) == non_target_count:
            if sorted(non_target_ranks) == list(range(1, non_target_count + 1)) or (
                chosen_rank > non_target_count and max(non_target_ranks) <= non_target_count
            ):
                target_outside_topk = True

    cands_with_rank = [
        (cid_i, lp_val, rk_val)
        for cid_i, lp_val, rk_val in raw_items
        if not (target_outside_topk and cid_i == target_tid)
    ]
    if any(rk > 0 for _, _, rk in cands_with_rank):
        cands_with_rank.sort(
            key=lambda item: (item[2] if item[2] > 0 else len(cands_with_rank) + 1)
        )
    cands = [(cid_i, lp_val) for cid_i, lp_val, _ in cands_with_rank]
    return target_tid, chosen_lp, chosen_rank, cands


def extract_row_logprobs_csr(
    lp_seq: object,
    tokens: Sequence[int],
) -> tuple[list[float], list[int], list[int], list[int], list[float]]:
    """Flatten per-token logprobs into CSR columns ``(sampled, rank, offsets, ids, lps)``."""
    if not isinstance(lp_seq, Sequence) or not tokens or len(lp_seq) < len(tokens):
        return [], [], [], [], []

    sampled: list[float] = []
    ranks: list[int] = []
    topk_offsets: list[int] = [0]
    topk_ids: list[int] = []
    topk_lps: list[float] = []
    has_rank = False
    has_topk = False

    for tid, entry in zip(tokens, lp_seq):
        if type(entry) is float:
            sampled.append(entry)
            ranks.append(0)
            topk_offsets.append(len(topk_ids))
        elif type(entry) is dict or isinstance(entry, Mapping):
            _, chosen_lp, chosen_rank, cands = split_logprob_entry(entry, int(tid))
            if chosen_rank != 0:
                has_rank = True
            if cands:
                has_topk = True
                for cand_tid, lp_val in cands:
                    topk_ids.append(cand_tid)
                    topk_lps.append(lp_val)
            sampled.append(chosen_lp)
            ranks.append(chosen_rank)
            topk_offsets.append(len(topk_ids))
        elif _is_scalar_logprob(entry):
            sampled.append(_coerce_logprob_float(entry))
            ranks.append(0)
            topk_offsets.append(len(topk_ids))
        else:
            return [], [], [], [], []

    return (
        sampled,
        (ranks if has_rank else []),
        (topk_offsets if has_topk else []),
        (topk_ids if has_topk else []),
        (topk_lps if has_topk else []),
    )
