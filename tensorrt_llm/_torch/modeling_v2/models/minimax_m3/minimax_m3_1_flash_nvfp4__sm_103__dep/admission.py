# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention-DP admission of the DEP generation worker: each new request goes to the rank where it raises the step
cost least (`RuntimeHooks.kv_balanced_admission_planner`).

A lockstep decode step waits for two maxima over the attention-DP ranks: the largest request count (every rank's CUDA
graph is padded to it) and the largest KV (the sparse indexer and top-k scale with the rank's context tokens). In KV
tokens the step costs about `STEP_COST_ROW_TOKENS * max(requests) + max(tokens)`: one padded request row costs as much
as `STEP_COST_ROW_TOKENS` KV tokens on this worker's sparse decode. The planner admits the window's requests in queue
order (forced ones first), then places them largest first, each on the open rank where it raises that cost least; ties
go to the rank with the least `tokens + STEP_COST_ROW_TOKENS * requests`, then the lowest rank. A rank is open below
the round's soft cap, `max(ceil(fair share), busiest rank)` bounded by the per-rank slots. Integer math on the
all-gathered inputs only, so every rank computes the same plan.

Remaining life (weight `LIFE_WEIGHT` hundredths, source "age"): a request's row and KV stay on its rank until it
finishes, so the cost also counts the step cost at later output horizons (`LIFE_HORIZONS`). Each rank gathers
(`rank_payload`) the expected number and prompt tokens of its requests still active h output tokens from now, and
its finished requests per output-length bucket. The expectation comes from an output-length prior learned online from
every rank's finished requests (`OutputLengthPrior`, the same on every rank). Once the prior holds
`LIFE_MIN_COMPLETIONS` completions, a request's cost also counts its rise at each horizon, weighted by the chance it is
still active there (`step_cost_age_rank`). With 32 ranks the rule breaks ties by best fit in rounds averaging at least
`AGE_BEST_FIT_MIN_ROWS` requests per rank.

Kept free of torch and of modeling imports so it is checked on CPU.
"""

from __future__ import annotations

import bisect
import collections
from typing import Dict, List, Optional, Sequence, Tuple

#: KV tokens one padded request row costs in the decode step.
STEP_COST_ROW_TOKENS = 481000
#: Weight of the remaining-life terms, in hundredths.
LIFE_WEIGHT = 25
#: Remaining output tokens at which the step cost is projected.
LIFE_HORIZONS = (64, 128, 256, 512, 1024, 2048)
#: Completions the output-length prior keeps (sliding window), and the least it needs before the rule applies.
LIFE_WINDOW = 4096
LIFE_MIN_COMPLETIONS = 256
#: Completions between two rebuilds of the survival table.
LIFE_REBUILD = 64
#: Unit of an expected count: 1/1024 request.
LIFE_UNIT = 1024
#: Output-length bucket edges, 4 per octave from 1 to 131072 tokens.
LIFE_EDGES = tuple(sorted({round(2 ** (j / 4)) for j in range(69)}))
#: Attention-DP ranks -> the least mean requests per rank at which the age rule breaks its ties by best fit.
AGE_BEST_FIT_MIN_ROWS: Dict[int, int] = {32: 1}
#: Best-fit key of a rank the request would lift above the busiest rank's KV: after every rank it fits under.
_NO_FIT = 1 << 62
#: One rank's payload: the projection (expected requests per horizon, then expected prompt tokens per horizon), 1 if
#: the projection is valid, then the rank's finished requests per length bucket since start.
_PROJECTION_INTS = 2 * len(LIFE_HORIZONS)
PAYLOAD_INTS = _PROJECTION_INTS + 1 + len(LIFE_EDGES) + 1


def step_cost_rank(
    open_ranks: List[int], num_requests: List[int], num_tokens: List[int], token_count: int
) -> int:
    """The rank in `open_ranks` where a request of `token_count` KV tokens raises
    `STEP_COST_ROW_TOKENS * max(num_requests) + max(num_tokens)` least (maxima over all ranks); ties go to the least
    `tokens + STEP_COST_ROW_TOKENS * requests`, then the lowest rank."""
    t = STEP_COST_ROW_TOKENS
    top_requests, top_tokens = max(num_requests), max(num_tokens)

    def key(rank: int) -> Tuple[int, int, int]:
        rise = t * max(0, num_requests[rank] + 1 - top_requests) + max(
            0, num_tokens[rank] + token_count - top_tokens
        )
        return rise, num_tokens[rank] + t * num_requests[rank], rank

    return min(open_ranks, key=key)


def length_bucket(tokens: int) -> int:
    """Bucket b holds output lengths in (LIFE_EDGES[b - 1], LIFE_EDGES[b]]; the last, lengths above every edge."""
    return bisect.bisect_left(LIFE_EDGES, tokens)


class OutputLengthPrior:
    """Output-length prior learned from the requests that left the attention-DP ranks. It is fed only gathered
    counts, in rank order, so it is the same on every rank."""

    def __init__(self) -> None:
        self.counts = [0] * (len(LIFE_EDGES) + 1)
        self.recent: collections.deque = collections.deque()
        self.completions = 0
        self.built_at = 0
        #: Per age bucket: P(length > age + h | length > age) in 1/LIFE_UNIT, per horizon h.
        self.table: Optional[List[Tuple[int, ...]]] = None

    def add(self, buckets: Sequence[int]) -> None:
        for b in buckets:
            self.counts[b] += 1
            self.recent.append(b)
            if len(self.recent) > LIFE_WINDOW:
                self.counts[self.recent.popleft()] -= 1
        self.completions += len(buckets)

    def refresh(self) -> None:
        """Rebuild the survival table once the window holds the minimum, then every LIFE_REBUILD completions."""
        if len(self.recent) < LIFE_MIN_COMPLETIONS:
            return
        if self.table is not None and self.completions - self.built_at < LIFE_REBUILD:
            return
        edges, counts = LIFE_EDGES, self.counts
        longer = [0] * (len(counts) + 1)
        for b in range(len(counts) - 1, -1, -1):
            longer[b] = longer[b + 1] + counts[b]

        def above(x: int) -> int:
            """Completions longer than x, in 1/1024, spread evenly within x's bucket."""
            b = length_bucket(x)
            if b == len(edges):
                return 1024 * counts[b]
            low = edges[b - 1] if b else 0
            return 1024 * longer[b + 1] + 1024 * counts[b] * (edges[b] - x) // (edges[b] - low)

        table = []
        for b in range(len(counts)):
            if b == 0:
                age = 1
            elif b < len(edges):
                age = (edges[b - 1] + 1 + edges[b]) // 2
            else:
                age = edges[-1] + 1
            alive = above(age)
            table.append(
                tuple(
                    LIFE_UNIT * above(age + h) // alive if alive else LIFE_UNIT
                    for h in LIFE_HORIZONS
                )
            )
        self.table = table
        self.built_at = self.completions


def age_projection(table: List[Tuple[int, ...]], active_requests) -> List[int]:
    """Per horizon h, the expected number of `active_requests` still active h output tokens from now (in 1/1024
    request), then per horizon their expected prompt tokens (in 1/1024 token)."""
    if not active_requests:
        return [0] * _PROJECTION_INTS
    survival = [
        table[length_bucket(req.max_beam_num_tokens - req.py_orig_prompt_len)]
        for req in active_requests
    ]
    prompts = [req.py_orig_prompt_len for req in active_requests]
    columns = list(zip(*survival))
    return [sum(column) for column in columns] + [
        sum(p * n for p, n in zip(column, prompts)) for column in columns
    ]


def step_cost_age_rank(
    open_ranks: List[int],
    num_requests: List[int],
    num_tokens: List[int],
    token_count: int,
    survival: Tuple[int, ...],
    life_requests: List[List[int]],
    life_tokens: List[List[int]],
    best_fit: bool = False,
) -> int:
    """The rank in `open_ranks` with the least 100 x 1024^2 x (the `step_cost_rank` rise now) + LIFE_WEIGHT x the
    sum over horizons k of `survival[k]` (P(a new request outlives horizon k), in 1/1024) x (the step-cost rise at k
    if the request is still there), where `life_requests[rank][k]` and `life_tokens[rank][k]` are the rank's
    expected requests and prompt tokens at k in 1/1024 (maxima over all ranks). Ties as `step_cost_rank`; with
    `best_fit`, the fewest requests, then the least max(num_tokens) - num_tokens[rank] - token_count that is >= 0 (a
    rank above that sorts after every rank under it), then the lowest rank."""
    t, w, unit = STEP_COST_ROW_TOKENS, LIFE_WEIGHT, LIFE_UNIT
    top_requests, top_tokens = max(num_requests), max(num_tokens)
    later = [
        (k, p, max(r[k] for r in life_requests), max(x[k] for x in life_tokens))
        for k, p in enumerate(survival)
        if p
    ]
    fit_top = top_tokens - token_count

    def key(rank: int) -> Tuple[int, ...]:
        rise = (
            100
            * unit
            * unit
            * (
                t * max(0, num_requests[rank] + 1 - top_requests)
                + max(0, num_tokens[rank] + token_count - top_tokens)
            )
        )
        for k, p, top_k_requests, top_k_tokens in later:
            rise += (
                w
                * p
                * (
                    t * max(0, life_requests[rank][k] + unit - top_k_requests)
                    + max(0, life_tokens[rank][k] + unit * token_count - top_k_tokens)
                )
            )
        if best_fit:
            gap = fit_top - num_tokens[rank]
            return rise, num_requests[rank], gap if gap >= 0 else _NO_FIT, rank
        return rise, num_tokens[rank] + t * num_requests[rank], rank

    return min(open_ranks, key=key)


class DepStepCostPlanner:
    """`KvBalancedAdmissionPlanner` placing each admitted request by its step-cost rise, over the requests'
    remaining life once the output-length prior is ready (module docstring)."""

    def __init__(self) -> None:
        self._prior = OutputLengthPrior()
        # This rank's requests at its last payload: request id -> output tokens.
        self._live: Dict[int, int] = {}
        # This rank's finished requests per length bucket since start.
        self._left = [0] * (len(LIFE_EDGES) + 1)
        # Per rank, its finished-request counts as of the last plan.
        self._seen: Dict[int, List[int]] = {}

    def window(self, max_new_requests: int, free_slots: int) -> int:
        return max(0, min(max_new_requests, free_slots))

    def rank_payload(self, active_requests) -> List[int]:
        """`PAYLOAD_INTS` ints: the age projection of `active_requests` (zeros before the prior is ready), 1 if it
        is valid, then this rank's finished requests per length bucket since start."""
        live = {
            req.py_request_id: req.max_beam_num_tokens - req.py_orig_prompt_len
            for req in active_requests
            if not getattr(req, "is_attention_dp_dummy", False)
        }
        for request_id, tokens in self._live.items():
            if request_id not in live:
                self._left[length_bucket(tokens)] += 1
        self._live = live
        table = self._prior.table
        if table is None:
            return [0] * _PROJECTION_INTS + [0] + self._left
        return age_projection(table, active_requests) + [1] + self._left

    def _absorb(self, rank_payloads: List[List[int]]) -> None:
        """Add every rank's completions since the last plan to the prior, in rank order, then bucket order."""
        for rank, payload in enumerate(rank_payloads):
            left = payload[_PROJECTION_INTS + 1 :]
            seen = self._seen.get(rank, [0] * len(left))
            self._prior.add(
                [b for b, (now, before) in enumerate(zip(left, seen)) for _ in range(now - before)]
            )
            self._seen[rank] = list(left)
        self._prior.refresh()

    def plan(
        self,
        *,
        candidate_tokens: List[int],
        candidate_forced: List[bool],
        rank_tokens: List[int],
        rank_num_requests: List[int],
        max_requests_per_rank: int,
        max_new_requests: int,
        candidate_groups: List[int],
        rank_payloads: Optional[List[List[int]]] = None,
    ) -> List[Tuple[int, int]]:
        survival = None
        life_requests: List[List[int]] = []
        life_tokens: List[List[int]] = []
        if rank_payloads:
            self._absorb(rank_payloads)
            table = self._prior.table
            if table is not None and all(p[_PROJECTION_INTS] for p in rank_payloads):
                survival = table[0]
                k = len(LIFE_HORIZONS)
                life_requests = [list(p[:k]) for p in rank_payloads]
                life_tokens = [list(p[k:_PROJECTION_INTS]) for p in rank_payloads]
        num_requests = list(rank_num_requests)
        num_tokens = list(rank_tokens)
        num_ranks = len(num_requests)
        free_slots = sum(max(0, max_requests_per_rank - n) for n in num_requests)
        budget = min(max_new_requests, free_slots, len(candidate_tokens))
        if budget <= 0:
            return []
        order = sorted(
            range(len(candidate_tokens)),
            key=lambda i: (not candidate_forced[i], candidate_groups[i], i),
        )
        admitted = order[:budget]
        fair_share = (sum(num_requests) + budget + num_ranks - 1) // num_ranks
        cap = min(max(fair_share, max(num_requests)), max_requests_per_rank)
        open_ranks = [r for r in range(num_ranks) if num_requests[r] < cap]
        min_rows = AGE_BEST_FIT_MIN_ROWS.get(num_ranks, 0)
        best_fit = bool(min_rows) and sum(num_requests) + budget >= min_rows * num_ranks
        plan: List[Tuple[int, int]] = []
        for idx in sorted(admitted, key=lambda i: (-candidate_tokens[i], i)):
            if not open_ranks:
                break
            tokens = candidate_tokens[idx]
            if survival is None:
                rank = step_cost_rank(open_ranks, num_requests, num_tokens, tokens)
            else:
                rank = step_cost_age_rank(
                    open_ranks,
                    num_requests,
                    num_tokens,
                    tokens,
                    survival,
                    life_requests,
                    life_tokens,
                    best_fit,
                )
                for k, p in enumerate(survival):
                    life_requests[rank][k] += p
                    life_tokens[rank][k] += p * tokens
            plan.append((idx, rank))
            num_requests[rank] += 1
            num_tokens[rank] += tokens
            if num_requests[rank] >= cap:
                open_ranks.remove(rank)
        return plan
