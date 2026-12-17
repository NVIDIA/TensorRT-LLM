# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Per-step context cost balance across attention-DP ranks.

With attention DP every rank runs its own requests' attention, but an
expert-parallel MoE exchanges tokens between the ranks inside every layer, so a
step lasts as long as its most expensive rank. On a context server whose ranks
each fill the same token budget, the ranks still differ in attention cost,
which grows with the KV prefix each chunk attends to: one rank chunking a long
conversation can cost tens of milliseconds more than its peer, which waits for
it in every layer.

``plan_context_trim`` evens a step out. Every rank estimates the cost of the
context chunks it scheduled and the estimates are all-gathered; the most
expensive rank then gives back the tail of its context chunks, from the back
of its schedule, until its estimate meets the next rank's, never giving back
more than ``max_trim_fraction`` of its tokens. The tokens it gives back are
computed on its next step. Every rank computes the same plan from the same
gathered costs, and only the most expensive rank changes its chunks.

Only chunks that are neither a request's first nor its last are trimmed: their
start is the request's settled KV length, no KV connector or prefix-reuse
decision depends on them, and shortening them changes no request's phase. A
trimmed chunk keeps a block-aligned end and at least one block of progress.

Kept free of executor types so the planner can be tested and replayed on the
CPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class ContextStepCostModel:
    """Linear per-rank cost of a context step, in microseconds.

    A chunk of ``n`` tokens after ``p`` KV tokens costs
    ``n * (local_us_per_token + attn_us_per_token_prefix * (p + n / 2))``:
    the first term is the work each rank does per token on its own (attention
    projections, dense MLPs, shared expert), the second the attention over the
    prefix and the chunk itself. Work the ranks share evenly (the
    expert-parallel MoE) is left out: it does not differ between ranks.
    """

    local_us_per_token: float
    attn_us_per_token_prefix: float
    # The most expensive rank gives back at most this share of its context tokens.
    max_trim_fraction: float = 0.5
    # Steps whose most expensive rank leads the next one by less than this are left alone.
    min_gap_us: int = 1000
    # A step runs padded to a multiple of this many tokens (prefill CUDA graph buckets); the trimming rank's new
    # token count is raised to such a multiple, below its old padded count, or the step is left alone.
    token_grain: int = 1

    def __post_init__(self):
        if self.local_us_per_token < 0 or self.attn_us_per_token_prefix < 0:
            raise ValueError("ContextStepCostModel coefficients must be non-negative")
        if not 0.0 <= self.max_trim_fraction < 1.0:
            raise ValueError(f"max_trim_fraction must be in [0, 1), got {self.max_trim_fraction}")
        if self.min_gap_us < 0:
            raise ValueError(f"min_gap_us must be non-negative, got {self.min_gap_us}")
        if self.token_grain < 1:
            raise ValueError(f"token_grain must be positive, got {self.token_grain}")

    def chunk_cost_us(self, tokens: int, prefix: int) -> float:
        """Estimated cost of computing ``tokens`` context tokens after ``prefix`` KV tokens."""
        if tokens <= 0:
            return 0.0
        return tokens * (
            self.local_us_per_token + self.attn_us_per_token_prefix * (prefix + tokens / 2.0)
        )


@dataclass(frozen=True)
class ContextChunk:
    """One scheduled context chunk as the balance sees it.

    Attributes:
        tokens: Tokens the chunk computes this step.
        prefix: KV tokens the chunk attends to before its own.
        trimmable: Whether the chunk may be shortened (neither the request's
            first nor its last chunk, and nothing else pins its size).
        align: The trimmed chunk's end (``prefix + tokens``) must be a multiple
            of this, the KV block size or a multiple of it.
    """

    tokens: int
    prefix: int
    trimmable: bool = False
    align: int = 1


def rank_context_cost_us(model: ContextStepCostModel, chunks: Sequence[ContextChunk]) -> int:
    """Estimated cost of one rank's context chunks, rounded to whole microseconds."""
    return int(round(sum(model.chunk_cost_us(c.tokens, c.prefix) for c in chunks)))


def _trimmed_tokens(chunk: ContextChunk, give_back: int, max_give_back: int) -> int:
    """The chunk's token count after giving back about ``give_back`` tail tokens.

    The new end is ``give_back`` tokens earlier, floored to ``chunk.align``
    unless that gives back more than ``max_give_back`` (then ceiled), and the
    chunk keeps at least the tokens up to the first aligned end past its
    start. Returns ``chunk.tokens`` when no shorter aligned chunk qualifies.
    """
    align = max(1, chunk.align)
    start = chunk.prefix
    old_end = start + chunk.tokens
    end = (old_end - give_back) // align * align
    if old_end - end > max_give_back:
        end = -(-(old_end - max_give_back) // align) * align
    end = max(end, (start // align + 1) * align)
    return min(chunk.tokens, end - start)


def plan_context_trim(
    model: ContextStepCostModel,
    rank_costs_us: Sequence[int],
    rank: int,
    chunks: Sequence[ContextChunk],
    rank_has_backlog: Optional[Sequence[bool]] = None,
) -> List[int]:
    """Plan this rank's context chunk sizes for a balanced step.

    Args:
        model: Cost model shared by every rank.
        rank_costs_us: Every rank's ``rank_context_cost_us``, indexed by rank,
            identical on every rank (all-gathered).
        rank: This rank's index into ``rank_costs_us``.
        chunks: This rank's scheduled context chunks, in schedule order.
        rank_has_backlog: Whether each rank holds context work past this step,
            indexed and gathered like ``rank_costs_us``; None treats every rank
            as having some.

    Returns:
        The token count of each chunk in ``chunks``; only the most expensive
        rank (the lowest such rank on a tie) changes any of them. A step is
        left alone when some rank has no context work in it, or when another
        rank has none after it: the tokens given back would then run on a step
        where that rank idles, which only adds a step.
    """
    planned = [c.tokens for c in chunks]
    num_ranks = len(rank_costs_us)
    if num_ranks < 2 or not chunks or min(rank_costs_us) <= 0:
        return planned
    heaviest = max(range(num_ranks), key=lambda r: (rank_costs_us[r], -r))
    if heaviest != rank:
        return planned
    if rank_has_backlog is not None and not all(
        rank_has_backlog[r] for r in range(num_ranks) if r != rank
    ):
        return planned
    target = max(rank_costs_us[r] for r in range(num_ranks) if r != rank)
    cost = float(rank_costs_us[rank])
    if cost - target < model.min_gap_us:
        return planned
    budget = int(sum(planned) * model.max_trim_fraction)
    for idx in range(len(chunks) - 1, -1, -1):
        if cost <= target or budget <= 0:
            break
        chunk = chunks[idx]
        if not chunk.trimmable or chunk.tokens <= 0:
            continue
        # The tail token's marginal cost, the largest in the chunk.
        per_token = model.local_us_per_token + model.attn_us_per_token_prefix * (
            chunk.prefix + chunk.tokens
        )
        if per_token <= 0:
            continue
        want = min(math.ceil((cost - target) / per_token), budget)
        tokens = _trimmed_tokens(chunk, want, budget)
        if tokens >= chunk.tokens:
            continue
        cost -= model.chunk_cost_us(chunk.tokens, chunk.prefix) - model.chunk_cost_us(
            tokens, chunk.prefix
        )
        budget -= chunk.tokens - tokens
        planned[idx] = tokens
    return _fit_token_grain(model.token_grain, chunks, planned)


def _fit_token_grain(grain: int, chunks: Sequence[ContextChunk], planned: List[int]) -> List[int]:
    """Give back no token the padded step would compute anyway.

    The rank's new token count is raised toward the next multiple of ``grain``
    (block-aligned chunk ends may leave it a little short); a plan that does
    not lower the padded token count is dropped.
    """
    original = [c.tokens for c in chunks]
    if grain <= 1 or planned == original:
        return planned
    old_padded = -(-sum(original) // grain) * grain
    padded = -(-sum(planned) // grain) * grain
    if padded >= old_padded:
        return original
    spare = padded - sum(planned)
    for idx, chunk in enumerate(chunks):
        if spare <= 0:
            break
        if planned[idx] == chunk.tokens:
            continue
        align = max(1, chunk.align)
        end = (chunk.prefix + min(chunk.tokens, planned[idx] + spare)) // align * align
        tokens = max(planned[idx], end - chunk.prefix)
        spare -= tokens - planned[idx]
        planned[idx] = tokens
    return planned
