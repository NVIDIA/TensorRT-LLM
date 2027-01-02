# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-agreed context passes of a two-rank attention-DP context server: a pass waits for the slower rank, so both
ranks run the pair of their next few passes whose estimated costs are closest (scheduling only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Sequence

from tensorrt_llm.logger import logger

from ..runtime_hooks import runtime_hooks_of

if TYPE_CHECKING:
    from .scheduler_v2 import KVCacheV2Scheduler

# Passes each rank offers per decision; a request is moved behind others at most DEFAULT_DEPTH - 1 times.
DEFAULT_DEPTH = 4
# Pass cost in prefill tokens, weighted as SM107 context passes take time: its tokens, one per 1M (1 << 20)
# attended query-key pairs, 384 per request.
ATTENDED_PAIRS_PER_TOKEN = 1 << 20
REQUEST_TOKENS = 384


@dataclass
class PassCandidate:
    """One of a rank's next passes: its estimated cost and the not-started requests it runs."""

    cost: int = 0
    request_ids: list[int] = field(default_factory=list)
    # A not-started request of this pass was already moved DEFAULT_DEPTH - 1 times.
    overdue: bool = False


def pass_cost(chunks: Sequence[tuple[int, int]]) -> int:
    """Cost in prefill tokens of ``(cached tokens, new tokens)`` chunks run in one pass."""
    tokens = sum(new for _, new in chunks)
    pairs = sum(new * (cached + new // 2) for cached, new in chunks)
    return tokens + pairs // ATTENDED_PAIRS_PER_TOKEN + REQUEST_TOKENS * len(chunks)


def choose_passes(gathered: Sequence[Sequence[int]], depth: int) -> list[int]:
    """Each rank's pass index from the gathered ``(context only, passes, first overdue pass, cost_0, ...)`` rows: the
    pair of closest cost (earlier on a tie), none past a rank's first overdue pass, 0 unless both ranks offer one."""
    if not all(int(row[1]) > 0 for row in gathered):
        return [0] * len(gathered)
    options = [range(min(int(row[1]), int(row[2]) + 1, depth)) for row in gathered]
    best = min(
        (abs(int(gathered[0][3 + i]) - int(gathered[1][3 + j])), i + j, i, j)
        for i in options[0]
        for j in options[1]
    )
    return [best[2], best[3]]


class CtxPassPairer:
    """Per-executor state, used on the executor thread around ``schedule_request``."""

    def __init__(self, executor, scheduler: "KVCacheV2Scheduler", depth: int = DEFAULT_DEPTH):
        self.executor = executor
        self.scheduler = scheduler
        self.depth = depth
        self.retired = False

    def before_schedule(self, active_requests, inflight_ids) -> None:
        if self.retired:
            return
        candidates = self.scheduler.plan_context_candidates(
            active_requests, inflight_ids, self.depth
        )
        context_only = all(
            req.is_context_only_request for req in active_requests if not req.is_dummy
        )
        costs = [c.cost for c in candidates] + [0] * (self.depth - len(candidates))
        first_overdue = next((i for i, c in enumerate(candidates) if c.overdue), self.depth)
        gathered = self.executor.dist.tp_allgather_int64(
            [int(context_only), len(candidates), first_overdue, *costs]
        ).tolist()
        if not all(int(row[0]) for row in gathered):
            self.retired = True
            logger.info("Context pass pairing off: this server runs generation requests")
            return
        index = choose_passes(gathered, self.depth)[self.executor.dist.tp_rank]
        deferred = {rid for candidate in candidates[:index] for rid in candidate.request_ids}
        if deferred:
            for req in active_requests:
                if req.py_request_id in deferred:
                    req.py_ctx_pair_moves += 1
        self.scheduler.set_ctx_pair_deferred(deferred)

    def after_schedule(self) -> None:
        self.scheduler.set_ctx_pair_deferred(frozenset())


def install_ctx_pass_pairing(executor) -> Optional[CtxPassPairer]:
    """Attach a pairer to a two-rank attention-DP disaggregated executor whose model opts in
    (``RuntimeHooks.ctx_pass_pairing``) and whose scheduler chunks context requests."""
    from .scheduler_v2 import KVCacheV2Scheduler

    scheduler = executor.scheduler
    if not (
        runtime_hooks_of(executor.model_engine.model).ctx_pass_pairing
        and isinstance(scheduler, KVCacheV2Scheduler)
        and scheduler.chunking_enabled
        and executor.enable_attention_dp is True
        and executor.kv_cache_transceiver is not None
        and executor.dist.tp_size == 2
        and executor.dist.pp_size == 1
    ):
        return None
    logger.info(f"Context pass pairing: each rank offers its next {DEFAULT_DEPTH} passes")
    return CtxPassPairer(executor, scheduler)
