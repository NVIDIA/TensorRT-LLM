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

"""
Attention Data Parallelism (ADP) abstractions.

Provides RankState and ADPRouter interface for distributing
new requests across ADP ranks.

Protocol:
    1. Each rank builds its local RankState
    2. All ranks exchange RankState via allgather
    3. ADPRouter.route_requests() distributes new requests

Includes:
    - DefaultADPRouter: load-balanced min-heap routing (on a context server optionally by remaining context work,
      with a per-round new-request cap: _ctx_route_knobs)
    - KVCacheAwareADPRouter: cache-aware routing that factors in
      prefix match length from the KV cache radix tree
    - GenSeatADPRouter: opt-in late-binding router for a disaggregated
      generation server that places a generation-only request on a rank only
      when that rank's KV cache fit gate would admit it
"""

from __future__ import annotations

import hashlib
import heapq
import math
import os
import random
import time
from abc import ABC, abstractmethod
from collections import OrderedDict, namedtuple
from dataclasses import MISSING, astuple, dataclass, field, fields, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from tensorrt_llm._torch.retired_env import check_retired_env
from tensorrt_llm.logger import logger

from ... import adp_groups
from ..kv_cache.disagg_gen_fit_gate import DisaggGenFitGate
from ..llm_request import LlmRequestState

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

    from ..executor_request_queue import RequestQueueItem

HeapVal = namedtuple("HeapVal", ["num_tokens", "num_requests", "rank", "request_list"])

# Fair queueing for context admission (TLLM_ADP_CTX_LATE_BIND=<U>, default 0 = off; read identically on every rank,
# set it on the context server only). New requests stay in the waiting queue every rank shares (FCFS) and are bound to
# a rank only while that rank holds fewer than U unstarted context requests (CONTEXT_INIT first chunks: queued, held
# by an admission policy, or parked on a prefix load). A rank that cannot start what it has takes nothing more, so
# work queued behind a long prefill on one rank goes to a rank that will start it.
# Placement only: which rank computes a request and when it is bound; no request's tokens or numerics change.
CTX_LATE_BIND_ENV = "TLLM_ADP_CTX_LATE_BIND"


def ctx_late_bind_slots() -> int:
    """Unstarted context requests a rank may hold under late binding; 0 = late binding off."""
    raw = os.environ.get(CTX_LATE_BIND_ENV, "0") or "0"
    try:
        return max(int(raw), 0)
    except ValueError as exc:
        raise ValueError(
            f"{CTX_LATE_BIND_ENV} must be a non-negative integer, got {raw!r}"
        ) from exc


# Parked requests off the late-bind room (TLLM_ADP_CTX_LATE_BIND_PARK=<P>, default 0 = off; read identically on every
# rank, with TLLM_ADP_CTX_LATE_BIND only): a context request parked on its prefix load or bind
# (DISAGG_GENERATION_TRANS_IN_PROGRESS) takes no late-bind room -- a rank's room is U less its unstarted requests that
# are not parked -- and P bounds only the loads a rank holds parked at once: a rank parking P takes nothing new. So a
# rank whose loads are in flight keeps being bound ready work and each step takes all of it up to the budget (measured
# with in-pass loads off: ranks with U requests parked took nothing, the pool's ctx steps 12.4k tokens against off's
# 18.4k). Placement only: which rank computes a request and when it is bound; no request's tokens or numerics change.
CTX_LATE_BIND_PARK_ENV = "TLLM_ADP_CTX_LATE_BIND_PARK"


def ctx_late_bind_park() -> int:
    """Loads a rank may hold parked under late binding with parked requests off the room; 0 = off (they count)."""
    raw = (os.environ.get(CTX_LATE_BIND_PARK_ENV, "0") or "0").strip()
    try:
        return max(int(raw), 0)
    except ValueError as exc:
        raise ValueError(
            f"{CTX_LATE_BIND_PARK_ENV} must be a non-negative integer, got {raw!r}"
        ) from exc


def is_parked_context(request) -> bool:
    """A context request parked on an asynchronous prefix load or its bind (DISAGG_GENERATION_TRANS_IN_PROGRESS), or
    an unstarted one an external KV pool still prepares (kv_hooks ``ctx_parked``: its lookup or prefix landing)."""
    if request.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS:
        return True
    hooks = _kv_pool_hooks()
    return (
        hooks is not None
        and request.state == LlmRequestState.CONTEXT_INIT
        and request.is_first_context_chunk
        and bool(hooks.ctx_parked(request))
    )


def _kv_pool_hooks():
    """The active KV pool hooks when they implement ``ctx_parked``, else None."""
    from .. import kv_hooks

    hooks = kv_hooks.active()
    return hooks if hooks is not None and hasattr(hooks, "ctx_parked") else None


def is_unstarted_context(request, parked_count: bool = True) -> bool:
    """A context request that has not run a chunk yet (it may hold a claim, an allocation or a parked prefix load).

    A request parked on an asynchronous prefix load is in DISAGG_GENERATION_TRANS_IN_PROGRESS until its load lands
    (KvCacheConnectorManager parks it there and returns it to CONTEXT_INIT), so that state counts too: otherwise a
    rank whose loads are in flight reports no unstarted work and is bound U more. Only a context
    server uses late binding, where nothing else enters that state. `parked_count` False (CTX_LATE_BIND_PARK_ENV):
    a parked request is not counted here -- `late_bind_room` bounds parked loads on their own.
    """
    if is_parked_context(request):
        return parked_count
    return request.state == LlmRequestState.CONTEXT_INIT and request.is_first_context_chunk


def predict_bind_ranks(
    all_rank_states: "list[RankState]", room: Optional[List[int]], items: List[Tuple[int, int]]
) -> Dict[int, int]:
    """The rank a context server's late binding is likely to bind each queued request to (TRTLLM_KV_POOL_EARLY_LOOKUP:
    the rank that looks it up early). ``items``: (queue item id, prompt tokens) in queue order. Each goes, among the
    ranks with late-bind room left (every rank when none has any), to the one of least active tokens, then fewest
    requests -- the balance's key -- with ties by id (TLLM_ADP_ROUTE_TIE_ROTATE's rule), and takes its tokens and one
    room there. A prediction from this round's allgathered states, the same on every rank; the binding itself is the
    router's (a different rank is counted, not corrected)."""
    n = len(all_rank_states)
    if n == 0:
        return {}
    load = [float(s.num_active_tokens) for s in all_rank_states]
    count = [int(s.num_active_requests) for s in all_rank_states]
    left = list(room) if room is not None else [float("inf")] * n  # no room list: no late-bind cap
    out: Dict[int, int] = {}
    for item_id, tokens in items:
        ranks = [r for r in range(n) if left[r] > 0] or list(range(n))
        first = int(item_id) % n
        rank = min(ranks, key=lambda r: (load[r], count[r], (r - first) % n))
        out[int(item_id)] = all_rank_states[rank].rank
        load[rank] += max(int(tokens), 0)
        count[rank] += 1
        left[rank] -= 1
    return out


def late_bind_room(all_rank_states: "list[RankState]", slots: int, park: int = 0) -> List[int]:
    """Per rank, how many new requests it may be bound this round: ``slots`` minus its unstarted context requests;
    with ``park`` (CTX_LATE_BIND_PARK_ENV) those are the unparked ones and a rank holding ``park`` parked takes none."""
    if not park:
        return [max(slots - state.num_unstarted_ctx, 0) for state in all_rank_states]
    return [
        0 if state.num_parked_ctx >= park else max(slots - state.num_unstarted_ctx, 0)
        for state in all_rank_states
    ]


def unplaced_requests(new_requests: List, placement: Dict[int, List]) -> List:
    """The requests of ``new_requests`` that ``placement`` put on no rank, in their original (queue) order."""
    placed = {id(item) for items in placement.values() for item in items}
    return [item for item in new_requests if id(item) not in placed]


# Fit-aware late binding on the generation server (TLLM_ADP_GEN_FIT_BIND=1, default off; read identically on every rank,
# set it on the generation server only, with TLLM_ADP_ROUTE_BY_HELD_KV=1). Today a new generation request is bound to a
# rank at once by the held-KV key and, when that rank's KV pool cannot admit it yet (the gen-init headroom gate), it
# waits there while another rank may have room (in one measured run, of the rank-steps with >= 3 bound requests waiting,
# 66 % had another rank below 0.80 KV utilization). With the knob, every rank reports in the rank-state allgather how
# many KV pages a new request may still take on it (its free pages minus the gate's growth reserve for every request
# holding or waiting for KV there), and a request is bound only to a rank where it fits now -- the held-KV key decides
# among those; a request that fits nowhere stays at the front of the shared waiting queue (arrival order). A request
# left unbound for TLLM_ADP_GEN_FIT_BIND_MAX_ROUNDS placement rounds (default 200, ~10 s of decode steps) reserves the
# rank with the most room: no other request is bound there until it fits and is bound, so the largest requests cannot
# starve behind a stream of smaller ones. A safety net, not a tuning knob: in a trace replay of a measured gen stream
# at 8 % above its rate, gen-wait p90 is 0.90 s without it, 1.50 s at 200
# rounds and 2.55 s at 40, and binding a starving request at once to the roomiest rank was worse still. Placement
# only: which rank decodes a request and when it is bound; no token or numeric changes.
GEN_FIT_BIND_ENV = "TLLM_ADP_GEN_FIT_BIND"
GEN_FIT_BIND_MAX_ROUNDS_ENV = "TLLM_ADP_GEN_FIT_BIND_MAX_ROUNDS"
GEN_FIT_BIND_DEFAULT_MAX_ROUNDS = 200


def gen_fit_bind() -> bool:
    """Whether fit-aware late binding on the generation server is requested (TLLM_ADP_GEN_FIT_BIND=1)."""
    raw = (os.environ.get(GEN_FIT_BIND_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{GEN_FIT_BIND_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


# Pool holds in the held-KV key (TLLM_ADP_ROUTE_HELD_POOL=1, default off; read identically on every rank, generation
# server with TLLM_ADP_ROUTE_BY_HELD_KV=1 only). With the unified KV pool's pull write-back
# (TRTLLM_KV_POOL_GEN_WRITEBACK=pull) a finished request's prompt pages stay on its rank until the movers have pulled
# them (kv_pool gen_side `take`):
# taken pages, but no active request, so the held-KV key saw an empty rank and its lowest-rank tie-break sent every
# idle-round request to rank 0 (in a smoke test rank 0 held 44 finished chains = 162,751 pages, 88.5 % of its FA pool,
# the other 15 ranks none). With the knob each rank reports the KV it holds for the pool (gen_side.held_kv_tokens) in
# the rank-state allgather, and the key counts it beside the active requests' KV -- the mean KV per request that scales
# the KV term stays the active requests' own. Placement only: which rank decodes a request; no token changes.
ROUTE_HELD_POOL_ENV = "TLLM_ADP_ROUTE_HELD_POOL"


def route_held_pool() -> bool:
    """Whether the held-KV key counts the pool's held pages (TLLM_ADP_ROUTE_HELD_POOL=1)."""
    raw = (os.environ.get(ROUTE_HELD_POOL_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{ROUTE_HELD_POOL_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


# Exact ties of the held-KV placement rotate (TLLM_ADP_ROUTE_TIE_ROTATE=1, default off; read identically on every
# rank, generation server with TLLM_ADP_ROUTE_BY_HELD_KV=1 only). Without it a tie -- equal load, held KV and count,
# as every idle rank is -- goes to the lowest rank, so a stretch of single requests that finish before the next one
# comes all go to rank 0 (a smoke test with the pool's holds outside the key: rank 0 held 88.5 % of its pool). With
# it the tie goes to the rank that comes first from (request queue id mod ranks): the same on every rank (the id is
# in the round's shared list), no state, and a stream of single requests goes round robin. Placement only.
ROUTE_TIE_ROTATE_ENV = "TLLM_ADP_ROUTE_TIE_ROTATE"


def route_tie_rotate() -> bool:
    """Whether exact ties of the held-KV placement rotate by request id (TLLM_ADP_ROUTE_TIE_ROTATE=1)."""
    raw = (os.environ.get(ROUTE_TIE_ROTATE_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{ROUTE_TIE_ROTATE_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


def _pool_held_kv_tokens() -> int:
    """The KV tokens this rank holds for the unified pool (kv_pool gen_side), 0 without a generation pool."""
    from ..kv_pool import gen_side

    pool = gen_side.active()
    return int(pool.held_kv_tokens()) if pool is not None else 0


def gen_fit_bind_max_rounds() -> int:
    """Placement rounds a request may stay unbound under fit-aware late binding (0: never forced)."""
    raw = (os.environ.get(GEN_FIT_BIND_MAX_ROUNDS_ENV, "") or "").strip()
    if not raw:
        return GEN_FIT_BIND_DEFAULT_MAX_ROUNDS
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{GEN_FIT_BIND_MAX_ROUNDS_ENV} must be a non-negative integer, got {raw!r}"
        ) from exc
    if value < 0:
        raise ValueError(
            f"{GEN_FIT_BIND_MAX_ROUNDS_ENV} must be a non-negative integer, got {raw!r}"
        )
    return value


@dataclass(frozen=True)
class GenFitCost:
    """What one new generation request costs in a rank's full-attention pages under the gen-init headroom gate (the
    same on every rank: model and scheduler configuration only).

    A request of ``P`` prompt tokens needs ``ceil((P + extra_tokens) / tokens_per_block) + 1`` pages per full-attention
    life cycle (the gate's ``prompt_pages``; ``extra_tokens`` = the draft tokens + the manager's extra allocation
    tokens) and, once admitted, reserves ``growth_pages`` more per life cycle for its growth (``growth_pages``). The
    rank-state room (``RankState.kv_room_pages``) already excludes the new request's own growth reserve, so a request
    fits when its prompt pages are at most the room, and binding it takes its prompt pages plus one growth reserve (the
    next request's own reserve) from the room. Sliding-window pools are counted in requests
    (``RankState.kv_room_slots``).
    """

    tokens_per_block: int
    extra_tokens: int
    growth_pages: int

    def prompt_pages(self, num_tokens: int) -> int:
        tpb = max(int(self.tokens_per_block), 1)
        return -(-(int(num_tokens) + int(self.extra_tokens)) // tpb) + 1

    def bind_pages(self, num_tokens: int) -> int:
        return self.prompt_pages(num_tokens) + int(self.growth_pages)


def gen_fit_room_of_gate(gate, growth_tokens: int) -> Tuple[int, int]:
    """``(kv_room_pages, kv_room_slots)`` of one rank from its gen-init headroom gate (``scheduler_v2._GenInitHeadroom``
    after the requests holding KV and those bound and waiting were committed): the full-attention pages per life cycle
    a new request's prompt may still take after its own growth reserve (the least over the pool groups that hold a
    full-attention life cycle; -1 without such a group), and how many more requests every sliding-window-only pool
    group can take (-1 without one). A negative value from the arithmetic means nothing fits (reported as 0)."""
    big = 1 << 40
    pages = None
    slots = None
    for pg, free in gate.free.items():
        windows = gate.windows[pg]
        avail = int(free) - int(gate.reserve[pg])
        full = sum(1 for w in windows if w is None)
        if full:
            # Pages of the group's sliding life cycles (if any) at their saturated span, then per full life cycle.
            sliding_pages = sum(
                -(-min(big, int(w) + gate.tpb) // gate.tpb) + 1 for w in windows if w is not None
            )
            room = (avail - gate.growth_pages(pg, growth_tokens) - sliding_pages) // full
            pages = room if pages is None else min(pages, room)
        else:
            per_request = gate.prompt_pages(pg, big) + gate.growth_pages(pg, growth_tokens)
            room = avail // max(per_request, 1)
            slots = room if slots is None else min(slots, room)
    return (
        -1 if pages is None else max(int(pages), 0),
        -1 if slots is None else max(int(slots), 0),
    )


@dataclass
class GenFitRound:
    """One placement round's view of fit-aware late binding: every rank's KV room (from the rank-state allgather,
    consumed as requests are bound this round), the per-request page cost, and how many rounds each unbound request
    (by queue item id) has already waited. Every rank builds the same object from the same allgathered states."""

    cost: GenFitCost
    room_pages: List[int]
    room_slots: List[int]
    rounds: Dict[int, int]
    max_rounds: int

    def fits(self, rank: int, num_tokens: int) -> bool:
        """Whether a request of ``num_tokens`` prompt tokens can be admitted on ``rank`` now (unknown room: yes)."""
        pages, slots = self.room_pages[rank], self.room_slots[rank]
        if pages >= 0 and self.cost.prompt_pages(num_tokens) > pages:
            return False
        return slots < 0 or slots >= 1

    def take(self, rank: int, num_tokens: int) -> None:
        """Account a request bound to ``rank`` this round: its prompt pages and one growth reserve, and one slot. A
        known room stays known (at least 0): only the payload's -1 means unknown."""
        if self.room_pages[rank] >= 0:
            self.room_pages[rank] = max(self.room_pages[rank] - self.cost.bind_pages(num_tokens), 0)
        if self.room_slots[rank] >= 0:
            self.room_slots[rank] = max(self.room_slots[rank] - 1, 0)

    def reserve(
        self, ordered: List, counts: List[int], cap: int, room_left: Optional[List[int]]
    ) -> Tuple[Set[int], Set[int]]:
        """``(reserved ranks, starving item ids)`` of this round: every request unbound for ``max_rounds`` rounds or
        more (oldest first) that fits on no rank below ``cap`` now reserves the not yet reserved rank with the most room
        (then the fewest requests, then the lowest rank). A reserved rank takes no other request this round."""
        reserved: Set[int] = set()
        starving: Set[int] = set()
        if self.max_rounds <= 0:
            return reserved, starving
        waiting = [
            (self.rounds.get(_item_id(item), 0), _item_id(item), num_tokens)
            for num_tokens, _, item in ordered
            if self.rounds.get(_item_id(item), 0) >= self.max_rounds
        ]
        for _, key, num_tokens in sorted(waiting, key=lambda w: (-w[0], w[1])):
            starving.add(key)
            open_ranks = [
                r
                for r, count in enumerate(counts)
                if count < cap and (room_left is None or room_left[r] > 0)
            ]
            if any(self.fits(r, num_tokens) for r in open_ranks):
                continue
            best = None
            for rank in open_ranks:
                if rank in reserved:
                    continue
                candidate = (-self.room_pages[rank], counts[rank], rank)
                if best is None or candidate < best:
                    best = candidate
            if best is not None:
                reserved.add(best[2])
        return reserved, starving

    def note_round(self, new_requests: List, placement: Dict[int, List]) -> None:
        """After the round: a bound request forgets its count, an unbound one waited one more round."""
        placed = {id(item) for items in placement.values() for item in items}
        if len(self.rounds) > 100_000:
            self.rounds.clear()  # ids of requests cancelled while waiting never come back; bound the table
        for item in new_requests:
            key = _item_id(item)
            if id(item) in placed:
                self.rounds.pop(key, None)
            else:
                self.rounds[key] = self.rounds.get(key, 0) + 1


def _item_id(req_item) -> int:
    """The queue item's request id (the same on every rank)."""
    return int(getattr(req_item, "id", 0))


#: TLLM_ADP_PLACEMENT_LOG=<N>: rank 0 logs its first N held-KV placement rounds (diagnostic; 0 = off).
_PLACEMENT_LOG = [int(os.environ.get("TLLM_ADP_PLACEMENT_LOG", "0") or "0")]


def _held_kv_tokens(request) -> int:
    """KV tokens a request holds: prompt + generated (``max_beam_num_tokens``); its prompt if that is unknown."""
    num_tokens = getattr(request, "max_beam_num_tokens", None)
    if isinstance(num_tokens, int):
        return num_tokens
    return int(request.py_orig_prompt_len)


def _num_input_tokens(request) -> int:
    """Token count via the cheap num_input_tokens accessor (avoids materializing
    input_token_ids); 0 when request is None."""
    if request is None:
        return 0
    num_input_tokens = getattr(request, "num_input_tokens", None)
    if isinstance(num_input_tokens, int):
        return num_input_tokens
    return len(getattr(request, "input_token_ids", []))


def is_retiring_request(request) -> bool:
    """True if ``request`` has produced its final token and is being torn down."""
    return request.state == LlmRequestState.GENERATION_TO_COMPLETE


def build_active_requests_for_overlap(active_requests):
    """Return ``active_requests`` without the requests that are already retiring."""
    return [req for req in active_requests if not is_retiring_request(req)]


def count_retiring_requests(active_requests) -> int:
    """Count the retiring requests in ``active_requests``."""
    return sum(1 for req in active_requests if is_retiring_request(req))


@dataclass
class RankIterStatsPayload:
    """Per-rank IterationStats payload piggybacked on the ADP allgather."""

    has_iter_stats: int = 0
    iter_stats_iter: int = -1
    num_context_requests: int = 0
    num_ctx_tokens: int = 0
    num_ctx_kv_tokens: int = 0
    num_gen_requests: int = 0
    num_gen_kv_tokens: int = 0
    num_paused_requests: int = 0
    num_paused_kv_tokens: int = 0

    def serialize(self) -> list[int]:
        """Serialize to a flat list for allgather transport."""
        return list(astuple(self))

    @classmethod
    def deserialize(cls, data: list[int]) -> RankIterStatsPayload:
        """Deserialize a flat payload, filling omitted trailing defaults."""
        values = list(data)
        payload_fields = fields(cls)
        if len(values) > len(payload_fields):
            raise ValueError(
                f"RankIterStatsPayload has {len(values)} fields, expected at most "
                f"{len(payload_fields)}"
            )
        for field_info in payload_fields[len(values) :]:
            if field_info.default is not MISSING:
                values.append(field_info.default)
            elif field_info.default_factory is not MISSING:
                values.append(field_info.default_factory())
            else:
                raise ValueError(
                    f"RankIterStatsPayload is missing required field {field_info.name}"
                )
        return cls(*values)


@dataclass
class RankState:
    """Per-rank state information shared via allgather before request assignment.

    Each rank populates its local RankState, then all ranks exchange states
    via allgather. The collected list[RankState] is the input to
    ADPRouter.
    """

    rank: int
    num_active_requests: int = 0
    num_active_tokens: int = 0
    num_retiring_requests: int = 0
    iter_stats: RankIterStatsPayload = field(default_factory=RankIterStatsPayload)
    # KV connector under attention DP (port of #19369): owner-local transfers
    # awaiting response delivery, and whether the local completion poll failed.
    num_connector_transfers: int = 0
    connector_poll_failed: bool = False
    # Unstarted context requests (is_unstarted_context); exchanged only under TLLM_ADP_CTX_LATE_BIND.
    num_unstarted_ctx: int = 0
    # Parked context requests (is_parked_context); exchanged only under TLLM_ADP_CTX_LATE_BIND_PARK (with late binding).
    num_parked_ctx: int = 0
    # Fit-aware late binding (TLLM_ADP_GEN_FIT_BIND): full-attention pages a new request may still take on this rank,
    # and new requests its sliding-window pools may still take (``gen_fit_room_of_gate``); -1 = unknown (no filter).
    # Exchanged only under the knob.
    kv_room_pages: int = -1
    kv_room_slots: int = -1
    # The KV tokens this rank holds for the unified pool (finished requests' pages until their pulls land,
    # gen_side.held_kv_tokens); exchanged only under TLLM_ADP_ROUTE_HELD_POOL.
    pool_held_tokens: int = 0

    def copy_iter_stats_from(self, iter_stats_payload: RankIterStatsPayload | None) -> None:
        if iter_stats_payload is None:
            return
        self.iter_stats = replace(iter_stats_payload)

    def serialize(self) -> list[int]:
        """Serialize to a flat list for allgather transport."""
        late = (
            [self.num_unstarted_ctx] + ([self.num_parked_ctx] if ctx_late_bind_park() else [])
            if ctx_late_bind_slots()
            else []
        )
        fit = [self.kv_room_pages, self.kv_room_slots] if gen_fit_bind() else []
        pool = [self.pool_held_tokens] if route_held_pool() else []
        return [
            self.rank,
            self.num_active_requests,
            self.num_active_tokens,
            self.num_retiring_requests,
            *late,
            *fit,
            *pool,
            *self.iter_stats.serialize(),
            self.num_connector_transfers,
            int(self.connector_poll_failed),
        ]

    @classmethod
    def deserialize(cls, data: list[int]) -> RankState:
        """Deserialize from a flat list received via allgather."""
        values = list(data)
        rank_state_prefix_field_count = 4
        rank_state_fields = fields(cls)[:rank_state_prefix_field_count]
        num_unstarted_ctx = 0
        if ctx_late_bind_slots():
            # Every rank reads the same knob, so the field after the prefix is the unstarted count.
            if len(values) <= rank_state_prefix_field_count:
                raise ValueError(
                    "RankState payload is missing num_unstarted_ctx (TLLM_ADP_CTX_LATE_BIND is set)"
                )
            num_unstarted_ctx = values.pop(rank_state_prefix_field_count)
        num_parked_ctx = 0
        if ctx_late_bind_slots() and ctx_late_bind_park():
            # Every rank reads the same knobs: the parked count follows the unstarted one.
            if len(values) <= rank_state_prefix_field_count:
                raise ValueError(
                    "RankState payload is missing num_parked_ctx (TLLM_ADP_CTX_LATE_BIND_PARK is set)"
                )
            num_parked_ctx = values.pop(rank_state_prefix_field_count)
        kv_room_pages = kv_room_slots = -1
        if gen_fit_bind():
            # Every rank reads the same knob: the two room fields follow the prefix (and the unstarted count).
            if len(values) <= rank_state_prefix_field_count + 1:
                raise ValueError(
                    "RankState payload is missing kv_room_pages / kv_room_slots (TLLM_ADP_GEN_FIT_BIND is set)"
                )
            kv_room_pages = values.pop(rank_state_prefix_field_count)
            kv_room_slots = values.pop(rank_state_prefix_field_count)
        pool_held_tokens = 0
        if route_held_pool():
            # Every rank reads the same knob: the pool's held tokens follow the prefix (and the fields above).
            if len(values) <= rank_state_prefix_field_count:
                raise ValueError(
                    "RankState payload is missing pool_held_tokens (TLLM_ADP_ROUTE_HELD_POOL is set)"
                )
            pool_held_tokens = values.pop(rank_state_prefix_field_count)
        stats_field_count = len(fields(RankIterStatsPayload))
        max_field_count = rank_state_prefix_field_count + stats_field_count + 2
        if len(values) < 1:
            raise ValueError("RankState payload is missing required field rank")
        if len(values) > max_field_count:
            raise ValueError(
                f"RankState payload has {len(values)} fields, expected at most {max_field_count}"
            )
        rank_values = values[:rank_state_prefix_field_count]
        for field_info in rank_state_fields[len(rank_values) :]:
            if field_info.default is not MISSING:
                rank_values.append(field_info.default)
            elif field_info.default_factory is not MISSING:
                rank_values.append(field_info.default_factory())
            else:
                raise ValueError(f"RankState payload is missing required field {field_info.name}")
        stats_end = rank_state_prefix_field_count + stats_field_count
        return cls(
            rank=rank_values[0],
            num_active_requests=rank_values[1],
            num_active_tokens=rank_values[2],
            num_retiring_requests=rank_values[3],
            iter_stats=RankIterStatsPayload.deserialize(
                values[rank_state_prefix_field_count:stats_end]
            ),
            num_connector_transfers=values[stats_end] if len(values) > stats_end else 0,
            connector_poll_failed=bool(values[stats_end + 1])
            if len(values) > stats_end + 1
            else False,
            num_unstarted_ctx=num_unstarted_ctx,
            num_parked_ctx=num_parked_ctx,
            kv_room_pages=kv_room_pages,
            kv_room_slots=kv_room_slots,
            pool_held_tokens=pool_held_tokens,
        )


class ADPRouter(ABC):
    """Abstract interface for distributing new requests across ADP ranks.

    This is an **instance-level** router: it distributes requests across the
    DP ranks within a single instance (e.g., one mpirun job controlling 8 GPUs
    that together form a single logical server).

    In disaggregated serving architectures, a separate higher-level router
    orchestrates traffic across multiple instances (e.g., routing between
    prefill and decode instances). That cross-instance routing is outside
    the scope of this class.

    Interface:
        Input:  list[RankState], list[Request]
        Output: dict[rank, list[Request]]
    """

    needs_prefix_matches: bool = False
    #: Whether ``route_requests`` returns a third element, the requests it did
    #: not place this iteration, which the executor puts back at the head of the
    #: waiting queue.
    defers_requests: bool = False
    #: Fit-aware late binding (TLLM_ADP_GEN_FIT_BIND), installed by the executor on a generation server: the rank's
    #: ``(kv_room_pages, kv_room_slots)`` from its active requests, and the per-request page cost. None: off.
    kv_room_fn = None
    gen_fit: Optional[GenFitCost] = None
    gen_fit_max_rounds: int = 0

    def __init__(self, dist: Distributed, has_seq_slot_headroom: bool = False):
        self.dist = dist
        self.exclude_retiring_requests = has_seq_slot_headroom
        # Fit-aware late binding: placement rounds each unbound request (by queue item id) has stayed unbound. Every
        # rank sees the same rounds, queue and rank states, so every rank keeps the same counts.
        self._gen_fit_rounds: Dict[int, int] = {}

    @classmethod
    def create(
        cls,
        dist: "Distributed",
        has_seq_slot_headroom: bool,
        kv_cache_manager=None,
        attention_dp_config=None,
        async_transfer_manager=None,
        max_total_draft_tokens: int = 0,
        seat_extra: int = 0,
        generation_only_request_type=None,
        enable_attention_dp: bool = True,
    ) -> "ADPRouter":
        """Factory method to create the appropriate ADP router.

        Args:
            dist: Distributed communicator.
            has_seq_slot_headroom: Whether the executor's sequence-slot pool was
                sized with the extra overlap headroom.
            kv_cache_manager: KV cache manager instance (may be None).
            attention_dp_config: AttentionDpConfig instance (may be None).
            async_transfer_manager: PyExecutor's AsyncTransferManager, used by
                KVCacheAwareADPRouter to account for KV-transfer-in-progress
                requests in per-rank load.  Ignored by DefaultADPRouter.
            max_total_draft_tokens: Draft tokens per generation step; read by
                GenSeatADPRouter to size a generation-init's KV demand.
            seat_extra: Generation-only requests a rank may hold beyond its
                regular cap (the ADP prefetch seats); read by GenSeatADPRouter.
            generation_only_request_type: The ``RequestType`` value of a
                generation-only request; read by GenSeatADPRouter.
            enable_attention_dp: Whether the executor routes across attention-DP
                ranks. GenSeatADPRouter is built only then; without attention DP
                ``TLLM_ADP_GEN_ROUTER`` is ignored (no router routes there).

        Returns:
            A GenSeatADPRouter when ``TLLM_ADP_GEN_ROUTER=late3``; else a
            KVCacheAwareADPRouter if config requests it and the
            kv_cache_manager has block reuse enabled; DefaultADPRouter
            otherwise.
        """
        gen_router_config = parse_gen_seat_router_config()
        if gen_router_config is not None and not enable_attention_dp:
            if dist.tp_rank == 0:
                logger.warning(
                    f"{GEN_ROUTER_ENV}={GEN_ROUTER_LATE3} ignored: attention DP is off on this "
                    "executor"
                )
            gen_router_config = None
        if gen_router_config is not None:
            return GenSeatADPRouter(
                dist=dist,
                has_seq_slot_headroom=has_seq_slot_headroom,
                fit_probe=KVCacheManagerV2FitProbe(
                    kv_cache_manager,
                    max_total_draft_tokens=max_total_draft_tokens,
                    growth_tokens=gen_router_config.growth_tokens,
                ),
                config=gen_router_config,
                seat_extra=seat_extra,
                generation_only_request_type=generation_only_request_type,
            )
        if (
            attention_dp_config is not None
            and attention_dp_config.kv_cache_routing_conversation_affinity
        ):
            # Explicit conversation_id -> rank affinity. Independent of the KV
            # cache manager (works with or without block reuse, though it is
            # most beneficial with reuse on), so it is checked before the
            # KV-cache-aware path and takes precedence when both are enabled.
            return ConversationAwareADPRouter(
                dist=dist,
                has_seq_slot_headroom=has_seq_slot_headroom,
                max_sessions=attention_dp_config.kv_cache_routing_max_sessions,
                fair_share_multiplier=attention_dp_config.kv_cache_routing_fair_share_multiplier,
                new_conv_placement=attention_dp_config.kv_cache_routing_new_conv_placement,
            )

        if (
            attention_dp_config is not None
            and attention_dp_config.enable_kv_cache_aware_routing
            and kv_cache_manager is not None
            and kv_cache_manager.enable_block_reuse
        ):
            return KVCacheAwareADPRouter(
                dist=dist,
                has_seq_slot_headroom=has_seq_slot_headroom,
                kv_cache_manager=kv_cache_manager,
                load_balance_weight=attention_dp_config.kv_cache_routing_load_balance_weight,
                match_rate_threshold=attention_dp_config.kv_cache_routing_match_rate_threshold,
                fair_share_multiplier=attention_dp_config.kv_cache_routing_fair_share_multiplier,
                cold_start_warmup=attention_dp_config.kv_cache_routing_cold_start_warmup,
                async_transfer_manager=async_transfer_manager,
                account_for_in_transfer=attention_dp_config.kv_cache_routing_account_for_in_transfer,
            )

        return DefaultADPRouter(dist=dist, has_seq_slot_headroom=has_seq_slot_headroom)

    @abstractmethod
    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        """Create local RankState from current rank's active and new requests.

        Args:
            active_requests: Currently active LlmRequests on this rank.
            new_requests: New requests popped from the waiting queue.

        Returns:
            RankState for this rank, to be serialized and allgathered.
        """
        raise NotImplementedError

    def gather_all_rank_states(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem] | None = None,
        iter_stats_payload: RankIterStatsPayload | None = None,
        num_connector_transfers: int = 0,
        connector_poll_failed: bool = False,
    ) -> list[RankState]:
        """Build local RankState, allgather across DP ranks, return all states.

        Args:
            active_requests: Currently active LlmRequests on this rank.
            new_requests: New requests popped from the waiting queue.
                Currently unused; reserved for future routers that need
                new-request info (e.g. KV-cache-aware routing).
            iter_stats_payload: Completed previous-iteration stats payload to
                piggyback on this allgather, if one is pending.
            num_connector_transfers: Owner-local transfers or completed loads
                awaiting response delivery before their slots can be freed.
            connector_poll_failed: Whether the local completion poll failed;
                all owners must then enter the executor's error vote.
        """
        if self.exclude_retiring_requests:
            active_requests_for_overlap = build_active_requests_for_overlap(active_requests)
            num_retiring_requests = len(active_requests) - len(active_requests_for_overlap)
        else:
            active_requests_for_overlap = active_requests
            num_retiring_requests = 0
        local_state = self.create_rank_state(active_requests_for_overlap, new_requests or [])
        local_state.num_retiring_requests = num_retiring_requests
        room_fn = getattr(self, "kv_room_fn", None)
        if room_fn is not None and gen_fit_bind():
            # Fit-aware late binding: this rank's KV room (every request on it counts, retiring ones still hold pages).
            local_state.kv_room_pages, local_state.kv_room_slots = room_fn(active_requests)
        if ctx_late_bind_slots():
            park = ctx_late_bind_park()
            local_state.num_unstarted_ctx = sum(
                1
                for req in active_requests_for_overlap
                if is_unstarted_context(req, parked_count=not park)
            )
            if park:
                local_state.num_parked_ctx = sum(
                    1 for req in active_requests_for_overlap if is_parked_context(req)
                )
        local_state.copy_iter_stats_from(iter_stats_payload)
        local_state.num_connector_transfers = num_connector_transfers
        local_state.connector_poll_failed = connector_poll_failed
        responses = self.dist.tp_allgather(local_state.serialize())
        return [type(local_state).deserialize(data=resp) for resp in responses]

    @staticmethod
    def _assign_explicit_dp_ranks(
        requests: List["RequestQueueItem"],
        all_ranks_new_requests: Dict[int, List["RequestQueueItem"]],
        all_ranks_num_active_requests: List[int],
        max_num_active_requests: int,
        room_left: Optional[List[int]] = None,
    ) -> List["RequestQueueItem"]:
        """Place requests carrying an explicit ``attention_dp_rank`` on that rank
        (while it is under ``max_num_active_requests``, and under late binding
        while ``room_left`` has room for it) and return the rest for
        load-balanced assignment. Mutates the ``all_ranks_*`` accumulators (and
        ``room_left``) in place. Shared by Default and ConversationAware routers.
        """
        remaining: List["RequestQueueItem"] = []
        for req_item in requests:
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            target_dp_rank = (
                scheduling_params.attention_dp_rank if scheduling_params is not None else None
            )
            if (
                target_dp_rank is not None
                and all_ranks_num_active_requests[target_dp_rank] < max_num_active_requests
                and (room_left is None or room_left[target_dp_rank] > 0)
            ):
                all_ranks_num_active_requests[target_dp_rank] += 1
                all_ranks_new_requests[target_dp_rank].append(req_item)
                if room_left is not None:
                    room_left[target_dp_rank] -= 1
            else:
                remaining.append(req_item)
        return remaining

    @staticmethod
    def _expected_num_active_requests(
        all_ranks_num_active_requests: List[int],
        num_new_requests: int,
        tp_size: int,
        *,
        multiplier: float = 1.0,
        hard_cap: Optional[int] = None,
    ) -> int:
        """Loose per-rank target = ``multiplier * ceil(fair-share)``, floored at the
        busiest rank's current load and optionally capped at ``hard_cap``
        (``max_num_active_requests``). It is the soft cap that bounds per-rank
        assignment so no rank exceeds the returned value -- the ADP padding
        invariant asserted in py_executor._pad_attention_dp_dummy_request.
        """
        fair_share = (
            sum(all_ranks_num_active_requests) + num_new_requests + tp_size - 1
        ) // tp_size
        expected = max(
            math.ceil(multiplier * fair_share),
            max(all_ranks_num_active_requests),
        )
        return min(expected, hard_cap) if hard_cap is not None else expected

    @abstractmethod
    def route_requests(
        self,
        all_rank_states: list[RankState],
        new_requests: list[RequestQueueItem],
        max_num_active_requests: int,
        rank_room: Optional[List[int]] = None,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int]:
        """Assign new requests to ranks based on gathered rank states.

        Args:
            all_rank_states: State of all ranks (from allgather).
            new_requests: New RequestQueueItems to distribute.
            max_num_active_requests: Maximum active requests per rank.
            rank_room: Late binding (TLLM_ADP_CTX_LATE_BIND): at most rank_room[r] new requests go to rank r; a
                request that fits on no rank is left out of the placement (the caller puts it back in the waiting
                queue). None: no such limit.

        Returns:
            Tuple of:
                - dict mapping rank -> list of assigned requests
                - expected_num_active_requests per rank after assignment
        """
        raise NotImplementedError


class DefaultADPRouter(ADPRouter):
    """Default heap-based request router.

    Distributes requests across tensor parallel ranks for attention DP.
    It first tries to assign requests to their target dp_rank (if specified
    and has capacity), then balances the remaining requests across all ranks.

    Algorithm:
        1. Sort requests so non-relaxed (strict dp_rank) requests come first.
        2. For each request with a target_dp_rank, assign it to that rank if
           the rank has not reached max_num_active_requests.
        3. Balance remaining unscheduled requests across ranks using a min-heap
           keyed on (num_active_tokens, num_active_requests), so ranks with
           fewer tokens get more requests. Requests are sorted by token count
           (descending) for better load balancing.

    On a context server (read by ``_ctx_route_knobs``):
    with TLLM_ADP_ROUTE_BY_REMAINING=1 a rank's tokens are the context work its bound requests still have
    (``_remaining_ctx_work``) and a new request counts one chunk, min(prompt, TLLM_ADP_ROUTE_NEW_REQ_TOKENS), since
    its cache hit is known only once its owner looks it up; with TLLM_ADP_NEW_REQ_CAP_PER_RANK=1 no rank takes more
    than ceil(new / open ranks) of a round's new requests while another open rank is below that.
    """

    def __init__(self, dist: Distributed, has_seq_slot_headroom: bool = False):
        super().__init__(dist, has_seq_slot_headroom)
        self._knobs = _ctx_route_knobs()
        if getattr(dist, "rank", 0) != 0:
            return
        if self._knobs.held_kv and self._knobs.by_remaining:
            logger.warning(
                "DefaultADPRouter: TLLM_ADP_ROUTE_BY_HELD_KV ignored: TLLM_ADP_ROUTE_BY_REMAINING "
                "is set (a context-server "
                "knob; held KV is for the generation server)"
            )
        elif self._knobs.held_kv and not getattr(dist, "has_cp_helix", False):
            logger.info(
                "DefaultADPRouter: held-KV placement (TLLM_ADP_ROUTE_BY_HELD_KV): longest new "
                "request first to the rank "
                "of least max(held KV / (cap x mean KV per request), slots used / cap) below max_num_active_requests"
                + (
                    "; held KV counts the KV pool's held pages (TLLM_ADP_ROUTE_HELD_POOL)"
                    if route_held_pool()
                    else ""
                )
                + (
                    "; exact ties rotate by request id (TLLM_ADP_ROUTE_TIE_ROTATE)"
                    if route_tie_rotate()
                    else ""
                )
            )
        if self._knobs.by_remaining or self._knobs.count_cap:
            weight = (
                f", weighed by (K + depth) / K with K = {self._knobs.cost_k}; a new request's chunk at the end of its "
                "prompt"
                if self._knobs.cost_k
                else ""
            )
            logger.info(
                "DefaultADPRouter: route by remaining context work "
                + (
                    f"on (bound requests count the context tokens they still compute{weight}; a new request counts "
                    f"min(prompt, {self._knobs.new_req_tokens}))"
                    if self._knobs.by_remaining
                    else "off"
                )
                + f"; per-round new-request cap per rank {'on' if self._knobs.count_cap else 'off'} "
                "(TLLM_ADP_ROUTE_BY_REMAINING, TLLM_ADP_NEW_REQ_CAP_PER_RANK)"
            )
        if self._knobs.claim_cap:
            logger.warning(
                "DefaultADPRouter: TLLM_ADP_NEW_CLAIM_CAP_PER_RANK set but without effect: it "
                "needs per-rank prefix matches, "
                "which only KVCacheAwareADPRouter (attention_dp_config.enable_kv_cache_aware_routing) gathers"
            )

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        if self.dist.has_cp_helix:
            num_active_tokens = sum(req.total_input_len_cp for req in active_requests)
        elif self._knobs.by_remaining:
            num_active_tokens = sum(
                _remaining_ctx_work(req, self._knobs.cost_k) for req in active_requests
            )
        elif self._knobs.held_kv:
            num_active_tokens = sum(_held_kv_tokens(req) for req in active_requests)
        else:
            num_active_tokens = sum(req.py_orig_prompt_len for req in active_requests)
        pool_held = (
            _pool_held_kv_tokens()
            if self._knobs.held_kv and not self._knobs.by_remaining and route_held_pool()
            else 0
        )
        return RankState(
            rank=self.dist.tp_rank,
            num_active_requests=len(active_requests),
            num_active_tokens=num_active_tokens,
            pool_held_tokens=pool_held,
        )

    def route_requests(
        self,
        all_rank_states: list[RankState],
        new_requests: list[RequestQueueItem],
        max_num_active_requests: int,
        rank_room: Optional[List[int]] = None,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int]:
        tp_size = len(all_rank_states)
        all_ranks_new_requests: Dict[int, List[RequestQueueItem]] = {
            s.rank: [] for s in all_rank_states
        }
        all_ranks_num_active_requests = [s.num_active_requests for s in all_rank_states]
        all_ranks_num_active_tokens = [s.num_active_tokens for s in all_rank_states]
        room_left = list(rank_room) if rank_room is not None else None

        def get_relax_value(req_item):
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            if scheduling_params is None or scheduling_params.attention_dp_rank is None:
                return True
            val = scheduling_params.attention_dp_relax
            return True if val is None else val

        sorted_requests = sorted(new_requests, key=get_relax_value)

        remaining_unscheduled = self._assign_explicit_dp_ranks(
            sorted_requests,
            all_ranks_new_requests,
            all_ranks_num_active_requests,
            max_num_active_requests,
            room_left,
        )

        num_new_requests_all_ranks = len(remaining_unscheduled)
        # Cap at max_num_active_requests so the per-rank target never
        # exceeds what the rank can physically schedule.
        expected_num_active_requests = self._expected_num_active_requests(
            all_ranks_num_active_requests,
            num_new_requests_all_ranks,
            tp_size,
            hard_cap=max_num_active_requests,
        )

        if self._knobs.held_kv and not self._knobs.by_remaining and not self.dist.has_cp_helix:
            fit = None
            if self.gen_fit is not None and gen_fit_bind():
                fit = GenFitRound(
                    cost=self.gen_fit,
                    room_pages=[s.kv_room_pages for s in all_rank_states],
                    room_slots=[s.kv_room_slots for s in all_rank_states],
                    rounds=self._gen_fit_rounds,
                    max_rounds=self.gen_fit_max_rounds,
                )
            pool_held = [s.pool_held_tokens for s in all_rank_states] if route_held_pool() else None
            placed = self._place_by_held_kv(
                remaining_unscheduled,
                all_ranks_new_requests,
                all_ranks_num_active_requests,
                all_ranks_num_active_tokens,
                max_num_active_requests,
                expected_num_active_requests,
                room_left,
                fit=fit,
                pool_held=pool_held,
            )
            if fit is not None:
                fit.note_round(remaining_unscheduled, placed[0])
            self._log_placement_round(
                new_requests,
                remaining_unscheduled,
                all_rank_states,
                all_ranks_num_active_requests,
                all_ranks_num_active_tokens,
                placed[0],
                pool_held,
            )
            return placed

        all_ranks_new_requests = self._balance_requests_across_ranks(
            remaining_unscheduled,
            all_ranks_new_requests,
            all_ranks_num_active_requests,
            all_ranks_num_active_tokens,
            expected_num_active_requests,
            room_left,
        )

        return all_ranks_new_requests, expected_num_active_requests

    def _log_placement_round(
        self, new_requests, unscheduled, all_rank_states, counts, tokens, placement, pool_held=None
    ) -> None:
        """TLLM_ADP_PLACEMENT_LOG=<N> (diagnostic, default 0): rank 0 logs the first N placement rounds of the
        generation-server placement (held KV): each new request's token count and each rank's (count, held KV tokens)
        before it."""
        if _PLACEMENT_LOG[0] <= 0 or not unscheduled or getattr(self.dist, "rank", 0) != 0:
            return
        _PLACEMENT_LOG[0] -= 1
        new_tokens = [_num_input_tokens(item.request) for item in unscheduled]
        logger.info(
            f"ADP placement round: {len(new_tokens)} new ({len(new_requests) - len(unscheduled)} "
            f"with an explicit rank), "
            f"tokens {sorted(new_tokens, reverse=True)[:16]} (sum {sum(new_tokens)}); before: counts {counts} held KV "
            f"{tokens}"
            + (f" pool held KV {pool_held}" if pool_held is not None else "")
            + f"; placed counts {[len(placement[s.rank]) for s in all_rank_states]}"
        )

    @staticmethod
    def _place_by_held_kv(
        new_requests: List,
        all_ranks_new_requests: Dict[int, List],
        all_ranks_num_active_requests: List[int],
        all_ranks_num_active_tokens: List[int],
        max_num_active_requests: int,
        expected_num_active_requests: int,
        room_left: Optional[List[int]] = None,
        fit: Optional["GenFitRound"] = None,
        pool_held: Optional[List[int]] = None,
        tie_rotate: Optional[bool] = None,
    ) -> Tuple[Dict[int, List], int]:
        """Held-KV placement (TLLM_ADP_ROUTE_BY_HELD_KV) of the requests without an explicit rank: balance the binding
        one of a rank's two resources, its KV and its request slots.

        Load of rank r after taking a request of x tokens = max((held[r] + x) / (cap * m), (count[r] + 1) / cap), with
        cap = ``max_num_active_requests`` and m = the mean KV per request over the held and this round's new requests
        (cap * m = what a full rank holds on average). Requests go longest first (stable on ties) to the rank of
        smallest (load, held, count, rank) whose count is below cap (and with late-binding room). While requests are
        small the slot term decides (every rank keeps taking its share of the stream, so no rank keeps free slots for
        the large requests that come later: a gated-fill overflow); large requests go by KV.
        Only the round's own requests and the ranks' current state are used; the context-server per-round count cap
        (TLLM_ADP_NEW_REQ_CAP_PER_RANK) does not apply here. Returns the placement and the expected per-rank count: at
        least every rank's count after it (the padding invariant).

        ``fit`` (TLLM_ADP_GEN_FIT_BIND): a rank is a candidate for a request only where the request fits now
        (``GenFitRound.fits``: its prompt pages within the rank's KV room and a sliding-window slot left; a rank whose
        room is unknown always fits), and binding takes the request's pages and a slot from that rank's room. A request
        that fits on no rank is left unplaced (the caller puts it back in the waiting queue). A request unbound for
        ``max_rounds`` rounds that fits nowhere reserves the rank with the most room (``GenFitRound.reserve``): no other
        request is bound there until it fits there (or elsewhere) and is bound.

        ``pool_held`` (TLLM_ADP_ROUTE_HELD_POOL): per rank the KV tokens it holds for the unified pool (pull
        write-back). They count in each rank's held KV -- in the load and its tie-break -- but not in the mean KV per
        request (they are no request): an idle rank holding pool pages is no longer an empty rank.

        ``tie_rotate`` (TLLM_ADP_ROUTE_TIE_ROTATE; None: the env): an exact tie of (load, held, count) goes to the rank
        first from the request's queue id mod the ranks, not to the lowest rank.
        """
        rotate = route_tie_rotate() if tie_rotate is None else bool(tie_rotate)
        counts = list(all_ranks_num_active_requests)
        held = list(all_ranks_num_active_tokens)
        pool = list(pool_held) if pool_held is not None else [0] * len(held)
        for rank, placed in all_ranks_new_requests.items():
            held[rank] += sum(_num_input_tokens(item.request) for item in placed)
        ordered = sorted(
            (
                (_num_input_tokens(item.request), position, item)
                for position, item in enumerate(new_requests)
            ),
            key=lambda entry: (-entry[0], entry[1]),
        )
        cap = max(int(max_num_active_requests), 1)
        mean_kv = (sum(held) + sum(entry[0] for entry in ordered)) / max(
            sum(counts) + len(ordered), 1
        )
        full_kv = cap * max(mean_kv, 1.0)
        reserved, starving = (
            fit.reserve(ordered, counts, cap, room_left) if fit is not None else (set(), set())
        )
        for num_tokens, _, req_item in ordered:
            best = None
            open_ranks = False
            may_use_reserved = _item_id(req_item) in starving
            first = _item_id(req_item) % len(counts) if rotate and counts else 0
            for rank, count in enumerate(counts):
                if count >= cap or (room_left is not None and room_left[rank] <= 0):
                    continue
                open_ranks = True
                if fit is not None and (
                    not fit.fits(rank, num_tokens) or (rank in reserved and not may_use_reserved)
                ):
                    continue
                kv = held[rank] + pool[rank]
                key = (
                    max((kv + num_tokens) / full_kv, (count + 1) / cap),
                    kv,
                    count,
                    (rank - first) % len(counts),
                    rank,
                )
                if best is None or key < best:
                    best = key
            if best is None and fit is not None and open_ranks:
                continue  # fits nowhere yet (or only on a reserved rank): stays unbound, back to the waiting queue
            if best is None:
                if room_left is not None or fit is not None:
                    break  # late binding: no rank has room; the caller puts the rest back in the waiting queue
                raise RuntimeError(
                    f"held-KV placement: no rank below max_num_active_requests ({max_num_active_requests}) for "
                    f"{len(new_requests)} new requests (counts {counts})"
                )
            rank = best[-1]
            all_ranks_new_requests[rank].append(req_item)
            counts[rank] += 1
            held[rank] += num_tokens
            if room_left is not None:
                room_left[rank] -= 1
            if fit is not None:
                fit.take(rank, num_tokens)
        return all_ranks_new_requests, max(expected_num_active_requests, max(counts))

    def _balance_requests_across_ranks(
        self,
        new_requests: List,
        all_ranks_new_requests: Dict[int, List],
        all_ranks_num_active_requests: List[int],
        all_ranks_num_active_tokens: List[int],
        expected_num_active_requests: int,
        room_left: Optional[List[int]] = None,
    ) -> Dict[int, List]:
        """Balance requests across ranks for attention DP.

        Uses a heap-based algorithm to distribute requests evenly across ranks,
        prioritizing ranks with fewer tokens for better load balancing.

        Args:
            new_requests: List of new requests to distribute.
            all_ranks_new_requests: Dict mapping rank to list of already assigned
                requests (will be extended in-place).
            all_ranks_num_active_requests: Number of active requests per rank.
            all_ranks_num_active_tokens: Number of active tokens per rank.
            expected_num_active_requests: Target number of active requests per rank.
            room_left: Late binding: new requests each rank may still take (mutated); a rank without room takes
                none, and requests left when no rank has room are not placed.

        Returns:
            Updated all_ranks_new_requests dict with new requests distributed.
        """
        if not new_requests:
            return all_ranks_new_requests

        all_ranks_new_requests_heap = [
            HeapVal(all_ranks_num_active_tokens[tp_rank], val, tp_rank, [])
            for tp_rank, val in enumerate(all_ranks_num_active_requests)
        ]

        all_ranks_new_requests_heap = [
            val
            for val in all_ranks_new_requests_heap
            if val.num_requests < expected_num_active_requests
            and (room_left is None or room_left[val.rank] > 0)
        ]

        all_ranks_new_scheduled_requests = {
            val.rank: val.request_list for val in all_ranks_new_requests_heap
        }

        heapq.heapify(all_ranks_new_requests_heap)

        counted = [(self._new_request_tokens(item.request), item) for item in new_requests]
        counted.sort(key=lambda item: item[0], reverse=True)

        # Per-round cap (TLLM_ADP_NEW_REQ_CAP_PER_RANK): a rank at the cap waits in `capped` until every open rank is.
        cap = None
        if self._knobs.count_cap and all_ranks_new_requests_heap:
            cap = -(-len(counted) // len(all_ranks_new_requests_heap))
        capped = []
        for token_count, req_item in counted:
            if not all_ranks_new_requests_heap and capped:
                # Every open rank is at the cap: lift it for the rest of this round.
                for val in capped:
                    heapq.heappush(all_ranks_new_requests_heap, val)
                capped, cap = [], None
            if room_left is not None and not all_ranks_new_requests_heap:
                break  # late binding: no rank has room; the rest go back to the waiting queue
            val = heapq.heappop(all_ranks_new_requests_heap)
            val = val._replace(
                num_tokens=val.num_tokens + token_count,
                num_requests=val.num_requests + 1,
            )

            val.request_list.append(req_item)
            if room_left is not None:
                room_left[val.rank] -= 1
            if val.num_requests < expected_num_active_requests and (
                room_left is None or room_left[val.rank] > 0
            ):
                if cap is not None and len(val.request_list) >= cap:
                    capped.append(val)
                else:
                    heapq.heappush(all_ranks_new_requests_heap, val)

        for rank, reqs in all_ranks_new_scheduled_requests.items():
            all_ranks_new_requests[rank].extend(reqs)

        return all_ranks_new_requests

    def _new_request_tokens(self, request) -> float:
        """A new request's weight in the balance: its prompt, or by remaining work one chunk of it (see the class).

        With TLLM_ADP_ROUTE_COST_K the chunk is weighed at the END of the prompt, depth = prompt - chunk: a continuation
        turn's prefix comes from the cache and only its tail is computed, so on a model with full-attention layers a
        new 8k chunk of a 500k prompt costs ~(K + 500k) / K times a fresh one. Uses only the prompt length (known at
        routing); the real remaining work replaces it once the owner rank has looked the prefix up (by remaining)."""
        tokens = _num_input_tokens(request)
        if not self._knobs.by_remaining:
            return tokens
        chunk = min(tokens, self._knobs.new_req_tokens)
        return _ctx_work(chunk, tokens - chunk, self._knobs.cost_k)


def _ctx_route_knobs() -> SimpleNamespace:
    """The routers' opt-in context-server knobs, all default off and read identically on every rank (DefaultADPRouter
    reads the count cap, by-remaining, its new-request tokens and K; the claim cap needs KVCacheAwareADPRouter's
    per-rank matches).

    TLLM_ADP_NEW_REQ_CAP_PER_RANK=1    no rank takes more than ceil(new / eligible ranks) of a round's new requests
                                       while another eligible rank is below that (ported to this
                                       router).
    TLLM_ADP_NEW_CLAIM_CAP_PER_RANK=1  when the best-scoring rank would claim more matched prefix tokens this round than
                                       ceil(total / eligible ranks), take the best-scoring rank that stays within it
                                       among those whose match is within one block of the best one's (reuse is never
                                       given up). A first chunk's claim costs host time per matched block on its rank,
                                       and under attention DP every rank waits for
                                       the slowest.
    TLLM_ADP_ROUTE_BY_REMAINING=1      a rank's load is the context tokens its bound requests still have to compute, not
                                       their prompts (ported to this router).
    TLLM_ADP_ROUTE_COST_K=<K>          with the above, remaining tokens weigh (K + their mean depth) / K, the equal-cost
                                       chunking model (K = TLLM_V2_CTX_COST_KV_OFFSET), here and in the new-request
                                       score (DefaultADPRouter: a new request's chunk sits at the end of its prompt).
    TLLM_ADP_ROUTE_NEW_REQ_TOKENS=<N>  DefaultADPRouter by remaining: a new request counts min(prompt, N), default 8192
                                       (one chunk; its cache hit is unknown until its owner looks it
                                       up).
    TLLM_ADP_ROUTE_BY_HELD_KV=1        (generation server) held-KV placement (``_place_by_held_kv``): a rank's load is
                                       the larger of its KV (prompt + generated of its active requests, plus the
                                       request) over cap x the mean KV per request and its slots used over cap (cap =
                                       max active requests per rank); longest new request first to the least-loaded
                                       rank. Yields to TLLM_ADP_ROUTE_BY_REMAINING (context servers).
    """
    env = os.environ.get
    cost_k = int(env("TLLM_ADP_ROUTE_COST_K", "0") or "0")
    return SimpleNamespace(
        count_cap=env("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "0") == "1",
        claim_cap=env("TLLM_ADP_NEW_CLAIM_CAP_PER_RANK", "0") == "1",
        by_remaining=env("TLLM_ADP_ROUTE_BY_REMAINING", "0") == "1",
        held_kv=env("TLLM_ADP_ROUTE_BY_HELD_KV", "0") == "1",
        cost_k=max(cost_k, 0),
        new_req_tokens=max(int(env("TLLM_ADP_ROUTE_NEW_REQ_TOKENS", "8192") or "8192"), 1),
    )


def _ctx_work(tokens: float, depth: float, cost_k: int) -> float:
    """Context work of ``tokens`` new tokens after ``depth`` cached ones: the tokens, or with ``cost_k`` > 0 the tokens
    weighed by (K + their mean depth) / K."""
    if tokens <= 0:
        return 0.0
    if cost_k <= 0:
        return float(tokens)
    return tokens * (cost_k + depth + tokens / 2.0) / cost_k


def _remaining_ctx_work(req, cost_k: int) -> int:
    """Context work a bound request still has: 0 unless it is in CONTEXT_INIT, else its prompt past the cached prefix
    and the chunks already run (``_ctx_work`` with ``cost_k``). With an external KV pool (kv_hooks ``ctx_parked``)
    an unstarted request the pool still prepares counts 0, as a connector's load in DISAGG_GENERATION_TRANS_IN_PROGRESS
    does, and a prefix the pool landed for it (``held_prompt_tokens``) counts as cached."""
    if req.state != LlmRequestState.CONTEXT_INIT:
        return 0
    done = max(req.context_current_position, req.cached_tokens)
    hooks = _kv_pool_hooks() if done == 0 and req.is_first_context_chunk else None
    if hooks is not None:
        if hooks.ctx_parked(req):
            return 0
        held = getattr(hooks, "held_prompt_tokens", None)
        done = int(held(req)) if held is not None else 0
    return int(_ctx_work(max(req.py_orig_prompt_len - done, 0), done, cost_k))


class KVCacheAwareADPRouter(ADPRouter):
    """KV cache-aware request router for attention data parallelism.

    Routes requests considering both load balance and KV cache prefix match
    length on each rank. When a request's prefix is already cached on a rank,
    that rank is preferred to avoid redundant prefill computation.

    Scoring: score(rank, request) = effective_tokens + β * normalized_load
    where:
        effective_tokens  = input_tokens - prefix_match_length
        normalized_load   = rank_active_tokens / max(total_active_tokens, req_tokens) * req_tokens
    Lower score = better rank.

    The load term is normalized by the total active tokens across eligible
    ranks (floored at req_tokens) so that both terms remain on the same
    scale regardless of absolute load levels.

    Requires a KV cache manager with enable_block_reuse=True.
    Falls back to load-based routing when no cache hits exist.
    """

    needs_prefix_matches: bool = True

    def __init__(
        self,
        dist: "Distributed",
        kv_cache_manager,
        has_seq_slot_headroom: bool = False,
        load_balance_weight: float = 1.0,
        match_rate_threshold: float = 0.1,
        fair_share_multiplier: float = 2.0,
        cold_start_warmup: bool = False,
        async_transfer_manager=None,
        account_for_in_transfer: bool = False,
    ):
        super().__init__(dist, has_seq_slot_headroom=has_seq_slot_headroom)
        self.kv_cache_manager = kv_cache_manager
        self.load_balance_weight = load_balance_weight
        self.match_rate_threshold = match_rate_threshold
        self.fair_share_multiplier = fair_share_multiplier
        self._all_ranks_prefix_matches: List[Dict[int, int]] = []
        # Attention-DP groups (adp_groups): route over groups; 1 = stock.
        self._group_tp = adp_groups.group_attn_tp(getattr(self.dist, "mapping", None))
        # Cold-start warmup: ranks (groups) not yet targeted through this router.
        # Empty set disables warmup; see ``route_requests``.
        n_units = (
            adp_groups.dp_size(self.dist.mapping)
            if self._group_tp > 1
            else self.dist.mapping.dp_size
        )
        self._pending_warmup_ranks: Set[int] = set(range(n_units)) if cold_start_warmup else set()
        # Requests still sending KV to GEN are invisible in active_requests;
        # when ``account_for_in_transfer`` is True, fold them back in via the
        # transfer manager (see create_rank_state). Disabled by default
        # because counting them inflates num_active_requests reported to the
        # inference loop, which then skips the idle-fetch wait and yields
        # empty fetch cycles.
        self.account_for_in_transfer = account_for_in_transfer
        self.async_transfer_manager = async_transfer_manager
        #: Intra-worker shared L1 (TRTLLM_KV_L1_PEER; set by the executor once every rank mapped the others' KV
        #: pools): a prefix cached on any rank of the worker is reachable from every rank, so every rank is scored
        #: with the worker-wide (max over ranks) match and the load term decides; among equal scores the rank with
        #: the least to copy (the donor itself first) wins. False: the scoring above, unchanged.
        self.peer_l1_scoring = False
        #: With it: reach(request item, worker-wide match, rank's own match) -> the match to score the rank with,
        #: the worker-wide one only when a peer load would be routed for it (`L1PeerService.reach`); None: always.
        self.peer_l1_reach = None
        #: With it: timer(phase, seconds, items) of the prefix probes and their allgather (`PeerStats.add_phase`).
        self.peer_l1_timer = None

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        # Remaining-to-compute tokens for a live request (net of KV cache
        # hits), matching the (req_tokens - match_len) scale used by
        # route_requests scoring.
        knobs = _ctx_route_knobs()

        def _active_tokens(req) -> int:
            if self.dist.has_cp_helix:
                return max(req.total_input_len_cp - req.cached_tokens, 0)
            if knobs.by_remaining:
                return _remaining_ctx_work(req, knobs.cost_k)
            return max(req.py_orig_prompt_len - req.cached_tokens, 0)

        num_active_tokens = sum(_active_tokens(req) for req in active_requests)
        n_active_for_state = len(active_requests)

        # Fold in requests mid KV-transfer to GEN; they are removed from
        # active_requests but still counted as per-rank load. Gated behind
        # ``account_for_in_transfer`` because the inflated active count
        # makes the inference loop's idle-fetch wait expire even when no
        # request is actually runnable, causing empty fetch cycles.
        if self.account_for_in_transfer and self.async_transfer_manager is not None:
            in_transfer = self.async_transfer_manager.requests_in_transfer()
            num_active_tokens += sum(_active_tokens(r) for r in in_transfer.values())
            n_active_for_state += len(in_transfer)

        return RankState(
            rank=self.dist.tp_rank,
            num_active_requests=n_active_for_state,
            num_active_tokens=num_active_tokens,
        )

    def gather_prefix_matches(
        self,
        new_requests: list[RequestQueueItem],
    ) -> None:
        """Probe local radix tree for each new request, allgather across ranks.

        Populates self._all_ranks_prefix_matches for use by route_requests.
        Must be called after new_requests are available and before route_requests.
        """
        timer = self.peer_l1_timer
        started = time.perf_counter() if timer is not None else 0.0
        local_matches: list[int] = []
        for index, req_item in enumerate(new_requests):
            req = req_item.request
            if req is None:
                local_matches.extend([req_item.id, 0])
                continue
            input_tokens = getattr(req, "input_token_ids", None) or []
            probe_tokens = input_tokens[:-1] if len(input_tokens) > 1 else []
            lora_config = getattr(req, "lora_config", None)
            lora_task_id = lora_config.task_id if lora_config is not None else None
            # cache_salt scopes block reuse on the backend; passing None for
            # non-salted requests is a no-op.
            cache_salt = getattr(req, "cache_salt", None)
            match_len = self.kv_cache_manager.probe_prefix_match_length(
                probe_tokens,
                lora_task_id,
                cache_salt=cache_salt,
            )
            local_matches.extend([req_item.id, match_len])

        probed = time.perf_counter() if timer is not None else 0.0
        all_data = self.dist.tp_allgather(local_matches)
        if timer is not None:
            timer("probe", probed - started, len(new_requests))
            timer("allgather", time.perf_counter() - probed)

        if self._group_tp > 1:
            # One table per group (its first rank's), indexed like the group route states.
            all_data = adp_groups.collapse(list(all_data), self._group_tp)
        self._all_ranks_prefix_matches = []
        for rank_data in all_data:
            matches: Dict[int, int] = {}
            for i in range(0, len(rank_data), 2):
                matches[rank_data[i]] = rank_data[i + 1]
            self._all_ranks_prefix_matches.append(matches)

    def _score_rank(
        self,
        req_tokens: int,
        match_len: int,
        rank_active_tokens: float,
        load_denom: float,
    ) -> float:
        """Score a candidate rank for a request (lower is better).

        Args:
            req_tokens: Total input tokens of the request.
            match_len: Prefix match length on this rank's radix tree.
            rank_active_tokens: Active tokens currently on this rank.
            load_denom: Normalization denominator for the load term.

        Returns:
            Score combining cache miss cost and load penalty.
        """
        effective = req_tokens - match_len
        normalized_load = rank_active_tokens / load_denom * req_tokens
        return effective + self.load_balance_weight * normalized_load

    @staticmethod
    def _prefix_fingerprint(token_ids, num_tokens: int = 64) -> tuple:
        """Return a hashable fingerprint from the first num_tokens tokens.

        Requests sharing the same fingerprint likely belong to the same
        conversation / prefix group and benefit from being routed to the
        same rank.
        """
        if not token_ids:
            return ()
        return tuple(token_ids[:num_tokens])

    def _match_len(self, rank: int, req_id: int) -> int:
        matches = self._all_ranks_prefix_matches
        return matches[rank].get(req_id, 0) if rank < len(matches) else 0

    def route_requests(
        self,
        all_rank_states: list[RankState],
        new_requests: list[RequestQueueItem],
        max_num_active_requests: int,
        rank_room: Optional[List[int]] = None,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int]:
        tp_size = len(all_rank_states)
        all_ranks_new_requests: Dict[int, List[RequestQueueItem]] = {
            s.rank: [] for s in all_rank_states
        }
        all_ranks_num_active_requests = [s.num_active_requests for s in all_rank_states]
        all_ranks_num_active_tokens = [float(s.num_active_tokens) for s in all_rank_states]
        # Late binding (TLLM_ADP_CTX_LATE_BIND): new requests each rank may still take this round.
        room_left = list(rank_room) if rank_room is not None else None

        def get_relax_value(req_item):
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            if scheduling_params is None or scheduling_params.attention_dp_rank is None:
                return True
            val = scheduling_params.attention_dp_relax
            return True if val is None else val

        sorted_requests = sorted(new_requests, key=get_relax_value)
        knobs = _ctx_route_knobs()
        cost_k = knobs.cost_k if knobs.by_remaining else 0

        # Strict ``attention_dp_rank`` is honoured first; relaxed requests
        # fall back to the smallest unwarmed rank until every rank has been
        # targeted, seeding the shared system prompt before scoring would
        # otherwise pin all traffic to the first warm rank.
        remaining_unscheduled = []
        for req_item in sorted_requests:
            scheduled = False
            target_dp_rank = None
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            if scheduling_params is not None:
                target_dp_rank = scheduling_params.attention_dp_rank
            if target_dp_rank is None and self._pending_warmup_ranks:
                # Smallest-first: deterministic across DP ranks.
                target_dp_rank = min(self._pending_warmup_ranks)
            if (
                target_dp_rank is not None
                and all_ranks_num_active_requests[target_dp_rank] < max_num_active_requests
                and (room_left is None or room_left[target_dp_rank] > 0)
            ):
                all_ranks_num_active_requests[target_dp_rank] += 1
                if room_left is not None:
                    room_left[target_dp_rank] -= 1
                # Keep token tally in sync with the soft-balancing phase.
                matched = self._match_len(target_dp_rank, req_item.id)
                effective = max(_num_input_tokens(req_item.request) - matched, 0)
                if knobs.cost_k and knobs.by_remaining:
                    effective = _ctx_work(effective, matched, knobs.cost_k)
                all_ranks_num_active_tokens[target_dp_rank] += effective
                scheduled = True
                all_ranks_new_requests[target_dp_rank].append(req_item)
                # Only mark a rank as warmed once a request actually landed
                # there; saturated picks stay pending for a later call.
                self._pending_warmup_ranks.discard(target_dp_rank)

            if not scheduled:
                remaining_unscheduled.append(req_item)

        # Group requests by prefix fingerprint so related turns of the same
        # conversation see each other's load-tracker updates; longer ISL
        # first within a group.
        def _sort_key(req_item):
            tokens = getattr(req_item.request, "input_token_ids", []) if req_item.request else []
            return (self._prefix_fingerprint(tokens), -len(tokens))

        remaining_unscheduled = sorted(remaining_unscheduled, key=_sort_key)

        # Loose cap at fair_share_multiplier * ceil(total / tp_size): safety
        # net against runaway concentration, still loose enough that cache
        # affinity wins in the common case.  Hard-cap additionally at
        # max_num_active_requests so the per-rank target never exceeds what
        # the rank can physically schedule (matches DefaultADPRouter).
        num_new_requests_all_ranks = len(remaining_unscheduled)
        expected_num_active_requests = self._expected_num_active_requests(
            all_ranks_num_active_requests,
            num_new_requests_all_ranks,
            tp_size,
            multiplier=self.fair_share_multiplier,
            hard_cap=max_num_active_requests,
        )
        eligible_ranks = [
            rank
            for rank in range(tp_size)
            if all_ranks_num_active_requests[rank] < expected_num_active_requests
            and (room_left is None or room_left[rank] > 0)
        ]

        # Opt-in per-round spreading of new requests and of their prefix claims (see _ctx_route_knobs).
        round_new = [0] * tp_size
        round_claim = [0] * tp_size
        count_cap = claim_cap = None
        if eligible_ranks and knobs.count_cap:
            count_cap = -(-len(remaining_unscheduled) // len(eligible_ranks))
        if eligible_ranks and knobs.claim_cap:
            total_claim = sum(
                max(self._match_len(r, item.id) for r in eligible_ranks)
                for item in remaining_unscheduled
            )
            claim_cap = -(-total_claim // len(eligible_ranks))
        block = getattr(self.kv_cache_manager, "tokens_per_block", 32) or 32

        for req_item in remaining_unscheduled:
            if not eligible_ranks:
                break

            req_tokens = _num_input_tokens(req_item.request)
            req_id = req_item.id

            # Shuffle eligible ranks per decision so score ties fall to a
            # uniform random pick instead of "lowest index wins" (which
            # starves high-index ranks during cold start).  Seed with
            # req_id so every TP rank produces the same permutation --
            # route_requests runs locally on every rank with no broadcast,
            # so divergence would deadlock the distributed protocol.
            iter_ranks = list(eligible_ranks)
            random.Random(req_id).shuffle(iter_ranks)
            if count_cap is not None:
                below = [r for r in iter_ranks if round_new[r] < count_cap]
                iter_ranks = (
                    below or iter_ranks
                )  # every rank capped: the cap is lifted for this request
            best_rank = iter_ranks[0]
            best_score = float("inf")

            # Normalize per-rank active_tokens by the total load across
            # eligible ranks (floored to req_tokens to avoid ~0 division),
            # so the load penalty is scale-invariant.
            total_load = sum(all_ranks_num_active_tokens[r] for r in eligible_ranks)
            load_denom = max(total_load, float(req_tokens))

            # Per-rank prefix match lengths, reused by gate + scoring +
            # post-decision bookkeeping.
            match_lens = {r: self._match_len(r, req_id) for r in eligible_ranks}
            # The match each rank is scored with: its own, or under the shared L1 the
            # worker-wide one (any rank, eligible or not, can be the donor).
            score_lens = match_lens
            copy_tokens = None
            if self.peer_l1_scoring:
                worker_match = max(
                    (
                        self._match_len(r, req_id)
                        for r in range(len(self._all_ranks_prefix_matches))
                    ),
                    default=0,
                )
                reach = self.peer_l1_reach
                score_lens = {
                    r: max(
                        match_lens[r],
                        reach(req_item, worker_match, match_lens[r]) if reach else worker_match,
                    )
                    for r in eligible_ranks
                }
                copy_tokens = {r: score_lens[r] - match_lens[r] for r in eligible_ranks}

            # Cache-affinity gate: below the threshold, zero out match_len
            # so routing is driven purely by load.
            max_match_for_req = max(score_lens.values(), default=0)
            cache_affinity_active = (
                max_match_for_req / max(req_tokens, 1)
            ) > self.match_rate_threshold

            if cost_k:
                req_work = _ctx_work(req_tokens, 0, cost_k)
                load_denom = max(total_load, req_work)

            def _score(rank):
                match_len = score_lens[rank] if cache_affinity_active else 0
                if not cost_k:
                    return self._score_rank(
                        req_tokens, match_len, all_ranks_num_active_tokens[rank], load_denom
                    )
                work = _ctx_work(max(req_tokens - match_len, 0), match_len, cost_k)
                return (
                    work
                    + self.load_balance_weight
                    * all_ranks_num_active_tokens[rank]
                    / load_denom
                    * req_work
                )

            def _key(rank, score):
                # Tie-break on active_tokens to spread traffic when scores
                # collide; cache-affinity wins are unaffected (lower score). Under
                # the shared L1, first on the tokens the rank would copy from a peer.
                if copy_tokens is None:
                    return (score, all_ranks_num_active_tokens[rank])
                return (score, copy_tokens[rank], all_ranks_num_active_tokens[rank])

            scores = {}
            for rank in iter_ranks:
                score = scores[rank] = _score(rank)
                if _key(rank, score) < _key(best_rank, best_score):
                    best_score = score
                    best_rank = rank

            if claim_cap is not None and round_claim[best_rank] + match_lens[best_rank] > claim_cap:
                floor = match_lens[best_rank] - block
                within = [
                    r
                    for r in iter_ranks
                    if match_lens[r] >= floor and round_claim[r] + match_lens[r] <= claim_cap
                ]
                if within:
                    best_rank = min(
                        within, key=lambda r: (scores[r], all_ranks_num_active_tokens[r])
                    )

            all_ranks_new_requests[best_rank].append(req_item)
            all_ranks_num_active_requests[best_rank] += 1
            round_new[best_rank] += 1
            round_claim[best_rank] += match_lens[best_rank]

            effective_added = max(req_tokens - score_lens[best_rank], 0)
            if cost_k:
                effective_added = _ctx_work(effective_added, score_lens[best_rank], cost_k)
            all_ranks_num_active_tokens[best_rank] += effective_added

            # Progressive eviction: rank leaves eligibility once it hits
            # the cap (or, under late binding, uses its room) for the rest of this batch.
            if room_left is not None:
                room_left[best_rank] -= 1
            if all_ranks_num_active_requests[best_rank] >= expected_num_active_requests or (
                room_left is not None and room_left[best_rank] <= 0
            ):
                eligible_ranks.remove(best_rank)

        logger.debug(
            f"[adp_router] new_reqs_per_rank="
            f"{[len(all_ranks_new_requests[r]) for r in range(tp_size)]}"
        )

        return all_ranks_new_requests, expected_num_active_requests


class ConversationAwareADPRouter(ADPRouter):
    """Pins each conversation to a single attention-DP rank: the first request
    of a conversation is placed by ``new_conv_placement`` (``round_robin`` by
    default, ``least_queued``, or ``least_tokens``), and every later request with
    the same ``conversation_id`` returns to that rank, keeping the conversation's
    KV-cache prefix on one rank. Requests without a ``conversation_id`` fall
    back to the same ``new_conv_placement`` policy.
    """

    # Default LRU cap on the conversation->rank map (entries are ~tens of
    # bytes each). Bounds memory on long-running servers as conversations churn.
    DEFAULT_MAX_SESSIONS = 1 << 16

    def __init__(
        self,
        dist: "Distributed",
        has_seq_slot_headroom: bool = False,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        fair_share_multiplier: float = 2.0,
        new_conv_placement: str = "round_robin",
    ):
        super().__init__(dist, has_seq_slot_headroom=has_seq_slot_headroom)
        self._conv_to_rank: "OrderedDict[str, int]" = OrderedDict()
        self._max_sessions = max(1, int(max_sessions))
        self._fair_share_multiplier = max(1.0, float(fair_share_multiplier))
        self._new_conv_placement = (
            new_conv_placement
            if new_conv_placement in ("round_robin", "least_queued", "least_tokens")
            else "round_robin"
        )
        self._round_robin_cursor = 0

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        if self.dist.has_cp_helix:
            num_active_tokens = sum(req.total_input_len_cp for req in active_requests)
        else:
            num_active_tokens = sum(req.py_orig_prompt_len for req in active_requests)
        return RankState(
            rank=self.dist.tp_rank,
            num_active_requests=len(active_requests),
            num_active_tokens=num_active_tokens,
        )

    @staticmethod
    def _conversation_id(req_item) -> "str | None":
        # Read routing affinity before ExecutorRequest is merged into LlmRequest.
        req = req_item.request
        if req is None:
            return None
        scheduling_params = getattr(req, "py_scheduling_params", None)
        affinity_id = getattr(scheduling_params, "subagent_affinity_id", None)
        if affinity_id:
            return affinity_id
        conversation_params = req.py_conversation_params
        if conversation_params is None:
            return None
        return conversation_params.conversation_id

    def _record_target_rank(self, conv_id: str, rank: int) -> None:
        """Bind/refresh the rank a conversation is pinned to (LRU-touch + evict)."""
        self._conv_to_rank[conv_id] = rank
        self._conv_to_rank.move_to_end(conv_id)
        while len(self._conv_to_rank) > self._max_sessions:
            self._conv_to_rank.popitem(last=False)

    def _assign_new_conversation_explicit_dp_ranks(
        self,
        requests: List["RequestQueueItem"],
        all_ranks_new_requests: Dict[int, List["RequestQueueItem"]],
        all_ranks_num_active_requests: List[int],
        max_num_active_requests: int,
    ) -> List["RequestQueueItem"]:
        """Place explicit first turns and establish their affinity binding.

        Once a conversation is bound, its recorded rank takes precedence over
        later explicit rank hints. Requests whose explicit target is full remain
        eligible for the normal affinity/load-balanced path below.
        """
        remaining: List["RequestQueueItem"] = []
        for req_item in requests:
            conv_id = self._conversation_id(req_item)
            if conv_id is not None and conv_id in self._conv_to_rank:
                remaining.append(req_item)
                continue

            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            target_dp_rank = (
                scheduling_params.attention_dp_rank if scheduling_params is not None else None
            )
            if (
                target_dp_rank is not None
                and all_ranks_num_active_requests[target_dp_rank] < max_num_active_requests
            ):
                all_ranks_num_active_requests[target_dp_rank] += 1
                all_ranks_new_requests[target_dp_rank].append(req_item)
                if conv_id is not None:
                    self._record_target_rank(conv_id, target_dp_rank)
            else:
                remaining.append(req_item)
        return remaining

    def route_requests(
        self,
        all_rank_states: list[RankState],
        new_requests: list[RequestQueueItem],
        max_num_active_requests: int,
        rank_room: Optional[List[int]] = None,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int]:
        if rank_room is not None:
            raise ValueError(
                f"{CTX_LATE_BIND_ENV} is not supported with conversation-affinity routing (the executor turns it off)"
            )
        tp_size = len(all_rank_states)
        all_ranks_new_requests: Dict[int, List[RequestQueueItem]] = {
            s.rank: [] for s in all_rank_states
        }
        all_ranks_num_active_requests = [s.num_active_requests for s in all_rank_states]

        def get_relax_value(req_item):
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            if scheduling_params is None:
                return True
            return scheduling_params.attention_dp_relax

        sorted_requests = sorted(new_requests, key=get_relax_value)

        # 1) Honour an explicit attention_dp_rank for a new conversation and
        #    record that placement. Existing conversations keep their binding.
        remaining_unscheduled = self._assign_new_conversation_explicit_dp_ranks(
            sorted_requests,
            all_ranks_new_requests,
            all_ranks_num_active_requests,
            max_num_active_requests,
        )

        # Only allgathered state and broadcast requests enter the estimate;
        # local KV statistics would make ranks disagree on placement.
        token_load: list[int] = []
        if self._new_conv_placement == "least_tokens":
            token_load = [0] * tp_size
            for state in all_rank_states:
                token_load[state.rank] = state.num_active_tokens + sum(
                    _num_input_tokens(item.request) for item in all_ranks_new_requests[state.rank]
                )

        # 2) Soft cap for spreading new conversations across ranks, clamped to
        #    per-rank slot capacity so no placement path can overfill a rank.
        #    Sticky returns gate on the hard cap and may still exceed this cap,
        #    so the returned value is re-bumped after the loop.
        expected_num_active_requests = self._expected_num_active_requests(
            all_ranks_num_active_requests,
            len(remaining_unscheduled),
            tp_size,
            multiplier=self._fair_share_multiplier,
            hard_cap=max_num_active_requests,
        )

        def _least_loaded(soft_cap: int) -> int:
            """Lowest-active rank under soft_cap (deterministic), else global min."""
            cands = [r for r in range(tp_size) if all_ranks_num_active_requests[r] < soft_cap]
            if not cands:
                cands = list(range(tp_size))
            return min(cands, key=lambda r: (all_ranks_num_active_requests[r], r))

        def _next_rr(soft_cap: int) -> int:
            """Round-robin to the next rank under soft_cap; advance the cursor."""
            for _ in range(tp_size):
                r = self._round_robin_cursor % tp_size
                self._round_robin_cursor = (self._round_robin_cursor + 1) % tp_size
                if all_ranks_num_active_requests[r] < soft_cap:
                    return r
            return _least_loaded(soft_cap)

        def _least_active_tokens(soft_cap: int) -> int:
            """Shared active prompt load plus this call's admissions."""
            cands = [r for r in range(tp_size) if all_ranks_num_active_requests[r] < soft_cap]
            rank = min(
                cands or range(tp_size),
                key=lambda r: (
                    token_load[r],
                    all_ranks_num_active_requests[r],
                    (r - self._round_robin_cursor) % tp_size,
                ),
            )
            self._round_robin_cursor = (rank + 1) % tp_size
            return rank

        for req_item in remaining_unscheduled:
            conv_id = self._conversation_id(req_item)
            rank = None

            if conv_id is not None and conv_id in self._conv_to_rank:
                target_rank = self._conv_to_rank[conv_id]
                # Sticky: return the conversation to its target rank while that
                # rank is under the HARD cap (max_num_active_requests), NOT the
                # soft fair-share `expected`. Stickiness wins over balance so a
                # conversation's KV prefix stays resident on one rank instead of
                # migrating when the rank gets moderately busy.
                if all_ranks_num_active_requests[target_rank] < max_num_active_requests:
                    rank = target_rank
                    self._record_target_rank(conv_id, target_rank)  # LRU touch
                # else: target saturated this batch -> fall through to overflow
                # WITHOUT rebinding, so the conversation returns next batch.

            if rank is None:
                # First turn of a new conversation, sticky-overflow, or no
                # conversation_id -> spread under the soft cap using the
                # configured count- or token-based placement strategy.
                if self._new_conv_placement == "least_tokens":
                    rank = _least_active_tokens(expected_num_active_requests)
                elif self._new_conv_placement == "least_queued":
                    rank = _least_loaded(expected_num_active_requests)
                else:
                    rank = _next_rr(expected_num_active_requests)
                if conv_id is not None and conv_id not in self._conv_to_rank:
                    # Bind this new conversation to its first-turn rank.
                    self._record_target_rank(conv_id, rank)

            all_ranks_new_requests[rank].append(req_item)
            all_ranks_num_active_requests[rank] += 1
            if self._new_conv_placement == "least_tokens":
                token_load[rank] += _num_input_tokens(req_item.request)

        # Sticky returns use the hard cap, so a rank may now exceed the pre-loop
        # soft `expected`. Re-bump so the returned value covers the actual
        # per-rank max -- _pad_attention_dp_dummy_request compares `expected`
        # against each rank's routable active count.
        expected_num_active_requests = max(
            expected_num_active_requests, max(all_ranks_num_active_requests)
        )

        logger.debug(
            f"[adp_router][conv] new_reqs_per_rank="
            f"{[len(all_ranks_new_requests[r]) for r in range(tp_size)]} "
            f"tracked_convs={len(self._conv_to_rank)}"
        )

        return all_ranks_new_requests, expected_num_active_requests


# ---------------------------------------------------------------------------
# Late-binding KV-fit router for a disaggregated generation server
# ---------------------------------------------------------------------------

GEN_ROUTER_ENV = "TLLM_ADP_GEN_ROUTER"
GEN_ROUTER_LATE3 = "late3"
GEN_ROUTER_WINDOW_ENV = "TLLM_ADP_GEN_ROUTER_WINDOW"
GEN_ROUTER_STARVE_ROUNDS_ENV = "TLLM_ADP_GEN_ROUTER_STARVE_ROUNDS"
GEN_ROUTER_COST_A_ENV = "TLLM_ADP_GEN_ROUTER_COST_A_MS"
GEN_ROUTER_COST_B_ENV = "TLLM_ADP_GEN_ROUTER_COST_B_MS_PER_MTOK"
GEN_ROUTER_GROWTH_TOKENS_ENV = "TLLM_ADP_GEN_ROUTER_GROWTH_TOKENS"
GEN_ROUTER_CHECK_ENV = "TLLM_ADP_GEN_ROUTER_CHECK"
GEN_ROUTER_LOG_EVERY_ENV = "TLLM_ADP_GEN_ROUTER_LOG_EVERY"
GEN_ROUTER_LOG_PREFIX = "[adp-gen-router]"
# Opt-in best-fit placement of ``GenSeatADPRouter`` (unset: the cost key above).
GEN_ROUTER_PLACE_ENV = "TLLM_ADP_GEN_ROUTER_PLACE"
GEN_ROUTER_PLACE_BESTFIT = "bestfit"
# Retired tuning switches of the best fit; ``bestfit`` fixes all of them. A set one raises
# (``retired_env``).
_GEN_ROUTER_BF_RETIRED_ENVS = {
    "TLLM_ADP_GEN_ROUTER_" + name: f"{GEN_ROUTER_PLACE_ENV}={GEN_ROUTER_PLACE_BESTFIT} "
    "(the best fit's options are fixed in code)"
    for name in (
        "BF_COUNT_MS",
        "BF_KV_MS_PER_MTOK",
        "BF_OWN_COUNT_MS",
        "BF_ORDER",
        "BF_HORIZONS",
        "BF_TOKENS_PER_STEP",
        "BF_REFILL",
        "BF_SIZE_EWMA",
        "BF_ATTN_COUNT_MS",
        "BF_RANK_MS",
        "BF_RANK_TIMER",
        "BF_RANK_TIMER_EWMA",
        "BF_RANK_TIMER_SLOPE",
        "PLAN",
        "PLAN_TOLERANCE",
    )
}
# Tokens one request emits per decode step in the best fit's lifetime of a request.
_GEN_ROUTER_BF_TOKENS_PER_STEP = 4.0
# Largest live per-rank offset (ms) the timer feeds into the best-fit cost, either sign.
_GEN_ROUTER_BF_RANK_TIMER_CLIP_MS = 2.0
# Ranks with a timer sample needed before the live offsets are used.
_GEN_ROUTER_BF_RANK_TIMER_MIN_RANKS = 4
# Steps the timer's host-mapped ring holds (the router drains it every round).
_GEN_ROUTER_BF_RANK_TIMER_RING = 256
# Attribute that marks a MoE probe armed by a ``RankStepTimer``.
_RANK_TIMER_PROBE_ATTR = "_gen_router_rank_step_timer"

# Rounds after which a tracked request that was not popped again is forgotten.
_GEN_ROUTER_FORGET_ROUNDS = 1024
# Prompt lengths whose page demand is cached.
_GEN_ROUTER_NEED_CACHE_SIZE = 4096
# History length of the reference cache that prices one resident's decode growth.
_GEN_ROUTER_GROWTH_REFERENCE_TOKENS = 1 << 17


@dataclass(frozen=True)
class GenSeatRouterConfig:
    """Knobs of ``GenSeatADPRouter``; none of them changes a token, they only pick a rank.

    Attributes:
        window: Popped requests examined per routing round, in arrival order;
            later ones go back to the waiting queue unexamined.
        starve_rounds: Rounds a request may be passed by later requests before
            one rank is reserved for it (no other new request goes there until
            the request is placed).
        cost_a_ms: Per-request term of a rank's predicted decode-step cost.
        cost_b_ms_per_mtok: Per-million-KV-token term of that cost.
        growth_tokens: Decode growth held back per decoding request, in tokens,
            on top of the fit gate's own reserve. 0 holds back nothing extra.
        check: Compare a hash of every routing decision across ranks on the
            next round's rank-state allgather and raise on a mismatch.
        log_every: Rounds between the router's counter lines on rank 0 (0: never).
        place: ``""`` keeps the cost key above; ``"bestfit"`` selects the
            best-fit placement (see ``GenSeatADPRouter``). The ``bf_*`` fields
            are read only then; they are set in code, not by the environment.
            ``bf_count_coef``, ``bf_kv_coef_per_mtok`` and ``bf_own_count_coef``
            are the coefficients of the best fit's step-cost model, in the
            units of the rank timer's step time, so the timer's offsets add to
            the model's terms.
        bf_count_coef: Model coefficient per request on the busiest rank (the
            padded graph size every rank replays).
        bf_kv_coef_per_mtok: Model coefficient per million KV tokens on the rank
            with the most KV (the attention time every rank waits for).
        bf_own_count_coef: Model coefficient per request of the chosen rank's
            own cost, the tie-break when the maxima do not move.
        bf_rank_timer: Live per-rank offsets (``RankStepTimer``): each rank times
            its own pre-dispatch work on this many sampled decode layers and
            publishes the EWMA of its per-step time and KV in the rank-state
            allgather; every rank fits time against KV over the ranks with the
            fixed slope ``bf_rank_timer_slope`` and uses each rank's residual
            (clipped) as its offset. 0: no timer, no offsets.
        bf_rank_timer_ewma: Weight of the newest step in those EWMAs.
        bf_rank_timer_slope: Model slope of the timer's step time against KV
            (per million KV tokens), equal to ``bf_kv_coef_per_mtok``. It is held
            fixed: the router moves KV because of the offsets, so a fitted slope
            would partly absorb the offset it is meant to find.
    """

    window: int = 32
    starve_rounds: int = 256
    cost_a_ms: float = 1.0
    cost_b_ms_per_mtok: float = 3.597
    growth_tokens: int = 1024
    check: bool = False
    log_every: int = 1000
    # Router admission: hard aging bound. A request waiting in the router may be passed by at
    # most this many later-arrived requests' placements; once it reaches the bound, no later request
    # is placed (strict FIFO from it) until it is placed. 0 = off, stock behaviour.
    max_bypass: int = 0
    # repr=False: the plain router's startup line lists only its own fields;
    # the best-fit values get their own line.
    place: str = field(default="", repr=False)
    bf_count_coef: float = field(default=0.377, repr=False)
    bf_kv_coef_per_mtok: float = field(default=2.347, repr=False)
    bf_own_count_coef: float = field(default=1.0, repr=False)
    bf_rank_timer: int = field(default=6, repr=False)
    bf_rank_timer_ewma: float = field(default=0.05, repr=False)
    bf_rank_timer_slope: float = field(default=2.347, repr=False)

    @property
    def bestfit(self) -> bool:
        return self.place == GEN_ROUTER_PLACE_BESTFIT

    def digest_fields(self) -> tuple:
        """The values every rank must agree on, in a stable printable form."""
        fields_ = (
            self.window,
            self.starve_rounds,
            repr(self.cost_a_ms),
            repr(self.cost_b_ms_per_mtok),
            self.growth_tokens,
        )
        if self.max_bypass:
            fields_ = fields_ + (("max_bypass", self.max_bypass),)
        if not self.bestfit:
            return fields_
        return fields_ + (
            self.place,
            repr(self.bf_count_coef),
            repr(self.bf_kv_coef_per_mtok),
            repr(self.bf_own_count_coef),
            self.bf_rank_timer,
            repr(self.bf_rank_timer_ewma),
            repr(self.bf_rank_timer_slope),
        )


def _env_int(env, name: str, default: int, minimum: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as e:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {raw!r}") from e
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {raw!r}")
    return value


def _env_float(env, name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as e:
        raise ValueError(f"{name} must be a finite number >= 0, got {raw!r}") from e
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {raw!r}")
    return value


def parse_gen_seat_router_config(env=None) -> Optional[GenSeatRouterConfig]:
    """Return the router config when ``TLLM_ADP_GEN_ROUTER=late3``, else None.

    Raises:
        ValueError: an unknown router name or an invalid knob value.
    """
    env = os.environ if env is None else env
    name = env.get(GEN_ROUTER_ENV, "").strip()
    if not name:
        return None
    if name != GEN_ROUTER_LATE3:
        raise ValueError(f"{GEN_ROUTER_ENV} must be unset or {GEN_ROUTER_LATE3!r}, got {name!r}")
    defaults = GenSeatRouterConfig()
    place = env.get(GEN_ROUTER_PLACE_ENV, "").strip()
    if place not in ("", GEN_ROUTER_PLACE_BESTFIT):
        raise ValueError(
            f"{GEN_ROUTER_PLACE_ENV} must be unset or {GEN_ROUTER_PLACE_BESTFIT!r}, got {place!r}"
        )
    check_retired_env(_GEN_ROUTER_BF_RETIRED_ENVS, env, context=GEN_ROUTER_LOG_PREFIX)
    max_bypass = defaults.max_bypass
    return GenSeatRouterConfig(
        window=_env_int(env, GEN_ROUTER_WINDOW_ENV, defaults.window, 1),
        starve_rounds=_env_int(env, GEN_ROUTER_STARVE_ROUNDS_ENV, defaults.starve_rounds, 1),
        cost_a_ms=_env_float(env, GEN_ROUTER_COST_A_ENV, defaults.cost_a_ms),
        cost_b_ms_per_mtok=_env_float(env, GEN_ROUTER_COST_B_ENV, defaults.cost_b_ms_per_mtok),
        growth_tokens=_env_int(env, GEN_ROUTER_GROWTH_TOKENS_ENV, defaults.growth_tokens, 0),
        check=_env_int(env, GEN_ROUTER_CHECK_ENV, 0, 0) > 0,
        log_every=_env_int(env, GEN_ROUTER_LOG_EVERY_ENV, defaults.log_every, 0),
        max_bypass=max_bypass,
        place=place,
    )


class KVCacheManagerV2FitProbe:
    """Reads, never changes, what the generation-init fit gate of a KVCacheManagerV2 sees.

    ``used`` and ``total`` are the GPU pages per pool group the fit gate
    compares (``unavailable`` and ``total`` of the GPU-level storage
    statistics). ``need`` is the core's own page count for a fresh cache
    resized to the generation-init target with the largest draft length a
    request can carry, so it is never below what the gate charges the request.
    """

    def __init__(self, kv_cache_manager, max_total_draft_tokens: int, growth_tokens: int):
        gate = getattr(kv_cache_manager, "disagg_gen_fit_gate", None)
        if gate is None:
            raise ValueError(
                f"{GEN_ROUTER_ENV}={GEN_ROUTER_LATE3} places a request only where the "
                "generation-init fit gate admits it, so it needs that gate: set "
                "TLLM_KV_DISAGG_GEN_FIT_GATE on this generation server (KV cache manager V2, "
                "no pipeline parallelism)"
            )
        from tensorrt_llm.runtime.kv_cache_manager_v2 import (
            GPU_LEVEL,
            BatchDesc,
            CacheLevel,
            KVCacheDesc,
            _introspection,
        )

        self._kvm = kv_cache_manager
        self._gpu_level = CacheLevel(GPU_LEVEL)
        self._batch_desc = BatchDesc
        self._cache_desc = KVCacheDesc
        self._introspection = _introspection
        self.gate = gate
        self.u_hi = gate.u_hi
        self.extra_tokens = max(int(max_total_draft_tokens), 0) + int(
            kv_cache_manager._kv_alloc_extra_tokens
        )
        self._need_cache: "OrderedDict[int, Tuple[int, ...]]" = OrderedDict()
        self.num_pool_groups = len(self.used_total()[1])
        ref = _GEN_ROUTER_GROWTH_REFERENCE_TOKENS
        if growth_tokens > 0:
            grown = self._slots(ref + growth_tokens, ref)
            base = self._slots(ref, ref)
            self.growth_per_resident = tuple(max(g - b, 0) for g, b in zip(grown, base))
        else:
            self.growth_per_resident = (0,) * self.num_pool_groups

    def _slots(self, capacity: int, history: int) -> Tuple[int, ...]:
        batch = self._batch_desc(
            [self._cache_desc(capacity=capacity, history_length=history, prompt_length=history)]
        )
        return tuple(
            int(s)
            for s in self._introspection.compute_slots_for_batch(
                self._kvm.impl, batch, self._kvm.tokens_per_block
            )
        )

    def need(self, prompt_len: int) -> Tuple[int, ...]:
        """GPU pages per pool group that a generation-init of ``prompt_len`` tokens takes."""
        cached = self._need_cache.get(prompt_len)
        if cached is not None:
            self._need_cache.move_to_end(prompt_len)
            return cached
        pages = self._slots(prompt_len + self.extra_tokens, prompt_len)
        self._need_cache[prompt_len] = pages
        if len(self._need_cache) > _GEN_ROUTER_NEED_CACHE_SIZE:
            self._need_cache.popitem(last=False)
        return pages

    def used_total(self) -> Tuple[List[int], List[int]]:
        """Unavailable and total GPU pages per pool group, as the fit gate reads them."""
        stats = self._kvm._get_storage_statistics(self._gpu_level)
        return [int(s.unavailable) for s in stats], [int(s.total) for s in stats]

    def is_active(self, request_id: int) -> bool:
        return self._kvm.is_request_active(request_id)


@dataclass
class GenSeatTail:
    """Per-rank KV state that ``GenSeatADPRouter`` appends to the ADP rank-state allgather.

    Every value is reported by the rank that owns it, from one snapshot taken
    right before the allgather, so every rank routes from the same numbers.
    """

    used: List[int] = field(default_factory=list)
    total: List[int] = field(default_factory=list)
    #: Pages of this rank's generation-inits that hold no cache yet, plus the
    #: decode-growth reserve of its decoding requests.
    promised: List[int] = field(default_factory=list)
    residents_without_cache: int = 0
    num_decoding: int = 0
    num_in_transfer: int = 0
    resident_kv_tokens: int = 0
    #: Pending generation-inits the fit gate would refuse at this snapshot.
    num_fit_refused_pending: int = 0
    prev_decision_hash: int = 0
    prev_gather_wait_us: int = 0
    prev_host_loop_us: int = 0
    #: Best-fit rank timer only: ``[pre-dispatch us, KV tokens]`` of this rank
    #: (``GenSeatADPRouter._rank_timer_pair``). Empty otherwise, which keeps the
    #: payload of the plain router unchanged.
    profile: List[int] = field(default_factory=list)

    _NUM_SCALARS = 8

    def serialize(self) -> List[int]:
        num_groups = len(self.total)
        if not len(self.used) == len(self.promised) == num_groups:
            raise ValueError("GenSeatTail pool-group lists differ in length")
        return [
            num_groups,
            *self.used,
            *self.total,
            *self.promised,
            self.residents_without_cache,
            self.num_decoding,
            self.num_in_transfer,
            self.resident_kv_tokens,
            self.num_fit_refused_pending,
            self.prev_decision_hash,
            self.prev_gather_wait_us,
            self.prev_host_loop_us,
            *self.profile,
        ]

    @classmethod
    def deserialize(cls, data: List[int]) -> "GenSeatTail":
        values = [int(v) for v in data]
        if not values:
            raise ValueError("GenSeatTail payload is empty")
        g = values[0]
        expected = 1 + 3 * g + cls._NUM_SCALARS
        extra = len(values) - expected
        if g < 0 or extra < 0 or extra % 2:
            raise ValueError(
                f"GenSeatTail payload has {len(values)} values, expected {expected} for "
                f"{g} pool groups plus an even-length look-ahead profile"
            )
        scalars = values[1 + 3 * g : expected]
        return cls(
            used=values[1 : 1 + g],
            total=values[1 + g : 1 + 2 * g],
            promised=values[1 + 2 * g : 1 + 3 * g],
            residents_without_cache=scalars[0],
            num_decoding=scalars[1],
            num_in_transfer=scalars[2],
            resident_kv_tokens=scalars[3],
            num_fit_refused_pending=scalars[4],
            prev_decision_hash=scalars[5],
            prev_gather_wait_us=scalars[6],
            prev_host_loop_us=scalars[7],
            profile=values[expected:],
        )


@dataclass
class GenSeatRankState(RankState):
    """``RankState`` followed by a ``GenSeatTail``: ``[prefix, iter_stats, tail]``."""

    tail: GenSeatTail = field(default_factory=GenSeatTail)

    def serialize(self) -> list[int]:
        return [*super().serialize(), *self.tail.serialize()]

    @classmethod
    def deserialize(cls, data: list[int]) -> "GenSeatRankState":
        values = list(data)
        # RankState's own payload: 4 prefix ints, the iter stats, then the two
        # KV-connector ints (num_connector_transfers, connector_poll_failed).
        prefix_len = 4 + len(fields(RankIterStatsPayload)) + 2
        if len(values) <= prefix_len:
            raise ValueError(
                f"GenSeatRankState payload has {len(values)} fields, expected more than "
                f"{prefix_len}"
            )
        base = RankState.deserialize(values[:prefix_len])
        return cls(
            rank=base.rank,
            num_active_requests=base.num_active_requests,
            num_active_tokens=base.num_active_tokens,
            num_retiring_requests=base.num_retiring_requests,
            iter_stats=base.iter_stats,
            num_connector_transfers=base.num_connector_transfers,
            connector_poll_failed=base.connector_poll_failed,
            tail=GenSeatTail.deserialize(values[prefix_len:]),
        )


_RANK_TIMER_SRC = r"""
extern "C" __global__ void rank_timer_stamp(unsigned long long* slot) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  *slot = t;
}
extern "C" __global__ void rank_timer_commit(const unsigned long long* cur, unsigned long long* ring,
                                      unsigned long long* seq, int n, int depth) {
  unsigned long long s = *seq + 1;
  *seq = s;
  unsigned long long* e = ring + (s % depth) * (n + 1);
  e[0] = 0;
  __threadfence_system();
  for (int i = 0; i < n; ++i) e[1 + i] = cur[i];
  __threadfence_system();
  e[0] = s;
}
"""


class RankStepTimer:
    """Times this rank's own pre-dispatch work per decode step (``bf_rank_timer``).

    A window runs from the end of one decoder layer's MoE call (its ``"unpool"``
    phase boundary) to the next layer's dispatch (its ``"quant"`` boundary):
    that layer's attention, norms and routing, with no cross-rank wait inside
    (the combine before and the dispatch after hold the waits). At both ends a
    one-thread kernel writes the device ``%globaltimer`` into a device buffer,
    through the per-layer ``probe`` hook of the attention-DP target's MoE
    config; after the last window a commit kernel copies the stamps into the
    next entry of a ring in host-mapped memory and writes its sequence number
    last. The kernels are launched on the layer's stream, so a CUDA-graph
    capture records them and every replay writes a new ring entry; the host
    drains the ring without synchronising (an entry is complete once its
    sequence number is set), so the overlap scheduler's next step never races
    the read. Windows are sampled over full-attention and sliding-window layers
    in proportion and each kind's sum is scaled to all layers of its kind.
    The kernels only read a clock and write their own buffers: no model tensor,
    token or kernel of the step changes.
    """

    def __init__(self, num_windows: int, ring: int = _GEN_ROUTER_BF_RANK_TIMER_RING) -> None:
        self.num_windows = int(num_windows)
        self.depth = int(ring)
        self.scales: List[float] = []
        self._last_seq = 0
        self._launch = None

    @staticmethod
    def _decode_layers(model) -> List[Any]:
        """The decoder layers whose MoE carries the attention-DP target's config, in order."""
        best: List[Any] = []
        for module in model.modules():
            layers = getattr(module, "layers", None)
            if layers is None:
                continue
            try:
                layers = list(layers)
            except TypeError:
                continue
            found = [
                layer
                for layer in layers
                if hasattr(getattr(getattr(layer, "feed_forward", None), "_dep", None), "probe")
                and hasattr(getattr(layer, "self_attn", None), "is_sliding")
            ]
            if len(found) > len(best):
                best = found
        return best

    @staticmethod
    def _nvfp4(layer) -> bool:
        experts = getattr(layer.feed_forward, "experts", None)
        backend = getattr(experts, "backend", experts)
        return bool(getattr(backend, "has_nvfp4", False))

    def _build_kernels(self, device) -> None:
        import ctypes

        import numpy as np
        import torch
        from cuda.bindings import driver, nvrtc

        def check(result):
            err, *rest = result if isinstance(result, tuple) else (result,)
            if int(err) != 0:
                raise RuntimeError(f"{GEN_ROUTER_LOG_PREFIX} rank timer: CUDA call failed ({err})")
            return rest[0] if len(rest) == 1 else rest

        major, minor = torch.cuda.get_device_capability(device)
        prog = check(
            nvrtc.nvrtcCreateProgram(_RANK_TIMER_SRC.encode(), b"rank_timer.cu", 0, [], [])
        )
        opts = [f"--gpu-architecture=compute_{major}{minor}".encode()]
        err = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]
        if int(err) != 0:
            size = check(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"{GEN_ROUTER_LOG_PREFIX} rank timer: NVRTC failed: {log.decode()}")
        size = check(nvrtc.nvrtcGetPTXSize(prog))
        ptx = b" " * size
        check(nvrtc.nvrtcGetPTX(prog, ptx))
        image = np.char.array(ptx)
        module = check(driver.cuModuleLoadData(image.ctypes.data))
        stamp = check(driver.cuModuleGetFunction(module, b"rank_timer_stamp"))
        commit = check(driver.cuModuleGetFunction(module, b"rank_timer_commit"))
        self._module = module
        ring_dev = check(driver.cuMemHostGetDevicePointer(self.ring.data_ptr(), 0))
        cur = self.cur.data_ptr()
        seq = self.seq.data_ptr()
        n = 2 * len(self.scales)
        p = ctypes.c_void_p
        args_commit = (
            (cur, int(ring_dev), seq, n, self.depth),
            (p, p, p, ctypes.c_int, ctypes.c_int),
        )

        def launch(slot: Optional[int]) -> None:
            stream = driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
            if slot is None:
                fn, args = commit, args_commit
            else:
                fn, args = stamp, ((cur + 8 * slot,), (p,))
            check(driver.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, stream, args, 0))

        self._launch = launch

    @staticmethod
    def release(layers) -> int:
        """Drop the probes an earlier ``RankStepTimer`` armed on ``layers``; returns how many.

        The executor that sizes the KV cache and the final executor are built on the same
        model, so the final executor's timer finds the first one's probes. The first
        executor's CUDA graphs, the only other users of its buffers, are released before the
        final executor captures its own. A probe set by anything else is left in place.
        """
        released = 0
        for layer in layers:
            moe = layer.feed_forward
            probe = moe._dep.probe
            if probe is not None and getattr(probe, _RANK_TIMER_PROBE_ATTR, False):
                moe._dep = replace(moe._dep, probe=None)
                released += 1
        return released

    def install(self, model) -> int:
        """Arm the sampled windows on ``model``; returns how many were armed.

        Probes of an earlier ``RankStepTimer`` on the same model are replaced (``release``).

        Raises:
            ValueError: no decoder layer carries the target's MoE config, or a probe that
                is not a ``RankStepTimer``'s is already set.
            RuntimeError: the timer kernels could not be built or loaded.
        """
        import torch

        layers = self._decode_layers(model)
        if not layers:
            raise ValueError(
                f"{GEN_ROUTER_LOG_PREFIX} rank timer: no decoder layer carries the attention-DP "
                "target's MoE config"
            )
        self.release(layers)
        if any(layer.feed_forward._dep.probe is not None for layer in layers):
            raise ValueError(f"{GEN_ROUTER_LOG_PREFIX} rank timer: a MoE probe is already set")
        # A window ends at layer i and starts at layer i - 1; both take the target's call.
        ends = [
            i
            for i in range(1, len(layers))
            if self._nvfp4(layers[i]) and self._nvfp4(layers[i - 1])
        ]
        chosen: List[Tuple[int, float]] = []
        for sliding in (False, True):
            members = [i for i in ends if bool(layers[i].self_attn.is_sliding) == sliding]
            if not members:
                continue
            k = min(len(members), max(1, round(self.num_windows * len(members) / len(ends))))
            picks = sorted({members[(j * len(members)) // k] for j in range(k)})
            chosen += [(i, len(members) / len(picks)) for i in picks]
        chosen.sort()
        device = torch.device("cuda", torch.cuda.current_device())
        n = 2 * len(chosen)
        self.scales = [scale for _, scale in chosen]
        self.cur = torch.zeros(n, dtype=torch.int64, device=device)
        self.seq = torch.zeros(1, dtype=torch.int64, device=device)
        from tensorrt_llm._utils import prefer_pinned

        if not prefer_pinned():
            raise RuntimeError(
                f"{GEN_ROUTER_LOG_PREFIX} rank timer: the step ring is host-mapped memory, which "
                "needs pinned host memory (unavailable under Confidential Compute)"
            )
        self.ring = torch.zeros(self.depth * (n + 1), dtype=torch.int64, pin_memory=prefer_pinned())
        self._ring_np = self.ring.numpy()
        self._build_kernels(device)
        probes: Dict[int, Dict[str, Optional[int]]] = {}
        for w, (i, _) in enumerate(chosen):
            probes.setdefault(i - 1, {})["unpool"] = 2 * w
            probes.setdefault(i, {})["quant"] = 2 * w + 1
        last_end = chosen[-1][0] if chosen else None
        launch = self._launch
        for i, slots in probes.items():
            moe = layers[i].feed_forward
            commit_here = i == last_end

            def probe(name, _slots=slots, _commit=commit_here):
                slot = _slots.get(name)
                if slot is None:
                    return
                launch(slot)
                if _commit and name == "quant":
                    launch(None)

            setattr(probe, _RANK_TIMER_PROBE_ATTR, True)
            moe._dep = replace(moe._dep, probe=probe)
        return len(chosen)

    def drain_ms(self) -> List[float]:
        """Per-step pre-dispatch ms of every decode step committed since the last call, oldest first."""
        ring = self._ring_np
        n = 2 * len(self.scales)
        width = n + 1
        out: List[Tuple[int, float]] = []
        for slot in range(self.depth):
            e = slot * width
            seq = int(ring[e])
            if seq <= self._last_seq:
                continue
            stamps = ring[e + 1 : e + 1 + n].copy()
            if int(ring[e]) != seq:
                continue  # Overwritten while read; the next drain sees the newer entry.
            total = 0.0
            for w, scale in enumerate(self.scales):
                total += scale * (int(stamps[2 * w + 1]) - int(stamps[2 * w])) / 1e6
            out.append((seq, total))
        out.sort()
        if out:
            self._last_seq = out[-1][0]
        return [t for _, t in out if t > 0]


def _prompt_len(req) -> int:
    prompt_len = getattr(req, "prompt_len", None)
    if isinstance(prompt_len, int):
        return prompt_len
    return int(getattr(req, "py_orig_prompt_len", 0))


def _max_new_tokens(request) -> Optional[int]:
    """Client-visible output budget of a request (``max_new_tokens`` / ``max_tokens``), or None."""
    for name in ("py_max_new_tokens", "max_new_tokens", "max_tokens"):
        value = getattr(request, name, None)
        if isinstance(value, int) and value >= 0:
            return value
    return None


def _resident_tokens(req) -> int:
    """Prompt plus generated tokens of a live request, i.e. its KV footprint in tokens."""
    get_num_tokens = getattr(req, "get_num_tokens", None)
    if callable(get_num_tokens):
        try:
            return int(get_num_tokens(0))
        except (TypeError, ValueError):
            pass
    return _prompt_len(req)


class GenSeatADPRouter(ADPRouter):
    """Late-binding, KV-fit-aware ADP router for a disaggregated generation server.

    Enabled by ``TLLM_ADP_GEN_ROUTER=late3``. Each round, in arrival order over a
    window of the popped requests, a request goes to a rank only when

    * the rank holds fewer requests than its cap (``max_num_active_requests``;
      a generation-only request may also take one of the ADP prefetch seats)
      and has no started request without an active cache (the fit gate refuses
      every generation-init there until that request has its pages back), and
    * the rank's generation-init fit gate would admit it:
      ``DisaggGenFitGate.decide(used + promised, need, total)`` with that gate's
      ``U_hi``. ``used`` and ``total`` are the rank's GPU pages per pool group;
      ``promised`` adds the pages of its generation-inits that hold no cache
      yet, the decode-growth reserve of its decoding requests and the pages
      placed there earlier in the round; ``need`` is the core's page count for
      the request's generation-init.

    Among the eligible ranks it takes the one that keeps the predicted lock-step
    decode cost lowest, ``max_r(a * n_r + b * kv_r)`` after the placement (ties:
    the lower cost of the chosen rank, then the lower rank id); a rank whose
    regular slots are full (only a prefetch seat left) is taken only when no
    eligible rank has a regular slot. A request that
    fits nowhere is not placed: it goes back to the head of the waiting queue,
    in its order, and is routed again next round; a later request may pass it.
    After ``starve_rounds`` rounds of being passed, the rank with the most room
    for it is reserved: no other new request goes there until it is placed.

    A request the fit gate passes as oversize (it needs more than ``U_hi`` of a
    pool group on its own) is placed like any other, as the gate lets it
    through to its allocation; one that needs more pages than a pool group holds
    therefore reaches the executor's existing terminal path instead of waiting
    forever.

    Every input of a decision is the allgathered rank state plus the popped
    requests, which are identical on every rank, so every rank takes the same
    decisions. ``TLLM_ADP_GEN_ROUTER_CHECK=1`` verifies it: each rank hashes its
    decision and the knob values, and the next allgather compares the hashes.

    With ``TLLM_ADP_GEN_ROUTER_PLACE=bestfit`` the choice among the eligible
    ranks and the order in which the window is planned change (see
    ``_BestFitRound``); eligibility, deferral, the starvation guard and the
    bypass accounting (in arrival order) stay as above.

    Routing only picks the rank that decodes a request; no token, KV value,
    weight or precision changes.
    """

    defers_requests: bool = True
    #: Set by the executor while a generation-only benchmark fills its batch: no
    #: forward runs and no KV is freed until every request is resident, so a
    #: request that fits nowhere is placed anyway, on the eligible-by-cap rank
    #: where it comes closest to fitting, and the executor's existing
    #: insufficient-KV check reports a real shortfall instead of a silent wait.
    place_unfit: bool = False

    def __init__(
        self,
        dist: "Distributed",
        fit_probe,
        config: GenSeatRouterConfig,
        has_seq_slot_headroom: bool = False,
        seat_extra: int = 0,
        generation_only_request_type=None,
    ):
        super().__init__(dist, has_seq_slot_headroom=has_seq_slot_headroom)
        self.config = config
        self.probe = fit_probe
        self.seat_extra = max(int(seat_extra), 0)
        self.generation_only_request_type = generation_only_request_type
        self._gate: DisaggGenFitGate = fit_probe.gate
        self._cost_b_ms_per_token = config.cost_b_ms_per_mtok / 1e6
        self._round = 0
        # request id -> rounds it was passed by a later request while not placed.
        self._bypassed: Dict[int, int] = {}
        # Router admission: request id -> placements of later-arrived requests while it waited.
        self._placement_bypass: Dict[int, int] = {}
        self._last_seen: Dict[int, int] = {}
        # (request id, reserved rank) of the starvation guard, or None.
        self._guard: Optional[Tuple[int, int]] = None
        self._last_hash = 0
        self._t_last_gather_end: Optional[float] = None
        self._prev_gather_wait_us = 0
        self._prev_host_loop_us = 0
        self.stats = GenSeatRouterStats()
        # Live per-rank offset (bf_rank_timer): this rank's timer and the EWMAs of its
        # per-step pre-dispatch ms and of its KV tokens at those steps (None until a sample).
        self.rank_timer: Optional[RankStepTimer] = None
        self._rank_t_ms: Optional[float] = None
        self._rank_t_kv: float = 0.0
        # False until the first drain, which holds the warmup and graph-capture steps.
        self._rank_t_primed = False
        if dist.tp_rank == 0:
            logger.info(
                f"{GEN_ROUTER_LOG_PREFIX} enabled: {config} U_hi={fit_probe.u_hi:.4f} "
                f"seat_extra={self.seat_extra} pool_groups={fit_probe.num_pool_groups} "
                f"growth_pages_per_resident={list(fit_probe.growth_per_resident)}"
            )
            if config.bestfit:
                logger.info(
                    f"{GEN_ROUTER_LOG_PREFIX} placement bestfit: count_coef={config.bf_count_coef} "
                    f"kv_coef_per_mtok={config.bf_kv_coef_per_mtok} "
                    f"own_count_coef={config.bf_own_count_coef} order=joint "
                    f"rank_timer={config.bf_rank_timer} "
                    f"rank_timer_ewma={config.bf_rank_timer_ewma} "
                    f"rank_timer_slope={config.bf_rank_timer_slope}"
                )

    # ---- rank state ----

    def gather_all_rank_states(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem] | None = None,
        iter_stats_payload: RankIterStatsPayload | None = None,
        num_connector_transfers: int = 0,
        connector_poll_failed: bool = False,
    ) -> list[RankState]:
        t_start = time.perf_counter()
        if self._t_last_gather_end is not None:
            self._prev_host_loop_us = int((t_start - self._t_last_gather_end) * 1e6)
        states = super().gather_all_rank_states(
            active_requests,
            new_requests=new_requests,
            iter_stats_payload=iter_stats_payload,
            num_connector_transfers=num_connector_transfers,
            connector_poll_failed=connector_poll_failed,
        )
        t_end = time.perf_counter()
        self._prev_gather_wait_us = int((t_end - t_start) * 1e6)
        self._t_last_gather_end = t_end
        return states

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        probe = self.probe
        used, total = probe.used_total()
        promised = [0] * len(total)
        num_decoding = 0
        num_in_transfer = 0
        residents_without_cache = 0
        resident_kv_tokens = 0
        # KV the decode step attends: decoding requests only. The rank timer fits its step
        # time against this; KV still in transfer is placed but not yet attended.
        decoding_kv_tokens = 0
        num_fit_refused_pending = 0
        for req in active_requests:
            if req.is_disagg_generation_init_state:
                num_in_transfer += 1
                resident_kv_tokens += _prompt_len(req)
                if not probe.is_active(req.py_request_id):
                    need = probe.need(_prompt_len(req))
                    if not self._gate.decide(used, list(need), total).admit:
                        num_fit_refused_pending += 1
                    promised = [p + n for p, n in zip(promised, need)]
                continue
            if req.is_disagg_generation_transmission_in_progress:
                num_in_transfer += 1
                resident_kv_tokens += _prompt_len(req)
                continue
            if req.is_generation_in_progress_state and not req.is_generation_to_complete_state:
                num_decoding += 1
                decoding_kv_tokens += _resident_tokens(req)
                if not probe.is_active(req.py_request_id):
                    residents_without_cache += 1
            resident_kv_tokens += _resident_tokens(req)
        promised = [p + num_decoding * g for p, g in zip(promised, probe.growth_per_resident)]
        if self.dist.has_cp_helix:
            num_active_tokens = sum(req.total_input_len_cp for req in active_requests)
        else:
            num_active_tokens = sum(req.py_orig_prompt_len for req in active_requests)
        return GenSeatRankState(
            rank=self.dist.tp_rank,
            num_active_requests=len(active_requests),
            num_active_tokens=num_active_tokens,
            tail=GenSeatTail(
                used=list(used),
                total=list(total),
                promised=promised,
                residents_without_cache=residents_without_cache,
                num_decoding=num_decoding,
                num_in_transfer=num_in_transfer,
                resident_kv_tokens=resident_kv_tokens,
                num_fit_refused_pending=num_fit_refused_pending,
                prev_decision_hash=self._last_hash,
                prev_gather_wait_us=self._prev_gather_wait_us,
                prev_host_loop_us=self._prev_host_loop_us,
                profile=self._rank_timer_pair(decoding_kv_tokens, num_decoding),
            ),
        )

    def attach_model(self, model) -> None:
        """Arm the live per-rank timer on ``model`` (``bf_rank_timer`` > 0); a no-op otherwise.

        Called before the CUDA graphs are captured, so the timer's kernels are in them.
        """
        if not (self.config.bestfit and self.config.bf_rank_timer > 0):
            return
        timer = RankStepTimer(self.config.bf_rank_timer)
        armed = timer.install(model)
        self.rank_timer = timer
        if self.dist.tp_rank == 0:
            logger.info(
                f"{GEN_ROUTER_LOG_PREFIX} placement bestfit rank timer: {armed} windows "
                f"(scales {[round(x, 2) for x in timer.scales]}), "
                f"ewma={self.config.bf_rank_timer_ewma} "
                f"slope={self.config.bf_rank_timer_slope}"
            )

    def _rank_timer_pair(self, kv_tokens: int, num_decoding: int = 1) -> List[int]:
        """``[pre-dispatch us, KV tokens]`` EWMAs of this rank's timed decode steps when
        ``bf_rank_timer`` > 0 (``[0, 0]`` before the first sample), else ``[]``.
        ``kv_tokens`` is the KV of the rank's decoding requests, the KV its decode step
        attends (not the KV of requests still in transfer).

        Steps drained before the first round (warmup and graph capture, at shapes the
        running batch does not have) and steps of a rank with no decoding request (idle or
        dummy steps, whose time says nothing about its KV) are dropped.
        """
        cfg = self.config
        if not (cfg.bestfit and cfg.bf_rank_timer > 0):
            return []
        if self.rank_timer is not None:
            w = cfg.bf_rank_timer_ewma
            samples = self.rank_timer.drain_ms()
            if not self._rank_t_primed or num_decoding <= 0:
                samples = []
            self._rank_t_primed = True
            for t_ms in samples:
                if self._rank_t_ms is None:
                    self._rank_t_ms, self._rank_t_kv = t_ms, float(kv_tokens)
                else:
                    self._rank_t_ms += w * (t_ms - self._rank_t_ms)
                    self._rank_t_kv += w * (kv_tokens - self._rank_t_kv)
        if self._rank_t_ms is None:
            return [0, 0]
        return [max(int(round(self._rank_t_ms * 1000)), 1), int(round(self._rank_t_kv))]

    # ---- routing ----

    def _is_generation_only(self, req_item) -> bool:
        request = req_item.request
        if request is None or req_item.child_req_ids:
            return False
        return (
            self.generation_only_request_type is not None
            and getattr(request, "request_type", None) == self.generation_only_request_type
        )

    def _cost(self, num_requests: int, kv_tokens: int) -> float:
        return self.config.cost_a_ms * num_requests + self._cost_b_ms_per_token * kv_tokens

    def route_requests(
        self,
        all_rank_states: list[RankState],
        new_requests: list[RequestQueueItem],
        max_num_active_requests: int,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int, List[RequestQueueItem]]:
        """Place what fits; return ``(assignments, expected, deferred)``.

        ``max_num_active_requests`` is the per-rank cap of a generation-only
        request, the prefetch seats included; any other request stops
        ``seat_extra`` lower. ``deferred`` keeps the order of ``new_requests``.
        """
        cfg = self.config
        num_ranks = len(all_rank_states)
        tails: List[GenSeatTail] = []
        for expected_rank, state in enumerate(all_rank_states):
            tail = getattr(state, "tail", None)
            if tail is None or state.rank != expected_rank:
                raise ValueError(
                    f"{GEN_ROUTER_LOG_PREFIX} rank state {expected_rank} is missing its KV "
                    f"state or is out of order (rank {state.rank})"
                )
            tails.append(tail)
        if cfg.check and self._round > 0:
            hashes = [t.prev_decision_hash for t in tails]
            if any(h != hashes[0] for h in hashes):
                raise RuntimeError(
                    f"{GEN_ROUTER_LOG_PREFIX} ranks took different routing decisions in round "
                    f"{self._round}: decision hashes per rank {hashes}"
                )
        self._round += 1
        rnd = self._round

        count = [s.num_active_requests for s in all_rank_states]
        kv = [t.resident_kv_tokens for t in tails]
        used = [[u + p for u, p in zip(t.used, t.promised)] for t in tails]
        total = [list(t.total) for t in tails]
        blocked = [t.residents_without_cache > 0 for t in tails]
        regular_cap = max(max_num_active_requests - self.seat_extra, 0)
        assignments: Dict[int, List[RequestQueueItem]] = {r: [] for r in range(num_ranks)}
        placed = [False] * len(new_requests)
        examined = min(len(new_requests), cfg.window)
        prompt_lens: List[int] = [
            _num_input_tokens(new_requests[i].request) for i in range(examined)
        ]
        needs: List[List[int]] = [list(self.probe.need(p)) for p in prompt_lens]
        place_unfit = self.place_unfit
        bestfit = _BestFitRound(cfg, tails, count, kv) if cfg.bestfit else None

        guard = self._guard
        if guard is not None and not any(new_requests[i].id == guard[0] for i in range(examined)):
            guard = None

        def eligible(need: List[int], cap: int, forbidden: Optional[int]) -> List[int]:
            return [
                r
                for r in range(num_ranks)
                if not blocked[r]
                and count[r] < cap
                and r != forbidden
                and self._gate.decide(used[r], need, total[r]).admit
            ]

        # Router admission aging bound: examined, unplaced indices older than the current one.
        max_bypass = cfg.max_bypass
        pending_older: List[int] = []
        pb = self._placement_bypass

        def aged_block() -> bool:
            """True when an older waiting request has been passed max_bypass times."""
            return bool(max_bypass) and any(
                pb.get(new_requests[j].id, 0) >= max_bypass for j in pending_older
            )

        def place(idx: int, r: int) -> None:
            assignments[r].append(new_requests[idx])
            count[r] += 1
            kv[r] += prompt_lens[idx]
            used[r] = [u + n for u, n in zip(used[r], needs[idx])]
            placed[idx] = True
            if max_bypass:
                for j in pending_older:
                    if j < idx and not placed[j]:
                        jid = new_requests[j].id
                        pb[jid] = pb.get(jid, 0) + 1
                        self.stats.max_placement_bypass = max(
                            self.stats.max_placement_bypass, pb[jid]
                        )

        def place_closest_to_fit(idx: int, ranks: List[int]) -> None:
            need = needs[idx]
            r = min(ranks, key=lambda x: (self._gate.decide(used[x], need, total[x]).util_after, x))
            place(idx, r)
            self.stats.unfit_placed += 1

        # Best fit: request index -> (eligible ranks, cap, forbidden rank), assigned jointly
        # after the window is examined.
        joint: Optional[Dict[int, tuple]] = {} if bestfit is not None else None
        hol_hit = False
        for idx in range(examined):
            item = new_requests[idx]
            self._last_seen[item.id] = rnd
            if max_bypass:
                # Every examined index is "older" for the ones after it until it is placed.
                if aged_block():
                    # An older request reached the bound: nothing behind it is placed.
                    hol_hit = True
                    pending_older.append(idx)
                    continue
                pending_older.append(idx)
            need = needs[idx]
            cap = max_num_active_requests if self._is_generation_only(item) else regular_cap
            sp = getattr(item.request, "py_scheduling_params", None)
            target = getattr(sp, "attention_dp_rank", None) if sp is not None else None
            if target is not None:
                relax = getattr(sp, "attention_dp_relax", None)
                if 0 <= target < num_ranks and target in eligible(need, cap, None):
                    place(idx, target)
                    continue
                if relax is not None and not relax:
                    if place_unfit and 0 <= target < num_ranks and count[target] < cap:
                        place_closest_to_fit(idx, [target])
                    continue
            forbidden = guard[1] if guard is not None and item.id != guard[0] else None
            candidates = eligible(need, cap, forbidden)
            if not candidates:
                if place_unfit:
                    under_cap = [r for r in range(num_ranks) if count[r] < cap and r != forbidden]
                    if under_cap:
                        place_closest_to_fit(idx, under_cap)
                continue
            if joint is not None:
                joint[idx] = (set(candidates), cap, forbidden)
                continue
            # The largest current cost over every rank but r: the top cost, or the
            # second one when r holds the top.
            costs = [self._cost(count[r], kv[r]) for r in range(num_ranks)]
            top_rank = max(range(num_ranks), key=costs.__getitem__)
            top_cost = costs[top_rank]
            second_cost = max((costs[x] for x in range(num_ranks) if x != top_rank), default=0.0)
            best = None
            for r in candidates:
                own = self._cost(count[r] + 1, kv[r] + prompt_lens[idx])
                others = second_cost if r == top_rank else top_cost
                # A prefetch seat binds the request to that rank's next free decode
                # slot, so a rank with a regular slot left always comes first.
                key = (count[r] >= regular_cap, max(others, own), own, r)
                if best is None or key < best:
                    best = key
            place(idx, best[3])

        if joint:
            self._place_jointly(
                joint,
                bestfit,
                place,
                place_closest_to_fit,
                new_requests,
                prompt_lens,
                needs,
                count,
                used,
                total,
                regular_cap,
                place_unfit,
                num_ranks,
            )

        deferred = [item for idx, item in enumerate(new_requests) if not placed[idx]]

        # Bypass accounting and the starvation guard.
        last_placed = max((idx for idx, flag in enumerate(placed) if flag), default=-1)
        for idx in range(examined):
            req_id = new_requests[idx].id
            if placed[idx]:
                self._bypassed.pop(req_id, None)
                self._placement_bypass.pop(req_id, None)
                self._last_seen.pop(req_id, None)
                if guard is not None and guard[0] == req_id:
                    guard = None
            elif idx < last_placed:
                self._bypassed[req_id] = self._bypassed.get(req_id, 0) + 1
                self.stats.max_bypass = max(self.stats.max_bypass, self._bypassed[req_id])
        if guard is None:
            for idx in range(examined):
                req_id = new_requests[idx].id
                if placed[idx] or self._bypassed.get(req_id, 0) < cfg.starve_rounds:
                    continue
                need = needs[idx]
                guard_rank = min(
                    range(num_ranks),
                    key=lambda r: (self._gate.decide(used[r], need, total[r]).util_after, r),
                )
                guard = (req_id, guard_rank)
                self.stats.guard_activations += 1
                break
        self._guard = guard
        if rnd % _GEN_ROUTER_FORGET_ROUNDS == 0:
            stale = [k for k, v in self._last_seen.items() if rnd - v > _GEN_ROUTER_FORGET_ROUNDS]
            for req_id in stale:
                self._last_seen.pop(req_id, None)
                self._bypassed.pop(req_id, None)
                self._placement_bypass.pop(req_id, None)
        if hol_hit:
            self.stats.aged_hol_rounds += 1

        if cfg.check:
            self._last_hash = self._decision_hash(rnd, assignments, deferred)

        self.stats.observe(self, tails, assignments, deferred)
        if cfg.log_every > 0 and rnd % cfg.log_every == 0 and self.dist.tp_rank == 0:
            self.stats.log(rnd, tails)
            if bestfit is not None and cfg.bf_rank_timer > 0:
                logger.info(
                    f"{GEN_ROUTER_LOG_PREFIX} rank timer round={rnd} "
                    f"step_ms={[round(t.profile[-2] / 1000.0, 3) for t in tails]} "
                    f"kv_m={[round(t.profile[-1] / 1e6, 3) for t in tails]} "
                    f"offset_ms={[round(v, 3) for v in bestfit.rank_ms]}"
                )
        expected = max(count) if count else 0
        return assignments, expected, deferred

    def _place_jointly(
        self,
        pool,
        bestfit,
        place,
        place_closest_to_fit,
        new_requests,
        prompt_lens,
        needs,
        count,
        used,
        total,
        regular_cap,
        place_unfit,
        num_ranks,
    ) -> None:
        """Greedy joint assignment of the pooled requests (the best fit).

        Each step scores every (request, eligible rank) pair with the
        ``_BestFitRound`` cost after the placement and places the lowest key
        ``(prefetch seat only, J, -prompt, own, arrival index, rank)``. A
        placement only adds pages and a request to its rank, so eligibility only
        shrinks, and only for that rank. In the benchmark fill, what is left
        without a rank goes where it comes closest to fitting, in arrival order.
        """
        lives = {idx: bestfit.life_steps(new_requests[idx].request) for idx in pool}

        def still_eligible(idx: int, r: int, cap: int) -> bool:
            return count[r] < cap and self._gate.decide(used[r], needs[idx], total[r]).admit

        # Requests with an explicit rank were placed in arrival order after some
        # pooled requests were scored, so the pooled rank sets are re-checked first.
        for idx, (ranks, cap, _forbidden) in pool.items():
            for r in [x for x in ranks if not still_eligible(idx, x, cap)]:
                ranks.discard(r)
        while pool:
            per_h = bestfit.prepare()
            best = None
            for idx, (ranks, _cap, _forbidden) in pool.items():
                p = prompt_lens[idx]
                for r in ranks:
                    J, own = bestfit.score(per_h, r, p, lives[idx])
                    key = (count[r] >= regular_cap, J, -p, own, idx, r)
                    if best is None or key < best:
                        best = key
            if best is None:
                break
            idx, r = best[4], best[5]
            del pool[idx]
            place(idx, r)
            for other, (ranks, cap, _forbidden) in pool.items():
                if r in ranks and not still_eligible(other, r, cap):
                    ranks.discard(r)
        if place_unfit:
            for idx in sorted(pool):
                _ranks, cap, forbidden = pool[idx]
                under_cap = [x for x in range(num_ranks) if count[x] < cap and x != forbidden]
                if under_cap:
                    place_closest_to_fit(idx, under_cap)

    def _decision_hash(self, rnd: int, assignments, deferred) -> int:
        payload = (
            rnd,
            tuple(tuple(item.id for item in assignments[r]) for r in sorted(assignments)),
            tuple(item.id for item in deferred),
            self.config.digest_fields(),
            repr(self.probe.u_hi),
            self.seat_extra,
            self._guard,
            self.place_unfit,
        )
        digest = hashlib.blake2b(repr(payload).encode(), digest_size=8).digest()
        return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def rank_offsets(cfg: GenSeatRouterConfig, tails: List["GenSeatTail"]) -> List[float]:
    """Per-rank offsets in ms of the best fit.

    With ``bf_rank_timer``, each timed rank's residual of a linear fit of its
    published pre-dispatch ms against its published KV over the timed ranks,
    at the fixed slope ``bf_rank_timer_slope``, clipped to
    +-``_GEN_ROUTER_BF_RANK_TIMER_CLIP_MS``. A rank without a sample gets 0;
    fewer than ``_GEN_ROUTER_BF_RANK_TIMER_MIN_RANKS`` timed ranks give no
    offsets. Every input is allgathered, so every rank computes the same
    offsets.
    """
    num_ranks = len(tails)
    offsets = [0.0] * num_ranks
    if cfg.bf_rank_timer <= 0:
        return offsets
    pts = [(r, t.profile[-2] / 1000.0, t.profile[-1] / 1e6) for r, t in enumerate(tails)]
    pts = [(r, ms, kv) for r, ms, kv in pts if ms > 0]
    if len(pts) < _GEN_ROUTER_BF_RANK_TIMER_MIN_RANKS:
        return offsets
    n = len(pts)
    mt = sum(ms for _, ms, _ in pts) / n
    mk = sum(kv for _, _, kv in pts) / n
    slope = cfg.bf_rank_timer_slope
    clip = _GEN_ROUTER_BF_RANK_TIMER_CLIP_MS
    for r, ms, kv in pts:
        resid = ms - mt - slope * (kv - mk)
        offsets[r] += min(max(resid, -clip), clip)
    return offsets


class _BestFitRound:
    """The best-fit placement state of one routing round (``TLLM_ADP_GEN_ROUTER_PLACE=bestfit``).

    It holds, per rank, the round's live requests and KV tokens (``count`` /
    ``kv``, the router's own lists, updated by every placement) and the rank's
    offset (``rank_offsets``). A request goes to the candidate rank that keeps

        J = bf_count_coef * max_r n_r + kx * max_r (kv_r + d_r / kx)

    lowest, with ``kx = bf_kv_coef_per_mtok / 1e6`` and ``d_r`` the rank's offset
    in ms: the predicted lock-step step cost of the padded graph (busiest
    rank's request count) and of the attention wait (the busiest rank's KV,
    with a rank that runs slower than its KV predicts scored as if it held
    more). Ties go to the lower own cost ``bf_own_count_coef * n_r + kx * (kv_r
    + d_r / kx)`` after the placement (water-filling), then the lower rank id.
    A rank whose regular slots are full is taken only when no candidate has a
    regular slot. Every input is allgathered or popped, so every rank decides
    the same.
    """

    def __init__(self, cfg: GenSeatRouterConfig, tails: List["GenSeatTail"], count, kv):
        self.cfg = cfg
        self.count = count
        self.kv = kv
        self.num_ranks = len(tails)
        timer_len = 2 if cfg.bf_rank_timer > 0 else 0
        for r, tail in enumerate(tails):
            if len(tail.profile) != timer_len:
                raise ValueError(
                    f"{GEN_ROUTER_LOG_PREFIX} rank {r} published a profile of "
                    f"{len(tail.profile)} values, expected {timer_len}"
                    + (" (the rank timer)" if timer_len else "")
                )
        self.rank_ms = rank_offsets(cfg, tails)

    def life_steps(self, request) -> float:
        """Decode steps until ``request`` emits its whole output budget (inf when unknown)."""
        budget = _max_new_tokens(request)
        if budget is None:
            return math.inf
        return math.ceil(budget / _GEN_ROUTER_BF_TOKENS_PER_STEP)

    def _rank_term(self, r: int, k: float) -> float:
        """Per-rank attention-time score in KV tokens."""
        kx = self.cfg.bf_kv_coef_per_mtok / 1e6
        v = float(k)
        extra = self.rank_ms[r]
        if extra:
            # A zero KV price leaves only the KV term (the offset has no unit to convert to).
            v += extra / kx if kx > 0 else 0.0
        return v

    def prepare(self) -> tuple:
        """The live lists, the busiest rank and the top two values of n and of the term."""
        R = self.num_ranks
        ns, ks = self.count, self.kv
        u = [self._rank_term(x, ks[x]) for x in range(R)]
        n_top = max(range(R), key=lambda x: (ns[x], -x))
        n_second = max((ns[x] for x in range(R) if x != n_top), default=0)
        u_top = max(range(R), key=lambda x: (u[x], -x))
        u_second = max((u[x] for x in range(R) if x != u_top), default=-math.inf)
        return ns, ks, n_top, ns[n_top], n_second, u, u_top, u_second

    def score(self, prep: tuple, r: int, prompt_len: int, life: float) -> Tuple[float, float]:
        """``(J, own)`` of placing a request of ``prompt_len`` tokens and ``life`` steps on rank ``r``."""
        cfg = self.cfg
        g = cfg.bf_count_coef
        kx = cfg.bf_kv_coef_per_mtok / 1e6
        og = cfg.bf_own_count_coef
        ns, ks, n_top, n_max, n_second, u, u_top, u_second = prep
        alive = life > 0
        n_r = ns[r] + (1 if alive else 0)
        k_r = ks[r] + (prompt_len if alive else 0)
        u_r = self._rank_term(r, k_r)
        J = 0.0
        own = 0.0
        J += g * max(n_r, n_second if r == n_top else n_max)
        J += kx * (0.0 + max(u_r, u_second if r == u_top else u[u_top]))
        own += og * n_r + kx * (0.0 + u_r)
        return round(J, 9), round(own, 9)


class GenSeatRouterStats:
    """Counters of ``GenSeatADPRouter``; the same on every rank, logged by rank 0."""

    def __init__(self) -> None:
        self.max_bypass = 0
        self.guard_activations = 0
        self.unfit_placed = 0
        # Router admission: the aging bound's counters (cumulative).
        self.max_placement_bypass = 0
        self.aged_hol_rounds = 0
        self.reset()

    def reset(self) -> None:
        self.rounds = 0
        self.placed = 0
        self.deferred = 0
        self.n_max_sum = 0.0
        self.n_mean_sum = 0.0
        self.kv_max_sum = 0.0
        self.kv_mean_sum = 0.0
        self.cost_max_sum = 0.0
        self.cost_mean_sum = 0.0
        self.promised_sum = 0
        self.fit_refused_pending = 0
        self.host_us_sum: List[int] = []
        self.wait_us_sum: List[int] = []

    def observe(self, router: "GenSeatADPRouter", tails, assignments, deferred) -> None:
        self.rounds += 1
        self.placed += sum(len(v) for v in assignments.values())
        self.deferred += len(deferred)
        self.promised_sum += sum(sum(t.promised) for t in tails)
        self.fit_refused_pending += sum(t.num_fit_refused_pending for t in tails)
        if len(self.host_us_sum) != len(tails):
            self.host_us_sum = [0] * len(tails)
            self.wait_us_sum = [0] * len(tails)
        for r, t in enumerate(tails):
            self.host_us_sum[r] += t.prev_host_loop_us
            self.wait_us_sum[r] += t.prev_gather_wait_us
        n = [t.num_decoding for t in tails]
        if sum(n) > 0:
            kv = [t.resident_kv_tokens for t in tails]
            costs = [router._cost(a, b) for a, b in zip(n, kv)]
            self.n_max_sum += max(n)
            self.n_mean_sum += sum(n) / len(n)
            self.kv_max_sum += max(kv)
            self.kv_mean_sum += sum(kv) / len(kv)
            self.cost_max_sum += max(costs)
            self.cost_mean_sum += sum(costs) / len(costs)

    @staticmethod
    def _ratio(a: float, b: float) -> float:
        return a / b if b > 0 else 0.0

    def log(self, rnd: int, tails) -> None:
        rounds = max(self.rounds, 1)
        host_ms = [round(v / rounds / 1e3, 3) for v in self.host_us_sum]
        wait_ms = [round(v / rounds / 1e3, 3) for v in self.wait_us_sum]
        cost_tax = self._ratio(self.cost_max_sum, self.cost_mean_sum)
        logger.info(
            f"{GEN_ROUTER_LOG_PREFIX} round={rnd} rounds={self.rounds} placed={self.placed} "
            f"deferred_item_rounds={self.deferred} "
            f"n_max_over_mean={self._ratio(self.n_max_sum, self.n_mean_sum):.4f} "
            f"kv_max_over_mean={self._ratio(self.kv_max_sum, self.kv_mean_sum):.4f} "
            f"cost_tax={max(cost_tax - 1.0, 0.0):.4f} "
            f"fit_refused_pending_rank_rounds={self.fit_refused_pending} "
            f"promised_pages_mean={self.promised_sum / rounds:.1f} "
            f"max_bypass={self.max_bypass} guard_activations={self.guard_activations} "
            f"unfit_placed={self.unfit_placed} "
            f"max_placement_bypass={self.max_placement_bypass} "
            f"aged_hol_rounds={self.aged_hol_rounds} "
            f"host_loop_ms_mean_per_rank={host_ms} gather_wait_ms_mean_per_rank={wait_ms} "
            f"n_decoding={[t.num_decoding for t in tails]} "
            f"n_in_transfer={[t.num_in_transfer for t in tails]}"
        )
        self.reset()
