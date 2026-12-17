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
    3. ADPRouter.pop_requests() pops the requests to admit and may plan their ranks
    4. ADPRouter.route_requests() distributes them, following that plan

Includes:
    - DefaultADPRouter: load-balanced min-heap routing; with
      enable_kv_balanced_admission, generation-only (disaggregated decode)
      requests are admitted and placed by KV length
    - KVCacheAwareADPRouter: cache-aware routing that factors in
      prefix match length from the KV cache radix tree
"""

from __future__ import annotations

import functools
import heapq
import math
import random
import struct
from abc import ABC, abstractmethod
from collections import OrderedDict, namedtuple
from types import MappingProxyType
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Set, Tuple

from tensorrt_llm.bindings.executor import RequestType
from tensorrt_llm.logger import logger

from ..llm_request import LlmRequestState
from ..request_utils import can_process_attention_dp_request, get_from_waiting_queue
from . import adp_decode_defer
from .rank_state import (
    RankIterStatsPayload,
    RankKvCacheStats,
    RankSchedulingCounters,
    RankSpecDecodingStats,
    RankState,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

    from ..executor_request_queue import RequestQueueItem
    from .waiting_queue import WaitingQueue

HeapVal = namedtuple("HeapVal", ["num_tokens", "num_requests", "rank", "request_list"])

# KV-balanced admission chooses among this many requests at the head of the queue,
# or among all that fit when there is room for more.
KV_BALANCE_WINDOW = 32
# A request passed over in this many admitting rounds while in that window is
# admitted next (under PRIORITY, a request pushed out of the window starts over).
KV_BALANCE_MAX_SKIPPED_ROUNDS = 64
# Step-cost admission score for KV-balanced admission: the KV tokens that cost a
# decode step as much as one more request on a rank.
# A lockstep generation step pads every rank to the largest request count, so one
# request more on the busiest rank costs about as much as 300K KV tokens of
# attention there (MiniMax-M3.1 generation step at 64-80 rows per rank). Replays
# of served arrivals put the best value between 220K (8 ranks) and 400K (32
# ranks); 300K is within a few percent of the best at both.
ADMISSION_SCORE_DEFAULT_TOKENS = 300000


# The rank-state exchange runs every iteration on every attention-DP rank. Its
# payload is a flat list of ints whose length is fixed by configuration, so on a
# communicator with native int64 collectives it can be one int64 all-gather
# instead of a pickled one (a length all-gather, a byte all-gather and
# 2 x tp_size pickle passes). Exact: every rank receives the same integers.
# Every rank must use the same form, so the router stays on the pickled exchange
# until the executor's startup agreement turns the int64 form on for all ranks
# (set_int64_rank_state_exchange).


# With iteration stats on, the rank-state payload also carries the iteration's
# KV, speculative-decoding and scheduling snapshots: floats among the ints, and a
# width that differs between ranks and iterations. That payload used to need the
# pickled all-gather on every iteration. On the int64 exchange it travels as one
# typed int64 row instead: [length, float bitmask words, values as int64 (a
# float as its IEEE-754 bit pattern), zero padding] up to the widest payload the
# configuration can produce, plus a valid flag. Exact: every rank decodes the
# same ints and the bit-identical floats the pickled exchange would deliver; a
# payload that does not fit (or holds another type) makes every rank repeat the
# step pickled.
_TYPED_MASK_BITS = 62
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def _typed_int64_row(values: List[int | float], width: int) -> Tuple[List[int], bool]:
    """Encode ``values`` into a typed int64 row of ``1 + ceil(width / 62) + width`` ints.

    Returns ``(row, ok)``; ``ok`` is False (and the row all zeros) when the
    payload is longer than ``width`` or holds a value that is neither an
    integer nor a float, or an integer outside int64.
    """
    num_masks = -(-width // _TYPED_MASK_BITS)
    row_width = 1 + num_masks + width
    if len(values) > width:
        return [0] * row_width, False
    masks = [0] * num_masks
    encoded = [0] * width
    for i, value in enumerate(values):
        if isinstance(value, float):
            encoded[i] = struct.unpack("<q", struct.pack("<d", value))[0]
            masks[i // _TYPED_MASK_BITS] |= 1 << (i % _TYPED_MASK_BITS)
        elif hasattr(value, "__index__"):
            v = int(value)
            if not _INT64_MIN <= v <= _INT64_MAX:
                return [0] * row_width, False
            encoded[i] = v
        else:
            return [0] * row_width, False
    return [len(values), *masks, *encoded], True


def _typed_int64_values(row: List[int], width: int) -> List[int | float]:
    """Decode a row made by ``_typed_int64_row`` with the same ``width``."""
    num_masks = -(-width // _TYPED_MASK_BITS)
    n = int(row[0])
    masks = row[1 : 1 + num_masks]
    encoded = row[1 + num_masks : 1 + num_masks + n]
    out: List[int | float] = []
    for i, v in enumerate(encoded):
        if (int(masks[i // _TYPED_MASK_BITS]) >> (i % _TYPED_MASK_BITS)) & 1:
            out.append(struct.unpack("<d", struct.pack("<q", int(v)))[0])
        else:
            out.append(int(v))
    return out


@functools.lru_cache(maxsize=8)
def _max_rank_state_width(include_kv_cache_load: bool, include_decode_work: bool) -> int:
    """Width of the largest rank-state payload this configuration can serialize:
    every snapshot present and the queued counters on the wire."""
    stats = RankIterStatsPayload(
        has_iter_stats=1,
        kv_cache_stats=RankKvCacheStats(*([0] * RankKvCacheStats.wire_size())),
        cross_kv_cache_stats=RankKvCacheStats(*([0] * RankKvCacheStats.wire_size())),
        specdec_stats=RankSpecDecodingStats(*([0] * RankSpecDecodingStats.wire_size())),
        scheduling_counters=RankSchedulingCounters(),
        num_queued_context_requests=1,
        has_pending_work=True,
    )
    return len(
        RankState(rank=0, iter_stats=stats).serialize(
            include_kv_cache_load, include_decode_work=include_decode_work
        )
    )


def _int64_payload(values: List[int]) -> Tuple[List[int], List[object]]:
    """``values`` as plain ints for the int64 exchange, and the values that are
    not integers (each sent as 0)."""
    out = []
    invalid = []
    for value in values:
        if isinstance(value, float) or not hasattr(value, "__index__"):
            invalid.append(value)
            out.append(0)
        else:
            out.append(int(value))
    return out, invalid


# Context-work placement remembers each conversation's last prompt length (see
# DefaultADPRouter.enable_context_work_routing); this many conversations at most.
CTX_WORK_MAX_CONVERSATIONS = 1 << 16


def _is_context_only_request(req_item) -> bool:
    """Context-only (disaggregated prefill) request without child requests."""
    request = req_item.request
    if request is None or req_item.child_req_ids:
        return False
    return request.request_type == RequestType.REQUEST_TYPE_CONTEXT_ONLY


def _prompt_trimmed_prefix(request) -> int:
    """Prompt ids a prompt-tail transport left out (llmapi/engine_client/prompt_tail.py)."""
    trimmed = getattr(request, "py_prompt_trimmed_prefix", 0) if request is not None else 0
    return trimmed if isinstance(trimmed, int) else 0


def _num_input_tokens(request) -> int:
    """Token count via the cheap num_input_tokens accessor (avoids materializing
    input_token_ids), counting left-out prompt ids; 0 when request is None."""
    if request is None:
        return 0
    trimmed = _prompt_trimmed_prefix(request)
    num_input_tokens = getattr(request, "num_input_tokens", None)
    if isinstance(num_input_tokens, int):
        return num_input_tokens + trimmed
    return len(getattr(request, "input_token_ids", [])) + trimmed


def _item_num_input_tokens(req_item: RequestQueueItem) -> int:
    """Prompt length of a queued request, also when it travels without its prompt."""
    if req_item.num_input_tokens is not None:
        return req_item.num_input_tokens + _prompt_trimmed_prefix(req_item.request)
    return _num_input_tokens(req_item.request)


_NEW_CONV_PLACEMENTS = ("round_robin", "least_queued", "least_tokens", "least_prefill")


def _pending_prefill_tokens(req) -> int:
    """Prefill tokens a live request still computes on this rank: its remaining context once
    started, else the router's uncached-prefill estimate or its whole prompt."""
    if not req.is_context_init_state:
        return 0
    if req.context_current_position > 0:
        return req.context_remaining_length
    estimate = req.py_uncached_prefill_tokens
    return req.prompt_len if estimate is None else estimate


def _is_kv_balanced_request(req_item) -> bool:
    """Generation-only request without child requests or ``attention_dp_rank``."""
    request = req_item.request
    if request is None or req_item.child_req_ids:
        return False
    if request.request_type != RequestType.REQUEST_TYPE_GENERATION_ONLY:
        return False
    scheduling_params = getattr(request, "py_scheduling_params", None)
    return scheduling_params is None or scheduling_params.attention_dp_rank is None


def plan_kv_balanced_admission(
    candidate_tokens: List[int],
    candidate_forced: List[bool],
    rank_tokens: List[int],
    rank_num_requests: List[int],
    max_requests_per_rank: int,
    max_new_requests: int,
    candidate_groups: Optional[List[int]] = None,
    request_cost_tokens: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """Plan which candidates to admit and on which rank.

    A lockstep decode step waits for the rank with the most KV and for the rank
    with the most requests. No admission takes a rank above the largest request
    count, or above the fair share after this round if that is higher, while
    another rank can take it. Groups are admitted in order: whole groups first,
    then, in the first group that does not fit, each slot takes the candidate
    that brings its rank closest to the mean load (forced candidates first).
    Candidates of whole groups are placed together, largest first: to the rank
    each leaves closest below the KV maximum (best fit) when the whole window is
    admitted, otherwise to the least-loaded rank.

    Args:
        candidate_tokens: KV tokens of each candidate, in queue order.
        candidate_forced: Whether each candidate must be admitted first.
        rank_tokens: KV tokens per rank.
        rank_num_requests: Requests per rank.
        max_requests_per_rank: Request slots per rank.
        max_new_requests: Upper bound on the number of admissions.
        candidate_groups: Admission group of each candidate (see
            ``WaitingQueue.admission_groups``); ``None`` is one group.
        request_cost_tokens: When set, whole-group candidates go to the rank
            that minimizes the predicted step cost after admission instead of
            best fit: ``T * max(count) + max(kv) + max(T * count + kv)`` over
            ranks, where ``T`` is this value (KV tokens that cost a step as much
            as one request), then the smallest sum of squared per-rank costs.
            The score prices request counts itself, so it replaces the count
            cap above; ``max_requests_per_rank`` still binds. Integer
            arithmetic, so all ranks plan the same placement.

    Returns:
        ``(candidate_index, rank)`` pairs in admission order.
    """
    loads = list(rank_tokens)
    counts = list(rank_num_requests)
    num_ranks = len(counts)
    free_slots = sum(max(0, max_requests_per_rank - count) for count in counts)
    budget = min(max_new_requests, free_slots, len(candidate_tokens))
    plan: List[Tuple[int, int]] = []
    if budget <= 0:
        return plan
    if candidate_groups is None:
        candidate_groups = [0] * len(candidate_tokens)
    count_cap = max(max(counts), math.ceil((sum(counts) + budget) / num_ranks))

    def count_rise(rank: int) -> int:
        return max(0, counts[rank] + 1 - count_cap)

    def open_ranks() -> List[int]:
        return [r for r in range(num_ranks) if counts[r] < max_requests_per_rank]

    def best_fit_rank(tokens: int) -> int:
        max_load = max(loads)

        def key(rank: int) -> Tuple[int, int, int, int]:
            load_rise = max(0, loads[rank] + tokens - max_load)
            if count_rise(rank) == 0 and load_rise == 0:
                return 0, 0, max_load - loads[rank] - tokens, rank
            return count_rise(rank), load_rise, loads[rank], rank

        return min(open_ranks(), key=key)

    def least_loaded_rank() -> int:
        return min(open_ranks(), key=lambda r: (count_rise(r), loads[r], counts[r], r))

    def score_rank(tokens: int) -> int:
        cost_tokens = request_cost_tokens
        rank_costs = [cost_tokens * counts[r] + loads[r] for r in range(num_ranks)]
        # Rank-independent terms, once per candidate (linear in ranks, not quadratic).
        top_count, top_load, top_cost = max(counts), max(loads), max(rank_costs)
        sum_squares = sum(c * c for c in rank_costs)

        def key(rank: int) -> Tuple[int, int, int]:
            max_count = max(top_count, counts[rank] + 1)
            max_load = max(top_load, loads[rank] + tokens)
            new_cost = rank_costs[rank] + cost_tokens + tokens
            max_cost = max(top_cost, new_cost)
            spread = sum_squares - rank_costs[rank] ** 2 + new_cost**2
            return cost_tokens * max_count + max_load + max_cost, spread, rank

        return min(open_ranks(), key=key)

    def admit(idx: int, rank: int) -> None:
        plan.append((idx, rank))
        loads[rank] += candidate_tokens[idx]
        counts[rank] += 1

    whole: List[int] = []
    partial: List[int] = []
    for group in dict.fromkeys(candidate_groups):
        members = [i for i, g in enumerate(candidate_groups) if g == group]
        if len(members) > budget:
            partial = members
            break
        whole += members
        budget -= len(members)
        if budget == 0:
            break

    # Candidates admitted in the same round start together, so queue order does
    # not bind their placement.
    window_admitted = len(whole) == len(candidate_tokens)
    for idx in sorted(whole, key=lambda i: (-candidate_tokens[i], i)):
        if request_cost_tokens:
            rank = score_rank(candidate_tokens[idx])
        elif window_admitted:
            rank = best_fit_rank(candidate_tokens[idx])
        else:
            rank = least_loaded_rank()
        admit(idx, rank)

    if partial and budget:
        avg_candidate_tokens = sum(candidate_tokens[i] for i in partial) / len(partial)
        target = (sum(loads) + avg_candidate_tokens * budget) / num_ranks
        for _ in range(budget):
            forced = [idx for idx in partial if candidate_forced[idx]]
            if forced:
                idx, rank = forced[0], best_fit_rank(candidate_tokens[forced[0]])
            else:
                _, _, idx, rank = min(
                    (count_rise(r), abs(candidate_tokens[i] - (target - loads[r])), i, r)
                    for r in open_ranks()
                    for i in partial
                )
            admit(idx, rank)
            partial.remove(idx)
    return plan


def decode_requests(active_requests) -> list:
    """The rank's requests in generation (attention-DP padding dummies excluded)."""
    return [
        req
        for req in active_requests
        if req.state == LlmRequestState.GENERATION_IN_PROGRESS
        and getattr(req, "is_attention_dp_dummy", False) is not True
    ]


def decode_work(active_requests) -> Tuple[int, int]:
    """Requests in generation and their prompt tokens: the rank's decode work this step."""
    reqs = decode_requests(active_requests)
    return len(reqs), sum(int(req.py_orig_prompt_len) for req in reqs)


def is_retiring_request(request) -> bool:
    """True if ``request`` has produced its final token and is being torn down."""
    return request.state == LlmRequestState.GENERATION_TO_COMPLETE


def build_active_requests_for_overlap(active_requests):
    """Return ``active_requests`` without the requests that are already retiring."""
    return [req for req in active_requests if not is_retiring_request(req)]


def count_retiring_requests(active_requests) -> int:
    """Count the retiring requests in ``active_requests``."""
    return sum(1 for req in active_requests if is_retiring_request(req))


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
        pop_requests:   WaitingQueue, list[RankState] -> list[Request], planned ranks
        route_requests: list[RankState], list[Request], planned ranks
                        -> dict[rank, list[Request]]
    """

    # Whether routing reads prompt token ids; if not, ranks receive only the prompts they own.
    reads_prompt_tokens: bool = False

    def __init__(self, dist: Distributed, has_seq_slot_headroom: bool = False):
        self.dist = dist
        self.exclude_retiring_requests = has_seq_slot_headroom
        # Decode deferral (adp_decode_defer), armed by generation-worker routers.
        self.decode_defer: Optional[adp_decode_defer.DecodeDeferPolicy] = None

    def admission_rank(self, req_item: RequestQueueItem) -> Optional[int]:
        """The only rank a waiting request may be admitted on, or ``None`` for any.

        A request whose admission rank is full stays queued; the answer must
        depend only on state every rank holds identically.
        """
        return None

    @classmethod
    def create(
        cls,
        dist: "Distributed",
        has_seq_slot_headroom: bool,
        kv_cache_manager=None,
        attention_dp_config=None,
        async_transfer_manager=None,
        kv_balanced_admission_planner=None,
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

        Returns:
            A ConversationAwareADPRouter if kv_cache_routing_conversation_affinity
            is set; otherwise a KVCacheAwareADPRouter if enable_kv_cache_aware_routing
            is set, the kv_cache_manager has block reuse enabled and helix CP is
            off; otherwise a DefaultADPRouter.
        """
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
                home_wait_rounds=attention_dp_config.kv_cache_routing_home_wait_rounds,
                strict_affinity=attention_dp_config.kv_cache_routing_strict_conversation_affinity,
                strict_affinity_max_wait_iters=(
                    attention_dp_config.kv_cache_routing_strict_affinity_max_wait_iters
                ),
            )

        if (
            attention_dp_config is not None
            and attention_dp_config.enable_kv_cache_aware_routing
            and kv_cache_manager is not None
            and kv_cache_manager.enable_block_reuse
        ):
            if dist.has_cp_helix:
                # Each helix CP rank probes prefix matches in its own slice of the
                # KV cache, so the CP ranks of a DP group could route one request
                # to different DP ranks, and that request would never pass
                # DisaggTransferCoordinator.align_gen_admission_across_cp (see
                # _use_max_load_across_cp). V2 rejects block reuse only under
                # disaggregated helix CP, so both managers can get here.
                logger.warning(
                    "attention_dp_config.enable_kv_cache_aware_routing is not "
                    "supported with helix context parallelism; falling back to "
                    "load-based attention-DP routing."
                )
                return DefaultADPRouter(dist=dist, has_seq_slot_headroom=has_seq_slot_headroom)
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

        return DefaultADPRouter(
            dist=dist,
            has_seq_slot_headroom=has_seq_slot_headroom,
            kv_balanced_admission=(
                attention_dp_config is not None and attention_dp_config.enable_kv_balanced_admission
            ),
            kv_balanced_admission_planner=kv_balanced_admission_planner,
        )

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
        forward_work: tuple[int, int] | None = None,
        num_connector_transfers: int = 0,
        connector_poll_failed: bool = False,
        include_kv_cache_load: bool = False,
        extra_flags: list[int] | None = None,
        num_pending_new_requests: int = 0,
        iter_stats_enabled: bool = False,
    ) -> list[RankState] | tuple[list[RankState], list[list[int]]]:
        """Build local RankState, allgather across DP ranks, return all states.

        Under helix CP, each state's ``num_active_requests`` and
        ``num_active_tokens`` are that DP rank's maximum across the CP group
        (see ``_use_max_load_across_cp``).

        Args:
            active_requests: Currently active LlmRequests on this rank.
            new_requests: New requests popped from the waiting queue.
                Currently unused; reserved for future routers that need
                new-request info (e.g. KV-cache-aware routing).
            iter_stats_payload: Completed previous-iteration stats payload to
                piggyback on this allgather, if one is pending.
            forward_work: Context and generation work eligible before this
                iteration polls transfers, used by conditional attention DP.
            num_connector_transfers: Owner-local transfers or completed loads
                awaiting response delivery before their slots can be freed.
            connector_poll_failed: Whether the local completion poll failed;
                all owners must then enter the executor's error vote.
            include_kv_cache_load: Whether the KV-cache load telemetry fields are
                part of the serialized payload.
            extra_flags: Fixed-length ints appended to this rank's payload
                (every rank passes the same length). When given, returns
                ``(states, extra_rows)`` with each rank's ints in rank order.
            num_pending_new_requests: Snapshot of this rank's not-yet-fetched
                request count to piggyback on this allgather. Only rank 0
                feeds the request queue, so callers pass a non-zero value
                there exclusively (see RankState.num_pending_new_requests).
            iter_stats_enabled: Whether iteration stats are collected. It must be
                identical on every rank (config-derived, not "a payload is
                pending"), because it picks the collective.
        """
        local_state = self._build_local_rank_state(
            active_requests,
            new_requests,
            iter_stats_payload,
            num_pending_new_requests,
            forward_work,
            num_connector_transfers,
            connector_poll_failed,
        )
        states, extra_rows = self._exchange_rank_states(
            local_state, include_kv_cache_load, extra_flags or [], iter_stats_enabled
        )
        if extra_flags is not None:
            return states, extra_rows
        return states

    def gather_all_rank_states_with_extras(
        self,
        active_requests: list[LlmRequest],
        extra_ints: list[int],
        *,
        iter_stats_payload: RankIterStatsPayload | None = None,
        include_kv_cache_load: bool = False,
        num_pending_new_requests: int = 0,
    ) -> tuple[list[RankState], list[list[int]]]:
        """``gather_all_rank_states`` with extra per-rank ints on the same allgather.

        The executor uses this to fold its other fixed-width per-iteration
        votes (enable_packed_sync) into the RankState exchange: ``extra_ints``
        is appended to the serialized RankState, the vector rides the same
        int64 tensor transport (``Distributed.allgather_ints``), and the extras
        are stripped again on receipt. Every rank must pass the same number of
        extras. Returns ``(states, extras_per_rank)``, both indexed by TP rank.
        The router's own state construction and routing logic are untouched.
        """
        local_state = self._build_local_rank_state(
            active_requests, None, iter_stats_payload, num_pending_new_requests
        )
        include_decode_work = self.decode_defer is not None
        state_ints = local_state.serialize(
            include_kv_cache_load, include_decode_work=include_decode_work
        )
        width = len(state_ints)
        rows = self.dist.allgather_ints([*state_ints, *extra_ints])
        states = [
            RankState.deserialize(data=row[:width], include_decode_work=include_decode_work)
            for row in rows
        ]
        extras = [list(row[width:]) for row in rows]
        self._plan_decode_defer(states)
        return states, extras

    def _build_local_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem] | None,
        iter_stats_payload: RankIterStatsPayload | None,
        num_pending_new_requests: int,
        forward_work: tuple[int, int] | None = None,
        num_connector_transfers: int = 0,
        connector_poll_failed: bool = False,
    ) -> RankState:
        if self.exclude_retiring_requests:
            active_requests_for_overlap = build_active_requests_for_overlap(active_requests)
            num_retiring_requests = len(active_requests) - len(active_requests_for_overlap)
        else:
            active_requests_for_overlap = active_requests
            num_retiring_requests = 0
        local_state = self.create_rank_state(active_requests_for_overlap, new_requests or [])
        local_state.num_retiring_requests = num_retiring_requests
        local_state.copy_iter_stats_from(iter_stats_payload)
        local_state.num_pending_new_requests = num_pending_new_requests
        if forward_work is not None:
            local_state.num_context_requests, local_state.num_generation_requests = forward_work
        local_state.num_connector_transfers = num_connector_transfers
        local_state.connector_poll_failed = connector_poll_failed
        if self.dist.has_cp_helix:
            self._use_max_load_across_cp(local_state)
        defer = self.decode_defer
        if defer is not None:
            decoding = decode_requests(active_requests_for_overlap)
            local_state.num_decode_requests = len(decoding)
            local_state.num_decode_tokens = sum(int(req.py_orig_prompt_len) for req in decoding)
            (
                local_state.num_decode_holdable,
                local_state.num_decode_hold_tokens,
            ) = defer.prepare(decoding)
        return local_state

    def _exchange_rank_states(
        self,
        local_state: RankState,
        include_kv_cache_load: bool,
        extra_flags: list[int],
        iter_stats_enabled: bool = False,
    ) -> tuple[list[RankState], list[list[int]]]:
        """All-gather ``local_state`` (plus ``extra_flags``) and return every rank's state and extra ints."""
        defer = self.decode_defer
        payload = local_state.serialize(
            include_kv_cache_load, include_decode_work=defer is not None
        )
        num_extra = len(extra_flags)
        if num_extra:
            payload = [*payload, *extra_flags]
        if iter_stats_enabled:
            # The iteration payload carries a float hit rate and a KV snapshot
            # that only some ranks hold, so its width and types differ between
            # ranks: the typed int64 row carries it on the int64 exchange,
            # otherwise only the object gather does.
            if self.uses_int64_rank_state_exchange():
                width = num_extra + _max_rank_state_width(include_kv_cache_load, defer is not None)
                responses = self._allgather_typed_rank_payloads(payload, width)
            else:
                responses = self.dist.tp_allgather(payload)
        else:
            responses = self._allgather_rank_payloads(payload)
        if num_extra:
            extra_rows = [list(resp[-num_extra:]) for resp in responses]
            responses = [resp[:-num_extra] for resp in responses]
        else:
            extra_rows = [[] for _ in responses]
        states = [
            RankState.deserialize(data=resp, include_decode_work=defer is not None)
            for resp in responses
        ]
        self._plan_decode_defer(states)
        return states, extra_rows

    def _plan_decode_defer(self, states: list[RankState]) -> None:
        defer = self.decode_defer
        if defer is not None:
            defer.plan(
                [s.num_decode_requests for s in states],
                [s.num_decode_tokens for s in states],
                [s.num_decode_holdable for s in states],
                [s.num_decode_hold_tokens for s in states],
            )

    def gather_iter_stats(self, iter_stats_payload: RankIterStatsPayload | None) -> list[RankState]:
        """Allgather only this rank's pending iteration stats across DP ranks.

        Unlike ``gather_all_rank_states`` this enters no CP collective, so
        under helix CP each TP group can call it a different number of times.

        Args:
            iter_stats_payload: Pending iteration stats payload, if any.

        Returns:
            One state per DP rank, holding its rank and iteration stats and no load.
        """
        local_state = RankState(rank=self.dist.tp_rank)
        local_state.copy_iter_stats_from(iter_stats_payload)
        responses = self.dist.tp_allgather(local_state.serialize())
        return [RankState.deserialize(data=resp) for resp in responses]

    def wants_int64_rank_state_exchange(self) -> bool:
        """Whether this rank can take the int64 rank-state exchange: its
        communicator has native int64 collectives."""
        return bool(getattr(type(self.dist), "native_int64_collectives", False))

    def set_int64_rank_state_exchange(self, enabled: bool) -> None:
        """Use the int64 rank-state exchange from now on (or the pickled one).

        Every rank must call this with the same value at the same point of its
        exchange sequence; the executor's startup agreement does.
        """
        self._int64_rank_state = bool(enabled)

    def uses_int64_rank_state_exchange(self) -> bool:
        """Whether the rank-state exchange is one native int64 all-gather."""
        return getattr(self, "_int64_rank_state", False)

    def rank_state_payload_width(self, include_kv_cache_load: bool, num_extra: int = 0) -> int:
        """Ints each rank sends on the rank-state exchange with this configuration
        and ``num_extra`` extra flags (the int64 form adds one validity flag)."""
        local_state = RankState(rank=0)
        return num_extra + len(
            local_state.serialize(
                include_kv_cache_load, include_decode_work=self.decode_defer is not None
            )
        )

    def _allgather_rank_payloads(self, payload: List[int]) -> List[List[int]]:
        """All-gather each rank's flat rank-state payload (see ``set_int64_rank_state_exchange``).

        On the int64 exchange each rank appends whether its payload is all
        integers. When any rank's payload is not, every rank repeats the
        exchange pickled, so all ranks enter the same collectives and receive
        what the pickled exchange carries.
        """
        if not self.uses_int64_rank_state_exchange():
            # Main's exchange: the fixed-size flat int list as one int64 all-gather.
            return [resp.tolist() for resp in self.dist.tp_allgather_int64(payload)]
        values, invalid = _int64_payload(payload)
        rows = self.dist.tp_allgather_int64([*values, int(not invalid)]).tolist()
        invalid_ranks = [rank for rank, row in enumerate(rows) if not row[-1]]
        if not invalid_ranks:
            return [row[:-1] for row in rows]
        logger.warning(
            f"Rank-state payload of rank(s) {invalid_ranks} is not all integers"
            f"{f' (this rank: {invalid[:4]!r})' if invalid else ''}; "
            "this step exchanges it pickled on every rank"
        )
        return self.dist.tp_allgather(payload)

    def _allgather_typed_rank_payloads(
        self, payload: List[int | float], width: int
    ) -> List[List[int | float]]:
        """All-gather variable-width int/float rank-state payloads as typed int64
        rows (see ``_typed_int64_row``).

        When any rank's payload does not fit the row, every rank repeats the
        exchange pickled, so all ranks enter the same collectives and receive
        what the pickled exchange carries.
        """
        row, ok = _typed_int64_row(payload, width)
        rows = self.dist.tp_allgather_int64([*row, int(ok)]).tolist()
        invalid_ranks = [rank for rank, r in enumerate(rows) if not r[-1]]
        if not invalid_ranks:
            return [_typed_int64_values(r[:-1], width) for r in rows]
        logger.warning(
            f"Rank-state payload of rank(s) {invalid_ranks} does not fit the typed "
            f"int64 row ({len(payload)} values, width {width}); this step exchanges "
            "it pickled on every rank"
        )
        return self.dist.tp_allgather(payload)

    def _use_max_load_across_cp(self, local_state: RankState) -> None:
        """Replace this DP rank's request and token counts with their CP-group maximum.

        The CP ranks of one DP group must pop and route the same new requests.
        If they route a request to different DP ranks, it never passes
        ``DisaggTransferCoordinator.align_gen_admission_across_cp`` and never
        starts.

        A client cancel or a transfer timeout can retire a request on one CP
        rank before its peers, so the CP ranks' own loads can differ. With the
        maximum, every CP rank gathers the same loads over TP, and no CP rank
        goes over ``max_num_active_requests``.
        """
        loads_per_cp_rank = self.dist.cp_allgather_int64(
            [local_state.num_active_requests, local_state.num_active_tokens]
        )
        max_requests, max_tokens = loads_per_cp_rank.max(axis=0)
        local_state.num_active_requests = int(max_requests)
        local_state.num_active_tokens = int(max_tokens)

    def pop_requests(
        self,
        waiting_queue: WaitingQueue,
        all_rank_states: list[RankState],
        max_new_requests: int,
        max_num_active_requests: int,
        kv_balance: bool = True,
    ) -> Tuple[List[RequestQueueItem], Dict[int, int]]:
        """Pop the requests to admit; FIFO by default.

        Every rank sees the same queue and rank states, so all ranks pop the same
        requests.

        Args:
            waiting_queue: Queue to pop from.
            all_rank_states: State of all ranks (from allgather).
            max_new_requests: Maximum number of requests to admit.
            max_num_active_requests: Maximum active requests per rank.
            kv_balance: Whether the router may admit by KV load.

        Returns:
            The requests to admit, and the ranks planned for them (request id ->
            rank) to pass to ``route_requests``; empty when no ranks are planned.
        """
        requests = get_from_waiting_queue(
            waiting_queue,
            max_new_requests,
            enable_attention_dp=True,
            max_num_active_requests=max_num_active_requests,
            all_ranks_num_active_requests=[s.num_active_requests for s in all_rank_states],
            router=self,
        )
        return requests, {}

    @staticmethod
    def _assign_explicit_dp_ranks(
        requests: List["RequestQueueItem"],
        all_ranks_new_requests: Dict[int, List["RequestQueueItem"]],
        all_ranks_num_active_requests: List[int],
        max_num_active_requests: int,
    ) -> List["RequestQueueItem"]:
        """Place requests carrying an explicit ``attention_dp_rank`` on that rank
        (while it is under ``max_num_active_requests``) and return the rest for
        load-balanced assignment. Mutates the ``all_ranks_*`` accumulators in
        place. Shared by Default and ConversationAware routers.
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
            ):
                all_ranks_num_active_requests[target_dp_rank] += 1
                all_ranks_new_requests[target_dp_rank].append(req_item)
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

    def gather_prefix_matches(self, new_requests: list[RequestQueueItem]) -> None:
        """Prepare prefix matches before routing a nonempty batch on every rank.

        Only cache-aware routing needs a collective here.
        """

    @abstractmethod
    def route_requests(
        self,
        all_rank_states: list[RankState],
        new_requests: list[RequestQueueItem],
        max_num_active_requests: int,
        placement: Optional[Dict[int, int]] = None,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int]:
        """Assign new requests to ranks based on gathered rank states.

        Args:
            all_rank_states: State of all ranks (from allgather).
            new_requests: New RequestQueueItems to distribute.
            max_num_active_requests: Maximum active requests per rank.
            placement: Ranks planned by ``pop_requests`` (request id -> rank).
                When not empty, it covers every request in ``new_requests``.
                Routers whose ``pop_requests`` plans no ranks ignore it.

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

    With ``kv_balanced_admission`` (``AttentionDpConfig.enable_kv_balanced_admission``),
    generation-only requests are admitted by KV load: while the first
    ``KV_BALANCE_WINDOW`` queued requests (or all that fit) are all such requests,
    ``pop_requests`` plans admission and placement together
    (``plan_kv_balanced_admission``, ordered by ``WaitingQueue.admission_groups``)
    and returns the planned ranks, which ``route_requests`` follows. A single
    rank, warmup and the benchmark fill phase admit in queue order. Placement
    follows the predicted step cost (see ``plan_kv_balanced_admission``) with
    ``ADMISSION_SCORE_DEFAULT_TOKENS``.

    With context-work placement (``enable_context_work_routing``), context-only
    requests go to the rank with the fewest context tokens still to compute.

    A model may replace the admission window and planner through
    ``RuntimeHooks.kv_balanced_admission_planner``.
    """

    def __init__(
        self,
        dist: Distributed,
        has_seq_slot_headroom: bool = False,
        kv_balanced_admission: bool = False,
        kv_balanced_admission_planner=None,
    ):
        super().__init__(dist, has_seq_slot_headroom=has_seq_slot_headroom)
        # Context-work placement (off until enable_context_work_routing).
        self._ctx_work_route = False
        # Conversation id -> prompt length of its last routed request.
        self._ctx_conv_prompt: "OrderedDict[str, int]" = OrderedDict()
        # Request id -> its context tokens to compute, estimated when routed.
        self._ctx_work_estimates: Dict[int, int] = {}
        self.kv_balanced_admission = kv_balanced_admission
        # A model's RuntimeHooks.kv_balanced_admission_planner; None: the window
        # and plan_kv_balanced_admission below.
        self._kv_balanced_admission_planner = kv_balanced_admission_planner
        if kv_balanced_admission and kv_balanced_admission_planner is not None:
            logger.info(
                "Attention DP: KV-balanced admission uses the model's planner "
                f"{type(kv_balanced_admission_planner).__name__}"
            )
        # Request-equivalent KV tokens of the step-cost admission score, or None.
        self.admission_score_tokens = (
            ADMISSION_SCORE_DEFAULT_TOKENS if kv_balanced_admission else None
        )
        if self.admission_score_tokens:
            logger.info(
                f"KV-balanced admission uses the step-cost score "
                f"({self.admission_score_tokens} KV tokens per request)"
            )
        if kv_balanced_admission:
            # A generation worker: hold requests of the most expensive rank out
            # of a step when that shortens the step enough (adp_decode_defer).
            pp_size = getattr(dist, "pp_size", 1)
            self.decode_defer = adp_decode_defer.DecodeDeferPolicy.for_rank(
                rank=dist.tp_rank,
                world=dist.tp_size,
                pipeline_parallel=isinstance(pp_size, int) and pp_size > 1,
            )
            adp_decode_defer.set_active_policy(self.decode_defer)
        # Request id -> admitting rounds it was passed over in the window.
        self._kv_balance_skipped_rounds: Dict[int, int] = {}

    def enable_context_work_routing(self) -> None:
        """Place context-only requests by the context tokens each rank still computes.

        With attention DP a context step lasts as long as its busiest rank. A
        rank's prompt lengths and request count say little about the work left
        on it when most of each prompt comes from a prefix cache: one rank can
        hold a long uncached prompt for many steps while the other drains its
        short ones and runs part-empty. In this mode every rank reports, as its
        ``num_active_tokens``, the context tokens its requests have left to
        compute, and each new context-only request (largest first) goes to the
        rank with the fewest, as long as the rank is under
        ``max_num_active_requests``. A request's work is its prompt length
        minus the prompt length of its conversation's previous request (that
        prefix is expected to be cached), or its whole prompt for a new
        conversation; once it runs, its remaining context length bounds it.
        Every rank routes the same requests from the same gathered states and
        updates the same conversation memory, so all ranks agree on the
        placement. Placement only: no request's tokens or results change.
        """
        self._ctx_work_route = True

    def _pending_context_tokens(self, active_requests: list[LlmRequest]) -> int:
        """Context tokens this rank's requests have left to compute (estimate)."""
        estimates = self._ctx_work_estimates
        live: Dict[int, int] = {}
        pending = 0
        for req in active_requests:
            if req.is_dummy:
                continue
            remaining = req.context_remaining_length
            if remaining <= 0:
                continue
            estimate = estimates.get(req.py_request_id)
            if estimate is not None:
                live[req.py_request_id] = estimate
                remaining = min(remaining, estimate)
            pending += remaining
        self._ctx_work_estimates = live
        return pending

    def _estimate_context_work(self, req_item: RequestQueueItem) -> int:
        """Context tokens ``req_item`` is expected to compute; records its conversation's prompt length."""
        tokens = _item_num_input_tokens(req_item)
        conv_id = ConversationAwareADPRouter._conversation_id(req_item)
        if conv_id is None:
            return tokens
        previous = self._ctx_conv_prompt.pop(conv_id, None)
        self._ctx_conv_prompt[conv_id] = tokens
        while len(self._ctx_conv_prompt) > CTX_WORK_MAX_CONVERSATIONS:
            self._ctx_conv_prompt.popitem(last=False)
        if previous is not None and previous <= tokens:
            return max(1, tokens - previous)
        return tokens

    def _route_by_context_work(
        self,
        requests: List[RequestQueueItem],
        all_ranks_new_requests: Dict[int, List[RequestQueueItem]],
        all_ranks_num_active_requests: List[int],
        all_ranks_pending_tokens: List[int],
        max_num_active_requests: int,
    ) -> None:
        """Place ``requests`` (context-only) by pending context tokens; mutates the accumulators."""
        work = list(all_ranks_pending_tokens)
        counts = all_ranks_num_active_requests
        estimated = [(self._estimate_context_work(item), item) for item in requests]
        estimated.sort(key=lambda pair: -pair[0])
        for tokens, item in estimated:
            ranks = [r for r in range(len(counts)) if counts[r] < max_num_active_requests]
            rank = min(ranks or range(len(counts)), key=lambda r: (work[r], counts[r], r))
            all_ranks_new_requests[rank].append(item)
            work[rank] += tokens
            counts[rank] += 1
            self._ctx_work_estimates[item.id] = tokens

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        if self._ctx_work_route:
            num_active_tokens = self._pending_context_tokens(active_requests)
        elif self.dist.has_cp_helix:
            num_active_tokens = sum(req.total_input_len_cp for req in active_requests)
        else:
            num_active_tokens = sum(req.py_orig_prompt_len for req in active_requests)
        return RankState(
            rank=self.dist.tp_rank,
            num_active_requests=len(active_requests),
            num_active_tokens=num_active_tokens,
        )

    def pop_requests(
        self,
        waiting_queue: WaitingQueue,
        all_rank_states: list[RankState],
        max_new_requests: int,
        max_num_active_requests: int,
        kv_balance: bool = True,
    ) -> Tuple[List[RequestQueueItem], Dict[int, int]]:
        # A single rank has no placement to choose.
        if (
            not (self.kv_balanced_admission and kv_balance)
            or max_new_requests <= 0
            or len(all_rank_states) <= 1
        ):
            return super().pop_requests(
                waiting_queue, all_rank_states, max_new_requests, max_num_active_requests
            )
        free_slots = sum(
            max(0, max_num_active_requests - s.num_active_requests) for s in all_rank_states
        )
        planner = self._kv_balanced_admission_planner
        window = waiting_queue.peek_requests(
            planner.window(max_new_requests, free_slots)
            if planner is not None
            else max(KV_BALANCE_WINDOW, min(max_new_requests, free_slots))
        )
        if not window or not all(_is_kv_balanced_request(item) for item in window):
            return super().pop_requests(
                waiting_queue, all_rank_states, max_new_requests, max_num_active_requests
            )

        skipped_rounds = self._kv_balance_skipped_rounds
        # The step-cost score applies only to the engine's own planner.
        plan_kwargs = (
            {} if planner is not None else {"request_cost_tokens": self.admission_score_tokens}
        )
        plan = (planner.plan if planner is not None else plan_kv_balanced_admission)(
            candidate_tokens=[_item_num_input_tokens(item) for item in window],
            candidate_forced=[
                skipped_rounds.get(item.id, 0) >= KV_BALANCE_MAX_SKIPPED_ROUNDS for item in window
            ],
            rank_tokens=[s.num_active_tokens for s in all_rank_states],
            rank_num_requests=[s.num_active_requests for s in all_rank_states],
            max_requests_per_rank=max_num_active_requests,
            max_new_requests=max_new_requests,
            candidate_groups=waiting_queue.admission_groups(window),
            **plan_kwargs,
        )
        chosen = [window[idx] for idx in sorted(idx for idx, _ in plan)]
        placement = {window[idx].id: rank for idx, rank in plan}
        chosen_ids = set(placement)
        if chosen_ids:
            # Pop the window and put the rest back in order (no remove_by_ids).
            popped = [waiting_queue.pop_request() for _ in window]
            waiting_queue.prepend_requests(item for item in popped if item.id not in chosen_ids)
            waiting_queue.mark_admitted(chosen)
        # Only a round that admitted something passes the others over.
        skipped = 1 if chosen else 0
        self._kv_balance_skipped_rounds = {
            item.id: skipped_rounds.get(item.id, 0) + skipped
            for item in window
            if item.id not in chosen_ids
        }
        return chosen, placement

    def route_requests(
        self,
        all_rank_states: list[RankState],
        new_requests: list[RequestQueueItem],
        max_num_active_requests: int,
        placement: Optional[Dict[int, int]] = None,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int]:
        tp_size = len(all_rank_states)
        all_ranks_new_requests: Dict[int, List[RequestQueueItem]] = {
            s.rank: [] for s in all_rank_states
        }
        all_ranks_num_active_requests = [s.num_active_requests for s in all_rank_states]
        all_ranks_num_active_tokens = [s.num_active_tokens for s in all_rank_states]

        if placement:
            # Admitted by KV-balanced admission: place them as planned.
            for item in new_requests:
                rank = placement[item.id]
                all_ranks_new_requests[rank].append(item)
                all_ranks_num_active_requests[rank] += 1
            expected_num_active_requests = self._expected_num_active_requests(
                all_ranks_num_active_requests, 0, tp_size, hard_cap=max_num_active_requests
            )
            return all_ranks_new_requests, expected_num_active_requests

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
        )

        if (
            self._ctx_work_route
            and remaining_unscheduled
            and all(_is_context_only_request(item) for item in remaining_unscheduled)
        ):
            self._route_by_context_work(
                remaining_unscheduled,
                all_ranks_new_requests,
                all_ranks_num_active_requests,
                all_ranks_num_active_tokens,
                max_num_active_requests,
            )
            expected_num_active_requests = self._expected_num_active_requests(
                all_ranks_num_active_requests, 0, tp_size, hard_cap=max_num_active_requests
            )
            return all_ranks_new_requests, expected_num_active_requests

        num_new_requests_all_ranks = len(remaining_unscheduled)
        # Cap at max_num_active_requests so the per-rank target never
        # exceeds what the rank can physically schedule.
        expected_num_active_requests = self._expected_num_active_requests(
            all_ranks_num_active_requests,
            num_new_requests_all_ranks,
            tp_size,
            hard_cap=max_num_active_requests,
        )

        all_ranks_new_requests = self._balance_requests_across_ranks(
            remaining_unscheduled,
            all_ranks_new_requests,
            all_ranks_num_active_requests,
            all_ranks_num_active_tokens,
            expected_num_active_requests,
        )

        return all_ranks_new_requests, expected_num_active_requests

    def _balance_requests_across_ranks(
        self,
        new_requests: List,
        all_ranks_new_requests: Dict[int, List],
        all_ranks_num_active_requests: List[int],
        all_ranks_num_active_tokens: List[int],
        expected_num_active_requests: int,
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
        ]

        all_ranks_new_scheduled_requests = {
            val.rank: val.request_list for val in all_ranks_new_requests_heap
        }

        heapq.heapify(all_ranks_new_requests_heap)

        counted = [(_item_num_input_tokens(item), item) for item in new_requests]
        counted.sort(key=lambda item: item[0], reverse=True)

        for token_count, req_item in counted:
            val = heapq.heappop(all_ranks_new_requests_heap)
            val = val._replace(
                num_tokens=val.num_tokens + token_count,
                num_requests=val.num_requests + 1,
            )

            val.request_list.append(req_item)
            if val.num_requests < expected_num_active_requests:
                heapq.heappush(all_ranks_new_requests_heap, val)

        for rank, reqs in all_ranks_new_scheduled_requests.items():
            all_ranks_new_requests[rank].extend(reqs)

        return all_ranks_new_requests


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

    Requires a KV cache manager with enable_block_reuse=True. Falls back to
    load-based routing when no cache hits exist. Not used under helix CP
    (see ADPRouter.create).
    """

    reads_prompt_tokens: bool = True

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
        # Cold-start warmup: ranks not yet targeted through this router.
        # Empty set disables warmup; see ``route_requests``.
        self._pending_warmup_ranks: Set[int] = (
            set(range(self.dist.tp_size)) if cold_start_warmup else set()
        )
        # Requests still sending KV to GEN are invisible in active_requests;
        # when ``account_for_in_transfer`` is True, fold them back in via the
        # transfer manager (see create_rank_state). Disabled by default
        # because counting them inflates num_active_requests reported to the
        # inference loop, which then skips the idle-fetch wait and yields
        # empty fetch cycles.
        self.account_for_in_transfer = account_for_in_transfer
        self.async_transfer_manager = async_transfer_manager

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        # Remaining-to-compute tokens for a live request (net of KV cache
        # hits), matching the (req_tokens - match_len) scale used by
        # route_requests scoring.
        def _active_tokens(req) -> int:
            if self.dist.has_cp_helix:
                return max(req.total_input_len_cp - req.cached_tokens, 0)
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
        local_matches: list[int] = []
        for req_item in new_requests:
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

        all_data = self.dist.tp_allgather(local_matches)

        self._all_ranks_prefix_matches = []
        for rank_data in all_data:
            matches: Dict[int, int] = {}
            for i in range(0, len(rank_data), 2):
                req_id = rank_data[i]
                matches[req_id] = rank_data[i + 1]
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
        placement: Optional[Dict[int, int]] = None,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int]:
        # placement is unused: this router's pop_requests plans no ranks.
        tp_size = len(all_rank_states)
        all_ranks_new_requests: Dict[int, List[RequestQueueItem]] = {
            s.rank: [] for s in all_rank_states
        }
        all_ranks_num_active_requests = [s.num_active_requests for s in all_rank_states]
        all_ranks_num_active_tokens = [float(s.num_active_tokens) for s in all_rank_states]

        def get_relax_value(req_item):
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            if scheduling_params is None or scheduling_params.attention_dp_rank is None:
                return True
            val = scheduling_params.attention_dp_relax
            return True if val is None else val

        sorted_requests = sorted(new_requests, key=get_relax_value)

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
            ):
                all_ranks_num_active_requests[target_dp_rank] += 1
                # Keep token tally in sync with the soft-balancing phase.
                effective = max(
                    _item_num_input_tokens(req_item) - self._match_len(target_dp_rank, req_item.id),
                    0,
                )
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
        ]

        for req_item in remaining_unscheduled:
            if not eligible_ranks:
                break

            req_tokens = _item_num_input_tokens(req_item)
            req_id = req_item.id

            # Shuffle eligible ranks per decision so score ties fall to a
            # uniform random pick instead of "lowest index wins" (which
            # starves high-index ranks during cold start).  Seed with
            # req_id so every TP rank produces the same permutation --
            # route_requests runs locally on every rank with no broadcast,
            # so divergence would deadlock the distributed protocol.
            iter_ranks = list(eligible_ranks)
            random.Random(req_id).shuffle(iter_ranks)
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

            # Cache-affinity gate: below the threshold, zero out match_len
            # so routing is driven purely by load.
            max_match_for_req = max(match_lens.values(), default=0)
            cache_affinity_active = (
                max_match_for_req / max(req_tokens, 1)
            ) > self.match_rate_threshold

            for rank in iter_ranks:
                match_len = match_lens[rank] if cache_affinity_active else 0
                score = self._score_rank(
                    req_tokens, match_len, all_ranks_num_active_tokens[rank], load_denom
                )
                # Tie-break on active_tokens to spread traffic when scores
                # collide; cache-affinity wins are unaffected (lower score).
                if (score, all_ranks_num_active_tokens[rank]) < (
                    best_score,
                    all_ranks_num_active_tokens[best_rank],
                ):
                    best_score = score
                    best_rank = rank

            all_ranks_new_requests[best_rank].append(req_item)
            all_ranks_num_active_requests[best_rank] += 1

            effective_added = max(req_tokens - match_lens[best_rank], 0)
            all_ranks_num_active_tokens[best_rank] += effective_added

            # Progressive eviction: rank leaves eligibility once it hits
            # the cap for the rest of this batch.
            if all_ranks_num_active_requests[best_rank] >= expected_num_active_requests:
                eligible_ranks.remove(best_rank)

        logger.debug(
            f"[adp_router] new_reqs_per_rank="
            f"{[len(all_ranks_new_requests[r]) for r in range(tp_size)]}"
        )

        return all_ranks_new_requests, expected_num_active_requests


class ConversationAwareADPRouter(ADPRouter):
    """Pins each conversation to a single attention-DP rank: the first request
    of a conversation is placed by ``new_conv_placement`` (``round_robin`` by
    default, ``least_queued``, ``least_tokens`` or ``least_prefill``), and every
    later request with the same ``conversation_id`` returns to that rank, keeping
    the conversation's KV-cache prefix on one rank. Requests without a
    ``conversation_id`` fall back to the same ``new_conv_placement`` policy.

    With ``strict_affinity`` a later turn whose rank is full waits in the queue
    instead of overflowing to a rank without its prefix, for at most
    ``strict_affinity_max_wait_iters`` iterations (0: no limit).

    With ``least_prefill`` placement, or while long-prefill demotion is on
    (``TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS``), every routed request gets
    ``py_uncached_prefill_tokens`` once placed: a conversation's prompt grows by
    appending, so a later turn on the rank that served its previous turn there adds
    ``prompt_len`` minus that turn's prompt, which the rank caches; a first turn, a
    turn on another rank or a prompt that shrank adds its whole prompt. A turn that
    overflows off its conversation's rank leaves that rank's record unchanged.
    ``least_prefill`` places by these pending-prefill tokens instead of the prompt
    lengths of ``least_tokens``, which multi-turn traffic with long cached histories
    dominates.
    """

    # Default LRU cap on the conversation->rank map (entries are ~tens of
    # bytes each). Bounds memory on long-running servers as conversations churn.
    DEFAULT_MAX_SESSIONS = 1 << 16
    # Rounds a returning conversation may wait for its home rank (kv_cache_routing_home_wait_rounds).
    _home_wait_rounds: Optional[int] = None
    # Home-wait state; __init__ gives each instance its own (see there).
    _home_wait_age: Dict[int, int] | Mapping[int, int] = MappingProxyType({})
    # Request id -> home ranks of requests the last pop_requests round held for an earlier admission group: an
    # unplanned request may not take them in route_requests either.
    _route_avoid: Dict[int, frozenset] | Mapping[int, frozenset] = MappingProxyType({})
    # The first window one home-wait round peeks; it doubles while no request in it stopped the round.
    HOME_WAIT_WINDOW = 256
    # Requests one home-wait round may hold for their home rank before it stops: bounds the round's work by this plus
    # its admission budget, however deep the queue of held requests. Unbound requests without room are set aside
    # uncounted, as by the base pop.
    HOME_WAIT_MAX_PASSED = 256

    def __init__(
        self,
        dist: "Distributed",
        has_seq_slot_headroom: bool = False,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        fair_share_multiplier: float = 2.0,
        new_conv_placement: str = "round_robin",
        home_wait_rounds: Optional[int] = None,
        strict_affinity: bool = False,
        strict_affinity_max_wait_iters: int = 0,
    ):
        super().__init__(dist, has_seq_slot_headroom=has_seq_slot_headroom)
        self._strict_affinity = strict_affinity
        self._strict_affinity_max_wait_iters = strict_affinity_max_wait_iters
        self._conv_to_rank: "OrderedDict[str, int]" = OrderedDict()
        # Home-wait admission (see pop_requests); None: overflow at once.
        self._home_wait_rounds = home_wait_rounds
        # Request id -> rounds it was held for its home rank while another rank had room, for the requests in the
        # last round's window.
        self._home_wait_age = {}
        self._new_conv_placement = (
            new_conv_placement if new_conv_placement in _NEW_CONV_PLACEMENTS else "round_robin"
        )
        # (prompt length, rank) of each conversation's last turn on its rank, under the same
        # LRU cap; kept only while least_prefill placement or the V2 scheduler's long-prefill
        # demotion consumes the estimate (set_publish_uncached_estimate).
        self._publish_uncached_estimate_enabled = self._new_conv_placement == "least_prefill"
        self._conv_last_prompt: "OrderedDict[str, Tuple[int, int]]" = OrderedDict()
        self._max_sessions = max(1, int(max_sessions))
        self._fair_share_multiplier = max(1.0, float(fair_share_multiplier))
        self._round_robin_cursor = 0

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        if self._new_conv_placement == "least_prefill":
            num_active_tokens = sum(_pending_prefill_tokens(req) for req in active_requests)
        elif self.dist.has_cp_helix:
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

    def admission_rank(self, req_item: RequestQueueItem) -> Optional[int]:
        """Under strict affinity, the rank of the request's conversation."""
        if not self._strict_affinity or (
            self._strict_affinity_max_wait_iters
            and req_item.admission_wait_iters >= self._strict_affinity_max_wait_iters
        ):
            return None
        conv_id = self._conversation_id(req_item)
        return None if conv_id is None else self._conv_to_rank.get(conv_id)

    def _record_target_rank(self, conv_id: str, rank: int) -> None:
        """Bind/refresh the rank a conversation is pinned to (LRU-touch + evict)."""
        self._conv_to_rank[conv_id] = rank
        self._conv_to_rank.move_to_end(conv_id)
        while len(self._conv_to_rank) > self._max_sessions:
            self._conv_to_rank.popitem(last=False)

    def set_publish_uncached_estimate(self, enabled: bool) -> None:
        """Publish py_uncached_prefill_tokens while the scheduler's long-prefill demotion uses
        it; least_prefill placement always does."""
        self._publish_uncached_estimate_enabled = (
            enabled or self._new_conv_placement == "least_prefill"
        )

    def _publish_uncached_prefill_estimate(
        self, req_item: RequestQueueItem, rank: int, home_rank: Optional[int]
    ) -> None:
        """Set ``py_uncached_prefill_tokens`` for a request placed on ``rank`` (see the class
        docstring); ``home_rank`` is its routing key's rank before this placement, None if new."""
        request = req_item.request
        if not self._publish_uncached_estimate_enabled or request is None:
            return
        prompt_len = _item_num_input_tokens(req_item)
        # A sub-agent shares its parent's routing key but has its own prompt history.
        conversation_params = request.py_conversation_params
        conv_id = getattr(conversation_params, "conversation_id", None)
        if conv_id is None:
            conv_id = self._conversation_id(req_item)
        estimate = prompt_len
        if conv_id is not None:
            previous = self._conv_last_prompt.get(conv_id)
            if previous is not None and previous[1] == rank and previous[0] <= prompt_len:
                estimate = prompt_len - previous[0]
            if home_rank is None or rank == home_rank:
                self._conv_last_prompt[conv_id] = (prompt_len, rank)
                self._conv_last_prompt.move_to_end(conv_id)
                while len(self._conv_last_prompt) > self._max_sessions:
                    self._conv_last_prompt.popitem(last=False)
        request.py_uncached_prefill_tokens = estimate

    def pop_requests(
        self,
        waiting_queue: "WaitingQueue",
        all_rank_states: list[RankState],
        max_new_requests: int,
        max_num_active_requests: int,
        kv_balance: bool = True,
    ) -> Tuple[List["RequestQueueItem"], Dict[int, int]]:
        """Pop the requests to admit and, under home-wait, plan their home ranks (request id -> rank).

        Home-wait admits a returning conversation only to its home rank until it was held ``home_wait_rounds``
        rounds while another rank had a free slot; then it is admitted unplanned and overflows in ``route_requests``.
        Other requests are admitted as without home-wait. Later requests of a held request's admission group
        may pass it; a later group may too, except into its home rank, so that each rank still admits in group
        (priority) order. Held requests stay in order. A round holds at most ``HOME_WAIT_MAX_PASSED`` requests.
        A request no single rank can take (1 + children > ``max_num_active_requests``) is never held, and with
        ``kv_balance`` False (warmup, benchmark fill phase) the base FIFO pop runs.
        """
        self._route_avoid = {}
        if (
            self._home_wait_rounds is None
            or not kv_balance
            or max_new_requests <= 0
            or len(all_rank_states) <= 1
        ):
            return super().pop_requests(
                waiting_queue,
                all_rank_states,
                max_new_requests,
                max_num_active_requests,
                kv_balance=kv_balance,
            )
        tp_size = len(all_rank_states)
        num_active = [0] * tp_size
        for state in all_rank_states:
            num_active[state.rank] = state.num_active_requests
        ages = self._home_wait_age
        budget = max_new_requests
        chosen_idx: List[int] = []
        placement: Dict[int, int] = {}
        # Admission group of the request last examined, and the home ranks of the requests held in it.
        group = None
        held_homes: set = set()
        # Home ranks of requests held in earlier groups, and what unplanned admissions must avoid in route_requests.
        blocked: set = set()
        avoid: Dict[int, frozenset] = {}
        passed = 0
        window: List["RequestQueueItem"] = []
        size = self.HOME_WAIT_WINDOW
        idx = 0
        while True:
            # Look further only while every request so far was held or admitted and a rank has room.
            window = waiting_queue.peek_requests(size)
            groups = waiting_queue.admission_groups(window)
            stopped = False
            while idx < len(window):
                item = window[idx]
                if groups[idx] != group:
                    # A group finishes before the next one on each rank (WaitingQueue.admission_groups): a rank a
                    # held request waits for takes no planned request of a later group.
                    group = groups[idx]
                    if held_homes:
                        for rank in held_homes:
                            num_active[rank] = max(num_active[rank], max_num_active_requests)
                        blocked |= held_homes
                        held_homes.clear()
                        if all(n >= max_num_active_requests for n in num_active):
                            stopped = True
                            break
                need = 1 + (len(item.child_req_ids) if item.child_req_ids else 0)
                if need > budget or passed >= self.HOME_WAIT_MAX_PASSED:
                    stopped = True
                    break
                conv_id = self._conversation_id(item)
                home = None if conv_id is None else self._conv_to_rank.get(conv_id)
                if home is None:
                    # Not bound: admitted as without home-wait (an explicit strict rank needs room; without it, set
                    # aside as by the base pop).
                    if can_process_attention_dp_request(item, num_active, max_num_active_requests):
                        budget -= need
                        chosen_idx.append(idx)
                        if blocked:
                            avoid[item.id] = frozenset(blocked)
                elif num_active[home] + need <= max_num_active_requests:
                    num_active[home] += need
                    budget -= need
                    placement[item.id] = home
                    chosen_idx.append(idx)
                else:
                    # Room as route_requests overflows a request: one slot on another rank, whatever its children.
                    other_room = any(
                        num_active[r] < max_num_active_requests for r in range(tp_size) if r != home
                    )
                    # A request that no rank can take whole (1 + children over the per-rank cap) is never planned:
                    # its home would never have room, so it is admitted unplanned at once, as without home-wait.
                    if need > max_num_active_requests or (
                        other_room and ages.get(item.id, 0) >= self._home_wait_rounds
                    ):
                        budget -= need
                        chosen_idx.append(idx)
                        if blocked:
                            avoid[item.id] = frozenset(blocked)
                    else:
                        if other_room:
                            ages[item.id] = ages.get(item.id, 0) + 1
                        held_homes.add(home)
                        passed += 1
                idx += 1
            if stopped or len(window) < size or budget <= 0:
                break
            if all(n >= max_num_active_requests for n in num_active):
                break
            size *= 2
        # Keep the ages of requests still in the window; a request admitted, cancelled or pushed out of the window
        # loses its age.
        chosen_ids = {window[i].id for i in chosen_idx}
        self._home_wait_age = {
            item.id: ages[item.id]
            for item in window
            if item.id in ages and item.id not in chosen_ids
        }
        if not chosen_idx:
            return [], {}
        self._route_avoid = avoid
        chosen = [window[i] for i in chosen_idx]
        popped = [waiting_queue.pop_request() for _ in range(chosen_idx[-1] + 1)]
        waiting_queue.prepend_requests(item for item in popped if item.id not in chosen_ids)
        waiting_queue.mark_admitted(chosen)
        return chosen, placement

    def _pick_rank(self, num_active: List[int], token_load: List[int], soft_cap: int) -> int:
        """``new_conv_placement`` over all ranks, preferring ranks under ``soft_cap``.

        ``token_load`` is read only by ``least_tokens`` and ``least_prefill``.
        """
        tp_size = len(num_active)
        preferred = [r for r in range(tp_size) if num_active[r] < soft_cap]
        cands = preferred or list(range(tp_size))
        if self._new_conv_placement in ("least_tokens", "least_prefill"):
            rank = min(
                cands,
                key=lambda r: (
                    token_load[r],
                    num_active[r],
                    (r - self._round_robin_cursor) % tp_size,
                ),
            )
            self._round_robin_cursor = (rank + 1) % tp_size
            return rank
        if self._new_conv_placement == "round_robin":
            for _ in range(tp_size):
                r = self._round_robin_cursor % tp_size
                self._round_robin_cursor = (self._round_robin_cursor + 1) % tp_size
                if r in preferred:
                    return r
        return min(cands, key=lambda r: (num_active[r], r))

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
                and target_dp_rank not in self._route_avoid.get(req_item.id, ())
            ):
                all_ranks_num_active_requests[target_dp_rank] += 1
                self._publish_uncached_prefill_estimate(req_item, target_dp_rank, None)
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
        placement: Optional[Dict[int, int]] = None,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int]:
        # placement is unused: this router's pop_requests plans no ranks.
        tp_size = len(all_rank_states)
        all_ranks_new_requests: Dict[int, List[RequestQueueItem]] = {
            s.rank: [] for s in all_rank_states
        }
        all_ranks_num_active_requests = [s.num_active_requests for s in all_rank_states]

        # 0) Requests pop_requests planned (home-wait admission) go to their conversation's home rank.
        unplanned = []
        for req_item in new_requests:
            rank = None if placement is None else placement.get(req_item.id)
            if rank is None:
                unplanned.append(req_item)
                continue
            self._record_target_rank(self._conversation_id(req_item), rank)  # LRU touch
            self._publish_uncached_prefill_estimate(req_item, rank, rank)
            all_ranks_new_requests[rank].append(req_item)
            all_ranks_num_active_requests[rank] += 1

        def get_relax_value(req_item):
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            if scheduling_params is None:
                return True
            return scheduling_params.attention_dp_relax

        sorted_requests = sorted(unplanned, key=get_relax_value)

        # Then admission reserved a slot on its conversation's rank for each
        # strict-affinity turn: place those before anything can take it.
        unreserved = []
        for req_item in sorted_requests:
            rank = self.admission_rank(req_item)
            if rank is None or all_ranks_num_active_requests[rank] >= max_num_active_requests:
                unreserved.append(req_item)
                continue
            self._publish_uncached_prefill_estimate(req_item, rank, rank)
            all_ranks_new_requests[rank].append(req_item)
            all_ranks_num_active_requests[rank] += 1
            self._record_target_rank(self._conversation_id(req_item), rank)

        # 1) Honour an explicit attention_dp_rank for a new conversation and
        #    record that placement. Existing conversations keep their binding.
        remaining_unscheduled = self._assign_new_conversation_explicit_dp_ranks(
            unreserved,
            all_ranks_new_requests,
            all_ranks_num_active_requests,
            max_num_active_requests,
        )

        # Only allgathered state and broadcast requests enter the estimate;
        # local KV statistics would make ranks disagree on placement.
        by_tokens = self._new_conv_placement in ("least_tokens", "least_prefill")

        def placement_tokens(req_item: RequestQueueItem) -> int:
            if self._new_conv_placement == "least_prefill" and req_item.request is not None:
                return req_item.request.py_uncached_prefill_tokens
            return _item_num_input_tokens(req_item)

        token_load: list[int] = []
        if by_tokens:
            token_load = [0] * tp_size
            for state in all_rank_states:
                token_load[state.rank] = state.num_active_tokens + sum(
                    placement_tokens(item) for item in all_ranks_new_requests[state.rank]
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

        for req_item in remaining_unscheduled:
            conv_id = self._conversation_id(req_item)
            rank = None
            home_rank = None if conv_id is None else self._conv_to_rank.get(conv_id)
            # Ranks held for a request of an earlier admission group count as full (pop_requests).
            avoid = self._route_avoid.get(req_item.id, ())

            if conv_id is not None and conv_id in self._conv_to_rank:
                target_rank = self._conv_to_rank[conv_id]
                # Sticky: return the conversation to its target rank while that
                # rank is under the HARD cap (max_num_active_requests), NOT the
                # soft fair-share `expected`. Stickiness wins over balance so a
                # conversation's KV prefix stays resident on one rank instead of
                # migrating when the rank gets moderately busy.
                if (
                    all_ranks_num_active_requests[target_rank] < max_num_active_requests
                    and target_rank not in avoid
                ):
                    rank = target_rank
                    self._record_target_rank(conv_id, target_rank)  # LRU touch
                # else: target saturated this batch -> fall through to overflow
                # WITHOUT rebinding, so the conversation returns next batch.

            if rank is None:
                # First turn of a new conversation, sticky-overflow, or no
                # conversation_id -> spread under the soft cap using the
                # configured count- or token-based placement strategy.
                counts = all_ranks_num_active_requests
                if avoid:
                    counts = [
                        max(n, max_num_active_requests) if r in avoid else n
                        for r, n in enumerate(counts)
                    ]
                rank = self._pick_rank(counts, token_load, expected_num_active_requests)
                if conv_id is not None and conv_id not in self._conv_to_rank:
                    # Bind this new conversation to its first-turn rank.
                    self._record_target_rank(conv_id, rank)

            self._publish_uncached_prefill_estimate(req_item, rank, home_rank)
            all_ranks_new_requests[rank].append(req_item)
            all_ranks_num_active_requests[rank] += 1
            if by_tokens:
                token_load[rank] += placement_tokens(req_item)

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
