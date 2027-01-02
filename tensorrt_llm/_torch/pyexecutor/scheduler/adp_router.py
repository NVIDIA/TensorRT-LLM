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
    - ConversationAwareADPRouter: explicit conversation-to-rank affinity
    - WorkAwareADPRouter: balances ranks by estimated uncached prefill on
      servers whose KV cache connector saves their prompts to a pool that
      all ranks load from
"""

from __future__ import annotations

import bisect
import heapq
import math
import random
import sys
from abc import ABC, abstractmethod
from collections import OrderedDict, namedtuple
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Protocol, Sequence, Set, Tuple

import numpy as np

from tensorrt_llm.bindings.executor import RequestType
from tensorrt_llm.logger import logger

from ..llm_request import LlmRequestState
from ..request_utils import can_process_attention_dp_request, get_from_waiting_queue
from .rank_state import RankIterStatsPayload, RankState

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

    from ..connectors.kv_cache_connector import KvCacheConnectorManager
    from ..executor_request_queue import RequestQueueItem
    from .waiting_queue import WaitingQueue

# Primary key ``graph_bucket`` orders eligible attention-DP ranks by the
# smallest captured decode CUDA graph batch size that holds one more request
# (0 when disabled, past the largest captured size, or on rounds with
# context-only or multi-return child requests); ties break by token load,
# request count, and rank.
HeapVal = namedtuple(
    "HeapVal", ["graph_bucket", "num_tokens", "num_requests", "rank", "request_list"]
)

# KV-balanced admission chooses among this many requests at the head of the queue,
# or among all that fit when there is room for more.
KV_BALANCE_WINDOW = 32
# A request passed over in this many admitting rounds while in that window is
# admitted next (under PRIORITY, a request pushed out of the window starts over).
KV_BALANCE_MAX_SKIPPED_ROUNDS = 64
_CP_INLINE_RETIREMENT_LIMIT = 32
_MAX_SIGNED_REQUEST_ID = (1 << 63) - 1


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


class _PrefixProbeKVCacheManager(Protocol):
    enable_block_reuse: bool

    def probe_prefix_match_length(
        self,
        input_tokens: list[int] | np.ndarray,
        lora_task_id: int | None = None,
        cache_salt: str | None = None,
    ) -> int: ...


def _kv_cache_manager_accepts_ndarray(kv_cache_manager: object) -> bool:
    """Return True when *kv_cache_manager* is a V2 manager accepting an int32 ndarray probe."""
    if kv_cache_manager is None:
        return False
    # Check sys.modules to avoid an import cycle (kv_cache_manager_v2 imports scheduler)
    # and avoid loading V2 when only V1 or lightweight mocks are in use.
    v2_mod = sys.modules.get("tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2")
    v2_cls = getattr(v2_mod, "KVCacheManagerV2", None) if v2_mod is not None else None
    return v2_cls is not None and isinstance(kv_cache_manager, v2_cls)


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


def _is_context_only_request(req_item: RequestQueueItem) -> bool:
    """A context-only (disaggregated prefill) request: it never joins a decode batch here."""
    request = req_item.request
    return request is not None and request.request_type == RequestType.REQUEST_TYPE_CONTEXT_ONLY


def _has_child_requests(req_item: RequestQueueItem) -> bool:
    """A multi-return request whose parent and children expand onto the selected rank."""
    return bool(getattr(req_item, "child_req_ids", None))


def plan_kv_balanced_admission(
    candidate_tokens: List[int],
    candidate_forced: List[bool],
    rank_tokens: List[int],
    rank_num_requests: List[int],
    max_requests_per_rank: int,
    max_new_requests: int,
    candidate_groups: Optional[List[int]] = None,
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
        admit(idx, best_fit_rank(candidate_tokens[idx]) if window_admitted else least_loaded_rank())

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


def _lru_put(table: OrderedDict, key: Hashable, value: object, cap: int) -> None:
    """Insert or refresh `key` as most recent, then evict the oldest entries above `cap`."""
    table[key] = value
    table.move_to_end(key)
    while len(table) > cap:
        table.popitem(last=False)


def _attention_dp_relax(req_item: RequestQueueItem) -> bool:
    """Sort key that puts requests with a strict `attention_dp_rank` first."""
    scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
    if scheduling_params is None or scheduling_params.attention_dp_rank is None:
        return True
    relax = scheduling_params.attention_dp_relax
    return True if relax is None else relax


def _num_sequences(req_item: RequestQueueItem) -> int:
    """Active requests a queue item becomes: the parent and each n>1 child."""
    return 1 + len(req_item.child_req_ids or ())


def _parked_for_connector_load(req: LlmRequest) -> bool:
    """A context request waiting on an asynchronous KV cache connector load.

    The connector parks it in DISAGG_GENERATION_TRANS_IN_PROGRESS
    (`KvCacheConnectorManager.take_scheduled_requests_pending_load`), and it
    prefills the rest of its prompt once the load lands. A generation-only
    request in that state receives its KV and prefills nothing.
    """
    return (
        req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        and not req.is_generation_only_request
    )


def is_retiring_request(request) -> bool:
    """True if ``request`` has produced its final token and is being torn down."""
    return request.state == LlmRequestState.GENERATION_TO_COMPLETE


def build_active_requests_for_overlap(active_requests):
    """Return ``active_requests`` without the requests that are already retiring."""
    return [req for req in active_requests if not is_retiring_request(req)]


def count_retiring_requests(active_requests) -> int:
    """Count the retiring requests in ``active_requests``."""
    return sum(1 for req in active_requests if is_retiring_request(req))


def free_rank_slots(states: list[RankState], rank_cap: int) -> int:
    """Count usable seats without letting a surplus on one rank consume another rank's seats."""
    return sum(max(0, rank_cap - state.num_active_requests) for state in states)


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
        self._cp_request_id_releases: tuple[tuple[tuple[int, int | None], ...], ...] | None = ()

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
        cuda_graph_batch_sizes: Optional[Sequence[int]] = None,
        kv_connector_manager: Optional["KvCacheConnectorManager"] = None,
        prefer_cached_prefix: bool = False,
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
            kv_balanced_admission_planner: Optional model-provided planner for
                KV-balanced admission.
            cuda_graph_batch_sizes: Active padded decoder CUDA graph batch sizes,
                passed through to DefaultADPRouter when
                ``attention_dp_config.enable_cuda_graph_bucket_routing`` is True so
                eligible ranks are ordered by their smallest next captured batch
                size before token load (while the round stays within the largest
                captured size and has no context-only or multi-return child
                requests).  None when padded CUDA graphs or the opt-in flag are
                disabled; ignored by ConversationAwareADPRouter,
                KVCacheAwareADPRouter and WorkAwareADPRouter.
            kv_connector_manager: The executor's KV cache connector manager (may
                be None). WorkAwareADPRouter needs one that saves this server's
                prompts to storage every rank loads from
                (`KvCacheConnectorManager.shares_prefixes_across_ranks`). A
                conversation's earlier prompt is then restorable on any rank.
            prefer_cached_prefix: Prefer a rank with a long prefix match when
                the saved prefill covers its extra queued work.

        Returns:
            An ADPRouter selected in priority order. Returns a
            ConversationAwareADPRouter when
            kv_cache_routing_conversation_affinity is True. That router probes
            KV prefixes for unbound requests when
            enable_kv_cache_aware_routing and block reuse are on and helix CP
            is off. Otherwise returns a KVCacheAwareADPRouter when
            enable_kv_cache_aware_routing and block reuse are on and helix CP
            is off. Otherwise returns a WorkAwareADPRouter when
            enable_work_aware_routing is True and the connector shares prefixes
            across ranks. Otherwise returns a DefaultADPRouter.
        """
        bucket_routing_requested = (
            attention_dp_config is not None and attention_dp_config.enable_cuda_graph_bucket_routing
        )
        if not bucket_routing_requested:
            cuda_graph_batch_sizes = None
        if (
            attention_dp_config is not None
            and attention_dp_config.kv_cache_routing_conversation_affinity
        ):
            if bucket_routing_requested:
                logger.warning_once(
                    "attention_dp_config.enable_cuda_graph_bucket_routing is True "
                    "but inactive because kv_cache_routing_conversation_affinity "
                    "takes precedence (using ConversationAwareADPRouter).",
                    key="adp_router.bucket_routing.conversation_affinity",
                )
            # Explicit conversation_id -> rank affinity. Works with or without
            # KV block reuse. When enable_kv_cache_aware_routing is also True,
            # pass the KV cache manager so unbound requests probe KV prefixes.
            probe_kwargs: dict = {}
            if getattr(attention_dp_config, "enable_kv_cache_aware_routing", False) is True:
                probe_kwargs = {
                    "kv_cache_manager": kv_cache_manager,
                    "load_balance_weight": attention_dp_config.kv_cache_routing_load_balance_weight,
                    "match_rate_threshold": (
                        attention_dp_config.kv_cache_routing_match_rate_threshold
                    ),
                }
            router = ConversationAwareADPRouter(
                dist=dist,
                has_seq_slot_headroom=has_seq_slot_headroom,
                max_sessions=attention_dp_config.kv_cache_routing_max_sessions,
                fair_share_multiplier=attention_dp_config.kv_cache_routing_fair_share_multiplier,
                new_conv_placement=attention_dp_config.kv_cache_routing_new_conv_placement,
                cached_token_weight=attention_dp_config.kv_cache_routing_cached_token_weight,
                cached_token_threshold=attention_dp_config.kv_cache_routing_cached_token_threshold,
                home_wait_rounds=attention_dp_config.kv_cache_routing_home_wait_rounds,
                strict_affinity=attention_dp_config.kv_cache_routing_strict_conversation_affinity,
                strict_affinity_max_wait_iters=(
                    attention_dp_config.kv_cache_routing_strict_affinity_max_wait_iters
                ),
                **probe_kwargs,
            )
            if router.reads_prompt_tokens:
                ignored = [
                    opt
                    for opt in (
                        "kv_cache_routing_cold_start_warmup",
                        "kv_cache_routing_account_for_in_transfer",
                    )
                    if getattr(attention_dp_config, opt, False) is True
                ]
                if ignored:
                    logger.warning_once(
                        f"ConversationAwareADPRouter hybrid prefix mode ignores "
                        f"{', '.join(ignored)}; those options apply only to "
                        f"standalone KVCacheAwareADPRouter.",
                        key="adp_router.conversation_hybrid.ignored_kv_options",
                    )
            return router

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
                router = DefaultADPRouter(
                    dist=dist,
                    has_seq_slot_headroom=has_seq_slot_headroom,
                    cuda_graph_batch_sizes=cuda_graph_batch_sizes,
                )
                if bucket_routing_requested and not router._cuda_graph_batch_sizes:
                    logger.warning_once(
                        "attention_dp_config.enable_cuda_graph_bucket_routing is True "
                        "but inactive because no padded decode CUDA graph batch sizes "
                        "are active (requires cuda_graph_config.enable_padding=True); "
                        "falling back to token-first attention-DP routing.",
                        key="adp_router.bucket_routing.no_padded_graphs",
                    )
                return router
            if bucket_routing_requested:
                logger.warning_once(
                    "attention_dp_config.enable_cuda_graph_bucket_routing is True "
                    "but inactive because enable_kv_cache_aware_routing takes "
                    "precedence (using KVCacheAwareADPRouter).",
                    key="adp_router.bucket_routing.kv_cache_aware",
                )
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
                prefer_cached_prefix=prefer_cached_prefix,
            )

        if attention_dp_config is not None and attention_dp_config.enable_work_aware_routing:
            if (
                kv_connector_manager is not None
                and kv_connector_manager.shares_prefixes_across_ranks
            ):
                if bucket_routing_requested:
                    logger.warning_once(
                        "attention_dp_config.enable_cuda_graph_bucket_routing is True "
                        "but inactive because enable_work_aware_routing takes "
                        "precedence (using WorkAwareADPRouter).",
                        key="adp_router.bucket_routing.work_aware",
                    )
                return WorkAwareADPRouter(dist=dist, has_seq_slot_headroom=has_seq_slot_headroom)
            # The KV-cache estimation executor is built without its connector
            # (create_py_executor); the final executor decides, so stay quiet here.
            if not getattr(kv_cache_manager, "is_estimating_kv_cache", False):
                logger.warning(
                    "attention_dp_config.enable_work_aware_routing requires a KV cache "
                    "connector that saves this server's prompts to a pool every "
                    "attention-DP rank loads from "
                    "(KvCacheConnectorWorker.shares_prefixes_across_ranks). For "
                    "mooncake-store, that is role 'both' without host_tier_chain, on a "
                    "disaggregated server. Falling back to load-based attention-DP routing."
                )

        enabled = (
            attention_dp_config is not None and attention_dp_config.enable_kv_balanced_admission
        )
        request_tokens = None
        if enabled and kv_balanced_admission_planner is not None:
            bind = getattr(kv_balanced_admission_planner, "bind_completion_budget", None)
            if bind is not None:
                kv_balanced_admission_planner = bind(kv_cache_manager, dist)
                if kv_balanced_admission_planner is not None:
                    request_tokens = kv_balanced_admission_planner.request_tokens
        router = DefaultADPRouter(
            dist=dist,
            has_seq_slot_headroom=has_seq_slot_headroom,
            kv_balanced_admission=enabled,
            kv_balanced_admission_planner=kv_balanced_admission_planner,
            cuda_graph_batch_sizes=cuda_graph_batch_sizes,
        )
        router._request_tokens = request_tokens
        if bucket_routing_requested and not router._cuda_graph_batch_sizes:
            logger.warning_once(
                "attention_dp_config.enable_cuda_graph_bucket_routing is True "
                "but inactive because no padded decode CUDA graph batch sizes "
                "are active (requires cuda_graph_config.enable_padding=True); "
                "falling back to token-first attention-DP routing.",
                key="adp_router.bucket_routing.no_padded_graphs",
            )
        return router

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
        num_pending_new_requests: int = 0,
        iter_stats_enabled: bool = False,
        num_pending_request_id_releases: int = 0,
        local_request_id_releases: tuple[tuple[int, int | None], ...] = (),
        num_retiring_request_id_holds: int = 0,
    ) -> list[RankState]:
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
            num_pending_new_requests: Snapshot of this rank's not-yet-fetched
                request count to piggyback on this allgather. Only rank 0
                feeds the request queue, so callers pass a non-zero value
                there exclusively (see RankState.num_pending_new_requests).
            iter_stats_enabled: Whether iteration stats are collected. It must be
                identical on every rank (config-derived, not "a payload is
                pending"), because it picks the collective.
            num_pending_request_id_releases: Retirements or dispatched IDs
                awaiting owner agreement; CP replicas combine this count before
                deciding intake.
            local_request_id_releases: Ready-to-send records piggybacked on the
                existing CP load exchange when their IDs fit int64.
            num_retiring_request_id_holds: Outstanding batch holds on a rank
                without active requests; these keep intake live without requesting
                a retirement exchange.
        """
        local_state = self._build_local_rank_state(
            active_requests,
            new_requests,
            iter_stats_payload,
            num_pending_new_requests,
            forward_work,
            num_connector_transfers,
            connector_poll_failed,
            num_pending_request_id_releases,
            local_request_id_releases,
            num_retiring_request_id_holds,
        )
        serialized = local_state.serialize(include_kv_cache_load)
        if iter_stats_enabled:
            # The iteration payload carries a float hit rate and a KV snapshot
            # that only some ranks hold, so its width and types differ between
            # ranks; only the object gather carries that.
            return [
                type(local_state).deserialize(data=resp)
                for resp in self.dist.tp_allgather(serialized)
            ]
        # Without iteration stats the serialized RankState is a fixed-size flat
        # int list: one int64 gather instead of an object allgather's size
        # exchange plus pickling, on the per-iteration hot path.
        responses = self.dist.tp_allgather_int64(serialized)
        return [type(local_state).deserialize(data=resp.tolist()) for resp in responses]

    def gather_all_rank_states_with_extras(
        self,
        active_requests: list[LlmRequest],
        extra_ints: list[int],
        *,
        iter_stats_payload: RankIterStatsPayload | None = None,
        include_kv_cache_load: bool = False,
        num_pending_new_requests: int = 0,
        num_pending_request_id_releases: int = 0,
        num_retiring_request_id_holds: int = 0,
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
            active_requests,
            None,
            iter_stats_payload,
            num_pending_new_requests,
            num_pending_request_id_releases=num_pending_request_id_releases,
            num_retiring_request_id_holds=num_retiring_request_id_holds,
        )
        state_ints = local_state.serialize(include_kv_cache_load)
        width = len(state_ints)
        rows = self.dist.allgather_ints([*state_ints, *extra_ints])
        states = [type(local_state).deserialize(data=row[:width]) for row in rows]
        extras = [list(row[width:]) for row in rows]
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
        num_pending_request_id_releases: int = 0,
        local_request_id_releases: tuple[tuple[int, int | None], ...] = (),
        num_retiring_request_id_holds: int = 0,
    ) -> RankState:
        if self.exclude_retiring_requests:
            active_requests_for_overlap = build_active_requests_for_overlap(active_requests)
            num_retiring_requests = len(active_requests) - len(active_requests_for_overlap)
        else:
            active_requests_for_overlap = active_requests
            num_retiring_requests = 0
        local_state = self.create_rank_state(active_requests_for_overlap, new_requests or [])
        local_state.num_retiring_requests = num_retiring_requests + num_retiring_request_id_holds
        local_state.copy_iter_stats_from(iter_stats_payload)
        local_state.num_pending_new_requests = num_pending_new_requests
        if forward_work is not None:
            local_state.num_context_requests, local_state.num_generation_requests = forward_work
        local_state.num_connector_transfers = num_connector_transfers
        local_state.connector_poll_failed = connector_poll_failed
        local_state.num_pending_request_id_releases = num_pending_request_id_releases
        if self.dist.cp_size > 1:
            self._use_max_load_across_cp(
                local_state, local_request_id_releases, num_retiring_request_id_holds
            )
        return local_state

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

    def _use_max_load_across_cp(
        self,
        local_state: RankState,
        local_request_id_releases: tuple[tuple[int, int | None], ...],
        num_retiring_request_id_holds: int,
    ) -> None:
        """Synchronize CP retirement liveness and helix routing loads.

        The CP ranks of one DP group must pop and route the same new requests.
        If they route a request to different DP ranks, it never passes
        ``DisaggTransferCoordinator.align_gen_admission_across_cp`` and never
        starts.

        A client cancel or a transfer timeout can retire a request on one CP
        rank before its peers, so the CP ranks' own loads can differ. With the
        maximum, every CP rank gathers the same loads over TP, and no CP rank
        goes over ``max_num_active_requests``.

        Every CP rank also needs the same pending-retirement hint before its TP
        exchange; otherwise their world-wide intake broadcasts can diverge.
        """
        fits_inline = len(local_request_id_releases) <= _CP_INLINE_RETIREMENT_LIMIT and all(
            0 <= request_id <= _MAX_SIGNED_REQUEST_ID
            and (parent_id is None or 0 <= parent_id <= _MAX_SIGNED_REQUEST_ID)
            for request_id, parent_id in local_request_id_releases
        )
        encoded = [
            value
            for request_id, parent_id in local_request_id_releases
            if fits_inline
            for value in (request_id, -1 if parent_id is None else parent_id)
        ]
        encoded.extend([0, -1] * (_CP_INLINE_RETIREMENT_LIMIT - len(encoded) // 2))
        states_per_cp_rank = self.dist.cp_allgather_int64(
            [
                local_state.num_active_requests,
                local_state.num_active_tokens,
                local_state.num_retiring_requests,
                local_state.num_pending_request_id_releases,
                len(local_request_id_releases) if fits_inline else -1,
                *encoded,
                num_retiring_request_id_holds,
            ]
        )
        if self.dist.has_cp_helix:
            max_requests, max_tokens = states_per_cp_rank[:, :2].max(axis=0)
            local_state.num_active_requests = int(max_requests)
            local_state.num_active_tokens = int(max_tokens)
        local_state.num_retiring_requests = int(
            (states_per_cp_rank[:, 2] - states_per_cp_rank[:, -1]).max()
        ) + int(states_per_cp_rank[:, -1].max())
        local_state.num_pending_request_id_releases = int(states_per_cp_rank[:, 3].max())
        if (states_per_cp_rank[:, 4] < 0).any():
            self._cp_request_id_releases = None
        else:
            self._cp_request_id_releases = tuple(
                tuple(
                    (
                        int(row[5 + 2 * index]),
                        None if row[6 + 2 * index] == -1 else int(row[6 + 2 * index]),
                    )
                    for index in range(int(row[4]))
                )
                for row in states_per_cp_rank
            )

    def take_cp_request_id_releases(
        self, local_releases: tuple[tuple[int, int | None], ...]
    ) -> tuple[tuple[tuple[int, int | None], ...], ...]:
        """Consume this pass's CP retirements, using objects only for overflow."""
        releases_by_cp = self._cp_request_id_releases
        self._cp_request_id_releases = ()
        if releases_by_cp is None:
            return tuple(self.dist.cp_allgather(local_releases, small_payload=True))
        if not releases_by_cp and local_releases:
            raise RuntimeError("CP retirement records were not gathered before intake")
        return releases_by_cp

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


@dataclass
class _CompletionRankState(RankState):
    """Append the completion budget only on workers that enable bounded admission."""

    reserved_tokens: int = 0

    def serialize(self, include_kv_cache_load: bool = False) -> list[int | float]:
        return [*super().serialize(include_kv_cache_load), self.reserved_tokens]

    @classmethod
    def deserialize(cls, data: list[int | float]) -> _CompletionRankState:
        state = super().deserialize(data[:-1])
        assert isinstance(state, cls)
        state.reserved_tokens = int(data[-1])
        return state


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
           keyed on (graph_bucket, num_active_tokens, num_active_requests, rank),
           where ``graph_bucket`` is the smallest captured padded decode CUDA
           graph batch size that holds one more request on that rank (0 when
           padded CUDA graphs or ``enable_cuda_graph_bucket_routing`` are
           disabled, the round's busiest rank exceeds the largest captured size,
           or the round contains context-only or multi-return child requests),
           so equal keys break by fewest tokens. Requests are sorted by token
           count (descending) for better load balancing.

    With ``kv_balanced_admission`` (``AttentionDpConfig.enable_kv_balanced_admission``),
    generation-only requests are admitted by KV load: while the first
    ``KV_BALANCE_WINDOW`` queued requests (or all that fit) are all such requests,
    ``pop_requests`` plans admission and placement together
    (``plan_kv_balanced_admission``, ordered by ``WaitingQueue.admission_groups``)
    and returns the planned ranks, which ``route_requests`` follows. A single
    rank, warmup and the benchmark fill phase admit in queue order.
    """

    def __init__(
        self,
        dist: Distributed,
        has_seq_slot_headroom: bool = False,
        kv_balanced_admission: bool = False,
        kv_balanced_admission_planner=None,
        cuda_graph_batch_sizes: Optional[Sequence[int]] = None,
    ):
        super().__init__(dist, has_seq_slot_headroom=has_seq_slot_headroom)
        self.kv_balanced_admission = kv_balanced_admission
        self._request_tokens: Callable[[int, int], int] | None = None
        # A model's RuntimeHooks.kv_balanced_admission_planner; None: the window
        # and plan_kv_balanced_admission below.
        self._kv_balanced_admission_planner = kv_balanced_admission_planner
        if kv_balanced_admission and kv_balanced_admission_planner is not None:
            logger.info(
                "Attention DP: KV-balanced admission uses the model's planner "
                f"{type(kv_balanced_admission_planner).__name__}"
            )
        # Request id -> admitting rounds it was passed over in the window.
        self._kv_balance_skipped_rounds: Dict[int, int] = {}
        self._cuda_graph_batch_sizes: tuple[int, ...] = (
            tuple(
                sorted(
                    {
                        int(b)
                        for b in cuda_graph_batch_sizes
                        if not isinstance(b, bool) and int(b) > 0
                    }
                )
            )
            if cuda_graph_batch_sizes
            else ()
        )

    def _graph_bucket(self, num_requests: int) -> int:
        """Smallest captured CUDA graph batch size >= ``num_requests`` (``num_requests`` above max; 0 if disabled)."""
        sizes = self._cuda_graph_batch_sizes
        if not sizes:
            return 0
        idx = bisect.bisect_left(sizes, num_requests)
        return sizes[idx] if idx < len(sizes) else num_requests

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        if self.dist.has_cp_helix:
            num_active_tokens = sum(req.total_input_len_cp for req in active_requests)
        else:
            num_active_tokens = sum(req.py_orig_prompt_len for req in active_requests)
        charge = self._request_tokens
        if charge is not None:
            # Warmup, benchmark fill and mixed windows still route by prompt length.
            return _CompletionRankState(
                rank=self.dist.tp_rank,
                num_active_requests=len(active_requests),
                num_active_tokens=num_active_tokens,
                reserved_tokens=sum(
                    charge(r.py_orig_prompt_len, r.py_max_new_tokens) for r in active_requests
                ),
            )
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
        free_slots = free_rank_slots(all_rank_states, max_num_active_requests)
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
        if self._request_tokens is not None:
            rank_tokens = []
            for state in all_rank_states:
                assert isinstance(state, _CompletionRankState)
                rank_tokens.append(state.reserved_tokens)
            tokens = []
            for item in window:
                assert item.request is not None
                tokens.append(
                    self._request_tokens(_item_num_input_tokens(item), item.request.max_tokens)
                )
        else:
            rank_tokens = [s.num_active_tokens for s in all_rank_states]
            tokens = [_item_num_input_tokens(item) for item in window]
        plan = (planner.plan if planner is not None else plan_kv_balanced_admission)(
            candidate_tokens=tokens,
            candidate_forced=[
                skipped_rounds.get(item.id, 0) >= KV_BALANCE_MAX_SKIPPED_ROUNDS for item in window
            ],
            rank_tokens=rank_tokens,
            rank_num_requests=[s.num_active_requests for s in all_rank_states],
            max_requests_per_rank=max_num_active_requests,
            max_new_requests=max_new_requests,
            candidate_groups=waiting_queue.admission_groups(window),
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

        sorted_requests = sorted(new_requests, key=_attention_dp_relax)

        remaining_unscheduled = self._assign_explicit_dp_ranks(
            sorted_requests,
            all_ranks_new_requests,
            all_ranks_num_active_requests,
            max_num_active_requests,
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

        Uses a min-heap to distribute requests across eligible ranks. When
        padded decode CUDA graph batch sizes are active and the round stays
        within the largest captured size with no context-only or multi-return
        child requests, ranks are ordered by their smallest next captured batch
        size first, then by fewer tokens, fewer requests, and rank; otherwise
        the bucket key is 0 (token-first).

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

        sizes = self._cuda_graph_batch_sizes
        # Without child requests the round ends with its busiest rank at
        # max(expected, busiest rank) whatever the placement; past the largest
        # captured size decode runs eagerly, rounds with context-only requests
        # never join decode CUDA graphs, and multi-return child requests expand
        # 1 + len(child_req_ids) rows onto the selected rank so counting one
        # queue item per placement can push the shared decode bucket larger.
        # Short-circuit on ``sizes`` and the captured-size bound first so the
        # disabled default path avoids scanning the batch.
        use_graph_bucket = (
            bool(sizes)
            and max(expected_num_active_requests, max(all_ranks_num_active_requests)) <= sizes[-1]
            and not any(
                _is_context_only_request(item) or _has_child_requests(item) for item in new_requests
            )
            and not any(
                _is_context_only_request(item) or _has_child_requests(item)
                for reqs in all_ranks_new_requests.values()
                for item in reqs
            )
        )

        def bucket(num_requests: int) -> int:
            return self._graph_bucket(num_requests) if use_graph_bucket else 0

        all_ranks_new_requests_heap = [
            HeapVal(
                bucket(val + 1),
                all_ranks_num_active_tokens[tp_rank],
                val,
                tp_rank,
                [],
            )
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
            val.request_list.append(req_item)
            next_num_requests = val.num_requests + 1
            if next_num_requests < expected_num_active_requests:
                val = val._replace(
                    graph_bucket=bucket(next_num_requests + 1),
                    num_tokens=val.num_tokens + token_count,
                    num_requests=next_num_requests,
                )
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
        prefer_cached_prefix: bool = False,
    ):
        super().__init__(dist, has_seq_slot_headroom=has_seq_slot_headroom)
        self.prefer_cached_prefix = prefer_cached_prefix
        self.kv_cache_manager = kv_cache_manager
        self._probe_accepts_ndarray = _kv_cache_manager_accepts_ndarray(kv_cache_manager)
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

    @staticmethod
    def _probe_request_prefix_match(
        kv_cache_manager: _PrefixProbeKVCacheManager,
        req: object,
        *,
        prefer_ndarray: bool | None = None,
    ) -> int:
        if req is None or _prompt_trimmed_prefix(req):
            return 0
        if prefer_ndarray is None:
            prefer_ndarray = _kv_cache_manager_accepts_ndarray(kv_cache_manager)
        probe_tokens: list[int] | np.ndarray | None = None
        fallback_arr: np.ndarray | list[int] | tuple[int, ...] | None = None
        if prefer_ndarray:
            get_array = getattr(req, "get_input_token_ids_array", None)
            if callable(get_array):
                arr = get_array()
                if (
                    isinstance(arr, np.ndarray)
                    and arr.ndim == 1
                    and arr.dtype == np.int32
                    and arr.flags.c_contiguous
                ):
                    if len(arr) <= 1:
                        return 0
                    probe_tokens = arr[:-1]
                elif isinstance(arr, (np.ndarray, list, tuple)):
                    fallback_arr = arr
        if probe_tokens is None:
            input_tokens = getattr(req, "input_token_ids", None)
            if input_tokens is None:
                input_tokens = fallback_arr
                if input_tokens is None and not prefer_ndarray:
                    get_array = getattr(req, "get_input_token_ids_array", None)
                    arr = get_array() if callable(get_array) else None
                    if isinstance(arr, (np.ndarray, list, tuple)):
                        input_tokens = arr
            if input_tokens is None or len(input_tokens) <= 1:
                return 0
            sliced = input_tokens[:-1]
            if isinstance(sliced, np.ndarray):
                probe_tokens = sliced.tolist()
            elif isinstance(sliced, list):
                probe_tokens = sliced
            else:
                probe_tokens = list(sliced)
        lora_config = getattr(req, "lora_config", None)
        lora_task_id = lora_config.task_id if lora_config is not None else None
        # cache_salt scopes block reuse on the backend; passing None for
        # non-salted requests is a no-op.
        cache_salt = getattr(req, "cache_salt", None)
        return kv_cache_manager.probe_prefix_match_length(
            probe_tokens,
            lora_task_id,
            cache_salt=cache_salt,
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
            match_len = self._probe_request_prefix_match(
                self.kv_cache_manager,
                req_item.request,
                prefer_ndarray=self._probe_accepts_ndarray,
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

    def _cached_prefix_rank(
        self,
        item: RequestQueueItem,
        active_requests: list[int],
        active_tokens: list[float],
        capacity: int,
    ) -> Optional[int]:
        """Balance outstanding work among ranks close to the longest prefix."""
        if _has_child_requests(item):
            return None
        matches = [self._match_len(r, item.id) for r in range(len(active_requests))]
        # Skip short shared headers. Allow a small amount of recomputation
        # when another replica with a similar prefix has less queued work.
        min_prefix_tokens = 1024
        match_tolerance = 4096
        threshold = max(min_prefix_tokens, max(matches) - match_tolerance)
        min_match = self.match_rate_threshold * _item_num_input_tokens(item)
        # Rotate equal-cost choices deterministically on every rank.
        owner = min(
            (
                r
                for r, match in enumerate(matches)
                if match >= threshold and match > min_match and active_requests[r] < capacity
            ),
            key=lambda r: (active_tokens[r] - matches[r], (r - item.id) % len(matches)),
            default=None,
        )
        if owner is None:
            return None
        # Bypass fair share only if the saved prefill covers the extra work on this rank.
        least_work = min(active_tokens[r] for r, n in enumerate(active_requests) if n < capacity)
        return owner if active_tokens[owner] - least_work <= matches[owner] else None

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

        sorted_requests = sorted(new_requests, key=_attention_dp_relax)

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

        if self.prefer_cached_prefix:
            # A fair-share cap can hide the only copy of a long prefix. Reserve real
            # slots first, then include the busiest rank in the padding bound below.
            unplaced = []
            for item in remaining_unscheduled:
                owner = self._cached_prefix_rank(
                    item,
                    all_ranks_num_active_requests,
                    all_ranks_num_active_tokens,
                    max_num_active_requests,
                )
                if owner is None:
                    unplaced.append(item)
                    continue
                all_ranks_new_requests[owner].append(item)
                all_ranks_num_active_requests[owner] += 1
                all_ranks_num_active_tokens[owner] += max(
                    _item_num_input_tokens(item) - self._match_len(owner, item.id), 0
                )
            remaining_unscheduled = unplaced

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
    (``scheduler_config.context_demote_uncached_tokens`` or its environment fallback), every routed request gets
    ``py_uncached_prefill_tokens`` once placed: a conversation's prompt grows by
    appending, so a later turn on the rank that served its previous turn there adds
    ``prompt_len`` minus that turn's prompt, which the rank caches. A first turn
    without a prefix match, a turn on another rank, or a prompt that shrank adds
    its whole prompt. A prefix-matched first turn adds only its uncached tokens.
    A turn that overflows off its conversation's rank leaves that rank's record
    unchanged.
    ``least_prefill`` places by these pending-prefill tokens instead of the prompt
    lengths of ``least_tokens``, which multi-turn traffic with long cached histories
    dominates. A nonzero cached token weight also charges a fraction of the
    estimated cached prefix for placement, including active decode requests.

    Pass a ``kv_cache_manager`` with block reuse enabled and helix CP off to
    enable hybrid prefix probing. Unbound requests (first turns and keyless
    requests) probe KV radix trees across ranks before falling back to
    ``new_conv_placement``. Already-bound conversations skip probing and keep
    sticky affinity to their home rank.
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
        cached_token_weight: float = 0.0,
        cached_token_threshold: int = 0,
        kv_cache_manager: Optional[_PrefixProbeKVCacheManager] = None,
        load_balance_weight: float = 1.0,
        match_rate_threshold: float = 0.1,
    ) -> None:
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
        self._cached_token_weight = (
            cached_token_weight if self._new_conv_placement == "least_prefill" else 0.0
        )
        self._cached_token_threshold = cached_token_threshold
        reuse_on = kv_cache_manager is not None and bool(
            getattr(kv_cache_manager, "enable_block_reuse", False)
        )
        has_helix = getattr(dist, "has_cp_helix", False) is True
        if reuse_on and has_helix:
            logger.warning(
                "attention_dp_config.enable_kv_cache_aware_routing is not "
                "supported with helix context parallelism; disabling KV-prefix "
                "probing in ConversationAwareADPRouter."
            )
        prefix_enabled = reuse_on and not has_helix
        self._kv_cache_manager: Optional[_PrefixProbeKVCacheManager] = (
            kv_cache_manager if prefix_enabled else None
        )
        self._probe_accepts_ndarray = (
            _kv_cache_manager_accepts_ndarray(self._kv_cache_manager) if prefix_enabled else False
        )
        self.reads_prompt_tokens = prefix_enabled
        self._load_balance_weight = float(load_balance_weight)
        self._match_rate_threshold = float(match_rate_threshold)
        self._all_ranks_prefix_matches: list[Dict[int, int]] = []

    def gather_prefix_matches(
        self,
        new_requests: list[RequestQueueItem],
    ) -> None:
        """Probe KV prefixes for unbound requests across ranks.

        Skips ``tp_allgather`` when every request is already bound. This is safe
        only because ``_conv_to_rank`` changes exclusively in ``route_requests``
        identically across all ranks, so every rank agrees on entering the
        collective.
        """
        if self._kv_cache_manager is None:
            self._all_ranks_prefix_matches = []
            return
        unbound = [
            req_item
            for req_item in new_requests
            if (cid := self._conversation_id(req_item)) is None or cid not in self._conv_to_rank
        ]
        if not unbound:
            self._all_ranks_prefix_matches = []
            return
        local_matches: list[int] = []
        for req_item in unbound:
            match_len = KVCacheAwareADPRouter._probe_request_prefix_match(
                self._kv_cache_manager,
                req_item.request,
                prefer_ndarray=self._probe_accepts_ndarray,
            )
            local_matches.extend([req_item.id, match_len])
        all_data = self.dist.tp_allgather(local_matches)
        self._all_ranks_prefix_matches = [
            {rank_data[i]: rank_data[i + 1] for i in range(0, len(rank_data), 2)}
            for rank_data in all_data
        ]

    def _match_len(self, rank: int, req_id: int) -> int:
        matches = self._all_ranks_prefix_matches
        return matches[rank].get(req_id, 0) if rank < len(matches) else 0

    def _pick_prefix_matched_rank(
        self,
        req_item: RequestQueueItem,
        num_active: List[int],
        token_load: List[int],
        expected_num_active_requests: int,
        avoid: frozenset | tuple,
    ) -> Optional[int]:
        if not self._all_ranks_prefix_matches or not token_load:
            return None
        req_tokens = _item_num_input_tokens(req_item)
        if req_tokens <= 0:
            return None
        tp_size = len(num_active)
        cands = [
            r
            for r in range(tp_size)
            if num_active[r] < expected_num_active_requests and r not in avoid
        ]
        if not cands:
            return None
        match_lens = {r: min(self._match_len(r, req_item.id), req_tokens) for r in cands}
        max_match = max(match_lens.values(), default=0)
        if max_match <= 0 or (max_match / req_tokens) <= self._match_rate_threshold:
            return None
        total_load = sum(token_load[r] for r in cands)
        load_denom = max(float(total_load), float(req_tokens))
        best_rank = min(
            cands,
            key=lambda r: (
                (req_tokens - match_lens[r])
                + self._load_balance_weight * (token_load[r] / load_denom * req_tokens),
                token_load[r],
                num_active[r],
                (r - self._round_robin_cursor) % tp_size,
            ),
        )
        self._round_robin_cursor = (best_rank + 1) % tp_size
        return best_rank

    def _prefill_load(self, pending: int, prompt_len: int) -> int:
        """Weight prompt tokens already cached or processed, including during decode."""
        if prompt_len <= self._cached_token_threshold:
            return pending
        return pending + int(max(0, prompt_len - pending) * self._cached_token_weight)

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        if self._cached_token_weight:
            num_active_tokens = sum(
                self._prefill_load(_pending_prefill_tokens(req), req.prompt_len)
                for req in active_requests
            )
        elif self._new_conv_placement == "least_prefill":
            num_active_tokens = sum(_pending_prefill_tokens(req) for req in active_requests)
        elif self._kv_cache_manager is not None and self._new_conv_placement in (
            "round_robin",
            "least_queued",
        ):
            num_active_tokens = sum(
                max(req.py_orig_prompt_len - req.cached_tokens, 0) for req in active_requests
            )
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
        _lru_put(self._conv_to_rank, conv_id, rank, self._max_sessions)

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
                _lru_put(self._conv_last_prompt, conv_id, (prompt_len, rank), self._max_sessions)
        if home_rank is None and self._all_ranks_prefix_matches:
            matched = min(max(self._match_len(rank, req_item.id), 0), prompt_len)
            if matched > 0:
                estimate = min(estimate, prompt_len - matched)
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

        # Not `_attention_dp_relax`: a request with attention_dp_relax=False sorts
        # first here even without an attention_dp_rank, and placement relies on it.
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
        tracks_token_load = (
            self._new_conv_placement in ("least_tokens", "least_prefill")
            or self._kv_cache_manager is not None
        )

        def placement_tokens(req_item: RequestQueueItem) -> int:
            if self._new_conv_placement == "least_prefill" and req_item.request is not None:
                pending = req_item.request.py_uncached_prefill_tokens
                assert pending is not None
                if self._cached_token_weight:
                    return self._prefill_load(pending, _item_num_input_tokens(req_item))
                return pending
            return _item_num_input_tokens(req_item)

        def added_placement_tokens(req_item: RequestQueueItem, matched_len: int) -> int:
            added = placement_tokens(req_item)
            if matched_len > 0 and not (
                self._new_conv_placement == "least_prefill" and req_item.request is not None
            ):
                added = max(added - matched_len, 0)
            return added

        token_load: list[int] = []
        if tracks_token_load:
            token_load = [0] * tp_size
            for state in all_rank_states:
                token_load[state.rank] = state.num_active_tokens + sum(
                    added_placement_tokens(item, self._match_len(state.rank, item.id))
                    for item in all_ranks_new_requests[state.rank]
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

            if rank is None and home_rank is None:
                rank = self._pick_prefix_matched_rank(
                    req_item,
                    all_ranks_num_active_requests,
                    token_load,
                    expected_num_active_requests,
                    avoid,
                )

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
            if tracks_token_load:
                token_load[rank] += added_placement_tokens(
                    req_item, self._match_len(rank, req_item.id)
                )

        self._all_ranks_prefix_matches = []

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


class WorkAwareADPRouter(ADPRouter):
    """Balances attention-DP ranks by estimated prefill work, not prompt length.

    With prefix reuse (and especially a shared KV store), most of a prompt is
    restored rather than computed, so prompt length says little about the work a
    request brings: two prompts of the same length can differ by 50x in the
    tokens they actually prefill. The default router balances by prompt length,
    which leaves one rank working through a large uncached prefill while the
    others run padding iterations in lockstep.

    The estimate for a request is how much its prompt grew over an earlier
    request of the same conversation (the earlier prompt is the reusable part).
    The router measures growth from the longest recorded prompt length that
    does not exceed the new prompt's length. A request with no such length
    counts its whole prompt. Each conversation keeps its 8 latest prompt
    lengths (`CONVERSATION_HISTORY`). A shorter side request, such as an
    agent's side request under one session id, therefore does not reset the
    main thread's base. The router charges a longer side request only its growth
    over the main thread. It can then become the base for the main thread's
    next turn, so the router undercharges that turn.
    A rank's load is the prefill its requests still in the context phase,
    or parked for an asynchronous connector load, have left. Once the
    connector answers for a request's allocation, that is its remaining
    context; before, it is the smaller of the estimate and the remaining
    context.
    Each new request goes, largest first, to the least-loaded rank with room
    for it; an n>1 request takes a slot, and adds the estimate, for each of
    its sequences.

    Every rank routes the same new requests in the same order, so the
    conversation and per-request bookkeeping stay identical across ranks.
    Prompt lengths are read with `_item_num_input_tokens`, because under
    `prompts_to_owners` only rank 0 holds the prompts and the other ranks
    route copies that carry their length instead.

    Use it on context servers whose KV cache connector saves the prompts
    they compute to a pool that every attention-DP rank loads from. A
    conversation's earlier prompt is then restorable on whichever rank a later
    request lands, so the estimate does not depend on the rank.
    `ADPRouter.create` builds it only when the connector reports
    `shares_prefixes_across_ranks`. Across routing calls, the estimate assumes
    an earlier request's prompt is in the pool by the time a later one
    prefills. The router therefore undercharges a follow-up that arrives
    before its predecessor finishes prefilling and saving. It also
    undercharges a follow-up whose predecessor never prefilled, for example
    one that the client cancels after routing.

    Only `route_requests` changes the two tables, including their LRU order,
    and it runs on every rank with the same gathered states and broadcast
    requests, so the tables stay identical across ranks. `create_rank_state`
    only reads them. The estimate is also published as
    `py_uncached_prefill_tokens` for the V2 scheduler's long-prefill demotion
    when enabled by configuration or environment (see
    `set_publish_uncached_estimate`).
    """

    # LRU cap on each table (entries are tens of bytes each), bounding memory on
    # long-running servers as conversations and requests churn.
    DEFAULT_MAX_ENTRIES = 1 << 16
    # Prompt lengths kept per conversation.
    CONVERSATION_HISTORY = 8

    def __init__(
        self,
        dist: "Distributed",
        has_seq_slot_headroom: bool = False,
        max_entries: int = DEFAULT_MAX_ENTRIES,
    ):
        super().__init__(dist, has_seq_slot_headroom=has_seq_slot_headroom)
        self._max_entries = max(1, int(max_entries))
        # conversation_id -> prompt lengths of its latest requests, oldest first.
        self._conv_prompt_lens: "OrderedDict[str, Tuple[int, ...]]" = OrderedDict()
        # request id (and n>1 child ids) -> estimated prefill tokens.
        self._estimated_work: "OrderedDict[int, int]" = OrderedDict()
        self._publish_uncached_estimate_enabled = False
        logger.info(
            "[adp_router] work-aware attention-DP routing: ranks balanced by "
            "estimated uncached prefill tokens"
        )

    @staticmethod
    def _conversation_id(req_item: RequestQueueItem) -> Optional[str]:
        # The request's own conversation_id, never subagent_affinity_id: sub-agents
        # have prompts of their own (same rule as ConversationAwareADPRouter's estimate).
        params = getattr(req_item.request, "py_conversation_params", None)
        return None if params is None else params.conversation_id

    def set_publish_uncached_estimate(self, enabled: bool) -> None:
        """Publish py_uncached_prefill_tokens only while the scheduler uses it.

        Args:
            enabled: Whether to set `py_uncached_prefill_tokens` on routed
                requests.
        """
        self._publish_uncached_estimate_enabled = enabled

    def _estimate_prefill_tokens(self, req_item: RequestQueueItem) -> int:
        """Estimate, record and (optionally) publish a new request's uncached prefill.

        Only reads the conversation history: `_record_prompt_len` adds the
        request once every request of the pass is estimated, so a request gets
        no credit for a sibling routed in the same pass, whose prompt is not
        computed yet.

        Args:
            req_item: A new request being routed.

        Returns:
            The estimated prefill tokens, at least 1.
        """
        prompt_len = _item_num_input_tokens(req_item)
        conv_id = self._conversation_id(req_item)
        work = prompt_len
        if conv_id is not None:
            # Growth over the longest recorded prompt length that does not
            # exceed this prompt's length.
            base = max(
                (n for n in self._conv_prompt_lens.get(conv_id, ()) if n <= prompt_len),
                default=None,
            )
            if base is not None:
                work = prompt_len - base
        work = max(1, work)
        _lru_put(self._estimated_work, req_item.id, work, self._max_entries)
        for child_id in req_item.child_req_ids or ():
            _lru_put(self._estimated_work, child_id, work, self._max_entries)
        if self._publish_uncached_estimate_enabled and req_item.request is not None:
            req_item.request.py_uncached_prefill_tokens = work
        return work

    @staticmethod
    def _place_explicit_ranks(
        ordered: List[RequestQueueItem],
        all_ranks_new_requests: Dict[int, List[RequestQueueItem]],
        counts: List[int],
        loads: List[int],
        work: Dict[int, int],
        max_num_active_requests: int,
    ) -> List[RequestQueueItem]:
        """Place requests that carry an explicit `attention_dp_rank`, charging every sequence.

        A strict request (`attention_dp_relax=False`) is checked as admission and
        the shared `_assign_explicit_dp_ranks` count, one slot per request, so a
        request admission let through stays on its rank. A relaxed request keeps
        its preferred rank only while all of its sequences fit there. The others
        go to balanced placement. Mutates the accumulators in place.

        Args:
            ordered: The new requests, strict ones first.
            all_ranks_new_requests: Per-rank placements, appended to.
            counts: Per-rank active requests, counting every sequence.
            loads: Per-rank estimated prefill tokens.
            work: Estimated prefill tokens per request id.
            max_num_active_requests: The per-rank cap.

        Returns:
            The requests left for balanced placement, in order.
        """
        # One slot per request, as admission counts them.
        request_counts = list(counts)
        remaining: List[RequestQueueItem] = []
        for req_item in ordered:
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            target = None if scheduling_params is None else scheduling_params.attention_dp_rank
            if target is None:
                remaining.append(req_item)
                continue
            sequences = _num_sequences(req_item)
            if _attention_dp_relax(req_item):
                fits = counts[target] + sequences <= max_num_active_requests
            else:
                fits = request_counts[target] < max_num_active_requests
            if not fits:
                remaining.append(req_item)
                continue
            all_ranks_new_requests[target].append(req_item)
            request_counts[target] += 1
            counts[target] += sequences
            loads[target] += sequences * work[req_item.id]
        return remaining

    def _record_prompt_len(self, req_item: RequestQueueItem) -> None:
        """Add a routed request's prompt length to its conversation's history."""
        conv_id = self._conversation_id(req_item)
        if conv_id is None:
            return
        prompt_len = _item_num_input_tokens(req_item)
        history = tuple(n for n in self._conv_prompt_lens.get(conv_id, ()) if n != prompt_len)
        history = (history + (prompt_len,))[-self.CONVERSATION_HISTORY :]
        _lru_put(self._conv_prompt_lens, conv_id, history, self._max_entries)

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        # Read-only on the tables (dict.get, no LRU touch): active requests are
        # rank-local, and the tables must stay identical across ranks.
        load = 0
        for req in active_requests:
            if not (req.is_context_init_state or _parked_for_connector_load(req)):
                continue
            remaining = req.context_remaining_length
            if req.py_connector_allocation_reported:
                # The connector answered for this allocation and the cursor sits
                # at the served end, before any park, so the remainder is exact.
                load += remaining
            else:
                # Not answered yet, for example a first chunk dropped after
                # scheduling: its cursor sits at the local match, and the pool
                # may serve more.
                estimate = self._estimated_work.get(req.py_request_id, req.py_orig_prompt_len)
                load += min(estimate, remaining)
        return RankState(
            rank=self.dist.tp_rank,
            num_active_requests=len(active_requests),
            num_active_tokens=load,
        )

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
        counts = [s.num_active_requests for s in all_rank_states]
        loads = [s.num_active_tokens for s in all_rank_states]
        # Every request is estimated once and recorded in queue order, which is
        # identical on every rank, against the conversation history from before
        # this pass.
        work = {req_item.id: self._estimate_prefill_tokens(req_item) for req_item in new_requests}
        for req_item in new_requests:
            self._record_prompt_len(req_item)
        remaining = self._place_explicit_ranks(
            sorted(new_requests, key=_attention_dp_relax),
            all_ranks_new_requests,
            counts,
            loads,
            work,
            max_num_active_requests,
        )
        # Largest first, so big prefills spread before small ones fill in (stable sort).
        for req_item in sorted(remaining, key=lambda item: work[item.id], reverse=True):
            sequences = _num_sequences(req_item)
            # Ranks with room for every sequence; else, when none has (admission
            # checks only the total), ranks with some room; else any rank.
            fits = [r for r in range(tp_size) if counts[r] + sequences <= max_num_active_requests]
            open_ranks = [r for r in range(tp_size) if counts[r] < max_num_active_requests]
            rank = min(fits or open_ranks or range(tp_size), key=lambda r: (loads[r], counts[r], r))
            all_ranks_new_requests[rank].append(req_item)
            loads[rank] += sequences * work[req_item.id]
            counts[rank] += sequences
        # Capped like the other routers; a rank already above the cap is
        # tolerated by PyExecutor's padding check.
        expected_num_active_requests = min(max(counts), max_num_active_requests)
        logger.debug(
            f"[adp_router][work] new_reqs_per_rank="
            f"{[len(all_ranks_new_requests[r]) for r in range(tp_size)]} "
            f"est_load_per_rank={loads}"
        )
        return all_ranks_new_requests, expected_num_active_requests
