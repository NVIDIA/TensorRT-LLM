# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine hooks every Kimi K3.1 target declares (``RuntimeHooks``).

* ``torch_mem_safety_margin``: 4 GiB outside the PyTorch cap. The cap is "free at setup - margin", so PyTorch would
  otherwise refill whatever the KV cache leaves, and long context-server runs exhaust the device in the driver
  allocations made after setup (streams, events and copy launches of the KV cache manager and transfer agents, CUDA
  IPC mappings of peer buffers, kernel attribute and module loads).
* ``kv_balanced_admission_planner``: with ``attention_dp_config.enable_kv_balanced_admission`` the attention-DP
  admission places requests count first (``K31CountFirstAdmission``).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import os
from collections import OrderedDict
from typing import Callable, ClassVar, Dict, List, Optional, Tuple

import numpy as np

from tensorrt_llm._torch.distributed.communicator import Distributed, MPIDist
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
    KimiK3DSAHybridCacheManager,
)
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.llm_request import ExecutorRequest
from tensorrt_llm._torch.pyexecutor.request_utils import (
    _PROMPT_PLACEHOLDER,
    RequestBroadcaster,
    _check_prompt_splice,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import DFlashRuntimePolicy, RuntimeHooks
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    ConversationAwareADPRouter,
    RankState,
    _item_num_input_tokens,
    _prompt_trimmed_prefix,
)
from tensorrt_llm.bindings.executor import Request
from tensorrt_llm.logger import logger

from .ops.ssm.unified_draft_cache import MlaDFlashContextPolicy

#: The engine's admission window (requests at the head of the queue to choose among), at least.
_ADMISSION_WINDOW = 32
#: Count-first KV slack: a rank may take a request while its KV stays within this factor of the mean KV per rank.
_COUNT_FIRST_KV_SLACK = 1.1
#: TRTLLM_K31_COUNT_FIRST_KV_SLACK overrides it (>= 1, or inf for count-only); every ADP rank must see the same value.
_COUNT_FIRST_KV_SLACK_ENV = "TRTLLM_K31_COUNT_FIRST_KV_SLACK"


def _count_first_kv_slack() -> float:
    raw = os.environ.get(_COUNT_FIRST_KV_SLACK_ENV, "").strip()
    slack = _COUNT_FIRST_KV_SLACK if raw == "" else float(raw)
    if math.isnan(slack) or slack < 1.0:
        raise ValueError(f"{_COUNT_FIRST_KV_SLACK_ENV}={raw!r} must be a number >= 1 (or inf)")
    return slack


class K31CountFirstAdmission:
    """Attention-DP KV-balanced admission that places each request on the rank with the fewest requests.

    An attention-DP decode step of Kimi K3.1 follows the busiest rank's request count more than its KV, so each
    admitted request goes to the rank with the fewest requests, then the least KV, among the ranks whose KV after it
    stays within ``_COUNT_FIRST_KV_SLACK`` of the mean KV per rank (else to the least-KV rank). When every candidate
    fits, the planner places the largest first. Otherwise it admits groups in priority order and promotes forced
    candidates within each group. Every rank computes the same plan from the same all-gathered inputs.
    """

    def __init__(self, kv_slack: float | None = None):
        self.kv_slack = _count_first_kv_slack() if kv_slack is None else kv_slack
        self._logged = False

    def window(self, max_new_requests: int, free_slots: int) -> int:
        if not self._logged:
            logger.info(
                f"K31CountFirstAdmission: KV slack {self.kv_slack:g} ({_COUNT_FIRST_KV_SLACK_ENV})"
            )
            self._logged = True
        return max(_ADMISSION_WINDOW, min(max_new_requests, free_slots))

    def plan(
        self,
        *,
        candidate_tokens: list[int],
        candidate_forced: list[bool],
        rank_tokens: list[int],
        rank_num_requests: list[int],
        max_requests_per_rank: int,
        max_new_requests: int,
        candidate_groups: list[int],
    ) -> list[tuple[int, int]]:
        loads = list(rank_tokens)
        counts = list(rank_num_requests)
        num_ranks = len(counts)
        free = [max(0, max_requests_per_rank - count) for count in counts]
        candidates = list(range(len(candidate_tokens)))
        budget = min(max_new_requests, sum(free), len(candidates))
        if budget <= 0:
            return []
        if budget >= len(candidates):
            order = sorted(candidates, key=lambda i: (-candidate_tokens[i], i))
        else:
            order = sorted(
                candidates, key=lambda i: (candidate_groups[i], not candidate_forced[i], i)
            )[:budget]
        plan = []
        for idx in order:
            tokens = candidate_tokens[idx]
            ranks = [r for r in range(num_ranks) if free[r] > 0]
            if math.isinf(self.kv_slack):
                fit = ranks
            else:
                ceiling = self.kv_slack * (sum(loads) + tokens) / num_ranks
                fit = [r for r in ranks if loads[r] + tokens <= ceiling]
            if fit:
                rank = min(fit, key=lambda r: (counts[r], loads[r], r))
            else:
                rank = min(ranks, key=lambda r: (loads[r], counts[r], r))
            plan.append((idx, rank))
            loads[rank] += tokens
            counts[rank] += 1
            free[rank] -= 1
        return plan


def _request_with_prompt_bytes(request: ExecutorRequest, prompt_bytes: bytes) -> ExecutorRequest:
    """A copy of ``request`` whose prompt is replaced with ``prompt_bytes`` (int32)."""
    rebuilt = Request.__new__(Request)
    rebuilt.__setstate__((prompt_bytes, *request.request.__getstate__()[1:]))
    return ExecutorRequest(rebuilt, request.inputs)


@functools.lru_cache(maxsize=1)
def _is_prompt_splice_available() -> bool:
    """Return whether ``bindings.executor.Request`` supports raw int32-byte prompt splicing."""
    try:
        _check_prompt_splice()
    except Exception:
        return False
    return True


_DELTA_CACHE_ENV = "TRTLLM_BROADCAST_PROMPT_DELTA_CACHE"


_DELTA_MIN_TOKENS = 1024


_DELTA_MIN_PREFIX_TOKENS = 1024


_DELTA_MAX_ENTRY_TOKENS = 4 * 1024 * 1024


_DELTA_MAX_ENTRIES = 8


_DELTA_MAX_TOTAL_TOKENS = 16 * 1024 * 1024


_DELTA_HEAD_PROBE_TOKENS = 64


_DELTA_NEAR_TAIL_WINDOW = 256


_DELTA_REPLACE_TOLERANCE = 256


def _delta_cache_enabled() -> bool:
    return os.environ.get(_DELTA_CACHE_ENV, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _longest_common_prefix_i32(a: np.ndarray, b: np.ndarray) -> int:
    """Return the exact longest common prefix length of two 1-D int32 arrays."""
    limit = min(int(a.size), int(b.size))
    if limit < _DELTA_MIN_PREFIX_TOKENS:
        return 0
    if not np.array_equal(a[:_DELTA_HEAD_PROBE_TOKENS], b[:_DELTA_HEAD_PROBE_TOKENS]):
        return 0
    near = max(_DELTA_HEAD_PROBE_TOKENS, limit - _DELTA_NEAR_TAIL_WINDOW)
    if np.array_equal(a[:near], b[:near]):
        if near == limit or np.array_equal(a[near:limit], b[near:limit]):
            return limit
        lo, hi = near, limit
    else:
        lo, hi = _DELTA_HEAD_PROBE_TOKENS, near
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if np.array_equal(a[lo:mid], b[lo:mid]):
            lo = mid
        else:
            hi = mid - 1
    return lo


@dataclasses.dataclass(slots=True)
class _DeltaPromptItem:
    """Wire envelope for a queued request whose prompt shares a cached broadcast prefix."""

    stripped_item: "RequestQueueItem"
    ref_id: int
    prefix_len: int
    tail_bytes: bytes


class _PromptDeltaCache:
    """Lockstep prefix-delta ring cache shared identically across all broadcast ranks.

    Every rank records each eligible prompt in identical broadcast order using the exact
    ``(ref_id, prefix_len)`` transmitted on the wire, keeping all ranks' cache tables
    deterministically synchronized without extra coordination.
    """

    def __init__(
        self,
        max_entries: int = _DELTA_MAX_ENTRIES,
        max_total_tokens: int = _DELTA_MAX_TOTAL_TOKENS,
    ) -> None:
        self._max_entries = max_entries
        self._max_total_tokens = max_total_tokens
        # Map entry_id -> (zero-copy int32 view, immutable raw int32 bytes).
        self._entries: OrderedDict[int, tuple[np.ndarray, bytes]] = OrderedDict()
        self._total_tokens = 0
        self._next_id = 1

    @staticmethod
    def _is_eligible(item: "RequestQueueItem") -> bool:
        if not item.is_normal_request or item.request is None:
            return False
        raw = getattr(item.request, "request", None)
        if not isinstance(raw, Request):
            return False
        inputs = getattr(item.request, "inputs", None)
        if inputs is not None and getattr(inputs, "prompt_trimmed_prefix", 0):
            return False
        n = int(raw.num_input_tokens)
        return _DELTA_MIN_TOKENS <= n <= _DELTA_MAX_ENTRY_TOKENS

    def _find_best_prefix(self, prompt_arr: np.ndarray) -> tuple[Optional[int], int]:
        best_ref: Optional[int] = None
        best_lcp = 0
        for ref_id, (ref_arr, _) in reversed(self._entries.items()):
            if min(int(prompt_arr.size), int(ref_arr.size)) <= best_lcp:
                continue
            lcp = _longest_common_prefix_i32(prompt_arr, ref_arr)
            if lcp > best_lcp:
                best_lcp = lcp
                best_ref = ref_id
                if best_lcp == int(prompt_arr.size):
                    break
        if best_lcp < _DELTA_MIN_PREFIX_TOKENS:
            return None, 0
        return best_ref, best_lcp

    def _record(
        self,
        prompt_arr: np.ndarray,
        prompt_bytes: bytes,
        matched_ref_id: Optional[int],
        prefix_len: int,
    ) -> None:
        n = int(prompt_arr.size)
        if n < _DELTA_MIN_TOKENS or n > _DELTA_MAX_ENTRY_TOKENS or n > self._max_total_tokens:
            return
        if (
            matched_ref_id is not None
            and matched_ref_id in self._entries
            and prefix_len >= int(self._entries[matched_ref_id][0].size) - _DELTA_REPLACE_TOLERANCE
        ):
            old_arr, _ = self._entries[matched_ref_id]
            self._total_tokens -= int(old_arr.size)
            self._entries[matched_ref_id] = (prompt_arr, prompt_bytes)
            self._total_tokens += n
            self._entries.move_to_end(matched_ref_id)
        else:
            if matched_ref_id is not None and matched_ref_id in self._entries:
                self._entries.move_to_end(matched_ref_id)
            entry_id = self._next_id
            self._next_id += 1
            self._entries[entry_id] = (prompt_arr, prompt_bytes)
            self._total_tokens += n
        while (
            len(self._entries) > self._max_entries or self._total_tokens > self._max_total_tokens
        ) and len(self._entries) > 1:
            _, (evicted_arr, _) = self._entries.popitem(last=False)
            self._total_tokens -= int(evicted_arr.size)

    def encode_items(self, items: list["RequestQueueItem"]) -> list:
        encoded: list = []
        any_delta = False
        for item in items:
            if not self._is_eligible(item):
                encoded.append(item)
                continue
            state = item.request.request.__getstate__()
            raw_bytes: bytes = state[0]
            prompt_arr = np.frombuffer(raw_bytes, dtype=np.int32)
            ref_id, prefix_len = self._find_best_prefix(prompt_arr)
            if ref_id is not None and prefix_len >= _DELTA_MIN_PREFIX_TOKENS:
                tail_bytes = raw_bytes[prefix_len * 4 :]
                stripped_req = Request.__new__(Request)
                stripped_req.__setstate__((_PROMPT_PLACEHOLDER, *state[1:]))
                stripped_item = dataclasses.replace(
                    item, request=ExecutorRequest(stripped_req, item.request.inputs)
                )
                encoded.append(_DeltaPromptItem(stripped_item, ref_id, prefix_len, tail_bytes))
                self._record(prompt_arr, raw_bytes, ref_id, prefix_len)
                any_delta = True
            else:
                encoded.append(item)
                self._record(prompt_arr, raw_bytes, None, 0)
        return encoded if any_delta else items

    def decode_items(self, payload: list) -> list["RequestQueueItem"]:
        decoded: list["RequestQueueItem"] = []
        for elem in payload:
            if isinstance(elem, _DeltaPromptItem):
                entry = self._entries.get(elem.ref_id)
                if entry is None:
                    raise RuntimeError(
                        f"RequestBroadcaster prompt-delta cache desync: missing ref_id={elem.ref_id}"
                    )
                _, ref_bytes = entry
                prefix_len = elem.prefix_len
                full_bytes = ref_bytes[: prefix_len * 4] + elem.tail_bytes
                full_arr = np.frombuffer(full_bytes, dtype=np.int32)
                restored_req = _request_with_prompt_bytes(elem.stripped_item.request, full_bytes)
                restored_item = dataclasses.replace(elem.stripped_item, request=restored_req)
                self._record(full_arr, full_bytes, elem.ref_id, prefix_len)
                decoded.append(restored_item)
            else:
                if self._is_eligible(elem):
                    raw_bytes: bytes = elem.request.request.__getstate__()[0]
                    prompt_arr = np.frombuffer(raw_bytes, dtype=np.int32)
                    self._record(prompt_arr, raw_bytes, None, 0)
                decoded.append(elem)
        return decoded


class K31DeltaRequestBroadcaster(RequestBroadcaster):
    """``RequestBroadcaster`` subclass with lockstep prefix-delta prompt compression for Kimi K3.1."""

    _pp_prompt_policy: ClassVar[Callable[[Distributed], tuple] | None] = None

    def __init__(
        self,
        dist: Distributed,
        hang_detector,
        sync_clock: bool = False,
        prompts_to_owners: bool = False,
    ) -> None:
        self._k31_pp_prompts_to_owners = False
        self._k31_pp_comms = None
        self._k31_pp_recv_comm = None
        self._k31_pp_send_comm = None
        self._k31_pp_send_q = None
        self._k31_pp_pending_sends = []
        pp_size = getattr(dist, "pp_size", 1)
        if isinstance(pp_size, int) and pp_size > 1:
            local_delta = dist.world_size > 1 and _delta_cache_enabled()
            base_comm = None
            dup = None
            dup_err = None
            try:
                from tensorrt_llm._utils import mpi_comm

                base_comm = mpi_comm()
                dup = getattr(base_comm, "Dup", None)
            except Exception as exc:
                dup_err = exc
            is_inter = getattr(base_comm, "Is_inter", None)
            get_size = getattr(base_comm, "Get_size", None)
            get_rank = getattr(base_comm, "Get_rank", None)
            parent_ok = (
                isinstance(getattr(dist, "tp_size", 1), int)
                and dist.tp_size > 1
                and getattr(dist, "cp_size", 1) == 1
                and (not isinstance(dist, Distributed) or isinstance(dist, MPIDist))
                and not (callable(is_inter) and bool(is_inter()))
                and not (callable(get_size) and int(get_size()) != dist.world_size)
            )
            gather = getattr(base_comm, "allgather", None)
            if not callable(gather):
                gather = getattr(dist, "allgather", None)
            enable_pp_owners = False
            prefix_enabled = False
            want_dup = False
            prefix_router = None
            delta = False
            if parent_ok:
                policy = type(self)._pp_prompt_policy
                relay = prefix = False
                runtime_mode: tuple = (False, ("", False))
                if policy is not None:
                    res = policy(dist)
                    if len(res) == 4:
                        relay, prefix, prefix_router, runtime_mode = res
                    else:
                        relay, prefix, prefix_router = res
                        runtime_mode = (True, ("", False))
                splice = _is_prompt_splice_available()
                local_dup_ok = callable(dup)
                rank_order_ok = (not callable(get_rank)) or int(get_rank()) == dist.rank
                protocol = (policy is not None, runtime_mode, bool(sync_clock), rank_order_ok)
                wire = (
                    bool(prompts_to_owners),
                    bool(relay and not prompts_to_owners and splice),
                    bool(prefix and relay and not prompts_to_owners and splice),
                )
                local_vote = (protocol, wire, bool(local_delta and splice), local_dup_ok)
                if callable(gather):
                    votes = gather(local_vote)
                    expected_protocol = (protocol[0], runtime_mode, bool(sync_clock), True)
                    if any(group != expected_protocol for group, _, _, _ in votes):
                        raise RuntimeError(
                            "Kimi PP workers disagree on installed pipeline hooks, "
                            "overlap/prefix-router mode, request clock, or MPI rank order"
                        )
                    agree = all(peer == wire for _, peer, _, _ in votes)
                    enable_pp_owners = agree and wire[1]
                    prefix_enabled = agree and wire[2]
                    want_dup = enable_pp_owners and all(bool(d_ok) for _, _, _, d_ok in votes)
                    delta = all(bool(capable) for _, _, capable, _ in votes)
                else:
                    if not rank_order_ok:
                        raise RuntimeError(
                            "Kimi PP workers disagree on installed pipeline hooks, "
                            "overlap/prefix-router mode, request clock, or MPI rank order"
                        )
                    enable_pp_owners = wire[1]
                    prefix_enabled = wire[2]
                    want_dup = enable_pp_owners and local_dup_ok
                    delta = local_delta and splice
            prompts_to_owners = bool(prompts_to_owners or enable_pp_owners)
            if prefix_router is not None:
                prefix_router._k31_pp_prefix_owner_prompts = prefix_enabled
            super().__init__(
                dist, hang_detector, sync_clock=sync_clock, prompts_to_owners=prompts_to_owners
            )
            self._k31_pp_prompts_to_owners = enable_pp_owners
            if enable_pp_owners and want_dup and callable(dup):
                comm_even = None
                comm_odd = None
                try:
                    comm_even = dup()
                except Exception as exc:
                    dup_err = exc
                even_ok = comm_even is not None
                if callable(gather):
                    even_ok = all(bool(v) for v in gather(even_ok))
                odd_ok = False
                if even_ok:
                    try:
                        comm_odd = dup()
                    except Exception as exc:
                        dup_err = exc
                    odd_ok = comm_odd is not None
                    if callable(gather):
                        odd_ok = all(bool(v) for v in gather(odd_ok))
                if even_ok and odd_ok:
                    self._k31_pp_comms = (comm_even, comm_odd)
                    pp_rank = int(dist.pp_rank)
                    self._k31_pp_recv_comm = comm_even if (pp_rank % 2 == 1) else comm_odd
                    self._k31_pp_send_comm = comm_even if (pp_rank % 2 == 0) else comm_odd
                else:
                    if even_ok and comm_even is not None:
                        free_fn = getattr(comm_even, "Free", None)
                        if callable(free_fn):
                            try:
                                free_fn()
                            except Exception:
                                pass
                    if dup_err is not None:
                        logger.warning(
                            "Kimi K3.1 PP4 non-blocking prompt relay fallback to sync send: %s",
                            dup_err,
                        )
            if enable_pp_owners and prefix_enabled and dist.rank == 0:
                logger.info("Kimi PP context routes owner prompts after Stage-0 prefix probes")
            self._prompt_delta_cache: Optional[_PromptDeltaCache] = (
                _PromptDeltaCache()
                if not self.prompts_to_owners and delta and _is_prompt_splice_available()
                else None
            )
            return

        super().__init__(
            dist, hang_detector, sync_clock=sync_clock, prompts_to_owners=prompts_to_owners
        )
        delta = (
            not self.prompts_to_owners
            and self.dist.world_size > 1
            and _delta_cache_enabled()
            and _is_prompt_splice_available()
        )
        # A single wire format must work for every receiver in the executor.
        if self.dist.world_size > 1 and not self.prompts_to_owners:
            gather = getattr(self.dist, "allgather", None)
            if callable(gather):
                delta = all(gather(delta))
        self._prompt_delta_cache = _PromptDeltaCache() if delta else None

    def _root_payloads(self, new_requests: list["RequestQueueItem"]) -> list:
        payloads = super()._root_payloads(new_requests)
        cache = self._prompt_delta_cache
        if cache is None or not payloads:
            return payloads
        return cache.encode_items(payloads)

    def broadcast(
        self,
        new_requests: list["RequestQueueItem"],
        *,
        known_nonempty: bool = False,
        prefer_cpu: bool = False,
        coordinate_idle: bool = False,
        idle_after_fetch: bool = False,
    ) -> list["RequestQueueItem"]:
        cache = self._prompt_delta_cache
        if cache is None:
            return super().broadcast(
                new_requests,
                known_nonempty=known_nonempty,
                prefer_cpu=prefer_cpu,
                coordinate_idle=coordinate_idle,
                idle_after_fetch=idle_after_fetch,
            )
        is_root = self.dist.rank == 0
        received = super().broadcast(
            new_requests,
            known_nonempty=known_nonempty,
            prefer_cpu=prefer_cpu,
            coordinate_idle=coordinate_idle,
            idle_after_fetch=idle_after_fetch,
        )
        if not received:
            return []
        if is_root:
            return new_requests
        return cache.decode_items(received)


def _get_input_token_ids_fast(request):
    """Return prompt token ids as an int32 ndarray when available, avoiding PyLong lists."""
    if request is None:
        return None
    get_arr = getattr(request, "get_input_token_ids_array", None)
    if callable(get_arr):
        arr = get_arr()
        if isinstance(arr, np.ndarray):
            return arr
    return getattr(request, "input_token_ids", None)


class K31ConversationPrefixADPRouter(ConversationAwareADPRouter):
    """``ConversationAwareADPRouter`` with prefix-match placement for first turns (Kimi K3.1).

    Known conversation keys keep sticky affinity to their home rank and skip the prefix probe.
    New conversation keys and keyless requests probe local V2 radix trees when
    ``enable_kv_cache_aware_routing`` and block reuse are enabled (and Helix CP is off), placing
    a sufficiently deep prefix (>= max(2048, match_rate_threshold * prompt_len)) by uncached
    tokens and load.
    """

    def __init__(
        self,
        dist,
        has_seq_slot_headroom: bool = False,
        *,
        max_sessions: int = 4096,
        fair_share_multiplier: float = 1.5,
        new_conv_placement: str = "round_robin",
        home_wait_rounds: Optional[int] = None,
        strict_affinity: bool = False,
        strict_affinity_max_wait_iters: int = 0,
        kv_cache_manager=None,
        prefix_aware_new_conv: bool = False,
        load_balance_weight: float = 1.0,
        match_rate_threshold: float = 0.1,
    ) -> None:
        super().__init__(
            dist,
            has_seq_slot_headroom=has_seq_slot_headroom,
            max_sessions=max_sessions,
            fair_share_multiplier=fair_share_multiplier,
            new_conv_placement=new_conv_placement,
            home_wait_rounds=home_wait_rounds,
            strict_affinity=strict_affinity,
            strict_affinity_max_wait_iters=strict_affinity_max_wait_iters,
        )
        self.needs_prefix_matches = self.reads_prompt_tokens = prefix_aware_new_conv
        self.kv_cache_manager = kv_cache_manager
        self.load_balance_weight = load_balance_weight
        self._match_rate_threshold = match_rate_threshold
        self._all_ranks_prefix_matches: list[dict[int, int]] = []

    @classmethod
    def from_config(
        cls,
        *,
        dist,
        has_seq_slot_headroom: bool,
        kv_cache_manager,
        attention_dp_config,
    ) -> "K31ConversationPrefixADPRouter":
        prefix_on = bool(
            attention_dp_config.enable_kv_cache_aware_routing
            and kv_cache_manager is not None
            and kv_cache_manager.enable_block_reuse
            and not dist.has_cp_helix
        )
        return cls(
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
            kv_cache_manager=kv_cache_manager if prefix_on else None,
            prefix_aware_new_conv=prefix_on,
            load_balance_weight=(
                attention_dp_config.kv_cache_routing_load_balance_weight if prefix_on else 1.0
            ),
            match_rate_threshold=(
                attention_dp_config.kv_cache_routing_match_rate_threshold if prefix_on else 0.1
            ),
        )

    def _match_len(self, rank: int, req_id: int) -> int:
        matches = self._all_ranks_prefix_matches
        return matches[rank].get(req_id, 0) if rank < len(matches) else 0

    def _score_rank(
        self, req_tokens: int, match_len: int, rank_active_tokens: float, load_denom: float
    ) -> float:
        effective = req_tokens - match_len
        normalized_load = rank_active_tokens / load_denom * req_tokens
        return effective + self.load_balance_weight * normalized_load

    def gather_prefix_matches(self, new_requests: list[RequestQueueItem]) -> None:
        unknown = (
            [item for item in new_requests if self._conversation_id(item) not in self._conv_to_rank]
            if self.needs_prefix_matches
            else []
        )
        if not unknown:
            self._all_ranks_prefix_matches = []
            return
        local_matches: list[int] = []
        for req_item in unknown:
            req = req_item.request
            if req is None or _prompt_trimmed_prefix(req):
                probe_tokens = []
            else:
                input_tokens = _get_input_token_ids_fast(req)
                probe_tokens = (
                    [] if (input_tokens is None or len(input_tokens) <= 1) else input_tokens[:-1]
                )
            lora_config = getattr(req, "lora_config", None) if req is not None else None
            lora_task_id = lora_config.task_id if lora_config is not None else None
            cache_salt = getattr(req, "cache_salt", None) if req is not None else None
            match_len = self.kv_cache_manager.probe_prefix_match_length(
                probe_tokens, lora_task_id, cache_salt=cache_salt
            )
            local_matches.extend([req_item.id, match_len])
        all_data = self.dist.tp_allgather(local_matches)
        self._all_ranks_prefix_matches = [
            {rank_data[i]: rank_data[i + 1] for i in range(0, len(rank_data), 2)}
            for rank_data in all_data
        ]

    def _prefix_rank(self, req_item, counts, token_load, hard_cap, avoid) -> Optional[int]:
        eligible = [r for r, count in enumerate(counts) if count < hard_cap and r not in avoid]
        matches = {r: self._match_len(r, req_item.id) for r in eligible}
        tokens = _item_num_input_tokens(req_item)
        if max(matches.values(), default=0) < max(2048, int(tokens * self._match_rate_threshold)):
            return None
        denom = max(sum(token_load[r] for r in eligible), tokens)
        return min(
            eligible,
            key=lambda r: (
                self._score_rank(tokens, matches[r], token_load[r], denom),
                token_load[r],
                (r - self._round_robin_cursor) % len(counts),
            ),
        )

    def _publish_uncached_prefill_estimate(
        self, req_item: RequestQueueItem, rank: int, home_rank: Optional[int]
    ) -> None:
        super()._publish_uncached_prefill_estimate(req_item, rank, home_rank)
        if home_rank is None and self._all_ranks_prefix_matches and req_item.request is not None:
            prompt_len = _item_num_input_tokens(req_item)
            req_item.request.py_uncached_prefill_tokens = max(
                prompt_len - self._match_len(rank, req_item.id), 0
            )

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

        use_matches = bool(self._all_ranks_prefix_matches)

        def placement_tokens(req_item: RequestQueueItem, rank: int) -> int:
            if use_matches and req_item.id in self._all_ranks_prefix_matches[rank]:
                return max(_item_num_input_tokens(req_item) - self._match_len(rank, req_item.id), 0)
            if self._new_conv_placement == "least_prefill" and req_item.request is not None:
                return req_item.request.py_uncached_prefill_tokens
            return _item_num_input_tokens(req_item)

        token_load: list[int] = []
        if by_tokens or use_matches:
            token_load = [0] * tp_size
            for state in all_rank_states:
                token_load[state.rank] = state.num_active_tokens + sum(
                    placement_tokens(item, state.rank)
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
                if home_rank is None and use_matches:
                    rank = self._prefix_rank(
                        req_item, counts, token_load, max_num_active_requests, avoid
                    )
                if rank is None:
                    rank = self._pick_rank(counts, token_load, expected_num_active_requests)
                if conv_id is not None and conv_id not in self._conv_to_rank:
                    # Bind this new conversation to its first-turn rank.
                    self._record_target_rank(conv_id, rank)

            self._publish_uncached_prefill_estimate(req_item, rank, home_rank)
            all_ranks_new_requests[rank].append(req_item)
            all_ranks_num_active_requests[rank] += 1
            if by_tokens or use_matches:
                token_load[rank] += placement_tokens(req_item, rank)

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


class K31ExecutorEvents:
    """``ExecutorEvents`` for Kimi K3.1: pre-initializes lazy TVM-FFI step-copy kernels during warmup.

    ``StepInputGather._kernel`` is otherwise compiled and first invoked on the first multi-step decode
    iteration after serving starts (warmup and 1-token prefill steps have ``previous_batch_len == 0``).
    Under multi-GPU serving with ``--gpu-bind=none``, TVM-FFI's ``cuda_dialect_init_library_once`` runs
    ``cuda_load_to_device`` across every visible device on first call; executing a 1-row dummy gather
    once synchronously after warmup avoids cross-GPU module-load deadlocks during the overlap loop.
    """

    def after_warmup(self) -> None:
        import torch

        from tensorrt_llm._torch.kernels.spec_step_copies import op as spec_step_copies

        need_gather = (
            spec_step_copies.is_supported() and spec_step_copies.StepInputGather._kernel is None
        )
        need_scatter = (
            spec_step_copies.slot_scatter_supported()
            and spec_step_copies.SlotScatter._kernel is None
        )
        if not (need_gather or need_scatter):
            return
        dev = torch.cuda.current_device()
        store_next_new = torch.zeros((1, 1, 1), dtype=torch.int32, device=dev)
        store_next_draft = torch.zeros((1, 1), dtype=torch.int32, device=dev)
        store_lens = torch.ones((1,), dtype=torch.int32, device=dev)
        slots = torch.zeros((1,), dtype=torch.int32, device=dev)
        if need_gather:
            pos_indices = torch.zeros((1,), dtype=torch.int32, device=dev)
            input_ids = torch.zeros((1,), dtype=torch.int32, device=dev)
            draft_tokens = torch.zeros((1,), dtype=torch.int32, device=dev)
            pos_offsets = torch.zeros((1,), dtype=torch.int32, device=dev)
            kv_offsets = torch.zeros((1,), dtype=torch.int32, device=dev)
            spec_step_copies.StepInputGather().gather(
                store_next_new,
                store_next_draft,
                store_lens,
                slots,
                pos_indices,
                1,
                1,
                0,
                input_ids,
                0,
                draft_tokens,
                0,
                pos_offsets,
                0,
                kv_offsets,
                0,
            )
        if need_scatter:
            zero2 = torch.zeros((1, 1), dtype=torch.int32, device=dev)
            spec_step_copies.SlotScatter().scatter(
                {
                    "new_tokens": zero2,
                    "next_new_tokens": zero2,
                    "new_tokens_lens": store_lens,
                    "next_draft_tokens": zero2,
                },
                0,
                1,
                slots,
                store_next_new,
                store_next_new,
                store_lens,
                store_next_draft,
            )
        torch.cuda.current_stream().synchronize()

    def before_overlap_loop(self) -> None:
        return None

    def at_shutdown(self) -> None:
        return None


K31_RUNTIME_HOOKS = RuntimeHooks(
    # KDA recurrent state, MLA latent cache and one DSA indexer K-cache buffer per MLA layer in one
    # KV cache manager V2: a subclass of the hybrid manager the engine resolves for DSA on Kimi linear.
    kv_cache_manager_cls=KimiK3DSAHybridCacheManager,
    dflash_policy=DFlashRuntimePolicy(
        uses_paged_context=MlaDFlashContextPolicy(),
        supports_helix_rejection_sampling=True,
        # The general target's DSpark drafter keeps its context in the worker's ring or the unified draft cache.
        standalone_dspark_owns_context=True,
    ),
    torch_mem_safety_margin=4 << 30,
    kv_balanced_admission_planner=K31CountFirstAdmission(),
)

# SM103 perf targets run GQADSparkForCausalLM with TRTLLM paged draft KV: they use the engine's
# separate draft KV cache manager in aggregated mode (and unified_draft_cache_kwargs in disagg mode),
# so standalone_dspark_owns_context stays False. Delta prompt broadcasting, conversation-prefix ADP
# routing, and SM103 executor prewarm events stay scoped to SM103 perf targets so SM107 Rubin and
# sm_10x__default targets inherit zero runtime-hook behavior changes.
K31_SM103_PERF_RUNTIME_HOOKS = dataclasses.replace(
    K31_RUNTIME_HOOKS,
    dflash_policy=dataclasses.replace(
        K31_RUNTIME_HOOKS.dflash_policy,
        standalone_dspark_owns_context=False,
    ),
    # Each separate GQA mirror needs its window plus the in-flight chunk and a
    # private draft block, even when the target shares a cached prefix.
    draft_pool_fixes=True,
    draft_kv_reserve_guard=True,
    request_broadcaster_cls=K31DeltaRequestBroadcaster,
    conversation_adp_router_cls=K31ConversationPrefixADPRouter,
    executor_events=K31ExecutorEvents(),
    context_onehot_index_fill=True,
)
