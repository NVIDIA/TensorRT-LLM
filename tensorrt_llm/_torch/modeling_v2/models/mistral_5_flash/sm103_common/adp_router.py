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
"""Work-balanced & prefix-aware conversation-affinity ADP router for Mistral 5 Flash SM103.

Subclasses ``ConversationAwareADPRouter`` to provide two orthogonal, strictly deterministic
optimizations on SM103 DEP workers (with Disagg GEN kept 100% untouched):

1. **SM103 Work-Balanced New-Conversation Placement (``sm103_adp_router``,
   default ON ``'1'`` / ``'ctx'`` / ``'auto'`` for **Disagg CTX ONLY**, strictly OFF by default
   on Aggregated DEP4 and Disagg GEN per live 3-arm ablation Run ``29812181``; ``'all'`` opts in
   for Agg diagnostics, ``'0'`` disables everywhere)**:
   - Routes returning conversations within ``remaining_unscheduled`` *before* unbound new
     conversations so new-conversation placement observes the true post-return rank load
     (preserving sticky home-rank affinity for returning turns unless the home rank hits
     ``max_num_active_requests`` or is in ``avoid``, guaranteeing zero prefix-cache regression).
   - Places unbound new conversations in Longest-Processing-Time-First (LPT) descending order of
     estimated uncached prefill work with deterministic tie-breaking on ``(original_index, req_id)``.
   - Scores eligible candidate ranks by combining instantaneous uncached prefill backlog
     (``token_load[r]``), a bounded active-window pinned-session KV-footprint pressure term
     (tracked in O(1) deterministically across all ranks via an LRU window of recent conversation
     prompt lengths), and all-gathered ``RankState.iter_stats`` KV utilization when populated
     (``kv_used_blocks``/``kv_total_blocks`` or ``kv_cache_stats.used_num_blocks``/``max_num_blocks``).
2. **SM103 Subagent Prefix-Aware Probing (``sm103_adp_router``, default
   ON ``'1'``)**:
   - Probes each rank's V2 radix tree for unknown ``conversation_id``s (e.g. ``::sa:`` subagent
     turn-0 forks) when ``enable_kv_cache_aware_routing`` (or explicit opt-in
     ``sm103_adp_router``) and ``enable_block_reuse`` are active (and
     Helix CP is off and the worker is not Disagg GEN).
   - Kept OFF when ``enable_kv_cache_aware_routing=False`` by default because setting
     ``reads_prompt_tokens=True`` disables ``RuntimeHooks.prompts_to_owners=True`` in
     ``PyExecutor._create_request_broadcaster`` (forcing full prompt broadcast to all 4 ranks).

Wired via ``RuntimeHooks.conversation_adp_router_cls``.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    ConversationAwareADPRouter,
    _item_num_input_tokens,
    _prompt_trimmed_prefix,
)
from tensorrt_llm.logger import logger

try:
    from tensorrt_llm.bindings.executor import RequestType as _ExecutorRequestType
except (ImportError, ModuleNotFoundError):
    _ExecutorRequestType = None

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
    from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import RankState

#: Minimum matched prefix tokens required to override new-conversation load balancing.
SM103_PREFIX_ROUTER_MIN_MATCH_TOKENS = 2048

#: Calibrated SM103 defaults (first-principles AgentX 4-rank simulation across 1200s & 3600s).
SM103_ADP_DEFAULT_KV_FOOTPRINT_WEIGHT = 0.005
SM103_ADP_DEFAULT_KV_FOOTPRINT_CAP_TOKENS = 8192.0
SM103_ADP_DEFAULT_KV_FOOTPRINT_WINDOW = 1024
SM103_ADP_DEFAULT_KV_UTIL_WEIGHT_TOKENS = 16384.0
SM103_ADP_DEFAULT_KV_UTIL_THRESHOLD = 0.70


def sm103_prefix_adp_router_enabled() -> bool:
    """Return True (SM103 conversation-prefix ADP router is enabled)."""
    return True


def sm103_prefix_adp_router_auto_enabled() -> bool:
    """Return False (prefix probing activates only when kv_cache_aware_routing is enabled)."""
    return False


def sm103_adp_work_balance_mode() -> str:
    """Return calibrated ADP work-balance mode ('ctx': active on disagg context workers)."""
    return "ctx"


def sm103_adp_work_balance_enabled() -> bool:
    """Return True (disagg context ADP work balance is enabled)."""
    return True


def _extract_rank_kv_utilization(state: Any) -> Optional[float]:
    """Deterministically extract rank KV-block utilization in ``[0.0, 1.0]`` from ``RankState``.

    Reads ONLY all-gathered ``state.iter_stats`` fields (guaranteed identical across all ADP ranks):
      1. ``iter_stats.kv_used_blocks`` / ``iter_stats.kv_total_blocks`` (when ``total > 0`` and
         ``used >= 0``, populated by ``KvLoadTracker``); else
      2. ``iter_stats.kv_cache_stats.used_num_blocks`` / ``max_num_blocks`` (when ``max > 0`` and
         ``used >= 0``, populated when ``enable_iter_perf_stats=True``).

    Returns ``None`` when neither all-gathered KV snapshot is populated.
    """
    iter_stats = getattr(state, "iter_stats", None)
    if iter_stats is None:
        return None

    used = getattr(iter_stats, "kv_used_blocks", -1)
    total = getattr(iter_stats, "kv_total_blocks", -1)
    if (
        isinstance(used, (int, float))
        and isinstance(total, (int, float))
        and total > 0
        and used >= 0
    ):
        return min(max(float(used) / float(total), 0.0), 1.0)

    kv_stats = getattr(iter_stats, "kv_cache_stats", None)
    if kv_stats is not None:
        s_used = getattr(kv_stats, "used_num_blocks", -1)
        s_total = getattr(kv_stats, "max_num_blocks", -1)
        if (
            isinstance(s_used, (int, float))
            and isinstance(s_total, (int, float))
            and s_total > 0
            and s_used >= 0
        ):
            return min(max(float(s_used) / float(s_total), 0.0), 1.0)

    return None


def _normalize_disagg_role(role: Optional[str]) -> Optional[str]:
    """Normalize a ``TRTLLM_DISAGG_ROLE`` value to ``'context'``, ``'generation'``, or ``None``.

    Mirrors ``tensorrt_llm._utils.normalize_disagg_role`` without requiring compiled bindings.
    """
    normalized = (role or "").strip().lower()
    if normalized == "context" or normalized.startswith("ctx"):
        return "context"
    if normalized.startswith("gen"):
        return "generation"
    return None


def _is_disagg_generation_worker(kv_cache_manager: Any) -> bool:
    """Return True when this worker is a disaggregated generation-only (GEN) worker.

    Detects GEN role via:
      1. ``kv_cache_manager.is_disagg`` + ``TRTLLM_DISAGG_ROLE`` (set by ``trtllm-serve
         --server_role GENERATION`` and disaggregated MPI launchers, matching
         ``_util._disagg_role``); or
      2. Explicit ``TRTLLM_DISAGG_ROLE`` starting with ``gen`` even when a stub manager omits
         ``is_disagg``; or
      3. ``kv_cache_manager`` disagg generation-only flags (``is_disagg_gen``,
         ``gen_completion_reservation``, ``enable_disagg_completion_reservation``, or
         ``kv_cache_config.defer_generation_only_release``).

    On Disagg GEN workers, KV caches arrive from CTX via transfer rather than local prefill, so
    disabling prefix probing keeps ``reads_prompt_tokens=False`` (preserving
    ``RuntimeHooks.prompts_to_owners=True``) and avoids wasted ``tp_allgather`` radix probes.
    """
    role = _normalize_disagg_role(os.environ.get("TRTLLM_DISAGG_ROLE"))
    if role == "generation":
        return True
    if kv_cache_manager is None:
        return False
    if bool(getattr(kv_cache_manager, "is_disagg_gen", False)):
        return True
    if role == "context":
        return False
    if bool(getattr(kv_cache_manager, "is_disagg", False)):
        kv_cfg = getattr(kv_cache_manager, "kv_cache_config", None)
        if bool(getattr(kv_cache_manager, "gen_completion_reservation", False)) or bool(
            getattr(kv_cache_manager, "enable_disagg_completion_reservation", False)
        ):
            return True
        if kv_cfg is not None and (
            bool(getattr(kv_cfg, "enable_disagg_completion_reservation", False))
            or bool(getattr(kv_cfg, "defer_generation_only_release", False))
        ):
            return True
        # Check explicit disagg role attribute on manager if provided.
        mgr_role = _normalize_disagg_role(getattr(kv_cache_manager, "disagg_role", None))
        if mgr_role == "generation":
            return True
    return False


def _is_disagg_context_worker(kv_cache_manager: Any) -> bool:
    """Return True ONLY when this worker is a disaggregated context-only (CTX) worker.

    Live 3-arm ablation (Run ``29812181`` on ``nvl72d002-t03``) proved that SM103
    ``ADP_WORK_BALANCE`` helps Disagg CTX (``C03``: ``+4.93% Y / +18.09% X90 / -10.27% TTFT``)
    but regresses Aggregated DEP4 (``B07``: disabling on Agg recovered ``+11.92% X90 / +4.18% Y /
    -35.07% TTFT / -37.7% prefill-step p99 / 0 OOMs``) because the LRU KV-footprint penalty
    overrides ``least_prefill`` onto decode-busy ranks when KV util is low (8-12%).

    Detection hierarchy (strictly False on Aggregated DEP4 and Disagg GEN):
      1. Explicit ``TRTLLM_DISAGG_ROLE``: ``'context'``/``'ctx*'`` -> ``True``;
         ``'generation'``/``'gen*'`` -> ``False``.
      2. Explicit manager flags: ``is_disagg_gen=True`` -> ``False``; explicit
         ``disagg_role`` on manager (``'context'`` -> ``True``, ``'generation'`` -> ``False``);
         ``is_disagg=True`` and not ``_is_disagg_generation_worker`` -> ``True``.
      3. Otherwise (Aggregated worker: ``TRTLLM_DISAGG_ROLE`` unset and ``is_disagg=False``) -> ``False``.
    """
    role = _normalize_disagg_role(os.environ.get("TRTLLM_DISAGG_ROLE"))
    if role == "context":
        return True
    if role == "generation":
        return False
    if kv_cache_manager is None:
        return False
    if bool(getattr(kv_cache_manager, "is_disagg_gen", False)):
        return False
    mgr_role = _normalize_disagg_role(getattr(kv_cache_manager, "disagg_role", None))
    if mgr_role == "context":
        return True
    if mgr_role == "generation":
        return False
    if bool(getattr(kv_cache_manager, "is_disagg", False)):
        return not _is_disagg_generation_worker(kv_cache_manager)
    return False


def _is_generation_only_request(req_item: Any) -> bool:
    """Return True when ``req_item`` is a disaggregated generation-only request."""
    req = getattr(req_item, "request", None)
    if req is None:
        return False
    if bool(getattr(req, "is_generation_only_request", False)):
        return True
    req_type = getattr(req, "request_type", None)
    if req_type is not None:
        if _ExecutorRequestType is not None and req_type == getattr(
            _ExecutorRequestType, "REQUEST_TYPE_GENERATION_ONLY", None
        ):
            return True
        if getattr(req_type, "name", "") == "REQUEST_TYPE_GENERATION_ONLY":
            return True
    disagg_params = getattr(req, "disaggregated_params", None)
    if disagg_params is not None:
        dp_type = getattr(disagg_params, "request_type", None)
        if isinstance(dp_type, str) and dp_type.strip().lower() in (
            "generation_only",
            "request_type_generation_only",
        ):
            return True
        if getattr(dp_type, "name", "").upper() in (
            "GENERATION_ONLY",
            "REQUEST_TYPE_GENERATION_ONLY",
        ):
            return True
    return False


def _get_input_token_ids_fast(request: Any) -> Any:
    """Return prompt token IDs as an int32 ndarray when available, avoiding Python int lists."""
    if request is None:
        return None
    get_arr = getattr(request, "get_input_token_ids_array", None)
    if callable(get_arr):
        arr = get_arr()
        if isinstance(arr, np.ndarray):
            return arr
    return getattr(request, "input_token_ids", None)


class Sm103ConversationPrefixADPRouter(ConversationAwareADPRouter):
    """``ConversationAwareADPRouter`` with SM103 work-balanced placement & prefix probing.

    Behavior contract:
      - Known ``conversation_id``s keep sticky home-rank affinity (up to ``max_num_active_requests``
        when not in ``avoid``) and skip prefix probing, guaranteeing zero prefix-cache hit-rate
        regression on returning multi-turn conversations.
      - When ``work_balance`` is active (``sm103_adp_router``, default ON,
        automatically OFF on Disagg GEN workers):
          * Returning-conversation turns within ``remaining_unscheduled`` are placed *before*
            unbound new conversations so new-conversation placement observes the true post-return
            rank load.
          * Unbound new conversations are placed in Longest-Processing-Time-First (LPT) descending
            order of estimated uncached prefill tokens (with deterministic tie-breaking on
            ``(original_index, req_item.id)``).
          * New-conversation rank selection under ``least_tokens`` / ``least_prefill`` combines
            instantaneous ``token_load[r]`` with (i) a bounded deterministic active-window
            pinned-session KV-footprint pressure term (O(1) LRU tracking per rank, identical on all
            ADP ranks) and (ii) all-gathered ``RankState.iter_stats`` KV-block utilization pressure
            whenever populated.
      - Unknown ``conversation_id``s (e.g. ``::sa:`` subagent turn-0 forks) and keyless requests
        probe local V2 radix trees when ``enable_kv_cache_aware_routing`` (or explicit opt-in
        ``sm103_adp_router``) and ``kv_cache_manager.enable_block_reuse``
        are enabled (and Helix CP is off and the worker is not Disagg GEN).
      - Disagg GEN workers force both ``prefix_aware_new_conv=False`` (``reads_prompt_tokens=False``,
        preserving ``RuntimeHooks.prompts_to_owners=True``) and ``work_balance=False`` (zero
        overhead, identical to ``ConversationAwareADPRouter``).
    """

    def __init__(
        self,
        dist: Any,
        has_seq_slot_headroom: bool = False,
        *,
        max_sessions: int = ConversationAwareADPRouter.DEFAULT_MAX_SESSIONS,
        fair_share_multiplier: float = 2.0,
        new_conv_placement: str = "round_robin",
        home_wait_rounds: Optional[int] = None,
        strict_affinity: bool = False,
        strict_affinity_max_wait_iters: int = 0,
        kv_cache_manager: Any = None,
        prefix_aware_new_conv: bool = False,
        load_balance_weight: float = 1.0,
        match_rate_threshold: float = 0.1,
        min_match_tokens: int = SM103_PREFIX_ROUTER_MIN_MATCH_TOKENS,
        work_balance: Optional[bool] = None,
        kv_footprint_weight: Optional[float] = None,
        kv_footprint_cap_tokens: Optional[float] = None,
        kv_footprint_window: Optional[int] = None,
        kv_util_weight_tokens: Optional[float] = None,
        kv_util_threshold: Optional[float] = None,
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
        prefix_active = bool(prefix_aware_new_conv and kv_cache_manager is not None)
        self.needs_prefix_matches = prefix_active
        self.reads_prompt_tokens = prefix_active
        self.kv_cache_manager = kv_cache_manager if prefix_active else None
        self.load_balance_weight = float(load_balance_weight)
        self._match_rate_threshold = float(match_rate_threshold)
        self._min_match_tokens = max(1, int(min_match_tokens))
        self._all_ranks_prefix_matches: list[dict[int, int]] = []

        # SM103 deterministic work-balance state (identical across all ADP ranks).
        self._work_balance_enabled = (
            sm103_adp_work_balance_enabled() if work_balance is None else bool(work_balance)
        )
        self._kv_footprint_weight = (
            SM103_ADP_DEFAULT_KV_FOOTPRINT_WEIGHT
            if kv_footprint_weight is None
            else max(0.0, float(kv_footprint_weight))
        )
        self._kv_footprint_cap_tokens = (
            SM103_ADP_DEFAULT_KV_FOOTPRINT_CAP_TOKENS
            if kv_footprint_cap_tokens is None
            else max(0.0, float(kv_footprint_cap_tokens))
        )
        raw_win = (
            SM103_ADP_DEFAULT_KV_FOOTPRINT_WINDOW
            if kv_footprint_window is None
            else max(1, int(kv_footprint_window))
        )
        self._kv_footprint_window = min(raw_win, self._max_sessions)
        self._kv_util_weight_tokens = (
            SM103_ADP_DEFAULT_KV_UTIL_WEIGHT_TOKENS
            if kv_util_weight_tokens is None
            else max(0.0, float(kv_util_weight_tokens))
        )
        raw_thresh = (
            SM103_ADP_DEFAULT_KV_UTIL_THRESHOLD
            if kv_util_threshold is None
            else float(kv_util_threshold)
        )
        self._kv_util_threshold = min(max(raw_thresh, 0.0), 0.99)

        # Bounded LRU of active pinned-conversation KV footprints: conv_id -> (prompt_len, rank).
        # Maintained strictly in O(1) from deterministic route_requests decisions so every rank
        # computes bit-identical per-rank resident KV footprint sums.
        tp_size = max(1, int(getattr(dist, "tp_size", 1)))
        self._active_conv_footprint: "OrderedDict[str, Tuple[int, int]]" = OrderedDict()
        self._rank_kv_footprint: List[int] = [0] * tp_size

    @property
    def work_balance_enabled(self) -> bool:
        """Whether SM103 LPT + KV-footprint/pressure work balancing is active."""
        return self._work_balance_enabled

    @classmethod
    def from_config(
        cls,
        *,
        dist: Any,
        has_seq_slot_headroom: bool,
        kv_cache_manager: Any,
        attention_dp_config: Any,
    ) -> "Sm103ConversationPrefixADPRouter":
        """Construct from executor attention-DP config (required by ``PyExecutor._create_adp_router``)."""
        is_gen_worker = _is_disagg_generation_worker(kv_cache_manager)
        is_ctx_worker = _is_disagg_context_worker(kv_cache_manager)
        prefix_requested = bool(
            getattr(attention_dp_config, "enable_kv_cache_aware_routing", False)
            or sm103_prefix_adp_router_auto_enabled()
        )
        prefix_on = bool(
            sm103_prefix_adp_router_enabled()
            and prefix_requested
            and kv_cache_manager is not None
            and getattr(kv_cache_manager, "enable_block_reuse", False)
            and not getattr(dist, "has_cp_helix", False)
            and not is_gen_worker
        )
        wb_mode = sm103_adp_work_balance_mode()
        work_balance_on = bool(
            not is_gen_worker and (wb_mode == "all" or (wb_mode == "ctx" and is_ctx_worker))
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
            work_balance=work_balance_on,
        )

    def _ensure_footprint_ranks(self, tp_size: int) -> None:
        if len(self._rank_kv_footprint) < tp_size:
            self._rank_kv_footprint.extend([0] * (tp_size - len(self._rank_kv_footprint)))

    def _evict_footprint_entry(self, conv_id: str) -> None:
        prev = self._active_conv_footprint.pop(conv_id, None)
        if prev is not None:
            prev_len, prev_rank = prev
            if 0 <= prev_rank < len(self._rank_kv_footprint):
                self._rank_kv_footprint[prev_rank] = max(
                    0, self._rank_kv_footprint[prev_rank] - prev_len
                )

    def _record_target_rank(self, conv_id: str, rank: int) -> None:
        """Bind/refresh conversation rank, keeping active KV-footprint LRU coherent on eviction."""
        self._conv_to_rank[conv_id] = rank
        self._conv_to_rank.move_to_end(conv_id)
        while len(self._conv_to_rank) > self._max_sessions:
            evicted_id, _ = self._conv_to_rank.popitem(last=False)
            self._evict_footprint_entry(evicted_id)

    def _update_conv_kv_footprint(
        self,
        req_item: "RequestQueueItem",
        rank: int,
        home_rank: Optional[int],
        tp_size: int,
    ) -> None:
        """Deterministically update O(1) per-rank active pinned-session KV footprint."""
        if not self._work_balance_enabled:
            return
        if home_rank is not None and rank != home_rank:
            # Overflow turn does not rebind or migrate the conversation's home KV footprint.
            return
        conv_id = self._footprint_conv_id(req_item)
        if conv_id is None:
            return
        prompt_len = max(0, int(_item_num_input_tokens(req_item)))
        if prompt_len <= 0:
            return
        self._ensure_footprint_ranks(tp_size)
        prev = self._active_conv_footprint.get(conv_id)
        if prev is not None:
            prev_len, prev_rank = prev
            if 0 <= prev_rank < len(self._rank_kv_footprint):
                self._rank_kv_footprint[prev_rank] = max(
                    0, self._rank_kv_footprint[prev_rank] - prev_len
                )
        self._active_conv_footprint[conv_id] = (prompt_len, rank)
        self._active_conv_footprint.move_to_end(conv_id)
        self._rank_kv_footprint[rank] += prompt_len
        while len(self._active_conv_footprint) > self._kv_footprint_window:
            _, (evicted_len, evicted_rank) = self._active_conv_footprint.popitem(last=False)
            if 0 <= evicted_rank < len(self._rank_kv_footprint):
                self._rank_kv_footprint[evicted_rank] = max(
                    0, self._rank_kv_footprint[evicted_rank] - evicted_len
                )

    def _footprint_conv_id(self, req_item: "RequestQueueItem") -> Optional[str]:
        """Return per-conversation KV accounting key (distinct per subagent, matching base router)."""
        req = getattr(req_item, "request", None)
        if req is not None:
            conv_params = getattr(req, "py_conversation_params", None)
            conv_id = getattr(conv_params, "conversation_id", None)
            if conv_id is not None:
                return conv_id
        return self._conversation_id(req_item)

    def _kv_pressure_penalty(
        self,
        rank: int,
        min_footprint: int,
        rank_kv_utils: Optional[List[Optional[float]]],
    ) -> float:
        """Compute bounded KV-footprint + RankState KV-utilization penalty in token-load units."""
        penalty = 0.0
        if self._kv_footprint_weight > 0.0 and rank < len(self._rank_kv_footprint):
            fp_excess = max(0, self._rank_kv_footprint[rank] - min_footprint)
            fp_pen = self._kv_footprint_weight * float(fp_excess)
            if self._kv_footprint_cap_tokens > 0.0:
                fp_pen = min(fp_pen, self._kv_footprint_cap_tokens)
            penalty += fp_pen
        if (
            self._kv_util_weight_tokens > 0.0
            and rank_kv_utils is not None
            and rank < len(rank_kv_utils)
        ):
            util = rank_kv_utils[rank]
            if util is not None and util > self._kv_util_threshold:
                norm_excess = (util - self._kv_util_threshold) / max(
                    1.0 - self._kv_util_threshold, 1e-6
                )
                penalty += self._kv_util_weight_tokens * (norm_excess * norm_excess)
        return penalty

    def _pick_rank_work_balanced(
        self,
        num_active: List[int],
        token_load: List[int],
        soft_cap: int,
        rank_kv_utils: Optional[List[Optional[float]]] = None,
    ) -> int:
        """SM103 work-balanced rank selector for new/overflow conversations.

        Under ``least_tokens`` / ``least_prefill``, combines instantaneous ``token_load[r]`` with
        bounded pinned-session KV-footprint pressure and all-gathered ``RankState`` KV utilization
        pressure. Falls back cleanly to ``_pick_rank`` for ``round_robin`` / ``least_queued``.
        """
        if not self._work_balance_enabled or self._new_conv_placement not in (
            "least_tokens",
            "least_prefill",
        ):
            return self._pick_rank(num_active, token_load, soft_cap)

        tp_size = len(num_active)
        self._ensure_footprint_ranks(tp_size)
        preferred = [r for r in range(tp_size) if num_active[r] < soft_cap]
        cands = preferred or list(range(tp_size))
        min_fp = min(self._rank_kv_footprint[r] for r in cands)
        cursor = self._round_robin_cursor

        rank = min(
            cands,
            key=lambda r: (
                float(token_load[r]) + self._kv_pressure_penalty(r, min_fp, rank_kv_utils),
                token_load[r],
                num_active[r],
                (r - cursor) % tp_size,
            ),
        )
        self._round_robin_cursor = (rank + 1) % tp_size
        return rank

    def _match_len(self, rank: int, req_id: int) -> int:
        matches = self._all_ranks_prefix_matches
        return matches[rank].get(req_id, 0) if rank < len(matches) else 0

    def _score_rank(
        self, req_tokens: int, match_len: int, rank_active_tokens: float, load_denom: float
    ) -> float:
        effective = max(req_tokens - match_len, 0)
        normalized_load = (rank_active_tokens / load_denom) * req_tokens if load_denom > 0 else 0.0
        return effective + self.load_balance_weight * normalized_load

    def gather_prefix_matches(self, new_requests: list["RequestQueueItem"]) -> None:
        """Probe local V2 radix trees only for prefill-capable requests with unknown ``conversation_id``."""
        unknown = (
            [
                item
                for item in new_requests
                if self._conversation_id(item) not in self._conv_to_rank
                and not _is_generation_only_request(item)
            ]
            if self.needs_prefix_matches and self.kv_cache_manager is not None
            else []
        )
        if not unknown:
            self._all_ranks_prefix_matches = []
            return
        local_matches: list[int] = []
        for req_item in unknown:
            req = req_item.request
            if req is None or _prompt_trimmed_prefix(req):
                probe_tokens: Any = []
            else:
                input_tokens = _get_input_token_ids_fast(req)
                probe_tokens = (
                    [] if (input_tokens is None or len(input_tokens) <= 1) else input_tokens[:-1]
                )
            lora_config = getattr(req, "lora_config", None) if req is not None else None
            lora_task_id = lora_config.task_id if lora_config is not None else None
            cache_salt = getattr(req, "cache_salt", None) if req is not None else None
            match_len = int(
                self.kv_cache_manager.probe_prefix_match_length(
                    probe_tokens, lora_task_id, cache_salt=cache_salt
                )
            )
            local_matches.extend([req_item.id, match_len])
        all_data = self.dist.tp_allgather(local_matches)
        self._all_ranks_prefix_matches = [
            {int(rank_data[i]): int(rank_data[i + 1]) for i in range(0, len(rank_data), 2)}
            for rank_data in all_data
        ]

    def _prefix_rank(
        self,
        req_item: "RequestQueueItem",
        counts: list[int],
        token_load: list[int],
        hard_cap: int,
        avoid: Any,
        rank_kv_utils: Optional[List[Optional[float]]] = None,
    ) -> Optional[int]:
        eligible = [r for r, count in enumerate(counts) if count < hard_cap and r not in avoid]
        if not eligible:
            return None
        matches = {r: self._match_len(r, req_item.id) for r in eligible}
        tokens = _item_num_input_tokens(req_item)
        min_required = max(self._min_match_tokens, int(tokens * self._match_rate_threshold))
        if max(matches.values(), default=0) < min_required:
            return None
        if self._work_balance_enabled:
            self._ensure_footprint_ranks(len(counts))
            min_fp = min(self._rank_kv_footprint[r] for r in eligible)
            effective_loads = {
                r: float(token_load[r]) + self._kv_pressure_penalty(r, min_fp, rank_kv_utils)
                for r in eligible
            }
        else:
            effective_loads = {r: float(token_load[r]) for r in eligible}
        denom = max(sum(effective_loads[r] for r in eligible), float(tokens))
        return min(
            eligible,
            key=lambda r: (
                self._score_rank(tokens, matches[r], effective_loads[r], denom),
                token_load[r],
                (r - self._round_robin_cursor) % len(counts),
            ),
        )

    def _publish_uncached_prefill_estimate(
        self, req_item: "RequestQueueItem", rank: int, home_rank: Optional[int]
    ) -> None:
        super()._publish_uncached_prefill_estimate(req_item, rank, home_rank)
        if (
            self._publish_uncached_estimate_enabled
            and home_rank is None
            and self._all_ranks_prefix_matches
            and req_item.request is not None
            and rank < len(self._all_ranks_prefix_matches)
            and req_item.id in self._all_ranks_prefix_matches[rank]
        ):
            prompt_len = _item_num_input_tokens(req_item)
            req_item.request.py_uncached_prefill_tokens = max(
                prompt_len - self._match_len(rank, req_item.id), 0
            )

    def _estimated_unbound_work(self, req_item: "RequestQueueItem", use_matches: bool) -> int:
        """Deterministic prefill work estimate for LPT ordering of unbound new conversations."""
        prompt_len = max(0, int(_item_num_input_tokens(req_item)))
        if use_matches and self._all_ranks_prefix_matches:
            best_match = max(
                (rank_map.get(req_item.id, 0) for rank_map in self._all_ranks_prefix_matches),
                default=0,
            )
            min_required = max(self._min_match_tokens, int(prompt_len * self._match_rate_threshold))
            if best_match >= min_required:
                return max(prompt_len - best_match, 0)
        return prompt_len

    def route_requests(
        self,
        all_rank_states: list["RankState"],
        new_requests: list["RequestQueueItem"],
        max_num_active_requests: int,
        placement: Optional[Dict[int, int]] = None,
    ) -> Tuple[Dict[int, List["RequestQueueItem"]], int]:
        tp_size = len(all_rank_states)
        all_ranks_new_requests: Dict[int, List["RequestQueueItem"]] = {
            s.rank: [] for s in all_rank_states
        }
        all_ranks_num_active_requests = [0] * tp_size
        rank_kv_utils: List[Optional[float]] = [None] * tp_size
        for s in all_rank_states:
            all_ranks_num_active_requests[s.rank] = s.num_active_requests
            if self._work_balance_enabled:
                rank_kv_utils[s.rank] = _extract_rank_kv_utilization(s)

        # 0) Planned home-wait admissions go directly to their conversation's home rank.
        unplanned: list["RequestQueueItem"] = []
        for req_item in new_requests:
            rank = None if placement is None else placement.get(req_item.id)
            if rank is None:
                unplanned.append(req_item)
                continue
            conv_id = self._conversation_id(req_item)
            if conv_id is not None:
                self._record_target_rank(conv_id, rank)  # LRU touch
            self._publish_uncached_prefill_estimate(req_item, rank, rank)
            self._update_conv_kv_footprint(req_item, rank, rank, tp_size)
            all_ranks_new_requests[rank].append(req_item)
            all_ranks_num_active_requests[rank] += 1

        def get_relax_value(req_item: "RequestQueueItem") -> bool:
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            if scheduling_params is None:
                return True
            return scheduling_params.attention_dp_relax

        sorted_requests = sorted(unplanned, key=get_relax_value)

        # Strict-affinity reservations place returning conversations before anything else.
        unreserved: list["RequestQueueItem"] = []
        for req_item in sorted_requests:
            rank = self.admission_rank(req_item)
            if rank is None or all_ranks_num_active_requests[rank] >= max_num_active_requests:
                unreserved.append(req_item)
                continue
            self._publish_uncached_prefill_estimate(req_item, rank, rank)
            self._update_conv_kv_footprint(req_item, rank, rank, tp_size)
            all_ranks_new_requests[rank].append(req_item)
            all_ranks_num_active_requests[rank] += 1
            conv_id = self._conversation_id(req_item)
            if conv_id is not None:
                self._record_target_rank(conv_id, rank)

        # 1) Honor explicit attention_dp_rank hints for new conversations.
        pre_explicit_counts = [len(all_ranks_new_requests[r]) for r in range(tp_size)]
        remaining_unscheduled = self._assign_new_conversation_explicit_dp_ranks(
            unreserved,
            all_ranks_new_requests,
            all_ranks_num_active_requests,
            max_num_active_requests,
        )
        if self._work_balance_enabled:
            for r in range(tp_size):
                for item in all_ranks_new_requests[r][pre_explicit_counts[r] :]:
                    self._update_conv_kv_footprint(item, r, None, tp_size)

        # Only all-gathered state and broadcast requests enter load estimation so every rank agrees.
        by_tokens = self._new_conv_placement in ("least_tokens", "least_prefill")
        use_matches = bool(self._all_ranks_prefix_matches)

        def placement_tokens(req_item: "RequestQueueItem", rank: int) -> int:
            if (
                use_matches
                and rank < len(self._all_ranks_prefix_matches)
                and req_item.id in self._all_ranks_prefix_matches[rank]
            ):
                return max(_item_num_input_tokens(req_item) - self._match_len(rank, req_item.id), 0)
            if self._new_conv_placement == "least_prefill" and req_item.request is not None:
                est = getattr(req_item.request, "py_uncached_prefill_tokens", None)
                if est is not None:
                    return int(est)
            return _item_num_input_tokens(req_item)

        token_load: list[int] = []
        if by_tokens or use_matches:
            token_load = [0] * tp_size
            for state in all_rank_states:
                token_load[state.rank] = state.num_active_tokens + sum(
                    placement_tokens(item, state.rank)
                    for item in all_ranks_new_requests[state.rank]
                )

        # 2) Soft fair-share cap for spreading new conversations without overfilling any rank.
        expected_num_active_requests = self._expected_num_active_requests(
            all_ranks_num_active_requests,
            len(remaining_unscheduled),
            tp_size,
            multiplier=self._fair_share_multiplier,
            hard_cap=max_num_active_requests,
        )

        # SM103: When work_balance is enabled (and placement is token/prefill-based or prefix
        # matches are active), order remaining_unscheduled deterministically:
        #   (i) returning conversations first (updating their home rank's load & counts before any
        #       new conversation is placed, preserving sticky prefix-cache affinity), then
        #  (ii) unbound new conversations in LPT (descending uncached prefill work) order with
        #       deterministic tie-breaker (orig_idx, req_item.id).
        # Per-rank arrival order is preserved for each rank's assigned list after LPT placement.
        use_wb_order = bool(self._work_balance_enabled and (by_tokens or use_matches))
        if use_wb_order and len(remaining_unscheduled) > 1:
            returning_items: list[tuple[int, "RequestQueueItem"]] = []
            unbound_items: list[tuple[int, "RequestQueueItem"]] = []
            for orig_idx, req_item in enumerate(remaining_unscheduled):
                conv_id = self._conversation_id(req_item)
                if conv_id is not None and conv_id in self._conv_to_rank:
                    returning_items.append((orig_idx, req_item))
                else:
                    unbound_items.append((orig_idx, req_item))
            unbound_items.sort(
                key=lambda pair: (
                    -self._estimated_unbound_work(pair[1], use_matches),
                    pair[0],
                    pair[1].id,
                )
            )
            ordered_work = returning_items + unbound_items
        else:
            ordered_work = list(enumerate(remaining_unscheduled))

        per_rank_assigned: Dict[int, List[Tuple[int, "RequestQueueItem"]]] = {
            r: [] for r in range(tp_size)
        }
        has_kv_utils = any(u is not None for u in rank_kv_utils)
        kv_utils_arg = rank_kv_utils if has_kv_utils else None

        for orig_idx, req_item in ordered_work:
            conv_id = self._conversation_id(req_item)
            rank: Optional[int] = None
            home_rank = None if conv_id is None else self._conv_to_rank.get(conv_id)
            avoid = self._route_avoid.get(req_item.id, ())

            if conv_id is not None and home_rank is not None:
                if (
                    all_ranks_num_active_requests[home_rank] < max_num_active_requests
                    and home_rank not in avoid
                ):
                    rank = home_rank
                    self._record_target_rank(conv_id, home_rank)  # LRU touch
                # else: home rank saturated -> overflow WITHOUT rebinding.

            if rank is None:
                counts = all_ranks_num_active_requests
                if avoid:
                    counts = [
                        max(n, max_num_active_requests) if r in avoid else n
                        for r, n in enumerate(counts)
                    ]
                if home_rank is None and use_matches:
                    rank = self._prefix_rank(
                        req_item,
                        counts,
                        token_load,
                        max_num_active_requests,
                        avoid,
                        rank_kv_utils=kv_utils_arg,
                    )
                if rank is None:
                    if self._work_balance_enabled:
                        rank = self._pick_rank_work_balanced(
                            counts,
                            token_load,
                            expected_num_active_requests,
                            rank_kv_utils=kv_utils_arg,
                        )
                    else:
                        rank = self._pick_rank(counts, token_load, expected_num_active_requests)
                if conv_id is not None and home_rank is None:
                    self._record_target_rank(conv_id, rank)

            self._publish_uncached_prefill_estimate(req_item, rank, home_rank)
            self._update_conv_kv_footprint(req_item, rank, home_rank, tp_size)
            per_rank_assigned[rank].append((orig_idx, req_item))
            all_ranks_num_active_requests[rank] += 1
            if by_tokens or use_matches:
                token_load[rank] += placement_tokens(req_item, rank)

        for r in range(tp_size):
            items_for_rank = per_rank_assigned[r]
            if use_wb_order and len(items_for_rank) > 1:
                # Preserve original queue arrival order within each rank for FIFO fairness.
                items_for_rank.sort(key=lambda pair: pair[0])
            all_ranks_new_requests[r].extend(item for _, item in items_for_rank)

        expected_num_active_requests = max(
            expected_num_active_requests, max(all_ranks_num_active_requests, default=0)
        )

        logger.debug(
            f"[adp_router][sm103_conv_prefix] new_reqs_per_rank="
            f"{[len(all_ranks_new_requests[r]) for r in range(tp_size)]} "
            f"tracked_convs={len(self._conv_to_rank)} "
            f"work_balance={self._work_balance_enabled}"
        )

        return all_ranks_new_requests, expected_num_active_requests


__all__ = [
    "SM103_ADP_DEFAULT_KV_FOOTPRINT_CAP_TOKENS",
    "SM103_ADP_DEFAULT_KV_FOOTPRINT_WEIGHT",
    "SM103_ADP_DEFAULT_KV_FOOTPRINT_WINDOW",
    "SM103_ADP_DEFAULT_KV_UTIL_THRESHOLD",
    "SM103_ADP_DEFAULT_KV_UTIL_WEIGHT_TOKENS",
    "SM103_PREFIX_ROUTER_MIN_MATCH_TOKENS",
    "Sm103ConversationPrefixADPRouter",
    "sm103_adp_work_balance_enabled",
    "sm103_prefix_adp_router_auto_enabled",
    "sm103_prefix_adp_router_enabled",
]
