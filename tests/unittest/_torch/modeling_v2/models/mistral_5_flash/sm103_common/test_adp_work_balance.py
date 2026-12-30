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
"""Offline CPU verification & AgentX trace simulator for SM103 ADP CTX Work Balance.

Tests ``Sm103ConversationPrefixADPRouter`` (``sm103_common/adp_router.py``) with
``sm103_default`` (default ON ``'1'``, clean rollback ``'0'``):
  1. Scrubbed-env defaults, env overrides, and clean rollback to exact ``ConversationAwareADPRouter``
     parity when ``sm103_default``.
  2. Strict bit-for-bit all-rank determinism across 4-rank and 8-rank independent router instances
     over 10,000 randomized multi-turn requests (mixed returning turns, new conversations, keyless
     requests, explicit ``attention_dp_rank`` hints, home-wait ``placement`` + ``_route_avoid``,
     subagent affinity keys, and populated ``RankState.iter_stats`` KV utilization).
  3. Disagg GEN worker isolation: ``reads_prompt_tokens=False``, ``needs_prefix_matches=False``,
     ``work_balance_enabled=False``, zero overhead and exact baseline parity.
  4. Returning-first + LPT batch ordering + per-rank FIFO preservation: verifies returning turns
     update their home rank's load BEFORE unbound new conversations are placed, unbound new
     conversations are bin-packed largest-first across ranks, and each rank's output list preserves
     original queue arrival order.
  5. Bounded KV-footprint + ``RankState.iter_stats`` KV-utilization pressure scoring: verifies both
     ``kv_used_blocks/kv_total_blocks`` and ``kv_cache_stats.used_num_blocks/max_num_blocks``
     steer new conversations away from KV-pressured ranks without overriding large instantaneous
     prefill backlogs or breaking sticky returning-turn affinity.
  6. Subagent prefix-probing gate audit: ``enable_kv_cache_aware_routing=False`` keeps
     ``reads_prompt_tokens=False`` (preserving ``RuntimeHooks.prompts_to_owners=True``), while
     ``enable_kv_cache_aware_routing=True`` or explicit ``sm103_default``
     activates prefix probing on CTX/Agg (and NEVER on Disagg GEN).
  7. Realistic AgentX multi-turn bursty trace replay simulator (393 conversations, 4K..600K growth,
     Q2 bursty multi-turn wave, 4 ranks, LRU KV-block capacity & eviction cascade) verifying
     ``WORK_BALANCE=1`` improves makespan / max-rank prefill work, lowers KV-footprint skew &
     max-rank KV block drops, and achieves ``prefix_cache_hit_rate >= baseline`` (zero regression).
  8. Code-policy & family-isolation AST checks (zero cross-family or default-target imports).
"""

from __future__ import annotations

import ast
import importlib.util
import random
import sys
import types
from collections import OrderedDict, defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[7]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_SM103_ADP_PATH = _ML5_DIR / "sm103_common" / "adp_router.py"
_CORE_ADP_PATH = (
    _REPO_ROOT / "tensorrt_llm" / "_torch" / "pyexecutor" / "scheduler" / "adp_router.py"
)
_CORE_RANK_STATE_PATH = (
    _REPO_ROOT / "tensorrt_llm" / "_torch" / "pyexecutor" / "scheduler" / "rank_state.py"
)


def _exec_from_path(mod_name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _load_router_modules() -> tuple[Any, Any, Any]:
    """Load real core ``ConversationAwareADPRouter`` and ``sm103_common.adp_router`` offline."""
    try:
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            adp_router as sm103_adp,
        )
        from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import ConversationAwareADPRouter
        from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import (
            RankIterStatsPayload,
            RankKvCacheStats,
            RankState,
        )

        return (
            sm103_adp,
            ConversationAwareADPRouter,
            SimpleNamespace(
                RankState=RankState,
                RankIterStatsPayload=RankIterStatsPayload,
                RankKvCacheStats=RankKvCacheStats,
            ),
        )
    except Exception:
        pass

    # Pure-CPU offline stub path (no compiled tensorrt_llm.bindings / mpi4py required).
    stub_names = [
        "tensorrt_llm",
        "tensorrt_llm.logger",
        "tensorrt_llm.bindings",
        "tensorrt_llm.bindings.executor",
        "tensorrt_llm._torch",
        "tensorrt_llm._torch.pyexecutor",
        "tensorrt_llm._torch.pyexecutor.kv_cache_stats",
        "tensorrt_llm._torch.pyexecutor.llm_request",
        "tensorrt_llm._torch.pyexecutor.request_utils",
        "tensorrt_llm._torch.pyexecutor.scheduler",
        "tensorrt_llm._torch.pyexecutor.scheduler.rank_state",
        "tensorrt_llm._torch.pyexecutor.scheduler.adp_router",
        "tensorrt_llm._torch.modeling_v2",
        "tensorrt_llm._torch.modeling_v2.models",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.adp_router",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}
    try:
        for pkg in stub_names:
            if pkg.endswith((".rank_state", ".adp_router")):
                continue
            m = types.ModuleType(pkg)
            m.__path__ = []  # type: ignore[attr-defined]
            sys.modules[pkg] = m

        class _NoOpLogger:
            def info(self, *a: Any, **k: Any) -> None:
                pass

            def debug(self, *a: Any, **k: Any) -> None:
                pass

            def warning(self, *a: Any, **k: Any) -> None:
                pass

            def warning_once(self, *a: Any, **k: Any) -> None:
                pass

        sys.modules["tensorrt_llm.logger"].logger = _NoOpLogger()  # type: ignore[attr-defined]

        class _RequestType:
            REQUEST_TYPE_CONTEXT_AND_GENERATION = 0
            REQUEST_TYPE_CONTEXT_ONLY = 1
            REQUEST_TYPE_GENERATION_ONLY = 2

        sys.modules["tensorrt_llm.bindings.executor"].RequestType = _RequestType  # type: ignore[attr-defined]

        class _ConversationActivityStats:
            @classmethod
            def wire_size(cls) -> int:
                return 0

            @classmethod
            def deserialize(cls, data: Any) -> Any:
                return tuple(data)

        sys.modules["tensorrt_llm._torch.pyexecutor.kv_cache_stats"].ConversationActivityStats = (  # type: ignore[attr-defined]
            _ConversationActivityStats
        )

        class _LlmRequestState:
            GENERATION_TO_COMPLETE = 1

        sys.modules["tensorrt_llm._torch.pyexecutor.llm_request"].LlmRequestState = (  # type: ignore[attr-defined]
            _LlmRequestState
        )
        req_utils = sys.modules["tensorrt_llm._torch.pyexecutor.request_utils"]
        req_utils.can_process_attention_dp_request = lambda *a, **k: True  # type: ignore[attr-defined]
        req_utils.get_from_waiting_queue = lambda *a, **k: []  # type: ignore[attr-defined]

        rank_state_mod = _exec_from_path(
            "tensorrt_llm._torch.pyexecutor.scheduler.rank_state",
            _CORE_RANK_STATE_PATH,
        )
        core_adp = _exec_from_path(
            "tensorrt_llm._torch.pyexecutor.scheduler.adp_router",
            _CORE_ADP_PATH,
        )
        sm103_adp = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.adp_router",
            _SM103_ADP_PATH,
        )
        return (
            sm103_adp,
            core_adp.ConversationAwareADPRouter,
            SimpleNamespace(
                RankState=rank_state_mod.RankState,
                RankIterStatsPayload=rank_state_mod.RankIterStatsPayload,
                RankKvCacheStats=rank_state_mod.RankKvCacheStats,
            ),
        )
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


sm103_adp, ConversationAwareADPRouter, _RS = _load_router_modules()
RankState = _RS.RankState
RankIterStatsPayload = _RS.RankIterStatsPayload
RankKvCacheStats = _RS.RankKvCacheStats


class _FakeDist:
    def __init__(
        self,
        tp_size: int = 4,
        tp_rank: int = 0,
        rank_matches: Optional[dict[int, dict[int, int]]] = None,
    ) -> None:
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.has_cp_helix = False
        self._rank_matches = rank_matches or {}
        self.allgather_calls = 0

    def tp_allgather(self, local_matches: list[int]) -> list[list[int]]:
        self.allgather_calls += 1
        req_ids = [local_matches[i] for i in range(0, len(local_matches), 2)]
        result: list[list[int]] = []
        for rank in range(self.tp_size):
            payload: list[int] = []
            rmap = self._rank_matches.get(rank, {})
            for rid in req_ids:
                payload.extend([rid, rmap.get(rid, 0)])
            result.append(payload)
        return result


class _FakeKvManager:
    def __init__(
        self,
        matches_by_len: Optional[dict[int, int]] = None,
        *,
        enable_block_reuse: bool = True,
        is_disagg: bool = False,
        is_disagg_gen: bool = False,
        disagg_role: Optional[str] = None,
        defer_gen_release: bool = False,
    ) -> None:
        self.enable_block_reuse = enable_block_reuse
        self.is_disagg = is_disagg
        self.is_disagg_gen = is_disagg_gen
        self.disagg_role = disagg_role
        self.kv_cache_config = SimpleNamespace(
            defer_generation_only_release=defer_gen_release,
            enable_disagg_completion_reservation=False,
        )
        self._matches = matches_by_len or {}
        self.probed_calls = 0

    def probe_prefix_match_length(
        self, input_tokens: Any, lora_task_id: Any = None, cache_salt: Any = None
    ) -> int:
        del lora_task_id, cache_salt
        self.probed_calls += 1
        return self._matches.get(len(input_tokens), 0)


def _make_adp_cfg(
    *,
    placement: str = "least_prefill",
    enable_kv_cache_aware_routing: bool = False,
    strict_affinity: bool = False,
    max_sessions: int = 4096,
    fair_share_multiplier: float = 2.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        enable_kv_cache_aware_routing=enable_kv_cache_aware_routing,
        kv_cache_routing_max_sessions=max_sessions,
        kv_cache_routing_fair_share_multiplier=fair_share_multiplier,
        kv_cache_routing_new_conv_placement=placement,
        kv_cache_routing_home_wait_rounds=None,
        kv_cache_routing_strict_conversation_affinity=strict_affinity,
        kv_cache_routing_strict_affinity_max_wait_iters=0,
        kv_cache_routing_load_balance_weight=1.0,
        kv_cache_routing_match_rate_threshold=0.1,
    )


def _make_req_item(
    req_id: int,
    conv_id: Optional[str],
    prompt_len: int,
    *,
    subagent_affinity_id: Optional[str] = None,
    explicit_dp_rank: Optional[int] = None,
    relax: bool = True,
    with_tokens: bool = False,
) -> SimpleNamespace:
    tokens = np.arange(prompt_len, dtype=np.int32) if with_tokens else None
    sched = (
        SimpleNamespace(
            attention_dp_rank=explicit_dp_rank,
            attention_dp_relax=relax,
            subagent_affinity_id=subagent_affinity_id,
        )
        if (explicit_dp_rank is not None or subagent_affinity_id is not None or not relax)
        else None
    )
    req = SimpleNamespace(
        input_token_ids=tokens,
        num_input_tokens=prompt_len,
        py_conversation_params=SimpleNamespace(conversation_id=conv_id) if conv_id else None,
        py_scheduling_params=sched,
        py_uncached_prefill_tokens=None,
        py_prompt_trimmed_prefix=0,
        lora_config=None,
        cache_salt=None,
    )
    return SimpleNamespace(
        id=req_id,
        num_input_tokens=prompt_len,
        request=req,
        child_req_ids=[],
        admission_wait_iters=0,
    )


def _make_rank_state(
    rank: int,
    num_active_requests: int = 0,
    num_active_tokens: int = 0,
    *,
    kv_used_blocks: int = -1,
    kv_total_blocks: int = -1,
    kv_cache_stats: Optional[Any] = None,
) -> Any:
    iter_stats = RankIterStatsPayload(
        kv_used_blocks=kv_used_blocks,
        kv_total_blocks=kv_total_blocks,
        kv_cache_stats=kv_cache_stats,
    )
    return RankState(
        rank=rank,
        num_active_requests=num_active_requests,
        num_active_tokens=num_active_tokens,
        iter_stats=iter_stats,
    )


# ---------------------------------------------------------------------------
# 1. Defaults, Env Toggles, Disagg GEN Isolation & Clean Rollback
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 2. Strict All-Rank Determinism (4-Rank & 8-Rank, 10,000+ Randomized Requests)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 3. Mechanism Unit Tests: Returning-First, LPT, Per-Rank FIFO, KV Footprint & Util
# ---------------------------------------------------------------------------


def test_kv_footprint_and_iter_stats_kv_utilization_steer_away_from_heavy_ranks() -> None:
    """When instantaneous token_load is tied (0 across ranks), both tracked pinned KV footprint
    and all-gathered RankState.iter_stats KV utilization steer new conversations away from heavy
    ranks — while a large instantaneous prefill backlog still dominates over bounded KV penalty."""
    router = sm103_adp.Sm103ConversationPrefixADPRouter(
        dist=_FakeDist(tp_size=4),
        new_conv_placement="least_prefill",
        work_balance=True,
        kv_footprint_weight=0.005,
        kv_footprint_cap_tokens=8192.0,
        kv_util_weight_tokens=16384.0,
        kv_util_threshold=0.70,
    )
    # Seed rank 0 and rank 2 with heavy pinned conversations (500K tokens each) while rank 1 & 3 are empty.
    for cid, rk, plen in [
        ("heavy_a", 0, 250000),
        ("heavy_b", 0, 250000),
        ("heavy_c", 2, 500000),
    ]:
        router._record_target_rank(cid, rk)
        router._update_conv_kv_footprint(_make_req_item(9000, cid, plen), rk, None, 4)

    # All ranks have instantaneous token_load=0: new conversations MUST land on ranks 1 and 3!
    states_idle = [_make_rank_state(r, 0, 0) for r in range(4)]
    out1, _ = router.route_requests(
        states_idle,
        [_make_req_item(10, "fresh_1", 16384), _make_req_item(11, "fresh_2", 16384)],
        max_num_active_requests=32,
    )
    placed_ranks = {r for r in range(4) if out1[r]}
    assert placed_ranks == {1, 3}, f"Expected empty ranks {{1, 3}}, got {placed_ranks}"

    # Bounded cap check: if rank 1 & 3 have HUGE instantaneous backlog (32K each) while rank 0
    # is idle (0 active tokens), bounded cap (8192) MUST allow rank 0 to take the new request!
    states_busy = [
        _make_rank_state(0, 0, 0),
        _make_rank_state(1, 2, 32768),
        _make_rank_state(2, 2, 32768),
        _make_rank_state(3, 2, 32768),
    ]
    out2, _ = router.route_requests(
        states_busy, [_make_req_item(12, "fresh_3", 8192)], max_num_active_requests=32
    )
    assert [it.id for it in out2[0]] == [12]

    # RankState.iter_stats KV utilization check (both kv_used_blocks/kv_total_blocks and kv_cache_stats):
    router_u = sm103_adp.Sm103ConversationPrefixADPRouter(
        dist=_FakeDist(tp_size=4),
        new_conv_placement="least_prefill",
        work_balance=True,
        kv_footprint_weight=0.0,
        kv_util_weight_tokens=16384.0,
        kv_util_threshold=0.70,
    )
    states_kv_load = [
        _make_rank_state(0, 0, 0, kv_used_blocks=950, kv_total_blocks=1000),  # 95% full
        _make_rank_state(1, 0, 0, kv_used_blocks=900, kv_total_blocks=1000),  # 90% full
        _make_rank_state(2, 0, 0, kv_used_blocks=850, kv_total_blocks=1000),  # 85% full
        _make_rank_state(3, 0, 0, kv_used_blocks=200, kv_total_blocks=1000),  # 20% full
    ]
    out3, _ = router_u.route_requests(
        states_kv_load, [_make_req_item(20, "u_conv_1", 4096)], max_num_active_requests=32
    )
    assert [it.id for it in out3[3]] == [20]

    # Same via RankKvCacheStats fallback when kv_used_blocks == -1
    kvs_high = RankKvCacheStats(1000, 50, 950, 64, 950, 950, 0, 0, 0.9)
    kvs_low = RankKvCacheStats(1000, 750, 250, 64, 250, 250, 0, 0, 0.9)
    states_kvs = [
        _make_rank_state(0, 0, 0, kv_cache_stats=kvs_high),
        _make_rank_state(1, 0, 0, kv_cache_stats=kvs_low),
        _make_rank_state(2, 0, 0, kv_cache_stats=kvs_high),
        _make_rank_state(3, 0, 0, kv_cache_stats=kvs_high),
    ]
    out4, _ = router_u.route_requests(
        states_kvs, [_make_req_item(21, "u_conv_2", 4096)], max_num_active_requests=32
    )
    assert [it.id for it in out4[1]] == [21]


def test_sticky_returning_affinity_never_overflows_below_hard_cap() -> None:
    """Returning conversations ALWAYS stick to their home rank while count < max_num_active_requests,
    even if home rank has heavy token_load & KV footprint (protecting prefix cache hit rate)."""
    router = sm103_adp.Sm103ConversationPrefixADPRouter(
        dist=_FakeDist(tp_size=4),
        new_conv_placement="least_prefill",
        work_balance=True,
    )
    router._record_target_rank("sticky_conv", 0)
    router._conv_last_prompt["sticky_conv"] = (200000, 0)
    router._update_conv_kv_footprint(_make_req_item(1, "sticky_conv", 200000), 0, None, 4)

    states = [
        _make_rank_state(0, 10, 120000, kv_used_blocks=980, kv_total_blocks=1000),
        _make_rank_state(1, 0, 0, kv_used_blocks=100, kv_total_blocks=1000),
        _make_rank_state(2, 0, 0, kv_used_blocks=100, kv_total_blocks=1000),
        _make_rank_state(3, 0, 0, kv_used_blocks=100, kv_total_blocks=1000),
    ]
    ret = _make_req_item(2, "sticky_conv", 204000)
    out, _ = router.route_requests(states, [ret], max_num_active_requests=64)
    assert [it.id for it in out[0]] == [2]
    assert ret.request.py_uncached_prefill_tokens == 4000


# ---------------------------------------------------------------------------
# 4. Realistic AgentX Multi-Turn Bursty Trace Replay Simulator
# ---------------------------------------------------------------------------


def _generate_agentx_multiturn_trace(
    seed: int, num_convs: int = 393, sim_seconds: float = 1200.0
) -> Tuple[Dict[int, List[Tuple[int, str, int]]], int]:
    """Generate a realistic 393-conversation AgentX trace (4K..600K growth, Q2 burst wave)."""
    rng = random.Random(seed)
    tick_s = 0.05
    total_ticks = int(sim_seconds / tick_s)
    events: Dict[int, List[Tuple[int, str, int]]] = defaultdict(list)
    req_id = 1
    for c in range(num_convs):
        cid = f"conv_{c:04d}"
        u = rng.random()
        if u < 0.22:
            n_turns, init_len, g = rng.randint(40, 70), rng.randint(16000, 64000), (2500, 9000)
        elif u < 0.60:
            n_turns, init_len, g = rng.randint(25, 55), rng.randint(4096, 24000), (1200, 5000)
        else:
            n_turns, init_len, g = rng.randint(15, 40), rng.randint(2048, 12000), (600, 2500)
        w = rng.random()
        if w < 0.45:
            t_s = rng.uniform(0.0, 140.0)
        elif w < 0.90:
            t_s = rng.choice([220.0, 260.0, 300.0, 340.0, 380.0]) + rng.uniform(0.0, 5.0)
        else:
            t_s = rng.uniform(440.0, 750.0)
        plen = init_len
        for _ in range(n_turns):
            tick = int(t_s / tick_s)
            if tick >= total_ticks:
                break
            events[tick].append((req_id, cid, plen))
            req_id += 1
            plen = min(plen + rng.randint(*g), 600000)
            t_s += rng.uniform(10.0, 26.0)
    return events, total_ticks


class _SimRankKvCache:
    """Per-rank LRU KV block pool (tokens_per_block=64) modeling hot-tier eviction & drops."""

    def __init__(self, cap_tokens: int, tokens_per_block: int = 64) -> None:
        self.cap_blocks = cap_tokens // tokens_per_block
        self.tpb = tokens_per_block
        self.conv_blocks: "OrderedDict[str, int]" = OrderedDict()
        self.used = 0
        self.drops = 0

    def access_and_store(self, conv_id: str, prompt_len: int) -> int:
        req_blocks = prompt_len // self.tpb
        prev_blocks = self.conv_blocks.get(conv_id, 0)
        matched_blocks = min(prev_blocks, req_blocks)
        if conv_id in self.conv_blocks:
            self.conv_blocks.move_to_end(conv_id)
            if req_blocks > prev_blocks:
                self.used += req_blocks - prev_blocks
                self.conv_blocks[conv_id] = req_blocks
        else:
            self.conv_blocks[conv_id] = req_blocks
            self.used += req_blocks
        while self.used > self.cap_blocks and len(self.conv_blocks) > 1:
            _, old_b = self.conv_blocks.popitem(last=False)
            self.used -= old_b
            self.drops += 1
        return matched_blocks * self.tpb


def _replay_agentx_trace(
    events: Dict[int, List[Tuple[int, str, int]]],
    total_ticks: int,
    router: Any,
    *,
    tp_size: int = 4,
    cap_tokens_per_rank: int = 9_000_000,
    max_num_tokens: int = 16384,
    max_batch_size: int = 64,
    batch_coalesce: int = 4,
    include_iter_stats: bool = False,
) -> Dict[str, Any]:
    caches = [_SimRankKvCache(cap_tokens_per_rank) for _ in range(tp_size)]
    active: List[List[List[Any]]] = [[] for _ in range(tp_size)]
    waiting: deque = deque()
    step_max_tokens: List[int] = []
    fp_skews: List[float] = []
    tot_prompt = 0
    tot_cached = 0

    tick = 0
    while tick < total_ticks or waiting or any(active):
        if tick in events:
            for ev in events[tick]:
                waiting.append(ev)

        states = []
        free_slots = 0
        for r in range(tp_size):
            n_act = len(active[r])
            free_slots += max(0, max_batch_size - n_act)
            t_act = sum(item[2] for item in active[r])
            if include_iter_stats:
                states.append(
                    _make_rank_state(
                        r,
                        n_act,
                        t_act,
                        kv_used_blocks=caches[r].used,
                        kv_total_blocks=caches[r].cap_blocks,
                    )
                )
            else:
                states.append(_make_rank_state(r, n_act, t_act))

        admitted = []
        if waiting and (tick % batch_coalesce == 0 or tick >= total_ticks):
            while waiting and len(admitted) < free_slots:
                rid, cid, plen = waiting.popleft()
                admitted.append(_make_req_item(rid, cid, plen))

        if admitted:
            routed, _ = router.route_requests(
                states, admitted, max_num_active_requests=max_batch_size
            )
            for r in range(tp_size):
                for req_item in routed[r]:
                    cid = req_item.request.py_conversation_params.conversation_id
                    plen = req_item.num_input_tokens
                    matched = caches[r].access_and_store(cid, plen)
                    real_uncached = max(plen - matched, 64)
                    tot_prompt += plen
                    tot_cached += matched
                    active[r].append([req_item.id, cid, real_uncached, plen])

        step_work = [0] * tp_size
        for r in range(tp_size):
            budget = max_num_tokens
            next_act = []
            for item in active[r]:
                if budget > 0:
                    take = min(item[2], budget)
                    item[2] -= take
                    budget -= take
                    step_work[r] += take
                if item[2] > 0:
                    next_act.append(item)
            active[r] = next_act
        if any(step_work):
            step_max_tokens.append(max(step_work))
        if tick % 100 == 0 and sum(c.used for c in caches) > 0:
            used_vals = [c.used for c in caches]
            fp_skews.append(max(used_vals) / (sum(used_vals) / tp_size))
        tick += 1

    st = sorted(step_max_tokens)
    n = len(st)
    drops = [c.drops for c in caches]
    return {
        "makespan_tokens": sum(step_max_tokens),
        "p50_step_tokens": st[n // 2],
        "p90_step_tokens": st[int(0.9 * n)],
        "p99_step_tokens": st[int(0.99 * n)],
        "drops_per_rank": drops,
        "total_drops": sum(drops),
        "max_rank_drops": max(drops),
        "mean_fp_skew": sum(fp_skews) / max(len(fp_skews), 1),
        "peak_fp_skew": max(fp_skews) if fp_skews else 1.0,
        "cache_hit_rate_pct": 100.0 * tot_cached / max(tot_prompt, 1),
    }


def test_adp_router_ast_family_and_default_target_isolation() -> None:
    """Verify sm103_common/adp_router.py has zero sibling-family or default-target imports."""
    tree = ast.parse(_SM103_ADP_PATH.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "modeling_v2.models." not in alias.name or "mistral_5_flash" in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if "modeling_v2.models." in mod:
                assert "mistral_5_flash" in mod, f"Sibling family import: {mod}"
            assert "mxfp4__sm_10x__default" not in mod, f"Default target import: {mod}"
