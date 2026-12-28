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
"""CPU-only unit tests for the opt-in ContextChunkCostPolicy and QuadraticKvCostBudget."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _torch.pyexecutor.kv_cache.test_kv_cache_v2_scheduler import (
    ids,
    make_ctx_request,
    make_gen_request,
    make_kv_cache_manager,
    make_scheduler,
)

from tensorrt_llm._torch.pyexecutor import _util as util_module
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.runtime_hooks import (
    ContextChunkCostPass,
    ContextChunkCostPolicy,
    QuadraticKvCostBudget,
    RuntimeHooks,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
    BudgetTracker,
    KVCacheV2Scheduler,
    ScheduleAction,
)
from tensorrt_llm.llmapi.llm_args import (
    CacheTransceiverConfig,
    CapacitySchedulerPolicy,
    ContextChunkingPolicy,
    ContextSchedulingPolicy,
    KvCacheConnectorAdmissionConfig,
    SchedulerConfig,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

KV_CAP = 24100.0
KV_REF = 208618.0
DEFAULT_POLICY = QuadraticKvCostBudget(KV_CAP, KV_REF)


def _make_ctx_req(
    req_id: int,
    *,
    c_cur: int,
    remaining: int,
    is_first: bool = True,
    uncached_estimate: int | None = None,
) -> Mock:
    req = make_ctx_request(
        req_id,
        context_remaining_length=remaining,
        prompt_len=c_cur + remaining,
        is_first_context_chunk=is_first,
    )
    req.context_current_position = c_cur
    req.is_context_only_request = True
    req.py_uncached_prefill_tokens = remaining if uncached_estimate is None else uncached_estimate
    req.py_uncached_prefill_probed = False
    return req


def _make_sched(
    mgr: Mock,
    *,
    max_num_tokens: int = 16384,
    chunk_policy: ContextChunkingPolicy = ContextChunkingPolicy.EQUAL_PROGRESS,
    chunk_unit_size: int = 32,
    context_chunk_cost_policy: ContextChunkCostPolicy | None = DEFAULT_POLICY,
    context_scheduling_policy: ContextSchedulingPolicy = ContextSchedulingPolicy.FCFS,
    context_starvation_iterations: int | None = None,
    **kwargs,
) -> KVCacheV2Scheduler:
    sched = make_scheduler(
        mgr,
        max_batch_size=64,
        max_num_tokens=max_num_tokens,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        ctx_chunk_config=(chunk_policy, chunk_unit_size) if chunk_unit_size > 0 else None,
        context_scheduling_policy=context_scheduling_policy,
        context_starvation_iterations=context_starvation_iterations,
        context_chunk_cost_policy=context_chunk_cost_policy,
        **kwargs,
    )
    assert isinstance(sched, KVCacheV2Scheduler)
    return sched


@pytest.mark.parametrize("is_disagg", [False, True], ids=["agg", "disagg"])
def test_runtime_hooks_default_and_disagg_wiring(monkeypatch, is_disagg: bool) -> None:
    """Default RuntimeHooks leaves the policy off, and only disagg workers forward it."""
    assert RuntimeHooks().context_chunk_cost_policy is None

    captured: dict[str, object] = {}

    class _FakeScheduler:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    kv_mgr = object.__new__(KVCacheManagerV2)
    kv_mgr.enable_block_reuse = False
    kv_mgr.enable_joint_kv_cache_reuse = False
    monkeypatch.setattr(util_module, "set_low_latency_dispatch", lambda enabled: None)
    monkeypatch.setattr(util_module, "KVCacheV2Scheduler", _FakeScheduler)
    monkeypatch.setattr(
        util_module,
        "create_kv_cache_transceiver",
        Mock(return_value=object() if is_disagg else None),
    )
    engine = SimpleNamespace(
        mm_encoder_item_scheduling_enabled=False,
        model=SimpleNamespace(
            runtime_hooks=RuntimeHooks(context_chunk_cost_policy=DEFAULT_POLICY),
            model_config=SimpleNamespace(
                pretrained_config=SimpleNamespace(model_type="llama"), is_encoder_decoder=False
            ),
        ),
    )
    llm_args = SimpleNamespace(
        extra_resource_managers={},
        env_overrides={},
        cache_transceiver_config=None,
    )
    util_module.create_py_executor_resources(
        dist=SimpleNamespace(),
        resources={ResourceManagerType.KV_CACHE_MANAGER: kv_mgr},
        mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
        llm_args=llm_args,
        ctx_chunk_config=(ContextChunkingPolicy.EQUAL_PROGRESS, 32),
        model_engine=engine,
        max_batch_size=4,
        max_num_tokens=16384,
        max_num_sequences=4,
        scheduler_config=SchedulerConfig(use_python_scheduler=True),
        cache_transceiver_config=CacheTransceiverConfig(backend="NIXL") if is_disagg else None,
    )
    expected = DEFAULT_POLICY if is_disagg else None
    assert captured["context_chunk_cost_policy"] == expected


@pytest.mark.parametrize(
    ("max_effective_tokens", "kv_ref_tokens", "min_first_chunk_tokens"),
    [
        (0.0, KV_REF, 1024),
        (-1.0, KV_REF, 1024),
        (float("inf"), KV_REF, 1024),
        (float("nan"), KV_REF, 1024),
        (KV_CAP, 0.0, 1024),
        (KV_CAP, -10.0, 1024),
        (KV_CAP, float("inf"), 1024),
        (KV_CAP, KV_REF, -1),
    ],
)
def test_quadratic_kv_cost_budget_rejects_invalid_params(
    max_effective_tokens: float, kv_ref_tokens: float, min_first_chunk_tokens: int
) -> None:
    with pytest.raises(ValueError):
        QuadraticKvCostBudget(
            max_effective_tokens=max_effective_tokens,
            kv_ref_tokens=kv_ref_tokens,
            min_first_chunk_tokens=min_first_chunk_tokens,
        )


@pytest.mark.parametrize(
    ("c_cur", "expected_min_u", "expected_max_u"),
    [
        (0, 16384, 24100),
        (100_000, 15880, 15884),
        (450_000, 7587, 7591),
        (1_048_576, 3990, 3994),
    ],
)
def test_quadratic_kv_cost_pass_root_and_budget_tracker_hold_release(
    c_cur: int, expected_min_u: int, expected_max_u: int
) -> None:
    cost_pass = DEFAULT_POLICY.begin_pass(16384)
    budget = BudgetTracker(16384, 64, ctx_cost=cost_pass)
    probe_req = SimpleNamespace(context_current_position=c_cur)

    u = cost_pass.max_chunk_tokens(probe_req)
    assert expected_min_u <= u <= expected_max_u
    assert u * (1.0 + (c_cur + 0.5 * u) / KV_REF) <= KV_CAP + 1e-6
    assert (u + 1) * (1.0 + (c_cur + 0.5 * (u + 1)) / KV_REF) > KV_CAP

    budget.hold(4096, 1)
    assert cost_pass.kv_cost_held == pytest.approx(KV_CAP * 0.25)
    assert cost_pass.remaining_kv_cost == pytest.approx(KV_CAP * 0.75)
    budget.release(4096, 1)
    assert cost_pass.kv_cost_held == pytest.approx(0.0)
    assert cost_pass.remaining_kv_cost == pytest.approx(KV_CAP)

    # Unbounded max_num_tokens skips proportional holds without error.
    unbounded_pass = DEFAULT_POLICY.begin_pass(None)
    unbounded_pass.hold(4096)
    assert unbounded_pass.kv_cost_held == 0.0
    assert unbounded_pass.max_chunk_tokens(probe_req) == u


def test_scheduler_cold_unclamped_high_c_clamped_and_multi_req_packing() -> None:
    mgr = make_kv_cache_manager(tokens_per_block=32)
    sched = _make_sched(mgr)

    cold_req = _make_ctx_req(1, c_cur=0, remaining=32768)
    out_cold = sched.schedule_request([cold_req], set())
    assert ids(out_cold.context_requests) == [1]
    assert cold_req.context_chunk_size == 16384

    high_c_req = _make_ctx_req(2, c_cur=450_000, remaining=16384)
    out_high = sched.schedule_request([high_c_req], set())
    assert ids(out_high.context_requests) == [2]
    assert high_c_req.context_chunk_size == 7584
    assert high_c_req.context_chunk_size % 32 == 0

    req_a = _make_ctx_req(3, c_cur=450_000, remaining=4000)
    req_b = _make_ctx_req(4, c_cur=0, remaining=16384)
    out_pack = sched.schedule_request([req_a, req_b], set())
    assert ids(out_pack.context_requests) == [3, 4]
    assert req_a.context_chunk_size == 4000
    assert req_b.context_chunk_size < 12384
    total_eff = sum(
        r.context_chunk_size
        * (1.0 + (r.context_current_position + 0.5 * r.context_chunk_size) / KV_REF)
        for r in (req_a, req_b)
    )
    assert total_eff <= KV_CAP + 1e-6


def test_starved_pass2_protected_by_proportional_kv_cost_hold() -> None:
    mgr = make_kv_cache_manager(tokens_per_block=32)
    sched = _make_sched(
        mgr,
        context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
        context_starvation_iterations=64,
    )
    sched._sched_iter = 100

    # Two starved high-C requests wait past the threshold and receive Pass-2 holds.
    starved_a = _make_ctx_req(10, c_cur=400_000, remaining=16384, uncached_estimate=16384)
    starved_a.py_ctx_sched_since_iter = 0
    starved_b = _make_ctx_req(11, c_cur=400_000, remaining=16384, uncached_estimate=16384)
    starved_b.py_ctx_sched_since_iter = 1
    # Short high-C requests in Pass 1 would spend the full cap without kv_cost_held.
    shorts = [
        _make_ctx_req(20 + i, c_cur=400_000, remaining=1024, uncached_estimate=1024)
        for i in range(12)
    ]
    for s in shorts:
        s.py_ctx_sched_since_iter = 99

    out = sched.schedule_request([starved_a, starved_b, *shorts], set())
    scheduled_ids = ids(out.context_requests)
    assert 10 in scheduled_ids
    assert 11 in scheduled_ids
    assert starved_a.context_chunk_size >= 2048
    assert starved_b.context_chunk_size >= 2048
    assert len(scheduled_ids) < 2 + len(shorts)


def test_min_floor_uses_ctx_requests_committed_not_num_requests() -> None:
    mgr = make_kv_cache_manager(tokens_per_block=32)
    sched = _make_sched(mgr)

    # A generation request sets num_requests to 1 while ctx_requests_committed stays 0.
    gen_req = make_gen_request(1)
    extreme_first = _make_ctx_req(2, c_cur=10_000_000, remaining=4096)
    extreme_second = _make_ctx_req(3, c_cur=10_000_000, remaining=4096)

    out = sched.schedule_request([gen_req, extreme_first, extreme_second], set())
    assert ids(out.generation_requests) == [1]
    assert ids(out.context_requests) == [2]
    assert extreme_first.context_chunk_size == 1024


def test_deferred_skipped_and_parked_requests_do_not_leak_kv_cost() -> None:
    # (a) exact_context_demotion DEFER leaks zero KV cost.
    def _prepare_demote(req, reuse_limit=None):
        mgr_demote.kv_cache_map[req.py_request_id]
        if req.py_request_id == 1:
            req.context_current_position = 450_000
            req.context_remaining_length = 12000
        return True

    mgr_demote = make_kv_cache_manager(
        tokens_per_block=32,
        prepare_context_fn=_prepare_demote,
        enable_block_reuse=True,
    )
    sched_demote = _make_sched(
        mgr_demote,
        context_demote_uncached_tokens=8000,
        context_demote_max_iters=0,
        exact_context_demotion=True,
    )
    demoted = _make_ctx_req(1, c_cur=0, remaining=512, uncached_estimate=512)
    follower = _make_ctx_req(2, c_cur=450_000, remaining=7584, uncached_estimate=7584)
    out_demote = sched_demote.schedule_request([demoted, follower], set())
    assert ids(out_demote.context_requests) == [2]
    assert follower.context_chunk_size == 7584

    # (b) A skipped allocation leaks zero KV cost, and trailing requests skip preparation
    # once remaining_kv_cost drops below chunk_unit_size.
    prepared_ids: list[int] = []

    def _prepare_track(req, reuse_limit=None):
        prepared_ids.append(req.py_request_id)
        return req.py_request_id != 10

    mgr_skip = make_kv_cache_manager(tokens_per_block=32, prepare_context_fn=_prepare_track)
    sched_skip = _make_sched(mgr_skip)
    r_skip = _make_ctx_req(10, c_cur=450_000, remaining=8192)
    r_full = _make_ctx_req(11, c_cur=450_000, remaining=16384)
    r_tail = _make_ctx_req(12, c_cur=450_000, remaining=4096)

    out_skip = sched_skip.schedule_request([r_skip, r_full, r_tail], set())
    assert ids(out_skip.context_requests) == [11]
    assert r_full.context_chunk_size == 7584
    assert prepared_ids == [10, 11]

    # (c) An uncharged connector park (0 tokens) charges no KV cost.
    mgr_park = make_kv_cache_manager(tokens_per_block=32)
    mgr_park.connector_admission_query_enabled.return_value = True
    mgr_park.cover_admission_offer.return_value = True
    mgr_park.query_connector_at_admission.side_effect = lambda req: req.py_request_id == 20
    sched_park = _make_sched(
        mgr_park,
        connector_admission=KvCacheConnectorAdmissionConfig(max_uncharged_parks=1),
    )
    r_parked = _make_ctx_req(20, c_cur=450_000, remaining=8192)
    r_after = _make_ctx_req(21, c_cur=450_000, remaining=16384)
    out_park = sched_park.schedule_request([r_parked, r_after], set())
    assert ids(out_park.context_requests) == [20, 21]
    assert r_after.context_chunk_size == 7584


def test_pregrown_force_chunk_destination_and_disabled_policy_bypass() -> None:
    # (a) Pregrown SWA chunk replays its exact pregrown length without cost-policy clamp.
    mgr = make_kv_cache_manager(tokens_per_block=32)
    sched = _make_sched(mgr)
    sched._swa_scratch_reuse = True
    pregrown_req = _make_ctx_req(1, c_cur=500_000, remaining=16384)
    mgr.kv_cache_map[1].capacity = 500_000 + 8192
    action, cost, _ = sched._try_schedule_context_chunked(
        pregrown_req,
        BudgetTracker(16384, 64, ctx_cost=DEFAULT_POLICY.begin_pass(16384)),
        preempt_for_pages=lambda _r: False,
    )
    assert action is ScheduleAction.SCHEDULED
    assert cost == 8192
    assert pregrown_req.context_chunk_size == 8192

    # (b) FORCE_CHUNK bypasses the cost policy.
    mgr_fc = make_kv_cache_manager(tokens_per_block=32)
    sched_fc = _make_sched(mgr_fc, chunk_policy=ContextChunkingPolicy.FORCE_CHUNK)
    fc_req = _make_ctx_req(2, c_cur=450_000, remaining=16384)
    fc_req.expect_snapshot_points = [450_000 + 12000]
    action_fc, cost_fc, _ = sched_fc._try_schedule_context_chunked(
        fc_req,
        BudgetTracker(16384, 64, ctx_cost=DEFAULT_POLICY.begin_pass(16384)),
        preempt_for_pages=lambda _r: False,
    )
    assert action_fc is ScheduleAction.SCHEDULED
    assert cost_fc == 12000
    assert fc_req.context_chunk_size == 12000

    # (c) Atomic remote-tail destination replay bypasses the cost policy.
    mgr_dst = make_kv_cache_manager(tokens_per_block=32)
    sched_dst = _make_sched(mgr_dst)
    dst_req = _make_ctx_req(3, c_cur=450_000, remaining=12000)
    dst_req.py_csa2_remote_tail_mode = "destination"
    out_dst = sched_dst.schedule_request([dst_req], set())
    assert ids(out_dst.context_requests) == [3]
    assert dst_req.context_chunk_size == 12000

    # (d) None policy or a policy returning None from begin_pass leaves chunking uncapped.
    class _NoOpPolicy:
        def begin_pass(self, max_num_tokens: int | None) -> ContextChunkCostPass | None:
            return None

    for policy_arg in (None, _NoOpPolicy()):
        mgr_off = make_kv_cache_manager(tokens_per_block=32)
        sched_off = _make_sched(mgr_off, context_chunk_cost_policy=policy_arg)
        req_off = _make_ctx_req(4, c_cur=450_000, remaining=16384)
        out_off = sched_off.schedule_request([req_off], set())
        assert ids(out_off.context_requests) == [4]
        assert req_off.context_chunk_size == 16384


def test_custom_context_chunk_cost_policy_protocol() -> None:
    """KVCacheV2Scheduler delegates cleanly to any ContextChunkCostPolicy implementation."""
    events: list[tuple[str, int]] = []

    class _FixedCapPass:
        def __init__(self, cap: int) -> None:
            self._remaining = cap

        def hold(self, num_tokens: int) -> None:
            events.append(("hold", num_tokens))

        def release(self, num_tokens: int) -> None:
            events.append(("release", num_tokens))

        def has_budget(self, chunk_unit_size: int) -> bool:
            return self._remaining >= chunk_unit_size

        def max_chunk_tokens(self, req: object, *, reserved_tokens: int = 0) -> int:
            return self._remaining

        def commit(self, req: object, chunk_tokens: int) -> None:
            events.append(("commit", chunk_tokens))
            self._remaining -= chunk_tokens

    class _FixedCapPolicy:
        def __init__(self, cap: int) -> None:
            self._cap = cap

        def begin_pass(self, max_num_tokens: int | None) -> _FixedCapPass:
            events.append(("begin_pass", max_num_tokens or 0))
            return _FixedCapPass(self._cap)

    mgr = make_kv_cache_manager(tokens_per_block=32)
    sched = _make_sched(mgr, context_chunk_cost_policy=_FixedCapPolicy(2048))
    req_a = _make_ctx_req(1, c_cur=0, remaining=1024)
    req_b = _make_ctx_req(2, c_cur=0, remaining=4096)
    req_c = _make_ctx_req(3, c_cur=0, remaining=1024)

    out = sched.schedule_request([req_a, req_b, req_c], set())
    assert ids(out.context_requests) == [1, 2]
    assert req_a.context_chunk_size == 1024
    assert req_b.context_chunk_size == 1024
    assert events == [
        ("begin_pass", 16384),
        ("hold", 0),
        ("commit", 1024),
        ("commit", 1024),
    ]


def test_oop_retry_gate_reattempts_when_cost_policy_shrinks_chunk() -> None:
    """_oop_gate_check invalidates a cached OOM skip when cost_cap drops below chunk_rec."""
    mgr = make_kv_cache_manager(tokens_per_block=32)
    sched = _make_sched(mgr, ctx_oop_retry_gate=True)
    sched._oop_gate_signature = lambda: (0,)
    req = _make_ctx_req(7, c_cur=450_000, remaining=16384)
    sched._oop_gate_fail[7] = ((0,), 16384, 0, "alloc", 0)
    sched._oop_gate_iter = 1

    # Without a cost policy, remaining_tokens == 16384 >= chunk_rec replays SKIP.
    plain_budget = BudgetTracker(16384, 64)
    assert (
        sched._oop_gate_check(req, plain_budget, preempt_for_pages=lambda _r: False)
        is ScheduleAction.SKIP
    )

    # With the cost policy, cost_cap (~7588) < chunk_rec (16384) forces a fresh attempt.
    cost_budget = BudgetTracker(16384, 64, ctx_cost=DEFAULT_POLICY.begin_pass(16384))
    assert sched._oop_gate_check(req, cost_budget, preempt_for_pages=lambda _r: False) is None
