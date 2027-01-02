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

KV_REF = 208618.0
# Exact clamp prefix matching max_effective_tokens=24100.0 at max_num_tokens=16384.
C_CLAMP = (24100.0 / 16384.0 - 1.0) * KV_REF - 8192.0
KV_CAP_16K = 24100.0
DEFAULT_POLICY = QuadraticKvCostBudget(c_clamp_tokens=C_CLAMP, kv_ref_tokens=KV_REF)


def _make_ctx_req(
    req_id: int,
    *,
    c_cur: int,
    remaining: int,
    is_first: bool = True,
    is_context_only: bool = True,
    uncached_estimate: int | None = None,
) -> Mock:
    req = make_ctx_request(
        req_id,
        context_remaining_length=remaining,
        prompt_len=c_cur + remaining,
        is_first_context_chunk=is_first,
    )
    req.context_current_position = c_cur
    req.is_context_only_request = is_context_only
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
    **kwargs: object,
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


@pytest.mark.parametrize(
    ("is_disagg", "enable_adp"),
    [
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    ],
    ids=["agg-no-adp", "agg-adp", "disagg-no-adp", "disagg-adp"],
)
def test_runtime_hooks_disagg_adp_wiring(
    monkeypatch: pytest.MonkeyPatch, is_disagg: bool, enable_adp: bool
) -> None:
    """Only disaggregated attention-DP workers forward RuntimeHooks.context_chunk_cost_policy."""
    captured: dict[str, object] = {}

    class _FakeScheduler:
        def __init__(self, **kwargs: object) -> None:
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
        mapping=Mapping(world_size=1, tp_size=1, pp_size=1, enable_attention_dp=enable_adp),
        llm_args=llm_args,
        ctx_chunk_config=(ContextChunkingPolicy.EQUAL_PROGRESS, 32),
        model_engine=engine,
        max_batch_size=4,
        max_num_tokens=16384,
        max_num_sequences=4,
        scheduler_config=SchedulerConfig(use_python_scheduler=True),
        cache_transceiver_config=CacheTransceiverConfig(backend="NIXL") if is_disagg else None,
    )
    expected = DEFAULT_POLICY if (is_disagg and enable_adp) else None
    assert captured["context_chunk_cost_policy"] == expected


@pytest.mark.parametrize(
    ("c_clamp_tokens", "kv_ref_tokens", "min_first_chunk_tokens", "match"),
    [
        (-1.0, KV_REF, 1024, "c_clamp_tokens"),
        (float("inf"), KV_REF, 1024, "c_clamp_tokens"),
        (float("nan"), KV_REF, 1024, "c_clamp_tokens"),
        (C_CLAMP, 0.0, 1024, "kv_ref_tokens"),
        (C_CLAMP, -10.0, 1024, "kv_ref_tokens"),
        (C_CLAMP, float("inf"), 1024, "kv_ref_tokens"),
        (C_CLAMP, KV_REF, -1, "min_first_chunk_tokens"),
    ],
)
def test_quadratic_kv_cost_budget_validation_and_kw_only(
    c_clamp_tokens: float, kv_ref_tokens: float, min_first_chunk_tokens: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        QuadraticKvCostBudget(
            c_clamp_tokens=c_clamp_tokens,
            kv_ref_tokens=kv_ref_tokens,
            min_first_chunk_tokens=min_first_chunk_tokens,
        )

    # Zero clamp prefix is valid, positional args are rejected, and unbounded passes disable it.
    zero_clamp = QuadraticKvCostBudget(c_clamp_tokens=0.0, kv_ref_tokens=KV_REF)
    assert zero_clamp.begin_pass(None) is None
    assert zero_clamp.begin_pass(0) is None
    with pytest.raises(TypeError):
        QuadraticKvCostBudget(C_CLAMP, KV_REF)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("max_num_tokens", "c_cur", "expected_min_u", "expected_max_u"),
    [
        (16384, 0, 22847, 22849),
        (16384, int(C_CLAMP), 16384, 16385),
        (16384, 100_000, 15880, 15884),
        (16384, 450_000, 7587, 7591),
        (16384, 1_048_576, 3990, 3994),
        (32768, 0, 32768, 50000),
        (32768, int(C_CLAMP), 32768, 32769),
        (8192, 0, 8192, 12000),
        (8192, int(C_CLAMP), 8192, 8193),
    ],
)
def test_quadratic_kv_cost_pass_root_and_max_num_tokens_scaling(
    max_num_tokens: int, c_cur: int, expected_min_u: int, expected_max_u: int
) -> None:
    cost_pass = DEFAULT_POLICY.begin_pass(max_num_tokens)
    assert cost_pass is not None
    cap = cost_pass.max_effective_tokens

    u = cost_pass.max_chunk_tokens(c_cur)
    assert expected_min_u <= u <= expected_max_u
    assert u * (1.0 + (c_cur + 0.5 * u) / KV_REF) <= cap + 1e-6
    assert (u + 1) * (1.0 + (c_cur + 0.5 * (u + 1)) / KV_REF) > cap


def test_budget_tracker_hold_release_mirrors_cost_pass() -> None:
    cost_pass = DEFAULT_POLICY.begin_pass(16384)
    assert cost_pass is not None
    budget = BudgetTracker(16384, 64, ctx_cost_pass=cost_pass)

    budget.hold(4096, 1)
    assert cost_pass.effective_tokens_held == pytest.approx(KV_CAP_16K * 0.25)
    assert cost_pass.remaining_effective_tokens == pytest.approx(KV_CAP_16K * 0.75)
    budget.release(4096, 1)
    assert cost_pass.effective_tokens_held == pytest.approx(0.0)
    assert cost_pass.remaining_effective_tokens == pytest.approx(KV_CAP_16K)


def test_scheduler_cold_unclamped_high_c_clamped_and_multi_req_packing() -> None:
    mgr = make_kv_cache_manager(tokens_per_block=32)
    sched = _make_sched(mgr)

    cold_req = _make_ctx_req(1, c_cur=0, remaining=32768)
    out_cold = sched.schedule_request([cold_req], set())
    assert ids(out_cold.context_requests) == [1]
    assert cold_req.context_chunk_size == 16384

    # Cold prompts remain unclamped when a deployment raises max_num_tokens to 32768.
    sched_32k = _make_sched(make_kv_cache_manager(tokens_per_block=32), max_num_tokens=32768)
    cold_32k = _make_ctx_req(5, c_cur=0, remaining=40960)
    out_32k = sched_32k.schedule_request([cold_32k], set())
    assert ids(out_32k.context_requests) == [5]
    assert cold_32k.context_chunk_size == 32768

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
    assert total_eff <= KV_CAP_16K + 1e-6


def test_starved_pass2_protected_and_short_tail_never_starves() -> None:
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
    # Short high-C requests in Pass 1 would spend the full cap without effective_tokens_held.
    shorts = [
        _make_ctx_req(20 + i, c_cur=400_000, remaining=1024, uncached_estimate=1024)
        for i in range(12)
    ]
    for s in shorts:
        s.py_ctx_sched_since_iter = 99

    out = sched.schedule_request([starved_a, starved_b, *shorts], set())
    assert ids(out.context_requests) == [20, 21, 22, 23, 10, 11]
    assert [s.context_chunk_size for s in shorts[:4]] == [1024, 1024, 1024, 1024]
    assert starved_a.context_chunk_size == 2080
    assert starved_b.context_chunk_size == 2048

    # Starved Pass-2 requests holding a positive share must make progress even when:
    # (a) remaining effective cost yields max_chunk_tokens < chunk_unit_size (floor lifts to 32),
    # (b) remaining effective cost < chunk_unit_size so has_budget(32) is False (veto bypassed).
    for pass1_c, pass1_rem, tail_len, expected_chunk in [
        (450_000, 7584, 40, 32),
        (91_100, 16320, 10, 10),
    ]:
        mgr_tail = make_kv_cache_manager(tokens_per_block=32)
        sched_tail = _make_sched(
            mgr_tail,
            context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            context_starvation_iterations=64,
        )
        sched_tail._sched_iter = 100
        pass1_heavy = _make_ctx_req(
            30, c_cur=pass1_c, remaining=pass1_rem, uncached_estimate=pass1_rem
        )
        pass1_heavy.py_ctx_sched_since_iter = 99
        starved_tail = _make_ctx_req(
            31, c_cur=900_000, remaining=tail_len, uncached_estimate=tail_len
        )
        starved_tail.py_ctx_sched_since_iter = 0
        out_tail = sched_tail.schedule_request([starved_tail, pass1_heavy], set())
        assert ids(out_tail.context_requests) == [30, 31]
        assert starved_tail.context_chunk_size == expected_chunk


def test_scheduler_liveness_floor_overrides_small_policy_floor_and_floorless_policy() -> None:
    # (a) A generation request sets num_requests to 1 while ctx_cost_committed stays 0.
    mgr = make_kv_cache_manager(tokens_per_block=32)
    sched = _make_sched(mgr)
    gen_req = make_gen_request(1)
    extreme_first = _make_ctx_req(2, c_cur=10_000_000, remaining=4096)
    extreme_second = _make_ctx_req(3, c_cur=10_000_000, remaining=4096)
    out = sched.schedule_request([gen_req, extreme_first, extreme_second], set())
    assert ids(out.generation_requests) == [1]
    assert ids(out.context_requests) == [2]
    assert extreme_first.context_chunk_size == 1024

    # (b) min_first_chunk_tokens below chunk_unit_size still advances one chunk unit at extreme C.
    small_floor_policy = QuadraticKvCostBudget(
        c_clamp_tokens=C_CLAMP, kv_ref_tokens=KV_REF, min_first_chunk_tokens=100
    )
    sched_small = _make_sched(
        make_kv_cache_manager(tokens_per_block=256),
        chunk_unit_size=256,
        context_chunk_cost_policy=small_floor_policy,
    )
    deep_req = _make_ctx_req(4, c_cur=40_000_000, remaining=1024)
    out_small = sched_small.schedule_request([deep_req], set())
    assert ids(out_small.context_requests) == [4]
    assert deep_req.context_chunk_size == 256

    # (c) A custom policy whose has_budget is False and cap is 0 cannot stall the first chunk.
    class _ZeroCapPass:
        def hold(self, num_tokens: int) -> None:
            pass

        def release(self, num_tokens: int) -> None:
            pass

        def has_budget(self, chunk_unit_size: int) -> bool:
            return False

        def max_chunk_tokens(self, position: int, *, reserved_tokens: int = 0) -> int:
            return 0

        def commit(self, position: int, chunk_tokens: int) -> None:
            pass

    class _ZeroCapPolicy:
        def begin_pass(self, max_num_tokens: int | None) -> _ZeroCapPass:
            return _ZeroCapPass()

    sched_zero = _make_sched(
        make_kv_cache_manager(tokens_per_block=32),
        context_chunk_cost_policy=_ZeroCapPolicy(),
    )
    r_first = _make_ctx_req(5, c_cur=0, remaining=1024)
    r_second = _make_ctx_req(6, c_cur=0, remaining=1024)
    out_zero = sched_zero.schedule_request([r_first, r_second], set())
    assert ids(out_zero.context_requests) == [5]
    assert r_first.context_chunk_size == 32


@pytest.mark.parametrize(
    ("lead_c", "expected_lead_chunk"),
    [
        # Leftover ~19 effective tokens (< chunk_unit_size=32): stopped by has_budget.
        (450_000, 7584),
        # Leftover ~40 effective tokens (>= 32, < 1 unit cost at C=400k): stopped pre-prepare.
        (400_000, 8192),
    ],
    ids=["leftover-below-unit", "leftover-in-pre-prepare-window"],
)
def test_alloc_failure_leaks_no_cost_and_pre_prepare_skips_deep_trailing_requests(
    lead_c: int, expected_lead_chunk: int
) -> None:
    prepared_ids: list[int] = []
    reusable_by_id = {12: lead_c, 13: lead_c}

    def _prepare_track(req: Mock, reuse_limit: int | None = None) -> bool:
        prepared_ids.append(req.py_request_id)
        reused = reusable_by_id.get(req.py_request_id)
        if reused is not None:
            req.context_current_position = reused
            req.context_remaining_length = req.prompt_len - reused
        return True

    mgr = make_kv_cache_manager(
        tokens_per_block=32, prepare_context_fn=_prepare_track, enable_block_reuse=True
    )
    mgr.probe_context_reuse.side_effect = lambda req: reusable_by_id.get(req.py_request_id)
    orig_resize = mgr.resize_context.side_effect
    mgr.resize_context.side_effect = lambda req, n: (
        False if req.py_request_id == 10 else orig_resize(req, n)
    )

    sched = _make_sched(mgr)
    # id 10 reaches cost sizing and fails resize_context; must leak zero cost.
    r_fail = _make_ctx_req(10, c_cur=lead_c, remaining=8192)
    r_lead = _make_ctx_req(11, c_cur=lead_c, remaining=16384)
    # id 12 is a cache-less first chunk whose local reuse probe settles at lead_c.
    r_deep_skip = _make_ctx_req(12, c_cur=0, remaining=lead_c + 4096)
    # id 13 has a 10-token tail at lead_c: fits at C=400k (cap=13 >= 10), skipped at C=450k.
    r_short_tail = _make_ctx_req(13, c_cur=0, remaining=lead_c + 10)

    out = sched.schedule_request([r_fail, r_lead, r_deep_skip, r_short_tail], set())
    assert r_lead.context_chunk_size == expected_lead_chunk
    if lead_c == 400_000:
        assert ids(out.context_requests) == [11, 13]
        assert r_short_tail.context_chunk_size == 10
        assert prepared_ids == [10, 11, 13]
    else:
        assert ids(out.context_requests) == [11]
        assert prepared_ids == [10, 11]


def test_deferred_and_parked_requests_do_not_leak_cost() -> None:
    # (a) exact_context_demotion DEFER leaks zero cost.
    def _prepare_demote(req: Mock, reuse_limit: int | None = None) -> bool:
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

    # (b) An uncharged connector park (0 tokens) charges no cost and does not consume first-chunk floor.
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


def test_scope_and_bypass_context_only_pregrown_force_chunk_destination_and_off() -> None:
    # (a) Non-context-only requests (e.g., GEN-worker local prefills / CSA2 destination replays)
    # bypass both the pass-level cost veto and the per-request cost cap.
    mgr_scope = make_kv_cache_manager(tokens_per_block=32)
    sched_scope = _make_sched(mgr_scope)
    ctx_only = _make_ctx_req(1, c_cur=450_000, remaining=16384, is_context_only=True)
    gen_local_prefill = _make_ctx_req(2, c_cur=450_000, remaining=4096, is_context_only=False)
    dst_replay = _make_ctx_req(3, c_cur=450_000, remaining=4096, is_context_only=False)
    dst_replay.py_csa2_remote_tail_mode = "destination"
    out_scope = sched_scope.schedule_request([ctx_only, gen_local_prefill, dst_replay], set())
    assert ids(out_scope.context_requests) == [1, 2, 3]
    assert ctx_only.context_chunk_size == 7584
    assert gen_local_prefill.context_chunk_size == 4096
    assert dst_replay.context_chunk_size == 4096

    # (b) Pregrown SWA chunk replays its exact pregrown length without cost-policy clamp.
    mgr_pre = make_kv_cache_manager(tokens_per_block=32)
    sched_pre = _make_sched(mgr_pre)
    sched_pre._swa_scratch_reuse = True
    pregrown_req = _make_ctx_req(4, c_cur=500_000, remaining=16384)
    mgr_pre.kv_cache_map[4].capacity = 500_000 + 8192
    action, cost, _ = sched_pre._try_schedule_context_chunked(
        pregrown_req,
        BudgetTracker(16384, 64, ctx_cost_pass=DEFAULT_POLICY.begin_pass(16384)),
        preempt_for_pages=lambda _r: False,
    )
    assert action is ScheduleAction.SCHEDULED
    assert cost == 8192
    assert pregrown_req.context_chunk_size == 8192

    # (c) FORCE_CHUNK and chunking-disabled schedulers drop the policy at construction.
    sched_fc = _make_sched(
        make_kv_cache_manager(tokens_per_block=32),
        chunk_policy=ContextChunkingPolicy.FORCE_CHUNK,
    )
    assert sched_fc._ctx_chunk_cost_policy is None
    fc_req = _make_ctx_req(5, c_cur=450_000, remaining=16384)
    fc_req.expect_snapshot_points = [450_000 + 12000]
    out_fc = sched_fc.schedule_request([fc_req], set())
    assert ids(out_fc.context_requests) == [5]
    assert fc_req.context_chunk_size == 12000

    sched_no_chunk = _make_sched(
        make_kv_cache_manager(tokens_per_block=32),
        chunk_unit_size=0,
    )
    assert sched_no_chunk._ctx_chunk_cost_policy is None

    # (d) A policy returning None from begin_pass leaves chunking uncapped.
    class _NoOpPolicy:
        def begin_pass(self, max_num_tokens: int | None) -> ContextChunkCostPass | None:
            return None

    sched_noop = _make_sched(
        make_kv_cache_manager(tokens_per_block=32),
        context_chunk_cost_policy=_NoOpPolicy(),
    )
    req_noop = _make_ctx_req(6, c_cur=450_000, remaining=16384)
    out_noop = sched_noop.schedule_request([req_noop], set())
    assert ids(out_noop.context_requests) == [6]
    assert req_noop.context_chunk_size == 16384


def test_custom_context_chunk_cost_policy_protocol() -> None:
    """KVCacheV2Scheduler delegates cleanly to any ContextChunkCostPolicy implementation."""
    events: list[tuple[str, int, int]] = []

    class _FixedCapPass:
        def __init__(self, cap: int) -> None:
            self._remaining = cap

        def hold(self, num_tokens: int) -> None:
            if num_tokens:
                events.append(("hold", num_tokens, 0))

        def release(self, num_tokens: int) -> None:
            if num_tokens:
                events.append(("release", num_tokens, 0))

        def has_budget(self, chunk_unit_size: int) -> bool:
            return self._remaining >= chunk_unit_size

        def max_chunk_tokens(self, position: int, *, reserved_tokens: int = 0) -> int:
            return self._remaining

        def commit(self, position: int, chunk_tokens: int) -> None:
            events.append(("commit", position, chunk_tokens))
            self._remaining -= chunk_tokens

    class _FixedCapPolicy:
        def __init__(self, cap: int) -> None:
            self._cap = cap

        def begin_pass(self, max_num_tokens: int | None) -> _FixedCapPass:
            events.append(("begin_pass", max_num_tokens or 0, 0))
            return _FixedCapPass(self._cap)

    mgr = make_kv_cache_manager(tokens_per_block=32)
    sched = _make_sched(mgr, context_chunk_cost_policy=_FixedCapPolicy(2048))
    req_a = _make_ctx_req(1, c_cur=128, remaining=1024)
    req_b = _make_ctx_req(2, c_cur=256, remaining=4096)
    req_c = _make_ctx_req(3, c_cur=512, remaining=1024)

    out = sched.schedule_request([req_a, req_b, req_c], set())
    assert ids(out.context_requests) == [1, 2]
    assert req_a.context_chunk_size == 1024
    assert req_b.context_chunk_size == 1024
    assert events == [
        ("begin_pass", 16384, 0),
        ("commit", 128, 1024),
        ("commit", 256, 1024),
    ]


@pytest.mark.parametrize("fit_limit", [6000, 0])
def test_oop_retry_gate_reattempts_at_recorded_position_after_rewind(fit_limit: int) -> None:
    """_oop_gate_check prices a rewound first chunk at the position of its failed attempt."""
    prepare_calls: list[int] = []

    def _prepare(req: Mock, reuse_limit: int | None = None) -> bool:
        prepare_calls.append(req.py_request_id)
        if req.py_request_id == 7:
            req.context_current_position = 450_000
            req.context_remaining_length = req.prompt_len - 450_000
        mgr.kv_cache_map[req.py_request_id]
        return True

    mgr = make_kv_cache_manager(
        tokens_per_block=32, prepare_context_fn=_prepare, enable_block_reuse=True
    )
    orig_resize = mgr.resize_context.side_effect
    mgr.resize_context.side_effect = lambda req, n: (
        False if (req.py_request_id == 7 and n > fit_limit) else orig_resize(req, n)
    )
    mgr.free_resources.side_effect = lambda req: mgr.kv_cache_map.pop(req.py_request_id, None)

    sched = _make_sched(mgr, ctx_oop_retry_gate=True)
    sched._oop_gate_track = True
    sched._oop_gate_signature = lambda: (0,)

    req7 = _make_ctx_req(7, c_cur=0, remaining=450_000 + 16384)
    req7.set_prepopulated_prompt_len = lambda n, _b: None

    # Pass 1: id 7 settles at C=450k, sizes 7589 (floored to 7584), fails resize -> rewound to C=0.
    out1 = sched.schedule_request([req7], set())
    assert ids(out1.context_requests) == []
    assert req7.context_current_position == 0
    assert 7 not in mgr.kv_cache_map
    failure = sched._oop_gate_fail[req7.py_scheduler_lifetime]
    assert failure[2][0] == 7584  # Aligned grow.
    assert failure[3] == (450_000, 7589)  # Price before rewind and alignment.
    assert prepare_calls == [7]

    # Pass 2: id 7 first again -> gate prices at recorded C=450k (cap 7589 >= 7589) -> replays SKIP.
    out2 = sched.schedule_request([req7], set())
    assert ids(out2.context_requests) == []
    assert prepare_calls == [7]

    # Pass 3: a deeper request commits first -> cost_cap at recorded C=450k drops below 7589 even
    # though req7.context_current_position is 0. Retry the smaller 5088-token chunk.
    req8 = _make_ctx_req(8, c_cur=600_000, remaining=2048)
    out3 = sched.schedule_request([req8, req7], set())
    assert prepare_calls == [7, 8, 7]
    if fit_limit:
        assert ids(out3.context_requests) == [8, 7]
        assert req7.context_chunk_size == 5088
    else:
        assert ids(out3.context_requests) == [8]
        # A larger cost allowance cannot fit a grow that just failed.
        assert not sched.schedule_request([req7], set()).context_requests
        assert prepare_calls == [7, 8, 7]
