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
"""CPU-only unit tests for Mistral Large 4 KV-weighted context chunk budget."""

from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from test_common.llm_request_stubs import make_llm_request_mock

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.runtime_hooks import (
    build_dep_runtime_hooks,
    build_tep_runtime_hooks,
    build_tp_runtime_hooks,
)
from tensorrt_llm._torch.pyexecutor import runtime_hooks as _pyexecutor_runtime_hooks
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BlockReusePolicy,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
    BudgetTracker,
    KVCacheV2Scheduler,
    ScheduleAction,
)
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    ContextChunkingPolicy,
    ContextSchedulingPolicy,
)

pytestmark = pytest.mark.cpu_only

_QUADRATIC_KV_COST_BUDGET_CLS = getattr(_pyexecutor_runtime_hooks, "QuadraticKvCostBudget", None)
_HAS_CTX_CHUNK_COST_POLICY = (
    any(f.name == "context_chunk_cost_policy" for f in fields(RuntimeHooks))
    and _QUADRATIC_KV_COST_BUDGET_CLS is not None
)
_REQUIRES_CTX_CHUNK_COST_POLICY = pytest.mark.skipif(
    not _HAS_CTX_CHUNK_COST_POLICY,
    reason="requires RuntimeHooks.context_chunk_cost_policy and QuadraticKvCostBudget support",
)
_UNSET = object()

KVB850_C_CLAMP = 95114.5
KVB850_CREF = 82100.0
KVB850_CAP_16K = 16384.0 * (1.0 + (KVB850_C_CLAMP + 8192.0) / KVB850_CREF)
CONTEXT_INIT = LlmRequestState.CONTEXT_INIT.value
GEN_IN_PROGRESS = LlmRequestState.GENERATION_IN_PROGRESS.value


def _default_policy():
    assert _QUADRATIC_KV_COST_BUDGET_CLS is not None
    return _QUADRATIC_KV_COST_BUDGET_CLS(
        c_clamp_tokens=KVB850_C_CLAMP,
        kv_ref_tokens=KVB850_CREF,
    )


class _ActiveKVCacheMap(dict):
    def __missing__(self, key):
        entry = Mock(is_active=True, capacity=0)
        self[key] = entry
        return entry


def _make_kv_mgr(
    *,
    tokens_per_block: int = 32,
    prepare_context_fn=None,
    disk_defer_ids: set[int] | None = None,
    enable_block_reuse: bool = False,
) -> Mock:
    mgr = Mock()
    mgr.kv_connector_manager = None
    mgr.tokens_per_block = tokens_per_block
    mgr.block_reuse_policy = BlockReusePolicy.PER_REQUEST
    mgr.enable_partial_reuse = True
    mgr.enable_joint_kv_cache_reuse = False
    mgr.enable_block_reuse = enable_block_reuse
    mgr.num_extra_kv_tokens = 0
    mgr._spec_recompute_tail = 0
    mgr.is_draft = False
    mgr.context_replay_tokens.return_value = None
    mgr.can_evict = False
    mgr._has_cp_helix = False
    mgr.inforward_snapshot_rows = 0
    mgr.is_vswa = False
    mgr.probe_first_new_block_key.return_value = None
    mgr.can_share_inflight_prefix = False
    mgr.kv_cache_map = _ActiveKVCacheMap()
    mgr.prepare_context.side_effect = prepare_context_fn or (lambda req, reuse_limit=None: True)
    mgr.prepare_context_cache.return_value = 0
    mgr.context_reuse_claim_limit.return_value = None
    mgr.reuse_match_backoff = 0
    mgr.probe_context_reuse.return_value = None
    mgr.resize_context.return_value = True
    mgr.try_allocate_draft_context.return_value = True
    mgr.prepare_disagg_gen_init.return_value = True
    mgr.try_allocate_generation.return_value = True
    mgr.admit_mirror.return_value = True
    mgr._resume_and_restore.return_value = True
    mgr.is_request_active.side_effect = lambda req_id: mgr.kv_cache_map[req_id].is_active
    mgr.has_cache_tier_below_gpu = True
    mgr.gpu_resume_headroom = None
    mgr.has_pending_preemption.return_value = False
    mgr.flush_deferred_closes.return_value = False
    mgr.has_remote_cache_level = False
    mgr.any_remote_level_failed = False
    mgr.completion_admission_blocked.return_value = False
    mgr.context_replay_tokens.return_value = None
    mgr.dkv = None
    if disk_defer_ids is not None:
        mgr._disk_tier_enabled = True
        mgr.can_gate_context_onboards = True
        mgr.should_defer_context_for_disk_onboard.side_effect = (
            lambda req: req.py_request_id in disk_defer_ids
        )
    else:
        mgr._disk_tier_enabled = False
        mgr.can_gate_context_onboards = False
        mgr.should_defer_context_for_disk_onboard.return_value = False
    return mgr


def _make_ctx_req(
    req_id: int,
    *,
    c_cur: int,
    remaining: int,
    is_first: bool = True,
    uncached_estimate: int | None = None,
) -> Mock:
    req = make_llm_request_mock()
    req.py_csa2_remote_tail_mode = None
    req.request_id = req_id
    req.py_request_id = req_id
    req.state_value = CONTEXT_INIT
    req.context_current_position = c_cur
    req.context_remaining_length = remaining
    req.prompt_len = c_cur + remaining
    req.py_served_prefix_end = 0
    req.expect_snapshot_points = []
    req.num_draft_tokens = 0
    req.has_draft_tokens = False
    req.py_draft_tokens = []
    req.is_first_context_chunk = is_first
    req.is_last_context_chunk = True
    req.context_chunk_size = 0
    req.lora_task_id = None
    req.is_context_init_state = True
    req.is_generation_in_progress_state = False
    req.is_context_only_request = True
    req.encoder_output_len = None
    req.py_encoder_output_ready_event = None
    req.py_skip_cross_kv_projection = False
    req.py_ctx_sched_since_iter = None
    req.py_uncached_prefill_tokens = remaining if uncached_estimate is None else uncached_estimate
    req.py_uncached_prefill_probed = False
    return req


def _make_gen_req(req_id: int) -> Mock:
    req = make_llm_request_mock()
    req.py_csa2_remote_tail_mode = None
    req.request_id = req_id
    req.py_request_id = req_id
    req.state_value = GEN_IN_PROGRESS
    req.get_beam_width_by_iter.return_value = 1
    req.num_draft_tokens = 0
    req.has_draft_tokens = False
    req.py_draft_tokens = []
    req.lora_task_id = None
    req.is_context_init_state = False
    req.is_generation_in_progress_state = True
    req.is_generation_to_complete_state = False
    req.is_first_context_chunk = False
    req.py_encoder_output_ready_event = None
    req.py_multimodal_data = None
    return req


def _make_scheduler(
    mgr: Mock,
    *,
    max_num_tokens: int = 16384,
    chunk_policy: ContextChunkingPolicy = ContextChunkingPolicy.EQUAL_PROGRESS,
    chunk_unit_size: int = 32,
    context_chunk_cost_policy: object = _UNSET,
    context_scheduling_policy: ContextSchedulingPolicy = ContextSchedulingPolicy.FCFS,
    context_starvation_iterations: int | None = None,
    **kwargs,
) -> KVCacheV2Scheduler:
    policy = _default_policy() if context_chunk_cost_policy is _UNSET else context_chunk_cost_policy
    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2",
        new=type(mgr),
    ):
        return KVCacheV2Scheduler(
            max_batch_size=64,
            max_num_tokens=max_num_tokens,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=(chunk_policy, chunk_unit_size) if chunk_unit_size > 0 else None,
            context_scheduling_policy=context_scheduling_policy,
            context_starvation_iterations=context_starvation_iterations,
            context_chunk_cost_policy=policy,
            **kwargs,
        )


def test_runtime_hooks_arming_matrix():
    expected_policy = _default_policy() if _HAS_CTX_CHUNK_COST_POLICY else None
    if _HAS_CTX_CHUNK_COST_POLICY:
        assert RuntimeHooks().context_chunk_cost_policy is None
    assert RuntimeHooks().prompts_to_owners is False

    def _m(tp_size, adp=True):
        return SimpleNamespace(local_rank=0, enable_attention_dp=adp, tp_size=tp_size)

    dep8_eager = build_dep_runtime_hooks(mapping=_m(8), use_cuda_graph=False, perf_hooks=True)
    if _HAS_CTX_CHUNK_COST_POLICY:
        assert dep8_eager.context_chunk_cost_policy == expected_policy
    assert dep8_eager.prompts_to_owners is True

    dep16_eager = build_dep_runtime_hooks(mapping=_m(16), use_cuda_graph=False, perf_hooks=True)
    if _HAS_CTX_CHUNK_COST_POLICY:
        assert dep16_eager.context_chunk_cost_policy == expected_policy
    assert dep16_eager.prompts_to_owners is True

    dep8_graph = build_dep_runtime_hooks(mapping=_m(8), use_cuda_graph=True, perf_hooks=True)
    if _HAS_CTX_CHUNK_COST_POLICY:
        assert dep8_graph.context_chunk_cost_policy is None
    assert dep8_graph.prompts_to_owners is False

    dep16_graph = build_dep_runtime_hooks(mapping=_m(16), use_cuda_graph=True, perf_hooks=True)
    if _HAS_CTX_CHUNK_COST_POLICY:
        assert dep16_graph.context_chunk_cost_policy is None
    assert dep16_graph.prompts_to_owners is False

    dep4_eager = build_dep_runtime_hooks(mapping=_m(4), use_cuda_graph=False, perf_hooks=True)
    if _HAS_CTX_CHUNK_COST_POLICY:
        assert dep4_eager.context_chunk_cost_policy is None
    assert dep4_eager.prompts_to_owners is True
    dep8_no_adp = build_dep_runtime_hooks(
        mapping=_m(8, adp=False),
        use_cuda_graph=False,
        enable_attention_dp=False,
        perf_hooks=True,
    )
    if _HAS_CTX_CHUNK_COST_POLICY:
        assert dep8_no_adp.context_chunk_cost_policy is None
    assert dep8_no_adp.prompts_to_owners is False

    if _HAS_CTX_CHUNK_COST_POLICY:
        assert (
            build_dep_runtime_hooks(
                mapping=_m(None), use_cuda_graph=False, perf_hooks=True
            ).context_chunk_cost_policy
            is None
        )
    tp_hooks = build_tp_runtime_hooks(
        mapping=_m(8, adp=False), use_cuda_graph=False, perf_hooks=True
    )
    if _HAS_CTX_CHUNK_COST_POLICY:
        assert tp_hooks.context_chunk_cost_policy is None
    assert tp_hooks.prompts_to_owners is False

    tep_hooks = build_tep_runtime_hooks(
        mapping=_m(8, adp=False), use_cuda_graph=False, perf_hooks=True
    )
    if _HAS_CTX_CHUNK_COST_POLICY:
        assert tep_hooks.context_chunk_cost_policy is None
    assert tep_hooks.prompts_to_owners is False


@_REQUIRES_CTX_CHUNK_COST_POLICY
@pytest.mark.parametrize(
    ("c_cur", "expected_min_u", "expected_max_u"),
    [
        (0, 31104, 31108),
        (95_114, 16384, 16385),
        (100_000, 15978, 15982),
        (450_000, 5676, 5680),
        (1_048_576, 2681, 2685),
    ],
)
def test_budget_tracker_quadratic_root_and_hold_release(
    c_cur: int, expected_min_u: int, expected_max_u: int
):
    policy = _default_policy()
    cost_pass = policy.begin_pass(16384)
    assert cost_pass is not None
    assert cost_pass.max_effective_tokens == pytest.approx(KVB850_CAP_16K)
    budget = BudgetTracker(16384, 64, ctx_cost_pass=cost_pass)

    u = cost_pass.max_chunk_tokens(c_cur)
    assert expected_min_u <= u <= expected_max_u
    assert u * (1.0 + (c_cur + 0.5 * u) / KVB850_CREF) <= KVB850_CAP_16K + 1e-6
    assert (u + 1) * (1.0 + (c_cur + 0.5 * (u + 1)) / KVB850_CREF) > KVB850_CAP_16K

    budget.hold(4096, 1)
    assert cost_pass.effective_tokens_held == pytest.approx(KVB850_CAP_16K * 0.25)
    assert cost_pass.remaining_effective_tokens == pytest.approx(KVB850_CAP_16K * 0.75)
    budget.release(4096, 1)
    assert cost_pass.effective_tokens_held == pytest.approx(0.0)
    assert cost_pass.remaining_effective_tokens == pytest.approx(KVB850_CAP_16K)

    assert policy.begin_pass(None) is None
    assert policy.begin_pass(0) is None


@_REQUIRES_CTX_CHUNK_COST_POLICY
def test_scheduler_cold_t0_unclamped_high_c_clamped_and_multi_req_packing():
    mgr = _make_kv_mgr(tokens_per_block=32)
    sched = _make_scheduler(mgr)

    cold_req = _make_ctx_req(1, c_cur=0, remaining=32768)
    out_cold = sched.schedule_request([cold_req], set())
    assert [r.py_request_id for r in out_cold.context_requests] == [1]
    assert cold_req.context_chunk_size == 16384

    boundary_req = _make_ctx_req(101, c_cur=95_114, remaining=32768)
    out_boundary = sched.schedule_request([boundary_req], set())
    assert [r.py_request_id for r in out_boundary.context_requests] == [101]
    assert boundary_req.context_chunk_size == 16384

    above_boundary_req = _make_ctx_req(102, c_cur=95_115, remaining=32768)
    out_above_boundary = sched.schedule_request([above_boundary_req], set())
    assert [r.py_request_id for r in out_above_boundary.context_requests] == [102]
    assert above_boundary_req.context_chunk_size == 16352

    high_c_req = _make_ctx_req(2, c_cur=450_000, remaining=16384)
    out_high = sched.schedule_request([high_c_req], set())
    assert [r.py_request_id for r in out_high.context_requests] == [2]
    assert high_c_req.context_chunk_size == 5664
    assert high_c_req.context_chunk_size % 32 == 0

    req_a = _make_ctx_req(3, c_cur=450_000, remaining=4000)
    req_b = _make_ctx_req(4, c_cur=0, remaining=16384)
    out_pack = sched.schedule_request([req_a, req_b], set())
    assert [r.py_request_id for r in out_pack.context_requests] == [3, 4]
    assert req_a.context_chunk_size == 4000
    assert req_b.context_chunk_size < 12384
    total_eff = sum(
        r.context_chunk_size
        * (1.0 + (r.context_current_position + 0.5 * r.context_chunk_size) / KVB850_CREF)
        for r in (req_a, req_b)
    )
    assert total_eff <= KVB850_CAP_16K + 1e-6


@_REQUIRES_CTX_CHUNK_COST_POLICY
def test_starved_pass2_protected_by_proportional_kv_cost_hold():
    mgr = _make_kv_mgr(tokens_per_block=32)
    sched = _make_scheduler(
        mgr,
        context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
        context_starvation_iterations=64,
    )
    sched._sched_iter = 100

    # Two starved long high-C requests (waited > 64 iters -> routed to Pass 2 with 4096-tok holds each).
    starved_a = _make_ctx_req(10, c_cur=400_000, remaining=16384, uncached_estimate=16384)
    starved_a.py_ctx_sched_since_iter = 0
    starved_b = _make_ctx_req(11, c_cur=400_000, remaining=16384, uncached_estimate=16384)
    starved_b.py_ctx_sched_since_iter = 1
    # Many short high-C requests in Pass 1 that would consume the full 16K budget without holds.
    shorts = [
        _make_ctx_req(20 + i, c_cur=400_000, remaining=1024, uncached_estimate=1024)
        for i in range(12)
    ]
    for s in shorts:
        s.py_ctx_sched_since_iter = 99

    out = sched.schedule_request([starved_a, starved_b, *shorts], set())
    scheduled_ids = [r.py_request_id for r in out.context_requests]
    assert 10 in scheduled_ids
    assert 11 in scheduled_ids
    assert starved_a.context_chunk_size >= 1536
    assert starved_b.context_chunk_size >= 1536
    assert len(scheduled_ids) < 2 + len(shorts)

    # Four simultaneously starved 1M-context requests in Pass 2 must all make chunked progress.
    mgr_1m = _make_kv_mgr(tokens_per_block=32)
    sched_1m = _make_scheduler(
        mgr_1m,
        context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
        context_starvation_iterations=64,
    )
    sched_1m._sched_iter = 100
    starved_1m = [
        _make_ctx_req(100 + i, c_cur=1_048_576, remaining=16384, uncached_estimate=16384)
        for i in range(4)
    ]
    for i, req in enumerate(starved_1m):
        req.py_ctx_sched_since_iter = i
    short_1m = _make_ctx_req(200, c_cur=1_048_576, remaining=1024, uncached_estimate=1024)
    short_1m.py_ctx_sched_since_iter = 99
    out_1m = sched_1m.schedule_request([*starved_1m, short_1m], set())
    assert [r.py_request_id for r in out_1m.context_requests] == [100, 101, 102, 103]
    assert [r.context_chunk_size for r in starved_1m] == [1024, 288, 672, 672]
    assert all(r.context_chunk_size >= 288 and r.context_chunk_size % 32 == 0 for r in starved_1m)


@_REQUIRES_CTX_CHUNK_COST_POLICY
def test_min_floor_uses_ctx_requests_committed_not_num_requests():
    mgr = _make_kv_mgr(tokens_per_block=32)
    sched = _make_scheduler(mgr)

    # A generation request already occupies budget.num_requests == 1, yet ctx_requests_committed == 0.
    gen_req = _make_gen_req(1)
    extreme_first = _make_ctx_req(2, c_cur=10_000_000, remaining=4096)
    extreme_second = _make_ctx_req(3, c_cur=10_000_000, remaining=4096)

    out = sched.schedule_request([gen_req, extreme_first, extreme_second], set())
    assert [r.py_request_id for r in out.generation_requests] == [1]
    assert [r.py_request_id for r in out.context_requests] == [2]
    assert extreme_first.context_chunk_size == 1024


@_REQUIRES_CTX_CHUNK_COST_POLICY
def test_deferred_and_disk_onboard_requests_do_not_leak_kv_cost_and_stop_probe_when_exhausted():
    # (a) exact_context_demotion DEFER must leak zero KV-cost.
    def _prepare_demote(req, reuse_limit=None):
        mgr_demote.kv_cache_map[req.py_request_id]
        if req.py_request_id == 1:
            req.context_current_position = 450_000
            req.context_remaining_length = 12000
        return True

    mgr_demote = _make_kv_mgr(
        tokens_per_block=32,
        prepare_context_fn=_prepare_demote,
        enable_block_reuse=True,
    )
    sched_demote = _make_scheduler(
        mgr_demote,
        context_demote_uncached_tokens=8000,
        context_demote_max_iters=0,
        exact_context_demotion=True,
    )
    demoted = _make_ctx_req(1, c_cur=0, remaining=512, uncached_estimate=512)
    follower = _make_ctx_req(2, c_cur=450_000, remaining=5664, uncached_estimate=5664)
    out_demote = sched_demote.schedule_request([demoted, follower], set())
    assert [r.py_request_id for r in out_demote.context_requests] == [2]
    assert follower.context_chunk_size == 5664

    # (b) Disk-deferred request leaks zero KV-cost; once exhausted, trailing requests skip disk check.
    if hasattr(KVCacheManagerV2, "should_defer_context_for_disk_onboard"):
        mgr_disk = _make_kv_mgr(tokens_per_block=32, disk_defer_ids={10})
        sched_disk = _make_scheduler(mgr_disk)
        r_disk = _make_ctx_req(10, c_cur=451_000, remaining=8192)
        r_full = _make_ctx_req(11, c_cur=451_000, remaining=16384)
        r_tail = _make_ctx_req(12, c_cur=451_000, remaining=4096)

        out_disk = sched_disk.schedule_request([r_disk, r_full, r_tail], set())
        assert [r.py_request_id for r in out_disk.context_requests] == [11]
        assert r_full.context_chunk_size == 5664
        probed_ids = [
            call.args[0].py_request_id
            for call in mgr_disk.should_defer_context_for_disk_onboard.call_args_list
        ]
        assert 10 in probed_ids
        assert 11 in probed_ids
        assert 12 not in probed_ids


@_REQUIRES_CTX_CHUNK_COST_POLICY
def test_pregrown_force_chunk_and_disabled_budget_bypass():
    # (a) Pregrown SWA chunk replays exact pregrown length without KV-cost clamp.
    mgr = _make_kv_mgr(tokens_per_block=32)
    sched = _make_scheduler(mgr)
    sched._swa_scratch_reuse = True
    pregrown_req = _make_ctx_req(1, c_cur=500_000, remaining=16384)
    mgr.kv_cache_map[1].capacity = 500_000 + 8192
    action, cost, _ = sched._try_schedule_context_chunked(
        pregrown_req,
        BudgetTracker(16384, 64, ctx_cost_pass=_default_policy().begin_pass(16384)),
        preempt_for_pages=lambda _r: False,
    )
    assert action is ScheduleAction.SCHEDULED
    assert cost == 8192
    assert pregrown_req.context_chunk_size == 8192

    # (b) FORCE_CHUNK drops the cost policy at construction and bypasses KV-cost clamp.
    mgr_fc = _make_kv_mgr(tokens_per_block=32)
    sched_fc = _make_scheduler(mgr_fc, chunk_policy=ContextChunkingPolicy.FORCE_CHUNK)
    assert sched_fc._ctx_chunk_cost_policy is None
    fc_req = _make_ctx_req(2, c_cur=450_000, remaining=16384)
    fc_req.expect_snapshot_points = [450_000 + 12000]
    out_fc = sched_fc.schedule_request([fc_req], set())
    assert [r.py_request_id for r in out_fc.context_requests] == [2]
    assert fc_req.context_chunk_size == 12000

    # (c) None or no-op policy leaves high-C chunking identical to baseline; invalid params fail fast.
    assert _QUADRATIC_KV_COST_BUDGET_CLS is not None
    for bad_clamp, bad_ref in ((-1.0, KVB850_CREF), (KVB850_C_CLAMP, 0.0)):
        with pytest.raises(ValueError):
            _QUADRATIC_KV_COST_BUDGET_CLS(c_clamp_tokens=bad_clamp, kv_ref_tokens=bad_ref)
    with pytest.raises(TypeError):
        _QUADRATIC_KV_COST_BUDGET_CLS(KVB850_C_CLAMP, KVB850_CREF)

    class _NoOpPolicy:
        def begin_pass(self, max_num_tokens: int | None):
            return None

    for policy_arg in (None, _NoOpPolicy()):
        mgr_off = _make_kv_mgr(tokens_per_block=32)
        sched_off = _make_scheduler(mgr_off, context_chunk_cost_policy=policy_arg)
        req_off = _make_ctx_req(3, c_cur=450_000, remaining=16384)
        out_off = sched_off.schedule_request([req_off], set())
        assert [r.py_request_id for r in out_off.context_requests] == [3]
        assert req_off.context_chunk_size == 16384
