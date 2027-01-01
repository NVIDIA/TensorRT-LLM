# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Mistral Large 4 pooled HBM-aware attention-DP admission."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.runtime_hooks import (
    MistralLarge4PerfCacheManager,
    Ml4HbmAwareAdmissionPlanner,
    build_dep_runtime_hooks,
    build_tep_runtime_hooks,
    build_tp_runtime_hooks,
)
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    KV_BALANCE_MAX_SKIPPED_ROUNDS,
    ADPRouter,
    DefaultADPRouter,
    plan_kv_balanced_admission,
)
from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import RankState
from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import FCFSWaitingQueue
from tensorrt_llm.bindings.executor import RequestType
from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY
from tensorrt_llm.llmapi.llm_args import AttentionDpConfig

pytestmark = pytest.mark.cpu_only


def _mock_dist(tp_size: int = 8, tp_rank: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        tp_size=tp_size,
        tp_rank=tp_rank,
        has_cp_helix=False,
    )


def _gen_item(req_id: int, prompt_tokens: int) -> RequestQueueItem:
    req = SimpleNamespace(
        request_type=RequestType.REQUEST_TYPE_GENERATION_ONLY,
        num_input_tokens=prompt_tokens,
        py_prompt_trimmed_prefix=0,
        py_scheduling_params=None,
        py_conversation_params=None,
        priority=DEFAULT_REQUEST_PRIORITY,
    )
    return RequestQueueItem(id=req_id, request=req, num_input_tokens=prompt_tokens)


def _gen_queue(token_lengths: list[int], *, start_id: int = 0) -> FCFSWaitingQueue:
    queue = FCFSWaitingQueue()
    for offset, length in enumerate(token_lengths):
        queue.add_request(_gen_item(start_id + offset, length))
    return queue


def _states(tokens: list[int], counts: list[int]) -> list[RankState]:
    return [
        RankState(rank=r, num_active_requests=c, num_active_tokens=t)
        for r, (t, c) in enumerate(zip(tokens, counts))
    ]


def _make_router(planner: Ml4HbmAwareAdmissionPlanner, tp_size: int = 8) -> DefaultADPRouter:
    router = ADPRouter.create(
        dist=_mock_dist(tp_size=tp_size),
        has_seq_slot_headroom=False,
        attention_dp_config=AttentionDpConfig(enable_kv_balanced_admission=True),
        kv_balanced_admission_planner=planner,
    )
    assert isinstance(router, DefaultADPRouter)
    return router


@pytest.mark.parametrize(
    ("rank_hbm_tokens", "max_util"),
    [
        (None, 0.985),
        (0, 0.985),
        (-1024, 0.985),
        (3_819_168, 0.0),
    ],
)
def test_unset_or_invalid_capacity_falls_back_to_default_planner(
    rank_hbm_tokens: int | None,
    max_util: float,
) -> None:
    planner = Ml4HbmAwareAdmissionPlanner(
        rank_hbm_tokens=rank_hbm_tokens,
        max_util_for_resume=max_util,
    )
    assert planner.rank_plan_cap is None
    kwargs = dict(
        candidate_tokens=[400_000, 120_000, 250_000, 50_000],
        candidate_forced=[False, False, True, False],
        rank_tokens=[3_500_000, 3_600_000, 3_700_000, 3_400_000],
        rank_num_requests=[18, 19, 17, 20],
        max_requests_per_rank=48,
        max_new_requests=4,
        candidate_groups=[0, 0, 0, 0],
    )
    assert planner.plan(**kwargs) == plan_kv_balanced_admission(**kwargs)


def test_rank_plan_cap_calibration() -> None:
    planner = Ml4HbmAwareAdmissionPlanner(rank_hbm_tokens=3_819_168, max_util_for_resume=0.985)
    assert planner.rank_plan_cap == int(3_819_168 * 0.985)

    # max_util_for_resume=0.994 is honored directly up to MAX_PLAN_CAP_UTIL (0.994).
    planner.configure_rank_capacity(3_858_560, 0.994)
    assert planner.rank_plan_cap == int(3_858_560 * 0.994)

    # Values above MAX_PLAN_CAP_UTIL (0.994) are clamped to 0.994.
    planner.configure_rank_capacity(3_858_560, 0.998)
    assert planner.rank_plan_cap == int(3_858_560 * 0.994)

    # Lower max_util_for_resume values are honored directly.
    planner.configure_rank_capacity(3_819_168, 0.950)
    assert planner.rank_plan_cap == int(3_819_168 * 0.950)

    # Non-finite or non-positive max_util_for_resume must return None instead of crashing int(...).
    planner.configure_rank_capacity(100_000, float("nan"))
    assert planner.rank_plan_cap is None
    planner.configure_rank_capacity(100_000, float("inf"))
    assert planner.rank_plan_cap is None
    planner.configure_rank_capacity(100_000, float("-inf"))
    assert planner.rank_plan_cap is None

    planner.reset_rank_capacity()
    assert planner.rank_plan_cap is None


def test_pooled_admission_holds_unfitted_and_handles_empty_plan_via_adp_router() -> None:
    planner = Ml4HbmAwareAdmissionPlanner(rank_hbm_tokens=1_000_000, max_util_for_resume=0.985)
    cap = planner.rank_plan_cap
    assert cap == 985_000

    router = _make_router(planner, tp_size=4)
    # Effective loads with 10 * 1536 OSL headroom: [815_360, 915_360, 965_360, 765_360].
    # Effective headrooms: [169_640, 69_640, 19_640, 219_640].
    states = _states([800_000, 900_000, 950_000, 750_000], [10, 10, 10, 10])
    # id=0 (600k) cannot fit; id=1 (150k) and id=2 (200k) fit; id=3 (60k) fits rank 1.
    queue = _gen_queue([600_000, 150_000, 200_000, 60_000])

    chosen, placement = router.pop_requests(
        queue, states, max_new_requests=16, max_num_active_requests=48
    )
    assert [item.id for item in chosen] == [1, 2, 3]
    # Largest-first: 200k -> rank 3, 150k -> rank 0, 60k -> rank 1.
    assert placement == {2: 3, 1: 0, 3: 1}
    assert [item.id for item in queue] == [0]
    assert router._kv_balance_skipped_rounds == {0: 1}

    # Next round: all ranks saturated for 600k -> plan == [] is legal and must not age skipped_rounds.
    saturated = _states([950_000, 960_000, 950_000, 950_000], [11, 11, 10, 11])
    chosen2, placement2 = router.pop_requests(
        queue, saturated, max_new_requests=16, max_num_active_requests=48
    )
    assert chosen2 == []
    assert placement2 == {}
    assert [item.id for item in queue] == [0]
    assert router._kv_balance_skipped_rounds == {0: 1}


def test_count_slack_tie_breaking_prevents_batch_skew() -> None:
    planner = Ml4HbmAwareAdmissionPlanner(rank_hbm_tokens=4_000_000, max_util_for_resume=0.985)
    assert planner.count_slack == 1

    # Equal counts [10, 10] with count_slack=1 (post-admission 11 <= 10+1): lower HBM load wins (rank 1).
    plan_within = planner.plan(
        candidate_tokens=[100_000],
        candidate_forced=[False],
        rank_tokens=[2_000_000, 1_000_000],
        rank_num_requests=[10, 10],
        max_requests_per_rank=48,
        max_new_requests=4,
        candidate_groups=[0],
    )
    assert plan_within == [(0, 1)]

    # Post-admission OBO boundary: counts [19, 20] with count_slack=1 (count_limit=20).
    # Admitting to rank 1 would make counts[1]+1 = 21 > 20 (excess=1), whereas rank 0 has 20 <= 20 (excess=0).
    plan_obo = planner.plan(
        candidate_tokens=[100_000],
        candidate_forced=[False],
        rank_tokens=[2_000_000, 1_000_000],
        rank_num_requests=[19, 20],
        max_requests_per_rank=48,
        max_new_requests=4,
        candidate_groups=[0],
    )
    assert plan_obo == [(0, 0)]

    # Verify explicit count_slack=2 also enforces post-admission (counts[r] + 1) - count_limit:
    # counts [10, 11] allows rank 1 (12 <= 12), while counts [10, 12] prefers rank 0 (13 > 12).
    planner_s2 = Ml4HbmAwareAdmissionPlanner(
        rank_hbm_tokens=4_000_000, max_util_for_resume=0.985, count_slack=2
    )
    assert planner_s2.plan(
        candidate_tokens=[100_000],
        candidate_forced=[False],
        rank_tokens=[2_000_000, 1_000_000],
        rank_num_requests=[10, 11],
        max_requests_per_rank=48,
        max_new_requests=4,
        candidate_groups=[0],
    ) == [(0, 1)]
    assert planner_s2.plan(
        candidate_tokens=[100_000],
        candidate_forced=[False],
        rank_tokens=[2_000_000, 1_000_000],
        rank_num_requests=[10, 12],
        max_requests_per_rank=48,
        max_new_requests=4,
        candidate_groups=[0],
    ) == [(0, 0)]

    # Identical (count_excess, effective_load, count) breaks deterministically by rank index.
    plan_tie = planner.plan(
        candidate_tokens=[100_000],
        candidate_forced=[False],
        rank_tokens=[1_000_000, 1_000_000, 1_000_000],
        rank_num_requests=[10, 10, 10],
        max_requests_per_rank=48,
        max_new_requests=4,
        candidate_groups=[0],
    )
    assert plan_tie == [(0, 0)]


def test_osl_headroom_per_request_guards_fit_and_preserves_oversized_fallback() -> None:
    planner = Ml4HbmAwareAdmissionPlanner(rank_hbm_tokens=1_000_000, max_util_for_resume=0.985)
    assert planner.osl_headroom_per_request == 768
    # cap = 985_000. Rank 0 has 20 active reqs -> 20 * 768 = 15_360 OSL headroom.
    # Raw load 900_000 + 80_000 = 980_000 <= 985_000, but effective load 915_360 + 80_000 = 995_360 > cap.
    plan_blocked = planner.plan(
        candidate_tokens=[80_000],
        candidate_forced=[False],
        rank_tokens=[900_000, 920_000],
        rank_num_requests=[20, 20],
        max_requests_per_rank=48,
        max_new_requests=4,
        candidate_groups=[0],
    )
    assert plan_blocked == []

    # A 69_000 prompt fits rank 0 (915_360 + 69_000 = 984_360 <= 985_000); a second 1_000 prompt in
    # the same round must account for the +768 OSL headroom of the newly admitted request
    # (984_360 + 768 + 1_000 = 986_128 > 985_000) and stay queued.
    plan_seq = planner.plan(
        candidate_tokens=[69_000, 1_000],
        candidate_forced=[False, False],
        rank_tokens=[900_000],
        rank_num_requests=[20],
        max_requests_per_rank=48,
        max_new_requests=4,
        candidate_groups=[0, 0],
    )
    assert plan_seq == [(0, 0)]

    # Oversized prompt (> cap) still checks loads[r] == 0 and admits onto an empty rank.
    plan_oversized = planner.plan(
        candidate_tokens=[1_048_576],
        candidate_forced=[False],
        rank_tokens=[100_000, 0],
        rank_num_requests=[1, 0],
        max_requests_per_rank=48,
        max_new_requests=4,
        candidate_groups=[0],
    )
    assert plan_oversized == [(0, 1)]


def test_forced_candidate_reserves_least_loaded_rank_and_prevents_starvation() -> None:
    planner = Ml4HbmAwareAdmissionPlanner(rank_hbm_tokens=3_819_168, max_util_for_resume=0.985)
    router = _make_router(planner, tp_size=4)
    # id=0 is a 700k prompt that has reached KV_BALANCE_MAX_SKIPPED_ROUNDS.
    queue = _gen_queue([700_000, 50_000, 50_000])
    router._kv_balance_skipped_rounds = {0: KV_BALANCE_MAX_SKIPPED_ROUNDS}

    # Least-loaded rank is rank 0 (3.2M); 3.2M + 700k > 3.76M cap -> rank 0 is reserved.
    # Peer ranks 1..3 remain work-conserving and absorb the 50k requests.
    states = _states([3_200_000, 3_400_000, 3_500_000, 3_550_000], [18, 18, 18, 18])
    chosen, placement = router.pop_requests(
        queue, states, max_new_requests=16, max_num_active_requests=48
    )
    assert [item.id for item in chosen] == [1, 2]
    assert 0 not in placement.values()
    assert set(placement.values()).issubset({1, 2, 3})
    assert [item.id for item in queue] == [0]

    # Once reserved rank 0 drains to 2.9M, the forced 700k prompt is admitted onto rank 0 immediately.
    drained = _states([2_900_000, 3_450_000, 3_550_000, 3_550_000], [16, 19, 19, 18])
    chosen2, placement2 = router.pop_requests(
        queue, drained, max_new_requests=16, max_num_active_requests=48
    )
    assert [item.id for item in chosen2] == [0]
    assert placement2 == {0: 0}
    assert len(queue) == 0


def test_oversized_prompt_admits_onto_empty_rank_without_deadlock() -> None:
    planner = Ml4HbmAwareAdmissionPlanner(rank_hbm_tokens=1_000_000, max_util_for_resume=0.985)
    router = _make_router(planner, tp_size=4)
    # Prompt exceeds rank_plan_cap (985k).
    queue = _gen_queue([1_048_576])

    # While every rank is non-empty, oversized prompt stays queued (plan=[]).
    busy = _states([100_000, 200_000, 300_000, 400_000], [1, 1, 1, 1])
    chosen, placement = router.pop_requests(
        queue, busy, max_new_requests=4, max_num_active_requests=48
    )
    assert chosen == [] and placement == {}
    assert [item.id for item in queue] == [0]

    # Once rank 2 drains to loads[2] == 0, oversized prompt is admitted onto rank 2 (0 deadlock).
    one_empty = _states([100_000, 200_000, 0, 400_000], [1, 1, 0, 1])
    chosen2, placement2 = router.pop_requests(
        queue, one_empty, max_new_requests=4, max_num_active_requests=48
    )
    assert [item.id for item in chosen2] == [0]
    assert placement2 == {0: 2}
    assert len(queue) == 0


def test_admission_groups_and_cross_rank_determinism() -> None:
    planner = Ml4HbmAwareAdmissionPlanner(rank_hbm_tokens=1_000_000, max_util_for_resume=0.985)
    kwargs = dict(
        candidate_tokens=[800_000, 100_000, 50_000, 50_000],
        candidate_forced=[False, False, False, False],
        rank_tokens=[500_000, 600_000, 700_000, 800_000],
        rank_num_requests=[10, 10, 10, 10],
        max_requests_per_rank=48,
        max_new_requests=8,
        candidate_groups=[0, 0, 1, 1],
    )
    # Candidate 0 (group 0, 800k) cannot fit -> group 1 (candidates 2, 3) must not jump ahead.
    plan = planner.plan(**kwargs)
    assert plan == [(1, 0)]

    # 8 independent rank instances produce byte-identical plans with zero collectives.
    plans = [
        Ml4HbmAwareAdmissionPlanner(rank_hbm_tokens=1_000_000, max_util_for_resume=0.985).plan(
            **kwargs
        )
        for _ in range(8)
    ]
    assert all(p == plan for p in plans)


def test_runtime_hooks_and_perf_cache_manager_registration_gating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dep_graph = build_dep_runtime_hooks(
        SimpleNamespace(local_rank=0, enable_attention_dp=True),
        use_cuda_graph=True,
        perf_hooks=True,
    )
    assert dep_graph.kv_cache_manager_cls is MistralLarge4PerfCacheManager
    planner = dep_graph.kv_balanced_admission_planner
    assert isinstance(planner, Ml4HbmAwareAdmissionPlanner)
    assert planner.rank_hbm_tokens is None

    dep_eager = build_dep_runtime_hooks(
        SimpleNamespace(local_rank=0, enable_attention_dp=True),
        use_cuda_graph=False,
        perf_hooks=True,
    )
    assert dep_eager.kv_balanced_admission_planner is None
    assert (
        build_tp_runtime_hooks(
            SimpleNamespace(local_rank=0), perf_hooks=True
        ).kv_balanced_admission_planner
        is None
    )
    assert (
        build_tep_runtime_hooks(
            SimpleNamespace(local_rank=0), perf_hooks=True
        ).kv_balanced_admission_planner
        is None
    )

    def _fake_mgr(*, is_estimating: bool, enable_block_reuse: bool, blocks: int, max_util: float):
        mgr = object.__new__(MistralLarge4PerfCacheManager)
        mgr.is_estimating_kv_cache = is_estimating
        mgr.enable_block_reuse = enable_block_reuse
        mgr.max_num_blocks = blocks
        mgr.tokens_per_block = 32
        mgr.kv_cache_manager_py_config = SimpleNamespace(max_util_for_resume=max_util)
        mgr._registered_hbm_planners = ()
        mgr._maybe_register_hbm_admission_capacity()
        return mgr

    # Pass-1 estimation must NOT register capacity.
    _fake_mgr(is_estimating=True, enable_block_reuse=False, blocks=32_768, max_util=0.985)
    assert planner.rank_hbm_tokens is None

    # Block-reuse enabled (CTX/Agg) must NOT register capacity.
    _fake_mgr(is_estimating=False, enable_block_reuse=True, blocks=119_349, max_util=0.985)
    assert planner.rank_hbm_tokens is None

    # Pass-2 non-estimating disagg-GEN MUST register exact rank_hbm_tokens & max_util_for_resume.
    gen_mgr = _fake_mgr(
        is_estimating=False, enable_block_reuse=False, blocks=119_349, max_util=0.985
    )
    assert planner.rank_hbm_tokens == 119_349 * 32
    assert planner.max_util_for_resume == pytest.approx(0.985)
    assert planner.rank_plan_cap == int(119_349 * 32 * 0.985)

    # Manager shutdown resets registered planners and clears tracked conversation IDs.
    base_shutdown_calls: list[object] = []
    monkeypatch.setattr(
        MistralLarge4PerfCacheManager.__mro__[1],
        "shutdown",
        lambda self: base_shutdown_calls.append(self),
        raising=False,
    )
    gen_mgr._ml4_seen_conv_ids = {"conv-shutdown": None}
    gen_mgr.shutdown()
    assert planner.rank_hbm_tokens is None
    assert gen_mgr._registered_hbm_planners == ()
    assert gen_mgr._ml4_seen_conv_ids == {}
    assert base_shutdown_calls == [gen_mgr]
