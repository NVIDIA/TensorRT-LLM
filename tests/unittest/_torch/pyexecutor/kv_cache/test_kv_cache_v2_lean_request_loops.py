# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KVCacheV2Scheduler lean generation loop (RuntimeHooks.lean_request_loops): over random batches it schedules exactly
as the general loop, with the same lists, budgets, KV cache manager calls and lost-KV handling."""

import random
from unittest.mock import Mock

import pytest
from _torch.pyexecutor.kv_cache.test_kv_cache_v2_scheduler import (
    GEN_TO_COMPLETE,
    make_ctx_request,
    make_disagg_request,
    make_encoder_request,
    make_gen_request,
    make_kv_cache_manager,
    make_scheduler,
)

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2
from tensorrt_llm.runtime.kv_cache_manager_v2 import RemoteMemError

pytestmark = pytest.mark.cpu_only

NUM_SEEDS = 300
PASSES = 4


def _scenario(seed):
    """A random batch and pool: mostly plain decodes of varied draft length, with requests the lean path hands to the
    general body, an allocator that runs out of pages, eviction, deferred closes and a lost remote cache level."""
    rng = random.Random(seed)
    kinds = []
    for request_id in range(rng.randint(1, 24)):
        kind = rng.choices(
            ("gen", "gen_none", "ctx", "disagg", "enc", "done"), (14, 2, 2, 2, 1, 1)
        )[0]
        kinds.append((request_id, kind, rng.randint(0, 4)))
    return dict(
        kinds=kinds,
        # Pages each request already holds, which eviction and recompute pause can free.
        resident={request_id: rng.randint(0, 6) for request_id, _, _ in kinds},
        # Requests whose cache a previous pass suspended (its pages still on GPU).
        suspended=frozenset(rid for rid, _, _ in kinds if rng.random() < 0.15),
        pool=rng.randint(0, 40),
        max_num_tokens=rng.choice((None, 8, 20, 64, 1024)),
        max_batch_size=rng.choice((2, 5, 16, 100)),
        can_evict=rng.random() < 0.5,
        has_tier_below=rng.random() < 0.7,
        flush_frees=rng.random() < 0.3,
        lost=(rng.randrange(24), rng.randrange(PASSES)) if rng.random() < 0.2 else None,
        inflight=frozenset(rng.sample(range(24), 2)) if rng.random() < 0.15 else frozenset(),
        recompute=rng.random() < 0.5,
        # From ENCODER_INIT, as an encoder-decoder model schedules: encoder and generation-init requests are in
        # the schedulable range and the lean path must still hand them to the general body.
        from_encoder=rng.random() < 0.3,
        # A suspended cache whose pages fit resumes and stays active when its growth is refused, as the real
        # manager leaves it for the retry ladder.
        temp_resume=rng.random() < 0.5,
    )


def _requests(kinds):
    requests = []
    for request_id, kind, draft_len in kinds:
        if kind == "ctx":
            requests.append(make_ctx_request(request_id, 50 + draft_len))
        elif kind == "disagg":
            requests.append(make_disagg_request(request_id, num_draft_tokens=draft_len))
        elif kind == "enc":
            requests.append(make_encoder_request(request_id, 30 + draft_len))
        else:
            request = make_gen_request(request_id, num_draft_tokens=draft_len)
            if kind == "gen_none":
                request.py_draft_tokens = None
            elif kind == "done":
                request.state_value = GEN_TO_COMPLETE
            requests.append(request)
    return requests


def _run(scenario, lean, monkeypatch):
    """Schedule PASSES passes; record each pass's lists and budget, and every manager call."""
    pool = {"free": scenario["pool"], "pass": 0}
    held = dict(scenario["resident"])
    off_gpu = set()
    calls = []

    def try_allocate_generation(req):
        rid = req.py_request_id
        calls.append(("try_allocate_generation", rid))
        if scenario["lost"] == (rid, pool["pass"]):
            raise RemoteMemError("remote cache level failed")
        need = 1 + len(req.py_draft_tokens or ())
        resume = held.get(rid, 0) if rid in off_gpu else 0
        if resume + need > pool["free"]:
            if scenario["temp_resume"] and resume <= pool["free"]:
                mgr.kv_cache_map[rid].is_active = True
                off_gpu.discard(rid)
                pool["free"] -= resume
            return False
        mgr.kv_cache_map[rid].is_active = True
        off_gpu.discard(rid)
        pool["free"] -= resume + need
        held[rid] = held.get(rid, 0) + need
        return True

    mgr = make_kv_cache_manager(
        try_allocate_generation_fn=try_allocate_generation,
        can_evict=scenario["can_evict"],
        has_cache_tier_below_gpu=scenario["has_tier_below"],
    )
    # Every request runs at max_beam_width 1, the precondition of the lean path.
    mgr.max_beam_width = 1
    for rid in scenario["suspended"]:
        mgr.kv_cache_map[rid].is_active = False

    def flush_deferred_closes():
        calls.append(("flush_deferred_closes",))
        if scenario["flush_frees"] and pool["free"] < 4:
            pool["free"] += 4
            return True
        return False

    def suspend_request(req):
        rid = req.py_request_id
        calls.append(("suspend_request", rid))
        if scenario["can_evict"]:
            mgr.kv_cache_map[rid].is_active = False
            if scenario["has_tier_below"] and rid not in off_gpu:
                off_gpu.add(rid)
                pool["free"] += held.get(rid, 0)

    def free_resources(req):
        rid = req.py_request_id
        calls.append(("free_resources", rid))
        pages = held.pop(rid, 0)
        if rid not in off_gpu:
            pool["free"] += pages
        off_gpu.discard(rid)

    mgr.flush_deferred_closes.side_effect = flush_deferred_closes
    mgr.suspend_request.side_effect = suspend_request
    mgr.free_resources.side_effect = free_resources
    mgr.revert_allocate_generation.side_effect = lambda req: calls.append(
        ("revert_allocate_generation", req.py_request_id)
    )
    wide = {}
    if scenario["from_encoder"]:
        wide = dict(
            no_schedule_until_state=LlmRequestState.ENCODER_INIT,
            cross_kv_cache_manager=make_kv_cache_manager(),
        )
    sched = make_scheduler(
        mgr,
        max_batch_size=scenario["max_batch_size"],
        max_num_tokens=scenario["max_num_tokens"],
        enable_recompute_pause=scenario["recompute"],
        **wide,
    )
    if lean:
        sched.enable_lean_request_loops()
    assert sched._lean_generation is lean

    budgets = []
    real_budget = scheduler_v2.BudgetTracker

    def recording_budget(*args, **kwargs):
        budget = real_budget(*args, **kwargs)
        budgets.append(budget)
        return budget

    monkeypatch.setattr(scheduler_v2, "BudgetTracker", recording_budget)
    requests = _requests(scenario["kinds"])
    inflight = {req.request_id for req in requests if req.request_id in scenario["inflight"]}
    transcript = []
    for step in range(PASSES):
        pool["pass"] = step
        try:
            out = sched.schedule_request(requests, inflight)
        except RemoteMemError as error:
            transcript.append(("raised", type(error).__name__))
            break
        budget = budgets[-1]
        transcript.append(
            (
                [r.py_request_id for r in out.generation_requests],
                [r.py_request_id for r in out.context_requests],
                [r.py_request_id for r in out.paused_requests],
                [r.py_request_id for r in out.recompute_paused_requests],
                [r.py_request_id for r in out.fitting_disagg_gen_init_requests],
                [r.py_request_id for r, _ in sched.take_lost_kv_requests()],
                (budget.num_tokens, budget.num_requests),
                sched._short_manager is mgr,
                sched._lost_kv_error is None,
                sorted(
                    (rid, bool(cache.is_active))
                    for rid, cache in mgr.kv_cache_map.items()
                    if isinstance(rid, int)
                ),
            )
        )
        # A scheduled decode leaves the batch now and then, freeing its pages.
        if out.generation_requests:
            gone = out.generation_requests[0]
            requests = [r for r in requests if r is not gone]
            free_resources(gone)
    monkeypatch.setattr(scheduler_v2, "BudgetTracker", real_budget)
    return transcript, calls


@pytest.mark.parametrize("seed", range(NUM_SEEDS))
def test_lean_generation_loop_matches_general_loop(seed, monkeypatch):
    scenario = _scenario(seed)
    general = _run(scenario, lean=False, monkeypatch=monkeypatch)
    lean = _run(scenario, lean=True, monkeypatch=monkeypatch)
    assert lean == general


def _temporary_resume_pass(lean, lost):
    """One pass without a draft pool: decode 0 fits; suspended decode 1 resumes and its growth is refused, or its
    resume hits a lost remote cache level."""

    def alloc(req):
        if req.py_request_id != 1:
            return True
        if lost:
            raise RemoteMemError("remote cache level failed")
        mgr.kv_cache_map[1].is_active = True
        return False

    mgr = make_kv_cache_manager(can_evict=True, try_allocate_generation_fn=alloc)
    mgr.max_beam_width = 1
    mgr.flush_deferred_closes.return_value = False
    mgr.suspend_request.side_effect = lambda req: setattr(
        mgr.kv_cache_map[req.py_request_id], "is_active", False
    )
    mgr.kv_cache_map[1].is_active = False
    sched = make_scheduler(mgr, max_num_tokens=1000, enable_recompute_pause=False)
    if lean:
        sched.enable_lean_request_loops()
    out = sched.schedule_request([make_gen_request(0), make_gen_request(1)], set())
    return (
        [r.py_request_id for r in out.generation_requests],
        [r.py_request_id for r in out.paused_requests],
        [r.py_request_id for r, _ in sched.take_lost_kv_requests()],
        [c.args[0].py_request_id for c in mgr.suspend_request.call_args_list],
        sched._failed_gen_was_active,
        mgr.is_request_active(1),
    )


@pytest.mark.parametrize("lost", [False, True], ids=["refused_growth", "lost_remote_level"])
def test_lean_generation_keeps_the_failed_admission_state(lost):
    """A suspended cache that fails admission was not active before it: both paths roll a temporary resume back
    instead of reporting a self-eviction."""
    general = _temporary_resume_pass(lean=False, lost=lost)
    assert general[0] == [0] and general[4] is False
    if not lost:
        assert general[1] == [] and general[3] == [1]
    assert _temporary_resume_pass(lean=True, lost=lost) == general


def _draft_pool_pass(lean):
    mgr = make_kv_cache_manager()
    draft = make_kv_cache_manager()
    mgr.max_beam_width = 1
    draft.admit_mirror = Mock(side_effect=lambda req: req.py_request_id != 1)
    sched = make_scheduler(mgr, draft_kv_cache_manager=draft)
    if lean:
        sched.enable_lean_request_loops()
    out = sched.schedule_request([make_gen_request(i, num_draft_tokens=2) for i in range(3)], set())
    return (
        [r.py_request_id for r in out.generation_requests],
        [r.py_request_id for r in out.paused_requests],
        [c.args[0].py_request_id for c in mgr.try_allocate_generation.call_args_list],
        [c.args[0].py_request_id for c in mgr.revert_allocate_generation.call_args_list],
        [c.args[0].py_request_id for c in draft.admit_mirror.call_args_list],
        sched._short_manager is draft,
    )


def test_lean_generation_keeps_the_draft_pool_admission():
    """With a draft pool the lean path admits through _try_allocate_generation, as the general body does: a refused
    mirror rolls the target growth back and runs the same ladder."""
    general = _draft_pool_pass(lean=False)
    assert general[0][:1] == [0] and 1 in general[3]
    assert _draft_pool_pass(lean=True) == general
