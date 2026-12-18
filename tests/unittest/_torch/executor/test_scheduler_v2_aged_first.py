# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for the default-off aged-first context admission of KVCacheV2Scheduler.

``TRTLLM_SCHED_CTX_AGED_FIRST=1`` (with the started-context bound ``TRTLLM_SCHED_MAX_STARTED_CTX`` > 0): a first chunk
that has waited ``TRTLLM_SCHED_CTX_AGED_FIRST_PASSES`` passes without context tokens is tried ahead of the one-chunk
turns and the started contexts, oldest first; it still needs a start slot, except one aged start per rank over the
bound (``TRTLLM_SCHED_CTX_AGED_OVER_BOUND``, default 1). No GPU required.
"""

import pytest
from test_scheduler_v2_started_ctx_bound import (
    PagePool,
    _started,
    make_ctx_request,
    make_scheduler,
    num_started,
    simulate,
)

pytestmark = pytest.mark.cpu_only

_BOUND = "TRTLLM_SCHED_MAX_STARTED_CTX"
_SHARE = "TRTLLM_SCHED_STARTED_CTX_SHARE"
_AGED = "TRTLLM_SCHED_CTX_AGED_FIRST"
_PASSES = "TRTLLM_SCHED_CTX_AGED_FIRST_PASSES"
_OVER = "TRTLLM_SCHED_CTX_AGED_OVER_BOUND"
_ENVS = (
    _BOUND,
    _SHARE,
    _AGED,
    _PASSES,
    _OVER,
    "TRTLLM_SCHED_PREFILL_DECODE_INTERVAL",
    "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST",
    "TRTLLM_SCHED_SPF_MAX_WAIT_PASSES",
    "TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES",
    "TRTLLM_SCHED_ADMISSION_DIAG",
    "TLLM_SCHEDULER_DISABLE_BLOCKED_CTX_SKIP",
    "TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN",
    "TLLM_V2_CTX_COST_KV_OFFSET",
    "TLLM_V2_CTX_COST_KV_DEPTH_THRESHOLD",
    "TLLM_V2_CTX_COST_PER_CHUNK_DEPTH_TOKENS",
    "TLLM_V2_CTX_COST_HOL_FLOOR_TOKENS",
    "TLLM_V2_CTX_COST_DYNAMIC",
)


@pytest.fixture
def env(monkeypatch):
    for name in _ENVS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _set(env, bound="1", share="0.25", aged=None, passes=None, over=None):
    env.setenv(_BOUND, bound)
    if share is not None:
        env.setenv(_SHARE, share)
    if aged is not None:
        env.setenv(_AGED, aged)
    if passes is not None:
        env.setenv(_PASSES, str(passes))
    if over is not None:
        env.setenv(_OVER, over)


def _advance(out):
    """Apply one pass's context chunks like the executor; returns the requests that finished their prompt."""
    done = []
    for r in out.context_requests:
        r.context_current_position += r.context_chunk_size
        r.context_remaining_length -= r.context_chunk_size
        r.is_first_context_chunk = False
        if r.context_remaining_length == 0:
            done.append(r)
    return done


def _starvation_run(
    env, steps, budget=1_000, longs=(3_000,), turn_len=300, turns_per_pass=4, giant_left=50_000
):
    """A started giant prompt holds the only start slot; long first chunks wait behind a stream of one-chunk turns.

    Returns per step the ids scheduled (in order) and the requests, so callers can check who started when.
    """
    sched = make_scheduler(PagePool(10_000_000).mgr, budget)
    giant = _started(0, giant_left, prompt_len=giant_left + 10_000)
    long_reqs = [make_ctx_request(1 + i, n) for i, n in enumerate(longs)]
    next_id = [100]

    def turn():
        r = make_ctx_request(next_id[0], turn_len)
        next_id[0] += 1
        return r

    turns = [turn() for _ in range(turns_per_pass)]
    trace = []
    for _ in range(steps):
        active = [giant, *[r for r in long_reqs if r.context_remaining_length > 0], *turns]
        out = sched.schedule_request(active, set())
        trace.append([r.py_request_id for r in out.context_requests])
        for r in _advance(out):
            if r in turns:
                turns.remove(r)
                turns.append(turn())
    return trace, giant, long_reqs, sched


def _first_step(trace, rid):
    return next((i for i, ids in enumerate(trace) if rid in ids), None)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class TestConfiguration:
    def test_off_by_default(self, env):
        _set(env)
        assert make_scheduler(PagePool(100).mgr, 64)._aged_first_passes == 0

    def test_on_with_default_threshold(self, env):
        _set(env, aged="1")
        sched = make_scheduler(PagePool(100).mgr, 64)
        assert sched._aged_first_passes == 20
        assert sched._aged_over_bound is True

    def test_custom_threshold_and_strict_bound(self, env):
        _set(env, aged="1", passes=7, over="0")
        sched = make_scheduler(PagePool(100).mgr, 64)
        assert sched._aged_first_passes == 7
        assert sched._aged_over_bound is False

    def test_ignored_without_the_bound(self, env):
        env.setenv(_AGED, "1")
        assert make_scheduler(PagePool(100).mgr, 64)._aged_first_passes == 0

    @pytest.mark.parametrize("value", ["0", "-1", "x"])
    def test_invalid_threshold_rejected(self, env, value):
        _set(env, aged="1", passes=value)
        with pytest.raises(ValueError, match=_PASSES):
            make_scheduler(PagePool(100).mgr, 64)

    def test_invalid_over_bound_rejected(self, env):
        _set(env, aged="1", over="2")
        with pytest.raises(ValueError, match=_OVER):
            make_scheduler(PagePool(100).mgr, 64)


# ---------------------------------------------------------------------------
# 1. Off (and on with a threshold never reached) leaves every decision unchanged
# ---------------------------------------------------------------------------

_WORKLOAD = dict(
    device_pages=4_000,
    max_num_tokens=256,
    prompt_lens=(3_000, 2_500, 4_000, 150),
    gen_len=400,
    concurrency=8,
    passes=1_500,
    stall_iters=200,
)


@pytest.mark.parametrize("spf", [None, "1"])
def test_off_and_unreached_threshold_give_identical_decisions(env, spf):
    _set(env, bound="1")
    if spf:
        env.setenv("TRTLLM_SCHED_SHORTEST_PREFILL_FIRST", spf)
    off = simulate(**_WORKLOAD)
    env.setenv(_AGED, "0")
    zero = simulate(**_WORKLOAD)
    env.setenv(_AGED, "1")
    env.setenv(_PASSES, "1000000")
    never = simulate(**_WORKLOAD)
    assert off["trace"] == zero["trace"] == never["trace"]


# ---------------------------------------------------------------------------
# 2. An aged multi-chunk first chunk goes first
# ---------------------------------------------------------------------------


class TestAgedMultiChunk:
    def test_without_the_knob_the_long_prompt_starves(self, env):
        _set(env)
        trace, _, (long_req,), _ = _starvation_run(env, steps=30)
        assert _first_step(trace, long_req.py_request_id) is None

    def test_aged_long_prompt_goes_first_after_the_threshold(self, env):
        _set(env, aged="1", passes=4)
        trace, giant, (long_req,), _ = _starvation_run(env, steps=12)
        step = _first_step(trace, long_req.py_request_id)
        # The clock starts at the first pass that sees it waiting (pass 1); aged at pass 1 + 4.
        assert step == 4
        assert trace[step][0] == long_req.py_request_id
        # It started over the bound (the giant holds the only slot) and the turns are served again after it.
        assert num_started([giant, long_req]) == 2
        assert any(rid >= 100 for rid in trace[step + 1])

    def test_aged_request_gets_at_least_the_budget_it_fits(self, env):
        _set(env, aged="1", passes=2)
        trace, _, (long_req,), _ = _starvation_run(env, steps=4, budget=1_000)
        assert _first_step(trace, long_req.py_request_id) == 2
        assert long_req.context_current_position >= 1_000 or long_req.context_remaining_length == 0


# ---------------------------------------------------------------------------
# 3. An aged one-chunk turn goes ahead of smaller ones
# ---------------------------------------------------------------------------


def test_aged_one_chunk_turn_goes_ahead_of_smaller_turns(env):
    _set(env, bound="2", aged="1", passes=3)
    sched = make_scheduler(PagePool(10_000_000).mgr, 1_000)
    big = make_ctx_request(1, 700)
    next_id = [100]
    small = [make_ctx_request(next_id[0] + i, 100) for i in range(12)]
    next_id[0] += 12
    served_at = None
    for step in range(8):
        out = sched.schedule_request([big, *small], set())
        ids = [r.py_request_id for r in out.context_requests]
        if 1 in ids:
            served_at = step
            assert ids[0] == 1
            break
        for r in _advance(out):
            small.remove(r)
            small.append(make_ctx_request(next_id[0], 100))
            next_id[0] += 1
    assert served_at == 3


def test_without_the_knob_the_bigger_turn_waits(env):
    _set(env, bound="2")
    sched = make_scheduler(PagePool(10_000_000).mgr, 1_000)
    big = make_ctx_request(1, 700)
    next_id = [100]
    small = [make_ctx_request(next_id[0] + i, 100) for i in range(12)]
    next_id[0] += 12
    for _ in range(8):
        out = sched.schedule_request([big, *small], set())
        assert 1 not in [r.py_request_id for r in out.context_requests]
        for r in _advance(out):
            small.remove(r)
            small.append(make_ctx_request(next_id[0], 100))
            next_id[0] += 1


# ---------------------------------------------------------------------------
# 4. At most one aged start over the bound per rank
# ---------------------------------------------------------------------------


class TestOverBound:
    def test_only_one_aged_start_over_the_bound(self, env):
        _set(env, aged="1", passes=2)
        trace, giant, (a, b), sched = _starvation_run(env, steps=6, longs=(30_000, 30_000))
        sa, sb = _first_step(trace, a.py_request_id), _first_step(trace, b.py_request_id)
        assert sa == 2 and sb is None
        assert num_started([giant, a, b]) == 2
        assert sched._aged_over_ids == {a.py_request_id}

    def test_strict_bound_never_starts_over_it(self, env):
        _set(env, aged="1", passes=2, over="0")
        trace, _, (long_req,), _ = _starvation_run(env, steps=12)
        assert _first_step(trace, long_req.py_request_id) is None

    def test_over_bound_slot_frees_when_the_prefill_finishes(self, env):
        # Shortest-prefill-first on (as in serving): started contexts by remaining prompt, so the aged
        # request finishes ahead of the giant and hands its over-bound slot to the next aged request.
        _set(env, aged="1", passes=2)
        env.setenv("TRTLLM_SCHED_SHORTEST_PREFILL_FIRST", "1")
        trace, giant, (a, b), sched = _starvation_run(
            env, steps=30, longs=(2_000, 2_000), budget=1_000
        )
        sa, sb = _first_step(trace, a.py_request_id), _first_step(trace, b.py_request_id)
        assert sa == 2
        assert sb is not None and sb > sa
        assert a.context_remaining_length == 0
        assert giant.context_remaining_length > 0


# ---------------------------------------------------------------------------
# 5. The clock: in-flight first chunks do not age; it restarts after admission
# ---------------------------------------------------------------------------


def test_in_flight_first_chunk_does_not_age(env):
    _set(env, aged="1", passes=3)
    sched = make_scheduler(PagePool(10_000_000).mgr, 1_000)
    req = make_ctx_request(7, 300)
    for _ in range(5):
        sched.schedule_request([req], {7})
    assert 7 not in sched._aged_waiting_since
    out = sched.schedule_request([req], set())
    # Five in-flight passes did not count: on its first waiting pass it is not aged, and it is admitted normally.
    assert sched._aged_this_pass == set()
    assert [r.py_request_id for r in out.context_requests] == [7]


def test_clock_is_dropped_once_admitted(env):
    _set(env, aged="1", passes=2)
    trace, _, (long_req,), sched = _starvation_run(env, steps=4)
    assert _first_step(trace, long_req.py_request_id) == 2
    assert long_req.py_request_id not in sched._aged_waiting_since


# ---------------------------------------------------------------------------
# 6. Closed loop under page pressure: no deadlock, bound + 1 at most
# ---------------------------------------------------------------------------

_DEADLOCK = dict(
    device_pages=4_000,
    max_num_tokens=256,
    prompt_lens=(3_000, 2_500, 4_000, 150),
    gen_len=400,
    concurrency=8,
    passes=4_000,
    stall_iters=200,
)


@pytest.mark.parametrize("backoff", [None, "4"])
@pytest.mark.parametrize("share", [None, "0.25"])
def test_soak_no_deadlock(env, backoff, share):
    _set(env, bound="1", share=share, aged="1", passes=3)
    if backoff:
        env.setenv("TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES", backoff)
    result = simulate(**_DEADLOCK)
    # Safety, not throughput: no deadlock, at most one start over the bound, and the loop keeps completing requests.
    # (Aging trades completions of the short prompts for progress of the long ones, so the bound-only completion
    # count of this toy is not a target.)
    assert not result["deadlock"]
    assert result["max_started"] <= 2
    assert result["completed"] >= 1


def test_soak_strict_bound_keeps_the_bound(env):
    _set(env, bound="1", aged="1", passes=3, over="0")
    result = simulate(**_DEADLOCK)
    assert not result["deadlock"]
    assert result["max_started"] <= 1


# ---------------------------------------------------------------------------
# 7. Equal-cost chunking: an aged chunk is priced into the same ledger
# ---------------------------------------------------------------------------


def test_aged_chunk_is_charged_to_the_cost_budget(env):
    _set(env, aged="1", passes=2)
    k, t, budget = 1_000, 500, 1_000
    env.setenv("TLLM_V2_CTX_COST_KV_OFFSET", str(k))
    env.setenv("TLLM_V2_CTX_COST_KV_DEPTH_THRESHOLD", str(t))
    trace, giant, (long_req,), sched = _starvation_run(
        env, steps=3, budget=budget, giant_left=50_000
    )
    assert sched._cost_chunking_enabled
    step = _first_step(trace, long_req.py_request_id)
    assert step == 2 and trace[step][0] == long_req.py_request_id
    # Replay the aged pass's ledger: the aged first chunk at depth 0, then whatever else ran, never above B
    # (no head-of-line floor needed: the aged chunk is first and fits).
    cap = (k + t) * budget
    assert sched._ctx_cost_budget == cap
    assert long_req.context_current_position * (k + 0) <= cap


def test_no_over_bound_start_right_after_a_page_refusal(env):
    """Under page pressure the bound stays strict: a recent refusal blocks the over-bound start."""
    _set(env, aged="1", passes=2)
    sched_holder = {}
    real = make_scheduler

    def patched(mgr, budget, *a, **k):
        sched = real(mgr, budget, *a, **k)
        sched._aged_refusal_pass = 1 << 30  # a refusal "now" for every pass of the run
        sched_holder["s"] = sched
        return sched

    import test_scheduler_v2_aged_first as me

    env.setattr(me, "make_scheduler", patched)
    trace, _, (long_req,), _ = _starvation_run(env, steps=10)
    assert _first_step(trace, long_req.py_request_id) is None
    assert sched_holder["s"]._aged_over_ids == set()
