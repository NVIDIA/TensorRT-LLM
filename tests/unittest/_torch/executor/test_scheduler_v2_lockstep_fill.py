# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for the lockstep stop-reason counter of KVCacheV2Scheduler.

Under attention DP every rank steps in lockstep and the ranks already allgather a per-pass fill estimate
(``TLLM_V2_CTX_COST_DYNAMIC``); M = the largest gathered estimate (capped by the pass budget) is the step's planned
maximum. Covered: the always-on counter: a pass whose own context cost is below 0.9 x M while context work waits is
attributed to the first waiting request's stop reason (started bound, token budget, cost budget, a parked connector
load), the INFO line, and decision-neutrality (same scheduled set and chunks with the counter as without it).

Drives the real KVCacheV2Scheduler with the equal-cost tests' manager / request stand-ins. No GPU required.
"""

import random
from unittest.mock import Mock, patch

import pytest
from test_scheduler_v2_equal_cost import (  # noqa: F401  (shared fixtures and stand-ins)
    CONTEXT_INIT,
    GEN_IN_PROGRESS,
    GLM,
    advance,
    deep_req,
    env,
    make_ctx_request,
    make_manager,
    make_scheduler,
)
from test_scheduler_v2_page_budget import gpu_only_layout

pytestmark = pytest.mark.cpu_only

DYN = "TLLM_V2_CTX_COST_DYNAMIC"
BOUND = "TRTLLM_SCHED_MAX_STARTED_CTX"
SHARE = "TRTLLM_SCHED_STARTED_CTX_SHARE"
K, T, MNT, UNIT_TOKENS = 140000, 64000, 8192, 64
B = (K + T) * MNT  # static cost budget
UNIT = 1.0e6  # FILL_COST_UNIT


@pytest.fixture
def fenv(env):  # noqa: F811  (pytest fixture)
    for name in (
        DYN,
        "TRTLLM_SCHED_CTX_AGED_FIRST",
        "TRTLLM_SCHED_CONNECTOR_AWARE_ESTIMATE",
    ):
        env.delenv(name, raising=False)
    env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "1")  # a GPU-only pool is page-budgeted
    return env


def sched(env, dynamic=True, bound=None, share=None, reuse=None, pages=None):  # noqa: F811  (pytest fixture)
    """A scheduler on the equal-cost stand-in manager; with *pages* a GPU-only pool with that many free pages, so the
    page budget is on."""
    env.apply(GLM)
    for name, value in ((DYN, dynamic),):
        if value:
            env.setenv(name, "1")
        else:
            env.delenv(name, raising=False)
    for name, value in ((BOUND, bound), (SHARE, share)):
        if value is None:
            env.delenv(name, raising=False)
        else:
            env.setenv(name, str(value))
    mgr = make_manager(reuse=reuse)
    if pages is not None:
        gpu_only_layout(mgr, {0: pages})
    s = make_scheduler(mgr, max_num_tokens=MNT, chunk_unit=UNIT_TOKENS)
    assert s._ctx_page_budget_on is (pages is not None)
    s._lockstep_log_s = 1e9  # keep the window counters for inspection
    return s


def gathered_max(m_units):
    """A gathered list whose max is *m_units* (queue-limited: no B* lowering)."""
    return [(m_units, 2), (1, 2)]


def chunks(out):
    return sorted((r.py_request_id, r.context_chunk_size) for r in out.context_requests)


def own_cost(out, starts):
    return sum((K + starts[r.py_request_id]) * r.context_chunk_size for r in out.context_requests)


def held_queue():
    """One started context (2,000 tokens left, depth 0) and three cold first chunks of 50,000 tokens."""
    started = deep_req(1, 0, remaining=2000)
    fresh = [make_ctx_request(i, 50000) for i in (2, 3, 4)]
    return [started, *fresh]


# ---------------------------------------------------------------------------
# (1) the stop-reason counter
# ---------------------------------------------------------------------------


def test_counter_started_bound(fenv):
    s = sched(fenv, bound=1)
    s.set_pass_cost_budget(gathered_max(800))  # M = 8e8; own = 140000 * 2000 = 2.8e8 < 0.9 M
    out = s.schedule_request(held_queue(), set())
    assert chunks(out) == [(1, 2000)]
    st = s._lockstep_stats
    assert st["ctx_passes"] == 1 and st["below"] == 1 and st["started_bound"] == 1
    assert sum(st[why] for why in s.LOCKSTEP_REASONS) == 1
    assert st["own_over_max"] == pytest.approx(2.8e8 / 8e8)


def test_counter_token_budget(fenv):
    s = sched(fenv)
    s.set_pass_cost_budget(
        gathered_max(int(B // UNIT))
    )  # M = B; own = 140000 * 8192 = 1.147e9 < 0.9 B
    started = deep_req(1, 0, remaining=20000)
    out = s.schedule_request([started, make_ctx_request(2, 20000)], set())
    assert chunks(out) == [(1, MNT)]
    st = s._lockstep_stats
    assert st["below"] == 1 and st["token_budget"] == 1


def test_counter_cost_budget_under_bstar(fenv):
    s = sched(fenv)
    # One cost-limited rank and a token-limited one at 1.3e9: B* = 1.3e9, and M = B* (capped by the pass budget).
    assert s.set_pass_cost_budget([(int(B // UNIT), 0), (1300, 1)]) == 1300 * UNIT
    out = s.schedule_request(
        [deep_req(1, 0, remaining=4000), deep_req(2, 9_000_000), deep_req(3, 9_000_000)], set()
    )
    # 4000 at depth 0 (5.6e8), then 64 tokens at 9M (5.85e8); request 3 rounds to 0 under the cost cap with tokens
    # left: 1.145e9 < 0.9 x 1.3e9.
    assert chunks(out) == [(1, 4000), (2, 64)]
    st = s._lockstep_stats
    assert st["below"] == 1 and st["cost_budget"] == 1
    assert st["own_over_max"] == pytest.approx((4000 * K + 64 * (K + 9_000_000)) / 1.3e9)


def test_counter_page_refused(fenv):
    s = sched(fenv)
    s.kv_cache_manager.resize_context.side_effect = lambda req, n: req.py_request_id != 2
    s.set_pass_cost_budget(gathered_max(int(B // UNIT)))
    out = s.schedule_request(held_queue(), set())
    assert chunks(out) == [(1, 2000), (3, 6144)]  # 2 refused by the pool, 3 takes the tokens
    st = s._lockstep_stats
    assert st["below"] == 1 and st["page_refused"] == 1


def test_counter_reserve_or_admission(fenv):
    s = sched(fenv, bound=2, share=0.25)
    s.set_pass_cost_budget(gathered_max(int(B // UNIT)))
    started = deep_req(1, 0, remaining=50000)
    # Two one-chunk turns of 4000 tokens: the first fits next to the 2048-token reserve, the second does not.
    out = s.schedule_request([make_ctx_request(2, 4000), make_ctx_request(3, 4000), started], set())
    assert chunks(out) == [(1, 4160), (2, 4000)]
    st = s._lockstep_stats
    assert st["below"] == 1 and st["reserve_or_admission"] == 1


def test_counter_other(fenv):
    s = sched(fenv)
    s.max_num_requests = 1  # a full batch ends the pass: the next request was never tried
    s.set_pass_cost_budget(gathered_max(800))
    out = s.schedule_request(held_queue(), set())
    assert chunks(out) == [(1, 2000)]
    st = s._lockstep_stats
    assert st["below"] == 1 and st["other"] == 1


def test_counter_parked_load_and_nothing_waiting(fenv):
    s = sched(fenv)
    parked = Mock()
    parked.state_value = GEN_IN_PROGRESS  # outside CONTEXT_INIT, as a request parked on a load is
    parked.py_request_id = 9
    connector = Mock()
    connector.has_pending_load.side_effect = lambda r: r is parked
    s.kv_cache_manager.kv_connector_manager = connector
    assert s._lockstep_first_waiting_reason([], [], {}, [parked], False) == "parked_load"
    connector.has_pending_load.side_effect = lambda r: False
    assert s._lockstep_first_waiting_reason([], [], {}, [parked], False) is None


def test_counter_not_counted_without_exchange(fenv):
    s = sched(fenv, bound=1)
    s.schedule_request(held_queue(), set())  # no set_pass_cost_budget: nothing was exchanged
    assert not s._lockstep_stats


def test_counter_info_line(fenv):
    from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2 as sv2

    s = sched(fenv, bound=1)
    s._lockstep_log_s = 0.0
    s.set_pass_cost_budget(gathered_max(800))
    with patch.object(sv2, "logger") as log:
        s.schedule_request(held_queue(), set())
    lines = [c.args[0] for c in log.info.call_args_list if "lockstep fill:" in c.args[0]]
    assert len(lines) == 1
    line = lines[0]
    assert (
        "1 ctx passes, 1 below 0.9 x step max with work waiting: started_bound 1, reserve_or_admission 0"
        in line
    )
    assert (
        "parked_load 0, token_budget 0, page_refused 0, cost_budget 0, other 0; mean own/max cost 0.350"
        in line
    )
    assert "FILL" not in line
    assert not s._lockstep_stats  # window reset


def test_counter_is_decision_neutral(fenv):
    """Closed loop, started bound + share, B* engaged in some passes: the scheduler that counts (its pass M set by
    set_pass_cost_budget) makes exactly the decisions of one given the same budget with no M (counter off)."""

    def build(seed):
        rng = random.Random(seed)
        reuse, reqs = {}, []
        for i in range(30):
            if i % 3 == 0:
                reqs.append(make_ctx_request(i, rng.randint(20_000, 60_000)))
            else:
                hit = rng.randint(100_000, 900_000)
                reuse[i] = hit
                reqs.append(make_ctx_request(i, hit + rng.randint(500, 9_000)))
        return reuse, reqs

    reuse, counted_reqs = build(5)
    _, plain_reqs = build(5)
    counted = sched(fenv, bound=2, share=0.25, reuse=reuse)
    plain = sched(fenv, bound=2, share=0.25, reuse=reuse)
    rng = random.Random(9)
    active_c, active_p = counted_reqs[:12], plain_reqs[:12]
    pending_c, pending_p = counted_reqs[12:], plain_reqs[12:]
    for _ in range(1000):
        est = counted.estimate_pass_ctx_fill(active_c)
        assert plain.estimate_pass_ctx_fill(active_p) == est
        others = [
            (rng.randint(int(B // UNIT) // 2, int(B // UNIT)), rng.choice([0, 1, 2]))
            for _ in range(7)
        ]
        budget = counted.set_pass_cost_budget([est, *others])
        plain._pass_cost_budget = budget  # same budget, no step max: the counter does not run
        out_c = counted.schedule_request(list(active_c), set())
        out_p = plain.schedule_request(list(active_p), set())
        assert chunks(out_c) == chunks(out_p)
        for out, active, pending in ((out_c, active_c, pending_c), (out_p, active_p, pending_p)):
            advance(out)
            done = [r for r in active if r.state_value != CONTEXT_INIT]
            active[:] = [r for r in active if r.state_value == CONTEXT_INIT]
            while done and pending:
                done.pop()
                active.append(pending.pop(0))
        if not active_c:
            break
    assert not active_c and not active_p
    assert counted._lockstep_stats["ctx_passes"] > 0
    assert not plain._lockstep_stats
