# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KVCacheV2Scheduler's side of in-pass prefix loads (connectors/landing_gate.py IN_PASS_LOADS_ENV).

What matters: with bind-time prefetch and in-pass loads enabled (`enable_in_pass_loads`, the executor's call), a first
chunk bound to a rank that has no other context work this pass is kept in its bind pass -- it computes there, charged
to the pass, instead of parking for its load -- at most the cap per pass; a rank with other work (a started context,
or a bound request that computes from scratch) parks it as before; nothing changes unless enabled; a request whose
pass computed over a load still unsettled is held from the next pass until that load landed, and such a held request
is no work that keeps another bound request from being kept. The stand-in manager / connector of the bind-prefetch
tests. No GPU required.
"""

from unittest.mock import patch

import pytest
from test_scheduler_v2_bind_prefetch import (  # noqa: F401  (penv: the fixture)
    LOADING,
    chunks,
    penv,
    req,
    setup,
)
from test_scheduler_v2_equal_cost import advance, env  # noqa: F401  (env: the fixture penv uses)

import tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 as sv2

pytestmark = pytest.mark.cpu_only


def in_pass(env_fixture, cap=2, enable=True, **envs):
    """The bind-prefetch stand-ins, with a manager whose early admission keeps the load in the pass when asked."""
    t = setup(env_fixture, {}, **envs)
    t.kept = []
    t.conn.settled = {}

    def try_admit(r, max_inflight, in_pass=False):
        t.admits.append((r.py_request_id, in_pass))
        if t.conn.offers.get(r.py_request_id, 0) <= 0 or len(t.conn.parked) >= max_inflight:
            return False
        r.py_connector_allocation_reported = True
        if in_pass:
            t.kept.append(
                r.py_request_id
            )  # stays CONTEXT_INIT: it computes in this pass over its load
        else:
            t.conn.parked.add(r.py_request_id)
            r.state_value = LOADING
        return True

    t.mgr.try_admit_early_prefix_load = try_admit
    t.conn.landing_settled_ok = lambda r: t.conn.settled.get(r.py_request_id, True)
    if enable:
        t.s.enable_in_pass_loads(cap)
    return t


def test_nothing_changes_unless_enabled(penv):  # noqa: F811
    t = in_pass(penv, enable=False)
    a = req(t, 1, 20000, offer=16000)
    out = t.s.schedule_request([a], set())
    assert t.admits == [(1, False)] and a.state_value == LOADING and chunks(out) == {}


def test_a_rank_with_nothing_else_keeps_its_bound_request_in_the_pass(penv):  # noqa: F811
    t = in_pass(penv)
    a = req(t, 1, 20000, offer=16000)
    with patch.object(sv2, "logger"):
        out = t.s.schedule_request([a], set())
    assert t.admits == [(1, True)] and t.kept == [1]
    assert chunks(out) == {1: 4000}  # computes its first chunk now, over its prefix load in flight
    assert a.context_current_position == 16000 and a.py_bind_prefetch is False
    assert t.s._prefetch_stats["in_pass"] == 1


def test_a_rank_with_other_work_parks_as_before(penv):  # noqa: F811
    t = in_pass(penv)
    a, c = (
        req(t, 1, 20000, offer=16000),
        req(t, 2, 4000),
    )  # C computes from scratch: the rank has work
    out = t.s.schedule_request([a, c], set())
    assert t.admits == [(1, False)] and a.state_value == LOADING and chunks(out) == {2: 4000}
    t = in_pass(penv)
    b = req(t, 3, 9000)
    advance(t.s.schedule_request([b], set()))  # B started: a started context is work too
    a = req(t, 1, 20000, offer=16000)
    t.s.schedule_request([b, a], set())
    assert (1, False) in t.admits and a.state_value == LOADING


def test_at_most_the_cap_per_pass(penv):  # noqa: F811
    t = in_pass(penv, cap=2)
    reqs = [req(t, rid, 20000, offer=19000) for rid in (1, 2, 3)]
    t.s.schedule_request(reqs, set())
    assert t.admits == [(1, True), (2, True), (3, False)]
    assert reqs[2].state_value == LOADING


def test_a_request_is_held_until_its_landing_is_settled_and_a_held_request_is_no_work(penv):  # noqa: F811
    t = in_pass(penv)
    a = req(t, 1, 30000, offer=16000)  # 14,000 to compute: chunks over several passes
    out = t.s.schedule_request([a], set())
    assert set(chunks(out)) == {1} and a.context_remaining_length > chunks(out)[1]
    advance(out)
    a.py_landing_ticket = object()  # the batch start gave its load a ticket
    t.conn.settled[1] = False  # its load has not landed yet
    b = req(t, 2, 20000, offer=16000)
    out = t.s.schedule_request([a, b], set())
    assert 1 not in chunks(out) and t.s._prefetch_stats["held_landing"] >= 1
    assert (2, True) in t.admits and 2 in chunks(
        out
    )  # A held is no work: B is kept in its bind pass
    advance(out)
    t.conn.settled[1] = True  # landed (or settled)
    out = t.s.schedule_request([a, b], set())
    assert 1 in chunks(out)


def test_a_request_held_for_its_restart_is_skipped_and_the_others_still_run(penv):  # noqa: F811
    """py_restart_pending (the unified pool's bad read-back verdict, held while its batch is in flight): the scheduler
    computes nothing more of it; the rank's other requests run as before; once the executor restarted it (the reason
    cleared) it is scheduled again."""
    t = in_pass(penv, enable=False)
    a, b = req(t, 1, 9000), req(t, 2, 4000)
    a.py_restart_pending = "its pool load's read-back verdict was bad"
    out = t.s.schedule_request([a, b], set())
    assert chunks(out) == {2: 4000}
    a.py_restart_pending = None
    out = t.s.schedule_request([a, b], set())
    assert 1 in chunks(out)


def test_with_the_busy_switch_a_rank_with_other_work_keeps_its_bound_request_too(penv, monkeypatch):  # noqa: F811
    """TRTLLM_KV_CONNECTOR_IN_PASS_WHEN_BUSY=1 (the unified pool's short issue): the bound request computes in its
    bind pass next to the rank's other work instead of parking; still at most the cap."""
    from tensorrt_llm._torch.pyexecutor.connectors.landing_gate import IN_PASS_WHEN_BUSY_ENV

    monkeypatch.setenv(IN_PASS_WHEN_BUSY_ENV, "1")
    t = in_pass(penv)
    a, c = (
        req(t, 1, 20000, offer=16000),
        req(t, 2, 4000),
    )  # C computes from scratch: the rank has work
    with patch.object(sv2, "logger"):
        out = t.s.schedule_request([a, c], set())
    assert t.admits == [(1, True)] and t.kept == [1] and set(chunks(out)) == {1, 2}
    assert t.s._prefetch_stats["in_pass"] == 1 and t.s._prefetch_stats["in_pass_busy"] == 1
    monkeypatch.delenv(IN_PASS_WHEN_BUSY_ENV)
    t = in_pass(penv)  # off (the default): parks as before
    a, c = req(t, 1, 20000, offer=16000), req(t, 2, 4000)
    t.s.schedule_request([a, c], set())
    assert t.admits == [(1, False)] and a.state_value == LOADING


def fetch_at_bind(penv, monkeypatch, **kw):  # noqa: F811
    """`in_pass` with TRTLLM_KV_CONNECTOR_FETCH_AT_BIND=1 and a connector that resumes parked loads in flight."""
    from tensorrt_llm._torch.pyexecutor.connectors.landing_gate import FETCH_AT_BIND_ENV

    monkeypatch.setenv(FETCH_AT_BIND_ENV, "1")
    t = in_pass(penv, **kw)
    t.in_flight = set()  # parked requests whose loads are still in flight
    t.resumed = []
    t.conn.parked_in_flight = lambda r: r.py_request_id in t.in_flight and r.state_value == LOADING

    def resume(r):
        t.resumed.append(r.py_request_id)
        t.in_flight.discard(r.py_request_id)
        r.state_value = sv2.LlmRequestState.CONTEXT_INIT.value
        return True

    t.conn.resume_parked_in_flight = resume
    return t


def park(t, r):
    """`r` went out parked with its load in flight (as bind-time prefetch parks it)."""
    t.conn.parked.add(r.py_request_id)
    r.state_value = LOADING
    t.in_flight.add(r.py_request_id)


def test_fetch_at_bind_resumes_a_parked_load_in_flight_on_an_idle_rank_oldest_first_within_the_cap(
    penv,  # noqa: F811  (pytest fixture)
    monkeypatch,
):
    t = fetch_at_bind(penv, monkeypatch, cap=1)
    a, b = req(t, 1, 20000, offer=16000), req(t, 2, 20000, offer=16000)
    for r in (a, b):
        park(t, r)
    with patch.object(sv2, "logger"):
        t.s.schedule_request([a, b], set())
    assert t.resumed == [1]  # the cap: one; the other stays parked
    assert t.s._prefetch_stats["parked_in_flight_resumed"] == 1


def test_fetch_at_bind_leaves_parked_loads_alone_on_a_busy_rank_and_off(penv, monkeypatch):  # noqa: F811
    t = fetch_at_bind(penv, monkeypatch)
    a = req(t, 1, 20000, offer=16000)
    park(t, a)
    c = req(t, 2, 4000)  # computes from scratch: the rank has work
    t.s.schedule_request([a, c], set())
    assert t.resumed == [] and t.s._prefetch_stats["parked_in_flight_busy"] == 1
    from tensorrt_llm._torch.pyexecutor.connectors.landing_gate import FETCH_AT_BIND_ENV

    monkeypatch.delenv(FETCH_AT_BIND_ENV)
    t = in_pass(penv)
    assert t.s._fetch_at_bind is False
