# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for the default-off bind-time pool prefetch (``TRTLLM_SCHED_BIND_PREFETCH``) of KVCacheV2Scheduler.

The first scheduling pass that sees a first chunk on its rank (its bind point) starts that request's asynchronous
connector prefix load before the pass has any budget: claim, reserve, allocate the prefix and one chunk unit, accept and
park (KVCacheManagerV2.try_admit_early_prefix_load). Covered with a stand-in manager / connector (the page budget on):
off by default and refused (WARNING) without a connector or the page budget; a prefetched request is parked before the
pass and never charged to it (the pass's tokens go to work that computes); no claim when the connector estimates no
pool hit; the page reserve and the in-flight bound defer to admission (once, never retried); a parked or landed
prefetch takes no started-context slot; a landed prefetch is an ordinary first chunk that computes and clears the flag;
a failed load (executor restart: allocation dropped, rewound, no offer) falls back to recompute; a request that leaves
is released; the INFO lines; and env-off identity: payload-free decisions equal the parent commit's on
recorded scenarios. The real-manager liveness and failure tests are in test_kv_connector_v2_prefix_real_manager.py.
No GPU required.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from test_scheduler_v2_equal_cost import (  # noqa: F401  (shared fixtures and stand-ins)
    CONTEXT_INIT,
    GLM,
    advance,
    deep_req,
    env,
    make_ctx_request,
    make_manager,
    make_scheduler,
)
from test_scheduler_v2_page_budget import gpu_only_layout

import tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 as sv2
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequestState,
    rewind_context_after_cache_drop,
)

pytestmark = pytest.mark.cpu_only

KNOB = "TRTLLM_SCHED_BIND_PREFETCH"
RESERVE = "TRTLLM_SCHED_BIND_PREFETCH_RESERVE_TOKENS"
INFLIGHT = "TRTLLM_SCHED_BIND_PREFETCH_MAX_INFLIGHT"
BOUND = "TRTLLM_SCHED_MAX_STARTED_CTX"
LOADING = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value
MNT, UNIT = 4096, 64


@pytest.fixture
def penv(env):  # noqa: F811  (pytest fixture)
    for name in (
        KNOB,
        RESERVE,
        INFLIGHT,
        BOUND,
        "TRTLLM_SCHED_CTX_PAGE_BUDGET",
        "TRTLLM_SCHED_CTX_PAGE_BUDGET_RESERVE",
        "TRTLLM_SCHED_STARTED_CTX_SHARE",
        "TRTLLM_SCHED_CONNECTOR_AWARE_ESTIMATE",
        "TRTLLM_SCHED_CTX_AGED_FIRST",
    ):
        env.delenv(name, raising=False)
    env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "1")  # bind prefetch needs the page budget
    return env


class Connector:
    """What the scheduler and the stand-in manager read of a prefix-reserving connector."""

    prefix_reservations_enabled = True
    enable_attention_dp = True

    def __init__(self, offers):
        self.offers = (
            offers  # request id -> pool tokens beyond the local match (0: no asynchronous offer)
        )
        self.parked = set()
        self.estimates = []

    def has_pending_load(self, req):
        return req.py_request_id in self.parked

    def num_async_prefix_loads(self):
        return len(self.parked)

    def estimate_prefix_tokens(self, req, local_end):
        self.estimates.append(req.py_request_id)
        return self.offers.get(req.py_request_id, 0)

    def probe_num_matched_tokens(self, req, num_computed_tokens):
        return None  # no store probe: a connector scheduler that does not override it


def setup(
    penv, offers, pages=10_000_000, knob=True, calls=None, connector=True, bound=None, **envs
):
    """A scheduler on the stand-in manager with a GPU-only pool of *pages* (page budget on) and a connector offering
    *offers*; the prefix a request reuses is its pool offer (the claim settles there, as a reservation would)."""
    if knob:
        penv.setenv(KNOB, "1")
    if bound is not None:
        penv.setenv(BOUND, str(bound))
    for name, value in envs.items():
        penv.setenv(name, str(value))
    reuse = {}
    mgr = make_manager(reuse=reuse, calls=calls)
    gpu_only_layout(mgr, {0: pages})
    conn = Connector(offers)
    mgr.kv_connector_manager = conn if connector else None
    mgr.mapping = SimpleNamespace(pp_size=1, cp_size=1, tp_size=8)
    admits = []

    def try_admit(req, max_inflight):
        admits.append(req.py_request_id)
        if conn.offers.get(req.py_request_id, 0) <= 0 or len(conn.parked) >= max_inflight:
            return False
        req.py_connector_allocation_reported = True
        conn.parked.add(req.py_request_id)
        req.state_value = LOADING
        return True

    mgr.try_admit_early_prefix_load = try_admit
    s = make_scheduler(mgr, max_num_tokens=MNT, chunk_unit=UNIT)
    s._lockstep_log_s = 1e9
    return SimpleNamespace(s=s, mgr=mgr, conn=conn, reuse=reuse, admits=admits)


def req(t, rid, prompt, offer=0):
    r = make_ctx_request(rid, prompt)
    r.py_connector_allocation_reported = False
    r.py_bind_prefetch = False
    t.conn.offers[rid] = offer
    t.reuse[rid] = offer  # the claim settles at the end of the served prefix
    return r


def land(t, r):
    t.conn.parked.discard(r.py_request_id)
    r.state_value = CONTEXT_INIT


def chunks(out):
    return {r.py_request_id: r.context_chunk_size for r in out.context_requests}


# ---- configuration ----


def test_off_by_default(penv):
    t = setup(penv, {}, knob=False)
    assert t.s._bind_prefetch is False
    a = req(t, 1, 20000, offer=16000)
    out = t.s.schedule_request([a], set())
    assert chunks(out) == {1: 4000} and t.admits == [] and not a.py_bind_prefetch


def test_armed_with_an_info_line(penv):
    with patch.object(sv2, "logger") as log:
        t = setup(penv, {})
    assert t.s._bind_prefetch is True
    assert t.s._prefetch_reserve == MNT and t.s._prefetch_max_inflight == 8
    assert any(
        c.args[0].startswith(
            "KVCacheV2Scheduler: bind-time pool prefetch on (TRTLLM_SCHED_BIND_PREFETCH=1)"
        )
        for c in log.info.call_args_list
    )


@pytest.mark.parametrize("case", ["no_connector", "no_page_budget"])
def test_refused(penv, case):
    if case == "no_page_budget":
        penv.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "0")
    with patch.object(sv2, "logger") as log:
        t = setup(penv, {}, connector=case != "no_connector")
    assert t.s._bind_prefetch is False
    assert any(
        "TRTLLM_SCHED_BIND_PREFETCH=1 refused" in c.args[0] for c in log.warning.call_args_list
    )


# ---- the prefetch ----


def test_a_prefetch_parks_before_the_pass_and_is_not_charged_to_it(penv):
    """A (4,000 uncached over a 16,000-token pool prefix) and C (cold 4,000), max_num_tokens 4,096. Without the
    prefetch A is admitted first and charged 4,000 tokens (it would then park); with it A parks before the pass and C
    computes 4,000."""
    off = setup(penv, {}, knob=False)
    a, c = req(off, 1, 20000, offer=16000), req(off, 2, 4000)
    assert chunks(off.s.schedule_request([a, c], set())) == {1: 4000, 2: 64}
    penv.delenv(KNOB, raising=False)
    with patch.object(sv2, "logger") as log:
        t = setup(penv, {})
        a, c = req(t, 1, 20000, offer=16000), req(t, 2, 4000)
        out = t.s.schedule_request([a, c], set())
    assert chunks(out) == {2: 4000}
    assert t.admits == [1] and a.py_bind_prefetch is True and a.state_value == LOADING
    assert a.context_current_position == 16000  # claimed to the end of the reserved prefix
    assert t.s._prefetch_stats["started"] == 1 and 1 in t.s._prefetch_tracked
    assert any(
        "bind-time prefetch: first prefetch (request 1" in c.args[0]
        for c in log.info.call_args_list
    )


def test_no_pool_hit_means_no_claim(penv):
    calls = []
    t = setup(penv, {}, calls=calls)
    a = req(t, 1, 3000)  # nothing to load
    out = t.s.schedule_request([a], set())
    assert chunks(out) == {1: 3000}
    assert calls == [1]  # claimed once, by the admission; the prefetch only asked the estimate
    assert t.conn.estimates == [1] and t.admits == []
    assert t.s._prefetch_stats["no_load"] == 1


def test_the_page_reserve_defers_to_admission_once(penv):
    """Free pages cover A's prompt (the page budget admits it) but not its prompt plus the prefetch reserve
    (max_num_tokens): no prefetch; A is admitted in the pass as today, and the next pass does not try it again."""
    t = setup(penv, {})
    gpu_only_layout(t.mgr, {0: 20000 + t.s._ctx_page_reserve + MNT - 1})
    a = req(t, 1, 20000, offer=16000)
    out = t.s.schedule_request([a], set())
    assert chunks(out) == {1: 4000} and t.admits == []
    assert t.s._prefetch_stats["deferred_reserve"] == 1
    t.s.schedule_request([a], set())
    assert t.admits == [] and t.s._prefetch_stats["deferred_reserve"] == 1


def test_the_in_flight_bound(penv):
    t = setup(penv, {}, **{INFLIGHT: 1})
    a, b = req(t, 1, 20000, offer=16000), req(t, 2, 20000, offer=16000)
    out = t.s.schedule_request([a, b], set())
    assert a.py_bind_prefetch is True and b.py_bind_prefetch is False
    assert t.s._prefetch_stats["deferred_inflight"] == 1
    assert chunks(out) == {2: 4000}  # B admitted as today (it would park from the batch)


def test_a_prefetch_takes_no_started_slot_parked_or_landed(penv):
    """Started bound 1. Pass 1: A prefetches (parked), B starts. Pass 2, A landed: B finishes, A (holding its
    allocation) computes its first chunk, C waits for a start slot -- the bound counts B only."""
    t = setup(penv, {}, bound=1)
    a, b = req(t, 1, 20000, offer=16000), req(t, 2, 5000)
    out = t.s.schedule_request([a, b], set())
    assert chunks(out) == {2: 4096} and a.state_value == LOADING
    advance(out)
    land(t, a)
    c = req(t, 3, 20000)
    out = t.s.schedule_request([a, b, c], set())
    got = chunks(out)
    assert 3 not in got and 2 in got and 1 in got
    assert a.py_bind_prefetch is False  # it computes: from now on a started context
    assert t.s._prefetch_stats["landed"] == 1 and t.s._prefetch_stats["scheduled"] == 1
    assert 1 not in t.s._prefetch_tracked


def test_a_landed_prefetch_alone_leaves_the_start_slot_free(penv):
    """Started bound 1, A landed and nothing started: A computes its first chunk and C still gets the start slot (a
    landed prefetch holding its allocation would otherwise count as started, F1c, and hold C)."""
    t = setup(penv, {}, bound=1)
    a = req(t, 1, 20000, offer=16000)
    t.s.schedule_request([a], set())
    land(t, a)
    c = req(t, 3, 20000)
    out = t.s.schedule_request([a, c], set())
    assert chunks(out) == {1: 4000, 3: 64}
    # control: the same landed request without the prefetch flag counts as started (F1c) and C is held
    t2 = setup(penv, {}, bound=1)
    a2 = req(t2, 1, 20000, offer=16000)
    t2.s.schedule_request([a2], set())
    land(t2, a2)
    a2.py_bind_prefetch = False
    out = t2.s.schedule_request([a2, req(t2, 3, 20000)], set())
    assert chunks(out) == {1: 4000}


def test_a_landed_prefetch_skipped_in_a_pass_keeps_its_prefix(penv):
    """Equal-cost chunking on (K 140,000, T 64,000, budget 8.36e8 token*kv). B (3,980 tokens at depth 60,000) leaves
    4.0e7: the landed A (its prefix at 500,000) is capped to 62 tokens, which rounds to nothing -- a SKIP. A failed
    admission of a fresh claim is released; a landed prefetch is not this pass's claim and keeps the prefix it loaded
    (the page budget counts it as started), so it is not reloaded."""
    penv.apply(GLM)
    t = setup(penv, {})
    a = req(t, 1, 504000, offer=500000)
    t.s.schedule_request([a], set())
    land(t, a)
    b = deep_req(2, 60000, remaining=3980)
    b.py_bind_prefetch = False
    out = t.s.schedule_request([b, a], set())
    assert chunks(out) == {2: 3980}
    assert t.s._cost_chunking_stats["capped"] >= 1  # A reached the cost cap and was skipped
    assert a.py_bind_prefetch is True and a.context_current_position == 500000
    assert 1 in t.mgr.kv_cache_map and t.s._prefetch_stats["failed"] == 0


def test_a_failed_load_falls_back_to_recompute(penv):
    """The executor restarts a failed load (allocation dropped, rewound, no connector offer): the rewind clears the
    flag; the request is an ordinary first chunk that recomputes from 0, and it is not prefetched again."""
    t = setup(penv, {})
    a = req(t, 1, 20000, offer=16000)
    t.s.schedule_request([a], set())
    assert a.py_bind_prefetch is True
    # PyExecutor._restart_failed_connector_loads, as the stand-ins see it
    t.conn.parked.discard(1)
    a.state_value = CONTEXT_INIT
    t.mgr.free_resources(a)
    rewind_context_after_cache_drop(a, 1)
    t.conn.offers[1] = 0
    t.reuse[1] = 0
    assert a.py_bind_prefetch is False
    out = t.s.schedule_request([a], set())
    assert chunks(out) == {1: MNT} and a.context_current_position == 0
    assert t.admits == [1] and t.s._prefetch_stats["failed"] == 1


def test_a_slow_load_stays_parked_and_a_cancelled_one_is_released(penv):
    t = setup(penv, {})
    a, c = req(t, 1, 20000, offer=16000), req(t, 2, 30000)
    for _ in range(3):  # the load does not land: A stays parked, C keeps computing
        out = t.s.schedule_request([a, c], set())
        assert 1 not in chunks(out) and 2 in chunks(out) and a.state_value == LOADING
        advance(out)
    assert t.admits == [1]
    t.s.schedule_request([c], set())  # A left the rank (cancelled)
    assert t.s._prefetch_stats["released"] == 1 and not t.s._prefetch_tracked


def test_the_periodic_info_line(penv):
    t = setup(penv, {})
    a = req(t, 1, 20000, offer=16000)
    t.s.schedule_request([a], set())
    land(t, a)
    t.s._lockstep_log_s = 0.0
    with patch.object(sv2, "logger") as log:
        t.s.schedule_request([a], set())
    head = "[V2Scheduler] bind-time prefetch: over"
    lines = [c.args[0] for c in log.info.call_args_list if c.args[0].startswith(head)]
    assert len(lines) >= 1
    assert "landed 1" in lines[0]
    assert "deferred by the page reserve 0, by the in-flight bound 0, nothing to load 0" in lines[0]
    assert "mean lead bind -> land" in lines[0] and "bind -> first schedule" in lines[0]
    # the first-sight census (decision-neutral): request 1 was a candidate the first time a pass saw it
    assert lines[0].endswith("first sight: candidate 1"), lines[0]


def test_the_periodic_info_line_reports_the_leads_in_passes_and_seconds(penv):
    """Bind at pass 1, landed when pass 2 looks, first chunk scheduled in pass 2: both leads are one pass. The line is
    written as a pass starts, so pass 2's line carries the landing and pass 3's the first schedule."""
    t = setup(penv, {})
    a = req(t, 1, 20000, offer=16000)
    t.s.schedule_request([a], set())
    land(t, a)
    t.s._lockstep_log_s = 0.0
    with patch.object(sv2, "logger") as log:
        out = t.s.schedule_request([a], set())
        assert 1 in chunks(out)
        advance(out)
        t.s.schedule_request([a], set())
    head = "[V2Scheduler] bind-time prefetch: over"
    lines = [c.args[0] for c in log.info.call_args_list if c.args[0].startswith(head)]
    assert len(lines) == 2, lines
    assert (
        "; bind -> land passes 1:1, p50 " in lines[0]
        and "bind -> first schedule passes" not in lines[0]
    ), lines[0]
    assert (
        "; bind -> first schedule passes 1:1, p50 " in lines[1]
        and "bind -> land passes" not in lines[1]
    ), lines[1]
    # the census stays last, so readers of its tail are unaffected
    assert all(line.rsplit("; ", 1)[-1].startswith("first sight:") for line in lines), lines


# ---- liveness under a burst of binds (page accounting on the stand-in) ----


def paged(t, capacity):
    """Pages on the stand-in: a claim holds the reused prefix, a resize grows the allocation to position + chunk, and
    either fails past *capacity*; the page budget reads capacity - allocated."""
    alloc = {}
    mgr = t.mgr
    prepare, free = mgr.prepare_context.side_effect, mgr.free_resources.side_effect

    def others(rid):
        return sum(v for k, v in alloc.items() if k != rid)

    def prepare_context(req, reuse_limit=None):
        rid = req.py_request_id
        if rid not in alloc and others(rid) + t.reuse.get(rid, 0) > capacity:
            return False
        ok = prepare(req, reuse_limit)
        alloc.setdefault(rid, req.context_current_position)
        return ok

    def resize_context(req, n):
        rid = req.py_request_id
        want = req.context_current_position + n
        if others(rid) + want > capacity:
            return False
        alloc[rid] = max(alloc.get(rid, 0), want)
        return True

    def free_resources(req):
        alloc.pop(req.py_request_id, None)
        free(req)

    mgr.prepare_context.side_effect = prepare_context
    mgr.resize_context.side_effect = resize_context
    mgr.free_resources.side_effect = free_resources
    gpu_only_layout(mgr, lambda: {0: capacity - sum(alloc.values())})
    return alloc


def test_a_burst_of_binds_never_starves_running_chunks(penv):
    """A pool of 100,000 tokens. R (cold, 30,000) runs; D (cold, 4,000) is bound at pass 1; every pass two requests
    with a 16,000-token pool prefix are bound and their loads never land (slow), so every prefetch keeps its pages.
    R computes a chunk every pass until it finishes, no allocation ever passes the pool, the burst is deferred once
    the pages are short, and D -- older than the later binds -- is still admitted."""
    t = setup(penv, {})
    capacity = 100000
    alloc = paged(t, capacity)
    r, d = req(t, 1, 30000), req(t, 2, 4000)
    active = [r, d]
    rid = 100
    d_scheduled = False
    for k in range(14):
        for _ in range(2):
            rid += 1
            active.append(req(t, rid, 20000, offer=16000))
        out = t.s.schedule_request(
            [x for x in active if x.state_value in (CONTEXT_INIT, LOADING)], set()
        )
        got = chunks(out)
        assert sum(alloc.values()) <= capacity
        if r.context_remaining_length > 0:
            assert 1 in got, f"pass {k}: the running request made no progress"
        d_scheduled = d_scheduled or 2 in got
        advance(out)
        for x in out.context_requests:
            if x.context_remaining_length == 0:
                t.mgr.free_resources(x)  # done: its KV leaves the ctx rank
    assert r.context_remaining_length == 0 and d_scheduled
    stats = t.s._prefetch_stats
    assert stats["started"] >= 1 and stats["deferred_reserve"] >= 1


# ---- env-off identity against the parent commit ----

_IDENTITY_ENVS = (KNOB, BOUND, "TRTLLM_SCHED_STARTED_CTX_SHARE")
_IDENTITY_SCENARIOS = (
    ("plain", {}),
    ("bound_share", {BOUND: "2", "TRTLLM_SCHED_STARTED_CTX_SHARE": "0.25"}),
    ("knob_0", {KNOB: "0", BOUND: "2"}),
    ("refused_no_budget", {KNOB: "1", "TRTLLM_SCHED_CTX_PAGE_BUDGET": "0"}),
)


def identity_runs(env):  # noqa: F811  (pytest fixture)
    """Knob off (unset, '0', or refused): per pass the scheduled (id, chunk) list on a page-budgeted stand-in with a
    connector. _ENV_OFF_GOLDEN is what the parent commit's scheduler returns for exactly these runs."""
    results = {}
    for name, values in _IDENTITY_SCENARIOS:
        for key in _IDENTITY_ENVS + ("TRTLLM_SCHED_CTX_PAGE_BUDGET",):
            env.delenv(key, raising=False)
        env.setenv(
            "TRTLLM_SCHED_CTX_PAGE_BUDGET", "1"
        )  # the page-budgeted stand-in the golden was taken on
        for key, value in values.items():
            env.setenv(key, value)
        reuse = {2: 16000, 4: 50000}
        mgr = make_manager(reuse=reuse)
        gpu_only_layout(mgr, {0: 400000})
        mgr.kv_connector_manager = SimpleNamespace(
            prefix_reservations_enabled=True,
            enable_attention_dp=True,
            has_pending_load=lambda r: False,
            num_async_prefix_loads=lambda: 0,
            estimate_prefix_tokens=lambda r, n: 0,
        )
        mgr.mapping = SimpleNamespace(pp_size=1, cp_size=1, tp_size=8)
        s = make_scheduler(mgr, max_num_tokens=MNT, chunk_unit=UNIT)
        queue = [
            make_ctx_request(1, 9000),
            make_ctx_request(2, 20000),
            make_ctx_request(3, 1500),
            make_ctx_request(4, 58000),
            make_ctx_request(5, 30000),
        ]
        for r in queue:
            r.py_bind_prefetch = False
        passes = []
        for _ in range(6):
            active = [
                r for r in queue if r.context_remaining_length > 0 and r.state_value == CONTEXT_INIT
            ]
            out = s.schedule_request(active, set())
            passes.append([[r.py_request_id, r.context_chunk_size] for r in out.context_requests])
            advance(out)
        results[name] = passes
    return results


# Generated by running identity_runs against the parent commit's scheduler_v2.py (b5ebfc0).
_ENV_OFF_GOLDEN = {
    "plain": [
        [[1, 4096]],
        [[1, 4096]],
        [[1, 808], [2, 3264]],
        [[2, 736], [3, 1500], [4, 1856]],
        [[4, 4096]],
        [[4, 2048], [5, 2048]],
    ],
    "bound_share": [
        [[3, 1500], [1, 2560]],
        [[1, 4096]],
        [[1, 2344], [2, 1728]],
        [[2, 2272], [4, 1792]],
        [[4, 4096]],
        [[4, 2112], [5, 1984]],
    ],
    "knob_0": [
        [[1, 4096]],
        [[1, 4096]],
        [[1, 808], [2, 3264]],
        [[2, 736], [3, 1500], [4, 1856]],
        [[4, 4096]],
        [[4, 2048], [5, 2048]],
    ],
    "refused_no_budget": [
        [[1, 4096]],
        [[1, 4096]],
        [[1, 808], [2, 3264]],
        [[2, 736], [3, 1500], [4, 1856]],
        [[4, 4096]],
        [[4, 2048], [5, 2048]],
    ],
}


def test_env_off_matches_the_parent_scheduler(penv):
    assert identity_runs(penv) == _ENV_OFF_GOLDEN
