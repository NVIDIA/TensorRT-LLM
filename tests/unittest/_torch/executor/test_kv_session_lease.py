# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KV cache v2 session lease with these additions:
TRTLLM_KV_SESSION_LEASE_CONNECTOR, TRTLLM_KV_SESSION_LEASE_AGG_SINGLE_TOKEN and
TRTLLM_KV_SESSION_LEASE_SKIP_STORE_LOOKUP (Mooncake store connector)."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as S
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as W
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as K
from tensorrt_llm.bindings import LlmRequestState

TPB = 4


def _req(rid, conv="c1", prompt=None, ctx_only=True, max_new=1, state=None, gen_only=False):
    prompt = list(range(1, 18)) if prompt is None else prompt
    return SimpleNamespace(
        py_request_id=rid,
        request_id=rid,
        is_context_only_request=ctx_only,
        is_generation_only_request=gen_only,
        max_new_tokens=max_new,
        state=state or LlmRequestState.DISAGG_CONTEXT_COMPLETE,
        context_remaining_length=0,
        multimodal_hashes=None,
        prompt_len=len(prompt),
        lora_task_id=None,
        cache_salt=None,
        is_dummy_request=False,
        py_conversation_params=SimpleNamespace(conversation_id=conv),
        tokens=prompt,
    )


def _leases(connector=False, agg_single=False, util=0.1, cap=4):
    close = Mock()
    return K._SessionLeases(
        cap, 0.8, lambda: [util], close, TPB, "target", connector=connector, agg_single=agg_single
    ), close


def _cache():
    return SimpleNamespace(is_active=True)


def _finish_and_lease(ls, req, cache):
    assert ls.can_lease(req, cache, None)
    ls.put(req, cache, req.tokens, None)


def test_takeover_cycle_and_mismatch():
    ls, close = _leases()
    r1 = _req(1)
    assert ls.admit(r1, r1.tokens) is None  # first turn: no lease yet
    c1 = _cache()
    _finish_and_lease(ls, r1, c1)
    r2 = _req(2, prompt=r1.tokens + [99, 98, 97])
    assert ls.peek(r2, r2.tokens) == (len(r1.tokens) // TPB) * TPB
    entry = ls.admit(r2, r2.tokens)
    assert entry is not None and entry[1] is c1 and not close.called
    c2 = _cache()
    _finish_and_lease(ls, r2, c2)
    r3 = _req(3, prompt=[7] + r2.tokens[1:])  # diverges at token 0
    assert ls.admit(r3, r3.tokens) is None
    close.assert_called_once_with(2, c2)
    assert ls.counters["adopted"] == 1 and ls.counters["mismatch"] == 1


@pytest.mark.parametrize(
    "connector,agg_single,state,ok",
    [
        (False, False, LlmRequestState.DISAGG_CONTEXT_COMPLETE, True),
        (False, False, LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS, False),
        (True, False, LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS, True),
        (False, False, LlmRequestState.GENERATION_COMPLETE, False),
        (False, True, LlmRequestState.GENERATION_COMPLETE, True),
        (True, True, LlmRequestState.DISAGG_TRANS_ERROR, False),
        (True, True, LlmRequestState.CONTEXT_INIT, False),
    ],
)
def test_lease_states_per_mode(connector, agg_single, state, ok):
    ls, _ = _leases(connector=connector, agg_single=agg_single)
    r = _req(1, state=state, ctx_only=not agg_single)
    ls.admit(r, r.tokens)
    assert ls.can_lease(r, _cache(), None) is ok


def test_unfinished_context_never_leased():
    ls, _ = _leases(connector=True)
    r = _req(1, state=LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS)
    ls.admit(r, r.tokens)
    r.context_remaining_length = 5  # e.g. an admission rollback freeing a half-prefilled request
    assert not ls.can_lease(r, _cache(), None)


@pytest.mark.parametrize(
    "agg_single,ctx_only,max_new,gen_only,eligible",
    [
        (False, True, 1, False, True),
        (False, False, 1, False, False),  # the stock lease: context-only requests only
        (True, False, 1, False, True),  # ruler: aggregated request ending with its prompt
        (True, False, 2, False, False),
        (True, False, 1, True, False),
    ],
)
def test_eligibility(agg_single, ctx_only, max_new, gen_only, eligible):
    ls, _ = _leases(agg_single=agg_single)
    r = _req(1, ctx_only=ctx_only, max_new=max_new, gen_only=gen_only)
    ls.admit(r, r.tokens)
    assert ls.registered(r) is eligible


def test_utilization_guard_sheds_oldest():
    util = {"u": 0.1}
    close = Mock()
    ls = K._SessionLeases(8, 0.8, lambda: [util["u"]], close, TPB, "target")
    for rid, conv in ((1, "a"), (2, "b")):
        r = _req(rid, conv=conv)
        ls.admit(r, r.tokens)
        _finish_and_lease(ls, r, _cache())
    util["u"] = 0.9
    ls.shed()
    assert close.call_count == 2 and not ls._leases


def _mgr(connector=True):
    m = object.__new__(K.KVCacheManagerV2)
    m.is_draft = False
    m.max_beam_width = 1
    m.kv_connector_manager = object() if connector else None
    m._has_cp_helix = False
    m.enable_block_reuse = True
    m._can_publish_block_reuse = True
    m.block_reuse_policy = K.BlockReusePolicy.ALL_REUSABLE
    m.reuse_match_backoff = 0
    m._spec_recompute_tail = 0
    m._swa_retirer = None
    m._swa_fork_anchor = False
    m.impl = Mock()
    m.tokens_per_block = TPB
    return m


def test_connector_gate(monkeypatch):
    monkeypatch.setenv("TRTLLM_KV_SESSION_LEASE", "48")
    monkeypatch.delenv("TRTLLM_KV_SESSION_LEASE_CONNECTOR", raising=False)
    assert K._session_leases_for(_mgr(connector=True)) is None  # stock: refuses a KV connector
    monkeypatch.setenv("TRTLLM_KV_SESSION_LEASE_CONNECTOR", "1")
    ls = K._session_leases_for(_mgr(connector=True))
    assert ls is not None and ls.connector and ls.cap == 48 and not ls.agg_single
    monkeypatch.setenv("TRTLLM_KV_SESSION_LEASE_AGG_SINGLE_TOKEN", "1")
    assert K._session_leases_for(_mgr(connector=True)).agg_single
    monkeypatch.setenv("TRTLLM_KV_SESSION_LEASE", "0")
    assert K._session_leases_for(_mgr(connector=True)) is None  # off


def test_adoption_marks_request_for_the_connector():
    src = inspect.getsource(K.KVCacheManagerV2._adopt_leased_cache)
    assert "req.py_lease_adopted_tokens = int(kv_cache.num_committed_tokens)" in src
    assert "if not self.is_draft:" in src


def test_skip_predicate(monkeypatch):
    adopted = SimpleNamespace(py_lease_adopted_tokens=64)
    plain = SimpleNamespace()
    monkeypatch.delenv(S.LEASE_SKIP_LOOKUP_ENV, raising=False)
    assert not S.lease_skip_lookup(adopted) and not S.lease_skip_lookup(plain)
    monkeypatch.setenv(S.LEASE_SKIP_LOOKUP_ENV, "1")
    assert S.lease_skip_lookup(adopted) and not S.lease_skip_lookup(plain)


def test_follower_skips_probe_and_chain(monkeypatch):
    monkeypatch.setenv(S.LEASE_SKIP_LOOKUP_ENV, "1")
    w = object.__new__(W.MooncakeStoreConnectorWorker)
    w._rank_local_lookup = True
    w._follower_chain = Mock(side_effect=AssertionError("no chain on a skipped follower lookup"))
    w.count_prefix_hit = Mock(side_effect=AssertionError("no probe"))
    w.find_prefix_hit = Mock(side_effect=AssertionError("no probe"))
    req = SimpleNamespace(py_lease_adopted_tokens=64, request_id=1)
    # No probe, no offer: the leader skips this lookup too (0 tokens, CTX-HOSTPATH A2-a local answers).
    assert w.follow_prefix_lookup(req, 64) == 0


def test_leader_skip_keeps_state_then_returns_no_offer():
    src = inspect.getsource(S.MooncakeStoreConnectorScheduler._lookup)
    i_state = src.index("state = self._state_for(request, tokens, scope)")
    i_loads = src.index("if not self._config.role.loads:")
    i_skip = src.index("if lease_skip_lookup(request):")
    i_probe = src.index("candidates = state.chain.hashes[first_block:last_block]")
    assert i_state < i_loads < i_skip < i_probe


def test_lease_lookup_counters():
    sch = object.__new__(S.MooncakeStoreConnectorScheduler)
    sch._note_lease_lookup(None)
    sch._note_lease_lookup((None, 10, 7, {}))
    st = sch._lease_counters()
    assert st == {"lookups": 2, "skipped": 0, "offered": 1, "blocks": 7}


def test_gap_log_off_by_default(monkeypatch):
    monkeypatch.delenv("TRTLLM_KV_SESSION_LEASE_GAP_LOG", raising=False)
    ls, _ = _leases()
    r = _req(1)
    ls.admit(r, r.tokens)
    _finish_and_lease(ls, r, _cache())
    assert not ls._gap_log and ls._put_at == {} and ls._gaps == {}


def test_gap_log_bins_outcomes(monkeypatch):
    monkeypatch.setenv("TRTLLM_KV_SESSION_LEASE_GAP_LOG", "1")
    clock = {"t": 100.0}
    monkeypatch.setattr(K.time, "monotonic", lambda: clock["t"])
    ls, _ = _leases(cap=1)
    # conversation a: first turn (no lease ever put), leased, returns after 3 s and is adopted
    a1 = _req(1, conv="a")
    ls.admit(a1, a1.tokens)
    _finish_and_lease(ls, a1, _cache())
    clock["t"] += 3
    a2 = _req(2, conv="a", prompt=a1.tokens + [5])
    assert ls.admit(a2, a2.tokens) is not None
    # conversation b: leased, then shed by the cap when c is leased; returns after 30 s
    b1 = _req(3, conv="b")
    ls.admit(b1, b1.tokens)
    _finish_and_lease(ls, b1, _cache())
    c1 = _req(4, conv="c")
    ls.admit(c1, c1.tokens)
    _finish_and_lease(ls, c1, _cache())  # cap 1: b is shed
    clock["t"] += 30
    b2 = _req(5, conv="b", prompt=b1.tokens + [6])
    assert ls.admit(b2, b2.tokens) is None
    # conversation c returns diverging: mismatch after 0.5 s more
    clock["t"] += 0.5
    c2 = _req(6, conv="c", prompt=[9] + c1.tokens[1:])
    assert ls.admit(c2, c2.tokens) is None
    edges = K._GAP_EDGES_S
    assert ls._gaps["adopted"][K.bisect.bisect_right(edges, 3)] == 1
    assert ls._gaps["shed"][K.bisect.bisect_right(edges, 30)] == 1
    assert ls._gaps["mismatch"][K.bisect.bisect_right(edges, 30.5)] == 1
    assert ls._gap_first == 3  # a1, b1, c1
    assert "first (no lease ever put) 3" in ls.gap_summary()


# ---- TRTLLM_KV_SESSION_LEASE_GATE_*: load-adaptive lease gate ----


def _gate(off=16, on=8, window=4, shed=2, ratio=0.0):
    return K._LeaseLoadGate(off, on, window, shed, ratio)


def _gated_leases(gate, cap=8):
    close = Mock()
    return K._SessionLeases(cap, 0.8, lambda: [0.1], close, TPB, "target", gate=gate), close


def test_gate_hysteresis_is_step_counted():
    g = _gate()
    # W - 1 hot steps do not close; a step in the band resets the run.
    for _ in range(3):
        assert not g.step(10, 20, 32)
    assert not g.step(10, 12, 32) and g.open
    for _ in range(3):
        assert not g.step(10, 16, 32)
    assert g.step(10, 16, 32) and not g.open  # 4th consecutive step at waiting >= 16 closes
    # Closed: band steps hold, W cold steps reopen.
    for _ in range(10):
        assert not g.step(10, 12, 32)
    assert not g.open
    for _ in range(3):
        assert not g.step(1, 8, 32)
    assert g.step(1, 0, 32) and g.open and g.transitions == 2 and g.steps == 22


def test_gate_active_ratio_trigger():
    g = _gate(ratio=0.75)
    for _ in range(4):
        g.step(24, 0, 32)  # waiting is low but active >= 0.75 x 32
    assert not g.open
    for _ in range(4):
        g.step(24, 0, 32)  # still busy: does not count as cold
    assert not g.open
    for _ in range(4):
        g.step(23, 0, 32)
    assert g.open
    off = _gate(ratio=0.0)
    for _ in range(8):
        off.step(32, 0, 32)
    assert off.open  # ratio 0 = trigger off


def test_gate_closed_stops_new_leases_and_sheds_at_rate_cap():
    g = _gate(shed=2)
    ls, close = _gated_leases(g)
    reqs = [_req(i, conv=f"c{i}") for i in range(1, 6)]
    for r in reqs:
        ls.admit(r, r.tokens)
        _finish_and_lease(ls, r, _cache())
    assert len(ls._leases) == 5 and not close.called
    for _ in range(3):
        ls.note_load(30, 28, 32)
    assert g.open and len(ls._leases) == 5
    ls.note_load(30, 28, 32)  # closes the gate and sheds 2 in the same step
    assert (
        not g.open
        and len(ls._leases) == 3
        and ls.counters["gate_shed"] == 2
        and close.call_count == 2
    )
    # Closed: a lease that still exists is adopted; a finished request is not leased.
    nxt = _req(10, conv="c5", prompt=reqs[4].tokens + [5, 6, 7])
    assert ls.admit(nxt, nxt.tokens) is not None and ls.counters["adopted"] == 1
    assert not ls.can_lease(nxt, _cache(), None) and ls.counters["gated"] == 1
    ls.note_load(30, 28, 32)
    assert len(ls._leases) == 0 and ls.counters["gate_shed"] == 4  # 2 left, at most 2 per step
    ls.note_load(30, 28, 32)
    assert ls.counters["gate_shed"] == 4  # nothing left to shed
    # Reopen after W cold steps; leases are put again.
    for _ in range(4):
        ls.note_load(2, 1, 32)
    assert g.open
    r = _req(20, conv="c20")
    ls.admit(r, r.tokens)
    _finish_and_lease(ls, r, _cache())
    assert len(ls._leases) == 1 and ls.counters["shed"] == 0


def test_gate_decisions_identical_across_managers():
    # Target and draft managers (and every TP rank) get the same counts and must agree step by step.
    seq = [
        (30, w, 32) for w in (20, 20, 3, 20, 20, 20, 20, 12, 0, 0, 0, 0, 30, 30, 30, 30, 1, 1, 1, 1)
    ]
    a, b = _gated_leases(_gate())[0], _gated_leases(_gate())[0]
    hist = []
    for s in seq:
        a.note_load(*s)
        b.note_load(*s)
        hist.append((a.gate.open, b.gate.open))
    assert all(x == y for x, y in hist) and a.gate.transitions == b.gate.transitions == 4


def test_gate_off_by_default_and_fails_loudly(monkeypatch):
    for v in (
        "TRTLLM_KV_SESSION_LEASE_GATE_WAITING_OFF",
        "TRTLLM_KV_SESSION_LEASE_GATE_WAITING_ON",
        "TRTLLM_KV_SESSION_LEASE_GATE_WINDOW_STEPS",
        "TRTLLM_KV_SESSION_LEASE_GATE_SHED_PER_STEP",
        "TRTLLM_KV_SESSION_LEASE_GATE_ACTIVE_RATIO",
    ):
        monkeypatch.delenv(v, raising=False)
    assert K._lease_gate_from_env() is None
    ls, _ = _leases()
    assert ls.gate is None
    assert list(ls.counters) == [
        "admitted",
        "adopted",
        "no_lease",
        "mismatch",
        "mismatch_tail",
        "leased",
        "stale",
        "shed",
    ]
    monkeypatch.setenv("TRTLLM_KV_SESSION_LEASE_GATE_WAITING_OFF", "16")
    g = K._lease_gate_from_env()
    assert (g.waiting_off, g.waiting_on, g.window, g.shed_per_step, g.active_ratio) == (
        16,
        8,
        64,
        4,
        0.0,
    )
    monkeypatch.setenv("TRTLLM_KV_SESSION_LEASE_GATE_WAITING_ON", "16")
    with pytest.raises(ValueError):
        K._lease_gate_from_env()
    monkeypatch.setenv("TRTLLM_KV_SESSION_LEASE_GATE_WAITING_ON", "8")
    monkeypatch.setenv("TRTLLM_KV_SESSION_LEASE_GATE_SHED_PER_STEP", "0")
    with pytest.raises(ValueError):
        K._lease_gate_from_env()
    monkeypatch.setenv("TRTLLM_KV_SESSION_LEASE_GATE_SHED_PER_STEP", "4")
    monkeypatch.setenv("TRTLLM_KV_SESSION_LEASE_GATE_ACTIVE_RATIO", "1.5")
    with pytest.raises(ValueError):
        K._lease_gate_from_env()


def test_executor_feeds_gate_only_when_armed():
    from tensorrt_llm._torch.pyexecutor import py_executor as PE

    src = inspect.getsource(PE.PyExecutor)
    # Every call site is behind the sinks check, right after num_unscheduled_requests is set.
    assert src.count("self._note_lease_load()") == 2
    assert src.count("if self._lease_load_sinks:\n") == 2
    g = _gate(window=1)
    ls, _ = _gated_leases(g)
    ex = SimpleNamespace(
        active_requests=[object()] * 30,
        num_unscheduled_requests=20,
        max_batch_size=32,
        _lease_load_sinks=[ls],
    )
    PE.PyExecutor._note_lease_load(ex)
    assert not g.open and g.steps == 1
