"""Land at enqueue (rank.exec_stage, kv_hooks on_enqueue; opt-in): a request's lookup and landing start when the engine
enqueues it, within a staging budget, in queue order; its executor takes the landed prefix over when it activates the
request. Staged pages give way to the scheduler: a refused chunk, a deficit or the hold-and-wait breaker take staged
landings back (newest first), and they land again later. A queued request cancelled (or never activated within the
TTL) releases its staged landing. Off by default."""
import os
import sys
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from fake_kvcm import FA, TPB  # noqa: E402
from test_trtllm_flow import Deployment, toks  # noqa: E402
import priors  # noqa: E402  (the workload's in-flight dedupe values: tests/priors.py)


def prefix_on_gen_host(d, conv):
    """Turn 1 on ctx 0, handed to the gen, whose decode end spills the prompt to its node's host."""
    r0, g = d.ctx(0), d.gen(0)
    rid, ref, c, m = d.ctx_request(r0, conv, expect_gen=True)
    grid, gc = d.handoff(r0, c, g, ref, conv)
    d.ctx_free(r0, rid, c)
    d.gen_end(g, grid, gc)
    d.pump()


def staged_deployment(budget=1 << 30, **kw):
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, **kw)
    r = d.ctx(1)
    r.stage_budget = budget
    return d, r


def conv_pair(seed=10):
    conv = toks(seed, 41)
    return conv, conv + toks(100 + seed, 7) + toks(200 + seed, 11)


def stage(d, r, ref, conv):
    assert r.exec_stage(ref, np.asarray(conv, np.int64), len(conv), None, None, True)
    d.pump()
    return r._staged.get(ref)


def test_a_request_lands_while_queued_and_its_executor_takes_the_landing_over():
    d, r = staged_deployment()
    conv, conv2 = conv_pair()
    prefix_on_gen_host(d, conv)
    st = stage(d, r, "t2", conv2)
    assert st is not None and st.staged and st.state == "ready" and st.rs is not None and st.landed > 0
    assert r.counters["stage_started"] == 1 and not st.started
    rid, ref, c, m = d.ctx_request(r, conv2, expect_gen=True, ref="t2")
    assert m == st.landed and r.counters["stage_used"] == 1, "activated, it resumes where its staged landing ended"
    assert "t2" not in r._staged and r._ctx[rid] is st and not st.staged
    d.ctx_free(r, rid, c)
    d.check()


def test_over_budget_the_queue_waits_in_order_and_the_rest_land_at_activation():
    d, r = staged_deployment()
    convs = [conv_pair(s) for s in (10, 20, 30)]
    for conv, _ in convs:
        prefix_on_gen_host(d, conv)
    need = r._stage_need(len(convs[0][1]))
    r.stage_budget = need + need // 2  # room for one staged request
    for i, (_, conv2) in enumerate(convs):
        assert r.exec_stage(f"q{i}", np.asarray(conv2, np.int64), len(conv2), None, None, True)
    d.pump()
    assert list(r._staged) == ["q0"] and [x[0] for x in r._stage_q] == ["q1", "q2"], "in queue order"
    assert r.counters["stage_full"] >= 1
    # q1 is taken in before its turn to stage: it lands at activation, as without staging, and leaves the queue
    rid1, _, c1, m1 = d.ctx_request(r, convs[1][1], expect_gen=True, ref="q1")
    assert m1 > 0 and r.counters["stage_activated_unstaged"] == 1 and [x[0] for x in r._stage_q] == ["q2"]
    # q0 activates: its staging bytes free, q2 stages
    rid0, _, c0, m0 = d.ctx_request(r, convs[0][1], expect_gen=True, ref="q0")
    d.pump()
    assert list(r._staged) == ["q2"] and not r._stage_q
    for rid, c in ((rid1, c1), (rid0, c0)):
        d.ctx_free(r, rid, c)
    d.check()


def held_pages(r):
    """FA pages some cache holds (a closed receive cache's published pages stay in the reuse tree, evictable)."""
    return sum(1 for (lg, _), p in r.be.k.pages.items() if lg == FA and p.holders)


def test_a_refused_chunk_takes_staged_landings_back_and_they_land_again():
    d, r = staged_deployment()
    conv, conv2 = conv_pair()
    prefix_on_gen_host(d, conv)
    st = stage(d, r, "t2", conv2)
    assert st.state == "ready" and st.rs is not None
    before = held_pages(r)
    r.stage_backoff_s = 0.05
    r.exec_ctx_pass({999: "page_refused"})  # the scheduler left a chunk out for want of pages
    d.pump()
    assert "t2" not in r._staged and r.counters["stage_released_pressure"] == 1
    assert held_pages(r) < before, "its receive cache's pages went back"
    assert [x[0] for x in r._stage_q] == ["t2"], "back at the front of the queue"
    d.pump()
    assert "t2" not in r._staged, "no staging during the backoff"
    time.sleep(0.06)
    for _ in range(10):  # (one pass is enough unless the machine is loaded: its landing may take a few more)
        d.pump()
        st2 = r._staged.get("t2")
        if st2 is not None and st2.state == "ready":
            break
    assert st2 is not st and st2.state == "ready" and st2.landed > 0, "it lands again"
    rid, _, c, m = d.ctx_request(r, conv2, expect_gen=True, ref="t2")
    assert m == st2.landed
    d.ctx_free(r, rid, c)
    d.check()


def test_a_deficit_and_the_breaker_take_staged_landings_before_active_ones():
    d, r = staged_deployment()
    conv, conv2 = conv_pair()
    prefix_on_gen_host(d, conv)
    r.stage_backoff_s = 0.0
    stage(d, r, "t2", conv2)
    r.exec_ctx_deficit(r.be.pool_group_of(FA) if hasattr(r.be, "pool_group_of") else 0, 4)
    d.pump()
    assert r.counters["stage_pressure_deficit"] == 1 and r.counters["stage_released_pressure"] == 1
    d.pump()
    assert r._staged["t2"].state == "ready"
    r.be.room_bytes = lambda: {FA: 0}  # no room for a chunk: the breaker acts
    r._t_wedge_look = 0.0
    with r._cv:
        assert r._break_wedge([], time.monotonic())
    d.pump()
    assert r.counters["ctx_wedge_unstaged"] == 1 and r.counters["stage_released_pressure"] == 2
    assert r.counters["ctx_wedge_unlanded"] == 0, "no active request's landing was taken back"


def test_a_cancelled_or_forgotten_queued_request_releases_its_staged_landing():
    d, r = staged_deployment()
    conv, conv2 = conv_pair()
    prefix_on_gen_host(d, conv)
    st = stage(d, r, "t2", conv2)
    before = held_pages(r)
    r.exec_unstage("t2")  # cancelled while queued
    d.pump()
    assert "t2" not in r._staged and "t2" not in r._ctx_by_ref and r.counters["stage_released_cancel"] == 1
    assert held_pages(r) < before and st.rs is None
    assert d.svc.stats()["reqs_open"] == 0, "the directory forgot it"
    stage(d, r, "t3", conv2)
    # never activated: released after its TTL (set once its landing started: under a clock that advances at every
    # read, a TTL this short set before was used up by the staging itself)
    r.stage_ttl_s = 0.01
    time.sleep(0.02)
    d.pump()
    assert "t3" not in r._staged and r.counters["stage_released_ttl"] == 1
    d.check()


def test_a_staged_admit_waits_for_the_request_computing_its_prefix():
    """In-flight dedupe: the staged request's lookup waits for the active request computing the same prefix, then
    lands it (the staged request computes nothing)."""
    d, r = staged_deployment(sets={"dedupe": True}, svc=priors.service())
    d.svc.dedupe_min_tokens, d.svc.dedupe_wait_s = 1, 30.0
    r0 = d.ctx(0)
    conv = toks(10, 41)
    d.rid += 1
    rid_a = d.rid
    tokens = np.asarray(conv, np.int64)
    d.remember(tokens)
    r0.exec_admit(rid_a, "A", tokens, len(conv), None, None, True)
    for _ in range(50):
        if not r0.exec_pending([rid_a]):
            break
        d.pump(5)
    conv2 = conv + toks(100, 7)
    st = stage(d, r, "B", conv2)
    assert d.svc.counters["dedupe_parked"] == 1 and st.state == "asked", "B waits for A's prefill"
    kv = r0.be.k
    c = kv.new_cache(tokens, len(conv) - 1)
    pos = len(c.fa) * TPB
    while pos < len(conv):
        end = min(len(conv), pos + 12)
        kv.grow(c, -(-end // TPB))
        kv.write_pattern(c, pos // TPB, -(-end // TPB))
        r0.exec_chunk(rid_a, c, end, end == len(conv))
        kv.commit(c, end)
        pos = end
    r0.exec_prefill_end(rid_a, c)
    d.pump()
    assert st.state == "ready" and st.landed > 0, "B landed A's prefix"
    rid_b, _, cb, m = d.ctx_request(r, conv2, expect_gen=True, ref="B")
    assert m == st.landed
    d.ctx_free(r0, rid_a, c)
    d.ctx_free(r, rid_b, cb)
    d.check()


def admit(d, rank, ref, conv, wait=True):
    """The executor takes request `ref` into its active set (exec_admit); with `wait`, until its landing is in."""
    d.rid += 1
    tokens = np.asarray(conv, np.int64)
    d.remember(tokens)
    rank.exec_admit(d.rid, ref, tokens, len(conv), None, None, True)
    for _ in range(50 if wait else 1):
        if not rank.exec_pending([d.rid]):
            break
        d.pump(5)
    return d.rid


def prefill(d, rank, rid, conv, chunk=12):
    """The engine computes request `rid` from its reused prefix on and reports its prefill. Returns (cache, reused
    blocks)."""
    kv = rank.be.k
    c = kv.new_cache(np.asarray(conv, np.int64), len(conv) - 1)
    m = len(c.fa)
    pos = m * TPB
    while pos < len(conv):
        end = min(len(conv), pos + chunk)
        kv.grow(c, -(-end // TPB))
        kv.write_pattern(c, pos // TPB, -(-end // TPB))
        rank.exec_chunk(rid, c, end, end == len(conv))
        kv.commit(c, end)
        pos = end
    rank.exec_prefill_end(rid, c)
    d.pump()
    return c, m


def sources(d):
    return sorted(q.ref for lst in d.svc.core.inflight.values() for q in lst)


def test_a_staged_request_makes_no_later_request_wait_for_it():
    """In-flight dedupe: a staged request computes nothing yet, so it is no dedupe source (ADMIT "staged"): a later
    request with the same prefix computes it at once instead of waiting dedupe_wait_s for it. Activated (ACTIVE), the
    staged request is a source until its prefill report."""
    d, r = staged_deployment(sets={"dedupe": True}, svc=priors.service())
    d.svc.dedupe_min_tokens, d.svc.dedupe_wait_s = 1, 30.0
    conv = toks(10, 41)  # in no cache: B's plan computes all of it
    st = stage(d, r, "B", conv)
    assert st is not None and st.staged and d.svc.counters["admits_staged"] == 1
    assert "B" in d.svc.core.reqs and not sources(d), "B is registered, but no dedupe source"
    t0 = time.monotonic()
    r0 = d.ctx(0)
    rid_c = admit(d, r0, "C", conv + toks(100, 15))
    assert not r0.exec_pending([rid_c]) and time.monotonic() - t0 < d.svc.dedupe_wait_s / 10
    assert d.svc.counters["dedupe_parked"] == 0, "C did not wait for B"
    assert sources(d) == ["C"]
    cc, mc = prefill(d, r0, rid_c, conv + toks(100, 15))
    assert mc == 0 and not sources(d), "C computed the prefix itself"
    rid_b = admit(d, r, "B", conv)  # B activates: from now on it computes
    d.pump()
    assert r.counters["stage_used"] == 1 and d.svc.counters["dedupe_source_active"] == 1
    assert sources(d) == ["B"]
    cb, _ = prefill(d, r, rid_b, conv)
    assert not sources(d), "a source until its prefill report"
    d.ctx_free(r0, rid_c, cc)
    d.ctx_free(r, rid_b, cb)
    d.check()


def test_a_staged_admit_activated_while_it_waits_is_a_source_once_answered():
    """A staged admit parked behind the request computing its prefix, whose request activates meanwhile: answered,
    it is a dedupe source at once (it computes past the prefix it lands)."""
    d, r = staged_deployment(sets={"dedupe": True}, svc=priors.service())
    d.svc.dedupe_min_tokens, d.svc.dedupe_wait_s = 1, 30.0
    r0 = d.ctx(0)
    conv = toks(10, 41)
    rid_a = admit(d, r0, "A", conv)
    conv2 = conv + toks(100, 15)
    st = stage(d, r, "B", conv2)
    assert d.svc.counters["dedupe_parked"] == 1 and st.state == "asked", "B waits for A's prefill"
    rid_b = admit(d, r, "B", conv2, wait=False)
    d.pump()
    assert d.svc.counters["active_parked"] == 1 and r.exec_pending([rid_b])
    ca, _ = prefill(d, r0, rid_a, conv)
    assert st.state == "ready" and st.landed > 0, "B landed A's prefix"
    assert sources(d) == ["B"] and d.svc.counters["admits_staged"] == 0
    cb, mb = prefill(d, r, rid_b, conv2)
    assert mb == st.landed and not sources(d)
    d.ctx_free(r0, rid_a, ca)
    d.ctx_free(r, rid_b, cb)
    d.check()


def test_staged_admits_take_no_place_of_the_ranks_dedupe_quota():
    """dedupe_max_per_rank bounds the active requests of a rank that wait for a dedupe source (the rank idles on
    them). Staged admits waiting for one neither count nor are held back: with a quota of one, the staged B and C wait
    beside the active D, and only a second active request (E) finds the quota full and computes."""
    d, r = staged_deployment(sets={"dedupe": True}, svc=priors.service())
    d.svc.dedupe_min_tokens, d.svc.dedupe_wait_s, d.svc.dedupe_max_per_rank = 1, 30.0, 1
    r0 = d.ctx(0)
    conv = toks(10, 41)
    rid_a = admit(d, r0, "A", conv)  # computes the prefix: the dedupe source
    convs = {x: conv + toks(100 + i, 15) for i, x in enumerate("BCDE")}
    for x in "BC":
        stage(d, r, x, convs[x])
    assert d.svc.counters["dedupe_parked_staged"] == 2 and d.svc.counters["dedupe_rank_full"] == 0
    rid_d = admit(d, r, "D", convs["D"], wait=False)
    d.pump()
    assert d.svc.counters["dedupe_parked"] == 3 and d.svc.counters["dedupe_rank_full"] == 0, \
        "the active D waits: the staged waiters took no place"
    rid_e = admit(d, r, "E", convs["E"])
    assert d.svc.counters["dedupe_rank_full"] == 1 and not r.exec_pending([rid_e]), "the quota holds for active ones"
    ca, _ = prefill(d, r0, rid_a, conv)
    assert all(r._staged[x].landed > 0 for x in "BC") and not r.exec_pending([rid_d]), "all three landed A's prefix"
    rids = {"D": rid_d, "E": rid_e}
    for x in "BC":
        rids[x] = admit(d, r, x, convs[x])
    caches = {x: prefill(d, r, rids[x], convs[x])[0] for x in "BCDE"}
    d.ctx_free(r0, rid_a, ca)
    for x in "BCDE":
        d.ctx_free(r, rids[x], caches[x])
    d.check()


def test_enqueue_fields_read_the_executor_request_binding(monkeypatch):
    """on_enqueue sees the ``tllm_executor.Request`` binding: the disaggregated id is its own attribute (the context
    server's executor takes it as its request id), fast input tokens come first, lora_config may be None."""
    import types

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector as C

    kv2 = types.ModuleType("tensorrt_llm.runtime.kv_cache_manager_v2")
    kv2.ReuseScope = lambda lora_id, salt: ("scope", lora_id, salt)
    for name in ("tensorrt_llm", "tensorrt_llm.runtime"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, kv2.__name__, kv2)
    kvcm = types.SimpleNamespace(_derive_reuse_salt=lambda s: None if s is None else f"d:{s}")
    ex = types.SimpleNamespace(kv_cache_manager=kvcm)

    class RequestType:
        def __init__(self, name):
            self.name = name

        def __str__(self):
            return f"RequestType.{self.name}"

    req = types.SimpleNamespace(disagg_request_id=7, input_token_ids=[9, 9], input_token_ids_array=[1, 2, 3],
                                lora_config=None, cache_salt="s", request_type=RequestType("REQUEST_TYPE_CONTEXT_ONLY"))
    ref, tokens, plen, scope, salt, expect_gen = C._enqueue_fields(req, ex)
    assert ref == "7" and tokens.tolist() == [1, 2, 3] and plen == 3
    assert scope == ("scope", None, "d:s") and salt == b"salt:s" and expect_gen
    req.input_token_ids_array = None
    req.lora_config = types.SimpleNamespace(task_id=4)
    req.request_type = RequestType("REQUEST_TYPE_CONTEXT_AND_GENERATION")
    ref, tokens, _, scope, salt, expect_gen = C._enqueue_fields(req, ex)
    assert tokens.tolist() == [9, 9] and scope[1] == 4 and salt == b"lora:4|salt:s" and not expect_gen
    req.disagg_request_id = None
    assert C._enqueue_fields(req, ex) is None, "no disaggregated id: admitted at activation"


def test_off_by_default():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    r = d.ctx(1)
    assert r.stage_budget == 0
    assert not r.exec_stage("x", np.asarray(toks(1, 41), np.int64), 41, None, None, True)
    assert not r._stage_q and not r._staged


def test_attention_dp_stages_only_through_the_predicted_rank_hooks(monkeypatch):
    """Under attention DP rank 0's ingress (on_enqueue) stages nothing; ctx_stage stages on the predicted rank when the
    engine declares ctx_early_stage, and ctx_unstage releases a request bound elsewhere."""
    import types

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import caps as CP
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector as C

    calls = []
    rank = types.SimpleNamespace(role="ctx", stage_budget=1 << 30, tpctx=None,
                                 exec_stage=lambda *f: calls.append(("stage", f[0])),
                                 exec_unstage=lambda ref: calls.append(("unstage", ref)))
    monkeypatch.setattr(C, "_enqueue_fields", lambda req, ex: (str(req), None, 0, None, None, True))
    hooks = C.AtriumHooks.__new__(C.AtriumHooks)
    hooks.rank, hooks.executor = rank, None
    for record, staged in ((CP.CLASSES["C1"], False),
                           (CP.Capabilities("ctx", "fetch", "whole", 4, CP.DEPLOYED_HOOKS | {"ctx_early_stage"}), True)):
        calls.clear()
        rank.cfg = types.SimpleNamespace(caps=record)
        hooks.on_enqueue([1, 2])
        assert calls == [], "rank 0's ingress never stages under attention DP"
        hooks.ctx_stage([3])
        hooks.ctx_unstage([3])
        assert calls == ([("stage", "3"), ("unstage", "3")] if staged else [("unstage", "3")])
    rank.cfg = types.SimpleNamespace(caps=CP.CLASSES["C2"])
    calls.clear()
    hooks.on_enqueue([4])
    hooks.ctx_stage([5])
    assert calls == [("stage", "4")], "a one-GPU server stages at its ingress, not through ctx_stage"
