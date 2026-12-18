# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefix streaming's engine seams on a TensorRT-LLM rank (prefixstream.py, caps.py): what the capability record reads
of the engine's prefix_stream module, where the switch engages, what the rank attaches, and the context rank's release
verdict: rank-local, no lock the pool thread takes, within its budget (TensorRT-LLM logs a query over 100 us)."""
import os
import sys
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import caps as C  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import prefixstream as PS  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
import fake_prefix_stream as fps  # noqa: E402
from test_trtllm_prefix_stream import first_turn, world, writes  # noqa: E402
from fake_kvcm import TPB  # noqa: E402
from test_trtllm_flow import toks  # noqa: E402

#: the engine's budget for one verdict query on its executor thread (prefix_stream.VERDICT_BUDGET_US)
BUDGET_US = 100.0


def test_the_record_reads_the_engines_prefix_stream_seams():
    assert C.prefix_stream_seams(fps.EXECUTOR, None) == frozenset()
    assert C.prefix_stream_seams(fps.EXECUTOR, fps.Module(on=False)) == frozenset()
    assert C.prefix_stream_seams(fps.EXECUTOR, fps.Module()) == {"prefix_stream", "release_verdict", "prefix_lander"}
    # no release at prefill end, or a KV cache manager that cannot release a prefix: no verdict seam
    assert "release_verdict" not in C.prefix_stream_seams(fps.EXECUTOR, fps.Module(prefill_end=False))
    assert "release_verdict" not in C.prefix_stream_seams(object(), fps.Module())
    rec = C.read(fps.EXECUTOR, "ctx", None, prefix_stream=fps.Module())
    assert {"prefix_stream", "release_verdict"} <= rec.hooks and rec.releases_at_prefill_end
    assert not C.read(fps.EXECUTOR, "ctx", None, prefix_stream=None).releases_prefix
    # (an engine without the module: the default reads none)
    assert not C.read(fps.EXECUTOR, "ctx", None).releases_prefix


def test_the_switch_engages_on_a_context_server_whose_engine_streams_prefixes():
    seams = frozenset({"prefix_stream", "release_verdict"})
    row = next(sw for sw in C.SWITCHES if sw.name == "TRTLLM_ATRIUM_PREFIX_RELEASE")
    for mode in ("receive", "prefill_end", "RECEIVE"):
        env = {"TRTLLM_ATRIUM_PREFIX_RELEASE": mode}
        on, idle = C.engaged(C.Capabilities("ctx", "fetch", "whole", 4, C.DEPLOYED_HOOKS | seams), env)
        assert on == ["TRTLLM_ATRIUM_PREFIX_RELEASE"] and not idle
        on, idle = C.engaged(C.Capabilities("ctx", "arrival", "whole", 1, C.DEPLOYED_HOOKS | seams), env)
        assert on == ["TRTLLM_ATRIUM_PREFIX_RELEASE"]
        for cls in C.CLASSES.values():  # (no deployed engine streams prefixes yet: idle in every class)
            on, idle = C.engaged(cls, env)
            assert not on and idle == [f"TRTLLM_ATRIUM_PREFIX_RELEASE (needs {row.needs})"]
        on, idle = C.engaged(C.Capabilities("ctx", "instance", "split", 4, C.LOCKSTEP_HOOKS | seams), env)
        assert not on and idle  # (an attention-TP member: idle)
    for off in ({}, {"TRTLLM_ATRIUM_PREFIX_RELEASE": "off"}, {"TRTLLM_ATRIUM_PREFIX_RELEASE": "yes"}):
        assert C.prefix_release_mode(off) == "off"
        assert C.engaged(C.Capabilities("ctx", "fetch", "whole", 4, C.DEPLOYED_HOOKS | seams), off) == ([], [])


def test_attach_installs_the_verdict_only_where_it_engages():
    d, mods = world()
    r0, g = d.ctx(0), d.gen(0)
    mod = mods[r0.cfg.name]
    assert r0._ps_mode == "prefill_end" and mod.get_release_verdict() is r0._ps_verdict
    assert PS.VERDICT.rank is d.ctx(1)  # (the module's object: the last context rank attached in this process)
    assert d.svc.parts[r0.cfg.name].declares(P.CAP_PREFIX_RELEASE)
    assert g._ps_mode == "off" and isinstance(mods[g.cfg.name].get_release_verdict(), fps._No)
    # without the engine's module, or a record without the seam: nothing
    r0._ps_mode = "off"
    assert r0.ps_attach(None, env={"TRTLLM_ATRIUM_PREFIX_RELEASE": "prefill_end"}) == "off"
    caps, r0.cfg.caps = r0.cfg.caps, C.CLASSES["C1"]
    assert r0.ps_attach(fps.Module(), env={"TRTLLM_ATRIUM_PREFIX_RELEASE": "prefill_end"}) == "off"
    r0.cfg.caps = caps
    # an engine that releases at receive only: prefill_end falls back to receive, no verdict installed
    m2 = fps.Module(prefill_end=False)
    r0.cfg.caps = C.Capabilities("ctx", "fetch", "whole", 4, C.DEPLOYED_HOOKS | {"prefix_stream"})
    assert r0.ps_attach(m2, env={"TRTLLM_ATRIUM_PREFIX_RELEASE": "prefill_end"}) == "receive"
    assert isinstance(m2.get_release_verdict(), fps._No)
    # the engine loaded the module's object (TRTLLM_PREFIX_STREAM_VERDICT=...prefixstream:VERDICT): it stays
    r0.cfg.caps, r0._ps_mode = caps, "off"
    m3 = fps.Module()
    m3.set_release_verdict(PS.VERDICT)
    assert r0.ps_attach(m3, env={"TRTLLM_ATRIUM_PREFIX_RELEASE": "prefill_end"}) == "prefill_end"
    assert m3.get_release_verdict() is PS.VERDICT and PS.VERDICT.rank is r0


def test_hints_and_the_engines_k():
    assert PS.gen_host("http://gen-a.cluster.local:8336") == "gen-a"
    assert PS.gen_host("node1:8000") == "node1" and PS.gen_host("node1") == "node1"
    assert PS.gen_host("http://10.1.2.3:80/v1") == "10.1.2.3" and PS.gen_host("[fe80::1]:80") == "fe80::1"
    assert PS.gen_host(None) is None and PS.gen_host("") is None
    p = fps.Req(1, "x", 41, k=8).py_disaggregated_params
    assert PS.engine_blocks(p, 41, 4) == 8 and PS.engine_blocks(p, 29, 4) == 7  # (the last token's block travels)
    p.retry_of = 7
    assert PS.engine_blocks(p, 41, 4) == 0  # (a retry takes the whole prompt)
    assert PS.engine_blocks(fps.Req(1, "x", 41).py_disaggregated_params, 41, 4) == 0


class Spy:
    """A lock that counts its acquisitions."""

    def __init__(self, inner):
        self.inner, self.n = inner, 0

    def acquire(self, *a, **kw):
        self.n += 1
        return self.inner.acquire(*a, **kw)

    def release(self):
        return self.inner.release()

    def __enter__(self):
        self.n += 1
        return self.inner.__enter__()

    def __exit__(self, *a):
        return self.inner.__exit__(*a)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _prefilled(k=6, **kw):
    """A request at prefill end on ctx 0 whose STAGED holds [0, k) in node1's host (the verdict not asked yet);
    ``kw``: the world's (``hook``: its engine tells each release)."""
    d, mods = world(**kw)
    r0 = d.ctx(0)
    conv = toks(5, 41)
    first_turn(d, conv)
    mod = mods[r0.cfg.name]
    rid, ref, c, m, req, _ = fps.ctx_prefill(d, r0, mod, conv + toks(105, 18), k=k, verdict=False)
    assert r0._ctx[rid].ps_staged >= k
    req.py_prefix_ctx_responded = False  # (the verdict comes before the response)
    return d, r0, mod.get_release_verdict(), rid, req


def test_the_verdict_takes_no_lock_and_sends_nothing():
    d, r0, v, rid, req = _prefilled()
    cv, hold = Spy(r0._cv), Spy(r0._hold_lock)
    r0._cv, r0._hold_lock = cv, hold
    sent = []
    send = r0.ch.send
    r0.ch.send = lambda m: (sent.append(m), send(m))
    jobs = len(r0._jobs)
    assert v.release_ok(req, 6) is True
    assert not v.release_ok(req, 99)
    assert cv.n == 0 and hold.n == 0 and sent == []
    assert len(r0._jobs) == jobs + 1 and r0._jobs[-1][0] == "ps_release"  # (RELEASE goes from the pool thread)
    r0._cv, r0._hold_lock = cv.inner, hold.inner
    d.pump()
    assert [m["t"] for m in sent] == [P.RELEASE] and sent[0]["k"] == 6


def test_the_verdict_is_within_its_budget_and_timed():
    d, r0, v, rid, req = _prefilled()
    st = r0._ctx[rid]
    n = 2000
    for _ in range(n):
        v.release_ok(req, st.ps_staged + 1)  # (the no path: nothing queued)
    lat = r0.lat["ps_verdict_us"]
    assert lat.n == n and not any(j[0] == "ps_release" for j in r0._jobs)
    s = lat.summary()
    assert s["p50"] < BUDGET_US, s
    if os.environ.get("ATRIUM_PERF_TESTS") == "1":  # (the wall-clock bound: opt-in)
        assert s["p99"] < BUDGET_US, s
    t0 = time.perf_counter()
    for _ in range(n):
        v.release_ok(req, st.ps_staged + 1)
    assert (time.perf_counter() - t0) / n * 1e6 < BUDGET_US
    assert np.isfinite(s["max"])


# ------------------------------------------------------------------------------------------------- the generation rank
def test_the_gen_switch_engages_where_the_engine_waits_for_a_lander_and_heads_are_whole():
    seams = frozenset({"prefix_stream", "prefix_lander"})
    env = {"TRTLLM_ATRIUM_GEN_LANDING": "1"}
    row = next(sw for sw in C.SWITCHES if sw.name == "TRTLLM_ATRIUM_GEN_LANDING")
    assert C.engaged(C.Capabilities("gen", "fetch", "whole", 16, C.DEPLOYED_HOOKS | seams), env)[0] == [row.name]
    for c in (*C.CLASSES.values(), C.Capabilities("gen", "instance", "split", 8, C.LOCKSTEP_HOOKS | seams),
              C.Capabilities("ctx", "fetch", "whole", 4, C.DEPLOYED_HOOKS | seams)):
        assert C.engaged(c, env) == ([], [f"{row.name} (needs {row.needs})"])  # (no deployed engine has the seam yet)
    assert C.engaged(C.Capabilities("gen", "fetch", "whole", 16, C.DEPLOYED_HOOKS | seams), {}) == ([], [])


def test_the_lander_answers_failed_for_what_it_cannot_land():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import genlanding as GL

    assert GL.Lander(None, fps.LandingState).poll(7) == fps.LandingState.FAILED  # (no rank bound)
    d, mods = world()
    g = d.gen(0)
    lander = mods[g.cfg.name].get_lander()
    assert lander is g._gl_lander and GL.LANDER.rank is d.gen(1)  # (the last generation rank attached)
    req = fps.Req(900, "x", 41, k=4, hint=None)
    sent = []
    send = g.ch.send
    g.ch.send = lambda m: (sent.append(m), send(m))
    lander.start(900, req, 4, {1: [5, 6, 7, 8], 0: [1, 2, 3, 4]}, None)  # (another group than its FA group)
    lander.start(901, req, 4, {1: [5, 6, 7]}, None)  # (another length than k)
    d.pump()
    assert lander.poll(900) == lander.poll(901) == fps.LandingState.FAILED and g.counters["gen_land_refused"] == 2
    assert lander.poll(902) == fps.LandingState.FAILED  # (never started)
    assert not [m for m in sent if m["t"] == P.GEN_ADMIT]


def test_the_landing_is_paced_per_path():
    d, mods = world()
    r0, g = d.ctx(0), d.gen(1)
    conv = toks(9, 41)
    first_turn(d, conv)
    conv2 = conv + toks(109, 18)
    rid, ref, c, m, req, yes = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv2, k=6)
    assert yes is True
    g._gl_slice = 1
    g._gl_rate["ce"] = 1.0  # (one byte a second: the first slice goes, the next one only much later)
    grid, gc, greq, state, kout = fps.gen_admit(d, g, mods[g.cfg.name], ref, conv2, k=6, released=True, polls=8)
    rec = g._gl[grid]
    assert state == fps.LandingState.PENDING and rec.next == 1 and len(rec.chunks) == 6
    assert g.counters["gen_land_rung1"] == 0 and rec.bytes["ce"] == g.be.page_bytes(g.fa_lg)
    g._gl_rate["ce"] = 0.0  # (unpaced: the rest goes at once)
    d.pump()
    assert g._gl_lander.poll(grid) == fps.LandingState.DONE_STAGED and g.counters["gen_land_rung1"] == 1
    d.verify_cache(g.be.k, gc, conv2, 6)
    fps.gen_receive(d, r0, c, g, ref, conv2, 6, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    d.check()


# ------------------------------------------------------------------------------- the lander's cancel: quiescence
def _gen_pages(g, gc, k):
    """The bytes of the first ``k`` pages of the generation cache ``gc`` on ``g``'s GPU, per pool."""
    from fake_kvcm import FA, POOLS

    mem = g.be.world.mem[g.be.gpu_store()][FA]
    return [np.array(mem[p][np.asarray(gc.fa[:k])], copy=True) for p in range(POOLS[FA])]


def _same(a, b) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def _no_wait(rank):
    """Spies on the locks the pool thread takes, and a backend whose sync fails: what the cancel must not touch."""
    cv, hold = Spy(rank._cv), Spy(rank._hold_lock)
    rank._cv, rank._hold_lock = cv, hold
    sync = rank.be.sync

    def no_sync(ev):
        raise AssertionError("cancel waited on an event")

    rank.be.sync = no_sync
    return lambda: (setattr(rank, "_cv", cv.inner), setattr(rank, "_hold_lock", hold.inner),
                    setattr(rank.be, "sync", sync), cv.n + hold.n)[-1]


@pytest.mark.parametrize("cancelled", [True, False])
def test_a_cancel_waits_for_a_posted_nic_read_and_nothing_is_written_after_cancelled(cancelled):
    """Rung 2's NIC reads are posted and do not end (the fake NIC holds them until ``end_hung``): the cancel returns at
    once, the poll stays non-terminal while they run, CANCELLED (FAILED: an engine without that member) once they
    ended, and the pages are never written after it."""
    from test_trtllm_prefix_stream import _unreadable_staged, second_turn

    d, mods = world(gen_nodes=2, engine={"cancelled": cancelled})
    r0, g = d.ctx(0), d.gen(0)  # (node1: the staged copy is unreadable, the main copy rests in node2's host)
    mod = mods[g.cfg.name]
    S = mod.LandingState
    k = 6
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods, k, first_gen=2)
    assert yes is True
    _unreadable_staged(g)
    g.be.hang_reads = True
    grid, gc, greq, state, kout = fps.gen_admit(d, g, mod, ref, conv2, k=k, released=True, polls=8)
    rec = g._gl[grid]
    assert state == S.PENDING and rec.rung == 2 and rec.nic and g.be.hung and rec.posted
    lander = mod.get_lander()
    undo = _no_wait(g)
    lander.cancel(grid)
    assert undo() == 0  # (no lock, no wait)
    for _ in range(5):
        assert lander.poll(grid) == S.PENDING  # (the read may still write the pages)
        d.pump(1)
    assert g.counters["gen_land_cancel_inflight"] == 1 and d.svc.counters["gen_land_failed_kept"] == 0
    g.be.end_hung()  # (the read ends: its bytes arrive now, before the terminal answer)
    st, n = fps.cancel_wait(d, lander, mod, grid)
    assert st == (S.CANCELLED if cancelled else S.FAILED) and n >= 1
    after = _gen_pages(g, gc, k)
    w = writes(g)
    d.pump()
    assert _same(after, _gen_pages(g, gc, k)) and not w and not g.be.hung  # (nothing written after it)
    assert lander.poll(grid) == S.FAILED  # (an ended landing is unknown)
    assert g.counters["gen_land_failed"] == 1 and d.svc.counters["gen_land_failed_kept"] == 1  # (reported once quiet)
    assert not g.exec_adopt(grid, gc)  # (released, not landed: the engine frees it, nothing claimed)
    g.be.k.close(gc)
    d.ctx_free(r0, rid, c)
    d.check()


def test_a_cancel_waits_for_the_copy_engines_event_and_posts_no_more_slices():
    d, mods = world()
    r0, g = d.ctx(0), d.gen(1)
    mod = mods[g.cfg.name]
    S = mod.LandingState
    conv = toks(11, 41)
    first_turn(d, conv)
    conv2 = conv + toks(111, 18)
    rid, ref, c, m, req, yes = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv2, k=6)
    assert yes is True
    g._gl_slice = 1
    g._gl_rate["ce"] = 1.0  # (one slice issued; the next ones only much later)
    grid, gc, greq, state, kout = fps.gen_admit(d, g, mod, ref, conv2, k=6, released=True, polls=8)
    rec = g._gl[grid]
    assert state == S.PENDING and rec.next == 1 and rec.ev is not None
    g.be.events[rec.ev] = 1 << 60  # (the copy engine's copy runs on)
    g._gl_rate["ce"] = 0.0  # (unpaced from now on: a slice the cancel did not stop would go at once)
    undo = _no_wait(g)
    mod.get_lander().cancel(grid)
    assert undo() == 0
    for _ in range(5):
        assert mod.get_lander().poll(grid) == S.PENDING
        d.pump(1)
    assert rec.next == 1 and g.counters["gen_land_rung1"] == 0  # (no slice after the cancel)
    g.be.events[rec.ev] = 0  # (the copy ends)
    st, n = fps.cancel_wait(d, mod.get_lander(), mod, grid)
    assert st == S.CANCELLED and rec.quiet and g.counters["gen_land_failed"] == 1
    assert not g.exec_adopt(grid, gc)
    g.be.k.close(gc)
    d.ctx_free(r0, rid, c)
    d.check()


@pytest.mark.parametrize("when", ["before_admission", "before_the_fence"])
def test_a_cancel_before_anything_was_posted_is_cancelled_at_the_next_poll(when):
    d, mods = world()
    r0, g = d.ctx(0), d.gen(1)
    mod = mods[g.cfg.name]
    S = mod.LandingState
    conv = toks(13, 41)
    first_turn(d, conv)
    conv2 = conv + toks(113, 18)
    rid, ref, c, m, req, yes = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv2, k=6)
    lander = mod.get_lander()
    sent = []
    send = g.ch.send
    g.ch.send = lambda msg: (sent.append(msg), send(msg))
    if when == "before_admission":  # (started, cancelled before the pool thread saw it)
        d.rid += 1
        grid = d.rid
        greq = fps.Req(grid, ref, len(conv2), k=6, hint=None)
        gc = g.be.k.new_cache(np.asarray(conv2, np.int64), None)
        g.be.k.grow(gc, -(-len(conv2) // TPB), history=len(conv2))
        lander.start(grid, greq, 6, {g.fa_lg: [int(x) for x in gc.fa[:6]]}, None)
    else:  # (admitted and planned; the admission fence never completes)
        grid, gc, greq, state, kout = fps.gen_admit(d, g, mod, ref, conv2, k=6, released=True, fence=False, polls=5)
        assert state == S.PENDING and not g._gl[grid].posted
    lander.cancel(grid)
    assert lander.poll(grid) == S.CANCELLED  # (no pump between: nothing was posted)
    d.pump()
    admits = [x for x in sent if x["t"] == P.GEN_ADMIT]
    landed = [x for x in sent if x["t"] == P.LANDED]
    if when == "before_admission":
        assert not admits and not landed  # (the service never heard of it)
    else:
        assert len(admits) == 1 and landed == [{"t": P.LANDED, "req": ref, "ok": False}]
    assert g.counters["gen_land_cancelled"] == 1 and not g._gl_live
    g.be.k.close(gc)  # (released: the engine fails it for the router's retry)
    d.ctx_free(r0, rid, c)
    d.check()


def test_a_cancel_of_an_id_with_nothing_in_flight_is_cancelled_at_its_next_poll():
    """The engine's gate cancels a FAILED landing too, and may cancel an id the lander never saw: CANCELLED at the
    next poll either way (a lander that kept answering FAILED would hold the request forever)."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import genlanding as GL

    assert GL.Lander.reports_cancelled is True and GL.LANDER.reports_cancelled is True
    free = GL.Lander(None, fps.LandingState)  # (no rank bound)
    assert free.poll(5) == fps.LandingState.FAILED
    free.cancel(5)
    assert free.poll(5) == fps.LandingState.CANCELLED and free.poll(5) == fps.LandingState.FAILED
    d, mods = world()
    g = d.gen(0)
    lander = mods[g.cfg.name].get_lander()
    req = fps.Req(900, "x", 41, k=4, hint=None)
    lander.start(900, req, 4, {1: [5, 6, 7]}, None)  # (refused at once: FAILED)
    assert lander.poll(900) == fps.LandingState.FAILED
    for rid in (900, 901):  # (reported FAILED; never seen)
        lander.cancel(rid)
        assert lander.poll(rid) == fps.LandingState.CANCELLED
        assert lander.poll(rid) == fps.LandingState.FAILED  # (an ended id is unknown again)


# ------------------------------------------------------------------------------------------ the landing's expected time
def test_start_returns_the_expected_seconds_of_the_rung_it_starts_on():
    """start's ETA (the engine's deadline is max(its floor, 1.5 x ETA)): the bytes the landing writes (slots of -1 are
    not) over the paced rate of the path it starts on, plus the fixed cost of one source; unpaced, the rate this rank
    measured on that path; None while neither is known; None for a landing refused at once."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import genlanding as GL

    d, mods = world()
    g = d.gen(1)
    lander = mods[g.cfg.name].get_lander()
    pb = g.be.page_bytes(g.fa_lg)
    req = fps.Req(900, "x", 41, k=4, hint=None)
    g._gl_rate.update(ce=33e9, nic=15e9)
    eta = lander.start(900, req, 4, {g.fa_lg: [5, 6, -1, 8]}, None)
    assert eta == pytest.approx(3 * pb / 15e9 + GL.ETA_SOURCE_S)  # (no copy staged toward it known: the NIC's)
    g._gl_rate.update(ce=0.0, nic=0.0)  # (the code's default: unpaced)
    assert lander.start(901, req, 4, {g.fa_lg: [5, 6, 7, 8]}, None) is None
    assert g.counters["gen_land_eta_unknown"] == 1
    g._gl_measured["nic"] = 10e9
    assert lander.start(902, req, 4, {g.fa_lg: [5, 6, 7, 8]}, None) == pytest.approx(4 * pb / 10e9 + GL.ETA_SOURCE_S)
    assert lander.start(903, req, 4, {g.fa_lg: [5, 6, 7]}, None) is None  # (refused at once)
    g._gl_place = ("srv", 1)
    g._gl_measured["ce"] = 40e9
    hinted = fps.Req(905, "x", 41, k=4, hint=None, rank_hint=1)  # (staged toward this rank: its node's host)
    assert lander.start(905, hinted, 4, {g.fa_lg: [5, 6, 7, 8]}, None) == pytest.approx(4 * pb / 40e9
                                                                                      + GL.ETA_SOURCE_S)
    other = fps.Req(906, "x", 41, k=4, hint=None, rank_hint=0)  # (toward another rank)
    assert lander.start(906, other, 4, {g.fa_lg: [5, 6, 7, 8]}, None) == pytest.approx(4 * pb / 10e9
                                                                                     + GL.ETA_SOURCE_S)
    assert GL.Lander(None, fps.LandingState).start(904, req, 4, {g.fa_lg: [5, 6, 7, 8]}, None) is None
    for rid in (900, 901, 902, 903, 905, 906):
        lander.cancel(rid)
        assert fps.cancel_wait(d, lander, mods[g.cfg.name], rid)[0] == fps.LandingState.CANCELLED


def test_an_unpaced_path_is_measured_on_landings_of_a_slice_or_more():
    d, mods = world()
    r0, g = d.ctx(0), d.gen(1)
    conv = toks(15, 41)
    first_turn(d, conv)
    conv2 = conv + toks(115, 18)
    rid, ref, c, m, req, yes = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv2, k=6)
    assert yes is True and g._gl_measured == {"ce": 0.0, "nic": 0.0}
    g._gl_slice = 1  # (every landing writes a slice or more)
    grid, gc, greq, state, kout = fps.gen_admit(d, g, mods[g.cfg.name], ref, conv2, k=6, released=True)
    assert state == fps.LandingState.DONE_STAGED and g._gl_measured["ce"] > 0 and g._gl_measured["nic"] == 0
    fps.gen_receive(d, r0, c, g, ref, conv2, 6, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    d.check()
