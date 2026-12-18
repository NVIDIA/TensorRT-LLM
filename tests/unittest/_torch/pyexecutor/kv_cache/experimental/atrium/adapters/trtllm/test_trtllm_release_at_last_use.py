# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_ATRIUM_RELEASE_AT_LAST_USE: a ctx request's cache moves onto a hold stream right after its last chunk is
committed, so the pages it lets go later wait for its own last forward, not for the forwards queued by then. It engages
while the host runs ahead of the GPU: declared by the engine, or measured from the prefills (launchahead.py); a rank
that read no capabilities follows the switch alone."""
import collections
from types import SimpleNamespace as NS

import numpy as np

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import caps as C
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.backend import KvcmBackend, StreamRing
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.connector import AtriumHooks
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.launchahead import LaunchAhead
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rank import AtriumRank

EXEC = 7  # the executor's stream (the cache's stream when the engine made it)


class Cache:
    """A KVCM v2 cache's stream switches (the setter waits the new stream for an event recorded now on the old)."""

    def __init__(self, active=True):
        self._stream = EXEC
        self.is_active = active
        self.num_blocks = 6
        self.switches = []
        self.released = []

    @property
    def cuda_stream(self):
        return self._stream

    @cuda_stream.setter
    def cuda_stream(self, s):
        self.switches.append((self._stream, s))
        self._stream = s

    def release_block_pages(self, lg, a, b):
        self.released.append((lg, a, b, self._stream))


def _backend(n_hold=4):
    class S:
        n = 0

        def __init__(self):
            S.n += 1
            self.cuda_stream = 100 + S.n

    me = NS(hold_streams=StreamRing(S, n_hold, 0.25) if n_hold else None, sync_stream=50, win_lg=0, fa_lg=1,
            seam=NS(bind_thread=lambda: None), _last_use_streams=set(),
            cache_slots=lambda cache, lg, k: np.arange(k, dtype=np.int64))
    return me


def test_last_use_moves_the_cache_once_and_hold_keeps_it():
    me = _backend()
    c = Cache()
    assert KvcmBackend.last_use(me, c)
    (old, s), = c.switches
    assert old == EXEC and s in me.hold_streams._ids and me._last_use_streams == {s}
    h = KvcmBackend.hold(me, c, 4)
    assert len(c.switches) == 1, "the hold made later does not wait for the executor's stream again"
    assert c.released == [(0, 0, 6, s), (1, 4, 6, s)] and h.partial
    # a cache that was not moved: the hold moves it, as without the switch
    c2 = Cache()
    KvcmBackend.hold(me, c2, 4)
    assert [x[0] for x in c2.switches] == [EXEC] and c2.switches[0][1] in me.hold_streams._ids


def test_last_use_without_a_hold_ring_uses_the_executor_following_stream():
    me = _backend(n_hold=0)
    c = Cache()
    assert KvcmBackend.last_use(me, c) and c.switches == [(EXEC, 50)]
    KvcmBackend.hold(me, c, 2)
    assert c.switches == [(EXEC, 50)]


def test_an_inactive_cache_is_not_moved():
    me = _backend()
    c = Cache(active=False)
    assert not KvcmBackend.last_use(me, c) and not c.switches and not me._last_use_streams


def test_hold_reads_no_stream_while_the_switch_is_unused():
    """Off: the hold is the same calls as before (no read of the cache's stream)."""
    me = _backend()

    class NoRead(Cache):
        @property
        def cuda_stream(self):
            raise AssertionError("read")

        @cuda_stream.setter
        def cuda_stream(self, s):
            self.switches.append((None, s))

    c = NoRead()
    KvcmBackend.hold(me, c, 3)
    assert len(c.switches) == 1


def _rank(on, role="ctx", fail=False, caps=None):
    calls = []

    def last_use(cache):
        if fail:
            raise RuntimeError("boom")
        calls.append(cache)
        return True

    r = NS(release_at_last_use=on, role=role, be=NS(last_use=last_use), counters=collections.Counter(),
           logs=[], exec_ms=collections.defaultdict(lambda: NS(add=lambda v: None)), hooks_timed=True,
           cfg=NS(caps=caps), launch=LaunchAhead())
    r._log = lambda level, msg: r.logs.append((level, msg))
    r._releases_at_last_use = lambda: AtriumRank._releases_at_last_use(r)
    r._exec_done = lambda name, t0: None
    return r, calls


def test_rank_moves_only_when_on_and_ctx():
    for on, role, want in ((False, "ctx", 0), (True, "gen", 0), (True, "ctx", 1)):
        r, calls = _rank(on, role)
        AtriumRank.exec_last_use(r, "cache")
        assert len(calls) == want and r.counters["last_use_moves"] == want


def test_a_failed_move_never_reaches_the_executor():
    r, _ = _rank(True, fail=True)
    AtriumRank.exec_last_use(r, "cache")
    assert r.counters["last_use_error"] == 1 and r.logs and r.logs[0][0] == "error"


def test_after_prefill_reports_the_prefill_then_moves_the_cache():
    order = []
    rank = NS(exec_prefill_end=lambda rid, c: order.append(("prefill", rid)),
              exec_last_use=lambda c: order.append(("last_use", c)), hook_time=lambda dt: None)
    AtriumHooks.after_prefill(NS(rank=rank), NS(py_request_id=3), "cache")
    assert order == [("prefill", 3), ("last_use", "cache")]
    order.clear()
    AtriumHooks.after_prefill(NS(rank=rank), NS(py_request_id=4, is_dummy_request=True), "cache")
    assert order == []


def test_multi_turn_flow_with_the_move():
    """The whole flow (lookups, landings, snapshots, holds, hand-offs) with every ctx request's cache moved at its
    last chunk: the same results, one move per request, after its prefill report."""
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from test_trtllm_flow import TPB, Deployment, toks

    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    for i in range(2):
        d.ctx(i).release_at_last_use = True
    conv = toks(10, 41)
    g = d.gen(0)
    prev_k = 0
    for turn in range(4):
        rc = d.ctx(turn % 2)
        rc.be.stream_log.clear()
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        assert m == prev_k, (turn, m, prev_k)
        assert ("last_use", "hold") in rc.be.stream_log
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.check()
        d.gen_end(g, grid, gc)
        d.check()
        prev_k = (len(conv) - 1) // TPB
        conv = conv + toks(100 + turn, 7) + toks(200 + turn, 11)
    assert d.ctx(0).counters["last_use_moves"] == 2 and d.ctx(1).counters["last_use_moves"] == 2
    assert not g.counters["last_use_moves"]


def test_the_estimate_needs_enough_prefills_and_follows_the_window():
    # (until it turns ahead: then it latches)
    la = LaunchAhead(window=8, min_samples=4, share=0.5)
    assert [la.observe(True) for _ in range(3)] == [None] * 3 and not la.ahead, "too few prefills: not known"
    assert la.observe(True) is True and la.ahead
    # a light load: the forwards finish before the first look; the window empties of running ones, the latch holds
    assert [la.observe(False) for _ in range(20)] == [None] * 20 and la.ahead
    assert la.looks == 24 and la.summary() == "0 of the last 8 prefills still running when looked at"
    late = LaunchAhead(window=8, min_samples=4, share=0.5)
    assert [late.observe(x) for x in (False, False, False, True, True)] == [None] * 5, "1 or 2 of 4-5: not ahead"
    assert late.observe(True) is True, "3 of 6"


MEASURED = C.read(NS(dist=NS(tp_size=1)), "ctx")
DECLARED = C.read(NS(dist=NS(tp_size=1)), "ctx", NS(CAPABILITIES=("launch_ahead",)))


def test_the_record_says_who_decides():
    assert MEASURED.synchronisation == "measured" and DECLARED.synchronisation == "ahead"
    assert MEASURED.record()["synchronisation"] == "measured"


def test_measured_it_engages_once_the_host_runs_ahead():
    # (and stays engaged)
    r, calls = _rank(True, caps=MEASURED)
    AtriumRank.exec_last_use(r, "cache")
    assert calls == [] and r.counters["last_use_unengaged"] == 1, "not known yet: as off, and counted"
    for _ in range(16):
        AtriumRank._launch_look(r, True)
    assert r.launch.ahead and len(r.logs) == 1
    assert r.logs[0][1].startswith("release at last use engaged: the host runs ahead of the GPU (16 of the last 16")
    AtriumRank.exec_last_use(r, "cache")
    assert calls == ["cache"]
    for _ in range(200):
        AtriumRank._launch_look(r, False)
    AtriumRank.exec_last_use(r, "cache")
    assert r.launch.ahead and calls == ["cache"] * 2 and len(r.logs) == 1, "latched: no idle, nothing more logged"


def test_declared_or_unread_it_engages_at_once_and_off_it_never_does():
    for caps in (DECLARED, None):
        r, calls = _rank(True, caps=caps)
        AtriumRank.exec_last_use(r, "cache")
        assert calls == ["cache"]
    r, calls = _rank(False, caps=DECLARED)
    for _ in range(40):
        AtriumRank._launch_look(r, True)
    AtriumRank.exec_last_use(r, "cache")
    assert calls == [] and r.logs == [], "off: measured, but nothing engages and nothing is logged"


def test_each_prefill_is_looked_at_once():
    # the flows' events complete on their second poll: every prefill report is deferred once and looked at again
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from test_trtllm_flow import Deployment, toks

    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    r = d.ctx(0)
    for seed in (1, 2, 3):
        rid, ref, c, m = d.ctx_request(r, toks(seed, 41), expect_gen=True)
        d.pump()
    assert r.launch.looks == 3 and r.counters["prefill_deferred"] == 3 and r.launch.summary().startswith("3 of")


def test_a_measured_context_rank_moves_every_prefill_after_it_engages(monkeypatch):
    """The measured path end to end (a rank with a capability record, as on hardware; the replay's other flows have
    none): the first 16 prefills go without the release, then every one has it, through a stretch where the forwards
    finish before the pool thread looks (a light load), with no disengage."""
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from fake_kvcm import FA, WIN
    from test_trtllm_flow import Deployment, toks

    monkeypatch.setenv("TRTLLM_ATRIUM_RELEASE_AT_LAST_USE", "1")
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, caps={"ctx": MEASURED}, gpu_slots={FA: 4000, WIN: 4000},
                   arena_slots={FA: 4000, WIN: 2000})
    r = d.ctx(0)
    assert r.release_at_last_use and r.cfg.caps.synchronisation == "measured"

    def turns(n, seed0):
        for i in range(n):
            rid, ref, c, m = d.ctx_request(r, toks(seed0 + i, 41))
            d.pump()
            d.ctx_free(r, rid, c)
            d.pump()

    turns(24, 1000)  # the forwards still run at the first look (the fake's events complete at their second poll)
    assert r.launch.ahead and r.counters["last_use_unengaged"] == 16
    r.be.delay = 0  # a light load: every forward done before its first look
    turns(70, 2000)
    assert r.launch.ahead, "latched"
    assert r.counters["prefills"] == 94 and r.counters["last_use_moves"] == 94 - 16
    assert r.counters["last_use_unengaged"] == 16 and r.counters["last_use_inactive"] == 0
    d.check()
