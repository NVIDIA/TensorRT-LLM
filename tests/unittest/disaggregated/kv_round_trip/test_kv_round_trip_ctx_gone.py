# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A context instance that is gone, or that does not run KV round trip, never leaves generation caches quarantined.

Covers the generation side's close without the context side's answer when the transport proves the return
quiesced, the fences a context core sends to every generation rank at shutdown, the FENCED a context rank with the KV
round trip off answers, the context-side opt-in a generation server checks before it tracks a receive, and the timed
release of a destination whose writer stopped answering.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402
import test_kv_round_trip_core as C  # noqa: E402
import test_kv_round_trip_runtime as R  # noqa: E402

pytestmark = pytest.mark.cpu_only

GenState = F.records.GenState
Answer = F.records.Answer
records = F.records

N_PROMPT = 32 * 6 - 5
N_BLOCKS = 6


def _start(p, rid=7, verified=True):
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    ctx, gen = p.ctx[0], p.gen[0]
    ctx.ctx_plan(rid, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
    ctx.ctx_snapshot(rid, {0: F.gen_peer(0, table)})
    gen.gen_track(rid, [F.ctx_peer(0)], N_PROMPT, table)
    gen.gen_mark_verified(rid, verified)
    ctx.ctx_release(rid)
    return F.kv_cache(N_BLOCKS)


def _quiet_transport(p, inflight):
    """The loopback reports the return quiesced unless its rid is in ``inflight`` (a remote writer's view)."""
    aborted = []
    p.lb.gen_inflight = lambda rid: rid in inflight
    p.lb.gen_abort = aborted.append
    return aborted


def _ctx_gone(p):
    """The context process ended without a word: nothing reaches it, nothing comes back."""
    p.wire.ctx.clear()
    p.lb._ctx.clear()


# ---- generation close without the context side's answer --------------------------------------------


def test_drop_of_a_gone_context_closes_after_the_answer_deadline():
    p = F.make_pair()
    gen = p.gen[0]
    cache = _start(p, verified=False)
    _quiet_transport(p, set())
    _ctx_gone(p)
    assert gen.gen_free(7, cache, "finished") is True
    assert gen.ledger.get(7).state is GenState.DROP_SENT
    assert (
        gen.gen_step() == [] and not cache.closed
    )  # within the answer deadline: wait for the fence
    p.clock.t += p.cfg.gen_deadline_ms / 1e3 + 0.1
    assert gen.gen_step() == [7] and cache.closed
    assert gen.stats["unexpected_quarantine"] == 0 and gen.stats["closed_unanswered"] == 1
    assert gen.stats["unexpected_quarantine"] == 0
    assert "closed_unanswered=1" in gen.summary_line()


def test_abort_of_a_gone_context_closes_once_the_flows_drained():
    p = F.make_pair(loopback_kwargs={"never_answer": True})
    gen = p.gen[0]
    cache = _start(p)
    inflight = {7}
    aborted = _quiet_transport(p, inflight)
    _ctx_gone(p)
    gen.gen_free(7, cache, "finished")
    assert gen.ledger.get(7).state is GenState.READY_SENT
    p.clock.t += p.cfg.gen_deadline_ms / 1e3 + 0.1
    assert gen.gen_step() == [] and gen.ledger.get(7).state is GenState.ABORT_SENT
    assert aborted == [7]
    p.clock.t += p.cfg.gen_deadline_ms / 1e3 + 0.1
    assert gen.gen_step() == [] and not cache.closed  # a copy of the aborted flow still runs
    inflight.clear()
    assert gen.gen_step() == [7] and cache.closed and gen.stats["unexpected_quarantine"] == 0


def test_live_context_answer_still_closes_first():
    """With a context rank that answers, the close does not wait for the answer deadline."""
    p = F.make_pair()
    gen = p.gen[0]
    cache = _start(p, verified=False)
    _quiet_transport(p, set())
    gen.gen_free(7, cache, "finished")
    p.ctx[0].ctx_step()  # DROP -> FENCED
    assert gen.gen_step() == [7] and gen.stats["closed_unanswered"] == 0


# ---- the context core fences every generation rank at shutdown -------------------------------------


def test_shutdown_fences_a_record_whose_request_still_decodes():
    p = F.make_pair()
    ctx, gen = p.ctx[0], p.gen[0]
    cache = _start(p)
    ctx.shutdown()
    assert ctx.stats["exit_fences"] == 1
    assert gen.ledger.get(7).answers == {0: Answer.FENCED}
    assert gen.gen_early_ready(7) is False  # nothing to return to
    sent = len(p.wire.sent)
    assert gen.gen_free(7, cache, "finished") is True
    assert gen.ledger.get(7).state is GenState.DROP_SENT
    assert gen.stats["drops_ctx_gone"] == 1 and len(p.wire.sent) == sent  # no DROP to the gone rank
    assert gen.gen_step() == [7] and cache.closed and gen.stats["unexpected_quarantine"] == 0


def test_shutdown_fences_each_generation_rank_once():
    """A rank whose DROP is still to be fenced gets that fence only, not a second exit fence."""
    p = F.make_pair(n_gen=2)
    ctx = p.ctx[0]
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    ctx.ctx_plan(7, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
    ctx.ctx_snapshot(7, {g: F.gen_peer(g, table) for g in range(2)})
    ctx.ctx_release(7)
    rec = ctx.ledger.get(7)
    with rec.lock:
        rec.gen_dropped[0] = ("unverified", "gen-ep-0")
    ctx.shutdown()
    assert ctx.stats["exit_fences"] == 1
    fenced = [ep for (way, ep, t) in p.wire.sent if way == "c2g" and t == F.records.MSG_FENCED]
    assert sorted(fenced) == ["gen-ep-0", "gen-ep-1"]


def test_shutdown_fences_a_ready_that_was_never_served():
    p = F.make_pair()
    ctx, gen = p.ctx[0], p.gen[0]
    cache = _start(p)
    aborted = []
    p.lb.gen_abort = aborted.append
    gen.gen_free(7, cache, "finished")  # READY queued, not served yet
    assert gen.ledger.get(7).state is GenState.READY_SENT
    ctx.shutdown()
    assert gen.ledger.get(7).answers == {0: Answer.FENCED}
    assert gen.gen_step() == [7] and cache.closed
    assert aborted == [7] and gen.stats["ready_fenced"] == 1


def test_shutdown_withholds_the_fence_while_a_copy_reads_the_generation_pages():
    p = F.make_pair(loopback_kwargs={"defer_copies": True})
    ctx, gen = p.ctx[0], p.gen[0]
    cache = _start(p)
    gen.gen_free(7, cache, "finished")
    p.lb.pump()  # the copy starts and stays in flight
    ctx.shutdown()
    assert records.MSG_FENCED not in [t for kind, _, t in p.wire.sent if kind == "c2g"]
    assert ctx.stats["orphans_at_exit"] == 1 and ctx.stats["fences_withheld"] == 1
    assert 0 not in gen.ledger.get(7).answers


# ---- context-side opt-in and the backstop with the KV round trip off
# ----------------------------------------------------


def test_generation_only_round_trip_neither_tracks_nor_quarantines(monkeypatch):
    p = _rt_pair(monkeypatch)
    rid = 7
    greq = R._gen_req(rid)
    p.gen.rt.gen_note_prompt(rid, greq)
    receiver_req = SimpleNamespace(
        unique_rid=rid, block_ids_per_layer_groups=[R.TABLE, R.TABLE + 1000]
    )
    round_trip_off_ctx = SimpleNamespace(instance_name="inst0", sender_endpoints={0: "ctx-ep-0"})
    assert p.gen.rt.on_dispatch(None, receiver_req, round_trip_off_ctx, [0]) is None
    other_path = SimpleNamespace(
        instance_name="inst0", sender_endpoints={0: "ctx-ep-0"}, round_trip_return="return_path"
    )
    p.gen.rt.gen_note_prompt(rid, greq)
    assert p.gen.rt.on_dispatch(None, receiver_req, other_path, [0]) is None
    assert not p.gen.rt.gen.is_tracked(rid)
    assert p.gen.rt.gen.stats["untracked_ctx_off"] == 2
    cache = R._Cache(p.gen.kv, N_BLOCKS)
    assert p.gen.rt.gen_park(greq, cache) is False  # the caller closes the cache as usual
    p.gen.rt.gen_step()
    assert p.gen.rt.gen.stats["unexpected_quarantine"] == 0 and len(p.gen.rt.gen.ledger) == 0


def _rt_pair(monkeypatch):
    monkeypatch.setattr(R.runtime, "_unique_rid", lambda req: req.rid)
    monkeypatch.setattr(R.runtime, "_free_reason", lambda req: req.reason)
    cfg = F.cfg(return_path="loopback", reserve_mb=1, release_cap=1)
    net = R._Net()
    lb = F.transport.LoopbackTransport()
    ctx = R._runtime(0, "ctx-ep-0", net, lb, cfg)
    gen = R._runtime(1, "gen-ep-1", net, lb, cfg)
    net.listeners["ctx-ep-0"] = ctx.worker.attached[0]
    net.listeners["gen-ep-1"] = gen.worker.attached[1]
    return SimpleNamespace(ctx=ctx, gen=gen, net=net, lb=lb, cfg=cfg)


def test_context_advertises_its_return_path_unless_its_role_is_refused(monkeypatch):
    p = _rt_pair(monkeypatch)
    assert p.ctx.worker.advertised == ["loopback"]
    tp = R._runtime(0, "tp-ep-0", R._Net(), F.transport.LoopbackTransport(), p.cfg, tp_size=4)
    assert tp.rt.ctx_refused and tp.worker.advertised == [None]


def test_kv_round_trip_off_context_answers_fenced_and_the_generation_rank_closes():
    gen_ep = "gen-ep-0"
    ready = records.pack_ready(7, 0, N_PROMPT, 27, 99, "gen", gen_ep)
    drop = records.pack_drop(7, 0, "unverified", "gen", gen_ep)
    abort = records.pack_ranked(7, 0, "gen", gen_ep)
    for msg_type, payload in (
        (records.MSG_READY, ready),
        (records.MSG_DROP, drop),
        (records.MSG_ABORT, abort),
    ):
        endpoint, fenced = records.unserved_fence(msg_type, payload, 3)
        assert endpoint == gen_ep and records.unpack_ranked(fenced)[:2] == (7, 3)
    assert records.unserved_fence(records.MSG_FENCED, records.pack_ranked(7, 0), 3) is None
    assert (
        records.unserved_fence(records.MSG_READY, records.pack_ready(7, 0, 1, 1, 0, "g", ""), 0)
        is None
    )

    # A generation rank that tracked the request closes its dropped cache on that FENCED.
    p = F.make_pair()
    gen = p.gen[0]
    cache = _start(p, verified=False)
    _ctx_gone(p)
    gen.gen_free(7, cache, "finished")
    _, fenced = records.unserved_fence(records.MSG_DROP, drop, 0)
    gen.on_message(records.MSG_FENCED, fenced)
    assert gen.gen_step() == [7] and cache.closed


# ---- the reuse bound: one timer for every orphan, whatever the transport does ------------------------


def test_orphan_timer_runs_on_after_the_transport_stopped():
    """A transport that stopped never reports the destination; the reuse bound gives it back anyway."""
    p = F.make_pair(n_ctx=1, n_gen=2, loopback_kwargs={"defer_copies": True})
    ctx, (g0, g1) = p.ctx[0], p.gen
    c0, c1 = C._start(p)
    ctx.ledger.get(7).gen_peers[1] = F.gen_peer(1, [5, 5, 5])
    g0.gen_free(7, c0)
    g1.gen_free(7, c1)
    p.lb.pump()
    t_view = ctx.ledger.get(7).t_view
    ctx.ctx_step()
    assert 7 in ctx._orphans
    # The transport stops: no report comes, and it keeps claiming the request.
    ctx.transport.ctx_poll = lambda: []
    ctx.transport.ctx_inflight = lambda rid: True
    p.clock.t = t_view + p.cfg.reuse_after_s - 1
    ctx.ctx_step()
    assert 7 in ctx._orphans
    p.clock.t = t_view + p.cfg.reuse_after_s + 1
    ctx.ctx_step()
    assert not ctx._orphans
    assert ctx.stats["orphans_timer_released"] == 1 and p.kv[0].reserve.granted == 0


def test_live_record_whose_destination_is_never_reported_times_out():
    """A live record whose transport never reports its destination is abandoned at the reuse bound.

    The destination goes back through the same timer.
    """
    p = F.make_pair(loopback_kwargs={"defer_copies": True})
    ctx, gen = p.ctx[0], p.gen[0]
    cache = C._start(p)[0]
    gen.gen_free(7, cache, "finished")
    p.lb.pump()
    rec = ctx.ledger.get(7)
    assert rec.dest is not None and not rec.dest_reported
    ctx.transport.ctx_poll = lambda: []
    ctx.transport.ctx_inflight = lambda rid: True
    p.clock.t = rec.t_view + p.cfg.reuse_after_s - 1
    ctx.ctx_step()
    assert ctx.ledger.get(7) is rec and ctx.stats["dest_timeouts"] == 0
    p.clock.t = rec.t_view + p.cfg.reuse_after_s + 1
    ctx.ctx_step()
    ctx.ctx_step()
    assert ctx.ledger.get(7) is None and ctx.stats["dest_timeouts"] == 1
    assert not ctx._orphans and p.kv[0].reserve.granted == 0


def test_return_path_process_transport_answers_inflight_from_its_generation_role():
    import test_kv_round_trip_dep16 as D

    t, made, _ = D._process_transport()
    assert t.gen_inflight(7) is False  # no generation role: nothing can read the pages
    t.gen_note_peers([records.CtxPeer("ctx", 0, "tcp://ctx:0")])
    made[0].gen_inflight = lambda rid: rid == 7
    assert t.gen_inflight(7) is True and t.gen_inflight(8) is False
    assert F.transport.LoopbackTransport().gen_inflight(7) is True
    assert not hasattr(F.transport.LoopbackTransport(), "unfenced_reuse_s")


# ---- graceful drain -----------------------------------------------------------------------------


def test_graceful_drain_ends_with_no_record_on_either_side():
    """GEN drain (no READY any more, the READY out aborted), then the CTX shutdown: nothing is left behind."""
    p = F.make_pair()
    ctx, gen = p.ctx[0], p.gen[0]
    c7 = _start(p, rid=7)
    c8 = _start(p, rid=8)
    gen.gen_free(7, c7, "finished")  # READY queued, not served yet
    assert gen.ledger.get(7).state is GenState.READY_SENT
    gone = []
    ctx.transport.ctx_gone = lambda: gone.append(True)

    def sleep(s):
        # The context process keeps stepping while the generation process drains.
        p.clock.t += s
        ctx.ctx_step()

    gen._sleep = sleep
    gen.drain()
    assert gen.stats["drain_aborts"] == 1 and gen.stats["drain_inflight"] == 0
    assert gen.stats["drain_wait_ms"] < p.cfg.gen_deadline_ms
    assert gen.ledger.get(7).state is GenState.ABORT_SENT
    assert gen.gen_early_ready(8) is False  # no READY once draining
    assert gen.gen_free(8, c8, "finished") is True
    assert gen.ledger.get(8).state is GenState.DROP_SENT and gen.stats["drops_shutdown"] == 1
    ctx.ctx_step()
    ctx.shutdown()
    assert gone == [True]
    assert len(ctx.ledger) == 0 and not ctx._orphans and ctx.stats["orphans_at_exit"] == 0
    assert " records=0 " in ctx.summary_line("final")
    assert sorted(gen.gen_step()) == [7, 8] and c7.closed and c8.closed
    gen.shutdown()
    assert len(gen.ledger) == 0 and gen.stats["unexpected_quarantine"] == 0


def test_ctx_shutdown_waits_for_a_copy_in_flight():
    """A copy still in flight at the CTX shutdown reports within W + 1 s.

    The destination then goes back instead of being left out of use.
    """
    p = F.make_pair(loopback_kwargs={"defer_copies": True})
    ctx, gen = p.ctx[0], p.gen[0]
    cache = _start(p)
    gen.gen_free(7, cache, "finished")
    p.lb.pump()
    waits = []

    def sleep(s):
        waits.append(s)
        p.clock.t += s
        if len(waits) == 3:
            p.lb.finish_copies()  # the writer reports during the wait

    ctx._sleep = sleep
    ctx.shutdown()
    assert ctx.stats["orphans_at_exit"] == 0 and not ctx._orphans
    assert p.kv[0].reserve.granted == 0 and len(ctx.ledger) == 0
    assert 0 < ctx.stats["exit_wait_ms"] < p.cfg.gen_deadline_ms + 1000


def test_ctx_shutdown_wait_is_bounded():
    p = F.make_pair(loopback_kwargs={"defer_copies": True})
    ctx, gen = p.ctx[0], p.gen[0]
    cache = _start(p)
    gen.gen_free(7, cache, "finished")
    p.lb.pump()
    t0 = p.clock.t
    ctx.shutdown()
    waited = p.clock.t - t0
    assert p.cfg.gen_deadline_ms / 1e3 + 1.0 <= waited < p.cfg.gen_deadline_ms / 1e3 + 1.1
    assert ctx.stats["orphans_at_exit"] == 1
