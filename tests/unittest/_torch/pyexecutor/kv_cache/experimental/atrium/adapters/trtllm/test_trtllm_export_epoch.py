# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The export epoch on the TensorRT-LLM rank (adapters/trtllm/exportepoch.py), against the real
service (--validate-export-epoch) with the CPU fakes of test_trtllm_flow (a fake process's word: fake_kvcm.FakeWordIO,
under the native increment):

- off (the default), a rank declares nothing and reports no epoch: its messages are as without it;
- on (TRTLLM_ATRIUM_EXPORT_EPOCH=1), the hello declares export_epoch with read_epoch, FREE, PREFILL and CLAIM carry the
  word's value, and the word advances before a page another process may read under its current value goes back: on
  each release path, one test per family (a degrade, a marked drop, a local reclaim, a declined or failed takeover, the
  host arena's invalidation, a re-hello and the close);
- a landing granted under epochs reads its owners' words once all its data is in (over the fabric a copy behind the
  data copies on the landing's stream, over the NIC a READ after the last data read ended) and publishes only if each
  still holds its granted value: an owner invalidated between the grant and the verdict fails it (LANDED ok false, why
  epoch) and the request computes;
- a pull is checked the same way before its DONE; a landing failed while its NIC reads run keeps its receive cache
  until they end."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_kvcm import FA, PAGE_BYTES  # noqa: E402
from test_trtllm_flow import Deployment, _turn, toks  # noqa: E402

pytest.importorskip("msgpack")


@pytest.fixture(autouse=True)
def _epoch_on(monkeypatch, request):
    if "off" not in request.node.name:
        monkeypatch.setenv("TRTLLM_ATRIUM_EXPORT_EPOCH", "1")


def _sent(rank) -> list:
    """Every message ``rank`` sends from now on."""
    out = []
    send = rank.ch.send
    rank.ch.send = lambda m: out.append(m) or send(m)
    return out


def _word(rank) -> int:
    return rank._ep[1].value


def _releases(rank) -> list:
    """Every page return of ``rank``'s backend from now on, with the word's value at that moment."""
    log = []
    for name in ("hold_release", "hold_close", "release_pages", "release_window", "close_cache"):
        real = getattr(rank.be, name)
        setattr(rank.be, name, (lambda real, name: lambda *a, **kw: log.append((name, _word(rank))) or real(*a, **kw))(
            real, name))
    return log


def test_off_a_rank_declares_and_reports_nothing():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    rc, g = d.ctx(0), d.gen(0)
    sent_c, sent_g = _sent(rc), _sent(g)
    _turn(d, rc, g, toks(1, 41))
    rc._send_free()
    assert not rc.export_epoch and rc._ep is None and g._ep is None and sent_c and sent_g
    assert not any("read_epoch" in m for m in sent_c + sent_g)
    assert not any(p.declares(P.CAP_EXPORT_EPOCH) for p in d.svc.parts.values())


def test_the_hello_declares_it_and_every_report_carries_the_words_value():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    rc, g = d.ctx(0), d.gen(0)
    for r in (rc, g):
        p = d.svc.parts[r.cfg.name]
        assert r.export_epoch and p.declares(P.CAP_EXPORT_EPOCH) == 1
        re = p.read_epoch
        assert re["source_process"] == r._ep[0].source_process and re["export_epoch"] == _word(r) == r._ep[0].first
        reg = re["epoch_registration"]
        assert [x["agent"] for x in reg["nic"]] == [r.cfg.name] and reg["fabric"]["size"] == 8
    sent_c, sent_g = _sent(rc), _sent(g)
    _turn(d, rc, g, toks(2, 41))
    rc._send_free()
    want_c = {"source_process": rc._ep[0].source_process, "export_epoch": _word(rc)}
    want_g = {"source_process": g._ep[0].source_process, "export_epoch": _word(g)}
    for t, msgs, want in ((P.PREFILL, sent_c, want_c), (P.FREE, sent_c, want_c), (P.CLAIM, sent_g, want_g)):
        got = [m for m in msgs if m["t"] == t]
        assert got and all(m["read_epoch"] == want for m in got), t
    assert not rc.counters["export_epoch_increments"] and not g.counters["export_epoch_increments"]
    d.check()


def test_a_degrade_advances_before_a_page_it_exported_goes_back():
    """failover: the holds, the lent pages and the snapshot sets go back after the advance; the re-hello of the same
    process reports the advanced value (another re-hello advances again)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, gen_pool=True)
    rc, g = d.ctx(0), d.gen(0)
    _turn(d, rc, g, toks(3, 41))
    assert rc._holds or rc._win_tags
    v = _word(rc)
    log = _releases(rc)
    rc.svc_timeout_s = 30.0
    rc._t_svc -= 100.0
    rc.pump(0)
    assert rc.degraded and log and all(x > v for _, x in log), log
    assert rc.counters["epoch_advance_degrade"] == 1
    rc._t_rejoin -= 100.0
    d.pump()
    assert not rc.degraded and d.svc.parts[rc.cfg.name].epoch[1] == _word(rc) > v
    rc.hello()  # (a hello of the same process again: the directory may have granted under the last one)
    d.pump()
    assert rc.counters["epoch_advance_hello"] == 1 and d.svc.parts[rc.cfg.name].epoch[1] == _word(rc)
    d.check()


def test_a_drop_marked_invalidate_export_advances_and_an_unmarked_one_does_not():
    """holds: a lease-protected drop returns its pages under the same value; a drop the directory marks (a grant of
    its pages is unsettled) advances before any of them goes back, and a FREE reports the new value."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, gen_pool=True)
    rc, g = d.ctx(0), d.gen(0)
    _turn(d, rc, g, toks(4, 41))
    h = next(iter(g._holds.values()))
    v = _word(g)
    log = _releases(g)
    g._on_orders({"t": P.ORDERS, "moves": [], "drops": [{"kind": "fa", "slots": P.pack(h.fa[:2])}]})
    g._release_some(100)
    assert log and all(x == v for _, x in log) and not g.counters["export_epoch_increments"]
    del log[:]
    sent = _sent(g)
    g._on_orders({"t": P.ORDERS, "moves": [], "drops": [
        {"kind": "fa", "slots": P.pack(h.fa[2:4]), "invalidate_export": True}]})
    g._release_some(100)
    assert log and all(x == v + 1 for _, x in log) and g.counters["epoch_advance_drop"] == 1
    g.pump(0)
    assert [m["read_epoch"]["export_epoch"] for m in sent if m["t"] == P.FREE] == [v + 1]


def test_a_local_reclaim_advances_before_its_pages_go_back():
    """localreclaim: offered units the engine takes back at once (a deficit) go after one advance."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True, sets={"gen_offer": 25 * PAGE_BYTES[FA]})
    g = d.gen(0)
    for i in range(4):
        _turn(d, d.ctx(i % 2), g, toks(500 + i, 41))
    g._t_free = 0.0
    d.pump()  # (its FREE report: the directory answers with its offer)
    assert g.reclaim.on and g.reclaim.units
    g.reclaim.grace_s = 0.0
    v = _word(g)
    log = _releases(g)
    g.exec_deficit(FA, 20)
    assert log and all(x == v + 1 for _, x in log) and g.counters["epoch_advance_reclaim"] == 1
    d.pump()
    assert d.svc.parts[g.cfg.name].epoch[1] == v + 1
    d.check()


def test_a_declined_or_failed_takeover_advances_before_the_engine_frees_the_cache():
    """executor / takeover: a cache atrium declines (its page indices cannot be read) is freed by the engine as soon
    as exec_adopt returns: the claimed pages invalidate first; a takeover that fails on the pool thread likewise
    before the cache closes."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    rc, g = d.ctx(0), d.gen(0)
    conv = toks(5, 41)
    rid, ref, c, _ = d.ctx_request(rc, conv, expect_gen=True)
    grid, gc = d.handoff(rc, c, g, ref, conv)
    d.ctx_free(rc, rid, c)
    v = _word(g)
    gc.detached = True  # (its index slot was swapped: the slots cannot be read)
    assert g.exec_adopt(grid, gc) is False and _word(g) == v + 1 and g.counters["epoch_advance_adopt"] == 1
    g.be.k.close(gc)
    d.pump()
    conv = toks(6, 41)
    rid, ref, c, _ = d.ctx_request(rc, conv, expect_gen=True)
    grid, gc = d.handoff(rc, c, g, ref, conv)
    d.ctx_free(rc, rid, c)
    v = _word(g)
    log = _releases(g)

    def fails(*a, **kw):
        raise RuntimeError("the hold cannot be made")

    g.be.hold = fails
    assert g.exec_adopt(grid, gc) is True and _word(g) == v
    d.pump()
    assert g.counters["adopt_failed"] == 1 and ("close_cache", v + 1) in log and g.counters["epoch_advance_adopt"] == 2
    d.check()


def test_orders_invalidate_export_advances_then_reports():
    """The directory keeps a host arena's blocks an unsettled grant may read and tells their owner: it advances, then
    sends FREE."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    r = d.ctx(0)
    r._send_free()  # (the directory knows the current value: it may label host blocks with it)
    v = _word(r)
    sent = _sent(r)
    r._on_orders({"t": P.ORDERS, "moves": [], "drops": [], "invalidate_export": True})
    r.pump(0)
    assert _word(r) == v + 1 and r.counters["epoch_advance_orders"] == 1
    assert [m["read_epoch"]["export_epoch"] for m in sent if m["t"] == P.FREE] == [v + 1]
    d.pump()
    assert d.svc.parts[r.cfg.name].epoch[1] == v + 1


def test_the_close_advances():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    r = d.ctx(0)
    v = _word(r)
    r.stop()
    assert _word(r) == v + 1 and r.counters["epoch_advance_close"] == 1


# ------------------------------------------------------------------------------------------------- the reader
def _admit(d, rank, tokens) -> tuple:
    """A request admitted on ctx ``rank`` (its lookup on its way): (rid, ref)."""
    d.rid += 1
    t = np.asarray(tokens, np.int64)
    d.remember(t)
    rank.exec_admit(d.rid, f"r{d.rid}", t, len(t), None, None, True)
    return d.rid, f"r{d.rid}"


def _second_turn(gen_pool=False, own_streams=False):
    """A prompt's first turn on ctx 0 (its main copy handed to gen 0, its snapshot on ctx 0); its next turn will land
    on ctx 1 from both: ctx 0's GPU over the copy engines, gen 0's host (or its GPU, gen pool) over the NIC."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=gen_pool)
    a = toks(7, 41)
    _turn(d, d.ctx(0), d.gen(0), a)
    d.ctx(1).be.own_streams = own_streams
    return d, a + toks(8, 5)


def test_a_valid_read_publishes():
    d, nxt = _second_turn()
    rc = d.ctx(1)
    sent = _sent(rc)
    d.world.word_log.clear()
    m = _turn(d, rc, d.gen(0), nxt)
    assert m == 10 and rc.counters["ready_hit"] == 1 and rc.counters["epoch_reads"] == 2
    assert [x[2:4] for x in d.world.word_log if x[0] == "word"] == [("ctx-node0-0", "ce"), ("gen-node1-0", "nic")]
    assert [m["ok"] for m in sent if m["t"] == P.LANDED] == [True] and d.svc.counters["epoch_grants"] >= 2
    d.check()


def test_an_owner_invalidated_between_grant_and_validation_is_rejected_and_the_request_recomputes():
    """Its data is in, then the owner's word advances (a reuse of a page it read may follow): the landing is not
    published, LANDED says ok false, why epoch, and the request computes its prompt."""
    d, nxt = _second_turn()
    rc, src = d.ctx(1), d.ctx(0)
    real = rc._epoch_landing

    def advance_first(st):
        if st.ep_check is None and not rc.counters["epoch_rejected_landings"]:
            src._ep[1].bump()
        return real(st)

    rc._epoch_landing = advance_first
    sent = _sent(rc)
    m = _turn(d, rc, d.gen(0), nxt)
    landed = [x for x in sent if x["t"] == P.LANDED]
    assert m == 0 and [(x["ok"], x.get("why")) for x in landed] == [(False, "epoch")]
    assert rc.counters["ready_failed"] == 1 and rc.counters["epoch_mismatch"] == 1
    assert d.svc.counters["epoch_rejected_landings"] == 1
    d.check()


def test_the_word_is_read_after_every_nic_data_read():
    """Checked NIC ordering: while the landing's NIC reads run (they hang here) no word is read; the word READ is
    posted once the last of them ended."""
    d, nxt = _second_turn(gen_pool=True)
    rc = d.ctx(1)
    rc.be.hang_reads = True
    d.world.word_log.clear()
    rid, _ = _admit(d, rc, nxt)
    d.pump(20)
    st = rc._ctx[rid]
    assert st.state == "landing" and st.nic and rc.be.hung
    assert not [x for x in d.world.word_log if x[1] == rc.cfg.name]
    rc.be.end_hung()
    d.pump()
    log = [x for x in d.world.word_log if x[1] == rc.cfg.name]
    assert log[0][0] == "nic_done" and ("word", rc.cfg.name, "gen-node1-0", "nic") in log
    last_data = max(i for i, x in enumerate(log) if x[0] == "nic_done")
    assert all(i > last_data for i, x in enumerate(log) if x[0] == "word")
    assert st.state == "ready" and rc.counters["ready_hit"] == 1


def test_a_word_copy_follows_the_data_copies_on_the_landing_stream():
    """Over the fabric the word is copied on the landing's own stream, behind its data copies, then an event."""
    d, nxt = _second_turn(own_streams=True)
    rc = d.ctx(1)
    rc.be.stream_log.clear()
    _turn(d, rc, d.gen(0), nxt)
    land = [x for x in rc.be.stream_log if x[1] == "land1"]
    w = land.index(("word", "land1"))
    assert max(i for i, x in enumerate(land) if x[0] == "copy") < w and land[w + 1] == ("record", "land1")
    assert rc.counters["ready_hit"] == 1


# ------------------------------------------------------------------------------------------------- moves, retention
def _pull_world(advance: bool):
    """ctx pool: at-rest units move from a full host into the ctx GPU's lent pages (pulls); with ``advance`` the
    first granted pull's owner advances its word once the pull's data is in, before its verdict."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, ctx_pool=True, sets={"ctx_hold": True},
                   arena_slots={FA: 30, 0: 12}, gpu_slots={FA: 400, 0: 200})
    r, g = d.ctx(0), d.gen(0)
    real, seen = r._epoch_move, []

    def verdict(ent):
        ep = r._ep_moves[ent[0]]
        if ep[2] is None and not seen:
            seen.append(sorted(ep[0]))
            if advance:
                for owner in ep[0]:
                    d.ranks[owner]._ep[1].bump()
        return real(ent)

    r._epoch_move = verdict
    sent = _sent(r)
    convs = [toks(900 + i, 23) for i in range(8)]
    for rnd in range(2):
        for i, conv in enumerate(convs):
            _turn(d, r, g, conv)
            d.hub.tick()
            d.pump()
            convs[i] = conv + toks(1000 * rnd + i, 4)
    pulls = [m for m in sent if m["t"] == P.DONE and (m.get("slots") is not None or not m.get("ok", True))]
    return d, r, seen, pulls


def test_a_pull_is_checked_before_its_done():
    """A pull (a host's unit into lent pages of this GPU) reads its owners' words once its data is in; its DONE ok
    carries the epoch its lent pages are reported under."""
    d, r, seen, pulls = _pull_world(advance=False)
    assert seen and r.counters["epoch_rejected_moves"] == 0 and d.svc.counters["move_pull_sent"] > 0
    ok = [m for m in pulls if m.get("ok", True)]
    assert ok and all(m["read_epoch"]["source_process"] == r._ep[0].source_process for m in ok)
    d.check()


def test_a_pull_whose_owner_advanced_fails_and_its_lent_pages_go_back():
    d, r, seen, pulls = _pull_world(advance=True)
    assert seen and r.counters["epoch_rejected_moves"] >= 1
    assert any(not m.get("ok", True) for m in pulls) and d.svc.counters["move_demote_failed"] >= 1
    d.check()


def test_a_failed_landing_keeps_its_receive_cache_until_its_reads_end(monkeypatch):
    """A landing failed (the rank degrades) while its NIC reads still run past the drain: its receive slots stay
    the landing's until the reads end, then the receive cache closes."""
    d, nxt = _second_turn(gen_pool=True)
    rc = d.ctx(1)
    real_drain = rc._nic_drain
    monkeypatch.setattr(rc, "_nic_drain", lambda h, timeout_s=60.0, left=None: real_drain(h, 0.0, left))
    rc.be.hang_reads = True
    rid, _ = _admit(d, rc, nxt)
    d.pump(20)
    st = rc._ctx[rid]
    rs = st.rs
    assert st.state == "landing" and st.nic and rs is not None
    closed = []
    real_close = rc.be.receive_close
    rc.be.receive_close = lambda x: closed.append(x) or real_close(x)
    rc.svc_timeout_s = 30.0
    rc._t_svc -= 100.0
    rc.pump(0)  # (degraded: its landings fail)
    assert rc.degraded and rc.counters["retained_landing"] == 1 and rs not in closed and rc._ep_kept
    rc.pump(0)
    assert rs not in closed
    rc.be.end_hung()
    for _ in range(3):
        rc.pump(0)
    assert closed == [rs] and rc.counters["retained_landing_ended"] == 1 and not rc._ep_kept
