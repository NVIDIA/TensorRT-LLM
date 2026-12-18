"""A ctx rank after a request's prefill report, with the CPU fakes of test_trtllm_flow:

- a request abandoned after its report (take_over cannot read its slots: the engine frees the cache), or whose adopt
  failed (its hold cannot be made: the cache closes), leaves nothing behind: its slots leave the pending map, and the
  snapshot record its report sent is kept or released by its ACK, whether that ACK came before or after;
- the pump's deferred work is isolated per item, as a job is (``_run_job``): an exception in one deferred prefill
  report or one landing retry leaves the others of its batch, and the jobs waiting behind a report, to run."""
import types

import numpy as np
import pytest

from test_trtllm_flow import TPB, WIN, Deployment, _prefill, toks


def _report_unacked(d, rank, tokens, chunk=12):
    """A request admitted and prefilled on ``rank``, its prefill report sent and its ACK not handled yet."""
    d.rid += 1
    rid, ref = d.rid, f"r{d.rid}"
    tokens = np.asarray(tokens, np.int64)
    d.remember(tokens)
    rank.exec_admit(rid, ref, tokens, len(tokens), None, None, True)
    for _ in range(100):
        if not rank.exec_pending([rid]):
            break
        d.pump(5)
    kv = rank.be.k
    c = kv.new_cache(tokens, len(tokens) - 1)
    pos = len(c.fa) * TPB
    while pos < len(tokens):
        end = min(len(tokens), pos + chunk)
        kv.grow(c, -(-end // TPB))
        kv.write_pattern(c, pos // TPB, -(-end // TPB))
        rank.exec_chunk(rid, c, end, end == len(tokens))
        kv.commit(c, end)
        pos = end
    rank.exec_prefill_end(rid, c)
    return rid, c


def _unowned_window_pages(r):
    """Window pages borrowed from the engine that nothing of the rank keeps any more (a leak)."""
    owned = {t for tags, _ in r._snap_reserve for t in tags}
    owned.update(t for rec in list(r._win_tags.values()) + list(r._snap_release) for t in rec[0])
    for st in r._ctx_by_ref.values():
        for rec in [st.snap] + [x for _, x in st.fork_recs or ()]:
            owned.update(rec[0] if rec is not None else ())
    return [t for t, (lg, _) in r.be.k.external.items() if lg == WIN and t not in owned]


@pytest.mark.parametrize("ack_first", [True, False])
def test_a_request_abandoned_after_its_report_leaves_no_pending_slots_nor_window_pages(ack_first):
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True)
    r0 = d.ctx(0)
    if ack_first:
        rid, _, c, _ = d.ctx_request(r0, toks(9101, 41), expect_gen=True)
    else:
        rid, c = _report_unacked(d, r0, toks(9201, 41))  # (its report and its abandon go in one pump, the ACK after)
    st = r0._ctx[rid]
    real = r0.be.cache_slots
    r0.be.cache_slots = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("unreadable"))
    assert r0.exec_adopt(rid, c) is False  # (the engine frees the cache)
    r0.be.cache_slots = real
    r0.be.k.close(c)
    d.pump()
    assert r0.counters["adopt_refused"] == 1 and r0.counters["snap_sent"] == 1
    assert len(r0._pending_slots) == 0, "an abandoned request's slots left the pending map"
    assert st.snap is None and r0._ctx_by_ref.get(st.ref) is None
    assert not _unowned_window_pages(r0), "its snapshot's window pages are kept or given back"
    d.check()


@pytest.mark.parametrize("ack_first", [True, False])
def test_a_request_whose_adopt_failed_after_its_report_leaves_no_window_pages(ack_first):
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True)
    r0 = d.ctx(0)
    if ack_first:
        rid, _, c, _ = d.ctx_request(r0, toks(9301, 41), expect_gen=True)
    else:
        rid, c = _report_unacked(d, r0, toks(9401, 41))  # (its report and its adopt go in one pump, the ACK after)
    st = r0._ctx[rid]
    real = r0.be.hold
    r0.be.hold = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("hold failed"))
    assert r0.exec_adopt(rid, c) is True
    c.detached = True
    d.pump()
    r0.be.hold = real
    assert r0.counters["adopt_failed"] == 1 and r0.counters["snap_sent"] == 1 and not r0._holds
    assert len(r0._pending_slots) == 0
    assert st.snap is None and r0._ctx_by_ref.get(st.ref) is None
    assert not _unowned_window_pages(r0), "its snapshot's window pages are kept or given back"
    d.check()


def test_an_exception_in_a_deferred_prefill_report_leaves_the_others_and_their_adopts():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, checksum=0)
    rc = d.ctx(0)
    evs, held = [], [True]
    real_event, real_done = rc.be.exec_event, rc.be.done
    rc.be.exec_event = lambda: (evs.append(real_event()), evs[-1])[1]
    rc.be.done = lambda ev: False if held[0] and ev in evs else real_done(ev)  # (the forwards still run)
    caches = {}
    for i, base in enumerate((931, 932)):
        conv = np.asarray(toks(base, 41), np.int64)
        d.rid += 1
        d.remember(conv)
        rc.exec_admit(d.rid, f"w{i}", conv, len(conv), None, None, True)
        d.pump()
        caches[d.rid] = _prefill(d, rc, d.rid, conv)[0]
    assert rc.counters["prefill_deferred"] == 2
    for rid, c in caches.items():  # (both end while their reports wait: their adopts wait behind them)
        assert rc.exec_adopt(rid, c) is True
        c.detached = True
    rc.pump(0)
    held[0] = False
    real_send, failed = rc.ch.send, []

    def send(m):
        if m.get("t") == "prefill" and not failed:
            failed.append(m["req"])
            raise RuntimeError("one report's send error")
        return real_send(m)
    rc.ch.send = send
    for _ in range(50):  # (the first report's error raised out of the pump, and took the batch with it)
        rc.pump(0)
    rc.ch.send = real_send
    d.pump()
    assert failed and rc.counters["error_job_prefill"] == 1
    assert d.svc.counters["prefills"] == 1, "the other report went"
    assert len(rc._holds) == 2 and not rc._prefill_wait, "both adopts ran (their caches kept, CTX_FREE sent)"


def test_an_exception_in_a_landing_retry_leaves_the_others_due():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    rc = d.ctx(0)
    a, b = (types.SimpleNamespace(freed=False, land_need=0, ref=x) for x in "ab")
    tried = []

    def try_landing(st, m, deadline):
        tried.append(st.ref)
        if st is a:
            raise RuntimeError("one landing's error")
    rc._try_landing = try_landing
    rc._landing_retry = [(a, {}, 0.0, float("inf")), (b, {}, 0.0, float("inf"))]
    rc.pump(0)
    assert tried == ["a", "b"] and not rc._landing_retry
    assert rc.counters["error_landing_retry"] == 1
