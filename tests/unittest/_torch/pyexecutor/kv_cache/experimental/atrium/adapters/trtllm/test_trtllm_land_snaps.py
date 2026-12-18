"""Reclaimable snapshots at the landing admission (TRTLLM_ATRIUM_LAND_RECLAIMABLE, landadmit.py; core/snapoffer.py):
superseded window snapshots nothing reads count as free, a landing admitted on them drops them first, and a snapshot
with a reader is never reclaimed under a landing.

The scenarios run on a fake clock without pytest fixtures (the replay calls them: tests/replay/replay_check.py, the dep
set and the switches-on row). ``test_snapshots_as_the_environment_says`` takes the switch from the environment.
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from conftest import fake_time  # noqa: E402  (the replay calls these scenarios without fixtures)
from fake_kvcm import FA, PAGE_BYTES, TPB, WIN  # noqa: E402
from test_trtllm_flow import Deployment, P, toks  # noqa: E402


def _turns(d, r, g, conv, n, step=9):
    """n turns of one conversation on rank r (each a hand-off to g): their end snapshots stay on r, each superseded by
    the next. Returns the conversation's tokens so far."""
    for i in range(n):
        rid, ref, c, m = d.ctx_request(r, conv, expect_gen=True)
        grid, gc = d.handoff(r, c, g, ref, conv)
        d.ctx_free(r, rid, c)
        d.gen_end(g, grid, gc)
        conv = conv + toks(7000 + 10 * len(conv) + i, step)
    return conv


def _world(clock, on=None, win=None):
    """Rank 1 holds four end snapshots of one conversation (three superseded); rank 0 computed another conversation
    whose next turn will land on rank 1. ``on``: the switch (None: as the environment says)."""
    setup = None if on is None else (lambda r: setattr(r, "land_reclaimable", on and r.role == "ctx"))
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 400, WIN: win or 200}, clock=clock,
                   rank_setup=setup)
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    conv = _turns(d, r1, g, toks(7100, 41), 4)
    other = _turns(d, r0, g, toks(7200, 41), 1)
    for _ in range(3):  # (FREE reports: the offer)
        clock.advance(1.0)
        d.hub.tick()
        d.pump()
    return d, r0, r1, g, conv, other


def _snaps(r):
    return {id(rec): rec for rec in r._win_tags.values()}


def test_only_a_declaring_rank_is_offered_its_superseded_snapshots():
    """The rank declares snap_offer with the switch; the directory offers it the three superseded snapshots it holds
    (not the conversation's newest); off, nothing is offered and no snap_offer goes out."""
    for on in (False, True):
        with fake_time() as clock:
            d, r0, r1, g, conv, other = _world(clock, on)
            assert len(_snaps(r1)) == 4
            assert len(r1._snap_offered) == (3 if on else 0)
            assert (d.svc.counters["snap_offers_sent"] > 0) == on
            assert not r0._snap_offered  # (its snapshot is its chain's newest)
            d.check()


def _next_turn(d, r, conv, ref):
    """The next turn of a conversation admitted on rank r (its prefix lands there)."""
    nxt = np.asarray(conv + toks(7300 + d.rid, 9), np.int64)
    d.rid += 1
    d.remember(nxt)
    r.exec_admit(d.rid, ref, nxt, len(nxt), None, None, True)
    for _ in range(3):
        d.pump()
    return r._ctx[d.rid]


@pytest.mark.parametrize("on", [False, True])
def test_a_landing_on_offered_snapshots_drops_them_first(on):
    """Rank 1's window pool (28 pages) has 4 free: a landing wants 8 (its receive cache's window and a snapshot set).
    Off it waits. On, the three superseded snapshots offered there (12 pages) count as free: it lands, and the oldest
    offered one goes first (4 pages: what its receive cache lacked), reported to the directory, which drops it."""
    with fake_time() as clock:
        d, r0, r1, g, conv, other = _world(clock, on, win=28)
        oldest = next(iter(r1._snap_offered.values()))[0] if on else None
        st = _next_turn(d, r1, other, "next")
        if not on:
            assert st.state == "queued" and not r1.counters["land_snap_reclaims"]
            return
        assert st.state == "ready" and st.landed
        assert r1.counters["land_snap_reclaims"] == 1 and r1.counters["land_snap_reclaim_pages"] == 4
        assert id(oldest) not in _snaps(r1) and len(_snaps(r1)) == 3
        assert d.svc.core.counters["snap_local_drops"] == 1
        assert r1.counters["local_drop_reports"] == 1
        d.check()


def test_a_snapshot_with_a_reader_is_never_reclaimed_under_a_landing():
    """Contract: a plan that reads an offered snapshot asks its rank first; the snapshot leaves the offer before the
    read starts, and no landing there counts or drops it while it does. Here a branch of the conversation, admitted
    on rank 0, reads one of rank 1's offered snapshots; then two landings on rank 1 want room: only the snapshots
    nobody reads are dropped for them."""
    with fake_time() as clock:
        d, r0, r1, g, conv, other = _world(clock, True, win=28)
        offered = dict(r1._snap_offered)
        branch = np.asarray(conv[:50] + toks(7400, 9), np.int64)  # (the second turn's prompt, then elsewhere)
        rid, ref, c, m = d.ctx_request(r0, branch)  # (its plan reads a snapshot of rank 1; the bytes are verified)
        read = [k for k in offered if k not in r1._snap_offered]
        assert len(read) == 1 and r1.counters["snap_unoffers"] == 1
        rec = offered[read[0]][0]
        assert m > 0 and d.svc.counters["secures_sent"] >= 1
        d.ctx_free(r0, rid, c)
        st = _next_turn(d, r1, other, "next")
        assert st.state == "ready" and r1.counters["land_snap_reclaims"] >= 1
        assert id(rec) in _snaps(r1) and all(r1._win_tags[int(s)] is rec for s in offered[read[0]][1])
        d.check()


def test_a_reader_that_comes_first_leaves_the_snapshot_out_of_the_room():
    """The same rule on the rank alone: once an unoffer names a snapshot (a read will start), its pages are no
    longer counted as free and no landing drops it, whatever room the landing lacks."""
    with fake_time() as clock:
        d, r0, r1, g, conv, other = _world(clock, True, win=28)
        recs = list(r1._snap_offered.values())
        assert r1._land_snap_pages() == 12
        assert r1._snap_unoffer(recs[0][1]) and r1._land_snap_pages() == 8
        b = r1._land_state()
        assert b["snap"] == 8 and b["win"] == b["win_real"] + 8 * PAGE_BYTES[WIN]
        st = _next_turn(d, r1, other, "next")
        assert st.state == "ready" and id(recs[0][0]) in _snaps(r1)
        d.check()


def test_a_stale_drop_of_a_snapshot_dropped_here_is_ignored():
    """The slots of a snapshot this rank dropped on its own are tombstones until the directory's barrier answer: a
    drop or a move it ordered before it knew names them no more (the pages may hold another snapshot by then)."""
    with fake_time() as clock:
        d, r0, r1, g, conv, other = _world(clock, True, win=28)
        rec, slots = next(iter(r1._snap_offered.values()))
        st = _next_turn(d, r1, other, "next")
        assert st.state == "ready" and r1.counters["land_snap_reclaims"] == 1
        # the same slots hold another snapshot now; the directory's order made before it heard of the drop
        other_rec = [rec[0], rec[1], None, slots]
        r1.reclaim.tomb_win.set(slots, r1.reclaim._bid + 1)  # (as before the barrier's answer)
        for s in slots.tolist():
            r1._win_tags[int(s)] = other_rec
        r1._on_orders({"drops": [{"kind": "snap", "slots": P.pack(slots)}]})
        assert r1.counters["drop_snap_tombstone"] == len(slots)
        assert all(r1._win_tags[int(s)] is other_rec for s in slots.tolist())
        sent, send = [], r1.ch.send
        r1.ch.send = sent.append  # (the move below is the test's own: its answer stays here)
        r1._start_move({"id": 10 ** 6, "kind": "snap", "src_slots": P.pack(slots), "dst_slots": P.pack(slots)})
        r1.ch.send = send
        assert sent == [{"t": P.DONE, "id": 10 ** 6, "ok": False}] and r1.counters["move_failed"] == 1
        for s in slots.tolist():
            del r1._win_tags[int(s)]
        r1.reclaim.tomb_win.clear()


def test_snapshots_as_the_environment_says():
    """The switch as the environment sets it (the replay's dep set: off; its switches-on row on)."""
    with fake_time() as clock:
        d, r0, r1, g, conv, other = _world(clock, None, win=28)
        st = _next_turn(d, r1, other, "next")
        assert (st.state == "ready") == r1.land_reclaimable
        d.check()
