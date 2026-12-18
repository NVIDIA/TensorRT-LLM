"""Offered pool units at the landing admission (TRTLLM_ATRIUM_LAND_RECLAIM_OFFERED, landadmit.py): with ctx_hold the
directory offers a context rank the pool units resting in its GPU; a landing admitted on their pages drops as many of
them as its receive cache lacks before its slots are claimed, instead of claiming and waiting for the pool thread's
next round. A unit a read secured first is never counted or dropped, the directory's view after the drop is the
rank's, and an aged landing's BACKFILL reservation keeps its offered pages from the backfills behind it.

The scenarios run on a fake clock without pytest fixtures (the replay calls them: tests/replay/replay_check.py, the dep
set and the switches-on row). ``test_offered_units_as_the_environment_says`` takes the switch from the environment.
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

PAGE = PAGE_BYTES[FA]
#: eight conversations of three turns on one ctx rank (each handed off to the gen): the full host makes the directory
#: pull four of them into the ctx GPU (pool units, their pages lent), the other four rest on the gen node's host
CONVS = [toks(900 + i, 23) + toks(i, 4) + toks(1000 + i, 4) + toks(2000 + i, 4) for i in range(8)]


def _world(clock, on=None):
    """A ctx rank of the ctx pool with ctx_hold, whose engine counts the lent pages as available and asks for pages
    before it lacks them: the directory offers it its four pool units (7 pages each; the targets taken as full and
    every unit as worth less than what a target would lose, so the hold offers them all; no watermark of the ctx GPU
    demotes them while its engine's requests take its free pages). ``on``: the switch (None: as the environment
    says)."""
    setup = None if on is None else (lambda r: setattr(r, "land_reclaim_offered", on and r.role == "ctx"))
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, arena_slots={FA: 30, WIN: 12}, gpu_slots={FA: 400, WIN: 200},
                   clock=clock, sets={"ctx_pool": True, "ctx_hold": True, "ctx_watermarks": (0.0, 0.0)},
                   rank_setup=setup)
    r, g = d.ctx(0), d.gen(0)
    for rnd in range(3):
        for i in range(8):
            conv = CONVS[i][:23 + 4 * rnd]
            rid, ref, c, m = d.ctx_request(r, conv, expect_gen=True)
            grid, gc = d.handoff(r, c, g, ref, conv)
            d.ctx_free(r, rid, c)
            d.gen_end(g, grid, gc)
            d.hub.tick()
            d.pump()
    core = d.svc.core
    core._choose_target = lambda st, nbytes, u: None
    core._hold_losses = lambda st, need: ()
    core._worth_less = lambda u, nbytes, losses: True
    r.engine_ctx_reclaimable = True  # (kv_hooks CAPABILITIES "ctx_page_budget_reclaimable"; HELLO reclaim)
    d.svc.parts[r.cfg.name].reclaim = True
    r.reclaim.ctx_hold = bool(d.svc._ctx_hold_ready(d.svc.parts[r.cfg.name]))
    r.cfg.free_report_s = 0.0
    for _ in range(3):
        clock.advance(0.5)
        d.hub.tick()
        d.pump()
    assert r.reclaim.ctx_hold and len(r._fa_lent) == 28 and r.reclaim.lent_offered() == 28
    r.land_margin, r.land_hw = 0.0, 1.0  # (the landing budget fits on the lent pages it counts, the free pages do not)
    _receive_as_the_engine(r)
    return d, r, g


def _receive_as_the_engine(r):
    """The fake manager raises when a receive cache finds no page; KVCM's receive slots come back empty instead
    (``ReceiveSlots.alloc``: the landing claims and tries again)."""
    k, real = r.be.k, r.be.receive_alloc

    def alloc(scope, tokens, end, rewind, match_end=None):
        need = end // TPB - k.match(tokens, end if match_end is None else match_end)
        if k.free_bytes()[FA] // PAGE < need:
            return None
        return real(scope, tokens, end, rewind, match_end)

    r.be.receive_alloc = alloc


def _occupy(r, free):
    """The engine's other requests take every free FA page but ``free`` (a cache of their own)."""
    k = r.be.k
    n = k.free_bytes()[FA] // PAGE - free
    c = k.new_cache(np.asarray(toks(9900, n * TPB), np.int64), 0)
    k.grow(c, n, history=n * TPB)
    assert k.free_bytes()[FA] // PAGE == free
    return c


def _admit(d, r, i, tail, ref):
    """The next turn of conversation i (a tail of ``tail`` tokens) admitted on rank r; its prefix lands there."""
    t = np.asarray(CONVS[i] + toks(7300 + d.rid, tail), np.int64)
    d.rid += 1
    d.remember(t)
    r.exec_admit(d.rid, ref, t, len(t), None, None, True)
    d.pump()
    return r._ctx[d.rid]


def _unit_of(d, r, i):
    """The slots of conversation i's main copy on rank r's GPU (its pool unit there)."""
    core, loc = d.svc.core, d.svc.parts[r.cfg.name].loc
    t = np.asarray(CONVS[i][:31], np.int64)
    keys = set(P.key_list(P.chain_keys(t, TPB, (len(t) - 1) // TPB)))
    runs = {run for key, run in core.index.items() if key in keys}
    out = [int(v) for run in runs for c in run.ext if c.main and c.loc.loc is loc and c.slots is not None
           for v in c.slots]
    return sorted(out)


def _offered(r):
    """{unit index: sorted slots} of the units still offered to rank r."""
    return {i: sorted(int(v) for v in sl) for i, (_s, sl) in enumerate(r.reclaim.units) if sl is not None}


@pytest.mark.parametrize("on", [False, True])
def test_a_landing_on_offered_units_drops_them_and_lands_at_once(on):
    """The engine's requests leave 4 FA pages free; the next turn of a conversation resting on the gen node's host
    lands 7 here. The budget counts the 28 lent pages as free (it always did) and admits it. Off, its receive cache
    finds 4 pages: it claims, the pool thread's next round drops a unit for the claim's demand, and it lands on its
    retry. On, it drops one offered unit (7 pages, the first in the offer's order: a unit larger than the 3 pages it
    lacks goes whole, the drop minimum) before its slots are claimed and lands at once, without a claim; the budget
    fitted it only with the offered pages. Either way the directory hears of the drop as a local one, and its view of
    the GPU is the rank's again (Deployment.check: the copies it has there are the pages the rank holds)."""
    with fake_time() as clock:
        d, r, g = _world(clock, on)
        first = _offered(r)[0]
        busy = _occupy(r, 4)
        s0 = d.svc.counters["local_drop_blocks"]
        st = _admit(d, r, 4, 8, "next")
        if not on:
            assert st.state == "asked" and r.counters["landing_claims"] == 1
            assert r.counters["receive_alloc_refused"] == 1 and r.counters["ctx_hold_drop_pages"] == 7
            assert not r.counters["land_offer_takes"]
            clock.advance(0.05)
            d.pump()
        else:
            assert st.state == "ready" and st.landed == 7 and not r.counters["landing_claims"]
            assert r.counters["land_offer_lacks"] == r.counters["land_offer_takes"] == 1
            assert r.counters["land_offer_drop_units"] == 1 and r.counters["land_offer_drop_pages"] == 7
            assert r.counters["land_offer_only"] == 1 and not r.counters["land_offer_short"]
            assert r.counters["local_drops_landing"] == 1 and not r.counters["ctx_hold_drop_pages"]
            assert r.lat["land_offer_drop_ms"].n == 1 and r.lat["land_offer_room_pages"].max == 28
            assert " offered 28 pages: takes 1 (1 units, 7 pages, " in r.stats_line()
        assert st.state == "ready" and st.landed == 7
        assert first not in _offered(r).values() and not set(first) & set(r._fa_lent)
        assert len(r._fa_lent) == 21 and r.reclaim.lent_offered() == 21
        assert d.svc.counters["local_drop_blocks"] - s0 == 7
        loc = d.svc.parts[r.cfg.name].loc
        at = {int(v) for run in set(d.svc.core.index.values()) for c in run.ext
              if c.loc.loc is loc and c.slots is not None for v in c.slots}
        assert not set(first) & at  # (the directory no longer has the dropped unit's copy there)
        r.be.k.close(busy)
        d.pump()
        d.check()


def test_a_unit_a_read_secured_first_is_never_dropped():
    """The next turn of a conversation whose pool unit rests on this GPU, the first in the offer's order: its plan
    reads that unit, so the service asks the rank first (ORDERS "unoffer"), the unit leaves the offer and is neither
    counted nor dropped. The landing lacks 3 pages for its receive cache: the next unit in the offer's order goes, the
    read one stays (its pages lent, its bytes the conversation's)."""
    with fake_time() as clock:
        d, r, g = _world(clock, True)
        mine = _unit_of(d, r, 0)
        offered = _offered(r)
        assert offered[0] == mine  # (the first the offer would drop)
        busy = _occupy(r, 4)
        st = _admit(d, r, 0, 8, "next")
        assert r.counters["unoffers"] == 1 and st.state == "ready" and st.landed == 7
        assert r.counters["land_offer_takes"] == 1 and r.counters["land_offer_drop_pages"] == 7
        assert r.lat["land_offer_room_pages"].max == 21  # (counted without the read one)
        assert r._lent_held(np.asarray(mine, np.int64)).all()
        assert not set(offered[1]) & set(r._fa_lent)  # (the next one went)
        r.be.k.close(busy)
        d.pump()
        d.check()


def _backfill_world(clock, secured=0):
    """Two queued landings: H, the next turn of conversation 4 with a 40-token tail (aged: it waited 3 s), whose
    prefix and prefill (19 pages) do not fit the 28 lent pages the budget counts; and x, conversation 5's with a 4-token
    tail, which does. No FA page is free: x's receive cache lacks all 7 of its pages. BACKFILL with a reservation for
    H whose shadow lets x pass; ``secured`` units leave the offer first (reads secured them)."""
    d, r, g = _world(clock, True)
    r.land_backfill = True
    r.ctx_demand_s = 2.0
    r._la_rate, r._la_hold, r._la_land_bps = 1000.0, 0.5, 1e6
    r._ctx_demand = lambda count=True: 0.0  # (no claim, no drop ahead of the demand: the look alone decides)
    r._land_shadow = lambda b, h, now: {"t": now + 100.0, "extra": float("inf"), "done": None,
                                        "spare": float("inf"), "rate": 1000.0, "hold": 0.5, "demote": 2.0, "head": h}
    for i in range(secured):
        assert r.reclaim.unoffer(np.asarray(_offered(r)[i], np.int64))
    r.land_hw = -1.0  # (both wait until the look below)
    H = _admit(d, r, 4, 40, "H")
    clock.advance(3.0)
    x = _admit(d, r, 5, 4, "x")
    assert H.state == x.state == "queued"
    _occupy(r, 0)
    r.land_hw = 1.0
    return d, r, H, x


def test_backfill_takes_only_the_offered_pages_beyond_the_reserved_heads():
    """With BACKFILL, the aged head H holds a reservation: its prefix and prefill (19 pages) keep that many of the 28
    offered pages. x lacks 7 and 9 are beyond H's: it lands as a backfill and drops one unit, 21 stay offered."""
    with fake_time() as clock:
        d, r, H, x = _backfill_world(clock)
        own = -(-(H.land_need + r._owed(H)) // PAGE)
        assert own == 19
        r._pump_land_queue(force=True)
        d.pump()
        assert H.state == "queued" and x.state == "ready" and x.landed == 7
        assert r.counters["land_backfills_a"] == 1 and r.counters["land_offer_takes"] == 1
        assert r.reclaim.lent_offered() == 21 >= own and not r.counters["land_offer_kept"]


def test_backfill_never_spends_the_reservation_through_offered_pages():
    """Contract: as above, but a read secured one unit first: 21 pages are offered, 2 beyond H's 19. x would lack 7:
    it does not start (its receive cache would claim, and the pool thread would drop H's pages for it), and no offered
    unit goes. The engine's page budget still leaves H's pages out (the reservation's hide)."""
    with fake_time() as clock:
        d, r, H, x = _backfill_world(clock, secured=1)
        r._pump_land_queue(force=True)
        d.pump()
        assert H.state == x.state == "queued"
        assert r.counters["land_offer_kept"] >= 1 and not r.counters["land_offer_takes"]  # (one per look)
        assert not r.counters["land_backfills_a"] and not r.counters["land_backfills_b"]
        assert r.reclaim.lent_offered() == 21 and len(r._fa_lent) == 28
        assert r._land_hide == 19


def test_offered_units_as_the_environment_says():
    """The switch as the environment sets it (the replay's dep set: off, the landing claims; its switches-on row: on,
    it lands at once)."""
    with fake_time() as clock:
        d, r, g = _world(clock)
        busy = _occupy(r, 4)
        st = _admit(d, r, 4, 8, "next")
        assert (st.state == "ready") == r.land_reclaim_offered
        assert bool(r.counters["landing_claims"]) != r.land_reclaim_offered
        clock.advance(0.05)
        d.pump()
        assert st.state == "ready"
        r.be.k.close(busy)
        d.pump()
        d.check()
