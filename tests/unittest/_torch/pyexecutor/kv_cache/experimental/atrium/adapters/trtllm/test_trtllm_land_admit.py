"""The landing admission past the budget's fit (landadmit.py): the prefill rate on wall time (the claim horizon), rank
balance (TRTLLM_ATRIUM_LAND_BALANCE) and EASY backfill past an aged landing that does not fit
(TRTLLM_ATRIUM_LAND_BACKFILL), with its reservation hidden from the engine's page budget.

The scenarios run on a fake clock without pytest fixtures (the replay calls them: tests/replay/replay_check.py, the dep
set and the switches-on rows). Most set the switches on the rank; ``test_landings_as_the_environment_says`` takes them
from the environment, as a rank reads them at start.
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
from test_trtllm_flow import Deployment, _turn, toks  # noqa: E402

PAGE = PAGE_BYTES[FA]


# ---------------------------------------------------------------------------------------------- the prefill rate
def test_the_claim_horizon_comes_from_wall_time_and_idle_passes_leave_it():
    """TRTLLM_ATRIUM_LAND_WALL_HORIZON: the claim horizon is the tokens the engine computes within it, at tokens per
    wall second of the passes that computed them. Idle passes (pacing, a spin: on hardware the pass interval fell to
    about 0) neither add nor shrink it; counted in passes over that interval (the switch off), the horizon took every
    admitted prompt."""
    with fake_time() as clock:
        d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=1, gen="none", clock=clock)
        r = d.ctx(0)
        chunk = r.chunk_tokens  # (3 blocks)
        r.land_wall_horizon = False  # (off, the default: the former horizon)
        assert r._horizon_tokens() == 8 * chunk  # (a chunk every 0.25 s, the pass interval's prior)
        r.land_wall_horizon = True
        assert r._horizon_tokens() == 8 * chunk  # (the rate's prior: the same)
        for _ in range(500):
            clock.advance(1e-4)
            r.exec_ctx_pass({})
        assert r._pass_dt < 0.01 and r._la_rate == 0.0
        assert r._horizon_tokens() == 8 * chunk
        r.land_wall_horizon = False
        assert r._horizon_tokens() == 200 * chunk  # (off: passes over the interval the idle passes shrank)
        r.land_wall_horizon = True
        tokens = np.asarray(toks(4100, 40 * chunk + 1), np.int64)
        d.rid += 1
        r.exec_admit(d.rid, "busy", tokens, len(tokens), None, None, False)
        d.pump()
        c = r.be.k.new_cache(tokens, len(tokens) - 1)
        pos = 0
        for i in range(30):  # a chunk every 0.1 s of wall time, idle passes between
            pos += chunk
            r.be.k.grow(c, -(-pos // TPB))
            r.exec_chunk(d.rid, c, pos, False)
            r.be.k.commit(c, pos)
            clock.advance(0.1)
            r.exec_ctx_pass({})
            for _ in range(5):
                clock.advance(1e-4)
                r.exec_ctx_pass({})
        assert r._la_rate == pytest.approx(chunk / 0.1, rel=0.05)
        assert r._horizon_tokens() == 20 * chunk  # (2 s at 10 chunks a second)
        r.be.k.close(c)


# ---------------------------------------------------------------------------------------------- rank balance
def _balance_world(clock, balance=None, busy=False):
    """Rank 1 of a DEP-like ctx node with two queued landings: A (prefix 20 blocks, prefill 1.5) and B (prefix 5,
    prefill 5.5). The FA pool (160 blocks, margin 0.7: 112 left over) lets one of them land, not both. ``busy``: a
    miss admitted on rank 1 (15 blocks to compute) keeps it from running short. ``balance`` None: as the rank read
    the environment."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 160, WIN: 120}, clock=clock)
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    convs = {"A": toks(600, 81), "B": toks(601, 21)}
    for conv in convs.values():
        _turn(d, r0, g, conv)
    r1.land_hw = -1.0  # (nothing lands until both wait)
    r1.land_balance = r1.land_balance if balance is None else balance
    rids = {}
    for name, tail in (("A", 5), ("B", 21)):
        conv = np.asarray(convs[name] + toks(610 + len(name) + tail, tail), np.int64)
        d.rid += 1
        d.remember(conv)
        r1.exec_admit(d.rid, name, conv, len(conv), None, None, True)
        rids[name] = d.rid
        d.pump()
        d.pump()
    if busy:
        d.rid += 1
        miss = np.asarray(toks(620, 15 * TPB), np.int64)
        r1.exec_admit(d.rid, "miss", miss, len(miss), None, None, True)
        d.pump()
        r1.land_margin = 0.6  # (the miss owes 15 blocks: 96 left over)
    else:
        r1.land_margin = 0.7
    assert all(r1._ctx[rid].state == "queued" for rid in rids.values())
    return d, r1, rids


@pytest.mark.parametrize("balance", [False, True])
def test_a_rank_running_short_lands_the_smallest_landing_first(balance):
    """Nothing is schedulable on rank 1: it runs short in its next step. Shortest prefill first lands A (20 blocks to
    copy); with BALANCE the smallest landing, B (5 blocks), lands first: the first to land unblocks the rank."""
    with fake_time() as clock:
        d, r1, rids = _balance_world(clock, balance)
        r1.land_hw = 0.9
        r1._pump_land_queue(force=True)
        d.pump()
        first, second = ("B", "A") if balance else ("A", "B")
        assert r1._ctx[rids[first]].state == "ready" and r1._ctx[rids[first]].landed
        assert r1._ctx[rids[second]].state == "queued"
        assert r1.counters["land_balance_starts"] == (1 if balance else 0)
        d.check()


def test_a_rank_with_work_keeps_the_shortest_prefill_first():
    """BALANCE on, but a miss with 15 blocks to compute is schedulable on rank 1: it does not run short in its next
    step, and the landings go shortest prefill first."""
    with fake_time() as clock:
        d, r1, rids = _balance_world(clock, True, busy=True)
        assert not r1._land_short(clock())
        r1.land_hw = 0.9
        r1._pump_land_queue(force=True)
        d.pump()
        assert r1._ctx[rids["A"]].state == "ready" and r1._ctx[rids["B"]].state == "queued"
        assert r1.counters["land_balance_starts"] == 0
        d.check()


# ---------------------------------------------------------------------------------------------- an aged head
def _held_world(clock):
    """A ctx GPU without a gen (its main copies stay here at rest: 135 of its 200 FA pages held, 65 free) with the next
    turns of four 30-block conversations and three 5-block ones to come."""
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=1, gen="none", gpu_slots={FA: 200, WIN: 120}, clock=clock)
    r = d.ctx(0)
    r.cfg.free_report_s = 0.0
    big = [toks(3000 + i, 30 * TPB + 1) for i in range(4)]
    small = [toks(3500 + i, 5 * TPB + 1) for i in range(3)]
    for conv in big + small:
        rid, ref, c, m = d.ctx_request(r, conv)
        d.ctx_free(r, rid, c)
        clock.advance(1.0)
        d.hub.tick()
        d.pump()
    assert r._held_blocks == 135 and r.be.free_bytes()[FA] // PAGE == 65
    return d, r, big, small


def _measured(r):
    """What the rank would have measured: 1,000 prefill tokens a wall second, a hold time of 0.5 s, a landing rate of
    1 MB/s; a demotion within the claim horizon, 2 s."""
    r.ctx_demand_s = 2.0
    r._la_rate, r._la_hold, r._la_land_bps = 1000.0, 0.5, 1e6


def _next(d, r, conv, ref, tail=8):
    d.rid += 1
    t = np.asarray(conv + toks(5000 + d.rid, tail), np.int64)
    d.remember(t)
    r.exec_admit(d.rid, ref, t, len(t), None, None, False)
    d.pump()
    d.pump()
    return d.rid


def _aged_head(clock, balance=None, backfill=None, bound=6.0):
    """The next turn of a 30-block conversation (L) waits 3 s, aged, behind its claim: the budget wants 75 free pages
    for it, 65 are; then the next turns of the three 5-block ones (S), which fit. Rounds of 1 s (the service's tick,
    the pumps) until all have landed: {name: the round it started in}, the rank, the requests. The switches as given
    (None: as the rank read them from the environment)."""
    d, r, big, small = _held_world(clock)
    on = (r.land_balance if balance is None else balance, r.land_backfill if backfill is None else backfill)
    r.land_balance = r.land_backfill = False
    hw, r.land_hw = r.land_hw, -1.0  # (nothing starts until all wait)
    rids = {"L": _next(d, r, big[0], "L")}
    clock.advance(3.0)
    rids.update({f"S{i}": _next(d, r, conv, f"S{i}") for i, conv in enumerate(small)})
    assert all(r._ctx[x].state == "queued" for x in rids.values())
    r.land_hw = hw
    (r.land_balance, r.land_backfill), r.land_backfill_bound_s = on, bound
    if r.land_backfill:
        _measured(r)
    started = {}
    for k in range(20):
        r._pump_land_queue(force=True)
        started.update({n: k for n, x in rids.items() if n not in started and r._ctx[x].state != "queued"})
        if len(started) == len(rids):
            break
        clock.advance(1.0)
        d.hub.tick()
        d.pump()
    return started, d, r, rids


@pytest.mark.parametrize("balance", [False, True])
def test_an_aged_landing_is_never_delayed_by_smaller_ones(balance):
    """Contract: the aged landing L that does not fit is never delayed by landings promoted past it. Off: L holds back
    the small ones (S) until its claim made the room, then lands first. BALANCE (the rank is short: nothing is
    schedulable) reorders no landing past an aged one: the same order, L in the same round."""
    with fake_time() as clock:
        off, *_ = _aged_head(clock, False, False)
    with fake_time() as clock:
        got, d, r, rids = _aged_head(clock, balance, False)
        assert got == off and all(got[f"S{i}"] >= got["L"] for i in range(3)), (got, off)
        assert r.counters["land_balance_starts"] == (4 if balance else 0)
        d.check()


@pytest.mark.parametrize("balance", [False, True])
def test_an_aged_landing_is_never_delayed_by_backfills(balance):
    """Contract, with BACKFILL (alone and with BALANCE): the small ones land at once, past L (they fit the pages spare
    once L's forecast releases came: the 135 pages held here, demoted within 2 s), and L lands in the same round as
    without them; it started no later than its first forecast."""
    with fake_time() as clock:
        off, *_ = _aged_head(clock, False, False)
    with fake_time() as clock:
        got, d, r, rids = _aged_head(clock, balance, True)
        assert got["L"] <= off["L"] and all(got[f"S{i}"] < off["L"] for i in range(3)), (got, off)
        assert r.counters["land_backfills_b"] == 3 and r.counters["land_backfill_heads"] == 1
        assert r.counters["land_backfill_head_late"] == 0
        assert r.lat["land_backfill_early_ms"].n == 1 and r.lat["land_backfill_per_head"].max == 3
        assert r._land_hide == 0  # (no head holds a reservation any more)
        d.check()


def test_no_landing_passes_an_aged_one_past_the_bound():
    """L waited 3 s in the queue, past a bound of 2 s: nothing passes it any more (it holds the queue as without
    BACKFILL, its claim makes the room, land_queue_s stays its timeout)."""
    with fake_time() as clock:
        off, *_ = _aged_head(clock, False, False)
    with fake_time() as clock:
        got, d, r, rids = _aged_head(clock, True, True, bound=2.0)
        assert got == off and all(got[f"S{i}"] >= got["L"] for i in range(3)), (got, off)
        assert r.counters["land_backfill_head_bound"] == 1 and not r.counters["land_backfills_b"]
        d.check()


# ---------------------------------------------------------------------------------------------- the backfill condition
def _queued_world(clock):
    """_held_world with L (aged, blocked) and three 5-block landings queued; the budget's state for a look."""
    d, r, big, small = _held_world(clock)
    r.land_backfill = False
    hw, r.land_hw = r.land_hw, -1.0
    L = _next(d, r, big[0], "L")
    clock.advance(3.0)
    S = [_next(d, r, conv, f"S{i}") for i, conv in enumerate(small)]
    r.land_hw, r.land_backfill = hw, True
    _measured(r)
    return d, r, r._ctx[L], [r._ctx[x] for x in S]


def test_the_shadow_counts_held_pages_admitted_prefills_and_finished_ones():
    """The head's shadow time is the first forecast release after which the budget fits it: the pages held here at
    rest after a demotion (2 s); a started prefill once the work before it is done (at 1,000 tokens a second), held
    0.5 s, demoted; a finished one at its prefill end plus the hold time and a demotion."""
    with fake_time() as clock:
        d, r, L, S = _queued_world(clock)
        now = clock()
        b = r._land_state()
        page = r.be.page_bytes(r.fa_lg)
        need = L.land_need + r._owed(L) + (max(b["pmax"], L.land_need) + r._chunk_bytes()) + r.land_margin * b["cap"]
        res = r._land_shadow(b, L, now)
        assert res["t"] == now + 2.0 and res["done"] is None and res["spare"] == float("inf")
        assert res["extra"] == pytest.approx(b["free"] - b["owed"] + 135 * page - need)
        # without the held pages (65 free, 75.25 wanted), two prefills: one finished 0.2 s ago whose cache waits for the
        # engine (20 tokens: 5 pages, released at 2.3 s), not enough; and a started one, 40 tokens of 60 to go (15
        # pages: done at 0.04 s, released at 2.54 s), after which L fits
        held, r._held_blocks = r._held_blocks, 0
        fin = r._ctx[S[0].rid]
        fin.state, fin.prefill_sent, fin.pf_t, fin.prompt_len = "ready", True, now - 0.2, 20
        st = r._ctx[S[1].rid]
        st.state, st.started, st.pos_done, st.prompt_len = "ready", True, 20, 60
        assert b["free"] - b["owed"] + 5 * page < need <= b["free"] - b["owed"] + 20 * page
        res = r._land_shadow(b, L, now)
        assert res["t"] == pytest.approx(now + 0.04 + 0.5 + 2.0) and res["done"] == pytest.approx(now + 0.04)
        assert res["spare"] == pytest.approx(0.0)  # (it counts on the started prefill's end: nothing may run before)
        assert res["extra"] == pytest.approx(b["free"] - b["owed"] + 20 * page - need)
        # without the started one, no forecast release lets L fit: no shadow
        st.state, st.started = "new", False
        assert r._land_shadow(b, L, now) is None
        r._held_blocks = held


def test_backfill_admits_what_comes_back_or_fits_the_spare_room_and_refuses_the_rest():
    """With a reservation forecast for L at t_H: (a) a landing whose pages come back before t_H starts; (b) one whose
    prefix and prefill fit the pages spare at t_H starts, taken from them; one that fits neither waits, and so does one
    whose prefill would run before the prefill t_H counts on with no compute to spare."""
    with fake_time() as clock:
        d, r, L, S = _queued_world(clock)
        now = clock()
        b = r._land_state()
        cons = S[0].land_need + r._owed(S[0])
        base = {"head": L, "rate": 1000.0, "hold": 0.5, "demote": 2.0, "done": None, "spare": float("inf")}
        # (a): lands in 80 us (80 bytes at 1 MB/s), 9 tokens of prefill at 1,000 a second, back 2.509 s from now
        res = dict(base, t=now + 2.6, extra=0.0)
        assert r._land_backfill(b, res, S[0], now) and r.counters["land_backfills_a"] == 1
        res = dict(base, t=now + 2.5, extra=0.0)
        assert not r._land_backfill(b, res, S[0], now)
        # (b): the spare pages at t_H
        res = dict(base, t=now + 2.0, extra=2 * cons)
        assert r._land_backfill(b, res, S[0], now) and r._land_backfill(b, res, S[1], now)
        assert res["extra"] == 0.0 and not r._land_backfill(b, res, S[2], now)
        assert r.counters["land_backfills_b"] == 2 and L.bf_n == 3
        # the compute t_H counts on: a prefill landing before it is done needs spare compute
        res = dict(base, t=now + 3.0, extra=4 * cons, done=now + 0.5, spare=5.0)
        assert not r._land_backfill(b, res, S[2], now)  # (9 tokens, 5 to spare)
        res = dict(base, t=now + 3.0, extra=4 * cons, done=now + 0.5, spare=10.0)
        assert r._land_backfill(b, res, S[2], now) and res["spare"] == pytest.approx(1.0)
        # and never the head's window pages
        b2 = dict(b, win=r._land_win_bytes(L) + r._land_win_bytes(S[2]) - 1)
        assert not r._land_backfill(b2, dict(base, t=now + 3.0, extra=4 * cons), S[2], now)
        d.check()


def test_no_backfill_before_the_rank_measured_its_rates():
    with fake_time() as clock:
        d, r, L, S = _queued_world(clock)
        r._la_hold = None
        r._pump_land_queue(force=True)
        assert all(s.state == "queued" for s in S) and r.counters["land_backfill_unforecast"] == 1
        r._pump_land_queue(force=True)
        assert r.counters["land_backfill_unforecast"] == 1  # (once per head)
        d.check()


# ---------------------------------------------------------------------------------------------- the engine's view
def _engine_admits(r, rid) -> bool:
    """The engine's page-budgeted admission of a first chunk (TensorRT-LLM KVCacheV2Scheduler with
    TRTLLM_SCHED_CTX_PAGE_BUDGET=1): its prompt less what the pool holds for it fits the free pages plus those the pool
    offers (reclaimable_pages), less one chunk's reserve and what the started prompts still allocate."""
    pages = r.be.free_bytes()[FA] // PAGE + r.reclaimable_pages(FA)  # (the fake manager: a pool group per layer group)
    committed = sum(st.prompt_len - st.pos_done for st in r._ctx.values() if st.started and not st.prefill_sent)
    st = r._ctx[rid]
    return st.prompt_len - r.held_prompt_tokens(rid) <= pages * TPB - r.chunk_tokens - committed


@pytest.mark.parametrize("backfill", [False, True])
def test_the_reservation_is_invisible_to_new_first_chunks(backfill):
    """Contract: while L waits for its reservation, the engine never admits a new first chunk on L's pages: the pages
    atrium offers its page budget (held at rest here) leave L's prefix and prefill out. A request admitted here before
    L keeps its room; once L landed the engine sees every page again. Without BACKFILL the new request is admitted on
    them (L then waits for what it took)."""
    with fake_time() as clock:
        d, r, big, small = _held_world(clock)
        r.land_backfill = backfill
        _measured(r)
        r.land_hw = -1.0
        r._ctx_demand = lambda count=True: 0.0  # (no claim: the pages stay held here, offered to the engine)
        d.rid += 1
        old = np.asarray(toks(4200, 150 * TPB), np.int64)  # (admitted before L: 150 pages owed)
        r.exec_admit(d.rid, "old", old, len(old), None, None, False)
        rid_old = d.rid
        d.pump()
        L = _next(d, r, big[0], "L")
        clock.advance(3.0)
        d.rid += 1
        new = np.asarray(toks(4300, 170 * TPB), np.int64)  # (admitted after L: 170 pages)
        r.exec_admit(d.rid, "new", new, len(new), None, None, False)
        rid_new = d.rid
        d.pump()
        assert r._ctx[rid_old].state == r._ctx[rid_new].state == "ready"
        r.land_hw = 0.9
        r._pump_land_queue(force=True)
        assert r._ctx[L].state == "queued" and (r.counters["land_backfill_heads"] == 1) == backfill
        # L's prefix and prefill (33 pages) are out of the 135 offered: the engine sees 167 pages, 200 without
        assert r._land_hide == (-(-(r._ctx[L].land_need + r._owed(r._ctx[L])) // PAGE) if backfill else 0) == (
            33 if backfill else 0)
        assert _engine_admits(r, rid_old)  # (150 pages: admitted before L)
        assert _engine_admits(r, rid_new) == (not backfill)  # (170 pages)
        # L lands (room was made for it): every page is offered again
        r.land_margin = -10.0
        r._pump_land_queue(force=True)
        assert r._ctx[L].state != "queued" and r._land_hide == 0
        assert r.reclaimable_pages(FA) == r._held_blocks + len(r._fa_lent) > 0
        d.pump()
        d.check()


# ---------------------------------------------------------------------------------------------- measured on the rank
def test_the_hold_time_and_the_landing_rate_are_measured_with_backfill_only():
    """BACKFILL measures, on this rank's own requests, a prefill end to the engine's release of its cache (the hold
    time) and a landing's bytes over its start to ready; off, it reads no clock for them."""
    for backfill in (False, True):
        with fake_time() as clock:
            d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, clock=clock)
            r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
            for r in (r0, r1):
                r.land_backfill = backfill
            conv = toks(4400, 41)
            rid, ref, c, m = d.ctx_request(r0, conv, expect_gen=True)
            clock.advance(0.7)  # (the hand-off takes 0.7 s)
            grid, gc = d.handoff(r0, c, g, ref, conv)
            d.ctx_free(r0, rid, c)
            d.gen_end(g, grid, gc)
            assert (r0._la_hold == pytest.approx(0.7)) if backfill else r0._la_hold is None
            check = r1._check_landings
            r1._check_landings = lambda: (clock.advance(0.25), check())[1]  # (every look at a landing: 0.25 s on)
            nxt = np.asarray(conv + toks(4401, 9), np.int64)
            d.rid += 1
            d.remember(nxt)
            r1.exec_admit(d.rid, "next", nxt, len(nxt), None, None, True)
            st = r1._ctx[d.rid]
            for _ in range(20):
                if st.state == "ready":
                    break
                d.pump(5)
            assert st.state == "ready" and st.landed and st.ready_t > st.land_t
            want = st.land_need / (st.ready_t - st.land_t)
            assert r1._la_land_bps == (pytest.approx(want) if backfill else 0.0)
            del r1._check_landings
            d.check()


# ---------------------------------------------------------------------------------------------- from the environment
def test_landings_as_the_environment_says():
    """The switches as the environment sets them (the replay's dep set: off; its switches-on rows:
    TRTLLM_ATRIUM_LAND_BALANCE=1, TRTLLM_ATRIUM_LAND_BACKFILL=1). Rank balance: the smallest landing first on a rank
    running short. The aged head: L never lands later than with every switch off, and smaller landings pass it only
    as backfills."""
    with fake_time() as clock:
        d, r1, rids = _balance_world(clock)
        r1.land_hw = 0.9
        r1._pump_land_queue(force=True)
        d.pump()
        first = "B" if r1.land_balance else "A"
        assert r1._ctx[rids[first]].state == "ready" and r1._ctx[rids["AB".replace(first, "")]].state == "queued"
        d.check()
    with fake_time() as clock:
        off, *_ = _aged_head(clock, False, False)
    with fake_time() as clock:
        got, d, r, rids = _aged_head(clock)
        assert got["L"] <= off["L"]
        assert all((got[f"S{i}"] < got["L"]) == r.land_backfill for i in range(3)), got
        d.check()
