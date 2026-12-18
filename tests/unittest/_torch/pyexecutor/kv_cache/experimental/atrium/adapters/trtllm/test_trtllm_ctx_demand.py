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
"""The ctx VRAM pool holds what the engine does not allocate within the claim horizon.

Seen on hardware (5+4, ctx pool): a claim was sent only while it exceeded the free pages; the directory demoted the
units until the claim plus its high watermark was free, the next report claimed nothing, and the units came back down
to the pool's acceptance line, under the claim again: every claim took ~11 GiB out and as much came back within
seconds, and the pool averaged 3.7 GiB of a GPU with 36 GiB free. The claim itself was what the engine's page budget
reserves before it admits the next first chunk (the whole rest of every started prompt: some 40 s of allocation).

- every FREE report carries the standing demand (_ctx_demand): the directory keeps the free pages above it and puts
  no unit where it would take it back;
- with an engine whose page budget counts the pages lent here as available (kv_hooks CAPABILITIES
  "ctx_page_budget_reclaimable"), the demand is what it allocates within the claim horizon: the chunks of the admitted
  prompts and the next landing, not their whole rest;
- that engine asks for pages before a pass could lack them (on_kv_deficit): the units the directory offered this rank
  are dropped at once on the executor thread (never pages a move reads or a landing holds) and reported;
- the demand counts the head of the landing queue, all that the landing budget wants free before it starts, on every
  ctx whatever holds its pages (main copies at rest, snapshots): a landing that waited for room nobody asked the
  directory for timed out and computed its prompt. Room no page here could make is not claimed (claim_unfit): that
  landing gives up after land_queue_s.

The scenarios run on the fake_clock fixture (conftest.py).
"""

import os
import sys
import threading

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from fake_kvcm import FA, PAGE_BYTES, TPB, WIN  # noqa: E402
from test_trtllm_ctx_pool_claim import _adds, _claims, _pooled  # noqa: E402
from test_trtllm_ctx_wedge import _admit, _chunk  # noqa: E402
from test_trtllm_flow import Deployment, toks  # noqa: E402

PAGE = PAGE_BYTES[FA]


def _two_ctx(clock, engine=False, sets=None, host_fa=30):
    """Two ctx GPUs on one node and a gen; rank a is observed, rank b carries traffic whose spills keep the hosts
    full, so the directory keeps pulling units into the ctx GPUs (the pool fills whatever room a leaves)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, arena_slots={FA: host_fa, WIN: 12},
                   gpu_slots={FA: 400, WIN: 200}, clock=clock, sets=sets or {"ctx_pool": True})
    a, b, g = d.ctx(0), d.ctx(1), d.gen(0)
    for r in (a, b):
        r.cfg.free_report_s = 0.0
    _engine(d, a, engine)
    convs = [toks(900 + i, 23) for i in range(8)]

    def traffic(rnd):
        for i, conv in enumerate(convs):
            rid, ref, c, m = d.ctx_request(b, conv, expect_gen=True)
            grid, gc = d.handoff(b, c, g, ref, conv)
            d.ctx_free(b, rid, c)
            d.gen_end(g, grid, gc)
            clock.advance(0.3)
            d.hub.tick()
            d.pump()
            convs[i] = conv + toks(1000 * rnd + i, 4)

    for rnd in range(10):
        traffic(rnd)
    return d, a, traffic


def _engine(d, r, on=True):
    """Rank r's engine counts the pages lent here as available and asks for pages before it lacks them (what the
    connector reads from kv_hooks.CAPABILITIES; HELLO "reclaim": the directory offers units here)."""
    r.engine_ctx_reclaimable = on
    d.svc.parts[r.cfg.name].reclaim = on
    r.reclaim.ctx_hold = bool(d.svc._ctx_hold_ready(d.svc.parts[r.cfg.name]))  # (what its READY would have said)


def _pass_with_deficit(r, need_pages):
    """The engine's pass before it allocates: what it could lack beyond the free pages goes to on_kv_deficit."""
    free = r.be.free_bytes()[FA] // PAGE
    if free < need_pages:
        r.exec_ctx_deficit(0, need_pages - free)


def test_the_demand_stands_so_units_do_not_come_back_while_the_head_waits(fake_clock):
    """A head that needs some of the lent pages waits (the engine's page budget would admit it only with its whole
    prompt free). Sent only while it exceeded the free pages (the earlier rule), the claim let the units come back as
    soon as it was met, and the next report claimed them out again; standing, it keeps them out."""
    runs = {}
    for name in ("edge", "standing"):
        d, a, traffic = _two_ctx(fake_clock)
        if name == "edge":
            demand = a._ctx_demand
            a._ctx_demand = lambda a=a, demand=demand: (lambda x: x if x > a.be.free_bytes()[FA] else 0)(demand())
        lent0 = len(a._fa_lent)
        n = (a.be.free_bytes()[FA] // PAGE + (lent0 - _adds(a)) // 2) * TPB
        _admit(d, a, toks(7700, n + 1), "head")
        c0 = dict(a.counters)
        for rnd in range(10, 16):
            traffic(rnd)
        runs[name] = (lent0, a.counters["lent_fa_blocks"] - c0.get("lent_fa_blocks", 0),
                      a.counters["claims_sent"] - c0.get("claims_sent", 0), a.counters["demand_reports"])
        d.check()
    lent0, pulled, claims, _ = runs["edge"]
    assert lent0 > 8 and pulled > lent0 and claims > 10, runs  # units back in, claimed out again, over and over
    lent0, pulled, claims, reports = runs["standing"]
    assert lent0 > 8 and pulled == 0 and claims == 0 and reports > 10, runs


def test_an_engine_counting_lent_pages_is_claimed_for_the_horizon_only(fake_clock):
    """A started prompt with a long rest and a head behind it: the engine's page budget would reserve both whole; an
    engine that counts the lent pages as available is claimed for what it allocates within the horizon (one chunk per
    pass), and the units stay. The earlier claim (the budget's) empties the pool."""
    sent = {}
    for engine in (False, True):
        d, r, g = _pooled(fake_clock, sets={"ctx_pool": True})
        _engine(d, r, engine)
        r.cfg.free_report_s = 0.0
        r.ctx_demand_s, r._pass_dt = 2.0, 0.5  # (four passes in the horizon)
        r.land_wall_horizon = False  # (passes over the pass interval: TRTLLM_ATRIUM_LAND_WALL_HORIZON off)
        lent0 = len(r._fa_lent)
        free = r.be.free_bytes()[FA] // PAGE
        long_tokens = toks(7800, (free - 8) * TPB + 1)
        lrid = _admit(d, r, long_tokens, "long")
        c = r.be.k.new_cache(np.asarray(long_tokens, np.int64), len(long_tokens) - 1)
        _chunk(r, lrid, c, long_tokens, r.chunk_tokens)
        _admit(d, r, toks(7900, 12 * TPB + 1), "head")
        rec = _claims(r)
        for _ in range(3):
            d.hub.tick()
            d.pump()
        sent[engine] = (rec[-1] if rec else 0.0, lent0, len(r._fa_lent))
        r.be.k.close(c)
        d.check()
    horizon = 4 * r.chunk_tokens * PAGE / TPB
    claim, lent0, lent = sent[True]
    assert claim == horizon and lent == lent0 > 8, sent
    claim, lent0, lent = sent[False]
    assert claim > 10 * horizon and lent < lent0, sent


def test_a_deficit_drops_offered_units_at_once_and_reports_them(fake_clock):
    """The engine could lack pages before a pass: the units the directory offered go on the executor thread, before
    any message; the directory learns it from the rank's report (local drop) and offers what is left."""
    d, r, g = _held(fake_clock)
    assert r.reclaim.units and len(r.reclaim.offered) > 8
    lent0, free0 = len(r._fa_lent), r.be.free_bytes()[FA] // PAGE
    r.exec_ctx_deficit(0, 6)
    freed = r.be.free_bytes()[FA] // PAGE - free0
    assert freed >= 6 and len(r._fa_lent) == lent0 - freed
    c = r.counters
    assert c["ctx_deficits"] == c["ctx_deficit_drops"] == 1 and c["ctx_deficit_drop_bytes"] == freed * PAGE
    assert c["ctx_deficit_short"] == 0
    drops0 = d.svc.counters["local_drop_blocks"]
    for _ in range(3):
        d.hub.tick()
        d.pump()
    assert d.svc.counters["local_drop_blocks"] - drops0 == freed
    d.check()
    assert "deficits 1 drops 1 " in r.stats_line()


def test_a_deficit_does_not_wait_for_the_pool_threads_hold_lock(fake_clock):
    """The pool thread holds the hold lock through whole message batches and jobs (on hardware a ctx deficit waited
    3.5-6.3 ms for it): lent pages are dropped under the reclaim lock alone, while another thread holds the hold
    lock."""
    d, r, g = _held(fake_clock)
    lent0 = len(r._fa_lent)
    with r._hold_lock:  # (the pool thread's, in the middle of a batch)
        t = threading.Thread(target=r.exec_ctx_deficit, args=(0, 6))  # (the executor)
        t.start()
        t.join(5.0)
        assert not t.is_alive(), "the deficit waited for the hold lock"
    assert lent0 - len(r._fa_lent) >= 6 and r.counters["ctx_deficit_short"] == 0
    for _ in range(3):
        d.hub.tick()
        d.pump()
    d.check()


def test_a_deficit_never_drops_a_unit_a_move_reads_nor_a_landed_prefix(fake_clock):
    """Pages a move of this rank reads (a demotion in flight) and pages a landing holds are never dropped: the
    deficit is short and claimed instead."""
    d, r, g = _held(fake_clock)
    hit = _admit(d, r, toks(900, 23), "hit")  # (a conversation of the pool: its prefix lands here)
    st = r._ctx[hit]
    assert st.rs is not None and st.state == "ready"
    held = [int(s) for s in st.rs.cache.fa]  # (the pages the landing holds for the request)
    r.reclaim.moving(-1, np.fromiter(r._fa_lent, np.int64))  # (every lent page is read by a move)
    lent0, free0 = len(r._fa_lent), r.be.free_bytes()[FA] // PAGE
    r.exec_ctx_deficit(0, 4 * (lent0 + free0))
    assert len(r._fa_lent) == lent0 and r.counters["ctx_deficit_short"] == 1
    assert r._claim_bytes > 0  # (what is missing is claimed)
    assert all(r.be.k.pages[(FA, s)].holders > 0 for s in held)
    r.reclaim.moved(-1)
    r.exec_ctx_deficit(0, 4)
    assert len(r._fa_lent) < lent0 and all(r.be.k.pages[(FA, s)].holders > 0 for s in held)


def test_a_big_miss_runs_on_pages_given_back_pass_by_pass(fake_clock):
    """A miss larger than the free pages next to the pool's units, with an engine that counts the lent pages: it
    starts (its budget counts the lent pages) and allocates chunk by chunk; with no FREE report in between, the pages
    each pass lacks come from the offered units, dropped on the executor thread."""
    d, r, g = _held(fake_clock)
    r.cfg.free_report_s = 1e9  # (from here no FREE report: only the deficits give pages back)
    r.reclaim.ctx_hold = False  # (the pool thread's drops ahead of the demand are another test's: here the executor's)
    lent0, free0 = len(r._fa_lent), r.be.free_bytes()[FA] // PAGE
    blocks = free0 + lent0 // 2
    tokens = toks(7700, blocks * TPB + 1)
    rid = _admit(d, r, tokens, "big")
    c = r.be.k.new_cache(np.asarray(tokens, np.int64), len(tokens) - 1)
    pos = 0
    while pos < blocks * TPB:
        end = min(blocks * TPB, pos + r.chunk_tokens)
        _pass_with_deficit(r, -(-end // TPB) - len(c.fa) + 1)
        _chunk(r, rid, c, tokens, end)
        pos = end
        d.pump()
    assert r.counters["ctx_deficit_drops"] > 0 and len(r._fa_lent) < lent0
    r.be.k.close(c)
    for _ in range(3):
        d.hub.tick()
        d.pump()
    d.check()


def test_the_pool_keeps_what_the_horizon_does_not_need(fake_clock):
    """A long prefill on a GPU whose pool the traffic elsewhere keeps filling, a head waiting behind it: claimed for
    the page budget's reserve, the pool stays empty for the whole prefill; claimed for the horizon, it holds units
    until the prefill needs their pages, and every chunk finds its pages."""
    means = {}
    for engine in (False, True):
        d, a, traffic = _two_ctx(fake_clock, engine)
        a.chunk_tokens = 24 * TPB
        lent0, free0 = len(a._fa_lent), a.be.free_bytes()[FA] // PAGE
        blocks = free0 + lent0 // 2
        tokens = toks(7800, blocks * TPB + 1)
        lrid = _admit(d, a, tokens, "long")
        c = a.be.k.new_cache(np.asarray(tokens, np.int64), len(tokens) - 1)
        _chunk(a, lrid, c, tokens, a.chunk_tokens)
        hrid = _admit(d, a, toks(7900, 6 * TPB + 1), "head")
        pos, lents = a.chunk_tokens, []
        for rnd in range(10, 28):
            traffic(rnd)
            lents.append(len(a._fa_lent))
            end = min(blocks * TPB, pos + a.chunk_tokens)
            if end > pos:
                if engine:
                    _pass_with_deficit(a, -(-end // TPB) - len(c.fa) + 1)
                _chunk(a, lrid, c, tokens, end)
                pos = end
            a.exec_ctx_pass({hrid: "page_refused"})
        assert pos == blocks * TPB
        means[engine] = sum(lents) / len(lents)
        a.be.k.close(c)
        d.check()
    assert means[False] == 0 and means[True] > 0.05 * 400, means


def _wait_landing(d, r, clock, rid, rounds=80):
    """Rounds of 1 s (the service's tick, every rank's pump) until request rid's landing ended or gave up."""
    st = r._ctx[rid]
    for _ in range(rounds):
        clock.advance(1.0)
        d.hub.tick()
        d.pump()
        if st.state not in ("new", "asked", "queued", "landing"):
            break
    return st


def _admit_misses(d, r, n, blocks):
    """n cold requests admitted here and not started: the landing budget counts their prompts as owed."""
    for j in range(n):
        d.rid += 1
        tokens = np.asarray(toks(4000 + j, blocks * TPB + 1), np.int64)
        r.exec_admit(d.rid, f"miss{j}", tokens, len(tokens), None, None, False)
    d.pump()


def _next_turn(d, r, conv, ref):
    d.rid += 1
    tokens = np.asarray(conv + toks(5000, 8), np.int64)
    d.remember(tokens)
    r.exec_admit(d.rid, ref, tokens, len(tokens), None, None, False)
    return d.rid


@pytest.mark.parametrize("arm", ["budget", "engine", "no_demand"])
def test_a_landing_waiting_behind_main_copies_held_here_is_claimed(fake_clock, arm):
    """No gen (the main copies stay on the ctx side: held here at rest, the oldest demoted to the host), the default
    watermarks. The next turn of the oldest conversation lands its prefix from the host behind three admitted misses:
    the landing budget wants its prefix, the misses' prompts, the slack and the margin free (148 pages) where 80 are,
    with 120 held here at rest. Its claim goes out with every FREE report and the directory demotes main copies until
    it fits, whichever page budget the engine has. Without it (no_demand: the reports of a ctx without copies, ctx pool
    or lent pages carried none) the directory saw free pages above its watermarks and made no room; the landing waited
    until it gave up (land_queue_s) and the request computed its prompt."""
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=1, gen="none", gpu_slots={FA: 200, WIN: 120},
                   clock=fake_clock)
    r = d.ctx(0)
    r.cfg.free_report_s = 0.0
    _engine(d, r, arm == "engine")
    convs = [toks(3000 + i, 30 * TPB + 1) for i in range(8)]
    for conv in convs:
        rid, ref, c, m = d.ctx_request(r, conv)
        d.ctx_free(r, rid, c)
        fake_clock.advance(1.0)
        d.hub.tick()
        d.pump()
    assert r._held_blocks == 120 and r.be.free_bytes()[FA] // PAGE == 80
    assert not (r.copies or r._fa_lent)
    if arm == "no_demand":
        r._ctx_demand = lambda: 0.0
    _admit_misses(d, r, 3, 25)
    c0 = dict(r.counters)
    st = _wait_landing(d, r, fake_clock, _next_turn(d, r, convs[0], "next"))
    n = {k: r.counters[k] - c0.get(k, 0) for k in ("ready_hit", "ready_miss", "landings_queue_timeout", "claims_sent")}
    if arm == "no_demand":
        assert st.state == "ready" and n["ready_miss"] == 1 and n["landings_queue_timeout"] == 1, n
        assert n["claims_sent"] == 0 and r._held_blocks == 120, n
    else:
        assert st.state == "ready" and n["ready_hit"] == 1 and n["landings_queue_timeout"] == 0, n
        assert n["claims_sent"] > 0 and r._held_blocks < 120, n
        assert r.counters["claim_unfit"] == 0
    d.check()


def test_a_landing_no_page_here_could_make_room_for_gives_up_and_computes(fake_clock):
    """No ctx pool, no copies, the main copies on the gen side: the ctx GPU holds snapshots (window pages) at rest and
    no FA page. A landing behind six admitted misses wants more FA pages free than the GPU has with every page atrium
    holds here given back: its claim is not sent (claim_unfit: demoting the snapshots frees no FA page), the FREE
    reports carry what the misses need, and the landing gives up after land_queue_s: the request computes its prompt
    (no hang)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, gpu_slots={FA: 200, WIN: 120}, clock=fake_clock)
    r, g = d.ctx(0), d.gen(0)
    r.cfg.free_report_s = 0.0
    r.land_queue_s = 5.0
    convs = [toks(3100 + i, 20 * TPB + 1) for i in range(4)]
    for conv in convs:
        rid, ref, c, m = d.ctx_request(r, conv, expect_gen=True)
        grid, gc = d.handoff(r, c, g, ref, conv)
        d.ctx_free(r, rid, c)
        d.gen_end(g, grid, gc)
        fake_clock.advance(1.0)
        d.hub.tick()
        d.pump()
    snaps = len(r._win_tags)
    assert snaps and not (r.copies or r._fa_lent or r._held_blocks)
    _admit_misses(d, r, 6, 25)
    c0 = dict(r.counters)
    rid = _next_turn(d, r, convs[0], "next")
    st = _wait_landing(d, r, fake_clock, rid)
    n = {k: r.counters[k] - c0.get(k, 0)
         for k in ("landings_queued", "ready_miss", "landings_queue_timeout", "claims_sent", "claim_unfit",
                   "demand_reports")}
    assert n["landings_queued"] == 1 and n["landings_queue_timeout"] == 1 and n["ready_miss"] == 1, n
    assert st.state == "ready" and not r.exec_pending([rid])
    assert n["claim_unfit"] > 0 and n["claims_sent"] == 0 and n["demand_reports"] > 0, n
    assert len(r._win_tags) == snaps  # (no snapshot demoted for it)
    d.check()


def _held(clock, **sets):
    """A pooled ctx rank whose engine counts the pool's pages, with an offer covering its pool units: ctx_hold, its
    targets taken as full and every unit as worth less than what a target would lose for it, so the hold offers them
    all (these tests are about what the rank does with an offer; the directory's choice of what ctx_hold offers is
    test_local_reclaim.py's)."""
    d, r, g = _pooled(clock, sets={"ctx_pool": True, "ctx_hold": True, **sets})
    core = d.svc.core
    core._choose_target = lambda st, nbytes, u: None
    core._hold_losses = lambda st, need: ()
    core._worth_less = lambda u, nbytes, losses: True
    _engine(d, r)
    r.cfg.free_report_s = 0.0
    for _ in range(3):
        clock.advance(0.5)
        d.hub.tick()
        d.pump()
    assert r.reclaim.units and r._fa_lent
    return d, r, g


def test_a_held_pool_drops_ahead_of_the_demand_a_slice_at_a_time(fake_clock):
    """ctx_hold: when the engine's free pages fall below the demand of its next passes, the pool thread drops offered
    units -- each manager call at most a release slice -- until the demand fits (with what the directory cuts with
    them); reported to the directory as local drops, no deficit left for the executor. Without a demand above the
    free pages nothing goes. (The directory's side -- a claim net of the offered bytes moves nothing -- is
    test_local_reclaim.py's ctx_hold test.)"""
    d, r, g = _held(fake_clock)
    r.reclaim.ctx_hold = True
    calls, inside = [], [False]
    rel, rnd = r.be.release_pages, r._ctx_hold_round
    r.be.release_pages = lambda tags: (inside[0] and calls.append(len(tags)), rel(tags))[1]

    def hold_round():
        inside[0] = True
        try:
            rnd()
        finally:
            inside[0] = False

    r._ctx_hold_round = hold_round
    lent0, free0 = len(r._fa_lent), r.be.free_bytes()[FA] // PAGE
    c0, s0 = dict(r.counters), dict(d.svc.counters)
    for _ in range(5):
        fake_clock.advance(0.05)
        d.pump()
    assert len(r._fa_lent) == lent0 and not calls  # (no demand above the free pages)
    assert r.counters["ctx_hold_rounds"] == c0.get("ctx_hold_rounds", 0)
    need = free0 + lent0 // 2
    r._ctx_demand = lambda count=True: float(need * PAGE)
    for _ in range(40):
        fake_clock.advance(0.05)
        d.hub.tick()
        d.pump()
        if r.be.free_bytes()[FA] // PAGE >= need:
            break
    for _ in range(3):  # (the directory hears of the drops)
        d.hub.tick()
        d.pump()
    held = r.counters["ctx_hold_drop_pages"] - c0.get("ctx_hold_drop_pages", 0)
    # (the free pages reach the demand: the pool thread's drops, and what the directory cuts with them)
    assert r.be.free_bytes()[FA] // PAGE >= need and held > 0 and len(r._fa_lent) <= lent0 - held
    assert calls and max(calls) <= r.cfg.release_slice and sum(calls) == held
    assert d.svc.counters["local_drop_blocks"] - s0.get("local_drop_blocks", 0) == held
    assert r.counters["ctx_deficits"] == c0.get("ctx_deficits", 0)  # (the executor found the room made)
    assert f" hold {r.counters['ctx_hold_rounds']} " in r.stats_line()
    d.check()


def test_a_ctx_hold_offer_goes_as_its_changes(fake_clock):
    """ctx_hold: the offer covers the whole pool, so the service sends what changed: nothing when nothing did, a
    unit's id when it went, its slots only when it is new; the rank's offer follows, and compacts its list once the
    units gone outnumber the live ones."""
    d, r, g = _pooled(fake_clock, sets={"ctx_pool": True, "ctx_hold": True})
    svc, core = d.svc, d.svc.core
    p = svc.parts[r.cfg.name]
    p.reclaim = True
    st = core.ls[p.loc]
    runs = [run for run in st.runs if any(c.loc is st and c.main and c.slots is not None for c in run.ext)]
    assert len(runs) >= 3
    pick = list(runs)

    def offer(loc, now=None, runs=False):
        return [("main", sorted((c for c in run.ext if c.loc is st and c.main), key=lambda c: c.a), run)
                for run in pick]

    core.offer = offer
    msgs = []

    def send():
        out = []
        svc._offer(p, 0.0, out)
        for _name, m in out:
            msgs.append(m["offer"])
            r.reclaim.on_offer(m["offer"])
        return out

    send()
    assert len(msgs) == 1 and len(msgs[0]["ids"]) == len(runs) and not msgs[0]["drop"]
    assert len(r.reclaim.unit_idx) == len(runs)
    assert send() == []  # (nothing changed)
    gone = pick.pop()
    send()
    assert msgs[-1]["drop"] == [2 * gone.rid] and msgs[-1]["ids"] == []
    assert 2 * gone.rid not in r.reclaim.unit_idx
    held = np.concatenate([u[1] for u in r.reclaim.units if u[1] is not None])
    assert len(r.reclaim.offered) == held.size
    for _ in range(100):  # (one unit leaving and coming back: the list compacts)
        pick.append(gone)
        send()
        gone = pick.pop()
        send()
    assert r.counters["offer_compactions"] >= 1 and len(r.reclaim.units) <= 2 * len(r.reclaim.unit_idx) + 64


def test_a_large_ctx_deficit_is_met_and_counted_apart(fake_clock):
    """A ctx deficit larger than the bound (TRTLLM_ATRIUM_CTX_DEFICIT_BIG_GIB) is still met in its call, and counted
    with its own latency (ctx_deficit_big; exec_ms reclaim_ctx_deficit_big): the pool thread was meant to have made
    that room."""
    d, r, g = _held(fake_clock)
    r.reclaim.ctx_big_pages = 2
    free0 = r.be.free_bytes()[FA] // PAGE
    r.exec_ctx_deficit(0, free0 + 4)
    assert r.be.free_bytes()[FA] // PAGE >= free0 + 4
    assert r.counters["ctx_deficit_big"] == 1 and r.exec_ms["reclaim_ctx_deficit_big"].n == 1
    r.exec_ctx_deficit(0, 1)
    assert r.counters["ctx_deficit_big"] == 1
    for _ in range(3):  # (the directory hears of the drops)
        d.hub.tick()
        d.pump()
    d.check()


def test_an_unfit_claim_counts_per_report_and_per_head(fake_clock):
    """A head whose claim this GPU could not free is left out of the report: counted once per report that leaves it
    out (claim_unfit) and once per request (claim_unfit_heads, its outcome claim_unfit_ready_<how>); ctx_hold's pool
    thread looks at the demand every land_poll_s without counting (it counted its looks: 16 times the reports)."""
    d, r, g = _held(fake_clock)
    big = _admit(d, r, toks(7600, 2000 * TPB + 1), "big")  # (a miss far larger than the GPU)
    st = r._ctx[big]
    c0 = dict(r.counters)
    assert r._ctx_head_claim([st], count=False) == 0.0
    assert r.counters["claim_unfit"] == c0.get("claim_unfit", 0) and not st.unfit
    for _ in range(2):
        assert r._ctx_head_claim([st]) == 0.0
    assert r.counters["claim_unfit"] - c0.get("claim_unfit", 0) == 2
    assert r.counters["claim_unfit_heads"] - c0.get("claim_unfit_heads", 0) == 1 and st.unfit
    r._set_ready(st, "miss")
    assert r.counters["claim_unfit_ready_miss"] == 1
    r.reclaim.ctx_hold = True
    looks, inside = [], [False]
    dem, rnd = r._ctx_demand, r._ctx_hold_round
    r._ctx_demand = lambda count=True: (inside[0] and looks.append(count), dem(count))[1]

    def hold_round():
        inside[0] = True
        try:
            rnd()
        finally:
            inside[0] = False

    r._ctx_hold_round = hold_round
    for _ in range(5):
        fake_clock.advance(0.05)
        d.pump()
    assert looks and not any(looks)  # (the pool thread's looks count nothing)
