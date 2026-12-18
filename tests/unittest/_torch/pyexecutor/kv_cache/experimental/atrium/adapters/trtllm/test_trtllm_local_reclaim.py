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
"""A generation rank frees what atrium holds the moment its engine lacks pages (localreclaim.LocalReclaim), against
the real directory service and core over the fake KV cache manager (tests/test_trtllm_flow.py's deployment, whose
check compares the directory's copies with the pages every rank holds, byte for byte).

- the pages come back on the executor thread, inside the engine's call; the directory forgets them afterwards
  (GEN_DONE "lost"), and every later request reads correct bytes;
- order: the release queue and secondary copies at once, main copies only after the grace period (or at once below
  the free floor), in the directory's drop order;
- the cap on pages held at rest is never exceeded once the rank has run a round and its pool thread the cap path
  (the cap is not urgent: the pool thread picks the units and queues their pages; the executor lets go of nothing
  for it, and of a deficit whole but of the free floor at most its per-round budget);
- races: a page that one of the rank's own moves is reading is never dropped; an order the directory made before it
  knew of a drop (a drop, a move from the page) is not applied once the engine reused the page for a new request.
"""

import collections

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P
from fake_kvcm import FA, PAGE_BYTES, TPB
from test_trtllm_flow import Deployment, toks

pytest.importorskip("msgpack")

PB = PAGE_BYTES[FA]


def _world(n_convs=4, sets=None, **kw):
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True, sets=sets, **kw)
    g = d.gen(0)
    convs = []
    for i in range(n_convs):
        conv = toks(700 + i, 41)
        rc = d.ctx(i % 2)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(g, grid, gc)
        convs.append(conv)
    _refresh(d, g)
    d.check()
    return d, g, convs


def _refresh(d, g):
    """The rank's next FREE report (every free_report_s): the directory answers with its offer."""
    g._t_free = 0.0
    d.pump()


def _free_pages(g):
    return g.be.free_bytes()[FA] // PB


def _cap_round(g, t):
    """An engine round, then the pool thread's cap path and the release queue drained (the pump's slices)."""
    g.exec_round(t)
    g.reclaim.pool_round(t)
    while g._to_release:
        g._release_some()


def _next_turns(d, g, convs, salt):
    """Every conversation goes on; landings verify every page they read (Deployment.ctx_request)."""
    for i, conv in enumerate(convs):
        conv = conv + toks(salt + i, 6)
        rc = d.ctx(i % 2)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(g, grid, gc)
        convs[i] = conv
    d.check()


def test_pages_come_back_inside_the_engines_call_and_the_directory_forgets_them():
    d, g, convs = _world(sets={"gen_offer": 25 * PB})
    rc = g.reclaim
    assert rc.on and rc.units and all(not sec for sec, _ in rc.units), "main tails offered"
    offered = {int(s) for _, sl in rc.units for s in sl.tolist()}
    rc.grace_s = 0.0
    free0, held0 = _free_pages(g), g._held_blocks
    g.exec_deficit(FA, 20)  # the engine lacks 20 pages for a generation-init
    assert _free_pages(g) >= free0 + 20, "freed on the spot, before any message"
    assert g._held_blocks <= held0 - 20 and g.counters["local_drop_main_blocks"] >= 20
    dropped = offered - {int(s) for s in g._slot_holds}
    assert dropped and set(rc.tomb) == dropped
    d.pump()  # GEN_DONE "lost" + the barrier
    assert not rc.tomb, "the barrier's answer cleared the tombstones"
    d.check()  # the directory tracks exactly what the rank holds
    core = d.svc.core
    for run in core.lru_runs:
        for c in run.ext:
            if c.loc.loc.id == g.loc:
                assert not ({int(s) for s in c.slots} & dropped), "a dropped page is still a copy"
    assert d.svc.counters["local_drops"] >= 1 and not d.svc.counters["gen_done_untracked"]
    _next_turns(d, g, convs, 900)  # every page read after the drops holds the right bytes


def test_secondary_copies_go_first_and_main_copies_after_the_grace():
    """A demotion to the gen's host leaves secondary copies on the gen GPU. They go at once; main copies wait for the
    grace period (the directory's claim may still demote them and keep the data)."""
    # (a gen below its low watermark demotes at-rest main copies to its host until its high one: some of them)
    d, g, convs = _world(n_convs=5, sets={"gen_offer": 12 * PB, "copies": True}, watermarks={"gen": (0.90, 0.92)})
    held = g._held_blocks
    for _ in range(3):
        d.hub.tick()
        _refresh(d, g)
    d.check()
    rc = g.reclaim
    nsec = sum(1 for sec, _ in rc.units if sec)
    assert nsec and not any(sec for sec, _ in rc.units[nsec:]), "secondary copies first in the offer"
    sec_blocks = sum(sl.size for sec, sl in rc.units if sec)
    rc.grace_s = 3600.0
    rc.deficit_t0 = 0.0
    g.exec_deficit(FA, sec_blocks + 50)
    assert g.counters["local_drop_secondary_blocks"] == sec_blocks
    assert g.counters["local_drop_main_blocks"] == 0, "main copies wait for the grace period"
    assert g.counters["local_short_deficit"] >= 1
    assert any(not sec and sl is not None for sec, sl in rc.units), "main copies still offered"
    rc.grace_s = 0.0
    g.exec_deficit(FA, 10 ** 6)
    assert g.counters["local_drop_main_blocks"] > 0
    d.pump()
    d.check()
    assert g._held_blocks < held
    _next_turns(d, g, convs, 1100)


def test_below_the_free_floor_main_copies_go_at_once():
    """The pad dummy and decode growth fail below the free floor: no grace there."""
    d, g, convs = _world(sets={"gen_offer": 40 * PB})
    rc = g.reclaim
    rc.grace_s = 3600.0
    rc.free_floor = _free_pages(g) + 15
    g.exec_round(1000.0)
    assert g.counters["local_drop_main_blocks"] >= 15 and _free_pages(g) >= rc.free_floor
    # the executor's wait for the hold lock and the reclaim itself are timed
    assert g.exec_ms["reclaim_lock"].summary()["n"] == 1 and g.exec_ms["reclaim_floor"].summary()["n"] == 1
    assert "reclaim lock " in g.stats_line()
    rc.free_floor = 0
    g.exec_round(1000.1)
    assert rc.wait_summary()["floor"][0] == 1
    d.pump()
    d.check()
    _next_turns(d, g, convs, 1300)


def _first_unit(rc):
    i = next(i for i, (sec, sl) in enumerate(rc.units) if sl is not None and not sec)
    return i, rc.units[i][1].tolist()


def test_a_unit_larger_than_the_lack_loses_only_its_last_pages():
    """A floor a page short drops drop_min_pages of the first offered unit's last pages, not the unit; the
    directory cuts the chain at the first of them (GEN_DONE "lost" covers that block range; snapshots beyond it go),
    the rest stays offered, and the next turn -- on the other ctx rank, resuming at the snapshot before the cut --
    reads it from the gen once the gen confirmed it (secure), with the right bytes."""
    d, g, convs = _world(n_convs=1, sets={"gen_offer": 200 * PB})
    _next_turns(d, g, convs, 5000)  # (a second turn: the chain on the gen has a snapshot before its end)
    _refresh(d, g)
    rc = g.reclaim
    core = d.svc.core
    i, first = _first_unit(rc)
    run = core.index[next(iter(core.index))] if len(core.lru_runs) == 1 else None
    qs = sorted(run.snap_q) if run is not None else []
    assert len(first) > 4 and len(qs) >= 2 and qs[-2] == len(first) - 1, (len(first), qs)
    rc.drop_min_pages = 1
    rc.free_floor = _free_pages(g) + 1
    g.exec_round(2000.0)
    assert g.counters["local_drop_main_blocks"] == 1 and g.counters["local_drop_partial"] == 1
    assert set(rc.tomb) == set(first[-1:]) and rc.units[i][1].tolist() == first[:-1]
    assert set(rc.offered) >= set(first[:-1]) and not set(rc.offered) & set(first[-1:])
    d.pump()
    assert not rc.tomb
    d.check()
    held = {int(s) for r in core.lru_runs for c in r.ext if c.loc.loc.id == g.loc and c.slots is not None
            for s in c.slots}
    assert set(first[:-1]) <= held and not held & set(first[-1:]), "cut at the first dropped block"
    assert sorted(run.snap_q) == qs[:-1], "the snapshot beyond the cut went, the one before it stays"
    asked, fails, hits = g.counters["unoffers"], d.svc.counters["secures_failed"], d.ctx(1).counters["ready_hit"]
    m = _turn_on(d, g, d.ctx(1), convs[0] + toks(5100, 6))
    assert m == qs[-2] and d.ctx(1).counters["ready_hit"] == hits + 1
    assert g.counters["unoffers"] == asked + 1 and d.svc.counters["secures_failed"] == fails, "read once confirmed"
    d.check()


def test_floor_drops_go_on_from_the_same_units_end():
    """Two floor events in a row take the same unit's last pages, then the pages before them; a lack larger than a
    unit takes it whole and goes on to the next one; every later read is right."""
    d, g, convs = _world(n_convs=4, sets={"gen_offer": 200 * PB})
    rc = g.reclaim
    i, first = _first_unit(rc)
    rc.drop_min_pages = 2
    for k, t in ((2, 3000.0), (4, 3000.1)):
        rc.free_floor = _free_pages(g) + 1
        g.exec_round(t)
        assert g.counters["local_drop_main_blocks"] == k and rc.units[i][1].tolist() == first[:-k]
    d.pump()
    d.check()
    rc.free_floor = _free_pages(g) + len(first)  # more than what is left of the unit: all of it, then the next one
    g.exec_round(3001.0)
    assert rc.units[i][1] is None and g.counters["local_drop_main_blocks"] >= len(first) + 2
    assert g.counters["local_drop_partial"] == 3  # (the rest of the unit whole, then the next unit's last pages)
    d.pump()
    d.check()
    _next_turns(d, g, convs, 5200)


@pytest.mark.parametrize("seed", range(6))
def test_the_cap_on_pages_held_at_rest_holds_after_every_round(seed):
    """(1 - low) x pool - reserve pages at most at rest, the reserve being the engine's (pad dummies + a worst-case
    generation-init; the connector sets it): the rank enforces it with its offered units (cap grace 0 here). (The
    directory has no reserve of its own here, so it does not demote ahead: the rank alone keeps the cap.)"""
    rng = np.random.default_rng(seed)
    reserve = int(rng.integers(250, 330))
    d, g, convs = _world(n_convs=2, sets={"gen_offer": 400 * PB})
    rc = g.reclaim
    rc.grace_s = rc.cap_grace_s = 0.0
    rc.engine_reserve_pages = reserve
    cap = rc.cap_pages()
    assert cap == int((1 - rc.low) * 400) - reserve
    t = 1000.0
    for i in range(16):
        conv = toks(int(rng.integers(1e6)), int(rng.integers(20, 60)))
        rc_ = d.ctx(i % 2)
        rid, ref, c, m = d.ctx_request(rc_, conv, expect_gen=True)
        grid, gc = d.handoff(rc_, c, g, ref, conv)
        d.ctx_free(rc_, rid, c)
        d.gen_end(g, grid, gc)
        _refresh(d, g)
        t += 1.0
        _cap_round(g, t)
        assert g._held_blocks <= cap or not any(sl is not None for _, sl in rc.units), (i, g._held_blocks, cap)
        d.pump()
        d.check()
    assert g.counters["over_cap"] >= 1


def test_a_page_the_ranks_own_move_reads_is_never_dropped():
    """The directory demotes an offered unit (the rank copies it to its host, events take a few polls): a local
    reclaim during the copy leaves that unit alone."""
    d, g, convs = _world(n_convs=5, sets={"gen_offer": 200 * PB}, delay=4, watermarks={"gen": (0.0, 0.0)})
    rc = g.reclaim
    g._send_free(shortfall=g.be.free_bytes()[FA] + 5 * PB)  # a claim: the directory demotes one unit
    g.pump(0)  # the rank starts the copies
    assert g._moves and rc.move_src
    moving = set(rc.move_src)
    rc.grace_s = 0.0
    g.exec_deficit(FA, 10 ** 6)  # everything offered that may go
    assert moving <= {int(s) for s in g._slot_holds}, "the pages being copied are still held"
    assert g.counters["local_drop_main_blocks"] > 0
    d.pump()
    d.hub.tick()
    d.pump()
    d.check()
    _next_turns(d, g, convs, 1500)


def test_orders_made_before_the_directory_knew_of_a_drop_do_not_touch_a_reused_page():
    """The rank drops offered pages while messages about them are on their way: a demotion, a drop, the previous
    offer (the directory made them before it learned of the drops). The engine gives the pages to a new request at
    once; that request even ends and becomes a hold before the rank reads those messages (its pool thread was
    slow). The stale offer must not make the new hold's pages droppable (the directory would not know they went),
    the stale drop must not let them go, the stale move is refused. Afterwards the directory and the engine agree byte
    for byte and every later request reads correct bytes."""
    from fake_kvcm import POOLS, WIN

    d, g, convs = _world(n_convs=5, sets={"gen_offer": 200 * PB})
    rc = g.reclaim
    conv = toks(4242, 41)  # the new request's prefill (on a ctx) is done
    rcx = d.ctx(0)
    rid, ref, c, m = d.ctx_request(rcx, conv, expect_gen=True)
    victim = rc.units[-1][1].tolist()  # (dropped last: the fake allocator hands out the last freed page first)
    old_offer = {"t": P.ORDERS, "offer": {"secondary": 0, "lens": P.pack([len(victim)]), "slots": P.pack(victim)}}
    g._send_free(shortfall=g.be.free_bytes()[FA] + 60 * PB)  # the directory orders demotions, drops a unit, offers
    stale = list(g.ch.inbox) + [P.decode(P.encode(m)) for m in (
        {"t": P.ORDERS, "drops": [{"kind": "fa", "slots": P.pack(victim)}]}, old_offer)]
    g.ch.inbox.clear()
    assert any(m.get("moves") for m in stale)
    rc.grace_s = 0.0
    g.exec_deficit(FA, 10 ** 6)  # the engine needs everything offered, now
    assert set(victim) <= set(rc.tomb)
    # the new request lands on the gen in the freed pages; its claim goes out; it decodes and ends
    kv = g.be.k
    gc = kv.new_cache(np.asarray(conv, np.int64), None)
    kv.grow(gc, -(-len(conv) // TPB), history=len(conv))
    for j in range(len(gc.fa)):
        for lg, a, b in ((FA, c.fa, gc.fa), (WIN, c.win, gc.win)):
            if b[j] >= 0:
                for p in range(POOLS[lg]):
                    d.world.mem[("gpu", kv.name)][lg][p][b[j]] = d.world.mem[("gpu", rcx.be.k.name)][lg][p][a[j]]
    reused = set(victim) & set(gc.fa)
    assert reused, "the new request got dropped pages"
    d.rid += 1
    grid = d.rid
    g.exec_received(grid, ref, gc, len(conv), np.asarray(conv, np.int64), None)
    g.pump(0)  # its jobs: the lost report + barrier, then the claim (the answers wait in the inbox)
    later = list(g.ch.inbox)
    g.ch.inbox.clear()
    kv.grow(gc, len(gc.fa) + 2)
    assert g.exec_adopt(grid, gc)
    gc.detached = True
    g.pump(0)  # the adoption job: the new request is a hold now
    assert reused <= {int(s) for s in g._slot_holds}
    later += list(g.ch.inbox)
    g.ch.inbox.clear()
    g.ch.inbox.extend(stale + later)  # in the order the service sent them
    g.pump(0)
    assert not reused & set(rc.offered), "the stale offer does not offer the new hold's pages"
    assert reused <= {int(s) for s in g._slot_holds}, "the stale drop does not let them go"
    assert g.counters["drop_fa_tombstone"] >= 1 and g.counters["offer_units_skipped"] >= 1
    assert not rc.tomb, "the barrier's answer came after them"
    d.pump()
    d.ctx_free(rcx, rid, c)
    _refresh(d, g)
    g.exec_deficit(FA, 10 ** 6)  # whatever is offered now is the directory's current offer: it knows those drops
    d.pump()
    d.check()
    _next_turns(d, g, convs + [conv], 1700)


def _ctx_request(d, rank, tokens, between=None, expect_gen=True):
    """Deployment.ctx_request, with ``between()`` run after the ctx rank sent its lookup and before anybody else
    reads a message (the directory's question to the gen is then on its way)."""
    d.rid += 1
    rid, ref = d.rid, f"r{d.rid}"
    tokens = np.asarray(tokens, np.int64)
    d.remember(tokens)
    rank.exec_admit(rid, ref, tokens, len(tokens), None, None, expect_gen)
    rank.pump(0)
    if between is not None:
        between()
    for _ in range(100):
        if not rank.exec_pending([rid]):
            break
        d.pump(5)
    kv = rank.be.k
    c = kv.new_cache(tokens, len(tokens) - 1)
    m = len(c.fa)
    d.verify_cache(kv, c, tokens, m)
    pos = m * TPB
    while pos < len(tokens):
        end = min(len(tokens), pos + 12)
        kv.grow(c, -(-end // TPB))
        kv.write_pattern(c, pos // TPB, -(-end // TPB))
        rank.exec_chunk(rid, c, end, end == len(tokens))
        kv.commit(c, end)
        pos = end
    rank.exec_prefill_end(rid, c)
    d.pump()
    return rid, ref, c, m


def _turn_on(d, g, rc, conv, between=None):
    rid, ref, c, m = _ctx_request(d, rc, conv, between)
    grid, gc = d.handoff(rc, c, g, ref, conv)
    d.ctx_free(rc, rid, c)
    d.gen_end(g, grid, gc)
    return m


def test_a_read_of_an_offered_unit_waits_for_the_gens_confirmation():
    """The next turn of a conversation whose prompt the gen offered: the directory asks the gen first (unoffer), the
    gen confirms, the plan reads the gen's pages (a hit) and the landing's bytes are right; the unit is out of the
    offer."""
    d, g, convs = _world(sets={"gen_offer": 200 * PB})
    rc = g.reclaim
    offered0 = set(rc.offered)
    conv = convs[0] + toks(4400, 6)
    hits = d.ctx(0).counters["ready_hit"]
    _turn_on(d, g, d.ctx(0), conv)
    assert d.ctx(0).counters["ready_hit"] == hits + 1, "a hit: read from the gen's pages"
    assert d.svc.counters["secures_sent"] >= 1 and g.counters["unoffers"] >= 1
    assert not d.svc.counters["secures_failed"]
    assert offered0 - set(rc.offered), "the unit read left the offer"
    d.check()


def test_a_read_racing_a_local_drop_fails_cleanly():
    """The gen drops its offered units while the directory's question about one of them is on its way: the gen
    answers no (a tombstone), the plan becomes a miss, the request computes its prompt, every byte is right."""
    d, g, convs = _world(sets={"gen_offer": 200 * PB})
    rc = g.reclaim
    rc.grace_s = 0.0
    conv = convs[0] + toks(4500, 6)
    asked = []

    def drop_now():
        asked.extend(m for m in g.ch.inbox if m.get("unoffer"))
        g.exec_deficit(FA, 10 ** 6)

    misses = d.ctx(0).counters["ready_miss"]
    _turn_on(d, g, d.ctx(0), conv, between=drop_now)
    assert asked, "the question was on its way when the gen dropped"
    assert g.counters["unoffers_dropped"] >= 1 and d.svc.counters["secures_failed"] >= 1
    assert d.ctx(0).counters["ready_miss"] == misses + 1, "the plan is a miss: the request computes"
    d.check()
    _next_turns(d, g, convs, 4600)


def test_a_read_racing_a_partial_drop_fails_cleanly():
    """The gen drops only the last page of the unit a read is about to ask for (a floor one page short): the gen
    answers no (that page is a tombstone), the plan becomes a miss, the request computes; the rest of the unit stays
    with the directory until its report, and every byte is right."""
    d, g, convs = _world(sets={"gen_offer": 200 * PB})
    rc = g.reclaim
    rc.drop_min_pages = 1
    conv = convs[0] + toks(4700, 6)
    asked = []

    def drop_now():
        asked.extend(m for m in g.ch.inbox if m.get("unoffer"))
        rc.free_floor = _free_pages(g) + 1
        g.exec_round(4000.0)
        rc.free_floor = 0

    misses = d.ctx(0).counters["ready_miss"]
    _turn_on(d, g, d.ctx(0), conv, between=drop_now)
    assert asked and g.counters["local_drop_partial"] == 1 and g.counters["local_drop_main_blocks"] == 1
    assert g.counters["unoffers_dropped"] >= 1 and d.svc.counters["secures_failed"] >= 1
    assert d.ctx(0).counters["ready_miss"] == misses + 1
    d.check()
    _next_turns(d, g, convs, 4800)


def test_above_the_cap_main_copies_wait_for_the_cap_grace():
    """Above the cap the engine does not lack pages yet: main copies go only after cap_grace_s (the directory's
    demotions keep the data); below the free floor nothing waits."""
    d, g, convs = _world(n_convs=6, sets={"gen_offer": 400 * PB})
    rc = g.reclaim
    rc.engine_reserve_pages = int((1 - rc.low) * 400) - 10  # (a cap of 10 pages: far exceeded)
    rc.cap_grace_s = 5.0
    _cap_round(g, 2000.0)
    assert g.counters["over_cap"] == 1 and not g.counters["local_drop_main_blocks"]
    _cap_round(g, 2004.9)
    assert not g.counters["local_drop_main_blocks"]
    _cap_round(g, 2005.1)
    assert g.counters["local_drop_main_blocks"] > 0 and g._held_blocks <= rc.cap_pages() + 40
    d.pump()
    d.check()


def test_above_the_cap_main_copies_stay_by_default():
    """By default the cap path never drops a main copy: secondary copies at once, main copies are left to the
    directory's demotions however long it lasts; the deficit and floor paths still drop them when the engine lacks
    pages."""
    d, g, convs = _world(n_convs=6, sets={"gen_offer": 400 * PB})
    rc = g.reclaim
    assert rc.cap_grace_s == float("inf")
    rc.engine_reserve_pages = int((1 - rc.low) * 400) - 10  # (a cap of 10 pages: far exceeded)
    for t in (3000.0, 3005.1, 3600.0):
        _cap_round(g, t)
    assert g.counters["over_cap"] == 1 and not g.counters["local_drop_main_blocks"]
    assert g._held_blocks > rc.cap_pages()
    rc.free_floor = _free_pages(g) + 5  # the engine is short of pages now: the floor path drops at once
    g.exec_round(3600.1)
    assert g.counters["local_drop_main_blocks"] > 0 and g.counters["local_drops_floor"] >= 1
    d.pump()
    d.check()


def test_a_move_queued_in_the_copy_pacer_keeps_its_pages_until_the_job_ends():
    """A demotion's copy waits in the copy pacer's queue (KvcmBackend.copy_out; here a job that completes only
    after many polls): its source pages stay out of every local reclaim until the job ends, then the move's DONE
    lets them go, and every later read sees correct bytes."""
    d, g, convs = _world(n_convs=5, sets={"gen_offer": 200 * PB}, delay=1, watermarks={"gen": (0.0, 0.0)})
    rc = g.reclaim
    g.be.delay = 50  # (a backed-up pacer: the jobs made from now on complete after 50 polls)
    g._send_free(shortfall=g.be.free_bytes()[FA] + 5 * PB)  # a claim: the directory demotes one unit
    g.pump(0)
    jobs = [j for j in g.be.paced_jobs if j.left > 0]
    assert jobs and rc.move_src, "the demotion went to the copy pacer and is in flight"
    moving = set(rc.move_src)
    rc.grace_s = 0.0
    for _ in range(5):  # the engine keeps lacking pages while the job waits
        g.exec_deficit(FA, 10 ** 6)
        g.pump(0)
    assert moving <= {int(s) for s in g._slot_holds}, "pages a queued paced copy reads are never dropped"
    assert all(j.left > 0 for j in jobs) and set(rc.move_src) == moving
    g.be.delay = 1
    for j in jobs:
        j.left = 0  # the pacer catches up
    d.pump()
    assert not rc.move_src, "the move's DONE released its pages from the guard"
    d.hub.tick()
    d.pump()
    d.check()
    _next_turns(d, g, convs, 1700)


def test_a_failed_paced_demotion_keeps_the_gen_copy_and_frees_the_guard():
    """A copy pacer job that fails reports its demotion not done: the gen copy stays the main one, its pages
    leave the move guard (local reclaim may take them again), and the directory stays consistent."""
    d, g, convs = _world(n_convs=5, sets={"gen_offer": 200 * PB}, delay=1, watermarks={"gen": (0.0, 0.0)})
    g.be.fail_paced = "RuntimeError('native paced copy: CUresult 700')"
    g._send_free(shortfall=g.be.free_bytes()[FA] + 5 * PB)
    d.pump()
    assert g.counters["paced_copy_failed"] >= 1
    assert not g.reclaim.move_src
    g.be.fail_paced = None
    d.hub.tick()
    d.pump()
    d.check()
    _next_turns(d, g, convs, 1800)


def _bookkeeping_consistent(g):
    """The array-backed maps agree with the holds and the offer: every kept ordinal of every hold is an entry at
    its slot and nothing else is; every offered slot belongs to its unit and is held; no tombstone is offered or
    held."""
    rc = g.reclaim
    want = collections.defaultdict(list)
    for h in g._holds.values():
        for i in np.flatnonzero(h.kept).tolist():
            want[int(h.fa[i])].append((h.hid, i))
    assert set(g._slot_holds) == set(want)
    for s, ents in want.items():
        assert sorted(g._slot_holds.entries(s)) == sorted(ents)
    in_units = 0
    for i, (_, sl) in enumerate(rc.units):
        if sl is not None:
            v = rc.offered.values(sl)
            assert set(v.tolist()) <= {i, -1}, "an offered slot belongs to its unit (forgotten ones are not offered)"
            assert g._slot_holds.held(sl[v == i]).all(), "an offered slot is held"
            in_units += int(np.count_nonzero(v == i))
    assert len(rc.offered) == in_units, "nothing is offered outside the offer's units"
    tombs = np.asarray(list(rc.tomb), np.int64)
    if tombs.size:
        assert not rc.offered.has(tombs).any()


def test_partial_drops_keep_the_array_bookkeeping_consistent():
    """Floor drops that take only a unit's last pages, round after round, then a barrier, a stale offer
    and the next turns: the slot -> hold arrays, the offer and the tombstones stay consistent with the holds (each
    step), the dropped tail pages are tombstones until the barrier's answer, and the rest of each unit stays offered
    as that unit."""
    d, g, convs = _world(n_convs=4, sets={"gen_offer": 400 * PB})
    rc = g.reclaim
    rc.grace_s = 3600.0
    rc.drop_min_pages = 3
    _bookkeeping_consistent(g)
    first = next(i for i, (_, sl) in enumerate(rc.units) if sl is not None)
    unit0 = rc.units[first][1].copy()
    assert unit0.size > 6
    t = 1000.0
    for rnd in range(3):  # a floor a page short, three rounds: three cuts of the unit's tail
        rc.free_floor = _free_pages(g) + 1
        g.exec_round(t)
        t += 0.01
        _bookkeeping_consistent(g)
    cut = unit0[unit0.size - 9:]
    rest = unit0[: unit0.size - 9]
    assert set(cut.tolist()) <= set(rc.tomb), "the cut tail pages are tombstones"
    assert not g._slot_holds.held(cut).any() and not rc.offered.has(cut).any()
    assert rc.units[first][1].tolist() == rest.tolist() and (rc.offered.values(rest) == first).all()
    assert g.counters["local_drop_partial"] == 3
    rc.free_floor = 0
    g.exec_round(t)
    d.pump()  # the lost report and the barrier's answer
    _bookkeeping_consistent(g)
    assert not set(cut.tolist()) & set(rc.tomb), "the barrier's answer cleared the tombstones"
    d.check()
    _next_turns(d, g, convs, 1700)
    _bookkeeping_consistent(g)


def _slow_manager(g, us_per_page):
    """The manager's page release costs ``us_per_page`` (busy wait); records each call's pages and thread."""
    import threading
    import time as _t

    calls = []
    real = g.be.hold_release

    def hold_release(h, a, b):
        t_end = _t.perf_counter() + (b - a) * us_per_page * 1e-6
        while _t.perf_counter() < t_end:
            pass
        calls.append((b - a, threading.current_thread().name))
        real(h, a, b)

    g.be.hold_release = hold_release
    return calls


def test_the_cap_path_lets_go_of_nothing_on_the_executor():
    """Above the cap the engine round only flags it: the pool thread picks the units at once (they leave the offer,
    the directory hears of them) and the pump lets go of their pages release_slice at a time, so no manager call of
    the cap path holds the manager's lock for more than a slice; then the cap holds and every later read is right."""
    d, g, convs = _world(n_convs=6, sets={"gen_offer": 400 * PB})
    rc = g.reclaim
    rc.cap_grace_s = 0.0
    rc.engine_reserve_pages = int((1 - rc.low) * 400) - 10  # (a cap of 10 pages: far exceeded)
    g.cfg.release_slice = 3
    calls = _slow_manager(g, 0.0)
    held = g._held_blocks
    g.exec_round(5000.0)
    assert rc.cap_due and not calls and g._held_blocks == held, "the executor let go of nothing"
    queued = rc.pool_round(5000.0)
    assert queued >= held - rc.cap_pages() and g._queued_release_pages() == queued and not calls
    assert g._held_blocks == held, "queued pages count as held until released"
    assert rc.pool_round(5000.1) == 0, "pages already queued count as gone"
    while g._to_release:
        g._release_some()
    assert calls and max(n for n, _ in calls) <= 3, "the pump's slices"
    assert g._held_blocks <= rc.cap_pages()
    rc.pool_round(5000.2)
    assert not rc.cap_due
    d.pump()
    d.check()
    _next_turns(d, g, convs, 6100)


def test_an_executor_reclaim_is_bounded_and_a_deficit_is_met_whole():
    """With the manager at 200 us a page (slow on purpose): an engine round far above the cap costs no release at
    all; a free floor short of more than the per-round budget lets go of about the budget a round (the rest the next
    rounds), so one round's reclaim stays near budget x page cost; a deficit larger than the budget is met in the same
    call (the generation-init it is for allocates next)."""
    import time as _t

    d, g, convs = _world(n_convs=6, sets={"gen_offer": 400 * PB})
    rc = g.reclaim
    rc.grace_s = rc.cap_grace_s = 0.0
    rc.drop_min_pages = 2
    rc.exec_budget = 8
    calls = _slow_manager(g, 200.0)
    rc.engine_reserve_pages = int((1 - rc.low) * 400) - 10
    t0 = _t.perf_counter()
    g.exec_round(7000.0)
    assert (_t.perf_counter() - t0) < 0.02 and not calls, "above the cap: nothing let go on the executor"
    rc.engine_reserve_pages = 0
    rc.cap_due = False
    free = _free_pages(g)
    rc.free_floor = free + 40  # 40 pages short: five rounds of 8
    for k in range(1, 6):
        t0 = _t.perf_counter()
        g.exec_round(7000.0 + k)
        dt = _t.perf_counter() - t0
        assert sum(n for n, _ in calls) <= 8 * k, "the per-round budget"
        assert dt < 8 * 200e-6 * 3 + 0.02, dt
    assert _free_pages(g) >= rc.free_floor and g.counters["exec_budget_floor"] >= 1
    d.pump()
    d.check()
    _next_turns(d, g, convs, 7100)
    d, g, convs = _world(n_convs=6, sets={"gen_offer": 400 * PB})
    rc = g.reclaim
    rc.grace_s = 0.0
    rc.drop_min_pages = 2
    rc.exec_budget = 8
    calls = _slow_manager(g, 200.0)
    free = _free_pages(g)
    assert g._held_blocks >= 30
    g.exec_deficit(FA, 30)  # more than the budget: met whole, in this call
    assert _free_pages(g) >= free + 30 and sum(n for n, _ in calls) >= 30
    d.pump()
    d.check()
    _next_turns(d, g, convs, 7200)
