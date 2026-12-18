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
"""A ctx rank never holds and waits (without these rules whole ctx servers froze for ten minutes).

The freeze: the sweep abandoned a request 600 s after its admission while its 500k-token prefill still ran, so the
landing budget stopped counting the rest of its prompt and let five landings fill the GPU behind it: the prefill could
not allocate its next chunk, the landed requests could not start (the pool above the engine's resume floor), and nothing
moved until the sweep abandoned the landed ones too, 600 s later.

- the sweep abandons only requests that never started and that the engine stopped listing for abandon_s;
- a rank whose landed, unstarted requests hold the pages its engine needs for one chunk, with no chunk run for
  ctx_wedge_s, closes the newest landings' receive caches -- as many as one chunk needs -- and those requests compute
  their prompts (both budgets count them whole; they do not land again);
- a landing starts only while the window pool keeps room above the engine's resume floor for the window pages its
  request holds when it starts, and a request whose landed prefix the engine gave back lands again only after a
  backoff (one request landed its prefix every half second for 25 minutes: the landing took the window pool above the
  floor, the engine could not start the request, gave the prefix back and admitted the request again).

Every scenario runs on the fake_clock fixture (conftest.py): the rank agents' FREE reports, the landing queue's
ageing, the sweep and the breaker read a clock that moves only when the test says so, and a helper waits for each
admission's plan and landing explicitly -- the outcome does not depend on how loaded the machine is.
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from fake_kvcm import FA, PAGE_BYTES, TPB, WIN  # noqa: E402
from test_trtllm_flow import Deployment, _turn, toks  # noqa: E402


def _admit(d, r, tokens, ref):
    """Request `ref` admitted on rank r; returns once its lookup was answered and its landing, if any, ended (an
    answer the service deferred -- its source still moving -- is retried by the service's tick)."""
    d.rid += 1
    tokens = np.asarray(tokens, np.int64)
    d.remember(tokens)
    r.exec_admit(d.rid, ref, tokens, len(tokens), None, None, True)
    st = r._ctx[d.rid]
    for _ in range(50):
        d.pump()
        if st.state not in ("new", "asked", "queued", "landing"):
            break
        d.hub.tick()
    assert st.state == "ready", (ref, st.state)
    return d.rid


def _chunk(r, rid, c, tokens, end, last=False):
    """The engine runs one context chunk of request rid ending at token `end` (its pages first)."""
    kv = r.be.k
    pos = c.committed * TPB if c.committed else 0
    kv.grow(c, -(-end // TPB))
    kv.write_pattern(c, pos // TPB, -(-end // TPB))
    r.exec_chunk(rid, c, end, last)
    kv.commit(c, end)


def _start_cold(d, r, tokens, ref, upto):
    """A cold request admitted, its plan a miss, its prefill run up to token `upto`."""
    rid = _admit(d, r, tokens, ref)
    assert r._ctx[rid].state == "ready" and not r.exec_pending([rid])
    c = r.be.k.new_cache(np.asarray(tokens, np.int64), len(tokens) - 1)
    assert len(c.fa) == 0
    pos = 0
    while pos < upto:
        pos = min(upto, pos + r.chunk_tokens)
        _chunk(r, rid, c, tokens, pos)
    return rid, c


def test_a_long_prefill_is_never_swept_and_its_rest_stays_owed(fake_clock):
    """A prefill that runs for 1,600 s after its admission (prefills of 500-1,660 s were seen) keeps its place in the
    landing budget: the sweep never abandons a started request, and the budget counts the rest of its prompt."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 160, WIN: 120}, clock=fake_clock)
    r = d.ctx(1)
    tokens = toks(25001, 60 * TPB + 1)
    rid, c = _start_cold(d, r, tokens, "long", 30 * TPB)
    st = r._ctx[rid]
    assert st.started and st.pos_done == 30 * TPB
    rest = (len(tokens) - 30 * TPB) * PAGE_BYTES[FA] / TPB
    assert r._owed(st) == rest and r._land_state()["owed"] >= rest
    now = fake_clock()
    st.t0 -= 1600.0  # admitted 1,600 s ago ...
    st.seen_t -= 1600.0  # ... and not even listed since (a started request is never abandoned)
    r._sweep(now)
    d.pump()
    assert r._ctx.get(rid) is st and r.counters["abandoned"] == 0
    assert r._owed(st) == rest and r._land_state()["owed"] >= rest
    pos = 30 * TPB
    while pos < len(tokens):
        pos = min(len(tokens), pos + r.chunk_tokens)
        _chunk(r, rid, c, tokens, pos, last=pos == len(tokens))
    r.exec_prefill_end(rid, c)
    d.pump()
    d.ctx_free(r, rid, c)
    d.check()


def test_the_sweep_abandons_only_what_the_engine_stopped_listing(fake_clock):
    """A request that waits unscheduled is kept as long as the engine lists it among its active requests (exec_seen,
    every scheduler pass); one the engine no longer lists for abandon_s (cancelled without a free) is abandoned."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 160, WIN: 120}, clock=fake_clock)
    r = d.ctx(1)
    rid = _admit(d, r, toks(25002, 20 * TPB + 1), "waits")
    st = r._ctx[rid]
    assert st.state == "ready" and not st.started
    st.t0 -= 1600.0  # waiting for 1,600 s ...
    r.exec_seen([rid])  # ... the engine still lists it
    r._sweep(fake_clock())
    d.pump()
    assert r._ctx.get(rid) is st and r.counters["abandoned"] == 0
    assert r._owed(st) == st.prompt_len * PAGE_BYTES[FA] / TPB
    st.seen_t -= r.cfg.abandon_s + 1.0  # the engine stopped listing it
    r._sweep(fake_clock())
    d.pump()
    assert rid not in r._ctx and r.counters["abandoned"] == 1
    d.check()


def _wedged(clock, chunk_blocks=3, long_blocks=135):
    """The frozen state on rank r (ctx 1): three landed, unstarted requests (10 blocks each) and a long prefill the
    landing budget does not count (the old sweep had forgotten it), which took every page it could: the pool has
    no room for its next chunk, nor for any landed request's prefill. Returns (d, r, g, landed [(rid, tokens)],
    the long request (rid, cache, tokens, position))."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 160, WIN: 120}, clock=clock)
    r0, r, g = d.ctx(0), d.ctx(1), d.gen(0)
    r.chunk_tokens = chunk_blocks * TPB
    convs = [toks(25100 + i, 41) for i in range(3)]
    for conv in convs:
        _turn(d, r0, g, conv)
    long_tokens = toks(25199, long_blocks * TPB + 1)
    lrid, lc = _start_cold(d, r, long_tokens, "long", 30 * TPB)
    lst = r._ctx.pop(lrid)
    r._ctx_by_ref.pop(lst.ref)
    landed = []
    for i, conv in enumerate(convs):
        conv = conv + toks(25110 + i, 9)
        landed.append((_admit(d, r, conv, f"n{i}"), np.asarray(conv, np.int64)))
        clock.advance(0.01)  # (the landings end one after the other: "newest" is well defined)
    assert all(r._ctx[rid].state == "ready" and r._ctx[rid].rs is not None for rid, _ in landed)
    page = PAGE_BYTES[FA]
    pos = 30 * TPB
    while r.be.room_bytes()[FA] >= r._chunk_bytes():  # the long prefill takes chunks while it can ...
        pos = min(len(long_tokens), pos + r.chunk_tokens)
        _chunk(r, lrid, lc, long_tokens, pos)
    r.be.k.grow(lc, len(lc.fa) + r.be.room_bytes()[FA] // page)  # ... and the pages of the one it could not finish
    assert r.be.room_bytes()[FA] == 0 and pos < len(long_tokens)
    return d, r, g, landed, (lrid, lc, long_tokens, pos)


def _compute(d, r, g, rid, tokens, ref):
    """The engine starts request rid (its landed prefix, or what its cache matches in the tree), checks the bytes it
    reads, prefills, hands off and frees it."""
    assert not r.exec_pending([rid])
    kv = r.be.k
    c = kv.new_cache(tokens, len(tokens) - 1)
    d.verify_cache(kv, c, tokens, len(c.fa))
    pos = len(c.fa) * TPB
    while pos < len(tokens):
        pos = min(len(tokens), pos + r.chunk_tokens)
        _chunk(r, rid, c, tokens, pos, last=pos == len(tokens))
    r.exec_prefill_end(rid, c)
    d.pump()
    grid, gc = d.handoff(r, c, g, ref, tokens)
    d.ctx_free(r, rid, c)
    d.gen_end(g, grid, gc)


def test_hold_and_wait_is_broken_within_the_wedge_time(fake_clock):
    """The freeze, reproduced: nothing can run (the long prefill needs a chunk's pages, the landed requests hold
    them and cannot start). Before ctx_wedge_s without a chunk the breaker does nothing; then the newest landing
    gives up its receive cache -- one, as one chunk needs -- and computes its prompt: the long prefill runs again
    (the recovery is measured), the request does not land again and both budgets count its whole prompt; every page
    read afterwards holds its own tokens."""
    d, r, g, landed, (lrid, lc, long_tokens, pos) = _wedged(fake_clock)
    rids = [rid for rid, _ in landed]
    assert not r.exec_pending(rids) and r.counters["ctx_wedge_breaks"] == 0  # (chunks ran just now)
    r._t_ctx_chunk = fake_clock() - r.ctx_wedge_s - 1.0  # no context chunk since
    held = r.exec_pending(rids)
    newest = rids[-1]
    assert held == {newest} and r._ctx[newest].state == "unland"
    c = r.counters
    assert (c["ctx_wedge_breaks"], c["ctx_wedge_unlanded"], c["ctx_wedge_pages"]) == (1, 1, 10)
    d.pump()
    st = r._ctx[newest]
    assert st.state == "ready" and st.rs is None and st.landed == 0 and r.held_prompt_tokens(newest) == 0
    tok = PAGE_BYTES[FA] / TPB
    assert r._owed(st) == st.prompt_len * tok and r._land_state()["owed"] >= st.prompt_len * tok
    assert r.be.room_bytes()[FA] >= r._chunk_bytes()
    # no flapping: no second action within ctx_wedge_s, and the released request is not a landing any more
    r._t_ctx_chunk = fake_clock() - r.ctx_wedge_s - 1.0
    assert not r.exec_pending(rids) and r.counters["ctx_wedge_breaks"] == 1
    assert st.rs is None and st.state == "ready"
    # the long prefill runs again and ends (the engine frees it: atrium never knew it any more)
    while pos < len(long_tokens):
        pos = min(len(long_tokens), pos + r.chunk_tokens)
        _chunk(r, lrid, lc, long_tokens, pos, last=pos == len(long_tokens))
    r.be.k.close(lc)
    assert r.lat["ctx_wedge_recover_ms"].n == 1
    assert " wedge 1 breaks 10 pages recover 1 " in r.stats_line()
    for i, (rid, tokens) in enumerate(landed):
        _compute(d, r, g, rid, tokens, f"n{i}")
    assert r.counters["ready_unlanded"] == 1 and r.counters["ctx_wedge_breaks"] == 1
    d.check()


@pytest.mark.parametrize("chunk_blocks, released", [(3, 1), (12, 2), (25, 3)])
def test_the_breaker_releases_the_newest_landings_one_chunk_needs(fake_clock, chunk_blocks, released):
    """As many landings as one chunk needs, the newest first (10 blocks each: a chunk of 12 blocks takes two)."""
    d, r, g, landed, (lrid, lc, long_tokens, pos) = _wedged(fake_clock, chunk_blocks=chunk_blocks)
    rids = [rid for rid, _ in landed]
    r._t_ctx_chunk = fake_clock() - r.ctx_wedge_s - 1.0
    held = r.exec_pending(rids)
    assert held == set(rids[len(rids) - released:])
    assert r.counters["ctx_wedge_pages"] == 10 * released
    d.pump()
    assert r.be.room_bytes()[FA] >= min(r._chunk_bytes(), 30 * PAGE_BYTES[FA])
    r.be.k.close(lc)
    for i, (rid, tokens) in enumerate(landed):
        _compute(d, r, g, rid, tokens, f"n{i}")
    d.check()


def test_no_break_while_chunks_run_or_with_room(fake_clock):
    """Chunks that ran within ctx_wedge_s, or room for one chunk, are no wedge: nothing is released."""
    d, r, g, landed, (lrid, lc, long_tokens, pos) = _wedged(fake_clock)
    rids = [rid for rid, _ in landed]
    for _ in range(3):
        assert not r.exec_pending(rids)  # a chunk ran just now
    r.be.k.close(lc)  # the long prefill gone: room
    r._t_ctx_chunk = fake_clock() - r.ctx_wedge_s - 1.0
    assert not r.exec_pending(rids) and r.counters["ctx_wedge_breaks"] == 0
    r.ctx_wedge_s = 0.0  # off
    assert not r.exec_pending(rids) and r.counters["ctx_wedge_breaks"] == 0
    for i, (rid, tokens) in enumerate(landed):
        _compute(d, r, g, rid, tokens, f"n{i}")
    d.check()


def test_a_request_freed_while_it_gives_up_its_landing(fake_clock):
    """The engine frees a request the breaker picked before the pool thread closed its receive cache: the abandon
    closes it once, the release job does nothing."""
    d, r, g, landed, (lrid, lc, long_tokens, pos) = _wedged(fake_clock)
    rids = [rid for rid, _ in landed]
    r._t_ctx_chunk = fake_clock() - r.ctx_wedge_s - 1.0
    assert r.exec_pending(rids) == {rids[-1]}
    assert not r.exec_adopt(rids[-1], None)  # (freed before it started: the engine closes its own cache)
    d.pump()
    assert rids[-1] not in r._ctx and r.counters["abandoned"] == 1 and r.counters["ready_unlanded"] == 0
    r.be.k.close(lc)
    for i, (rid, tokens) in enumerate(landed[:-1]):
        _compute(d, r, g, rid, tokens, f"n{i}")
    d.check()


def _window_short(clock, room_pages, floor_pages=6, convs=1):
    """Ctx 1 with a resume floor of `floor_pages` window pages (KVCM v2 resumes no cache while a pool group has less
    room than that: the backend's free bytes are the room above it) and `room_pages` above it, the rest of its window
    pool borrowed (snapshots held here). `convs` conversations were prefilled on ctx 0: an extension of each lands its
    prefix on ctx 1. Returns (d, r, g, the first extension's tokens), with `convs` > 1 every extension's."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 160, WIN: 120}, clock=clock)
    r0, r, g = d.ctx(0), d.ctx(1), d.gen(0)
    exts = []
    for i in range(convs):
        conv = toks(25300 + 2 * i, 41)
        _turn(d, r0, g, conv)
        exts.append(np.asarray(conv + toks(25301 + 2 * i, 9), np.int64))
        d.remember(exts[-1])
    be, kv = r.be, r.be.k
    floor = {FA: 0, WIN: floor_pages * PAGE_BYTES[WIN]}
    be.room_bytes = lambda: {lg: v - floor[lg] for lg, v in kv.free_bytes().items()}
    be.free_bytes = lambda: {lg: max(0, v) for lg, v in be.room_bytes().items()}
    be.borrow_window(be.room_bytes()[WIN] // PAGE_BYTES[WIN] - room_pages)
    assert be.room_bytes()[WIN] == room_pages * PAGE_BYTES[WIN]
    return d, r, g, (exts if convs > 1 else exts[0])


def _passes(d, r, rid, tokens, clock, n, refuse=lambda: False):
    """n scheduler passes 0.5 s apart over request rid, as the engine runs them: it admits the request when atrium does
    not know it (again after a refusal), skips it while atrium holds it back, else creates its cache on what it matches
    and resumes it -- KVCM v2 resumes none while a pool group is above its resume floor, nor when `refuse()` (a refusal
    the landing budget cannot foresee): it gives the cache back, with the landed prefix, and the request waits for its
    next pass. Returns the cache of the pass that admitted it, or None."""
    for _ in range(n):
        if not r.exec_known(rid):
            r.exec_admit(rid, "x", tokens, len(tokens), None, None, True)
        d.pump()
        d.hub.tick()
        d.pump()
        if not r.exec_pending([rid]):
            c = r.be.k.new_cache(tokens, len(tokens) - 1)
            if not refuse() and min(r.be.room_bytes().values()) >= 0:
                return c
            assert not r.exec_adopt(rid, c)
            r.be.k.close(c)
            d.pump()
        clock.advance(0.5)
    return None


def _run(d, r, g, rid, c, tokens, ref="x"):
    """The admitted request (`ref`) prefills from its cache, hands off and is freed."""
    d.verify_cache(r.be.k, c, tokens, len(c.fa))
    pos = len(c.fa) * TPB
    while pos < len(tokens):
        pos = min(len(tokens), pos + r.chunk_tokens)
        _chunk(r, rid, c, tokens, pos, last=pos == len(tokens))
    r.exec_prefill_end(rid, c)
    d.pump()
    grid, gc = d.handoff(r, c, g, ref, tokens)
    d.ctx_free(r, rid, c)
    d.gen_end(g, grid, gc)
    d.check()


def test_a_landing_that_would_leave_its_request_unable_to_start_waits(fake_clock):
    """The window pool one page above the resume floor: a landing (its window and rewind tail) would take it below,
    and the engine could not start the request it landed for. Without the window in the landing budget the rank
    landed it, the engine gave it back and admitted the request again, every pass. Now the landing waits; past
    land_queue_s the request computes its prompt, which the engine starts (the floor allows it)."""
    d, r, g, tokens = _window_short(fake_clock, room_pages=1)
    r.land_queue_s = 5.0
    d.rid += 1
    rid = d.rid
    c = _passes(d, r, rid, tokens, fake_clock, 30)
    c_ = r.counters
    assert c is not None and r._ctx[rid].landed == 0
    assert (c_["ready_hit"], c_["abandoned"], c_["landings_returned"], c_["landings_queue_timeout"]) == (0, 0, 0, 1)
    _run(d, r, g, rid, c, tokens)


def test_a_request_whose_landing_came_back_lands_again_only_after_a_backoff(fake_clock):
    """A refusal the landing budget cannot foresee (the engine refuses the request for 10 s for its own reasons): each
    landing it gives back makes the next one wait twice as long (1, 2, 4, 8 s after the request is admitted again):
    the prefix lands 4 times while the engine refuses it, not once a pass (20 times). Once admitted, the request starts
    from its landed prefix."""
    d, r, g, tokens = _window_short(fake_clock, room_pages=40)
    d.rid += 1
    rid = d.rid
    until = fake_clock() + 10.0
    c = _passes(d, r, rid, tokens, fake_clock, 40, refuse=lambda: fake_clock() < until)
    c_ = r.counters
    assert c is not None and r._ctx[rid].landed > 0 and len(c.fa) == r._ctx[rid].landed
    assert (c_["ready_hit"], c_["abandoned"], c_["landings_returned"], c_["land_backoffs"]) == (5, 4, 4, 4)
    _run(d, r, g, rid, c, tokens)
    assert rid not in r._returned


def test_a_landing_takes_the_window_pages_the_budget_counts_and_the_start_none(fake_clock):
    """The window budget counts what a landing takes there: its receive cache's window and rewind tail and the
    snapshot page set it takes from the reserve (borrowed again at once); the engine's cache of the landed request
    shares the landed window pages, so starting it takes none, and the landed requests waiting to start owe nothing
    more. Room for 16 pages above the floor, 8 counted per landing (6 taken here: this fake's receive cache keeps only
    the live window): two land, the third waits, and lands once the first two ran."""
    d, r, g, exts = _window_short(fake_clock, room_pages=16, convs=3)
    room = lambda: r.be.room_bytes()[WIN] // PAGE_BYTES[WIN]  # noqa: E731
    rids, rooms = [], []
    for tokens in exts:
        d.rid += 1
        rids.append(d.rid)
        r.exec_admit(d.rid, f"w{d.rid}", tokens, len(tokens), None, None, True)
        for _ in range(5):
            d.pump()
            d.hub.tick()
        rooms.append(room())
    sts = [r._ctx[rid] for rid in rids]
    assert [st.state for st in sts] == ["ready", "ready", "queued"] and rooms == [10, 4, 4]
    assert r._land_win_bytes(sts[2]) == 8 * PAGE_BYTES[WIN]
    cs = [r.be.k.new_cache(t, len(t) - 1) for t in exts[:2]]
    assert room() == 4  # (the engine's caches share the landed window pages)
    for rid, c, tokens in zip(rids, cs, exts):
        _run(d, r, g, rid, c, tokens, ref=f"w{rid}")
    for _ in range(5):
        d.pump()
        d.hub.tick()
    assert sts[2].state == "ready" and sts[2].landed and r.counters["landings_queue_timeout"] == 0
    _run(d, r, g, rids[2], r.be.k.new_cache(exts[2], len(exts[2]) - 1), exts[2], ref=f"w{rids[2]}")
