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
"""Superseded ends kept as the pool's lowest-priority unit (kv_pool/directory.py `keep_superseded`,
TRTLLM_KV_POOL_KEEP_SUPERSEDED=1; off by default: a superseded end goes at once, I13, as before).

The largest recompute cause was no_end_unit, and its pool-only part a fork at an end a successor had superseded: off
keeps that end's window in its LRU, the pool dropped it at once. Kept, the superseded end -- window and the rows only
it uses -- takes only room nothing else needs: its grains are free room to every decision (`_free_room`), any allocation
that needs them evicts it first, before any live end and any FA a live end needs, O(1) a take, nothing written back
(I13's retire is that eviction); a fork there (a parallel sub-agent, a retry) resumes from its window while it stays
(superseded_hits), and is an end again with that fork hanging from it (superseded_forked); the end that superseded it
lost, it is the end of its line again (superseded_restored).

A conversation's first-prompt end (`anchor`: its writer continued no end exactly) is never superseded with the switch
on (about three quarters of the forks split inside the first sibling's first prompt, 1,500-4,300
tokens saved per GiB a lane against 67-226 for the other superseded windows): it stays an end of the pool's one LRU,
stranded under its successor, its window evicted at its own age (anchor_kept, anchor_kept_hits); anchor_hits counts
resumes from first-prompt ends in every arm."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain, kp

pytestmark = pytest.mark.cpu_only


def superseded(keep: bool, **options):
    """r0's first prompt [0, 4) (its end an anchor), r1 continued it to 8, r2 continued that to 12, each landed whole:
    r1's end superseded (off: r0's too; on: r0's kept as an LRU end)."""
    p = Pool(keep_superseded=keep, **options)
    c0 = chain("a", 4)
    p.turn("r0", c0)
    c1 = chain("a", 8, c0)
    p.turn("r1", c1)
    u1 = p.unit(c1, 8)
    assert u1 is not None and not u1.anchor
    c2 = chain("a", 12, c1)
    p.turn("r2", c2)
    assert p.d.counts["superseded"] == (1 if keep else 2) and p.d.counts.get("anchor_kept", 0) == (
        1 if keep else 0
    )
    return p, c1, u1


def grains(u) -> int:
    return sum(
        n
        for h in [u.win.host] + [s.host for s in u.path if s.units == {u.uid}]
        if h is not None
        for _, _, n in h.runs
    )


def test_off_a_superseded_end_goes_at_once():
    p, c1, u1 = superseded(False)
    assert not u1.live and p.unit(c1, 8) is None and not p.d.counts.get("superseded_kept")
    assert p.lookup("r3", chain("x", 12, c1))["resume"] == 0  # (rows [0, 8) there, no end at 8)
    assert "superseded" not in p.d.stats()


def test_a_fork_at_a_superseded_end_resumes_from_its_window_while_room_is_idle():
    p, c1, u1 = superseded(True)
    assert u1.live and u1.superseded is not None and p.d.counts["superseded_kept"] == 1
    assert p.unit(c1, 8) is u1 and u1.win.state == kp.OWNED
    arena = u1.win.host.arena
    assert p.d._free_room(arena) == arena.free + grains(
        u1
    )  # (its grains: free room to every decision)
    c3 = chain("x", 12, c1)
    look = p.lookup("r3", c3)
    assert look["resume"] == 8 and p.d.counts["superseded_hits"] == 1
    b, _ = p.bind("r3", 8)
    assert b["status"] == "ok" and b["win"] is not None and b["win"][0] == 8  # (its window read)
    p.load_done("r3", b["grant"])
    p.sign("r3", c3, 8, 4)
    p.win("r3", b["write"])
    p.handoff("r3", c3, 8)
    assert (
        p.d.counts["superseded_forked"] == 1 and u1.superseded is None and u1.live
    )  # (an end again: a branch)
    assert p.d._free_room(arena) == arena.free and p.d.stats()["superseded"]["now"] == 0
    p.d.check_invariants()


def test_any_allocation_evicts_the_superseded_end_first_never_a_live_end():
    """An older live end A, then r1 superseded (younger), and an in-flight request's window that leaves the arena
    holding their windows less than a window free: the next request's window write evicts r1's superseded end -- not
    A, older --, at once, and lands; nothing of a live end goes."""
    p = Pool(keep_superseded=True)
    ca = chain("b", 8)
    p.turn("ra", ca)  # (A: older, live, a leaf)
    a = p.unit(ca, 8)
    p.t += 10.0
    c0 = chain("a", 4)
    p.turn("r0", c0)  # (a first prompt's end: an LRU end however superseded)
    c1 = chain("a", 8, c0)
    p.turn("r1", c1)
    u1 = p.unit(c1, 8)
    p.turn("r2", chain("a", 12, c1))
    assert u1.superseded is not None and a.live
    arena = u1.win.host.arena
    gpp = sum(n for _, _, n in u1.win.host.runs) // 2  # (a window of 2 pages)
    p.lookup("fill", chain("f", 4))
    fill, _ = p.bind(
        "fill", 0, win_pages=arena.free // gpp
    )  # (in flight: its window written, never evictable)
    assert fill["status"] == "ok" and fill["write"] is not None and arena.free < 2 * gpp, (
        fill,
        arena.free,
    )
    assert u1.live and not p.d.counts.get("superseded_evicted")
    evicted0 = p.d.counts.get("evicted_local", 0)
    look = p.lookup("r9", chain("z", 4))
    b, _ = p.bind("r9", look["resume"])
    assert b["status"] == "ok" and b["write"] is not None, (
        b
    )  # (its window placed: the superseded end's room)
    assert not u1.live and a.live and p.d.counts["superseded_evicted"] == 1
    assert p.d.counts.get("evicted_local", 0) == evicted0  # (no live end evicted for it)
    assert (
        p.lookup("r10", chain("x", 12, c1))["resume"] == 4
    )  # (gone: a fork there resumes at r0's first-prompt end)
    st = p.d.stats()["superseded"]
    assert (st["now"], st["grains_now"], st["kept"], st["evicted"]) == (0, 0, 1, 1) and st[
        "evicted_grains"
    ] > 0
    p.d.check_invariants()


def test_the_superseded_end_is_the_heaps_top_whatever_its_age():
    """`_heap_top` (every eviction's choice): a superseded end kept is the arena's first, ahead of a live leaf whose
    last use is older -- O(1), its arena's kept list; the host LRU's tail (keep_on_gen's) is the live end."""
    p = Pool(keep_superseded=True)
    ca = chain("b", 8)
    p.turn("ra", ca)
    a = p.unit(ca, 8)
    p.t += 30.0
    c0 = chain("a", 4)
    p.turn("r0", c0)
    c1 = chain("a", 8, c0)
    p.turn("r1", c1)
    u1 = p.unit(c1, 8)
    p.turn("r2", chain("a", 12, c1))
    arena = u1.win.host.arena
    assert a.win.host.arena is arena and a.last_use < u1.last_use
    assert p.d._heap_top(arena) is u1 and p.d._heap_top(arena, superseded=False) is a


def test_a_superseded_end_read_by_a_fork_is_not_evicted_and_its_room_not_taken():
    """r3 binds at r1's superseded end (its window read, not loaded yet): an allocation needing that room passes the
    arena over -- the kept end is in use, not idle -- and nothing of r1 goes while it is read."""
    p, c1, u1 = superseded(True)
    arena = u1.win.host.arena
    c3 = chain("x", 12, c1)
    p.lookup("r3", c3)
    b, _ = p.bind("r3", 8)
    assert b["status"] == "ok" and u1.win.host.readers
    assert (
        not p.d._take_superseded(arena, arena.free + 1) and u1.live
    )  # (read: it frees nothing now)
    assert p.d._fit([(arena, 1.0)], arena.free + 1) is None and u1.live
    p.load_done("r3", b["grant"])
    assert (
        p.d._take_superseded(arena, arena.free + 1) and not u1.live
    )  # (read no more: the first to go)


def test_the_end_that_superseded_it_lost_makes_it_the_end_of_its_line_again():
    """r2's end (which superseded r1's) is lost -- a segment of its own gone --: r1's end is no superseded end any
    more (superseded_restored), a live end at its own age; kept ends left: none."""
    p, c1, u1 = superseded(True)
    c2 = chain("a", 12, c1)
    u2 = p.unit(c2, 12)
    own = [s for s in u2.path if s.units == {u2.uid}]
    assert own and u1.superseded is u2
    p.d._lose(own[-1], "test")
    assert (
        not u2.live and u1.live and u1.superseded is None and p.d.counts["superseded_restored"] == 1
    )
    assert not p.d._sup and not p.d._sup_room and not p.d._sup_of
    assert p.lookup("r3", chain("x", 12, c1))["resume"] == 8


def test_rows_that_become_a_kept_ends_own_are_its_room_and_its_arenas_first_eviction():
    """r1's end kept, its rows [0, 8) shared with r2's end (which superseded it). r2's end goes as a superseded end
    itself would (no restore: the line goes on below it) -- [0, 8) are r1's own now: their grains are free room in
    their arena too, and r1's end is that arena's first eviction (an earlier hole: a kept end evictable there but
    in no list of that arena, a window dropped with it to evict)."""
    p, c1, u1 = superseded(True)
    u2 = p.unit(chain("a", 12, c1), 12)
    rows = [s for s in u1.path if s.units == {u1.uid, u2.uid}]
    assert rows and not [s for s in u1.path if s.units == {u1.uid}]
    arena = rows[0].host.arena
    assert arena is not u1.win.host.arena and p.d._superseded_top(arena) is None
    assert p.d._free_room(arena) == arena.free
    p.d._void(u2, "superseded")
    assert u1.live and u1.superseded is not None and all(s.units == {u1.uid} for s in rows)
    assert p.d._free_room(arena) == arena.free + sum(n for s in rows for _, _, n in s.host.runs)
    assert p.d._superseded_top(arena) is u1
    p.d.check_invariants()


@pytest.mark.parametrize("keep", [False, True])
def test_a_first_prompts_end_stays_an_lru_end_and_other_superseded_ends_are_tenants(keep):
    """r0's first prompt end at 4 (an anchor: it continued no end), r1's at 8 continuing it, r2's at 12 continuing
    r1's. On: r0's end is no tenant -- never in the kept list, stranded under r1's, the LRU's at its own age, a fork
    inside the sibling's prompt resumes from it (anchor_hits, anchor_kept_hits) -- while r1's is a tenant. Off: both go
    when their successors land, as before; a lookup that resumed from r0's end before that counts anchor_hits too."""
    p = Pool(keep_superseded=keep)
    c0 = chain("a", 4)
    p.turn("r0", c0)
    u0 = p.unit(c0, 4)
    assert u0.anchor == 1
    assert (
        p.lookup("q0", chain("sib0", 8, c0))["resume"] == 4 and p.d.counts["anchor_hits"] == 1
    )  # (every arm)
    c1 = chain("a", 8, c0)
    p.turn("r1", c1)
    u1 = p.unit(c1, 8)
    p.turn("r2", chain("a", 12, c1))
    if not keep:
        assert not u0.live and not u1.live and not p.d.counts.get("anchor_kept")
        assert p.lookup("q1", chain("sib1", 8, c0))["resume"] == 0
        return
    assert u0.live and u0.anchor == 2 and u0.superseded is None and u0.uid not in p.d._sup_of
    assert u1.live and u1.superseded is not None and u1.uid in p.d._sup_of
    assert (
        p.d._stranded(u0) and p.d._evictable(u0) and u0.order == u0.last_use
    )  # (an LRU end at its own age)
    assert p.lookup("q1", chain("sib1", 8, c0))["resume"] == 4
    assert (
        p.d.counts["anchor_hits"] == 3 and p.d.counts["anchor_kept_hits"] == 1
    )  # (q0, r1's turn, q1)
    st = p.d.stats()["superseded"]
    assert (st["anchor_kept"], st["anchor_kept_hits"], st["kept"]) == (1, 1, 1)
    p.d.check_invariants()


def test_an_end_that_continued_one_is_no_anchor_and_a_rewind_point_start_is():
    """The structural rule: an end whose writer resumed exactly at an end continues it (no anchor); one that began
    at the root -- or resumed inside a deeper end's tail, a fork point -- is a first prompt's (anchor)."""
    p = Pool(keep_superseded=True, segments=4)
    c0 = chain("a", 8)
    p.turn("r0", c0)
    c1 = chain("a", 12, c0)
    p.turn("r1", c1)
    assert p.unit(c0, 8).anchor and not p.unit(c1, 12).anchor
    c2 = chain(
        "fork", 16, c1[: 10 * kp.HASH_BYTES]
    )  # (leaves the tables at 10, inside the end at 12's tail)
    look = p.ask({"op": "lookup", "peer": "ctx0", "rid": "r2", "tail": 3}, c2)[0]
    assert look["resume"] == 10 and look.get("unit") == p.unit(c1, 12).uid
    b, _ = p.bind("r2", 10, unit=look["unit"])
    p.load_done("r2", b["grant"])
    p.sign("r2", c2, 10, 6)
    p.win("r2", b["write"])
    p.handoff("r2", c2, 10)
    p.land_all("r2")
    assert p.unit(c2, 16) is not None and p.unit(c2, 16).anchor
