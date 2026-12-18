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
"""Supersede order (kv_pool/directory.py, I51; one smoke run had 178 of 615 ends never superseded): an
end landed whole supersedes the end it continued (I13). When an end and its successor complete on one landing -- the
last block they share lands -- the end goes first, so it supersedes the one it continued before its successor deletes
it; and an end that went before it completed passes the end it continued on to its successor's completion. Without
that, the end two turns back stays neither superseded nor a leaf, pinned under the newest end: `stranded_sources` on
the stats line counts such ends."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain

pytestmark = pytest.mark.cpu_only


def on_gen(p: Pool, rid: str, c: bytes, hit: int, gen: int) -> None:
    """`rid`'s turn over `c` from `hit`: prefilled (its window landed), handed to gen rank `gen` inclusive (nothing
    of its prefix moves: its new blocks are the rank's), its decode ended (they are readable there), nothing of them
    landed."""
    n = len(c) // 16
    a = p.prefill(rid, c, hit=hit)
    assert a["status"] == "ok" and a["hit"] == hit, a
    p.handoff(rid, c, hit, gen=gen, max_new=None)
    p.gen_end(rid, gen, generation=7, pages={"1": [-1] * hit + list(range(100, 100 + n - hit))})


def three_turns(p: Pool):
    """r1's end A at 8 (landed whole), r2's B at 16 continuing it and r3's C at 24 continuing B, whose blocks
    [8, 16) r3 read from r2's gen rank: B and C both wait for those blocks to land."""
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 16, c1)
    on_gen(p, "r2", c2, 8, gen=0)
    c3 = chain("s", 24, c2)
    on_gen(p, "r3", c3, 16, gen=1)
    a, b, c = p.unit(c1, 8), p.unit(c2, 16), p.unit(c3, 24)
    assert a and b and c and b.source is a and c.source is b and b.pending and c.pending
    return c1, c2, c3


@pytest.mark.parametrize("ablate", [False, True])
def test_an_end_and_its_successor_landing_together_supersede_in_order(ablate):
    """C's own blocks land first; then [8, 16) completes B and C in one landing: B supersedes A, C supersedes B, C
    alone stays. I51 ablated (successor first): C deletes B, B never completes, A stays under C -- stranded."""
    p = Pool(ablate=("I51",) if ablate else ())
    c1, c2, c3 = three_turns(p)
    p.land_all("r3", gen=1)
    assert p.unit(c3, 24).pending == 2  # (the two segments of [8, 16) it shares with B)
    p.land_all("r2", gen=0)
    assert p.unit(c3, 24) is not None and p.unit(c3, 24).pending == 0 and p.unit(c2, 16) is None
    if ablate:
        assert p.unit(c1, 8) is not None and p.d.counts["superseded"] == 1
        assert p.d.stranded_sources() == 1 and p.d.stats()["stranded_sources"] == 1
    else:
        assert p.unit(c1, 8) is None and p.d.counts["superseded"] == 2
        assert p.d.stranded_sources() == 0 and p.d.stats()["stranded_sources"] == 0


@pytest.mark.parametrize("ablate", [False, True])
def test_an_end_that_went_before_it_completed_leaves_its_source_to_its_successor(ablate):
    """B goes before it completes (its window lost, say); C completes and supersedes A, the end B continued -- the
    walk up the line. I51 ablated: nothing supersedes A."""
    p = Pool(ablate=("I51",) if ablate else ())
    c1, c2, c3 = three_turns(p)
    p.d._void(p.unit(c2, 16), "win_test")
    a = p.unit(c1, 8)
    assert a is not None and len(a.kids) == 1  # (C hangs from A now)
    p.land_all("r3", gen=1)
    p.land_all("r2", gen=0)
    assert p.unit(c3, 24).pending == 0
    assert (p.unit(c1, 8) is not None) == ablate and p.d.stranded_sources() == int(ablate)


def test_a_branch_point_stays_and_ends_the_walk():
    """Two turns continue A (a fork at 8: F and B, neither landed); B is continued in turn by C and both land
    together: B goes, A -- with F hanging from it -- stays, and is no stranded source (two ends below it)."""
    p = Pool()
    c1 = chain("s", 8)
    p.turn("r1", c1)
    cf = chain("f", 16, c1)
    on_gen(p, "f1", cf, 8, gen=0)  # the other branch
    c2 = chain("s", 16, c1)
    on_gen(p, "r2", c2, 8, gen=0)
    c3 = chain("s", 24, c2)
    on_gen(p, "r3", c3, 16, gen=1)
    p.land_all("f1", gen=0)
    p.land_all("r3", gen=1)
    p.land_all("r2", gen=0)
    a = p.unit(c1, 8)
    assert p.unit(cf, 16) is not None and p.unit(c3, 24) is not None
    assert (
        a is not None
        and len(a.kids) == 2
        and p.unit(c2, 16) is None
        and p.d.stranded_sources() == 0
    )


# ---- stranded ends: no completion supersedes them; the LRU takes them at their own age (evict_stranded) ----


def window_landing(p: Pool):
    """r2 continues r1's chain without resuming at its end A (bound at 0: it recomputed, as a next turn whose bind
    found A's window still landing): its end K registers below A, continuing nothing."""
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 16, c1)
    p.turn("r2", c2, hit=0)
    return p.unit(c1, 8), p.unit(c2, 16)


def branch_left(p: Pool):
    """F and B both continue A and land: A, a branch point, stays; then F goes -- A has B alone below it."""
    c1 = chain("s", 8)
    p.turn("r1", c1)
    cf, c2 = chain("f", 16, c1), chain("s", 16, c1)
    on_gen(p, "f1", cf, 8, gen=0)
    on_gen(p, "r2", c2, 8, gen=1)
    p.land_all("f1", gen=0)
    p.land_all("r2", gen=1)
    a = p.unit(c1, 8)
    assert a is not None and len(a.kids) == 2 and not p.d._stranded(a)
    p.d._void(p.unit(cf, 16), "evicted")
    return a, p.unit(c2, 16)


def registered_below(p: Pool):
    """r2's end K at 16 lands first; then r1, an older turn over the first 8 of its blocks, hands off: its end A
    registers above K, K hanging from it."""
    c2 = chain("s", 16)
    p.turn("r2", c2)
    c1 = c2[: 8 * 16]
    p.turn("r1", c1, hit=0)
    return p.unit(c1, 8), p.unit(c2, 16)


@pytest.mark.parametrize(
    "kind", [window_landing, branch_left, registered_below], ids=lambda f: f.__name__
)
def test_a_stranded_end_is_the_lrus_at_its_own_age_and_counted_by_reason(kind):
    """Each kind of stranded end -- one end below it, no live end continuing it -- is counted under its reason on the
    stats line and is the LRU's like a leaf: the oldest in its window's arena, it goes there (its window; its rows
    stay with the end below, whole). evict_stranded off: never while the end below stays."""
    for on in (True, False):
        p = Pool(evict_stranded=on)
        a, k = kind(p)
        assert a is not None and k is not None and a.kids == {k.uid} and p.d.stranded_sources() == 1
        assert p.d.stats()["stranded_sources_by_reason"] == {
            **dict.fromkeys(("window_landing", "branch_left", "registered_below"), 0),
            kind.__name__: 1,
        }
        p.t += 1.0
        p.d._touch(k, p.t)  # (the end below used since: a is the older)
        arena = a.win.host.arena
        assert p.d._evictable(a) == on and (p.d._heap_top(arena) is a) == on
        if on:
            assert p.d._evict_one(arena)
            assert (
                p.d.units.get(a.uid) is None
                and k.live
                and all(p.d.segs.get(x.key) is x for x in k.path)
            )
            assert p.d.stranded_sources() == 0
