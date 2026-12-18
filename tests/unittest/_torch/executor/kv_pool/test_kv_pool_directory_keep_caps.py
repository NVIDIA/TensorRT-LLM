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
"""kv_pool/directory.py's caps on what pool-full (keep_on_gen in pull_lazy) keeps on a generation rank, whatever its
room (one run: 7 ranks 90-95 % kept, oldest holds 1,264-1,581 s, nothing demoted for minutes):
- the age cap (item 11c, keep_max_age_s, off by default; 300 s here): a chain kept that long after its decode ended
  is taken -- demoted when the host can take it, else dropped by the keep's age rule -- and a younger one stays kept;
- the per-rank cap (item 11d, keep_max_share, 0.7 of the rank's FA pool): a rank keeping more (its room's
  held_finished_pages, a gen move's bridge copies on it included) has its oldest chains taken until it is back under,
  however much room it has and while the other ranks keep nothing;
- bridge copies first: a directory with line S's `_release_bridges(rank, pages)` gives them up before any chain under
  the low water and for the pad dummy, and counts what it released as on its way until the rank's next report."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain

pytestmark = pytest.mark.cpu_only


def pool(pullers=("m0",), **options) -> Pool:
    """pull_lazy with keep_on_gen, FA low water 2 pages and no band (a report with 50 of 100 free is never short),
    no quiet windows; `pullers`: the machines landing pulls (m1's arena holds no end: no host LRU tail there)."""
    options.setdefault("quiet_s", 0.0)
    options.setdefault("keep_on_gen", True)
    options.setdefault("demote_small_tokens", 0)
    options.setdefault("keep_low_water_share", 2 / 100)  # (of `room`'s 100 pages)
    options.setdefault("keep_early_band_share", 0.0)
    return Pool(gen_writeback="pull_lazy", pullers=pullers, **options)


def finished(p: Pool, rid: str, n: int = 8, gen: int = 0, first_page: int = 0) -> bytes:
    c = chain(rid, n)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen)
    p.gen_end(rid, gen, generation=1, pages={"1": list(range(first_page, first_page + n))})
    return c


def room(p: Pool, gen: int = 0, *, total=100, free=50, held=0, held_pages=0):
    p.send(
        {
            "op": "room",
            "peer": f"gen{gen}",
            "total_pages": total,
            "free_pages": free,
            "need_pages": 0,
            "held_finished_pages": held_pages,
            "win_total_pages": 0,
            "win_free_pages": 0,
            "win_need_pages": 0,
            "win_held_finished_pages": 0,
            "held_finished": held,
        }
    )


def pulled(p: Pool, rid: str) -> list:
    return [m for d, m, _ in p.box if d.startswith("mv:") and m["op"] == "pull" and m["rid"] == rid]


def released(p: Pool, rid: str, gen: int = 0) -> list:
    return [
        r
        for d, m, _ in p.box
        if d == f"gen{gen}" and m["op"] == "landed" and m.get("rid") == rid
        for r in m["tasks"]
    ]


# ---- 11c: the age cap


@pytest.mark.parametrize("cap", [300.0, 0.0])
def test_a_chain_kept_past_the_age_cap_is_demoted_and_a_younger_one_stays(cap):
    """ "old" ended at t, "new" 200 s later; the room is never short. 301 s after "old" ended it is demoted (pulled)
    and "new" (101 s) stays kept; with no cap both stay."""
    p = pool(keep_max_age_s=cap)
    finished(p, "old")
    p.t += 200.0
    finished(p, "new", first_page=10)
    room(p, held=2, held_pages=16)
    p.tick(99.0)
    assert not pulled(p, "old") and p.d.keep_mark("old") == "held"  # (299 s: not yet)
    p.tick(2.0)
    if cap == 0.0:
        assert p.d.keep_mark("old") == p.d.keep_mark("new") == "held" and not p.d.counts.get(
            "keep_age_chains"
        )
        return
    assert (
        p.d.keep_mark("old") == "demoting"
        and pulled(p, "old")
        and p.d.counts["keep_age_chains"] == 1
    )
    assert p.d.counts["keep_demoted_chains"] == 1 and not p.d.counts.get("keep_dropped_chains")
    assert p.d.keep_mark("new") == "held" and not pulled(p, "new")
    assert p.d.keep_stats()["age_chains"] == 1 and p.d.keep_stats()["max_age_s"] == cap


def test_a_chain_past_the_age_cap_the_host_cannot_take_is_dropped():
    """The only puller m1 has no end to give way and its arena is smaller than "big" (72 pages): past the cap "big" is
    dropped -- its rank told to release every block (lost) -- and "small" stays kept."""
    p = pool(pullers=("m1",), keep_max_age_s=300.0)
    c = finished(p, "big", n=72)
    finished(p, "small", n=4, first_page=100)
    room(p, held=2, held_pages=76, total=200, free=100)
    p.tick(301.0)
    assert p.d.counts["keep_age_chains"] == 2  # (both ended at t: both past the cap)
    p2 = pool(pullers=("m1",), keep_max_age_s=300.0)
    c = finished(p2, "big", n=72)
    p2.t += 100.0
    finished(p2, "small", n=4, first_page=100)
    room(p2, held=2, held_pages=76, total=200, free=100)
    p2.tick(201.0)
    assert p2.d.counts["keep_age_chains"] == 1 and p2.d.counts["keep_dropped_chains"] == 1
    assert not pulled(p2, "big") and p2.d.keep_mark("big") is None and p2.seg(c, 0) is None
    assert sum(r[2] for r in released(p2, "big") if r[-1] == "lost") == 72
    assert p2.d.keep_mark("small") == "held"


# ---- 11d: the per-rank cap


@pytest.mark.parametrize("share", [0.7, 0.0])
def test_one_rank_never_keeps_past_its_cap_while_the_others_are_empty(share):
    """Rank 0 keeps 10 chains of 8 pages (80 of 100) with 20 free -- room enough for its marks -- and rank 1 keeps
    nothing: past 70 pages its two oldest go (back to 64), rank 1 is untouched; a second report while they are on
    their way takes none more; a report at 74 (bridge copies held besides) takes one more. With no cap nothing
    goes."""
    p = pool(keep_max_share=share, segments=8)
    rids = [f"c{i}" for i in range(10)]
    for i, rid in enumerate(rids):
        finished(p, rid, first_page=10 * i)
        p.t += 1.0
    room(p, 1, held=0, held_pages=0, free=100)
    room(p, 0, held=10, held_pages=80, free=20)
    taken = sorted({m["rid"] for d, m, _ in p.box if d.startswith("mv:") and m["op"] == "pull"})
    if share == 0.0:
        assert taken == [] and not p.d.counts.get("keep_cap_chains")
        return
    assert taken == ["c0", "c1"] and p.d.counts["keep_cap_chains"] == 2
    assert p.d.keep_kept_pages("g/0") == 80 and p.d.keep_kept_pages("g/1") == 0
    room(p, 0, held=10, held_pages=80, free=20)
    assert p.d.counts["keep_cap_chains"] == 2  # (c0, c1 count until a report shows them gone)
    for d, m, _ in list(p.box):
        if d.startswith("mv:") and m["op"] == "pull":
            p.send(
                {
                    "op": "landed",
                    "peer": d,
                    "task": m["task"],
                    "rid": m["rid"],
                    "version": m["version"],
                    "group": m["group"],
                    "pages": len(m["pages"]),
                    "pull": "read",
                    "ok": True,
                    "mismatch": [],
                    "mismatch_pages": 0,
                    "bad": [],
                    "bad_pages": 0,
                    "nonfinite": 0,
                    "regions": [["e4m3", 0]],
                    "read_s": 0.01,
                    "mover": d[3:],
                }
            )
    p.t += 1.0
    room(p, 0, held=8, held_pages=64, free=36)  # 64 <= 70: nothing more
    assert p.d.counts["keep_cap_chains"] == 2 and p.d.keep_stats()["kept_pages"] == {
        "g/0": 64,
        "g/1": 0,
    }
    p.t += 1.0
    room(
        p, 0, held=8, held_pages=74, free=26
    )  # (10 pages of a gen move's bridge copies held on it too)
    assert p.d.keep_kept_pages("g/0") == 74 and p.d.counts["keep_cap_chains"] == 3
    st = p.d.keep_stats()
    assert (st["cap_chains"], st["max_share"]) == (3, 0.7)
    assert not any(
        (st.get("bridge_pages") or {}).values()
    )  # (no bridges here: none, or 0 on every rank)
    assert not [
        m
        for d, m, _ in p.box
        if d.startswith("mv:") and m["op"] == "pull" and m["rid"] in ("c3", "c9")
    ]


def test_bridge_copies_go_first_under_the_low_water_and_count_until_the_rank_reports():
    """With a `_release_bridges` (line S's) the low water asks it first: 6 pages short, 4 released -- one chain of 8
    for the other 2, not one for 6 --; a tick before the rank's next report asks only for what is still missing, a
    report lazy_release_s later shows them in its free pages. Without bridges to give, chains as before."""
    p = pool(keep_low_water_share=20 / 100, segments=8)
    for i, rid in enumerate(("a", "b", "c")):
        finished(p, rid, first_page=10 * i)
        p.t += 1.0
    asked = []
    bridges = {"g/0": 4}

    def release(key, pages):
        n = min(pages, bridges.get(key, 0))
        bridges[key] = bridges.get(key, 0) - n
        asked.append((key, pages, n))
        return n

    p.d._release_bridges = release
    room(p, 0, held=3, held_pages=24, free=14)
    assert asked == [("g/0", 6, 4)] and p.d.counts["keep_bridge_first_pages"] == 4
    assert sorted({m["rid"] for d, m, _ in p.box if d.startswith("mv:") and m["op"] == "pull"}) == [
        "a"
    ]
    p.tick(0.0)
    assert asked[1:] == [("g/0", 2, 0)]  # (4 on their way: only the rest)
    p.t += 1.0
    room(p, 0, held=2, held_pages=16, free=26)  # the bridges' and a's pages are free now: not short
    p.t += 1.0
    room(
        p, 0, held=2, held_pages=16, free=14
    )  # short again: those 4 are in its free pages, not on their way
    assert (
        asked[-1] == ("g/0", 6, 0)
        and p.d._bridge_freed == {}
        and p.d.keep_stats()["bridge_first_pages"] == 4
    )


def test_bridge_copies_go_first_for_the_pad_dummy():
    """A pad_short room asks `_release_bridges` first: 3 pages given, no chain dropped; a report lazy_release_s
    later with nothing more to give drops the oldest kept chain (item 11b's backstop). (No window mark here: only the
    pad path takes anything.)"""
    p = pool(lazy_low=0.0)
    finished(p, "a")
    bridges = {"g/0": 3}
    p.d._release_bridges = lambda key, pages: bridges.pop(key, 0)
    p.send(
        {
            "op": "room",
            "peer": "gen0",
            "total_pages": 100,
            "free_pages": 50,
            "need_pages": 0,
            "held_finished_pages": 8,
            "win_total_pages": 10,
            "win_free_pages": 0,
            "win_need_pages": 0,
            "win_held_finished_pages": 2,
            "held_finished": 1,
            "pad_short": 1,
        }
    )
    assert p.d.counts["keep_pad_bridged"] == 1 and not p.d.counts.get("keep_pad_drops")
    p.t += 1.0
    p.send(
        {
            "op": "room",
            "peer": "gen0",
            "total_pages": 100,
            "free_pages": 50,
            "need_pages": 0,
            "held_finished_pages": 8,
            "win_total_pages": 10,
            "win_free_pages": 0,
            "win_need_pages": 0,
            "win_held_finished_pages": 2,
            "held_finished": 1,
            "pad_short": 1,
        }
    )
    assert p.d.counts["keep_pad_drops"] == 1 and p.d.keep_mark("a") is None
