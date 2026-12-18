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
"""kv_pool/directory.py's lazy write-back (gen_writeback "pull_lazy"): a finished chain stays on its generation
rank as the one copy -- held, readable through gen_reads --
until the rank needs the room, then the pull machinery takes it.

- No pull at gen_end, nor a pre-copy (a segment whose sig is late is held too); a held request asks for a plan every
  lazy_recheck_s.
- A rank's `room` per pool group (full attention, window): short while free < max(lazy_low, need) x total; its oldest
  held finished chains (by gen_end) are selected whole until every short group would be at its high mark
  (lazy_band above), counting the chains selected already -- and those that left since, until a report
  lazy_release_s later --, each at the rank's average per held request; their segments pulled chain after chain.
  The binding group of every chain selected is counted (fa / win / both).
- Never a drop: the room valve never takes a held unit; a chain goes by landing (task-0 releases) or for its own
  reasons. Latency (shortness began -> landed), lazy_held_bytes, lazy_reads on the stats line.
- Every hello answer names the mode (gen_writeback): a generation rank set otherwise refuses to start.
- The ablations I23 (eager), I24 (released before landing), I25 (dropped when pulls lag), I26 (newest first), I30
  (a chain forgotten once it left, the report in hand older than its release)."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import FP, Pool, chain, kd

pytestmark = pytest.mark.cpu_only

PAGE = 2 * (512 << 10)  # a FA page (block) here


def pool(ablate=(), **options) -> Pool:
    options.setdefault("quiet_s", 0.0)
    return Pool(ablate, gen_writeback="pull_lazy", pullers=("m0",), **options)


def finished(p: Pool, rid: str, n: int = 8, gen: int = 0, first_page: int = 0) -> bytes:
    """A chain handed to gen rank `gen` and ended there: held, the one copy."""
    c = chain(rid, n)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen)
    p.gen_end(rid, gen, generation=1, pages={"1": list(range(first_page, first_page + n))})
    return c


def room(p: Pool, gen: int = 0, total=100, free=50, need=0, held=0, held_pages=0, win=(0, 0, 0, 0)):
    wt, wf, wn, wh = win
    p.send(
        {
            "op": "room",
            "peer": f"gen{gen}",
            "total_pages": total,
            "free_pages": free,
            "need_pages": need,
            "held_finished_pages": held_pages,
            "win_total_pages": wt,
            "win_free_pages": wf,
            "win_need_pages": wn,
            "win_held_finished_pages": wh,
            "held_finished": held,
        }
    )


def pulls(p: Pool):
    return [m for d, m, _ in p.box if d == "mv:m0" and m["op"] == "pull"]


def landed(p: Pool, order: dict):
    p.send(
        {
            "op": "landed",
            "peer": "mv:m0",
            "task": order["task"],
            "rid": order["rid"],
            "version": order["version"],
            "group": order["group"],
            "pages": len(order["pages"]),
            "pull": "read",
            "ok": True,
            "mismatch": [],
            "mismatch_pages": 0,
            "bad": [],
            "bad_pages": 0,
            "nonfinite": 0,
            "regions": [["e4m3", 0]],
            "read_s": 0.01,
            "mover": "m0",
        }
    )


def test_held_chains_ask_for_a_plan_once_a_minute():
    """lazy_recheck_s 60 (TRTLLM_KV_POOL_LAZY_RECHECK_S, the default 5): a held chain's plan is a safety ask --
    its rank never writes, the movers pull it when the room is short, it releases on the landings' task-0 rows -- so
    200 held chains asking as answered make ~3.3 plans/s (3,300: ~55/s; at 5 s: ~660/s on the directory's
    thread, ahead of the ranks' room and gen_end)."""
    import heapq

    p = pool(segments=64, lazy_recheck_s=60.0)
    n = 200
    for i in range(n):
        finished(p, f"r{i}", n=4, gen=i % 2, first_page=4 * i)
    due = [(p.t, f"r{i}") for i in range(n)]
    heapq.heapify(due)
    asks, start = 0, p.t
    while due[0][0] < start + 600.0:
        at, rid = heapq.heappop(due)
        p.t = max(p.t, at)
        plan = p.plan(rid, gen=int(rid[1:]) % 2)
        assert plan["status"] == "ok" and plan["left"] == 4
        asks += 1
        heapq.heappush(due, (p.t + plan["wait_s"], rid))
    assert asks <= n * (600.0 / 60.0 + 1) and p.d.counts["plan_asks_held"] == asks
    print(f"\n[held plans] {n} held chains: {asks / 600.0:.2f} plans/s over 600 s")


def test_a_finished_chain_stays_on_its_rank_until_the_rank_is_short():
    p = pool()
    c = finished(p, "r1")
    assert pulls(p) == [] and p.seg(c, 0).owner == p.seg(c, 4).owner == "gen"
    plan = p.plan("r1")
    assert (plan["tasks"], plan["left"], plan["wait_s"]) == (
        [],
        8,
        p.d.lazy_recheck_s,
    )  # held: asks rarely
    assert p.d.lazy_held_bytes() == {"g/0": 8 * PAGE}
    room(p, free=50, held=1, held_pages=8)  # plenty of room: kept
    assert pulls(p) == [] and p.d.counts.get("room_reports") == 1
    p.t += 1.0
    room(p, free=5, held=1, held_pages=8)  # under 10 %: its chain, whole
    orders = pulls(p)
    assert [(m["rid"], m["source"]["pages"]) for m in orders] == [
        ("r1", [0, 1, 2, 3]),
        ("r1", [4, 5, 6, 7]),
    ]
    assert p.d.counts["lazy_pull_chains"] == 1 and p.d.counts["lazy_pull_binding_fa"] == 1
    p.t += 0.5
    for m in orders:
        landed(p, m)
    rows = [r for d, m, _ in p.box if d == "gen0" and m["op"] == "landed" for r in m["tasks"]]
    assert sorted(rows) == [
        [0, 0, 4, False, False, "pull"],
        [0, 4, 4, False, False, "pull"],
    ]  # released once
    #                                                                                             landed
    stats = p.d.stats()
    assert stats["lazy_held_bytes"] == {} and stats["lazy_pull_latency_s"] == {
        "p50": 0.5,
        "p99": 0.5,
        "n": 1,
    }
    assert (
        stats["held_finished"] == {"g/0": 1}
        and stats["lazy_pulls"] == 2
        and stats["lazy_pull_bytes"] == 8 * PAGE
    )
    assert stats["lazy_room"] == {
        "g/0": {
            "fa": {"free": 5, "total": 100, "need": 0, "held_finished": 8},
            "win": {"free": 0, "total": 0, "need": 0, "held_finished": 0},
            "held": 1,
            "age_s": 0.5,
        }
    }


def test_a_short_rank_gives_its_oldest_chains_whole_until_the_high_mark():
    """Free 5 of 100 (low 10 %, high 20 %): 15 pages to free at 8 a held chain -> its two oldest chains, chain after
    chain; the newest stays. Chains selected already count: a second report selects nothing more."""
    p = pool()
    for i, rid in enumerate(("old", "mid", "new")):
        finished(p, rid, first_page=10 * i)
        p.t += 1.0
    room(p, free=5, held=3, held_pages=24)
    assert [m["rid"] for m in pulls(p)] == ["old", "old", "mid", "mid"]
    room(p, free=5, held=3, held_pages=24)
    assert (
        len(pulls(p)) == 4
        and p.d.counts["lazy_pull_chains"] == 2
        and p.d.counts["lazy_short_episodes"] == 1
    )


@pytest.mark.parametrize("ablate", [(), ("I30",)])
def test_a_chain_that_left_counts_until_a_room_shows_its_pages_free(ablate):
    """A case: 12 of 40 pages free, an admission needing 16, three held chains of 8 -- one chain to the
    high mark. It lands; its rank releases it a step or two after the rows and only then reports, so the report in
    hand predates the release: neither the ticks nor a report sooner than lazy_release_s after the landing take
    another chain (they took one per landing). A later report that is still short does. I30 ablated: the ticks
    take the next chain at once."""
    p = pool(ablate)
    for i, rid in enumerate(("a", "b", "c")):
        finished(p, rid, first_page=10 * i)
        p.t += 1.0
    room(p, total=40, free=12, need=16, held=3, held_pages=24)
    orders = pulls(p)
    assert [m["rid"] for m in orders] == ["a", "a"]
    p.t += 0.05
    for m in orders:
        landed(p, m)
    for _ in range(4):
        p.tick(0.02)
    if ablate:
        assert [m["rid"] for m in pulls(p)] == ["a", "a", "b", "b"]
        return
    room(p, total=40, free=12, need=16, held=3, held_pages=24)  # sampled before the release
    assert len(pulls(p)) == 2 and p.d.counts["lazy_pull_chains"] == 1
    p.t += p.d.lazy_release_s
    room(
        p, total=40, free=20, need=24, held=2, held_pages=16
    )  # released; short again (24 needed): one more
    assert [m["rid"] for m in pulls(p)] == ["a", "a", "b", "b"] and p.d.counts[
        "lazy_short_episodes"
    ] == 1


def test_need_raises_the_low_mark_and_the_window_group_binds_too():
    p = pool()
    finished(p, "a")
    p.t += 1.0
    finished(p, "b", first_page=10)
    room(
        p, free=50, need=60, held=2, held_pages=16
    )  # an admission needed 60 free: low 60 %, high 70 %
    assert [m["rid"] for m in pulls(p)] == ["a", "a", "b", "b"] and p.d.counts[
        "lazy_pull_binding_fa"
    ] == 2
    q = pool()
    finished(q, "a")
    room(
        q, free=90, held=1, held_pages=8, win=(40, 2, 0, 3)
    )  # FA has room, the window group does not
    assert [m["rid"] for m in pulls(q)] == ["a", "a"] and q.d.counts["lazy_pull_binding_win"] == 1
    r = pool()
    finished(r, "a")
    room(r, free=5, held=1, held_pages=8, win=(40, 2, 0, 3))
    assert r.d.counts["lazy_pull_binding_both"] == 1 and r.d.stats()["lazy_pull_binding"] == {
        "fa": 0,
        "win": 0,
        "both": 1,
    }


@pytest.mark.parametrize("sig", ("late", "never"))
def test_a_segment_whose_sig_is_late_is_held_with_its_chain(sig):
    """No pre-copy of a held chain either: a segment whose writer sig is not in yet is held with the rest (counted in
    `left`, no task), and once signed waits for its chain's selection like the rest. Selected and still unsigned --
    its pull could not be checked -- it waits for the sig (no rank writes in pull modes): given up sig_wait_s after
    the decode ended."""
    p = pool()
    c = chain("r1", 8)
    p.lookup("r1", c)
    b, _ = p.bind("r1", 0)
    p.sign("r1", c, 0, 4)  # blocks 4-7: the sig is late
    if b.get("write"):
        p.win("r1", b["write"])
    p.handoff("r1", c, 0)
    p.gen_end("r1", 0, generation=1, pages={"1": list(range(8))})
    plan = p.plan("r1")
    assert (plan["tasks"], plan["left"], plan["wait_s"]) == ([], 8, p.d.lazy_recheck_s) and pulls(
        p
    ) == []
    if sig == "late":
        p.sign("r1", c, 4, 4)
        assert pulls(p) == []  # signed now, still held: its rank has room
    room(p, free=5, held=1, held_pages=8)
    assert [m["source"]["pages"] for m in pulls(p)] == (
        [[0, 1, 2, 3], [4, 5, 6, 7]] if sig == "late" else [[0, 1, 2, 3]]
    )
    assert p.plan("r1")["tasks"] == []
    if sig == "never":
        p.tick(p.d.sig_wait_s + 0.1)
        assert p.seg(c, 4) is None and p.d.counts["lazy_sig_timeout"] == 1


def test_a_held_segment_whose_sig_never_comes_is_given_up_as_a_pre_copy_check_would():
    """Its writer's sig refused or lost: held, nothing would ever check it, and every next turn that reads it would
    wait for the sig. sig_wait_s after the decode ended it is given up (sig_timeout, its unit void), as the check of a
    pre-copy would -- and with its end the signed head no other end reaches (I18): the rank holds nothing more."""
    p = pool()
    c = chain("r1", 8)
    p.lookup("r1", c)
    b, _ = p.bind("r1", 0)
    p.sign("r1", c, 0, 4)  # blocks 4-7: never signed
    if b.get("write"):
        p.win("r1", b["write"])
    p.handoff("r1", c, 0)
    p.gen_end("r1", 0, generation=1, pages={"1": list(range(8))})
    room(p, free=50, held=1, held_pages=8)
    p.tick(p.d.sig_wait_s / 2)
    assert p.seg(c, 4) is not None and not p.d.counts.get("lazy_sig_timeout")
    p.tick(p.d.sig_wait_s)
    assert (
        p.seg(c, 4) is None
        and p.d.counts["lazy_sig_timeout"] == 1
        and p.d.counts.get("void_tail_sig_timeout")
    )
    assert p.seg(c, 0) is None and p.plan("r1")["left"] == 0 and pulls(p) == []


@pytest.mark.parametrize("ablate", [(), ("I31",)])
def test_a_chain_no_arena_takes_whole_waits_whole(ablate):
    """28 blocks (56 grains) for m0's 64, the window holding 14 of them, and nothing evictable (a held chain is never
    given up): nothing of it is pulled -- it waits, held, counted --, where one segment at a time (I31 ablated) lands
    the first six and leaves it half landed, the rest with nowhere to go."""
    p = Pool(ablate, gen_writeback="pull_lazy", pullers=("m0",), quiet_s=0.0, segments=1, gps=64)
    finished(p, "r1", n=28)
    room(p, free=5, held=1, held_pages=28)
    if ablate:
        assert (
            len(pulls(p)) == 6
            and p.d.counts.get("pull_no_room")
            and not p.d.counts.get("pull_chains_reserved")
        )
    else:
        assert (
            pulls(p) == []
            and p.d.counts["pull_chain_waits"] >= 1
            and p.d.stats()["pull_reserved_pages"] == 0
        )
        assert p.seg(chain("r1", 28), 0).owner == "gen" and p.d.counts["lazy_pull_chains"] == 1


def test_a_held_chain_is_never_given_up_for_room():
    """The room valve takes the oldest unit still landing -- never one whose parts its rank holds in pull_lazy: no
    "no room" path drops held pages (a pull waits for host eviction instead)."""
    lazy, eager = pool(), Pool(gen_writeback="pull", pullers=("m0",), quiet_s=0.0)
    for p in (lazy, eager):
        finished(p, "r1")
    arenas = [a for (m, _), a in lazy.d.arenas.items() if m == "m0"]
    assert (
        lazy.d._void_for_room("other", arenas) is False and lazy.d.counts.get("void_room") is None
    )
    assert eager.d._void_for_room("other", [a for (m, _), a in eager.d.arenas.items() if m == "m0"])


def test_a_next_turn_read_from_a_held_chain_counts_as_a_lazy_read():
    p = pool()
    c = finished(p, "r1")
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    assert b["gen_reads"] and p.d.counts["lazy_read_blocks"] == 8
    assert p.d.stats()["lazy_reads"] == {"blocks": 8, "bytes": 8 * PAGE}


@pytest.mark.parametrize("mode", ("d2h", "pull", "pull_lazy"))
def test_every_hello_answer_names_the_write_back_mode(mode):
    """A generation rank whose own TRTLLM_KV_POOL_GEN_WRITEBACK differs refuses to start (gen_side): a pull_lazy
    directory would never hear a d2h rank's room, and never pull from it."""
    p = Pool(gen_writeback=mode)
    for role, machine in (("gen", "m1"), ("ctx", "m0")):
        a, _ = p.ask(
            {
                "op": "hello",
                "peer": f"{role}7",
                "role": role,
                "machine": machine,
                "instance": "g",
                "rank": 7,
                "numa": 0,
                "fingerprint": FP,
            }
        )
        assert (a["status"], a["gen_writeback"]) == ("ok", mode)


@pytest.mark.parametrize("ablate", [("I23",), ("I24",), ("I25",), ("I26",)])
def test_each_lazy_ablation_does_what_it_says(ablate):
    p = pool(ablate, plan_due_s=1.0)
    c = finished(p, "old")
    p.t += 1.0
    finished(p, "new", first_page=10)
    if ablate == ("I23",):  # pulled at gen_end, the room never asked
        assert sorted(m["rid"] for m in pulls(p)) == ["new", "new", "old", "old"]
    elif ablate == ("I24",):  # released at gen_end though still the rank's
        rows = [
            r[1:3] for d, m, _ in p.box if d == "gen0" and m["op"] == "landed" for r in m["tasks"]
        ]
        assert [0, 4] in rows and p.seg(c, 0).owner == "gen"
    else:
        room(p, free=9, held=2, held_pages=24)  # 11 pages to free, 12 a chain: one chain's worth
        if ablate == ("I26",):
            assert {m["rid"] for m in pulls(p)} == {"new"}  # the newest first
        else:
            p.t += 2.0
            p.tick(0.0)  # short past a plan's due time: dropped instead of waiting
            assert p.d.counts.get("void_tail_lazy_lag") and p.seg(c, 0) is None


@pytest.mark.parametrize("keep", [False, True])
def test_keep_on_gen_takes_a_short_rank_s_held_chains_oldest_first_by_the_pool_s_lru(keep):
    """`keep_on_gen`: a held chain is the pool's like its ends -- marked held, then demoting
    once selected -- and its age is its end's place in the pool's one LRU. "old" ended first but a lookup read its
    end since: by the LRU it is the youngest, so a short rank's two chains to free are "mid" and "new". Without the
    option: by when the decodes ended, "old" and "mid". (Its FA low water at 20 pages, no band: two chains of 8.)"""
    p = pool(keep_on_gen=keep, **(keep_marks(20, 0) if keep else {}))
    for i, rid in enumerate(("old", "mid", "new")):
        finished(p, rid, first_page=10 * i)
        p.t += 1.0
    p.lookup("reader", chain("old", 8))  # a real use of old's end
    p.t += 1.0
    assert [p.d.keep_mark(r) for r in ("old", "mid", "new")] == ["held"] * 3
    room(p, free=5, held=3, held_pages=24)
    pulled = sorted({m["rid"] for m in pulls(p)})
    assert pulled == (["mid", "new"] if keep else ["mid", "old"])
    assert {r: p.d.keep_mark(r) for r in ("old", "mid", "new")} == {
        r: "demoting" if r in pulled else "held" for r in ("old", "mid", "new")
    }
    st = p.d.stats()
    assert ("keep_on_gen" in st) == keep
    if keep:
        assert (st["keep_on_gen"]["held"], st["keep_on_gen"]["demoting"]) == (1, 2)


def keep_marks(low_pages: float, band_pages: float) -> dict:
    """keep_on_gen's watermark options at `low_pages` and a band of `band_pages` FA pages of `room`'s 100."""
    return {"keep_low_water_share": low_pages / 100, "keep_early_band_share": band_pages / 100}


def test_keep_on_gen_s_band_takes_one_chain_a_step_and_its_low_water_as_many_as_it_takes():
    """`keep_on_gen`: the FA marks are bytes -- 10 pages of low water, a 20-page band above. A report in the band
    (15 free) takes one chain at once and one more a step later (the instance's step), up to the band's top (two
    chains of 8 pages: 31 free); a report under the low water (2 free, of a rank with three held) takes as many as
    bring it back above it at once: one -- the band's two count, not yet in a report."""
    p = pool(keep_on_gen=True, **keep_marks(10, 20))
    for i, rid in enumerate(("a", "b", "c", "d")):
        finished(p, rid, first_page=10 * i)
        p.t += 1.0
    room(p, free=15, held=4, held_pages=32)
    assert sorted({m["rid"] for m in pulls(p)}) == ["a"] and p.d.counts.get("keep_band_chains") == 1
    p.tick(0.0)
    assert p.d.counts.get("keep_band_chains") == 1  # (the same step: nothing more)
    p.tick(p.d.precopy_step_s)
    assert p.d.counts.get("keep_band_chains") == 2 and sorted({m["rid"] for m in pulls(p)}) == [
        "a",
        "b",
    ]
    p.tick(10 * p.d.precopy_step_s)
    assert p.d.counts.get("keep_band_chains") == 2  # (the band's top: two chains)
    room(p, free=2, held=4, held_pages=32)
    assert p.d.counts.get("keep_low_chains") is None  # (a, b still count: 2 + 16 >= 10)
    st = p.d.keep_stats()
    assert (st["episodes"], st["band_chains"], st["demoted_chains"], st["dropped_chains"]) == (
        1,
        2,
        2,
        0,
    ), st
    p2 = pool(keep_on_gen=True, **keep_marks(10, 20))
    for i, rid in enumerate(("a", "b", "c", "d")):
        finished(p2, rid, first_page=10 * i)
    room(p2, free=2, held=4, held_pages=32, need=0)
    assert p2.d.counts.get("keep_low_chains") == 1 and not p2.d.counts.get("keep_band_chains")


def test_a_tick_finds_the_host_tail_once_for_every_short_rank(monkeypatch):
    """(c) One run's ticks were 98 % `_lazy_check` -- each of 32 ranks with a room finding the host LRU's oldest end
    again (171,138 scans, 2.77 M heap pops in 486 ticks). That count here: 32 generation ranks, 3,328 held chains,
    every rank short of room under keep's low water: a tick looks at the host LRU's heaps once (its puller arena's
    top found once), not once a rank (before: 32 a tick)."""
    import time

    import directory_fakes as dfk

    p = pool(
        keep_on_gen=True, segments=1536, debug=False, **keep_marks(10, 20)
    )  # (no invariant pass a message)
    for r in range(2, 32):
        p.ask(
            {
                "op": "hello",
                "peer": f"gen{r}",
                "role": "gen",
                "machine": "m1",
                "instance": "g",
                "rank": r,
                "numa": 0,
                "fingerprint": FP,
                "gen_source": dfk.GEN_SOURCE,
            }
        )
    per = 104
    for r in range(32):
        for i in range(per):
            finished(p, f"r{r}x{i}", n=4, gen=r, first_page=4 * i)
            p.t += 0.001
    for r in range(32):  # (every rank short at once: its chains were all held when it reported)
        room(p, gen=r, free=2, held=per, held_pages=4 * per)
    held = sum(len(h) for h in p.d._lazy_held.values())
    assert len(p.d._room) == 32 and p.d.counts.get("keep_episodes") == 32 and held >= 3000, held
    tops = []
    heap_top = kd.Directory._heap_top
    monkeypatch.setattr(
        kd.Directory,
        "_heap_top",
        lambda self, a, **kw: (tops.append(a.key), heap_top(self, a, **kw))[1],
    )
    took = []
    for _ in range(3):
        tops.clear()
        t0 = time.perf_counter()
        p.tick(p.d.precopy_step_s)
        took.append(time.perf_counter() - t0)
        assert len(tops) == len(set(tops)) <= len(p.d.arenas), len(
            tops
        )  # (each arena's top once a tick)
    print(
        f"\n[host tail] {held} held chains on 32 ranks: a tick {min(took) * 1e3:.1f} ms, "
        f"{p.d.counts['host_tail_scans']} scans in all"
    )


def _keep_two_classes(urgent_first: bool):
    """Rank 0 holds chains a-d (8 pages each); a report in keep's early band takes a (background), one under its low
    water takes more (urgent) -- with every pull held back meanwhile (the rank's egress bucket emptied), so they all
    wait queued."""
    p = pool(keep_on_gen=True, pull_urgent_first=urgent_first, **keep_marks(30, 20))
    for i, rid in enumerate(("a", "b", "c", "d")):
        finished(p, rid, first_page=10 * i)
        p.t += 1.0
    p.d.egress._b["g/0"] = [0.0, p.t]  # (nothing in the bucket: no pull goes yet)
    room(p, free=40, held=4, held_pages=32)  # (in the band, 30-50 free: a, background)
    room(p, free=2, held=4, held_pages=32)  # (under the low water, 30: b, c, d, urgent)
    return p


def test_with_pull_urgent_first_a_low_waters_pulls_go_before_the_bands_and_the_band_takes_only_slack():
    """pull_urgent_first (TRTLLM_KV_POOL_PULL_URGENT_FIRST=1; off by default; E: P 12 GB/s with strict priority):
    under a low water an admission needs the room -- those chains' pulls go first, on every rank, before the early
    band's (keep's background); the band takes the gen GPU's egress only while the bucket stays 3/4 full (urgent:
    1/2), and a bind's gen read never waits for either. Off: one queue, in the order taken (the band's a first)."""
    for urgent_first in (False, True):
        p = _keep_two_classes(urgent_first)
        assert pulls(p) == []
        burst = p.d.egress.burst
        p.d.egress._b["g/0"] = [
            0.70 * burst,
            p.t,
        ]  # (between 1/2 and 3/4 of the burst after one 4 MiB pull)
        p.tick(0.0)
        first = [m["rid"] for m in pulls(p)]
        if not urgent_first:
            assert first and first[0] == "a"  # (one queue: the band's chain went first)
            continue
        assert first and "a" not in first and set(first) <= {"b", "c", "d"}, (
            first
        )  # (urgent only, on 70 %)
        assert p.d.counts["pull_urgent_chains"] >= 1
        p.d.egress._b["g/0"] = [float(burst), p.t]  # (a full bucket: slack)
        n = len(pulls(p))
        p.tick(0.0)
        assert "a" in [m["rid"] for m in pulls(p)[n:]]  # (the band's pulls on slack)
        p.d.egress._b["g/0"] = [
            0.0,
            p.t,
        ]  # (empty: no pull goes) -- and a bind of a held chain reads at once
        c2 = chain("b", 12, chain("b", 8))
        p.lookup("r9", c2)
        b, _ = p.bind("r9", 8)
        assert b["status"] == "ok" and b["wait"] is None and b["gen_reads"], b


def test_pull_urgent_first_off_plans_byte_for_byte_as_before():
    """Off (the default): the planners' messages are the earlier ones, byte for byte -- the directory world's plan
    worlds (pull_every_event, lazy), seeds 0 and 1: their sha256 recorded then (the move bridge on, as it was then:
    its own switch since)."""
    import hashlib

    import test_kv_pool_directory_world as tw

    want = {
        ("pull_every_event", 0): (3225, "6533a66e056f3ec7"),
        ("pull_every_event", 1): (2921, "7be8bd2036e4426d"),
        ("lazy", 0): (3441, "5db27790c74f7617"),
        ("lazy", 1): (3310, "fd76a14d9875f59e"),
    }
    for (kind, seed), (n, digest) in want.items():
        world = tw.PLAN_WORLDS[kind]
        msgs = tw._plans(
            seed=seed, **dict(world, options=dict(world.get("options", {}), move_bridge=True))
        )
        h = hashlib.sha256()
        for dest, msg, payload in msgs:
            h.update(dest.encode())
            h.update(msg.encode())
            h.update(payload)
        assert (len(msgs), h.hexdigest()[:16]) == (n, digest), (kind, seed)
