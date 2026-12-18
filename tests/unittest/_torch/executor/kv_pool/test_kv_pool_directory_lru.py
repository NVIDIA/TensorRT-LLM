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
"""The pool's one LRU (kv_pool/directory.py): with no room in any candidate
arena the pool's oldest evictable unit goes, whichever candidate it is in (I40); a pull lands on its source rank's
own machine only when no other machine has free room for it, before any eviction -- the old rule, pull_source_rule
evict: only when no other machine can take it, even by evicting (I41); the stats line's per-arena eviction ages and
inflow, the per-machine pull inflow, the duplicate counters; the smoke's arena cap; the context ranks' host_prefix
question; a context rank's writes that find no room giving up the oldest still-landing unit there (I56).
The randomized directory world checks both rules on every seed (its LRU world)."""

__extra_import_path__ = ["."]

from types import SimpleNamespace

import pytest
from directory_fakes import FP, Pool, chain, kd, kp

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES
GIB = 1 << 30


def handed(p: Pool, rid: str, n: int = 8, gen: int = 0, base: bytes = b"") -> bytes:
    c = chain(rid, n, base)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen)
    return c


def pulls(p: Pool, dest: str):
    return [(m, pl) for d, m, pl in p.box if d == dest and m["op"] == "pull"]


def landed(p: Pool, order: dict, peer: str):
    return p.send(
        {
            "op": "landed",
            "peer": peer,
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
            "mover": peer[3:],
        }
    )


def pool(**options) -> Pool:
    options.setdefault("quiet_s", 0.0)
    return Pool(gen_writeback="pull", **options)


# ---------------------------------------------------------------------------------------------------------------
# 1. the pool's one LRU (I40)


class _Arena:  # a candidate as `_evict_oldest` sees it: its key, machine and free grains
    def __init__(self, machine: str, free: int = 0):
        self.key, self.machine, self.free = (machine, 0), machine, free


class _Win:  # (no host copy: what an eviction of the stand-in frees is the test's)
    host = None


class _Unit:  # (its place in the LRU, `order`, its last use: no small-end demotion without a layout, not demoted)
    def __init__(self, last_use: float):
        self.last_use, self.order, self.win, self.path, self.uid = (
            last_use,
            last_use,
            _Win(),
            [],
            id(self),
        )
        self.demoted = None


@pytest.mark.parametrize(
    "gap, near, first", [(5.0, False, "m0"), (5.0, True, "m1"), (20.0, True, "m0")]
)
def test_the_pools_oldest_goes_first_and_pull_near_only_breaks_a_near_tie(gap, near, first):
    """Neither candidate has room. The oldest unit at the top of either heap goes first -- m0's, `gap` s older than
    m1's -- one unit at a time until one has room. With pull_near (m1 the source rank's own machine, weight 4) its
    tier decides only among tops within lru_near_s (10 s) of the oldest: m1's at 5 s, m0's at 20 s."""
    d = kd.Directory(FP)
    m0, m1 = _Arena("m0"), _Arena("m1")
    tops = {m0.key: [_Unit(100.0), _Unit(130.0)], m1.key: [_Unit(100.0 + gap), _Unit(140.0)]}
    order = []
    d._heap_top = lambda a: tops[a.key][0] if tops[a.key] else None

    def evict(a, cands=(), unit=None):
        assert unit is tops[a.key][0]
        order.append(a.machine)
        tops[a.key].pop(0)
        a.free += 4  # each unit frees 4 grains: two evictions in one arena make room for 8
        return True

    d._evict_one = evict
    got = d._evict_oldest([(m0, 1.0), (m1, 4.0 if near else 1.0)], 8, near)
    assert order[0] == first and got.free >= 8 and order.count(got.machine) == 2, order
    assert d.counts["evict_lru_choices"] == len(order)


class _Host:
    def __init__(self, arena: _Arena):
        self.arena = arena


class _Seg:  # (one end's own: what `_own` returns of its unit)
    def __init__(self, arena: _Arena, uid: int):
        self.host, self.units = _Host(arena), {uid}


def test_a_parent_an_eviction_left_a_leaf_is_the_next_to_go():
    """C (m0) is the oldest top; evicting it leaves its parent P -- older still, its grains in m1 -- a leaf, pushed
    into m1's heap, m1's top now. The next eviction takes P, not X (m1's top before, younger): the tops are taken again
    in every arena an eviction pushed into, not only the evicted unit's."""
    d = kd.Directory(FP)
    m0, m1 = _Arena("m0"), _Arena("m1")
    parent, child, x = _Unit(90.0), _Unit(100.0), _Unit(120.0)
    parent.path, parent.end, parent.seq = [_Seg(m1, parent.uid)], 4, 1
    tops = {m0.key: [child], m1.key: [x]}
    order = []
    d._heap_top = lambda a: tops[a.key][0] if tops[a.key] else None

    def evict(a, cands=(), unit=None):
        assert unit is tops[a.key][0]
        order.append(unit)
        tops[a.key].pop(0)
        if unit is child:  # (as `_void` does: the parent is a leaf now, back in its arenas' heaps)
            tops[m1.key].insert(0, parent)
            d._push(parent)
        a.free += 4
        return True

    d._evict_one = evict
    d._evict_oldest([(m0, 1.0), (m1, 1.0)], 8, False)
    assert order[:2] == [child, parent], [u.last_use for u in order]


# ---------------------------------------------------------------------------------------------------------------
# 2. a pull's source machine last (I41)


@pytest.mark.parametrize("ablate", [(), ("I41",)])
def test_a_pull_lands_off_its_source_machine_though_the_source_has_more_room(ablate):
    """Both machines' movers pull; m1 -- the source rank's own machine (its HBM read by NIC loopback) -- has more
    free grains than m0, which also holds the request's window. The pull lands on m0 (pull_off_source); I41 ablated,
    by free grains alone, on m1."""
    p = pool(ablate=ablate, pullers=("m0", "m1"))
    c = handed(p, "r1")
    assert p.d.arenas[("m1", 0)].free > p.d.arenas[("m0", 0)].free
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    dest = {m["machine"] for m, _ in pulls(p, "mv:m0") + pulls(p, "mv:m1")}
    assert dest == ({"m1"} if ablate else {"m0"}), dest
    counts = p.d.counts
    assert (
        counts.get("pull_on_source", 0) == (2 if ablate else 0)
        and counts.get("pull_off_source", 0) == (0 if ablate else 2)
        and not counts.get("pull_source_fallback")
    )
    assert c


def test_a_chain_no_other_machine_can_take_lands_on_its_source_machine():
    """m0 holds a first chain's room whole (its reservation: nothing there is evictable); the next chain fits nowhere
    else -- it lands on its source rank's machine, counted (pull_source_fallback)."""
    p = pool(pullers=("m0", "m1"))
    handed(p, "r1", n=46)  # (m0: 128 grains, its window 14 and its chain 92 of them)
    p.gen_end("r1", generation=3, pages={"1": list(range(100, 146))})
    assert {m["machine"] for m, _ in pulls(p, "mv:m0") + pulls(p, "mv:m1")} == {"m0"}
    p.box.clear()
    handed(
        p, "r2", n=8, gen=1
    )  # (another rank: its pulls do not queue behind r1's; its window takes 14 of
    assert p.d.arenas[("m0", 0)].free < 16  # m0's 22 free grains, its chain needs 16)
    p.gen_end("r2", gen=1, generation=3, pages={"1": list(range(200, 208))})
    assert {m["machine"] for m, _ in pulls(p, "mv:m0") + pulls(p, "mv:m1")} == {"m1"}
    assert p.d.counts["pull_source_fallback"] == 1 and p.d.counts["pull_on_source"] == 2


@pytest.mark.parametrize("rule", ["room", "evict"])
def test_a_pull_takes_its_source_machines_free_room_before_any_eviction(rule):
    """A case where the one generation machine's arena stayed empty while the context machines evicted
    steadily: m0 has 8 free grains and an evictable end, m1 -- the source rank's machine -- is empty. room: the
    chain lands on m1, nothing is evicted (pull_source_fallback); evict (the old rule): m0 evicts its end for it."""
    p = pool(pullers=("m0", "m1"), pull_source_rule=rule)
    handed(p, "r1", n=46)  # (m0: 128 grains, its window 14 and its chain 92 of them)
    p.gen_end("r1", generation=3, pages={"1": list(range(100, 146))})
    for _ in range(3):  # (its pulls at P: a tick or two for the rest)
        for m, _ in pulls(p, "mv:m0"):
            landed(p, m, "mv:m0")
        p.box.clear()
        p.tick(0.1)
    assert p.unit(chain("r1", 46), 46).pending == 0
    handed(p, "r2", n=8, gen=1)  # (its window takes 14 of m0's 22 free grains; its chain needs 16)
    p.gen_end("r2", gen=1, generation=3, pages={"1": list(range(200, 208))})
    dest = {m["machine"] for m, _ in pulls(p, "mv:m0") + pulls(p, "mv:m1")}
    counts = p.d.counts
    if rule == "room":
        assert (
            dest == {"m1"}
            and not counts.get("evicted_local")
            and counts["pull_source_fallback"] == 1
        )
        st = p.d.stats()
        assert (
            st["machines"]["m1"]["loopback_bytes"]
            == st["machines"]["m1"]["pull_bytes"]
            == 16 * kp.GRAIN_BYTES
        )
        assert (
            st["machines"]["m1"]["loopback_share"] == 1.0
            and st["machines"]["m0"]["loopback_share"] == 0.0
        )
        assert st["pull_loopback_share"] == pytest.approx(8 / (46 + 8), abs=1e-4)
    else:
        assert (
            dest == {"m0"}
            and counts["evicted_local"] == 1
            and not counts.get("pull_source_fallback")
        )
    with pytest.raises(ValueError):
        pool(pull_source_rule="nearest")


def test_with_rule_never_no_pull_lands_on_its_source_machine():
    """pull_source_rule never (NIC loopback pulls are excluded; correctness first): the
    setup of the fallback test above -- m0 holds r1's room whole, r2's chain fits
    nowhere else -- r2 is not pulled onto m1, its source rank's machine: it waits (pull_source_excluded), and no pull
    lands on its source. With pull_near (its source machine first) the rule is refused."""
    p = pool(pullers=("m0", "m1"), pull_source_rule="never")
    handed(p, "r1", n=46)  # (m0: 128 grains, its window 14 and its chain 92 of them)
    p.gen_end("r1", generation=3, pages={"1": list(range(100, 146))})
    assert {m["machine"] for m, _ in pulls(p, "mv:m0") + pulls(p, "mv:m1")} == {"m0"}
    p.box.clear()
    handed(p, "r2", n=8, gen=1)
    assert p.d.arenas[("m0", 0)].free < 16
    p.gen_end("r2", gen=1, generation=3, pages={"1": list(range(200, 208))})
    p.tick(0.1)
    assert not [m for m, _ in pulls(p, "mv:m0") + pulls(p, "mv:m1") if m["machine"] == "m1"]
    counts = p.d.counts
    assert counts.get("pull_source_excluded", 0) >= 1 and not counts.get("pull_on_source")
    assert not counts.get("pull_source_fallback") and counts.get("pull_off_source", 0) >= 1
    assert p.d.stats()["machines"]["m1"]["loopback_bytes"] == 0
    with pytest.raises(ValueError, match="pull_near"):
        pool(pull_source_rule="never", pull_near=True)


def test_a_pull_waits_for_a_busy_machine_rather_than_land_on_its_source():
    """m0's pulls in flight are at its cap (pull_inflight_bytes): the next chain waits for it -- m1, its source
    rank's machine, is not offered meanwhile (pull_source_waits) -- and lands on m0 once m0's pull landed."""
    p = pool(pullers=("m0", "m1"), pull_inflight_bytes=4 << 20)
    handed(p, "r1", n=4)
    p.gen_end("r1", generation=3, pages={"1": list(range(100, 104))})
    first = pulls(p, "mv:m0")
    assert len(first) == 1 and not pulls(p, "mv:m1")
    p.box.clear()
    handed(p, "r2", n=4)
    p.gen_end("r2", generation=3, pages={"1": list(range(200, 204))})
    assert not pulls(p, "mv:m0") and not pulls(p, "mv:m1") and p.d.counts.get("pull_source_waits")
    landed(p, first[0][0], "mv:m0")
    p.tick(0.0)
    assert [m["rid"] for m, _ in pulls(p, "mv:m0")] == ["r2"] and not pulls(p, "mv:m1")


# ---------------------------------------------------------------------------------------------------------------
# 3. the stats line


def test_the_stats_line_shows_each_arenas_eviction_ages_inflow_and_the_pull_inflow_per_machine():
    p = pool(pullers=("m0",), segments=1, gps=64)
    st = p.d.stats()
    assert st["arenas"]["m0/0"]["evict_p50_s"] is None and st["arenas"]["m0/0"]["fill"] == 0.0
    assert st["pull_inflow_Bps"] == {}
    for i in range(4):
        p.t = 100.0 + 10 * i
        c = handed(p, f"r{i}", n=12)
        p.gen_end(f"r{i}", generation=3, pages={"1": list(range(100 * i, 100 * i + 12))})
        for m, _ in pulls(p, "mv:m0"):
            landed(p, m, "mv:m0")
        p.box.clear()
    p.t = 200.0
    st = p.d.stats()
    a = st["arenas"]["m0/0"]
    assert p.d.counts.get("evicted_local") and a["evict_p50_s"] >= a["evict_p10_s"] > 0, a
    assert a["inflow_Bps"] > 0 and 0 < a["fill"] <= 1 and st["pull_inflow_Bps"]["m0"] > 0, st[
        "pull_inflow_Bps"
    ]
    assert (
        p.d.stats()["arenas"]["m0/0"]["inflow_Bps"] == 0
    )  # (per second since the last line: nothing since)
    assert c


def test_an_arena_cap_reserves_what_is_past_it():
    """arena_cap_gib (TRTLLM_KV_POOL_ARENA_CAP_GIB, a smoke's pressure): each host arena hands out at most that
    much; the rest is reserved at its export."""
    cap = 40 * kp.GRAIN_BYTES / GIB
    p = Pool(arena_cap_gib=cap, segments=2, gps=64)
    a = p.d.arenas[("m0", 0)]
    assert a.usable == 40 and a.free == 40 and p.d.counts["arena_capped_grains"] == 2 * (128 - 40)
    st = p.d.stats()["arenas"]["m0/0"]
    assert st["reserved"] == 88 and st["free"] == 40 and st["fill"] == 0.0


# ---------------------------------------------------------------------------------------------------------------
# 4. what the pool holds twice


def inflight(p):
    """dup_ctx_inflight_bytes without its by_reason (checked: it adds up to the total)."""
    out = dict(p.d.dup_ctx_inflight_bytes())
    by = out.pop("by_reason")
    assert set(by) == set(kd.KEEP_REASONS) | {"win"} and sum(by.values()) == out["total"], by
    return out


def test_a_bound_request_counts_the_host_blocks_it_loaded_until_its_hand_off():
    p = Pool()
    c = chain("s", 8)
    p.turn("r1", c)
    assert inflight(p) == {"total": 0}
    c2 = chain("s", 12, c)
    p.lookup("r2", c2)
    b, _ = p.bind("r2", 8)
    win = p.unit(c, 8).win.pages * p.d.win_grains * kp.GRAIN_BYTES
    want = 8 * p.d.fa_page_bytes + win
    assert inflight(p) == {"ctx0": want, "total": want}
    by = p.d.dup_ctx_inflight_bytes()["by_reason"]
    assert (by["moving"], by["win"]) == (
        8 * p.d.fa_page_bytes,
        win,
    )  # private to the end it continues: it moves
    p.load_done("r2", b["grant"])
    assert inflight(p)["total"] == want  # its HBM still holds them: until its hand-off
    p.sign("r2", c2, 8, 4)
    p.win("r2", b["write"])
    p.handoff("r2", c2, 8)
    assert inflight(p) == {"total": 0}


def test_why_a_loaded_host_segment_stays_on_the_host_while_its_request_is_in_flight():
    """Directory._keep_reason, the split of dup_ctx_inflight (and the bind's bind_keep_<reason>_blocks): the request
    moving it, copy mode, the chain kept inclusive, a tail bind, another request moving it, users that are all the
    continued end's predecessors (its successor supersedes them once it landed), another end's use, none (private)."""
    d = Pool().d
    e1 = SimpleNamespace(uid=1, parent=None)
    e2 = SimpleNamespace(uid=2, parent=e1)  # the end the request continues, e1 its predecessor
    req = SimpleNamespace(rid="r3", mode="unique")
    seg = SimpleNamespace(move_by=None, units={2})

    def reason(**kw):
        return d._keep_reason(req, e2, seg, kw.get("inclusive", False), kw.get("tail", False))

    assert reason() == "private"
    seg.move_by = "r3"
    assert reason() == "moving"
    seg.move_by = "r9"
    assert (
        reason() == "moving_other"
        and reason(inclusive=True) == "inclusive"
        and reason(tail=True) == "tail_bind"
    )
    seg.move_by, seg.units = None, {1, 2}
    assert reason() == "ancestor"
    seg.units = {1, 2, 7}  # another end, off the continued end's line, uses it too
    assert reason() == "shared"
    req.mode = "copy"
    assert reason() == "copy_mode"
    assert set(kd.KEEP_REASONS) == {
        "moving",
        "copy_mode",
        "inclusive",
        "tail_bind",
        "moving_other",
        "ancestor",
        "shared",
        "private",
    }


def test_a_load_is_move_bind_counts_the_host_blocks_it_does_not_move_by_reason():
    p = Pool(load_is_move=True)
    c = chain("s", 8)
    p.turn("r1", c)
    c2 = chain("s", 12, c)
    p.lookup("r2", c2)
    p.bind("r2", 8)
    assert not any(
        k.startswith("bind_keep_") for k in p.d.counts
    )  # it moves: private to the end it continues
    c3 = chain("s", 12, c)
    p.lookup("r3", c3)  # a second request on the same end, while r2 moves its rows
    p.bind("r3", 8)
    assert p.d.counts["bind_keep_moving_other_blocks"] == 8


def test_an_old_ends_window_counts_while_its_successor_lands():
    p = Pool()
    c = chain("s", 8)
    p.turn("r1", c)
    c2 = chain("s", 12, c)
    p.prefill("r2", c2, hit=8)
    p.handoff("r2", c2, 8)
    assert p.unit(c2, 12).pending and p.unit(c2, 12).source is p.unit(c, 8)
    win = p.unit(c, 8).win.pages * p.d.win_grains * kp.GRAIN_BYTES
    assert p.d.dup_old_end_win_bytes() == {"bytes": win, "ends": 1}
    p.land_all("r2")
    assert p.unit(c, 8) is None and p.d.dup_old_end_win_bytes() == {
        "bytes": 0,
        "ends": 0,
    }  # superseded


def test_a_decoding_rank_counts_blocks_another_gen_rank_owns():
    """r0's blocks are its gen rank 0's (not landed); r1 continues r0's chain, reads them from rank 0's HBM and is
    handed to rank 1: while r1 decodes, rank 1 holds blocks rank 0 owns -- two gen copies."""
    p = Pool()
    c0 = handed(p, "r0", n=8, gen=0)
    p.gen_end("r0", generation=3, pages={"1": list(range(10, 18))})
    c1 = chain("s", 12, c0)
    p.lookup("r1", c1)
    b, _ = p.bind("r1", 8)
    assert sum(r[1] for r in b["gen_reads"]) == 8, b
    p.load_done("r1", b["grant"])
    p.sign("r1", c1, 8, 4)
    p.win("r1", b["write"])
    p.handoff("r1", c1, 8, gen=1)
    assert p.d.dup_gen_gen_bytes() == {"g/1": 8 * p.d.fa_page_bytes}
    p.gen_end("r1", gen=1)
    assert p.d.dup_gen_gen_bytes() == {}


# ---------------------------------------------------------------------------------------------------------------
# 5. host_prefix: how much of a chain the pool holds now (a context rank's reuse-tree duplicate counter)


def test_host_prefix_answers_the_leading_blocks_the_pool_holds_now():
    p = Pool()
    c = chain("s", 8)
    p.turn("r1", c)
    c2 = chain("s", 12, c)
    other = chain("z", 4)
    age = p.unit(c, 8).last_use
    p.t += 5
    a, _ = p.ask({"op": "host_prefix", "peer": "ctx0", "lengths": [8, 12, 4]}, c + c2 + other)
    assert (
        a["status"] == "ok" and a["host"] == [8, 8, 0] and p.unit(c, 8).last_use == age
    )  # (no age touched)
    a, _ = p.ask(
        {"op": "host_prefix", "peer": "ctx0", "lengths": [8, 4]}, c
    )  # the hashes do not add up
    assert a["status"] == "refused"
    a, _ = p.ask({"op": "host_prefix", "peer": "ctx0", "lengths": [1] * 65}, c[:H] * 65)
    assert a["status"] == "refused" and p.d.counts["host_prefix_refused"] == 2
    assert p.d.counts["host_prefix_queries"] == 1 and p.d.counts["host_prefix_chains"] == 3


# ---------------------------------------------------------------------------------------------------------------
# 5. small-end demotion (off by default; the world: test_kv_pool_directory_placement.py)


@pytest.mark.parametrize("demote_s", [300.0, 0.0])
def test_a_small_end_goes_before_an_older_deep_one_and_keeps_its_real_age(demote_s):
    """m0 holds two windows. A deep end (12 blocks, 48 tokens) and, 3 s later, a small one (4 blocks: under
    demote_small_tokens 32) are registered; a third window needs room. Demoted by 300 s, the small end goes first,
    counted evicted_demoted -- and not evicted_young: its real age, 3 s, is what the stats keep. Off (demote_small_s
    0), the older deep end goes, a young eviction."""
    p = Pool(
        segments=1, gps=32, tokens_per_block=4, demote_small_tokens=32, demote_small_s=demote_s
    )
    deep, small = chain("d", 12), chain("s", 4)
    p.turn("rd", deep)
    p.t += 3.0
    p.turn("rs", small)
    p.t += 3.0
    p.turn("rc", chain("c", 4))  # (its 8 FA grains fit m1's room either way)
    gone = "rs" if demote_s else "rd"
    assert (p.unit(small, 4) is None) == (gone == "rs") and (p.unit(deep, 12) is None) == (
        gone == "rd"
    )
    c = p.d.counts
    assert c.get("evicted_demoted", 0) == (1 if demote_s else 0) and c.get("evicted_young", 0) == (
        0 if demote_s else 1
    )
    assert p.d._evict_ages[-1] == pytest.approx(
        3.0 if demote_s else 6.0
    )  # (the real age, either way)


def test_a_bind_that_resumes_a_demoted_end_is_counted():
    p = Pool(segments=2, gps=64, tokens_per_block=4, demote_small_tokens=32, demote_small_s=300.0)
    small = chain("s", 4)
    p.turn("r1", small)
    assert p.unit(small, 4).order == p.unit(small, 4).last_use - 300.0
    p.t += 5.0
    p.turn("r2", chain("s", 12, small))  # resumes the small end: its next turn
    assert p.d.counts["demoted_reused"] == 1
    deep = p.unit(chain("s", 12, small), 12)
    assert deep.order == deep.last_use  # (12 blocks, 48 tokens: not small)


def test_host_prefix_names_who_else_holds_each_block_and_each_point_s_window():
    """The ledger's owner split: per chain run-length rows over its blocks -- host (where: its machine), gen (a
    generation rank's rows: instance/rank), none -- and, per chain at a point, who holds that point's window: host (an
    end there, its window owned), gen (no window the host owns, the request whose chain ends there still decoding on
    its generation rank), inflight (an end's window still landing), none."""
    p = Pool()
    c = chain("s", 8)
    p.turn("r1", c)  # landed: the host owns its rows and its end's window
    g = chain("g", 8)
    p.lookup("r2", g)
    answer, _ = p.bind("r2", 0)
    p.sign("r2", g, 0, 8)  # its window not landed: its end registers with the window still to come
    p.handoff("r2", g, 0)  # its rows are its generation rank's (not landed); it decodes there
    c2 = chain("s", 12, c)
    a, _ = p.ask(
        {"op": "host_prefix", "peer": "ctx0", "lengths": [8, 12, 8], "windows": [8, 12, 8]},
        c + c2 + g,
    )
    assert a["status"] == "ok" and a["host"] == [8, 8, 0]
    # (the pre-copies landed on the generation machine, m1)
    assert a["owners"] == [
        [[8, "host", "m1"]],
        [[8, "host", "m1"], [4, "none", "unregistered"]],
        [[8, "gen", "g/0"]],
    ]
    assert a["win"] == ["host", "none", "gen"]
    p.gen_end(
        "r2"
    )  # its decode ended: the gen rank keeps no window -- its end's window is still on its way
    a, _ = p.ask({"op": "host_prefix", "peer": "ctx0", "lengths": [8], "windows": [8]}, g)
    assert a["owners"] == [[[8, "gen", "g/0"]]] and a["win"] == ["inflight"]
    a, _ = p.ask(
        {"op": "host_prefix", "peer": "ctx0", "lengths": [4], "windows": [4]}, chain("z", 4)
    )
    assert a["owners"] == [[[4, "none", "unregistered"]]] and a["win"] == [
        "none"
    ]  # held by no one else
    p.d._void(
        p.unit(c, 8), "evicted"
    )  # the pool lets c's rows go: no one else holds them, and why is remembered
    a, _ = p.ask({"op": "host_prefix", "peer": "ctx0", "lengths": [8], "windows": [0]}, c)
    assert a["owners"] == [[[8, "none", "pool_eviction"]]]
    a, _ = p.ask(
        {"op": "host_prefix", "peer": "ctx0", "lengths": [8], "windows": [9]}, c
    )  # a point past the chain
    assert a["status"] == "refused"


def test_host_prefix_names_a_window_a_victim_lender_holds_victim_not_host():
    """An end whose window moved into a victim lender's lent pages (its host copy released: OWNED, no host) is held
    by that lender, not by a host arena: `win` says victim."""
    p = Pool()
    c = chain("s", 8)
    p.turn("r1", c)
    u = p.unit(c, 8)
    h, u.win.host = u.win.host, None  # as victim_landed leaves it: its host copy let go
    p.d._bump(u.win)
    p.d._let_go(h)

    class Lent:
        @staticmethod
        def held(key):
            return object() if key == u.win.key else None

        @staticmethod
        def where(key):
            return ""

        @staticmethod
        def check():  # the directory's debug invariants: nothing of the lender's own is wrong
            return []

    p.d.victims = Lent()
    a, _ = p.ask({"op": "host_prefix", "peer": "ctx0", "lengths": [8], "windows": [8]}, c)
    assert a["status"] == "ok" and a["win"] == ["victim"]


# ---------------------------------------------------------------------------------------------------------------
# 6. the readout's counters


def test_eviction_ages_by_the_clients_clock_leave_the_landings_out():
    """r1's decode ends at 100 s, its pulls land at 105 s (a landing touches its end), and r2 evicts it for room at
    110 s: its age is 5 s by its last touch (evict_p50_s), 10 s by the client's clock (evict_end_p50_s: since its
    last lookup, bind, load_done or decode end)."""
    p = pool(pullers=("m0",), segments=1, gps=64)
    handed(p, "r1", n=12)
    p.gen_end("r1", generation=3, pages={"1": list(range(100, 112))})
    p.t = 105.0
    for m, _ in pulls(p, "mv:m0"):
        landed(p, m, "mv:m0")
    p.t = 110.0
    handed(p, "r2", n=12, gen=1)
    p.gen_end("r2", gen=1, generation=3, pages={"1": list(range(200, 212))})
    a = p.d.stats()["arenas"]["m0/0"]
    assert (
        p.d.counts["evicted_local"] == 1
        and a["evict_p50_s"] == 5.0
        and a["evict_end_p50_s"] == 10.0
    ), a


def test_a_bind_that_waits_is_counted_by_what_it_waits_for():
    """r2 continues r1, whose blocks moved to its generation rank and are not readable yet (no gen_end named its
    pages): the bind waits for a landing gen-owned row (bind_wait_by landing_gen)."""
    p = pool(pullers=("m0",))
    c1 = handed(p, "r1", n=8)
    c2 = chain("r2", 12, c1)
    p.lookup("r2", c2)
    answer, _ = p.bind("r2", 8)
    st = p.d.stats()
    assert answer["wait"] is not None and st["bind_wait_by"] == {"landing_gen": 1}, (
        answer,
        st["bind_wait_by"],
    )
    assert st["demotion"] == {
        "evicted_demoted": 0,
        "demoted_reused": 0,
        "small_tokens": 0,
        "small_s": 0.0,
    }


def test_host_prefix_walks_each_chain_once_and_refuses_more_blocks_than_one_query_holds(
    monkeypatch,
):
    """Its cost on the directory's one serving thread: one walk a chain (the owner rows and the window holder share
    it), and no query past HOST_PREFIX_BLOCKS blocks."""
    p = Pool()
    c = chain("s", 8)
    p.turn("r1", c)
    walks = []
    real = p.d._walk
    monkeypatch.setattr(p.d, "_walk", lambda chain_, n: (walks.append(n), real(chain_, n))[1])
    a, _ = p.ask({"op": "host_prefix", "peer": "ctx0", "lengths": [8, 8], "windows": [8, 4]}, c + c)
    assert a["status"] == "ok" and a["win"] == ["host", "none"] and walks == [8, 8]
    big = kp.HOST_PREFIX_BLOCKS + 1
    a, _ = p.ask(
        {"op": "host_prefix", "peer": "ctx0", "lengths": [big]}, b"\x01" * (big * kp.HASH_BYTES)
    )
    assert a["status"] == "refused" and p.d.counts["host_prefix_refused"] == 1


def test_a_full_host_prefix_query_costs_the_directory_a_fraction_of_a_millisecond():
    """A query of HOST_PREFIX_BLOCKS blocks -- one chain of 12,544 blocks (a 400k-token prompt) and the rest in
    shorter ones -- timed on this CPU (HOST PREFIX line): well
    under the directory's per-message budget, one walk a chain."""
    import time

    p = Pool(debug=False, segments=64, gps=8192, fa_grains=1, win_grains=1, segment_blocks=32)
    long = chain("L", 12544)
    p.turn("r1", long)
    rest = [chain(f"s{i}", 1280) for i in range(3)]
    for i, c in enumerate(rest):
        p.turn(f"r{i + 2}", c)
    chains = [long] + rest
    lengths = [len(c) // kp.HASH_BYTES for c in chains]
    assert sum(lengths) <= kp.HOST_PREFIX_BLOCKS
    msg = {"op": "host_prefix", "peer": "ctx0", "lengths": lengths, "windows": lengths, "tail": 20}
    took = []
    for _ in range(20):
        t0 = time.perf_counter()
        a, _ = p.ask(dict(msg), b"".join(chains))
        took.append(time.perf_counter() - t0)
    assert a["status"] == "ok" and a["host"] == lengths
    took.sort()
    print(
        f"\nHOST PREFIX {sum(lengths)} blocks in {len(chains)} chains: p50 {took[10] * 1e3:.3f} ms, "
        f"max {took[-1] * 1e3:.3f} ms"
    )
    assert took[10] < 5e-3


# ---------------------------------------------------------------------------------------------------------------
# 7. a context rank's writes give way to still-landing units (I56, `ctx_write_valve`: off by default)


def test_by_default_a_window_write_with_no_room_gives_nothing_up():
    """ctx_write_valve is off by default (a behaviour change: a run decides): as before, no window, no new end."""
    p = Pool(segments=1, gps=16)
    landing_turn(p, "r0", chain("a", 8))
    c1 = chain("b", 8)
    answer = p.prefill("r1", c1)
    p.handoff("r1", c1, answer["hit"])
    assert (
        answer["write"] is None
        and p.unit(c1, 8) is None
        and p.d.counts.get("win_no_room_valve_off") == 1
    )
    assert not p.d.counts.get("ctx_write_room_voids")


def landing_turn(p: Pool, rid: str, c: bytes) -> None:
    """A turn handed off whose rows its generation rank still holds (not pre-copied): a unit still landing, its
    window in the context machine's arena (m0)."""
    answer = p.prefill(rid, c)
    p.handoff(rid, c, answer["hit"])
    u = p.unit(c, len(c) // kp.HASH_BYTES)
    assert u is not None and u.pending and u.win.host.machine == "m0"


@pytest.mark.parametrize("ablate", [(), ("I56",)])
def test_a_window_write_with_no_room_gives_up_the_oldest_landing_unit(ablate):
    """m0 holds one window (14 of its 16 grains), r0's, still landing: nothing free, nothing evictable. r1's window
    write gives r0's unit up for room (void_room, ctx_write_room_voids_win) and r1's end registers. I56 ablated: no
    window (win_no_room), no new end (handoff_no_end_win_no_room)."""
    p = Pool(ablate=ablate, segments=1, gps=16, ctx_write_valve=True)
    c0, c1 = chain("a", 8), chain("b", 8)
    landing_turn(p, "r0", c0)
    answer = p.prefill("r1", c1)
    p.handoff("r1", c1, answer["hit"])
    if ablate:
        assert answer["write"] is None and p.unit(c1, 8) is None and p.unit(c0, 8) is not None
        assert (
            p.d.counts.get("win_no_room_valve_off") == 1
            and p.d.counts.get("handoff_no_end_win_no_room") == 1
        )
        return
    assert p.unit(c1, 8) is not None and p.unit(c0, 8) is None
    assert p.d.counts.get("ctx_write_room_voids_win") == 1 and p.d.counts.get("void_room") == 1
    assert not p.d.counts.get("handoff_no_end") and p.d.stats()["ctx_write_room"]["voids"] == 1


def test_a_window_write_never_gives_up_an_end_of_its_own_chain():
    """m0 holds two windows, both still landing: r0's (older) and rx's. r1 continues r0's chain -- its writer signs
    only its new blocks (r0's rows, owned at its lookup, are left out) -- so giving r0 up would leave its hand-off
    no prefix to register on (unsigned_prefix): the valve takes rx's instead, and r1's end registers on r0's rows."""
    p = Pool(segments=1, gps=32, ctx_write_valve=True)
    c0, cx = chain("a", 8), chain("x", 8)
    landing_turn(p, "r0", c0)
    landing_turn(p, "rx", cx)
    c1 = chain("a", 12, c0)
    assert p.lookup("r1", c1)["fa"] == 8
    b, _ = p.bind("r1", 0)
    assert b["write"] is not None and p.unit(c0, 8) is not None and p.unit(cx, 8) is None
    p.sign("r1", c1, 8, 4)
    p.win("r1", b["write"])
    p.handoff("r1", c1, 0, signed_from=8)
    assert p.unit(c1, 12) is not None and not p.d.counts.get("handoff_no_end")


@pytest.mark.parametrize("ablate", [(), ("I56",)])
def test_copy_mode_fa_writes_with_no_room_give_up_the_oldest_landing_unit(ablate):
    """Copy mode: r1's context rank writes its window (14 grains) and its 8 new FA blocks (2 rows of 8 grains) into
    m0, which the landing windows of r0 and r0b fill (28 of 32 grains). The valve gives r0 up for the window, r0b
    for the rows; r1's end registers. I56 ablated: neither its window nor its rows are written (win_no_room, then
    fa_no_room: 8 blocks), no new end."""
    p = Pool(ablate=ablate, segments=1, gps=32, ctx_write_valve=True)
    c0, c0b, c1 = chain("a", 8), chain("a2", 8), chain("b", 8)
    landing_turn(p, "r0", c0)
    landing_turn(p, "r0b", c0b)
    p.lookup("r1", c1)
    b, _ = p.bind("r1", 0, mode="copy")
    if ablate:
        assert b["write"] is None and not b["fa_write"] and p.unit(c0, 8) is not None
        assert (
            p.d.counts.get("fa_no_room_blocks") == 8 and p.d.counts.get("fa_no_room_valve_off") == 1
        )
        p.sign("r1", c1, 0, 8)
        p.handoff("r1", c1, 0)
        assert p.unit(c1, 8) is None and p.d.counts.get("handoff_no_end_win_no_room") == 1
        return
    assert (
        b["write"] is not None
        and len(b["fa_write"]) == 2
        and p.unit(c0, 8) is None
        and p.unit(c0b, 8) is None
    )
    assert (
        p.d.counts.get("ctx_write_room_voids_win"),
        p.d.counts.get("ctx_write_room_voids_fa"),
    ) == (1, 1)
    p.sign("r1", c1, 0, 8)
    p.win("r1", b["write"])
    for t in b["fa_write"]:
        p.send({"op": "copied", "peer": "ctx0", "rid": "r1", "tasks": [t[0]]})
        p.land(t[0])
    p.handoff("r1", c1, 0)
    assert p.unit(c1, 8) is not None and not p.d.counts.get("fa_no_room")
