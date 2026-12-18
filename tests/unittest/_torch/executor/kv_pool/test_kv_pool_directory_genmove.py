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
"""Gen moves (kv_pool/directory.py, pull mode, `gen_move`): a next turn that binds before the last turn's chain
landed reads that end from the rank still holding it; what only that end uses goes along with the load -- never
pulled from there -- and at the turn's exclusive hand-off it is the new rank's, the old rank releasing it. An
inclusive hand-off or a lost turn leaves it where it is, pulled from there."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain, kp

pytestmark = pytest.mark.cpu_only


def pool(**options) -> Pool:
    """Pull mode, m0's mover pulls; the instance quiet the whole time (a wall clock that stands still at the start
    of its quiet part): no pull goes out until a test ends the quiet (`quiet_off`)."""
    options.setdefault("quiet_period_s", 100.0)
    options.setdefault("quiet_s", 99.0)
    return Pool(gen_writeback="pull", pullers=("m0",), wall=lambda: 5000.0, **options)


def quiet_off(p: Pool) -> None:
    p.d.quiet_s = 0.0


def pulls(p: Pool, rank=None):
    return [
        m
        for d, m, _ in p.box
        if m.get("op") == "pull" and (rank is None or m["source"]["rank"] == rank)
    ]


def releases(p: Pool, peer: str, rid: str, cause: str = "moved"):
    """The task-0 release rows `peer` was sent for `rid` with that cause: [first, count]."""
    return [
        r[1:3]
        for d, m, _ in p.box
        if d == peer and m.get("op") == "landed" and m.get("rid") == rid
        for r in m.get("tasks") or ()
        if r[0] == 0 and not r[3] and not r[4] and r[5:] == [cause]
    ]


def ended(
    p: Pool, rid: str, c: bytes, gen: int, hit: int = 0, first_page: int = 0, **handoff
) -> None:
    """`rid` prefilled (resuming at `hit`), handed to rank `gen` and ended there: its chain held, not landed."""
    p.prefill(rid, c, hit=hit)
    p.handoff(rid, c, hit, gen=gen, **handoff)
    n = len(c) // kp.HASH_BYTES
    p.gen_end(rid, gen, generation=1, pages={"1": list(range(first_page, first_page + n))})


def test_a_next_turn_takes_the_chain_along_from_the_rank_still_holding_it():
    p = pool()
    c1 = chain("a", 8)
    ended(p, "r1", c1, gen=0)
    assert p.seg(c1, 0).owner == kp.GEN and not pulls(p)
    c2 = chain("a", 12, c1)
    assert p.lookup("r2", c2)["resume"] == 8
    b, _ = p.bind("r2", 8)
    assert b["gen_reads"] and p.d.counts["gen_move_bound_blocks"] == 8
    assert {p.seg(c1, s).move_by for s in (0, 4)} == {"r2"}
    p.load_done("r2", b["grant"])
    p.sign("r2", c2, 8, 4)
    p.win("r2", b["write"])
    p.handoff("r2", c2, 8, gen=1)
    assert p.d.counts["gen_moved_segments"] == 2 and p.d.counts["gen_moved_blocks"] == 8
    for s in (0, 4):
        x = p.seg(c1, s)
        assert x.owner == kp.GEN and x.rid == "r2" and x.gen[1] == 1 and x.move_by is None
    assert releases(p, "gen0", "r1") == [
        [0, 4],
        [4, 4],
    ]  # rank 0 lets go of r1's chain: never pulled from there
    assert "r1" not in p.d.reqs and p.d._held.get(("g", 0), 0) == 0
    st = p.d.stats()
    assert (
        st["gen_move_release_s"]["n"] == 2
        and p.d.counts["gen_moved_bytes"] == 8 * p.d.fa_page_bytes
    )
    assert (
        not p.d.counts.get("load_host_blocks") and p.d.counts["gen_read_blocks"] == 8
    )  # (all from gen)
    quiet_off(p)
    p.gen_end("r2", 1, generation=2, pages={"1": list(range(100, 112))})
    p.tick(0.1)
    assert not pulls(p, 0) and sorted(m["source"]["pages"][0] for m in pulls(p, 1)) == [
        100,
        104,
        108,
    ]


@pytest.mark.parametrize("how", ["inclusive", "lost", "off"])
def test_what_a_turn_does_not_take_along_is_pulled_from_where_it_is(how):
    """A hand-off without max_new (inclusive: nothing of the prefix moves), a turn lost before its hand-off, gen moves
    off: r1's chain stays rank 0's, and is pulled from there."""
    p = pool(gen_move=how != "off")
    c1 = chain("a", 8)
    ended(p, "r1", c1, gen=0)
    c2 = chain("a", 12, c1)
    p.lookup("r2", c2)
    b, _ = p.bind("r2", 8)
    assert p.d.counts.get("gen_move_bound_blocks", 0) == (0 if how == "off" else 8)
    p.load_done("r2", b["grant"])
    if how == "lost":
        p.lost("r2", side="ctx", peer="ctx0")
    else:
        p.sign("r2", c2, 8, 4)
        p.win("r2", b["write"])
        p.handoff("r2", c2, 8, gen=1, max_new=None if how == "inclusive" else 1)
    assert (
        p.seg(c1, 0).owner == kp.GEN and p.seg(c1, 0).rid == "r1" and p.seg(c1, 0).move_by is None
    )
    assert p.d.counts.get("gen_moved_blocks", 0) == 0
    assert p.d.counts.get("gen_move_kept_blocks", 0) == (8 if how == "inclusive" else 0)
    quiet_off(p)
    p.tick(0.1)
    assert sorted(m["source"]["pages"][0] for m in pulls(p, 0)) == [0, 4]


def test_a_segment_being_pulled_is_not_taken_along():
    """r1's first segment is being pulled when r2 binds: it lands from rank 0 as planned; only the other one goes
    along (a pull in flight is never undone)."""
    p = pool(
        quiet_s=0.0,
        pull_task_bytes=4 << 20,
        precopy_gibps=(4 << 20) / (1 << 30) / 100,
        hold_valve=False,
    )
    c1 = chain("a", 8)
    ended(p, "r1", c1, gen=0)
    assert [m["source"]["pages"][0] for m in pulls(p, 0)] == [
        0
    ]  # (P: one 4-block task, then its bucket is empty)
    c2 = chain("a", 12, c1)
    p.lookup("r2", c2)
    b, _ = p.bind("r2", 8)
    assert p.seg(c1, 0).move_by is None and p.seg(c1, 4).move_by == "r2"
    p.load_done("r2", b["grant"])
    p.sign("r2", c2, 8, 4)
    p.win("r2", b["write"])
    p.handoff("r2", c2, 8, gen=1)
    assert (
        p.seg(c1, 0).rid == "r1"
        and p.seg(c1, 4).rid == "r2"
        and p.d.counts["gen_moved_blocks"] == 4
    )
    p.tick(60.0)
    assert [m["source"]["pages"][0] for m in pulls(p, 0)] == [0]  # (nothing more from rank 0)


def test_a_shared_segment_is_not_taken_along():
    """r1's first segment [0, 4) is also on r3's path (a chain that shares it: its hand-off reused the registered
    row): not r1's end's alone, it stays with rank 0 when r2 continues r1 -- only [4, 8) goes along."""
    p = pool()
    c1 = chain("a", 8)
    ended(p, "r1", c1, gen=0)
    c3 = chain("b", 8, c1[: 4 * kp.HASH_BYTES])
    ended(p, "r3", c3, gen=1, first_page=50)
    assert p.seg(c1, 0).units == {p.unit(c1, 8).uid, p.unit(c3, 8).uid}
    c2 = chain("a", 12, c1)
    p.lookup("r2", c2)
    b, _ = p.bind("r2", 8)
    assert p.seg(c1, 0).move_by is None and p.seg(c1, 4).move_by == "r2"
    assert p.d.counts["gen_move_bound_blocks"] == 4


def lazy_m4(**options) -> Pool:
    """pull_lazy with load-is-move: keepers hold on their ranks (a rank with room: no pull), and a next turn's load
    takes them along."""
    options.setdefault("quiet_s", 0.0)
    return Pool(gen_writeback="pull_lazy", pullers=("m0",), load_is_move=True, **options)


@pytest.mark.parametrize("at", ["moved", "handoff"])
def test_a_keeper_moves_with_the_next_turns_load(at):
    """r1 is a keeper on rank 0. r2 continues it: with its `moved` (its loads verified, a pass ran) the keeper is
    r2's at once -- rank 0 releases it, cause moved, M4's one copy -- and rank 1's at r2's hand-off; without a
    `moved` before it, at the hand-off. Never pulled from rank 0."""
    p = lazy_m4()
    c1 = chain("a", 8)
    ended(p, "r1", c1, gen=0)
    assert p.seg(c1, 0).owner == kp.GEN and not pulls(p)
    c2 = chain("a", 12, c1)
    p.lookup("r2", c2)
    b, _ = p.bind("r2", 8)
    assert b["gen_reads"] and p.d.counts["gen_move_bound_blocks"] == 8
    p.load_done("r2", b["grant"])
    p.sign("r2", c2, 8, 4)
    p.win("r2", b["write"])
    if at == "moved":
        p.send({"op": "moved", "peer": "ctx0", "rid": "r2", "grants": [b["grant"]]})
        assert p.seg(c1, 0).owner == kp.CTX and p.d.counts["gen_move_m4_blocks"] == 8
        assert releases(p, "gen0", "r1") == [[0, 4], [4, 4]] and "r1" not in p.d.reqs
    p.handoff("r2", c2, 8, gen=1)
    for x in (p.seg(c1, 0), p.seg(c1, 4)):
        assert x.owner == kp.GEN and x.rid == "r2" and x.gen[1] == 1
    assert releases(p, "gen0", "r1") == [[0, 4], [4, 4]] and not pulls(p)
    assert p.d.counts["gen_moved_blocks"] == 8 and p.d.counts.get("gen_move_left_blocks", 0) == 0


def test_without_load_is_move_a_keeper_stays_held_and_shared_parts_are_counted_left():
    """pull_lazy without load-is-move: keepers are not taken along (held until their rank is short). And the part of
    a continued end that another end shares stays on its rank, counted (gen_move_left_blocks)."""
    p = Pool(gen_writeback="pull_lazy", pullers=("m0",), quiet_s=0.0)
    c1 = chain("a", 8)
    ended(p, "r1", c1, gen=0)
    p.lookup("r2", chain("a", 12, c1))
    p.bind("r2", 8)
    assert not p.d.counts.get("gen_move_bound_blocks") and p.seg(c1, 0).move_by is None
    q = pool()  # (pull mode: its first segment shared by r3's chain)
    c1 = chain("a", 8)
    ended(q, "r1", c1, gen=0)
    ended(q, "r3", chain("b", 8, c1[: 4 * kp.HASH_BYTES]), gen=1, first_page=50)
    c2 = chain("a", 12, c1)
    q.lookup("r2", c2)
    b, _ = q.bind("r2", 8)
    q.load_done("r2", b["grant"])
    q.sign("r2", c2, 8, 4)
    q.win("r2", b["write"])
    q.handoff("r2", c2, 8, gen=1)
    assert (
        q.d.counts["gen_moved_blocks"] == 4 and q.d.counts["gen_move_left_blocks"] == 4
    )  # (the shared [0, 4))
