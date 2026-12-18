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
"""The move bridge (kv_pool/directory.py `_bridge`; `move_bridge`, TRTLLM_KV_POOL_MOVE_BRIDGE=1 -- off by default:
the old rank releases at the move, test_kv_pool_directory_genmove): a gen-held chain a next turn's load takes along
-- load-is-move (pull_lazy: at its `moved` or its hand-off) or a gen move (pull: at its exclusive hand-off) -- stays
readable from the rank that held it until the new owner's copy is (its gen_end), so the conversation's other lanes
that bind meanwhile read it there instead of waiting for that turn's whole decode (without it, landing_gen waits
and times out: 344 signature conflicts). The duplicate is counted (dup_move_bridge), its pages listed in the
old rank's hold, and the first room that rank gives up (`_release_bridges`, the keep's hooks); a reader that finds
it gone waits for the new owner's copy -- never a timeout."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain, kp

pytestmark = pytest.mark.cpu_only

MODES = ("m4_moved", "m4_handoff", "gen_move")


def pool(mode: str) -> Pool:
    if (
        mode == "gen_move"
    ):  # pull mode, the instance quiet: no pull goes out (the chain stays on its rank)
        return Pool(
            gen_writeback="pull",
            pullers=("m0",),
            wall=lambda: 5000.0,
            quiet_period_s=100.0,
            quiet_s=99.0,
            move_bridge=True,
        )
    return Pool(
        gen_writeback="pull_lazy", pullers=("m0",), load_is_move=True, quiet_s=0.0, move_bridge=True
    )


def ended(p: Pool, rid: str, c: bytes, gen: int, first_page: int = 0) -> None:
    """`rid` prefilled, handed to rank `gen` and ended there: its chain held on that rank, not landed."""
    p.prefill(rid, c, hit=0)
    p.handoff(rid, c, 0, gen=gen)
    p.gen_end(
        rid,
        gen,
        generation=1,
        pages={"1": list(range(first_page, first_page + len(c) // kp.HASH_BYTES))},
    )


def releases(p: Pool, peer: str, rid: str, cause: str = "moved"):
    """The task-0 release rows `peer` was sent for `rid` with that cause: [first, count]."""
    return [
        r[1:3]
        for d, m, _ in p.box
        if d == peer and m.get("op") == "landed" and m.get("rid") == rid
        for r in m.get("tasks") or ()
        if r[0] == 0 and not r[3] and not r[4] and r[5:] == [cause]
    ]


def taken(p: Pool, mode: str, c1: bytes) -> bytes:
    """r1's chain [0, 8) on rank 0; r2 continues it and its load takes the chain along (`mode`), r2's gen_end on
    rank 1 not in yet. Returns r2's chain."""
    ended(p, "r1", c1, gen=0)
    c2 = chain("a", 12, c1)
    p.lookup("r2", c2)
    b, _ = p.bind("r2", 8)
    assert b["status"] == "ok" and b["gen_reads"] and p.d.counts["gen_move_bound_blocks"] == 8
    p.load_done("r2", b["grant"])
    p.sign("r2", c2, 8, 4)
    p.win("r2", b["write"])
    if mode == "m4_moved":
        p.send({"op": "moved", "peer": "ctx0", "rid": "r2", "grants": [b["grant"]]})
        assert p.seg(c1, 0).owner == kp.CTX  # (M4: r2's context pages are its copy now)
    else:
        p.handoff("r2", c2, 8, gen=1)
        assert (
            p.seg(c1, 0).owner == kp.GEN and p.seg(c1, 0).rid == "r2" and p.seg(c1, 0).gen[1] == 1
        )
    assert p.d.counts["gen_moved_blocks"] == 8
    return c2


def gen_rows(b: dict):
    """A bind answer's gen reads as (first, count, rank, generation, pages)."""
    return [(r[0], r[1], r[3], r[4], r[5]["1"]) for r in b.get("gen_reads") or ()]


@pytest.mark.parametrize("mode", MODES)
def test_another_lane_reads_a_taken_chain_from_its_old_rank_until_the_new_copy_is_readable(mode):
    """(a) r2's load took r1's chain along; r3 -- the conversation's other lane -- binds before r2's gen_end: it
    reads [0, 8) from rank 0's pages at once (no landing wait: without the bridge its bind answers wait landing_ctx /
    landing_gen until r2's decode ends). r2's gen_end makes rank 1's copy the one: the bridge ends, rank 0 releases
    r1's pages once r3's read is done (I16), and the next lane reads rank 1's."""
    p = pool(mode)
    c1 = chain("a", 8)
    taken(p, mode, c1)
    assert p.d._hold(p.d.reqs["r1"]) == [[0, 4], [4, 4]]  # (rank 0 keeps the pages: no release yet)
    assert not releases(p, "gen0", "r1")
    st = p.d.stats()["dup_move_bridge"]
    assert st["segments"] == 2 and st["bytes"] == 8 * p.d.fa_page_bytes and st["made"] == 2
    assert p.d.bridge_pages("g/0") == 8 and p.d.bridge_pages("g/1") == 0
    p.tick(0.5)
    c3 = chain("x", 12, c1)
    assert p.lookup("r3", c3)["resume"] == 8
    b3, _ = p.bind("r3", 8)
    assert b3["status"] == "ok" and b3["wait"] is None, b3
    assert gen_rows(b3) == [(0, 8, 0, 1, list(range(8)))]  # rank 0, r1's generation and pages
    assert (
        p.d.counts["dup_move_bridge_reads"] == 2 and p.d.counts["dup_move_bridge_read_blocks"] == 8
    )
    assert p.seg(c1, 0).move_by in (
        None,
        "r2",
    )  # (r3's load takes nothing along: the chain is r2's)
    if mode == "m4_moved":
        p.handoff("r2", chain("a", 12, c1), 8, gen=1)
    p.tick(0.5)
    p.gen_end("r2", 1, generation=2, pages={"1": list(range(100, 112))})
    st = p.d.stats()["dup_move_bridge"]
    assert st["segments"] == 0 and st["released"] == {"replaced": 2, "pressure": 0, "lost": 0}
    assert st["seconds"] >= 2 * 1.0 - 1e-6  # (two segments, a second each)
    assert not releases(p, "gen0", "r1")  # r3 still reads rank 0's pages (I16)
    p.load_done("r3", b3["grant"])
    assert releases(p, "gen0", "r1") == [[0, 4], [4, 4]] and "r1" not in p.d.reqs
    c4 = chain("y", 12, c1)
    p.lookup("r4", c4)
    b4, _ = p.bind("r4", 8)
    assert b4["status"] == "ok" and gen_rows(b4) == [
        (0, 8, 1, 2, list(range(100, 108)))
    ]  # rank 1's copy now


@pytest.mark.parametrize("mode", MODES)
def test_rank_pressure_gives_the_bridge_up_first_and_a_reader_waits_for_the_new_copy(mode):
    """(b) rank 0 needs room (the keep's hook calls `_release_bridges`): the bridge goes first -- rank 0 releases
    r1's pages, cause moved, at once (r3's read still in flight holds its pages until load_done, I16). r5 binding
    then waits for r2's gen_end (landing_ctx / landing_gen, never egress), and reads rank 1's copy right after it."""
    p = pool(mode)
    c1 = chain("a", 8)
    taken(p, mode, c1)
    c3 = chain("x", 12, c1)
    p.lookup("r3", c3)
    b3, _ = p.bind("r3", 8)
    assert gen_rows(b3)[0][2] == 0
    assert p.d._release_bridges("g/1", 8) == 0  # (rank 1 holds no bridge)
    assert p.d._release_bridges("g/0", 8) == 8
    assert p.d.counts["dup_move_bridge_pressure_pages"] == 8
    assert (
        p.d.stats()["dup_move_bridge"]["released"]["pressure"] == 2 and p.d.bridge_pages("g/0") == 0
    )
    assert not releases(p, "gen0", "r1")  # (r3 reads them)
    p.load_done("r3", b3["grant"])
    assert releases(p, "gen0", "r1") == [[0, 4], [4, 4]] and "r1" not in p.d.reqs
    c5 = chain("z", 12, c1)
    p.lookup("r5", c5)
    b5, _ = p.bind("r5", 8)
    assert b5["status"] == "wait" and b5["wait"][0] == 0, b5
    assert b5["wait"][2] == ("landing_ctx" if mode == "m4_moved" else "landing_gen")
    if mode == "m4_moved":
        p.handoff("r2", chain("a", 12, c1), 8, gen=1)
    p.gen_end("r2", 1, generation=2, pages={"1": list(range(100, 112))})
    b5, _ = p.bind("r5", 8)
    assert b5["status"] == "ok" and gen_rows(b5) == [(0, 8, 1, 2, list(range(100, 108)))]


@pytest.mark.parametrize("how", ["lost", "gone"])
def test_the_old_request_lost_or_its_rank_gone_takes_the_bridge_along(how):
    """r1 lost on rank 0 (its KV gone), or rank 0 leaving altogether: its bridges end with it (lost), every table
    consistent (the debug invariants), and nothing reads rank 0's pages after (r1's end goes with it, as before: a
    next lane resumes at nothing here)."""
    p = pool("m4_handoff")
    c1 = chain("a", 8)
    taken(p, "m4_handoff", c1)
    if how == "lost":
        p.lost("r1", side="gen", peer="gen0")
    else:
        p.box += p.d.peer_gone("gen0")
    assert p.d.stats()["dup_move_bridge"]["released"]["lost"] == 2 and not p.d._bridges
    assert p.seg(c1, 0).bridge is None and p.seg(c1, 0).rid == "r2" and p.d.bridge_pages("g/0") == 0
    p.d.check_invariants()
    p.lookup("r3", chain("x", 12, c1))
    b3, _ = p.bind("r3", 8)
    assert b3["status"] == "ok" and not any(r[2] == 0 for r in gen_rows(b3)), b3


def test_a_bridged_segment_split_keeps_both_halves_bridged():
    """A segment cut while bridged (a chain diverging inside it registers its own end there): both halves stay
    readable from rank 0's pages -- each a bridge of its own, the reads and the release cover the pages exactly."""
    p = pool("m4_handoff")
    c1 = chain("a", 8)
    taken(p, "m4_handoff", c1)
    s = p.seg(c1, 4)
    t = p.d._split(s, 2)
    p.d.check_invariants()
    assert s.bridge.pages == [4, 5] and t.bridge.pages == [6, 7] and t.bridge.bridge == t.key
    assert p.d.bridge_pages("g/0") == 8 and len(p.d._bridges) == 3
    p.lookup("r3", chain("x", 12, c1))
    b3, _ = p.bind("r3", 8)
    assert b3["status"] == "ok" and gen_rows(b3) == [(0, 8, 0, 1, list(range(8)))]
    p.load_done("r3", b3["grant"])
    p.gen_end("r2", 1, generation=2, pages={"1": list(range(100, 112))})
    assert sorted(releases(p, "gen0", "r1")) == [[0, 4], [4, 2], [6, 2]] and "r1" not in p.d.reqs
