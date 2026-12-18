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
"""The directory's rewind (mainline's TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL), driven by hand (directory_fakes.Pool):

- a lookup that carries the rank's tail resumes at the point where its chain leaves the tables when a live end at
  most `tail` blocks deeper shares the chain up to there -- that end's window snapshot holds the point's window -- and
  names that end (`unit`, `unit_end`); one block past the tail, or without the tail, only exact ends;
- the bind of such a point names that end: it reads the chain's blocks up to the point and that end's window, signs
  in only what it serves, moves nothing (M4 included, while a bind at the exact end still moves) and leaves that end
  in place (the chain leaves its path: no supersede); an end gone since the lookup gives a short bind, counted;
- the union case -- the exact end the lookup falls back to and the nearest deeper end would hold the point's window
  together -- is counted (rollback_union_needed), never served."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain, kd, kp

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES
TAIL = 3  # blocks (the pool's: 20 blocks of 32 tokens)


def lookup(p: Pool, rid: str, c: bytes, **fields) -> dict:
    return p.ask({"op": "lookup", "peer": "ctx0", "rid": rid, **fields}, c)[0]


def rewrite(c: bytes, keep: int, name: str, n: int) -> bytes:
    """A chain sharing the first `keep` blocks of `c`, then `name`'s own blocks up to `n` blocks."""
    return chain(name, n, c[: keep * H])


def test_a_lookup_resumes_inside_a_deeper_end_s_tail_up_to_its_edge_and_not_one_past_it():
    p = Pool(segments=4)
    a = chain("a", 12)
    p.turn("ra", a)  # one end, at 12: segments [0, 4), [4, 8), [8, 12)
    e = p.unit(a, 12)
    for k in range(1, TAIL + 1):  # the next turn rewrites the last k blocks of the end's prompt
        c = rewrite(a, 12 - k, f"k{k}", 16)
        got = lookup(p, f"q{k}", c, tail=TAIL)
        assert (got["fa"], got["resume"], got["ready"]) == (12 - k, 12 - k, 12 - k)
        assert (got["unit"], got["unit_end"]) == (e.uid, 12)
        plain = lookup(
            p, f"x{k}", c
        )  # without the tail (TRTLLM_KV_POOL_REWIND_TAIL=0): exact ends only
        assert plain["resume"] == 0 and "unit" not in plain
    past = lookup(
        p, "past", rewrite(a, 12 - TAIL - 1, "past", 16), tail=TAIL
    )  # one past the tail's edge
    assert past["resume"] == 0 and "unit" not in past
    assert p.d.counts["rollback_lookups"] == TAIL


def test_an_exact_end_at_the_point_is_taken_and_a_tail_point_deeper_than_an_exact_end_wins():
    p = Pool(segments=4)
    p.turn("r8", chain("a", 8))
    a = chain("a", 12)
    p.turn(
        "r12", a, hit=0
    )  # an end at 12 beside the one at 8 (it does not continue that one: both stay)
    at8 = lookup(p, "q8", rewrite(a, 8, "q8", 16), tail=TAIL)
    assert at8["resume"] == 8 and "unit" not in at8  # the end at 8 is on its path, at its point
    q = lookup(p, "q10", rewrite(a, 10, "q10", 16), tail=TAIL)
    assert (q["resume"], q["unit"], q["unit_end"]) == (10, p.unit(a, 12).uid, 12)
    assert (
        lookup(p, "x10", rewrite(a, 10, "x10", 16))["resume"] == 8
    )  # without the tail: the end at 8


def test_a_tail_point_whose_parts_still_land_waits_and_is_not_ready():
    p = Pool(segments=4)
    a = chain("a", 12)
    answer = p.prefill("ra", a)
    p.handoff(
        "ra", a, answer["hit"]
    )  # registered; its segments are the generation rank's, not landed
    q = lookup(p, "q", rewrite(a, 10, "q", 16), tail=TAIL)
    assert (q["resume"], q["unit"], q["ready"]) == (
        10,
        p.d.by_end[a[11 * H : 12 * H]].uid,
        0,
    ) and q["wait_s"] > 0


def test_a_bind_inside_the_tail_reads_the_chain_up_to_the_point_and_that_end_s_window_and_moves_nothing():
    p = Pool(segments=4)
    a = chain("a", 12)
    p.turn("ra", a)
    e = p.unit(a, 12)
    b = rewrite(a, 10, "b", 14)
    q = lookup(p, "rb", b, tail=TAIL)
    answer, payload = p.bind("rb", 10, unit=q["unit"])
    assert answer["hit"] == 10 and [r[:2] for r in answer["reads"]] == [[0, 4], [4, 4], [8, 4]]
    assert not any(r[4] for r in answer["reads"])  # a tail bind moves nothing
    assert (
        answer["win"][0] == 10 and answer["win"][3] == e.win.pages
    )  # the deeper end's whole snapshot
    assert len(payload) == (12 + e.win.pages) * kp.SIG_BYTES
    req = p.d.reqs["rb"]
    assert req.resume is e and req.tail_resume and bytes(req.known) == b"\x01" * 10 + b"\x00" * 4
    assert p.d.counts["rollback_binds"] == 1 and p.d.counts.get("bind_short", 0) == 0
    p.load_done("rb", answer["grant"])
    p.sign("rb", b, 10, 4)
    p.win("rb", answer["write"])
    p.handoff("rb", b, 10)
    p.land_all("rb")
    p.gen_end("rb")
    assert p.unit(b, 14) is not None  # its own end
    assert (
        p.unit(a, 12) is e and e.live and p.d.counts.get("superseded", 0) == 0
    )  # the deeper end stays
    assert p.seg(a, 8).n == 2 and p.seg(a, 10).n == 2  # cut where the chains part
    p.turn(
        "rc", chain("c", 16, a)
    )  # a continuation at the exact end: that one supersedes it once landed
    assert p.unit(a, 12) is None and p.d.counts["superseded"] == 1


def test_m4_moves_only_at_an_exact_end_never_at_a_point_inside_a_tail():
    p = Pool(segments=4, load_is_move=True)
    base = chain("sys", 8)
    p.turn("r0", base)
    a = chain("a", 12, base)
    p.turn("ra", a)  # continues the end at 8 (superseded once 12 landed)
    p.turn(
        "rb", chain("b", 12, base)
    )  # [0, 8) shared by two ends now, [8, 12) private to the end at 12
    q = lookup(p, "rt", rewrite(a, 11, "t", 16), tail=TAIL)
    inside, _ = p.bind("rt", 11, unit=q["unit"])
    assert inside["hit"] == 11 and [r[4] for r in inside["reads"]] == [0, 0, 0]
    p.load_done("rt", inside["grant"])
    p.send({"op": "moved", "peer": "ctx0", "rid": "rt", "grants": [inside["grant"]]})
    assert p.seg(a, 8).owner == "host" and p.d.counts.get("load_move_blocks", 0) == 0
    p.lookup("rx", chain("x", 16, a))
    exact, _ = p.bind("rx", 12)
    assert [r[4] for r in exact["reads"]] == [
        0,
        0,
        1,
    ]  # the end's private segment moves (copied by the other)


def test_a_bind_named_after_an_end_gone_since_the_lookup_is_short_and_counted():
    p = Pool(segments=4)
    a = chain("a", 12)
    p.turn("ra", a)
    b = rewrite(a, 10, "b", 14)
    q = lookup(p, "rb", b, tail=TAIL)
    p.d._void(p.unit(a, 12), "evicted")  # gone between the lookup and the bind
    answer, _ = p.bind("rb", 10, unit=q["unit"])
    assert answer["hit"] == 0 and not answer["reads"] and answer.get("win") is None
    assert p.d.counts["rollback_bind_gone"] == 1 and p.d.counts["bind_short"] == 1


def test_a_point_two_ends_snapshots_would_cover_together_is_counted_never_served():
    """Ends at 8 and 16 (tail 3, window 5: snapshots [0, 8) and [8, 16)); a chain leaving the tables at 11 reads the
    window [6, 11) -- in neither snapshot alone, in both together: it resumes at 8, counted (3 blocks to gain)."""
    p = Pool(segments=4)
    p.turn("r8", chain("a", 8))
    a = chain("a", 16)
    p.turn("r16", a, hit=0)
    c = rewrite(a, 11, "q", 20)
    got = lookup(p, "q", c, tail=TAIL, window=5)
    assert got["resume"] == 8 and "unit" not in got
    assert p.d.counts["rollback_union_needed"] == 1 and p.d.counts["rollback_union_blocks"] == 3
    lookup(
        p, "q4", c, tail=TAIL, window=4
    )  # [7, 11): the end at 16 holds [9, 16), block 8 in neither
    lookup(p, "q0", c, tail=TAIL)  # no window: not counted
    lookup(p, "x", c, window=5)  # no tail: the rewind is off
    assert p.d.counts["rollback_union_needed"] == 1 and p.d.counts.get("rollback_lookups", 0) == 0


def test_each_end_is_held_to_its_own_tail_the_blocks_its_writer_computed(monkeypatch):
    """An end whose writer computed one block past its resume point (`win_tail` 1 at its bind): its snapshot holds
    the window of the point one below it, not of two below -- inside the rank's tail, below the end's own. The
    ablation (every end held to the rank's tail, Directory._own_tail) resumes there, where the snapshot lacks the
    bottom of that point's window."""
    p = Pool(segments=4)
    a = chain("a", 12)
    p.lookup("ra", a)
    answer, _ = p.bind("ra", 0, win_tail=1)
    p.sign("ra", a, 0, 12)
    p.win("ra", answer["write"])
    p.handoff("ra", a, 0)
    p.land_all("ra")
    p.gen_end("ra")
    e = p.unit(a, 12)
    assert e.win.tail == 1
    two = lookup(p, "q2", rewrite(a, 10, "q2", 16), tail=TAIL)
    assert two["resume"] == 0 and "unit" not in two
    one = lookup(p, "q1", rewrite(a, 11, "q1", 16), tail=TAIL)
    assert (one["resume"], one["unit"], one["resume_tail"]) == (11, e.uid, 1)
    exact = lookup(
        p, "x", chain("a", 16), tail=TAIL
    )  # an exact resume names that end's own tail too
    assert (exact["resume"], exact["resume_tail"]) == (12, 1) and "unit" not in exact
    monkeypatch.setattr(kd.Directory, "_own_tail", staticmethod(lambda u, tail: tail))
    assert (
        lookup(p, "q3", rewrite(a, 10, "q3", 16), tail=TAIL)["resume"] == 10
    )  # caught: the window is not there
