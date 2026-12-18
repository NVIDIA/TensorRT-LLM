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
"""kv_pool/directory.py's keep flow balance (`keep_flow`: keep_on_gen in pull_lazy -- pool-full --; from a run
where 6.1 GiB/s of admissions a rank met 3-5 GB/s of demote egress). Per generation rank, at
its room reports: D (the room's admit_bps, the rank's own) against E = min(P x (1 - quiet share), its measured
write-back egress). A synthetic arrival series:
- under rho x E the rank keeps its finished chains as before;
- a wave above rho x E pauses its keep: a chain whose decode ends is selected at once and pulled (keeps_refused,
  keep_paused_s), its rank releasing it as it lands; what it kept before stays kept;
- arrivals back under rho x (1 - hyst) x E resume the keep (not in between: hysteresis).
A paused rank's hand-offs go inclusive through the hold valve, and while every rank is paused binds are predicted
inclusive: the context rank writes the host copy, nothing new enters a gen rank's pull queue, the gen egress demotes
only the chains kept before (counted per context rank). Also: D is each rank's own (two ranks, two decisions), E
takes the smaller of its two terms (the measured egress
while pulls wait; P x (1 - quiet share) otherwise), the band's top is at least low water + (D + G) x H and never
below the early band's, the switch off is the old behaviour, and the stats line / plan answers carry D and E."""

__extra_import_path__ = ["."]

import math

import pytest
from directory_fakes import Pool, chain

pytestmark = pytest.mark.cpu_only

MIB = 1 << 20
GIB = float(1 << 30)
PAGE = MIB  # a FA page (block) here: 2 grains
P_BPS = 8 * MIB  # every instance's P, fixed (bytes/s per gen GPU)
RHO, HYST = 0.8, 0.1


def pool(**options) -> Pool:
    """pull_lazy with keep_on_gen (the flow balance on by default), P fixed at 8 MiB/s, no quiet windows, H 1 s, a
    pull task of one segment (4 pages) and its bucket as big: what waits for P stays queued. FA marks: low water 2
    pages, band 2 more."""
    options.setdefault("quiet_s", 0.0)
    options.setdefault("pull_gibps_fixed", P_BPS / GIB)
    options.setdefault("pull_task_bytes", 4 * PAGE)
    options.setdefault("keep_on_gen", True)
    options.setdefault("keep_flow_h_s", 1.0)
    options.setdefault("demote_small_tokens", 0)
    options.setdefault("keep_low_water_share", 2 / 100)  # (of `room`'s 100 pages)
    options.setdefault("keep_early_band_share", 2 / 100)
    return Pool(gen_writeback="pull_lazy", pullers=("m0",), segments=8, **options)


def finished(p: Pool, rid: str, n: int = 8, gen: int = 0, first_page: int = 0) -> bytes:
    """A chain handed to gen rank `gen` and ended there."""
    c = chain(rid, n)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen)
    p.gen_end(rid, gen, generation=1, pages={"1": list(range(first_page, first_page + n))})
    return c


def room(
    p: Pool,
    gen: int = 0,
    *,
    admit=None,
    grow=None,
    total=100,
    free=50,
    need=0,
    held=0,
    held_pages=0,
):
    msg = {
        "op": "room",
        "peer": f"gen{gen}",
        "total_pages": total,
        "free_pages": free,
        "need_pages": need,
        "held_finished_pages": held_pages,
        "win_total_pages": 0,
        "win_free_pages": 0,
        "win_need_pages": 0,
        "win_held_finished_pages": 0,
        "held_finished": held,
    }
    if admit is not None:
        msg["admit_bps"] = admit
    if grow is not None:
        msg["grow_bps"] = grow
    p.send(msg)


def pulls(p: Pool, rid=None):
    return [
        m
        for d, m, _ in p.box
        if d == "mv:m0" and m["op"] == "pull" and (rid is None or m["rid"] == rid)
    ]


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


def flow(p: Pool, gen: int = 0) -> dict:
    return p.d.keep_flow_stats()["ranks"][f"g/{gen}"]


def released(p: Pool, rid: str, gen: int = 0):
    return sorted(
        r
        for d, m, _ in p.box
        if d == f"gen{gen}" and m["op"] == "landed"
        for r in m["tasks"]
        if m.get("rid") == rid
    )


def test_a_wave_above_rho_e_pauses_the_keep_and_arrivals_back_under_it_resume_it():
    """E = P = 8 MiB/s (nothing waits to be pulled): the keep pauses above 6.4 MiB/s and resumes at 5.76 or less."""
    p = pool()
    room(p, admit=4 * MIB)  # 1. under rho x E: keep
    assert flow(p)["E_gibps"] == round(P_BPS / GIB, 3) and not flow(p)["paused"]
    finished(p, "a")
    assert p.d.keep_mark("a") == "held" and pulls(p) == [] and not p.d.counts.get("keeps_refused")
    p.t += 1.0
    room(p, admit=6.3 * MIB, held=1, held_pages=8)  # (6.3 <= 6.4: still keeps)
    assert not flow(p)["paused"]
    p.t += 1.0
    room(p, admit=7 * MIB, held=1, held_pages=8)  # 2. the wave: 7 > 6.4 -- paused
    assert flow(p)["paused"] and p.d.counts["keep_flow_pauses"] == 1
    finished(p, "b", first_page=10)
    assert (
        p.d.keep_mark("b") == "demoting" and p.d.counts["keeps_refused"] == 1
    )  # not kept: pulled at its end
    orders = pulls(p, "b")
    assert [m["source"]["pages"] for m in orders] == [
        [10, 11, 12, 13]
    ]  # (one task at P: the rest waits)
    assert (
        p.d.keep_mark("a") == "held" and pulls(p, "a") == []
    )  # what it kept stays kept (the watermark's)
    p.t += 1.0
    landed(p, orders[0])
    orders = pulls(p, "b")
    assert len(orders) == 2
    landed(p, orders[1])
    assert released(p, "b") == [
        [0, 0, 4, False, False, "pull"],
        [0, 4, 4, False, False, "pull"],
    ]  # handed back
    assert p.d.keep_mark("b") is None and p.d.counts["keep_flow_landed_chains"] == 1
    assert p.d.stats()["lazy_pull_latency_s"] is None  # (not a shortness's chain)
    p.t += 5.0
    room(p, admit=7 * MIB, held=1, held_pages=8)
    assert flow(p)["paused"] and flow(p)["keep_paused_s"] == 6.0  # paused at t+2, now t+8
    p.t += 1.0
    room(p, admit=6.0 * MIB, held=1, held_pages=8)  # (6.0 > 5.76: hysteresis, still paused)
    assert flow(p)["paused"] and not p.d.counts.get("keep_flow_resumes")
    p.t += 1.0
    room(p, admit=5.0 * MIB, held=1, held_pages=8)  # 3. back under rho x (1 - hyst) x E: resumed
    assert not flow(p)["paused"] and p.d.counts["keep_flow_resumes"] == 1
    finished(p, "c", first_page=20)
    assert p.d.keep_mark("c") == "held" and pulls(p, "c") == [] and p.d.counts["keeps_refused"] == 1
    p.t += 3.0
    st = p.d.stats()
    fl = st["keep_on_gen"]["flow"]
    assert (fl["on"], fl["keeps_refused"], fl["pauses"], fl["resumes"], fl["keep_paused_s"]) == (
        True,
        1,
        1,
        1,
        8.0,
    )
    assert (fl["rho"], fl["hyst"], fl["h_s"], fl["tau_s"]) == (RHO, HYST, 1.0, 45.0)
    row = st["lazy_room"]["g/0"]
    assert (row["D_gibps"], row["E_gibps"], row["keep_paused"]) == (
        round(5 * MIB / GIB, 3),
        round(P_BPS / GIB, 3),
        False,
    )
    assert p.plan("c")["keep_flow"] == [
        P_BPS,
        0,
        8.0,
    ]  # the rank's E, pause, paused s: for its own stats line
    assert row["keep_paused_s"] == 8.0


def test_d_is_each_rank_s_own_and_decides_its_own_keep():
    """Two ranks of one instance, their own D's (no share of the instance's): rank 0 at 10 MiB/s pauses, rank 1 at
    2 MiB/s keeps; a chain ending on each goes its rank's way."""
    p = pool()
    room(p, 0, admit=10 * MIB)
    room(p, 1, admit=2 * MIB)
    assert (flow(p, 0)["paused"], flow(p, 1)["paused"]) == (True, False)
    assert (flow(p, 0)["D_gibps"], flow(p, 1)["D_gibps"]) == (
        round(10 * MIB / GIB, 3),
        round(2 * MIB / GIB, 3),
    )
    finished(p, "on0", gen=0)
    finished(p, "on1", gen=1)
    assert (p.d.keep_mark("on0"), p.d.keep_mark("on1")) == ("demoting", "held")
    assert pulls(p, "on0") and not pulls(p, "on1")
    assert (flow(p, 0)["keeps_refused"], flow(p, 1)["keeps_refused"]) == (1, 0)


def test_e_is_the_smaller_of_p_net_of_quiet_and_the_measured_egress():
    """The measured term: 4 held chains of 8 pages taken at once (need 40) queue 8 pulls of 4 pages behind a 4 MiB
    bucket at P; 10 s later one has landed: 0.4 MiB/s while pulls waited -- E is that, not P, and a D of 1 MiB/s
    pauses the keep. Once nothing waits the measured term relaxes back to P (tau 1 s here) and the keep resumes. With
    quiet 3 s of 30, a rank's E starts at 0.9 P."""
    p = pool(keep_flow_tau_s=1.0)
    room(p, admit=0)
    for i, rid in enumerate(("w", "x", "y", "z")):
        finished(p, rid, first_page=10 * i)
    p.t += 1.0
    room(p, admit=0, free=0, need=40, held=4, held_pages=32)
    assert len(pulls(p)) == 1 and flow(p)["E_gibps"] == round(
        P_BPS / GIB, 3
    )  # (nothing waited before)
    p.t += 10.0
    landed(p, pulls(p)[0])  # (its landing plans the next: one more at P, the rest still waits)
    room(p, admit=0, free=0, need=40, held=4, held_pages=32)
    f = p.d._flow["g/0"]
    measured = P_BPS + (1 - math.exp(-10.0)) * (4 * MIB / 10.0 - P_BPS)
    assert (
        f["E"] == pytest.approx(measured) and f["E"] < P_BPS / 10
    )  # min(P, measured): the measured
    p.t += 1.0
    room(p, admit=1 * MIB, free=0, need=40, held=4, held_pages=32)
    assert flow(p)["paused"] and flow(p)["E_gibps"] < 0.2 * MIB / GIB  # 1 MiB/s > 0.8 x E
    done = {pulls(p)[0]["task"]}
    for _ in range(40):  # every pull lands, one a second (P's bucket is one task)
        p.t += 1.0
        for m in pulls(p):
            if m["task"] not in done:
                done.add(m["task"])
                landed(p, m)
    assert len(done) == 8 and p.d.keep_mark("w") is None
    p.t += 1.0
    room(p, admit=1 * MIB, free=50)  # (the last landings' interval)
    p.t += 30.0
    room(p, admit=1 * MIB, free=50)  # nothing waits: back to P
    assert p.d._flow["g/0"]["E"] == pytest.approx(P_BPS, rel=1e-6)
    assert not flow(p)["paused"]  # 1 <= 0.72 x 8
    q = pool(quiet_s=3.0)
    room(q, admit=0)
    assert q.d._flow["g/0"]["E"] == pytest.approx(0.9 * P_BPS)


def test_the_band_s_top_is_at_least_h_seconds_of_d_and_g_and_never_below_the_early_band():
    """Low water 2 pages, early band 2 (top 4): D 4 MiB/s and G 2 MiB/s over H 1 s make the top 2 + 6 = 8 pages -- 6
    free is in the band then (a chain taken), above it without the switch; a D of 0 leaves the top at 4."""
    p = pool()
    for i, rid in enumerate(("a", "b")):
        finished(p, rid, first_page=10 * i)
    room(p, admit=4 * MIB, grow=2 * MIB, free=6, held=2, held_pages=16)
    assert p.d._keep_marks(p.d._room["g/0"]) == (2.0, 8.0)
    assert p.d.counts.get("keep_band_chains") == 1 and len({m["rid"] for m in pulls(p)}) == 1
    room(p, admit=0, free=50, held=2, held_pages=16)
    assert p.d._keep_marks(p.d._room["g/0"]) == (2.0, 4.0)
    off = pool(keep_flow=False)
    for i, rid in enumerate(("a", "b")):
        finished(off, rid, first_page=10 * i)
    room(off, admit=4 * MIB, grow=2 * MIB, free=6, held=2, held_pages=16)
    assert off.d._keep_marks(off.d._room["g/0"]) == (2.0, 4.0) and pulls(off) == []


def test_the_switch_off_and_a_rank_without_d_keep_as_before():
    """keep_flow off: no pause however high D, no flow block, no keep_flow in the answers. On, a rank whose room has
    no D (an older rank) is never paused."""
    off = pool(keep_flow=False)
    room(off, admit=100 * MIB)
    finished(off, "a")
    assert (
        off.d.keep_mark("a") == "held"
        and pulls(off) == []
        and not off.d.counts.get("keeps_refused")
    )
    assert (
        "flow" not in off.d.stats()["keep_on_gen"]
        and "D_gibps" not in off.d.stats()["lazy_room"]["g/0"]
    )
    assert "keep_flow" not in off.plan("a")
    on = pool()
    room(on)
    finished(on, "a")
    assert on.d.keep_mark("a") == "held" and not flow(on)["paused"] and flow(on)["D_gibps"] is None
    with pytest.raises(ValueError):
        pool(keep_flow_hyst=1.0)


def test_while_every_rank_is_paused_new_chains_are_written_by_their_context_rank_and_never_pulled():
    """Both ranks over rho x E: a bind is predicted inclusive -- its context rank writes the 8 new blocks into its own
    machine's host arena (fa_write) --, its hand-off to rank 0 owns nothing there, its end keeps and pulls nothing:
    rank 0's pull queue gets only "old", the chain it kept before the pause, when its room is short. Counted: one
    inclusive bind and hand-off for the pause, 8 MiB written by ctx0 for it (the threshold's or hold valve's inclusive
    writes are not in it)."""
    p = pool()
    room(p, 0, admit=1 * MIB)
    room(p, 1, admit=1 * MIB)
    finished(p, "old")  # kept before the pause
    assert p.d.keep_mark("old") == "held"
    p.t += 1.0
    room(p, 0, admit=20 * MIB, held=1, held_pages=8)
    assert not p.d._keep_pause_over()  # (rank 1 still keeps: no bind valve yet)
    room(p, 1, admit=20 * MIB)
    assert p.d._keep_pause_over() and p.d._hold_over(("g", 0)) and p.d._hold_over(("g", 1))
    c = chain("new", 8)
    answer = p.prefill("new", c)
    assert (
        answer["fa_write"] and sum(t[3] for t in answer["fa_write"]) == 8
    )  # the context rank writes them
    p.handoff("new", c, 0, gen=0)
    p.gen_end("new", 0, generation=1, pages={"1": list(range(20, 28))})
    assert (
        p.d.keep_mark("new") is None
        and not pulls(p, "new")
        and "new" not in p.d._lazy_held.get("g/0", {})
    )
    assert not any(x.rid == "new" for q in p.d._pull_queue.values() for x in q)
    st = p.d.keep_flow_stats()
    assert (st["inclusive_binds"], st["inclusive_handoffs"]) == (1, 1)
    assert st["ctx_write_bytes"] == {"ctx0": 8 * PAGE} and st["ctx_write_bytes_total"] == 8 * PAGE
    assert p.d.counts["keep_paused_ctx_write_blocks"] == 8
    p.t += 1.0
    room(
        p, 0, admit=20 * MIB, held=1, held_pages=8, free=0
    )  # short: the egress demotes what it kept
    assert pulls(p, "old") and not pulls(p, "new")
    p.t += 1.0
    room(p, 0, admit=1 * MIB, held=1, held_pages=8)  # rank 0 resumes: the bind valve is off again
    assert not p.d._keep_pause_over() and not p.d._hold_over(("g", 0)) and p.d._hold_over(("g", 1))


def test_a_candidate_handed_to_a_paused_rank_moves_nothing_onto_it():
    """Only rank 0 paused: a bind is a candidate (rank 1 keeps), its hand-off to rank 0 goes inclusive through the
    hold valve (sel_hold_chains) -- the resumed prefix (kept on rank 1) stays where it is, only the turn's delta is
    rank 0's (pulled at its end); counted as a paused inclusive hand-off, not as a bind (nothing written by the
    context rank for it)."""
    p = pool()
    c1 = chain("s", 8)
    p.prefill("s1", c1)
    p.handoff("s1", c1, 0, gen=1)
    p.gen_end("s1", 1, generation=1, pages={"1": list(range(8))})
    room(p, 1, admit=1 * MIB)
    room(p, 0, admit=20 * MIB)
    c2 = chain("s", 12, c1)  # the next turn: 8 resumed, 4 new
    answer = p.prefill("s2", c2)
    assert answer["hit"] == 8 and not answer.get("fa_write")
    p.handoff("s2", c2, answer["hit"], gen=0)
    assert p.d.counts["sel_hold_chains"] == 1 and p.d.counts["keep_paused_inclusive_handoffs"] == 1
    head, tail = p.seg(c2, 0), p.seg(c2, 8)
    assert (head.owner, head.rid, tuple(head.gen[:2])) == (
        "gen",
        "s1",
        ("g", 1),
    )  # the prefix: not moved to rank 0
    assert (tail.owner, tail.rid, tuple(tail.gen[:2])) == (
        "gen",
        "s2",
        ("g", 0),
    )  # the delta: rank 0's
    assert not p.d.counts.get("keep_paused_inclusive_binds") and not p.d.counts.get(
        "keep_paused_ctx_write_bytes"
    )
