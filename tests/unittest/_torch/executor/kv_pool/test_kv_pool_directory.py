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
"""kv_pool/directory.py on CPU, one rule at a time, driven by hand (directory_fakes.Pool plays every side): the layout
fingerprint refusal, the grain allocator (one run, contiguous pages, single grains; extents never cross a segment),
wait-until answers (I5), stale reports (I1), tombstones (I8), quarantine (I11), move vs copy and the pin (2.2 rule 3,
I14), writer signatures (I12), non-finite and wrong-width scans (I10), what gen_end holds (I4), whole-leaf-unit LRU on
real use (I6, I7), the same pre-copy quota per instance (I9), forks that cut a segment under readers and landings, a
gen_end before its hand-off corrected there (I19), a segment dropped from a planned pre-copy naming its task (I20).

The spec's directory-side fault injections: a new end whose predecessor is deleted before it landed (I13), a
hand-off registered after the tombstone (I8), a grain reused before the copy that reads it completed (I3). Each is
shown caught with its rule on and getting through with the rule ablated.

The last test is the microbenchmark of a 130-segment request: directory CPU per message (reported, not asserted)."""

__extra_import_path__ = ["."]


import gc

import pytest
from directory_fakes import FA, FP, WIN, Pool, chain, export, kd, kp, sig_of

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES
QUARANTINED, RELEASED = kd.CODE[kp.G_QUARANTINED], kd.CODE[kp.G_RELEASED]
MUSE_DOC = {
    "tpb": 32,
    "groups": [
        [0, 128, [[3014656, 3014656, "e4m3"], [655360, 655360, "bf16"]]],
        [1, None, [[1048576, 1048576, "e4m3"]]],
    ],
}


def grains(runs):
    return {(r[0], r[1], r[2] + i) for r in runs for i in range(r[3])}


# ---------------------------------------------------------------------------------------------------------------
# hello


def test_a_landed_from_another_peer_than_the_tasks_checker_is_ignored():
    """A check's answer counts only from the task's checker (its mover; a device landing's writer): another peer's
    `landed` naming the task -- an id that collided -- is ignored, live or retired, and counted."""
    p = Pool()
    c = chain("s", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)
    tid = p.plan("r1")["tasks"][0][0]
    p.copied("r1", [tid])
    dest, order, _ = p.check_order(tid)
    wrong = "mv:m0" if dest != "mv:m0" else "mv:m1"
    answer = {
        "op": "landed",
        "task": tid,
        "rid": "r1",
        "version": order["version"],
        "group": FA,
        "pages": len(order["pages"]),
        "ok": True,
        "nonfinite": 0,
        "bad_pages": 0,
        "mismatch_pages": 0,
        "mismatch": [],
    }
    p.send(dict(answer, peer=wrong))
    assert p.d.counts["landed_wrong_sender"] == 1 and p.d.tasks[tid].state == "checking"
    p.land(tid)
    assert tid not in p.d.tasks and p.seg(c, 0).owner == "host"
    p.send(dict(answer, peer=wrong))  # retired: still not its business
    assert p.d.counts["landed_wrong_sender"] == 2


def test_hellos_map_each_machine_to_the_nvlink_domain_its_ranks_name():
    """A rank's hello `fabric` (NVML's clusterUuid and cliqueId): its machine's domain; absent, unknown; two ranks of
    one machine naming different ones make it unknown (counted); a malformed one is ignored (counted)."""
    p = Pool()
    hello = {"op": "hello", "role": "ctx", "numa": 0, "fingerprint": FP}
    p.ask(dict(hello, peer="a1", machine="m0", fabric={"cluster": "AB12", "clique": 7}))
    p.ask(dict(hello, peer="a2", machine="m0", fabric={"cluster": "ab12", "clique": 7}))
    gen = dict(hello, machine="m1", role="gen", instance="g")
    p.ask(dict(gen, peer="b1", rank=5, fabric={"cluster": "ab12", "clique": 8}))
    p.ask(dict(gen, peer="b2", rank=6, fabric={"cluster": "ab12", "clique": 9}))
    p.ask(dict(hello, peer="c1", machine="m2", fabric={"clique": 1}))
    assert p.d.stats()["domains"] == {"m0": "ab12/7", "m1": None}
    assert p.d.counts["fabric_conflict"] == 1 and p.d.counts["fabric_bad"] == 1
    assert p.d.peers["a2"]["fabric"] == "ab12/7" and p.d.peers["c1"]["fabric"] is None


def test_hello_refuses_another_layout_and_a_second_export():
    p = Pool()
    a, _ = p.ask(
        {"op": "hello", "peer": "x", "role": "ctx", "machine": "m0", "fingerprint": "0" * 32}
    )
    assert a["status"] == "refused" and "fingerprint" in a["error"]
    a, _ = p.ask({"op": "hello", "peer": "y", "role": "gen", "machine": "m1"})
    assert a["status"] == "refused"  # a rank must report its layout
    a, _ = p.ask(
        {
            "op": "hello",
            "peer": "z",
            "role": "mover",
            "machine": "m0",
            "fingerprint": FP,
            "export": export("m0", 2, 64, pid=99),
        }
    )
    assert a["status"] == "refused" and "restarted" in a["error"]
    d = kd.Directory()
    a = d.handle(
        {
            "op": "hello",
            "seq": 1,
            "peer": "c",
            "role": "ctx",
            "machine": "m0",
            "fingerprint": "1" * 32,
            "layout": MUSE_DOC,
        }
    )[0][1]
    assert a["status"] == "refused"  # the document does not have the fingerprint it came with
    fp = kd._doc_fingerprint(MUSE_DOC)
    a = d.handle(
        {
            "op": "hello",
            "seq": 2,
            "peer": "c",
            "role": "ctx",
            "machine": "m0",
            "numa": 0,
            "fingerprint": fp,
            "layout": MUSE_DOC,
        }
    )[0][1]
    assert (a["status"], a["fa_group"], a["win_group"], a["fa_grains"], a["win_grains"]) == (
        "ok",
        1,
        0,
        2,
        7,
    )
    assert d.regions == {0: ["e4m3", "bf16"], 1: ["e4m3"]}
    from tensorrt_llm._torch.pyexecutor.kv_pool import layout as kl

    win = kl.GroupSpec(
        0, 128, (kl.RegionSpec(3014656, 3014656, "e4m3"), kl.RegionSpec(655360, 655360, "bf16"))
    )
    assert (
        kl.PoolLayout(
            32, (win, kl.GroupSpec(1, None, (kl.RegionSpec(1 << 20, 1 << 20, "e4m3"),)))
        ).fingerprint()
        == fp
    )  # the same function as layout.py's


@pytest.mark.parametrize("ablate", [(), ("I21",)])
def test_a_ranks_hello_names_a_numa_node_of_its_machines_arena(ablate):
    """I21: every rank's hello names its GPU's NUMA node -- where its pre-copies land -- one its machine's arena has:
    none, or another, is refused (no default); a hello before its machine's export is checked when the export comes
    (rank_numa_missing). Ablated, any hello is taken as node 0."""
    p = Pool(ablate)
    base = {"op": "hello", "role": "gen", "machine": "m1", "instance": "g", "fingerprint": FP}
    a, _ = p.ask(dict(base, peer="gen7", rank=7))
    assert a["status"] == ("ok" if ablate else "refused") and (ablate or "numa" in a["error"])
    a, _ = p.ask(dict(base, peer="gen8", rank=8, numa=1))  # m1's arena has node 0 only
    assert a["status"] == ("ok" if ablate else "refused")
    a, _ = p.ask(dict(base, peer="gen9", rank=9, numa=0))
    assert a["status"] == "ok" and p.d.peers["gen9"]["numa"] == 0
    a, _ = p.ask(
        {
            "op": "hello",
            "peer": "ctx5",
            "role": "ctx",
            "machine": "m9",
            "numa": 3,
            "fingerprint": FP,
        }
    )
    assert a["status"] == "ok"  # m9 has no export yet
    p.ask(
        {
            "op": "hello",
            "peer": "mv:m9",
            "role": "mover",
            "machine": "m9",
            "fingerprint": FP,
            "export": export("m9", 2, 64),
        }
    )
    assert p.d.counts.get("rank_numa_missing", 0) == (0 if ablate else 1)


def test_a_mover_joining_later_is_announced_to_every_rank_and_mover():
    p = Pool()
    out = p.send(
        {
            "op": "hello",
            "seq": 99,
            "peer": "mv:m2",
            "role": "mover",
            "machine": "m2",
            "fingerprint": FP,
            "export": export("m2", 1, 64),
        }
    )
    pushed = {d for d, m, _ in out if m["op"] == "hello" and "re" not in m}
    assert pushed == {"ctx0", "gen0", "gen1", "mv:m0", "mv:m1"} and ("m2", 0) in p.d.arenas


# ---------------------------------------------------------------------------------------------------------------
# grains


def test_grain_allocator_one_run_then_contiguous_pages_then_single_grains():
    a = kd.GrainArena("m", 0, segments=2, gps=64)
    fa = a.alloc(32, 2)
    win = a.alloc(4, 7)
    assert fa == [(0, 0, 64)] and win == [(1, 0, 28)] and a.shape["one_run"] == 2
    singles = [a.take(1) for _ in range(36)]
    for s in singles[::2]:
        a.give(s, 1)
    assert a.free == 18 and a.take(2) == -1
    frag = a.alloc(2, 7)  # no two free grains side by side: single grains, still 7 per page
    assert (
        a.shape["fragmented"] == 1
        and sum(n for *_, n in frag) == 14
        and {n for *_, n in frag} == {1}
    )
    assert [sum(r[3] for r in pg) for pg in kp.split_pages([[0, *r] for r in frag], 2, 7)] == [7, 7]
    assert a.alloc(3, 2) is None  # 4 free grains left
    b = kd.GrainArena("m", 0, segments=1, gps=16)
    taken = [b.take(1) for _ in range(16)]
    for s in (0, 1, 4, 5, 8, 9, 12, 13):
        b.give(taken[s], 1)
    assert b.alloc(4, 2) == [(0, 0, 2), (0, 4, 2), (0, 8, 2), (0, 12, 2)] and b.shape["paged"] == 1
    for runs in (fa, win, frag):
        a.release(runs)
    for s in singles[1::2]:
        a.give(s, 1)
    assert (
        a.extents() == [(0, 64), (64, 64)] and a.free == 128 and not a.state.any()
    )  # never across segments


def test_reserved_grains_are_never_handed_out():
    a = kd.GrainArena("m", 0, segments=1, gps=32, reserved=[(0, 4, 8)])
    got = a.alloc(24, 1)
    assert a.free == 0 and not grains([[0, *r] for r in got]) & {(0, 0, 4 + i) for i in range(8)}
    assert int((a.state == kd.RESERVED).sum()) == 8


@pytest.mark.parametrize("ablate", [(), ("I11",)])
def test_failed_or_timed_out_copies_quarantine_their_grains(ablate):
    p = Pool(ablate, plan_due_s=1.0)
    c = chain("s", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)
    first = p.plan("r1")["tasks"]
    t = first[0]
    p.copied("r1", [], failed=[t[0]])  # the copy failed: a late write may still land in its grains
    codes = set(p.grain_codes(t[4], t[6]))
    if ablate:
        assert codes == {0}  # back on the free list at once: the fault I11 guards against
        return
    assert codes == {QUARANTINED}
    t2 = p.plan("r1")["tasks"]
    assert not grains(t[6]) & {
        g for x in t2 if x[4] == t[4] for g in grains(x[6])
    }  # never handed out again
    p.copied("r1", [], drained=[t[0]])  # the writer: nothing of that copy can land any more
    assert set(p.grain_codes(t[4], t[6])) == {0}
    p.tick(2.0)  # the other copies never reported: timed out, quarantined until gen0's link closes
    assert p.d.counts["failed_copy_timeout"] == len(first) - 1 + len(t2) and p.d.quarantine.get(
        "gen0"
    )
    p.d.peer_gone("gen0")
    assert not p.d.quarantine


# ---------------------------------------------------------------------------------------------------------------
# answers


@pytest.mark.parametrize("ablate", [(), ("I5",)])
def test_landing_parts_are_answered_wait_until_never_absent(ablate):
    p = Pool(ablate)
    c1 = chain("s", 10)
    p.prefill("r1", c1)
    p.handoff("r1", c1, 0)  # its blocks are on gen0 only: landing
    c2 = chain("s", 14, c1)
    a = p.lookup("r2", c2)
    if ablate:
        assert (a["fa"], a["resume"]) == (
            0,
            0,
        )  # answered "absent": r2 would recompute what the pool has
        return
    assert (a["fa"], a["resume"], a["ready"]) == (10, 10, 0) and a["wait_s"] > 0
    assert {s[2] for s in a["segs"]} == {"gen"}
    b, _ = p.bind("r2", 10)
    assert b["status"] == "wait" and b["wait"][0] == 0 and not b["reads"] and b["hit"] == 10
    p.land_all("r1")
    p.gen_end("r1")
    a = p.lookup("r2", c2)
    assert a["ready"] == 10 and a["wait_s"] == 0
    b, sigs = p.bind("r2", 10)
    assert b["status"] == "ok" and b["hit"] == 10 and len(b["reads"]) == 3 and b["win"][0] == 10
    assert kp.unpack_u64(sigs)[:10] == [sig_of(c1[i * H : (i + 1) * H]) for i in range(10)]


def test_a_bind_again_gets_the_same_window_target():
    p = Pool()
    c = chain("s", 6)
    p.lookup("r1", c)
    b1, _ = p.bind("r1", 0)
    b2, _ = p.bind("r1", 0)  # the first answer was lost on its way
    assert b1["write"] == b2["write"] and len(p.d.tasks) == 1


@pytest.mark.parametrize("ablate", [(), ("I1",)])
def test_a_report_about_an_older_version_is_void(ablate):
    p = Pool(ablate, check_timeout_s=1.0, task_pages=8)
    c = chain("s", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)
    first = p.plan("r1")["tasks"][0][0]
    p.copied("r1", [first])
    p.tick(2.0)  # the check timed out: planned again, the grains quarantined to the mover
    second = p.plan("r1")["tasks"][0][0]
    p.copied("r1", [second])
    p.land(second)
    s = p.seg(c, 0)
    host, version = s.host, s.version
    p.land(first)  # the first check's answer, late
    assert p.d.counts["stale_landed"] == 1
    if ablate:
        assert s.host is not host  # the stale report took the owner back: the landed copy leaked
    else:
        assert s.host is host and s.version == version and not p.d.quarantine


def test_copy_mode_writes_new_blocks_through_the_arena_and_moves_nothing():
    """TRTLLM_KV_POOL=copy (the attribution arm): the context rank writes its new FA blocks into the arena while it
    prefills, the hand-off moves nothing, the generation rank pre-copies nothing."""
    p = Pool()
    c1 = chain("s", 8)
    p.lookup("r1", c1)
    b, _ = p.bind("r1", 0, mode="copy")
    assert [x[2:4] for x in b["fa_write"]] == [[0, 4], [4, 4]] and p.seg(c1, 0).owner == "ctx"
    p.sign("r1", c1, 0, 8)
    p.win("r1", b["write"])
    for t in b["fa_write"]:
        p.copied(
            "r1", [t[0]], gen=0
        )  # (any connection may report a write; here the ctx's copies ran)
        p.land(t[0])
    assert p.seg(c1, 0).owner == p.seg(c1, 4).owner == "host"
    p.handoff("r1", c1, 0)
    assert (
        p.unit(c1, 8).pending == 0 and p.plan("r1")["tasks"] == [] and p.gen_end("r1")["hold"] == []
    )
    assert "r1" in p.d.tombs
    c2 = chain("s", 12, c1)
    p.lookup("r2", c2)
    b2, _ = p.bind("r2", 8, mode="copy")
    assert [r[4] for r in b2["reads"]] == [0, 0]  # copy mode never moves
    p.lost("r2", side="ctx", drained=False, peer="ctx0")  # its FA write [8, 12) never lands
    assert p.seg(c2, 8) is None and p.d.quarantine.get("ctx0") and p.unit(c1, 8) is not None


def test_a_bind_again_after_one_of_its_fa_rows_left_answers_the_rest():
    """A bind again keeps the context rank's first FA targets; one whose row left since is not answered again --
    the bind was refused (IndexError) and the rank's targets timed out into a quarantine it never drains. Its write
    still comes: `copied` finds nothing to check and frees its grains."""
    p = Pool(debug=False)
    c1 = chain("s", 8)
    p.lookup("r1", c1)
    b, _ = p.bind("r1", 0, mode="copy")
    (t1, t2) = b["fa_write"]
    p.d._drop_seg(p.seg(c1, 4), "test")  # (as a newer turn's rows replacing it would)
    b2, _ = p.bind("r1", 0, mode="copy")
    assert b2["status"] == "ok" and b2["fa_write"] == [t1] and not p.d.counts.get("bad_message")
    p.copied("r1", [t2[0]])
    assert t2[0] not in p.d.tasks and p.d.orphan_bytes() == 0


# ---------------------------------------------------------------------------------------------------------------
# move or copy, pins


def test_only_the_private_segments_of_the_continued_end_move():
    p = Pool()
    base = chain("sys", 8)
    p.turn("r0", base)
    a, b = chain("a", 12, base), chain("b", 12, base)
    p.turn(
        "ra", a
    )  # continues the end at 8 (moves its segments; the end at 8 is superseded once 12 landed)
    p.turn("rb", b)  # no end on its path any more: recomputes, and [0, 8) is now shared by two ends
    c = chain("c", 16, a)
    p.lookup("rc", c)
    bc, _ = p.bind("rc", 12)
    assert [r[4] for r in bc["reads"]] == [
        0,
        0,
        1,
    ]  # shared -> copy, private to the end at 12 -> move
    p.lookup("rd", chain("d", 16, a))
    bd, _ = p.bind("rd", 12)  # a second request continuing the same end: it copies
    assert [r[4] for r in bd["reads"]] == [0, 0, 0]


def continuing(p: Pool, **bind):
    """r0's end at 8 (two segments [0, 4), [4, 8), private to it, landed); r1 continues it at 12 and binds at 8: both
    segments marked to move. Returns r1's chain and bind answer."""
    base = chain("s", 8)
    p.turn("r0", base)
    c = chain("s1", 12, base)
    p.lookup("r1", c)
    b, _ = p.bind("r1", 8, max_new=1, **bind)
    assert [r[4] for r in b["reads"]] == [1, 1], b["reads"]
    return c, b


@pytest.mark.parametrize("ablate", [(), ("I60",)])
def test_m4_moves_only_the_segments_the_load_wrote_from_the_pool(ablate):
    """I60: r1 served [0, 4) from its own GPU tree and loaded only [4, 8) from the pool (used). `moved`
    makes [4, 8) its own; [0, 4) keeps its host copy -- r1's copy is other bytes than the pool's signatures -- and
    the hand-off gives the generation rank only [4, 8) and the new blocks. Ablated: the whole grant moves."""
    p = Pool(ablate=ablate, load_is_move=True)
    c, b = continuing(p)
    p.send({"op": "load_done", "peer": "ctx0", "rid": "r1", "grant": b["grant"], "used": [[4, 4]]})
    p.send({"op": "moved", "peer": "ctx0", "rid": "r1", "grants": [b["grant"]], "used": [[4, 4]]})
    assert p.seg(c, 4).owner == "ctx"
    assert p.seg(c, 0).owner == ("ctx" if ablate else "host")
    p.sign("r1", c, 8, 4)
    p.win("r1", b["write"])
    p.handoff("r1", c, 8, used=[[4, 4]])
    assert p.seg(c, 0).owner == ("gen" if ablate else "host") and p.seg(c, 4).owner == "gen"
    kept = p.d.counts.get("move_unloaded_kept_blocks", 0)
    assert kept == (0 if ablate else 4) and p.d.stats()["move_used"]["kept_blocks"] == kept
    assert not p.d.counts.get("moved_without_used") and not p.d.counts.get("load_done_without_used")


@pytest.mark.parametrize("ablate", [(), ("I60",)])
def test_an_exclusive_hand_off_moves_only_the_segments_the_load_wrote(ablate):
    """Without M4: the exclusive hand-off moves [4, 8), which r1's load wrote, and leaves [0, 4) -- served from its
    tree -- the host's (move_kept_as_copy). Ablated: both move."""
    p = Pool(ablate=ablate)
    c, b = continuing(p)
    p.send({"op": "load_done", "peer": "ctx0", "rid": "r1", "grant": b["grant"], "used": [[4, 4]]})
    p.sign("r1", c, 8, 4)
    p.win("r1", b["write"])
    p.handoff("r1", c, 8, used=[[4, 4]])
    assert p.seg(c, 4).owner == "gen" and p.seg(c, 0).owner == ("gen" if ablate else "host")
    assert p.d.counts.get("move_unloaded_kept_blocks", 0) == (0 if ablate else 4)


@pytest.mark.parametrize("ablate", [(), ("I60",)])
def test_a_load_done_lets_go_of_the_pins_of_what_it_did_not_load(ablate):
    """The bind pinned both segments to move; r1's load wrote only [4, 8): at its load_done [0, 4) is unmarked and
    unpinned -- the LRU's again, not held to the hand-off for a move that will not come (move_marks_released_blocks);
    [4, 8) stays pinned. Ablated: both stay pinned to the hand-off."""
    p = Pool(ablate=ablate)
    c, b = continuing(p)
    a, k = p.seg(c, 0), p.seg(c, 4)
    assert a.host.readers == 1 and k.host.readers == 1
    p.send({"op": "load_done", "peer": "ctx0", "rid": "r1", "grant": b["grant"], "used": [[4, 4]]})
    assert k.move_by == "r1" and k.host.readers == 1
    if ablate:
        assert (
            a.move_by == "r1"
            and a.host.readers == 1
            and not p.d.counts.get("move_marks_released_blocks")
        )
        return
    assert (
        a.move_by is None
        and a.host.readers == 0
        and p.d.counts.get("move_marks_released_blocks") == 4
    )
    assert p.d.stats()["move_used"]["marks_released_blocks"] == 4
    p.sign("r1", c, 8, 4)
    p.win("r1", b["write"])
    p.handoff("r1", c, 8, used=[[4, 4]])
    assert a.owner == "host" and k.owner == "gen" and a.host.readers == 0
    assert p.d.counts.get("move_unloaded_kept_blocks") == 4  # (counted once, at the load_done)


@pytest.mark.parametrize("local", [True, False])
def test_blocks_its_context_rank_served_from_its_own_tree_are_no_misses(local):
    """A stale_delete: a turn that continued the latest end from its rank's own GPU tree -- loaded 0,
    granted 0 -- had the pool's rows [0, 8) counted as recomputed. With the hand-off's `local` they are not
    (miss_local_excluded_blocks); without it, as before, counted (handoff_without_local)."""
    p = Pool()
    base = chain("s", 8)
    p.turn("r0", base)
    c = chain("s1", 12, base)
    p.lookup("r1", c)
    b, _ = p.bind("r1", 0)  # its tree holds [0, 8): it loads nothing
    p.sign("r1", c, 8, 4)
    p.win("r1", b["write"])
    before = p.d.counts.get("handoff_without_local", 0)  # (r0's hand-off has none)
    p.handoff("r1", c, 0, signed_from=8, used=[], **({"local": [[0, 8]]} if local else {}))
    assert p.unit(c, 12) is not None
    misses = sum(
        v
        for k, v in p.d.counts.items()
        if k.startswith("miss_") and k != "miss_local_excluded_blocks"
    )
    assert misses == (0 if local else 8), p.d.counts
    st = p.d.stats()["move_used"]
    assert (st["miss_local_excluded_blocks"], st["handoff_without_local"] - before) == (
        (8, 0) if local else (0, 1)
    )


def test_without_used_a_move_falls_back_to_the_binds_range_and_is_counted():
    """An old context side (no `used`): the grant's [from, hit) decides, as before -- counted on the stats line, a
    gated run's must be 0."""
    p = Pool(load_is_move=True)
    c, b = continuing(p)
    p.load_done("r1", b["grant"])
    p.send({"op": "moved", "peer": "ctx0", "rid": "r1", "grants": [b["grant"]]})
    assert p.seg(c, 0).owner == p.seg(c, 4).owner == "ctx"
    st = p.d.stats()["move_used"]
    assert (
        st["moved_without_used"] == 1
        and st["load_done_without_used"] == 1
        and st["kept_blocks"] == 0
    )


def test_a_segment_only_partly_written_from_the_pool_keeps_its_host_copy():
    """`used` covers [2, 8): segment [0, 4) was only half loaded -- it never moves half a row: kept whole."""
    p = Pool(load_is_move=True)
    c, b = continuing(p)
    p.send({"op": "load_done", "peer": "ctx0", "rid": "r1", "grant": b["grant"], "used": [[2, 6]]})
    p.send({"op": "moved", "peer": "ctx0", "rid": "r1", "grants": [b["grant"]], "used": [[2, 6]]})
    assert p.seg(c, 0).owner == "host" and p.seg(c, 4).owner == "ctx"


def test_the_kill_switch_restores_the_whole_grant_move():
    p = Pool(load_is_move=True, move_used_only=False)
    c, b = continuing(p)
    p.send({"op": "load_done", "peer": "ctx0", "rid": "r1", "grant": b["grant"], "used": [[4, 4]]})
    p.send({"op": "moved", "peer": "ctx0", "rid": "r1", "grants": [b["grant"]], "used": [[4, 4]]})
    assert p.seg(c, 0).owner == p.seg(c, 4).owner == "ctx"


@pytest.mark.parametrize("ablate", [(), ("I14",)])
def test_a_moved_segment_stays_pinned_from_bind_to_hand_off(ablate):
    p = Pool(ablate)
    base = chain("sys", 8)
    p.turn("r0", base)
    p.turn("ra", chain("a", 12, base))
    p.turn("rb", chain("b", 12, base))
    c = chain("c", 16, chain("a", 12, base))
    b = p.prefill("rc", c)  # its load is done
    moves = [r[4] for r in b["reads"]]
    s = p.seg(c, 8)
    if ablate:
        assert moves == [1, 1, 1]  # the shared segments move too
        assert (
            s.host.readers == 0
        )  # and the pin ended at load_done: the end at 12 can be evicted before the hand-off
        return
    assert moves == [0, 0, 1] and s.move_by == "rc" and s.host.readers == 1
    assert not p.d._evictable(p.unit(c, 12))
    p.lost(
        "rc", side="ctx", peer="ctx0"
    )  # cancelled before the hand-off: the host copy is still the owner
    assert s.owner == "host" and s.host.readers == 0 and s.move_by is None


def test_a_fork_cuts_a_segment_under_its_readers_and_its_landing():
    p = Pool(task_pages=64)
    a = chain("s", 8)
    p.turn("ra", a)
    c = chain("s", 12, a)
    p.lookup("rc", c)
    bc, _ = p.bind("rc", 8)  # rc continues the end at 8: both segments move; its copies still run
    b = chain("b", 9, a[: 6 * H])  # shares [0, 6) and forks inside [4, 8)
    p.prefill("rb", b)
    p.handoff("rb", b, 0)
    s46, s68 = p.seg(a, 4), p.seg(a, 6)
    assert (s46.n, s68.n) == (2, 2) and s46.host.readers == s68.host.readers == 1
    assert len(p.unit(a, 8).path) == 3 and [s.n for s in p.unit(b, 9).path] == [4, 2, 2, 1]
    p.load_done("rc", bc["grant"])
    p.sign("rc", c, 8, 4)
    p.win("rc", bc["write"])
    p.handoff("rc", c, 8)
    # [0, 6) is shared with rb's end since the fork: kept as copies; only [6, 8) was still private to the end at 8
    assert (p.seg(a, 0).owner, s46.owner, s68.owner) == ("host", "host", "gen")
    assert p.d.counts["move_kept_as_copy"] == 2
    t = p.plan("rc")["tasks"]
    b2 = chain("e", 11, c[: 10 * H])  # forks inside rc's new segment [8, 12) while it lands
    p.prefill("re", b2)
    p.handoff("re", b2, 0)
    assert p.seg(c, 8).n == 2 and p.seg(c, 10).task is p.seg(c, 8).task
    for x in t:
        p.copied("rc", [x[0]])
        p.land(x[0])
    assert p.seg(c, 8).owner == p.seg(c, 10).owner == "host" and p.unit(c, 12).pending == 0


# ---------------------------------------------------------------------------------------------------------------
# signatures and scans


@pytest.mark.parametrize("ablate", [(), ("I12",)])
def test_a_landing_that_does_not_match_the_writer_is_refused_never_re_signed(ablate):
    p = Pool(ablate, task_pages=8)
    c = chain("s", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)
    t = p.plan("r1")["tasks"][0]
    p.copied("r1", [t[0]])
    s = p.seg(c, 0)
    want = s.sigs
    p.land(
        t[0], mismatch=1, payload=kp.pack_u64([1] * t[3])
    )  # a mover that would sign what it read
    if ablate:
        assert s.owner == "host" and s.sigs != want  # the wrong bytes became the reference
        return
    assert s.owner == "gen" and s.sigs == want and p.d.counts["refused_mismatch"] == 1
    t2 = p.plan("r1")["tasks"][0]  # another attempt: gen0 still holds the pages (I2)
    p.copied("r1", [t2[0]])
    p.land(t2[0])
    assert s.owner == "host"


def test_a_second_writer_must_match_the_first_writers_signatures():
    p = Pool()
    said = []
    p.d.say = said.append
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 12, c1)
    p.lookup("r2", c2)
    b, _ = p.bind("r2", 0)  # r2 recomputes [0, 8) and gets block 3 different
    sigs = [sig_of(c2[i * H : (i + 1) * H]) for i in range(12)]
    sigs[3] ^= 1
    p.send(
        {
            "op": "sig",
            "peer": "mv:m0",
            "rid": "r2",
            "group": FA,
            "pages": 12,
            "meta": {"first": 0},
            "ok": True,
            "nonfinite": 0,
            "bad_pages": 0,
            "mismatch_pages": 0,
        },
        kp.pack_u64(sigs),
    )
    assert p.d.counts["sig_conflict"] == 1
    assert said == [
        "[kv-pool directory] sig_conflict 1: request r2 (context peer ctx0) signed blocks [0, 12) "
        "differently from writer r1 at [3, 4): its new end is void"
    ]  # (rate-limited: the first 20)
    p.win("r2", b["write"])
    p.handoff("r2", c2, 0)
    assert p.unit(c2, 12) is None and p.seg(c2, 8) is None  # its new end is void
    assert p.seg(c2, 0).sigs[3 * 8 : 4 * 8] == kp.pack_u64(
        [sig_of(c2[3 * H : 4 * H])]
    )  # the first writer's stays


def test_drop_ok_goes_only_to_a_hand_off_that_registered_its_end():
    """M3: a context rank that would drop its chain (want_drop) hears drop_ok only once the pool registered the
    request's end -- never after a hand-off that registered none (here its writer's signature conflicted): the rank's
    copy may be the only one; counted (drop_ok_withheld)."""
    p = Pool()
    c1 = chain("s", 8)
    p.prefill("r1", c1)
    p.box.clear()
    p.handoff("r1", c1, 0, want_drop=True)
    assert [m for _, m, _ in p.box if m["op"] == "drop_ok"] == [{"op": "drop_ok", "rid": "r1"}]
    assert p.unit(c1, 8) is not None
    c2 = chain("s", 12, c1)
    p.lookup("r2", c2)
    b, _ = p.bind("r2", 0)
    sigs = [sig_of(c2[i * H : (i + 1) * H]) for i in range(12)]
    sigs[3] ^= 1
    p.send(
        {
            "op": "sig",
            "peer": "mv:m0",
            "rid": "r2",
            "group": FA,
            "pages": 12,
            "meta": {"first": 0},
            "ok": True,
            "nonfinite": 0,
            "bad_pages": 0,
            "mismatch_pages": 0,
        },
        kp.pack_u64(sigs),
    )
    p.win("r2", b["write"])
    p.box.clear()
    p.handoff("r2", c2, 0, want_drop=True)
    assert p.unit(c2, 12) is None and not [m for _, m, _ in p.box if m["op"] == "drop_ok"]
    assert p.d.counts["drop_ok_withheld"] == 1


@pytest.mark.parametrize("ablate", [(), ("I10",)])
def test_non_finite_or_wrong_width_pages_are_never_owned(ablate):
    p = Pool(ablate)
    p.d.regions = {WIN: ["e4m3", "bf16"], FA: ["e4m3"]}  # what a layout document gives
    c = chain("s", 8)
    p.lookup("r1", c)
    b, _ = p.bind("r1", 0)
    p.sign(
        "r1", c, 0, 8, nonfinite=3
    )  # NaN in the new blocks: the mover says not ok and still signs
    p.win("r1", b["write"])
    p.handoff("r1", c, 0)
    assert (p.unit(c, 8) is not None) == bool(ablate)
    c2 = chain("t", 8)
    p.lookup("r2", c2)
    b2, _ = p.bind("r2", 0)
    p.sign("r2", c2, 0, 8)
    p.win("r2", b2["write"], regions=[["e4m3", 0], ["e4m3", 0]])  # the BF16 region scanned as e4m3
    assert p.d.counts.get("win_refused", 0) == (0 if ablate else 1)


# ---------------------------------------------------------------------------------------------------------------
# the generation side


def test_a_hand_off_without_its_writers_signed_range_is_refused():
    """`signed_from` is required (I22), never guessed: a hand-off without it is not taken -- the request goes
    (tombstoned, its window with it), counted on the stats line; its generation rank is told the request is gone."""
    p = Pool()
    c = chain("a", 8)
    p.prefill("ra", c)
    p.handoff("ra", c, 0, signed_from=None)
    assert (
        p.d.counts.get("handoff_refused") == 1 and p.d.counts.get("lost_req_handoff_refused") == 1
    )
    assert "ra" in p.d.tombs and p.unit(c, 8) is None and not p.d.counts.get("handoffs")
    assert p.d.stats()["handoff_refused"] == 1
    assert p.plan("ra")["status"] == kp.GONE


@pytest.mark.parametrize("ablate", [(), ("I22",)])
def test_a_hand_off_never_makes_rows_its_writer_does_not_sign_its_own(ablate):
    """A request's lookup finds [0, 8) owned -- another request's rows, still landing on its generation rank -- so
    its writer's save dedupe signs only its new blocks [8, 12) (signed_from 8). Those rows go before its hand-off
    (their request's generation rank lost them): the walk ends at 0, below signed_from. No new end, counted
    (handoff_unsigned_prefix, requests and blocks). Ablated (I22): [0, 8) become this request's rows, its generation
    rank pre-copies them, and their check waits for signatures that never come until it gives up -- the end goes
    (tail_sig_timeout), with every end built on those rows meanwhile."""
    p = Pool(ablate)
    base = chain("sys", 8)
    p.prefill("r0", base)
    p.handoff("r0", base, 0)  # exclusive: [0, 8) are r0's generation rank's, landing
    c = chain("b", 12, base)
    assert p.lookup("rb", c)["fa"] == 8  # owned: its writer's save dedupe leaves them out
    bind, _ = p.bind("rb", 0)
    p.sign("rb", c, 8, 4)
    p.win("rb", bind["write"])
    p.lost("r0", side="gen")  # r0's generation rank lost its KV: its rows of [0, 8) go
    assert p.seg(c, 0) is None
    p.handoff("rb", c, 0, signed_from=8)
    tasks = p.plan("rb")["tasks"]
    if not ablate:
        assert p.unit(c, 12) is None and tasks == [] and p.seg(c, 0) is None
        assert (
            p.d.counts.get("handoff_unsigned_prefix"),
            p.d.counts.get("handoff_unsigned_prefix_blocks"),
        ) == (1, 8)
        assert p.d.stats()["handoff_unsigned_prefix"] == {"requests": 1, "blocks": 8}
        assert p.d.counts.get("handoff_no_end_unsigned_prefix") == 1 and not p.d.counts.get(
            "handoff_no_end_repeat"
        )
        return
    assert p.unit(c, 12) is not None and p.seg(c, 0).rid == "rb" and p.seg(c, 0).known == 0
    assert {t[2] for t in tasks} >= {0}
    for t in tasks:
        p.copied("rb", [t[0]])
    p.tick(kd.DEFAULTS["sig_wait_s"] + 1)
    assert p.d.counts.get("void_tail_sig_timeout") == 1 and p.unit(c, 12) is None


def _no_end_no_window(p):
    c = chain("a", 8)
    p.lookup("ra", c)
    p.bind("ra", 0, win_pages=0)
    p.sign("ra", c, 0, 8)
    p.handoff("ra", c, 0)


def _no_end_win_failed(p):
    c = chain("a", 8)
    p.lookup("ra", c)
    b, _ = p.bind("ra", 0)
    p.sign("ra", c, 0, 8)
    p.send({"op": "copied", "peer": "ctx0", "rid": "ra", "failed": [b["write"]["task"]]})
    p.handoff("ra", c, 0)


def _no_end_win_refused(p):
    c = chain("a", 8)
    p.lookup("ra", c)
    b, _ = p.bind("ra", 0)
    p.sign("ra", c, 0, 8)
    p.win("ra", b["write"], nonfinite=1)
    p.handoff("ra", c, 0)


def _no_end_sig_bad(p):
    c = chain("a", 8)
    p.lookup("ra", c)
    b, _ = p.bind("ra", 0)
    p.sign("ra", c, 0, 8, nonfinite=1)
    p.win("ra", b["write"])
    p.handoff("ra", c, 0)


def _no_end_duplicate(p):
    c = chain("a", 8)
    p.turn("r0", c)
    p.prefill("ra", c, hit=0)
    p.handoff("ra", c, 0)


def _no_end_after_tomb_expired(p):
    c = chain("a", 8)
    p.lookup("ra", c)
    p.tick(p.d.lookup_ttl_s + 1.0)
    p.handoff("ra", c, 0)


def _no_end_unknown(p):
    p.handoff("ra", chain("a", 8), 0)


def _no_end_refused(p):
    c = chain("a", 8)
    p.prefill("ra", c)
    p.handoff("ra", c, 0, signed_from=None)


NO_END = {
    "no_window": _no_end_no_window,
    "win_failed": _no_end_win_failed,
    "win_refused": _no_end_win_refused,
    "sig_bad": _no_end_sig_bad,
    "duplicate": _no_end_duplicate,
    "after_tomb_expired": _no_end_after_tomb_expired,
    "unknown": _no_end_unknown,
    "refused": _no_end_refused,
}


@pytest.mark.parametrize("reason", sorted(NO_END))
def test_a_hand_off_that_registers_no_end_is_counted_by_why(reason):
    """Every hand-off without a new end counts under one reason (handoff_no_end_<reason>, its blocks: the 8 a next
    turn misses), on the stats line (handoff_no_end) -- readouts only."""
    p = Pool()
    NO_END[reason](p)
    assert p.unit(chain("a", 8), 8) is None or reason == "duplicate"
    got = {
        k: v
        for k, v in p.d.counts.items()
        if k.startswith("handoff_no_end_") and not k.endswith("_blocks")
    }
    assert got == {f"handoff_no_end_{reason}": 1}, p.d.counts
    assert p.d.counts[f"handoff_no_end_{reason}_blocks"] == 8 and p.d.counts["handoff_no_end"] == 1
    assert p.d.stats()["handoff_no_end"] == {"total": [1, 8], reason: [1, 8]}


def test_a_conversation_whose_prefix_only_its_context_tree_holds_misses_every_turn():
    """The repeat (a run's two 400k conversations: 14 turns, none pooled): a turn registers no end, so its
    blocks live only in its context rank's tree; the next turn reuses them there -- its writer signs only its new
    blocks (signed_from 8) -- and the pool holds none of them: no new end (unsigned_prefix), counted as a repeat
    of the turn before (handoff_no_end_repeat), and so on every turn while the tree keeps them."""
    p = Pool()
    c1 = chain("conv", 8)
    _no_end_no_window_on(p, "t1", c1)
    c2 = chain("conv", 12, c1)
    p.lookup("t2", c2)
    b, _ = p.bind("t2", 0)
    p.sign("t2", c2, 8, 4)
    p.win("t2", b["write"])
    p.handoff("t2", c2, 0, signed_from=8)
    c3 = chain("conv", 16, c2)
    p.lookup("t3", c3)
    b, _ = p.bind("t3", 0)
    p.sign("t3", c3, 12, 4)
    p.win("t3", b["write"])
    p.handoff("t3", c3, 0, signed_from=12)
    assert p.unit(c2, 12) is None and p.unit(c3, 16) is None
    assert (
        p.d.counts.get("handoff_no_end_unsigned_prefix") == 2
        and p.d.counts.get("handoff_no_end_repeat") == 2
    )
    assert p.d.counts.get("handoff_no_end_repeat_unsigned_prefix") == 2
    assert p.d.stats()["handoff_no_end"]["repeat"] == [2, 12 + 16]


def _no_end_no_window_on(p, rid, c):
    p.lookup(rid, c)
    p.bind(rid, 0, win_pages=0)
    p.sign(rid, c, 0, len(c) // kp.HASH_BYTES)
    p.handoff(rid, c, 0)


@pytest.mark.parametrize("ablate", [(), ("I4",)])
def test_gen_end_holds_what_has_not_landed(ablate):
    p = Pool(ablate)
    c = chain("s", 10)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)
    hold = p.gen_end("r1")["hold"]
    assert hold == ([] if ablate else [[0, 4], [4, 4], [8, 2]])
    p.land_all("r1")
    assert "r1" in p.d.tombs and p.unit(c, 10).pending == 0


def test_gen_end_before_the_hand_off_holds_everything():
    p = Pool()
    c = chain("s", 6)
    p.prefill("r1", c)
    assert p.gen_end("r1")["hold"] == [[0, 6]]  # the hand-off is still on its way
    p.handoff("r1", c, 0)
    p.land_all("r1")
    assert "r1" in p.d.tombs and p.unit(c, 6).pending == 0


def gen_rows(p: Pool, peer: str = "gen0"):
    """Its `landed` rows, without a task-0 row's cause (pull / moved / lost)."""
    return [r[:5] for d, m, _ in p.box if d == peer and m["op"] == "landed" for r in m["tasks"]]


def test_what_a_decoding_rank_holds_that_the_host_owns_too_is_a_duplicate():
    """While a chain decodes, its rank holds all of it: the host-owned blocks of an inclusive chain (its resumed
    prefix), and of an exclusive one what landed since, are duplicates until its gen_end; unique_bytes counts every
    block once, by its owner, and never these."""
    page = 2 * kp.GRAIN_BYTES
    p = Pool()
    c1 = chain("s", 8)
    p.turn("r0", c1)
    c2 = chain("s2", 12, c1)
    p.prefill("r1", c2)
    p.handoff(
        "r1", c2, 8, max_new=None
    )  # unscored: inclusive -- [0, 8) stay on the host, [8, 12) the rank's
    assert p.d.dup_gen_bytes() == {
        "inclusive": {"g/0": 8 * page},
        "exclusive": {},
        "exclusive_by_reason": NONE,
    }
    assert p.d.stats()["dup_gen_inclusive_bytes"] == {"g/0": 8 * page}
    assert p.d.unique_bytes()["gen"] == {"g/0": 4 * page}  # its own blocks, once
    p.gen_end("r1")
    assert p.d.dup_gen_bytes() == {"inclusive": {}, "exclusive": {}, "exclusive_by_reason": NONE}
    q = Pool()
    c = chain("x", 8)
    q.prefill("r1", c)
    q.handoff("r1", c, 0)  # scored, the threshold at 0: exclusive, all of it the rank's
    assert q.d.dup_gen_bytes()["exclusive"] == {}
    q.land_all("r1")  # landed while it decodes: on the host too
    assert (
        q.d.dup_gen_bytes()["exclusive"] == {"g/0": 8 * page}
        and q.d.stats()["dup_gen_exclusive_bytes"]
    )
    q.gen_end("r1")
    assert q.d.dup_gen_bytes() == {"inclusive": {}, "exclusive": {}, "exclusive_by_reason": NONE}


#: dup_gen_exclusive_by_reason with nothing in it
NONE = dict.fromkeys(kd.DUP_GEN_EXCLUSIVE_REASONS, 0)


def test_a_decoding_ranks_exclusive_duplicates_are_split_by_why_and_sum_to_the_total():
    """dup_gen_exclusive_by_reason (readout): rB forked r0's chain at block 4, so r0's row [0, 4) is shared; rA
    continues r0 exclusively -- [4, 8), private, moves; [0, 4) stays on the host (shared) while rA decodes. Once rA's
    blocks land, [4, 12) are host-owned too (landed_during_decode). Each time the reasons sum to the total."""
    page = 2 * kp.GRAIN_BYTES
    p = Pool()
    base = chain("s", 8)
    p.turn("r0", base)
    cb = chain("b", 8, base[: 4 * kp.HASH_BYTES])
    p.prefill("rB", cb, hit=0)
    p.handoff("rB", cb, 0)
    p.land_all("rB")
    p.gen_end("rB")
    ca = chain("a", 12, base)
    assert p.prefill("rA", ca)["hit"] == 8
    p.handoff("rA", ca, 8)
    dup = p.d.dup_gen_bytes()
    assert dup["exclusive"] == {"g/0": 4 * page} and dup["exclusive_by_reason"] == dict(
        NONE, shared=4 * page
    ), dup
    p.tick(1.0)
    p.land_all("rA")
    dup = p.d.dup_gen_bytes()
    assert dup["exclusive"] == {"g/0": 12 * page}, dup
    assert dup["exclusive_by_reason"] == dict(
        NONE, shared=4 * page, landed_during_decode=8 * page
    ), dup
    st = p.d.stats()
    assert sum(st["dup_gen_exclusive_by_reason"].values()) == sum(
        st["dup_gen_exclusive_bytes"].values()
    )


@pytest.mark.parametrize("ablate", [(), ("I19",)])
def test_a_gen_end_before_its_hand_off_is_corrected_at_the_hand_off(ablate):
    """I19: a rank told to hold everything lets go of a block only on a `landed` row. At the hand-off every block it
    does not own -- here the 8 resumed ones of an inclusive next turn, landed at the host -- is given up in a task-0
    row; ablated, nothing tells it, and it holds them (asking for their plan) for good."""
    p = Pool(ablate)
    c = chain("s", 8)
    p.turn("r0", c)
    c2 = chain("s2", 12, c)
    p.prefill("r1", c2)
    assert p.gen_end("r1")["hold"] == [[0, 12]]  # the hand-off is still on its way
    p.box.clear()
    p.handoff("r1", c2, 8, max_new=None)  # unscored: inclusive, only the new blocks are the rank's
    assert gen_rows(p) == ([] if ablate else [[0, 0, 8, False, False]])
    assert p.gen_end("r1")["hold"] == [[8, 4]] and p.d.counts.get("unheld_blocks", 0) == (
        0 if ablate else 8
    )


@pytest.mark.parametrize("ablate", [(), ("I20",)])
def test_a_segment_dropped_from_a_planned_pre_copy_names_its_task(ablate):
    """I20 (the integrated world's DEP16 leak): a task-0 row only releases blocks, so a rank whose task's blocks all
    went that way forgets the task with its request. The new blocks' sig comes back non-finite while their pre-copies
    are planned: each row giving them up names its task -- then a task-0 row for the same blocks, should the rank
    have dropped the task meanwhile -- the rank retires and drains it, and here it is retired at once, its grains
    quarantined to the rank until that drain. Ablated (task-0 rows, the tasks kept planned) the rank never drains
    them: at their deadline they are quarantined to it for good."""
    p = Pool(ablate, plan_due_s=1.0)
    c = chain("s", 8)
    p.lookup("r1", c)
    answer, _ = p.bind("r1", 0, 2)
    p.sign("r1", c, 0, 4)
    p.win("r1", answer["write"])
    p.handoff("r1", c, 0)
    (t1,), (t2,) = p.plan("r1", pages=4)["tasks"], p.plan("r1", pages=4)["tasks"]
    p.box.clear()
    p.sign("r1", c, 4, 4, nonfinite=1)  # refused: the new end is void while both are planned
    named = [] if ablate else [[t[0], t[2], 4, False, False] for t in (t1, t2)]
    assert sorted(gen_rows(p)) == sorted(named + [[0, t[2], 4, False, False] for t in (t1, t2)])
    if (
        not ablate
    ):  # what the rank answers: both retired before it issued them, nothing of them writes
        assert (
            p.d.counts["unplanned_tasks"] == 2
            and not p.d.tasks
            and len(p.d.quarantine["gen0"]) == 2
        )
        p.copied("r1", [], drained=[t1[0], t2[0]])
        assert not p.d.quarantine and p.d.orphan_bytes() == 0
    p.tick(2.0)
    assert bool(p.d.quarantine.get("gen0")) == bool(ablate)


def test_rows_about_a_named_task_after_the_first_are_task_0():
    """I20's order: a part lost from a planned task takes the task's other parts out of it too, their retry rows
    naming it first (the rank retires it and asks again); every later row about it is task-0 -- here the rest of the
    void end, given up -- since a rank honours only the first row about a task. Retired at once, its grains wait for
    its drain."""
    p = Pool(plan_due_s=1.0)
    c = chain("s", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)
    (t,) = p.plan("r1")["tasks"]
    assert (t[2], t[3]) == (0, 8)
    p.box.clear()
    p.d._lose(p.seg(c, 4), "test")  # (as a refused sig or a lost grant would)
    p.tick(0.0)  # its notes go out
    assert gen_rows(p) == [
        [t[0], 0, 4, False, True],
        [0, 4, 4, False, False],
        [0, 0, 4, False, False],
    ]
    assert t[0] not in p.d.tasks and p.d.counts["unplanned_tasks"] == 1 and p.d.quarantine["gen0"]
    p.copied("r1", [], drained=[t[0]])
    assert not p.d.quarantine and p.d.orphan_bytes() == 0
    p.tick(2.0)
    assert not p.d.quarantine


def test_a_request_is_done_only_once_its_rank_drained_what_it_owes():
    """I20 (the integrated world's G1 seed 4 with a 1 s bind wait): a rank answered `gone` past its decode drops the
    request's tasks without a word. So a request whose unplanned pre-copies still wait for its rank's drain is not
    done: the rank's next plan is answered ok, nothing left, and the drain the named rows bring makes it done."""
    p = Pool(plan_due_s=1.0)
    c = chain("s", 8)
    p.lookup("r1", c)
    answer, _ = p.bind("r1", 0, 2)
    p.sign("r1", c, 0, 4)
    p.win("r1", answer["write"])
    p.handoff("r1", c, 0)
    p.gen_end("r1")  # its decode ended
    (t1,), (t2,) = p.plan("r1", pages=4)["tasks"], p.plan("r1", pages=4)["tasks"]
    p.sign(
        "r1", c, 4, 4, nonfinite=1
    )  # the new end is void: nothing left of it but what the rank owes
    assert "r1" not in p.d.tombs and (lambda a: (a["status"], a["tasks"], a["left"]))(
        p.plan("r1")
    ) == ("ok", [], 0)
    p.copied("r1", [], drained=[t1[0], t2[0]])
    assert "r1" in p.d.tombs and not p.d.quarantine and p.plan("r1")["status"] == "gone"


@pytest.mark.parametrize("ablate", [(), ("I20",)])
def test_a_lost_that_says_drained_frees_what_its_tasks_left_quarantined(ablate):
    """A pre-copy that timed out is quarantined to its rank until it drains that task; a `lost` whose `drained` says
    nothing of the rank's writes runs any more drains them all -- also after the request's tombstone (it can come
    after the directory let the request go)."""
    p = Pool(ablate, plan_due_s=1.0)
    c = chain("s", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)
    p.plan("r1")
    p.tick(2.0)  # never reported: timed out, quarantined to gen0, planned again
    assert p.d.quarantine["gen0"] and p.d.counts["failed_copy_timeout"] == 1
    p.lost("r1", drained=True)
    assert bool(p.d.quarantine.get("gen0")) == bool(ablate) and "r1" in p.d.tombs
    q = Pool(ablate, plan_due_s=1.0)
    q.prefill("r1", c)
    q.handoff("r1", c, 0)
    q.plan("r1")
    q.tick(2.0)
    q.lost(
        "r1", drained=False, peer="ctx0"
    )  # its context rank goes first: tombstoned, gen0's tasks still out
    assert "r1" in q.d.tombs and q.d.quarantine["gen0"]
    q.lost("r1", drained=True)  # the rank's own lost, after the tombstone
    assert bool(q.d.quarantine.get("gen0")) == bool(ablate) and q.d.counts["lost_after_tomb"] == 1


UNIT = 4 << 20
BPS = int(2.5 * (1 << 30))  # the starting budget (precopy_gibps 2.5)


@pytest.mark.parametrize("ablate", [(), ("I9",)])
def test_every_rank_of_an_instance_gets_the_same_per_step_quota(ablate):
    """quota_bytes is the instance's (I9): whole 4 MiB units of its budget x the shortest step its ranks reported;
    with I9 ablated each rank gets its own step's, under the same epoch."""
    p = Pool(ablate)
    c1, c2 = chain("a", 12), chain("b", 4)
    p.prefill("r1", c1)
    p.handoff("r1", c1, 0, gen=0)
    p.prefill("r2", c2)
    p.handoff("r2", c2, 0, gen=1)
    a1 = p.plan("r1", 0, step_s=0.036, tok_per_step=1.0)  # 2.5 GiB/s x 36 ms = 23.04 units
    a2 = p.plan("r2", 1, step_s=0.040, tok_per_step=1.0)  # its own step would make 25.6
    assert a1["quota_bps"] == a2["quota_bps"] == BPS and a1["quota_epoch"] == a2["quota_epoch"] == 1
    if ablate:
        assert (a1["quota_bytes"], a2["quota_bytes"]) == (23 * UNIT, 25 * UNIT)
    else:
        assert a1["quota_bytes"] == a2["quota_bytes"] == 23 * UNIT


def test_the_quota_moves_to_a_new_epoch_only_one_unit_down_or_two_up():
    p = Pool()
    c = chain("a", 4)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)
    seen = []
    for step in (0.036, 0.0365, 0.0375, 0.040, 0.0375, 0.024):  # units 23, 23, 24, 25, 24, 15
        a = p.plan("r1", step_s=step)
        seen.append((a["quota_bytes"] // UNIT, a["quota_epoch"]))
        p.t += 1.0
    assert seen == [(23, 1), (23, 1), (23, 1), (25, 2), (24, 3), (15, 4)]
    p.t += 11.0  # no fresh report: the nominal step (precopy_step_s 50 ms) -> 32 units
    a = p.plan("r1")
    assert (a["quota_bytes"] // UNIT, a["quota_epoch"]) == (32, 5)
    w, _ = p.ask({"op": "precopy_plan", "peer": "gen0", "rid": "nobody", "gen": ["g", 0, "x"]})
    assert (w["status"], w["quota_bytes"], w["quota_epoch"]) == ("gone", 0, 0)
    assert p.d.stats()["precopy"]["g"]["quota"] == [32 * UNIT, 5]


# ---------------------------------------------------------------------------------------------------------------
# eviction


@pytest.mark.parametrize("ablate", [(), ("I6",)])
def test_eviction_takes_whole_leaf_units_oldest_by_last_real_use(ablate):
    p = Pool(ablate, segments=1, gps=32)
    a, b = chain("a", 8), chain("b", 8)
    p.turn("ra", a)
    p.t += 10
    p.turn("rb", b)
    p.t += 10
    p.lookup("ra2", a)  # a real use of a's end: b's end is the oldest now
    p.t += 10
    p.turn("rc", chain("c", 8))
    ev = [e for k, e in p.d.events if k == "evict"]
    gone, kept = (a, b) if ablate else (b, a)
    # rc's window goes into the context machine's arena (I15), which holds both ends' windows: b's end goes there
    assert (
        ev
        and ev[0]["key"] == gone[7 * H : 8 * H]
        and ev[0]["how"] == "local"
        and ev[0]["machine"] == "m0"
    )
    assert (
        p.unit(gone, 8) is None and p.seg(gone, 0) is None and p.seg(gone, 4) is None
    )  # the whole unit
    assert p.unit(kept, 8) is not None


@pytest.mark.parametrize("ablate", [(), ("I7",)])
def test_eviction_never_leaves_a_unit_with_a_hole(ablate):
    p = Pool(ablate, segments=1, gps=32, debug=not ablate)
    base = chain("sys", 8)
    p.turn("r0", base)
    p.turn("ra", chain("a", 12, base))  # the end at 12 hangs from [0, 8)
    p.t += 10
    p.turn("rb", chain("b", 8))
    p.t += 10
    p.turn("rc", chain("c", 8))
    holes = [
        u
        for u in p.d.units.values()
        if u.win.state == kp.LEAVING or any(p.d.segs.get(s.key) is not s for s in u.path)
    ]
    orphans = [s for s in p.d.segs.values() if not s.units]
    assert bool(holes or orphans) == bool(ablate)


def test_the_room_valve_gives_up_the_oldest_landing_unit_when_nothing_is_evictable():
    """Every grain of the generation machine's arena is held by ends still landing (their last parts on generation
    ranks), nothing there is evictable, and a pre-copy finds no room: the oldest such unit of another request is given
    up (void_room), its rank told to release what it still holds, and the plan goes on in its grains -- never a
    deadlock, never a spill to the context machine (I15)."""
    p = Pool(segments=1, gps=21)  # m0: three 7-grain windows; m1: two 8-grain segments and 5 grains
    for rid, name in (("ra", "a"), ("rb", "b")):
        c = chain(name, 8)
        p.prefill(rid, c, win_pages=1)
        p.handoff(rid, c, 0)
        t = p.plan(rid, pages=4)["tasks"]  # only its first segment now: 8 grains of m1
        p.copied(rid, [x[0] for x in t])
        for x in t:
            p.land(x[0])
        assert p.unit(c, 8).pending == 1  # its second segment is still on the generation rank
        p.t += 1
    c = chain("c", 4)
    p.prefill("rc", c, win_pages=1)
    p.handoff("rc", c, 0)
    p.box.clear()
    got = p.plan("rc")
    notes = [
        row for _, m, _ in p.box if m["op"] == "landed" and m["rid"] == "ra" for row in m["tasks"]
    ]
    assert p.d.counts.get("void_room") == 1 and p.unit(chain("a", 8), 8) is None
    assert got["status"] == "ok" and got["tasks"] and p.unit(chain("b", 8), 8) is not None
    assert {t[4] for t in got["tasks"]} == {"m1"}
    assert notes and all(
        not ok and not retry and cause == "lost" for _, _, _, ok, retry, cause in notes
    )  # ra's
    #                                                                                    rank: release, given up


def test_a_branch_point_is_not_evicted_while_an_end_hangs_from_it():
    p = Pool(segments=1, gps=64)
    base = chain("sys", 4)
    p.turn("r0", base)
    kids = {rid: chain(name, 8, base) for rid, name in (("ra", "a"), ("rb", "b"))}
    for (
        rid,
        c,
    ) in (
        kids.items()
    ):  # both continue the end at 4 before either has landed: it becomes a branch point
        p.prefill(rid, c, hit=4)
    for rid, c in kids.items():
        p.handoff(rid, c, 4)
    for rid in kids:
        p.land_all(rid)
        p.gen_end(rid)
    parent = p.unit(base, 4)
    assert parent is not None and len(parent.kids) == 2 and not p.d._evictable(parent)
    assert all(p.unit(c, 8).parent is parent for c in kids.values())


@pytest.mark.parametrize("stranded", [False, True])
def test_an_end_registered_after_one_below_it_adopts_it_leaf_first(stranded):
    """I17: the end at 12 registers first, the end at 8 of its chain later (a shorter request): the end at 12 hangs
    from it now, so the end at 8 is no victim while the end at 12 lives -- unless stranded ends are the LRU's
    (evict_stranded: nothing continues it; its eviction leaves the end at 12 its rows)."""
    p = Pool(evict_stranded=stranded)
    long = chain("l", 12)
    p.turn("r12", long)
    p.turn("r8", long[: 8 * H])
    end8, end12 = p.unit(long, 8), p.unit(long, 12)
    assert end8 is not None and end12.parent is end8 and end12.uid in end8.kids
    assert p.d._evictable(end8) == stranded and p.d.stranded_by_reason()["registered_below"] == 1


@pytest.mark.parametrize("ablate", [(), ("I17",), ("I18",)])
def test_nothing_of_an_end_is_left_behind_by_an_eviction(ablate):
    """The G1b metrics after an eviction: an end goes with its window and only the rows nothing else uses (I17, I18).
    I17 ablated: the victim's whole path goes, the shared head too -- the other end's rows are unreachable; I18
    ablated: its window alone goes -- its rows stay behind, stranded."""
    p = Pool(ablate, segments=1, gps=32, debug=not ablate)
    base = chain("sys", 4)
    p.turn("r0", base)
    p.t += 10
    p.turn("ra", chain("a", 8, base))
    p.t += 10
    p.turn("rb", chain("b", 8, base))
    p.t += 10
    p.turn("rc", chain("c", 8, base))  # needs room: the oldest leaf goes
    reach = p.d.reachability()
    if not ablate:
        assert reach == {"unreachable_bytes": 0, "stranded_windows": 0, "stranded_fa_heads": 0}
        assert p.d.counts["evicted_local"] >= 1
    elif ablate == ("I17",):
        assert reach["unreachable_bytes"] > 0
    else:
        assert reach["stranded_fa_heads"] > 0 and p.d.counts["evicted_windows_alone"] >= 1


def test_a_young_eviction_is_counted_with_its_age():
    p = Pool(segments=1, gps=32)
    a, b = chain("a", 8), chain("b", 8)
    p.turn("ra", a)
    p.t += 3.0
    p.turn("rb", b)
    p.t += 3.0
    p.turn("rc", chain("c", 8))  # evicts a's end, last touched 6 s ago
    st = p.d.stats()
    assert (
        st["evicted_young"] >= 1
        and st["evicted_young_hist_s"]["5-30"] >= 1
        and st["evict_age_s"]["p50"] < 30
    )


# ---------------------------------------------------------------------------------------------------------------
# the spec's directory-side fault injections


@pytest.mark.parametrize("ablate", [(), ("I13",)])
def test_fault_the_old_end_is_deleted_before_the_new_end_landed(ablate):
    """The new end fails to land (its blocks refused twice) while the old end's moved segments land back: the old end
    must still be the resume point. With I13 ablated it was deleted at the hand-off, and the resume point is lost."""
    p = Pool(ablate, task_pages=4)
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 12, c1)
    p.prefill("r2", c2)
    p.handoff("r2", c2, 8)
    assert (p.unit(c1, 8) is None) == bool(ablate)
    for _ in range(2):
        for t in p.plan("r2")["tasks"]:
            p.copied("r2", [t[0]])
            p.land(t[0], mismatch=1 if t[2] >= 8 else 0)
    p.gen_end("r2")
    a = p.lookup("r3", c2)
    if ablate:
        assert a["resume"] == 0  # caught: no resume point although [0, 8) is back in the host
        return
    assert p.unit(c2, 12) is None and a["ready"] == 8 and p.d.counts["void_tail_mismatch"] == 1


@pytest.mark.parametrize("ablate", [(), ("I8",)])
def test_fault_a_hand_off_registered_after_the_tombstone(ablate):
    p = Pool(ablate)
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 12, c1)
    b = p.prefill("r2", c2)
    assert [r[4] for r in b["reads"]] == [
        1,
        1,
    ]  # r2 continues the end at 8: its segments move at the hand-off
    p.lost("r2", side="gen")  # the generation rank never got the KV ...
    p.handoff("r2", c2, 8)  # ... and the context rank's hand-off arrives after that
    moved = [p.seg(c2, 0), p.seg(c2, 4)]
    if ablate:
        assert {s.owner for s in moved} == {"gen"}  # owned by a request nobody holds: lost
        return
    assert p.d.counts["handoff_after_tomb"] == 1 and {s.owner for s in moved} == {"host"}
    assert p.lookup("r3", c2)["ready"] == 8


@pytest.mark.parametrize("ablate", [(), ("I3",)])
def test_fault_a_grain_reused_before_the_copy_that_reads_it_completed(ablate):
    p = Pool(ablate)
    c1 = chain("s", 8)
    p.turn("r1", c1)
    p.lookup("rA", chain("t", 10, c1))
    ba, _ = p.bind("rA", 8)  # rA reads the end at 8 (its window too); its copies have not run yet
    machine, runs = ba["win"][1], ba["win"][4]
    p.turn(
        "r2", chain("s", 12, c1)
    )  # r2's new end lands: the end at 8 is superseded under rA's read
    assert p.unit(c1, 8) is None
    arena = p.d.arenas[(machine, runs[0][0])]
    if not ablate:
        assert set(p.grain_codes(machine, runs)) == {RELEASED}
    taken = arena.alloc(arena.free, 1)  # everything the free list has
    reused = grains([[arena.numa, *r] for r in taken]) & grains(runs)
    arena.release(taken)
    assert bool(reused) == bool(ablate)  # ablated: handed out while rA's copy still reads them
    p.load_done("rA", ba["grant"])
    assert set(p.grain_codes(machine, runs)) == {0}


# ---------------------------------------------------------------------------------------------------------------
# the cost of a request


def test_microbenchmark_directory_cpu_per_message_for_a_130_segment_request():
    """Directory CPU (time inside Directory.handle only) per message for 130-segment requests (4,160 blocks of 32, 84
    window pages): a first turn (nothing to load, 130 new segments pre-copied) and the next turn (130 segments loaded,
    129 of them moved, 6 new). Printed; the only assertion is against a pathological regression (spec target: <= 1-2 ms
    per request, lookup p99 <= 5 ms)."""
    gps = (16 << 30) // kp.GRAIN_BYTES
    p = Pool(segments=4, gps=gps, debug=False, segment_blocks=32)
    blocks, more = 130 * 32, 192
    # The server's collector policy (directory.gc_probe at its start): this test process holds every other test's
    # objects, which a full pass would walk (on Grace: one `copied` 527 ms); the server's holds its tables only.
    thresholds = gc.get_threshold()
    kd.gc_probe()
    try:
        per_op, per_request = _microbenchmark(p, blocks, more)
    finally:
        kd.gc_unprobe()
        gc.unfreeze()
        gc.set_threshold(*thresholds)
    print("\n[directory microbenchmark] 130-segment requests: us in Directory.handle per message")
    for (kind, op), v in sorted(per_op.items()):
        v = sorted(v)
        print(
            f"  {kind:5s} {op:12s} n={len(v):4d} median={v[len(v) // 2] * 1e6:8.1f} max={v[-1] * 1e6:8.1f}"
        )
    for kind, v in per_request.items():
        v = sorted(v)
        print(
            f"  {kind:5s} per request: {v[len(v) // 2][0] * 1e3:.2f} ms in {v[len(v) // 2][1]} messages "
            f"(median of {len(v)})"
        )
    assert all(t < 0.5 for v in per_request.values() for t, _ in v)


def _microbenchmark(p: Pool, blocks: int, more: int):
    per_op, per_request = {}, {}
    for turn in range(10):
        kind = "first" if turn % 2 == 0 else "next"
        rid = f"bench{turn}"
        base = chain(f"s{turn // 2}", blocks)
        c = base if kind == "first" else chain(f"s{turn // 2}", blocks + more, base)
        n = len(c) // H
        p.times.clear()
        a = p.lookup(rid, c)
        b, _ = p.bind(rid, a["resume"], 84)
        if b["grant"]:
            p.load_done(rid, b["grant"])
        first = a["resume"]
        for k in range(4):  # the copy-on-save ring is signed in 4 batches
            lo, hi = first + (n - first) * k // 4, first + (n - first) * (k + 1) // 4
            if hi > lo:
                p.sign(rid, c, lo, hi - lo)
        p.win(rid, b["write"])
        p.handoff(rid, c, first)
        for t in p.plan(rid)["tasks"]:
            p.copied(rid, [t[0]])
            p.land(t[0])
        p.gen_end(rid)
        for op, dt in p.times:
            per_op.setdefault((kind, op), []).append(dt)
        per_request.setdefault(kind, []).append((sum(dt for _, dt in p.times), len(p.times)))
        p.t += 1.0
    return per_op, per_request


# ---------------------------------------------------------------------------------------------------------------
# the lost ack (the gen side's TRTLLM_KV_POOL_GEN_LOST_ACK)


def test_a_lost_request_is_answered_ok_only_after_the_directory_gave_it_up():
    """`lost` with a seq is a request: answered ok once the request is killed -- its end void, its rows gone, its
    tombstone made, the gen rank's release notes queued before the answer -- and so on every path: already
    tombstoned, an unknown rid, the moved scope. Without a seq (today's send) nothing is answered."""
    p = Pool()
    c = chain("a", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)
    assert p.unit(c, 8) is not None and not p.d._tombstoned("r1")
    p.box.clear()
    out = p.send(
        {
            "op": "lost",
            "peer": "gen0",
            "rid": "r1",
            "why": "test",
            "side": "gen",
            "drained": True,
            "seq": 7,
        }
    )
    answers = [i for i, (d, m, _) in enumerate(out) if m.get("re") == 7]
    assert (
        len(answers) == 1
        and out[answers[0]][1]["status"] == "ok"
        and out[answers[0]][1]["rid"] == "r1"
    )
    assert answers[0] == len(out) - 1  # (after everything the kill sent)
    assert p.d._tombstoned("r1") and p.unit(c, 8) is None and p.seg(c, 0) is None
    for rid, extra in (("r1", {}), ("never-seen", {}), ("r2", {"scope": "moved", "side": "ctx"})):
        a, _ = p.ask(
            {
                "op": "lost",
                "peer": "ctx0",
                "rid": rid,
                "why": "test",
                "side": "gen",
                "drained": True,
                **extra,
            }
        )
        assert a["status"] == "ok" and a["rid"] == rid
    assert p.d._tombstoned("never-seen")
    assert not [
        m
        for _, m, _ in p.send(
            {
                "op": "lost",
                "peer": "gen0",
                "rid": "r3",
                "why": "test",
                "side": "gen",
                "drained": True,
            }
        )
        if "re" in m
    ]  # (a message: no answer)
