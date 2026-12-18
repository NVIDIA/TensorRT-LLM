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
"""kv_pool/directory.py with gen reads: a chain on gen and not landed is a readable
location, there is no decode-end deadline, no grain is ever without an owner, and every block the pool had but a turn
recomputed is counted under one reason (G1b).

1. Gen-held reads: the first gen_end names the request's generation and HBM pages (-1: not held; {}: all landed);
   lookup answers those blocks ready (kind gen, wait_s 0); bind grants them as gen_reads, with their writer
   signatures after the reads' and the window's; a block whose writer sig is not in yet is answered wait
   (gen_read_wait_sig); a rank whose hello named no gen source is never read. Each gen copy has a read count: the
   rank's release -- the `landed` note, ok or given up -- waits until load_done, and gen_end hold lists keep those
   pages meanwhile (I16; ablated, the release goes out at the landing). A pad-stage read-back failure voids the
   source, not the reader (gen_read_bad). Every reader together draws on one egress bucket per gen GPU (
   8 GB/s): a gen read it cannot cover is answered wait for that range (or, landed by then, read from the host).
2. Gen sources go to every mover, the NIC pull's runner (hello answers, pushes on join and leave).
3. No orphans: a write given up with failed and drained in one message is free at once; `orphan_bytes` stays 0.
4. Device arenas: keyed `<machine>/gpu<d>`, refused from another machine, checked by the writer's read-back (the mover
   cannot), no windows; their objects go, their grains with them, when the owner leaves.
5. The miss buckets (`miss_<reason>`), counted once per request at its hand-off, and the stats line's readout fields."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import FP, GEN_SOURCE, Pool, chain, device_export, kd, kp, sig_of

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES
MIB = 1 << 20


def on_gen(
    p: Pool, rid: str = "r1", n: int = 8, gen: int = 0, pages=None, sign: bool = True
) -> bytes:
    """A chain whose decode ended on its gen rank, nothing landed: its first gen_end named generation 7 and pages
    100.. (or `pages`)."""
    c = chain(rid, n)
    if sign:
        p.prefill(rid, c)
    else:  # its writer's sig has not come yet
        p.lookup(rid, c)
        b, _ = p.bind(rid, 0)
        p.win(rid, b["write"])
    p.handoff(rid, c, 0, gen=gen)
    p.gen_end(
        rid, gen, generation=7, pages={"1": list(range(100, 100 + n)) if pages is None else pages}
    )
    return c


def notes(p: Pool, rid: str, dest: str = "gen0"):
    return [
        row
        for d, m, _ in p.box
        if d == dest and m["op"] == "landed" and m["rid"] == rid
        for row in m["tasks"]
    ]


# ---------------------------------------------------------------------------------------------------------------
# 1. gen-held reads


def test_a_chain_on_gen_not_landed_is_ready_and_read_where_it_is():
    p = Pool()
    c = on_gen(p)
    c2 = chain("r1", 12, c)
    a = p.lookup("r2", c2)
    assert (a["resume"], a["ready"], a["wait_s"]) == (8, 8, 0.0)
    assert [(x[0], x[1], x[2], x[3], x[5]) for x in a["segs"]] == [
        (0, 4, "gen", "m1", 0.0),
        (4, 4, "gen", "m1", 0.0),
    ]
    b, payload = p.bind("r2", 8)
    assert b["status"] == "ok" and b["reads"] == [] and b["win"][0] == 8
    assert b["gen_reads"] == [
        [0, 8, "g", 0, 7, {"1": list(range(100, 108))}]
    ]  # one row: one copy's generation
    want = [1, 2] + [
        sig_of(c[i * H : (i + 1) * H]) for i in range(8)
    ]  # the window's signatures, then the gen reads'
    assert kp.unpack_u64(payload) == want
    assert [s.gencopy.readers for s in (p.seg(c, 0), p.seg(c, 4))] == [1, 1]
    assert p.d.counts["gen_read_blocks"] == 8 and p.d.counts["gen_copies"] == 2


@pytest.mark.parametrize("ablate", [(), ("I16",)])
def test_the_ranks_release_waits_for_its_readers(ablate):
    """r1's blocks land while r2 still reads them from gen0's HBM: the `landed` note -- gen0 may release the pages --
    goes out only at r2's load_done, and gen_end holds them meanwhile; with I16 ablated it goes at the landing."""
    p = Pool(ablate)
    c = on_gen(p)
    b, _ = p.bind("r2", 8) if p.lookup("r2", chain("r1", 12, c)) else (None, None)
    p.land_all("r1")
    held = p.gen_end("r1")["hold"]
    if ablate:
        assert [r[1:4] for r in notes(p, "r1")] == [[0, 4, True], [4, 4, True]] and held == []
        return
    assert notes(p, "r1") == [] and held == [[0, 4], [4, 4]] and p.d.counts["release_held"] == 2
    assert "r1" not in p.d.tombs  # its rank still holds pages a reader reads
    p.load_done("r2", b["grant"])
    assert [r[1:5] for r in notes(p, "r1")] == [[0, 4, True, False], [4, 4, True, False]]
    assert p.gen_end("r1")["status"] == "gone" and "r1" in p.d.tombs


def test_a_given_up_segment_still_read_is_released_after_its_readers():
    p = Pool(max_attempts=1)
    c = on_gen(p)
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    t = p.plan("r1")["tasks"][0]
    p.copied("r1", [t[0]])
    p.land(t[0], mismatch=1)  # refused, no attempt left: given up
    assert notes(p, "r1") == [] and p.unit(c, 8) is None
    assert p.gen_end("r1")["hold"] == [[0, 4], [4, 4]]
    p.load_done(
        "r2", b["grant"]
    )  # the first row names the refused task, a task-0 row follows it (see `_note`)
    assert notes(p, "r1") == [
        [t[0], 0, 4, False, False],
        [0, 0, 4, False, False, "lost"],
        [0, 4, 4, False, False, "lost"],
    ]


def test_a_writer_sig_not_in_yet_makes_the_bind_wait_never_read():
    p = Pool()
    c = on_gen(p, sign=False)
    c2 = chain("r1", 12, c)
    a = p.lookup("r2", c2)
    assert (a["resume"], a["ready"], a["wait_s"]) == (8, 0, p.d.sig_eta_s)
    b, _ = p.bind("r2", 8)
    assert (b["status"], b["gen_reads"], b["wait"]) == ("wait", [], [0, p.d.sig_eta_s, "sig", True])
    assert p.d.counts["gen_read_wait_sig"] == 1
    p.sign("r1", c, 0, 8)
    b, _ = p.bind("r2", 8)
    assert b["status"] == "ok" and b["gen_reads"][0][:2] == [0, 8]


def test_pages_not_held_and_ranks_without_a_gen_source_are_never_read():
    p = Pool()
    c = on_gen(p, pages=[100, 101, 102, 103, -1, -1, -1, -1])  # [4, 8) landed before the end
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    assert (
        [r[:2] for r in b["gen_reads"]] == [[0, 4]]
        and b["wait"][0] == 4
        and p.d.counts["gen_pages_unheld"] == 1
    )
    q = Pool()
    c = on_gen(q, pages={})  # {}: everything landed already (here: nothing readable)
    q.lookup("r2", chain("r1", 12, c))
    assert q.bind("r2", 8)[0]["status"] == "wait"
    s = Pool()
    s.ask(
        {
            "op": "hello",
            "peer": "gen2",
            "role": "gen",
            "machine": "m1",
            "instance": "g",
            "rank": 2,
            "numa": 0,
            "fingerprint": FP,
        }
    )  # no gen source: its KV pool is not readable
    c = on_gen(s, gen=2)
    s.lookup("r2", chain("r1", 12, c))
    assert s.bind("r2", 8)[0]["gen_reads"] == [] and s.d.counts["gen_unreadable_rank"] == 1


def test_a_pad_stage_failure_voids_the_source_not_the_reader():
    """The mover's pad check of a gen read (pull "read"): not ok with a page that differs voids the source's
    objects (gen_read_bad), never marks the reader; not ok with none to blame leaves the source alone."""
    p = Pool()
    c = on_gen(p)
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    p.send(
        {
            "op": "verified",
            "peer": "mv:m0",
            "rid": "r2",
            "meta": {"grant": b["grant"], "stage": "pad"},
            "pull": "read",
            "ok": False,
            "mismatch": [],
            "mismatch_pages": 0,
            "bad_pages": 0,
        }
    )
    assert p.d.counts["gen_read_pad_failed"] == 1 and p.unit(c, 8) is not None
    # grant order: the window's 2 pages, then the gen reads' 8 blocks: page 2 is block 0
    p.send(
        {
            "op": "verified",
            "peer": "mv:m0",
            "rid": "r2",
            "meta": {"grant": b["grant"], "stage": "pad"},
            "pull": "read",
            "ok": False,
            "mismatch": [2],
            "mismatch_pages": 1,
        }
    )
    assert p.d.counts["gen_read_bad"] == 1 and p.unit(c, 8) is None and p.seg(c, 0) is None
    assert not p.d.reqs["r2"].verify_bad and p.d.counts["void_tail_verify_pad"] == 1


def test_the_egress_bucket_takes_what_it_holds_and_says_how_long_the_rest_waits():
    clock = [0.0]
    e = kd.GenEgress(1e8, 10 * MIB, lambda: clock[0])
    assert e.take("g/0", 8 * MIB) == 0.0 and e.level("g/0") == 2 * MIB
    assert (
        e.take("g/0", 4 * MIB) == pytest.approx(2 * MIB / 1e8) and e.waits["g/0"] == 1
    )  # nothing taken
    clock[0] += 2 * MIB / 1e8
    assert e.take("g/0", 4 * MIB) == 0.0 and e.level("g/0") == pytest.approx(0.0)
    clock[0] += 1.0  # refilled up to the burst only
    assert (
        e.level("g/0") == 10 * MIB and e.take("g/0", 20 * MIB) == 0.0
    )  # a piece above the burst: when full ...
    assert e.take("g/0", MIB) == pytest.approx(11 * MIB / 1e8)  # ... and the debt is waited out
    assert e.take("g/1", 10 * MIB) == 0.0 and e.granted == {
        "g/0": 32 * MIB,
        "g/1": 10 * MIB,
    }  # one bucket per GPU
    assert kd.GenEgress(0, MIB, lambda: 0.0).take("g/0", 1 << 40) == 0.0  # rate 0: no limit


def test_off_a_gen_read_past_its_gpus_egress_waits_and_reads_the_host_once_landed():
    """egress_book False (TRTLLM_KV_POOL_EGRESS_BOOK=0): [0, 4) fits the 4 MiB bucket, [4, 8) is
    answered wait for it (egress, with its ETA); landed meanwhile, the host serves it and the gen's egress is not
    touched."""
    p = Pool(gen_egress_bps=1e8, gen_egress_burst=float(4 * MIB), egress_book=False)
    c = on_gen(p)
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    assert [r[:2] for r in b["gen_reads"]] == [[0, 4]] and b["wait"] == [
        4,
        pytest.approx(4 * MIB / 1e8),
        "egress",
        False,
    ]
    assert b["gen_read_at"] == [[0.0, 0.0]] and b["eta_s"] == b["wait"][1]  # (taken: read at once)
    assert p.d.counts["gen_egress_waits"] == 1 and p.d.counts["gen_egress_wait_us"] == int(
        4 * MIB / 1e8 * 1e6
    )
    assert p.d.counts["bind_wait_gen_egress"] == 1 and not p.d.counts.get("gen_egress_booked_bytes")
    p.t += 4 * MIB / 1e8
    b2, _ = p.bind("r2", 8, **{"from": 4})
    assert [r[:2] for r in b2["gen_reads"]] == [[4, 4]] and b2["wait"] is None
    assert p.d.stats()["gen_egress"]["ranks"]["g/0"]["granted_bytes"] == 8 * MIB
    q = Pool(gen_egress_bps=1e8, gen_egress_burst=float(4 * MIB), egress_book=False)
    c = on_gen(q)
    q.lookup("r2", chain("r1", 12, c))
    assert q.bind("r2", 8)[0]["wait"][0] == 4
    q.land_all("r1")  # landed meanwhile: the host serves it, the gen's egress is not touched
    b2, _ = q.bind("r2", 8, **{"from": 4})
    assert b2["gen_reads"] == [] and [r[:2] for r in b2["reads"]] == [[4, 4]]
    assert q.d.egress.granted == {"g/0": 4 * MIB}


def test_a_gen_read_past_its_gpus_egress_is_booked_and_scheduled_never_answered_wait():
    """8 MiB of gen reads against a 4 MiB bucket at 1e8 B/s: granted at once, its row covered 4 MiB / 1e8 s later
    (gen_read_at, eta_s), never a `wait`. Given back unread, the booking returns to the bucket; landed
    meanwhile, the next bind reads the host and books nothing."""
    p = Pool(gen_egress_bps=1e8, gen_egress_burst=float(4 * MIB))
    c = on_gen(p)
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    later = round(4 * MIB / 1e8, 6)
    assert [r[:2] for r in b["gen_reads"]] == [[0, 8]] and b["wait"] is None
    assert b["gen_read_at"] == [[0.0, later]] and b["eta_s"] == later and b["eta_bytes"] == 8 * MIB
    assert p.d.counts["gen_egress_booked_bytes"] == 8 * MIB and not p.d.counts.get(
        "gen_egress_waits"
    )
    assert p.d.stats()["gen_egress"]["ranks"]["g/0"]["granted_bytes"] == 8 * MIB
    p.send({"op": "load_done", "peer": "ctx0", "rid": "r2", "grant": b["grant"], "used": []})
    assert p.d.counts["gen_egress_refunded_bytes"] == 8 * MIB
    p.land_all("r1")  # landed meanwhile: the host serves it, the gen's egress is not booked
    b2, _ = p.bind("r2", 8)
    assert b2["gen_reads"] == [] and sum(r[1] for r in b2["reads"]) == 8
    assert (
        "gen_read_at" not in b2
        and "eta_s" not in b2
        and p.d.counts["gen_egress_booked_bytes"] == 8 * MIB
    )


# ---------------------------------------------------------------------------------------------------------------
# 2. gen sources


def test_gen_sources_reach_every_mover():
    """The movers run the NIC pull: a mover saying hello later gets every gen source in its answer, a gen rank joining
    later is pushed to the movers (not to the ranks), its removal too when it leaves."""
    p = Pool()
    a, _ = p.ask(
        {"op": "hello", "peer": "mv:m9", "role": "mover", "machine": "m9", "fingerprint": FP}
    )
    assert a["gen_sources"] == {"g/0": GEN_SOURCE, "g/1": GEN_SOURCE}
    src = dict(GEN_SOURCE, name="gen5")
    out = p.send(
        {
            "op": "hello",
            "seq": 77,
            "peer": "gen5",
            "role": "gen",
            "machine": "m1",
            "instance": "g",
            "rank": 5,
            "numa": 0,
            "fingerprint": FP,
            "gen_source": src,
        }
    )
    pushed = {d: m["gen_sources"] for d, m, _ in out if m["op"] == "hello" and "re" not in m}
    assert pushed == {d: {"g/5": src} for d in ("mv:m0", "mv:m1", "mv:m9")}
    gone = {d: m["gen_sources"] for d, m, _ in p.d.peer_gone("gen5") if m["op"] == "hello"}
    assert gone == {d: {"g/5": None} for d in ("mv:m0", "mv:m1", "mv:m9")}


# ---------------------------------------------------------------------------------------------------------------
# 3. no orphans


def test_a_write_given_up_and_drained_in_one_message_is_free_at_once():
    p = Pool()
    c = chain("a", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)
    t = p.plan("r1")["tasks"][0]
    p.copied("r1", [], failed=[t[0]], drained=[t[0]])
    assert set(p.grain_codes(t[4], t[6])) == {0} and not p.d.quarantine and p.d.orphan_bytes() == 0
    t2 = p.plan("r1")["tasks"][0]
    p.copied(
        "r1", [], failed=[t2[0]]
    )  # failed alone: its write may still land, quarantined (I11) ...
    assert (
        p.d.quarantine.get("gen0") and p.d.orphan_bytes() == 0
    )  # ... owned by the quarantine, not an orphan
    p.copied("r1", [], drained=[t2[0]])
    assert not p.d.quarantine and p.d.stats()["orphan_bytes"] == 0


# ---------------------------------------------------------------------------------------------------------------
# 4. device arenas


def test_without_device_fa_no_write_goes_to_a_device_arena():
    """Lever D off (the default): a context rank's FA writes stay in its machine's host arenas, though a device arena
    of that machine has room -- of copy mode's 8 blocks only what fits m0's host arena (16 grains, the window's 7 in
    it) is written."""
    p = Pool(gps=8)
    p.ask(
        {
            "op": "hello",
            "peer": "ctx1",
            "role": "ctx",
            "machine": "m0",
            "numa": 0,
            "fingerprint": FP,
            "export": device_export("m0", 3),
        }
    )
    c = chain("w", 8)
    p.lookup("r1", c)
    b, _ = p.bind("r1", 0, win_pages=1, mode="copy")
    assert [x[2:4] for x in b["fa_write"]] == [[0, 4]] and {x[5] for x in b["fa_write"]} == {0}
    assert p.d.arenas[("m0", 65539)].free == 64


def test_a_device_fa_write_takes_the_writers_own_gpu_first():
    """Lever D on: two GPUs of m0 lend device arenas, ctx0's own (gpu1) and another rank's (gpu3), 64 grains each,
    beside m0's host arena (32, the window's 7 in it). Free grains weighted 3 for its own GPU's, 2 for its node's
    host arena, 1 for the rest: ctx0's copy-mode write goes to its own GPU's."""
    p = Pool(gps=16, device_fa=True)
    p.ask(
        {
            "op": "hello",
            "peer": "ctx1",
            "role": "ctx",
            "machine": "m0",
            "numa": 0,
            "fingerprint": FP,
            "export": device_export("m0", 3),
        }
    )
    p.ask(
        {
            "op": "hello",
            "peer": "ctx0",
            "role": "ctx",
            "machine": "m0",
            "numa": 0,
            "fingerprint": FP,
            "export": device_export("m0", 1),
        }
    )
    c = chain("w", 8)
    p.lookup("r1", c)
    b, _ = p.bind("r1", 0, win_pages=1, mode="copy")
    assert {x[5] for x in b["fa_write"]} == {65537} and b["write"][
        "numa"
    ] == 0  # (the window: the host arena)


def test_a_device_arena_lives_and_goes_with_its_owner():
    p = Pool(
        gps=8, device_fa=True
    )  # m0's host arena: 8 grains -- a copy-mode write of 8 blocks needs the device one
    a, _ = p.ask(
        {
            "op": "hello",
            "peer": "ctx1",
            "role": "ctx",
            "machine": "m1",
            "numa": 0,
            "fingerprint": FP,
            "export": device_export("m0", 3),
        }
    )
    assert (
        a["status"] == "refused" and p.d.counts["refused_device_export"] == 1
    )  # another machine's
    out = p.send(
        {
            "op": "hello",
            "seq": 5,
            "peer": "ctx1",
            "role": "ctx",
            "machine": "m0",
            "numa": 0,
            "fingerprint": FP,
            "export": device_export("m0", 3),
        }
    )
    pushed = {
        d
        for d, m, _ in out
        if m["op"] == "hello" and "re" not in m and "m0/gpu3" in m.get("exports", {})
    }
    assert pushed == {"ctx0", "gen0", "gen1", "mv:m0", "mv:m1"} and ("m0", 65539) in p.d.arenas
    c = chain("w", 8)
    p.lookup("r1", c)
    b, _ = p.bind("r1", 0, win_pages=1, mode="copy")
    assert b["write"]["numa"] == 0  # the window: the host arena (the mover signs windows)
    assert {x[5] for x in b["fa_write"]} == {65539}
    p.sign("r1", c, 0, 8)
    p.box.clear()
    p.copied("r1", [b["fa_write"][0][0]], gen=0)
    assert [d for d, m, _ in p.box if m["op"] == "copied"] == [
        "ctx0"
    ]  # checked by its writer's read-back
    gone = [m for _, m, _ in p.d.peer_gone("ctx1") if m["op"] == "hello"]
    assert ("m0", 65539) not in p.d.arenas and all(m["exports"] == {"m0/gpu3": None} for m in gone)
    assert p.d.counts["arena_gone"] == 1 and p.seg(c, 0) is None and p.d.orphan_bytes() == 0


def lent(p: Pool, owner: str = "ctx1", device: int = 3) -> str:
    p.ask(
        {
            "op": "hello",
            "peer": owner,
            "role": "ctx",
            "machine": "m0",
            "numa": 0,
            "fingerprint": FP,
            "export": device_export("m0", device),
        }
    )
    return f"m0/gpu{device}"


def device_row(p: Pool, rid: str = "r1"):
    """A copy-mode chain of 8 blocks whose FA rows landed in m0's device arena (m0's host arena too small)."""
    c = chain(rid, 8)
    p.lookup(rid, c)
    b, _ = p.bind(rid, 0, win_pages=1, mode="copy")
    p.sign(rid, c, 0, 8)
    if b.get("write"):
        p.win(rid, b["write"])
    for t in b["fa_write"]:
        p.copied(rid, [t[0]], gen=0)
        p.land(t[0])
    p.handoff(rid, c, 0)  # its end registers (copy mode: whole on the host)
    return c


@pytest.mark.parametrize("ablate", [False, True])
@pytest.mark.parametrize("release", ["copied", "lost"])
def test_a_writer_cancelled_during_its_own_read_back_keeps_its_grains_till_the_verdict(
    release, ablate
):
    """A device arena's FA write is checked by its writer's read-back (checker = writer). The request is cancelled
    while that read-back runs: the grains are quarantined to the checker for the check, and no writer-side release --
    its `copied` drained (no copy of its runs), its `lost` drained (I20) -- frees them: its read-back still reads
    them; its verdict does. I54 ablated: the release frees them under the read-back (before: the device
    world's `freed`, 1 seed in 40)."""
    p = Pool(gps=8, device_fa=True, ablate=("I54",) if ablate else ())
    p.ask(
        {
            "op": "hello",
            "peer": "ctx1",
            "role": "ctx",
            "machine": "m0",
            "numa": 0,
            "fingerprint": FP,
            "export": device_export("m0", 3),
        }
    )
    c = chain("w", 8)
    p.lookup("r1", c)
    b, _ = p.bind("r1", 0, win_pages=1, mode="copy")
    t = b["fa_write"][0]
    assert t[5] == 65539  # (the device arena)
    p.sign("r1", c, 0, 8)
    p.send({"op": "copied", "peer": "ctx0", "rid": "r1", "tasks": [t[0]]})
    dest, order, _ = p.check_order(t[0])
    assert (
        dest == "ctx0" and p.d.retired.get(t[0]) is None
    )  # checked by its writer's read-back, running
    p.lost("r1", side="ctx", drained=False, peer="ctx0")  # cancelled meanwhile
    assert p.d.quarantine.get("ctx0")
    mine = [x[0] for x in b["fa_write"]] + [b["write"]["task"]]
    if release == "copied":
        p.send(
            {"op": "copied", "peer": "ctx0", "rid": "r1", "tasks": [], "drained": mine}
        )  # none of its copies runs
        assert all(
            set(p.grain_codes(x[4], x[6])) == {kd.CODE[kp.G_FREE]} for x in b["fa_write"][1:]
        )  # (not copied)
    else:
        p.lost("r1", side="ctx", drained=True, peer="ctx0")  # nothing of its writes runs (I20)
    if ablate:
        assert set(p.grain_codes(t[4], t[6])) == {kd.CODE[kp.G_FREE]}  # free under the read-back
        return
    assert set(p.grain_codes(t[4], t[6])) == {kd.CODE[kp.G_QUARANTINED]}
    assert p.d.counts["unquarantine_kept_for_check"] >= 1
    p.land(t[0])  # the read-back's verdict: nothing reads them now
    assert set(p.grain_codes(t[4], t[6])) == {kd.CODE[kp.G_FREE]}


@pytest.mark.parametrize("ablate", [(), ("I37",)])
def test_a_revoked_device_arena_takes_nothing_new_and_is_answered_once_nothing_reads_it(ablate):
    """Its owner gives it back (lever D, a clean shutdown): no write goes there any more, its rows go -- ones a bound
    request still reads (here: moves to its generation rank) once its load is done and its hand-off decided -- and
    only then does the owner hear `revoked`. I37 ablated: `revoked` at once, the rows still registered there."""
    p = Pool(ablate, gps=8, device_fa=True)
    aid = lent(p)
    c = device_row(p)
    assert p.seg(c, 0).owner == "host" and p.seg(c, 0).host.arena.arena_id == aid
    c2 = chain("r2", 12, c)
    p.lookup("r2", c2)
    b, _ = p.bind("r2", 8, win_pages=1)  # reads the device rows
    assert b["grant"] and any(x[3] == 65539 for x in b["reads"])
    p.box.clear()
    a, _ = p.ask({"op": "arena_revoke", "peer": "ctx1", "arena_id": aid})
    revoked = [m for d, m, _ in p.box if d == "ctx1" and m["op"] == "revoked"]
    assert a["status"] == "ok" and a["arena_id"] == aid
    if ablate:
        assert revoked and p.seg(c, 0) is not None  # at once: the rows still there, read
        return
    assert (
        not revoked and p.seg(c, 0) is None and ("m0", 65539) in p.d.arenas
    )  # its rows gone, one still read
    p.load_done("r2", b["grant"])
    assert not [
        m for d, m, _ in p.box if d == "ctx1" and m["op"] == "revoked"
    ]  # its move waits for the hand-off
    p.handoff("r2", c2, 8)
    revoked = [m for d, m, _ in p.box if d == "ctx1" and m["op"] == "revoked"]
    assert revoked == [{"op": "revoked", "arena_id": aid}] and ("m0", 65539) not in p.d.arenas
    assert p.d.counts["arena_revoked"] == 1 and p.d.orphan_bytes() == 0


def test_a_revoke_by_another_rank_is_refused_and_a_revoked_arena_takes_no_write():
    p = Pool(gps=8, device_fa=True)
    aid = lent(p)
    a, _ = p.ask({"op": "arena_revoke", "peer": "ctx0", "arena_id": aid})
    assert a["status"] == "refused" and p.d.counts["refused_revoke"] == 1
    p.ask({"op": "arena_revoke", "peer": "ctx1", "arena_id": aid})  # nothing in it: revoked at once
    assert ("m0", 65539) not in p.d.arenas and p.d.counts["arena_revoked"] == 1
    c = chain("w", 8)
    p.lookup("r1", c)
    b, _ = p.bind("r1", 0, win_pages=1, mode="copy")
    assert all(x[5] != 65539 for x in b["fa_write"])  # only what fits m0's host arena


def test_a_revoke_frees_another_writers_copied_write_at_once_and_a_copying_one_at_its_late_copied():
    """ctx0 writes two requests' FA rows into ctx1's device arena. r1's copies ran (ctx0 said copied), its rows wait
    for their signatures; r2's still run. ctx1 gives the arena back: r1's write is given up and its grains free at
    once -- ctx0 never says more about that task, so a quarantine would hold them for good (the data world's drain,
    7 of 16 seeds) --; r2's stay quarantined until ctx0's late copied, and only then does ctx1 hear `revoked`."""
    p = Pool(gps=8, device_fa=True)
    aid = lent(p)
    tids = {}
    for rid in ("r1", "r2"):
        p.lookup(rid, chain(rid, 8))
        b, _ = p.bind(rid, 0, win_pages=1, mode="copy")
        tids[rid] = [x[0] for x in b["fa_write"] if x[5] == 65539]
        assert tids[rid], b["fa_write"]
    p.send({"op": "copied", "peer": "ctx0", "rid": "r1", "tasks": tids["r1"]})
    assert {p.d.tasks[t].state for t in tids["r1"]} == {"sigwait"} and {
        p.d.tasks[t].state for t in tids["r2"]
    } == {"planned"}
    p.box.clear()
    p.ask({"op": "arena_revoke", "peer": "ctx1", "arena_id": aid})
    held = [h for h in p.d.quarantine.get("ctx0", []) if h.arena.arena_id == aid]
    assert len(held) == len(tids["r2"]) and p.d.counts["refused_arena_revoked"] == len(tids["r1"])
    assert not [m for d, m, _ in p.box if m["op"] == "revoked"] and ("m0", 65539) in p.d.arenas
    p.send(
        {"op": "copied", "peer": "ctx0", "rid": "r2", "tasks": tids["r2"]}
    )  # its late end: nothing more lands
    assert p.d.counts["stale_copied"] == len(tids["r2"]) and not p.d.quarantine.get("ctx0")
    assert [m for d, m, _ in p.box if m["op"] == "revoked"] == [{"op": "revoked", "arena_id": aid}]
    assert ("m0", 65539) not in p.d.arenas and p.d.orphan_bytes() == 0


# ---------------------------------------------------------------------------------------------------------------
# 5. the miss buckets and the stats line


def misses(p: Pool) -> dict:
    return {r: n for r, n in p.d.stats()["miss_blocks"].items() if n}


@pytest.mark.parametrize("bind", ("unique", "copy", "inclusive"))
def test_an_evicted_end_counts_its_blocks_under_pool_eviction(bind):
    """Whatever the next turn's mode: in copy mode, and for a unique chain predicted inclusive, the bind makes the
    request's own write rows (fa_write) -- not what the pool missed: they did not exist when it looked."""
    p = Pool(segments=1, gps=32)
    a, b = chain("a", 8), chain("b", 8)
    p.turn("ra", a)
    p.t += 10
    p.turn("rb", b)
    p.t += 10
    p.turn("rc", chain("c", 8))  # evicts a's end (the oldest)
    assert p.unit(a, 8) is None
    a2 = chain("a", 12, a)
    if bind == "inclusive":
        p.d._state("g")["theta"] = 1e30  # every chain under the threshold at its bind
    answer = p.prefill("ra2", a2, hit=0, **({"mode": "copy"} if bind == "copy" else {}))
    assert bool(answer["fa_write"]) == (bind != "unique")
    p.handoff("ra2", a2, 0)
    assert misses(p) == {"pool_eviction": 8}


def test_a_superseded_end_counts_under_stale_delete_and_owned_blocks_past_every_end_under_other():
    p = Pool()
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 12, c1)
    p.turn("r2", c2)  # its end at 12 landed whole: the end at 8 is gone
    assert p.unit(c1, 8) is None and p.d.counts["superseded"] == 1
    c3 = chain("t", 10, c2)  # c2's first 10 blocks, then its own: it could only have resumed at 8
    p.prefill("r3", c3, hit=0)
    p.handoff("r3", c3, 0)
    assert misses(p) == {"stale_delete": 8, "other": 2}


def test_a_granted_load_not_used_counts_under_failed_load_and_a_landing_wait_under_not_landed():
    p = Pool()
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 12, c1)
    p.prefill("r2", c2)  # [0, 8) granted ...
    p.handoff("r2", c2, 0)  # ... and not used
    assert misses(p) == {"failed_load": 8}
    q = Pool()
    c = chain("q", 8)
    q.prefill("r1", c)
    q.handoff("r1", c, 0)  # its decode runs: no gen_end yet, nothing readable
    c2 = chain("q", 12, c)
    q.prefill("r2", c2, hit=0)  # it does not wait
    q.handoff("r2", c2, 0)
    assert misses(q) == {"not_landed": 8}


def test_the_stats_line_shows_the_readouts_fields():
    p = Pool()
    c = on_gen(p)
    p.lookup("r2", chain("r1", 12, c))
    p.bind("r2", 8)
    p.t += 2.0
    st = p.d.stats()
    assert st["orphan_bytes"] == 0 and set(st["miss_blocks"]) == set(kd.MISS_REASONS) | {
        "other_unsigned"
    }
    win = (
        2 * 7 * kp.GRAIN_BYTES
    )  # r1's end's window: 2 pages of 7 grains (r2's is not registered yet)
    assert st["unique_bytes"]["gen"] == {"g/0": 8 * MIB} and st["unique_bytes"]["host"] == {
        "m0/0": win
    }
    assert st["read_bps"]["m1"] == round(8 * MIB / 2.0) and st["read_bps"]["m1/gen0"] == round(
        8 * MIB / 2.0
    )
    assert st["precopy"]["g"]["backlog_bytes"] == {0: 8 * MIB} and st["precopy"]["g"][
        "oldest_unlanded_s"
    ] == {0: 2.0}
    assert (
        st["lost_resume_points"] == 0
        and st["evict_age_s"] is None
        and "release_chains" in st["sel"]
    )
