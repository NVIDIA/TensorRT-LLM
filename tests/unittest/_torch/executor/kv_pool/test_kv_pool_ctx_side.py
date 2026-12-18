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
"""kv_pool/ctx_side.py on CPU against the real in-process directory, over real arenas, the real mover and copy
streams that run their copies only when an event after them is waited for (dataplane_fakes.StreamOrderedCopies). A
first turn goes through the pool and is landed by a generation rank played by hand; a later turn loads it:

- the load is the first turn's bytes, from both machines, and every load is read back against the writer's
  signature; a bad read-back gives up every object of its grants (the mover's page indices are its task's) and
  fails the request with `lost`;
- I3, each with the ablation that must fail: `load_done` only after the copies that read the grains ran; a read-back
  task only after its copies ran; a check-area slice and a signing-ring range reused only after the mover answered;
- saves: full-attention pages signed from the ring per contiguous block range (`sig` meta first), the window
  snapshot written into the request's write target in snapshot order and signed whole (meta task); copy mode's new
  blocks written into their fa_write grains and landed; a window without its write target is given up (`copied`
  failed, then drained, in two messages);
- the send gate holds a request until its verdict and fails a bad one;
- a directory that does not answer, at lookup or at bind, never becomes "no hit" (I5); landing segments are waited
  for, bounded and counted;
- every page-freeing path before the hand-off gives back its grants and frees nothing the directory owns (2.7): a
  failed load's restart sends only `load_done`, the others `lost`; a hand-off after the release is void (I8); a lost
  request's writes still in flight are reported drained once they ran;
- the rank areas: carved per slot out of the export, reserved at the directory; one hello with the layout.
xxhash is required (the signatures are xxh3_64)."""

__extra_import_path__ = ["."]

import ctypes
import dataclasses
import random
import threading
import time
from types import SimpleNamespace

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import (  # noqa: E402  (after the xxhash importorskip)
    CHECK_GRAINS,
    FA,
    RING_GRAINS,
    SEG,
    WIN,
    Device,
    FakeGenSource,
    World,
    chain,
    page_data,
    read_runs,
    request_transfers,
    snapshot_blocks,
    xxh3,
)
from dataplane_fakes import FakeClock, load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import protocol as kp  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402


def tun(**kw):
    return kc.CtxTunables(**dict(dict(admit_wait_s=0.0, write_wait_s=0.0), **kw))


@pytest.fixture
def world():
    w = World()
    yield w
    w.close()


def wait_for(cond, timeout=5.0, pump=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pump is not None:
            pump()
        if cond():
            return True
        time.sleep(0.005)
    return False


def second_turn(w, rid, hashes, end, *, urid=None, slot_base=0, window=True):
    """The next turn of a stored chain: look `hashes` up, note its new end, bind at end unit `end` and load FA [0, end)
    (and the window at `end`) into device pages slot_base + block. Returns (result, [(group, block, page)])."""
    w.pool.lookup_ahead(rid, urid, hashes, len(hashes) - 1)
    w.pump()
    w.pool.note_unit(rid, len(hashes), snapshot_blocks(len(hashes)), bind=False)
    win = snapshot_blocks(end)
    w.pool.bind(rid, 0, end, {WIN: win} if window else {}, snapshot=win)
    w.pump()
    placed = [(FA, b, slot_base + b) for b in range(end)] + (
        [(WIN, b, slot_base + b) for b in win] if window else []
    )
    return w.pool.load(rid, [(g, hashes[b], i) for g, b, i in placed], w.load_copier), placed


def landed(w, data, placed):
    return [w.device.read(g, i) == data[(g, b)] for g, b, i in placed]


def save_pass(w, rid, hashes, blocks, seed, group=FA, base=0):
    """One pass's saves of `blocks` (device pages base + block, written with `seed`'s bytes); returns their data."""
    data = {}
    for b in blocks:
        data[b] = page_data(group, seed * 100 + b)
        w.device.write(group, base + b, data[b])
    w.pool.snapshot([request_transfers(rid, [(hashes[b], group, base + b) for b in blocks])])
    return data


def signatures(w):
    """{block: [signature, ...]} of every answered full-attention sign task."""
    out = {}
    for header, fields, payload in w.mover.ops("sig"):
        if fields.get("ok"):
            for k, sig in enumerate(km.unpack_sigs(payload)):
                out.setdefault(header["meta"]["first"] + k, []).append(sig)
    return out


def flip_bit(w, hashes, block, offset=100):
    arena, runs = w.host_page(hashes, block)
    address = arena.address(runs[0]) + offset
    ctypes.memmove(address, bytes([ctypes.string_at(address, 1)[0] ^ 0x01]), 1)


# ---------------------------------------------------------------------------------------------------------------
# a load: the writer's bytes, read back


def test_a_later_turn_loads_the_bytes_an_earlier_turn_wrote_from_both_machines_and_reads_them_back(
    world,
):
    w = world
    hashes = chain(14, 1)
    data = w.store(hashes, 10)
    w.pool.lookup_ahead(1, 501, hashes, 13)
    w.pump()
    answer = w.pool.answer(1)
    assert (answer.fa_blocks, answer.host_blocks, answer.resume, answer.ready) == (10, 10, 10, 10)
    lookup = [f for f in w.sent("lookup") if f["rid"] == "501"][0]
    assert lookup["max_end"] == 13
    result, placed = second_turn(w, 1, hashes, 10, urid=501)
    assert result.ok and result.pages == 14 and result.readback_pages == 14
    assert all(landed(w, data, placed)) and w.violations() == []
    assert w.pool.verdict(1) == kc.Verdict(True, "read back")
    st = w.pool._state(1)
    bound = st.bind_answer
    # the generation rank's pre-copies landed on its own machine, the window the context rank wrote on this one
    assert {p.runs[0].machine for p in bound.fa.values()} == {"m1"} and {
        p.runs[0].machine for p in bound.win
    } == {"m0"}
    bind = [f for f in w.sent("bind") if f["rid"] == "501"][0]
    assert (bind["hit"], bind["from"], bind["win_pages"], bind["mode"], bind["blocks"]) == (
        10,
        0,
        4,
        "unique",
        14,
    )
    assert (
        st.write is not None and st.write.first == 14
    )  # the new end's write target came with the load's bind
    w.pump()
    assert [f["grant"] for f in w.sent("load_done") if f["rid"] == "501"] == list(bound.grants)
    assert w.reads_held() == 0
    checks = w.mover.ops("verified")
    assert (
        checks
        and all(f["ok"] for _h, f, _p in checks)
        and sum(f["pages"] for _h, f, _p in checks) == 14
    )
    assert all(
        h["meta"] == {"grants": list(bound.grants)} and h["rid"] == "501" for h, _f, _p in checks
    )
    assert w.pool.counts["lost"] == 0 and w.d.counts.get("verified_bad", 0) == 0
    stats = w.pool.stats()  # the G1 readouts
    assert stats["load_blocks"]["le_32"] == 1 and stats["loads_over_992_blocks"] == 0
    assert stats["lookup_p99_ms"] is not None and stats["load_copy_ms"]["n"] == 1
    assert (
        stats["bind_p99_ms"] is not None and stats["ms"]["bind"]["n"] >= 1
    )  # (the bind round trip)
    assert stats["load_readback_ms"]["n"] == 1 and stats["load_check_ms"]["n"] == 1
    assert stats["recomputed_owned_blocks"] == 0 and stats["recomputed_on_gen_blocks"] == 0
    hist = stats["load_hist_ms"]  # (the window readouts: cumulative buckets, two lines' difference)
    assert hist["spec"] == kc.HIST_SPEC and all(
        sum(hist[k]["n"]) == 1 for k in ("load_copy", "load_readback", "load_check")
    )
    assert st.pool_blocks == {
        "host_remote": 10
    }  # the 10 FA blocks, from the other machine's host arena
    limits = stats["source_limits"]  # T13: the reader's pacing, on the stats line
    assert limits is not None and limits["limited_bytes"] > 0 and "m1" in limits["by_machine"]
    assert limits["by_machine"]["m1"]["bytes"] == limits["limited_bytes"] and set(
        limits["gen"]
    ) >= {"waits", "wait_s"}


def test_the_reader_limits_snapshot_reports_waits_per_source_machine_and_the_gen_reads():
    """T13 (a measurement only): the snapshot a ctx rank's stats line carries -- totals, per source
    machine its bytes / waits / seconds waited (the longest waiters first, its own budget shown), and the generation
    machines' reads summed. Reserving is unchanged."""
    clock = FakeClock()
    limits = kc.ReaderLimits("m0", share=0.5, burst_s=0.0, clock=clock)
    limits.note_exports({"m1": {"machine_role": "gen"}, "m2": {"machine_role": "ctx"}})
    waits = [limits.reserve(("m1", 0), 12 * 10**6) for _ in range(3)] + [
        limits.reserve(("m2", 0), 10**6)
    ]
    assert waits[0] == 0.0 and waits[1] > 0 and waits[2] > waits[1] and waits[3] == 0.0
    limits.reserve(("m0", 0), 5)  # this machine: never limited, counted local
    snap = limits.snapshot()
    m1 = snap["by_machine"]["m1"]
    assert (m1["bytes"], m1["waits"]) == (36 * 10**6, 2) and m1["wait_s"] == round(
        waits[1] + waits[2], 3
    )
    assert m1["bps"] == kc.GEN_READ_BPS * 0.5 and "bps" not in snap["by_machine"]["m2"]
    assert snap["by_machine"]["m2"] == {"bytes": 10**6, "waits": 0, "wait_s": 0.0}
    assert list(snap["by_machine"]) == ["m1", "m2"]  # the longest waiter first
    assert (snap["waits"], snap["limited_bytes"], snap["local_bytes"], snap["machines"]) == (
        2,
        37 * 10**6,
        5,
        2,
    )
    assert snap["gen"] == {
        "machines": 1,
        "bytes": 36 * 10**6,
        "waits": 2,
        "wait_s": m1["wait_s"],
        "bps": kc.GEN_READ_BPS * 0.5,
    }
    assert list(limits.snapshot(top=1)["by_machine"]) == ["m1"]


def test_a_load_from_an_arena_this_rank_can_never_map_recomputes_and_never_restarts_into_it(world):
    """An arena whose import failed, that came after the start's imports (TRTLLM_KV_POOL_IMPORT_AT_START) or that was
    given back can never be mapped here: a load reading it recomputes (no fresh lookup, which would bind the same rows
    again and again: 910 restarts in the CPU world), counted load_unmappable, warned once per arena. Not imported
    *yet* (NotReady) still restarts with a fresh lookup."""
    w = world
    hashes = chain(14, 31)
    w.store(hashes, 10, seed=31)
    with (
        w.arenas._cv
    ):  # the generation machine's arena, where the pre-copies landed: never mappable from now on
        w.arenas._arenas.pop("m1")
        w.arenas.failed["m1"] = (
            "offered after the pool started (imported at the start only): never mapped here"
        )
    result, _placed = second_turn(w, 1, hashes, 10, urid=531)
    assert not result.ok and not result.reoffer and result.reason.startswith("unmappable")
    again, _placed = second_turn(w, 2, hashes, 10, urid=532)
    assert not again.ok and not again.reoffer
    assert w.pool.counts["load_unmappable"] == 2 and w.pool._unmappable_seen == {("m1", 0)}
    assert (
        w.pool.recomputed_owned.get("load_failed:unmappable", 0) == 20
    )  # both loads' 10 blocks, recomputed
    w.pump()
    assert w.reads_held() == 0  # their grants went back (load_done)


@pytest.mark.parametrize("share,expected", [(1.0, 14), (0.5, 7), (0.0, 0)])
def test_the_read_back_share_picks_evenly_spaced_pages(share, expected):
    w = World(readback=share)
    try:
        hashes = chain(14, 2)
        data = w.store(hashes, 10)
        result, placed = second_turn(w, 2, hashes, 10)
        assert result.ok and result.readback_pages == expected and all(landed(w, data, placed))
        assert w.pool.verdict(2).ok
    finally:
        w.close()


@pytest.mark.parametrize("guarded", [True, False])
def test_load_done_goes_out_only_after_the_copies_reading_the_grains_ran(guarded, monkeypatch):
    """Once a grant's read counts are back the directory may hand its grains to the next writer (I3). `load_done`
    after the copies ran keeps that safe; sent at once (the ablation), the next writer's bytes land in grains that
    queued copies still read, and the pages get them -- finite, wrong, caught here only by the read-back."""
    w = World()
    try:
        hashes = chain(12, 3)
        data = w.store(hashes, 8)
        send = w.client.send

        def next_writer(op, payload=b"", **fields):
            ok = send(op, payload, **fields)
            if (
                op == "load_done"
            ):  # the directory has the read counts back: the grains are someone else's now
                for page in w.pool._state(3).fa_pages.values():
                    for g in page.runs:
                        address = w.arena(g.machine).address(g)
                        for st in w.streams:
                            st.host_write(address, g.count * GRAIN_BYTES)
                        ctypes.memmove(
                            address, b"\x11" * (g.count * GRAIN_BYTES), g.count * GRAIN_BYTES
                        )
            return ok

        w.client.send = next_writer
        if not guarded:
            monkeypatch.setattr(
                kc.CtxPool, "_wait_copies", staticmethod(lambda copier, tickets: None)
            )
        _result, placed = second_turn(w, 3, hashes, 8, window=False)
        w.pump()
        w.load_copier.drain()
        ok = all(landed(w, data, placed))
        if guarded:
            assert ok and w.violations() == [] and w.pool.verdict(3).ok
        else:
            assert w.violations() and not ok
            assert not w.pool.verdict(3).ok
            w.pump()
            assert [f["why"] for f in w.sent("lost")] == [
                "readback_mismatch"
            ]  # the read-back caught the bytes
    finally:
        w.close()


@pytest.mark.parametrize("guarded", [True, False])
def test_a_read_back_is_checked_only_after_its_copies_ran(guarded, monkeypatch):
    """The mover reads the check area when it runs the task. Posted from `then` (every copy of the slice ran) it
    reads the loaded pages; posted at the submit (the ablation) it reads the check area before the copies wrote it."""
    w = World()
    try:
        hashes = chain(12, 4)
        data = w.store(hashes, 8)
        if not guarded:
            submit = kc.CtxPool._submit

            def eager(self, copier, plan, *, source=None, then=None):
                ticket = submit(self, copier, plan, source=source)
                if then is not None:
                    then(ticket)
                return ticket

            monkeypatch.setattr(kc.CtxPool, "_submit", eager)
        result, placed = second_turn(w, 4, hashes, 8, window=False)
        assert result.ok and all(landed(w, data, placed))
        verdict = w.pool.verdict(4)
        if guarded:
            assert verdict.ok and w.violations() == []
        else:
            reads = [v for v in w.violations() if v[0] == "cpu read"]
            assert reads and not verdict.ok and "mismatch" in verdict.reason
    finally:
        w.close()


@pytest.mark.parametrize("guarded", [True, False])
def test_a_check_slice_is_reused_only_after_the_mover_answered_for_it(guarded, monkeypatch):
    """One check slice of 8 pages, a 12-page load: the second slice of pages waits for the mover's answer on the
    first. Released at the post instead (the ablation), the second slice's copies overwrite the first before the
    (later) mover reads it: the first slice no longer matches its writers."""
    w = World(tunables=tun(check_region_bytes=8 * GRAIN_BYTES))
    try:
        hashes = chain(16, 5)
        data = w.store(hashes, 12)
        w.mover.delay_s = 0.05
        if not guarded:
            monkeypatch.setattr(
                kc.CtxPool, "_check_posted", lambda self, region: self.check.release(region)
            )
            monkeypatch.setattr(kc.CtxPool, "_check_done", lambda self, region: None)
        result, placed = second_turn(w, 5, hashes, 12, window=False)
        w.mover.join()
        assert result.ok and all(landed(w, data, placed)) and w.pool.counts["readback_tasks"] == 2
        verdict = w.pool.verdict(5)
        assert verdict.ok if guarded else (not verdict.ok and "mismatch" in verdict.reason)
    finally:
        w.close()


def test_a_bad_read_back_gives_up_every_object_of_its_grants_and_fails_the_request(world):
    """A host page one bit off in the second segment of a 12-block unit, read back in the second of two check
    slices: the mover's mismatch index is its task's (0 here), not the grant's (8), so the directory would void the
    wrong segment from it alone. The context rank's own `verified` (every object of the grants) voids the unit and
    every segment the load read; `lost` fails the request."""
    w = World(check_grains=16, tunables=tun(check_region_bytes=8 * GRAIN_BYTES))
    try:
        hashes = chain(16, 6)
        w.store(hashes, 12)
        flip_bit(w, hashes, 8)
        result, _placed = second_turn(w, 6, hashes, 12, urid=106, window=False)
        assert result.ok
        verdict = w.pool.verdict(6)
        assert not verdict.ok and "readback_mismatch" in verdict.reason
        bad = [f for _h, f, _p in w.mover.ops("verified") if not f["ok"]]
        assert len(bad) == 1 and bad[0]["mismatch"] == [0]
        w.pump()
        (suspect,) = w.sent("verified")
        grants = list(w.pool._state(6).grants)
        assert (suspect["rid"], suspect["ok"], suspect["meta"]) == (
            "106",
            False,
            {"grants": grants},
        )
        (lost,) = w.sent("lost")
        assert (lost["rid"], lost["why"], lost["side"], lost["drained"]) == (
            "106",
            "readback_mismatch",
            "ctx",
            True,
        )
        assert w.unit(hashes, 12) is None and not [s for s in w.d.segs.values() if s.rid == "9001"]
        assert "106" in w.d.tombs and w.reads_held() == 0
        w.pool.lookup_ahead(7, 107, hashes, 15)
        w.pump()
        assert w.pool.answer(7).resume == 0  # nothing of the bad unit serves again
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# saves: copy-on-save into the arena, signed by the mover


def test_saves_sign_full_attention_from_the_ring_and_write_the_window_into_its_target(world):
    w = world
    hashes = chain(12, 9)
    w.pool.lookup_ahead(9, 1009, hashes, 11)
    w.pump()
    w.pool.note_unit(9, 12, snapshot_blocks(12))
    w.pump()  # the write bind of a request without a load: hit 0, the new end's write target
    st = w.pool._state(9)
    write = st.write
    assert write is not None and (write.first, len(write.pages)) == (12, 4)
    assert [(f["hit"], f["win_pages"]) for f in w.sent("bind") if f["rid"] == "1009"] == [(0, 4)]
    fa = save_pass(
        w, 9, hashes, [0, 1, 2, 4, 5], seed=1
    )  # two contiguous ranges, [0, 3) and [4, 6)
    tail = save_pass(
        w, 9, hashes, [8, 9], seed=2, group=WIN, base=32
    )  # the window, over two passes
    win = {**tail, **save_pass(w, 9, hashes, [10, 11], seed=3, group=WIN, base=32)}
    w.pool.complete_saves()
    assert w.violations() == []
    sigs = w.mover.ops("sig")
    assert [(h["meta"], len(h["pages"]), h["rid"]) for h, _f, _p in sigs] == [
        ({"first": 0}, 3, "1009"),
        ({"first": 4}, 2, "1009"),
    ]
    assert [km.unpack_sigs(p) for _h, _f, p in sigs] == [
        [xxh3(fa[b]) for b in (0, 1, 2)],
        [xxh3(fa[b]) for b in (4, 5)],
    ]
    ((header, fields, payload),) = w.mover.ops("win_landed")
    assert (
        header["meta"] == {"task": write.task}
        and header["version"] == write.version
        and fields["ok"]
    )
    assert km.unpack_sigs(payload) == [xxh3(win[b]) for b in (8, 9, 10, 11)]
    for b, runs in zip((8, 9, 10, 11), write.pages):  # in snapshot order, in the write target
        assert read_runs(w.m0, runs, len(win[b])) == win[b]
    assert w.pool.ring.free_grains() == RING_GRAINS  # the ring is whole again once signed
    assert w.d.reqs["1009"].win.state == "owned"  # the directory took the window (its signatures)


def test_copy_mode_writes_new_blocks_into_their_fa_write_grains_and_the_mover_lands_them():
    w = World(mode="copy")
    try:
        hashes = chain(8, 3)
        w.pool.lookup_ahead(3, 1003, hashes, 7)
        w.pump()
        w.pool.note_unit(3, 8, snapshot_blocks(8))
        w.pump()
        st = w.pool._state(3)
        assert [(t.first, len(t.pages)) for t in st.fa_writes] == [
            (0, 4),
            (4, 4),
        ]  # one task per segment
        fa = save_pass(w, 3, hashes, range(8), seed=4)
        w.pool.complete_saves()
        w.pump()
        copied = [f["tasks"] for f in w.sent("copied") if f.get("tasks")]
        assert sorted(t for tasks in copied for t in tasks) == sorted(t.task for t in st.fa_writes)
        assert len(w.mover.ops("landed")) == 2 and all(
            f["ok"] for _h, f, _p in w.mover.ops("landed")
        )
        for t in st.fa_writes:
            for k, runs in enumerate(t.pages):
                assert read_runs(w.arena(t.machine), runs, len(fa[t.first + k])) == fa[t.first + k]
        segs = [s for s in w.d.segs.values() if s.rid == "1003"]
        assert len(segs) == 2 and all(s.owner == "host" for s in segs)  # landed: the host owns them
        assert w.pool.ring.free_grains() == RING_GRAINS
    finally:
        w.close()


@pytest.mark.parametrize("guarded", [True, False])
def test_a_ring_range_is_reused_only_after_the_mover_signed_it(guarded, monkeypatch):
    """A ring of 4 pages, two passes of 4 full-attention pages, a mover that answers late. The second pass finds the
    ring still out and drops its pages (counted); given back at the post instead (the ablation), it reuses the
    range and its copies overwrite the first pass's pages before the mover signs them: wrong writer signatures."""
    w = World(mover_delay_s=0.05, ring_grains=4)
    try:
        if not guarded:

            def early(self, task):
                if task.ring:
                    self.ring.give_back([g for runs in task.pages for g in runs])

            monkeypatch.setattr(kc.CtxPool, "_sign_posted", early)
            monkeypatch.setattr(kc.CtxPool, "_sign_done", lambda self, task, ok: None)
        hashes = chain(20, 8)
        w.pool.lookup_ahead(8, None, hashes, 19)
        w.pump()
        first = save_pass(w, 8, hashes, [0, 1, 2, 3], seed=5)
        w.pool.complete_saves()
        second = save_pass(w, 8, hashes, [4, 5, 6, 7], seed=6, base=8)
        w.pool.complete_saves()
        w.mover.join()
        sigs = signatures(w)
        firsts_right = all(sigs.get(b) == [xxh3(first[b])] for b in first)
        if guarded:
            assert (
                firsts_right
                and w.pool.counts["save_dropped"] == 4
                and not any(b in sigs for b in second)
            )
        else:
            assert not firsts_right
    finally:
        w.close()


def test_a_window_without_its_write_target_is_given_up_failed_then_drained():
    """The write bind not answered by the pass that has the window (the directory thread did not run): the window
    is given up -- `copied` failed, then drained in a message of its own (the directory reads drained first) -- its
    grains are free again, and the hand-off registers no end for it."""
    w = World()
    try:
        hashes = chain(8, 10)
        w.pool.lookup_ahead(10, 1010, hashes, 7)
        w.pump()
        w.pool.note_unit(10, 8, snapshot_blocks(8))  # queued, not sent
        w.client.hold.add("bind")
        w.pump()  # the write bind goes unanswered, and is asked again later
        fa = save_pass(w, 10, hashes, range(8), seed=7)
        save_pass(w, 10, hashes, snapshot_blocks(8), seed=8, group=WIN, base=32)
        w.pool.complete_saves()
        assert w.pool.counts["win_given_up"] == 1 and not w.mover.ops("win_landed")
        w.client.hold.discard("bind")
        free = sum(a.free for a in w.d.arenas.values())
        assert wait_for(lambda: w.pool._state(10).write is not None, pump=w.pump)
        w.pump()
        task = w.pool._state(10).write.task
        copied = [f for f in w.sent("copied") if f["rid"] == "1010"]
        assert copied == [{"rid": "1010", "failed": [task]}, {"rid": "1010", "drained": [task]}]
        assert sum(a.free for a in w.d.arenas.values()) == free and not w.d.quarantine.get("ctx0")
        assert w.pool.handoff(10, [("g", 0, 1010)])
        w.pump()
        w.gen.land("1010", fa)
        assert w.unit(hashes, 8) is None  # no window: nothing registered for the new end
    finally:
        w.close()


@pytest.mark.parametrize("mode,refused", [("unique", 1), ("copy", 3)])
def test_a_write_target_on_another_machine_is_refused_failed_then_drained(
    mode, refused, monkeypatch
):
    """No write leaves this machine (M0c): a window write -- and in copy mode an FA write -- the directory placed on
    the generation machine is refused, counted, logged once, failed and drained in two messages, its grains free
    again; the window is given up without a wait and nothing is written anywhere."""
    w = World(mode=mode, tunables=tun(write_wait_s=5.0))
    try:
        hashes = chain(8, 18)
        free = sum(a.free for a in w.d.arenas.values())
        real = w.d._arenas_of
        monkeypatch.setattr(w.d, "_arenas_of", lambda m: real("m1") if m == "m0" else real(m))
        w.pool.lookup_ahead(18, 1018, hashes, 7)
        w.pump()
        w.pool.note_unit(18, 8, snapshot_blocks(8))
        w.pump()
        monkeypatch.setattr(w.d, "_arenas_of", real)
        st = w.pool._state(18)
        assert w.pool.counts["remote_task_refused"] == refused and w.pool._remote_logged
        assert st.write is None and st.write_final and st.fa_writes == ()
        copied = [f for f in w.sent("copied") if f["rid"] == "1018"]
        assert [sorted(f) for f in copied] == [["failed", "rid"], ["drained", "rid"]] * refused
        assert all(
            copied[i]["failed"] == copied[i + 1]["drained"] for i in range(0, len(copied), 2)
        )
        assert sum(a.free for a in w.d.arenas.values()) == free and not w.d.quarantine.get("ctx0")
        started = time.monotonic()
        save_pass(w, 18, hashes, range(8), seed=1)
        save_pass(w, 18, hashes, snapshot_blocks(8), seed=2, group=WIN, base=32)
        w.pool.complete_saves()
        assert (
            time.monotonic() - started < 1.0 and w.pool.counts["win_given_up"] == 1
        )  # no wait for a target
        assert not w.mover.ops("win_landed") and w.pool.counts["fa_write_pages"] == 0
    finally:
        w.close()


def test_reads_from_a_generation_machine_are_capped_at_its_own_rate():
    """M0c: a generation machine's arena is read at most GEN_READ_BPS (24 GB/s) times this process's share; another
    machine's at the default budget. A bucket made before the machine's role was known is made again."""
    clock = FakeClock()
    limits = kc.ReaderLimits("m0", share=0.5, clock=clock)
    limits.reserve(("m1", 0), 1 << 20)
    assert limits._machines["m1"].rate == 60e9 * 0.5  # its role not known yet: the default
    limits.note_exports(
        {
            "m1": {"machine_role": "gen"},
            "m2": {"machine_role": "ctx"},
            "m0": {"machine_role": "gen"},
        }
    )
    assert limits.gen_machines == {"m1"}  # this machine's own arena is never limited
    for source in (
        ("m1", 0),
        ("m2", 0),
    ):  # a first burst goes at once (GCRA): the next waits for it
        assert limits.reserve(source, 240_000_000) == 0.0
    gen, other = limits.reserve(("m1", 0), 1), limits.reserve(("m2", 0), 1)
    assert (
        limits._machines["m1"].rate == kc.GEN_READ_BPS * 0.5
        and limits._machines["m2"].rate == 60e9 * 0.5
    )
    assert (
        abs(gen - (240e6 / (kc.GEN_READ_BPS * 0.5) - 0.002)) < 1e-6
    )  # 24 GB/s x 0.5, less the 2 ms burst
    assert (
        abs(other - (240e6 / (25e9 * 0.5) - 0.002)) < 1e-6
    )  # the other machine: its card's 25 GB/s binds
    assert (
        limits.reserve(("m0", 0), 240_000_000) == 0.0 and limits.stats["local_bytes"] == 240_000_000
    )


def test_the_bind_carries_max_new_and_unique_mode_writes_the_fa_blocks_it_is_given(monkeypatch):
    """Every bind carries the request's max_new. In unique mode a bind answer may hold fa_write (the directory
    predicts the chain stays inclusive): those new blocks are written into this machine's arena as in copy mode --
    the ring signs them, `copied` reports each task, the mover lands them. (This directory answers fa_write in copy
    mode only: the test lets it answer this unique bind as it would a copy one.)"""
    w = World(mode="unique")
    try:
        handle = w.d.handle

        def inclusive(msg, payload=b""):
            if msg.get("op") == "bind":
                msg = dict(msg, mode="copy")
            return handle(msg, payload)

        monkeypatch.setattr(w.d, "handle", inclusive)
        hashes = chain(8, 19)
        w.pool.lookup_ahead(19, 1019, hashes, 7)
        w.pump()
        w.pool.note_unit(19, 8, snapshot_blocks(8), max_new=96)
        w.pump()
        (bind,) = [f for f in w.sent("bind") if f["rid"] == "1019"]
        assert (bind["mode"], bind["max_new"]) == ("unique", 96)
        st = w.pool._state(19)
        assert [(t.first, len(t.pages)) for t in st.fa_writes] == [(0, 4), (4, 4)]
        fa = save_pass(w, 19, hashes, range(8), seed=6)
        save_pass(w, 19, hashes, snapshot_blocks(8), seed=7, group=WIN, base=32)
        w.pool.complete_saves()
        w.pump()
        assert sorted(t for f in w.sent("copied") if f.get("tasks") for t in f["tasks"]) == sorted(
            t.task for t in st.fa_writes
        )
        for t in st.fa_writes:
            for k, runs in enumerate(t.pages):
                assert read_runs(w.arena(t.machine), runs, len(fa[t.first + k])) == fa[t.first + k]
        assert all(s.owner == "host" for s in w.d.segs.values() if s.rid == "1019") and w.mover.ops(
            "landed"
        )
    finally:
        w.close()


def test_a_bind_answer_for_a_released_request_returns_its_write_targets():
    """The bind is on its way when the request is released (its pass's copies still queued, so `lost` says drained
    false): the answer's window target -- which this rank never learns to write -- fails and drains at once, and
    the directory ends with every grain free and nothing quarantined to this rank."""
    w = World()
    try:
        hashes = chain(8, 20)
        free = sum(a.free for a in w.d.arenas.values())
        w.pool.lookup_ahead(20, 1020, hashes, 7)
        w.pump()
        w.pool.note_unit(20, 8, snapshot_blocks(8))
        save_pass(w, 20, hashes, range(4), seed=8)  # queued, not run: a write in flight
        request = w.client.request

        def released_meanwhile(op, payload=b"", **fields):
            if op == "bind":
                w.pool.release(20, "cancelled")
            return request(op, payload, **fields)

        w.client.request = released_meanwhile
        w.pump()
        w.client.request = request
        w.pool.complete_saves()
        w.pump()
        assert w.pool.counts["targets_returned"] == 1
        (lost,) = w.sent("lost")
        assert lost["drained"] is False
        assert sum(a.free for a in w.d.arenas.values()) == free and not w.d.quarantine.get("ctx0")
    finally:
        w.close()


def test_a_restart_after_a_given_up_window_binds_for_a_new_target_and_saves_it():
    w = World()
    try:
        hashes = chain(8, 21)
        w.pool.lookup_ahead(21, 1021, hashes, 7)
        w.pump()
        w.pool.note_unit(21, 8, snapshot_blocks(8))
        w.client.hold.add("bind")
        w.pump()
        save_pass(w, 21, hashes, snapshot_blocks(8), seed=9, group=WIN, base=32)
        w.pool.complete_saves()
        w.client.hold.discard("bind")
        assert wait_for(lambda: w.pool._state(21).write is not None, pump=w.pump)
        old = w.pool._state(21).write.task
        assert w.pool.release(21, "restart", keep=True)
        w.pool.note_unit(21, 8, snapshot_blocks(8))  # the run again: a new bind for a new target
        w.pump()
        write = w.pool._state(21).write
        assert write is not None and write.task != old and w.pool.counts["targets_returned"] == 0
        win = save_pass(w, 21, hashes, snapshot_blocks(8), seed=10, group=WIN, base=32)
        w.pool.complete_saves()
        ((header, fields, payload),) = w.mover.ops("win_landed")
        assert header["meta"] == {"task": write.task} and km.unpack_sigs(payload) == [
            xxh3(win[b]) for b in snapshot_blocks(8)
        ]
    finally:
        w.close()


def test_a_restart_never_writes_again_into_fa_targets_it_reported():
    """Copy mode: the FA blocks' tasks reported `copied` (checked and owned by the host now) are never written again
    when the request runs again -- recomputed bytes would change a registered object under its signature."""
    w = World(mode="copy")
    try:
        hashes = chain(8, 22)
        w.pool.lookup_ahead(22, 1022, hashes, 7)
        w.pump()
        w.pool.note_unit(22, 8, snapshot_blocks(8))
        w.pump()
        st = w.pool._state(22)
        fa = save_pass(w, 22, hashes, range(8), seed=11)
        w.pool.complete_saves()
        w.pump()
        assert w.pool.release(22, "restart", keep=True)
        save_pass(w, 22, hashes, range(8), seed=12)  # recomputed: other bytes
        w.pool.complete_saves()
        for t in st.fa_writes:
            for k, runs in enumerate(t.pages):
                assert read_runs(w.arena(t.machine), runs, len(fa[t.first + k])) == fa[t.first + k]
        assert w.pool.counts["fa_write_pages"] == 8
    finally:
        w.close()


def test_a_state_with_a_load_in_flight_or_unverified_is_never_evicted():
    w = World(tunables=tun(max_requests=2))
    try:
        hashes = chain(10, 23)
        w.store(hashes, 4)  # its own state is the oldest one: done, evicted first
        w.mover.holding = True
        assert second_turn(w, 1, hashes, 4, urid=301, window=False)[0].ok  # its verdict not in yet
        for rid in (2, 3, 4):
            w.pool.lookup_ahead(rid, 300 + rid, chain(6, 40 + rid), 5)
        assert (
            w.pool._state(1) is not None and w.pool.verdict(1) is None
        )  # the idle newer ones went instead
        assert (
            w.pool._state(2) is None
            and w.pool._state(3) is None
            and w.pool.counts["evicted_states"] == 2
        )
        w.mover.run_held()
        assert w.pool.verdict(1).ok
    finally:
        w.close()


def test_a_kept_request_that_came_back_is_not_dropped_as_never_returning():
    w = World(tunables=tun(max_kept=1))
    try:
        for rid in (1, 2, 3):
            w.pool.lookup_ahead(rid, 400 + rid, chain(6, 50 + rid), 5)
        w.pump()
        w.pool.release(1, "restart", keep=True)
        assert w.pool.pending([(1, 401, lambda: (chain(6, 51), 5))]) == set()  # it came back
        w.pool.release(2, "restart", keep=True)
        w.pool.release(3, "restart", keep=True)
        assert (
            w.pool._state(1) is not None
            and w.pool._state(2) is None
            and w.pool.counts["kept_dropped"] == 1
        )
    finally:
        w.close()


def test_a_save_pass_that_fails_part_way_gives_everything_back_and_never_raises():
    w = World()
    try:
        hashes = chain(8, 24)
        w.pool.lookup_ahead(24, 1024, hashes, 7)
        w.pump()
        w.pool.note_unit(24, 8, snapshot_blocks(8))
        w.pump()
        regions = w.device.regions
        calls = []

        def flaky(group, page_index):
            calls.append(page_index)
            if len(calls) == 6:
                raise IndexError("an unaddressable page")
            return regions(group, page_index)

        w.pool.device_regions = flaky
        pages = [(hashes[b], FA, b) for b in range(4)] + [
            (hashes[b], WIN, 32 + b) for b in snapshot_blocks(8)
        ]
        assert (
            w.pool.snapshot([request_transfers(24, pages)]) == 0
        )  # never raises onto the executor thread
        w.pool.device_regions = regions
        st = w.pool._state(24)
        assert w.pool.counts["save_errors"] == 1 and w.pool.ring.free_grains() == RING_GRAINS
        assert st.writes_inflight == 0 and st.win_given_up and not w.mover.ops("sig")
        w.pump()
        task = st.write.task
        assert [f for f in w.sent("copied") if f["rid"] == "1024"] == [
            {"rid": "1024", "failed": [task]},
            {"rid": "1024", "drained": [task]},
        ]
    finally:
        w.close()


def test_a_hand_off_gives_up_a_window_that_is_not_whole_before_it_goes():
    w = World()
    try:
        hashes = chain(8, 25)
        w.pool.lookup_ahead(25, 1025, hashes, 7)
        w.pump()
        w.pool.note_unit(25, 8, snapshot_blocks(8))
        w.pump()
        task = w.pool._state(25).write.task
        save_pass(w, 25, hashes, range(8), seed=13)
        save_pass(
            w, 25, hashes, snapshot_blocks(8)[:3], seed=14, group=WIN, base=32
        )  # one window page missing
        w.pool.complete_saves()
        assert w.pool.handoff(25, [("g", 0, 1025)])
        w.pump()
        ops = [
            (o, f.get("failed"), f.get("drained"))
            for o, f in w.client.calls
            if f.get("rid") == "1025" and o in ("copied", "handoff")
        ]
        assert ops == [("copied", [task], None), ("copied", None, [task]), ("handoff", None, None)]
        assert not w.d.quarantine.get("ctx0") and w.unit(hashes, 8) is None
    finally:
        w.close()


def test_a_pass_waits_for_write_targets_not_in_yet_once_not_per_request():
    """Ten requests whose write binds the directory does not answer, their windows in one pass: the executor thread
    waits the write-wait budget once for the pass, then gives every one of those windows up."""
    w = World(tunables=tun(write_wait_s=0.05))
    try:
        w.client.hold.add("bind")
        hashes = {rid: chain(8, 30 + rid) for rid in range(10)}
        for rid, h in hashes.items():
            w.pool.lookup_ahead(rid, 700 + rid, h, 7)
            w.pool.note_unit(rid, 8, snapshot_blocks(8))
        w.pump()
        saves = [
            request_transfers(rid, [(h[b], WIN, 32 + b) for b in snapshot_blocks(8)])
            for rid, h in hashes.items()
        ]
        started = time.monotonic()
        w.pool.snapshot(saves)
        assert time.monotonic() - started < 0.3 and w.pool.counts["win_given_up"] == 10
    finally:
        w.close()


def test_a_lost_request_reports_its_writes_in_flight_drained_once_they_ran():
    """`lost` while the window's copies are still queued says drained false: the directory keeps the grains
    quarantined to this rank until `copied` drained comes, after the copies ran."""
    w = World()
    try:
        hashes = chain(8, 11)
        w.pool.lookup_ahead(11, 1011, hashes, 7)
        w.pump()
        w.pool.note_unit(11, 8, snapshot_blocks(8))
        w.pump()
        task = w.pool._state(11).write.task
        save_pass(w, 11, hashes, snapshot_blocks(8), seed=9, group=WIN, base=32)  # queued, not run
        w.pool.release(11, "cancelled")
        w.pump()
        (lost,) = w.sent("lost")
        assert (lost["why"], lost["drained"]) == ("cancelled", False) and w.d.quarantine.get("ctx0")
        w.pool.complete_saves()  # the copies run: nothing of this rank writes the grains any more
        w.pump()
        assert [f for f in w.sent("copied") if f["rid"] == "1011"] == [
            {"rid": "1011", "drained": [task]}
        ]
        assert not w.d.quarantine.get("ctx0") and not w.mover.ops(
            "win_landed"
        )  # never signed after the lost
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the send gate


class Requests:
    """Context-only requests as the coordinator's gate callbacks see them."""

    def __init__(self):
        self.failed = []

    def gate(self, pool):
        def hold(req):
            state, req.state = req.state, "held"
            return state

        def unhold(req, state):
            req.state = state

        return kc.SendGate(
            lambda: pool,
            finished=lambda r: r.finished,
            hold=hold,
            unhold=unhold,
            fail=lambda r, why: self.failed.append((r.request_id, why)),
        )


def test_the_send_gate_holds_a_request_until_its_verdict_and_fails_a_bad_one():
    w = World(check_grains=32, tunables=tun(check_region_bytes=8 * GRAIN_BYTES))
    try:
        good_hashes, bad_hashes = chain(10, 1), chain(10, 2)
        good = w.store(good_hashes, 6, seed=1)
        w.store(bad_hashes, 6, seed=2, slot_base=50)
        flip_bit(w, bad_hashes, 2)
        w.mover.holding = True  # the mover answers when the test says so
        result, placed = second_turn(w, 1, good_hashes, 6, urid=101)
        assert result.ok and all(landed(w, good, placed))
        assert second_turn(w, 2, bad_hashes, 6, urid=102, slot_base=20)[0].ok
        reqs = Requests()
        gate = reqs.gate(w.pool)
        r1, r2, r3 = (SimpleNamespace(request_id=i, state="done", finished=True) for i in (1, 2, 3))
        idle = SimpleNamespace(request_id=4, state="chunk", finished=False)
        out = gate.admit([r1, r2, r3, idle])
        assert (
            out == [r3, idle] and r1.state == r2.state == "held" and gate.holding() == 2
        )  # r3 loaded nothing
        assert gate.admit([]) == []  # still no verdict: held another round
        w.mover.run_held()
        out = gate.admit([])
        assert out == [r1] and r1.state == "done"
        assert (
            [rid for rid, _ in reqs.failed] == [2]
            and "mismatch" in reqs.failed[0][1]
            and r2.state == "held"
        )
        assert gate.admit([]) == [] and len(reqs.failed) == 1  # failed once, left to the error path
        w.pump()
        assert [(f["rid"], f["why"]) for f in w.sent("lost")] == [("102", "readback_mismatch")]
        assert w.unit(bad_hashes, 6) is None and w.unit(good_hashes, 6) is not None
    finally:
        w.close()


def test_a_verdict_that_never_comes_is_bad_after_the_timeout():
    clock = FakeClock()
    w = World(clock=clock, tunables=tun(verify_timeout_s=5.0))
    try:
        hashes = chain(10, 7)
        w.store(hashes, 6)
        w.mover.holding = True
        assert second_turn(w, 7, hashes, 6, urid=107, window=False)[0].ok  # one check slice
        assert w.pool.verdict(7) is None
        clock.t += 6.0
        verdict = w.pool.verdict(7)
        assert (
            not verdict.ok
            and "verify_timeout" in verdict.reason
            and w.pool.counts["verify_timeouts"] == 1
        )
        w.pump()
        assert [f["why"] for f in w.sent("lost")] == ["verify_timeout"] and not w.sent("verified")
        assert w.unit(hashes, 6) is not None  # nothing says its objects are bad: they stay
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the directory does not answer (I5), segments still landing


def test_a_directory_timeout_at_lookup_keeps_the_request_pending_never_a_miss():
    w = World(tunables=tun(retry_s=0.001, retry_max_s=0.002))
    try:
        hashes = chain(10, 4)
        w.store(hashes, 6)
        ask = [(4, 104, lambda: (hashes, 9))]
        w.client.hold.add("lookup")
        assert w.pool.pending(ask) == {4}
        for _ in range(5):
            time.sleep(0.003)
            w.pump()
            assert w.pool.answer(4) is None  # unanswered is pending, never "no hit"
        assert w.pool.counts["lookup_unknown"] >= 3 and w.pool.pending(ask) == {4}
        w.client.hold.discard("lookup")
        assert wait_for(lambda: w.pool.answer(4) is not None, pump=w.pump)
        assert w.pool.pending(ask) == set() and w.pool.answer(4).resume == 6
        assert w.pool.counts["admit_unanswered"] == 0
    finally:
        w.close()


def test_a_released_request_id_is_the_directorys_definitive_no_and_never_retried(world):
    w = world
    hashes = chain(10, 12)
    w.store(hashes, 6)
    w.post(
        {"op": "lost", "peer": "ctx0", "rid": "112", "why": "test", "side": "ctx", "drained": True}
    )
    w.pool.lookup_ahead(12, 112, hashes, 9)
    w.pump()
    answer = w.pool.answer(12)
    assert answer.status == "gone" and answer.resume == 0 and w.pool.counts["lookup_gone"] == 1
    assert len([f for f in w.sent("lookup") if f["rid"] == "112"]) == 1
    w.pool.note_unit(
        12, 10, snapshot_blocks(10)
    )  # it runs without the pool: no bind, nothing signed under its id
    save_pass(w, 12, hashes, range(4), seed=1)
    w.pool.complete_saves()
    w.pump()
    assert not [f for f in w.sent("bind") if f["rid"] == "112"] and not [
        h for h, _f, _p in w.mover.ops("sig") if h["rid"] == "112"
    ]


def test_a_directory_timeout_at_bind_is_retried_then_fails_the_load_softly():
    w = World(tunables=tun(bind_timeout_s=0.05, retry_s=0.005))
    try:
        hashes = chain(10, 5)
        w.store(hashes, 6)
        w.pool.lookup_ahead(5, 105, hashes, 9)
        w.pump()
        w.client.late.add(
            "bind"
        )  # answered after the client stopped waiting: its grant comes back at once
        w.pool.bind(5, 0, 6, {WIN: snapshot_blocks(6)}, snapshot=snapshot_blocks(6))
        assert wait_for(lambda: w.pool._state(5).bind_answer is not None, pump=w.pump)
        result = w.pool.load(5, [(FA, hashes[0], 0)], w.load_copier)
        assert not result.ok and result.reoffer and "unknown" in result.reason
        assert (
            w.pool.counts["bind_unknown"] == 1
            and len([f for f in w.sent("bind") if f["rid"] == "105"]) >= 2
        )
        w.pump()
        assert w.reads_held() == 0  # every late grant went back with load_done
        assert w.pool.answer(5) is None  # the restart asks again
    finally:
        w.close()


def test_a_landing_segment_is_waited_for_then_loaded():
    w = World(tunables=tun(bind_wait_s=2.0, retry_s=0.005))
    try:
        hashes = chain(10, 6)
        data = w.store(
            hashes, 6, land=False
        )  # handed off: its blocks are still on the generation rank
        w.pool.lookup_ahead(6, 106, hashes, 9)
        w.pump()
        answer = w.pool.answer(6)
        assert (answer.resume, answer.ready) == (6, 0) and answer.wait_s > 0
        assert kc.pool_resume(answer, 9, rewind_blocks=0, wait_budget_s=2.0) == (6, "full")
        w.pool.bind(6, 0, 6, {WIN: snapshot_blocks(6)}, snapshot=snapshot_blocks(6))
        w.pump()
        assert (
            w.pool._state(6).bind_answer is None and w.pool.counts["bind_waits"] == 1
        )  # bound again later
        w.gen.land("9001", {b: data[(FA, b)] for b in range(6)})
        assert wait_for(lambda: w.pool._state(6).bind_answer is not None, pump=w.pump)
        placed = [(FA, b, b) for b in range(6)] + [(WIN, b, b) for b in snapshot_blocks(6)]
        result = w.pool.load(6, [(g, hashes[b], i) for g, b, i in placed], w.load_copier)
        assert result.ok and all(landed(w, data, placed)) and w.pool.verdict(6).ok
        assert [f["from"] for f in w.sent("bind") if f["rid"] == "106"] == [0, 0]
    finally:
        w.close()


def test_a_segment_that_does_not_land_in_time_fails_the_load_softly():
    w = World(tunables=tun(bind_wait_s=0.05, retry_s=0.005))
    try:
        hashes = chain(10, 7)
        w.store(hashes, 6, land=False)
        w.pool.lookup_ahead(7, 107, hashes, 9)
        w.pump()
        w.pool.bind(7, 0, 6, {WIN: snapshot_blocks(6)}, snapshot=snapshot_blocks(6))
        assert wait_for(lambda: w.pool._state(7).bind_answer is not None, pump=w.pump)
        result = w.pool.load(7, [(FA, hashes[0], 0)], w.load_copier)
        assert not result.ok and result.reoffer and "wait_timeout" in result.reason
        assert w.pool.counts["bind_wait_timeout"] == 1 and w.pool.counts["bind_waits"] >= 1
        w.pump()
        assert w.reads_held() == 0
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the page-freeing paths (2.7) and the hand-off


@pytest.mark.parametrize("path", ["load_failed", "send_failed", "cancelled", "error", "timeout"])
def test_every_page_freeing_path_gives_back_its_grants_and_frees_nothing_the_directory_owns(path):
    w = World()
    try:
        hashes = chain(10, 8)
        w.store(hashes, 6)
        source = w.unit(hashes, 6)
        hosts = {s.key: s.host for s in source.path}
        free = sum(a.free for a in w.d.arenas.values())
        if path == "load_failed":
            w.load_stream.fail_on_call = w.load_stream.calls + 1
        result, _placed = second_turn(w, 8, hashes, 6, urid=108)
        assert result.ok == (path != "load_failed")
        if path == "load_failed":
            assert w.pool.release(8, "restart", keep=True)  # it runs again under the same id
        else:
            if path in ("send_failed", "timeout"):
                w.pool.note_end(8, path)  # the coordinator saw it
            assert w.pool.release(
                8, "cancelled" if path == "cancelled" else "freed" if path == "error" else "x"
            )
        w.pump()
        grants = [f["grant"] for f in w.sent("load_done") if f["rid"] == "108"]
        assert grants and len(grants) == len(set(grants)) and w.reads_held() == 0
        lost = [f for f in w.sent("lost") if f["rid"] == "108"]
        if path == "load_failed":
            assert lost == [] and "108" in w.d.reqs and "108" not in w.d.tombs
        else:
            why = {"error": "freed"}.get(path, path)
            assert (
                lost == [{"rid": "108", "why": why, "side": "ctx", "drained": True}]
                and "108" in w.d.tombs
            )
            assert (
                sum(a.free for a in w.d.arenas.values()) == free
            )  # its window target went back, nothing else
        assert (
            w.unit(hashes, 6) is source and {s.key: s.host for s in source.path} == hosts
        )  # nothing it read freed
    finally:
        w.close()


@pytest.mark.parametrize(
    "saved,signed_from", [(range(3, 8), 3), ((), 8)], ids=["dedupe", "nothing"]
)
def test_a_hand_off_says_the_first_block_its_writer_signs(world, saved, signed_from):
    """`signed_from`: the lowest full-attention block a save pass gave this writer to sign (what its save dedupe left
    out as owned, and what it loaded, are below), the prompt's blocks when it signed none -- the directory never
    makes rows below it this request's (I22). A first turn of 8 blocks (no load) whose dedupe left out [0, 3)."""
    w = world
    hashes = chain(8, 30)
    w.pool.lookup_ahead(30, 130, hashes, 7)
    w.pump()
    w.pool.note_unit(30, 8, snapshot_blocks(8))
    w.pump()
    if saved:
        save_pass(w, 30, hashes, saved, seed=31)
    save_pass(w, 30, hashes, snapshot_blocks(8), seed=32, group=WIN, base=32)
    w.pool.complete_saves()
    assert w.pool.handoff(30, [("g", 0, 130)], max_new=8)
    w.pump()
    (handoff,) = [f for f in w.sent("handoff") if f["rid"] == "130"]
    assert (handoff["loaded"], handoff["signed_from"]) == (0, signed_from)


def test_a_hand_off_registers_the_new_end_and_a_later_release_sends_nothing(world):
    w = world
    hashes = chain(12, 10)
    data = w.store(hashes, 6)
    assert second_turn(w, 10, hashes, 6, urid=110)[0].ok
    new = save_pass(w, 10, hashes, range(6, 12), seed=11, base=20)
    save_pass(w, 10, hashes, snapshot_blocks(12), seed=12, group=WIN, base=20)
    w.pool.complete_saves()
    assert w.pool.handoff(10, [("g", 0, 110)], max_new=32)
    assert not w.pool.release(10, "freed")
    w.pump()
    (handoff,) = [f for f in w.sent("handoff") if f["rid"] == "110"]
    assert handoff == {
        "rid": "110",
        "gen": ["g", 0, "110"],
        "blocks": 12,
        "loaded": 6,
        "signed_from": 6,
        "used": [[0, 6]],
        "local": [],
        "max_new": 32,
    }
    assert not [f for f in w.sent("lost") if f["rid"] == "110"]
    w.gen.land("110", {**{b: data[(FA, b)] for b in range(6)}, **new})
    unit = w.unit(hashes, 12)
    assert unit is not None and not unit.pending and w.reads_held() == 0


def test_a_hand_off_after_the_release_is_void(world):
    w = world
    hashes = chain(10, 9)
    w.store(hashes, 6)
    assert second_turn(w, 9, hashes, 6, urid=109)[0].ok
    assert w.pool.release(9, "cancelled")
    assert not w.pool.handoff(9, [("g", 0, 109)])
    w.pump()
    assert (
        not [f for f in w.sent("handoff") if f["rid"] == "109"]
        and w.pool.counts["handoff_void"] == 1
    )
    assert w.gen.client.request("precopy_plan", rid="109", gen=["g", 0, "109"])["status"] == "gone"


def test_states_kept_for_requests_that_never_come_back_are_bounded():
    w = World(tunables=tun(max_kept=2))
    try:
        hashes = chain(10, 13)
        w.store(hashes, 6)
        for rid in (1, 2, 3):
            w.pool.lookup_ahead(rid, 200 + rid, hashes, 9)
            w.pump()
            w.pool.bind(rid, 0, 6, {})
            w.pump()
            w.pool.release(rid, "restart", keep=True)
        assert (
            w.pool._state(1) is None
            and w.pool._state(2) is not None
            and w.pool.counts["kept_dropped"] == 1
        )
        assert (
            not w.pool.handoff(1, []) and w.pool.counts["handoff_void"] == 1
        )  # dropped means released
        w.pump()
        assert w.reads_held() == 0 and [f["rid"] for f in w.sent("lost")] == ["201"]
    finally:
        w.close()


def test_the_same_reservation_bound_twice_is_one_bind_and_a_new_range_returns_the_old_grants(world):
    w = world
    hashes = chain(12, 14)
    w.store(hashes, 4, seed=1)
    w.store(
        hashes, 8, seed=2, slot_base=50, first=4
    )  # a longer turn of the same chain: ends at 4 and at 8
    w.pool.lookup_ahead(1, 301, hashes, 11)
    w.pump()
    first = w.pool.bind(1, 0, 8, {})
    assert w.pool.bind(1, 0, 8, {}) == first  # a metadata rebuild lists it again
    w.pump()
    assert len([f for f in w.sent("bind") if f["rid"] == "301"]) == 1
    old = list(w.pool._state(1).grants)
    second = w.pool.bind(1, 0, 4, {})
    w.pump()
    assert second != first and [f["grant"] for f in w.sent("load_done") if f["rid"] == "301"] == old
    assert w.pool._state(1).grants and w.pool._state(1).grants != old and w.reads_held() > 0
    w.pool.release(1, "cancelled")
    w.pump()
    assert w.reads_held() == 0


def test_an_answer_for_an_earlier_bind_never_settles_the_current_one():
    """A request released to run again and bound anew: the mover's late answers for the first bind free their slices
    but neither count for the second bind's verdict nor make it ok before its own read-back is answered."""
    w = World(check_grains=16, tunables=tun(check_region_bytes=8 * GRAIN_BYTES))
    try:
        hashes = chain(10, 15)
        w.store(hashes, 4)
        w.mover.holding = True
        assert second_turn(w, 1, hashes, 4, window=False)[0].ok
        assert w.pool.release(1, "restart", keep=True)
        w.pool.lookup_ahead(1, None, hashes, 9)
        w.pump()
        w.pool.bind(1, 0, 4, {}, snapshot=snapshot_blocks(4))
        w.pump()
        result = w.pool.load(1, [(FA, hashes[b], 10 + b) for b in range(4)], w.load_copier)
        assert result.ok and len(w.mover.held) == 2
        w.mover.run_held(1)  # the first bind's answer
        assert w.pool.verdict(1) is None and w.pool.check.in_use() == 1
        w.mover.run_held()
        assert w.pool.verdict(1).ok and w.pool.check.in_use() == 0
    finally:
        w.close()


def test_a_read_back_that_fails_before_its_copies_frees_its_slice():
    """Read-back setup failing after a slice was taken (here: a device page that cannot be addressed) gives the
    slice back and fails the verdict; the next load reads back as usual."""
    w = World()
    try:
        hashes = chain(10, 16)
        data = w.store(hashes, 4)
        calls = []
        regions = w.device.regions

        def flaky(group, page_index):
            calls.append(page_index)
            if len(calls) == 5:  # the first read-back call (the load made 4)
                raise IndexError("unaddressable page")
            return regions(group, page_index)

        w.pool.device_regions = flaky
        result, _placed = second_turn(w, 1, hashes, 4, urid=401, window=False)
        assert result.ok and w.pool.check.in_use() == 0
        verdict = w.pool.verdict(1)
        assert not verdict.ok and verdict.reason.startswith("readback_refused")
        w.pump()
        assert [f["why"] for f in w.sent("lost")] == ["readback_refused"] and not w.sent("verified")
        w.pool.device_regions = regions
        result, placed = second_turn(w, 2, hashes, 4, urid=402, slot_base=8, window=False)
        assert result.ok and w.pool.verdict(2).ok and all(landed(w, data, placed))
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# building blocks


def test_grain_allocator_prefers_one_run_and_cuts_a_page_only_when_fragmented():
    a = kc.GrainAllocator("m0", [[0, 1, 0, 3], [0, 1, 10, 7], [0, 2, 0, 2]])
    assert a.take(7) == (Grains("m0", 0, 1, 10, 7),)
    got = a.take(4)
    assert got == (Grains("m0", 0, 1, 0, 3), Grains("m0", 0, 2, 0, 1)) and a.free_grains() == 1
    assert a.take(2) is None
    a.give_back(got)
    assert a.free_grains() == 5 and a.take(3) == (Grains("m0", 0, 1, 0, 3),)
    with pytest.raises(ValueError):
        a.add([[0, 2, 1, 1]])  # overlaps a free run


def test_the_hand_off_table_is_bounded_and_keyed_by_the_disaggregated_id():
    t = kc.HandoffTable(cap=2)
    t.note(10, "gen0", 1)
    t.note(10, "gen0", 0, 99)
    t.note(11, "gen1", 2)
    t.note(12, "gen1", 3)
    assert t.counts["dropped"] == 1 and t.take(10) == [] and len(t) == 2
    assert t.take(11) == [("gen1", 2, 11)] and t.take(11) == [] and t.take(None) == []


def test_pool_resume_takes_the_ready_end_when_the_landing_is_late_and_keeps_mainlines_window_rule():
    A = kc.LookupAnswer
    assert kc.pool_resume(A(10, 10, 10, 10), 13, rewind_blocks=2) == (10, "full")
    assert kc.pool_resume(A(12, 12, 10, 10), 13, rewind_blocks=2) == (10, "rewound")
    assert kc.pool_resume(A(12, 12, 6, 6), 13, rewind_blocks=2) == (6, "recovered")
    assert kc.pool_resume(A(12, 12, 6, 6), 13, rewind_blocks=2, fallback=False) == (
        0,
        "window_miss",
    )
    assert kc.pool_resume(A(10, 4, 10, 4, 0.5), 13, rewind_blocks=0, wait_budget_s=2.0) == (
        10,
        "full",
    )
    assert kc.pool_resume(A(10, 4, 10, 4, 5.0), 13, rewind_blocks=0, wait_budget_s=2.0) == (
        4,
        "recovered",
    )
    assert kc.pool_resume(
        A(10, 4, 10, 4, 5.0), 13, rewind_blocks=0, wait_budget_s=2.0, fallback=False
    ) == (0, "window_miss")
    assert kc.pool_resume(A(0), 13, rewind_blocks=2) == (0, "fa_miss")
    assert kc.pool_resume(A(0, status="gone"), 13, rewind_blocks=2) == (0, "fa_miss")


def test_the_rank_areas_are_carved_per_slot_reserved_at_the_directory_and_checked():
    export = {
        "machine": "m9",
        "segment_bytes": 8 * GRAIN_BYTES,
        "numa": {"0": [[0, 0]] * 2, "1": [[0, 0]] * 2},
    }
    carve = kc.carve_rank_areas(export, slots=4, ring_grains=3, check_grains=4)
    assert carve["rank_areas"] == {
        "0": {"ring": [[0, 1, 5, 3]], "check": [[0, 1, 1, 4]]},
        "1": {"ring": [[0, 0, 5, 3]], "check": [[0, 0, 1, 4]]},
        "2": {"ring": [[1, 1, 5, 3]], "check": [[1, 1, 1, 4]]},
        "3": {"ring": [[1, 0, 5, 3]], "check": [[1, 0, 1, 4]]},
    }
    full = dict(export, **carve)
    assert kc.rank_areas(full, 2) == ([[1, 1, 5, 3]], [[1, 1, 1, 4]])
    assert (
        [kc.slot_numa(full, s, 4) for s in range(4)]
        == [0, 0, 1, 1]
        == [kc.slot_numa(export, s, 4) for s in range(4)]
    )
    with pytest.raises(ValueError, match="no room"):
        kc.carve_rank_areas(export, slots=6, ring_grains=3, check_grains=4)
    with pytest.raises(ValueError, match="names no rank areas"):
        kc.rank_areas(export, 0)
    with pytest.raises(ValueError, match="not reserved"):
        kc.rank_areas(dict(full, reserved=carve["reserved"][1:]), 0)
    w = World()
    try:  # the real directory never hands out a grain of this rank's ring or check area, even with nothing else left
        arena = w.d.arenas[("m0", 0)]
        mine = {
            (seg, off + i)
            for runs in (w.ring, w.check)
            for _n, seg, off, count in runs
            for i in range(count)
        }
        assert len(mine) == RING_GRAINS + CHECK_GRAINS and arena.free == arena.total - len(mine)
        handed = set()
        while True:
            got = w.d._alloc([(arena, 1.0)], 1, 1)
            if got is None:
                break
            handed |= {(seg, off + i) for seg, off, count in got[1] for i in range(count)}
        assert len(handed) == arena.total - len(mine) and not handed & mine
    finally:
        w.close()


def test_the_movers_hello_export_names_its_machine_role_and_carves_its_ranks_areas():
    from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka

    m = ka.AnonArena.create("m7", {0: 2 * SEG, 1: 2 * SEG}, segment_bytes=SEG, lock=False)
    try:
        export = km.hello_export(
            m,
            {
                "machine_role": "ctx",
                "rank_areas": {"slots": 4, "ring_mib": 2, "check_mib": 1.5, "pad_mib": 0},
            },
        )
        assert export["machine_role"] == "ctx" and export["numa"] == m.export()["numa"]
        assert [kc.rank_areas(export, slot) for slot in range(4)] == [
            ([[0, 1, 28, 4]], [[0, 1, 25, 3]]),
            ([[0, 1, 21, 4]], [[0, 1, 18, 3]]),
            ([[1, 1, 28, 4]], [[1, 1, 25, 3]]),
            ([[1, 1, 21, 4]], [[1, 1, 18, 3]]),
        ]
        assert len(export["reserved"]) == 8 and [kc.slot_numa(export, s, 4) for s in range(4)] == [
            0,
            0,
            1,
            1,
        ]
        gen = km.hello_export(m, {"machine_role": "gen"})
        assert gen["machine_role"] == "gen" and "rank_areas" not in gen and "reserved" not in gen
        with pytest.raises(km.MoverError, match="machine_role"):
            km.hello_export(m, {})
        with pytest.raises(km.MoverError, match="rank_areas"):
            km.hello_export(m, {"machine_role": "ctx"})
    finally:
        m.close()


def test_one_hello_with_the_layout_and_the_directorys_groups_must_be_the_layouts(world):
    w = world
    hellos = w.sent("hello")
    assert len(hellos) == 1 and hellos[0]["role"] == "ctx"
    assert (hellos[0]["fingerprint"], hellos[0]["layout"], hellos[0]["rank"]) == (w.fp, w.doc, 0)
    wrong = kc.DirectoryLink(SimpleNamespace(hello={"status": "ok", "fa_group": 0, "win_group": 1}))
    with pytest.raises(ValueError, match="layout"):
        kc.CtxPool(
            directory=wrong,
            mover=w.mover,
            layout=w.layout,
            machine="m0",
            rank=0,
            local_arena=w.m0,
            arenas=w.arenas,
            device_regions=w.device.regions,
            load_copiers=[w.load_copier],
            save_copier=w.save_copier,
            ring=w.ring,
            check=w.check,
            threads=False,
        )


def test_the_stats_line_counts_the_cumem_calls_made_since_the_pool_started_serving(world):
    """start_ctx_pool takes the process's cuMem counts as the pool starts serving (arena.cumem_calls); its stats line
    then carries every call since -- none, with TRTLLM_KV_POOL_IMPORT_AT_START: serving never maps."""
    from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka

    w = world
    assert w.pool.stats()["cumem_serving"] is None  # not started by start_ctx_pool
    w.pool.cumem_at_start = ka.cumem_calls()
    assert set(w.pool.stats()["cumem_serving"].values()) == {0}
    ka.tally("map", 2)
    ka.tally("set_access")
    got = w.pool.stats()["cumem_serving"]
    assert (got["map"], got["set_access"], got["import_handle"]) == (2, 1, 0)


def test_check_slices_too_small_for_a_page_are_never_used():
    """A check run whose tail cannot hold one page of every group leaves that tail unused (a read-back there would
    overrun into the next slice); with read-backs on and no slice at all the pool refuses to start."""
    from tensorrt_llm._torch.pyexecutor.kv_pool.layout import GroupSpec, PoolLayout, RegionSpec

    w = World()
    try:
        big = PoolLayout(
            4,
            (
                GroupSpec(WIN, 16, (RegionSpec(600 << 10, 600 << 10, "e4m3"),)),
                GroupSpec(FA, None, (RegionSpec(64 << 10, 64 << 10, "e4m3"),)),
            ),
        )  # 2-grain pages
        link = kc.DirectoryLink(SimpleNamespace(hello={}))

        def pool(check, readback=1.0):
            return kc.CtxPool(
                directory=link,
                mover=w.mover,
                layout=big,
                machine="m0",
                rank=0,
                local_arena=w.m0,
                arenas=w.arenas,
                device_regions=w.device.regions,
                load_copiers=[w.load_copier],
                save_copier=w.save_copier,
                check=check,
                readback=readback,
                threads=False,
                tunables=kc.CtxTunables(check_region_bytes=4 * GRAIN_BYTES),
            )

        p = pool([[0, 1, 4, 5]])  # one slice of 4 grains, a 1-grain tail
        assert (
            len(p._check_rows) == 1
            and p.check_grains_unused == 1
            and p.check._regions[0].nbytes == 4 * GRAIN_BYTES
        )
        with pytest.raises(ValueError, match="no check area"):
            pool([[0, 1, 4, 1]])
        assert pool([[0, 1, 4, 1]], readback=0.0).check_grains_unused == 1
    finally:
        w.close()


def test_the_send_gate_lets_a_request_changed_while_held_go_its_own_way():
    pool = SimpleNamespace(verdict=lambda rid: None)
    held = SimpleNamespace(request_id=1, state="done")
    gate = kc.SendGate(
        lambda: pool,
        finished=lambda r: True,
        hold=lambda r: r.state,
        unhold=lambda r, st: False,
        fail=lambda r, why: None,
    )
    assert gate.admit([held]) == [] and gate.holding() == 1
    pool.verdict = lambda rid: kc.Verdict(True)
    assert gate.admit([]) == [] and gate.holding() == 0 and gate.counts["stale"] == 1


# ---------------------------------------------------------------------------------------------------------------
# the pool's own threads, and many turns at random


def test_the_pools_own_threads_drive_lookup_bind_load_and_signing():
    """threads=True, as in an engine: nothing pumped by hand. The gate's bounded wait sees the answer arrive."""
    w = World(threads=True, tunables=tun(admit_wait_s=2.0, write_wait_s=2.0))
    try:
        hashes = chain(12, 17)
        data = w.store(hashes, 6)
        assert (
            w.pool.pending([(1, 1001, lambda: (hashes, 11))]) == set()
        )  # answered within the wait
        w.pool.note_unit(1, 12, snapshot_blocks(12), bind=False)
        w.pool.bind(1, 0, 6, {WIN: snapshot_blocks(6)}, snapshot=snapshot_blocks(6))
        placed = [(FA, b, b) for b in range(6)] + [(WIN, b, b) for b in snapshot_blocks(6)]
        result = w.pool.load(1, [(g, hashes[b], i) for g, b, i in placed], w.load_copier)
        assert result.ok and all(landed(w, data, placed)) and w.pool.verdict(1).ok
        new = save_pass(w, 1, hashes, range(6, 12), seed=3, base=20)
        save_pass(w, 1, hashes, snapshot_blocks(12), seed=4, group=WIN, base=20)
        assert wait_for(lambda: len(w.mover.ops("win_landed")) == 2)
        assert signatures(w).get(6) and all(signatures(w)[b] == [xxh3(new[b])] for b in new)
        assert w.pool.handoff(1, [("g", 0, 1001)])
        assert wait_for(lambda: [f for f in w.sent("handoff") if f["rid"] == "1001"])
        assert w.reads_held() == 0 and w.violations() == []
    finally:
        w.close()


@pytest.mark.parametrize("ablated", [False, True], ids=["guard", "ablated"])
def test_the_pools_own_threads_and_a_loader_thread_touch_only_the_ranks_gpu(monkeypatch, ablated):
    """threads=True, the copiers' events CUDA events made by the engine thread on GPU 2 (remote.DeviceGuard): a load
    from a loader thread that starts on device 0, the save completer, the directory link -- every CUDA call of every
    thread runs on GPU 2, and no other GPU ever gets a context. With the guard ablated the loader's and the pool
    threads' calls land on GPU 0 (a gen copy thread, out of memory on rank 0's GPU)."""
    if ablated:
        monkeypatch.setattr(kr.DeviceGuard, "bind", lambda self: None)
    w = World(threads=True, cuda_device=2, tunables=tun(admit_wait_s=2.0, write_wait_s=2.0))
    out = {}
    try:
        hashes = chain(12, 19)
        data = w.store(hashes, 6)
        assert w.pool.pending([(1, 1001, lambda: (hashes, 11))]) == set()
        w.pool.note_unit(1, 12, snapshot_blocks(12), bind=False)
        w.pool.bind(1, 0, 6, {WIN: snapshot_blocks(6)}, snapshot=snapshot_blocks(6))
        placed = [(FA, b, b) for b in range(6)] + [(WIN, b, b) for b in snapshot_blocks(6)]

        def loader():  # a worker loader thread, its device not set
            out["device"] = w.cudart["load"].device()
            out["result"] = w.pool.load(1, [(g, hashes[b], i) for g, b, i in placed], w.load_copier)

        t = threading.Thread(target=loader, name="kvpool-loader-0")
        t.start()
        t.join(10)
        assert out["device"] == 0 and out["result"].ok and all(landed(w, data, placed))
        new = save_pass(w, 1, hashes, range(6, 12), seed=3, base=20)
        assert wait_for(lambda: all(signatures(w).get(b) for b in new))
    finally:
        w.close()
    calls = [c for rt in w.cudart.values() for c in rt.on_device]
    threads = {name for _call, name, _device in calls}
    assert "kvpool-loader-0" in threads and "kvpool-ctx-save-0" in threads, (
        threads
    )  # those threads made CUDA calls

    def owner_only():
        for name, rt in w.cudart.items():
            others = sorted(set(rt.contexts) - {2})
            assert not others, (
                f"{name} copier: contexts on GPUs {others}: {[c for c in rt.on_device if c[2] != 2][:4]}"
            )

    if ablated:
        with pytest.raises(AssertionError):
            owner_only()
    else:
        owner_only()
        binds = sum(c._events.counts["thread_binds"] for c in (w.load_copier, w.save_copier))
        assert binds >= 2 and w.pool.stats()["events"]["disable_timing"]["thread_binds"] == binds


@pytest.mark.parametrize("seed", range(8))
def test_a_random_world_of_turns_keeps_the_invariants(seed):
    """Sessions of turns, each turn resuming at the previous one's end, with faults at random: a host copy one bit
    off, a load copy that fails (the request restarts and loads again), a cancel before the hand-off, a directory that
    does not answer the lookup for a while, the read-back share at random. After every turn: no copy race, every
    loaded page the writer's bytes or a bad verdict and `lost` (never a good verdict on wrong bytes), no read count
    held. At the end: no grain quarantined to this rank, every lookup answered, the directory's tables consistent
    (debug mode checks them after every message)."""
    rng = random.Random(seed)
    w = World(
        segments=8,
        readback=rng.choice((1.0, 0.5)),
        check_grains=16,
        tunables=tun(check_region_bytes=8 * GRAIN_BYTES, retry_s=0.001, retry_max_s=0.002),
    )
    try:
        sessions = {}  # session -> (hashes, {(group, block): bytes} of its last turn's unit, its end)
        chains = 0  # a dropped session starts over on a chain of its own (other bytes for registered blocks: I12)
        rid = 0
        seen = []  # (fault, what came of it)
        for _turn in range(20):
            s = rng.randrange(3)
            rid += 1
            if s not in sessions:
                chains += 1
                hashes = chain(40, 100 * seed + chains)
                end = rng.choice((4, 6, 8))
                sessions[s] = (
                    hashes,
                    w.store(hashes, end, seed=1000 * seed + rid, rid=500 + rid, slot_base=40),
                    end,
                )
                continue
            hashes, unit, end = sessions[s]
            new_end = min(len(hashes) - 1, end + rng.choice((2, 4)))
            fault = rng.choice(("none", "none", "corrupt", "copy_fail", "cancel", "lookup_down"))
            if fault == "corrupt":
                flip_bit(w, hashes, rng.randrange(end))
            if fault == "lookup_down":
                w.client.hold.add("lookup")
                w.pool.lookup_ahead(rid, rid, hashes[:new_end], new_end - 1)
                w.pump()
                assert w.pool.answer(rid) is None
                w.client.hold.discard("lookup")
                assert wait_for(lambda: w.pool.answer(rid) is not None, pump=w.pump)
            if fault == "copy_fail":
                w.load_stream.fail_on_call = w.load_stream.calls + 1
            turn = hashes[:new_end]
            result, placed = second_turn(w, rid, turn, end, urid=rid)
            if fault == "copy_fail":
                assert not result.ok
                w.pool.release(rid, "restart", keep=True)
                result, placed = second_turn(w, rid, turn, end, urid=rid)
            assert result.ok and w.violations() == []
            verdict = w.pool.verdict(rid)
            right = all(w.device.read(g, i) == unit[(g, b)] for g, b, i in placed)
            if fault == "corrupt" and not verdict.ok:
                w.pump()
                assert [f for f in w.sent("lost") if f["rid"] == str(rid)] and w.unit(
                    hashes, end
                ) is None
                seen.append((fault, "caught"))
                del sessions[s]
                continue
            assert verdict.ok and (right or fault == "corrupt"), (fault, verdict)
            if (
                fault == "corrupt"
            ):  # not read back (a share): the bad page stays undetected here, as by design
                w.pool.release(rid, "freed")
                w.pump()
                seen.append((fault, "not read back"))
                del sessions[s]
                continue
            seen.append((fault, "loaded"))
            if fault == "cancel":
                w.pool.release(rid, "cancelled")
                w.pump()
                assert w.unit(hashes, end) is not None and w.reads_held() == 0
                continue
            fresh = save_pass(w, rid, turn, range(end, new_end), seed=rid, base=20)
            window = save_pass(
                w, rid, turn, snapshot_blocks(new_end), seed=rid + 50, group=WIN, base=20
            )
            w.pool.complete_saves()
            assert w.pool.handoff(rid, [("g", 0, rid)], max_new=16)
            w.pump()
            blocks = {**{b: raw for (g, b), raw in unit.items() if g == FA}, **fresh}
            w.gen.land(str(rid), blocks)
            w.gen.end(str(rid))
            assert w.unit(turn, new_end) is not None and w.reads_held() == 0
            sessions[s] = (
                hashes,
                {
                    **{(FA, b): raw for b, raw in blocks.items()},
                    **{(WIN, b): raw for b, raw in window.items()},
                },
                new_end,
            )
        w.pump()
        assert w.violations() == [] and w.reads_held() == 0 and not w.d.quarantine.get("ctx0")
        assert w.pool.counts["admit_unanswered"] == 0 and w.pool.counts["save_dropped"] == 0
        assert len({f for f, _ in seen} - {"none"}) >= 3, seen  # the world exercised its faults
        _SEEN.update(seen)
    finally:
        w.close()


_SEEN = set()


def test_the_random_worlds_caught_a_bad_page_by_its_read_back():
    """Runs after the eight seeds (file order): between them every fault happened, and a bad host page was caught."""
    if not _SEEN:
        pytest.skip("the random worlds did not run in this process")
    assert {f for f, _ in _SEEN} >= {"corrupt", "copy_fail", "cancel", "lookup_down"}
    assert ("corrupt", "caught") in _SEEN


# ---------------------------------------------------------------------------------------------------------------
# reads of a generation rank's HBM (bind gen_reads): into the landing pad, checked there, only then H2D


def gen_held(w, monkeypatch, source, data, blocks, *, instance="g", rank=0, generation=7):
    """A gen-held chain made at the directory boundary (the integrated world has the directory's own): a bind
    answer's `reads` rows of the segments holding any of `blocks` become `gen_reads` rows -- those blocks in
    generation rank (instance, rank)'s HBM at fresh page indices ({FA group: pages}, as gen_end names them), their
    bytes the truth (`data`), their writers' signatures moved after the window's."""
    handle = w.d.handle
    source.hbm.setdefault((instance, rank), Device(64))
    pages = iter(range(64))

    def inject(msg, payload=b""):
        out = []
        for dest, m, p in handle(msg, payload):
            if msg.get("op") == "bind" and "re" in m and m.get("reads"):
                sigs, i, reads, rsigs, gens, gsigs = kp.unpack_u64(p), 0, [], [], [], []
                for row in m["reads"]:
                    first, count = int(row[0]), int(row[1])
                    mine, i = sigs[i : i + count], i + count
                    if any(first <= b < first + count for b in blocks):
                        idx = [next(pages) for _ in range(count)]
                        for k, page in enumerate(idx):
                            source.hbm[(instance, rank)].write(FA, page, data[(FA, first + k)])
                        gens.append([first, count, instance, rank, generation, {str(FA): idx}])
                        gsigs += mine
                    else:
                        reads.append(row)
                        rsigs += mine
                m, p = dict(m, reads=reads, gen_reads=gens), kp.pack_u64(rsigs + sigs[i:] + gsigs)
            out.append((dest, m, p))
        return out

    monkeypatch.setattr(w.d, "handle", inject)


def test_a_load_pulls_the_blocks_a_generation_rank_holds_and_copies_them_h2d_only_once_checked(
    monkeypatch,
):
    """Blocks 4-11 in a generation rank's HBM: four `pull` tasks of two pages, two in flight (one read while the one
    before is checked), each read by the mover into the landing pad and checked against its writers' signatures
    before it answers; copied H2D only once checked. The loaded pages are the writer's bytes, the read count goes
    back with load_done, every pad slice comes back."""
    source = FakeGenSource()
    w = World(pad_grains=4, gen_source=source, tunables=tun(gen_piece_bytes=2 * GRAIN_BYTES))
    try:
        hashes = chain(14, 31)
        data = w.store(hashes, 12)
        w.mover.delay_s = (
            0.02  # answered late, from another thread: the next pull is posted meanwhile
        )
        gen_held(w, monkeypatch, source, data, range(4, 12))
        flight, lock = {"now": 0, "most": 0}, threading.Lock()
        post = w.mover.post

        def counted(header, payload=b"", on_result=None, timeout=5.0):
            if header.get("kind") != "pull":
                return post(header, payload, on_result, timeout)

            def answered(op, fields, out):
                with lock:
                    flight["now"] -= 1
                on_result(op, fields, out)

            with lock:
                flight["now"] += 1
                flight["most"] = max(flight["most"], flight["now"])
            return post(header, payload, answered, timeout)

        w.mover.post = counted
        result, placed = second_turn(w, 1, hashes, 12, urid=501, window=False)
        w.mover.join()
        assert result.ok and all(landed(w, data, placed)), result
        assert sorted(r[3] for r in source.reads) == [[0, 1], [2, 3], [4, 5], [6, 7]]
        assert flight["most"] == 2  # the next piece read while one is checked, never more than two
        pads = [(h, f) for h, f, _p in w.mover.ops("verified") if h["meta"].get("stage") == "pad"]
        assert len(pads) == 4 and all(
            f["ok"] and f["pull"] == "read" and h["kind"] == "pull" for h, f in pads
        )
        assert {tuple(h["source"]["pages"]) for h, _f in pads} == {(0, 1), (2, 3), (4, 5), (6, 7)}
        c = w.pool.counts
        assert (
            c["gen_read_pieces"],
            c["gen_read_pages"],
            c["gen_read_bad"],
            c["gen_read_loads"],
        ) == (4, 8, 0, 1)
        assert w.pool.pad.in_use() == 0 and w.pool.verdict(1).ok
        w.pump()
        assert [f["grant"] for f in w.sent("load_done") if f["rid"] == "501"] == list(
            w.pool._state(1).grants
        )
        assert w.reads_held() == 0
    finally:
        w.close()


def test_with_more_pad_pieces_in_flight_a_load_keeps_that_many_pulls_out_and_still_copies_only_checked_ones(
    monkeypatch,
):
    """TRTLLM_KV_POOL_PAD_INFLIGHT=4 (tunable pad_inflight): the same eight blocks in four pieces, all four pulls out
    before the first answer is looked at (a pad of four slices); each still copied H2D only once its check passed,
    the loaded pages the writer's bytes, every slice back."""
    source = FakeGenSource()
    w = World(
        pad_grains=8,
        gen_source=source,
        tunables=tun(gen_piece_bytes=2 * GRAIN_BYTES, pad_inflight=4),
    )
    try:
        hashes = chain(14, 33)
        data = w.store(hashes, 12)
        w.mover.delay_s = 0.02  # answered late, from another thread
        gen_held(w, monkeypatch, source, data, range(4, 12))
        flight, lock = {"now": 0, "most": 0}, threading.Lock()
        post = w.mover.post

        def counted(header, payload=b"", on_result=None, timeout=5.0):
            if header.get("kind") != "pull":
                return post(header, payload, on_result, timeout)

            def answered(op, fields, out):
                with lock:
                    flight["now"] -= 1
                on_result(op, fields, out)

            with lock:
                flight["now"] += 1
                flight["most"] = max(flight["most"], flight["now"])
            return post(header, payload, answered, timeout)

        w.mover.post = counted
        result, placed = second_turn(w, 1, hashes, 12, urid=503, window=False)
        w.mover.join()
        assert result.ok and all(landed(w, data, placed)), result
        assert flight["most"] == 4  # every piece out at once
        c = w.pool.counts
        assert (c["gen_read_pieces"], c["gen_read_pages"], c["gen_read_bad"]) == (4, 8, 0)
        assert w.pool.pad.in_use() == 0 and w.pool.verdict(1).ok
    finally:
        w.close()


def test_the_pad_pieces_in_flight_come_from_the_environment_two_unless_set(monkeypatch):
    monkeypatch.delenv(kc.PAD_INFLIGHT_ENV, raising=False)
    assert kc.pad_inflight() == 2 and kc.CtxTunables.from_env().pad_inflight == 2
    monkeypatch.setenv(kc.PAD_INFLIGHT_ENV, "6")
    assert kc.pad_inflight() == 6 and kc.CtxTunables.from_env().pad_inflight == 6
    for bad in ("1", "65", "four", "-3"):
        monkeypatch.setenv(kc.PAD_INFLIGHT_ENV, bad)
        with pytest.raises(ValueError, match="TRTLLM_KV_POOL_PAD_INFLIGHT"):
            kc.pad_inflight()


def test_a_gen_read_that_does_not_match_its_writer_is_never_copied_h2d_and_the_request_recomputes(
    monkeypatch,
):
    source = FakeGenSource()
    w = World(pad_grains=4, gen_source=source, tunables=tun(gen_piece_bytes=2 * GRAIN_BYTES))
    try:
        hashes = chain(14, 32)
        data = w.store(hashes, 12)
        gen_held(w, monkeypatch, source, data, range(4, 8))
        for b in range(4, 8):
            w.device.write(
                FA, b, b"\x33" * len(data[(FA, b)])
            )  # what the pages hold before the load
        source.flip = 1  # the first piece's bytes broke on their way
        result, _placed = second_turn(w, 2, hashes, 12, urid=502, window=False)
        assert not result.ok and not result.reoffer and "gen_read_mismatch" in result.reason
        assert all(
            w.device.read(FA, b) == b"\x33" * len(data[(FA, b)]) for b in (4, 5)
        )  # never H2D
        assert w.pool.counts["gen_read_bad"] == 1 and w.pool.pad.in_use() == 0
        w.pump()
        (bad,) = [
            f for h, f, _p in w.mover.ops("verified") if not f["ok"]
        ]  # the mover's answer, to the directory too
        assert (
            bad["pull"] == "read" and bad["mismatch_pages"] == 1 and bad["meta"]["stage"] == "pad"
        )
        assert not w.sent(
            "verified"
        )  # the rank adds nothing: the directory has the mover's verdict
        assert (
            w.sent("load_done") and w.reads_held() == 0 and not w.sent("lost")
        )  # it runs again, recomputed
    finally:
        w.close()


def test_a_gen_read_that_fails_gives_its_grant_back_and_is_offered_again(monkeypatch):
    source = FakeGenSource()
    w = World(pad_grains=4, gen_source=source, tunables=tun(gen_piece_bytes=2 * GRAIN_BYTES))
    try:
        hashes = chain(14, 33)
        data = w.store(hashes, 12)
        gen_held(w, monkeypatch, source, data, range(8, 12))
        source.fail = 1
        result, _placed = second_turn(w, 3, hashes, 12, urid=503, window=False)
        assert not result.ok and result.reoffer and "failed" in result.reason
        assert w.pool.counts["gen_read_errors"] == 1 and w.pool.pad.in_use() == 0
        w.pump()
        assert w.sent("load_done") and w.reads_held() == 0 and not w.sent("verified")
        (failed,) = [f for _h, f, _p in w.mover.ops("verified") if not f["ok"]]
        assert (
            failed["pull"] == "failed" and "verified_bad" not in w.d.counts
        )  # never the directory's to judge
    finally:
        w.close()


def test_without_a_gen_source_in_the_mover_a_gen_held_prefix_is_recomputed(monkeypatch):
    w = World(pad_grains=4)
    try:
        hashes = chain(14, 34)
        data = w.store(hashes, 8)
        gen_held(w, monkeypatch, FakeGenSource(), data, range(0, 4))
        result, _placed = second_turn(w, 4, hashes, 8, urid=504, window=False)
        assert not result.ok and not result.reoffer and w.pool.counts["gen_reads_unreadable"] == 1
        (refused,) = [f for _h, f, _p in w.mover.ops("verified")]
        assert refused["pull"] == "refused" and "no gen_source" in refused["error"]
        w.pump()
        assert w.reads_held() == 0 and w.pool.pad.in_use() == 0
    finally:
        w.close()


def test_a_pull_the_mover_could_not_stop_retires_its_pad_slice_for_good(monkeypatch):
    """A read that may still write its pad slice (`pull` "unsafe", answered with `ends`): the load fails and is offered
    again, and that slice is retired for good (pad_retired, its bytes counted) -- the mover's `pull_ended` does not
    bring it back (closing the peer's endpoints and letting the transfer go stop no GET the NIC posted: NIXL's
    release is not a fence)."""
    source = FakeGenSource()
    w = World(pad_grains=4, gen_source=source, tunables=tun(gen_piece_bytes=2 * GRAIN_BYTES))
    try:
        hashes = chain(14, 35)
        data = w.store(hashes, 12)
        gen_held(w, monkeypatch, source, data, range(8, 12))
        source.unsafe = 1
        result, _placed = second_turn(w, 5, hashes, 12, urid=505, window=False)
        assert not result.ok and result.reoffer and "could not be stopped" in result.reason
        c = w.pool.counts
        assert (c["pad_retired"], c["gen_read_errors"]) == (1, 1) and w.pool.pad.in_use() == 1
        assert (
            c["pad_retired_bytes"] == w.pool._pad_bytes and w.pool.stats()["pad_retired_now"] == 1
        )
        (unsafe,) = [f for _h, f, _p in w.mover.ops("verified") if f["pull"] == "unsafe"]
        assert unsafe["ends"]
        w.pump()
        assert w.sent("load_done") and w.reads_held() == 0
        source.ended[0].set()  # the mover closed its peer's endpoints and let go of the transfer
        assert wait_for(lambda: c["pad_ended_kept"] == 1, timeout=10)
        assert (
            w.pool.pad.in_use() == 1 and w.mover.mover.stats()["pulls"]["ended"] == 1
        )  # still retired
        free = w.pool.pad.take(timeout=0)
        assert (
            free is not None and w.pool.pad.take(timeout=0) is None
        )  # one slice left for the next load
        w.pool.pad.release(free)
    finally:
        w.close()


def test_a_pull_that_timed_out_retires_its_slice_and_its_late_get_never_reaches_a_later_load(
    monkeypatch,
):
    """M4 (R1, LMCache's P2P release-on-timeout): the mover's read of a piece runs past its timeout -- NIXL says DONE
    late, and its status is the transfer's last request's: a GET of it may still land -- answered `failed` with
    `timed_out`: that slice is retired for good (pad_retired, its bytes counted) and the load is offered again. The
    late GET request's bytes then land in that slice while a later load's H2D copies are being submitted: the later load
    never had the slice, and every page it loaded holds the source's bytes."""
    source = FakeGenSource()
    w = World(pad_grains=6, gen_source=source, tunables=tun(gen_piece_bytes=2 * GRAIN_BYTES))
    try:
        hashes = chain(14, 36)
        data = w.store(hashes, 12)
        gen_held(w, monkeypatch, source, data, range(8, 12))
        real_read, late = source.read, []

        def read(instance, rank, generation, pages, dsts, timeout_s):
            real_read(instance, rank, generation, pages, dsts, timeout_s)
            if not late:  # the first read: DONE past its timeout (mover.NixlPullSource._transfer's TimeoutError)
                late.append([(int(a), int(n)) for spans in dsts for a, n in spans])
                raise TimeoutError("a NIXL read of its pages took over its timeout")

        monkeypatch.setattr(source, "read", read)
        result, _placed = second_turn(w, 5, hashes, 12, urid=505, window=False)
        assert not result.ok and result.reoffer
        c = w.pool.counts
        (timed,) = [f for _h, f, _p in w.mover.ops("verified") if f.get("timed_out")]
        assert timed["pull"] == "failed" and not timed["ok"]
        assert (
            c["pad_retired"] == 1
            and c["pad_retired_bytes"] == w.pool._pad_bytes
            and w.pool.pad.in_use() == 1
        )
        w.pump()
        real_submit, landed_late = kc.CtxPool._submit, []

        def submit(self, copier, plan, *, source=None, then=None):
            if (
                then is not None
            ):  # a checked piece's H2D copies: the late GET lands in the timed-out slice now
                for address, n in late[0]:
                    ctypes.memset(address, 0xDD, n)
                landed_late.append(1)
            return real_submit(self, copier, plan, source=source, then=then)

        monkeypatch.setattr(kc.CtxPool, "_submit", submit)
        again, placed = second_turn(w, 6, hashes, 12, urid=506, window=False)
        assert again.ok and landed_late and all(landed(w, data, placed))
        assert (
            w.pool.pad.in_use() == 1 and c["pad_retired"] == 1
        )  # the retired slice, never taken again
    finally:
        w.close()


def test_a_checked_piece_whose_h2d_submit_fails_gives_its_pad_slice_back(monkeypatch):
    """The H2D copies of a checked piece fail at their submit (an injected cudaMemcpyAsync failure; the copier drains
    the stream, drops the ticket's `then` and raises): the load fails and is offered again, and that piece's slice is
    back -- it stayed out for good before -- for the next load to use."""
    source = FakeGenSource()
    w = World(pad_grains=4, gen_source=source, tunables=tun(gen_piece_bytes=2 * GRAIN_BYTES))
    try:
        hashes = chain(14, 35)
        data = w.store(hashes, 12)
        gen_held(w, monkeypatch, source, data, range(8, 12))
        real, failed = kc.CtxPool._submit, []

        def submit(self, copier, plan, *, source=None, then=None):
            if (
                then is not None and not failed
            ):  # the first piece's H2D (load()'s own copies carry no `then`)
                failed.append(1)
                raise RuntimeError("cudaMemcpyAsync failed: injected")
            return real(self, copier, plan, source=source, then=then)

        monkeypatch.setattr(kc.CtxPool, "_submit", submit)
        result, _placed = second_turn(w, 5, hashes, 12, urid=505, window=False)
        assert failed and not result.ok and result.reoffer and "copy failed" in result.reason
        assert w.pool.pad.in_use() == 0 and w.pool.counts["pad_retired"] == 0
    finally:
        w.close()


def test_the_landing_pad_is_carved_reserved_and_may_span_segments():
    export = {"machine": "m9", "segment_bytes": 8 * GRAIN_BYTES, "numa": {"0": [[0, 0]] * 3}}
    carve = kc.carve_rank_areas(export, slots=1, ring_grains=2, check_grains=2, pad_grains=10)
    full = dict(export, **carve)
    assert kc.rank_areas(full, 0) == ([[0, 2, 6, 2]], [[0, 2, 4, 2]])
    assert kc.rank_pad(full, 0) == [
        [0, 2, 0, 4],
        [0, 1, 2, 6],
    ]  # the rest of segment 2, then segment 1
    assert (
        kc.rank_pad(
            dict(export, **kc.carve_rank_areas(export, slots=1, ring_grains=2, check_grains=2)), 0
        )
        == []
    )
    w = World(pad_grains=6)
    try:
        assert sum(r[3] for r in w.pad) == 6 and w.d.arenas[("m0", 0)].free == w.d.arenas[
            ("m0", 0)
        ].total - (RING_GRAINS + CHECK_GRAINS + 6)
    finally:
        w.close()


def test_a_bind_still_waiting_when_its_budget_is_a_rounding_away_is_asked_again_a_retry_later_never_in_a_spin():
    """The wait budget's remainder can be a float's rounding (0.67 + 0.3 - 0.97 = 5.6e-17): the retry still comes
    at least retry_s later -- one bind per pump at a frozen clock, never a busy loop -- and past the deadline the
    next answer ends the wait (the load-failure path)."""
    t = [0.67]
    w = World(clock=lambda: t[0], tunables=tun(bind_wait_s=0.3, retry_s=0.01))
    try:
        hashes = chain(10, 41)
        w.store(hashes, 8)
        asked = []

        def request(op, payload=b"", **fields):
            if op != "bind":
                return real(op, payload, **fields)
            asked.append(t[0])
            if len(asked) > 50:
                raise AssertionError("the bind is asked again and again at one clock")
            return {
                "status": kp.WAIT,
                "grant": 0,
                "hit": fields["hit"],
                "reads": [],
                "gen_reads": [],
                "wait": [fields["from"], 0.1],
                "win": None,
                "write": None,
                "fa_write": [],
            }, b""

        real = w.directory.request
        w.directory.request = request
        w.pool.lookup_ahead(1, 601, hashes, 9)
        w.pump()
        w.pool.note_unit(1, 10, snapshot_blocks(10), bind=False)
        w.pool.bind(1, 0, 8, {WIN: snapshot_blocks(8)}, snapshot=snapshot_blocks(8))
        assert w.pool.pump_outbox() == 1 and asked == [0.67]
        t[0] = (
            0.97  # 0.97 - 0.67 = 0.29999999999999993: still inside the 0.3 s budget, by a rounding
        )
        assert w.pool.pump_outbox() == 1 and asked == [
            0.67,
            0.97,
        ]  # once at this clock, then a retry_s later
        assert w.pool._timed and w.pool._timed[0][0] >= 0.98 - 1e-9
        t[0] = 0.98
        w.pool.pump_outbox()
        assert w.pool.counts["bind_wait_timeout"] == 1 and len(asked) == 3
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# T6: in-pass failures while the pass's writes are in flight, restarted with the pool

T6_SEEDS = range(6)
T6_TURNS = 4
T6_REUSE_MAX = 2  # PyExecutor.INPASS_RESTART_REUSE_MAX: restarts with the pool per request


def _t6_world(w, seed, keep):
    """A stored prefix of 10 blocks, then T6_TURNS requests continuing it. Each binds and loads the prefix and saves
    two new blocks; with probability 0.6 (always on a request's first try, so every seed fails some) its in-pass
    load is taken as failed right then -- the save's writes still in flight -- and the request is freed the way the
    executor frees it: as a restart with the pool (`release(rid, "restart", keep=True)`, what
    TRTLLM_KV_POOL_INPASS_RESTART_KEEPS_POOL makes of it) or, `keep` False, as the older code did (a full release:
    reason freed). Returns the tallies."""
    rng = random.Random(seed)
    hashes = chain(14, 1)
    w.store(hashes, 10)
    out = dict(restarts=0, gone=0, recomputed=0, loaded=0, per_request=[])
    for turn in range(T6_TURNS):
        rid, urid, failures = 10 + turn, 600 + turn, 0
        while True:
            w.pool.lookup_ahead(rid, urid, hashes, 13)
            assert wait_for(lambda: w.pool.answer(rid) is not None, pump=w.pump)
            answer = w.pool.answer(rid)
            if answer.status != kc.OK:
                out["gone"] += (
                    1  # the run again was answered gone: it runs without the pool's prefix
                )
                break
            if answer.resume == 0:
                out["recomputed"] += 1  # the pool had nothing for it: a whole recompute
                break
            result, _placed = second_turn(w, rid, hashes, answer.resume, urid=urid)
            assert result.ok and result.pages == answer.resume + len(snapshot_blocks(answer.resume))
            save_pass(
                w, rid, hashes, [10, 11], seed=20 + turn, base=20
            )  # its writes: in flight from here
            if failures < T6_REUSE_MAX and (failures == 0 or rng.random() < 0.6):
                failures += 1
                out["restarts"] += 1
                assert w.pool.release(rid, "restart" if keep else "freed", keep=keep)
                w.pump()
                continue
            out["loaded"] += 1
            break
        out["per_request"].append(failures)
    w.pump()
    return out, hashes


@pytest.mark.parametrize("seed", T6_SEEDS)
def test_t6_in_pass_failures_while_writes_are_in_flight_restart_with_the_pool(world, seed):
    """With the restart that keeps the pool: no run again is answered gone, none recomputes its prompt while the pool
    holds its prefix, a request restarts at most T6_REUSE_MAX times, every request ends loading the prefix, and once
    the writes drained nothing of the chain is left landing (a fresh lookup's ready is its resume, nothing to wait
    for); no lost, no signature conflict, no stream violation."""
    w = world
    out, hashes = _t6_world(w, seed, keep=True)
    assert out["gone"] == 0 and out["recomputed"] == 0 and out["loaded"] == T6_TURNS
    assert out["restarts"] >= T6_TURNS and max(out["per_request"]) <= T6_REUSE_MAX
    assert w.pool.counts["lost"] == 0 and w.pool.counts["lookup_gone"] == 0
    w.pool.lookup_ahead(99, 699, hashes, 13)
    assert wait_for(lambda: w.pool.answer(99) is not None, pump=w.pump)
    fresh = w.pool.answer(99)
    assert (
        fresh.status == kc.OK
        and fresh.resume == 10
        and fresh.ready == fresh.resume
        and fresh.wait_s == 0.0
    )
    assert w.d.counts.get("sig_conflict", 0) == 0 and w.violations() == []


@pytest.mark.parametrize("seed", T6_SEEDS)
def test_t6_reverse_the_full_release_of_426ad8678f_answers_the_run_again_gone(world, seed):
    """The reverse check: freed in full (the in-pass failure's release before the fix), each request's run again is
    answered gone -- it runs without the pool's prefix and recomputes its prompt (a loop) -- although the
    pool still holds the prefix, which a fresh request id loads."""
    w = world
    out, hashes = _t6_world(w, seed, keep=False)
    assert out["gone"] == T6_TURNS and out["loaded"] == 0 and out["restarts"] == T6_TURNS
    assert w.pool.counts["lost"] >= T6_TURNS
    w.pool.lookup_ahead(99, 699, hashes, 13)
    assert wait_for(lambda: w.pool.answer(99) is not None, pump=w.pump)
    assert w.pool.answer(99).status == kc.OK and w.pool.answer(99).resume == 10


# ---------------------------------------------------------------------------------------------------------------
# T8 (the context side): the bind's wait by the directory's egress schedule


def test_t8_the_bind_wait_limit_follows_the_eta_while_waiting_is_cheaper_than_recomputing():
    """bind_wait_limit, by cost: off, or no eta_s in the answer -- the fixed budget (bind_wait_s, 2 s); on -- waited +
    eta_s + the margin while that eta is below the recompute cost of the bound prefix (blocks x tokens_per_block x
    recompute_s_per_token), never below the fixed budget, egress_wait_max_s (60 s) only a liveness guard; an eta past
    the recompute cost gives the wait up now."""
    off = kc.CtxTunables()
    on = kc.CtxTunables(
        egress_schedule=True, egress_wait_margin_s=0.5, recompute_s_per_token=6.8e-5
    )
    assert on.egress_wait_max_s == 60.0  # only a liveness guard (the load deadline)
    blocks, tpb = 21275, 32  # a 680 816-token prompt: recomputing it is ~46 s on one rank
    assert kc.bind_wait_limit(off, 1.0, 3.0, blocks, tpb) == 2.0  # the switch off: as before
    assert (
        kc.bind_wait_limit(on, 1.0, None, blocks, tpb) == 2.0
    )  # no eta (an old directory): as before
    assert (
        kc.bind_wait_limit(on, 0.0, 0.5, blocks, tpb) == 2.0
    )  # a short eta: the fixed budget still holds
    assert kc.bind_wait_limit(on, 1.0, 3.0, blocks, tpb) == pytest.approx(
        4.5
    )  # waited 1 + eta 3 + margin
    # several requests on one gen rank's bucket: an eta of 15 s still beats recomputing 680 k tokens (~46 s): wait
    assert kc.bind_wait_limit(on, 1.0, 15.0, blocks, tpb) == pytest.approx(16.5)
    assert (
        kc.bind_wait_limit(on, 30.0, 40.0, blocks, tpb) == 60.0
    )  # past the liveness guard: capped (counted)
    short = 10  # 10 blocks: recomputing 320 tokens is ~22 ms, far below any wait
    assert kc.bind_wait_limit(on, 0.3, 1.0, short, tpb) == pytest.approx(
        0.3
    )  # recompute: give the wait up now


def test_t8_a_paced_gen_read_row_spreads_its_blocks_over_its_span():
    row = kc.GenRead(
        first=0, count=4, instance="g", rank=0, generation=1, pages=(1, 2, 3, 4), sigs=(0, 0, 0, 0)
    )
    assert kc.paced_start(row, 3, now=5.0) == 5.0  # unpaced (an answer without gen_read_at): now
    paced = dataclasses.replace(row, start=10.0, end=14.0)
    assert [kc.paced_start(paced, k, now=9.0) for k in range(4)] == [10.0, 11.0, 12.0, 13.0]
    assert (
        kc.paced_start(paced, 1, now=12.5) == 12.5
    )  # late already: at once, never earlier than its share


def test_t8_waiting_for_a_paced_start_never_sleeps_a_negative_time():
    """wait_until reads the clock once: a due that passes between the caller's check and the sleep sleeps nothing
    (time.sleep(due - time.monotonic()) raised "sleep length must be non-negative" and failed a load)."""
    slept = []
    ticks = iter([9.0, 10.5])  # the due (10.0) is ahead at the first read, behind at the second
    assert kc.wait_until(10.0, clock=lambda: next(ticks), sleep=slept.append) is True and slept == [
        1.0
    ]
    assert kc.wait_until(
        10.0, clock=lambda: next(ticks), sleep=slept.append
    ) is False and slept == [1.0]
    assert kc.wait_until(10.0, clock=lambda: 10.0, sleep=slept.append) is False  # due now: no sleep
    src = open(kc.__file__).read()
    assert "time.sleep(due - time.monotonic())" not in src and "if wait_until(due):" in src


def test_t8_the_bind_answer_carries_its_egress_schedule():
    """parse_bind reads eta_s / eta_bytes and gen_read_at (aligned with gen_reads); a misaligned schedule is refused."""
    gen = [[0, 2, "g", 0, 7, {str(FA): [5, 6]}]]
    reply = {
        "grant": 3,
        "hit": 2,
        "gen_reads": gen,
        "gen_read_at": [[0.1, 0.9]],
        "eta_s": 0.9,
        "eta_bytes": 4096,
    }
    got = kc.DirectoryLink.parse_bind(reply, kp.pack_u64([11, 12]), (FA, WIN), (2, 1))
    assert got.eta_s == 0.9 and got.eta_bytes == 4096 and got.gen_at == ((0.1, 0.9),)
    assert (
        len(got.gen) == 1
        and got.gen[0].pages == (5, 6)
        and (got.gen[0].start, got.gen[0].end) == (0.0, 0.0)
    )
    plain = kc.DirectoryLink.parse_bind(
        {"grant": 3, "hit": 2, "gen_reads": gen}, kp.pack_u64([11, 12]), (FA, WIN), (2, 1)
    )
    assert plain.eta_s is None and plain.eta_bytes == 0 and plain.gen_at == ()
    with pytest.raises(ValueError, match="gen_read_at"):
        kc.DirectoryLink.parse_bind(
            dict(reply, gen_read_at=[[0, 1], [1, 2]]), kp.pack_u64([11, 12]), (FA, WIN), (2, 1)
        )


def test_the_bind_answer_wait_carries_what_it_waits_for_and_an_older_one_still_parses():
    """A measurement : `wait` [first, wait_s, reason] -- landing_ctx | landing_gen | landing_host |
    sig | window (| egress) -- is kept as the answer's wait_reason (a bind that times out counts
    bind_wait_timeout_<reason> and names it in its why); an older directory's two-element wait reads as reason unknown,
    a ready answer as none."""
    base = {"grant": 3, "hit": 0}
    got = kc.DirectoryLink.parse_bind(
        dict(base, wait=[7, 0.25, "landing_gen"]), b"", (FA, WIN), (2, 1)
    )
    assert got.wait == (7, 0.25) and got.wait_reason == "landing_gen"
    old = kc.DirectoryLink.parse_bind(dict(base, wait=[7, 0.25]), b"", (FA, WIN), (2, 1))
    assert old.wait == (7, 0.25) and old.wait_reason == "unknown"
    ready = kc.DirectoryLink.parse_bind(base, b"", (FA, WIN), (2, 1))
    assert ready.wait is None and ready.wait_reason == ""


# ---------------------------------------------------------------------------------------------------------------
# T15 (invariant 2 by cost: CUT_BY_COST_ENV): a bind waits only while waiting is worth it; else a cut -- the
# request resumes below the block it could not use and computes the rest, once, never the whole request, never a loop.
# Built so the reverse run on older code makes the same world: tunables it lacks are left out, so it
# runs its own rule and fails on behaviour, not on a missing name.


def t15_tun(**kw):
    names = {f.name for f in dataclasses.fields(kc.CtxTunables)}
    return tun(**{k: v for k, v in kw.items() if k in names})


def t15_edit_binds(w, edit):
    """Every bind answer through `edit(answer, fields)` first: the directory side of the next sha, in this test."""
    request = w.client.request

    def wrapped(op, payload=b"", **kw):
        got = request(op, payload, **kw)
        if op == "bind":
            edit(got, kw)
        return got

    w.client.request = wrapped


def t15_no_eta(got, _fields):
    """The next sha's wait: [first, wait_s, reason, no_eta] -- a gen rank's landing, no ETA."""
    if got.get("wait"):
        got["wait"] = list(got["wait"][:2]) + ["landing_gen", True]


def t15_landing(w):
    """[0, 6) landed (turn 1), [6, 10) still landing on its generation rank (turn 2): a request of 12 blocks resumes at
    10 or, below the landing, at 6. Returns (hashes, turn 2's data, turn 2's urid)."""
    hashes = chain(12, 15)
    w.store(hashes, 6, seed=1)
    data = w.store(hashes, 10, seed=2, first=6, land=False)
    return hashes, data, 9002


def t15_bind(w, rid, hashes, end):
    w.pool.note_unit(rid, len(hashes), snapshot_blocks(len(hashes)), bind=False)
    win = snapshot_blocks(end)
    w.pool.bind(rid, 0, end, {WIN: win}, snapshot=win)
    w.pump()


def t15_load(w, rid, hashes, end):
    placed = [(FA, b, b) for b in range(end)] + [(WIN, b, b) for b in snapshot_blocks(end)]
    return w.pool.load(rid, [(g, hashes[b], i) for g, b, i in placed], w.load_copier)


def t15_run_again(w, rid, urid):
    """The restart (`release(keep=True)`, as the executor frees a failed load) and its fresh lookup at the gate: the
    answer and the max_end its lookup carried."""
    assert w.pool.release(rid, "restart", keep=True)
    w.pump()
    w.pool.lookup_ahead(rid, urid, ())
    assert wait_for(lambda: w.pool.answer(rid) is not None, pump=w.pump)
    return w.pool.answer(rid), [f for f in w.sent("lookup") if f["rid"] == str(urid)][-1]["max_end"]


def test_t15a_a_no_eta_wait_on_a_deep_cut_misses_at_once_and_binds_again_below_it():
    """A wait without an ETA (no_eta true) whose cut is deep -- recomputing [6, 10) costs less than one re-ask -- is a
    miss at once: no wait, bind_nonEta_miss (by reason), the load fails "bind miss"; its restart's lookup carries
    max_end 6, so the directory's answer ends at the cut (resume = ready = 6, nothing to wait for) and the bind there
    loads [0, 6) and its window: one restart, the rest computed, nothing loaded twice."""
    w = World(
        tunables=t15_tun(
            cut_by_cost=True,
            noneta_wait_s=2.0,
            recompute_s_per_token=1e-6,
            bind_wait_s=0.05,
            retry_s=0.005,
        ),
        timeline=True,
    )
    try:
        hashes, _data, _urid = t15_landing(w)
        t15_edit_binds(w, t15_no_eta)
        w.pool.lookup_ahead(50, 550, hashes, 11)
        w.pump()
        assert (w.pool.answer(50).resume, w.pool.answer(50).ready) == (10, 6)
        t15_bind(w, 50, hashes, 10)
        assert wait_for(lambda: w.pool._state(50).bind_answer is not None, pump=w.pump)
        result = t15_load(w, 50, hashes, 10)
        assert (
            not result.ok
            and result.reoffer
            and "bind miss: block 6 has no ETA (landing_gen)" in result.reason
        )
        assert w.pool.counts["bind_waits"] == 0 and w.pool.counts.get("bind_nonEta_wait", 0) == 0
        assert (
            w.pool.counts.get("bind_nonEta_miss") == 1
            and w.pool.counts.get("bind_nonEta_miss_landing_gen") == 1
        )
        answer, max_end = t15_run_again(w, 50, 550)
        assert max_end == 6 and (answer.resume, answer.ready, answer.wait_s) == (6, 6, 0.0)
        assert (
            w.reads_held() == 0
        )  # the missed bind's grant went back with its load_done: nothing pinned by a miss
        t15_bind(w, 50, hashes, 6)
        result = t15_load(w, 50, hashes, 6)
        assert (
            result.ok
            and result.pages == 6 + len(snapshot_blocks(6))
            and w.pool.counts["bind_waits"] == 0
        )
        # Until the outbox runs, the directory still counts this load's reads (its load_done is queued, as every
        # load's): the grants holding reads are exactly this bind's -- nothing of the missed bind -- and none after.
        held = {gid: len(g.reads) for gid, g in w.d.grants.items() if g.reads}
        assert set(held) <= set(w.pool._state(50).grants) and sum(held.values()) == w.reads_held()
        w.pump()
        assert w.reads_held() == 0
        assert [f["grant"] for f in w.sent("load_done") if f["rid"] == "550"][
            -len(w.pool._state(50).grants) :
        ] == list(w.pool._state(50).grants)
        assert w.pool.counts.get("cut_restarts") == 1 and w.pool.counts.get("cut_held") == 1
        assert w.pool._state(50).tl.cuts == [[6, "landing_gen"]]
    finally:
        w.close()


@pytest.mark.parametrize("lands", [False, True])
def test_t15b_a_shallow_cut_without_an_eta_waits_up_to_its_cap_then_misses(lands):
    """A shallow cut (recomputing [6, 10) costs more than NONETA_WAIT_S) waits for the state without an ETA, at most
    noneta_wait_s (bind_nonEta_wait, once): the segment landing within it loads all of [0, 10); else a miss once the
    cap ran out, the restart's lookups held at 6."""
    w = World(
        tunables=t15_tun(
            cut_by_cost=True,
            noneta_wait_s=0.2,
            recompute_s_per_token=1.0,
            bind_wait_s=0.05,
            retry_s=0.005,
        )
    )
    try:
        hashes, data, urid = t15_landing(w)
        t15_edit_binds(w, t15_no_eta)
        w.pool.lookup_ahead(51, 551, hashes, 11)
        w.pump()
        started = time.monotonic()
        t15_bind(w, 51, hashes, 10)
        assert w.pool._state(51).bind_answer is None and w.pool.counts["bind_waits"] == 1  # waiting
        if lands:
            w.gen.land(str(urid), {b: data[(FA, b)] for b in range(6, 10)})
        assert wait_for(lambda: w.pool._state(51).bind_answer is not None, pump=w.pump)
        result = t15_load(w, 51, hashes, 10)
        if lands:  # (the old code waits and loads too: this one tells the rule apart by its counters alone)
            assert (
                result.ok
                and result.pages == 10 + len(snapshot_blocks(10))
                and w.pool._state(51).max_end == 11
            )
            assert w.pool.counts.get("bind_nonEta_miss", 0) == 0
        else:  # behaviour first (the reverse run fails here), the counters last
            assert (
                time.monotonic() - started >= 0.2
                and not result.ok
                and "bind miss: block 6" in result.reason
            )
            _answer, max_end = t15_run_again(w, 51, 551)
            assert (
                max_end == 6
                and getattr(w.pool._state(51), "cut_restarts", 0) == 1
                and w.reads_held() == 0
            )
            assert w.pool.counts.get("bind_nonEta_miss") == 1
        assert w.pool.counts.get("bind_nonEta_wait") == 1
    finally:
        w.close()


def test_t15c_the_egress_schedules_give_up_holds_the_restart_below_the_waited_block():
    """1' alone (the egress schedule on, the cost rule off): a waited segment whose ETA (100 s) is past the recompute of
    [6, 10) is given up at once -- and its restart's lookups resume at most at 6 (egress_gave_up, cut_held), so the same
    answer does not come back: before this fix the restart's lookup offered 10 again, bind, give up,
    restart, until the egress cleared."""
    w = World(tunables=t15_tun(egress_schedule=True, bind_wait_s=0.05, retry_s=0.005))
    try:
        hashes, _data, _urid = t15_landing(w)

        def eta(got, _fields):
            if got.get("wait"):
                got["eta_s"] = 100.0

        t15_edit_binds(w, eta)
        w.pool.lookup_ahead(52, 552, hashes, 11)
        w.pump()
        t15_bind(w, 52, hashes, 10)
        assert wait_for(lambda: w.pool._state(52).bind_answer is not None, pump=w.pump)
        result = t15_load(w, 52, hashes, 10)
        assert (
            not result.ok and "wait_timeout" in result.reason and w.pool.counts["bind_waits"] == 0
        )
        answer, max_end = t15_run_again(w, 52, 552)
        assert (
            max_end == 6 and answer.resume == 6 and w.reads_held() == 0
        )  # behaviour first: the loop is gone
        assert w.pool.counts.get("egress_gave_up") == 1 and w.pool.counts.get("cut_held") == 1
    finally:
        w.close()


def test_t15d_short_grants_are_cuts_held_after_cut_restart_max():
    """A directory that keeps granting short (end 5 for 6) costs a fresh lookup per restart -- its current word -- but
    no more than CUT_RESTART_MAX of them: the next restart's lookups resume at most at the granted end (cut_held)."""
    restart_max = getattr(kc, "CUT_RESTART_MAX", 2)
    w = World(tunables=t15_tun(cut_by_cost=True, retry_s=0.005))
    try:
        hashes = chain(12, 16)
        w.store(hashes, 6, seed=3)

        def short(got, fields):
            if not got.get("wait") and int(got.get("hit") or 0) == int(fields.get("hit") or 0) == 6:
                got["hit"] = 5

        t15_edit_binds(w, short)
        w.pool.lookup_ahead(53, 553, hashes, 11)
        w.pump()
        ends = []
        for _ in range(restart_max + 1):
            assert w.pool.answer(53).resume == 6
            t15_bind(w, 53, hashes, 6)
            result = t15_load(w, 53, hashes, 6)
            assert not result.ok and "short" in result.reason
            _answer, max_end = t15_run_again(w, 53, 553)
            assert w.reads_held() == 0  # each short grant went back
            ends.append(max_end)
        assert ends == [11] * restart_max + [5] and w.pool.counts.get("cut_held") == 1
        assert w.pool.answer(53).resume <= 5
    finally:
        w.close()


def test_t15e_the_lookup_resumes_by_the_same_rule_as_the_bind():
    """resume_wait_budget (the scheduler's pool_resume budget): the cost rule off -- the fixed budget; on -- a resume
    past ready without an ETA is taken only when its recompute is worth the wait (deep: ready), one with an ETA
    (no_eta false) by the ETA's rule; so a lookup never resumes where its bind would give the wait up."""

    def budget(w, answer):
        pool = w.pool
        return getattr(pool, "resume_wait_budget", lambda a: pool.tun.bind_wait_s)(answer)

    def ans(**kw):
        names = {f.name for f in dataclasses.fields(kc.LookupAnswer)}
        return kc.LookupAnswer(
            **{
                k: v
                for k, v in dict(fa_blocks=10, resume=10, ready=6, wait_s=0.5, **kw).items()
                if k in names
            }
        )

    for cfg, no_eta, want in [
        (dict(), None, 10),  # off: the fixed 2 s budget, a 0.5 s wait taken
        (dict(cut_by_cost=True, recompute_s_per_token=1e-6), None, 6),  # deep, no ETA said: ready
        (dict(cut_by_cost=True, recompute_s_per_token=1e-6), True, 6),
        (
            dict(cut_by_cost=True, recompute_s_per_token=1.0),
            True,
            10,
        ),  # shallow: worth up to 2 s, 0.5 s taken
        (
            dict(cut_by_cost=True, recompute_s_per_token=1e-6),
            False,
            6,
        ),  # an ETA past a cheap recompute: ready
        (
            dict(cut_by_cost=True, recompute_s_per_token=1.0),
            False,
            10,
        ),  # an ETA below the recompute: waited for
    ]:
        w = World(tunables=t15_tun(retry_s=0.005, **cfg))
        try:
            a = ans(wait_no_eta=no_eta)
            got = kc.pool_resume(a, 11, rewind_blocks=0, wait_budget_s=budget(w, a))[0]
            assert got == want, (cfg, no_eta, got)
        finally:
            w.close()


def test_t15_the_wait_carries_no_eta_and_an_older_one_reads_as_not_said():
    """parse_bind / parse_lookup: `wait`'s fourth element no_eta and the lookup's no_eta; absent: None (not said)."""
    base = {"grant": 3, "hit": 0}
    got = kc.DirectoryLink.parse_bind(
        dict(base, wait=[7, 0.25, "landing_gen", True]), b"", (FA, WIN), (2, 1)
    )
    assert got.wait == (7, 0.25) and got.wait_reason == "landing_gen" and got.wait_no_eta is True
    assert (
        kc.DirectoryLink.parse_bind(
            dict(base, wait=[7, 0.25, "egress", False]), b"", (FA, WIN), (2, 1)
        ).wait_no_eta
        is False
    )
    assert (
        kc.DirectoryLink.parse_bind(
            dict(base, wait=[7, 0.25, "sig"]), b"", (FA, WIN), (2, 1)
        ).wait_no_eta
        is None
    )
    look = kc.DirectoryLink.parse_lookup(
        {"fa": 10, "resume": 10, "ready": 6, "wait_s": 0.5, "no_eta": True}, 0.0
    )
    assert look.wait_no_eta is True
    assert (
        kc.DirectoryLink.parse_lookup({"fa": 10, "resume": 10, "ready": 6}, 0.0).wait_no_eta is None
    )


def test_t15_the_no_eta_wait_limit_is_the_lesser_of_its_cap_and_the_recompute():
    """bind_wait_limit without an ETA under the cost rule: min(noneta_wait_s, weighted recompute), none below one
    re-ask; the weight scales every rule's recompute (k: the context capacity a recompute takes from the others)."""
    on = kc.CtxTunables(
        cut_by_cost=True, noneta_wait_s=2.0, recompute_s_per_token=1e-3, retry_s=0.02
    )
    tpb = 32
    assert kc.bind_wait_limit(on, 0.0, None, 1000, tpb) == 2.0  # 32 s of recompute: the cap
    assert kc.bind_wait_limit(on, 0.0, None, 10, tpb) == pytest.approx(
        0.32
    )  # 0.32 s of recompute: that long
    assert kc.bind_wait_limit(on, 0.0, None, 0, tpb) == 0.0  # nothing to recompute: a miss at once
    heavy = dataclasses.replace(on, recompute_weight=10.0)
    assert kc.bind_wait_limit(heavy, 0.0, None, 10, tpb) == 2.0  # weighted: 3.2 s, the cap
    eta_on = dataclasses.replace(on, recompute_weight=1.0)
    assert kc.bind_wait_limit(eta_on, 0.0, 5.0, 1000, tpb) == pytest.approx(
        5.5
    )  # an ETA below 32 s: 5 + 0.5
    assert kc.bind_wait_limit(eta_on, 0.3, 5.0, 10, tpb) == pytest.approx(
        0.3
    )  # ETA past 0.32 s: give up now
    assert kc.bind_wait_limit(
        dataclasses.replace(eta_on, recompute_weight=100.0), 0.3, 5.0, 10, tpb
    ) == pytest.approx(5.8)  # weighted 32 s: waited 0.3 + 5 + 0.5


# ---------------------------------------------------------------------------------------------------------------
# T17: the signature cross (KVCM rebase) leaves the hand-off's `used`; lost windows asked again and named


def test_t18_rebind_delay_is_the_eta_with_the_switch_and_wait_s_without():
    """REBIND_AT_ETA_ENV (with the egress schedule): a waiting bind asks again at the waited state's ETA, at least
    retry_s, at most the budget left; without an ETA, or off, or without the schedule, after the answer's wait_s."""
    delay = getattr(kc, "rebind_delay", None) or (
        lambda t, wait_s, _eta, left: max(t.retry_s, min(wait_s, left))
    )
    on = t15_tun(egress_schedule=True, rebind_at_eta=True, retry_s=0.02)
    assert delay(on, 0.02, 1.5, 10.0) == 1.5
    assert delay(on, 0.02, 1.5, 0.4) == 0.4  # the budget left caps it
    assert delay(on, 0.02, 0.001, 10.0) == 0.02  # the floor
    assert delay(on, 0.3, None, 10.0) == 0.3  # no ETA: the answer's wait_s
    for off in (
        t15_tun(egress_schedule=True, retry_s=0.02),
        t15_tun(rebind_at_eta=True, retry_s=0.02),
    ):
        assert delay(off, 0.02, 1.5, 10.0) == 0.02  # today's cadence
    assert (
        getattr(kc, "REBIND_AT_ETA_ENV", "TRTLLM_KV_POOL_EGRESS_REBIND_AT_ETA")
        == "TRTLLM_KV_POOL_EGRESS_REBIND_AT_ETA"
    )


@pytest.mark.parametrize("cut_by_cost", [False, True])
@pytest.mark.parametrize("shape", ["pure_wait", "partial_grant"])
def test_t18_a_waiting_bind_asks_again_at_the_eta(shape, cut_by_cost):
    """1' bind pacing, both shapes of the directory's wait answer -- [0, 6) granted, block 6 still landing:
      - a pure wait, eta_s == wait_s == 1.0 s (counting down): asked again once, at about 1.0 s;
      - a partial grant, wait_s 0.2 s (block 6's ETA) and eta_s 1.5 s (the granted gen reads' done_s): asked again at
        about 1.5 s, not at 0.2 s -- the segment lands by 0.1 s, so the reverse run (older code: no switch, t15_tun
        leaves it out) binds at 0.2 s and fails on when the answer came, not on a name.
    Either way at most one re-bind more than the first, and all of [0, 10) loads."""
    wait_at, eta_at = (1.0, 1.0) if shape == "pure_wait" else (0.2, 1.5)
    w = World(
        tunables=t15_tun(
            egress_schedule=True,
            rebind_at_eta=True,
            cut_by_cost=cut_by_cost,
            recompute_s_per_token=1.0,
            bind_wait_s=0.05,
            retry_s=0.02,
        )
    )
    try:
        hashes, data, urid = t15_landing(w)
        first_wait = []

        def eta(got, _fields):
            if got.get("wait"):
                now = time.monotonic()
                if not first_wait:
                    first_wait.append(now)
                left = first_wait[0] - now
                wait = list(got["wait"])
                wait[1] = max(0.0, left + wait_at)
                if cut_by_cost:  # the next sha's wait says it has an ETA (no_eta false)
                    wait = wait[:2] + [wait[2] if len(wait) > 2 else "landing_gen", False]
                got["wait"] = wait
                got["eta_s"] = max(wait[1], left + eta_at)

        t15_edit_binds(w, eta)
        w.pool.lookup_ahead(54, 554, hashes, 11)
        w.pump()
        t15_bind(w, 54, hashes, 10)
        assert w.pool._state(54).bind_answer is None and first_wait  # waiting, with an ETA
        land_at = wait_at - 0.1
        landed, deadline = False, time.monotonic() + 10.0
        while w.pool._state(54).bind_answer is None and time.monotonic() < deadline:
            if not landed and time.monotonic() >= first_wait[0] + land_at:
                w.gen.land(str(urid), {b: data[(FA, b)] for b in range(6, 10)})
                landed = True
            w.pump()
            time.sleep(0.002)
        answered_after = time.monotonic() - first_wait[0]
        result = t15_load(w, 54, hashes, 10)
        assert result.ok and result.pages == 10 + len(snapshot_blocks(10))
        assert answered_after >= eta_at - 0.05, f"answered after {answered_after:.3f} s"
        binds = [f for f in w.sent("bind") if str(f.get("rid")) == "554"]
        assert len(binds) <= 3, (
            f"{len(binds)} binds for one wait"
        )  # the first, one at the ETA (one more on a race)
        assert w.pool.counts.get("bind_rebind_at_eta", 0) >= 1
    finally:
        w.close()


# ---- T19 (EARLY_LOOKUP_ENV): a queued request's lookup ahead of its binding, checked at its gate ----
# Built so the reverse run (the code before the switch) fails on behaviour: without `early_lookup` the early state is a
# plain lookup_ahead, whose answer the gate takes as it is.


def t19_early(w, rid, urid, hashes, max_end):
    early = getattr(w.pool, "early_lookup", None)
    if early is not None:
        early(rid, urid, hashes, max_end)
    else:
        w.pool.lookup_ahead(rid, urid, hashes, max_end)


def t19_lookups(w, urid):
    return [f for f in w.sent("lookup") if f["rid"] == str(urid)]


def test_t19_an_early_answer_is_used_at_the_gate_without_a_second_lookup_or_a_wait():
    w = World(tunables=tun(admit_wait_s=0.5))
    try:
        hashes = chain(14, 1)
        w.store(hashes, 10)
        t19_early(w, 61, 561, hashes, 13)
        w.pump()
        assert w.pool.answer(61) is not None and (
            w.pool.answer(61).resume,
            w.pool.answer(61).ready,
        ) == (10, 10)
        started = time.monotonic()
        assert w.pool.pending([(61, 561, lambda: (hashes, 13))]) == set()
        assert time.monotonic() - started < 0.25  # no gate wait: the answer was in
        assert len(t19_lookups(w, 561)) == 1
        assert (
            w.pool.counts.get("early_lookups") == 1 and w.pool.counts.get("early_answer_used") == 1
        )
    finally:
        w.close()


def test_t19_a_queue_item_that_hashed_to_another_chain_is_asked_again_from_its_own():
    """The early lookup asked for another chain than the bound request's (a scope the queue item did not tell alike):
    the gate drops it (early_hash_mismatch) and asks from the request's own chain -- never offering the other chain's
    answer."""
    w = World(tunables=tun(admit_wait_s=0.5))
    try:
        hashes = chain(14, 1)
        w.store(hashes, 10)
        t19_early(w, 62, 562, chain(14, 77), 13)  # nothing stored under it: resume 0
        w.pump()
        assert w.pool.answer(62).resume == 0
        w.pool.pending([(62, 562, lambda: (hashes, 13))])
        w.pump()
        assert (
            w.pool.answer(62) is not None and w.pool.answer(62).resume == 10
        )  # behaviour first: its own answer
        assert len(t19_lookups(w, 562)) == 2
        assert w.pool.counts.get("early_hash_mismatch") == 1 and not w.pool.counts.get(
            "early_answer_used"
        )
    finally:
        w.close()


def test_t19_an_answer_still_outstanding_at_the_gate_is_waited_for_and_counted_once_asked():
    w = World(tunables=tun(admit_wait_s=0.0))
    try:
        hashes = chain(14, 1)
        w.store(hashes, 10)
        t19_early(w, 63, 563, hashes, 13)  # not pumped: no answer yet
        assert w.pool.pending([(63, 563, lambda: (hashes, 13))]) == {63}
        w.pump()
        assert (
            len(t19_lookups(w, 563)) == 1 and w.pool.answer(63).resume == 10
        )  # one lookup, not two
        assert w.pool.counts.get("gate_hold_outstanding_unanswered") == 1
    finally:
        w.close()


def test_t19_a_request_bound_elsewhere_drops_its_early_state_and_a_checked_one_stays():
    w = World()
    try:
        hashes = chain(14, 1)
        assert w.pool.early_lookup(64, 564, hashes, 13) and not w.pool.early_lookup(
            64, 564, hashes, 13
        )
        assert w.pool.drop_early(64) and w.pool._state(64) is None
        assert w.pool.counts.get("early_dropped_misbound") == 1
        w.pool.early_lookup(65, 565, hashes, 13)
        w.pump()
        w.pool.pending([(65, 565, lambda: (hashes, 13))])
        assert (
            not w.pool.drop_early(65) and w.pool._state(65) is not None
        )  # bound here: checked, kept
        w.pool.note_early_misbound(2)
        w.pool.note_early_skipped()
        assert (
            w.pool.counts.get("gate_hold_outstanding_misbound") == 2
            and w.pool.counts.get("early_skipped") == 1
        )
    finally:
        w.close()


def test_t19_the_switch_parses():
    on = getattr(kc, "early_lookup_on", lambda environ: False)
    assert not on({}) and on({"TRTLLM_KV_POOL_EARLY_LOOKUP": "1"})
    with pytest.raises(ValueError):
        on({"TRTLLM_KV_POOL_EARLY_LOOKUP": "yes"})


@pytest.mark.parametrize("switch", [False, True])
def test_t17_rebased_blocks_leave_the_handoffs_used_and_are_named(switch):
    """A second turn loads [0, 6); a commit then rebases blocks 2 and 3 onto other pages of the rank's own tree
    (note_rebased, from the connector's page views). With REBASED_HANDOFF they leave `used` and the hand-off names
    them in `rebased`; counted loaded_but_rebased either way; off, the hand-off is as before."""
    w = World(tunables=tun(rebased_handoff=switch))
    try:
        hashes = chain(10, 41)
        w.store(hashes, 6)
        result, _placed = second_turn(w, 41, hashes, 6, urid=541)
        assert result.ok
        w.pool.note_rebased(41, [2, 3])
        assert w.pool.handoff(41, [("g", 0, 541)])
        w.pump()
        (h,) = [f for f in w.sent("handoff") if f["rid"] == "541"]
        if switch:
            assert h["used"] == [[0, 2], [4, 2]] and h["rebased"] == [[2, 2]]
        else:
            assert h["used"] == [[0, 6]] and "rebased" not in h
        assert w.pool.counts["loaded_but_rebased"] == 2 and w.pool.counts["saved_but_rebased"] == 0
        w.pool.note_rebased(41, [5])  # after the hand-off: only counted
        assert w.pool.counts["rebased_after_handoff"] == 1
    finally:
        w.close()


@pytest.mark.parametrize("switch", [0, 2])
def test_t17_a_window_not_whole_at_the_handoff_is_counted_by_cause_and_named(switch):
    """A window snapshot one page short at the hand-off is given up (win_given_up_not_whole) and, with WIN_REASK,
    named in the hand-off (win_abandoned: not_whole) so the directory registers no end it cannot resume."""
    w = World(tunables=tun(win_reask=switch))
    try:
        hashes = chain(8, 42)
        w.pool.lookup_ahead(42, 1042, hashes, 7)
        w.pump()
        w.pool.note_unit(42, 8, snapshot_blocks(8))
        w.pump()
        save_pass(w, 42, hashes, range(8), seed=15)
        save_pass(
            w, 42, hashes, snapshot_blocks(8)[:3], seed=16, group=WIN, base=32
        )  # one window page missing
        w.pool.complete_saves()
        assert w.pool.handoff(42, [("g", 0, 1042)])
        w.pump()
        (h,) = [f for f in w.sent("handoff") if f["rid"] == "1042"]
        assert (
            w.pool.counts.get("win_given_up_not_whole") == 1
            and w.pool.counts.get("win_abandoned_not_whole") == 1
        )
        assert h.get("win_abandoned") == ("not_whole" if switch else None)
        assert w.unit(hashes, 8) is None
    finally:
        w.close()


def test_t17_a_first_bind_without_a_window_target_is_asked_again_and_gets_it():
    """WIN_REASK: the first answer of a write bind carries no window target (taken out here: the directory had no
    room then) -- a write-only bind asks again after retry_max_s and the target comes (win_reasks, win_reask_got);
    its window is saved whole and the new end registered."""
    w = World(tunables=tun(win_reask=2, retry_max_s=0.01, retry_s=0.005))
    try:
        request = w.client.request
        stripped = []

        def first_without_write(op, payload=b"", **kw):
            got = request(op, payload, **kw)
            if op == "bind" and not stripped and got.get("write"):
                stripped.append(got.pop("write"))
            return got

        w.client.request = first_without_write
        hashes = chain(8, 43)
        w.pool.lookup_ahead(43, 1043, hashes, 7)
        w.pump()
        w.pool.note_unit(43, 8, snapshot_blocks(8))
        w.pump()
        assert stripped and w.pool._state(43).write is None and w.pool.counts.get("win_reasks") == 1
        assert wait_for(lambda: w.pool._state(43).write is not None, pump=w.pump)
        assert w.pool.counts.get("win_reask_got") == 1
        rebinds = [f for f in w.sent("bind") if f["rid"] == "1043"]
        assert len(rebinds) == 2 and (rebinds[1]["hit"], rebinds[1]["from"]) == (0, 0)
        save_pass(w, 43, hashes, range(8), seed=17)
        save_pass(w, 43, hashes, snapshot_blocks(8), seed=18, group=WIN, base=32)
        w.pool.complete_saves()
        w.pump()
        assert w.pool.handoff(43, [("g", 0, 1043)])
        w.pump()
        (h,) = [f for f in w.sent("handoff") if f["rid"] == "1043"]
        assert "win_abandoned" not in h and not w.pool.counts.get("win_abandoned_no_target")
    finally:
        w.close()


def test_t17_with_both_switches_off_the_handoff_is_what_it_was():
    """REBASED_HANDOFF and WIN_REASK off: a hand-off's fields are what they were before the two -- only
    the keys the hand-off had then, and the same values whether or not the connector told rebased blocks (its window,
    not saved here, given up either way)."""

    def run(rebase):
        w = World(tunables=tun())
        try:
            hashes = chain(10, 44)
            w.store(hashes, 6)
            result, _placed = second_turn(w, 44, hashes, 6, urid=544)
            assert result.ok
            note = getattr(w.pool, "note_rebased", None)
            if rebase and note is not None:
                note(44, [2, 3])
            assert w.pool.handoff(44, [("g", 0, 544)], max_new=16)
            w.pump()
            (h,) = [f for f in w.sent("handoff") if f["rid"] == "544"]
            return h
        finally:
            w.close()

    plain, told = run(False), run(True)
    assert plain == told
    assert set(plain) <= {
        "rid",
        "gen",
        "blocks",
        "loaded",
        "signed_from",
        "used",
        "local",
        "max_new",
        "short_tail",
    }
    assert plain["used"] == [[0, 6]] and plain["max_new"] == 16
