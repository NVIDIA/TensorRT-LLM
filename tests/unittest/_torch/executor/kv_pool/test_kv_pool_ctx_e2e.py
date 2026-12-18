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
"""The context side end to end on CPU, every process role in this one process and nothing of the pool stood in for
but the GPU: the real directory behind its real TCP server, the context rank's CtxPool on its own threads with its
one directory connection (client.py, DirectoryLink.connect: one hello with the layout) and its mover link (MoverLink
over the mover's UNIX socket), a real Mover and MoverServer per machine connected to the directory with mover.py's
`_directory_link` (its hello carries the arena export with this rank's carve-out, and the fingerprint), anonymous
arenas, copy streams that run their copies only when an event after them is waited for, and a generation rank
played by hand over a client of its own (it pre-copies the context rank's bytes into whatever grains the directory
plans; the movers check them). Covered: a first turn (lookup, its window's write target, saves signed, the
hand-off with max_new), its landing, a second turn that loads it from both machines and reads it back -- the pages
byte for byte the first turn's -- and hands off its own new end; a host page one bit off, caught by the read-back,
voids the unit; a directory that does not answer the lookups is never "no hit"."""

__extra_import_path__ = ["."]

import ctypes
import os
import threading
import time

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import (  # noqa: E402  (after the xxhash importorskip)
    FA,
    SB,
    SEG,
    WIN,
    Device,
    chain,
    fake_cumem_export,
    mover_config,
    page_data,
    request_transfers,
    small_layout,
    snapshot_blocks,
    write_runs,
)
from dataplane_fakes import StreamOrderedCopies, load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import client as kcl  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import directory as kd  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import protocol as kp  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402

SEGMENTS = 6


def wait_for(cond, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.005)
    return False


class Recorder:
    """Every message the directory takes, (peer, op, fields), and the ops it does not answer while `mute` has them
    (their callers time out: "unknown")."""

    def __init__(self, directory: kd.Directory):
        self.directory = directory
        self.handle = directory.handle
        self.got = []
        self.mute = set()
        self.lock = threading.Lock()
        directory.handle = self

    def __call__(self, msg, payload=b""):
        with self.lock:
            self.got.append(
                (
                    msg.get("peer"),
                    msg.get("op"),
                    {k: v for k, v in msg.items() if k not in ("op", "seq")},
                )
            )
        if msg.get("op") in self.mute:
            return []
        return self.handle(msg, payload)

    def ops(self, op, peer=None):
        with self.lock:
            return [f for p, o, f in self.got if o == op and (peer is None or p == peer)]


class Stack:
    """The pool's processes for one context rank (machine m0) and one generation rank (machine m1)."""

    def __init__(self, tmp):
        self.layout = small_layout()
        self.fp = self.layout.fingerprint()
        self.doc = km.layout_doc(self.layout)
        self.d = kd.Directory(
            self.fp,
            debug=True,
            segment_blocks=SB,
            task_pages=8,
            plan_eta_s=0.05,
            gen_eta_s=0.05,
            win_eta_s=0.05,
        )
        self.recorder = Recorder(self.d)
        self.address = os.path.join(tmp, "directory.addr")
        self.server = kd.DirectoryServer(
            self.d, "127.0.0.1", 0, self.address, tick_s=0.02, stats_s=3600, log=lambda line: None
        )
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()
        self.m0 = ka.AnonArena.create("m0", {0: SEGMENTS * SEG}, segment_bytes=SEG, lock=False)
        self.m1 = ka.AnonArena.create("m1", {0: SEGMENTS * SEG}, segment_bytes=SEG, lock=False)
        exports = {
            "m0": km.hello_export(self.m0, mover_config(ring_grains=16, check_grains=16)),
            "m1": fake_cumem_export("m1", SEGMENTS, role="gen"),
        }
        self.movers, self.servers = {}, {}
        for arena in (self.m0, self.m1):
            machine = arena.machine
            mover = km.Mover(arena, self.layout, threads=1)
            box = []
            link = km._directory_link(
                self.address,
                machine,
                lambda msg, payload, b=box: b[0].on_directory(msg, payload),
                export=exports[machine],
                fingerprint=mover.fingerprint,
            )
            box.append(
                km.MoverServer(mover, os.path.join(tmp, f"mover-{machine}.sock"), directory=link)
            )
            self.movers[machine], self.servers[machine] = mover, box[0]
        # the context rank
        self.mover_link = km.MoverLink(
            os.path.join(tmp, "mover-m0.sock"), fingerprint=self.fp, rank=0, role="ctx"
        )
        self.directory = kc.DirectoryLink.connect(
            self.address,
            machine="m0",
            timeout_s=0.2,
            fingerprint=self.fp,
            layout=self.doc,
            numa=kc.slot_numa(self.mover_link.export, 0, 1),
            rank=0,
            name="ctx:m0:0",
        )
        ring, check = kc.rank_areas(self.directory.exports["m0"], 0)
        self.arenas = kr.RemoteArenas(
            "m0", device=None, importer=lambda export: self.m1, start=False
        )
        self.arenas.set_local(self.m0)
        self.device = Device(64)
        self.load_stream, self.save_stream = StreamOrderedCopies(), StreamOrderedCopies()
        self.limits = kc.ReaderLimits("m0")
        self.load_copier = kr.BatchCopier(
            1, engine=self.load_stream, events=self.load_stream, limits=self.limits
        )
        self.save_copier = kr.BatchCopier(2, engine=self.save_stream, events=self.save_stream)
        self.pool = kc.CtxPool(
            directory=self.directory,
            mover=self.mover_link,
            layout=self.layout,
            machine="m0",
            rank=0,
            local_arena=self.m0,
            arenas=self.arenas,
            device_regions=self.device.regions,
            load_copiers=[self.load_copier],
            save_copier=self.save_copier,
            ring=ring,
            check=check,
            limits=self.limits,
            tunables=kc.CtxTunables(
                admit_wait_s=1.0,
                request_timeout_s=0.2,
                write_wait_s=1.0,
                retry_s=0.01,
                retry_max_s=0.05,
                check_region_bytes=8 * kp.GRAIN_BYTES,
            ),
        )
        self.arenas.import_pending()
        # the generation rank
        self.landed = []
        self.gen = kcl.connect(
            self.address,
            "gen",
            "m1",
            lambda msg, payload: self.landed.extend(msg.get("tasks") or [])
            if msg.get("op") == "landed"
            else None,
            fingerprint=self.fp,
            layout=self.doc,
            instance="g",
            rank=0,
            numa=0,
            name="gen:g:0",
        )

    def arena(self, machine):
        return {"m0": self.m0, "m1": self.m1}[machine]

    # ---- a turn of the context rank ----

    def prefill(self, rid, urid, hashes, data, *, resume=0, max_new):
        """One context-only request: the gate's lookup, a load of end unit `resume` (if any), the prompt's new FA
        blocks in passes of 4 and its window snapshot in the last, the hand-off. `data`: {(group, block): bytes} it
        computes, in device pages 20 + block (the loaded pages go to `block`). Returns the load's result."""
        n = len(hashes)
        assert self.pool.pending([(rid, urid, lambda: (hashes, n - 1))]) == set()
        result = None
        if resume:
            self.pool.note_unit(rid, n, snapshot_blocks(n), bind=False)
            win = snapshot_blocks(resume)
            self.pool.bind(rid, 0, resume, {WIN: win}, snapshot=win)
            placed = [(FA, b, b) for b in range(resume)] + [(WIN, b, b) for b in win]
            result = self.pool.load(
                rid, [(g, hashes[b], i) for g, b, i in placed], self.load_copier
            )
            result = (result, placed)
        else:
            self.pool.note_unit(rid, n, snapshot_blocks(n))
        for (group, b), raw in data.items():
            self.device.write(group, 20 + b, raw)
        new = sorted(b for g, b in data if g == FA)
        for lo in range(0, len(new), 4):
            pages = [(hashes[b], FA, 20 + b) for b in new[lo : lo + 4]]
            if lo + 4 >= len(new):
                pages += [(hashes[b], WIN, 20 + b) for b in snapshot_blocks(n)]
            self.pool.snapshot([request_transfers(rid, pages)])
        return result

    def hand_off(self, rid, urid, max_new):
        assert self.pool.handoff(rid, [("g", 0, urid)], max_new=max_new)
        assert wait_for(
            lambda: self.recorder.ops("handoff")
            and self.recorder.ops("handoff")[-1]["rid"] == str(urid)
        )

    # ---- the generation rank ----

    def land(self, urid, blocks):
        """Pre-copy what the directory plans for request `urid` from `blocks` ({block: bytes}); every page is checked
        by the mover of the machine it lands on. Returns the pages landed."""
        rid, gen = str(urid), ["g", 0, str(urid)]
        pages = 0
        for _ in range(64):
            plan = self.gen.request("precopy_plan", rid=rid, gen=gen, timeout=5.0)
            if plan["status"] == "wait":
                time.sleep(float(plan.get("wait_s") or 0.01))
                continue
            if plan["status"] != "ok" or not plan["tasks"]:
                break
            for tid, _version, first, count, machine, _numa, runs in plan["tasks"]:
                for k, page in enumerate(kp.split_pages(runs, count, 1)):
                    write_runs(
                        self.arena(machine),
                        [kp.Grains(machine, *r) for r in page],
                        blocks[first + k],
                    )
                    pages += 1
                self.gen.send("copied", rid=rid, tasks=[tid])
            assert wait_for(lambda: sum(int(t[2]) for t in self.landed if t[3]) >= pages), (
                self.landed
            )
        assert self.gen.request("gen_end", rid=rid, gen=gen)["status"] == "ok"
        return pages

    def lookup(self, rid, urid, hashes):
        assert self.pool.pending([(rid, urid, lambda: (hashes, len(hashes) - 1))]) == set()
        return self.pool.answer(rid)

    def close(self):
        self.pool.close()
        for x in (self.gen, self.directory._link, self.mover_link):
            x.close()
        for server in self.servers.values():
            server.close()
        for mover in self.movers.values():
            mover.close()
        self.server.stop()
        self.server_thread.join(5)
        assert not self.server_thread.is_alive()
        self.arenas.close()
        self.m0.close()
        self.m1.close()


@pytest.fixture
def stack(tmp_path_factory):
    s = Stack(str(tmp_path_factory.mktemp("e2e")))
    yield s
    s.close()


def first_turn(s, hashes, seed=1):
    """Request 1 (disaggregated id 1001): computes every block of `hashes`; its unit lands. Returns its bytes."""
    n = len(hashes)
    data = {(FA, b): page_data(FA, seed * 100 + b) for b in range(n)}
    data.update({(WIN, b): page_data(WIN, seed * 100 + 50 + b) for b in snapshot_blocks(n)})
    s.prefill(1, 1001, hashes, data, max_new=64)
    s.hand_off(1, 1001, 64)
    assert s.land(1001, {b: data[(FA, b)] for b in range(n)}) == n
    return data


def test_a_first_turn_lands_and_a_second_turn_loads_it_back_byte_for_byte(stack):
    s = stack
    hashes = chain(16, 21)
    # one hello per process role: the context rank's with its layout, each mover's with its export and fingerprint
    hellos = {f["role"]: f for f in s.recorder.ops("hello")}
    assert hellos["ctx"]["layout"] == s.doc and hellos["ctx"]["fingerprint"] == s.fp
    assert len([f for f in s.recorder.ops("hello") if f["role"] == "ctx"]) == 1
    movers = [f for f in s.recorder.ops("hello") if f["role"] == "mover"]
    assert {f["machine"] for f in movers} == {"m0", "m1"} and all(
        f["fingerprint"] == s.fp for f in movers
    )
    assert (
        all(f["export"]["numa"] for f in movers) and s.d.counts.get("mover_without_arena", 0) == 0
    )
    assert {f["machine"]: f["export"]["machine_role"] for f in movers} == {"m0": "ctx", "m1": "gen"}
    assert "rank_areas" in s.directory.exports["m0"]

    # the first turn: a miss, its write target from a bind with hit 0, its saves signed, the hand-off, the landing
    data = first_turn(s, hashes[:12])
    (lookup,) = s.recorder.ops("lookup")
    assert (lookup["rid"], lookup["max_end"]) == ("1001", 11)
    (bind,) = s.recorder.ops("bind")
    assert (bind["rid"], bind["hit"], bind["win_pages"], bind["mode"]) == ("1001", 0, 4, "unique")
    (handoff,) = s.recorder.ops("handoff")
    assert (handoff["gen"], handoff["blocks"], handoff["loaded"], handoff["max_new"]) == (
        ["g", 0, "1001"],
        12,
        0,
        64,
    )
    assert [f["meta"] for f in s.recorder.ops("sig")] == [
        {"first": 0},
        {"first": 4},
        {"first": 8},
    ]  # landed: in
    assert wait_for(lambda: s.recorder.ops("win_landed"))  # the mover's own connection
    (win,) = s.recorder.ops("win_landed")
    assert win["ok"] and win["pages"] == 4

    # the second turn: the gate's lookup finds the first turn's end unit, loads it from both machines, reads it back
    answer = s.lookup(2, 1002, hashes)
    assert (answer.fa_blocks, answer.resume, answer.ready) == (12, 12, 12)
    new = {(FA, b): page_data(FA, 500 + b) for b in range(12, 16)}
    new.update({(WIN, b): page_data(WIN, 550 + b) for b in snapshot_blocks(16)})
    result, placed = s.prefill(2, 1002, hashes, new, resume=12, max_new=32)
    assert result.ok and result.pages == 16 and result.readback_pages == 16
    assert all(
        s.device.read(g, i) == data[(g, b)] for g, b, i in placed
    )  # byte for byte the first turn's
    assert wait_for(lambda: s.pool.verdict(2) is not None)  # the mover answers on its own thread
    assert s.pool.verdict(2) == kc.Verdict(True, "read back")
    st = s.pool._state(2)
    assert {p.runs[0].machine for p in st.bind_answer.fa.values()} == {
        "m1"
    }  # pre-copied on the gen machine
    assert {p.runs[0].machine for p in st.bind_answer.win} == {
        "m0"
    }  # the window this machine wrote
    # the reads from the generation machine went through its 24 GB/s bucket (its export says role gen)
    assert s.limits.gen_machines == {"m1"} and s.limits._machines["m1"].rate == kc.GEN_READ_BPS
    assert s.limits.stats["limited_bytes"] == 12 * (64 << 10)
    assert wait_for(lambda: [f["grant"] for f in s.recorder.ops("load_done")] == list(st.grants))
    # the mover's answers reach the directory over its own connection: maybe a moment after the rank's verdict
    assert wait_for(lambda: sum(f["pages"] for f in s.recorder.ops("verified")) == 16)
    assert all(f["ok"] for f in s.recorder.ops("verified"))
    assert s.load_stream.violations == [] and s.save_stream.violations == []

    # its own new end: the hand-off with max_new, the landing of what it moved and what it computed
    s.hand_off(2, 1002, 32)
    handoff = s.recorder.ops("handoff")[-1]
    assert (handoff["blocks"], handoff["loaded"], handoff["max_new"]) == (16, 12, 32)
    blocks = {b: data[(FA, b)] for b in range(12)}
    blocks.update({b: new[(FA, b)] for b in range(12, 16)})
    s.land(1002, blocks)
    answer = s.lookup(3, 1003, hashes + chain(20, 21)[16:])
    assert (answer.resume, answer.ready) == (16, 16)
    assert not s.recorder.ops("lost") and s.d.counts.get("sig_conflict", 0) == 0
    assert all(not s.d.quarantine.get(p) for p in list(s.d.quarantine))


def test_a_bad_host_page_is_caught_by_the_read_back_and_voids_the_unit(stack):
    s = stack
    hashes = chain(16, 22)
    first_turn(s, hashes[:12], seed=2)
    segment = next(
        x for x in s.d.segs.values() if x.start <= 9 < x.start + x.n and x.owner == "host"
    )
    runs = kp.split_pages(segment.host.wire(), segment.n, segment.host.gpp)[9 - segment.start]
    address = s.arena(segment.host.machine).address(kp.Grains(segment.host.machine, *runs[0])) + 77
    ctypes.memmove(
        address, bytes([ctypes.string_at(address, 1)[0] ^ 0x10]), 1
    )  # one bit of block 9
    s.lookup(2, 1002, hashes)
    result, _placed = s.prefill(2, 1002, hashes, {}, resume=12, max_new=8)
    assert result.ok  # the copies ran; the read-back decides
    assert wait_for(lambda: s.pool.verdict(2) is not None)
    verdict = s.pool.verdict(2)
    assert not verdict.ok and "readback_mismatch" in verdict.reason
    assert wait_for(lambda: s.recorder.ops("lost"))
    (lost,) = s.recorder.ops("lost")
    assert (lost["rid"], lost["side"], lost["why"]) == ("1002", "ctx", "readback_mismatch")
    suspect = [
        f for f in s.recorder.ops("verified") if f.get("error", "").startswith("context read-back")
    ]
    assert len(suspect) == 1 and suspect[0]["meta"] == {"grants": list(s.pool._state(2).grants)}
    assert not s.pool.handoff(2, [("g", 0, 1002)])  # lost: the hand-off is void
    answer = s.lookup(3, 1003, hashes)
    assert answer.resume == 0 and answer.fa_blocks < 12  # nothing of the bad unit serves again


def test_a_directory_that_does_not_answer_the_lookups_is_never_a_miss(stack):
    s = stack
    hashes = chain(16, 23)
    first_turn(s, hashes[:12], seed=3)
    s.recorder.mute.add("lookup")
    ask = [(2, 1002, lambda: (hashes, 15))]
    for _ in range(3):
        assert s.pool.pending(ask, wait_s=0.3) == {2}  # unanswered: one round later, never "no hit"
        assert s.pool.answer(2) is None
    assert s.pool.counts["lookup_unknown"] >= 1 and s.directory.counts["unknown"] >= 1
    s.recorder.mute.discard("lookup")
    assert wait_for(lambda: s.pool.pending(ask, wait_s=0.05) == set())
    assert s.pool.answer(2).resume == 12 and s.pool.counts["admit_unanswered"] == 0


def test_a_restart_with_the_pool_binds_the_same_end_again_and_reaches_the_hand_off(stack):
    """T7 (the pool's end to end): a second turn's load is bound and landed, then its in-pass load is
    taken as failed and the executor frees it as a restart with the pool (TRTLLM_KV_POOL_INPASS_RESTART_KEEPS_POOL:
    the connector's release with reason "restart", keep=True). The directory is told no `lost` and the id is not
    tombstoned, so the run again is answered (not "gone" -- "lookup gone (released request id)",
    680 k-token prompts recomputed whole), binds the first turn's end again, loads it byte for byte, is read back,
    hands off its new end and lands it on the generation rank; a third turn then resumes from that new end."""
    s = stack
    hashes = chain(16, 21)
    data = first_turn(s, hashes[:12])
    new = {(FA, b): page_data(FA, 500 + b) for b in range(12, 16)}
    new.update({(WIN, b): page_data(WIN, 550 + b) for b in snapshot_blocks(16)})
    result, _placed = s.prefill(2, 1002, hashes, new, resume=12, max_new=32)
    assert result.ok and result.pages == 16
    assert wait_for(lambda: s.pool.verdict(2) is not None)
    binds_before, lost_before = len(s.recorder.ops("bind")), len(s.recorder.ops("lost"))

    # the in-pass load is taken as failed: the restart with the pool (what PyExecutor._restart_failed_landings frees)
    assert s.pool.release(2, "restart", keep=True)
    assert 2 not in s.pool._tombstones and s.pool._state(2) is not None
    time.sleep(0.2)  # what the directory thread would send for it has gone out
    assert (
        len(s.recorder.ops("lost")) == lost_before
    )  # no `lost`: the directory keeps the request's id

    # it runs again with the pool: answered, bound again, loaded byte for byte, read back
    answer = s.lookup(2, 1002, hashes)
    assert answer.status == kc.OK and (answer.resume, answer.ready) == (12, 12)
    result, placed = s.prefill(2, 1002, hashes, new, resume=12, max_new=32)
    assert result.ok and result.pages == 16 and len(s.recorder.ops("bind")) == binds_before + 1
    assert all(s.device.read(g, i) == data[(g, b)] for g, b, i in placed)
    assert wait_for(lambda: s.pool.verdict(2) is not None) and s.pool.verdict(2) == kc.Verdict(
        True, "read back"
    )

    # the hand-off of its new end reaches the generation rank, which lands it; the next turn resumes from it
    s.hand_off(2, 1002, 32)
    handoff = s.recorder.ops("handoff")[-1]
    assert (handoff["rid"], handoff["blocks"], handoff["loaded"]) == ("1002", 16, 12)
    blocks = {b: data[(FA, b)] for b in range(12)}
    blocks.update({b: new[(FA, b)] for b in range(12, 16)})
    assert s.land(1002, blocks) > 0
    answer = s.lookup(3, 1003, hashes + chain(20, 21)[16:])
    assert (answer.resume, answer.ready) == (16, 16)
    assert len(s.recorder.ops("lost")) == lost_before and s.d.counts.get("sig_conflict", 0) == 0
    assert s.load_stream.violations == [] and s.save_stream.violations == []
