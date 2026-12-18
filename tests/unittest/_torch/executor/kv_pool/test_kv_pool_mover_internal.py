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
"""kv_pool on CPU: a task the mover meets an unexpected error on is answered, never dropped (a dropped answer
leaves its reads unanswered).

An error no path expected -- in _plan, in a pull before or after its read, in making the answer, in the server's poll
loop -- is said with its whole traceback (Mover.internal_error: the first INTERNAL_LOGS, then every power of two),
counted (stats `internal`), and the task answered: refused before anything was read, failed after a read that ended,
unsafe (its follow-up kept) after one that may still write. The poll loop lives on for every other rank. A ring the
mover can read no more (stuck, or failing to read) has its socket closed, so that its MoverLink reads EOF (`eof`,
`unanswered`) instead of waiting forever."""

__extra_import_path__ = ["."]

import socket
import threading
import time

import pytest
from child_reaper import no_child_outlives_its_test  # noqa: F401, E402
from ctx_fakes import FA, SEG, Device, FakeGenSource, mover_config, page_data, small_layout, xxh3
from dataplane_fakes import FakeCuMemDriver, load_kv_pool

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402


def rig(source=None, native=None):
    arena = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
    export = km.hello_export(arena, mover_config(2, 2, pad_grains=4))
    mover = km.Mover(
        arena,
        small_layout(),
        threads=1,
        gen_source=source,
        pull_areas=km.pad_areas(export),
        native=native,
    )
    return arena, export, mover


def pull(export, gen_pages, **kw):
    numa, seg, off, _count = km.pad_areas(export)[0]
    return dict(
        {
            "kind": "pull",
            "group": FA,
            "rid": "r1",
            "version": 0,
            "machine": "m0",
            "task": 4,
            "pages": [[[numa, seg, off + j, 1]] for j in range(len(gen_pages))],
            "source": {"instance": "g", "rank": 0, "generation": 3, "pages": list(gen_pages)},
            "timeout_s": 5.0,
            "meta": {"grants": [5], "stage": "pad"},
        },
        **kw,
    )


def held(source, pages):
    device = source.hbm.setdefault(("g", 0), Device(16))
    data = {p: page_data(FA, 40 + p) for p in pages}
    for p, b in data.items():
        device.write(FA, p, b)
    return km.pack_sigs([xxh3(data[p]) for p in pages])


def test_an_unexpected_error_in_the_plan_is_said_with_its_traceback_and_refused(capsys):
    arena, export, mover = rig(FakeGenSource())
    try:

        def boom(task, payload):
            raise RuntimeError("a bug in _plan")

        mover._plan = boom
        op, fields, _ = mover.run(pull(export, [1]), b"", timeout=10)
        assert op == "verified" and fields["pull"] == "refused" and not fields["ok"]
        assert "internal error in plan: RuntimeError: a bug in _plan" in fields["error"]
        err = capsys.readouterr().err
        assert (
            "INTERNAL ERROR #1 in plan of task 4 (pull" in err
            and "Traceback (most recent call last)" in err
        )
        assert "a bug in _plan" in err and mover.stats()["internal"] == {"plan": 1}
        assert mover.stats()["pulls"]["refused"] == 1
    finally:
        mover.close()
        arena.close()


def test_a_pull_failing_before_its_read_is_refused_and_after_it_failed(capsys):
    source = FakeGenSource()
    arena, export, mover = rig(source)
    try:
        sigs = held(source, (1, 2))
        op, fields, _ = mover.run(
            pull(export, [1, 2], timeout_s="soon"), sigs, timeout=10
        )  # before the read
        assert (
            fields["pull"] == "refused" and "internal error in pull: ValueError" in fields["error"]
        )
        assert source.reads == []
        real = mover._pull_counts
        calls = {"n": 0}

        def counts(task):  # the stats after the read: the read ended, every byte in
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("a bug after the read")
            return real(task)

        mover._pull_counts = counts
        op, fields, _ = mover.run(pull(export, [1, 2]), sigs, timeout=10)
        assert (
            op == "verified"
            and fields["pull"] == "failed"
            and not fields["ok"]
            and len(source.reads) == 1
        )
        assert "internal error in pull: RuntimeError: a bug after the read" in fields["error"]
        err = capsys.readouterr().err
        assert err.count("Traceback (most recent call last)") == 2 and mover.stats()[
            "internal"
        ] == {"pull": 2}
    finally:
        mover.close()
        arena.close()


def test_a_pull_that_may_still_write_stays_unsafe_with_its_follow_up(monkeypatch):
    source = FakeGenSource()
    arena, export, mover = rig(source)
    try:
        sigs = held(source, (1,))
        source.unsafe = 1
        real = mover._pull_counts
        calls = {"n": 0}

        def counts(task):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("a bug after an unsafe read")
            return real(task)

        mover._pull_counts = counts
        got, more = [], threading.Semaphore(0)
        mover.submit(
            pull(export, [1]), sigs, [lambda op, f, p: (got.append((op, f)), more.release())]
        )
        assert more.acquire(timeout=10)
        op, fields = got[0]
        assert fields["pull"] == "unsafe" and not fields["ok"]  # never said ended, never "failed"
    finally:
        source.close()
        mover.close()
        arena.close()


def test_an_answer_that_cannot_be_made_is_replaced_by_a_short_one(capsys):
    source = FakeGenSource()
    arena, export, mover = rig(source)
    try:
        sigs = held(source, (1,))

        def broken(task):
            raise KeyError("a field")

        mover._answer_of = broken
        op, fields, payload = mover.run(pull(export, [1]), sigs, timeout=10)
        assert (
            op == "verified" and not fields["ok"] and fields["pull"] == "failed" and payload == b""
        )
        assert fields["meta"] == {"grants": [5], "stage": "pad"} and fields["task"] == 4
        assert "internal error in finish: KeyError" in fields["error"]
        sign = {
            "kind": "sign",
            "group": FA,
            "rid": "r2",
            "version": 0,
            "machine": "m0",
            "task": 5,
            "pages": [[[0, 0, 0, 1]]],
        }
        op, fields, _ = mover.run(sign, b"", timeout=10)
        assert op == "win_landed" or op == "sig"
        assert not fields["ok"] and "internal error in finish" in fields["error"]
        assert "INTERNAL ERROR #" in capsys.readouterr().err
    finally:
        mover.close()
        arena.close()


def test_a_job_that_cannot_be_queued_fails_its_task_once():
    # the Python path's pools (a native core's refusal: test_kv_pool_mover_native)
    arena, export, mover = rig(FakeGenSource(), native=False)
    try:
        for pool in mover._pools.values():
            pool.shutdown(wait=True)
        sign = {
            "kind": "sign",
            "group": FA,
            "rid": "r2",
            "version": 0,
            "machine": "m0",
            "task": 5,
            "pages": [[[0, 0, 0, 1]], [[0, 1, 0, 1]]],
        }
        replies = []
        task = mover.submit(sign, b"", [lambda op, f, p: replies.append(f)])
        assert (
            task.done.wait(10)
            and len(replies) == 1
            and "internal error in start" in replies[0]["error"]
        )
        assert mover.stats()["internal"]["start"] == 1
        mover._pulls.shutdown(wait=True)
        task = mover.submit(
            pull(export, [1]), km.pack_sigs([1]), [lambda op, f, p: replies.append(f)]
        )
        assert (
            task.done.wait(10)
            and replies[-1]["pull"] == "refused"
            and "internal error in queue" in replies[-1]["error"]
        )
    finally:
        mover.close()
        arena.close()


def short_socket_path(name):
    import tempfile

    return f"{tempfile.gettempdir()}/kvpool-int-{name}-{time.monotonic_ns() % 10**9}.sock"


def test_the_poll_loop_lives_on_when_a_submit_raises_and_the_task_is_refused(capsys):
    owner = ka.CuMemArena.create(
        "m0", {0: 2 * SEG}, devices_by_numa={0: [0]}, segment_bytes=SEG, driver=FakeCuMemDriver()
    )
    layout = small_layout()
    mover = km.Mover(owner, layout, threads=1)
    path = short_socket_path("loop")
    server = km.MoverServer(mover, path)
    link = None
    real = mover.submit

    def submit(header, payload=b"", replies=(), **kw):
        if header.get("rid") == "boom":
            raise RuntimeError("a bug in submit")
        return real(header, payload, replies, **kw)

    mover.submit = submit
    try:
        link = km.MoverLink(path, fingerprint=layout.fingerprint(), rank=1, role="ctx")
        got, more = [], threading.Semaphore(0)
        cb = lambda op, f, p: (got.append((op, f)), more.release())  # noqa: E731
        link.post(
            {"kind": "sign", "group": FA, "pages": [[[0, 0, 0, 1]]], "rid": "boom"}, on_result=cb
        )
        assert more.acquire(timeout=30)
        assert (
            got[0][1]["rid"] == "boom"
            and not got[0][1]["ok"]
            and "internal error in serve" in got[0][1]["error"]
        )
        link.post(
            {"kind": "sign", "group": FA, "pages": [[[0, 0, 0, 1]]], "rid": "fine"}, on_result=cb
        )
        assert (
            more.acquire(timeout=30) and got[1][1]["rid"] == "fine" and got[1][1]["ok"]
        )  # the loop lives
        assert "INTERNAL ERROR #1 in serve" in capsys.readouterr().err
    finally:
        if link is not None:
            link.close()
        server.close()
        mover.close()
        owner.close()


class StuckRing:
    def backlog(self):
        return 64

    def positions(self):
        return {"head": 128, "tail": 64, "backlog_bytes": 64, "next_sequence": 3}

    def close(self):
        pass


def test_a_stuck_ring_closes_its_socket_so_the_link_reads_eof(capsys):
    owner = ka.CuMemArena.create(
        "m0", {0: 2 * SEG}, devices_by_numa={0: [0]}, segment_bytes=SEG, driver=FakeCuMemDriver()
    )
    layout = small_layout()
    mover = km.Mover(owner, layout, threads=1)
    path = short_socket_path("stuck")
    server = km.MoverServer(mover, path, stuck_s=0.0)
    link = None
    try:
        link = km.MoverLink(path, fingerprint=layout.fingerprint(), rank=3, role="ctx")
        assert not link.eof.wait(0.2)
        deadline = time.monotonic() + 10
        while not server._conns and time.monotonic() < deadline:
            time.sleep(0.01)
        c = server._conns[0]
        with link._lock:
            link._waiting[41] = lambda *a: None  # a task posted before: its read may still write
        c.ring = StuckRing()
        c.stuck_since = time.monotonic() - 1.0
        server._watch_stuck(c)
        assert link.eof.wait(10) and link.unanswered() == [41]
        assert c.broken.startswith("rank 3: its ring stuck") and server.counts["stuck"] == 1
        err = capsys.readouterr().err
        assert "its connection closed (EOF to its link)" in err and "'backlog_bytes': 64" in err
        assert (
            "[kv-pool mover link] rank 3: the mover closed this connection; 1 tasks unanswered ([41])"
            in err
        )
    finally:
        if link is not None:
            link.close()
        server.close()
        mover.close()
        owner.close()


def test_a_link_closed_by_its_engine_says_nothing_and_its_eof_is_set():
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    link = km.MoverLink.__new__(km.MoverLink)  # the reader alone, on a socket pair
    link._sock, link._lock, link._waiting, link.unclaimed = a, threading.Lock(), {}, []
    link.rank, link.eof, link._closing = 0, threading.Event(), True
    t = threading.Thread(target=link._read_loop, daemon=True)
    t.start()
    b.close()
    assert link.eof.wait(10)
    t.join(10)
    a.close()


def test_a_fault_in_the_mismatch_evidence_keeps_the_mismatch_answer(capsys):
    """A source's where() raised inside the evidence of a mismatching pull, and the answer was lost. The
    evidence is evidence only: the answer stays the mismatch, the fault said and named in it."""
    source = FakeGenSource()
    arena, export, mover = rig(source)
    try:
        sigs = held(source, (1,))
        source.flip = 1

        def where(*a, **k):
            raise ValueError("invalid literal for int()")

        source.read_scratch = lambda *a, **k: []
        source.where = where
        op, fields, _ = mover.run(pull(export, [1]), sigs, timeout=10)
        assert (
            op == "verified"
            and fields["pull"] == "read"
            and fields["mismatch"] == [0]
            and not fields["ok"]
        )
        assert "internal error in evidence: ValueError" in fields["evidence_error"]
        assert "INTERNAL ERROR #1 in evidence" in capsys.readouterr().err
    finally:
        mover.close()
        arena.close()
