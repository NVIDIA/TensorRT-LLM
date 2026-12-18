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
"""kv_pool/client.py and directory.DirectoryServer over real TCP on this machine: the address file, hello and its
refusal, calls answered and calls the directory never answers ("unknown", counted -- never "absent"), late answers to
calls nobody waits for (a bind grant returned at once with load_done, a pre-copy plan reported failed and drained),
a broken link, unasked messages, a whole request through the real server between a context rank, a generation rank
and a mover connected with mover.py's `connect(address, role, machine, on_message)`, a closed connection's requests
lost and its quarantine freed, and the directory started by path without tensorrt_llm."""

__extra_import_path__ = ["."]

import json
import os
import socket
import subprocess
import sys
import threading
import time

import pytest
from child_reaper import no_child_outlives_its_test  # noqa: F401, E402
from directory_fakes import FA, FP, WIN, chain, export, kd, kp, sig_of

pytestmark = pytest.mark.cpu_only

from tensorrt_llm._torch.pyexecutor.kv_pool import client as kc  # noqa: E402

H = kp.HASH_BYTES


def wait_for(cond, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture
def server(tmp_path_factory):
    """The real directory behind a real TCP port on 127.0.0.1, its address in a file."""
    d = kd.Directory(FP, debug=True, segment_blocks=4)
    path = str(tmp_path_factory.mktemp("dir") / "address")
    srv = kd.DirectoryServer(
        d, "127.0.0.1", 0, path, tick_s=0.02, stats_s=3600, log=lambda line: None
    )
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv, path
    srv.stop()
    th.join(5)
    assert not th.is_alive()


class FakeDirectory:
    """A TCP peer that speaks the frames and answers only what the test lets it (to see timeouts, late answers)."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.address = f"127.0.0.1:{self.sock.getsockname()[1]}"
        self.got = []
        self.conn = None
        self.hold = set()  # ops not answered when they come
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        self.conn, _ = self.sock.accept()
        buf = b""
        while True:
            try:
                data = self.conn.recv(1 << 16)
            except OSError:
                return
            if not data:
                return
            buf += data
            while len(buf) >= kp.FRAME.size:
                hlen, plen = kp.FRAME.unpack_from(buf)
                if len(buf) < kp.FRAME.size + hlen + plen:
                    break
                msg = json.loads(buf[kp.FRAME.size : kp.FRAME.size + hlen])
                buf = buf[kp.FRAME.size + hlen + plen :]
                self.got.append(msg)
                if msg["op"] == "hello":
                    self.answer(msg, status="ok", peer="c1", exports={})
                elif "seq" in msg and msg["op"] not in self.hold:
                    self.answer(msg, status="ok")

    def answer(self, msg, **fields):
        self.conn.sendall(kp.pack_frame({"op": msg["op"], "re": msg["seq"], **fields}))

    def push(self, msg, payload=b""):
        self.conn.sendall(kp.pack_frame(msg, payload))

    def close(self):
        """Close the link the way a dying peer does: a FIN now. close() alone, from this thread while the serving
        thread sits in recv() on the socket, sends nothing until that recv returns -- under load the client then
        waited out its 10 s for a link that looked alive (the flake)."""
        if self.conn is not None:
            try:
                self.conn.shutdown(socket.SHUT_RDWR)  # wakes the serving thread's recv() too
            except OSError:
                pass
        for s in (self.conn, self.sock):
            if s is not None:
                s.close()


class SlowDirectory(FakeDirectory):
    """A directory slow to take a frame in: 64 KB a read, a pause between reads (one busy with other links)."""

    def __init__(self, pause_s=0.002):
        self.pause_s = pause_s
        super().__init__()

    def _serve(self):
        self.conn, _ = self.sock.accept()
        buf = bytearray()
        while True:
            try:
                data = self.conn.recv(1 << 16)
            except OSError:
                return
            if not data:
                return
            buf += data
            time.sleep(self.pause_s)
            while len(buf) >= kp.FRAME.size:
                hlen, plen = kp.FRAME.unpack_from(buf)
                if len(buf) < kp.FRAME.size + hlen + plen:
                    break
                msg = json.loads(bytes(buf[kp.FRAME.size : kp.FRAME.size + hlen]))
                del buf[: kp.FRAME.size + hlen + plen]
                self.got.append({k: (len(v) if k == "desc" else v) for k, v in msg.items()})
                if msg["op"] == "hello":
                    self.answer(msg, status="ok", peer="c1", exports={})


def test_a_50_mb_hello_reaches_a_slow_directory(capsys, monkeypatch):
    """A gen rank's hello carries its NIXL agent description (189 GiB in 32 MiB registrations: tens of MB);
    sent whole under the socket's 50 ms receive tick it timed out half-way, the link broke, and the rank stopped at
    start with DirectoryRefused "closed". The hello now has SEND_TIMEOUT_S of its own; the tick is untouched."""
    desc = "ab" * (25 << 20)  # 50 MiB of hex, as the agent description travels
    fake = SlowDirectory()
    t0 = time.monotonic()
    c = kc.connect(fake.address, "gen", "m1", numa=0, fingerprint=FP, desc=desc)
    took = time.monotonic() - t0
    assert (
        c.hello["status"] == "ok"
        and fake.got[0]["op"] == "hello"
        and fake.got[0]["desc"] == len(desc)
    )
    assert took > 0.05  # it did outlast the tick it used to die on
    assert c._sock.gettimeout() == 0.05  # the receiver thread's tick, never changed
    err = capsys.readouterr().err
    assert "[kv-pool client] gen of m1: sent a " in err and " B hello frame in " in err
    c.close()
    fake.close()
    # The same hello with the old budget, the 50 ms tick: the failure, and now said with the frame's size.
    monkeypatch.setattr(kc, "SEND_TIMEOUT_S", 0.05)
    fake = SlowDirectory(pause_s=0.02)
    with pytest.raises(kc.DirectoryRefused, match="closed"):
        kc.connect(fake.address, "gen", "m1", numa=0, fingerprint=FP, desc=desc)
    err = capsys.readouterr().err
    assert " B hello frame did not go out in " in err and "the link is closed" in err
    fake.close()


def test_a_link_cut_inside_a_frame_is_said_by_the_directory(tmp_path):
    lines = []
    d = kd.Directory(FP, debug=True, segment_blocks=4)
    srv = kd.DirectoryServer(
        d, "127.0.0.1", 0, str(tmp_path / "address"), tick_s=0.02, stats_s=3600, log=lines.append
    )
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    host, port = srv.address.rsplit(":", 1)
    s = socket.create_connection((host, int(port)))
    s.sendall(kp.FRAME.pack(20, 1000) + b"x" * 100)  # a frame of 12 + 20 + 1000 B, 112 B of it sent
    s.close()
    assert wait_for(lambda: srv.counts["closed"] == 1)
    assert srv.counts["eof_partial_frames"] == 1
    assert any("EOF on a partial frame, 112 of 1032 B" in line for line in lines), lines
    srv.stop()
    th.join(5)
    assert not th.is_alive()


def test_hello_through_the_address_file_and_a_refused_layout(server):
    srv, path = server
    c = kc.connect(path, "ctx", "m0", numa=0, fingerprint=FP)
    assert c.peer and c.hello["status"] == "ok" and c.hello["segment_blocks"] == 4
    with pytest.raises(kc.DirectoryRefused, match="fingerprint"):
        kc.connect(path, "ctx", "m0", numa=0, fingerprint="0" * 32)
    late = str(path) + ".later"

    def write_later():  # the address file appears after the client started waiting for it
        time.sleep(0.2)
        with open(late + ".tmp", "w") as f:
            f.write(srv.address)
        os.replace(late + ".tmp", late)

    threading.Thread(target=write_later, daemon=True).start()
    c2 = kc.connect(late, "gen", "m1", numa=0, fingerprint=FP, instance="g", rank=0)
    assert c2.hello["status"] == "ok"
    c.close()
    c2.close()


def test_a_call_the_directory_does_not_answer_is_unknown_never_absent():
    fake = FakeDirectory()
    c = kc.connect(fake.address, "ctx", "m0", numa=0, fingerprint=FP)
    fake.hold.add("lookup")
    a = c.request("lookup", b"\0" * H, rid="r1", timeout=0.1)
    assert a == {"status": "unknown", "why": "timeout"} and c.counts["unknown_timeout"] == 1
    got = []
    c.request_async("lookup", b"\0" * H, callback=got.append, timeout=0.1, rid="r2")
    assert (
        wait_for(lambda: got) and got[0]["status"] == "unknown" and c.counts["unknown_timeout"] == 2
    )
    assert wait_for(lambda: any(m.get("rid") == "r2" for m in fake.got))
    assert (
        c.request("lookup", b"\0" * H, rid="r4", timeout_s=0.1)["status"] == "unknown"
    )  # DirectoryLink's spelling
    assert "timeout_s" not in [m for m in fake.got if m.get("rid") == "r4"][0]
    fake.hold.discard("lookup")
    assert c.request("lookup", b"\0" * H, rid="r3")["status"] == "ok"
    c.close()
    fake.close()


def test_a_late_bind_grant_is_returned_at_once_and_a_late_plan_reported_drained():
    fake = FakeDirectory()
    c = kc.connect(fake.address, "ctx", "m0", numa=0, fingerprint=FP)
    fake.hold.update({"bind", "precopy_plan"})
    assert c.request("bind", rid="r1", hit=8, timeout=0.05)["status"] == "unknown"
    assert wait_for(lambda: any(m["op"] == "bind" for m in fake.got))
    bind = [m for m in fake.got if m["op"] == "bind"][0]
    fake.answer(
        bind, status="ok", rid="r1", grant=41, hit=8, reads=[]
    )  # the grant comes after the timeout
    assert wait_for(lambda: any(m["op"] == "load_done" for m in fake.got))
    done = [m for m in fake.got if m["op"] == "load_done"][0]
    assert (done["rid"], done["grant"]) == ("r1", 41) and c.counts["grants_returned"] == 1
    seq = c.request_async("precopy_plan", callback=lambda a: None, timeout=30.0, rid="r2")
    c.cancel(seq)  # the caller stops waiting
    assert wait_for(lambda: any(m["op"] == "precopy_plan" for m in fake.got))
    plan = [m for m in fake.got if m["op"] == "precopy_plan"][0]
    fake.answer(plan, status="ok", rid="r2", tasks=[[7, 3, 0, 4, "m1", 0, [[0, 0, 0, 8]]]], left=0)
    assert wait_for(lambda: sum(m["op"] == "copied" for m in fake.got) == 2)
    failed, drained = [m for m in fake.got if m["op"] == "copied"]
    assert (failed.get("failed"), failed.get("drained")) == (
        [7],
        None,
    )  # failed first, in a message of its own
    assert (drained.get("failed"), drained.get("drained")) == (None, [7]) and c.counts[
        "plans_returned"
    ] == 1
    c.close()
    fake.close()


@pytest.mark.parametrize("split", [True, False])
def test_a_late_plan_returned_by_the_client_gives_its_grains_back_to_the_free_list(split):
    """A late plan the client returns goes back to the free list at once: its two messages (failed, then drained) do
    it, and so does one message with both (`split` False): the directory reads a `copied`'s failed before its
    drained."""
    from directory_fakes import Pool

    pool = Pool()
    c = chain("late", 8)
    answer = pool.prefill("q1", c)
    pool.handoff("q1", c, answer["hit"])
    free = sum(a.free for a in pool.d.arenas.values())
    fake = FakeDirectory()
    client = kc.connect(fake.address, "gen", "m1", numa=0, fingerprint=FP, instance="g", rank=0)
    fake.hold.add("precopy_plan")
    seq = client.request_async(
        "precopy_plan", callback=lambda a: None, timeout=30.0, rid="q1", gen=["g", 0, "u-q1"]
    )
    client.cancel(seq)  # the generation rank stopped waiting for it
    assert wait_for(lambda: any(m["op"] == "precopy_plan" for m in fake.got))
    plan = pool.plan("q1")  # the directory's answer, reserved for gen0, arrives after that
    assert plan["tasks"] and sum(a.free for a in pool.d.arenas.values()) < free
    fake.answer(
        [m for m in fake.got if m["op"] == "precopy_plan"][0],
        **{k: v for k, v in plan.items() if k not in ("op", "re")},
    )
    assert wait_for(lambda: sum(m["op"] == "copied" for m in fake.got) == 2)
    sent = [{k: v for k, v in m.items() if k != "op"} for m in fake.got if m["op"] == "copied"]
    if not split:
        sent = [{"rid": "q1", "failed": sent[0]["failed"], "drained": sent[1]["drained"]}]
    for fields in sent:
        pool.send({"op": "copied", "peer": "gen0", **fields})
    assert sum(a.free for a in pool.d.arenas.values()) == free and not pool.d.quarantine.get("gen0")
    client.close()
    fake.close()


def test_a_broken_link_answers_unknown_and_sends_say_false():
    fake = FakeDirectory()
    pushes = []
    c = kc.connect(
        fake.address, "gen", "m1", lambda m, p: pushes.append((m, p)), numa=0, fingerprint=FP
    )
    fake.push({"op": "landed", "rid": "r1", "tasks": [[3, 0, 4, True, False]]})
    assert wait_for(lambda: pushes) and pushes[0][0]["op"] == "landed" and c.counts["pushes"] == 1
    fake.hold.add("gen_end")
    got = []
    c.request_async("gen_end", callback=got.append, timeout=30.0, rid="r1")
    fake.close()
    assert wait_for(lambda: got) and got[0] == {"status": "unknown", "why": "closed"}
    assert wait_for(lambda: c.closed)
    assert (
        c.send("lost", rid="r1", why="x") is False
        and c.request("gen_end", rid="r1")["why"] == "closed"
    )
    with pytest.raises(ValueError):
        c.send("nonsense")
    c.close()


def test_a_whole_request_through_the_real_server(server):
    """ctx, gen and a mover connected with mover.py's contract; the bytes are not here, only the protocol."""
    srv, path = server
    mover_inbox = []
    mv = kc.connect(
        path, "mover", "m0", lambda m, p: mover_inbox.append((m, p)), export=export("m0", 2, 64)
    )  # mover.py passes no fingerprint
    gen_inbox = []
    gen = kc.connect(
        path,
        "gen",
        "m0",
        lambda m, p: gen_inbox.append((m, p)),
        numa=0,
        fingerprint=FP,
        instance="g",
        rank=0,
    )
    ctx = kc.connect(path, "ctx", "m0", fingerprint=FP, numa=0)
    assert "m0" in ctx.hello["exports"]
    c = chain("tcp", 6)
    a = ctx.request("lookup", c, rid="q1")
    assert (a["status"], a["resume"]) == ("ok", 0)
    b = ctx.request("bind", rid="q1", hit=0, win_pages=2)
    assert b["status"] == "ok" and b["write"]["pages"] == 2
    sigs = [sig_of(c[i * H : (i + 1) * H]) for i in range(6)]
    assert mv.send(
        "sig",
        kp.pack_u64(sigs),
        rid="q1",
        group=FA,
        pages=6,
        meta={"first": 0},
        ok=True,
        nonfinite=0,
    )
    assert mv.send(
        "win_landed",
        kp.pack_u64([1, 2]),
        rid="q1",
        group=WIN,
        pages=2,
        meta={"task": b["write"]["task"]},
        ok=True,
        nonfinite=0,
    )
    assert ctx.send("handoff", rid="q1", gen=["g", 0, "u1"], blocks=6, loaded=0, signed_from=0)
    p = gen.request("precopy_plan", rid="q1", gen=["g", 0, "u1"])
    assert p["status"] == "ok" and p["tasks"] and p["quota_bps"] > 0
    for t in p["tasks"]:
        gen.send("copied", rid="q1", tasks=[t[0]])
    assert wait_for(lambda: len(mover_inbox) == len(p["tasks"]))
    planned = {t[0]: (t[2], t[3]) for t in p["tasks"]}
    for m, payload in mover_inbox:
        first, count = planned[m["task"]]
        assert m["op"] == "copied" and m["machine"] == "m0" and len(m["pages"]) == count
        assert (
            kp.unpack_u64(payload) == sigs[first : first + count]
        )  # the writer's signatures, for the check
        mv.send(
            "landed",
            task=m["task"],
            rid=m["rid"],
            version=m["version"],
            group=FA,
            pages=len(m["pages"]),
            ok=True,
            nonfinite=0,
            bad_pages=0,
            mismatch_pages=0,
        )
    assert wait_for(lambda: sum(len(m["tasks"]) for m, _ in gen_inbox if m["op"] == "landed") >= 2)
    assert all(row[3] for m, _ in gen_inbox if m["op"] == "landed" for row in m["tasks"])
    assert gen.request("gen_end", rid="q1", gen=["g", 0, "u1"])["hold"] == []
    a = ctx.request("lookup", c + chain("tcp", 9, c)[6 * H :], rid="q2")
    assert a["ready"] == 6
    for x in (ctx, gen, mv):
        x.close()


def test_a_closed_connection_loses_its_requests_and_frees_its_quarantine(server):
    srv, path = server
    d = srv.directory
    mv = kc.connect(path, "mover", "m0", export=export("m0", 2, 64))
    ctx = kc.connect(path, "ctx", "m0", fingerprint=FP, numa=0)
    c = chain("q", 5)
    ctx.request("lookup", c, rid="z1")
    b = ctx.request("bind", rid="z1", hit=0, win_pages=1)
    assert b["write"] and wait_for(lambda: len(d.tasks) == 1)
    ctx.send(
        "lost", rid="z1", why="cancelled", side="ctx", drained=False
    )  # its window D2H may still land
    assert wait_for(lambda: d.quarantine)
    ctx.close()
    assert wait_for(lambda: not d.quarantine and "z1" in d.tombs)
    mv.close()


def test_the_directory_runs_by_path_without_tensorrt_llm(tmp_path):
    script = os.path.join(os.path.dirname(kd.__file__), "directory.py")
    address = str(tmp_path / "address")
    probe = (
        "import runpy, sys\n"
        f"sys.argv = ['directory.py', '--address-file', {address!r}, '--host', '127.0.0.1']\n"
        "import threading, os, signal\n"
        # (a suite started as a background job runs with SIGINT ignored, and the child inherits that: Python
        # then installs no KeyboardInterrupt handler and the SIGINT below would never stop the directory)
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        "threading.Timer(3.0, lambda: os.kill(os.getpid(), signal.SIGINT)).start()\n"
        "try:\n"
        f"    runpy.run_path({script!r}, run_name='__main__')\n"
        "except SystemExit as e:\n"
        "    assert not e.code, e.code\n"
        "print('TRTLLM', any(m.split('.')[0] == 'tensorrt_llm' for m in sys.modules), flush=True)\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-B", "-c", probe],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert wait_for(lambda: os.path.exists(address), 20)
        c = kc.connect(address, "ctx", "m0", numa=0, fingerprint=FP)
        assert c.hello["status"] == "ok"
        c.close()
        out, err = child.communicate(timeout=30)
    finally:
        if child.poll() is None:
            child.kill()
    assert child.returncode == 0, err
    assert "TRTLLM False" in out and "serving at 127.0.0.1:" in err
