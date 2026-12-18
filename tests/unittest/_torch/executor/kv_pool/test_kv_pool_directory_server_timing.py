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
"""kv_pool on CPU: the directory server's own work on its stats line and its recorder.

The stats line timed the directory's handlers, the stats line itself and packing and writing frames;
reading a link, parsing its frames and queuing them for the recorder went untimed, and the recorder's writer thread
re-encoded every message (holding the GIL the serving thread needs). Now "recv", "parse" and "record" are on msg_us
with max_iv / n / s like every type -- their lines adding up to the process's totals --, a frame is recorded as its
header's bytes came (spliced, never encoded again), the recorder's counts (record_dropped among them) are on the stats
line, a full queue drops a record and counts it without ever holding the serving thread up, and a recording of
spliced frames replays exactly as one of encoded ones."""

__extra_import_path__ = ["."]

import json
import math
import socket
import threading
import time

import pytest
from directory_fakes import FP, chain, export, kd, kp

pytestmark = pytest.mark.cpu_only

PREFIX = "[kv-pool directory] "


def line_of(d) -> dict:
    return json.loads(d.stats_line()[len(PREFIX) :])


def send(sock, msg, payload=b""):
    sock.sendall(kp.pack_frame(msg, payload))


def test_recv_parse_and_record_are_timed_and_their_lines_add_up(tmp_path):
    rec = kd._Recorder(str(tmp_path / "rec.gz"), {"fingerprint": FP, "arenas": None, "options": {}})
    d = kd.Directory(FP, segment_blocks=4)
    server = kd.DirectoryServer(
        d, "127.0.0.1", 0, log=lambda line: None, stats_s=3600.0, record=rec
    )
    a, b = socket.socketpair()
    try:
        c = kd._Conn(a, "mv0")
        server._conns[c.peer] = c
        a.setblocking(False)
        lines = []
        for i in range(3):
            if i == 0:
                send(
                    b,
                    {
                        "op": "hello",
                        "seq": 1,
                        "role": "mover",
                        "machine": "m0",
                        "fingerprint": FP,
                        "export": export("m0", 2, 64),
                    },
                )
            send(b, {"op": "lookup", "seq": 10 + i, "rid": f"r{i}"}, chain(f"r{i}", 4))
            time.sleep(0.01)
            server._read(c)
            lines.append(line_of(d))
        lines.append(line_of(d))
        for op in ("recv", "parse", "record", "lookup"):
            per = [ln["msg_us"][op] for ln in lines]
            assert all(x["n"] > 0 for x in per[:3]) and per[-1]["n"] == 0, (op, per)
            n = sum(x["n"] for x in per)
            s = math.fsum(x["s"] for x in per)
            assert n == d.cpu[op][0] and math.isclose(
                s, d.cpu[op][1], rel_tol=1e-12, abs_tol=1e-15
            ), op
        assert sum(x["n"] for x in (ln["msg_us"]["parse"] for ln in lines)) == 4  # (4 frames)
        st = lines[-1]["record"]
        assert (
            st["records"] + st["queue"] >= 5 and st["record_dropped"] == 0
        )  # (the header, then four frames)
    finally:
        server.close()
        b.close()
        rec.close()


def test_a_spliced_frame_replays_as_an_encoded_one(tmp_path):
    """The same frames recorded both ways read back alike: the header's fields, the server's peer, the clocks."""
    msgs = [
        ({"op": "lookup", "seq": 3, "rid": "r1", "max_end": 7}, b"\x01" * 32),
        ({"op": "copied", "rid": "r1", "tasks": [[1, 0, 2, True, False]]}, b""),
        ({}, b""),
    ]  # (an empty header: the peer alone)
    out = {}
    for how in ("raw", "dict"):
        path = str(tmp_path / f"{how}.gz")
        rec = kd._Recorder(path, {"fingerprint": FP})
        for i, (m, pl) in enumerate(msgs):
            at = (100.0 + i, 1795559892.25 + i)
            if how == "raw":
                rec.put_msg(at, json.dumps(m, separators=(",", ":")).encode(), "c7", pl)
            else:
                rec.put({"k": "msg", "t": at[0], "w": at[1], "msg": dict(m, peer="c7")}, pl)
        rec.close()
        out[how] = [(r, p) for r, p in kd.read_recording(path) if r.get("k") == "msg"]
    assert out["raw"] == out["dict"] and len(out["raw"]) == 3
    assert out["raw"][0][0]["msg"] == {
        "op": "lookup",
        "seq": 3,
        "rid": "r1",
        "max_end": 7,
        "peer": "c7",
    }
    assert out["raw"][0][1] == b"\x01" * 32 and out["raw"][2][0]["msg"] == {"peer": "c7"}


def test_a_full_recorder_queue_drops_counts_and_never_holds_the_server_up(tmp_path, monkeypatch):
    """The writer stuck (a slow disk), the queue of 4 full: every put past it returns at once, dropped and
    counted (record_dropped on the stats line); once the writer goes again the recording is whole up to the drops
    and replays."""
    gate = threading.Event()
    real = kd._Recorder._write_raw

    def slow(self, *args):
        gate.wait(10)
        return real(self, *args)

    monkeypatch.setattr(kd._Recorder, "_write_raw", slow)
    path = str(tmp_path / "rec.gz")
    rec = kd._Recorder(path, {"fingerprint": FP}, queue_len=4)
    t0 = time.perf_counter()
    for i in range(40):
        rec.put_msg(
            (float(i), float(i)), json.dumps({"op": "lookup", "rid": f"r{i}"}).encode(), "c1"
        )
    took = time.perf_counter() - t0
    assert took < 1.0  # (never waited on the stuck writer)
    st = rec.stats()
    assert st["record_dropped"] == st["dropped_full"] >= 40 - 4 - 1 and st["queue"] <= 4
    gate.set()
    rec.close()
    got = [r["msg"]["rid"] for r, _ in kd.read_recording(path) if r.get("k") == "msg"]
    assert 1 <= len(got) <= 5 and got == sorted(
        got, key=lambda x: int(x[1:])
    )  # (what got in, in order)
    end = [r for r, _ in kd.read_recording(path) if r.get("k") == "end"]
    assert end and end[0]["counts"]["dropped_full"] == st["dropped_full"]
    d = kd.Directory(FP, debug=False)
    for r, p in kd.read_recording(path):  # (it replays: every record a directory input)
        if r.get("k") == "msg":
            d.handle(dict(r["msg"], peer="c1"), p)
