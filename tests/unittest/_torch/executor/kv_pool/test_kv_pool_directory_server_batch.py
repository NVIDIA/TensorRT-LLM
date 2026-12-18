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
"""The directory server's output of one handling, a link at a time (kv_pool/directory.py `DirectoryServer._route`;
batch_frames, TRTLLM_KV_POOL_DIR_BATCH_FRAMES=1 -- off by default: a frame a send, as before).

Before: send 3.7 s and encode 2.4 s of every 30 s, ~90,000 frames, each its own send and selector update. Now
what one handling sends a link goes in one write (sendmsg of its frames), the selector told only when the link's need
to write changes, and a run of a link's own messages -- not one shared with other links (an announce) -- to a peer
that said batch_frames at its hello goes as one frame (BATCH_OP), which the client takes apart in order. Nothing
waits for a later handling: every message is on its link when the handling's route returns."""

__extra_import_path__ = ["."]

import json
import socket
import threading
import time

import pytest
from directory_fakes import FP, kd, kp

pytestmark = pytest.mark.cpu_only

from tensorrt_llm._torch.pyexecutor.kv_pool import client as kc  # noqa: E402


def frames(sock: socket.socket):
    """Every frame the server wrote to this end so far: (header, payload)."""
    sock.setblocking(False)
    buf = b""
    try:
        while True:
            data = sock.recv(1 << 20)
            if not data:
                break
            buf += data
    except BlockingIOError:
        pass
    out = []
    while len(buf) >= kp.FRAME.size:
        hlen, plen = kp.FRAME.unpack_from(buf)
        end = kp.FRAME.size + hlen + plen
        out.append(
            (json.loads(buf[kp.FRAME.size : kp.FRAME.size + hlen]), buf[kp.FRAME.size + hlen : end])
        )
        buf = buf[end:]
    return out


class _Peers:
    """A stand-in directory: its peers' hello info, nothing else."""

    def __init__(self, peers):
        self.peers, self.stats_sliced, self.stats_every_s, self._line = peers, False, 60.0, None

    def peer_gone(self, peer):
        return []


def test_one_handlings_output_goes_a_link_at_a_time_its_own_runs_in_one_frame():
    d = _Peers({"a": {"batch_frames": True}, "b": {}})
    server = kd.DirectoryServer(
        d, "127.0.0.1", 0, log=lambda line: None, stats_s=60.0, batch_frames=True
    )
    try:
        ends = {}
        for peer in ("a", "b"):
            mine, theirs = socket.socketpair()
            mine.setblocking(False)
            server._conns[peer] = kd._Conn(mine, peer)
            ends[peer] = theirs
        shared = {"op": "gen_sources", "gen_sources": {"g/0": {"kind": "nixl"}}}
        out = [
            ("a", {"op": "landed", "rid": "r1", "tasks": [[0, 0, 4, False, False]]}, b""),
            ("a", {"op": "pull", "task": 7}, b"\x01" * 16),
            ("b", {"op": "landed", "rid": "r2", "tasks": []}, b""),
            ("b", {"op": "landed", "rid": "r3", "tasks": []}, b""),
            ("a", shared, b""),
            ("b", shared, b""),
            ("a", {"op": "copied", "task": 9}, b"\x02" * 8),
        ]
        server._route(out)
        got_a, got_b = frames(ends["a"]), frames(ends["b"])
        assert [h.get("op") for h, _ in got_a] == [
            kp.BATCH_OP,
            "gen_sources",
            "copied",
        ]  # (order kept)
        batch, payload = got_a[0]
        assert [m["op"] for m in batch["msgs"]] == ["landed", "pull"] and batch["lens"] == [0, 16]
        assert payload == b"\x01" * 16 and got_a[2][1] == b"\x02" * 8
        assert [h.get("op") for h, _ in got_b] == [
            "landed",
            "landed",
            "gen_sources",
        ]  # (b takes none)
        c = server.counts
        assert (c["messages_out"], c["frames_out"], c["batch_frames"], c["frames_shared"]) == (
            7,
            6,
            1,
            1,
        )
        assert c["send_calls"] == 2  # (one write a link: a's three frames, b's three)
        assert (
            not server._conns["a"].out and not server._conns["a"].writing
        )  # (all on the link: nothing waits)
    finally:
        server.close()


class _Broadcast(_Peers):
    """A stand-in directory whose peer_gone tells every other peer (as the directory's own does: releases, notes)."""

    def peer_gone(self, peer):
        self.peers.pop(peer, None)
        return [(other, {"op": "gone", "peer": peer}, b"") for other in sorted(self.peers)]


def test_links_closing_in_a_cascade_inside_one_route_leave_the_rest_delivered():
    """A write that failed closed its link, the peer_gone it routed closed another inside that
    route, and the outer loop's next link was gone from `_conns` -- a KeyError killed the directory at the run's end.
    Three links broken at once in one handling's output: the directory lives, the closed links' messages are counted
    undeliverable, the live one gets its own and every gone notice."""
    d = _Broadcast({p: {} for p in ("a", "b", "c", "d")})
    server = kd.DirectoryServer(
        d, "127.0.0.1", 0, log=lambda line: None, stats_s=60.0, batch_frames=True
    )
    try:
        ends = {}
        for peer in ("a", "b", "c", "d"):
            mine, theirs = socket.socketpair()
            mine.setblocking(False)
            server._conns[peer] = kd._Conn(mine, peer)
            ends[peer] = theirs
        for peer in ("a", "b", "c"):
            ends[peer].close()  # (their writes fail: EPIPE)
        server._route(
            [(p, {"op": "landed", "rid": f"r-{p}", "tasks": []}, b"") for p in ("a", "b", "c", "d")]
        )
        assert set(server._conns) == {"d"} and server.counts["closed"] == 3
        got = frames(ends["d"])
        assert [h.get("op") for h, _ in got].count("gone") == 3 and ("landed", "r-d") in [
            (h.get("op"), h.get("rid")) for h, _ in got
        ]
        assert server.counts["undeliverable"] >= 1
    finally:
        server.close()


def test_the_client_takes_a_batch_frame_apart_in_order():
    pushes = []
    cl = kc.DirectoryClient.__new__(kc.DirectoryClient)
    cl.on_message = lambda msg, payload: pushes.append((msg["op"], payload))
    cl.counts = dict.fromkeys(
        ("pushes", "push_errors", "answers", "late_answers", "batch_frames"), 0
    )
    cl._lock, cl._calls, cl._abandoned = threading.Lock(), {}, {}
    cl._dispatch_batch(
        {
            "op": kp.BATCH_OP,
            "msgs": [{"op": "landed"}, {"op": "pull"}, {"op": "copied"}],
            "lens": [0, 3, 2],
        },
        b"abcde",
    )
    assert pushes == [("landed", b""), ("pull", b"abc"), ("copied", b"de")]
    assert cl.counts["batch_frames"] == 1 and cl.counts["pushes"] == 3


class _Echo:
    """A stand-in directory behind the real server: hello answered ok (its info kept, batch_frames too); a lookup
    answered after two pushes to the same link -- three messages of one handling."""

    def __init__(self):
        self.peers, self.stats_sliced, self.stats_every_s, self._line = {}, False, 3600.0, None

    def handle(self, msg, payload=b""):
        peer = msg["peer"]
        reply = {"re": msg["seq"], "status": kp.OK, "peer": peer}
        if msg["op"] == "hello":
            self.peers[peer] = {"batch_frames": bool(msg.get("batch_frames"))}
            return [(peer, reply, b"")]
        return [
            (peer, {"op": "landed", "rid": "r1", "tasks": []}, b""),
            (peer, {"op": "pull", "task": 1}, b"xy"),
            (peer, dict(reply, resume=8), b""),
        ]

    def tick(self, now=None):
        return []

    def peer_gone(self, peer):
        return []

    def stats_line(self):
        return None

    def _took(self, key, dt):
        pass


def test_a_real_client_gets_one_handlings_messages_in_one_frame_in_order():
    d = _Echo()
    server = kd.DirectoryServer(
        d, "127.0.0.1", 0, log=lambda line: None, tick_s=3600.0, stats_s=3600.0, batch_frames=True
    )
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    pushes = []
    try:
        cl = kc.DirectoryClient(
            server.address, "ctx", "m0", lambda m, p: pushes.append((m["op"], p)), fingerprint=FP
        )
        try:
            answer = cl.request("lookup", rid="r1")
            assert answer["status"] == kp.OK and answer["resume"] == 8
            deadline = time.monotonic() + 5.0
            while len(pushes) < 2 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert pushes == [("landed", b""), ("pull", b"xy")]
            assert cl.counts["batch_frames"] == 1 and server.counts["batch_frames"] == 1
        finally:
            cl.close()
    finally:
        server.stop()
        th.join(5)
        assert not th.is_alive()


def test_off_by_default_every_message_is_its_own_frame_and_send():
    """batch_frames off (the default): the same output -- a frame a message, a send a frame, as before; the peer's
    batch_frames at its hello changes nothing."""
    d = _Peers({"a": {"batch_frames": True}})
    server = kd.DirectoryServer(d, "127.0.0.1", 0, log=lambda line: None, stats_s=60.0)
    try:
        mine, theirs = socket.socketpair()
        mine.setblocking(False)
        server._conns["a"] = kd._Conn(mine, "a")
        server._route(
            [
                ("a", {"op": "landed", "rid": "r1", "tasks": []}, b""),
                ("a", {"op": "pull", "task": 7}, b"xy"),
            ]
        )
        got = frames(theirs)
        assert [h.get("op") for h, _ in got] == ["landed", "pull"] and got[1][1] == b"xy"
        assert (
            server.counts["frames_out"],
            server.counts["batch_frames"],
            server.counts["send_calls"],
        ) == (2, 0, 2)
    finally:
        server.close()
