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
"""A rank's or a mover's connection to the pool's directory (spec M1 item 5): one TCP connection per process role,
TCP_NODELAY, `protocol.FRAME` frames, a receiver thread.

- `send(op, payload, **fields)`: one-way, never blocks on an answer and never raises (False when the link is down:
  callers sit on executor or copy threads).
- `request(op, payload, timeout=, **fields)`: a call with an answer, returned as a dict with `status` (and the answer's
  payload under "payload"). `ok` / `wait` / `gone` / `refused` come from the directory; `unknown` means the directory
  did not answer in time or the link broke -- it is never "absent" (I5): the caller retries, admits the request a
  round later or recomputes, and counts it (`counts["unknown_timeout"]`, `counts["unknown_closed"]`).
- `request_async(op, payload, callback=, timeout=, **fields)`: the same, answered on the receiver thread (the context
  loader thread's `bind`: the executor thread only queues it).
- A call whose caller stopped waiting (timed out, `cancel`) can still be answered. Such a late answer is handled at
  once on the receiver thread, as a lease link does with a late lease: a
  `bind` grant is returned with `load_done` (its read counts would otherwise pin grains), a `precopy_plan` is
  reported `copied` as failed, then drained in a second message (the directory reads `drained` before `failed`, so
  one message would leave the grains quarantined): its grains are free again, its segments planned again.
- Messages the directory sends unasked (`hello` with new arena exports, `landed` to a generation rank, `copied` to a
  mover, `drop_ok`) go to `on_message(msg, payload)` on the receiver thread.

`connect(address, role, machine, on_message, **hello)` is the integration contract (mover.py `_directory_link`):
`address` is "host:port" or the directory's address file (TRTLLM_KV_POOL_DIRECTORY), waited for while it does not
exist yet; `hello` fields (fingerprint, layout, export, numa, instance, rank, name) go into the `hello`. A refused
hello (another layout fingerprint, a second arena export) raises `DirectoryRefused`.

Imports nothing outside this package (the mover loads it by path, without tensorrt_llm).
"""

import itertools
import json
import os
import socket
import sys
import threading
import time
from typing import Callable, Dict, Optional, Tuple

from .protocol import (
    BATCH_OP,
    FRAME,
    LARGE_FRAME_BYTES,
    MAX_HEADER,
    MAX_PAYLOAD,
    MESSAGES,
    OK,
    UNKNOWN,
    pack_frame,
)

__all__ = ["DirectoryClient", "DirectoryRefused", "connect", "resolve_address"]


def _say(text: str) -> None:
    print(f"[kv-pool client] {text}", file=sys.stderr, flush=True)


#: A frame of LARGE_FRAME_BYTES or more, and every hello -- a generation rank's carries its NIXL agent description,
#: 1.27 MB for a 188.9 GiB pool (measured; ~105 B per 32 MiB) -- goes out with a deadline of its
#: own (SEND_TIMEOUT_S, `_send_all`), the socket's 50 ms timeout (the receiver thread's tick) left as it is; a smaller
#: frame keeps the 50 ms (a directory that takes nothing of it for that long breaks the link). One run's gen hello was
#: refused "closed" at its start: the directory, busy packing the large frames of the start (its hello answers of up
#: to 20.8 MB, each source pushed to every mover), read nothing of the hello for over 50 ms.
SEND_TIMEOUT_S = 60.0

Answer = Dict[str, object]
Callback = Callable[[Answer], None]
OnMessage = Callable[[dict, bytes], None]


class DirectoryRefused(ConnectionError):
    """The directory refused this process at hello."""


def resolve_address(
    address: str, timeout_s: float = 30.0, sleep: Callable[[float], None] = time.sleep
) -> Tuple[str, int]:
    """(host, port) of "host:port", or of the address file at `address` (waited for up to `timeout_s`)."""
    address = str(address).strip()
    head, _, tail = address.rpartition(":")
    if head and tail.isdigit() and not os.path.exists(address):
        return head, int(tail)
    deadline = time.monotonic() + float(timeout_s)
    while True:
        try:
            with open(address) as f:
                text = f.read().strip()
            if text:
                head, _, tail = text.rpartition(":")
                return head, int(tail)
        except (FileNotFoundError, ValueError):
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError(f"no directory address in {address!r} after {timeout_s} s")
        sleep(0.05)


class _Call:
    __slots__ = ("op", "fields", "event", "answer", "callback", "deadline")

    def __init__(self, op: str, fields: dict, callback: Optional[Callback], deadline: float):
        self.op, self.fields, self.callback, self.deadline = op, fields, callback, deadline
        self.event = threading.Event()
        self.answer: Optional[Answer] = None


class DirectoryClient:
    def __init__(
        self,
        address: str,
        role: str,
        machine: str,
        on_message: Optional[OnMessage] = None,
        *,
        timeout_s: float = 5.0,
        connect_timeout_s: float = 30.0,
        **hello,
    ):
        self.timeout_s = float(timeout_s)
        self.on_message = on_message
        self.role, self.machine = str(role), str(machine)
        host, port = resolve_address(address, connect_timeout_s)
        self._sock = socket.create_connection((host, port), timeout=connect_timeout_s)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock.settimeout(0.05)  # the receiver wakes up to expire calls nobody answered
        self._send_lock = threading.Lock()
        self._lock = threading.Lock()
        self._calls: Dict[int, _Call] = {}
        self._abandoned: Dict[int, _Call] = {}
        self._seq = itertools.count(1)
        self.closed = False
        self.counts = dict.fromkeys(
            (
                "sent",
                "send_failed",
                "answers",
                "unknown_timeout",
                "unknown_closed",
                "late_answers",
                "grants_returned",
                "plans_returned",
                "pushes",
                "push_errors",
                "batch_frames",
            ),
            0,
        )
        self._reader = threading.Thread(
            target=self._read_loop, name="kvpool-directory-client", daemon=True
        )
        self._reader.start()
        hello.setdefault(
            "batch_frames", True
        )  # (this reader takes several messages in one frame: BATCH_OP)
        answer = self.request(
            "hello", role=self.role, machine=self.machine, timeout=connect_timeout_s, **hello
        )
        if answer.get("status") != OK:
            self.close()
            raise DirectoryRefused(
                f"the directory refused this {role} of {machine}: "
                f"{answer.get('error') or answer.get('why') or answer.get('status')}"
            )
        self.peer = answer.get("peer")
        self.hello = answer

    # ---- sending ----

    def _write(self, header: dict, payload: bytes) -> bool:
        if self.closed:
            self.counts["send_failed"] += 1
            return False
        frame = pack_frame(header, payload)
        big = len(frame) >= LARGE_FRAME_BYTES or header.get("op") == "hello"
        started = time.monotonic()
        try:
            with self._send_lock:
                if big:
                    self._send_all(frame, started + SEND_TIMEOUT_S)
                else:
                    self._sock.sendall(frame)
        except OSError as exc:
            self.counts["send_failed"] += 1
            if big:
                _say(
                    f"{self.role} of {self.machine}: a {len(frame)} B {header.get('op')} frame did not go out in "
                    f"{time.monotonic() - started:.2f} s ({type(exc).__name__}: {exc}): the link is closed"
                )
            self._broken()
            return False
        self.counts["sent"] += 1
        if len(frame) >= LARGE_FRAME_BYTES:
            _say(
                f"{self.role} of {self.machine}: sent a {len(frame)} B {header.get('op')} frame in "
                f"{time.monotonic() - started:.2f} s"
            )
        return True

    def _send_all(self, frame: bytes, deadline: float) -> None:
        """All of `frame` by `deadline` (monotonic): send() calls under the socket's own 50 ms timeout, each taking
        what the kernel takes or timing out with nothing taken -- the timeout the receiver thread's recv uses is never
        changed (one socket, one timeout, both threads). Raises socket.timeout past the deadline."""
        view = memoryview(frame)
        sent = 0
        while sent < len(view):
            try:
                sent += self._sock.send(view[sent:])
            except socket.timeout:
                if time.monotonic() >= deadline:
                    raise

    def send(self, op: str, payload: bytes = b"", **fields) -> bool:
        """One-way: True if it went out. Never raises on a dead directory (an unknown op is a programming error)."""
        if op not in MESSAGES:
            raise ValueError(f"unknown pool message {op!r}")
        return self._write({"op": op, **fields}, bytes(payload))

    def request_async(
        self,
        op: str,
        payload: bytes = b"",
        *,
        callback: Callback,
        timeout: Optional[float] = None,
        timeout_s: Optional[float] = None,
        **fields,
    ) -> int:
        """Ask; `callback(answer)` runs on the receiver thread with the directory's answer or, after `timeout`,
        {"status": "unknown", "why": "timeout"}. Returns the call's `seq` (for `cancel`)."""
        return self._call(op, payload, fields, callback, timeout_s if timeout is None else timeout)[
            0
        ]

    def request(
        self,
        op: str,
        payload: bytes = b"",
        *,
        timeout: Optional[float] = None,
        timeout_s: Optional[float] = None,
        **fields,
    ) -> Answer:
        """Ask and wait: the answer, or {"status": "unknown", "why": "timeout" | "closed"} -- never "absent".
        `timeout_s` is the same as `timeout` (ctx_side.DirectoryLink's spelling); neither is sent."""
        timeout = timeout_s if timeout is None else timeout
        seq, call = self._call(op, payload, fields, None, timeout)
        if call.event.wait(self.timeout_s if timeout is None else float(timeout)):
            return call.answer
        with self._lock:
            mine = self._calls.pop(seq, None) is not None
            if mine:
                self._abandoned[seq] = call
        if (
            not mine
        ):  # the receiver took the answer in the meantime: it is a moment away, never dropped
            call.event.wait()
            return call.answer
        return self._unknown("closed" if self.closed else "timeout")

    def _call(
        self,
        op: str,
        payload: bytes,
        fields: dict,
        callback: Optional[Callback],
        timeout: Optional[float],
    ) -> Tuple[int, "_Call"]:
        if op not in MESSAGES:
            raise ValueError(f"unknown pool message {op!r}")
        seq = next(self._seq)
        wait = self.timeout_s if timeout is None else float(timeout)
        call = _Call(op, dict(fields), callback, time.monotonic() + wait)
        with self._lock:
            self._calls[seq] = call
        if not self._write({"op": op, "seq": seq, **fields}, bytes(payload)):
            with self._lock:
                self._calls.pop(seq, None)
            self._finish(call, self._unknown("closed"))
        return seq, call

    def cancel(self, seq: int) -> None:
        """The caller no longer waits for call `seq`: a late answer is handled as described in the module doc."""
        with self._lock:
            call = self._calls.pop(seq, None)
            if call is not None:
                self._abandoned[seq] = call

    def _unknown(self, why: str) -> Answer:
        self.counts["unknown_closed" if why == "closed" else "unknown_timeout"] += 1
        return {"status": UNKNOWN, "why": why}

    # ---- receiving ----

    def _finish(self, call: _Call, answer: Answer) -> None:
        call.answer = answer
        call.event.set()
        if call.callback is not None:
            try:
                call.callback(answer)
            except Exception:  # noqa: BLE001 - the caller's bug must not kill the receiver
                self.counts["push_errors"] += 1

    def _late(self, call: _Call, answer: Answer) -> None:
        """An answer nobody waits for any more: give back what it granted."""
        self.counts["late_answers"] += 1
        if call.op == "bind" and answer.get("grant"):
            self.send(
                "load_done", rid=answer.get("rid", call.fields.get("rid")), grant=answer["grant"]
            )
            self.counts["grants_returned"] += 1
        elif call.op == "precopy_plan" and answer.get("tasks"):
            tids = [t[0] for t in answer["tasks"]]
            rid = answer.get("rid", call.fields.get("rid"))
            self.send(
                "copied", rid=rid, failed=tids
            )  # failed first: it quarantines the grains (I11) ...
            self.send(
                "copied", rid=rid, drained=tids
            )  # ... then nothing of this process writes them any more
            self.counts["plans_returned"] += 1

    def _dispatch_batch(self, msg: dict, payload: bytes) -> None:
        """Several messages in one frame (the directory's output of one handling to this link, BATCH_OP): each
        dispatched as the message it is, its payload its slice, in their order."""
        self.counts["batch_frames"] += 1
        off = 0
        for sub, n in zip(msg.get("msgs") or (), msg.get("lens") or ()):
            self._dispatch(sub, payload[off : off + int(n)])
            off += int(n)

    def _dispatch(self, msg: dict, payload: bytes) -> None:
        if "re" not in msg:
            self.counts["pushes"] += 1
            if self.on_message is not None:
                try:
                    self.on_message(msg, payload)
                except Exception:  # noqa: BLE001
                    self.counts["push_errors"] += 1
            return
        seq = int(msg["re"])
        answer = dict(msg)
        answer["payload"] = payload
        with self._lock:
            call = self._calls.pop(seq, None)
            late = self._abandoned.pop(seq, None) if call is None else None
        if call is not None:
            self.counts["answers"] += 1
            self._finish(call, answer)
        elif late is not None:
            self._late(late, answer)
        else:
            self.counts["late_answers"] += 1

    def _expire(self) -> None:
        now = time.monotonic()
        with self._lock:
            due = [
                (s, c)
                for s, c in self._calls.items()
                if c.callback is not None and c.deadline <= now
            ]
            for s, c in due:
                del self._calls[s]
                self._abandoned[s] = c
        for _, c in due:
            self._finish(c, self._unknown("timeout"))

    def _read_loop(self) -> None:
        buf = bytearray()
        while not self.closed:
            try:
                data = self._sock.recv(1 << 20)
            except socket.timeout:
                self._expire()
                continue
            except OSError:
                break
            if not data:
                break
            buf += data
            while len(buf) >= FRAME.size:
                hlen, plen = FRAME.unpack_from(buf)
                if hlen > MAX_HEADER or plen > MAX_PAYLOAD:
                    self._broken()
                    return
                end = FRAME.size + hlen + plen
                if len(buf) < end:
                    break
                msg = json.loads(bytes(buf[FRAME.size : FRAME.size + hlen]))
                payload = bytes(buf[FRAME.size + hlen : end])
                del buf[:end]
                if msg.get("op") == BATCH_OP:
                    self._dispatch_batch(msg, payload)
                else:
                    self._dispatch(msg, payload)
            self._expire()
        self._broken()

    def _broken(self) -> None:
        """The link is down: every waiting call gets "unknown" (never "absent")."""
        self.closed = True
        with self._lock:
            calls, self._calls = list(self._calls.values()), {}
        for c in calls:
            self._finish(c, self._unknown("closed"))

    def stats(self) -> Dict[str, int]:
        return dict(self.counts, waiting=len(self._calls), abandoned=len(self._abandoned))

    def close(self) -> None:
        self.closed = True
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._sock.close()
        if threading.current_thread() is not self._reader:
            self._reader.join(timeout=5.0)
        self._broken()


def connect(
    address: str, role: str, machine: str, on_message: Optional[OnMessage] = None, **hello
) -> DirectoryClient:
    """The integration contract: a connected, registered client whose `send(op, payload=b"", **fields)` never
    blocks on an answer."""
    return DirectoryClient(address, role, machine, on_message, **hello)
