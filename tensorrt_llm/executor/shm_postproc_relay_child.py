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
"""Isolated OS subprocess for Rank-0 postproc_queues ZMQ I/O.

Reads pre-framed payloads from ``tensorrt_llm.bindings.internal.r0_nogil.ShmRingReader``
under its own GIL and forwards them over HMAC-SHA256-authenticated ZMQ PAIR sockets
compatible with ``ZeroMqQueue``. Monitors a parent-liveness pipe so an abruptly killed
parent triggers clean socket and IPC-directory teardown.
"""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import json
import os
import pickle  # nosec B403
import select
import signal
import struct
import sys
import tempfile
import time

import zmq

KIND_PACKED_NO_FP = 0
KIND_RAW_ZMQ_WIRE = 1
KIND_QUIT_WID = 3
KIND_SHUTDOWN_ALL = 4

# Exact Python pickle protocol-5 opcodes to construct:
#   [tensorrt_llm.executor.postproc_worker._reconstruct_packed_delivery(raw_i, None), ...]
_P5_HEAD = b"\x80\x05\x95"
_MOD_B = b"tensorrt_llm.executor.postproc_worker"
_FN_B = b"_reconstruct_packed_delivery"
_P5_GLOBAL_FUNC = (
    bytes([0x8C, len(_MOD_B)]) + _MOD_B + bytes([0x8C, len(_FN_B)]) + _FN_B + b"\x93\x94"
)
_P5_QUIT_WIRE = pickle.dumps([None], protocol=5)


def encode_packed_no_fp_list(chunks: list[bytes]) -> bytes:
    """Encode ``[PackedPostprocDelivery(c, None) for c in chunks]`` in pickle protocol 5."""
    parts = [b"]\x94("]  # EMPTY_LIST, MEMOIZE (memo[0]=list), MARK
    for idx, raw in enumerate(chunks):
        if idx == 0:
            parts.append(_P5_GLOBAL_FUNC)  # memo[1] = _reconstruct_packed_delivery
        else:
            parts.append(b"h\x01")  # BINGET 1
        n = len(raw)
        if n < 256:
            parts.append(b"C" + bytes([n]) + raw)
        elif n < (1 << 32):
            parts.append(b"B" + struct.pack("<I", n) + raw)
        else:
            parts.append(b"\x8e" + struct.pack("<Q", n) + raw)
        parts.append(b"N\x86R")  # NONE, TUPLE2, REDUCE
    parts.append(b"e.")  # APPENDS, STOP
    body = b"".join(parts)
    return _P5_HEAD + struct.pack("<Q", len(body)) + body


_PR_SET_PDEATHSIG = 1
_SOCKET_SNDHWM = 4096
_SOCKET_SNDTIMEO_MS = 100
_PEER_SEND_DEADLINE_S = 10.0


def _set_pdeathsig_best_effort() -> None:
    """Ask the Linux kernel to send SIGTERM if our parent process exits."""
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
    except Exception:
        pass


def _parent_pipe_closed(alive_fd: int | None) -> bool:
    if alive_fd is None:
        return False
    try:
        poller = select.poll()
        poller.register(alive_fd, select.POLLIN | select.POLLHUP | select.POLLERR)
        events = poller.poll(0)
        if events:
            _, mask = events[0]
            if mask & (select.POLLHUP | select.POLLERR):
                return True
            if mask & select.POLLIN:
                data = os.read(alive_fd, 64)
                return len(data) == 0
    except OSError:
        return True
    return False


def _send_with_optional_hmac(
    sock: zmq.Socket,
    wire: bytes,
    hmac_key: bytes | None,
    *,
    wid: int,
    dead_wids: set[int],
    alive_fd: int | None,
    reader: object | None,
) -> bool:
    if wid in dead_wids:
        return False
    payload = (
        wire + hmac.new(hmac_key, wire, hashlib.sha256).digest() if hmac_key is not None else wire
    )
    try:
        sock.send(payload, flags=zmq.NOBLOCK)
        return True
    except zmq.Again:
        pass

    deadline = time.monotonic() + _PEER_SEND_DEADLINE_S
    while time.monotonic() < deadline:
        if _parent_pipe_closed(alive_fd):
            return False
        if reader is not None and getattr(reader, "is_closed_and_empty", lambda: False)():
            return False
        try:
            sock.send(payload)
            return True
        except zmq.Again:
            continue
        except zmq.ZMQError:
            dead_wids.add(wid)
            return False
    dead_wids.add(wid)
    print(
        f"[shm_postproc_relay_child] PostprocWorker lane {wid} stalled for "
        f">{_PEER_SEND_DEADLINE_S:.1f}s; marking lane dead to protect peer workers.",
        file=sys.stderr,
        flush=True,
    )
    return False


def main() -> None:
    cfg = json.loads(sys.argv[1])
    shm_name = cfg["shm_name"]
    num_workers = int(cfg["num_workers"])
    bind_tcp = bool(cfg["bind_tcp"])
    use_hmac = bool(cfg["use_hmac"])
    ready_fd = int(cfg["ready_fd"])
    parent_alive_fd = cfg.get("parent_alive_fd")
    if parent_alive_fd is not None:
        parent_alive_fd = int(parent_alive_fd)

    def _on_signal(_signum: int, _frame: object) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    _set_pdeathsig_best_effort()

    ipc_dir: tempfile.TemporaryDirectory[str] | None = None
    zctx: zmq.Context | None = None
    socks: list[zmq.Socket] = []
    dead_wids: set[int] = set()
    reader = None

    try:
        from tensorrt_llm.bindings.internal.r0_nogil import ShmRingReader

        zctx = zmq.Context(io_threads=2)
        hmac_keys: list[bytes | None] = []
        addrs: list[list[str | None]] = []
        if not bind_tcp:
            ipc_dir = tempfile.TemporaryDirectory(prefix="trtllm_r0pp_")

        for i in range(num_workers):
            sock = zctx.socket(zmq.PAIR)
            sock.setsockopt(zmq.SNDHWM, _SOCKET_SNDHWM)
            sock.setsockopt(zmq.SNDTIMEO, _SOCKET_SNDTIMEO_MS)
            sock.setsockopt(zmq.LINGER, 1000)
            if bind_tcp:
                sock.bind("tcp://0.0.0.0:*")
                ep = sock.getsockopt_string(zmq.LAST_ENDPOINT)
            else:
                assert ipc_dir is not None
                ep = f"ipc://{os.path.join(ipc_dir.name, f'ppw_{i}.ipc')}"
                sock.bind(ep)
            hk = os.urandom(32) if use_hmac else None
            socks.append(sock)
            hmac_keys.append(hk)
            addrs.append([ep, hk.hex() if hk is not None else None])

        reader = ShmRingReader(shm_name)
        os.write(ready_fd, (json.dumps({"status": "OK", "addrs": addrs}) + "\n").encode("utf-8"))
        os.close(ready_fd)
        ready_fd = -1

        while True:
            recs = reader.pop_batch(64, 50)
            if not recs:
                if reader.is_closed_and_empty() or _parent_pipe_closed(parent_alive_fd):
                    break
                continue

            # Preserve strict per-wid FIFO ordering while coalescing consecutive KIND_PACKED_NO_FP.
            pending_no_fp: dict[int, list[bytes]] = {}
            stop_all = False

            def flush_wid(w: int) -> None:
                chunks = pending_no_fp.pop(w, None)
                if chunks:
                    _send_with_optional_hmac(
                        socks[w],
                        encode_packed_no_fp_list(chunks),
                        hmac_keys[w],
                        wid=w,
                        dead_wids=dead_wids,
                        alive_fd=parent_alive_fd,
                        reader=reader,
                    )

            for wid, kind, b1, _b2 in recs:
                if kind == KIND_PACKED_NO_FP:
                    pending_no_fp.setdefault(wid, []).append(b1)
                elif kind == KIND_RAW_ZMQ_WIRE:
                    flush_wid(wid)
                    _send_with_optional_hmac(
                        socks[wid],
                        b1,
                        hmac_keys[wid],
                        wid=wid,
                        dead_wids=dead_wids,
                        alive_fd=parent_alive_fd,
                        reader=reader,
                    )
                elif kind == KIND_QUIT_WID:
                    flush_wid(wid)
                    _send_with_optional_hmac(
                        socks[wid],
                        _P5_QUIT_WIRE,
                        hmac_keys[wid],
                        wid=wid,
                        dead_wids=dead_wids,
                        alive_fd=parent_alive_fd,
                        reader=reader,
                    )
                elif kind == KIND_SHUTDOWN_ALL:
                    stop_all = True
            for w in list(pending_no_fp.keys()):
                flush_wid(w)
            if stop_all:
                break
    except Exception as exc:
        if ready_fd >= 0:
            try:
                err_payload = json.dumps({"status": "ERR", "error": str(exc)}) + "\n"
                os.write(ready_fd, err_payload.encode("utf-8"))
            except OSError:
                pass
        raise
    finally:
        if ready_fd >= 0:
            try:
                os.close(ready_fd)
            except OSError:
                pass
        if parent_alive_fd is not None:
            try:
                os.close(parent_alive_fd)
            except OSError:
                pass
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass
        for sock in socks:
            try:
                sock.close()
            except Exception:
                pass
        if zctx is not None:
            try:
                zctx.term()
            except Exception:
                pass
        if ipc_dir is not None:
            ipc_dir.cleanup()


if __name__ == "__main__":
    main()
