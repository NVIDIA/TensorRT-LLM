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
"""Opt-in isolated subprocess + POSIX SHM ring relay for Rank-0 postproc queues."""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import hmac
import itertools
import json
import os
import pickle  # nosec B403
import secrets
import select
import selectors
import signal
import subprocess  # nosec B404
import sys
import tempfile
import threading
import time
import weakref
from collections import deque
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import zmq

SHM_POSTPROC_RELAY_ENV = "TRTLLM_SHM_POSTPROC_RELAY"
SHM_POSTPROC_RELAY_CAPACITY_MB_ENV = "TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB"
_MPI_PREFIXES = tuple(
    "OMPI_ PMIX_ PMI_ MPI_ I_MPI_ HYDRA_ SLURM_ UCX_ PRTE_ TLLM_SPAWN_PROXY_PROCESS".split()
)
KIND_RAW_ZMQ_WIRE, KIND_QUIT_WID, KIND_SHUTDOWN_ALL = 1, 3, 4
_QUIT_WIRE = pickle.dumps([None], protocol=pickle.HIGHEST_PROTOCOL)
_MAX_LANE_PENDING_BYTES, _GRACEFUL_DRAIN_S = 32 * 1024 * 1024, 5.0
_SHM_SEQ, _LIVE_LOCK = itertools.count(1), threading.Lock()
_LIVE_RES: list[SimpleNamespace] = []


def is_shm_postproc_relay_enabled() -> bool:
    return os.environ.get(SHM_POSTPROC_RELAY_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def get_shm_postproc_relay_capacity_mb() -> int:
    cap = int(os.environ.get(SHM_POSTPROC_RELAY_CAPACITY_MB_ENV, "64").strip() or "64")
    if not (1 <= cap <= 2048):
        raise ValueError(f"{SHM_POSTPROC_RELAY_CAPACITY_MB_ENV} must be in [1, 2048], got {cap}")
    return cap


def load_shm_ring() -> Any:
    try:
        from tensorrt_llm.bindings.internal import shm_ring as mod
    except ImportError:
        return None
    return mod


def _close_wfds_after_fork() -> None:
    try:
        for res in _LIVE_RES:
            if res.alive_wfd is not None:
                with suppress(OSError):
                    os.close(res.alive_wfd)
                res.alive_wfd = None
        _LIVE_RES.clear()
    finally:
        _LIVE_LOCK.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_LIVE_LOCK.acquire,
        after_in_parent=_LIVE_LOCK.release,
        after_in_child=_close_wfds_after_fork,
    )


class RelayLaneFaultError(RuntimeError):
    def __init__(self, wid: int, failed_requests: Sequence[tuple[int, int]] = ()) -> None:
        super().__init__(f"ShmPostprocRelay lane {wid} faulted")
        self.wid, self.failed_requests = wid, tuple(failed_requests)


class ShmProxyQueue:
    def __init__(
        self, wid: int, address: tuple[str, bytes | None], relay: ShmPostprocRelay
    ) -> None:
        self._wid, self.address, self.relay = int(wid), address, relay

    def put(self, obj: Any) -> None:
        self.relay.send_quit(self._wid) if obj is None else self.relay.send_generic(self._wid, obj)

    def close(self) -> None:
        self.relay.close()


def _finalize_relay(res: SimpleNamespace) -> None:
    if res.closed:
        return
    res.closed = True
    with suppress(Exception):
        res.writer.push_frame(0, KIND_SHUTDOWN_ALL, b"", 0, 500)
        res.writer.close(unlink_shm=False)
    with _LIVE_LOCK:
        with suppress(OSError):
            if res.alive_wfd is not None:
                os.close(res.alive_wfd)
        res.alive_wfd = None
        with suppress(ValueError):
            _LIVE_RES.remove(res)
    if res.proc is not None:
        for fn, t in ((None, 5.0), (res.proc.terminate, 2.0), (res.proc.kill, 2.0)):
            if res.proc.poll() is not None:
                break
            with suppress(OSError, subprocess.TimeoutExpired):
                if fn:
                    fn()
                res.proc.wait(timeout=t)
    for obj in (*res.error_queues,):
        with suppress(Exception):
            obj.close()
    res.error_queues.clear()
    with suppress(Exception):
        res.writer.close(unlink_shm=True)


class ShmPostprocRelay:
    """Manages a C++ POSIX SHM ring writer and an isolated ZMQ relay subprocess."""

    def __init__(
        self,
        num_workers: int,
        capacity_mb: int = 64,
        startup_timeout_s: float = 30.0,
        *,
        proxy_result_addrs: Sequence[tuple[str, bytes | None]] | None = None,
        push_timeout_ms: int = 5000,
        lane_stall_timeout_s: float = 10.0,
        socket_sndhwm: int = 4096,
    ) -> None:
        ext = load_shm_ring()
        if ext is None:
            raise RuntimeError("tensorrt_llm.bindings.internal.shm_ring is unavailable")
        if not (1 <= num_workers <= int(getattr(ext, "MAX_TRACKED_LANES", 64))) or not (
            1 <= capacity_mb <= 2048
        ):
            raise ValueError(f"Invalid relay config: workers={num_workers}, cap_mb={capacity_mb}")
        n = int(num_workers)
        self._num_workers, self._push_timeout_ms = n, int(push_timeout_ms)
        self._proxy_addrs = list(proxy_result_addrs or ())
        self.shm_name = f"/trtllm_r0pp_{os.getpid()}_{next(_SHM_SEQ)}_{secrets.token_hex(4)}"
        w = ext.ShmRing(self.shm_name, int(capacity_mb) * 1024 * 1024)
        self._res = SimpleNamespace(
            writer=w, proc=None, alive_wfd=None, error_queues=[], closed=False
        )
        self._lock, self._lane_seq = threading.Lock(), [0] * n
        self._in_flight: list[deque[tuple[int, list[tuple[int, int]]]]] = [
            deque() for _ in range(n)
        ]
        self._faulted, self._reported_cids = set(), set()
        self._finalizer: weakref.finalize | None = None

        rfd = wfd = alive_rfd = -1
        try:
            (rfd, wfd), (alive_rfd, alive_wfd) = os.pipe(), os.pipe()
            with _LIVE_LOCK:
                self._res.alive_wfd = alive_wfd
                _LIVE_RES.append(self._res)
            env = {k: v for k, v in os.environ.items() if not k.startswith(_MPI_PREFIXES)}
            env.update(CUDA_VISIBLE_DEVICES="", TLLM_DISABLE_MPI="1", TRT_LLM_NO_LIB_INIT="1")
            cfg = json.dumps(
                [self.shm_name, n, wfd, alive_rfd, int(socket_sndhwm), float(lane_stall_timeout_s)]
            )
            cmd = [sys.executable, "-P", "-u", str(Path(__file__).resolve()), cfg]
            self._res.proc = subprocess.Popen(
                cmd, pass_fds=(wfd, alive_rfd), env=env, close_fds=True
            )
            os.close(wfd)
            os.close(alive_rfd)
            wfd = alive_rfd = -1
            buf = b""
            with selectors.DefaultSelector() as sel:
                sel.register(rfd, selectors.EVENT_READ)
                while b"\n" not in buf:
                    if not sel.select(timeout=startup_timeout_s):
                        raise TimeoutError(f"relay child timed out after {startup_timeout_s}s")
                    if not (data := os.read(rfd, 4096)):
                        break
                    buf += data
            msg = json.loads((buf.split(b"\n", 1)[0] or b"{}").decode("utf-8"))
            if msg.get("status") != "OK":
                raise RuntimeError(f"relay child failed (rc={self._res.proc.poll()}): {msg}")
            w.unlink_shm()
            self.addresses = [(ep, bytes.fromhex(hk) if hk else None) for ep, hk in msg["addrs"]]
        except Exception:
            self.close()
            raise
        finally:
            for fd in (rfd, wfd, alive_rfd):
                with suppress(OSError):
                    if fd >= 0:
                        os.close(fd)

        self.child_pid: int | None = self._res.proc.pid if self._res.proc else None
        self._finalizer = weakref.finalize(self, _finalize_relay, self._res)
        atexit.register(self._finalizer)
        self.proxy_queues = [ShmProxyQueue(i, addr, self) for i, addr in enumerate(self.addresses)]

    @property
    def faulted_lanes(self) -> set[int]:
        m = 0 if self._res.closed else int(self._res.writer.faulted_mask())
        return {w for w in range(self._num_workers) if (m >> w) & 1} | self._faulted

    def _drain_undelivered(self, wid: int) -> list[tuple[int, int]]:
        acked, q = int(self._res.writer.lane_ack_seq(wid)), self._in_flight[wid]
        while q and q[0][0] <= acked:
            q.popleft()
        reqs = [p for _, ps in q for p in ps]
        q.clear()
        return reqs

    def poll_new_faults(self) -> list[tuple[int, list[tuple[int, int]]]]:
        if self._res.closed or not (m := int(self._res.writer.faulted_mask())):
            return []
        with self._lock:
            out = [
                (w, self._drain_undelivered(w))
                for w in range(self._num_workers)
                if ((m >> w) & 1) and w not in self._faulted
            ]
            self._faulted.update(w for w, _ in out)
            return out

    def _check_alive(self) -> None:
        if self._res.closed:
            raise RuntimeError("ShmPostprocRelay is closed")
        if self._res.proc is not None and (rc := self._res.proc.poll()) is not None:
            raise RuntimeError(f"shm_postproc_relay child exited unexpectedly (rc={rc})")

    def _faulted_locked(self, wid: int) -> bool:
        if wid in self._faulted or ((int(self._res.writer.faulted_mask()) >> wid) & 1):
            self._faulted.add(wid)
            return True
        return False

    def send_generic(self, wid: int, obj: Any) -> None:
        self._check_alive()
        batch = obj if isinstance(obj, list) else [obj]
        wire = pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL)
        pairs = [
            (c, r if type(r) is int else -1)
            for x in batch
            for rsp in (getattr(x, "rsp", x),)
            if type(c := getattr(rsp, "client_id", None)) is int
            for r in (getattr(rsp, "request_id", -1),)
        ]
        with self._lock:
            if self._faulted_locked(wid):
                raise RelayLaneFaultError(wid, self._drain_undelivered(wid))
            acked, q = int(self._res.writer.lane_ack_seq(wid)), self._in_flight[wid]
            while q and q[0][0] <= acked:
                q.popleft()
            seq = self._lane_seq[wid] + 1
            if self._res.writer.push_frame(
                wid, KIND_RAW_ZMQ_WIRE, wire, seq, self._push_timeout_ms
            ):
                self._lane_seq[wid] = seq
                if pairs:
                    q.append((seq, pairs))
                return
        self._check_alive()
        with self._lock:
            if self._faulted_locked(wid):
                raise RelayLaneFaultError(wid, self._drain_undelivered(wid))
        raise RuntimeError(f"ShmPostprocRelay push failed (wid={wid}, len={len(wire)})")

    def send_quit(self, wid: int) -> bool:
        with self._lock:
            return not (self._res.closed or self._faulted_locked(wid)) and bool(
                self._res.writer.push_frame(wid, KIND_QUIT_WID, b"", 0, self._push_timeout_ms)
            )

    def close(self) -> None:
        if self._finalizer is not None:
            atexit.unregister(self._finalizer)
            self._finalizer.detach()
        with self._lock:
            _finalize_relay(self._res)


def handle_relay_lane_fault(
    worker: Any,
    relay: ShmPostprocRelay | None,
    wid: int,
    failed_requests: Sequence[tuple[int, int]],
    rsp_batch: list[Any],
) -> None:
    from tensorrt_llm.logger import logger

    from .ipc import IpcQueue
    from .utils import ErrorResponse, bucket_responses_by_frontend

    n = worker.postproc_config.num_postprocess_workers
    reported = relay._reported_cids if relay is not None else set()
    affected = dict(failed_requests)
    for cid in list(worker._results):
        if (cid % n) == wid:
            affected.setdefault(cid, worker._client_id_to_request_id.get(cid, -1))
    errors = []
    for cid, rid in affected.items():
        if cid not in reported:
            reported.add(cid)
            if cid in worker._results:
                worker._refused_client_ids.add(cid)
                with suppress(Exception):
                    if callable(fn := getattr(worker, "abort_request", None)):
                        fn(cid)
                worker._pop_result(cid)
            errors.append(
                ErrorResponse(cid, f"Postprocess worker lane {wid} stalled or failed", rid)
            )
    if len(reported) > 4096:
        reported.clear()
    if not errors:
        return
    logger.error(f"Isolated SHM postproc lane {wid} fault; failing {len(errors)} request(s)")
    if worker.frontend_result_queues is not None or worker.result_queue is not None:
        rsp_batch.extend(errors)
    elif relay is not None and relay._proxy_addrs and not relay._res.closed:
        qs = relay._res.error_queues
        if not qs:
            qs[:] = [
                IpcQueue(a, is_server=False, socket_type=zmq.PUSH, name=f"shm_err_{i}")
                for i, a in enumerate(relay._proxy_addrs)
            ]
        for q, sub in zip(
            qs, [errors] if len(qs) == 1 else bucket_responses_by_frontend(errors, len(qs))
        ):
            if sub:
                q.put(sub)
    elif (err_q := getattr(worker, "_error_queue", None)) is not None:
        err_q.put(RelayLaneFaultError(wid, list(affected.items())))


def _run_child(cfg: list[Any]) -> None:
    shm_name, num_workers, ready_fd, alive_fd, sndhwm, stall_s = cfg
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: sys.exit(0))
    if sys.platform == "linux":
        with suppress(OSError, AttributeError):
            ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)

    ipc_dir, zctx, lanes = None, None, []
    reader: Any = None

    def fault_lane(wid: int) -> None:
        ln = lanes[wid]  # [sock_or_None, hmac_key, pending_deque, pending_bytes, stall_since]
        if ln[0] is not None:
            with suppress(zmq.ZMQError):
                ln[0].setsockopt(zmq.LINGER, 0)
                ln[0].close()
            ln[0], ln[3], ln[4] = None, 0, None
            ln[2].clear()
            reader.mark_lane_faulted(wid)

    def drain_lane(wid: int, now: float) -> None:
        ln = lanes[wid]
        if ln[0] is None or not ln[2]:
            return
        progressed = False
        while ln[2]:
            seq, payload = ln[2][0]
            try:
                ln[0].send(payload, flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            except zmq.ZMQError:
                return fault_lane(wid)
            ln[2].popleft()
            ln[3] -= len(payload)
            if seq > 0:
                reader.ack_lane(wid, seq)
            progressed = True
        ln[4] = None if not ln[2] else (now if progressed or ln[4] is None else ln[4])
        if ln[4] is not None and (now - ln[4]) >= stall_s:
            fault_lane(wid)

    try:
        from tensorrt_llm.bindings.internal.shm_ring import ShmRing

        zctx, ipc_dir = (
            zmq.Context(io_threads=2),
            tempfile.TemporaryDirectory(prefix="trtllm_r0pp_"),
        )
        os.chmod(ipc_dir.name, 0o700)
        addrs = []
        for i in range(num_workers):
            s = zctx.socket(zmq.PAIR)
            s.setsockopt(zmq.SNDHWM, int(sndhwm))
            s.setsockopt(zmq.LINGER, 1000)
            ep, hk = f"ipc://{ipc_dir.name}/ppw_{i}.ipc", os.urandom(32)
            s.bind(ep)
            lanes.append([s, hk, deque(), 0, None])
            addrs.append([ep, hk.hex()])
        reader = ShmRing(str(shm_name), 0)
        reader.unlink_shm()
        os.write(ready_fd, (json.dumps({"status": "OK", "addrs": addrs}) + "\n").encode())
        os.close(ready_fd)
        ready_fd = -1

        drain_end: float | None = None
        pending: list[Any] = []
        while True:
            recs = reader.pop_batch(64, 0 if pending else 50) if drain_end is None else []
            now = time.monotonic()
            for wid, kind, seq, data in recs:
                if kind == KIND_SHUTDOWN_ALL:
                    drain_end = now + _GRACEFUL_DRAIN_S
                elif 0 <= wid < num_workers and kind in (KIND_RAW_ZMQ_WIRE, KIND_QUIT_WID):
                    ln = lanes[wid]
                    if ln[0] is not None:
                        raw = data if kind == KIND_RAW_ZMQ_WIRE else _QUIT_WIRE
                        pl = raw + hmac.new(ln[1], raw, hashlib.sha256).digest()
                        ln[2].append((seq if kind == KIND_RAW_ZMQ_WIRE else 0, pl))
                        ln[3] += len(pl)
                        drain_lane(wid, now)
                        if ln[0] is not None and ln[3] > _MAX_LANE_PENDING_BYTES:
                            fault_lane(wid)
            if drain_end is None and reader.is_closed_and_empty():
                drain_end = now + _GRACEFUL_DRAIN_S
            if drain_end is None and not recs:
                try:
                    if select.select([alive_fd], [], [], 0)[0] and not os.read(alive_fd, 64):
                        break
                except OSError:
                    break
            now = time.monotonic()
            for wid in range(num_workers):
                drain_lane(wid, now)
            pending = [ln[0] for ln in lanes if ln[0] is not None and ln[2]]
            if drain_end is not None and (not pending or now >= drain_end):
                for wid in range(num_workers):
                    if lanes[wid][0] is not None and lanes[wid][2]:
                        fault_lane(wid)
                break
            if not recs and pending:
                poller = zmq.Poller()
                for s in pending:
                    poller.register(s, zmq.POLLOUT)
                poller.poll(20 if drain_end is not None else 5)
    except Exception as exc:
        if ready_fd >= 0:
            with suppress(OSError):
                os.write(ready_fd, f'{{"status":"ERR","error":{json.dumps(str(exc))}}}\n'.encode())
        raise
    finally:
        for fd in (ready_fd, alive_fd):
            with suppress(OSError):
                if fd >= 0:
                    os.close(fd)
        for obj in (reader, *(ln[0] for ln in lanes)):
            with suppress(Exception):
                obj.close()
        with suppress(Exception):
            zctx.term()
        if ipc_dir is not None:
            ipc_dir.cleanup()


if __name__ == "__main__":
    _run_child(json.loads(sys.argv[1]))
