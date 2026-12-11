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
import dataclasses
import hashlib
import hmac
import itertools
import json
import os
import pickle  # nosec B403
import secrets
import select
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
_MPI_PFX = tuple(
    "OMPI_ PMIX_ PMI_ MPI_ I_MPI_ HYDRA_ SLURM_ UCX_ PRTE_ TLLM_SPAWN_PROXY_PROCESS".split()
)
KIND_RAW_ZMQ_WIRE, KIND_QUIT_WID, KIND_SHUTDOWN_ALL = 1, 3, 4
_QUIT_WIRE = pickle.dumps([None], protocol=pickle.HIGHEST_PROTOCOL)
_MAX_LANE_PENDING_BYTES, _GRACEFUL_DRAIN_S = 32 * 1024 * 1024, 5.0
_MAX_RECENT_TERMINALS, _MAX_ERR_PUT_RETRIES = 256, 3
_SHM_SEQ, _LIVE_LOCK, _LIVE_RES = itertools.count(1), threading.Lock(), []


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


def _disarm_after_fork() -> None:
    try:
        for r in _LIVE_RES:
            r.closed, r.proc = True, None
            with suppress(OSError):
                if r.alive_wfd is not None:
                    os.close(r.alive_wfd)
            r.alive_wfd = None
            with suppress(Exception):
                r.writer.close(unlink_shm=False)
        _LIVE_RES.clear()
    finally:
        _LIVE_LOCK.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_LIVE_LOCK.acquire,
        after_in_parent=_LIVE_LOCK.release,
        after_in_child=_disarm_after_fork,
    )


class RelayLaneFaultError(RuntimeError):
    def __init__(self, wid: int, failed_requests: Sequence[tuple[int, int]] = ()) -> None:
        super().__init__(f"ShmPostprocRelay lane {wid} faulted")
        self.wid, self.failed_requests = wid, tuple(failed_requests)


class RelayOversizeFrameError(ValueError):
    """Raised when a single serialized item exceeds the POSIX SHM ring capacity."""

    def __init__(
        self,
        wid: int,
        failed_requests: Sequence[tuple[int, int]] = (),
        lane_routed_requests: Sequence[tuple[int, int]] = (),
    ) -> None:
        super().__init__(f"ShmPostprocRelay item on lane {wid} exceeds ring capacity")
        self.wid = wid
        self.failed_requests = tuple(failed_requests)
        self.lane_routed_requests = tuple(lane_routed_requests)


class ShmProxyQueue:
    def __init__(
        self, wid: int, address: tuple[str, bytes | None], relay: ShmPostprocRelay
    ) -> None:
        self._wid, self.address, self.relay, self._closed = int(wid), address, relay, False

    def put(self, obj: Any) -> None:
        self.relay.send_quit(self._wid) if obj is None else self.relay.send_generic(self._wid, obj)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            with self.relay._lock:
                self.relay._open_q -= 1
                do_close = self.relay._open_q <= 0
            if do_close:
                self.relay.close()


def _finalize_relay(res: SimpleNamespace, *, close_error_queues: bool = True) -> None:
    lock = getattr(res, "lock", None)
    acquired = lock.acquire(timeout=0.05) if lock is not None else False
    try:
        if res.closed:
            return
        res.closed = True
        if acquired:
            # Serialize KIND_SHUTDOWN_ALL with send_generic() so SPSC writePos is never raced.
            with suppress(Exception):
                res.writer.push_frame(0, KIND_SHUTDOWN_ALL, b"", 0, 500)
    finally:
        if acquired and lock is not None:
            lock.release()
    # Close writer outside lock: wakes any blocked send_generic() via mClosing, then sets closed=1.
    with suppress(Exception):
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
    for eq in res.error_queues:
        with suppress(Exception):
            (eq.close if close_error_queues else getattr(eq, "abandon_on_del", lambda: None))()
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
        socket_sndhwm: int = 8,
    ) -> None:
        ext = load_shm_ring()
        if ext is None:
            raise RuntimeError("tensorrt_llm.bindings.internal.shm_ring is unavailable")
        max_w = int(getattr(ext, "MAX_TRACKED_LANES", 64))
        if not (1 <= num_workers <= max_w) or not (1 <= capacity_mb <= 2048):
            raise ValueError(f"Invalid relay config: workers={num_workers}, cap_mb={capacity_mb}")
        n = int(num_workers)
        self._num_workers, self._push_timeout_ms = n, int(push_timeout_ms)
        self._cap_bytes = int(capacity_mb) * 1024 * 1024
        self._proxy_addrs = list(proxy_result_addrs or ())
        self.shm_name = f"/trtllm_r0pp_{os.getpid()}_{next(_SHM_SEQ)}_{secrets.token_hex(4)}"
        w = ext.ShmRing(self.shm_name, self._cap_bytes)
        self._lock = threading.Lock()
        self._res = SimpleNamespace(
            writer=w, proc=None, alive_wfd=None, error_queues=[], closed=False, lock=self._lock
        )
        self._lane_seq, self._open_q = [0] * n, n
        self._in_flight: list[deque[tuple[int, list[tuple[int, int]]]]] = [
            deque() for _ in range(n)
        ]
        self._recent_terminals: list[deque[tuple[int, int]]] = [
            deque(maxlen=_MAX_RECENT_TERMINALS) for _ in range(n)
        ]
        self._faulted: set[int] = set()
        self._reported_cids: dict[int, None] = {}
        self._pending_err_buckets: list[tuple[int, list[tuple[int, int]], str, int]] = []
        self._dead_escalated = False
        self._finalizer: weakref.finalize | None = None
        rfd = wfd = alive_rfd = -1
        try:
            (rfd, wfd), (alive_rfd, alive_wfd) = os.pipe(), os.pipe()
            with _LIVE_LOCK:
                self._res.alive_wfd = alive_wfd
                _LIVE_RES.append(self._res)
            env = {k: v for k, v in os.environ.items() if not k.startswith(_MPI_PFX)}
            env |= dict(
                CUDA_VISIBLE_DEVICES="",
                TLLM_DISABLE_MPI="1",
                TRT_LLM_NO_LIB_INIT="1",
                MPI4PY_RC_INITIALIZE="0",
            )
            is_m = threading.current_thread() is threading.main_thread()
            cfg = [
                self.shm_name,
                n,
                wfd,
                alive_rfd,
                int(socket_sndhwm),
                float(lane_stall_timeout_s),
                is_m,
            ]
            cmd = [sys.executable, "-P", "-u", str(Path(__file__).resolve()), json.dumps(cfg)]
            self._res.proc = subprocess.Popen(
                cmd, pass_fds=(wfd, alive_rfd), env=env, close_fds=True
            )
            os.close(wfd)
            os.close(alive_rfd)
            wfd = alive_rfd = -1
            buf, dl = b"", time.monotonic() + float(startup_timeout_s)
            while b"\n" not in buf:
                rem = dl - time.monotonic()
                if rem <= 0 or not select.select([rfd], [], [], rem)[0]:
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

    def is_child_dead(self) -> int | None:
        if self._res.closed or self._res.proc is None:
            return None
        return self._res.proc.poll()

    def mark_lane_faulted(self, wid: int) -> None:
        if not self._res.closed:
            with suppress(Exception):
                self._res.writer.mark_lane_faulted(wid)

    def _drain_undelivered(self, wid: int) -> list[tuple[int, int]]:
        acked, q = int(self._res.writer.lane_ack_seq(wid)), self._in_flight[wid]
        while q and q[0][0] <= acked:
            q.popleft()
        reqs = [p for _, ps in q for p in ps]
        q.clear()
        if self._recent_terminals[wid]:
            reqs.extend(self._recent_terminals[wid])
            self._recent_terminals[wid].clear()
        return reqs

    def drain_all_undelivered(self) -> list[tuple[int, list[tuple[int, int]]]]:
        with self._lock:
            out: list[tuple[int, list[tuple[int, int]]]] = []
            for w in range(self._num_workers):
                reqs = self._drain_undelivered(w)
                if reqs:
                    out.append((w, reqs))
            return out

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

    def _is_bad(self, wid: int) -> bool:
        if wid in self._faulted or ((int(self._res.writer.faulted_mask()) >> wid) & 1):
            self._faulted.add(wid)
            return True
        return False

    def _check_alive(self) -> None:
        if self._res.closed:
            raise RuntimeError("ShmPostprocRelay is closed")
        if self._res.proc is not None and (rc := self._res.proc.poll()) is not None:
            raise RuntimeError(f"shm_postproc_relay child exited unexpectedly (rc={rc})")

    def _send_split(self, wid: int, batch: list[Any]) -> None:
        mid = len(batch) // 2
        failed: list[tuple[int, int]] = []
        routed: list[tuple[int, int]] = []
        for sub in (batch[:mid], batch[mid:]):
            try:
                self.send_generic(wid, sub)
            except RelayOversizeFrameError as exc:
                failed.extend(exc.failed_requests)
                routed.extend(exc.lane_routed_requests)
        if failed or routed:
            raise RelayOversizeFrameError(wid, failed, routed)

    def _route_oversize_singleton(self, wid: int, item: Any, pairs: list[tuple[int, int]]) -> None:
        if pairs and hasattr(item, "rsp"):
            from .utils import ErrorResponse

            cid, rid = pairs[0]
            msg = f"Postprocess response on lane {wid} exceeds SHM relay ring capacity"
            err_rsp = ErrorResponse(cid, msg, rid)
            err_inp = (
                type(item)(err_rsp)
                if dataclasses.is_dataclass(item)
                else SimpleNamespace(rsp=err_rsp)
            )
            try:
                self.send_generic(wid, [err_inp])
            except RelayOversizeFrameError:
                pass
            else:
                raise RelayOversizeFrameError(wid, (), pairs)
        raise RelayOversizeFrameError(wid, pairs, ())

    def send_generic(self, wid: int, obj: Any) -> None:
        self._check_alive()
        batch = obj if isinstance(obj, list) else [obj]
        wire = pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL)
        pairs: list[tuple[int, int]] = []
        term_pairs: list[tuple[int, int]] = []
        for x in batch:
            rsp = getattr(x, "rsp", x)
            c = getattr(rsp, "client_id", None)
            if type(c) is int:
                r = getattr(rsp, "request_id", -1)
                pair = (c, r if type(r) is int else -1)
                pairs.append(pair)
                has_err = (
                    bool(rsp.has_error())
                    if callable(getattr(rsp, "has_error", None))
                    else getattr(rsp, "error_msg", None) is not None
                )
                is_term = has_err
                if not is_term:
                    with suppress(Exception):
                        is_term = bool(getattr(getattr(rsp, "result", None), "is_final", False))
                if is_term:
                    term_pairs.append(pair)
        # Pre-split obviously oversized multi-item buckets; let native push_frame
        # remain the single source of truth for singleton frame size limits.
        if len(batch) > 1 and len(wire) + 64 >= self._cap_bytes:
            self._send_split(wid, batch)
            return
        with self._lock:
            if self._res.closed:
                raise RuntimeError("ShmPostprocRelay is closed")
            if self._is_bad(wid):
                raise RelayLaneFaultError(wid, self._drain_undelivered(wid))
            acked, q = int(self._res.writer.lane_ack_seq(wid)), self._in_flight[wid]
            while q and q[0][0] <= acked:
                q.popleft()
            seq = self._lane_seq[wid] + 1
            try:
                pushed = self._res.writer.push_frame(
                    wid, KIND_RAW_ZMQ_WIRE, wire, seq, self._push_timeout_ms
                )
            except ValueError:
                pushed = None
            if pushed:
                self._lane_seq[wid] = seq
                if pairs:
                    q.append((seq, pairs))
                if term_pairs:
                    self._recent_terminals[wid].extend(term_pairs)
                return
        if pushed is None:
            if len(batch) > 1:
                self._send_split(wid, batch)
                return
            self._route_oversize_singleton(wid, batch[0], pairs)
        self._check_alive()
        with self._lock:
            if self._is_bad(wid):
                raise RelayLaneFaultError(wid, self._drain_undelivered(wid))
        raise RuntimeError(f"ShmPostprocRelay push failed (wid={wid}, len={len(wire)})")

    def send_quit(self, wid: int) -> bool:
        with self._lock:
            return not (self._res.closed or self._is_bad(wid)) and bool(
                self._res.writer.push_frame(wid, KIND_QUIT_WID, b"", 0, self._push_timeout_ms)
            )

    def close(self, *, close_error_queues: bool = True) -> None:
        if self._finalizer is not None:
            atexit.unregister(self._finalizer)
            self._finalizer.detach()
        _finalize_relay(self._res, close_error_queues=close_error_queues)


def _extract_batch_pairs(batch: Sequence[Any]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for inp in batch:
        rsp = getattr(inp, "rsp", inp)
        cid = getattr(rsp, "client_id", None)
        if type(cid) is int:
            rid = getattr(rsp, "request_id", -1)
            out.append((cid, rid if type(rid) is int else -1))
    return out


def _retire_reported(
    worker: Any, reported: dict[int, None], items: Sequence[tuple[int, int]]
) -> None:
    for cid, _ in items:
        reported[cid] = None
        while len(reported) > 4096:
            reported.pop(next(iter(reported)))
        if cid in worker._results:
            worker._refused_client_ids.add(cid)
            with suppress(Exception):
                if callable(fn := getattr(worker, "abort_request", None)):
                    fn(cid)
            worker._pop_result(cid)


def _deliver_errors(
    worker: Any,
    relay: ShmPostprocRelay | None,
    items: Sequence[tuple[int, int]],
    rsp_batch: list[Any],
    msg: str,
) -> None:
    from tensorrt_llm.logger import logger

    from .ipc import IpcQueue
    from .utils import ErrorResponse, bucket_responses_by_frontend

    reported = relay._reported_cids if relay is not None else {}
    pending_cids = (
        {c for _, ps, _, _ in relay._pending_err_buckets for c, _ in ps}
        if relay is not None
        else set()
    )
    pending = [
        (cid, rid)
        for cid, rid in dict(items).items()
        if cid not in reported and cid not in pending_cids
    ]
    if not pending:
        return
    if worker.frontend_result_queues is not None or worker.result_queue is not None:
        _retire_reported(worker, reported, pending)
        rsp_batch.extend(ErrorResponse(cid, msg, rid) for cid, rid in pending)
        return
    if relay is not None and relay._proxy_addrs and not relay._res.closed:
        qs = relay._res.error_queues
        if not qs:
            qs[:] = [
                IpcQueue(a, is_server=False, socket_type=zmq.PUSH, name=f"shm_err_{i}")
                for i, a in enumerate(relay._proxy_addrs)
            ]
        errs = [ErrorResponse(cid, msg, rid) for cid, rid in pending]
        buckets = [errs] if len(qs) == 1 else bucket_responses_by_frontend(errs, len(qs))
        for fid, (q, sub) in enumerate(zip(qs, buckets)):
            if not sub:
                continue
            sub_pairs = [(e.client_id, e.request_id) for e in sub]
            try:
                q.put(sub)
            except Exception as err:
                logger.warning(f"Failed to emit ErrorResponse on frontend {fid}: {err}")
                relay._pending_err_buckets.append((fid, sub_pairs, msg, 1))
            else:
                _retire_reported(worker, reported, sub_pairs)
        return
    _retire_reported(worker, reported, pending)
    if (err_q := getattr(worker, "_error_queue", None)) is not None:
        err_q.put(RuntimeError(msg))


def retry_pending_relay_errors(worker: Any, relay: ShmPostprocRelay) -> None:
    """Retry any frontend ErrorResponse buckets whose previous put() failed."""
    if not relay._pending_err_buckets or relay._res.closed:
        return
    from .utils import ErrorResponse

    qs = relay._res.error_queues
    still_pending = []
    for fid, pairs, msg, attempts in relay._pending_err_buckets:
        sub_pairs = [(c, r) for c, r in pairs if c not in relay._reported_cids]
        if not sub_pairs:
            continue
        if fid >= len(qs):
            continue
        try:
            qs[fid].put([ErrorResponse(c, msg, r) for c, r in sub_pairs])
        except Exception as err:
            if attempts < _MAX_ERR_PUT_RETRIES:
                still_pending.append((fid, sub_pairs, msg, attempts + 1))
            else:
                _retire_reported(worker, relay._reported_cids, sub_pairs)
                if (err_q := getattr(worker, "_error_queue", None)) is not None:
                    err_q.put(
                        RuntimeError(f"Failed delivering ErrorResponse to frontend {fid}: {err}")
                    )
        else:
            _retire_reported(worker, relay._reported_cids, sub_pairs)
    relay._pending_err_buckets = still_pending


def handle_relay_oversize(
    worker: Any,
    relay: ShmPostprocRelay | None,
    wid: int,
    failed_requests: Sequence[tuple[int, int]],
    rsp_batch: list[Any],
    lane_routed_requests: Sequence[tuple[int, int]] = (),
) -> None:
    """Fail only the single oversized item without faulting the postprocess lane."""
    from tensorrt_llm.logger import logger

    msg = f"Postprocess response on lane {wid} exceeds SHM relay ring capacity"
    logger.error(msg)
    for cid, _ in lane_routed_requests:
        # Retire Rank-0 state and abort generation, but leave cid eligible in
        # _in_flight/_recent_terminals if the lane later faults before delivery.
        if cid in worker._results:
            worker._refused_client_ids.add(cid)
            with suppress(Exception):
                if callable(fn := getattr(worker, "abort_request", None)):
                    fn(cid)
            worker._pop_result(cid)
    if failed_requests:
        _deliver_errors(worker, relay, failed_requests, rsp_batch, msg)


def handle_relay_lane_fault(
    worker: Any,
    relay: ShmPostprocRelay | None,
    wid: int,
    failed_requests: Sequence[tuple[int, int]],
    rsp_batch: list[Any],
) -> None:
    from tensorrt_llm.logger import logger

    n = worker.postproc_config.num_postprocess_workers
    affected = dict(failed_requests)
    for cid in list(worker._results):
        if (cid % n) == wid:
            affected.setdefault(cid, worker._client_id_to_request_id.get(cid, -1))
    if affected:
        logger.error(f"Isolated SHM postproc lane {wid} fault; failing {len(affected)} request(s)")
        _deliver_errors(
            worker,
            relay,
            list(affected.items()),
            rsp_batch,
            f"Postprocess worker lane {wid} stalled or failed",
        )
    if relay is not None and len(relay.faulted_lanes) >= relay._num_workers:
        if (err_q := getattr(worker, "_error_queue", None)) is not None:
            err_q.put(RuntimeError("All SHM postprocess worker lanes have faulted"))


def handle_relay_dead(
    worker: Any,
    relay: ShmPostprocRelay,
    unsent_batches: Sequence[Sequence[Any]],
    err: Exception,
    rsp_batch: list[Any],
) -> None:
    """Fail all unsent, in-flight, and active requests when the relay subprocess dies."""
    from tensorrt_llm.logger import logger

    retry_pending_relay_errors(worker, relay)
    affected: dict[int, int] = {}
    for batch in unsent_batches:
        for cid, rid in _extract_batch_pairs(batch):
            affected.setdefault(cid, rid)
    for _, reqs in relay.drain_all_undelivered():
        for cid, rid in reqs:
            affected.setdefault(cid, rid)
    for cid in list(worker._results):
        affected.setdefault(cid, worker._client_id_to_request_id.get(cid, -1))
    msg = f"SHM postprocess relay failed: {err}"
    if affected:
        logger.error(f"{msg}; failing {len(affected)} request(s)")
        _deliver_errors(worker, relay, list(affected.items()), rsp_batch, msg)
    for _ in range(_MAX_ERR_PUT_RETRIES):
        if not relay._pending_err_buckets:
            break
        retry_pending_relay_errors(worker, relay)
    if not relay._dead_escalated:
        relay._dead_escalated = True
        if (err_q := getattr(worker, "_error_queue", None)) is not None:
            err_q.put(err)


def _run_child(cfg: list[Any]) -> None:
    shm_name, num_workers, ready_fd, alive_fd, sndhwm, stall_s, is_main_thread = cfg
    stop_flag = [False]
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop_flag.__setitem__(0, True))
    if sys.platform == "linux" and is_main_thread:
        with suppress(OSError, AttributeError):
            ctypes.CDLL(None).prctl(1, signal.SIGTERM)

    ipc_dir, zctx, lanes, hwm = None, None, [], max(1, int(sndhwm))
    reader: Any = None

    def fault_lane(wid: int) -> None:
        ln = lanes[wid]  # [sock, hmac_key, pending_q, pending_bytes, stall_since, unacked_seqs]
        if ln[0] is not None:
            with suppress(zmq.ZMQError):
                ln[0].setsockopt(zmq.LINGER, 0)
                ln[0].close()
            ln[0], ln[3], ln[4] = None, 0, None
            ln[2].clear()
            ln[5].clear()
            reader.mark_lane_faulted(wid)

    def drain_lane(wid: int, now: float) -> None:
        ln = lanes[wid]
        if ln[0] is None or not ln[2]:
            return
        prog = False
        while ln[2]:
            seq, pl = ln[2][0]
            try:
                ln[0].send(pl, flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            except zmq.ZMQError:
                return fault_lane(wid)
            ln[2].popleft()
            ln[3] -= len(pl)
            if seq > 0:
                ln[5].append(seq)
                if len(ln[5]) > hwm:
                    reader.ack_lane(wid, ln[5].popleft())
            prog = True
        ln[4] = None if not ln[2] else (now if prog or ln[4] is None else ln[4])
        if ln[4] is not None and (now - ln[4]) >= stall_s:
            fault_lane(wid)

    try:
        from tensorrt_llm.bindings.internal.shm_ring import ShmRing

        zctx = zmq.Context(io_threads=2)
        base_tmp = "/tmp" if len(tempfile.gettempdir()) > 60 else None  # nosec B108
        ipc_dir = tempfile.TemporaryDirectory(prefix="trtllm_r0pp_", dir=base_tmp)
        addrs = []
        for i in range(num_workers):
            s = zctx.socket(zmq.PAIR)
            s.setsockopt(zmq.SNDHWM, hwm)
            s.setsockopt(zmq.LINGER, 5000)
            ep, hk = f"ipc://{ipc_dir.name}/ppw_{i}.ipc", os.urandom(32)
            s.bind(ep)
            lanes.append([s, hk, deque(), 0, None, deque()])
            addrs.append([ep, hk.hex()])
        reader = ShmRing(str(shm_name), 0)
        reader.unlink_shm()
        os.write(ready_fd, (json.dumps({"status": "OK", "addrs": addrs}) + "\n").encode())
        os.close(ready_fd)
        ready_fd = -1

        drain_end: float | None = None
        poller, polled, pending = zmq.Poller(), (), []
        while not stop_flag[0]:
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
                cur = tuple(pending)
                if cur != polled:
                    poller, polled = zmq.Poller(), cur
                    for s in cur:
                        poller.register(s, zmq.POLLOUT)
                poller.poll(20 if drain_end is not None else 1)
    except Exception as exc:
        if ready_fd >= 0:
            err_b = f'{{"status":"ERR","error":{json.dumps(str(exc))}}}\n'.encode()
            with suppress(OSError):
                os.write(ready_fd, err_b)
        raise
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):
            with suppress(ValueError, OSError):
                signal.signal(sig, signal.SIG_IGN)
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
