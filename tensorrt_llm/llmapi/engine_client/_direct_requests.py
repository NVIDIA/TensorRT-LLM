# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Admission and ordered delivery of requests using per-ADP postprocessing."""

from __future__ import annotations

import hashlib
import hmac
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

import zmq

from ...executor._offload_session import poll_zmq_monitor_events, report_frontend_failure
from ...executor.ipc import HmacVerificationError, IpcQueue
from ...executor.request import CancellingRequest
from ...logger import logger
from .. import serialization

if TYPE_CHECKING:
    from .proxy import GenerationExecutorFrontendProxy
    from .result import GenerationResult


class RequestQueueFullError(RuntimeError):
    """Request-scoped 503 when a bounded offload request writer is saturated."""

    http_status = 503


class _Phase(Enum):
    QUEUED = auto()
    WAIT_GRANT = auto()
    READY = auto()
    WITHDRAWING = auto()


@dataclass(slots=True)
class _Request:
    cid: int
    registration: bytes
    frame: bytes
    result: GenerationResult | None
    deadline: float
    phase: _Phase = _Phase.QUEUED
    cancelled: bool = False
    retry_at: float = 0.0
    attempts: int = 0


@dataclass(slots=True)
class _Control:
    frame: bytes
    deadline: float
    cancel_id: int | None = None


class _DirectMetaGrantCoordinator:
    """One writer owns the DEALERs and GEN socket.

    Producers reserve capacity, publish a request, or set its cancellation bit.
    Only the writer advances phases. The request keeps its slot until GEN
    accepts it or the PPW confirms withdrawal, so rollback never needs admission.
    """

    _MAX_PENDING_GRANTS_PER_LANE = 256
    _MAX_CONTROLS = 4096

    def __init__(
        self,
        proxy: GenerationExecutorFrontendProxy,
        meta_addrs: list[str],
        meta_hmac: bytes,
        request_queue: IpcQueue,
        *,
        frontend_id: int,
        grant_timeout_s: float = 10.0,
        close_timeout_s: float = 2.0,
    ) -> None:
        if not meta_addrs or not meta_hmac:
            raise ValueError("Direct postprocessing requires authenticated metadata lanes")
        self._proxy = proxy
        self._frontend_id = frontend_id
        self._meta_addrs = meta_addrs
        self._meta_hmac = meta_hmac
        self._request_queue = request_queue
        self._timeout = grant_timeout_s
        self._close_timeout = close_timeout_s
        self._lock = threading.Lock()
        self._pending: list[dict[int, _Request]] = [{} for _ in meta_addrs]
        self._reserved: list[set[int]] = [set() for _ in meta_addrs]
        self._gen_disconnected = False
        self._disconnected_lanes: set[int] = set()
        self._overdue: list[set[int]] = [set() for _ in meta_addrs]
        self._controls: deque[_Control] = deque()
        self._pending_cancel_cids: set[int] = set()
        self._outbox: deque[_Request | _Control] = deque()
        self._submissions_closed = False
        self._closing = False
        self._close_deadline = 0.0
        self._fatal_error: BaseException | None = None
        self._ready = threading.Event()
        self._rx, self._tx = socket.socketpair()
        self._rx.setblocking(False)
        self._tx.setblocking(False)
        request_queue.transfer_thread_ownership()
        self._thread = threading.Thread(
            target=self._run, name=f"frontend_{frontend_id}_direct_meta_grant", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(5.0):
            self.close()
            raise TimeoutError("Timed out starting direct request writer")
        if self._fatal_error is not None:
            self.close()

    @property
    def is_closing_or_failed(self) -> bool:
        with self._lock:
            return self._submissions_closed

    @property
    def gen_ready(self) -> bool:
        with self._lock:
            return not self._gen_disconnected and not self._submissions_closed

    @property
    def fatal_error(self) -> BaseException | None:
        return self._fatal_error

    def _unavailable(self, lane: int) -> bool:
        return (
            self._gen_disconnected or lane in self._disconnected_lanes or bool(self._overdue[lane])
        )

    def is_lane_degraded(self, cid: int) -> bool:
        with self._lock:
            return self._unavailable(cid % len(self._pending))

    def _wake(self) -> None:
        try:
            self._tx.send(b"x")
        except BlockingIOError:
            pass  # Already readable.

    def _sign_meta(self, obj: object) -> bytes:
        payload = serialization.dumps(obj)
        return payload + hmac.digest(self._meta_hmac, payload, hashlib.sha256)

    def sign_registration(self, reg_msg: tuple) -> bytes:
        return self._sign_meta(reg_msg)

    def _parse_meta(self, raw: bytes) -> tuple:
        body, sig = raw[:-32], raw[-32:]
        if not hmac.compare_digest(hmac.digest(self._meta_hmac, body, hashlib.sha256), sig):
            raise HmacVerificationError("Meta reply HMAC verification failed")
        # PPW replies contain only primitive values. Do not allow class imports.
        return serialization.loads(body)

    def _has_capacity(self, lane: int) -> bool:
        used = len(self._reserved[lane]) + len(self._pending[lane])
        # Apply control backpressure to new work. A cancellation for an
        # admitted request must never compete with new work for a slot.
        return used < self._MAX_PENDING_GRANTS_PER_LANE and len(self._controls) < self._MAX_CONTROLS

    def try_reserve_slot(self, cid: int) -> bool:
        lane = cid % len(self._pending)
        with self._lock:
            if (
                self._submissions_closed
                or self._unavailable(lane)
                or not self._has_capacity(lane)
                or cid in self._pending[lane]
                or cid in self._reserved[lane]
            ):
                return False
            self._reserved[lane].add(cid)
            return True

    def release_slot(self, cid: int) -> None:
        with self._lock:
            self._reserved[cid % len(self._pending)].discard(cid)

    def submit_prepared_request(
        self,
        cid: int,
        signed_reg: bytes,
        raw_frame: bytes,
        result: GenerationResult | None,
        *,
        reserved_slot: bool = False,
        on_reserve_consumed: Callable[[], None] | None = None,
    ) -> bool:
        lane = cid % len(self._pending)
        with self._lock:
            if reserved_slot:
                # A transport reset invalidates reservations, including a
                # producer still preparing its result when the link came back.
                if cid not in self._reserved[lane]:
                    return False
                self._reserved[lane].remove(cid)
                if on_reserve_consumed is not None:
                    on_reserve_consumed()
            if self._submissions_closed or self._unavailable(lane) or cid in self._pending[lane]:
                return False
            if not self._has_capacity(lane):
                raise RequestQueueFullError(f"Direct postproc lane {lane} is full")
            self._pending[lane][cid] = _Request(
                cid, signed_reg, raw_frame, result, time.monotonic() + self._timeout
            )
            self._wake()
            return True

    def submit_request(
        self, cid: int, reg_msg: tuple, raw_frame: bytes, result: GenerationResult | None
    ) -> bool:
        return self.submit_prepared_request(cid, self._sign_meta(reg_msg), raw_frame, result)

    def _enqueue_control(self, frame: bytes, cid: int | None = None) -> bool:
        if cid is None and len(self._controls) >= self._MAX_CONTROLS:
            raise RequestQueueFullError("Direct control queue is full")
        if cid is not None:
            self._pending_cancel_cids.add(cid)
        self._controls.append(_Control(frame, time.monotonic() + self._timeout, cid))
        self._wake()
        return True

    def cancel_request(self, cid: int, *, withdraw_grant: bool = False) -> bool:
        with self._lock:
            if self._closing:
                return False
            lane = cid % len(self._pending)
            if cid in self._reserved[lane]:
                self._reserved[lane].remove(cid)
                return True
            req = self._pending[lane].get(cid)
            if req is not None:
                req.cancelled = True
                self._wake()
                return True
            if withdraw_grant:
                # A local PUSH can succeed even if GEN never receives the request.
                # Recover the grant independently of any queued GEN cancellation.
                self._pending[lane][cid] = _Request(
                    cid,
                    self._sign_meta(("DEREG_FP_SYNC", cid)),
                    b"",
                    None,
                    time.monotonic() + self._timeout,
                    phase=_Phase.WITHDRAWING,
                )
            if cid in self._pending_cancel_cids:
                return True
            return self._enqueue_control(
                self._request_queue._prepare_data(CancellingRequest(cid)), cid
            )

    def send_control_frame(self, raw_frame: bytes) -> bool:
        with self._lock:
            return not self._closing and self._enqueue_control(raw_frame)

    def close_submissions(self) -> None:
        with self._lock:
            self._submissions_closed = True

    def close(self) -> None:
        with self._lock:
            if not self._closing:
                self._submissions_closed = self._closing = True
                self._close_deadline = time.monotonic() + self._close_timeout
                self._wake()
        if self._thread is threading.current_thread():
            return
        self._thread.join(timeout=self._close_timeout + 1.0)
        if self._thread.is_alive():
            raise TimeoutError("Direct request writer failed to exit")
        if self._fatal_error is not None:
            raise self._fatal_error

    def _forget(self, req: _Request) -> None:
        with self._lock:
            lane = req.cid % len(self._pending)
            del self._pending[lane][req.cid]
            self._overdue[lane].discard(req.cid)

    def _withdraw(self, req: _Request, reason: str, *, rejected: bool = False) -> None:
        if req.phase is _Phase.WITHDRAWING:
            return
        if rejected or req.phase is _Phase.QUEUED:
            self._forget(req)
        else:
            req.phase = _Phase.WITHDRAWING
            req.registration = self._sign_meta(("DEREG_FP_SYNC", req.cid))
            req.deadline = time.monotonic() + self._timeout
        req.frame = b""
        result, req.result = req.result, None
        self._proxy._fail_direct_request(req.cid, result, reason)

    def _reply(self, lane: int, raw: bytes) -> None:
        try:
            tag, cid, *details = self._parse_meta(raw)
        except Exception as exc:
            logger.warning(f"Invalid PPW metadata reply: {exc}")
            return
        req = self._pending[lane].get(cid)
        if req is None:
            return
        if req.phase is _Phase.WITHDRAWING and tag == "DEREG_ACK":
            self._forget(req)
        elif req.phase is _Phase.WAIT_GRANT:
            if tag == "REJECT":
                self._withdraw(
                    req, str(details[0]) if details else "PPW rejected request", rejected=True
                )
            elif tag == "GRANT":
                if time.monotonic() >= req.deadline:
                    self._withdraw(req, "Direct postproc grant timed out")
                    return
                req.phase = _Phase.READY
                req.deadline = time.monotonic() + self._timeout
                self._outbox.append(req)

    @staticmethod
    def _send_dealer_noblock(sock: zmq.Socket, frame: bytes) -> None:
        sock.send(frame, flags=zmq.NOBLOCK)

    def _advance(self, lane: int, sock: zmq.Socket, req: _Request, now: float) -> None:
        if req.phase is not _Phase.WITHDRAWING:
            if self._closing or req.cancelled:
                self._withdraw(req, "Request cancelled before submission")
                return
            if self._unavailable(lane) or now >= req.deadline:
                self._withdraw(req, f"Direct request unavailable during {req.phase.name}")
                return
            if req.phase is not _Phase.QUEUED:
                return
        else:
            # A late ACK must release exactly its own slot. Hold the bounded
            # record and retry even across a transport reconnect. Other PPWs
            # remain independent, and close() still enforces a hard deadline.
            if now >= req.deadline and req.cid not in self._overdue[lane]:
                with self._lock:
                    first = not self._overdue[lane]
                    self._overdue[lane].add(req.cid)
                if first:
                    logger.warning(f"Pausing PPW lane {lane} until withdrawal is confirmed")
            if now < req.retry_at:
                return
        try:
            self._send_dealer_noblock(sock, req.registration)
        except zmq.Again:
            return
        if req.phase is _Phase.QUEUED:
            req.phase = _Phase.WAIT_GRANT
            req.registration = b""
        else:
            req.attempts += 1
            req.retry_at = now + min(0.1 * (2 ** min(req.attempts, 5)), 2.0)

    def _send_gen(self) -> None:
        while self._outbox:
            item = self._outbox[0]
            if isinstance(item, _Request):
                if item.phase is not _Phase.READY:
                    self._outbox.popleft()
                    continue
                if item.cancelled or self._closing or time.monotonic() >= item.deadline:
                    self._withdraw(item, "GEN submission cancelled or timed out")
                    self._outbox.popleft()
                    continue
            elif time.monotonic() >= item.deadline:
                raise TimeoutError("GEN control delivery timed out")
            # A PUSH socket can still accept bytes for the old pipe after
            # DISCONNECTED. Hold cancels until the replacement pipe is ready.
            if self._gen_disconnected:
                return
            if not self._request_queue.send_raw_noblock(item.frame, timeout_ms=0):
                return
            self._outbox.popleft()
            with self._lock:
                if isinstance(item, _Request):
                    del self._pending[item.cid % len(self._pending)][item.cid]
                    # A cancellation racing a successful write belongs to GEN.
                    if item.cancelled:
                        frame = self._request_queue._prepare_data(CancellingRequest(item.cid))
                        self._enqueue_control(frame, item.cid)
                elif item.cancel_id is not None:
                    self._pending_cancel_cids.discard(item.cancel_id)

    def _drive(self, dealers: list[zmq.Socket]) -> int | None:
        with self._lock:
            pending = [tuple(lane.values()) for lane in self._pending]
            while self._controls and len(self._outbox) < self._MAX_CONTROLS:
                self._outbox.append(self._controls.popleft())
        now = time.monotonic()
        for lane, requests in enumerate(pending):
            blocked = False
            for req in requests:
                # Keep registration order within a lane when a handshake or
                # backpressure clears partway through this pass. Withdrawals
                # and other lanes still make progress.
                if (
                    blocked
                    and req.phase is _Phase.QUEUED
                    and not req.cancelled
                    and not self._closing
                ):
                    continue
                self._advance(lane, dealers[lane], req, now)
                if req.phase is _Phase.QUEUED:
                    blocked = True
        self._send_gen()
        with self._lock:
            busy = bool(self._controls or self._outbox or any(self._pending))
            if self._closing:
                if not busy:
                    return None
                if now >= self._close_deadline:
                    raise TimeoutError("Direct metadata or GEN controls unsettled at shutdown")
            if not busy:
                return 1000
            # Replies and submissions wake the poller. Only an unsent socket
            # write needs a short retry, deadlines are checked while waiting.
            if self._outbox or self._controls:
                return 25 if self._gen_disconnected else 1
            return (
                1
                if any(
                    req.phase is _Phase.QUEUED
                    or (req.phase is _Phase.WITHDRAWING and req.retry_at <= now)
                    for lane in pending
                    for req in lane
                )
                else 25
            )

    def _disconnected(self, lane: int | None) -> None:
        with self._lock:
            pending = [
                req
                for i, requests in enumerate(self._pending)
                if lane is None or i == lane
                for req in requests.values()
            ]
            if lane is None:
                self._gen_disconnected = True
                for reserved in self._reserved:
                    reserved.clear()
            else:
                self._disconnected_lanes.add(lane)
                self._reserved[lane].clear()
        for req in pending:
            self._withdraw(req, "Direct postprocessing transport disconnected")
        if lane is None:
            self._proxy._handle_remote_gen_disconnect()

    def _serve(self, ctx: zmq.Context) -> None:
        poller = zmq.Poller()
        poller.register(self._rx.fileno(), zmq.POLLIN)
        monitors: dict[zmq.Socket, int | None] = {}
        connected = getattr(zmq, "EVENT_HANDSHAKE_SUCCEEDED", zmq.EVENT_CONNECTED)
        mask = zmq.EVENT_DISCONNECTED | connected
        gen_mon = self._request_queue.get_monitor_socket(mask)
        self._request_queue.setup_lazily()
        if gen_mon is not None:
            monitors[gen_mon] = None
        dealers = []
        for lane, addr in enumerate(self._meta_addrs):
            sock = ctx.socket(zmq.DEALER)
            sock.setsockopt(zmq.IMMEDIATE, 1)
            monitors[sock.get_monitor_socket(mask)] = lane
            sock.connect(addr)
            dealers.append(sock)
            poller.register(sock, zmq.POLLIN)
        for monitor in monitors:
            poller.register(monitor, zmq.POLLIN)
        self._ready.set()
        try:
            while (timeout := self._drive(dealers)) is not None:
                events = dict(poller.poll(timeout))
                if self._rx.fileno() in events:
                    self._rx.recv(65536)
                # Invalidate old grants before inspecting any replies from this poll.
                for monitor, lane in monitors.items():
                    if monitor not in events:
                        continue
                    for event, _ in poll_zmq_monitor_events(monitor):
                        if event == zmq.EVENT_DISCONNECTED:
                            self._disconnected(lane)
                        elif event == connected:
                            with self._lock:
                                if lane is None:
                                    self._gen_disconnected = False
                                else:
                                    self._disconnected_lanes.discard(lane)
                for lane, dealer in enumerate(dealers):
                    if dealer not in events:
                        continue
                    for _ in range(self._MAX_PENDING_GRANTS_PER_LANE):
                        try:
                            raw = dealer.recv(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        self._reply(lane, raw)
        finally:
            if gen_mon is not None:
                self._request_queue.socket.disable_monitor()
                gen_mon.close(linger=0)

    def _run(self) -> None:
        ctx = zmq.Context()
        try:
            try:
                self._serve(ctx)
            finally:
                # The writer owns the GEN socket, including on a fatal exit.
                # The proxy must never close it from a concurrent shutdown.
                self._request_queue.close()
        except BaseException as exc:
            with self._lock:
                self._fatal_error = exc
                self._submissions_closed = self._closing = True
            self._ready.set()
            try:
                report_frontend_failure(self._meta_addrs[0], self._frontend_id, str(exc))
            except Exception as marker_error:
                logger.error(f"Failed to report direct writer failure: {marker_error}")
            self._proxy._set_fatal_error(exc)
        finally:
            self._rx.close()
            self._tx.close()
            ctx.destroy(linger=0)
