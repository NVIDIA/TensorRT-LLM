# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ordered delivery from one managed postprocessor to independent frontends."""

import asyncio
import time
from collections import deque
from collections.abc import Callable
from typing import NamedTuple

import zmq

from ...executor._offload_session import report_frontend_failure
from ...executor.ipc import ZeroMqQueue
from ...executor.utils import RequestError
from ...logger import logger


class OffloadNotReadyError(RequestError):
    """Request-scoped 503 when GEN or its PostprocWorkers are unavailable."""

    http_status = 503


class LauncherOutput(NamedTuple):
    """One ordered PPW message. An empty batch is a heartbeat."""

    ppw_index: int
    instance_id: str
    sequence: int
    batch: list


class FrontendOutput:
    """Buffer only on EAGAIN. A failed stream must never resume after a gap."""

    def __init__(
        self,
        pipe: ZeroMqQueue,
        frontend_id: int,
        stop: Callable[[], None],
        *,
        launcher_source: tuple[int, str] | None = None,
        capacity: int = 64,
        timeout_s: float = 10.0,
        max_bytes: int = 64 << 20,
    ) -> None:
        self._pipe = pipe
        self._id = frontend_id
        self._stop = stop
        self._launcher_source = launcher_source
        self._sequence = 0
        self._capacity = capacity
        self._max_bytes = max_bytes
        self._pending_bytes = 0
        self._disconnect: asyncio.Future | None = None
        self._timeout_s = timeout_s
        self._pending: deque[tuple[bytes, float]] = deque()
        self._flush: asyncio.Task | None = None
        self._failed = False
        self._fatal: Exception | None = None

    def _try_send(self, frame: bytes) -> bool:
        if not self._pipe._setup_done:
            # Once an attached peer disconnects, libzmq may discard messages
            # already accepted by PUSH. Never continue that stream on reconnect.
            if self._id > 0:
                monitor = self._pipe.get_monitor_socket(zmq.EVENT_DISCONNECTED)
                self._disconnect = asyncio.ensure_future(monitor.recv_multipart())
                self._disconnect.add_done_callback(self._on_disconnect)
            self._pipe.setup_lazily()
        # AsyncSocket.send would create a Future per batch, even on the fast path.
        try:
            zmq.Socket.send(self._pipe.socket, frame, flags=zmq.NOBLOCK)
            return True
        except zmq.Again:
            return False

    def _on_disconnect(self, future: asyncio.Future) -> None:
        if not future.cancelled():
            err = future.exception()
            self._fail(str(err) if err else "Frontend result channel disconnected")

    def _fail(self, reason: str) -> None:
        if self._failed:
            return
        self._failed = True
        self._pending.clear()
        self._pending_bytes = 0
        logger.error(f"Failed output to frontend {self._id}: {reason}")
        try:
            report_frontend_failure(self._pipe.address_endpoint, self._id, reason)
        except Exception as exc:
            # The remote launcher has no local supervisor. Exiting the worker
            # explicitly fails the session, including requests waiting on it.
            self._fatal = exc
            self._stop()

    def send(self, batch: list) -> None:
        if self._failed:
            return
        if self._launcher_source is None:
            frame = self._pipe._prepare_data(batch)
        else:
            # Number each batch once, before any retries. A heartbeat must
            # never overtake a buffered response or consume its queue space.
            if not batch and self._pending:
                return
            message = LauncherOutput(*self._launcher_source, self._sequence, batch)
            frame = self._pipe._prepare_data(message)
            self._sequence += 1
        if not self._pending and self._try_send(frame):
            return
        if (
            len(self._pending) >= self._capacity
            or self._pending_bytes + len(frame) > self._max_bytes
        ):
            self._fail("Output queue full")
            return
        self._pending_bytes += len(frame)
        self._pending.append((frame, time.monotonic() + self._timeout_s))
        if self._flush is None or self._flush.done():
            self._flush = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        try:
            while self._pending:
                frame, deadline = self._pending[0]
                if time.monotonic() >= deadline:
                    self._fail("Output deadline exceeded")
                    return
                if self._try_send(frame):
                    self._pending.popleft()
                    self._pending_bytes -= len(frame)
                else:
                    await asyncio.sleep(0.005)
        except Exception as exc:
            self._fail(str(exc))

    async def finish(self, timeout_s: float) -> None:
        if self._flush is not None:
            try:
                await asyncio.wait_for(self._flush, timeout=timeout_s)
            except asyncio.TimeoutError:
                if self._pending:
                    self._fail("Undelivered output at shutdown")
        if self._disconnect is not None:
            self._disconnect.cancel()
            await asyncio.gather(self._disconnect, return_exceptions=True)
        if self._fatal is not None:
            raise self._fatal
