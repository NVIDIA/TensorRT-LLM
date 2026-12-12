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
"""A VisualGen worker's part of the GPU memory monitor.

The worker is one monitored executor, like an LLM's ``PyExecutor``: it
registers while it loads, arms out-of-memory reporting once loaded, passes
the errors it catches while serving to the monitor, and unregisters when it
stops. Settings come from the ``TLLM_MEM_MONITOR*`` environment variables;
``docs/source/features/memory-monitor.md`` describes the modes and reports.
"""

from __future__ import annotations

import contextlib
import itertools
import math
import queue
import threading
import time
from typing import Any, Iterator

import torch
import zmq
from zmq.utils.monitor import recv_monitor_message

from tensorrt_llm.executor.ipc import ZeroMqQueue
from tensorrt_llm.logger import logger

from ..memory import monitor
from ..memory.monitor import pools, providers, settings, tagging, triggers
from ..memory.monitor.claims import claim_module_memory
from ..memory.monitor.names import WEIGHTS

__all__ = ["MemoryReportGatherer", "WorkerMemoryMonitor"]

#: Startup step the pipeline load and warmup are recorded under.
_LOAD_STEP = "model"
_POLL_S = 0.2
_DEFAULT_TIMEOUT_S = 30.0
_SHUTTING_DOWN = "not gathered; shutting down"
_BUSY_REASON = "not gathered; another report request is in progress"
_BUILD_FAILED_REASON = "the report could not be built; see this rank's log"
#: Per-peer ZMQ message HWM on the report ROUTER socket (caps queued control
#: messages per peer rather than byte volume).
_PEER_HWM = 64
#: ZMTP heartbeat settings applied to both the coordinator ROUTER and worker
#: DEALER sockets so a silently dropped multi-node TCP connection closes on
#: both ends, reconnects, and re-registers promptly.
_HEARTBEAT_IVL_MS = 5000
_HEARTBEAT_TIMEOUT_MS = 15000
#: Monotonic registration stamp shared across listeners in this process so the
#: router ignores stale hellos while accepting re-registrations on reconnect.
_HELLO_STAMPS = itertools.count(1)


def _unavailable_all(world_size: int, reason: str) -> list[dict]:
    return [triggers.unavailable_report(rank, reason) for rank in range(world_size)]


class MemoryReportGatherer:
    """Coordinator-side ZMQ ROUTER that gathers on-demand reports from VisualGen workers.

    Each worker rank connects a DEALER socket using the shared HMAC key and
    registers with its rank on every connection handshake. On :meth:`gather`,
    the coordinator fans out one sequenced request to every connected rank and
    collects replies up to ``timeout``, returning one JSON-compatible dict per
    rank in rank order.

    Args:
        bind_addr: ZeroMQ bind address for the ROUTER socket (for example
            ``"tcp://0.0.0.0:*"``).
        hmac_key: 32-byte shared HMAC secret authenticating worker messages.
        world_size: Total number of worker ranks (``0..world_size - 1``).
    """

    SHUTTING_DOWN = _SHUTTING_DOWN

    def __init__(
        self,
        bind_addr: str,
        hmac_key: bytes,
        world_size: int,
    ) -> None:
        self._world_size = world_size
        self._queue: ZeroMqQueue | None = ZeroMqQueue(
            (bind_addr, hmac_key),
            socket_type=zmq.ROUTER,
            is_server=True,
            name="visualgen-memory-report-router",
            use_hmac_encryption=True,
            socket_options={
                zmq.SNDHWM: _PEER_HWM,
                zmq.RCVHWM: _PEER_HWM,
                zmq.HEARTBEAT_IVL: _HEARTBEAT_IVL_MS,
                zmq.HEARTBEAT_TIMEOUT: _HEARTBEAT_TIMEOUT_MS,
            },
        )
        # ``ZeroMqQueue`` binds immediately on ``__init__`` and records the
        # OS-assigned port when ``bind_addr`` uses ``:*``.
        self.port: int = int(self._queue.address_endpoint.rsplit(":", 1)[1])
        # Allow callers from any thread to invoke gather()/close() under
        # ``self._lock`` without tripping ZeroMqQueue's single-thread guard.
        self._queue._zmq_debug_enabled = False
        self._lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._stop = threading.Event()
        self._stop_reason = _SHUTTING_DOWN
        self._sequence = itertools.count(1)
        self._peers: dict[int, bytes] = {}
        self._peer_stamps: dict[int, int] = {}

    @staticmethod
    def validate_timeout(timeout: float) -> float:
        """Validate gather timeout and return it as a finite float within ``MAX_SECONDS``."""
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout < 0
            or timeout > settings.MAX_SECONDS
        ):
            raise ValueError(
                f"timeout must be a finite number between 0 and {settings.MAX_SECONDS:g}, "
                f"got {timeout!r}"
            )
        return float(timeout)

    def _is_valid_rank(self, rank: object) -> bool:
        return isinstance(rank, int) and not isinstance(rank, bool) and 0 <= rank < self._world_size

    def _register_hello(self, msg: tuple[Any, ...], identity: bytes | None) -> int | None:
        """Record a worker hello if its stamp is newer than the last seen one.

        Returns the registered rank if ``self._peers[rank]`` was updated, else ``None``.
        """
        if identity is None or msg[0] != "hello" or len(msg) not in (2, 3):
            return None
        rank = msg[1]
        if not self._is_valid_rank(rank):
            return None
        stamp = msg[2] if len(msg) == 3 else 0
        if not isinstance(stamp, int) or isinstance(stamp, bool):
            return None
        prev_stamp = self._peer_stamps.get(rank)
        if prev_stamp is not None and stamp <= prev_stamp:
            return None
        self._peer_stamps[rank] = stamp
        self._peers[rank] = identity
        return rank

    def _drain_registrations(self, deadline: float | None = None) -> None:
        """Consume pending worker hello messages up to ``deadline`` or stop."""
        if self._queue is None:
            return
        self._queue.setup_lazily()
        max_drain = max(16, 4 * max(1, self._world_size))
        for _ in range(max_drain):
            if self._stop.is_set() or (deadline is not None and time.monotonic() >= deadline):
                break
            if self._queue.socket is None or not self._queue.socket.poll(timeout=0):
                break
            try:
                msg, identity = self._queue._recv_data(return_identity=True)
            except Exception as exc:
                logger.warning(f"memory monitor: VisualGen report router recv failed ({exc})")
                break
            if isinstance(msg, tuple) and msg:
                self._register_hello(msg, identity)

    def gather(self, timeout: float = _DEFAULT_TIMEOUT_S) -> list[dict]:
        """Request an on-demand memory report from every worker rank.

        Always returns ``world_size`` entries in rank order (0..N-1). Ranks
        that have not registered, do not answer in time, or are shutting down
        receive an explicit ``unavailable`` record.
        """
        timeout = self.validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        if not self._lock.acquire(timeout=timeout):
            reason = self._stop_reason if self._stop.is_set() else _BUSY_REASON
            return _unavailable_all(self._world_size, reason)
        try:
            if self._stop.is_set() or self._queue is None:
                return _unavailable_all(self._world_size, self._stop_reason)
            self._drain_registrations(None if timeout == 0 else deadline)
            sequence = next(self._sequence)
            replies: dict[int, dict] = {}
            pending: set[int] = set()
            requested: set[int] = set()
            for rank in range(self._world_size):
                identity = self._peers.get(rank)
                if identity is None:
                    pending.add(rank)
                    continue
                try:
                    self._queue.put(("report", sequence), routing_id=identity)
                    pending.add(rank)
                    requested.add(rank)
                except Exception as exc:
                    replies[rank] = triggers.unavailable_report(
                        rank, f"could not request report ({type(exc).__name__}: {exc})"
                    )

            while pending and not self._stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                poll_ms = max(1, int(min(remaining, _POLL_S) * 1000))
                self._queue.setup_lazily()
                if self._queue.socket is None or not self._queue.socket.poll(timeout=poll_ms):
                    continue
                try:
                    msg, identity = self._queue._recv_data(return_identity=True)
                except Exception as exc:
                    logger.warning(f"memory monitor: VisualGen report router recv failed ({exc})")
                    continue
                if not isinstance(msg, tuple) or len(msg) < 2:
                    continue
                kind = msg[0]
                if kind == "hello":
                    prev_identity = self._peers.get(msg[1]) if self._is_valid_rank(msg[1]) else None
                    rank = self._register_hello(msg, identity)
                    if (
                        rank is not None
                        and rank in pending
                        and (rank not in requested or identity != prev_identity)
                    ):
                        try:
                            self._queue.put(("report", sequence), routing_id=identity)
                            requested.add(rank)
                        except Exception as exc:
                            replies[rank] = triggers.unavailable_report(
                                rank, f"could not request report ({type(exc).__name__}: {exc})"
                            )
                            pending.discard(rank)
                elif kind == "reply" and len(msg) == 4:
                    _, reply_seq, rank, report = msg
                    if (
                        reply_seq != sequence
                        or not self._is_valid_rank(rank)
                        or rank not in pending
                    ):
                        continue
                    replies[rank] = (
                        report
                        if isinstance(report, dict)
                        else triggers.unavailable_report(rank, _BUILD_FAILED_REASON)
                    )
                    pending.discard(rank)

            stopped = self._stop.is_set()
            for rank in pending:
                if stopped:
                    reason = self._stop_reason
                elif rank not in self._peers:
                    reason = "worker has not registered for memory reports"
                else:
                    reason = f"no report within {timeout:g} s"
                replies[rank] = triggers.unavailable_report(rank, reason)
            return [replies[rank] for rank in range(self._world_size)]
        finally:
            self._lock.release()

    def close(self, reason: str = _SHUTTING_DOWN) -> None:
        """Stop waiting for replies and close the ROUTER socket. Never raises."""
        with self._stop_lock:
            if not self._stop.is_set():
                self._stop_reason = reason
                self._stop.set()
        with self._lock:
            report_queue, self._queue = self._queue, None
            self._peers.clear()
            self._peer_stamps.clear()
            if report_queue is not None:
                try:
                    if report_queue.socket is not None:
                        report_queue.socket.setsockopt(zmq.LINGER, 0)
                    report_queue.close()
                except zmq.ZMQError as exc:
                    logger.debug(f"memory monitor: closing VisualGen report router failed ({exc})")


class WorkerMemoryMonitor:
    """Monitor registration of one VisualGen worker on ``device_id``.

    The monitor follows one executor per process: a worker started while
    another executor holds the monitor runs without it. When ``report_addr``
    and ``report_hmac_key`` are provided, :meth:`arm` starts a background
    listener thread that answers coordinator on-demand report requests
    without blocking the inference loop.
    """

    def __init__(
        self,
        device_id: int | None,
        rank: int,
        world_size: int,
        *,
        report_addr: str | None = None,
        report_hmac_key: bytes | None = None,
    ) -> None:
        self._device_id = device_id
        self._rank = rank
        self._world_size = world_size
        self._report_addr = report_addr
        self._report_hmac_key = report_hmac_key
        self._token: providers.ExecutorToken | None = None
        self._report_stop = threading.Event()
        self._report_thread: threading.Thread | None = None

    @property
    def monitored(self) -> bool:
        """Whether the monitor follows this worker."""
        return self._token is not None and self._token.monitored

    @contextlib.contextmanager
    def startup(self) -> Iterator[None]:
        """Register the worker for the duration of the pipeline load.

        In full mode the load, warmup included, is recorded as one startup
        step and a startup report follows. A load that raises unregisters
        the worker again.
        """
        monitor.configure(None, world_size=self._world_size)
        self._token = providers.begin_executor()
        try:
            # Loading and warmup may run allocations out of memory and catch
            # the error, as LLM startup does, so serving reports stay suspended
            # while startup_snapshot_window retains fault-time OOM snapshots for
            # escaping load/warmup failures.
            with (
                providers.building_executor(self._token),
                triggers.suspend_reporting(),
                triggers.startup_snapshot_window(self._rank)
                if self.monitored
                else contextlib.nullcontext(),
                tagging.startup_window(self._rank),
                tagging.tag(_LOAD_STEP),
            ):
                yield
        except BaseException:
            self.release()
            raise

    def claim_weights(self, pipeline: torch.nn.Module) -> None:
        """Name the pipeline's GPU parameters and buffers as model weights."""
        if self.monitored:
            claim_module_memory(pipeline, WEIGHTS)

    def build_on_demand_report(self) -> dict[str, Any]:
        """Build this worker's on-demand structured memory report."""
        if not self.monitored:
            return triggers.unavailable_report(self._rank, providers.NOT_MONITORED)
        report = triggers.report_now(
            tag="on_demand",
            rank=self._rank,
            force=True,
            device_index=self._device_id,
            save=False,
        )
        return report or triggers.unavailable_report(self._rank, _BUILD_FAILED_REASON)

    def _start_report_listener(self) -> None:
        if (
            self._report_addr is None
            or self._report_hmac_key is None
            or self._report_thread is not None
        ):
            return
        self._report_stop.clear()
        self._report_thread = threading.Thread(
            target=self._report_loop,
            name=f"visualgen-memory-report-rank{self._rank}",
            daemon=True,
        )
        self._report_thread.start()

    def _stop_report_listener(self) -> bool:
        """Signal the listener thread to stop; return True once it is not running."""
        self._report_stop.set()
        thread = self._report_thread
        if thread is None:
            return True
        if thread is threading.current_thread():
            return False
        thread.join(timeout=2 * _POLL_S + 2.0)
        if thread.is_alive():
            logger.warning(
                f"memory monitor: VisualGen rank {self._rank} report listener did not stop "
                f"within {2 * _POLL_S + 2.0:g} s"
            )
            return False
        self._report_thread = None
        return True

    def _report_loop(self) -> None:
        if self._report_addr is None or self._report_hmac_key is None:
            return
        if self._device_id is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_device(self._device_id)
            except RuntimeError as exc:
                logger.debug(f"memory monitor: rank {self._rank} could not set device ({exc})")
        report_queue: ZeroMqQueue | None = None
        monitor_sock: zmq.Socket | None = None
        try:
            report_queue = ZeroMqQueue(
                (self._report_addr, self._report_hmac_key),
                socket_type=zmq.DEALER,
                is_server=False,
                name=f"visualgen-memory-report-rank{self._rank}",
                use_hmac_encryption=True,
            )
            sock = report_queue.socket
            assert sock is not None
            # Configure ZMTP heartbeats and monitor handshake events BEFORE
            # setup_lazily() connects, so options apply and every initial or
            # post-reset connection triggers a fresh stamped hello.
            sock.setsockopt(zmq.HEARTBEAT_IVL, _HEARTBEAT_IVL_MS)
            sock.setsockopt(zmq.HEARTBEAT_TIMEOUT, _HEARTBEAT_TIMEOUT_MS)
            monitor_sock = sock.get_monitor_socket(zmq.EVENT_HANDSHAKE_SUCCEEDED)
            report_queue.setup_lazily()
            poller = zmq.Poller()
            poller.register(sock, zmq.POLLIN)
            poller.register(monitor_sock, zmq.POLLIN)
            poll_ms = max(1, int(_POLL_S * 1000))
            while not self._report_stop.is_set():
                try:
                    events = dict(poller.poll(poll_ms))
                    if monitor_sock in events:
                        while monitor_sock.poll(timeout=0):
                            evt = recv_monitor_message(monitor_sock)
                            if evt.get("event") == zmq.EVENT_HANDSHAKE_SUCCEEDED:
                                report_queue.put(("hello", self._rank, next(_HELLO_STAMPS)))
                    if sock in events:
                        msg = report_queue.get(timeout=0.0)
                        if isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "report":
                            sequence = msg[1]
                            try:
                                report = self.build_on_demand_report()
                            except Exception as exc:
                                logger.warning(
                                    f"memory monitor: VisualGen rank {self._rank} report failed "
                                    f"({type(exc).__name__}: {exc})"
                                )
                                report = triggers.unavailable_report(
                                    self._rank, _BUILD_FAILED_REASON
                                )
                            report_queue.put(("reply", sequence, self._rank, report))
                except queue.Empty:
                    continue
                except Exception as exc:  # A diagnostic listener must survive transient errors.
                    if not self._report_stop.is_set():
                        logger.warning(
                            f"memory monitor: VisualGen rank {self._rank} report listener error "
                            f"({type(exc).__name__}: {exc})"
                        )
                        self._report_stop.wait(_POLL_S)
        except Exception as exc:  # A diagnostic listener must never kill the worker.
            if not self._report_stop.is_set():
                logger.warning(
                    f"memory monitor: VisualGen rank {self._rank} report listener failed "
                    f"({type(exc).__name__}: {exc})"
                )
        finally:
            if report_queue is not None and report_queue.socket is not None:
                try:
                    report_queue.socket.disable_monitor()
                except zmq.ZMQError as exc:
                    logger.debug(
                        f"memory monitor: rank {self._rank} disable_monitor failed ({exc})"
                    )
            if monitor_sock is not None:
                try:
                    monitor_sock.setsockopt(zmq.LINGER, 0)
                    monitor_sock.close()
                except zmq.ZMQError as exc:
                    logger.debug(
                        f"memory monitor: rank {self._rank} closing monitor socket failed ({exc})"
                    )
            if report_queue is not None:
                try:
                    if report_queue.socket is not None:
                        report_queue.socket.setsockopt(zmq.LINGER, 0)
                    report_queue.close()
                except zmq.ZMQError as exc:
                    logger.debug(
                        f"memory monitor: rank {self._rank} closing report queue failed ({exc})"
                    )

    def arm(self) -> None:
        """Arm out-of-memory reporting and on-demand report serving for the loaded worker."""
        if self.monitored:
            if triggers.install_oom_reporter(
                rank=self._rank,
                device=self._device_id,
                owner=self._token,
                world_size=self._world_size,
            ):
                # Classify the pools the load created now rather than inside the
                # first report, which may run while a request is failing.
                pools.prime()
        # Start the on-demand listener even when not monitored so coordinator
        # queries receive an explicit NOT_MONITORED record instead of timing out.
        self._start_report_listener()

    def report_error(self, exc: BaseException) -> None:
        """Report ``exc`` if it is a device out-of-memory error. Never raises."""
        triggers.notify_error(error=exc, owner=self._token)

    def release(self) -> None:
        """Stop the on-demand report listener and unregister the worker.

        Safe to call more than once; if an earlier listener join timed out while
        a report was still running, a later call retries joining it.
        """
        self._stop_report_listener()
        token, self._token = self._token, None
        if token is not None:
            providers.end_executor(token)
