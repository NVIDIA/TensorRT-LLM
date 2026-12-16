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

"""Own the MPI workers and the private shutdown channel for a supervised engine."""

from __future__ import annotations

import math
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, wait
from contextlib import ExitStack, closing
from enum import Enum, auto
from queue import Empty

import zmq

from ..._startup_errors import StartupErrorInfo, log_startup_error, wrap_worker_startup_error
from ...executor.ipc import IpcQueue
from ...executor.mpi_session import MpiPoolSession, MpiSession, validate_session_world_size
from ...executor.utils import PostprocWorkerConfig, SupervisedEngineConfig
from ...executor.worker import GenerationExecutorWorker, worker_main
from ...executor.worker_process_monitor import WorkerProcessMonitor
from ...executor.zmq_wire.transport import ChannelTag, StrictProtoWireError, unpack_raw_frame
from ...executor.zmq_wire.worker_bridge import send_shutdown_sentinel, sweep_worker_response_shm
from ...logger import logger


class _State(Enum):
    NEW = auto()
    STARTING = auto()
    RUNNING = auto()
    STOPPING = auto()
    STOPPED = auto()
    FAILED = auto()


class EngineController:
    """Start one worker per rank without opening a frontend result socket.

    The controller owns the supplied MPI session. The caller owns any supplied IPC directory.
    """

    READY_SIGNAL = b"READY"
    WORKER_PROCESS_IDENTITIES_SIGNAL = b"WORKER_PROCESS_IDENTITIES"

    def __init__(
        self,
        config: SupervisedEngineConfig | None = None,
        *,
        num_lanes: int = 1,
        model_world_size: int = 1,
        mpi_session: MpiSession | None = None,
        shutdown_timeout_s: float = 60.0,
        startup_timeout_s: float | None = None,
        on_worker_death: Callable[[BaseException], None] | None = None,
        postproc_worker_config: PostprocWorkerConfig | None = None,
    ) -> None:
        if postproc_worker_config and postproc_worker_config.enabled:
            raise StrictProtoWireError("Supervised engines cannot use postprocess workers")
        if model_world_size < 1:
            raise ValueError("model_world_size must be positive")
        if shutdown_timeout_s is None:
            raise ValueError("Shutdown requires a finite timeout")
        for timeout in (shutdown_timeout_s, startup_timeout_s):
            if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
                raise ValueError("Timeout must be finite and nonnegative")
        self.shutdown_timeout_s = shutdown_timeout_s
        self.startup_timeout_s = startup_timeout_s
        if mpi_session is not None:
            if getattr(mpi_session, "_wait_shutdown", False):
                raise ValueError(
                    "EngineController does not support MpiPoolSession(wait_shutdown=True) "
                    "because its unbounded exit wait can exceed shutdown_timeout_s"
                )
            validate_session_world_size(mpi_session, model_world_size)
        self._directory = None
        if config is None:
            self._directory = tempfile.TemporaryDirectory(prefix="eng-")
            try:
                config = SupervisedEngineConfig.allocate(num_lanes, self._directory.name)
            except ValueError:
                self._directory.cleanup()
                raise
        self.config = config
        self.model_world_size = model_world_size
        self.mpi_session = mpi_session
        self.mpi_futures: list[Future] = []
        self._processes = WorkerProcessMonitor()
        self._stop = threading.Event()
        self._monitor: threading.Thread | None = None
        self._on_worker_death = on_worker_death
        self.failure: BaseException | None = None
        self.response_shm_token: str | None = None
        self._postproc_worker_config = postproc_worker_config
        self._state = _State.NEW
        self._condition = threading.Condition()
        self._submitted = False
        self._owner_ack_received = False

    def start(
        self,
        *,
        worker_cls: type = GenerationExecutorWorker,
        postproc_worker_config: PostprocWorkerConfig | None = None,
        **worker_kwargs,
    ) -> None:
        """Launch the pool and wait for both startup messages."""
        if postproc_worker_config and postproc_worker_config.enabled:
            raise StrictProtoWireError("Supervised engines cannot use postprocess workers")
        postproc_worker_config = postproc_worker_config or self._postproc_worker_config
        with self._condition:
            if self._state != _State.NEW or self._stop.is_set():
                raise RuntimeError("EngineController cannot restart")
            self._state = _State.STARTING
        deadline = (
            None if self.startup_timeout_s is None else time.monotonic() + self.startup_timeout_s
        )
        config = self.config
        try:
            with closing(
                IpcQueue(is_server=True, socket_type=zmq.ROUTER, name="engine_init_status")
            ) as status:
                # External registrations exist only if the driver loaded the model registry.
                registry = sys.modules.get("tensorrt_llm._torch.models.modeling_utils")

                worker_kwargs.pop("tokenizer", None)
                worker_kwargs.setdefault("is_llm_executor", False)
                worker_kwargs.setdefault("log_level", logger.level)
                queues = config.worker_queues(status.address)
                modules = registry.export_external_model_modules() if registry else None
                with self._condition:
                    self._check_startup(deadline)
                    if self.mpi_session is None:
                        self.mpi_session = MpiPoolSession(n_workers=self.model_world_size)
                    self._check_startup(deadline)
                    # Submission can fail after the pool has already launched some ranks.
                    self._submitted = True
                    self.mpi_futures = self.mpi_session.submit(
                        worker_main,
                        worker_cls=worker_cls,
                        worker_queues=queues,
                        postproc_worker_config=postproc_worker_config,
                        worker_process_identities_signal=self.WORKER_PROCESS_IDENTITIES_SIGNAL,
                        ready_signal=self.READY_SIGNAL,
                        control_addr=config.control_addr,
                        hmac_key=config.rpc_hmac_key,
                        _torch_external_model_modules=modules,
                        **worker_kwargs,
                    )
                self._wait_ready(status, deadline)
            monitor = threading.Thread(target=self._watch, name="engine_monitor", daemon=True)
            with self._condition:
                self._check_startup(deadline)
                monitor.start()
                self._monitor = monitor
                self._state = _State.RUNNING
        except BaseException as exc:
            # The startup thread owns all partial resources until it publishes RUNNING.
            with self._condition:
                self.failure = exc
                self._stop.set()
                self._state = _State.STOPPING
            self._teardown()
            log_startup_error(exc, "Supervised engine initialization failed")
            raise

    def _check_startup(self, deadline: float | None) -> float:
        if self._stop.is_set():
            raise RuntimeError("Engine startup cancelled")
        if deadline is None:
            return 0.1
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Engine startup timed out")
        return min(remaining, 0.1)

    def _wait_ready(self, queue: IpcQueue, deadline: float | None) -> None:
        registered = False
        while True:
            if queue.poll(self._check_startup(deadline)):
                status = queue.get()
                signal = status[0]
                if signal == self.WORKER_PROCESS_IDENTITIES_SIGNAL:
                    if len(status) != 3 or len(status[2]) != self.model_world_size:
                        raise RuntimeError("Invalid worker identities")
                    self._processes.register(status[2])
                    credentials = (self.config.owner_shutdown_addr, self.config.owner_hmac_key)
                    queue.put(("IDENTITIES_ACK", credentials))
                    registered = True
                    continue
                if signal != self.READY_SIGNAL:
                    queue.put("ERROR_ACK")
                    info = (
                        status[2]
                        if len(status) > 2 and isinstance(status[2], StartupErrorInfo)
                        else None
                    )
                    logger.error(f"Worker initialization failed: {status[1]}")
                    raise wrap_worker_startup_error(
                        "Executor worker returned error", info
                    ) from signal
                if (
                    not registered
                    or len(status) != 4
                    or not isinstance(status[3], str)
                    or not status[3]
                ):
                    raise RuntimeError("Invalid supervised READY message")
                self.response_shm_token = status[3]
                queue.put("READY_ACK")
                return
            error = self._worker_error()
            if error is not None:
                raise error

    def _worker_error(self, *, stopping: bool = False) -> BaseException | None:
        exited = False
        for future in self.mpi_futures:
            if future.done():
                exited = True
                if future.cancelled():
                    return RuntimeError("MPI worker cancelled")
                if (error := future.exception()) is not None:
                    return error
        if exited and not stopping:
            return RuntimeError("MPI worker exited unexpectedly")
        dead = self._processes.find_dead_worker()
        if dead is not None:
            return RuntimeError(f"MPI worker rank {dead.rank} (pid {dead.pid}) exited unexpectedly")
        check = getattr(self.mpi_session, "check_worker_error", None)
        return check() if check else None

    def _watch(self) -> None:
        while not self._stop.wait(0.05):
            try:
                error = self._worker_error()
            except Exception as exc:
                error = exc
            if error is not None:
                with self._condition:
                    if self._stop.is_set():
                        return
                    self.failure = error
                if self._on_worker_death is not None:
                    self._on_worker_death(error)
                return

    def build_attach_info(self, lane_id: int) -> dict:
        """Return the JSON fields for one frontend without the owner credentials."""
        config = self.config
        if not 0 <= lane_id < len(config.result_addrs):
            raise ValueError("Invalid supervised lane_id")
        return dict(
            mode="supervised",
            lane_id=lane_id,
            engine_epoch=config.engine_epoch,
            model_world_size=self.model_world_size,
            request_addr=config.request_addr,
            result_addrs=list(config.result_addrs),
            hmac_key=config.hmac_key.hex(),
            control_addr=config.control_addr,
            rpc_hmac_key=config.rpc_hmac_key.hex(),
            rcvhwm=config.rcvhwm,
            sndhwm=config.sndhwm,
        )

    def shutdown(self) -> None:
        """Cancel startup or stop the workers after all frontends exit."""
        # Cancel before acquiring the lock so a slow pool constructor cannot proceed to submit.
        self._stop.set()
        with self._condition:
            if self._state in (_State.STARTING, _State.STOPPING):
                if threading.current_thread() is not self._monitor:
                    self._condition.wait_for(lambda: self._state in (_State.STOPPED, _State.FAILED))
                return
            if self._state in (_State.STOPPED, _State.FAILED):
                return
            self._state = _State.STOPPING
        self._teardown()

    def _stop_workers(self, deadline: float, *, leader_only: bool = False) -> None:
        config = self.config
        with closing(
            IpcQueue(
                (config.owner_shutdown_addr, config.owner_hmac_key),
                is_server=False,
                socket_type=zmq.DEALER,
                # Keep queued replies readable when rank zero closes its ROUTER.
                socket_options={zmq.LINGER: 0},
                serve_engine_wire_strict=True,
                name="engine_owner_shutdown",
            )
        ) as owner:
            if not send_shutdown_sentinel(owner, strict=True, timeout_ms=0):
                raise RuntimeError("Owner shutdown delivery failed")
            self._wait_for_exit(deadline, owner, leader_only=leader_only)

    def _leader_is_dead(self) -> bool:
        if self._processes.find_dead_worker(rank=0) is not None:
            return True
        return bool(self.mpi_futures) and all(future.done() for future in self.mpi_futures)

    def _wait_for_exit(
        self, deadline: float, owner: IpcQueue, *, leader_only: bool = False
    ) -> None:
        deferred_error: BaseException | None = None
        while True:
            if leader_only:
                dead = self._processes.find_dead_worker(rank=0)
                if dead is not None:
                    raise deferred_error or RuntimeError(
                        f"MPI worker rank {dead.rank} (pid {dead.pid}) exited unexpectedly"
                    )
                if self._owner_ack_received:
                    if deferred_error is not None:
                        raise deferred_error
                    return
                if self.mpi_futures and all(future.done() for future in self.mpi_futures):
                    if deferred_error is not None:
                        raise deferred_error
                    for future in self.mpi_futures:
                        if not future.cancelled() and (err := future.exception()) is not None:
                            raise err
                    raise RuntimeError("MPI leader exited without owner shutdown ACK")
                pending = []
            else:
                error = self._worker_error(stopping=True)
                if error is not None:
                    if self.response_shm_token and not self._leader_is_dead():
                        deferred_error = error
                        leader_only = True
                        continue
                    raise error
                pending = [future for future in self.mpi_futures if not future.done()]
                if self._owner_ack_received and not pending:
                    for future in self.mpi_futures:
                        future.result(timeout=0)
                    return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if deferred_error is not None:
                    raise deferred_error
                raise TimeoutError(
                    f"Shutdown timed out with {len(pending)} MPI worker(s) pending "
                    f"and owner ACK received={self._owner_ack_received}"
                )
            interval = min(0.05, remaining)
            if self._owner_ack_received:
                wait(pending, timeout=interval)
                continue
            try:
                frame = owner.get(timeout=interval)
            except Empty:
                continue
            ack = unpack_raw_frame(frame.data, owner.hmac_key, verify_hmac=False)
            if ack != (ChannelTag.SHUTDOWN_SENTINEL, 1, b""):
                raise StrictProtoWireError("Invalid owner shutdown ACK")
            self._owner_ack_received = True

    def _publisher_may_be_alive(self) -> bool:
        errors = [self.failure]
        for future in self.mpi_futures:
            if future.done() and not future.cancelled():
                errors.append(future.exception())
        return any(
            err is not None
            and (
                "await_response_thread did not stop" in str(err)
                or "Response publisher is still running" in str(err)
            )
            for err in errors
        )

    def _sweep_after_exit(self, token: str) -> None:
        if self._processes.find_dead_worker(rank=0) is not None:
            sweep_worker_response_shm(token)
            return
        pending = {future for future in self.mpi_futures if not future.done()}
        if self._owner_ack_received or (
            self.mpi_futures and not pending and not self._publisher_may_be_alive()
        ):
            sweep_worker_response_shm(token)
            return

        logger.warning("Skipping immediate response SHM sweep because rank 0 may still publish")
        if not pending:
            return
        # Abandon does not stop running workers. Sweep once the last future completes.
        lock = threading.Lock()

        def completed(future: Future) -> None:
            with lock:
                pending.remove(future)
                if not pending and not self._publisher_may_be_alive():
                    sweep_worker_response_shm(token)

        for future in tuple(pending):
            future.add_done_callback(completed)

    def _close_session(self, deadline: float) -> None:
        session = self.mpi_session
        if session is None:
            return
        # READY can precede a monitor startup failure or a non-leader worker failure.
        # In either case rank zero may still be polling and needs the owner stop sentinel.
        leader_alive_after_failure = (
            self.failure is not None
            and bool(self.response_shm_token)
            and not self._leader_is_dead()
        )
        if self._submitted and (self.failure is None or leader_alive_after_failure):
            try:
                self._stop_workers(deadline, leader_only=leader_alive_after_failure)
            except BaseException as exc:
                # MPI futures can propagate any worker exception.
                self.failure = self.failure or exc
                logger.error(f"Supervised engine shutdown failed: {exc}")
        if self._submitted and self.failure is not None:
            # A dead pool cannot complete a blocking shutdown, even after an abort timeout.
            abandon = getattr(session, "abandon", None)
            if abandon is not None:
                abandon()
            else:
                session.shutdown_abort(grace=0, reason=self.failure)
        else:
            session.shutdown(wait=False)

    def _teardown(self) -> None:
        deadline = time.monotonic() + self.shutdown_timeout_s
        try:
            with ExitStack() as cleanup:
                if self._directory is not None:
                    cleanup.callback(self._directory.cleanup)
                cleanup.callback(self._processes.close)
                if self.response_shm_token:
                    cleanup.callback(self._sweep_after_exit, self.response_shm_token)
                monitor = self._monitor
                if monitor is not None and monitor is not threading.current_thread():
                    monitor.join(timeout=max(0, deadline - time.monotonic()))
                self._close_session(deadline)
        except Exception as exc:
            # Always release concurrent shutdown callers and preserve the first worker failure.
            self.failure = self.failure or exc
            logger.error(f"Engine cleanup failed: {exc}")
        finally:
            with self._condition:
                self._state = _State.FAILED if self.failure is not None else _State.STOPPED
                self._condition.notify_all()
