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
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, wait
from contextlib import ExitStack, closing
from enum import Enum, auto
from pathlib import Path
from queue import Empty

import zmq

from ..._startup_errors import StartupErrorInfo, log_startup_error, wrap_worker_startup_error
from ...contracts.engine.v1.wire_codec import sweep_shm_token
from ...executor.ipc import IpcQueue
from ...executor.mpi_session import (
    MpiPoolSession,
    MpiSession,
    RemoteMpiCommSessionClient,
    check_batch_error,
    is_pre_dispatch_failure,
    validate_session_world_size,
)
from ...executor.utils import (
    PostprocWorkerConfig,
    SupervisedEngineConfig,
    supervised_dead_marker_name,
    supervised_request_shm_token,
)
from ...executor.worker import GenerationExecutorWorker, worker_main
from ...executor.worker_process_monitor import WorkerProcessMonitor
from ...executor.zmq_wire.transport import (
    ENGINE_DEAD_SENTINEL_SUB_TAG,
    ChannelTag,
    StrictProtoWireError,
    pack_raw_frame,
    unpack_raw_frame,
)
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
        self._request_shm_token = supervised_request_shm_token(self.config.engine_epoch)
        self._postproc_worker_config = postproc_worker_config
        self._state = _State.NEW
        self._condition = threading.Condition()
        self._submitted = False
        self._submit_thread: threading.Thread | None = None
        self._submit_done = False
        self._remote_error: BaseException | None = None
        self._remote_stop = threading.Event()
        self._remote_done = threading.Event()
        self._remote_deadline: float | None = None
        self._teardown_started_while_submitting = False
        self._session_teardown_lock = threading.Lock()
        self._owner_ack_received = False
        self._frontends_notified_dead_level = 0
        self._dead_marker_published_level = 0
        self._marker_lock = threading.Lock()
        self._deferred_shm_attach: Callable[[Sequence[Future]], None] | None = None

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
                    session = self.mpi_session
                if session is None:
                    pool_done = threading.Event()
                    pool_result: dict[str, object] = {}

                    def _create_pool() -> None:
                        try:
                            created = MpiPoolSession(n_workers=self.model_world_size)
                        except BaseException as exc:
                            pool_result["error"] = exc
                            with self._condition:
                                pool_done.set()
                                self._condition.notify_all()
                            return
                        late_pool = False
                        with self._condition:
                            if self._state in (_State.STOPPING, _State.STOPPED, _State.FAILED):
                                late_pool = True
                            else:
                                self.mpi_session = created
                                pool_result["session"] = created
                            pool_done.set()
                            self._condition.notify_all()
                        if late_pool:
                            with self._session_teardown_lock:
                                try:
                                    created.shutdown(wait=False)
                                except Exception as exc:  # noqa: BLE001 - best-effort late cleanup
                                    logger.debug(f"Late MPI pool shutdown failed (ignored): {exc}")

                    threading.Thread(
                        target=_create_pool, name="engine_mpi_pool_create", daemon=True
                    ).start()
                    while True:
                        timeout = self._check_startup(deadline)
                        with self._condition:
                            if pool_done.is_set():
                                break
                            if self._stop.is_set():
                                self._check_startup(deadline)
                            self._condition.wait(timeout=timeout)
                    if "error" in pool_result:
                        err = pool_result["error"]
                        assert isinstance(err, BaseException)
                        raise err
                    session = self.mpi_session
                    assert session is not None
                    with self._condition:
                        self._check_startup(deadline)
                with self._condition:
                    self._check_startup(deadline)
                submit_done = threading.Event()
                submit_result: dict[str, object] = {}

                def _run_submit() -> None:
                    late_reason: BaseException | None = None
                    try:
                        # Thread.start() can be interrupted after the new thread
                        # starts. The dispatching thread owns this transition.
                        with self._condition:
                            self._check_startup(deadline)
                            self._submitted = True
                        futures = session.submit(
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
                    except BaseException as exc:
                        submit_result["error"] = exc
                        should_abort = False
                        with self._condition:
                            self._submit_done = True
                            # A custom session can raise after dispatching a live leader.
                            if is_pre_dispatch_failure(exc, session):
                                self._submitted = False
                            deferred_attach = self._deferred_shm_attach
                            self._deferred_shm_attach = None
                            if self._teardown_started_while_submitting and self._submitted:
                                late_reason = self.failure or exc
                                should_abort = True
                            submit_done.set()
                            self._condition.notify_all()
                        if deferred_attach is not None and not self._submitted:
                            deferred_attach(())
                        if should_abort and late_reason is not None:
                            with self._session_teardown_lock:
                                self._abort_session(session, late_reason)
                        return
                    should_abort = False
                    with self._condition:
                        self.mpi_futures = futures
                        self._submit_done = True
                        deferred_attach = self._deferred_shm_attach
                        self._deferred_shm_attach = None
                        if self._teardown_started_while_submitting:
                            late_reason = self.failure or RuntimeError(
                                "Engine startup cancelled during MPI submission"
                            )
                            should_abort = True
                        submit_done.set()
                        self._condition.notify_all()
                    if deferred_attach is not None:
                        deferred_attach(futures)
                    if should_abort and late_reason is not None:
                        with self._session_teardown_lock:
                            self._abort_session(session, late_reason)
                    elif isinstance(session, RemoteMpiCommSessionClient):
                        self._watch_remote(session)

                submit_thread = threading.Thread(
                    target=_run_submit, name="engine_mpi_submit", daemon=True
                )
                with self._condition:
                    self._submit_thread = submit_thread
                submit_thread.start()
                while True:
                    timeout = self._check_startup(deadline)
                    with self._condition:
                        if submit_done.is_set():
                            break
                        if self._stop.is_set():
                            self._check_startup(deadline)
                        self._condition.wait(timeout=timeout)
                if "error" in submit_result:
                    err = submit_result["error"]
                    assert isinstance(err, BaseException)
                    raise err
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

        if isinstance(session, RemoteMpiCommSessionClient):
            # The socket owner keeps the submit closure alive after READY.
            del worker_kwargs, modules

    def _watch_remote(self, session: RemoteMpiCommSessionClient) -> None:
        """Keep health checks on the thread that sent the PAIR request."""
        try:
            while not self._remote_stop.wait(0.05):
                if (error := session.peek_worker_error()) is not None:
                    self._remote_error = error
                    return
            if self._remote_deadline is not None:
                session._check_shutdown_health(self._remote_deadline)
        except BaseException as exc:
            self._remote_error = exc
        finally:
            self._remote_done.set()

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
        if isinstance(self.mpi_session, RemoteMpiCommSessionClient):
            return self._remote_error
        return check_batch_error(self.mpi_session, self.mpi_futures)

    def _dead_marker_path(self) -> Path:
        return Path(self.config.ipc_dir).resolve() / supervised_dead_marker_name(
            self.config.engine_epoch
        )

    def _write_dead_marker(self, level: int, message: bytes) -> bool:
        marker = self._dead_marker_path()
        with self._marker_lock:
            if self._dead_marker_published_level >= level:
                return True
            tmp = marker.with_suffix(".tmp")
            tmp_created = False
            try:
                if not marker.parent.exists():
                    # A removed IPC directory already prevents late frontends
                    # from submitting once they check marker.parent.exists().
                    self._dead_marker_published_level = max(
                        self._dead_marker_published_level, level
                    )
                    return True
                if not marker.parent.is_dir():
                    return False
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                tmp_created = True
                try:
                    os.write(fd, message)
                finally:
                    os.close(fd)
                os.replace(tmp, marker)
                tmp_created = False
                self._dead_marker_published_level = level
                return True
            except OSError as exc:
                if tmp_created:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                logger.debug(f"Failed to write supervised engine_dead marker (ignored): {exc}")
                return False

    def _publish_external_dir_shutdown_marker(self) -> bool:
        """Publish an epoch-scoped dead marker in a caller-owned IPC dir before sweeping SHM."""
        leader_confirmed_dead = (
            not self._submitted
            or self._owner_ack_received
            or self._processes.find_dead_worker(rank=0) is not None
            or (bool(self.mpi_futures) and all(future.done() for future in self.mpi_futures))
        )
        target_level = 2 if leader_confirmed_dead else 1
        prefix = b"leader_dead:" if leader_confirmed_dead else b"unavailable:"
        detail = (
            (str(self.failure) or type(self.failure).__name__)
            if self.failure is not None
            else "Supervised engine shut down"
        ).encode("utf-8", errors="replace")[: 4096 - len(prefix)]
        return self._write_dead_marker(target_level, prefix + detail)

    def _notify_frontends_worker_death(
        self,
        error: BaseException,
        *,
        leader_dead: bool = False,
        deadline: float | None = None,
    ) -> None:
        target_level = 2 if leader_dead else 1
        with self._condition:
            if self._frontends_notified_dead_level >= target_level:
                return
            self._frontends_notified_dead_level = target_level
        prefix = b"leader_dead:" if leader_dead else b"unavailable:"
        detail = (str(error) or type(error).__name__).encode("utf-8", errors="replace")[
            : 4096 - len(prefix)
        ]
        message = prefix + detail
        self._write_dead_marker(target_level, message)
        existing_addrs = [
            addr
            for addr in self.config.result_addrs
            if not addr.startswith("ipc://") or Path(addr[len("ipc://") :]).exists()
        ]
        if not existing_addrs:
            return
        max_broadcast_s = min(self.shutdown_timeout_s, 1.0)
        now = time.monotonic()
        broadcast_deadline = (
            min(deadline, now + max_broadcast_s) if deadline is not None else now + max_broadcast_s
        )
        if broadcast_deadline <= now:
            return
        frame = pack_raw_frame(
            ChannelTag.SHUTDOWN_SENTINEL,
            ENGINE_DEAD_SENTINEL_SUB_TAG,
            message,
            self.config.hmac_key,
        )
        for index, addr in enumerate(existing_addrs):
            remaining_ms = int((broadcast_deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0:
                break
            lanes_left = len(existing_addrs) - index
            lane_budget_ms = max(1, min(150, remaining_ms // lanes_left))
            send_ms = max(1, (lane_budget_ms * 2) // 3)
            linger_ms = max(0, lane_budget_ms - send_ms)
            try:
                with closing(
                    IpcQueue(
                        (addr, self.config.hmac_key),
                        is_server=False,
                        socket_type=zmq.PUSH,
                        socket_options={
                            zmq.IMMEDIATE: 1,
                            zmq.SNDHWM: 1,
                            zmq.LINGER: linger_ms,
                        },
                        serve_engine_wire_strict=True,
                        name="engine_death_notify",
                    )
                ) as lane:
                    lane.send_raw_noblock(frame, timeout_ms=send_ms)
            except Exception as exc:  # noqa: BLE001 - best-effort broadcast
                logger.debug(f"Failed to push engine_dead frame to {addr} (ignored): {exc}")

    def _watch(self) -> None:
        while not self._stop.wait(0.05):
            try:
                error = self._worker_error()
            except Exception as exc:
                error = exc
            if error is not None:
                with self._condition:
                    stopping = self._stop.is_set()
                    if self.failure is None:
                        self.failure = error
                self._notify_frontends_worker_death(error, leader_dead=self._leader_is_dead())
                if not stopping and self._on_worker_death is not None:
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
            dead_marker_path=str(self._dead_marker_path()),
            model_world_size=self.model_world_size,
            request_addr=config.request_addr,
            result_addrs=list(config.result_addrs),
            hmac_key=config.hmac_key.hex(),
            control_addr=config.control_addr,
            rpc_hmac_key=config.rpc_hmac_key.hex(),
            rcvhwm=config.rcvhwm,
            sndhwm=config.sndhwm,
            bounded_send_timeout_ms=config.bounded_send_timeout_ms,
        )

    def shutdown(self) -> None:
        """Cancel startup or stop the workers after all frontends exit."""
        # Cancel before acquiring the lock so a slow pool constructor cannot proceed to submit.
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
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
            send_timeout_ms = min(500, max(0, int((deadline - time.monotonic()) * 1000)))
            if not send_shutdown_sentinel(owner, strict=True, timeout_ms=send_timeout_ms):
                raise RuntimeError("Owner shutdown delivery failed")
            self._wait_for_exit(deadline, owner, leader_only=leader_only)

    def _leader_is_dead(self) -> bool:
        if self._processes.find_dead_worker(rank=0) is not None:
            return True
        return bool(self.mpi_futures) and all(future.done() for future in self.mpi_futures)

    def _try_read_owner_ack(self, owner: IpcQueue, *, timeout: float) -> bool:
        try:
            frame = owner.get(timeout=timeout)
        except Empty:
            return False
        ack = unpack_raw_frame(frame.data, owner.hmac_key, verify_hmac=False)
        if ack != (ChannelTag.SHUTDOWN_SENTINEL, 1, b""):
            raise StrictProtoWireError("Invalid owner shutdown ACK")
        self._owner_ack_received = True
        return True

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
                    if not self._owner_ack_received:
                        self._try_read_owner_ack(owner, timeout=0)
                    if self._owner_ack_received:
                        if deferred_error is not None:
                            raise deferred_error
                        return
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
                    if isinstance(self.mpi_session, RemoteMpiCommSessionClient):
                        # The ACK covers rank zero. Check for readable peer errors
                        # without waiting for all remote ranks to finish.
                        self._remote_deadline = deadline
                        self._remote_stop.set()
                        if not self._remote_done.wait(max(0, deadline - time.monotonic())):
                            raise TimeoutError("Remote MPI health scan timed out")
                        if self._remote_error is not None:
                            raise self._remote_error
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
            self._try_read_owner_ack(owner, timeout=interval)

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

    def _sweep_after_exit(self) -> None:
        response_token = self.response_shm_token
        request_token: str | None = self._request_shm_token
        if not response_token and not request_token:
            return

        def publish_rejection() -> bool:
            # The refusal can arrive after the first external marker.
            return self._directory is not None or self._publish_external_dir_shutdown_marker()

        if (
            not self._submitted
            or self._processes.find_dead_worker(rank=0) is not None
            or self._owner_ack_received
        ):
            if not self._submitted and not publish_rejection():
                return
            if response_token:
                sweep_worker_response_shm(response_token)
            if request_token:
                sweep_shm_token(request_token)
            return
        with self._condition:
            futures = tuple(self.mpi_futures)
        pending = {future for future in futures if not future.done()}
        if futures and not pending:
            # All worker futures completed: rank 0's request intake loop has exited,
            # so request-side SHM is safe to sweep even if await_response_thread timed out.
            if request_token:
                sweep_shm_token(request_token)
                request_token = None
            if response_token:
                if not self._publisher_may_be_alive():
                    sweep_worker_response_shm(response_token)
                    return
                logger.warning(
                    "Skipping immediate response SHM sweep because rank 0 may still publish"
                )
            else:
                return

        logger.warning("Skipping immediate SHM sweep because rank 0 may still be running")
        sweep_lock = threading.Lock()
        request_swept = False
        response_swept = False
        done_event = threading.Event()
        tracked_pending: set[Future] = set()

        def _sweep_once(*, check_publisher: bool) -> None:
            nonlocal request_swept, response_swept
            with sweep_lock:
                if request_token and not request_swept:
                    request_swept = True
                    sweep_shm_token(request_token)
                if response_token and not response_swept:
                    if not check_publisher or not self._publisher_may_be_alive():
                        response_swept = True
                        sweep_worker_response_shm(response_token)
                if (not request_token or request_swept) and (not response_token or response_swept):
                    done_event.set()

        def _completed(future: Future) -> None:
            with sweep_lock:
                tracked_pending.discard(future)
                all_done = not tracked_pending
            if all_done:
                _sweep_once(check_publisher=True)

        def _attach_futures(new_futures: Sequence[Future]) -> None:
            if not new_futures:
                if not self._submitted and publish_rejection():
                    _sweep_once(check_publisher=False)
                return
            to_watch: list[Future] = []
            with sweep_lock:
                if done_event.is_set():
                    return
                for future in new_futures:
                    if not future.done() and future not in tracked_pending:
                        tracked_pending.add(future)
                        to_watch.append(future)
                all_done = not tracked_pending
            if all_done:
                _sweep_once(check_publisher=True)
                return
            for future in to_watch:
                future.add_done_callback(_completed)

        is_monitoring_rank = getattr(self._processes, "is_monitoring_rank", None)
        if is_monitoring_rank is not None and is_monitoring_rank(0):
            # Hand off the rank-0 process monitor even when MPI futures are
            # still pending: a wedged mpi4py manager thread can leave futures
            # pending forever after rank 0 exits, so process exit and future
            # completion share the same one-shot sweep guard.
            handed_off_monitor = self._processes
            self._processes = WorkerProcessMonitor()

            def _watch_rank0_exit_and_sweep() -> None:
                try:
                    while not done_event.is_set():
                        if handed_off_monitor.find_dead_worker(rank=0) is not None:
                            _sweep_once(check_publisher=False)
                            return
                        done_event.wait(0.05)
                finally:
                    handed_off_monitor.close()

            threading.Thread(
                target=_watch_rank0_exit_and_sweep,
                name="engine_deferred_shm_sweep",
                daemon=True,
            ).start()

        if pending:
            # Abandon does not stop running workers. Also sweep once the last
            # future completes (e.g. when rank 0 was not registered with the
            # process monitor).
            _attach_futures(tuple(pending))
        elif not futures:
            with self._condition:
                if self._submitted and not self._submit_done and not self.mpi_futures:
                    self._deferred_shm_attach = _attach_futures
                    return
                late_futures = tuple(self.mpi_futures)
            _attach_futures(late_futures)

    @staticmethod
    def _abort_session(session: MpiSession, reason: BaseException) -> None:
        # A dead pool cannot complete a blocking shutdown, even after an abort timeout.
        abandon = getattr(session, "abandon", None)
        if abandon is not None:
            abandon()
        else:
            session.shutdown_abort(grace=0, reason=reason)

    def _run_session_teardown(self, teardown_fn: Callable[[], None], deadline: float) -> None:
        with self._condition:
            submit_thread = self._submit_thread
            if submit_thread is None or self._submit_done:
                need_async = False
            else:
                # Publish before running teardown_fn so any in-flight submit that
                # finishes concurrently is guaranteed to serialize a post-submit abort.
                self._teardown_started_while_submitting = True
                need_async = submit_thread.is_alive()
        if not need_async:
            with self._session_teardown_lock:
                teardown_fn()
            return
        # mpi4py's submit() and shutdown() share an internal lock, so run
        # teardown on a daemon thread and cap our wait to the shutdown deadline.
        errors: list[BaseException] = []

        def _call() -> None:
            try:
                with self._session_teardown_lock:
                    teardown_fn()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        thread = threading.Thread(target=_call, name="engine_mpi_abort", daemon=True)
        thread.start()
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            logger.warning(
                "MPI session teardown remained blocked behind in-flight submit; "
                "continuing after shutdown deadline"
            )
            return
        if errors:
            raise errors[0]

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
        if self.failure is not None:
            self._notify_frontends_worker_death(
                self.failure,
                leader_dead=not self._submitted
                or self._owner_ack_received
                or self._leader_is_dead(),
                deadline=deadline,
            )

        def close() -> None:
            # Consume the latest submission outcome when teardown takes ownership.
            with self._condition:
                failure = self.failure if self._submitted else None
            if failure is not None:
                self._abort_session(session, failure)
            else:
                session.shutdown(wait=False)

        self._run_session_teardown(close, deadline)

    def _teardown(self) -> None:
        deadline = time.monotonic() + self.shutdown_timeout_s
        try:
            with ExitStack() as cleanup:
                # LIFO cleanup order:
                #   1. Mark the IPC dir dead FIRST (remove controller-owned
                #      ipc_dir OR publish epoch-scoped dead marker in a
                #      caller-owned ipc_dir) (t_mark),
                #   2. Run _sweep_after_exit (t_sweep) while _processes is still
                #      open so late frontends either created SHM before t_sweep
                #      or see t_mark and unlink their unsent SHM,
                #   3. Close the active _processes monitor (resolved dynamically
                #      so a monitor handed off to a deferred sweep watcher is
                #      not closed prematurely).
                cleanup.callback(lambda: self._processes.close())
                if self._directory is not None:
                    directory = self._directory

                    def _teardown_owned_dir() -> None:
                        directory.cleanup()
                        if Path(self.config.ipc_dir).exists():
                            raise RuntimeError(
                                "Supervised engine IPC directory still exists after cleanup; "
                                "skipping SHM sweep"
                            )
                        self._sweep_after_exit()

                    cleanup.callback(_teardown_owned_dir)
                else:

                    def _teardown_external_dir() -> None:
                        if not self._publish_external_dir_shutdown_marker():
                            raise RuntimeError(
                                "Failed to publish supervised engine dead marker in external "
                                "IPC directory; skipping SHM sweep"
                            )
                        self._sweep_after_exit()

                    cleanup.callback(_teardown_external_dir)
                monitor = self._monitor
                if monitor is not None and monitor is not threading.current_thread():
                    monitor.join(timeout=max(0, deadline - time.monotonic()))
                self._close_session(deadline)
        except Exception as exc:
            # Always release concurrent shutdown callers and preserve the first worker failure.
            self.failure = self.failure or exc
            logger.error(f"Engine cleanup failed: {exc}")
        finally:
            self._remote_stop.set()
            with self._condition:
                self._state = _State.FAILED if self.failure is not None else _State.STOPPED
                self._condition.notify_all()
