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

import asyncio
import ctypes
import errno
import os
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable
from functools import partial
from multiprocessing.process import BaseProcess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import zmq
from utils.spawn_process import SpawnProcessContext, spawn_process

from tensorrt_llm._torch.visual_gen import executor as executor_module
from tensorrt_llm._torch.visual_gen.executor import DiffusionRemoteClient, run_diffusion_worker
from tensorrt_llm.visual_gen.args import CompilationConfig, ParallelConfig, VisualGenArgs
from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

pytestmark = pytest.mark.cpu_only

_THREADING_EVENT = threading.Event
_COLD_SPAWN_TIMEOUT = 120.0


def _pre_set_event() -> threading.Event:
    event = _THREADING_EVENT()
    event.set()
    return event


def _process_is_running(pid: int) -> bool:
    state = _process_state(pid)
    return state is not None and state != "Z"


def _process_state(pid: int) -> str | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return None
    return stat.rsplit(")", maxsplit=1)[1].split()[0]


def _wait_for_process_exit(pid: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while _process_is_running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _process_is_running(pid)


def _pause() -> None:
    # Keep the fixture process alive without polling or holding a Python lock.
    # SIGKILL terminates the process while blocked and never returns; the loop
    # only handles an unrelated caught signal that returns normally.
    while True:
        signal.pause()


def _exit_immediately(exitcode: int) -> None:
    os._exit(exitcode)


def _supervised_pause_worker(parent_pid: int, ready_queue) -> None:
    executor_module._start_coordinator_watchdog(parent_pid)
    ready_queue.put(os.getpid())
    ready_queue.close()
    ready_queue.join_thread()
    _pause()


def _parent_bound_worker(
    parent_pid: int,
    lifecycle_context: SpawnProcessContext,
    **_kwargs,
) -> None:
    executor_module._start_coordinator_watchdog(parent_pid)
    lifecycle_context.send("worker", os.getpid())
    _pause()


def _gil_holding_parent_bound_worker(
    parent_pid: int,
    lifecycle_context: SpawnProcessContext,
) -> None:
    executor_module._start_coordinator_watchdog(parent_pid)
    lifecycle_context.send("worker", os.getpid())
    # Flush the message before blocking the Python interpreter in a native
    # call that keeps the GIL. Only the C++ watchdog can run after this point.
    lifecycle_context.close_sender()
    pause = ctypes.PyDLL(None).pause
    pause.argtypes = []
    pause.restype = ctypes.c_int
    pause()


def _delayed_watchdog_worker(
    parent_pid: int,
    lifecycle_context: SpawnProcessContext,
) -> None:
    lifecycle_context.send("worker", os.getpid())
    lifecycle_context.close_sender()
    time.sleep(1.0)
    try:
        executor_module._start_coordinator_watchdog(parent_pid)
    except RuntimeError:
        return
    _pause()


def _forced_polling_parent_bound_worker(
    parent_pid: int,
    lifecycle_context: SpawnProcessContext,
    pidfd_error_code: int,
    **_kwargs,
) -> None:
    from tensorrt_llm.bindings.internal.testing import start_coordinator_watchdog_with_pidfd_error

    warning = start_coordinator_watchdog_with_pidfd_error(parent_pid, pidfd_error_code)
    lifecycle_context.send(
        "watchdog",
        {
            "pid": os.getpid(),
            "warning": warning,
        },
    )
    _pause()


def _lightweight_background(client: DiffusionRemoteClient) -> None:
    client.event_loop_ready.set()
    client.shutdown_event.wait()


def _rendezvous_worker(**worker_kwargs) -> None:
    # READY carries default_generation_params back to the client: report the worker's
    # OMP_NUM_THREADS through it.
    pipeline = SimpleNamespace(
        default_generation_params={"omp_num_threads": os.environ.get("OMP_NUM_THREADS")},
        extra_param_specs={},
        supports_image_edit=False,
        supports_dynamic_batching=False,
        ref_slot_specs={},
        cleanup=MagicMock(),
    )
    # The engine log line reads settings this stand-in does not have; it is tested on its own.
    with (
        patch.object(executor_module.torch.cuda, "is_available", return_value=False),
        patch.object(executor_module, "PipelineLoader") as loader,
        patch.object(executor_module.DiffusionExecutor, "_log_engine"),
    ):
        loader.return_value.load.return_value = pipeline
        run_diffusion_worker(**worker_kwargs)


def _run_temporary_constructor_coordinator(
    lifecycle_context: SpawnProcessContext,
    worker_entrypoint: Callable[..., None] = _parent_bound_worker,
) -> None:
    context = executor_module._get_mp_context("spawn")
    args = SimpleNamespace(parallel_config=SimpleNamespace(n_workers=1))
    startup_error = []
    clients = []
    worker_target = partial(
        worker_entrypoint,
        lifecycle_context=lifecycle_context,
    )

    def construct_client_from_temporary_thread() -> None:
        try:
            with (
                patch.object(
                    executor_module,
                    "_detect_external_launch",
                    return_value=None,
                ),
                patch.object(
                    executor_module,
                    "find_free_port",
                    side_effect=[29501, 29502],
                ),
                patch.object(
                    executor_module.dist, "TCPStore", return_value=SimpleNamespace(port=29500)
                ),
                patch.object(
                    executor_module,
                    "get_ip_address",
                    return_value="127.0.0.1",
                ),
                patch.object(
                    executor_module,
                    "_get_mp_context",
                    return_value=context,
                ),
                patch.object(
                    executor_module,
                    "run_diffusion_worker",
                    worker_target,
                ),
                patch.object(
                    DiffusionRemoteClient,
                    "_serve_forever_thread",
                    _lightweight_background,
                ),
                patch.object(DiffusionRemoteClient, "_wait_ready"),
                patch.object(executor_module, "_register_atexit"),
            ):
                clients.append(DiffusionRemoteClient(args=args))
        except BaseException as error:
            startup_error.append(error)

    constructor = threading.Thread(target=construct_client_from_temporary_thread)
    constructor.start()
    constructor.join(timeout=30.0)
    if constructor.is_alive() or startup_error or not clients:
        raise RuntimeError(f"client startup failed: {startup_error!r}")
    lifecycle_context.send("constructor")
    _pause()


def _run_parent_death_coordinator(
    lifecycle_context: SpawnProcessContext,
    worker_target: Callable[..., None] = _parent_bound_worker,
) -> None:
    context = executor_module._get_mp_context("spawn")
    worker = context.Process(
        target=worker_target,
        args=(os.getpid(), lifecycle_context),
    )
    worker.start()
    worker.join()


def _run_worker_containment_coordinator(
    lifecycle_context: SpawnProcessContext,
    worker_count: int,
    begin_monitoring,
) -> None:
    context = executor_module._get_mp_context("spawn")
    ready_queue = context.Queue()
    workers = [
        context.Process(
            target=_supervised_pause_worker,
            args=(os.getpid(), ready_queue),
        )
        for _ in range(worker_count)
    ]
    for worker in workers:
        worker.start()

    try:
        ready_deadline = time.monotonic() + _COLD_SPAWN_TIMEOUT
        worker_pids = [
            ready_queue.get(timeout=max(0.0, ready_deadline - time.monotonic())) for _ in workers
        ]
        lifecycle_context.send("workers", worker_pids)

        if not begin_monitoring.wait(timeout=30.0):
            raise TimeoutError("parent did not release worker monitoring")

        client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
        client.worker_processes = workers
        client._worker_spawner = executor_module._WorkerProcessSpawner(workers)
        client._ext_worker_thread = None
        client._monitor_worker_liveness = True
        client._worker_failure = None
        client._shutdown_started = False
        client._request_to_send = None
        client.shutdown_event = threading.Event()
        client.response_event = threading.Event()

        containment_deadline = time.monotonic() + 10.0
        while client._worker_failure is None and time.monotonic() < containment_deadline:
            worker_failure = client._check_worker_liveness()
            if worker_failure is not None:
                client._abort_worker_group(worker_failure)
            time.sleep(0.001)
        if client._worker_failure is None:
            raise TimeoutError("coordinator did not detect the killed workers")

        lifecycle_context.send(
            "contained",
            {
                "failure": client._worker_failure,
                "exitcodes": [worker.exitcode for worker in workers],
            },
        )
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
            worker.join(timeout=10.0)
        ready_queue.close()
        ready_queue.join_thread()


def _run_worker_watchdog_coordinator(
    lifecycle_context: SpawnProcessContext,
    worker_count: int,
) -> None:
    """Spawn supervised workers, then remain alive until the test kills us."""
    context = executor_module._get_mp_context("spawn")
    ready_queue = context.Queue()
    workers = [
        context.Process(
            target=_supervised_pause_worker,
            args=(os.getpid(), ready_queue),
        )
        for _ in range(worker_count)
    ]
    for worker in workers:
        worker.start()

    ready_deadline = time.monotonic() + _COLD_SPAWN_TIMEOUT
    worker_pids = [
        ready_queue.get(timeout=max(0.0, ready_deadline - time.monotonic())) for _ in workers
    ]
    ready_queue.close()
    ready_queue.join_thread()
    lifecycle_context.send("workers", worker_pids)
    lifecycle_context.close_sender()
    _pause()


def _run_sigint_during_shutdown(lifecycle_context: SpawnProcessContext) -> None:
    # Batch launchers may start the test process with SIGINT ignored or
    # blocked. Establish the ordinary interactive Python disposition that
    # this scenario is intended to exercise before creating helper threads.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})

    context = executor_module._get_mp_context("spawn")
    worker = context.Process(target=_pause)
    worker.start()

    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._shutdown_lock = threading.Lock()
    client._shutdown_started = False
    client._shutdown_complete = threading.Event()
    client._shutdown_error = None
    client._shutdown_thread = None
    client.pending_requests = executor_module.queue.Queue()
    client.background_thread = MagicMock()
    client.background_thread.is_alive.return_value = False
    client.shutdown_event = threading.Event()
    client.worker_processes = [worker]
    client._worker_spawner = None
    client._ext_worker_thread = None

    reap_started = threading.Event()
    real_reap_worker_process = executor_module._reap_worker_process

    def reap_worker_process(process) -> bool:
        reap_started.set()
        return real_reap_worker_process(process)

    def interrupt_shutdown() -> None:
        if not reap_started.wait(timeout=10.0):
            return
        os.kill(os.getpid(), signal.SIGINT)

    interrupt_thread = threading.Thread(target=interrupt_shutdown, daemon=True)
    try:
        with patch.object(
            executor_module,
            "_reap_worker_process",
            side_effect=reap_worker_process,
        ):
            interrupt_thread.start()
            try:
                client.shutdown()
            except KeyboardInterrupt:
                lifecycle_context.send(
                    "shutdown",
                    {
                        "complete": client._shutdown_complete.is_set(),
                        "worker_exitcode": worker.exitcode,
                    },
                )
            else:
                raise RuntimeError("SIGINT was not delivered after worker reap started")
    finally:
        interrupt_thread.join(timeout=10.0)
        if worker.is_alive():
            worker.kill()
        worker.join(timeout=10.0)


def _assert_temporary_constructor_worker_lifecycle() -> None:
    worker_pid = None
    try:
        with spawn_process(_run_temporary_constructor_coordinator) as coordinator:
            messages = coordinator.receive_many("constructor", "worker")
            worker_pid = messages["worker"]

            # The temporary constructor thread is gone. The process-scoped
            # watchdog must follow the coordinator rather than that thread.
            time.sleep(1.0)
            assert coordinator.is_alive
            assert _process_is_running(worker_pid)

            coordinator.kill()
            assert coordinator.wait() == -signal.SIGKILL
            _wait_for_process_exit(worker_pid)
    finally:
        if worker_pid is not None and _process_is_running(worker_pid):
            os.kill(worker_pid, signal.SIGKILL)


def test_worker_starts_native_watchdog_before_initialization() -> None:
    class StopWorker(BaseException):
        pass

    events = []

    def start_coordinator_watchdog(parent_pid):
        events.append(("coordinator_watchdog", parent_pid))
        return "using parent-PID polling fallback"

    def log_warning(message):
        events.append(("warning", message))

    def set_log_level(log_level):
        events.append(("log_level", log_level))
        raise StopWorker

    with (
        patch.object(
            executor_module,
            "_start_coordinator_watchdog",
            side_effect=start_coordinator_watchdog,
        ),
        patch.object(executor_module.logger, "warning", side_effect=log_warning),
        patch.object(executor_module.logger, "set_level", side_effect=set_log_level),
        pytest.raises(StopWorker),
    ):
        executor_module.run_diffusion_worker(
            rank=0,
            world_size=1,
            master_addr="127.0.0.1",
            master_port=29500,
            request_queue_addr=None,
            response_queue_addr=None,
            visual_gen_args=MagicMock(),
            parent_pid=123,
        )

    assert events == [
        ("coordinator_watchdog", 123),
        (
            "warning",
            "VisualGen worker coordinator watchdog: using parent-PID polling fallback",
        ),
        ("log_level", "info"),
    ]


def test_worker_watchdog_failure_is_fatal_before_initialization() -> None:
    with (
        patch.object(
            executor_module,
            "_start_coordinator_watchdog",
            side_effect=RuntimeError("watchdog thread unavailable"),
        ),
        patch.object(executor_module.logger, "set_level") as set_log_level,
        pytest.raises(RuntimeError, match="watchdog thread unavailable"),
    ):
        executor_module.run_diffusion_worker(
            rank=0,
            world_size=1,
            master_addr="127.0.0.1",
            master_port=29500,
            request_queue_addr=None,
            response_queue_addr=None,
            visual_gen_args=MagicMock(),
            parent_pid=123,
        )

    set_log_level.assert_not_called()


def test_worker_failure_propagates_to_external_launcher() -> None:
    with (
        patch.object(
            executor_module.logger,
            "set_level",
            side_effect=RuntimeError("worker initialization failed"),
        ),
        patch.object(executor_module.logger, "error") as log_error,
        patch.object(executor_module.traceback, "print_exc") as print_exc,
        pytest.raises(RuntimeError, match="worker initialization failed"),
    ):
        executor_module.run_diffusion_worker(
            rank=1,
            world_size=2,
            master_addr="127.0.0.1",
            master_port=29500,
            request_queue_addr=None,
            response_queue_addr=None,
            visual_gen_args=MagicMock(),
        )

    log_error.assert_called_once_with("Worker failed: worker initialization failed")
    print_exc.assert_called_once_with()


@pytest.mark.parametrize(
    ("rank", "in_client_process", "error_type", "failure_stage", "expected_exit"),
    [
        (0, True, executor_module.CeTransportUnrecoverableError, "serve", True),
        (0, True, executor_module.CeTransportUnrecoverableError, "setup", True),
        (0, False, executor_module.CeTransportUnrecoverableError, "serve", False),
        (1, False, executor_module.CeTransportUnrecoverableError, "serve", False),
        (0, True, RuntimeError, "serve", False),
        (0, True, RuntimeError, "setup", False),
        (0, True, RuntimeError, "cleanup", False),
        (0, False, RuntimeError, "serve", False),
    ],
)
def test_external_worker_failure_exit_policy(
    rank: int,
    in_client_process: bool,
    error_type: type[Exception],
    failure_stage: str,
    expected_exit: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.setenv(var, "0")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")

    events = []
    failure = error_type("inference failed")
    worker = SimpleNamespace(
        serve_forever=MagicMock(side_effect=failure if failure_stage == "serve" else None),
        memory_monitor=SimpleNamespace(release=lambda: events.append("release")),
        pipeline=SimpleNamespace(
            cleanup=MagicMock(side_effect=failure if failure_stage == "cleanup" else None)
        ),
    )
    executor_factory = (
        MagicMock(side_effect=failure) if failure_stage == "setup" else lambda **_: worker
    )

    def exit_process(code: int) -> None:
        assert code == 1
        events.append("exit")
        raise SystemExit(code)

    with (
        patch.object(executor_module.logger, "set_level"),
        patch.object(executor_module.logger, "error", side_effect=lambda _: events.append("log")),
        patch.object(
            executor_module.traceback,
            "print_exc",
            side_effect=lambda: events.append("traceback"),
        ),
        patch.object(executor_module.torch.cuda, "is_available", return_value=False),
        patch.object(executor_module, "init_torch_distributed"),
        patch.object(executor_module.os, "_exit", side_effect=exit_process) as exit_mock,
        pytest.raises(SystemExit if expected_exit else error_type),
    ):
        run_diffusion_worker(
            rank=rank,
            world_size=2,
            master_addr="127.0.0.1",
            master_port=29500,
            request_queue_addr=None,
            response_queue_addr=None,
            visual_gen_args=MagicMock(),
            in_client_process=in_client_process,
            executor_factory=executor_factory,
        )

    if expected_exit:
        assert events == ["log", "traceback", "exit"]
        exit_mock.assert_called_once_with(1)
    else:
        assert events == ([] if failure_stage == "setup" else ["release"]) + [
            "log",
            "traceback",
        ]
        exit_mock.assert_not_called()


def test_failed_response_send_exits_worker() -> None:
    worker = executor_module.DiffusionExecutor.__new__(executor_module.DiffusionExecutor)
    worker.device_id = 0
    worker.response_queue_addr = "tcp://127.0.0.1:2"
    worker.resp_hmac_key = b"key"
    worker._sender_failure_callback = None
    worker.response_queue = executor_module.queue.Queue()
    worker.response_queue.put(executor_module.DiffusionResponse(request_id=7))
    worker.response_queue.put(None)
    response_socket = SimpleNamespace(setsockopt=MagicMock())
    responses_ipc = SimpleNamespace(
        put=MagicMock(side_effect=RuntimeError("response send failed")),
        socket=response_socket,
        close=MagicMock(),
    )
    with (
        patch.object(executor_module, "ZeroMqQueue", return_value=responses_ipc),
        patch.object(executor_module.os, "_exit", side_effect=SystemExit(1)) as exit_mock,
        pytest.raises(SystemExit),
    ):
        worker._sender_loop()

    responses_ipc.put.assert_called_once()
    exit_mock.assert_called_once_with(1)


@pytest.mark.parametrize("failure_stage", ["socket_setup", "send"])
def test_external_non_ce_sender_failure_reports_without_exiting(failure_stage: str) -> None:
    worker = executor_module.DiffusionExecutor.__new__(executor_module.DiffusionExecutor)
    worker.device_id = 0
    worker.response_queue_addr = "tcp://127.0.0.1:2"
    worker.resp_hmac_key = b"key"
    worker.response_queue = executor_module.queue.Queue()
    worker.response_queue.put(executor_module.DiffusionResponse(request_id=7))
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._event_loop = MagicMock()
    client._shutdown_started = False
    worker._sender_failure_callback = client._report_sender_failure
    worker._sender_failure_event = threading.Event()
    responses_ipc = SimpleNamespace(
        put=MagicMock(side_effect=RuntimeError("response send failed")),
        socket=SimpleNamespace(setsockopt=MagicMock()),
        close=MagicMock(),
    )
    socket_error = RuntimeError("response socket setup failed")
    with (
        patch.object(
            executor_module,
            "ZeroMqQueue",
            side_effect=socket_error if failure_stage == "socket_setup" else None,
            return_value=responses_ipc,
        ),
        patch.object(executor_module.os, "_exit") as exit_mock,
        patch.object(executor_module.traceback, "print_exc"),
    ):
        worker._sender_loop()

    error = socket_error if failure_stage == "socket_setup" else "response send failed"
    reason = f"DiffusionClient: response sender failed: {error}"
    assert client._sender_failure_reason == reason
    client._event_loop.call_soon_threadsafe.assert_called_once_with(
        client._abort_worker_group, reason
    )
    assert worker._sender_failure_event.is_set()
    exit_mock.assert_not_called()
    if failure_stage == "send":
        responses_ipc.put.assert_called_once()
        responses_ipc.close.assert_called_once()


@pytest.mark.parametrize("dynamic_batching", [False, True])
def test_external_non_ce_sender_failure_wakes_worker(dynamic_batching: bool) -> None:
    worker = executor_module.DiffusionExecutor.__new__(executor_module.DiffusionExecutor)
    worker.rank = 0
    worker.world_size = 2
    worker.device_id = 0
    worker.pipeline = SimpleNamespace(supports_dynamic_batching=dynamic_batching)
    worker.visual_gen_args = SimpleNamespace(
        batching_config=SimpleNamespace(
            max_batch_size=2 if dynamic_batching else 1,
            max_queue_delay_ms=60_000,
        ),
        cache_config=None,
    )
    worker._sender_failure_callback = MagicMock()
    worker._sender_failure_event = threading.Event()
    worker.sender_thread = None
    request = SimpleNamespace(refs_from_shm=MagicMock())

    def receive(*, timeout: float):
        assert timeout == executor_module.POLL_TIMEOUT
        if not dynamic_batching:
            worker._sender_failure_event.set()
            raise executor_module.queue.Empty
        return request

    def poll(timeout: float):
        assert 0 <= timeout <= executor_module.POLL_TIMEOUT
        worker._sender_failure_event.set()
        return False

    worker.requests_ipc = SimpleNamespace(
        get=MagicMock(side_effect=receive),
        poll=MagicMock(side_effect=poll),
    )
    worker._broadcast_request = MagicMock(return_value=None)
    with (
        patch("tensorrt_llm._torch.visual_gen.batching.request_batch_key", return_value="same"),
        patch("tensorrt_llm._torch.visual_gen.batching.request_sample_count", return_value=1),
    ):
        worker.serve_forever()

    worker.requests_ipc.get.assert_called_once()
    if dynamic_batching:
        worker.requests_ipc.poll.assert_called_once()
    else:
        worker.requests_ipc.poll.assert_not_called()
    worker._broadcast_request.assert_called_once_with(None)


@pytest.mark.skipif(sys.platform != "linux", reason="native parent monitoring is Linux-specific")
def test_worker_is_killed_when_coordinator_is_sigkilled() -> None:
    worker_pid = None
    try:
        with spawn_process(_run_parent_death_coordinator) as coordinator:
            worker_pid = coordinator.receive("worker")

            coordinator.kill()
            assert coordinator.wait() == -signal.SIGKILL

            _wait_for_process_exit(worker_pid)
    finally:
        if worker_pid is not None and _process_is_running(worker_pid):
            os.kill(worker_pid, signal.SIGKILL)


@pytest.mark.parametrize(
    ("pidfd_error_code", "error_name"),
    [
        (errno.ENOSYS, "ENOSYS"),
        (errno.EPERM, "EPERM"),
    ],
)
@pytest.mark.skipif(sys.platform != "linux", reason="native parent monitoring is Linux-specific")
def test_worker_uses_polling_watchdog_when_pidfd_is_unavailable(
    pidfd_error_code: int,
    error_name: str,
) -> None:
    worker_pid = None
    worker_target = partial(
        _forced_polling_parent_bound_worker,
        pidfd_error_code=pidfd_error_code,
    )
    try:
        with spawn_process(_run_temporary_constructor_coordinator, worker_target) as coordinator:
            messages = coordinator.receive_many("constructor", "watchdog")
            watchdog = messages["watchdog"]
            worker_pid = watchdog["pid"]
            assert error_name in watchdog["warning"]
            assert "native 1-second parent-PID polling fallback" in watchdog["warning"]

            # Both the finite worker-spawner thread and the temporary client
            # constructor thread have exited. Parent-PID polling follows the
            # coordinator process, so neither thread exit may kill the worker.
            # Wait through more than one polling interval before asserting.
            time.sleep(2.0)
            assert coordinator.is_alive
            assert _process_is_running(worker_pid)

            coordinator.kill()
            assert coordinator.wait() == -signal.SIGKILL

            _wait_for_process_exit(worker_pid)
    finally:
        if worker_pid is not None and _process_is_running(worker_pid):
            os.kill(worker_pid, signal.SIGKILL)


@pytest.mark.skipif(sys.platform != "linux", reason="native parent monitoring is Linux-specific")
def test_worker_watchdog_does_not_hide_unexpected_pidfd_errors() -> None:
    from tensorrt_llm.bindings.internal.testing import start_coordinator_watchdog_with_pidfd_error

    with pytest.raises(RuntimeError, match="pidfd_open for VisualGen coordinator failed"):
        start_coordinator_watchdog_with_pidfd_error(os.getppid(), errno.EMFILE)


@pytest.mark.skipif(sys.platform != "linux", reason="native parent monitoring is Linux-specific")
def test_native_watchdog_does_not_require_python_gil() -> None:
    worker_pid = None
    try:
        with spawn_process(
            _run_parent_death_coordinator,
            _gil_holding_parent_bound_worker,
        ) as coordinator:
            worker_pid = coordinator.receive("worker")
            time.sleep(0.5)

            coordinator.kill()
            assert coordinator.wait() == -signal.SIGKILL

            _wait_for_process_exit(worker_pid)
    finally:
        if worker_pid is not None and _process_is_running(worker_pid):
            os.kill(worker_pid, signal.SIGKILL)


@pytest.mark.skipif(sys.platform != "linux", reason="native parent monitoring is Linux-specific")
def test_worker_exits_if_coordinator_dies_before_watchdog_registration() -> None:
    worker_pid = None
    try:
        with spawn_process(
            _run_parent_death_coordinator,
            _delayed_watchdog_worker,
        ) as coordinator:
            worker_pid = coordinator.receive("worker")

            coordinator.kill()
            assert coordinator.wait() == -signal.SIGKILL

            _wait_for_process_exit(worker_pid)
    finally:
        if worker_pid is not None and _process_is_running(worker_pid):
            os.kill(worker_pid, signal.SIGKILL)


@pytest.mark.parametrize("killed_worker_count", [1, 2])
@pytest.mark.skipif(sys.platform != "linux", reason="native parent monitoring is Linux-specific")
def test_sigkill_workers_contains_remaining_group(killed_worker_count: int) -> None:
    context = executor_module._get_mp_context("spawn")
    begin_monitoring = context.Event()
    worker_pids = []
    try:
        with spawn_process(
            _run_worker_containment_coordinator,
            killed_worker_count + 1,
            begin_monitoring,
        ) as coordinator:
            worker_pids = coordinator.receive("workers", timeout=_COLD_SPAWN_TIMEOUT)
            killed_worker_pids = worker_pids[:killed_worker_count]
            for worker_pid in killed_worker_pids:
                os.kill(worker_pid, signal.SIGKILL)

            death_deadline = time.monotonic() + 10.0
            for worker_pid in killed_worker_pids:
                while _process_state(worker_pid) != "Z" and time.monotonic() < death_deadline:
                    time.sleep(0.01)
                assert _process_state(worker_pid) == "Z"

            begin_monitoring.set()
            result = coordinator.receive("contained", timeout=30.0)
            assert result["exitcodes"] == [-signal.SIGKILL] * len(worker_pids)
            # is_alive() harvests child status through waitpid(WNOHANG). Two
            # processes already visible as /proc zombies can become waitable
            # on adjacent checks, so the coordinator may latch the first death
            # and classify the second as a live rank to contain. The failure
            # must name an injected death, never the untouched survivor.
            assert any(
                f"pid={worker_pid}, exitcode=-9" in result["failure"]
                for worker_pid in killed_worker_pids
            )
            for worker_pid in worker_pids[killed_worker_count:]:
                assert f"pid={worker_pid}" not in result["failure"]
            assert coordinator.wait(timeout=30.0) == 0
            for worker_pid in worker_pids:
                _wait_for_process_exit(worker_pid)
    finally:
        begin_monitoring.set()
        for worker_pid in worker_pids:
            if _process_is_running(worker_pid):
                os.kill(worker_pid, signal.SIGKILL)


@pytest.mark.skipif(sys.platform != "linux", reason="native parent monitoring is Linux-specific")
def test_sigkill_worker_and_coordinator_kills_remaining_workers() -> None:
    worker_pids = []
    try:
        with spawn_process(
            _run_worker_watchdog_coordinator,
            2,
        ) as coordinator:
            worker_pids = coordinator.receive("workers", timeout=_COLD_SPAWN_TIMEOUT)
            os.kill(worker_pids[0], signal.SIGKILL)
            coordinator.kill()
            assert coordinator.wait(timeout=30.0) == -signal.SIGKILL
            for worker_pid in worker_pids:
                _wait_for_process_exit(worker_pid)
    finally:
        for worker_pid in worker_pids:
            if _process_is_running(worker_pid):
                os.kill(worker_pid, signal.SIGKILL)


@pytest.mark.skipif(sys.platform != "linux", reason="native parent monitoring is Linux-specific")
def test_temporary_constructor_thread_does_not_kill_worker() -> None:
    _assert_temporary_constructor_worker_lifecycle()


@pytest.mark.timeout(_COLD_SPAWN_TIMEOUT)
@pytest.mark.skipif(sys.platform != "linux", reason="native parent monitoring is Linux-specific")
def test_local_rendezvous_port_is_owned_until_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The CPU stages export OMP_NUM_THREADS; without it the launcher sets the per-worker split.
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    context = executor_module._get_mp_context("spawn")
    create_process = context.Process
    master_ports = []
    args = VisualGenArgs(
        model=str(tmp_path),
        parallel_config=ParallelConfig(ulysses_size=2),
        compilation_config=CompilationConfig(skip_warmup=True),
    )

    def create_worker(*process_args, **process_kwargs) -> BaseProcess:
        master_port = process_kwargs["kwargs"]["master_port"]
        if not master_ports:
            master_ports.append(master_port)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as contender:
                with pytest.raises(OSError) as bind_error:
                    contender.bind(("127.0.0.1", master_port))
                assert bind_error.value.errno == errno.EADDRINUSE
        return create_process(*process_args, **process_kwargs)

    with (
        patch.object(executor_module, "_detect_external_launch", return_value=None),
        patch.object(executor_module, "get_ip_address", return_value="127.0.0.1"),
        patch.object(
            executor_module, "_get_mp_context", return_value=SimpleNamespace(Process=create_worker)
        ),
        patch.object(executor_module, "_available_cpu_count", return_value=8),
        patch.object(
            executor_module,
            "run_diffusion_worker",
            _rendezvous_worker,
        ),
    ):
        client = DiffusionRemoteClient(args=args)
        try:
            assert all(worker.is_alive() for worker in client.worker_processes)
            # Rank 0 started with 8 CPUs // 2 workers; the coordinator's environment is restored.
            assert client.default_generation_params == {"omp_num_threads": "4"}
            assert "OMP_NUM_THREADS" not in os.environ
        finally:
            client.shutdown()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as contender:
        contender.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        contender.bind(("127.0.0.1", master_ports[0]))


@pytest.mark.parametrize(
    ("failure_stage", "error_type"),
    [("address", OSError), ("port", KeyboardInterrupt), ("atexit", RuntimeError)],
)
def test_local_rendezvous_port_is_released_after_metadata_failure(
    tmp_path: Path, failure_stage: str, error_type: type[BaseException]
) -> None:
    clients = []
    master_ports = []
    create_store = executor_module.dist.TCPStore
    select_port = executor_module.find_free_port
    startup_error = error_type("coordinator metadata failed")
    args = VisualGenArgs(model=str(tmp_path))

    class RetainedClient(DiffusionRemoteClient):
        def __init__(self) -> None:
            clients.append(self)
            super().__init__(args=args)

    def record_store(*store_args, **store_kwargs):
        store = create_store(*store_args, **store_kwargs)
        master_ports.append(store.port)
        return store

    def select_ipc_port():
        if failure_stage == "port":
            raise startup_error
        return select_port()

    try:
        with (
            patch.object(executor_module, "_detect_external_launch", return_value=None),
            patch.object(
                executor_module,
                "get_ip_address",
                return_value="127.0.0.1",
                side_effect=startup_error if failure_stage == "address" else None,
            ),
            patch.object(executor_module.dist, "TCPStore", side_effect=record_store),
            patch.object(executor_module, "find_free_port", side_effect=select_ipc_port),
            patch.object(
                executor_module,
                "_register_atexit",
                side_effect=startup_error if failure_stage == "atexit" else None,
            ),
            pytest.raises(error_type, match="coordinator metadata failed") as error,
        ):
            RetainedClient()

        assert error.value is startup_error
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as contender:
            contender.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            contender.bind(("127.0.0.1", master_ports[0]))
    finally:
        for client in clients:
            client._rendezvous_store = None


@pytest.mark.parametrize("fail_at_event_loop", [True, False], ids=["event-loop", "workers"])
def test_local_rendezvous_port_is_released_after_startup_failure(fail_at_event_loop: bool) -> None:
    master_ports = []
    args = SimpleNamespace(parallel_config=SimpleNamespace(n_workers=1))
    create_store = executor_module.dist.TCPStore
    error_type = KeyboardInterrupt if fail_at_event_loop else RuntimeError
    event_loop_ready = MagicMock() if fail_at_event_loop else _THREADING_EVENT()
    if fail_at_event_loop:
        event_loop_ready.wait.side_effect = error_type("startup failed")

    def record_store(*store_args, **store_kwargs) -> executor_module.dist.TCPStore:
        store = create_store(*store_args, **store_kwargs)
        master_ports.append(store.port)
        return store

    with (
        patch.object(executor_module, "_detect_external_launch", return_value=None),
        patch.object(executor_module, "get_ip_address", return_value="127.0.0.1"),
        patch.object(executor_module.dist, "TCPStore", side_effect=record_store),
        patch.object(
            executor_module,
            "_Event",
            side_effect=[_THREADING_EVENT(), event_loop_ready, _THREADING_EVENT()],
        ),
        patch.object(executor_module, "_get_mp_context"),
        patch.object(executor_module, "_WorkerProcessSpawner"),
        patch.object(
            DiffusionRemoteClient, "_wait_ready", side_effect=error_type("startup failed")
        ),
        pytest.raises(error_type, match="startup failed"),
    ):
        DiffusionRemoteClient(args=args)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as contender:
        contender.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        contender.bind(("127.0.0.1", master_ports[0]))


@pytest.mark.timeout(_COLD_SPAWN_TIMEOUT)
@pytest.mark.parametrize("startup_state", ["not-started", "before-ident", "identified", "started"])
def test_background_thread_start_failure_releases_rendezvous_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, startup_state: str
) -> None:
    create_thread = executor_module._Thread
    clients = []
    master_ports = []
    threads = []
    bootstrap_entered = _THREADING_EVENT()
    resume_bootstrap = _THREADING_EVENT()
    thread_finished = _THREADING_EVENT()
    startup_error = KeyboardInterrupt("background startup failed")
    args = VisualGenArgs(model=str(tmp_path))

    def create_client_thread(*thread_args, **thread_kwargs):
        target = thread_kwargs["target"]
        if target.__func__ is not DiffusionRemoteClient._serve_forever_thread:
            return create_thread(*thread_args, **thread_kwargs)

        def run_client_thread() -> None:
            try:
                target()
            finally:
                thread_finished.set()

        thread_kwargs["target"] = run_client_thread
        thread = create_thread(*thread_args, **thread_kwargs)
        client = target.__self__
        clients.append(client)
        master_ports.append(client.master_port)
        start_thread = thread.start
        started: threading.Event = vars(thread)["_started"]
        wait_started = started.wait
        threads.append((thread, wait_started))
        wait_ready = client.event_loop_ready.wait

        def resume_and_wait_ready(timeout=None):
            resume_bootstrap.set()
            return wait_ready(timeout=timeout)

        monkeypatch.setattr(client.event_loop_ready, "wait", resume_and_wait_ready)
        if startup_state in ("before-ident", "identified"):
            if startup_state == "before-ident":
                pause_target = thread
                pause_method = "_bootstrap_inner"
            else:
                pause_target = started
                pause_method = "set"
            publish_start = getattr(pause_target, pause_method)

            def pause_bootstrap() -> None:
                bootstrap_entered.set()
                assert resume_bootstrap.wait(timeout=_COLD_SPAWN_TIMEOUT)
                publish_start()

            def interrupt_wait(timeout=None):
                assert bootstrap_entered.wait(timeout=_COLD_SPAWN_TIMEOUT)
                assert (thread.ident is None) == (startup_state == "before-ident")
                assert not started.is_set()
                raise startup_error

            monkeypatch.setattr(pause_target, pause_method, pause_bootstrap)
            monkeypatch.setattr(started, "wait", interrupt_wait)
        else:

            def interrupt_start() -> None:
                if startup_state == "started":
                    start_thread()
                raise startup_error

            monkeypatch.setattr(thread, "start", interrupt_start)
        return thread

    try:
        with (
            patch.object(executor_module, "_detect_external_launch", return_value=None),
            patch.object(executor_module, "get_ip_address", return_value="127.0.0.1"),
            patch.object(executor_module, "_Thread", side_effect=create_client_thread),
            patch.object(executor_module, "_register_atexit"),
        ):
            with pytest.raises(KeyboardInterrupt, match="background startup failed") as error:
                DiffusionRemoteClient(args=args)

        assert error.value is startup_error
        assert thread_finished.is_set() == (startup_state != "not-started")
        assert all(not thread.is_alive() for thread, _ in threads)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as contender:
            contender.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            contender.bind(("127.0.0.1", master_ports[0]))
    finally:
        resume_bootstrap.set()
        if startup_state != "not-started":
            for thread, wait_started in threads:
                assert wait_started(timeout=_COLD_SPAWN_TIMEOUT)
                thread.join(timeout=_COLD_SPAWN_TIMEOUT)
                assert not thread.is_alive()
        for client in clients:
            client.shutdown()


def test_cleanup_is_registered_before_waiting_for_ready() -> None:
    events = []
    process = MagicMock()
    context = MagicMock()
    context.Process.return_value = process
    spawner = MagicMock()
    args = MagicMock()
    args.parallel_config.n_workers = 1
    args.parallel_config.ulysses_head_plan = None

    with (
        patch.object(executor_module, "_detect_external_launch", return_value=None),
        patch.object(executor_module, "find_free_port", side_effect=[29501, 29502]),
        patch.object(executor_module.dist, "TCPStore", return_value=SimpleNamespace(port=29500)),
        patch.object(executor_module, "get_ip_address", return_value="127.0.0.1"),
        patch.object(executor_module, "_get_mp_context", return_value=context),
        patch.object(executor_module, "_Thread") as thread_class,
        patch.object(executor_module, "_Event", side_effect=_pre_set_event),
        patch.object(
            executor_module,
            "_WorkerProcessSpawner",
            return_value=spawner,
        ) as spawner_class,
        patch.object(executor_module, "_register_atexit") as register,
        patch.object(DiffusionRemoteClient, "_wait_ready") as wait_ready,
    ):
        thread_class.return_value = MagicMock()
        spawner.start.side_effect = lambda: events.append("spawn")
        register.side_effect = lambda *args: events.append("register")
        wait_ready.side_effect = lambda: events.append("wait_ready")

        DiffusionRemoteClient(args=args)

    assert events == ["register", "spawn", "wait_ready"]
    spawner_class.assert_called_once_with([process], env_overrides={})
    spawner.wait_for_spawn.assert_called_once_with()


def test_worker_spawner_exits_after_spawn_batch() -> None:
    process = MagicMock()
    spawner = executor_module._WorkerProcessSpawner([process])

    spawner.start()
    assert spawner.wait_for_spawn(timeout=10.0)
    spawner._thread.join(timeout=10.0)

    assert not spawner._thread.is_alive()
    process.start.assert_called_once_with()


def test_worker_spawner_propagates_spawn_failure() -> None:
    process = MagicMock()
    process.start.side_effect = RuntimeError("spawn failed")
    spawner = executor_module._WorkerProcessSpawner([process])

    spawner.start()
    with pytest.raises(RuntimeError, match="spawn failed"):
        spawner.wait_for_spawn(timeout=10.0)
    spawner._thread.join(timeout=10.0)

    assert not spawner._thread.is_alive()


@pytest.mark.parametrize(
    ("world_size", "cpu_count", "expected"),
    [
        (1, 64, {}),
        (2, 64, {"OMP_NUM_THREADS": "32"}),
        (4, 30, {"OMP_NUM_THREADS": "7"}),
        (8, 4, {"OMP_NUM_THREADS": "1"}),
    ],
    ids=["single-worker", "2-of-64", "4-of-30", "8-of-4"],
)
def test_local_worker_env_overrides(
    world_size: int,
    cpu_count: int,
    expected: dict[str, str],
) -> None:
    assert executor_module._local_worker_env_overrides(world_size, cpu_count) == expected


def test_available_cpu_count_is_the_affinity_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    # The CPUs this process may run on, not every CPU of the host, are split among workers.
    monkeypatch.setattr(executor_module.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    monkeypatch.setattr(executor_module.os, "cpu_count", lambda: 64)
    cpu_count = executor_module._available_cpu_count()
    assert cpu_count == 4
    assert executor_module._local_worker_env_overrides(2, cpu_count) == {"OMP_NUM_THREADS": "2"}


@pytest.mark.parametrize("affinity", ["oserror", "unavailable"])
@pytest.mark.parametrize(("host_cpus", "expected"), [(8, 8), (None, 1)], ids=["8-cpus", "unknown"])
def test_available_cpu_count_falls_back_to_the_host_cpu_count(
    monkeypatch: pytest.MonkeyPatch, affinity: str, host_cpus: int | None, expected: int
) -> None:
    # Without an affinity mask (a failing call, or a platform without sched_getaffinity) the
    # host CPU count is used, and one CPU when even that is unknown.
    if affinity == "oserror":

        def sched_getaffinity(pid: int) -> set[int]:
            raise OSError("affinity unavailable")

        monkeypatch.setattr(executor_module.os, "sched_getaffinity", sched_getaffinity)
    else:
        monkeypatch.delattr(executor_module.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(executor_module.os, "cpu_count", lambda: host_cpus)
    assert executor_module._available_cpu_count() == expected


@pytest.mark.parametrize("start_fails", [False, True], ids=["started", "start-fails"])
@pytest.mark.parametrize("previous", [None, "", "3"], ids=["key-absent", "key-empty", "key-set"])
def test_worker_spawner_scopes_env_overrides_to_process_start(
    monkeypatch: pytest.MonkeyPatch, start_fails: bool, previous: str | None
) -> None:
    if previous is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", previous)
    environ_before = dict(os.environ)
    seen_at_start = []

    def record_start() -> None:
        seen_at_start.append(os.environ.get("OMP_NUM_THREADS"))
        if start_fails:
            raise RuntimeError("spawn failed")

    processes = [MagicMock(), MagicMock()]
    for process in processes:
        process.start.side_effect = record_start
    spawner = executor_module._WorkerProcessSpawner(
        processes, env_overrides={"OMP_NUM_THREADS": "7"}
    )

    with patch.object(executor_module.logger, "info") as log_info:
        spawner.start()
        if start_fails:
            with pytest.raises(RuntimeError, match="spawn failed"):
                spawner.wait_for_spawn(timeout=10.0)
        else:
            assert spawner.wait_for_spawn(timeout=10.0)
        spawner._thread.join(timeout=10.0)

    # An unset or empty value is overridden while the workers start and restored exactly
    # (None is removed, "" is put back); a non-empty value is the user's and is kept.
    expected = previous if previous else "7"
    assert not spawner._thread.is_alive()
    assert seen_at_start == ([expected] if start_fails else [expected, expected])
    assert dict(os.environ) == environ_before
    omp_logs = [
        call.args[0] for call in log_info.call_args_list if "OMP_NUM_THREADS" in call.args[0]
    ]
    if previous:
        assert omp_logs == []
    else:
        assert omp_logs == [
            "DiffusionClient: Starting each worker with OMP_NUM_THREADS=7; "
            "set OMP_NUM_THREADS to override"
        ]


def test_worker_spawner_skips_env_overrides_when_lock_is_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(executor_module, "_SPAWN_ENVIRON_LOCK_TIMEOUT", 0.01)
    environ_before = dict(os.environ)
    seen_at_start = []
    processes = [MagicMock(), MagicMock()]
    for process in processes:
        process.start.side_effect = lambda: seen_at_start.append(os.environ.get("OMP_NUM_THREADS"))
    spawner = executor_module._WorkerProcessSpawner(
        processes, env_overrides={"OMP_NUM_THREADS": "7"}
    )

    assert executor_module._SPAWN_ENVIRON_LOCK.acquire(timeout=10.0)
    try:
        with patch.object(executor_module.logger, "warning") as log_warning:
            spawner.start()
            assert spawner.wait_for_spawn(timeout=10.0)
            spawner._thread.join(timeout=10.0)
    finally:
        executor_module._SPAWN_ENVIRON_LOCK.release()

    assert not spawner._thread.is_alive()
    assert seen_at_start == [None, None]
    assert dict(os.environ) == environ_before
    log_warning.assert_called_once()
    message = log_warning.call_args.args[0]
    assert "Could not apply OMP_NUM_THREADS=7" in message
    assert (
        "workers inherit the current environment (OMP_NUM_THREADS was unset when the wait timed out)"
        in message
    )


@pytest.mark.parametrize(
    ("current_value", "expected"),
    [
        (None, "(OMP_NUM_THREADS was unset when the wait timed out)"),
        ("", "(OMP_NUM_THREADS was empty when the wait timed out)"),
        ("16", "(OMP_NUM_THREADS was 16 when the wait timed out)"),
    ],
)
def test_env_lock_timeout_warning_names_the_current_value(
    monkeypatch: pytest.MonkeyPatch, current_value: str | None, expected: str
) -> None:
    if current_value is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", current_value)
    monkeypatch.setattr(executor_module, "_SPAWN_ENVIRON_LOCK_TIMEOUT", 0.01)
    assert executor_module._SPAWN_ENVIRON_LOCK.acquire(timeout=10.0)
    try:
        with patch.object(executor_module.logger, "warning") as log_warning:
            with executor_module._spawn_environ({"OMP_NUM_THREADS": "7"}, threading.Event()):
                assert os.environ.get("OMP_NUM_THREADS") == current_value
    finally:
        executor_module._SPAWN_ENVIRON_LOCK.release()

    log_warning.assert_called_once()
    message = log_warning.call_args.args[0]
    assert "Could not apply OMP_NUM_THREADS=7" in message
    assert f"workers inherit the current environment {expected}" in message


def test_worker_spawner_cancel_interrupts_env_lock_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(executor_module, "_SPAWN_ENVIRON_LOCK_TIMEOUT", 3600.0)
    held_lock = threading.Lock()
    assert held_lock.acquire(timeout=10.0)
    waiting_for_lock = threading.Event()

    class SignallingLock:
        def acquire(self, timeout: float) -> bool:
            waiting_for_lock.set()
            return held_lock.acquire(timeout=timeout)

        def release(self) -> None:
            held_lock.release()

    monkeypatch.setattr(executor_module, "_SPAWN_ENVIRON_LOCK", SignallingLock())
    environ_before = dict(os.environ)
    process = MagicMock()
    process.pid = None
    spawner = executor_module._WorkerProcessSpawner(
        [process], env_overrides={"OMP_NUM_THREADS": "7"}
    )

    try:
        with patch.object(executor_module.logger, "warning") as log_warning:
            spawner.start()
            assert waiting_for_lock.wait(timeout=10.0)
            spawner.cancel_spawn()
            assert spawner.wait_for_spawn(timeout=10.0)
            spawner._thread.join(timeout=10.0)
    finally:
        spawner.cancel_spawn()
        held_lock.release()

    assert not spawner._thread.is_alive()
    process.start.assert_not_called()
    assert dict(os.environ) == environ_before
    log_warning.assert_not_called()


@pytest.mark.parametrize(
    ("n_workers", "expected_at_start"),
    [(2, ["32", "32"]), (1, [None])],
    ids=["two-workers", "single-worker"],
)
def test_concurrent_client_does_not_take_another_batch_value_for_the_user_value(
    monkeypatch: pytest.MonkeyPatch, n_workers: int, expected_at_start: list[str | None]
) -> None:
    # A single-worker batch has no override of its own; it still waits for the lock, so its
    # worker does not start with the other batch's temporary value.
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(executor_module, "_SPAWN_ENVIRON_LOCK_TIMEOUT", 3600.0)
    spawner_thread_name = "visualgen-worker-process-spawner"
    real_lock = threading.Lock()
    progress = threading.Event()

    class SignallingLock:
        def acquire(self, timeout: float) -> bool:
            if threading.current_thread().name == spawner_thread_name:
                progress.set()
            return real_lock.acquire(timeout=timeout)

        def release(self) -> None:
            real_lock.release()

    monkeypatch.setattr(executor_module, "_SPAWN_ENVIRON_LOCK", SignallingLock())
    environ_before = dict(os.environ)
    seen_at_start = []
    processes = []
    for _ in range(n_workers):
        process = MagicMock()
        process.pid = None
        process.is_alive.return_value = False
        process.start.side_effect = lambda: seen_at_start.append(os.environ.get("OMP_NUM_THREADS"))
        processes.append(process)
    context = MagicMock()
    context.Process.side_effect = processes
    args = MagicMock()
    args.parallel_config.n_workers = n_workers
    clients = []
    errors = []

    def construct() -> None:
        try:
            clients.append(DiffusionRemoteClient(args=args))
        except BaseException as e:
            errors.append(e)
        finally:
            progress.set()

    with (
        patch.object(executor_module, "_detect_external_launch", return_value=None),
        patch.object(executor_module, "find_free_port", side_effect=[29501, 29502]),
        patch.object(executor_module.dist, "TCPStore", return_value=SimpleNamespace(port=29500)),
        patch.object(executor_module, "get_ip_address", return_value="127.0.0.1"),
        patch.object(executor_module, "_get_mp_context", return_value=context),
        patch.object(executor_module, "_available_cpu_count", return_value=64),
        patch.object(executor_module, "_register_atexit"),
        patch.object(
            DiffusionRemoteClient,
            "_serve_forever_thread",
            lambda self: self.event_loop_ready.set(),
        ),
        patch.object(DiffusionRemoteClient, "_wait_ready"),
    ):
        constructor = threading.Thread(target=construct, daemon=True)
        try:
            with executor_module._spawn_environ({"OMP_NUM_THREADS": "16"}, threading.Event()):
                assert os.environ["OMP_NUM_THREADS"] == "16"
                constructor.start()
                # Either the second batch waits for the lock or it has already finished.
                assert progress.wait(timeout=10.0)
        finally:
            constructor.join(timeout=10.0)
            for client in clients:
                client.shutdown()

    assert not constructor.is_alive()
    assert errors == []
    assert len(clients) == 1
    assert seen_at_start == expected_at_start
    assert dict(os.environ) == environ_before


@pytest.mark.parametrize(
    ("n_workers", "user_value", "expected"),
    [
        (4, None, {"OMP_NUM_THREADS": "16"}),
        (4, "8", {"OMP_NUM_THREADS": "16"}),
    ],
    ids=["applied", "user-set"],
)
def test_local_launch_passes_worker_env_overrides_to_spawner(
    monkeypatch: pytest.MonkeyPatch,
    n_workers: int,
    user_value: str | None,
    expected: dict[str, str],
) -> None:
    if user_value is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", user_value)
    environ_before = dict(os.environ)
    processes = [MagicMock() for _ in range(n_workers)]
    context = MagicMock()
    context.Process.side_effect = processes
    args = MagicMock()
    args.parallel_config.n_workers = n_workers

    with (
        patch.object(executor_module, "_detect_external_launch", return_value=None),
        patch.object(executor_module, "find_free_port", side_effect=[29501, 29502]),
        patch.object(executor_module.dist, "TCPStore", return_value=SimpleNamespace(port=29500)),
        patch.object(executor_module, "get_ip_address", return_value="127.0.0.1"),
        patch.object(executor_module, "_get_mp_context", return_value=context),
        patch.object(executor_module, "_available_cpu_count", return_value=64),
        patch.object(executor_module, "_Thread", return_value=MagicMock()),
        patch.object(executor_module, "_Event", side_effect=_pre_set_event),
        patch.object(executor_module, "_WorkerProcessSpawner") as spawner_class,
        patch.object(executor_module, "_register_atexit"),
        patch.object(DiffusionRemoteClient, "_wait_ready"),
    ):
        DiffusionRemoteClient(args=args)

    # The user's value is honored by the spawner under its lock, not here.
    spawner_class.assert_called_once_with(processes, env_overrides=expected)
    assert dict(os.environ) == environ_before


def test_external_launch_does_not_set_worker_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    # Pin the video pipe mode so the client's setdefault leaves the environment unchanged.
    monkeypatch.setenv("TRTLLM_VIDEO_ENCODING_PIPE", "serial")
    environ_before = dict(os.environ)
    args = MagicMock()
    args.parallel_config.n_workers = 4

    with (
        patch.object(
            executor_module,
            "_detect_external_launch",
            return_value=(0, 0, 4, "127.0.0.1", 29500),
        ),
        patch.object(executor_module, "find_free_port", side_effect=[29501, 29502]),
        patch.object(executor_module, "_local_worker_env_overrides") as env_overrides,
        patch.object(executor_module, "_Thread", return_value=MagicMock()),
        patch.object(executor_module, "_Event", side_effect=_pre_set_event),
        patch.object(executor_module, "_WorkerProcessSpawner") as spawner_class,
        patch.object(executor_module, "_register_atexit"),
        patch.object(DiffusionRemoteClient, "_wait_ready"),
    ):
        DiffusionRemoteClient(args=args)

    env_overrides.assert_not_called()
    spawner_class.assert_not_called()
    assert dict(os.environ) == environ_before


def test_shutdown_waits_for_spawn_batch_before_reaping() -> None:
    start_entered = threading.Event()
    allow_start_to_finish = threading.Event()
    first_process = MagicMock()
    first_process.pid = None
    first_process.is_alive.return_value = False
    second_process = MagicMock()
    second_process.pid = None

    def start_first_process() -> None:
        start_entered.set()
        assert allow_start_to_finish.wait(timeout=10.0)
        first_process.pid = 123

    first_process.start.side_effect = start_first_process
    spawner = executor_module._WorkerProcessSpawner([first_process, second_process])
    spawner.start()
    assert start_entered.wait(timeout=10.0)

    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._shutdown_lock = threading.Lock()
    client._shutdown_started = False
    client._shutdown_complete = threading.Event()
    client.event_loop_ready = _pre_set_event()
    client.pending_requests = MagicMock()
    client.background_thread = MagicMock()
    client.background_thread.is_alive.return_value = False
    client.worker_processes = [first_process, second_process]
    client._worker_spawner = spawner
    client._ext_worker_thread = None

    shutdown_thread = threading.Thread(target=client.shutdown)
    shutdown_thread.start()
    assert spawner._spawn_cancelled.wait(timeout=10.0)
    assert shutdown_thread.is_alive()
    first_process.join.assert_not_called()

    allow_start_to_finish.set()
    shutdown_thread.join(timeout=10.0)
    assert not shutdown_thread.is_alive()
    assert client._shutdown_error is None
    spawner._thread.join(timeout=10.0)
    assert not spawner._thread.is_alive()

    first_process.start.assert_called_once_with()
    second_process.start.assert_not_called()
    first_process.join.assert_called_once_with(timeout=executor_module.WORKER_TIMEOUT)
    second_process.join.assert_not_called()


def test_shutdown_bounds_inflight_spawn_and_spawner_reaps_late_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    # Bounds the wait of the batch that follows if the lock were left held.
    monkeypatch.setattr(executor_module, "_SPAWN_ENVIRON_LOCK_TIMEOUT", 5.0)
    environ_before = dict(os.environ)
    spawn_blocked = threading.Event()
    release_spawn = threading.Event()
    started_process = MagicMock()
    started_process.pid = 123
    started_process.is_alive.return_value = False
    in_flight_process = MagicMock()
    in_flight_process.pid = None
    in_flight_process.is_alive.return_value = False

    def block_in_process_start() -> None:
        spawn_blocked.set()
        assert release_spawn.wait(timeout=10.0)
        in_flight_process.pid = 456

    in_flight_process.start.side_effect = block_in_process_start
    spawner = executor_module._WorkerProcessSpawner(
        [started_process, in_flight_process], env_overrides={"OMP_NUM_THREADS": "7"}
    )
    spawner.start()
    assert spawn_blocked.wait(timeout=10.0)
    # The override is applied while the cancelled start is in flight.
    assert os.environ["OMP_NUM_THREADS"] == "7"

    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._shutdown_lock = threading.Lock()
    client._shutdown_started = False
    client._shutdown_complete = threading.Event()
    client.event_loop_ready = _pre_set_event()
    client.pending_requests = MagicMock()
    client.background_thread = MagicMock()
    client.background_thread.is_alive.return_value = False
    client.worker_processes = [started_process, in_flight_process]
    client._worker_spawner = spawner
    client._ext_worker_thread = None

    try:
        with (
            patch.object(executor_module, "WORKER_SPAWN_SHUTDOWN_TIMEOUT", 0.05),
            patch.object(executor_module, "THREAD_TIMEOUT", 0.05),
            patch.object(executor_module.logger, "error") as log_error,
        ):
            start_time = time.monotonic()
            client.shutdown()
            elapsed = time.monotonic() - start_time

        assert elapsed < 1.0
        started_process.join.assert_called_once_with(timeout=executor_module.WORKER_TIMEOUT)
        in_flight_process.join.assert_not_called()
        assert any(
            "spawn batch did not complete" in call.args[0] for call in log_error.call_args_list
        )
    finally:
        release_spawn.set()
        spawner._thread.join(timeout=10.0)

    assert not spawner._thread.is_alive()
    assert spawner.wait_for_spawn(timeout=0)
    in_flight_process.join.assert_called_once_with(timeout=executor_module.WORKER_TIMEOUT)
    # Once the released start finishes, the environment is restored exactly and the lock is
    # free: the next batch takes it and applies its own override.
    assert dict(os.environ) == environ_before
    with patch.object(executor_module.logger, "warning") as log_warning:
        with executor_module._spawn_environ({"OMP_NUM_THREADS": "5"}, threading.Event()):
            assert os.environ["OMP_NUM_THREADS"] == "5"
    log_warning.assert_not_called()
    assert dict(os.environ) == environ_before


def test_shutdown_skips_registered_process_that_never_started() -> None:
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._shutdown_lock = threading.Lock()
    client._shutdown_started = False
    client._shutdown_complete = threading.Event()
    client.event_loop_ready = _pre_set_event()
    client.pending_requests = MagicMock()
    client.background_thread = MagicMock()
    client.background_thread.is_alive.return_value = False
    worker = MagicMock()
    worker.pid = None
    client.worker_processes = [worker]
    client._ext_worker_thread = None

    client.shutdown()

    worker.join.assert_not_called()


@pytest.mark.parametrize("finishes", [True, False], ids=["teardown-finishes", "teardown-hangs"])
def test_shutdown_waits_for_external_worker_teardown(finishes: bool) -> None:
    teardown = MagicMock()
    teardown.is_alive.side_effect = lambda: not teardown.join.called or not finishes

    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._shutdown_lock = threading.Lock()
    client._shutdown_started = False
    client._shutdown_complete = threading.Event()
    client.event_loop_ready = _pre_set_event()
    client.pending_requests = MagicMock()
    client.background_thread = MagicMock()
    client.background_thread.is_alive.return_value = False
    client.worker_processes = []
    client._worker_spawner = None
    client._ext_worker_thread = teardown

    if finishes:
        client.shutdown()
    else:
        with pytest.raises(RuntimeError, match="did not finish its teardown"):
            client.shutdown()
    teardown.join.assert_called_once_with(timeout=executor_module.EXT_WORKER_TEARDOWN_TIMEOUT)


def test_worker_death_during_request_send_is_contained() -> None:
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    dead_worker = MagicMock()
    dead_worker.pid = 123
    dead_worker.exitcode = -signal.SIGSEGV
    dead_worker.is_alive.return_value = False
    live_worker = MagicMock()
    live_worker.pid = 456
    live_worker.is_alive.return_value = True
    client.worker_processes = [dead_worker, live_worker]
    client._worker_spawner = MagicMock()
    client._ext_worker_thread = None
    client._monitor_worker_liveness = True
    client._worker_failure = None
    client._shutdown_started = False
    client.shutdown_event = threading.Event()
    client.response_event = MagicMock()
    client.pending_requests = executor_module.queue.Queue()
    request = MagicMock()
    request.request_id = 789
    client.pending_requests.put(request)
    client._request_to_send = None
    client.requests_ipc = MagicMock()
    client.requests_ipc.put_nowait.side_effect = zmq.Again()
    client._iter_stats = MagicMock()

    client._process_requests()

    assert client._worker_failure == (
        "DiffusionClient: local worker processes exited: pid=123, exitcode=-11"
    )
    assert client._request_to_send is None
    request.refs_from_shm.assert_called_once_with()
    dead_worker.kill.assert_not_called()
    live_worker.kill.assert_called_once_with()
    client._worker_spawner.reap_started_processes.assert_called_once_with()
    assert client.shutdown_event.is_set()
    client.response_event.set.assert_called_once_with()
    client._iter_stats.record_request_started.assert_not_called()


def test_worker_liveness_check_does_not_abort_worker_group() -> None:
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    dead_worker = MagicMock()
    dead_worker.pid = 123
    dead_worker.exitcode = -signal.SIGSEGV
    dead_worker.is_alive.return_value = False
    live_worker = MagicMock()
    live_worker.is_alive.return_value = True
    client.worker_processes = [dead_worker, live_worker]
    client._ext_worker_thread = None
    client._monitor_worker_liveness = True
    client._worker_failure = None
    client._shutdown_started = False

    worker_failure = client._check_worker_liveness()

    assert worker_failure == (
        "DiffusionClient: local worker processes exited: pid=123, exitcode=-11"
    )
    assert client._worker_failure is None
    dead_worker.kill.assert_not_called()
    live_worker.kill.assert_not_called()


@pytest.mark.skipif(sys.platform != "linux", reason="zombie state is observed through /proc")
def test_worker_failure_reaps_dead_and_contained_processes() -> None:
    context = executor_module._get_mp_context("spawn")
    dead_worker = context.Process(target=_exit_immediately, args=(7,))
    live_worker = context.Process(target=_pause)
    dead_worker.start()
    live_worker.start()
    assert dead_worker.pid is not None

    try:
        # A spawn child imports the full test module before reaching its
        # target. On a cold network filesystem that can take substantially
        # longer than the lifecycle operation under test. Wait until the child
        # has reached os._exit() before invoking the coordinator's liveness
        # check, so cold import time is not charged to containment.
        deadline = time.monotonic() + _COLD_SPAWN_TIMEOUT
        while _process_state(dead_worker.pid) != "Z" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert _process_state(dead_worker.pid) == "Z"

        client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
        client.worker_processes = [dead_worker, live_worker]
        client._worker_spawner = executor_module._WorkerProcessSpawner(client.worker_processes)
        client._ext_worker_thread = None
        client._monitor_worker_liveness = True
        client._worker_failure = None
        client._shutdown_started = False
        client._request_to_send = None
        client.shutdown_event = threading.Event()
        client.response_event = threading.Event()

        # A process can become observable as a zombie just before
        # waitpid(WNOHANG), used by multiprocessing.Process.is_alive(), can
        # harvest it. Production checks every event-loop tick, so exercise
        # that same bounded retry behavior rather than assuming one tick.
        deadline = time.monotonic() + 10.0
        while client._worker_failure is None and time.monotonic() < deadline:
            worker_failure = client._check_worker_liveness()
            if worker_failure is not None:
                client._abort_worker_group(worker_failure)
            time.sleep(0.001)

        assert client._worker_failure == (
            f"DiffusionClient: local worker processes exited: pid={dead_worker.pid}, exitcode=7"
        )
        assert dead_worker.exitcode == 7
        assert live_worker.exitcode == -signal.SIGKILL
        assert _process_state(dead_worker.pid) is None
        assert _process_state(live_worker.pid) is None
    finally:
        for worker in (dead_worker, live_worker):
            if worker.is_alive():
                worker.kill()
            worker.join(timeout=10.0)


def test_worker_failure_shutdown_does_not_wait_for_thread_timeout() -> None:
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    dead_worker = MagicMock()
    dead_worker.pid = 123
    dead_worker.exitcode = -signal.SIGKILL
    dead_worker.is_alive.return_value = False
    client.worker_processes = [dead_worker]
    client._worker_spawner = MagicMock()
    client._ext_worker_thread = None
    client._monitor_worker_liveness = True
    client._worker_failure = None
    client._shutdown_lock = threading.Lock()
    client._shutdown_started = False
    client._shutdown_complete = threading.Event()
    client._shutdown_error = None
    client._shutdown_thread = None
    client.pending_requests = executor_module.queue.Queue()
    client._request_to_send = None
    client.shutdown_event = threading.Event()
    client.response_event = threading.Event()
    client.event_loop_ready = threading.Event()
    client._init_ipc = MagicMock(return_value=True)
    client._cleanup_ipc = MagicMock()
    client.background_thread = threading.Thread(target=client._serve_forever_thread)
    client.background_thread.start()

    assert client.shutdown_event.wait(timeout=10.0)
    assert client._worker_failure == (
        "DiffusionClient: local worker processes exited: pid=123, exitcode=-9"
    )

    with patch.object(executor_module, "THREAD_TIMEOUT", 1.0):
        start_time = time.monotonic()
        client.shutdown()
        elapsed = time.monotonic() - start_time

    assert elapsed < 1.0
    assert not client.background_thread.is_alive()
    client._cleanup_ipc.assert_called_once_with()


def test_worker_failure_completes_pending_response_with_error() -> None:
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client.completed_responses = {}
    client._worker_failure = "DiffusionClient: local worker process exited"

    loop = asyncio.new_event_loop()
    try:
        client.lock = asyncio.Lock()
        client.response_event = asyncio.Event()
        response = loop.run_until_complete(client.await_responses(123))
    finally:
        loop.close()

    assert isinstance(response, executor_module.DiffusionResponse)
    assert response.request_id == 123
    assert response.error_msg == client._worker_failure


def test_worker_failure_result_remains_available_until_shutdown() -> None:
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._worker_failure = "DiffusionClient: local worker processes exited: pid=123, exitcode=-11"
    client._shutdown_started = False
    client.shutdown_event = threading.Event()
    client.shutdown_event.set()
    client.event_loop_ready = threading.Event()
    client.completed_responses = {}
    client._init_ipc = MagicMock(return_value=True)
    client._cleanup_ipc = MagicMock()
    client.background_thread = threading.Thread(target=client._serve_forever_thread)
    client.background_thread.start()

    try:
        assert client.event_loop_ready.wait(timeout=10.0)
        result = VisualGenResult(request_id=123, executor=client)

        with pytest.raises(
            RuntimeError,
            match="Generation failed: DiffusionClient: local worker processes exited: "
            "pid=123, exitcode=-11",
        ):
            result.result(timeout=10.0)

        assert client.background_thread.is_alive()
    finally:
        client._shutdown_started = True
        client.background_thread.join(timeout=10.0)

    assert not client.background_thread.is_alive()
    client._cleanup_ipc.assert_called_once_with()


def test_worker_failure_sync_response_does_not_require_event_loop() -> None:
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._worker_failure = "DiffusionClient: local worker processes exited: pid=123, exitcode=-11"
    client._event_loop = asyncio.new_event_loop()
    client._event_loop.close()

    response = client.await_responses_sync(123)

    assert isinstance(response, executor_module.DiffusionResponse)
    assert response.request_id == 123
    assert response.error_msg == client._worker_failure


def test_wait_ready_reports_worker_monitor_failure() -> None:
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._worker_failure = "DiffusionClient: local worker process exited"

    loop = asyncio.new_event_loop()
    try:
        with pytest.raises(RuntimeError, match="local worker process exited"):
            loop.run_until_complete(client._wait_ready_async())
    finally:
        loop.close()


def test_wait_ready_failure_shuts_down_workers() -> None:
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    event_loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=event_loop.run_forever)
    loop_thread.start()

    async def fail() -> None:
        raise RuntimeError("startup failed")

    try:
        client._event_loop = event_loop
        client._wait_ready_async = fail
        client.shutdown = MagicMock()

        with pytest.raises(RuntimeError, match="startup failed"):
            client._wait_ready()

        client.shutdown.assert_called_once_with()
    finally:
        event_loop.call_soon_threadsafe(event_loop.stop)
        loop_thread.join()
        event_loop.close()


def test_shutdown_is_idempotent() -> None:
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._shutdown_lock = threading.Lock()
    client._shutdown_started = False
    client._shutdown_complete = threading.Event()
    client.event_loop_ready = _pre_set_event()
    client.pending_requests = MagicMock()
    client.background_thread = MagicMock()
    client.background_thread.is_alive.side_effect = lambda: not client.background_thread.join.called
    worker = MagicMock()
    worker.pid = 123
    worker.is_alive.return_value = False
    client.worker_processes = [worker]
    client._ext_worker_thread = None

    client.shutdown()
    client.shutdown()

    client.pending_requests.put.assert_called_once_with(None)
    client.background_thread.join.assert_called_once_with(timeout=executor_module.THREAD_TIMEOUT)
    worker.join.assert_called_once_with(timeout=executor_module.WORKER_TIMEOUT)


def test_concurrent_shutdown_waits_for_active_reap() -> None:
    cleanup_entered = threading.Event()
    release_cleanup = threading.Event()
    wait_entered = threading.Event()

    class TrackedEvent:
        def __init__(self) -> None:
            self._event = threading.Event()

        def set(self) -> None:
            self._event.set()

        def wait(self) -> bool:
            wait_entered.set()
            return self._event.wait()

        def is_set(self) -> bool:
            return self._event.is_set()

    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._shutdown_lock = threading.Lock()
    client._shutdown_started = False
    client._shutdown_complete = TrackedEvent()
    client.event_loop_ready = _pre_set_event()
    client.pending_requests = MagicMock()
    client.background_thread = MagicMock()
    client.background_thread.is_alive.side_effect = lambda: not client.background_thread.join.called

    def block_active_cleanup(*args, **kwargs) -> None:
        del args, kwargs
        cleanup_entered.set()
        assert release_cleanup.wait(timeout=10.0)

    client.background_thread.join.side_effect = block_active_cleanup
    worker = MagicMock()
    worker.pid = 123
    worker.is_alive.return_value = False
    client.worker_processes = [worker]
    client._worker_spawner = None
    client._ext_worker_thread = None

    first_shutdown = threading.Thread(target=client.shutdown)
    second_shutdown = threading.Thread(target=client.shutdown)
    first_shutdown.start()
    assert cleanup_entered.wait(timeout=10.0)
    second_shutdown.start()

    assert wait_entered.wait(timeout=10.0)
    assert second_shutdown.is_alive()

    release_cleanup.set()
    first_shutdown.join(timeout=10.0)
    second_shutdown.join(timeout=10.0)

    assert not first_shutdown.is_alive()
    assert not second_shutdown.is_alive()
    assert client._shutdown_complete.is_set()
    client.pending_requests.put.assert_called_once_with(None)
    worker.join.assert_called_once_with(timeout=executor_module.WORKER_TIMEOUT)


@pytest.mark.skipif(sys.platform != "linux", reason="signal delivery behavior is POSIX-specific")
def test_shutdown_defers_sigint_until_worker_is_reaped() -> None:
    with spawn_process(_run_sigint_during_shutdown) as scenario:
        result = scenario.receive("shutdown", timeout=_COLD_SPAWN_TIMEOUT)
        assert result == {
            "complete": True,
            "worker_exitcode": -signal.SIGTERM,
        }
        assert scenario.wait() == 0
