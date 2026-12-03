# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""EngineDeadError, the pending-result broadcast, and queue-step fast-fail (no GPU)."""

import asyncio
import os
import queue as _queue
import signal
import socket
import threading
import time as _time
import weakref
from concurrent.futures import Future as _Future
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import Mock as _Mock

import pytest
import zmq
from utils.executor_stubs import bare_proxy as _bare_proxy

from tensorrt_llm._errors import RuntimeInitError
from tensorrt_llm._startup_errors import (
    StartupErrorInfo,
    classify_startup_error,
    is_worker_startup_error,
    log_startup_error,
    wrap_worker_startup_error,
)
from tensorrt_llm.executor import EngineDeadError
from tensorrt_llm.executor import proxy as proxy_module
from tensorrt_llm.executor import worker as worker_module
from tensorrt_llm.executor.ipc import IpcQueue
from tensorrt_llm.executor.proxy import GenerationExecutorProxy
from tensorrt_llm.executor.request import CancellingRequest
from tensorrt_llm.executor.result import GenerationResult
from tensorrt_llm.executor.utils import EngineUnavailableError
from tensorrt_llm.executor.worker_process_monitor import WorkerProcessIdentity


def test_engine_dead_error_is_importable_and_carries_root_cause():
    cause = RuntimeError("MPI worker exited unexpectedly")
    err = EngineDeadError(cause)
    assert isinstance(err, RuntimeError)
    assert err.root_cause is cause
    assert "Engine has died" in str(err)
    assert "MPI worker exited unexpectedly" in str(err)
    # No root cause is also fine.
    assert "Engine has died" in str(EngineDeadError())


class _FakeResult:
    """Minimal stand-in for GenerationResult exposing only a `.queue`."""

    def __init__(self):
        self.queue = _queue.Queue()


def test_mark_engine_dead_broadcasts_to_pending_results():
    proxy = _bare_proxy()
    r1, r2 = _FakeResult(), _FakeResult()
    proxy._results = {1: r1, 2: r2}

    proxy._mark_engine_dead(RuntimeError("worker died"))

    assert proxy._engine_dead is True
    for r in (r1, r2):
        item = r.queue.get_nowait()
        assert isinstance(item, EngineDeadError)
        assert isinstance(item.root_cause, RuntimeError)


def test_mark_engine_dead_is_idempotent():
    proxy = _bare_proxy()
    r = _FakeResult()
    proxy._results = {1: r}

    proxy._mark_engine_dead(RuntimeError("first"))
    assert isinstance(r.queue.get_nowait(), EngineDeadError)

    # A second call must not enqueue another error.
    proxy._mark_engine_dead(RuntimeError("second"))
    assert r.queue.empty()


@pytest.mark.parametrize("final_response_arrived", [False, True])
@pytest.mark.parametrize("state", ["healthy", "graceful", "dead", "fatal"])
def test_cancellation_preserves_live_worker_shutdown(
    state: str, final_response_arrived: bool
) -> None:
    """Only a terminal executor suppresses cancellation of worker requests.

    An abort after the final response removed the request from ``_results``
    still reaches the worker, which can release retained context-phase KV.
    """
    proxy = _bare_proxy()
    proxy._fatal_error = RuntimeError("worker failed") if state == "fatal" else None
    proxy._engine_dead = state == "dead"
    proxy.doing_shutdown = state == "graceful"
    proxy._error_queue = _queue.Queue()
    proxy._results = {} if final_response_arrived else {42: _FakeResult()}
    proxy.request_queue = IpcQueue(is_server=True)
    proxy._request_sender = proxy_module._RequestSender(
        proxy.request_queue, proxy._error_queue, batching=False
    )
    peer = IpcQueue(proxy.request_queue.address, is_server=False)
    try:
        peer.setup_lazily()
        # Complete the real connection before checking delivery or suppression.
        assert peer.socket.poll(timeout=1000, flags=zmq.POLLOUT)
        proxy.abort_request(42)
        if state in ("healthy", "graceful"):
            assert peer.poll(timeout=1)
            cancel = peer.get()
            assert isinstance(cancel, CancellingRequest)
            assert cancel.id == 42
        else:
            assert not peer.poll(timeout=1)
    finally:
        proxy._close_request_sender()
        peer.close()


@pytest.mark.parametrize("batching", [False, True])
@pytest.mark.timeout(10, method="thread")
def test_cancellation_without_peer_fails_executor(batching: bool) -> None:
    """An undetected lost peer must not strand cancellation or pending results."""
    proxy = _bare_proxy()
    proxy._fatal_error = None
    proxy.doing_shutdown = False
    proxy._error_queue = _queue.Queue()
    proxy.workers_started = True
    proxy._worker_process_monitor = Mock()
    proxy._worker_process_monitor.find_dead_worker.return_value = None
    proxy._shutdown_event = threading.Event()
    proxy.mpi_session = object()
    proxy.mpi_futures = []
    proxy.request_queue = IpcQueue(is_server=True)
    proxy._request_sender = proxy_module._RequestSender(
        proxy.request_queue, proxy._error_queue, batching=batching, connect_timeout=0.2
    )
    result = _FakeResult()
    result.abort = Mock()
    proxy._results = {42: result}
    monitor = None
    try:
        proxy.abort_request(42)
        error = proxy._error_queue.get(timeout=3)
        proxy._error_queue.put(error)
        monitor = threading.Thread(target=proxy._error_monitor_loop, daemon=True)
        monitor.start()
        monitor.join(timeout=3)
        assert not monitor.is_alive()
        assert proxy.doing_shutdown
        proxy._worker_process_monitor.close.assert_called_once()
        assert not proxy.check_health()
        assert proxy._engine_dead
        assert isinstance(result.queue.get_nowait(), EngineDeadError)
    finally:
        proxy.workers_started = False
        proxy._shutdown_event.set()
        if monitor is not None:
            monitor.join(timeout=3)
        proxy._close_request_sender()
        proxy.request_queue.close()


def test_handle_worker_death_broadcasts_event_driven():
    """Worker death propagates immediately via the future done-callback path."""
    proxy = _bare_proxy()
    proxy._error_queue = _queue.Queue()
    r = _FakeResult()
    proxy._results = {1: r}

    cause = RuntimeError("worker segfault")
    proxy._handle_worker_death(cause)

    # Broadcast happened event-driven: sticky flag set + EngineDeadError pushed.
    assert proxy._engine_dead is True
    item = r.queue.get_nowait()
    assert isinstance(item, EngineDeadError)
    assert item.root_cause is cause
    # Error is also recorded for the monitor loop (which drives pre_shutdown).
    assert proxy._error_queue.get_nowait() is cause


def test_register_worker_processes_with_session_reuse_factory(monkeypatch):
    """Session reuse replaces proxy.MpiPoolSession with a factory function."""
    pool_session = object()
    monkeypatch.setattr(proxy_module, "MpiPoolSession", lambda n_workers: pool_session)
    proxy = _bare_proxy()
    proxy.mpi_session = proxy_module.MpiPoolSession(1)
    proxy._worker_process_monitor = Mock()
    identities = [object()]

    proxy._register_worker_processes((proxy.READY_SIGNAL, None, identities))

    proxy._worker_process_monitor.register.assert_called_once_with(identities)


class _FakeWorkerInitStatusQueue:
    """Worker status queue that returns a fixed message sequence."""

    def __init__(self, messages):
        self._messages = list(messages)
        self.acks = []

    def poll(self, timeout):
        return bool(self._messages)

    def get(self):
        return self._messages.pop(0)

    def put(self, message):
        self.acks.append(message)


class _DeadAfterRegistrationMonitor:
    """Report a worker death only after the proxy registers identities."""

    remote_failure = None

    def __init__(self):
        self.identities = []

    def register(self, identities):
        self.identities = identities

    def find_dead_worker(self, *, include_remote):
        return self.identities[0] if self.identities else None

    def close(self):
        pass


def test_worker_death_before_ready_is_reported_from_registered_identity():
    """A pre-READY worker death must not depend on its MPI future finishing."""
    identity = WorkerProcessIdentity(
        rank=3, pid=12345, start_time=67890, hostname="localhost", pid_namespace=1
    )
    identity_status = (GenerationExecutorProxy.WORKER_PROCESS_IDENTITIES_SIGNAL, None, [identity])

    proxy = _bare_proxy()
    proxy.mpi_session = object()
    proxy.worker_init_status_queue = _FakeWorkerInitStatusQueue([identity_status])
    proxy._worker_process_monitor = _DeadAfterRegistrationMonitor()
    proxy.mpi_futures = [_Future()]  # Deliberately remains pending.
    proxy._fatal_error = None
    proxy.doing_shutdown = False
    proxy.pre_shutdown = _Mock()
    proxy._handle_background_error = _Mock()

    with pytest.raises(RuntimeError, match=r"rank 3 \(pid 12345\) lost process liveness"):
        proxy._wait_for_executor_workers_ready()

    assert not proxy.mpi_futures[0].done()
    assert proxy.worker_init_status_queue.acks == ["ACK"]
    proxy.pre_shutdown.assert_called_once_with()


def test_remote_worker_death_before_ready_is_reported():
    """Remote worker death must be polled before the error monitor starts."""
    error = RuntimeError("remote worker died")

    proxy = _bare_proxy()
    proxy.mpi_session = _Mock()
    proxy.mpi_session.check_worker_error.return_value = error
    proxy.worker_init_status_queue = _FakeWorkerInitStatusQueue([])
    proxy._worker_process_monitor = _Mock()
    proxy._worker_process_monitor.find_dead_worker.return_value = None
    proxy.mpi_futures = []
    proxy._fatal_error = None
    proxy._error_queue = _queue.Queue()
    proxy.doing_shutdown = False
    proxy.pre_shutdown = _Mock()
    proxy._handle_background_error = _Mock(
        side_effect=AssertionError("wait loop continued after remote worker death")
    )

    with pytest.raises(RuntimeError, match="remote worker died"):
        proxy._wait_for_executor_workers_ready()

    proxy.mpi_session.check_worker_error.assert_called_once_with()
    assert proxy.worker_init_status_queue.acks == []
    assert proxy.mpi_futures == []
    assert proxy._fatal_error is error
    proxy.pre_shutdown.assert_called_once_with()
    proxy._handle_background_error.assert_not_called()


def test_worker_identities_are_registered_once_before_ready():
    identity = WorkerProcessIdentity(
        rank=0, pid=12345, start_time=67890, hostname="localhost", pid_namespace=1
    )
    identity_status = (GenerationExecutorProxy.WORKER_PROCESS_IDENTITIES_SIGNAL, None, [identity])
    ready_status = (GenerationExecutorProxy.READY_SIGNAL, None, [identity])

    proxy = _bare_proxy()
    proxy.mpi_session = object()
    proxy.worker_init_status_queue = _FakeWorkerInitStatusQueue([identity_status, ready_status])
    proxy._worker_process_monitor = _Mock()
    proxy.mpi_futures = [_Future()]
    proxy._handle_background_error = _Mock()

    assert proxy._wait_for_executor_workers_ready() == ready_status
    proxy._worker_process_monitor.register.assert_called_once_with([identity])
    assert proxy.worker_init_status_queue.acks == ["ACK", "ACK"]


def test_worker_error_status_is_not_treated_as_identities():
    error = RuntimeError("backend construction failed")
    error_status = (error, "traceback", [object()])

    proxy = _bare_proxy()
    proxy.mpi_session = object()
    proxy.worker_init_status_queue = _FakeWorkerInitStatusQueue([error_status])
    proxy._worker_process_monitor = _Mock()
    proxy.mpi_futures = [_Future()]
    proxy._handle_background_error = _Mock()

    assert proxy._wait_for_executor_workers_ready() == error_status
    proxy._worker_process_monitor.register.assert_not_called()
    assert proxy.worker_init_status_queue.acks == ["ACK"]


def test_worker_publishes_identities_before_backend_construction(monkeypatch):
    identity = WorkerProcessIdentity(
        rank=0, pid=12345, start_time=67890, hostname="localhost", pid_namespace=1
    )
    events = []

    class _FakeComm:
        def barrier(self):
            pass

        def allgather(self, captured_identity):
            assert captured_identity == identity
            return [identity]

    class _FakeInitStatusQueue:
        succeeds = True

        def notify_with_retry(self, message):
            events.append(("notify", message[0]))
            return self.succeeds

    class _FailingWorker:
        def __init__(self, *args, **kwargs):
            events.append(("construct", None))
            raise RuntimeError("expected construction failure")

    init_status_queue = _FakeInitStatusQueue()

    def make_ipc_queue(*args, name, **kwargs):
        if name == "worker_init_status_queue":
            return init_status_queue
        return _Mock()

    fake_comm = _FakeComm()
    monkeypatch.setattr(worker_module, "mpi_comm", lambda: fake_comm)
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 0)
    monkeypatch.setattr(worker_module, "capture_worker_process_identity", lambda rank: identity)
    monkeypatch.setattr(worker_module, "set_mpi_session_cpp", lambda comm: None)
    monkeypatch.setattr(worker_module, "IpcQueue", make_ipc_queue)
    monkeypatch.setattr(worker_module, "FusedIpcQueue", lambda *args, **kwargs: _Mock())

    worker_queues = _Mock(
        frontend_result_queue_addrs=None,
        request_queue_addr=("request", b"key"),
        worker_init_status_queue_addr=("status", b"key"),
        resource_governor_queue_addr=None,
        result_queue_addr=("result", b"key"),
    )
    worker_module.worker_main(
        worker_queues=worker_queues,
        log_level=worker_module.logger.level,
        worker_cls=_FailingWorker,
        ready_signal=GenerationExecutorProxy.READY_SIGNAL,
        worker_process_identities_signal=(GenerationExecutorProxy.WORKER_PROCESS_IDENTITIES_SIGNAL),
    )

    assert events[:2] == [
        ("notify", GenerationExecutorProxy.WORKER_PROCESS_IDENTITIES_SIGNAL),
        ("construct", None),
    ]

    events.clear()
    init_status_queue.succeeds = False
    with pytest.raises(RuntimeError, match="Failed to deliver worker process identities to proxy"):
        worker_module.worker_main(
            worker_queues=worker_queues,
            log_level=worker_module.logger.level,
            worker_cls=_FailingWorker,
            ready_signal=GenerationExecutorProxy.READY_SIGNAL,
            worker_process_identities_signal=(
                GenerationExecutorProxy.WORKER_PROCESS_IDENTITIES_SIGNAL
            ),
        )

    assert events == [("notify", GenerationExecutorProxy.WORKER_PROCESS_IDENTITIES_SIGNAL)]


def test_non_leader_worker_raises_its_classified_error(monkeypatch):
    """A non-leader has no status queue, so it reports through its MPI future."""

    class _FakeComm:
        def barrier(self):
            pass

        def allgather(self, captured_identity):
            return [captured_identity]

    class _OomWorker:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("CUDA Runtime API error: cudaErrorMemoryAllocation")

    monkeypatch.setattr(worker_module, "mpi_comm", lambda: _FakeComm())
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 1)
    monkeypatch.setattr(worker_module, "capture_worker_process_identity", lambda rank: None)
    monkeypatch.setattr(worker_module, "set_mpi_session_cpp", lambda comm: None)

    with pytest.raises(RuntimeError, match="^Executor worker returned error on rank 1: ") as e:
        worker_module.worker_main(
            worker_queues=_Mock(frontend_result_queue_addrs=None),
            log_level=worker_module.logger.level,
            worker_cls=_OomWorker,
            ready_signal=GenerationExecutorProxy.READY_SIGNAL,
        )

    assert is_worker_startup_error(e.value)
    assert classify_startup_error(e.value).category == "resource"


def test_non_leader_classified_error_during_init_is_raised_as_is():
    info = StartupErrorInfo(
        "resource",
        "RuntimeError: cudaErrorMemoryAllocation",
        "Lower it.",
        "executor_creation/model",
        1,
    )
    error = wrap_worker_startup_error("Executor worker returned error", info)
    proxy = _proxy_awaiting_worker_init(owns_session=True, future_exception=error)

    with pytest.raises(RuntimeError) as excinfo:
        proxy._start_executor_workers({})

    assert excinfo.value is error
    assert str(error).startswith(
        "Executor worker returned error on rank 1 during executor_creation/model"
    )
    proxy.mpi_session.shutdown_abort.assert_called_once()
    assert proxy._engine_dead is True


def test_result_step_raises_on_engine_dead():
    res = GenerationResult.__new__(GenerationResult)
    res.queue = _queue.Queue()
    res.queue.put(EngineDeadError(RuntimeError("boom")))
    with pytest.raises(EngineDeadError):
        res._result_step()


def test_aresult_step_raises_on_engine_dead():
    """Async path must also unblock and raise via the _SyncQueue.put notify."""
    from tensorrt_llm.llmapi.utils import AsyncQueue

    async def run():
        res = GenerationResult.__new__(GenerationResult)
        res.aqueue = AsyncQueue()
        res.queue = res.aqueue.sync_q
        res.queue.put(EngineDeadError(RuntimeError("boom")))
        with pytest.raises(EngineDeadError):
            await res._aresult_step()

    asyncio.run(run())


def test_result_stays_failed_after_engine_dead():
    """A dead engine is a sticky terminal failure surfaced on every access."""
    res = GenerationResult.__new__(GenerationResult)
    res.queue = _queue.Queue()
    res._done = False
    res._terminal_error = None
    res.queue.put(EngineDeadError(RuntimeError("boom")))

    # First access consumes the queued error and records it as terminal.
    with pytest.raises(EngineDeadError):
        res._result_step()
    assert res._done is True
    assert res.queue.empty()

    # Repeated access must keep raising (not re-block, not return a
    # successful-looking self).
    with pytest.raises(EngineDeadError):
        res.result()
    with pytest.raises(EngineDeadError):
        res.result()
    # _exception() must keep surfacing the same failure, not None.
    assert isinstance(res._exception(), EngineDeadError)


def test_aresult_stays_failed_after_engine_dead():
    from tensorrt_llm.llmapi.utils import AsyncQueue

    async def run():
        res = GenerationResult.__new__(GenerationResult)
        res.aqueue = AsyncQueue()
        res.queue = res.aqueue.sync_q
        res._done = False
        res._terminal_error = None
        res.queue.put(EngineDeadError(RuntimeError("boom")))

        with pytest.raises(EngineDeadError):
            await res._aresult_step()
        assert res._done is True
        # Repeated await must keep raising, not return successful-looking self.
        with pytest.raises(EngineDeadError):
            await res.aresult()

    asyncio.run(run())


def test_submit_fast_fails_when_engine_already_dead():
    """submit() must reject new work immediately once the engine is dead."""
    proxy = _bare_proxy()
    proxy._fatal_error = None
    proxy._engine_dead = True
    # The sticky guard is the first thing submit() does, before it touches the
    # request, so a placeholder request is never dereferenced.
    with pytest.raises(EngineDeadError):
        proxy.submit(object())


class _FakeRequest:
    """Minimal GenerationRequest stand-in for the submit() re-check test."""

    disaggregated_params = None

    def set_id(self, request_id):
        self.id = request_id


@pytest.mark.parametrize("failure", ["death", "shutdown"])
def test_submit_rechecks_engine_death_after_registration(monkeypatch, failure):
    """Close the submit-vs-death race.

    If the engine dies between the top-of-submit guard and registering the
    result in _results (so _mark_engine_dead's one-shot sweep misses it),
    submit() must still fail fast and not leak the dangling result.
    """
    proxy = _bare_proxy()
    proxy._fatal_error = None
    proxy._engine_dead = False
    proxy.doing_shutdown = False
    proxy._results = {}
    proxy._start_dispatch_threads = lambda: None
    proxy._get_next_client_id = lambda: 42
    proxy._get_logprob_params = lambda request: None
    proxy._handle_background_error = lambda *a, **k: None

    fake_result = _FakeResult()

    def fake_generation_result(*args, **kwargs):
        # Simulate the error-monitor thread marking the engine dead mid-submit,
        # after the top guard passed but as the result is being created.
        if failure == "death":
            proxy._engine_dead = True
        else:
            proxy.doing_shutdown = True
        return fake_result

    monkeypatch.setattr("tensorrt_llm.executor.proxy.GenerationResult", fake_generation_result)

    from tensorrt_llm.executor.utils import EngineUnavailableError

    with pytest.raises(EngineDeadError if failure == "death" else EngineUnavailableError):
        proxy.submit(_FakeRequest())

    # The raced result must not be left dangling in _results.
    assert 42 not in proxy._results


def _serving_proxy():
    proxy = _bare_proxy(_workers_ready=True)

    def unexpected_shutdown():
        raise AssertionError("the request path must not run a blocking shutdown")

    proxy.shutdown = unexpected_shutdown
    return proxy


@pytest.mark.parametrize("queued", [True, False])
def test_background_engine_error_reaches_a_request_as_engine_dead(queued):
    # Every request sees a worker or command-connection error as
    # EngineDeadError (HTTP 503), including the one that drains it, and that
    # request does not run a blocking shutdown().
    proxy = _serving_proxy()
    pending = _FakeResult()
    proxy._results = {1: pending}
    lost = ConnectionError("Executor command connection was lost")
    if queued:
        proxy._error_queue.put(lost)
        with pytest.raises(EngineDeadError) as error:
            proxy._handle_background_error()
    else:
        with pytest.raises(EngineDeadError) as error:
            proxy._handle_background_error(lost)
    assert error.value.__cause__ is lost
    assert proxy._fatal_error is lost and proxy._engine_dead
    assert proxy._shutdown_event.is_set()
    assert isinstance(pending.queue.get_nowait(), EngineDeadError)


def test_error_monitor_tears_down_when_a_request_records_the_error_first():
    # When a request records the fatal error before the error monitor sees
    # it, the monitor still runs pre_shutdown, which sends the stop sentinel
    # and aborts pending requests.
    proxy = _serving_proxy()
    proxy._check_remote_worker_death = lambda: False
    proxy._check_mpi_workers = lambda *, include_remote: False
    torn_down = threading.Event()

    def pre_shutdown():
        proxy.doing_shutdown = True
        torn_down.set()

    proxy.pre_shutdown = pre_shutdown
    monitor = threading.Thread(target=proxy._error_monitor_loop, daemon=True)
    monitor.start()
    with pytest.raises(EngineDeadError):
        proxy._handle_background_error(ConnectionError("Executor command connection was lost"))
    assert torn_down.wait(2), "the error monitor exited without pre_shutdown"
    monitor.join(2)
    assert not monitor.is_alive()


@pytest.mark.timeout(30, method="thread")
def test_error_monitor_fails_the_engine_when_a_remote_rank_is_lost(monkeypatch):
    """The real error monitor turns remote supervision loss into engine death.

    No MPI future or forwarded worker error reports the loss, so only the
    monitor's remote supervision check can record it.
    """
    from tensorrt_llm.executor import remote_worker_process_monitor as remote
    from tensorrt_llm.executor.worker_process_monitor import WorkerProcessMonitor

    monkeypatch.setenv("TRTLLM_WORKER_WATCH", "1")
    monkeypatch.setenv("TRTLLM_WORKER_WATCH_HOST", "127.0.0.1")
    monkeypatch.setenv("TRTLLM_WORKER_WATCH_TIMEOUT", "1.5")
    proxy = _serving_proxy()
    proxy.mpi_session = SimpleNamespace()  # forwards no worker errors
    proxy._worker_process_monitor = WorkerProcessMonitor()
    pending = _FakeResult()
    proxy._results = {1: pending}
    endpoint = proxy._worker_process_monitor.start_remote(1, proxy._shutdown_event)
    watch = remote.WorkerProcessWatch(endpoint, 0)
    monitor = threading.Thread(target=proxy._error_monitor_loop, daemon=True)
    try:
        assert proxy._worker_process_monitor.wait_remote_ready()
        monitor.start()
        assert proxy.check_health()
        # The rank's reports stop, as when its node is lost.
        os.kill(watch._process.pid, signal.SIGKILL)
        monitor.join(10)
        assert not monitor.is_alive(), "the error monitor did not record the lost rank"
    finally:
        proxy._worker_process_monitor.close()
        watch.close()

    assert f"rank 0 (pid {os.getpid()}) lost process liveness" in str(proxy._fatal_error)
    dead = pending.queue.get_nowait()
    assert isinstance(dead, EngineDeadError) and dead.root_cause is proxy._fatal_error
    assert not proxy.check_health()


@pytest.mark.timeout(20, method="thread")
def test_command_connection_loss_after_ready_fails_the_engine():
    """Losing rank 0's command connection after READY makes the engine dead.

    The sender reports the loss through the proxy's failure callback: pending
    requests fail with EngineDeadError, health turns false and the error
    monitor records the loss as the fatal error.
    """
    proxy = _serving_proxy()
    proxy._command_failure_lock = threading.Lock()
    proxy._command_failure = None
    proxy.mpi_session = SimpleNamespace()
    proxy._worker_process_monitor = SimpleNamespace(find_dead_worker=lambda *, include_remote: None)
    pending = _FakeResult()
    proxy._results = {1: pending}
    peer = IpcQueue(None, is_server=True, socket_type=zmq.PULL)
    commands = IpcQueue(peer.address, is_server=False, socket_type=zmq.PUSH)
    proxy._request_sender = proxy_module._create_request_sender(
        commands, proxy._error_queue, weakref.WeakMethod(proxy._handle_command_failure)
    )
    monitor = threading.Thread(target=proxy._error_monitor_loop, daemon=True)
    monitor.start()
    try:
        proxy._send_request(CancellingRequest(1))
        assert peer.get(timeout=2)
        assert proxy.check_health()
        peer.close()
        monitor.join(10)
        assert not monitor.is_alive(), "the error monitor did not record the lost connection"
    finally:
        proxy._request_sender.close(timeout=2)
        peer.close()

    assert isinstance(proxy._fatal_error, ConnectionError)
    dead = pending.queue.get_nowait()
    assert isinstance(dead, EngineDeadError) and dead.root_cause is proxy._fatal_error
    assert not proxy.check_health()
    with pytest.raises(EngineDeadError):
        proxy._send_request(CancellingRequest(2))


@pytest.mark.parametrize("error", [EngineUnavailableError("queue full"), "bad request"])
def test_per_request_background_errors_stay_non_fatal(error):
    from tensorrt_llm.executor.utils import RequestError

    proxy = _serving_proxy()
    with pytest.raises(RequestError):
        proxy._handle_background_error(error)
    assert proxy._fatal_error is None and not proxy._engine_dead


def test_startup_background_errors_keep_their_original_type():
    # Startup failures are classified by type; they must not become
    # EngineDeadError before the workers are ready.
    proxy = _serving_proxy()
    proxy._workers_ready = False
    shutdowns = []
    proxy.shutdown = lambda: shutdowns.append(True)
    failure = RuntimeInitError("rank 1 failed to load")
    with pytest.raises(RuntimeInitError):
        proxy._handle_background_error(failure)
    assert shutdowns == [True]


def _llm_with_executor(executor):
    from tensorrt_llm.llmapi.llm import BaseLLM

    llm = object.__new__(BaseLLM)
    llm._encode_only = False
    llm._executor = executor
    return llm


@pytest.mark.parametrize("state", ["dead", "dead_then_shut_down", "shutting_down"])
def test_generate_async_tells_a_dead_engine_from_an_orderly_shutdown(state):
    """A dead engine raises EngineDeadError, not the retryable EngineUnavailableError.

    is_shutdown() is also true once a fatal error is recorded, and integrations
    that retry EngineUnavailableError would keep sending work to a dead instance.
    """
    from tensorrt_llm.executor.utils import EngineUnavailableError

    cause = RuntimeError("rank 1 died")
    dead = state != "shutting_down"
    executor = SimpleNamespace(
        engine_dead=dead,
        fatal_error=cause if dead else None,
        is_shutdown=lambda: True,
        shutdown=lambda: None,
    )
    llm = _llm_with_executor(executor)
    if state == "dead_then_shut_down":
        llm._shutdown_resources()
        assert llm._executor is None
    expected = EngineDeadError if dead else EngineUnavailableError
    with pytest.raises(expected) as error:
        llm.generate_async([1, 2, 3])
    if dead:
        assert "rank 1 died" in str(error.value)


def test_proxy_reports_engine_death_before_a_fatal_error_is_recorded():
    proxy = _bare_proxy()
    proxy._fatal_error = None
    proxy._engine_dead = False
    assert not proxy.engine_dead
    # Worker loss marks the engine dead first; /health records the error later.
    proxy._engine_dead = True
    assert proxy.engine_dead and proxy.fatal_error is None


# --- Remote (TLLM_SPAWN_PROXY_PROCESS / trtllm-llmapi-launch) mode coverage ---
# RemoteMpiCommSessionClient.submit() returns no futures, so worker death must
# travel server -> client as a RemoteWorkerDeath over the control socket and be
# surfaced by the proxy's _check_remote_worker_death().


def test_remote_worker_death_roundtrip():
    from tensorrt_llm.llmapi.mpi_session import RemoteWorkerDeath

    death = RemoteWorkerDeath.from_exception(ValueError("rank 3 exploded"))
    exc = death.to_exception()
    assert isinstance(exc, RuntimeError)
    assert "ValueError" in str(exc)
    assert "rank 3 exploded" in str(exc)


class _FakeZmqQueue:
    """poll()/get() stub fed with a fixed message sequence."""

    def __init__(self, messages):
        self._messages = list(messages)

    def poll(self, timeout):
        return bool(self._messages)

    def get(self):
        return self._messages.pop(0)


def _bare_remote_client(messages):
    from tensorrt_llm.llmapi.mpi_session import RemoteMpiCommSessionClient

    client = object.__new__(RemoteMpiCommSessionClient)  # bypass singleton
    client._is_shutdown = False
    client._pending_responses = []
    client.queue = _FakeZmqQueue(messages)
    return client


def test_client_check_worker_error_returns_death_and_buffers_others():
    from tensorrt_llm.llmapi.mpi_session import RemoteWorkerDeath

    death = RemoteWorkerDeath.from_exception(RuntimeError("boom"))
    client = _bare_remote_client([[1, 2, 3], death])

    exc = client.check_worker_error()
    assert isinstance(exc, RuntimeError) and "boom" in str(exc)
    # The non-error message was buffered for poll() (submit_sync path).
    assert client.poll() == [1, 2, 3]
    # Nothing left.
    assert client.check_worker_error() is None


def test_proxy_check_remote_worker_death_marks_engine_dead():
    proxy = _bare_proxy()
    proxy._fatal_error = None
    proxy._error_queue = _queue.Queue()
    proxy.doing_shutdown = False
    pre_shutdowns = []
    proxy.pre_shutdown = lambda: pre_shutdowns.append(1)
    r = _FakeResult()
    proxy._results = {1: r}

    death_exc = RuntimeError("Remote MPI worker died: X: boom")
    proxy.mpi_session = type("S", (), {"check_worker_error": lambda self: death_exc})()

    assert proxy._check_remote_worker_death() is True
    # Same fast-death behavior as the local-futures path:
    assert proxy._engine_dead is True
    assert isinstance(r.queue.get_nowait(), EngineDeadError)
    assert proxy._fatal_error is death_exc
    assert proxy._error_queue.get_nowait() is death_exc
    assert pre_shutdowns == [1]

    # Sessions without the hook (MpiPoolSession) are a no-op.
    proxy2 = _bare_proxy()
    proxy2.mpi_session = object()
    assert proxy2._check_remote_worker_death() is False


# --- Non-blocking teardown on a dead engine ---
# An abruptly-killed worker world never completes its mpi4py futures and
# never sends the result-queue shutdown sentinel, so an unbounded shutdown()
# blocks forever on f.result(), the dispatcher join, and the pool join.
# These tests pin the bounded-teardown behavior.


def _teardown_proxy(engine_dead):
    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy.doing_shutdown = True  # skip pre_shutdown(); teardown path only
    proxy._engine_dead = engine_dead
    proxy._fatal_error = RuntimeError("worker died") if engine_dead else None
    proxy.dispatch_result_thread = None
    proxy.rpc_client = None
    proxy.request_queue = _Mock()
    proxy.worker_init_status_queue = _Mock()
    proxy.result_queue = _Mock()
    proxy._resource_governor_queue = None
    # Closed by shutdown() alongside the queues above.
    proxy.profile_ack_queue = _Mock()
    proxy._owns_mpi_session = True
    proxy.mpi_session = _Mock()
    proxy._handle_background_error = lambda *a, **k: None
    return proxy


def test_shutdown_does_not_block_on_dead_engine():
    """With the engine dead, never-completing futures must not hang teardown."""
    proxy = _teardown_proxy(engine_dead=True)
    pending = _Future()  # never completes: abrupt worker death
    done = _Future()
    done.set_exception(RuntimeError("captured by mpi_done_callback already"))
    proxy.mpi_futures = [pending, done]

    dispatcher = _Mock()
    dispatcher.is_alive.return_value = True
    proxy.dispatch_result_thread = dispatcher

    start = _time.monotonic()
    proxy.shutdown()
    elapsed = _time.monotonic() - start

    # One collective 5 s grace, not an unbounded f.result() per future.
    assert elapsed < 30
    assert not pending.done()
    # The dispatcher join is bounded (daemon thread is leaked, not awaited).
    dispatcher.stop.assert_called_once()
    dispatcher.join.assert_called_once_with(timeout=5.0)
    # The dead pool is not joined; the session is abandoned instead.
    proxy.mpi_session.abandon.assert_called_once_with()
    proxy.mpi_session.shutdown.assert_not_called()
    assert proxy.workers_started is False


def test_shutdown_keeps_blocking_semantics_when_engine_alive():
    """Orderly shutdown is unchanged: futures reaped, session joined."""
    proxy = _teardown_proxy(engine_dead=False)
    done = _Future()
    done.set_result(None)
    proxy.mpi_futures = [done]

    dispatcher = _Mock()
    dispatcher.is_alive.return_value = True
    proxy.dispatch_result_thread = dispatcher

    proxy.shutdown()

    dispatcher.join.assert_called_once_with(timeout=None)
    proxy.mpi_session.shutdown.assert_called_once_with()
    proxy.mpi_session.abandon.assert_not_called()
    assert proxy.workers_started is False


def test_shutdown_bounds_wait_on_worker_that_never_finishes(monkeypatch):
    """A worker that never completes (with no error queued) cannot wedge shutdown.

    The wait is one deadline shared by all futures, and running out of it
    routes the rest of teardown through the dead-engine path.
    """
    monkeypatch.setattr(GenerationExecutorProxy, "_WORKER_SHUTDOWN_TIMEOUT_S", 0.5)
    proxy = _teardown_proxy(engine_dead=False)
    r = _FakeResult()
    proxy._results = {1: r}
    done = _Future()
    done.set_result(None)
    stuck = [_Future() for _ in range(4)]  # never complete
    proxy.mpi_futures = [done, *stuck]

    dispatcher = _Mock()
    dispatcher.is_alive.return_value = True
    proxy.dispatch_result_thread = dispatcher

    start = _time.monotonic()
    proxy.shutdown()
    elapsed = _time.monotonic() - start

    # One shared deadline, not one per stuck future (which would be 2 s here).
    assert elapsed < 1.5
    assert proxy._engine_dead is True
    item = r.queue.get_nowait()
    assert isinstance(item, EngineDeadError)
    assert isinstance(item.root_cause, TimeoutError)
    dispatcher.join.assert_called_once_with(timeout=5.0)
    proxy.mpi_session.abandon.assert_called_once_with()
    proxy.mpi_session.shutdown.assert_not_called()
    assert proxy.workers_started is False


def test_shutdown_does_not_shut_down_external_session():
    """An externally owned session must stay alive even on a dead engine."""
    proxy = _teardown_proxy(engine_dead=True)
    proxy._owns_mpi_session = False
    proxy.mpi_futures = []

    proxy.shutdown()

    proxy.mpi_session.shutdown.assert_not_called()
    proxy.mpi_session.abandon.assert_not_called()


def test_abandon_mpi_pool_threads_unblocks_interpreter_exit():
    """Both exit-join mechanisms release a wedged pool manager thread.

    The thread is deregistered from mpi4py's THREADS_QUEUES and CPython's
    _shutdown_locks, so process exit can proceed without joining it.
    """
    import sys as _sys
    import threading as _threading
    import types as _types

    from tensorrt_llm.llmapi.mpi_session import _abandon_mpi_pool_threads

    release = _threading.Event()
    wedged = _threading.Thread(target=release.wait, name="fake_manager")
    wedged.daemon = False
    wedged.start()
    try:
        # Fake mpi4py registry module, as mpi4py would have registered it.
        fake_mod = _types.ModuleType("mpi4py.futures._lib")
        fake_mod.THREADS_QUEUES = {wedged: object()}
        prev = _sys.modules.get("mpi4py.futures._lib")
        _sys.modules["mpi4py.futures._lib"] = fake_mod
        try:
            fake_pool = _Mock()
            fake_pool._pool.thread = wedged

            _abandon_mpi_pool_threads(fake_pool)

            assert wedged not in fake_mod.THREADS_QUEUES
            shutdown_locks = getattr(_threading, "_shutdown_locks", None)
            if shutdown_locks is not None:  # CPython 3.9-3.12
                assert wedged._tstate_lock not in shutdown_locks
        finally:
            if prev is None:
                del _sys.modules["mpi4py.futures._lib"]
            else:
                _sys.modules["mpi4py.futures._lib"] = prev
    finally:
        release.set()
        wedged.join(timeout=5)


def test_abandon_mpi_pool_threads_tolerates_missing_pool():
    from tensorrt_llm.llmapi.mpi_session import _abandon_mpi_pool_threads

    _abandon_mpi_pool_threads(None)
    _abandon_mpi_pool_threads(object())  # no _pool attribute


def test_pool_session_reports_dead_manager_thread():
    from tensorrt_llm.llmapi.mpi_session import MpiPoolSession

    session = object.__new__(MpiPoolSession)
    session.mpi_pool = _Mock(_shutdown=False)
    session.mpi_pool._pool.thread.is_alive.return_value = False
    assert isinstance(session.check_worker_error(), RuntimeError)
    session.mpi_pool = None  # keep __del__ from shutting down the fake pool


def test_mark_engine_dead_releases_exit_joins_immediately():
    """Exit-join release must happen at detection time, not at teardown.

    CPython's exit sequence joins non-daemon threads before atexit/GC can
    run shutdown(), so a wedged pool manager thread must be deregistered
    the moment the engine is marked dead.
    """
    proxy = _bare_proxy()
    proxy.mpi_session = _Mock()

    proxy._mark_engine_dead(RuntimeError("worker died"))
    proxy.mpi_session.release_exit_joins.assert_called_once_with()

    # Sticky: a second death report must not re-release.
    proxy._mark_engine_dead(RuntimeError("again"))
    proxy.mpi_session.release_exit_joins.assert_called_once_with()


def test_mark_engine_dead_releases_external_sessions_too():
    """Ownership must not gate the exit-join release.

    The LLM API creates the session and passes it in, so the proxy does
    not own it; the release is non-destructive bookkeeping and must still
    happen.
    """
    proxy = _bare_proxy()
    proxy._owns_mpi_session = False
    proxy.mpi_session = _Mock()

    proxy._mark_engine_dead(RuntimeError("worker died"))
    proxy.mpi_session.release_exit_joins.assert_called_once_with()
    # But destructive teardown is still reserved for the owner.
    proxy.mpi_session.abandon.assert_not_called()
    proxy.mpi_session.shutdown.assert_not_called()


def test_pool_session_shutdown_never_blocks_after_release():
    """A released session never blocks, even on an explicit shutdown().

    After release_exit_joins(), a blocking shutdown() from the session
    owner must not join the dead pool.
    """
    from tensorrt_llm.llmapi.mpi_session import MpiPoolSession

    session = MpiPoolSession.__new__(MpiPoolSession)
    pool = _Mock()
    pool._pool.thread = None  # no real manager thread to deregister
    session.mpi_pool = pool
    # __init__ is bypassed above; seed the attributes that shutdown() reads
    # so the test exercises the release/shutdown contract, not attribute
    # lookup on a raw-constructed session. Keep them minimal:
    #   * n_workers is only used by shutdown()'s log line.
    #   * _wait_shutdown gates the post-shutdown worker-exit barrier;
    #     the test targets the blocking-join guard, so leave it off.
    session.n_workers = 1
    session._wait_shutdown = False

    session.release_exit_joins()
    session.shutdown()  # owner asks for the default blocking shutdown

    pool.shutdown.assert_called_once_with(wait=False)


# --- Ordered teardown on initialization failure (_fail_initialization) ---
# A rank that dies during init leaves its peers wedged in the init collective
# still holding their weights, so the init wait loop must abort the owned
# world strictly BEFORE marking the engine dead: release_exit_joins() (via
# _mark_engine_dead) marks the pool dead, which forces shutdown_abort()'s
# blocking shutdown() non-blocking and defangs its MPI_Abort escalation.


def _proxy_awaiting_worker_init(
    owns_session: bool, future_exception=None, ready_status=None, future_cancelled=False
):
    """Proxy parked in _start_executor_workers' init-status wait loop.

    Seeds only what that path touches: a status queue, one worker future,
    the process monitor, and the session. The spawn itself is stubbed --
    the contract under test is what the wait loop does on each
    initialization-failure path. By default the future is already finished
    successfully (a silent non-leader death) and the status queue never
    reports ready; ``future_exception`` makes the worker die raising
    instead, ``future_cancelled`` makes the future cancelled, and
    ``ready_status`` makes the status queue deliver that tuple (a pending
    future) to exercise the non-ready path.
    """
    proxy = _bare_proxy()
    proxy._error_queue = _queue.Queue()
    proxy._fatal_error = None
    proxy._command_failure_lock = threading.Lock()
    proxy._workers_ready = False
    proxy._command_failure = None
    proxy._owns_mpi_session = owns_session
    proxy.worker_cls = object
    # This partial fixture owns no worker or socket resources. Its finalizer
    # must not wait on fake futures or tear down uninitialized fields.
    proxy.shutdown = _Mock()
    proxy.doing_shutdown = True

    worker_future = _Future()
    if ready_status is None:
        if future_cancelled:
            assert worker_future.cancel()
        elif future_exception is not None:
            worker_future.set_exception(future_exception)
        else:
            worker_future.set_result(None)

    proxy.mpi_session = _Mock()
    proxy.mpi_session.submit.return_value = [worker_future]
    # No worker error was forwarded unless a test sets one.
    proxy.mpi_session.check_worker_error.return_value = None
    proxy._worker_process_monitor = _Mock()
    proxy._worker_process_monitor.find_dead_worker.return_value = None
    proxy._worker_process_monitor.remote_failure = None

    status_queue = _Mock()
    if ready_status is None:
        status_queue.poll.return_value = False  # worker never signals ready
    else:
        status_queue.poll.return_value = True
        status_queue.get.return_value = ready_status
    proxy.worker_init_status_queue = status_queue
    return proxy


@pytest.mark.timeout(10, method="thread")
@pytest.mark.parametrize("loss_at", ["waiting-for-ready", "readiness-transition"])
def test_early_command_disconnect_aborts_before_marking_dead(tmp_path, loss_at):
    """An eager command monitor must preserve ordered initialization teardown."""
    proxy = _proxy_awaiting_worker_init(
        owns_session=True, ready_status=(GenerationExecutorProxy.READY_SIGNAL, None)
    )
    pending = _FakeResult()
    proxy._results = {1: pending}
    proxy._num_frontends = 2
    proxy._multi_frontend_ipc_dir = str(tmp_path)
    proxy._multi_frontend_hmac = b"k" * 32
    proxy._enable_resource_governor = False
    proxy.mpi_session.check_worker_error.return_value = None
    status_queue = proxy.worker_init_status_queue
    address = (
        proxy_module.multi_frontend_request_addr(str(tmp_path)),
        proxy._multi_frontend_hmac,
    )
    peer = IpcQueue(address, is_server=True, socket_type=zmq.PULL)
    peer_monitor = peer.socket.get_monitor_socket(events=zmq.EVENT_HANDSHAKE_SUCCEEDED)
    try:
        # Exercise the real startup callback selected by queue construction,
        # before any generation command or worker READY message exists.
        proxy._setup_queues()
        proxy.worker_init_status_queue.close()
        proxy.worker_init_status_queue = status_queue
        assert peer_monitor.poll(2000), "command transport did not establish a connection"
        peer.socket.disable_monitor()
        peer_monitor.close(linger=0)
        proxy._handle_background_error = _Mock(wraps=proxy._handle_background_error)

        def disconnect():
            peer.close()
            proxy._request_sender._thread.join(timeout=2)
            assert not proxy._request_sender._thread.is_alive()
            return True

        if loss_at == "waiting-for-ready":
            status_queue.poll.return_value = False
            disconnect()
        else:
            # READY has arrived, but initialization has not yet committed to
            # runtime failure handling. A loss here must not fall between them.
            proxy._worker_process_monitor.wait_remote_ready.side_effect = disconnect

        with pytest.raises(RuntimeError, match="initialization") as error:
            proxy._start_executor_workers({})

        cause = error.value.__cause__
        assert isinstance(cause, ConnectionError)
        assert proxy._fatal_error is cause
        assert pending.queue.get_nowait().root_cause is cause
        proxy.mpi_session.shutdown_abort.assert_called_once_with(reason=cause)
        called = [call[0] for call in proxy.mpi_session.mock_calls]
        assert called.index("shutdown_abort") < called.index("release_exit_joins")
        proxy._handle_background_error.assert_not_called()
        assert proxy._error_queue.empty()
    finally:
        peer_monitor.close(linger=0)
        peer.close()
        if proxy._request_sender is not None:
            proxy._request_sender.close(timeout=2)
        if hasattr(proxy, "result_queue"):
            proxy.result_queue.close()
        if proxy.worker_init_status_queue is not status_queue:
            proxy.worker_init_status_queue.close()


@pytest.mark.timeout(20, method="thread")
def test_failed_worker_submit_releases_the_process_watch_port(monkeypatch):
    """A worker submit that raises frees a fixed process-watch port at once.

    The constructor raises, so nothing shuts the proxy down before garbage
    collection, and a retry in the same process binds the same port.
    """
    from tensorrt_llm.executor.worker_process_monitor import WorkerProcessMonitor
    from tensorrt_llm.llmapi.mpi_session import RemoteMpiCommSessionClient

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv("TRTLLM_WORKER_WATCH", "1")
    monkeypatch.setenv("TRTLLM_WORKER_WATCH_HOST", "127.0.0.1")
    monkeypatch.setenv("TRTLLM_WORKER_WATCH_PORT", str(port))
    proxy = _proxy_awaiting_worker_init(owns_session=True)
    proxy.model_world_size = 1
    proxy._shutdown_event = threading.Event()
    proxy._worker_process_monitor = WorkerProcessMonitor()
    proxy._request_sender = _Mock()
    proxy.mpi_session = _Mock(spec=RemoteMpiCommSessionClient)
    # RemoteMpiCommSessionClient.submit pickles its arguments synchronously.
    proxy.mpi_session.submit.side_effect = TypeError("cannot pickle 'module' object")
    retry = WorkerProcessMonitor()
    try:
        with pytest.raises(TypeError, match="cannot pickle"):
            proxy._start_executor_workers({})
        assert not proxy.workers_started
        assert retry.start_remote(1, threading.Event()).address.endswith(f":{port}")
        proxy._request_sender.close.assert_called_once()
    finally:
        retry.close()
        proxy._worker_process_monitor.close()


def test_remote_supervision_failure_after_ready_preserves_startup_error():
    proxy = _proxy_awaiting_worker_init(
        owns_session=True, ready_status=(GenerationExecutorProxy.READY_SIGNAL, None)
    )
    proxy._worker_process_monitor.wait_remote_ready.return_value = False
    proxy._worker_process_monitor.find_dead_worker.return_value = WorkerProcessIdentity(
        1, 4321, None, "follower", None
    )
    pending = _FakeResult()
    proxy._results = {1: pending}

    with pytest.raises(RuntimeInitError, match="supervision is unavailable") as error:
        proxy._start_executor_workers({})

    cause = error.value.__cause__
    assert isinstance(cause, RuntimeInitError) and cause.reason == "worker_died"
    assert "rank 1 (pid 4321)" in str(cause)
    # The rank loss, not the generic supervision failure, names the next step.
    assert classify_startup_error(error.value).reason == "worker_died"
    assert proxy._fatal_error is cause
    assert pending.queue.get_nowait().root_cause is cause
    called = [call[0] for call in proxy.mpi_session.mock_calls]
    assert called.index("shutdown_abort") < called.index("release_exit_joins")


@pytest.mark.timeout(20, method="thread")
def test_rank_lost_before_its_first_report_fails_init_before_ready(monkeypatch):
    """A remote rank that never reports must fail init, not wait for READY.

    The rank can exit after submission but before its helper's first report,
    while the reporting ranks block in the init collective.
    """
    from tensorrt_llm.executor import remote_worker_process_monitor as remote
    from tensorrt_llm.executor.worker_process_monitor import WorkerProcessMonitor
    from tensorrt_llm.llmapi.mpi_session import RemoteMpiCommSessionClient

    monkeypatch.setenv("TRTLLM_WORKER_WATCH", "1")
    monkeypatch.setenv("TRTLLM_WORKER_WATCH_HOST", "127.0.0.1")
    monkeypatch.setattr(remote, "_REGISTRATION_TIMEOUT", 1.0)
    proxy = _proxy_awaiting_worker_init(owns_session=True)
    proxy.worker_init_status_queue.poll.side_effect = lambda _timeout: _time.sleep(0.05)
    proxy.model_world_size = 2
    proxy._shutdown_event = threading.Event()
    proxy._worker_process_monitor = WorkerProcessMonitor()
    watches = []

    def submit(*_args, process_watch_endpoint, **_kwargs):
        # Rank 0 reports and keeps running; rank 1 is gone before its report.
        watches.append(remote.WorkerProcessWatch(process_watch_endpoint, 0))
        return [_Future()]

    proxy.mpi_session = _Mock(spec=RemoteMpiCommSessionClient)
    proxy.mpi_session.check_worker_error.return_value = None
    proxy.mpi_session.submit.side_effect = submit
    pending = _FakeResult()
    proxy._results = {1: pending}
    try:
        with pytest.raises(RuntimeError, match="died during initialization") as error:
            proxy._start_executor_workers({})
    finally:
        proxy._worker_process_monitor.close()
        for watch in watches:
            watch.close()

    cause = error.value.__cause__
    assert isinstance(cause, RuntimeInitError) and cause.reason == "worker_died"
    assert "ranks [1] did not report to process-watch endpoint tcp://127.0.0.1:" in str(cause)
    # The rank may still run with its reports going elsewhere: keep the network hint.
    assert remote.WORKER_WATCH_HINT in cause.hint
    assert proxy._engine_dead is True
    assert isinstance(pending.queue.get_nowait(), EngineDeadError)
    called = [c[0] for c in proxy.mpi_session.mock_calls]
    assert called.index("shutdown_abort") < called.index("release_exit_joins")


def test_worker_death_during_init_aborts_the_wedged_world():
    """A rank dying during init must not leave its peers wedged.

    A non-leader rank that fails setup returns without notifying anyone, so
    the survivors stay blocked in the init collective still holding their
    share of the weights. Raising alone leaks them until job end and makes
    the next blocking shutdown() hang instead of reporting the failure.
    """
    proxy = _proxy_awaiting_worker_init(owns_session=True)
    r = _FakeResult()
    proxy._results = {1: r}

    with pytest.raises(RuntimeError, match="died during initialization"):
        proxy._start_executor_workers({})

    # The world is recorded dead and forcibly torn down, not merely abandoned.
    assert proxy._engine_dead is True
    proxy.mpi_session.shutdown_abort.assert_called_once()
    # Exit joins are released, so a later join cannot block on the dead pool.
    proxy.mpi_session.release_exit_joins.assert_called_once_with()
    # Pending work fails fast rather than waiting on a gone producer.
    assert isinstance(r.queue.get_nowait(), EngineDeadError)


def test_worker_death_during_init_does_not_abort_borrowed_session():
    """An externally owned session is marked dead but never torn down.

    Its owner (the LLM API, or the test session-reuse pool) tears it down;
    aborting it here would kill a session this proxy did not create.
    """
    proxy = _proxy_awaiting_worker_init(owns_session=False)

    with pytest.raises(RuntimeError, match="died during initialization"):
        proxy._start_executor_workers({})

    assert proxy._engine_dead is True
    proxy.mpi_session.shutdown_abort.assert_not_called()
    # The non-destructive part still has to happen for the borrowed session.
    proxy.mpi_session.release_exit_joins.assert_called_once_with()


def test_worker_death_during_init_aborts_before_marking_dead():
    """The abort must precede the engine-dead bookkeeping.

    shutdown_abort() escalates to MPI_Abort only when its own blocking
    shutdown() overruns the grace period, but release_exit_joins() (reached
    via _mark_engine_dead) marks the pool dead, which forces that shutdown()
    non-blocking. Marking first would therefore silently defang the abort and
    leave wedged ranks holding their weights.
    """
    proxy = _proxy_awaiting_worker_init(owns_session=True)

    with pytest.raises(RuntimeError, match="died during initialization"):
        proxy._start_executor_workers({})

    # Mock records child calls in order, so read the ordering off the session.
    called = [c[0] for c in proxy.mpi_session.mock_calls]
    assert called.index("shutdown_abort") < called.index("release_exit_joins")


def test_worker_death_during_init_marks_dead_even_if_abort_raises():
    """A failing abort must not skip the engine-dead bookkeeping.

    If shutdown_abort() itself raises, _mark_engine_dead() (pending-result
    broadcast + exit-join release) must still run, and the original
    initialization error must be the one raised, not the teardown failure.
    """
    proxy = _proxy_awaiting_worker_init(owns_session=True)
    proxy.mpi_session.shutdown_abort.side_effect = RuntimeError("abort blew up")
    r = _FakeResult()
    proxy._results = {1: r}

    with pytest.raises(RuntimeError, match="died during initialization"):
        proxy._start_executor_workers({})

    assert proxy._engine_dead is True
    proxy.mpi_session.release_exit_joins.assert_called_once_with()
    assert isinstance(r.queue.get_nowait(), EngineDeadError)


def test_worker_exception_death_during_init_aborts_before_marking_dead():
    """A rank dying RAISING during init must keep the abort-before-mark order.

    add_done_callback() runs its callback synchronously when the future has
    already completed, so registering the fast-death callback before the init
    loop would let _handle_worker_death -> _mark_engine_dead ->
    release_exit_joins() mark the pool dead ahead of the loop's abort,
    defanging the MPI_Abort escalation. Registration is therefore deferred
    until the world reported ready; this pins the ordering for the
    exceptional-future death mode the silent-death test cannot see.
    """
    boom = RuntimeError("rank raised during init")
    proxy = _proxy_awaiting_worker_init(owns_session=True, future_exception=boom)

    with pytest.raises(RuntimeError, match="died during initialization") as excinfo:
        proxy._start_executor_workers({})

    # The worker's own exception is preserved as the cause.
    assert excinfo.value.__cause__ is boom
    assert proxy._engine_dead is True
    proxy.mpi_session.shutdown_abort.assert_called_once()
    called = [c[0] for c in proxy.mpi_session.mock_calls]
    assert called.index("shutdown_abort") < called.index("release_exit_joins")


def test_worker_exception_death_during_init_does_not_abort_borrowed_session():
    proxy = _proxy_awaiting_worker_init(
        owns_session=False, future_exception=RuntimeError("rank raised during init")
    )

    with pytest.raises(RuntimeError, match="died during initialization"):
        proxy._start_executor_workers({})

    assert proxy._engine_dead is True
    proxy.mpi_session.shutdown_abort.assert_not_called()
    proxy.mpi_session.release_exit_joins.assert_called_once_with()


def test_cancelled_worker_future_during_init_is_treated_as_death():
    """A cancelled worker future must fail init through the ordered teardown.

    done() is True for a cancelled future and exception() then raises
    CancelledError, so returning it from detection would escape the init
    wait loop through a side entrance without the abort-before-mark
    teardown; skipping the future instead would leave detection blind while
    the ready wait loop spins forever. A cancelled worker_main future means
    that rank can never come up, so it is a death like any other
    (mirroring _check_mpi_futures on the runtime path).
    """
    proxy = _proxy_awaiting_worker_init(owns_session=True, future_cancelled=True)

    with pytest.raises(RuntimeError, match="died during initialization"):
        proxy._start_executor_workers({})

    assert proxy._engine_dead is True
    proxy.mpi_session.shutdown_abort.assert_called_once()
    called = [c[0] for c in proxy.mpi_session.mock_calls]
    assert called.index("shutdown_abort") < called.index("release_exit_joins")


def test_non_ready_status_during_init_aborts_then_marks_dead():
    """The non-ready status path must run the same ordered teardown.

    Before the shared _fail_initialization helper it aborted but never marked
    the engine dead, so pending-result and exit-join cleanup was inconsistent
    with the worker-death path.
    """
    err = ValueError("worker init failed")
    proxy = _proxy_awaiting_worker_init(owns_session=True, ready_status=(err, "trace"))
    r = _FakeResult()
    proxy._results = {1: r}

    with pytest.raises(RuntimeError, match="returned error") as excinfo:
        proxy._start_executor_workers({})

    assert excinfo.value.__cause__ is err
    assert proxy._engine_dead is True
    proxy.mpi_session.shutdown_abort.assert_called_once()
    called = [c[0] for c in proxy.mpi_session.mock_calls]
    assert called.index("shutdown_abort") < called.index("release_exit_joins")
    # Pending work fails fast on this path too.
    assert isinstance(r.queue.get_nowait(), EngineDeadError)


def test_non_ready_status_reports_worker_rank_stage_and_root_cause():
    """The raised error names the rank, stage and root cause the worker classified.

    Pickling drops the worker exception's cause chain and traceback, so the
    worker sends its classification along and the proxy error carries it.
    """
    err = KeyError("lm_head.weight")
    info = StartupErrorInfo(
        "model_load",
        "KeyError: 'lm_head.weight'",
        "Check the checkpoint.",
        "executor_creation/model",
        0,
    )
    proxy = _proxy_awaiting_worker_init(owns_session=True, ready_status=(err, "trace", info))

    with pytest.raises(RuntimeError) as excinfo:
        proxy._start_executor_workers({})

    assert str(excinfo.value) == (
        "Executor worker returned error on rank 0 during executor_creation/model: "
        "[model_load] KeyError: 'lm_head.weight'"
    )
    assert excinfo.value.__cause__ is err
    assert classify_startup_error(excinfo.value) == info
    # The hint was logged before the abort, which can end the process.
    assert log_startup_error(excinfo.value, "LLM initialization failed") is None


def test_non_ready_status_during_init_does_not_abort_borrowed_session():
    proxy = _proxy_awaiting_worker_init(
        owns_session=False, ready_status=(ValueError("worker init failed"), "trace")
    )

    with pytest.raises(RuntimeError, match="returned error"):
        proxy._start_executor_workers({})

    assert proxy._engine_dead is True
    proxy.mpi_session.shutdown_abort.assert_not_called()
    proxy.mpi_session.release_exit_joins.assert_called_once_with()


def test_cancellation_tolerates_concurrent_terminal_failure():
    proxy = _bare_proxy()
    proxy._results = {42: _FakeResult()}
    proxy._fatal_error = None
    proxy.doing_shutdown = True
    proxy._request_sender = _Mock()
    proxy._request_sender.send.side_effect = EngineDeadError(RuntimeError("worker exited"))
    proxy.abort_request(42)
    proxy._request_sender.send.assert_called_once()


@pytest.mark.parametrize("remote_loss", [False, True])
def test_classified_worker_error_precedes_remote_liveness_loss_during_init(remote_loss):
    # A non-leader's helper reports its call's end before MPI delivers the
    # classified startup error. The generic liveness loss must not replace
    # that error once both are known.
    from tensorrt_llm._errors import ConfigInputError

    try:
        raise ConfigInputError("bad max_seq_len")
    except ConfigInputError as error:
        info = classify_startup_error(error, rank=1)
    proxy = _proxy_awaiting_worker_init(
        owns_session=True,
        future_exception=wrap_worker_startup_error("Executor worker returned error", info),
    )
    proxy.mpi_futures = proxy.mpi_session.submit.return_value
    if remote_loss:
        proxy._worker_process_monitor.find_dead_worker.return_value = WorkerProcessIdentity(
            1, 4321, None, "follower", None
        )
    with pytest.raises(RuntimeError) as error:
        proxy._wait_for_executor_workers_ready()
    assert is_worker_startup_error(error.value)
    assert classify_startup_error(error.value).category == "config_input"
