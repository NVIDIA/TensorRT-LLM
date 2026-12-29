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
import pickle
import queue as _queue
import threading
import threading as _threading
import time as _time
from concurrent.futures import Future as _Future
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from unittest.mock import Mock as _Mock

import pytest

from tensorrt_llm._startup_errors import (
    StartupErrorInfo,
    classify_startup_error,
    is_worker_startup_error,
    log_startup_error,
    wrap_worker_startup_error,
)
from tensorrt_llm.executor import EngineDeadError
from tensorrt_llm.executor import mpi_session as mpi
from tensorrt_llm.executor import worker as worker_module
from tensorrt_llm.executor.worker_process_monitor import WorkerProcessIdentity
from tensorrt_llm.llmapi.engine_client import proxy as proxy_module
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
from tensorrt_llm.llmapi.engine_client.result import GenerationResult

pytestmark = pytest.mark.cpu_only


class _NoOpCudaStream:
    """Real class so ``torch.cuda.Stream | None`` annotations stay valid under stubbing."""

    def __init__(self, *args, **kwargs) -> None:
        pass


@pytest.fixture(autouse=True)
def _stub_cuda_stream_on_cpu_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid real CUDA stream init in _start_executor_workers on GPU-less CPU stages."""
    import torch

    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "Stream", _NoOpCudaStream)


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
        self.aqueue = None


def _bare_proxy():
    proxy = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    proxy._engine_dead = False
    proxy._results = {}
    # Set so the __del__ -> shutdown() path is a clean no-op at GC time.
    proxy.workers_started = False
    proxy._multi_frontend_ipc_dir = None
    # Borrowed-session default; ownership-sensitive tests override it.
    proxy._owns_mpi_session = False
    return proxy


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

    def __init__(self):
        self.identities = []

    def register(self, identities):
        self.identities = identities

    def find_dead_worker(self):
        return self.identities[0] if self.identities else None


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

    with pytest.raises(RuntimeError, match=r"rank 3 \(pid 12345\) exited unexpectedly"):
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
    proxy._worker_process_monitor.find_dead_worker.return_value = None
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
    with pytest.raises(RuntimeError, match="expected construction failure") as excinfo:
        worker_module.worker_main(
            worker_queues=worker_queues,
            log_level=worker_module.logger.level,
            worker_cls=_FailingWorker,
            ready_signal=GenerationExecutorProxy.READY_SIGNAL,
            worker_process_identities_signal=(
                GenerationExecutorProxy.WORKER_PROCESS_IDENTITIES_SIGNAL
            ),
        )
    assert is_worker_startup_error(excinfo.value)

    assert events[:2] == [
        ("notify", GenerationExecutorProxy.WORKER_PROCESS_IDENTITIES_SIGNAL),
        ("construct", None),
    ]
    assert events[2][0] == "notify" and isinstance(events[2][1], RuntimeError)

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


def test_submit_rechecks_engine_death_after_registration(monkeypatch):
    """Close the submit-vs-death race.

    If the engine dies between the top-of-submit guard and registering the
    result in _results (so _mark_engine_dead's one-shot sweep misses it),
    submit() must still fail fast and not leak the dangling result.
    """
    proxy = _bare_proxy()
    proxy._fatal_error = None
    proxy._engine_dead = False
    proxy._results = {}
    proxy._start_dispatch_threads = lambda: None
    proxy._get_next_client_id = lambda: 42
    proxy._get_logprob_params = lambda request: None
    proxy._handle_background_error = lambda *a, **k: None

    fake_result = _FakeResult()

    def fake_generation_result(*args, **kwargs):
        # Simulate the error-monitor thread marking the engine dead mid-submit,
        # after the top guard passed but as the result is being created.
        proxy._engine_dead = True
        return fake_result

    monkeypatch.setattr(
        "tensorrt_llm.llmapi.engine_client.proxy.GenerationResult", fake_generation_result
    )

    with pytest.raises(EngineDeadError):
        proxy.submit(_FakeRequest())

    # The raced result must not be left dangling in _results.
    assert 42 not in proxy._results


# --- Remote (TLLM_SPAWN_PROXY_PROCESS / trtllm-llmapi-launch) mode coverage ---
# RemoteMpiCommSessionClient.submit() returns no futures, so worker death must
# travel server -> client as a RemoteWorkerDeath over the control socket and be
# surfaced by the proxy's _check_remote_worker_death().


def test_remote_worker_death_roundtrip():
    from tensorrt_llm.executor.mpi_session import RemoteWorkerDeath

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
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient

    client = object.__new__(RemoteMpiCommSessionClient)  # bypass singleton
    client._is_shutdown = False
    client._pending_responses = []
    client._io_lock = _threading.Lock()
    client.queue = _FakeZmqQueue(messages)
    return client


def test_client_check_worker_error_returns_death_and_buffers_others():
    from tensorrt_llm.executor.mpi_session import RemoteWorkerDeath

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
    proxy.mpi_futures = []
    proxy._worker_confirmed_dead = False
    proxy._error_queue = _queue.Queue()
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

    proxy._stop_dispatch_thread = _Mock(return_value=True)

    start = _time.monotonic()
    proxy.shutdown()
    elapsed = _time.monotonic() - start

    # One collective 5 s grace, not an unbounded f.result() per future.
    assert elapsed < 30
    assert not pending.done()
    proxy._stop_dispatch_thread.assert_called_once_with(drain=False)
    proxy.result_queue.close.assert_called_once_with()
    # The dead pool is not joined; the session is abandoned instead.
    proxy.mpi_session.abandon.assert_called_once_with()
    proxy.mpi_session.shutdown.assert_not_called()
    assert proxy.workers_started is False


def test_shutdown_keeps_blocking_semantics_when_engine_alive():
    """Orderly shutdown reaps futures, joins the dispatcher with a bounded timeout, and joins the session."""
    proxy = _teardown_proxy(engine_dead=False)
    done = _Future()
    done.set_result(None)
    proxy.mpi_futures = [done]

    proxy._stop_dispatch_thread = _Mock(return_value=True)

    proxy.shutdown()

    proxy._stop_dispatch_thread.assert_called_once_with(drain=True)
    proxy.result_queue.close.assert_called_once_with()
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

    proxy._stop_dispatch_thread = _Mock(return_value=True)

    start = _time.monotonic()
    proxy.shutdown()
    elapsed = _time.monotonic() - start

    # One shared deadline, not one per stuck future (which would be 2 s here).
    assert elapsed < 1.5
    assert proxy._engine_dead is True
    item = r.queue.get_nowait()
    assert isinstance(item, EngineDeadError)
    assert isinstance(item.root_cause, TimeoutError)
    proxy._stop_dispatch_thread.assert_called_once_with(drain=False)
    proxy.result_queue.close.assert_called_once_with()
    proxy.mpi_session.abandon.assert_called_once_with()
    proxy.mpi_session.shutdown.assert_not_called()
    assert proxy.workers_started is False


def test_shutdown_skips_result_socket_close_without_raising_timeout_error() -> None:
    """If a dispatcher still fails to exit, shutdown warns without raising TimeoutError."""
    proxy = _teardown_proxy(engine_dead=True)
    proxy.mpi_futures = []
    dispatcher = _Mock()
    dispatcher.is_alive.return_value = True
    proxy.dispatch_result_thread = dispatcher

    proxy.shutdown()

    dispatcher.stop.assert_called_once_with()
    dispatcher.join.assert_called_once_with(timeout=proxy._DISPATCH_STOP_TIMEOUT_S)
    proxy.result_queue.close.assert_not_called()
    proxy.mpi_session.abandon.assert_called_once_with()
    assert proxy.workers_started is False


@pytest.mark.parametrize(
    "block_site", ["normal_batch", "raising_batch", "after_task_error", "after_sentinel_log"]
)
def test_slow_dispatcher_settles_pending_requests_when_exiting_after_join_timeout(
    monkeypatch, block_site: str
) -> None:
    """A dispatcher blocked past join timeout still settles waiters and closes result_queue once."""
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.llmapi import utils as llmapi_utils

    proxy = _teardown_proxy(engine_dead=False)
    proxy.mpi_futures = []
    proxy.garbage_collection_gen0_threshold = None
    proxy.doing_shutdown = False
    in_block = threading.Event()
    release_block = threading.Event()
    pending = _FakeResult()
    other = _FakeResult()
    proxy._results = {1: other, 2: pending}

    class _BlockingErrorQueue:
        def __init__(self) -> None:
            self.items = []

        def put(self, item: object) -> None:
            in_block.set()
            assert release_block.wait(5)
            self.items.append(item)

    class _SlowResultQueue:
        def __init__(self) -> None:
            self.close_calls = 0

        def get(self) -> object:
            if block_site == "after_task_error":
                raise RuntimeError("task failed before stop_event")
            if block_site == "after_sentinel_log":
                return None
            in_block.set()
            assert release_block.wait(5)
            if block_site == "raising_batch":
                raise RuntimeError("batch read failed")
            return [ErrorResponse(1, "in-flight", 1)]

        def close(self) -> None:
            self.close_calls += 1

    if block_site == "after_task_error":
        proxy._error_queue = _BlockingErrorQueue()
    if block_site == "after_sentinel_log":
        real_info = llmapi_utils.logger.info

        def blocking_info(msg, *args, **kwargs):
            if "proxy_dispatch_result_thread" in str(msg):
                in_block.set()
                assert release_block.wait(5)
            return real_info(msg, *args, **kwargs)

        monkeypatch.setattr(llmapi_utils.logger, "info", blocking_info)
    proxy.result_queue = _SlowResultQueue()
    monkeypatch.setattr(proxy, "_DISPATCH_DRAIN_TIMEOUT_S", 0.02)
    monkeypatch.setattr(proxy, "_DISPATCH_STOP_TIMEOUT_S", 0.02)
    try:
        proxy._start_dispatch_threads()
        assert in_block.wait(5)
        proxy.doing_shutdown = True
        proxy.shutdown()
        assert proxy.dispatch_result_thread.is_alive()
        if block_site == "after_sentinel_log":
            assert proxy.result_queue.close_calls == 1
        else:
            assert proxy.result_queue.close_calls == 0
        release_block.set()
        proxy.dispatch_result_thread.join(timeout=5)
        assert not proxy.dispatch_result_thread.is_alive()
        assert proxy.result_queue.close_calls == 1
        if block_site == "normal_batch":
            assert other.queue.get_nowait().error_msg == "in-flight"
        else:
            assert other.queue.get_nowait().error_msg == "Executor proxy shut down"
        assert pending.queue.get_nowait().error_msg == "Executor proxy shut down"
        assert not proxy._results
    finally:
        release_block.set()
        if proxy.dispatch_result_thread is not None and proxy.dispatch_result_thread.is_alive():
            proxy.dispatch_result_thread.stop()
            proxy.dispatch_result_thread.join(timeout=5)


def test_submit_rejects_new_work_during_shutdown() -> None:
    """Submitting after shutdown starts fails fast without registering or starting threads."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.sampling_params import SamplingParams

    proxy = _teardown_proxy(engine_dead=False)
    proxy.doing_shutdown = True
    proxy._results = {}
    with pytest.raises(RuntimeError, match="shutting down"):
        proxy.submit(GenerationRequest([1, 2, 3], SamplingParams()))
    assert proxy.dispatch_result_thread is None
    assert not proxy._results


@pytest.mark.parametrize("engine_dead,send_tail", [(True, False), (False, True), (False, False)])
def test_shutdown_joins_real_dispatcher_before_socket_close(
    tmp_path, monkeypatch, engine_dead, send_tail
) -> None:
    """A quiet result lane cannot outlive shutdown or lose a healthy final batch."""
    from tensorrt_llm.executor.ipc import FusedIpcQueue
    from tensorrt_llm.executor.utils import ErrorResponse

    proxy = _teardown_proxy(engine_dead)
    proxy.mpi_futures = []
    proxy.garbage_collection_gen0_threshold = None
    proxy.doing_shutdown = False
    received = threading.Event()
    lane_ready = threading.Event()
    closing_dispatcher = threading.Event()
    writer_completed = _Future()
    proxy.result_queue = FusedIpcQueue(
        (f"ipc://{tmp_path / 'result.sock'}", b"private-test-key"),
        is_server=True,
        recv_timeout=0.02,
    )
    worker_lane = FusedIpcQueue(proxy.result_queue.address, is_server=False)
    pending = _FakeResult()
    proxy._results = {7: pending}
    real_recv = proxy.result_queue.queue._recv_data
    real_close = proxy.result_queue.close
    real_stop = proxy._stop_dispatch_thread
    closed = []

    def recv() -> object:
        received.set()
        batch = real_recv()
        if batch == []:
            lane_ready.set()
        return batch

    def close() -> None:
        assert not proxy.dispatch_result_thread.is_alive()
        closed.append(True)
        real_close()

    def stop(*, drain: bool) -> bool:
        closing_dispatcher.set()
        return real_stop(drain=drain)

    monkeypatch.setattr(proxy.result_queue.queue, "_recv_data", recv)
    monkeypatch.setattr(proxy.result_queue, "close", close)
    monkeypatch.setattr(proxy, "_stop_dispatch_thread", stop)
    monkeypatch.setattr(proxy, "_DISPATCH_DRAIN_TIMEOUT_S", 5.0 if send_tail else 0.1)
    monkeypatch.setattr(proxy.result_queue.queue.socket, "poll", _Mock(side_effect=AssertionError))

    def send_final_batch() -> None:
        try:
            worker_lane.put([])
            assert closing_dispatcher.wait(10)
            worker_lane.put([ErrorResponse(7, "final worker response", 7), None])
        except Exception as error:  # noqa: BLE001
            writer_completed.set_exception(error)
        else:
            writer_completed.set_result(None)

    writer = threading.Thread(target=send_final_batch) if send_tail else None
    try:
        if writer is not None:
            writer.start()
        proxy._start_dispatch_threads()
        assert received.wait(5)
        if writer is not None:
            assert lane_ready.wait(5)
        proxy.doing_shutdown = True
        proxy.shutdown()
        assert not proxy.dispatch_result_thread.is_alive()
        assert closed == [True]
        assert proxy._error_queue.empty()
        if send_tail:
            assert pending.queue.get_nowait().error_msg == "final worker response"
            assert not proxy.dispatch_result_thread.stop_event.is_set()
            writer_completed.result(timeout=5)
        elif not engine_dead:
            assert pending.queue.get_nowait().error_msg == "Executor proxy shut down"
            assert not proxy._results
    finally:
        if writer is not None and writer.ident is not None:
            closing_dispatcher.set()
            writer.join(timeout=5)
        if proxy.dispatch_result_thread is not None and proxy.dispatch_result_thread.is_alive():
            proxy.dispatch_result_thread.stop()
            if writer is None:
                worker_lane.put(None)
            proxy.dispatch_result_thread.join(timeout=5)
        worker_lane.close()
        if proxy.dispatch_result_thread is None or not proxy.dispatch_result_thread.is_alive():
            real_close()
        proxy.workers_started = False


@pytest.mark.parametrize("trailing_raises", [False, True])
def test_dispatch_final_batch_notifies_async_waiter_before_sentinel(
    tmp_path, monkeypatch, trailing_raises: bool
) -> None:
    """A sentinel or trailing cleanup error must not skip notifications, cleanup, or exit."""
    from tensorrt_llm.executor.ipc import FusedIpcQueue
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.llmapi.utils import AsyncQueue

    released_ids = []

    def flaky_release(response: object) -> None:
        cid = getattr(response, "client_id", None)
        released_ids.append(cid)
        if trailing_raises and cid == 8:
            raise RuntimeError("trailing cleanup boom")

    if trailing_raises:
        monkeypatch.setattr(proxy_module, "release_undelivered_response", flaky_release)

    async def run() -> None:
        proxy = _bare_proxy()
        proxy._error_queue = _queue.Queue()
        proxy.dispatch_result_thread = None
        proxy.garbage_collection_gen0_threshold = None
        proxy.doing_shutdown = False
        proxy.result_queue = FusedIpcQueue(
            (f"ipc://{tmp_path / 'final.sock'}", b"private-test-key"),
            is_server=True,
            recv_timeout=5,
        )
        worker_lane = FusedIpcQueue(proxy.result_queue.address, is_server=False)
        pending = _FakeResult()
        aqueue = AsyncQueue()
        pending.queue = aqueue.sync_q
        proxy._results = {7: pending}
        ready = asyncio.Event()
        get_calls = 0
        real_get = proxy.result_queue.get

        def counting_get() -> object:
            nonlocal get_calls
            get_calls += 1
            return real_get()

        monkeypatch.setattr(proxy.result_queue, "get", counting_get)

        async def wait_response() -> object:
            ready.set()
            return await aqueue.get()

        waiter = asyncio.create_task(wait_response())
        try:
            await ready.wait()
            batch = [ErrorResponse(7, "final response", 7), None]
            if trailing_raises:
                batch.extend([ErrorResponse(8, "trailing-1", 8), ErrorResponse(9, "trailing-2", 9)])
            worker_lane.put(batch)
            proxy._start_dispatch_threads()
            response = await asyncio.wait_for(waiter, 2)
            assert proxy.dispatch_result_thread is not None
            await asyncio.to_thread(proxy.dispatch_result_thread.join, 5)
            assert not proxy.dispatch_result_thread.is_alive()
            assert get_calls == 1
            assert isinstance(response, ErrorResponse)
            assert response.error_msg == "final response"
            assert not proxy._results
            if trailing_raises:
                assert released_ids == [8, 9]
        finally:
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
            if proxy.dispatch_result_thread is not None and proxy.dispatch_result_thread.is_alive():
                proxy.dispatch_result_thread.stop()
                proxy.dispatch_result_thread.join(timeout=5)
            worker_lane.close()
            proxy.result_queue.close()

    asyncio.run(run())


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

    from tensorrt_llm.executor.mpi_session import _abandon_mpi_pool_threads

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
                assert vars(wedged)["_tstate_lock"] not in shutdown_locks
        finally:
            if prev is None:
                del _sys.modules["mpi4py.futures._lib"]
            else:
                _sys.modules["mpi4py.futures._lib"] = prev
    finally:
        release.set()
        wedged.join(timeout=5)


def test_abandon_mpi_pool_threads_tolerates_missing_pool():
    from tensorrt_llm.executor.mpi_session import _abandon_mpi_pool_threads

    _abandon_mpi_pool_threads(None)
    _abandon_mpi_pool_threads(object())  # no _pool attribute


def test_pool_session_reports_dead_manager_thread():
    from tensorrt_llm.executor.mpi_session import MpiPoolSession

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


@pytest.mark.parametrize("completed", [True, False])
def test_borrower_checks_its_own_batch_before_releasing_joins(completed):
    proxy = _bare_proxy()
    proxy._owns_mpi_session = False
    proxy.mpi_session = _Mock(spec=proxy_module.MpiCommSession)
    proxy.mpi_futures = [_Future(), _Future()]
    proxy.mpi_futures[0].set_result(None)
    if completed:
        proxy.mpi_futures[1].set_result(None)
    proxy._mark_engine_dead(RuntimeError("worker died"))
    assert proxy.mpi_session.release_exit_joins.call_count == int(not completed)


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
    from tensorrt_llm.executor.mpi_session import MpiPoolSession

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
    proxy._owns_mpi_session = owns_session
    proxy.worker_cls = object
    # The fixture only seeds startup. Do not run full teardown at GC.
    proxy.shutdown = Mock()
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
    proxy._worker_process_monitor = _Mock()
    proxy._worker_process_monitor.find_dead_worker.return_value = None

    status_queue = _Mock()
    if ready_status is None:
        status_queue.poll.return_value = False  # worker never signals ready
    else:
        status_queue.poll.return_value = True
        status_queue.get.return_value = ready_status
    proxy.worker_init_status_queue = status_queue
    return proxy


def _local_pool() -> mpi.MpiPoolSession:
    session = mpi.MpiPoolSession.__new__(mpi.MpiPoolSession)
    session.mpi_pool = Mock(_pool=None)
    session.mpi_pool.submit.side_effect = lambda *args: _Future()
    session.n_workers = 2
    session._wait_shutdown = False
    return session


def _started_borrower(session: object, *, owns: bool = False) -> GenerationExecutorProxy:
    proxy = _teardown_proxy(engine_dead=False)
    proxy._owns_mpi_session = owns
    proxy.mpi_session = session
    proxy._worker_process_monitor = Mock()
    proxy._worker_process_monitor.find_dead_worker.return_value = None
    proxy.worker_init_status_queue.get.return_value = (proxy.READY_SIGNAL, None)
    proxy.worker_cls = object
    proxy._start_executor_workers({})
    return proxy


def test_queued_ready_cannot_skip_owned_startup_abort() -> None:
    proxy = _proxy_awaiting_worker_init(
        True, ready_status=(GenerationExecutorProxy.READY_SIGNAL, None)
    )
    proxy.mpi_session.submit.return_value[0].set_exception(ValueError("before READY"))
    with pytest.raises(RuntimeError, match="before READY"):
        proxy._start_executor_workers({})
    called = [c[0] for c in proxy.mpi_session.mock_calls]
    assert called.index("shutdown_abort") < called.index("release_exit_joins")


def test_rank_exit_with_completed_tasks_retires_before_notification() -> None:
    session = _local_pool()
    pool = session.mpi_pool
    proxy = _started_borrower(SimpleNamespace(submit=session.submit))
    first, last = proxy.mpi_futures
    first.set_result(None)
    monitor = proxy._worker_process_monitor
    identity = WorkerProcessIdentity(1, 1234, 5678, "local", 1)
    monitor.find_dead_worker.side_effect = [identity]
    notified = []
    proxy._results[1] = SimpleNamespace(
        queue=SimpleNamespace(put=lambda error: notified.append((session._is_abandoned(), error)))
    )
    # The callback runs before the health poll. The monitor reports the exit only once.
    last.set_result(ValueError("body"))
    assert notified[0][0] and isinstance(notified[0][1].root_cause, ValueError)
    proxy.shutdown()
    monitor.close.assert_called_once_with()
    pool.shutdown.assert_not_called()
    session.shutdown()
    pool.shutdown.assert_called_once_with(wait=False)


def test_late_leader_exit_sweeps_response_shm_after_peer_failure(monkeypatch):
    from tensorrt_llm.contracts.engine.v1 import wire_codec

    session = _local_pool()
    proxy = _started_borrower(session)
    monitor = proxy._worker_process_monitor
    first = WorkerProcessIdentity(1, 1234, 5678, "local", 1)
    leader = WorkerProcessIdentity(0, 1233, 5678, "local", 1)
    monitor.find_dead_worker.return_value = first
    assert proxy._check_mpi_workers()
    for future in proxy.mpi_futures:
        future.set_exception(RuntimeError("worker died"))
    proxy._serve_engine_wire_mode = "strict"
    proxy._worker_response_shm_token = "response"
    monitor.find_dead_worker.side_effect = lambda rank=None: leader if rank == 0 else first
    sweep = Mock()
    monkeypatch.setattr(wire_codec, "sweep_shm_token", sweep)
    proxy.shutdown()
    assert proxy._worker_exit is first
    assert proxy._rank0_process_dead
    sweep.assert_called_once_with("response")
    monitor.close.assert_called_once_with()
    session.shutdown()


def test_rank_exit_survives_concurrent_monitor_close(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _local_pool()
    proxy = _started_borrower(session)
    for future in proxy.mpi_futures:
        future.set_result(None)
    monitor = proxy._worker_process_monitor
    monitor.find_dead_worker.side_effect = [WorkerProcessIdentity(1, 1234, 5678, "local", 1)]
    observed, resume = threading.Event(), threading.Event()
    record = proxy._set_fatal_error

    def pause_first_report(error: BaseException) -> None:
        if not observed.is_set():
            observed.set()
            assert resume.wait(5)
        record(error)

    monkeypatch.setattr(proxy, "_set_fatal_error", pause_first_report)
    with ThreadPoolExecutor(max_workers=1) as executor:
        checking = executor.submit(proxy._check_mpi_workers)
        try:
            assert observed.wait(5)
            proxy.shutdown()
            monitor.close.assert_called_once_with()
            assert session._is_abandoned()
        finally:
            resume.set()
        assert checking.result(timeout=5)
    session.shutdown()


def test_shutdown_drains_monitor_even_after_pre_shutdown_started() -> None:
    session = _local_pool()
    pool = session.mpi_pool
    proxy = _started_borrower(session)
    for future in proxy.mpi_futures:
        future.set_result(None)
    monitor = proxy._worker_process_monitor
    monitor.find_dead_worker.side_effect = [None, WorkerProcessIdentity(1, 1234, 5678, "local", 1)]
    monitor.close.side_effect = lambda: pool.shutdown.assert_not_called()
    proxy.shutdown()
    assert "rank 1" in str(proxy._fatal_error)
    session.shutdown()
    pool.shutdown.assert_called_once_with(wait=False)


@pytest.mark.parametrize("monitor_leader", [False, True])
def test_retirement_stops_wait_but_preserves_unread_input(
    monkeypatch: pytest.MonkeyPatch, monitor_leader: bool
) -> None:
    from tensorrt_llm.llmapi.engine_client import zmq_wire

    session = _local_pool()
    proxy = _started_borrower(session)
    proxy._serve_engine_wire_mode = "strict"
    key = proxy._wire_session_key = object()
    monitor = proxy._worker_process_monitor
    monitor.is_monitoring_rank.return_value = monitor_leader
    exited, closed = threading.Event(), threading.Event()

    def observed_exit(rank: int | None = None) -> WorkerProcessIdentity | None:
        if rank == 0:
            if not exited.is_set():
                return None
            return WorkerProcessIdentity(0, 1233, 5678, "local", 1)
        return WorkerProcessIdentity(1, 1234, 5678, "local", 1)

    if monitor_leader:
        monitor.find_dead_worker.side_effect = observed_exit
        monitor.close.side_effect = closed.set
    segment = object()
    monkeypatch.setitem(zmq_wire._PROXY_PENDING_SHM, (key, 0), {5: [segment]})
    cleanup = Mock()
    monkeypatch.setattr(zmq_wire, "unlink_untracked_shm", cleanup)
    session.release_exit_joins()
    wait = Mock(side_effect=AssertionError("retired session waited for workers"))
    monkeypatch.setattr(proxy_module.concurrent.futures, "wait", wait)
    try:
        proxy.shutdown()
        proxy.shutdown()
        assert proxy._engine_dead and not proxy._worker_confirmed_dead
        cleanup.assert_not_called()
        assert (key, 0) in zmq_wire._PROXY_PENDING_SHM
        first, last = proxy.mpi_futures
        first.set_result(None)
        cleanup.assert_not_called()
    finally:
        exited.set()
    if monitor_leader:
        assert closed.wait(5)
    else:
        last.set_result(None)
    cleanup.assert_called_once_with([segment])
    assert (key, 0) not in zmq_wire._PROXY_PENDING_SHM
    session.shutdown()


def test_consumed_remote_death_still_fails_startup() -> None:
    client = _bare_remote_client([mpi.RemoteWorkerDeath.from_exception(ValueError("remote died"))])
    assert client.check_worker_error() is not None
    assert client.check_worker_error() is None
    proxy = _proxy_awaiting_worker_init(False)
    proxy.mpi_session = client
    proxy.mpi_futures = []
    proxy._handle_background_error = Mock(side_effect=AssertionError("missed death"))
    with pytest.raises(RuntimeError, match="remote died"):
        proxy._wait_for_executor_workers_ready()


def test_pending_startup_observes_borrowed_pool_retirement() -> None:
    proxy = _proxy_awaiting_worker_init(False)
    session = _local_pool()
    proxy.mpi_session = session
    proxy.mpi_futures = [_Future()]
    proxy._handle_background_error = Mock(side_effect=AssertionError("missed retirement"))
    session.release_exit_joins()
    with pytest.raises(RuntimeError, match="retired"):
        proxy._wait_for_executor_workers_ready()
    session.shutdown()


def test_shutdown_checks_remote_death_after_dispatcher_stops() -> None:
    proxy = _teardown_proxy(engine_dead=False)
    proxy._owns_mpi_session = False
    client = proxy.mpi_session = _bare_remote_client([])

    def stop_dispatcher(*, drain: bool) -> bool:
        assert drain
        client.queue._messages.append(
            mpi.RemoteWorkerDeath.from_exception(ValueError("late death"))
        )
        assert client.check_worker_error() is not None
        return True

    proxy._stop_dispatch_thread = stop_dispatcher
    proxy.shutdown()
    assert "late death" in str(proxy._fatal_error)
    assert client._is_abandoned() and not proxy._worker_confirmed_dead


@pytest.mark.parametrize("factory", [False, True])
def test_borrowed_worker_error_survives_pickle_and_retry(
    monkeypatch: pytest.MonkeyPatch, factory: bool
) -> None:
    session = _local_pool()
    pool = session.mpi_pool
    wrapper = SimpleNamespace(submit=session.submit, shutdown=Mock(), abandon=Mock())
    proxy = _started_borrower(wrapper if factory else session, owns=factory)
    first, last = proxy.mpi_futures
    _, task, args, kwargs = pickle.loads(pickle.dumps(pool.submit.call_args.args))
    assert kwargs["_return_task_error"] is True
    worker = MagicMock()
    worker.block_subordinates.side_effect = ValueError("task body")
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 1)
    monkeypatch.setattr(worker_module, "mpi_comm", Mock())
    monkeypatch.setattr(worker_module, "set_mpi_session_cpp", Mock())
    kwargs.update(
        worker_queues=Mock(frontend_result_queue_addrs=None),
        worker_cls=Mock(return_value=worker),
        log_level="error",
    )
    error = pickle.loads(pickle.dumps(task(*args, **kwargs)))
    assert isinstance(error, ValueError)
    worker.__exit__.assert_called_once()
    first.set_result(None)
    if factory:
        # Poll once while the other rank is still returning.
        assert proxy._check_mpi_futures()
        assert not session._is_abandoned()
    last.set_result(error)
    assert proxy._error_queue.get_nowait() is error
    if not factory:
        assert proxy._check_mpi_futures()
        assert proxy._fatal_error is error
    proxy.shutdown()
    assert wrapper.shutdown.call_count == int(factory)
    wrapper.abandon.assert_not_called()
    assert not session._is_abandoned()
    retry = session.submit(abs, -2)
    for future in retry:
        future.set_result(2)
    session.shutdown()
    pool.shutdown.assert_called_once_with(wait=True)


def test_only_borrowed_task_body_errors_can_return(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = MagicMock()
    worker.block_subordinates.side_effect = ValueError("task body")
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 1)
    monkeypatch.setattr(worker_module, "mpi_comm", Mock())
    monkeypatch.setattr(worker_module, "set_mpi_session_cpp", Mock())
    queues = Mock(frontend_result_queue_addrs=None)
    factory = Mock(return_value=worker)
    with pytest.raises(ValueError, match="task body"):
        worker_module.worker_main(queues, "error", worker_cls=factory)
    worker.block_subordinates.side_effect = mpi.MPI.Exception(mpi.MPI.ERR_OTHER)
    with pytest.raises(mpi.MPI.Exception):
        worker_module.worker_main(queues, "error", worker_cls=factory, _return_task_error=True)
    worker.block_subordinates.side_effect = ValueError("task body")
    worker.__exit__.side_effect = RuntimeError("cleanup failed")
    with pytest.raises(RuntimeError, match="cleanup failed"):
        worker_module.worker_main(queues, "error", worker_cls=factory, _return_task_error=True)
    worker.__enter__.side_effect = ValueError("setup failed")
    with pytest.raises(ValueError, match="setup failed"):
        worker_module.worker_main(queues, "error", worker_cls=factory, _return_task_error=True)


def test_borrowed_leader_requires_successful_shutdown_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    queues = Mock(frontend_result_queue_addrs=None, resource_governor_queue_addr=None)
    worker = MagicMock(await_response_thread=None)
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 0)
    monkeypatch.setattr(worker_module.logger, "set_level", Mock())
    monkeypatch.setattr(worker_module, "mpi_comm", Mock())
    monkeypatch.setattr(worker_module, "set_mpi_session_cpp", Mock())
    monkeypatch.setattr(worker_module, "get_zmq_wire_mode", lambda: "strict")
    monkeypatch.setattr(worker_module, "IpcQueue", Mock())
    monkeypatch.setattr(worker_module, "FusedIpcQueue", Mock())
    monkeypatch.setattr(worker_module, "_incoming_requests", lambda *args: [object()])
    monkeypatch.setattr(worker_bridge, "init_worker_response_shm_token", lambda: None)
    monkeypatch.setattr(worker_bridge, "reset_worker_wire_state", Mock())
    send = Mock(side_effect=[True, False])
    monkeypatch.setattr(worker_bridge, "send_shutdown_sentinel", send)
    factory = Mock(return_value=worker)
    error = worker_module.worker_main(queues, "error", worker_cls=factory, _return_task_error=True)
    assert isinstance(error, ValueError) and "Unknown request" in str(error)
    with pytest.raises(RuntimeError, match="Failed to deliver.*sentinel"):
        worker_module.worker_main(queues, "error", worker_cls=factory, _return_task_error=True)


@pytest.mark.parametrize("cancelled", [False, True])
def test_failed_delivery_retires_even_with_stale_return_marker(cancelled: bool) -> None:
    session = _local_pool()
    proxy = _started_borrower(session)
    first, last = proxy.mpi_futures
    first.set_result(None)
    if cancelled:
        assert last.cancel()
    else:
        error = ValueError("unpickle failed")
        vars(error)["_mpi_rank_returned"] = True
        last.set_exception(error)
    assert proxy._engine_dead and session._is_abandoned()
    proxy.shutdown()
    session.shutdown()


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


def test_finish_pending_requests_isolates_per_result_queue_error() -> None:
    """A failing queue.put on one result must not block notifying remaining waiters."""
    proxy = _bare_proxy()
    bad_result = _FakeResult()
    bad_result.queue = _Mock()
    bad_result.queue.put.side_effect = RuntimeError("broken queue")
    good_result = _FakeResult()
    proxy._results = {1: bad_result, 2: good_result}

    proxy._finish_pending_requests()

    assert proxy._results == {}
    assert good_result.queue.get_nowait().client_id == 2
    assert good_result.queue.empty()


@pytest.mark.parametrize(
    "bad_timeout",
    [float("nan"), float("inf"), float("-inf"), -0.1, True, 2147483.648, 1e308, 10**400],
)
def test_ipc_queue_rejects_non_finite_or_negative_recv_timeout_before_socket_creation(
    monkeypatch, bad_timeout
) -> None:
    """Invalid recv_timeout must fail fast before creating a ZMQ context or socket."""
    import zmq

    from tensorrt_llm.executor.ipc import IpcQueue

    ctx_called = False

    def fail_context(*args, **kwargs):
        nonlocal ctx_called
        ctx_called = True
        raise AssertionError("zmq.Context should not be created on invalid recv_timeout")

    monkeypatch.setattr(zmq, "Context", fail_context)
    with pytest.raises(ValueError, match="recv_timeout"):
        IpcQueue(is_server=True, recv_timeout=bad_timeout)
    assert not ctx_called
