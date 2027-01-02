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
import queue as _queue
import threading
import threading as _threading
import time as _time
from concurrent.futures import Future as _Future
from unittest.mock import Mock
from unittest.mock import Mock as _Mock

import pytest
from test_common._session_utils import require_pidfd_signal_support as _require_pidfd_signal_support

from tensorrt_llm._startup_errors import (
    StartupErrorInfo,
    classify_startup_error,
    is_worker_startup_error,
    log_startup_error,
    wrap_worker_startup_error,
)
from tensorrt_llm.executor import EngineDeadError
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

    def close(self):
        pass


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


def test_mark_engine_dead_releases_external_sessions_too():
    """Ownership must not gate the exit-join release.

    An externally owned session is borrowed by the proxy; the release is
    non-destructive bookkeeping and must still happen.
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
    # The loop sets workers_started, so the __del__ -> shutdown() path at GC
    # time is live: keep it out of pre_shutdown(), whose attributes (the
    # worker-process monitor teardown, the request queue) this fixture does
    # not seed.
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


@pytest.fixture
def _fake_mpi_pool_factory(monkeypatch):
    """Build controllable MPIPoolExecutor fakes for real MpiPoolSession tests."""
    from tensorrt_llm.executor import mpi_session as mpi_session_module
    from tensorrt_llm.llmapi.engine_client import executor as executor_module

    monkeypatch.setattr(executor_module, "external_mpi_comm_available", lambda _: False)
    monkeypatch.setattr(executor_module, "need_spawn_mpi_workers", lambda _: True)

    def _install(
        *,
        identities=(),
        raw_identities=(),
        block_disconnect: _threading.Event | None = None,
        worker_error: BaseException | None = None,
        worker_futures=(),
        submit_error: BaseException | None = None,
        on_worker_submit=None,
        manager_alive=None,
    ):
        created_pools = []

        class _FakeMpiPool:
            def __init__(self, **kwargs: object) -> None:
                self._raw_idx = 0
                self._id_idx = 0
                self._worker_idx = 0
                self._shutdown = False
                self.shutdown_called = False
                if manager_alive is not None:
                    self._pool = _Mock()
                    self._pool.thread = _Mock()
                    self._pool.thread.is_alive.side_effect = manager_alive
                created_pools.append(self)

            def submit(self, fn, task, *args, **kwargs):
                task_name = getattr(task, "__name__", "")
                if task_name == "_worker_identity":
                    fut = _Future()
                    fut.set_result(raw_identities[self._raw_idx])
                    self._raw_idx += 1
                    return fut
                if task_name == "_worker_process_identity":
                    entry = identities[self._id_idx]
                    self._id_idx += 1
                    if isinstance(entry, _Future):
                        return entry
                    fut = _Future()
                    fut.set_result(entry)
                    return fut
                if on_worker_submit is not None and self._worker_idx == 0:
                    on_worker_submit()
                if submit_error is not None:
                    raise submit_error
                if self._worker_idx < len(worker_futures):
                    fut = worker_futures[self._worker_idx]
                else:
                    fut = _Future()
                    if self._worker_idx == 0 and worker_error is not None:
                        fut.set_exception(worker_error)
                self._worker_idx += 1
                return fut

            def shutdown(self, wait: bool = True) -> None:
                self._shutdown = True
                self.shutdown_called = True
                if wait and block_disconnect is not None:
                    block_disconnect.wait(timeout=5.0)

        monkeypatch.setattr(mpi_session_module, "MPIPoolExecutor", _FakeMpiPool)
        return created_pools

    return _install


@pytest.mark.parametrize("block_stage", ["mpi_disconnect", "wait_workers_exit"])
def test_pool_session_shutdown_abort_reaps_local_worker_through_real_shutdown(
    monkeypatch, _fake_mpi_pool_factory, block_stage: str
) -> None:
    """MpiPoolSession.shutdown_abort must SIGKILL a verified local worker in both teardown phases."""
    _require_pidfd_signal_support()
    import signal
    import subprocess
    import sys

    from tensorrt_llm.executor.mpi_session import MpiPoolSession, _process_start_time
    from tensorrt_llm.executor.worker_process_monitor import capture_worker_process_identity
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor

    local_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    abort_done = _threading.Event()
    session = None
    try:
        local_id = capture_worker_process_identity(rank=0, pid=local_proc.pid)
        raw_identities = [(local_proc.pid, _process_start_time(local_proc.pid))]
        _fake_mpi_pool_factory(
            identities=[local_id],
            raw_identities=raw_identities,
            block_disconnect=abort_done if block_stage == "mpi_disconnect" else None,
            worker_error=RuntimeError("early rank 0 failure"),
        )

        session = MpiPoolSession(
            n_workers=1,
            wait_shutdown=(block_stage == "wait_workers_exit"),
        )
        session.comm = _Mock()
        local_dead_at_abort: list[bool] = []

        def _record_abort(code: int) -> None:
            try:
                local_proc.wait(timeout=2.0)
                local_dead_at_abort.append(local_proc.returncode == -signal.SIGKILL)
            except subprocess.TimeoutExpired:
                local_dead_at_abort.append(False)
            finally:
                abort_done.set()

        session.comm.Abort.side_effect = _record_abort
        orig_shutdown_abort = session.shutdown_abort
        monkeypatch.setattr(
            session,
            "shutdown_abort",
            lambda grace=60, reason=None: orig_shutdown_abort(grace=0.05, reason=reason),
        )

        with pytest.raises(RuntimeError, match="early rank 0 failure"):
            GenerationExecutor.create(
                model_world_size=1,
                world_size=1,
                mpi_session=session,
                owns_mpi_session=True,
                is_llm_executor=True,
            )

        assert local_dead_at_abort == [True]
        session.comm.Abort.assert_called_once_with(1)
    finally:
        abort_done.set()
        if session is not None:
            session.mpi_pool = None
        if local_proc.poll() is None:
            local_proc.kill()
            local_proc.wait(timeout=5)


def test_pool_session_abort_reaps_late_worker_identities(
    monkeypatch, _fake_mpi_pool_factory
) -> None:
    """Identity futures completing after worker_main submission must still be reaped on abort."""
    _require_pidfd_signal_support()
    import signal
    import subprocess
    import sys

    from tensorrt_llm.executor import mpi_session as mpi_session_module
    from tensorrt_llm.executor.mpi_session import MpiPoolSession
    from tensorrt_llm.executor.worker_process_monitor import capture_worker_process_identity
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor

    procs = [
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) for _ in range(2)
    ]
    abort_done = _threading.Event()
    session = None
    try:
        pending_identities = [_Future(), _Future()]
        captured = [
            capture_worker_process_identity(rank=idx, pid=proc.pid)
            for idx, proc in enumerate(procs)
        ]

        def _resolve_late_identities() -> None:
            for fut, identity in zip(pending_identities, captured):
                if not fut.done():
                    fut.set_result(identity)

        monkeypatch.setattr(mpi_session_module, "_identity_barrier_timeout", lambda: 0.05)
        _fake_mpi_pool_factory(
            identities=pending_identities,
            block_disconnect=abort_done,
            worker_error=RuntimeError("late init failure"),
            on_worker_submit=_resolve_late_identities,
        )

        session = MpiPoolSession(n_workers=len(procs))
        session.comm = _Mock()
        dead_at_abort: list[bool] = []

        def _record_abort(code: int) -> None:
            try:
                for proc in procs:
                    try:
                        proc.wait(timeout=2.0)
                        dead_at_abort.append(proc.returncode == -signal.SIGKILL)
                    except subprocess.TimeoutExpired:
                        dead_at_abort.append(False)
            finally:
                abort_done.set()

        session.comm.Abort.side_effect = _record_abort
        orig_shutdown_abort = session.shutdown_abort
        monkeypatch.setattr(
            session,
            "shutdown_abort",
            lambda grace=60, reason=None: orig_shutdown_abort(grace=0.05, reason=reason),
        )

        with pytest.raises(RuntimeError, match="late init failure"):
            GenerationExecutor.create(
                model_world_size=len(procs),
                world_size=1,
                mpi_session=session,
                owns_mpi_session=True,
                is_llm_executor=True,
            )

        assert dead_at_abort == [True, True]
        session.comm.Abort.assert_called_once_with(1)
    finally:
        abort_done.set()
        if session is not None:
            session.mpi_pool = None
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


@pytest.mark.parametrize(
    "skip_reason",
    [
        "remote_host",
        "other_pid_ns",
        "recycled_pid",
        "missing_start_time",
        "unreadable_stat",
        "unknown_namespaces",
        "no_pidfd",
    ],
)
def test_pool_session_abort_skips_unverified_and_non_local_identities(
    monkeypatch, _fake_mpi_pool_factory, skip_reason: str
) -> None:
    """Control: MpiPoolSession.abort must never signal non-local, unverified, or non-pidfd workers."""
    import os
    import signal
    import subprocess
    import sys

    from tensorrt_llm.executor import worker_process_monitor as monitor_module
    from tensorrt_llm.executor.mpi_session import MpiPoolSession
    from tensorrt_llm.executor.worker_process_monitor import (
        WorkerProcessMonitor,
        capture_worker_process_identity,
    )
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    abort_done = _threading.Event()
    try:
        identity = capture_worker_process_identity(rank=0, pid=proc.pid)
        if skip_reason == "remote_host":
            identity = identity._replace(hostname="remote-node-not-local")
        elif skip_reason == "other_pid_ns":
            assert identity.pid_namespace is not None
            identity = identity._replace(pid_namespace=identity.pid_namespace + 1)
        elif skip_reason == "recycled_pid":
            assert identity.start_time is not None
            identity = identity._replace(start_time=identity.start_time + 99999)
        elif skip_reason == "missing_start_time":
            identity = identity._replace(start_time=None)
        elif skip_reason == "unreadable_stat":
            monkeypatch.setattr(
                monitor_module,
                "_read_process_state",
                lambda pid: (_ for _ in ()).throw(OSError("proc unavailable")),
            )
        elif skip_reason == "unknown_namespaces":
            monkeypatch.setattr(monitor_module, "_read_pid_namespace", lambda pid: None)
            identity = identity._replace(pid_namespace=None)

        if skip_reason in ("missing_start_time", "unreadable_stat", "unknown_namespaces"):
            monitor = WorkerProcessMonitor()
            try:
                monitor.register([identity])
                assert monitor.find_dead_worker() is None
            finally:
                monitor.close()

        _fake_mpi_pool_factory(
            identities=[identity],
            block_disconnect=abort_done,
            worker_error=RuntimeError("early rank 0 failure"),
        )

        mock_comm = _Mock()
        mock_comm.Abort.side_effect = lambda code: abort_done.set()
        monkeypatch.setenv("TRTLLM_TEST_REUSE_SESSION", "0")
        monkeypatch.setattr(proxy_module, "MpiPoolSession", MpiPoolSession)
        monkeypatch.setattr(MpiPoolSession, "get_comm", lambda self: mock_comm)
        orig_shutdown_abort = MpiPoolSession.shutdown_abort
        monkeypatch.setattr(
            MpiPoolSession,
            "shutdown_abort",
            lambda self, grace=60, reason=None: orig_shutdown_abort(
                self, grace=0.05, reason=reason
            ),
        )

        signaled: list[tuple[int, int]] = []
        kill_calls: list[tuple[int, int]] = []
        monkeypatch.setattr(
            signal,
            "pidfd_send_signal",
            lambda fd, sig: signaled.append((fd, sig)),
            raising=False,
        )
        with monkeypatch.context() as signal_ctx:
            signal_ctx.setattr(os, "kill", lambda pid, sig: kill_calls.append((pid, sig)))
            if skip_reason == "no_pidfd":
                signal_ctx.setattr(os, "pidfd_open", None, raising=False)
            with pytest.raises(RuntimeError, match="early rank 0 failure"):
                GenerationExecutor.create(
                    model_world_size=1,
                    world_size=1,
                    mpi_session=None,
                    is_llm_executor=True,
                )

        mock_comm.Abort.assert_called_once_with(1)
        assert signaled == []
        assert kill_calls == []
        assert proc.poll() is None
    finally:
        abort_done.set()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.parametrize("mode", ["owned_graceful", "owned_blocked_abort", "borrowed"])
def test_failed_worker_submit_cleans_up_owned_session_without_touching_borrowed(
    monkeypatch, _fake_mpi_pool_factory, mode: str
) -> None:
    """Synchronous submit failure must tear down owned sessions without touching borrowed ones."""
    import os
    import subprocess
    import sys

    from tensorrt_llm.executor.mpi_session import MpiPoolSession
    from tensorrt_llm.executor.worker_process_monitor import capture_worker_process_identity
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor

    owns_session = mode != "borrowed"
    block_abort = mode == "owned_blocked_abort"
    if block_abort:
        _require_pidfd_signal_support()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    abort_done = _threading.Event()
    session = None
    try:
        identity = capture_worker_process_identity(rank=0, pid=proc.pid)
        opened_fds: list[int] = []
        closed_fds: list[int] = []
        real_pidfd_open = getattr(os, "pidfd_open", None)
        real_close = os.close

        if real_pidfd_open is not None:

            def _track_open(pid: int) -> int:
                fd = real_pidfd_open(pid)
                opened_fds.append(fd)
                return fd

            def _track_close(fd: int) -> None:
                if fd in opened_fds:
                    closed_fds.append(fd)
                real_close(fd)

            monkeypatch.setattr(os, "pidfd_open", _track_open)
            monkeypatch.setattr(os, "close", _track_close)

        pools = _fake_mpi_pool_factory(
            identities=[identity],
            block_disconnect=abort_done if block_abort else None,
            submit_error=RuntimeError("worker submit exploded"),
        )
        session = MpiPoolSession(n_workers=1)
        pool = pools[0]
        if block_abort:
            session.comm = _Mock()
            session.comm.Abort.side_effect = lambda code: abort_done.set()
            orig_shutdown_abort = session.shutdown_abort
            monkeypatch.setattr(
                session,
                "shutdown_abort",
                lambda grace=60, reason=None: orig_shutdown_abort(grace=0.05, reason=reason),
            )

        with pytest.raises(RuntimeError, match="worker submit exploded"):
            GenerationExecutor.create(
                model_world_size=1,
                world_size=1,
                mpi_session=session,
                owns_mpi_session=owns_session,
                is_llm_executor=True,
            )

        if block_abort:
            assert len(opened_fds) >= 1
            session.comm.Abort.assert_called_once_with(1)
        assert set(opened_fds) == set(closed_fds)
        if owns_session:
            assert pool.shutdown_called is True
            assert session.mpi_pool is None
        else:
            assert pool.shutdown_called is False
            assert session.mpi_pool is pool
            assert not getattr(session, "_pool_dead", False)
    finally:
        abort_done.set()
        if session is not None:
            session.mpi_pool = None
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_init_detects_dead_manager_fast_with_pending_identity_futures(
    monkeypatch, _fake_mpi_pool_factory
) -> None:
    """Dead MPI manager thread must fail init fast and tear down the owned session."""
    import concurrent.futures

    from tensorrt_llm.executor import mpi_session as mpi_session_module
    from tensorrt_llm.executor.mpi_session import MpiPoolSession
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor

    class _TrackingFuture(_Future):
        def __init__(self) -> None:
            super().__init__()
            self.wait_calls: list[str] = []

        def result(self, timeout=None):
            self.wait_calls.append("result")
            raise AssertionError("Unexpected result() wait on pending identity future")

        def exception(self, timeout=None):
            self.wait_calls.append("exception")
            raise AssertionError("Unexpected exception() wait on pending identity future")

    monkeypatch.setattr(mpi_session_module, "_identity_barrier_timeout", lambda: 5.0)
    pending_identity = _TrackingFuture()
    orig_wait = concurrent.futures.wait

    def _guarded_wait(fs, *args, **kwargs):
        futures_list = list(fs)
        if pending_identity in futures_list:
            pending_identity.wait_calls.append("wait")
            raise AssertionError("Unexpected batch wait on pending identity future")
        return orig_wait(futures_list, *args, **kwargs)

    monkeypatch.setattr(concurrent.futures, "wait", _guarded_wait)
    monkeypatch.setattr(mpi_session_module, "futures_wait", _guarded_wait)
    pools = _fake_mpi_pool_factory(
        identities=[pending_identity],
        manager_alive=lambda: False,
    )
    session = MpiPoolSession(n_workers=1)
    pool = pools[0]
    try:
        with pytest.raises(RuntimeError, match="manager thread died"):
            GenerationExecutor.create(
                model_world_size=1,
                world_size=1,
                mpi_session=session,
                owns_mpi_session=True,
                is_llm_executor=True,
            )
        assert not pending_identity.done()
        assert pending_identity.wait_calls == []
        assert pool.shutdown_called is True
        assert session.mpi_pool is None
    finally:
        session.mpi_pool = None


def test_failed_identity_future_does_not_mark_live_engine_dead(
    monkeypatch, _fake_mpi_pool_factory
) -> None:
    """Failed early capture must not mark engine dead and abort must reuse proxy pidfds."""
    _require_pidfd_signal_support()
    import errno
    import os
    import signal
    import subprocess
    import sys

    from tensorrt_llm.executor.mpi_session import MpiPoolSession
    from tensorrt_llm.executor.worker_process_monitor import capture_worker_process_identity
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor

    procs = [
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) for _ in range(2)
    ]
    abort_done = _threading.Event()
    session = None
    try:
        captured = [
            capture_worker_process_identity(rank=idx, pid=proc.pid)
            for idx, proc in enumerate(procs)
        ]
        failed_identities = [_Future(), _Future()]
        for fut in failed_identities:
            fut.set_exception(OSError("identity lookup failed"))
        worker_futures = [_Future(), _Future()]
        _fake_mpi_pool_factory(
            identities=failed_identities,
            worker_futures=worker_futures,
            block_disconnect=abort_done,
            manager_alive=lambda: True,
        )
        session = MpiPoolSession(n_workers=len(procs))
        session.comm = _Mock()
        dead_at_abort: list[bool] = []

        def _record_abort(code: int) -> None:
            try:
                for proc in procs:
                    try:
                        proc.wait(timeout=2.0)
                        dead_at_abort.append(proc.returncode == -signal.SIGKILL)
                    except subprocess.TimeoutExpired:
                        dead_at_abort.append(False)
            finally:
                abort_done.set()

        session.comm.Abort.side_effect = _record_abort
        orig_shutdown_abort = session.shutdown_abort
        monkeypatch.setattr(
            session,
            "shutdown_abort",
            lambda grace=60, reason=None: orig_shutdown_abort(grace=0.05, reason=reason),
        )

        fake_status_queue = _FakeWorkerInitStatusQueue([])
        orig_setup_queues = GenerationExecutorProxy._setup_queues

        def _setup_queues_with_fake_status(self):
            queues = orig_setup_queues(self)
            self.worker_init_status_queue.close()
            self.worker_init_status_queue = fake_status_queue
            return queues

        monkeypatch.setattr(
            GenerationExecutorProxy, "_setup_queues", _setup_queues_with_fake_status
        )

        check_results: list[BaseException | None] = []
        orig_check = session.check_worker_error

        def _spy_check():
            err = orig_check()
            check_results.append(err)
            if err is None:
                if not fake_status_queue.acks:
                    fake_status_queue._messages.append(
                        (GenerationExecutorProxy.WORKER_PROCESS_IDENTITIES_SIGNAL, None, captured)
                    )
                elif not worker_futures[0].done():
                    monkeypatch.setattr(
                        os,
                        "pidfd_open",
                        lambda pid: (_ for _ in ()).throw(
                            OSError(errno.EMFILE, "Too many open files")
                        ),
                    )
                    worker_futures[0].set_exception(RuntimeError("real model error"))
            return err

        monkeypatch.setattr(session, "check_worker_error", _spy_check)

        with pytest.raises(RuntimeError, match="real model error"):
            GenerationExecutor.create(
                model_world_size=len(procs),
                world_size=1,
                mpi_session=session,
                owns_mpi_session=True,
                is_llm_executor=True,
            )
        assert check_results == [None, None]
        assert fake_status_queue.acks == ["ACK"]
        assert dead_at_abort == [True, True]
        session.comm.Abort.assert_called_once_with(1)
    finally:
        abort_done.set()
        if session is not None:
            session.mpi_pool = None
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


def test_pool_session_abort_still_calls_mpi_abort_when_local_reaping_raises(
    monkeypatch, _fake_mpi_pool_factory
) -> None:
    """Control: local monitor failure during abort() must never suppress MPI_Abort(1)."""
    import subprocess
    import sys

    from tensorrt_llm.executor import worker_process_monitor as monitor_module
    from tensorrt_llm.executor.mpi_session import MpiPoolSession
    from tensorrt_llm.executor.worker_process_monitor import capture_worker_process_identity
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    abort_done = _threading.Event()
    try:
        identity = capture_worker_process_identity(rank=0, pid=proc.pid)

        def _break_hostname_before_abort() -> None:
            monkeypatch.setattr(
                monitor_module.socket,
                "gethostname",
                lambda: (_ for _ in ()).throw(OSError("hostname lookup failed")),
            )

        _fake_mpi_pool_factory(
            identities=[identity],
            block_disconnect=abort_done,
            worker_error=RuntimeError("early rank 0 failure"),
            on_worker_submit=_break_hostname_before_abort,
        )
        mock_comm = _Mock()
        mock_comm.Abort.side_effect = lambda code: abort_done.set()
        monkeypatch.setenv("TRTLLM_TEST_REUSE_SESSION", "0")
        monkeypatch.setattr(proxy_module, "MpiPoolSession", MpiPoolSession)
        monkeypatch.setattr(MpiPoolSession, "get_comm", lambda self: mock_comm)
        orig_shutdown_abort = MpiPoolSession.shutdown_abort
        monkeypatch.setattr(
            MpiPoolSession,
            "shutdown_abort",
            lambda self, grace=60, reason=None: orig_shutdown_abort(
                self, grace=0.05, reason=reason
            ),
        )

        with pytest.raises(RuntimeError, match="early rank 0 failure"):
            GenerationExecutor.create(
                model_world_size=1,
                world_size=1,
                mpi_session=None,
                is_llm_executor=True,
            )

        mock_comm.Abort.assert_called_once_with(1)
    finally:
        abort_done.set()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


class _DisarmWaitFutureProxy:
    """Wait on a real Future's completion event with a protective timeout instead of a short grace clock."""

    def __init__(
        self,
        real_future: _Future,
        *,
        force_timeout_after: _threading.Event | None = None,
        safety_timeout: float = 5.0,
    ) -> None:
        self._real_future = real_future
        self._force_timeout_after = force_timeout_after
        self._safety_timeout = safety_timeout
        self._disarmed = _threading.Event()
        real_future.add_done_callback(lambda _: self._disarmed.set())

    def done(self) -> bool:
        return self._real_future.done()

    def __getattr__(self, name: str):
        return getattr(self._real_future, name)

    def result(self, timeout=None):
        if self._force_timeout_after is not None:
            assert self._force_timeout_after.wait(timeout=self._safety_timeout)
            raise TimeoutError("forced watchdog expiry")
        assert self._disarmed.wait(timeout=self._safety_timeout), (
            "shutdown_abort() watchdog was not disarmed before protective timeout"
        )
        return self._real_future.result(timeout=0)


def _observe_session_watchdogs(
    monkeypatch,
    mpi_session_module,
    session,
    *,
    on_first_start=None,
) -> list[tuple[threading.Thread, _Future]]:
    """Observe watchdog threads created inside mpi_session without patching stdlib threading.Thread."""
    captured: list[tuple[threading.Thread, _Future]] = []
    real_threading_mod = mpi_session_module.threading
    real_thread_cls = real_threading_mod.Thread
    first_start_pending = [True]

    class _ObservedThread(real_thread_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            thread_args = kwargs.get("args", ())
            self._is_target_watchdog = (
                kwargs.get("name") == "MpiSessionTimeoutKiller"
                and kwargs.get("target") == session._abort_on_timeout
                and bool(thread_args)
            )
            if self._is_target_watchdog:
                captured.append((self, thread_args[0]))

        def start(self):
            if self._is_target_watchdog and first_start_pending[0] and on_first_start is not None:
                first_start_pending[0] = False
                return on_first_start(self, super().start)
            return super().start()

    class _ScopedThreadingProxy:
        Thread = _ObservedThread

        def __getattr__(self, name: str):
            return getattr(real_threading_mod, name)

    monkeypatch.setattr(mpi_session_module, "threading", _ScopedThreadingProxy())
    return captured


@pytest.mark.parametrize(
    "failure_point",
    ["shutdown_raises", "start_interrupted", "start_never_launched"],
)
def test_shutdown_abort_disarms_watchdog_when_shutdown_raises(
    monkeypatch, _fake_mpi_pool_factory, failure_point: str
) -> None:
    """shutdown() errors or Thread.start() failures must disarm the watchdog and preserve retry handles."""
    from tensorrt_llm.executor import mpi_session as mpi_session_module
    from tensorrt_llm.executor.mpi_session import MpiPoolSession

    retry_abort_done = _threading.Event()
    pools = _fake_mpi_pool_factory(identities=[], block_disconnect=retry_abort_done)
    session = MpiPoolSession(n_workers=1)
    mock_comm = _Mock()
    session.comm = mock_comm
    monitor = _Mock()
    monitor.terminate_workers.return_value = 1
    monitor.signalable_process_keys.return_value = set()
    session.attach_worker_process_monitor(monitor)

    orig_abort_on_timeout = session._abort_on_timeout
    cancellation_phase = [True]

    def _controlled_abort_on_timeout(fut, timeout, reason=None):
        wrapped = _DisarmWaitFutureProxy(fut) if cancellation_phase[0] else fut
        return orig_abort_on_timeout(wrapped, timeout, reason=reason)

    monkeypatch.setattr(session, "_abort_on_timeout", _controlled_abort_on_timeout)

    def _on_first_start(_thread, real_start):
        if failure_point == "start_never_launched":
            raise RuntimeError("can't start new thread")
        real_start()
        if failure_point == "start_interrupted":
            raise KeyboardInterrupt("interrupted during Thread.start()")

    captured = _observe_session_watchdogs(
        monkeypatch,
        mpi_session_module,
        session,
        on_first_start=_on_first_start,
    )
    pool_shutdown_calls = 0
    if failure_point == "shutdown_raises":
        orig_pool_shutdown = pools[0].shutdown

        def _failing_pool_shutdown(wait=True):
            nonlocal pool_shutdown_calls
            pool_shutdown_calls += 1
            if wait:
                raise RuntimeError("pool shutdown failed")
            return orig_pool_shutdown(wait=False)

        monkeypatch.setattr(pools[0], "shutdown", _failing_pool_shutdown)

    expected_exc = KeyboardInterrupt if failure_point == "start_interrupted" else RuntimeError
    expected_match = (
        "can't start new thread"
        if failure_point == "start_never_launched"
        else (
            "interrupted during Thread.start"
            if failure_point == "start_interrupted"
            else "pool shutdown failed"
        )
    )
    try:
        with pytest.raises(expected_exc, match=expected_match):
            session.shutdown_abort(grace=0.05)

        assert len(captured) == 1
        watchdog, completion_future = captured[0]
        if failure_point != "start_never_launched":
            assert completion_future.done()
        assert not watchdog.is_alive()
        mock_comm.Abort.assert_not_called()
        monitor.terminate_workers.assert_not_called()

        if failure_point == "shutdown_raises":
            # After an executor teardown error, a subsequent shutdown_abort()
            # re-raises the cached error without re-invoking pool.shutdown() and
            # still disarms its watchdog without aborting or retaining the abort
            # action on the completion future held in the cached traceback.
            assert getattr(completion_future, "_abort_action", None) is None
            assert pool_shutdown_calls == 1
            with pytest.raises(RuntimeError, match="pool shutdown failed"):
                session.shutdown_abort(grace=0.05)
            assert pool_shutdown_calls == 1
            assert len(captured) == 2
            watchdog2, completion_future2 = captured[1]
            assert completion_future2.done()
            assert getattr(completion_future2, "_abort_action", None) is None
            assert not watchdog2.is_alive()
            mock_comm.Abort.assert_not_called()
            monitor.terminate_workers.assert_not_called()
        else:
            # A subsequent timed-out retry after a Thread.start() interruption
            # must still attempt local worker termination.
            cancellation_phase[0] = False
            mock_comm.Abort.side_effect = lambda code: retry_abort_done.set()
            session.shutdown_abort(grace=0.02)
            monitor.terminate_workers.assert_called_once_with()
            mock_comm.Abort.assert_called_once_with(1)
            assert session._worker_process_monitor is None
    finally:
        retry_abort_done.set()
        for watchdog, completion_future in captured:
            if not completion_future.done():
                completion_future.set_result(None)
            try:
                watchdog.join(timeout=2.0)
            except RuntimeError:
                pass
        session.mpi_pool = None
        pools[0].shutdown(wait=False)


def test_interrupted_shutdown_abort_releases_detached_pool_manager_exit_join(
    monkeypatch,
) -> None:
    """Ctrl-C after mpi4py clears _pool must still deregister the stuck manager thread."""
    import sys
    import types

    from tensorrt_llm.executor import mpi_session as mpi_session_module
    from tensorrt_llm.executor.mpi_session import MpiPoolSession

    manager_release = _threading.Event()
    manager_thread = _threading.Thread(target=manager_release.wait, name="FakeMpiPoolManager")
    manager_thread.start()

    fake_core_mod = types.SimpleNamespace(THREADS_QUEUES={manager_thread: object()})
    monkeypatch.setitem(sys.modules, "mpi4py.futures._core", fake_core_mod)

    main_thread = _threading.current_thread()
    concurrent_started = _threading.Event()
    concurrent_finished = _threading.Event()

    def _concurrent_blocking_shutdown() -> None:
        concurrent_started.set()
        try:
            session.shutdown(wait=True)
        except KeyboardInterrupt:
            pass
        finally:
            concurrent_finished.set()

    concurrent_thread = _threading.Thread(
        target=_concurrent_blocking_shutdown,
        name="ConcurrentBlockingShutdown",
    )

    class _DetachingPool:
        def __init__(self, thread, *, on_shutdown=None, on_pool_read=None) -> None:
            self._pool_state = types.SimpleNamespace(thread=thread)
            self._shutdown = False
            self._on_shutdown = on_shutdown
            self._on_pool_read = on_pool_read

        @property
        def _pool(self):
            if self._on_pool_read is not None:
                self._on_pool_read()
            return self._pool_state

        @_pool.setter
        def _pool(self, value) -> None:
            self._pool_state = value

        def submit(self, fn, *args, **kwargs):
            fut = _Future()
            fut.set_result(None)
            return fut

        def shutdown(self, wait: bool = True) -> None:
            self._shutdown = True
            if self._on_shutdown is not None:
                self._on_shutdown(self, wait)

    def _on_primary_shutdown(pool_inst: _DetachingPool, wait: bool) -> None:
        # Start a concurrent blocking shutdown(wait=True) while _pool is still
        # attached, then detach _pool and interrupt the primary join.
        concurrent_thread.start()
        assert concurrent_started.wait(timeout=5.0)
        pool_inst._pool = None
        raise KeyboardInterrupt("Ctrl-C during blocked pool join")

    monkeypatch.setattr(
        mpi_session_module,
        "MPIPoolExecutor",
        lambda **kwargs: _DetachingPool(manager_thread, on_shutdown=_on_primary_shutdown),
    )
    session = MpiPoolSession(n_workers=1)
    mock_comm = _Mock()
    session.comm = mock_comm

    orig_abort_on_timeout = session._abort_on_timeout

    def _controlled_abort_on_timeout(fut, timeout, reason=None):
        return orig_abort_on_timeout(
            _DisarmWaitFutureProxy(fut),
            timeout,
            reason=reason,
        )

    monkeypatch.setattr(session, "_abort_on_timeout", _controlled_abort_on_timeout)
    captured = _observe_session_watchdogs(monkeypatch, mpi_session_module, session)
    try:
        with pytest.raises(KeyboardInterrupt, match="Ctrl-C during blocked pool join"):
            session.shutdown_abort(grace=0.05)
        concurrent_thread.join(timeout=2.0)
        assert concurrent_finished.is_set()
        # Proxy's _fail_initialization finally block calls release_exit_joins().
        session.release_exit_joins()

        assert len(captured) == 1
        watchdog, completion_future = captured[0]
        assert completion_future.done()
        assert not watchdog.is_alive()
        mock_comm.Abort.assert_not_called()
        assert manager_thread not in fake_core_mod.THREADS_QUEUES
        tstate_lock = getattr(manager_thread, "_tstate_lock", None)
        shutdown_locks = getattr(_threading, "_shutdown_locks", None)
        if tstate_lock is not None and shutdown_locks is not None:
            assert tstate_lock not in shutdown_locks

        # Overlap release_exit_joins() with shutdown() saving and detaching _pool:
        # a single release_exit_joins() call must still deregister the manager thread.
        manager_release2 = _threading.Event()
        manager_thread2 = _threading.Thread(
            target=manager_release2.wait, name="FakeMpiPoolManagerOverlap"
        )
        manager_thread2.start()
        fake_core_mod.THREADS_QUEUES[manager_thread2] = object()
        overlap_shutdown_started = _threading.Event()
        overlap_detached = _threading.Event()

        def _overlap_shutdown_worker() -> None:
            try:
                session2.shutdown(wait=True)
            except KeyboardInterrupt:
                pass
            finally:
                overlap_detached.set()

        overlap_thread = _threading.Thread(
            target=_overlap_shutdown_worker, name="OverlapDetachingShutdown"
        )

        def _on_overlap_pool_read() -> None:
            if _threading.current_thread() is main_thread and not overlap_shutdown_started.is_set():
                overlap_shutdown_started.set()
                overlap_thread.start()
                assert overlap_detached.wait(timeout=5.0)

        def _on_overlap_shutdown(pool_inst: _DetachingPool, wait: bool) -> None:
            pool_inst._pool = None
            overlap_detached.set()
            if wait:
                raise KeyboardInterrupt("Ctrl-C during overlapping pool join")

        monkeypatch.setattr(
            mpi_session_module,
            "MPIPoolExecutor",
            lambda **kwargs: _DetachingPool(
                manager_thread2,
                on_shutdown=_on_overlap_shutdown,
                on_pool_read=_on_overlap_pool_read,
            ),
        )
        session2 = MpiPoolSession(n_workers=1)
        try:
            session2.release_exit_joins()
            overlap_thread.join(timeout=2.0)
            assert not overlap_thread.is_alive()
            assert manager_thread2 not in fake_core_mod.THREADS_QUEUES
            tstate_lock2 = getattr(manager_thread2, "_tstate_lock", None)
            if tstate_lock2 is not None and shutdown_locks is not None:
                assert tstate_lock2 not in shutdown_locks
        finally:
            overlap_detached.set()
            if overlap_thread.is_alive():
                overlap_thread.join(timeout=2.0)
            manager_release2.set()
            manager_thread2.join(timeout=2.0)
            session2.mpi_pool = None
    finally:
        concurrent_started.set()
        concurrent_finished.set()
        if concurrent_thread.is_alive():
            concurrent_thread.join(timeout=2.0)
        manager_release.set()
        manager_thread.join(timeout=2.0)
        for watchdog, completion_future in captured:
            if not completion_future.done():
                completion_future.set_result(None)
            try:
                watchdog.join(timeout=2.0)
            except RuntimeError:
                pass
        session.mpi_pool = None


def test_shutdown_abort_retains_monitor_when_disconnect_finishes_after_timeout(
    monkeypatch, _fake_mpi_pool_factory
) -> None:
    """Disconnect finishing right after watchdog timeout must not clear abort handles."""
    from tensorrt_llm.executor.mpi_session import MpiPoolSession
    from tensorrt_llm.executor.worker_process_monitor import WorkerProcessIdentity

    shutdown_entered = _threading.Event()
    abort_entered = _threading.Event()
    shutdown_returned = _threading.Event()
    allow_disconnect = _threading.Event()

    identity = WorkerProcessIdentity(
        rank=0,
        pid=12345,
        hostname="test-host",
        pid_namespace="pid:[1]",
        start_time=99,
    )
    identity_fut: _Future = _Future()
    identity_fut.set_result(identity)

    _fake_mpi_pool_factory(
        identities=[identity_fut],
        block_disconnect=allow_disconnect,
    )
    session = MpiPoolSession(n_workers=1)
    mock_comm = _Mock()
    session.comm = mock_comm

    monitor = _Mock()
    monitor.terminate_workers.return_value = 1
    monitor.signalable_process_keys.return_value = {
        (identity.hostname, identity.pid_namespace, identity.pid)
    }
    session.attach_worker_process_monitor(monitor)
    submitted_futures = session.submit_worker_process_identities()
    assert submitted_futures == [identity_fut]

    seen_futures: list[_Future] = []
    orig_abort_on_timeout = session._abort_on_timeout

    def _controlled_abort_on_timeout(fut, timeout, reason=None):
        index = len(seen_futures)
        seen_futures.append(fut)
        wrapped = _DisarmWaitFutureProxy(
            fut,
            force_timeout_after=shutdown_entered if index == 0 else None,
        )
        return orig_abort_on_timeout(
            wrapped,
            timeout,
            reason=reason,
        )

    orig_shutdown = session.shutdown
    overlap_in_shutdown = _threading.Event()
    overlap_errors: list[BaseException] = []

    def _signaling_shutdown(wait=True):
        if not shutdown_entered.is_set():
            shutdown_entered.set()
            orig_shutdown(wait=wait)
            shutdown_returned.set()
            return
        overlap_in_shutdown.set()
        orig_shutdown(wait=wait)

    orig_abort_with_handles = session._abort_with_handles
    abort_calls = 0
    overlap_thread: _threading.Thread | None = None

    def _run_overlapping_shutdown_abort() -> None:
        try:
            session.shutdown_abort(grace=0.05)
        except BaseException as exc:
            overlap_errors.append(exc)

    real_abort_lock = _threading.Lock()
    watchdog_errors: list[BaseException] = []

    class _ReleaseDisconnectOnWatchdogLock:
        def __enter__(self):
            real_abort_lock.acquire()
            try:
                if (
                    _threading.current_thread().name == "MpiSessionTimeoutKiller"
                    and not allow_disconnect.is_set()
                ):
                    # Release disconnect after the watchdog wins _abort_lock but BEFORE
                    # it reads the per-call abort action or invokes abort(), so shutdown()
                    # clears session handles before abort invocation begins.
                    allow_disconnect.set()
                    assert shutdown_returned.wait(timeout=2.0)
                    assert session._worker_process_monitor is None
                    assert session._worker_identity_futures == []
            except BaseException as exc:
                watchdog_errors.append(exc)
                real_abort_lock.release()
                raise
            return self

        def __exit__(self, exc_type, exc, tb):
            real_abort_lock.release()
            return False

    session._abort_lock = _ReleaseDisconnectOnWatchdogLock()

    def _ordered_abort_with_handles(captured_monitor, captured_futures):
        nonlocal abort_calls, overlap_thread
        abort_calls += 1
        abort_entered.set()
        assert session._worker_process_monitor is None
        assert session._worker_identity_futures == []
        assert captured_monitor is monitor
        assert captured_futures == (identity_fut,)
        # An overlapping shutdown_abort() after disconnect is disarmed via
        # _DisarmWaitFutureProxy without timing out, serializes on _abort_lock,
        # and must not disturb captured handles.
        overlap_thread = _threading.Thread(
            target=_run_overlapping_shutdown_abort,
            daemon=True,
        )
        overlap_thread.start()
        assert overlap_in_shutdown.wait(timeout=2.0)
        return orig_abort_with_handles(captured_monitor, captured_futures)

    monkeypatch.setattr(session, "_abort_on_timeout", _controlled_abort_on_timeout)
    monkeypatch.setattr(session, "shutdown", _signaling_shutdown)
    monkeypatch.setattr(session, "_abort_with_handles", _ordered_abort_with_handles)

    try:
        session.shutdown_abort(grace=0.05)
        assert not watchdog_errors, f"Watchdog lock assertion failed: {watchdog_errors!r}"
        assert overlap_thread is not None
        overlap_thread.join(timeout=5.0)
        assert not overlap_thread.is_alive()
        assert not overlap_errors, f"Overlapping shutdown_abort() raised: {overlap_errors!r}"
        assert abort_entered.is_set()
        assert shutdown_returned.is_set()
        assert abort_calls == 1
        assert len(seen_futures) == 2
        assert all(fut.done() for fut in seen_futures)
        monitor.terminate_workers.assert_called_once_with()
        mock_comm.Abort.assert_called_once_with(1)
        assert session._worker_process_monitor is None
        assert session._worker_identity_futures == []
    finally:
        shutdown_entered.set()
        allow_disconnect.set()
        if overlap_thread is not None and overlap_thread.is_alive():
            overlap_thread.join(timeout=2.0)
        for fut in seen_futures:
            if not fut.done():
                fut.set_result(None)
        session.mpi_pool = None


def test_watchdog_abort_isolates_handles_across_pools(
    _fake_mpi_pool_factory,
) -> None:
    """Pool A's watchdog abort must not leak its captured handles into Pool B.abort()."""
    from tensorrt_llm.executor.mpi_session import MpiPoolSession

    allow_a_disconnect = _threading.Event()
    _fake_mpi_pool_factory(
        identities=[],
        block_disconnect=allow_a_disconnect,
    )
    session_a = MpiPoolSession(n_workers=1)
    session_b = MpiPoolSession(n_workers=1)

    events: list[str] = []
    nested_invoked = False

    def _terminate_a() -> int:
        nonlocal nested_invoked
        events.append("local_a")
        if not nested_invoked:
            nested_invoked = True
            session_b.abort()
        return 1

    def _terminate_b() -> int:
        events.append("local_b")
        return 1

    monitor_a = _Mock()
    monitor_a.terminate_workers.side_effect = _terminate_a
    monitor_a.signalable_process_keys.return_value = set()
    session_a.attach_worker_process_monitor(monitor_a)

    monitor_b = _Mock()
    monitor_b.terminate_workers.side_effect = _terminate_b
    monitor_b.signalable_process_keys.return_value = set()
    session_b.attach_worker_process_monitor(monitor_b)

    comm_a = _Mock()
    comm_a.Abort.side_effect = lambda code: (
        events.append(f"parent_a:{code}"),
        allow_a_disconnect.set(),
    )
    session_a.comm = comm_a

    comm_b = _Mock()
    comm_b.Abort.side_effect = lambda code: events.append(f"parent_b:{code}")
    session_b.comm = comm_b

    try:
        session_a.shutdown_abort(grace=0.02)
        assert events == ["local_a", "local_b", "parent_b:1", "parent_a:1"]
        monitor_a.terminate_workers.assert_called_once_with()
        monitor_b.terminate_workers.assert_called_once_with()
        comm_a.Abort.assert_called_once_with(1)
        comm_b.Abort.assert_called_once_with(1)
    finally:
        allow_a_disconnect.set()
        session_a.mpi_pool = None
        session_b.mpi_pool = None


def test_standalone_pool_shutdown_abort_preserves_abort_override(
    _fake_mpi_pool_factory,
) -> None:
    """A standalone pool with no monitor or identity futures keeps its own abort() policy."""
    from tensorrt_llm.executor.mpi_session import MpiPoolSession

    allow_disconnect = _threading.Event()
    _fake_mpi_pool_factory(
        identities=[],
        block_disconnect=allow_disconnect,
    )

    events: list[str] = []

    class _StandalonePool(MpiPoolSession):
        def abort(self):
            events.append("standalone_override")
            allow_disconnect.set()

    session = _StandalonePool(n_workers=1)
    mock_comm = _Mock()
    mock_comm.Abort.side_effect = lambda code: (
        events.append(f"parent:{code}"),
        allow_disconnect.set(),
    )
    session.comm = mock_comm

    try:
        assert session._worker_process_monitor is None
        assert session._worker_identity_futures == []
        session.shutdown_abort(grace=0.02)
        assert events == ["standalone_override"]
        mock_comm.Abort.assert_not_called()
    finally:
        allow_disconnect.set()
        session.mpi_pool = None


def test_supplied_comm_session_stays_borrowed_even_with_owns_mpi_session(
    monkeypatch,
) -> None:
    """owns_mpi_session=True on the external communicator-reuse route keeps MpiCommSession borrowed."""
    from tensorrt_llm.executor import mpi_session as mpi_session_module
    from tensorrt_llm.executor.mpi_session import MpiCommSession
    from tensorrt_llm.llmapi.engine_client import executor as executor_module
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor

    monkeypatch.setattr(mpi_session_module, "ENABLE_MULTI_DEVICE", False)
    monkeypatch.setattr(MpiCommSession, "_start_mpi_pool", lambda self: None)
    comm_session = MpiCommSession(n_workers=2)
    comm_session.comm = _Mock()
    shutdown_abort_spy = _Mock(wraps=comm_session.shutdown_abort)
    release_spy = _Mock(wraps=comm_session.release_exit_joins)
    monkeypatch.setattr(comm_session, "shutdown_abort", shutdown_abort_spy)
    monkeypatch.setattr(comm_session, "release_exit_joins", release_spy)
    monkeypatch.setattr(
        comm_session,
        "submit",
        _Mock(side_effect=RuntimeError("comm startup failed")),
    )

    ipc_calls: list[dict] = []
    real_create_ipc = GenerationExecutor._create_ipc_executor

    def _spy_create_ipc(*args, **kwargs):
        ipc_calls.append(kwargs)
        return real_create_ipc(*args, **kwargs)

    # Select the external two-rank communicator-reuse route (executor.py:773 -> 785).
    monkeypatch.setattr(
        executor_module, "external_mpi_comm_available", lambda world_size: world_size == 2
    )
    monkeypatch.setattr(executor_module, "need_spawn_mpi_workers", lambda _: False)
    monkeypatch.setattr(proxy_module, "get_spawn_proxy_process_env", lambda: False)
    monkeypatch.setattr(GenerationExecutor, "_create_ipc_executor", staticmethod(_spy_create_ipc))

    with pytest.raises(RuntimeError, match="comm startup failed"):
        GenerationExecutor.create(
            model_world_size=2,
            world_size=2,
            mpi_session=comm_session,
            reuse_mpi_comm=True,
            owns_mpi_session=True,
        )

    assert len(ipc_calls) == 1
    assert ipc_calls[0]["use_worker"] is False
    assert ipc_calls[0]["owns_mpi_session"] is True
    shutdown_abort_spy.assert_not_called()
    release_spy.assert_not_called()


def test_shutdown_abort_disarms_watchdog_before_success_log(
    monkeypatch, _fake_mpi_pool_factory
) -> None:
    """A delayed success log after shutdown() must not fire local termination or MPI_Abort."""
    from tensorrt_llm.executor import mpi_session as mpi_session_module
    from tensorrt_llm.executor.mpi_session import MpiPoolSession

    _fake_mpi_pool_factory(identities=[])
    session = MpiPoolSession(n_workers=1)
    mock_comm = _Mock()
    session.comm = mock_comm
    monitor = _Mock()
    monitor.terminate_workers.return_value = 0
    monitor.signalable_process_keys.return_value = set()
    session.attach_worker_process_monitor(monitor)

    orig_abort_on_timeout = session._abort_on_timeout

    def _controlled_abort_on_timeout(fut, timeout, reason=None):
        return orig_abort_on_timeout(
            _DisarmWaitFutureProxy(fut),
            timeout,
            reason=reason,
        )

    monkeypatch.setattr(session, "_abort_on_timeout", _controlled_abort_on_timeout)
    captured = _observe_session_watchdogs(monkeypatch, mpi_session_module, session)
    log_called = _threading.Event()
    orig_info = mpi_session_module.logger.info

    def _check_disarmed_at_clean_exit_log(msg, *args, **kwargs):
        if isinstance(msg, str) and "workers exited cleanly" in msg:
            log_called.set()
            assert len(captured) == 1
            watchdog, completion_future = captured[0]
            assert completion_future.done()
            assert not watchdog.is_alive()
        return orig_info(msg, *args, **kwargs)

    monkeypatch.setattr(mpi_session_module.logger, "info", _check_disarmed_at_clean_exit_log)
    session.shutdown_abort(grace=5.0)

    assert log_called.is_set()
    monitor.terminate_workers.assert_not_called()
    mock_comm.Abort.assert_not_called()


def test_pool_session_wait_upgrade_shutdown_abort_retains_worker_handles(
    monkeypatch, _fake_mpi_pool_factory
) -> None:
    """Wait-upgrade shutdown_abort() must keep handles and work with 3-arg watchdog hooks."""
    from tensorrt_llm.executor.mpi_session import MpiPoolSession
    from tensorrt_llm.executor.worker_process_monitor import WorkerProcessIdentity

    allow_disconnect = _threading.Event()
    identity = WorkerProcessIdentity(
        rank=0,
        pid=12345,
        hostname="test-host",
        pid_namespace="pid:[1]",
        start_time=99,
    )
    identity_fut: _Future = _Future()
    identity_fut.set_result(identity)

    _fake_mpi_pool_factory(
        identities=[identity_fut],
        block_disconnect=allow_disconnect,
    )
    session = MpiPoolSession(n_workers=1)
    events: list[str] = []
    mock_comm = _Mock()
    mock_comm.Abort.side_effect = lambda code: (
        events.append(f"parent_abort:{code}"),
        allow_disconnect.set(),
    )
    session.comm = mock_comm

    monitor = _Mock()
    monitor.terminate_workers.side_effect = lambda: (events.append("local_kill"), 1)[1]
    monitor.signalable_process_keys.return_value = {
        (identity.hostname, identity.pid_namespace, identity.pid)
    }
    session.attach_worker_process_monitor(monitor)
    assert session.submit_worker_process_identities() == [identity_fut]

    orig_abort_on_timeout = session._abort_on_timeout
    hook_called = _threading.Event()
    cond_alloc_entered = _threading.Event()

    def _three_arg_watchdog_hook(fut, timeout, reason=None):
        hook_called.set()
        return orig_abort_on_timeout(
            _DisarmWaitFutureProxy(fut, force_timeout_after=cond_alloc_entered),
            timeout,
            reason,
        )

    monkeypatch.setattr(session, "_abort_on_timeout", _three_arg_watchdog_hook)
    try:
        session.shutdown(wait=False)
        assert session.mpi_pool is None
        assert session._worker_process_monitor is monitor
        assert session._worker_identity_futures == [identity_fut]

        # Scope the Condition hook to mpi_session.threading and observe the
        # existing abort callback (allow_disconnect) during _get_abandon_cond()
        # allocation so unrelated threading.Event/Condition allocations cannot
        # consume it and a regression still releases _SESSION_SYNC_INIT_LOCK cleanly.
        from tensorrt_llm.executor import mpi_session as mpi_session_module

        orig_mpi_threading = mpi_session_module.threading
        owner_thread = _threading.current_thread()
        abort_observed_during_alloc = [False]

        class _MpiSessionThreadingProxy:
            def __getattr__(self, name):
                return getattr(orig_mpi_threading, name)

            def Condition(self, *args, **kwargs):
                cond = orig_mpi_threading.Condition(*args, **kwargs)
                if _threading.current_thread() is owner_thread and not cond_alloc_entered.is_set():
                    cond_alloc_entered.set()
                    abort_observed_during_alloc[0] = allow_disconnect.wait(timeout=1.0)
                return cond

        try:
            monkeypatch.setattr(mpi_session_module, "threading", _MpiSessionThreadingProxy())
            session.shutdown_abort(grace=0.02)
        finally:
            monkeypatch.setattr(mpi_session_module, "threading", orig_mpi_threading)
            cond_alloc_entered.set()

        assert cond_alloc_entered.is_set()
        assert abort_observed_during_alloc[0], (
            "Watchdog blocked on _SESSION_SYNC_INIT_LOCK during Condition allocation"
        )
        assert hook_called.is_set()
        assert events == ["local_kill", "parent_abort:1"]
        monitor.terminate_workers.assert_called_once_with()
        mock_comm.Abort.assert_called_once_with(1)
        assert session._worker_process_monitor is None
        assert session._worker_identity_futures == []

        # Terminal abandonment after nonblocking shutdown must also release retained handles.
        monitor2 = _Mock()
        identity_fut2: _Future = _Future()
        identity_fut2.set_result(identity)
        _fake_mpi_pool_factory(identities=[identity_fut2])
        session2 = MpiPoolSession(n_workers=1)
        session2.attach_worker_process_monitor(monitor2)
        assert session2.submit_worker_process_identities() == [identity_fut2]
        session2.shutdown(wait=False)
        assert session2._worker_process_monitor is monitor2
        assert session2._worker_identity_futures == [identity_fut2]
        session2.abandon()
        assert session2._worker_process_monitor is None
        assert session2._worker_identity_futures == []

        # Bare release_exit_joins() by a borrower must NOT strip the owner's handles for abort().
        borrow_events: list[str] = []
        monitor3 = _Mock()
        monitor3.terminate_workers.side_effect = lambda: (borrow_events.append("local_kill"), 1)[1]
        monitor3.signalable_process_keys.return_value = {
            (identity.hostname, identity.pid_namespace, identity.pid)
        }
        identity_fut3: _Future = _Future()
        identity_fut3.set_result(identity)
        pools3 = _fake_mpi_pool_factory(identities=[identity_fut3])
        session3 = MpiPoolSession(n_workers=1)
        comm3 = _Mock()
        comm3.Abort.side_effect = lambda code: borrow_events.append(f"parent_abort:{code}")
        session3.comm = comm3
        session3.attach_worker_process_monitor(monitor3)
        assert session3.submit_worker_process_identities() == [identity_fut3]
        # Simulate a borrower calling release_exit_joins() mid-way through owner shutdown(wait=False).
        orig_pool3_shutdown = pools3[0].shutdown

        def _borrower_releases_during_nonblocking_shutdown(wait=True):
            orig_pool3_shutdown(wait=wait)
            session3.release_exit_joins()

        monkeypatch.setattr(pools3[0], "shutdown", _borrower_releases_during_nonblocking_shutdown)
        session3.shutdown(wait=False)
        assert session3._worker_process_monitor is monitor3
        assert session3._worker_identity_futures == [identity_fut3]
        session3.abort()
        assert borrow_events == ["local_kill", "parent_abort:1"]
        monitor3.terminate_workers.assert_called_once_with()
        comm3.Abort.assert_called_once_with(1)

        # SDK constructor error path: if shutdown_abort() raises on executor teardown
        # and proxy cleanup marks the pool dead via release_exit_joins(), the owner's
        # final default shutdown() must still clear handles and close handle publication.
        monitor_err = _Mock()
        identity_fut_err: _Future = _Future()
        identity_fut_err.set_result(identity)
        pools_err = _fake_mpi_pool_factory(identities=[identity_fut_err])
        session_err = MpiPoolSession(n_workers=1)
        session_err.comm = _Mock()
        session_err.attach_worker_process_monitor(monitor_err)
        assert session_err.submit_worker_process_identities() == [identity_fut_err]

        def _failing_teardown(wait=True):
            raise RuntimeError("teardown boom")

        monkeypatch.setattr(pools_err[0], "shutdown", _failing_teardown)
        with pytest.raises(RuntimeError, match="teardown boom"):
            session_err.shutdown_abort(grace=5.0)
        assert session_err._worker_process_monitor is monitor_err
        assert session_err._worker_identity_futures == [identity_fut_err]
        session_err.release_exit_joins()
        assert session_err._worker_process_monitor is monitor_err
        assert session_err._worker_identity_futures == [identity_fut_err]
        session_err.shutdown()
        assert session_err._worker_process_monitor is None
        assert session_err._worker_identity_futures == []
        session_err.attach_worker_process_monitor(monitor_err)
        assert session_err._worker_process_monitor is None

        # Owner final shutdown() on an already-dead pool (no prior shutdown) must also
        # clear handles and close handle publication.
        monitor_dead = _Mock()
        identity_fut_dead: _Future = _Future()
        identity_fut_dead.set_result(identity)
        _fake_mpi_pool_factory(identities=[identity_fut_dead])
        session_dead = MpiPoolSession(n_workers=1)
        session_dead.attach_worker_process_monitor(monitor_dead)
        assert session_dead.submit_worker_process_identities() == [identity_fut_dead]
        session_dead.release_exit_joins()
        session_dead.shutdown()
        assert session_dead._worker_process_monitor is None
        assert session_dead._worker_identity_futures == []
        session_dead.attach_worker_process_monitor(monitor_dead)
        assert session_dead._worker_process_monitor is None

        # Exercise the real _wait_workers_exit() poll via the fixture's raw_identities
        # and wait_shutdown=True constructor when a borrower calls release_exit_joins()
        # at the join boundary (before the poll) or after the poll on a reaped child,
        # across both initial blocking shutdown and wait-upgrade.
        import errno
        import linecache
        import subprocess
        import sys

        from tensorrt_llm.executor import worker_process_monitor as wpm_module
        from tensorrt_llm.executor.mpi_session import _process_start_time

        reaped_child = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
        )
        try:
            reaped_start = _process_start_time(reaped_child.pid)
        finally:
            assert reaped_child.stdin is not None
            reaped_child.stdin.close()
            reaped_child.wait(timeout=5)
        assert reaped_start is not None
        for release_when, use_upgrade in (
            ("before_poll", False),
            ("before_poll", True),
            ("after_poll", False),
        ):
            monitor_late_rel = _Mock()
            identity_fut_late_rel: _Future = _Future()
            identity_fut_late_rel.set_result(identity)
            _fake_mpi_pool_factory(
                identities=[identity_fut_late_rel],
                raw_identities=[(reaped_child.pid, reaped_start)],
            )
            session_late_rel = MpiPoolSession(n_workers=1, wait_shutdown=True)
            session_late_rel.attach_worker_process_monitor(monitor_late_rel)
            assert session_late_rel.submit_worker_process_identities() == [identity_fut_late_rel]
            if release_when == "before_poll":
                if use_upgrade:
                    orig_run_join = session_late_rel._run_interruptible_join

                    def _release_after_upgrade_join(
                        fn,
                        _orig=orig_run_join,
                        _sess=session_late_rel,
                    ):
                        completed = _orig(fn)
                        if completed:
                            _sess.release_exit_joins()
                        return completed

                    monkeypatch.setattr(
                        session_late_rel,
                        "_run_interruptible_join",
                        _release_after_upgrade_join,
                    )
                else:
                    orig_shutdown_exec = session_late_rel._shutdown_owned_executor

                    def _release_after_owner_join(
                        resource,
                        wait,
                        _orig=orig_shutdown_exec,
                        _sess=session_late_rel,
                    ):
                        completed = _orig(resource, wait=wait)
                        if completed:
                            _sess.release_exit_joins()
                        return completed

                    monkeypatch.setattr(
                        session_late_rel,
                        "_shutdown_owned_executor",
                        _release_after_owner_join,
                    )
            else:
                orig_real_wait = session_late_rel._wait_workers_exit

                def _real_wait_then_release(
                    timeout=30.0,
                    _orig=orig_real_wait,
                    _sess=session_late_rel,
                ):
                    confirmed = _orig(timeout=timeout)
                    _sess.release_exit_joins()
                    return confirmed

                monkeypatch.setattr(session_late_rel, "_wait_workers_exit", _real_wait_then_release)
            if use_upgrade:
                session_late_rel.shutdown(wait=False)
            session_late_rel.shutdown(wait=True)
            assert session_late_rel._worker_process_monitor is None
            assert session_late_rel._worker_identity_futures == []

        # One bounded, unreaped child with a truncated multibyte UTF-8 comm name
        # exercises both binary /proc stat parsing (no UnicodeDecodeError) and
        # whole-process zombie exit confirmation (state "Z", num_threads <= 1).
        zombie_utf8_child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import ctypes; "
                    "ctypes.CDLL(None).prctl(15, b'inference-mpi-\\xc3\\xa9', 0, 0, 0)"
                ),
            ],
        )
        try:
            zombie_utf8_deadline = _time.monotonic() + 5.0
            zombie_utf8_start = None
            while _time.monotonic() < zombie_utf8_deadline:
                with open(f"/proc/{zombie_utf8_child.pid}/stat", "rb") as sf:
                    raw_stat = sf.read()
                fields = raw_stat[raw_stat.rfind(b")") + 2 :].split()
                if b"inference-mpi-\xc3" in raw_stat and fields[0] == b"Z" and int(fields[17]) <= 1:
                    zombie_utf8_start = fields[19]
                    break
                _time.sleep(0.01)
            assert zombie_utf8_start is not None
            monitor_zombie = _Mock()
            identity_fut_zombie: _Future = _Future()
            identity_fut_zombie.set_result(identity)
            _fake_mpi_pool_factory(
                identities=[identity_fut_zombie],
                raw_identities=[(zombie_utf8_child.pid, zombie_utf8_start)],
            )
            session_zombie = MpiPoolSession(n_workers=1, wait_shutdown=True)
            session_zombie.attach_worker_process_monitor(monitor_zombie)
            assert session_zombie.submit_worker_process_identities() == [identity_fut_zombie]
            session_zombie.shutdown(wait=True)
            assert session_zombie._worker_process_monitor is None
            assert session_zombie._worker_identity_futures == []
        finally:
            if zombie_utf8_child.poll() is None:
                zombie_utf8_child.kill()
            zombie_utf8_child.wait(timeout=5)

        # A multithreaded worker whose thread-group leader exited (state "Z",
        # num_threads > 1) is still live: late WorkerProcessMonitor registration must
        # keep its verified pidfd signalable, and wait_shutdown=True polling must
        # preserve recovery handles on deadline expiry for an explicit owner abort().
        mt_child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import ctypes, os, sys, threading; "
                    "ready = threading.Event(); "
                    "t = threading.Thread(target=lambda: (ready.set(), sys.stdin.read())); "
                    "t.start(); ready.wait(); "
                    "sys_exit = 60 if os.uname().machine == 'x86_64' else 93; "
                    "ctypes.CDLL(None).syscall(sys_exit, 0)"
                ),
            ],
            stdin=subprocess.PIPE,
        )
        try:
            mt_deadline = _time.monotonic() + 5.0
            mt_start = None
            while _time.monotonic() < mt_deadline:
                proc_state = wpm_module._read_process_state(mt_child.pid)
                if proc_state is not None and proc_state[0] == "Z" and proc_state[2] > 1:
                    mt_start = str(proc_state[1]).encode()
                    break
                _time.sleep(0.01)
            assert mt_start is not None
            mt_identity = wpm_module.capture_worker_process_identity(rank=0, pid=mt_child.pid)
            try:
                _require_pidfd_signal_support()
            except pytest.skip.Exception:
                pidfd_supported = False
            else:
                pidfd_supported = True
            mt_monitor = wpm_module.WorkerProcessMonitor()
            try:
                mt_monitor.register([mt_identity])
                assert mt_monitor.find_dead_worker() is None
                if pidfd_supported:
                    assert (
                        mt_identity.hostname,
                        mt_identity.pid_namespace,
                        mt_identity.pid,
                    ) in mt_monitor.signalable_process_keys()
            finally:
                mt_monitor.close()
            procfs_monitor = wpm_module.WorkerProcessMonitor()
            try:
                with monkeypatch.context() as mp:
                    mp.setattr(wpm_module.os, "pidfd_open", None, raising=False)
                    procfs_monitor.register([mt_identity])
                assert procfs_monitor.find_dead_worker() is None
            finally:
                procfs_monitor.close()
            mt_events: list[str] = []
            monitor_mt = _Mock()
            monitor_mt.terminate_workers.side_effect = lambda: (mt_events.append("local_kill"), 1)[
                1
            ]
            monitor_mt.signalable_process_keys.return_value = {
                (mt_identity.hostname, mt_identity.pid_namespace, mt_identity.pid)
            }
            identity_fut_mt: _Future = _Future()
            identity_fut_mt.set_result(mt_identity)
            _fake_mpi_pool_factory(
                identities=[identity_fut_mt],
                raw_identities=[(mt_child.pid, mt_start)],
            )
            session_mt = MpiPoolSession(n_workers=1, wait_shutdown=True)
            comm_mt = _Mock()
            comm_mt.Abort.side_effect = lambda code: mt_events.append(f"parent_abort:{code}")
            session_mt.comm = comm_mt
            session_mt.attach_worker_process_monitor(monitor_mt)
            assert session_mt.submit_worker_process_identities() == [identity_fut_mt]
            orig_mt_wait = session_mt._wait_workers_exit
            monkeypatch.setattr(
                session_mt,
                "_wait_workers_exit",
                lambda timeout=0.05, _orig=orig_mt_wait: _orig(timeout=0.05),
            )
            session_mt.shutdown(wait=True)
            assert session_mt._worker_process_monitor is monitor_mt
            assert session_mt._worker_identity_futures == [identity_fut_mt]
            session_mt.abort()
            assert mt_events == ["local_kill", "parent_abort:1"]
            monitor_mt.terminate_workers.assert_called_once_with()
            comm_mt.Abort.assert_called_once_with(1)
        finally:
            if mt_child.stdin is not None:
                mt_child.stdin.close()
            if mt_child.poll() is None:
                mt_child.kill()
            mt_child.wait(timeout=5)

        # On a wait_shutdown=True pool, deadline expiry or a /proc read OSError (EMFILE)
        # while a worker is still live leaves exit unconfirmed and must preserve owner
        # recovery handles for an explicit abort(); with multiple workers, an EMFILE on
        # the first observed worker must still poll the remaining sibling until it exits,
        # independent of worker identity ordering.
        live_child = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
        )
        try:
            live_start = _process_start_time(live_child.pid)
            assert live_start is not None
            for failure_mode in ("timeout", "emfile"):
                unconfirmed_events: list[str] = []
                monitor_unc = _Mock()
                monitor_unc.terminate_workers.side_effect = lambda _ev=unconfirmed_events: (
                    _ev.append("local_kill"),
                    1,
                )[1]
                monitor_unc.signalable_process_keys.return_value = {
                    (identity.hostname, identity.pid_namespace, identity.pid)
                }
                identity_fut_unc: _Future = _Future()
                identity_fut_unc.set_result(identity)
                if failure_mode == "timeout":
                    _fake_mpi_pool_factory(
                        identities=[identity_fut_unc],
                        raw_identities=[(live_child.pid, live_start)],
                    )
                    session_unc = MpiPoolSession(n_workers=1, wait_shutdown=True)
                    comm_unc = _Mock()
                    comm_unc.Abort.side_effect = lambda code, _ev=unconfirmed_events: _ev.append(
                        f"parent_abort:{code}"
                    )
                    session_unc.comm = comm_unc
                    session_unc.attach_worker_process_monitor(monitor_unc)
                    assert session_unc.submit_worker_process_identities() == [identity_fut_unc]
                    orig_wait_exit = session_unc._wait_workers_exit
                    monkeypatch.setattr(
                        session_unc,
                        "_wait_workers_exit",
                        lambda timeout=0.05, _orig=orig_wait_exit: _orig(timeout=0.05),
                    )
                    session_unc.shutdown(wait=True)
                    assert session_unc._worker_process_monitor is monitor_unc
                    assert session_unc._worker_identity_futures == [identity_fut_unc]
                    session_unc.abort()
                    assert unconfirmed_events == ["local_kill", "parent_abort:1"]
                    monitor_unc.terminate_workers.assert_called_once_with()
                    comm_unc.Abort.assert_called_once_with(1)
                if failure_mode == "emfile":
                    sibling_child = subprocess.Popen(
                        [sys.executable, "-c", "import sys; sys.stdin.read()"],
                        stdin=subprocess.PIPE,
                    )
                    try:
                        sibling_start = _process_start_time(sibling_child.pid)
                        assert sibling_start is not None
                        identity_fut_unc2: _Future = _Future()
                        identity_fut_unc2.set_result(identity)
                        id_futs = [identity_fut_unc, identity_fut_unc2]
                        _fake_mpi_pool_factory(
                            identities=id_futs,
                            raw_identities=[
                                (live_child.pid, live_start),
                                (sibling_child.pid, sibling_start),
                            ],
                        )
                        session_unc = MpiPoolSession(n_workers=2, wait_shutdown=True)
                        comm_unc = _Mock()
                        comm_unc.Abort.side_effect = (
                            lambda code, _ev=unconfirmed_events: _ev.append(f"parent_abort:{code}")
                        )
                        session_unc.comm = comm_unc
                        session_unc.attach_worker_process_monitor(monitor_unc)
                        assert session_unc.submit_worker_process_identities() == id_futs
                        orig_read_state = wpm_module._read_process_state
                        children_by_pid = {
                            live_child.pid: live_child,
                            sibling_child.pid: sibling_child,
                        }
                        starts_by_pid = {
                            live_child.pid: int(live_start),
                            sibling_child.pid: int(sibling_start),
                        }
                        emfile_pid: list[int] = []
                        sibling_pid: list[int] = []

                        def _emfile_on_first_observed(pid, _orig=orig_read_state):
                            if not emfile_pid:
                                emfile_pid.append(pid)
                            if pid == emfile_pid[0]:
                                raise OSError(errno.EMFILE, "Too many open files")
                            if not sibling_pid:
                                sibling_pid.append(pid)
                                pipe = children_by_pid[pid].stdin
                                if pipe is not None:
                                    pipe.close()
                            return _orig(pid)

                        monkeypatch.setattr(
                            wpm_module,
                            "_read_process_state",
                            _emfile_on_first_observed,
                        )
                        try:
                            session_unc.shutdown(wait=True)
                            assert len(sibling_pid) == 1
                            assert wpm_module._is_process_exited(
                                orig_read_state(sibling_pid[0]),
                                starts_by_pid[sibling_pid[0]],
                            )
                        finally:
                            monkeypatch.setattr(wpm_module, "_read_process_state", orig_read_state)
                        assert session_unc._worker_process_monitor is monitor_unc
                        assert session_unc._worker_identity_futures == id_futs
                        session_unc.abort()
                        assert unconfirmed_events == ["local_kill", "parent_abort:1"]
                        monitor_unc.terminate_workers.assert_called_once_with()
                        comm_unc.Abort.assert_called_once_with(1)
                    finally:
                        if sibling_child.stdin is not None:
                            sibling_child.stdin.close()
                        if sibling_child.poll() is None:
                            sibling_child.kill()
                        sibling_child.wait(timeout=5)
        finally:
            if live_child.stdin is not None:
                live_child.stdin.close()
            if live_child.poll() is None:
                live_child.kill()
            live_child.wait(timeout=5)

        # _run_interruptible_join() must read `finished` once under the condition lock:
        # if a borrower releases joins and the join raises right before the return line,
        # blocking shutdown() must still preserve owner recovery handles for explicit abort().
        lf_events: list[str] = []
        late_fail_release = _threading.Event()
        late_fail_entered = _threading.Event()
        monitor_lf = _Mock()
        monitor_lf.terminate_workers.side_effect = lambda: (lf_events.append("local_kill"), 1)[1]
        monitor_lf.signalable_process_keys.return_value = {
            (identity.hostname, identity.pid_namespace, identity.pid)
        }
        identity_fut_lf: _Future = _Future()
        identity_fut_lf.set_result(identity)
        pools_lf = _fake_mpi_pool_factory(identities=[identity_fut_lf])
        session_lf = MpiPoolSession(n_workers=1)
        comm_lf = _Mock()
        comm_lf.Abort.side_effect = lambda code: lf_events.append(f"parent_abort:{code}")
        session_lf.comm = comm_lf
        session_lf.attach_worker_process_monitor(monitor_lf)
        assert session_lf.submit_worker_process_identities() == [identity_fut_lf]
        lf_join_threads: list[_threading.Thread] = []
        lf_errors: list[BaseException] = []

        def _late_failing_pool_shutdown(wait=True) -> None:
            if wait:
                lf_join_threads.append(_threading.current_thread())
                late_fail_entered.set()
                late_fail_release.wait(timeout=2.0)
                raise RuntimeError("late join boom")

        monkeypatch.setattr(pools_lf[0], "shutdown", _late_failing_pool_shutdown)

        def _trace_before_return(frame, event, _arg):
            if (
                event == "line"
                and frame.f_code.co_name == "_run_interruptible_join"
                and session_lf._is_abandoned()
                and not late_fail_release.is_set()
            ):
                src = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
                if src.startswith("return "):
                    late_fail_release.set()
                    for jt in lf_join_threads:
                        jt.join(timeout=2.0)
            return _trace_before_return

        def _run_lf_shutdown() -> None:
            sys.settrace(_trace_before_return)
            try:
                session_lf.shutdown(wait=True)
            except BaseException as exc:
                lf_errors.append(exc)
            finally:
                sys.settrace(None)

        lf_thread = _threading.Thread(target=_run_lf_shutdown, daemon=True)
        try:
            lf_thread.start()
            assert late_fail_entered.wait(timeout=2.0)
            session_lf.release_exit_joins()
            lf_thread.join(timeout=2.0)
            assert not lf_thread.is_alive()
            assert not lf_errors
            assert session_lf._worker_process_monitor is monitor_lf
            assert session_lf._worker_identity_futures == [identity_fut_lf]
            session_lf.abort()
            assert lf_events == ["local_kill", "parent_abort:1"]
            monitor_lf.terminate_workers.assert_called_once_with()
            comm_lf.Abort.assert_called_once_with(1)
        finally:
            late_fail_release.set()
            lf_thread.join(timeout=2.0)
            for jt in lf_join_threads:
                jt.join(timeout=2.0)

        # A borrower calling release_exit_joins() while the owner's blocking join is
        # still pending must preserve the owner's recovery handles for an explicit
        # abort() without rearming the canceled watchdog.
        interrupted_events: list[str] = []
        interrupted_entered = _threading.Event()
        interrupted_release = _threading.Event()
        monitor_int = _Mock()
        monitor_int.terminate_workers.side_effect = lambda: (
            interrupted_events.append("local_kill"),
            1,
        )[1]
        monitor_int.signalable_process_keys.return_value = {
            (identity.hostname, identity.pid_namespace, identity.pid)
        }
        identity_fut_int: _Future = _Future()
        identity_fut_int.set_result(identity)
        pools_int = _fake_mpi_pool_factory(
            identities=[identity_fut_int],
            block_disconnect=interrupted_release,
        )
        session_int = MpiPoolSession(n_workers=1)
        comm_int = _Mock()
        comm_int.Abort.side_effect = lambda code: interrupted_events.append(f"parent_abort:{code}")
        session_int.comm = comm_int
        session_int.attach_worker_process_monitor(monitor_int)
        assert session_int.submit_worker_process_identities() == [identity_fut_int]
        orig_int_shutdown = pools_int[0].shutdown
        int_join_threads: list[_threading.Thread] = []

        def _blocked_int_shutdown(wait=True):
            if wait:
                int_join_threads.append(_threading.current_thread())
                interrupted_entered.set()
            return orig_int_shutdown(wait=wait)

        monkeypatch.setattr(pools_int[0], "shutdown", _blocked_int_shutdown)
        int_errors: list[BaseException] = []

        def _run_int_shutdown_abort() -> None:
            try:
                session_int.shutdown_abort(grace=5.0)
            except BaseException as exc:
                int_errors.append(exc)

        int_thread = _threading.Thread(target=_run_int_shutdown_abort, daemon=True)
        try:
            int_thread.start()
            assert interrupted_entered.wait(timeout=2.0)
            session_int.release_exit_joins()
            int_thread.join(timeout=2.0)
            assert not int_thread.is_alive()
            assert not int_errors
            # Join is still blocked on interrupted_release; watchdog did not fire
            # and owner handles remain intact for an explicit abort().
            assert not interrupted_release.is_set()
            monitor_int.terminate_workers.assert_not_called()
            comm_int.Abort.assert_not_called()
            assert session_int._worker_process_monitor is monitor_int
            assert session_int._worker_identity_futures == [identity_fut_int]
            session_int.abort()
            assert interrupted_events == ["local_kill", "parent_abort:1"]
            monitor_int.terminate_workers.assert_called_once_with()
            comm_int.Abort.assert_called_once_with(1)
        finally:
            interrupted_release.set()
            int_thread.join(timeout=2.0)
            for join_thread in int_join_threads:
                join_thread.join(timeout=2.0)

        # In-flight identity submission returning after abandon() must not restore cleared futures.
        identity_fut4: _Future = _Future()
        identity_fut4.set_result(identity)
        _fake_mpi_pool_factory(identities=[identity_fut4])
        session4 = MpiPoolSession(n_workers=1)
        orig_submit = session4.submit

        def _submit_then_abandon(*args, **kwargs):
            futs = orig_submit(*args, **kwargs)
            session4.abandon()
            return futs

        monkeypatch.setattr(session4, "submit", _submit_then_abandon)
        assert session4.submit_worker_process_identities() == [identity_fut4]
        assert session4._worker_identity_futures == []
    finally:
        allow_disconnect.set()
        session.mpi_pool = None
