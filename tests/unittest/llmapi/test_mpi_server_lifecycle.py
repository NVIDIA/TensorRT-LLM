# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Control-loop and owner-teardown regressions; real MPI coverage is separate."""

import asyncio
import pickle
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import zmq

from tensorrt_llm.executor import mpi_session as mpi

pytestmark = pytest.mark.cpu_only


def _future(result=None, error=None):
    future = Future()
    if error is None:
        future.set_result(result)
    else:
        future.set_exception(error)
    return future


def _task():
    return 42


class _Queue:
    def __init__(
        self,
        messages: list[mpi.RemoteTask | None],
        on_poll: Callable[["_Queue"], None] | None = None,
    ) -> None:
        self.messages = deque(messages)
        self.sent = []
        self.acknowledgments: list[str] = []
        self.socket = Mock()
        self.closed = False
        self.on_poll = on_poll
        self.thread_ids = set()
        self.polls = 0

    def poll(self, timeout: float) -> bool:
        self.thread_ids.add(threading.get_ident())
        self.polls += 1
        assert self.polls < 100, "server failed to make progress"
        if self.on_poll:
            self.on_poll(self)
        elif not self.messages:
            time.sleep(timeout)
        return bool(self.messages)

    def get(self):
        self.thread_ids.add(threading.get_ident())
        return self.messages.popleft()

    def put(self, message):
        self.thread_ids.add(threading.get_ident())
        self.sent.append(message)

    def put_noblock(self, message: str, *, retry: int) -> None:
        self.thread_ids.add(threading.get_ident())
        self.acknowledgments.append(message)

    def close(self):
        self.closed = True


def _server(queue, batches):
    server = object.__new__(mpi.RemoteMpiCommSessionServer)
    server.queue = queue
    server.session = SimpleNamespace(
        n_workers=2, submit=Mock(side_effect=batches), shutdown=Mock(), abort=Mock()
    )
    server._shutdown_session = Mock()
    return server


def test_failed_task_publishes_without_a_final_collective(monkeypatch):
    monkeypatch.setattr(mpi, "mpi_rank", lambda: 0)
    monkeypatch.setattr(mpi, "mpi_world_size", lambda: 2)

    def fail():
        raise ValueError("injected failure")

    with pytest.raises(ValueError, match="injected failure"):
        mpi.RemoteMpiCommSessionServer.task_wrapper((), fail)


def test_stop_is_processed_while_all_futures_are_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mpi, "_mgmn_shutdown_grace_seconds", lambda: 0.01)
    queue = _Queue([mpi.RemoteTask(_task, (), {}), None])
    server = _server(queue, [[Future(), Future()]])
    with pytest.raises(RuntimeError, match="shutdown deadline expired"):
        server.serve()
    server.session.submit.assert_called_once()
    server._shutdown_session.assert_called_once_with(0)
    assert queue.acknowledgments == [mpi.RemoteMpiCommSessionServer.SHUTDOWN_ACK]
    assert queue.closed


def test_repeated_stop_is_acknowledged_without_extending_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr(mpi.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(mpi, "_mgmn_shutdown_grace_seconds", lambda: 3.0)

    def advance(queue: _Queue) -> None:
        now[0] += 1
        if queue.polls >= 2:
            queue.messages.append(None)

    queue = _Queue([mpi.RemoteTask(_task, (), {})], on_poll=advance)
    server = _server(queue, [[Future(), Future()]])
    with pytest.raises(RuntimeError, match="shutdown deadline expired"):
        server.serve()
    assert now[0] == 105.0
    assert queue.acknowledgments == [mpi.RemoteMpiCommSessionServer.SHUTDOWN_ACK] * 4
    server.session.submit.assert_called_once()
    server._shutdown_session.assert_called_once_with(0)


@pytest.mark.parametrize("peer_fails", [False, True], ids=["stuck-peer", "all-failed"])
@pytest.mark.parametrize("send_stop", [False, True], ids=["deadline", "stop"])
@pytest.mark.parametrize("error_type", [ValueError, SystemExit, KeyboardInterrupt])
def test_async_failure_waits_for_client_without_starting_more_work(
    monkeypatch: pytest.MonkeyPatch,
    peer_fails: bool,
    send_stop: bool,
    error_type: type[BaseException],
) -> None:
    now = [100.0]
    monkeypatch.setattr(mpi.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(mpi, "_mgmn_shutdown_grace_seconds", lambda: 10)
    failed, peer = Future(), Future()
    error = error_type("rank failed")
    queue = _Queue([mpi.RemoteTask(_task, (0,), {}), mpi.RemoteTask(_task, (1,), {})])
    server = _server(queue, [[failed, peer]])

    def advance(queue):
        now[0] += 1
        if queue.polls == 3:
            # The next batch is already queued when the first batch fails.
            failed.set_exception(error)
            if peer_fails:
                peer.set_exception(ValueError("peer failed"))
        if queue.sent:
            server._shutdown_session.assert_not_called()
            server.session.submit.assert_called_once()
        if queue.polls == 4:
            # Requests arriving after the failure must not start either.
            queue.messages.append(mpi.RemoteTask(_task, (2,), {}))
        if send_stop and queue.polls == 8:
            queue.messages.append(None)

    queue.on_poll = advance
    with pytest.raises(RuntimeError, match="asynchronous task failed") as raised:
        server.serve()
    assert raised.value.__cause__ is error
    assert queue.sent == [mpi.RemoteWorkerDeath(error_type.__name__, "rank failed")]
    assert queue.thread_ids == {threading.get_ident()}
    assert queue.polls == (8 if send_stop else 13)
    server.session.submit.assert_called_once()
    # A later stop request cannot extend the original failure deadline.
    server._shutdown_session.assert_called_once_with(5 if send_stop else 0)
    assert queue.closed


def test_submit_failure_notifies_queued_clients_without_replay() -> None:
    error = RuntimeError("failed to start manager")
    queue = _Queue([mpi.RemoteTask(_task, (), {})] * 2 + [None])
    server = _server(queue, [error])
    with pytest.raises(RuntimeError, match="asynchronous task failed") as raised:
        server.serve()
    assert raised.value.__cause__ is error
    assert queue.sent == [mpi.RemoteWorkerDeath.from_exception(error)]
    server.session.submit.assert_called_once()
    assert queue.acknowledgments == [server.SHUTDOWN_ACK]
    assert queue.closed


def test_failed_pool_manager_reports_death_with_pending_futures() -> None:
    queue = _Queue([mpi.RemoteTask(_task, (), {}), None])
    server = _server(queue, [[Future(), Future()]])
    session = mpi.MpiPoolSession.__new__(mpi.MpiPoolSession)
    session.n_workers = 2
    session.submit = server.session.submit
    session.mpi_pool = None
    error = RuntimeError("worker spawn failed")
    session.check_worker_error = Mock(return_value=error)
    server.session = session
    with pytest.raises(RuntimeError, match="asynchronous task failed") as raised:
        server.serve()
    assert raised.value.__cause__ is error
    assert queue.sent == [mpi.RemoteWorkerDeath.from_exception(error)]
    assert queue.acknowledgments == [server.SHUTDOWN_ACK]
    assert queue.closed


@pytest.mark.parametrize("owner", ["server", "controller", "disconnected"])
def test_default_pool_only_escalates_on_owner_teardown(
    monkeypatch: pytest.MonkeyPatch, owner: str
) -> None:
    pool = Mock()
    identities = [Future(), Future()]
    work = [Future(), Future()]
    pool.submit.side_effect = identities + work
    monkeypatch.setattr(mpi, "create_mpi_pool_executor", Mock(return_value=pool))
    terminate = Mock()
    monkeypatch.setattr(mpi, "_terminate_pool_workers", terminate)
    session = mpi.MpiPoolSession(n_workers=2)
    session.comm = Mock()
    pool.submit.assert_not_called()
    assert session.submit(_task) == work
    assert pool.submit.call_args_list[0].args[1].func is mpi._worker_identity
    identities[0].set_result((101, b"first"))
    session.release_exit_joins()
    terminate.assert_not_called()
    pool.shutdown.assert_not_called()
    if owner == "server":
        server = object.__new__(mpi.RemoteMpiCommSessionServer)
        server.session = session
        server._shutdown_session(0)
    else:
        timer = Mock()
        monkeypatch.setattr(mpi.threading, "Timer", timer)
        session.abandon()
        timer.return_value.start.assert_called_once()
        pool._pool.thread.is_alive.return_value = owner != "disconnected"
        pool._pool.disconnected = owner == "disconnected"
        timer.call_args.args[1]()
    session.comm.Abort.assert_not_called()
    pool.shutdown.assert_called_once_with(wait=False)
    if owner == "disconnected":
        terminate.assert_not_called()
        return
    terminate.assert_called_once_with(((101, b"first"),))
    identities[1].set_result((102, b"late"))
    terminate.assert_called_with(((102, b"late"),))


def test_failed_error_delivery_still_shuts_down():
    queue = _Queue([mpi.RemoteTask(_task, (), {})])
    queue.put = Mock(side_effect=zmq.Again())
    server = _server(queue, [[Future(), _future(error=ValueError("failed"))]])
    with pytest.raises(zmq.Again):
        server.serve()
    server._shutdown_session.assert_called_once()
    assert queue.closed
    queue.socket.setsockopt.assert_any_call(zmq.SNDTIMEO, 1000)
    queue.socket.setsockopt.assert_any_call(zmq.LINGER, 1000)


@pytest.mark.parametrize("error_type", [ValueError, SystemExit, KeyboardInterrupt])
def test_sync_error_does_not_leak_responses_into_next_batch(
    error_type: type[BaseException],
) -> None:
    def stop_after_responses(queue):
        if len(queue.sent) == 2:
            queue.messages.append(None)

    queue = _Queue([mpi.RemoteTask(_task, (), {}, True)] * 2, on_poll=stop_after_responses)
    error = error_type("first batch failed")
    server = _server(queue, [[_future(7), _future(error=error)], [_future(8), _future(9)]])
    server.serve()
    assert queue.sent == [error, [8, 9]]
    assert queue.thread_ids == {threading.get_ident()}
    assert server.session.submit.call_count == 2


@pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])
def test_cancelled_future_sends_one_error_response(sync: bool) -> None:
    def stop_after_response(queue: _Queue) -> None:
        if queue.sent:
            queue.messages.append(None)

    cancelled = Future()
    assert cancelled.cancel()
    queue = _Queue([mpi.RemoteTask(_task, (), {}, sync)], on_poll=stop_after_response)
    server = _server(queue, [[cancelled, _future(7)]])
    if sync:
        server.serve()
        assert len(queue.sent) == 1
        assert isinstance(queue.sent[0], CancelledError)
    else:
        with pytest.raises(RuntimeError, match="asynchronous task failed") as raised:
            server.serve()
        assert isinstance(raised.value.__cause__, CancelledError)
        assert queue.sent == [mpi.RemoteWorkerDeath("CancelledError", "")]
    server._shutdown_session.assert_called_once()
    assert queue.closed


@pytest.mark.parametrize("operation", ["exception", "result"])
def test_server_local_interrupt_is_not_reported_as_worker_death(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    future = _future(7)
    interrupt = KeyboardInterrupt("server interrupted")
    monkeypatch.setattr(future, operation, Mock(side_effect=interrupt))
    queue = _Queue([mpi.RemoteTask(_task, (), {})])
    server = _server(queue, [[future, _future(8)]])
    with pytest.raises(KeyboardInterrupt) as raised:
        server.serve()
    assert raised.value is interrupt
    assert queue.sent == []
    server._shutdown_session.assert_called_once()
    assert queue.closed


def test_sync_multiple_failures_send_one_response():
    def stop_after_response(queue):
        if queue.sent:
            queue.messages.append(None)

    queue = _Queue([mpi.RemoteTask(_task, (), {}, True)], on_poll=stop_after_response)
    first_error = ValueError("first")
    server = _server(queue, [[_future(error=first_error), _future(error=ValueError("second"))]])
    server.serve()
    assert queue.sent == [first_error]


def test_next_batch_waits_for_every_previous_future() -> None:
    pending = Future()
    messages = [mpi.RemoteTask(_task, (0,), {}), mpi.RemoteTask(_task, (1,), {}, True)]
    queue = _Queue(messages)
    server = _server(queue, [[_future(0), pending], [_future(1), _future(1)]])

    def advance(queue: _Queue) -> None:
        if queue.polls == 3:
            assert server.session.submit.call_count == 1
            pending.set_result(0)
        if queue.sent:
            queue.messages.append(None)

    queue.on_poll = advance
    server.serve()
    assert server.session.submit.call_args_list == [
        call(server.task_wrapper, message.sys_path, message.task, *message.args, **message.kwargs)
        for message in messages
    ]
    assert queue.sent == [[1, 1]]


def test_sync_error_bounds_peer_drain(monkeypatch):
    clock = iter([0, 0, 61, 61])
    monkeypatch.setattr(mpi.time, "monotonic", lambda: next(clock))
    queue = _Queue([mpi.RemoteTask(_task, (), {}, True)])
    error = ValueError("rank failed")
    server = _server(queue, [[_future(error=error), Future()]])
    with pytest.raises(RuntimeError, match="did not drain"):
        server.serve()
    assert queue.sent == [error]
    server._shutdown_session.assert_called_once()


def test_stop_drains_preceding_async_batches() -> None:
    pending = Future()

    def release_first_batch_at_stop(queue: _Queue) -> None:
        if queue.polls == 4:
            pending.set_result(0)

    messages = [mpi.RemoteTask(_task, (i,), {}) for i in range(3)]
    queue = _Queue(
        messages + [None],
        on_poll=release_first_batch_at_stop,
    )
    server = _server(queue, [[_future(0), pending], [_future(1)] * 2, [_future(2)] * 2])
    server.serve()
    assert server.session.submit.call_args_list == [
        call(server.task_wrapper, message.sys_path, message.task, *message.args, **message.kwargs)
        for message in messages
    ]
    server._shutdown_session.assert_called_once()
    assert queue.closed


def test_stop_passes_remaining_deadline_to_final_shutdown(monkeypatch):
    monkeypatch.setattr(mpi, "_mgmn_shutdown_grace_seconds", lambda: 10)
    clock = iter([100, 103])
    monkeypatch.setattr(mpi.time, "monotonic", lambda: next(clock))
    queue = _Queue([mpi.RemoteTask(_task, (), {}), None])
    server = _server(queue, [[_future(1), _future(2)]])
    server.serve()
    server._shutdown_session.assert_called_once_with(7)


@pytest.mark.parametrize("failure", ["session", "executor", "abandoned", None])
def test_final_owner_shutdown_closes_shared_executor(monkeypatch, failure):
    class TestSession(mpi.MpiCommSession):
        def __del__(self):
            pass

    session = object.__new__(TestSession)
    session.mpi_pool = object()
    session._abandoned = failure == "abandoned"
    session.shutdown = Mock(side_effect=RuntimeError("shutdown") if failure == "session" else None)
    session.abort = Mock()
    executor = Mock()
    executor.__exit__ = Mock(
        side_effect=RuntimeError("executor") if failure == "executor" else None
    )
    monkeypatch.setattr(mpi.MPINodeState, "_global_mpi_pool", session.mpi_pool)
    monkeypatch.setattr(mpi.MPINodeState, "_global_comm_executor", executor)
    server = object.__new__(mpi.RemoteMpiCommSessionServer)
    server.session = session
    server._shutdown_session(1)
    session.shutdown.assert_called_once_with()
    if failure:
        session.abort.assert_called_once_with()
    else:
        executor.__exit__.assert_called_once_with(None, None, None)
        session.abort.assert_not_called()
        assert mpi.MPINodeState._global_comm_executor is None
        assert mpi.MPINodeState._global_mpi_pool is None


@pytest.mark.parametrize("comm_session", [False, True])
def test_unrelated_global_executor_is_not_closed(monkeypatch, comm_session):
    executor = Mock()
    executor.__exit__ = Mock()
    monkeypatch.setattr(mpi.MPINodeState, "_global_comm_executor", executor)
    monkeypatch.setattr(mpi.MPINodeState, "_global_mpi_pool", object())
    server = object.__new__(mpi.RemoteMpiCommSessionServer)
    if comm_session:

        class TestSession(mpi.MpiCommSession):
            def __del__(self):
                pass

        server.session = object.__new__(TestSession)
        server.session.mpi_pool = object()
        server.session.shutdown = Mock()
        server.session.abort = Mock()
    else:
        server.session = SimpleNamespace(shutdown=Mock(), abort=Mock())
    server._shutdown_session(1)
    executor.__exit__.assert_not_called()
    server.session.abort.assert_not_called()


@pytest.mark.parametrize("shutdown_seconds", [7, 10])
def test_global_executor_close_uses_remaining_session_deadline(monkeypatch, shutdown_seconds):
    class TestSession(mpi.MpiCommSession):
        def __del__(self):
            pass

    session = object.__new__(TestSession)
    session.mpi_pool = object()
    session.abort = Mock()
    monkeypatch.setattr(mpi.MPINodeState, "_global_mpi_pool", session.mpi_pool)
    now = [100.0]
    monkeypatch.setattr(mpi.time, "monotonic", lambda: now[0])

    def shutdown():
        now[0] += shutdown_seconds
        session.mpi_pool = None

    session.shutdown = shutdown
    server = object.__new__(mpi.RemoteMpiCommSessionServer)
    server.session = session
    server._close_global_comm_executor = Mock()
    server._shutdown_session(10)
    if shutdown_seconds == 7:
        server._close_global_comm_executor.assert_called_once_with(grace=3, abort=session.abort)
        session.abort.assert_not_called()
    else:
        server._close_global_comm_executor.assert_not_called()
        session.abort.assert_called_once_with()


def test_shutdown_timeout_aborts_the_world():
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def shutdown():
        entered.set()
        release.wait(5)
        finished.set()

    server = object.__new__(mpi.RemoteMpiCommSessionServer)
    server.session = SimpleNamespace(shutdown=shutdown, abort=Mock())
    try:
        server._shutdown_session(0.02)
        assert entered.is_set()
        server.session.abort.assert_called_once_with()
    finally:
        release.set()
        assert finished.wait(1)


@pytest.mark.parametrize("raw", ["", "0", "-1", "nan", "inf", "bad"])
def test_invalid_shutdown_grace_uses_default(monkeypatch, raw):
    monkeypatch.setenv("TLLM_MGMN_SHUTDOWN_GRACE_SECONDS", raw)
    assert mpi._mgmn_shutdown_grace_seconds() == 60


def test_shutdown_grace_accepts_positive_finite_value(monkeypatch):
    monkeypatch.setenv("TLLM_MGMN_SHUTDOWN_GRACE_SECONDS", "0.5")
    assert mpi._mgmn_shutdown_grace_seconds() == 0.5


def test_rank0_worker_main_startup_failure_publishes_worker_death_with_stuck_peer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank-0 startup failure must fail its MPI future so a wedged peer cannot stall later tasks."""
    from tensorrt_llm.executor import worker as worker_module
    from tensorrt_llm.executor.worker_process_monitor import WorkerProcessIdentity

    identity = WorkerProcessIdentity(
        rank=0, pid=12345, start_time=67890, hostname="localhost", pid_namespace=1
    )
    notified_errors = []

    class _FakeComm:
        def barrier(self) -> None:
            pass

        def allgather(self, item):
            return [item]

    class _FakeInitStatusQueue:
        def notify_with_retry(self, message) -> bool:
            notified_errors.append(message)
            return True

    class _FailingWorker:
        def __init__(self, *args, **kwargs):
            raise ValueError("kv cache quota too small")

    monkeypatch.setattr(mpi, "mpi_rank", lambda: 0)
    monkeypatch.setattr(mpi, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(mpi, "_mgmn_shutdown_grace_seconds", lambda: 1.0)
    monkeypatch.setattr(worker_module, "mpi_comm", lambda: _FakeComm())
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 0)
    monkeypatch.setattr(worker_module, "capture_worker_process_identity", lambda rank: identity)
    monkeypatch.setattr(worker_module, "set_mpi_session_cpp", lambda comm: None)
    monkeypatch.setattr(
        worker_module,
        "IpcQueue",
        lambda *args, name="", **kwargs: (
            _FakeInitStatusQueue() if name == "worker_init_status_queue" else Mock()
        ),
    )
    monkeypatch.setattr(worker_module, "FusedIpcQueue", lambda *args, **kwargs: Mock())

    worker_queues = SimpleNamespace(
        frontend_result_queue_addrs=None,
        request_queue_addr=("request", b"key"),
        worker_init_status_queue_addr=("status", b"key"),
        resource_governor_queue_addr=None,
        result_queue_addr=("result", b"key"),
    )

    stuck_peer_future: Future = Future()

    def submit_batch(task_wrapper, sys_path, task, *args, **kwargs):
        rank0_future: Future = Future()
        try:
            rank0_future.set_result(task_wrapper(sys_path, task, *args, **kwargs))
        except BaseException as exc:
            rank0_future.set_exception(exc)
        return [rank0_future, stuck_peer_future]

    now = [100.0]
    monkeypatch.setattr(mpi.time, "monotonic", lambda: now[0])

    first_task = mpi.RemoteTask(
        worker_module.worker_main,
        (),
        {
            "worker_queues": worker_queues,
            "log_level": worker_module.logger.level,
            "worker_cls": _FailingWorker,
        },
        sync=False,
    )
    follow_up_task = mpi.RemoteTask(_task, (), {}, sync=False)

    def advance(q: _Queue) -> None:
        now[0] += 0.5

    queue = _Queue([first_task, follow_up_task], on_poll=advance)
    server = object.__new__(mpi.RemoteMpiCommSessionServer)
    server.queue = queue
    server.session = SimpleNamespace(
        n_workers=2, submit=Mock(side_effect=submit_batch), shutdown=Mock(), abort=Mock()
    )
    server._shutdown_session = Mock()

    with pytest.raises(RuntimeError, match="asynchronous task failed"):
        server.serve()

    assert len(notified_errors) == 1
    assert isinstance(notified_errors[0][0], ValueError)
    assert len(queue.sent) == 1
    assert isinstance(queue.sent[0], mpi.RemoteWorkerDeath)
    assert "kv cache quota too small" in queue.sent[0].message
    server.session.submit.assert_called_once()
    server._shutdown_session.assert_called_once_with(0)


def test_death_send_latency_does_not_use_the_stop_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1.0]
    monkeypatch.setattr(mpi.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(mpi, "_mgmn_shutdown_grace_seconds", lambda: 0.05)
    queue = _Queue([mpi.RemoteTask(_task, (), {})])
    server = _server(queue, [[_future(error=ValueError("failed")), Future()]])

    def delayed_send(message: object) -> None:
        queue.messages.append(None)
        now[0] += 0.08
        queue.sent.append(message)

    queue.put = delayed_send
    with pytest.raises(RuntimeError, match="asynchronous task failed"):
        server.serve()
    assert queue.acknowledgments == [server.SHUTDOWN_ACK]
    server._shutdown_session.assert_called_once_with(pytest.approx(0.05))


def _remote_client() -> mpi.RemoteMpiCommSessionClient:
    client = object.__new__(mpi.RemoteMpiCommSessionClient)
    client.addr = "unused"
    client._is_shutdown = False
    client._io_lock = threading.Lock()
    client._exchange_lock = threading.RLock()
    client._pending_responses = []
    client.queue = Mock()
    return client


def test_remote_interrupt_before_socket_entry_preserves_client() -> None:
    client = _remote_client()
    lock = client._io_lock
    client._io_lock = MagicMock()
    client._io_lock.__enter__.side_effect = KeyboardInterrupt("waiting for socket")
    with pytest.raises(KeyboardInterrupt) as interrupted:
        client.submit_sync(abs, -1)
    assert mpi.is_pre_dispatch_failure(interrupted.value, client)
    assert not client._is_abandoned()
    client.queue.send_raw.assert_not_called()

    client._io_lock = lock
    client.queue.get.return_value = [2]
    assert client.submit_sync(abs, -2) == [2]
    client.queue.send_raw.assert_called_once()

    # A reused exception cannot certify a later, ambiguous send.
    client.queue.send_raw.side_effect = interrupted.value
    with pytest.raises(KeyboardInterrupt) as ambiguous:
        client.submit_sync(abs, -3)
    assert not mpi.is_pre_dispatch_failure(ambiguous.value)
    assert client._is_abandoned()


@pytest.mark.parametrize("reader", ["caller", "monitor", "shutdown"])
def test_remote_undecodable_reply_retires_exchange(reader: str) -> None:
    client = _remote_client()
    error = ModuleNotFoundError("rank-only result")
    client.queue.get.side_effect = error
    client.queue.poll.side_effect = lambda _: not client.queue.get.called
    if reader != "caller":
        poll = client.poll

        def read_buffered() -> object:
            if reader == "monitor":
                assert client.peek_worker_error() is None
            with pytest.raises(ModuleNotFoundError) as scan:
                client._check_shutdown_health(time.monotonic() + 2)
            assert scan.value is error
            return poll()

        client.poll = read_buffered
    with pytest.raises(ModuleNotFoundError) as failed:
        client.submit_sync(abs, -1)
    assert failed.value is error
    with pytest.raises(RuntimeError, match="abandoned"):
        client.submit_sync(abs, -2)
    client.queue.send_raw.assert_called_once()


@pytest.mark.parametrize(
    "cancel", [None, asyncio.CancelledError, CancelledError], ids=["refusal", "asyncio", "future"]
)
def test_retry_after_synchronous_refusal(cancel: type[BaseException] | None) -> None:
    class LocalString(str):
        pass

    class StartupError(RuntimeError):
        def __str__(self) -> str:
            return LocalString("cannot start")

    StartupError.__name__ = LocalString("StartupError")
    dispatcher = mpi._Rank0Dispatcher()
    pool = Mock()
    pool.submit.return_value = _future(7)
    failure = StartupError() if cancel is None else cancel("cancelled")
    dispatcher.executor.ensure_started = Mock(side_effect=[failure, None])
    dispatcher.executor.submit = Mock(return_value=_future(8))
    queue = _Queue([mpi.RemoteTask(_task, (), {}, True)] * 2)

    def stop(queue: _Queue) -> None:
        if len(queue.sent) == (2 if cancel is None else 1):
            queue.messages.append(None)

    queue.on_poll = stop
    server = _server(queue, [])
    session = mpi.MpiCommSession.__new__(mpi.MpiCommSession)
    session._rank0_dispatcher = dispatcher
    session.mpi_pool = pool
    session.n_workers = 2
    session.owns_mpi_pool = False
    session._shutting_down = False
    server.session = session
    try:
        if cancel is not None:
            expected = asyncio.CancelledError if cancel is asyncio.CancelledError else RuntimeError
            with pytest.raises(expected):
                server.serve()
            assert queue.sent == [mpi.RemoteWorkerDeath("CancelledError", "cancelled")]
            pool.submit.assert_not_called()
            return
        server.serve()
        refusal, results = queue.sent
        assert isinstance(refusal, mpi._RemoteRefusal)
        assert pickle.loads(pickle.dumps(refusal)).reason == ("StartupError", "cannot start")
        assert sorted(results) == [7, 8]
        pool.submit.assert_called_once()
        assert not dispatcher.abandoned
    finally:
        session.shutdown(wait=False)
        dispatcher.executor.shutdown()


def test_remote_error_formatting_preserves_each_available_field() -> None:
    class BadMessage(Exception):
        def __str__(self) -> str:
            raise asyncio.CancelledError

    class BadName(type):
        @property
        def __name__(cls) -> str:
            raise asyncio.CancelledError

    class StartupError(Exception, metaclass=BadName):
        pass

    assert mpi.RemoteWorkerDeath.from_exception(BadMessage()) == (
        "BadMessage",
        "Could not format remote exception",
    )
    assert mpi.RemoteWorkerDeath.from_exception(StartupError("detail")) == ("Exception", "detail")


@pytest.mark.parametrize("peer_pending", [True, False])
def test_manager_loss_after_sync_error_keeps_drain_deadline(
    monkeypatch: pytest.MonkeyPatch, peer_pending: bool
) -> None:
    now = [10]
    monkeypatch.setattr(mpi.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(mpi, "_mgmn_shutdown_grace_seconds", lambda: 3)
    queue = _Queue([mpi.RemoteTask(_task, (), {}, True)] * 2)
    failed, pending = _future(error=ValueError("failed")), Future()
    server = _server(queue, [[failed, pending]])
    session = mpi.MpiCommSession.__new__(mpi.MpiCommSession)
    manager = Mock()
    session.mpi_pool = SimpleNamespace(_pool=SimpleNamespace(thread=manager))
    session._peer_futures = {pending if peer_pending else failed}
    session.submit = server.session.submit
    session.n_workers = 2
    session.owns_mpi_pool = False
    server.session = session

    def advance(queue: _Queue) -> None:
        now[0] += 1
        if queue.sent:
            manager.is_alive.return_value = False

    queue.on_poll = advance
    with pytest.raises(RuntimeError, match="asynchronous task failed|did not drain"):
        server.serve()
    assert now[0] == 15
    assert queue.sent[0] is failed.exception()
    assert len(queue.sent) == 2
    death = queue.sent[1]
    assert isinstance(death, mpi.RemoteWorkerDeath)
    assert ("manager exited" if peer_pending else "did not drain") in death.message
    session.submit.assert_called_once()
    server._shutdown_session.assert_called_once_with(0)


@pytest.mark.parametrize("eager", [True, False])
@pytest.mark.parametrize("pending", [True, False])
def test_owner_distinguishes_manager_failure_from_normal_exit(
    monkeypatch: pytest.MonkeyPatch, eager: bool, pending: bool
) -> None:
    pool = Mock()
    identity = (123, b"start")
    work = Future()
    pool.submit.side_effect = [_future(identity), work]
    monkeypatch.setattr(mpi, "create_mpi_pool_executor", Mock(return_value=pool))
    terminate = Mock()
    monkeypatch.setattr(mpi, "_terminate_pool_workers", terminate)
    session = mpi.MpiPoolSession(1, wait_shutdown=eager)
    session.submit(abs, -1)
    if not pending:
        work.set_result(1)
    pool._pool.failed = pending
    pool._pool.disconnected = not pending
    pool._pool.thread.is_alive.return_value = False
    session.shutdown()
    if pending:
        terminate.assert_called_once_with((identity,))
    else:
        terminate.assert_not_called()


@pytest.mark.parametrize("stage", ["expired", "timeout", "error", "start"])
def test_server_checks_disconnect_after_failed_shutdown(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    pool = Mock()
    pool._pool.disconnected = True
    pool._pool.thread.is_alive.return_value = False
    monkeypatch.setattr(mpi, "create_mpi_pool_executor", Mock(return_value=pool))
    monkeypatch.setattr("tensorrt_llm.executor.ipc.ZeroMqQueue", Mock())
    terminate = Mock()
    monkeypatch.setattr(mpi, "_terminate_pool_workers", terminate)
    server = mpi.RemoteMpiCommSessionServer(hmac_key=b"test", n_workers=1)
    session = server.session
    assert isinstance(session, mpi.MpiPoolSession)
    assert session._owned_by_server
    session._worker_identities = ((123, b"start"),)
    release, done = threading.Event(), threading.Event()

    def shutdown(wait: bool) -> None:
        if wait and stage == "error":
            raise RuntimeError("shutdown failed after disconnect")
        if wait and stage == "timeout":
            assert release.wait(3)
        done.set()

    pool.shutdown.side_effect = shutdown
    try:
        if stage == "start":
            monkeypatch.setattr(threading.Thread, "start", Mock(side_effect=RuntimeError("start")))
            with pytest.raises(RuntimeError, match="start"):
                server._shutdown_session(1)
        else:
            server._shutdown_session({"expired": 0, "timeout": 0.1, "error": 1}[stage])
        assert session._is_abandoned()
    finally:
        release.set()
    if stage == "timeout":
        assert done.wait(2)
    pool.shutdown.assert_called_once_with(wait=stage in ("error", "timeout"))
    terminate.assert_not_called()


@pytest.mark.parametrize("disconnected", [True, False])
def test_server_finishes_partial_pool_cleanup_before_exit(
    monkeypatch: pytest.MonkeyPatch, disconnected: bool
) -> None:
    session = mpi.MpiPoolSession.__new__(mpi.MpiPoolSession)
    session.mpi_pool = pool = Mock()
    session.n_workers = 2
    session._worker_identities = ((12, b"alive"),)
    pool.submit.side_effect = [_future(1), RuntimeError("partial enqueue")]
    pool._pool.disconnected = disconnected
    terminate = Mock()
    monkeypatch.setattr(mpi, "_terminate_pool_workers", terminate)
    monkeypatch.setattr(mpi, "_process_start_time", lambda _: b"alive")
    with pytest.raises(RuntimeError, match="partial enqueue"):
        session.submit(abs, -1)
    pool._pool.thread.is_alive.return_value = False
    server = object.__new__(mpi.RemoteMpiCommSessionServer)
    server.session = session
    server._shutdown_session(0.05)
    if disconnected:
        terminate.assert_not_called()
    else:
        terminate.assert_called_once_with(session._worker_identities)


def test_abort_claims_late_worker_identities_once(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = Mock()
    entered, release = threading.Event(), threading.Event()
    identities = [Future(), Future()]

    def submit(*args: object) -> Future:
        entered.set()
        assert release.wait(3)
        return identities[pool.submit.call_count - 1]

    pool.submit.side_effect = submit
    terminate = Mock()
    monkeypatch.setattr(mpi, "_terminate_pool_workers", terminate)
    monkeypatch.setattr(mpi, "create_mpi_pool_executor", Mock(return_value=pool))
    session = mpi.MpiPoolSession(2)

    with ThreadPoolExecutor(1) as submitter:
        work = submitter.submit(session.submit, abs, -1)
        try:
            assert entered.wait(2)
            session.abort()
            terminate.assert_not_called()
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="shut down"):
            work.result(2)
    for i, probe in enumerate(identities):
        probe.set_result((i + 100, b"verified"))
    session.abort()
    assert terminate.call_args_list == [call(((100, b"verified"),)), call(((101, b"verified"),))]


def test_pool_watchdog_detaches_manager_and_reports_timeout() -> None:
    session = mpi.MpiPoolSession.__new__(mpi.MpiPoolSession)
    session.n_workers = 1
    session.mpi_pool = pool = Mock()
    release = threading.Event()

    def disconnect(wait: bool) -> None:
        if wait:
            pool._pool = None
            assert release.wait(3)

    pool.shutdown.side_effect = disconnect
    try:
        with pytest.raises(TimeoutError, match="shutdown timed out"):
            session.shutdown_abort(grace=0.1, raise_on_timeout=True)
        assert session._is_abandoned()
        pool.shutdown.assert_called_once_with(wait=True)
    finally:
        release.set()


def test_pool_watchdog_start_failure_abandons_before_nonblocking_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = mpi.MpiPoolSession.__new__(mpi.MpiPoolSession)
    session.n_workers = 1
    session.mpi_pool = pool = Mock()
    original = threading.Thread.start
    closed = threading.Event()
    pool.shutdown.side_effect = lambda wait: closed.set()

    def interrupt(thread: threading.Thread) -> None:
        original(thread)
        if thread.name == "MpiSessionTimeoutKiller":
            raise KeyboardInterrupt("watchdog startup")

    monkeypatch.setattr(threading.Thread, "start", interrupt)
    with session._get_submit_lock().claim():
        with pytest.raises(KeyboardInterrupt, match="watchdog startup"):
            session.shutdown_abort(grace=1, raise_on_timeout=True)
        assert session._is_abandoned()
        assert not closed.is_set()
    assert closed.wait(2)
    pool.shutdown.assert_called_once_with(wait=False)
