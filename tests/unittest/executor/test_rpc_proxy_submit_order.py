# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""submit() must register the GenerationResult before the RPC send.

The response loop runs on another thread and handle_responses() drops any
response whose client_id is not in _results ("Received response for unknown
client_id"). A request that completes before the submitting thread reaches the
registration -- a short generation, or the submitter stalled between the send
and the registration -- therefore lost its final response and the caller waited
for it forever (seen as 1800 s request timeouts in disaggregated serving).
"""

import asyncio
import atexit
import importlib.util
import os
import threading
import types
from concurrent.futures import Future, ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.rpc.rpc_common import RPCError, RPCTimeout
from tensorrt_llm.executor.rpc_worker import RpcCleanupError
from tensorrt_llm.executor.utils import EngineDeadError, ErrorResponse
from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
from tensorrt_llm.llmapi.engine_client.rpc_proxy import GenerationExecutorRpcProxy
from tensorrt_llm.llmapi.engine_client.rpc_proxy_mixin import RpcExecutorMixin
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


class _FinalResponse:
    """Duck-typed final LlmResponse (is_llm_response keys on has_error)."""

    def __init__(self, client_id: int):
        self.client_id = client_id
        self.result = types.SimpleNamespace(is_final=True)

    def has_error(self) -> bool:
        return False


class _RacingRpcClient:
    """rpc_client stand-in that answers synchronously inside the send.

    The final response is delivered before submit() can run anything that
    follows the send: the extreme form of the response-thread race.
    """

    def __init__(self, proxy):
        self._proxy = proxy
        self.sent = []

    def submit(self, request):
        client = self

        class _Call:
            def remote(self, need_response=False):
                client.sent.append(request.id)
                client._proxy.handle_responses([[_FinalResponse(request.id)]])

        return _Call()


class _FailingRpcClient:
    def submit(self, request):
        class _Call:
            def remote(self, need_response=False):
                raise RuntimeError("send failed")

        return _Call()


class _MixinProxy(RpcExecutorMixin, GenerationExecutor):
    """Host class providing what the mixin expects from the executor."""


# GenerationExecutor is abstract; the tests never call the abstract methods
# and construct the proxy with __new__, which refuses abstract classes.
_MixinProxy.__abstractmethods__ = frozenset()


def _proxy_classes():
    classes = [_MixinProxy]
    if importlib.util.find_spec("ray") is not None:
        from tensorrt_llm.llmapi.engine_client.ray_executor import RayExecutor

        classes.append(RayExecutor)
    return classes


def _make_proxy(cls, rpc_client_factory):
    # No __init__: the real constructors start workers / Ray. Set only what
    # submit() and handle_responses() touch.
    proxy = cls.__new__(cls)
    proxy._results = {}
    proxy._rpc_results_lock = threading.Lock()
    proxy.doing_shutdown = False
    proxy._last_client_id = 0
    proxy.postproc_config = types.SimpleNamespace(num_postprocess_workers=0)
    proxy.rpc_client = rpc_client_factory(proxy)
    return proxy


def _request() -> GenerationRequest:
    return GenerationRequest([1, 2, 3], SamplingParams(max_tokens=1))


@pytest.mark.parametrize("cls", _proxy_classes(), ids=lambda c: c.__name__)
def test_response_arriving_during_send_is_delivered(cls):
    proxy = _make_proxy(cls, _RacingRpcClient)
    request = _request()

    result = proxy.submit(request)

    assert proxy.rpc_client.sent == [request.id]
    # The final response was delivered to the result queue instead of being
    # dropped as "unknown client_id" ...
    delivered = result.queue.get_nowait()
    assert delivered.client_id == request.id
    # ... and, being final, the registration was released.
    assert request.id not in proxy._results


@pytest.mark.parametrize("cls", _proxy_classes(), ids=lambda c: c.__name__)
def test_failed_send_leaves_no_registration(cls):
    proxy = _make_proxy(cls, lambda _proxy: _FailingRpcClient())
    request = _request()

    with pytest.raises(RuntimeError, match="send failed"):
        proxy.submit(request)

    assert proxy._results == {}


@pytest.fixture
def collective_proxy():
    proxy = _make_proxy(GenerationExecutorRpcProxy, lambda _: Mock())
    proxy._shutdown_lock = threading.Lock()
    proxy._shutdown_event = threading.Event()
    proxy.main_loop = proxy.main_loop_thread = None
    proxy._uses_collective_shutdown = lambda: True
    proxy._owns_mpi_session = False
    proxy.worker_futures = []
    proxy.mpi_session = Mock()

    def control(method, timeout):
        future = Future()
        try:
            future.set_result(
                getattr(proxy.rpc_client, method)().remote(timeout=timeout, need_response=True)
            )
        except BaseException as error:
            future.set_exception(error)
        return future

    proxy.rpc_client._control_future.side_effect = control
    return proxy


def test_rpc_proxy_cleanup_failure_keeps_retry_gate_and_resources_live(collective_proxy):
    proxy = collective_proxy
    pending = proxy.submit(_request())
    cleanup = proxy.rpc_client.shutdown.return_value.remote
    entered, resume = threading.Event(), threading.Event()

    def fail(**kwargs):
        entered.set()
        assert resume.wait(5)
        raise RPCError("cleanup failed", cause=RpcCleanupError())

    cleanup.side_effect = fail
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(proxy.shutdown)
        assert entered.wait(5)
        # Release the owner only once the other caller has joined its attempt.
        attempt = proxy._shutdown_attempt
        result = attempt.result

        def join():
            resume.set()
            return result(timeout=5)

        attempt.result = join
        with pytest.raises(RPCError, match="cleanup failed"):
            proxy.shutdown()
        with pytest.raises(RPCError, match="cleanup failed"):
            first.result(timeout=5)
    cleanup.assert_called_once()
    cleanup.side_effect = None
    with pytest.raises(EngineDeadError):
        pending.result(timeout=0)
    with pytest.raises(EngineDeadError):
        proxy.submit(_request())
    proxy.rpc_client.close.assert_not_called()
    proxy.rpc_client.commit_shutdown.assert_not_called()
    assert proxy.mpi_session is not None
    proxy.shutdown()
    assert cleanup.call_count == 2
    proxy.rpc_client.commit_shutdown.assert_called_once()


def test_retryable_cleanup_bounds_missing_stream_end(collective_proxy, monkeypatch):
    from tensorrt_llm.executor.rpc import RPCClient
    from tensorrt_llm.executor.rpc.rpc_common import RPCResponse, get_unique_ipc_addr
    from tensorrt_llm.llmapi.engine_client import rpc_proxy_mixin

    proxy = collective_proxy
    first, pending = proxy.submit(_request()), proxy.submit(_request())
    final = ErrorResponse(1, "engine stopped", 1)
    late = ErrorResponse(2, "late", 2)
    dispose = Mock()
    monkeypatch.setattr(rpc_proxy_mixin, "release_undelivered_response", dispose)
    entered, resume = threading.Event(), threading.Event()
    shutdown = Mock(side_effect=[RPCError("cleanup failed", cause=RpcCleanupError()), None, None])
    monkeypatch.setattr(proxy, "_shutdown_call", shutdown)
    with RPCClient(get_unique_ipc_addr(), hmac_key=os.urandom(32)) as client:
        proxy.rpc_client = client
        publish = client._handle_streaming_response

        async def send(request):
            def deliver(response):
                publish(
                    RPCResponse(
                        request.request_id,
                        result=[response],
                        is_streaming=True,
                        stream_status="data",
                    )
                )

            # The reader received a final. Delay publication until the timer returns.
            entered.set()
            assert resume.wait(8)
            deliver(final)
            client._loop.call_soon(deliver, late)

        monkeypatch.setattr(client._client_socket, "put_async", send)
        proxy._setup_mainloop_with_tasks()
        atexit.unregister(proxy.shutdown)
        try:
            assert entered.wait(5)
            proxy._COLLECTIVE_SHUTDOWN_TIMEOUT_S = 0.01
            with pytest.raises(RPCError, match="cleanup failed"):
                proxy.shutdown()
            proxy._retry_timer.join(5)
            assert not proxy._retry_timer.is_alive()
        finally:
            resume.set()
        assert first.queue.get(timeout=5) == final
        with pytest.raises(EngineDeadError, match="Timed out"):
            pending.result(timeout=5)
        proxy.main_loop_thread.join(5)
        assert not proxy.main_loop_thread.is_alive()
        assert not proxy._stream_end.is_set()
        assert not client._closed
        with pytest.raises(TimeoutError, match="after cleanup failure"):
            proxy.shutdown()
        assert [call.args[0] for call in shutdown.call_args_list] == [
            "shutdown",
            "shutdown",
            "commit_shutdown",
        ]
    dispose.assert_called_once_with(late)


@pytest.mark.parametrize("outcome", ["success", "timeout", "disconnect"])
def test_shutdown_delivers_final_responses_and_unblocks_pending_requests(collective_proxy, outcome):
    proxy = collective_proxy
    session = proxy.mpi_session
    request = _request()
    rejected = proxy.submit(request)
    pending = proxy.submit(_request())
    error = ErrorResponse(request.id, "worker rejected request", request.id)

    async def responses():
        yield [error]

    def cleanup(**kwargs):
        asyncio.run(proxy._fetch_responses_loop_async())
        if outcome == "timeout":
            raise RPCTimeout("cleanup timed out")

    proxy.rpc_client.fetch_responses_loop_async.return_value.remote_streaming = responses
    proxy.rpc_client.shutdown.return_value.remote.side_effect = cleanup
    if outcome == "disconnect":
        asyncio.run(proxy._fetch_responses_loop_async())
        assert proxy.fatal_error is not None and not proxy.doing_shutdown
    else:
        if outcome == "timeout":
            with pytest.raises(RPCTimeout):
                proxy.shutdown()
            session.release_exit_joins.assert_called_once()
            proxy.rpc_client.commit_shutdown.assert_not_called()
        else:
            proxy.shutdown()
            session.release_exit_joins.assert_not_called()
        proxy.shutdown()
        proxy.rpc_client.shutdown.assert_called_once()
    assert rejected.queue.get_nowait() == error
    with pytest.raises(EngineDeadError):
        pending.result(timeout=0)
    with pytest.raises(EngineDeadError) as caught:
        proxy.submit(_request())
    assert caught.value.__cause__ is proxy.fatal_error
    assert not proxy._results


def test_paused_caller_receives_final_and_shutdown_error(collective_proxy):
    proxy = collective_proxy
    loop = asyncio.new_event_loop()

    async def submit():
        return [proxy.submit(_request()).aqueue for _ in range(2)]

    try:
        queues = loop.run_until_complete(submit())
        # Both consumers are waiting when the caller temporarily stops its loop.
        readers = [loop.create_task(queue.get()) for queue in queues]
        loop.run_until_complete(asyncio.sleep(0))
        final = _FinalResponse(1)
        proxy.handle_responses([final])
        proxy._fail_pending_results()
        delivered, failed = loop.run_until_complete(asyncio.wait_for(asyncio.gather(*readers), 1))
        assert delivered is final
        assert isinstance(failed, EngineDeadError)
    finally:
        loop.close()


@pytest.mark.asyncio
async def test_stopped_caller_does_not_end_response_stream(collective_proxy, monkeypatch):
    from tensorrt_llm.llmapi.engine_client import rpc_proxy_mixin
    from tensorrt_llm.llmapi.utils import AsyncQueue, _SyncQueue

    proxy = collective_proxy
    release = Mock()
    monkeypatch.setattr(rpc_proxy_mixin, "release_undelivered_response", release)
    stopped = asyncio.new_event_loop()
    stopped.close()
    queue = AsyncQueue()
    proxy._results[90] = types.SimpleNamespace(queue=_SyncQueue(queue, stopped), aqueue=queue)
    live = proxy.submit(_request())
    dropped = _FinalResponse(90)
    dropped.result.is_final = False
    first = _FinalResponse(1)
    first.result.is_final = False
    final = _FinalResponse(1)
    proxy.handle_responses([dropped, first])
    proxy.handle_responses([final])
    release.assert_called_once_with(dropped)
    assert queue.empty() and not proxy._results
    assert await live.aqueue.get(timeout=1) is first
    assert await live.aqueue.get(timeout=1) is final


@pytest.mark.parametrize("stall", ["shutdown", "commit_shutdown", "exit"])
def test_collective_deadline_retires_session(collective_proxy, stall, monkeypatch):
    from tensorrt_llm.llmapi.engine_client import rpc_proxy

    proxy = collective_proxy
    session = proxy.mpi_session
    worker, control = Future(), Future()
    proxy.worker_futures = [worker]
    # A missing deadline must fail this test instead of hanging CI.
    monkeypatch.setattr(rpc_proxy, "wait", Mock(side_effect=AssertionError("expired deadline")))
    proxy._COLLECTIVE_SHUTDOWN_TIMEOUT_S = 0
    complete = proxy.rpc_client._control_future.side_effect
    proxy.rpc_client._control_future.side_effect = lambda method, timeout: (
        control if method == stall else complete(method, timeout)
    )
    with pytest.raises(TimeoutError if stall == "exit" else RPCTimeout, match=stall):
        proxy.shutdown()
    assert control.cancelled() == (stall != "exit")
    session.release_exit_joins.assert_called_once()
    proxy.rpc_client.close.assert_called_once()


@pytest.mark.parametrize("timeout", ["cleanup", "drain", "commit", "queued"])
def test_shutdown_with_stalled_response_stream(collective_proxy, timeout):
    proxy = collective_proxy
    request = _request()
    pending = proxy.submit(request)
    session = proxy.mpi_session
    proxy._stream_end = threading.Event()
    # The consumer is still running after client cancellation.
    proxy.main_loop_thread = Mock()
    proxy.main_loop_thread.is_alive.return_value = True
    proxy._COLLECTIVE_SHUTDOWN_TIMEOUT_S = 0.01
    worker = Future()
    proxy.worker_futures = [worker]
    commit = proxy.rpc_client.commit_shutdown.return_value.remote
    proxy.rpc_client._has_pending_stream_data.return_value = timeout == "queued"
    if timeout == "cleanup":
        proxy.rpc_client.shutdown.return_value.remote.side_effect = RPCTimeout("cleanup")
        with pytest.raises(RPCTimeout, match="cleanup"):
            proxy.shutdown()
        session.release_exit_joins.assert_called_once()
        commit.assert_not_called()
    elif timeout == "commit":
        commit.side_effect = RPCTimeout("commit timed out")
        with pytest.raises(RPCTimeout, match="commit timed out"):
            proxy.shutdown()
        session.release_exit_joins.assert_called_once()
    else:
        commit.side_effect = lambda **kwargs: worker.set_result(None)
        with pytest.raises(TimeoutError, match="draining"):
            proxy.shutdown()
        assert worker.done()
        session.release_exit_joins.assert_not_called()
    proxy.shutdown()
    if timeout != "cleanup":
        commit.assert_called_once_with(timeout=0.01, need_response=True)
    if timeout in ("cleanup", "queued"):
        final = ErrorResponse(request.id, "rejected", request.id)
        proxy.handle_responses([final])
        assert pending.queue.get_nowait() == final
    else:
        with pytest.raises(EngineDeadError):
            pending.result(timeout=0)


@pytest.mark.parametrize("commit_fails", [False, True])
def test_interrupted_drain_still_commits(collective_proxy, commit_fails):
    proxy = collective_proxy
    session = proxy.mpi_session
    interruption = KeyboardInterrupt()
    proxy._stream_end = Mock()
    proxy._stream_end.wait.side_effect = interruption
    worker = Future()
    proxy.worker_futures = [worker]
    commit = proxy.rpc_client.commit_shutdown.return_value.remote
    if commit_fails:
        commit.side_effect = RPCTimeout("commit")
        with pytest.raises(RPCTimeout) as caught:
            proxy.shutdown()
        assert caught.value.__cause__ is interruption
        session.release_exit_joins.assert_called_once()
    else:
        commit.side_effect = lambda **kwargs: worker.set_result(None)
        with pytest.raises(KeyboardInterrupt) as caught:
            proxy.shutdown()
        assert caught.value is interruption and worker.done()
        session.release_exit_joins.assert_not_called()
    commit.assert_called_once_with(timeout=proxy._COLLECTIVE_SHUTDOWN_TIMEOUT_S, need_response=True)


def test_local_close_retry_does_not_repeat_commit(collective_proxy):
    proxy = collective_proxy
    pending = proxy.submit(_request())
    proxy.rpc_client.close.side_effect = [OSError("close"), None]
    with pytest.raises(OSError, match="close"):
        proxy.shutdown()
    with pytest.raises(EngineDeadError):
        pending.result(timeout=0)
    proxy.shutdown()
    assert proxy.rpc_client.close.call_count == 2
    proxy.rpc_client.commit_shutdown.assert_called_once()


@pytest.mark.parametrize("owned", [False, True])
def test_shutdown_retires_session_on_failed_worker_or_interrupted_join(collective_proxy, owned):
    proxy = collective_proxy
    session = proxy.mpi_session
    proxy._owns_mpi_session = owned
    if owned:
        session.shutdown.side_effect = KeyboardInterrupt()
        with pytest.raises(KeyboardInterrupt):
            proxy.shutdown()
        session.shutdown_abort.assert_called_once()
    else:
        worker = Future()
        worker.set_exception(RuntimeError("worker failed"))
        proxy.worker_futures = [worker]
        with pytest.raises(RuntimeError, match="worker failed"):
            proxy.shutdown()
        session.release_exit_joins.assert_called_once()
    proxy.rpc_client.close.assert_called_once()


@pytest.mark.parametrize("failure", ["submit", "worker", "remote", "exited", "response thread"])
def test_rpc_startup_failure_preserves_only_healthy_sessions(monkeypatch, failure):
    from tensorrt_llm.llmapi.engine_client import rpc_proxy, rpc_proxy_mixin

    session, client = Mock(n_workers=1), Mock()
    monkeypatch.setattr(rpc_proxy_mixin, "RPCClient", lambda *args, **kwargs: client)
    monkeypatch.setattr(rpc_proxy, "get_spawn_proxy_process_env", lambda: False)
    setup, worker = Future(), Future()
    client._control_future.return_value = setup
    session.submit.return_value = [worker]
    session.check_worker_error.return_value = None
    error = RuntimeError(failure)
    if failure == "submit":
        session.submit.side_effect = error
    elif failure == "worker":
        worker.set_exception(error)
    elif failure == "remote":
        session.check_worker_error.return_value = error
    else:
        worker.set_result(None)
        if failure == "response thread":
            setup.set_result(None)
            monkeypatch.setattr(threading.Thread, "start", Mock(side_effect=error))

    with pytest.raises(RuntimeError, match=failure):
        GenerationExecutorRpcProxy({}, mpi_session=session)
    client.close.assert_called_once()
    if failure == "response thread":
        client.shutdown.assert_called_once()
        session.release_exit_joins.assert_not_called()
    else:
        session.release_exit_joins.assert_called_once()


def test_remote_collective_rejected_before_dispatch(monkeypatch):
    from tensorrt_llm._torch.pyexecutor import forward_hot_reload
    from tensorrt_llm.llmapi.engine_client import rpc_proxy, rpc_proxy_mixin

    monkeypatch.setattr(rpc_proxy, "get_spawn_proxy_process_env", lambda: False)
    monkeypatch.setattr(
        forward_hot_reload, "propagate_startup_environment", lambda args, **kw: args
    )
    client = Mock()
    monkeypatch.setattr(rpc_proxy_mixin, "RPCClient", lambda *args, **kw: client)
    session = Mock(spec=rpc_proxy.mpi.RemoteMpiCommSessionClient, n_workers=1)
    args = types.SimpleNamespace(
        moe_config=types.SimpleNamespace(load_balancer=types.SimpleNamespace(mode="adaptive"))
    )
    with pytest.raises(ValueError, match="Collective RPC shutdown requires"):
        GenerationExecutorRpcProxy({"llm_args": args}, mpi_session=session)
    client._control_future.assert_not_called()
    client.close.assert_called_once()
    session.submit.assert_not_called()
    session.shutdown.assert_not_called()
    session.release_exit_joins.assert_not_called()


@pytest.mark.parametrize("failure", ["setup", "transport", "worker"])
def test_remote_session_survives_only_delivered_setup_error(monkeypatch, failure):
    from tensorrt_llm.llmapi.engine_client import rpc_proxy, rpc_proxy_mixin

    monkeypatch.setattr(rpc_proxy, "get_spawn_proxy_process_env", lambda: False)
    session = Mock(spec=rpc_proxy.mpi.RemoteMpiCommSessionClient, n_workers=1)
    session.submit.return_value = []
    session.peek_worker_error.return_value = RuntimeError("dead") if failure == "worker" else None
    client, setup = Mock(), Future()
    client._control_future.return_value = setup
    setup.set_exception(
        RPCTimeout("transport")
        if failure == "transport"
        else RPCError("setup", cause=ValueError("bad model"))
    )
    monkeypatch.setattr(rpc_proxy_mixin, "RPCClient", lambda *args, **kwargs: client)
    with pytest.raises(RPCError):
        GenerationExecutorRpcProxy({}, mpi_session=session)
    assert session.release_exit_joins.called == (failure != "setup")
    client.close.assert_called_once()


def test_mainloop_reports_event_loop_creation_failure(collective_proxy, monkeypatch):
    failure = RuntimeError("event loop creation failed")
    monkeypatch.setattr(asyncio, "new_event_loop", Mock(side_effect=failure))
    errors = []

    def start():
        try:
            collective_proxy.setup_mainloop()
        except RuntimeError as error:
            errors.append(error)

    # Bound the caller even if the startup notification is lost.
    caller = threading.Thread(target=start, daemon=True)
    caller.start()
    caller.join(5)
    assert not caller.is_alive()
    assert errors == [failure]
    collective_proxy.main_loop_thread.join(5)
    assert not collective_proxy.main_loop_thread.is_alive()


@pytest.mark.parametrize("retry", [False, True])
def test_collective_shutdown_drains_worker_stream_before_commit(
    collective_proxy, monkeypatch, retry
):
    from tensorrt_llm.executor import rpc_worker
    from tensorrt_llm.executor.rpc import RPCClient, RPCServer
    from tensorrt_llm.executor.rpc.rpc_common import get_unique_ipc_addr

    proxy = collective_proxy
    worker = rpc_worker.RpcWorker(fetch_timeout=0.01)
    worker.rank = 0
    worker._rpc_collective_shutdown = True
    worker._rpc_shutdown_state = "running"
    worker.engine = engine = Mock(shutdown_all_ranks=True, shutdown_event=threading.Event())
    worker._await_response_helper = Mock()
    final = ErrorResponse(1, "engine stopped", 1)

    def dispatch(batch):
        if batch:
            worker._response_queue.put(batch)
        return batch

    engine.await_responses.side_effect = lambda **kw: (
        [final] if engine.shutdown_event.wait(0.01) else []
    )
    worker._await_response_helper.process_and_handle_responses.side_effect = dispatch

    def close(self):
        if self.engine is not None:
            self.engine = None
            engine.shutdown_event.set()
            assert self._poll_engine(0) == ([], None)
            if retry:
                raise RuntimeError("terminal cleanup failed")

    monkeypatch.setattr(rpc_worker.BaseWorker, "shutdown", close)
    monkeypatch.setattr(rpc_worker, "mpi_rank", lambda: 0)
    comm = Mock(allgather=lambda error: [error])
    committed = []

    def broadcast(command, root):
        if command == "commit":
            committed.append(proxy._stream_end.is_set())

    comm.bcast.side_effect = broadcast
    monkeypatch.setattr(rpc_worker, "mpi_comm", lambda: comm)
    result = proxy.submit(_request())
    proxy._COLLECTIVE_SHUTDOWN_TIMEOUT_S = 5
    with RPCServer(worker, num_workers=4) as server:
        server.bind(get_unique_ipc_addr())
        server.start()
        with RPCClient(server.address, hmac_key=server.hmac_key) as client:
            proxy.rpc_client = client
            proxy._setup_mainloop_with_tasks()
            if retry:
                with pytest.raises(RPCError, match="terminal cleanup failed"):
                    proxy.shutdown()
            proxy.shutdown()
    assert result.queue.get_nowait() == final
    assert committed == [True] and worker.shutdown_event.is_set()
