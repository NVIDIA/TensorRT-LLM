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

"""Response delivery and cleanup while a regular RPC send is in flight."""

import asyncio
import gc
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import AsyncMock, Mock

import pytest

from tensorrt_llm.executor.rpc.rpc_client import RPCClient
from tensorrt_llm.executor.rpc.rpc_common import (
    RPCCancelled,
    RPCError,
    RPCParams,
    RPCRequest,
    RPCResponse,
    RPCTimeout,
    get_unique_ipc_addr,
)
from tensorrt_llm.executor.rpc.rpc_server import RPCServer

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def client() -> RPCClient:
    rpc_client = RPCClient.__new__(RPCClient)
    rpc_client._closed = False
    rpc_client._server_stopped = False
    rpc_client._timeout = None
    rpc_client._call_lock = threading.Lock()
    rpc_client._pending_futures = {}
    rpc_client._sending_tasks = set()
    rpc_client._client_socket = SimpleNamespace(put_async=AsyncMock())
    return rpc_client


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_error", [False, True])
async def test_reply_before_send_returns(client: RPCClient, reply_error: bool) -> None:
    error = RPCError("remote failure") if reply_error else None

    async def send(request: RPCRequest) -> None:
        client._handle_regular_response(RPCResponse(request.request_id, result=42, error=error))
        # Let the response callback run before the transport send completes.
        await asyncio.sleep(0)

    client._client_socket.put_async.side_effect = send
    call = client._call_async("method")
    if reply_error:
        with pytest.raises(RPCError, match="remote failure"):
            await asyncio.wait_for(call, timeout=1)
    else:
        assert await asyncio.wait_for(call, timeout=1) == 42
    assert not client._pending_futures


@pytest.mark.parametrize("shared", [True, False])
def test_setup_error_closes_client_and_only_its_own_pool(
    monkeypatch: pytest.MonkeyPatch, shared: bool
) -> None:
    from tensorrt_llm.llmapi.engine_client import rpc_proxy

    session = Mock(n_workers=2)
    session.shutdown.side_effect = RuntimeError("cleanup failed")
    monkeypatch.setattr(rpc_proxy, "MpiPoolSession", Mock(return_value=session))
    monkeypatch.setattr(rpc_proxy, "get_spawn_proxy_process_env", lambda: False)
    proxy = rpc_proxy.GenerationExecutorRpcProxy.__new__(rpc_proxy.GenerationExecutorRpcProxy)
    failure = RPCError("failed to build engine")
    monkeypatch.setattr(proxy, "setup_engine_remote", Mock(side_effect=failure))
    stop = Mock()
    monkeypatch.setattr(proxy, "shutdown_remote", stop)
    try:
        with pytest.raises(RPCError) as raised:
            proxy.__init__({}, model_world_size=2, mpi_session=session if shared else None)
        assert raised.value is failure
        stop.assert_called_once_with()
        if shared:
            session.shutdown.assert_not_called()
        else:
            session.shutdown.assert_called_once_with(wait=False)
        assert not proxy.rpc_client._loop_thread.is_alive()
    finally:
        proxy._shutdown_event.set()
        proxy.rpc_client.close()


@pytest.mark.parametrize(
    "owned,leader_allocated,pp_size,expect_release,failed",
    [
        (False, True, 1, True, False),
        (True, True, 1, True, False),
        (False, False, 1, False, False),
        (False, False, 2, False, False),
        (False, True, 1, True, True),
    ],
    ids=["shared", "owned", "no-workspace", "ordinary-pp", "release-failure"],
)
def test_remote_pool_requires_release_acknowledgment(
    monkeypatch: pytest.MonkeyPatch,
    owned: bool,
    leader_allocated: bool,
    pp_size: int,
    expect_release: bool,
    failed: bool,
) -> None:
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.executor.worker import _release_megamoe_symm_buffers
    from tensorrt_llm.llmapi.engine_client import rpc_proxy

    session = Mock(spec=RemoteMpiCommSessionClient)
    session.submit.return_value = []
    session.check_worker_error.return_value = None
    monkeypatch.setattr(rpc_proxy, "get_spawn_proxy_process_env", lambda: True)
    monkeypatch.setattr(rpc_proxy, "create_mpi_comm_session", lambda size: session)
    cls = rpc_proxy.GenerationExecutorRpcProxy
    monkeypatch.setattr(cls, "setup_engine_remote", lambda self: leader_allocated)
    monkeypatch.setattr(cls, "_setup_mainloop_with_tasks", lambda self: None)
    monkeypatch.setattr(cls, "shutdown_remote", lambda self: None)
    args = SimpleNamespace(pipeline_parallel_size=pp_size)
    proxy = cls(
        {"llm_args": args}, model_world_size=2 * pp_size, mpi_session=None if owned else session
    )
    session.submit.assert_called_once()
    session.submit.reset_mock()
    drain = Mock()
    drain.return_value.remote.return_value = True
    monkeypatch.setattr(proxy.rpc_client, "drain_requests", drain)
    if failed:
        session.submit_cleanup.side_effect = RuntimeError("release failed")
        with pytest.raises(RuntimeError, match="release failed"):
            proxy.shutdown()
        assert not proxy.rpc_client._loop_thread.is_alive()
        assert proxy.is_shutdown()
        assert not proxy.check_health()
        session.retire.assert_called_once_with()
    proxy.shutdown()
    if expect_release:
        drain.return_value.remote.assert_called_once_with(
            timeout=cls._COLLECTIVE_SHUTDOWN_TIMEOUT_S
        )
        session.check_worker_error.assert_called_once_with()
        session.submit_cleanup.assert_called_once_with(
            _release_megamoe_symm_buffers,
            n_workers=2 * pp_size,
            timeout=cls._COLLECTIVE_SHUTDOWN_TIMEOUT_S,
        )
    else:
        drain.assert_not_called()
        session.check_worker_error.assert_not_called()
        session.submit_cleanup.assert_not_called()
    session.submit.assert_not_called()
    session.submit_sync.assert_not_called()
    session.poll.assert_not_called()


@pytest.mark.parametrize("stale_cache", [False, True])
def test_encoder_shutdown_ignores_unrelated_megamoe_cache(
    monkeypatch: pytest.MonkeyPatch, stale_cache: bool
) -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
    from tensorrt_llm._torch.pyexecutor import scheduled_encoder_executor as encoder
    from tensorrt_llm.executor import rpc_worker
    from tensorrt_llm.executor.base_worker import BaseWorker

    runner = Mock()
    engine = object.__new__(encoder.ScheduledEncoderExecutor)
    engine._request_queue = Mock()
    engine._request_queue.can_enqueue_request.return_value = True
    engine._worker_thread = None
    engine._runner = runner
    engine._model_loader = Mock()
    engine._profiler = Mock()
    monkeypatch.setattr(encoder, "release_gc", Mock())
    monkeypatch.setattr(BaseWorker, "setup_engine", lambda self: setattr(self, "engine", engine))
    monkeypatch.setattr(rpc_worker, "mpi_comm", lambda: SimpleNamespace(Get_size=lambda: 1))
    cache = {"old": object()} if stale_cache else {}
    monkeypatch.setattr(op, "_MEGAMOE_SYMM_PROVIDER_CACHE", cache, raising=False)
    worker = rpc_worker.RpcWorker()
    assert not worker.setup_engine()
    worker.shutdown()
    assert worker.engine is None
    runner.release_graphs.assert_called_once_with()


def _finished(result: bool | None = None) -> Future:
    future = Future()
    future.set_result(result)
    return future


@pytest.mark.parametrize("closed", [True, False])
def test_shared_rpc_pool_retires_after_its_megamoe_workers(
    monkeypatch: pytest.MonkeyPatch, closed: bool
) -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_deepgemm as dg
    from tensorrt_llm.executor import rpc_worker
    from tensorrt_llm.executor.base_worker import BaseWorker
    from tensorrt_llm.llmapi.engine_client.rpc_proxy import GenerationExecutorRpcProxy

    events: list[str] = []
    engine = SimpleNamespace(
        shutdown_all_ranks=True,
        wait_shutdown=lambda: events.append("wait"),
        shutdown=lambda: events.append("shutdown"),
        local_cleanup=lambda: events.append("cleanup"),
        _closed=closed,
        _event_loop_completed=True,
        execution_error=None,
    )

    def setup(worker: BaseWorker) -> None:
        worker.engine = engine

    monkeypatch.setattr(BaseWorker, "setup_engine", setup)
    monkeypatch.setattr(rpc_worker, "mpi_rank", lambda: 1)
    monkeypatch.setattr(rpc_worker, "mpi_comm", lambda: SimpleNamespace(Get_size=lambda: 1))
    monkeypatch.setattr(op, "_MEGAMOE_SYMM_PROVIDER_CACHE", {"group": object()}, raising=False)
    release = Mock(side_effect=lambda: events.append("release"))
    release_dg = Mock()
    monkeypatch.setattr(dg, "release_symm_buffer_cache", release_dg)
    monkeypatch.setattr(op, "release_megamoe_symm_providers", release, raising=False)
    if not closed:
        with pytest.raises(RuntimeError, match="engine did not quiesce"):
            rpc_worker.RpcWorker.main_task(rpc_addr="unused")
        assert events == ["wait", "shutdown"]
        return
    follower = rpc_worker.RpcWorker.main_task(rpc_addr="unused")
    assert events == ["wait", "shutdown", "cleanup"]

    proxy = GenerationExecutorRpcProxy.__new__(GenerationExecutorRpcProxy)
    proxy._owns_mpi_session = False
    proxy.worker_kwargs = {"llm_args": SimpleNamespace(pipeline_parallel_size=2)}
    proxy._has_megamoe_buffers = False
    proxy.model_world_size = 2
    proxy.mpi_session = Mock()
    proxy.mpi_session.submit.side_effect = lambda fn: [_finished(fn()), _finished()]
    proxy.worker_futures = [_finished(False), _finished(follower)]
    proxy._join_workers()
    assert events[-1] == "release"
    release_dg.assert_called_once_with()
    proxy.mpi_session.shutdown.assert_not_called()


def test_rpc_leader_reports_model_cleanup_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
    from tensorrt_llm.executor import rpc_worker, worker

    failure = TimeoutError("graph release timed out")
    release = Mock()
    owner = Mock(model=SimpleNamespace(runtime_hooks=RuntimeHooks(release_model_resources=release)))
    owner.release_executor_resources.side_effect = failure
    engine = PyExecutor.__new__(PyExecutor)
    engine.model_engine = owner
    engine.draft_model_engine = None
    engine._closed = False
    engine._resources_released = True
    engine.store_host_donor = None
    monkeypatch.setattr(worker, "_failed_model_shutdowns", [])
    monkeypatch.setattr(rpc_worker, "mpi_rank", lambda: 0)

    def server(leader: rpc_worker.RpcWorker, **kwargs) -> Mock:
        leader.engine = engine
        leader._has_megamoe_buffers = True

        def shutdown_rpc() -> None:
            # The server does not send a response to a fire-and-forget shutdown.
            with pytest.raises(TimeoutError):
                leader.shutdown()
            assert leader.shutdown_event.is_set()

        return Mock(start=Mock(side_effect=shutdown_rpc))

    monkeypatch.setattr(rpc_worker, "RPCServer", server)
    with pytest.raises(TimeoutError) as raised:
        rpc_worker.RpcWorker.main_task(rpc_addr="unused", hmac_key=b"test-key")
    assert raised.value is failure
    assert worker._failed_model_shutdowns == [(engine, owner)]
    release.assert_called_once_with(False)


@pytest.mark.parametrize("pp_size,leader_allocated", [(1, False), (2, False), (1, True)])
def test_shared_rpc_session_without_worker_futures(pp_size: int, leader_allocated: bool) -> None:
    from tensorrt_llm.executor.mpi_session import MpiSession
    from tensorrt_llm.executor.worker import _release_megamoe_symm_buffers
    from tensorrt_llm.llmapi.engine_client.rpc_proxy import GenerationExecutorRpcProxy

    proxy = GenerationExecutorRpcProxy.__new__(GenerationExecutorRpcProxy)
    proxy.worker_kwargs = {"llm_args": SimpleNamespace(pipeline_parallel_size=pp_size)}
    proxy._has_megamoe_buffers = leader_allocated
    proxy.model_world_size = 2
    proxy.mpi_session = Mock(spec=MpiSession)
    proxy.mpi_session.submit_sync.return_value = [None, None]
    proxy.worker_futures = []
    proxy._join_workers()
    proxy.mpi_session.submit.assert_not_called()
    if leader_allocated:
        proxy.mpi_session.submit_sync.assert_called_once_with(_release_megamoe_symm_buffers)
    else:
        proxy.mpi_session.submit_sync.assert_not_called()


@pytest.mark.parametrize("delivered", [True, False])
def test_megamoe_shutdown_keeps_the_response_stream_until_the_last_reply(
    monkeypatch: pytest.MonkeyPatch, delivered: bool
) -> None:
    from tensorrt_llm.executor.utils import EngineDeadError, ErrorResponse
    from tensorrt_llm.llmapi.engine_client.rpc_proxy import GenerationExecutorRpcProxy
    from tensorrt_llm.llmapi.utils import AsyncQueue

    proxy = object.__new__(GenerationExecutorRpcProxy)
    proxy.worker_kwargs = {}
    proxy.doing_shutdown = False
    proxy._shutdown_event = threading.Event()
    proxy._responses_drained = threading.Event()
    proxy._COLLECTIVE_SHUTDOWN_TIMEOUT_S = 2 if delivered else 0
    proxy._owns_mpi_session = False
    proxy._has_megamoe_buffers = True
    proxy.main_loop = proxy.main_loop_thread = None
    proxy.worker_futures = [_finished(True)]
    proxy.model_world_size = 1
    session = Mock()
    session.check_worker_error.return_value = None
    proxy.mpi_session = session
    session.submit.return_value = [_finished()]
    proxy.rpc_client = Mock()
    proxy.rpc_client.drain_requests.return_value.remote.return_value = True
    result = Mock()
    proxy._results = {7: result}
    if delivered:
        reply = ErrorResponse(7, "request rejected", 7)
        waiting = threading.Event()
        wait_for_delivery = proxy._responses_drained.wait

        def signal_wait(timeout):
            waiting.set()
            return wait_for_delivery(timeout)

        monkeypatch.setattr(proxy._responses_drained, "wait", signal_wait)
        with ThreadPoolExecutor(max_workers=1) as pool:
            closing = pool.submit(proxy.shutdown)
            assert waiting.wait(2)
            assert not proxy._shutdown_event.is_set()
            session.submit.assert_not_called()
            with pytest.raises(EngineDeadError, match="shutting down"):
                proxy.submit(Mock())
            proxy.handle_responses([reply])
            closing.result(timeout=3)
        result.queue.put.assert_called_once_with(reply)
        session.submit.assert_called_once()
    else:
        closed = Mock()
        closed.queue.put.side_effect = AsyncQueue.EventLoopShutdownError()
        proxy._results = {6: closed, 7: result}
        with pytest.raises(TimeoutError, match="last RPC responses"):
            proxy.shutdown()
        closed.queue.put.assert_called_once()
        assert isinstance(result.queue.put.call_args.args[0], EngineDeadError)
        session.retire.assert_called_once()
        session.submit.assert_not_called()
    assert not proxy._results
    proxy.rpc_client.close.assert_called_once()


@pytest.mark.parametrize("failure", ["worker", "release", "partial", "timeout", "missing"])
def test_local_shutdown_reports_failure_and_prevents_pool_reuse(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from tensorrt_llm.executor.mpi_session import MpiPoolSession
    from tensorrt_llm.llmapi.engine_client import rpc_proxy
    from tensorrt_llm.llmapi.llm import BaseLLM

    monkeypatch.setattr(MpiPoolSession, "_start_mpi_pool", lambda self: None)
    session = MpiPoolSession(n_workers=2)
    pool = Mock()
    pool._pool.thread = None
    session.mpi_pool = pool
    cls = rpc_proxy.GenerationExecutorRpcProxy
    proxy = cls.__new__(cls)
    proxy._shutdown_event = threading.Event()
    proxy.doing_shutdown = False
    proxy._results = {}
    proxy._owns_mpi_session = False
    proxy._has_megamoe_buffers = True
    proxy.model_world_size = 2
    proxy.worker_kwargs = {}
    proxy.main_loop = proxy.main_loop_thread = None
    proxy.rpc_client = Mock()
    proxy.rpc_client.drain_requests.return_value.remote.return_value = True
    proxy.mpi_session = session
    proxy.worker_futures = [_finished(True), _finished(True)]
    owns_pool = failure == "worker"
    owner = object.__new__(BaseLLM)
    owner._encode_only = False
    owner._executor = proxy
    owner.mpi_session = session
    owner._owns_mpi_session = owns_pool
    failed = Future()
    failed.set_exception(RuntimeError("rank failed"))
    peer = Future()
    if failure == "worker":
        proxy.worker_futures[1] = failed
    elif failure == "missing":
        proxy.worker_futures = []
    elif failure == "partial":
        pool.submit.side_effect = [peer, RuntimeError("rank failed")]
    elif failure == "timeout":
        proxy._COLLECTIVE_SHUTDOWN_TIMEOUT_S = 0
        pool.submit.side_effect = [_finished(), peer]
    else:
        pool.submit.side_effect = [failed, peer]

    draining = threading.Event()

    def wait_for_batch(futures: list[Future], timeout: float) -> tuple[set, set]:
        if peer in futures:
            draining.set()
        return wait(futures, timeout=timeout)

    monkeypatch.setattr(rpc_proxy, "wait", wait_for_batch)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            shutdown = executor.submit(owner._shutdown_resources)
            if failure == "release":
                try:
                    assert draining.wait(2)
                    assert not shutdown.done()
                finally:
                    peer.set_result(None)
            if failure == "timeout":
                with pytest.raises(TimeoutError, match="MPI shutdown tasks"):
                    shutdown.result(timeout=3)
            elif failure == "missing":
                with pytest.raises(RuntimeError, match="Incomplete MPI task submission"):
                    shutdown.result(timeout=3)
            else:
                with pytest.raises(RuntimeError, match="rank failed"):
                    shutdown.result(timeout=3)
        assert proxy.is_shutdown()
        assert not owner._check_health()
        if owns_pool:
            pool.shutdown.assert_called_once_with(wait=False)
            assert owner.mpi_session is None
            pool.submit.assert_not_called()
        else:
            pool.shutdown.assert_not_called()
            assert pool.submit.call_count == (0 if failure == "missing" else 2)
        with pytest.raises(RuntimeError, match="failed MPI pool"):
            session.submit(dict)
        proxy.shutdown()
        proxy.rpc_client.shutdown.assert_called_once_with()
        proxy.rpc_client.close.assert_called_once_with()
    finally:
        session.shutdown()


@pytest.mark.asyncio
async def test_send_failure_removes_registration(client: RPCClient) -> None:
    registered = []

    async def send(request: RPCRequest) -> None:
        registered.append(client._pending_futures.get(request.request_id))
        raise ConnectionError("send failed")

    client._client_socket.put_async.side_effect = send
    with pytest.raises(ConnectionError, match="send failed"):
        await client._call_async("method")
    assert registered[0] is not None
    assert not client._pending_futures


@pytest.mark.asyncio
async def test_cancellation_during_send_removes_registration(client: RPCClient) -> None:
    sending = asyncio.Event()
    registered = []

    async def send(request: RPCRequest) -> None:
        registered.append(client._pending_futures.get(request.request_id))
        sending.set()
        await asyncio.Event().wait()

    client._client_socket.put_async.side_effect = send
    task = asyncio.create_task(client._call_async("method"))
    try:
        await asyncio.wait_for(sending.wait(), timeout=1)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert registered[0] is not None
    assert not client._pending_futures


@pytest.mark.asyncio
async def test_fire_and_forget_does_not_register_response(client: RPCClient) -> None:
    async def send(request: RPCRequest) -> None:
        assert not request.need_response
        assert not client._pending_futures

    client._client_socket.put_async.side_effect = send
    assert await client._call_async("method", __rpc_params=RPCParams(need_response=False)) is None
    client._client_socket.put_async.assert_awaited_once()


@pytest.mark.asyncio
async def test_closed_client_does_not_send(client: RPCClient) -> None:
    client._closed = True
    with pytest.raises(RPCCancelled):
        await client._call_async("method")
    client._client_socket.put_async.assert_not_awaited()


@pytest.mark.asyncio
async def test_real_transport_reply_during_send(monkeypatch: pytest.MonkeyPatch) -> None:
    server = RPCServer(SimpleNamespace(answer=lambda: 42))
    server.bind(get_unique_ipc_addr())
    server.start()
    try:
        with RPCClient(server.address, hmac_key=server.hmac_key) as rpc_client:
            received = threading.Event()
            send = rpc_client._client_socket.put_async
            handle = rpc_client._handle_regular_response

            def handle_response(response: RPCResponse) -> None:
                handle(response)
                received.set()

            async def send_until_reply(request: RPCRequest) -> None:
                await send(request)
                assert await asyncio.to_thread(received.wait, 2)

            monkeypatch.setattr(rpc_client, "_handle_regular_response", handle_response)
            monkeypatch.setattr(rpc_client._client_socket, "put_async", send_until_reply)
            result = asyncio.run_coroutine_threadsafe(
                rpc_client._call_async("answer"), rpc_client._loop
            )
            assert await asyncio.wait_for(asyncio.wrap_future(result), timeout=3) == 42
            assert not rpc_client._pending_futures
    finally:
        server.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("send_error", [ConnectionError, TimeoutError, RPCCancelled])
async def test_send_error_propagates_unchanged(
    client: RPCClient, send_error: type[Exception]
) -> None:
    error = send_error("send failed")
    client._client_socket.put_async.side_effect = error
    with pytest.raises(send_error) as raised:
        await client._call_async("method")
    assert raised.value is error
    assert not client._server_stopped
    assert not client._pending_futures
    assert not client._sending_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_error", [False, True])
@pytest.mark.parametrize("cancel_send", [False, True])
async def test_early_send_exit_settles_response_future(
    client: RPCClient, reply_error: bool, cancel_send: bool
) -> None:
    loop = asyncio.get_running_loop()
    errors: list[dict[str, object]] = []
    previous_handler = loop.get_exception_handler()

    def handle_error(loop: asyncio.AbstractEventLoop, context: dict[str, object]) -> None:
        errors.append(context)

    async def send(request: RPCRequest) -> None:
        if reply_error:
            client._handle_regular_response(
                RPCResponse(request.request_id, result=None, error=RPCError("early remote error"))
            )
            await asyncio.sleep(0)
        if cancel_send:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            await asyncio.sleep(0)
        raise ConnectionError("send failed")

    loop.set_exception_handler(handle_error)
    client._client_socket.put_async.side_effect = send
    try:
        with pytest.raises(asyncio.CancelledError if cancel_send else ConnectionError):
            await client._call_async("method")
        # Force disposal of failed futures while the exception handler is installed.
        gc.collect()
        await asyncio.sleep(0)
        assert not errors
        assert not client._pending_futures
        assert not client._sending_tasks
    finally:
        loop.set_exception_handler(previous_handler)


@pytest.mark.asyncio
async def test_cancelled_send_cancels_pending_response(client: RPCClient) -> None:
    registered: list[asyncio.Future] = []

    async def send(request: RPCRequest) -> None:
        registered.append(client._pending_futures[request.request_id][0])
        raise asyncio.CancelledError

    client._client_socket.put_async.side_effect = send
    with pytest.raises(asyncio.CancelledError):
        await client._call_async("method")
    assert registered[0].cancelled()
    assert not client._pending_futures


@pytest.mark.asyncio
async def test_fire_and_forget_checks_close_after_send(client: RPCClient) -> None:
    async def send(request: RPCRequest) -> None:
        client._closed = True

    client._client_socket.put_async.side_effect = send
    with pytest.raises(RPCCancelled, match="RPC client closed"):
        await client._call_async("method", __rpc_params=RPCParams(need_response=False))
    assert not client._pending_futures
    assert not client._sending_tasks


@pytest.mark.asyncio
async def test_response_timeout_is_translated(client: RPCClient) -> None:
    with pytest.raises(RPCTimeout, match="timed out"):
        await client._call_async("method", __rpc_params=RPCParams(timeout=0.01))
    assert not client._pending_futures


@pytest.mark.asyncio
@pytest.mark.parametrize("need_response", [False, True])
async def test_close_drains_blocked_send(
    monkeypatch: pytest.MonkeyPatch, need_response: bool
) -> None:
    server = RPCServer(SimpleNamespace())
    server.bind(get_unique_ipc_addr())
    server.start()
    rpc_client = RPCClient(server.address, hmac_key=server.hmac_key)
    sending = threading.Event()
    cleaned_up = threading.Event()

    async def send(request: RPCRequest) -> None:
        assert asyncio.get_running_loop() is rpc_client._loop
        sending.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned_up.set()

    monkeypatch.setattr(rpc_client._client_socket, "put_async", send)
    result = asyncio.run_coroutine_threadsafe(
        rpc_client._call_async("method", __rpc_params=RPCParams(need_response=need_response)),
        rpc_client._loop,
    )
    try:
        assert await asyncio.to_thread(sending.wait, 2)
        await asyncio.to_thread(rpc_client.close)
        assert cleaned_up.is_set()
        assert not rpc_client._pending_futures
        assert not rpc_client._sending_tasks
        assert not rpc_client._loop.is_running()
        with pytest.raises(RPCCancelled, match="RPC client closed"):
            await asyncio.wait_for(asyncio.wrap_future(result), timeout=1)
    finally:
        rpc_client.close()
        server.shutdown()


@pytest.mark.asyncio
async def test_pickle_timeout_is_not_a_response_timeout() -> None:
    error = TimeoutError("pickle reducer failed")

    class Unserializable:
        def __reduce__(self) -> NoReturn:
            raise error

    with RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key") as rpc_client:

        async def call() -> None:
            with pytest.raises(TimeoutError) as raised:
                await rpc_client._call_async("method", Unserializable())
            assert raised.value is error
            assert not rpc_client._pending_futures
            assert not rpc_client._sending_tasks

        result = asyncio.run_coroutine_threadsafe(call(), rpc_client._loop)
        await asyncio.wait_for(asyncio.wrap_future(result), timeout=2)
