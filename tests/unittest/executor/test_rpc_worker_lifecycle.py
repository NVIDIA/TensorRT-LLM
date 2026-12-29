# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import subprocess
import threading
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import CancelledError, Future
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq

from tensorrt_llm.executor import rpc_worker, rpc_worker_mixin
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.rpc import (
    RPCCancelled,
    RPCClient,
    RPCError,
    RPCServer,
    RPCStreamingError,
)
from tensorrt_llm.executor.rpc.rpc_common import RPCRequest, RPCResponse, get_unique_ipc_addr
from tensorrt_llm.executor.rpc_worker import RpcWorker

pytestmark = pytest.mark.cpu_only


@contextmanager
def _client(app: object) -> Iterator[RPCClient]:
    with RPCServer(app, num_workers=1) as server:
        server.bind(get_unique_ipc_addr())
        server.start()
        with RPCClient(server.address, hmac_key=server.hmac_key) as client:
            yield client


@pytest.mark.asyncio
async def test_only_registered_controls_receive_callbacks_and_errors_decode() -> None:
    class App:
        def _on_rpc_response(self) -> None:
            pytest.fail("Unrelated application method")

        def echo(self, value: int) -> int:
            return value

        def fail(self, cancel: bool) -> None:
            if cancel:
                raise RPCCancelled("stopped", cause=TimeoutError("deadline"))
            raise subprocess.CalledProcessError(returncode=1, cmd="worker")

        async def stream(self, cancel: bool) -> AsyncIterator[int]:
            yield 7
            self.fail(cancel)

    with _client(App()) as client:
        assert client.echo(1).remote(timeout=5) == 1
        assert client.echo(2).remote(timeout=5) == 2
        for cancel in (False, True):
            stream = client.stream(cancel).remote_streaming(timeout=5)
            assert await stream.__anext__() == 7
            with pytest.raises(RPCCancelled if cancel else RPCStreamingError) as terminal:
                await stream.__anext__()
            with pytest.raises(RPCCancelled if cancel else RPCError) as unary:
                client.fail(cancel).remote(timeout=5)
            for error in (unary.value, terminal.value):
                assert type(error.cause) is (TimeoutError if cancel else RuntimeError)
                assert ("deadline" if cancel else "worker") in str(error.cause)
                assert error.traceback


def test_shutdown_bypasses_long_poll_and_backpressured_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = RpcWorker()
    worker._rpc_collective_shutdown = True
    worker._rpc_shutdown_state = "running"
    polling, sending, resume = (threading.Event() for _ in range(3))
    comm = Mock(allgather=lambda local: [local])
    monkeypatch.setattr(rpc_worker, "mpi_comm", lambda: comm)
    monkeypatch.setattr(rpc_worker, "mpi_rank", lambda: 0)
    monkeypatch.setattr(BaseWorker, "shutdown", lambda self: None)

    def poll() -> list[int]:
        polling.set()
        return [1] if worker._rpc_shutdown_state == "ready" else []

    async def put(server: RPCServer, req: RPCRequest, response: RPCResponse) -> None:
        if req.method_name == "fetch_kv_cache_events_wait_async":
            sending.set()
            assert await asyncio.to_thread(resume.wait, 5)
        await original(server, req, response)

    original = RPCServer._put_response
    monkeypatch.setattr(RPCServer, "_put_response", put)
    monkeypatch.setattr(worker, "fetch_kv_cache_events", poll)
    monkeypatch.setattr(worker, "_kv_cache_events_serializer", str)
    with _client(worker) as client:
        poll_result = client.fetch_kv_cache_events_wait_async(timeout=600).remote_future()
        try:
            assert polling.wait(5)
            client.shutdown().remote(timeout=5)
            assert sending.wait(5)
            client.commit_shutdown().remote(timeout=5)
            assert worker.shutdown_event.wait(5)
            comm.bcast.assert_called_once_with("commit", root=0)
        finally:
            resume.set()
        assert poll_result.result(timeout=5) == ["1"]


@pytest.mark.parametrize("daemon", [False, True])
def test_cancelled_loader_replies_and_fails_rank(
    daemon: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = RpcWorker()
    shutdown = Mock()
    monkeypatch.setattr(BaseWorker, "shutdown", shutdown)
    monkeypatch.setattr(BaseWorker, "setup_engine", Mock(side_effect=CancelledError("loader")))
    monkeypatch.setattr(rpc_worker, "mpi_comm", lambda: SimpleNamespace(Get_size=lambda: 1))
    with _rank_zero(worker, daemon, monkeypatch) as (client, rank):
        with pytest.raises(RPCError, match="loader"):
            client.setup_engine().remote(timeout=5)
        with pytest.raises(RuntimeError, match="setup_engine failed"):
            rank.result(timeout=5)
        worker.shutdown()
        shutdown.assert_not_called()


def test_device_failure_after_load_skips_engine_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = RpcWorker()
    shutdown = Mock()

    def load(self: BaseWorker) -> None:
        self.engine = SimpleNamespace(device_id=1)

    monkeypatch.setattr(BaseWorker, "shutdown", shutdown)
    monkeypatch.setattr(BaseWorker, "setup_engine", load)
    monkeypatch.setattr(rpc_worker, "mpi_comm", lambda: SimpleNamespace(Get_size=lambda: 1))
    monkeypatch.setattr(
        rpc_worker.torch.cuda, "set_device", Mock(side_effect=RuntimeError("device unavailable"))
    )
    with _rank_zero(worker, True, monkeypatch) as (client, rank):
        with pytest.raises(RPCError, match="device unavailable"):
            client.setup_engine().remote(timeout=5)
        with pytest.raises(RuntimeError, match="setup_engine failed"):
            rank.result(timeout=5)
        worker.shutdown()
        shutdown.assert_not_called()


@contextmanager
def _rank_zero(
    worker: RpcWorker, daemon: bool, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[RPCClient, Future[None]]]:
    address, key = get_unique_ipc_addr(), b"test"
    monkeypatch.setattr(rpc_worker, "mpi_rank", lambda: 0)
    monkeypatch.setattr(rpc_worker, "uses_collective_shutdown", lambda _: True)
    monkeypatch.setattr(rpc_worker, "RpcWorker", lambda **kw: worker)
    monkeypatch.setattr(rpc_worker.nvtx, "push_range", lambda *args, **kw: None)
    rank: Future[None] = Future()

    def run() -> None:
        try:
            RpcWorker.main_task(address, hmac_key=key)
        except BaseException as error:
            rank.set_exception(error)
        else:
            rank.set_result(None)

    thread = threading.Thread(target=run, daemon=daemon, name="test-rank-zero")
    thread.start()
    try:
        with RPCClient(address, hmac_key=key) as client:
            yield client, rank
    finally:
        worker.shutdown_event.set()
        worker._setup_requested.set()
        thread.join(5)
        assert not thread.is_alive()


@pytest.mark.parametrize("retryable", [False, True])
def test_lost_cleanup_reply_wakes_followers_from_rank_task(
    retryable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = RpcWorker()
    commands = []
    original = RPCServer._put_response

    async def put(server: RPCServer, req: RPCRequest, response: RPCResponse) -> None:
        if req.method_name == "shutdown" and (retryable or response.error is None):
            raise zmq.Again()
        await original(server, req, response)

    comm = SimpleNamespace(
        Get_size=lambda: 1,
        allgather=lambda local: [local, "peer" if retryable else None],
        bcast=lambda command, root: commands.append((threading.current_thread().name, command)),
    )
    monkeypatch.setattr(rpc_worker, "mpi_comm", lambda: comm)
    monkeypatch.setattr(BaseWorker, "setup_engine", lambda self: None)
    monkeypatch.setattr(BaseWorker, "shutdown", lambda self: None)
    monkeypatch.setattr(RPCServer, "_put_response", put)
    with _rank_zero(worker, False, monkeypatch) as (client, rank):
        client.setup_engine().remote(timeout=5)
        reply = client._control_future("shutdown", timeout=5)
        if not retryable:
            with pytest.raises(RPCError, match="Failed to send"):
                reply.result(timeout=5)
        with pytest.raises(RuntimeError, match="Failed to send RPC shutdown"):
            rank.result(timeout=5)
        assert commands == [("test-rank-zero", "abort")]


def test_unreachable_route_fails_setup_and_leaves_receiver_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TLLM_LLMAPI_ZMQ_PAIR", raising=False)
    worker = RpcWorker()
    monkeypatch.setattr(worker, "setup_engine", lambda: None)
    original = RPCServer._put_response

    async def missing_route(server: RPCServer, req: RPCRequest, response: RPCResponse) -> None:
        if req.method_name != "start":
            req.routing_id = b"disconnected"
        await original(server, req, response)

    monkeypatch.setattr(RPCServer, "_put_response", missing_route)
    with _client(worker) as client:
        client._control_future("setup_engine", timeout=5)
        assert worker.shutdown_event.wait(5)
        assert "Failed to send" in str(worker._rpc_failure)
        client._control_future("unknown", timeout=5)
        assert client.start().remote(timeout=5) is None


@pytest.mark.asyncio
async def test_cancelled_stream_discards_only_its_own_queue_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = RpcWorker()
    worker._rpc_shutdown_state = "running"
    entered, resume, released = (threading.Event() for _ in range(3))
    disposed = []

    def discard(response: str) -> None:
        disposed.append(response)
        released.set()

    def dispatch(raw: list[str]) -> None:
        assert raw == ["engine"]
        entered.set()
        assert resume.wait(5)

    worker._response_queue.put(["queued"])
    monkeypatch.setattr(worker, "_poll_engine", lambda timeout: (["engine"], None))
    worker._await_response_helper = SimpleNamespace(process_and_handle_responses=dispatch)
    monkeypatch.setattr(rpc_worker_mixin, "release_undelivered_response", discard)
    stream = worker.fetch_responses_loop_async()
    task = asyncio.create_task(stream.__anext__())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        with pytest.raises(RuntimeError, match="subscriber"):
            await asyncio.wait_for(worker.fetch_responses_loop_async().__anext__(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        with pytest.raises(RuntimeError, match="subscriber"):
            await asyncio.wait_for(worker.fetch_responses_loop_async().__anext__(), 5)
    finally:
        resume.set()
        worker._rpc_shutdown_state = "starting"
    assert await asyncio.to_thread(released.wait, 5)
    assert disposed == ["queued"]


@pytest.mark.asyncio
@pytest.mark.parametrize("serializable", [False, True])
async def test_batch_ownership_transfers_at_socket_submission(
    serializable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = RpcWorker()
    payload = 7 if serializable else lambda: None
    discard = Mock()
    monkeypatch.setattr(rpc_worker_mixin, "release_undelivered_response", discard)
    monkeypatch.setattr(worker, "_fetch_stream_batch", lambda: ([payload], None, True))
    original = RPCServer._put_response

    async def put(server: RPCServer, req: RPCRequest, response: RPCResponse) -> None:
        await original(server, req, response)
        if response.stream_status == "data":
            raise zmq.Again()

    monkeypatch.setattr(RPCServer, "_put_response", put)
    with _client(worker) as client:
        stream = client.fetch_responses_loop_async().remote_streaming(timeout=5)
        if serializable:
            assert await stream.__anext__() == [payload]
        with pytest.raises(RPCStreamingError, match="Failed to (send|pickle)"):
            await stream.__anext__()
    if serializable:
        discard.assert_not_called()
    else:
        discard.assert_called_once_with(payload)


def test_memory_report_uses_saved_encoder_device(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.memory.monitor import triggers

    worker = RpcWorker()
    worker.engine = SimpleNamespace(_device_id=1, dist=SimpleNamespace(rank=0))
    report = Mock(return_value={"status": "ok"})
    monkeypatch.setattr(triggers, "report_now", report)
    assert worker.get_memory_report() == [{"status": "ok"}]
    report.assert_called_once_with(tag="on_demand", rank=0, force=True, device_index=1, save=False)
    worker.engine.device_id = 0
    worker.get_memory_report()
    assert report.call_args.kwargs["device_index"] == 0


@pytest.mark.asyncio
async def test_unroutable_stream_batch_is_discarded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_LLMAPI_ZMQ_PAIR", "0")
    discard = Mock()
    app = SimpleNamespace(_rpc_stream_disposers={"fetch": discard})
    req = RPCRequest(
        "1", method_name="fetch", args=(), kwargs={}, routing_id=b"absent", is_streaming=True
    )
    response = RPCResponse("1", result=[7], is_streaming=True)
    with RPCServer(app) as server:
        server.bind(get_unique_ipc_addr())
        assert await asyncio.wait_for(server._send_response(req, response), 5) is None
    discard.assert_called_once_with(response.result)
