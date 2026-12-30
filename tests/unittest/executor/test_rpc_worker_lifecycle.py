# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import errno
import json
import pickle
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq

from tensorrt_llm.executor import rpc_worker, rpc_worker_mixin
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.rpc import (
    RPCCancelled,
    RPCClient,
    RPCError,
    RPCServer,
    RPCStreamingError,
    RPCTimeout,
)
from tensorrt_llm.executor.rpc.rpc_client import RPCNotSent
from tensorrt_llm.executor.rpc.rpc_common import RPCRequest, RPCResponse, get_unique_ipc_addr
from tensorrt_llm.executor.rpc_worker import RpcWorker
from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


@contextmanager
def _client(app: object) -> Iterator[RPCClient]:
    with RPCServer(app, num_workers=1) as server:
        server.bind(get_unique_ipc_addr())
        server.start()
        with RPCClient(server.address, hmac_key=server.hmac_key) as client:
            yield client


def test_rpc_reply_authenticates_before_restoring_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.executor.ipc import HmacVerificationError
    from tensorrt_llm.executor.rpc import rpc_server

    with _client(object()) as client:
        channel = client._client_socket
        error = rpc_server._handler_error(FileNotFoundError("missing"), RPCError)
        frame = channel._prepare_data(RPCResponse("req", result=None, error=error))
        restore = Mock(wraps=rpc_server._restore_cause)
        monkeypatch.setattr(rpc_server, "_restore_cause", restore)
        with pytest.raises(HmacVerificationError):
            channel._parse_data(frame[:-1] + bytes([frame[-1] ^ 1]))
        restore.assert_not_called()
        reply = channel._parse_data(frame)
        restore.assert_called_once()
        assert isinstance(reply.error.cause, FileNotFoundError)


@pytest.mark.asyncio
async def test_only_registered_controls_receive_callbacks_and_errors_decode() -> None:
    class App:
        def _on_rpc_response(self) -> None:
            pytest.fail("Unrelated application method")

        def echo(self, value: int) -> int:
            return value

        def cancel(self) -> None:
            raise RPCCancelled("Server is shutting down, request cancelled")

        def missing(self, number: int) -> None:
            raise OSError(number, "missing shard", "weights.safetensors")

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
            assert await client.echo(3).remote_async(timeout=5) == 3
        with pytest.raises(RPCCancelled) as cancelled:
            await client.cancel().remote_async(timeout=5)
        assert cancelled.value.cause is None
        assert client.echo(4).remote(timeout=5) == 4
        for number, expected in ((errno.ENOENT, FileNotFoundError), (errno.EIO, OSError)):
            with pytest.raises(RPCError) as missing:
                client.missing(number).remote(timeout=5)
            cause = missing.value.cause
            assert type(cause) is expected
            assert cause.errno == number and cause.filename == "weights.safetensors"
            assert cause.strerror == "missing shard"


@pytest.mark.asyncio
async def test_server_timeout_does_not_claim_the_handler_rejected_the_call() -> None:
    async def pending() -> None:
        await asyncio.Event().wait()

    with RPCServer(SimpleNamespace(hold=pending)) as server:
        response = await asyncio.wait_for(
            server._process_request(
                RPCRequest("1", method_name="hold", args=(), kwargs={}, timeout=0.01)
            ),
            2,
        )
        assert isinstance(response.error, RPCTimeout)
        assert response.error.cause is None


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
    worker = RpcWorker(num_workers=2)
    commands = []
    original = RPCServer._put_response
    reading, preparing = threading.Event(), threading.Event()

    def shutdown(self: BaseWorker) -> None:
        preparing.set()
        if not retryable:
            assert reading.wait(5)

    async def put(server: RPCServer, req: RPCRequest, response: RPCResponse) -> None:
        if req.method_name == "fetch_kv_cache_capacity_async":
            reading.set()
            await asyncio.wait_for(server._shutdown_event.wait(), 5)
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
    monkeypatch.setattr(BaseWorker, "shutdown", shutdown)
    monkeypatch.setattr(worker, "fetch_kv_cache_capacity", lambda: {"blocks": 17})
    monkeypatch.setattr(RPCServer, "_put_response", put)
    with _rank_zero(worker, False, monkeypatch) as (client, rank):
        client.setup_engine().remote(timeout=5)
        reply = client._control_future("shutdown", timeout=5)
        if not retryable:
            assert preparing.wait(5)
            capacity = client.fetch_kv_cache_capacity_async().remote_future(timeout=5)
            with pytest.raises(RPCError, match="Failed to send"):
                reply.result(timeout=5)
            assert json.loads(capacity.result(timeout=5)) == {"blocks": 17}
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


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_wire_shutdown_rejects_next_call_without_sending(
    streaming: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    busy, queued = threading.Event(), threading.Event()

    async def hold() -> None:
        busy.set()
        await asyncio.Event().wait()

    with RPCServer(SimpleNamespace(hold=hold), num_workers=1) as server:
        server.bind(get_unique_ipc_addr())
        server.start()
        with RPCClient(server.address, hmac_key=server.hmac_key) as client:
            sent = []
            put = client._client_socket.put_async

            async def send(req: RPCRequest) -> None:
                await put(req)
                sent.append(req.method_name)
                if req.method_name == "queued":
                    queued.set()

            monkeypatch.setattr(client._client_socket, "put_async", send)
            await client.hold().remote_async(need_response=False)
            assert await asyncio.to_thread(busy.wait, 3)
            call = client.queued()
            pending = asyncio.ensure_future(
                call.remote_streaming(timeout=5).__anext__()
                if streaming
                else call.remote_async(timeout=5)
            )
            assert await asyncio.to_thread(queued.wait, 3)
            # The caller cannot consume its reply until shutdown returns.
            server.shutdown()
            with pytest.raises(RPCCancelled):
                await pending
            with pytest.raises(RPCNotSent):
                client.echo().remote(timeout=2)
            assert sent == ["hold", "queued"]


@pytest.mark.asyncio
async def test_drain_releases_queued_exports_after_a_reply_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    worker = RpcWorker()
    server = RPCServer(worker)
    server._requests = asyncio.Queue()
    server._CONTROL_SEND_TIMEOUT = 0.1
    started = asyncio.Event()

    async def blocked(*args: object) -> None:
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "_send_response", blocked)
    server._requests.put_nowait(RPCRequest("first", method_name="echo", args=(), kwargs={}))
    view = torch.zeros(1)
    handles = [SharedTensorContainer.from_tensor(view).dump_to_dict() for _ in range(3)]
    # The legacy handoff repeats one untagged export in a separate dictionary.
    handles[0].pop("trtllm_export_id")
    request = GenerationRequest(
        [1],
        SamplingParams(max_tokens=1),
        multimodal_params=MultimodalParams(multimodal_data={"multimodal_embedding": handles}),
        disaggregated_params=DisaggregatedParams(
            multimodal_embedding_handles=[dict(handles[0]), dict(handles[1])]
        ),
    )
    server._requests.put_nowait(
        RPCRequest("later", method_name="submit", args=(request,), kwargs={}, need_response=False)
    )
    release = Mock(wraps=SharedTensorContainer.release_dict)
    monkeypatch.setattr(SharedTensorContainer, "release_dict", release)
    await asyncio.wait_for(server._drain_pending_requests(), 3)
    assert started.is_set() and server._requests.empty()
    assert release.call_count == 3
    assert request.disaggregated_params.multimodal_embedding_handles is None


@pytest.mark.asyncio
async def test_cancelled_waiter_releases_only_unstarted_submits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = RpcWorker()
    entered, resume = threading.Event(), threading.Event()
    started, released = [], []

    def submit(value: str) -> None:
        started.append(value)
        entered.set()
        assert resume.wait(5)

    monkeypatch.setattr(worker, "submit", submit)
    monkeypatch.setattr(worker, "_discard_submit", released.append)
    with RPCServer(worker, num_workers=1, async_run_task=True) as server:

        def dispatch(value: str) -> asyncio.Task:
            req = RPCRequest(value, method_name="submit", args=(value,), kwargs={}, timeout=5)
            return asyncio.create_task(server._process_request(req))

        try:
            running = dispatch("running")
            assert await asyncio.to_thread(entered.wait, 3)
            queued = dispatch("queued")
            await asyncio.sleep(0)
            for task in (running, queued):
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        finally:
            resume.set()
            assert isinstance(server._executor, ThreadPoolExecutor)
            server._executor.shutdown()
    assert started == ["running"]
    assert released == ["queued"]


def test_only_unaliased_int32_encoder_lists_can_be_compacted() -> None:
    def rpc(tokens: list, *, alias: bool = False) -> RPCRequest:
        request = GenerationRequest(
            [1], SamplingParams(max_tokens=1), encoder_input_token_ids=tokens
        )
        if alias:
            request.multimodal_params = MultimodalParams(multimodal_data={"tokens": tokens})
        return pickle.loads(
            pickle.dumps(RPCRequest("1", method_name="submit", args=(request,), kwargs={}))
        )

    values = [-(1 << 31), 1234, (1 << 31) - 1]
    with RPCServer(RpcWorker()) as server:
        server._requests = asyncio.Queue()
        first, waiting = rpc(values), rpc(values)
        server._queue_request(first)
        server._queue_request(waiting)
        assert first.args[0].encoder_input_token_ids == values
        assert server._requests.get_nowait() is first
        if sys.implementation.name == "cpython":
            assert waiting.args[0].encoder_input_token_ids is None
        assert server._unpack(server._requests.get_nowait()) is waiting
        assert type(waiting.args[0].encoder_input_token_ids) is list
        assert waiting.args[0].encoder_input_token_ids == values
    held = rpc(values)
    owner = held.args[0]
    assert RpcWorker._rpc_compact_request(held) is None
    assert owner.encoder_input_token_ids == values
    aliased = rpc(values, alias=True)
    assert RpcWorker._rpc_compact_request(aliased) is None
    assert (
        aliased.args[0].encoder_input_token_ids
        is aliased.args[0].multimodal_params.multimodal_data["tokens"]
    )
    for invalid in ([True], [1 << 31], [1.0], [[1]]):
        req = rpc(invalid)
        assert RpcWorker._rpc_compact_request(req) is None
        assert req.args[0].encoder_input_token_ids == invalid


def test_capacity_and_transport_stop_during_collective_prepare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = RpcWorker()
    worker._rpc_shutdown_state = "running"
    worker._rpc_collective_shutdown = True
    worker.engine = SimpleNamespace(get_kv_cache_capacity=lambda: {"blocks": 17})
    entered, resume = threading.Event(), threading.Event()
    comm = Mock(allgather=lambda local: [local])
    monkeypatch.setattr(rpc_worker, "mpi_comm", lambda: comm)
    monkeypatch.setattr(rpc_worker, "mpi_rank", lambda: 0)
    monkeypatch.setattr(worker, "fetch_kv_cache_capacity", worker.engine.get_kv_cache_capacity)

    def shutdown(self: BaseWorker) -> None:
        entered.set()
        assert resume.wait(5)

    monkeypatch.setattr(BaseWorker, "shutdown", shutdown)
    with RPCServer(worker, num_workers=2) as server:
        server.bind(get_unique_ipc_addr())
        server.start()
        with RPCClient(server.address, hmac_key=server.hmac_key) as client:
            received = threading.Event()
            get = server._client_socket.get_async_noblock
            states = []
            check = worker._check_rpc_transport_shutdown

            async def receive(**kwargs: object) -> tuple:
                req, identity = await get(**kwargs)
                if req.method_name == "_rpc_shutdown":
                    received.set()
                return req, identity

            def check_stop() -> None:
                states.append(worker._rpc_shutdown_state)
                check()

            monkeypatch.setattr(server._client_socket, "get_async_noblock", receive)
            monkeypatch.setattr(worker, "_check_rpc_transport_shutdown", check_stop)
            prepare = client._control_future("shutdown", timeout=5)
            try:
                assert entered.wait(3)
                snapshot = client.fetch_kv_cache_capacity_async().remote(timeout=1)
                assert json.loads(snapshot) == {"blocks": 17}
                stop = client._rpc_shutdown().remote_future(timeout=5)
                assert received.wait(3)
            finally:
                resume.set()
            prepare.result(timeout=3)
            with pytest.raises(RPCError, match="before collective shutdown commits"):
                stop.result(timeout=3)
            assert states == ["ready"]
            client.commit_shutdown().remote(timeout=3)
            comm.bcast.assert_called_once_with("commit", root=0)


@pytest.mark.parametrize("registered", [False, True])
def test_local_stop_interrupts_blocked_remote_shutdown_reply(monkeypatch, registered):
    blocked = threading.Event()

    async def send(req, response):
        blocked.set()
        await asyncio.sleep(5)

    with RPCServer(RpcWorker() if registered else object(), num_workers=1) as server:
        server._CONTROL_SEND_TIMEOUT = 0.1
        monkeypatch.setattr(server, "_put_response", send)
        server.bind(get_unique_ipc_addr())
        server.start()
        with RPCClient(server.address, hmac_key=server.hmac_key) as client:
            client._rpc_shutdown().remote_future(timeout=6)
            assert blocked.wait(3)
            assert server._shutdown_event.is_set()
            closer = threading.Thread(target=server.shutdown, daemon=True)
            closer.start()
            closer.join(2)
            assert not closer.is_alive()
            assert server._server_thread is None


@pytest.mark.parametrize("explicit_pool", [False, True])
def test_control_starts_while_sync_handlers_occupy_pool(monkeypatch, explicit_pool):
    worker = RpcWorker()
    worker.engine = SimpleNamespace(device_id=3)
    active, release, closing = (threading.Event() for _ in range(3))
    device = threading.local()
    monkeypatch.setattr(rpc_worker.torch.cuda, "set_device", lambda n: setattr(device, "id", n))

    def block():
        active.set()
        assert release.wait(5)

    def close():
        assert device.id == 3
        closing.set()

    monkeypatch.setattr(worker, "shutdown", close)
    with RPCServer(worker, num_workers=1, async_run_task=explicit_pool) as server:
        server.register_function(block)
        server.bind(get_unique_ipc_addr())
        server.start()
        if not explicit_pool:
            server._loop.call_soon_threadsafe(
                server._loop.set_default_executor, ThreadPoolExecutor(max_workers=1)
            )
        with RPCClient(server.address, hmac_key=server.hmac_key) as client:
            busy = client.block().remote_future(timeout=6)
            try:
                assert active.wait(3)
                shutdown = client._control_future("shutdown", timeout=5)
                assert closing.wait(2)
                assert shutdown.result(timeout=2) is None
            finally:
                release.set()
            busy.result(timeout=2)


def test_rpc_worker_forwards_context_admission_guard(monkeypatch):
    from contextlib import nullcontext

    worker = RpcWorker()
    worker._rpc_shutdown_state = "running"
    guard = nullcontext()
    enqueue = Mock(return_value=11)
    monkeypatch.setattr(BaseWorker, "_enqueue_request", enqueue, raising=False)
    request = GenerationRequest([1], SamplingParams())
    assert worker._enqueue_request(request, enqueue_guard=guard) == 11
    enqueue.assert_called_once_with(request, None, enqueue_guard=guard)
