# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Response delivery and cleanup while a regular RPC send is in flight."""

import asyncio
import concurrent.futures
import contextlib
import gc
import threading
import time
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import AsyncMock

import pytest

from tensorrt_llm.executor.rpc import rpc_client as rpc_client_module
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
    rpc_client._closing = False
    rpc_client._loop = None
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
        assert rpc_client._loop.is_closed()
        assert not rpc_client._loop_thread.is_alive()
        assert not asyncio.all_tasks(rpc_client._loop)
        with pytest.raises(RPCCancelled, match="RPC client closed"):
            await asyncio.wait_for(asyncio.wrap_future(result), timeout=1)
    finally:
        rpc_client.close()
        server.shutdown()


def test_close_releases_only_owned_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    socket_threads: list[threading.Thread] = []
    close_socket = rpc_client._client_socket.close

    def record_close() -> None:
        socket_threads.append(threading.current_thread())
        close_socket()

    monkeypatch.setattr(rpc_client._client_socket, "close", record_close)
    try:
        assert not rpc_client._executor._threads
        rpc_client.close()
        assert rpc_client._closed
        assert not rpc_client._loop_thread.is_alive()
        assert rpc_client._loop.is_closed()
        assert not asyncio.all_tasks(rpc_client._loop)
        assert socket_threads == [rpc_client._loop_thread]
        assert not rpc_client._executor._threads
        rpc_client.close()
        assert len(socket_threads) == 1
    finally:
        rpc_client.close()


@pytest.mark.parametrize("failure_site", ["socket", "reader"])
def test_initialization_failure_cleans_started_loop(
    monkeypatch: pytest.MonkeyPatch, failure_site: str
) -> None:
    error = RuntimeError("startup failed")
    captured: list[RPCClient] = []
    ensure_loop = RPCClient._ensure_event_loop
    start_reader = RPCClient._start_response_reader_eagerly

    def fail() -> NoReturn:
        raise error

    def start_and_inject(rpc_client: RPCClient) -> None:
        ensure_loop(rpc_client)
        captured.append(rpc_client)
        if failure_site == "socket":
            monkeypatch.setattr(rpc_client._client_socket, "setup_lazily", fail)
        else:

            def start_then_fail() -> NoReturn:
                start_reader(rpc_client)
                raise error

            monkeypatch.setattr(rpc_client, "_start_response_reader_eagerly", start_then_fail)

    monkeypatch.setattr(RPCClient, "_ensure_event_loop", start_and_inject)
    try:
        with pytest.raises(RuntimeError) as raised:
            RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
        assert raised.value is error
        assert len(captured) == 1
        assert captured[0]._closed
        assert captured[0]._loop.is_closed()
        assert not captured[0]._loop_thread.is_alive()
        assert not captured[0]._executor._threads
    finally:
        for rpc_client in captured:
            rpc_client.close()


def test_cleanup_error_surfaces_and_can_be_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    close_socket = rpc_client._client_socket.close
    attempts: list[threading.Thread] = []
    error = ConnectionError("socket close failed")

    def fail_once() -> None:
        attempts.append(threading.current_thread())
        if len(attempts) == 1:
            raise error
        close_socket()

    monkeypatch.setattr(rpc_client._client_socket, "close", fail_once)
    try:
        with pytest.raises(ConnectionError) as raised:
            rpc_client.close()
        assert raised.value is error
        assert not rpc_client._closed
        assert rpc_client._closing
        rpc_client.close()
        assert rpc_client._closed
        assert rpc_client._loop.is_closed()
        assert not rpc_client._loop_thread.is_alive()
        assert attempts == [rpc_client._loop_thread, rpc_client._loop_thread]
    finally:
        rpc_client.close()


def test_concurrent_close_confirms_one_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    start = threading.Barrier(3)
    close_socket = rpc_client._client_socket.close
    socket_threads: list[threading.Thread] = []

    def record_close() -> None:
        socket_threads.append(threading.current_thread())
        close_socket()

    def close_client() -> None:
        start.wait(timeout=3)
        rpc_client.close()
        assert not rpc_client._loop_thread.is_alive()
        assert rpc_client._loop.is_closed()

    monkeypatch.setattr(rpc_client._client_socket, "close", record_close)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as callers:
            closing = [callers.submit(close_client) for _ in range(2)]
            start.wait(timeout=3)
            for future in closing:
                future.result(timeout=3)
        assert rpc_client._closed
        assert socket_threads == [rpc_client._loop_thread]
    finally:
        rpc_client.close()


@pytest.mark.parametrize("blocked_owner", ["loop", "pool"])
def test_close_timeout_warns_abandons_and_is_retriable(
    monkeypatch: pytest.MonkeyPatch, blocked_owner: str
) -> None:
    monkeypatch.setattr(RPCClient, "_CLOSE_TIMEOUT_SECONDS", 0.05, raising=False)
    warnings: list[str] = []
    monkeypatch.setattr(
        rpc_client_module.logger, "warning", lambda msg, *a, **kw: warnings.append(msg)
    )
    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key", num_workers=1)
    abandoned = 0
    orig_abandon = rpc_client._client_socket.abandon_on_del

    def record_abandon() -> None:
        nonlocal abandoned
        abandoned += 1
        orig_abandon()

    monkeypatch.setattr(rpc_client._client_socket, "abandon_on_del", record_abandon)
    entered, release = threading.Event(), threading.Event()

    def block_owner() -> None:
        entered.set()
        assert release.wait(10)

    if blocked_owner == "loop":
        rpc_client._loop.call_soon_threadsafe(block_owner)
    else:
        rpc_client._executor.submit(block_owner)
    try:
        assert entered.wait(2)
        started = time.monotonic()
        rpc_client.close()
        assert time.monotonic() - started < 1
        assert not rpc_client._closed
        assert rpc_client._closing
        assert abandoned >= 1
        assert warnings
        with pytest.raises(RPCCancelled, match="RPC client closed"):
            rpc_client.method().remote()
        with pytest.raises(RPCCancelled, match="RPC client closed"):
            rpc_client.method().remote_future()
        rpc_client.close()
        assert not rpc_client._closed
    finally:
        release.set()
        monkeypatch.setattr(RPCClient, "_CLOSE_TIMEOUT_SECONDS", 3.0)
        rpc_client.close()
    assert rpc_client._closed
    assert rpc_client._loop.is_closed()
    assert not rpc_client._loop_thread.is_alive()
    assert all(not worker.is_alive() for worker in rpc_client._executor._threads)


@pytest.mark.parametrize("callback_owner", ["loop", "pool"])
def test_close_from_owned_callback_requires_external_confirmation(callback_owner: str) -> None:
    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    completed = threading.Event()
    errors: list[Exception] = []

    def close_in_callback() -> None:
        try:
            rpc_client.close()
        except RuntimeError as error:
            errors.append(error)
        finally:
            completed.set()

    try:
        if callback_owner == "loop":
            rpc_client._loop.call_soon_threadsafe(close_in_callback)
        else:
            rpc_client._executor.submit(close_in_callback)
        assert completed.wait(2)
        assert len(errors) == 1
        assert "external thread" in str(errors[0])
        assert not rpc_client._closed
        rpc_client.close()
        assert rpc_client._closed
        assert rpc_client._loop.is_closed()
        assert not rpc_client._loop_thread.is_alive()
        assert all(not worker.is_alive() for worker in rpc_client._executor._threads)
    finally:
        rpc_client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("hold_loop_past_close", [False, True])
async def test_external_loop_call_and_inline_close(
    monkeypatch: pytest.MonkeyPatch, streaming: bool, hold_loop_past_close: bool
) -> None:
    from tensorrt_llm.executor.rpc import rpc_client as rpc_client_module

    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    caller_loop = asyncio.get_running_loop()
    errors: list[dict[str, object]] = []
    previous_handler = caller_loop.get_exception_handler()
    caller_loop.set_exception_handler(lambda loop, context: errors.append(context))
    sending, cleaned = threading.Event(), threading.Event()
    loop_stalled, release_loop = threading.Event(), threading.Event()
    transport_loops: list[asyncio.AbstractEventLoop] = []
    socket_close_threads: list[threading.Thread] = []
    orig_socket_close = rpc_client._client_socket.close

    def tracked_socket_close() -> None:
        socket_close_threads.append(threading.current_thread())
        orig_socket_close()

    async def blocked_send(request: RPCRequest) -> None:
        transport_loops.append(asyncio.get_running_loop())
        sending.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    monkeypatch.setattr(rpc_client._client_socket, "put_async", blocked_send)
    monkeypatch.setattr(rpc_client._client_socket, "close", tracked_socket_close)
    orig_close_timeout = rpc_client._CLOSE_TIMEOUT_SECONDS
    if hold_loop_past_close:
        monkeypatch.setattr(rpc_client, "_CLOSE_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(rpc_client_module, "_CLOSE_CHECK_INTERVAL_SECONDS", 0.02)
    try:
        if streaming:
            stream = rpc_client.method().remote_streaming()
            call_task = asyncio.create_task(stream.__anext__())
        else:
            call_task = asyncio.create_task(rpc_client.method().remote_async())
        assert await asyncio.to_thread(sending.wait, 2)
        assert transport_loops == [rpc_client._loop]
        if hold_loop_past_close:

            def stall_owner_loop() -> None:
                loop_stalled.set()
                release_loop.wait(timeout=5.0)

            rpc_client._loop.call_soon_threadsafe(stall_owner_loop)
            assert await asyncio.to_thread(loop_stalled.wait, 2)
            rpc_client.close()
            # Loop is still stalled past close(); caller must exit before release.
            assert not rpc_client._closed
            assert not socket_close_threads
            with pytest.raises(RPCCancelled, match="RPC client closed"):
                await asyncio.wait_for(call_task, timeout=2)
            assert caller_loop.is_running()
            release_loop.set()
            monkeypatch.setattr(rpc_client, "_CLOSE_TIMEOUT_SECONDS", orig_close_timeout)
            rpc_client.close()
            assert cleaned.is_set()
            assert rpc_client._closed
            assert rpc_client._loop.is_closed()
            assert not rpc_client._loop_thread.is_alive()
            assert socket_close_threads == [rpc_client._loop_thread]
            assert not errors
        else:
            rpc_client.close()
            assert cleaned.is_set()
            assert rpc_client._closed
            assert rpc_client._loop.is_closed()
            assert not rpc_client._loop_thread.is_alive()
            with pytest.raises(RPCCancelled, match="RPC client closed"):
                await asyncio.wait_for(call_task, timeout=2)
            assert socket_close_threads == [rpc_client._loop_thread]
            assert caller_loop.is_running()
            assert not errors
    finally:
        release_loop.set()
        monkeypatch.setattr(rpc_client, "_CLOSE_TIMEOUT_SECONDS", orig_close_timeout)
        rpc_client.close()
        caller_loop.set_exception_handler(previous_handler)


def test_stalled_close_releases_sync_and_remote_future_callers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Synchronous remote() and pool-backed remote_future() callers exit on close() even if owner loop stalls."""
    from tensorrt_llm.executor.rpc import rpc_client as rpc_client_module

    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    orig_close_timeout = rpc_client._CLOSE_TIMEOUT_SECONDS
    orig_socket_close = rpc_client._client_socket.close
    socket_close_threads: list[threading.Thread] = []
    sending_count = 0
    both_sending = threading.Event()
    loop_stalled, release_loop = threading.Event(), threading.Event()

    def tracked_socket_close() -> None:
        socket_close_threads.append(threading.current_thread())
        orig_socket_close()

    async def blocked_send(request: RPCRequest) -> None:
        nonlocal sending_count
        sending_count += 1
        if sending_count == 2:
            both_sending.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(rpc_client._client_socket, "put_async", blocked_send)
    monkeypatch.setattr(rpc_client._client_socket, "close", tracked_socket_close)
    monkeypatch.setattr(rpc_client, "_CLOSE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(rpc_client_module, "_CLOSE_CHECK_INTERVAL_SECONDS", 0.02)

    sync_errors: list[BaseException] = []
    sync_done = threading.Event()

    def run_sync_call() -> None:
        try:
            rpc_client.method().remote(timeout=None)
        except BaseException as exc:
            sync_errors.append(exc)
        finally:
            sync_done.set()

    sync_thread = threading.Thread(target=run_sync_call, daemon=True)
    try:
        sync_thread.start()
        pool_future = rpc_client.method().remote_future(timeout=None)
        assert both_sending.wait(2)

        def stall_owner_loop() -> None:
            loop_stalled.set()
            release_loop.wait(timeout=5.0)

        rpc_client._loop.call_soon_threadsafe(stall_owner_loop)
        assert loop_stalled.wait(2)

        rpc_client.close()
        assert not rpc_client._closed
        assert not socket_close_threads

        # Both callers must exit with RPCCancelled BEFORE the owner loop is released.
        assert sync_done.wait(2)
        assert len(sync_errors) == 1
        assert isinstance(sync_errors[0], RPCCancelled)
        with pytest.raises(RPCCancelled, match="RPC client closed"):
            pool_future.result(timeout=2)
        assert not socket_close_threads

        release_loop.set()
        monkeypatch.setattr(rpc_client, "_CLOSE_TIMEOUT_SECONDS", orig_close_timeout)
        rpc_client.close()
        assert rpc_client._closed
        assert rpc_client._loop.is_closed()
        assert not rpc_client._loop_thread.is_alive()
        assert socket_close_threads == [rpc_client._loop_thread]
    finally:
        release_loop.set()
        monkeypatch.setattr(rpc_client, "_CLOSE_TIMEOUT_SECONDS", orig_close_timeout)
        rpc_client.close()
        sync_thread.join(timeout=2)


def test_send_rechecks_deadline_after_serialization_before_zmq_submit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slow serialization past the RPC deadline must not submit the frame to ZeroMQ."""
    from tensorrt_llm.executor.rpc import rpc_client as rpc_client_module
    from tensorrt_llm.executor.rpc.rpc_common import RPCTimeout

    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    loop_errors: list[dict[str, object]] = []
    previous_handler = rpc_client._loop.get_exception_handler()
    rpc_client._loop.set_exception_handler(lambda loop, context: loop_errors.append(context))

    now = [1000.0]
    scoped_time = SimpleNamespace(
        monotonic=lambda: now[0],
        time=time.time,
        sleep=time.sleep,
    )
    monkeypatch.setattr(rpc_client_module, "time", scoped_time)
    monkeypatch.setattr(rpc_client_module, "_CLOSE_CHECK_INTERVAL_SECONDS", 0.02)

    prepare_started, allow_prepare_finish = threading.Event(), threading.Event()
    caller_done = threading.Event()
    caller_errors: list[BaseException] = []
    send_frames: list[bytes] = []
    orig_prepare = rpc_client._client_socket._prepare_data

    def slow_prepare(obj: object) -> bytes:
        prepare_started.set()
        allow_prepare_finish.wait(timeout=5.0)
        return orig_prepare(obj)

    async def tracked_send_data_async(data: bytes, routing_id: object = None) -> None:
        send_frames.append(data)

    monkeypatch.setattr(rpc_client._client_socket, "_prepare_data", slow_prepare)
    monkeypatch.setattr(rpc_client._client_socket, "_send_data_async", tracked_send_data_async)

    def run_call() -> None:
        try:
            rpc_client.method().remote(timeout=0.5)
        except BaseException as exc:
            caller_errors.append(exc)
        finally:
            caller_done.set()

    caller_thread = threading.Thread(target=run_call, daemon=True)
    try:
        caller_thread.start()
        assert prepare_started.wait(2)
        assert send_frames == []

        # Advance only rpc_client's monotonic clock past the deadline while
        # serialization is paused on the owner loop.
        now[0] = 1001.0
        assert caller_done.wait(2)
        assert len(caller_errors) == 1
        assert isinstance(caller_errors[0], RPCTimeout)
        assert send_frames == []

        # Let serialization finish on the owner loop; before_send must reject submission
        # and the parent task must retrieve the child task exception cleanly.
        allow_prepare_finish.set()
        for _ in range(3):
            drained = threading.Event()
            rpc_client._loop.call_soon_threadsafe(drained.set)
            assert drained.wait(2)
        gc.collect()
        assert send_frames == []
        assert not rpc_client._pending_futures
        assert not rpc_client._sending_tasks
        assert loop_errors == []
    finally:
        allow_prepare_finish.set()
        caller_thread.join(timeout=2)
        monkeypatch.setattr(rpc_client_module, "time", time)
        rpc_client._loop.set_exception_handler(previous_handler)
        rpc_client.close()


@pytest.mark.asyncio
async def test_send_rechecks_cancel_event_after_serialization_without_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling remote_async(timeout=None) during serialization prevents ZeroMQ submit."""
    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    loop_errors: list[dict[str, object]] = []
    previous_handler = rpc_client._loop.get_exception_handler()
    rpc_client._loop.set_exception_handler(lambda loop, context: loop_errors.append(context))

    prepare_started, allow_prepare_finish = threading.Event(), threading.Event()
    send_frames: list[bytes] = []
    orig_prepare = rpc_client._client_socket._prepare_data

    def slow_prepare(obj: object) -> bytes:
        prepare_started.set()
        allow_prepare_finish.wait(timeout=5.0)
        return orig_prepare(obj)

    async def tracked_send_data_async(data: bytes, routing_id: object = None) -> None:
        send_frames.append(data)

    monkeypatch.setattr(rpc_client._client_socket, "_prepare_data", slow_prepare)
    monkeypatch.setattr(rpc_client._client_socket, "_send_data_async", tracked_send_data_async)

    caller_task = asyncio.create_task(rpc_client.method().remote_async(timeout=None))
    try:
        assert await asyncio.to_thread(prepare_started.wait, 2.0)
        assert send_frames == []

        # Cancel the caller with no deadline configured; cancel_event alone must stop send.
        caller_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller_task

        allow_prepare_finish.set()
        for _ in range(3):
            drained = threading.Event()
            rpc_client._loop.call_soon_threadsafe(drained.set)
            assert await asyncio.to_thread(drained.wait, 2.0)
        gc.collect()
        assert send_frames == []
        assert not rpc_client._pending_futures
        assert not rpc_client._sending_tasks
        assert loop_errors == []
    finally:
        allow_prepare_finish.set()
        if not caller_task.done():
            caller_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await caller_task
        rpc_client._loop.set_exception_handler(previous_handler)
        rpc_client.close()


@pytest.mark.asyncio
async def test_send_tracked_rechecks_deadline_while_stream_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_send_tracked() enforces deadline even while the streaming queue stays registered."""
    from tensorrt_llm.executor.rpc import rpc_client as rpc_client_module
    from tensorrt_llm.executor.rpc.rpc_common import RPCTimeout

    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    sent_requests: list[RPCRequest] = []
    now = [100.5]
    scoped_time = SimpleNamespace(
        monotonic=lambda: now[0],
        time=time.time,
        sleep=time.sleep,
    )
    monkeypatch.setattr(rpc_client_module, "time", scoped_time)

    async def record_send(request: RPCRequest) -> None:
        sent_requests.append(request)

    monkeypatch.setattr(rpc_client._client_socket, "put_async", record_send)
    try:
        req = RPCRequest(
            "stream-deadline-req",
            method_name="stream_method",
            args=(),
            kwargs={},
            need_response=True,
            timeout=1.0,
            is_streaming=True,
        )
        with rpc_client._streaming_queues_lock:
            rpc_client._streaming_queues[req.request_id] = object()  # type: ignore[assignment]

        # Live deadline with stream registered must permit put_async().
        fut_live = rpc_client._schedule_on_loop(
            rpc_client._send_tracked(req, deadline=101.0, timeout_message="expired")
        )
        await asyncio.wrap_future(fut_live)
        assert sent_requests == [req]

        # Expired deadline with stream STILL registered must block put_async().
        now[0] = 105.0
        fut_expired = rpc_client._schedule_on_loop(
            rpc_client._send_tracked(req, deadline=101.0, timeout_message="expired")
        )
        with pytest.raises(RPCTimeout, match="expired"):
            await asyncio.wrap_future(fut_expired)
        assert sent_requests == [req]
        assert req.request_id in rpc_client._streaming_queues
    finally:
        with rpc_client._streaming_queues_lock:
            rpc_client._streaming_queues.pop("stream-deadline-req", None)
        monkeypatch.setattr(rpc_client_module, "time", time)
        rpc_client.close()


@pytest.mark.asyncio
async def test_streaming_send_timeout_bounds_stalled_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """remote_streaming(timeout=...) raises RPCTimeout and does not send after loop resumes."""
    from tensorrt_llm.executor.rpc import rpc_client as rpc_client_module
    from tensorrt_llm.executor.rpc.rpc_common import RPCTimeout

    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    loop_stalled, release_loop = threading.Event(), threading.Event()
    sent_requests: list[RPCRequest] = []
    monkeypatch.setattr(rpc_client_module, "_CLOSE_CHECK_INTERVAL_SECONDS", 0.02)

    async def record_send(request: RPCRequest) -> None:
        sent_requests.append(request)

    monkeypatch.setattr(rpc_client._client_socket, "put_async", record_send)
    try:

        def stall_owner_loop() -> None:
            loop_stalled.set()
            release_loop.wait(timeout=5.0)

        rpc_client._loop.call_soon_threadsafe(stall_owner_loop)
        assert await asyncio.to_thread(loop_stalled.wait, 2)
        stream = rpc_client.method().remote_streaming(timeout=0.05)
        with pytest.raises(RPCTimeout, match="timed out"):
            await asyncio.wait_for(stream.__anext__(), timeout=2)
        assert sent_requests == []
        assert not rpc_client._streaming_queues

        # Release the stalled loop and drain queued callbacks; the expired
        # streaming request must not be transmitted onto the wire.
        release_loop.set()
        drained = threading.Event()
        rpc_client._loop.call_soon_threadsafe(drained.set)
        assert await asyncio.to_thread(drained.wait, 2)
        # Wait one more turn so any scheduled coroutine has run to completion.
        drained_twice = threading.Event()
        rpc_client._loop.call_soon_threadsafe(drained_twice.set)
        assert await asyncio.to_thread(drained_twice.wait, 2)
        assert sent_requests == []
    finally:
        release_loop.set()
        rpc_client.close()


@pytest.mark.asyncio
async def test_streaming_send_task_rechecks_deadline_after_create_task_stall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stalling the RPC loop after create_task() still prevents expired streaming put_async()."""
    from tensorrt_llm.executor.rpc import rpc_client as rpc_client_module
    from tensorrt_llm.executor.rpc.rpc_common import RPCTimeout

    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    task_created, release_loop = threading.Event(), threading.Event()
    sent_requests: list[RPCRequest] = []
    monkeypatch.setattr(rpc_client_module, "_CLOSE_CHECK_INTERVAL_SECONDS", 0.02)

    async def record_send(request: RPCRequest) -> None:
        sent_requests.append(request)

    orig_create_task = asyncio.create_task

    def stall_after_create_task(coro, *args, **kwargs):
        task = orig_create_task(coro, *args, **kwargs)
        if getattr(coro, "__qualname__", "").endswith("_send_tracked"):
            # Block the private loop synchronously right after the child task is
            # queued so it cannot begin until after caller timeout + unregistration.
            task_created.set()
            release_loop.wait(timeout=5.0)
        return task

    monkeypatch.setattr(rpc_client._client_socket, "put_async", record_send)
    monkeypatch.setattr(rpc_client_module.asyncio, "create_task", stall_after_create_task)
    try:
        stream = rpc_client.method().remote_streaming(timeout=0.05)
        with pytest.raises(RPCTimeout, match="timed out"):
            await asyncio.wait_for(stream.__anext__(), timeout=2)
        assert task_created.is_set()
        assert sent_requests == []
        assert not rpc_client._streaming_queues

        release_loop.set()
        for _ in range(3):
            drained = threading.Event()
            rpc_client._loop.call_soon_threadsafe(drained.set)
            assert await asyncio.to_thread(drained.wait, 2)
        assert sent_requests == []
    finally:
        release_loop.set()
        rpc_client.close()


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


def test_close_retry_schedules_close_on_loop_when_closing_set_before_loop_started() -> None:
    """If close() starts before _close_future is scheduled, retrying close() still tears down."""
    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    try:
        with rpc_client._call_lock:
            rpc_client._closing = True
            rpc_client._close_future = None
        rpc_client.close()
        assert rpc_client._closed
        assert rpc_client._loop.is_closed()
        assert not rpc_client._loop_thread.is_alive()
    finally:
        rpc_client.close()


@pytest.mark.parametrize("need_response", [True, False])
def test_rpc_timeout_bounds_blocked_put_async_send(need_response: bool) -> None:
    """Explicit RPC timeout cancels a blocked put_async() send and cleans up tracking state."""
    from tensorrt_llm.executor.rpc.rpc_common import RPCTimeout

    with RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key") as rpc_client:
        send_started = threading.Event()
        send_cancelled = threading.Event()

        async def blocked_put_async(request) -> None:
            del request
            send_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                send_cancelled.set()
                raise

        rpc_client._client_socket.put_async = blocked_put_async  # type: ignore[method-assign]

        t0 = time.monotonic()
        with pytest.raises(RPCTimeout, match="timed out"):
            rpc_client.shutdown().remote(timeout=0.05, need_response=need_response)
        assert time.monotonic() - t0 < 2.0
        assert send_started.is_set()
        assert send_cancelled.wait(timeout=2.0)
        # Flush one turn on the RPC loop so _call_async's finally block runs.
        assert rpc_client._loop is not None
        loop_flushed = threading.Event()
        rpc_client._loop.call_soon_threadsafe(loop_flushed.set)
        assert loop_flushed.wait(timeout=2.0)
        assert not rpc_client._sending_tasks
        assert not rpc_client._pending_futures


def test_close_rechecks_close_future_after_join_so_socket_closes_once() -> None:
    """If _on_loop_start schedules _close_on_loop while close() joins, socket closes only once."""
    rpc_client = RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key")
    close_calls = 0
    orig_close = rpc_client._client_socket.close

    def counted_close() -> None:
        nonlocal close_calls
        close_calls += 1
        orig_close()

    rpc_client._client_socket.close = counted_close  # type: ignore[method-assign]
    real_loop = rpc_client._loop
    real_thread = rpc_client._loop_thread
    assert real_loop is not None and real_thread is not None

    # Simulate close() observing _loop.is_running() == False initially, while the
    # loop actually starts and runs _close_on_loop() during thread join.
    orig_is_running = real_loop.is_running
    orig_join = real_thread.join

    def delayed_join(timeout=None) -> None:
        with rpc_client._call_lock:
            rpc_client._close_future = asyncio.run_coroutine_threadsafe(
                rpc_client._close_on_loop(), real_loop
            )
        orig_join(timeout=timeout)

    real_loop.is_running = lambda: False  # type: ignore[method-assign]
    real_thread.join = delayed_join  # type: ignore[method-assign]
    try:
        rpc_client.close()
        assert rpc_client._closed
        assert close_calls == 1
    finally:
        real_loop.is_running = orig_is_running  # type: ignore[method-assign]
        real_thread.join = orig_join  # type: ignore[method-assign]
        rpc_client.close()


@pytest.mark.asyncio
async def test_rpc_sync_and_external_async_timeout_bound_blocked_event_loop() -> None:
    """Both _call_sync and external-loop _call_async honor timeout when client loop is blocked."""
    entered = threading.Event()
    release = threading.Event()

    with RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key") as rpc_client:
        assert rpc_client._loop is not None

        def block_loop() -> None:
            entered.set()
            release.wait(timeout=3.0)

        rpc_client._loop.call_soon_threadsafe(block_loop)
        assert entered.wait(timeout=2.0)
        try:
            t0 = time.monotonic()
            with pytest.raises(RPCTimeout, match="timed out"):
                rpc_client._call_sync(
                    "shutdown",
                    __rpc_params=RPCParams(timeout=0.04, need_response=False),
                )
            assert time.monotonic() - t0 < 0.8

            t1 = time.monotonic()
            with pytest.raises(RPCTimeout, match="timed out"):
                await rpc_client._call_async(
                    "shutdown",
                    __rpc_params=RPCParams(timeout=0.04, need_response=False),
                )
            assert time.monotonic() - t1 < 0.8
        finally:
            release.set()


@pytest.mark.asyncio
async def test_fire_and_forget_timeout_bounds_send_without_setting_server_request_timeout(
    client: RPCClient,
) -> None:
    """Fire-and-forget RPCs keep RPCRequest.timeout=None while need_response=True preserves it."""
    sent_requests: list[object] = []

    async def record_put(request: object) -> None:
        sent_requests.append(request)
        if getattr(request, "need_response", False):
            entry = client._pending_futures.get(getattr(request, "request_id"))
            if entry is not None:
                fut, _ = entry
                if not fut.done():
                    fut.set_result("ok")

    client._client_socket.put_async = record_put  # type: ignore[method-assign]
    assert (
        await client._call_async(
            "shutdown",
            __rpc_params=RPCParams(timeout=30.0, need_response=False),
        )
        is None
    )
    assert (
        await client._call_async(
            "shutdown",
            __rpc_params=RPCParams(timeout=30.0, need_response=True),
        )
        == "ok"
    )
    assert len(sent_requests) == 2
    assert sent_requests[0].need_response is False
    assert sent_requests[0].timeout is None
    assert sent_requests[1].need_response is True
    assert sent_requests[1].timeout == 30.0


@pytest.mark.asyncio
async def test_external_loop_call_with_timeout_cancels_underlying_send_when_caller_cancelled() -> (
    None
):
    """Cancelling an external-loop RPC call with a timeout cancels the underlying send task."""
    send_started = threading.Event()
    send_cancelled = threading.Event()

    with RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key") as rpc_client:

        async def blocked_put_async(request) -> None:
            del request
            send_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                send_cancelled.set()
                raise

        rpc_client._client_socket.put_async = blocked_put_async  # type: ignore[method-assign]

        task = asyncio.create_task(
            rpc_client._call_async(
                "shutdown",
                __rpc_params=RPCParams(timeout=5.0, need_response=True),
            )
        )
        assert await asyncio.to_thread(send_started.wait, 2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(send_cancelled.wait, 2.0)
        assert rpc_client._loop is not None
        loop_flushed = threading.Event()
        rpc_client._loop.call_soon_threadsafe(loop_flushed.set)
        assert await asyncio.to_thread(loop_flushed.wait, 2.0)
        assert not rpc_client._sending_tasks
        assert not rpc_client._pending_futures


def test_handle_responses_isolates_shutdown_loop_from_live_loop_notifications() -> None:
    """A closed event loop in one response batch must not skip notifying live loops."""
    from types import SimpleNamespace

    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.llmapi.engine_client.rpc_proxy_mixin import RpcExecutorMixin
    from tensorrt_llm.llmapi.utils import AsyncQueue

    class _DummyMixin(RpcExecutorMixin):
        def __init__(self) -> None:
            self._results = {}
            self._admission_lock = threading.Lock()
            self._accepting_requests = True

    closed_loop = asyncio.new_event_loop()
    live_loop = asyncio.new_event_loop()
    live_ready = threading.Event()
    live_thread = threading.Thread(
        target=lambda: (
            asyncio.set_event_loop(live_loop),
            live_loop.call_soon(live_ready.set),
            live_loop.run_forever(),
        ),
        daemon=True,
    )
    live_thread.start()
    assert live_ready.wait(2.0)
    try:
        asyncio.set_event_loop(closed_loop)
        aq_dead = AsyncQueue()
        closed_loop.close()

        asyncio.set_event_loop(live_loop)
        aq_live = AsyncQueue()
        asyncio.set_event_loop(None)

        mixin = _DummyMixin()
        mixin._results[1] = SimpleNamespace(queue=aq_dead.sync_q)
        mixin._results[2] = SimpleNamespace(queue=aq_live.sync_q)

        waiter = asyncio.run_coroutine_threadsafe(aq_live.get(), live_loop)

        # Should not raise EventLoopShutdownError when notifying closed_loop.
        mixin.handle_responses([ErrorResponse(1, "err1", 1), ErrorResponse(2, "err2", 2)])

        got = waiter.result(timeout=2.0)
        assert isinstance(got, ErrorResponse)
        assert got.client_id == 2
        assert mixin._results == {}
    finally:
        asyncio.set_event_loop(None)
        if not closed_loop.is_closed():
            closed_loop.close()
        live_loop.call_soon_threadsafe(live_loop.stop)
        live_thread.join(timeout=2.0)
        live_loop.close()


def test_handle_responses_and_close_admission_never_enqueue_non_final_after_shutdown_error(
    monkeypatch,
) -> None:
    """Non-final responses must never land in a result queue after shutdown's terminal error."""
    import queue as py_queue
    from types import SimpleNamespace

    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.llmapi.engine_client import rpc_proxy_mixin as mixin_mod
    from tensorrt_llm.llmapi.engine_client.rpc_proxy_mixin import RpcExecutorMixin

    class _DummyMixin(RpcExecutorMixin):
        def __init__(self) -> None:
            self._results = {}
            self._admission_lock = threading.Lock()
            self._accepting_requests = True

    released: list[object] = []
    monkeypatch.setattr(
        mixin_mod, "release_undelivered_response", lambda resp: released.append(resp)
    )

    for _ in range(50):
        mixin = _DummyMixin()
        q: py_queue.Queue = py_queue.Queue()
        mixin._results[7] = SimpleNamespace(queue=q)
        non_final = SimpleNamespace(client_id=7, is_final=False)

        barrier = threading.Barrier(2)

        def deliver() -> None:
            barrier.wait()
            mixin.handle_responses([non_final])

        def close_adm() -> None:
            barrier.wait()
            mixin._close_request_admission("Executor shut down")

        t1 = threading.Thread(target=deliver)
        t2 = threading.Thread(target=close_adm)
        t1.start()
        t2.start()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)

        items = []
        while not q.empty():
            items.append(q.get_nowait())
        assert any(isinstance(it, ErrorResponse) for it in items)
        # Terminal ErrorResponse must always be the last item enqueued.
        assert isinstance(items[-1], ErrorResponse)
    # At least some iterations should see close_adm win and release undelivered responses.
    assert all(getattr(r, "client_id", None) == 7 for r in released)
