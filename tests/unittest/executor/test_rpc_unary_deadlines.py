# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unary RPCs keep the deadline and response on the caller loop."""

import asyncio
import gc
import threading
import time
import weakref
from unittest.mock import Mock

import pytest

from tensorrt_llm.executor.rpc import rpc_client
from tensorrt_llm.executor.rpc.rpc_client import RPCClient, RPCNotSent
from tensorrt_llm.executor.rpc.rpc_common import (
    RPCCancelled,
    RPCRequest,
    RPCResponse,
    RPCTimeout,
    get_unique_ipc_addr,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.asyncio
async def test_sent_and_queued_deadlines_run_while_reader_is_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    busy, resume = threading.Event(), threading.Event()
    sent = []
    with RPCClient(get_unique_ipc_addr(), hmac_key=b"test") as client:

        def block_reader() -> None:
            busy.set()
            assert resume.wait(5)

        async def send(request: RPCRequest) -> None:
            assert asyncio.get_running_loop() is client._loop
            sent.append(request.method_name)
            if request.method_name == "slow":
                # Block before task completion callbacks can report the send.
                client._loop.call_soon(block_reader)
            else:
                client._handle_regular_response(RPCResponse(request.request_id, result=7))

        monkeypatch.setattr(client._client_socket, "put_async", send)
        try:
            with pytest.raises(RPCTimeout):
                await asyncio.wait_for(client.slow().remote_async(timeout=0.1), 2)
            assert busy.is_set()
            payload = Mock()
            reference = weakref.ref(payload)
            with pytest.raises(RPCTimeout):
                await asyncio.wait_for(client.expired(payload).remote_async(timeout=0.01), 2)
            del payload
            gc.collect()
            assert reference() is None
            assert not client._pending_futures and not client._async_sends
        finally:
            resume.set()
        assert await client.echo().remote_async(timeout=2) == 7
        assert sent == ["slow", "echo"]


@pytest.mark.asyncio
async def test_reader_queue_delay_consumes_only_the_local_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with RPCClient(get_unique_ipc_addr(), hmac_key=b"test") as client:
        entered, resume = threading.Event(), threading.Event()
        requests = []
        clock = Mock(wraps=time)
        clock.monotonic.return_value = 10.0
        monkeypatch.setattr(rpc_client, "time", clock)

        def block_reader() -> None:
            entered.set()
            assert resume.wait(5)

        async def send(request: RPCRequest) -> None:
            requests.append(request)

        monkeypatch.setattr(client._client_socket, "put_async", send)
        client._loop.call_soon_threadsafe(block_reader)
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            pending = asyncio.create_task(client.slow().remote_async(timeout=60))
            await asyncio.sleep(0)
            assert client._pending_futures
            before_dispatch = time.time()
            clock.monotonic.return_value += 59.99
        finally:
            resume.set()
        with pytest.raises(RPCTimeout):
            await asyncio.wait_for(pending, 2)
        assert len(requests) == 1
        assert requests[0].timeout == 60
        assert requests[0].creation_timestamp <= before_dispatch


@pytest.mark.asyncio
async def test_admitted_send_owns_its_outcome_and_can_be_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sending, cancelled = threading.Event(), threading.Event()
    with RPCClient(get_unique_ipc_addr(), hmac_key=b"test") as client:
        expired = threading.Event()
        expire = client._expire_send

        def observe_expiry(key: str) -> None:
            expire(key)
            expired.set()

        monkeypatch.setattr(client, "_expire_send", observe_expiry)

        async def send(request: RPCRequest) -> None:
            if request.method_name == "block":
                sending.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            assert request.timeout == 0.1
            client._handle_regular_response(RPCResponse(request.request_id, result=7))
            # Hold the admitted send beyond the response timeout.
            assert await asyncio.to_thread(expired.wait, 2)
            raise ConnectionError("send failed")

        monkeypatch.setattr(client._client_socket, "put_async", send)
        with pytest.raises(ConnectionError, match="send failed"):
            await asyncio.wait_for(client.echo().remote_async(timeout=0.1), 2)
        task = asyncio.create_task(client.block().remote_async())
        try:
            assert await asyncio.to_thread(sending.wait, 2)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert await asyncio.to_thread(cancelled.wait, 2)
        assert not client._pending_futures and not client._async_sends


def test_closed_caller_does_not_need_a_reply_to_detach(monkeypatch: pytest.MonkeyPatch) -> None:
    with RPCClient(get_unique_ipc_addr(), hmac_key=b"test") as client:
        loop = asyncio.new_event_loop()
        sent = threading.Event()

        async def send(request: RPCRequest) -> None:
            sent.set()

        monkeypatch.setattr(client._client_socket, "put_async", send)
        call = client.missing().remote_async()

        async def start() -> None:
            call.send(None)
            assert await asyncio.to_thread(sent.wait, 2)
            assert client._pending_futures

        try:
            loop.run_until_complete(start())
            loop.close()
            checked = threading.Event()

            def check() -> None:
                client._reap_closed_callers()
                checked.set()

            client._loop.call_soon_threadsafe(check)
            assert checked.wait(3)
            assert not client._pending_futures and not client._async_sends
        finally:
            call.close()
            loop.close()


@pytest.mark.asyncio
async def test_reader_close_wakes_unary_send(monkeypatch: pytest.MonkeyPatch) -> None:
    with RPCClient(get_unique_ipc_addr(), hmac_key=b"test") as client:
        sending = threading.Event()

        async def send(request: RPCRequest) -> None:
            sending.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(client._client_socket, "put_async", send)
        task = asyncio.create_task(client.block().remote_async())
        assert await asyncio.to_thread(sending.wait, 2)
        await asyncio.to_thread(client.close)
        with pytest.raises(RPCCancelled, match="closed"):
            await asyncio.wait_for(task, 2)
        assert not client._pending_futures and not client._async_sends
        with pytest.raises(RPCNotSent):
            await client.echo().remote_async()
