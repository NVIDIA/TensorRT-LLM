# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

import asyncio
import gc
import hashlib
import hmac
import pickle
import threading
import time
import weakref
from collections import UserDict
from collections.abc import Iterator
from queue import Empty
from threading import Thread
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import Mock

import pytest
import zmq

from tensorrt_llm.executor import ipc as ipc_module
from tensorrt_llm.executor.ipc import (
    SERVE_ENGINE_FRAME_MAGIC,
    RawServeEngineFrame,
    RequestSendCancelled,
    ZeroMqQueue,
)

pytestmark = pytest.mark.cpu_only


@pytest.fixture(params=[zmq.PAIR, zmq.ROUTER], ids=["pair", "router"])
def async_queue_pair(request: pytest.FixtureRequest) -> Iterator[tuple[ZeroMqQueue, ZeroMqQueue]]:
    """Provide real HMAC queues for single-frame and multipart receives.

    Args:
        request: Selects the receiving socket type.

    Yields:
        The receiving queue and its connected sender.
    """
    receiver = ZeroMqQueue(socket_type=request.param, is_server=True, is_async=True)
    sender = ZeroMqQueue(
        address=receiver.address,
        socket_type=zmq.PAIR if request.param == zmq.PAIR else zmq.DEALER,
        is_server=False,
        is_async=True,
    )
    try:
        receiver.setup_lazily()
        sender.setup_lazily()
        yield receiver, sender
    finally:
        for queue in (sender, receiver):
            queue.socket.setsockopt(zmq.LINGER, 0)
            queue.close()


class TestIpcBasics:
    """Test basic synchronous IPC operations."""

    def test_pair_socket_with_hmac(self):
        """Test PAIR socket with HMAC encryption."""
        # Create server
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=False,
            name="test_server",
            use_hmac_encryption=True,
        )

        # Create client with server's address
        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.PAIR,
            is_server=False,
            is_async=False,
            name="test_client",
            use_hmac_encryption=True,
        )

        try:
            # Test basic send/receive
            test_data = {"message": "hello", "value": 42}
            client.put(test_data)
            received = server.get()
            assert received == test_data

            # Test reverse direction
            response = {"status": "ok", "result": 100}
            server.put(response)
            received = client.get()
            assert received == response
        finally:
            client.close()
            server.close()

    def test_poll_timeout(self):
        """Test poll timeout behavior."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=False,
            name="test_poll_server",
            use_hmac_encryption=True,
        )

        try:
            # Poll should timeout when no data available
            start = time.time()
            result = server.poll(timeout=1)
            elapsed = time.time() - start
            assert result is False
            assert elapsed >= 1.0
            assert elapsed < 1.5  # Allow some margin
        finally:
            server.close()

    def test_poll_with_data(self):
        """Test poll returns True when data is available."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=False,
            name="test_poll_data_server",
            use_hmac_encryption=True,
        )

        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.PAIR,
            is_server=False,
            is_async=False,
            name="test_poll_data_client",
            use_hmac_encryption=True,
        )

        try:
            # Send data in background
            def send_data():
                time.sleep(0.1)  # Small delay
                client.put({"data": "test"})

            thread = Thread(target=send_data)
            thread.start()

            # Poll should return True
            result = server.poll(timeout=2)
            assert result is True

            # Verify data
            received = server.get()
            assert received == {"data": "test"}

            thread.join()
        finally:
            client.close()
            server.close()

    def test_router_socket_with_hmac(self):
        """Test ROUTER socket with HMAC encryption and identity tracking."""
        # Create ROUTER server
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.ROUTER,
            is_server=True,
            is_async=False,
            name="test_router_server",
            use_hmac_encryption=True,
        )

        # Create DEALER client
        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.DEALER,
            is_server=False,
            is_async=False,
            name="test_dealer_client",
            use_hmac_encryption=True,
        )

        try:
            # Client sends request
            request = {"action": "process", "data": [1, 2, 3]}
            client.put(request)

            # Server receives and tracks identity
            received = server.get()
            assert received == request

            # Server sends response (using stored identity)
            response = {"status": "done", "result": 6}
            server.put(response)

            # Client receives response
            received = client.get()
            assert received == response
        finally:
            client.close()
            server.close()

    def test_dealer_notify_with_retry(self):
        """Test DEALER socket notify_with_retry mechanism."""
        # Create ROUTER server
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.ROUTER,
            is_server=True,
            is_async=False,
            name="test_router_ack_server",
            use_hmac_encryption=True,
        )

        # Create DEALER client
        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.DEALER,
            is_server=False,
            is_async=False,
            name="test_dealer_ack_client",
            use_hmac_encryption=True,
        )

        try:
            # Server thread that acknowledges messages
            def server_ack():
                msg = server.get()
                assert msg == {"notify": "test"}
                # Send ACK
                server.put({"ack": True})

            thread = Thread(target=server_ack)
            thread.start()

            # Client sends with retry
            result = client.notify_with_retry({"notify": "test"}, max_retries=3, timeout=1)
            assert result is True

            thread.join()
        finally:
            client.close()
            server.close()

    def test_dealer_notify_with_retry_timeout(self):
        """Test DEALER socket notify_with_retry timeout behavior."""
        # Create ROUTER server (but don't respond)
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.ROUTER,
            is_server=True,
            is_async=False,
            name="test_router_no_ack_server",
            use_hmac_encryption=True,
        )

        # Create DEALER client
        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.DEALER,
            is_server=False,
            is_async=False,
            name="test_dealer_no_ack_client",
            use_hmac_encryption=True,
        )

        try:
            # Client sends but server doesn't acknowledge
            result = client.notify_with_retry({"notify": "test"}, max_retries=2, timeout=0.5)
            assert result is False
        finally:
            client.close()
            server.close()

    def test_hmac_key_generation(self):
        """Test that server generates HMAC key when encryption is enabled."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=False,
            name="test_hmac_gen",
            use_hmac_encryption=True,
        )

        try:
            # Server should have generated an HMAC key
            assert server.hmac_key is not None
            assert len(server.hmac_key) == 32
        finally:
            server.close()

    def test_hmac_validation_error_client_no_key(self):
        """Test that client without HMAC key raises ValueError when encryption enabled."""
        with pytest.raises(ValueError, match="Client must receive HMAC key"):
            ZeroMqQueue(
                address=("tcp://127.0.0.1:5555", None),  # No HMAC key
                socket_type=zmq.PAIR,
                is_server=False,
                is_async=False,
                name="test_client_no_key",
                use_hmac_encryption=True,  # But encryption enabled
            )

    def test_put_noblock_retry(self):
        """Test put_noblock with retry mechanism."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=False,
            name="test_noblock_server",
            use_hmac_encryption=True,
        )

        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.PAIR,
            is_server=False,
            is_async=False,
            name="test_noblock_client",
            use_hmac_encryption=True,
        )

        try:
            # Send with put_noblock
            test_data = {"nonblocking": True, "value": 123}
            client.put_noblock(test_data, retry=3, wait_time=0.001)

            # Should be able to receive
            received = server.get()
            assert received == test_data
        finally:
            client.close()
            server.close()

    def test_put_nowait_raises_without_peer(self):
        """A nonblocking PUSH send reports a missing peer immediately."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PUSH,
            is_server=True,
            is_async=False,
            name="test_nowait_server",
            use_hmac_encryption=True,
        )

        try:
            start_time = time.monotonic()
            with pytest.raises(zmq.Again):
                server.put_nowait({"message": "no peer"})
            assert time.monotonic() - start_time < 1.0
        finally:
            server.close()

    @pytest.mark.parametrize("closed", [False, True])
    def test_put_interruptible_cancelled_before_setup(self, closed: bool) -> None:
        """Cancellation must precede lazy setup, socket access, and pickling."""
        sender = ZeroMqQueue(address=("tcp://127.0.0.1:1", b"test-key"), is_server=False)
        should_stop = Mock(return_value=True)
        try:
            if closed:
                sender.close()
            with pytest.raises(RequestSendCancelled, match="cancelled before delivery"):
                sender.put_interruptible(lambda: None, should_stop)
            should_stop.assert_called_once_with()
            assert not sender._setup_done
            if not closed:
                assert sender.socket.getsockopt(zmq.SNDTIMEO) == -1
        finally:
            sender.close()

    def test_put_interruptible_cancelled_during_serialization(self, monkeypatch) -> None:
        sender = ZeroMqQueue(is_server=True)
        prepare = Mock(wraps=sender._prepare_data)
        send = Mock(side_effect=AssertionError("cancelled message sent"))
        monkeypatch.setattr(sender, "_prepare_data", prepare)
        monkeypatch.setattr(sender, "_send_data", send)
        try:
            with pytest.raises(RequestSendCancelled, match="cancelled before delivery"):
                sender.put_interruptible("message", lambda: prepare.called)
            prepare.assert_called_once_with("message")
            send.assert_not_called()
        finally:
            sender.close()

    def test_put_interruptible_no_peer_observes_stop_without_mutating_sndtimeo(self) -> None:
        """A real no-peer PUSH send enters POLLOUT, cancels promptly, and keeps SNDTIMEO=-1."""
        sender = ZeroMqQueue(socket_type=zmq.PUSH, is_server=True)
        sender.setup_lazily()
        stop = threading.Event()
        polled = threading.Event()
        poll_events: list[int] = []
        orig_poll = sender.socket.poll

        def tracked_poll(timeout: int | None = None, flags: int = zmq.POLLIN) -> int:
            poll_events.append(flags)
            res = orig_poll(timeout=timeout, flags=flags)
            if flags == zmq.POLLOUT:
                polled.set()
            return res

        sender.socket.poll = tracked_poll  # type: ignore[method-assign]

        def cancel_after_poll() -> None:
            try:
                polled.wait(timeout=1.5)
            finally:
                stop.set()

        canceller = threading.Thread(target=cancel_after_poll, daemon=True)
        canceller.start()
        try:
            t0 = time.monotonic()
            with pytest.raises(RequestSendCancelled, match="cancelled before delivery"):
                sender.put_interruptible({"message": "no peer"}, stop.is_set)
            assert time.monotonic() - t0 < 2.0
            assert polled.is_set()
            assert zmq.POLLOUT in poll_events
            assert sender.socket.getsockopt(zmq.SNDTIMEO) == -1
        finally:
            stop.set()
            canceller.join(timeout=2.0)
            sender.close()

    def test_send_raw_interruptible_delivers_and_cancels_without_peer(self) -> None:
        """send_raw_interruptible delivers to a peer and cancels promptly without one."""
        server = ZeroMqQueue(socket_type=zmq.PUSH, is_server=True, use_hmac_encryption=True)
        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.PULL,
            is_server=False,
            use_hmac_encryption=True,
            serve_engine_wire_enabled=True,
        )
        raw = server._sign_data(bytes([SERVE_ENGINE_FRAME_MAGIC, 1, 0, 0, 0, 0]) + b"hello")
        try:
            client.setup_lazily()
            server.send_raw_interruptible(raw, lambda: False)
            frame = client.get(timeout=2.0)
            assert isinstance(frame, RawServeEngineFrame)
            assert frame.data == raw
        finally:
            client.close()
            server.close()

        orphan = ZeroMqQueue(socket_type=zmq.PUSH, is_server=True, use_hmac_encryption=True)
        orphan.setup_lazily()
        stop = threading.Event()
        polled = threading.Event()
        poll_events: list[int] = []
        orig_poll = orphan.socket.poll

        def tracked_poll(timeout: int | None = None, flags: int = zmq.POLLIN) -> int:
            poll_events.append(flags)
            res = orig_poll(timeout=timeout, flags=flags)
            if flags == zmq.POLLOUT:
                polled.set()
            return res

        orphan.socket.poll = tracked_poll  # type: ignore[method-assign]

        def cancel_after_poll() -> None:
            try:
                polled.wait(timeout=1.5)
            finally:
                stop.set()

        canceller = threading.Thread(target=cancel_after_poll, daemon=True)
        canceller.start()
        try:
            t0 = time.monotonic()
            with pytest.raises(RequestSendCancelled, match="cancelled before delivery"):
                orphan.send_raw_interruptible(raw, stop.is_set)
            assert time.monotonic() - t0 < 2.0
            assert polled.is_set()
            assert zmq.POLLOUT in poll_events
            assert orphan.socket.getsockopt(zmq.SNDTIMEO) == -1
        finally:
            stop.set()
            canceller.join(timeout=2.0)
            orphan.close()

    @pytest.mark.parametrize(
        ("recv_timeout", "timeout_ms"), [(None, -1), (0, 0), (0.0001, 1), (0.0011, 2)]
    )
    def test_recv_timeout_socket_option(self, recv_timeout: float | None, timeout_ms: int) -> None:
        """Keep blocking/zero semantics and round positive fractional milliseconds up."""
        receiver = ZeroMqQueue(is_server=True, recv_timeout=recv_timeout)
        try:
            assert receiver.socket is not None
            assert receiver.socket.getsockopt(zmq.RCVTIMEO) == timeout_ms
            if recv_timeout is not None:
                with pytest.raises(Empty):
                    receiver.get()
        finally:
            receiver.close()

    def test_recv_timeout_rejects_negative_values(self) -> None:
        """A negative timeout must not select ZeroMQ's infinite-wait convention."""
        with pytest.raises(ValueError, match="recv_timeout must be non-negative"):
            ZeroMqQueue(is_server=True, recv_timeout=-0.0001)

    @staticmethod
    def _orphaned_sender(linger_ms: int | None = None) -> ZeroMqQueue:
        """Build a PUSH queue whose only message is queued for a peer that has exited.

        The receiver that provides the address is closed before the sender
        connects, so no connection ever accepts the message.

        Args:
            linger_ms: LINGER to set on the sender before returning it, or None to
                keep zmq's default.

        Returns:
            The sender, still open, with one undeliverable message queued.
        """
        receiver = ZeroMqQueue(
            socket_type=zmq.PULL, is_server=True, is_async=False, name="test_exited_receiver"
        )
        address = receiver.address
        receiver.socket.setsockopt(zmq.LINGER, 0)
        receiver.close()
        sender = ZeroMqQueue(
            address=address,
            socket_type=zmq.PUSH,
            is_server=False,
            is_async=False,
            name="test_orphaned_sender",
        )
        sender.put({"message": "undeliverable"})
        if linger_ms is not None:
            sender.socket.setsockopt(zmq.LINGER, linger_ms)
        return sender

    @staticmethod
    def _close_within(queue: ZeroMqQueue, timeout: float) -> float:
        """Close a queue on a watchdog thread, so a blocking close() fails the test.

        Args:
            queue: The queue to close.
            timeout: Seconds to wait for close() to return.

        Returns:
            The seconds close() took.
        """
        errors = []

        def close() -> None:
            try:
                queue.close()
            except Exception as error:  # Re-raised on the test thread below.
                errors.append(error)

        start_time = time.monotonic()
        closer = Thread(target=close, daemon=True)
        closer.start()
        closer.join(timeout=timeout)
        elapsed = time.monotonic() - start_time
        assert not closer.is_alive(), f"close() still blocked after {timeout}s"
        if errors:
            raise errors[0]
        return elapsed

    def test_close_does_not_wait_forever_for_an_exited_peer(self):
        """close() returns while a queued message waits for a peer that is gone."""
        self._close_within(self._orphaned_sender(), timeout=10)

    def test_close_keeps_an_explicit_linger(self):
        """A LINGER chosen by the caller is not replaced by the close default."""
        assert self._close_within(self._orphaned_sender(linger_ms=0), timeout=10) < 0.5


class TestIpcAsyncBasics:
    """Test asynchronous IPC operations."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("delivery", ["ready", "delayed", "stale-ready"])
    async def test_get_async_noblock_releases_payload_without_gc(
        self,
        async_queue_pair: tuple[ZeroMqQueue, ZeroMqQueue],
        monkeypatch: pytest.MonkeyPatch,
        delivery: Literal["ready", "delayed", "stale-ready"],
    ) -> None:
        """Release received payloads by refcount, including after a real Again.

        Args:
            async_queue_pair: Real receiver and sender using HMAC.
            monkeypatch: Overrides only readiness for the stale-event case.
            delivery: Whether input is ready, delayed, or follows stale readiness.
        """
        receiver, sender = async_queue_pair
        real_get = zmq.asyncio.Socket.get
        inject_readiness = False
        stale_reads = 0

        def get_events(socket: zmq.asyncio.Socket, option: int) -> int | bytes:
            """Report one stale POLLIN while leaving recv and its Future real.

            Args:
                socket: Socket whose option is being queried.
                option: Requested ZeroMQ socket option.

            Returns:
                Injected readiness once, or the real socket option value.
            """
            nonlocal inject_readiness, stale_reads
            if socket is receiver.socket and option == zmq.EVENTS and inject_readiness:
                inject_readiness = False
                stale_reads += 1
                return zmq.POLLIN
            return real_get(socket, option)

        if delivery == "stale-ready":
            monkeypatch.setattr(zmq.asyncio.Socket, "get", get_events)

        gc_was_enabled = gc.isenabled()
        gc.disable()
        send_task = None
        try:
            for index in range(3):
                payload = UserDict(index=index)

                async def send_delayed() -> None:
                    """Let the receive reach its empty-socket wait before sending."""
                    await asyncio.sleep(0)
                    await sender.put_async(payload)

                if delivery == "ready":
                    await sender.put_async(payload)
                    assert await receiver.socket.poll(timeout=2000, flags=zmq.POLLIN)
                else:
                    inject_readiness = delivery == "stale-ready"
                    send_task = asyncio.create_task(send_delayed())

                received, identity = await receiver.get_async_noblock(
                    timeout=0 if delivery == "ready" else 2, return_identity=True
                )
                if send_task is not None:
                    await send_task
                assert received == payload
                if receiver.socket_type == zmq.ROUTER:
                    assert identity == receiver._last_identity and identity is not None
                else:
                    assert identity is None
                received_ref = weakref.ref(received)
                del received
                assert received_ref() is None
            if delivery == "stale-ready":
                assert stale_reads == 3
        finally:
            if send_task is not None:
                send_task.cancel()
                await asyncio.gather(send_task, return_exceptions=True)
            if gc_was_enabled:
                gc.enable()
            gc.collect()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("interruption", ["timeout", "cancel"])
    async def test_get_async_noblock_after_interruption(
        self,
        async_queue_pair: tuple[ZeroMqQueue, ZeroMqQueue],
        interruption: Literal["timeout", "cancel"],
    ) -> None:
        """Keep the next message available after a receive stops waiting.

        Args:
            async_queue_pair: Real receiver and sender using HMAC.
            interruption: Whether the first empty receive times out or is cancelled.
        """
        receiver, sender = async_queue_pair
        if interruption == "timeout":
            with pytest.raises(asyncio.TimeoutError):
                await receiver.get_async_noblock(timeout=0.01)
        else:
            receive_task = asyncio.create_task(receiver.get_async_noblock(timeout=2))
            try:
                await asyncio.sleep(0)
                assert not receive_task.done()
                receive_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await receive_task
            finally:
                receive_task.cancel()
                await asyncio.gather(receive_task, return_exceptions=True)

        await sender.put_async({"after": interruption})
        assert await receiver.get_async_noblock(timeout=2) == {"after": interruption}
        with pytest.raises(asyncio.TimeoutError):
            await receiver.get_async_noblock(timeout=0)

    @pytest.mark.asyncio
    async def test_get_async_noblock_stale_readiness_respects_timeout(
        self,
        async_queue_pair: tuple[ZeroMqQueue, ZeroMqQueue],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Bound retries when POLLIN remains stale after the deadline.

        Args:
            async_queue_pair: Real receiver and sender using HMAC.
            monkeypatch: Forces stale readiness without replacing receives.
        """
        receiver, _ = async_queue_pair
        real_get = zmq.asyncio.Socket.get
        readiness_reads = 0

        def get_events(socket: zmq.asyncio.Socket, option: int) -> int | bytes:
            """Cap stale readiness checks so a broken loop cannot hang the test.

            Args:
                socket: Socket whose option is being queried.
                option: Requested ZeroMQ socket option.

            Returns:
                Stale readiness for the receiver, or the real socket option value.

            Raises:
                AssertionError: If receive keeps retrying past its deadline.
            """
            nonlocal readiness_reads
            if socket is receiver.socket and option == zmq.EVENTS:
                readiness_reads += 1
                assert readiness_reads <= 16, "receive ignored its deadline after zmq.Again"
                return zmq.POLLIN
            return real_get(socket, option)

        monkeypatch.setattr(zmq.asyncio.Socket, "get", get_events)
        with pytest.raises(asyncio.TimeoutError):
            await receiver.get_async_noblock(timeout=0)

    @pytest.mark.asyncio
    async def test_async_pair_with_hmac(self):
        """Test async PAIR socket with HMAC encryption."""
        # Create async server
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=True,
            name="async_server",
            use_hmac_encryption=True,
        )

        # Create async client
        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.PAIR,
            is_server=False,
            is_async=True,
            name="async_client",
            use_hmac_encryption=True,
        )

        try:
            # Test async send/receive
            test_data = {"async": True, "value": 999}
            await client.put_async(test_data)
            received = await server.get_async()
            assert received == test_data

            # Test reverse direction
            response = {"status": "async_ok"}
            await server.put_async(response)
            received = await client.get_async()
            assert received == response
        finally:
            client.close()
            server.close()

    @pytest.mark.asyncio
    async def test_async_router_with_identity(self):
        """Test async ROUTER socket with identity handling."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.ROUTER,
            is_server=True,
            is_async=True,
            name="async_router_server",
            use_hmac_encryption=True,
        )

        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.DEALER,
            is_server=False,
            is_async=True,
            name="async_dealer_client",
            use_hmac_encryption=True,
        )

        try:
            # Client sends async request
            request = {"async_request": "process"}
            await client.put_async(request)

            # Server receives with identity
            received = await server.get_async()
            assert received == request

            # Server replies
            response = {"async_response": "completed"}
            await server.put_async(response)

            # Client receives
            received = await client.get_async()
            assert received == response
        finally:
            client.close()
            server.close()

    @pytest.mark.asyncio
    async def test_get_async_noblock_timeout(self):
        """Test get_async_noblock timeout expiration."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=True,
            name="async_timeout_server",
            use_hmac_encryption=True,
        )

        try:
            # Should timeout when no data available
            with pytest.raises(asyncio.TimeoutError):
                await server.get_async_noblock(timeout=0.5)
        finally:
            server.close()

    @pytest.mark.asyncio
    async def test_get_async_noblock_success(self):
        """Test get_async_noblock successful receive before timeout."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=True,
            name="async_noblock_server",
            use_hmac_encryption=True,
        )

        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.PAIR,
            is_server=False,
            is_async=True,
            name="async_noblock_client",
            use_hmac_encryption=True,
        )

        try:
            # Send data in background
            async def send_delayed():
                await asyncio.sleep(0.1)
                await client.put_async({"delayed": True})

            send_task = asyncio.create_task(send_delayed())

            # Should receive before timeout
            received = await server.get_async_noblock(timeout=2.0)
            assert received == {"delayed": True}

            await send_task
        finally:
            client.close()
            server.close()

    @pytest.mark.asyncio
    async def test_put_async_noblock(self):
        """Test put_async_noblock with NOBLOCK flag."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=True,
            name="async_put_noblock_server",
            use_hmac_encryption=True,
        )

        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.PAIR,
            is_server=False,
            is_async=True,
            name="async_put_noblock_client",
            use_hmac_encryption=True,
        )

        try:
            # Send with noblock
            test_data = {"noblock_async": True}
            await client.put_async_noblock(test_data)

            # Should be able to receive
            received = await server.get_async()
            assert received == test_data
        finally:
            client.close()
            server.close()

    @pytest.mark.asyncio
    async def test_async_router_get_noblock(self):
        """Test get_async_noblock on ROUTER socket (handling multipart)."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.ROUTER,
            is_server=True,
            is_async=True,
            name="async_router_noblock_server",
            use_hmac_encryption=True,
        )

        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.DEALER,
            is_server=False,
            is_async=True,
            name="async_dealer_noblock_client",
            use_hmac_encryption=True,
        )

        try:
            # Client sends async request
            request = {"noblock_request": "test"}

            # Send with small delay to ensure we test the polling/waiting
            async def send_delayed():
                await asyncio.sleep(0.1)
                await client.put_async(request)

            send_task = asyncio.create_task(send_delayed())

            # Server receives using get_async_noblock
            # This exercises the ROUTER specific recv_multipart path
            received = await server.get_async_noblock(timeout=2.0)
            assert received == request

            # Ensure identity was captured so we can reply
            assert server._last_identity is not None

            # Server replies
            response = {"noblock_response": "done"}
            await server.put_async(response)

            # Client receives
            received = await client.get_async()
            assert received == response

            await send_task
        finally:
            client.close()
            server.close()


class TestIpcPressureTest:
    """Test performance and load handling."""

    def test_high_frequency_small_messages(self):
        """Test sending many small messages rapidly."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=False,
            name="pressure_server",
            use_hmac_encryption=True,
        )

        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.PAIR,
            is_server=False,
            is_async=False,
            name="pressure_client",
            use_hmac_encryption=True,
        )

        num_messages = 10000

        try:
            # Send many small messages
            def sender():
                for i in range(num_messages):
                    client.put({"id": i, "data": f"msg_{i}"})

            # Receive in parallel
            def receiver():
                received_count = 0
                for i in range(num_messages):
                    msg = server.get()
                    assert msg["id"] == i
                    assert msg["data"] == f"msg_{i}"
                    received_count += 1
                return received_count

            send_thread = Thread(target=sender)
            start_time = time.time()

            send_thread.start()
            count = receiver()
            send_thread.join()

            elapsed = time.time() - start_time

            # Verify all messages received
            assert count == num_messages
            print(
                f"\nHigh frequency test: {num_messages} messages in {elapsed:.2f}s "
                f"({num_messages / elapsed:.0f} msg/s)"
            )
        finally:
            client.close()
            server.close()

    def test_large_message_size(self):
        """Test sending large messages with HMAC encryption."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=False,
            name="large_msg_server",
            use_hmac_encryption=True,
        )

        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.PAIR,
            is_server=False,
            is_async=False,
            name="large_msg_client",
            use_hmac_encryption=True,
        )

        num_messages = 100
        message_size = 1024 * 1024  # 1 MB

        try:
            start_time = time.time()

            for i in range(num_messages):
                # Create large message (1 MB of data)
                large_data = {"id": i, "payload": "x" * message_size}
                client.put(large_data)

                received = server.get()
                assert received["id"] == i
                assert len(received["payload"]) == message_size

            elapsed = time.time() - start_time
            total_mb = (num_messages * message_size) / (1024 * 1024)

            print(
                f"\nLarge message test: {num_messages} x 1MB messages in {elapsed:.2f}s "
                f"({total_mb / elapsed:.1f} MB/s)"
            )
        finally:
            client.close()
            server.close()

    @pytest.mark.asyncio
    async def test_concurrent_async_access(self):
        """Test multiple async coroutines sending/receiving simultaneously."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=True,
            name="concurrent_server",
            use_hmac_encryption=True,
        )

        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.PAIR,
            is_server=False,
            is_async=True,
            name="concurrent_client",
            use_hmac_encryption=True,
        )

        num_messages = 1000

        try:
            # Sender coroutine
            async def sender():
                for i in range(num_messages):
                    await client.put_async({"id": i, "data": f"concurrent_{i}"})
                    if i % 100 == 0:
                        await asyncio.sleep(0.001)  # Small yield

            # Receiver coroutine
            async def receiver():
                received_ids = set()
                for _ in range(num_messages):
                    msg = await server.get_async()
                    received_ids.add(msg["id"])
                return received_ids

            # Run concurrently
            start_time = time.time()
            sender_task = asyncio.create_task(sender())
            receiver_task = asyncio.create_task(receiver())

            received_ids = await receiver_task
            await sender_task
            elapsed = time.time() - start_time

            # Verify all messages received
            assert len(received_ids) == num_messages
            assert received_ids == set(range(num_messages))

            print(f"\nConcurrent async test: {num_messages} messages in {elapsed:.2f}s")
        finally:
            client.close()
            server.close()

    def test_router_socket_multiple_requests(self):
        """Test ROUTER socket handling multiple sequential requests."""
        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.ROUTER,
            is_server=True,
            is_async=False,
            name="router_load_server",
            use_hmac_encryption=True,
        )

        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.DEALER,
            is_server=False,
            is_async=False,
            name="dealer_load_client",
            use_hmac_encryption=True,
        )

        num_requests = 1000

        try:
            start_time = time.time()

            for i in range(num_requests):
                # Client sends request
                client.put({"request_id": i, "action": "process"})

                # Server receives
                request = server.get()
                assert request["request_id"] == i

                # Server responds
                server.put({"request_id": i, "result": i * 2})

                # Client receives response
                response = client.get()
                assert response["request_id"] == i
                assert response["result"] == i * 2

            elapsed = time.time() - start_time

            print(
                f"\nROUTER socket test: {num_requests} round-trips in {elapsed:.2f}s "
                f"({num_requests / elapsed:.0f} req/s)"
            )
        finally:
            client.close()
            server.close()


class TestIpcInvalidFrameHandling:
    """Test invalid-frame and multipart-arity handling in ZeroMqQueue."""

    @staticmethod
    def _track_hmac_rejections(queue: ZeroMqQueue) -> list[int]:
        rejected = [0]
        orig_verify = queue._verify_hmac

        def tracked_verify(data: bytes | memoryview, actual_hmac: bytes | memoryview) -> bool:
            ok = orig_verify(data, actual_hmac)
            if not ok:
                rejected[0] += 1
            return ok

        queue._verify_hmac = tracked_verify
        return rejected

    @staticmethod
    def _make_preloaded_pull(
        name: str,
        *,
        is_async: bool = False,
        recv_timeout: float | None = None,
        socket_options: dict[int, int] | None = None,
    ) -> tuple[ZeroMqQueue, zmq.Socket]:
        """Create a PULL queue with a same-context inproc PUSH for sleep-free preloading."""
        endpoint = f"inproc://{name}"
        server = ZeroMqQueue(
            address=(endpoint, None),
            socket_type=zmq.PULL,
            is_server=True,
            is_async=is_async,
            recv_timeout=recv_timeout,
            socket_options=socket_options,
            name=name,
        )
        server.setup_lazily()
        pusher = server.context.socket(zmq.PUSH)
        pusher.setsockopt(zmq.LINGER, 0)
        pusher.set_hwm(0)
        pusher.connect(endpoint)
        return server, pusher

    class _ScheduledArrivalClock:
        """Shared fake clock that delivers one valid record at a fixed arrival time."""

        def __init__(
            self,
            server: ZeroMqQueue,
            push: zmq.Socket,
            payload: dict[str, Any],
            *,
            start: float = 100.0,
            arrival_at: float = 100.3,
        ) -> None:
            self.now = start
            self._push = push
            self._frame = server._prepare_data(payload)
            self._arrival_at = arrival_at
            self.delivered = False
            self.discarded = False

        def deliver_if_due(self) -> bool:
            if not self.delivered and self.now >= self._arrival_at:
                zmq.Socket.send(self._push, self._frame)
                self.delivered = True
            return self.delivered

        def advance_to(self, target: float) -> bool:
            if target > self.now:
                self.now = target
            return self.deliver_if_due()

        def poll_step(self, timeout_ms: int | None, *, resume_at: float | None = None) -> int:
            if self.delivered:
                return zmq.POLLIN
            if timeout_ms is None or timeout_ms < 0:
                self.advance_to(self._arrival_at)
                if resume_at is not None:
                    self.advance_to(resume_at)
                return zmq.POLLIN
            wait_until = self.now + timeout_ms / 1000.0
            if wait_until >= self._arrival_at:
                self.advance_to(self._arrival_at)
                if resume_at is not None:
                    self.advance_to(resume_at)
                return zmq.POLLIN
            if resume_at is not None:
                self.advance_to(resume_at)
                return zmq.POLLIN if self.delivered else 0
            self.advance_to(wait_until)
            return 0

        def wrap_verify(self, server: ZeroMqQueue, discard_at: float) -> Any:
            orig_verify = server._verify_hmac

            def tracked_verify(data: bytes | memoryview, actual_hmac: bytes | memoryview) -> bool:
                ok = orig_verify(data, actual_hmac)
                if not ok:
                    self.discarded = True
                    self.advance_to(discard_at)
                return ok

            return tracked_verify

    def test_sync_receive_poll_and_drain_drop_unauthenticated_and_malformed_frames(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Sync get(), get(timeout), poll(), and drain() drop invalid frames without raising."""
        import tensorrt_llm.executor.ipc as ipc_mod

        server, raw_push = self._make_preloaded_pull("sync_pull_preloaded")
        try:
            server.socket.setsockopt(zmq.RCVTIMEO, 5000)

            forged_body = b"unauthenticated-payload"
            forged_sig = hmac.new(b"\x00" * 32, forged_body, hashlib.sha256).digest()
            forged_frame = forged_body + forged_sig

            # Blocking get() skips forged and malformed multipart frames on the same pipe.
            warnings: list[str] = []
            with monkeypatch.context() as mp:
                mp.setattr(
                    ipc_module.logger,
                    "warning",
                    lambda msg, *a, **k: warnings.append(str(msg)),
                )
                gate = Mock()
                mp.setattr(server, "authenticated_parse_gate", gate)
                raw_push.send(forged_frame)
                raw_push.send(b"short")
                raw_push.send_multipart([server._prepare_data({"malformed": 1}), b"part2"])
                raw_push.send_multipart([b"junk", server._prepare_data({"smuggled": 1})])
                raw_push.send(server._prepare_data({"step": 1}))
                assert server.get() == {"step": 1}
                gate.assert_called_once_with()
            assert any("Dropping unauthenticated" in msg for msg in warnings)
            assert any("Dropping malformed multipart" in msg for msg in warnings)

            # Timed get() raises Empty when only invalid frames arrive.
            raw_push.send(forged_frame)
            with pytest.raises(Empty):
                server.get(timeout=0.05)

            # poll() drops invalid frames and returns False on timeout.
            raw_push.send(forged_frame)
            raw_push.send_multipart([server._prepare_data({"malformed_poll": 1}), b"extra2"])
            assert server.poll(0.05) is False

            # Explicit zero-timeout poll(0) and get(timeout=0) skip an immediately ready invalid
            # frame in a single call to reach the ready valid frame behind it.
            raw_push.send(forged_frame)
            raw_push.send(server._prepare_data({"step": "zero_poll"}))
            assert server.poll(0) is True
            assert server.get(timeout=0.5) == {"step": "zero_poll"}

            raw_push.send(forged_frame)
            raw_push.send(server._prepare_data({"step": "zero_get"}))
            assert server.get(timeout=0) == {"step": "zero_get"}

            # Explicit zero-timeout calls stop at _MAX_ZERO_TIMEOUT_DROPS, leaving a valid record
            # beyond the budget available to the next call.
            drop_cap = ipc_mod._MAX_ZERO_TIMEOUT_DROPS
            for _ in range(drop_cap):
                raw_push.send(forged_frame)
            raw_push.send(server._prepare_data({"step": "after_poll_cap"}))
            assert server.poll(0) is False
            assert server.poll(0) is True
            assert server.get(timeout=0) == {"step": "after_poll_cap"}

            for _ in range(drop_cap):
                raw_push.send(forged_frame)
            raw_push.send(server._prepare_data({"step": "after_get_cap"}))
            with pytest.raises(Empty):
                server.get(timeout=0)
            assert server.get(timeout=0) == {"step": "after_get_cap"}

            raw_push.send(server._prepare_data({"step": "before_drain_cap"}))
            for _ in range(drop_cap):
                raw_push.send(forged_frame)
            raw_push.send(server._prepare_data({"step": "after_drain_cap"}))
            assert server.drain() == [{"step": "before_drain_cap"}]
            assert server.drain() == [{"step": "after_drain_cap"}]

            # Positive-timeout poll() and get() stop immediately when their deadline expires
            # instead of scanning additional rejected frames.
            for _ in range(4):
                raw_push.send(forged_frame)

            verify_calls = 0
            orig_verify = server._verify_hmac
            fake_now = [0.0]

            def counting_verify(data: bytes | memoryview, actual_hmac: bytes | memoryview) -> bool:
                nonlocal verify_calls
                verify_calls += 1
                fake_now[0] += 1.0
                return orig_verify(data, actual_hmac)

            with monkeypatch.context() as mp:
                mp.setattr(server, "_verify_hmac", counting_verify)
                mp.setattr(ipc_mod.time, "monotonic", lambda: fake_now[0])
                assert server.poll(0.01) is False
                assert verify_calls == 1
                verify_calls = 0
                with pytest.raises(Empty):
                    server.get(timeout=0.01)
                assert verify_calls == 1
            # Drain remaining queued invalid frames before the staged-drain check.
            assert server.drain() == []

            # poll() stages a valid frame and a single drain() returns it followed by a ready
            # second valid frame, leaving the next drain() empty.
            raw_push.send(forged_frame)
            raw_push.send(server._prepare_data({"step": 2}))
            assert server.poll(2.0) is True
            raw_push.send(server._prepare_data({"step": 3}))
            assert server.drain() == [{"step": 2}, {"step": 3}]
            assert server.drain() == []

            # Direct _parse_data still raises RuntimeError("HMAC verification failed").
            with pytest.raises(RuntimeError, match="HMAC verification failed"):
                server._parse_data(forged_frame)

            # Public recv_timeout=0 and socket_options={RCVTIMEO: 0} both honor drop cap on get().
            for label, ctor_kwargs in (
                ("kwarg_zero", {"recv_timeout": 0}),
                ("sockopt_zero", {"socket_options": {zmq.RCVTIMEO: 0}}),
            ):
                z_srv, z_push = self._make_preloaded_pull(f"sync_pull_{label}", **ctor_kwargs)
                try:
                    for _ in range(drop_cap):
                        z_push.send(forged_frame)
                    z_push.send(z_srv._prepare_data({"step": label}))
                    with pytest.raises(Empty):
                        z_srv.get()
                    assert z_srv.get() == {"step": label}
                finally:
                    z_push.close()
                    z_srv.socket.setsockopt(zmq.LINGER, 0)
                    z_srv.close()
        finally:
            raw_push.close()
            server.socket.setsockopt(zmq.LINGER, 0)
            server.close()

    @pytest.mark.parametrize(
        (
            "case_name",
            "ctor_kwargs",
            "preload_invalid",
            "discard_at",
            "arrival_at",
            "resume_at",
            "outcome",
        ),
        [
            ("first_read_resumes_late", {}, False, 100.0, 100.2, 100.3, "deliver"),
            (
                "timely_after_discard",
                {"recv_timeout": 0.25},
                True,
                100.125,
                100.2,
                None,
                "deliver",
            ),
            (
                "idle_wait_expires",
                {"recv_timeout": 0.25},
                True,
                100.125,
                100.3,
                None,
                "timeout_before_arrival",
            ),
            (
                "ready_after_expiry",
                {"socket_options": {zmq.RCVTIMEO: 250}},
                True,
                100.125,
                100.3,
                100.3,
                "timeout_after_arrival",
            ),
            (
                "expired_on_discard",
                {"recv_timeout": 0.25},
                True,
                100.3,
                100.3,
                None,
                "timeout_after_arrival",
            ),
        ],
    )
    def test_sync_configured_rcvtimeo_enforces_remaining_budget(
        self,
        monkeypatch: pytest.MonkeyPatch,
        case_name: str,
        ctor_kwargs: dict[str, Any],
        preload_invalid: bool,
        discard_at: float,
        arrival_at: float,
        resume_at: float | None,
        outcome: Literal["deliver", "timeout_before_arrival", "timeout_after_arrival"],
    ) -> None:
        """Sync timed reads preserve first reads and enforce remaining budget after discards."""
        srv, push = self._make_preloaded_pull(f"sync_late_{case_name}", **ctor_kwargs)
        try:
            payload = {"step": f"late_sync_{case_name}"}
            clock = self._ScheduledArrivalClock(srv, push, payload, arrival_at=arrival_at)
            if preload_invalid:
                push.send(b"forged-sync-late" + b"\x00" * 32)

            orig_poll = zmq.Socket.poll
            orig_recv = zmq.Socket.recv

            def fake_poll(sock_self: zmq.Socket, *args: Any, **kwargs: Any) -> int:
                if sock_self is not srv.socket:
                    return orig_poll(sock_self, *args, **kwargs)
                if orig_poll(sock_self, 0, zmq.POLLIN):
                    return zmq.POLLIN
                timeout = args[0] if args else kwargs.get("timeout")
                return clock.poll_step(timeout, resume_at=resume_at)

            def fake_recv(sock_self: zmq.Socket, *args: Any, **kwargs: Any) -> bytes:
                if sock_self is srv.socket:
                    flags = args[0] if args else kwargs.get("flags", 0)
                    if not (flags & zmq.NOBLOCK) and not orig_poll(sock_self, 0, zmq.POLLIN):
                        clock.advance_to(clock.now + 0.25)
                return orig_recv(sock_self, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(ipc_module.time, "monotonic", lambda: clock.now)
                mp.setattr(srv, "_verify_hmac", clock.wrap_verify(srv, discard_at))
                mp.setattr(zmq.Socket, "poll", fake_poll)
                mp.setattr(zmq.Socket, "recv", fake_recv)
                call_get = (
                    (lambda: srv.get()) if preload_invalid else (lambda: srv.get(timeout=0.25))
                )
                if outcome == "deliver":
                    assert call_get() == payload
                else:
                    with pytest.raises(Empty):
                        call_get()

            if outcome == "timeout_before_arrival":
                assert not clock.delivered
                assert 100.25 <= clock.now <= 100.251
                clock.advance_to(arrival_at)
                assert srv.get() == payload
            elif outcome == "timeout_after_arrival":
                assert clock.delivered
                assert srv.get() == payload
            else:
                assert clock.delivered
        finally:
            push.close()
            srv.socket.setsockopt(zmq.LINGER, 0)
            srv.close()

    def test_sync_parse_gate_runs_before_hmac_verification(self) -> None:
        """Valid sync direct get() and poll()+get() both run parse_gate before HMAC verification."""
        server = ZeroMqQueue(socket_type=zmq.PAIR, is_server=True, name="gated_server")
        client = ZeroMqQueue(
            address=server.address, socket_type=zmq.PAIR, is_server=False, name="gated_client"
        )
        events: list[str] = []
        orig_verify = server._verify_hmac

        def tracked_verify(data: bytes | memoryview, actual_hmac: bytes | memoryview) -> bool:
            events.append("verify")
            return orig_verify(data, actual_hmac)

        server.parse_gate = lambda: events.append("gate")
        server._verify_hmac = tracked_verify
        try:
            client.put({"kind": "direct"})
            assert server.get(timeout=2.0) == {"kind": "direct"}
            assert events == ["gate", "verify"]

            events.clear()
            client.put({"kind": "polled"})
            assert server.poll(2.0) is True
            assert events == []
            assert server.get(timeout=2.0) == {"kind": "polled"}
            assert events == ["gate", "verify"]
        finally:
            client.socket.setsockopt(zmq.LINGER, 0)
            server.socket.setsockopt(zmq.LINGER, 0)
            client.close()
            server.close()

    def test_strict_serve_engine_wire_drops_unauthenticated_frames(self) -> None:
        """Strict serve_engine mode drops unauthenticated frames before strict/format errors."""
        from tensorrt_llm.executor.zmq_wire.transport import FrameAuthError, StrictProtoWireError

        server = ZeroMqQueue(
            socket_type=zmq.PULL,
            is_server=True,
            name="strict_pull_server",
            serve_engine_wire_enabled=True,
            serve_engine_wire_strict=True,
        )
        raw_ctx = zmq.Context()
        raw_push = raw_ctx.socket(zmq.PUSH)
        raw_push.setsockopt(zmq.LINGER, 0)
        try:
            server.setup_lazily()
            raw_push.connect(server.address_endpoint)

            # Unauthenticated non-0x53 frame, unauthenticated 0x53 frame, and truncated 0x53 frame.
            forged_pickle = pickle.dumps({"forged": True}) + b"\x00" * 32
            forged_wire = bytes([SERVE_ENGINE_FRAME_MAGIC, 1, 0, 0, 0, 0]) + b"bad" + b"\x00" * 32
            truncated_wire = bytes([SERVE_ENGINE_FRAME_MAGIC, 1, 0, 0])
            raw_push.send(forged_pickle)
            raw_push.send(forged_wire)
            raw_push.send(truncated_wire)

            valid_body = bytes([SERVE_ENGINE_FRAME_MAGIC, 1, 0, 0, 0, 0]) + b"payload"
            valid_frame = server._sign_data(valid_body)
            raw_push.send(valid_frame)

            received = server.get(timeout=2.0)
            assert received == RawServeEngineFrame(valid_frame)

            # Control: a validly HMAC-signed pickle payload still raises StrictProtoWireError.
            signed_pickle = server._sign_data(pickle.dumps({"signed_pickle": True}))
            with pytest.raises(StrictProtoWireError):
                server._parse_data(signed_pickle)

            # Direct _parse_data verifies HMAC before length checks on unsigned short 0x53 frames.
            with pytest.raises(FrameAuthError, match="HMAC verification failed"):
                server._parse_data(truncated_wire)

            # Direct _parse_data verifies HMAC before strict-mode checks on unauthenticated pickle.
            from tensorrt_llm.executor.ipc import HmacVerificationError

            with pytest.raises(HmacVerificationError, match="HMAC verification failed"):
                server._parse_data(forged_pickle)
        finally:
            raw_push.close()
            raw_ctx.term()
            server.socket.setsockopt(zmq.LINGER, 0)
            server.close()

    def test_connected_socket_raises_on_unauthenticated_frame(self) -> None:
        """Connected client sockets preserve per-part receive and HMAC errors."""
        server = ZeroMqQueue(socket_type=zmq.PAIR, is_server=True, name="pair_server_ctrl")
        valid_client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.PAIR,
            is_server=False,
            name="pair_client_valid",
        )
        try:
            server.setup_lazily()
            valid_client.setup_lazily()
            server.socket.send_multipart(
                [
                    server._prepare_data({"part": 1}),
                    server._prepare_data({"part": 2}),
                ]
            )
            gate = Mock()
            valid_client.authenticated_parse_gate = gate
            assert valid_client.get(timeout=2.0) == {"part": 1}
            gate.assert_called_once_with()
            assert valid_client.get(timeout=2.0) == {"part": 2}
        finally:
            valid_client.socket.setsockopt(zmq.LINGER, 0)
            server.socket.setsockopt(zmq.LINGER, 0)
            valid_client.close()
            server.close()

        server = ZeroMqQueue(socket_type=zmq.PAIR, is_server=True, name="pair_server_mismatch")
        wrong_key = b"\x01" * 32
        if wrong_key == server.hmac_key:
            wrong_key = b"\x02" * 32
        client = ZeroMqQueue(
            address=(server.address_endpoint, wrong_key),
            socket_type=zmq.PAIR,
            is_server=False,
            name="pair_client_mismatch",
        )
        try:
            server.setup_lazily()
            client.setup_lazily()
            server.put({"from": "server"})
            from tensorrt_llm.executor.ipc import HmacVerificationError

            gate = Mock()
            client.authenticated_parse_gate = gate
            assert client.poll(2.0) is True
            with pytest.raises(HmacVerificationError, match="HMAC verification failed"):
                client.get(timeout=2.0)
            gate.assert_not_called()
        finally:
            client.socket.setsockopt(zmq.LINGER, 0)
            server.socket.setsockopt(zmq.LINGER, 0)
            client.close()
            server.close()

    def test_router_drops_invalid_frames_without_clobbering_last_identity(self) -> None:
        """ROUTER drops invalid/malformed frames without overwriting _last_identity."""
        server = ZeroMqQueue(socket_type=zmq.ROUTER, is_server=True, name="router_auth_server")
        valid_dealer = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.DEALER,
            is_server=False,
            name="router_valid_dealer",
        )
        raw_ctx = zmq.Context()
        raw_dealer = raw_ctx.socket(zmq.DEALER)
        raw_dealer.setsockopt(zmq.LINGER, 0)
        raw_dealer.setsockopt(zmq.IDENTITY, b"untrusted-peer")
        try:
            server.setup_lazily()
            valid_dealer.setup_lazily()
            raw_dealer.connect(server.address_endpoint)

            valid_dealer.put({"msg": "first"})
            assert server.get(timeout=2.0) == {"msg": "first"}
            valid_identity = server._last_identity
            assert valid_identity is not None

            rejected = self._track_hmac_rejections(server)

            # Send forged single-frame and malformed 2-part DEALER payloads (3 frames at ROUTER),
            # signing the first data part so ROUTER arity rejection is tested independently of HMAC.
            raw_dealer.send(b"forged" + b"\x00" * 32)
            raw_dealer.send_multipart([server._prepare_data({"malformed_router": 1}), b"part2"])
            assert server.socket.poll(timeout=2000)
            assert server.poll(0.3) is False
            assert rejected[0] >= 1
            assert server._last_identity == valid_identity

            # Exercise sync ROUTER staging poll() + get() (as used by proxy init-status queue).
            raw_dealer.send(b"forged-before-poll" + b"\x00" * 32)
            valid_dealer.put({"msg": "via_poll"})
            assert server.poll(2.0) is True
            assert server.get(timeout=2.0) == {"msg": "via_poll"}
            assert server._last_identity == valid_identity

            # Reply using preserved _last_identity still reaches the valid DEALER.
            server.put({"reply": "ok"})
            assert valid_dealer.get(timeout=2.0) == {"reply": "ok"}
        finally:
            raw_dealer.close()
            raw_ctx.term()
            valid_dealer.socket.setsockopt(zmq.LINGER, 0)
            server.socket.setsockopt(zmq.LINGER, 0)
            valid_dealer.close()
            server.close()

    @pytest.mark.asyncio
    async def test_async_receive_drops_invalid_frames_and_respects_timeout(
        self, async_queue_pair: tuple[ZeroMqQueue, ZeroMqQueue]
    ) -> None:
        """Async PAIR and ROUTER queues drop invalid frames and honor timeouts."""
        receiver, sender = async_queue_pair
        is_router = receiver.socket_type == zmq.ROUTER
        raw_ctx = zmq.Context() if is_router else None
        raw_dealer = None
        valid_identity: bytes | None = None
        try:
            rejected = self._track_hmac_rejections(receiver)

            if is_router:
                await sender.put_async({"seed": 0})
                seed_obj, valid_identity = await receiver.get_async_noblock(
                    timeout=2.0, return_identity=True
                )
                assert seed_obj == {"seed": 0}
                assert valid_identity is not None
                assert receiver._last_identity == valid_identity

                raw_dealer = raw_ctx.socket(zmq.DEALER)
                raw_dealer.setsockopt(zmq.LINGER, 0)
                raw_dealer.setsockopt(zmq.IDENTITY, b"async-untrusted")
                raw_dealer.connect(receiver.address_endpoint)
                raw_dealer.send(b"forged-async" + b"\x00" * 32)
                raw_dealer.send_multipart(
                    [receiver._prepare_data({"malformed_router_async": 1}), b"p2"]
                )
            else:
                await sender.socket.send(b"forged-async" + b"\x00" * 32)
                await sender.socket.send_multipart(
                    [receiver._prepare_data({"malformed_pair": 1}), b"p2"]
                )
            assert await receiver.socket.poll(timeout=2000)

            with pytest.raises(asyncio.TimeoutError):
                await receiver.get_async_noblock(timeout=0.25, return_identity=is_router)

            assert rejected[0] >= 1
            if is_router:
                assert receiver._last_identity == valid_identity
                assert raw_dealer is not None
                raw_dealer.send(b"forged-before-valid" + b"\x00" * 32)
            else:
                await sender.socket.send(b"forged-before-valid" + b"\x00" * 32)

            await sender.put_async({"async_step": 1})
            received = await asyncio.wait_for(receiver.get_async(), timeout=2.0)
            assert received == {"async_step": 1}

            if is_router:
                assert raw_dealer is not None
                raw_dealer.send_multipart([b"extra1", b"extra2"])
            else:
                await sender.socket.send_multipart([b"extra1", b"extra2"])
            await sender.put_async({"async_step": 2})
            result = await receiver.get_async_noblock(timeout=2.0, return_identity=is_router)
            if is_router:
                obj, identity = result
                assert obj == {"async_step": 2}
                assert identity == valid_identity
                await receiver.put_async({"reply": "async_ok"})
                assert await asyncio.wait_for(sender.get_async(), timeout=2.0) == {
                    "reply": "async_ok"
                }
            else:
                assert result == {"async_step": 2}
        finally:
            if raw_dealer is not None:
                raw_dealer.close()
            if raw_ctx is not None:
                raw_ctx.term()

    @pytest.mark.asyncio
    async def test_async_pull_drops_invalid_and_multipart_frames(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Async PULL drops unauthenticated and multipart frames across get_async and noblock."""
        server, raw_push = self._make_preloaded_pull("async_pull_preloaded", is_async=True)
        try:
            # Single-pipe send order forces both receive paths through invalid/multipart drops.
            # Schedule the sibling coroutine inside the first rejection so it can run before the
            # valid frame is accepted only if the receiver yields after dropping a frame.
            events: list[str] = []
            scheduled_tasks: list[asyncio.Task] = []
            orig_verify = server._verify_hmac

            async def sibling_task() -> None:
                events.append("sibling")

            def tracked_verify(data: bytes | memoryview, actual_hmac: bytes | memoryview) -> bool:
                ok = orig_verify(data, actual_hmac)
                if ok:
                    events.append("accept")
                else:
                    events.append("drop")
                    if events.count("drop") == 1:
                        scheduled_tasks.append(asyncio.create_task(sibling_task()))
                return ok

            server._verify_hmac = tracked_verify

            zmq.Socket.send(raw_push, b"bad-pull-a" + b"\x00" * 32)
            zmq.Socket.send(raw_push, b"bad-pull-b" + b"\x00" * 32)
            zmq.Socket.send_multipart(
                raw_push, [server._prepare_data({"malformed_async_1": 1}), b"m2"]
            )
            zmq.Socket.send(raw_push, server._prepare_data({"pull_step": 1}))
            assert await asyncio.wait_for(server.get_async(), timeout=2.0) == {"pull_step": 1}
            assert events == ["drop", "sibling", "drop", "accept"]
            await asyncio.gather(*scheduled_tasks)

            events.clear()
            scheduled_tasks.clear()
            zmq.Socket.send(raw_push, b"bad-pull-2a" + b"\x00" * 32)
            zmq.Socket.send(raw_push, b"bad-pull-2b" + b"\x00" * 32)
            zmq.Socket.send_multipart(
                raw_push, [server._prepare_data({"malformed_async_2": 1}), b"m4"]
            )
            zmq.Socket.send(raw_push, server._prepare_data({"pull_step": 2}))
            assert await server.get_async_noblock(timeout=2.0) == {"pull_step": 2}
            assert events == ["drop", "sibling", "drop", "accept"]
            await asyncio.gather(*scheduled_tasks)

            # Sub-millisecond positive remainder rounds up to 1 ms instead of timing out early.
            poll_timeouts: list[int | None] = []
            orig_poller_poll = zmq.asyncio.Poller.poll
            clock_now = 100.0
            fake_clock_loop = SimpleNamespace(time=lambda: clock_now)

            class _ClockAsyncioProxy:
                def __getattr__(self, name: str) -> Any:
                    return getattr(asyncio, name)

                def get_event_loop(self) -> SimpleNamespace:
                    return fake_clock_loop

            async def tracked_poll(
                poller_self: zmq.asyncio.Poller, timeout: int | None = None
            ) -> list[tuple[object, int]]:
                nonlocal clock_now
                poll_timeouts.append(timeout)
                result = await orig_poller_poll(poller_self, timeout=timeout)
                clock_now += max(timeout or 0, 1) / 1000.0
                return result

            poll_mode = "idle"

            async def tracked_poll_with_late(
                poller_self: zmq.asyncio.Poller, timeout: int | None = None
            ) -> list[tuple[object, int]]:
                nonlocal clock_now
                if poll_mode == "empty_retry":
                    poll_timeouts.append(timeout)
                    clock_now += 0.001
                    zmq.Socket.send(raw_push, server._prepare_data({"pull_step": "retry"}))
                    return []
                result = await tracked_poll(poller_self, timeout=timeout)
                if poll_mode == "late":
                    zmq.Socket.send(raw_push, server._prepare_data({"pull_step": "late"}))
                return result

            with monkeypatch.context() as mp:
                mp.setattr(ipc_module, "asyncio", _ClockAsyncioProxy())
                mp.setattr(zmq.asyncio.Poller, "poll", tracked_poll_with_late)
                with pytest.raises(asyncio.TimeoutError):
                    await server.get_async_noblock(timeout=0.0005)
                assert poll_timeouts == [1]
                assert clock_now >= 100.0005

                # An empty poll before deadline loops back to pick up a ready frame.
                poll_mode = "empty_retry"
                assert await server.get_async_noblock(timeout=2.0) == {"pull_step": "retry"}

                # A record becoming ready only after an expired empty poll stays queued.
                poll_timeouts.clear()
                poll_mode = "late"
                with pytest.raises(asyncio.TimeoutError):
                    await server.get_async_noblock(timeout=0.0005)
                assert poll_timeouts == [1]
            assert await server.get_async_noblock(timeout=1.0) == {"pull_step": "late"}

            # Concurrent get_async() readers must re-arm waiters after direct sync recv.
            conc_server, conc_push = self._make_preloaded_pull(
                "async_pull_concurrent_readers", is_async=True
            )
            reader_a = asyncio.create_task(conc_server.get_async())
            try:
                await asyncio.sleep(0)
                zmq.Socket.send(conc_push, conc_server._prepare_data({"concurrent": 1}))
                zmq.Socket.send(conc_push, conc_server._prepare_data({"concurrent": 2}))
                second = await conc_server.get_async()
                first = await asyncio.wait_for(reader_a, timeout=2.0)
                assert {first["concurrent"], second["concurrent"]} == {1, 2}

                # Mixed blocking get_async() + timed get_async_noblock() readers both receive.
                reader_a = asyncio.create_task(conc_server.get_async())
                await asyncio.sleep(0)
                zmq.Socket.send(conc_push, conc_server._prepare_data({"mixed": 1}))
                zmq.Socket.send(conc_push, conc_server._prepare_data({"mixed": 2}))
                timed_msg = await conc_server.get_async_noblock(timeout=2.0)
                blocked_msg = await asyncio.wait_for(reader_a, timeout=2.0)
                assert {timed_msg["mixed"], blocked_msg["mixed"]} == {1, 2}
            finally:
                if not reader_a.done():
                    reader_a.cancel()
                    await asyncio.gather(reader_a, return_exceptions=True)
                conc_push.close()
                conc_server.socket.setsockopt(zmq.LINGER, 0)
                conc_server.close()

            # Async get_async() respects public recv_timeout=0 drop cap and positive remaining budget.
            az_srv, az_push = self._make_preloaded_pull(
                "async_pull_rcvtimeo_zero", is_async=True, recv_timeout=0
            )
            try:
                for _ in range(ipc_module._MAX_ZERO_TIMEOUT_DROPS):
                    zmq.Socket.send(az_push, b"bad-async-zero" + b"\x00" * 32)
                zmq.Socket.send(az_push, az_srv._prepare_data({"step": "after_async_zero"}))
                with pytest.raises(zmq.Again):
                    await az_srv.get_async()
                assert await az_srv.get_async() == {"step": "after_async_zero"}
                with pytest.raises(zmq.Again):
                    await az_srv.get_async()
            finally:
                az_push.close()
                az_srv.socket.setsockopt(zmq.LINGER, 0)
                az_srv.close()
        finally:
            raw_push.close()
            server.socket.setsockopt(zmq.LINGER, 0)
            server.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "case_name",
            "ctor_kwargs",
            "preload_invalid",
            "arrival_at",
            "resume_at",
            "pause_during_yield",
            "outcome",
        ),
        [
            (
                "first_read_resumes_late",
                {"recv_timeout": 0.25},
                False,
                100.2,
                100.3,
                False,
                "deliver",
            ),
            (
                "timely_after_discard",
                {"recv_timeout": 0.25},
                True,
                100.2,
                None,
                False,
                "deliver",
            ),
            (
                "idle_wait_expires",
                {"recv_timeout": 0.25},
                True,
                100.3,
                None,
                False,
                "timeout_before_arrival",
            ),
            (
                "ready_after_expiry",
                {"socket_options": {zmq.RCVTIMEO: 250}},
                True,
                100.3,
                100.3,
                False,
                "timeout_after_arrival",
            ),
            (
                "expired_during_yield",
                {"recv_timeout": 0.25},
                True,
                100.3,
                None,
                True,
                "timeout_after_arrival",
            ),
        ],
    )
    async def test_async_configured_rcvtimeo_enforces_remaining_budget(
        self,
        monkeypatch: pytest.MonkeyPatch,
        case_name: str,
        ctor_kwargs: dict[str, Any],
        preload_invalid: bool,
        arrival_at: float,
        resume_at: float | None,
        pause_during_yield: bool,
        outcome: Literal["deliver", "timeout_before_arrival", "timeout_after_arrival"],
    ) -> None:
        """Async configured RCVTIMEO preserves first reads and enforces remaining budget after discards."""
        srv, push = self._make_preloaded_pull(
            f"async_late_{case_name}", is_async=True, **ctor_kwargs
        )
        try:
            payload = {"step": f"late_async_{case_name}"}
            clock = self._ScheduledArrivalClock(srv, push, payload, arrival_at=arrival_at)
            if preload_invalid:
                zmq.Socket.send(push, b"forged-async-late" + b"\x00" * 32)

            orig_poll = zmq.asyncio.Socket.poll
            fake_loop = SimpleNamespace(time=lambda: clock.now)

            class _AsyncClockProxy:
                def __getattr__(self, name: str) -> Any:
                    return getattr(asyncio, name)

                def get_event_loop(self) -> SimpleNamespace:
                    return fake_loop

                async def sleep(self, delay: float) -> None:
                    await asyncio.sleep(delay)
                    if pause_during_yield and clock.discarded:
                        clock.advance_to(arrival_at)

            async def fake_poll(sock_self: zmq.asyncio.Socket, *args: Any, **kwargs: Any) -> int:
                if sock_self is not srv.socket:
                    return await orig_poll(sock_self, *args, **kwargs)
                if sock_self.get(zmq.EVENTS) & zmq.POLLIN:
                    return zmq.POLLIN
                timeout = args[0] if args else kwargs.get("timeout")
                return clock.poll_step(timeout, resume_at=resume_at)

            with monkeypatch.context() as mp:
                mp.setattr(ipc_module, "asyncio", _AsyncClockProxy())
                mp.setattr(srv, "_verify_hmac", clock.wrap_verify(srv, 100.125))
                mp.setattr(zmq.asyncio.Socket, "poll", fake_poll)
                if outcome == "deliver":
                    assert await srv.get_async() == payload
                else:
                    with pytest.raises(zmq.Again):
                        await srv.get_async()

            if outcome == "timeout_before_arrival":
                assert not clock.delivered
                assert 100.25 <= clock.now <= 100.251
                clock.advance_to(arrival_at)
                assert await srv.get_async() == payload
            elif outcome == "timeout_after_arrival":
                assert clock.delivered
                assert await srv.get_async() == payload
            else:
                assert clock.delivered
        finally:
            push.close()
            srv.socket.setsockopt(zmq.LINGER, 0)
            srv.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_noblock", [False, True], ids=["get_async", "get_async_noblock"])
    async def test_concurrent_async_router_readers_deliver_whole_messages(
        self, use_noblock: bool
    ) -> None:
        """Concurrent async ROUTER readers never split frames across coroutines."""
        server = ZeroMqQueue(
            socket_type=zmq.ROUTER,
            is_server=True,
            is_async=True,
            name="concurrent_router_server",
        )
        dealer = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.DEALER,
            is_server=False,
            is_async=True,
            name="concurrent_router_dealer",
        )
        raw_ctx = zmq.Context()
        raw_dealer = raw_ctx.socket(zmq.DEALER)
        raw_dealer.setsockopt(zmq.LINGER, 0)
        tasks: list[asyncio.Task] = []
        try:
            server.setup_lazily()
            dealer.setup_lazily()
            raw_dealer.connect(server.address_endpoint)

            num_readers = 8
            ready_count = 0
            all_ready = asyncio.Event()

            async def read_one() -> dict[str, int]:
                nonlocal ready_count
                ready_count += 1
                if ready_count == num_readers:
                    all_ready.set()
                if use_noblock:
                    obj, _identity = await server.get_async_noblock(
                        timeout=3.0, return_identity=True
                    )
                    return obj
                return await asyncio.wait_for(server.get_async(), timeout=3.0)

            tasks = [asyncio.create_task(read_one()) for _ in range(num_readers)]
            await asyncio.wait_for(all_ready.wait(), timeout=2.0)
            await asyncio.sleep(0)

            for idx in range(num_readers):
                if idx % 2 == 0:
                    raw_dealer.send(b"invalid-interspersed" + b"\x00" * 32)
                await dealer.put_async({"seq": idx})

            received = await asyncio.gather(*tasks)
            assert sorted(item["seq"] for item in received) == list(range(num_readers))
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            raw_dealer.close()
            raw_ctx.term()
            dealer.socket.setsockopt(zmq.LINGER, 0)
            server.socket.setsockopt(zmq.LINGER, 0)
            dealer.close()
            server.close()


class TestDestructorFinalization:
    """Test IPC destructors and close() when module globals are cleared at shutdown."""

    def test_fused_ipc_queue_del_with_cleared_globals(self, monkeypatch):
        """FusedIpcQueue.__del__/close() must not raise when module globals are None."""
        import types

        from tensorrt_llm.executor import ipc

        closed = []
        queue = ipc.FusedIpcQueue.__new__(ipc.FusedIpcQueue)
        queue.queue = types.SimpleNamespace(close=lambda: closed.append(True))
        queue._send_thread = None
        queue._message_counter = 1
        queue._obj_counter = 2

        monkeypatch.setattr(ipc, "enable_llm_debug", None)
        monkeypatch.setattr(ipc, "print_colored", None)
        monkeypatch.setattr(ipc, "sys", None)

        queue.__del__()
        assert closed == [True]

    def test_fused_ipc_queue_close_with_cleared_debug_helper(self, monkeypatch):
        """close() must not call enable_llm_debug after module teardown cleared it."""
        import types

        from tensorrt_llm.executor import ipc

        closed = []
        queue = ipc.FusedIpcQueue.__new__(ipc.FusedIpcQueue)
        queue.queue = types.SimpleNamespace(close=lambda: closed.append(True))
        queue._send_thread = None
        queue._skip_del_close = True
        monkeypatch.setattr(ipc, "enable_llm_debug", None)

        queue.close()
        assert closed == [True]

    def test_fused_ipc_queue_print_fuse_stats_with_cleared_print_colored(self, monkeypatch):
        """print_fuse_stats() must not call print_colored after module teardown cleared it."""
        from tensorrt_llm.executor import ipc

        queue = ipc.FusedIpcQueue.__new__(ipc.FusedIpcQueue)
        queue._message_counter = 1
        queue._obj_counter = 2
        queue._skip_del_close = True
        monkeypatch.setattr(ipc, "print_colored", None)

        queue.print_fuse_stats()

    def test_zeromq_queue_del_with_cleared_globals(self, monkeypatch):
        """ZeroMqQueue.__del__/close() still bounds linger when zmq/CLOSE_LINGER_MS are None."""
        import types

        from tensorrt_llm.executor import ipc

        expected_linger_opt = zmq.LINGER
        expected_close_linger = ipc.CLOSE_LINGER_MS
        events = []
        queue = ipc.ZeroMqQueue.__new__(ipc.ZeroMqQueue)
        queue.socket = types.SimpleNamespace(
            getsockopt=lambda opt: -1,
            setsockopt=lambda opt, val: events.append(("setsockopt", opt, val)),
            close=lambda: events.append("socket_close"),
        )
        queue.context = types.SimpleNamespace(term=lambda: events.append("context_term"))

        monkeypatch.setattr(ipc, "zmq", None)
        monkeypatch.setattr(ipc, "CLOSE_LINGER_MS", None)
        monkeypatch.setattr(ipc, "sys", None)

        queue.__del__()
        assert events == [
            ("setsockopt", expected_linger_opt, expected_close_linger),
            "socket_close",
            "context_term",
        ]
        assert queue.socket is None
        assert queue.context is None

    def test_orphaned_sender_close_stays_bounded_with_cleared_globals(self, monkeypatch):
        """An orphaned sender still closes within timeout when ipc globals are cleared."""
        from tensorrt_llm.executor import ipc

        sender = TestIpcBasics._orphaned_sender()
        monkeypatch.setattr(ipc, "zmq", None)
        monkeypatch.setattr(ipc, "CLOSE_LINGER_MS", None)
        TestIpcBasics._close_within(sender, timeout=10)

    @pytest.mark.parametrize("queue_cls_name", ["ZeroMqQueue", "FusedIpcQueue"])
    def test_ipc_del_suppresses_errors_only_during_finalization(self, monkeypatch, queue_cls_name):
        """__del__ suppresses teardown exceptions during finalization, but propagates normally."""
        import types

        from tensorrt_llm.executor import ipc

        queue_cls = getattr(ipc, queue_cls_name)
        queue = queue_cls.__new__(queue_cls)
        monkeypatch.setattr(queue, "close", lambda: (_ for _ in ()).throw(RuntimeError("boom")))

        try:
            # Finalization with module global sys cleared to None.
            monkeypatch.setattr(ipc, "sys", None)
            queue.__del__()

            # Finalization while sys is still available and is_finalizing() is True.
            monkeypatch.setattr(ipc, "sys", types.SimpleNamespace(is_finalizing=lambda: True))
            queue.__del__()

            # Normal runtime: unexpected teardown exceptions still propagate.
            monkeypatch.setattr(ipc, "sys", types.SimpleNamespace(is_finalizing=lambda: False))
            with pytest.raises(RuntimeError, match="boom"):
                queue.__del__()
        finally:
            queue._skip_del_close = True
