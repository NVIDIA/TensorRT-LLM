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
import time
import weakref
from collections import UserDict
from collections.abc import Iterator
from queue import Empty
from threading import Thread
from typing import Literal

import pytest
import zmq

from tensorrt_llm.executor.ipc import ZeroMqQueue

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

    def test_a_pickled_message_that_fails_the_hmac_check_raises_frame_auth_error(self):
        """A pickled message with a broken HMAC raises FrameAuthError.

        FrameAuthError is a RuntimeError with the message the check always gave, and the queue
        still takes the next message.
        """
        from tensorrt_llm.executor.zmq_wire.transport import FrameAuthError

        server = ZeroMqQueue(
            address=None,
            socket_type=zmq.PAIR,
            is_server=True,
            is_async=False,
            name="test_hmac_server",
            use_hmac_encryption=True,
        )
        client = ZeroMqQueue(
            address=server.address,
            socket_type=zmq.PAIR,
            is_server=False,
            is_async=False,
            name="test_hmac_client",
            use_hmac_encryption=True,
        )
        try:
            forged = bytearray(client._prepare_data({"message": "forged"}))
            forged[-1] ^= 1
            client.send_raw(bytes(forged))
            client.put({"message": "hello"})
            with pytest.raises(FrameAuthError, match="^HMAC verification failed$") as failed:
                server.get(timeout=5)
            assert isinstance(failed.value, RuntimeError)
            assert server.get(timeout=5) == {"message": "hello"}
        finally:
            for queue in (client, server):
                queue.socket.setsockopt(zmq.LINGER, 0)
                queue.close()

    def test_encoded_size_is_the_size_of_the_frame_put_sends(self):
        """encoded_size() is the length of the one signed frame that put() sends."""
        context = zmq.Context()
        raw = context.socket(zmq.PAIR)
        port = raw.bind_to_random_port("tcp://127.0.0.1")
        client = ZeroMqQueue(
            address=(f"tcp://127.0.0.1:{port}", b"k" * 32),
            socket_type=zmq.PAIR,
            is_server=False,
            is_async=False,
            name="test_size_client",
            use_hmac_encryption=True,
        )
        try:
            obj = {"message": "hello", "value": 2**64 - 1}
            client.put(obj)
            assert raw.poll(timeout=5000)
            assert len(raw.recv()) == ZeroMqQueue.encoded_size(obj)
        finally:
            client.socket.setsockopt(zmq.LINGER, 0)
            client.close()
            raw.close(linger=0)
            context.term()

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

    def test_socket_options_hold_for_a_peer_accepted_after_the_bind(self):
        """socket_options hold for every peer that the server accepts after its bind.

        The queue sets them after its unlimited high-water marks and before it binds: a frame
        within MAXMSGSIZE is queued, and a peer that sends a larger one is disconnected before
        the frame is queued.
        """
        from queue import Empty

        from zmq.utils.monitor import recv_monitor_message

        limit = 64
        server = ZeroMqQueue(
            is_server=True,
            name="test_options_server",
            socket_options={zmq.RCVHWM: 1, zmq.MAXMSGSIZE: limit},
        )
        monitor = server.socket.get_monitor_socket(zmq.EVENT_ACCEPTED | zmq.EVENT_DISCONNECTED)
        client = ZeroMqQueue(address=server.address, is_server=False, name="test_options_client")
        peer_context = zmq.Context()
        peer = peer_context.socket(zmq.PAIR)

        def wait_for(event: int) -> None:
            while monitor.poll(timeout=5000):
                if recv_monitor_message(monitor)["event"] == event:
                    return
            pytest.fail(f"no socket event {event} within 5 s")

        try:
            assert server.socket.getsockopt(zmq.RCVHWM) == 1
            assert server.socket.getsockopt(zmq.MAXMSGSIZE) == limit
            client.put(1)  # a few pickled bytes and the 32-byte HMAC
            assert server.get(timeout=5) == 1
            client.socket.setsockopt(zmq.LINGER, 0)
            client.close()
            wait_for(zmq.EVENT_DISCONNECTED)
            # A peer the server accepts only now, with a frame one byte over the limit.
            peer.connect(server.address[0])
            wait_for(zmq.EVENT_ACCEPTED)
            peer.send(b"\0" * (limit + 1))
            wait_for(zmq.EVENT_DISCONNECTED)
            with pytest.raises(Empty):
                server.get(timeout=0)
        finally:
            peer.close(linger=0)
            peer_context.term()
            if client.socket is not None:
                client.socket.setsockopt(zmq.LINGER, 0)
            client.close()
            server.socket.disable_monitor()
            monitor.close(linger=0)
            server.socket.setsockopt(zmq.LINGER, 0)
            server.close()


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
