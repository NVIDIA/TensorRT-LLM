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
import hashlib
import hmac
import math
import os
import pickle  # nosec B403
import threading
import time
import traceback
from queue import Empty, Queue
from typing import Any, Callable, NamedTuple, Optional

import zmq
import zmq.asyncio

from tensorrt_llm.logger import logger

from .._utils import nvtx_mark, nvtx_range_debug
from ..llmapi.utils import (ManagedThread, enable_llm_debug, logger_debug,
                            print_colored)

# Linger applied by ZeroMqQueue.close() to a socket still at zmq's infinite
# default, so closing never waits forever for a peer that has exited.
CLOSE_LINGER_MS = 1000
# Protocol 5 writes large buffers (PickleBuffer) into the payload without an extra copy.
_PICKLE_PROTOCOL = pickle.HIGHEST_PROTOCOL

# serve_engine.v1 frames (tensorrt_llm/executor/zmq_wire/transport.py) start with this
# magic byte and one of these channel tags; pickled messages start with 0x80.
SERVE_ENGINE_FRAME_MAGIC = 0x53
SERVE_ENGINE_CHANNEL_TAGS = frozenset((1, 2, 3, 4, 5, 6))
# 6-byte header + 32-byte HMAC-SHA256.
SERVE_ENGINE_MIN_FRAME_SIZE = 38


class RawServeEngineFrame(NamedTuple):
    """An authenticated serve_engine.v1 frame returned by ZeroMqQueue.get() unparsed."""
    data: bytes


class ZeroMqQueue:
    ''' A Queue-like container for IPC using ZeroMQ. '''

    socket_type_str = {
        zmq.PAIR: "PAIR",
        zmq.PULL: "PULL",
        zmq.PUSH: "PUSH",
        zmq.ROUTER: "ROUTER",
        zmq.DEALER: "DEALER",
    }

    _zmq_debug_enabled: bool = False
    _zmq_thread_id: Optional[int] = None
    _serve_engine_wire_enabled = False
    _serve_engine_wire_strict = False

    def __init__(self,
                 address: Optional[tuple[str, Optional[bytes]]] = None,
                 *,
                 socket_type: int = zmq.PAIR,
                 is_server: bool,
                 is_async: bool = False,
                 name: Optional[str] = None,
                 use_hmac_encryption: bool = True,
                 recv_timeout: Optional[float] = None,
                 serve_engine_wire_enabled: bool = False,
                 serve_engine_wire_strict: bool = False,
                 socket_options: Optional[dict[int, int]] = None):
        '''
        Parameters:
            address (tuple[str, Optional[bytes]], optional): The address (tcp-ip_port, hmac_auth_key) for the IPC. Defaults to None. If hmac_auth_key is None and use_hmac_encryption is False, the queue will not use HMAC encryption.
            socket_type (int): The type of socket to use. Defaults to zmq.PAIR.
            is_server (bool): Whether the current process is the server or the client.
            is_async (bool): Whether to use asyncio for the socket. Defaults to False.
            name (str, optional): The name of the queue. Defaults to None.
            use_hmac_encryption (bool): Whether to use HMAC encryption for pickled data. Defaults to True.
            recv_timeout (float, optional): Non-negative receive timeout in seconds,
                rounded up to milliseconds. Zero is nonblocking. Configured once
                on the socket, without polling before each receive.
            serve_engine_wire_enabled (bool): Whether get() returns authenticated serve_engine.v1
                frames (magic 0x53) as RawServeEngineFrame instead of unpickling them. Defaults to False.
            serve_engine_wire_strict (bool): Whether get() rejects every message that is not a
                serve_engine.v1 frame before unpickling it. Defaults to False.
            socket_options (dict[int, int], optional): ZMQ socket options to apply before bind or connect. Defaults to None.
        '''

        if not use_hmac_encryption:
            raise RuntimeError(
                "use_hmac_encryption HMAC encryption is always required. Turning off HMAC encryption risks security vulnerability of unauthorized data serialization and deserialization. "
            )

        recv_timeout_ms: Optional[int] = None
        if recv_timeout is not None:
            max_rcvtimeo_ms = (1 << 31) - 1
            if isinstance(recv_timeout,
                          bool) or not isinstance(recv_timeout, (int, float)):
                raise ValueError("recv_timeout must be non-negative and finite")
            if isinstance(recv_timeout, int):
                if recv_timeout < 0 or recv_timeout * 1000 > max_rcvtimeo_ms:
                    raise ValueError(
                        "recv_timeout must be non-negative and within int32 milliseconds"
                    )
                recv_timeout_ms = recv_timeout * 1000
            else:
                if not math.isfinite(recv_timeout) or recv_timeout < 0:
                    raise ValueError(
                        "recv_timeout must be non-negative and finite")
                if recv_timeout > max_rcvtimeo_ms / 1000:
                    raise ValueError(
                        "recv_timeout must be non-negative and within int32 milliseconds"
                    )
                timeout_ms = math.ceil(recv_timeout * 1000)
                if timeout_ms > max_rcvtimeo_ms:
                    raise ValueError(
                        "recv_timeout must be non-negative and within int32 milliseconds"
                    )
                recv_timeout_ms = timeout_ms

        self.socket_type = socket_type
        self.address_endpoint = address[
            0] if address is not None else "tcp://127.0.0.1:*"
        self.is_server = is_server
        self.context = zmq.Context() if not is_async else zmq.asyncio.Context()
        self.poller = None
        self.socket = None

        self._setup_done = False
        self.name = name
        self.socket = self.context.socket(socket_type)
        self.socket.set_hwm(0)
        if socket_options:
            for option, value in socket_options.items():
                self.socket.setsockopt(option, value)
        if recv_timeout_ms is not None:
            self.socket.setsockopt(zmq.RCVTIMEO, recv_timeout_ms)

        # For ROUTER sockets, track the last identity to enable replies. For now we assume there is only one client in our case.
        self._last_identity = None

        self.hmac_key = address[1] if address is not None else None
        self.use_hmac_encryption = use_hmac_encryption
        self._serve_engine_wire_enabled = bool(serve_engine_wire_enabled
                                               or serve_engine_wire_strict)
        self._serve_engine_wire_strict = bool(serve_engine_wire_strict)
        # Run on the receiving thread between receiving a message and parsing it.
        self.parse_gate: Optional[Callable[[], None]] = None

        self._setup_lock = threading.Lock()

        # Thread safety debugging
        self._zmq_thread_id = None
        self._zmq_debug_enabled = os.environ.get('TLLM_LLMAPI_ZMQ_DEBUG',
                                                 '0') != '0'

        # Check HMAC key condition
        if self.use_hmac_encryption and not self.is_server and self.hmac_key is None:
            raise ValueError(
                "Client must receive HMAC key when encryption is enabled")
        elif not self.use_hmac_encryption and self.hmac_key is not None:
            raise ValueError(
                "Server and client should not receive HMAC key when encryption is disabled"
            )
        if self._serve_engine_wire_strict and not self.use_hmac_encryption:
            raise ValueError(
                "serve_engine_wire_strict requires use_hmac_encryption=True")

        if self.should_bind_socket():
            self.socket.bind(
                self.address_endpoint
            )  # Binds to the address and occupy a port immediately
            self.address_endpoint = self.socket.getsockopt(
                zmq.LAST_ENDPOINT).decode()
            logger_debug(
                f"Server [{name}] bound to {self.address_endpoint} in {self.socket_type_str[socket_type]}\n",
                "green")

            if self.use_hmac_encryption and not self.hmac_key:
                # Initialize HMAC key for pickle encryption
                logger.info(f"Generating a new HMAC key for server {self.name}")
                self.hmac_key = os.urandom(32)

            self.address = (self.address_endpoint, self.hmac_key)

    def should_bind_socket(self) -> bool:
        """
        Determine if socket should bind vs connect based on type and role.

        ZMQ binding conventions:
        - PAIR: server binds, client connects (1-to-1 bidirectional)
        - PULL: server binds to receive from multiple PUSH sockets
        - PUSH: server binds when acting as message source
        - ROUTER: always binds to handle multiple clients

        Returns:
            True if socket should bind, False if it should connect
        """
        # Server binds for PAIR, PULL, PUSH patterns
        if self.is_server and self.socket_type in (zmq.PAIR, zmq.PULL,
                                                   zmq.PUSH):
            return True

        # ROUTER always binds (multi-client pattern)
        if self.socket_type == zmq.ROUTER:
            return True

        # Client connects for all other cases
        return False

    def setup_lazily(self):
        # Early return if setup is already done
        if self._setup_done:
            return

        with self._setup_lock:
            if self._setup_done:
                return

            if not self.is_server:
                logger_debug(
                    f"Client [{self.name}] connecting to {self.address_endpoint} in {self.socket_type_str[self.socket_type]}\n",
                    "green")
                self.socket.connect(self.address_endpoint)

            self.poller = zmq.Poller()
            self.poller.register(self.socket, zmq.POLLIN)
            # Done only once the connect and the poller are: a setup that raised runs again at
            # the next use, which never gets a socket left half set up.
            self._setup_done = True

    def _check_thread_safety(self):
        """Check if the current thread is the same as the thread that first used the socket."""
        if not self._zmq_debug_enabled:
            return

        current_thread_id = threading.get_ident()

        if self._zmq_thread_id is None:
            # First call - capture the thread ID
            self._zmq_thread_id = current_thread_id
            logger_debug(
                f"ZMQ socket [{self.name}] initialized on thread {current_thread_id}",
                "cyan")
        elif self._zmq_thread_id != current_thread_id:
            # Thread mismatch - raise error
            raise RuntimeError(
                f"ZMQ thread safety violation detected in [{self.name}]: "
                f"Socket created on thread {self._zmq_thread_id}, "
                f"but accessed from thread {current_thread_id}. "
                f"ZMQ sockets are not thread-safe!")

    def transfer_thread_ownership(self) -> None:
        """Clear the recorded owning thread after a full memory barrier (e.g. thread join).

        libzmq permits migrating a socket across threads when synchronized by a
        full barrier such as ``Thread.join()``. Call this only after the prior
        owning thread has exited and will no longer touch the socket.
        """
        self._zmq_thread_id = None

    def poll(self, timeout: int) -> bool:
        """
        Parameters:
            timeout (int): Timeout in seconds
        """
        self.setup_lazily()
        self._check_thread_safety()

        events = dict(self.poller.poll(timeout=timeout * 1000))
        if self.socket in events and events[self.socket] == zmq.POLLIN:
            return True
        else:
            return False

    def fileno(self) -> int:
        """The socket's ``zmq.FD``, for an event loop outside ZeroMQ.

        It turns readable when the socket has events to handle, such as an
        arriving message, and stays so until a call on the socket (``poll``,
        ``get``, ``drain``) handles them. Readable does not mean that a message
        is ready: ``poll(0)`` says. Use it from the thread that uses the socket.

        Raises:
            RuntimeError: The queue is closed.
        """
        socket = self.socket
        if socket is None:
            raise RuntimeError(f"ZeroMqQueue [{self.name}] is closed")
        self.setup_lazily()
        self._check_thread_safety()
        return socket.getsockopt(zmq.FD)

    def put(self, obj: Any, routing_id: Optional[bytes] = None):
        self.setup_lazily()
        self._check_thread_safety()
        with nvtx_range_debug("send", color="blue", category="IPC"):
            if self.use_hmac_encryption or self.socket_type == zmq.ROUTER:
                # Need manual serialization for encryption or ROUTER multipart
                data = self._prepare_data(obj)
                self._send_data(data, routing_id=routing_id)
            else:
                # Standard socket without encryption - use pyobj directly
                self.socket.send_pyobj(obj, protocol=_PICKLE_PROTOCOL)

    def put_nowait(self, obj: Any, routing_id: Optional[bytes] = None):
        """Send an object without waiting for a writable peer.

        Raises:
            zmq.Again: If the socket cannot accept the message immediately.
        """
        self.setup_lazily()
        self._check_thread_safety()
        with nvtx_range_debug("send", color="blue", category="IPC"):
            if self.use_hmac_encryption or self.socket_type == zmq.ROUTER:
                data = self._prepare_data(obj)
                self._send_data(data, flags=zmq.NOBLOCK, routing_id=routing_id)
            else:
                self.socket.send_pyobj(obj,
                                       flags=zmq.NOBLOCK,
                                       protocol=_PICKLE_PROTOCOL)

    def put_noblock(self,
                    obj: Any,
                    *,
                    retry: int = 1,
                    wait_time: float = 0.001):
        '''
        Put an object into the queue without blocking, and retry if the send fails.
        NOTE: It won't raise any error if the send fails.

        Parameters:
            obj (Any): The object to send.
            retry (int): The number of times to retry sending the object.
            wait_time (float): The time to wait before retrying.
        '''

        assert retry >= 0 and retry <= 10, "Retry must be between 0 and 10, adjust the wait_time if needed"

        self.setup_lazily()
        self._check_thread_safety()
        with nvtx_range_debug("send", color="blue", category="IPC"):

            data = self._prepare_data(obj)
            try:
                self._send_data(data, flags=zmq.NOBLOCK)
            except zmq.Again:
                if retry > 0:
                    time.sleep(wait_time)
                    self.put_noblock(obj, retry=retry - 1, wait_time=wait_time)
                else:
                    logger.error(f"Failed to send object: {obj}")

    async def put_async(self, obj: Any, routing_id: Optional[bytes] = None):
        self.setup_lazily()
        self._check_thread_safety()
        try:
            if self.use_hmac_encryption or self.socket_type == zmq.ROUTER:
                # Need manual serialization for encryption or ROUTER multipart
                data = self._prepare_data(obj)
                await self._send_data_async(data, routing_id=routing_id)
            else:
                # Standard socket without encryption
                await self.socket.send_pyobj(obj, protocol=_PICKLE_PROTOCOL)
        except TypeError as e:
            logger.error(f"Cannot pickle {obj}")
            raise e
        except Exception as e:
            logger.error(f"Error sending object: {e}")
            logger.error(traceback.format_exc())
            raise e

        nvtx_mark("ipc.send", color="blue", category="IPC")

    async def put_async_noblock(self, obj: Any):
        self.setup_lazily()
        self._check_thread_safety()
        try:
            if self.use_hmac_encryption:
                data = pickle.dumps(obj, _PICKLE_PROTOCOL)  # nosec B301
                signed_data = self._sign_data(data)
                await self.socket.send(signed_data, flags=zmq.NOBLOCK)
            else:
                await self.socket.send_pyobj(obj,
                                             flags=zmq.NOBLOCK,
                                             protocol=_PICKLE_PROTOCOL)
        except Exception as e:
            logger.error(f"Error sending object: {e}")
            logger.error(traceback.format_exc())
            raise e

    def get(self, timeout: Optional[float] = None) -> Any:
        """Receive an object from the queue.

        Args:
            timeout: If ``None`` (default), receive using the socket's
                configured timeout (blocking indefinitely by default).
                If a non-negative float, poll for up to that many seconds.
                Raise ``queue.Empty`` if no message arrives in time.
        """
        self.setup_lazily()
        self._check_thread_safety()
        if timeout is not None:
            # ``zmq.Socket.poll`` takes timeout in milliseconds; convert
            # from seconds. ``poll`` returns 0 when the timeout fires
            # without any event on the socket.
            if not self.socket.poll(timeout=int(timeout * 1000)):
                raise Empty()
        try:
            return self._recv_data()
        except zmq.Again:
            raise Empty() from None

    def drain(self) -> list[Any]:
        """Non-blocking drain: return all currently available messages without waiting."""
        self.setup_lazily()
        self._check_thread_safety()
        results = []
        while self.socket.poll(timeout=0):
            results.append(self._recv_data())
        return results

    async def get_async(self) -> Any:
        self.setup_lazily()
        self._check_thread_safety()
        return await self._recv_data_async()

    async def get_async_noblock(self,
                                timeout: float = 0.5,
                                return_identity: bool = False) -> Any:
        """Get data with timeout using polling to avoid message drops.

        This method uses ZMQ's NOBLOCK flag with polling instead of asyncio.wait_for
        to prevent cancelling recv operations which can cause message drops.

        Args:
            timeout: Timeout in seconds
            return_identity: Whether to return the identity of the sender (for ROUTER sockets)

        Returns:
            The received object, or (object, identity) if return_identity is True

        Raises:
            asyncio.TimeoutError: If timeout is reached without receiving data
        """
        self.setup_lazily()
        self._check_thread_safety()

        # Use polling loop instead of asyncio.wait_for to avoid cancelling recv
        # which can cause message drops
        deadline = asyncio.get_event_loop().time() + timeout
        while True:
            if self.socket.get(zmq.EVENTS) & zmq.POLLIN:
                try:
                    if self.socket_type == zmq.ROUTER:
                        identity, data = await self.socket.recv_multipart(
                            flags=zmq.NOBLOCK)
                        self._last_identity = identity
                        obj = self._parse_data(data)
                        if return_identity:
                            return obj, identity
                        else:
                            return obj
                    else:
                        if self.use_hmac_encryption:
                            data = await self.socket.recv(flags=zmq.NOBLOCK)
                            obj = self._parse_data(data)
                        elif self._serve_engine_wire_strict:
                            from .zmq_wire.transport import StrictProtoWireError
                            raise StrictProtoWireError(
                                "Strict serve_engine ZMQ mode forbids unencrypted recv_pyobj()"
                            )
                        else:
                            obj = await self.socket.recv_pyobj(flags=zmq.NOBLOCK
                                                               )

                        if return_identity:
                            return obj, None
                        else:
                            return obj
                except zmq.Again as exc:
                    # Readiness can become stale. PyZMQ's failed receive Future
                    # retains its exception; break the traceback cycle so it
                    # cannot retain this frame and later payloads with GC off.
                    exc.__traceback__ = None
            # Keep the wait outside the exception handler so its traceback
            # cannot remain active while this coroutine receives another item.
            remaining_ms = int(
                (deadline - asyncio.get_event_loop().time()) * 1000)
            if remaining_ms <= 0:
                raise asyncio.TimeoutError()
            # Use async poller to wait for data without busy-polling on a
            # fixed interval, which avoids latency spikes from sleep(0.01)
            async_poller = zmq.asyncio.Poller()
            async_poller.register(self.socket, zmq.POLLIN)
            try:
                events = await async_poller.poll(timeout=remaining_ms)
            finally:
                async_poller.unregister(self.socket)
            if not events:
                raise asyncio.TimeoutError()

    def close(self):
        """Close the socket and terminate the queue's context.

        ``context.term()`` blocks until every message queued on the socket has
        been sent or the socket's linger expires. A socket left at zmq's
        infinite default linger (-1) is given ``CLOSE_LINGER_MS`` first, so a
        message addressed to a peer that has already exited cannot block
        teardown forever. A linger set explicitly by the caller is kept.
        """
        if getattr(self, "socket", None):
            if self.socket.getsockopt(zmq.LINGER) < 0:
                self.socket.setsockopt(zmq.LINGER, CLOSE_LINGER_MS)
            self.socket.close()
            self.socket = None
        if getattr(self, "context", None):
            self.context.term()
            self.context = None

    def _verify_hmac(self, data: bytes, actual_hmac: bytes) -> bool:
        """Verify the HMAC of received pickle data."""
        expected_hmac = hmac.new(self.hmac_key, data, hashlib.sha256).digest()
        return hmac.compare_digest(expected_hmac, actual_hmac)

    def _sign_data(self, data_before_encoding: bytes) -> bytes:
        """Generate HMAC for data."""
        hmac_signature = hmac.new(self.hmac_key, data_before_encoding,
                                  hashlib.sha256).digest()
        return data_before_encoding + hmac_signature

    def abandon_on_del(self) -> None:
        """Suppress socket/context teardown in ``__del__``.

        Use only when another live thread is still blocked on the underlying
        ZMQ socket past shutdown timeout so GC finalization cannot trigger a
        cross-thread ``close()``/``term()`` on libzmq.
        """
        self._skip_del_close = True

    def __del__(self):
        if getattr(self, "_skip_del_close", False):
            return
        self.close()

    def _prepare_data(self, obj: Any) -> bytes:
        """Serialize object and optionally add HMAC signature."""
        data = pickle.dumps(obj, _PICKLE_PROTOCOL)  # nosec B301
        if self.use_hmac_encryption:
            return self._sign_data(data)
        return data

    @classmethod
    def encoded_size(cls, obj: Any) -> int:
        """Return the size in bytes of the one frame that ``put`` sends for ``obj``.

        Every queue signs its frames, and the size does not depend on the key,
        so it can bound a queue's frames (``zmq.MAXMSGSIZE``) before any queue
        exists. It is measured with ``_prepare_data`` itself, on an instance
        that opens no socket.
        """
        encoder = cls.__new__(cls)
        encoder.use_hmac_encryption = True
        encoder.hmac_key = bytes(32)
        return len(encoder._prepare_data(obj))

    def _parse_data(self, data: bytes) -> Any:
        """Parse data and optionally verify HMAC signature.

        Raises:
            FrameAuthError: The HMAC does not match, for a pickled message as
                for a serve_engine.v1 frame. It is a RuntimeError.
        """
        if self._serve_engine_wire_enabled:
            raw = self._parse_serve_engine_frame(data)
            if raw is not None:
                return raw
        if self.use_hmac_encryption:
            # Split data and HMAC
            message_data = data[:-32]
            actual_hmac = data[-32:]

            # Verify HMAC
            if not self._verify_hmac(message_data, actual_hmac):
                from .zmq_wire.transport import FrameAuthError
                raise FrameAuthError("HMAC verification failed")

            return pickle.loads(message_data)  # nosec B301
        else:
            return pickle.loads(data)  # nosec B301

    def _parse_serve_engine_frame(
            self, data: bytes) -> Optional["RawServeEngineFrame"]:
        """Return an authenticated serve_engine.v1 frame, or None for a pickled message.

        The HMAC of a serve_engine.v1 frame is verified before the frame is returned. Frames
        starting with the serve_engine magic byte (0x53) are never passed to pickle.loads:
        truncated frames and unknown channel tags raise FrameFormatError, and bad signatures
        raise FrameAuthError (a RuntimeError subclass). In strict mode any other message is
        also rejected before pickle.loads.
        """
        if (self.use_hmac_encryption and data
                and data[0] == SERVE_ENGINE_FRAME_MAGIC):
            from .zmq_wire.transport import FrameAuthError, FrameFormatError
            if len(data) < SERVE_ENGINE_MIN_FRAME_SIZE:
                raise FrameFormatError(
                    f"Truncated serve_engine frame: {len(data)}B < minimum "
                    f"{SERVE_ENGINE_MIN_FRAME_SIZE}B")
            if not self.hmac_key or not self._verify_hmac(
                    data[:-32], data[-32:]):
                raise FrameAuthError("HMAC verification failed")
            if data[1] not in SERVE_ENGINE_CHANNEL_TAGS:
                raise FrameFormatError(
                    f"Unknown serve_engine channel_tag {data[1]!r} in frame")
            return RawServeEngineFrame(data)
        if self._serve_engine_wire_strict:
            from .zmq_wire.transport import StrictProtoWireError
            raise StrictProtoWireError(
                f"Strict serve_engine ZMQ mode rejected a non-serve_engine message "
                f"(len={len(data)}, first_byte={data[0] if data else None!r}) "
                "before pickle.loads")
        return None

    def _send_data(self,
                   data: bytes,
                   flags: int = 0,
                   routing_id: Optional[bytes] = None):
        """Send data using appropriate API based on socket type."""
        if self.socket_type == zmq.ROUTER:
            identity = routing_id if routing_id is not None else self._last_identity
            if identity is None:
                raise ValueError("ROUTER socket requires identity")
            self.socket.send_multipart([identity, data], flags=flags)
        else:
            self.socket.send(data, flags=flags)

    def send_raw(self, data: bytes) -> None:
        """Send pre-serialized bytes, such as a signed serve_engine.v1 frame."""
        self.setup_lazily()
        self._check_thread_safety()
        self._send_data(data)

    def send_raw_noblock(self,
                         data: bytes,
                         *,
                         retry: int = 1,
                         wait_time: float = 0.001,
                         timeout_ms: Optional[int] = None) -> bool:
        """Send pre-serialized bytes without blocking, retrying like ``put_noblock``.

        When ``timeout_ms`` is provided, polls for ``zmq.POLLOUT`` up to that
        bounded budget so lazy connection handshakes and transient backpressure
        succeed without blocking indefinitely.

        Returns whether the bytes were sent; like ``put_noblock`` it logs
        instead of raising when the peer does not take them.
        """
        if self.socket is None:
            logger.warning(
                f"Failed to send {len(data)} raw bytes on {self.name}: socket is closed"
            )
            return False
        try:
            self.setup_lazily()
        except (AttributeError, zmq.ZMQError) as exc:
            if isinstance(exc, zmq.ZMQError) and exc.errno not in (zmq.ENOTSOCK,
                                                                   zmq.ETERM):
                raise
            logger.warning(
                f"Failed to send {len(data)} raw bytes on {self.name}: {exc}")
            return False
        self._check_thread_safety()
        if timeout_ms is not None:
            if timeout_ms < 0:
                raise ValueError(f"timeout_ms must be >= 0, got {timeout_ms}")
            deadline = time.monotonic() + (timeout_ms / 1000.0)
            while True:
                sock = self.socket
                if sock is None:
                    logger.warning(
                        f"Failed to send {len(data)} raw bytes on {self.name}: socket is closed"
                    )
                    return False
                try:
                    try:
                        self._send_data(data, flags=zmq.NOBLOCK)
                        return True
                    except zmq.Again:
                        remaining_s = deadline - time.monotonic()
                        if remaining_s <= 0:
                            break
                        remaining_ms = max(1, math.ceil(remaining_s * 1000))
                        events = sock.poll(remaining_ms, zmq.POLLOUT)
                except AttributeError:
                    logger.warning(
                        f"Failed to send {len(data)} raw bytes on {self.name}: socket is closed"
                    )
                    return False
                except zmq.ZMQError as exc:
                    if exc.errno in (zmq.ENOTSOCK, zmq.ETERM):
                        logger.warning(
                            f"Failed to send {len(data)} raw bytes on {self.name}: {exc}"
                        )
                        return False
                    raise
                if events == 0 and time.monotonic() >= deadline:
                    break
            logger.warning(
                f"Failed to send {len(data)} raw bytes on {self.name} within {timeout_ms}ms"
            )
            return False

        assert 0 <= retry <= 10, "Retry must be between 0 and 10, adjust the wait_time if needed"
        for attempt in range(retry + 1):
            if self.socket is None:
                logger.warning(
                    f"Failed to send {len(data)} raw bytes on {self.name}: socket is closed"
                )
                return False
            try:
                self._send_data(data, flags=zmq.NOBLOCK)
                return True
            except zmq.Again:
                if attempt < retry:
                    time.sleep(wait_time)
            except AttributeError:
                logger.warning(
                    f"Failed to send {len(data)} raw bytes on {self.name}: socket is closed"
                )
                return False
            except zmq.ZMQError as exc:
                if exc.errno in (zmq.ENOTSOCK, zmq.ETERM):
                    logger.warning(
                        f"Failed to send {len(data)} raw bytes on {self.name}: {exc}"
                    )
                    return False
                raise
        logger.error(f"Failed to send {len(data)} raw bytes on {self.name}")
        return False

    async def _send_data_async(self,
                               data: bytes,
                               routing_id: Optional[bytes] = None):
        """Async version of _send_data."""
        if self.socket_type == zmq.ROUTER:
            identity = routing_id if routing_id is not None else self._last_identity
            if identity is None:
                raise ValueError("ROUTER socket requires identity")
            await self.socket.send_multipart([identity, data])
        else:
            await self.socket.send(data)

    def _recv_data(self, return_identity: bool = False) -> Any:
        """Receive data using appropriate API based on socket type."""
        if self.socket_type == zmq.ROUTER:
            identity, data = self.socket.recv_multipart()
            self._last_identity = identity  # Store for replies
            self._wait_for_parse_gate()
            obj = self._parse_data(data)
            if return_identity:
                return obj, identity
            return obj
        else:
            if self.use_hmac_encryption:
                data = self.socket.recv()
                self._wait_for_parse_gate()
                obj = self._parse_data(data)
            elif self._serve_engine_wire_strict:
                from .zmq_wire.transport import StrictProtoWireError
                raise StrictProtoWireError(
                    "Strict serve_engine ZMQ mode forbids unencrypted recv_pyobj()"
                )
            else:
                obj = self.socket.recv_pyobj()

            if return_identity:
                return obj, None
            return obj

    def _wait_for_parse_gate(self):
        if self.parse_gate is not None:
            self.parse_gate()

    async def _recv_data_async(self, return_identity: bool = False) -> Any:
        """Async version of _recv_data."""
        if self.socket_type == zmq.ROUTER:
            identity, data = await self.socket.recv_multipart()
            self._last_identity = identity  # Store for replies
            obj = self._parse_data(data)
            if return_identity:
                return obj, identity
            return obj
        else:
            if self.use_hmac_encryption:
                data = await self.socket.recv()
                obj = self._parse_data(data)
            elif self._serve_engine_wire_strict:
                from .zmq_wire.transport import StrictProtoWireError
                raise StrictProtoWireError(
                    "Strict serve_engine ZMQ mode forbids unencrypted recv_pyobj()"
                )
            else:
                obj = await self.socket.recv_pyobj()

            if return_identity:
                return obj, None
            return obj

    def notify_with_retry(self, message, max_retries=5, timeout=1):
        """
        Notify with automatic retry on failure (for DEALER socket pattern).

        Args:
            message: Message to send
            max_retries: Maximum retry attempts (default: 5)
            timeout: Timeout in seconds for each attempt (default: 1)

        Returns:
            bool: True if acknowledgment received, False if failed after all retries
        """
        if self.socket_type != zmq.DEALER:
            raise ValueError(
                "notify_with_retry is only supported for DEALER socket for now")

        self._check_thread_safety()
        retry_count = 0

        while retry_count < max_retries:
            try:
                self.put(message)
                # Wait for ACK with timeout
                if self.poll(timeout):
                    self.get()
                    return True
                else:
                    retry_count += 1

            except Exception as e:
                logger.error(f"Failed to notify with retry: {e}")
                retry_count += 1

        return False


IpcQueue = ZeroMqQueue


class FusedIpcQueue:
    ''' A Queue-like container for IPC with optional message batched. '''

    def __init__(self,
                 address: Optional[tuple[str, Optional[bytes]]] = None,
                 *,
                 is_server: bool,
                 fuse_message=False,
                 fuse_size=100000,
                 error_queue=None,
                 queue_cls=ZeroMqQueue,
                 **kwargs):

        self.queue = queue_cls(address=address, is_server=is_server, **kwargs)
        self.fuse_message = fuse_message
        self.error_queue = error_queue
        self.fuse_size = fuse_size
        self._message_counter = 0
        self._obj_counter = 0
        self._send_thread = None
        self.sending_queue = Queue() if fuse_message else None

    def setup_sender(self):
        if not self.fuse_message or self._send_thread is not None:
            return

        def send_task():
            while True:
                qsize = self.sending_queue.qsize()
                if qsize > 0:
                    qsize = min(self.fuse_size, qsize)
                    self._obj_counter += qsize
                    message = [
                        self.sending_queue.get_nowait() for _ in range(qsize)
                    ]
                    self.queue.put(message)
                    self._message_counter += 1
                else:
                    time.sleep(0.001)

        self._send_thread = ManagedThread(send_task,
                                          name="fused_send_thread",
                                          error_queue=self.error_queue)
        self._send_thread.start()

    def put(self, obj: Any):
        self.setup_sender()
        if self.fuse_message:
            self.sending_queue.put_nowait(obj)
        else:
            batch = obj if isinstance(obj, list) else [obj]
            self.queue.put(batch)

    def get(self, timeout: Optional[float] = None) -> object:
        if timeout is None:
            return self.queue.get()
        return self.queue.get(timeout=timeout)

    @property
    def address(self) -> tuple[str, Optional[bytes]]:
        return self.queue.address

    def abandon_on_del(self) -> None:
        """Suppress queue teardown in ``__del__`` when a live thread still uses the socket."""
        self._skip_del_close = True
        abandon = getattr(self.queue, "abandon_on_del", None)
        if callable(abandon):
            abandon()

    def __del__(self):
        if getattr(self, "_skip_del_close", False):
            return
        self.close()

    def print_fuse_stats(self):
        if self._message_counter > 0:
            print_colored(
                f"IPCQueue: {self._message_counter} messages, {self._obj_counter} objects sent, average: {self._obj_counter/self._message_counter}.\n",
                "green")

    def close(self):
        self.queue.close()

        if self._send_thread is not None:
            self._send_thread.stop()
            self._send_thread.join()
            self._send_thread = None

        if enable_llm_debug():
            self.print_fuse_stats()
