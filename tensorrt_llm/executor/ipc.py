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
# Bounded number of immediately-readable rejected frames skipped on bound
# listener zero-timeout poll(0) / get(timeout=0) and drain() calls so a ready
# valid frame behind invalid traffic is still observed without spinning.
_MAX_ZERO_TIMEOUT_DROPS = 64
# Protocol 5 writes large buffers (PickleBuffer) into the payload without an extra copy.
_PICKLE_PROTOCOL = pickle.HIGHEST_PROTOCOL
# Poll interval (ms) for interruptible synchronous sends while waiting for zmq.POLLOUT.
_INTERRUPTIBLE_SEND_POLL_MS = 50


class RequestSendCancelled(RuntimeError):
    """A synchronous IPC send stopped because its caller cancelled it."""


# serve_engine.v1 frames (tensorrt_llm/executor/zmq_wire/transport.py) start with this
# magic byte and one of these channel tags; pickled messages start with 0x80.
SERVE_ENGINE_FRAME_MAGIC = 0x53
SERVE_ENGINE_CHANNEL_TAGS = frozenset((1, 2, 3, 4, 5, 6))
# 6-byte header + 32-byte HMAC-SHA256.
SERVE_ENGINE_MIN_FRAME_SIZE = 38


class HmacVerificationError(RuntimeError):
    """Raised on connected sockets or direct _parse_data() calls on HMAC failure.

    Bound listener sockets drop unauthenticated frames with a warning.
    """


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
    _staged_message: Optional[tuple[bytes, Optional[bytes]]] = None
    _recv_timeout_ms: Optional[int] = None
    parse_gate: Optional[Callable[[], None]] = None
    authenticated_parse_gate: Optional[Callable[[], None]] = None
    is_async: bool = False
    is_server: bool = False
    name: Optional[str] = None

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
                 socket_options: Optional[dict[int, int]] = None,
                 socket_setup: Optional[Callable[[zmq.Socket],
                                                 Callable[[], None]]] = None):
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
            socket_setup: Configure the socket before bind or connect. Return a cleanup callback for the queue context.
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
        self.is_async = is_async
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
        effective_rcvtimeo_ms = self.socket.getsockopt(zmq.RCVTIMEO)
        self._recv_timeout_ms: Optional[int] = (
            effective_rcvtimeo_ms if effective_rcvtimeo_ms >= 0 else None)

        # For ROUTER sockets, track the last identity to enable replies. For now we assume there is only one client in our case.
        self._last_identity = None

        self.hmac_key = address[1] if address is not None else None
        self.use_hmac_encryption = use_hmac_encryption
        self._serve_engine_wire_enabled = bool(serve_engine_wire_enabled
                                               or serve_engine_wire_strict)
        self._serve_engine_wire_strict = bool(serve_engine_wire_strict)
        # Run on the receiving thread between receiving a message and parsing it.
        self.parse_gate: Optional[Callable[[], None]] = None
        self.authenticated_parse_gate: Optional[Callable[[], None]] = None

        self._setup_lock = threading.Lock()
        self._monitor_sockets: list[zmq.Socket] = []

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

        self._socket_cleanup = socket_setup(
            self.socket) if socket_setup else None
        if self.should_bind_socket():
            self.socket.bind(
                self.address_endpoint
            )  # Binds to the address and occupy a port immediately
            self.address_endpoint = self.socket.getsockopt_string(
                zmq.LAST_ENDPOINT)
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
            self._setup_done = True

            if not self.is_server:
                logger_debug(
                    f"Client [{self.name}] connecting to {self.address_endpoint} in {self.socket_type_str[self.socket_type]}\n",
                    "green")
                self.socket.connect(self.address_endpoint)

            self.poller = zmq.Poller()
            self.poller.register(self.socket, zmq.POLLIN)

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

    def _is_bound_listener(self) -> bool:
        """Return True on bound listener sockets (which drop invalid inbound frames)."""
        return self.should_bind_socket()

    def poll(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for a readable message.

        On bound synchronous HMAC queues without ``parse_gate``, invalid frames
        are discarded and the first authenticated frame is staged for the next
        ``get()`` / ``drain()``. On async, gated, or connected client queues
        this remains a raw socket readiness probe.

        Parameters:
            timeout (float): Timeout in seconds
        """
        self.setup_lazily()
        self._check_thread_safety()

        if self._staged_message is not None:
            return True

        if (self.is_async or not self.use_hmac_encryption
                or self.parse_gate is not None
                or not self._is_bound_listener()):
            events = dict(self.poller.poll(timeout=timeout * 1000))
            return bool(events.get(self.socket, 0) & zmq.POLLIN)

        deadline = None if timeout < 0 else time.monotonic() + timeout
        zero_timeout_drops = 0
        while True:
            if deadline is None:
                remaining_ms = -1
            else:
                remaining_s = deadline - time.monotonic()
                remaining_ms = (max(1, math.ceil(remaining_s * 1000))
                                if remaining_s > 0 else 0)
            events = dict(self.poller.poll(timeout=remaining_ms))
            if not (events.get(self.socket, 0) & zmq.POLLIN):
                return False
            try:
                data, identity = self._recv_raw_frame(flags=zmq.NOBLOCK)
            except zmq.Again:
                if deadline is not None and time.monotonic() >= deadline:
                    return False
                continue
            if data is not None:
                if self._is_hmac_valid(data):
                    self._staged_message = (data, identity)
                    return True
                logger.warning(
                    f"Dropping unauthenticated IPC frame ({len(data)} bytes) "
                    f"on queue [{self.name}]")
            if timeout == 0:
                zero_timeout_drops += 1
                if zero_timeout_drops >= _MAX_ZERO_TIMEOUT_DROPS:
                    return False
            elif deadline is not None and time.monotonic() >= deadline:
                return False

    def _pop_staged_message(self) -> Optional[tuple[bytes, Optional[bytes]]]:
        staged = self._staged_message
        if staged is not None:
            self._staged_message = None
        return staged

    def _take_staged(self, return_identity: bool = False) -> tuple[bool, Any]:
        staged = self._pop_staged_message()
        if staged is None:
            return False, None
        return self._verify_and_parse(staged[0],
                                      staged[1],
                                      wait_parse_gate=True,
                                      hmac_verified=True,
                                      return_identity=return_identity)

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

    def _send_interruptible_loop(
        self,
        send_once: Callable[[], None],
        should_stop: Callable[[], bool],
    ) -> None:
        """Send with ``zmq.NOBLOCK``, polling for ``zmq.POLLOUT`` until sent or stopped.

        Avoids mutating ``zmq.SNDTIMEO`` on the underlying socket.
        """
        while True:
            if should_stop():
                raise RequestSendCancelled(
                    f"IPC send on [{self.name}] cancelled before delivery.")
            try:
                send_once()
                return
            except zmq.Again:
                if should_stop():
                    raise RequestSendCancelled(
                        f"IPC send on [{self.name}] cancelled before delivery."
                    ) from None
                sock = self.socket
                if sock is None:
                    raise zmq.ZMQError(zmq.ENOTSOCK,
                                       "Socket is closed") from None
                if isinstance(sock, zmq.asyncio.Socket):
                    raise RuntimeError(
                        f"Interruptible sync send on [{self.name}] requires a synchronous queue."
                    )
                sock.poll(_INTERRUPTIBLE_SEND_POLL_MS, zmq.POLLOUT)

    def put_interruptible(
        self,
        obj: Any,
        should_stop: Callable[[], bool],
        routing_id: Optional[bytes] = None,
    ) -> None:
        """Send an object, checking ``should_stop`` periodically while blocked."""
        if should_stop():
            raise RequestSendCancelled(
                f"IPC send on [{self.name}] cancelled before delivery.")
        self.setup_lazily()
        self._check_thread_safety()
        with nvtx_range_debug("send", color="blue", category="IPC"):
            data = self._prepare_data(obj)
            self._send_interruptible_loop(
                lambda: self._send_data(
                    data, flags=zmq.NOBLOCK, routing_id=routing_id),
                should_stop,
            )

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

    async def put_async(
        self,
        obj: Any,
        routing_id: Optional[bytes] = None,
        *,
        before_send: Optional[Callable[[], None]] = None,
    ):
        self.setup_lazily()
        self._check_thread_safety()
        use_manual_wire = (self.use_hmac_encryption
                           or self.socket_type == zmq.ROUTER)
        data: Optional[bytes] = None
        if use_manual_wire or before_send is not None:
            try:
                if use_manual_wire:
                    # Need manual serialization for encryption or ROUTER multipart
                    data = self._prepare_data(obj)
                else:
                    data = pickle.dumps(obj, protocol=_PICKLE_PROTOCOL)
            except TypeError as e:
                logger.error(f"Cannot pickle {obj}")
                raise e
            except Exception as e:
                logger.error(f"Error sending object: {e}")
                logger.error(traceback.format_exc())
                raise e
            if before_send is not None:
                before_send()
        try:
            if use_manual_wire:
                assert data is not None
                await self._send_data_async(data, routing_id=routing_id)
            elif data is not None:
                await self.socket.send(data)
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
        if timeout is None:
            try:
                return self._recv_data()
            except zmq.Again:
                raise Empty() from None
        has_staged, staged_result = self._take_staged(return_identity=False)
        if has_staged:
            return staged_result
        try:
            return self._recv_until_deadline(time.monotonic() + timeout,
                                             zero_timeout=(timeout == 0))
        except zmq.Again:
            raise Empty() from None

    def drain(self) -> list[Any]:
        """Non-blocking drain: return all currently available messages without waiting.

        On bound listener sockets, stops after skipping ``_MAX_ZERO_TIMEOUT_DROPS``
        rejected frames so a continuous stream of invalid frames cannot wedge callers.
        """
        self.setup_lazily()
        self._check_thread_safety()
        results = []
        has_staged, staged_result = self._take_staged(return_identity=False)
        if has_staged:
            results.append(staged_result)
        dropped = 0
        while self.socket.poll(timeout=0):
            try:
                valid, obj = self._recv_one(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            if valid:
                results.append(obj)
            else:
                dropped += 1
                if dropped >= _MAX_ZERO_TIMEOUT_DROPS:
                    break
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
            timeout: Timeout in seconds. Positive sub-millisecond remainders round up to
                1 ms when polling. A non-positive timeout (e.g. ``0``) performs a single
                non-blocking receive attempt if a frame is already ready and raises
                ``asyncio.TimeoutError`` otherwise without polling.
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
            dropped = False
            if self.socket.get(zmq.EVENTS) & zmq.POLLIN:
                try:
                    valid, result = await self._recv_one_async(
                        flags=zmq.NOBLOCK, return_identity=return_identity)
                    if valid:
                        return result
                    dropped = True
                except zmq.Again as exc:
                    # Readiness can become stale; break the exception traceback
                    # cycle so this frame cannot retain later payloads with GC off.
                    exc.__traceback__ = None
            # Keep the wait outside the exception handler so its traceback
            # cannot remain active while this coroutine receives another item.
            remaining_s = deadline - asyncio.get_event_loop().time()
            if remaining_s <= 0:
                raise asyncio.TimeoutError()
            remaining_ms = max(1, math.ceil(remaining_s * 1000))
            if dropped and (self.socket.get(zmq.EVENTS) & zmq.POLLIN):
                await asyncio.sleep(0)
                continue
            # Use async poller to wait for data without busy-polling on a
            # fixed interval, which avoids latency spikes from sleep(0.01)
            async_poller = zmq.asyncio.Poller()
            async_poller.register(self.socket, zmq.POLLIN)
            try:
                events = await async_poller.poll(timeout=remaining_ms)
            finally:
                async_poller.unregister(self.socket)
            # An empty poll result before deadline can occur when another
            # concurrent reader consumes the frame; only retry while time
            # remains so a message arriving after expiry stays queued.
            if not events and asyncio.get_event_loop().time() >= deadline:
                raise asyncio.TimeoutError()

    def get_monitor_socket(self, events: int = zmq.EVENT_ALL) -> zmq.Socket:
        """Create and track a ZMQ monitor socket so close() never blocks context.term()."""
        mon = self.socket.get_monitor_socket(events)
        mons = getattr(self, "_monitor_sockets", None)
        if mons is None:
            mons = []
            self._monitor_sockets = mons
        mons.append(mon)
        return mon

    def close(self):
        """Close the socket and terminate the queue's context.

        ``context.term()`` blocks until every message queued on the socket has
        been sent or the socket's linger expires. A socket left at zmq's
        infinite default linger (-1) is given ``CLOSE_LINGER_MS`` first, so a
        message addressed to a peer that has already exited cannot block
        teardown forever. A linger set explicitly by the caller is kept.
        """
        self._staged_message = None
        mons = getattr(self, "_monitor_sockets", None)
        if mons:
            if getattr(self, "socket", None):
                try:
                    self.socket.disable_monitor()
                except Exception:
                    pass
            for mon in list(mons):
                try:
                    mon.close(linger=0)
                except Exception:
                    pass
            mons.clear()
        if getattr(self, "socket", None):
            if self.socket.getsockopt(zmq.LINGER) < 0:
                self.socket.setsockopt(zmq.LINGER, CLOSE_LINGER_MS)
            self.socket.close()
            self.socket = None
        if getattr(self, "_socket_cleanup", None) is not None:
            self._socket_cleanup()
            self._socket_cleanup = None
        if getattr(self, "context", None):
            self.context.term()
            self.context = None

    def _verify_hmac(self, data: bytes | memoryview,
                     actual_hmac: bytes | memoryview) -> bool:
        """Verify the HMAC of received pickle data."""
        expected_hmac = hmac.new(self.hmac_key, data, hashlib.sha256).digest()
        return hmac.compare_digest(expected_hmac, actual_hmac)

    def _is_hmac_valid(self, data: bytes) -> bool:
        """Return True iff data carries a valid trailing 32-byte HMAC-SHA256."""
        if len(data) < 32 or not self.hmac_key:
            return False
        view = memoryview(data)
        return self._verify_hmac(view[:-32], view[-32:])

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

    def _parse_data(self, data: bytes, *, _hmac_verified: bool = False) -> Any:
        """Parse data and optionally verify HMAC signature."""
        if self.use_hmac_encryption:
            if not _hmac_verified and not self._is_hmac_valid(data):
                if (self._serve_engine_wire_enabled and data
                        and data[0] == SERVE_ENGINE_FRAME_MAGIC):
                    from .zmq_wire.transport import FrameAuthError
                    raise FrameAuthError("HMAC verification failed")
                raise HmacVerificationError("HMAC verification failed")
            # Bound listeners and connected peers both finish authentication here.
            if self.authenticated_parse_gate is not None and not self.is_async:
                self.authenticated_parse_gate()
            if self._serve_engine_wire_enabled:
                raw = self._parse_serve_engine_frame(data)
                if raw is not None:
                    return raw
            return pickle.loads(memoryview(data)[:-32])  # nosec B301

        if self._serve_engine_wire_enabled:
            raw = self._parse_serve_engine_frame(data)
            if raw is not None:
                return raw
        return pickle.loads(data)  # nosec B301

    def _parse_serve_engine_frame(
            self, data: bytes) -> Optional["RawServeEngineFrame"]:
        """Return an authenticated serve_engine.v1 frame, or None for a pickled message.

        Called by ``_parse_data()`` after HMAC verification when ``use_hmac_encryption``
        is enabled. Frames starting with the serve_engine magic byte (0x53) are never
        passed to pickle.loads; authenticated truncated frames or unknown channel tags
        raise FrameFormatError. In strict mode authenticated non-serve_engine frames
        are rejected before pickle.loads.
        """
        if (self.use_hmac_encryption and data
                and data[0] == SERVE_ENGINE_FRAME_MAGIC):
            from .zmq_wire.transport import FrameFormatError
            if len(data) < SERVE_ENGINE_MIN_FRAME_SIZE:
                raise FrameFormatError(
                    f"Truncated serve_engine frame: {len(data)}B < minimum "
                    f"{SERVE_ENGINE_MIN_FRAME_SIZE}B")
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

    def send_raw_interruptible(
        self,
        data: bytes,
        should_stop: Callable[[], bool],
    ) -> None:
        """Send pre-serialized bytes, checking ``should_stop`` while blocked."""
        if should_stop():
            raise RequestSendCancelled(
                f"IPC send on [{self.name}] cancelled before delivery.")
        self.setup_lazily()
        self._check_thread_safety()
        self._send_interruptible_loop(
            lambda: self._send_data(data, flags=zmq.NOBLOCK),
            should_stop,
        )

    def send_raw_noblock(self,
                         data: bytes,
                         *,
                         retry: int = 1,
                         wait_time: float = 0.001,
                         timeout_ms: Optional[int] = None,
                         raise_on_transport_error: bool = False) -> bool:
        """Send pre-serialized bytes without blocking, retrying like ``put_noblock``.

        When ``timeout_ms`` is provided, polls for ``zmq.POLLOUT`` up to that
        bounded budget so lazy connection handshakes and transient backpressure
        succeed without blocking indefinitely.

        Returns whether the bytes were sent; like ``put_noblock`` it logs
        instead of raising when the peer does not take them unless
        ``raise_on_transport_error`` is set, in which case permanent socket /
        context transport errors propagate to the caller while transient
        ``zmq.Again`` backpressure still returns ``False``.
        """
        if self.socket is None:
            if raise_on_transport_error:
                raise zmq.ZMQError(zmq.ENOTSOCK,
                                   f"Socket is closed on {self.name}")
            logger.warning(
                f"Failed to send {len(data)} raw bytes on {self.name}: socket is closed"
            )
            return False
        try:
            self.setup_lazily()
        except (AttributeError, zmq.ZMQError) as exc:
            if raise_on_transport_error:
                if isinstance(exc, zmq.ZMQError):
                    raise
                raise zmq.ZMQError(zmq.ENOTSOCK,
                                   f"Socket is closed on {self.name}") from exc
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
                sock: Optional[zmq.Socket] = self.socket
                if sock is None:
                    if raise_on_transport_error:
                        raise zmq.ZMQError(zmq.ENOTSOCK,
                                           f"Socket is closed on {self.name}")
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
                except AttributeError as exc:
                    if raise_on_transport_error:
                        raise zmq.ZMQError(
                            zmq.ENOTSOCK,
                            f"Socket is closed on {self.name}") from exc
                    logger.warning(
                        f"Failed to send {len(data)} raw bytes on {self.name}: socket is closed"
                    )
                    return False
                except zmq.ZMQError as exc:
                    if (not raise_on_transport_error
                            and exc.errno in (zmq.ENOTSOCK, zmq.ETERM)):
                        logger.warning(
                            f"Failed to send {len(data)} raw bytes on {self.name}: {exc}"
                        )
                        return False
                    raise
                if events == 0 and time.monotonic() >= deadline:
                    break
            # With a zero budget EAGAIN is normal flow control. The caller
            # owns retries and reports expiry of the overall send deadline.
            if timeout_ms:
                logger.warning(
                    f"Failed to send {len(data)} raw bytes on {self.name} within {timeout_ms}ms"
                )
            return False

        assert 0 <= retry <= 10, "Retry must be between 0 and 10, adjust the wait_time if needed"
        for attempt in range(retry + 1):
            if self.socket is None:
                if raise_on_transport_error:
                    raise zmq.ZMQError(zmq.ENOTSOCK,
                                       f"Socket is closed on {self.name}")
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
            except AttributeError as exc:
                if raise_on_transport_error:
                    raise zmq.ZMQError(
                        zmq.ENOTSOCK,
                        f"Socket is closed on {self.name}") from exc
                logger.warning(
                    f"Failed to send {len(data)} raw bytes on {self.name}: socket is closed"
                )
                return False
            except zmq.ZMQError as exc:
                if (not raise_on_transport_error
                        and exc.errno in (zmq.ENOTSOCK, zmq.ETERM)):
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

    def _socket_recv_sync(self, flags: int = 0) -> bytes:
        """Read a single ZMQ frame synchronously without event-loop yielding."""
        return zmq.Socket.recv(self.socket, flags=flags)

    def _drain_extra_frames(self) -> int:
        """Drain any unexpected trailing frames of an already-received multipart message."""
        extra = 0
        while self.socket.getsockopt(zmq.RCVMORE):
            self._socket_recv_sync(flags=zmq.NOBLOCK)
            extra += 1
        return extra

    def _recv_raw_frame(
        self,
        *,
        flags: int = 0,
    ) -> tuple[Optional[bytes], Optional[bytes]]:
        """Consume one ZMQ message (or one part on connected non-ROUTER peers).

        Returns ``(data, identity)``, or ``(None, None)`` when malformed multipart
        arity was dropped on a ROUTER or bound non-ROUTER listener socket.
        """
        if self.socket_type == zmq.ROUTER:
            identity = self._socket_recv_sync(flags=flags)
            if not self.socket.getsockopt(zmq.RCVMORE):
                logger.warning(
                    f"Dropping malformed single-frame IPC message on ROUTER queue [{self.name}]"
                )
                return None, None
            data = self._socket_recv_sync(flags=zmq.NOBLOCK)
            if self.socket.getsockopt(zmq.RCVMORE):
                extra = self._drain_extra_frames()
                logger.warning(
                    f"Dropping malformed multipart IPC message ({2 + extra} frames) "
                    f"on ROUTER queue [{self.name}]")
                return None, None
            return data, identity

        data = self._socket_recv_sync(flags=flags)
        if self._is_bound_listener() and self.socket.getsockopt(zmq.RCVMORE):
            extra = self._drain_extra_frames()
            logger.warning(
                f"Dropping malformed multipart IPC message ({1 + extra} frames) "
                f"on queue [{self.name}]")
            return None, None
        return data, None

    def _verify_and_parse(
        self,
        data: bytes,
        identity: Optional[bytes],
        *,
        wait_parse_gate: bool,
        hmac_verified: bool,
        return_identity: bool,
    ) -> tuple[bool, Any]:
        if wait_parse_gate:
            self._wait_for_parse_gate()
        if (self.use_hmac_encryption and not hmac_verified
                and self._is_bound_listener()):
            if not self._is_hmac_valid(data):
                logger.warning(
                    f"Dropping unauthenticated IPC frame ({len(data)} bytes) "
                    f"on queue [{self.name}]")
                return False, None
            hmac_verified = True
        obj = self._parse_data(data, _hmac_verified=hmac_verified)
        if self.socket_type == zmq.ROUTER:
            self._last_identity = identity
            return True, (obj, identity) if return_identity else obj
        return True, (obj, None) if return_identity else obj

    def _recv_one(self,
                  *,
                  flags: int = 0,
                  return_identity: bool = False) -> tuple[bool, Any]:
        if self.socket_type != zmq.ROUTER and not self.use_hmac_encryption:
            if self._serve_engine_wire_strict:
                from .zmq_wire.transport import StrictProtoWireError
                raise StrictProtoWireError(
                    "Strict serve_engine ZMQ mode forbids unencrypted recv_pyobj()"
                )
            obj = self.socket.recv_pyobj(flags=flags)
            return True, (obj, None) if return_identity else obj

        data, identity = self._recv_raw_frame(flags=flags)
        if data is None:
            return False, None
        return self._verify_and_parse(data,
                                      identity,
                                      wait_parse_gate=True,
                                      hmac_verified=False,
                                      return_identity=return_identity)

    async def _recv_one_async(self,
                              *,
                              flags: int = 0,
                              return_identity: bool = False,
                              deadline: Optional[float] = None,
                              after_discard: bool = False) -> tuple[bool, Any]:
        if self.socket_type != zmq.ROUTER and not self.use_hmac_encryption:
            if self._serve_engine_wire_strict:
                from .zmq_wire.transport import StrictProtoWireError
                raise StrictProtoWireError(
                    "Strict serve_engine ZMQ mode forbids unencrypted recv_pyobj()"
                )
            obj = await self.socket.recv_pyobj(flags=flags)
            return True, (obj, None) if return_identity else obj

        if flags & zmq.NOBLOCK:
            data, identity = self._recv_raw_frame(flags=zmq.NOBLOCK)
        else:
            while True:
                try:
                    data, identity = self._recv_raw_frame(flags=zmq.NOBLOCK)
                    break
                except zmq.Again:
                    if deadline is None:
                        await self.socket.poll(flags=zmq.POLLIN)
                    else:
                        remaining_s = deadline - asyncio.get_event_loop().time()
                        if remaining_s <= 0:
                            raise zmq.Again()
                        remaining_ms = max(1, math.ceil(remaining_s * 1000))
                        events = await self.socket.poll(timeout=remaining_ms,
                                                        flags=zmq.POLLIN)
                        if ((after_discard or not events) and
                                asyncio.get_event_loop().time() >= deadline):
                            raise zmq.Again()
            # A direct zmq.Socket.recv can consume ZeroMQ's edge-triggered FD
            # signal; reading EVENTS through the asyncio socket re-arms other
            # coroutines waiting on this socket.
            self.socket.get(zmq.EVENTS)
        if data is None:
            return False, None
        return self._verify_and_parse(data,
                                      identity,
                                      wait_parse_gate=False,
                                      hmac_verified=False,
                                      return_identity=return_identity)

    def _recv_until_deadline(self,
                             deadline: float,
                             *,
                             zero_timeout: bool,
                             after_discard: bool = False,
                             return_identity: bool = False) -> Any:
        """Poll and receive valid frames until ``deadline`` or zero-timeout drop cap."""
        zero_timeout_drops = 0
        while True:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                if not zero_timeout and after_discard:
                    raise zmq.Again()
                remaining_ms = 0
            else:
                remaining_ms = max(1, math.ceil(remaining_s * 1000))
            if not self.socket.poll(timeout=remaining_ms):
                raise zmq.Again()
            if (not zero_timeout and after_discard
                    and time.monotonic() >= deadline):
                raise zmq.Again()
            try:
                valid, obj = self._recv_one(flags=zmq.NOBLOCK,
                                            return_identity=return_identity)
            except zmq.Again:
                if zero_timeout or time.monotonic() >= deadline:
                    raise
                continue
            if valid:
                return obj
            after_discard = True
            if zero_timeout:
                zero_timeout_drops += 1
                if zero_timeout_drops >= _MAX_ZERO_TIMEOUT_DROPS:
                    raise zmq.Again()

    def _recv_data(self, return_identity: bool = False) -> Any:
        """Receive data using appropriate API based on socket type."""
        has_staged, staged_result = self._take_staged(
            return_identity=return_identity)
        if has_staged:
            return staged_result
        recv_timeout_ms = self._recv_timeout_ms
        deadline = (time.monotonic() +
                    recv_timeout_ms / 1000.0 if recv_timeout_ms else None)
        zero_timeout_drops = 0
        while True:
            valid, result = self._recv_one(return_identity=return_identity)
            if valid:
                return result
            if recv_timeout_ms == 0:
                zero_timeout_drops += 1
                if zero_timeout_drops >= _MAX_ZERO_TIMEOUT_DROPS:
                    raise zmq.Again()
            elif deadline is not None:
                return self._recv_until_deadline(
                    deadline,
                    zero_timeout=False,
                    after_discard=True,
                    return_identity=return_identity)

    def _wait_for_parse_gate(self):
        if self.parse_gate is not None:
            self.parse_gate()

    async def _recv_data_async(self, return_identity: bool = False) -> Any:
        """Async version of _recv_data."""
        recv_timeout_ms = self._recv_timeout_ms
        zero_timeout = recv_timeout_ms == 0
        deadline = (asyncio.get_event_loop().time() +
                    recv_timeout_ms / 1000.0 if recv_timeout_ms is not None
                    and recv_timeout_ms > 0 else None)
        zero_timeout_drops = 0
        after_discard = False
        while True:
            valid, result = await self._recv_one_async(
                return_identity=return_identity,
                deadline=float("-inf") if zero_timeout else deadline,
                after_discard=after_discard)
            if valid:
                return result
            after_discard = True
            if zero_timeout:
                zero_timeout_drops += 1
                if zero_timeout_drops >= _MAX_ZERO_TIMEOUT_DROPS:
                    raise zmq.Again()
            elif (deadline is not None
                  and asyncio.get_event_loop().time() >= deadline):
                raise zmq.Again()
            await asyncio.sleep(0)
            if (deadline is not None
                    and asyncio.get_event_loop().time() >= deadline):
                raise zmq.Again()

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
        acknowledged, _ = self.notify_with_retry_reply(message, max_retries,
                                                       timeout)
        return acknowledged

    def notify_with_retry_reply(self,
                                message,
                                max_retries=5,
                                timeout=1,
                                *,
                                match: Callable[[Any], bool] | None = None):
        """Return the delivery status and the authenticated DEALER reply."""
        if self.socket_type != zmq.DEALER:
            raise ValueError(
                "notify_with_retry is only supported for DEALER socket for now")

        self._check_thread_safety()
        retry_count = 0

        while retry_count < max_retries:
            try:
                self.put(message)
                deadline = time.monotonic() + timeout
                remaining = timeout
                while self.poll(remaining):
                    reply = self.get()
                    if match is None or match(reply):
                        return True, reply
                    # Discard stale replies without extending this attempt.
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                retry_count += 1

            except Exception as e:
                logger.error(f"Failed to notify with retry: {e}")
                retry_count += 1

        return False, None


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
