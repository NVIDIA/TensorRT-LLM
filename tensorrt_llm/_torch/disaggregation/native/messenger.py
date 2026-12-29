# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hmac
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from threading import Event, Lock, Thread
from typing import Callable, Optional

import zmq
from zmq.auth import thread as zmq_auth_thread
from zmq.utils import monitor, z85

from tensorrt_llm import logger
from tensorrt_llm._torch.disaggregation.native.utils import get_local_ip


class MessengerInterface(ABC):
    """
    Abstract base class for messenger implementations.
    """

    @abstractmethod
    def start(self) -> None:
        """
        Start the messenger service.
        """
        ...

    @abstractmethod
    def send(self, messages: list[bytes], recipient: Optional[bytes] = None) -> None:
        """
        Send messages to a recipient.
        :param messages: List of byte messages to send.
        :param recipient: Optional recipient identifier.
        """
        ...

    @abstractmethod
    def receive(self, timeout_ms: Optional[int] = None) -> list[bytes]:
        """
        Receive messages.
        :param timeout_ms: Maximum wait in milliseconds, or None to wait indefinitely.
        :raises TimeoutError: If no message arrives within the timeout.
        :return: List of byte messages received.
        """
        ...

    @abstractmethod
    def start_listener(self, on_message: Callable[[list[bytes]], Optional[bool]]) -> None:
        """
        Start a listener thread to handle incoming messages.
        :param on_message: Callback function to process received messages.
        """
        ...

    @abstractmethod
    def stop(self) -> None:
        """
        Stop the messenger service.
        """
        ...

    @property
    @abstractmethod
    def endpoint(self) -> str:
        """
        Get the endpoint of the messenger.
        :return: Endpoint string.
        """
        ...


def decode_message(
    message: list[bytes], encoding: str = "ascii", err_mode: str = "strict"
) -> tuple:
    if not isinstance(message, list) or not all(isinstance(m, bytes) for m in message):
        raise ValueError("Input must be a list of bytes")
    return tuple(m.decode(encoding, errors=err_mode) for m in message)


class ConnectionAuthenticationError(PermissionError):
    """A peer failed the ZMQ security handshake."""


class CurveAuth:
    """Derive group CURVE credentials from the native control-plane subkey.

    All holders of the shared key are trusted members of the deployment.
    Client and server roles use distinct long-term keys. libzmq generates
    fresh transient keys for each connection, including automatic reconnects.
    """

    MIN_KEY_SIZE = 16
    ZAP_DOMAIN = "trtllm-native"
    _KEY_CONTEXT = b"trtllm-native-curve-v1\0"

    def __init__(self, key: bytes) -> None:
        if not isinstance(key, bytes) or len(key) < self.MIN_KEY_SIZE:
            raise ValueError(f"Key must be bytes of at least {self.MIN_KEY_SIZE} bytes")
        if not zmq.has("curve"):
            raise RuntimeError("Native authentication requires libzmq built with CURVE support")
        self.client_secret_key = z85.encode(
            hmac.digest(key, self._KEY_CONTEXT + b"client", "sha256")
        )
        self.client_public_key = zmq.curve_public(self.client_secret_key)
        self.server_secret_key = z85.encode(
            hmac.digest(key, self._KEY_CONTEXT + b"server", "sha256")
        )
        self.server_public_key = zmq.curve_public(self.server_secret_key)

    def callback(self, domain: str, key: bytes) -> bool:
        """Authorize only the client identity derived from this deployment's key."""
        return domain == self.ZAP_DOMAIN and hmac.compare_digest(key, self.client_public_key)


class ZMQMessenger(MessengerInterface):
    """ZMQ control-plane socket with optional connection-level CURVE authentication.

    Pass ``auth=None`` to explicitly allow unauthenticated messages. With
    credentials, ROUTER sockets require a ZAP-authorized client public key and
    DEALER sockets pin the server public key. Authentication, encryption and
    replay protection run inside libzmq before messages enter application
    queues, with independent security state for every transport connection.
    No application-level sequence window is needed across reconnects.

    Each messenger owns its context, sockets and (for authenticated ROUTERs)
    ZAP authenticator thread. ``stop()`` releases all of them.

    DEALERs that consume replies can set ``monitor_auth_failures=True`` to
    report failed handshakes from ``receive()``. Send-only connections leave
    it disabled so unread monitor events cannot block transport recovery.
    """

    SOCKET_MODES = {
        "ROUTER": zmq.ROUTER,
        "DEALER": zmq.DEALER,
        "REQ": zmq.REQ,
        "REP": zmq.REP,
    }
    _AUTH_WARNING_INTERVAL_S = 10.0
    _AUTH_FAILURE_EVENTS = (
        zmq.EVENT_HANDSHAKE_FAILED_AUTH
        | zmq.EVENT_HANDSHAKE_FAILED_PROTOCOL
        | zmq.EVENT_HANDSHAKE_FAILED_NO_DETAIL
    )

    def __init__(
        self,
        mode: str,
        endpoint: Optional[str] = None,
        *,
        auth: Optional[CurveAuth],
        monitor_auth_failures: bool = False,
    ) -> None:
        if mode not in self.SOCKET_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'. Allowed modes are {list(self.SOCKET_MODES.keys())}"
            )
        if auth is not None and mode not in ("ROUTER", "DEALER"):
            raise ValueError("CURVE authentication supports only ROUTER and DEALER modes")
        if endpoint is None:
            if mode in ("DEALER", "REQ"):
                raise ValueError("endpoint is required for DEALER/REQ modes")
            endpoint = f"tcp://{get_local_ip()}:*"
        self._mode = mode
        self._lock = Lock()
        self._send_lock = Lock()
        self._closed = False
        self._stop_event = Event()
        self._listener_thread: Optional[Thread] = None
        self._monitor: Optional[zmq.Socket] = None
        self.auth_failures = 0
        self._last_auth_warning = float("-inf")

        # Cleanup is registered at acquisition, including failed construction.
        with ExitStack() as resources:
            self._context = zmq.Context()
            resources.callback(self._context.term)
            self._socket = self._context.socket(self.SOCKET_MODES[mode])
            resources.callback(self._socket.close, linger=0)
            if auth is not None:
                if mode == "ROUTER":
                    authenticator = zmq_auth_thread.ThreadAuthenticator(self._context)
                    resources.callback(authenticator.stop)
                    authenticator.configure_curve_callback(
                        domain=auth.ZAP_DOMAIN, credentials_provider=auth
                    )
                    authenticator.start()
                    self._socket.zap_domain = auth.ZAP_DOMAIN.encode()
                    self._socket.curve_secretkey = auth.server_secret_key
                    self._socket.curve_server = True
                else:
                    self._socket.curve_publickey = auth.client_public_key
                    self._socket.curve_secretkey = auth.client_secret_key
                    self._socket.curve_serverkey = auth.server_public_key
            # ROUTER listeners consume monitor events. Request/reply DEALERs
            # opt in, including plain clients talking to authenticated peers.
            if (auth is not None and mode == "ROUTER") or (
                mode == "DEALER" and monitor_auth_failures
            ):
                self._monitor = self._socket.get_monitor_socket(events=self._AUTH_FAILURE_EVENTS)
                resources.callback(self._monitor.close, linger=0)
            self._initialize_control_sockets(resources)
            if mode in ("ROUTER", "REP"):
                self._socket.bind(endpoint)
                self._endpoint = self._socket.getsockopt_string(zmq.LAST_ENDPOINT)
            else:
                self._socket.connect(endpoint)
                self._endpoint = endpoint
            self._resources = resources.pop_all()

        logger.info(
            f"Initialized ZMQMessenger(mode={mode}, endpoint={self._endpoint}, "
            f"authenticated={auth is not None})"
        )

    def _initialize_control_sockets(self, resources: ExitStack) -> None:
        self._control_socket = self._context.socket(zmq.PAIR)
        resources.callback(self._control_socket.close, linger=0)
        self._internal_socket = self._context.socket(zmq.PAIR)
        resources.callback(self._internal_socket.close, linger=0)
        inproc_endpoint = "inproc://stop_listener"
        self._control_socket.bind(inproc_endpoint)
        self._internal_socket.connect(inproc_endpoint)

    def start(self) -> None:
        pass

    def send(self, messages: list[bytes], recipient: Optional[bytes] = None) -> None:
        with self._send_lock:
            frames = [recipient, *messages] if recipient else messages
            self._socket.send_multipart(frames)

    def try_send(self, messages: list[bytes]) -> bool:
        """Queue one DEALER message without waiting for transport capacity.

        Args:
            messages: Complete multipart message to queue.

        Returns:
            False on backpressure; the caller retains responsibility for retry.

        Raises:
            ValueError: The messenger is not a DEALER socket.
        """
        if self._mode != "DEALER":
            raise ValueError("try_send requires a DEALER socket")
        if not self._send_lock.acquire(blocking=False):
            return False
        try:
            self._socket.send_multipart(messages, flags=zmq.DONTWAIT)
        except zmq.Again:
            return False
        finally:
            self._send_lock.release()
        return True

    def receive(self, timeout_ms: Optional[int] = None) -> list[bytes]:
        """Receive a message or report a failed connection security handshake."""
        deadline = None if timeout_ms is None else time.monotonic() + timeout_ms / 1000
        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        if self._monitor is not None:
            poller.register(self._monitor, zmq.POLLIN)
        while True:
            remaining_ms = (
                None if deadline is None else max(0, int((deadline - time.monotonic()) * 1000))
            )
            events = dict(poller.poll(remaining_ms))
            if self._socket in events:
                return self._socket.recv_multipart()
            if self._monitor in events:
                self._handle_auth_failure()
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for a peer response")

    def _handle_auth_failure(self) -> None:
        assert self._monitor is not None
        monitor.recv_monitor_message(self._monitor)
        self.auth_failures += 1
        error = ConnectionAuthenticationError(
            "Native control-plane security handshake failed: check peer availability, "
            "matching internal_request_auth_key values and compatible TensorRT-LLM versions"
        )
        if self._mode == "DEALER":
            raise error
        now = time.monotonic()
        if now - self._last_auth_warning >= self._AUTH_WARNING_INTERVAL_S:
            self._last_auth_warning = now
            logger.warning(
                f"{self._endpoint}: {error} (total failed handshakes: {self.auth_failures})"
            )

    def start_listener(
        self,
        on_message: Callable[[list[bytes]], Optional[bool]],
        on_error: Optional[Callable[[Exception], None]] = None,
    ) -> None:
        """Start a listener thread to handle incoming messages.

        Args:
            on_message: Called with each received message; returning False
                stops the listener.
            on_error: Called with an exception that stops the listener.
        """
        assert self._mode in ["ROUTER", "REP"], (
            "Listener can only be started in ROUTER or REP modes"
        )
        if self._listener_thread and self._listener_thread.is_alive():
            raise RuntimeError("Listener already running")

        def handle_listener_exceptions(
            exception: Exception, on_error: Optional[Callable[[Exception], None]]
        ) -> None:
            logger.error(f"Error in listener: {exception}")
            if on_error:
                on_error(exception)
            else:
                self._stop_event.set()

        def listener() -> None:
            poller = zmq.Poller()
            poller.register(self._socket, zmq.POLLIN)
            poller.register(self._control_socket, zmq.POLLIN)
            if self._monitor is not None:
                poller.register(self._monitor, zmq.POLLIN)

            while not self._stop_event.is_set():
                events = dict(poller.poll(timeout=100))
                try:
                    if self._monitor in events:
                        self._handle_auth_failure()
                    if self._control_socket in events:
                        self._stop_event.set()
                    elif self._socket in events:
                        messages = self._socket.recv_multipart()
                        persist = on_message(messages)
                        if persist is False:
                            self._stop_event.set()
                except zmq.ZMQError as e:
                    handle_listener_exceptions(e, on_error)
                    break
                except Exception as e:
                    handle_listener_exceptions(e, on_error)
                    break

            self._stop_event.set()

        logger.info(f"Starting Messenger listener thread for {self._endpoint}")
        self._listener_thread = Thread(target=listener, daemon=True)
        self._listener_thread.start()

    def stop(self, timeout: int = 5) -> None:
        with self._lock:
            if self._closed:
                return
            if not self._stop_event.is_set():
                self._stop_event.set()
                if self._listener_thread:
                    self._internal_socket.send(b"STOP")
            if self._listener_thread:
                self._listener_thread.join(timeout)
                if self._listener_thread.is_alive():
                    raise RuntimeError("Listener thread did not terminate within timeout")
            self._resources.close()
            self._closed = True

    @property
    def endpoint(self) -> str:
        assert self._endpoint is not None
        return self._endpoint

    def __enter__(self) -> "ZMQMessenger":
        return self

    def __exit__(
        self, exc_type: Optional[type], exc_val: Optional[BaseException], exc_tb: Optional
    ) -> None:
        self.stop()


def receive_ready_replies(
    messengers: Iterable[ZMQMessenger],
    *,
    deadline: float,
    blocking: Callable[[], bool] = lambda: True,
) -> Iterator[tuple[str, list[bytes] | ConnectionAuthenticationError] | None]:
    """Read one reply per socket as the sockets become ready.

    Args:
        messengers: Messengers whose sockets the caller reads exclusively during iteration.
        deadline: Absolute deadline in seconds on the `time.monotonic()` clock.
        blocking: Decide before each poll whether the caller still wants to wait.

    Yields:
        The endpoint and reply frames or handshake failure for each ready socket.
        In nonblocking mode,
        None means to resume this iterator on a later progress pass.

    Raises:
        TimeoutError: The deadline expires with replies outstanding.
    """
    pending = {messenger._socket: messenger for messenger in messengers}
    poller = zmq.Poller()
    monitors = {}
    for socket, messenger in pending.items():
        poller.register(socket, zmq.POLLIN)
        if messenger._monitor is not None:
            monitors[messenger._monitor] = socket
            poller.register(messenger._monitor, zmq.POLLIN)

    while pending:
        remaining = deadline - time.monotonic()
        wait = blocking()
        timeout_ms = max(0, int(remaining * 1000)) if wait else 0
        readable = [socket for socket, events in poller.poll(timeout_ms) if events & zmq.POLLIN]
        if not readable:
            if not wait and remaining > 0:
                yield None
                continue
            endpoints = ", ".join(messenger.endpoint for messenger in pending.values())
            raise TimeoutError(f"No reply from {endpoints}")

        for ready in readable:
            socket = monitors.get(ready, ready)
            # A reply takes precedence over a simultaneous disconnect event.
            if ready is not socket and socket in readable:
                continue
            messenger = pending.pop(socket)
            poller.unregister(socket)
            if messenger._monitor is not None:
                poller.unregister(messenger._monitor)
            if ready is socket:
                yield messenger.endpoint, socket.recv_multipart()
            else:
                try:
                    messenger._handle_auth_failure()
                except ConnectionAuthenticationError as error:
                    # Let the caller drain the other ranks before retrying.
                    yield messenger.endpoint, error
