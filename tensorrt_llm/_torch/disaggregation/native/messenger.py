# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from threading import Event, Lock, Thread
from typing import Callable, Optional

import zmq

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


class ZMQMessenger(MessengerInterface):
    SOCKET_MODES = {
        "ROUTER": zmq.ROUTER,  # Handles multiple connections and routes messages by address.
        "DEALER": zmq.DEALER,  # Load balances outgoing messages and receives replies fairly.
        "REQ": zmq.REQ,  # Sends requests and waits for replies (synchronous).
        "REP": zmq.REP,  # Receives requests and sends replies (synchronous).
    }

    def __init__(self, mode: str, endpoint: Optional[str] = None) -> None:
        if mode not in self.SOCKET_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'. Allowed modes are {list(self.SOCKET_MODES.keys())}"
            )
        if endpoint is None and mode in ["DEALER", "REQ"]:
            raise ValueError("endpoint is required for DEALER/REQ modes")
        # Initialize every attribute stop() touches first, so a construction
        # failure at any stage can clean up whatever was created.
        self._mode = mode
        self._endpoint: Optional[str] = None
        self._lock = Lock()
        self._closed = False
        self._stop_event = Event()
        self._listener_thread: Optional[Thread] = None
        self._context: Optional[zmq.Context] = None
        self._socket: Optional[zmq.Socket] = None
        self._control_socket: Optional[zmq.Socket] = None
        self._internal_socket: Optional[zmq.Socket] = None
        self._control_ready = False
        try:
            self._context = zmq.Context()
            # The context is already ours: a socket() failure must still let
            # stop() terminate it.
            socket = self._socket = self._context.socket(self.SOCKET_MODES[mode])
            self._initialize_control_sockets()
            if endpoint is None:
                endpoint = f"tcp://{get_local_ip()}:*"
            if mode in ["ROUTER", "REP"]:
                socket.bind(endpoint)
                self._endpoint = socket.getsockopt_string(zmq.LAST_ENDPOINT)
            elif mode in ["DEALER", "REQ"]:
                socket.connect(endpoint)
                self._endpoint = endpoint
        except BaseException:
            # A rejected address or a failed context leaves nothing usable;
            # release whichever sockets and context were created.
            self.stop()
            raise

        logger.info(f"Initialized ZMQMessenger(mode={mode}, endpoint={self._endpoint})")

    def _initialize_control_sockets(self) -> None:
        assert self._context is not None
        self._control_socket = self._context.socket(zmq.PAIR)
        self._internal_socket = self._context.socket(zmq.PAIR)
        inproc_endpoint = "inproc://stop_listener"
        self._control_socket.bind(inproc_endpoint)
        self._internal_socket.connect(inproc_endpoint)
        self._control_ready = True

    def start(self) -> None:
        pass

    def send(self, messages: list[bytes], recipient: Optional[bytes] = None) -> None:
        assert self._socket is not None
        if recipient:
            self._socket.send_multipart([recipient] + messages)
        else:
            self._socket.send_multipart(messages)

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
        assert self._socket is not None
        try:
            self._socket.send_multipart(messages, flags=zmq.DONTWAIT)
        except zmq.Again:
            return False
        return True

    def receive(self, timeout_ms: Optional[int] = None) -> list[bytes]:
        assert self._socket is not None
        if timeout_ms is not None and not self._socket.poll(timeout_ms, zmq.POLLIN):
            raise TimeoutError("Timed out waiting for a peer response")
        return self._socket.recv_multipart()

    def start_listener(
        self,
        on_message: Callable[[list[bytes]], Optional[bool]],
        on_error: Optional[Callable[[Exception], None]] = None,
    ) -> None:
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
            socket = self._socket
            control_socket = self._control_socket
            assert socket is not None and control_socket is not None
            poller = zmq.Poller()
            poller.register(socket, zmq.POLLIN)
            poller.register(control_socket, zmq.POLLIN)

            while not self._stop_event.is_set():
                events = dict(poller.poll(timeout=100))
                try:
                    if control_socket in events:
                        self._stop_event.set()
                    elif socket in events:
                        messages = self.receive()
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
        thread = Thread(target=listener, daemon=True)
        thread.start()
        self._listener_thread = thread

    def stop(self, timeout: int = 5) -> None:
        def _close_socket(socket: Optional[zmq.Socket]) -> None:
            if socket is None:
                return
            try:
                if not socket.closed:
                    socket.setsockopt(zmq.LINGER, 0)
            except Exception as e:
                logger.error(f"Error setting socket linger: {e}")
            try:
                if not socket.closed:
                    socket.close()
            except Exception as e:
                logger.error(f"Error closing socket: {e}")

        with self._lock:
            if self._closed:
                return
            self._closed = True
            logger.debug("Stopping ZMQMessenger...")

            self._stop_event.set()
            if (
                self._listener_thread is not None
                and self._control_ready
                and self._internal_socket is not None
            ):
                try:
                    self._internal_socket.send(b"STOP", flags=zmq.DONTWAIT)
                except zmq.ZMQError as e:
                    logger.warning(f"Failed to signal the listener to stop: {e}")
            if self._listener_thread is not None and self._listener_thread.ident is not None:
                self._listener_thread.join(timeout)
                if self._listener_thread.is_alive():
                    logger.warning("Listener thread did not terminate within timeout")

            _close_socket(self._socket)
            _close_socket(self._internal_socket)
            _close_socket(self._control_socket)

            if self._context is not None:
                try:
                    if not self._context.closed:
                        self._context.term()
                except Exception as e:
                    logger.error(f"Error terminating ZMQ context: {e}")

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
) -> Iterator[tuple[str, list[bytes]] | None]:
    """Read one reply per socket as the sockets become ready.

    Args:
        messengers: Messengers whose sockets the caller reads exclusively during iteration.
        deadline: Absolute deadline in seconds on the `time.monotonic()` clock.
        blocking: Decide before each poll whether the caller still wants to wait.

    Yields:
        The endpoint and reply frames for each ready socket. In nonblocking mode,
        None means to resume this iterator on a later progress pass.

    Raises:
        TimeoutError: The deadline expires with replies outstanding.
    """
    pending: dict[zmq.Socket, ZMQMessenger] = {}
    for messenger in messengers:
        socket = messenger._socket
        assert socket is not None
        pending[socket] = messenger
    poller = zmq.Poller()
    for socket in pending:
        poller.register(socket, zmq.POLLIN)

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

        for socket in readable:
            messenger = pending.pop(socket)
            poller.unregister(socket)
            yield messenger.endpoint, messenger.receive()
