# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The side channel between ranks of different context workers: ZMQ over TCP on the node network.

Why not MPI: the workers do not share an MPI world. Why ZMQ: the executor already depends on it (KV events), its
sockets reconnect on their own, and a DEALER to a peer that is gone queues (up to a bound) instead of failing the
sender -- the protocol's timeouts decide, never a blocking send.

One process, one channel, one I/O thread, which owns every socket (ZMQ sockets are not thread-safe):

* a ROUTER bound on the advertised address serves this rank as a donor: each request goes to
  `on_request(identity, msg)`; replies go back to that identity (a reconnecting target with the same routing id takes
  its identity over; heartbeats detect dead TCP peers);
* one DEALER per donor endpoint this rank asks (connected on first use, closed by `drop` when the donor is given
  up), with this rank's endpoint as its routing id, so a reconnect keeps it; replies go to `on_reply(endpoint, msg)`.
  Its send queue is short: a donor that does not read gets refused sends, not gigabytes of queued prompts.

Other threads hand messages over with `send` / `reply` (a queue and a wake-up pipe the poller watches); they never
block. A message the socket refuses (high-water mark reached) goes to `on_send_failure(endpoint, msg)`. Payloads are
msgpack (bytes stay bytes); nothing received is unpickled, and a malformed message is counted and dropped.
"""

import errno
import os
import socket
import struct
import threading
from collections import deque
from typing import Callable, Dict, Optional

from tensorrt_llm.logger import logger

from .global_protocol import parse_reply, parse_request

__all__ = ["ZmqChannel", "advertised_host"]

#: Port range for a channel bound without a configured port.
PORT_MIN, PORT_MAX = 40000, 60000
_ROUTER_HWM = 4096
#: Messages queued per donor at most (PINs of long prompts are MBs).
_DEALER_HWM = 64
_HEARTBEAT_MS, _HEARTBEAT_TIMEOUT_MS = 2000, 6000
#: Milliseconds a closing socket may still flush (the last RELEASEs; the donors' leases cover a loss).
_CLOSE_LINGER_MS = 200


def _interface_ipv4(name: str) -> Optional[str]:
    """IPv4 address of a network interface (Linux SIOCGIFADDR), or None."""
    try:
        import fcntl

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            packed = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))
        return socket.inet_ntoa(packed[20:24])
    except (OSError, ImportError):
        return None


def advertised_host(setting: str = "") -> str:
    """The address peers reach this process at: `setting` (IP, host name or interface name), else the host name's
    non-loopback address, else the source address of the default route."""
    if setting:
        if setting in {name for _, name in socket.if_nameindex()}:
            address = _interface_ipv4(setting)
            if address is None:
                raise ValueError(f"interface {setting!r} has no IPv4 address")
            return address
        return socket.gethostbyname(setting)
    try:
        address = socket.gethostbyname(socket.gethostname())
        if not address.startswith("127."):
            return address
    except OSError:
        pass
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        # No packet is sent: connecting a UDP socket only selects the route and the source address.
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]


class ZmqChannel:
    """One rank's side channel to the ranks of other workers (see the module docstring)."""

    def __init__(
        self,
        *,
        host: str,
        port: int = 0,
        on_request: Callable[[bytes, list], None],
        on_reply: Callable[[str, list], None],
        on_send_failure: Optional[Callable[[str, list], None]] = None,
        name: str = "kv-l1-global-io",
    ):
        import msgpack
        import zmq

        self._zmq = zmq
        self._pack = lambda obj: msgpack.packb(obj, use_bin_type=True)
        self._unpack = lambda data: msgpack.unpackb(data, raw=False)
        self._on_request = on_request
        self._on_reply = on_reply
        self._on_send_failure = on_send_failure
        self._ctx = zmq.Context.instance()
        self._router = self._ctx.socket(zmq.ROUTER)
        self._router.setsockopt(zmq.LINGER, 0)
        self._router.setsockopt(zmq.ROUTER_MANDATORY, 1)
        self._router.setsockopt(zmq.ROUTER_HANDOVER, 1)
        self._router.setsockopt(zmq.SNDHWM, _ROUTER_HWM)
        self._router.setsockopt(zmq.RCVHWM, _ROUTER_HWM)
        self._heartbeats(self._router)
        host_part = f"[{host}]" if ":" in host else host
        try:
            if ":" in host:
                self._router.setsockopt(zmq.IPV6, 1)
            try:
                # Only the advertised address: the side channel serves pins and FABRIC exports.
                bound = self._bind(f"tcp://{host_part}", port)
            except zmq.ZMQError as exc:
                logger.warning(
                    f"kv-l1-global: cannot bind the side channel to {host} ({exc}); binding every interface"
                )
                bound = self._bind("tcp://*", port)
        except Exception:
            self._router.close(linger=0)
            raise
        self.endpoint = f"tcp://{host_part}:{bound}"
        self.identity = self.endpoint.encode()
        self._dealers: Dict[str, object] = {}
        self._by_socket: Dict[object, str] = {}
        self._outbox: deque = deque()
        self._wake_lock = threading.Lock()
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        self._running = True
        self._name = name
        self._thread: Optional[threading.Thread] = None
        self.sent = self.received = self.send_failures = self.bad_messages = self.errors = 0

    def _bind(self, address: str, port: int) -> int:
        if port:
            self._router.bind(f"{address}:{int(port)}")
            return int(port)
        return self._router.bind_to_random_port(
            address, min_port=PORT_MIN, max_port=PORT_MAX, max_tries=200
        )

    def _heartbeats(self, sock) -> None:
        zmq = self._zmq
        try:
            sock.setsockopt(zmq.HEARTBEAT_IVL, _HEARTBEAT_MS)
            sock.setsockopt(zmq.HEARTBEAT_TIMEOUT, _HEARTBEAT_TIMEOUT_MS)
        except (AttributeError, zmq.ZMQError):
            pass  # libzmq < 4.2: no heartbeats; the protocol's timeouts still decide

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._main, name=self._name, daemon=True)
            self._thread.start()

    # ---- any thread ----

    def send(self, endpoint: str, message) -> None:
        """Queue a message to a donor's ROUTER (connecting on first use). `message` is a list, or a callable the
        I/O thread calls to build it (a failure to build counts as a failed send)."""
        self._outbox.append((True, endpoint, message))
        self._wake()

    def reply(self, identity: bytes, message: list) -> None:
        """Queue a message back to a target that asked this rank."""
        self._outbox.append((False, identity, message))
        self._wake()

    def drop(self, endpoint: str) -> None:
        """Close the DEALER to a donor that was given up (what it still has queued is discarded)."""
        self._outbox.append((None, endpoint, None))
        self._wake()

    def _wake(self) -> None:
        with self._wake_lock:
            if self._wake_w < 0:
                return  # closed: the channel is shutting down
            try:
                os.write(self._wake_w, b"x")
            except OSError:
                pass  # the pipe is full: the I/O thread has a wake-up pending anyway

    def close(self, timeout_s: float = 5.0) -> bool:
        """Stop the I/O thread (it sends what is queued first) and close every socket. True when it stopped."""
        self._running = False
        self._wake()
        stopped = True
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            stopped = not self._thread.is_alive()
        if stopped:
            self._close_sockets()
        return stopped

    # ---- the I/O thread ----

    def _dealer(self, endpoint: str):
        dealer = self._dealers.get(endpoint)
        if dealer is None:
            zmq = self._zmq
            dealer = self._ctx.socket(zmq.DEALER)
            dealer.setsockopt(zmq.LINGER, 0)
            dealer.setsockopt(zmq.ROUTING_ID, self.identity)
            dealer.setsockopt(zmq.SNDHWM, _DEALER_HWM)
            dealer.setsockopt(zmq.RCVHWM, _ROUTER_HWM)
            self._heartbeats(dealer)
            dealer.connect(endpoint)
            self._dealers[endpoint] = dealer
            self._by_socket[dealer] = endpoint
            self._poller.register(dealer, zmq.POLLIN)
        return dealer

    def _flush(self) -> None:
        zmq = self._zmq
        while self._outbox:
            to_donor, dest, message = self._outbox.popleft()
            if to_donor is None:
                dealer = self._dealers.pop(dest, None)
                if dealer is not None:
                    self._by_socket.pop(dealer, None)
                    self._poller.unregister(dealer)
                    dealer.close(linger=_CLOSE_LINGER_MS)
                continue
            try:
                if callable(message):
                    message = message()
                data = self._pack(message)
                if to_donor:
                    self._dealer(dest).send(data, zmq.NOBLOCK)
                else:
                    self._router.send_multipart([dest, data], zmq.NOBLOCK)
                self.sent += 1
            except Exception as exc:  # noqa: BLE001 - zmq.Again (HWM), EHOSTUNREACH (target gone), a bad endpoint
                self.send_failures += 1
                if self.send_failures <= 10 or self.send_failures % 1000 == 0:
                    kind = (
                        message[0]
                        if isinstance(message, list) and message
                        else type(message).__name__
                    )
                    logger.warning(
                        f"kv-l1-global: sending {kind!r} to "
                        f"{dest if to_donor else dest.decode(errors='replace')} failed "
                        f"({self.send_failures} so far): {type(exc).__name__}: {exc}"
                    )
                if to_donor and self._on_send_failure is not None:
                    self._safe(self._on_send_failure, dest, message)

    def _safe(self, fn, *args) -> None:
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 - a handler bug must not stop the I/O thread
            logger.warning(f"kv-l1-global: handler failed: {type(exc).__name__}: {exc}")

    def _drain(self, sock, from_router: bool) -> None:
        zmq = self._zmq
        while True:
            try:
                frames = sock.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                return
            except zmq.ZMQError as exc:
                self.bad_messages += 1
                logger.warning(f"kv-l1-global: receiving failed: {exc}")
                return
            self.received += 1
            try:
                message = self._unpack(frames[-1])
            except Exception:  # noqa: BLE001 - not msgpack
                message = None
            if from_router:
                parsed = parse_request(message)
                if parsed is None or len(frames) < 2:
                    self.bad_messages += 1
                    continue
                self._safe(self._on_request, frames[0], parsed)
            else:
                parsed = parse_reply(message)
                if parsed is None:
                    self.bad_messages += 1
                    continue
                self._safe(self._on_reply, self._by_socket[sock], parsed)

    def _main(self) -> None:
        zmq = self._zmq
        self._poller = zmq.Poller()
        self._poller.register(self._router, zmq.POLLIN)
        self._poller.register(self._wake_r, zmq.POLLIN)
        while True:
            try:
                events = dict(self._poller.poll(100))
            except zmq.ZMQError as exc:
                if exc.errno == errno.EINTR:
                    continue
                logger.error(f"kv-l1-global: the side channel's poller failed: {exc}")
                break
            try:
                if self._wake_r in events:
                    try:
                        while os.read(self._wake_r, 4096):
                            pass
                    except BlockingIOError:
                        pass
                self._flush()
                if events.get(self._router):
                    self._drain(self._router, True)
                for sock in list(self._by_socket):
                    if events.get(sock):
                        self._drain(sock, False)
            except Exception as exc:  # noqa: BLE001 - the I/O thread outlives any one bad step
                self.errors += 1
                if self.errors <= 10 or self.errors % 1000 == 0:
                    logger.error(f"kv-l1-global: side channel step failed ({self.errors}): {exc}")
            if not self._running:
                self._flush()
                break

    def _close_sockets(self) -> None:
        for dealer in self._dealers.values():
            dealer.close(linger=_CLOSE_LINGER_MS)
        self._dealers.clear()
        self._by_socket.clear()
        self._router.close(linger=_CLOSE_LINGER_MS)  # the last GONEs and DECLINEs
        with self._wake_lock:
            fds, self._wake_r, self._wake_w = (self._wake_r, self._wake_w), -1, -1
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
