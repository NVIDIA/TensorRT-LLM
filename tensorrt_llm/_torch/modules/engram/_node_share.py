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
"""A node-local resource that the first process to claim its name loads and then serves, as file descriptors,
to the user's other processes, over an abstract UNIX socket."""

import contextlib
import errno
import functools
import json
import os
import socket
import struct
import threading
import time
import weakref
from typing import Callable, TypeVar

from tensorrt_llm.logger import logger

# A node-share name that stays bound this long without being served has no live owner.
_UNSERVED_TIMEOUT_S = 30
# A joiner gives up on an owner that has not published, or not finished, the content after this
# long: well past the allocation, page-cache eviction and load an owner may legitimately be in.
_OWNER_TIMEOUT_S = 30 * 60  # 30 min
# How often a joiner says it is still waiting for its owner.
_WAIT_LOG_INTERVAL_S = 60  # 1 min
# Maximum time close() waits for the serving thread to exit.
_CLOSE_JOIN_TIMEOUT_S = 5.0
_READY = b"ready"

_T = TypeVar("_T")


def _peer_uid(connection: socket.socket) -> int:
    credentials = connection.getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
    )
    return struct.unpack("3i", credentials)[1]


class _Served:
    """What a node-share owner serves: descriptors and a payload, then a ready notice; joiners
    that arrive before the notice keep their connections open for it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.fds: list[int] = []
        self.payload = b""
        self.ready = False
        self.closed = False
        self.waiting: list[socket.socket] = []
        self.thread: threading.Thread | None = None


def _serve(listener: socket.socket, served: _Served) -> None:
    """Send the descriptors and payload to each same-user peer until the listener closes."""
    try:
        while True:
            try:
                connection, _ = listener.accept()
            except OSError as error:
                if error.errno in (errno.EINVAL, errno.EBADF):
                    return
                with served.lock:
                    if served.closed:
                        return
                logger.warning(f"Engram node share: accept failed: {error}")
                # Persistent errors such as EMFILE would otherwise spin.
                time.sleep(1)
                continue
            with served.lock:
                if served.closed:
                    connection.close()
                    return
                try:
                    if _peer_uid(connection) == os.getuid():
                        socket.send_fds(connection, [served.payload], served.fds)
                        if not served.ready:
                            served.waiting.append(connection)
                            continue
                        connection.send(_READY)
                except OSError as error:
                    logger.warning(f"Engram node share: could not serve a peer: {error}")
                connection.close()
    finally:
        # A name that no thread serves must not stay bound; its waiting joiners elect again.
        with contextlib.suppress(OSError):
            listener.shutdown(socket.SHUT_RDWR)
        listener.close()
        with served.lock:
            for connection in served.waiting:
                connection.close()
            served.waiting.clear()


def _close_listener(listener: socket.socket, served: _Served) -> None:
    # Shutdown wakes a blocked accept and refuses new peers; close frees the name.
    with contextlib.suppress(OSError):
        listener.shutdown(socket.SHUT_RDWR)
    listener.close()
    thread: threading.Thread | None = None
    try:
        with served.lock:
            served.closed = True
            thread, served.thread = served.thread, None
            for connection in served.waiting:
                connection.close()
            served.waiting.clear()
            for fd in served.fds:
                os.close(fd)
            served.fds = []
    finally:
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=_CLOSE_JOIN_TIMEOUT_S)


def _forget_in_child(listener: weakref.ReferenceType, served: _Served) -> None:
    # A forked child neither serves nor keeps the name, the joiners' connections or the memory alive;
    # it closes only its own copies (no shutdown), and the serving thread may have held the lock.
    served.lock = threading.Lock()
    child_listener = listener()
    if child_listener is not None:
        child_listener.close()
    for connection in served.waiting:
        connection.close()
    served.waiting = []
    for fd in served.fds:
        os.close(fd)
    served.fds = []
    served.thread = None
    served.closed = True


class NodeShare:
    """A resource of this node that the first process to claim its name allocates, serves as file
    descriptors to the user's other processes, fills, and marks ready; it stops when closed,
    collected, or at exit."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._listener: socket.socket | None = None
        self._served = _Served()
        self._finalizer: weakref.finalize | None = None
        # A joiner's connection to its owner, open until the owner's ready notice or exit.
        self._connection: socket.socket | None = None

    def join(self, claim_after_s: float = 0.0) -> tuple[list[int], dict] | None:
        """Claim the name (None), not before ``claim_after_s``, or wait for its owner's descriptors and
        metadata, claiming it again if that owner goes away first; the caller closes the descriptors
        and then calls ``wait_ready``, which the owner answers only once the content is complete.
        Raises ``TimeoutError`` if an owner does not publish within ``_OWNER_TIMEOUT_S``."""
        claim_at = time.monotonic() + claim_after_s
        deadline = claim_at + _UNSERVED_TIMEOUT_S
        next_log = time.monotonic()
        while True:
            if time.monotonic() >= claim_at and self._claim():
                return None
            client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            try:
                try:
                    client.connect("\0" + self.name)
                except ConnectionRefusedError:
                    # Unclaimed yet, or bound but not listening: an owner starting up or shutting down.
                    now = time.monotonic()
                    if now > deadline:
                        raise RuntimeError(f"node share {self.name} is held but never served")
                    if now < claim_at and now >= next_log:
                        logger.info(
                            f"Node share {self.name}: no owner yet; waiting up to "
                            f"{claim_at - now:.0f} s for one before claiming it"
                        )
                        next_log = now + _WAIT_LOG_INTERVAL_S
                    time.sleep(0.1)
                    continue
                if _peer_uid(client) != os.getuid():
                    raise PermissionError(f"node share {self.name} is held by another user")
                try:
                    payload, fds, _, _ = self._wait_for_owner(
                        client, lambda: socket.recv_fds(client, 1 << 16, 1), "publish it"
                    )
                except ConnectionResetError:
                    payload, fds = b"", []
                if payload:
                    try:
                        meta = json.loads(payload)
                    except ValueError:
                        for fd in fds:
                            os.close(fd)
                        raise
                    self._connection, client = client, None
                    return fds, meta
            finally:
                if client is not None:
                    client.close()
            logger.info(f"Node share {self.name}: its owner left before publishing; electing again")
            deadline = time.monotonic() + _UNSERVED_TIMEOUT_S

    def wait_ready(self) -> bool:
        """Joiner: block until the owner marks the content ready (True) or goes away first (False);
        raises ``TimeoutError`` if it does neither within ``_OWNER_TIMEOUT_S``."""
        connection, self._connection = self._connection, None
        if connection is None:
            return False
        with connection:
            try:
                answer = self._wait_for_owner(
                    connection, lambda: connection.recv(len(_READY)), "finish it"
                )
            except TimeoutError:
                raise
            except OSError:
                return False
        return answer == _READY

    def _wait_for_owner(
        self, connection: socket.socket, receive: Callable[[], _T], what: str
    ) -> _T:
        """``receive()`` on ``connection``, logging while the owner is silent; raises
        ``TimeoutError`` once it has been silent for ``_OWNER_TIMEOUT_S``."""
        start = time.monotonic()
        connection.settimeout(_WAIT_LOG_INTERVAL_S)
        while True:
            try:
                return receive()
            except TimeoutError:
                waited = time.monotonic() - start
                if waited >= _OWNER_TIMEOUT_S:
                    raise TimeoutError(
                        f"node share {self.name}: its owner did not {what} within {waited:.0f} s"
                    ) from None
                logger.info(
                    f"Node share {self.name}: waited {waited:.0f} s for its owner to {what}"
                )

    def _claim(self) -> bool:
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            listener.bind("\0" + self.name)
            listener.listen(64)
        except OSError as error:
            listener.close()
            if error.errno == errno.EADDRINUSE:
                return False
            raise
        self._listener = listener
        self._finalizer = weakref.finalize(self, _close_listener, listener, self._served)
        os.register_at_fork(
            after_in_child=functools.partial(_forget_in_child, weakref.ref(listener), self._served)
        )
        return True

    def publish(self, fds: list[int], meta: dict) -> None:
        """Owner: serve ``fds``, which this share then owns, and ``meta`` to joiners, who wait for
        ``mark_ready`` before they use the content."""
        payload = json.dumps(meta).encode()
        with self._served.lock:
            if self._served.closed:
                for fd in fds:
                    os.close(fd)
                return
            self._served.fds = fds
            self._served.payload = payload
            thread = threading.Thread(
                target=_serve,
                args=(self._listener, self._served),
                name="engram-node-share",
                daemon=True,
            )
            thread.start()
            self._served.thread = thread

    def mark_ready(self) -> None:
        """Owner: the content is complete; release the joiners waiting for it."""
        with self._served.lock:
            self._served.ready = True
            for connection in self._served.waiting:
                with contextlib.suppress(OSError):
                    connection.send(_READY)
                connection.close()
            self._served.waiting.clear()

    def close(self) -> None:
        """Owner: stop serving and free the name, so waiting joiners elect another owner. Joiner:
        drop the connection to the owner."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        if self._finalizer is not None:
            self._finalizer()
