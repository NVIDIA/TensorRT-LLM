# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test-only transport and blob-store scaffolding for zmq_wire unit tests.

Relocated out of production modules ``transport.py`` and ``codec.py`` so runtime
code ships only production framing and codec logic.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import math
import queue
import secrets
import threading
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Optional

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
from tensorrt_llm.executor.utils import ResponseWrapper
from tensorrt_llm.executor.zmq_wire import codec as _codec
from tensorrt_llm.executor.zmq_wire.transport import (
    FRAME_MAGIC,
    ChannelTag,
    FrameFormatError,
    ServeEngineZmqError,
    StrictProtoWireError,
    WireStats,
    get_zmq_wire_mode,
    pack_raw_frame,
    unpack_raw_frame,
)
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from google.protobuf.message import Message as ProtoMessage


def require_step_result(response: object) -> _codec.ZmqStepResult | _codec._FastZmqStepResult:
    """Return the result of an expected successful wire response."""
    assert isinstance(response, (_codec.ZmqStepResponse, ResponseWrapper))
    result = response.result
    assert isinstance(result, (_codec.ZmqStepResult, _codec._FastZmqStepResult))
    return result


def require_row_extra(row: wc.FrameRow) -> pb.output_pb2.RowExtra:
    """Return the parsed extra fields of a decoded output row."""
    extra = row.extra
    assert isinstance(extra, pb.output_pb2.RowExtra)
    return extra


def _unpack_router_parts(parts: Sequence[bytes]) -> tuple[bytes, bytes]:
    """Extract (identity, payload) from a ROUTER multipart frame."""
    if len(parts) == 2:
        return parts[0], parts[1]
    if len(parts) == 3 and parts[1] == b"":
        return parts[0], parts[2]
    raise FrameFormatError(
        f"Expected 2-part (or 3-part delimited) ROUTER frame, got {len(parts)} parts"
    )


class InMemoryZmqQueue:
    """In-memory raw-bytes transport double supporting PAIR and ROUTER/DEALER patterns.

    Exposes a pyzmq-compatible surface (send, recv, send_multipart, recv_multipart, poll)
    so ZmqRawSocketWrapper can run identically with either real pyzmq sockets or pure-Python
    unit tests without pyzmq.
    """

    def __init__(self, *, is_router: bool = False, name: str = "inmem") -> None:
        self.is_router = is_router
        self.name = name
        self._peer: Optional[InMemoryZmqQueue] = None
        self._peers_by_id: dict[bytes, InMemoryZmqQueue] = {}
        self._identity: bytes = f"{name}-{id(self)}".encode("utf-8")
        self._inbox: collections.deque[bytes | list[bytes]] = collections.deque()
        self._cond = threading.Condition()
        self._closed = False

    @classmethod
    def make_pair(
        cls, name_a: str = "client", name_b: str = "server"
    ) -> tuple[InMemoryZmqQueue, InMemoryZmqQueue]:
        """Create a bidirectional pair of connected queues."""
        a = cls(is_router=False, name=name_a)
        b = cls(is_router=False, name=name_b)
        a._peer = b
        b._peer = a
        return a, b

    @classmethod
    def make_router(cls, name: str = "router") -> InMemoryZmqQueue:
        """Create a ROUTER-like queue that multiple DEALER queues can connect to."""
        return cls(is_router=True, name=name)

    def connect_dealer(self, router: InMemoryZmqQueue, identity: Optional[bytes] = None) -> None:
        """Attach this queue as a DEALER client of `router`."""
        if not router.is_router:
            raise ValueError("Target queue is not a router")
        if identity is not None:
            self._identity = bytes(identity)
        self._peer = router
        router._peers_by_id[self._identity] = self

    def _enqueue_local(self, item: bytes | list[bytes]) -> None:
        with self._cond:
            if self._closed:
                raise ServeEngineZmqError(f"Queue {self.name!r} is closed")
            self._inbox.append(item)
            self._cond.notify_all()

    def send(self, data: bytes, flags: int = 0) -> None:
        del flags
        if self._peer is None:
            raise ServeEngineZmqError(f"Queue {self.name!r} is not connected to a peer")
        raw = bytes(data)
        if self._peer.is_router:
            self._peer._enqueue_local([self._identity, raw])
        else:
            self._peer._enqueue_local(raw)

    def send_multipart(self, parts: list[bytes], flags: int = 0) -> None:
        del flags
        if self.is_router:
            if len(parts) < 2:
                raise ValueError("ROUTER send_multipart requires [identity, payload, ...]")
            identity = bytes(parts[0])
            peer = self._peers_by_id.get(identity)
            if peer is None:
                raise ServeEngineZmqError(f"Unknown ROUTER client identity: {identity!r}")
            if len(parts) == 2:
                peer._enqueue_local(bytes(parts[1]))
            else:
                peer._enqueue_local([bytes(p) for p in parts[1:]])
        else:
            if self._peer is None:
                raise ServeEngineZmqError(f"Queue {self.name!r} is not connected")
            if self._peer.is_router:
                self._peer._enqueue_local([self._identity] + [bytes(p) for p in parts])
            else:
                self._peer._enqueue_local([bytes(p) for p in parts])

    def recv(self, flags: int = 0, timeout: Optional[float] = None) -> bytes:
        item = self._recv_raw(flags=flags, timeout=timeout)
        if isinstance(item, list):
            return item[-1]
        return item

    def recv_multipart(self, flags: int = 0, timeout: Optional[float] = None) -> list[bytes]:
        item = self._recv_raw(flags=flags, timeout=timeout)
        if isinstance(item, list):
            return item
        return [item]

    def _recv_raw(self, *, flags: int = 0, timeout: Optional[float] = None) -> bytes | list[bytes]:
        # Support pyzmq NOBLOCK (= 1) semantics
        noblock = bool(flags & 1)
        deadline = None if (timeout is None or noblock) else (time.monotonic() + timeout)
        with self._cond:
            while not self._inbox:
                if self._closed:
                    raise ServeEngineZmqError(f"Queue {self.name!r} is closed")
                if noblock:
                    raise queue.Empty()
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise queue.Empty()
                    self._cond.wait(timeout=remaining)
                else:
                    self._cond.wait()
            return self._inbox.popleft()

    def poll(self, timeout: int = 0) -> int:
        """Poll for readability; `timeout` is in milliseconds (matching pyzmq Socket.poll)."""
        deadline = None if timeout < 0 else (time.monotonic() + timeout / 1000.0)
        with self._cond:
            while not self._inbox:
                if self._closed:
                    return 0
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return 0
                    self._cond.wait(timeout=remaining)
                else:
                    self._cond.wait()
            return 1

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class ZmqRawSocketWrapper:
    """Wrapper over a real pyzmq socket (or ZeroMqQueue.socket) OR InMemoryZmqQueue.

    Provides zero-pickle raw protobuf framing with mandatory HMAC-SHA256 verification and
    strict mode enforcement. Tracks frame and fallback counters atomically.
    """

    def __init__(
        self,
        socket_or_queue: object,
        hmac_key: bytes,
        *,
        mode: Optional[str] = None,
        is_router: Optional[bool] = None,
        stats: Optional[WireStats] = None,
        pickle_send_fallback: Optional[Callable[[object, Optional[bytes]], None]] = None,
        pickle_recv_fallback: Optional[Callable[[bytes], object]] = None,
    ) -> None:
        if not isinstance(hmac_key, (bytes, bytearray)) or len(hmac_key) == 0:
            raise ValueError("hmac_key must be non-empty bytes")
        self._sock = socket_or_queue
        self._hmac_key = bytes(hmac_key)
        self._mode = get_zmq_wire_mode(mode)
        if is_router is None:
            self._is_router = self._detect_router(socket_or_queue)
        else:
            self._is_router = bool(is_router)
        self._stats = stats if stats is not None else WireStats()
        self._lock = threading.Lock()
        self._last_identity: Optional[bytes] = None
        self._pickle_send_fallback = pickle_send_fallback
        self._pickle_recv_fallback = pickle_recv_fallback

    @staticmethod
    def _detect_router(sock: object) -> bool:
        if isinstance(sock, InMemoryZmqQueue):
            return sock.is_router
        sock_type = getattr(sock, "socket_type", None)
        if sock_type is None:
            sock_type = getattr(sock, "type", None)
        try:
            import zmq

            return sock_type == zmq.ROUTER
        except ImportError:
            return False

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def hmac_key(self) -> bytes:
        return self._hmac_key

    @property
    def stats(self) -> WireStats:
        return self._stats

    @property
    def proto_frames_sent(self) -> int:
        return self._stats.proto_frames_sent

    @property
    def proto_frames_recv(self) -> int:
        return self._stats.proto_frames_recv

    @property
    def control_frames_sent(self) -> int:
        return self._stats.control_frames_sent

    @property
    def control_frames_recv(self) -> int:
        return self._stats.control_frames_recv

    @property
    def pickle_fallbacks(self) -> int:
        return self._stats.pickle_fallbacks

    def get_wire_stats(self) -> dict[str, int]:
        with self._lock:
            return self._stats.as_dict()

    def _raw_socket(self) -> object:
        """Return underlying raw socket if wrapped in a ZeroMqQueue-like object."""
        if hasattr(self._sock, "setup_lazily"):
            self._sock.setup_lazily()
        if hasattr(self._sock, "socket") and self._sock.socket is not None:
            return self._sock.socket
        return self._sock

    def send_proto(
        self,
        channel_tag: int | ChannelTag,
        sub_tag: int,
        message_or_bytes: ProtoMessage | bytes | bytearray | memoryview,
        *,
        routing_id: Optional[bytes] = None,
        flags: int = 0,
    ) -> bytes:
        """Serialize protobuf message (or raw bytes), wrap in HMAC frame, and send."""
        if hasattr(message_or_bytes, "SerializeToString"):
            payload = message_or_bytes.SerializeToString()
        elif isinstance(message_or_bytes, (bytes, bytearray, memoryview)):
            payload = bytes(message_or_bytes)
        else:
            raise TypeError(
                f"send_proto expects protobuf Message or bytes, got {type(message_or_bytes).__name__}"
            )
        tag = ChannelTag(int(channel_tag))
        frame = pack_raw_frame(tag, sub_tag, payload, self._hmac_key)
        sock = self._raw_socket()
        if self._is_router:
            ident = routing_id if routing_id is not None else self._last_identity
            if ident is None:
                raise ValueError("ROUTER socket requires routing_id")
            sock.send_multipart([ident, frame], flags=flags)
        else:
            sock.send(frame, flags=flags)
        with self._lock:
            self._stats.proto_frames_sent += 1
            if tag in (ChannelTag.CONTROL_REQUEST, ChannelTag.CONTROL_RESPONSE):
                self._stats.control_frames_sent += 1
        return frame

    def send_raw_bytes(
        self, raw_frame: bytes, *, routing_id: Optional[bytes] = None, flags: int = 0
    ) -> None:
        """Send an already-constructed raw bytes buffer (e.g. for tamper/protocol tests)."""
        sock = self._raw_socket()
        if self._is_router:
            ident = routing_id if routing_id is not None else self._last_identity
            if ident is None:
                raise ValueError("ROUTER socket requires routing_id")
            sock.send_multipart([ident, raw_frame], flags=flags)
        else:
            sock.send(raw_frame, flags=flags)

    def send_shutdown(self, sub_tag: int = 0, *, routing_id: Optional[bytes] = None) -> bytes:
        """Send a signed SHUTDOWN_SENTINEL frame without touching pickle."""
        return self.send_proto(ChannelTag.SHUTDOWN_SENTINEL, sub_tag, b"", routing_id=routing_id)

    def send_with_fallback(
        self, obj: object, *, routing_id: Optional[bytes] = None, reason: str = "unspecified"
    ) -> None:
        """Explicitly invoke fallback send path; raises StrictProtoWireError in strict mode."""
        if self._mode == "strict":
            raise StrictProtoWireError(
                f"Pickle fallback forbidden in strict mode (send reason: {reason})"
            )
        with self._lock:
            self._stats.pickle_fallbacks += 1
        if self._pickle_send_fallback is not None:
            self._pickle_send_fallback(obj, routing_id)
            return
        if hasattr(self._sock, "put"):
            self._sock.put(obj, routing_id=routing_id)
            return
        raise StrictProtoWireError(f"No pickle fallback transport available (reason: {reason})")

    def poll(self, timeout_s: float = 0.0) -> bool:
        """Return True if a frame is available within `timeout_s` seconds."""
        sock = self._raw_socket()
        if timeout_s < 0:
            timeout_ms = -1
        elif timeout_s == 0:
            timeout_ms = 0
        else:
            timeout_ms = math.ceil(timeout_s * 1000)
        return bool(sock.poll(timeout_ms))

    def recv_frame(
        self,
        *,
        timeout: Optional[float] = None,
        return_identity: bool = False,
    ) -> (
        tuple[ChannelTag, int, bytes]
        | tuple[str, object]
        | tuple[tuple[ChannelTag, int, bytes] | tuple[str, object], Optional[bytes]]
    ):
        """Receive one frame.

        Returns:
            For raw proto frames: (ChannelTag, sub_tag, payload_bytes) or
            ((ChannelTag, sub_tag, payload_bytes), identity) when return_identity=True.
            For non-proto frames:
              - In strict mode: raises StrictProtoWireError immediately (never calls pickle).
              - In auto/off mode: records pickle_fallbacks += 1 and delegates to
                pickle_recv_fallback, returning ('pickle', obj) or (('pickle', obj), identity).
        """
        if timeout is not None and timeout < 0:
            raise ValueError(f"timeout must be >= 0, got {timeout}")
        sock = self._raw_socket()
        identity: Optional[bytes] = None

        if isinstance(sock, InMemoryZmqQueue):
            if self._is_router:
                parts = sock.recv_multipart(timeout=timeout)
                identity, raw = _unpack_router_parts(parts)
                self._last_identity = identity
            else:
                raw = sock.recv(timeout=timeout)
        else:
            if timeout is not None:
                timeout_ms = math.ceil(timeout * 1000) if timeout > 0 else 0
                if not sock.poll(timeout_ms):
                    raise queue.Empty()
            if self._is_router:
                parts = sock.recv_multipart()
                identity, raw = _unpack_router_parts(parts)
                self._last_identity = identity
            else:
                raw = sock.recv()

        if raw and raw[0] == FRAME_MAGIC:
            tag, sub_tag, payload = unpack_raw_frame(raw, self._hmac_key)
            with self._lock:
                self._stats.proto_frames_recv += 1
                if tag in (ChannelTag.CONTROL_REQUEST, ChannelTag.CONTROL_RESPONSE):
                    self._stats.control_frames_recv += 1
            result = (tag, sub_tag, payload)
            return (result, identity) if return_identity else result

        # Non-proto frame (e.g. legacy pickled payload starting with 0x80)
        if self._mode == "strict":
            first_byte = raw[0] if raw else -1
            raise StrictProtoWireError(
                f"Received non-proto frame (first_byte=0x{first_byte:02x}, len={len(raw)}) "
                "in strict zero-pickle mode"
            )
        with self._lock:
            self._stats.pickle_fallbacks += 1
        if self._pickle_recv_fallback is not None:
            obj = self._pickle_recv_fallback(raw)
        elif hasattr(self._sock, "_parse_data"):
            obj = self._sock._parse_data(raw)
        else:
            raise StrictProtoWireError(
                "Received non-proto frame and no pickle fallback parser is configured"
            )
        wrapped = ("pickle", obj)
        return (wrapped, identity) if return_identity else wrapped

    def close(self) -> None:
        if hasattr(self._sock, "close"):
            self._sock.close()


@dataclasses.dataclass
class BlobRecord:
    """Stored blob entry owned by a session (or anonymous when session_id == 0)."""

    blob_id: int
    session_id: int
    data: bytearray
    digest: bytes
    handle: Optional[int] = None
    created_at_s: float = dataclasses.field(default_factory=time.monotonic)


class LocalBlobStore:
    """In-memory BlobStore + SHM/CUDA_IPC tracker used by codec unit tests."""

    def __init__(
        self,
        *,
        session_quota_bytes: int = 1 << 30,
        host_quota_bytes: int = 4 << 30,
    ) -> None:
        self._lock = threading.Lock()
        self._blobs: dict[int, BlobRecord] = {}
        self._by_session_handle: dict[tuple[int, int], set[int]] = {}
        self._session_bytes: dict[int, int] = {}
        self._total_bytes = 0
        self._session_quota_bytes = session_quota_bytes
        self._host_quota_bytes = host_quota_bytes
        self._shm_by_handle: dict[tuple[int, int], list[pb.common_pb2.ShmLocation]] = {}
        self._cuda_keepalive_by_handle: dict[tuple[int, int], list[object]] = {}
        self._cuda_keepalive_ring: list[object] = []
        self._cuda_keepalive_max_ring = 256

    def _alloc_blob_id_locked(self) -> int:
        while True:
            bid = secrets.randbits(63) | 1
            if bid not in self._blobs:
                return bid

    def track_cuda_ipc(
        self,
        session_id: int,
        keepalive_tensor: object,
        *,
        handle: Optional[int] = None,
    ) -> None:
        """Pin a CUDA tensor for CUDA IPC until the handle/session is released."""
        with self._lock:
            if handle is not None:
                self._cuda_keepalive_by_handle.setdefault(
                    (int(session_id), int(handle)), []
                ).append(keepalive_tensor)
            else:
                self._cuda_keepalive_ring.append(keepalive_tensor)
                if len(self._cuda_keepalive_ring) > self._cuda_keepalive_max_ring:
                    del self._cuda_keepalive_ring[
                        : len(self._cuda_keepalive_ring) - self._cuda_keepalive_max_ring
                    ]
        _codec._record_tracked_cuda_ipc(self, int(session_id), handle, keepalive_tensor)

    def remove_cuda_ipc(
        self,
        session_id: int,
        keepalive_tensor: object,
        *,
        handle: Optional[int] = None,
    ) -> bool:
        """Unpin one CUDA IPC keepalive tensor without touching other entries on the same key."""
        with self._lock:
            if handle is not None:
                key = (int(session_id), int(handle))
                bucket = self._cuda_keepalive_by_handle.get(key)
                if not bucket:
                    return False
                for i in range(len(bucket) - 1, -1, -1):
                    if bucket[i] is keepalive_tensor:
                        del bucket[i]
                        if not bucket:
                            self._cuda_keepalive_by_handle.pop(key, None)
                        return True
                return False
            for i in range(len(self._cuda_keepalive_ring) - 1, -1, -1):
                if self._cuda_keepalive_ring[i] is keepalive_tensor:
                    del self._cuda_keepalive_ring[i]
                    return True
            return False

    def put_blob(
        self,
        data: bytes | bytearray | memoryview,
        *,
        session_id: int = 0,
        handle: Optional[int] = None,
        expected_digest: bytes = b"",
    ) -> pb.common_pb2.BlobLocation:
        raw = bytes(data)
        digest = hashlib.sha256(raw).digest()
        if expected_digest and expected_digest != digest:
            raise ValueError("Blob SHA-256 digest mismatch on upload")
        size = len(raw)
        with self._lock:
            if self._total_bytes + size > self._host_quota_bytes:
                raise MemoryError("Host blob quota exceeded")
            if session_id != 0:
                cur_sess = self._session_bytes.get(session_id, 0)
                if cur_sess + size > self._session_quota_bytes:
                    raise MemoryError(f"Session {session_id} blob quota exceeded")
                self._session_bytes[session_id] = cur_sess + size
            blob_id = self._alloc_blob_id_locked()
            self._blobs[blob_id] = BlobRecord(
                blob_id=blob_id,
                session_id=session_id,
                data=bytearray(raw),
                digest=digest,
                handle=handle,
            )
            self._total_bytes += size
            if handle is not None:
                self._by_session_handle.setdefault((session_id, handle), set()).add(blob_id)
        _codec._record_tracked_blob(self, int(session_id), blob_id)
        return pb.common_pb2.BlobLocation(blob_id=blob_id, size=size, digest=digest)

    def append_blob(
        self,
        blob_id: int,
        chunk: bytes,
        *,
        session_id: int = 0,
    ) -> ProtoMessage:
        """Append bytes to an existing append-only streaming blob segment."""
        size = len(chunk)
        with self._lock:
            rec = self._blobs.get(blob_id)
            if rec is None:
                raise KeyError(f"Unknown blob_id={blob_id}")
            if rec.session_id != session_id:
                raise PermissionError(
                    f"Session {session_id} cannot append to blob {blob_id} owned by {rec.session_id}"
                )
            if self._total_bytes + size > self._host_quota_bytes:
                raise MemoryError("Host blob quota exceeded")
            if rec.session_id != 0:
                cur_sess = self._session_bytes.get(rec.session_id, 0)
                if cur_sess + size > self._session_quota_bytes:
                    raise MemoryError(f"Session {rec.session_id} blob quota exceeded")
                self._session_bytes[rec.session_id] = cur_sess + size
            rec.data.extend(chunk)
            rec.digest = hashlib.sha256(rec.data).digest()
            self._total_bytes += size
            return pb.common_pb2.BlobLocation(
                blob_id=blob_id, size=len(rec.data), digest=rec.digest
            )

    def get_blob(
        self,
        blob_id: int,
        *,
        session_id: int = 0,
        offset: int = 0,
        length: int = 0,
    ) -> tuple[bytes, bytes]:
        """Return (slice_bytes, full_blob_sha256)."""
        offset = int(offset)
        length = int(length)
        if offset < 0 or length < 0:
            raise ValueError(
                f"Blob offset/length must be >= 0, got offset={offset}, length={length}"
            )
        with self._lock:
            rec = self._blobs.get(blob_id)
            if rec is None:
                raise KeyError(f"Blob not found: blob_id={blob_id}")
            if rec.session_id != session_id:
                raise PermissionError(
                    f"Session {session_id} cannot read blob {blob_id} owned by {rec.session_id}"
                )
            total = len(rec.data)
            if offset > total:
                raise ValueError(f"Blob offset {offset} > size {total}")
            end = total if length == 0 else min(total, offset + length)
            return bytes(rec.data[offset:end]), rec.digest

    def track_shm(self, session_id: int, handle: int, loc: pb.common_pb2.ShmLocation) -> None:
        with self._lock:
            self._shm_by_handle.setdefault((int(session_id), int(handle)), []).append(loc)
        _codec._record_tracked_shm(self, int(session_id), int(handle), loc)

    def remove_shm(
        self, session_id: int, handle: int, loc: pb.common_pb2.ShmLocation, *, unlink: bool = True
    ) -> bool:
        """Remove one tracked SHM location without affecting other segments on the same key."""
        removed = False
        with self._lock:
            key = (int(session_id), int(handle))
            bucket = self._shm_by_handle.get(key)
            if bucket:
                for i in range(len(bucket) - 1, -1, -1):
                    if bucket[i] is loc or bucket[i].name == loc.name:
                        del bucket[i]
                        removed = True
                        break
                if not bucket:
                    self._shm_by_handle.pop(key, None)
        if removed and unlink:
            try:
                wc.unlink_shm(loc)
            except (OSError, ValueError) as exc:
                logger.warning("Failed to unlink serve_engine SHM segment %s: %s", loc.name, exc)
        return removed

    def remove_blob(self, blob_id: int, *, session_id: int = 0) -> bool:
        """Delete a single blob owned by ``session_id`` without disturbing sibling blobs."""
        return self.release(session_id=session_id, blob_ids=(int(blob_id),)) > 0

    def release(
        self,
        *,
        session_id: int = 0,
        blob_ids: Sequence[int] = (),
        handles: Sequence[int] = (),
    ) -> int:
        released = 0
        shm_to_unlink: list[pb.common_pb2.ShmLocation] = []
        with self._lock:
            ids_to_drop: set[int] = set(int(b) for b in blob_ids)
            for h in handles:
                key = (session_id, int(h))
                ids_to_drop.update(self._by_session_handle.pop(key, set()))
                shm_to_unlink.extend(self._shm_by_handle.pop(key, ()))
                self._cuda_keepalive_by_handle.pop(key, None)
            for bid in ids_to_drop:
                rec = self._blobs.get(bid)
                if rec is None:
                    continue
                if rec.session_id != session_id:
                    continue
                self._blobs.pop(bid)
                size = len(rec.data)
                self._total_bytes = max(0, self._total_bytes - size)
                if rec.session_id != 0:
                    self._session_bytes[rec.session_id] = max(
                        0, self._session_bytes.get(rec.session_id, 0) - size
                    )
                if rec.handle is not None:
                    key = (rec.session_id, rec.handle)
                    s = self._by_session_handle.get(key)
                    if s is not None:
                        s.discard(bid)
                        if not s:
                            self._by_session_handle.pop(key, None)
                released += 1
        for loc in shm_to_unlink:
            try:
                wc.unlink_shm(loc)
            except (OSError, ValueError) as exc:
                logger.warning(
                    "Failed to unlink SHM %r during LocalBlobStore.release: %s", loc, exc
                )
        return released

    def release_session(self, session_id: int) -> int:
        with self._lock:
            ids = [bid for bid, rec in self._blobs.items() if rec.session_id == session_id]
            handles = list(
                {h for (sid, h) in self._shm_by_handle.keys() if sid == session_id}
                | {h for (sid, h) in self._cuda_keepalive_by_handle.keys() if sid == session_id}
            )
        return self.release(session_id=session_id, blob_ids=ids, handles=handles)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def blob_count(self) -> int:
        with self._lock:
            return len(self._blobs)


__all__ = [
    "BlobRecord",
    "InMemoryZmqQueue",
    "LocalBlobStore",
    "ZmqRawSocketWrapper",
]
