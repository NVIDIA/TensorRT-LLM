# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Session-owned blob/SHM/CUDA_IPC store and BlobService gRPC servicer (CTL-11..CTL-13)."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import logging
import os
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from typing import Protocol, TypeVar

import grpc
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.contracts.engine.v1.wire_codec import _open_shm_readonly_fd, _read_shm_fd_slice

from .capabilities import resolve_effective_session_blob_quota

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

DEFAULT_SESSION_BLOB_QUOTA_BYTES = 256 * 1024 * 1024  # 256 MiB
DEFAULT_HOST_BLOB_QUOTA_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
DEFAULT_MAX_BLOB_RECORDS = 65536
DEFAULT_BLOB_TTL_MS = 300_000  # 5 minutes
DEFAULT_CHUNK_BYTES = 1 * 1024 * 1024  # 1 MiB
DEFAULT_UPLOAD_IDLE_TIMEOUT_S = 30.0
_FETCH_OFFLOAD_THRESHOLD_BYTES = 64 * 1024  # 64 KiB


def _cuda_tensor_nbytes(tensor: object) -> int | None:
    """Return ``tensor`` byte count if it is a CUDA tensor, or ``None`` otherwise."""
    if not getattr(tensor, "is_cuda", False):
        return None
    numel_fn = getattr(tensor, "numel", None)
    elem_size_fn = getattr(tensor, "element_size", None)
    if callable(numel_fn) and callable(elem_size_fn):
        try:
            return max(0, int(numel_fn()) * int(elem_size_fn()))
        except (TypeError, ValueError, RuntimeError):
            return None
    return None


async def _anext_with_timeout(
    iterator: AsyncIterator[_T],
    timeout_s: float,
) -> tuple[bool, _T | None]:
    """Read one item from ``iterator`` with a Python 3.10+ compatible idle timeout.

    Returns ``(True, item)`` on success, ``(False, None)`` on ``StopAsyncIteration``,
    raises ``TimeoutError`` if ``timeout_s > 0`` expires, and preserves external task
    cancellation cleanly.
    """
    if timeout_s <= 0:
        try:
            return True, await iterator.__anext__()
        except StopAsyncIteration:
            return False, None

    next_task: asyncio.Task[_T] = asyncio.ensure_future(iterator.__anext__())
    loop = asyncio.get_running_loop()
    timed_out = False

    def _on_timeout() -> None:
        nonlocal timed_out
        if not next_task.done():
            timed_out = True
            next_task.cancel()

    timer = loop.call_later(timeout_s, _on_timeout)
    try:
        return True, await next_task
    except StopAsyncIteration:
        return False, None
    except asyncio.CancelledError:
        if timed_out:
            raise TimeoutError("UploadBlob stream timed out waiting for next message") from None
        if not next_task.done():
            next_task.cancel()
            try:
                await next_task
            except BaseException:
                pass
        raise
    finally:
        timer.cancel()


def _close_cuda_ipc_keepalive(keepalive: object) -> None:
    closer = getattr(wire_codec, "close_cuda_ipc_keepalive", None)
    if callable(closer):
        closer(keepalive)


def _open_cuda_ipc_ref(
    ref: ProtoMessage,
    *,
    max_bytes: int | None,
    target_device: int | None = None,
) -> object:
    if target_device is not None:
        return wire_codec.open_cuda_ipc_ref(
            ref,
            max_bytes=max_bytes,
            target_device=target_device,
        )
    return wire_codec.open_cuda_ipc_ref(ref, max_bytes=max_bytes)


class BlobError(RuntimeError):
    """Base exception for BlobStore lifecycle and quota errors."""


class BlobQuotaExceededError(BlobError):
    """Raised when storing or growing a blob exceeds session or host quota."""


class BlobSessionClosedError(BlobError):
    """Raised when an in-flight upload attempts to commit after its owning session closed."""


class BlobNotFoundError(KeyError):
    """Raised when a blob_id does not exist or is not owned by the caller session."""


class TensorDeliveryError(ValueError):
    """Raised when no negotiated tensor delivery method can carry a tensor payload."""


class BlobFetchReader:
    """Bounded streaming reader for a pinned in-memory or SHM blob slice.

    Holds either a direct reference to the backing ``bytearray`` (immutable once published,
    surviving concurrent record removal) or a pinned read-only SHM file descriptor (surviving
    concurrent ``unlink``). Callers read one bounded chunk at a time without copying the
    entire range into a second buffer.
    """

    def __init__(
        self,
        *,
        base_offset: int,
        total_len: int,
        cached_digest: bytes,
        offload_chunks: bool,
        data_ref: bytes | bytearray | None = None,
        data_start: int = 0,
        data_lock: threading.RLock | None = None,
        shm_fd: int = -1,
        shm_file_size: int = 0,
        shm_offset: int = 0,
        max_shm_bytes: int | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self.base_offset = base_offset
        self.total_len = total_len
        self.cached_digest = cached_digest
        self.offload_chunks = offload_chunks
        self._data_ref = data_ref
        self._data_start = data_start
        self._data_lock = data_lock
        self._shm_fd = shm_fd
        self._shm_file_size = shm_file_size
        self._shm_offset = shm_offset
        self._max_shm_bytes = max_shm_bytes
        self._on_close = on_close
        self._pos = 0
        self._closed = False
        self._state_lock = threading.Lock()
        self._reading_in_flight = False
        self._close_requested = False
        self._hasher = None if cached_digest else hashlib.sha256()

    @property
    def is_shm(self) -> bool:
        with self._state_lock:
            return self._shm_fd >= 0

    @property
    def remaining(self) -> int:
        return max(0, self.total_len - self._pos)

    def validate_shm_bounds(self) -> None:
        """Validate SHM slice bounds before streaming chunks."""
        if self._shm_fd < 0:
            return
        if self._shm_offset < 0 or self.total_len < 0:
            raise ValueError("invalid shared memory slice bounds")
        if self._max_shm_bytes is not None and self.total_len > self._max_shm_bytes:
            raise ValueError("shared memory slice exceeds max_bytes limit")
        if self._shm_offset + self.total_len > self._shm_file_size:
            raise ValueError("shared memory slice exceeds segment bounds")

    def read_chunk(self, max_bytes: int) -> tuple[bytes, int, bool, bytes]:
        """Read the next bounded chunk and return ``(data, offset, eof, digest_if_eof)``.

        Coordinates with concurrent ``close()`` (for example, when ``FetchBlob`` is cancelled
        while ``asyncio.to_thread(reader.read_chunk, ...)`` is running) so ``_shm_fd`` and the
        ``_on_close`` reader-pin callback are only finalized once no ``os.pread`` is active.
        """
        with self._state_lock:
            if self._closed or self._close_requested:
                raise RuntimeError("BlobFetchReader is closed")
            self._reading_in_flight = True
            data_ref = self._data_ref
            shm_fd = self._shm_fd
        try:
            chunk_cap = max(1, int(max_bytes))
            if self.total_len == 0:
                digest = self.cached_digest if self.cached_digest else self.finalize_digest()
                return b"", self.base_offset, True, digest

            cur_pos = self._pos
            read_len = min(self.total_len - cur_pos, chunk_cap)
            if read_len <= 0:
                return b"", self.base_offset + cur_pos, True, self.finalize_digest()

            if data_ref is not None:
                start = self._data_start + cur_pos
                end = start + read_len
                if self._data_lock is not None:
                    with self._data_lock:
                        mv = memoryview(data_ref)
                        try:
                            chunk = bytes(mv[start:end])
                        finally:
                            mv.release()
                else:
                    mv = memoryview(data_ref)
                    try:
                        chunk = bytes(mv[start:end])
                    finally:
                        mv.release()
                # If a concurrent truncate_blob shortened a pinned append-only blob before
                # this chunk, clamp self._pos and finish cleanly rather than looping forever.
                if len(chunk) < read_len:
                    self._pos = self.total_len
                else:
                    self._pos = cur_pos + read_len
            else:
                chunk = self._read_shm_pread(shm_fd, self._shm_offset + cur_pos, read_len)
                self._pos = cur_pos + read_len

            if self._hasher is not None:
                self._hasher.update(chunk)
            is_last = self._pos >= self.total_len
            digest = self.finalize_digest() if is_last else b""
            return chunk, self.base_offset + cur_pos, is_last, digest
        finally:
            fd_to_close = -1
            on_close_cb: Callable[[], None] | None = None
            with self._state_lock:
                self._reading_in_flight = False
                if self._close_requested and not self._closed:
                    fd_to_close, on_close_cb = self._detach_resources_locked()
            self._finalize_detached(fd_to_close, on_close_cb)

    def _read_shm_pread(self, shm_fd: int, file_offset: int, size: int) -> bytes:
        if size == 0:
            return b""
        buf = bytearray(size)
        mv = memoryview(buf)
        nread = 0
        try:
            while nread < size:
                chunk = os.pread(shm_fd, size - nread, file_offset + nread)
                if not chunk:
                    raise ValueError("shared memory short read")
                mv[nread : nread + len(chunk)] = chunk
                nread += len(chunk)
        except OSError as exc:
            raise ValueError("shared memory segment is unavailable") from exc
        finally:
            mv.release()
        return bytes(buf)

    def finalize_digest(self) -> bytes:
        if self.cached_digest:
            return self.cached_digest
        assert self._hasher is not None
        return self._hasher.digest()

    def _detach_resources_locked(self) -> tuple[int, Callable[[], None] | None]:
        self._closed = True
        self._data_ref = None
        fd = self._shm_fd
        self._shm_fd = -1
        on_close = self._on_close
        self._on_close = None
        return fd, on_close

    @staticmethod
    def _finalize_detached(fd: int, on_close: Callable[[], None] | None) -> None:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if on_close is not None:
            on_close()

    def close(self) -> None:
        fd_to_close = -1
        on_close_cb: Callable[[], None] | None = None
        with self._state_lock:
            if self._closed:
                return
            self._close_requested = True
            if self._reading_in_flight:
                # Defer os.close(fd) and _on_close() until the in-flight worker finishes read_chunk.
                return
            fd_to_close, on_close_cb = self._detach_resources_locked()
        self._finalize_detached(fd_to_close, on_close_cb)

    def __enter__(self) -> BlobFetchReader:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


@dataclasses.dataclass
class BlobRecord:
    """One blob or SHM/CUDA_IPC allocation owned by a session."""

    blob_id: int
    session_id: int
    handle: int | None = None
    data: bytearray = dataclasses.field(default_factory=bytearray)
    digest: bytes = b""
    created_monotonic: float = dataclasses.field(default_factory=lambda: time.monotonic())
    last_activity_monotonic: float = dataclasses.field(init=False)
    shm_location: ProtoMessage | None = None
    cuda_keepalive: object | None = None
    cuda_ipc_key: tuple[bytes, bytes, int, int] | None = None
    size_override: int | None = None
    is_input: bool = False
    pinned: bool = False
    pin_count: int = 0
    active_readers: int = 0
    deferred_charge_bytes: int = 0

    def __post_init__(self) -> None:
        self.last_activity_monotonic = self.created_monotonic
        if self.pinned and self.pin_count == 0:
            self.pin_count = 1
        elif self.pin_count > 0:
            self.pinned = True

    @property
    def is_pinned(self) -> bool:
        return self.pinned or self.pin_count > 0

    @property
    def size(self) -> int:
        if self.size_override is not None:
            return self.size_override
        return len(self.data)


class BlobStore:
    """Thread-safe blob repository with per-session and host byte quotas, SHM and CUDA_IPC tracking.

    Supports:
      - Creating output blobs (optionally append-only segments keyed by ``(session_id, handle)``).
      - Registering SHM / CUDA_IPC allocations so session cleanup or ``ReleaseBlobs`` reclaims them.
      - Storing uploaded input blobs (``UploadBlob``) with SHA-256 verification.
      - Reading byte ranges ``[offset, offset + length)`` for streaming ``FetchBlob``.
      - Releasing by ``blob_id``, by ``(session_id, handle)``, by ``session_id``, or by TTL.
    """

    def __init__(
        self,
        *,
        session_quota_bytes: int = DEFAULT_SESSION_BLOB_QUOTA_BYTES,
        host_quota_bytes: int = DEFAULT_HOST_BLOB_QUOTA_BYTES,
        blob_ttl_ms: int = DEFAULT_BLOB_TTL_MS,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        enable_shm: bool = True,
        enable_cuda_ipc: bool = False,
        max_records: int = DEFAULT_MAX_BLOB_RECORDS,
        cuda_device_index: int | None = None,
    ) -> None:
        self.session_quota_bytes = int(session_quota_bytes)
        self.host_quota_bytes = int(host_quota_bytes)
        self.blob_ttl_ms = int(blob_ttl_ms)
        self.chunk_bytes = max(1, int(chunk_bytes))
        self.enable_shm = bool(enable_shm)
        self.enable_cuda_ipc = bool(enable_cuda_ipc)
        self.max_records = int(max_records)
        self.cuda_device_index: int | None = (
            int(cuda_device_index) if cuda_device_index is not None else None
        )

        self._lock = threading.RLock()
        self._records: dict[int, BlobRecord] = {}
        self._unpinned_lru: OrderedDict[int, None] = OrderedDict()
        self._session_bytes: dict[int, int] = {}
        self._host_bytes: int = 0
        # Index: (session_id, handle) -> set[blob_id]
        self._by_session_handle: dict[tuple[int, int], set[int]] = {}
        # Index: session_id -> set[blob_id]
        self._by_session: dict[int, set[int]] = {}
        # Epoch counters bumped by release_session() / release_all() so in-flight
        # UploadBlob commits cannot outlive a session sweep and leave orphan records.
        self._global_epoch: int = 0
        self._session_epochs: dict[int, int] = {}
        self._closed_sessions: dict[int, None] = {}
        self._max_tracked_closed_sessions: int = 4096

    def _prune_closed_session_tracking_locked(self) -> None:
        """Bound closed-session tracking dicts over long-running server lifetimes."""
        cap = self._max_tracked_closed_sessions
        if len(self._closed_sessions) > cap:
            excess = len(self._closed_sessions) - cap
            for old_sid in list(self._closed_sessions)[:excess]:
                self._closed_sessions.pop(old_sid, None)
                if old_sid not in self._by_session and old_sid not in self._session_bytes:
                    self._session_epochs.pop(old_sid, None)
        if len(self._session_epochs) > cap * 2:
            for old_sid in list(self._session_epochs):
                if (
                    old_sid not in self._by_session
                    and old_sid not in self._session_bytes
                    and old_sid not in self._closed_sessions
                ):
                    self._session_epochs.pop(old_sid, None)
                    if len(self._session_epochs) <= cap:
                        break

    @property
    def host_used_bytes(self) -> int:
        with self._lock:
            return self._host_bytes

    def session_used_bytes(self, session_id: int) -> int:
        with self._lock:
            return self._session_bytes.get(session_id, 0)

    def open_session(self, session_id: int) -> None:
        """Mark ``session_id`` open (clears any prior closed mark for explicit session tracking)."""
        with self._lock:
            self._closed_sessions.pop(session_id, None)

    def reopen_session(self, session_id: int) -> None:
        """Alias for ``open_session(session_id)``."""
        self.open_session(session_id)

    def mark_session_closed(self, session_id: int) -> None:
        """Mark ``session_id`` closed and advance its epoch without waiting for blob sweep."""
        with self._lock:
            self._closed_sessions[session_id] = None
            self._session_epochs[session_id] = self._session_epochs.get(session_id, 0) + 1
            self._prune_closed_session_tracking_locked()

    def is_session_open(self, session_id: int) -> bool:
        """Return False if ``session_id`` has been closed/swept and not reopened."""
        with self._lock:
            return session_id not in self._closed_sessions

    def check_quota(self, session_id: int, additional_bytes: int) -> bool:
        """Return True if ``additional_bytes`` fits within both session and host quotas."""
        if additional_bytes <= 0:
            return True
        with self._lock:
            self._evict_expired_locked()
            if self.host_quota_bytes > 0 and (
                self._host_bytes + additional_bytes > self.host_quota_bytes
            ):
                return False
            if session_id != 0 and self.session_quota_bytes > 0:
                cur = self._session_bytes.get(session_id, 0)
                if cur + additional_bytes > self.session_quota_bytes:
                    return False
            return True

    def reserve_quota(self, session_id: int, nbytes: int) -> None:
        """Atomically reserve quota bytes for an in-flight upload or allocation."""
        nbytes = int(nbytes)
        if nbytes < 0:
            raise ValueError(f"reserve_quota nbytes must be >= 0, got {nbytes}")
        if nbytes == 0:
            return
        with self._lock:
            self._evict_expired_locked()
            self._charge_locked(session_id, nbytes)

    def begin_upload_reservation(self, session_id: int, nbytes: int) -> tuple[int, int]:
        """Atomically reserve ``nbytes`` and capture the session epoch token for commit fencing.

        Works even when ``nbytes == 0`` (e.g., streaming upload without declared ``total_size``)
        so the returned ``(global_epoch, session_epoch)`` still detects a concurrent
        ``release_session(session_id)`` or ``release_all()`` before commit.
        """
        nbytes = int(nbytes)
        if nbytes < 0:
            raise ValueError(f"begin_upload_reservation nbytes must be >= 0, got {nbytes}")
        with self._lock:
            self._evict_expired_locked()
            self._check_record_cap_locked()
            if nbytes > 0:
                self._charge_locked(session_id, nbytes)
            return self._global_epoch, self._session_epochs.get(session_id, 0)

    def extend_upload_reservation(
        self,
        session_id: int,
        nbytes: int,
        *,
        upload_epoch: tuple[int, int] | None = None,
    ) -> None:
        """Reserve additional quota for an in-flight upload while fencing against session closure."""
        nbytes = int(nbytes)
        if nbytes < 0:
            raise ValueError(f"extend_upload_reservation nbytes must be >= 0, got {nbytes}")
        if nbytes == 0:
            return
        with self._lock:
            self._evict_expired_locked()
            cur_epoch = (self._global_epoch, self._session_epochs.get(session_id, 0))
            if upload_epoch is not None and cur_epoch != upload_epoch:
                raise BlobSessionClosedError(f"session {session_id} was closed during blob upload")
            self._charge_locked(session_id, nbytes)

    def release_reservation(self, session_id: int, nbytes: int) -> None:
        """Release previously reserved quota bytes."""
        nbytes = int(nbytes)
        if nbytes <= 0:
            return
        with self._lock:
            self._release_charge_locked(session_id, nbytes)

    def _charge_locked(self, session_id: int, delta_bytes: int) -> None:
        if delta_bytes <= 0:
            return
        if self.host_quota_bytes > 0 and self._host_bytes + delta_bytes > self.host_quota_bytes:
            raise BlobQuotaExceededError(
                f"host blob quota exceeded: used={self._host_bytes} + {delta_bytes} > {self.host_quota_bytes}"
            )
        if session_id != 0 and self.session_quota_bytes > 0:
            cur = self._session_bytes.get(session_id, 0)
            if cur + delta_bytes > self.session_quota_bytes:
                raise BlobQuotaExceededError(
                    f"session {session_id} blob quota exceeded: used={cur} + {delta_bytes} > "
                    f"{self.session_quota_bytes}"
                )
        self._host_bytes += delta_bytes
        if session_id != 0:
            self._session_bytes[session_id] = self._session_bytes.get(session_id, 0) + delta_bytes

    def _release_charge_locked(self, session_id: int, delta_bytes: int) -> None:
        if delta_bytes <= 0:
            return
        self._host_bytes = max(0, self._host_bytes - delta_bytes)
        if session_id != 0:
            cur = self._session_bytes.get(session_id, 0)
            nxt = max(0, cur - delta_bytes)
            if nxt == 0:
                self._session_bytes.pop(session_id, None)
            else:
                self._session_bytes[session_id] = nxt

    def _alloc_id_locked(self) -> int:
        while True:
            bid = secrets.randbits(63) | 1
            if bid not in self._records:
                return bid

    def alloc_ephemeral_session_id(self) -> int:
        """Allocate a high-bit ephemeral owner id distinct from normal generation session_ids.

        Used by session-independent Admin RPCs (such as ``GetMemoryReport``) that return a
        ``BlobLocation`` paired with an ephemeral ``blob_session_id`` for ``FetchBlob`` /
        ``ReleaseBlobs``.
        """
        with self._lock:
            while True:
                # Set bit 63 so ephemeral Admin owner ids cannot collide with sequential
                # SessionService session_ids (1, 2, 3, ...).
                sid = (1 << 63) | secrets.randbits(62) | 1
                if sid not in self._by_session and sid not in self._session_bytes:
                    return sid

    def _check_record_cap_locked(self) -> None:
        if self.max_records > 0 and len(self._records) >= self.max_records:
            raise BlobQuotaExceededError(
                f"blob record count limit exceeded: records={len(self._records)} >= {self.max_records}"
            )

    def _touch_record_locked(self, rec: BlobRecord, *, now: float | None = None) -> None:
        rec.last_activity_monotonic = time.monotonic() if now is None else now
        if not rec.is_pinned and rec.blob_id in self._records:
            self._unpinned_lru[rec.blob_id] = None
            self._unpinned_lru.move_to_end(rec.blob_id)

    def _index_locked(self, rec: BlobRecord) -> None:
        self._records[rec.blob_id] = rec
        if not rec.is_pinned:
            self._unpinned_lru[rec.blob_id] = None
            self._unpinned_lru.move_to_end(rec.blob_id)
        self._by_session.setdefault(rec.session_id, set()).add(rec.blob_id)
        if rec.handle is not None:
            self._by_session_handle.setdefault((rec.session_id, rec.handle), set()).add(rec.blob_id)

    def _on_fetch_reader_closed(self, rec: BlobRecord) -> None:
        with self._lock:
            if rec.active_readers > 0:
                rec.active_readers -= 1
            if rec.active_readers == 0 and rec.deferred_charge_bytes > 0:
                deferred = rec.deferred_charge_bytes
                rec.deferred_charge_bytes = 0
                self._release_charge_locked(rec.session_id, deferred)

    def _drop_record_locked(self, blob_id: int) -> bool:
        rec = self._records.pop(blob_id, None)
        if rec is None:
            return False
        self._unpinned_lru.pop(blob_id, None)
        charge = rec.size
        if rec.active_readers > 0:
            rec.deferred_charge_bytes += charge
        else:
            self._release_charge_locked(rec.session_id, charge)
        if rec.shm_location is not None:
            try:
                wire_codec.unlink_shm(rec.shm_location)
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.warning("Failed to unlink SHM %s: %s", rec.shm_location.name, exc)
        if rec.cuda_keepalive is not None:
            _close_cuda_ipc_keepalive(rec.cuda_keepalive)
            rec.cuda_keepalive = None
        sess_set = self._by_session.get(rec.session_id)
        if sess_set is not None:
            sess_set.discard(blob_id)
            if not sess_set:
                self._by_session.pop(rec.session_id, None)
        if rec.handle is not None:
            key = (rec.session_id, rec.handle)
            h_set = self._by_session_handle.get(key)
            if h_set is not None:
                h_set.discard(blob_id)
                if not h_set:
                    self._by_session_handle.pop(key, None)
        return True

    def _evict_expired_locked(self) -> int:
        if self.blob_ttl_ms <= 0:
            return 0
        cutoff = time.monotonic() - (self.blob_ttl_ms / 1000.0)
        evicted = 0
        while self._unpinned_lru:
            bid = next(iter(self._unpinned_lru))
            rec = self._records.get(bid)
            if rec is None or rec.is_pinned:
                self._unpinned_lru.pop(bid, None)
                continue
            if rec.last_activity_monotonic >= cutoff:
                break
            if self._drop_record_locked(bid):
                evicted += 1
        return evicted

    def evict_expired(self) -> int:
        with self._lock:
            return self._evict_expired_locked()

    def put_blob(
        self,
        session_id: int,
        data: bytes | bytearray | memoryview,
        *,
        handle: int | None = None,
        compute_digest: bool = True,
        digest: bytes | None = None,
        is_input: bool = False,
        pre_reserved: int = 0,
        upload_epoch: tuple[int, int] | None = None,
        check_session_open: bool = False,
    ) -> ProtoMessage:
        """Store raw bytes in the repository and return a ``common_pb2.BlobLocation``.

        When ``upload_epoch`` is provided (from ``begin_upload_reservation``), verifies under
        ``self._lock`` that no ``release_session(session_id)`` or ``release_all()`` ran since
        the upload started; if the session was swept in between, releases ``pre_reserved``
        and raises ``BlobSessionClosedError`` so no orphan record or quota charge survives.
        """
        pre_reserved = int(pre_reserved)
        if pre_reserved < 0:
            raise ValueError(f"pre_reserved must be >= 0, got {pre_reserved}")
        buf = data if isinstance(data, bytearray) else bytearray(data)
        nbytes = len(buf)
        if digest is not None:
            resolved_digest = bytes(digest)
        else:
            resolved_digest = hashlib.sha256(memoryview(buf)).digest() if compute_digest else b""
        with self._lock:
            self._evict_expired_locked()
            cur_epoch = (self._global_epoch, self._session_epochs.get(session_id, 0))
            if (upload_epoch is not None and cur_epoch != upload_epoch) or (
                check_session_open and session_id in self._closed_sessions
            ):
                if pre_reserved > 0:
                    self._release_charge_locked(session_id, pre_reserved)
                raise BlobSessionClosedError(
                    f"session {session_id} was closed before blob upload committed"
                )
            self._check_record_cap_locked()
            delta = nbytes - pre_reserved
            if delta > 0:
                self._charge_locked(session_id, delta)
            elif delta < 0:
                self._release_charge_locked(session_id, -delta)
            bid = self._alloc_id_locked()
            rec = BlobRecord(
                blob_id=bid,
                session_id=session_id,
                handle=handle,
                data=buf,
                digest=resolved_digest,
                is_input=is_input,
            )
            self._index_locked(rec)
        return pb.common_pb2.BlobLocation(blob_id=bid, size=nbytes, digest=resolved_digest)

    def create_append_blob(
        self,
        session_id: int,
        *,
        handle: int | None = None,
        initial_data: bytes = b"",
    ) -> ProtoMessage:
        """Create a pinned append-only blob segment (for streaming generation logits/tensors)."""
        with self._lock:
            self._evict_expired_locked()
            self._check_record_cap_locked()
            if initial_data:
                self._charge_locked(session_id, len(initial_data))
            bid = self._alloc_id_locked()
            rec = BlobRecord(
                blob_id=bid,
                session_id=session_id,
                handle=handle,
                data=bytearray(initial_data),
                digest=b"",
                pinned=True,
                pin_count=1,
            )
            self._index_locked(rec)
        return pb.common_pb2.BlobLocation(blob_id=bid, size=len(initial_data), digest=b"")

    def pin_blob(self, blob_id: int, *, session_id: int) -> bool:
        """Increment the refcounted pin on ``blob_id`` owned by ``session_id`` to prevent TTL eviction."""
        with self._lock:
            self._evict_expired_locked()
            rec = self._records.get(int(blob_id))
            if rec is None or rec.session_id != session_id:
                return False
            rec.pin_count += 1
            rec.pinned = True
            self._unpinned_lru.pop(rec.blob_id, None)
            rec.last_activity_monotonic = time.monotonic()
            return True

    def unpin_blob(self, first: int, second: int | None = None) -> bool:
        """Decrement the refcounted pin on a blob so TTL begins once its pin count reaches zero.

        Accepts either ``unpin_blob(blob_id)`` or the legacy ``unpin_blob(session_id, blob_id)``
        form.
        """
        if second is None:
            session_id: int | None = None
            blob_id = int(first)
        else:
            session_id = int(first)
            blob_id = int(second)
        with self._lock:
            rec = self._records.get(blob_id)
            if rec is None or (session_id is not None and rec.session_id != session_id):
                return False
            if rec.pin_count > 0:
                rec.pin_count -= 1
            if rec.pin_count == 0:
                rec.pinned = False
                self._touch_record_locked(rec)
            else:
                rec.last_activity_monotonic = time.monotonic()
            return True

    def append_blob(self, session_id: int, blob_id: int, chunk: bytes) -> int:
        """Append bytes to an existing append-only blob and return new total size."""
        with self._lock:
            self._evict_expired_locked()
            rec = self._records.get(blob_id)
            if rec is None or rec.session_id != session_id:
                raise BlobNotFoundError(f"blob_id={blob_id} not found for session {session_id}")
            if rec.size_override is not None:
                raise ValueError(
                    f"blob_id={blob_id} is backed by external storage and cannot be appended"
                )
            self._charge_locked(rec.session_id, len(chunk))
            rec.data.extend(chunk)
            rec.digest = b""  # invalidated until read/finalized
            self._touch_record_locked(rec)
            return len(rec.data)

    def write_at_blob(
        self,
        session_id: int,
        blob_id: int,
        offset: int,
        chunk: bytes,
        *,
        truncate: bool = False,
    ) -> int:
        """Write/overwrite bytes at ``offset`` in an append-only blob (for beam replace_from).

        When ``truncate=True``, any trailing bytes past ``offset + len(chunk)`` are removed
        and their quota charge is released so shortened beam hypotheses do not expose stale data.
        """
        offset = int(offset)
        if offset < 0:
            raise ValueError(f"write_at_blob offset must be >= 0, got {offset}")
        with self._lock:
            self._evict_expired_locked()
            rec = self._records.get(blob_id)
            if rec is None or rec.session_id != session_id:
                raise BlobNotFoundError(f"blob_id={blob_id} not found for session {session_id}")
            if rec.size_override is not None:
                raise ValueError(
                    f"blob_id={blob_id} is backed by external storage and cannot be modified"
                )
            end = offset + len(chunk)
            cur_len = len(rec.data)
            if end > cur_len:
                grow = end - cur_len
                self._charge_locked(rec.session_id, grow)
                rec.data.extend(b"\x00" * grow)
            rec.data[offset:end] = chunk
            if truncate and end < len(rec.data):
                shrink = len(rec.data) - end
                del rec.data[end:]
                self._release_charge_locked(rec.session_id, shrink)
            rec.digest = b""
            self._touch_record_locked(rec)
            return len(rec.data)

    def truncate_blob(self, session_id: int, blob_id: int, new_size: int) -> int:
        """Shrink an append-only blob's logical byte size to ``new_size``, releasing excess quota."""
        new_size = int(new_size)
        if new_size < 0:
            raise ValueError(f"truncate_blob new_size must be >= 0, got {new_size}")
        with self._lock:
            self._evict_expired_locked()
            rec = self._records.get(blob_id)
            if rec is None or rec.session_id != session_id:
                raise BlobNotFoundError(f"blob_id={blob_id} not found for session {session_id}")
            if rec.size_override is not None:
                raise ValueError(
                    f"blob_id={blob_id} is backed by external storage and cannot be truncated"
                )
            cur_len = len(rec.data)
            if new_size < cur_len:
                shrink = cur_len - new_size
                del rec.data[new_size:]
                self._release_charge_locked(rec.session_id, shrink)
                rec.digest = b""
            self._touch_record_locked(rec)
            return len(rec.data)

    def register_shm(
        self,
        session_id: int,
        shm_loc: ProtoMessage,
        *,
        handle: int | None = None,
        pre_reserved: int = 0,
    ) -> int:
        """Track a POSIX SHM allocation under session quota & cleanup lifecycle."""
        size = int(shm_loc.size)
        pre_reserved = int(pre_reserved)
        if pre_reserved < 0:
            raise ValueError(f"pre_reserved must be >= 0, got {pre_reserved}")
        with self._lock:
            self._evict_expired_locked()
            self._check_record_cap_locked()
            delta = size - pre_reserved
            if delta > 0:
                self._charge_locked(session_id, delta)
            elif delta < 0:
                self._release_charge_locked(session_id, -delta)
            bid = self._alloc_id_locked()
            rec = BlobRecord(
                blob_id=bid,
                session_id=session_id,
                handle=handle,
                shm_location=shm_loc,
                size_override=size,
            )
            self._index_locked(rec)
            return bid

    def put_shm_bytes(
        self,
        session_id: int,
        raw: bytes,
        *,
        handle: int | None = None,
        quota_error_label: str = "SHM payload",
    ) -> ProtoMessage:
        """Write raw bytes to POSIX SHM and register under session quota & cleanup lifecycle.

        Uses ``wire_codec.SHM_OUTPUT_PREFIX`` so engine output segments are distinguishable from
        client-supplied SHM inputs, atomically reserves quota before creating the SHM file so
        concurrent callers cannot over-allocate ``/dev/shm``, and releases both the reservation
        and any created SHM segment on failure.
        """
        nbytes = len(raw)
        with self._lock:
            self._evict_expired_locked()
            self._check_record_cap_locked()
            if self.host_quota_bytes > 0 and self._host_bytes + nbytes > self.host_quota_bytes:
                raise BlobQuotaExceededError(
                    f"{quota_error_label} size {nbytes} exceeds host blob quota"
                )
            if session_id != 0 and self.session_quota_bytes > 0:
                cur = self._session_bytes.get(session_id, 0)
                if cur + nbytes > self.session_quota_bytes:
                    raise BlobQuotaExceededError(
                        f"{quota_error_label} size {nbytes} exceeds session blob quota"
                    )
            self._charge_locked(session_id, nbytes)
        reserved = nbytes
        shm_loc: ProtoMessage | None = None
        try:
            shm_loc = wire_codec.write_shm_bytes(raw, prefix=wire_codec.SHM_OUTPUT_PREFIX)
            self.register_shm(session_id, shm_loc, handle=handle, pre_reserved=reserved)
            reserved = 0
        except BaseException:
            if reserved > 0:
                self.release_reservation(session_id, reserved)
            if shm_loc is not None:
                try:
                    wire_codec.unlink_shm(shm_loc)
                except Exception as exc:  # pragma: no cover - defensive cleanup
                    logger.warning("Failed to unlink SHM %s: %s", shm_loc.name, exc)
            raise
        return shm_loc

    def register_cuda_ipc(
        self,
        session_id: int,
        keepalive_tensor: object,
        size_bytes: int,
        *,
        handle: int | None = None,
        cuda_ipc_key: tuple[bytes, bytes, int, int] | None = None,
        pre_reserved: int = 0,
    ) -> int:
        """Pin a CUDA tensor for CUDA IPC under session quota until explicitly released."""
        size = int(size_bytes)
        pre_reserved = int(pre_reserved)
        if pre_reserved < 0:
            raise ValueError(f"pre_reserved must be >= 0, got {pre_reserved}")
        with self._lock:
            self._evict_expired_locked()
            self._check_record_cap_locked()
            delta = size - pre_reserved
            if delta > 0:
                self._charge_locked(session_id, delta)
            elif delta < 0:
                self._release_charge_locked(session_id, -delta)
            bid = self._alloc_id_locked()
            rec = BlobRecord(
                blob_id=bid,
                session_id=session_id,
                handle=handle,
                cuda_keepalive=keepalive_tensor,
                cuda_ipc_key=cuda_ipc_key,
                size_override=size,
                pinned=True,
                pin_count=1,
            )
            self._index_locked(rec)
            return bid

    def effective_session_quota_bytes(self) -> int:
        """Return the effective per-session blob quota enforced by this store (0 = unlimited)."""
        return resolve_effective_session_blob_quota(
            self.session_quota_bytes,
            self.host_quota_bytes,
        )

    def _max_shm_bytes(self) -> int | None:
        eff = self.effective_session_quota_bytes()
        return eff if eff > 0 else None

    def get_blob_meta(
        self, blob_id: int | str, *, session_id: int | None = None
    ) -> tuple[int, str]:
        """Return ``(size_bytes, digest_hex)`` after ownership & TTL checks without copying data."""
        try:
            bid = int(blob_id)
        except (TypeError, ValueError) as exc:
            raise BlobNotFoundError(f"blob_id={blob_id!r} not found") from exc
        with self._lock:
            self._evict_expired_locked()
            rec = self._records.get(bid)
            if rec is None:
                raise BlobNotFoundError(f"blob_id={bid} not found")
            if session_id is not None and rec.session_id != session_id:
                raise BlobNotFoundError(f"blob_id={bid} not found for session {session_id}")
            self._touch_record_locked(rec)
            digest_hex = rec.digest.hex() if rec.digest else ""
            return rec.size, digest_hex

    def _should_offload_fetch(
        self,
        blob_id: int,
        *,
        session_id: int,
        offset: int,
        length: int,
    ) -> bool:
        """Return True if a FetchBlob read should be offloaded from the asyncio event loop."""
        with self._lock:
            rec = self._records.get(blob_id)
            if rec is None or rec.session_id != session_id:
                return False
            if rec.shm_location is not None:
                return True
            if rec.cuda_keepalive is not None or rec.size_override is not None:
                return False
            total = len(rec.data)
            if offset < 0 or length < 0 or offset > total:
                return False
            read_len = (total - offset) if length == 0 else min(total - offset, length)
            return read_len > _FETCH_OFFLOAD_THRESHOLD_BYTES

    def get_bytes(self, blob_id: int, *, session_id: int | None = None) -> bytes:
        """Read full bytes of a blob (validating session ownership when session_id is given)."""
        shm_fd = -1
        shm_file_size = 0
        shm_offset = 0
        shm_size = 0
        with self._lock:
            self._evict_expired_locked()
            rec = self._records.get(blob_id)
            if rec is None:
                raise BlobNotFoundError(f"blob_id={blob_id} not found")
            if session_id is not None and rec.session_id != session_id:
                raise BlobNotFoundError(f"blob_id={blob_id} not found for session {session_id}")
            self._touch_record_locked(rec)
            if rec.shm_location is None:
                if rec.cuda_keepalive is not None or rec.size_override is not None:
                    raise ValueError(
                        f"blob_id={blob_id} is backed by CUDA IPC and cannot be read as host bytes"
                    )
                return bytes(rec.data)
            shm_offset = int(rec.shm_location.offset)
            shm_size = int(rec.shm_location.size)
            shm_fd, shm_file_size = _open_shm_readonly_fd(rec.shm_location)
        return _read_shm_fd_slice(
            shm_fd,
            shm_file_size,
            offset=shm_offset,
            size=shm_size,
            max_bytes=self._max_shm_bytes(),
        )

    def read_range(
        self,
        blob_id: int,
        *,
        session_id: int,
        offset: int = 0,
        length: int = 0,
    ) -> tuple[bytes, bytes]:
        """Read ``[offset, offset + length)`` (or to EOF if length == 0).

        Returns ``(slice_bytes, sha256_digest_of_slice)``.
        """
        offset = int(offset)
        length = int(length)
        if offset < 0 or length < 0:
            raise ValueError(
                f"read_range offset/length must be >= 0, got offset={offset}, length={length}"
            )
        shm_fd = -1
        shm_file_size = 0
        shm_read_offset = 0
        shm_read_size = 0
        chunk: bytes | None = None
        cached_digest: bytes = b""
        with self._lock:
            self._evict_expired_locked()
            rec = self._records.get(blob_id)
            if rec is None:
                raise BlobNotFoundError(f"blob_id={blob_id} not found")
            if rec.session_id != session_id:
                raise BlobNotFoundError(f"blob_id={blob_id} not found for session {session_id}")
            self._touch_record_locked(rec)
            if rec.shm_location is not None:
                base_offset = int(rec.shm_location.offset)
                total = int(rec.shm_location.size)
                if base_offset < 0 or total < 0:
                    raise ValueError("invalid shared memory slice bounds")
                if offset > total:
                    raise ValueError(f"offset {offset} exceeds blob size {total}")
                end = total if length == 0 else min(total, offset + length)
                shm_read_offset = base_offset + offset
                shm_read_size = end - offset
                shm_fd, shm_file_size = _open_shm_readonly_fd(rec.shm_location)
            elif rec.cuda_keepalive is not None or rec.size_override is not None:
                raise ValueError(
                    f"blob_id={blob_id} is backed by CUDA IPC and cannot be read as host bytes"
                )
            else:
                total = len(rec.data)
                if offset > total:
                    raise ValueError(f"offset {offset} exceeds blob size {total}")
                end = total if length == 0 else min(total, offset + length)
                chunk = bytes(memoryview(rec.data)[offset:end])
                if offset == 0 and end == total and rec.digest:
                    cached_digest = rec.digest
        if chunk is None:
            chunk = _read_shm_fd_slice(
                shm_fd,
                shm_file_size,
                offset=shm_read_offset,
                size=shm_read_size,
                max_bytes=self._max_shm_bytes(),
            )
        digest = cached_digest if cached_digest else hashlib.sha256(chunk).digest()
        return chunk, digest

    def open_fetch_reader(
        self,
        blob_id: int,
        *,
        session_id: int,
        offset: int = 0,
        length: int = 0,
    ) -> BlobFetchReader:
        """Open a bounded, pinned chunk reader for ``[offset, offset + length)``.

        For in-memory blobs, pins a reference to the backing ``bytearray`` without copying
        the full range. For SHM blobs, pins a validated read-only file descriptor so chunks
        can be streamed via ``os.pread`` outside ``self._lock`` even if the segment is
        concurrently released and unlinked.
        """
        offset = int(offset)
        length = int(length)
        if offset < 0 or length < 0:
            raise ValueError(
                f"open_fetch_reader offset/length must be >= 0, got offset={offset}, length={length}"
            )
        with self._lock:
            self._evict_expired_locked()
            rec = self._records.get(blob_id)
            if rec is None:
                raise BlobNotFoundError(f"blob_id={blob_id} not found")
            if rec.session_id != session_id:
                raise BlobNotFoundError(f"blob_id={blob_id} not found for session {session_id}")
            self._touch_record_locked(rec)
            if rec.shm_location is not None:
                base_offset = int(rec.shm_location.offset)
                total = int(rec.shm_location.size)
                if base_offset < 0 or total < 0:
                    raise ValueError("invalid shared memory slice bounds")
                if offset > total:
                    raise ValueError(f"offset {offset} exceeds blob size {total}")
                end = total if length == 0 else min(total, offset + length)
                read_len = end - offset
                max_shm_bytes = self._max_shm_bytes()
                if max_shm_bytes is not None and read_len > max_shm_bytes:
                    raise ValueError("shared memory slice exceeds max_bytes limit")
                shm_fd, shm_file_size = _open_shm_readonly_fd(rec.shm_location)
                reader = BlobFetchReader(
                    base_offset=offset,
                    total_len=read_len,
                    cached_digest=b"",
                    offload_chunks=True,
                    shm_fd=shm_fd,
                    shm_file_size=shm_file_size,
                    shm_offset=base_offset + offset,
                    max_shm_bytes=max_shm_bytes,
                    on_close=lambda r=rec: self._on_fetch_reader_closed(r),
                )
                rec.active_readers += 1
                try:
                    reader.validate_shm_bounds()
                except BaseException:
                    reader.close()
                    raise
                return reader
            if rec.cuda_keepalive is not None or rec.size_override is not None:
                raise ValueError(
                    f"blob_id={blob_id} is backed by CUDA IPC and cannot be read as host bytes"
                )
            total = len(rec.data)
            if offset > total:
                raise ValueError(f"offset {offset} exceeds blob size {total}")
            end = total if length == 0 else min(total, offset + length)
            read_len = end - offset
            cached_digest = rec.digest if (offset == 0 and end == total and rec.digest) else b""
            # For pinned append-only blobs, synchronize chunk slices under self._lock so
            # concurrent append_blob / write_at_blob / truncate_blob cannot collide with a
            # memoryview slice.
            rec.active_readers += 1
            return BlobFetchReader(
                base_offset=offset,
                total_len=read_len,
                cached_digest=cached_digest,
                offload_chunks=read_len > _FETCH_OFFLOAD_THRESHOLD_BYTES,
                data_ref=rec.data,
                data_start=offset,
                data_lock=self._lock if rec.is_pinned else None,
                on_close=lambda r=rec: self._on_fetch_reader_closed(r),
            )

    def release_blob_ids(self, session_id: int, blob_ids: Sequence[int]) -> int:
        """Idempotently release specific blob_ids belonging to ``session_id``."""
        released = 0
        with self._lock:
            for bid in blob_ids:
                rec = self._records.get(bid)
                if rec is None:
                    continue
                if rec.session_id != session_id:
                    continue
                if self._drop_record_locked(bid):
                    released += 1
        return released

    def release_shm_names(self, session_id: int, shm_names: Sequence[str]) -> int:
        """Idempotently release SHM records owned by ``session_id`` matching ``shm_names``."""
        targets = {name for name in shm_names if name}
        if not targets:
            return 0
        released = 0
        with self._lock:
            bids = list(self._by_session.get(session_id, ()))
            for bid in bids:
                rec = self._records.get(bid)
                if rec is None or rec.shm_location is None:
                    continue
                if rec.shm_location.name in targets:
                    if self._drop_record_locked(bid):
                        released += 1
        return released

    def release_cuda_ipc_keys(
        self,
        session_id: int,
        keys: Sequence[tuple[bytes, bytes, int, int]],
    ) -> int:
        """Idempotently release CUDA IPC records owned by ``session_id`` matching ``keys``."""
        targets = set(keys)
        if not targets:
            return 0
        released = 0
        with self._lock:
            bids = list(self._by_session.get(session_id, ()))
            for bid in bids:
                rec = self._records.get(bid)
                if rec is None or rec.cuda_ipc_key is None:
                    continue
                if rec.cuda_ipc_key in targets:
                    if self._drop_record_locked(bid):
                        released += 1
        return released

    def _release_blob_id_any_session(self, blob_id: int) -> bool:
        """Idempotently release ``blob_id`` regardless of session (for undelivered UploadBlob rollback)."""
        with self._lock:
            return self._drop_record_locked(int(blob_id))

    def release_handles(self, session_id: int, handles: Sequence[int]) -> int:
        """Idempotently release all blobs/SHM/CUDA_IPC tracked under ``(session_id, handle)``."""
        released = 0
        with self._lock:
            for h in handles:
                bids = list(self._by_session_handle.get((session_id, h), ()))
                for bid in bids:
                    if self._drop_record_locked(bid):
                        released += 1
        return released

    def release_session_inputs(self, session_id: int) -> int:
        """Release all input-tagged records (``is_input=True``) owned by ``session_id``."""
        released = 0
        with self._lock:
            bids = list(self._by_session.get(session_id, ()))
            for bid in bids:
                rec = self._records.get(bid)
                if rec is None or not rec.is_input:
                    continue
                if self._drop_record_locked(bid):
                    released += 1
        return released

    def release_session(self, session_id: int, *, mark_closed: bool = True) -> int:
        """Release all blobs, SHM segments, and pinned CUDA IPC tensors owned by a session."""
        released = 0
        with self._lock:
            self._session_epochs[session_id] = self._session_epochs.get(session_id, 0) + 1
            if mark_closed:
                self._closed_sessions[session_id] = None
            bids = list(self._by_session.get(session_id, ()))
            for bid in bids:
                if self._drop_record_locked(bid):
                    released += 1
            self._prune_closed_session_tracking_locked()
        return released

    def release_all(self) -> int:
        """Release every object in the store (used on server shutdown)."""
        released = 0
        with self._lock:
            self._global_epoch += 1
            for sid in list(self._session_epochs):
                self._session_epochs[sid] = self._session_epochs.get(sid, 0) + 1
            for sid in list(self._by_session):
                self._session_epochs[sid] = self._session_epochs.get(sid, 0) + 1
                self._closed_sessions[sid] = None
            for bid in list(self._records):
                if self._drop_record_locked(bid):
                    released += 1
            self._prune_closed_session_tracking_locked()
        return released

    def encode_raw_tensor_ref(
        self,
        *,
        dtype: int,
        shape: Sequence[int],
        raw: bytes,
        session_id: int,
        handle: int | None,
        inline_threshold_bytes: int,
        allowed_deliveries: Iterable[int],
    ) -> ProtoMessage:
        """Encode raw tensor bytes into ``common_pb2.TensorRef`` under allowed deliveries.

        When ``allowed_deliveries`` is an ordered sequence, deliveries are tried strictly in
        caller preference order (with ``TENSOR_DELIVERY_INLINE`` used only when
        ``len(raw) <= inline_threshold_bytes``). When it is an unordered set, the canonical
        order INLINE -> SHM -> BLOB_FETCH is used.
        """
        nbytes = len(raw)
        if isinstance(allowed_deliveries, Sequence):
            ordered_deliveries = tuple(int(d) for d in allowed_deliveries)
        else:
            allowed_set = {int(d) for d in allowed_deliveries}
            ordered_deliveries = tuple(
                d
                for d in (
                    pb.common_pb2.TENSOR_DELIVERY_INLINE,
                    pb.common_pb2.TENSOR_DELIVERY_SHM,
                    pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                )
                if d in allowed_set
            )

        for delivery in ordered_deliveries:
            if (
                delivery == pb.common_pb2.TENSOR_DELIVERY_INLINE
                and nbytes <= inline_threshold_bytes
            ):
                return pb.common_pb2.TensorRef(dtype=dtype, shape=shape, inline_bytes=raw)
            if delivery == pb.common_pb2.TENSOR_DELIVERY_SHM:
                loc = self.put_shm_bytes(
                    session_id,
                    raw,
                    handle=handle,
                    quota_error_label="SHM tensor",
                )
                return pb.common_pb2.TensorRef(dtype=dtype, shape=shape, shm=loc)
            if delivery == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH:
                loc = self.put_blob(session_id, raw, handle=handle, compute_digest=True)
                return pb.common_pb2.TensorRef(dtype=dtype, shape=shape, blob=loc)

        raise TensorDeliveryError(
            f"Cannot deliver tensor ({nbytes} B) under negotiated deliveries "
            f"{list(ordered_deliveries)} with max_inline_bytes={inline_threshold_bytes}"
        )

    def _try_make_cuda_ipc_ref(
        self,
        tensor: object,
        *,
        session_id: int,
        handle: int | None,
    ) -> ProtoMessage | None:
        # Reserve quota at the 2 MiB-aligned IPC allocation size BEFORE allocating the dedicated
        # cudaMalloc export buffer so over-quota exports fail before touching GPU memory.
        tensor_nbytes = _cuda_tensor_nbytes(tensor)
        reserved = 0
        if tensor_nbytes is not None:
            charge_est = wire_codec.round_up_cuda_ipc_alloc_bytes(tensor_nbytes)
            with self._lock:
                self._evict_expired_locked()
                self._check_record_cap_locked()
                if charge_est > 0:
                    self._charge_locked(session_id, charge_est)
            reserved = charge_est

        keepalive: object | None = None
        try:
            ipc = wire_codec.make_cuda_ipc_ref(tensor)
            if ipc is None:
                if reserved > 0:
                    self.release_reservation(session_id, reserved)
                    reserved = 0
                return None
            ref, keepalive = ipc
            ipc_key = (
                bytes(ref.cuda_ipc.mem_handle),
                bytes(ref.cuda_ipc.event_handle),
                int(ref.cuda_ipc.offset),
                int(ref.cuda_ipc.size),
            )
            charge_bytes = wire_codec.round_up_cuda_ipc_alloc_bytes(int(ref.cuda_ipc.size))
            self.register_cuda_ipc(
                session_id,
                keepalive,
                charge_bytes,
                handle=handle,
                cuda_ipc_key=ipc_key,
                pre_reserved=reserved,
            )
            reserved = 0
            return ref
        except BlobQuotaExceededError:
            if keepalive is not None:
                _close_cuda_ipc_keepalive(keepalive)
            if reserved > 0:
                self.release_reservation(session_id, reserved)
                reserved = 0
            raise
        except BaseException:
            if keepalive is not None:
                _close_cuda_ipc_keepalive(keepalive)
            if reserved > 0:
                self.release_reservation(session_id, reserved)
            raise

    def encode_tensor_ref(
        self,
        tensor: object,
        *,
        session_id: int,
        handle: int | None,
        preferred_deliveries: Sequence[int],
        max_inline_bytes: int,
    ) -> ProtoMessage:
        """Serialize a tensor into ``common_pb2.TensorRef`` following delivery preference order.

        For ``TENSOR_DELIVERY_CUDA_IPC``, each non-empty exported CUDA tensor allocates a
        dedicated 2 MiB-aligned ``cudaMalloc`` buffer (via
        ``wire_codec.round_up_cuda_ipc_alloc_bytes``) so consumers cannot map neighboring
        allocations, and reserves/charges both session and host blob quotas in 2 MiB units
        (e.g., a 512 KiB tensor holds 2 MiB of GPU memory and blob quota until released).
        If a subsequent delivery mechanism is listed in ``preferred_deliveries``, a rounded
        CUDA IPC quota rejection falls back to the next negotiated delivery; otherwise
        ``BlobQuotaExceededError`` is raised.
        """
        # Prefer CUDA_IPC directly when tensor is on CUDA and negotiated first (avoids D2H copy).
        # If the session negotiated other deliveries after CUDA_IPC, allow falling back on
        # rounded-size CUDA IPC quota rejection; if no subsequent delivery can carry the tensor,
        # re-raise BlobQuotaExceededError so the session reports OVERLOADED.
        cuda_ipc_tried = False
        cuda_ipc_quota_exc: BlobQuotaExceededError | None = None
        for idx, delivery in enumerate(preferred_deliveries):
            if delivery == pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC:
                cuda_ipc_tried = True
                has_fallback = any(
                    d
                    in (
                        pb.common_pb2.TENSOR_DELIVERY_INLINE,
                        pb.common_pb2.TENSOR_DELIVERY_SHM,
                        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                    )
                    for d in preferred_deliveries[idx + 1 :]
                )
                try:
                    ref = self._try_make_cuda_ipc_ref(
                        tensor,
                        session_id=session_id,
                        handle=handle,
                    )
                except BlobQuotaExceededError as exc:
                    if not has_fallback:
                        raise
                    cuda_ipc_quota_exc = exc
                    break
                if ref is not None:
                    return ref
                break
            if delivery in (
                pb.common_pb2.TENSOR_DELIVERY_INLINE,
                pb.common_pb2.TENSOR_DELIVERY_SHM,
                pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
            ):
                break

        dt, shape, raw = wire_codec.tensor_to_raw_bytes(tensor)
        nbytes = len(raw)

        for idx, delivery in enumerate(preferred_deliveries):
            if delivery == pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC and not cuda_ipc_tried:
                cuda_ipc_tried = True
                has_fallback = any(
                    (d == pb.common_pb2.TENSOR_DELIVERY_INLINE and nbytes <= max_inline_bytes)
                    or d
                    in (
                        pb.common_pb2.TENSOR_DELIVERY_SHM,
                        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                    )
                    for d in preferred_deliveries[idx + 1 :]
                )
                try:
                    ref = self._try_make_cuda_ipc_ref(
                        tensor,
                        session_id=session_id,
                        handle=handle,
                    )
                except BlobQuotaExceededError as exc:
                    if not has_fallback:
                        raise
                    cuda_ipc_quota_exc = exc
                    continue
                if ref is not None:
                    return ref
            if delivery == pb.common_pb2.TENSOR_DELIVERY_INLINE and nbytes <= max_inline_bytes:
                return pb.common_pb2.TensorRef(dtype=dt, shape=shape, inline_bytes=raw)
            if delivery == pb.common_pb2.TENSOR_DELIVERY_SHM:
                loc = self.put_shm_bytes(
                    session_id,
                    raw,
                    handle=handle,
                    quota_error_label="SHM tensor",
                )
                return pb.common_pb2.TensorRef(dtype=dt, shape=shape, shm=loc)
            if delivery == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH:
                loc = self.put_blob(session_id, raw, handle=handle, compute_digest=True)
                return pb.common_pb2.TensorRef(dtype=dt, shape=shape, blob=loc)

        if cuda_ipc_quota_exc is not None:
            raise cuda_ipc_quota_exc
        raise TensorDeliveryError(
            f"Cannot deliver tensor ({nbytes} B) under negotiated deliveries "
            f"{list(preferred_deliveries)} with max_inline_bytes={max_inline_bytes}"
        )

    def resolve_tensor_ref_bytes(
        self,
        ref: ProtoMessage,
        *,
        session_id: int,
        allow_shm: bool | None = None,
        allow_cuda_ipc: bool | None = None,
    ) -> tuple[int, list[int], bytes]:
        """Resolve a ``common_pb2.TensorRef`` to ``(dtype, shape, raw_bytes)``."""
        loc = ref.WhichOneof("location")
        shape = [int(d) for d in ref.shape]
        eff_shm = self.enable_shm if allow_shm is None else bool(allow_shm)
        eff_ipc = self.enable_cuda_ipc if allow_cuda_ipc is None else bool(allow_cuda_ipc)
        if loc == "inline_bytes":
            return int(ref.dtype), shape, bytes(ref.inline_bytes)
        if loc == "shm":
            if not eff_shm:
                raise PermissionError("TensorRef.shm is not enabled/negotiated for this session")
            raw = wire_codec.read_shm_bytes(ref.shm, unlink=False, max_bytes=self._max_shm_bytes())
            return int(ref.dtype), shape, raw
        if loc == "blob":
            raw = self.get_bytes(int(ref.blob.blob_id), session_id=session_id)
            if ref.blob.digest:
                actual = hashlib.sha256(raw).digest()
                if actual != bytes(ref.blob.digest):
                    raise ValueError(f"blob_id={ref.blob.blob_id} digest mismatch")
            return int(ref.dtype), shape, raw
        if loc == "cuda_ipc":
            if not eff_ipc:
                raise PermissionError(
                    "TensorRef.cuda_ipc is not enabled/negotiated for this session"
                )
            t = _open_cuda_ipc_ref(
                ref,
                max_bytes=self._max_shm_bytes(),
                target_device=self.cuda_device_index,
            )
            return wire_codec.tensor_to_raw_bytes(t)
        raise ValueError("TensorRef has no location set")


class _AbortableServicerContext(Protocol):
    """Minimal servicer context surface used by BlobServiceServicer handlers."""

    async def abort(self, code: grpc.StatusCode, details: str = "") -> object: ...


def _is_context_cancelled(context: object) -> bool:
    """Return True if ``context`` reports RPC cancellation (works on grpc.aio and native contexts)."""
    cancelled_fn = getattr(context, "cancelled", None)
    if callable(cancelled_fn):
        try:
            return bool(cancelled_fn())
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("context.cancelled() check failed: %s", exc)
            return False
    return False


def _register_upload_cancel_rollback(
    context: object,
    store: BlobStore,
    session_id: int,
    blob_id: int,
) -> None:
    """Register a post-commit done callback on ``context`` to release undelivered uploads if cancelled.

    Compatible with ``grpc.aio.ServicerContext.add_done_callback`` as well as custom / native
    contexts that optionally expose ``add_done_callback``.
    """
    add_cb = getattr(context, "add_done_callback", None)
    if not callable(add_cb):
        return

    def _on_done(ctx: object = context) -> None:
        if _is_context_cancelled(ctx) or _is_context_cancelled(context):
            store.release_blob_ids(session_id, (blob_id,))

    try:
        add_cb(_on_done)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("add_done_callback registration skipped for blob %d: %s", blob_id, exc)


class BlobServiceServicer(grpc_stubs.BlobServiceServicer):
    """gRPC BlobService implementation (CTL-11 FetchBlob, CTL-12 UploadBlob, CTL-13 ReleaseBlobs)."""

    def __init__(
        self,
        store: BlobStore,
        *,
        is_session_active: Callable[[int], bool] | None = None,
        upload_idle_timeout_s: float = DEFAULT_UPLOAD_IDLE_TIMEOUT_S,
    ) -> None:
        self._store = store
        self._is_session_active = is_session_active
        self._upload_idle_timeout_s = max(0.0, float(upload_idle_timeout_s))

    @property
    def store(self) -> BlobStore:
        return self._store

    async def FetchBlob(
        self,
        request: ProtoMessage,
        context: _AbortableServicerContext,
    ) -> AsyncIterator[ProtoMessage]:
        session_id = int(request.session_id)
        if session_id == 0:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "FetchBlob requires a non-zero session_id",
            )
            return
        blob_id = int(request.blob_id)
        offset = int(request.offset)
        length = int(request.length)
        try:
            if self._store._should_offload_fetch(
                blob_id,
                session_id=session_id,
                offset=offset,
                length=length,
            ):
                open_lock = threading.Lock()
                open_cancelled = False
                opened_holder: list[BlobFetchReader] = []

                def _open_with_cancel_cleanup() -> BlobFetchReader:
                    opened = self._store.open_fetch_reader(
                        blob_id,
                        session_id=session_id,
                        offset=offset,
                        length=length,
                    )
                    with open_lock:
                        if open_cancelled:
                            close_now = True
                        else:
                            opened_holder.append(opened)
                            close_now = False
                    if close_now:
                        opened.close()
                    return opened

                try:
                    reader = await asyncio.to_thread(_open_with_cancel_cleanup)
                except BaseException:
                    with open_lock:
                        open_cancelled = True
                        to_close = opened_holder.pop() if opened_holder else None
                    if to_close is not None:
                        to_close.close()
                    raise
            else:
                reader = self._store.open_fetch_reader(
                    blob_id,
                    session_id=session_id,
                    offset=offset,
                    length=length,
                )
        except BlobNotFoundError as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
            return
        except ValueError as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
            return
        except PermissionError as exc:
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))
            return

        chunk_size = self._store.chunk_bytes
        try:
            if reader.total_len == 0:
                yield pb.control_pb2.BlobChunk(
                    data=b"",
                    offset=reader.base_offset,
                    eof=True,
                    digest=reader.finalize_digest(),
                )
                return

            while reader.remaining > 0:
                try:
                    if reader.offload_chunks:
                        chunk_data, chunk_offset, is_last, digest = await asyncio.to_thread(
                            reader.read_chunk, chunk_size
                        )
                    else:
                        chunk_data, chunk_offset, is_last, digest = reader.read_chunk(chunk_size)
                except ValueError as exc:
                    await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
                    return
                except PermissionError as exc:
                    await context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))
                    return
                yield pb.control_pb2.BlobChunk(
                    data=chunk_data,
                    offset=chunk_offset,
                    eof=is_last,
                    digest=digest if is_last else b"",
                )
        finally:
            reader.close()

    async def UploadBlob(
        self,
        request_iterator: AsyncIterator[ProtoMessage],
        context: _AbortableServicerContext,
    ) -> ProtoMessage:
        header = None
        buf = bytearray()
        session_id = 0
        expected_total = 0
        expected_digest = b""
        reserved = 0
        upload_epoch: tuple[int, int] | None = None
        max_blob_bytes = self._store.effective_session_quota_bytes()

        try:
            while True:
                try:
                    has_msg, msg = await _anext_with_timeout(
                        request_iterator, self._upload_idle_timeout_s
                    )
                except TimeoutError:
                    await context.abort(
                        grpc.StatusCode.DEADLINE_EXCEEDED,
                        "UploadBlob stream timed out waiting for next message",
                    )
                    return pb.control_pb2.UploadBlobResponse()
                if not has_msg or msg is None:
                    break
                kind = msg.WhichOneof("payload")
                if header is None:
                    if kind != "header":
                        await context.abort(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            "first UploadBlobRequest message must be header",
                        )
                        return pb.control_pb2.UploadBlobResponse()
                    header = msg.header
                    session_id = int(header.session_id)
                    if session_id == 0:
                        await context.abort(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            "UploadBlob requires a non-zero session_id",
                        )
                        return pb.control_pb2.UploadBlobResponse()
                    if self._is_session_active is not None and not self._is_session_active(
                        session_id
                    ):
                        await context.abort(
                            grpc.StatusCode.FAILED_PRECONDITION,
                            f"UploadBlob session {session_id} is not active",
                        )
                        return pb.control_pb2.UploadBlobResponse()
                    expected_total = int(header.total_size)
                    if expected_total < 0:
                        await context.abort(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            "UploadBlobHeader.total_size must be >= 0",
                        )
                        return pb.control_pb2.UploadBlobResponse()
                    expected_digest = bytes(header.digest)
                    if expected_digest and len(expected_digest) != 32:
                        await context.abort(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            f"UploadBlobHeader.digest must be 32 bytes (SHA-256), got {len(expected_digest)}",
                        )
                        return pb.control_pb2.UploadBlobResponse()
                    if (
                        expected_total > 0
                        and max_blob_bytes > 0
                        and expected_total > max_blob_bytes
                    ):
                        await context.abort(
                            grpc.StatusCode.RESOURCE_EXHAUSTED,
                            f"UploadBlob total_size={expected_total} exceeds session/host blob quota",
                        )
                        return pb.control_pb2.UploadBlobResponse()
                    try:
                        upload_epoch = self._store.begin_upload_reservation(
                            session_id, expected_total
                        )
                    except BlobQuotaExceededError:
                        await context.abort(
                            grpc.StatusCode.RESOURCE_EXHAUSTED,
                            f"UploadBlob total_size={expected_total} exceeds session/host blob quota",
                        )
                        return pb.control_pb2.UploadBlobResponse()
                    reserved += expected_total
                else:
                    if kind != "chunk":
                        await context.abort(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            "subsequent UploadBlobRequest messages must be chunk",
                        )
                        return pb.control_pb2.UploadBlobResponse()
                    chunk = msg.chunk
                    new_len = len(buf) + len(chunk)
                    if expected_total > 0 and new_len > expected_total:
                        await context.abort(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            f"uploaded bytes ({new_len}) exceed declared total_size ({expected_total})",
                        )
                        return pb.control_pb2.UploadBlobResponse()
                    if max_blob_bytes > 0 and new_len > max_blob_bytes:
                        await context.abort(
                            grpc.StatusCode.RESOURCE_EXHAUSTED,
                            "UploadBlob exceeded session/host blob quota",
                        )
                        return pb.control_pb2.UploadBlobResponse()
                    if self._is_session_active is not None and not self._is_session_active(
                        session_id
                    ):
                        await context.abort(
                            grpc.StatusCode.FAILED_PRECONDITION,
                            f"UploadBlob session {session_id} closed during upload",
                        )
                        return pb.control_pb2.UploadBlobResponse()
                    if new_len > reserved:
                        delta = new_len - reserved
                        try:
                            self._store.extend_upload_reservation(
                                session_id, delta, upload_epoch=upload_epoch
                            )
                        except BlobSessionClosedError as exc:
                            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
                            return pb.control_pb2.UploadBlobResponse()
                        except BlobQuotaExceededError:
                            await context.abort(
                                grpc.StatusCode.RESOURCE_EXHAUSTED,
                                "UploadBlob exceeded session/host blob quota",
                            )
                            return pb.control_pb2.UploadBlobResponse()
                        reserved += delta
                    buf.extend(chunk)

            if _is_context_cancelled(context):
                await context.abort(
                    grpc.StatusCode.CANCELLED,
                    "UploadBlob stream was cancelled before commit",
                )
                return pb.control_pb2.UploadBlobResponse()

            if header is None:
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "UploadBlob stream ended without header",
                )
                return pb.control_pb2.UploadBlobResponse()

            if expected_total > 0 and len(buf) != expected_total:
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"uploaded byte count {len(buf)} != declared total_size {expected_total}",
                )
                return pb.control_pb2.UploadBlobResponse()

            if len(buf) > _FETCH_OFFLOAD_THRESHOLD_BYTES:
                actual_digest = await asyncio.to_thread(
                    lambda b=buf: hashlib.sha256(memoryview(b)).digest()
                )
            else:
                actual_digest = hashlib.sha256(memoryview(buf)).digest()
            if expected_digest and actual_digest != expected_digest:
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "UploadBlob SHA-256 digest mismatch",
                )
                return pb.control_pb2.UploadBlobResponse()

            if self._is_session_active is not None and not self._is_session_active(session_id):
                await context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    f"UploadBlob session {session_id} closed before commit",
                )
                return pb.control_pb2.UploadBlobResponse()

            if _is_context_cancelled(context):
                await context.abort(
                    grpc.StatusCode.CANCELLED,
                    "UploadBlob stream was cancelled before commit",
                )
                return pb.control_pb2.UploadBlobResponse()

            try:
                loc = self._store.put_blob(
                    session_id,
                    buf,
                    handle=None,
                    compute_digest=False,
                    digest=actual_digest,
                    is_input=True,
                    pre_reserved=reserved,
                    upload_epoch=upload_epoch,
                )
                reserved = 0
            except BlobSessionClosedError as exc:
                reserved = 0  # put_blob already released pre_reserved under self._lock
                await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
                return pb.control_pb2.UploadBlobResponse()
            except BlobQuotaExceededError as exc:
                await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
                return pb.control_pb2.UploadBlobResponse()

            if _is_context_cancelled(context):
                self._store.release_blob_ids(session_id, (int(loc.blob_id),))
                await context.abort(
                    grpc.StatusCode.CANCELLED,
                    "UploadBlob stream was cancelled before reply",
                )
                return pb.control_pb2.UploadBlobResponse()

            _register_upload_cancel_rollback(context, self._store, session_id, int(loc.blob_id))
            return pb.control_pb2.UploadBlobResponse(blob=loc)
        finally:
            if reserved > 0 and session_id != 0:
                self._store.release_reservation(session_id, reserved)

    async def ReleaseBlobs(
        self,
        request: ProtoMessage,
        context: _AbortableServicerContext,
    ) -> ProtoMessage:
        session_id = int(request.session_id)
        if session_id == 0:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "ReleaseBlobs requires a non-zero session_id",
            )
            return pb.control_pb2.ReleaseBlobsResponse()
        released = 0
        if request.blob_ids:
            released += self._store.release_blob_ids(session_id, list(request.blob_ids))
        if request.handles:
            released += self._store.release_handles(session_id, list(request.handles))
        return pb.control_pb2.ReleaseBlobsResponse(released_count=released)


__all__ = [
    "BlobError",
    "BlobFetchReader",
    "BlobNotFoundError",
    "BlobQuotaExceededError",
    "BlobRecord",
    "BlobServiceServicer",
    "BlobSessionClosedError",
    "BlobStore",
    "DEFAULT_BLOB_TTL_MS",
    "DEFAULT_CHUNK_BYTES",
    "DEFAULT_HOST_BLOB_QUOTA_BYTES",
    "DEFAULT_MAX_BLOB_RECORDS",
    "DEFAULT_SESSION_BLOB_QUOTA_BYTES",
    "DEFAULT_UPLOAD_IDLE_TIMEOUT_S",
    "TensorDeliveryError",
]
