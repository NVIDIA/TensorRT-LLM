# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Session-owned blob/SHM/CUDA_IPC store and BlobService gRPC servicer (CTL-11..CTL-13)."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import logging
import secrets
import threading
import time
from collections.abc import AsyncIterator, Iterable, Sequence

import grpc
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.contracts.engine.v1.wire_codec import _open_shm_readonly_fd, _read_shm_fd_slice

logger = logging.getLogger(__name__)

DEFAULT_SESSION_BLOB_QUOTA_BYTES = 256 * 1024 * 1024  # 256 MiB
DEFAULT_HOST_BLOB_QUOTA_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
DEFAULT_BLOB_TTL_MS = 300_000  # 5 minutes
DEFAULT_CHUNK_BYTES = 1 * 1024 * 1024  # 1 MiB
_FETCH_OFFLOAD_THRESHOLD_BYTES = 64 * 1024  # 64 KiB


def _close_cuda_ipc_keepalive(keepalive: object) -> None:
    closer = getattr(wire_codec, "close_cuda_ipc_keepalive", None)
    if callable(closer):
        closer(keepalive)


def _open_cuda_ipc_ref(ref: ProtoMessage, *, max_bytes: int) -> object:
    try:
        return wire_codec.open_cuda_ipc_ref(ref, max_bytes=max_bytes)
    except TypeError:
        return wire_codec.open_cuda_ipc_ref(ref)


class BlobQuotaExceededError(RuntimeError):
    """Raised when storing or growing a blob exceeds session or host quota."""


class BlobNotFoundError(KeyError):
    """Raised when a blob_id does not exist or is not owned by the caller session."""


class TensorDeliveryError(ValueError):
    """Raised when no negotiated tensor delivery method can carry a tensor payload."""


@dataclasses.dataclass
class BlobRecord:
    """One blob or SHM/CUDA_IPC allocation owned by a session."""

    blob_id: int
    session_id: int
    handle: int | None = None
    data: bytearray = dataclasses.field(default_factory=bytearray)
    digest: bytes = b""
    created_monotonic: float = dataclasses.field(default_factory=time.monotonic)
    last_activity_monotonic: float = dataclasses.field(init=False)
    shm_location: ProtoMessage | None = None
    cuda_keepalive: object | None = None
    size_override: int | None = None
    is_input: bool = False
    pinned: bool = False

    def __post_init__(self) -> None:
        self.last_activity_monotonic = self.created_monotonic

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
    ) -> None:
        self.session_quota_bytes = int(session_quota_bytes)
        self.host_quota_bytes = int(host_quota_bytes)
        self.blob_ttl_ms = int(blob_ttl_ms)
        self.chunk_bytes = max(1, int(chunk_bytes))
        self.enable_shm = bool(enable_shm)
        self.enable_cuda_ipc = bool(enable_cuda_ipc)

        self._lock = threading.RLock()
        self._records: dict[int, BlobRecord] = {}
        self._session_bytes: dict[int, int] = {}
        self._host_bytes: int = 0
        # Index: (session_id, handle) -> set[blob_id]
        self._by_session_handle: dict[tuple[int, int], set[int]] = {}
        # Index: session_id -> set[blob_id]
        self._by_session: dict[int, set[int]] = {}

    @property
    def host_used_bytes(self) -> int:
        with self._lock:
            return self._host_bytes

    def session_used_bytes(self, session_id: int) -> int:
        with self._lock:
            return self._session_bytes.get(session_id, 0)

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

    def _index_locked(self, rec: BlobRecord) -> None:
        self._records[rec.blob_id] = rec
        self._by_session.setdefault(rec.session_id, set()).add(rec.blob_id)
        if rec.handle is not None:
            self._by_session_handle.setdefault((rec.session_id, rec.handle), set()).add(rec.blob_id)

    def _drop_record_locked(self, blob_id: int) -> bool:
        rec = self._records.pop(blob_id, None)
        if rec is None:
            return False
        self._release_charge_locked(rec.session_id, rec.size)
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
        if rec.shm_location is not None:
            try:
                wire_codec.unlink_shm(rec.shm_location)
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.warning("Failed to unlink SHM %s: %s", rec.shm_location.name, exc)
        if rec.cuda_keepalive is not None:
            _close_cuda_ipc_keepalive(rec.cuda_keepalive)
            rec.cuda_keepalive = None
        return True

    def _evict_expired_locked(self) -> int:
        if self.blob_ttl_ms <= 0:
            return 0
        cutoff = time.monotonic() - (self.blob_ttl_ms / 1000.0)
        expired = [
            bid
            for bid, rec in self._records.items()
            if not rec.pinned and rec.last_activity_monotonic < cutoff
        ]
        for bid in expired:
            self._drop_record_locked(bid)
        return len(expired)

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
    ) -> ProtoMessage:
        """Store raw bytes in the repository and return a ``common_pb2.BlobLocation``."""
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
            )
            self._index_locked(rec)
        return pb.common_pb2.BlobLocation(blob_id=bid, size=len(initial_data), digest=b"")

    def unpin_blob(self, session_id: int, blob_id: int) -> bool:
        """Unpin a streaming append blob once the request terminates so TTL begins."""
        with self._lock:
            rec = self._records.get(blob_id)
            if rec is None or rec.session_id != session_id:
                return False
            if rec.pinned:
                rec.pinned = False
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
            rec.last_activity_monotonic = time.monotonic()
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
            rec.last_activity_monotonic = time.monotonic()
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
            rec.last_activity_monotonic = time.monotonic()
            return len(rec.data)

    def register_shm(
        self,
        session_id: int,
        shm_loc: ProtoMessage,
        *,
        handle: int | None = None,
    ) -> int:
        """Track a POSIX SHM allocation under session quota & cleanup lifecycle."""
        size = int(shm_loc.size)
        with self._lock:
            self._evict_expired_locked()
            self._charge_locked(session_id, size)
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

        Checks quota before creating the SHM file and unlinks on registration failure so no
        orphaned segments are leaked.
        """
        nbytes = len(raw)
        if not self.check_quota(session_id, nbytes):
            raise BlobQuotaExceededError(
                f"{quota_error_label} size {nbytes} exceeds session blob quota"
            )
        shm_loc = wire_codec.write_shm_bytes(raw)
        try:
            self.register_shm(session_id, shm_loc, handle=handle)
        except BaseException:
            wire_codec.unlink_shm(shm_loc)
            raise
        return shm_loc

    def register_cuda_ipc(
        self,
        session_id: int,
        keepalive_tensor: object,
        size_bytes: int,
        *,
        handle: int | None = None,
    ) -> int:
        """Pin a CUDA tensor for CUDA IPC under session quota until released."""
        size = int(size_bytes)
        with self._lock:
            self._evict_expired_locked()
            self._charge_locked(session_id, size)
            bid = self._alloc_id_locked()
            rec = BlobRecord(
                blob_id=bid,
                session_id=session_id,
                handle=handle,
                cuda_keepalive=keepalive_tensor,
                size_override=size,
            )
            self._index_locked(rec)
            return bid

    def _max_shm_bytes(self) -> int:
        return (
            self.session_quota_bytes
            if self.session_quota_bytes > 0
            else DEFAULT_SESSION_BLOB_QUOTA_BYTES
        )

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
            rec.last_activity_monotonic = time.monotonic()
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

    def release_session(self, session_id: int) -> int:
        """Release all blobs, SHM segments, and pinned CUDA IPC tensors owned by a session."""
        released = 0
        with self._lock:
            bids = list(self._by_session.get(session_id, ()))
            for bid in bids:
                if self._drop_record_locked(bid):
                    released += 1
        return released

    def release_all(self) -> int:
        """Release every object in the store (used on server shutdown)."""
        released = 0
        with self._lock:
            for bid in list(self._records):
                if self._drop_record_locked(bid):
                    released += 1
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

        Inline is preferred when allowed and ``len(raw) <= inline_threshold_bytes``. Otherwise,
        when ``allowed_deliveries`` is an ordered sequence, deliveries are tried in caller order;
        when it is an unordered set, the canonical fallback order SHM -> BLOB_FETCH -> INLINE is
        used.
        """
        nbytes = len(raw)
        if isinstance(allowed_deliveries, Sequence):
            ordered_deliveries = tuple(int(d) for d in allowed_deliveries)
            allowed_set = set(ordered_deliveries)
        else:
            allowed_set = {int(d) for d in allowed_deliveries}
            ordered_deliveries = tuple(
                d
                for d in (
                    pb.common_pb2.TENSOR_DELIVERY_SHM,
                    pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                    pb.common_pb2.TENSOR_DELIVERY_INLINE,
                )
                if d in allowed_set
            )

        if pb.common_pb2.TENSOR_DELIVERY_INLINE in allowed_set and nbytes <= inline_threshold_bytes:
            return pb.common_pb2.TensorRef(dtype=dtype, shape=shape, inline_bytes=raw)

        for delivery in ordered_deliveries:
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
            if (
                delivery == pb.common_pb2.TENSOR_DELIVERY_INLINE
                and nbytes <= inline_threshold_bytes
            ):
                return pb.common_pb2.TensorRef(dtype=dtype, shape=shape, inline_bytes=raw)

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
        ipc = wire_codec.make_cuda_ipc_ref(tensor)
        if ipc is None:
            return None
        ref, keepalive = ipc
        try:
            self.register_cuda_ipc(
                session_id,
                keepalive,
                int(ref.cuda_ipc.size),
                handle=handle,
            )
        except BaseException:
            _close_cuda_ipc_keepalive(keepalive)
            raise
        return ref

    def encode_tensor_ref(
        self,
        tensor: object,
        *,
        session_id: int,
        handle: int | None,
        preferred_deliveries: Sequence[int],
        max_inline_bytes: int,
    ) -> ProtoMessage:
        """Serialize a tensor into ``common_pb2.TensorRef`` following delivery preference order."""
        # Prefer CUDA_IPC directly when tensor is on CUDA and negotiated first.
        cuda_ipc_tried = False
        for delivery in preferred_deliveries:
            if delivery == pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC:
                cuda_ipc_tried = True
                ref = self._try_make_cuda_ipc_ref(tensor, session_id=session_id, handle=handle)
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

        # Inline when allowed and within threshold.
        if (
            pb.common_pb2.TENSOR_DELIVERY_INLINE in preferred_deliveries
            and nbytes <= max_inline_bytes
        ):
            return pb.common_pb2.TensorRef(dtype=dt, shape=shape, inline_bytes=raw)

        for delivery in preferred_deliveries:
            if delivery == pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC and not cuda_ipc_tried:
                cuda_ipc_tried = True
                ref = self._try_make_cuda_ipc_ref(tensor, session_id=session_id, handle=handle)
                if ref is not None:
                    return ref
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
            if delivery == pb.common_pb2.TENSOR_DELIVERY_INLINE and nbytes <= max_inline_bytes:
                return pb.common_pb2.TensorRef(dtype=dt, shape=shape, inline_bytes=raw)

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
            t = _open_cuda_ipc_ref(ref, max_bytes=self._max_shm_bytes())
            return wire_codec.tensor_to_raw_bytes(t)
        raise ValueError("TensorRef has no location set")


class BlobServiceServicer(grpc_stubs.BlobServiceServicer):
    """gRPC BlobService implementation (CTL-11 FetchBlob, CTL-12 UploadBlob, CTL-13 ReleaseBlobs)."""

    def __init__(self, store: BlobStore) -> None:
        self._store = store

    @property
    def store(self) -> BlobStore:
        return self._store

    async def FetchBlob(
        self,
        request: ProtoMessage,
        context: grpc.aio.ServicerContext,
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
                data, digest = await asyncio.to_thread(
                    self._store.read_range,
                    blob_id,
                    session_id=session_id,
                    offset=offset,
                    length=length,
                )
            else:
                data, digest = self._store.read_range(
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

        base_offset = offset
        chunk_size = self._store.chunk_bytes
        total = len(data)
        if total == 0:
            yield pb.control_pb2.BlobChunk(
                data=b"",
                offset=base_offset,
                eof=True,
                digest=digest,
            )
            return

        pos = 0
        while pos < total:
            end = min(total, pos + chunk_size)
            is_last = end >= total
            yield pb.control_pb2.BlobChunk(
                data=data[pos:end],
                offset=base_offset + pos,
                eof=is_last,
                digest=digest if is_last else b"",
            )
            pos = end

    async def UploadBlob(
        self,
        request_iterator: AsyncIterator[ProtoMessage],
        context: grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        header = None
        buf = bytearray()
        session_id = 0
        expected_total = 0
        expected_digest = b""
        reserved = 0
        max_blob_bytes = (
            self._store.session_quota_bytes
            if self._store.session_quota_bytes > 0
            else (
                self._store.host_quota_bytes
                if self._store.host_quota_bytes > 0
                else DEFAULT_SESSION_BLOB_QUOTA_BYTES
            )
        )

        try:
            async for msg in request_iterator:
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
                    if expected_total > 0:
                        if max_blob_bytes > 0 and expected_total > max_blob_bytes:
                            await context.abort(
                                grpc.StatusCode.RESOURCE_EXHAUSTED,
                                f"UploadBlob total_size={expected_total} exceeds session/host blob quota",
                            )
                            return pb.control_pb2.UploadBlobResponse()
                        try:
                            self._store.reserve_quota(session_id, expected_total)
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
                    if new_len > reserved:
                        delta = new_len - reserved
                        try:
                            self._store.reserve_quota(session_id, delta)
                        except BlobQuotaExceededError:
                            await context.abort(
                                grpc.StatusCode.RESOURCE_EXHAUSTED,
                                "UploadBlob exceeded session/host blob quota",
                            )
                            return pb.control_pb2.UploadBlobResponse()
                        reserved += delta
                    buf.extend(chunk)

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

            try:
                loc = self._store.put_blob(
                    session_id,
                    buf,
                    handle=None,
                    compute_digest=False,
                    digest=actual_digest,
                    is_input=True,
                    pre_reserved=reserved,
                )
                reserved = 0
            except BlobQuotaExceededError as exc:
                await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
                return pb.control_pb2.UploadBlobResponse()

            return pb.control_pb2.UploadBlobResponse(blob=loc)
        finally:
            if reserved > 0 and session_id != 0:
                self._store.release_reservation(session_id, reserved)

    async def ReleaseBlobs(
        self,
        request: ProtoMessage,
        context: grpc.aio.ServicerContext,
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
    "BlobNotFoundError",
    "BlobQuotaExceededError",
    "BlobRecord",
    "BlobServiceServicer",
    "BlobStore",
    "DEFAULT_BLOB_TTL_MS",
    "DEFAULT_CHUNK_BYTES",
    "DEFAULT_HOST_BLOB_QUOTA_BYTES",
    "DEFAULT_SESSION_BLOB_QUOTA_BYTES",
    "TensorDeliveryError",
]
