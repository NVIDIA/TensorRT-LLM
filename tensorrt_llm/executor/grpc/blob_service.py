# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct rank-0 BlobService integration, POSIX SHM manager, and CUDA IPC refcount registry."""

from __future__ import annotations

import dataclasses
import errno
import os
import secrets
import stat
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Generic, Protocol, TypeVar

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.logger import logger

__all__ = [
    "BlobAccountingSnapshot",
    "CudaIpcRegistry",
    "DirectBlobService",
    "DirectBlobServiceConfig",
    "ShmSegmentManager",
    "validate_uds_socket_permissions",
]

# High bit-space reserved for ephemeral Admin.GetMemoryReport blob owners so they
# never collide with generation SessionService IDs.
_EPHEMERAL_SESSION_BASE = 1 << 62
_MAX_TRACKED_EPHEMERAL_SESSIONS = 65_536
_CUDA_IPC_HANDLE_BYTES = 64
_SHM_DIR = "/dev/shm"  # nosec B108
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)


class _BlobStoreStatsProto(Protocol):
    host_bytes_used: int
    host_quota_bytes: int
    session_quota_bytes: int
    reserved_bytes: int
    blob_count: int
    expired_count: int
    released_count: int


class _NativeBlobStoreProto(Protocol):
    def put_blob(
        self, session_id: int, data: bytes, handle: int | None = ..., ttl_ms: int = ...
    ) -> tuple[bool, int, bytes]: ...
    def get_blob(
        self, requester_session_id: int, blob_id: int
    ) -> tuple[object, bytes, bytes, int, int | None]: ...
    def release_blobs(
        self, session_id: int, blob_ids: Sequence[int] = ..., handles: Sequence[int] = ...
    ) -> int: ...
    def release_session(self, session_id: int) -> int: ...
    def sweep_expired(self) -> int: ...
    def session_bytes_used(self, session_id: int) -> int: ...
    def stats(self) -> _BlobStoreStatsProto: ...


@dataclasses.dataclass(frozen=True, slots=True)
class DirectBlobServiceConfig:
    """Quota and TTL configuration for local SHM and CUDA IPC transports."""

    session_shm_quota_bytes: int = 64 << 20
    host_shm_quota_bytes: int = 512 << 20
    shm_ttl_ms: int = 300_000
    session_cuda_ipc_quota_bytes: int = 256 << 20
    host_cuda_ipc_quota_bytes: int = 2 << 30
    cuda_ipc_ttl_ms: int = 300_000
    ephemeral_admin_ttl_ms: int = 60_000


@dataclasses.dataclass(frozen=True, slots=True)
class BlobAccountingSnapshot:
    """Independent memory accounting across BlobStore, POSIX SHM, and CUDA IPC."""

    blob_bytes_used: int
    blob_reserved_bytes: int
    blob_count: int
    shm_bytes_used: int
    shm_count: int
    cuda_ipc_bytes_used: int
    cuda_ipc_count: int


def _check_owner_and_mode(
    st: os.stat_result, label: str, *, allowed_uids: tuple[int, ...], forbidden_bits: int
) -> None:
    if st.st_uid not in allowed_uids:
        raise PermissionError(f"{label} owned by uid={st.st_uid}, expected {allowed_uids}")
    if (perms := stat.S_IMODE(st.st_mode)) & forbidden_bits:
        raise PermissionError(f"{label} has overly permissive mode {oct(perms)}")


def validate_uds_socket_permissions(uds_path: str) -> None:
    """Verify a local UDS endpoint and its parent directory meet strict owner and mode checks."""
    if not uds_path:
        raise ValueError("UDS path must not be empty")
    st = os.lstat(uds_path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
        raise PermissionError(f"Path {uds_path!r} is not a Unix domain socket")
    euid = os.geteuid()
    _check_owner_and_mode(
        st, f"UDS socket {uds_path!r}", allowed_uids=(euid,), forbidden_bits=0o077
    )
    if parent := os.path.dirname(os.path.abspath(uds_path)):
        pst = os.lstat(parent)
        if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
            raise PermissionError(f"UDS parent path {parent!r} is not a real directory")
        _check_owner_and_mode(
            pst, f"UDS parent {parent!r}", allowed_uids=(euid, 0), forbidden_bits=0o022
        )


class _QuotaEntryProto(Protocol):
    session_id: int
    handle: int | None
    size_bytes: int
    expires_mono_s: float


_K = TypeVar("_K")
_E = TypeVar("_E", bound=_QuotaEntryProto)


class _QuotaRegistry(Generic[_K, _E]):
    """Lock-protected host/session byte-quota, TTL sweep, and handle/session release base."""

    def __init__(
        self,
        *,
        label: str,
        session_quota_bytes: int,
        host_quota_bytes: int,
        default_ttl_ms: int,
    ) -> None:
        self._label = label
        self._session_quota = max(0, int(session_quota_bytes))
        self._host_quota = max(0, int(host_quota_bytes))
        self._default_ttl_ms = max(1, int(default_ttl_ms))
        self._lock = threading.Lock()
        self._entries: dict[_K, _E] = {}
        self._session_bytes: dict[int, int] = {}
        self._host_bytes = 0
        self._retired_count = 0

    def _on_evict(self, entry: _E) -> None:
        pass

    def _on_retire_locked(self, key: _K, entry: _E) -> bool:
        return False

    def _debit_entry_locked(self, entry: _E, *, was_retired: bool = False) -> None:
        self._host_bytes = max(0, self._host_bytes - entry.size_bytes)
        if entry.session_id != 0:
            rem = self._session_bytes.get(entry.session_id, 0) - entry.size_bytes
            if rem <= 0:
                self._session_bytes.pop(entry.session_id, None)
            else:
                self._session_bytes[entry.session_id] = rem
        if was_retired:
            self._retired_count = max(0, self._retired_count - 1)

    def _evict_keys_locked(self, keys: Sequence[_K]) -> tuple[int, list[_E]]:
        count = 0
        to_evict: list[_E] = []
        for k in keys:
            entry = self._entries.pop(k, None)
            if entry is None:
                continue
            count += 1
            if self._on_retire_locked(k, entry):
                self._retired_count += 1
            else:
                self._debit_entry_locked(entry)
                to_evict.append(entry)
        return count, to_evict

    def _evict_all(self, entries: Sequence[_E]) -> None:
        for entry in entries:
            self._on_evict(entry)

    def _evict_matching(self, pred: Callable[[_E], bool]) -> int:
        with self._lock:
            count, to_evict = self._evict_keys_locked(
                [k for k, e in self._entries.items() if pred(e)]
            )
        self._evict_all(to_evict)
        return count

    def _reserve_and_insert(
        self,
        session_id: int,
        size: int,
        ttl_ms: int,
        build_entry: Callable[[float], tuple[_K, _E]],
    ) -> _E:
        eff_ttl_ms = int(ttl_ms) if ttl_ms > 0 else self._default_ttl_ms
        now = time.monotonic()
        expired_evict: list[_E] = []
        try:
            with self._lock:
                _, expired_evict = self._evict_keys_locked(
                    [k for k, e in self._entries.items() if now >= e.expires_mono_s]
                )
                if self._host_quota > 0 and (self._host_bytes + size) > self._host_quota:
                    raise MemoryError(f"Host {self._label} quota exceeded")
                if (
                    session_id != 0
                    and self._session_quota > 0
                    and (self._session_bytes.get(session_id, 0) + size) > self._session_quota
                ):
                    raise MemoryError(f"Session {session_id} {self._label} quota exceeded")
                key, entry = build_entry(now + (float(eff_ttl_ms) / 1000.0))
                self._entries[key] = entry
                self._host_bytes += entry.size_bytes
                if entry.session_id != 0:
                    self._session_bytes[entry.session_id] = (
                        self._session_bytes.get(entry.session_id, 0) + entry.size_bytes
                    )
                return entry
        finally:
            if expired_evict:
                self._evict_all(expired_evict)

    def release_handles(self, session_id: int, handles: Sequence[int]) -> int:
        handle_set, sid = {int(h) for h in handles}, int(session_id)
        return self._evict_matching(lambda e: e.session_id == sid and e.handle in handle_set)

    def release_session(self, session_id: int) -> int:
        sid = int(session_id)
        return self._evict_matching(lambda e: e.session_id == sid)

    def sweep_expired(self, now_mono: float | None = None) -> int:
        now = time.monotonic() if now_mono is None else float(now_mono)
        return self._evict_matching(lambda e: now >= e.expires_mono_s)

    def _clear_all_locked(self) -> list[_E]:
        removed = list(self._entries.values())
        self._entries.clear()
        self._session_bytes.clear()
        self._host_bytes = 0
        self._retired_count = 0
        return removed

    def close(self) -> None:
        with self._lock:
            removed = self._clear_all_locked()
        self._evict_all(removed)

    def accounting(self) -> tuple[int, int]:
        with self._lock:
            return self._host_bytes, len(self._entries) + self._retired_count


@dataclasses.dataclass(slots=True)
class _ShmEntry:
    name: str
    path: str
    session_id: int
    handle: int | None
    size_bytes: int
    expires_mono_s: float


class ShmSegmentManager(_QuotaRegistry[str, _ShmEntry]):
    """POSIX shared-memory segment manager with per-session/host quotas and direct fd I/O."""

    def __init__(
        self,
        *,
        session_quota_bytes: int = 64 << 20,
        host_quota_bytes: int = 512 << 20,
        default_ttl_ms: int = 300_000,
    ) -> None:
        super().__init__(
            label="POSIX SHM",
            session_quota_bytes=session_quota_bytes,
            host_quota_bytes=host_quota_bytes,
            default_ttl_ms=default_ttl_ms,
        )

    @staticmethod
    def _unlink_path(path: str) -> None:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning(f"Failed to unlink SHM segment {path!r}: {exc}")

    def _on_evict(self, entry: _ShmEntry) -> None:
        self._unlink_path(entry.path)

    @staticmethod
    def _create_shm_file(data: bytes) -> tuple[str, str]:
        size = len(data)
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW | _O_CLOEXEC
        pid = os.getpid()
        fd, raw_name, path = -1, "", ""
        for _ in range(8):
            raw_name = f"tllm_d_{pid}_{secrets.token_hex(8)}"
            path = f"{_SHM_DIR}/{raw_name}"
            try:
                fd = os.open(path, flags, 0o600)
                break
            except FileExistsError:
                continue
        if fd < 0:
            raise FileExistsError("Failed to allocate unique POSIX SHM segment name")
        try:
            os.fchmod(fd, 0o600)
            if size > 0:
                try:
                    os.posix_fallocate(fd, 0, size)
                except OSError as exc:
                    if exc.errno == errno.ENOSPC:
                        raise MemoryError("No space left in /dev/shm") from exc
                    raise
            view, written = memoryview(data), 0
            while written < size:
                n = os.pwrite(fd, view[written:], written)
                if n <= 0:
                    raise OSError("Short write while exporting POSIX SHM segment")
                written += n
        except BaseException:
            os.close(fd)
            ShmSegmentManager._unlink_path(path)
            raise
        os.close(fd)
        return f"/{raw_name}", path

    def export_bytes(
        self, session_id: int, data: bytes, *, handle: int | None = None, ttl_ms: int = 0
    ) -> pb.common_pb2.ShmLocation:
        """Allocate a 0600 POSIX SHM segment, write ``data`` via pwrite, and return ShmLocation."""
        size = len(data)
        if size == 0:
            raise ValueError("Cannot export empty payload into POSIX SHM")
        sid, h_opt = int(session_id), (int(handle) if handle is not None else None)

        def _build(expires_mono_s: float) -> tuple[str, _ShmEntry]:
            wire_name, path = self._create_shm_file(data)
            return wire_name, _ShmEntry(wire_name, path, sid, h_opt, size, expires_mono_s)

        entry = self._reserve_and_insert(sid, size, ttl_ms, _build)
        return pb.common_pb2.ShmLocation(name=entry.name, offset=0, size=size)

    @staticmethod
    def read_location(loc: pb.common_pb2.ShmLocation) -> bytes:
        """Read ``[offset, offset + size)`` from a peer POSIX SHM segment via O_RDONLY|O_NOFOLLOW."""
        name = str(loc.name)
        clean = name[1:] if name.startswith("/") else ""
        if (
            not clean
            or clean in (".", "..")
            or any(tok in clean for tok in ("/", "\\", "..", "\x00"))
        ):
            raise ValueError(f"Invalid POSIX SHM segment name: {name!r}")
        offset, size = int(loc.offset), int(loc.size)
        if offset < 0 or size < 0:
            raise ValueError(f"Invalid SHM read range [{offset}, {offset + size})")
        try:
            open_flags = os.O_RDONLY | os.O_NOFOLLOW | _O_CLOEXEC | getattr(os, "O_NONBLOCK", 0)
            fd = os.open(f"{_SHM_DIR}/{clean}", open_flags)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise PermissionError(f"POSIX SHM path {name!r} must not be a symlink") from exc
            raise
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(f"POSIX SHM path {name!r} is not a regular file")
            _check_owner_and_mode(
                st, f"POSIX SHM {name!r}", allowed_uids=(os.geteuid(),), forbidden_bits=0o077
            )
            if offset + size > st.st_size:
                raise ValueError(
                    f"SHM read range [{offset}, {offset + size}) exceeds segment size {st.st_size}"
                )
            buf, pos, remaining = bytearray(), offset, size
            while remaining > 0:
                if not (chunk := os.pread(fd, remaining, pos)):
                    raise ValueError(f"SHM {name!r} truncated reading [{offset}, {offset + size})")
                buf.extend(chunk)
                pos += len(chunk)
                remaining -= len(chunk)
            return bytes(buf)
        finally:
            os.close(fd)

    def release_name(self, session_id: int, name: str) -> bool:
        sid = int(session_id)
        with self._lock:
            cur = self._entries.get(name)
            if cur is None or cur.session_id != sid:
                return False
            self._entries.pop(name, None)
            self._debit_entry_locked(cur)
        self._on_evict(cur)
        return True


@dataclasses.dataclass(slots=True)
class _CudaIpcEntry:
    token_id: int
    session_id: int
    handle: int | None
    device: int
    size_bytes: int
    refcount: int
    expires_mono_s: float
    on_release: Callable[[], None] | None = None


class CudaIpcRegistry(_QuotaRegistry[int, _CudaIpcEntry]):
    """Refcounted same-machine CUDA IPC handle registry with strict owner/device/quota checks."""

    def __init__(
        self,
        *,
        session_quota_bytes: int = 256 << 20,
        host_quota_bytes: int = 2 << 30,
        default_ttl_ms: int = 300_000,
    ) -> None:
        super().__init__(
            label="CUDA IPC",
            session_quota_bytes=session_quota_bytes,
            host_quota_bytes=host_quota_bytes,
            default_ttl_ms=default_ttl_ms,
        )
        self._next_id = 1
        self._retired_entries: dict[int, _CudaIpcEntry] = {}

    @staticmethod
    def validate_location(loc: pb.common_pb2.CudaIpcLocation) -> None:
        if loc.device < 0:
            raise ValueError(f"CudaIpcLocation.device must be non-negative, got {loc.device}")
        if len(loc.mem_handle) != _CUDA_IPC_HANDLE_BYTES:
            raise ValueError(
                f"mem_handle must be {_CUDA_IPC_HANDLE_BYTES}B, got {len(loc.mem_handle)}"
            )
        if loc.event_handle and len(loc.event_handle) != _CUDA_IPC_HANDLE_BYTES:
            raise ValueError(
                f"event_handle must be 0 or {_CUDA_IPC_HANDLE_BYTES}B, got {len(loc.event_handle)}"
            )
        if loc.size == 0:
            raise ValueError("CudaIpcLocation.size must be positive")

    def _on_evict(self, entry: _CudaIpcEntry) -> None:
        if entry.on_release is not None:
            try:
                entry.on_release()
            except Exception as exc:
                logger.warning(f"CUDA IPC release callback failed (token={entry.token_id}): {exc}")

    def _on_retire_locked(self, key: int, entry: _CudaIpcEntry) -> bool:
        if entry.refcount > 1:
            entry.refcount -= 1
            self._retired_entries[key] = entry
            return True
        return False

    def register_export(
        self,
        session_id: int,
        loc: pb.common_pb2.CudaIpcLocation,
        *,
        handle: int | None = None,
        ttl_ms: int = 0,
        on_release: Callable[[], None] | None = None,
    ) -> int:
        self.validate_location(loc)
        size, sid, device = int(loc.size), int(session_id), int(loc.device)
        h_opt = int(handle) if handle is not None else None

        def _build(expires_mono_s: float) -> tuple[int, _CudaIpcEntry]:
            tid = self._next_id
            self._next_id += 1
            return tid, _CudaIpcEntry(tid, sid, h_opt, device, size, 1, expires_mono_s, on_release)

        return self._reserve_and_insert(sid, size, ttl_ms, _build).token_id

    def retain(self, session_id: int, token_id: int) -> int:
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(int(token_id))
            if entry is None:
                raise KeyError(f"Unknown CUDA IPC token {token_id}")
            if now >= entry.expires_mono_s:
                raise KeyError(f"CUDA IPC token {token_id} has expired")
            if entry.session_id != 0 and entry.session_id != int(session_id):
                raise PermissionError(f"Session {session_id} does not own IPC token {token_id}")
            entry.refcount += 1
            return entry.refcount

    def release(self, session_id: int, token_id: int) -> bool:
        tid, sid = int(token_id), int(session_id)
        to_free: _CudaIpcEntry | None = None
        with self._lock:
            entry = self._entries.get(tid)
            in_retired = entry is None and (entry := self._retired_entries.get(tid)) is not None
            if entry is None:
                return False
            if entry.session_id != 0 and entry.session_id != sid:
                raise PermissionError(f"Session {session_id} does not own IPC token {token_id}")
            entry.refcount -= 1
            if entry.refcount <= 0:
                (self._retired_entries if in_retired else self._entries).pop(tid, None)
                self._debit_entry_locked(entry, was_retired=in_retired)
                to_free = entry
        if to_free is not None:
            self._on_evict(to_free)
            return True
        return False

    def close(self) -> None:
        with self._lock:
            removed = self._clear_all_locked()
            removed.extend(self._retired_entries.values())
            self._retired_entries.clear()
        self._evict_all(removed)


class DirectBlobService:
    """Unified rank-0 BlobService facade coordinating C++ NativeBlobStore, POSIX SHM, and CUDA IPC."""

    def __init__(
        self,
        native_blob_store: _NativeBlobStoreProto,
        *,
        blob_lookup_status_enum: object,
        config: DirectBlobServiceConfig | None = None,
    ) -> None:
        self._store = native_blob_store
        self._status_ok = getattr(blob_lookup_status_enum, "OK")
        self._status_denied = getattr(blob_lookup_status_enum, "PERMISSION_DENIED")
        cfg = config if config is not None else DirectBlobServiceConfig()
        self._config = cfg
        self._shm = ShmSegmentManager(
            session_quota_bytes=cfg.session_shm_quota_bytes,
            host_quota_bytes=cfg.host_shm_quota_bytes,
            default_ttl_ms=cfg.shm_ttl_ms,
        )
        self._cuda_ipc = CudaIpcRegistry(
            session_quota_bytes=cfg.session_cuda_ipc_quota_bytes,
            host_quota_bytes=cfg.host_cuda_ipc_quota_bytes,
            default_ttl_ms=cfg.cuda_ipc_ttl_ms,
        )
        self._ephemeral_lock = threading.Lock()
        self._allocated_ephemeral_sessions: set[int] = set()

    @property
    def native_store(self) -> _NativeBlobStoreProto:
        return self._store

    @property
    def shm_manager(self) -> ShmSegmentManager:
        return self._shm

    @property
    def cuda_ipc_registry(self) -> CudaIpcRegistry:
        return self._cuda_ipc

    def allocate_ephemeral_session_id(self) -> int:
        """Allocate a cryptographically random ephemeral blob session ID in the high bit-space."""
        with self._ephemeral_lock:
            if len(self._allocated_ephemeral_sessions) >= _MAX_TRACKED_EPHEMERAL_SESSIONS:
                self._allocated_ephemeral_sessions.clear()
            while True:
                candidate = secrets.randbits(62) | _EPHEMERAL_SESSION_BASE
                if candidate != 0 and candidate not in self._allocated_ephemeral_sessions:
                    self._allocated_ephemeral_sessions.add(candidate)
                    return candidate

    def put_output_blob(
        self, session_id: int, data: bytes, *, handle: int | None = None, ttl_ms: int = 0
    ) -> pb.common_pb2.BlobLocation:
        ok, blob_id, digest = self._store.put_blob(int(session_id), data, handle, int(ttl_ms))
        if not ok or blob_id == 0:
            raise MemoryError(
                f"BlobStore quota exceeded while storing {len(data)} bytes for session {session_id}"
            )
        return pb.common_pb2.BlobLocation(blob_id=blob_id, size=len(data), digest=digest)

    def put_ephemeral_admin_blob(
        self, data: bytes, *, ttl_ms: int | None = None
    ) -> tuple[pb.common_pb2.BlobLocation, int, int]:
        """Store a session-independent Admin payload (e.g. GetMemoryReport) with ephemeral owner."""
        eff_ttl_ms = (
            int(ttl_ms)
            if (ttl_ms is not None and ttl_ms > 0)
            else max(1, int(self._config.ephemeral_admin_ttl_ms))
        )
        sid = self.allocate_ephemeral_session_id()
        return self.put_output_blob(sid, data, handle=None, ttl_ms=eff_ttl_ms), sid, eff_ttl_ms

    def drain_native_release_events(self) -> int:
        """Drain C++ BlobService.ReleaseBlobs events and sync-release SHM and CUDA IPC handles."""
        poll_fn = getattr(self._store, "poll_release_events", None)
        events = poll_fn() if callable(poll_fn) else None
        if not isinstance(events, Iterable) or isinstance(events, (str, bytes)):
            return 0
        released = 0
        for ev in events:
            sid = int(getattr(ev, "session_id", 0))
            raw_handles = getattr(ev, "handles", None)
            if isinstance(raw_handles, Iterable) and not isinstance(raw_handles, (str, bytes)):
                if handles := [int(h) for h in raw_handles]:
                    released += self._shm.release_handles(sid, handles)
                    released += self._cuda_ipc.release_handles(sid, handles)
        return released

    def read_blob(self, requester_session_id: int, blob_id: int) -> bytes:
        status, data, _d, _o, _h = self._store.get_blob(int(requester_session_id), int(blob_id))
        if status == self._status_ok:
            return data
        if status == self._status_denied:
            raise PermissionError(f"Session {requester_session_id} does not own blob_id={blob_id}")
        raise KeyError(f"Blob blob_id={blob_id} not found or expired")

    def release_blobs(
        self, session_id: int, *, blob_ids: Sequence[int] = (), handles: Sequence[int] = ()
    ) -> int:
        sid = int(session_id)
        count = int(self._store.release_blobs(sid, list(blob_ids), list(handles)))
        if handles:
            count += self._shm.release_handles(sid, handles)
            count += self._cuda_ipc.release_handles(sid, handles)
        return count

    def on_session_closed(self, session_id: int) -> int:
        """Release all local SHM and CUDA IPC exports owned by a disconnected session."""
        sid = int(session_id)
        return self._shm.release_session(sid) + self._cuda_ipc.release_session(sid)

    def sweep_expired(self) -> int:
        return (
            int(self._store.sweep_expired())
            + self._shm.sweep_expired()
            + self._cuda_ipc.sweep_expired()
        )

    def close(self) -> None:
        self._shm.close()
        self._cuda_ipc.close()

    def accounting_snapshot(self) -> BlobAccountingSnapshot:
        st = self._store.stats()
        shm_bytes, shm_count = self._shm.accounting()
        ipc_bytes, ipc_count = self._cuda_ipc.accounting()
        return BlobAccountingSnapshot(
            int(st.host_bytes_used),
            int(st.reserved_bytes),
            int(st.blob_count),
            shm_bytes,
            shm_count,
            ipc_bytes,
            ipc_count,
        )
