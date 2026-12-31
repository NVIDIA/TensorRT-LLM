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
"""Pure stdlib bootstrap, credential, and NDJSON control-channel protocol.

This module intentionally imports ONLY the Python standard library so that
``_supervisor_main.py`` and ``proc_manager.py`` can run via ``os.execv``
without importing ``torch``, ``fastapi``, ``uvicorn``, ``zmq``, or ``mpi4py``.
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import select
import shutil
import socket
import stat
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

PROTOCOL_VERSION = 1

# Bounded control-channel line size and JSON FD size.
MAX_CONTROL_LINE_BYTES = 16 * 1024
MAX_JSON_FD_BYTES = 16 * 1024 * 1024
MAX_ERROR_MESSAGE_BYTES = 8 * 1024
DEFAULT_CONTROL_SEND_TIMEOUT_S = 2.0
MAX_READ_BYTES_PER_TICK = 64 * 1024
MAX_MESSAGES_PER_TICK = 32

# Linux memfd seal constants (fallback cleanly if unavailable).
_MFD_ALLOW_SEALING = getattr(os, "MFD_ALLOW_SEALING", 0x0002)
_F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_F_SEAL_SEAL = getattr(fcntl, "F_SEAL_SEAL", 0x0001)
_F_SEAL_SHRINK = getattr(fcntl, "F_SEAL_SHRINK", 0x0002)
_F_SEAL_GROW = getattr(fcntl, "F_SEAL_GROW", 0x0004)
_F_SEAL_WRITE = getattr(fcntl, "F_SEAL_WRITE", 0x0008)

# Engine lifecycle states broadcast by ProcManager to frontends.
ENGINE_STATE_STARTING = "STARTING"
ENGINE_STATE_READY = "READY"
ENGINE_STATE_FAILED = "FAILED"
VALID_ENGINE_STATES = frozenset((ENGINE_STATE_STARTING, ENGINE_STATE_READY, ENGINE_STATE_FAILED))

# Public HTTP shell states exposed by frontends.
HTTP_STATE_STARTING = "STARTING"
HTTP_STATE_SERVING = "SERVING"
HTTP_STATE_DRAINING = "DRAINING"
HTTP_STATE_FAILED = "FAILED"

VALID_LISTEN_FD_KINDS = frozenset(("public", "affinity", "launcher_uds"))

FRONTEND_TO_PM_TYPES = frozenset(("http_listening", "runtime_ready", "fatal_error"))
PM_TO_FRONTEND_TYPES = frozenset(("engine_state", "enable_serving", "drain"))
ENGINE_TO_PM_TYPES = frozenset(("engine_ready", "engine_fatal"))
PM_TO_ENGINE_TYPES = frozenset(("engine_shutdown",))


class ProtocolError(ValueError):
    """Raised when a supervised bootstrap, credential, or control message is invalid."""


@dataclass(frozen=True)
class FrontendSpec:
    """Resolved value of ``--frontend``."""

    kind: str  # "legacy" | "python" | "rust"
    binary_path: str | None = None


def _validate_executable_path(path: str, *, source: str) -> str:
    if not path:
        raise ValueError(f"{source} must be a non-empty absolute path to an executable.")
    if not os.path.isabs(path):
        raise ValueError(f"{source} must be an absolute path, got {path!r}.")
    try:
        st = os.stat(path)
    except OSError as exc:
        raise ValueError(f"{source} {path!r} does not exist or is not accessible: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{source} {path!r} is not a regular file.")
    if not os.access(path, os.X_OK):
        raise ValueError(f"{source} {path!r} is not executable.")
    return path


def parse_frontend(
    raw: str,
    *,
    env_bin: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> FrontendSpec:
    """Parse ``--frontend`` with strict validation and no silent fallback.

    Resolution order for bare ``"rust"``:
      1. Explicit ``rust:<abs_path>`` (splitting on the first ``':'`` only).
      2. ``env_bin`` (from ``TLLM_SERVE_FRONTEND_BIN``) when set (not ``None``).
         An invalid value raises immediately without falling back to ``PATH``.
      3. ``trtllm-frontend`` on ``PATH``.
    """
    if not isinstance(raw, str) or not raw:
        raise ValueError("--frontend must be 'legacy', 'python', 'rust', or 'rust:<abs_path>'.")
    if raw == "legacy":
        return FrontendSpec(kind="legacy")
    if raw == "python":
        return FrontendSpec(kind="python")
    if raw == "rust":
        if env_bin is not None:
            resolved = _validate_executable_path(env_bin, source="TLLM_SERVE_FRONTEND_BIN")
            return FrontendSpec(kind="rust", binary_path=resolved)
        found = which("trtllm-frontend")
        if not found:
            raise ValueError(
                "--frontend=rust requires 'trtllm-frontend' on PATH, "
                "TLLM_SERVE_FRONTEND_BIN=<abs_path>, or --frontend=rust:<abs_path>."
            )
        resolved = _validate_executable_path(found, source="PATH lookup for 'trtllm-frontend'")
        return FrontendSpec(kind="rust", binary_path=resolved)
    if raw.startswith("rust:"):
        explicit = raw.split(":", 1)[1]
        resolved = _validate_executable_path(explicit, source="--frontend")
        return FrontendSpec(kind="rust", binary_path=resolved)
    raise ValueError(
        f"Invalid --frontend={raw!r}. Expected 'legacy', 'python', 'rust', or 'rust:<abs_path>'."
    )


@dataclass(frozen=True)
class ListenFdSpec:
    """A pre-bound, already-listening socket inherited by a frontend."""

    kind: str  # "public" | "affinity" | "launcher_uds"
    fd: int

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "fd": self.fd}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ListenFdSpec:
        kind = data.get("kind")
        fd = data.get("fd")
        if kind not in VALID_LISTEN_FD_KINDS:
            raise ProtocolError(f"Unsupported listen_fd kind: {kind!r}")
        if not isinstance(fd, int) or isinstance(fd, bool) or fd < 0:
            raise ProtocolError(f"Invalid listen_fd number: {fd!r}")
        return cls(kind=kind, fd=fd)


@dataclass(frozen=True)
class BootstrapPayload:
    """Non-secret bootstrap payload passed to each frontend via ``--bootstrap-fd``."""

    version: int
    instance_id: str
    engine_epoch: str | None
    session_id: str | None
    lane_id: int
    listen_fds: tuple[ListenFdSpec, ...]
    engine_endpoints: dict[str, Any]
    credential_fd: int | None
    frontend_config_fd: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "instance_id": self.instance_id,
            "engine_epoch": self.engine_epoch,
            "session_id": self.session_id,
            "lane_id": self.lane_id,
            "listen_fds": [spec.to_dict() for spec in self.listen_fds],
            "engine_endpoints": dict(self.engine_endpoints),
            "credential_fd": self.credential_fd,
            "frontend_config_fd": self.frontend_config_fd,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BootstrapPayload:
        version = data.get("version")
        if version != PROTOCOL_VERSION or isinstance(version, bool):
            raise ProtocolError(f"Unsupported bootstrap version: {version!r}")
        instance_id = data.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id:
            raise ProtocolError("bootstrap.instance_id must be a non-empty string")
        lane_id = data.get("lane_id")
        if not isinstance(lane_id, int) or isinstance(lane_id, bool) or lane_id < 0:
            raise ProtocolError(f"bootstrap.lane_id must be a non-negative int, got {lane_id!r}")
        raw_listen_fds = data.get("listen_fds")
        if not isinstance(raw_listen_fds, list) or not raw_listen_fds:
            raise ProtocolError("bootstrap.listen_fds must be a non-empty list")
        listen_fds = tuple(ListenFdSpec.from_dict(item) for item in raw_listen_fds)
        endpoints = data.get("engine_endpoints")
        if not isinstance(endpoints, dict):
            raise ProtocolError("bootstrap.engine_endpoints must be a JSON object")
        transport = endpoints.get("transport")
        if transport not in ("zmq", "grpc"):
            raise ProtocolError(f"Unsupported engine_endpoints.transport: {transport!r}")
        engine_epoch = data.get("engine_epoch")
        session_id = data.get("session_id")
        credential_fd = data.get("credential_fd")
        if transport == "zmq":
            for key in ("request", "result", "control"):
                val = endpoints.get(key)
                if not isinstance(val, str) or not val:
                    raise ProtocolError(f"ZMQ engine_endpoints missing non-empty {key!r}")
            if not isinstance(engine_epoch, str) or not engine_epoch:
                raise ProtocolError("ZMQ bootstrap requires non-empty engine_epoch")
            if not isinstance(session_id, str) or not session_id:
                raise ProtocolError("ZMQ bootstrap requires non-empty session_id")
            if (
                not isinstance(credential_fd, int)
                or isinstance(credential_fd, bool)
                or credential_fd < 0
            ):
                raise ProtocolError("ZMQ bootstrap requires a valid non-negative credential_fd")
        else:
            target = endpoints.get("target")
            if not isinstance(target, str) or not target:
                raise ProtocolError("gRPC engine_endpoints missing non-empty 'target'")
            if engine_epoch is not None or session_id is not None or credential_fd is not None:
                raise ProtocolError(
                    "gRPC bootstrap must set engine_epoch, session_id, and credential_fd to null"
                )
        cfg_fd = data.get("frontend_config_fd")
        if not isinstance(cfg_fd, int) or isinstance(cfg_fd, bool) or cfg_fd < 0:
            raise ProtocolError(f"Invalid frontend_config_fd: {cfg_fd!r}")
        return cls(
            version=version,
            instance_id=instance_id,
            engine_epoch=engine_epoch,
            session_id=session_id,
            lane_id=lane_id,
            listen_fds=listen_fds,
            engine_endpoints=dict(endpoints),
            credential_fd=credential_fd,
            frontend_config_fd=cfg_fd,
        )


@dataclass(frozen=True)
class CredentialPayload:
    """Least-privilege ZMQ credentials passed to a frontend via ``credential_fd``.

    NOTE: The owner shutdown key (``owner_hmac_key_hex``) is NEVER included here.
    """

    hmac_key_hex: str
    rpc_hmac_key_hex: str

    def to_dict(self) -> dict[str, str]:
        return {
            "hmac_key_hex": self.hmac_key_hex,
            "rpc_hmac_key_hex": self.rpc_hmac_key_hex,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CredentialPayload:
        if "owner_hmac_key_hex" in data:
            raise ProtocolError("Owner shutdown key must never appear in frontend credentials")
        hmac_hex = data.get("hmac_key_hex")
        rpc_hex = data.get("rpc_hmac_key_hex")
        if not isinstance(hmac_hex, str) or not hmac_hex:
            raise ProtocolError("credentials.hmac_key_hex must be a non-empty hex string")
        if not isinstance(rpc_hex, str) or not rpc_hex:
            raise ProtocolError("credentials.rpc_hmac_key_hex must be a non-empty hex string")
        try:
            bytes.fromhex(hmac_hex)
            bytes.fromhex(rpc_hex)
        except ValueError as exc:
            raise ProtocolError(f"Invalid hex key in credentials: {exc}") from exc
        return cls(hmac_key_hex=hmac_hex, rpc_hmac_key_hex=rpc_hex)


def write_json_fd(
    payload: Mapping[str, Any], *, label: str = "trtllm-sup", readonly: bool = True
) -> int:
    """Serialize ``payload`` into a seekable FD rewound to byte 0.

    Uses ``os.memfd_create`` on Linux (sealed read-only when ``readonly=True``),
    falling back to an unlinked temporary file reopened read-only, avoiding any
    64 KiB pipe-capacity deadlock on large configs.
    """
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_JSON_FD_BYTES:
        raise ProtocolError(
            f"JSON FD payload {label!r} exceeds {MAX_JSON_FD_BYTES} bytes ({len(raw)} bytes)"
        )
    fd: int | None = None
    is_memfd = False
    if hasattr(os, "memfd_create"):
        try:
            flags = _MFD_ALLOW_SEALING if readonly else 0
            fd = os.memfd_create(label, flags)
            is_memfd = True
        except OSError:
            fd = None
    if fd is None:
        tmp = tempfile.TemporaryFile(mode="w+b")
        try:
            fd = os.dup(tmp.fileno())
        finally:
            tmp.close()

    try:
        view = memoryview(raw)
        written = 0
        while written < len(raw):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write to JSON FD")
            written += n
        os.lseek(fd, 0, os.SEEK_SET)
        if readonly:
            sealed = False
            if is_memfd:
                try:
                    fcntl.fcntl(
                        fd,
                        _F_ADD_SEALS,
                        _F_SEAL_WRITE | _F_SEAL_GROW | _F_SEAL_SHRINK | _F_SEAL_SEAL,
                    )
                    sealed = True
                except OSError:
                    pass
            reopened_ro = False
            try:
                ro_fd = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
                os.lseek(ro_fd, 0, os.SEEK_SET)
                os.close(fd)
                fd = ro_fd
                reopened_ro = True
            except OSError:
                pass
            if not sealed and not reopened_ro:
                raise ProtocolError(f"Unable to make JSON payload FD ({label}) read-only")
        os.set_inheritable(fd, False)
        return fd
    except BaseException:
        os.close(fd)
        raise


def read_json_fd(fd: int, *, close: bool = True) -> dict[str, Any]:
    """Read and parse a JSON object from ``fd`` (rewinding to 0 first)."""
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_JSON_FD_BYTES:
                raise ProtocolError(f"JSON FD {fd} exceeded {MAX_JSON_FD_BYTES} bytes")
            chunks.append(chunk)
        raw = b"".join(chunks)
    finally:
        if close:
            try:
                os.close(fd)
            except OSError:
                pass
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"Malformed JSON in FD {fd}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ProtocolError(f"Expected JSON object in FD {fd}, got {type(parsed).__name__}")
    return parsed


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    ellipsis = "..."
    budget = max(0, max_bytes - len(ellipsis))
    return encoded[:budget].decode("utf-8", errors="ignore") + ellipsis


def encode_control_message(msg_type: str, **fields: Any) -> bytes:
    """Encode a single versioned NDJSON control message (bounded to 16 KiB)."""
    obj: dict[str, Any] = {"v": PROTOCOL_VERSION, "type": msg_type}
    obj.update(fields)
    line = (json.dumps(obj, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    if len(line) > MAX_CONTROL_LINE_BYTES:
        raise ProtocolError(
            f"Control message {msg_type!r} exceeds {MAX_CONTROL_LINE_BYTES} bytes ({len(line)})"
        )
    return line


def _encode_message_with_bounded_text(
    msg_type: str,
    *,
    stage: str,
    code: str,
    message: str,
    extra: Mapping[str, Any] | None = None,
) -> bytes:
    """Encode an error/fatal control frame, shrinking ``message`` to fit the 16 KiB wire cap."""
    safe_stage = _truncate_utf8_bytes(str(stage or "runtime"), 64)
    safe_code = _truncate_utf8_bytes(str(code or "INTERNAL"), 128)
    safe_msg = _truncate_utf8_bytes(str(message or safe_code), MAX_ERROR_MESSAGE_BYTES)
    base: dict[str, Any] = {"stage": safe_stage, "code": safe_code}
    if extra:
        base.update(extra)

    # Iteratively shrink ``safe_msg`` against actual JSON-escaped UTF-8 byte length.
    lo, hi = 0, len(safe_msg)
    candidate = safe_msg
    for _ in range(16):
        try:
            return encode_control_message(msg_type, **base, message=candidate)
        except ProtocolError:
            hi = len(candidate)
            if hi <= 0:
                break
            mid = max(0, (lo + hi) // 2)
            if mid == hi:
                mid = hi - 1
            candidate = candidate[:mid] + ("..." if mid > 0 else "")
    return encode_control_message(
        msg_type, stage=safe_stage, code=safe_code, message="Fatal error (see server logs)"
    )


def decode_control_message(raw_line: bytes) -> dict[str, Any]:
    """Decode and validate one NDJSON control line."""
    if len(raw_line) > MAX_CONTROL_LINE_BYTES:
        raise ProtocolError(f"Control frame exceeds {MAX_CONTROL_LINE_BYTES} bytes")
    try:
        obj = json.loads(raw_line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"Malformed NDJSON control frame: {exc}") from exc
    if not isinstance(obj, dict):
        raise ProtocolError("NDJSON control frame must be a JSON object")
    ver = obj.get("v")
    if ver != PROTOCOL_VERSION or isinstance(ver, bool):
        raise ProtocolError(f"Unsupported control protocol version: {ver!r}")
    msg_type = obj.get("type")
    if not isinstance(msg_type, str) or not msg_type:
        raise ProtocolError("Control frame missing non-empty string 'type'")
    return obj


# --- Control message constructors ---


def msg_http_listening() -> bytes:
    return encode_control_message("http_listening")


def msg_runtime_ready() -> bytes:
    return encode_control_message("runtime_ready")


def msg_fatal_error(stage: str, code: str, message: str) -> bytes:
    return _encode_message_with_bounded_text("fatal_error", stage=stage, code=code, message=message)


def msg_engine_state(state: str, *, error: Mapping[str, Any] | None = None) -> bytes:
    if state not in VALID_ENGINE_STATES:
        raise ProtocolError(f"Invalid engine_state: {state!r}")
    if error is None:
        return encode_control_message("engine_state", state=state)
    safe_stage = _truncate_utf8_bytes(str(error.get("stage", "runtime")), 64)
    safe_code = _truncate_utf8_bytes(str(error.get("code", "ENGINE_ERROR")), 128)
    safe_msg = _truncate_utf8_bytes(str(error.get("message", "")), MAX_ERROR_MESSAGE_BYTES)
    candidate = safe_msg
    for _ in range(16):
        try:
            return encode_control_message(
                "engine_state",
                state=state,
                error={"stage": safe_stage, "code": safe_code, "message": candidate},
            )
        except ProtocolError:
            if not candidate:
                break
            candidate = candidate[: max(0, len(candidate) // 2)]
    return encode_control_message(
        "engine_state",
        state=state,
        error={"stage": safe_stage, "code": safe_code, "message": "Engine error (see logs)"},
    )


def msg_enable_serving() -> bytes:
    return encode_control_message("enable_serving")


def msg_drain(timeout_ms: int | None) -> bytes:
    if timeout_ms is None:
        return encode_control_message("drain", timeout_ms=None)
    return encode_control_message("drain", timeout_ms=max(0, int(timeout_ms)))


def msg_engine_ready(
    engine_epoch: str,
    response_shm_token: str | None = None,
    worker_identities: list[dict[str, int]] | None = None,
    expected_worker_count: int | None = None,
) -> bytes:
    fields: dict[str, Any] = {"engine_epoch": engine_epoch}
    if response_shm_token:
        fields["response_shm_token"] = response_shm_token
    if worker_identities:
        fields["worker_identities"] = worker_identities
    if isinstance(expected_worker_count, int) and expected_worker_count > 0:
        fields["expected_worker_count"] = expected_worker_count
    return encode_control_message("engine_ready", **fields)


def msg_engine_fatal(stage: str, code: str, message: str) -> bytes:
    return _encode_message_with_bounded_text(
        "engine_fatal", stage=stage, code=code, message=message
    )


def msg_engine_shutdown(timeout_ms: int) -> bytes:
    return encode_control_message("engine_shutdown", timeout_ms=max(0, int(timeout_ms)))


def make_fallback_fatal_frame(msg_type: str, stage: str = "runtime") -> bytes:
    """Return a guaranteed-encodable short fatal frame."""
    safe_stage = "startup" if stage == "startup" else "runtime"
    safe_type = "engine_fatal" if msg_type == "engine_fatal" else "fatal_error"
    return (
        f'{{"v":{PROTOCOL_VERSION},"type":"{safe_type}","stage":"{safe_stage}",'
        f'"code":"INTERNAL","message":"Fatal error (see server logs)"}}\n'
    ).encode("utf-8")


class ControlChannel:
    """Non-blocking NDJSON line-framed wrapper over one end of an ``AF_UNIX`` socketpair.

    Safety invariants:
      - ``send_raw`` is serialized with an internal lock so concurrent threads
        cannot interleave partial writes.
      - If ``send_raw`` fails after partial bytes were written (or on timeout /
        socket error), the channel is permanently poisoned and closed so a
        caller can never concatenate a new frame onto a truncated line.
      - ``read_messages`` parses complete lines incrementally and caps work per
        call so a chatty peer cannot starve the supervisor event loop.
    """

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._sock.setblocking(False)
        self._rx_buf = bytearray()
        self._eof = False
        self._closed = False
        self._poisoned = False
        self._send_lock = threading.Lock()

    @classmethod
    def from_fd(cls, fd: int) -> ControlChannel:
        os.set_inheritable(fd, False)
        return cls(socket.socket(fileno=fd))

    def fileno(self) -> int:
        return self._sock.fileno()

    @property
    def eof(self) -> bool:
        return self._eof

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    @property
    def has_buffered_message(self) -> bool:
        """True when at least one complete NDJSON line is already buffered in memory."""
        return b"\n" in self._rx_buf

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._sock.close()
            except OSError:
                pass

    def send_raw(
        self,
        data: bytes,
        *,
        timeout_s: float = DEFAULT_CONTROL_SEND_TIMEOUT_S,
        close_on_error: bool = True,
    ) -> bool:
        """Send an entire encoded frame within ``timeout_s``.

        Returns ``True`` if the complete frame was sent. On any failure or
        timeout, poisons the channel (and closes it when ``close_on_error`` is
        True) so no corrupted partial frame can ever be followed by another
        message.
        """
        with self._send_lock:
            if self._closed or self._poisoned:
                return False
            view = memoryview(data)
            sent = 0
            deadline = time.monotonic() + max(0.0, timeout_s)
            while sent < len(data):
                try:
                    n = self._sock.send(view[sent:])
                    if n <= 0:
                        self._poisoned = True
                        if close_on_error:
                            self.close()
                        return False
                    sent += n
                except BlockingIOError:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._poisoned = True
                        if close_on_error:
                            self.close()
                        return False
                    try:
                        _, writable, _ = select.select([], [self._sock], [], remaining)
                    except (OSError, ValueError):
                        self._poisoned = True
                        if close_on_error:
                            self.close()
                        return False
                    if not writable:
                        self._poisoned = True
                        if close_on_error:
                            self.close()
                        return False
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        continue
                    self._poisoned = True
                    if close_on_error:
                        self.close()
                    return False
            return True

    def read_messages(
        self,
        *,
        max_bytes: int = MAX_READ_BYTES_PER_TICK,
        max_messages: int = MAX_MESSAGES_PER_TICK,
    ) -> list[dict[str, Any]]:
        """Drain bounded bytes from the socket and return decoded NDJSON messages.

        Raises ``ProtocolError`` on malformed JSON, wrong version, or oversized lines.
        Sets ``self.eof = True`` when the peer closes the connection cleanly.
        """
        messages: list[dict[str, Any]] = []
        bytes_read = 0

        while len(messages) < max_messages:
            # First extract any complete frames already buffered.
            extracted = self._extract_buffered_messages(messages, max_messages)
            if len(messages) >= max_messages:
                break
            if self._closed or self._eof or bytes_read >= max_bytes:
                break

            to_read = min(4096, max_bytes - bytes_read)
            try:
                chunk = self._sock.recv(to_read)
            except BlockingIOError:
                break
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                if exc.errno in (errno.ECONNRESET, errno.EPIPE, errno.EBADF):
                    self._eof = True
                    break
                raise

            if not chunk:
                self._eof = True
                break

            bytes_read += len(chunk)
            self._rx_buf.extend(chunk)
            self._extract_buffered_messages(messages, max_messages)

            # Enforce incomplete-line bound immediately after each chunk.
            if len(self._rx_buf) > MAX_CONTROL_LINE_BYTES:
                self._poisoned = True
                self.close()
                raise ProtocolError(
                    f"Control frame line exceeded {MAX_CONTROL_LINE_BYTES} bytes without newline"
                )
            if extracted == 0 and len(chunk) < to_read:
                # Kernel recv buffer drained for this tick.
                break

        if self._eof and self._rx_buf:
            leftover = bytes(self._rx_buf)
            self._rx_buf.clear()
            raise ProtocolError(
                f"Truncated control frame before EOF ({len(leftover)} trailing bytes)"
            )
        return messages

    def _extract_buffered_messages(self, out: list[dict[str, Any]], max_messages: int) -> int:
        count = 0
        while len(out) < max_messages:
            nl = self._rx_buf.find(b"\n")
            if nl < 0:
                break
            raw_line = bytes(self._rx_buf[: nl + 1])
            del self._rx_buf[: nl + 1]
            if not raw_line.strip():
                continue
            out.append(decode_control_message(raw_line))
            count += 1
        return count


def format_host_port(host: str, port: int) -> str:
    """Format ``host:port`` using RFC 3986 brackets for IPv6 literals."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]:{port}"
    return f"{host}:{port}"
