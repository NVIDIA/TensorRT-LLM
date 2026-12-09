# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-0 native C++ gRPC Callback transport bridge for ``trtllm.engine.v1``.

Loads the nanobind C++ extension (either bundled inside ``tensorrt_llm.bindings.internal.engine_service``
or built standalone as ``_engine_service_native``) so that:

  1. All gRPC HTTP/2 network I/O, protobuf framing, and ``StartWrite`` execute on C++ callback
     threads completely off the Python GIL.
  2. Every C++ send/reply/fail/finish call releases the GIL (``nb::gil_scoped_release``) before
     acquiring the C++ mutex or triggering gRPC callbacks.
  3. ``grpc.health.v1.Health`` (Check/Watch), non-probe ``ControlService.Health``, cached
     ``ControlService.GetLoad`` snapshots, per-session ``consumed_frame_seq`` backpressure, and
     backlog columnar ``Frame`` coalescing execute directly in C++ without touching Python.
  4. gRPC callback threads can be isolated from ``TLLM_NUMA_AWARE_WORKER_AFFINITY`` pinned worker
     cores via ``TLLM_ENGINE_GRPC_CORES``.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import logging
import os
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, TypeVar, cast

import grpc
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs

logger = logging.getLogger(__name__)

_EventMetadata = list[tuple[str, str | bytes]]
_RawEvent = tuple[int, int, str | bytes, bytes, _EventMetadata]
_ChannelArg = tuple[str, int | str]
_UnaryHandler = Callable[[ProtoMessage, "_NativeServicerContext"], Awaitable[ProtoMessage]]
_ServerStreamHandler = Callable[
    [ProtoMessage, "_NativeServicerContext"], AsyncIterator[ProtoMessage]
]
_ClientStreamHandler = Callable[
    [AsyncIterator[ProtoMessage], "_NativeServicerContext"], Awaitable[ProtoMessage]
]
_StreamEntryT = TypeVar("_StreamEntryT")

# Non-blocking return codes from C++ NativeEngineGrpcServer.send_server_stream().
_SERVER_STREAM_SEND_CLOSED = 0
_SERVER_STREAM_SEND_QUEUED = 1
_SERVER_STREAM_SEND_FULL = 2


class _NativeCppServer(Protocol):
    """Typed boundary for the nanobind C++ ``NativeEngineGrpcServer`` object."""

    @property
    def port(self) -> int: ...

    @property
    def coalesced_frame_count(self) -> int: ...

    def set_health_state(
        self,
        health_state: int,
        message: str = ...,
        transfer_backend: str = ...,
        active_handoffs: int = ...,
        executor_ok: bool | None = ...,
    ) -> None: ...

    def set_load_snapshot(self, data: bytes, refresh_timestamp: bool = ...) -> None: ...

    def configure_session(
        self,
        stream_id: int,
        max_rows_per_frame: int,
        max_frame_bytes: int,
        merge_unconsumed_frames: int,
        merge_unconsumed_bytes: int,
        hard_unconsumed_bytes: int,
        stall_timeout_ms: int,
    ) -> None: ...

    def take_session_events(self, timeout: float | None = ...) -> list[_RawEvent] | None: ...

    def take_control_events(self, timeout: float | None = ...) -> list[_RawEvent] | None: ...

    def send_session_message(
        self,
        stream_id: int,
        data: bytes,
        is_frame: bool = ...,
        is_notice_barrier: bool = ...,
        is_engine_dead: bool = ...,
    ) -> bool: ...

    def finish_session(self, stream_id: int, grpc_code: int = ..., message: str = ...) -> None: ...

    def drain_unsent_session_messages(self, stream_id: int) -> list[bytes]: ...

    def reply_unary(self, call_id: int, data: bytes) -> bool | None: ...

    def fail_call(self, call_id: int, grpc_code: int, message: str) -> None: ...

    def send_server_stream(self, call_id: int, data: bytes) -> int | bool: ...

    def finish_server_stream(
        self, call_id: int, grpc_code: int = ..., message: str = ...
    ) -> None: ...

    def stop(self, grace_seconds: float = ...) -> None: ...

    def _session_stats_for_test(self, stream_id: int) -> dict[str, int | bool]: ...

    def _load_snapshot_meta_for_test(self) -> dict[str, int]: ...

    def _age_load_snapshot_for_test(self, age_ns: int) -> None: ...

    def _set_server_stream_max_outbox_bytes_for_test(self, max_bytes: int) -> None: ...


class _NativeModule(Protocol):
    """Typed boundary for the compiled nanobind ``engine_service`` extension module."""

    EVT_SESSION_OPENED: int
    EVT_SESSION_MESSAGE: int
    EVT_SESSION_CLIENT_EOF: int
    EVT_SESSION_CANCELLED: int
    EVT_UNARY_CALL: int
    EVT_SERVER_STREAM_OPEN: int
    EVT_CLIENT_STREAM_MSG: int
    EVT_CLIENT_STREAM_EOF: int
    EVT_CALL_CANCELLED: int
    EVT_SESSION_UNSENT_FRAME: int
    EVT_SERVER_STREAM_WRITABLE: int

    def NativeEngineGrpcServer(
        self,
        bind_address: str,
        max_message_bytes: int,
        core_affinity: str,
        max_send_message_bytes: int = ...,
        extra_channel_args: Sequence[_ChannelArg] | None = ...,
    ) -> _NativeCppServer: ...

    def _peek_frame_seq_for_test(self, raw: bytes) -> int | None: ...

    def _peek_engine_dead_notice_for_test(self, raw: bytes) -> bool: ...

    def _peek_client_consumed_frame_seq_for_test(self, raw: bytes) -> int: ...

    def _coalesce_frames_for_test(
        self,
        dst_frame_bytes: bytes,
        src_frame_bytes: bytes,
        max_rows: int = ...,
        max_bytes: int = ...,
    ) -> bytes | None: ...


class _RawEnvelopeLike(Protocol):
    """Pre-serialized session stream envelope emitted by ``_stream_raw_envelopes``."""

    raw: bytes
    is_frame: bool
    is_notice: bool
    is_dead: bool
    accepted_limits: ProtoMessage | None


class _DisaggCountersLike(Protocol):
    """Counter structure reported by ``SessionServiceServicer.disagg_counters``."""

    def has_activity(self) -> bool: ...

    def to_proto(self) -> ProtoMessage: ...


class _SessionLimitsLike(Protocol):
    """Subset of ``SessionLimits`` forwarded to ``configure_session``."""

    max_rows_per_frame: int
    max_frame_bytes: int
    merge_unconsumed_frames: int
    merge_unconsumed_bytes: int
    session_hard_unconsumed_bytes: int
    session_stall_timeout_ms: int


class _DisaggCapsLike(Protocol):
    transfer_backend: str


class _CapabilitiesLike(Protocol):
    disagg: _DisaggCapsLike


class _SessionServicerLike(Protocol):
    """Duck-typed surface of ``SessionServiceServicer`` used by ``NativeEngineTransport``."""

    capabilities: _CapabilitiesLike
    disagg_counters: _DisaggCountersLike
    dropped_rows: int

    def total_inflight_handles(self) -> int: ...

    def Stream(
        self,
        request_iterator: AsyncIterator[ProtoMessage],
        context: _NativeServicerContext,
    ) -> AsyncIterator[ProtoMessage]: ...


class _ControlServicerLike(Protocol):
    """Duck-typed surface of ``ControlServiceServicer`` used by ``NativeEngineTransport``."""

    async def GetLoad(
        self, request: ProtoMessage, context: _NativeServicerContext
    ) -> ProtoMessage: ...


_NATIVE_MOD_CACHE: _NativeModule | None = None
_NATIVE_MOD_PROBED = False


def _exec_native_spec(path: str) -> _NativeModule | None:
    spec = importlib.util.spec_from_file_location("_engine_service_native", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return cast(_NativeModule, mod)


def load_native_module() -> _NativeModule | None:
    """Resolve the compiled nanobind ``engine_service`` module if available."""
    global _NATIVE_MOD_CACHE, _NATIVE_MOD_PROBED
    if _NATIVE_MOD_PROBED:
        return _NATIVE_MOD_CACHE
    _NATIVE_MOD_PROBED = True

    # 1. Explicit shared-library path override (for standalone build artifacts / cluster tests).
    override = os.getenv("TLLM_ENGINE_GRPC_NATIVE_SO", "").strip()
    if override and os.path.isfile(override):
        try:
            loaded = _exec_native_spec(override)
            if loaded is not None:
                _NATIVE_MOD_CACHE = loaded
                return loaded
        except Exception as exc:
            logger.warning("Failed to load TLLM_ENGINE_GRPC_NATIVE_SO=%s: %s", override, exc)

    # 2. In-tree nanobind submodule inside tensorrt_llm.bindings.internal.engine_service.
    try:
        internal_pkg = importlib.import_module("tensorrt_llm.bindings.internal")
        in_tree = getattr(internal_pkg, "engine_service", None)
        if in_tree is not None:
            resolved = cast(_NativeModule, in_tree)
            _NATIVE_MOD_CACHE = resolved
            return resolved
    except (ImportError, OSError, AttributeError) as exc:
        logger.debug("In-tree engine_service binding unavailable: %s", exc)

    # 3. Standalone _engine_service_native alongside executor/native or on sys.path.
    try:
        standalone = cast(_NativeModule, importlib.import_module("_engine_service_native"))
        _NATIVE_MOD_CACHE = standalone
        return standalone
    except (ImportError, OSError) as exc:
        logger.debug("Standalone _engine_service_native unavailable on sys.path: %s", exc)

    native_dir = Path(__file__).resolve().parents[2] / "executor" / "native"
    for cand in sorted(native_dir.glob("_engine_service_native*.so")):
        try:
            loaded = _exec_native_spec(str(cand))
            if loaded is not None:
                _NATIVE_MOD_CACHE = loaded
                return loaded
        except Exception as exc:
            logger.debug("Skipping candidate %s: %s", cand, exc)

    return None


def is_native_available() -> bool:
    return load_native_module() is not None


class _AbortRpc(BaseException):
    """Sentinel raised by ``_NativeServicerContext.abort()`` (matches ``grpc.aio.AbortError``)."""

    def __init__(self, code: grpc.StatusCode, details: str) -> None:
        super().__init__(details)
        self.code = code
        self.details = details


def _status_code_int(code: grpc.StatusCode | int) -> int:
    if isinstance(code, grpc.StatusCode):
        val = code.value
        return int(val[0] if isinstance(val, tuple) else val)
    return int(code)


class _NativeServicerContext:
    """Minimal ``grpc.aio.ServicerContext`` adapter backed by C++ reactors."""

    def __init__(self, metadata: _EventMetadata) -> None:
        self._metadata = tuple(metadata)
        self._cancelled = False
        self._cancel_waiters: list[asyncio.Event] = []
        self._code = grpc.StatusCode.OK
        self._details = ""
        self._reply_committed: bool | None = None
        self._done_callbacks: list[Callable[[_NativeServicerContext], object]] = []
        self._done = False

    def invocation_metadata(self) -> tuple[tuple[str, str | bytes], ...]:
        return self._metadata

    def cancelled(self) -> bool:
        return self._cancelled

    def mark_cancelled(self) -> None:
        self._cancelled = True
        for waiter in self._cancel_waiters:
            waiter.set()

    def _register_cancel_waiter(self, event: asyncio.Event) -> None:
        if self._cancelled:
            event.set()
            return
        self._cancel_waiters.append(event)

    def _unregister_cancel_waiter(self, event: asyncio.Event) -> None:
        try:
            self._cancel_waiters.remove(event)
        except ValueError:
            pass

    @property
    def reply_committed(self) -> bool | None:
        return self._reply_committed

    def add_done_callback(self, callback: Callable[[_NativeServicerContext], object]) -> None:
        if self._done:
            try:
                callback(self)
            except Exception as exc:
                logger.debug("Native ServicerContext done callback error: %s", exc)
            return
        self._done_callbacks.append(callback)

    def _fire_done_callbacks(self) -> None:
        if self._done:
            return
        self._done = True
        callbacks = self._done_callbacks
        self._done_callbacks = []
        for cb in callbacks:
            try:
                cb(self)
            except Exception as exc:
                logger.debug("Native ServicerContext done callback error: %s", exc)

    def set_code(self, code: grpc.StatusCode) -> None:
        self._code = code

    def set_details(self, details: str) -> None:
        self._details = str(details)

    async def abort(self, code: grpc.StatusCode, details: str = "") -> None:
        self._code = code
        self._details = str(details)
        raise _AbortRpc(code, self._details)


class _QueueAsyncIterator(AsyncIterator[ProtoMessage]):
    """Async iterator fed from C++ event-pump threads via ``loop.call_soon_threadsafe``."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        on_release_budget: Callable[[int, int], None] | None = None,
    ) -> None:
        self._loop = loop
        self._queue: asyncio.Queue[tuple[ProtoMessage, int, int] | object] = asyncio.Queue()
        self._sentinel = object()
        self._closed = False
        self._on_release_budget = on_release_budget

    def _release_credit(self, items: int, nbytes: int) -> None:
        if self._on_release_budget is not None and (items > 0 or nbytes > 0):
            self._on_release_budget(items, nbytes)

    def push_threadsafe(
        self,
        item: ProtoMessage,
        *,
        budget_items: int = 0,
        budget_bytes: int = 0,
    ) -> bool:
        """Enqueue ``item`` with optional intake-budget credit; returns True if accepted."""
        if self._closed:
            return False
        try:
            self._loop.call_soon_threadsafe(self._enqueue_on_loop, item, budget_items, budget_bytes)
            return True
        except RuntimeError:
            return False

    def push_on_loop(
        self,
        item: ProtoMessage,
        *,
        budget_items: int = 0,
        budget_bytes: int = 0,
    ) -> bool:
        """Enqueue ``item`` directly on the owning event loop; returns True if accepted."""
        if self._closed:
            return False
        self._queue.put_nowait((item, budget_items, budget_bytes))
        return True

    def _enqueue_on_loop(self, item: ProtoMessage, budget_items: int, budget_bytes: int) -> None:
        if self._closed:
            self._release_credit(budget_items, budget_bytes)
            return
        self._queue.put_nowait((item, budget_items, budget_bytes))

    def close_threadsafe(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._loop.call_soon_threadsafe(self._queue.put_nowait, self._sentinel)
            except RuntimeError:
                pass

    def clear_and_close(self) -> None:
        """Close the iterator and drop any buffered items (must run on the owning event loop)."""
        self._closed = True
        dropped_items = 0
        dropped_bytes = 0
        while not self._queue.empty():
            try:
                entry = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if entry is not self._sentinel and isinstance(entry, tuple):
                dropped_items += entry[1]
                dropped_bytes += entry[2]
        self._release_credit(dropped_items, dropped_bytes)
        self._queue.put_nowait(self._sentinel)

    def __aiter__(self) -> _QueueAsyncIterator:
        return self

    async def __anext__(self) -> ProtoMessage:
        entry = await self._queue.get()
        if entry is self._sentinel:
            raise StopAsyncIteration
        if isinstance(entry, tuple):
            msg, items, nbytes = entry
            self._release_credit(items, nbytes)
            return cast(ProtoMessage, msg)
        return cast(ProtoMessage, entry)


def _build_dispatch_tables(
    service_bindings: Iterable[tuple[Mapping[str, grpc_stubs.RpcMethodSpec], object]],
) -> tuple[
    dict[str, tuple[type[ProtoMessage], _UnaryHandler]],
    dict[str, tuple[type[ProtoMessage], _ServerStreamHandler]],
    dict[str, tuple[type[ProtoMessage], _ClientStreamHandler]],
]:
    """Derive unary, server-stream, and client-stream dispatch tables from ``grpc_stubs`` specs."""
    unary: dict[str, tuple[type[ProtoMessage], _UnaryHandler]] = {}
    server_stream: dict[str, tuple[type[ProtoMessage], _ServerStreamHandler]] = {}
    client_stream: dict[str, tuple[type[ProtoMessage], _ClientStreamHandler]] = {}
    for method_specs, servicer in service_bindings:
        for method_name, spec in method_specs.items():
            handler = getattr(servicer, method_name)
            path = spec.full_path
            if spec.cardinality == "unary_unary":
                unary[path] = (spec.request_type, cast(_UnaryHandler, handler))
            elif spec.cardinality == "unary_stream":
                server_stream[path] = (spec.request_type, cast(_ServerStreamHandler, handler))
            elif spec.cardinality == "stream_unary":
                client_stream[path] = (spec.request_type, cast(_ClientStreamHandler, handler))
    return unary, server_stream, client_stream


_DEFAULT_HANDOFF_CLEANUP_TIMEOUT_S = 5.0
_DEFAULT_PUMP_MAX_PENDING_ITEMS = 256
_DEFAULT_PUMP_MAX_PENDING_BYTES = 32 * 1024 * 1024
_MAX_RECENT_UPLOAD_ROLLBACK_ENTRIES = 1024
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_MESSAGE_LENGTH_CHANNEL_KEYS: frozenset[str] = frozenset(
    {
        "grpc.max_receive_message_length",
        "grpc.max_send_message_length",
    }
)


def _normalize_extra_channel_args(
    extra_channel_args: Sequence[tuple[object, object]] | None,
) -> list[_ChannelArg]:
    """Validate and normalize extra gRPC channel arguments before passing to C++."""
    if extra_channel_args is None:
        return []
    if isinstance(extra_channel_args, (str, bytes)):
        raise ValueError("extra_channel_args must be a sequence of (str, int | str) pairs")
    normalized: list[_ChannelArg] = []
    for entry in extra_channel_args:
        if isinstance(entry, (str, bytes)) or not isinstance(entry, Sequence) or len(entry) != 2:
            raise ValueError(
                f"extra_channel_args entry must be a 2-tuple (key, value), got {entry!r}"
            )
        key, val = entry[0], entry[1]
        if not isinstance(key, str) or not key:
            raise ValueError(f"extra_channel_args key must be a non-empty str, got {key!r}")
        if key in _MESSAGE_LENGTH_CHANNEL_KEYS:
            continue
        if isinstance(val, bool):
            raise ValueError(
                f"extra_channel_args value for {key!r} must be int or str, not bool ({val!r})"
            )
        if isinstance(val, int):
            if val < _INT32_MIN or val > _INT32_MAX:
                raise ValueError(
                    f"extra_channel_args integer value for {key!r} out of 32-bit range: {val}"
                )
            normalized.append((key, int(val)))
        elif isinstance(val, str):
            normalized.append((key, val))
        else:
            raise ValueError(
                f"extra_channel_args value for {key!r} must be int or str, got {type(val).__name__}"
            )
    return normalized


def _normalize_event_method(method: str | bytes) -> str:
    """Decode an event method path safely so non-UTF-8 bytes never drop control batches."""
    if isinstance(method, str):
        return method
    return method.decode("utf-8", errors="replace")


class _PumpIntakeBudget:
    """Shared bounded in-flight budget between a C++ event pump thread and the asyncio loop."""

    def __init__(self, *, max_items: int, max_bytes: int) -> None:
        self._max_items = max(1, int(max_items))
        self._max_bytes = max(1, int(max_bytes))
        self._cond = threading.Condition()
        self._pending_items = 0
        self._pending_bytes = 0
        self._closed = False

    def wait_for_capacity(self, should_stop: Callable[[], bool]) -> bool:
        """Block the pump thread until in-flight callbacks drop below budget or shutdown begins."""
        with self._cond:
            while (
                not self._closed
                and not should_stop()
                and (
                    self._pending_items >= self._max_items or self._pending_bytes >= self._max_bytes
                )
            ):
                self._cond.wait(timeout=0.05)
            return not self._closed and not should_stop()

    def charge(self, items: int, nbytes: int) -> None:
        with self._cond:
            self._pending_items += items
            self._pending_bytes += nbytes

    def release(self, items: int, nbytes: int) -> None:
        with self._cond:
            self._pending_items = max(0, self._pending_items - items)
            self._pending_bytes = max(0, self._pending_bytes - nbytes)
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class NativeEngineTransport:
    """Drives the C++ ``NativeEngineGrpcServer`` from an asyncio loop.

    All gRPC network I/O, ``grpc.health.v1.Health``, non-probe ``ControlService.Health``,
    cached ``GetLoad``, backlog frame coalescing, and ``consumed_frame_seq`` backpressure run
    entirely on C++ gRPC Callback threads without holding the GIL.
    """

    def __init__(
        self,
        *,
        bind_address: str,
        session_servicer: object,
        control_servicer: object,
        blob_servicer: object,
        max_message_bytes: int = 64 * 1024 * 1024,
        max_receive_message_bytes: int | None = None,
        max_send_message_bytes: int | None = None,
        core_affinity: str | None = None,
        extra_channel_args: Sequence[tuple[object, object]] | None = None,
    ) -> None:
        mod = load_native_module()
        if mod is None:
            raise RuntimeError(
                "NativeEngineGrpcServer module is not compiled/available "
                "(build tensorrt_llm/executor/native or set TLLM_ENGINE_GRPC_NATIVE_SO)"
            )
        self._mod: _NativeModule = mod
        self._session = cast(_SessionServicerLike, session_servicer)
        self._control = cast(_ControlServicerLike, control_servicer)
        self._blob = blob_servicer

        affinity = (
            core_affinity if core_affinity is not None else os.getenv("TLLM_ENGINE_GRPC_CORES", "")
        )
        recv_bytes = (
            int(max_receive_message_bytes)
            if max_receive_message_bytes is not None
            else int(max_message_bytes)
        )
        send_bytes = (
            int(max_send_message_bytes) if max_send_message_bytes is not None else recv_bytes
        )
        normalized_channel_args = _normalize_extra_channel_args(extra_channel_args)
        if normalized_channel_args:
            cpp = mod.NativeEngineGrpcServer(
                bind_address, recv_bytes, affinity, send_bytes, normalized_channel_args
            )
        else:
            try:
                cpp = mod.NativeEngineGrpcServer(bind_address, recv_bytes, affinity, send_bytes)
            except TypeError:
                if send_bytes != recv_bytes:
                    raise
                cpp = mod.NativeEngineGrpcServer(bind_address, recv_bytes, affinity)
        self._cpp: _NativeCppServer | None = cpp
        self._cached_port = int(cpp.port)
        self._cached_coalesced_frame_count = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False
        self._draining = False
        self._stopping = False
        self._stopped = False
        self._start_failed = False
        self._stop_task: asyncio.Task[None] | None = None
        self._session_thread: threading.Thread | None = None
        self._control_thread: threading.Thread | None = None
        self._session_intake_budget = _PumpIntakeBudget(
            max_items=_DEFAULT_PUMP_MAX_PENDING_ITEMS,
            max_bytes=_DEFAULT_PUMP_MAX_PENDING_BYTES,
        )
        self._control_intake_budget = _PumpIntakeBudget(
            max_items=_DEFAULT_PUMP_MAX_PENDING_ITEMS,
            max_bytes=_DEFAULT_PUMP_MAX_PENDING_BYTES,
        )
        self._cleanup_timeout_s: float = _DEFAULT_HANDOFF_CLEANUP_TIMEOUT_S
        self._load_refresh_task: asyncio.Task[object] | None = None
        self._last_load_proto: ProtoMessage | None = None
        self._last_load_steady_ns: int = 0

        # Active stream state tracked on the asyncio loop
        self._session_streams: dict[
            int, tuple[_QueueAsyncIterator, _NativeServicerContext, asyncio.Task[object]]
        ] = {}
        self._server_streams: dict[int, tuple[_NativeServicerContext, asyncio.Task[object]]] = {}
        self._server_stream_writable_events: dict[int, asyncio.Event] = {}
        self._client_streams: dict[
            int, tuple[_QueueAsyncIterator, _NativeServicerContext, asyncio.Task[object]]
        ] = {}
        self._aborted_client_streams: set[int] = set()
        # Tracks UploadBlob header.session_id per active client-stream call_id (since BlobLocation
        # has no session_id field) so undelivered/late-cancelled uploads can release cleanly.
        self._client_stream_upload_sessions: dict[int, int] = {}
        self._unary_calls: dict[int, tuple[_NativeServicerContext, asyncio.Task[object]]] = {}
        # Bounded map of recently committed UploadBlob (call_id -> (session_id, blob_id)) so a
        # post-reply EVT_CALL_CANCELLED from C++ can still roll back an undelivered upload.
        self._recent_upload_commits: dict[int, tuple[int, int]] = {}
        self._cleanup_tasks: set[asyncio.Task[object]] = set()
        self._terminated = asyncio.Event()

        # Method dispatch tables derived directly from grpc_stubs service specs.
        (
            self._unary_handlers,
            self._server_stream_handlers,
            self._client_stream_handlers,
        ) = _build_dispatch_tables(
            (
                (grpc_stubs.CONTROL_SERVICE_METHODS, self._control),
                (grpc_stubs.BLOB_SERVICE_METHODS, self._blob),
            )
        )

    @property
    def port(self) -> int:
        cpp = self._cpp
        if cpp is None:
            return self._cached_port
        return int(cpp.port)

    @property
    def coalesced_frame_count(self) -> int:
        cpp = self._cpp
        if cpp is None:
            return self._cached_coalesced_frame_count
        return int(cpp.coalesced_frame_count)

    def begin_draining(self) -> None:
        """Close new session admission on the native bridge during graceful shutdown."""
        self._draining = True

    def _is_session_admission_closed(self) -> bool:
        if self._stopping or self._draining:
            return True
        is_draining_fn = getattr(self._session, "is_draining", None)
        if callable(is_draining_fn):
            try:
                return bool(is_draining_fn())
            except Exception as exc:
                logger.debug("session.is_draining() raised: %s", exc)
                return False
        return bool(getattr(self._session, "_draining", False))

    def set_health_state(
        self,
        health_state: int,
        message: str = "",
        transfer_backend: str = "",
        active_handoffs: int = 0,
        executor_ok: bool | None = None,
    ) -> None:
        cpp = self._cpp
        if cpp is None or self._stopped:
            return
        if executor_ok is None:
            cpp.set_health_state(
                int(health_state),
                str(message),
                str(transfer_backend),
                int(active_handoffs),
            )
        else:
            try:
                cpp.set_health_state(
                    int(health_state),
                    str(message),
                    str(transfer_backend),
                    int(active_handoffs),
                    bool(executor_ok),
                )
            except TypeError:
                cpp.set_health_state(
                    int(health_state),
                    str(message),
                    str(transfer_backend),
                    int(active_handoffs),
                )

    def set_load_snapshot(
        self, load_proto: ProtoMessage, *, _refresh_steady_ts: bool = True
    ) -> None:
        self._last_load_proto = load_proto
        if _refresh_steady_ts:
            self._last_load_steady_ns = time.monotonic_ns()
        cpp = self._cpp
        if cpp is None or self._stopped:
            return
        raw = load_proto.SerializeToString()
        try:
            cpp.set_load_snapshot(raw, _refresh_steady_ts)
        except TypeError:
            cpp.set_load_snapshot(raw)

    def sync_disagg_counters_to_load_snapshot(self) -> None:
        """Immediately reflect disagg_counters mutations in the cached C++ LoadInfo snapshot.

        Preserves off-GIL GetLoad serving while ensuring zero-latency visibility of
        accepted_aggregated / accepted_context_only / accepted_generation_only /
        context_done_emitted counters immediately after request acceptance or handoff.

        Never publishes a synthetic zeroed snapshot before the first real load refresh
        completes, and skips publishing once the last real refresh exceeds the C++ 2s
        staleness TTL so stale KV metrics are never masked by ongoing counter updates.
        """
        if self._stopped or self._last_load_proto is None:
            return
        now_steady_ns = time.monotonic_ns()
        if (
            self._last_load_steady_ns == 0
            or now_steady_ns < self._last_load_steady_ns
            or (now_steady_ns - self._last_load_steady_ns) >= 2_000_000_000
        ):
            # Last real GetLoad refresh is stale; clear the C++ fast-path cache so GetLoad
            # falls through to Python ControlService.GetLoad instead of serving stale KV data.
            cpp = self._cpp
            if cpp is not None:
                cpp.set_load_snapshot(b"")
            return
        load = pb.control_pb2.LoadInfo()
        load.CopyFrom(self._last_load_proto)
        load.inflight_handles = self._session.total_inflight_handles()
        load.dropped_rows = self._session.dropped_rows
        dc = self._session.disagg_counters
        if self._session.capabilities.disagg.transfer_backend or dc.has_activity():
            load.disagg.CopyFrom(dc.to_proto())
        self.set_load_snapshot(load, _refresh_steady_ts=False)

    async def start(self) -> None:
        if self._start_failed:
            raise RuntimeError("NativeEngineTransport cannot be restarted after a failed start")
        if self._stopping or self._stopped:
            return
        if self._started:
            raise RuntimeError("NativeEngineTransport has already been started")
        self._started = True
        self._loop = asyncio.get_running_loop()
        self._session_thread = threading.Thread(
            target=self._pump_session_events,
            name="engine-grpc-native-session-pump",
            daemon=True,
        )
        self._control_thread = threading.Thread(
            target=self._pump_control_events,
            name="engine-grpc-native-control-pump",
            daemon=True,
        )
        try:
            self._session_thread.start()
            self._control_thread.start()
            self._load_refresh_task = asyncio.create_task(self._refresh_load_snapshot_loop())
        except BaseException:
            self._started = False
            self._start_failed = True
            self._stopping = True
            self._stopped = True
            cpp = self._cpp
            if cpp is not None:
                try:
                    await self._run_on_dedicated_thread(
                        "engine-grpc-native-stop-rollback",
                        cpp.stop,
                        0.0,
                    )
                except Exception as stop_exc:
                    logger.debug("Native C++ stop during start() rollback failed: %s", stop_exc)
                self._cpp = None
            await self._teardown_started_workers()
            self._terminated.set()
            raise
        if self._stopping or self._stopped:
            await self._teardown_started_workers()

    @staticmethod
    async def _run_on_dedicated_thread(
        name: str,
        fn: Callable[..., object],
        *args: object,
    ) -> object:
        """Run a blocking shutdown/join call on a dedicated non-daemon thread outside the default pool.

        Avoids head-of-line deadlock if default ThreadPoolExecutor workers are busy with
        other blocking calls (including legacy blocking ``send_server_stream`` modules) while
        ``cpp.stop()`` or pump thread joins need to run.
        """
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[object] = loop.create_future()

        def _set_future_exception(captured: BaseException) -> None:
            if not fut.done():
                fut.set_exception(captured)

        def _set_future_result(value: object) -> None:
            if not fut.done():
                fut.set_result(value)

        def _worker() -> None:
            try:
                res = fn(*args)
            except BaseException as err:
                if not loop.is_closed():
                    try:
                        loop.call_soon_threadsafe(_set_future_exception, err)
                    except RuntimeError:
                        pass
            else:
                if not loop.is_closed():
                    try:
                        loop.call_soon_threadsafe(_set_future_result, res)
                    except RuntimeError:
                        pass

        t = threading.Thread(target=_worker, name=name, daemon=False)
        t.start()
        return await asyncio.shield(fut)

    async def _teardown_started_workers(self) -> None:
        """Tear down pump threads and refresh task if stop() raced with start()."""
        self._session_intake_budget.close()
        self._control_intake_budget.close()
        refresh_task = self._load_refresh_task
        self._load_refresh_task = None
        if refresh_task is not None:
            refresh_task.cancel()
            await asyncio.gather(refresh_task, return_exceptions=True)
        for thread_attr in ("_session_thread", "_control_thread"):
            t = getattr(self, thread_attr)
            if t is not None and t.is_alive():
                await self._run_on_dedicated_thread(
                    f"engine-grpc-join-{thread_attr.lstrip('_')}",
                    t.join,
                    2.0,
                )
            setattr(self, thread_attr, None)

    async def _refresh_load_snapshot_loop(self) -> None:
        """Periodically publish a C++ LoadInfo snapshot so GetLoad serves off-GIL."""
        dummy_ctx = _NativeServicerContext([])
        empty_req = pb.control_pb2.GetLoadRequest()
        while not self._stopped:
            try:
                load = await self._control.GetLoad(empty_req, dummy_ctx)
                if load is not None and not self._stopped:
                    self.set_load_snapshot(load)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("GetLoad snapshot refresh skipped: %s", exc)
            await asyncio.sleep(0.25)

    def _run_event_pump(
        self,
        take_events: Callable[[float], list[_RawEvent] | None],
        dispatch: Callable[[list[_RawEvent]], tuple[int, int] | None],
        label: str,
        *,
        drain_after_stop: bool,
        budget: _PumpIntakeBudget,
    ) -> None:
        assert self._loop is not None
        loop = self._loop
        while drain_after_stop or not self._stopped:
            if not self._stopped:
                if not budget.wait_for_capacity(lambda: self._stopped) and not drain_after_stop:
                    break
            try:
                batch = take_events(0.2)
            except Exception:
                if self._stopped:
                    break
                logger.exception("Native %s event pump error; continuing", label)
                time.sleep(0.05)
                continue
            if batch is None:
                break
            if batch:
                batch_items = len(batch)
                batch_bytes = sum(len(payload) for _k, _id, _m, payload, _meta in batch)
                budget.charge(batch_items, batch_bytes)

                def _accept_batch(
                    items_batch: list[_RawEvent] = batch,
                    n_items: int = batch_items,
                    n_bytes: int = batch_bytes,
                ) -> None:
                    transferred_items = 0
                    transferred_bytes = 0
                    try:
                        transferred = dispatch(items_batch)
                        if transferred is not None:
                            transferred_items, transferred_bytes = transferred
                    finally:
                        rem_items = max(0, n_items - transferred_items)
                        rem_bytes = max(0, n_bytes - transferred_bytes)
                        if rem_items > 0 or rem_bytes > 0:
                            budget.release(rem_items, rem_bytes)

                try:
                    loop.call_soon_threadsafe(_accept_batch)
                except RuntimeError:
                    budget.release(batch_items, batch_bytes)
                    break
            elif drain_after_stop and self._stopped:
                break

    def _pump_session_events(self) -> None:
        cpp = self._cpp
        if cpp is None:
            return
        self._run_event_pump(
            cpp.take_session_events,
            self._dispatch_session_events,
            "session",
            drain_after_stop=True,
            budget=self._session_intake_budget,
        )

    def _pump_control_events(self) -> None:
        cpp = self._cpp
        if cpp is None:
            return
        self._run_event_pump(
            cpp.take_control_events,
            self._dispatch_control_events,
            "control",
            drain_after_stop=False,
            budget=self._control_intake_budget,
        )

    def _get_release_undelivered_fn(
        self,
    ) -> Callable[[list[bytes]], Awaitable[object]] | None:
        fn = getattr(self._session, "release_undelivered_raw_messages", None)
        if callable(fn):
            return cast(Callable[[list[bytes]], Awaitable[object]], fn)
        return None

    def _create_release_undelivered_task(
        self, raw_messages: list[bytes]
    ) -> asyncio.Task[object] | None:
        release_fn = self._get_release_undelivered_fn()
        if not raw_messages or self._loop is None or release_fn is None:
            return None

        async def _release_one() -> None:
            try:
                await release_fn(raw_messages)
            except BaseException as exc:
                if not isinstance(exc, asyncio.CancelledError):
                    logger.debug("Failed to release C++ unsent handoffs: %s", exc)

        task: asyncio.Task[object] = self._loop.create_task(_release_one())
        self._cleanup_tasks.add(task)

        def _on_done(done_task: asyncio.Task[object]) -> None:
            self._cleanup_tasks.discard(done_task)
            if not done_task.cancelled():
                done_task.exception()

        task.add_done_callback(_on_done)
        return task

    def _schedule_release_undelivered_raw(self, raw_messages: list[bytes]) -> None:
        self._create_release_undelivered_task(raw_messages)

    @staticmethod
    def _register_stream_entry(
        registry: dict[int, _StreamEntryT],
        key: int,
        entry: _StreamEntryT,
        task: asyncio.Task[object],
        *,
        q_iter: _QueueAsyncIterator | None = None,
    ) -> _StreamEntryT:
        registry[key] = entry

        def _on_done(done_task: asyncio.Task[object]) -> None:
            if registry.get(key) is entry:
                registry.pop(key, None)
            if q_iter is not None:
                q_iter.clear_and_close()
            if not done_task.cancelled():
                done_task.exception()

        task.add_done_callback(_on_done)
        return entry

    def _register_session_stream(
        self,
        stream_id: int,
        q_iter: _QueueAsyncIterator,
        ctx: _NativeServicerContext,
        task: asyncio.Task[object],
    ) -> None:
        self._register_stream_entry(
            self._session_streams, stream_id, (q_iter, ctx, task), task, q_iter=q_iter
        )

    def _register_server_stream(
        self,
        call_id: int,
        ctx: _NativeServicerContext,
        task: asyncio.Task[object],
    ) -> None:
        self._register_stream_entry(self._server_streams, call_id, (ctx, task), task)

    def _register_client_stream(
        self,
        call_id: int,
        q_iter: _QueueAsyncIterator,
        ctx: _NativeServicerContext,
        task: asyncio.Task[object],
    ) -> tuple[_QueueAsyncIterator, _NativeServicerContext, asyncio.Task[object]]:
        return self._register_stream_entry(
            self._client_streams, call_id, (q_iter, ctx, task), task, q_iter=q_iter
        )

    def _register_unary_call(
        self,
        call_id: int,
        ctx: _NativeServicerContext,
        task: asyncio.Task[object],
    ) -> None:
        self._register_stream_entry(self._unary_calls, call_id, (ctx, task), task)

    def _rollback_upload_blob_response(self, resp: ProtoMessage, *, session_id: int = 0) -> None:
        """Release a blob committed by UploadBlob when the native call was already cancelled."""
        blob_loc = getattr(resp, "blob", None)
        if blob_loc is None:
            return
        blob_id = int(getattr(blob_loc, "blob_id", 0) or 0)
        resolved_session_id = int(session_id or 0)
        if resolved_session_id <= 0:
            resolved_session_id = int(getattr(blob_loc, "session_id", 0) or 0)
        if blob_id <= 0:
            return
        self._rollback_upload_blob_ids(resolved_session_id, blob_id)

    def _rollback_upload_blob_ids(self, session_id: int, blob_id: int) -> None:
        if blob_id <= 0:
            return
        store = getattr(self._blob, "store", None) or getattr(self._blob, "_store", None)
        if store is None:
            return
        if session_id > 0:
            release_fn = getattr(store, "release_blob_ids", None)
            if callable(release_fn):
                try:
                    release_fn(session_id, (blob_id,))
                    return
                except Exception as exc:
                    logger.debug(
                        "Failed to roll back undelivered UploadBlob blob_id=%s session_id=%s: %s",
                        blob_id,
                        session_id,
                        exc,
                    )
                    return
        release_any_fn = getattr(store, "_release_blob_id_any_session", None)
        if callable(release_any_fn):
            try:
                release_any_fn(blob_id)
            except Exception as exc:
                logger.debug(
                    "Failed to roll back undelivered UploadBlob blob_id=%s (any session): %s",
                    blob_id,
                    exc,
                )

    def _record_recent_upload_commit(
        self, call_id: int, resp: ProtoMessage, *, session_id: int = 0
    ) -> None:
        blob_loc = getattr(resp, "blob", None)
        if blob_loc is None:
            return
        blob_id = int(getattr(blob_loc, "blob_id", 0) or 0)
        resolved_session_id = int(session_id or 0)
        if resolved_session_id <= 0:
            resolved_session_id = int(getattr(blob_loc, "session_id", 0) or 0)
        if blob_id <= 0:
            return
        self._recent_upload_commits[call_id] = (resolved_session_id, blob_id)
        while len(self._recent_upload_commits) > _MAX_RECENT_UPLOAD_ROLLBACK_ENTRIES:
            oldest_key = next(iter(self._recent_upload_commits))
            self._recent_upload_commits.pop(oldest_key, None)

    def _finish_call_status(
        self,
        call_id: int,
        code: grpc.StatusCode,
        details: str,
        *,
        is_server_stream: bool,
    ) -> None:
        cpp = self._cpp
        if cpp is None:
            return
        code_int = _status_code_int(code)
        if is_server_stream:
            cpp.finish_server_stream(call_id, code_int, details)
        else:
            cpp.fail_call(call_id, code_int, details)

    def _parse_request(
        self,
        req_cls: type[ProtoMessage],
        payload: bytes,
        *,
        call_id: int,
        method: str,
        rpc_kind: str,
        is_server_stream: bool,
    ) -> ProtoMessage | None:
        req = req_cls()
        try:
            req.ParseFromString(payload)
            return req
        except Exception as exc:
            logger.warning(
                "Malformed %s request on %s call_id=%s: %s",
                rpc_kind,
                method,
                call_id,
                exc,
            )
            self._finish_call_status(
                call_id,
                grpc.StatusCode.INVALID_ARGUMENT,
                f"malformed request for {method}",
                is_server_stream=is_server_stream,
            )
            return None

    async def _finish_unary_reply(
        self,
        call_id: int,
        method: str,
        rpc_kind: str,
        ctx: _NativeServicerContext,
        invoke: Callable[[], Awaitable[ProtoMessage]],
    ) -> bool:
        try:
            resp = await invoke()
            upload_session_id = (
                self._client_stream_upload_sessions.get(call_id, 0)
                if rpc_kind == "client-stream"
                else 0
            )
            cpp = self._cpp
            if cpp is None:
                ctx._reply_committed = False
                if rpc_kind == "client-stream":
                    self._rollback_upload_blob_response(resp, session_id=upload_session_id)
                return False
            if ctx._code != grpc.StatusCode.OK:
                ctx._reply_committed = False
                cpp.fail_call(call_id, _status_code_int(ctx._code), ctx._details)
                return False
            raw_resp = resp.SerializeToString()
            reply_result = cpp.reply_unary(call_id, raw_resp)
            # Treat only an explicit False as undelivered (legacy stubs may return None).
            delivered = reply_result is not False
            ctx._reply_committed = delivered
            if rpc_kind == "client-stream":
                if not delivered:
                    ctx.mark_cancelled()
                    self._rollback_upload_blob_response(resp, session_id=upload_session_id)
                else:
                    self._record_recent_upload_commit(call_id, resp, session_id=upload_session_id)
            return delivered
        except _AbortRpc as exc:
            ctx._reply_committed = False
            self._finish_call_status(call_id, exc.code, exc.details, is_server_stream=False)
            return False
        except asyncio.CancelledError:
            ctx._reply_committed = False
            self._finish_call_status(
                call_id, grpc.StatusCode.CANCELLED, "cancelled", is_server_stream=False
            )
            return False
        except Exception as exc:
            ctx._reply_committed = False
            logger.exception("Native %s RPC %s failed", rpc_kind, method)
            self._finish_call_status(
                call_id, grpc.StatusCode.INTERNAL, str(exc), is_server_stream=False
            )
            return False
        finally:
            ctx._fire_done_callbacks()

    def _dispatch_session_events(self, batch: list[_RawEvent]) -> tuple[int, int]:
        assert self._loop is not None
        mod = self._mod
        unsent_evt_kind = getattr(mod, "EVT_SESSION_UNSENT_FRAME", None)
        unsent_batch: list[bytes] = []
        transferred_items = 0
        transferred_bytes = 0
        for kind, stream_id, _method, payload, metadata in batch:
            if unsent_evt_kind is not None and kind == unsent_evt_kind:
                if payload:
                    unsent_batch.append(bytes(payload))
                continue
            cpp = self._cpp
            if cpp is None or self._stopped:
                continue
            if kind == mod.EVT_SESSION_OPENED:
                if self._is_session_admission_closed():
                    cpp.finish_session(
                        stream_id,
                        _status_code_int(grpc.StatusCode.UNAVAILABLE),
                        "server shutting down",
                    )
                    continue
                q_iter = _QueueAsyncIterator(
                    self._loop,
                    on_release_budget=self._session_intake_budget.release,
                )
                ctx = _NativeServicerContext(metadata)
                task: asyncio.Task[object] = self._loop.create_task(
                    self._run_session_stream(stream_id, q_iter, ctx)
                )
                self._register_session_stream(stream_id, q_iter, ctx, task)
            elif kind == mod.EVT_SESSION_MESSAGE:
                entry = self._session_streams.get(stream_id)
                if entry is not None:
                    msg = pb.session_pb2.ClientMessage()
                    try:
                        msg.ParseFromString(payload)
                    except Exception as exc:
                        logger.warning(
                            "Malformed ClientMessage on native session stream_id=%s: %s",
                            stream_id,
                            exc,
                        )
                        q_iter, ctx, _task = entry
                        ctx.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                        ctx.set_details("malformed ClientMessage")
                        ctx.mark_cancelled()
                        q_iter.clear_and_close()
                        cpp.finish_session(
                            stream_id,
                            _status_code_int(grpc.StatusCode.INVALID_ARGUMENT),
                            "malformed ClientMessage",
                        )
                        continue
                    msg_bytes = len(payload)
                    if entry[0].push_on_loop(msg, budget_items=1, budget_bytes=msg_bytes):
                        transferred_items += 1
                        transferred_bytes += msg_bytes
            elif kind == mod.EVT_SESSION_CLIENT_EOF:
                entry = self._session_streams.get(stream_id)
                if entry is not None:
                    entry[0].close_threadsafe()
            elif kind == mod.EVT_SESSION_CANCELLED:
                entry = self._session_streams.get(stream_id)
                if entry is not None:
                    entry[1].mark_cancelled()
                    entry[0].close_threadsafe()
        if unsent_batch:
            self._schedule_release_undelivered_raw(unsent_batch)
        return transferred_items, transferred_bytes

    def _dispatch_control_events(self, batch: list[_RawEvent]) -> tuple[int, int]:
        assert self._loop is not None
        cpp = self._cpp
        if cpp is None or self._stopped:
            return 0, 0
        mod = self._mod
        writable_evt_kind = getattr(mod, "EVT_SERVER_STREAM_WRITABLE", None)
        transferred_items = 0
        transferred_bytes = 0
        for kind, call_id, raw_method, payload, metadata in batch:
            method = _normalize_event_method(raw_method)
            if kind == mod.EVT_UNARY_CALL:
                ctx = _NativeServicerContext(metadata)
                task: asyncio.Task[object] = self._loop.create_task(
                    self._run_unary(call_id, method, payload, ctx)
                )
                self._register_unary_call(call_id, ctx, task)
            elif kind == mod.EVT_SERVER_STREAM_OPEN:
                ctx = _NativeServicerContext(metadata)
                task = self._loop.create_task(
                    self._run_server_stream(call_id, method, payload, ctx)
                )
                self._register_server_stream(call_id, ctx, task)
            elif kind == mod.EVT_CLIENT_STREAM_MSG:
                if call_id in self._aborted_client_streams:
                    continue
                spec = self._client_stream_handlers.get(method)
                if spec is None:
                    self._aborted_client_streams.add(call_id)
                    cpp.fail_call(
                        call_id,
                        _status_code_int(grpc.StatusCode.UNIMPLEMENTED),
                        f"unknown method: {method}",
                    )
                    continue
                req = spec[0]()
                try:
                    req.ParseFromString(payload)
                except Exception as exc:
                    logger.warning(
                        "Malformed client-stream request on %s call_id=%s: %s",
                        method,
                        call_id,
                        exc,
                    )
                    self._aborted_client_streams.add(call_id)
                    existing = self._client_streams.get(call_id)
                    if existing is not None:
                        q_iter, ctx, existing_task = existing
                        ctx.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                        ctx.set_details(f"malformed request for {method}")
                        ctx.mark_cancelled()
                        q_iter.clear_and_close()
                        existing_task.cancel()
                    cpp.fail_call(
                        call_id,
                        _status_code_int(grpc.StatusCode.INVALID_ARGUMENT),
                        f"malformed request for {method}",
                    )
                    continue
                entry = self._client_streams.get(call_id)
                if entry is None:
                    q_iter = _QueueAsyncIterator(
                        self._loop,
                        on_release_budget=self._control_intake_budget.release,
                    )
                    ctx = _NativeServicerContext(metadata)
                    task = self._loop.create_task(
                        self._run_client_stream(call_id, method, q_iter, ctx)
                    )
                    entry = self._register_client_stream(call_id, q_iter, ctx, task)
                if call_id not in self._client_stream_upload_sessions:
                    which_payload = getattr(req, "WhichOneof", None)
                    if callable(which_payload) and which_payload("payload") == "header":
                        header_msg = getattr(req, "header", None)
                        header_sid = int(getattr(header_msg, "session_id", 0) or 0)
                        if header_sid > 0:
                            self._client_stream_upload_sessions[call_id] = header_sid
                msg_bytes = len(payload)
                if entry[0].push_on_loop(req, budget_items=1, budget_bytes=msg_bytes):
                    transferred_items += 1
                    transferred_bytes += msg_bytes
            elif kind == mod.EVT_CLIENT_STREAM_EOF:
                if call_id in self._aborted_client_streams:
                    self._aborted_client_streams.discard(call_id)
                    continue
                entry = self._client_streams.get(call_id)
                if entry is not None:
                    entry[0].close_threadsafe()
                else:
                    # Empty client stream (half-closed before any message): spawn the servicer
                    # with a closed iterator so it returns its exact RPC error instead of hanging.
                    q_iter = _QueueAsyncIterator(self._loop)
                    q_iter.close_threadsafe()
                    ctx = _NativeServicerContext(metadata)
                    task = self._loop.create_task(
                        self._run_client_stream(call_id, method, q_iter, ctx)
                    )
                    self._register_client_stream(call_id, q_iter, ctx, task)
            elif writable_evt_kind is not None and kind == writable_evt_kind:
                writable_ev = self._server_stream_writable_events.get(call_id)
                if writable_ev is not None:
                    writable_ev.set()
            elif kind == mod.EVT_CALL_CANCELLED:
                self._aborted_client_streams.discard(call_id)
                writable_ev = self._server_stream_writable_events.get(call_id)
                if writable_ev is not None:
                    writable_ev.set()
                s_entry = self._server_streams.get(call_id)
                if s_entry is not None:
                    s_entry[0].mark_cancelled()
                    if not s_entry[1].done():
                        s_entry[1].cancel()
                c_entry = self._client_streams.get(call_id)
                if c_entry is not None:
                    c_entry[1].mark_cancelled()
                    c_entry[0].close_threadsafe()
                    c_entry[2].cancel()
                u_entry = self._unary_calls.get(call_id)
                if u_entry is not None:
                    u_entry[0].mark_cancelled()
                committed_upload = self._recent_upload_commits.pop(call_id, None)
                if committed_upload is not None:
                    self._rollback_upload_blob_ids(committed_upload[0], committed_upload[1])
        return transferred_items, transferred_bytes

    def _finish_session_status(
        self, stream_id: int, code: grpc.StatusCode | int, details: str
    ) -> None:
        cpp = self._cpp
        if cpp is not None and not self._stopped:
            cpp.finish_session(stream_id, _status_code_int(code), details)

    async def _run_session_stream(
        self,
        stream_id: int,
        q_iter: _QueueAsyncIterator,
        ctx: _NativeServicerContext,
    ) -> None:
        unsent_raw: list[bytes] = []
        non_ok_close = False
        raw_stream_attr = getattr(self._session, "_stream_raw_envelopes", None)
        use_raw_envelopes = callable(raw_stream_attr)
        stream_gen: AsyncIterator[object]
        if use_raw_envelopes:
            raw_stream_fn = cast(
                Callable[
                    [AsyncIterator[ProtoMessage], _NativeServicerContext],
                    AsyncIterator[_RawEnvelopeLike],
                ],
                raw_stream_attr,
            )
            stream_gen = raw_stream_fn(q_iter, ctx)
        else:
            stream_gen = self._session.Stream(q_iter, ctx)
        stream_aclose = getattr(stream_gen, "aclose", None)
        try:
            async for out_msg in stream_gen:
                cpp = self._cpp
                accepted_limits: _SessionLimitsLike | None
                if use_raw_envelopes:
                    env = cast(_RawEnvelopeLike, out_msg)
                    raw = env.raw
                    is_frame = env.is_frame
                    is_notice = env.is_notice
                    is_dead = env.is_dead
                    accepted_limits = cast(_SessionLimitsLike | None, env.accepted_limits)
                else:
                    proto_msg = cast(ProtoMessage, out_msg)
                    which = proto_msg.WhichOneof("payload")
                    is_frame = which == "frame"
                    is_notice = which == "notice"
                    is_dead = is_notice and (
                        int(getattr(getattr(proto_msg, "notice"), "kind"))
                        == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                    )
                    accepted_limits = (
                        cast(_SessionLimitsLike, getattr(getattr(proto_msg, "accepted"), "limits"))
                        if which == "accepted"
                        else None
                    )
                    raw = proto_msg.SerializeToString()

                if cpp is None:
                    if is_frame:
                        unsent_raw.append(raw)
                    non_ok_close = True
                    ctx.mark_cancelled()
                    break
                if accepted_limits is not None:
                    cpp.configure_session(
                        stream_id,
                        int(accepted_limits.max_rows_per_frame)
                        if accepted_limits.max_rows_per_frame > 0
                        else 1024,
                        int(accepted_limits.max_frame_bytes)
                        if accepted_limits.max_frame_bytes > 0
                        else (16 * 1024 * 1024),
                        int(accepted_limits.merge_unconsumed_frames),
                        int(accepted_limits.merge_unconsumed_bytes),
                        int(accepted_limits.session_hard_unconsumed_bytes),
                        int(accepted_limits.session_stall_timeout_ms),
                    )
                ok = cpp.send_session_message(stream_id, raw, is_frame, is_notice, is_dead)
                if not ok:
                    if is_frame:
                        unsent_raw.append(raw)
                    non_ok_close = True
                    ctx.mark_cancelled()
                    break
            if callable(stream_aclose):
                await cast(Callable[[], Awaitable[object]], stream_aclose)()
                stream_aclose = None
            if ctx._code != grpc.StatusCode.OK:
                non_ok_close = True
                self._finish_session_status(stream_id, ctx._code, ctx._details)
            elif ctx.cancelled():
                non_ok_close = True
                self._finish_session_status(stream_id, grpc.StatusCode.CANCELLED, "cancelled")
            else:
                self._finish_session_status(stream_id, 0, "")
        except _AbortRpc as exc:
            non_ok_close = True
            self._finish_session_status(stream_id, exc.code, exc.details)
        except asyncio.CancelledError:
            non_ok_close = True
            self._finish_session_status(stream_id, grpc.StatusCode.CANCELLED, "cancelled")
        except Exception as exc:
            non_ok_close = True
            logger.exception("Native SessionService.Stream error on stream_id=%s", stream_id)
            self._finish_session_status(stream_id, grpc.StatusCode.INTERNAL, str(exc))
        finally:
            if callable(stream_aclose):
                try:
                    await cast(Callable[[], Awaitable[object]], stream_aclose)()
                except BaseException:
                    pass
            q_iter.clear_and_close()
            self._session_streams.pop(stream_id, None)
            # Only drain queued C++ outbox frames synchronously on non-OK / cancelled termination;
            # on clean Status::OK close, SessionReactor must finish flushing its in-flight outbox,
            # and any write that later fails before OnDone() is delivered via EVT_SESSION_UNSENT_FRAME.
            cpp = self._cpp
            if non_ok_close and cpp is not None:
                drain_fn = getattr(cpp, "drain_unsent_session_messages", None)
                if callable(drain_fn):
                    try:
                        cpp_unsent = cast(list[bytes], drain_fn(stream_id))
                        if cpp_unsent:
                            unsent_raw.extend(bytes(x) for x in cpp_unsent)
                    except Exception as exc:
                        logger.debug("drain_unsent_session_messages(%s) failed: %s", stream_id, exc)
            if unsent_raw and self._get_release_undelivered_fn() is not None:
                rel_task = self._create_release_undelivered_task(unsent_raw)
                if rel_task is not None and not self._stopping and not self._stopped:
                    wait_timeout = max(0.05, float(self._cleanup_timeout_s))
                    try:
                        await asyncio.wait_for(asyncio.shield(rel_task), timeout=wait_timeout)
                    except asyncio.TimeoutError:
                        logger.warning(
                            "Timed out waiting %.2fs for C++ unsent handoff release on stream_id=%s",
                            wait_timeout,
                            stream_id,
                        )
                    except BaseException as exc:
                        if not isinstance(exc, asyncio.CancelledError):
                            logger.debug(
                                "Failed to release C++ unsent handoffs for stream_id=%s: %s",
                                stream_id,
                                exc,
                            )

    async def _run_unary(
        self,
        call_id: int,
        method: str,
        payload: bytes,
        ctx_or_metadata: _NativeServicerContext | _EventMetadata,
    ) -> None:
        try:
            spec = self._unary_handlers.get(method)
            if spec is None:
                self._finish_call_status(
                    call_id,
                    grpc.StatusCode.UNIMPLEMENTED,
                    f"unknown method: {method}",
                    is_server_stream=False,
                )
                return
            req_cls, handler = spec
            req = self._parse_request(
                req_cls,
                payload,
                call_id=call_id,
                method=method,
                rpc_kind="unary",
                is_server_stream=False,
            )
            if req is None:
                return
            ctx = (
                ctx_or_metadata
                if isinstance(ctx_or_metadata, _NativeServicerContext)
                else _NativeServicerContext(ctx_or_metadata)
            )
            await self._finish_unary_reply(call_id, method, "unary", ctx, lambda: handler(req, ctx))
        finally:
            self._unary_calls.pop(call_id, None)

    async def _run_server_stream(
        self,
        call_id: int,
        method: str,
        payload: bytes,
        ctx: _NativeServicerContext,
    ) -> None:
        supports_nonblocking_send = (
            getattr(self._mod, "EVT_SERVER_STREAM_WRITABLE", None) is not None
        )
        writable_ev: asyncio.Event | None = None
        try:
            spec = self._server_stream_handlers.get(method)
            if spec is None:
                self._finish_call_status(
                    call_id,
                    grpc.StatusCode.UNIMPLEMENTED,
                    f"unknown method: {method}",
                    is_server_stream=True,
                )
                return
            req_cls, handler = spec
            req = self._parse_request(
                req_cls,
                payload,
                call_id=call_id,
                method=method,
                rpc_kind="server-stream",
                is_server_stream=True,
            )
            if req is None:
                return
            if supports_nonblocking_send:
                writable_ev = asyncio.Event()
                self._server_stream_writable_events[call_id] = writable_ev
                ctx._register_cancel_waiter(writable_ev)
            server_gen = handler(req, ctx)
            server_aclose = getattr(server_gen, "aclose", None)
            try:
                async for item in server_gen:
                    cpp = self._cpp
                    if cpp is None or self._stopped:
                        ctx.mark_cancelled()
                        break
                    raw_item = item.SerializeToString()
                    if writable_ev is not None:
                        stream_closed = False
                        while True:
                            cpp = self._cpp
                            if cpp is None or self._stopped or ctx.cancelled():
                                ctx.mark_cancelled()
                                stream_closed = True
                                break
                            writable_ev.clear()
                            res = cpp.send_server_stream(call_id, raw_item)
                            if isinstance(res, bool):
                                if res:
                                    break
                                ctx.mark_cancelled()
                                stream_closed = True
                                break
                            status_code = int(res)
                            if status_code == _SERVER_STREAM_SEND_QUEUED:
                                break
                            if status_code == _SERVER_STREAM_SEND_FULL:
                                await writable_ev.wait()
                                if self._stopped or ctx.cancelled():
                                    ctx.mark_cancelled()
                                    stream_closed = True
                                    break
                                continue
                            ctx.mark_cancelled()
                            stream_closed = True
                            break
                        if stream_closed:
                            break
                    else:
                        try:
                            sent = await asyncio.to_thread(
                                cpp.send_server_stream, call_id, raw_item
                            )
                        except asyncio.CancelledError:
                            self._finish_call_status(
                                call_id,
                                grpc.StatusCode.CANCELLED,
                                "cancelled",
                                is_server_stream=True,
                            )
                            raise
                        if not sent:
                            ctx.mark_cancelled()
                            break
            finally:
                if callable(server_aclose):
                    await cast(Callable[[], Awaitable[object]], server_aclose)()
            if ctx._code != grpc.StatusCode.OK:
                self._finish_call_status(call_id, ctx._code, ctx._details, is_server_stream=True)
            elif ctx.cancelled():
                self._finish_call_status(
                    call_id, grpc.StatusCode.CANCELLED, "cancelled", is_server_stream=True
                )
            else:
                cpp = self._cpp
                if cpp is not None:
                    cpp.finish_server_stream(call_id, 0, "")
        except _AbortRpc as exc:
            self._finish_call_status(call_id, exc.code, exc.details, is_server_stream=True)
        except asyncio.CancelledError:
            self._finish_call_status(
                call_id, grpc.StatusCode.CANCELLED, "cancelled", is_server_stream=True
            )
        except Exception as exc:
            logger.exception("Native server-stream RPC %s failed", method)
            self._finish_call_status(
                call_id, grpc.StatusCode.INTERNAL, str(exc), is_server_stream=True
            )
        finally:
            if writable_ev is not None:
                ctx._unregister_cancel_waiter(writable_ev)
                writable_ev.set()
            self._server_stream_writable_events.pop(call_id, None)
            self._server_streams.pop(call_id, None)

    async def _run_client_stream(
        self,
        call_id: int,
        method: str,
        q_iter: _QueueAsyncIterator,
        ctx: _NativeServicerContext,
    ) -> None:
        try:
            spec = self._client_stream_handlers.get(method)
            if spec is None:
                self._finish_call_status(
                    call_id,
                    grpc.StatusCode.UNIMPLEMENTED,
                    f"unknown method: {method}",
                    is_server_stream=False,
                )
                return
            _, handler = spec
            await self._finish_unary_reply(
                call_id, method, "client-stream", ctx, lambda: handler(q_iter, ctx)
            )
        finally:
            q_iter.clear_and_close()
            self._client_streams.pop(call_id, None)
            self._client_stream_upload_sessions.pop(call_id, None)

    def _has_pending_session_drain_work(self) -> bool:
        """Return True while any active session still has queued notices/outbox or in-flight work."""
        sessions = getattr(self._session, "_sessions", None)
        if not isinstance(sessions, dict):
            return False
        for sess in list(sessions.values()):
            if getattr(sess, "closed", False):
                continue
            if getattr(sess, "outbox", None) or getattr(sess, "inflight", None):
                return True
        return False

    async def _drain_sessions_before_stop(self, grace_s: float) -> float:
        """Allow active sessions to flush queued DRAINING notices and drain in-flight requests.

        Returns the remaining grace budget in seconds for ``cpp.stop(...)``.
        """
        grace_s = max(0.0, float(grace_s))
        if not self._session_streams:
            return grace_s

        # Yield a couple of turns so SessionService.Stream() wakes on outbox_event and pushes
        # queued SESSION_NOTICE_KIND_DRAINING notices into C++ before any cancellation runs.
        for _ in range(3):
            await asyncio.sleep(0)
            if not self._session_streams:
                return grace_s

        if grace_s <= 0.0:
            return 0.0

        # Reserve a small slice of the grace window for cpp.stop() to flush C++ outbox/FIN frames.
        cpp_reserve = min(0.25, grace_s * 0.25)
        drain_budget = max(0.0, grace_s - cpp_reserve)
        start_ts = time.monotonic()
        deadline = start_ts + drain_budget
        while self._session_streams:
            if not self._has_pending_session_drain_work():
                # Give Stream() one extra yield in case a notice was just popped/sent.
                await asyncio.sleep(0)
                if not self._has_pending_session_drain_work():
                    break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            await asyncio.sleep(min(0.01, remaining))

        elapsed = time.monotonic() - start_ts
        return max(0.0, grace_s - elapsed)

    async def stop(self, grace: float = 5.0) -> None:
        if self._terminated.is_set():
            return
        if self._stop_task is None:
            self._stopping = True
            self._stop_task = asyncio.create_task(self._stop_impl(float(grace)))
        await asyncio.shield(self._stop_task)

    async def _stop_impl(self, grace: float) -> None:
        if self._load_refresh_task is not None:
            self._load_refresh_task.cancel()
            await asyncio.gather(self._load_refresh_task, return_exceptions=True)
            self._load_refresh_task = None

        # Phase 1: Let active sessions flush queued DRAINING notices and drain in-flight requests
        # within the grace window BEFORE marking contexts cancelled or closing C++ slots.
        remaining_grace = await self._drain_sessions_before_stop(grace)

        # Phase 2: Stop accepting new dispatches and invoke C++ server shutdown first so C++
        # can flush any already-queued DRAINING/ENGINE_DEAD notices or tail frames without
        # Python overwriting the reactor's finish status with CANCELLED and stashing the outbox.
        self._stopped = True
        self._session_intake_budget.close()
        self._control_intake_budget.close()
        cpp = self._cpp
        if cpp is not None:
            await self._run_on_dedicated_thread(
                "engine-grpc-native-stop",
                cpp.stop,
                float(remaining_grace),
            )
            try:
                self._cached_port = int(cpp.port)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Caching native port after stop failed: %s", exc)
            try:
                self._cached_coalesced_frame_count = int(cpp.coalesced_frame_count)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Caching native coalesced_frame_count after stop failed: %s", exc)

        # Phase 3: Now cancel any remaining active Python stream contexts and close iterators
        # after C++ shutdown has completed (or timed out its grace deadline).
        for q_iter, ctx, _task in list(self._session_streams.values()):
            ctx.mark_cancelled()
            q_iter.clear_and_close()
        for q_iter, ctx, _task in list(self._client_streams.values()):
            ctx.mark_cancelled()
            q_iter.clear_and_close()
        for ctx, _task in list(self._server_streams.values()):
            ctx.mark_cancelled()
        for writable_ev in list(self._server_stream_writable_events.values()):
            writable_ev.set()
        for ctx, _task in list(self._unary_calls.values()):
            ctx.mark_cancelled()

        for pump_thread in (self._session_thread, self._control_thread):
            if pump_thread is not None and pump_thread.is_alive():
                await self._run_on_dedicated_thread(
                    "engine-grpc-native-pump-join",
                    pump_thread.join,
                    2.0,
                )

        cleanup_budget = max(0.05, float(self._cleanup_timeout_s))
        cleanup_deadline = time.monotonic() + cleanup_budget

        # Drain any trailing EVT_SESSION_UNSENT_FRAME events emitted during cpp.stop()
        # after the session pump exited (or when pump threads were not started in unit tests).
        release_fn = self._get_release_undelivered_fn()
        if cpp is not None:
            try:
                unsent_evt_kind = getattr(self._mod, "EVT_SESSION_UNSENT_FRAME", None)
                if unsent_evt_kind is not None:
                    while True:
                        trailing = cpp.take_session_events(0.0)
                        if not trailing:
                            break
                        raw_frames = [
                            bytes(payload)
                            for kind, _sid, _method, payload, _meta in trailing
                            if kind == unsent_evt_kind and payload
                        ]
                        if raw_frames and release_fn is not None:
                            rem = cleanup_deadline - time.monotonic()
                            if rem <= 0.0:
                                logger.warning(
                                    "NativeEngineTransport.stop() handoff cleanup budget (%.2fs) "
                                    "exhausted; skipping remaining trailing unsent-frame releases",
                                    cleanup_budget,
                                )
                                break
                            try:
                                await asyncio.wait_for(release_fn(raw_frames), timeout=rem)
                            except asyncio.TimeoutError:
                                logger.warning(
                                    "NativeEngineTransport.stop() timed out releasing trailing "
                                    "unsent handoffs after %.2fs",
                                    cleanup_budget,
                                )
                                break
                            except Exception as exc:
                                logger.debug(
                                    "Failed to release trailing unsent handoffs on stop: %s", exc
                                )
            except Exception as exc:
                logger.debug("Trailing session event drain on stop skipped: %s", exc)

        pending_tasks: list[asyncio.Task[object]] = (
            [task for _, _, task in self._session_streams.values()]
            + [task for _, task in self._server_streams.values()]
            + [task for _, _, task in self._client_streams.values()]
            + [task for _, task in self._unary_calls.values()]
        )
        for pending in pending_tasks:
            if not pending.done():
                pending.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        # Allow scheduled call_soon_threadsafe(_dispatch_session_events) unsent-frame callbacks to run.
        await asyncio.sleep(0)
        if self._cleanup_tasks:
            cleanup_snapshot = list(self._cleanup_tasks)
            rem = max(0.0, cleanup_deadline - time.monotonic())
            if rem > 0.0:
                _done, pending_cleanup = await asyncio.wait(cleanup_snapshot, timeout=rem)
            else:
                pending_cleanup = {t for t in cleanup_snapshot if not t.done()}
            if pending_cleanup:
                logger.warning(
                    "NativeEngineTransport.stop() cancelling %d stuck handoff cleanup task(s) "
                    "after %.2fs cleanup budget",
                    len(pending_cleanup),
                    cleanup_budget,
                )
                for stuck_task in pending_cleanup:
                    if not stuck_task.done():
                        stuck_task.cancel()
                await asyncio.wait(pending_cleanup, timeout=0.5)
            self._cleanup_tasks.clear()
        self._session_streams.clear()
        self._server_streams.clear()
        self._server_stream_writable_events.clear()
        self._client_streams.clear()
        self._aborted_client_streams.clear()
        self._client_stream_upload_sessions.clear()
        self._unary_calls.clear()
        self._recent_upload_commits.clear()
        self._cpp = None  # release nanobind server handle immediately so refcycles cannot leak it
        self._terminated.set()

    async def wait_for_termination(self) -> None:
        await self._terminated.wait()


__all__ = [
    "NativeEngineTransport",
    "is_native_available",
    "load_native_module",
]
