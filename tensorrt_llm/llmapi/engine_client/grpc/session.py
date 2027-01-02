# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent bidirectional SessionService.Stream client with event-loop batching and backpressure."""

from __future__ import annotations

import asyncio
import bisect
import collections
import dataclasses
import logging
import os
import socket
import time
from collections.abc import Callable, Sequence
from typing import Protocol, cast

import grpc
from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.llmapi.engine_client._error_policy import (
    PUBLIC_DECODE_ERROR_MESSAGE,
    PUBLIC_STARTUP_TIMEOUT_MESSAGE,
    format_engine_disconnected_message,
    format_startup_rpc_error_message,
)

from .capabilities import CapabilityCache
from .errors import (
    EngineClientError,
    EngineProtocolError,
    EngineRequestError,
    EngineStartupError,
    EngineValidationError,
    error_code_to_public_message,
    error_info_to_exception,
)
from .frame_decoder import _VALID_FINISHES, DecodedRow, FrameDecoder

__all__ = [
    "RequestStream",
    "SessionClient",
    "SessionState",
    "classify_disconnect_error",
    "retry_scope_for_phase",
]

logger = logging.getLogger(__name__)


def classify_disconnect_error(exc: BaseException | None) -> tuple[int, str]:
    """Classify a broken gRPC session stream into ``(ErrorCode, endpoint_free_public_msg)``.

    Args:
        exc: Exception that terminated the gRPC session stream, or ``None`` for EOF/clean close.

    Returns:
        Tuple of ``(trtllm.engine.v1.ErrorCode, public_message)`` without endpoint details.
    """
    if isinstance(exc, grpc.aio.AioRpcError):
        rpc_code = exc.code()
        rpc_detail = exc.details() or rpc_code.name
        rpc_detail_lower = rpc_detail.lower()
        if rpc_code == grpc.StatusCode.UNAVAILABLE and (
            "slow" in rpc_detail_lower
            or "consumer" in rpc_detail_lower
            or "stall" in rpc_detail_lower
        ):
            return (
                pb.common_pb2.ERROR_CODE_SLOW_CONSUMER,
                error_code_to_public_message(pb.common_pb2.ERROR_CODE_SLOW_CONSUMER),
            )
        return (
            pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
            format_engine_disconnected_message(rpc_code.name),
        )
    return (
        pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
        format_engine_disconnected_message(),
    )


_END_SENTINEL = object()
_GRPC_AIO_EOF = getattr(grpc.aio, "EOF", None)
_UINT64_MAX = (1 << 64) - 1
_DEFAULT_MAX_SUBMIT_BATCH = 256
_DEFAULT_MAX_SUBMIT_BYTES = 16 << 20  # 16 MiB fallback if server reports 0
_DEFAULT_PROGRESS_FRAMES = 8
_DEFAULT_PROGRESS_MS = 250
_DEFAULT_CHANNEL_MAX_SEND_BYTES = 64 << 20
_DEFAULT_MAX_QUEUED_ROWS = 16384


class _RejectedRequestProto(Protocol):
    """Typed structural view over ``common_pb2.RejectedRequest``."""

    handle: int
    error: ProtoMessage


class _SubmitAckProto(Protocol):
    """Typed structural view over ``common_pb2.SubmitAck``."""

    batch_seq: int
    rejected: Sequence[_RejectedRequestProto]


def retry_scope_for_phase(phase: int) -> int:
    """Return the protocol ``RetryScope`` for a disconnect or failure during ``phase``.

    Args:
        phase: ``trtllm.engine.v1.RequestPhase`` integer.

    Returns:
        ``trtllm.engine.v1.RetryScope`` integer matching ``contracts/engine/v1/common.proto``.
    """
    if phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
        return pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID
    if phase == pb.common_pb2.PHASE_GENERATION_ONLY:
        return pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
    return pb.common_pb2.RETRY_SCOPE_SAME_REQUEST


def _decode_server_message(
    msg: bytes | bytearray | memoryview | ProtoMessage,
) -> tuple[str | None, wire_codec.DecodedFrame | ProtoMessage | None, int | None]:
    """Decode raw wire bytes or a ProtoMessage ServerMessage into ``(kind, payload, wire_bytes)``."""
    if isinstance(msg, (bytes, bytearray, memoryview)):
        raw = msg if isinstance(msg, bytes) else bytes(msg)
        try:
            kind, payload = wire_codec.parse_server_message(raw)
        except (ValueError, DecodeError) as exc:
            raise EngineProtocolError(f"Malformed ServerMessage on session stream: {exc}") from exc
        return kind, payload, len(raw)
    kind = msg.WhichOneof("payload")
    if kind is None:
        return None, None, None
    return kind, getattr(msg, kind), None


@dataclasses.dataclass
class SessionState:
    """Negotiated session metadata from SessionAccepted."""

    session_id: int
    version_major: int
    version_minor: int
    limits: pb.session_pb2.SessionLimits
    host_clock_ns: int
    handshake_send_ns: int = 0
    handshake_recv_ns: int = 0
    draining: bool = False
    engine_dead: bool = False
    closed: bool = False


class RequestStream:
    """Async iterator yielding DecodedRow objects for a single submitted handle."""

    def __init__(
        self,
        session: SessionClient,
        handle: int,
        phase: int,
        *,
        max_queued_rows: int = _DEFAULT_MAX_QUEUED_ROWS,
    ) -> None:
        self._session = session
        self.handle = int(handle)
        self.phase = int(phase)
        self._max_queued_rows = max(1, int(max_queued_rows))
        self._queue: asyncio.Queue[DecodedRow | BaseException | object] = asyncio.Queue()
        self._accepted_future: asyncio.Future[None] | None = None
        self.sent = False
        self.accepted = False
        self.rejection_code: int | None = None
        self.done = False
        self._exhausted = False
        self.cancelled_by_client = False
        self._terminal_error: BaseException | None = None

    @property
    def max_queued_rows(self) -> int:
        return self._max_queued_rows

    async def wait_accepted(self) -> None:
        """Wait until SubmitAck confirms acceptance (or raises EngineRequestError if rejected)."""
        if self.accepted:
            return
        if self._terminal_error is not None:
            raise self._terminal_error
        if self.done:
            return
        if self._accepted_future is None or self._accepted_future.cancelled():
            self._accepted_future = asyncio.get_running_loop().create_future()
        try:
            await asyncio.shield(self._accepted_future)
        except asyncio.CancelledError:
            # The last waiter may leave before a rejection. Observe any later exception
            # without cancelling the shared future or changing what other waiters receive.
            self._accepted_future.add_done_callback(
                lambda future: None if future.cancelled() else future.exception()
            )
            raise

    def _mark_accepted(self) -> None:
        if not self.accepted:
            self.accepted = True
        if self._accepted_future is not None and not self._accepted_future.done():
            self._accepted_future.set_result(None)

    def _mark_rejected(self, exc: EngineRequestError) -> None:
        if self.done:
            return
        self.done = True
        self.rejection_code = int(exc.code)
        self._terminal_error = exc
        if self._accepted_future is not None and not self._accepted_future.done():
            self._accepted_future.set_exception(exc)
        self._queue.put_nowait(exc)

    def _push_row(self, row: DecodedRow) -> None:
        if not self.accepted:
            self._mark_accepted()
        if row.is_request_done:
            self.done = True
        self._queue.put_nowait(row)
        if row.is_request_done:
            self._queue.put_nowait(_END_SENTINEL)

    def _fail(self, exc: BaseException, *, clear_buffer: bool = False) -> None:
        if self.done:
            return
        self.done = True
        self._terminal_error = exc
        if self._accepted_future is not None and not self._accepted_future.done():
            self._accepted_future.set_exception(exc)
        if clear_buffer:
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
        self._queue.put_nowait(exc)

    def cancel(self, reason: int = pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED) -> None:
        """Request asynchronous cancellation via CancelBatch."""
        if self.done:
            return
        self.cancelled_by_client = True
        self._session.cancel(self.handle, reason=reason)

    def __aiter__(self) -> RequestStream:
        return self

    async def __anext__(self) -> DecodedRow:
        if self._exhausted:
            raise StopAsyncIteration
        if self.done and self._queue.empty():
            self._exhausted = True
            raise StopAsyncIteration
        item = await self._queue.get()
        if item is _END_SENTINEL:
            self._exhausted = True
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            self._exhausted = True
            raise item
        assert isinstance(item, DecodedRow)
        return item


class SessionClient:
    """Manages one persistent grpc.aio SessionService.Stream per frontend per engine instance.

    When provided, ``frame_sink(frame_seq, rows)`` receives validated ``wire_codec.FrameRow`` lists
    for in-flight handles and engine-fatal rows for retired handles. Rows bypass ``FrameDecoder``
    and per-request ``RequestStream`` queues. SubmitAck, iteration stats, in-flight lifecycle
    bookkeeping, and flow-control progress reporting remain active.
    """

    def __init__(
        self,
        channel: grpc.aio.Channel,
        *,
        endpoint: str = "",
        frontend_label: str | None = None,
        capabilities: CapabilityCache | None = None,
        tensor_delivery: Sequence[int] = (),
        max_inline_tensor_bytes: int = 0,
        want_iteration_stats: bool = False,
        accumulate_tokens: bool = True,
        channel_max_send_bytes: int = _DEFAULT_CHANNEL_MAX_SEND_BYTES,
        max_queued_rows: int = _DEFAULT_MAX_QUEUED_ROWS,
        on_notice: Callable[[ProtoMessage], None] | None = None,
        on_iteration_stats: Callable[[ProtoMessage], None] | None = None,
        on_disconnect: Callable[[BaseException | None], None] | None = None,
        frame_sink: Callable[[int, list[wire_codec.FrameRow]], None] | None = None,
        on_sink_error: Callable[[int, Exception], None] | None = None,
    ) -> None:
        self._channel = channel
        self._endpoint = endpoint
        self._stub = grpc_stubs.SessionServiceStub(channel, raw_stream_responses=True)
        self._frontend_label = frontend_label or f"{socket.gethostname()}:{os.getpid()}"
        self._capabilities = capabilities if capabilities is not None else CapabilityCache()
        self._accumulate_tokens = bool(accumulate_tokens)
        self._decoder = FrameDecoder(accumulate_tokens=self._accumulate_tokens)
        self._channel_max_send_bytes = max(4096, int(channel_max_send_bytes))
        self._max_queued_rows = max(1, int(max_queued_rows))
        self._tensor_delivery = list(tensor_delivery) or [pb.common_pb2.TENSOR_DELIVERY_INLINE]
        self._max_inline_tensor_bytes = int(max_inline_tensor_bytes)
        self._want_iteration_stats = bool(want_iteration_stats)
        self._on_notice = on_notice
        self._on_iteration_stats = on_iteration_stats
        self._on_disconnect = on_disconnect
        self._frame_sink = frame_sink
        self._on_sink_error = on_sink_error

        self._state: SessionState | None = None
        self._call: grpc.aio.StreamStreamCall | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._writer_task: asyncio.Task[None] | None = None
        self._progress_task: asyncio.Task[None] | None = None

        self._next_handle = 1
        self._used_handle_intervals: list[tuple[int, int]] = []
        self._inflight: dict[int, RequestStream] = {}
        self._pending_batches: collections.deque[tuple[int, list[int]]] = collections.deque()
        self._next_batch_seq = 1

        self._pending_submits: collections.deque[tuple[pb.request_pb2.Request, RequestStream]] = (
            collections.deque()
        )
        self._pending_cancels: collections.deque[tuple[int, int]] = collections.deque()
        self._pending_cancel_all: int | None = None
        self._flush_event: asyncio.Event | None = None
        self._flush_scheduled = False
        self._progress_wake_event: asyncio.Event | None = None

        self._local_consumed_frame_seq = 0
        self._last_reported_frame_seq = 0
        self._unreported_frame_bytes = 0
        self._last_progress_report_time = 0.0
        self._first_unreported_frame_time: float | None = None

        self._closing = False
        self._connected = False
        self._lifecycle_lock: asyncio.Lock = asyncio.Lock()
        self._last_error: BaseException | None = None
        self._iteration_stats_buffer: collections.deque[ProtoMessage] = collections.deque(
            maxlen=1024
        )

    @property
    def state(self) -> SessionState | None:
        return self._state

    @property
    def session_id(self) -> int:
        return self._state.session_id if self._state is not None else 0

    @property
    def limits(self) -> pb.session_pb2.SessionLimits | None:
        return self._state.limits if self._state is not None else None

    @property
    def capabilities(self) -> CapabilityCache:
        return self._capabilities

    @property
    def connected(self) -> bool:
        return self._connected and not self._closing

    @property
    def draining(self) -> bool:
        return bool(self._state and self._state.draining)

    @property
    def engine_dead(self) -> bool:
        return bool(self._state and self._state.engine_dead)

    @property
    def inflight_count(self) -> int:
        return len(self._inflight)

    @property
    def consumed_frame_seq(self) -> int:
        return self._local_consumed_frame_seq

    @property
    def reported_frame_seq(self) -> int:
        return self._last_reported_frame_seq

    def drain_iteration_stats(self) -> list[ProtoMessage]:
        """Drain buffered IterationStats received over the session stream."""
        out = list(self._iteration_stats_buffer)
        self._iteration_stats_buffer.clear()
        return out

    def _is_handle_used(self, handle: int) -> bool:
        h = int(handle)
        intervals = self._used_handle_intervals
        idx = bisect.bisect_right(intervals, (h, _UINT64_MAX))
        if idx == 0:
            return False
        start, end = intervals[idx - 1]
        return start <= h <= end

    def _record_used_handle(self, handle: int) -> None:
        h = int(handle)
        if h < 0 or h > _UINT64_MAX:
            return
        intervals = self._used_handle_intervals
        idx = bisect.bisect_right(intervals, (h, _UINT64_MAX))
        if idx > 0 and intervals[idx - 1][0] <= h <= intervals[idx - 1][1]:
            return
        merge_left = idx > 0 and intervals[idx - 1][1] + 1 == h
        merge_right = idx < len(intervals) and intervals[idx][0] - 1 == h
        if merge_left and merge_right:
            intervals[idx - 1] = (intervals[idx - 1][0], intervals[idx][1])
            del intervals[idx]
        elif merge_left:
            intervals[idx - 1] = (intervals[idx - 1][0], h)
        elif merge_right:
            intervals[idx] = (h, intervals[idx][1])
        else:
            intervals.insert(idx, (h, h))

    def allocate_handle(self) -> int:
        """Allocate a strictly monotonic, non-reusing uint64 handle for this session."""
        intervals = self._used_handle_intervals
        while self._next_handle <= _UINT64_MAX:
            idx = bisect.bisect_right(intervals, (self._next_handle, _UINT64_MAX))
            if idx > 0 and intervals[idx - 1][0] <= self._next_handle <= intervals[idx - 1][1]:
                self._next_handle = intervals[idx - 1][1] + 1
                continue
            if self._next_handle in self._inflight:
                self._next_handle += 1
                continue
            break
        if self._next_handle > _UINT64_MAX:
            raise EngineRequestError(
                pb.common_pb2.ERROR_CODE_INTERNAL,
                "Session uint64 handle space exhausted; reconnect session to reset handle range",
            )
        h = self._next_handle
        self._next_handle += 1
        return h

    def release_allocated_handle(self, handle: int) -> None:
        """Retire an allocated handle that was never submitted so the interval set can compact."""
        h = int(handle)
        if h <= 0 or h > _UINT64_MAX or h in self._inflight or self._is_handle_used(h):
            return
        self._record_used_handle(h)

    async def open(self, *, timeout: float = 30.0) -> SessionState:
        """Open bidirectional SessionService.Stream and complete SessionOpen/SessionAccepted."""
        async with self._lifecycle_lock:
            return await self._open_locked(timeout=timeout)

    async def _open_locked(self, *, timeout: float = 30.0) -> SessionState:
        if self._connected:
            assert self._state is not None
            return self._state

        for old_task in (self._progress_task, self._writer_task, self._reader_task):
            if old_task is not None and not old_task.done():
                old_task.cancel()
        self._progress_task = None
        self._writer_task = None
        self._reader_task = None
        if self._call is not None:
            try:
                self._call.cancel()
            except Exception:
                pass
            self._call = None

        self._closing = False
        self._last_error = None
        self._flush_event = asyncio.Event()
        self._flush_scheduled = False
        self._progress_wake_event = asyncio.Event()
        self._pending_submits.clear()
        self._pending_batches.clear()
        self._pending_cancels.clear()
        self._pending_cancel_all = None
        self._next_batch_seq = 1
        self._next_handle = 1
        self._used_handle_intervals.clear()
        self._local_consumed_frame_seq = 0
        self._last_reported_frame_seq = 0
        self._unreported_frame_bytes = 0
        self._first_unreported_frame_time = None
        self._last_progress_report_time = time.monotonic()
        self._iteration_stats_buffer.clear()
        self._decoder.clear_all()

        call = self._stub.Stream()
        self._call = call
        open_msg = pb.session_pb2.ClientMessage(
            open=pb.session_pb2.SessionOpen(
                version=pb.common_pb2.ProtocolVersion(
                    major=pb.PROTOCOL_MAJOR,
                    minor=pb.PROTOCOL_MINOR,
                ),
                frontend_label=self._frontend_label,
                want=pb.session_pb2.SessionPreferences(
                    tensor_delivery=self._tensor_delivery,
                    max_inline_tensor_bytes=self._max_inline_tensor_bytes,
                    want_iteration_stats=self._want_iteration_stats,
                ),
            )
        )
        handshake_ok = False
        handshake_send_ns = 0
        handshake_recv_ns = 0
        try:
            try:
                handshake_send_ns = time.monotonic_ns()
                await asyncio.wait_for(call.write(open_msg), timeout=timeout)
                first = await asyncio.wait_for(call.read(), timeout=timeout)
                handshake_recv_ns = time.monotonic_ns()
            except asyncio.TimeoutError as exc:
                logger.warning(
                    "SessionOpen handshake timed out after %.1fs for %s",
                    timeout,
                    self._endpoint,
                )
                raise EngineStartupError(
                    PUBLIC_STARTUP_TIMEOUT_MESSAGE,
                    fatal=False,
                ) from exc
            except grpc.aio.AioRpcError as exc:
                rpc_code = exc.code()
                logger.warning(
                    "SessionOpen failed for %s (%s): %s",
                    self._endpoint,
                    rpc_code.name,
                    exc.details() or rpc_code.name,
                )
                raise EngineStartupError(
                    format_startup_rpc_error_message(rpc_code.name),
                    fatal=(rpc_code == grpc.StatusCode.FAILED_PRECONDITION),
                ) from exc

            if first is _GRPC_AIO_EOF or first is None:
                raise EngineStartupError(
                    "SessionService.Stream closed before SessionAccepted",
                    fatal=False,
                )
            first_kind, first_payload, _ = _decode_server_message(first)
            if first_kind != "accepted" or not isinstance(first_payload, ProtoMessage):
                raise EngineProtocolError(
                    f"Expected SessionAccepted as first ServerMessage, got {first_kind!r}"
                )

            acc = cast("pb.session_pb2.SessionAccepted", first_payload)
            if acc.version.major != pb.PROTOCOL_MAJOR:
                raise EngineStartupError(
                    f"Protocol major version mismatch: client={pb.PROTOCOL_MAJOR}, "
                    f"engine={acc.version.major}"
                )

            self._capabilities.update(acc.capabilities)
            self._state = SessionState(
                session_id=int(acc.session_id),
                version_major=int(acc.version.major),
                version_minor=int(acc.version.minor),
                limits=acc.limits,
                host_clock_ns=int(acc.host_clock_ns),
                handshake_send_ns=handshake_send_ns,
                handshake_recv_ns=handshake_recv_ns,
            )
            self._connected = True
            self._writer_task = asyncio.create_task(
                self._writer_loop(), name="engine-session-writer"
            )
            self._reader_task = asyncio.create_task(
                self._reader_loop(), name="engine-session-reader"
            )
            self._progress_task = asyncio.create_task(
                self._progress_timer_loop(), name="engine-session-progress"
            )
            handshake_ok = True
            return self._state
        finally:
            if not handshake_ok:
                self._connected = False
                for task_attr in ("_progress_task", "_writer_task", "_reader_task"):
                    task = getattr(self, task_attr)
                    if task is not None and not task.done():
                        task.cancel()
                    setattr(self, task_attr, None)
                try:
                    call.cancel()
                except Exception:
                    pass
                if self._call is call:
                    self._call = None

    async def reconnect(
        self,
        *,
        channel: grpc.aio.Channel | None = None,
        timeout: float = 30.0,
        max_attempts: int = 3,
        backoff_s: float = 0.25,
    ) -> SessionState:
        """Close current broken stream and re-establish a fresh session handshake.

        Retries transient failures up to ``max_attempts`` times with linear backoff, but
        immediately re-raises ``EngineProtocolError`` and fatal ``EngineStartupError``
        without retrying (applies to direct callers with ``max_attempts > 1``; higher-level
        health-watcher retry loops remain governed by their own outer policy).
        """
        async with self._lifecycle_lock:
            await self._close_locked(cancel_inflight=False)
            if channel is not None:
                self._channel = channel
                self._stub = grpc_stubs.SessionServiceStub(channel, raw_stream_responses=True)
                self._decoder = FrameDecoder(accumulate_tokens=self._accumulate_tokens)

            last_exc: Exception | None = None
            for attempt in range(max(1, max_attempts)):
                try:
                    return await self._open_locked(timeout=timeout)
                except EngineProtocolError:
                    raise
                except EngineStartupError as exc:
                    if exc.fatal:
                        raise
                    last_exc = exc
                    if attempt + 1 < max_attempts:
                        await asyncio.sleep(backoff_s * (attempt + 1))
                except Exception as exc:
                    last_exc = exc
                    if attempt + 1 < max_attempts:
                        await asyncio.sleep(backoff_s * (attempt + 1))
            assert last_exc is not None
            raise last_exc

    async def close(self, *, cancel_inflight: bool = True) -> None:
        """Gracefully shut down the session stream, optionally sending CancelBatch(all=True)."""
        async with self._lifecycle_lock:
            await self._close_locked(cancel_inflight=cancel_inflight)

    async def _close_locked(self, *, cancel_inflight: bool = True) -> None:
        if (
            self._closing
            and not self._connected
            and self._call is None
            and self._progress_task is None
            and self._writer_task is None
            and self._reader_task is None
            and not self._inflight
        ):
            return
        self._closing = True

        if cancel_inflight and self._connected and self._call is not None and self._inflight:
            self._pending_cancel_all = pb.common_pb2.CANCEL_REASON_SHUTDOWN
            self._pending_cancels.clear()
        else:
            self._pending_cancel_all = None
            self._pending_cancels.clear()

        if self._flush_event is not None:
            self._flush_event.set()

        try:
            if self._writer_task is not None and not self._writer_task.done():
                await asyncio.wait({self._writer_task}, timeout=1.0)
            writer_done = self._writer_task is None or self._writer_task.done()
            self._connected = False
            if self._state is not None:
                self._state.closed = True
            if self._flush_event is not None:
                self._flush_event.set()
            if self._progress_wake_event is not None:
                self._progress_wake_event.set()

            if self._call is not None:
                if writer_done:
                    try:
                        await asyncio.wait_for(self._call.done_writing(), timeout=1.0)
                    except Exception:
                        pass
                elif self._writer_task is not None and not self._writer_task.done():
                    self._writer_task.cancel()
                try:
                    self._call.cancel()
                except Exception:
                    pass
                self._call = None

            bg_tasks = [
                t
                for t in (self._progress_task, self._writer_task, self._reader_task)
                if t is not None
            ]
            for t in bg_tasks:
                if not t.done():
                    t.cancel()
            if bg_tasks:
                done, _pending = await asyncio.wait(bg_tasks, timeout=2.0)
                for t in done:
                    if not t.cancelled():
                        t.exception()
            self._progress_task = None
            self._writer_task = None
            self._reader_task = None

            self._pending_cancels.clear()
            self._pending_cancel_all = None
            self._fail_all_inflight(pb.common_pb2.ERROR_CODE_ENGINE_DEAD, "Session stream closed")
        finally:
            self._connected = False
            if self._state is not None:
                self._state.closed = True
            if self._flush_event is not None:
                self._flush_event.set()
            if self._progress_wake_event is not None:
                self._progress_wake_event.set()
            for t in (self._progress_task, self._writer_task, self._reader_task):
                if t is not None:
                    if not t.done():
                        t.cancel()
                    elif not t.cancelled():
                        t.exception()
            self._progress_task = None
            self._writer_task = None
            self._reader_task = None
            if self._call is not None:
                try:
                    self._call.cancel()
                except Exception:
                    pass
                self._call = None
            self._pending_cancels.clear()
            self._pending_cancel_all = None
            self._fail_all_inflight(pb.common_pb2.ERROR_CODE_ENGINE_DEAD, "Session stream closed")
            self._decoder.clear_all()

    def submit(self, request: pb.request_pb2.Request, *, validate: bool = True) -> RequestStream:
        """Enqueue a Request for same-event-loop-turn SubmitBatch submission."""
        phase = int(request.phase)
        if not self._connected or self._closing or self._state is None:
            raise EngineRequestError(
                pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                "Session is not connected",
                retry_scope=retry_scope_for_phase(phase),
            )
        if self._state.engine_dead:
            raise EngineRequestError(
                pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                "Engine reported ENGINE_DEAD",
                retry_scope=retry_scope_for_phase(phase),
                engine_fatal=True,
            )
        if self._state.draining:
            raise EngineRequestError(
                pb.common_pb2.ERROR_CODE_DRAINING,
                "Engine is draining and not accepting new requests",
                retry_scope=retry_scope_for_phase(phase),
            )

        req_copy = pb.request_pb2.Request()
        req_copy.CopyFrom(request)

        auto_allocated = False
        if not req_copy.HasField("handle"):
            h = self.allocate_handle()
            req_copy.handle = h
            auto_allocated = True
        else:
            h = int(req_copy.handle)
            if h < 0 or h > _UINT64_MAX:
                raise EngineValidationError(
                    f"Request handle {h} is outside valid uint64 range [0, {_UINT64_MAX}]",
                    field="handle",
                )
            if h in self._inflight or self._is_handle_used(h):
                raise EngineRequestError(
                    pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE,
                    f"Handle {h} has already been used in this session",
                )

        try:
            if validate:
                max_req_bytes = (
                    int(self._state.limits.max_request_bytes) if self._state.limits else 0
                )
                self._capabilities.validate_request(req_copy, max_request_bytes=max_req_bytes)
            max_submit_bytes = self._max_submit_bytes()
            max_msg_bytes = self._channel_max_send_bytes
            probe_sb = pb.session_pb2.SubmitBatch(
                requests=[req_copy],
                consumed_frame_seq=max(self._local_consumed_frame_seq, (1 << 63) - 1),
            )
            single_sb_size = probe_sb.ByteSize()
            if max_submit_bytes > 0 and single_sb_size > max_submit_bytes:
                raise EngineValidationError(
                    f"Single request SubmitBatch size {single_sb_size} exceeds session limit "
                    f"max_submit_bytes={max_submit_bytes}"
                )
            single_msg_size = pb.session_pb2.ClientMessage(submit_batch=probe_sb).ByteSize()
            if single_msg_size > max_msg_bytes:
                raise EngineValidationError(
                    f"Single request ClientMessage size {single_msg_size} exceeds channel limit "
                    f"channel_max_send_bytes={max_msg_bytes}"
                )
        except BaseException:
            if auto_allocated:
                self.release_allocated_handle(h)
            raise

        if auto_allocated:
            request.handle = h

        self._record_used_handle(h)
        if (
            self._frame_sink is None
            and req_copy.HasField("sampling")
            and (
                req_copy.sampling.use_beam_search
                or int(req_copy.sampling.beam_width) > 1
                or bool(req_copy.sampling.beam_width_array)
            )
        ):
            self._decoder.register_beam_handle(h)
        stream = RequestStream(self, h, int(req_copy.phase), max_queued_rows=self._max_queued_rows)
        self._inflight[h] = stream
        self._pending_submits.append((req_copy, stream))
        self._schedule_flush()
        return stream

    def cancel(
        self,
        handle: int,
        *,
        reason: int = pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
    ) -> None:
        if not self._connected or self._closing:
            return
        self._pending_cancels.append((int(handle), int(reason)))
        self._schedule_flush()

    def cancel_all(self, *, reason: int = pb.common_pb2.CANCEL_REASON_SHUTDOWN) -> None:
        if not self._connected or self._closing:
            return
        self._pending_cancel_all = int(reason)
        self._schedule_flush()

    def _schedule_flush(self) -> None:
        if self._flush_scheduled or self._flush_event is None:
            return
        self._flush_scheduled = True
        asyncio.get_running_loop().call_soon(self._trigger_flush_event)

    def _trigger_flush_event(self) -> None:
        self._flush_scheduled = False
        if self._flush_event is not None:
            self._flush_event.set()

    def _commit_consumed_seq_for_piggyback(self, seq: int) -> None:
        if seq > self._last_reported_frame_seq:
            self._last_reported_frame_seq = seq
            if seq >= self._local_consumed_frame_seq:
                self._unreported_frame_bytes = 0
                self._first_unreported_frame_time = None
            self._last_progress_report_time = time.monotonic()

    def _take_consumed_seq_for_piggyback(self) -> int:
        seq = self._local_consumed_frame_seq
        self._commit_consumed_seq_for_piggyback(seq)
        return seq

    def _max_submit_batch(self) -> int:
        if self._state and self._state.limits and self._state.limits.max_submit_batch > 0:
            return int(self._state.limits.max_submit_batch)
        return _DEFAULT_MAX_SUBMIT_BATCH

    def _max_submit_bytes(self) -> int:
        if self._state and self._state.limits and self._state.limits.max_submit_bytes > 0:
            return int(self._state.limits.max_submit_bytes)
        return _DEFAULT_MAX_SUBMIT_BYTES

    def _progress_interval_ms(self) -> int:
        limits = self._state.limits if self._state else None
        if limits is not None:
            stall_ms = int(limits.session_stall_timeout_ms)
            prog_ms = int(limits.progress_interval_ms)
            if stall_ms > 0:
                if prog_ms <= 0 or prog_ms >= stall_ms:
                    return max(1, stall_ms // 4)
                return prog_ms
            if prog_ms > 0:
                return prog_ms
        return _DEFAULT_PROGRESS_MS

    def _needs_standalone_progress(self) -> bool:
        if self._local_consumed_frame_seq <= self._last_reported_frame_seq:
            return False
        limits = self._state.limits if self._state else None
        interval_frames = (
            int(limits.progress_interval_frames)
            if (limits and limits.progress_interval_frames > 0)
            else _DEFAULT_PROGRESS_FRAMES
        )
        if self._local_consumed_frame_seq - self._last_reported_frame_seq >= interval_frames:
            return True
        byte_thresholds: list[int] = []
        if limits:
            if limits.session_soft_unconsumed_bytes > 0:
                byte_thresholds.append(max(1, int(limits.session_soft_unconsumed_bytes) // 4))
            if limits.merge_unconsumed_bytes > 0:
                byte_thresholds.append(max(1, int(limits.merge_unconsumed_bytes) // 2))
        if byte_thresholds and self._unreported_frame_bytes >= min(byte_thresholds):
            return True
        anchor = (
            self._first_unreported_frame_time
            if self._first_unreported_frame_time is not None
            else self._last_progress_report_time
        )
        return (time.monotonic() - anchor) * 1000.0 >= self._progress_interval_ms()

    def _fail_single_inflight(
        self, handle: int, stream: RequestStream, code: int, message: str
    ) -> None:
        h = int(handle)
        self._inflight.pop(h, None)
        self._decoder.clear_handle(h)
        stream._mark_rejected(EngineRequestError(code=code, message=message))

    def _cancel_unsent_submits(
        self,
        *,
        cancel_all_reason: int | None = None,
        handles_to_cancel: dict[int, int] | None = None,
    ) -> set[int]:
        """Short-circuit cancels for requests still queued locally in ``_pending_submits``.

        Prevents ``_writer_loop`` from emitting ``CancelBatch`` on the wire ahead of an unsent
        ``SubmitBatch`` (the engine ignores cancels for unknown handles per session.proto:154).
        Returns the subset of handles that were cancelled locally and need not be sent on the wire.
        """
        if not self._pending_submits:
            return set()
        locally_cancelled: set[int] = set()
        sink_cancel_rows: list[wire_codec.FrameRow] = []
        remaining: collections.deque[tuple[pb.request_pb2.Request, RequestStream]] = (
            collections.deque()
        )
        while self._pending_submits:
            req, stream = self._pending_submits.popleft()
            h = int(req.handle)
            if cancel_all_reason is not None or (
                handles_to_cancel is not None and h in handles_to_cancel
            ):
                locally_cancelled.add(h)
                stream.cancelled_by_client = True
                self._inflight.pop(h, None)
                self._decoder.clear_handle(h)
                num_seq = max(1, int(req.sampling.num_sequences))
                if self._frame_sink is not None:
                    stream._mark_accepted()
                    stream.done = True
                for seq in range(num_seq):
                    flags = wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_SEQ_FINAL
                    if seq == num_seq - 1:
                        flags |= wire_codec.ROW_FLAG_REQUEST_DONE
                    if self._frame_sink is not None:
                        sink_cancel_rows.append(
                            wire_codec.FrameRow(
                                handle=h,
                                seq=seq,
                                tokens=[],
                                finish=pb.common_pb2.FINISH_REASON_CANCELLED,
                                row_flags=flags,
                            )
                        )
                        continue
                    stream._push_row(
                        DecodedRow(
                            frame_seq=self._local_consumed_frame_seq,
                            iter_first=0,
                            iter_last=0,
                            handle=h,
                            seq=seq,
                            tokens=[],
                            replace_from=wire_codec.NO_REPLACE_FROM,
                            all_token_ids=[],
                            finish=pb.common_pb2.FINISH_REASON_CANCELLED,
                            row_flags=flags,
                            stop_index=wire_codec.NO_STOP_INDEX,
                            cum_logprob=None,
                            decoding_iter=0,
                            cached_tokens=0,
                        )
                    )
            else:
                remaining.append((req, stream))
        self._pending_submits = remaining
        if sink_cancel_rows and self._frame_sink is not None:
            self._invoke_frame_sink(self._local_consumed_frame_seq, sink_cancel_rows)
        return locally_cancelled

    async def _flush_pending_cancels(self) -> bool:
        if self._call is None or (self._pending_cancel_all is None and not self._pending_cancels):
            return False
        if self._pending_cancel_all is not None:
            all_reason = self._pending_cancel_all
            self._pending_cancel_all = None
            self._pending_cancels.clear()
            self._cancel_unsent_submits(cancel_all_reason=all_reason)
            consumed = self._take_consumed_seq_for_piggyback()
            cb = pb.session_pb2.CancelBatch(
                all=True,
                all_reason=all_reason,
                consumed_frame_seq=consumed,
            )
            await self._call.write(pb.session_pb2.ClientMessage(cancel_batch=cb))
            return True

        raw_cancels: list[tuple[int, int]] = []
        handle_map: dict[int, int] = {}
        while self._pending_cancels:
            h, r = self._pending_cancels.popleft()
            raw_cancels.append((h, r))
            handle_map[h] = r
        locally_cancelled = self._cancel_unsent_submits(handles_to_cancel=handle_map)
        items = [
            pb.session_pb2.CancelItem(handle=h, reason=r)
            for h, r in raw_cancels
            if h not in locally_cancelled
        ]
        if not items:
            return False
        consumed = self._take_consumed_seq_for_piggyback()
        cb = pb.session_pb2.CancelBatch(cancels=items, consumed_frame_seq=consumed)
        await self._call.write(pb.session_pb2.ClientMessage(cancel_batch=cb))
        return True

    async def _writer_loop(self) -> None:
        assert self._flush_event is not None
        try:
            while self._connected:
                if not self._closing:
                    await self._flush_event.wait()
                    self._flush_event.clear()
                if not self._connected or self._call is None:
                    break
                if self._closing:
                    if self._pending_cancel_all is not None:
                        all_reason = self._pending_cancel_all
                        self._pending_cancel_all = None
                        self._pending_cancels.clear()
                        cb = pb.session_pb2.CancelBatch(
                            all=True,
                            all_reason=all_reason,
                            consumed_frame_seq=self._take_consumed_seq_for_piggyback(),
                        )
                        await self._call.write(pb.session_pb2.ClientMessage(cancel_batch=cb))
                    break

                wrote_any = False
                max_batch = self._max_submit_batch()
                max_submit_bytes = self._max_submit_bytes()
                max_msg_bytes = self._channel_max_send_bytes

                while self._pending_submits and not self._closing:
                    if await self._flush_pending_cancels():
                        wrote_any = True
                    if self._closing or not self._connected or self._call is None:
                        break
                    if not self._pending_submits:
                        break

                    batch_reqs: list[pb.request_pb2.Request] = []
                    batch_handles: list[int] = []
                    cur_bytes = 16
                    while self._pending_submits and len(batch_reqs) < max_batch:
                        req, stream = self._pending_submits[0]
                        rbytes = req.ByteSize() + 8
                        if not batch_reqs:
                            single_sb = pb.session_pb2.SubmitBatch(
                                requests=[req],
                                consumed_frame_seq=self._local_consumed_frame_seq,
                            )
                            single_sb_size = single_sb.ByteSize()
                            if max_submit_bytes > 0 and single_sb_size > max_submit_bytes:
                                self._pending_submits.popleft()
                                self._fail_single_inflight(
                                    int(req.handle),
                                    stream,
                                    pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                                    f"Single request SubmitBatch size {single_sb_size} exceeds "
                                    f"max_submit_bytes={max_submit_bytes}",
                                )
                                continue
                            single_msg_size = pb.session_pb2.ClientMessage(
                                submit_batch=single_sb
                            ).ByteSize()
                            if single_msg_size > max_msg_bytes:
                                self._pending_submits.popleft()
                                self._fail_single_inflight(
                                    int(req.handle),
                                    stream,
                                    pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                                    f"Single request ClientMessage size {single_msg_size} exceeds "
                                    f"channel_max_send_bytes={max_msg_bytes}",
                                )
                                continue
                        elif (max_submit_bytes > 0 and cur_bytes + rbytes > max_submit_bytes) or (
                            cur_bytes + rbytes > max_msg_bytes
                        ):
                            break
                        self._pending_submits.popleft()
                        batch_reqs.append(req)
                        batch_handles.append(int(req.handle))
                        cur_bytes += rbytes

                    if not batch_reqs:
                        continue

                    peek_consumed = self._local_consumed_frame_seq
                    sb = pb.session_pb2.SubmitBatch(
                        requests=batch_reqs,
                        consumed_frame_seq=peek_consumed,
                    )
                    sb_size = sb.ByteSize()
                    final_msg = pb.session_pb2.ClientMessage(submit_batch=sb)
                    msg_size = final_msg.ByteSize()
                    while len(batch_reqs) > 1 and (
                        (max_submit_bytes > 0 and sb_size > max_submit_bytes)
                        or msg_size > max_msg_bytes
                    ):
                        extra_req = batch_reqs.pop()
                        extra_h = batch_handles.pop()
                        extra_stream = self._inflight.get(extra_h)
                        if extra_stream is not None:
                            self._pending_submits.appendleft((extra_req, extra_stream))
                        sb = pb.session_pb2.SubmitBatch(
                            requests=batch_reqs,
                            consumed_frame_seq=peek_consumed,
                        )
                        sb_size = sb.ByteSize()
                        final_msg = pb.session_pb2.ClientMessage(submit_batch=sb)
                        msg_size = final_msg.ByteSize()
                    if (max_submit_bytes > 0 and sb_size > max_submit_bytes) or (
                        msg_size > max_msg_bytes
                    ):
                        only_req = batch_reqs[0]
                        only_stream = self._inflight.get(int(only_req.handle))
                        if only_stream is not None:
                            if max_submit_bytes > 0 and sb_size > max_submit_bytes:
                                err_msg = (
                                    f"Single request SubmitBatch size {sb_size} exceeds "
                                    f"max_submit_bytes={max_submit_bytes}"
                                )
                            else:
                                err_msg = (
                                    f"Single request ClientMessage size {msg_size} exceeds "
                                    f"channel_max_send_bytes={max_msg_bytes}"
                                )
                            self._fail_single_inflight(
                                int(only_req.handle),
                                only_stream,
                                pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                                err_msg,
                            )
                        continue

                    # All size checks passed; commit the exact piggybacked progress that was sized.
                    self._commit_consumed_seq_for_piggyback(peek_consumed)

                    batch_seq = self._next_batch_seq
                    self._next_batch_seq += 1
                    for batch_handle in batch_handles:
                        if (batch_stream := self._inflight.get(batch_handle)) is not None:
                            batch_stream.sent = True
                    self._pending_batches.append((batch_seq, batch_handles))
                    await self._call.write(final_msg)
                    wrote_any = True

                if not self._closing and await self._flush_pending_cancels():
                    wrote_any = True

                if self._closing:
                    continue

                if not wrote_any and self._needs_standalone_progress():
                    consumed = self._take_consumed_seq_for_piggyback()
                    await self._call.write(
                        pb.session_pb2.ClientMessage(
                            progress=pb.session_pb2.Progress(consumed_frame_seq=consumed)
                        )
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("SessionClient writer loop ended with error: %r", exc)
            if not self._closing:
                self._handle_stream_broken(exc)

    async def _progress_timer_loop(self) -> None:
        try:
            while self._connected and not self._closing:
                interval_s = max(0.001, self._progress_interval_ms() / 1000.0)
                if self._local_consumed_frame_seq > self._last_reported_frame_seq:
                    anchor = (
                        self._first_unreported_frame_time
                        if self._first_unreported_frame_time is not None
                        else self._last_progress_report_time
                    )
                    remaining_s = (anchor + interval_s) - time.monotonic()
                    if remaining_s <= 0.0:
                        if self._needs_standalone_progress() and self._flush_event is not None:
                            self._flush_event.set()
                        await asyncio.sleep(min(0.001, interval_s))
                        continue
                    sleep_s = max(0.001, min(remaining_s, interval_s / 2.0))
                    await asyncio.sleep(sleep_s)
                else:
                    wake = self._progress_wake_event
                    if wake is not None:
                        wake.clear()
                        if self._local_consumed_frame_seq > self._last_reported_frame_seq:
                            continue
                        try:
                            await asyncio.wait_for(wake.wait(), timeout=interval_s)
                        except asyncio.TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(max(0.001, interval_s / 2.0))
                if self._needs_standalone_progress() and self._flush_event is not None:
                    self._flush_event.set()
        except asyncio.CancelledError:
            raise

    async def _reader_loop(self) -> None:
        assert self._call is not None
        try:
            while self._connected and not self._closing:
                msg = await self._call.read()
                if msg is _GRPC_AIO_EOF or msg is None:
                    if not self._closing:
                        self._handle_stream_broken(None)
                    return
                self._dispatch_server_message(msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self._closing:
                self._handle_stream_broken(exc)

    def _dispatch_server_message(self, msg: bytes | bytearray | memoryview | ProtoMessage) -> None:
        kind, payload, wire_bytes = _decode_server_message(msg)
        if kind is None or payload is None:
            return
        if kind == "frame":
            if not isinstance(payload, (ProtoMessage, wire_codec.DecodedFrame)):
                raise EngineProtocolError(f"Unexpected frame payload type: {type(payload)!r}")
            self._apply_frame(
                cast("pb.output_pb2.Frame | wire_codec.DecodedFrame", payload),
                wire_bytes=wire_bytes,
            )
            return
        if kind == "accepted":
            raise EngineProtocolError("Duplicate SessionAccepted received on open stream")
        if not isinstance(payload, ProtoMessage):
            raise EngineProtocolError(
                f"Unexpected ServerMessage({kind}) payload type: {type(payload)!r}"
            )
        if kind == "submit_ack":
            self._apply_submit_ack(payload)
        elif kind == "notice":
            self._apply_notice(cast("pb.session_pb2.SessionNotice", payload))
        elif kind == "iteration_stats":
            self._apply_iteration_stats(payload)

    def _apply_submit_ack(self, ack: ProtoMessage) -> None:
        # Per common.proto, SubmitAcks correspond one-to-one in arrival order to SubmitBatch
        # messages (with batch_seq starting at 1). Non-conforming engines that emit batch_seq=0
        # are tolerated under the same one-to-one FIFO rule: pop the head pending batch, reject
        # any explicitly named handles (logging a warning if any rejected handle is outside the
        # head batch), and leave remaining pending batches aligned for subsequent acks.
        ack_msg = cast(_SubmitAckProto, ack)
        rejected_by_handle: dict[int, ProtoMessage] = {
            int(rej.handle): rej.error for rej in ack_msg.rejected
        }
        batch_handles: list[int] | None = None
        if self._pending_batches:
            expected_seq, handles = self._pending_batches[0]
            if ack_msg.batch_seq in (expected_seq, 0):
                self._pending_batches.popleft()
                batch_handles = handles
            elif ack_msg.batch_seq > expected_seq:
                for idx, (bseq, bhandles) in enumerate(self._pending_batches):
                    if bseq == ack_msg.batch_seq:
                        # Drain skipped older batches (accepted without explicit ack) to avoid leaks.
                        for _ in range(idx):
                            _skipped_seq, skipped_handles = self._pending_batches.popleft()
                            for sh in skipped_handles:
                                sstream = self._inflight.get(sh)
                                if sstream is not None and sh not in rejected_by_handle:
                                    sstream._mark_accepted()
                        self._pending_batches.popleft()
                        batch_handles = bhandles
                        break

        if batch_handles is not None:
            for handle in batch_handles:
                stream = self._inflight.get(handle)
                if stream is None:
                    continue
                err_info = rejected_by_handle.pop(handle, None)
                if err_info is not None:
                    self._inflight.pop(handle, None)
                    self._decoder.clear_handle(handle)
                    stream._mark_rejected(
                        error_info_to_exception(
                            err_info,
                            target=self._endpoint,
                            phase=stream.phase,
                            accepted=False,
                        )
                    )
                else:
                    stream._mark_accepted()

        if rejected_by_handle:
            extra_handles = sorted(rejected_by_handle)
            preview = extra_handles[:16]
            logger.warning(
                "SubmitAck(batch_seq=%d) rejected %d handle(s) outside matched batch: %s%s",
                int(ack_msg.batch_seq),
                len(extra_handles),
                preview,
                "..." if len(extra_handles) > len(preview) else "",
            )
            for handle, err_info in rejected_by_handle.items():
                stream = self._inflight.pop(handle, None)
                self._decoder.clear_handle(handle)
                if stream is not None:
                    stream._mark_rejected(
                        error_info_to_exception(
                            err_info,
                            target=self._endpoint,
                            phase=stream.phase,
                            accepted=False,
                        )
                    )

    def _fail_inflight_decode_error(
        self, handle: int, *, raw_row_flags: int, exc: Exception
    ) -> None:
        h = int(handle)
        stream = self._inflight.pop(h, None)
        self._decoder.clear_handle(h)
        if stream is None:
            return
        if not (raw_row_flags & wire_codec.ROW_FLAG_REQUEST_DONE):
            self.cancel(h, reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
        detail = str(exc) or repr(exc)
        logger.warning(
            "Isolating per-row decode failure from %s for handle=%d: %s",
            self._endpoint,
            h,
            detail,
        )
        stream._fail(
            EngineRequestError(
                pb.common_pb2.ERROR_CODE_INTERNAL,
                PUBLIC_DECODE_ERROR_MESSAGE,
                retry_scope=retry_scope_for_phase(stream.phase),
            )
        )

    def abort_inflight_handle(
        self,
        handle: int,
        *,
        reason: int = pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
        send_cancel: bool = True,
    ) -> None:
        """Drop ``handle`` from in-flight tracking (used by frame_sink consumers on decode failure)."""
        h = int(handle)
        was_unsent = False
        if self._pending_submits:
            remaining: collections.deque[tuple[pb.request_pb2.Request, RequestStream]] = (
                collections.deque()
            )
            while self._pending_submits:
                req, pending_stream = self._pending_submits.popleft()
                if int(req.handle) == h:
                    was_unsent = True
                    continue
                remaining.append((req, pending_stream))
            self._pending_submits = remaining
        stream = self._inflight.pop(h, None)
        self._decoder.clear_handle(h)
        if stream is not None:
            stream.done = True
            if stream._accepted_future is not None and not stream._accepted_future.done():
                stream._accepted_future.set_result(None)
        if send_cancel and not was_unsent:
            self.cancel(h, reason=reason)

    def _invoke_frame_sink(self, frame_seq: int, rows: list[wire_codec.FrameRow]) -> None:
        assert self._frame_sink is not None
        try:
            self._frame_sink(frame_seq, rows)
        except Exception as exc:
            logger.exception("SessionClient frame_sink raised on frame_seq=%d", frame_seq)
            handle_flags: dict[int, int] = {}
            for row in rows:
                h = int(row.handle)
                handle_flags[h] = handle_flags.get(h, 0) | int(row.row_flags)
            for h, combined_flags in handle_flags.items():
                self._fail_inflight_decode_error(h, raw_row_flags=combined_flags, exc=exc)
                if self._on_sink_error is not None:
                    try:
                        self._on_sink_error(h, exc)
                    except Exception as cb_exc:
                        logger.warning("on_sink_error callback failed for handle=%d: %r", h, cb_exc)

    def _forward_rows_to_sink(self, frame_seq: int, raw_rows: list[wire_codec.FrameRow]) -> None:
        assert self._frame_sink is not None
        kept_rows: list[wire_codec.FrameRow] = []
        completed_handles: dict[int, tuple[RequestStream, bool]] = {}
        for raw_row in raw_rows:
            handle = int(raw_row.handle)
            stream = self._inflight.get(handle)
            if stream is None or handle in completed_handles:
                # The sink must see engine-wide failures even after the request has retired.
                extra = raw_row.extra
                if (
                    isinstance(extra, pb.output_pb2.RowExtra)
                    and extra.HasField("error")
                    and extra.error.engine_fatal
                ):
                    kept_rows.append(raw_row)
                continue
            raw_request_done = bool(int(raw_row.row_flags) & wire_codec.ROW_FLAG_REQUEST_DONE)
            if not stream.accepted:
                stream._mark_accepted()
            finish_code = int(raw_row.finish)
            is_err = (
                finish_code == pb.common_pb2.FINISH_REASON_ERROR
                or finish_code not in _VALID_FINISHES
            )
            if is_err or raw_request_done:
                completed_handles[handle] = (stream, is_err and not raw_request_done)
            kept_rows.append(raw_row)
        if not kept_rows:
            return
        self._invoke_frame_sink(frame_seq, kept_rows)
        for handle, (stream, need_cancel) in completed_handles.items():
            if self._inflight.get(handle) is stream:
                self._inflight.pop(handle, None)
                stream.done = True
                if need_cancel:
                    self.cancel(handle, reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)

    def _apply_frame(
        self,
        frame: pb.output_pb2.Frame | wire_codec.DecodedFrame,
        *,
        wire_bytes: int | None = None,
    ) -> None:
        for ack in frame.acks:
            self._apply_submit_ack(ack)

        if isinstance(frame, wire_codec.DecodedFrame):
            raw_rows = frame.rows
            emit_time_ns = int(frame.emit_time_ns)
        else:
            try:
                raw_rows = wire_codec.decode_frame(frame)
            except ValueError as exc:
                raise EngineProtocolError(
                    f"Invalid columnar Frame(seq={frame.frame_seq}): {exc}"
                ) from exc
            emit_time_ns = int(frame.emit_time_ns)

        frame_seq = int(frame.frame_seq)
        iter_first = int(frame.iter_first)
        iter_last = int(frame.iter_last)

        if self._frame_sink is not None:
            self._forward_rows_to_sink(frame_seq, raw_rows)
            raw_rows = []

        for raw_row in raw_rows:
            handle = int(raw_row.handle)
            if handle not in self._inflight:
                self._decoder.clear_handle(handle)
                continue
            single_row_frame = wire_codec.DecodedFrame(
                frame_seq=frame_seq,
                iter_first=iter_first,
                iter_last=iter_last,
                emit_time_ns=emit_time_ns,
                rows=[raw_row],
                acks=[],
                iteration_stats=[],
                lora_set_changed=[],
            )
            try:
                decoded_rows = self._decoder.decode(single_row_frame, active_handles=self._inflight)
            except (ValueError, DecodeError, EngineClientError, RuntimeError) as exc:
                self._fail_inflight_decode_error(
                    handle, raw_row_flags=int(raw_row.row_flags), exc=exc
                )
                continue
            if not decoded_rows:
                continue
            row = decoded_rows[0]
            stream = self._inflight.get(row.handle)
            if stream is None:
                self._decoder.clear_handle(row.handle)
                continue
            raw_request_done = bool(int(raw_row.row_flags) & wire_codec.ROW_FLAG_REQUEST_DONE)
            if row.finish == pb.common_pb2.FINISH_REASON_ERROR:
                self._inflight.pop(row.handle, None)
                self._decoder.clear_handle(row.handle)
                if not raw_request_done:
                    self.cancel(row.handle, reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
                exc = (
                    error_info_to_exception(
                        row.error,
                        target=self._endpoint,
                        phase=stream.phase,
                        accepted=True,
                    )
                    if row.error is not None
                    else EngineRequestError(
                        pb.common_pb2.ERROR_CODE_INTERNAL,
                        "Engine returned FINISH_REASON_ERROR without ErrorInfo",
                        retry_scope=retry_scope_for_phase(stream.phase),
                    )
                )
                stream._fail(exc)
                continue
            if stream._queue.qsize() >= stream.max_queued_rows:
                self._inflight.pop(row.handle, None)
                self._decoder.clear_handle(row.handle)
                if not raw_request_done:
                    self.cancel(row.handle, reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
                logger.warning(
                    "Cancelling handle=%d after exceeding per-request queue limit (%d rows)",
                    row.handle,
                    stream.max_queued_rows,
                )
                stream._fail(
                    EngineRequestError(
                        pb.common_pb2.ERROR_CODE_SLOW_CONSUMER,
                        f"Request output buffer exceeded limit of {stream.max_queued_rows} queued rows",
                        retry_scope=retry_scope_for_phase(stream.phase),
                    ),
                    clear_buffer=True,
                )
                continue
            if row.is_request_done:
                self._inflight.pop(row.handle, None)
            stream._push_row(row)

        for stat in frame.iteration_stats:
            self._apply_iteration_stats(stat)

        if frame_seq > self._local_consumed_frame_seq:
            self._local_consumed_frame_seq = frame_seq
            if self._first_unreported_frame_time is None:
                self._first_unreported_frame_time = time.monotonic()
                if self._progress_wake_event is not None:
                    self._progress_wake_event.set()
            frame_bytes = (
                max(0, int(wire_bytes))
                if wire_bytes is not None
                else (0 if isinstance(frame, wire_codec.DecodedFrame) else frame.ByteSize())
            )
            self._unreported_frame_bytes += frame_bytes
            if self._needs_standalone_progress() and self._flush_event is not None:
                self._flush_event.set()

    def _apply_notice(self, notice: pb.session_pb2.SessionNotice) -> None:
        kind = int(notice.kind)
        if kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING:
            if self._state is not None:
                self._state.draining = True
        elif kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD:
            if self._state is not None:
                self._state.engine_dead = True
            logger.error("Session received ENGINE_DEAD notice: %s", notice.message)
            self._fail_all_inflight(
                pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                "Engine reported ENGINE_DEAD",
                engine_fatal=True,
            )
        elif kind == pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED:
            if notice.HasField("capabilities"):
                self._capabilities.update(notice.capabilities)
        if self._on_notice is not None:
            try:
                self._on_notice(notice)
            except Exception as exc:
                logger.warning("on_notice callback failed: %r", exc)

    def _apply_iteration_stats(self, stat: ProtoMessage) -> None:
        self._iteration_stats_buffer.append(stat)
        if self._on_iteration_stats is not None:
            try:
                self._on_iteration_stats(stat)
            except Exception as exc:
                logger.warning("on_iteration_stats callback failed: %r", exc)

    def _handle_stream_broken(self, exc: BaseException | None) -> None:
        was_connected = self._connected
        if not was_connected:
            return
        self._connected = False
        self._last_error = exc
        if self._state is not None:
            self._state.closed = True

        if self._call is not None:
            try:
                self._call.cancel()
            except Exception:
                pass
            self._call = None

        if isinstance(exc, grpc.aio.AioRpcError):
            rpc_code = exc.code()
            logger.warning(
                "Session stream to %s broken (%s): %s",
                self._endpoint,
                rpc_code.name,
                exc.details() or rpc_code.name,
            )
        elif exc is not None:
            logger.warning("Session stream to %s broken with exception: %r", self._endpoint, exc)

        err_code, detail = classify_disconnect_error(exc)
        self._fail_all_inflight(err_code, detail, engine_fatal=False)
        if self._flush_event is not None:
            self._flush_event.set()
        if self._progress_wake_event is not None:
            self._progress_wake_event.set()
        if self._on_disconnect is not None:
            try:
                self._on_disconnect(exc)
            except Exception as cb_exc:
                logger.warning("on_disconnect callback failed: %r", cb_exc)

    def _fail_all_inflight(self, code: int, message: str, *, engine_fatal: bool = False) -> None:
        while self._pending_submits:
            _req, stream = self._pending_submits.popleft()
            self._inflight.setdefault(stream.handle, stream)
        self._pending_batches.clear()
        self._pending_cancels.clear()
        self._pending_cancel_all = None

        for handle, stream in list(self._inflight.items()):
            self._inflight.pop(handle, None)
            self._decoder.clear_handle(handle)
            stream._fail(
                EngineRequestError(
                    code=code,
                    message=message,
                    retry_scope=retry_scope_for_phase(stream.phase),
                    engine_fatal=engine_fatal,
                )
            )
