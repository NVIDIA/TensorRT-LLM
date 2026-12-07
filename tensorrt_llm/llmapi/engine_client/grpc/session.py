# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent bidirectional SessionService.Stream client with event-loop batching and backpressure."""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import logging
import os
import socket
import time
from collections.abc import Callable, Sequence

import grpc
from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec

from .blobs import BlobClient
from .capabilities import CapabilityCache
from .errors import (
    EngineClientError,
    EngineProtocolError,
    EngineRequestError,
    EngineStartupError,
    error_info_to_exception,
    redact_addresses,
)
from .frame_decoder import DecodedRow, FrameDecoder

__all__ = [
    "RequestStream",
    "SessionClient",
    "SessionState",
]

logger = logging.getLogger(__name__)

_END_SENTINEL = object()
_DEFAULT_MAX_SUBMIT_BATCH = 256
_DEFAULT_MAX_SUBMIT_BYTES = 16 << 20  # 16 MiB fallback if server reports 0
_DEFAULT_PROGRESS_FRAMES = 8
_DEFAULT_PROGRESS_MS = 250


def _retry_scope_for_phase(phase: int) -> int:
    """Return phase-aware RetryScope per common.proto RetryScope rules."""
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


def _row_extra_has_remote_blobs(extra: ProtoMessage) -> bool:
    """Return True if *extra* references any remote blob, SHM, or CUDA IPC output resource."""
    if extra.HasField("prompt_info"):
        pi = extra.prompt_info
        if pi.HasField("prompt_logprobs") and pi.prompt_logprobs.WhichOneof("payload_ref") in (
            "blob",
            "shm",
        ):
            return True
        for t in pi.tensors:
            if t.HasField("ref") and t.ref.WhichOneof("location") in ("blob", "shm", "cuda_ipc"):
                return True
    for t in extra.tensors:
        if t.HasField("ref") and t.ref.WhichOneof("location") in ("blob", "shm", "cuda_ipc"):
            return True
    if extra.HasField("final_info"):
        fi = extra.final_info
        if fi.HasField("time_breakdown") and fi.time_breakdown.WhichOneof("payload_ref") in (
            "blob",
            "shm",
        ):
            return True
        for t in fi.tensors:
            if t.HasField("ref") and t.ref.WhichOneof("location") in ("blob", "shm", "cuda_ipc"):
                return True
    return False


@dataclasses.dataclass
class SessionState:
    """Negotiated session metadata from SessionAccepted."""

    session_id: int
    version_major: int
    version_minor: int
    limits: ProtoMessage
    host_clock_ns: int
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
    ) -> None:
        self._session = session
        self.handle = int(handle)
        self.phase = int(phase)
        self._queue: asyncio.Queue[DecodedRow | BaseException | object] = asyncio.Queue()
        self._accepted_future: asyncio.Future[None] | None = None
        self.accepted = False
        self.done = False
        self.cancelled_by_client = False
        self._terminal_error: BaseException | None = None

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
        await self._accepted_future

    def _mark_accepted(self) -> None:
        if not self.accepted:
            self.accepted = True
        if self._accepted_future is not None and not self._accepted_future.done():
            self._accepted_future.set_result(None)

    def _mark_rejected(self, exc: EngineRequestError) -> None:
        if self.done:
            return
        self.done = True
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

    def _fail(self, exc: BaseException) -> None:
        if self.done:
            return
        self.done = True
        self._terminal_error = exc
        if self._accepted_future is not None and not self._accepted_future.done():
            self._accepted_future.set_exception(exc)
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
        if self._terminal_error is not None and self._queue.empty():
            raise StopAsyncIteration
        item = await self._queue.get()
        if item is _END_SENTINEL:
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            raise item
        assert isinstance(item, DecodedRow)
        return item


class SessionClient:
    """Manages one persistent grpc.aio SessionService.Stream per frontend per engine instance.

    Features:
    - Handshake: SessionOpen(v1.1) -> SessionAccepted(session_id, capabilities, limits, host_clock_ns).
    - Strictly monotonic non-reusing handle allocation across session lifetime.
    - Same-event-loop-turn SubmitBatch coalescing (zero artificial timer delay), respecting
      limits.max_submit_batch and limits.max_submit_bytes, piggybacking consumed_frame_seq.
    - O1 ordering: SubmitAck (standalone or Frame.acks[]) applied before Frame rows; rejected
      handles immediately wake awaiters with typed EngineRequestError.
    - Frame decoding via FrameDecoder + handle routing + SessionNotice / IterationStats / LoraSetChanged.
    - CancelBatch (single/batch handles or all) with CancelReason and piggybacked consumed_frame_seq.
    - Progress reporting on any of the three SES-09 triggers: frame count, bytes, or timer fallback
      (clamping progress_interval_ms >= session_stall_timeout_ms per session.proto).
    - Stream-loss handling: synthesizes phase-aware ENGINE_DEAD / SLOW_CONSUMER errors for all
      inflight handles, supports health-aware reconnect.
    """

    def __init__(
        self,
        channel: grpc.aio.Channel,
        *,
        endpoint: str = "",
        frontend_label: str | None = None,
        capabilities: CapabilityCache | None = None,
        blob_client: BlobClient | None = None,
        tensor_delivery: Sequence[int] = (),
        max_inline_tensor_bytes: int = 0,
        want_iteration_stats: bool = False,
        on_notice: Callable[[ProtoMessage], None] | None = None,
        on_iteration_stats: Callable[[ProtoMessage], None] | None = None,
        on_lora_set_changed: Callable[[ProtoMessage], None] | None = None,
        on_disconnect: Callable[[BaseException | None], None] | None = None,
        resolve_tensors: bool = True,
    ) -> None:
        self._channel = channel
        self._endpoint = endpoint
        self._stub = grpc_stubs.SessionServiceStub(channel, raw_stream_responses=True)
        self._frontend_label = frontend_label or f"{socket.gethostname()}:{os.getpid()}"
        self._capabilities = capabilities if capabilities is not None else CapabilityCache()
        self._blob_client = blob_client if blob_client is not None else BlobClient(channel)
        self._decoder = FrameDecoder(self._blob_client)
        self._tensor_delivery = list(tensor_delivery) or [
            pb.common_pb2.TENSOR_DELIVERY_INLINE,
            pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
        ]
        self._max_inline_tensor_bytes = int(max_inline_tensor_bytes)
        self._want_iteration_stats = bool(want_iteration_stats)
        self._on_notice = on_notice
        self._on_iteration_stats = on_iteration_stats
        self._on_lora_set_changed = on_lora_set_changed
        self._on_disconnect = on_disconnect
        self._resolve_tensors = bool(resolve_tensors)

        self._state: SessionState | None = None
        self._call: grpc.aio.StreamStreamCall | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._writer_task: asyncio.Task[None] | None = None
        self._progress_task: asyncio.Task[None] | None = None

        self._next_handle = 1
        # O(1)-memory handle tracking for monotonic runs (same pattern as PR-1 K17):
        # all positive handles in [1, _contiguous_used_max] are recorded without storing
        # them in a set, while out-of-order handles above the watermark stay in a sparse set
        # until gaps close.
        self._has_zero_handle = False
        self._contiguous_used_max = 0
        self._used_handles_above: set[int] = set()
        self._inflight: dict[int, RequestStream] = {}
        # Pending SubmitBatch handle lists in FIFO order for O1 SubmitAck matching
        self._pending_batches: collections.deque[tuple[int, list[int]]] = collections.deque()
        self._next_batch_seq = 1

        # Outbound queues flushed on the same event-loop turn (no artificial batching timer)
        self._pending_submits: collections.deque[tuple[ProtoMessage, RequestStream]] = (
            collections.deque()
        )
        self._pending_cancels: collections.deque[tuple[int, int]] = collections.deque()
        self._pending_cancel_all: int | None = None
        self._flush_event: asyncio.Event | None = None
        self._flush_scheduled = False

        # SES-09 flow-control tracking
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
        self._release_tasks: set[asyncio.Task[object]] = set()
        self._handles_with_remote_blobs: set[int] = set()
        self._deferred_shm_handles: set[int] = set()
        self._deferred_remote_blob_handles: set[int] = set()
        self._pending_deferred_remote_releases: set[int] = set()

    @property
    def state(self) -> SessionState | None:
        return self._state

    @property
    def session_id(self) -> int:
        return self._state.session_id if self._state is not None else 0

    @property
    def limits(self) -> ProtoMessage | None:
        return self._state.limits if self._state is not None else None

    @property
    def capabilities(self) -> CapabilityCache:
        return self._capabilities

    @property
    def blob_client(self) -> BlobClient:
        return self._blob_client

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
        """Return True if *handle* has already been used or retired in this session."""
        h = int(handle)
        if h == 0:
            return self._has_zero_handle
        if 1 <= h <= self._contiguous_used_max:
            return True
        return h in self._used_handles_above

    def _record_used_handle(self, handle: int) -> None:
        """Record *handle* as used in O(1) memory for monotonic runs (PR-1 K17 pattern)."""
        h = int(handle)
        if h == 0:
            self._has_zero_handle = True
            return
        if h <= self._contiguous_used_max:
            return
        if h == self._contiguous_used_max + 1:
            self._contiguous_used_max = h
            while (self._contiguous_used_max + 1) in self._used_handles_above:
                self._contiguous_used_max += 1
                self._used_handles_above.remove(self._contiguous_used_max)
            return
        self._used_handles_above.add(h)

    def allocate_handle(self) -> int:
        """Allocate a strictly monotonic, non-reusing uint64 handle for this session."""
        while self._is_handle_used(self._next_handle) or self._next_handle in self._inflight:
            self._next_handle += 1
        h = self._next_handle
        self._next_handle += 1
        return h

    def release_allocated_handle(self, handle: int) -> None:
        """Retire an allocated handle that was never submitted so the watermark can compact."""
        h = int(handle)
        if h <= 0 or h in self._inflight or self._is_handle_used(h):
            return
        self._record_used_handle(h)

    # --- Handshake & lifecycle ------------------------------------------------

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
        self._pending_submits.clear()
        self._pending_batches.clear()
        self._pending_cancels.clear()
        self._pending_cancel_all = None
        self._next_batch_seq = 1
        self._next_handle = 1
        self._has_zero_handle = False
        self._contiguous_used_max = 0
        self._used_handles_above.clear()
        self._handles_with_remote_blobs.clear()
        self._deferred_shm_handles.clear()
        self._deferred_remote_blob_handles.clear()
        self._pending_deferred_remote_releases.clear()
        self._local_consumed_frame_seq = 0
        self._last_reported_frame_seq = 0
        self._unreported_frame_bytes = 0
        self._first_unreported_frame_time = None
        self._last_progress_report_time = time.monotonic()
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
        try:
            try:
                await asyncio.wait_for(call.write(open_msg), timeout=timeout)
                first = await asyncio.wait_for(call.read(), timeout=timeout)
            except asyncio.TimeoutError as exc:
                raise EngineStartupError(
                    f"SessionOpen handshake timed out after {timeout:.1f}s for {self._endpoint}"
                ) from exc
            except grpc.aio.AioRpcError as exc:
                raise EngineStartupError(
                    f"SessionOpen failed ({exc.code().name}): {exc.details()}"
                ) from exc

            if first is grpc.aio.EOF or first is None:
                raise EngineStartupError("SessionService.Stream closed before SessionAccepted")
            first_kind, first_payload, _ = _decode_server_message(first)
            if first_kind != "accepted" or not isinstance(first_payload, ProtoMessage):
                raise EngineProtocolError(
                    f"Expected SessionAccepted as first ServerMessage, got {first_kind!r}"
                )

            acc = first_payload
            if acc.version.major != pb.PROTOCOL_MAJOR:
                raise EngineStartupError(
                    f"Protocol major version mismatch: client={pb.PROTOCOL_MAJOR}, engine={acc.version.major}"
                )

            self._capabilities.update(acc.capabilities)
            self._blob_client.set_session_id(acc.session_id)
            client_deliv = {int(d) for d in self._tensor_delivery}
            if acc.capabilities.HasField("tensor") and acc.capabilities.tensor.deliveries:
                server_deliv = {int(d) for d in acc.capabilities.tensor.deliveries}
                negotiated = client_deliv & server_deliv
            else:
                negotiated = client_deliv
            self._blob_client.set_allowed_deliveries(list(negotiated))
            max_shm = int(acc.limits.session_blob_quota_bytes) if acc.limits else 0
            self._blob_client.set_max_shm_bytes(max_shm if max_shm > 0 else None)
            self._state = SessionState(
                session_id=int(acc.session_id),
                version_major=int(acc.version.major),
                version_minor=int(acc.version.minor),
                limits=acc.limits,
                host_clock_ns=int(acc.host_clock_ns),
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
        """Close current broken stream and re-establish a fresh session handshake."""
        async with self._lifecycle_lock:
            await self._close_locked(cancel_inflight=False)
            if channel is not None:
                self._channel = channel
                self._stub = grpc_stubs.SessionServiceStub(channel, raw_stream_responses=True)
                self._blob_client.rebind_channel(channel)
                self._decoder = FrameDecoder(self._blob_client)

            last_exc: Exception | None = None
            for attempt in range(max(1, max_attempts)):
                try:
                    return await self._open_locked(timeout=timeout)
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
            and not self._release_tasks
        ):
            return
        self._closing = True

        # Route the final CancelBatch(all=True) through _writer_task so we never
        # issue concurrent StreamStreamCall.write() calls against _writer_loop.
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

            self._connected = False
            if self._state is not None:
                self._state.closed = True

            if self._flush_event is not None:
                self._flush_event.set()

            bg_tasks = [
                t
                for t in (self._progress_task, self._writer_task, self._reader_task)
                if t is not None
            ]
            for t in bg_tasks:
                if not t.done():
                    t.cancel()
            if bg_tasks:
                done, _ = await asyncio.wait(bg_tasks)
                for t in done:
                    if not t.cancelled():
                        t.exception()
            self._progress_task = None
            self._writer_task = None
            self._reader_task = None

            if self._call is not None:
                try:
                    await self._call.done_writing()
                except Exception:
                    pass
                try:
                    self._call.cancel()
                except Exception:
                    pass
                self._call = None

            self._pending_cancels.clear()
            self._pending_cancel_all = None
            self._fail_all_inflight(
                pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                "Session stream closed",
            )
            if self._release_tasks:
                rel_tasks = list(self._release_tasks)
                for t in rel_tasks:
                    if not t.done():
                        t.cancel()
                done_rel, _ = await asyncio.wait(rel_tasks)
                for t in done_rel:
                    if not t.cancelled():
                        t.exception()
                self._release_tasks.clear()
        finally:
            self._connected = False
            if self._state is not None:
                self._state.closed = True
            if self._flush_event is not None:
                self._flush_event.set()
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
            self._fail_all_inflight(
                pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                "Session stream closed",
            )
            if self._release_tasks:
                for t in list(self._release_tasks):
                    if not t.done():
                        t.cancel()
                    elif not t.cancelled():
                        t.exception()
                self._release_tasks.clear()
            self._handles_with_remote_blobs.clear()
            self._deferred_shm_handles.clear()
            self._deferred_remote_blob_handles.clear()
            self._pending_deferred_remote_releases.clear()
            self._decoder.clear_all()
            self._blob_client.cleanup_shm()

    # --- Submit & Cancel (same-turn event-loop batching) ----------------------

    def submit(self, request: ProtoMessage, *, validate: bool = True) -> RequestStream:
        """Enqueue a Request for same-event-loop-turn SubmitBatch submission.

        Raises ValueError synchronously on capability/limit violations before enqueueing.
        """
        phase = int(request.phase)
        if not self._connected or self._state is None:
            raise EngineRequestError(
                pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                "Session is not connected",
                retry_scope=_retry_scope_for_phase(phase),
            )
        if self._state.engine_dead:
            raise EngineRequestError(
                pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                "Engine reported ENGINE_DEAD",
                retry_scope=_retry_scope_for_phase(phase),
                engine_fatal=True,
            )
        if self._state.draining:
            raise EngineRequestError(
                pb.common_pb2.ERROR_CODE_DRAINING,
                "Engine is draining and not accepting new requests",
                retry_scope=_retry_scope_for_phase(phase),
            )

        auto_allocated = False
        if not request.HasField("handle"):
            request.handle = self.allocate_handle()
            h = int(request.handle)
            auto_allocated = True
        else:
            h = int(request.handle)
            if h in self._inflight or self._is_handle_used(h):
                raise EngineRequestError(
                    pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE,
                    f"Handle {h} has already been used in this session",
                )
            if h >= self._next_handle:
                self._next_handle = h + 1

        try:
            if validate:
                max_req_bytes = (
                    int(self._state.limits.max_request_bytes) if self._state.limits else 0
                )
                self._capabilities.validate_request(request, max_request_bytes=max_req_bytes)

            max_submit_bytes = (
                int(self._state.limits.max_submit_bytes)
                if (self._state.limits and self._state.limits.max_submit_bytes > 0)
                else 0
            )
            if max_submit_bytes > 0:
                single_sb_size = pb.session_pb2.SubmitBatch(
                    requests=[request],
                    consumed_frame_seq=self._local_consumed_frame_seq,
                ).ByteSize()
                if single_sb_size > max_submit_bytes:
                    raise ValueError(
                        f"Single request SubmitBatch size {single_sb_size} exceeds session limit "
                        f"max_submit_bytes={max_submit_bytes}"
                    )
        except BaseException:
            if auto_allocated:
                request.ClearField("handle")
                self.release_allocated_handle(h)
            raise

        self._record_used_handle(h)
        stream = RequestStream(self, h, int(request.phase))
        self._inflight[h] = stream
        self._pending_submits.append((request, stream))
        self._schedule_flush()
        return stream

    def cancel(
        self,
        handle: int,
        *,
        reason: int = pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
    ) -> None:
        """Queue cancellation of one handle (batched in CancelBatch)."""
        if not self._connected:
            return
        self._pending_cancels.append((int(handle), int(reason)))
        self._schedule_flush()

    def cancel_all(self, *, reason: int = pb.common_pb2.CANCEL_REASON_SHUTDOWN) -> None:
        """Queue cancellation of all inflight handles in one CancelBatch(all=True)."""
        if not self._connected:
            return
        self._pending_cancel_all = int(reason)
        self._schedule_flush()

    def _schedule_flush(self) -> None:
        """Wake writer at the end of the current event loop turn (no timer delay)."""
        if self._flush_scheduled or self._flush_event is None:
            return
        self._flush_scheduled = True
        loop = asyncio.get_running_loop()
        loop.call_soon(self._trigger_flush_event)

    def _trigger_flush_event(self) -> None:
        self._flush_scheduled = False
        if self._flush_event is not None:
            self._flush_event.set()

    # --- Writer loop ----------------------------------------------------------

    def _take_consumed_seq_for_piggyback(self) -> int:
        if self._local_consumed_frame_seq > self._last_reported_frame_seq:
            self._last_reported_frame_seq = self._local_consumed_frame_seq
            self._unreported_frame_bytes = 0
            self._first_unreported_frame_time = None
            self._last_progress_report_time = time.monotonic()
            return self._local_consumed_frame_seq
        return self._local_consumed_frame_seq

    def _max_submit_batch(self) -> int:
        if self._state and self._state.limits and self._state.limits.max_submit_batch > 0:
            return int(self._state.limits.max_submit_batch)
        return _DEFAULT_MAX_SUBMIT_BATCH

    def _max_submit_bytes(self) -> int:
        if self._state and self._state.limits and self._state.limits.max_submit_bytes > 0:
            return int(self._state.limits.max_submit_bytes)
        return _DEFAULT_MAX_SUBMIT_BYTES

    def _needs_standalone_progress(self) -> bool:
        """SES-09 three sufficient triggers for standalone Progress."""
        if self._local_consumed_frame_seq <= self._last_reported_frame_seq:
            return False
        limits = self._state.limits if self._state else None

        # Trigger 1: frame count
        interval_frames = (
            int(limits.progress_interval_frames)
            if (limits and limits.progress_interval_frames > 0)
            else _DEFAULT_PROGRESS_FRAMES
        )
        if self._local_consumed_frame_seq - self._last_reported_frame_seq >= interval_frames:
            return True

        # Trigger 2: consumed bytes threshold
        byte_thresholds: list[int] = []
        if limits:
            if limits.session_soft_unconsumed_bytes > 0:
                byte_thresholds.append(max(1, int(limits.session_soft_unconsumed_bytes) // 4))
            if limits.merge_unconsumed_bytes > 0:
                byte_thresholds.append(max(1, int(limits.merge_unconsumed_bytes) // 2))
        if byte_thresholds and self._unreported_frame_bytes >= min(byte_thresholds):
            return True

        # Trigger 3: timer fallback
        interval_ms = self._progress_interval_ms()
        now = time.monotonic()
        anchor = (
            self._first_unreported_frame_time
            if self._first_unreported_frame_time is not None
            else self._last_progress_report_time
        )
        if (now - anchor) * 1000.0 >= interval_ms:
            return True
        return False

    def _progress_interval_ms(self) -> int:
        """Compute timer fallback for standalone Progress per session.proto:102-109.

        When ``session_stall_timeout_ms > 0`` and the host advertises
        ``progress_interval_ms >= session_stall_timeout_ms`` (or ``progress_interval_ms == 0``),
        clamp to ``max(1, session_stall_timeout_ms // 4)`` so healthy sessions do not stall out.
        """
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

    def _fail_single_inflight(
        self,
        handle: int,
        stream: RequestStream,
        code: int,
        message: str,
    ) -> None:
        """Fail one inflight request locally without affecting the shared session stream."""
        h = int(handle)
        self._inflight.pop(h, None)
        self._decoder.clear_handle(h)
        self._cleanup_handle_resources(h, release_remote=False, force_shm=True)
        err = EngineRequestError(
            code=code,
            message=message,
        )
        stream._mark_rejected(err)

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
                        consumed = self._take_consumed_seq_for_piggyback()
                        cb = pb.session_pb2.CancelBatch(
                            all=True,
                            all_reason=all_reason,
                            consumed_frame_seq=consumed,
                        )
                        await self._call.write(pb.session_pb2.ClientMessage(cancel_batch=cb))
                    break

                wrote_any = False
                max_batch = self._max_submit_batch()
                max_bytes = self._max_submit_bytes()

                while self._pending_submits and not self._closing:
                    batch_reqs: list[ProtoMessage] = []
                    batch_handles: list[int] = []
                    cur_bytes = 16  # framing overhead margin
                    while self._pending_submits and len(batch_reqs) < max_batch:
                        req, stream = self._pending_submits[0]
                        rbytes = req.ByteSize() + 8
                        if not batch_reqs:
                            single_size = pb.session_pb2.SubmitBatch(
                                requests=[req],
                                consumed_frame_seq=self._local_consumed_frame_seq,
                            ).ByteSize()
                            if single_size > max_bytes:
                                self._pending_submits.popleft()
                                self._fail_single_inflight(
                                    int(req.handle),
                                    stream,
                                    pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                                    f"Single request SubmitBatch size {single_size} exceeds "
                                    f"max_submit_bytes={max_bytes}",
                                )
                                continue
                        elif cur_bytes + rbytes > max_bytes:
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
                    while len(batch_reqs) > 1 and sb.ByteSize() > max_bytes:
                        extra_req = batch_reqs.pop()
                        extra_h = batch_handles.pop()
                        extra_stream = self._inflight.get(extra_h)
                        if extra_stream is not None:
                            self._pending_submits.appendleft((extra_req, extra_stream))
                        sb = pb.session_pb2.SubmitBatch(
                            requests=batch_reqs,
                            consumed_frame_seq=peek_consumed,
                        )
                    if sb.ByteSize() > max_bytes:
                        only_req = batch_reqs[0]
                        only_stream = self._inflight.get(int(only_req.handle))
                        if only_stream is not None:
                            self._fail_single_inflight(
                                int(only_req.handle),
                                only_stream,
                                pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                                f"Single request SubmitBatch size {sb.ByteSize()} exceeds "
                                f"max_submit_bytes={max_bytes}",
                            )
                        continue

                    consumed = self._take_consumed_seq_for_piggyback()
                    if consumed != peek_consumed:
                        sb.consumed_frame_seq = consumed

                    batch_seq = self._next_batch_seq
                    self._next_batch_seq += 1
                    self._pending_batches.append((batch_seq, batch_handles))
                    msg = pb.session_pb2.ClientMessage(submit_batch=sb)
                    await self._call.write(msg)
                    wrote_any = True

                if self._pending_cancel_all is not None or self._pending_cancels:
                    consumed = self._take_consumed_seq_for_piggyback()
                    if self._pending_cancel_all is not None:
                        all_reason = self._pending_cancel_all
                        self._pending_cancel_all = None
                        self._pending_cancels.clear()
                        cb = pb.session_pb2.CancelBatch(
                            all=True,
                            all_reason=all_reason,
                            consumed_frame_seq=consumed,
                        )
                    else:
                        items = []
                        while self._pending_cancels:
                            h, r = self._pending_cancels.popleft()
                            items.append(pb.session_pb2.CancelItem(handle=h, reason=r))
                        cb = pb.session_pb2.CancelBatch(
                            cancels=items,
                            consumed_frame_seq=consumed,
                        )
                    await self._call.write(pb.session_pb2.ClientMessage(cancel_batch=cb))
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
                interval_s = max(0.005, self._progress_interval_ms() / 1000.0)
                await asyncio.sleep(min(interval_s, max(0.005, interval_s / 2.0)))
                if self._needs_standalone_progress() and self._flush_event is not None:
                    self._flush_event.set()
        except asyncio.CancelledError:
            raise

    # --- Reader loop & O1 Ack/Frame dispatch ----------------------------------

    async def _reader_loop(self) -> None:
        assert self._call is not None
        try:
            while self._connected and not self._closing:
                msg = await self._call.read()
                if msg is grpc.aio.EOF or msg is None:
                    if not self._closing:
                        self._handle_stream_broken(None)
                    return
                await self._dispatch_server_message(msg)
        except asyncio.CancelledError:
            raise
        except grpc.aio.AioRpcError as exc:
            if not self._closing:
                self._handle_stream_broken(exc)
        except Exception as exc:
            if not self._closing:
                self._handle_stream_broken(exc)

    async def _dispatch_server_message(
        self, msg: bytes | bytearray | memoryview | ProtoMessage
    ) -> None:
        kind, payload, wire_bytes = _decode_server_message(msg)
        if kind is None or payload is None:
            return
        if kind == "frame":
            if not isinstance(payload, (ProtoMessage, wire_codec.DecodedFrame)):
                raise EngineProtocolError(f"Unexpected frame payload type: {type(payload)!r}")
            await self._apply_frame(payload, wire_bytes=wire_bytes)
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
            self._apply_notice(payload)
        elif kind == "iteration_stats":
            self._apply_iteration_stats(payload)
        elif kind == "lora_set_changed":
            self._apply_lora_set_changed(payload)

    def _apply_submit_ack(self, ack: ProtoMessage) -> None:
        """Apply O1 SubmitAck: reject listed handles immediately, mark remaining accepted."""
        rejected_by_handle: dict[int, ProtoMessage] = {}
        for rej in ack.rejected:
            rejected_by_handle[int(rej.handle)] = rej.error

        batch_handles: list[int] | None = None
        if self._pending_batches:
            expected_seq, handles = self._pending_batches[0]
            if ack.batch_seq == 0 or ack.batch_seq == expected_seq:
                self._pending_batches.popleft()
                batch_handles = handles
            else:
                for idx, (bseq, bhandles) in enumerate(self._pending_batches):
                    if bseq == ack.batch_seq:
                        del self._pending_batches[idx]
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
                    self._cleanup_handle_resources(handle, release_remote=False, force_shm=True)
                    exc = error_info_to_exception(
                        err_info,
                        target=self._endpoint,
                        phase=stream.phase,
                        accepted=False,
                    )
                    stream._mark_rejected(exc)
                else:
                    stream._mark_accepted()

        for handle, err_info in rejected_by_handle.items():
            stream = self._inflight.pop(handle, None)
            self._decoder.clear_handle(handle)
            self._cleanup_handle_resources(handle, release_remote=False, force_shm=True)
            if stream is not None:
                exc = error_info_to_exception(
                    err_info,
                    target=self._endpoint,
                    phase=stream.phase,
                    accepted=False,
                )
                stream._mark_rejected(exc)

    def _frame_references_remote_blobs(
        self, frame: ProtoMessage | wire_codec.DecodedFrame
    ) -> set[int]:
        """Return request handles in *frame* that reference remote BlobStore/SHM output resources."""
        handles: set[int] = set()
        if isinstance(frame, wire_codec.DecodedFrame):
            for row in frame.rows:
                raw_extra = row.extra
                if raw_extra is None:
                    continue
                if isinstance(raw_extra, (bytes, bytearray, memoryview)):
                    try:
                        extra = wire_codec._parse_message(pb.output_pb2.RowExtra, raw_extra)
                    except (ValueError, DecodeError) as exc:
                        logger.warning(
                            "Failed to inspect DecodedFrame RowExtra for remote blobs: %s", exc
                        )
                        continue
                else:
                    extra = raw_extra
                if _row_extra_has_remote_blobs(extra):
                    handles.add(int(row.handle))
            return handles
        if not frame.extras or not frame.handle:
            return handles
        row_count = len(frame.handle) // 8
        if row_count <= 0:
            return handles
        try:
            row_handles = wire_codec._unpack_col(frame.handle, "Q", row_count, "handle")
            row_flags = (
                wire_codec._unpack_col(frame.row_flags, "H", row_count, "row_flags")
                if frame.row_flags
                else [0] * row_count
            )
            extra_indices = (
                wire_codec._unpack_col(frame.extra_index, "I", row_count, "extra_index")
                if frame.extra_index
                else None
            )
        except ValueError as exc:
            logger.warning("Failed to inspect frame row_flags for remote blobs: %s", exc)
            return handles
        num_extras = len(frame.extras)
        for row_idx in range(row_count):
            if not (int(row_flags[row_idx]) & wire_codec.ROW_FLAG_HAS_EXTRA):
                continue
            if extra_indices is None:
                continue
            extra_idx = int(extra_indices[row_idx])
            if not (0 <= extra_idx < num_extras):
                continue
            if _row_extra_has_remote_blobs(frame.extras[extra_idx]):
                handles.add(int(row_handles[row_idx]))
        return handles

    def defer_handle_shm_cleanup(self, handle: int) -> None:
        """Pin *handle*'s client-owned SHM so terminal wire rows do not unlink it prematurely.

        Used by thinking-budget continuation legs where the consumer may still need to transfer
        input SHM from leg 1 to leg 2 even if ``_reader_loop`` has already processed leg 1's
        terminal frame. Callers MUST pair this with :meth:`release_handle_shm_cleanup`.
        """
        h = int(handle)
        if h != 0:
            self._deferred_shm_handles.add(h)

    def release_handle_shm_cleanup(self, handle: int, *, cleanup: bool = True) -> None:
        """Release a prior :meth:`defer_handle_shm_cleanup` pin and optionally unlink its SHM."""
        h = int(handle)
        if h == 0:
            return
        self._deferred_shm_handles.discard(h)
        if cleanup:
            self._blob_client.cleanup_handle_shm(h)

    def defer_remote_blob_release(self, handle: int) -> None:
        """Pin *handle* so terminal wire rows do not call ReleaseBlobs prematurely.

        Used by thinking-budget continuation legs that share remote blobs from an earlier leg.
        Callers MUST pair this with :meth:`release_deferred_remote_blobs`.
        """
        h = int(handle)
        if h != 0:
            self._deferred_remote_blob_handles.add(h)

    def release_deferred_remote_blobs(self, handle: int, *, release: bool = True) -> None:
        """Release a prior :meth:`defer_remote_blob_release` pin and optionally trigger ReleaseBlobs."""
        h = int(handle)
        if h == 0:
            return
        self._deferred_remote_blob_handles.discard(h)
        had_pending = h in self._pending_deferred_remote_releases
        self._pending_deferred_remote_releases.discard(h)
        if not release:
            return
        if had_pending or (h not in self._inflight and h in self._handles_with_remote_blobs):
            self._handles_with_remote_blobs.discard(h)
            self._schedule_remote_blob_release(h)

    def _schedule_remote_blob_release(self, handle: int) -> None:
        if not (self._connected and not self._closing):
            return
        if self._blob_client._stub is None or self.session_id == 0:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _release_one(target_handle: int, sid: int) -> None:
            try:
                await self._blob_client.release_blobs(handles=[target_handle], session_id=sid)
            except Exception as exc:
                logger.debug(
                    "ReleaseBlobs(handle=%d) after completion failed: %r", target_handle, exc
                )

        task: asyncio.Task[object] = loop.create_task(_release_one(int(handle), self.session_id))
        self._release_tasks.add(task)
        task.add_done_callback(self._release_tasks.discard)

    def _cleanup_handle_resources(
        self, handle: int, *, release_remote: bool, force_shm: bool = False
    ) -> None:
        """Reclaim client-owned input SHM and release remote output blobs for *handle*."""
        h = int(handle)
        if force_shm:
            self._deferred_shm_handles.discard(h)
            self._blob_client.cleanup_handle_shm(h)
        elif h not in self._deferred_shm_handles:
            self._blob_client.cleanup_handle_shm(h)
        had_remote = h in self._handles_with_remote_blobs
        self._handles_with_remote_blobs.discard(h)
        if not (release_remote and had_remote):
            return
        if h in self._deferred_remote_blob_handles:
            self._pending_deferred_remote_releases.add(h)
            return
        self._schedule_remote_blob_release(h)

    def _fail_inflight_decode_error(
        self,
        handle: int,
        *,
        raw_row_flags: int,
        exc: Exception,
    ) -> None:
        """Fail one inflight handle on per-row decode error without breaking the shared session."""
        h = int(handle)
        stream = self._inflight.pop(h, None)
        self._decoder.clear_handle(h)
        self._cleanup_handle_resources(h, release_remote=True, force_shm=True)
        if stream is None:
            return
        if not (raw_row_flags & wire_codec.ROW_FLAG_REQUEST_DONE):
            self.cancel(h, reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
        if isinstance(exc, grpc.aio.AioRpcError):
            detail = f"{exc.code().name}: {exc.details() or exc}"
        else:
            detail = str(exc) or repr(exc)
        msg = redact_addresses(
            f"Failed to decode output row for handle={h}: {detail}",
            self._endpoint,
        )
        logger.warning("Isolating per-row decode failure for handle=%d: %s", h, msg)
        err = EngineRequestError(
            pb.common_pb2.ERROR_CODE_INTERNAL,
            msg,
            retry_scope=_retry_scope_for_phase(stream.phase),
        )
        stream._fail(err)

    async def _apply_frame(
        self,
        frame: ProtoMessage | wire_codec.DecodedFrame,
        *,
        wire_bytes: int | None = None,
    ) -> None:
        # O1: Apply piggybacked acks BEFORE frame rows.
        for ack in frame.acks:
            self._apply_submit_ack(ack)

        # Frame-level columnar wire errors remain session-fatal (EngineProtocolError).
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

        # Only track remote blobs and retain decoder state for handles currently inflight.
        self._handles_with_remote_blobs.update(
            h for h in self._frame_references_remote_blobs(frame) if h in self._inflight
        )

        frame_seq = int(frame.frame_seq)
        iter_first = int(frame.iter_first)
        iter_last = int(frame.iter_last)

        for raw_row in raw_rows:
            handle = int(raw_row.handle)
            if handle not in self._inflight:
                self._decoder.clear_handle(handle)
                self._handles_with_remote_blobs.discard(handle)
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
                decoded_rows = await self._decoder.decode(
                    single_row_frame,
                    resolve_tensors=self._resolve_tensors,
                    active_handles=self._inflight,
                )
            except (
                grpc.aio.AioRpcError,
                OSError,
                ValueError,
                DecodeError,
                EngineClientError,
                RuntimeError,
            ) as exc:
                self._fail_inflight_decode_error(
                    handle,
                    raw_row_flags=int(raw_row.row_flags),
                    exc=exc,
                )
                continue

            if not decoded_rows:
                continue
            row = decoded_rows[0]
            stream = self._inflight.get(row.handle)
            if stream is None:
                self._decoder.clear_handle(row.handle)
                self._handles_with_remote_blobs.discard(row.handle)
                continue
            if row.finish == pb.common_pb2.FINISH_REASON_ERROR:
                self._inflight.pop(row.handle, None)
                self._decoder.clear_handle(row.handle)
                self._cleanup_handle_resources(row.handle, release_remote=True, force_shm=True)
                if row.error is not None:
                    exc = error_info_to_exception(
                        row.error,
                        target=self._endpoint,
                        phase=stream.phase,
                        accepted=True,
                    )
                else:
                    exc = EngineRequestError(
                        pb.common_pb2.ERROR_CODE_INTERNAL,
                        "Engine returned FINISH_REASON_ERROR without ErrorInfo",
                        retry_scope=_retry_scope_for_phase(stream.phase),
                    )
                stream._fail(exc)
                continue
            if row.is_request_done:
                self._inflight.pop(row.handle, None)
                self._cleanup_handle_resources(row.handle, release_remote=True)
            stream._push_row(row)

        # Non-barrier piggybacked notifications (applied after frame rows per output.proto).
        for delta in frame.lora_set_changed:
            self._apply_lora_set_changed(delta)
        for stat in frame.iteration_stats:
            self._apply_iteration_stats(stat)

        # Advance SES-09 consumed_frame_seq and evaluate Progress triggers.
        fseq = int(frame.frame_seq)
        if fseq > self._local_consumed_frame_seq:
            self._local_consumed_frame_seq = fseq
            if self._first_unreported_frame_time is None:
                self._first_unreported_frame_time = time.monotonic()
            if wire_bytes is not None:
                frame_bytes = max(0, int(wire_bytes))
            elif isinstance(frame, wire_codec.DecodedFrame):
                frame_bytes = 0
            else:
                frame_bytes = frame.ByteSize()
            self._unreported_frame_bytes += frame_bytes
            if self._needs_standalone_progress() and self._flush_event is not None:
                self._flush_event.set()

    def _apply_notice(self, notice: ProtoMessage) -> None:
        kind = int(notice.kind)
        if kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING:
            if self._state is not None:
                self._state.draining = True
        elif kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD:
            if self._state is not None:
                self._state.engine_dead = True
            self._fail_all_inflight(
                pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                notice.message or "Engine reported ENGINE_DEAD",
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

    def _apply_lora_set_changed(self, delta: ProtoMessage) -> None:
        self._capabilities.apply_lora_set_changed(delta)
        if self._on_lora_set_changed is not None:
            try:
                self._on_lora_set_changed(delta)
            except Exception as exc:
                logger.warning("on_lora_set_changed callback failed: %r", exc)

    def _handle_stream_broken(self, exc: BaseException | None) -> None:
        """Synthesize SLOW_CONSUMER or ENGINE_DEAD terminal errors for all inflight handles."""
        was_connected = self._connected
        self._connected = False
        self._last_error = exc
        if self._state is not None:
            self._state.closed = True

        err_code = pb.common_pb2.ERROR_CODE_ENGINE_DEAD
        detail = "Session stream terminated unexpectedly"
        if isinstance(exc, grpc.aio.AioRpcError):
            rpc_code = exc.code()
            rpc_detail = exc.details() or rpc_code.name
            if rpc_code == grpc.StatusCode.UNAVAILABLE and (
                "slow" in rpc_detail.lower() or "consumer" in rpc_detail.lower()
            ):
                err_code = pb.common_pb2.ERROR_CODE_SLOW_CONSUMER
                detail = f"Session closed by engine as slow consumer: {rpc_detail}"
            else:
                detail = f"Session stream disconnected ({rpc_code.name}): {rpc_detail}"
        elif exc is not None:
            detail = f"Session stream error: {exc}"

        self._fail_all_inflight(
            err_code, detail, engine_fatal=(err_code == pb.common_pb2.ERROR_CODE_ENGINE_DEAD)
        )
        if self._flush_event is not None:
            self._flush_event.set()
        if was_connected and self._on_disconnect is not None:
            try:
                self._on_disconnect(exc)
            except Exception as cb_exc:
                logger.warning("on_disconnect callback failed: %r", cb_exc)

    def _fail_all_inflight(
        self,
        code: int,
        message: str,
        *,
        engine_fatal: bool = False,
    ) -> None:
        safe_message = redact_addresses(message, self._endpoint)
        while self._pending_submits:
            _req, stream = self._pending_submits.popleft()
            self._inflight.setdefault(stream.handle, stream)
        self._pending_batches.clear()
        self._pending_cancels.clear()
        self._pending_cancel_all = None

        for handle, stream in list(self._inflight.items()):
            self._inflight.pop(handle, None)
            self._decoder.clear_handle(handle)
            self._cleanup_handle_resources(handle, release_remote=False, force_shm=True)
            err = EngineRequestError(
                code=code,
                message=safe_message,
                retry_scope=_retry_scope_for_phase(stream.phase),
                engine_fatal=engine_fatal,
            )
            stream._fail(err)
