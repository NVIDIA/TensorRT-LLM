# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-process step-batched adapter between direct gRPC streams and a rank-0 BaseWorker."""

from __future__ import annotations

import enum
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, NamedTuple, Protocol

from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmResponse,
    LlmResult,
    release_undelivered_response,
)
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.logger import logger

from ..base_worker import BaseWorker
from ..request import GenerationRequest
from ..utils import ErrorResponse, RequestError, ResponseWrapper

_State = Literal["queued", "submitting", "in_flight", "retiring", "terminal"]


class CancelOutcome(enum.Enum):
    """Outcome returned by ``DirectWorkerAdapter.cancel``."""

    NOT_FOUND = "not_found"
    CANCELLED_QUEUED = "cancelled_queued"
    ABORTED_IN_FLIGHT = "aborted_in_flight"
    DEFERRED_TO_SUBMIT = "deferred_to_submit"
    CANCEL_PENDING = "cancel_pending"


class DirectResponseItem(NamedTuple):
    """Immutable step-batched engine response item routed to a ``SessionSink``.

    ``token_ids`` holds raw engine ``output_token_ids`` per beam for
    ``sequence_index`` (cumulative beams for beam search; untrimmed step tokens
    otherwise; ``n > 1`` emits one item per sequence). ``finish_reasons`` holds
    the engine ``FinishReason`` per beam. Once ``SessionSink.try_push_batch``
    returns ``True``, ownership of any exported tensor handles on
    ``raw_response`` transfers to the sink.
    """

    stream_id: str
    handle: int
    client_id: int
    is_final: bool
    is_error: bool = False
    is_cancelled: bool = False
    error_message: str | None = None
    token_ids: tuple[tuple[int, ...], ...] = ()
    finish_reasons: tuple[tllm.FinishReason, ...] = ()
    raw_response: object = None
    sequence_index: int = 0


class SessionSink(Protocol):
    """Thread-safe sink receiving step-batched items for one direct gRPC stream.

    ``try_push_batch`` and ``on_backpressure_disconnect`` may be called from the
    worker response thread or caller threads without holding the adapter lock.
    Returning ``True`` transfers ownership of each item's ``raw_response``
    exports to the sink; returning ``False`` or raising releases the batch's
    exports, detaches the stream, and aborts its remaining active requests.
    """

    def try_push_batch(self, items: Sequence[DirectResponseItem]) -> bool: ...
    def on_backpressure_disconnect(self, reason: str) -> None: ...


@dataclass(slots=True)
class _Stream:
    sid: str
    sink: SessionSink
    entries: dict[int, _Entry] = field(default_factory=dict)
    closed: bool = False


@dataclass(slots=True)
class _Entry:
    stream: _Stream
    handle: int
    cid: int
    state: _State
    cancel_req: bool = False


class _DirectResultQueue:
    """Queue bridge for ``BaseWorker.set_result_queue`` (step batches and crash ``ErrorResponse``)."""

    __slots__ = ("_on_batch", "_on_crash_item", "_closed")

    def __init__(
        self,
        on_batch: Callable[[Sequence[object]], None],
        on_crash_item: Callable[[ErrorResponse], None],
    ) -> None:
        self._on_batch, self._on_crash_item, self._closed = on_batch, on_crash_item, False

    def close(self) -> None:
        self._closed = True

    def put(self, item: object) -> None:
        if item is None:
            return
        if isinstance(item, ErrorResponse):
            if not self._closed:
                self._on_crash_item(item)
            return
        batch: Sequence[object] = item if isinstance(item, list) else (item,)
        _release_many(batch) if self._closed else self._on_batch(batch)


def _bad_handle(handle: object) -> bool:
    return isinstance(handle, bool) or not isinstance(handle, int) or handle < 0


def _release_many(responses: Sequence[object]) -> None:
    for rsp in responses:
        if rsp is not None:
            try:
                release_undelivered_response(rsp)
            except Exception as exc:
                logger.warning(f"Failed to release undelivered response: {exc}")


def _release_request_handles(request: GenerationRequest | None) -> None:
    if request is None:
        return
    mp = getattr(request, "multimodal_params", None)
    if mp is None:
        return
    release = getattr(mp, "release_handles", None)
    if callable(release):
        try:
            release()
        except Exception as exc:
            logger.warning(f"Failed to release request multimodal handles: {exc}")


def _err(entry: _Entry, msg: str, raw: object = None) -> DirectResponseItem:
    return DirectResponseItem(
        entry.stream.sid, entry.handle, entry.cid, True, True, False, msg, (), (), raw
    )


def _response_client_id(rsp: object) -> int | None:
    if isinstance(rsp, ResponseWrapper):
        rsp = rsp._response
    return rsp.client_id if isinstance(rsp, (ErrorResponse, LlmResponse, tllm.Response)) else None


def _from_rsp(entry: _Entry, rsp: object) -> DirectResponseItem:
    if isinstance(rsp, ErrorResponse):
        return _err(entry, str(rsp.error_msg), rsp)
    inner = rsp._response if isinstance(rsp, ResponseWrapper) else rsp
    if not isinstance(inner, (LlmResponse, tllm.Response)):
        raise TypeError(f"Unsupported engine response type: {type(inner).__name__}")
    if inner.has_error():
        return _err(entry, str(inner.error_msg), rsp)
    res = inner.result
    if res is None:
        raise ValueError(f"Engine response for client_id={entry.cid} has no result")
    if isinstance(res, LlmResult) and isinstance(res._result, bytes):
        res.deserialize()
    toks: tuple[tuple[int, ...], ...] = (
        tuple(map(tuple, res.output_token_ids)) if res.output_token_ids else ()
    )
    reasons: tuple[tllm.FinishReason, ...] = tuple(res.finish_reasons) if res.finish_reasons else ()
    done = bool(res.is_final)
    canc = done and bool(reasons) and all(r == tllm.FinishReason.CANCELLED for r in reasons)
    return DirectResponseItem(
        entry.stream.sid,
        entry.handle,
        entry.cid,
        done,
        False,
        canc,
        None,
        toks,
        reasons,
        rsp,
        res.sequence_index,
    )


class DirectWorkerAdapter:
    """Step-batched adapter between direct gRPC streams and a rank-0 ``BaseWorker``.

    Installs a queue bridge via ``worker.set_result_queue`` so ``BaseWorker``'s
    existing ``handle_for_ipc_batched`` and ``_broadcast_event_loop_error``
    paths deliver responses and crash errors without ZMQ IPC.

    Args:
        worker: Fresh rank-0 ``BaseWorker`` with no result, postprocess, or
            frontend queues registered.

    Raises:
        RuntimeError: If ``worker`` already has a queue registered.
    """

    def __init__(self, worker: BaseWorker) -> None:
        if (
            worker.result_queue is not None
            or worker.postproc_queues is not None
            or worker.frontend_result_queues is not None
        ):
            raise RuntimeError(
                "BaseWorker already has a result queue registered; "
                "use a fresh worker for each DirectWorkerAdapter"
            )
        self._worker = worker
        self._lock = threading.Lock()
        self._closed = False
        self._streams: dict[str, _Stream] = {}
        self._by_cid: dict[int, _Entry] = {}
        self._queued: dict[int, tuple[_Entry, GenerationRequest]] = {}
        self._queue_bridge = _DirectResultQueue(self._on_step_batch, self._on_crash_item)
        worker.set_result_queue(self._queue_bridge)

    def _live(self, stream: _Stream | None) -> bool:
        return stream is not None and not stream.closed and self._streams.get(stream.sid) is stream

    def _begin_retire_locked(self, entry: _Entry) -> tuple[bool, GenerationRequest | None]:
        already_done = entry.state in ("retiring", "terminal")
        entry.state = "retiring"
        self._by_cid.pop(entry.cid, None)
        queued_pair = self._queued.pop(entry.cid, None)
        return already_done, (queued_pair[1] if queued_pair is not None else None)

    def _finalize_retire_locked(self, entry: _Entry) -> None:
        entry.state = "terminal"
        self._by_cid.pop(entry.cid, None)
        self._queued.pop(entry.cid, None)
        if entry.stream.entries.get(entry.handle) is entry:
            del entry.stream.entries[entry.handle]

    def _teardown_stream_locked(
        self,
        stream: _Stream,
        aborts: list[int],
        dropped_reqs: list[GenerationRequest],
        *,
        error_msg: str | None = None,
    ) -> list[DirectResponseItem]:
        stream.closed = True
        if self._streams.get(stream.sid) is stream:
            del self._streams[stream.sid]
        items: list[DirectResponseItem] = []
        for entry in list(stream.entries.values()):
            queued_pair = self._queued.pop(entry.cid, None)
            if queued_pair is not None:
                dropped_reqs.append(queued_pair[1])
            if entry.state in ("retiring", "terminal"):
                continue
            if entry.state == "in_flight" and not entry.cancel_req:
                aborts.append(entry.cid)
            entry.cancel_req = True
            if entry.state == "queued":
                entry.state = "terminal"
            self._by_cid.pop(entry.cid, None)
            if error_msg is not None:
                items.append(_err(entry, error_msg))
        stream.entries.clear()
        return items

    def close(self) -> None:
        """Close the adapter, emit ``"adapter closed"`` to active entries, and abort in-flight work."""
        to_notify: list[tuple[_Stream, list[DirectResponseItem]]] = []
        aborts: list[int] = []
        dropped_reqs: list[GenerationRequest] = []
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._queue_bridge.close()
            for stream in list(self._streams.values()):
                if not stream.closed:
                    items = self._teardown_stream_locked(
                        stream, aborts, dropped_reqs, error_msg="adapter closed"
                    )
                    if items:
                        to_notify.append((stream, items))
            for _entry, req in self._queued.values():
                dropped_reqs.append(req)
            self._queued.clear()
            self._streams.clear()
        for req in dropped_reqs:
            _release_request_handles(req)
        for stream, items in to_notify:
            try:
                stream.sink.try_push_batch(items)
            except Exception as exc:
                logger.warning(f"Direct stream {stream.sid!r} sink failed during close: {exc}")
        self._abort_many(aborts)

    def _abort_many(self, cids: Sequence[int]) -> None:
        for cid in cids:
            try:
                self._worker.abort_request(cid)
            except Exception as exc:
                logger.warning(f"Failed to abort direct client_id={cid}: {exc}")

    def _finish(self, entry: _Entry, err_msg: str | None = None) -> None:
        sink: SessionSink | None = None
        with self._lock:
            if err_msg is None:
                self._finalize_retire_locked(entry)
                return
            already_done, _ = self._begin_retire_locked(entry)
            if not already_done and self._live(entry.stream):
                sink = entry.stream.sink
            else:
                self._finalize_retire_locked(entry)
                return
        self._push_with_sink(entry.stream, sink, (_err(entry, err_msg),), (entry,))

    def _detach_stream(self, stream: _Stream, *, reason: str | None) -> None:
        aborts: list[int] = []
        dropped_reqs: list[GenerationRequest] = []
        with self._lock:
            if stream.closed:
                return
            sink = stream.sink
            self._teardown_stream_locked(stream, aborts, dropped_reqs)
        for req in dropped_reqs:
            _release_request_handles(req)
        if reason is not None:
            try:
                sink.on_backpressure_disconnect(reason)
            except Exception as exc:
                logger.warning(f"on_backpressure_disconnect failed for {stream.sid!r}: {exc}")
        self._abort_many(aborts)

    def register_stream(self, stream_id: str, sink: SessionSink) -> None:
        """Register a stream and its ``SessionSink``.

        Callers should use a unique ``stream_id`` per connection so late control
        calls from a closed connection cannot target a successor stream.

        Args:
            stream_id: Non-empty stream identifier unique among live streams.
            sink: Thread-safe ``SessionSink`` for step-batched items.
        """
        if not isinstance(stream_id, str) or not stream_id:
            raise ValueError("stream_id must be a non-empty string")
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectWorkerAdapter is closed")
            if self._live(self._streams.get(stream_id)):
                raise ValueError(f"stream_id {stream_id!r} is already registered")
            self._streams[stream_id] = _Stream(stream_id, sink)

    def unregister_stream(self, stream_id: str) -> None:
        """Detach ``stream_id`` (if live) and abort its active engine requests."""
        with self._lock:
            stream = self._streams.get(stream_id)
        if stream is not None:
            self._detach_stream(stream, reason=None)

    def resolve_client_id(self, stream_id: str, handle: int) -> int | None:
        """Return the active worker ``client_id`` for ``(stream_id, handle)``, or ``None``."""
        with self._lock:
            stream = None if _bad_handle(handle) else self._streams.get(stream_id)
            if stream is not None and self._live(stream):
                entry = stream.entries.get(handle)
                if entry is not None and entry.state not in ("retiring", "terminal"):
                    return entry.cid
            return None

    def resolve_stream_handle(self, client_id: int) -> tuple[str, int] | None:
        """Return ``(stream_id, handle)`` for an active ``client_id``, or ``None``."""
        with self._lock:
            entry = self._by_cid.get(client_id)
            return (entry.stream.sid, entry.handle) if entry is not None else None

    def submit_request(
        self, stream_id: str, handle: int, request: GenerationRequest, *, queued: bool = False
    ) -> int:
        """Assign a worker ``client_id`` and submit (or locally queue) ``request``.

        Args:
            stream_id: Registered stream identifier.
            handle: Non-negative stream-local handle, unique among live requests.
            request: ``GenerationRequest`` with ``id is None``.
            queued: Hold in the adapter queue until ``flush_queued()`` when ``True``.

        Returns:
            Assigned non-zero worker ``client_id``.
        """
        if _bad_handle(handle):
            raise ValueError(f"handle must be a non-negative integer, got {handle!r}")
        if request.id is not None:
            raise ValueError(f"GenerationRequest already has an id: {request.id}")
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectWorkerAdapter is closed")
            stream = self._streams.get(stream_id)
            if stream is None or not self._live(stream):
                raise KeyError(f"Unknown or disconnected stream_id {stream_id!r}")
            if handle in stream.entries:
                raise ValueError(f"Duplicate handle {handle} on stream {stream_id!r}")
            cid = self._worker._get_next_client_id() or self._worker._get_next_client_id()
            request.set_id(cid)
            entry = _Entry(stream, handle, cid, "queued" if queued else "submitting")
            stream.entries[handle] = self._by_cid[cid] = entry
            if queued:
                self._queued[cid] = (entry, request)
        if not queued:
            self._exec_submit(entry, request)
        return cid

    def flush_queued(self) -> int:
        """Submit all currently queued requests in FIFO order and return the count submitted."""
        flushed = 0
        while True:
            with self._lock:
                if not self._queued:
                    return flushed
                entry, req = self._queued.pop(next(iter(self._queued)))
                if entry.state != "queued":
                    continue
                entry.state = "submitting"
            self._exec_submit(entry, req)
            flushed += 1

    def _exec_submit(self, entry: _Entry, request: GenerationRequest) -> None:
        try:
            self._worker.submit(request)
        except RequestError as exc:
            _release_request_handles(request)
            self._finish(entry, str(exc))
            return
        except Exception:
            _release_request_handles(request)
            self._finish(entry)
            raise
        with self._lock:
            done = entry.state in ("retiring", "terminal")
            active = not done and self._live(entry.stream)
            abort = not done and (entry.cancel_req or not active)
            if not done:
                entry.state, entry.cancel_req = "in_flight", abort
                if not active:
                    self._by_cid.pop(entry.cid, None)
        if done:
            # A final response can retire entry before submit() sets _client_id_to_request_id.
            self._worker._pop_result(entry.cid)
            return
        if abort:
            self._abort_many((entry.cid,))

    def cancel(self, stream_id: str, handle: int) -> CancelOutcome:
        """Cancel a queued, submitting, or in-flight request.

        Args:
            stream_id: Owning stream identifier.
            handle: Stream-local request handle.

        Returns:
            A ``CancelOutcome`` indicating the state transition performed.
        """
        if _bad_handle(handle):
            return CancelOutcome.NOT_FOUND
        item: DirectResponseItem | None = None
        abort_cid: int | None = None
        stream_ref: _Stream | None = None
        sink_ref: SessionSink | None = None
        entry_ref: _Entry | None = None
        dropped_req: GenerationRequest | None = None
        with self._lock:
            stream = self._streams.get(stream_id)
            if stream is None or not self._live(stream):
                return CancelOutcome.NOT_FOUND
            entry = stream.entries.get(handle)
            if entry is None or entry.state in ("retiring", "terminal"):
                return CancelOutcome.NOT_FOUND
            if entry.cancel_req:
                return CancelOutcome.CANCEL_PENDING
            entry.cancel_req = True
            if entry.state == "queued":
                _, dropped_req = self._begin_retire_locked(entry)
                stream_ref, sink_ref, entry_ref = stream, stream.sink, entry
                outcome = CancelOutcome.CANCELLED_QUEUED
                item = DirectResponseItem(stream.sid, entry.handle, entry.cid, True, False, True)
            elif entry.state == "submitting":
                outcome = CancelOutcome.DEFERRED_TO_SUBMIT
            else:
                abort_cid, outcome = entry.cid, CancelOutcome.ABORTED_IN_FLIGHT
        if dropped_req is not None:
            _release_request_handles(dropped_req)
        if item is not None and stream_ref is not None and entry_ref is not None:
            self._push_with_sink(stream_ref, sink_ref, (item,), (entry_ref,))
        elif abort_cid is not None:
            self._abort_many((abort_cid,))
        return outcome

    def _on_step_batch(self, responses: Sequence[object]) -> None:
        matched: list[tuple[_Entry, object]] = []
        dropped: list[object] = []
        with self._lock:
            for rsp in responses:
                cid = _response_client_id(rsp)
                entry = self._by_cid.get(cid) if cid is not None else None
                if entry is not None and self._live(entry.stream):
                    matched.append((entry, rsp))
                else:
                    dropped.append(rsp)
        _release_many(dropped)
        buckets: dict[int, tuple[_Stream, list[DirectResponseItem], list[_Entry]]] = {}
        done_cids: set[int] = set()
        aborts: list[int] = []
        for entry, rsp in matched:
            if entry.cid in done_cids:
                _release_many((rsp,))
                continue
            decode_failed = False
            try:
                item = _from_rsp(entry, rsp)
            except Exception as exc:
                decode_failed = True
                logger.warning(f"Failed to decode response for client_id={entry.cid}: {exc}")
                _release_many((rsp,))
                item = _err(entry, f"Failed to decode response: {exc}")
            _, items, done_entries = buckets.setdefault(id(entry.stream), (entry.stream, [], []))
            items.append(item)
            if item.is_final or item.is_error:
                done_cids.add(entry.cid)
                done_entries.append(entry)
                if decode_failed and not bool(getattr(rsp, "is_final", False)):
                    aborts.append(entry.cid)
        deliveries: list[
            tuple[_Stream, SessionSink | None, list[DirectResponseItem], list[_Entry]]
        ] = []
        with self._lock:
            for stream, items, done_entries in buckets.values():
                sink = stream.sink if self._live(stream) else None
                retiring: list[_Entry] = []
                for entry in done_entries:
                    if sink is not None:
                        self._begin_retire_locked(entry)
                        retiring.append(entry)
                    else:
                        self._finalize_retire_locked(entry)
                deliveries.append((stream, sink, items, retiring))
        for stream, sink, items, retiring in deliveries:
            self._push_with_sink(stream, sink, items, retiring)
        if aborts:
            self._abort_many(aborts)

    def _on_crash_item(self, error_response: ErrorResponse) -> None:
        self._on_step_batch((error_response,))
        self._fail_queued(str(error_response.error_msg))

    def _fail_queued(self, msg: str) -> None:
        buckets: dict[int, tuple[_Stream, SessionSink, list[DirectResponseItem], list[_Entry]]] = {}
        dropped_reqs: list[GenerationRequest] = []
        with self._lock:
            if not self._queued:
                return
            queued_entries = list(self._queued.values())
            self._queued.clear()
            for entry, req in queued_entries:
                dropped_reqs.append(req)
                if entry.state != "queued":
                    continue
                stream = entry.stream
                if self._live(stream):
                    self._begin_retire_locked(entry)
                    _, _, items, retiring = buckets.setdefault(
                        id(stream), (stream, stream.sink, [], [])
                    )
                    items.append(_err(entry, msg))
                    retiring.append(entry)
                else:
                    self._finalize_retire_locked(entry)
        for req in dropped_reqs:
            _release_request_handles(req)
        for stream, sink, items, retiring in buckets.values():
            self._push_with_sink(stream, sink, items, retiring)

    def _push_with_sink(
        self,
        stream: _Stream,
        sink: SessionSink | None,
        items: Sequence[DirectResponseItem],
        retiring: Sequence[_Entry] = (),
    ) -> bool:
        ok = False
        reason: str | None = None
        try:
            if sink is None:
                _release_many([item.raw_response for item in items])
                return False
            try:
                if sink.try_push_batch(items):
                    ok = True
                    return True
                reason = "slow consumer backpressure"
            except Exception as exc:
                logger.warning(f"Direct stream {stream.sid!r} sink failed: {exc}")
                reason = f"sink error: {exc}"
            _release_many([item.raw_response for item in items])
            return False
        finally:
            if retiring:
                with self._lock:
                    for entry in retiring:
                        self._finalize_retire_locked(entry)
            if not ok and reason is not None:
                self._detach_stream(stream, reason=reason)
