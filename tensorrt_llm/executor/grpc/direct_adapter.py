# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-process step-batched adapter between direct gRPC streams and a rank-0 BaseWorker."""

from __future__ import annotations

import enum
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, NamedTuple, Protocol

from tensorrt_llm._tensor_export import native_export_key
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmResponse,
    LlmResult,
    release_undelivered_response,
)
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.logger import logger

from ..base_worker import BaseWorker
from ..request import GenerationRequest
from ..utils import ErrorResponse, RequestError, RequestRejectedError, ResponseWrapper

_State = Literal["queued", "submitting", "in_flight", "retiring", "terminal"]
_ErrorCause = Literal["generic", "engine_dead", "rejected"]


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
    error_cause: _ErrorCause = "generic"


class SessionSink(Protocol):
    """Thread-safe sink receiving step-batched items for one direct gRPC stream.

    ``try_push_batch`` and ``on_backpressure_disconnect`` may be called from the
    worker response thread or caller threads without holding the adapter lock.
    Returning ``True`` transfers ownership of each item's ``raw_response``
    exports to the sink; returning ``False`` or raising releases the batch's
    exports, detaches the stream, and aborts its remaining active requests.
    After refusing a batch, the sink may still receive batches that the adapter
    claimed before detach, and then receives ``on_backpressure_disconnect`` once
    (including during ``close()`` or after ``unregister_stream()``).
    """

    def try_push_batch(self, items: Sequence[DirectResponseItem]) -> bool: ...
    def on_backpressure_disconnect(self, reason: str) -> None: ...


@dataclass(slots=True)
class _Stream:
    sid: str
    sink: SessionSink
    entries: dict[int, _Entry] = field(default_factory=dict)
    closed: bool = False
    pushing: int = 0
    deferred_close: list[DirectResponseItem] = field(default_factory=list)
    deferred_fatal: list[DirectResponseItem] = field(default_factory=list)
    deferred_fatal_entries: list[_Entry] = field(default_factory=list)
    deferred_disconnect: str | None = None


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


def _clear_disagg_handle_attrs(dp: object) -> None:
    if dp is None:
        return
    for attr in (
        "multimodal_embedding_handles",
        "mrope_position_ids_handle",
        "mrope_position_deltas_handle",
    ):
        if getattr(dp, attr, None) is not None:
            try:
                setattr(dp, attr, None)
            except (AttributeError, TypeError):
                pass


def _base_worker_released_handles(worker: BaseWorker, exc: BaseException) -> bool:
    """Return True iff BaseWorker.submit already entered _enqueue_request and ran its finally cleanup."""
    if not isinstance(worker, BaseWorker):
        return False
    tb = exc.__traceback__
    saw_base_submit = False
    while tb is not None:
        code = tb.tb_frame.f_code
        if code is BaseWorker.submit.__code__:
            saw_base_submit = True
        elif saw_base_submit and code.co_name == "_enqueue_request":
            return True
        tb = tb.tb_next
    return False


def _engine_fatal_error(worker: object) -> object | None:
    """Return the active engine-level fatal error, or ``None`` if none is recorded."""
    engine = getattr(worker, "engine", None)
    if engine is None:
        return None
    for attr in ("execution_error", "_event_loop_error", "_fatal_error"):
        err = getattr(engine, attr, None)
        if err is not None:
            return err
    return None


def _worker_fatal_error(worker: object) -> object | None:
    """Return the active fatal engine/worker error, or ``None`` if healthy."""
    err = _engine_fatal_error(worker)
    if err is not None:
        return err
    return getattr(worker, "_fatal_error", None)


def _release_mp_handles(mp: object) -> bool:
    if mp is None:
        return False
    release = getattr(mp, "release_handles", None)
    if not callable(release):
        return False
    try:
        release()
        return True
    except Exception as exc:
        logger.warning(f"Failed to release request multimodal handles: {exc}")
        return False


def _release_request_handles(request: GenerationRequest | None) -> None:
    if request is None:
        return
    mp = getattr(request, "multimodal_params", None)
    dp = getattr(request, "disaggregated_params", None)
    if dp is None:
        _release_mp_handles(mp)
        return

    from ..zmq_wire.tensor_handles import (
        _collect_external_tensor_handles,
        iter_verified_tensor_handles,
        release_external_tensor_handle,
    )

    use_verified_handles = bool(mp is not None and getattr(mp, "_require_verified_handles", False))
    collect_handles = (
        iter_verified_tensor_handles if use_verified_handles else _collect_external_tensor_handles
    )
    candidate_mm_ids: set[tuple] = set()
    if mp is not None:
        try:
            candidate_mm_ids.update(
                native_export_key(h) for h in collect_handles(getattr(mp, "multimodal_data", None))
            )
        except Exception as exc:
            logger.warning(f"Failed to inspect multimodal handles before release: {exc}")
    mm_handle_ids: set[tuple] = set(candidate_mm_ids) if _release_mp_handles(mp) else set()
    handles_to_release = collect_handles(
        getattr(dp, "multimodal_embedding_handles", None),
        getattr(dp, "mrope_position_ids_handle", None),
        getattr(dp, "mrope_position_deltas_handle", None),
    )
    for handle in handles_to_release:
        key = native_export_key(handle)
        if key in mm_handle_ids:
            continue
        mm_handle_ids.add(key)
        try:
            release_external_tensor_handle(handle)
        except Exception as exc:
            logger.warning(f"Failed to release disaggregated tensor handle: {exc}")
    _clear_disagg_handle_attrs(dp)


def _response_is_final(rsp: object) -> bool:
    if isinstance(rsp, ErrorResponse):
        return True
    inner = rsp._response if isinstance(rsp, ResponseWrapper) else rsp
    if not isinstance(inner, (LlmResponse, tllm.Response)):
        return False
    if inner.has_error():
        return True
    res = getattr(inner, "result", None)
    return bool(getattr(res, "is_final", False)) if res is not None else False


def _err(
    entry: _Entry,
    msg: str,
    raw: object = None,
    *,
    cause: _ErrorCause = "generic",
) -> DirectResponseItem:
    return DirectResponseItem(
        entry.stream.sid,
        entry.handle,
        entry.cid,
        True,
        True,
        False,
        msg,
        (),
        (),
        raw,
        0,
        cause,
    )


def _response_client_id(rsp: object) -> int | None:
    if isinstance(rsp, ResponseWrapper):
        rsp = rsp._response
    return rsp.client_id if isinstance(rsp, (ErrorResponse, LlmResponse, tllm.Response)) else None


def _from_rsp(entry: _Entry, rsp: object) -> DirectResponseItem:
    if isinstance(rsp, ErrorResponse):
        cause: _ErrorCause = (
            "rejected" if isinstance(rsp.error_msg, RequestRejectedError) else "generic"
        )
        return _err(entry, str(rsp.error_msg), rsp, cause=cause)
    inner = rsp._response if isinstance(rsp, ResponseWrapper) else rsp
    if not isinstance(inner, (LlmResponse, tllm.Response)):
        raise TypeError(f"Unsupported engine response type: {type(inner).__name__}")
    if inner.has_error():
        raw_err = inner.error_msg
        cause = "rejected" if isinstance(raw_err, RequestRejectedError) else "generic"
        return _err(entry, str(raw_err), rsp, cause=cause)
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
        on_fatal_error: Optional callback invoked at most once with a fatal
            error message after pending terminal error rows have been pushed.

    Raises:
        RuntimeError: If ``worker`` already has a queue registered.
    """

    def __init__(
        self,
        worker: BaseWorker,
        *,
        on_fatal_error: Callable[[str], None] | None = None,
    ) -> None:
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
        self._on_fatal_error = on_fatal_error
        self._fatal_notified = False
        self._pending_fatal_msg: str | None = None
        self._inflight_pushes = 0
        self._lock = threading.Lock()
        self._submit_cond = threading.Condition(self._lock)
        self._push_cond = threading.Condition(self._lock)
        self._submitting_threads: dict[int, int] = {}
        self._pushing_threads: dict[int, int] = {}
        self._closed = False
        self._streams: dict[str, _Stream] = {}
        self._by_cid: dict[int, _Entry] = {}
        self._queued: dict[int, tuple[_Entry, GenerationRequest]] = {}
        self._queue_bridge = _DirectResultQueue(self._on_step_batch, self._on_crash_item)
        worker.set_result_queue(self._queue_bridge)

    def _has_live_entries_locked(self) -> bool:
        return any(
            entry.state != "terminal"
            for stream in self._streams.values()
            for entry in stream.entries.values()
        )

    def has_live_entries(self) -> bool:
        """Return ``True`` if any stream still tracks a non-terminal entry."""
        with self._lock:
            return self._has_live_entries_locked()

    def has_inflight_push(self) -> bool:
        """Return ``True`` if any ``SessionSink.try_push_batch`` call is in flight."""
        with self._lock:
            return self._inflight_pushes > 0

    def wait_for_inflight_pushes(self, timeout_s: float | None = None) -> bool:
        """Block until all active sink pushes and deferred close/fatal flushes finish."""
        cur_tid = threading.get_ident()
        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, float(timeout_s)))
        with self._lock:
            while self._inflight_pushes > 0 and cur_tid not in self._pushing_threads:
                if deadline is None:
                    self._push_cond.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        return False
                    self._push_cond.wait(timeout=remaining)
            return self._inflight_pushes == 0

    def _enter_push_locked(self, stream: _Stream) -> None:
        tid = threading.get_ident()
        stream.pushing += 1
        self._inflight_pushes += 1
        self._pushing_threads[tid] = self._pushing_threads.get(tid, 0) + 1

    def _exit_push_locked(self, stream: _Stream) -> None:
        tid = threading.get_ident()
        stream.pushing -= 1
        self._inflight_pushes -= 1
        remaining = self._pushing_threads.get(tid, 1) - 1
        if remaining <= 0:
            self._pushing_threads.pop(tid, None)
        else:
            self._pushing_threads[tid] = remaining
        if self._inflight_pushes == 0:
            self._push_cond.notify_all()

    @property
    def pending_fatal_message(self) -> str | None:
        """Return any deferred fatal error message awaiting push/entry drain, or ``None``."""
        with self._lock:
            return None if self._fatal_notified else self._pending_fatal_msg

    def notify_fatal_error(self, message: str) -> None:
        """Invoke ``on_fatal_error(message)`` at most once across all fatal paths."""
        notify: Callable[[str], None] | None = None
        with self._lock:
            if self._fatal_notified:
                return
            self._fatal_notified = True
            self._pending_fatal_msg = None
            notify = self._on_fatal_error
        if notify is not None:
            try:
                notify(message)
            except Exception as exc:
                logger.warning(f"on_fatal_error callback failed: {exc}")

    def _live(self, stream: _Stream | None) -> bool:
        return stream is not None and not stream.closed and self._streams.get(stream.sid) is stream

    def _claim_sink_locked(self, stream: _Stream) -> SessionSink | None:
        if not self._live(stream):
            return None
        self._enter_push_locked(stream)
        return stream.sink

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
        error_cause: _ErrorCause = "generic",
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
            if entry.state in ("queued", "in_flight"):
                entry.state = "terminal"
            self._by_cid.pop(entry.cid, None)
            if error_msg is not None:
                items.append(_err(entry, error_msg, cause=error_cause))
        stream.entries.clear()
        return items

    def _notify_disconnect(self, stream: _Stream, reason: str) -> None:
        try:
            stream.sink.on_backpressure_disconnect(reason)
        except Exception as exc:
            logger.warning(f"on_backpressure_disconnect failed for {stream.sid!r}: {exc}")

    def _promote_fatal_errors(
        self, items: Sequence[DirectResponseItem]
    ) -> Sequence[DirectResponseItem]:
        if _worker_fatal_error(self._worker) is None:
            return items
        if not any(it.is_error and it.error_cause == "generic" for it in items):
            return items
        return tuple(
            it._replace(error_cause="engine_dead")
            if (it.is_error and it.error_cause == "generic")
            else it
            for it in items
        )

    def _try_sink_push(
        self,
        stream: _Stream,
        sink: SessionSink,
        items: Sequence[DirectResponseItem],
        *,
        phase: str = "",
    ) -> tuple[bool, str | None]:
        items = self._promote_fatal_errors(items)
        try:
            if sink.try_push_batch(items):
                return True, None
            return False, "slow consumer backpressure"
        except Exception as exc:
            suffix = f" during {phase}" if phase else ""
            logger.warning(f"Direct stream {stream.sid!r} sink failed{suffix}: {exc}")
            return False, f"sink error: {exc}"

    def _push_close_items(self, stream: _Stream, items: Sequence[DirectResponseItem]) -> None:
        ok, reason = self._try_sink_push(stream, stream.sink, items, phase="close")
        if not ok and reason is not None:
            self._notify_disconnect(stream, reason)

    def close(self, *, error_cause: _ErrorCause = "generic") -> None:
        """Close the adapter, emit ``"adapter closed"`` to active entries, and abort in-flight work.

        Fences any concurrent ``_exec_submit()`` calls running on other threads so
        no post-close submission is left orphaned on the worker. If a stream has an
        in-flight sink push, its ``"adapter closed"`` items are deferred to run
        immediately after that push completes so terminal close items always arrive
        last; a stream whose in-flight push is refused by its sink receives
        ``on_backpressure_disconnect`` in place of ``"adapter closed"`` items.

        Args:
            error_cause: Cause tag attached to synthesized close error items
                (``"engine_dead"`` on fatal loop exit; ``"generic"`` for planned stop).
        """
        to_notify: list[tuple[_Stream, list[DirectResponseItem]]] = []
        aborts: list[int] = []
        dropped_reqs: list[GenerationRequest] = []
        cur_tid = threading.get_ident()
        with self._submit_cond:
            if self._closed:
                while any(tid != cur_tid for tid in self._submitting_threads):
                    self._submit_cond.wait()
                return
            self._closed = True
            self._queue_bridge.close()
            for stream in list(self._streams.values()):
                if not stream.closed:
                    items = self._teardown_stream_locked(
                        stream,
                        aborts,
                        dropped_reqs,
                        error_msg="adapter closed",
                        error_cause=error_cause,
                    )
                    if items:
                        if stream.pushing > 0:
                            stream.deferred_close.extend(items)
                        else:
                            self._enter_push_locked(stream)
                            to_notify.append((stream, items))
            for _entry, req in self._queued.values():
                dropped_reqs.append(req)
            self._queued.clear()
            self._streams.clear()
        for req in dropped_reqs:
            _release_request_handles(req)
        remaining = list(to_notify)
        pending_fatal: str | None = None
        try:
            while remaining:
                stream, items = remaining.pop(0)
                try:
                    self._push_close_items(stream, items)
                finally:
                    with self._lock:
                        self._exit_push_locked(stream)
        finally:
            if remaining:
                with self._lock:
                    for stream, _items in remaining:
                        self._exit_push_locked(stream)
        self._abort_many(aborts)
        with self._lock:
            pending_fatal = self._ready_pending_fatal_locked()
        if pending_fatal is not None:
            self.notify_fatal_error(pending_fatal)
        with self._submit_cond:
            while any(tid != cur_tid for tid in self._submitting_threads):
                self._submit_cond.wait()

    def _abort_many(self, cids: Sequence[int]) -> None:
        for cid in cids:
            try:
                self._worker.abort_request(cid)
            except Exception as exc:
                logger.warning(f"Failed to abort direct client_id={cid}: {exc}")

    def _ready_pending_fatal_locked(self) -> str | None:
        if (
            self._pending_fatal_msg is not None
            and not self._fatal_notified
            and self._inflight_pushes == 0
            and not self._has_live_entries_locked()
        ):
            return self._pending_fatal_msg
        return None

    def _finish(
        self,
        entry: _Entry,
        err_msg: str | None = None,
        *,
        error_cause: _ErrorCause = "generic",
    ) -> None:
        sink: SessionSink | None = None
        pending_fatal: str | None = None
        with self._lock:
            if entry.state in ("retiring", "terminal"):
                return
            if err_msg is None:
                self._finalize_retire_locked(entry)
                pending_fatal = self._ready_pending_fatal_locked()
            else:
                self._begin_retire_locked(entry)
                sink = self._claim_sink_locked(entry.stream)
                if sink is None:
                    self._finalize_retire_locked(entry)
                    pending_fatal = self._ready_pending_fatal_locked()
        if pending_fatal is not None:
            self.notify_fatal_error(pending_fatal)
        if err_msg is None or sink is None:
            return
        self._push_with_sink(
            entry.stream,
            sink,
            (_err(entry, err_msg, cause=error_cause),),
            (entry,),
        )

    def _detach_stream(self, stream: _Stream) -> None:
        aborts: list[int] = []
        dropped_reqs: list[GenerationRequest] = []
        with self._lock:
            if stream.closed:
                return
            self._teardown_stream_locked(stream, aborts, dropped_reqs)
        for req in dropped_reqs:
            _release_request_handles(req)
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
        """Detach ``stream_id`` (if live) and abort its active engine requests.

        If an already in-flight sink push is subsequently refused by the sink, the sink still
        receives one ``on_backpressure_disconnect`` notice once in-flight pushes finish.
        """
        with self._lock:
            stream = self._streams.get(stream_id)
        if stream is not None:
            self._detach_stream(stream)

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
            else:
                tid = threading.get_ident()
                self._submitting_threads[tid] = self._submitting_threads.get(tid, 0) + 1
        if not queued:
            self._exec_submit(entry, request)
        return cid

    def flush_queued(self) -> int:
        """Submit all currently queued requests in FIFO order and return the count submitted."""
        flushed = 0
        tid = threading.get_ident()
        while True:
            dropped_req: GenerationRequest | None = None
            with self._lock:
                if self._closed or not self._queued:
                    return flushed
                entry, req = self._queued.pop(next(iter(self._queued)))
                if entry.state != "queued":
                    continue
                if not self._live(entry.stream):
                    self._finalize_retire_locked(entry)
                    dropped_req = req
                else:
                    entry.state = "submitting"
                    self._submitting_threads[tid] = self._submitting_threads.get(tid, 0) + 1
            if dropped_req is not None:
                _release_request_handles(dropped_req)
                continue
            if self._exec_submit(entry, req, isolate_errors=True):
                flushed += 1

    def _release_submit_fence(self) -> None:
        tid = threading.get_ident()
        with self._submit_cond:
            remaining = self._submitting_threads.get(tid, 1) - 1
            if remaining <= 0:
                self._submitting_threads.pop(tid, None)
            else:
                self._submitting_threads[tid] = remaining
            self._submit_cond.notify_all()

    def _exec_submit(
        self, entry: _Entry, request: GenerationRequest, *, isolate_errors: bool = False
    ) -> bool:
        try:
            return self._exec_submit_body(entry, request, isolate_errors=isolate_errors)
        finally:
            self._release_submit_fence()

    def _exec_submit_body(
        self, entry: _Entry, request: GenerationRequest, *, isolate_errors: bool = False
    ) -> bool:
        cancel_item: DirectResponseItem | None = None
        cancel_sink: SessionSink | None = None
        with self._lock:
            if (
                self._closed
                or not self._live(entry.stream)
                or entry.state in ("retiring", "terminal")
            ):
                self._finalize_retire_locked(entry)
                skip_submit = True
            elif entry.cancel_req:
                self._begin_retire_locked(entry)
                cancel_sink = self._claim_sink_locked(entry.stream)
                cancel_item = DirectResponseItem(
                    entry.stream.sid, entry.handle, entry.cid, True, False, True
                )
                skip_submit = True
            else:
                skip_submit = False
        if skip_submit:
            _release_request_handles(request)
            if cancel_item is not None:
                self._push_with_sink(entry.stream, cancel_sink, (cancel_item,), (entry,))
            return False
        err = _worker_fatal_error(self._worker)
        if err is not None:
            _release_request_handles(request)
            self._finish(
                entry,
                f"Event loop terminated with error: {err}",
                error_cause="engine_dead",
            )
            return False
        try:
            self._worker.submit(request)
        except Exception as exc:
            enqueued_map = getattr(self._worker, "_client_id_to_request_id", None)
            was_enqueued = isinstance(enqueued_map, dict) and entry.cid in enqueued_map
            if was_enqueued:
                self._abort_many((entry.cid,))
                self._worker._pop_result(entry.cid)
            elif _base_worker_released_handles(self._worker, exc):
                _clear_disagg_handle_attrs(getattr(request, "disaggregated_params", None))
            else:
                _release_request_handles(request)
            if isinstance(exc, RequestError):
                cause: _ErrorCause = (
                    "rejected" if isinstance(exc, RequestRejectedError) else "generic"
                )
                self._finish(entry, str(exc), error_cause=cause)
                return False
            if isolate_errors:
                logger.warning(
                    f"flush_queued failed for stream={entry.stream.sid!r} "
                    f"handle={entry.handle} client_id={entry.cid}: {exc}"
                )
                self._finish(entry, f"Failed to submit request: {exc}")
                return False
            self._finish(entry)
            raise
        err = _worker_fatal_error(self._worker)
        if err is not None and self._worker._pop_result(entry.cid) is not None:
            # The crash broadcast covers only requests already in worker._results.
            self._finish(
                entry,
                f"Event loop terminated with error: {err}",
                error_cause="engine_dead",
            )
            return True
        with self._lock:
            done = entry.state in ("retiring", "terminal")
            active = not done and not self._closed and self._live(entry.stream)
            abort = not done and (entry.cancel_req or not active)
            if not done:
                entry.state, entry.cancel_req = "in_flight", abort
                if not active:
                    self._by_cid.pop(entry.cid, None)
        if done:
            # A final response can retire entry before submit() sets _client_id_to_request_id.
            self._worker._pop_result(entry.cid)
            return True
        if abort:
            self._abort_many((entry.cid,))
        return True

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
                sink_ref = self._claim_sink_locked(stream)
                stream_ref, entry_ref = stream, entry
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
        buckets: dict[int, tuple[_Stream, list[tuple[_Entry, DirectResponseItem]]]] = {}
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
            _, pair_list = buckets.setdefault(id(entry.stream), (entry.stream, []))
            pair_list.append((entry, item))
            if item.is_final or item.is_error:
                done_cids.add(entry.cid)
                if decode_failed and not _response_is_final(rsp):
                    aborts.append(entry.cid)
        deliveries: list[
            tuple[_Stream, SessionSink | None, list[DirectResponseItem], list[_Entry]]
        ] = []
        dropped_late: list[object] = []
        with self._lock:
            for stream, pair_list in buckets.values():
                kept_items: list[DirectResponseItem] = []
                done_entries: list[_Entry] = []
                for entry, item in pair_list:
                    if entry.state in ("retiring", "terminal"):
                        if item.raw_response is not None:
                            dropped_late.append(item.raw_response)
                        continue
                    kept_items.append(item)
                    if item.is_final or item.is_error:
                        done_entries.append(entry)
                if not kept_items:
                    continue
                sink = self._claim_sink_locked(stream)
                retiring: list[_Entry] = []
                for entry in done_entries:
                    if sink is not None:
                        self._begin_retire_locked(entry)
                        retiring.append(entry)
                    else:
                        self._finalize_retire_locked(entry)
                deliveries.append((stream, sink, kept_items, retiring))
        if dropped_late:
            _release_many(dropped_late)
        for stream, sink, items, retiring in deliveries:
            self._push_with_sink(stream, sink, items, retiring)
        if aborts:
            self._abort_many(aborts)

    def handle_fatal_error(self, msg: str) -> None:
        """Fail remaining queued/live entries with ENGINE_DEAD and notify DEAD once drained."""
        with self._lock:
            if self._fatal_notified and not self._has_live_entries_locked():
                return
        self._fail_all_pending(msg)
        notify_now = False
        with self._lock:
            if not self._fatal_notified:
                if self._inflight_pushes > 0 or self._has_live_entries_locked():
                    if self._pending_fatal_msg is None:
                        self._pending_fatal_msg = msg
                else:
                    notify_now = True
        if notify_now:
            self.notify_fatal_error(msg)

    def _on_crash_item(self, error_response: ErrorResponse) -> None:
        self.handle_fatal_error(str(error_response.error_msg))

    def _fail_all_pending(self, msg: str) -> None:
        """Emit terminal ERROR rows for all remaining active entries across live streams before DEAD."""
        buckets: dict[int, tuple[_Stream, SessionSink, list[DirectResponseItem], list[_Entry]]] = {}
        dropped_reqs: list[GenerationRequest] = []
        with self._lock:
            queued_entries = list(self._queued.values())
            self._queued.clear()
            for _entry, req in queued_entries:
                dropped_reqs.append(req)
            for stream in list(self._streams.values()):
                live = self._live(stream)
                for entry in list(stream.entries.values()):
                    if entry.state in ("retiring", "terminal"):
                        continue
                    if live:
                        self._begin_retire_locked(entry)
                        err_item = _err(entry, msg, cause="engine_dead")
                        bucket = buckets.get(id(stream))
                        if bucket is not None:
                            bucket[2].append(err_item)
                            bucket[3].append(entry)
                        elif stream.pushing > 0:
                            stream.deferred_fatal.append(err_item)
                            stream.deferred_fatal_entries.append(entry)
                        else:
                            sink = self._claim_sink_locked(stream)
                            assert sink is not None
                            buckets[id(stream)] = (stream, sink, [err_item], [entry])
                    else:
                        self._finalize_retire_locked(entry)
        for req in dropped_reqs:
            _release_request_handles(req)
        for stream, sink, items, retiring in buckets.values():
            self._push_with_sink(stream, sink, items, retiring)

    def _record_push_failure_locked(
        self,
        stream: _Stream,
        reason: str,
        refused_aborts: list[int],
        refused_reqs: list[GenerationRequest],
    ) -> None:
        if not stream.closed:
            self._teardown_stream_locked(stream, refused_aborts, refused_reqs)
        for entry in stream.deferred_fatal_entries:
            self._finalize_retire_locked(entry)
        stream.deferred_fatal_entries.clear()
        stream.deferred_fatal.clear()
        stream.deferred_close.clear()
        stream.deferred_disconnect = stream.deferred_disconnect or reason

    def _complete_push_and_drain(
        self,
        stream: _Stream,
        sink: SessionSink,
        retiring: Sequence[_Entry],
        *,
        ok: bool,
        reason: str | None,
    ) -> None:
        refused_aborts: list[int] = []
        refused_reqs: list[GenerationRequest] = []
        deferred_disconnect: str | None = None
        pending_fatal: str | None = None
        cur_retiring: Sequence[_Entry] = retiring
        cur_ok = ok
        cur_reason = reason
        exited = False
        try:
            while True:
                next_fatal: list[DirectResponseItem] = []
                next_fatal_entries: list[_Entry] = []
                next_close: list[DirectResponseItem] = []
                with self._lock:
                    for entry in cur_retiring:
                        self._finalize_retire_locked(entry)
                    cur_retiring = ()
                    if not cur_ok and cur_reason is not None:
                        self._record_push_failure_locked(
                            stream, cur_reason, refused_aborts, refused_reqs
                        )
                    cur_ok = True
                    cur_reason = None
                    if stream.pushing == 1 and stream.deferred_fatal:
                        next_fatal = stream.deferred_fatal
                        next_fatal_entries = stream.deferred_fatal_entries
                        stream.deferred_fatal = []
                        stream.deferred_fatal_entries = []
                    elif stream.pushing == 1 and stream.deferred_close:
                        next_close = stream.deferred_close
                        stream.deferred_close = []
                    else:
                        if stream.pushing == 1 and stream.deferred_disconnect is not None:
                            deferred_disconnect = stream.deferred_disconnect
                            stream.deferred_disconnect = None
                        self._exit_push_locked(stream)
                        exited = True
                        pending_fatal = self._ready_pending_fatal_locked()
                        break
                if next_fatal:
                    cur_retiring = next_fatal_entries
                    cur_ok, cur_reason = self._try_sink_push(
                        stream, sink, next_fatal, phase="fatal flush"
                    )
                elif next_close:
                    self._push_close_items(stream, next_close)
        finally:
            if not exited:
                with self._lock:
                    for entry in cur_retiring:
                        self._finalize_retire_locked(entry)
                    self._exit_push_locked(stream)
        for req in refused_reqs:
            _release_request_handles(req)
        if deferred_disconnect is not None:
            self._notify_disconnect(stream, deferred_disconnect)
        if refused_aborts:
            self._abort_many(refused_aborts)
        if pending_fatal is not None:
            self.notify_fatal_error(pending_fatal)

    def _push_with_sink(
        self,
        stream: _Stream,
        sink: SessionSink | None,
        items: Sequence[DirectResponseItem],
        retiring: Sequence[_Entry] = (),
    ) -> bool:
        if sink is None:
            try:
                _release_many([item.raw_response for item in items])
                return False
            finally:
                if retiring:
                    with self._lock:
                        for entry in retiring:
                            self._finalize_retire_locked(entry)
                        pending_fatal = self._ready_pending_fatal_locked()
                    if pending_fatal is not None:
                        self.notify_fatal_error(pending_fatal)
        ok = False
        reason: str | None = None
        try:
            ok, reason = self._try_sink_push(stream, sink, items)
            if not ok:
                _release_many([item.raw_response for item in items])
            return ok
        finally:
            self._complete_push_and_drain(stream, sink, retiring, ok=ok, reason=reason)
