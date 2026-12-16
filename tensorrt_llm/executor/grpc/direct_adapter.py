# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct rank-0 worker adapter supporting step-batched and per-request dispatch."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import enum
import itertools
import threading
from collections import deque
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import TYPE_CHECKING, Literal, Protocol

from tensorrt_llm.logger import logger

from ..request import GenerationRequest
from ..utils import ErrorResponse, RequestError

if TYPE_CHECKING:
    from ..base_worker import AwaitResponseHelper

_State = Literal["queued", "submitting", "in_flight", "terminal"]


class DirectDispatchMode(enum.Enum):
    STEP_BATCHED = "step_batched"
    PER_REQUEST = "per_request"


class CancelOutcome(enum.Enum):
    NOT_FOUND = "not_found"
    CANCELLED_QUEUED = "cancelled_queued"
    ABORTED_IN_FLIGHT = "aborted_in_flight"
    DEFERRED_TO_SUBMIT = "deferred_to_submit"
    ALREADY_TERMINAL = "already_terminal"


@dataclasses.dataclass(frozen=True, slots=True)
class DirectResponseItem:
    stream_id: str
    handle: int
    client_id: int
    is_final: bool
    is_error: bool = False
    is_cancelled: bool = False
    error_message: str | None = None
    token_ids: tuple[tuple[int, ...], ...] = ()
    raw_response: object = None


class SessionSink(Protocol):
    def try_push_batch(self, items: Sequence[DirectResponseItem]) -> bool: ...
    def on_backpressure_disconnect(self, reason: str) -> None: ...


class _OutProto(Protocol):
    index: int

    @property
    def token_ids(self) -> Sequence[int] | None: ...
    @property
    def finish_reason(self) -> str | None: ...


class _GenResultProto(Protocol):
    @property
    def outputs(self) -> Sequence[_OutProto]: ...
    @property
    def finished(self) -> bool: ...
    def __iter__(self) -> Iterator[_GenResultProto]: ...
    def __aiter__(self) -> AsyncIterator[_GenResultProto]: ...


class DirectWorkerProtocol(Protocol):
    _await_response_helper: AwaitResponseHelper

    def submit(self, request: GenerationRequest) -> _GenResultProto | None: ...
    def abort_request(self, client_id: int) -> None: ...
    def _pop_result(self, client_id: int) -> object: ...


@dataclasses.dataclass(slots=True)
class _Entry:
    sid: str
    handle: int
    cid: int
    state: _State
    cancel_req: bool = False
    res: _GenResultProto | None = None


@dataclasses.dataclass(slots=True)
class _Stream:
    sink: SessionSink
    entries: dict[int, _Entry] = dataclasses.field(default_factory=dict)
    consumers: set[threading.Thread | asyncio.Task[None]] = dataclasses.field(default_factory=set)
    closed: bool = False


def _err(e: _Entry, msg: str, raw: object = None) -> DirectResponseItem:
    return DirectResponseItem(e.sid, e.handle, e.cid, True, True, False, msg, (), raw)


def _from_rsp(e: _Entry, rsp: object) -> DirectResponseItem:
    if isinstance(rsp, ErrorResponse):
        return _err(e, str(rsp.error_msg), rsp)
    inner = getattr(rsp, "_response", rsp)
    if callable(has_err := getattr(inner, "has_error", None)) and has_err():
        return _err(e, str(getattr(inner, "error_msg", "engine error")), rsp)
    res = getattr(inner, "result", None)
    if isinstance(getattr(res, "_result", None), bytes):
        if callable(deser := getattr(res, "deserialize", None)):
            deser()
    toks = tuple(tuple(int(t) for t in s) for s in (getattr(res, "output_token_ids", ()) or ()))
    rsn = getattr(res, "finish_reasons", ()) or ()
    canc = bool(rsn) and all(
        (getattr(r, "name", None) or str(r)).upper().endswith("CANCELLED") for r in rsn
    )
    done = bool(getattr(res, "is_final", False))
    return DirectResponseItem(e.sid, e.handle, e.cid, done, False, canc, None, toks, rsp)


def _from_step(e: _Entry, step: _GenResultProto, prev: dict[int, int]) -> DirectResponseItem:
    if err := getattr(step, "_error_msg", None):
        return _err(e, str(err), step)
    deltas: list[tuple[int, ...]] = []
    for o in step.outputs:
        ids = o.token_ids or ()
        p = prev.get(o.index, 0)
        deltas.append(tuple(int(t) for t in (ids[p:] if len(ids) >= p else ids)))
        prev[o.index] = len(ids)
    done = bool(step.finished)
    canc = done and bool(step.outputs) and all(o.finish_reason == "cancelled" for o in step.outputs)
    return DirectResponseItem(e.sid, e.handle, e.cid, done, False, canc, None, tuple(deltas), step)


class DirectWorkerAdapter:
    """In-process adapter between direct gRPC streams and a rank-0 BaseWorker."""

    def __init__(
        self,
        worker: DirectWorkerProtocol,
        *,
        mode: DirectDispatchMode = DirectDispatchMode.STEP_BATCHED,
    ) -> None:
        self._worker, self.mode, self._lock, self._closed = worker, mode, threading.Lock(), False
        self._next_cid = itertools.count(1)
        self._streams: dict[str, _Stream] = {}
        self._by_cid: dict[int, _Entry] = {}
        self._queued: deque[tuple[_Entry, GenerationRequest]] = deque()
        if mode is DirectDispatchMode.STEP_BATCHED:
            worker._await_response_helper.set_direct_batch_handler(
                self._on_step_batch, self._on_event_loop_error
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed, sids = True, list(self._streams)
        threads = [t for sid in sids for t in self._detach(sid, purge=True)]
        if self.mode is DirectDispatchMode.STEP_BATCHED:
            self._worker._await_response_helper.set_direct_batch_handler(None, None)
        for t in threads:
            if t is not threading.current_thread():
                t.join(timeout=5.0)

    def _abort_many(self, cids: Sequence[int]) -> None:
        for cid in cids:
            try:
                self._worker.abort_request(cid)
            except Exception as exc:
                logger.warning(f"Failed to abort direct client_id={cid}: {exc}")

    def _finish(self, e: _Entry, err_msg: str | None = None) -> None:
        with self._lock:
            e.state = "terminal"
            self._by_cid.pop(e.cid, None)
        if err_msg is not None:
            self._push(e.sid, (_err(e, err_msg),))

    def _detach(
        self, sid: str, *, purge: bool, reason: str | None = None
    ) -> list[threading.Thread]:
        aborts: list[int] = []
        wake: list[tuple[int, _GenResultProto]] = []
        with self._lock:
            s = self._streams.pop(sid, None) if purge else self._streams.get(sid)
            if s is None or (not purge and s.closed):
                return []
            s.closed, sink, consumers = True, s.sink, list(s.consumers)
            for e in s.entries.values():
                if e.state == "in_flight" and not e.cancel_req:
                    aborts.append(e.cid)
                e.state, e.cancel_req = ("terminal" if e.state == "queued" else e.state), True
                if e.res is not None:
                    wake.append((e.cid, e.res))
                self._by_cid.pop(e.cid, None)
        if reason is not None:
            try:
                sink.on_backpressure_disconnect(reason)
            except Exception as exc:
                logger.warning(f"on_backpressure_disconnect failed for {sid!r}: {exc}")
        self._abort_many(aborts)
        for c in consumers:
            if isinstance(c, asyncio.Task) and not c.done():
                with contextlib.suppress(RuntimeError):
                    c.get_loop().call_soon_threadsafe(c.cancel)
        for cid, res in wake:
            if getattr(res, "aqueue", None) is None and callable(
                put := getattr(getattr(res, "queue", None), "put_nowait", None)
            ):
                with contextlib.suppress(Exception):
                    put(ErrorResponse(cid, "stream detached", cid))
        return [c for c in consumers if isinstance(c, threading.Thread)]

    def register_stream(self, stream_id: str, sink: SessionSink) -> None:
        if not stream_id:
            raise ValueError("stream_id must be a non-empty string")
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectWorkerAdapter is closed")
            if (cur := self._streams.get(stream_id)) and not cur.closed:
                raise ValueError(f"stream_id {stream_id!r} is already registered")
            self._streams[stream_id] = _Stream(sink)

    def unregister_stream(self, stream_id: str) -> None:
        self._detach(stream_id, purge=True)

    def resolve_client_id(self, stream_id: str, handle: int) -> int | None:
        with self._lock:
            s = self._streams.get(stream_id)
            return s.entries[handle].cid if s and handle in s.entries else None

    def resolve_stream_handle(self, client_id: int) -> tuple[str, int] | None:
        with self._lock:
            e = self._by_cid.get(client_id)
            return (e.sid, e.handle) if e else None

    def submit_request(
        self, stream_id: str, handle: int, request: GenerationRequest, *, queued: bool = False
    ) -> int:
        if isinstance(handle, bool) or not isinstance(handle, int) or handle < 0:
            raise ValueError(f"handle must be a non-negative integer, got {handle!r}")
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectWorkerAdapter is closed")
            if not (s := self._streams.get(stream_id)) or s.closed:
                raise KeyError(f"Unknown or disconnected stream_id {stream_id!r}")
            if handle in s.entries:
                raise ValueError(f"Duplicate handle {handle} on stream {stream_id!r}")
            cid = next(self._next_cid)
            e = _Entry(stream_id, handle, cid, "queued" if queued else "submitting")
            s.entries[handle] = self._by_cid[cid] = e
            if queued:
                self._queued.append((e, request))
        request.set_id(cid)
        if not queued:
            self._exec_submit(e, request)
        return cid

    def flush_queued(self) -> int:
        n = 0
        while True:
            with self._lock:
                if not self._queued:
                    return n
                e, req = self._queued.popleft()
                if e.state != "queued":
                    continue
                e.state = "submitting"
            self._exec_submit(e, req)
            n += 1

    def _exec_submit(self, e: _Entry, request: GenerationRequest) -> None:
        try:
            res = self._worker.submit(request)
        except RequestError as exc:
            self._finish(e, str(exc))
            return
        except Exception:
            self._finish(e)
            raise
        with self._lock:
            active = bool((s := self._streams.get(e.sid)) and not s.closed)
            done = e.state == "terminal"
            abort = not done and (e.cancel_req or not active)
            if not done:
                e.state, e.cancel_req = "in_flight", e.cancel_req or abort
                if not active:
                    self._by_cid.pop(e.cid, None)
        if done:
            self._worker._pop_result(e.cid)
            return
        if abort:
            self._abort_many((e.cid,))
        if self.mode is DirectDispatchMode.PER_REQUEST and res is not None and active:
            self._start_consumer(e, res)

    def cancel(self, stream_id: str, handle: int) -> CancelOutcome:
        item: DirectResponseItem | None = None
        abort_cid: int | None = None
        with self._lock:
            s = self._streams.get(stream_id)
            if (e := s.entries.get(handle) if s else None) is None:
                return CancelOutcome.NOT_FOUND
            if e.state == "terminal" or (e.state == "in_flight" and e.cancel_req):
                return CancelOutcome.ALREADY_TERMINAL
            e.cancel_req = True
            if e.state == "queued":
                e.state = "terminal"
                self._by_cid.pop(e.cid, None)
                item = DirectResponseItem(e.sid, e.handle, e.cid, True, False, True)
                out = CancelOutcome.CANCELLED_QUEUED
            elif e.state == "submitting":
                out = CancelOutcome.DEFERRED_TO_SUBMIT
            else:
                abort_cid, out = e.cid, CancelOutcome.ABORTED_IN_FLIGHT
        if item is not None:
            self._push(stream_id, (item,))
        elif abort_cid is not None:
            self._abort_many((abort_cid,))
        return out

    def _on_step_batch(self, responses: Sequence[object]) -> None:
        matched: list[tuple[_Entry, object]] = []
        with self._lock:
            for r in responses:
                cid = getattr(r, "client_id", None)
                if cid is not None and (e := self._by_cid.get(int(cid))) is not None:
                    if (s := self._streams.get(e.sid)) is not None and not s.closed:
                        matched.append((e, r))
        buckets: dict[str, list[DirectResponseItem]] = {}
        done: list[_Entry] = []
        for e, rsp in matched:
            item = _from_rsp(e, rsp)
            buckets.setdefault(e.sid, []).append(item)
            if item.is_final or item.is_error:
                done.append(e)
        if done:
            with self._lock:
                for e in done:
                    e.state = "terminal"
                    self._by_cid.pop(e.cid, None)
        for sid, items in buckets.items():
            self._push(sid, items)

    def _on_event_loop_error(self, error: BaseException) -> bool:
        msg = f"Event loop terminated with error: {error}"
        buckets: dict[str, list[DirectResponseItem]] = {}
        with self._lock:
            active, self._by_cid = list(self._by_cid.values()), {}
            for e in active:
                e.state = "terminal"
                if (s := self._streams.get(e.sid)) is not None and not s.closed:
                    buckets.setdefault(e.sid, []).append(_err(e, msg))
        return sum(self._push(sid, items) for sid, items in buckets.items()) > 0

    def _push(self, sid: str, items: Sequence[DirectResponseItem]) -> bool:
        with self._lock:
            if (s := self._streams.get(sid)) is None or s.closed:
                return False
            sink = s.sink
        try:
            if sink.try_push_batch(items):
                return True
            reason = "slow consumer backpressure"
        except Exception as exc:
            logger.warning(f"Direct stream {sid!r} sink failed: {exc}")
            reason = f"sink error: {exc}"
        self._detach(sid, purge=False, reason=reason)
        return False

    def _start_consumer(self, e: _Entry, res: _GenResultProto) -> None:
        prev: dict[int, int] = {}

        def _emit(step: _GenResultProto) -> bool:
            item = _from_step(e, step, prev)
            done = item.is_final or item.is_error
            if done:
                self._finish(e)
            return self._push(e.sid, (item,)) and not done

        def _drop(s: _Stream, c: threading.Thread | asyncio.Task[None]) -> None:
            with self._lock:
                s.consumers.discard(c)

        async def _arun() -> None:
            try:
                async for step in res:
                    if not _emit(step):
                        break
            except Exception as exc:
                self._finish(e, str(exc))
            finally:
                self._finish(e)

        def _srun(s: _Stream) -> None:
            try:
                for step in res:
                    if not _emit(step):
                        break
            except Exception as exc:
                self._finish(e, str(exc))
            finally:
                self._finish(e)
                _drop(s, threading.current_thread())

        loop: asyncio.AbstractEventLoop | None = None
        with contextlib.suppress(RuntimeError):
            loop = asyncio.get_running_loop()
        with self._lock:
            if (s := self._streams.get(e.sid)) is None or s.closed:
                return
            e.res = res
            if loop is not None and getattr(res, "aqueue", None) is not None:
                task = loop.create_task(_arun())
                s.consumers.add(task)
                task.add_done_callback(lambda t: _drop(s, t))
                return
            t = threading.Thread(target=_srun, args=(s,), daemon=True)
            s.consumers.add(t)
        t.start()
