# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct rank-0 worker adapter supporting step-batched and per-request dispatch."""

from __future__ import annotations

import asyncio
import contextlib
import enum
import itertools
import os
import threading
from collections import deque
from collections.abc import AsyncIterator, Iterator, Sequence
from dataclasses import dataclass, field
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


@dataclass(frozen=True, slots=True)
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
    sequence_index: int = 0


class SessionSink(Protocol):
    def try_push_batch(self, items: Sequence[DirectResponseItem]) -> bool: ...
    def on_backpressure_disconnect(self, reason: str) -> None: ...


class _OutProto(Protocol):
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


@dataclass(slots=True)
class _Stream:
    sid: str
    sink: SessionSink
    entries: dict[int, _Entry] = field(default_factory=dict)
    retired_hi: int = -1
    retired: set[int] = field(default_factory=set)
    tasks: set[asyncio.Task[None]] = field(default_factory=set)
    closed: bool = False


@dataclass(slots=True)
class _Entry:
    stream: _Stream
    handle: int
    cid: int
    state: _State
    cancel_req: bool = False
    res: _GenResultProto | None = None


def _bad_h(h: object) -> bool:
    return isinstance(h, bool) or not isinstance(h, int) or h < 0


def _release_many(rsps: Sequence[object]) -> None:
    rel = None
    for r in rsps:
        if r is not None and hasattr(getattr(r, "result", None), "_py_result"):
            if rel is None:
                from tensorrt_llm._torch.pyexecutor.llm_request import release_undelivered_response

                rel = release_undelivered_response
            rel(r)


def _wake(tasks: Sequence[asyncio.Task[None]], wake: Sequence[tuple[int, object]]) -> None:
    for t in tasks:
        if not t.done():
            with contextlib.suppress(RuntimeError):
                t.get_loop().call_soon_threadsafe(t.cancel)
    for cid, res in wake:
        q = getattr(res, "queue", None)
        if getattr(res, "aqueue", None) is None and callable(p := getattr(q, "put_nowait", None)):
            with contextlib.suppress(Exception):
                p(ErrorResponse(cid, "stream detached", cid))


def _err(e: _Entry, msg: str, raw: object = None) -> DirectResponseItem:
    return DirectResponseItem(e.stream.sid, e.handle, e.cid, True, True, False, msg, (), raw)


def _from_rsp(e: _Entry, rsp: object) -> DirectResponseItem:
    if isinstance(rsp, ErrorResponse):
        return _err(e, str(rsp.error_msg), rsp)
    inner = getattr(rsp, "_response", rsp)
    if callable(he := getattr(inner, "has_error", None)) and he():
        return _err(e, str(getattr(inner, "error_msg", "engine error")), rsp)
    res = getattr(inner, "result", None)
    if isinstance(getattr(res, "_result", None), bytes):
        if callable(d := getattr(res, "deserialize", None)):
            d()
    toks = tuple(tuple(int(t) for t in s) for s in (getattr(res, "output_token_ids", ()) or ()))
    rsn, done = getattr(res, "finish_reasons", ()) or (), bool(getattr(res, "is_final", False))
    canc = done and bool(rsn)
    canc = canc and all(
        (getattr(r, "name", None) or str(r)).upper().endswith("CANCELLED") for r in rsn
    )
    sid, seq = e.stream.sid, int(getattr(res, "sequence_index", 0) or 0)
    return DirectResponseItem(sid, e.handle, e.cid, done, False, canc, None, toks, rsp, seq)


def _from_step(e: _Entry, step: _GenResultProto, prev: dict[int, int]) -> DirectResponseItem:
    if err := getattr(step, "_error_msg", None):
        return _err(e, str(err), step)
    outs, deltas = step.outputs, []
    for o in outs:
        if (diff := getattr(o, "token_ids_diff", None)) is not None:
            deltas.append(tuple(int(t) for t in diff))
        else:
            ids, key = o.token_ids or (), id(o)
            p = prev.get(key, 0)
            deltas.append(tuple(int(t) for t in (ids[p:] if len(ids) >= p else ())))
            prev[key] = len(ids)
    done = bool(step.finished)
    canc = done and bool(outs) and all(o.finish_reason == "cancelled" for o in outs)
    sid, toks = e.stream.sid, tuple(deltas)
    return DirectResponseItem(sid, e.handle, e.cid, done, False, canc, None, toks, step)


class DirectWorkerAdapter:
    """In-process adapter between direct gRPC streams and a rank-0 BaseWorker."""

    def __init__(
        self,
        worker: DirectWorkerProtocol,
        *,
        mode: DirectDispatchMode = DirectDispatchMode.STEP_BATCHED,
        max_sync_consumers: int = 128,
        confirm_client_delivery: bool | None = None,
    ) -> None:
        self._worker, self.mode, self._lock, self._closed = worker, mode, threading.Lock(), False
        self._max_sync = max_sync_consumers
        ws = os.environ.get("OMPI_COMM_WORLD_SIZE") or os.environ.get("PMI_SIZE") or "1"
        ws = os.environ.get("SLURM_NTASKS", ws) if ws == "1" else ws
        self._confirm = (ws == "1") if confirm_client_delivery is None else confirm_client_delivery
        self._next_cid = itertools.count(1)
        self._streams: dict[str, _Stream] = {}
        self._by_cid: dict[int, _Entry] = {}
        self._queued: deque[tuple[_Entry, GenerationRequest]] = deque()
        self._sync_threads: set[threading.Thread] = set()
        cb = self._on_step_batch if mode is DirectDispatchMode.STEP_BATCHED else None
        worker._await_response_helper.set_direct_batch_handler(cb, self._on_event_loop_error)

    def _live(self, s: _Stream | None) -> bool:
        return s is not None and not s.closed and self._streams.get(s.sid) is s

    def _retire(self, e: _Entry) -> bool:
        was_term, e.state, e.res, s = e.state == "terminal", "terminal", None, e.stream
        self._by_cid.pop(e.cid, None)
        if s.entries.get(e.handle) is e:
            del s.entries[e.handle]
        if e.handle > s.retired_hi and len(s.retired) < 65536:
            s.retired.add(e.handle)
            while s.retired_hi + 1 in s.retired:
                s.retired_hi += 1
                s.retired.discard(s.retired_hi)
        return was_term

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed, streams = True, list(self._streams.values())
            self._queued.clear()
        self._worker._await_response_helper.set_direct_batch_handler(
            _release_many, lambda _e: False
        )
        for s in streams:
            self._detach_stream(s, reason=None)
        with self._lock:
            threads = list(self._sync_threads)
        for t in threads:
            if t is not threading.current_thread() and t.ident is not None:
                t.join(timeout=5.0)

    def _abort_many(self, cids: Sequence[int]) -> None:
        for cid in cids:
            try:
                self._worker.abort_request(cid)
            except Exception as exc:
                logger.warning(f"Failed to abort direct client_id={cid}: {exc}")

    def _finish(self, e: _Entry, err_msg: str | None = None, *, pop_worker: bool = False) -> None:
        with self._lock:
            was_term = self._retire(e)
        if pop_worker:
            self._worker._pop_result(e.cid)
        if err_msg is not None and not was_term:
            self._push(e.stream, (_err(e, err_msg),))

    def _detach_stream(self, s: _Stream, *, reason: str | None) -> None:
        aborts: list[int] = []
        wake: list[tuple[int, object]] = []
        with self._lock:
            if s.closed:
                return
            s.closed, sink, tasks = True, s.sink, list(s.tasks)
            if self._streams.get(s.sid) is s:
                del self._streams[s.sid]
            for e in s.entries.values():
                if e.state == "in_flight" and not e.cancel_req:
                    aborts.append(e.cid)
                if e.res is not None:
                    wake.append((e.cid, e.res))
                e.cancel_req, e.res = True, None
                e.state = "terminal" if e.state == "queued" else e.state
                self._by_cid.pop(e.cid, None)
            s.entries.clear()
            s.retired.clear()
        if reason is not None:
            try:
                sink.on_backpressure_disconnect(reason)
            except Exception as exc:
                logger.warning(f"on_backpressure_disconnect failed for {s.sid!r}: {exc}")
        self._abort_many(aborts)
        _wake(tasks, wake)

    def register_stream(self, stream_id: str, sink: SessionSink) -> None:
        if not isinstance(stream_id, str) or not stream_id:
            raise ValueError("stream_id must be a non-empty string")
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectWorkerAdapter is closed")
            if self._live(self._streams.get(stream_id)):
                raise ValueError(f"stream_id {stream_id!r} is already registered")
            self._streams[stream_id] = _Stream(stream_id, sink)

    def unregister_stream(self, stream_id: str) -> None:
        with self._lock:
            s = self._streams.get(stream_id)
        if s is not None:
            self._detach_stream(s, reason=None)

    def resolve_client_id(self, stream_id: str, handle: int) -> int | None:
        with self._lock:
            s = None if _bad_h(handle) else self._streams.get(stream_id)
            return s.entries[handle].cid if s and self._live(s) and handle in s.entries else None

    def resolve_stream_handle(self, client_id: int) -> tuple[str, int] | None:
        with self._lock:
            e = self._by_cid.get(client_id)
            return (e.stream.sid, e.handle) if e is not None else None

    def submit_request(
        self, stream_id: str, handle: int, request: GenerationRequest, *, queued: bool = False
    ) -> int:
        if _bad_h(handle):
            raise ValueError(f"handle must be a non-negative integer, got {handle!r}")
        if request.id is not None:
            raise ValueError(f"GenerationRequest already has an id: {request.id}")
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectWorkerAdapter is closed")
            s = self._streams.get(stream_id)
            if s is None or not self._live(s):
                raise KeyError(f"Unknown or disconnected stream_id {stream_id!r}")
            if handle in s.entries or handle <= s.retired_hi or handle in s.retired:
                raise ValueError(f"Duplicate handle {handle} on stream {stream_id!r}")
            cid = next(self._next_cid)
            request.set_id(cid)
            e = _Entry(s, handle, cid, "queued" if queued else "submitting")
            s.entries[handle] = self._by_cid[cid] = e
            if queued:
                self._queued.append((e, request))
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
            done = e.state == "terminal"
            active = not done and self._live(e.stream)
            abort = not done and (e.cancel_req or not active)
            if not done:
                e.state, e.cancel_req = "in_flight", abort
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
        if _bad_h(handle):
            return CancelOutcome.NOT_FOUND
        item, abort_cid, s_ref = None, None, None
        with self._lock:
            s = self._streams.get(stream_id)
            if s is None or not self._live(s):
                return CancelOutcome.NOT_FOUND
            if (e := s.entries.get(handle)) is None:
                retired = handle <= s.retired_hi or handle in s.retired
                return CancelOutcome.ALREADY_TERMINAL if retired else CancelOutcome.NOT_FOUND
            if e.state == "terminal" or (e.state == "in_flight" and e.cancel_req):
                return CancelOutcome.ALREADY_TERMINAL
            e.cancel_req = True
            if e.state == "queued":
                self._retire(e)
                s_ref, out = s, CancelOutcome.CANCELLED_QUEUED
                item = DirectResponseItem(s.sid, e.handle, e.cid, True, False, True)
            elif e.state == "submitting":
                out = CancelOutcome.DEFERRED_TO_SUBMIT
            else:
                abort_cid, out = e.cid, CancelOutcome.ABORTED_IN_FLIGHT
        if item is not None and s_ref is not None:
            self._push(s_ref, (item,))
        elif abort_cid is not None:
            self._abort_many((abort_cid,))
        return out

    def _on_step_batch(self, responses: Sequence[object]) -> None:
        matched: list[tuple[_Entry, object]] = []
        dropped: list[object] = []
        with self._lock:
            for r in responses:
                cid = getattr(r, "client_id", None)
                e = self._by_cid.get(int(cid)) if cid is not None else None
                if e is not None and self._live(e.stream):
                    matched.append((e, r))
                else:
                    dropped.append(r)
        _release_many(dropped)
        buckets: dict[int, tuple[_Stream, list[DirectResponseItem]]] = {}
        done: list[_Entry] = []
        for e, rsp in matched:
            try:
                item = _from_rsp(e, rsp)
            except Exception as exc:
                logger.warning(f"Failed to decode response for client_id={e.cid}: {exc}")
                _release_many((rsp,))
                item = _err(e, f"Failed to decode response: {exc}")
            buckets.setdefault(id(e.stream), (e.stream, []))[1].append(item)
            if item.is_final or item.is_error:
                done.append(e)
        if done:
            with self._lock:
                for e in done:
                    self._retire(e)
        for stream, items in buckets.values():
            self._push(stream, items)

    def _on_event_loop_error(self, error: BaseException) -> bool:
        msg = f"Event loop terminated with error: {error}"
        buckets: dict[int, tuple[_Stream, list[DirectResponseItem]]] = {}
        inf_keys: set[int] = set()
        tasks: list[asyncio.Task[None]] = []
        wake: list[tuple[int, object]] = []
        with self._lock:
            for e in list(self._by_cid.values()):
                if e.res is not None:
                    wake.append((e.cid, e.res))
                if self._live(e.stream):
                    key = id(e.stream)
                    if key not in buckets:
                        buckets[key] = (e.stream, [])
                        tasks.extend(e.stream.tasks)
                    buckets[key][1].append(_err(e, msg))
                    if e.state in ("submitting", "in_flight"):
                        inf_keys.add(key)
                self._retire(e)
        _wake(tasks, wake)
        ok = False
        for key, (stream, items) in buckets.items():
            if self._push(stream, items) and key in inf_keys:
                ok = True
        return self._confirm and ok

    def _push(self, stream: _Stream, items: Sequence[DirectResponseItem]) -> bool:
        with self._lock:
            sink = stream.sink if self._live(stream) else None
        if sink is None:
            _release_many([i.raw_response for i in items])
            return False
        try:
            if sink.try_push_batch(items):
                return True
            reason = "slow consumer backpressure"
        except Exception as exc:
            logger.warning(f"Direct stream {stream.sid!r} sink failed: {exc}")
            reason = f"sink error: {exc}"
        _release_many([i.raw_response for i in items])
        self._detach_stream(stream, reason=reason)
        return False

    def _start_consumer(self, e: _Entry, res: _GenResultProto) -> None:
        prev: dict[int, int] = {}
        stream = e.stream

        def _emit(step: _GenResultProto) -> bool:
            with self._lock:
                if e.state == "terminal" or not self._live(stream):
                    return False
            item = _from_step(e, step, prev)
            if item.is_final or item.is_error:
                self._finish(e, pop_worker=True)
            return self._push(stream, (item,)) and not (item.is_final or item.is_error)

        def _drop_task(dt: asyncio.Task[None]) -> None:
            with self._lock:
                stream.tasks.discard(dt)

        async def _arun() -> None:
            try:
                async for step in res:
                    if not _emit(step):
                        break
            except Exception as exc:
                self._finish(e, str(exc), pop_worker=True)
            finally:
                self._finish(e, pop_worker=True)

        def _srun() -> None:
            try:
                for step in res:
                    if not _emit(step):
                        break
            except Exception as exc:
                self._finish(e, str(exc), pop_worker=True)
            finally:
                self._finish(e, pop_worker=True)
                with self._lock:
                    self._sync_threads.discard(threading.current_thread())

        loop: asyncio.AbstractEventLoop | None = None
        with contextlib.suppress(RuntimeError):
            loop = asyncio.get_running_loop()
        t: threading.Thread | None = None
        with self._lock:
            if not self._live(stream):
                return
            e.res = res
            if loop is not None and getattr(res, "aqueue", None) is not None:
                task = loop.create_task(_arun())
                stream.tasks.add(task)
                task.add_done_callback(_drop_task)
                return
            if len(self._sync_threads) < self._max_sync:
                t = threading.Thread(target=_srun, daemon=True)
                self._sync_threads.add(t)
        try:
            if t is None:
                raise RuntimeError("DirectWorkerAdapter max_sync_consumers limit reached")
            t.start()
        except Exception as exc:
            with self._lock:
                if t is not None:
                    self._sync_threads.discard(t)
            self._abort_many((e.cid,))
            self._finish(e, str(exc), pop_worker=True)
            raise
