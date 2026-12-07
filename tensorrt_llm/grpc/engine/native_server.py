# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-0 native C++ gRPC Callback transport bridge for ``trtllm.engine.v1`` (v1.1).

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
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import ModuleType

import grpc
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb

logger = logging.getLogger(__name__)

_NATIVE_MOD_CACHE: ModuleType | None = None
_NATIVE_MOD_PROBED = False


def load_native_module() -> ModuleType | None:
    """Resolve the compiled nanobind ``engine_service`` module if available."""
    global _NATIVE_MOD_CACHE, _NATIVE_MOD_PROBED
    if _NATIVE_MOD_PROBED:
        return _NATIVE_MOD_CACHE
    _NATIVE_MOD_PROBED = True

    # 1. Explicit shared-library path override (for standalone build artifacts / cluster tests).
    override = os.getenv("TLLM_ENGINE_GRPC_NATIVE_SO", "").strip()
    if override and os.path.isfile(override):
        try:
            spec = importlib.util.spec_from_file_location("_engine_service_native", override)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _NATIVE_MOD_CACHE = mod
                return mod
        except Exception as exc:
            logger.warning("Failed to load TLLM_ENGINE_GRPC_NATIVE_SO=%s: %s", override, exc)

    # 2. In-tree nanobind submodule inside tensorrt_llm.bindings.internal.engine_service.
    try:
        from tensorrt_llm.bindings.internal import (
            engine_service as mod,  # type: ignore[attr-defined]
        )

        _NATIVE_MOD_CACHE = mod
        return mod
    except Exception:
        pass

    # 3. Standalone _engine_service_native alongside executor/native or on sys.path.
    try:
        mod = importlib.import_module("_engine_service_native")
        _NATIVE_MOD_CACHE = mod
        return mod
    except Exception:
        pass

    native_dir = Path(__file__).resolve().parents[2] / "executor" / "native"
    for cand in sorted(native_dir.glob("_engine_service_native*.so")):
        try:
            spec = importlib.util.spec_from_file_location("_engine_service_native", str(cand))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _NATIVE_MOD_CACHE = mod
                return mod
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

    def __init__(self, metadata: list[tuple[str, str | bytes]]) -> None:
        self._metadata = tuple(metadata)
        self._cancelled = False
        self._code = grpc.StatusCode.OK
        self._details = ""

    def invocation_metadata(self) -> tuple[tuple[str, str | bytes], ...]:
        return self._metadata

    def cancelled(self) -> bool:
        return self._cancelled

    def mark_cancelled(self) -> None:
        self._cancelled = True

    def set_code(self, code: grpc.StatusCode) -> None:
        self._code = code

    def set_details(self, details: str) -> None:
        self._details = str(details)

    async def abort(self, code: grpc.StatusCode, details: str = "") -> None:
        self._code = code
        self._details = str(details)
        raise _AbortRpc(code, self._details)


class _QueueAsyncIterator:
    """Async iterator fed from C++ event-pump threads via ``loop.call_soon_threadsafe``."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._queue: asyncio.Queue[object] = asyncio.Queue()
        self._sentinel = object()
        self._closed = False

    def push_threadsafe(self, item: object) -> None:
        if not self._closed:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, item)

    def close_threadsafe(self) -> None:
        if not self._closed:
            self._closed = True
            self._loop.call_soon_threadsafe(self._queue.put_nowait, self._sentinel)

    def clear_and_close(self) -> None:
        """Close the iterator and drop any buffered items (must run on the owning event loop)."""
        self._closed = True
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._queue.put_nowait(self._sentinel)

    def __aiter__(self) -> _QueueAsyncIterator:
        return self

    async def __anext__(self) -> object:
        item = await self._queue.get()
        if item is self._sentinel:
            raise StopAsyncIteration
        return item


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
        core_affinity: str | None = None,
    ) -> None:
        mod = load_native_module()
        if mod is None:
            raise RuntimeError(
                "NativeEngineGrpcServer module is not compiled/available "
                "(build tensorrt_llm/executor/native or set TLLM_ENGINE_GRPC_NATIVE_SO)"
            )
        self._mod: ModuleType = mod
        self._session = session_servicer
        self._control = control_servicer
        self._blob = blob_servicer

        affinity = (
            core_affinity if core_affinity is not None else os.getenv("TLLM_ENGINE_GRPC_CORES", "")
        )
        self._cpp: object | None = mod.NativeEngineGrpcServer(  # type: ignore[attr-defined]
            bind_address, int(max_message_bytes), affinity
        )
        self._cached_port = int(self._cpp.port)  # type: ignore[attr-defined]
        self._cached_coalesced_frame_count = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stopping = False
        self._stopped = False
        self._session_thread: threading.Thread | None = None
        self._control_thread: threading.Thread | None = None
        self._load_refresh_task: asyncio.Task[object] | None = None
        self._last_load_proto: ProtoMessage | None = None
        self._last_load_steady_ns: int = 0

        # Active stream state tracked on the asyncio loop
        self._session_streams: dict[
            int, tuple[_QueueAsyncIterator, _NativeServicerContext, asyncio.Task[object]]
        ] = {}
        self._server_streams: dict[int, tuple[_NativeServicerContext, asyncio.Task[object]]] = {}
        self._client_streams: dict[
            int, tuple[_QueueAsyncIterator, _NativeServicerContext, asyncio.Task[object]]
        ] = {}
        self._aborted_client_streams: set[int] = set()
        self._unary_tasks: set[asyncio.Task[object]] = set()
        self._cleanup_tasks: set[asyncio.Task[object]] = set()
        self._terminated = asyncio.Event()

        # Method dispatch tables
        self._unary_handlers: dict[
            str, tuple[type[ProtoMessage], Callable[[ProtoMessage, _NativeServicerContext], object]]
        ] = {
            "/trtllm.engine.v1.ControlService/GetInfo": (
                pb.control_pb2.GetInfoRequest,
                self._control.GetInfo,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.ControlService/Health": (
                pb.control_pb2.HealthRequest,
                self._control.Health,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.ControlService/GetLoad": (
                pb.control_pb2.GetLoadRequest,
                self._control.GetLoad,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.ControlService/GetKvCapacity": (
                pb.control_pb2.GetKvCapacityRequest,
                self._control.GetKvCapacity,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.ControlService/GetIterationStats": (
                pb.control_pb2.GetIterationStatsRequest,
                self._control.GetIterationStats,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.ControlService/GetKvEvents": (
                pb.control_pb2.GetKvEventsRequest,
                self._control.GetKvEvents,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.ControlService/ReleaseHandoffs": (
                pb.control_pb2.ReleaseHandoffsRequest,
                self._control.ReleaseHandoffs,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.ControlService/GetTransceiverState": (
                pb.control_pb2.GetTransceiverStateRequest,
                self._control.GetTransceiverState,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.ControlService/LoraLoad": (
                pb.control_pb2.LoraLoadRequest,
                self._control.LoraLoad,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.ControlService/LoraUnload": (
                pb.control_pb2.LoraUnloadRequest,
                self._control.LoraUnload,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.ControlService/LoraList": (
                pb.control_pb2.LoraListRequest,
                self._control.LoraList,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.ControlService/Admin": (
                pb.control_pb2.AdminRequest,
                self._control.Admin,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.BlobService/ReleaseBlobs": (
                pb.control_pb2.ReleaseBlobsRequest,
                self._blob.ReleaseBlobs,  # type: ignore[attr-defined]
            ),
        }
        self._server_stream_handlers: dict[
            str,
            tuple[
                type[ProtoMessage],
                Callable[[ProtoMessage, _NativeServicerContext], AsyncIterator[ProtoMessage]],
            ],
        ] = {
            "/trtllm.engine.v1.ControlService/SubscribeKvEvents": (
                pb.control_pb2.SubscribeKvEventsRequest,
                self._control.SubscribeKvEvents,  # type: ignore[attr-defined]
            ),
            "/trtllm.engine.v1.BlobService/FetchBlob": (
                pb.control_pb2.FetchBlobRequest,
                self._blob.FetchBlob,  # type: ignore[attr-defined]
            ),
        }
        self._client_stream_handlers: dict[
            str,
            tuple[
                type[ProtoMessage],
                Callable[[AsyncIterator[ProtoMessage], _NativeServicerContext], object],
            ],
        ] = {
            "/trtllm.engine.v1.BlobService/UploadBlob": (
                pb.control_pb2.UploadBlobRequest,
                self._blob.UploadBlob,  # type: ignore[attr-defined]
            ),
        }

    @property
    def port(self) -> int:
        cpp = self._cpp
        if cpp is None:
            return self._cached_port
        return int(cpp.port)  # type: ignore[attr-defined]

    @property
    def coalesced_frame_count(self) -> int:
        cpp = self._cpp
        if cpp is None:
            return self._cached_coalesced_frame_count
        return int(cpp.coalesced_frame_count)  # type: ignore[attr-defined]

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
            cpp.set_health_state(  # type: ignore[attr-defined]
                int(health_state),
                str(message),
                str(transfer_backend),
                int(active_handoffs),
            )
        else:
            cpp.set_health_state(  # type: ignore[attr-defined]
                int(health_state),
                str(message),
                str(transfer_backend),
                int(active_handoffs),
                bool(executor_ok),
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
        cpp.set_load_snapshot(load_proto.SerializeToString())  # type: ignore[attr-defined]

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
                cpp.set_load_snapshot(b"")  # type: ignore[attr-defined]
            return
        load = pb.control_pb2.LoadInfo()
        load.CopyFrom(self._last_load_proto)
        load.inflight_handles = self._session.total_inflight_handles()  # type: ignore[attr-defined]
        load.dropped_rows = self._session.dropped_rows  # type: ignore[attr-defined]
        dc = self._session.disagg_counters  # type: ignore[attr-defined]
        if self._session.capabilities.disagg.transfer_backend or (  # type: ignore[attr-defined]
            dc.accepted_aggregated
            or dc.accepted_context_only
            or dc.accepted_generation_only
            or dc.context_done_emitted
        ):
            load.disagg.CopyFrom(
                pb.control_pb2.DisaggLoadInfo(
                    accepted_aggregated=dc.accepted_aggregated,
                    accepted_context_only=dc.accepted_context_only,
                    accepted_generation_only=dc.accepted_generation_only,
                    context_done_emitted=dc.context_done_emitted,
                    active_handoffs=dc.active_handoffs,
                    expired_handoffs=dc.expired_handoffs,
                    released_handoffs=dc.released_handoffs,
                    released_undelivered_handoffs=dc.released_undelivered_handoffs,
                    pending_cancelled_handoffs=dc.pending_cancelled_handoffs,
                    consumed_handoffs=dc.consumed_handoffs,
                    failed_handoffs=dc.failed_handoffs,
                    gen_watchdog_fired=dc.gen_watchdog_fired,
                )
            )
        self.set_load_snapshot(load, _refresh_steady_ts=False)

    async def start(self) -> None:
        if self._stopping or self._stopped:
            return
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
        self._session_thread.start()
        self._control_thread.start()
        self._load_refresh_task = asyncio.create_task(self._refresh_load_snapshot_loop())
        if self._stopping or self._stopped:
            await self._teardown_started_workers()

    async def _teardown_started_workers(self) -> None:
        """Tear down pump threads and refresh task if stop() raced with start()."""
        refresh_task = self._load_refresh_task
        self._load_refresh_task = None
        if refresh_task is not None:
            refresh_task.cancel()
            await asyncio.gather(refresh_task, return_exceptions=True)
        for thread_attr in ("_session_thread", "_control_thread"):
            t = getattr(self, thread_attr)
            if t is not None and t.is_alive():
                await asyncio.to_thread(t.join, 2.0)
            setattr(self, thread_attr, None)

    async def _refresh_load_snapshot_loop(self) -> None:
        """Periodically publish a C++ LoadInfo snapshot so GetLoad serves off-GIL."""
        dummy_ctx = _NativeServicerContext([])
        empty_req = pb.control_pb2.GetLoadRequest()
        while not self._stopped:
            try:
                load = await self._control.GetLoad(empty_req, dummy_ctx)  # type: ignore[attr-defined]
                if load is not None and not self._stopped:
                    self.set_load_snapshot(load)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("GetLoad snapshot refresh skipped: %s", exc)
            await asyncio.sleep(0.25)

    def _pump_session_events(self) -> None:
        assert self._loop is not None
        cpp = self._cpp
        if cpp is None:
            return
        while True:
            try:
                batch = cpp.take_session_events(0.2)  # type: ignore[attr-defined]
            except Exception:
                if self._stopped:
                    break
                logger.exception("Native session event pump error; continuing")
                time.sleep(0.05)
                continue
            if batch is None:
                break
            if batch:
                try:
                    self._loop.call_soon_threadsafe(self._dispatch_session_events, batch)
                except RuntimeError:
                    break
            elif self._stopped:
                break

    def _pump_control_events(self) -> None:
        assert self._loop is not None
        cpp = self._cpp
        if cpp is None:
            return
        while not self._stopped:
            try:
                batch = cpp.take_control_events(0.2)  # type: ignore[attr-defined]
            except Exception:
                if self._stopped:
                    break
                logger.exception("Native control event pump error; continuing")
                time.sleep(0.05)
                continue
            if batch is None:
                break
            if batch:
                try:
                    self._loop.call_soon_threadsafe(self._dispatch_control_events, batch)
                except RuntimeError:
                    break

    def _create_release_undelivered_task(
        self, raw_messages: list[bytes]
    ) -> asyncio.Task[object] | None:
        if (
            not raw_messages
            or self._loop is None
            or not hasattr(self._session, "release_undelivered_raw_messages")
        ):
            return None

        async def _release_one() -> None:
            try:
                await self._session.release_undelivered_raw_messages(raw_messages)  # type: ignore[attr-defined]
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

    def _register_session_stream(
        self,
        stream_id: int,
        q_iter: _QueueAsyncIterator,
        ctx: _NativeServicerContext,
        task: asyncio.Task[object],
    ) -> None:
        entry = (q_iter, ctx, task)
        self._session_streams[stream_id] = entry

        def _on_done(done_task: asyncio.Task[object]) -> None:
            if self._session_streams.get(stream_id) is entry:
                self._session_streams.pop(stream_id, None)
            q_iter.clear_and_close()
            if not done_task.cancelled():
                done_task.exception()

        task.add_done_callback(_on_done)

    def _register_server_stream(
        self,
        call_id: int,
        ctx: _NativeServicerContext,
        task: asyncio.Task[object],
    ) -> None:
        entry = (ctx, task)
        self._server_streams[call_id] = entry

        def _on_done(done_task: asyncio.Task[object]) -> None:
            if self._server_streams.get(call_id) is entry:
                self._server_streams.pop(call_id, None)
            if not done_task.cancelled():
                done_task.exception()

        task.add_done_callback(_on_done)

    def _register_client_stream(
        self,
        call_id: int,
        q_iter: _QueueAsyncIterator,
        ctx: _NativeServicerContext,
        task: asyncio.Task[object],
    ) -> tuple[_QueueAsyncIterator, _NativeServicerContext, asyncio.Task[object]]:
        entry = (q_iter, ctx, task)
        self._client_streams[call_id] = entry

        def _on_done(done_task: asyncio.Task[object]) -> None:
            if self._client_streams.get(call_id) is entry:
                self._client_streams.pop(call_id, None)
            q_iter.clear_and_close()
            if not done_task.cancelled():
                done_task.exception()

        task.add_done_callback(_on_done)
        return entry

    def _dispatch_session_events(
        self, batch: list[tuple[int, int, str, bytes, list[tuple[str, str | bytes]]]]
    ) -> None:
        assert self._loop is not None
        mod = self._mod
        unsent_evt_kind = getattr(mod, "EVT_SESSION_UNSENT_FRAME", None)
        unsent_batch: list[bytes] = []
        for kind, stream_id, _method, payload, metadata in batch:
            if unsent_evt_kind is not None and kind == unsent_evt_kind:
                if payload:
                    unsent_batch.append(bytes(payload))
                continue
            cpp = self._cpp
            if cpp is None or self._stopped:
                continue
            if kind == mod.EVT_SESSION_OPENED:  # type: ignore[attr-defined]
                if self._stopping:
                    cpp.finish_session(  # type: ignore[attr-defined]
                        stream_id,
                        _status_code_int(grpc.StatusCode.UNAVAILABLE),
                        "server shutting down",
                    )
                    continue
                q_iter = _QueueAsyncIterator(self._loop)
                ctx = _NativeServicerContext(metadata)
                task: asyncio.Task[object] = self._loop.create_task(
                    self._run_session_stream(stream_id, q_iter, ctx)
                )
                self._register_session_stream(stream_id, q_iter, ctx, task)
            elif kind == mod.EVT_SESSION_MESSAGE:  # type: ignore[attr-defined]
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
                        q_iter.close_threadsafe()
                        cpp.finish_session(  # type: ignore[attr-defined]
                            stream_id,
                            _status_code_int(grpc.StatusCode.INVALID_ARGUMENT),
                            "malformed ClientMessage",
                        )
                        continue
                    entry[0].push_threadsafe(msg)
            elif kind == mod.EVT_SESSION_CLIENT_EOF:  # type: ignore[attr-defined]
                entry = self._session_streams.get(stream_id)
                if entry is not None:
                    entry[0].close_threadsafe()
            elif kind == mod.EVT_SESSION_CANCELLED:  # type: ignore[attr-defined]
                entry = self._session_streams.get(stream_id)
                if entry is not None:
                    entry[1].mark_cancelled()
                    entry[0].close_threadsafe()
        if unsent_batch:
            self._schedule_release_undelivered_raw(unsent_batch)

    def _dispatch_control_events(
        self, batch: list[tuple[int, int, str, bytes, list[tuple[str, str | bytes]]]]
    ) -> None:
        assert self._loop is not None
        cpp = self._cpp
        if cpp is None or self._stopped:
            return
        mod = self._mod
        for kind, call_id, method, payload, metadata in batch:
            if kind == mod.EVT_UNARY_CALL:  # type: ignore[attr-defined]
                task: asyncio.Task[object] = self._loop.create_task(
                    self._run_unary(call_id, method, payload, metadata)
                )
                self._unary_tasks.add(task)
                task.add_done_callback(self._unary_tasks.discard)
            elif kind == mod.EVT_SERVER_STREAM_OPEN:  # type: ignore[attr-defined]
                ctx = _NativeServicerContext(metadata)
                task = self._loop.create_task(
                    self._run_server_stream(call_id, method, payload, ctx)
                )
                self._register_server_stream(call_id, ctx, task)
            elif kind == mod.EVT_CLIENT_STREAM_MSG:  # type: ignore[attr-defined]
                if call_id in self._aborted_client_streams:
                    continue
                spec = self._client_stream_handlers.get(method)
                if spec is None:
                    self._aborted_client_streams.add(call_id)
                    cpp.fail_call(  # type: ignore[attr-defined]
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
                        q_iter.close_threadsafe()
                        existing_task.cancel()
                    cpp.fail_call(  # type: ignore[attr-defined]
                        call_id,
                        _status_code_int(grpc.StatusCode.INVALID_ARGUMENT),
                        f"malformed request for {method}",
                    )
                    continue
                entry = self._client_streams.get(call_id)
                if entry is None:
                    q_iter = _QueueAsyncIterator(self._loop)
                    ctx = _NativeServicerContext(metadata)
                    task = self._loop.create_task(
                        self._run_client_stream(call_id, method, q_iter, ctx)
                    )
                    entry = self._register_client_stream(call_id, q_iter, ctx, task)
                entry[0].push_threadsafe(req)
            elif kind == mod.EVT_CLIENT_STREAM_EOF:  # type: ignore[attr-defined]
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
            elif kind == mod.EVT_CALL_CANCELLED:  # type: ignore[attr-defined]
                self._aborted_client_streams.discard(call_id)
                s_entry = self._server_streams.get(call_id)
                if s_entry is not None:
                    s_entry[0].mark_cancelled()
                c_entry = self._client_streams.get(call_id)
                if c_entry is not None:
                    c_entry[1].mark_cancelled()
                    c_entry[0].close_threadsafe()

    async def _run_session_stream(
        self,
        stream_id: int,
        q_iter: _QueueAsyncIterator,
        ctx: _NativeServicerContext,
    ) -> None:
        unsent_raw: list[bytes] = []
        non_ok_close = False
        raw_stream_fn = getattr(self._session, "_stream_raw_envelopes", None)
        use_raw_envelopes = callable(raw_stream_fn)
        if use_raw_envelopes:
            stream_gen = raw_stream_fn(q_iter, ctx)
        else:
            stream_gen = self._session.Stream(q_iter, ctx)  # type: ignore[attr-defined]
        stream_aclose = getattr(stream_gen, "aclose", None)
        try:
            async for out_msg in stream_gen:
                cpp = self._cpp
                if use_raw_envelopes:
                    raw = out_msg.raw
                    is_frame = out_msg.is_frame
                    is_notice = out_msg.is_notice
                    is_dead = out_msg.is_dead
                    accepted_limits = out_msg.accepted_limits
                else:
                    which = out_msg.WhichOneof("payload")
                    is_frame = which == "frame"
                    is_notice = which == "notice"
                    is_dead = is_notice and (
                        int(out_msg.notice.kind) == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                    )
                    accepted_limits = out_msg.accepted.limits if which == "accepted" else None
                    raw = out_msg.SerializeToString()

                if cpp is None:
                    if is_frame:
                        unsent_raw.append(raw)
                    non_ok_close = True
                    ctx.mark_cancelled()
                    break
                if accepted_limits is not None:
                    cpp.configure_session(  # type: ignore[attr-defined]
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
                ok = cpp.send_session_message(  # type: ignore[attr-defined]
                    stream_id,
                    raw,
                    is_frame,
                    is_notice,
                    is_dead,
                )
                if not ok:
                    if is_frame:
                        unsent_raw.append(raw)
                    non_ok_close = True
                    ctx.mark_cancelled()
                    break
            if callable(stream_aclose):
                await stream_aclose()
                stream_aclose = None
            cpp = self._cpp
            if ctx._code != grpc.StatusCode.OK:
                non_ok_close = True
                if cpp is not None and not self._stopped:
                    cpp.finish_session(  # type: ignore[attr-defined]
                        stream_id, _status_code_int(ctx._code), ctx._details
                    )
            elif ctx.cancelled():
                non_ok_close = True
                if cpp is not None and not self._stopped:
                    cpp.finish_session(  # type: ignore[attr-defined]
                        stream_id, _status_code_int(grpc.StatusCode.CANCELLED), "cancelled"
                    )
            else:
                if cpp is not None and not self._stopped:
                    cpp.finish_session(stream_id, 0, "")  # type: ignore[attr-defined]
        except _AbortRpc as exc:
            non_ok_close = True
            cpp = self._cpp
            if cpp is not None and not self._stopped:
                cpp.finish_session(  # type: ignore[attr-defined]
                    stream_id, _status_code_int(exc.code), exc.details
                )
        except asyncio.CancelledError:
            non_ok_close = True
            cpp = self._cpp
            if cpp is not None and not self._stopped:
                cpp.finish_session(  # type: ignore[attr-defined]
                    stream_id, _status_code_int(grpc.StatusCode.CANCELLED), "cancelled"
                )
        except Exception as exc:
            non_ok_close = True
            logger.exception("Native SessionService.Stream error on stream_id=%s", stream_id)
            cpp = self._cpp
            if cpp is not None and not self._stopped:
                cpp.finish_session(  # type: ignore[attr-defined]
                    stream_id, _status_code_int(grpc.StatusCode.INTERNAL), str(exc)
                )
        finally:
            if callable(stream_aclose):
                try:
                    await stream_aclose()
                except BaseException:
                    pass
            q_iter.close_threadsafe()
            self._session_streams.pop(stream_id, None)
            # Only drain queued C++ outbox frames synchronously on non-OK / cancelled termination;
            # on clean Status::OK close, SessionReactor must finish flushing its in-flight outbox,
            # and any write that later fails before OnDone() is delivered via EVT_SESSION_UNSENT_FRAME.
            cpp = self._cpp
            if non_ok_close and cpp is not None:
                drain_fn = getattr(cpp, "drain_unsent_session_messages", None)
                if callable(drain_fn):
                    try:
                        cpp_unsent = drain_fn(stream_id)
                        if cpp_unsent:
                            unsent_raw.extend(bytes(x) for x in cpp_unsent)
                    except Exception as exc:
                        logger.debug("drain_unsent_session_messages(%s) failed: %s", stream_id, exc)
            if unsent_raw and hasattr(self._session, "release_undelivered_raw_messages"):
                rel_task = self._create_release_undelivered_task(unsent_raw)
                if rel_task is not None:
                    try:
                        await asyncio.shield(rel_task)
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
        metadata: list[tuple[str, str | bytes]],
    ) -> None:
        spec = self._unary_handlers.get(method)
        if spec is None:
            cpp = self._cpp
            if cpp is not None:
                cpp.fail_call(  # type: ignore[attr-defined]
                    call_id,
                    _status_code_int(grpc.StatusCode.UNIMPLEMENTED),
                    f"unknown method: {method}",
                )
            return
        req_cls, handler = spec
        ctx = _NativeServicerContext(metadata)
        try:
            req = req_cls()
            try:
                req.ParseFromString(payload)
            except Exception as exc:
                logger.warning("Malformed unary request on %s call_id=%s: %s", method, call_id, exc)
                cpp = self._cpp
                if cpp is not None:
                    cpp.fail_call(  # type: ignore[attr-defined]
                        call_id,
                        _status_code_int(grpc.StatusCode.INVALID_ARGUMENT),
                        f"malformed request for {method}",
                    )
                return
            resp = await handler(req, ctx)  # type: ignore[misc]
            cpp = self._cpp
            if cpp is None:
                return
            if ctx._code != grpc.StatusCode.OK:
                cpp.fail_call(  # type: ignore[attr-defined]
                    call_id, _status_code_int(ctx._code), ctx._details
                )
                return
            cpp.reply_unary(call_id, resp.SerializeToString())  # type: ignore[attr-defined]
        except _AbortRpc as exc:
            cpp = self._cpp
            if cpp is not None:
                cpp.fail_call(  # type: ignore[attr-defined]
                    call_id, _status_code_int(exc.code), exc.details
                )
        except asyncio.CancelledError:
            cpp = self._cpp
            if cpp is not None:
                cpp.fail_call(  # type: ignore[attr-defined]
                    call_id, _status_code_int(grpc.StatusCode.CANCELLED), "cancelled"
                )
        except Exception as exc:
            logger.exception("Native unary RPC %s failed", method)
            cpp = self._cpp
            if cpp is not None:
                cpp.fail_call(  # type: ignore[attr-defined]
                    call_id, _status_code_int(grpc.StatusCode.INTERNAL), str(exc)
                )

    async def _run_server_stream(
        self,
        call_id: int,
        method: str,
        payload: bytes,
        ctx: _NativeServicerContext,
    ) -> None:
        try:
            spec = self._server_stream_handlers.get(method)
            if spec is None:
                cpp = self._cpp
                if cpp is not None:
                    cpp.finish_server_stream(  # type: ignore[attr-defined]
                        call_id,
                        _status_code_int(grpc.StatusCode.UNIMPLEMENTED),
                        f"unknown method: {method}",
                    )
                return
            req_cls, handler = spec
            req = req_cls()
            try:
                req.ParseFromString(payload)
            except Exception as exc:
                logger.warning(
                    "Malformed server-stream request on %s call_id=%s: %s", method, call_id, exc
                )
                cpp = self._cpp
                if cpp is not None:
                    cpp.finish_server_stream(  # type: ignore[attr-defined]
                        call_id,
                        _status_code_int(grpc.StatusCode.INVALID_ARGUMENT),
                        f"malformed request for {method}",
                    )
                return
            server_gen = handler(req, ctx)
            server_aclose = getattr(server_gen, "aclose", None)
            try:
                async for item in server_gen:
                    cpp = self._cpp
                    if cpp is None or not cpp.send_server_stream(  # type: ignore[attr-defined]
                        call_id, item.SerializeToString()
                    ):
                        ctx.mark_cancelled()
                        break
            finally:
                if callable(server_aclose):
                    await server_aclose()
            cpp = self._cpp
            if cpp is not None:
                if ctx._code != grpc.StatusCode.OK:
                    cpp.finish_server_stream(  # type: ignore[attr-defined]
                        call_id, _status_code_int(ctx._code), ctx._details
                    )
                elif ctx.cancelled():
                    cpp.finish_server_stream(  # type: ignore[attr-defined]
                        call_id, _status_code_int(grpc.StatusCode.CANCELLED), "cancelled"
                    )
                else:
                    cpp.finish_server_stream(call_id, 0, "")  # type: ignore[attr-defined]
        except _AbortRpc as exc:
            cpp = self._cpp
            if cpp is not None:
                cpp.finish_server_stream(  # type: ignore[attr-defined]
                    call_id, _status_code_int(exc.code), exc.details
                )
        except asyncio.CancelledError:
            cpp = self._cpp
            if cpp is not None:
                cpp.finish_server_stream(  # type: ignore[attr-defined]
                    call_id, _status_code_int(grpc.StatusCode.CANCELLED), "cancelled"
                )
        except Exception as exc:
            logger.exception("Native server-stream RPC %s failed", method)
            cpp = self._cpp
            if cpp is not None:
                cpp.finish_server_stream(  # type: ignore[attr-defined]
                    call_id, _status_code_int(grpc.StatusCode.INTERNAL), str(exc)
                )
        finally:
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
                cpp = self._cpp
                if cpp is not None:
                    cpp.fail_call(  # type: ignore[attr-defined]
                        call_id,
                        _status_code_int(grpc.StatusCode.UNIMPLEMENTED),
                        f"unknown method: {method}",
                    )
                return
            _, handler = spec
            resp = await handler(q_iter, ctx)  # type: ignore[arg-type, misc]
            cpp = self._cpp
            if cpp is None:
                return
            if ctx._code != grpc.StatusCode.OK:
                cpp.fail_call(  # type: ignore[attr-defined]
                    call_id, _status_code_int(ctx._code), ctx._details
                )
                return
            cpp.reply_unary(call_id, resp.SerializeToString())  # type: ignore[attr-defined]
        except _AbortRpc as exc:
            cpp = self._cpp
            if cpp is not None:
                cpp.fail_call(  # type: ignore[attr-defined]
                    call_id, _status_code_int(exc.code), exc.details
                )
        except asyncio.CancelledError:
            cpp = self._cpp
            if cpp is not None:
                cpp.fail_call(  # type: ignore[attr-defined]
                    call_id, _status_code_int(grpc.StatusCode.CANCELLED), "cancelled"
                )
        except Exception as exc:
            logger.exception("Native client-stream RPC %s failed", method)
            cpp = self._cpp
            if cpp is not None:
                cpp.fail_call(  # type: ignore[attr-defined]
                    call_id, _status_code_int(grpc.StatusCode.INTERNAL), str(exc)
                )
        finally:
            q_iter.close_threadsafe()
            self._client_streams.pop(call_id, None)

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
        if self._stopping or self._stopped:
            return
        self._stopping = True
        if self._load_refresh_task is not None:
            self._load_refresh_task.cancel()
            await asyncio.gather(self._load_refresh_task, return_exceptions=True)
            self._load_refresh_task = None

        # Phase 1: Let active sessions flush queued DRAINING notices and drain in-flight requests
        # within the grace window BEFORE marking contexts cancelled or closing C++ slots.
        remaining_grace = await self._drain_sessions_before_stop(float(grace))

        # Phase 2: Stop accepting new dispatches and invoke C++ server shutdown first so C++
        # can flush any already-queued DRAINING/ENGINE_DEAD notices or tail frames (B-07)
        # without Python overwriting slot->finishStatus with CANCELLED and stashing the outbox.
        self._stopped = True
        cpp = self._cpp
        if cpp is not None:
            await asyncio.to_thread(cpp.stop, float(remaining_grace))  # type: ignore[attr-defined]
            try:
                self._cached_port = int(cpp.port)  # type: ignore[attr-defined]
            except Exception:
                pass
            try:
                self._cached_coalesced_frame_count = int(
                    cpp.coalesced_frame_count  # type: ignore[attr-defined]
                )
            except Exception:
                pass

        # Phase 3: Now cancel any remaining active Python stream contexts and close iterators
        # after C++ shutdown has completed (or timed out its grace deadline).
        for q_iter, ctx, _task in list(self._session_streams.values()):
            ctx.mark_cancelled()
            q_iter.close_threadsafe()
        for q_iter, ctx, _task in list(self._client_streams.values()):
            ctx.mark_cancelled()
            q_iter.close_threadsafe()
        for ctx, _task in list(self._server_streams.values()):
            ctx.mark_cancelled()

        for t in (self._session_thread, self._control_thread):
            if t is not None and t.is_alive():
                await asyncio.to_thread(t.join, 2.0)

        # Drain any trailing EVT_SESSION_UNSENT_FRAME events emitted during cpp.stop()
        # after the session pump exited (or when pump threads were not started in unit tests).
        if cpp is not None:
            try:
                unsent_evt_kind = getattr(self._mod, "EVT_SESSION_UNSENT_FRAME", None)
                if unsent_evt_kind is not None:
                    while True:
                        trailing = cpp.take_session_events(0.0)  # type: ignore[attr-defined]
                        if not trailing:
                            break
                        raw_frames = [
                            bytes(payload)
                            for kind, _sid, _method, payload, _meta in trailing
                            if kind == unsent_evt_kind and payload
                        ]
                        if raw_frames and hasattr(
                            self._session, "release_undelivered_raw_messages"
                        ):
                            try:
                                await self._session.release_undelivered_raw_messages(  # type: ignore[attr-defined]
                                    raw_frames
                                )
                            except Exception as exc:
                                logger.debug(
                                    "Failed to release trailing unsent handoffs on stop: %s", exc
                                )
            except Exception as exc:
                logger.debug("Trailing session event drain on stop skipped: %s", exc)

        pending_tasks: list[asyncio.Task[object]] = (
            [t for _, _, t in self._session_streams.values()]
            + [t for _, t in self._server_streams.values()]
            + [t for _, _, t in self._client_streams.values()]
            + list(self._unary_tasks)
        )
        for t in pending_tasks:
            if not t.done():
                t.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        # Allow scheduled call_soon_threadsafe(_dispatch_session_events) unsent-frame callbacks to run.
        await asyncio.sleep(0)
        if self._cleanup_tasks:
            await asyncio.gather(*list(self._cleanup_tasks), return_exceptions=True)
            self._cleanup_tasks.clear()
        self._session_streams.clear()
        self._server_streams.clear()
        self._client_streams.clear()
        self._aborted_client_streams.clear()
        self._unary_tasks.clear()
        self._cpp = None  # release nanobind server handle immediately so refcycles cannot leak it
        self._terminated.set()

    async def wait_for_termination(self) -> None:
        await self._terminated.wait()


__all__ = [
    "NativeEngineTransport",
    "is_native_available",
    "load_native_module",
]
