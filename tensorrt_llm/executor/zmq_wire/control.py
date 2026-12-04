# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Authenticated ControlService RPCs on a dedicated ZeroMQ IPC lane."""

from __future__ import annotations

import json
import math
import struct
import sys
import time
import uuid
from base64 import b64decode, b64encode
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from threading import Event, Lock, Thread, current_thread
from typing import TYPE_CHECKING

import zmq
from google.protobuf.message import DecodeError, Message

from ...contracts.engine.v1.bindings import (
    PROTOCOL_MAJOR,
    PROTOCOL_MINOR,
    capabilities_pb2,
    common_pb2,
    control_pb2,
    stats_pb2,
)
from ...logger import logger
from ...version import __version__
from ..utils import RequestError
from .control_stats import iteration_stats_from_native, kv_event_from_native
from .transport import (
    ChannelTag,
    FrameAuthError,
    FrameFormatError,
    ServeEngineZmqError,
    pack_raw_frame,
    unpack_raw_frame,
)

if TYPE_CHECKING:
    from ..base_worker import BaseWorker


_METADATA_TYPE = "$trtllm_type"


@dataclass(frozen=True)
class RuntimeMetadataEnum:
    """Retain an enum's identity and value if the frontend has no local definition."""

    module: str
    qualname: str
    name: str | None
    value: object


def _encode_metadata_value(value: object) -> object:
    if isinstance(value, Enum):
        value = RuntimeMetadataEnum(
            type(value).__module__, type(value).__qualname__, value.name, value.value
        )
    if isinstance(value, RuntimeMetadataEnum):
        return {
            _METADATA_TYPE: "enum",
            "module": value.module,
            "qualname": value.qualname,
            "name": value.name,
            "value": _encode_metadata_value(value.value),
        }
    if isinstance(value, bytes):
        return {_METADATA_TYPE: "bytes", "value": b64encode(value).decode("ascii")}
    if isinstance(value, Path):
        return {_METADATA_TYPE: "path", "value": str(value)}
    if isinstance(value, dict):
        if _METADATA_TYPE in value or any(type(key) is not str for key in value):
            return {
                _METADATA_TYPE: "mapping",
                "value": [
                    [_encode_metadata_value(key), _encode_metadata_value(item)]
                    for key, item in value.items()
                ],
            }
        return {key: _encode_metadata_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return {_METADATA_TYPE: "tuple", "value": [_encode_metadata_value(i) for i in value]}
    if isinstance(value, list):
        return [_encode_metadata_value(item) for item in value]
    return value


def _decode_metadata_object(row: dict) -> object:
    kind = row.get(_METADATA_TYPE)
    if kind == "bytes":
        return b64decode(row["value"], validate=True)
    if kind == "path":
        return Path(row["value"])
    if kind == "mapping":
        return dict(row["value"])
    if kind == "tuple":
        return tuple(row["value"])
    if kind == "enum":
        ref = RuntimeMetadataEnum(row["module"], row["qualname"], row["name"], row["value"])
        # Resolve only definitions already loaded in the frontend. Wire data
        # never imports a module or invokes an enum factory.
        enum_type = sys.modules.get(ref.module)
        for part in ref.qualname.split("."):
            enum_type = vars(enum_type).get(part) if hasattr(enum_type, "__dict__") else None
        if isinstance(enum_type, type) and issubclass(enum_type, Enum):
            member = enum_type.__members__.get(ref.name) if ref.name is not None else None
            if member is not None and member.value == ref.value:
                return member
        return ref
    return row


def decode_runtime_metadata(payload: bytes) -> dict | None:
    row = json.loads(payload, object_hook=_decode_metadata_object)
    return row if isinstance(row, dict) else None


class ControlMethod(IntEnum):
    GET_INFO = 1
    HEALTH = 2
    GET_LOAD = 3
    GET_KV_CAPACITY = 4
    GET_ITERATION_STATS = 5
    GET_KV_EVENTS = 6
    GET_TRANSCEIVER_STATE = 7
    ADMIN = 8
    GET_RUNTIME_METADATA = 9


_METHOD_TYPES = {
    ControlMethod.GET_INFO: (control_pb2.GetInfoRequest, control_pb2.GetInfoResponse),
    ControlMethod.HEALTH: (control_pb2.HealthRequest, control_pb2.HealthResponse),
    ControlMethod.GET_LOAD: (control_pb2.GetLoadRequest, control_pb2.LoadInfo),
    ControlMethod.GET_KV_CAPACITY: (
        control_pb2.GetKvCapacityRequest,
        control_pb2.KvCapacityResponse,
    ),
    ControlMethod.GET_ITERATION_STATS: (
        control_pb2.GetIterationStatsRequest,
        control_pb2.GetIterationStatsResponse,
    ),
    ControlMethod.GET_KV_EVENTS: (control_pb2.GetKvEventsRequest, stats_pb2.KvEventBatch),
    ControlMethod.GET_TRANSCEIVER_STATE: (
        control_pb2.GetTransceiverStateRequest,
        control_pb2.GetTransceiverStateResponse,
    ),
    ControlMethod.ADMIN: (control_pb2.AdminRequest, control_pb2.AdminResponse),
    ControlMethod.GET_RUNTIME_METADATA: (
        control_pb2.GetRuntimeMetadataRequest,
        control_pb2.GetRuntimeMetadataResponse,
    ),
}
_CALL_ID = struct.Struct("!Q")
_OK = b"\x00"
_ERROR = b"\x01"
_HWM = 64
_POLL_MS = 50


class ZmqControlError(ServeEngineZmqError):
    """An authenticated RPC error returned by the engine."""

    def __init__(self, error: common_pb2.ErrorInfo) -> None:
        super().__init__(error.message)
        self.error = error


def _unpack_control(raw: bytes, hmac_key: bytes) -> tuple[int, int, bytes]:
    channel, method, payload = unpack_raw_frame(raw, hmac_key)
    if channel != ChannelTag.CONTROL_MESSAGE or len(payload) < _CALL_ID.size:
        raise FrameFormatError("Expected a control frame with a call id")
    (call_id,) = _CALL_ID.unpack_from(payload)
    return method, call_id, payload[_CALL_ID.size :]


def _open_socket(kind: int) -> zmq.Socket:
    socket = zmq.Context.instance().socket(kind)
    try:
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SNDHWM, _HWM)
        socket.setsockopt(zmq.RCVHWM, _HWM)
    except zmq.ZMQError:
        socket.close(linger=0)
        raise
    return socket


class ZmqControlClient:
    """Serialize calls on the single thread that owns the DEALER socket."""

    def __init__(self, addr: str, hmac_key: bytes, *, timeout: float = 5.0) -> None:
        self._addr = addr
        self._hmac_key = hmac_key
        self._timeout = timeout
        self._closed = Event()
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zmq_control_client")
        self._completion_thread: Thread | None = None
        self._completion_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="zmq_control_completion"
        )
        self._socket: zmq.Socket | None = None
        self._call_id = 0

    def _enqueue(self, method: ControlMethod, request: Message, deadline: float) -> Future[Message]:
        request_type, response_type = _METHOD_TYPES[method]
        if not isinstance(request, request_type):
            raise TypeError(f"{method.name} requires a {request_type.__name__}")
        if self._closed.is_set():
            raise RuntimeError("Control client is closed")
        return self._executor.submit(
            self._call, method, request.SerializeToString(), response_type, deadline
        )

    def _deadline(self, timeout: float | None) -> float:
        return time.monotonic() + (self._timeout if timeout is None else timeout)

    def submit(
        self, method: ControlMethod, request: Message, *, timeout: float | None = None
    ) -> Future[Message]:
        deadline = self._deadline(timeout)
        result: Future[Message] = Future()

        def complete(response: Future[Message]) -> None:
            self._completion_thread = current_thread()
            if result.set_running_or_notify_cancel():
                if (error := response.exception()) is not None:
                    result.set_exception(error)
                else:
                    result.set_result(response.result())

        with self._lock:
            pending = self._enqueue(method, request, deadline)
            # Future callbacks can issue synchronous control calls. They must
            # run outside the thread that owns the socket.
            pending.add_done_callback(
                lambda response: self._completion_executor.submit(complete, response)
            )
            result.add_done_callback(
                lambda future: pending.cancel() if future.cancelled() else None
            )
        return result

    def call(
        self, method: ControlMethod, request: Message, *, timeout: float | None = None
    ) -> Message:
        deadline = self._deadline(timeout)
        with self._lock:
            future = self._enqueue(method, request, deadline)
        try:
            return future.result(timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"Control RPC {method.name} timed out") from exc

    def _poll(
        self, socket: zmq.Socket, events: int, method: ControlMethod, deadline: float
    ) -> None:
        while not self._closed.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Control RPC {method.name} timed out")
            if socket.poll(min(_POLL_MS, math.ceil(remaining * 1000)), events) & events:
                return
        raise RuntimeError("Control client is closed")

    def _call(
        self, method: ControlMethod, payload: bytes, response_type: type[Message], deadline: float
    ) -> Message:
        if self._socket is None:
            socket = _open_socket(zmq.DEALER)
            try:
                socket.setsockopt(zmq.IDENTITY, uuid.uuid4().bytes)
                socket.setsockopt(zmq.IMMEDIATE, 1)
                socket.connect(self._addr)
            except zmq.ZMQError:
                socket.close()
                raise
            self._socket = socket
        socket = self._socket
        self._call_id += 1
        call_id = self._call_id
        raw = pack_raw_frame(
            ChannelTag.CONTROL_MESSAGE, method, _CALL_ID.pack(call_id) + payload, self._hmac_key
        )
        self._poll(socket, zmq.POLLOUT, method, deadline)
        socket.send(raw, flags=zmq.DONTWAIT)

        while True:
            self._poll(socket, zmq.POLLIN, method, deadline)
            parts = socket.recv_multipart(flags=zmq.DONTWAIT)
            if len(parts) != 1:
                continue
            try:
                reply_method, reply_id, reply = _unpack_control(parts[0], self._hmac_key)
            except (FrameAuthError, FrameFormatError):
                continue
            if reply_method != method or reply_id != call_id:
                continue
            status, body = reply[:1], reply[1:]
            if status == _OK:
                return response_type.FromString(body)
            if status == _ERROR:
                error = common_pb2.ErrorInfo.FromString(body)
                if error.code == common_pb2.ERROR_CODE_FAILED_PRECONDITION:
                    raise RequestError(error.message)
                raise ZmqControlError(error)
            raise FrameFormatError(f"Control RPC {method.name} returned an invalid status")

    def _close_socket(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None

    def close(self) -> None:
        with self._lock:
            if self._closed.is_set():
                return
            self._closed.set()
            try:
                self._executor.submit(self._close_socket)
            except RuntimeError:
                # Interpreter teardown can stop the executor before atexit
                # handlers run. Join the owner before closing its socket.
                pass
        self._executor.shutdown(wait=True)
        self._close_socket()
        # A completion callback may itself close the client.
        self._completion_executor.shutdown(wait=current_thread() is not self._completion_thread)


class ZmqControlServer:
    """Rank-zero ControlService adapter and its ROUTER socket owner."""

    def __init__(self, worker: BaseWorker, addr: str, hmac_key: bytes) -> None:
        self._worker = worker
        self._addr = addr
        self._hmac_key = hmac_key
        self._stop = Event()
        self._bound: Future[None] = Future()
        self._thread = Thread(target=self._run, name="zmq_control_server", daemon=True)
        self._started_at_unix_ms = time.time_ns() // 1_000_000
        stats_max = getattr(worker.llm_args, "iter_stats_max_iterations", None)
        if not stats_max:
            stats_max = getattr(worker.engine, "max_stats_len", None)
        if stats_max is None:
            stats_max = 1000
        maxlen = None if stats_max < 0 else stats_max
        self._stats: deque[stats_pb2.IterationStats] = deque(maxlen=maxlen)
        self._unread_stats: deque[stats_pb2.IterationStats] = deque(maxlen=maxlen)
        self._ipc_path: Path | None = None
        self._kv_events: deque[stats_pb2.KvEvent] = deque(maxlen=65536)

    def start(self) -> None:
        self._thread.start()
        self._bound.result()

    def close(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                logger.warning("Control server is still handling an RPC during shutdown")
        ipc_path, self._ipc_path = self._ipc_path, None
        if ipc_path is not None:
            try:
                ipc_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning(f"Unable to remove control socket {ipc_path}: {exc}")

    def _run(self) -> None:
        try:
            with _open_socket(zmq.ROUTER) as socket:
                socket.bind(self._addr)
                ipc_prefix = "ipc://"
                if self._addr.startswith(ipc_prefix):
                    endpoint = socket.getsockopt_string(zmq.LAST_ENDPOINT)
                    path = endpoint.removeprefix(ipc_prefix)
                    if not path.startswith("@"):
                        self._ipc_path = Path(path)
                self._bound.set_result(None)
                self._serve(socket)
        except Exception as exc:  # noqa: BLE001 - always resolve startup for the waiting thread
            if not self._bound.done():
                self._bound.set_exception(exc)
            else:
                logger.error(f"Control server stopped: {exc}")

    def _serve(self, socket: zmq.Socket) -> None:
        while not self._stop.is_set():
            if not socket.poll(_POLL_MS):
                continue
            parts = socket.recv_multipart()
            if len(parts) != 2:
                continue
            identity, raw = parts
            reply = self._reply(raw)
            if reply is not None:
                try:
                    socket.send_multipart([identity, reply], flags=zmq.DONTWAIT)
                except zmq.Again:
                    logger.debug("Control reply dropped because the client queue is full")

    def _reply(self, raw: bytes) -> bytes | None:
        try:
            method, call_id, payload = _unpack_control(raw, self._hmac_key)
        except (FrameAuthError, FrameFormatError):
            return None

        try:
            if method not in _METHOD_TYPES:
                raise NotImplementedError(f"Unknown ControlService method {method}")
            request_type, _ = _METHOD_TYPES[ControlMethod(method)]
            request = request_type.FromString(payload)
            reply = self._dispatch(ControlMethod(method), request)
        except RequestError as exc:
            body = _error(common_pb2.ERROR_CODE_FAILED_PRECONDITION, str(exc))
        except NotImplementedError as exc:
            body = _error(common_pb2.ERROR_CODE_UNSUPPORTED, str(exc), field="control")
        except (DecodeError, ValueError) as exc:
            body = _error(common_pb2.ERROR_CODE_INVALID_ARGUMENT, str(exc))
        except Exception as exc:  # noqa: BLE001 - contain backend failures within their RPC
            logger.error(f"Control RPC {method} failed: {exc}")
            body = _error(common_pb2.ERROR_CODE_INTERNAL, str(exc))
        else:
            body = _OK + reply.SerializeToString()

        return pack_raw_frame(
            ChannelTag.CONTROL_MESSAGE, method, _CALL_ID.pack(call_id) + body, self._hmac_key
        )

    def _dispatch(self, method: ControlMethod, request: Message) -> Message:
        if method == ControlMethod.GET_INFO:
            return self._get_info()
        if method == ControlMethod.HEALTH:
            return self._health(request)
        if method == ControlMethod.GET_LOAD:
            return self._get_load()
        if method == ControlMethod.GET_KV_CAPACITY:
            return self._get_capacity()
        if method == ControlMethod.GET_ITERATION_STATS:
            return self._get_iteration_stats(request)
        if method == ControlMethod.GET_KV_EVENTS:
            return self._get_kv_events(request)
        if method == ControlMethod.GET_TRANSCEIVER_STATE:
            return control_pb2.GetTransceiverStateResponse(
                state=self._worker.get_data_transceiver_state() or b""
            )
        if method == ControlMethod.GET_RUNTIME_METADATA:
            return self._get_runtime_metadata(request)
        return self._admin(request)

    def _get_runtime_metadata(
        self, request: control_pb2.GetRuntimeMetadataRequest
    ) -> control_pb2.GetRuntimeMetadataResponse:
        worker = self._worker
        kind = request.kind
        if kind == control_pb2.RUNTIME_METADATA_KIND_OPENENGINE_DISCOVERY:
            row = worker.get_openengine_discovery()
        elif kind == control_pb2.RUNTIME_METADATA_KIND_DISAGGREGATED_PARAMS:
            row = worker.get_disaggregated_params()
        elif kind == control_pb2.RUNTIME_METADATA_KIND_STARTUP_METRICS:
            row = worker.get_startup_metrics()
        elif kind == control_pb2.RUNTIME_METADATA_KIND_ENGINE_CONFIG:
            row = worker.get_engine_config()
        else:
            raise ValueError(f"Unknown runtime metadata kind {kind}")
        response = control_pb2.GetRuntimeMetadataResponse()
        if isinstance(row, dict):
            response.json = json.dumps(_encode_metadata_value(row), ensure_ascii=False).encode(
                "utf-8"
            )
        return response

    def _get_capacity(self) -> control_pb2.KvCapacityResponse:
        row = self._worker.get_kv_cache_capacity()
        blocks = _number(row, "maxNumBlocks", "max_num_blocks", "max_blocks")
        tokens_per_block = _number(row, "tokensPerBlock", "tokens_per_block")
        return control_pb2.KvCapacityResponse(
            max_blocks=blocks,
            tokens_per_block=tokens_per_block,
            max_tokens=_number(row, "maxNumTokens", "max_num_tokens", "max_tokens")
            or blocks * tokens_per_block,
            host_blocks=_number(row, "hostBlocks", "host_blocks", "hostNumBlocks"),
            kv_events_enabled=bool(row.get("kvEventsEnabled", row.get("kv_events_enabled", False))),
        )

    def _get_info(self) -> control_pb2.GetInfoResponse:
        worker = self._worker
        engine = worker.engine
        args = worker.llm_args
        model = getattr(getattr(engine, "model_engine", None), "model", None)
        capacity = self._get_capacity()
        caps = capabilities_pb2.Capabilities()
        caps.model.engine_name = "trtllm-pytorch"
        caps.model.engine_build = __version__
        caps.model.name = str(getattr(args, "model", "") or "")
        caps.model.vocab_size = (
            getattr(engine, "_num_embeddings", None)
            or getattr(model, "embedding_bias_vocab_size", None)
            or getattr(worker, "vocab_size", 0)
            or 0
        )
        caps.model.max_seq_len = worker.max_seq_len or 0
        caps.model.max_batch_size = getattr(args, "max_batch_size", 0) or 0
        caps.model.max_num_tokens = getattr(args, "max_num_tokens", 0) or 0
        caps.beam.max_beam_width = getattr(args, "max_beam_width", 1) or 1
        caps.kv.tokens_per_block = capacity.tokens_per_block
        caps.kv.total_blocks = capacity.max_blocks
        caps.kv.host_blocks = capacity.host_blocks
        kv_cache_manager = getattr(engine, "kv_cache_manager", None)
        streaming_events = capacity.kv_events_enabled or getattr(
            kv_cache_manager, "streaming_kv_events_enabled", False
        )
        if getattr(engine, "enable_kv_cache_events", False) and not streaming_events:
            caps.kv.events.mode = capabilities_pb2.KV_EVENTS_MODE_PULL
        caps.metrics.iteration_stats = bool(getattr(engine, "enable_iter_perf_stats", False))
        caps.metrics.iteration_stats_max = self._stats.maxlen or 0
        registry = getattr(worker, "logits_processor_registry", None)
        if registry is not None:
            caps.proc.registered_names.extend(registry.names)
            caps.proc.model_owned_names.extend(registry.model_owned_names)
        caps.admin.profile = True
        caps.admin.sleep_wakeup = bool(getattr(args, "sleep_config", None))
        return control_pb2.GetInfoResponse(
            capabilities=caps,
            server=control_pb2.ServerRuntimeInfo(
                version=common_pb2.ProtocolVersion(major=PROTOCOL_MAJOR, minor=PROTOCOL_MINOR),
                host_build=__version__,
                started_at_unix_ms=self._started_at_unix_ms,
                host_clock_ns=time.monotonic_ns(),
            ),
        )

    def _health(self, request: control_pb2.HealthRequest) -> control_pb2.HealthResponse:
        if request.probe:
            raise NotImplementedError("Health probe requires a generation session")
        worker = self._worker
        engine = worker.engine
        adapter_ok = worker._error_queue.empty() and not worker.doing_shutdown
        if getattr(engine, "execution_error", None) is not None or worker._fatal_error:
            state = control_pb2.HEALTH_STATE_DEAD
        elif worker.doing_shutdown or engine is None:
            state = control_pb2.HEALTH_STATE_NOT_SERVING
        elif not adapter_ok:
            state = control_pb2.HEALTH_STATE_DEGRADED
        else:
            state = control_pb2.HEALTH_STATE_SERVING
        response = control_pb2.HealthResponse(state=state)
        executor_ok = state in (control_pb2.HEALTH_STATE_SERVING, control_pb2.HEALTH_STATE_DEGRADED)
        response.checks.add(name="executor_loop", ok=executor_ok)
        response.checks.add(name="adapter", ok=adapter_ok)
        transceiver = getattr(engine, "kv_cache_transceiver", None)
        if transceiver is not None or getattr(worker.llm_args, "cache_transceiver_config", None):
            response.checks.add(name="transceiver", ok=executor_ok and transceiver is not None)
        return response

    def _get_load(self) -> control_pb2.LoadInfo:
        worker = self._worker
        row = worker.get_kv_cache_load()
        if not row:
            return control_pb2.LoadInfo()
        ranks = row.get("ranks", row.get("per_dp_rank", ()))
        engine = worker.engine
        waiting = getattr(engine, "waiting_queue", None)
        intake = getattr(engine, "executor_request_queue", None)
        pending = (len(waiting) if waiting is not None else 0) + (
            intake.get_request_queue_size() if intake is not None else 0
        )
        running = sum(_number(rank, "runningRequests", "running_requests") for rank in ranks)
        used = _number(row, "usedKvBlocks", "kv_blocks_used")
        total = _number(row, "totalKvBlocks", "kv_blocks_total")
        response = control_pb2.LoadInfo(
            kv_blocks_used=used,
            kv_blocks_total=total,
            kv_blocks_free=max(0, total - used),
            inflight_handles=row.get("inflight_handles", len(worker._client_id_to_request_id)),
            running_requests=row.get("running_requests", running),
            queued_requests=row.get("queued_requests", row.get("waiting_requests", pending)),
            running_tokens=_number(row, "runningTokens", "running_tokens"),
            waiting_tokens=_number(row, "waitingTokens", "waiting_tokens"),
        )
        sampled = _number(row, "timestampUnixNanos", "sampled_at_unix_nanos")
        if sampled:
            response.sampled_at_unix_nanos = sampled
        for rank in ranks:
            dp = response.per_dp_rank.add(
                dp_rank=_number(rank, "rank", "dp_rank"),
                running_requests=_number(rank, "runningRequests", "running_requests"),
                queued_requests=_number(rank, "queuedRequests", "queued_requests"),
                kv_blocks_used=_number(rank, "usedKvBlocks", "kv_blocks_used"),
                kv_blocks_total=_number(rank, "totalKvBlocks", "kv_blocks_total"),
                running_tokens=_number(rank, "runningTokens", "running_tokens"),
                waiting_tokens=_number(rank, "waitingTokens", "waiting_tokens"),
            )
            sampled = _number(rank, "timestampUnixNanos", "sampled_at_unix_nanos")
            if sampled:
                dp.sampled_at_unix_nanos = sampled
        return response

    def _get_iteration_stats(
        self, request: control_pb2.GetIterationStatsRequest
    ) -> control_pb2.GetIterationStatsResponse:
        worker = self._worker
        rows = worker.fetch_stats()
        stats = [
            iteration_stats_from_native(_as_dict(row, worker._stats_serializer)) for row in rows
        ]
        self._stats.extend(stats)
        self._unread_stats.extend(stats)
        if not request.consume:
            selected = [
                row
                for row in self._stats
                if not request.HasField("since_iter") or row.iter > request.since_iter
            ]
            return control_pb2.GetIterationStatsResponse(
                stats=selected[: request.max_count or None]
            )
        count = min(request.max_count or len(self._unread_stats), len(self._unread_stats))
        return control_pb2.GetIterationStatsResponse(
            stats=[self._unread_stats.popleft() for _ in range(count)]
        )

    def _get_kv_events(self, request: control_pb2.GetKvEventsRequest) -> stats_pb2.KvEventBatch:
        worker = self._worker
        events = worker.fetch_kv_cache_events()
        truncated = len(self._kv_events) + len(events) > self._kv_events.maxlen
        self._kv_events.extend(
            kv_event_from_native(_as_dict(event, worker._kv_cache_events_serializer))
            for event in events
        )
        count = min(request.max_count or len(self._kv_events), len(self._kv_events))
        return stats_pb2.KvEventBatch(
            events=[self._kv_events.popleft() for _ in range(count)], truncated=truncated
        )

    def _admin(self, request: control_pb2.AdminRequest) -> control_pb2.AdminResponse:
        worker = self._worker
        command = request.WhichOneof("command")
        if command == "start_profile":
            cmd = request.start_profile
            worker.start_profile(
                output_dir=cmd.output_dir if cmd.HasField("output_dir") else None,
                num_steps=cmd.num_steps if cmd.HasField("num_steps") else None,
                start_step=cmd.start_step,
                activities=list(cmd.activities) or None,
            )
        elif command == "stop_profile":
            worker.stop_profile()
        elif command == "sleep":
            worker.sleep(list(request.sleep.tags) or None)
        elif command == "wakeup":
            worker.wakeup(list(request.wakeup.tags) or None)
        else:
            raise NotImplementedError(f"Admin command {command!r} is unsupported")
        return control_pb2.AdminResponse(message="ok")


def _error(code: int, message: str, **fields: str) -> bytes:
    return _ERROR + common_pb2.ErrorInfo(code=code, message=message, **fields).SerializeToString()


def _number(row: dict, *names: str) -> int:
    return next((int(row[name]) for name in names if row.get(name) is not None), 0)


def _as_dict(row: object, serializer: Callable[[object], str]) -> dict:
    if isinstance(row, dict):
        return row
    return json.loads(row if isinstance(row, str) else serializer(row))
