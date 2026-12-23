# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Authenticated ControlService RPCs on a dedicated ZeroMQ IPC lane."""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import time
import uuid
from base64 import b64decode, b64encode
from collections import OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Lock, Thread, current_thread
from types import SimpleNamespace
from typing import TYPE_CHECKING

import zmq
from google.protobuf.message import DecodeError, Message

from ...contracts.engine.v1.bindings import (
    PROTOCOL_MAJOR,
    PROTOCOL_MINOR,
    capabilities_pb2,
    common_pb2,
    control_pb2,
    request_pb2,
    stats_pb2,
)
from ...logger import logger
from ...version import __version__
from ..utils import RequestError
from ..worker_metrics import read_kv_capacity_proto, read_load_info_proto
from .control_stats import iteration_stats_from_native, kv_event_from_native
from .transport import (
    ChannelTag,
    FrameAuthError,
    FrameFormatError,
    ServeEngineZmqError,
    pack_raw_frame,
    unpack_raw_frame,
)
from .worker_bridge import _bump_stat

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
    if _METADATA_TYPE not in row:
        return row
    kind = row[_METADATA_TYPE]
    if kind == "bytes":
        value = row.get("value")
        if not isinstance(value, str):
            raise ValueError("Tagged bytes metadata requires a string value")
        return b64decode(value, validate=True)
    if kind == "path":
        value = row.get("value")
        if not isinstance(value, str):
            raise ValueError("Tagged path metadata requires a string value")
        return Path(value)
    if kind == "mapping":
        value = row.get("value")
        if not isinstance(value, list) or any(
            not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in value
        ):
            raise ValueError("Tagged mapping metadata requires a list of [key, value] pairs")
        try:
            return dict(value)
        except TypeError as exc:
            raise ValueError("Tagged mapping metadata contains an unhashable key") from exc
    if kind == "tuple":
        value = row.get("value")
        if not isinstance(value, list):
            raise ValueError("Tagged tuple metadata requires a list value")
        return tuple(value)
    if kind == "enum":
        module = row.get("module")
        qualname = row.get("qualname")
        name = row.get("name")
        if (
            not isinstance(module, str)
            or not isinstance(qualname, str)
            or (name is not None and not isinstance(name, str))
            or "value" not in row
        ):
            raise ValueError("Tagged enum metadata is missing required fields")
        ref = RuntimeMetadataEnum(module, qualname, name, row["value"])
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
    raise ValueError(f"Unknown tagged metadata type: {kind!r}")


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
_METHOD_RELEASE_STATS_REPLAY = 10
_CALL_ID = struct.Struct("!Q")
_OK = b"\x00"
_ERROR = b"\x01"
_HWM = 64
_POLL_MS = 50
# Matches tensorrt_llm.executor.request.PROFILE_EXPORT_FAILED without importing torch.
_PROFILE_EXPORT_FAILED_PREFIX = "stop_profile: trace export failed"


class _CallHandoff:
    """Coordinate caller cancellation/timeout with the socket thread."""

    def __init__(self, target_future: Future[Message] | None = None) -> None:
        self.lock = Lock()
        self.abandoned = False
        self.handed_off = False
        self._target_future = target_future
        self._future_notified = False

    def abandon(self) -> bool:
        with self.lock:
            self.abandoned = True
            return self.handed_off

    def try_claim(self) -> bool:
        """Atomically claim caller delivery; return False if caller timed out or cancelled."""
        with self.lock:
            if self.abandoned:
                return False
            if self._target_future is not None and not self._future_notified:
                self._future_notified = True
                if not self._target_future.set_running_or_notify_cancel():
                    self.abandoned = True
                    return False
            self.handed_off = True
            return True

    def notify_for_completion(self) -> bool:
        """Notify target_future once so wait()/as_completed() always wake on cancellation."""
        with self.lock:
            if self._target_future is None:
                return False
            if not self._future_notified:
                self._future_notified = True
                if not self._target_future.set_running_or_notify_cancel():
                    self.abandoned = True
                    return False
                self.handed_off = True
                return True
            return self.handed_off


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
        self._completion_queue: SimpleQueue[Callable[[], None] | None] = SimpleQueue()
        self._completion_thread: Thread | None = None
        self._socket: zmq.Socket | None = None
        self._call_id = 0
        self._has_stats_replay = False
        self._timed_out_stop_profile_ids: set[int] = set()
        self._timed_out_start_profile_ids: set[int] = set()
        self._late_stop_profile_error: str | None = None

    def _run_completions(self) -> None:
        while (callback := self._completion_queue.get()) is not None:
            try:
                callback()
            except BaseException as exc:  # noqa: BLE001 - isolate caller callbacks
                logger.error("Control completion callback failed (%s)", type(exc).__name__)

    def _ensure_completion_thread_locked(self) -> None:
        if self._completion_thread is None:
            self._completion_thread = Thread(
                target=self._run_completions,
                name="zmq_control_completion",
                daemon=True,
            )
            self._completion_thread.start()

    def _enqueue(
        self,
        method: ControlMethod,
        request: Message,
        deadline: float,
        handoff: _CallHandoff | None = None,
    ) -> Future[Message]:
        request_type, response_type = _METHOD_TYPES[method]
        if not isinstance(request, request_type):
            raise TypeError(f"{method.name} requires a {request_type.__name__}")
        if self._closed.is_set():
            raise RuntimeError("Control client is closed")
        admin_command = (
            request.WhichOneof("command")
            if method == ControlMethod.ADMIN and isinstance(request, control_pb2.AdminRequest)
            else None
        )
        stats_consume_mode: str | None = None
        if (
            method == ControlMethod.GET_ITERATION_STATS
            and isinstance(request, control_pb2.GetIterationStatsRequest)
            and request.consume
        ):
            stats_consume_mode = (
                "tokenized"
                if request.HasField("consume_token") and request.consume_token
                else "untokenized"
            )
        return self._executor.submit(
            self._call,
            method,
            request.SerializeToString(),
            response_type,
            deadline,
            admin_command,
            handoff,
            stats_consume_mode,
        )

    def _deadline(self, timeout: float | None) -> float:
        return time.monotonic() + (self._timeout if timeout is None else timeout)

    def submit(
        self, method: ControlMethod, request: Message, *, timeout: float | None = None
    ) -> Future[Message]:
        deadline = self._deadline(timeout)
        result: Future[Message] = Future()
        handoff = _CallHandoff(target_future=result)

        def complete(response: Future[Message]) -> None:
            if handoff.notify_for_completion():
                if (error := response.exception()) is not None:
                    result.set_exception(error)
                else:
                    result.set_result(response.result())

        def schedule_complete(response: Future[Message]) -> None:
            # Always dispatch onto _completion_thread so caller callbacks never
            # run on the socket thread or inside submit()'s lock.
            self._completion_queue.put(lambda: complete(response))

        with self._lock:
            pending = self._enqueue(method, request, deadline, handoff=handoff)
            self._ensure_completion_thread_locked()
            pending.add_done_callback(schedule_complete)

        def on_result_done(future: Future[Message]) -> None:
            if future.cancelled():
                handoff.abandon()
                handoff.notify_for_completion()
                pending.cancel()

        result.add_done_callback(on_result_done)
        return result

    def call(
        self, method: ControlMethod, request: Message, *, timeout: float | None = None
    ) -> Message:
        deadline = self._deadline(timeout)
        handoff = _CallHandoff()
        with self._lock:
            future = self._enqueue(method, request, deadline, handoff=handoff)
        try:
            return future.result(timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError as exc:
            if handoff.abandon():
                return future.result()
            future.cancel()
            raise TimeoutError(f"Control RPC {method.name} timed out") from exc

    def _record_stale_profile_reply(self, reply_method: int, reply_id: int, reply: bytes) -> None:
        if reply_method != ControlMethod.ADMIN:
            return
        if reply_id in self._timed_out_stop_profile_ids:
            self._timed_out_stop_profile_ids.remove(reply_id)
            if reply[:1] == _ERROR:
                try:
                    error = common_pb2.ErrorInfo.FromString(reply[1:])
                except DecodeError:
                    return
                if error.message.startswith(_PROFILE_EXPORT_FAILED_PREFIX):
                    self._late_stop_profile_error = error.message
        elif reply_id in self._timed_out_start_profile_ids:
            self._timed_out_start_profile_ids.remove(reply_id)
            if reply[:1] == _OK:
                self._late_stop_profile_error = None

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
        self,
        method: ControlMethod,
        payload: bytes,
        response_type: type[Message],
        deadline: float,
        admin_command: str | None = None,
        handoff: _CallHandoff | None = None,
        stats_consume_mode: str | None = None,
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
        if stats_consume_mode == "tokenized":
            self._has_stats_replay = True
        socket.send(raw, flags=zmq.DONTWAIT)
        _bump_stat("control_frames_sent")

        try:
            while True:
                self._poll(socket, zmq.POLLIN, method, deadline)
                parts = socket.recv_multipart(flags=zmq.DONTWAIT)
                if len(parts) != 1:
                    continue
                try:
                    reply_method, reply_id, reply = _unpack_control(parts[0], self._hmac_key)
                except (FrameAuthError, FrameFormatError):
                    continue
                _bump_stat("control_frames_recv")
                if reply_method != method or reply_id != call_id:
                    self._record_stale_profile_reply(reply_method, reply_id, reply)
                    continue
                status, body = reply[:1], reply[1:]
                if status == _OK:
                    response = response_type.FromString(body)
                    if stats_consume_mode == "untokenized" or (
                        stats_consume_mode == "tokenized"
                        and isinstance(response, control_pb2.GetIterationStatsResponse)
                        and not response.stats
                    ):
                        self._has_stats_replay = False
                    if admin_command == "start_profile":
                        self._timed_out_stop_profile_ids.clear()
                        self._late_stop_profile_error = None
                    elif (
                        admin_command == "stop_profile"
                        and self._late_stop_profile_error is not None
                    ):
                        if handoff is not None and not handoff.try_claim():
                            raise RequestError(self._late_stop_profile_error)
                        late_error = self._late_stop_profile_error
                        self._late_stop_profile_error = None
                        raise RequestError(late_error)
                    if handoff is not None:
                        handoff.try_claim()
                    return response
                if status == _ERROR:
                    error = common_pb2.ErrorInfo.FromString(body)
                    if (
                        admin_command == "stop_profile"
                        and error.message.startswith(_PROFILE_EXPORT_FAILED_PREFIX)
                        and handoff is not None
                    ):
                        if not handoff.try_claim():
                            self._late_stop_profile_error = error.message
                    elif handoff is not None:
                        handoff.try_claim()
                    if error.code == common_pb2.ERROR_CODE_FAILED_PRECONDITION:
                        raise RequestError(error.message)
                    raise ZmqControlError(error)
                raise FrameFormatError(f"Control RPC {method.name} returned an invalid status")
        except TimeoutError:
            if admin_command == "stop_profile":
                self._timed_out_stop_profile_ids.add(call_id)
            elif admin_command == "start_profile":
                self._timed_out_start_profile_ids.add(call_id)
            raise

    def _release_stats_replay_on_close(self, socket: zmq.Socket) -> bool:
        self._has_stats_replay = False
        try:
            if not (socket.poll(0, zmq.POLLOUT) & zmq.POLLOUT):
                return False
            self._call_id += 1
            call_id = self._call_id
            raw = pack_raw_frame(
                ChannelTag.CONTROL_MESSAGE,
                _METHOD_RELEASE_STATS_REPLAY,
                _CALL_ID.pack(call_id),
                self._hmac_key,
            )
            socket.send(raw, flags=zmq.DONTWAIT)
            _bump_stat("control_frames_sent")
            deadline = time.monotonic() + 0.25
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not (
                    socket.poll(math.ceil(remaining * 1000), zmq.POLLIN) & zmq.POLLIN
                ):
                    return False
                parts = socket.recv_multipart(flags=zmq.DONTWAIT)
                if len(parts) != 1:
                    continue
                try:
                    reply_method, reply_id, _ = _unpack_control(parts[0], self._hmac_key)
                except (FrameAuthError, FrameFormatError):
                    continue
                _bump_stat("control_frames_recv")
                if reply_method == _METHOD_RELEASE_STATS_REPLAY and reply_id == call_id:
                    return True
        except zmq.ZMQError:
            return False

    def _close_socket(self) -> None:
        if self._socket is not None:
            socket = self._socket
            self._socket = None
            if self._has_stats_replay:
                self._release_stats_replay_on_close(socket)
            socket.close()

    def close(self) -> None:
        with self._lock:
            if self._closed.is_set():
                return
            self._closed.set()
            completion_thread = self._completion_thread
            try:
                self._executor.submit(self._close_socket)
            except RuntimeError:
                # Interpreter teardown can stop the executor before atexit
                # handlers run. Join the owner before closing its socket.
                pass
        self._executor.shutdown(wait=True)
        self._close_socket()
        if completion_thread is not None:
            # Enqueue exit sentinel after all accepted completions so queued
            # public futures still resolve once any blocked callback returns.
            self._completion_queue.put(None)
            # Join briefly so idle completion threads exit cleanly, without
            # blocking shutdown on a caller-owned callback waiting for shutdown.
            if current_thread() is not completion_thread:
                completion_thread.join(timeout=0.05)


def _is_per_rank_dict_entry(entry: object) -> bool:
    return (
        isinstance(entry, tuple)
        and len(entry) == 2
        and entry[0] == "per_rank_dict"
        and isinstance(entry[1], dict)
    )


def _strict_value_equal(a: object, b: object) -> bool:
    """Type-preserving structural equality so e.g. float 1.0 never matches int 1."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, dict):
        if len(a) != len(b) or a.keys() != b.keys():
            return False
        return all(_strict_value_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_strict_value_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _peek_native_stats(worker: object) -> tuple[list[object], int, list[object], bool] | None:
    """Return (snapshot, replaceable idle-heartbeat tail count, raw engine entries, exact_raw)."""
    engine = getattr(worker, "engine", None)
    peek_with_tail = getattr(engine, "_peek_iteration_stats_with_heartbeat_tail", None)
    if callable(peek_with_tail):
        rows, hb_tail, raw_entries = peek_with_tail()
        return list(rows), int(hb_tail), list(raw_entries), True
    peek = getattr(engine, "peek_latest_iteration_stats", None)
    lock = getattr(engine, "stats_lock", None)
    if lock is not None:
        with lock:
            stats = getattr(engine, "stats", None)
            if isinstance(stats, (list, deque)) and not getattr(
                engine, "_pending_rank_observations", None
            ):
                rows = list(stats)
                previous = getattr(engine, "_idle_heartbeat_rows", ())
                count = len(previous)
                hb_tail = (
                    count
                    if count
                    and len(rows) >= count
                    and all(kept is row for kept, row in zip(rows[-count:], previous))
                    else 0
                )
                return rows, hb_tail, rows, True
    if callable(peek):
        rows = list(peek())
        hb_tail = 0
        if lock is not None:
            with lock:
                previous = list(getattr(engine, "_idle_heartbeat_rows", ()))
        else:
            previous = list(getattr(engine, "_idle_heartbeat_rows", ()))
        count = len(previous)
        if (
            count
            and len(rows) >= count
            and all(kept is row for kept, row in zip(rows[-count:], previous))
        ):
            hb_tail = count
        return rows, hb_tail, rows, False
    return None


def _drain_native_stats(worker: object) -> tuple[list[object], list[object], bool]:
    """Drain native stats and return (rows, raw_entries, exact_raw)."""
    fetch_raw = getattr(worker, "_fetch_stats_with_raw_entries", None)
    if callable(fetch_raw):
        rows, raw_entries, exact_raw = fetch_raw()
        return list(rows), list(raw_entries), bool(exact_raw)
    rows = list(worker.fetch_stats())
    return rows, rows, False


def _read_native_kv_dropped_count(worker: object) -> int | None:
    """Return monotonic dropped KV-event count when exposed by the native event manager."""
    engine = getattr(worker, "engine", None)
    kv_mgr = getattr(engine, "kv_cache_manager", None)
    event_mgr = getattr(kv_mgr, "event_manager", None)
    for owner in (worker, engine, kv_mgr, event_mgr):
        if owner is None:
            continue
        getter = getattr(owner, "get_dropped_kv_events_count", None)
        if callable(getter):
            val = getter()
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                return val
        for attr in ("dropped_kv_events_count", "dropped_event_count"):
            val = getattr(owner, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                return val
    return None


def _local_config(directory: Path | None, name: str) -> dict:
    if directory is None:
        return {}
    try:
        data = json.loads((directory / name).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning(f"Cannot read {name} for GetInfo: {exc}")
        return {}
    return data if isinstance(data, dict) else {}


def _tokenizer_metadata(root: Path | None) -> dict:
    """Resolve special tokens and count added tokens without loading remote code."""
    metadata = _local_config(root, "tokenizer_config.json")
    metadata.pop("vocab_size", None)
    serialized = _local_config(root, "tokenizer.json")
    model = serialized.get("model") or {}
    vocab = model.get("vocab") if isinstance(model, dict) else None
    if isinstance(vocab, list):
        # Unigram vocabularies store token and score pairs in token ID order.
        vocab = {row[0]: i for i, row in enumerate(vocab) if isinstance(row, list) and row}
    if not isinstance(vocab, dict):
        return metadata
    for token in serialized.get("added_tokens") or ():
        if isinstance(token, dict) and "content" in token and "id" in token:
            vocab[token["content"]] = token["id"]
    if vocab:
        metadata["vocab_size"] = len(vocab)
    for name in ("bos_token", "eos_token", "pad_token"):
        text = metadata.get(name)
        if isinstance(text, dict):
            text = text.get("content")
        if isinstance(text, str) and text in vocab:
            metadata[f"{name}_id"] = vocab[text]
    return metadata


def _model_metadata(worker: BaseWorker, model: object, caps: capabilities_pb2.Capabilities) -> None:
    """Read local token metadata even when MPI omits the tokenizer."""
    from .tokenizer_fingerprint import compute_local_tokenizer_fingerprint

    args = worker.llm_args
    model_dir = getattr(worker, "_hf_model_dir", None) or getattr(worker, "hf_model_dir", None)
    model_dir = model_dir or getattr(args, "model", None)
    root = Path(model_dir) if isinstance(model_dir, (str, Path)) else None
    source = getattr(args, "tokenizer", None)
    tok_dir = (
        getattr(worker, "_tokenizer_dir", None)
        or getattr(worker, "tokenizer_dir", None)
        or getattr(args, "tokenizer_dir", None)
    )
    if not tok_dir and isinstance(source, (str, Path)) and Path(source).is_dir():
        tok_dir = source
    tok_root = Path(tok_dir) if tok_dir else root
    config = _local_config(root, "config.json")
    generation = _local_config(root, "generation_config.json")
    pretrained = getattr(getattr(model, "model_config", None), "pretrained_config", None)
    if pretrained is None:
        pretrained = getattr(model, "config", None)
    if not caps.model.vocab_size:
        caps.model.vocab_size = (
            getattr(pretrained, "vocab_size", None) or config.get("vocab_size") or 0
        )
    tokenizer = getattr(worker, "_tokenizer", None) or getattr(worker, "tokenizer", None)
    if tokenizer is None:
        metadata = _tokenizer_metadata(tok_root)
        tokenizer = SimpleNamespace(
            vocab_size=metadata.get("vocab_size", 0),
            bos_token_id=metadata.get(
                "bos_token_id",
                config.get("bos_token_id", getattr(pretrained, "bos_token_id", None)),
            ),
            eos_token_id=metadata.get(
                "eos_token_id",
                config.get("eos_token_id", getattr(pretrained, "eos_token_id", None)),
            ),
            pad_token_id=metadata.get("pad_token_id"),
        )
    hf = getattr(tokenizer, "tokenizer", None) or tokenizer
    for name in ("bos_token_id", "pad_token_id"):
        for value in (
            generation.get(name),
            config.get(name),
            getattr(pretrained, name, None),
            getattr(hf, name, None),
        ):
            if type(value) is int and 0 <= value < (1 << 31):
                setattr(caps.model, name, value)
                break
    eos_ids = []
    for source in (
        config.get("eos_token_id"),
        getattr(pretrained, "eos_token_id", None),
        generation.get("eos_token_id"),
        getattr(hf, "eos_token_id", None),
    ):
        values = source if isinstance(source, (list, tuple)) else [source]
        eos_ids.extend(value for value in values if type(value) is int)
    caps.model.eos_token_ids.extend(dict.fromkeys(eos_ids))
    try:
        fingerprint = compute_local_tokenizer_fingerprint(tokenizer, root, tokenizer_dir=tok_root)
    except (OSError, ValueError) as exc:
        logger.warning(f"Cannot read tokenizer fingerprint: {exc}")
        fingerprint = compute_local_tokenizer_fingerprint(tokenizer)
    caps.tokenizer.CopyFrom(fingerprint.to_proto())
    engine = worker.engine
    features = getattr(getattr(engine, "model_engine", None), "attn_runtime_features", None)
    caps.model.chunked_prefill = bool(
        getattr(features, "chunked_prefill", getattr(args, "enable_chunked_prefill", False))
    )
    caps.model.is_encoder_decoder = bool(
        getattr(
            engine,
            "is_encoder_decoder",
            getattr(pretrained, "is_encoder_decoder", config.get("is_encoder_decoder", False)),
        )
    )
    caps.model.stream_interval = (
        getattr(engine, "stream_interval", None) or getattr(args, "stream_interval", None) or 1
    )


def _generation_capabilities(worker: BaseWorker, caps: capabilities_pb2.Capabilities) -> None:
    """Declare the parameter domains for the active sampler."""
    from ...sampling_params import MAX_TOP_LOGPROBS

    spec = getattr(worker.llm_args, "speculative_config", None)
    mode = getattr(spec, "spec_dec_mode", None)
    one_model = mode is not None and mode.use_one_engine()
    sampling = caps.sampling
    # PyExecutor admits a parent and all its children together in get_from_waiting_queue.
    sampling.max_num_sequences = getattr(worker.engine, "max_num_active_requests", None) or 1
    any_value = capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    for field in (
        sampling.temperature,
        sampling.top_k,
        sampling.top_p,
        sampling.min_p,
        sampling.seed,
        sampling.repetition_penalty,
        sampling.presence_penalty,
        sampling.frequency_penalty,
        sampling.prompt_ignore_length,
    ):
        field.kind = any_value
    sampling.seed_scope = capabilities_pb2.SEED_SCOPE_BATCH_DEPENDENT
    sampling.logit_bias.supported = True
    stop = caps.stop
    # No sampler count limit applies. A protobuf message must fit in a signed 32-bit size.
    # Each nonempty TokenSeq needs two envelope bytes, a field tag and at least one sfixed32.
    stop.max_sequences = (2**31 - 1) // 7
    stop.max_sequence_len = caps.model.max_seq_len
    stop.bad_sequences = True
    lp = caps.logprobs
    lp.prompt.supported = not one_model
    if lp.prompt.supported:
        lp.prompt.max_top_k = MAX_TOP_LOGPROBS
        lp.prompt.cached_prefix = capabilities_pb2.PROMPT_LOGPROBS_CACHED_PREFIX_BYPASS_REUSE
    if one_model:
        sampler = getattr(worker.engine, "sampler", None)
        get_caps = getattr(sampler, "sampling_capabilities", None)
        features = get_caps() if callable(get_caps) else None

        sampling.max_num_sequences = 1
        for field in (stop.min_tokens, sampling.no_repeat_ngram_size):
            field.kind = capabilities_pb2.PARAM_DOMAIN_KIND_VALUES
            field.values.append(0)
        if not (features and features.min_p):
            sampling.min_p.kind = capabilities_pb2.PARAM_DOMAIN_KIND_VALUES
            sampling.min_p.values.append(0)
        edits = bool(features and features.logit_edits)
        stop.bad_sequences = sampling.logit_bias.supported = edits
        if edits:
            from ..._torch.speculative import logit_edits

            sampling.logit_bias.max_entries = logit_edits.MAX_BIAS_TOKENS
            stop.max_bad_sequences = logit_edits.MAX_BAD_WORDS
            stop.max_bad_sequence_len = logit_edits.MAX_BAD_WORD_LEN
        if not (features and features.penalties):
            for domain, default in (
                (sampling.repetition_penalty, 1),
                (sampling.presence_penalty, 0),
                (sampling.frequency_penalty, 0),
            ):
                domain.kind = capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY
                domain.default_value = default
        if features and features.raw_logprobs:
            # PROCESSED requires temperature-only sampling without penalties or logit edits.
            # The wire domains cannot express this combination.
            lp.max_top_k = 0
            lp.modes.append(request_pb2.LOGPROBS_MODE_RAW)
        return
    else:
        for field in (
            sampling.top_p_decay,
            sampling.top_p_min,
            sampling.top_p_reset_ids,
            sampling.no_repeat_ngram_size,
            stop.min_tokens,
        ):
            field.kind = any_value
        lp.max_top_k = MAX_TOP_LOGPROBS
        lp.rank = True
    lp.modes.extend((request_pb2.LOGPROBS_MODE_RAW, request_pb2.LOGPROBS_MODE_PROCESSED))


class ZmqControlServer:
    """Rank-zero ControlService adapter and its ROUTER socket owner."""

    _MAX_REPLAY_CLIENTS = 32
    _REPLAY_CACHE_TTL_S = 60.0
    _MAX_EXPIRED_TOMBSTONES = 1024
    # Tombstones for TTL-evicted replay tokens are retained for this multiple of
    # replay_cache_ttl_s (300 s at default TTL). Retries of an evicted token
    # within the retention horizon raise RequestError; once past the horizon,
    # tombstones are purged to restore admission capacity without unbounded growth
    # and retries after the horizon are no longer rejected.
    _TOMBSTONE_RETENTION_MULTIPLIER = 5.0

    def __init__(
        self,
        worker: BaseWorker,
        addr: str,
        hmac_key: bytes,
        *,
        drain_timeout: float = 60.0,
        replay_cache_ttl_s: float = _REPLAY_CACHE_TTL_S,
        tombstone_retention_s: float | None = None,
    ) -> None:
        self._worker = worker
        self._metadata = None
        self._addr = addr
        self._hmac_key = hmac_key
        self._stop = Event()
        self._bound: Future[None] = Future()
        self._thread = Thread(target=self._run, name="zmq_control_server", daemon=True)
        self._drain_timeout = drain_timeout
        self._admin_requests: SimpleQueue[tuple[bytes, int, bytes] | None] = SimpleQueue()
        self._admin_replies: SimpleQueue[tuple[bytes, bytes]] = SimpleQueue()
        self._admin_thread = Thread(target=self._serve_admin, name="zmq_control_admin", daemon=True)
        self._started_at_unix_ms = time.time_ns() // 1_000_000
        stats_max = getattr(worker.llm_args, "iter_stats_max_iterations", None)
        if not stats_max:
            stats_max = getattr(worker.engine, "max_stats_len", None)
        if stats_max is None:
            stats_max = 1000
        maxlen = None if stats_max < 0 else stats_max
        engine_stats_max = getattr(worker.engine, "max_stats_len", None)
        if engine_stats_max is None:
            engine_stats_max = stats_max
        self._unread_stats_maxlen = None if engine_stats_max < 0 else engine_stats_max
        mapping = getattr(worker, "mapping", None)
        parallel = getattr(worker.llm_args, "parallel_config", None)
        adp_enabled = bool(
            getattr(mapping, "enable_attention_dp", False)
            or getattr(parallel, "enable_attention_dp", False)
            or getattr(worker.engine, "enable_attention_dp", False)
        )
        tp_size = (
            getattr(mapping, "tp_size", None)
            or getattr(parallel, "tp_size", None)
            or getattr(getattr(worker.engine, "dist", None), "tp_size", None)
            or 1
        )
        gather_all_ranks = os.environ.get("TLLM_METRICS_ALL_RANKS", "0") == "1"
        self._stats_all_ranks_tp = (
            tp_size if adp_enabled and tp_size > 1 and gather_all_ranks else 1
        )
        self._stats: deque[_StatsEntry] = deque(maxlen=maxlen)
        self._last_peeked_stats: list[tuple[object, _StatsEntry]] = []
        self._last_peeked_exact_raw: bool = True
        # Native retention is per rank. A pull can contain more rows than the
        # history window, and a partial consume must retain the unread tail.
        self._partial_consume_tail: deque[_StatsEntry] = deque()
        self._unread_stats: deque[_StatsEntry] = deque()
        self._quarantined_raws: deque[object] = deque(maxlen=max(64, maxlen or 256))
        # Per-client last consumed page replay cache (bounded by 1 page/client, max 32 clients).
        self._replay_cache_ttl_s = replay_cache_ttl_s
        self._tombstone_retention_s = (
            replay_cache_ttl_s * self._TOMBSTONE_RETENTION_MULTIPLIER
            if tombstone_retention_s is None
            else tombstone_retention_s
        )
        self._last_consume_by_client: OrderedDict[
            bytes, tuple[int, control_pb2.GetIterationStatsResponse, float]
        ] = OrderedDict()
        self._expired_consume_tokens: OrderedDict[bytes, tuple[int, float]] = OrderedDict()
        self._ipc_path: Path | None = None
        self._kv_events: deque[tuple[stats_pb2.KvEvent, bool]] = deque()
        self._kv_event_next_id: dict[int | None, int] = {}
        self._last_kv_dropped_count = _read_native_kv_dropped_count(worker) or 0
        self._kv_overflow_pending = False

    def start(self) -> None:
        self._thread.start()
        self._bound.result()
        self._admin_thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            self._join_for_shutdown(self._thread)
        if self._admin_thread.ident is not None:
            self._admin_requests.put(None)
            self._join_for_shutdown(self._admin_thread)
        self._last_consume_by_client.clear()
        self._expired_consume_tokens.clear()
        ipc_path, self._ipc_path = self._ipc_path, None
        if ipc_path is not None:
            try:
                ipc_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning(f"Unable to remove control socket {ipc_path}: {exc}")

    def _join_for_shutdown(self, thread: Thread) -> None:
        thread.join(timeout=self._drain_timeout)
        if thread.is_alive():
            logger.warning(f"{thread.name} is still handling an RPC during worker shutdown")
            # The worker still owns live engine resources until this call
            # returns, including when a backend operation exceeds the grace period.
            thread.join()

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
            while not self._stop.is_set():
                try:
                    identity, reply = self._admin_replies.get_nowait()
                except Empty:
                    break
                self._send(socket, identity, reply)
            if not socket.poll(_POLL_MS) or self._stop.is_set():
                continue
            parts = socket.recv_multipart()
            if len(parts) != 2:
                continue
            identity, raw = parts
            try:
                method, call_id, payload = _unpack_control(raw, self._hmac_key)
            except (FrameAuthError, FrameFormatError):
                continue
            _bump_stat("control_frames_recv")
            if method == ControlMethod.ADMIN:
                self._touch_replay_client(identity)
                self._admin_requests.put((identity, call_id, payload))
            else:
                self._send(
                    socket, identity, self._reply(method, call_id, payload, client_id=identity)
                )

    def _serve_admin(self) -> None:
        while (item := self._admin_requests.get()) is not None and not self._stop.is_set():
            identity, call_id, payload = item
            reply = self._reply(ControlMethod.ADMIN, call_id, payload, client_id=identity)
            self._admin_replies.put((identity, reply))

    @staticmethod
    def _send(socket: zmq.Socket, identity: bytes, reply: bytes) -> None:
        try:
            socket.send_multipart([identity, reply], flags=zmq.DONTWAIT)
            _bump_stat("control_frames_sent")
        except zmq.Again:
            logger.debug("Control reply dropped because the client queue is full")

    def _reply(self, method: int, call_id: int, payload: bytes, *, client_id: bytes = b"") -> bytes:
        if method == _METHOD_RELEASE_STATS_REPLAY:
            if client_id:
                self._last_consume_by_client.pop(client_id, None)
                self._expired_consume_tokens.pop(client_id, None)
            return pack_raw_frame(
                ChannelTag.CONTROL_MESSAGE, method, _CALL_ID.pack(call_id) + _OK, self._hmac_key
            )
        try:
            if method not in _METHOD_TYPES:
                raise NotImplementedError(f"Unknown ControlService method {method}")
            request_type, _ = _METHOD_TYPES[ControlMethod(method)]
            request = request_type.FromString(payload)
            reply = self._dispatch(ControlMethod(method), request, client_id=client_id)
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

    def _dispatch(
        self, method: ControlMethod, request: Message, *, client_id: bytes = b""
    ) -> Message:
        if client_id and method not in (ControlMethod.GET_ITERATION_STATS, ControlMethod.ADMIN):
            self._touch_replay_client(client_id)
        if method == ControlMethod.GET_INFO:
            return self._get_info()
        if method == ControlMethod.HEALTH:
            return self._health(request)
        if method == ControlMethod.GET_LOAD:
            return self._get_load()
        if method == ControlMethod.GET_KV_CAPACITY:
            return self._get_capacity()
        if method == ControlMethod.GET_ITERATION_STATS:
            return self._get_iteration_stats(request, client_id=client_id)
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
        return read_kv_capacity_proto(self._worker)

    def prepare_metadata(self) -> None:
        """Prepare static supervised capabilities before the control thread accepts requests."""
        if getattr(self._worker, "supervised_config", None) is None:
            return
        caps = capabilities_pb2.Capabilities()
        model = getattr(getattr(self._worker.engine, "model_engine", None), "model", None)
        caps.model.max_seq_len = self._worker.max_seq_len or 0
        try:
            _model_metadata(self._worker, model, caps)
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            logger.warning(f"Cannot prepare local model metadata: {exc}")
        _generation_capabilities(self._worker, caps)
        self._metadata = caps

    def _get_info(self) -> control_pb2.GetInfoResponse:
        worker = self._worker
        engine = worker.engine
        args = worker.llm_args
        model = getattr(getattr(engine, "model_engine", None), "model", None)
        capacity = self._get_capacity()
        caps = capabilities_pb2.Capabilities()
        if self._metadata is not None:
            caps.CopyFrom(self._metadata)
        caps.model.engine_name = "trtllm-pytorch"
        caps.model.engine_build = __version__
        caps.model.name = str(getattr(args, "model", "") or "")
        caps.model.vocab_size = (
            getattr(engine, "_num_embeddings", None)
            or getattr(model, "embedding_bias_vocab_size", None)
            or getattr(worker, "vocab_size", 0)
            or caps.model.vocab_size
        )
        caps.model.max_seq_len = worker.max_seq_len or 0
        caps.model.max_batch_size = getattr(args, "max_batch_size", 0) or 0
        caps.model.max_num_tokens = getattr(args, "max_num_tokens", 0) or 0
        caps.beam.max_beam_width = getattr(args, "max_beam_width", 1) or 1
        caps.kv.tokens_per_block = capacity.tokens_per_block
        caps.kv.total_blocks = capacity.max_blocks
        caps.kv.host_blocks = capacity.host_blocks
        mapping = getattr(worker, "mapping", None)
        parallel = getattr(args, "parallel_config", None)
        adp_enabled = bool(
            getattr(mapping, "enable_attention_dp", False)
            or getattr(parallel, "enable_attention_dp", False)
            or getattr(engine, "enable_attention_dp", False)
        )
        tp_size = getattr(mapping, "tp_size", None) or getattr(parallel, "tp_size", 0) or 0
        kv_cache_manager = getattr(engine, "kv_cache_manager", None)
        streaming_events = capacity.kv_events_enabled or getattr(
            kv_cache_manager, "streaming_kv_events_enabled", False
        )
        # Buffered attention-DP shares one FIFO across ranks, where cross-rank
        # eviction is undetectable by per-rank event_id gaps if the evicted rank
        # stays idle. Only advertise PULL under multi-rank ADP when a native
        # dropped-event counter is exposed so KvEventBatch.truncated stays exact.
        adp_shared_fifo = adp_enabled and tp_size > 1
        if (
            getattr(engine, "enable_kv_cache_events", False)
            and not streaming_events
            and (not adp_shared_fifo or _read_native_kv_dropped_count(worker) is not None)
        ):
            caps.kv.events.mode = capabilities_pb2.KV_EVENTS_MODE_PULL
        caps.metrics.iteration_stats = bool(getattr(engine, "enable_iter_perf_stats", False))
        caps.metrics.iteration_stats_max = self._stats.maxlen or 0
        caps.parallel.tp = tp_size
        caps.parallel.pp = getattr(mapping, "pp_size", None) or getattr(parallel, "pp_size", 0) or 0
        caps.parallel.cp = getattr(mapping, "cp_size", None) or getattr(parallel, "cp_size", 0) or 0
        caps.parallel.ep = (
            getattr(mapping, "moe_ep_size", None)
            or getattr(parallel, "moe_ep_size", None)
            or getattr(parallel, "moe_expert_parallel_size", 0)
            or 0
        )
        caps.parallel.attention_dp_enabled = bool(
            getattr(mapping, "enable_attention_dp", False)
            or getattr(parallel, "enable_attention_dp", False)
        )
        caps.admin.profile = True
        caps.admin.sleep_wakeup = bool(getattr(args, "sleep_config", None))
        return control_pb2.GetInfoResponse(
            capabilities=caps,
            server=control_pb2.ServerRuntimeInfo(
                version=common_pb2.ProtocolVersion(major=PROTOCOL_MAJOR, minor=PROTOCOL_MINOR),
                host_build=__version__,
                started_at_unix_ms=self._started_at_unix_ms,
                host_clock_ns=int(time.monotonic() * 1_000_000_000),
                stats_replay_horizon_ms=int(
                    (self._replay_cache_ttl_s + self._tombstone_retention_s) * 1000
                ),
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
        return read_load_info_proto(self._worker, fallback_to_engine_counts=False)

    def _trim_unread_stats(self, latest_batch: list[_StatsEntry]) -> None:
        if not latest_batch or self._unread_stats_maxlen is None:
            return
        # Mirror native PyExecutor FIFO capacity (from worker.engine.max_stats_len,
        # independent of the history window): only all-rank gather (TLLM_METRICS_ALL_RANKS=1
        # with attention DP and tp_size > 1) uses max_stats_len * tp_size; regular
        # _append_iter_stats / _append_stats_rows retains max_stats_len + 1 rows even
        # when fanout rows carry multiple rank IDs.
        native_cap = (
            self._unread_stats_maxlen * self._stats_all_ranks_tp
            if self._stats_all_ranks_tp > 1
            else self._unread_stats_maxlen + 1
        )
        cap = max(native_cap, len(latest_batch))
        overflow = len(self._unread_stats) - cap
        for _ in range(max(0, overflow)):
            self._unread_stats.popleft()

    def _promote_evicted_peeked_stats(
        self,
        raw_current: list[object],
        current: list[_StatsEntry],
        *,
        exact_raw: bool,
        serializer: Callable[[object], str],
    ) -> None:
        """Move rows evicted from the front of the native buffer into _stats."""
        prev = self._last_peeked_stats
        if not prev:
            return
        if not current:
            self._stats.extend(row for _, row in prev)
            return
        first_raw = raw_current[0]
        for idx, (prev_raw, _) in enumerate(prev):
            if prev_raw is first_raw:
                self._stats.extend(row for _, row in prev[:idx])
                return
        # When either side came from a legacy peek/drain that did not preserve
        # pre-overlay engine.stats identities, fall back to (iter, rank) if an
        # observation overlay tuple is present. If the head of current is
        # unconvertible, anchor on the first convertible entry instead of
        # promoting the entire previous snapshot and duplicating overlapping rows.
        if not (self._last_peeked_exact_raw and exact_raw):
            for cur_idx, cur_entry in enumerate(current):
                try:
                    cur_key = cur_entry.iter_and_rank(serializer)
                except Exception:
                    continue
                cur_wrapped = _is_per_rank_dict_entry(raw_current[cur_idx])
                for idx, (prev_raw, row) in enumerate(prev):
                    if cur_wrapped or _is_per_rank_dict_entry(prev_raw):
                        try:
                            row_key = row.iter_and_rank(serializer)
                        except Exception:
                            continue
                        if row_key == cur_key:
                            evicted_end = max(0, idx - cur_idx)
                            self._stats.extend(prev_row for _, prev_row in prev[:evicted_end])
                            return
                break
            max_overlap = min(len(prev), len(raw_current))
            for overlap in range(max_overlap, 0, -1):
                if all(
                    _strict_value_equal(prev[len(prev) - overlap + i][0], raw_current[i])
                    for i in range(overlap)
                ):
                    self._stats.extend(prev_row for _, prev_row in prev[: len(prev) - overlap])
                    return
        self._stats.extend(row for _, row in prev)

    def _is_quarantined_raw(self, raw_obj: object, *, exact_raw: bool) -> bool:
        if not self._quarantined_raws:
            return False
        if exact_raw:
            return any(q is raw_obj for q in self._quarantined_raws)
        return any(_strict_value_equal(q, raw_obj) for q in self._quarantined_raws)

    def _quarantine_bad_stats_entry(self, bad: _StatsEntry) -> None:
        """Drop an unconvertible stats entry from all buffers so it cannot poison future polls."""
        self._stats = deque((e for e in self._stats if e is not bad), maxlen=self._stats.maxlen)
        self._partial_consume_tail = deque(e for e in self._partial_consume_tail if e is not bad)
        self._unread_stats = deque(e for e in self._unread_stats if e is not bad)
        if self._last_peeked_stats:
            self._last_peeked_stats = [
                pair for pair in self._last_peeked_stats if pair[1] is not bad
            ]
        raw_ref = bad.raw_ref
        if raw_ref is not None and not any(q is raw_ref for q in self._quarantined_raws):
            self._quarantined_raws.append(raw_ref)

    def _materialize_or_quarantine(
        self, entry: _StatsEntry, serializer: Callable[[object], str]
    ) -> stats_pb2.IterationStats:
        try:
            return entry.materialize(serializer)
        except Exception:
            self._quarantine_bad_stats_entry(entry)
            raise

    def _iter_num_or_quarantine(
        self, entry: _StatsEntry, serializer: Callable[[object], str]
    ) -> int:
        try:
            return entry.iter_num(serializer)
        except Exception:
            self._quarantine_bad_stats_entry(entry)
            raise

    def _touch_replay_client(self, client_id: bytes, now: float | None = None) -> None:
        entry = self._last_consume_by_client.get(client_id)
        if entry is not None:
            ts = time.monotonic() if now is None else now
            self._last_consume_by_client[client_id] = (entry[0], entry[1], ts)
            self._last_consume_by_client.move_to_end(client_id)

    def _prune_expired_replays(self, now: float) -> None:
        retention = self._tombstone_retention_s
        while self._expired_consume_tokens:
            oldest_tombstone_id, (_, evicted_at) = next(iter(self._expired_consume_tokens.items()))
            if now - evicted_at < retention:
                break
            self._expired_consume_tokens.pop(oldest_tombstone_id, None)

        ttl = self._replay_cache_ttl_s
        while (
            self._last_consume_by_client
            and len(self._expired_consume_tokens) < self._MAX_EXPIRED_TOMBSTONES
        ):
            oldest_id, (token, _, cached_at) = next(iter(self._last_consume_by_client.items()))
            if now - cached_at < ttl:
                break
            self._last_consume_by_client.pop(oldest_id, None)
            self._expired_consume_tokens[oldest_id] = (token, now)
            self._expired_consume_tokens.move_to_end(oldest_id)

    def _get_iteration_stats(
        self, request: control_pb2.GetIterationStatsRequest, *, client_id: bytes = b""
    ) -> control_pb2.GetIterationStatsResponse:
        now = time.monotonic()
        if not request.consume and client_id:
            self._touch_replay_client(client_id, now)
        worker = self._worker
        serializer = worker._stats_serializer
        has_since = request.HasField("since_iter")
        since_iter = request.since_iter if has_since else None
        consume_token = (
            int(request.consume_token)
            if request.consume and request.HasField("consume_token") and request.consume_token
            else None
        )
        if request.consume:
            if request.HasField("consume_deadline_host_clock_ns"):
                now_ns = int(now * 1_000_000_000)
                if now_ns >= request.consume_deadline_host_clock_ns:
                    raise RequestError(
                        "Control stats consume request expired before server execution"
                    )
                max_deadline_ns = now_ns + int(
                    (self._replay_cache_ttl_s + self._tombstone_retention_s) * 1_000_000_000
                )
                if request.consume_deadline_host_clock_ns > max_deadline_ns:
                    raise RequestError(
                        "Control stats consume deadline exceeds server replay protection window"
                    )
            # Check active replay hits before any TTL pruning so an idle live client
            # always recovers its cached page when capacity is not exhausted.
            cached = self._last_consume_by_client.get(client_id)
            if consume_token is not None and cached is not None and cached[0] == consume_token:
                self._last_consume_by_client[client_id] = (cached[0], cached[1], now)
                self._last_consume_by_client.move_to_end(client_id)
                return cached[1]
            # Fail loudly without popping new rows if this exact token was previously
            # evicted under TTL capacity pressure and is still inside the tombstone
            # retention horizon. Retries after the retention horizon are not rejected.
            expired_entry = self._expired_consume_tokens.get(client_id)
            if expired_entry is not None and now - expired_entry[1] >= self._tombstone_retention_s:
                self._expired_consume_tokens.pop(client_id, None)
                expired_entry = None
            if (
                consume_token is not None
                and expired_entry is not None
                and expired_entry[0] == consume_token
            ):
                raise RequestError(
                    "Control stats replay token expired; previously consumed page is no longer cached"
                )
            # Client advanced past its previous token (or sent un-tokenized consume);
            # release its acknowledged slot and any stale tombstone immediately.
            if cached is not None:
                self._last_consume_by_client.pop(client_id, None)
            if expired_entry is not None:
                self._expired_consume_tokens.pop(client_id, None)
            if (
                consume_token is not None
                and len(self._last_consume_by_client) >= self._MAX_REPLAY_CLIENTS
            ):
                self._prune_expired_replays(now)
            if (
                consume_token is not None
                and len(self._last_consume_by_client) >= self._MAX_REPLAY_CLIENTS
            ):
                raise RuntimeError(
                    "Control stats replay cache full; retry after active clients acknowledge"
                )

        def _eligible(entry: _StatsEntry) -> bool:
            return (
                since_iter is None or self._iter_num_or_quarantine(entry, serializer) > since_iter
            )

        if not request.consume:
            peeked = _peek_native_stats(worker)
            if peeked is not None:
                peeked_rows, hb_tail, raw_entries, exact_raw = peeked
                # Filter out quarantined rows BEFORE eviction promotion and tracking so
                # a poisoned head entry never triggers repeated promotion of _last_peeked_stats.
                track_cutoff = len(peeked_rows) - hb_tail if hb_tail > 0 else len(peeked_rows)
                visible_raws: list[object] = []
                visible_pending: list[_StatsEntry] = []
                tracked: list[tuple[object, _StatsEntry]] = []
                for idx, (row, raw_obj) in enumerate(zip(peeked_rows, raw_entries)):
                    if self._is_quarantined_raw(raw_obj, exact_raw=exact_raw):
                        continue
                    entry = _make_stats_entry(row, raw_ref=raw_obj)
                    visible_raws.append(raw_obj)
                    visible_pending.append(entry)
                    if idx < track_cutoff:
                        tracked.append((raw_obj, entry))
                self._promote_evicted_peeked_stats(
                    visible_raws, visible_pending, exact_raw=exact_raw, serializer=serializer
                )
                self._last_peeked_stats = tracked
                self._last_peeked_exact_raw = exact_raw
                history: deque[_StatsEntry] = deque(
                    (*self._stats, *visible_pending), maxlen=self._stats.maxlen
                )
                limit = request.max_count or None
                selected: list[stats_pb2.IterationStats] = []
                for entry in history:
                    if limit is not None and len(selected) >= limit:
                        break
                    if _eligible(entry):
                        selected.append(self._materialize_or_quarantine(entry, serializer))
                return control_pb2.GetIterationStatsResponse(stats=selected)

        if request.consume and request.max_count:
            if since_iter is None:
                should_fetch = (
                    len(self._partial_consume_tail) + len(self._unread_stats) < request.max_count
                )
            else:
                eligible_buffered = 0
                for queue in (self._partial_consume_tail, self._unread_stats):
                    for entry in queue:
                        if self._iter_num_or_quarantine(entry, serializer) > since_iter:
                            eligible_buffered += 1
                            if eligible_buffered >= request.max_count:
                                break
                    if eligible_buffered >= request.max_count:
                        break
                should_fetch = eligible_buffered < request.max_count
        else:
            should_fetch = True

        entries: list[_StatsEntry] = []
        if should_fetch:
            rows, raw_entries, exact_raw = _drain_native_stats(worker)
            # Filter out quarantined rows BEFORE eviction promotion so a poisoned head
            # never breaks _promote_evicted_peeked_stats or leaks back into _stats/_unread_stats.
            visible_raws = []
            if self._quarantined_raws:
                drained_quarantined: list[object] = []
                for row, raw_obj in zip(rows, raw_entries):
                    if self._is_quarantined_raw(raw_obj, exact_raw=exact_raw):
                        drained_quarantined.append(raw_obj)
                    else:
                        visible_raws.append(raw_obj)
                        entries.append(_make_stats_entry(row, raw_ref=raw_obj))
                if drained_quarantined:
                    self._quarantined_raws = deque(
                        (
                            q
                            for q in self._quarantined_raws
                            if not any(
                                (q is d if exact_raw else _strict_value_equal(q, d))
                                for d in drained_quarantined
                            )
                        ),
                        maxlen=self._quarantined_raws.maxlen,
                    )
            else:
                visible_raws = raw_entries
                entries = [
                    _make_stats_entry(row, raw_ref=raw_obj)
                    for row, raw_obj in zip(rows, raw_entries)
                ]
            self._promote_evicted_peeked_stats(
                visible_raws, entries, exact_raw=exact_raw, serializer=serializer
            )
            self._last_peeked_stats = []
            self._last_peeked_exact_raw = True
            self._stats.extend(entries)
            self._unread_stats.extend(entries)
            self._trim_unread_stats(entries)
        if not request.consume:
            limit = request.max_count or None
            selected = []
            for entry in list(self._stats):
                if limit is not None and len(selected) >= limit:
                    break
                if _eligible(entry):
                    selected.append(self._materialize_or_quarantine(entry, serializer))
            return control_pb2.GetIterationStatsResponse(stats=selected)
        out: list[stats_pb2.IterationStats] = []
        limit = request.max_count or None
        tail_consumed = 0
        for entry in self._partial_consume_tail:
            if limit is not None and len(out) >= limit:
                break
            if _eligible(entry):
                out.append(self._materialize_or_quarantine(entry, serializer))
            tail_consumed += 1
        unread_consumed = 0
        pulled_from_unread = False
        for entry in self._unread_stats:
            if limit is not None and len(out) >= limit:
                break
            pulled_from_unread = True
            if _eligible(entry):
                out.append(self._materialize_or_quarantine(entry, serializer))
            unread_consumed += 1
        for _ in range(tail_consumed):
            self._partial_consume_tail.popleft()
        for _ in range(unread_consumed):
            self._unread_stats.popleft()
        if request.max_count and pulled_from_unread and self._unread_stats:
            # Pin only the remaining tail of the unread batch actually being
            # consumed; leave untouched history-staged rows under bounded trim.
            if not self._partial_consume_tail:
                self._partial_consume_tail, self._unread_stats = (
                    self._unread_stats,
                    self._partial_consume_tail,
                )
            else:
                self._partial_consume_tail.extend(self._unread_stats)
                self._unread_stats.clear()
        response = control_pb2.GetIterationStatsResponse(stats=out)
        if request.max_count and not has_since:
            response.remaining_count = len(self._partial_consume_tail)
        if consume_token is not None and out:
            self._last_consume_by_client[client_id] = (consume_token, response, time.monotonic())
            self._last_consume_by_client.move_to_end(client_id)
        else:
            self._last_consume_by_client.pop(client_id, None)
        return response

    def _get_kv_events(self, request: control_pb2.GetKvEventsRequest) -> stats_pb2.KvEventBatch:
        worker = self._worker
        if not request.max_count or len(self._kv_events) < request.max_count:
            raw_events = list(worker.fetch_kv_cache_events())
            dropped = _read_native_kv_dropped_count(worker)
            if dropped is not None and dropped > self._last_kv_dropped_count:
                self._kv_overflow_pending = True
                self._last_kv_dropped_count = dropped
            for raw_event in raw_events:
                ev = kv_event_from_native(
                    _as_dict(raw_event, worker._kv_cache_events_serializer),
                    native_event=raw_event,
                )
                # Native V1 and V2 EventManagers share one monotonic event_id counter
                # across all layer groups on the same attention-DP rank.
                stream_key = ev.dp_rank if ev.HasField("dp_rank") else None
                expected = self._kv_event_next_id.get(stream_key, 0)
                gap = ev.event_id > expected
                self._kv_event_next_id[stream_key] = max(expected, ev.event_id + 1)
                self._kv_events.append((ev, gap))
        count = min(request.max_count or len(self._kv_events), len(self._kv_events))
        popped = [self._kv_events.popleft() for _ in range(count)]
        truncated = any(gap for _, gap in popped) or self._kv_overflow_pending
        if truncated:
            self._kv_overflow_pending = False
        return stats_pb2.KvEventBatch(
            events=[ev for ev, _ in popped],
            truncated=truncated,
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
                with_stack=cmd.with_stack if cmd.HasField("with_stack") else False,
                record_shapes=cmd.record_shapes if cmd.HasField("record_shapes") else True,
                profile_memory=cmd.profile_memory if cmd.HasField("profile_memory") else False,
                profile_prefix=cmd.profile_prefix if cmd.HasField("profile_prefix") else None,
            )
        elif command == "stop_profile":
            worker.stop_profile()
        elif command in ("sleep", "wakeup"):
            from ...llmapi.llm_args import _RUNTIME_MEMORY_TYPES

            cmd = request.sleep if command == "sleep" else request.wakeup
            # BaseWorker.wakeup filters the runtime defaults to currently parked tags.
            tags = list(cmd.tags) or [tag.value for tag in _RUNTIME_MEMORY_TYPES]
            if command == "sleep":
                worker.sleep(tags)
            else:
                worker.wakeup(tags)
        else:
            raise NotImplementedError(f"Admin command {command!r} is unsupported")
        return control_pb2.AdminResponse(message="ok")


def _error(code: int, message: str, **fields: str) -> bytes:
    return _ERROR + common_pb2.ErrorInfo(code=code, message=message, **fields).SerializeToString()


def _is_default_stats_serializer(serializer: Callable[[object], str]) -> bool:
    from ..base_worker import BaseWorker

    default_fn = BaseWorker._stats_serializer
    return serializer is default_fn or getattr(serializer, "__func__", None) is default_fn


def _peek_native_iter(row: object) -> int | None:
    if isinstance(row, dict):
        it = row.get("iter")
        if isinstance(it, int) and not isinstance(it, bool):
            return it
        return None
    if _is_per_rank_dict_entry(row):
        return _peek_native_iter(row[1])
    if isinstance(row, tuple) and row:
        it = getattr(row[0], "iter", None)
        if isinstance(it, int) and not isinstance(it, bool):
            return it
    return None


def _peek_native_iter_and_rank(row: object) -> tuple[int, int] | None:
    if isinstance(row, dict):
        it = row.get("iter")
        if not isinstance(it, int) or isinstance(it, bool):
            return None
        rank = row.get("rank")
        if rank is None:
            rank = row.get("attentionDpRank")
        if rank is None:
            return (it, 0)
        if isinstance(rank, int) and not isinstance(rank, bool):
            return (it, rank)
        return None
    if _is_per_rank_dict_entry(row):
        return _peek_native_iter_and_rank(row[1])
    if isinstance(row, tuple) and row:
        it = getattr(row[0], "iter", None)
        if not isinstance(it, int) or isinstance(it, bool):
            return None
        adp = row[3] if len(row) > 3 else None
        if adp is None:
            return (it, 0)
        if isinstance(adp, int) and not isinstance(adp, bool):
            return (it, adp)
    return None


@dataclass(slots=True, eq=False)
class _StatsEntry:
    native: object | None
    proto: stats_pb2.IterationStats | None = None
    raw_ref: object | None = None

    def materialize(self, serializer: Callable[[object], str]) -> stats_pb2.IterationStats:
        if self.proto is None:
            row = _as_dict(self.native, serializer)
            self.proto = iteration_stats_from_native(row)
            self.native = None
            self.raw_ref = None
        return self.proto

    def iter_num(self, serializer: Callable[[object], str]) -> int:
        if self.proto is not None:
            return self.proto.iter
        it = _peek_native_iter(self.native)
        if it is not None:
            return it
        return self.materialize(serializer).iter

    def iter_and_rank(self, serializer: Callable[[object], str]) -> tuple[int, int]:
        if self.proto is not None:
            return (self.proto.iter, self.proto.rank)
        pair = _peek_native_iter_and_rank(self.native)
        if pair is not None:
            return pair
        proto = self.materialize(serializer)
        return (proto.iter, proto.rank)


def _make_stats_entry(row: object, *, raw_ref: object | None = None) -> _StatsEntry:
    if isinstance(row, dict):
        return _StatsEntry(row.copy(), raw_ref=raw_ref)
    if _is_per_rank_dict_entry(row):
        return _StatsEntry((row[0], row[1].copy()), raw_ref=raw_ref)
    return _StatsEntry(row, raw_ref=raw_ref)


def _as_dict(row: object, serializer: Callable[[object], str]) -> dict:
    if isinstance(row, dict):
        return row
    if isinstance(row, str):
        return json.loads(row)
    if _is_default_stats_serializer(serializer):
        if _is_per_rank_dict_entry(row):
            return row[1]
        if isinstance(row, tuple):
            from ..._torch.pyexecutor.iteration_stats import IterationStatsRecord

            return IterationStatsRecord.from_tuple(row).to_dict()
    return json.loads(serializer(row))
