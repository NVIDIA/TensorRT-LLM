# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct rank-0 ControlService handler bridging C++ ControlDispatchBridge to BaseWorker."""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import functools
import itertools
import json
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from enum import Enum
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Protocol, TypeGuard

from google.protobuf.descriptor import FieldDescriptor
from google.protobuf.message import DecodeError, Message

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.executor.utils import RequestError
from tensorrt_llm.logger import logger

from .blob_service import DirectBlobService
from .disagg_handoff import DisaggHandoffManager, release_worker_kv_handoff

__all__ = [
    "DirectControlHandler",
    "DirectControlHandlerConfig",
    "iteration_stats_from_dict",
    "kv_event_from_dict",
    "mask_unsupported_admin_capabilities",
]

_GRPC_OK = 0
_GRPC_INVALID_ARGUMENT = 3
_GRPC_ALREADY_EXISTS = 6
_GRPC_RESOURCE_EXHAUSTED = 8
_GRPC_FAILED_PRECONDITION = 9
_GRPC_UNIMPLEMENTED = 12
_GRPC_INTERNAL = 13
_GRPC_UNAVAILABLE = 14

_HEALTH_NAME_TO_PROTO: dict[str, int] = {
    "UNSPECIFIED": int(pb.control_pb2.HEALTH_STATE_UNSPECIFIED),
    "STARTING": int(pb.control_pb2.HEALTH_STATE_STARTING),
    "SERVING": int(pb.control_pb2.HEALTH_STATE_SERVING),
    "DEGRADED": int(pb.control_pb2.HEALTH_STATE_DEGRADED),
    "NOT_SERVING": int(pb.control_pb2.HEALTH_STATE_NOT_SERVING),
    "DEAD": int(pb.control_pb2.HEALTH_STATE_DEAD),
}

_METHOD_PREFIX = "/trtllm.engine.v1.ControlService/"
_METHOD_ADMIN = f"{_METHOD_PREFIX}Admin"
_METHOD_HEALTH = f"{_METHOD_PREFIX}Health"
_METHOD_LORA_LOAD = f"{_METHOD_PREFIX}LoraLoad"
_METHOD_LORA_UNLOAD = f"{_METHOD_PREFIX}LoraUnload"
_SLOW_ADMIN_METHODS: frozenset[str] = frozenset(
    {_METHOD_ADMIN, _METHOD_LORA_LOAD, _METHOD_LORA_UNLOAD}
)
_KV_BATCH_HEADER_BYTES = 2
_METADATA_TYPE_KEY = "$trtllm_type"
_RUNTIME_METADATA_GETTERS: dict[int, str] = {
    int(pb.control_pb2.RUNTIME_METADATA_KIND_OPENENGINE_DISCOVERY): "get_openengine_discovery",
    int(pb.control_pb2.RUNTIME_METADATA_KIND_DISAGGREGATED_PARAMS): "get_disaggregated_params",
    int(pb.control_pb2.RUNTIME_METADATA_KIND_STARTUP_METRICS): "get_startup_metrics",
    int(pb.control_pb2.RUNTIME_METADATA_KIND_ENGINE_CONFIG): "get_engine_config",
}
# command -> (Capabilities.admin field, worker method name)
_ADMIN_SPECS: dict[str, tuple[str, str]] = {
    "start_profile": ("profile", "start_profile"),
    "stop_profile": ("profile", "stop_profile"),
    "sleep": ("sleep_wakeup", "sleep"),
    "wakeup": ("sleep_wakeup", "wakeup"),
    "update_weights": ("update_weights", "update_weights"),
    "reset_prefix_cache": ("reset_prefix_cache", "reset_prefix_cache"),
    "truncate_kv": ("truncate_kv", "truncate_kv_cache"),
    "get_memory_status": ("memory_status", "get_memory_status"),
    "get_memory_report": ("memory_report", "get_memory_report"),
}


def mask_unsupported_admin_capabilities(
    worker: object, caps: pb.capabilities_pb2.Capabilities
) -> None:
    """Clear Capabilities.admin flags whose worker methods are unavailable."""
    for cap_attr, method_attr in _ADMIN_SPECS.values():
        if bool(getattr(caps.admin, cap_attr, False)) and not callable(
            getattr(worker, method_attr, None)
        ):
            setattr(caps.admin, cap_attr, False)


def _ok_proto(msg: Message) -> tuple[int, str, bytes]:
    return _GRPC_OK, "", msg.SerializeToString()


def _err(code: int, msg: str) -> tuple[int, str, bytes]:
    return code, msg, b""


def _is_seq(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _call_or_get(obj: object, attr: str, default: object = None) -> object:
    val = getattr(obj, attr, default)
    return val() if callable(val) else val


def _encode_runtime_metadata_value(value: object) -> object:
    if isinstance(value, Enum):
        return {
            _METADATA_TYPE_KEY: "enum",
            "module": type(value).__module__,
            "qualname": type(value).__qualname__,
            "name": value.name,
            "value": _encode_runtime_metadata_value(value.value),
        }
    if isinstance(value, bytes):
        return {_METADATA_TYPE_KEY: "bytes", "value": base64.b64encode(value).decode("ascii")}
    if isinstance(value, Path):
        return {_METADATA_TYPE_KEY: "path", "value": str(value)}
    if isinstance(value, dict):
        if _METADATA_TYPE_KEY in value or any(type(k) is not str for k in value):
            return {
                _METADATA_TYPE_KEY: "mapping",
                "value": [
                    [_encode_runtime_metadata_value(k), _encode_runtime_metadata_value(v)]
                    for k, v in value.items()
                ],
            }
        return {str(k): _encode_runtime_metadata_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return {
            _METADATA_TYPE_KEY: "tuple",
            "value": [_encode_runtime_metadata_value(v) for v in value],
        }
    if isinstance(value, list):
        return [_encode_runtime_metadata_value(v) for v in value]
    return value


_NATIVE_STATS_NAMES: dict[str, dict[str, str]] = {
    "IterationStats": {
        "iter_latency_ms": "iterLatencyMS",
        "new_active_requests_queue_latency_ms": "newActiveRequestsQueueLatencyMS",
        "gpu_mem_usage_bytes": "gpuMemUsage",
        "cpu_mem_usage_bytes": "cpuMemUsage",
        "pinned_mem_usage_bytes": "pinnedMemUsage",
        "kv": "kvCacheStats",
        "cross_kv": "crossKvCacheStats",
        "static_batching": "staticBatchingStats",
        "inflight_batching": "inflightBatchingStats",
        "spec_decoding": "specDecodingStats",
        "host_step_ms": "hostStepTimeMS",
        "prev_device_step_ms": "prevDeviceStepTimeMS",
        "gpu_forward_ms": "gpuForwardTimeMS",
    },
    "IterSpecDecodingStats": {"iter_latency_ms": "iterLatencyMS"},
    "RequestIterationStats": {
        "engine_request_id": "id",
        "avg_decoded_tokens_per_iter": "avgNumDecodedTokensPerIter",
        "dis_serving": "disServingStats",
        "alloc_total_blocks": "allocTotalBlocksPerRequest",
        "alloc_new_blocks": "allocNewBlocksPerRequest",
        "reused_blocks": "reusedBlocksPerRequest",
        "missed_blocks": "missedBlocksPerRequest",
        "kv_cache_hit_rate": "kvCacheHitRatePerRequest",
    },
    "DisServingRequestStats": {
        "kv_transfer_ms": "kvCacheTransferMS",
        "kv_size_bytes": "kvCacheSize",
    },
}
_STATS_ENUM_PREFIX: dict[str, str] = {
    "stage": "REQUEST_STAGE_",
    "scheduler_mode": "SCHEDULER_MODE_",
}
_MEMORY_STATE_MAP: dict[str, int] = {
    "running": int(pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING),
    "parking": int(pb.control_pb2.RUNTIME_MEMORY_STATE_PARKING),
    "parked": int(pb.control_pb2.RUNTIME_MEMORY_STATE_PARKED),
    "waking": int(pb.control_pb2.RUNTIME_MEMORY_STATE_WAKING),
    "failed": int(pb.control_pb2.RUNTIME_MEMORY_STATE_FAILED),
}


class _ControlUnaryCallProto(Protocol):
    call_id: int
    method: str
    request_bytes: bytes
    peer: str


class _KvStreamEventProto(Protocol):
    kind: object
    stream_id: int
    has_from_event_id: bool
    from_event_id: int


class _ControlBridgeProto(Protocol):
    def set_handler_active(self, active: bool) -> None: ...
    @property
    def is_handler_active(self) -> bool: ...
    def wait_for_work(self, timeout_ms: int = ...) -> bool: ...
    def poll_unary_calls(self, max_items: int = ...) -> Sequence[_ControlUnaryCallProto]: ...
    def poll_kv_stream_events(self) -> Sequence[_KvStreamEventProto]: ...
    def complete_unary_call(
        self,
        call_id: int,
        status_code: int,
        message: str = ...,
        response_bytes: bytes = ...,
    ) -> bool: ...
    def push_kv_event_batch(self, stream_id: int, response_bytes: bytes) -> bool: ...
    def finish_kv_stream(
        self, stream_id: int, status_code: int = ..., message: str = ...
    ) -> None: ...


class _ControlNativeServerProto(Protocol):
    def control_bridge(self) -> _ControlBridgeProto: ...
    def broadcast_lora_set_changed_bytes(self, data: bytes) -> int: ...
    def push_iteration_stats_bytes(self, data: bytes) -> int: ...
    @property
    def health_state(self) -> object: ...


@dataclasses.dataclass(frozen=True, slots=True)
class DirectControlHandlerConfig:
    """Tuning parameters for DirectControlHandler."""

    stats_history_max: int = 1000
    max_stats_buffer: int = 1000
    kv_event_replay_max: int = 4096
    max_kv_event_buffer: int = 4096
    admin_queue_maxsize: int = 64
    poll_timeout_ms: int = 10
    kv_push_interval_s: float = 0.02
    max_kv_push_batch_bytes: int = 60 << 20
    inline_memory_report_max_bytes: int = 1 << 20
    admin_shutdown_timeout_s: float = 5.0


def _stats_native_name(msg: Message, field: FieldDescriptor) -> str:
    return _NATIVE_STATS_NAMES.get(msg.DESCRIPTOR.name, {}).get(field.name, field.json_name)


def _encode_stats_dict(msg: Message, row: Mapping[str, object]) -> dict[str, object]:
    extras: dict[str, object] = dict(row)
    for field in msg.DESCRIPTOR.fields:
        key = _stats_native_name(msg, field)
        if (value := row.get(key)) is None:
            continue
        if field.message_type is not None:
            child = getattr(msg, field.name)
            if field.is_repeated:
                if not _is_seq(value):
                    continue
                rem_list = [
                    _encode_stats_dict(child.add(), item)
                    for item in value
                    if isinstance(item, Mapping)
                ]
                if any(rem_list):
                    extras[key] = rem_list
                    continue
            else:
                if not isinstance(value, Mapping):
                    continue
                child.SetInParent()
                if rem_obj := _encode_stats_dict(child, value):
                    extras[key] = rem_obj
                    continue
        else:
            val_to_set: object = value
            if field.enum_type is not None and isinstance(value, str):
                prefix = _STATS_ENUM_PREFIX.get(field.name, "")
                enum_val = field.enum_type.values_by_name.get(prefix + value.upper())
                if enum_val is None:
                    continue
                val_to_set = enum_val.number
            setattr(msg, field.name, val_to_set)
            if not field.has_presence and val_to_set == field.default_value:
                continue
        extras.pop(key, None)
    return extras


def iteration_stats_from_dict(row: Mapping[str, object]) -> pb.stats_pb2.IterationStats:
    """Convert a native iteration-stats mapping into ``trtllm.engine.v1.IterationStats``."""
    msg = pb.stats_pb2.IterationStats()
    extras = _encode_stats_dict(msg, row)
    if isinstance(ts := row.get("timestamp"), str) and ts:
        try:
            try:
                dt = datetime.fromisoformat(ts)
            except ValueError:
                dt = datetime.strptime(ts, "%m-%d-%Y %H:%M:%S.%f")
            msg.wall_time_unix_ms = int(dt.timestamp() * 1000)
        except (ValueError, OverflowError, OSError):
            pass
    if "rank" not in row and isinstance(row.get("attentionDpRank"), int):
        msg.rank = int(row["attentionDpRank"])
    if (kv_iter := extras.pop("kvIterStats", None)) is not None:
        msg.kv_iter_stats_json = json.dumps(kv_iter, separators=(",", ":"), sort_keys=True).encode()
    if extras:
        msg.native_extra_json = json.dumps(extras, separators=(",", ":"), sort_keys=True).encode()
    return msg


def _encode_hash_field(value: object) -> tuple[int | None, bytes | None]:
    if isinstance(value, int) and not isinstance(value, bool):
        return value, None
    if isinstance(value, (bytes, bytearray)):
        return None, bytes(value)
    if isinstance(value, str):
        return None, bytes.fromhex(value)
    raise TypeError(f"Unsupported KV block hash type: {type(value).__name__}")


def _set_block_hash(msg: Message, int_attr: str, bytes_attr: str, value: object) -> None:
    u64, raw = _encode_hash_field(value)
    if raw is not None:
        setattr(msg, bytes_attr, raw)
    elif u64 is not None:
        setattr(msg, int_attr, u64)


def _append_kv_mm_keys(bmsg: pb.stats_pb2.KvStoredBlock, raw_mm_keys: object) -> None:
    if not _is_seq(raw_mm_keys):
        return
    for key in raw_mm_keys:
        if not isinstance(key, Mapping):
            continue
        raw_offset = key.get("start_offset", 0)
        mm_key = bmsg.mm_keys.add(
            start_offset=int(str(raw_offset)) if raw_offset is not None else 0
        )
        if (raw_uuid := key.get("uuid")) is not None:
            mm_key.uuid = str(raw_uuid)
        raw_hash = key.get("hash")
        if isinstance(raw_hash, (bytes, bytearray)):
            mm_key.hash = bytes(raw_hash)
        elif isinstance(raw_hash, str) and raw_hash:
            try:
                cand = bytes.fromhex(raw_hash)
                if cand.hex() == raw_hash.lower():
                    mm_key.hash = cand
                    continue
            except ValueError:
                pass
            if raw_uuid is None:
                mm_key.uuid = raw_hash


def kv_event_from_dict(
    row: Mapping[str, object], *, native_event: object | None = None
) -> pb.stats_pb2.KvEvent:
    """Convert a native KV-event dictionary into ``trtllm.engine.v1.KvEvent``."""
    raw_id = row.get("id", row.get("event_id", 0))
    raw_ws = row.get("window_size", 0)
    ev = pb.stats_pb2.KvEvent(
        event_id=int(raw_id) if isinstance(raw_id, (int, float, str)) else 0,
        window_size=int(raw_ws) if isinstance(raw_ws, (int, float, str)) else 0,
    )
    layer_group = row.get("layer_group_id")
    if layer_group is None:
        layer_group = row.get("layer_group")
    if layer_group is not None:
        ev.layer_group = int(str(layer_group))
    if (dp_val := row.get("attention_dp_rank", row.get("dp_rank"))) is not None:
        ev.dp_rank = int(str(dp_val))
    if isinstance(hash_algo := row.get("hash_algo"), str) and hash_algo:
        ev.hash_algo = hash_algo

    raw_data = row.get("data")
    data: Mapping[str, object] = raw_data if isinstance(raw_data, Mapping) else {}
    ev_type = str(data.get("type", row.get("type", ""))).lower()
    if ev_type == "created":
        ev.kind = pb.stats_pb2.KV_EVENT_KIND_CREATED
        levels = data.get("num_blocks_per_cache_level", ())
        if _is_seq(levels):
            ev.created.num_blocks_per_cache_level.extend(
                int(x) if isinstance(x, (int, float, str)) else int(str(x)) for x in levels
            )
        else:
            ev.created.SetInParent()
    elif ev_type == "stored":
        ev.kind = pb.stats_pb2.KV_EVENT_KIND_STORED
        ev.stored.SetInParent()
        if (parent := data.get("parent_hash")) is not None:
            _set_block_hash(ev.stored, "parent_hash", "parent_hash_bytes", parent)
        native_blocks: list[object] | None = None
        if native_event is not None and not isinstance(native_event, Mapping):
            raw_native_blocks: object = getattr(getattr(native_event, "data", None), "blocks", None)
            if isinstance(raw_native_blocks, Iterable) and not isinstance(
                raw_native_blocks, (str, bytes, Mapping)
            ):
                native_blocks = list(raw_native_blocks)
        if _is_seq(blocks := data.get("blocks", ())):
            for idx, blk in enumerate(blocks):
                if not isinstance(blk, Mapping):
                    continue
                bmsg = ev.stored.blocks.add(
                    cache_level=int(str(blk.get("cache_level", 0))),
                    priority=int(str(blk.get("priority", 0))),
                )
                if (bh := blk.get("block_hash")) is not None:
                    _set_block_hash(bmsg, "block_hash", "block_hash_bytes", bh)
                if blk.get("lora_id") is not None:
                    bmsg.lora_id = int(str(blk["lora_id"]))
                elif native_blocks is not None and idx < len(native_blocks):
                    native_lora_id: object = getattr(native_blocks[idx], "lora_id", None)
                    if isinstance(native_lora_id, int) and not isinstance(native_lora_id, bool):
                        bmsg.lora_id = native_lora_id
                if blk.get("cache_salt") is not None:
                    bmsg.cache_salt = str(blk["cache_salt"])
                if _is_seq(toks := blk.get("tokens", ())):
                    for tok in toks:
                        if isinstance(tok, Mapping):
                            tmsg = bmsg.tokens.add(
                                token_extra_id=int(str(tok.get("token_extra_id", 0)))
                            )
                            _set_block_hash(
                                tmsg, "token_id", "token_id_bytes", tok.get("token_id", 0)
                            )
                _append_kv_mm_keys(bmsg, blk.get("mm_keys"))
    elif ev_type == "removed":
        ev.kind = pb.stats_pb2.KV_EVENT_KIND_REMOVED
        ev.removed.SetInParent()
        if _is_seq(hashes := data.get("block_hashes", ())):
            for h in hashes:
                h_u64, h_bytes = _encode_hash_field(h)
                if h_bytes is not None:
                    ev.removed.block_hash_bytes.append(h_bytes)
                elif h_u64 is not None:
                    ev.removed.block_hashes.append(h_u64)
    elif ev_type == "updated":
        ev.kind = pb.stats_pb2.KV_EVENT_KIND_UPDATED
        ev.updated.SetInParent()
        if (bh := data.get("block_hash")) is not None:
            _set_block_hash(ev.updated, "block_hash", "block_hash_bytes", bh)
        for attr in ("cache_level", "priority"):
            if isinstance(diff := data.get(attr), Mapping):
                sub = getattr(ev.updated, attr)
                sub.old_value = int(str(diff.get("old_value", 0)))
                sub.new_value = int(str(diff.get("new_value", 0)))
    elif ev_type in ("all_cleared", "cleared"):
        ev.kind = pb.stats_pb2.KV_EVENT_KIND_ALL_CLEARED
        ev.all_cleared.SetInParent()
    return ev


def _row_to_dict(row: object, serializer: object) -> dict[str, object]:
    if isinstance(row, dict):
        return row
    if isinstance(row, str):
        parsed: object = json.loads(row)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    if callable(serializer):
        raw_json = serializer(row)
        parsed = json.loads(str(raw_json))
        if isinstance(parsed, dict):
            return parsed
    raise TypeError(f"Cannot convert native stats/event object of type {type(row).__name__}")


def _kv_event_entry_wire_size(ev: pb.stats_pb2.KvEvent) -> int:
    sz = int(ev.ByteSize())
    return 1 + max(1, (sz.bit_length() + 6) // 7) + sz


def _health_state_to_proto_int(raw_state: object) -> int:
    if raw_state is None:
        return int(pb.control_pb2.HEALTH_STATE_UNSPECIFIED)
    if isinstance(raw_state, int) and not isinstance(raw_state, bool):
        return raw_state
    name = getattr(raw_state, "name", None)
    if isinstance(name, str) and name in _HEALTH_NAME_TO_PROTO:
        return _HEALTH_NAME_TO_PROTO[name]
    val = getattr(raw_state, "value", None)
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return int(pb.control_pb2.HEALTH_STATE_UNSPECIFIED)


def _kv_dp_rank_key(ev: pb.stats_pb2.KvEvent) -> int:
    return int(ev.dp_rank) if ev.HasField("dp_rank") else -1


def _stats_row_key(row: pb.stats_pb2.IterationStats) -> tuple[int, int, int, int]:
    rank = int(row.rank) if row.HasField("rank") else -1
    return (int(row.iter), rank, int(row.wall_time_unix_ms), int(row.timestamp_ns))


@dataclasses.dataclass(slots=True)
class _KvSubscriberState:
    cursors: dict[int, int]
    default_floor: int | None = None
    last_ring_seq: int = 0
    overflow_pending: bool = False


@dataclasses.dataclass(slots=True)
class _LoraRecord:
    adapter_id: int
    name: str
    path: str
    fmt: int


class DirectControlHandler:
    """Handles all dynamic ControlService RPCs and SubscribeKvEvents without ZmqControlServer."""

    def __init__(
        self,
        worker: object,
        native_server: _ControlNativeServerProto,
        *,
        kv_stream_event_kind_enum: object,
        capabilities: pb.capabilities_pb2.Capabilities,
        blob_service: DirectBlobService | None = None,
        disagg_manager: DisaggHandoffManager | None = None,
        health_probe_fn: Callable[[], tuple[bool, str]] | None = None,
        cancel_context_fn: Callable[[int, int], None] | None = None,
        config: DirectControlHandlerConfig | None = None,
        max_send_message_bytes: int | None = None,
    ) -> None:
        self._worker = worker
        self._server = native_server
        self._bridge = native_server.control_bridge()
        self._kv_ev_opened = getattr(kv_stream_event_kind_enum, "OPENED")
        self._kv_ev_closed = getattr(kv_stream_event_kind_enum, "CLOSED")
        self._caps = pb.capabilities_pb2.Capabilities()
        self._caps.CopyFrom(capabilities)
        self._blob_service = blob_service
        self._disagg = disagg_manager
        self._health_probe_fn = health_probe_fn
        self._cancel_context_fn = cancel_context_fn
        self._config = config if config is not None else DirectControlHandlerConfig()
        native_cap = (
            max(16, int(max_send_message_bytes) - min(4096, int(max_send_message_bytes) // 16))
            if max_send_message_bytes is not None and max_send_message_bytes > 0
            else (60 << 20)
        )
        self._kv_push_budget_bytes = min(
            max(16, int(self._config.max_kv_push_batch_bytes)), native_cap
        )

        self._lock = threading.Lock()
        stats_buf_max = max(1, int(self._config.max_stats_buffer))
        kv_buf_max = max(1, int(self._config.max_kv_event_buffer))
        self._stats_history: deque[pb.stats_pb2.IterationStats] = deque(
            maxlen=max(1, int(self._config.stats_history_max))
        )
        self._unread_stats: deque[pb.stats_pb2.IterationStats] = deque(maxlen=stats_buf_max)
        self._partial_consume_tail: deque[pb.stats_pb2.IterationStats] = deque(maxlen=stats_buf_max)
        self._last_peeked_keys: list[tuple[int, int, int, int]] = []
        self._last_peeked_protos: list[pb.stats_pb2.IterationStats] = []

        self._kv_pull_queue: deque[tuple[pb.stats_pb2.KvEvent, bool]] = deque(maxlen=kv_buf_max)
        self._kv_replay_ring: deque[tuple[pb.stats_pb2.KvEvent, bool, int]] = deque(
            maxlen=max(1, int(self._config.kv_event_replay_max))
        )
        self._kv_ring_seq: int = 0
        self._kv_evicted_through_id: dict[int, int] = {}
        self._kv_next_event_id: dict[int, int] = {}
        self._kv_pull_overflow_pending = False
        self._kv_subscribers: dict[int, _KvSubscriberState] = {}
        self._loras: dict[int, _LoraRecord] = {}
        self._loading_loras: dict[int, str] = {}

        self._stop = threading.Event()
        self._dispatch_thread: threading.Thread | None = None
        self._admin_queue: Queue[tuple[int, str, bytes] | None] = Queue(
            maxsize=max(1, int(self._config.admin_queue_maxsize))
        )
        self._admin_thread: threading.Thread | None = None
        self._probe_cond = threading.Condition()
        self._probe_waiters: list[int] = []
        self._probe_thread: threading.Thread | None = None
        self._last_kv_push_mono = 0.0

    def update_capabilities(
        self,
        capabilities: pb.capabilities_pb2.Capabilities,
        *,
        apply_native: Callable[[bytes], None] | None = None,
    ) -> bytes:
        """Update cached capabilities, preserving dynamically loaded LoRA entries, and return bytes."""
        with self._lock:
            self._caps = pb.capabilities_pb2.Capabilities()
            self._caps.CopyFrom(capabilities)
            caps_bytes = (
                self._sync_caps_loaded_loras_locked()
                if self._loras
                else self._caps.SerializeToString()
            )
            if apply_native is not None:
                apply_native(caps_bytes)
            return caps_bytes

    def start(self) -> None:
        if self._dispatch_thread is not None and self._dispatch_thread.is_alive():
            return
        self._stop.clear()
        self._bridge.set_handler_active(True)
        self._admin_thread = threading.Thread(
            target=self._run_admin_loop, name="direct-grpc-control-admin", daemon=True
        )
        self._admin_thread.start()
        self._probe_thread = threading.Thread(
            target=self._run_probe_loop, name="direct-grpc-control-probe", daemon=True
        )
        self._probe_thread.start()
        self._dispatch_thread = threading.Thread(
            target=self._run_dispatch_loop, name="direct-grpc-control-dispatch", daemon=True
        )
        self._dispatch_thread.start()

    def _drain_probe_waiters_unavailable(self) -> None:
        with self._probe_cond:
            waiters = list(self._probe_waiters)
            self._probe_waiters.clear()
        for cid in waiters:
            self._bridge.complete_unary_call(cid, _GRPC_UNAVAILABLE, "Control handler stopped", b"")

    def stop(self, timeout_s: float | None = None) -> None:
        eff_timeout = max(
            0.1,
            float(timeout_s if timeout_s is not None else self._config.admin_shutdown_timeout_s),
        )
        self._stop.set()
        self._bridge.set_handler_active(False)
        try:
            self._admin_queue.put_nowait(None)
        except Full:
            pass
        with self._probe_cond:
            self._probe_cond.notify_all()
        for attr in ("_dispatch_thread", "_admin_thread", "_probe_thread"):
            thread = getattr(self, attr)
            if thread is not None:
                thread.join(timeout=eff_timeout)
                setattr(self, attr, None)
        self._drain_probe_waiters_unavailable()
        while True:
            try:
                queued = self._admin_queue.get_nowait()
            except Empty:
                break
            if queued is not None:
                self._bridge.complete_unary_call(
                    queued[0], _GRPC_UNAVAILABLE, "Control handler stopped", b""
                )

    def _run_dispatch_loop(self) -> None:
        poll_ms = max(1, int(self._config.poll_timeout_ms))
        kv_interval = max(0.005, float(self._config.kv_push_interval_s))
        while not self._stop.is_set() and self._bridge.is_handler_active:
            self._bridge.wait_for_work(poll_ms)
            if self._stop.is_set() or not self._bridge.is_handler_active:
                break
            self.poll_once()
            now = time.monotonic()
            if self._kv_subscribers and (now - self._last_kv_push_mono) >= kv_interval:
                self._pump_kv_subscribers()
                self._last_kv_push_mono = now

    def _run_admin_loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._admin_queue.get(timeout=0.05)
            except Empty:
                continue
            if item is None:
                return
            call_id, method, req_bytes = item
            if method == _METHOD_ADMIN:
                result = self._execute_admin_bytes(req_bytes)
            elif method == _METHOD_LORA_LOAD:
                result = self._run_rpc(method, lambda: self._handle_lora_load(req_bytes))
            elif method == _METHOD_LORA_UNLOAD:
                result = self._run_rpc(method, lambda: self._handle_lora_unload(req_bytes))
            else:
                result = _err(_GRPC_UNIMPLEMENTED, f"Unsupported admin method {method!r}")
            self._bridge.complete_unary_call(call_id, *result)

    def _run_probe_loop(self) -> None:
        while True:
            with self._probe_cond:
                while not self._probe_waiters and not self._stop.is_set():
                    self._probe_cond.wait(timeout=0.05)
                if self._stop.is_set():
                    break
            result = self._run_rpc(_METHOD_HEALTH, self._execute_health_probe)
            with self._probe_cond:
                waiters = list(self._probe_waiters)
                self._probe_waiters.clear()
            for cid in waiters:
                self._bridge.complete_unary_call(cid, *result)
        self._drain_probe_waiters_unavailable()

    @staticmethod
    def _validate_health_probe_request(req_bytes: bytes) -> tuple[int, str, bytes] | None:
        req = pb.control_pb2.HealthRequest()
        try:
            req.ParseFromString(req_bytes)
        except DecodeError as exc:
            return _err(_GRPC_INVALID_ARGUMENT, f"Malformed protobuf request: {exc}")
        if not req.probe:
            return _err(_GRPC_INVALID_ARGUMENT, "Deferred health call expected probe=true")
        return None

    def poll_once(self) -> int:
        """Synchronously process pending dynamic unary calls and KV stream events."""
        handled = 0
        for ev in self._bridge.poll_kv_stream_events():
            handled += 1
            self._handle_kv_stream_event(ev)
        for call in self._bridge.poll_unary_calls(64):
            handled += 1
            cid, payload = int(call.call_id), bytes(call.request_bytes)
            if call.method == _METHOD_HEALTH:
                validation_err = self._validate_health_probe_request(payload)
                if validation_err is not None:
                    self._bridge.complete_unary_call(cid, *validation_err)
                else:
                    with self._probe_cond:
                        self._probe_waiters.append(cid)
                        self._probe_cond.notify()
            elif call.method in _SLOW_ADMIN_METHODS:
                try:
                    self._admin_queue.put_nowait((cid, call.method, payload))
                except Full:
                    self._bridge.complete_unary_call(
                        cid, _GRPC_RESOURCE_EXHAUSTED, "Admin command queue full", b""
                    )
            else:
                self._bridge.complete_unary_call(cid, *self._dispatch_unary(call.method, payload))
        return handled

    def _run_rpc(
        self, label: str, fn: Callable[[], tuple[int, str, bytes]]
    ) -> tuple[int, str, bytes]:
        try:
            return fn()
        except DecodeError as exc:
            return _GRPC_INVALID_ARGUMENT, f"Malformed protobuf request: {exc}", b""
        except ValueError as exc:
            return _GRPC_INVALID_ARGUMENT, str(exc), b""
        except RequestError as exc:
            return _GRPC_FAILED_PRECONDITION, str(exc), b""
        except NotImplementedError as exc:
            return _GRPC_UNIMPLEMENTED, str(exc), b""
        except Exception as exc:
            logger.error(f"DirectControlHandler {label} failed: {exc}")
            return _GRPC_INTERNAL, str(exc), b""

    def _dispatch_unary(self, method: str, req_bytes: bytes) -> tuple[int, str, bytes]:
        handlers: dict[str, Callable[[bytes], tuple[int, str, bytes]]] = {
            f"{_METHOD_PREFIX}GetRuntimeMetadata": self._handle_get_runtime_metadata,
            f"{_METHOD_PREFIX}GetIterationStats": self._handle_get_iteration_stats,
            f"{_METHOD_PREFIX}GetKvEvents": self._handle_get_kv_events,
            f"{_METHOD_PREFIX}ReleaseHandoffs": self._handle_release_handoffs,
            f"{_METHOD_PREFIX}GetTransceiverState": self._handle_get_transceiver_state,
            f"{_METHOD_PREFIX}LoraList": self._handle_lora_list,
        }
        handler = handlers.get(method)
        if handler is None:
            return _GRPC_UNIMPLEMENTED, f"Unsupported control method {method!r}", b""
        return self._run_rpc(method, lambda: handler(req_bytes))

    def _execute_health_probe(self) -> tuple[int, str, bytes]:
        h_dead = int(pb.control_pb2.HEALTH_STATE_DEAD)
        h_not_srv = int(pb.control_pb2.HEALTH_STATE_NOT_SERVING)
        h_degraded = int(pb.control_pb2.HEALTH_STATE_DEGRADED)
        h_serving = int(pb.control_pb2.HEALTH_STATE_SERVING)

        t0 = time.monotonic()
        if _health_state_to_proto_int(_call_or_get(self._server, "health_state")) == h_dead:
            ok, probe_msg = False, "server is DEAD"
        elif self._health_probe_fn is not None:
            ok, probe_msg = self._health_probe_fn()
        else:
            ok, probe_msg = False, "health probe callback not configured"
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        server_state = _health_state_to_proto_int(_call_or_get(self._server, "health_state"))
        draining = bool(_call_or_get(self._server, "is_draining", False))
        raw_tx = _call_or_get(self._server, "transceiver_health")
        tx_enabled, tx_ok, tx_msg = (
            (bool(raw_tx[0]), bool(raw_tx[1]), str(raw_tx[2]) if len(raw_tx) >= 3 else "")
            if isinstance(raw_tx, tuple) and len(raw_tx) >= 2
            else (False, True, "")
        )

        if server_state in (h_dead, h_not_srv, int(pb.control_pb2.HEALTH_STATE_STARTING)):
            state = server_state
        elif draining:
            state = h_degraded if server_state == h_degraded else h_not_srv
        elif server_state == h_degraded or not ok or (tx_enabled and not tx_ok):
            state = h_degraded
        else:
            state = h_serving

        check_ok = ok and state in (h_serving, h_degraded)
        resp = pb.control_pb2.HealthResponse(state=state)
        resp.checks.add(name="executor_loop", ok=check_ok, message=probe_msg)
        resp.checks.add(name="adapter", ok=check_ok, message=probe_msg)
        if tx_enabled:
            resp.checks.add(
                name="transceiver", ok=(check_ok and tx_ok), message=tx_msg or probe_msg
            )
        resp.checks.add(name="probe", ok=ok, message=f"{probe_msg or 'ok'} ({elapsed_ms:.2f}ms)")
        # probe=true reads the manager's live O(1) active_handoffs_count(); probe=false reads
        # the periodic mLoadInfo snapshot on the C++ side.
        if draining and self._disagg is not None and self._disagg.enabled:
            resp.active_handoffs = self._disagg.active_handoffs_count()
        return _ok_proto(resp)

    @staticmethod
    def _heartbeat_tail_len(rows: Sequence[object], previous: object) -> int:
        if not _is_seq(previous):
            return 0
        count = len(previous)
        if count and len(rows) >= count and all(k is r for k, r in zip(rows[-count:], previous)):
            return count
        return 0

    def _peek_worker_stats(self) -> tuple[list[object], int] | None:
        engine = getattr(self._worker, "engine", None)
        if engine is not None:
            if callable(
                peek_hb := getattr(engine, "_peek_iteration_stats_with_heartbeat_tail", None)
            ):
                try:
                    raw_tuple = peek_hb()
                    if isinstance(raw_tuple, tuple) and len(raw_tuple) >= 2:
                        return list(raw_tuple[0]), int(raw_tuple[1])
                except Exception:
                    return None
            lock = getattr(engine, "stats_lock", None)
            if lock is not None:
                try:
                    with lock:
                        stats_buf = getattr(engine, "stats", None)
                        if isinstance(stats_buf, (list, deque)) and not getattr(
                            engine, "_pending_rank_observations", None
                        ):
                            rows = list(stats_buf)
                            prev = getattr(engine, "_idle_heartbeat_rows", ())
                            return rows, self._heartbeat_tail_len(rows, prev)
                except Exception:
                    return None
            if callable(peek_latest := getattr(engine, "peek_latest_iteration_stats", None)):
                try:
                    rows = list(peek_latest())
                    with lock if lock is not None else contextlib.nullcontext():
                        prev = list(getattr(engine, "_idle_heartbeat_rows", ()))
                    return rows, self._heartbeat_tail_len(rows, prev)
                except Exception:
                    return None
            if isinstance(stats_buf := getattr(engine, "stats", None), (list, deque)):
                try:
                    return list(stats_buf), 0
                except Exception:
                    return None
        if callable(peek_fn := getattr(self._worker, "peek_stats", None)):
            raw = peek_fn()
            return (list(raw) if raw is not None else []), 0
        return None

    def _drain_worker_stats(self) -> list[object]:
        engine = getattr(self._worker, "engine", None)
        for target, attr in (
            (self._worker, "fetch_stats"),
            (engine, "get_latest_iteration_stats"),
            (engine, "get_iteration_stats"),
        ):
            if callable(fn := getattr(target, attr, None)):
                raw = fn()
                return list(raw) if raw is not None else []
        stats_buf = getattr(engine, "stats", None)
        if isinstance(stats_buf, (list, deque)):
            lock = getattr(engine, "stats_lock", None)
            with lock if lock is not None else contextlib.nullcontext():
                items = list(stats_buf)
                stats_buf.clear()
                return items
        return []

    def _convert_stats_rows(self, raw_rows: Sequence[object]) -> list[pb.stats_pb2.IterationStats]:
        serializer = getattr(self._worker, "_stats_serializer", None)
        return [
            r
            if isinstance(r, pb.stats_pb2.IterationStats)
            else iteration_stats_from_dict(_row_to_dict(r, serializer))
            for r in raw_rows
        ]

    def _promote_evicted_locked(self, cur_keys: list[tuple[int, int, int, int]]) -> None:
        if not self._last_peeked_keys:
            return
        if cur_keys:
            first_key = cur_keys[0]
            for idx, prev_key in enumerate(self._last_peeked_keys):
                if prev_key == first_key:
                    self._stats_history.extend(self._last_peeked_protos[:idx])
                    return
        self._stats_history.extend(self._last_peeked_protos)

    def _handle_get_iteration_stats(self, req_bytes: bytes) -> tuple[int, str, bytes]:
        req = pb.control_pb2.GetIterationStatsRequest()
        req.ParseFromString(req_bytes)
        since_iter = int(req.since_iter) if req.HasField("since_iter") else None
        max_count = int(req.max_count)
        limit = max_count or None

        def _eligible(row: pb.stats_pb2.IterationStats) -> bool:
            return since_iter is None or row.iter > since_iter

        with self._lock:
            if not req.consume and (peeked := self._peek_worker_stats()) is not None:
                peeked_rows, hb_tail = peeked
                pending = self._convert_stats_rows(peeked_rows)
                cur_keys = [_stats_row_key(r) for r in pending]
                self._promote_evicted_locked(cur_keys)
                keep = max(0, len(pending) - hb_tail if hb_tail > 0 else len(pending))
                self._last_peeked_keys, self._last_peeked_protos = cur_keys[:keep], pending[:keep]
                combined = deque(
                    (*self._stats_history, *pending), maxlen=self._stats_history.maxlen
                )
                return _ok_proto(
                    pb.control_pb2.GetIterationStatsResponse(
                        stats=[r for r in combined if _eligible(r)][:limit]
                    )
                )

            avail = (
                sum(
                    1
                    for q in (self._partial_consume_tail, self._unread_stats)
                    for r in q
                    if _eligible(r)
                )
                if (req.consume and max_count > 0)
                else 0
            )
            if not (req.consume and max_count > 0) or avail < max_count:
                drained = self._convert_stats_rows(self._drain_worker_stats())
                self._promote_evicted_locked([_stats_row_key(r) for r in drained])
                self._last_peeked_keys, self._last_peeked_protos = [], []
                self._stats_history.extend(drained)
                self._unread_stats.extend(drained)

            if not req.consume:
                return _ok_proto(
                    pb.control_pb2.GetIterationStatsResponse(
                        stats=[r for r in self._stats_history if _eligible(r)][:limit]
                    )
                )

            out: list[pb.stats_pb2.IterationStats] = []
            pulled_unread = False
            for is_unread, q in (
                (False, self._partial_consume_tail),
                (True, self._unread_stats),
            ):
                while (limit is None or len(out) < limit) and q:
                    pulled_unread = pulled_unread or is_unread
                    if _eligible(row := q.popleft()):
                        out.append(row)
            if max_count > 0 and pulled_unread and self._unread_stats:
                self._partial_consume_tail.extend(self._unread_stats)
                self._unread_stats.clear()
            return _ok_proto(pb.control_pb2.GetIterationStatsResponse(stats=out))

    def _pull_native_kv_events_locked(self) -> None:
        fetcher = getattr(self._worker, "fetch_kv_cache_events", None)
        if not callable(fetcher):
            return
        raw_events = list(fetcher() or ())
        serializer = getattr(self._worker, "_kv_cache_events_serializer", None)
        append_pull = self._caps.kv.events.mode != pb.capabilities_pb2.KV_EVENTS_MODE_PUSH
        for raw_ev in raw_events:
            ev = (
                raw_ev
                if isinstance(raw_ev, pb.stats_pb2.KvEvent)
                else kv_event_from_dict(_row_to_dict(raw_ev, serializer), native_event=raw_ev)
            )
            stream_key = _kv_dp_rank_key(ev)
            entry_wire_size = _kv_event_entry_wire_size(ev)
            if entry_wire_size + _KV_BATCH_HEADER_BYTES > self._kv_push_budget_bytes:
                logger.warning(
                    f"Dropping oversized KV event_id={ev.event_id} "
                    f"(wire_size={entry_wire_size}B > push budget {self._kv_push_budget_bytes}B)"
                )
                self._kv_pull_overflow_pending = True
                for sub in self._kv_subscribers.values():
                    sub.overflow_pending = True
                self._kv_evicted_through_id[stream_key] = max(
                    self._kv_evicted_through_id.get(stream_key, -1), int(ev.event_id)
                )
                continue
            expected = self._kv_next_event_id.get(stream_key, 0)
            gap = ev.event_id > expected
            self._kv_next_event_id[stream_key] = max(expected, int(ev.event_id) + 1)
            if (
                self._kv_replay_ring.maxlen is not None
                and len(self._kv_replay_ring) >= self._kv_replay_ring.maxlen
            ):
                evicted, _, _ = self._kv_replay_ring[0]
                ev_rank = _kv_dp_rank_key(evicted)
                self._kv_evicted_through_id[ev_rank] = max(
                    self._kv_evicted_through_id.get(ev_rank, -1), int(evicted.event_id)
                )
            self._kv_replay_ring.append((ev, gap, entry_wire_size))
            self._kv_ring_seq += 1
            if append_pull:
                if (
                    self._kv_pull_queue.maxlen is not None
                    and len(self._kv_pull_queue) >= self._kv_pull_queue.maxlen
                ):
                    self._kv_pull_overflow_pending = True
                self._kv_pull_queue.append((ev, gap))

    def _pack_kv_batches(
        self,
        items: Sequence[tuple[pb.stats_pb2.KvEvent, int]],
        *,
        truncated: bool,
    ) -> list[bytes]:
        if not items:
            return (
                [pb.stats_pb2.KvEventBatch(truncated=True).SerializeToString()] if truncated else []
            )
        payload_budget = max(1, self._kv_push_budget_bytes - _KV_BATCH_HEADER_BYTES)
        batches: list[bytes] = []
        chunk: list[pb.stats_pb2.KvEvent] = []
        chunk_bytes = 0
        for ev, entry_size in items:
            if chunk and chunk_bytes + entry_size > payload_budget:
                batches.append(
                    pb.stats_pb2.KvEventBatch(
                        events=chunk, truncated=(truncated and not batches)
                    ).SerializeToString()
                )
                chunk, chunk_bytes = [ev], entry_size
            else:
                chunk.append(ev)
                chunk_bytes += entry_size
        if chunk:
            batches.append(
                pb.stats_pb2.KvEventBatch(
                    events=chunk, truncated=(truncated and not batches)
                ).SerializeToString()
            )
        return batches

    def _push_kv_batch(self, sid: int, payload: bytes) -> bool:
        if not self._bridge.push_kv_event_batch(sid, payload):
            with self._lock:
                self._kv_subscribers.pop(sid, None)
            self._bridge.finish_kv_stream(
                sid, _GRPC_INTERNAL, "SubscribeKvEvents subscriber queue overflow"
            )
            return False
        return True

    def _handle_get_kv_events(self, req_bytes: bytes) -> tuple[int, str, bytes]:
        req = pb.control_pb2.GetKvEventsRequest()
        req.ParseFromString(req_bytes)
        with self._lock:
            if self._caps.kv.events.mode not in (
                pb.capabilities_pb2.KV_EVENTS_MODE_PULL,
                pb.capabilities_pb2.KV_EVENTS_MODE_BOTH,
            ):
                return _err(
                    _GRPC_UNIMPLEMENTED,
                    "GetKvEvents requires Capabilities.kv.events.mode PULL or BOTH",
                )
            if not req.max_count or len(self._kv_pull_queue) < req.max_count:
                self._pull_native_kv_events_locked()
            count = min(int(req.max_count) or len(self._kv_pull_queue), len(self._kv_pull_queue))
            popped = [self._kv_pull_queue.popleft() for _ in range(count)]
            truncated = any(gap for _, gap in popped) or self._kv_pull_overflow_pending
            if truncated:
                self._kv_pull_overflow_pending = False
            return _ok_proto(
                pb.stats_pb2.KvEventBatch(events=[ev for ev, _ in popped], truncated=truncated)
            )

    def _handle_kv_stream_event(self, ev: _KvStreamEventProto) -> None:
        sid = int(ev.stream_id)
        if ev.kind == self._kv_ev_closed:
            with self._lock:
                self._kv_subscribers.pop(sid, None)
            return
        if ev.kind != self._kv_ev_opened:
            return
        replay_items: list[tuple[pb.stats_pb2.KvEvent, int]] = []
        replay_truncated = False
        unsupported = False
        with self._lock:
            if self._caps.kv.events.mode not in (
                pb.capabilities_pb2.KV_EVENTS_MODE_PUSH,
                pb.capabilities_pb2.KV_EVENTS_MODE_BOTH,
            ):
                unsupported = True
            else:
                self._pull_native_kv_events_locked()
                from_id = int(ev.from_event_id) if ev.has_from_event_id else None
                if from_id is not None:
                    replay_triples = [
                        (item, gap, wire_sz)
                        for item, gap, wire_sz in self._kv_replay_ring
                        if item.event_id > from_id
                    ]
                    replay_truncated = any(
                        from_id < eid for eid in self._kv_evicted_through_id.values()
                    ) or any(gap for _, gap, _ in replay_triples)
                    replay_items = [(item, wire_sz) for item, _, wire_sz in replay_triples]
                    cursors: dict[int, int] = {}
                    for item, _ in replay_items:
                        rk = _kv_dp_rank_key(item)
                        cursors[rk] = max(cursors.get(rk, from_id), int(item.event_id))
                    self._kv_subscribers[sid] = _KvSubscriberState(
                        cursors,
                        default_floor=from_id,
                        last_ring_seq=self._kv_ring_seq,
                    )
                else:
                    live_cursors = {
                        rk: nid - 1 for rk, nid in self._kv_next_event_id.items() if nid > 0
                    }
                    self._kv_subscribers[sid] = _KvSubscriberState(
                        live_cursors,
                        default_floor=None,
                        last_ring_seq=self._kv_ring_seq,
                    )
        if unsupported:
            self._bridge.finish_kv_stream(
                sid,
                _GRPC_UNIMPLEMENTED,
                "SubscribeKvEvents requires Capabilities.kv.events.mode PUSH or BOTH",
            )
            return
        if replay_items or replay_truncated:
            for payload in self._pack_kv_batches(replay_items, truncated=replay_truncated):
                if not self._push_kv_batch(sid, payload):
                    break

    def _pump_kv_subscribers(self) -> None:
        pending_work: list[tuple[int, list[tuple[pb.stats_pb2.KvEvent, int]], bool]] = []
        with self._lock:
            if not self._kv_subscribers:
                return
            self._pull_native_kv_events_locked()
            ring_seq = self._kv_ring_seq
            ring = self._kv_replay_ring
            ring_start_seq = ring_seq - len(ring)
            for sid, sub in list(self._kv_subscribers.items()):
                if sub.last_ring_seq >= ring_seq and not sub.overflow_pending:
                    continue
                sub_truncated = sub.overflow_pending
                sub.overflow_pending = False
                if sub.last_ring_seq < ring_start_seq:
                    sub_truncated = True
                    start_idx = 0
                else:
                    start_idx = sub.last_ring_seq - ring_start_seq
                to_send: list[tuple[pb.stats_pb2.KvEvent, int]] = []
                for ev, gap, wire_sz in itertools.islice(ring, start_idx, None):
                    rk = _kv_dp_rank_key(ev)
                    last_id = sub.cursors.get(rk, sub.default_floor)
                    if last_id is None or int(ev.event_id) > last_id:
                        to_send.append((ev, wire_sz))
                        sub.cursors[rk] = int(ev.event_id)
                        if gap:
                            sub_truncated = True
                sub.last_ring_seq = ring_seq
                if to_send or sub_truncated:
                    pending_work.append((sid, to_send, sub_truncated))
        for sid, to_send, sub_truncated in pending_work:
            for payload in self._pack_kv_batches(to_send, truncated=sub_truncated):
                if not self._push_kv_batch(sid, payload):
                    break

    def _handle_release_handoffs(self, req_bytes: bytes) -> tuple[int, str, bytes]:
        if self._disagg is None or not self._disagg.enabled:
            return _err(_GRPC_UNIMPLEMENTED, "Disaggregated handoffs are not enabled on this host")
        with self._lock:
            supports_release = bool(self._caps.disagg.supports_release)
        if not supports_release:
            return _err(_GRPC_UNIMPLEMENTED, "ReleaseHandoffs is not supported by this host")
        req = pb.control_pb2.ReleaseHandoffsRequest()
        req.ParseFromString(req_bytes)
        status, msg, resp = self._disagg.release_handoffs(
            req,
            cancel_fn=self._cancel_context_fn,
            release_kv_fn=functools.partial(release_worker_kv_handoff, self._worker),
        )
        return status, msg, resp.SerializeToString() if status == _GRPC_OK else b""

    def _handle_get_runtime_metadata(self, req_bytes: bytes) -> tuple[int, str, bytes]:
        req = pb.control_pb2.GetRuntimeMetadataRequest()
        req.ParseFromString(req_bytes)
        if (getter_name := _RUNTIME_METADATA_GETTERS.get(int(req.kind))) is None:
            return _err(_GRPC_INVALID_ARGUMENT, f"Unknown runtime metadata kind {int(req.kind)}")
        getter = getattr(self._worker, getter_name, None)
        row = getter() if callable(getter) else None
        resp = pb.control_pb2.GetRuntimeMetadataResponse()
        if isinstance(row, dict):
            resp.json = json.dumps(_encode_runtime_metadata_value(row), ensure_ascii=False).encode()
        return _ok_proto(resp)

    def _handle_get_transceiver_state(self, req_bytes: bytes) -> tuple[int, str, bytes]:
        req = pb.control_pb2.GetTransceiverStateRequest()
        req.ParseFromString(req_bytes)
        getter = getattr(self._worker, "get_data_transceiver_state", None)
        if not callable(getter):
            tx = getattr(getattr(self._worker, "engine", None), "kv_cache_transceiver", None)
            getter = getattr(tx, "get_transceiver_state", None)
        if not callable(getter):
            return _err(_GRPC_UNIMPLEMENTED, "Data transceiver state is not available on this host")
        raw = getter()
        state_bytes = bytes(raw) if isinstance(raw, (bytes, bytearray)) else b""
        return _ok_proto(pb.control_pb2.GetTransceiverStateResponse(state=state_bytes))

    @staticmethod
    def _lora_to_proto(rec: _LoraRecord) -> pb.common_pb2.LoraAdapterInfo:
        return pb.common_pb2.LoraAdapterInfo(
            adapter_id=rec.adapter_id, name=rec.name, path=rec.path, format=rec.fmt
        )

    def _sync_caps_loaded_loras_locked(self) -> bytes:
        del self._caps.lora.loaded[:]
        for aid in sorted(self._loras):
            self._caps.lora.loaded.append(self._lora_to_proto(self._loras[aid]))
        return self._caps.SerializeToString()

    def _apply_caps_to_native_locked(self, caps_bytes: bytes) -> None:
        if callable(updater := getattr(self._server, "update_capabilities_bytes", None)):
            updater(caps_bytes)

    def _handle_lora_load(self, req_bytes: bytes) -> tuple[int, str, bytes]:
        req = pb.control_pb2.LoraLoadRequest()
        req.ParseFromString(req_bytes)
        if not req.HasField("adapter"):
            return _err(_GRPC_INVALID_ARGUMENT, "LoraLoadRequest missing adapter")
        info = req.adapter
        adapter_id = int(info.adapter_id)
        name = str(info.name).strip()
        path = str(info.path).strip() if info.HasField("path") else ""
        fmt = int(info.format) or int(pb.common_pb2.LORA_FORMAT_HF)
        if adapter_id == 0 or not name or not path or "\x00" in path:
            return _err(_GRPC_INVALID_ARGUMENT, "LoraLoad needs non-zero adapter_id, name, path")
        norm_path = os.path.realpath(path)
        loader: object = getattr(self._worker, "load_lora_adapter", None)
        unloader: object = getattr(self._worker, "unload_lora_adapter", None)

        with self._lock:
            if not self._caps.lora.preload:
                return _err(_GRPC_UNIMPLEMENTED, "LoRA preload is not enabled in Capabilities.lora")
            if self._caps.lora.formats and fmt not in self._caps.lora.formats:
                return _err(_GRPC_INVALID_ARGUMENT, f"LoRA format {fmt} not in Capabilities.lora")
            if (existing := self._loras.get(adapter_id)) is not None:
                if os.path.realpath(existing.path) != norm_path:
                    return _err(_GRPC_ALREADY_EXISTS, f"LoRA adapter_id={adapter_id} path conflict")
                return _ok_proto(
                    pb.control_pb2.LoraLoadResponse(adapter=self._lora_to_proto(existing))
                )
            if (inflight_path := self._loading_loras.get(adapter_id)) is not None:
                if inflight_path != norm_path:
                    return _err(
                        _GRPC_ALREADY_EXISTS, f"LoRA adapter_id={adapter_id} loading other path"
                    )
                return _err(
                    _GRPC_FAILED_PRECONDITION, f"LoRA adapter_id={adapter_id} load in progress"
                )
            max_loras = int(self._caps.lora.max_loras)
            if max_loras > 0 and (len(self._loras) + len(self._loading_loras)) >= max_loras:
                return _err(
                    _GRPC_RESOURCE_EXHAUSTED, f"Max resident LoRA adapters ({max_loras}) reached"
                )
            if not callable(loader) or not callable(unloader):
                return _err(
                    _GRPC_UNIMPLEMENTED,
                    "Worker does not implement load_lora_adapter and unload_lora_adapter",
                )
            self._loading_loras[adapter_id] = norm_path

        try:
            loader(adapter_id=adapter_id, name=name, path=norm_path, format=fmt)
        except BaseException:
            with self._lock:
                self._loading_loras.pop(adapter_id, None)
            raise

        with self._lock:
            self._loading_loras.pop(adapter_id, None)
            rec = _LoraRecord(adapter_id=adapter_id, name=name, path=norm_path, fmt=fmt)
            self._loras[adapter_id] = rec
            proto_info = self._lora_to_proto(rec)
            caps_bytes = self._sync_caps_loaded_loras_locked()
            self._apply_caps_to_native_locked(caps_bytes)
            broadcast_bytes = pb.common_pb2.LoraSetChanged(added=[proto_info]).SerializeToString()

        self._server.broadcast_lora_set_changed_bytes(broadcast_bytes)
        return _ok_proto(pb.control_pb2.LoraLoadResponse(adapter=proto_info))

    def _handle_lora_unload(self, req_bytes: bytes) -> tuple[int, str, bytes]:
        req = pb.control_pb2.LoraUnloadRequest()
        req.ParseFromString(req_bytes)
        adapter_id = int(req.adapter_id)
        if adapter_id == 0:
            return _err(_GRPC_INVALID_ARGUMENT, "LoraUnload requires non-zero adapter_id")
        unloader = getattr(self._worker, "unload_lora_adapter", None)
        with self._lock:
            if not self._caps.lora.preload:
                return _err(_GRPC_UNIMPLEMENTED, "LoRA preload is not enabled in Capabilities.lora")
            if not callable(unloader):
                return _err(_GRPC_UNIMPLEMENTED, "Worker does not implement unload_lora_adapter")
            was_loaded = adapter_id in self._loras

        if was_loaded:
            unloader(adapter_id=adapter_id)
            bcast_bytes: bytes | None = None
            with self._lock:
                if self._loras.pop(adapter_id, None) is not None:
                    caps_bytes = self._sync_caps_loaded_loras_locked()
                    self._apply_caps_to_native_locked(caps_bytes)
                    bcast_bytes = pb.common_pb2.LoraSetChanged(
                        removed=[adapter_id]
                    ).SerializeToString()
            if bcast_bytes is not None:
                self._server.broadcast_lora_set_changed_bytes(bcast_bytes)
        return _ok_proto(pb.control_pb2.LoraUnloadResponse())

    def _handle_lora_list(self, req_bytes: bytes) -> tuple[int, str, bytes]:
        req = pb.control_pb2.LoraListRequest()
        req.ParseFromString(req_bytes)
        with self._lock:
            if not self._caps.lora.preload:
                return _err(_GRPC_UNIMPLEMENTED, "LoRA preload is not enabled in Capabilities.lora")
            adapters = [self._lora_to_proto(self._loras[aid]) for aid in sorted(self._loras)]
        return _ok_proto(pb.control_pb2.LoraListResponse(adapters=adapters))

    def _resolve_admin_fn(self, attr: str) -> Callable[..., object]:
        fn: object = getattr(self._worker, attr, None)
        if not callable(fn):
            raise NotImplementedError(f"Worker does not implement {attr}")
        return fn

    def _execute_admin_bytes(self, req_bytes: bytes) -> tuple[int, str, bytes]:
        def _handle() -> tuple[int, str, bytes]:
            req = pb.control_pb2.AdminRequest()
            req.ParseFromString(req_bytes)
            if not (command := req.WhichOneof("command")):
                return _err(_GRPC_INVALID_ARGUMENT, "AdminRequest missing command")
            if (spec := _ADMIN_SPECS.get(command)) is None:
                return _err(_GRPC_UNIMPLEMENTED, f"Admin command {command!r} is unsupported")
            cap_attr, method_attr = spec
            with self._lock:
                if not bool(getattr(self._caps.admin, cap_attr, False)):
                    return _err(
                        _GRPC_UNIMPLEMENTED,
                        f"Admin command {command!r} not enabled in Capabilities.admin.{cap_attr}",
                    )
            fn = self._resolve_admin_fn(method_attr)
            return _ok_proto(self._dispatch_admin_command(command, req, fn))

        return self._run_rpc("Admin", _handle)

    def _dispatch_admin_command(
        self, command: str, req: pb.control_pb2.AdminRequest, fn: Callable[..., object]
    ) -> pb.control_pb2.AdminResponse:
        if command == "start_profile":
            c = req.start_profile
            fn(
                output_dir=c.output_dir if c.HasField("output_dir") else None,
                num_steps=int(c.num_steps) if c.HasField("num_steps") else None,
                start_step=int(c.start_step),
                activities=list(c.activities) or None,
                with_stack=bool(c.with_stack) if c.HasField("with_stack") else False,
                record_shapes=bool(c.record_shapes) if c.HasField("record_shapes") else True,
                profile_memory=bool(c.profile_memory) if c.HasField("profile_memory") else False,
                profile_prefix=c.profile_prefix if c.HasField("profile_prefix") else None,
            )
        elif command in ("stop_profile", "reset_prefix_cache"):
            fn()
        elif command in ("sleep", "wakeup"):
            tags = list((req.sleep if command == "sleep" else req.wakeup).tags)
            if not tags:
                from tensorrt_llm.llmapi.llm_args import _RUNTIME_MEMORY_TYPES

                tags = [tag.value for tag in _RUNTIME_MEMORY_TYPES]
            fn(tags)
        elif command == "update_weights":
            c = req.update_weights
            fn(None if (c.finalize and not c.weights) else dict(c.weights))
        elif command == "truncate_kv":
            fn(
                [
                    (list(e.prefix_tokens), int(e.num_tokens_to_keep))
                    for e in req.truncate_kv.entries
                ]
            )
        elif command == "get_memory_status":
            raw_status = fn()
            status_map = raw_status if isinstance(raw_status, Mapping) else {}
            raw_tags = status_map.get("parked_tags", ())
            info = pb.control_pb2.RuntimeMemoryStatusInfo(
                state=_MEMORY_STATE_MAP.get(
                    str(status_map.get("state", "")).lower(),
                    int(pb.control_pb2.RUNTIME_MEMORY_STATE_UNSPECIFIED),
                ),
                parked_tags=sorted(str(t) for t in raw_tags) if _is_seq(raw_tags) else [],
            )
            return pb.control_pb2.AdminResponse(message="ok", memory_status=info)
        elif command == "get_memory_report":
            raw_reports = fn()
            reports_json = (
                [
                    item
                    if isinstance(item, str)
                    else json.dumps(item, separators=(",", ":"), sort_keys=True)
                    for item in raw_reports
                ]
                if _is_seq(raw_reports)
                else []
            )
            total_bytes = sum(len(s.encode("utf-8")) for s in reports_json)
            if total_bytes <= self._config.inline_memory_report_max_bytes:
                return pb.control_pb2.AdminResponse(
                    message="ok",
                    memory_report=pb.control_pb2.MemoryReportInfo(reports_json=reports_json),
                )
            if self._blob_service is None:
                raise ValueError(
                    f"Memory report ({total_bytes}B) exceeds inline limit "
                    f"({self._config.inline_memory_report_max_bytes}) and BlobService is disabled"
                )
            combined = ("[" + ",".join(reports_json) + "]").encode("utf-8")
            loc, eph_sid, eph_ttl_ms = self._blob_service.put_ephemeral_admin_blob(combined)
            return pb.control_pb2.AdminResponse(
                message="ok",
                memory_report=pb.control_pb2.MemoryReportInfo(
                    blob=loc, blob_session_id=eph_sid, blob_ttl_ms=eph_ttl_ms
                ),
            )
        else:
            raise NotImplementedError(f"Admin command {command!r} is unsupported")
        return pb.control_pb2.AdminResponse(message="ok")
