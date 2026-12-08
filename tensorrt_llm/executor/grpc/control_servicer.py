# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ControlService gRPC servicer (all 13 RPCs: CTL-01..CTL-10, CTL-14) and LoRA registry."""

from __future__ import annotations

import asyncio
import datetime
import hmac
import inspect
import json
import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from typing import NamedTuple, SupportsFloat, SupportsIndex, SupportsInt

import grpc
import grpc.aio
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec

from .blob_store import BlobQuotaExceededError
from .capabilities import (
    _normalize_optional_dir,
    _resolve_lora_path,
    _sleep_config_enabled,
    _validate_contained_directory,
)
from .health import EngineHealthServicer
from .session_servicer import SessionServiceServicer, _parse_release_handoff_status

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_SECONDS = 30.0
_HEALTH_CHECK_TIMEOUT_SECONDS = 5.0
_STARTUP_METRICS_TIMEOUT_SECONDS = 2.0
_KV_POLL_TIMEOUT_SECONDS = 5.0
_DEFAULT_ITER_STATS_BUFFER = 1000
_DEFAULT_KV_EVENTS_BUFFER = 4096
_MAX_KV_EVENT_BATCH_BYTES = 1 * 1024 * 1024
_OUTBOUND_MESSAGE_HEADROOM_BYTES = 64 * 1024
_KV_EVENT_BATCH_BASE_OVERHEAD_BYTES = 16
# Inline threshold for Admin.GetMemoryReport before falling back to BlobStore (4 MiB).
_MAX_INLINE_MEMORY_REPORT_BYTES = 4 * 1024 * 1024


class _KvRingEntry(NamedTuple):
    """One entry in the KV event ring paired with a server-assigned monotonic sequence."""

    ring_seq: int
    event: ProtoMessage
    wire_bytes: int = 0


_KV_ITER_STATS_KEYS: tuple[str, ...] = (
    "kvCacheIterationStats",
    "kvCacheIterationStatsByPoolGroup",
    "kvCacheIterationStatsByColdPoolGroup",
    "kvCacheIterationStatsByLifecycle",
    "kvCacheStorageStats",
    "kvCacheLevelTiers",
    "kvCacheNumConversations",
    "iterSuspendedRequests",
    "iterResumedRequests",
    "iterDiskPrefetchBlocks",
    "iterCachedTokensByLevel",
    "iterConnectorCachedTokens",
    "iterAlignmentForfeitedConnectorTokens",
    "iterAlignmentForfeitedRecomputedTokens",
)

_DEFAULT_RUNTIME_SLEEP_TAGS: tuple[str, ...] = (
    "sampler",
    "drafter",
    "guided_decoder",
    "spec_resource_manager",
    "model_extra",
    "executor_extra",
    "kv_cache",
    "model",
    "draft_model",
    "model_weights",
    "draft_model_weights",
)

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

_ADMIN_COMMAND_TO_CAP_FIELD: dict[str, str] = {
    "start_profile": "profile",
    "stop_profile": "profile",
    "sleep": "sleep_wakeup",
    "wakeup": "sleep_wakeup",
    "update_weights": "update_weights",
    "reset_prefix_cache": "reset_prefix_cache",
    "truncate_kv": "truncate_kv",
    "get_memory_status": "memory_status",
    "get_memory_report": "memory_report",
}

_MEMORY_STATE_STR_TO_ENUM: dict[str, int] = {
    "running": pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING,
    "parking": pb.control_pb2.RUNTIME_MEMORY_STATE_PARKING,
    "parked": pb.control_pb2.RUNTIME_MEMORY_STATE_PARKED,
    "waking": pb.control_pb2.RUNTIME_MEMORY_STATE_WAKING,
    "failed": pb.control_pb2.RUNTIME_MEMORY_STATE_FAILED,
}

_REQUEST_STAGE_STR_TO_ENUM: dict[str, int] = {
    "queued": pb.stats_pb2.REQUEST_STAGE_QUEUED,
    "encoder_in_progress": pb.stats_pb2.REQUEST_STAGE_ENCODER_IN_PROGRESS,
    "context_in_progress": pb.stats_pb2.REQUEST_STAGE_CONTEXT_IN_PROGRESS,
    "generation_in_progress": pb.stats_pb2.REQUEST_STAGE_GENERATION_IN_PROGRESS,
    "generation_complete": pb.stats_pb2.REQUEST_STAGE_GENERATION_COMPLETE,
}


class LoraConflictError(ValueError):
    """Raised when registering an adapter_id with a conflicting path."""


class LoraRegistry:
    """Thread-safe LoRA registry backing CTL-10 (LoraLoad/LoraUnload/LoraList) and REQ-55."""

    def __init__(
        self,
        *,
        max_loras: int = 0,
        validate_path_exists: bool = False,
        allowed_lora_dir: str | None = None,
    ) -> None:
        self._max_loras = int(max_loras)
        self._validate_path_exists = validate_path_exists
        self._allowed_lora_dir = _normalize_optional_dir(allowed_lora_dir)
        self._lock = threading.RLock()
        self._loaded: dict[int, ProtoMessage] = {}  # adapter_id -> LoraAdapterInfo
        # Remembers the first path bound to an adapter_id (engine keeps weights under that id).
        self._bound_path: dict[int, str] = {}

    @property
    def allowed_lora_dir(self) -> str | None:
        return self._allowed_lora_dir

    def has_adapter(self, adapter_id: int) -> bool:
        with self._lock:
            return adapter_id in self._loaded

    def get_adapter(self, adapter_id: int) -> ProtoMessage | None:
        with self._lock:
            return self._loaded.get(adapter_id)

    def list_adapters(self) -> list[ProtoMessage]:
        with self._lock:
            return [self._loaded[k] for k in sorted(self._loaded)]

    def check_path_conflict(self, adapter_id: int, path: str) -> str | None:
        resolved_path, dir_err = _resolve_lora_path(
            path,
            self._allowed_lora_dir,
            field_label="adapter.path",
        )
        compare_path = resolved_path if (dir_err is None and resolved_path is not None) else path
        with self._lock:
            prev = self._bound_path.get(adapter_id)
            if prev is not None and prev != compare_path:
                return f"LoRA adapter_id={adapter_id} already bound to path {prev!r}, cannot bind to {compare_path!r}"
            return None

    def load(
        self,
        adapter_id: int,
        name: str,
        path: str,
        fmt: int = pb.common_pb2.LORA_FORMAT_HF,
    ) -> tuple[ProtoMessage, bool]:
        """Load/register an adapter. Returns ``(LoraAdapterInfo, newly_added)``.

        Raises ``LoraConflictError`` when ``adapter_id`` was bound to a different path.
        """
        resolved_path, dir_err = _resolve_lora_path(
            path,
            self._allowed_lora_dir,
            field_label="adapter.path",
        )
        if dir_err is not None or resolved_path is None:
            raise ValueError(dir_err or "invalid adapter.path")
        path = resolved_path
        if fmt == pb.common_pb2.LORA_FORMAT_UNSPECIFIED:
            fmt = pb.common_pb2.LORA_FORMAT_HF
        if self._validate_path_exists and not os.path.exists(path):
            raise FileNotFoundError(f"LoRA path {path!r} does not exist")

        with self._lock:
            bound = self._bound_path.get(adapter_id)
            if bound is not None and bound != path:
                raise LoraConflictError(
                    f"LoRA adapter_id={adapter_id} is bound to path {bound!r}, conflicts with {path!r}"
                )
            existing = self._loaded.get(adapter_id)
            if existing is not None:
                return existing, False
            info = pb.common_pb2.LoraAdapterInfo(
                adapter_id=adapter_id,
                name=name or f"lora-{adapter_id}",
                path=path,
                format=fmt,
            )
            self._bound_path[adapter_id] = path
            self._loaded[adapter_id] = info
            return info, True

    def register_on_demand(
        self,
        adapter_id: int,
        name: str,
        path: str,
        fmt: int = pb.common_pb2.LORA_FORMAT_HF,
    ) -> tuple[ProtoMessage, bool]:
        """Register a path-loaded adapter on first request use (REQ-55)."""
        return self.load(adapter_id, name, path, fmt)

    def unload(self, adapter_id: int) -> bool:
        """Idempotently remove ``adapter_id`` from active set; keeps path binding."""
        with self._lock:
            return self._loaded.pop(adapter_id, None) is not None


async def _maybe_call(fn: Callable[..., object], *args: object, **kwargs: object) -> object:
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    res = await asyncio.to_thread(fn, *args, **kwargs)
    if inspect.isawaitable(res):
        return await res
    return res


def _first_present(mapping: Mapping[str, object], *keys: str) -> object | None:
    """Return the first non-None value for ``keys`` in ``mapping``."""
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return val
    return None


_INT_LIKE_TYPES = (int, float, str, SupportsInt, SupportsIndex)
_FLOAT_LIKE_TYPES = (int, float, str, SupportsFloat, SupportsIndex)


def _get_int(mapping: Mapping[str, object], *keys: str, default: int = 0) -> int:
    val = _first_present(mapping, *keys)
    if val is None or isinstance(val, bool):
        return int(val) if isinstance(val, bool) else default
    if isinstance(val, _INT_LIKE_TYPES):
        return int(val)
    return default


def _get_float(mapping: Mapping[str, object], *keys: str, default: float = 0.0) -> float:
    val = _first_present(mapping, *keys)
    if val is None:
        return default
    if isinstance(val, _FLOAT_LIKE_TYPES):
        return float(val)
    return default


def _parse_timestamp_to_unix_ms(raw_ts: object) -> int:
    """Parse a native IterationStats timestamp string into unix milliseconds (0 if unparsable)."""
    if not isinstance(raw_ts, str):
        return 0
    ts_str = raw_ts.strip()
    if not ts_str:
        return 0
    for fmt in ("%m-%d-%Y %H:%M:%S.%f", "%m-%d-%Y %H:%M:%S"):
        try:
            return int(datetime.datetime.strptime(ts_str, fmt).timestamp() * 1000)
        except ValueError:
            continue
    try:
        iso_str = ts_str[:-1] + "+00:00" if ts_str.endswith("Z") else ts_str
        return int(datetime.datetime.fromisoformat(iso_str).timestamp() * 1000)
    except ValueError:
        return 0


def _flatten_startup_metrics(
    raw_metrics: Mapping[object, object],
    out: dict[str, float],
    *,
    prefix: str = "",
) -> None:
    """Recursively flatten nested startup_metrics dicts into millisecond float entries."""
    for raw_key, raw_val in raw_metrics.items():
        key = str(raw_key)
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(raw_val, Mapping):
            _flatten_startup_metrics(raw_val, out, prefix=full_key)
            continue
        if isinstance(raw_val, bool):
            continue
        if not isinstance(raw_val, (int, float)):
            continue
        val = float(raw_val)
        if not math.isfinite(val):
            continue
        if full_key.endswith("_seconds"):
            out[full_key[:-8] + "_ms"] = val * 1000.0
        else:
            out[full_key] = val


def _build_kv_cache_stats(kv_raw: Mapping[str, object]) -> ProtoMessage:
    return pb.stats_pb2.KvCacheStats(
        max_num_blocks=_get_int(kv_raw, "maxNumBlocks", "max_num_blocks"),
        free_num_blocks=_get_int(kv_raw, "freeNumBlocks", "free_num_blocks"),
        used_num_blocks=_get_int(kv_raw, "usedNumBlocks", "used_num_blocks"),
        tokens_per_block=_get_int(kv_raw, "tokensPerBlock", "tokens_per_block"),
        alloc_total_blocks=_get_int(kv_raw, "allocTotalBlocks", "alloc_total_blocks"),
        alloc_new_blocks=_get_int(kv_raw, "allocNewBlocks", "alloc_new_blocks"),
        reused_blocks=_get_int(kv_raw, "reusedBlocks", "reused_blocks"),
        missed_blocks=_get_int(kv_raw, "missedBlocks", "missed_blocks"),
        cache_hit_rate=_get_float(kv_raw, "cacheHitRate", "cache_hit_rate"),
    )


def _convert_iteration_stat(raw: object) -> ProtoMessage:
    """Convert either a native dict/object or an already-built ``stats_pb2.IterationStats``."""
    if isinstance(raw, pb.stats_pb2.IterationStats):
        return raw
    if isinstance(raw, str):
        raw = json.loads(raw)
    elif not isinstance(raw, dict):
        to_dict = getattr(raw, "to_dict", None)
        to_json_str = getattr(raw, "to_json_str", None)
        if callable(to_dict):
            raw = to_dict()
        elif callable(to_json_str):
            serialized = to_json_str()
            if isinstance(serialized, dict):
                raw = serialized
            elif isinstance(serialized, (str, bytes, bytearray)):
                raw = json.loads(serialized)
            else:
                raw = json.loads(str(serialized))
    if not isinstance(raw, dict):
        return pb.stats_pb2.IterationStats(iter=int(getattr(raw, "iter", 0) or 0))

    raw_ts_ns = raw.get("timestamp_ns")
    # 0 means the producer did not report a monotonic timestamp; do not synthesize
    # conversion time (which collapses distinct iterations drained in the same batch).
    timestamp_ns = int(raw_ts_ns) if raw_ts_ns is not None else 0

    raw_wall_ms = raw.get("wall_time_unix_ms")
    if raw_wall_ms is not None:
        wall_time_unix_ms = int(raw_wall_ms)
    else:
        wall_time_unix_ms = _parse_timestamp_to_unix_ms(raw.get("timestamp"))

    msg = pb.stats_pb2.IterationStats(
        iter=_get_int(raw, "iter"),
        timestamp_ns=timestamp_ns,
        wall_time_unix_ms=wall_time_unix_ms,
        iter_latency_ms=_get_float(raw, "iterLatencyMS", "iter_latency_ms"),
        new_active_requests_queue_latency_ms=_get_float(
            raw,
            "newActiveRequestsQueueLatencyMS",
            "new_active_requests_queue_latency_ms",
        ),
        num_new_active_requests=_get_int(raw, "numNewActiveRequests", "num_new_active_requests"),
        num_active_requests=_get_int(raw, "numActiveRequests", "num_active_requests"),
        num_queued_requests=_get_int(raw, "numQueuedRequests", "num_queued_requests"),
        num_completed_requests=_get_int(raw, "numCompletedRequests", "num_completed_requests"),
        max_num_active_requests=_get_int(raw, "maxNumActiveRequests", "max_num_active_requests"),
        max_batch_size_static=_get_int(raw, "maxBatchSizeStatic", "max_batch_size_static"),
        max_batch_size_tuner_recommended=_get_int(
            raw,
            "maxBatchSizeTunerRecommended",
            "max_batch_size_tuner_recommended",
        ),
        max_batch_size_runtime=_get_int(raw, "maxBatchSizeRuntime", "max_batch_size_runtime"),
        max_num_tokens_static=_get_int(raw, "maxNumTokensStatic", "max_num_tokens_static"),
        max_num_tokens_tuner_recommended=_get_int(
            raw,
            "maxNumTokensTunerRecommended",
            "max_num_tokens_tuner_recommended",
        ),
        max_num_tokens_runtime=_get_int(raw, "maxNumTokensRuntime", "max_num_tokens_runtime"),
        gpu_mem_usage_bytes=_get_int(raw, "gpuMemUsage", "gpu_mem_usage_bytes"),
        cpu_mem_usage_bytes=_get_int(raw, "cpuMemUsage", "cpu_mem_usage_bytes"),
        pinned_mem_usage_bytes=_get_int(raw, "pinnedMemUsage", "pinned_mem_usage_bytes"),
    )

    kv_raw = _first_present(raw, "kvCacheStats", "kv")
    if isinstance(kv_raw, dict):
        msg.kv.CopyFrom(_build_kv_cache_stats(kv_raw))

    cross_kv_raw = _first_present(raw, "crossKvCacheStats", "cross_kv")
    if isinstance(cross_kv_raw, dict):
        msg.cross_kv.CopyFrom(_build_kv_cache_stats(cross_kv_raw))

    static_raw = _first_present(raw, "staticBatchingStats", "static_batching")
    if isinstance(static_raw, dict):
        msg.static_batching.CopyFrom(
            pb.stats_pb2.StaticBatchingStats(
                num_scheduled_requests=_get_int(
                    static_raw, "numScheduledRequests", "num_scheduled_requests"
                ),
                num_context_requests=_get_int(
                    static_raw, "numContextRequests", "num_context_requests"
                ),
                num_ctx_tokens=_get_int(static_raw, "numCtxTokens", "num_ctx_tokens"),
                num_gen_tokens=_get_int(static_raw, "numGenTokens", "num_gen_tokens"),
                empty_gen_slots=_get_int(static_raw, "emptyGenSlots", "empty_gen_slots"),
            )
        )

    ifb_raw = _first_present(raw, "inflightBatchingStats", "inflight_batching")
    if isinstance(ifb_raw, dict):
        msg.inflight_batching.CopyFrom(
            pb.stats_pb2.InflightBatchingStats(
                num_scheduled_requests=_get_int(
                    ifb_raw, "numScheduledRequests", "num_scheduled_requests"
                ),
                num_context_requests=_get_int(
                    ifb_raw, "numContextRequests", "num_context_requests"
                ),
                num_gen_requests=_get_int(ifb_raw, "numGenRequests", "num_gen_requests"),
                num_paused_requests=_get_int(ifb_raw, "numPausedRequests", "num_paused_requests"),
                num_ctx_tokens=_get_int(ifb_raw, "numCtxTokens", "num_ctx_tokens"),
                micro_batch_id=_get_int(ifb_raw, "microBatchId", "micro_batch_id"),
                avg_num_decoded_tokens_per_iter=_get_float(
                    ifb_raw,
                    "avgNumDecodedTokensPerIter",
                    "avg_num_decoded_tokens_per_iter",
                ),
                num_ctx_kv_tokens=_get_int(ifb_raw, "numCtxKvTokens", "num_ctx_kv_tokens"),
                num_gen_kv_tokens=_get_int(ifb_raw, "numGenKvTokens", "num_gen_kv_tokens"),
                num_queued_context_requests=_get_int(
                    ifb_raw, "numQueuedContextRequests", "num_queued_context_requests"
                ),
                num_queued_ctx_tokens=_get_int(
                    ifb_raw, "numQueuedCtxTokens", "num_queued_ctx_tokens"
                ),
                num_queued_gen_requests=_get_int(
                    ifb_raw, "numQueuedGenRequests", "num_queued_gen_requests"
                ),
                num_queued_gen_kv_tokens=_get_int(
                    ifb_raw, "numQueuedGenKvTokens", "num_queued_gen_kv_tokens"
                ),
                num_paused_kv_tokens=_get_int(ifb_raw, "numPausedKvTokens", "num_paused_kv_tokens"),
            )
        )

    spec_raw = _first_present(raw, "specDecodingStats", "spec_decoding")
    if isinstance(spec_raw, dict):
        msg.spec_decoding.CopyFrom(
            pb.stats_pb2.IterSpecDecodingStats(
                num_draft_tokens=_get_int(spec_raw, "numDraftTokens", "num_draft_tokens"),
                num_accepted_tokens=_get_int(spec_raw, "numAcceptedTokens", "num_accepted_tokens"),
                num_requests_with_draft_tokens=_get_int(
                    spec_raw,
                    "numRequestsWithDraftTokens",
                    "num_requests_with_draft_tokens",
                ),
                acceptance_length=_get_float(spec_raw, "acceptanceLength", "acceptance_length"),
                iter_latency_ms=_get_float(spec_raw, "iterLatencyMS", "iter_latency_ms"),
                draft_overhead=_get_float(spec_raw, "draftOverhead", "draft_overhead"),
            )
        )

    host_step = _first_present(raw, "hostStepTimeMS", "host_step_ms")
    if host_step is not None:
        msg.host_step_ms = float(host_step)
    prev_dev_step = _first_present(raw, "prevDeviceStepTimeMS", "prev_device_step_ms")
    if prev_dev_step is not None:
        msg.prev_device_step_ms = float(prev_dev_step)
    gpu_fwd = _first_present(raw, "gpuForwardTimeMS", "gpu_forward_ms")
    if gpu_fwd is not None:
        msg.gpu_forward_ms = float(gpu_fwd)

    rank_val = _first_present(raw, "attentionDpRank", "rank")
    if rank_val is not None:
        msg.rank = int(rank_val)

    sched_raw = _first_present(raw, "schedulerMode", "scheduler_mode")
    sched_mode = str(sched_raw or "").lower()
    if "non" in sched_mode:
        msg.scheduler_mode = pb.stats_pb2.SCHEDULER_MODE_NON_OVERLAP
    elif "overlap" in sched_mode:
        msg.scheduler_mode = pb.stats_pb2.SCHEDULER_MODE_OVERLAP

    req_stats_raw = _first_present(raw, "requestStats", "request_stats")
    for rs in req_stats_raw if isinstance(req_stats_raw, (list, tuple)) else ():
        if isinstance(rs, pb.stats_pb2.RequestIterationStats):
            msg.request_stats.append(rs)
        elif isinstance(rs, dict):
            stage_raw = rs.get("stage", 0)
            stage = (
                int(stage_raw)
                if isinstance(stage_raw, int)
                else _REQUEST_STAGE_STR_TO_ENUM.get(str(stage_raw).lower(), 0)
            )
            req_msg = msg.request_stats.add(
                engine_request_id=_get_int(rs, "id", "engine_request_id"),
                stage=stage,
                context_prefill_position=_get_int(
                    rs, "contextPrefillPosition", "context_prefill_position"
                ),
                num_generated_tokens=_get_int(rs, "numGeneratedTokens", "num_generated_tokens"),
                avg_decoded_tokens_per_iter=_get_float(
                    rs, "avgDecodedTokensPerIter", "avg_decoded_tokens_per_iter"
                ),
                scheduled=bool(rs.get("scheduled", False)),
                paused=bool(rs.get("paused", False)),
                alloc_total_blocks=_get_int(rs, "allocTotalBlocksPerRequest", "alloc_total_blocks"),
                alloc_new_blocks=_get_int(rs, "allocNewBlocksPerRequest", "alloc_new_blocks"),
                reused_blocks=_get_int(rs, "reusedBlocksPerRequest", "reused_blocks"),
                missed_blocks=_get_int(rs, "missedBlocksPerRequest", "missed_blocks"),
                kv_cache_hit_rate=_get_float(rs, "kvCacheHitRatePerRequest", "kv_cache_hit_rate"),
            )
            dis_raw = _first_present(rs, "disServingStats", "dis_serving")
            if isinstance(dis_raw, dict):
                req_msg.dis_serving.CopyFrom(
                    pb.stats_pb2.DisServingRequestStats(
                        kv_transfer_ms=_get_float(dis_raw, "kvCacheTransferMS", "kv_transfer_ms"),
                        kv_size_bytes=_get_int(dis_raw, "kvCacheSize", "kv_size_bytes"),
                    )
                )

    kv_iter_raw = raw.get("kv_iter_stats_json")
    if isinstance(kv_iter_raw, (bytes, bytearray)):
        if kv_iter_raw:
            msg.kv_iter_stats_json = bytes(kv_iter_raw)
    elif isinstance(kv_iter_raw, str):
        if kv_iter_raw:
            msg.kv_iter_stats_json = kv_iter_raw.encode("utf-8")
    elif isinstance(kv_iter_raw, dict):
        if kv_iter_raw:
            msg.kv_iter_stats_json = json.dumps(
                kv_iter_raw, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
    else:
        kv_iter_payload = {k: raw[k] for k in _KV_ITER_STATS_KEYS if raw.get(k) is not None}
        if kv_iter_payload:
            msg.kv_iter_stats_json = json.dumps(
                kv_iter_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")

    return msg


_ADMIN_API_KEY_HEADER = "x-trtllm-admin-api-key"


def _parse_kv_block_hash(val: object) -> int:
    """Parse a KV block/parent hash from int, decimal string, hex string, or bytes into uint64.

    For SHA-256 hex digests (or bytes >= 8), returns the big-endian first 8 bytes, matching
    ``truncate_sha256_hash_to_int64`` / ``v2_sha256_64``.
    """
    if isinstance(val, bool):
        raise ValueError(f"invalid KV block hash type: {type(val).__name__}")
    if isinstance(val, int):
        return val & 0xFFFFFFFFFFFFFFFF
    if isinstance(val, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(val)
        if not raw_bytes:
            return 0
        return int.from_bytes(raw_bytes[:8], byteorder="big", signed=False)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError("empty KV block hash string")
        try:
            return int(s, 10) & 0xFFFFFFFFFFFFFFFF
        except ValueError:
            pass
        hex_body = s[2:] if s.lower().startswith("0x") else s
        if (
            len(hex_body) > 0
            and len(hex_body) % 2 == 0
            and all(ch in _HEX_CHARS for ch in hex_body)
        ):
            digest = bytes.fromhex(hex_body)
            if len(digest) >= 8:
                return int.from_bytes(digest[:8], byteorder="big", signed=False)
            return int.from_bytes(digest, byteorder="big", signed=False)
        if hex_body and all(ch in _HEX_CHARS for ch in hex_body):
            return int(hex_body, 16) & 0xFFFFFFFFFFFFFFFF
        raise ValueError(f"unparsable KV block hash: {val!r}")
    if isinstance(val, SupportsIndex):
        return int(val) & 0xFFFFFFFFFFFFFFFF
    raise ValueError(f"unsupported KV block hash type: {type(val).__name__}")


def _parse_kv_token_id(val: object) -> int:
    """Parse a KV block token_id; multimodal digest strings map to 0 (mm_keys carry the digest)."""
    if isinstance(val, bool):
        raise ValueError(f"invalid KV token_id type: {type(val).__name__}")
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return 0
        try:
            return int(s, 10)
        except ValueError:
            return 0
    if isinstance(val, SupportsIndex):
        return int(val)
    raise ValueError(f"unsupported KV token_id type: {type(val).__name__}")


def _extract_admin_api_key_from_context(context: grpc.aio.ServicerContext) -> str | None:
    """Extract an admin API key from gRPC request metadata (case-insensitive keys)."""
    md_fn = getattr(context, "invocation_metadata", None)
    if not callable(md_fn):
        return None
    raw_md = md_fn()
    if raw_md is None:
        return None
    for item in raw_md:
        if isinstance(item, tuple) and len(item) >= 2:
            k_raw, v_raw = item[0], item[1]
        else:
            k_raw = getattr(item, "key", None)
            v_raw = getattr(item, "value", None)
        if not isinstance(k_raw, str):
            continue
        k = k_raw.lower()
        if isinstance(v_raw, bytes):
            try:
                v = v_raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
        elif isinstance(v_raw, str):
            v = v_raw
        else:
            continue
        if k == _ADMIN_API_KEY_HEADER:
            return v.strip()
        if k == "authorization":
            parts = v.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                return parts[1].strip()
    return None


def _convert_kv_event(raw: object, fallback_id: int) -> ProtoMessage:
    """Convert native KVCacheEvent dict/JSON/object or pass through ``stats_pb2.KvEvent``."""
    if isinstance(raw, pb.stats_pb2.KvEvent):
        if raw.hash_algo == "v2_sha256":
            ev_copy = pb.stats_pb2.KvEvent()
            ev_copy.CopyFrom(raw)
            ev_copy.hash_algo = "v2_sha256_64"
            return ev_copy
        return raw
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid KV event JSON: {exc}") from exc
    elif not isinstance(raw, dict) and hasattr(raw, "event_id") and hasattr(raw, "data"):
        from tensorrt_llm._utils import KVCacheEventSerializer

        serialized = KVCacheEventSerializer.to_json_str(raw)
        if isinstance(serialized, dict):
            raw = serialized
        elif isinstance(serialized, (str, bytes, bytearray)):
            raw = json.loads(serialized)
        else:
            raise ValueError(
                f"unexpected KVCacheEventSerializer output type: {type(serialized).__name__}"
            )
    if not isinstance(raw, dict):
        raise ValueError(f"unsupported KV event payload type: {type(raw).__name__}")

    raw_event_id = raw.get("event_id")
    event_id = int(raw_event_id) if raw_event_id is not None else fallback_id
    ev = pb.stats_pb2.KvEvent(
        event_id=event_id,
        window_size=_get_int(raw, "window_size"),
    )
    if raw.get("layer_group_id") is not None:
        ev.layer_group = int(raw["layer_group_id"])
    elif raw.get("layer_group") is not None:
        ev.layer_group = int(raw["layer_group"])
    if raw.get("attention_dp_rank") is not None:
        ev.dp_rank = int(raw["attention_dp_rank"])
    elif raw.get("dp_rank") is not None:
        ev.dp_rank = int(raw["dp_rank"])
    if raw.get("hash_algo") is not None:
        algo = str(raw["hash_algo"])
        ev.hash_algo = "v2_sha256_64" if algo == "v2_sha256" else algo

    data = raw.get("data") or {}
    if not isinstance(data, dict):
        data = {}
    etype = str(data.get("type", raw.get("type", "")) or "").lower()
    if etype == "created":
        ev.kind = pb.stats_pb2.KV_EVENT_KIND_CREATED
        ev.created.CopyFrom(
            pb.stats_pb2.KvEventCreated(
                num_blocks_per_cache_level=[
                    int(x) for x in (data.get("num_blocks_per_cache_level") or ())
                ]
            )
        )
    elif etype == "stored":
        ev.kind = pb.stats_pb2.KV_EVENT_KIND_STORED
        stored = pb.stats_pb2.KvEventStored()
        if data.get("parent_hash") is not None:
            stored.parent_hash = _parse_kv_block_hash(data["parent_hash"])
        for blk in data.get("blocks") or ():
            sb = stored.blocks.add(
                block_hash=_parse_kv_block_hash(blk.get("block_hash", 0)),
                cache_level=_get_int(blk, "cache_level"),
                priority=_get_int(blk, "priority"),
            )
            if blk.get("lora_id") is not None:
                sb.lora_id = int(blk["lora_id"])
            if blk.get("cache_salt") is not None:
                sb.cache_salt = str(blk["cache_salt"])
            for tok in blk.get("tokens") or ():
                if isinstance(tok, dict):
                    sb.tokens.add(
                        token_id=_parse_kv_token_id(tok.get("token_id", 0)),
                        token_extra_id=_get_int(tok, "token_extra_id"),
                    )
                else:
                    sb.tokens.add(token_id=_parse_kv_token_id(tok))
            for mk in blk.get("mm_keys") or ():
                h_raw = mk.get("hash", b"")
                uuid_raw = mk.get("uuid")
                h_bytes = b""
                uuid_str: str | None = str(uuid_raw) if uuid_raw is not None else None
                if isinstance(h_raw, str):
                    # V1 KVCacheEventSerializer._mm_key_to_json puts a UUID string into "hash"
                    # with no "uuid" key when preserve_digest_hash is False. Real digests are
                    # 32-byte (64-char) hex strings; treat non-hex strings (or non-64-char
                    # strings when uuid is absent) as uuid-only keys per stats.proto KvMmKey.
                    is_valid_hex = (
                        len(h_raw) > 0
                        and len(h_raw) % 2 == 0
                        and all(ch in _HEX_CHARS for ch in h_raw)
                    )
                    if is_valid_hex and (uuid_str is not None or len(h_raw) == 64):
                        h_bytes = bytes.fromhex(h_raw)
                    elif uuid_str is None and h_raw:
                        uuid_str = h_raw
                    elif h_raw:
                        h_bytes = h_raw.encode("utf-8")
                elif isinstance(h_raw, (bytes, bytearray)):
                    h_bytes = bytes(h_raw)
                mm_k = sb.mm_keys.add(
                    hash=h_bytes,
                    start_offset=_get_int(mk, "start_offset"),
                )
                if uuid_str is not None:
                    mm_k.uuid = uuid_str
        ev.stored.CopyFrom(stored)
    elif etype == "removed":
        ev.kind = pb.stats_pb2.KV_EVENT_KIND_REMOVED
        ev.removed.CopyFrom(
            pb.stats_pb2.KvEventRemoved(
                block_hashes=[_parse_kv_block_hash(h) for h in (data.get("block_hashes") or ())]
            )
        )
    elif etype == "updated":
        ev.kind = pb.stats_pb2.KV_EVENT_KIND_UPDATED
        upd = pb.stats_pb2.KvEventUpdated(
            block_hash=_parse_kv_block_hash(data.get("block_hash", 0))
        )
        cl = data.get("cache_level")
        if isinstance(cl, dict):
            upd.cache_level.CopyFrom(
                pb.stats_pb2.KvEventIntDiff(
                    old_value=int(cl.get("old_value", 0)),
                    new_value=int(cl.get("new_value", 0)),
                )
            )
        pr = data.get("priority")
        if isinstance(pr, dict):
            upd.priority.CopyFrom(
                pb.stats_pb2.KvEventIntDiff(
                    old_value=int(pr.get("old_value", 0)),
                    new_value=int(pr.get("new_value", 0)),
                )
            )
        ev.updated.CopyFrom(upd)
    elif etype in ("all_cleared", "all_blocks_cleared"):
        ev.kind = pb.stats_pb2.KV_EVENT_KIND_ALL_CLEARED
        ev.all_cleared.CopyFrom(pb.stats_pb2.KvEventAllCleared())
    return ev


class ControlServiceServicer(grpc_stubs.ControlServiceServicer):
    """Implements all 13 RPCs of ``trtllm.engine.v1.ControlService``."""

    def __init__(
        self,
        llm: object,
        *,
        session_servicer: SessionServiceServicer,
        health_servicer: EngineHealthServicer,
        lora_registry: LoraRegistry | None = None,
        host_build: str = "",
        started_at_unix_ms: int | None = None,
        startup_metrics_ms: dict[str, float] | None = None,
        diag_info: dict[str, object] | None = None,
        allowed_profile_dir: str | None = None,
        allowed_lora_dir: str | None = None,
        max_inline_memory_report_bytes: int = _MAX_INLINE_MEMORY_REPORT_BYTES,
        max_send_message_bytes: int | None = None,
        admin_api_key: str | None = None,
        allow_unauthenticated_unix_admin: bool = False,
        check_engine_health: Callable[[], Awaitable[bool]] | None = None,
    ) -> None:
        self._llm = llm
        self._session = session_servicer
        self._health = health_servicer
        self._lora_registry = lora_registry
        self._host_build = host_build or "trtllm-engine-py"
        self._started_at_unix_ms = (
            int(started_at_unix_ms) if started_at_unix_ms is not None else int(time.time() * 1000)
        )
        self._startup_metrics_ms = dict(startup_metrics_ms or {})
        self._diag_info = dict(diag_info or {})
        self._allowed_profile_dir = _normalize_optional_dir(allowed_profile_dir)
        self._allowed_lora_dir = _normalize_optional_dir(allowed_lora_dir)
        self._max_inline_memory_report_bytes = max(1024, int(max_inline_memory_report_bytes))
        self._max_send_message_bytes: int | None = (
            int(max_send_message_bytes)
            if max_send_message_bytes is not None and int(max_send_message_bytes) > 0
            else None
        )
        self._admin_api_key: str | None = (
            admin_api_key if (admin_api_key is not None and admin_api_key != "") else None
        )
        self._allow_unauthenticated_unix_admin = bool(allow_unauthenticated_unix_admin)
        self._check_engine_health_fn = check_engine_health
        self._local_health_task: asyncio.Task[bool] | None = None
        self._local_health_deadline: float | None = None
        self._startup_metrics_task: asyncio.Task[object] | None = None
        self._startup_metrics_deadline: float | None = None
        self._startup_metrics_resolved: bool = False
        self._cached_llm_startup_metrics: dict[str, float] | None = None

        caps = session_servicer.capabilities
        iter_max = (
            int(caps.metrics.iteration_stats_max)
            if caps.HasField("metrics") and caps.metrics.iteration_stats_max > 0
            else _DEFAULT_ITER_STATS_BUFFER
        )
        kv_ev_max = (
            int(caps.kv.events.buffer_max)
            if caps.HasField("kv") and caps.kv.HasField("events") and caps.kv.events.buffer_max > 0
            else _DEFAULT_KV_EVENTS_BUFFER
        )
        self._iter_stats_ring: deque[object] = deque(maxlen=iter_max)
        self._iter_stats_lock = threading.Lock()
        self._iter_stats_poll_lock = asyncio.Lock()
        self._iter_stats_poll_tasks: set[asyncio.Task[int]] = set()
        self._kv_events_poll_lock = asyncio.Lock()
        self._kv_poll_tasks: set[asyncio.Task[int]] = set()
        self._kv_poll_task: asyncio.Task[int] | None = None
        self._kv_poll_deadline: float | None = None
        self._kv_poll_pending_trunc = False
        self._kv_events_ring: deque[_KvRingEntry] = deque(maxlen=kv_ev_max)
        # Strictly monotonic server-assigned sequence for every ring entry (1, 2, 3, ...),
        # plus high-water wire event_id so multi-rank attention-DP events never collide or drop.
        self._kv_ring_seq = 0
        self._kv_event_seq = 0
        self._kv_event_last_id: int | None = None
        # Monotonic truncation tracking keyed by ring_seq and wire event_id:
        # - `_kv_events_evicted_through_seq`: highest ring_seq evicted from the ring.
        # - `_kv_events_evicted_through_id`: highest wire event_id evicted from the ring.
        # - `_kv_events_backend_trunc_epoch`: incremented on explicit `publish_kv_events(..., truncated=True)`.
        # Each consumer tracks its own ring_seq cursor independently against eviction gaps and backend epochs.
        self._kv_events_evicted_through_seq = 0
        self._kv_events_evicted_through_id: int | None = None
        self._kv_events_backend_trunc_epoch = 0
        self._kv_events_backend_trunc_at_seq = 0
        self._kv_events_backend_trunc_at_id: int | None = None
        self._kv_events_pull_cursor_seq: int | None = None
        self._kv_events_pull_trunc_epoch_seen = 0
        self._kv_events_pull_evicted_seq_seen = 0
        self._kv_events_cond = asyncio.Condition()
        self._probe_future: asyncio.Future[ProtoMessage] | None = None
        self._runtime_parked = False
        self._runtime_parked_tags: set[str] = set()

    def _effective_kv_batch_max_bytes(self) -> int:
        budget = _MAX_KV_EVENT_BATCH_BYTES
        send_cap = self._effective_kv_send_limit_bytes()
        if send_cap is not None:
            budget = min(budget, send_cap)
        return budget

    def _effective_kv_send_limit_bytes(self) -> int | None:
        if self._max_send_message_bytes is None:
            return None
        headroom = min(_OUTBOUND_MESSAGE_HEADROOM_BYTES, self._max_send_message_bytes // 4)
        return max(1024, self._max_send_message_bytes - headroom)

    @staticmethod
    def _kv_event_wire_bytes(ev: ProtoMessage) -> int:
        # Repeated message field overhead in KvEventBatch: tag (1 byte) + length varint (<= 5 bytes).
        size = int(ev.ByteSize())
        return size + 1 + (1 if size < 128 else 2 if size < 16384 else 5)

    async def shutdown(self) -> None:
        """Cancel and await servicer-owned background polling/health/probe tasks on shutdown."""
        tasks: list[asyncio.Future[object]] = []
        if self._probe_future is not None:
            probe_fut = self._probe_future
            self._probe_future = None
            if not probe_fut.done():
                probe_fut.cancel()
            if isinstance(probe_fut, asyncio.Future):
                tasks.append(probe_fut)
        if self._kv_poll_task is not None:
            if not self._kv_poll_task.done():
                self._kv_poll_task.cancel()
            tasks.append(self._kv_poll_task)
            self._kv_poll_task = None
            self._kv_poll_deadline = None
        for t in list(self._kv_poll_tasks):
            if not t.done():
                t.cancel()
            tasks.append(t)
        self._kv_poll_tasks.clear()
        for t in list(self._iter_stats_poll_tasks):
            if not t.done():
                t.cancel()
            tasks.append(t)
        self._iter_stats_poll_tasks.clear()
        if self._local_health_task is not None:
            if not self._local_health_task.done():
                self._local_health_task.cancel()
            tasks.append(self._local_health_task)
            self._local_health_task = None
            self._local_health_deadline = None
        if self._startup_metrics_task is not None:
            if not self._startup_metrics_task.done():
                self._startup_metrics_task.cancel()
            tasks.append(self._startup_metrics_task)
            self._startup_metrics_task = None
            self._startup_metrics_deadline = None
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def close(self) -> None:
        """Alias for ``shutdown()`` for backwards compatibility."""
        await self.shutdown()

    @property
    def capabilities(self) -> ProtoMessage:
        return self._session.capabilities

    def record_iteration_stat(self, stat: object) -> ProtoMessage | None:
        """Append one IterationStats entry into the ring buffer; convert eagerly only if subscribed."""
        if self._session.has_iter_stats_subscriber():
            pb_stat = _convert_iteration_stat(stat)
            with self._iter_stats_lock:
                self._iter_stats_ring.append(pb_stat)
            self._session.push_iteration_stats(pb_stat)
            return pb_stat
        with self._iter_stats_lock:
            self._iter_stats_ring.append(stat)
        return None

    async def publish_kv_events(self, events: list[object], *, truncated: bool = False) -> None:
        """Publish KV events into the append-only ring buffer and wake active subscribers."""
        flat_events = self._flatten_raw_kv_events(events)
        skipped_count = 0
        first_skipped_id: object | None = None
        first_skipped_err: Exception | None = None
        async with self._kv_events_cond:
            for raw in flat_events:
                self._kv_event_seq += 1
                try:
                    pb_ev = _convert_kv_event(raw, self._kv_event_seq)
                except Exception as exc:
                    skipped_count += 1
                    if first_skipped_err is None:
                        first_skipped_err = exc
                        if isinstance(raw, Mapping):
                            first_skipped_id = raw.get("event_id")
                        else:
                            first_skipped_id = getattr(raw, "event_id", None)
                    continue
                ev_id = int(pb_ev.event_id)
                if self._kv_event_last_id is not None and ev_id <= self._kv_event_last_id:
                    # Multi-rank attention-DP backends reuse per-rank 0-based counters.
                    # Reassign a strictly monotonic wire event_id on a copy so external
                    # from_event_id cursors and ring ordering never collide or drop events.
                    ev_id = self._kv_event_last_id + 1
                    pb_copy = pb.stats_pb2.KvEvent()
                    pb_copy.CopyFrom(pb_ev)
                    pb_copy.event_id = ev_id
                    pb_ev = pb_copy
                if ev_id > self._kv_event_seq:
                    self._kv_event_seq = ev_id
                self._kv_event_last_id = ev_id
                self._kv_ring_seq += 1
                if (
                    self._kv_events_ring.maxlen is not None
                    and len(self._kv_events_ring) == self._kv_events_ring.maxlen
                ):
                    evicted_entry = self._kv_events_ring[0]
                    evicted_id = int(evicted_entry.event.event_id)
                    if evicted_entry.ring_seq > self._kv_events_evicted_through_seq:
                        self._kv_events_evicted_through_seq = evicted_entry.ring_seq
                    if (
                        self._kv_events_evicted_through_id is None
                        or evicted_id > self._kv_events_evicted_through_id
                    ):
                        self._kv_events_evicted_through_id = evicted_id
                wire_bytes = self._kv_event_wire_bytes(pb_ev)
                self._kv_events_ring.append(_KvRingEntry(self._kv_ring_seq, pb_ev, wire_bytes))
            if truncated or skipped_count > 0:
                self._kv_events_backend_trunc_epoch += 1
                self._kv_events_backend_trunc_at_seq = self._kv_ring_seq
                self._kv_events_backend_trunc_at_id = self._kv_event_last_id
            self._kv_events_cond.notify_all()
        if skipped_count > 0:
            logger.warning(
                "Skipped %d malformed KV event(s) (first_event_id=%r, error=%s); marking batch truncated",
                skipped_count,
                first_skipped_id,
                first_skipped_err,
            )

    async def _current_capabilities_with_loras(self) -> ProtoMessage:
        cur_fn = getattr(self._session, "current_capabilities", None)
        if callable(cur_fn):
            return cur_fn()
        caps = pb.capabilities_pb2.Capabilities()
        caps.CopyFrom(self._session.capabilities)
        if self._lora_registry is not None and caps.HasField("lora"):
            del caps.lora.loaded[:]
            caps.lora.loaded.extend(self._lora_registry.list_adapters())
        return caps

    def _engine_is_healthy(self) -> bool:
        if self._session.is_engine_dead:
            return False
        check = getattr(self._llm, "_check_health", None)
        if callable(check):
            try:
                return bool(check())
            except Exception as exc:
                logger.debug("LLM _check_health() raised: %s", exc)
                return False
        executor = getattr(self._llm, "_executor", None)
        if executor is not None:
            is_down = getattr(executor, "is_shutdown", None)
            if callable(is_down) and is_down():
                return False
            if (
                getattr(executor, "_engine_dead", False)
                or getattr(executor, "_fatal_error", None) is not None
            ):
                return False
        return True

    @staticmethod
    def _consume_background_result(task: asyncio.Task[object]) -> None:
        if not task.cancelled():
            task.exception()

    async def _check_engine_health_bounded(self) -> bool:
        """Run a bounded single-flight executor health probe."""
        if self._check_engine_health_fn is not None:
            return bool(await self._check_engine_health_fn())
        if self._session.is_engine_dead:
            return False

        now = time.monotonic()
        task = self._local_health_task
        deadline = self._local_health_deadline
        if task is not None and task.done():
            self._local_health_task = None
            self._local_health_deadline = None
            if not task.cancelled():
                task.exception()
            task = None
            deadline = None

        if task is None:
            task = asyncio.create_task(asyncio.to_thread(self._engine_is_healthy))
            deadline = now + _HEALTH_CHECK_TIMEOUT_SECONDS
            self._local_health_task = task
            self._local_health_deadline = deadline
            task.add_done_callback(self._consume_background_result)
        else:
            remaining = (deadline - now) if deadline is not None else 0.0
            if remaining <= 0.0:
                return False

        remaining = max(0.0, (deadline - time.monotonic()) if deadline is not None else 0.0)
        done, _ = await asyncio.wait((task,), timeout=remaining)
        if not done:
            logger.warning(
                "ControlServiceServicer executor health check timed out after %.1fs",
                _HEALTH_CHECK_TIMEOUT_SECONDS,
            )
            return False
        if self._local_health_task is task:
            self._local_health_task = None
            self._local_health_deadline = None
        if task.cancelled():
            return False
        try:
            return bool(task.result())
        except Exception as exc:
            logger.warning("ControlServiceServicer executor health check failed: %s", exc)
            return False

    # ---- CTL-01 GetInfo ----

    def _on_startup_metrics_done(self, task: asyncio.Task[object]) -> None:
        if self._startup_metrics_task is not task:
            return
        self._startup_metrics_task = None
        self._startup_metrics_deadline = None
        if task.cancelled():
            return
        try:
            raw = task.result()
        except Exception as exc:
            logger.warning("Reading LLM.startup_metrics failed: %s", exc)
            return
        flattened: dict[str, float] = {}
        if isinstance(raw, Mapping):
            _flatten_startup_metrics(raw, flattened)
        self._cached_llm_startup_metrics = flattened
        self._startup_metrics_resolved = True

    async def _get_llm_startup_metrics_bounded(self) -> dict[str, float]:
        """Read ``self._llm.startup_metrics`` single-flight with a bounded shared deadline.

        Never spawns a second worker thread while an earlier read is still in flight; if a
        slow read completes after its deadline, its done callback caches the result for
        subsequent ``GetInfo`` calls.
        """
        if self._startup_metrics_resolved:
            return dict(self._cached_llm_startup_metrics or {})

        now = time.monotonic()
        task = self._startup_metrics_task
        deadline = self._startup_metrics_deadline
        if task is not None and task.done():
            self._on_startup_metrics_done(task)
            if self._startup_metrics_resolved:
                return dict(self._cached_llm_startup_metrics or {})
            task = None
            deadline = None

        if task is None:
            task = asyncio.create_task(
                asyncio.to_thread(getattr, self._llm, "startup_metrics", None)
            )
            deadline = now + _STARTUP_METRICS_TIMEOUT_SECONDS
            self._startup_metrics_task = task
            self._startup_metrics_deadline = deadline
            task.add_done_callback(self._on_startup_metrics_done)
        else:
            remaining = (deadline - now) if deadline is not None else 0.0
            if remaining <= 0.0:
                return {}

        remaining = max(0.0, (deadline - time.monotonic()) if deadline is not None else 0.0)
        done, _ = await asyncio.wait((task,), timeout=remaining)
        if not done:
            logger.warning(
                "Reading LLM.startup_metrics timed out after %.1fs",
                _STARTUP_METRICS_TIMEOUT_SECONDS,
            )
            return {}
        # Ensure callback state is applied immediately before returning.
        self._on_startup_metrics_done(task)
        return dict(self._cached_llm_startup_metrics or {})

    async def GetInfo(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        del request, context
        startup = dict(self._startup_metrics_ms)
        llm_startup = await self._get_llm_startup_metrics_bounded()
        if llm_startup:
            startup.update(llm_startup)

        caps = await self._current_capabilities_with_loras()
        resp = pb.control_pb2.GetInfoResponse(
            capabilities=caps,
            server=pb.control_pb2.ServerRuntimeInfo(
                version=pb.common_pb2.ProtocolVersion(
                    major=pb.PROTOCOL_MAJOR,
                    minor=pb.PROTOCOL_MINOR,
                ),
                host_build=self._host_build,
                started_at_unix_ms=self._started_at_unix_ms,
                host_clock_ns=time.monotonic_ns(),
                startup_metrics_ms=startup,
            ),
        )
        if self._diag_info:
            resp.diag.CopyFrom(wire_codec.dict_to_typed_extension("diag", self._diag_info))
        return resp

    @property
    def is_runtime_parked(self) -> bool:
        """Return True while the runtime is parking/parked/waking via Admin sleep/wakeup."""
        return self._runtime_parked

    async def _query_backend_runtime_parked(self) -> bool | None:
        """Query live backend memory status when sleep_config is enabled.

        Returns True when parked/parking/waking, False when running, or None if unavailable.
        """
        if not _sleep_config_enabled(getattr(self._llm, "args", None)):
            return None
        executor = getattr(self._llm, "_executor", None)
        status_fn = self._find_backend_method("get_memory_status", executor)
        if status_fn is None:
            return None
        try:
            raw = await _maybe_call(status_fn)
            info = self._convert_runtime_memory_status(raw)
        except Exception as exc:
            logger.debug("runtime memory status probe failed: %s", exc)
            return None
        st = int(info.state)
        parked = st in (
            pb.control_pb2.RUNTIME_MEMORY_STATE_PARKING,
            pb.control_pb2.RUNTIME_MEMORY_STATE_PARKED,
            pb.control_pb2.RUNTIME_MEMORY_STATE_WAKING,
        ) or bool(info.parked_tags)
        self._runtime_parked_tags = set(str(t) for t in info.parked_tags)
        self._runtime_parked = parked
        return parked

    async def refresh_active_handoffs(
        self, load_snapshot: Mapping[str, object] | None = None
    ) -> int:
        """Refresh ``disagg_counters.active_handoffs`` from live backend state when available."""
        executor = getattr(self._llm, "_executor", None)
        raw_val: object | None = None

        if isinstance(load_snapshot, Mapping):
            raw_val = _first_present(load_snapshot, "activeHandoffs", "active_handoffs")

        if raw_val is None:
            for owner in (self._llm, executor):
                if owner is None:
                    continue
                getter = getattr(owner, "get_active_handoffs", None)
                if callable(getter):
                    try:
                        raw_val = await _maybe_call(getter)
                        break
                    except Exception as exc:
                        logger.debug("get_active_handoffs failed: %s", exc)
                stats_getter = getattr(owner, "get_disagg_stats", None)
                if callable(stats_getter):
                    try:
                        stats_res = await _maybe_call(stats_getter)
                        if isinstance(stats_res, Mapping):
                            raw_val = _first_present(stats_res, "activeHandoffs", "active_handoffs")
                        else:
                            raw_val = getattr(stats_res, "active_handoffs", None)
                        if raw_val is not None:
                            break
                    except Exception as exc:
                        logger.debug("get_disagg_stats failed: %s", exc)

        if raw_val is None and load_snapshot is None:
            for owner in (executor, self._llm):
                if owner is None:
                    continue
                attr = getattr(owner, "active_handoffs", None)
                if isinstance(attr, _INT_LIKE_TYPES) and not isinstance(attr, bool):
                    raw_val = attr
                    break

        if isinstance(raw_val, _INT_LIKE_TYPES) and not isinstance(raw_val, bool):
            val = max(0, int(raw_val))
            prev = int(self._session.disagg_counters.active_handoffs)
            self._session.disagg_counters.active_handoffs = val
            if val != prev:
                self._session.notify_counters_changed()
            return val
        return max(0, int(self._session.disagg_counters.active_handoffs))

    # ---- CTL-02 Health ----

    async def Health(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        del context
        checks: list[ProtoMessage] = []
        engine_ok = await self._check_engine_health_bounded()
        checks.append(
            pb.control_pb2.HealthCheckItem(
                name="executor_loop",
                ok=engine_ok,
                message="ok" if engine_ok else "executor unhealthy",
            )
        )
        checks.append(
            pb.control_pb2.HealthCheckItem(
                name="adapter",
                ok=not self._session.is_engine_dead,
                message="ok" if not self._session.is_engine_dead else "engine dead",
            )
        )

        cap_disagg = self._session.capabilities.disagg
        if cap_disagg.transfer_backend:
            checks.append(
                pb.control_pb2.HealthCheckItem(
                    name="transceiver",
                    ok=engine_ok,
                    message=cap_disagg.transfer_backend,
                )
            )

        backend_parked = await self._query_backend_runtime_parked()
        parked = self._runtime_parked if backend_parked is None else backend_parked
        if parked:
            checks.append(
                pb.control_pb2.HealthCheckItem(
                    name="runtime_memory",
                    ok=False,
                    message="runtime parked",
                )
            )

        probe_ok = True
        if request.probe and engine_ok and not self._session.is_draining and not parked:
            probe_item = await self._run_shared_probe()
            checks.append(probe_item)
            probe_ok = probe_item.ok

        if self._session.is_engine_dead:
            state = pb.control_pb2.HEALTH_STATE_DEAD
        elif not engine_ok:
            state = pb.control_pb2.HEALTH_STATE_NOT_SERVING
        elif self._session.is_draining or parked:
            state = pb.control_pb2.HEALTH_STATE_NOT_SERVING
        elif not probe_ok:
            state = pb.control_pb2.HEALTH_STATE_DEGRADED
        else:
            state = self._health.state
            if state in (
                pb.control_pb2.HEALTH_STATE_UNSPECIFIED,
                pb.control_pb2.HEALTH_STATE_STARTING,
            ):
                state = pb.control_pb2.HEALTH_STATE_SERVING

        live_active_handoffs = await self.refresh_active_handoffs()
        active_handoffs = (
            live_active_handoffs
            if (self._session.is_draining and bool(cap_disagg.transfer_backend))
            else 0
        )
        return pb.control_pb2.HealthResponse(
            state=state,
            checks=checks,
            active_handoffs=active_handoffs,
        )

    async def _run_shared_probe(self) -> ProtoMessage:
        fut = self._probe_future
        if fut is None or fut.done():
            fut = asyncio.ensure_future(self._execute_probe())
            self._probe_future = fut
        return await asyncio.shield(fut)

    @staticmethod
    def _abort_probe_handle(handle: object) -> None:
        if handle is None:
            return
        abort_fn = getattr(handle, "abort", None)
        if callable(abort_fn):
            try:
                abort_fn()
            except Exception as exc:
                logger.debug("probe handle abort failed: %s", exc)

    def _probe_requires_two_tokens(self) -> bool:
        """Return True when the model forces a leading BOS token (e.g. BART/mBART)."""
        gen_cfg = getattr(self._llm, "_generation_config", None)
        if getattr(gen_cfg, "forced_bos_token_id", None) is not None:
            return True
        hf_cfg = getattr(self._llm, "_hf_model_config", None)
        if hf_cfg is None:
            hf_cfg = getattr(getattr(self._llm, "args", None), "hf_model_config", None)
        if hf_cfg is None:
            return False
        if getattr(hf_cfg, "forced_bos_token_id", None) is not None:
            return True
        text_cfg = getattr(hf_cfg, "text_config", None)
        if text_cfg is not None and getattr(text_cfg, "forced_bos_token_id", None) is not None:
            return True
        return False

    async def _execute_probe(self) -> ProtoMessage:
        handle = None
        try:
            from .request_mapper import MappedSamplingParams, _try_make_native_sampling_params

            caps = self._session.capabilities
            if bool(
                getattr(
                    getattr(self._llm, "input_processor", None), "requires_encoder_features", False
                )
            ):
                return pb.control_pb2.HealthCheckItem(
                    name="inference_probe",
                    ok=True,
                    message="skipped: model requires encoder features instead of token-only input",
                )

            max_beam_width = int(caps.beam.max_beam_width) if caps.HasField("beam") else 1
            probe_max_tokens = 2 if self._probe_requires_two_tokens() else 1
            try:
                if max_beam_width > 1:
                    sp = _try_make_native_sampling_params(
                        max_tokens=probe_max_tokens,
                        end_id=-1,
                        use_beam_search=True,
                        best_of=max_beam_width,
                        n=1,
                    )
                else:
                    sp = _try_make_native_sampling_params(
                        max_tokens=probe_max_tokens,
                        end_id=-1,
                        temperature=0.0,
                    )
            except Exception as exc:
                logger.debug("Health probe falling back to MappedSamplingParams: %s", exc)
                if max_beam_width > 1:
                    sp = MappedSamplingParams(
                        max_tokens=probe_max_tokens,
                        end_id=-1,
                        use_beam_search=True,
                        best_of=max_beam_width,
                        n=1,
                    )
                else:
                    sp = MappedSamplingParams(
                        max_tokens=probe_max_tokens,
                        end_id=-1,
                        temperature=0.0,
                    )

            gen_async = getattr(self._llm, "generate_async", None)
            if not callable(gen_async):
                raise RuntimeError("LLM does not expose generate_async")
            handle = gen_async(
                {"prompt_token_ids": [1]},
                sampling_params=sp,
                streaming=False,
            )
            aresult = getattr(handle, "aresult", None)
            if callable(aresult):
                res = await asyncio.wait_for(aresult(), timeout=_PROBE_TIMEOUT_SECONDS)
                err = getattr(res, "error", None)
                if err:
                    raise RuntimeError(str(err))
                if getattr(res, "finished", True) is False:
                    raise RuntimeError("inference probe ended before finished=True")
            else:
                if not isinstance(handle, AsyncIterable):
                    raise RuntimeError("LLM.generate_async handle is not async-iterable")
                async_handle = handle

                async def _drain() -> None:
                    saw_finished = False
                    async for res in async_handle:
                        if getattr(res, "error", None):
                            raise RuntimeError(str(res.error))
                        if getattr(res, "finished", False):
                            saw_finished = True
                            return
                    if not saw_finished:
                        raise RuntimeError("inference probe stream closed before finished=True")

                await asyncio.wait_for(_drain(), timeout=_PROBE_TIMEOUT_SECONDS)
            return pb.control_pb2.HealthCheckItem(
                name="inference_probe",
                ok=True,
                message="ok",
            )
        except asyncio.CancelledError:
            self._abort_probe_handle(handle)
            raise
        except Exception as exc:
            self._abort_probe_handle(handle)
            return pb.control_pb2.HealthCheckItem(
                name="inference_probe",
                ok=False,
                message=str(exc),
            )

    # ---- CTL-03 GetLoad ----

    async def GetLoad(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        del request, context
        executor = getattr(self._llm, "_executor", None)
        snapshot: dict[str, object] = {}
        load_getter = getattr(executor, "get_kv_cache_load", None) or getattr(
            self._llm, "get_kv_cache_load", None
        )
        if callable(load_getter):
            try:
                res = await _maybe_call(load_getter)
                if isinstance(res, dict):
                    snapshot = res
            except Exception as exc:
                logger.warning("get_kv_cache_load failed: %s", exc)

        raw_sampled_at = _first_present(snapshot, "timestampUnixNanos", "sampled_at_unix_nanos")
        sampled_at = (
            int(raw_sampled_at)
            if isinstance(raw_sampled_at, _INT_LIKE_TYPES) and not isinstance(raw_sampled_at, bool)
            else 0
        )

        caps = self._session.capabilities
        adp_enabled = bool(caps.HasField("parallel") and caps.parallel.attention_dp_enabled)
        ranks_raw = _first_present(snapshot, "ranks", "per_dp_rank")
        ranks_list = (
            [rk for rk in ranks_raw if isinstance(rk, dict)]
            if isinstance(ranks_raw, (list, tuple))
            else []
        )

        inflight = self._session.total_inflight_handles()
        top_running = _first_present(snapshot, "runningRequests", "running_requests")
        if (
            top_running is not None
            and isinstance(top_running, _INT_LIKE_TYPES)
            and not isinstance(top_running, bool)
        ):
            running = int(top_running)
        elif adp_enabled and ranks_list:
            rank_running_vals = [
                _first_present(rk, "runningRequests", "running_requests") for rk in ranks_list
            ]
            if any(v is not None for v in rank_running_vals):
                running = sum(
                    int(v)
                    for v in rank_running_vals
                    if isinstance(v, _INT_LIKE_TYPES) and not isinstance(v, bool)
                )
            else:
                running = inflight
        else:
            running = inflight

        queued = _get_int(snapshot, "queuedRequests", "queued_requests", default=0)
        used_blocks = _get_int(snapshot, "usedKvBlocks", "kv_blocks_used", default=0)
        total_blocks = _get_int(
            snapshot,
            "totalKvBlocks",
            "kv_blocks_total",
            default=int(caps.kv.total_blocks),
        )
        host_used = _get_int(snapshot, "hostUsedKvBlocks", "kv_blocks_host_used", default=0)
        host_total = _get_int(
            snapshot,
            "hostTotalKvBlocks",
            "kv_blocks_host_total",
            default=int(caps.kv.host_blocks),
        )

        load = pb.control_pb2.LoadInfo(
            running_requests=running,
            queued_requests=queued,
            inflight_handles=inflight,
            kv_blocks_used=used_blocks,
            kv_blocks_total=total_blocks,
            kv_blocks_host_used=host_used,
            kv_blocks_host_total=host_total,
            running_tokens=_get_int(snapshot, "runningTokens", "running_tokens", default=0),
            waiting_tokens=_get_int(snapshot, "waitingTokens", "waiting_tokens", default=0),
            prefill_batch_size=_get_int(
                snapshot, "prefillBatchSize", "prefill_batch_size", default=0
            ),
            decode_batch_size=_get_int(snapshot, "decodeBatchSize", "decode_batch_size", default=0),
            dropped_rows=self._session.dropped_rows,
        )
        if sampled_at > 0:
            load.sampled_at_unix_nanos = sampled_at

        # Populate per_dp_rank only when attention DP is enabled (control.proto LoadInfo.per_dp_rank).
        if adp_enabled and ranks_list:
            for rk in ranks_list:
                raw_rk_ts = _first_present(rk, "timestampUnixNanos", "sampled_at_unix_nanos")
                rk_ts = (
                    int(raw_rk_ts)
                    if isinstance(raw_rk_ts, _INT_LIKE_TYPES) and not isinstance(raw_rk_ts, bool)
                    else sampled_at
                )
                rk_msg = load.per_dp_rank.add(
                    dp_rank=_get_int(rk, "rank", "dp_rank", default=0),
                    running_requests=_get_int(rk, "runningRequests", "running_requests", default=0),
                    queued_requests=_get_int(rk, "queuedRequests", "queued_requests", default=0),
                    kv_blocks_used=_get_int(rk, "usedKvBlocks", "kv_blocks_used", default=0),
                    kv_blocks_total=_get_int(rk, "totalKvBlocks", "kv_blocks_total", default=0),
                    running_tokens=_get_int(rk, "runningTokens", "running_tokens", default=0),
                    waiting_tokens=_get_int(rk, "waitingTokens", "waiting_tokens", default=0),
                )
                if rk_ts > 0:
                    rk_msg.sampled_at_unix_nanos = rk_ts

        await self.refresh_active_handoffs(load_snapshot=snapshot)
        dc = self._session.disagg_counters
        if self._session.capabilities.disagg.transfer_backend or dc.has_activity():
            load.disagg.CopyFrom(dc.to_proto())
        return load

    # ---- CTL-04 GetKvCapacity ----

    async def GetKvCapacity(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        del request, context
        executor = getattr(self._llm, "_executor", None)
        getter = getattr(executor, "get_kv_cache_capacity", None) or getattr(
            self._llm, "get_kv_cache_capacity", None
        )
        cap_dict: dict[str, object] = {}
        if callable(getter):
            try:
                res = await _maybe_call(getter)
                if isinstance(res, dict):
                    cap_dict = res
            except Exception as exc:
                logger.warning("get_kv_cache_capacity failed: %s", exc)

        cap_kv = self._session.capabilities.kv
        max_blocks = _get_int(cap_dict, "maxNumBlocks", default=int(cap_kv.total_blocks))
        tokens_per_block = _get_int(
            cap_dict, "tokensPerBlock", default=int(cap_kv.tokens_per_block)
        )
        max_tokens = _get_int(cap_dict, "maxNumTokens", default=max_blocks * tokens_per_block)
        host_blocks = _get_int(cap_dict, "hostMaxNumBlocks", default=int(cap_kv.host_blocks))
        return pb.control_pb2.KvCapacityResponse(
            max_blocks=max_blocks,
            tokens_per_block=tokens_per_block,
            max_tokens=max_tokens,
            host_blocks=host_blocks,
        )

    # ---- CTL-05 GetIterationStats ----

    async def _drain_and_record_iteration_stats(self, getter: Callable[..., object]) -> int:
        # Serialize destructive llm.get_stats(0) polling and forward drained records through
        # record_iteration_stat so ring order stays monotonic and subscribed push sessions see them.
        async with self._iter_stats_poll_lock:
            try:
                raw_list = await _maybe_call(getter, 0)
            except Exception as exc:
                logger.debug("llm.get_stats poll skipped: %s", exc)
                return 0
            if not raw_list or not isinstance(raw_list, (list, tuple)):
                return 0
            for item in raw_list:
                self.record_iteration_stat(item)
            return len(raw_list)

    async def poll_backend_iteration_stats(self) -> int:
        """Drain pending backend iteration stats into the ring and subscribed push sessions."""
        if not self._session.capabilities.metrics.iteration_stats:
            return 0
        getter = getattr(self._llm, "get_stats", None)
        if not callable(getter):
            return 0
        task = asyncio.create_task(self._drain_and_record_iteration_stats(getter))
        self._iter_stats_poll_tasks.add(task)

        def _cleanup(done_task: asyncio.Task[int]) -> None:
            self._iter_stats_poll_tasks.discard(done_task)
            self._consume_background_result(done_task)

        task.add_done_callback(_cleanup)
        return await asyncio.shield(task)

    async def GetIterationStats(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        del context
        if not self._session.capabilities.metrics.iteration_stats:
            return pb.control_pb2.GetIterationStatsResponse()

        await self.poll_backend_iteration_stats()

        items: list[ProtoMessage] = []
        with self._iter_stats_lock:
            for idx, raw in enumerate(self._iter_stats_ring):
                if isinstance(raw, pb.stats_pb2.IterationStats):
                    pb_stat = raw
                else:
                    pb_stat = _convert_iteration_stat(raw)
                    self._iter_stats_ring[idx] = pb_stat
                items.append(pb_stat)
        if request.HasField("since_iter"):
            since = int(request.since_iter)
            items = [s for s in items if s.iter > since]
        if request.max_count > 0:
            items = items[: int(request.max_count)]
        return pb.control_pb2.GetIterationStatsResponse(stats=items)

    # ---- CTL-06 SubscribeKvEvents (server-streaming) ----

    def _resolve_from_event_id_locked(self, from_event_id: int) -> tuple[int, int, int, bool]:
        """Map an external ``from_event_id`` cursor into internal ``ring_seq`` tracking state.

        Returns ``(cursor_seq, trunc_epoch_seen, evicted_seq_seen, gap_detected)``.
        """
        ring = self._kv_events_ring
        evicted_id = self._kv_events_evicted_through_id
        evicted_seq = self._kv_events_evicted_through_seq

        if ring:
            oldest_entry = ring[0]
            oldest_id = int(oldest_entry.event.event_id)
            if from_event_id < oldest_id:
                gap = evicted_id is not None and from_event_id < evicted_id
                return (oldest_entry.ring_seq - 1, 0, evicted_seq, gap)
            cursor_seq = oldest_entry.ring_seq - 1
            for entry in ring:
                if int(entry.event.event_id) <= from_event_id:
                    cursor_seq = entry.ring_seq
                else:
                    break
            return (cursor_seq, 0, evicted_seq, False)

        # Ring is empty: check whether events beyond from_event_id were already evicted.
        gap = evicted_id is not None and from_event_id < evicted_id
        return (self._kv_ring_seq, 0, evicted_seq, gap)

    def _collect_kv_events_locked(
        self,
        cursor_seq: int | None,
        trunc_epoch_seen: int,
        evicted_seq_seen: int = 0,
        *,
        max_count: int = 0,
        max_bytes: int = 0,
        hard_max_bytes: int = 0,
        pending_gap: bool = False,
        min_event_id: int | None = None,
    ) -> tuple[list[ProtoMessage], bool, int | None, int, int, bool]:
        """Collect unseen KV events and compute truncation/cursor updates under ``_kv_events_cond``.

        Returns ``(events, truncated, next_cursor_seq, next_trunc_epoch_seen, next_evicted_seq_seen, has_more)``.
        """
        ring = self._kv_events_ring
        ring_oldest_seq = ring[0].ring_seq if ring else None
        evicted_through = self._kv_events_evicted_through_seq
        evicted_id = self._kv_events_evicted_through_id
        evicted_is_new = evicted_through > evicted_seq_seen
        if cursor_seq is None:
            unseen_entries = list(ring)
            eviction_gap = evicted_is_new
            explicit_trunc = self._kv_events_backend_trunc_epoch > trunc_epoch_seen
        else:
            unseen_entries = [entry for entry in ring if entry.ring_seq > cursor_seq]
            eviction_gap = (
                evicted_through > 0
                and ring_oldest_seq is not None
                and cursor_seq + 1 < ring_oldest_seq
            ) or (evicted_is_new and evicted_through > cursor_seq)
            explicit_trunc = (
                self._kv_events_backend_trunc_epoch > trunc_epoch_seen
                and self._kv_events_backend_trunc_at_seq >= cursor_seq
            )
        if eviction_gap and min_event_id is not None:
            # Only report eviction truncation if an event above the caller's min_event_id was evicted.
            eviction_gap = evicted_id is not None and evicted_id > min_event_id

        if min_event_id is not None:
            eligible_entries = [
                entry for entry in unseen_entries if int(entry.event.event_id) > min_event_id
            ]
        else:
            eligible_entries = unseen_entries

        count_limited = eligible_entries[:max_count] if max_count > 0 else eligible_entries
        oversized_skipped = False
        last_consumed_seq: int | None = None
        if (max_bytes > 0 or hard_max_bytes > 0) and count_limited:
            selected: list[_KvRingEntry] = []
            used_bytes = _KV_EVENT_BATCH_BASE_OVERHEAD_BYTES
            for entry in count_limited:
                ev_bytes = (
                    entry.wire_bytes
                    if entry.wire_bytes > 0
                    else self._kv_event_wire_bytes(entry.event)
                )
                # Enforce transport hard send limit on every event (even the first), so a single
                # event exceeding max_send_message_bytes never produces an unsendable KvEventBatch.
                if (
                    hard_max_bytes > 0
                    and _KV_EVENT_BATCH_BASE_OVERHEAD_BYTES + ev_bytes > hard_max_bytes
                ):
                    if selected:
                        break
                    oversized_skipped = True
                    last_consumed_seq = entry.ring_seq
                    logger.warning(
                        "Skipping oversized KV event event_id=%s (%d bytes > send limit %d); "
                        "marking KvEventBatch truncated",
                        int(entry.event.event_id),
                        ev_bytes,
                        hard_max_bytes,
                    )
                    continue
                if selected and max_bytes > 0 and used_bytes + ev_bytes > max_bytes:
                    break
                selected.append(entry)
                last_consumed_seq = entry.ring_seq
                used_bytes += ev_bytes
        else:
            selected = count_limited
            if selected:
                last_consumed_seq = selected[-1].ring_seq

        if last_consumed_seq is not None:
            has_more = any(entry.ring_seq > last_consumed_seq for entry in eligible_entries)
        else:
            has_more = len(selected) < len(eligible_entries)
        events = [entry.event for entry in selected]
        trunc = bool(pending_gap or eviction_gap or explicit_trunc or oversized_skipped)

        next_cursor_seq = cursor_seq
        if last_consumed_seq is not None:
            next_cursor_seq = last_consumed_seq
        elif unseen_entries:
            next_cursor_seq = unseen_entries[-1].ring_seq
        elif self._kv_ring_seq > 0 and (cursor_seq is None or self._kv_ring_seq > cursor_seq):
            next_cursor_seq = self._kv_ring_seq

        return (
            events,
            trunc,
            next_cursor_seq,
            self._kv_events_backend_trunc_epoch,
            evicted_through,
            has_more,
        )

    async def SubscribeKvEvents(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> AsyncIterator[ProtoMessage]:
        ev_mode = int(self._session.capabilities.kv.events.mode)
        if ev_mode not in (
            pb.capabilities_pb2.KV_EVENTS_MODE_PUSH,
            pb.capabilities_pb2.KV_EVENTS_MODE_BOTH,
        ):
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "SubscribeKvEvents is not enabled on this engine",
            )
            return

        if self._session.is_engine_dead:
            await context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "engine is dead; KV event stream unavailable",
            )
            return

        # Pull any queued events from the backend first.
        await self._poll_backend_kv_events()

        max_batch_bytes = self._effective_kv_batch_max_bytes()
        hard_send_bytes = self._effective_kv_send_limit_bytes() or 0
        async with self._kv_events_cond:
            pending_gap = False
            min_event_id: int | None = None
            if request.HasField("from_event_id"):
                min_event_id = int(request.from_event_id)
                (
                    last_sent_seq,
                    trunc_epoch_seen,
                    evicted_seq_seen,
                    pending_gap,
                ) = self._resolve_from_event_id_locked(min_event_id)
            else:
                # control.proto: unset from_event_id starts from the current live position.
                last_sent_seq = self._kv_ring_seq
                trunc_epoch_seen = self._kv_events_backend_trunc_epoch
                evicted_seq_seen = self._kv_events_evicted_through_seq

        while not context.cancelled():
            async with self._kv_events_cond:
                (
                    pending,
                    trunc,
                    next_cursor_seq,
                    next_epoch_seen,
                    next_evicted_seen,
                    has_more,
                ) = self._collect_kv_events_locked(
                    last_sent_seq,
                    trunc_epoch_seen,
                    evicted_seq_seen,
                    max_bytes=max_batch_bytes,
                    hard_max_bytes=hard_send_bytes,
                    pending_gap=pending_gap,
                    min_event_id=min_event_id,
                )
                if pending or trunc:
                    last_sent_seq = next_cursor_seq
                    trunc_epoch_seen = next_epoch_seen
                    evicted_seq_seen = next_evicted_seen
                    pending_gap = False
                else:
                    if next_cursor_seq is not None and (
                        last_sent_seq is None or next_cursor_seq > last_sent_seq
                    ):
                        last_sent_seq = next_cursor_seq
                    if self._session.is_engine_dead:
                        break
                    try:
                        await asyncio.wait_for(self._kv_events_cond.wait(), timeout=0.25)
                    except asyncio.TimeoutError:
                        pass
            if pending or trunc:
                yield pb.stats_pb2.KvEventBatch(events=pending, truncated=trunc)
                if has_more:
                    await asyncio.sleep(0)
            else:
                pulled = await self._poll_backend_kv_events()
                if not pulled and self._session.is_engine_dead:
                    await context.abort(
                        grpc.StatusCode.UNAVAILABLE,
                        "engine is dead; KV event stream unavailable",
                    )
                    return

        if not context.cancelled() and self._session.is_engine_dead:
            await context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "engine is dead; KV event stream unavailable",
            )

    # ---- CTL-07 GetKvEvents (unary) ----

    async def GetKvEvents(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        ev_mode = int(self._session.capabilities.kv.events.mode)
        if ev_mode not in (
            pb.capabilities_pb2.KV_EVENTS_MODE_PULL,
            pb.capabilities_pb2.KV_EVENTS_MODE_BOTH,
        ):
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "GetKvEvents is not enabled on this engine",
            )
            return pb.stats_pb2.KvEventBatch()

        if self._session.is_engine_dead:
            await context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "engine is dead; KV events unavailable",
            )
            return pb.stats_pb2.KvEventBatch()

        await self._poll_backend_kv_events()
        if context.cancelled():
            return pb.stats_pb2.KvEventBatch()
        if self._session.is_engine_dead:
            await context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "engine is dead; KV events unavailable",
            )
            return pb.stats_pb2.KvEventBatch()

        max_count = int(request.max_count)
        max_batch_bytes = self._effective_kv_batch_max_bytes()
        hard_send_bytes = self._effective_kv_send_limit_bytes() or 0
        async with self._kv_events_cond:
            if context.cancelled():
                return pb.stats_pb2.KvEventBatch()
            (
                events,
                trunc,
                next_cursor_seq,
                next_epoch_seen,
                next_evicted_seen,
                _has_more,
            ) = self._collect_kv_events_locked(
                self._kv_events_pull_cursor_seq,
                self._kv_events_pull_trunc_epoch_seen,
                self._kv_events_pull_evicted_seq_seen,
                max_count=max_count,
                max_bytes=max_batch_bytes,
                hard_max_bytes=hard_send_bytes,
            )
            self._kv_events_pull_cursor_seq = next_cursor_seq
            self._kv_events_pull_trunc_epoch_seen = next_epoch_seen
            self._kv_events_pull_evicted_seq_seen = next_evicted_seen
        return pb.stats_pb2.KvEventBatch(events=events, truncated=trunc)

    @staticmethod
    def _flatten_raw_kv_events(items: object) -> list[object]:
        """Flatten nested event batches and drop empty ``None``/``{}`` entries."""
        flat: list[object] = []

        def _visit(obj: object) -> None:
            if obj is None:
                return
            if isinstance(obj, (list, tuple)):
                for elem in obj:
                    _visit(elem)
                return
            if isinstance(obj, str):
                stripped = obj.strip()
                if not stripped or stripped == "{}":
                    return
                if stripped.startswith("["):
                    try:
                        parsed = json.loads(stripped)
                    except (TypeError, ValueError):
                        flat.append(obj)
                        return
                    if isinstance(parsed, list):
                        _visit(parsed)
                        return
                    if isinstance(parsed, dict):
                        if parsed:
                            flat.append(parsed)
                        return
                flat.append(obj)
                return
            if isinstance(obj, dict) and not obj:
                return
            flat.append(obj)

        _visit(items)
        return flat

    async def _drain_and_publish_kv_events(self, getter: Callable[..., object]) -> int:
        # Keep the destructive llm.get_kv_cache_events(0) drain, flatten, and publish_kv_events
        # under one lock in a servicer-owned task so RPC cancellation cannot abandon a drained batch.
        async with self._kv_events_poll_lock:
            try:
                raw_events = await _maybe_call(getter, 0)
            except asyncio.CancelledError:
                self._kv_poll_pending_trunc = True
                raise
            except Exception as exc:
                self._kv_poll_pending_trunc = True
                logger.debug("llm.get_kv_cache_events poll skipped: %s", exc)
                return 0
            pending_trunc = self._kv_poll_pending_trunc
            flat_events = (
                self._flatten_raw_kv_events(raw_events)
                if raw_events and isinstance(raw_events, (list, tuple))
                else []
            )
            if not flat_events and not pending_trunc:
                return 0
            self._kv_poll_pending_trunc = False
            try:
                await self.publish_kv_events(flat_events, truncated=pending_trunc)
            except BaseException:
                self._kv_poll_pending_trunc = True
                raise
            return len(flat_events)

    async def _poll_backend_kv_events(self) -> int:
        getter = getattr(self._llm, "get_kv_cache_events", None)
        if not callable(getter):
            return 0
        now = time.monotonic()
        task = self._kv_poll_task
        deadline = self._kv_poll_deadline
        if task is not None and task.done():
            self._kv_poll_task = None
            self._kv_poll_deadline = None
            task = None
            deadline = None

        if task is not None:
            remaining = (deadline - now) if deadline is not None else 0.0
            if remaining <= 0.0:
                # A previous poll already exceeded its deadline; serve from the ring immediately.
                return 0
            done, _ = await asyncio.wait((task,), timeout=remaining)
            if not done:
                self._kv_poll_pending_trunc = True
                return 0
            if task.cancelled():
                return 0
            try:
                return int(task.result())
            except Exception as exc:
                logger.debug("Shared KV event poll failed: %s", exc)
                return 0

        task = asyncio.create_task(self._drain_and_publish_kv_events(getter))
        deadline = now + _KV_POLL_TIMEOUT_SECONDS
        self._kv_poll_task = task
        self._kv_poll_deadline = deadline
        self._kv_poll_tasks.add(task)

        def _cleanup(done_task: asyncio.Task[int]) -> None:
            self._kv_poll_tasks.discard(done_task)
            if self._kv_poll_task is done_task:
                self._kv_poll_task = None
                self._kv_poll_deadline = None
            if done_task.cancelled():
                self._kv_poll_pending_trunc = True
                return
            exc = done_task.exception()
            if exc is not None:
                self._kv_poll_pending_trunc = True
                logger.warning("ControlServiceServicer KV poll task failed: %s", exc)

        task.add_done_callback(_cleanup)
        done, _ = await asyncio.wait((task,), timeout=_KV_POLL_TIMEOUT_SECONDS)
        if not done:
            self._kv_poll_pending_trunc = True
            logger.warning(
                "ControlServiceServicer KV event poll timed out after %.1fs",
                _KV_POLL_TIMEOUT_SECONDS,
            )
            return 0
        if task.cancelled():
            return 0
        try:
            return int(task.result())
        except Exception as exc:
            logger.debug("KV event poll result failed: %s", exc)
            return 0

    # ---- CTL-08 ReleaseHandoffs ----

    async def ReleaseHandoffs(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        cap_d = self._session.capabilities.disagg
        if not cap_d.supports_release:
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "ReleaseHandoffs is not supported by this engine (CAP-15 supports_release=false)",
            )
            return pb.control_pb2.ReleaseHandoffsResponse()

        own_id = cap_d.instance_id
        for item in request.items:
            if item.ctx_instance_id != own_id:
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"HandoffKey.ctx_instance_id {item.ctx_instance_id!r} != instance_id {own_id!r}",
                )
                return pb.control_pb2.ReleaseHandoffsResponse()

        executor = getattr(self._llm, "_executor", None)
        release_fn = getattr(self._llm, "release_handoffs", None) or getattr(
            executor, "release_handoffs", None
        )
        if not callable(release_fn):
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "backend does not implement release_handoffs",
            )
            return pb.control_pb2.ReleaseHandoffsResponse()

        keys = [(it.ctx_instance_id, int(it.disagg_request_id)) for it in request.items]
        statuses = await _maybe_call(release_fn, keys)
        if isinstance(statuses, (str, bytes, bytearray, memoryview)) or not isinstance(
            statuses, (Sequence, Iterable)
        ):
            await context.abort(
                grpc.StatusCode.INTERNAL,
                "release_handoffs returned invalid status sequence "
                f"(type={type(statuses).__name__})",
            )
            return pb.control_pb2.ReleaseHandoffsResponse()
        status_list = list(statuses)
        if len(status_list) != len(request.items):
            await context.abort(
                grpc.StatusCode.INTERNAL,
                f"release_handoffs returned {len(status_list)} status(es) for "
                f"{len(request.items)} item(s)",
            )
            return pb.control_pb2.ReleaseHandoffsResponse()
        results = []
        for item, st in zip(request.items, status_list):
            st_enum = _parse_release_handoff_status(st)
            if st_enum == pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED:
                self._session.disagg_counters.released_handoffs += 1
            elif st_enum == pb.control_pb2.RELEASE_HANDOFF_STATUS_PENDING_CANCELLED:
                self._session.disagg_counters.pending_cancelled_handoffs += 1
            results.append(pb.control_pb2.ReleaseHandoffResult(key=item, status=st_enum))
        if results:
            self._session.notify_counters_changed()
        return pb.control_pb2.ReleaseHandoffsResponse(results=results)

    # ---- CTL-09 GetTransceiverState ----

    async def GetTransceiverState(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        del request
        if not self._session.capabilities.disagg.transfer_backend:
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "disaggregated serving is not enabled on this engine",
            )
            return pb.control_pb2.GetTransceiverStateResponse()

        executor = getattr(self._llm, "_executor", None)
        getter = (
            getattr(self._llm, "get_data_transceiver_state", None)
            or getattr(executor, "get_data_transceiver_state", None)
            or getattr(self._llm, "get_transceiver_state", None)
            or getattr(executor, "get_transceiver_state", None)
        )
        if not callable(getter):
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "transceiver state is not exposed by this backend",
            )
            return pb.control_pb2.GetTransceiverStateResponse()

        raw = await _maybe_call(getter)
        if raw is None:
            state_bytes = b""
        elif isinstance(raw, (bytes, bytearray, memoryview)):
            state_bytes = bytes(raw)
        else:
            await context.abort(
                grpc.StatusCode.INTERNAL,
                f"transceiver state getter returned non-bytes type {type(raw).__name__}",
            )
            return pb.control_pb2.GetTransceiverStateResponse()
        return pb.control_pb2.GetTransceiverStateResponse(state=state_bytes)

    # ---- CTL-10 LoRA management ----

    async def LoraLoad(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        cap_lora = self._session.capabilities.lora
        if not cap_lora.supported or not cap_lora.preload or self._lora_registry is None:
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "LoRA preloading is not supported on this engine",
            )
            return pb.control_pb2.LoraLoadResponse()

        if not request.HasField("adapter"):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "adapter must be set")
            return pb.control_pb2.LoraLoadResponse()

        ad = request.adapter
        if not ad.HasField("path") or not ad.path:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "adapter.path is required")
            return pb.control_pb2.LoraLoadResponse()

        lora_path, dir_err = _resolve_lora_path(
            ad.path,
            self._allowed_lora_dir,
            self._lora_registry,
            field_label="adapter.path",
        )
        if dir_err is not None or lora_path is None:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, dir_err or "invalid adapter.path")
            return pb.control_pb2.LoraLoadResponse()

        try:
            info, newly_added = self._lora_registry.load(
                int(ad.adapter_id),
                ad.name,
                lora_path,
                int(ad.format),
            )
        except LoraConflictError as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
            return pb.control_pb2.LoraLoadResponse()
        except FileNotFoundError as exc:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
            return pb.control_pb2.LoraLoadResponse()
        except OverflowError as exc:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
            return pb.control_pb2.LoraLoadResponse()
        except ValueError as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
            return pb.control_pb2.LoraLoadResponse()

        if newly_added:
            self._session.broadcast_lora_set_changed(pb.common_pb2.LoraSetChanged(added=[info]))
        return pb.control_pb2.LoraLoadResponse(adapter=info)

    async def LoraUnload(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        cap_lora = self._session.capabilities.lora
        if not cap_lora.supported or not cap_lora.preload or self._lora_registry is None:
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "LoRA management is not supported on this engine",
            )
            return pb.control_pb2.LoraUnloadResponse()

        aid = int(request.adapter_id)
        removed = self._lora_registry.unload(aid)
        if removed:
            self._session.broadcast_lora_set_changed(pb.common_pb2.LoraSetChanged(removed=[aid]))
        return pb.control_pb2.LoraUnloadResponse()

    async def LoraList(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        del request
        cap_lora = self._session.capabilities.lora
        if not cap_lora.supported or self._lora_registry is None:
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "LoRA is not supported on this engine",
            )
            return pb.control_pb2.LoraListResponse()

        return pb.control_pb2.LoraListResponse(adapters=self._lora_registry.list_adapters())

    # ---- CTL-14 Admin (9 subcommands gated by CAP-19) ----

    def _find_backend_method(
        self,
        name: str,
        executor: object | None,
    ) -> Callable[..., object] | None:
        fn = getattr(self._llm, name, None)
        if callable(fn):
            return fn
        fn = getattr(executor, name, None)
        return fn if callable(fn) else None

    def _find_collective_rpc(self, executor: object | None) -> Callable[..., object] | None:
        for obj, attr in (
            (self._llm, "collective_rpc"),
            (self._llm, "_collective_rpc"),
            (executor, "collective_rpc_async"),
            (executor, "collective_rpc"),
        ):
            fn = getattr(obj, attr, None)
            if callable(fn):
                return fn
        return None

    @staticmethod
    def _default_sleep_tags() -> list[str]:
        try:
            from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

            return [
                mem_type.value
                for mem_type in ExecutorMemoryType
                if mem_type
                not in (
                    ExecutorMemoryType.INIT_KV_CACHE,
                    ExecutorMemoryType.INIT_EXTRA_RESOURCES,
                )
            ]
        except (ImportError, AttributeError, TypeError) as exc:
            logger.debug("Falling back to default sleep tags: %s", exc)
            return list(_DEFAULT_RUNTIME_SLEEP_TAGS)

    async def _default_wakeup_tags(self, executor: object | None) -> list[str]:
        status_fn = self._find_backend_method("get_memory_status", executor)
        if status_fn is not None:
            try:
                raw_status = await _maybe_call(status_fn)
                raw_parked = (
                    raw_status.get("parked_tags")
                    if isinstance(raw_status, Mapping)
                    else getattr(raw_status, "parked_tags", None)
                )
                if raw_parked:
                    return [str(t) for t in raw_parked]
            except Exception as exc:
                logger.debug("default wakeup tags query failed: %s", exc)
        return self._default_sleep_tags()

    @staticmethod
    def _convert_runtime_memory_status(raw: object) -> ProtoMessage:
        if isinstance(raw, pb.control_pb2.RuntimeMemoryStatusInfo):
            return raw
        if isinstance(raw, Mapping):
            st_raw = raw.get("state", "running")
            raw_tags = raw.get("parked_tags")
        else:
            st_raw = getattr(raw, "state", "running")
            raw_tags = getattr(raw, "parked_tags", None)
        st_enum = (
            int(st_raw)
            if isinstance(st_raw, int)
            else _MEMORY_STATE_STR_TO_ENUM.get(
                str(st_raw).lower(), pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING
            )
        )
        parked_tags = sorted(str(t) for t in (raw_tags or ()))
        return pb.control_pb2.RuntimeMemoryStatusInfo(
            state=st_enum,
            parked_tags=parked_tags,
        )

    async def _sync_health_after_sleep_wakeup(
        self,
        *,
        is_sleep: bool,
        tags_list: Sequence[str] = (),
        rollback: bool = False,
        prev_parked: bool = False,
        prev_tags: set[str] | None = None,
    ) -> None:
        """Keep readiness health synchronized with runtime sleep/wakeup transitions."""
        if is_sleep:
            self._runtime_parked = True
            if tags_list:
                self._runtime_parked_tags.update(str(t) for t in tags_list)
            else:
                self._runtime_parked_tags.update(self._default_sleep_tags())
            if not self._session.is_engine_dead:
                await self._health.set_state(pb.control_pb2.HEALTH_STATE_NOT_SERVING)
            return

        if rollback:
            backend_parked = await self._query_backend_runtime_parked()
            if backend_parked is None:
                if prev_tags is not None:
                    self._runtime_parked_tags = set(prev_tags)
                still_parked = bool(prev_parked or self._runtime_parked_tags)
            else:
                still_parked = backend_parked
                if not still_parked:
                    self._runtime_parked_tags.clear()
        elif tags_list:
            self._runtime_parked_tags.difference_update(str(t) for t in tags_list)
            still_parked = bool(self._runtime_parked_tags)
        else:
            self._runtime_parked_tags.clear()
            still_parked = False
        self._runtime_parked = still_parked
        if self._session.is_engine_dead:
            return
        if still_parked or self._session.is_draining:
            await self._health.set_state(pb.control_pb2.HEALTH_STATE_NOT_SERVING)
        elif await self._check_engine_health_bounded():
            await self._health.set_state(pb.control_pb2.HEALTH_STATE_SERVING)

    async def _dispatch_sleep_or_wakeup(
        self,
        *,
        executor: object | None,
        tags_list: list[str],
        primary_method: str,
        llm_method: str,
        exec_async_method: str,
        exec_sync_method: str,
        unavailable_msg: str,
        context: grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        if not _sleep_config_enabled(getattr(self._llm, "args", None)):
            await context.abort(grpc.StatusCode.UNIMPLEMENTED, unavailable_msg)
            return pb.control_pb2.AdminResponse()

        is_sleep = llm_method == "sleep"
        primary_fn = self._find_backend_method(primary_method, executor)
        if primary_fn is not None:
            prev_parked = self._runtime_parked
            prev_tags = set(self._runtime_parked_tags)
            if is_sleep:
                # Publish NOT_SERVING readiness before parking weights/KV cache.
                await self._sync_health_after_sleep_wakeup(is_sleep=True, tags_list=tags_list)
            try:
                await _maybe_call(primary_fn, tags_list or None)
            except BaseException:
                if is_sleep:
                    await self._sync_health_after_sleep_wakeup(
                        is_sleep=False,
                        rollback=True,
                        prev_parked=prev_parked,
                        prev_tags=prev_tags,
                    )
                raise
            await self._sync_health_after_sleep_wakeup(is_sleep=is_sleep, tags_list=tags_list)
            return pb.control_pb2.AdminResponse(message="ok")

        llm_fn = getattr(self._llm, llm_method, None)
        if callable(llm_fn):
            prev_parked = self._runtime_parked
            prev_tags = set(self._runtime_parked_tags)
            if is_sleep:
                await self._sync_health_after_sleep_wakeup(is_sleep=True, tags_list=tags_list)
            try:
                await _maybe_call(llm_fn, tags_list or None)
            except BaseException:
                if is_sleep:
                    await self._sync_health_after_sleep_wakeup(
                        is_sleep=False,
                        rollback=True,
                        prev_parked=prev_parked,
                        prev_tags=prev_tags,
                    )
                raise
            await self._sync_health_after_sleep_wakeup(is_sleep=is_sleep, tags_list=tags_list)
            return pb.control_pb2.AdminResponse(message="ok")

        exec_fn = getattr(executor, exec_async_method, None) or getattr(
            executor, exec_sync_method, None
        )
        if callable(exec_fn):
            # Low-level BaseWorker/RayExecutor sleep/wakeup require an iterable of tag strings
            # and reject None.
            default_tags = (
                self._default_sleep_tags()
                if is_sleep
                else await self._default_wakeup_tags(executor)
            )
            eff_tags = tags_list or default_tags
            prev_parked = self._runtime_parked
            prev_tags = set(self._runtime_parked_tags)
            if is_sleep:
                await self._sync_health_after_sleep_wakeup(is_sleep=True, tags_list=eff_tags)
            try:
                await _maybe_call(exec_fn, eff_tags)
            except BaseException:
                if is_sleep:
                    await self._sync_health_after_sleep_wakeup(
                        is_sleep=False,
                        rollback=True,
                        prev_parked=prev_parked,
                        prev_tags=prev_tags,
                    )
                raise
            await self._sync_health_after_sleep_wakeup(is_sleep=is_sleep, tags_list=eff_tags)
            return pb.control_pb2.AdminResponse(message="ok")

        await context.abort(grpc.StatusCode.UNIMPLEMENTED, unavailable_msg)
        return pb.control_pb2.AdminResponse()

    def _authorize_admin(self, context: grpc.aio.ServicerContext) -> str | None:
        """Authorize an Admin RPC call.

        Returns ``None`` if authorized, or an error detail message to reject with
        ``PERMISSION_DENIED``.
        """
        if self._admin_api_key is not None:
            supplied = _extract_admin_api_key_from_context(context)
            if supplied is None or not hmac.compare_digest(supplied, self._admin_api_key):
                return (
                    "Admin RPC authentication failed: missing or invalid "
                    f"{_ADMIN_API_KEY_HEADER!r} / Bearer API key"
                )
            return None
        if self._allow_unauthenticated_unix_admin:
            return None
        return (
            "Admin RPC requires authentication on this binding: configure "
            "admin_api_key or TLLM_ENGINE_GRPC_ADMIN_API_KEY (or bind a unix: socket "
            "inside a private 0700 directory)"
        )

    def _memory_report_fits_outbound(self, report_info: ProtoMessage) -> bool:
        """Check whether an inline ``MemoryReportInfo`` fits inline and outbound RPC limits."""
        raw_bytes = sum(len(s.encode("utf-8")) for s in report_info.reports_json)
        if raw_bytes > self._max_inline_memory_report_bytes:
            return False
        if self._max_send_message_bytes is not None:
            candidate = pb.control_pb2.AdminResponse(message="ok", memory_report=report_info)
            headroom = min(1024, max(64, self._max_send_message_bytes // 16))
            max_wire = max(1, self._max_send_message_bytes - headroom)
            if int(candidate.ByteSize()) > max_wire:
                return False
        return True

    def _spill_memory_report_to_blob(self, reports_json: list[str]) -> ProtoMessage:
        combined = ("[" + ",".join(reports_json) + "]").encode("utf-8")
        blob_store = self._session.blob_store
        ephemeral_sid = blob_store.alloc_ephemeral_session_id()
        loc = blob_store.put_blob(ephemeral_sid, combined)
        return pb.control_pb2.MemoryReportInfo(
            blob=loc,
            blob_session_id=ephemeral_sid,
            blob_ttl_ms=blob_store.blob_ttl_ms,
        )

    async def Admin(self, request: ProtoMessage, context: grpc.aio.ServicerContext) -> ProtoMessage:
        cmd_name = request.WhichOneof("command")
        if cmd_name is None:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, "AdminRequest.command must be set"
            )
            return pb.control_pb2.AdminResponse()

        cap_field = _ADMIN_COMMAND_TO_CAP_FIELD.get(cmd_name)
        cap_admin = self._session.capabilities.admin
        if cap_field is None or not getattr(cap_admin, cap_field, False):
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                f"Admin command {cmd_name!r} is not declared in CAP-19",
            )
            return pb.control_pb2.AdminResponse()

        auth_err = self._authorize_admin(context)
        if auth_err is not None:
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, auth_err)
            return pb.control_pb2.AdminResponse()

        executor = getattr(self._llm, "_executor", None)

        try:
            if cmd_name == "start_profile":
                fn = self._find_backend_method("start_profile", executor)
                if fn is None:
                    await context.abort(grpc.StatusCode.UNIMPLEMENTED, "start_profile unavailable")
                    return pb.control_pb2.AdminResponse()
                cmd = request.start_profile
                output_dir: str | None = None
                if cmd.HasField("output_dir"):
                    resolved_dir, dir_err = _validate_contained_directory(
                        cmd.output_dir,
                        self._allowed_profile_dir,
                        field_label="start_profile.output_dir",
                        config_label="allowed_profile_dir",
                        resolve_relative_under_root=True,
                    )
                    if dir_err is not None:
                        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, dir_err)
                        return pb.control_pb2.AdminResponse()
                    output_dir = resolved_dir
                await _maybe_call(
                    fn,
                    output_dir=output_dir,
                    num_steps=int(cmd.num_steps) if cmd.HasField("num_steps") else None,
                    start_step=int(cmd.start_step),
                    activities=list(cmd.activities) or None,
                )
                return pb.control_pb2.AdminResponse(message="ok")

            if cmd_name == "stop_profile":
                fn = self._find_backend_method("stop_profile", executor)
                if fn is None:
                    await context.abort(grpc.StatusCode.UNIMPLEMENTED, "stop_profile unavailable")
                    return pb.control_pb2.AdminResponse()
                await _maybe_call(fn)
                return pb.control_pb2.AdminResponse(message="ok")

            if cmd_name == "sleep":
                return await self._dispatch_sleep_or_wakeup(
                    executor=executor,
                    tags_list=list(request.sleep.tags),
                    primary_method="release",
                    llm_method="sleep",
                    exec_async_method="sleep_async",
                    exec_sync_method="sleep",
                    unavailable_msg="sleep unavailable",
                    context=context,
                )

            if cmd_name == "wakeup":
                return await self._dispatch_sleep_or_wakeup(
                    executor=executor,
                    tags_list=list(request.wakeup.tags),
                    primary_method="resume",
                    llm_method="wakeup",
                    exec_async_method="wakeup_async",
                    exec_sync_method="wakeup",
                    unavailable_msg="wakeup unavailable",
                    context=context,
                )

            if cmd_name == "update_weights":
                cmd = request.update_weights
                weights_arg = None if cmd.finalize else dict(cmd.weights)
                fn = self._find_backend_method("update_weights", executor)
                if fn is not None:
                    await _maybe_call(fn, weights_arg)
                    return pb.control_pb2.AdminResponse(message="ok")
                rpc_fn = self._find_collective_rpc(executor)
                if rpc_fn is not None:
                    await _maybe_call(rpc_fn, "update_weights", args=(weights_arg,))
                    return pb.control_pb2.AdminResponse(message="ok")
                await context.abort(grpc.StatusCode.UNIMPLEMENTED, "update_weights unavailable")
                return pb.control_pb2.AdminResponse()

            if cmd_name == "reset_prefix_cache":
                fn = self._find_backend_method("reset_prefix_cache", executor)
                if fn is not None:
                    await _maybe_call(fn)
                    return pb.control_pb2.AdminResponse(message="ok")
                rpc_fn = self._find_collective_rpc(executor)
                if rpc_fn is not None:
                    await _maybe_call(rpc_fn, "reset_prefix_cache")
                    return pb.control_pb2.AdminResponse(message="ok")
                await context.abort(grpc.StatusCode.UNIMPLEMENTED, "reset_prefix_cache unavailable")
                return pb.control_pb2.AdminResponse()

            if cmd_name == "truncate_kv":
                entries: list[tuple[list[int], int]] = []
                for idx, entry in enumerate(request.truncate_kv.entries):
                    prefix = [int(t) for t in entry.prefix_tokens]
                    keep = int(entry.num_tokens_to_keep)
                    if keep < 0 or keep > len(prefix):
                        await context.abort(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            f"truncate_kv.entries[{idx}]: num_tokens_to_keep={keep} "
                            f"out of range [0, {len(prefix)}]",
                        )
                        return pb.control_pb2.AdminResponse()
                    entries.append((prefix, keep))

                fn = self._find_backend_method("truncate_kv_cache", executor)
                if fn is not None:
                    await _maybe_call(fn, entries)
                    return pb.control_pb2.AdminResponse(message="ok")

                rg_queue = getattr(executor, "resource_governor_queue", None)
                if rg_queue is not None and callable(getattr(rg_queue, "put", None)):
                    from tensorrt_llm.executor.request import TruncateKVCacheRequest

                    def _enqueue_truncations() -> None:
                        for prefix, keep in entries:
                            rg_queue.put(
                                TruncateKVCacheRequest(
                                    messages_to_retain=list(prefix[:keep]),
                                    messages=list(prefix),
                                )
                            )

                    await asyncio.to_thread(_enqueue_truncations)
                    return pb.control_pb2.AdminResponse(message="ok")

                await context.abort(grpc.StatusCode.UNIMPLEMENTED, "truncate_kv_cache unavailable")
                return pb.control_pb2.AdminResponse()

            if cmd_name == "get_memory_status":
                sleep_enabled = _sleep_config_enabled(getattr(self._llm, "args", None))
                fn = self._find_backend_method("get_memory_status", executor)
                if fn is None or not sleep_enabled:
                    await context.abort(
                        grpc.StatusCode.UNIMPLEMENTED, "get_memory_status unavailable"
                    )
                    return pb.control_pb2.AdminResponse()
                raw = await _maybe_call(fn)
                mem_info = self._convert_runtime_memory_status(raw)
                self._runtime_parked_tags = set(str(t) for t in mem_info.parked_tags)
                self._runtime_parked = int(mem_info.state) in (
                    pb.control_pb2.RUNTIME_MEMORY_STATE_PARKING,
                    pb.control_pb2.RUNTIME_MEMORY_STATE_PARKED,
                    pb.control_pb2.RUNTIME_MEMORY_STATE_WAKING,
                ) or bool(self._runtime_parked_tags)
                return pb.control_pb2.AdminResponse(message="ok", memory_status=mem_info)

            if cmd_name == "get_memory_report":
                fn = self._find_backend_method("get_memory_report", executor)
                if fn is None:
                    await context.abort(
                        grpc.StatusCode.UNIMPLEMENTED, "get_memory_report unavailable"
                    )
                    return pb.control_pb2.AdminResponse()
                raw = await _maybe_call(fn)
                if isinstance(raw, pb.control_pb2.MemoryReportInfo):
                    if raw.HasField("blob") or self._memory_report_fits_outbound(raw):
                        return pb.control_pb2.AdminResponse(message="ok", memory_report=raw)
                    report_info = self._spill_memory_report_to_blob(list(raw.reports_json))
                    return pb.control_pb2.AdminResponse(message="ok", memory_report=report_info)

                if isinstance(raw, (list, tuple)):
                    reports_list = list(raw)
                elif raw is None:
                    reports_list = []
                else:
                    reports_list = [raw]

                reports_json: list[str] = []
                for item in reports_list:
                    if isinstance(item, str):
                        s = item
                    else:
                        s = json.dumps(item, separators=(",", ":"), default=str)
                    reports_json.append(s)

                candidate_info = pb.control_pb2.MemoryReportInfo(reports_json=reports_json)
                if self._memory_report_fits_outbound(candidate_info):
                    report_info = candidate_info
                else:
                    report_info = self._spill_memory_report_to_blob(reports_json)
                return pb.control_pb2.AdminResponse(message="ok", memory_report=report_info)
        except grpc.aio.AbortError:
            raise
        except BlobQuotaExceededError as exc:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
            return pb.control_pb2.AdminResponse()
        except Exception as exc:
            await context.abort(grpc.StatusCode.INTERNAL, f"Admin.{cmd_name} failed: {exc}")
            return pb.control_pb2.AdminResponse()

        await context.abort(grpc.StatusCode.UNIMPLEMENTED, f"unhandled Admin command {cmd_name!r}")
        return pb.control_pb2.AdminResponse()


__all__ = [
    "ControlServiceServicer",
    "LoraConflictError",
    "LoraRegistry",
]
