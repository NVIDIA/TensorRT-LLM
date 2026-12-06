# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ControlService gRPC servicer (all 13 RPCs: CTL-01..CTL-10, CTL-14) and LoRA registry."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable

import grpc
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec

from .capabilities import _normalize_optional_dir, _validate_contained_directory
from .health import EngineHealthServicer
from .session_servicer import SessionServiceServicer

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_SECONDS = 30.0
_DEFAULT_ITER_STATS_BUFFER = 1000
_DEFAULT_KV_EVENTS_BUFFER = 4096
# Inline threshold for Admin.GetMemoryReport before falling back to BlobStore (4 MiB).
_MAX_INLINE_MEMORY_REPORT_BYTES = 4 * 1024 * 1024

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
        compare_path = path
        if self._allowed_lora_dir is not None:
            resolved_path, dir_err = _validate_contained_directory(
                path,
                self._allowed_lora_dir,
                field_label="adapter.path",
                config_label="allowed_lora_dir",
            )
            if dir_err is None and resolved_path is not None:
                compare_path = resolved_path
        elif path and "\x00" not in path:
            compare_path = os.path.realpath(path)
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
        if not path:
            raise ValueError("adapter.path must be non-empty")
        if "\x00" in path:
            raise ValueError("adapter.path must not contain NUL bytes")
        if self._allowed_lora_dir is not None:
            resolved_path, dir_err = _validate_contained_directory(
                path,
                self._allowed_lora_dir,
                field_label="adapter.path",
                config_label="allowed_lora_dir",
            )
            if dir_err is not None:
                raise ValueError(dir_err)
            assert resolved_path is not None
            path = resolved_path
        else:
            path = os.path.realpath(path)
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
            if self._max_loras > 0 and len(self._loaded) >= self._max_loras:
                raise OverflowError(f"max_loras ({self._max_loras}) reached")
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


def _convert_iteration_stat(raw: object) -> ProtoMessage:
    """Convert either a native dict/object or an already-built ``stats_pb2.IterationStats``."""
    if isinstance(raw, pb.stats_pb2.IterationStats):
        return raw
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        return pb.stats_pb2.IterationStats(iter=int(getattr(raw, "iter", 0) or 0))

    msg = pb.stats_pb2.IterationStats(
        iter=int(raw.get("iter", 0) or 0),
        timestamp_ns=int(raw.get("timestamp_ns", time.monotonic_ns()) or 0),
        wall_time_unix_ms=int(raw.get("wall_time_unix_ms", 0) or 0),
        iter_latency_ms=float(raw.get("iterLatencyMS", raw.get("iter_latency_ms", 0.0)) or 0.0),
        new_active_requests_queue_latency_ms=float(
            raw.get(
                "newActiveRequestsQueueLatencyMS",
                raw.get("new_active_requests_queue_latency_ms", 0.0),
            )
            or 0.0
        ),
        num_new_active_requests=int(
            raw.get("numNewActiveRequests", raw.get("num_new_active_requests", 0)) or 0
        ),
        num_active_requests=int(
            raw.get("numActiveRequests", raw.get("num_active_requests", 0)) or 0
        ),
        num_queued_requests=int(
            raw.get("numQueuedRequests", raw.get("num_queued_requests", 0)) or 0
        ),
        num_completed_requests=int(
            raw.get("numCompletedRequests", raw.get("num_completed_requests", 0)) or 0
        ),
        max_num_active_requests=int(
            raw.get("maxNumActiveRequests", raw.get("max_num_active_requests", 0)) or 0
        ),
        max_batch_size_static=int(
            raw.get("maxBatchSizeStatic", raw.get("max_batch_size_static", 0)) or 0
        ),
        max_batch_size_tuner_recommended=int(
            raw.get(
                "maxBatchSizeTunerRecommended",
                raw.get("max_batch_size_tuner_recommended", 0),
            )
            or 0
        ),
        max_batch_size_runtime=int(
            raw.get("maxBatchSizeRuntime", raw.get("max_batch_size_runtime", 0)) or 0
        ),
        max_num_tokens_static=int(
            raw.get("maxNumTokensStatic", raw.get("max_num_tokens_static", 0)) or 0
        ),
        max_num_tokens_tuner_recommended=int(
            raw.get(
                "maxNumTokensTunerRecommended",
                raw.get("max_num_tokens_tuner_recommended", 0),
            )
            or 0
        ),
        max_num_tokens_runtime=int(
            raw.get("maxNumTokensRuntime", raw.get("max_num_tokens_runtime", 0)) or 0
        ),
        gpu_mem_usage_bytes=int(raw.get("gpuMemUsage", raw.get("gpu_mem_usage_bytes", 0)) or 0),
        cpu_mem_usage_bytes=int(raw.get("cpuMemUsage", raw.get("cpu_mem_usage_bytes", 0)) or 0),
        pinned_mem_usage_bytes=int(
            raw.get("pinnedMemUsage", raw.get("pinned_mem_usage_bytes", 0)) or 0
        ),
    )

    kv_raw = raw.get("kvCacheStats") or raw.get("kv")
    if isinstance(kv_raw, dict):
        msg.kv.CopyFrom(
            pb.stats_pb2.KvCacheStats(
                max_num_blocks=int(
                    kv_raw.get("maxNumBlocks", kv_raw.get("max_num_blocks", 0)) or 0
                ),
                free_num_blocks=int(
                    kv_raw.get("freeNumBlocks", kv_raw.get("free_num_blocks", 0)) or 0
                ),
                used_num_blocks=int(
                    kv_raw.get("usedNumBlocks", kv_raw.get("used_num_blocks", 0)) or 0
                ),
                tokens_per_block=int(
                    kv_raw.get("tokensPerBlock", kv_raw.get("tokens_per_block", 0)) or 0
                ),
                alloc_total_blocks=int(
                    kv_raw.get("allocTotalBlocks", kv_raw.get("alloc_total_blocks", 0)) or 0
                ),
                alloc_new_blocks=int(
                    kv_raw.get("allocNewBlocks", kv_raw.get("alloc_new_blocks", 0)) or 0
                ),
                reused_blocks=int(kv_raw.get("reusedBlocks", kv_raw.get("reused_blocks", 0)) or 0),
                missed_blocks=int(kv_raw.get("missedBlocks", kv_raw.get("missed_blocks", 0)) or 0),
                cache_hit_rate=float(
                    kv_raw.get("cacheHitRate", kv_raw.get("cache_hit_rate", 0.0)) or 0.0
                ),
            )
        )

    ifb_raw = raw.get("inflightBatchingStats") or raw.get("inflight_batching")
    if isinstance(ifb_raw, dict):
        msg.inflight_batching.CopyFrom(
            pb.stats_pb2.InflightBatchingStats(
                num_scheduled_requests=int(
                    ifb_raw.get("numScheduledRequests", ifb_raw.get("num_scheduled_requests", 0))
                    or 0
                ),
                num_context_requests=int(
                    ifb_raw.get("numContextRequests", ifb_raw.get("num_context_requests", 0)) or 0
                ),
                num_gen_requests=int(
                    ifb_raw.get("numGenRequests", ifb_raw.get("num_gen_requests", 0)) or 0
                ),
                num_paused_requests=int(
                    ifb_raw.get("numPausedRequests", ifb_raw.get("num_paused_requests", 0)) or 0
                ),
                num_ctx_tokens=int(
                    ifb_raw.get("numCtxTokens", ifb_raw.get("num_ctx_tokens", 0)) or 0
                ),
                micro_batch_id=int(
                    ifb_raw.get("microBatchId", ifb_raw.get("micro_batch_id", 0)) or 0
                ),
                avg_num_decoded_tokens_per_iter=float(
                    ifb_raw.get(
                        "avgNumDecodedTokensPerIter",
                        ifb_raw.get("avg_num_decoded_tokens_per_iter", 0.0),
                    )
                    or 0.0
                ),
            )
        )

    spec_raw = raw.get("specDecodingStats") or raw.get("spec_decoding")
    if isinstance(spec_raw, dict):
        msg.spec_decoding.CopyFrom(
            pb.stats_pb2.IterSpecDecodingStats(
                num_draft_tokens=int(
                    spec_raw.get("numDraftTokens", spec_raw.get("num_draft_tokens", 0)) or 0
                ),
                num_accepted_tokens=int(
                    spec_raw.get("numAcceptedTokens", spec_raw.get("num_accepted_tokens", 0)) or 0
                ),
                num_requests_with_draft_tokens=int(
                    spec_raw.get(
                        "numRequestsWithDraftTokens",
                        spec_raw.get("num_requests_with_draft_tokens", 0),
                    )
                    or 0
                ),
                acceptance_length=float(
                    spec_raw.get("acceptanceLength", spec_raw.get("acceptance_length", 0.0)) or 0.0
                ),
                iter_latency_ms=float(
                    spec_raw.get("iterLatencyMS", spec_raw.get("iter_latency_ms", 0.0)) or 0.0
                ),
                draft_overhead=float(
                    spec_raw.get("draftOverhead", spec_raw.get("draft_overhead", 0.0)) or 0.0
                ),
            )
        )

    if raw.get("hostStepTimeMS") is not None or raw.get("host_step_ms") is not None:
        msg.host_step_ms = float(raw.get("hostStepTimeMS", raw.get("host_step_ms")))
    if raw.get("prevDeviceStepTimeMS") is not None or raw.get("prev_device_step_ms") is not None:
        msg.prev_device_step_ms = float(
            raw.get("prevDeviceStepTimeMS", raw.get("prev_device_step_ms"))
        )
    if raw.get("gpuForwardTimeMS") is not None or raw.get("gpu_forward_ms") is not None:
        msg.gpu_forward_ms = float(raw.get("gpuForwardTimeMS", raw.get("gpu_forward_ms")))
    if raw.get("rank") is not None:
        msg.rank = int(raw["rank"])

    sched_mode = str(raw.get("schedulerMode", raw.get("scheduler_mode", "")) or "").lower()
    if "non" in sched_mode:
        msg.scheduler_mode = pb.stats_pb2.SCHEDULER_MODE_NON_OVERLAP
    elif "overlap" in sched_mode:
        msg.scheduler_mode = pb.stats_pb2.SCHEDULER_MODE_OVERLAP

    for rs in raw.get("requestStats", raw.get("request_stats", ())) or ():
        if isinstance(rs, pb.stats_pb2.RequestIterationStats):
            msg.request_stats.append(rs)
        elif isinstance(rs, dict):
            stage_raw = rs.get("stage", 0)
            stage = (
                int(stage_raw)
                if isinstance(stage_raw, int)
                else _REQUEST_STAGE_STR_TO_ENUM.get(str(stage_raw).lower(), 0)
            )
            msg.request_stats.add(
                engine_request_id=int(rs.get("id", rs.get("engine_request_id", 0)) or 0),
                stage=stage,
                context_prefill_position=int(
                    rs.get("contextPrefillPosition", rs.get("context_prefill_position", 0)) or 0
                ),
                num_generated_tokens=int(
                    rs.get("numGeneratedTokens", rs.get("num_generated_tokens", 0)) or 0
                ),
                avg_decoded_tokens_per_iter=float(
                    rs.get("avgDecodedTokensPerIter", rs.get("avg_decoded_tokens_per_iter", 0.0))
                    or 0.0
                ),
                scheduled=bool(rs.get("scheduled", False)),
                paused=bool(rs.get("paused", False)),
            )

    return msg


def _convert_kv_event(raw: object, fallback_id: int) -> ProtoMessage:
    """Convert native KVCacheEvent dict/object or pass through ``stats_pb2.KvEvent``."""
    if isinstance(raw, pb.stats_pb2.KvEvent):
        return raw
    if not isinstance(raw, dict):
        return pb.stats_pb2.KvEvent(event_id=fallback_id)

    event_id = int(raw.get("event_id", fallback_id) or fallback_id)
    ev = pb.stats_pb2.KvEvent(
        event_id=event_id,
        window_size=int(raw.get("window_size", 0) or 0),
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
        ev.hash_algo = str(raw["hash_algo"])

    data = raw.get("data") or {}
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
            stored.parent_hash = int(data["parent_hash"]) & 0xFFFFFFFFFFFFFFFF
        for blk in data.get("blocks") or ():
            sb = stored.blocks.add(
                block_hash=int(blk.get("block_hash", 0)) & 0xFFFFFFFFFFFFFFFF,
                cache_level=int(blk.get("cache_level", 0) or 0),
                priority=int(blk.get("priority", 0) or 0),
            )
            if blk.get("lora_id") is not None:
                sb.lora_id = int(blk["lora_id"])
            if blk.get("cache_salt") is not None:
                sb.cache_salt = str(blk["cache_salt"])
            for tok in blk.get("tokens") or ():
                if isinstance(tok, dict):
                    sb.tokens.add(
                        token_id=int(tok.get("token_id", 0)),
                        token_extra_id=int(tok.get("token_extra_id", 0) or 0),
                    )
                else:
                    sb.tokens.add(token_id=int(tok))
            for mk in blk.get("mm_keys") or ():
                h_raw = mk.get("hash", b"")
                if isinstance(h_raw, str):
                    try:
                        h_bytes = bytes.fromhex(h_raw)
                    except ValueError:
                        h_bytes = h_raw.encode("utf-8")
                else:
                    h_bytes = bytes(h_raw or b"")
                mm_k = sb.mm_keys.add(
                    hash=h_bytes,
                    start_offset=int(mk.get("start_offset", 0) or 0),
                )
                if mk.get("uuid") is not None:
                    mm_k.uuid = str(mk["uuid"])
        ev.stored.CopyFrom(stored)
    elif etype == "removed":
        ev.kind = pb.stats_pb2.KV_EVENT_KIND_REMOVED
        ev.removed.CopyFrom(
            pb.stats_pb2.KvEventRemoved(
                block_hashes=[int(h) & 0xFFFFFFFFFFFFFFFF for h in (data.get("block_hashes") or ())]
            )
        )
    elif etype == "updated":
        ev.kind = pb.stats_pb2.KV_EVENT_KIND_UPDATED
        upd = pb.stats_pb2.KvEventUpdated(
            block_hash=int(data.get("block_hash", 0)) & 0xFFFFFFFFFFFFFFFF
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

        caps = session_servicer.capabilities
        iter_max = (
            int(caps.metrics.iteration_stats_max)
            if caps.HasField("metrics") and caps.metrics.iteration_stats_max > 0
            else _DEFAULT_ITER_STATS_BUFFER
        )
        self._iter_stats_ring: deque[object] = deque(maxlen=iter_max)
        self._kv_events_ring: deque[ProtoMessage] = deque(maxlen=_DEFAULT_KV_EVENTS_BUFFER)
        self._kv_event_seq = 0
        # Monotonic truncation watermark: updated when backend reports truncated=True or
        # when the ring evicts an event. Each consumer (SubscribeKvEvents / GetKvEvents)
        # tracks its own cursor independently against this watermark and ring[0].event_id.
        self._kv_events_truncated_at_seq = 0
        self._kv_events_pull_cursor = 0
        self._kv_events_pull_trunc_seen = 0
        self._kv_events_cond = asyncio.Condition()
        self._probe_future: asyncio.Future[ProtoMessage] | None = None

    @property
    def capabilities(self) -> ProtoMessage:
        return self._session.capabilities

    def record_iteration_stat(self, stat: object) -> ProtoMessage | None:
        """Append one IterationStats entry into the ring buffer; convert eagerly only if subscribed."""
        if self._session.has_iter_stats_subscriber():
            pb_stat = _convert_iteration_stat(stat)
            self._iter_stats_ring.append(pb_stat)
            self._session.push_iteration_stats(pb_stat)
            return pb_stat
        self._iter_stats_ring.append(stat)
        return None

    async def publish_kv_events(self, events: list[object], *, truncated: bool = False) -> None:
        """Publish KV events into the append-only ring buffer and wake active subscribers."""
        async with self._kv_events_cond:
            for raw in events:
                self._kv_event_seq += 1
                pb_ev = _convert_kv_event(raw, self._kv_event_seq)
                if len(self._kv_events_ring) == self._kv_events_ring.maxlen:
                    self._kv_events_truncated_at_seq = max(
                        self._kv_events_truncated_at_seq,
                        int(self._kv_events_ring[0].event_id),
                    )
                self._kv_events_ring.append(pb_ev)
            if truncated:
                self._kv_events_truncated_at_seq = max(
                    self._kv_events_truncated_at_seq,
                    self._kv_event_seq,
                )
            self._kv_events_cond.notify_all()

    def _current_capabilities_with_loras(self) -> ProtoMessage:
        caps = pb.capabilities_pb2.Capabilities()
        caps.CopyFrom(self._session.capabilities)
        if self._lora_registry is not None and caps.HasField("lora"):
            del caps.lora.loaded[:]
            caps.lora.loaded.extend(self._lora_registry.list_adapters())
        # Refresh CAP-15 rendezvous dynamically if transceiver became ready after startup.
        if (
            caps.HasField("disagg")
            and bool(caps.disagg.transfer_backend)
            and not caps.disagg.rendezvous
        ):
            try:
                executor = getattr(self._llm, "_executor", None)
                getter = getattr(executor, "get_disaggregated_params", None)
                dparams = getter() if callable(getter) else {}
                raw_eps = dparams.get("ctx_info_endpoint") if isinstance(dparams, dict) else None
                if isinstance(raw_eps, str):
                    raw_eps = [raw_eps]
                ctx_dp_rank = dparams.get("ctx_dp_rank") if isinstance(dparams, dict) else None
                for ep_str in raw_eps or ():
                    if ep_str:
                        t_msg = caps.disagg.rendezvous.add(endpoint=str(ep_str))
                        if ctx_dp_rank is not None:
                            t_msg.attention_dp_rank = int(ctx_dp_rank)
                if caps.disagg.rendezvous:
                    del self._session.capabilities.disagg.rendezvous[:]
                    self._session.capabilities.disagg.rendezvous.extend(caps.disagg.rendezvous)
            except Exception:
                pass
        return caps

    def _engine_is_healthy(self) -> bool:
        if self._session.is_engine_dead:
            return False
        check = getattr(self._llm, "_check_health", None)
        if callable(check):
            try:
                return bool(check())
            except Exception:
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

    # ---- CTL-01 GetInfo ----

    async def GetInfo(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        del request, context
        startup = dict(self._startup_metrics_ms)
        llm_startup = getattr(self._llm, "startup_metrics", None)
        if isinstance(llm_startup, dict):
            for k, v in llm_startup.items():
                try:
                    startup[str(k)] = float(v)
                except (TypeError, ValueError):
                    pass

        resp = pb.control_pb2.GetInfoResponse(
            capabilities=self._current_capabilities_with_loras(),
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

    # ---- CTL-02 Health ----

    async def Health(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        del context
        checks: list[ProtoMessage] = []
        engine_ok = self._engine_is_healthy()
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

        probe_ok = True
        if request.probe and engine_ok and not self._session.is_draining:
            probe_item = await self._run_shared_probe()
            checks.append(probe_item)
            probe_ok = probe_item.ok

        if self._session.is_engine_dead:
            state = pb.control_pb2.HEALTH_STATE_DEAD
        elif not engine_ok:
            state = pb.control_pb2.HEALTH_STATE_NOT_SERVING
        elif self._session.is_draining:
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

        return pb.control_pb2.HealthResponse(
            state=state,
            checks=checks,
            active_handoffs=self._session.disagg_counters.active_handoffs,
        )

    async def _run_shared_probe(self) -> ProtoMessage:
        fut = self._probe_future
        if fut is None or fut.done():
            fut = asyncio.ensure_future(self._execute_probe())
            self._probe_future = fut
        return await asyncio.shield(fut)

    async def _execute_probe(self) -> ProtoMessage:
        handle = None
        try:
            from .request_mapper import MappedSamplingParams

            try:
                from tensorrt_llm.sampling_params import SamplingParams

                sp: object = SamplingParams(max_tokens=1, temperature=0.0)
            except Exception:
                sp = MappedSamplingParams(max_tokens=1, temperature=0.0)

            handle = self._llm.generate_async(  # type: ignore[attr-defined]
                {"prompt_token_ids": [1]},
                sampling_params=sp,
                streaming=False,
            )
            aresult = getattr(handle, "aresult", None)
            if callable(aresult):
                await asyncio.wait_for(aresult(), timeout=_PROBE_TIMEOUT_SECONDS)
            else:

                async def _drain() -> None:
                    async for res in handle:  # type: ignore[union-attr]
                        if getattr(res, "error", None):
                            raise RuntimeError(str(res.error))
                        if getattr(res, "finished", False):
                            return

                await asyncio.wait_for(_drain(), timeout=_PROBE_TIMEOUT_SECONDS)
            return pb.control_pb2.HealthCheckItem(
                name="inference_probe",
                ok=True,
                message="ok",
            )
        except Exception as exc:
            if handle is not None and callable(getattr(handle, "abort", None)):
                try:
                    handle.abort()
                except Exception:
                    pass
            return pb.control_pb2.HealthCheckItem(
                name="inference_probe",
                ok=False,
                message=str(exc),
            )

    # ---- CTL-03 GetLoad (with v1.1 P-2 sampled_at_unix_nanos) ----

    async def GetLoad(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        del request, context
        now_unix_ns = time.time_ns()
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

        sampled_at = int(
            snapshot.get("timestampUnixNanos")
            or snapshot.get("sampled_at_unix_nanos")
            or now_unix_ns
        )
        inflight = self._session.total_inflight_handles()
        running = int(
            snapshot.get("runningRequests", snapshot.get("running_requests", inflight)) or 0
        )
        queued = int(snapshot.get("queuedRequests", snapshot.get("queued_requests", 0)) or 0)
        used_blocks = int(snapshot.get("usedKvBlocks", snapshot.get("kv_blocks_used", 0)) or 0)
        total_blocks = int(
            snapshot.get(
                "totalKvBlocks",
                snapshot.get("kv_blocks_total", self._session.capabilities.kv.total_blocks),
            )
            or 0
        )
        host_used = int(
            snapshot.get("hostUsedKvBlocks", snapshot.get("kv_blocks_host_used", 0)) or 0
        )
        host_total = int(
            snapshot.get(
                "hostTotalKvBlocks",
                snapshot.get("kv_blocks_host_total", self._session.capabilities.kv.host_blocks),
            )
            or 0
        )

        load = pb.control_pb2.LoadInfo(
            running_requests=running,
            queued_requests=queued,
            inflight_handles=inflight,
            kv_blocks_used=used_blocks,
            kv_blocks_total=total_blocks,
            kv_blocks_host_used=host_used,
            kv_blocks_host_total=host_total,
            running_tokens=int(
                snapshot.get("runningTokens", snapshot.get("running_tokens", 0)) or 0
            ),
            waiting_tokens=int(
                snapshot.get("waitingTokens", snapshot.get("waiting_tokens", 0)) or 0
            ),
            prefill_batch_size=int(
                snapshot.get("prefillBatchSize", snapshot.get("prefill_batch_size", 0)) or 0
            ),
            decode_batch_size=int(
                snapshot.get("decodeBatchSize", snapshot.get("decode_batch_size", 0)) or 0
            ),
            dropped_rows=self._session.dropped_rows,
            sampled_at_unix_nanos=sampled_at,
        )

        # Populate per_dp_rank (with v1.1 P-2 per-rank sampled_at_unix_nanos).
        ranks_raw = snapshot.get("ranks", snapshot.get("per_dp_rank", ())) or ()
        if isinstance(ranks_raw, (list, tuple)):
            for rk in ranks_raw:
                if not isinstance(rk, dict):
                    continue
                rk_ts = int(
                    rk.get("timestampUnixNanos") or rk.get("sampled_at_unix_nanos") or sampled_at
                )
                load.per_dp_rank.add(
                    dp_rank=int(rk.get("rank", rk.get("dp_rank", 0)) or 0),
                    running_requests=int(
                        rk.get("runningRequests", rk.get("running_requests", 0)) or 0
                    ),
                    queued_requests=int(
                        rk.get("queuedRequests", rk.get("queued_requests", 0)) or 0
                    ),
                    kv_blocks_used=int(rk.get("usedKvBlocks", rk.get("kv_blocks_used", 0)) or 0),
                    kv_blocks_total=int(rk.get("totalKvBlocks", rk.get("kv_blocks_total", 0)) or 0),
                    running_tokens=int(rk.get("runningTokens", rk.get("running_tokens", 0)) or 0),
                    waiting_tokens=int(rk.get("waitingTokens", rk.get("waiting_tokens", 0)) or 0),
                    sampled_at_unix_nanos=rk_ts,
                )

        dc = self._session.disagg_counters
        if self._session.capabilities.disagg.transfer_backend or (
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
        max_blocks = int(cap_dict.get("maxNumBlocks", cap_kv.total_blocks) or 0)
        tokens_per_block = int(cap_dict.get("tokensPerBlock", cap_kv.tokens_per_block) or 0)
        max_tokens = int(cap_dict.get("maxNumTokens", max_blocks * tokens_per_block) or 0)
        host_blocks = int(cap_dict.get("hostMaxNumBlocks", cap_kv.host_blocks) or 0)
        return pb.control_pb2.KvCapacityResponse(
            max_blocks=max_blocks,
            tokens_per_block=tokens_per_block,
            max_tokens=max_tokens,
            host_blocks=host_blocks,
        )

    # ---- CTL-05 GetIterationStats ----

    async def GetIterationStats(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        del context
        if not self._session.capabilities.metrics.iteration_stats:
            return pb.control_pb2.GetIterationStatsResponse()

        # Drain fresh stats from llm.get_stats if available.
        getter = getattr(self._llm, "get_stats", None)
        if callable(getter):
            try:
                raw_list = await _maybe_call(getter, 0)
                if raw_list and isinstance(raw_list, (list, tuple)):
                    for item in raw_list:
                        self._iter_stats_ring.append(item)
            except Exception as exc:
                logger.debug("llm.get_stats poll skipped: %s", exc)

        items: list[ProtoMessage] = []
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

        # Pull any queued events from the backend first.
        await self._poll_backend_kv_events()

        last_sent_id = int(request.from_event_id) if request.HasField("from_event_id") else None
        trunc_seen_seq = 0
        first_iter = True
        while not context.cancelled():
            async with self._kv_events_cond:
                ring_oldest = (
                    int(self._kv_events_ring[0].event_id) if self._kv_events_ring else None
                )
                if last_sent_id is None and first_iter:
                    pending = list(self._kv_events_ring)
                    gap_truncated = (
                        ring_oldest is not None and ring_oldest > 1
                    ) or self._kv_events_truncated_at_seq > trunc_seen_seq
                elif last_sent_id is None:
                    pending = []
                    gap_truncated = self._kv_events_truncated_at_seq > trunc_seen_seq
                else:
                    pending = [e for e in self._kv_events_ring if e.event_id > last_sent_id]
                    gap_truncated = (
                        ring_oldest is not None and last_sent_id + 1 < ring_oldest
                    ) or self._kv_events_truncated_at_seq > max(trunc_seen_seq, last_sent_id)
                trunc = bool(gap_truncated)
                if pending:
                    last_sent_id = pending[-1].event_id
                    trunc_seen_seq = max(trunc_seen_seq, self._kv_events_truncated_at_seq)
                    first_iter = False
                else:
                    first_iter = False
                    if last_sent_id is None:
                        last_sent_id = self._kv_event_seq
                    if trunc:
                        trunc_seen_seq = max(trunc_seen_seq, self._kv_events_truncated_at_seq)
                    try:
                        async with asyncio.timeout(0.25):
                            await self._kv_events_cond.wait()
                    except TimeoutError:
                        pass
                    # Check backend again outside lock next loop.
                    pending = []
            if pending:
                yield pb.stats_pb2.KvEventBatch(events=pending, truncated=trunc)
            else:
                pulled = await self._poll_backend_kv_events()
                if not pulled and self._session.is_engine_dead:
                    return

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

        await self._poll_backend_kv_events()
        max_count = int(request.max_count)
        async with self._kv_events_cond:
            ring_oldest = int(self._kv_events_ring[0].event_id) if self._kv_events_ring else None
            unseen = [e for e in self._kv_events_ring if e.event_id > self._kv_events_pull_cursor]
            if max_count > 0:
                events = unseen[:max_count]
            else:
                events = unseen
            trunc = (ring_oldest is not None and self._kv_events_pull_cursor + 1 < ring_oldest) or (
                self._kv_events_truncated_at_seq
                > max(self._kv_events_pull_trunc_seen, self._kv_events_pull_cursor)
            )
            if events:
                self._kv_events_pull_cursor = int(events[-1].event_id)
            else:
                self._kv_events_pull_cursor = max(self._kv_events_pull_cursor, self._kv_event_seq)
            self._kv_events_pull_trunc_seen = max(
                self._kv_events_pull_trunc_seen, self._kv_events_truncated_at_seq
            )
        return pb.stats_pb2.KvEventBatch(events=events, truncated=bool(trunc))

    async def _poll_backend_kv_events(self) -> int:
        getter = getattr(self._llm, "get_kv_cache_events", None)
        if not callable(getter):
            return 0
        try:
            raw_events = await _maybe_call(getter, 0)
        except Exception:
            return 0
        if not raw_events or not isinstance(raw_events, (list, tuple)):
            return 0
        await self.publish_kv_events(list(raw_events))
        return len(raw_events)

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
        results = []
        status_map = {
            "released": pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED,
            "not_found": pb.control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND,
            "in_transfer": pb.control_pb2.RELEASE_HANDOFF_STATUS_IN_TRANSFER,
            "pending_cancelled": pb.control_pb2.RELEASE_HANDOFF_STATUS_PENDING_CANCELLED,
        }
        for item, st in zip(request.items, statuses or ()):  # type: ignore[arg-type]
            st_enum = (
                int(st)
                if isinstance(st, int)
                else status_map.get(
                    str(st).lower(), pb.control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND
                )
            )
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
            getattr(self._llm, "get_transceiver_state", None)
            or getattr(executor, "get_transceiver_state", None)
            or getattr(executor, "get_disaggregated_params", None)
        )
        if not callable(getter):
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "transceiver state is not exposed by this backend",
            )
            return pb.control_pb2.GetTransceiverStateResponse()

        raw = await _maybe_call(getter)
        if isinstance(raw, (bytes, bytearray)):
            state_bytes = bytes(raw)
        elif isinstance(raw, dict):
            state_bytes = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode("utf-8")
        else:
            state_bytes = bytes(raw or b"")  # type: ignore[arg-type]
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

        lora_path = ad.path
        effective_lora_dir = self._allowed_lora_dir or self._lora_registry.allowed_lora_dir
        if effective_lora_dir is not None:
            resolved_path, dir_err = _validate_contained_directory(
                lora_path,
                effective_lora_dir,
                field_label="adapter.path",
                config_label="allowed_lora_dir",
            )
            if dir_err is not None:
                await context.abort(grpc.StatusCode.INVALID_ARGUMENT, dir_err)
                return pb.control_pb2.LoraLoadResponse()
            assert resolved_path is not None
            lora_path = resolved_path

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

        executor = getattr(self._llm, "_executor", None)

        def _find_method(name: str) -> Callable[..., object] | None:
            fn = getattr(self._llm, name, None)
            if callable(fn):
                return fn
            fn = getattr(executor, name, None)
            return fn if callable(fn) else None

        try:
            if cmd_name == "start_profile":
                fn = _find_method("start_profile")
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
                fn = _find_method("stop_profile")
                if fn is None:
                    await context.abort(grpc.StatusCode.UNIMPLEMENTED, "stop_profile unavailable")
                    return pb.control_pb2.AdminResponse()
                await _maybe_call(fn)
                return pb.control_pb2.AdminResponse(message="ok")

            if cmd_name == "sleep":
                fn = _find_method("sleep")
                if fn is None:
                    await context.abort(grpc.StatusCode.UNIMPLEMENTED, "sleep unavailable")
                    return pb.control_pb2.AdminResponse()
                await _maybe_call(fn, list(request.sleep.tags) or None)
                return pb.control_pb2.AdminResponse(message="ok")

            if cmd_name == "wakeup":
                fn = _find_method("wakeup")
                if fn is None:
                    await context.abort(grpc.StatusCode.UNIMPLEMENTED, "wakeup unavailable")
                    return pb.control_pb2.AdminResponse()
                await _maybe_call(fn, list(request.wakeup.tags) or None)
                return pb.control_pb2.AdminResponse(message="ok")

            if cmd_name == "update_weights":
                fn = _find_method("update_weights")
                if fn is None:
                    await context.abort(grpc.StatusCode.UNIMPLEMENTED, "update_weights unavailable")
                    return pb.control_pb2.AdminResponse()
                cmd = request.update_weights
                weights_arg = None if cmd.finalize else dict(cmd.weights)
                await _maybe_call(fn, weights_arg)
                return pb.control_pb2.AdminResponse(message="ok")

            if cmd_name == "reset_prefix_cache":
                fn = _find_method("reset_prefix_cache")
                if fn is None:
                    await context.abort(
                        grpc.StatusCode.UNIMPLEMENTED, "reset_prefix_cache unavailable"
                    )
                    return pb.control_pb2.AdminResponse()
                await _maybe_call(fn)
                return pb.control_pb2.AdminResponse(message="ok")

            if cmd_name == "truncate_kv":
                fn = _find_method("truncate_kv_cache")
                if fn is None:
                    await context.abort(
                        grpc.StatusCode.UNIMPLEMENTED, "truncate_kv_cache unavailable"
                    )
                    return pb.control_pb2.AdminResponse()
                entries = [
                    (list(e.prefix_tokens), int(e.num_tokens_to_keep))
                    for e in request.truncate_kv.entries
                ]
                await _maybe_call(fn, entries)
                return pb.control_pb2.AdminResponse(message="ok")

            if cmd_name == "get_memory_status":
                fn = _find_method("get_memory_status")
                if fn is None:
                    await context.abort(
                        grpc.StatusCode.UNIMPLEMENTED, "get_memory_status unavailable"
                    )
                    return pb.control_pb2.AdminResponse()
                raw = await _maybe_call(fn)
                if isinstance(raw, pb.control_pb2.RuntimeMemoryStatusInfo):
                    mem_info = raw
                elif isinstance(raw, dict):
                    st_raw = raw.get("state", "running")
                    st_enum = (
                        int(st_raw)
                        if isinstance(st_raw, int)
                        else _MEMORY_STATE_STR_TO_ENUM.get(
                            str(st_raw).lower(), pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING
                        )
                    )
                    mem_info = pb.control_pb2.RuntimeMemoryStatusInfo(
                        state=st_enum,
                        parked_tags=sorted(str(t) for t in (raw.get("parked_tags") or ())),
                    )
                else:
                    st_raw = getattr(raw, "state", "running")
                    st_enum = (
                        int(st_raw)
                        if isinstance(st_raw, int)
                        else _MEMORY_STATE_STR_TO_ENUM.get(
                            str(st_raw).lower(), pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING
                        )
                    )
                    mem_info = pb.control_pb2.RuntimeMemoryStatusInfo(
                        state=st_enum,
                        parked_tags=sorted(
                            str(t) for t in (getattr(raw, "parked_tags", None) or ())
                        ),
                    )
                return pb.control_pb2.AdminResponse(message="ok", memory_status=mem_info)

            if cmd_name == "get_memory_report":
                fn = _find_method("get_memory_report")
                if fn is None:
                    await context.abort(
                        grpc.StatusCode.UNIMPLEMENTED, "get_memory_report unavailable"
                    )
                    return pb.control_pb2.AdminResponse()
                raw = await _maybe_call(fn)
                if isinstance(raw, pb.control_pb2.MemoryReportInfo):
                    return pb.control_pb2.AdminResponse(message="ok", memory_report=raw)

                if isinstance(raw, (list, tuple)):
                    reports_list = list(raw)
                elif raw is None:
                    reports_list = []
                else:
                    reports_list = [raw]

                reports_json: list[str] = []
                total_bytes = 0
                for item in reports_list:
                    if isinstance(item, str):
                        s = item
                    else:
                        s = json.dumps(item, separators=(",", ":"), default=str)
                    reports_json.append(s)
                    total_bytes += len(s.encode("utf-8"))

                if total_bytes <= self._max_inline_memory_report_bytes:
                    report_info = pb.control_pb2.MemoryReportInfo(reports_json=reports_json)
                else:
                    combined = ("[" + ",".join(reports_json) + "]").encode("utf-8")
                    blob_store = self._session.blob_store
                    ephemeral_sid = blob_store.alloc_ephemeral_session_id()
                    loc = blob_store.put_blob(ephemeral_sid, combined)
                    report_info = pb.control_pb2.MemoryReportInfo(
                        blob=loc,
                        blob_session_id=ephemeral_sid,
                        blob_ttl_ms=blob_store.blob_ttl_ms,
                    )
                return pb.control_pb2.AdminResponse(message="ok", memory_report=report_info)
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
