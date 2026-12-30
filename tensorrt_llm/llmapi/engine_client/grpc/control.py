# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Core ControlService and standard grpc.health.v1 async client for trtllm.engine.v1."""

from __future__ import annotations

import base64
import dataclasses
import datetime
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, cast

import grpc
from google.protobuf.message import Message as ProtoMessage
from grpc_health.v1 import health_pb2, health_pb2_grpc

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs
from tensorrt_llm.executor.zmq_wire.control_stats import kv_event_to_native

from .errors import EngineProtocolError
from .handoff import decode_disagg_extra, json_depth_exceeds

if TYPE_CHECKING:

    class _HealthStub(Protocol):
        async def Check(
            self, request: health_pb2.HealthCheckRequest, *, timeout: float
        ) -> health_pb2.HealthCheckResponse: ...


__all__ = [
    "ControlClient",
    "DisaggLoadSnapshot",
    "HEALTH_SERVICE_DEFAULT",
    "HEALTH_SERVICE_INFERENCE_ALIAS",
    "HEALTH_SERVICE_LIVENESS",
    "HEALTH_SERVICE_READINESS",
    "iteration_stats_proto_to_native",
    "kv_event_proto_to_native",
    "load_info_proto_to_iteration_stat",
    "parse_disagg_load_info",
]

HEALTH_SERVICE_DEFAULT = ""
HEALTH_SERVICE_LIVENESS = "liveness"
HEALTH_SERVICE_READINESS = "readiness"
HEALTH_SERVICE_INFERENCE_ALIAS = "inference"

_SCHEDULER_MODE_ENUM_TO_STR: dict[int, str] = {
    pb.stats_pb2.SCHEDULER_MODE_NON_OVERLAP: "non_overlap",
    pb.stats_pb2.SCHEDULER_MODE_OVERLAP: "overlap",
}

_REQUEST_STAGE_ENUM_TO_STR: dict[int, str] = {
    pb.stats_pb2.REQUEST_STAGE_QUEUED: "QUEUED",
    pb.stats_pb2.REQUEST_STAGE_ENCODER_IN_PROGRESS: "ENCODER_IN_PROGRESS",
    pb.stats_pb2.REQUEST_STAGE_CONTEXT_IN_PROGRESS: "CONTEXT_IN_PROGRESS",
    pb.stats_pb2.REQUEST_STAGE_GENERATION_IN_PROGRESS: "GENERATION_IN_PROGRESS",
    pb.stats_pb2.REQUEST_STAGE_GENERATION_COMPLETE: "GENERATION_COMPLETE",
}

_KV_ITER_STATS_KEYS: tuple[str, ...] = (
    "kvCacheIterationStats",
    "kvCacheIterationStatsByPoolGroup",
    "kvCacheIterationStatsByColdPoolGroup",
    "kvCacheIterationStatsByLifecycle",
    "kvCacheStorageStats",
    "kvCacheLevelTiers",
    "kvCacheNumConversations",
    "kvTransferOutcomes",
    "conversationActivity",
    "iterSuspendedRequests",
    "iterResumedRequests",
    "iterDiskPrefetchBlocks",
    "iterCachedTokensByLevel",
    "iterConnectorCachedTokens",
    "iterAlignmentForfeitedConnectorTokens",
    "iterAlignmentForfeitedRecomputedTokens",
)
_KV_ITER_STATS_KEY_SET: frozenset[str] = frozenset(_KV_ITER_STATS_KEYS)

# Top-level untyped metrics encoded into native_extra_json by iteration_stats_from_native.
_NATIVE_EXTRA_KEYS: tuple[str, ...] = (
    *_KV_ITER_STATS_KEYS,
    "isQueueSnapshot",
    "executorLoop",
    "sharedPrefixAttnStats",
    "multimodalEncoderStats",
    "moeLoadBalancerStats",
)
_MAX_STATS_JSON_DEPTH = 32


def _kv_cache_stats_to_dict(kv: pb.stats_pb2.KvCacheStats) -> dict[str, int | float]:
    return {
        "maxNumBlocks": int(kv.max_num_blocks),
        "freeNumBlocks": int(kv.free_num_blocks),
        "usedNumBlocks": int(kv.used_num_blocks),
        "tokensPerBlock": int(kv.tokens_per_block),
        "allocTotalBlocks": int(kv.alloc_total_blocks),
        "allocNewBlocks": int(kv.alloc_new_blocks),
        "reusedBlocks": int(kv.reused_blocks),
        "missedBlocks": int(kv.missed_blocks),
        "cacheHitRate": float(kv.cache_hit_rate),
    }


def _decode_json_object(raw: bytes) -> dict[str, object] | None:
    """Decode a UTF-8 JSON object payload, returning None on malformed or overly deep values."""
    if not raw:
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict) or json_depth_exceeds(parsed, _MAX_STATS_JSON_DEPTH):
        return None
    return parsed


def _unix_seconds_to_iso(seconds: float) -> str:
    """Convert Unix epoch seconds to UTC ISO-8601 string, falling back to now on overflow/error."""
    try:
        return datetime.datetime.fromtimestamp(seconds, tz=datetime.timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return datetime.datetime.now(datetime.timezone.utc).isoformat()


def iteration_stats_proto_to_native(stat: pb.stats_pb2.IterationStats) -> dict[str, object]:
    """Convert stats_pb2.IterationStats into native TRT-LLM /metrics JSON dict format."""
    if stat.wall_time_unix_ms:
        ts = _unix_seconds_to_iso(stat.wall_time_unix_ms / 1000.0)
    else:
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()

    out: dict[str, object] = {
        "iter": int(stat.iter),
        "timestamp": ts,
        "iterLatencyMS": float(stat.iter_latency_ms),
        "newActiveRequestsQueueLatencyMS": float(stat.new_active_requests_queue_latency_ms),
        "numNewActiveRequests": int(stat.num_new_active_requests),
        "numActiveRequests": int(stat.num_active_requests),
        "numQueuedRequests": int(stat.num_queued_requests),
        "numCompletedRequests": int(stat.num_completed_requests),
        "maxNumActiveRequests": int(stat.max_num_active_requests),
        "maxBatchSizeStatic": int(stat.max_batch_size_static),
        "maxBatchSizeTunerRecommended": int(stat.max_batch_size_tuner_recommended),
        "maxBatchSizeRuntime": int(stat.max_batch_size_runtime),
        "maxNumTokensStatic": int(stat.max_num_tokens_static),
        "maxNumTokensTunerRecommended": int(stat.max_num_tokens_tuner_recommended),
        "maxNumTokensRuntime": int(stat.max_num_tokens_runtime),
        "gpuMemUsage": int(stat.gpu_mem_usage_bytes),
        "cpuMemUsage": int(stat.cpu_mem_usage_bytes),
        "pinnedMemUsage": int(stat.pinned_mem_usage_bytes),
    }
    if stat.HasField("kv"):
        out["kvCacheStats"] = _kv_cache_stats_to_dict(stat.kv)
    if stat.HasField("cross_kv"):
        out["crossKvCacheStats"] = _kv_cache_stats_to_dict(stat.cross_kv)
    if stat.HasField("static_batching"):
        sb = stat.static_batching
        out["staticBatchingStats"] = {
            "numScheduledRequests": int(sb.num_scheduled_requests),
            "numContextRequests": int(sb.num_context_requests),
            "numCtxTokens": int(sb.num_ctx_tokens),
            "numGenTokens": int(sb.num_gen_tokens),
            "emptyGenSlots": int(sb.empty_gen_slots),
        }
    if stat.HasField("inflight_batching"):
        ib = stat.inflight_batching
        out["inflightBatchingStats"] = {
            "numScheduledRequests": int(ib.num_scheduled_requests),
            "numContextRequests": int(ib.num_context_requests),
            "numGenRequests": int(ib.num_gen_requests),
            "numPausedRequests": int(ib.num_paused_requests),
            "numCtxTokens": int(ib.num_ctx_tokens),
            "microBatchId": int(ib.micro_batch_id),
            "avgNumDecodedTokensPerIter": float(ib.avg_num_decoded_tokens_per_iter),
            "numCtxKvTokens": int(ib.num_ctx_kv_tokens),
            "numGenKvTokens": int(ib.num_gen_kv_tokens),
            "numQueuedContextRequests": int(ib.num_queued_context_requests),
            "numQueuedCtxTokens": int(ib.num_queued_ctx_tokens),
            "numQueuedGenRequests": int(ib.num_queued_gen_requests),
            "numQueuedGenKvTokens": int(ib.num_queued_gen_kv_tokens),
            "numPausedKvTokens": int(ib.num_paused_kv_tokens),
        }
    if stat.HasField("spec_decoding"):
        sd = stat.spec_decoding
        out["specDecodingStats"] = {
            "numDraftTokens": int(sd.num_draft_tokens),
            "numAcceptedTokens": int(sd.num_accepted_tokens),
            "numRequestsWithDraftTokens": int(sd.num_requests_with_draft_tokens),
            "acceptanceLength": float(sd.acceptance_length),
            "iterLatencyMS": float(sd.iter_latency_ms),
            "draftOverhead": float(sd.draft_overhead),
        }
    if stat.HasField("host_step_ms"):
        out["hostStepTimeMS"] = float(stat.host_step_ms)
    if stat.HasField("prev_device_step_ms"):
        out["prevDeviceStepTimeMS"] = float(stat.prev_device_step_ms)
    if stat.HasField("gpu_forward_ms"):
        out["gpuForwardTimeMS"] = float(stat.gpu_forward_ms)
    sched_mode = _SCHEDULER_MODE_ENUM_TO_STR.get(int(stat.scheduler_mode))
    if sched_mode is not None:
        out["schedulerMode"] = sched_mode
    if stat.HasField("rank"):
        rank_val = int(stat.rank)
        out["rank"] = rank_val
        out["attentionDpRank"] = rank_val
    if stat.HasField("kv_iter_stats_json") and stat.kv_iter_stats_json:
        parsed = _decode_json_object(stat.kv_iter_stats_json)
        if parsed:
            if any(k in _KV_ITER_STATS_KEY_SET for k in parsed):
                for k in _KV_ITER_STATS_KEYS:
                    if k in parsed and parsed[k] is not None:
                        out[k] = parsed[k]
            elif all(isinstance(v, dict) for v in parsed.values()):
                out["kvCacheIterationStats"] = parsed
    if stat.HasField("native_extra_json") and stat.native_extra_json:
        extras = _decode_json_object(stat.native_extra_json)
        if extras:
            for k in _NATIVE_EXTRA_KEYS:
                if k in extras and extras[k] is not None:
                    out.setdefault(k, extras[k])
    if stat.request_stats:
        req_list: list[dict[str, object]] = []
        for rs in stat.request_stats:
            entry: dict[str, object] = {
                "id": int(rs.engine_request_id),
                "stage": _REQUEST_STAGE_ENUM_TO_STR.get(int(rs.stage), "UNSPECIFIED"),
                "contextPrefillPosition": int(rs.context_prefill_position),
                "numGeneratedTokens": int(rs.num_generated_tokens),
                "avgNumDecodedTokensPerIter": float(rs.avg_decoded_tokens_per_iter),
                "scheduled": bool(rs.scheduled),
                "paused": bool(rs.paused),
                "allocTotalBlocksPerRequest": int(rs.alloc_total_blocks),
                "allocNewBlocksPerRequest": int(rs.alloc_new_blocks),
                "reusedBlocksPerRequest": int(rs.reused_blocks),
                "missedBlocksPerRequest": int(rs.missed_blocks),
                "kvCacheHitRatePerRequest": float(rs.kv_cache_hit_rate),
            }
            if rs.HasField("dis_serving"):
                dis_stats: dict[str, object] = {
                    "kvCacheTransferMS": float(rs.dis_serving.kv_transfer_ms),
                    "kvCacheSize": int(rs.dis_serving.kv_size_bytes),
                }
                if rs.dis_serving.HasField("extra"):
                    obs_extra = _decode_observation_extra(rs.dis_serving.extra)
                    if obs_extra is not None:
                        obs_ns, obs_entries = obs_extra
                        dis_stats["extra"] = {
                            "namespace": obs_ns,
                            "entries": _json_safe_obs_value(obs_entries),
                        }
                entry["disServingStats"] = dis_stats
            req_list.append(entry)
        out["requestStats"] = req_list
    return out


_MAX_UINT32 = (1 << 32) - 1
_MAX_UINT64 = (1 << 64) - 1
_BYTES_LIKE_TYPES = (str, bytes, bytearray, memoryview)


@dataclasses.dataclass(frozen=True, slots=True)
class _FrozenObsDict:
    """Explicit hashable wrapper distinguishing frozen dicts from frozen lists."""

    items: tuple[tuple[str, object], ...]


def _decode_observation_extra(
    ext: pb.common_pb2.TypedExtension,
) -> tuple[str, dict[str, object]] | None:
    """Decode an observation-direction ``disagg.*`` ``TypedExtension``, ignoring malformed input."""
    if not ext.ext_namespace and not ext.entries:
        return None
    try:
        ns, entries = decode_disagg_extra(ext)
    except (EngineProtocolError, ValueError, TypeError, RecursionError):
        return None
    if not entries or json_depth_exceeds(entries, _MAX_STATS_JSON_DEPTH):
        return None
    return ns, entries


def _json_safe_obs_value(value: object) -> object:
    """Ensure decoded observation values are JSON-serializable (base64-encoding raw bytes)."""
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, list):
        return [_json_safe_obs_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe_obs_value(v) for k, v in value.items()}
    return value


def _freeze_obs_value(value: object) -> object:
    """Convert depth-validated observation extension values into hashable immutable objects."""
    if isinstance(value, list):
        return tuple(_freeze_obs_value(v) for v in value)
    if isinstance(value, dict):
        return _FrozenObsDict(
            tuple((str(k), _freeze_obs_value(v)) for k, v in sorted(value.items()))
        )
    return value


def _thaw_obs_value(value: object) -> object:
    """Convert frozen observation values back into JSON-serializable structures."""
    if isinstance(value, _FrozenObsDict):
        return {k: _thaw_obs_value(v) for k, v in value.items}
    if isinstance(value, tuple):
        return [_thaw_obs_value(v) for v in value]
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    return value


@dataclasses.dataclass(frozen=True, slots=True)
class DisaggLoadSnapshot:
    """Typed snapshot of ``control_pb2.DisaggLoadInfo`` counters."""

    accepted_aggregated: int = 0
    accepted_context_only: int = 0
    accepted_generation_only: int = 0
    context_done_emitted: int = 0
    active_handoffs: int = 0
    expired_handoffs: int = 0
    released_handoffs: int = 0
    released_undelivered_handoffs: int = 0
    pending_cancelled_handoffs: int = 0
    consumed_handoffs: int = 0
    failed_handoffs: int = 0
    gen_watchdog_fired: int = 0
    extra: tuple[tuple[str, object], ...] = ()


_DISAGG_LOAD_FIELDS: tuple[str, ...] = tuple(
    f.name for f in dataclasses.fields(DisaggLoadSnapshot) if f.name != "extra"
)


def parse_disagg_load_info(load: ProtoMessage | None) -> DisaggLoadSnapshot | None:
    """Parse ``DisaggLoadInfo`` from a ``LoadInfo`` or ``DisaggLoadInfo`` proto, null-safely."""
    if load is None:
        return None
    full_name = load.DESCRIPTOR.full_name
    if full_name == pb.control_pb2.LoadInfo.DESCRIPTOR.full_name:
        if not load.HasField("disagg"):
            return None
        disagg: pb.control_pb2.DisaggLoadInfo = cast("pb.control_pb2.LoadInfo", load).disagg
    elif full_name == pb.control_pb2.DisaggLoadInfo.DESCRIPTOR.full_name:
        disagg = cast("pb.control_pb2.DisaggLoadInfo", load)
    else:
        raise TypeError(f"Expected LoadInfo or DisaggLoadInfo proto, got {full_name}")
    extra_frozen: tuple[tuple[str, object], ...] = ()
    if disagg.HasField("extra"):
        obs_extra = _decode_observation_extra(disagg.extra)
        if obs_extra is not None:
            ns, raw_entries = obs_extra
            extra_frozen = tuple(
                (f"{ns}.{k}", _freeze_obs_value(v)) for k, v in sorted(raw_entries.items())
            )
    return DisaggLoadSnapshot(
        **{name: int(getattr(disagg, name)) for name in _DISAGG_LOAD_FIELDS},
        extra=extra_frozen,
    )


def _coerce_handoff_key(item: ProtoMessage | tuple[str, int]) -> pb.disagg_pb2.HandoffKey:
    if isinstance(item, ProtoMessage):
        expected = pb.disagg_pb2.HandoffKey.DESCRIPTOR.full_name
        if item.DESCRIPTOR.full_name != expected:
            raise TypeError(f"Expected {expected}, got {item.DESCRIPTOR.full_name}")
        key_msg = cast("pb.disagg_pb2.HandoffKey", item)
        ctx_id, req_id = key_msg.ctx_instance_id, int(key_msg.disagg_request_id)
    elif isinstance(item, tuple):
        if len(item) != 2:
            raise ValueError(f"Handoff key tuple must have length 2, got {len(item)}")
        ctx_id, req_id = item
    else:
        raise TypeError(f"Expected HandoffKey or (ctx_id, req_id), got {type(item).__name__}")
    if not isinstance(ctx_id, str) or not ctx_id.strip():
        raise ValueError("ctx_instance_id must be a non-empty string")
    if isinstance(req_id, bool) or not isinstance(req_id, int) or not (0 <= req_id <= _MAX_UINT64):
        raise ValueError(f"disagg_request_id must be uint64, got {req_id!r}")
    return pb.disagg_pb2.HandoffKey(ctx_instance_id=ctx_id, disagg_request_id=req_id)


def _disagg_load_snapshot_to_camel_dict(disagg: DisaggLoadSnapshot) -> dict[str, object]:
    out: dict[str, object] = {
        "acceptedAggregated": disagg.accepted_aggregated,
        "acceptedContextOnly": disagg.accepted_context_only,
        "acceptedGenerationOnly": disagg.accepted_generation_only,
        "contextDoneEmitted": disagg.context_done_emitted,
        "activeHandoffs": disagg.active_handoffs,
        "expiredHandoffs": disagg.expired_handoffs,
        "releasedHandoffs": disagg.released_handoffs,
        "releasedUndeliveredHandoffs": disagg.released_undelivered_handoffs,
        "pendingCancelledHandoffs": disagg.pending_cancelled_handoffs,
        "consumedHandoffs": disagg.consumed_handoffs,
        "failedHandoffs": disagg.failed_handoffs,
        "genWatchdogFired": disagg.gen_watchdog_fired,
    }
    if disagg.extra:
        out["extra"] = {k: _thaw_obs_value(v) for k, v in disagg.extra}
    return out


def kv_event_proto_to_native(
    event: ProtoMessage,
    *,
    default_hash_algo: str | None = None,
) -> dict[str, object] | None:
    """Convert ``stats_pb2.KvEvent`` to the native dict consumed by ``KvCacheAwareRouter``."""
    ev = cast("pb.stats_pb2.KvEvent", event)
    if ev.WhichOneof("data") is None:
        if int(ev.kind) == int(pb.stats_pb2.KV_EVENT_KIND_ALL_CLEARED):
            row: dict[str, object] = {
                "event_id": int(ev.event_id),
                "window_size": int(ev.window_size),
                "data": {"type": "all_cleared"},
            }
            if ev.HasField("layer_group"):
                row["layer_group_id"] = int(ev.layer_group)
            if ev.HasField("dp_rank"):
                row["attention_dp_rank"] = int(ev.dp_rank)
            if ev.HasField("hash_algo"):
                row["hash_algo"] = str(ev.hash_algo)
            elif default_hash_algo:
                row["hash_algo"] = default_hash_algo
            return row
        return None
    converted = cast("dict[str, object]", kv_event_to_native(ev))
    if default_hash_algo and not converted.get("hash_algo"):
        converted["hash_algo"] = default_hash_algo
    return converted


def load_info_proto_to_iteration_stat(load: pb.control_pb2.LoadInfo) -> dict[str, object]:
    """Fallback /metrics entry derived from LoadInfo when iteration_stats are unavailable."""
    if load.HasField("sampled_at_unix_nanos") and load.sampled_at_unix_nanos:
        ts = _unix_seconds_to_iso(load.sampled_at_unix_nanos / 1e9)
    else:
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    out: dict[str, object] = {
        "source": "engine_grpc_getload",
        "timestamp": ts,
        "numActiveRequests": int(load.running_requests),
        "numQueuedRequests": int(load.queued_requests),
    }
    if load.kv_blocks_total:
        out["kvCacheStats"] = {
            "usedNumBlocks": int(load.kv_blocks_used),
            "maxNumBlocks": int(load.kv_blocks_total),
            "freeNumBlocks": max(int(load.kv_blocks_total) - int(load.kv_blocks_used), 0),
        }
    disagg = parse_disagg_load_info(load)
    if disagg is not None:
        out["disaggLoadStats"] = _disagg_load_snapshot_to_camel_dict(disagg)
    return out


class ControlClient:
    """Async client wrapping core ControlService RPCs and standard grpc.health.v1."""

    def __init__(self, channel: grpc.aio.Channel, *, timeout: float = 5.0) -> None:
        self._channel = channel
        self._stub = grpc_stubs.ControlServiceStub(channel)
        self._health_stub: _HealthStub = health_pb2_grpc.HealthStub(channel)
        self._timeout = float(timeout)

    def _eff_timeout(self, timeout: float | None) -> float:
        return self._timeout if timeout is None else float(timeout)

    async def grpc_health_check(
        self,
        service: str = HEALTH_SERVICE_READINESS,
        *,
        timeout: float | None = None,
    ) -> int:
        """Call standard grpc.health.v1.Health/Check. Returns ServingStatus enum int."""
        req = health_pb2.HealthCheckRequest(service=service)
        resp = await self._health_stub.Check(req, timeout=self._eff_timeout(timeout))
        return int(resp.status)

    async def is_grpc_ready(self, *, timeout: float | None = None) -> bool:
        try:
            status = await self.grpc_health_check(HEALTH_SERVICE_READINESS, timeout=timeout)
            return status == health_pb2.HealthCheckResponse.SERVING
        except grpc.aio.AioRpcError:
            return False

    async def is_grpc_live(self, *, timeout: float | None = None) -> bool:
        try:
            status = await self.grpc_health_check(HEALTH_SERVICE_LIVENESS, timeout=timeout)
            return status == health_pb2.HealthCheckResponse.SERVING
        except grpc.aio.AioRpcError:
            return False

    async def get_info(self, *, timeout: float | None = None) -> ProtoMessage:
        return await self._stub.GetInfo(
            pb.control_pb2.GetInfoRequest(), timeout=self._eff_timeout(timeout)
        )

    async def health(self, *, probe: bool = False, timeout: float | None = None) -> ProtoMessage:
        return await self._stub.Health(
            pb.control_pb2.HealthRequest(probe=bool(probe)),
            timeout=self._eff_timeout(timeout),
        )

    async def get_load(self, *, timeout: float | None = None) -> ProtoMessage:
        return await self._stub.GetLoad(
            pb.control_pb2.GetLoadRequest(), timeout=self._eff_timeout(timeout)
        )

    async def get_disagg_load(self, *, timeout: float | None = None) -> DisaggLoadSnapshot | None:
        """Call ``GetLoad`` and return parsed ``DisaggLoadSnapshot`` or ``None`` if absent."""
        load = await self.get_load(timeout=timeout)
        return parse_disagg_load_info(load)

    async def release_handoffs(
        self,
        items: Sequence[ProtoMessage | tuple[str, int]] | None = None,
        *,
        ctx_instance_id: str | None = None,
        disagg_request_ids: Sequence[int] | None = None,
        timeout: float | None = None,
    ) -> pb.control_pb2.ReleaseHandoffsResponse:
        """Call ``ControlService.ReleaseHandoffs`` with validated ``HandoffKey`` items."""
        using_kw = ctx_instance_id is not None or disagg_request_ids is not None
        if (items is not None) == using_kw:
            raise ValueError("Pass either items or (ctx_instance_id, disagg_request_ids)")
        if items is not None:
            if isinstance(items, _BYTES_LIKE_TYPES):
                raise TypeError("items must be a sequence of HandoffKey or (ctx_id, req_id)")
            keys = [_coerce_handoff_key(item) for item in items]
        else:
            if ctx_instance_id is None or disagg_request_ids is None:
                raise ValueError("Both ctx_instance_id and disagg_request_ids are required")
            if isinstance(disagg_request_ids, _BYTES_LIKE_TYPES):
                raise TypeError("disagg_request_ids must be a sequence of uint64 integers")
            keys = [_coerce_handoff_key((ctx_instance_id, rid)) for rid in disagg_request_ids]
        if not keys:
            raise ValueError("release_handoffs requires at least one HandoffKey item")
        req = pb.control_pb2.ReleaseHandoffsRequest(items=keys)
        return await self._stub.ReleaseHandoffs(req, timeout=self._eff_timeout(timeout))

    async def get_transceiver_state(self, *, timeout: float | None = None) -> bytes:
        """Call ``ControlService.GetTransceiverState`` and return raw opaque state bytes."""
        resp = cast(
            "pb.control_pb2.GetTransceiverStateResponse",
            await self._stub.GetTransceiverState(
                pb.control_pb2.GetTransceiverStateRequest(),
                timeout=self._eff_timeout(timeout),
            ),
        )
        return bytes(resp.state)

    async def get_kv_events(
        self, *, max_count: int = 0, timeout: float | None = None
    ) -> pb.stats_pb2.KvEventBatch:
        """Pull available KV cache events via ``ControlService.GetKvEvents``."""
        if (
            isinstance(max_count, bool)
            or not isinstance(max_count, int)
            or not (0 <= max_count <= _MAX_UINT32)
        ):
            raise ValueError(f"max_count must be uint32, got {max_count!r}")
        req = pb.control_pb2.GetKvEventsRequest(max_count=max_count)
        return cast(
            "pb.stats_pb2.KvEventBatch",
            await self._stub.GetKvEvents(req, timeout=self._eff_timeout(timeout)),
        )

    def subscribe_kv_events(
        self, *, from_event_id: int | None = None, timeout: float | None = None
    ) -> grpc.aio.UnaryStreamCall[
        pb.control_pb2.SubscribeKvEventsRequest, pb.stats_pb2.KvEventBatch
    ]:
        """Open a server-streaming ``ControlService.SubscribeKvEvents`` subscription."""
        req = pb.control_pb2.SubscribeKvEventsRequest()
        if from_event_id is not None:
            if (
                isinstance(from_event_id, bool)
                or not isinstance(from_event_id, int)
                or not (0 <= from_event_id <= _MAX_UINT64)
            ):
                raise ValueError(f"from_event_id must be uint64, got {from_event_id!r}")
            req.from_event_id = from_event_id
        return self._stub.SubscribeKvEvents(req, timeout=timeout)

    async def get_kv_capacity(self, *, timeout: float | None = None) -> ProtoMessage:
        return await self._stub.GetKvCapacity(
            pb.control_pb2.GetKvCapacityRequest(), timeout=self._eff_timeout(timeout)
        )

    async def get_iteration_stats(
        self,
        *,
        since_iter: int | None = None,
        max_count: int = 0,
        timeout: float | None = None,
    ) -> ProtoMessage:
        req = pb.control_pb2.GetIterationStatsRequest(max_count=int(max_count))
        if since_iter is not None:
            req.since_iter = int(since_iter)
        return await self._stub.GetIterationStats(req, timeout=self._eff_timeout(timeout))
