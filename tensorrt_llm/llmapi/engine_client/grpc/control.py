# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Core ControlService and standard grpc.health.v1 async client for trtllm.engine.v1."""

from __future__ import annotations

import datetime
import json

import grpc
from google.protobuf.message import Message as ProtoMessage
from grpc_health.v1 import health_pb2, health_pb2_grpc

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs

__all__ = [
    "ControlClient",
    "HEALTH_SERVICE_DEFAULT",
    "HEALTH_SERVICE_INFERENCE_ALIAS",
    "HEALTH_SERVICE_LIVENESS",
    "HEALTH_SERVICE_READINESS",
    "iteration_stats_proto_to_native",
    "load_info_proto_to_iteration_stat",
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


def _kv_cache_stats_to_dict(kv: ProtoMessage) -> dict[str, int | float]:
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


def _exceeds_json_depth(root: object, max_depth: int) -> bool:
    """Iteratively check whether nested dict/list containers exceed ``max_depth``."""
    stack: list[tuple[object, int]] = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            if depth > max_depth:
                return True
            for val in node.values():
                if isinstance(val, (dict, list)):
                    stack.append((val, depth + 1))
        elif isinstance(node, list):
            if depth > max_depth:
                return True
            for item in node:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))
    return False


def _decode_json_object(raw: bytes) -> dict[str, object] | None:
    """Decode a UTF-8 JSON object payload, returning None on malformed or overly deep values."""
    if not raw:
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict) or _exceeds_json_depth(parsed, _MAX_STATS_JSON_DEPTH):
        return None
    return parsed


def _unix_seconds_to_iso(seconds: float) -> str:
    """Convert Unix epoch seconds to UTC ISO-8601 string, falling back to now on overflow/error."""
    try:
        return datetime.datetime.fromtimestamp(seconds, tz=datetime.timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return datetime.datetime.now(datetime.timezone.utc).isoformat()


def iteration_stats_proto_to_native(stat: ProtoMessage) -> dict[str, object]:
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
                entry["disServingStats"] = {
                    "kvCacheTransferMS": float(rs.dis_serving.kv_transfer_ms),
                    "kvCacheSize": int(rs.dis_serving.kv_size_bytes),
                }
            req_list.append(entry)
        out["requestStats"] = req_list
    return out


def load_info_proto_to_iteration_stat(load: ProtoMessage) -> dict[str, object]:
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
    return out


class ControlClient:
    """Async client wrapping core ControlService RPCs and standard grpc.health.v1."""

    def __init__(self, channel: grpc.aio.Channel, *, timeout: float = 5.0) -> None:
        self._channel = channel
        self._stub = grpc_stubs.ControlServiceStub(channel)
        self._health_stub = health_pb2_grpc.HealthStub(channel)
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
