# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ControlService (13 RPCs) and standard grpc.health.v1 async client."""

from __future__ import annotations

import datetime
import json
from collections.abc import AsyncIterator, Mapping, Sequence

import grpc
from google.protobuf.message import Message as ProtoMessage
from grpc_health.v1 import health_pb2, health_pb2_grpc

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs

from .blobs import BlobClient
from .errors import EngineClientError

__all__ = [
    "ControlClient",
    "HEALTH_SERVICE_DEFAULT",
    "HEALTH_SERVICE_INFERENCE_ALIAS",
    "HEALTH_SERVICE_LIVENESS",
    "HEALTH_SERVICE_READINESS",
    "iteration_stats_proto_to_native",
    "kv_event_batch_proto_to_native",
    "kv_event_proto_to_native",
    "load_info_proto_to_iteration_stat",
]

# Standard grpc.health.v1 service names.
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
    "iterSuspendedRequests",
    "iterResumedRequests",
    "iterDiskPrefetchBlocks",
    "iterCachedTokensByLevel",
    "iterConnectorCachedTokens",
    "iterAlignmentForfeitedConnectorTokens",
    "iterAlignmentForfeitedRecomputedTokens",
)
_KV_ITER_STATS_KEY_SET: frozenset[str] = frozenset(_KV_ITER_STATS_KEYS)


def _kv_mm_key_proto_to_native(mk: ProtoMessage) -> dict[str, object]:
    """Convert stats_pb2.KvMmKey into native KVCacheEventSerializer._mm_key_to_json dict."""
    if mk.hash:
        item: dict[str, object] = {
            "type": "mm_key",
            "hash": bytes(mk.hash).hex(),
            "start_offset": int(mk.start_offset),
        }
        if mk.HasField("uuid"):
            item["uuid"] = mk.uuid
        return item
    if mk.HasField("uuid"):
        return {
            "type": "mm_key",
            "hash": mk.uuid,
            "start_offset": int(mk.start_offset),
        }
    return {
        "type": "mm_key",
        "hash": None,
        "start_offset": int(mk.start_offset),
    }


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


def iteration_stats_proto_to_native(stat: ProtoMessage) -> dict[str, object]:
    """Convert stats_pb2.IterationStats into native TRT-LLM /metrics JSON dict format."""
    if stat.wall_time_unix_ms:
        ts = datetime.datetime.fromtimestamp(
            stat.wall_time_unix_ms / 1000.0, tz=datetime.timezone.utc
        ).isoformat()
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
        try:
            parsed = json.loads(stat.kv_iter_stats_json.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed = None
        if isinstance(parsed, dict) and parsed:
            if any(k in _KV_ITER_STATS_KEY_SET for k in parsed):
                for k in _KV_ITER_STATS_KEYS:
                    if k in parsed:
                        out[k] = parsed[k]
            elif all(isinstance(v, dict) for v in parsed.values()):
                out["kvCacheIterationStats"] = parsed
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
        ts = datetime.datetime.fromtimestamp(
            load.sampled_at_unix_nanos / 1e9, tz=datetime.timezone.utc
        ).isoformat()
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


def kv_event_proto_to_native(
    event: ProtoMessage, *, default_hash_algo: str | None = None
) -> dict[str, object]:
    """Convert stats_pb2.KvEvent into the native TRT-LLM /kv_cache_events dict shape."""
    data_kind = event.WhichOneof("data")
    data: dict[str, object]
    if data_kind == "created":
        data = {
            "type": "created",
            "num_blocks_per_cache_level": [
                int(x) for x in event.created.num_blocks_per_cache_level
            ],
        }
    elif data_kind == "stored":
        stored = event.stored
        blocks: list[dict[str, object]] = []
        for blk in stored.blocks:
            blk_dict: dict[str, object] = {
                "type": "stored_block",
                "block_hash": int(blk.block_hash),
                "tokens": [
                    {
                        "type": "unique_token",
                        "token_id": int(t.token_id),
                        "token_extra_id": int(t.token_extra_id),
                    }
                    for t in blk.tokens
                ],
                "lora_id": int(blk.lora_id) if blk.HasField("lora_id") else None,
                "cache_salt": blk.cache_salt if blk.HasField("cache_salt") else None,
                "cache_level": int(blk.cache_level),
                "priority": int(blk.priority),
                "mm_keys": [_kv_mm_key_proto_to_native(mk) for mk in blk.mm_keys],
            }
            blocks.append(blk_dict)
        data = {
            "type": "stored",
            "parent_hash": int(stored.parent_hash) if stored.HasField("parent_hash") else None,
            "blocks": blocks,
        }
    elif data_kind == "removed":
        data = {
            "type": "removed",
            "block_hashes": [int(h) for h in event.removed.block_hashes],
        }
    elif data_kind == "updated":
        upd = event.updated
        data = {
            "type": "updated",
            "block_hash": int(upd.block_hash),
            "cache_level": (
                {
                    "old_value": int(upd.cache_level.old_value),
                    "new_value": int(upd.cache_level.new_value),
                }
                if upd.HasField("cache_level")
                else None
            ),
            "priority": (
                {"old_value": int(upd.priority.old_value), "new_value": int(upd.priority.new_value)}
                if upd.HasField("priority")
                else None
            ),
        }
    elif data_kind == "all_cleared":
        data = {"type": "all_blocks_cleared"}
    else:
        data = {"type": "unknown", "kind": int(event.kind)}

    entry: dict[str, object] = {
        "event_id": int(event.event_id),
        "data": data,
        "window_size": int(event.window_size) if event.window_size else None,
    }
    hash_algo = event.hash_algo if event.HasField("hash_algo") else default_hash_algo
    if hash_algo:
        entry["hash_algo"] = hash_algo
    if event.HasField("layer_group"):
        entry["layer_group_id"] = int(event.layer_group)
    if event.HasField("dp_rank"):
        entry["attention_dp_rank"] = int(event.dp_rank)
    return entry


def kv_event_batch_proto_to_native(
    batch: ProtoMessage, *, default_hash_algo: str | None = None
) -> list[dict[str, object]]:
    return [
        kv_event_proto_to_native(ev, default_hash_algo=default_hash_algo) for ev in batch.events
    ]


class ControlClient:
    """Async client wrapping all 13 ControlService RPCs plus standard grpc.health.v1."""

    def __init__(
        self,
        channel: grpc.aio.Channel,
        *,
        timeout: float = 5.0,
        blob_client: BlobClient | None = None,
    ) -> None:
        self._channel = channel
        self._stub = grpc_stubs.ControlServiceStub(channel)
        self._health_stub = health_pb2_grpc.HealthStub(channel)
        self._timeout = float(timeout)
        self._blob_client = blob_client

    def _eff_timeout(self, timeout: float | None) -> float:
        return self._timeout if timeout is None else float(timeout)

    # --- Standard grpc.health.v1.Health ---------------------------------------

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

    # --- CTL-01 GetInfo -------------------------------------------------------

    async def get_info(self, *, timeout: float | None = None) -> ProtoMessage:
        return await self._stub.GetInfo(
            pb.control_pb2.GetInfoRequest(), timeout=self._eff_timeout(timeout)
        )

    # --- CTL-02 Health --------------------------------------------------------

    async def health(self, *, probe: bool = False, timeout: float | None = None) -> ProtoMessage:
        return await self._stub.Health(
            pb.control_pb2.HealthRequest(probe=bool(probe)),
            timeout=self._eff_timeout(timeout),
        )

    # --- CTL-03 GetLoad (with sampled_at_unix_nanos) --------------------------

    async def get_load(self, *, timeout: float | None = None) -> ProtoMessage:
        return await self._stub.GetLoad(
            pb.control_pb2.GetLoadRequest(), timeout=self._eff_timeout(timeout)
        )

    # --- CTL-04 GetKvCapacity -------------------------------------------------

    async def get_kv_capacity(self, *, timeout: float | None = None) -> ProtoMessage:
        return await self._stub.GetKvCapacity(
            pb.control_pb2.GetKvCapacityRequest(), timeout=self._eff_timeout(timeout)
        )

    # --- CTL-05 GetIterationStats ---------------------------------------------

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

    # --- CTL-06 SubscribeKvEvents ---------------------------------------------

    async def subscribe_kv_events(
        self,
        *,
        from_event_id: int | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[ProtoMessage]:
        req = pb.control_pb2.SubscribeKvEventsRequest()
        if from_event_id is not None:
            req.from_event_id = int(from_event_id)
        call = self._stub.SubscribeKvEvents(req, timeout=timeout)
        try:
            async for batch in call:
                yield batch
        except BaseException:
            try:
                call.cancel()
            except Exception:
                pass
            raise

    # --- CTL-07 GetKvEvents ---------------------------------------------------

    async def get_kv_events(
        self, *, max_count: int = 0, timeout: float | None = None
    ) -> ProtoMessage:
        req = pb.control_pb2.GetKvEventsRequest(max_count=int(max_count))
        return await self._stub.GetKvEvents(req, timeout=self._eff_timeout(timeout))

    # --- CTL-08 ReleaseHandoffs -----------------------------------------------

    async def release_handoffs(
        self,
        keys: Sequence[tuple[str, int] | ProtoMessage],
        *,
        timeout: float | None = None,
    ) -> ProtoMessage:
        items = []
        for item in keys:
            if isinstance(item, tuple):
                items.append(
                    pb.disagg_pb2.HandoffKey(
                        ctx_instance_id=str(item[0]),
                        disagg_request_id=int(item[1]),
                    )
                )
            else:
                items.append(item)
        req = pb.control_pb2.ReleaseHandoffsRequest(items=items)
        return await self._stub.ReleaseHandoffs(req, timeout=self._eff_timeout(timeout))

    # --- CTL-09 GetTransceiverState -------------------------------------------

    async def get_transceiver_state(self, *, timeout: float | None = None) -> bytes:
        resp = await self._stub.GetTransceiverState(
            pb.control_pb2.GetTransceiverStateRequest(),
            timeout=self._eff_timeout(timeout),
        )
        return bytes(resp.state)

    # --- CTL-10 LoRA management -----------------------------------------------

    async def lora_load(
        self,
        adapter_id: int,
        name: str,
        path: str,
        *,
        fmt: int = pb.common_pb2.LORA_FORMAT_HF,
        timeout: float | None = None,
    ) -> ProtoMessage:
        info = pb.common_pb2.LoraAdapterInfo(
            adapter_id=int(adapter_id),
            name=str(name),
            path=str(path),
            format=int(fmt),
        )
        req = pb.control_pb2.LoraLoadRequest(adapter=info)
        resp = await self._stub.LoraLoad(req, timeout=self._eff_timeout(timeout))
        return resp.adapter

    async def lora_unload(self, adapter_id: int, *, timeout: float | None = None) -> None:
        req = pb.control_pb2.LoraUnloadRequest(adapter_id=int(adapter_id))
        await self._stub.LoraUnload(req, timeout=self._eff_timeout(timeout))

    async def lora_list(self, *, timeout: float | None = None) -> list[ProtoMessage]:
        resp = await self._stub.LoraList(
            pb.control_pb2.LoraListRequest(), timeout=self._eff_timeout(timeout)
        )
        return list(resp.adapters)

    # --- CTL-14 Admin (9 typed subcommands) -----------------------------------

    async def admin(self, request: ProtoMessage, *, timeout: float | None = None) -> ProtoMessage:
        return await self._stub.Admin(request, timeout=self._eff_timeout(timeout))

    async def admin_start_profile(
        self,
        *,
        output_dir: str | None = None,
        num_steps: int | None = None,
        start_step: int = 0,
        activities: Sequence[str] = (),
        timeout: float | None = None,
    ) -> ProtoMessage:
        cmd = pb.control_pb2.StartProfileCommand(
            start_step=int(start_step),
            activities=list(activities),
        )
        if output_dir is not None:
            cmd.output_dir = str(output_dir)
        if num_steps is not None:
            cmd.num_steps = int(num_steps)
        return await self.admin(pb.control_pb2.AdminRequest(start_profile=cmd), timeout=timeout)

    async def admin_stop_profile(self, *, timeout: float | None = None) -> ProtoMessage:
        return await self.admin(
            pb.control_pb2.AdminRequest(stop_profile=pb.control_pb2.StopProfileCommand()),
            timeout=timeout,
        )

    async def admin_sleep(
        self, tags: Sequence[str] = (), *, timeout: float | None = None
    ) -> ProtoMessage:
        return await self.admin(
            pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand(tags=list(tags))),
            timeout=timeout,
        )

    async def admin_wakeup(
        self, tags: Sequence[str] = (), *, timeout: float | None = None
    ) -> ProtoMessage:
        return await self.admin(
            pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand(tags=list(tags))),
            timeout=timeout,
        )

    async def admin_update_weights(
        self,
        weights: Mapping[str, str] | None = None,
        *,
        finalize: bool = False,
        timeout: float | None = None,
    ) -> ProtoMessage:
        cmd = pb.control_pb2.UpdateWeightsCommand(
            weights={str(k): str(v) for k, v in (weights or {}).items()},
            finalize=bool(finalize),
        )
        return await self.admin(pb.control_pb2.AdminRequest(update_weights=cmd), timeout=timeout)

    async def admin_reset_prefix_cache(self, *, timeout: float | None = None) -> ProtoMessage:
        return await self.admin(
            pb.control_pb2.AdminRequest(
                reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
            ),
            timeout=timeout,
        )

    async def admin_truncate_kv(
        self,
        entries: Sequence[tuple[Sequence[int], int]],
        *,
        timeout: float | None = None,
    ) -> ProtoMessage:
        proto_entries = [
            pb.control_pb2.TruncateKvEntry(
                prefix_tokens=[int(t) for t in prefix],
                num_tokens_to_keep=int(keep),
            )
            for prefix, keep in entries
        ]
        return await self.admin(
            pb.control_pb2.AdminRequest(
                truncate_kv=pb.control_pb2.TruncateKvCommand(entries=proto_entries)
            ),
            timeout=timeout,
        )

    async def admin_get_memory_status(self, *, timeout: float | None = None) -> ProtoMessage:
        resp = await self.admin(
            pb.control_pb2.AdminRequest(get_memory_status=pb.control_pb2.GetMemoryStatusCommand()),
            timeout=timeout,
        )
        if not resp.HasField("memory_status"):
            raise EngineClientError("Admin(get_memory_status) did not return memory_status")
        return resp.memory_status

    async def admin_get_memory_report(
        self,
        *,
        blob_client: BlobClient | None = None,
        release_blob: bool = True,
        timeout: float | None = None,
    ) -> list[str]:
        """Call Admin(get_memory_report) and return per-rank UTF-8 JSON report strings.

        Handles both inline ``MemoryReportInfo.reports_json`` and the out-of-band blob fallback
        (fetching ``MemoryReportInfo.blob`` via ``BlobService.FetchBlob`` using the ephemeral
        ``MemoryReportInfo.blob_session_id`` and optionally releasing it afterwards).
        """
        resp = await self.admin(
            pb.control_pb2.AdminRequest(get_memory_report=pb.control_pb2.GetMemoryReportCommand()),
            timeout=timeout,
        )
        if not resp.HasField("memory_report"):
            raise EngineClientError("Admin(get_memory_report) did not return memory_report")

        info = resp.memory_report
        if info.reports_json:
            return [str(item) for item in info.reports_json]
        if not info.HasField("blob"):
            return []

        blob_timeout: float | None = float(timeout) if timeout is not None else None
        bc = (
            blob_client
            if blob_client is not None
            else (
                self._blob_client
                if self._blob_client is not None
                else BlobClient(self._channel, timeout=max(30.0, self._eff_timeout(timeout)))
            )
        )
        loc = info.blob
        blob_sid = int(info.blob_session_id)
        try:
            raw = await bc.fetch_blob(
                int(loc.blob_id),
                offset=0,
                length=int(loc.size),
                session_id=blob_sid,
                expected_digest=bytes(loc.digest) if loc.digest else b"",
                timeout=blob_timeout,
            )
        finally:
            if release_blob and int(loc.blob_id) != 0:
                try:
                    await bc.release_blobs(
                        blob_ids=[int(loc.blob_id)],
                        session_id=blob_sid,
                        timeout=blob_timeout,
                    )
                except (grpc.aio.AioRpcError, EngineClientError):
                    pass

        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EngineClientError(
                f"Admin(get_memory_report) blob did not contain valid UTF-8 JSON: {exc}"
            ) from exc

        if isinstance(parsed, list):
            return [
                item if isinstance(item, str) else json.dumps(item, separators=(",", ":"))
                for item in parsed
            ]
        return [json.dumps(parsed, separators=(",", ":"))]
