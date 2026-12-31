# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenEngine Control service backed by the TensorRT-LLM LLM API.

Reported capabilities describe what ``Generate`` accepts, not how the engine was
built: a capability a client acts on and ``Generate`` then rejects turns
discovery into a per-request failure.

The LoRA lifecycle RPCs return ``UNIMPLEMENTED``: the LLM API has no runtime
adapter load/unload. KV-event discovery advertises the engine's streaming
publisher, which is off unless ``kv_cache_config.kv_events_config`` enables it.
Event delivery is direct ZMQ; ``SubscribeKvEvents`` remains unimplemented.
"""

import asyncio
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Optional

import grpc

from tensorrt_llm import __version__ as trtllm_version
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import MAX_TOP_LOGPROBS

from .bindings import (
    MINIMUM_CLIENT_REVISION,
    SCHEMA_RELEASE,
    SCHEMA_REVISION,
    kv_pb2,
    lifecycle_pb2,
    lora_pb2,
    model_pb2,
    openengine_pb2_grpc,
    server_pb2,
)
from .capabilities import (
    OpenEngineFacts,
    RemoteCapabilitiesUnavailable,
    resolve_engine_facts,
    supports_image_routing,
)
from .coordinator import CoordinationError, FrontendClient, InvalidRequestIdError
from .errors import AbortFailedError
from .kv_events import data_parallel_size, events_config
from .request_mapping import conversation_affinity_enabled, token_ids_input_supported

__all__ = ["OpenEngineControlServicer"]


_MAX_UINT32 = (1 << 32) - 1
_MAX_UINT64 = (1 << 64) - 1


def _nonneg_int(value: object, *, max_value: int = _MAX_UINT32) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= max_value:
        return value
    return None


def _remote_snapshot_count(
    snapshot: Mapping[str, object],
    snapshot_ranks: Sequence[Mapping[str, object]],
    key: str,
) -> int | None:
    top = _nonneg_int(snapshot.get(key))
    if top is not None or not snapshot_ranks:
        return top
    per_rank = [_nonneg_int(rank.get(key)) for rank in snapshot_ranks]
    if any(count is None for count in per_rank):
        return None
    return min(sum(count for count in per_rank if count is not None), _MAX_UINT32)


_ENGINE_NAME = "tensorrt_llm"

# OpenEngine also defines choice, which the GuidedDecodingParams adapter cannot map.
_MODE_BY_GUIDE_FIELD = {
    "json_schema": model_pb2.GUIDED_DECODING_MODE_JSON_SCHEMA,
    "regex": model_pb2.GUIDED_DECODING_MODE_REGEX,
    "ebnf_grammar": model_pb2.GUIDED_DECODING_MODE_EBNF_GRAMMAR,
    "structural_tag": model_pb2.GUIDED_DECODING_MODE_STRUCTURAL_TAG,
    "json_object": model_pb2.GUIDED_DECODING_MODE_JSON_OBJECT,
}

_INFERENCE_PROBE_TIMEOUT_SECONDS = 30.0
_LOAD_SNAPSHOT_CACHE_SECONDS = 0.1
_MAX_ACTIVE_LOAD_AGE_SECONDS = 30.0


def _abort_quietly(handle: Any, reason: str) -> None:
    """Abort a probe request without letting cleanup mask the original outcome."""
    if handle is None:
        return
    try:
        handle.abort()
    except Exception as error:
        logger.warning(f"OpenEngine {reason}; aborting the probe request failed: {error}")


def _positive_int(value: Any) -> Optional[int]:
    """Return ``value`` as a positive int, else None.

    These limits are proto3 ``optional``: unset means "unknown", which is not
    the same claim as a limit of zero.
    """
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _logprob_capabilities(max_top_n: int | None) -> model_pb2.LogprobCapabilities:
    if max_top_n is None:
        return model_pb2.LogprobCapabilities(supported=False)
    return model_pb2.LogprobCapabilities(
        supported=True,
        candidate_selection_modes=[model_pb2.CANDIDATE_TOKEN_SELECTION_MODE_TOP_N],
        max_top_n=min(max_top_n, MAX_TOP_LOGPROBS),
    )


class OpenEngineControlServicer(openengine_pb2_grpc.ControlServicer):
    """Serve OpenEngine Control RPCs for one TensorRT-LLM engine.

    Args:
        llm: Initialized TensorRT-LLM LLM instance.
        model: Model name this server advertises.
        inference: The paired inference servicer, whose in-flight request table
            backs ``Abort`` and ``GetLoad``.
        kv_transfer_backend: KV cache transfer backend name, when configured.
    """

    def __init__(
        self,
        llm: Any,
        model: str,
        inference: Any,
        kv_transfer_backend: str = "",
        frontend: FrontendClient | None = None,
        instance_id: str | None = None,
    ) -> None:
        self._frontend = frontend
        self._instance_id = (
            instance_id if instance_id is not None else str(getattr(llm, "llm_id", "") or "")
        )
        self._llm = llm
        self._model = model
        self._inference = inference
        self._profiles = getattr(inference, "worker_profiles", None)
        self._routing_facts = None
        if self._profiles is not None and inference.engine_managed_routing:
            # A sidecar can cache discovery for the lifetime of the worker.
            profiles = self._profiles.profiles.values()
            self._routing_facts = replace(
                resolve_engine_facts(llm),
                dp_targeting=False,
                max_batch_size=min(p.max_batch_size for p in profiles),
                max_num_tokens=min(p.max_num_tokens for p in profiles),
            )
        self._kv_transfer_backend = kv_transfer_backend
        self._probe: Optional[asyncio.Future] = None
        self._load_snapshot: dict = {}
        self._load_snapshot_deadline = 0.0
        self._load_snapshot_lock = asyncio.Lock()
        self._load_reporting_enabled = bool(getattr(llm.args, "_enable_routing_load", False))
        self._capacity_reporting_enabled = (
            self._load_reporting_enabled or events_config(llm) is not None
        )

    async def _get_kv_cache_load(self) -> dict:
        """Coalesce concurrent control-plane polls into one engine query."""
        if not self._capacity_reporting_enabled:
            return {}
        now = time.monotonic()
        if now < self._load_snapshot_deadline:
            return self._load_snapshot
        async with self._load_snapshot_lock:
            now = time.monotonic()
            if now >= self._load_snapshot_deadline:
                executor = getattr(self._llm, "_executor", None)
                getter = getattr(executor, "get_kv_cache_load", None)
                self._load_snapshot = await asyncio.to_thread(getter) if callable(getter) else {}
                self._load_snapshot_deadline = time.monotonic() + _LOAD_SNAPSHOT_CACHE_SECONDS
        return self._load_snapshot

    def _engine_is_healthy(self) -> bool:
        """Readiness via the predicate the engine's own HTTP /health uses.

        `check_health()` is stronger than the `is_shutdown()` guard generate_async
        raises on: it drains the executor's error queue, so a fatal error queued
        but not yet promoted is caught, and the proxy polls MPI worker liveness.
        It also covers encode-only engines, where there is no generation executor.
        """
        if getattr(self._inference, "_encoder_cleanup_failed", False):
            return False
        if getattr(getattr(self._inference, "_encoder_cache", None), "failed", False):
            return False
        try:
            return bool(self._llm.check_health())
        except (RuntimeError, ValueError, OSError) as error:
            logger.warning(f"OpenEngine health check reported a failure: {error}")
            return False
        except (TypeError, AttributeError) as error:
            logger.error(f"OpenEngine health check contract failed: {error}")
            return False

    # -- Runtime metadata ---------------------------------------------------

    async def _check_routing_available(self, context: grpc.aio.ServicerContext) -> None:
        if self._profiles is None or self._profiles.state == "ACTIVE":
            return
        if self._routing_facts is None or self._profiles.state == "FAILED":
            await context.abort(grpc.StatusCode.UNAVAILABLE, "Worker profile is not active")

    async def _engine_facts(self, context: grpc.aio.ServicerContext) -> OpenEngineFacts:
        if self._routing_facts is not None:
            return self._routing_facts
        try:
            return resolve_engine_facts(
                self._llm, self._profiles.current if self._profiles else None
            )
        except RemoteCapabilitiesUnavailable as error:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(error))
            raise

    def _live_kv_transfer_backend(self, facts: OpenEngineFacts) -> str:
        if facts.remote is not None:
            return facts.disagg_transfer_backend
        return self._kv_transfer_backend

    @staticmethod
    def _resolve_engine_role(encoder_role: str, facts: OpenEngineFacts) -> server_pb2.EngineRole:
        if encoder_role == "encode":
            return server_pb2.ENGINE_ROLE_ENCODER
        if facts.remote is not None and facts.disagg_supported:
            supports_ctx = facts.supports_disagg_request_type("context_only")
            supports_gen = facts.supports_disagg_request_type("generation_only")
            supports_agg = facts.supports_disagg_request_type("context_and_generation")
            if supports_ctx and not supports_gen and not supports_agg:
                return server_pb2.ENGINE_ROLE_PREFILL
            if supports_gen and not supports_ctx and not supports_agg:
                return server_pb2.ENGINE_ROLE_DECODE
        return server_pb2.ENGINE_ROLE_UNSPECIFIED

    async def GetServerInfo(
        self,
        request: server_pb2.GetServerInfoRequest,
        context: grpc.aio.ServicerContext,
    ) -> server_pb2.ServerInfo:
        facts = await self._engine_facts(context)
        kv_transfer_backend = self._live_kv_transfer_backend(facts)
        profiles = self._profiles
        await self._check_routing_available(context)
        epoch = profiles.epoch if profiles is not None else None
        info = server_pb2.ServerInfo(
            engine_name=_ENGINE_NAME,
            engine_version=str(trtllm_version),
            # P/D phases remain per request for dual-phase workers; single-phase
            # remote disagg engines and encoders advertise their dedicated role.
            engine_role=self._resolve_engine_role(
                getattr(self._inference, "encoder_role", ""), facts
            ),
            instance_id=self._instance_id,
            supported_models=[self._model],
            schema_revision=SCHEMA_REVISION,
            minimum_client_revision=MINIMUM_CLIENT_REVISION,
            schema_release=SCHEMA_RELEASE,
        )

        if profiles is not None:
            info.engine_role = (
                server_pb2.ENGINE_ROLE_PREFILL
                if profiles.current.role == "CONTEXT"
                else server_pb2.ENGINE_ROLE_DECODE
            )
            info.extra.update({"trtllm_worker_profile_control": True})

        parallelism = server_pb2.ParallelismInfo()
        for field, value in (
            ("tensor_parallel_size", facts.tp),
            ("pipeline_parallel_size", facts.pp),
            ("decode_context_parallel_size", facts.cp),
            ("data_parallel_size", facts.routable_dp_size),
        ):
            size = _positive_int(value)
            if size is not None:
                setattr(parallelism, field, size)
        info.parallelism.CopyFrom(parallelism)

        if kv_transfer_backend:
            info.kv_connector.CopyFrom(
                kv_pb2.KvConnectorInfo(
                    enabled=True,
                    transfer_backend=kv_transfer_backend,
                    supports_remote_prefill=True,
                    # KV moves via the context worker's opaque_state, not a
                    # separate decode-pull channel.
                    supports_decode_pull=False,
                    # Abort(kv_session) is UNIMPLEMENTED: KvSessionRef.session_id
                    # is the engine's context request id, not a Generate
                    # request_id, so it cannot be resolved to an in-flight
                    # request. Advertising cleanup a client cannot invoke would
                    # have it drop a prefill whose KV blocks stay pinned.
                    supports_abort_cleanup=False,
                    schema_version=SCHEMA_REVISION,
                )
            )

        capacity = server_pb2.DeploymentCapacity()
        max_batch_size = _positive_int(facts.max_batch_size)
        if max_batch_size is not None:
            capacity.max_running_requests = max_batch_size
        max_num_tokens = _positive_int(facts.max_num_tokens)
        if max_num_tokens is not None:
            capacity.max_batched_tokens = max_num_tokens
        block_size = _positive_int(facts.tokens_per_block)
        if block_size is not None:
            capacity.kv_block_size = block_size
        # Physical KV capacity and publisher endpoints can change with the layout.
        executor = getattr(self._llm, "_executor", None) if self._routing_facts is None else None
        capacity_getter = getattr(executor, "get_kv_cache_capacity", None)
        if callable(capacity_getter):
            kv_capacity = await asyncio.to_thread(capacity_getter)
            local_blocks = _positive_int(kv_capacity.get("maxNumBlocks"))
            if local_blocks is not None and facts.dp_size == 1:
                capacity.total_kv_blocks = local_blocks
            if facts.remote is not None:
                live_block_size = _positive_int(kv_capacity.get("tokensPerBlock"))
                if live_block_size is not None:
                    capacity.kv_block_size = live_block_size
        discovery_getter = getattr(executor, "get_openengine_discovery", None)
        discovery = await asyncio.to_thread(discovery_getter) if callable(discovery_getter) else {}
        events = events_config(self._llm)
        discovery_required = (
            getattr(self._llm.args, "_openengine_discovery", None) is not None
            and events is not None
            and events.enable_kv_cache_events
            and events.publisher == "zmq"
        )
        node = discovery.get("node") if isinstance(discovery, dict) else None
        if discovery_required and (
            not isinstance(node, dict)
            or not node.get("engine_id")
            or not isinstance(node.get("source_owners"), dict)
        ):
            await context.abort(
                grpc.StatusCode.UNAVAILABLE, "OpenEngine node discovery is unavailable"
            )
        if node is not None:
            info.extra.update({"trtllm_node": node})
        info.capacity.CopyFrom(capacity)

        # A rank hint places the first turn; conversation affinity preserves
        # that binding on later turns, even if their hints differ.
        info.extra.update({"trtllm_supports_dp_rank_targeting": facts.supports_dp_targeting})
        info.extra.update(
            {
                "trtllm_supports_subagent_affinity": bool(
                    getattr(self._inference, "subagent_affinity_auth_key", None)
                    and (
                        facts.supports_subagent_affinity
                        if facts.remote is not None
                        else conversation_affinity_enabled(self._llm)
                    )
                )
            }
        )
        if events_config(self._llm) is not None:
            info.extra.update({"trtllm_kv_event_hash_algo": "v2_sha256_64"})
        elif facts.remote is not None and facts.supports_kv_events and facts.kv_hash_algo:
            info.extra.update({"trtllm_kv_event_hash_algo": facts.kv_hash_algo})
        if self._capacity_reporting_enabled:
            snapshot = await self._get_kv_cache_load()
            if snapshot.get("ranks"):
                info.capacity.total_kv_blocks = snapshot["totalKvBlocks"]
            elif facts.routable_dp_size is not None and facts.routable_dp_size > 1:
                await context.abort(
                    grpc.StatusCode.UNAVAILABLE,
                    "Per-rank KV capacity is unavailable",
                )

        if (
            profiles is not None
            and self._routing_facts is None
            and (profiles.state != "ACTIVE" or profiles.epoch != epoch)
        ):
            await context.abort(
                grpc.StatusCode.UNAVAILABLE, "Worker profile changed during discovery"
            )
        return info

    async def GetModelInfo(
        self,
        request: model_pb2.GetModelInfoRequest,
        context: grpc.aio.ServicerContext,
    ) -> model_pb2.ModelInfo:
        # Single-model server: like Generate, any non-empty name resolves to the
        # loaded model.
        media_modalities = self._inference.supported_media_modalities
        info = model_pb2.ModelInfo(
            model_id=self._model,
            served_model_name=self._model,
            # Without a tokenizer the input processor rejects every string prompt.
            supports_text_input=getattr(self._llm, "tokenizer", None) is not None,
            supports_token_ids_input=token_ids_input_supported(self._llm),
            # Generate rejects `lora_name` even on an enable_lora build.
            supports_lora=False,
            supports_multimodal=bool(media_modalities),
            reasoning_parser=str(self._llm.args.reasoning_parser or ""),
        )
        info.extra.update({"trtllm_supported_modalities": sorted(media_modalities)})
        if supports_image_routing(self._llm, media_modalities):
            info.extra.update({"trtllm_image_routing_version": 1})

        facts = await self._engine_facts(context)
        max_seq_len = _positive_int(facts.max_seq_len)
        if max_seq_len is not None:
            info.max_context_length = max_seq_len
        # max_output_tokens stays unset. max_seq_len is the combined input+output
        # window, not an output budget: the real ceiling is max_seq_len minus the
        # prompt, which is per request and cannot be advertised statically.
        # Reporting the window here would tell a client with a 4000-token prompt
        # that it may ask for 4096 more, and Generate would reject it -- the
        # discovery-becomes-a-per-request-failure case this service exists to
        # avoid. Unset means "unknown", which is the honest claim.

        if getattr(self._inference, "encoder_role", "") == "encode":
            info.generation.CopyFrom(
                model_pb2.GenerationCapabilities(
                    prompt_logprobs=model_pb2.LogprobCapabilities(supported=False),
                    output_logprobs=model_pb2.LogprobCapabilities(supported=False),
                    guided_decoding=model_pb2.GuidedDecodingCapabilities(supported=False),
                    max_num_sequences=1,
                )
            )
            return info
        generation = model_pb2.GenerationCapabilities()
        output_top_n: int | None = MAX_TOP_LOGPROBS
        prompt_top_n: int | None = MAX_TOP_LOGPROBS
        if facts.remote is not None:
            logprobs = facts.remote.capabilities.logprobs
            output_top_n = logprobs.max_top_k if logprobs.HasField("max_top_k") else None
            prompt_top_n = logprobs.prompt.max_top_k if logprobs.prompt.supported else None
        generation.output_logprobs.CopyFrom(_logprob_capabilities(output_top_n))
        generation.prompt_logprobs.CopyFrom(_logprob_capabilities(prompt_top_n))
        modes = sorted(
            _MODE_BY_GUIDE_FIELD[field]
            for field in facts.guided_modes
            if field in _MODE_BY_GUIDE_FIELD
        )
        generation.guided_decoding.CopyFrom(
            model_pb2.GuidedDecodingCapabilities(
                supported=bool(modes),
                modes=modes,
            )
        )
        # max_num_sequences stays unset: n > 1 is served by sampling, not beam
        # search, so max_beam_width is not its limit.
        generation.supports_priority = False  # Generate rejects openengine-priority
        generation.supports_stop_in_output = True
        generation.supports_cache_salt = facts.supports_cache_salt
        generation.supports_prefix_cache_bypass = False  # Generate rejects it
        info.generation.CopyFrom(generation)

        return info

    async def GetLoad(
        self,
        request: server_pb2.GetLoadRequest,
        context: grpc.aio.ServicerContext,
    ) -> server_pb2.LoadInfo:
        await self._check_routing_available(context)
        snapshot = await self._get_kv_cache_load() if self._load_reporting_enabled else {}
        if self._load_reporting_enabled and not snapshot.get("ranks"):
            detail = (
                "KV occupancy is enabled but per-rank load rows are unavailable"
                if snapshot
                else "KV occupancy is enabled but no load snapshot is available"
            )
            await context.abort(grpc.StatusCode.UNAVAILABLE, detail)
        try:
            facts_for_load = self._routing_facts or resolve_engine_facts(
                self._llm, self._profiles.current if self._profiles else None
            )
            is_remote = facts_for_load.remote is not None
            logical_dp_size = facts_for_load.routable_dp_size or data_parallel_size(self._llm)
        except RemoteCapabilitiesUnavailable:
            is_remote = True
            logical_dp_size = 0

        if self._frontend is None:
            frontend_running = self._inference.active_request_count()
        else:
            try:
                status = await self._frontend.request("status")
            except CoordinationError as error:
                await context.abort(grpc.StatusCode.UNAVAILABLE, str(error))
            frontend_running = status["count"]

        snapshot_ranks = snapshot.get("ranks") or []
        remote_running = (
            _remote_snapshot_count(snapshot, snapshot_ranks, "runningRequests")
            if is_remote
            else None
        )
        running_requests = remote_running if remote_running is not None else frontend_running
        queued_requests = (
            _remote_snapshot_count(snapshot, snapshot_ranks, "queuedRequests")
            if is_remote
            else None
        )
        sample_time = snapshot.get("timestampUnixNanos", 0)
        if (
            self._load_reporting_enabled
            and (running_requests or queued_requests or frontend_running)
            and (
                not sample_time
                or time.time_ns() - sample_time > _MAX_ACTIVE_LOAD_AGE_SECONDS * 1_000_000_000
            )
        ):
            await context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "KV occupancy sample is stale while requests are active",
            )
        load = server_pb2.LoadInfo(instance_id=self._instance_id)
        load.timestamp_unix_nanos = time.time_ns()
        load.running_requests = running_requests
        if queued_requests is not None:
            load.queued_requests = queued_requests
        used_blocks = _nonneg_int(snapshot.get("usedKvBlocks"), max_value=_MAX_UINT64)
        total_blocks = _nonneg_int(snapshot.get("totalKvBlocks"), max_value=_MAX_UINT64)
        if used_blocks is not None:
            load.used_kv_blocks = used_blocks
        if total_blocks is not None and total_blocks > 0:
            load.total_kv_blocks = total_blocks
        if request.include_per_rank:
            for rank in snapshot_ranks:
                rank_load = load.ranks.add()
                rank_load.data_parallel_rank = int(rank["rank"])
                rank_used = _nonneg_int(rank.get("usedKvBlocks"), max_value=_MAX_UINT64)
                rank_total = _nonneg_int(rank.get("totalKvBlocks"), max_value=_MAX_UINT64)
                rank_running = _nonneg_int(rank.get("runningRequests"))
                rank_queued = _nonneg_int(rank.get("queuedRequests")) if is_remote else None
                if not is_remote and logical_dp_size == 1:
                    rank_running = load.running_requests
                if rank_used is not None:
                    rank_load.used_kv_blocks = rank_used
                if rank_total is not None and rank_total > 0:
                    rank_load.total_kv_blocks = rank_total
                if rank_running is not None:
                    rank_load.running_requests = rank_running
                if rank_queued is not None:
                    rank_load.queued_requests = rank_queued
        return load

    # -- Health and lifecycle ----------------------------------------------

    async def Health(
        self,
        request: lifecycle_pb2.HealthRequest,
        context: grpc.aio.ServicerContext,
    ) -> lifecycle_pb2.HealthResponse:
        checks = [
            lifecycle_pb2.HealthCheck(
                name="grpc",
                state=lifecycle_pb2.HEALTH_STATE_READY,
                message="serving",
            )
        ]

        model_ready = self._engine_is_healthy()
        if self._profiles is not None:
            model_ready = model_ready and self._profiles.state == "ACTIVE"
        if self._frontend is not None:
            try:
                status = await self._frontend.request("status")
                model_ready = model_ready and status["ready"] and not status["stopping"]
            except CoordinationError:
                model_ready = False
        checks.append(
            lifecycle_pb2.HealthCheck(
                name="model",
                state=(
                    lifecycle_pb2.HEALTH_STATE_READY
                    if model_ready
                    else lifecycle_pb2.HEALTH_STATE_NOT_READY
                ),
                message=self._model if model_ready else "engine health check failed",
            )
        )

        try:
            health_facts = resolve_engine_facts(self._llm)
            live_backend = self._live_kv_transfer_backend(health_facts)
        except RemoteCapabilitiesUnavailable:
            live_backend = ""
        if live_backend:
            checks.append(
                lifecycle_pb2.HealthCheck(
                    name="kv_connector",
                    state=lifecycle_pb2.HEALTH_STATE_READY,
                    message=live_backend,
                )
            )

        if request.include_inference_probe and (self._frontend is None or model_ready):
            try:
                checks.append(await self._inference_probe(request.model or self._model))
            except CoordinationError as error:
                await context.abort(grpc.StatusCode.UNAVAILABLE, str(error))

        state = lifecycle_pb2.HEALTH_STATE_READY
        for check in checks:
            if check.state != lifecycle_pb2.HEALTH_STATE_READY:
                state = check.state
                break
        return lifecycle_pb2.HealthResponse(state=state, checks=checks)

    async def _inference_probe(self, model: str) -> lifecycle_pb2.HealthCheck:
        """Run a bounded single-token generation and report it as a check.

        A stuck scheduler is what the probe exists to detect, so an unbounded
        wait would hang the RPC in the one case that matters; every non-success
        exit aborts the request so a repeating probe cannot leak one per attempt.

        Concurrent callers share one probe. A readiness loop polling faster than
        the timeout would otherwise stack a fresh engine request per attempt --
        against exactly the wedged engine that makes them slow -- and those
        requests occupy scheduler slots that GetLoad does not report, so a
        load-balancing router would send the engine more traffic, not less.
        """
        probe = self._probe
        if probe is None or probe.done():
            probe = asyncio.ensure_future(self._run_inference_probe(model))
            self._probe = probe
        return await asyncio.shield(probe)

    async def _run_inference_probe(self, model: str) -> lifecycle_pb2.HealthCheck:
        from tensorrt_llm.sampling_params import SamplingParams

        if self._profiles is not None:
            return lifecycle_pb2.HealthCheck(
                name="inference_probe",
                state=(
                    lifecycle_pb2.HEALTH_STATE_READY
                    if self._profiles.state == "ACTIVE"
                    else lifecycle_pb2.HEALTH_STATE_NOT_READY
                ),
                message="probe not applicable: profiled workers require a disaggregated request",
            )
        if getattr(self._inference, "encoder_role", "") == "encode":
            return lifecycle_pb2.HealthCheck(
                name="inference_probe",
                state=lifecycle_pb2.HEALTH_STATE_READY,
                message=(
                    "probe not applicable: encoder-only engine does not generate tokens; "
                    "inference liveness was not tested"
                ),
            )
        if not token_ids_input_supported(self._llm):
            return lifecycle_pb2.HealthCheck(
                name="inference_probe",
                state=lifecycle_pb2.HEALTH_STATE_READY,
                message=(
                    "probe not applicable: model does not accept token-ID input; "
                    "inference liveness was not tested"
                ),
            )
        try:
            probe_facts = resolve_engine_facts(self._llm)
        except RemoteCapabilitiesUnavailable:
            probe_facts = None
        if (
            probe_facts is not None
            and probe_facts.remote is not None
            and probe_facts.disagg_supported
            and not probe_facts.supports_disagg_request_type("context_and_generation")
        ):
            return lifecycle_pb2.HealthCheck(
                name="inference_probe",
                state=lifecycle_pb2.HEALTH_STATE_READY,
                message=(
                    "probe not applicable: remote disaggregated engine does not "
                    "accept aggregated requests; inference liveness was not tested"
                ),
            )
        handle = None
        reservation = None
        # Counted by GetLoad and reachable by Abort(all_requests): a probe
        # occupies a scheduler slot like any other request, and a router sizing
        # itself on running_requests must see it.
        probe_id = f"__openengine_health_probe__{uuid.uuid4().hex}"
        try:
            if self._frontend is not None:
                reservation = await self._frontend.reserve(probe_id)
                if reservation.aborted:
                    raise RuntimeError("Health probe aborted before submission")
            handle = self._llm.generate_async(
                [1],
                sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
                streaming=False,
            )
            if reservation is not None:
                reservation.bind(handle)
            self._inference.track_request(probe_id, handle)
            await asyncio.wait_for(handle.aresult(), timeout=_INFERENCE_PROBE_TIMEOUT_SECONDS)
            return lifecycle_pb2.HealthCheck(
                name="inference_probe",
                state=lifecycle_pb2.HEALTH_STATE_READY,
                message=model,
            )
        except asyncio.TimeoutError:
            _abort_quietly(handle, "health inference probe timed out")
            return lifecycle_pb2.HealthCheck(
                name="inference_probe",
                state=lifecycle_pb2.HEALTH_STATE_DEGRADED,
                message=(f"probe did not complete within {_INFERENCE_PROBE_TIMEOUT_SECONDS}s"),
            )
        # CancelledError is a BaseException, so `except Exception` misses it.
        except asyncio.CancelledError:
            _abort_quietly(handle, "health inference probe cancelled")
            raise
        except Exception as error:
            _abort_quietly(handle, "health inference probe failed")
            logger.warning(f"OpenEngine health inference probe failed: {error}")
            return lifecycle_pb2.HealthCheck(
                name="inference_probe",
                state=lifecycle_pb2.HEALTH_STATE_DEGRADED,
                message=str(error),
            )
        finally:
            if handle is not None:
                self._inference.untrack_request(probe_id, handle)
            if reservation is not None:
                await asyncio.shield(reservation.release())

    async def Abort(
        self,
        request: lifecycle_pb2.AbortRequest,
        context: grpc.aio.ServicerContext,
    ) -> lifecycle_pb2.AbortResponse:
        target = request.WhichOneof("target")

        if self._frontend is not None and target in ("request_id", "all_requests"):
            fields = {"request_id": request.request_id} if target == "request_id" else {}
            try:
                outcome = await self._frontend.request("abort", **fields)
            except InvalidRequestIdError as error:
                await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
            except CoordinationError as error:
                await context.abort(grpc.StatusCode.UNAVAILABLE, str(error))
            if outcome["failed"]:
                await context.abort(
                    grpc.StatusCode.INTERNAL, f"{outcome['failed']} request(s) could not be aborted"
                )
            return lifecycle_pb2.AbortResponse(
                status=(
                    lifecycle_pb2.ABORT_STATUS_ABORTED
                    if outcome["aborted"]
                    else lifecycle_pb2.ABORT_STATUS_ALREADY_FINISHED
                ),
                message=(
                    request.request_id
                    if target == "request_id"
                    else f"aborted {outcome['aborted']} request(s)"
                ),
            )

        if target == "request_id":
            # AbortStatus has no failure value, and reporting ALREADY_FINISHED
            # for a refused abort would make the caller stop tracking a request
            # that is still running and still holding KV blocks.
            try:
                aborted = self._inference.abort_request_by_id(request.request_id)
            except AbortFailedError as error:
                await context.abort(grpc.StatusCode.INTERNAL, str(error))
                raise  # context.abort raises; keep that explicit for the reader
            # An already-finished or never-seen request is not an error: the
            # caller's intent already holds.
            return lifecycle_pb2.AbortResponse(
                status=(
                    lifecycle_pb2.ABORT_STATUS_ABORTED
                    if aborted
                    else lifecycle_pb2.ABORT_STATUS_ALREADY_FINISHED
                ),
                message=request.request_id,
            )

        if target == "all_requests":
            aborted, failed = self._inference.abort_all_requests()
            if failed:
                await context.abort(
                    grpc.StatusCode.INTERNAL,
                    f"aborted {aborted} request(s); {failed} could not be aborted "
                    "and are still running",
                )
            return lifecycle_pb2.AbortResponse(
                status=(
                    lifecycle_pb2.ABORT_STATUS_ABORTED
                    if aborted
                    else lifecycle_pb2.ABORT_STATUS_ALREADY_FINISHED
                ),
                message=f"aborted {aborted} request(s)",
            )

        if target == "kv_session":
            # session_id is the engine's context request id, not a Generate
            # request_id, so it cannot be resolved to an in-flight request.
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "aborting by kv_session is not supported; abort by request_id",
            )

        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "AbortRequest has no target set")

    # -- Not supported by this engine ---------------------------------------

    async def LoadLora(
        self,
        request: lora_pb2.LoadLoraRequest,
        context: grpc.aio.ServicerContext,
    ) -> lora_pb2.LoadLoraResponse:
        await context.abort(
            grpc.StatusCode.UNIMPLEMENTED,
            "runtime LoRA load is not supported; configure adapters at startup",
        )

    async def UnloadLora(
        self,
        request: lora_pb2.UnloadLoraRequest,
        context: grpc.aio.ServicerContext,
    ) -> lora_pb2.UnloadLoraResponse:
        await context.abort(
            grpc.StatusCode.UNIMPLEMENTED,
            "runtime LoRA unload is not supported; configure adapters at startup",
        )

    async def ListLoras(
        self,
        request: lora_pb2.ListLorasRequest,
        context: grpc.aio.ServicerContext,
    ) -> lora_pb2.ListLorasResponse:
        await context.abort(
            grpc.StatusCode.UNIMPLEMENTED,
            "runtime LoRA enumeration is not supported",
        )

    async def _requested_sources(
        self,
        ranks: Any,
        context: grpc.aio.ServicerContext,
    ) -> list[kv_pb2.KvEventSource]:
        """Return live publisher descriptors for `ranks`, or all ranks when empty.

        Returns an empty list when KV events are disabled: the RPC is
        implemented, there is simply nothing to publish, and a client can tell
        that from "not supported" by the absence of an UNIMPLEMENTED status.
        """
        if events_config(self._llm) is None:
            return []
        executor = getattr(self._llm, "_executor", None)
        getter = getattr(executor, "get_openengine_discovery", None)
        discovery = await asyncio.to_thread(getter) if callable(getter) else {}
        descriptors = discovery.get("sources")
        if descriptors is None:
            await context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "KV event publisher discovery is unavailable",
            )
        sources = [kv_pb2.KvEventSource(**source) for source in descriptors]
        expected_ranks = set(range(data_parallel_size(self._llm)))
        if {source.data_parallel_rank for source in sources} != expected_ranks or len(
            sources
        ) != len(expected_ranks):
            await context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                "KV event publisher discovery is incomplete",
            )
        if not ranks:
            return sources
        by_rank = {source.data_parallel_rank: source for source in sources}
        unknown = sorted(set(ranks) - by_rank.keys())
        if unknown:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"no KV event source for data-parallel rank(s) {unknown}; this engine "
                f"publishes ranks 0..{len(sources) - 1}",
            )
        # Deduplicated and ordered by rank: a client repeating a rank must not
        # get two subscriptions to the same socket.
        return [by_rank[rank] for rank in sorted(set(ranks))]

    async def GetKvEventSources(
        self,
        request: kv_pb2.GetKvEventSourcesRequest,
        context: grpc.aio.ServicerContext,
    ) -> kv_pb2.GetKvEventSourcesResponse:
        sources = await self._requested_sources(request.data_parallel_ranks, context)
        if not sources:
            return kv_pb2.GetKvEventSourcesResponse()
        return kv_pb2.GetKvEventSourcesResponse(sources=sources)

    async def SubscribeKvEvents(
        self,
        request: kv_pb2.SubscribeKvEventsRequest,
        context: grpc.aio.ServicerContext,
    ):
        await context.abort(
            grpc.StatusCode.UNIMPLEMENTED,
            "SubscribeKvEvents is not implemented; use GetKvEventSources and subscribe directly over ZMQ",
        )
