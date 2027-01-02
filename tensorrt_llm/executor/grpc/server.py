# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin rank-0 direct gRPC engine server assembling C++ Layer 1 and Python Layer 2."""

from __future__ import annotations

import dataclasses
import functools
import importlib
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, cast

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.worker_capabilities import (
    apply_one_model_spec_dec_restrictions,
    populate_worker_model_metadata,
    populate_worker_parallel_and_kv,
    resolve_worker_vocab_size,
)
from tensorrt_llm.executor.worker_metrics import read_kv_capacity_proto
from tensorrt_llm.logger import logger
from tensorrt_llm.version import __version__

from .blob_service import (
    DirectBlobService,
    DirectBlobServiceConfig,
    _NativeBlobStoreProto,
    validate_uds_socket_permissions,
)
from .control_handler import (
    DirectControlHandler,
    DirectControlHandlerConfig,
    _ControlBridgeProto,
    mask_unsupported_admin_capabilities,
)
from .direct_adapter import DirectWorkerAdapter
from .direct_runtime import (
    DirectRuntime,
    DirectRuntimeConfig,
    _NativeServerProto,
    _RingModuleProto,
    _ServiceModuleProto,
)
from .disagg_handoff import DisaggHandoffConfig, DisaggHandoffManager, _DisaggWireServiceProto
from .lifecycle import DirectRankLifecycleConfig, DirectRankLifecycleSupervisor, LifecycleExitReport

__all__ = [
    "DirectGrpcEngineServer",
    "DirectGrpcServerConfig",
    "build_default_capabilities",
    "load_direct_grpc_native_modules",
    "make_direct_leader_runner",
    "make_supervised_leader_runner",
]

_NATIVE_CONFIG_RENAMES: dict[str, str] = {
    "endpoint": "bind_address",
}
_PYTHON_ONLY_CONFIG_FIELDS: frozenset[str] = frozenset(
    {
        "runtime_config",
        "blob_service_config",
        "control_handler_config",
        "disagg_config",
    }
)
_STOP_FLUSH_SLICE_MS = 1000
_STOP_POLL_STEP_S = 0.005


class _FullNativeServerProto(_NativeServerProto, Protocol):
    def start(self) -> None: ...
    def stop(self, grace_ms: int = 2000) -> None: ...
    @property
    def is_running(self) -> bool: ...
    @property
    def bound_address(self) -> str: ...
    @property
    def bound_port(self) -> int: ...
    @property
    def health_state(self) -> object: ...
    def set_health_state(self, state: object, detail: str = "") -> None: ...
    def enter_draining(self, message: str = "host draining") -> None: ...
    def enter_dead(self, message: str = "engine dead") -> None: ...
    def cancel_all_sessions(self, reason: int = 5) -> int: ...
    def update_capabilities_bytes(self, data: bytes) -> None: ...
    def update_disagg_hmac_keys(self, hmac_keys: Mapping[str, bytes]) -> None: ...
    def update_disagg_hmac_keys_and_capabilities_bytes(
        self, hmac_keys: Mapping[str, bytes], data: bytes
    ) -> None: ...
    def update_load_info_bytes(self, data: bytes) -> None: ...
    def update_kv_capacity_bytes(self, data: bytes) -> None: ...
    def set_startup_metrics(self, metrics_ms: Mapping[str, float]) -> None: ...
    def set_transceiver_health(self, enabled: bool, ok: bool, message: str = "") -> None: ...
    def broadcast_lora_set_changed_bytes(self, data: bytes) -> int: ...
    def push_iteration_stats_bytes(self, data: bytes) -> int: ...
    def blob_store(self) -> _NativeBlobStoreProto: ...
    def control_bridge(self) -> _ControlBridgeProto: ...
    @property
    def active_session_count(self) -> int: ...
    @property
    def total_inflight_handles(self) -> int: ...


class _FullServiceModuleProto(_ServiceModuleProto, _DisaggWireServiceProto, Protocol):
    ServerHealthState: object
    BlobLookupStatus: object
    KvStreamEventKind: object
    DirectServerConfig: Callable[[], object]
    DirectGrpcServer: Callable[[object], _FullNativeServerProto]


@dataclasses.dataclass(frozen=True, slots=True)
class DirectGrpcServerConfig:
    """Configuration for a rank-0 direct gRPC engine server (aggregated mode).

    Fields defaulting to ``None`` inherit the native C++ ``DirectServerConfig``
    defaults so limits have a single source of truth.

    Security note:
        This server binds plaintext ``grpc++_unsecure`` and trusts any client
        able to reach the bound endpoint. For Unix domain sockets, place the
        socket inside a ``0700`` directory owned by the server's user so other
        local accounts cannot connect before socket permissions are narrowed;
        startup enforces that the UDS parent directory is neither group- nor
        other-writable. Enable ``allow_non_loopback_tcp`` only on an isolated,
        trusted network.

    Args:
        endpoint: Bind target: UDS (``unix:///abs/path`` or ``unix:rel/path``)
            or TCP (``host:port``). ``None`` uses C++ default ``"127.0.0.1:0"``.
        allow_non_loopback_tcp: Permit binding plaintext TCP on non-loopback
            interfaces when ``True``.
        host_build: Host build version string reported by ``ControlService.GetInfo``.
            Defaults to ``tensorrt_llm.__version__``.
        ingress_ring_capacity: MPSC ingress ring slot count (power of 2, >= 2).
        egress_ring_capacity: Per-session SPSC egress ring slot count (power of 2, >= 2).
        max_rows_per_frame: Maximum rows coalesced into one ``Frame`` (> 0).
        max_frame_bytes: Target maximum serialized ``Frame`` payload size in bytes (> 0).
        max_inflight_requests: Maximum concurrent in-flight requests per session;
            ``0`` means unlimited.
        max_submit_batch: Maximum requests accepted per ``SubmitBatch`` (> 0).
        max_submit_bytes: Maximum serialized bytes per ``SubmitBatch``;
            ``0`` disables the extra cap beyond gRPC receive limits.
        max_request_bytes: Maximum serialized bytes per ``Request``;
            ``0`` disables the per-request size cap.
        max_inline_tensor_bytes: Maximum inline tensor payload size in bytes.
        progress_interval_frames: Frontend progress ack cadence in frames.
        progress_interval_ms: Frontend progress ack cadence in milliseconds.
        merge_unconsumed_frames: Unconsumed frame threshold enabling coalescing.
        merge_unconsumed_bytes: Unconsumed byte threshold enabling coalescing.
        session_soft_unconsumed_bytes: Soft unconsumed byte watermark (> 0).
        session_hard_unconsumed_bytes: Hard unconsumed byte watermark (> soft and > 64).
        session_stall_timeout_ms: Slow-consumer stall close timeout in milliseconds;
            ``0`` disables the stall watchdog.
        session_handshake_timeout_ms: Handshake deadline in milliseconds;
            ``0`` disables the handshake timeout.
        max_sessions: Maximum concurrent sessions accepted; ``0`` means unlimited.
        max_concurrent_control_rpcs: Maximum concurrent unary ``ControlService`` RPCs;
            ``0`` falls back to C++ default ``64``.
        control_rpc_timeout_ms: Watchdog timeout in milliseconds for deferred
            unary ``ControlService`` RPCs dispatched to Python (also bounds the
            ``Health(probe=true)`` probe timeout); ``0`` disables the timeout
            watchdog.
        session_blob_quota_bytes: Per-session blob quota advertised in ``SessionLimits``.
        max_receive_message_bytes: gRPC maximum inbound message size in bytes.
        max_send_message_bytes: gRPC maximum outbound message size in bytes.
        runtime_config: Tuning parameters for the Python ``DirectRuntime`` event loop.
    """

    endpoint: str | None = None
    allow_non_loopback_tcp: bool | None = None
    host_build: str = __version__
    ingress_ring_capacity: int | None = None
    egress_ring_capacity: int | None = None
    max_rows_per_frame: int | None = None
    max_frame_bytes: int | None = None
    max_inflight_requests: int | None = None
    max_submit_batch: int | None = None
    max_submit_bytes: int | None = None
    max_request_bytes: int | None = None
    max_inline_tensor_bytes: int | None = None
    progress_interval_frames: int | None = None
    progress_interval_ms: int | None = None
    merge_unconsumed_frames: int | None = None
    merge_unconsumed_bytes: int | None = None
    session_soft_unconsumed_bytes: int | None = None
    session_hard_unconsumed_bytes: int | None = None
    session_stall_timeout_ms: int | None = None
    session_handshake_timeout_ms: int | None = None
    max_sessions: int | None = None
    max_concurrent_control_rpcs: int | None = None
    control_rpc_timeout_ms: int | None = None
    session_blob_quota_bytes: int | None = None
    host_blob_quota_bytes: int | None = None
    blob_ttl_ms: int | None = None
    blob_fetch_chunk_bytes: int | None = None
    max_receive_message_bytes: int | None = None
    max_send_message_bytes: int | None = None
    runtime_config: DirectRuntimeConfig = dataclasses.field(default_factory=DirectRuntimeConfig)
    blob_service_config: DirectBlobServiceConfig = dataclasses.field(
        default_factory=DirectBlobServiceConfig
    )
    control_handler_config: DirectControlHandlerConfig = dataclasses.field(
        default_factory=DirectControlHandlerConfig
    )
    disagg_config: DisaggHandoffConfig = dataclasses.field(default_factory=DisaggHandoffConfig)


def load_direct_grpc_native_modules(
    *,
    ring_module: object | None = None,
    service_module: object | None = None,
) -> tuple[_RingModuleProto, _FullServiceModuleProto]:
    """Load the C++20 direct gRPC nanobind modules or fail hard (no ZMQ fallback)."""
    rm = ring_module
    sm = service_module
    if rm is None:
        try:
            rm = importlib.import_module("tensorrt_llm.bindings.internal._direct_ring")
        except ImportError as exc:
            raise RuntimeError(
                "Direct rank-0 gRPC engine server requires the native "
                "tensorrt_llm.bindings.internal._direct_ring extension. "
                "Rebuild TensorRT-LLM with -DTRTLLM_ENABLE_ENGINE_GRPC=ON "
                "(no ZMQ fallback is permitted)."
            ) from exc
    if sm is None:
        try:
            sm = importlib.import_module("tensorrt_llm.bindings.internal._direct_engine_service")
        except ImportError as exc:
            raise RuntimeError(
                "Direct rank-0 gRPC engine server requires the native "
                "tensorrt_llm.bindings.internal._direct_engine_service extension. "
                "Rebuild TensorRT-LLM with -DTRTLLM_ENABLE_ENGINE_GRPC=ON "
                "(no ZMQ fallback is permitted)."
            ) from exc
    return cast(_RingModuleProto, rm), cast(_FullServiceModuleProto, sm)


def build_default_capabilities(
    *,
    model_name: str = "trtllm-direct",
    architecture: str = "",
    vocab_size: int = 0,
    max_seq_len: int = 0,
    max_num_tokens: int = 0,
    max_batch_size: int = 0,
    max_beam_width: int = 0,
    max_num_sequences: int = 16,
    max_logprobs_top_k: int | None = 20,
    max_inline_tensor_bytes: int = 256 << 10,
    tp_size: int = 1,
    pp_size: int = 1,
) -> pb.capabilities_pb2.Capabilities:
    """Build a protocol-valid trtllm.engine.v1.Capabilities snapshot for rank-0 Agg serving.

    Model and beam limits (``vocab_size``, ``max_seq_len``, ``max_num_tokens``,
    ``max_batch_size``, ``max_beam_width``) default to ``0`` (unset) so
    ``DirectGrpcEngineServer`` populates real limits from the worker rather
    than enforcing placeholders.
    """
    any_float = pb.capabilities_pb2.FloatParamDomain(kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY)
    any_u32 = pb.capabilities_pb2.Uint32ParamDomain(kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY)
    any_i32 = pb.capabilities_pb2.Int32ParamDomain(kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY)
    any_u64 = pb.capabilities_pb2.Uint64ParamDomain(kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY)
    caps = pb.capabilities_pb2.Capabilities(
        model=pb.capabilities_pb2.ModelCapabilities(
            name=model_name,
            architecture=architecture,
            engine_name="trtllm-direct-rank0",
            vocab_size=max(0, int(vocab_size)),
            max_seq_len=max(0, int(max_seq_len)),
            max_num_tokens=max(0, int(max_num_tokens)),
            max_batch_size=max(0, int(max_batch_size)),
            chunked_prefill=True,
            stream_interval=1,
        ),
        sampling=pb.capabilities_pb2.SamplingCapabilities(
            max_num_sequences=max(1, int(max_num_sequences)),
            temperature=any_float,
            top_k=any_u32,
            top_p=any_float,
            top_p_decay=any_float,
            top_p_min=any_float,
            top_p_reset_ids=any_i32,
            min_p=any_float,
            seed=any_u64,
            seed_scope=pb.capabilities_pb2.SEED_SCOPE_BATCH_DEPENDENT,
            repetition_penalty=any_float,
            presence_penalty=any_float,
            frequency_penalty=any_float,
            prompt_ignore_length=any_u32,
            no_repeat_ngram_size=any_u32,
            logit_bias=pb.capabilities_pb2.LogitBiasCapability(supported=True),
        ),
        beam=pb.capabilities_pb2.BeamCapabilities(
            max_beam_width=max(0, int(max_beam_width)),
            beam_width=(
                pb.capabilities_pb2.Uint32ParamDomain(
                    kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES,
                    values=[int(max_beam_width)],
                )
                if max_beam_width > 1
                else pb.capabilities_pb2.Uint32ParamDomain(
                    kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
                )
            ),
            length_penalty=any_float,
            early_stopping=any_i32,
            diversity_rate=any_float,
        ),
        stop=pb.capabilities_pb2.StopCapabilities(
            min_tokens=any_u32,
            max_sequences=64,
            max_sequence_len=64,
            bad_sequences=True,
            max_bad_sequences=64,
            max_bad_sequence_len=64,
        ),
        metrics=pb.capabilities_pb2.MetricsCapabilities(
            perf=False,
            decoding_stats=True,
        ),
        disagg=pb.capabilities_pb2.DisaggCapabilities(
            phases=[pb.common_pb2.PHASE_AGGREGATED],
        ),
        parallel=pb.capabilities_pb2.ParallelCapabilities(
            tp=max(1, int(tp_size)),
            pp=max(1, int(pp_size)),
        ),
        tensor=pb.capabilities_pb2.TensorCapabilities(
            deliveries=[pb.common_pb2.TENSOR_DELIVERY_INLINE],
            max_inline_bytes=max(1, int(max_inline_tensor_bytes)),
        ),
    )
    if max_logprobs_top_k is not None:
        caps.logprobs.max_top_k = max(0, int(max_logprobs_top_k))
        caps.logprobs.rank = True
        caps.logprobs.modes.extend(
            [pb.request_pb2.LOGPROBS_MODE_RAW, pb.request_pb2.LOGPROBS_MODE_PROCESSED]
        )
    return caps


def _pos_int(value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 0


def _merge_limit(caller_val: int, worker_val: int) -> int:
    if worker_val > 0:
        return min(caller_val, worker_val) if caller_val > 0 else worker_val
    return caller_val if caller_val > 0 else 0


def _apply_worker_capabilities(
    worker: object,
    capabilities: pb.capabilities_pb2.Capabilities,
) -> pb.capabilities_pb2.Capabilities:
    """Copy ``capabilities`` and overlay the worker's real model, parallel, KV, and sampler limits."""
    out = pb.capabilities_pb2.Capabilities()
    out.CopyFrom(capabilities)

    engine = getattr(worker, "engine", None)
    llm_args = getattr(worker, "llm_args", None)
    model_engine = getattr(engine, "model_engine", None)
    model = getattr(model_engine, "model", None)

    worker_vocab = resolve_worker_vocab_size(worker) or 0
    out.model.vocab_size = _merge_limit(int(out.model.vocab_size), worker_vocab)

    worker_max_seq_len = _pos_int(getattr(worker, "max_seq_len", None))
    out.model.max_seq_len = _merge_limit(int(out.model.max_seq_len), worker_max_seq_len)

    worker_max_num_tokens = _pos_int(getattr(llm_args, "max_num_tokens", None))
    out.model.max_num_tokens = _merge_limit(int(out.model.max_num_tokens), worker_max_num_tokens)

    worker_max_batch_size = _pos_int(getattr(llm_args, "max_batch_size", None))
    out.model.max_batch_size = _merge_limit(int(out.model.max_batch_size), worker_max_batch_size)

    try:
        populate_worker_model_metadata(worker, model, out, preserve_existing=True)
    except (OSError, ValueError, TypeError, OverflowError, NotImplementedError) as exc:
        logger.warning(f"Cannot overlay worker model metadata onto direct capabilities: {exc!r}")

    worker_max_active = _pos_int(getattr(engine, "max_num_active_requests", None))
    if worker_max_active > 0:
        out.sampling.max_num_sequences = _merge_limit(
            int(out.sampling.max_num_sequences), worker_max_active
        )

    capacity: pb.control_pb2.KvCapacityResponse | None = None
    try:
        capacity = read_kv_capacity_proto(worker)
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning(f"Cannot read worker KV capacity for direct capabilities: {exc}")
    tp_size, adp_enabled = populate_worker_parallel_and_kv(
        worker, out, capacity=capacity, preserve_existing=True
    )
    eff_tp = tp_size or int(out.parallel.tp)
    eff_adp = adp_enabled or bool(out.parallel.attention_dp_enabled)
    if eff_adp and eff_tp > 1 and out.kv.events.mode != pb.capabilities_pb2.KV_EVENTS_MODE_NONE:
        logger.warning(
            "Disabling KV cache events in direct gRPC capabilities because "
            f"attention_dp_enabled=True with tp={eff_tp} > 1 only exposes rank-0 events"
        )
        out.kv.events.mode = pb.capabilities_pb2.KV_EVENTS_MODE_NONE

    mask_unsupported_admin_capabilities(worker, out)
    if out.lora.preload and not (
        callable(getattr(worker, "load_lora_adapter", None))
        and callable(getattr(worker, "unload_lora_adapter", None))
    ):
        out.lora.preload = False

    worker_beam_width = _pos_int(getattr(llm_args, "max_beam_width", None))
    eff_beam_width = _merge_limit(int(out.beam.max_beam_width), worker_beam_width)
    if eff_beam_width == 0:
        eff_beam_width = 1
    out.beam.max_beam_width = eff_beam_width
    if eff_beam_width > 1:
        out.beam.beam_width.CopyFrom(
            pb.capabilities_pb2.Uint32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES,
                values=[eff_beam_width],
            )
        )
    else:
        out.beam.beam_width.CopyFrom(
            pb.capabilities_pb2.Uint32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED,
            )
        )

    if apply_one_model_spec_dec_restrictions(worker, out):
        # Preserve caller opt-outs on direct capabilities snapshots.
        if not capabilities.sampling.logit_bias.supported:
            out.sampling.logit_bias.supported = False
            out.sampling.logit_bias.max_entries = 0
        if not capabilities.stop.bad_sequences:
            out.stop.bad_sequences = False
            out.stop.max_bad_sequences = 0
            out.stop.max_bad_sequence_len = 0
        if not capabilities.logprobs.HasField("max_top_k") or (
            capabilities.logprobs.modes
            and pb.request_pb2.LOGPROBS_MODE_RAW not in capabilities.logprobs.modes
        ):
            out.logprobs.ClearField("max_top_k")
            del out.logprobs.modes[:]
    return out


def _uds_filesystem_path(bound_address: str) -> str | None:
    if bound_address.startswith("unix-abstract:"):
        return None
    if bound_address.startswith("unix:///"):
        return bound_address[len("unix://") :]
    if bound_address.startswith("unix:"):
        path = bound_address[len("unix:") :]
        return path if path else None
    return None


def _worker_supports_handoff_release(worker: object) -> bool:
    fn = getattr(worker, "supports_logical_context_cancellation", None)
    if not callable(fn):
        return False
    try:
        return fn() is True
    except Exception:
        return False


def _worker_supports_remote_tail(worker: object) -> bool:
    engine = getattr(worker, "engine", None)
    model_engine = getattr(engine, "model_engine", None)
    causal_model = getattr(model_engine, "model", None)
    if causal_model is None:
        return False
    inner = getattr(causal_model, "model", None)
    target = inner if inner is not None else causal_model
    return (
        getattr(target, "disagg_remote_tail_replay", False) is True
        and getattr(target, "disagg_context_only", False) is not True
    )


def _apply_disagg_integrity(
    caps: pb.capabilities_pb2.Capabilities,
    disagg_manager: DisaggHandoffManager,
    *,
    key_ids: Sequence[str] | None = None,
) -> None:
    """Synchronize Capabilities.disagg.integrity with the live DisaggHandoffManager key set."""
    if not disagg_manager.enabled:
        return
    active_keys = disagg_manager.hmac_key_ids() if key_ids is None else tuple(key_ids)
    if active_keys or disagg_manager.config.require_hmac:
        caps.disagg.integrity.scheme = pb.capabilities_pb2.INTEGRITY_SCHEME_HMAC_SHA256
    else:
        caps.disagg.integrity.scheme = pb.capabilities_pb2.INTEGRITY_SCHEME_NONE
    del caps.disagg.integrity.key_ids[:]
    caps.disagg.integrity.key_ids.extend(active_keys)


def _apply_disagg_capabilities(
    caps: pb.capabilities_pb2.Capabilities,
    disagg_cfg: DisaggHandoffConfig,
    *,
    supports_release: bool = False,
    supports_remote_tail: bool = False,
) -> None:
    """Populate Capabilities.disagg fields when disagg_config.enabled is True."""
    if not disagg_cfg.enabled:
        return
    dc = caps.disagg
    dc.transfer_backend = disagg_cfg.transfer_backend or "NIXL"
    dc.instance_id = disagg_cfg.instance_id
    agg_only = not dc.phases or all(p == pb.common_pb2.PHASE_AGGREGATED for p in dc.phases)
    if agg_only:
        del dc.phases[:]
        cfg_has_disagg = any(p != int(pb.common_pb2.PHASE_AGGREGATED) for p in disagg_cfg.phases)
        if cfg_has_disagg:
            dc.phases.extend(int(p) for p in disagg_cfg.phases)
        else:
            dc.phases.extend(
                [
                    pb.common_pb2.PHASE_AGGREGATED,
                    pb.common_pb2.PHASE_CONTEXT_ONLY,
                    pb.common_pb2.PHASE_GENERATION_ONLY,
                ]
            )
    if not dc.schedule_styles:
        dc.schedule_styles.append(pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST)
    if dc.handoff_ttl_ms == 0 and disagg_cfg.handoff_ttl_ms > 0:
        dc.handoff_ttl_ms = int(disagg_cfg.handoff_ttl_ms)
    # gen_max_wait_ms applies only to streaming generation legs.
    if dc.gen_max_wait_ms == 0 and disagg_cfg.gen_max_wait_ms > 0:
        dc.gen_max_wait_ms = int(disagg_cfg.gen_max_wait_ms)
    if dc.max_handoff_bytes == 0 and disagg_cfg.max_handoff_bytes > 0:
        dc.max_handoff_bytes = int(disagg_cfg.max_handoff_bytes)
    if dc.max_num_sequences == 0:
        dc.max_num_sequences = 1
    dc.supports_release = supports_release
    dc.remote_tail = supports_remote_tail
    dc.ctx_forces_single_token = True
    if not dc.digest_versions:
        dc.digest_versions.append(1)


def _to_native_config(
    config: DirectGrpcServerConfig,
    service_mod: _FullServiceModuleProto,
) -> object:
    native_cfg = service_mod.DirectServerConfig()
    for cfg_field in dataclasses.fields(config):
        if cfg_field.name in _PYTHON_ONLY_CONFIG_FIELDS:
            continue
        value = getattr(config, cfg_field.name)
        if value is None:
            continue
        native_attr = _NATIVE_CONFIG_RENAMES.get(cfg_field.name, cfg_field.name)
        setattr(native_cfg, native_attr, value)
    return native_cfg


class DirectGrpcEngineServer:
    """Thin rank-0 direct gRPC engine server combining Layer 1 (C++) and Layer 2 (Python).

    Args:
        worker: Fresh rank-0 ``BaseWorker`` without a registered result queue.
        config: Optional ``DirectGrpcServerConfig`` overriding native defaults.
        capabilities: Optional ``trtllm.engine.v1.Capabilities`` snapshot;
            worker model metadata, limits (vocab, seq, batch, beam, max_num_sequences),
            parallel/KV fields, and one-model spec-dec restrictions are overlaid
            onto a copy without mutating the caller's message (preserving caller
            opt-outs, caller-supplied ``caps.tokenizer``, and tighter numeric limits).
        ring_module: Optional preloaded ``_direct_ring`` extension module.
        service_module: Optional preloaded ``_direct_engine_service`` module.
    """

    def __init__(
        self,
        worker: BaseWorker,
        config: DirectGrpcServerConfig | None = None,
        *,
        capabilities: pb.capabilities_pb2.Capabilities | None = None,
        ring_module: object | None = None,
        service_module: object | None = None,
    ) -> None:
        self._worker = worker
        self._config = config if config is not None else DirectGrpcServerConfig()
        self._ring_mod, self._service_mod = load_direct_grpc_native_modules(
            ring_module=ring_module,
            service_module=service_module,
        )
        native_cfg = _to_native_config(self._config, self._service_mod)
        self._native = self._service_mod.DirectGrpcServer(native_cfg)
        effective_max_inline = _pos_int(getattr(native_cfg, "max_inline_tensor_bytes", None)) or (
            256 << 10
        )
        effective_egress_cap = _pos_int(getattr(native_cfg, "egress_ring_capacity", None)) or 8192
        disagg_cfg = self._config.disagg_config
        self._disagg_manager = DisaggHandoffManager(
            config=disagg_cfg,
            service_mod=self._service_mod,
        )
        self._supports_disagg_release = (
            _worker_supports_handoff_release(worker) if disagg_cfg.enabled else False
        )
        self._supports_remote_tail = (
            _worker_supports_remote_tail(worker) if disagg_cfg.enabled else False
        )
        base_caps = (
            capabilities
            if capabilities is not None
            else build_default_capabilities(
                max_inline_tensor_bytes=effective_max_inline,
            )
        )
        merged_caps = _apply_worker_capabilities(worker, base_caps)
        _apply_disagg_capabilities(
            merged_caps,
            disagg_cfg,
            supports_release=self._supports_disagg_release,
            supports_remote_tail=self._supports_remote_tail,
        )
        _apply_disagg_integrity(merged_caps, self._disagg_manager)
        self._caps = merged_caps
        if disagg_cfg.hmac_keys:
            self._native.update_disagg_hmac_keys(dict(disagg_cfg.hmac_keys))
        self._native.update_capabilities_bytes(merged_caps.SerializeToString())
        self._blob_service = DirectBlobService(
            self._native.blob_store(),
            blob_lookup_status_enum=self._service_mod.BlobLookupStatus,
            config=self._config.blob_service_config,
        )
        self._adapter = DirectWorkerAdapter(worker, on_fatal_error=self.enter_dead)
        self._runtime = DirectRuntime(
            worker=worker,
            native_server=self._native,
            ring_mod=self._ring_mod,
            service_mod=self._service_mod,
            adapter=self._adapter,
            config=self._config.runtime_config,
            egress_ring_capacity=effective_egress_cap,
            vocab_size=(int(merged_caps.model.vocab_size) or None),
            disagg_manager=self._disagg_manager,
            blob_service=self._blob_service,
        )
        raw_ctrl_timeout: object = getattr(native_cfg, "control_rpc_timeout_ms", None)
        ctrl_timeout_ms = (
            raw_ctrl_timeout
            if isinstance(raw_ctrl_timeout, int) and not isinstance(raw_ctrl_timeout, bool)
            else 5000
        )
        health_probe_fn: Callable[[], tuple[bool, str]] = (
            functools.partial(
                self._runtime.run_health_probe,
                timeout_s=max(0.05, (ctrl_timeout_ms / 1000.0) * 0.8),
            )
            if ctrl_timeout_ms > 0
            else self._runtime.run_health_probe
        )
        max_send_bytes = _pos_int(getattr(native_cfg, "max_send_message_bytes", None)) or None
        self._control_handler = DirectControlHandler(
            worker=worker,
            native_server=self._native,
            kv_stream_event_kind_enum=self._service_mod.KvStreamEventKind,
            capabilities=merged_caps,
            blob_service=self._blob_service,
            disagg_manager=self._disagg_manager,
            health_probe_fn=health_probe_fn,
            cancel_context_fn=lambda sid, h: self._runtime.cancel_request(
                sid, h, int(pb.common_pb2.CANCEL_REASON_HANDOFF_RELEASED)
            ),
            config=self._config.control_handler_config,
            max_send_message_bytes=max_send_bytes,
        )
        self._caps_lock = threading.Lock()
        self._started = False
        self._draining = False

    @property
    def native_server(self) -> _FullNativeServerProto:
        return self._native

    @property
    def runtime(self) -> DirectRuntime:
        return self._runtime

    @property
    def adapter(self) -> DirectWorkerAdapter:
        return self._adapter

    @property
    def blob_service(self) -> DirectBlobService:
        return self._blob_service

    @property
    def disagg_manager(self) -> DisaggHandoffManager:
        return self._disagg_manager

    @property
    def control_handler(self) -> DirectControlHandler:
        return self._control_handler

    @property
    def bound_address(self) -> str:
        return self._native.bound_address

    @property
    def bound_port(self) -> int:
        return self._native.bound_port

    @property
    def is_running(self) -> bool:
        return self._native.is_running

    @property
    def active_session_count(self) -> int:
        return self._native.active_session_count

    @property
    def total_inflight_handles(self) -> int:
        return self._native.total_inflight_handles

    def _publish_capabilities_locked(
        self,
        caps: pb.capabilities_pb2.Capabilities,
        *,
        key_ids: Sequence[str] | None = None,
        hmac_keys_atomic: Mapping[str, bytes] | None = None,
    ) -> None:
        """Atomically publish capabilities (and optional HMAC keys) while preserving loaded LoRAs."""
        caps_copy = pb.capabilities_pb2.Capabilities()
        caps_copy.CopyFrom(caps)
        _apply_disagg_integrity(caps_copy, self._disagg_manager, key_ids=key_ids)

        def _apply_native(caps_bytes: bytes) -> None:
            if hmac_keys_atomic is not None:
                combined = getattr(
                    self._native, "update_disagg_hmac_keys_and_capabilities_bytes", None
                )
                if callable(combined):
                    combined(hmac_keys_atomic, caps_bytes)
                    return
                self._native.update_disagg_hmac_keys(hmac_keys_atomic)
            self._native.update_capabilities_bytes(caps_bytes)

        self._control_handler.update_capabilities(caps_copy, apply_native=_apply_native)
        self._caps = caps_copy

    def update_capabilities(self, capabilities: pb.capabilities_pb2.Capabilities) -> None:
        with self._caps_lock:
            merged = _apply_worker_capabilities(self._worker, capabilities)
            _apply_disagg_capabilities(
                merged,
                self._config.disagg_config,
                supports_release=self._supports_disagg_release,
                supports_remote_tail=self._supports_remote_tail,
            )
            self._publish_capabilities_locked(merged)
            self._runtime.set_vocab_size(int(merged.model.vocab_size) or None)

    def update_disagg_hmac_keys(
        self,
        hmac_keys: Mapping[str, bytes],
        *,
        signing_key_id: str | None = None,
    ) -> None:
        with self._caps_lock:
            cleaned, resolved_kid, ordered_ids = self._disagg_manager.validate_hmac_keys(
                hmac_keys, signing_key_id=signing_key_id
            )
            if self._config.disagg_config.enabled:
                self._publish_capabilities_locked(
                    self._caps, key_ids=ordered_ids, hmac_keys_atomic=cleaned
                )
            else:
                self._native.update_disagg_hmac_keys(cleaned)
            self._disagg_manager.update_hmac_keys(cleaned, signing_key_id=resolved_kid)

    def set_startup_metrics(self, metrics_ms: Mapping[str, float]) -> None:
        self._native.set_startup_metrics(dict(metrics_ms))

    def set_transceiver_health(self, enabled: bool, ok: bool, message: str = "") -> None:
        self._native.set_transceiver_health(enabled, ok, message)

    def update_kv_capacity(self, response: pb.control_pb2.KvCapacityResponse) -> None:
        self._native.update_kv_capacity_bytes(response.SerializeToString())

    def update_load_info_bytes(self, payload: bytes) -> None:
        """Publish a serialized ``trtllm.engine.v1.LoadInfo`` snapshot for ``GetLoad``."""
        self._native.update_load_info_bytes(payload)

    def start(self, *, mark_serving: bool = True, startup_timeout_s: float = 10.0) -> str:
        """Start the C++ gRPC transport, control handler, and Python ingress loop."""
        if self._started:
            return self.bound_address
        self._draining = False
        self._native.start()
        try:
            uds_path = _uds_filesystem_path(self._native.bound_address)
            if uds_path:
                validate_uds_socket_permissions(uds_path)
            self._runtime.start(timeout_s=startup_timeout_s)
            self._control_handler.start()
            if mark_serving:
                serving_state = getattr(self._service_mod.ServerHealthState, "SERVING")
                self._native.set_health_state(serving_state, "serving")
        except BaseException:
            try:
                self._control_handler.stop(timeout_s=min(5.0, max(0.1, float(startup_timeout_s))))
            except Exception as ctrl_exc:
                logger.warning(
                    f"Failed to stop DirectControlHandler during startup rollback: {ctrl_exc}"
                )
            try:
                self._native.stop(500)
            except Exception as stop_exc:
                logger.warning(f"Failed to stop native server during startup rollback: {stop_exc}")
            try:
                self._runtime.stop(timeout_s=min(5.0, max(0.1, float(startup_timeout_s))))
            except Exception as rt_exc:
                logger.warning(f"Failed to stop DirectRuntime during startup rollback: {rt_exc}")
            raise
        self._started = True
        logger.info(f"DirectGrpcEngineServer listening on {self.bound_address}")
        return self.bound_address

    def enter_draining(self, message: str = "host draining") -> None:
        self._draining = True
        self._native.enter_draining(message)

    def enter_dead(self, message: str = "engine dead") -> None:
        self._native.enter_dead(message)

    def _poll_inflight_zero(self, deadline: float, dead_state: object) -> bool:
        while self._native.total_inflight_handles > 0:
            if self._native.health_state == dead_state or not self._runtime.is_alive:
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            time.sleep(min(_STOP_POLL_STEP_S, remaining))
        return True

    def stop(self, *, grace_ms: int = 2000, runtime_timeout_s: float = 10.0) -> None:
        """Idempotently drain in-flight requests and stop both Layer 1 and Layer 2.

        Requests still running after the drain phase are cancelled with
        ``CANCEL_REASON_SHUTDOWN``. Any request the engine has not cancelled
        within the post-cancel wait window ends with ``ENGINE_DEAD`` once the
        native transport closes session outboxes.

        Args:
            grace_ms: Total drain and shutdown grace budget in milliseconds.
                The budget is partitioned into a graceful drain window of
                ``grace_ms - flush_slice_ms`` and a post-cancel flush slice of
                ``flush_slice_ms = min(1000, max(1, grace_ms // 2))`` (for the
                default ``grace_ms=2000``: up to 1000 ms for in-flight requests
                to finish naturally, followed by ``cancel_all_sessions`` with up
                to 800 ms waiting for cancelled requests to emit final rows and
                at least 200 ms reserved for native transport teardown).
            runtime_timeout_s: Maximum seconds to wait for the Python runtime
                thread to join after stopping the native transport.
        """
        if not self._started and not self._native.is_running:
            self._control_handler.stop(timeout_s=runtime_timeout_s)
            self._runtime.stop(timeout_s=runtime_timeout_s)
            self._blob_service.close()
            return
        self._started = False
        dead_state = getattr(self._service_mod.ServerHealthState, "DEAD")
        not_serving_state = getattr(self._service_mod.ServerHealthState, "NOT_SERVING")
        effective_grace_ms = max(0, int(grace_ms))
        flush_slice_ms = (
            min(_STOP_FLUSH_SLICE_MS, max(1, effective_grace_ms // 2))
            if effective_grace_ms > 0
            else 0
        )
        drain_budget_ms = max(0, effective_grace_ms - flush_slice_ms)
        native_grace_ms = flush_slice_ms

        try:
            if not self._draining and self._native.health_state not in (
                dead_state,
                not_serving_state,
            ):
                self.enter_draining("server shutting down")

            if self._native.health_state != dead_state and self._runtime.is_alive:
                drain_deadline = time.monotonic() + (drain_budget_ms / 1000.0)
                drained = self._poll_inflight_zero(drain_deadline, dead_state)
                if (
                    not drained
                    and self._native.total_inflight_handles > 0
                    and self._native.health_state != dead_state
                    and self._runtime.is_alive
                ):
                    self._native.cancel_all_sessions(int(pb.common_pb2.CANCEL_REASON_SHUTDOWN))
                    if flush_slice_ms > 0:
                        slice_start = time.monotonic()
                        cancel_wait_ms = max(1, flush_slice_ms - min(200, flush_slice_ms // 2))
                        self._poll_inflight_zero(
                            slice_start + (cancel_wait_ms / 1000.0),
                            dead_state,
                        )
                        elapsed_ms = int((time.monotonic() - slice_start) * 1000.0)
                        native_grace_ms = max(1, flush_slice_ms - elapsed_ms)

            self._native.stop(int(native_grace_ms))
        finally:
            self._control_handler.stop(timeout_s=runtime_timeout_s)
            self._runtime.stop(timeout_s=runtime_timeout_s)
            self._blob_service.close()

    def __enter__(self) -> DirectGrpcEngineServer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()


def make_direct_leader_runner(
    config: DirectGrpcServerConfig,
    *,
    capabilities: pb.capabilities_pb2.Capabilities | None = None,
    stop_event: threading.Event | None = None,
    stop_grace_ms: int = 2000,
    on_ready: Callable[[DirectGrpcEngineServer], None] | None = None,
    ring_module: object | None = None,
    service_module: object | None = None,
) -> Callable[[BaseWorker], None]:
    """Build a rank-0 ``leader_runner(worker)`` callable for ``direct_worker_main``.

    Args:
        config: Direct gRPC server configuration.
        capabilities: Optional ``trtllm.engine.v1.Capabilities`` snapshot; when
            ``None``, defaults are merged with the worker's model limits.
        stop_event: Optional event signalling the leader runner to drain and exit.
            When set, ``server.stop(grace_ms=stop_grace_ms)`` splits the grace
            budget between graceful drain and post-cancel flush (with default
            ``stop_grace_ms=2000``: 1000 ms drain, up to 800 ms post-cancel wait,
            and at least 200 ms native teardown).
        stop_grace_ms: Total shutdown grace budget in milliseconds passed to
            ``DirectGrpcEngineServer.stop(grace_ms=...)``.
        on_ready: Optional callback invoked with the started server once serving.
        ring_module: Optional preloaded ``_direct_ring`` extension module.
        service_module: Optional preloaded ``_direct_engine_service`` module.

    Returns:
        Callable accepting the initialized rank-0 ``BaseWorker``.
    """
    effective_stop = stop_event if stop_event is not None else threading.Event()

    def _leader_runner(worker: BaseWorker) -> None:
        server = DirectGrpcEngineServer(
            worker=worker,
            config=config,
            capabilities=capabilities,
            ring_module=ring_module,
            service_module=service_module,
        )
        dead_state = getattr(server._service_mod.ServerHealthState, "DEAD")
        try:
            server.start(mark_serving=True)
            if on_ready is not None:
                on_ready(server)
            while not effective_stop.wait(timeout=0.1):
                if server.native_server.health_state == dead_state:
                    break
                if not server.runtime.is_alive:
                    err = server.runtime.run_error
                    server.enter_dead(
                        f"DirectRuntime stopped unexpectedly: {err}"
                        if err is not None
                        else "DirectRuntime thread exited"
                    )
                    break
        except KeyboardInterrupt:
            pass
        finally:
            if server.is_running and server.native_server.health_state != dead_state:
                server.enter_draining("rank-0 leader shutting down")
            server.stop(grace_ms=stop_grace_ms)

    return _leader_runner


def make_supervised_leader_runner(
    config: DirectGrpcServerConfig,
    *,
    lifecycle_config: DirectRankLifecycleConfig | None = None,
    capabilities: pb.capabilities_pb2.Capabilities | None = None,
    stop_event: threading.Event | None = None,
    peer_health_fn: Callable[[], tuple[bool, str]] | None = None,
    on_ready: Callable[[DirectGrpcEngineServer], None] | None = None,
    on_rank_death: Callable[[str], None] | None = None,
    on_exit: Callable[[LifecycleExitReport], None] | None = None,
    ring_module: object | None = None,
    service_module: object | None = None,
) -> Callable[[BaseWorker], LifecycleExitReport]:
    """Build a lifecycle-supervised rank-0 leader runner with signal/drain/rank-death handling."""
    _rm, sm = load_direct_grpc_native_modules(
        ring_module=ring_module,
        service_module=service_module,
    )
    dead_state = getattr(sm.ServerHealthState, "DEAD")

    def _supervised_runner(worker: BaseWorker) -> LifecycleExitReport:
        created: list[DirectGrpcEngineServer] = []

        def _build() -> DirectGrpcEngineServer:
            srv = DirectGrpcEngineServer(
                worker=worker,
                config=config,
                capabilities=capabilities,
                ring_module=ring_module,
                service_module=service_module,
            )
            created.append(srv)
            return srv

        def _active_handoffs() -> int:
            return created[0].disagg_manager.active_handoffs_count() if created else 0

        def _ready_adapter(srv: object) -> None:
            if on_ready is not None and isinstance(srv, DirectGrpcEngineServer):
                on_ready(srv)

        supervisor = DirectRankLifecycleSupervisor(
            config=lifecycle_config,
            stop_event=stop_event,
            peer_health_fn=peer_health_fn,
            active_handoffs_fn=_active_handoffs,
            on_ready=_ready_adapter if on_ready is not None else None,
            on_rank_death=on_rank_death,
        )
        report = supervisor.run(_build, dead_state=dead_state)
        if on_exit is not None:
            on_exit(report)
        return report

    return _supervised_runner
