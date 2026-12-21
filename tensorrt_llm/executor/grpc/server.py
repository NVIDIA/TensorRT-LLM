# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin rank-0 direct gRPC engine server assembling C++ Layer 1 and Python Layer 2."""

from __future__ import annotations

import dataclasses
import importlib
import threading
from collections.abc import Callable
from typing import Protocol, cast

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.logger import logger

from .direct_adapter import DirectWorkerAdapter
from .direct_runtime import (
    DirectRuntime,
    DirectRuntimeConfig,
    _NativeServerProto,
    _RingModuleProto,
    _ServiceModuleProto,
)

__all__ = [
    "DirectGrpcEngineServer",
    "DirectGrpcServerConfig",
    "build_default_capabilities",
    "load_direct_grpc_native_modules",
    "make_direct_leader_runner",
]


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
    def update_capabilities_bytes(self, data: bytes) -> None: ...
    def update_load_snapshot(self, snapshot: object) -> None: ...
    def update_kv_capacity_bytes(self, data: bytes) -> None: ...
    @property
    def active_session_count(self) -> int: ...
    @property
    def total_inflight_handles(self) -> int: ...


class _FullServiceModuleProto(_ServiceModuleProto, Protocol):
    ServerHealthState: object
    DirectServerConfig: Callable[[], object]
    LoadSnapshot: Callable[[], object]
    DirectGrpcServer: Callable[[object], _FullNativeServerProto]


@dataclasses.dataclass(frozen=True, slots=True)
class DirectGrpcServerConfig:
    """Configuration for a rank-0 direct gRPC engine server (Agg mode)."""

    endpoint: str = "127.0.0.1:0"
    allow_non_loopback_tcp: bool = False
    host_build: str = ""
    ingress_ring_capacity: int = 8192
    egress_ring_capacity: int = 8192
    max_rows_per_frame: int = 256
    max_frame_bytes: int = 4 << 20
    max_inflight_requests: int = 4096
    max_submit_batch: int = 256
    max_submit_bytes: int = 16 << 20
    max_request_bytes: int = 8 << 20
    max_inline_tensor_bytes: int = 256 << 10
    progress_interval_frames: int = 8
    progress_interval_ms: int = 250
    merge_unconsumed_frames: int = 16
    merge_unconsumed_bytes: int = 1 << 20
    session_soft_unconsumed_bytes: int = 16 << 20
    session_hard_unconsumed_bytes: int = 64 << 20
    session_stall_timeout_ms: int = 30000
    session_handshake_timeout_ms: int = 10000
    max_sessions: int = 256
    session_blob_quota_bytes: int = 64 << 20
    max_receive_message_bytes: int = 64 << 20
    max_send_message_bytes: int = 64 << 20
    runtime_config: DirectRuntimeConfig = dataclasses.field(default_factory=DirectRuntimeConfig)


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
    vocab_size: int = 32000,
    max_seq_len: int = 4096,
    max_num_tokens: int = 4096,
    max_batch_size: int = 256,
    max_beam_width: int = 1,
    max_num_sequences: int = 16,
    max_logprobs_top_k: int | None = 20,
    max_inline_tensor_bytes: int = 256 << 10,
    tp_size: int = 1,
    pp_size: int = 1,
) -> pb.capabilities_pb2.Capabilities:
    """Build a protocol-valid trtllm.engine.v1.Capabilities snapshot for rank-0 Agg serving."""
    any_float = pb.capabilities_pb2.FloatParamDomain(kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY)
    any_u32 = pb.capabilities_pb2.Uint32ParamDomain(kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY)
    any_i32 = pb.capabilities_pb2.Int32ParamDomain(kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY)
    any_u64 = pb.capabilities_pb2.Uint64ParamDomain(kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY)
    caps = pb.capabilities_pb2.Capabilities(
        model=pb.capabilities_pb2.ModelCapabilities(
            name=model_name,
            architecture=architecture,
            engine_name="trtllm-direct-rank0",
            vocab_size=max(1, int(vocab_size)),
            max_seq_len=max(1, int(max_seq_len)),
            max_num_tokens=max(1, int(max_num_tokens)),
            max_batch_size=max(1, int(max_batch_size)),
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
            seed_scope=pb.capabilities_pb2.SEED_SCOPE_PER_REQUEST,
            repetition_penalty=any_float,
            presence_penalty=any_float,
            frequency_penalty=any_float,
            prompt_ignore_length=any_u32,
            no_repeat_ngram_size=any_u32,
            logit_bias=pb.capabilities_pb2.LogitBiasCapability(supported=True),
        ),
        beam=pb.capabilities_pb2.BeamCapabilities(
            max_beam_width=max(1, int(max_beam_width)),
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


def _to_native_config(
    config: DirectGrpcServerConfig,
    service_mod: _FullServiceModuleProto,
) -> object:
    native_cfg = service_mod.DirectServerConfig()
    setattr(native_cfg, "bind_address", config.endpoint)
    setattr(native_cfg, "allow_non_loopback_tcp", bool(config.allow_non_loopback_tcp))
    setattr(native_cfg, "ingress_ring_capacity", int(config.ingress_ring_capacity))
    setattr(native_cfg, "egress_ring_capacity", int(config.egress_ring_capacity))
    setattr(native_cfg, "max_rows_per_frame", int(config.max_rows_per_frame))
    setattr(native_cfg, "max_frame_bytes", int(config.max_frame_bytes))
    setattr(native_cfg, "max_inflight_requests", int(config.max_inflight_requests))
    setattr(native_cfg, "max_submit_batch", int(config.max_submit_batch))
    setattr(native_cfg, "max_submit_bytes", int(config.max_submit_bytes))
    setattr(native_cfg, "max_request_bytes", int(config.max_request_bytes))
    setattr(native_cfg, "max_inline_tensor_bytes", int(config.max_inline_tensor_bytes))
    setattr(native_cfg, "progress_interval_frames", int(config.progress_interval_frames))
    setattr(native_cfg, "progress_interval_ms", int(config.progress_interval_ms))
    setattr(native_cfg, "merge_unconsumed_frames", int(config.merge_unconsumed_frames))
    setattr(native_cfg, "merge_unconsumed_bytes", int(config.merge_unconsumed_bytes))
    setattr(native_cfg, "session_soft_unconsumed_bytes", int(config.session_soft_unconsumed_bytes))
    setattr(native_cfg, "session_hard_unconsumed_bytes", int(config.session_hard_unconsumed_bytes))
    setattr(native_cfg, "session_stall_timeout_ms", int(config.session_stall_timeout_ms))
    setattr(native_cfg, "session_handshake_timeout_ms", int(config.session_handshake_timeout_ms))
    setattr(native_cfg, "max_sessions", int(config.max_sessions))
    setattr(native_cfg, "session_blob_quota_bytes", int(config.session_blob_quota_bytes))
    setattr(native_cfg, "max_receive_message_bytes", int(config.max_receive_message_bytes))
    setattr(native_cfg, "max_send_message_bytes", int(config.max_send_message_bytes))
    setattr(native_cfg, "host_build", str(config.host_build))
    return native_cfg


class DirectGrpcEngineServer:
    """Thin rank-0 direct gRPC engine server combining Layer 1 (C++) and Layer 2 (Python)."""

    def __init__(
        self,
        worker: BaseWorker,
        config: DirectGrpcServerConfig | None = None,
        *,
        capabilities: pb.capabilities_pb2.Capabilities | None = None,
        ring_module: object | None = None,
        service_module: object | None = None,
    ) -> None:
        self._config = config if config is not None else DirectGrpcServerConfig()
        self._ring_mod, self._service_mod = load_direct_grpc_native_modules(
            ring_module=ring_module,
            service_module=service_module,
        )
        native_cfg = _to_native_config(self._config, self._service_mod)
        self._native = self._service_mod.DirectGrpcServer(native_cfg)
        caps = (
            capabilities
            if capabilities is not None
            else build_default_capabilities(
                max_inline_tensor_bytes=self._config.max_inline_tensor_bytes
            )
        )
        self._native.update_capabilities_bytes(caps.SerializeToString())
        self._adapter = DirectWorkerAdapter(worker, on_fatal_error=self.enter_dead)
        self._runtime = DirectRuntime(
            worker=worker,
            native_server=self._native,
            ring_mod=self._ring_mod,
            service_mod=self._service_mod,
            adapter=self._adapter,
            config=self._config.runtime_config,
        )
        self._started = False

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

    def update_capabilities(self, capabilities: pb.capabilities_pb2.Capabilities) -> None:
        self._native.update_capabilities_bytes(capabilities.SerializeToString())

    def update_kv_capacity(self, response: pb.control_pb2.KvCapacityResponse) -> None:
        self._native.update_kv_capacity_bytes(response.SerializeToString())

    def update_load_snapshot(
        self,
        *,
        running_requests: int = 0,
        queued_requests: int = 0,
        kv_blocks_used: int = 0,
        kv_blocks_total: int = 0,
        kv_blocks_host_used: int = 0,
        kv_blocks_host_total: int = 0,
        running_tokens: int = 0,
        waiting_tokens: int = 0,
        prefill_batch_size: int = 0,
        decode_batch_size: int = 0,
        dropped_rows: int = 0,
        kv_blocks_free: int | None = None,
    ) -> None:
        snap = self._service_mod.LoadSnapshot()
        setattr(snap, "running_requests", int(running_requests))
        setattr(snap, "queued_requests", int(queued_requests))
        setattr(snap, "kv_blocks_used", int(kv_blocks_used))
        setattr(snap, "kv_blocks_total", int(kv_blocks_total))
        setattr(snap, "kv_blocks_host_used", int(kv_blocks_host_used))
        setattr(snap, "kv_blocks_host_total", int(kv_blocks_host_total))
        setattr(snap, "running_tokens", int(running_tokens))
        setattr(snap, "waiting_tokens", int(waiting_tokens))
        setattr(snap, "prefill_batch_size", int(prefill_batch_size))
        setattr(snap, "decode_batch_size", int(decode_batch_size))
        setattr(snap, "dropped_rows", int(dropped_rows))
        if kv_blocks_free is not None:
            setattr(snap, "has_kv_blocks_free", True)
            setattr(snap, "kv_blocks_free", int(kv_blocks_free))
        self._native.update_load_snapshot(snap)

    def start(self, *, mark_serving: bool = True, startup_timeout_s: float = 10.0) -> str:
        """Start the C++ gRPC transport and Python ingress loop; returns bound address."""
        if self._started:
            return self.bound_address
        self._native.start()
        try:
            self._runtime.start(timeout_s=startup_timeout_s)
        except BaseException:
            self._native.stop(500)
            raise
        if mark_serving:
            serving_state = getattr(self._service_mod.ServerHealthState, "SERVING")
            self._native.set_health_state(serving_state, "serving")
        self._started = True
        logger.info(f"DirectGrpcEngineServer listening on {self.bound_address}")
        return self.bound_address

    def enter_draining(self, message: str = "host draining") -> None:
        self._native.enter_draining(message)

    def enter_dead(self, message: str = "engine dead") -> None:
        self._native.enter_dead(message)

    def stop(self, *, grace_ms: int = 2000, runtime_timeout_s: float = 10.0) -> None:
        """Idempotently drain and stop both Layer 1 and Layer 2."""
        if not self._started and not self._native.is_running:
            self._runtime.stop(timeout_s=runtime_timeout_s)
            return
        self._started = False
        try:
            self._native.stop(int(grace_ms))
        finally:
            self._runtime.stop(timeout_s=runtime_timeout_s)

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
    on_ready: Callable[[DirectGrpcEngineServer], None] | None = None,
    ring_module: object | None = None,
    service_module: object | None = None,
) -> Callable[[BaseWorker], None]:
    """Build a rank-0 ``leader_runner(worker)`` callable for ``run_direct_worker_main``."""
    effective_stop = stop_event if stop_event is not None else threading.Event()

    def _leader_runner(worker: BaseWorker) -> None:
        server = DirectGrpcEngineServer(
            worker=worker,
            config=config,
            capabilities=capabilities,
            ring_module=ring_module,
            service_module=service_module,
        )
        server.start(mark_serving=True)
        dead_state = getattr(server._service_mod.ServerHealthState, "DEAD")
        try:
            if on_ready is not None:
                on_ready(server)
            while not effective_stop.wait(timeout=0.5):
                if server.native_server.health_state == dead_state:
                    break
                engine = getattr(worker, "engine", None)
                loop_err = getattr(engine, "_event_loop_error", None)
                if loop_err is not None:
                    server.enter_dead(f"Engine event loop error: {loop_err}")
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
            if server.native_server.health_state != dead_state:
                server.enter_draining("rank-0 leader shutting down")
            server.stop()

    return _leader_runner
