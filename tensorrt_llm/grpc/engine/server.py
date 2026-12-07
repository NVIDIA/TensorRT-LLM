# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EngineGrpcServer (grpc.aio / native C++) and launch_engine_grpc_server entry point for trtllm.engine.v1 (v1.1)."""

from __future__ import annotations

import asyncio
import gc
import ipaddress
import logging
import os
import signal
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from types import FrameType

import grpc
from google.protobuf.message import Message as ProtoMessage
from grpc_health.v1 import health_pb2_grpc

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs
from tensorrt_llm.logger import logger as tllm_logger

from .blob_store import (
    DEFAULT_BLOB_TTL_MS,
    DEFAULT_CHUNK_BYTES,
    DEFAULT_HOST_BLOB_QUOTA_BYTES,
    DEFAULT_SESSION_BLOB_QUOTA_BYTES,
    BlobServiceServicer,
    BlobStore,
)
from .capabilities import CapabilitiesBuilder
from .control_servicer import ControlServiceServicer, LoraRegistry
from .health import EngineHealthServicer
from .native_server import NativeEngineTransport, is_native_available
from .session_servicer import SessionServiceServicer

logger = logging.getLogger(__name__)

_MAX_MESSAGE_BYTES = 64 * 1024 * 1024  # 64 MiB
_HEALTH_CHECK_INTERVAL_SECONDS = 1.0
_HEALTH_CHECK_TIMEOUT_SECONDS = 5.0

_SERVER_OPTIONS: list[tuple[str, int]] = [
    ("grpc.max_receive_message_length", _MAX_MESSAGE_BYTES),
    ("grpc.max_send_message_length", _MAX_MESSAGE_BYTES),
    ("grpc.keepalive_time_ms", 30_000),
    ("grpc.keepalive_timeout_ms", 10_000),
    ("grpc.keepalive_permit_without_calls", 1),
    ("grpc.http2.max_pings_without_data", 0),
    ("grpc.http2.min_recv_ping_interval_without_data_ms", 10_000),
    ("grpc.http2.bdp_probe", 1),
    ("grpc.http2.lookahead_bytes", 4 * 1024 * 1024),
    ("grpc.so_reuseport", 0),
]


_ADMIN_CAPABILITY_KEYS: tuple[str, ...] = (
    "profile",
    "sleep_wakeup",
    "update_weights",
    "reset_prefix_cache",
    "truncate_kv",
    "memory_status",
    "memory_report",
)


def _format_host_port(host: str, port: int) -> str:
    if host.startswith(("unix:", "unix-abstract:")):
        return host
    if ":" in host and not (host.startswith("[") and host.endswith("]")):
        host = f"[{host}]"
    return f"{host}:{port}"


def _is_loopback_host(host: str) -> bool:
    """Return True for loopback TCP hosts (127.0.0.0/8, ::1, localhost) and Unix domain sockets."""
    raw = host.strip()
    if raw.startswith(("unix:", "unix-abstract:")):
        return True
    cleaned = raw.strip("[]")
    if not cleaned:
        return False
    if cleaned.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _is_loopback(host: str) -> bool:
    return _is_loopback_host(host)


def _parse_bool_env(var_name: str) -> bool | None:
    raw = os.getenv(var_name)
    if raw is None or not raw.strip():
        return None
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid {var_name}={raw!r}; expected one of 0/1/true/false/yes/no/on/off")


def _parse_admin_capabilities_env(
    var_name: str = "TLLM_ENGINE_GRPC_ADMIN_CAPABILITIES",
) -> dict[str, bool]:
    raw = os.getenv(var_name)
    if raw is None or not raw.strip():
        return {}
    tokens = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        return {}
    if "all" in tokens or "*" in tokens:
        return {k: True for k in _ADMIN_CAPABILITY_KEYS}
    out: dict[str, bool] = {}
    valid = set(_ADMIN_CAPABILITY_KEYS)
    for tok in tokens:
        if tok not in valid:
            raise ValueError(
                f"Unknown admin capability {tok!r} in {var_name}; expected subset of "
                f"{sorted(valid)} or 'all'"
            )
        out[tok] = True
    return out


class EngineGrpcServer:
    """Async gRPC server exposing ``trtllm.engine.v1`` (v1.1).

    Registers four services on one port:
      1. ``trtllm.engine.v1.SessionService`` (Stream bidirectional stream)
      2. ``trtllm.engine.v1.ControlService`` (13 RPCs)
      3. ``trtllm.engine.v1.BlobService`` (3 RPCs)
      4. ``grpc.health.v1.Health`` (v1.1 P-1: "", "liveness", "readiness", "inference")
    """

    def __init__(
        self,
        host: str,
        port: int,
        llm: object,
        model: str = "",
        *,
        served_names: Sequence[str] = (),
        instance_id: str | None = None,
        engine_name: str = "trtllm-pytorch",
        engine_build: str = "",
        host_build: str = "",
        limits_overrides: Mapping[str, int] | None = None,
        session_blob_quota_bytes: int = DEFAULT_SESSION_BLOB_QUOTA_BYTES,
        host_blob_quota_bytes: int = DEFAULT_HOST_BLOB_QUOTA_BYTES,
        blob_ttl_ms: int = DEFAULT_BLOB_TTL_MS,
        blob_chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        enable_shm: bool | None = None,
        enable_cuda_ipc: bool = False,
        validate_lora_paths: bool = False,
        registered_logits_processors: Sequence[str] = (),
        logits_processor_registry: Mapping[str, Callable[..., object]] | None = None,
        additional_outputs: Sequence[ProtoMessage] = (),
        extension_namespaces: Sequence[ProtoMessage] = (),
        kv_event_sources: Sequence[ProtoMessage] = (),
        admin_capabilities: Mapping[str, bool] | None = None,
        startup_metrics_ms: dict[str, float] | None = None,
        diag_info: dict[str, object] | None = None,
        health_check_interval_s: float = _HEALTH_CHECK_INTERVAL_SECONDS,
        server_options: Sequence[tuple[str, object]] | None = None,
        server_role: object | None = None,
        allowed_kv_offload_dir: str | None = None,
        allowed_profile_dir: str | None = None,
        allowed_lora_dir: str | None = None,
        server_impl: str | None = None,
        grpc_core_affinity: str | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self._llm = llm
        self._model = model
        self._health_check_interval_s = float(health_check_interval_s)
        self._started_at_unix_ms = int(time.time() * 1000)
        self._server_started = False
        self._stopping = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._bg_tasks: set[asyncio.Task[object]] = set()
        self._health_task: asyncio.Task[object] | None = None
        self._engine_health_task: asyncio.Task[bool] | None = None
        self._last_engine_ok: bool = True
        self._server_role = server_role
        self._allowed_kv_offload_dir = (
            allowed_kv_offload_dir.strip()
            if isinstance(allowed_kv_offload_dir, str) and allowed_kv_offload_dir.strip()
            else None
        )
        if allowed_profile_dir is None:
            env_profile_dir = os.getenv("TLLM_ENGINE_GRPC_ALLOWED_PROFILE_DIR")
            allowed_profile_dir = (
                env_profile_dir.strip() if env_profile_dir and env_profile_dir.strip() else None
            )
        else:
            allowed_profile_dir = (
                allowed_profile_dir.strip()
                if isinstance(allowed_profile_dir, str) and allowed_profile_dir.strip()
                else None
            )
        self._allowed_profile_dir = allowed_profile_dir
        if allowed_lora_dir is None:
            env_lora_dir = os.getenv("TLLM_ENGINE_GRPC_ALLOWED_LORA_DIR")
            allowed_lora_dir = (
                env_lora_dir.strip() if env_lora_dir and env_lora_dir.strip() else None
            )
        else:
            allowed_lora_dir = (
                allowed_lora_dir.strip()
                if isinstance(allowed_lora_dir, str) and allowed_lora_dir.strip()
                else None
            )
        self._allowed_lora_dir = allowed_lora_dir
        self._native_transport: NativeEngineTransport | None = None

        if enable_shm is None:
            env_shm = _parse_bool_env("TLLM_ENGINE_GRPC_ENABLE_SHM")
            effective_enable_shm = env_shm if env_shm is not None else _is_loopback_host(host)
        else:
            effective_enable_shm = bool(enable_shm)
        self._enable_shm = effective_enable_shm

        effective_admin_caps = (
            dict(admin_capabilities)
            if admin_capabilities is not None
            else _parse_admin_capabilities_env()
        )

        impl = (
            (
                server_impl
                if server_impl is not None
                else os.getenv("TLLM_ENGINE_GRPC_SERVER_IMPL", "auto")
            )
            .strip()
            .lower()
        )
        if impl not in ("auto", "cpp", "python"):
            raise ValueError(f"Invalid server_impl={impl!r}; expected 'auto', 'cpp', or 'python'")
        use_native = (impl == "cpp") or (impl == "auto" and is_native_available())
        if impl == "cpp" and not is_native_available():
            raise RuntimeError(
                "TLLM_ENGINE_GRPC_SERVER_IMPL=cpp requested but native nanobind gRPC module "
                "is not available (build tensorrt_llm/executor/native or set TLLM_ENGINE_GRPC_NATIVE_SO)"
            )
        self._server_impl = "cpp" if use_native else "python"

        self._instance_id = (
            instance_id
            if instance_id is not None
            else str(getattr(llm, "llm_id", "") or f"trtllm-{uuid.uuid4().hex[:12]}")
        )

        # Shared BlobStore
        self._blob_store = BlobStore(
            session_quota_bytes=session_blob_quota_bytes,
            host_quota_bytes=host_blob_quota_bytes,
            blob_ttl_ms=blob_ttl_ms,
            chunk_bytes=blob_chunk_bytes,
            enable_shm=effective_enable_shm,
            enable_cuda_ipc=enable_cuda_ipc,
        )

        # Optional LoRA registry (enabled when lora_config is configured on llm.args)
        lora_cfg = getattr(getattr(llm, "args", None), "lora_config", None)
        if lora_cfg is not None:
            max_loras = int(getattr(lora_cfg, "max_loras", 0) or 0)
            self._lora_registry: LoraRegistry | None = LoraRegistry(
                max_loras=max_loras,
                validate_path_exists=validate_lora_paths,
                allowed_lora_dir=self._allowed_lora_dir,
            )
        else:
            self._lora_registry = None

        # Build CAP-01..CAP-21 snapshot
        self._capabilities = CapabilitiesBuilder(
            llm,
            model_name=model,
            served_names=served_names,
            instance_id=self._instance_id,
            engine_name=engine_name,
            engine_build=engine_build,
            loaded_loras=self._lora_registry.list_adapters() if self._lora_registry else (),
            registered_logits_processors=registered_logits_processors,
            additional_outputs=additional_outputs,
            extension_namespaces=extension_namespaces,
            kv_event_sources=kv_event_sources,
            blob_store=self._blob_store,
            enable_shm=effective_enable_shm,
            enable_cuda_ipc=enable_cuda_ipc,
            admin_capabilities=effective_admin_caps,
            server_role=server_role,
        ).build()

        # Servicers
        self._health = EngineHealthServicer(
            initial_state=pb.control_pb2.HEALTH_STATE_STARTING,
            on_state_change=self._sync_native_health_state,
        )
        self._session = SessionServiceServicer(
            llm,
            capabilities=self._capabilities,
            blob_store=self._blob_store,
            lora_registry=self._lora_registry,
            limits_overrides=limits_overrides,
            logits_processor_registry=logits_processor_registry,
            on_engine_dead=self._on_engine_dead_cb,
            on_counters_changed=self._sync_native_load_counters,
            allowed_kv_offload_dir=self._allowed_kv_offload_dir,
            allowed_lora_dir=self._allowed_lora_dir,
        )
        self._control = ControlServiceServicer(
            llm,
            session_servicer=self._session,
            health_servicer=self._health,
            lora_registry=self._lora_registry,
            host_build=host_build or ("trtllm-engine-cpp" if use_native else "trtllm-engine-py"),
            started_at_unix_ms=self._started_at_unix_ms,
            startup_metrics_ms=startup_metrics_ms,
            diag_info=diag_info,
            allowed_profile_dir=self._allowed_profile_dir,
            allowed_lora_dir=self._allowed_lora_dir,
        )
        self._blob_servicer = BlobServiceServicer(self._blob_store)

        bind_addr = _format_host_port(self.host, self.port)
        if not _is_loopback(self.host):
            logger.warning(
                "EngineGrpcServer binding to non-loopback address %s without TLS/auth; "
                "restrict network access or front with an authenticating TLS proxy.",
                bind_addr,
            )

        if use_native:
            self._server: grpc.aio.Server | None = None
            native_max_bytes = _MAX_MESSAGE_BYTES
            if server_options is not None:
                opt_sizes: list[int] = []
                for opt_key, opt_val in server_options:
                    if opt_key in (
                        "grpc.max_receive_message_length",
                        "grpc.max_send_message_length",
                    ):
                        if isinstance(opt_val, int) and not isinstance(opt_val, bool):
                            opt_sizes.append(opt_val)
                if opt_sizes:
                    positive_sizes = [sz for sz in opt_sizes if sz > 0]
                    if positive_sizes:
                        native_max_bytes = max(positive_sizes)
            self._native_transport = NativeEngineTransport(
                bind_address=bind_addr,
                session_servicer=self._session,
                control_servicer=self._control,
                blob_servicer=self._blob_servicer,
                max_message_bytes=native_max_bytes,
                core_affinity=grpc_core_affinity,
            )
            self._sync_native_health_state(self._health.state)
            if self.port == 0:
                self.port = self._native_transport.port
        else:
            options = list(server_options if server_options is not None else _SERVER_OPTIONS)
            self._server = grpc.aio.server(options=options)
            grpc_stubs.add_SessionServiceServicer_to_server(self._session, self._server)
            grpc_stubs.add_ControlServiceServicer_to_server(self._control, self._server)
            grpc_stubs.add_BlobServiceServicer_to_server(self._blob_servicer, self._server)
            health_pb2_grpc.add_HealthServicer_to_server(self._health, self._server)

            bound_port = self._server.add_insecure_port(bind_addr)
            if bound_port == 0:
                raise RuntimeError(
                    f"Failed to bind EngineGrpcServer on {bind_addr} "
                    "(port may already be in use or address is invalid)"
                )
            if self.port == 0:
                self.port = bound_port

    @property
    def address(self) -> str:
        return _format_host_port(self.host, self.port)

    @property
    def capabilities(self) -> ProtoMessage:
        return self._session.capabilities

    @property
    def blob_store(self) -> BlobStore:
        return self._blob_store

    @property
    def session_servicer(self) -> SessionServiceServicer:
        return self._session

    @property
    def control_servicer(self) -> ControlServiceServicer:
        return self._control

    @property
    def health_servicer(self) -> EngineHealthServicer:
        return self._health

    @property
    def server_impl(self) -> str:
        return self._server_impl

    @property
    def native_transport(self) -> NativeEngineTransport | None:
        return self._native_transport

    @staticmethod
    def _consume_engine_health_result(task: asyncio.Task[bool]) -> None:
        if not task.cancelled():
            task.exception()

    async def _check_engine_health(self) -> bool:
        """Run a bounded single-flight executor health probe off the event loop."""
        if self._session.is_engine_dead:
            self._last_engine_ok = False
            return False
        task = self._engine_health_task
        if task is not None:
            if not task.done():
                self._last_engine_ok = False
                return False
            self._engine_health_task = None
            if not task.cancelled():
                task.exception()

        task = asyncio.create_task(asyncio.to_thread(self._control._engine_is_healthy))
        self._engine_health_task = task
        task.add_done_callback(self._consume_engine_health_result)
        done, _ = await asyncio.wait((task,), timeout=_HEALTH_CHECK_TIMEOUT_SECONDS)
        if not done:
            logger.warning(
                "EngineGrpcServer executor health check timed out after %.1fs",
                _HEALTH_CHECK_TIMEOUT_SECONDS,
            )
            self._last_engine_ok = False
            return False
        self._engine_health_task = None
        if task.cancelled():
            self._last_engine_ok = False
            return False
        try:
            ok = bool(task.result())
        except Exception as exc:
            logger.warning("EngineGrpcServer executor health check failed: %s", exc)
            ok = False
        self._last_engine_ok = ok
        return ok

    def _sync_native_health_state(self, state: int) -> None:
        if self._native_transport is None:
            return
        engine_ok = (
            False
            if (state == pb.control_pb2.HEALTH_STATE_DEAD or self._session.is_engine_dead)
            else self._last_engine_ok
        )
        if state == pb.control_pb2.HEALTH_STATE_DEAD:
            msg = "engine dead"
        elif state == pb.control_pb2.HEALTH_STATE_NOT_SERVING and not engine_ok:
            msg = "executor unhealthy"
        else:
            msg = ""
        tb = str(self._capabilities.disagg.transfer_backend or "")
        ah = int(self._session.disagg_counters.active_handoffs)
        self._native_transport.set_health_state(
            state,
            message=msg,
            transfer_backend=tb,
            active_handoffs=ah,
            executor_ok=engine_ok,
        )

    def _sync_native_load_counters(self) -> None:
        if self._native_transport is not None:
            self._native_transport.sync_disagg_counters_to_load_snapshot()
            self._sync_native_health_state(self._health.state)

    def add_service(self, register: Callable[[grpc.aio.Server], None]) -> None:
        """Register an additional gRPC servicer on this server before ``start()``."""
        if self._server is None:
            raise RuntimeError("add_service() is only supported with server_impl='python'")
        register(self._server)

    def _schedule_health_state(self, loop: asyncio.AbstractEventLoop, state: int) -> None:
        task: asyncio.Task[object] = loop.create_task(self._health.set_state(state))
        self._bg_tasks.add(task)

        def _on_done(done_task: asyncio.Task[object]) -> None:
            self._bg_tasks.discard(done_task)
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None:
                    logger.warning("EngineGrpcServer background health update failed: %s", exc)

        task.add_done_callback(_on_done)

    def _on_engine_dead_cb(self, _reason: str) -> None:
        self._last_engine_ok = False
        if self._native_transport is not None:
            self._sync_native_health_state(pb.control_pb2.HEALTH_STATE_DEAD)
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is not None:
            self._schedule_health_state(running_loop, pb.control_pb2.HEALTH_STATE_DEAD)
            return
        saved_loop = self._loop
        if saved_loop is not None and not saved_loop.is_closed():
            try:
                saved_loop.call_soon_threadsafe(
                    self._schedule_health_state,
                    saved_loop,
                    pb.control_pb2.HEALTH_STATE_DEAD,
                )
            except RuntimeError:
                pass

    def mark_engine_dead(self, reason: str = "engine fatal error") -> None:
        """Transition server and all active sessions into sticky ENGINE_DEAD state."""
        self._last_engine_ok = False
        self._session.mark_engine_dead(reason)

    async def start(self) -> None:
        """Start serving ``trtllm.engine.v1`` RPCs and transition HealthState to SERVING."""
        if self._stopping:
            return
        self._loop = asyncio.get_running_loop()
        if self._native_transport is not None:
            await self._native_transport.start()
            if self._stopping:
                await self._native_transport.stop(grace=0)
                return
        elif self._server is not None:
            await self._server.start()
            if self._stopping:
                await self._server.stop(grace=0)
                return
            self._server_started = True
        if self._session.is_engine_dead:
            self._last_engine_ok = False
            await self._health.set_state(pb.control_pb2.HEALTH_STATE_DEAD)
        else:
            prev_ok = self._last_engine_ok
            ok = await self._check_engine_health()
            if self._stopping:
                return
            if self._session.is_engine_dead:
                self._last_engine_ok = False
                await self._health.set_state(pb.control_pb2.HEALTH_STATE_DEAD)
            elif self._session.is_draining:
                await self._health.set_state(pb.control_pb2.HEALTH_STATE_NOT_SERVING)
            elif ok:
                await self._health.set_state(pb.control_pb2.HEALTH_STATE_SERVING)
            else:
                await self._health.set_state(pb.control_pb2.HEALTH_STATE_NOT_SERVING)
            if ok != prev_ok:
                self._sync_native_health_state(self._health.state)
        if self._stopping:
            return
        if self._health_check_interval_s > 0:
            self._health_task = asyncio.create_task(self._monitor_health())
        msg = f"EngineGrpcServer (trtllm.engine.v1, impl={self._server_impl}) started on {self.address}"
        logger.info("%s", msg)
        tllm_logger.info(msg)

    async def _monitor_health(self) -> None:
        while not self._stopping:
            await asyncio.sleep(self._health_check_interval_s)
            if self._stopping:
                return
            try:
                executor = getattr(self._llm, "_executor", None)
                fatal = executor is not None and (
                    getattr(executor, "_fatal_error", None) is not None
                    or getattr(executor, "_engine_dead", False)
                )
                if fatal:
                    self._last_engine_ok = False
                    self._session.mark_engine_dead("executor fatal failure")
                    await self._health.set_state(pb.control_pb2.HEALTH_STATE_DEAD)
                    return
                if self._session.is_engine_dead:
                    self._last_engine_ok = False
                    await self._health.set_state(pb.control_pb2.HEALTH_STATE_DEAD)
                    return
                prev_ok = self._last_engine_ok
                ok = await self._check_engine_health()
                if self._stopping:
                    return
                if self._session.is_engine_dead:
                    self._last_engine_ok = False
                    await self._health.set_state(pb.control_pb2.HEALTH_STATE_DEAD)
                    return
                if self._session.is_draining:
                    target_state = pb.control_pb2.HEALTH_STATE_NOT_SERVING
                else:
                    target_state = (
                        pb.control_pb2.HEALTH_STATE_SERVING
                        if ok
                        else pb.control_pb2.HEALTH_STATE_NOT_SERVING
                    )
                await self._health.set_state(target_state)
                if ok != prev_ok:
                    self._sync_native_health_state(self._health.state)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("EngineGrpcServer health monitor error: %s", exc)

    async def stop(self, grace: float = 5.0) -> None:
        """Gracefully drain and stop the gRPC server, releasing all blobs."""
        if self._stopping:
            return
        self._stopping = True
        try:
            self._session.begin_draining("server shutting down")
            await self._health.enter_graceful_shutdown()
            if self._health_task is not None:
                self._health_task.cancel()
                await asyncio.gather(self._health_task, return_exceptions=True)
                self._health_task = None
            if self._engine_health_task is not None and not self._engine_health_task.done():
                self._engine_health_task.cancel()
                await asyncio.gather(self._engine_health_task, return_exceptions=True)
                self._engine_health_task = None
            if self._bg_tasks:
                await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
                self._bg_tasks.clear()
            if self._native_transport is not None:
                await self._native_transport.stop(grace=grace)
            elif self._server is not None and self._server_started:
                await self._server.stop(grace=grace)
                self._server_started = False
        finally:
            self._blob_store.release_all()
            try:
                from tensorrt_llm.inputs.media_io import _close_aiohttp_session

                await _close_aiohttp_session()
            except Exception as exc:
                logger.debug("EngineGrpcServer media_io session cleanup skipped: %s", exc)
        logger.info("EngineGrpcServer stopped")
        tllm_logger.info("EngineGrpcServer stopped")

    async def wait_for_termination(self) -> None:
        if self._native_transport is not None:
            await self._native_transport.wait_for_termination()
        elif self._server is not None:
            await self._server.wait_for_termination()


def launch_engine_grpc_server(
    host: str,
    port: int,
    llm_args: dict[str, object],
    served_model_name: str | None = None,
    *,
    instance_id: str | None = None,
    limits_overrides: Mapping[str, int] | None = None,
    server_role: object | None = None,
    enable_shm: bool | None = None,
    admin_capabilities: Mapping[str, bool] | None = None,
    allowed_kv_offload_dir: str | None = None,
    allowed_profile_dir: str | None = None,
    allowed_lora_dir: str | None = None,
) -> None:
    """Blocking entry point for ``trtllm-serve ... --grpc --grpc-protocol engine``.

    Constructs the TRT-LLM ``LLM`` instance from ``llm_args``, starts
    :class:`EngineGrpcServer`, handles SIGTERM/SIGINT cleanly, and shuts down.
    """
    try:
        from tensorrt_llm.grpc._protobuf import _warn_if_python_protobuf

        _warn_if_python_protobuf()
    except Exception:
        pass

    async def _serve() -> None:
        from tensorrt_llm import LLM as PyTorchLLM

        args_copy = dict(llm_args)
        args_copy.pop("build_config", None)
        model = served_model_name or str(args_copy.get("model", ""))

        stop_event = asyncio.Event()
        startup_cancelled = threading.Event()
        loop = asyncio.get_running_loop()

        def _on_signal(_signum: int, _frame: FrameType | None) -> None:
            # A Python signal handler observes SIGTERM/SIGINT even while synchronous
            # model initialization is running on the main thread; loop.call_soon_threadsafe
            # ensures an idle stop_event.wait() wakes immediately.
            startup_cancelled.set()
            try:
                loop.call_soon_threadsafe(stop_event.set)
            except RuntimeError:
                pass

        previous_handlers: dict[
            signal.Signals, Callable[[int, FrameType | None], object] | int | None
        ] = {}
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                previous_handlers[sig] = signal.signal(sig, _on_signal)
            except ValueError:
                pass

        llm = None
        server = None
        gc_disabled = False
        try:
            if startup_cancelled.is_set() or stop_event.is_set():
                return
            llm = PyTorchLLM(**args_copy)  # type: ignore[arg-type]
            if startup_cancelled.is_set() or stop_event.is_set():
                return
            server = EngineGrpcServer(
                host=host,
                port=port,
                llm=llm,
                model=model,
                instance_id=instance_id,
                limits_overrides=limits_overrides,
                server_role=server_role,
                enable_shm=enable_shm,
                admin_capabilities=admin_capabilities,
                allowed_kv_offload_dir=allowed_kv_offload_dir,
                allowed_profile_dir=allowed_profile_dir,
                allowed_lora_dir=allowed_lora_dir,
            )
            if startup_cancelled.is_set() or stop_event.is_set():
                return
            if os.getenv("TRTLLM_SERVER_DISABLE_GC", "0") == "1" and gc.isenabled():
                gc.disable()
                gc_disabled = True
            await server.start()
            await stop_event.wait()
        finally:
            startup_cancelled.set()
            try:
                if server is not None:
                    await server.stop()
            finally:
                try:
                    if llm is not None:
                        shutdown = getattr(llm, "shutdown", None)
                        if callable(shutdown):
                            await asyncio.to_thread(shutdown)
                finally:
                    if gc_disabled:
                        gc.enable()
                    for sig, previous in previous_handlers.items():
                        try:
                            signal.signal(sig, previous)
                        except (TypeError, ValueError):
                            pass

    try:
        import uvloop

        uvloop.run(_serve())
    except ImportError:
        asyncio.run(_serve())


__all__ = [
    "EngineGrpcServer",
    "launch_engine_grpc_server",
]
