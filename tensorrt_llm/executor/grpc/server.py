# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EngineGrpcServer (grpc.aio / native C++) for trtllm.engine.v1."""

from __future__ import annotations

import asyncio
import inspect
import ipaddress
import logging
import os
import stat
import time
import uuid
from collections.abc import Callable, Mapping, Sequence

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
from .capabilities import (
    CapabilitiesBuilder,
    _normalize_optional_dir,
    collect_oov_mm_placeholder_token_ids,
)
from .control_servicer import ControlServiceServicer, LoraRegistry
from .health import EngineHealthServicer
from .native_server import NativeEngineTransport, is_native_available
from .session_servicer import EngineRuntimeAdapter, SessionServiceServicer

logger = logging.getLogger(__name__)

_MAX_MESSAGE_BYTES = 64 * 1024 * 1024  # 64 MiB
_HEALTH_CHECK_INTERVAL_SECONDS = 1.0
_HEALTH_CHECK_TIMEOUT_SECONDS = 5.0
_ITER_STATS_POLL_INTERVAL_SECONDS = 0.05
_ADMIN_API_KEY_ENV = "TLLM_ENGINE_GRPC_ADMIN_API_KEY"
_SUBMIT_FRAMING_HEADROOM_BYTES = 256 * 1024
_INNER_SUBMIT_FRAMING_MARGIN_BYTES = 64 * 1024
_OUTBOUND_FRAMING_HEADROOM_BYTES = 64 * 1024
_DEFAULT_LIMIT_MAX_SUBMIT_BYTES = 32 * 1024 * 1024
_DEFAULT_LIMIT_MAX_REQUEST_BYTES = 16 * 1024 * 1024
_DEFAULT_LIMIT_MAX_HANDOFF_BYTES = 16 * 1024 * 1024
_DEFAULT_LIMIT_MAX_FRAME_BYTES = 16 * 1024 * 1024
_SHUTDOWN_FLUSH_MIN_SECONDS = 0.5
_SHUTDOWN_FLUSH_FRACTION = 0.2
_SHUTDOWN_TRANSPORT_RESERVE_MAX_SECONDS = 0.5
_SHUTDOWN_TRANSPORT_RESERVE_FRACTION = 0.3
_SHUTDOWN_DRAIN_POLL_SECONDS = 0.02
_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1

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


def _resolve_optional_dir(explicit: str | None, env_var: str | None = None) -> str | None:
    """Normalize an optional directory path, falling back to ``env_var`` only when ``explicit is None``."""
    raw = os.getenv(env_var) if (explicit is None and env_var is not None) else explicit
    return _normalize_optional_dir(raw)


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


_MESSAGE_LENGTH_KEYS: frozenset[str] = frozenset(
    {
        "grpc.max_receive_message_length",
        "grpc.max_send_message_length",
    }
)


def _capture_engine_cuda_device() -> int | None:
    """Capture the engine's current CUDA device index at server startup (None on CPU-only hosts)."""
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.current_device())
    except (ImportError, ModuleNotFoundError, RuntimeError, AttributeError, ValueError):
        return None
    return None


def _is_unix_socket_host(host: str) -> bool:
    """Return True for ``unix:`` or ``unix-abstract:`` bindings."""
    return host.strip().startswith(("unix:", "unix-abstract:"))


def _is_private_unix_socket_bind(host: str) -> tuple[bool, str]:
    """Check whether ``host`` is a ``unix:`` path inside a private (0700) directory.

    Abstract Unix sockets (``unix-abstract:``) have no filesystem permissions and are
    rejected outright. For ``unix:`` paths, strips the ``unix:`` scheme and optional empty
    ``//`` authority, then ``lstat``s the parent directory and requires that it is an
    existing directory (not a symlink), owned by ``os.geteuid()``, with no group/other
    permission bits set (``(st.st_mode & 0o077) == 0``).
    """
    raw = host.strip()
    if raw.startswith("unix-abstract:"):
        return False, "unix-abstract: sockets have no filesystem permissions"
    if not raw.startswith("unix:"):
        return False, "binding is not a unix: domain socket"

    sock_path = raw[len("unix:") :]
    if sock_path.startswith("///"):
        # Standard URI with empty authority and absolute path: unix:///path -> /path
        sock_path = sock_path[2:]
    elif sock_path.startswith("//"):
        rest = sock_path[2:]
        if not rest or rest.startswith("/"):
            sock_path = rest
        else:
            return False, f"unix: socket URI {host!r} has a non-empty authority"

    if not sock_path or sock_path.endswith("/") or "\x00" in sock_path:
        return False, f"invalid unix: socket path {host!r}"

    parent_dir = os.path.dirname(sock_path) or "."
    try:
        st = os.lstat(parent_dir)
    except OSError as exc:
        return False, f"parent directory {parent_dir!r} cannot be lstat'd: {exc}"

    if stat.S_ISLNK(st.st_mode):
        return False, f"parent directory {parent_dir!r} must not be a symlink"
    if not stat.S_ISDIR(st.st_mode):
        return False, f"parent path {parent_dir!r} is not a directory"
    euid = os.geteuid()
    if st.st_uid != euid:
        return (
            False,
            f"parent directory {parent_dir!r} is owned by uid {st.st_uid}, expected server uid {euid}",
        )
    if (st.st_mode & 0o077) != 0:
        mode = stat.S_IMODE(st.st_mode)
        return (
            False,
            f"parent directory {parent_dir!r} has mode {mode:04o}; expected private directory "
            "with no group/other permissions (0700)",
        )
    return True, ""


def _validate_message_length_option(key: str, val: object) -> int:
    """Validate a gRPC message-length channel option value (positive int32 or -1)."""
    if not isinstance(val, int) or isinstance(val, bool):
        raise ValueError(f"Invalid {key}={val!r}; expected positive int or -1")
    if val == 0 or val < -1 or val > _INT32_MAX:
        raise ValueError(f"Invalid {key}={val!r}; must be in [1, {_INT32_MAX}] or -1")
    return val


def _validate_channel_option_entry(entry: object) -> tuple[str, int | str]:
    """Validate one ``(key, value)`` gRPC server channel option entry."""
    if isinstance(entry, (str, bytes)) or not isinstance(entry, Sequence) or len(entry) != 2:
        raise ValueError(f"server_options entry must be a 2-tuple (key, value), got {entry!r}")
    key, val = entry[0], entry[1]
    if not isinstance(key, str) or not key:
        raise ValueError(f"server_options key must be a non-empty str, got {key!r}")
    if key in _MESSAGE_LENGTH_KEYS:
        return key, _validate_message_length_option(key, val)
    if isinstance(val, bool):
        raise ValueError(f"server_options value for {key!r} must be int or str, not bool ({val!r})")
    if isinstance(val, int):
        if val < _INT32_MIN or val > _INT32_MAX:
            raise ValueError(f"server_options integer value for {key!r} out of 32-bit range: {val}")
        return key, int(val)
    if isinstance(val, str):
        return key, val
    raise ValueError(
        f"server_options value for {key!r} must be int or str, got {type(val).__name__}"
    )


def _merge_server_options(
    server_options: Sequence[tuple[str, object]] | None,
) -> tuple[list[tuple[str, int | str]], int, int, list[tuple[str, int | str]]]:
    """Merge caller ``server_options`` onto ``_SERVER_OPTIONS`` and validate limits.

    Returns ``(merged_options, max_recv_bytes, max_send_bytes, extra_native_channel_args)``:
      - ``merged_options`` preserves ``_SERVER_OPTIONS`` defaults for unset keys while letting
        caller keys override defaults in place and appending additional keys. ``-1`` for
        message-length keys is resolved to ``_MAX_MESSAGE_BYTES`` in both ``merged_options``
        and the returned byte limits so Python ``grpc.aio`` and native C++ share the same cap.
      - ``max_recv_bytes`` and ``max_send_bytes`` are effective positive byte budgets.
      - ``extra_native_channel_args`` contains validated non-message-length ``(key, int | str)``
        options supplied by the caller for forwarding via ``AddChannelArgument``.
    """
    merged_map: dict[str, int | str] = {k: v for k, v in _SERVER_OPTIONS}
    extra_native_map: dict[str, int | str] = {}

    if server_options is not None:
        if isinstance(server_options, (str, bytes)):
            raise ValueError("server_options must be a sequence of (str, int | str) pairs")
        for entry in server_options:
            opt_key, opt_val = _validate_channel_option_entry(entry)
            merged_map[opt_key] = opt_val
            if opt_key not in _MESSAGE_LENGTH_KEYS:
                extra_native_map[opt_key] = opt_val

    raw_recv = merged_map["grpc.max_receive_message_length"]
    raw_send = merged_map["grpc.max_send_message_length"]
    recv_int = _validate_message_length_option("grpc.max_receive_message_length", raw_recv)
    send_int = _validate_message_length_option("grpc.max_send_message_length", raw_send)
    max_recv = _MAX_MESSAGE_BYTES if recv_int == -1 else recv_int
    max_send = _MAX_MESSAGE_BYTES if send_int == -1 else send_int
    merged_map["grpc.max_receive_message_length"] = max_recv
    merged_map["grpc.max_send_message_length"] = max_send

    merged_options = list(merged_map.items())
    extra_native_args = list(extra_native_map.items())
    return merged_options, max_recv, max_send, extra_native_args


def _resolve_native_message_limits(
    server_options: Sequence[tuple[str, object]] | None,
) -> tuple[int, int]:
    """Resolve ``(max_receive_message_bytes, max_send_message_bytes)`` separately."""
    _, max_recv, max_send, _ = _merge_server_options(server_options)
    return max_recv, max_send


def _clamp_session_limits_overrides(
    limits_overrides: Mapping[str, int] | None,
    *,
    max_recv_bytes: int,
    max_send_bytes: int,
    disagg_enabled: bool,
) -> dict[str, int]:
    """Derive effective ``SessionLimits`` overrides clamped to transport message limits."""
    out: dict[str, int] = dict(limits_overrides) if limits_overrides is not None else {}

    recv_headroom = min(_SUBMIT_FRAMING_HEADROOM_BYTES, max_recv_bytes // 8)
    submit_cap = max(1, max_recv_bytes - recv_headroom)

    inner_margin = min(_INNER_SUBMIT_FRAMING_MARGIN_BYTES, submit_cap // 8)
    inner_cap = max(1, submit_cap - inner_margin)

    send_headroom = min(_OUTBOUND_FRAMING_HEADROOM_BYTES, max_send_bytes // 8)
    frame_cap = max(1, max_send_bytes - send_headroom)

    def _effective_limit(key: str, default_val: int, cap: int) -> int:
        if key in out:
            req_val = int(out[key])
            if req_val <= 0:
                return cap
            return min(req_val, cap)
        return min(default_val, cap)

    eff_submit = _effective_limit("max_submit_bytes", _DEFAULT_LIMIT_MAX_SUBMIT_BYTES, submit_cap)
    out["max_submit_bytes"] = eff_submit

    eff_inner_cap = min(
        inner_cap, max(1, eff_submit - min(_INNER_SUBMIT_FRAMING_MARGIN_BYTES, eff_submit // 8))
    )
    eff_request = _effective_limit(
        "max_request_bytes", _DEFAULT_LIMIT_MAX_REQUEST_BYTES, eff_inner_cap
    )
    out["max_request_bytes"] = eff_request

    if disagg_enabled:
        handoff_margin = min(_INNER_SUBMIT_FRAMING_MARGIN_BYTES, eff_request // 8)
        eff_handoff_cap = max(1, eff_request - handoff_margin)
        out["max_handoff_bytes"] = _effective_limit(
            "max_handoff_bytes", _DEFAULT_LIMIT_MAX_HANDOFF_BYTES, eff_handoff_cap
        )
    else:
        out["max_handoff_bytes"] = 0

    out["max_frame_bytes"] = _effective_limit(
        "max_frame_bytes", _DEFAULT_LIMIT_MAX_FRAME_BYTES, frame_cap
    )
    return out


def _clamp_blob_chunk_bytes(requested_chunk_bytes: int, max_send_bytes: int) -> int:
    """Keep BlobStore fetch chunks within ``max_send_bytes`` minus protobuf framing headroom."""
    headroom = min(_OUTBOUND_FRAMING_HEADROOM_BYTES, max(64, max_send_bytes // 8))
    max_chunk = max(1, max_send_bytes - headroom)
    return min(max(1, int(requested_chunk_bytes)), max_chunk)


async def _cancel_and_await_task(task: asyncio.Task[object] | None) -> None:
    if task is not None and not task.done():
        task.cancel()
    if task is not None:
        await asyncio.gather(task, return_exceptions=True)


class EngineGrpcServer:
    """Async gRPC server exposing ``trtllm.engine.v1``.

    Registers four services on one port:
      1. ``trtllm.engine.v1.SessionService`` (Stream bidirectional stream)
      2. ``trtllm.engine.v1.ControlService`` (13 RPCs)
      3. ``trtllm.engine.v1.BlobService`` (3 RPCs)
      4. ``grpc.health.v1.Health`` ("", "liveness", "readiness", "inference")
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
        # Trust model: when any admin capability is enabled, callers must present
        # ``admin_api_key`` (via ``x-trtllm-admin-api-key`` or ``Authorization: Bearer``)
        # unless bound to a ``unix:`` socket in a private (0700, non-symlink, same-UID)
        # parent directory. ``unix-abstract:`` and non-private ``unix:`` binds fail
        # construction when admin commands are enabled without a key; TCP binds without
        # a key fail closed with PERMISSION_DENIED on every Admin RPC.
        admin_api_key: str | None = None,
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
        tracing_enabled: bool | None = None,
        preprocessed_inputs_factory: Callable[..., object] | None = None,
        runtime_adapter: EngineRuntimeAdapter | None = None,
    ) -> None:
        """Initialize the gRPC engine server and its servicers.

        Args:
            enable_cuda_ipc: Advertise and accept ``TENSOR_DELIVERY_CUDA_IPC`` zero-copy GPU
                tensor handles. Each non-empty CUDA IPC export allocates a dedicated 2 MiB-aligned
                GPU buffer (``wire_codec.round_up_cuda_ipc_alloc_bytes``) for isolation and is
                charged against session and host blob quotas in 2 MiB units (matching pre-admission
                output-tensor quota estimates when CUDA IPC is the preferred non-inline delivery).
                Incompatible with ``llm.args.orchestrator_type == "ray"`` (raises ``ValueError``)
                because Ray may assign rank 0 to a GPU ordinal different from the server process's
                current CUDA device.
        """
        self.host = host
        self.port = int(port)
        self._llm = llm
        self._model = model
        self._health_check_interval_s = float(health_check_interval_s)
        self._started_at_unix_ms = int(time.time() * 1000)
        self._server_started = False
        self._started = False
        self._starting = False
        self._start_done_event: asyncio.Event | None = None
        self._stopping = False
        self._stop_task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._bg_tasks: set[asyncio.Task[object]] = set()
        self._health_task: asyncio.Task[object] | None = None
        self._iter_stats_task: asyncio.Task[object] | None = None
        self._engine_health_task: asyncio.Task[bool] | None = None
        self._engine_health_deadline: float | None = None
        self._last_engine_ok: bool = False
        self._server_role = server_role
        self._allowed_kv_offload_dir = _resolve_optional_dir(allowed_kv_offload_dir)
        self._allowed_profile_dir = _resolve_optional_dir(
            allowed_profile_dir, "TLLM_ENGINE_GRPC_ALLOWED_PROFILE_DIR"
        )
        self._allowed_lora_dir = _resolve_optional_dir(
            allowed_lora_dir, "TLLM_ENGINE_GRPC_ALLOWED_LORA_DIR"
        )
        self._native_transport: NativeEngineTransport | None = None

        merged_options, max_recv_bytes, max_send_bytes, extra_native_args = _merge_server_options(
            server_options
        )
        self._max_recv_message_bytes = max_recv_bytes
        self._max_send_message_bytes = max_send_bytes

        if limits_overrides is not None and "session_blob_quota_bytes" in limits_overrides:
            raise ValueError(
                "limits_overrides['session_blob_quota_bytes'] is not supported; pass "
                "session_blob_quota_bytes=... directly to EngineGrpcServer(...) so BlobStore "
                "enforces the advertised quota."
            )

        is_unix_bind = _is_unix_socket_host(host)
        allow_unauth_unix, unix_private_reason = _is_private_unix_socket_bind(host)

        if enable_shm is None:
            env_shm = _parse_bool_env("TLLM_ENGINE_GRPC_ENABLE_SHM")
            effective_enable_shm = env_shm if env_shm is not None else bool(allow_unauth_unix)
        else:
            effective_enable_shm = bool(enable_shm)
        self._enable_shm = effective_enable_shm
        if effective_enable_shm and not allow_unauth_unix:
            logger.warning(
                "EngineGrpcServer has SHM tensor delivery enabled on non-private bind %r (%s); "
                "any local user who can reach this port can reference SHM segments owned by "
                "this process's UID. Enable SHM on non-private binds only on single-tenant hosts "
                "or bind a private 0700 unix: socket directory.",
                host,
                unix_private_reason,
            )

        effective_enable_cuda_ipc = bool(enable_cuda_ipc)
        orchestrator_type = getattr(getattr(llm, "args", None), "orchestrator_type", None)
        if orchestrator_type is None:
            orchestrator_type = getattr(llm, "_orchestrator_type", None)
        if effective_enable_cuda_ipc and orchestrator_type == "ray":
            raise ValueError(
                'enable_cuda_ipc=True is not supported with orchestrator_type="ray": '
                "Ray may assign rank 0 to a GPU ordinal different from the server process's "
                "current CUDA device, which can place imported CUDA IPC tensors on the wrong "
                'GPU. Pass enable_cuda_ipc=False when using orchestrator_type="ray".'
            )

        effective_admin_caps = (
            dict(admin_capabilities)
            if admin_capabilities is not None
            else _parse_admin_capabilities_env()
        )
        raw_admin_key = (
            admin_api_key if admin_api_key is not None else os.getenv(_ADMIN_API_KEY_ENV)
        )
        effective_admin_key: str | None = (
            raw_admin_key if (raw_admin_key is not None and raw_admin_key != "") else None
        )
        admin_enabled = any(bool(v) for v in effective_admin_caps.values())
        if admin_enabled and effective_admin_key is None and is_unix_bind and not allow_unauth_unix:
            raise ValueError(
                f"Refusing to enable Admin commands on {host!r} without admin_api_key: "
                f"{unix_private_reason}. Configure admin_api_key (or {_ADMIN_API_KEY_ENV}) "
                "or bind a unix: socket inside a private (0700, non-symlink, server-UID-owned) "
                "parent directory."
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

        # Capture the engine's CUDA device index once at startup for CUDA IPC destination copies.
        engine_cuda_device = _capture_engine_cuda_device()
        self._cuda_device_index: int | None = engine_cuda_device

        # Shared BlobStore (keep FetchBlob chunks within outbound message limit)
        effective_blob_chunk_bytes = _clamp_blob_chunk_bytes(blob_chunk_bytes, max_send_bytes)
        self._blob_store = BlobStore(
            session_quota_bytes=session_blob_quota_bytes,
            host_quota_bytes=host_blob_quota_bytes,
            blob_ttl_ms=blob_ttl_ms,
            chunk_bytes=effective_blob_chunk_bytes,
            enable_shm=effective_enable_shm,
            enable_cuda_ipc=effective_enable_cuda_ipc,
            cuda_device_index=engine_cuda_device,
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
        caps_builder = CapabilitiesBuilder(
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
            enable_cuda_ipc=effective_enable_cuda_ipc,
            admin_capabilities=effective_admin_caps,
            server_role=server_role,
            tracing_enabled=tracing_enabled,
        )
        self._capabilities = caps_builder.build()
        self._unservable_generation_defaults = caps_builder.unservable_generation_defaults
        self._max_seq_len_counts_whole_sequence = bool(
            caps_builder.max_seq_len_counts_whole_sequence
        )
        self._oov_mm_placeholder_token_ids: frozenset[int] = collect_oov_mm_placeholder_token_ids(
            llm, int(self._capabilities.model.vocab_size)
        )

        disagg_enabled = bool(
            self._capabilities.HasField("disagg")
            and bool(self._capabilities.disagg.transfer_backend)
        )
        effective_limits_overrides = _clamp_session_limits_overrides(
            limits_overrides,
            max_recv_bytes=max_recv_bytes,
            max_send_bytes=max_send_bytes,
            disagg_enabled=disagg_enabled,
        )
        clamped_handoff_bytes = effective_limits_overrides.pop("max_handoff_bytes", None)
        if disagg_enabled and clamped_handoff_bytes is not None:
            self._capabilities.disagg.max_handoff_bytes = int(clamped_handoff_bytes)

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
            limits_overrides=effective_limits_overrides,
            logits_processor_registry=logits_processor_registry,
            on_engine_dead=self._on_engine_dead_cb,
            on_counters_changed=self._sync_native_load_counters,
            allowed_kv_offload_dir=self._allowed_kv_offload_dir,
            allowed_lora_dir=self._allowed_lora_dir,
            preprocessed_inputs_factory=preprocessed_inputs_factory,
            runtime_adapter=runtime_adapter,
            max_seq_len_counts_whole_sequence=self._max_seq_len_counts_whole_sequence,
            unservable_generation_defaults=self._unservable_generation_defaults,
            oov_mm_placeholder_token_ids=self._oov_mm_placeholder_token_ids,
            cuda_device_index=engine_cuda_device,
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
            max_send_message_bytes=max_send_bytes,
            admin_api_key=effective_admin_key,
            allow_unauthenticated_unix_admin=allow_unauth_unix,
            check_engine_health=self._check_engine_health,
        )
        self._blob_servicer = BlobServiceServicer(
            self._blob_store,
            is_session_active=self._session.has_active_session,
        )

        bind_addr = _format_host_port(self.host, self.port)
        if not _is_loopback_host(self.host):
            logger.warning(
                "EngineGrpcServer binding to non-loopback address %s without TLS/auth; "
                "restrict network access or front with an authenticating TLS proxy.",
                bind_addr,
            )

        if use_native:
            self._server: grpc.aio.Server | None = None
            native_kwargs: dict[str, object] = {
                "bind_address": bind_addr,
                "session_servicer": self._session,
                "control_servicer": self._control,
                "blob_servicer": self._blob_servicer,
                "max_receive_message_bytes": max_recv_bytes,
                "max_send_message_bytes": max_send_bytes,
                "core_affinity": grpc_core_affinity,
            }
            if extra_native_args:
                try:
                    sig = inspect.signature(NativeEngineTransport)
                    if "extra_channel_args" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        native_kwargs["extra_channel_args"] = extra_native_args
                    else:
                        logger.warning(
                            "NativeEngineTransport does not yet accept extra_channel_args; "
                            "skipping %d extra channel options",
                            len(extra_native_args),
                        )
                except (TypeError, ValueError):
                    native_kwargs["extra_channel_args"] = extra_native_args
            self._native_transport = NativeEngineTransport(**native_kwargs)
            self._sync_native_health_state(self._health.state)
            if self.port == 0:
                self.port = self._native_transport.port
        else:
            self._server = grpc.aio.server(options=merged_options)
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

        now = time.monotonic()
        task = self._engine_health_task
        deadline = self._engine_health_deadline
        if task is not None and task.done():
            self._engine_health_task = None
            self._engine_health_deadline = None
            if not task.cancelled():
                task.exception()
            task = None
            deadline = None

        if task is None:
            task = asyncio.create_task(asyncio.to_thread(self._control._engine_is_healthy))
            deadline = now + _HEALTH_CHECK_TIMEOUT_SECONDS
            self._engine_health_task = task
            self._engine_health_deadline = deadline
            task.add_done_callback(self._consume_engine_health_result)
        else:
            remaining = (deadline - now) if deadline is not None else 0.0
            if remaining <= 0.0:
                self._last_engine_ok = False
                return False

        remaining = max(0.0, (deadline - time.monotonic()) if deadline is not None else 0.0)
        done, _ = await asyncio.wait((task,), timeout=remaining)
        if not done:
            logger.warning(
                "EngineGrpcServer executor health check timed out after %.1fs",
                _HEALTH_CHECK_TIMEOUT_SECONDS,
            )
            self._last_engine_ok = False
            return False
        if self._engine_health_task is task:
            self._engine_health_task = None
            self._engine_health_deadline = None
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

    async def _probe_and_update_health(self) -> bool:
        """Probe executor health and publish the resulting ``HealthState``.

        Returns ``True`` if monitoring should continue, or ``False`` once the server
        is stopping or has transitioned to sticky ``HEALTH_STATE_DEAD``.
        """
        if self._session.is_engine_dead:
            self._last_engine_ok = False
            await self._health.set_state(pb.control_pb2.HEALTH_STATE_DEAD)
            return False
        prev_ok = self._last_engine_ok
        ok = await self._check_engine_health()
        if self._stopping:
            return False
        if self._session.is_engine_dead:
            self._last_engine_ok = False
            await self._health.set_state(pb.control_pb2.HEALTH_STATE_DEAD)
            return False
        if self._session.is_draining or not ok or self._control.is_runtime_parked:
            target_state = pb.control_pb2.HEALTH_STATE_NOT_SERVING
        else:
            target_state = pb.control_pb2.HEALTH_STATE_SERVING
        await self._health.set_state(target_state)
        await self._control.refresh_active_handoffs()
        if ok != prev_ok:
            self._sync_native_health_state(self._health.state)
        return True

    def _sync_native_health_state(self, state: int) -> None:
        if self._native_transport is None:
            return
        engine_ok = bool(
            self._last_engine_ok
            and not self._session.is_engine_dead
            and state != pb.control_pb2.HEALTH_STATE_DEAD
        )
        if state == pb.control_pb2.HEALTH_STATE_DEAD:
            msg = "engine dead"
        elif state == pb.control_pb2.HEALTH_STATE_NOT_SERVING and self._control.is_runtime_parked:
            msg = "runtime parked"
        elif state == pb.control_pb2.HEALTH_STATE_NOT_SERVING and not engine_ok:
            msg = "executor unhealthy"
        else:
            msg = ""
        disagg_caps = getattr(self._capabilities, "disagg", None)
        tb = str(getattr(disagg_caps, "transfer_backend", "") or "")
        ah = (
            int(self._session.disagg_counters.active_handoffs)
            if (self._session.is_draining and tb)
            else 0
        )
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

    async def _rollback_started_transport(self) -> None:
        """Roll back a transport started by ``start()`` without racing concurrent ``stop()``."""
        if self._stop_task is not None:
            return
        if self._native_transport is not None:
            try:
                await self._native_transport.stop(grace=0)
            except Exception as exc:
                logger.warning("EngineGrpcServer rollback native transport stop failed: %s", exc)
        elif self._server is not None and self._server_started:
            try:
                await self._server.stop(grace=0)
            except Exception as exc:
                logger.warning("EngineGrpcServer rollback python server stop failed: %s", exc)
            finally:
                self._server_started = False

    async def start(self) -> None:
        """Start serving ``trtllm.engine.v1`` RPCs and transition HealthState to SERVING."""
        if self._stopping:
            return
        if self._started or self._starting:
            raise RuntimeError("EngineGrpcServer has already been started")
        self._starting = True
        self._start_done_event = asyncio.Event()
        self._loop = asyncio.get_running_loop()
        transport_started = False
        try:
            if self._native_transport is not None:
                await self._native_transport.start()
                transport_started = True
            elif self._server is not None:
                await self._server.start()
                self._server_started = True
                transport_started = True

            if self._stopping:
                return

            await self._probe_and_update_health()
            if self._stopping:
                return

            if self._health_check_interval_s > 0:
                self._health_task = asyncio.create_task(self._monitor_health())
            if (
                self._capabilities.HasField("metrics")
                and self._capabilities.metrics.iteration_stats
                and callable(getattr(self._llm, "get_stats", None))
            ):
                self._iter_stats_task = asyncio.create_task(self._poll_iteration_stats())
            self._started = True
            msg = f"EngineGrpcServer (trtllm.engine.v1, impl={self._server_impl}) started on {self.address}"
            logger.info("%s", msg)
            tllm_logger.info(msg)
        except BaseException:
            if transport_started and not self._stopping:
                await asyncio.shield(self._rollback_started_transport())
            raise
        finally:
            self._starting = False
            if self._start_done_event is not None:
                self._start_done_event.set()
            if self._stopping and self._stop_task is not None:
                await asyncio.shield(self._stop_task)

    async def _poll_iteration_stats(self) -> None:
        """Continuously drain backend iteration stats while a subscribed session is active."""
        while not self._stopping:
            if self._session.has_iter_stats_subscriber():
                poll_fn = getattr(self._control, "poll_backend_iteration_stats", None)
                if callable(poll_fn):
                    try:
                        await poll_fn()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.debug("EngineGrpcServer iteration stats poll failed: %s", exc)
            await asyncio.sleep(_ITER_STATS_POLL_INTERVAL_SECONDS)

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
                if not await self._probe_and_update_health():
                    return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("EngineGrpcServer health monitor error: %s", exc)

    async def _run_stop(self, grace: float) -> None:
        try:
            # If start() is currently launching the transport, wait for it to finish unwinding
            # before tearing down the transport so shutdown runs once with the caller's grace.
            if self._starting and self._start_done_event is not None:
                if self._engine_health_task is not None and not self._engine_health_task.done():
                    self._engine_health_task.cancel()
                await self._start_done_event.wait()

            if self._native_transport is not None:
                begin_draining_fn = getattr(self._native_transport, "begin_draining", None)
                if callable(begin_draining_fn):
                    begin_draining_fn()
            self._session.begin_draining("server shutting down")
            await self._health.enter_graceful_shutdown()
            health_task, self._health_task = self._health_task, None
            await _cancel_and_await_task(health_task)
            iter_stats_task, self._iter_stats_task = self._iter_stats_task, None
            await _cancel_and_await_task(iter_stats_task)
            if self._engine_health_task is not None and not self._engine_health_task.done():
                engine_health_task, self._engine_health_task = self._engine_health_task, None
                self._engine_health_deadline = None
                await _cancel_and_await_task(engine_health_task)
            if self._bg_tasks:
                await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
                self._bg_tasks.clear()

            stop_grace = float(grace)
            remaining_grace = max(0.0, stop_grace)
            cancel_fn = getattr(self._session, "cancel_inflight_for_shutdown", None)

            def _has_pending_work() -> bool:
                pending_admission_fn = getattr(self._session, "has_pending_admission_work", None)
                return self._session.total_inflight_handles() > 0 or bool(
                    callable(pending_admission_fn) and pending_admission_fn()
                )

            if _has_pending_work():
                stop_started = time.monotonic()
                if remaining_grace > 0.0:
                    if remaining_grace <= _SHUTDOWN_TRANSPORT_RESERVE_MAX_SECONDS:
                        transport_reserve = remaining_grace * 0.5
                        flush_reserve = remaining_grace - transport_reserve
                    else:
                        transport_reserve = min(
                            remaining_grace * _SHUTDOWN_TRANSPORT_RESERVE_FRACTION,
                            _SHUTDOWN_TRANSPORT_RESERVE_MAX_SECONDS,
                        )
                        available_for_session = max(0.0, remaining_grace - transport_reserve)
                        flush_reserve = min(
                            available_for_session,
                            max(
                                _SHUTDOWN_FLUSH_MIN_SECONDS,
                                remaining_grace * _SHUTDOWN_FLUSH_FRACTION,
                            ),
                        )
                else:
                    transport_reserve = 0.0
                    flush_reserve = 0.0
                drain_wait = max(0.0, remaining_grace - flush_reserve - transport_reserve)
                drain_deadline = stop_started + drain_wait
                while _has_pending_work() and time.monotonic() < drain_deadline:
                    await asyncio.sleep(
                        min(
                            _SHUTDOWN_DRAIN_POLL_SECONDS,
                            max(0.0, drain_deadline - time.monotonic()),
                        )
                    )
                if callable(cancel_fn):
                    cancel_timeout = flush_reserve if _has_pending_work() else 0.0
                    await cancel_fn(flush_timeout_s=cancel_timeout)
                elapsed = time.monotonic() - stop_started
                remaining_grace = max(0.0, stop_grace - elapsed)
            elif callable(cancel_fn):
                await cancel_fn(flush_timeout_s=0.0)

            if self._native_transport is not None:
                await self._native_transport.stop(grace=remaining_grace)
            elif self._server is not None and self._server_started:
                await self._server.stop(grace=remaining_grace)
                self._server_started = False
        finally:
            self._started = False
            try:
                shutdown_fn = getattr(self._control, "shutdown", None)
                if callable(shutdown_fn):
                    await shutdown_fn()
                else:
                    await self._control.close()
            except Exception as exc:
                logger.debug("EngineGrpcServer control servicer shutdown skipped: %s", exc)
            self._blob_store.release_all()
            try:
                from tensorrt_llm.inputs.media_io import _close_aiohttp_session

                await _close_aiohttp_session()
            except Exception as exc:
                logger.debug("EngineGrpcServer media_io session cleanup skipped: %s", exc)
        logger.info("EngineGrpcServer stopped")
        tllm_logger.info("EngineGrpcServer stopped")

    async def stop(self, grace: float = 5.0) -> None:
        """Gracefully drain and stop the gRPC server, releasing all blobs.

        Shutdown runs inside a shared task shielded from individual caller cancellation so a
        cancelled/timed-out waiter never strands drain or cleanup, and subsequent ``stop()``
        calls await completion of the same shutdown task.
        """
        if self._stop_task is None:
            self._stopping = True
            self._stop_task = asyncio.create_task(self._run_stop(grace))
        await asyncio.shield(self._stop_task)

    async def wait_for_termination(self) -> None:
        if self._native_transport is not None:
            await self._native_transport.wait_for_termination()
        elif self._server is not None:
            await self._server.wait_for_termination()


__all__ = [
    "EngineGrpcServer",
]
