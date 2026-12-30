# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coordinator-side supervisor for offloaded generation frontends and PostprocWorkers."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import math
import os
import shutil
import socket
import stat
import subprocess  # nosec B404
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Coroutine, Optional, Sequence
from urllib.parse import urlparse

import yaml

from tensorrt_llm.executor._offload_session import (
    OFFLOAD_GEN_ERROR_FILENAME,
    _is_unspecified_host,
    arm_parent_death_signal,
    derive_offload_keys,
    probe_tcp_endpoint,
    read_offload_gen_error,
    read_offload_ppw_ready,
    read_signed_manifest,
    resolve_offload_bind_ip,
    write_offload_ppw_ready,
    write_signed_manifest,
)
from tensorrt_llm.executor.ipc import HmacVerificationError
from tensorrt_llm.executor.mpi_session import split_mpi_env
from tensorrt_llm.executor.rpc.rpc_common import RPCCancelled, RPCTimeout
from tensorrt_llm.llmapi.disagg_utils import DisaggServerConfig, parse_disagg_config_file
from tensorrt_llm.logger import logger
from tensorrt_llm.serve import envs
from tensorrt_llm.serve._frontend_processes import (
    FrontendStartupCancelled,
    _input_processor_runs_without_gpu,
    _terminate_attached_frontends,
    _wait_attached_frontends_ready,
)
from tensorrt_llm.serve._offload_config import (
    _apply_coordinator_model_fallbacks,
    _apply_resolved_gen_spec,
    _is_local_path_value,
    _open_verified_regular_file,
    _resolve_manifest_input_tokenizer,
    _resolve_manifest_postprocess_tokenizer_dir,
    _resolve_manifest_tokenizer_dir,
    resolve_frontend_launch,
    serialize_effective_llm_args,
)
from tensorrt_llm.serve.multi_frontend import SharedClockOffset

OFFLOAD_ATTACH_FILENAME = ".offnode_gen_attach.json"
OFFLOAD_DIRECT_PPW_FILENAME = ".offnode_ppw_direct.json"
OFFLOAD_PPW_READY_FILENAME = ".offnode_ppw_ready.json"
OFFLOAD_OWNER_LOCK_FILENAME = ".offnode_owner.lock"
_MAX_UDS_PATH_BYTES = 107
_OFFLOAD_CLOCK_GOOD_DELAY_S = 0.005
_OFFLOAD_CLOCK_FINE_DELAY_S = 0.010
_OFFLOAD_CLOCK_REFINE_INTERVAL_S = 10.0
_SCRUB_ENV = (
    "WEB_CONCURRENCY",
    "TLLM_ENGINE_ENDPOINT",
    "TLLM_SPAWN_PROXY_PROCESS",
    "TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR",
    "TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY",
    "TLLM_EXECUTOR_ATTACH_INFO",
    "TLLM_EXECUTOR_FRONTEND_ID",
    "TLLM_REMOTE_FRONTEND_ATTACHED",
    "TLLM_OFFLOAD_FE_SPEC",
    "TLLM_OFFNODE_PPW_SPEC",
    "TLLM_FRONTEND_READY_FD",
    "TLLM_PPW_READY_FD",
    "TLLM_SERVE_LAUNCHER_UDS",
    "TLLM_FRONTEND_AFFINITY_FD",
    "TLLM_OFFLOAD_CLOCK_DIR",
    "TLLM_OFFLOAD_PARENT_PID",
)


def _ensure_private_dir(path: str) -> None:
    """Create or validate a non-symlink directory owned by this UID with mode 0700."""
    os.makedirs(path, mode=0o700, exist_ok=True)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(
            f"Offload directory must be a regular directory, not a symlink: {path!r}"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"Offload path is not a directory: {path!r}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise PermissionError(
                f"Offload directory {path!r} is owned by uid {st.st_uid}, expected {os.getuid()}"
            )
        if stat.S_IMODE(st.st_mode) != 0o700:
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


def _hosts_match(host_a: str, host_b: str) -> bool:
    a, b = host_a.strip().lower(), host_b.strip().lower()
    if not a or not b:
        return False
    if a == b:
        return True
    both_lo = _is_loopback_host_name(a) and _is_loopback_host_name(b)

    def _resolve_ips(h: str) -> set[str]:
        try:
            ips = {str(info[4][0]) for info in socket.getaddrinfo(h, None, socket.AF_INET)}
        except OSError:
            return set()
        if both_lo:
            return ips
        return {ip for ip in ips if not _is_loopback_host_name(ip)}

    ips_a, ips_b = _resolve_ips(a), _resolve_ips(b)
    return bool(ips_a and ips_b and (ips_a & ips_b))


def is_confirmed_same_host_deployment(
    coord_host: Optional[str],
    gen_host: Optional[str],
) -> bool:
    """Return True only when coordinator and GEN are explicitly configured on the same host."""
    c = (coord_host or "").strip()
    g = (gen_host or "").strip()
    if not c or not g or _is_unspecified_host(c) or _is_unspecified_host(g):
        return False
    c_lo = _is_loopback_host_name(c)
    g_lo = _is_loopback_host_name(g)
    if c_lo and g_lo:
        return True
    if c_lo or g_lo:
        return False
    return _hosts_match(c, g)


def resolve_standalone_offload_gen_index(
    disagg_cfg: DisaggServerConfig,
    host: str,
    port: int,
    explicit_gen_idx: Optional[int] = None,
) -> tuple[int, int]:
    """Resolve ``(gen_idx, server_config_idx)`` for a standalone GEN ``trtllm-serve`` process."""
    gen_entries = [
        (idx, sc) for idx, sc in enumerate(disagg_cfg.server_configs) if sc.type != "ctx"
    ]
    if not gen_entries:
        raise ValueError("Disaggregated config has no generation_servers")
    if explicit_gen_idx is not None:
        if (
            isinstance(explicit_gen_idx, bool)
            or not isinstance(explicit_gen_idx, int)
            or not (0 <= explicit_gen_idx < len(gen_entries))
        ):
            raise ValueError(
                f"offload_generation_frontend_instance_idx must be an integer in "
                f"[0, {len(gen_entries) - 1}], got {explicit_gen_idx!r}"
            )
        return explicit_gen_idx, gen_entries[explicit_gen_idx][0]
    if len(gen_entries) == 1:
        return 0, gen_entries[0][0]
    unspecified = _is_unspecified_host(host)
    match_host = socket.gethostname() if unspecified else host
    matches = [
        (g_idx, sc_idx)
        for g_idx, (sc_idx, sc) in enumerate(gen_entries)
        if sc.port == port and _hosts_match(match_host, sc.hostname or "")
    ]
    if not matches and unspecified:
        matches = [
            (g_idx, sc_idx) for g_idx, (sc_idx, sc) in enumerate(gen_entries) if sc.port == port
        ]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f"Could not uniquely match standalone GEN ({host}:{port}) to generation_servers "
        f"({len(matches)} matches across {len(gen_entries)} instances); set "
        f"offload_generation_frontend_instance_idx explicitly in [0, {len(gen_entries) - 1}]"
    )


def offload_gen_instance_dir(
    config_file: str,
    gen_idx: int,
    *,
    deployment_id: Optional[str] = None,
) -> str:
    """Return a deployment-scoped private rendezvous directory beside ``config_file``.

    When ``deployment_id`` is explicitly shared, the directory tag derives from
    ``deployment_id`` so cross-mount aliases match. Otherwise it derives from
    the config filename so neighboring YAMLs in the same directory never erase
    or overwrite each other's manifests.
    """
    abs_cfg = os.path.abspath(config_file)
    if deployment_id:
        scope_key = f"dep:{deployment_id}"
    else:
        scope_key = f"cfg:{os.path.basename(abs_cfg)}"
    tag = hashlib.sha256(scope_key.encode("utf-8")).hexdigest()[:12]
    return os.path.join(os.path.dirname(abs_cfg), f".offnode_gen_{gen_idx}_{tag}")


def prepare_offload_dir(offload_dir: str) -> None:
    _ensure_private_dir(offload_dir)
    for name in (
        OFFLOAD_ATTACH_FILENAME,
        OFFLOAD_DIRECT_PPW_FILENAME,
        OFFLOAD_PPW_READY_FILENAME,
        OFFLOAD_GEN_ERROR_FILENAME,
    ):
        try:
            os.unlink(os.path.join(offload_dir, name))
        except OSError:
            pass


def _is_loopback_host_name(host: Optional[str]) -> bool:
    h = (host or "").strip().lower().strip("[]").rstrip(".")
    if not h:
        return False
    if h in ("localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _acquire_owner_lock(offload_dir: str) -> int:
    """Acquire a non-blocking exclusive owner lock in ``offload_dir``.

    Rejects a second simultaneous coordinator targeting the same GEN offload
    instance before children start or routes are exposed.
    """
    _ensure_private_dir(offload_dir)
    lock_path = os.path.join(offload_dir, OFFLOAD_OWNER_LOCK_FILENAME)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise ValueError(
            f"Offload owner lock must be a regular file, not a symlink: {lock_path!r}"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Offload owner lock is not a regular file: {lock_path!r}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise PermissionError(
                f"Offload owner lock {lock_path!r} is owned by uid {st.st_uid}, "
                f"expected {os.getuid()}"
            )
        if stat.S_IMODE(st.st_mode) != 0o600:
            os.fchmod(fd, 0o600)
        if sys.platform != "win32":
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(
                    f"Another coordinator already owns offloaded GEN directory {offload_dir!r}"
                ) from exc
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{socket.gethostname()}:{os.getpid()}\n".encode("utf-8"))
    except BaseException:
        os.close(fd)
        raise
    return fd


def _release_owner_lock(fd: Optional[int]) -> None:
    if fd is None:
        return
    try:
        if sys.platform != "win32":
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _create_offload_ipc_dir(num_frontends: int, num_feedins: int) -> str:
    """Create a private UDS directory whose longest socket path fits Linux sun_path (107 B)."""
    max_fe = max(1, num_frontends - 1)
    max_ppw = max(0, num_feedins - 1)
    longest_names = (f"result_{max_fe}.sock", f"ppw_meta_{max_ppw}.sock")

    def _fits(directory: str) -> bool:
        return all(
            len(os.path.join(directory, name).encode("utf-8")) <= _MAX_UDS_PATH_BYTES
            for name in longest_names
        )

    candidate = tempfile.mkdtemp(prefix="trtllm_offload_gen_fe_")
    if _fits(candidate):
        return candidate
    shutil.rmtree(candidate, ignore_errors=True)
    fallback = tempfile.mkdtemp(prefix="tllm_og_", dir="/tmp")  # nosec B108
    if _fits(fallback):
        return fallback
    shutil.rmtree(fallback, ignore_errors=True)
    raise ValueError(
        f"Offload UDS paths exceed Linux {_MAX_UDS_PATH_BYTES}-byte sun_path limit "
        f"even under /tmp (num_frontends={num_frontends}, num_feedins={num_feedins})"
    )


def _probe_offload_rpc_session(
    rpc_addr: str,
    rpc_hmac: bytes,
    session_nonce: str,
    expected_req_addr: str,
    expected_deployment_id: Optional[str],
    *,
    timeout_s: float = 2.0,
) -> int:
    """Verify the live GEN rank-0 RPC session and mint a disjoint attach epoch."""
    from tensorrt_llm.executor.rpc.rpc_client import RPCClient

    client = RPCClient(
        rpc_addr,
        hmac_key=rpc_hmac,
        timeout=timeout_s,
        num_workers=1,
        force_router=True,
    )
    try:
        reply = client.claim_offload_attach_epoch(session_nonce).remote()
    finally:
        try:
            client.close()
        except Exception:
            pass
    if not isinstance(reply, dict) or reply.get("matched") is not True:
        raise ValueError(
            f"GEN RPC endpoint {rpc_addr!r} rejected offload session nonce (abandoned manifest)"
        )
    if reply.get("session_nonce") != session_nonce or reply.get("req_addr") != expected_req_addr:
        raise ValueError(
            f"GEN RPC session identity mismatch on {rpc_addr!r}: "
            f"expected req_addr={expected_req_addr!r}, got {reply.get('req_addr')!r}"
        )
    if expected_deployment_id is not None and reply.get("deployment_id") != expected_deployment_id:
        raise ValueError(
            f"GEN RPC deployment_id mismatch on {rpc_addr!r}: "
            f"expected {expected_deployment_id!r}, got {reply.get('deployment_id')!r}"
        )
    epoch = reply.get("attach_epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError(f"GEN RPC returned invalid attach_epoch: {epoch!r}")
    return epoch


_OFFLOAD_GATED_PATHS = frozenset(
    (
        "/health_generate",
        "/v1/completions",
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/embeddings",
        "/rerank",
        "/v1/rerank",
        "/v2/rerank",
    )
)
_OFFLOAD_GATED_POST_PATHS = frozenset(("/v1/messages/batches",))


def install_offload_readiness_gate(
    app: Any,
    offload_dir: Optional[str],
    executor: Any,
    auth_key: Optional[str],
    deployment_id: Optional[str],
) -> None:
    """Gate offload generation endpoints with HTTP 503 until feed-in owners are live.

    Applies to both Launcher 0 (manifest + live feed-in check) and attached offload
    frontends (live feed-in check). Keeps ``/health`` and ``/steady_clock_offset``
    probes live.
    """
    offload_cfg = getattr(executor, "_offload_cfg", None)
    is_remote_fe = bool(getattr(executor, "_is_remote_offload_frontend", False))
    if offload_cfg is None and not is_remote_fe:
        return
    live_check = getattr(executor, "check_offload_generation_ready", None)
    has_live_check = callable(live_check)

    expected_nonce = offload_cfg.session_nonce if offload_cfg is not None else None
    ready_path = os.path.join(offload_dir, OFFLOAD_PPW_READY_FILENAME) if offload_dir else ""
    att = getattr(executor, "_offload_attach", None) or {}
    expected_num_ppw = len(att.get("ppw_feedin_addrs", []))

    cache_lock = threading.Lock()
    verified_file: tuple[int, int, int] | None = None

    def _is_manifest_ready() -> bool:
        nonlocal verified_file
        if offload_cfg is None:
            return True
        if not offload_dir or not auth_key or not expected_nonce:
            return False
        try:
            st = os.stat(ready_path, follow_symlinks=False)
        except OSError:
            return False
        stamp = (st.st_ino, st.st_ctime_ns, st.st_mtime_ns)
        with cache_lock:
            if verified_file == stamp:
                return True
        ok = read_offload_ppw_ready(
            offload_dir,
            auth_key=auth_key,
            expected_session_nonce=expected_nonce,
            expected_deployment_id=deployment_id,
            expected_num_ppw=expected_num_ppw,
        )
        with cache_lock:
            verified_file = stamp if ok else None
        return ok

    def _is_ppw_ready() -> bool:
        return has_live_check and bool(live_check()) and _is_manifest_ready()

    from starlette.responses import JSONResponse

    class _OffloadReadinessGateMiddleware:
        def __init__(self, asgi_app: Any) -> None:
            self.app = asgi_app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") == "http":
                path = scope.get("path", "")
                method = str(scope.get("method", "")).upper()
                is_gated = path in _OFFLOAD_GATED_PATHS or (
                    method == "POST" and path in _OFFLOAD_GATED_POST_PATHS
                )
                if is_gated and not _is_ppw_ready():
                    resp = JSONResponse(
                        status_code=503,
                        content={
                            "error": (
                                "Offloaded generation PostprocWorkers are not connected to GEN."
                            )
                        },
                    )
                    await resp(scope, receive, send)
                    return
            await self.app(scope, receive, send)

    app.add_middleware(_OffloadReadinessGateMiddleware)


def _sweep_dead_frontend_on_ppws(
    meta_addrs: Sequence[str],
    meta_hmac: bytes,
    frontend_id: int,
    attach_epoch: int,
    *,
    timeout_s: float = 2.0,
) -> int:
    """Retire ``(frontend_id, attach_epoch)`` on every local direct PPW lane."""
    import hmac as _hmac
    import pickle  # nosec B403

    import zmq  # type: ignore[import-not-found]

    if not meta_addrs:
        return 0
    payload = pickle.dumps(
        ("SWEEP_FRONTEND", int(frontend_id), int(attach_epoch)),
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    frame = payload + _hmac.new(meta_hmac, payload, hashlib.sha256).digest()
    ctx = zmq.Context()
    poller = zmq.Poller()
    sockets: list[Any] = []
    acked: set[int] = set()
    try:
        for idx, addr in enumerate(meta_addrs):
            sock = ctx.socket(zmq.DEALER)
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(addr)
            sockets.append(sock)
            poller.register(sock, zmq.POLLIN)
            sock.send(frame, flags=zmq.NOBLOCK)
        sock_to_idx = {s: i for i, s in enumerate(sockets)}
        deadline = time.monotonic() + timeout_s
        while len(acked) < len(sockets) and time.monotonic() < deadline:
            rem_ms = max(1, int((deadline - time.monotonic()) * 1000.0))
            events = dict(poller.poll(timeout=min(rem_ms, 100)))
            for sock in events:
                idx = sock_to_idx[sock]
                try:
                    raw = sock.recv(flags=zmq.NOBLOCK)
                except zmq.ZMQError:
                    continue
                if len(raw) < 32:
                    continue
                body, sig = raw[:-32], raw[-32:]
                expected = _hmac.new(meta_hmac, body, hashlib.sha256).digest()
                if not _hmac.compare_digest(expected, sig):
                    continue
                try:
                    reply = pickle.loads(body)  # nosec B301
                except Exception:
                    continue
                if (
                    isinstance(reply, tuple)
                    and len(reply) >= 3
                    and reply[0] == "SWEEP_ACK"
                    and int(reply[1]) == int(frontend_id)
                    and int(reply[2]) == int(attach_epoch)
                ):
                    acked.add(idx)
        if len(acked) < len(sockets):
            logger.warning(
                "Timed out awaiting SWEEP_ACK for dead frontend %d (epoch %d) on %d/%d PPWs",
                frontend_id,
                attach_epoch,
                len(sockets) - len(acked),
                len(sockets),
            )
        return len(acked)
    finally:
        for s in sockets:
            try:
                poller.unregister(s)
            except Exception:
                pass
            try:
                s.close(linger=0)
            except Exception:
                pass
        try:
            ctx.term()
        except Exception:
            pass


def _format_http_origin(host: str, port: int) -> str:
    h = host.strip()
    if ":" in h and not h.startswith("["):
        return f"http://[{h}]:{port}"
    return f"http://{h}:{port}"


def _host_resolves_only_to_loopback(host: str) -> bool:
    if _is_loopback_host_name(host):
        return True
    try:
        infos = socket.getaddrinfo(host, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
    except OSError:
        return False
    addrs = [str(info[4][0]) for info in infos if info and info[4]]
    return bool(addrs) and all(_is_loopback_host_name(a) for a in addrs)


def _resolve_launcher_clock_url(
    launcher_host: Optional[str],
    launcher_port: Optional[int],
    bind_ip: str,
    *,
    allow_loopback: bool,
    server_socket: Any = None,
) -> Optional[str]:
    """Derive the HTTP clock-sync URL from the actual HTTP listener and port."""
    actual_host = (launcher_host or "").strip()
    actual_port = int(launcher_port or 0)
    if server_socket is not None and hasattr(server_socket, "getsockname"):
        try:
            sock_name = server_socket.getsockname()
            if isinstance(sock_name, tuple) and len(sock_name) >= 2:
                if isinstance(sock_name[0], str) and sock_name[0]:
                    actual_host = sock_name[0]
                if isinstance(sock_name[1], int) and sock_name[1] > 0:
                    actual_port = sock_name[1]
        except OSError:
            pass
    if actual_port <= 0:
        return None
    if not actual_host or _is_unspecified_host(actual_host):
        target = bind_ip
        if not target or _is_unspecified_host(target):
            return None
        if _host_resolves_only_to_loopback(target) and not allow_loopback:
            logger.warning(
                "Offload GEN HTTP listener is wildcard on port %d but IPC bind IP %r is "
                "loopback in a non-same-host deployment; skipping clock URL publication.",
                actual_port,
                target,
            )
            return None
        return _format_http_origin(target, actual_port)
    if _host_resolves_only_to_loopback(actual_host):
        if not allow_loopback:
            logger.warning(
                "Offload GEN HTTP listener bound loopback %s:%d in a non-same-host deployment; "
                "omitting loopback clock URL (bind HTTP to 0.0.0.0 or a reachable address to "
                "enable remote steady-clock calibration).",
                actual_host,
                actual_port,
            )
            return None
        return _format_http_origin(actual_host, actual_port)
    return _format_http_origin(actual_host, actual_port)


def publish_offload_attach_manifest(
    offload_dir: str,
    llm: Any,
    num_frontends: int,
    auth_key: str,
    disagg_launch: Optional[dict[str, Any]],
    deployment_id: Optional[str],
    *,
    launcher_host: Optional[str] = None,
    launcher_port: Optional[int] = None,
    served_model_name: Optional[str] = None,
    allow_loopback: bool = True,
    server_socket: Any = None,
) -> str:
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy

    _ensure_private_dir(offload_dir)
    path, ex = os.path.join(offload_dir, OFFLOAD_ATTACH_FILENAME), llm._executor
    assert isinstance(ex, GenerationExecutorProxy) and ex._offload_cfg is not None
    raw_model = str(llm.args.model)
    raw_served = served_model_name or raw_model
    raw_served_path = Path(raw_served)
    served_model_id = (
        raw_served_path.name
        if raw_served_path.exists() and raw_served_path.is_dir()
        else raw_served
    )
    skip_tok = bool(getattr(llm.args, "skip_tokenizer_init", False))
    in_tok = _resolve_manifest_input_tokenizer(llm.args)
    ppw_out_tok = _resolve_manifest_postprocess_tokenizer_dir(llm.args)
    tok = _resolve_manifest_tokenizer_dir(llm.args)
    raw_tok_mode = getattr(llm.args, "tokenizer_mode", None)
    tok_mode = raw_tok_mode.value if isinstance(raw_tok_mode, Enum) else raw_tok_mode
    launcher_url = _resolve_launcher_clock_url(
        launcher_host,
        launcher_port,
        ex._offload_cfg.bind_ip,
        allow_loopback=allow_loopback,
        server_socket=server_socket,
    )
    payload = {
        "attach_info": ex.multi_frontend_attach_info(),
        "num_frontends": num_frontends,
        "gpus_per_node": llm.args.gpus_per_node,
        "model": raw_model,
        "model_is_local_path": _is_local_path_value(raw_model),
        "served_model_id": served_model_id,
        "input_tokenizer": in_tok,
        "input_tokenizer_is_local_path": _is_local_path_value(in_tok),
        "postprocess_tokenizer_dir": ppw_out_tok,
        "postprocess_tokenizer_dir_is_local_path": _is_local_path_value(ppw_out_tok),
        "tokenizer_dir": tok,
        "tokenizer_dir_is_local_path": _is_local_path_value(tok),
        "skip_tokenizer_init": skip_tok,
        "tokenizer_mode": tok_mode,
        "custom_tokenizer": getattr(llm.args, "custom_tokenizer", None),
        "trust_remote_code": bool(getattr(llm.args, "trust_remote_code", False)),
        "input_processor_runs_without_gpu": bool(_input_processor_runs_without_gpu(llm)),
        "post_processor_hook": llm.args.post_processor_hook,
        "disagg_launch": disagg_launch,
        "deployment_id": deployment_id,
        "launcher_url": launcher_url,
    }
    write_signed_manifest(
        path,
        payload,
        auth_key=auth_key,
        session_nonce=ex._offload_cfg.session_nonce,
        purpose="manifest:attach",
    )
    return path


def _sync_remote_gen_clock(
    launcher_url: str,
    shared_clock: SharedClockOffset,
    *,
    best_delay: Optional[float] = None,
    max_probes: int = 5,
    warmup: bool = True,
) -> tuple[str, Optional[float]]:
    """Bounded NTP steady-clock sync against the remote GEN launcher.

    Publishes only when a valid probe achieves RTT ``<= 10 ms`` (matching
    ``OpenAIDisaggServer``). Returns ``("fine", delay)`` on success or
    ``("none", best_delay)`` without publishing when all probes exceed 10 ms.
    """
    from tensorrt_llm._utils import get_steady_clock_now_in_seconds

    url = f"{launcher_url.rstrip('/')}/steady_clock_offset"

    def _probe() -> tuple[Optional[float], Optional[float]]:
        try:
            t0 = get_steady_clock_now_in_seconds()
            with urllib.request.urlopen(url, timeout=2.0) as resp:  # nosec B310
                t3 = get_steady_clock_now_in_seconds()
                if resp.status != 200:
                    return None, None
                data = json.loads(resp.read().decode("utf-8"))
            t1, t2 = float(data["receive_ts"]), float(data["transmit_ts"])
            delay = (t3 - t0) - (t2 - t1)
            offset = ((t1 - t0) + (t2 - t3)) / 2.0
            if not (math.isfinite(delay) and math.isfinite(offset)) or delay < 0:
                return None, None
            return delay, offset
        except Exception:
            return None, None

    if warmup:
        _probe()  # warm-up probe (discarded)
    best: Optional[tuple[float, float]] = None
    for _ in range(max(1, int(max_probes))):
        delay, offset = _probe()
        if delay is None or offset is None:
            break
        if best is None or delay < best[0]:
            best = (delay, offset)
        if best[0] <= _OFFLOAD_CLOCK_GOOD_DELAY_S:
            break
    if best is None or best[0] > _OFFLOAD_CLOCK_FINE_DELAY_S:
        return "none", best_delay
    delay, offset = best
    try:
        shared_clock.publish(-offset)
        logger.info(
            f"Synced remote GEN steady clock (fine) from {url}: "
            f"delay={delay * 1e3:.2f}ms, offset={-offset:.6f}s"
        )
        return "fine", delay
    except OSError as exc:
        logger.warning(f"Failed publishing remote GEN steady clock offset: {exc}")
        return "none", best_delay


_STANDALONE_LLM_OPTION_KEYS = (
    "backend",
    "generation_config",
    "custom_tokenizer",
    "post_processor_hook",
    "reasoning_parser",
    "trust_remote_code",
    "revision",
    "tensor_parallel_size",
    "pipeline_parallel_size",
    "context_parallel_size",
    "moe_expert_parallel_size",
    "enable_attention_dp",
    "max_batch_size",
    "max_num_tokens",
    "max_seq_len",
    "max_beam_width",
    "num_serve_frontends",
    "num_postprocess_workers",
)


def run_offload_attached_frontend() -> None:
    """Entrypoint for an offloaded GEN attached frontend spawned on the coordinator."""
    from tensorrt_llm.commands import serve as serve_mod

    if ppid_raw := envs.consume("TLLM_OFFLOAD_PARENT_PID"):
        arm_parent_death_signal(int(ppid_raw))
    if not (spec_raw := envs.consume("TLLM_OFFLOAD_FE_SPEC")):
        raise RuntimeError("TLLM_OFFLOAD_FE_SPEC is required")
    spec = json.loads(spec_raw)
    dcfg = parse_disagg_config_file(spec["disagg_config_file"])
    standalone_eff_args = spec.get("standalone_effective_llm_args")
    standalone_cfg_file = spec.get("standalone_config_file")
    launch_extra: dict[str, Any] = {}
    allow_chat_template = bool(dcfg.allow_request_chat_template)
    if isinstance(standalone_eff_args, dict):
        os.environ[serve_mod.DisaggLauncherEnvs.TLLM_DISAGG_ROLE] = (
            serve_mod._DISAGG_SERVER_ROLES.get("gen", "")
        )
        sa_opts = spec.get("standalone_serve_options") or {}
        allow_chat_template = bool(
            allow_chat_template or sa_opts.get("allow_request_chat_template")
        )
        for key in (
            "tool_parser",
            "middleware",
            "chat_template",
            "served_model_name",
            "num_input_processor_workers",
            "num_media_load_workers",
            "enable_prompt_embeds",
        ):
            if sa_opts.get(key) is not None:
                launch_extra[key] = sa_opts[key]
        if sa_opts.get("server_role"):
            from tensorrt_llm.llmapi.disagg_utils import ServerRole

            launch_extra["server_role"] = ServerRole[str(sa_opts["server_role"]).upper()]
        if sa_opts.get("media_io_kwargs") is not None:
            from tensorrt_llm.inputs.multimodal import MultimodalServerConfig

            launch_extra["multimodal_server_config"] = MultimodalServerConfig(
                media_io_kwargs=sa_opts["media_io_kwargs"]
            )
        llm_args = serialize_effective_llm_args(standalone_eff_args)
        llm_args.setdefault("backend", "pytorch")
        llm_args["gpus_per_node"] = int(spec["gpus_per_node"])
        _apply_resolved_gen_spec(llm_args, spec)
    elif standalone_cfg_file:
        fd = _open_verified_regular_file(str(standalone_cfg_file))
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            raw_standalone = yaml.safe_load(fh)
        if raw_standalone is None:
            raw_standalone = {}
        if not isinstance(raw_standalone, dict):
            raise ValueError(
                f"Standalone offload config must be a YAML mapping: {standalone_cfg_file!r}"
            )
        other = serialize_effective_llm_args(raw_standalone)
        sa_allow_chat = serve_mod._pop_bool_config_option(other, "allow_request_chat_template")
        sa_opts = spec.get("standalone_serve_options") or {}
        for key in _STANDALONE_LLM_OPTION_KEYS:
            if sa_opts.get(key) is not None:
                other[key] = sa_opts[key]
        other["gpus_per_node"] = int(spec["gpus_per_node"])
        os.environ[serve_mod.DisaggLauncherEnvs.TLLM_DISAGG_ROLE] = (
            serve_mod._DISAGG_SERVER_ROLES.get("gen", "")
        )
        allow_chat_template = bool(
            allow_chat_template or sa_allow_chat or sa_opts.get("allow_request_chat_template")
        )
        for key in (
            "tool_parser",
            "middleware",
            "chat_template",
            "served_model_name",
            "num_input_processor_workers",
            "num_media_load_workers",
            "enable_prompt_embeds",
        ):
            if sa_opts.get(key) is not None:
                launch_extra[key] = sa_opts[key]
        if sa_opts.get("server_role"):
            from tensorrt_llm.llmapi.disagg_utils import ServerRole

            launch_extra["server_role"] = ServerRole[str(sa_opts["server_role"]).upper()]
        _apply_coordinator_model_fallbacks(other, spec)
        raw_args = serve_mod._build_llm_args_from_disagg_server_cfg(other)
        llm_args = {k: v for k, v in raw_args.items() if k not in ("router", "disagg_cluster")}
    else:
        # A GEN-only MPI launch can use a different index. Each YAML has one GEN entry.
        (sc,) = (server for server in dcfg.server_configs if server.type == "gen")
        role = serve_mod._DISAGG_SERVER_ROLES.get(sc.type, "")
        os.environ[serve_mod.DisaggLauncherEnvs.TLLM_DISAGG_ROLE] = role
        other = {**(sc.other_args or {}), "gpus_per_node": int(spec["gpus_per_node"])}
        # GEN environment overrides belong to the engine host. The coordinator
        # supplies the attachment credentials, lane, and CPU-only environment.
        other.pop("env_overrides", None)
        _apply_coordinator_model_fallbacks(other, spec)
        raw_args = serve_mod._build_llm_args_from_disagg_server_cfg(other)
        llm_args = {k: v for k, v in raw_args.items() if k not in ("router", "disagg_cluster")}
    if llm_args.get("telemetry_config") is None:
        llm_args.pop("telemetry_config", None)
    if spec.get("served_model_id"):
        launch_extra["served_model_name"] = str(spec["served_model_id"])
        launch_extra["verbatim_model_name"] = True
    serve_mod.launch_server(
        host=spec["host"],
        port=int(spec["port"]),
        llm_args=llm_args,
        allow_request_chat_template=allow_chat_template,
        multi_frontend_enabled=True,
        internal_disagg_auth_key=dcfg.internal_request_auth_key,
        **launch_extra,
    )


def maybe_rewrite_offloaded_gen_urls(disagg_cfg: DisaggServerConfig) -> None:
    if not getattr(disagg_cfg, "offload_generation_frontend", False):
        return
    base, rewritten, gen_idx = disagg_cfg.offload_generation_frontend_port, [], 0
    for sc in disagg_cfg.server_configs:
        if sc.type != "ctx":
            nfe = (sc.other_args or {}).get("num_serve_frontends", 1)
            if isinstance(nfe, int) and not isinstance(nfe, bool) and nfe > 1:
                if not hasattr(sc, "_offload_orig_hostname"):
                    setattr(sc, "_offload_orig_hostname", sc.hostname)
                rewritten.append(f"{sc.hostname}:{sc.port}->127.0.0.1:{base + gen_idx}")
                sc.hostname, sc.port = "127.0.0.1", base + gen_idx
            gen_idx += 1
    if rewritten:
        logger.info(f"Offloaded GEN frontend on {socket.gethostname()}: {', '.join(rewritten)}")


def check_offload_managers(managers: Sequence["OffloadGenFrontendManager"]) -> None:
    for idx, mgr in enumerate(managers):
        if mgr.startup_error is not None:
            raise RuntimeError(f"Offloaded GEN supervisor {idx} failed") from mgr.startup_error


async def run_with_offload_watch(
    server_coro: Coroutine[Any, Any, Any], managers: Sequence["OffloadGenFrontendManager"]
) -> None:
    async def _watch() -> None:
        while True:
            check_offload_managers(managers)
            await asyncio.sleep(0.5)

    done, pend = await asyncio.wait(
        (asyncio.create_task(server_coro), asyncio.create_task(_watch())),
        return_when=asyncio.FIRST_COMPLETED,
    )
    for t in pend:
        t.cancel()
    await asyncio.gather(*pend, return_exceptions=True)
    for t in done:
        t.result()


def start_offload_gen_managers(
    disagg_cfg: DisaggServerConfig,
    config_file: Optional[str],
    deployment_id: Optional[str],
    *,
    server_start_timeout: Optional[float] = None,
) -> list["OffloadGenFrontendManager"]:
    if not getattr(disagg_cfg, "offload_generation_frontend", False) or not config_file:
        return []
    assert disagg_cfg.internal_request_auth_key is not None
    attach_timeout_s = 600.0
    if server_start_timeout is not None:
        attach_timeout_s = max(600.0, float(server_start_timeout))
    managers, gen_idx = [], 0
    try:
        for sc in disagg_cfg.server_configs:
            if sc.type != "ctx":
                other = sc.other_args or {}
                nfe = other.get("num_serve_frontends", 1)
                if isinstance(nfe, int) and not isinstance(nfe, bool) and nfe > 1:
                    attach = os.path.join(
                        offload_gen_instance_dir(config_file, gen_idx, deployment_id=deployment_id),
                        OFFLOAD_ATTACH_FILENAME,
                    )
                    fb_model = str(other["model"]) if other.get("model") else None
                    fb_in_tok = str(other["tokenizer"]) if other.get("tokenizer") else None
                    fb_ppw_tok = (
                        str(other["postprocess_tokenizer_dir"])
                        if other.get("postprocess_tokenizer_dir")
                        else None
                    )
                    orig_gen_host = getattr(sc, "_offload_orig_hostname", sc.hostname)
                    mgr = OffloadGenFrontendManager(
                        attach,
                        local_port=disagg_cfg.offload_generation_frontend_port + gen_idx,
                        auth_key=disagg_cfg.internal_request_auth_key,
                        bind_host=disagg_cfg.hostname,
                        bind_interface=disagg_cfg.offload_generation_frontend_bind_interface,
                        deployment_id=deployment_id,
                        coordinator_config_file=os.path.abspath(config_file),
                        attach_timeout_s=attach_timeout_s,
                        fallback_model=fb_model,
                        fallback_tokenizer_dir=fb_in_tok,
                        fallback_postprocess_tokenizer_dir=fb_ppw_tok,
                        gen_host=orig_gen_host,
                    )
                    # Synchronously claim exclusive GEN-slot ownership and reserve
                    # the local listener port before exposing coordinator routes.
                    mgr.acquire_ownership()
                    managers.append(mgr)
                    mgr.start()
                gen_idx += 1
    except Exception:
        for started_mgr in managers:
            started_mgr.stop()
        raise
    return managers


@dataclass(slots=True)
class _OffloadChildren:
    """A PPW failure affects the session. A frontend failure retires only its own epoch."""

    frontends: list[subprocess.Popen]
    postprocessors: list[subprocess.Popen]
    ipc_dir: str
    meta_addrs: Sequence[str]
    meta_key: bytes = field(repr=False)
    attach_epoch: int
    _retired: set[int] = field(default_factory=set, init=False)

    def check(self) -> None:
        for idx, proc in enumerate(self.postprocessors):
            if (rc := proc.poll()) is not None:
                raise RuntimeError(
                    f"Offloaded PostprocWorker {idx} (pid {proc.pid}) exited unexpectedly (rc={rc})"
                )
        has_live_frontend = False
        for fid, proc in enumerate(self.frontends, start=1):
            if fid in self._retired:
                continue
            marker = Path(self.ipc_dir, f".unsettled_frontend_{fid}.json")
            if proc.poll() is None:
                if not marker.is_file():
                    has_live_frontend = True
                    continue
                logger.error(
                    f"Offloaded GEN frontend {fid} failed delivery for epoch {self.attach_epoch}"
                )
                _terminate_attached_frontends([proc])
                if proc.poll() is None:
                    raise RuntimeError(f"Unable to stop stalled GEN frontend {fid}")
            logger.error(
                f"Offloaded GEN frontend {fid} (pid {proc.pid}) exited (rc={proc.returncode})"
            )
            if self.meta_addrs:
                acked = _sweep_dead_frontend_on_ppws(
                    self.meta_addrs, self.meta_key, fid, self.attach_epoch
                )
                if acked < len(self.meta_addrs):
                    # Retry the idempotent sweep on the next supervisor pass.
                    continue
            self._retired.add(fid)
            try:
                marker.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning(f"Failed to remove frontend failure marker: {exc}")
        if self.frontends and not has_live_frontend:
            raise RuntimeError("All offloaded GEN frontends exited")


class OffloadGenFrontendManager:
    """Supervisor running offloaded GEN frontends and direct-push PostprocWorkers locally."""

    def __init__(
        self,
        attach_file: str,
        *,
        local_port: int,
        auth_key: str,
        bind_host: Optional[str] = None,
        bind_interface: Optional[str] = None,
        deployment_id: Optional[str] = None,
        coordinator_config_file: Optional[str] = None,
        attach_timeout_s: float = 600.0,
        remote_probe_interval_s: float = 2.0,
        remote_probe_max_failures: int = 3,
        fallback_model: Optional[str] = None,
        fallback_tokenizer_dir: Optional[str] = None,
        fallback_postprocess_tokenizer_dir: Optional[str] = None,
        gen_host: Optional[str] = None,
    ) -> None:
        self._attach_file = attach_file
        parent = os.path.dirname(os.path.abspath(attach_file))
        self._offload_dir = parent
        self._direct_ppw_file = os.path.join(parent, OFFLOAD_DIRECT_PPW_FILENAME)
        self._ppw_ready_file = os.path.join(parent, OFFLOAD_PPW_READY_FILENAME)
        self._local_port, self._auth_key = local_port, auth_key
        self._bind_host, self._bind_interface = bind_host, bind_interface
        self._gen_host = gen_host
        self._deployment_id = deployment_id
        self._coordinator_config_file = coordinator_config_file
        self._attach_timeout_s = attach_timeout_s
        self._remote_probe_interval_s = remote_probe_interval_s
        self._remote_probe_max_failures = remote_probe_max_failures
        self._fallback_model = fallback_model
        self._fallback_tokenizer_dir = fallback_tokenizer_dir
        self._fallback_postprocess_tokenizer_dir = fallback_postprocess_tokenizer_dir
        self._stop_event, self._lock = threading.Event(), threading.Lock()
        self._fe_procs: list[subprocess.Popen] = []
        self._ppw_procs: list[subprocess.Popen] = []
        self._owner_lock_fd: Optional[int] = None
        self._port_lock: Optional[socket.socket] = None
        self._ipc_dir: Optional[str] = None
        self._published_direct_file = False
        self._published_ready_file = False
        self.startup_error: Optional[Exception] = None
        self._thread = threading.Thread(target=self._run, name="offload_gen_fe_mgr", daemon=True)

    def acquire_ownership(self) -> None:
        """Claim exclusive GEN-slot ownership and reserve the coordinator loopback port."""
        from tensorrt_llm.commands.serve import _reserve_multi_frontend_port

        owner_fd: Optional[int] = None
        port_lock: Optional[socket.socket] = None
        with self._lock:
            need_owner = self._owner_lock_fd is None
            need_port = self._port_lock is None
        if not need_owner and not need_port:
            return
        try:
            if need_owner:
                owner_fd = _acquire_owner_lock(self._offload_dir)
            if need_port:
                port_lock = _reserve_multi_frontend_port(
                    "127.0.0.1", self._local_port, socket.AF_INET
                )
            with self._lock:
                if self._stop_event.is_set():
                    raise FrontendStartupCancelled()
                if owner_fd is not None:
                    self._owner_lock_fd = owner_fd
                    owner_fd = None
                if port_lock is not None:
                    self._port_lock = port_lock
                    port_lock = None
        except BaseException:
            if port_lock is not None:
                try:
                    port_lock.close()
                except OSError:
                    pass
            _release_owner_lock(owner_fd)
            raise

    def start(self) -> None:
        self._thread.start()

    def _spawn_group(
        self,
        cmd: list[str],
        envs: list[dict[str, str]],
        ready_key: str,
        bucket: list[subprocess.Popen],
    ) -> list[subprocess.Popen]:
        procs, rfds = [], []
        try:
            for env in envs:
                if self._stop_event.is_set():
                    return []
                rfd, wfd = os.pipe()
                rfds.append(rfd)
                env[ready_key] = str(wfd)
                try:
                    proc = subprocess.Popen(  # nosec B603
                        cmd,
                        env=env,
                        pass_fds=[wfd],
                        start_new_session=True,
                    )
                finally:
                    os.close(wfd)
                with self._lock:
                    stopped = self._stop_event.is_set()
                    if not stopped:
                        bucket.append(proc)
                if stopped:
                    _terminate_attached_frontends([proc])
                    return []
                procs.append(proc)
            if procs:
                _wait_attached_frontends_ready(procs, rfds, cancelled=self._stop_event)
            return procs
        finally:
            for fd in rfds:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _wait_for_live_manifest(self) -> tuple[Optional[dict[str, Any]], Optional[str], int]:
        deadline = time.monotonic() + self._attach_timeout_s
        last_warn = 0.0
        last_err: Optional[str] = None
        while not self._stop_event.is_set():
            if os.path.isfile(self._attach_file):
                try:
                    manifest, nonce = read_signed_manifest(
                        self._attach_file,
                        auth_key=self._auth_key,
                        expected_deployment_id=self._deployment_id,
                        purpose="manifest:attach",
                    )
                    att = manifest.get("attach_info")
                    req_addr = att.get("request_addr") if isinstance(att, dict) else None
                    rpc_addr = att.get("rpc_addr") if isinstance(att, dict) else None
                    if not isinstance(req_addr, str) or not probe_tcp_endpoint(req_addr, 1.0):
                        raise ValueError(
                            f"Manifest GEN endpoint {req_addr!r} is unreachable (abandoned manifest)"
                        )
                    if not isinstance(rpc_addr, str) or not rpc_addr:
                        raise ValueError("Offload attach manifest is missing attach_info.rpc_addr")
                    feedins = list(att.get("ppw_feedin_addrs", [])) if isinstance(att, dict) else []
                    keys = derive_offload_keys(self._auth_key, nonce, len(feedins))
                    rem = max(0.25, min(2.0, deadline - time.monotonic()))
                    attach_epoch = _probe_offload_rpc_session(
                        rpc_addr,
                        keys.rpc,
                        nonce,
                        req_addr,
                        self._deployment_id,
                        timeout_s=rem,
                    )
                    return manifest, nonce, attach_epoch
                except OSError as exc:
                    last_err = str(exc)
                except (
                    ValueError,
                    HmacVerificationError,
                    TimeoutError,
                    RPCTimeout,
                    RPCCancelled,
                    RuntimeError,
                ) as exc:
                    last_err = str(exc)
                    now = time.monotonic()
                    if now - last_warn >= 5.0:
                        logger.warning(
                            f"Waiting for valid live offload manifest {self._attach_file}: {exc}"
                        )
                        last_warn = now
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {self._attach_timeout_s:.1f}s waiting for live GEN offload "
                    f"manifest {self._attach_file} (last error: {last_err})"
                )
            self._stop_event.wait(0.25)
        return None, None, 0

    def _run(self) -> None:
        try:
            self.acquire_ownership()
            manifest, nonce, attach_epoch = self._wait_for_live_manifest()
            if manifest is None or nonce is None or self._stop_event.is_set():
                return

            if not isinstance(manifest.get("trust_remote_code"), bool):
                raise ValueError(
                    "Offload attach manifest missing required boolean 'trust_remote_code'"
                )
            if manifest.get("input_processor_runs_without_gpu") is not True:
                raise ValueError(
                    "Offloaded GEN frontend requires an input processor with "
                    "runs_without_gpu=True (or DefaultInputProcessor), got "
                    f"{manifest.get('input_processor_runs_without_gpu')!r}"
                )

            att, num_fe = manifest["attach_info"], int(manifest["num_frontends"])
            feedins = list(att.get("ppw_feedin_addrs", []))
            direct_on = bool(att.get("direct_postproc_active", False))
            keys = derive_offload_keys(self._auth_key, nonce, len(feedins))
            gen_ip = str(att.get("gen_ip", ""))
            confirmed_same_host = (
                is_confirmed_same_host_deployment(self._bind_host, self._gen_host)
                if self._gen_host is not None
                else (gen_ip.startswith("127.") or self._bind_interface == "lo")
            )
            allow_lo = confirmed_same_host or self._bind_interface == "lo"

            fe_spec_dict, ppw_tokenizer_dir = resolve_frontend_launch(
                manifest,
                local_port=self._local_port,
                coordinator_config_file=self._coordinator_config_file,
                fallback_model=self._fallback_model,
                fallback_tokenizer_dir=self._fallback_tokenizer_dir,
                fallback_postprocess_tokenizer_dir=self._fallback_postprocess_tokenizer_dir,
            )

            coord_ip: Optional[str] = None
            if direct_on:
                if envs.TRTLLM_PROXY_BATCH_REQUESTS == "1":
                    raise ValueError(
                        "Offloaded ADP direct postproc is incompatible with "
                        "TRTLLM_PROXY_BATCH_REQUESTS=1; unset "
                        "TRTLLM_PROXY_BATCH_REQUESTS or set it to 0."
                    )
                eff_bind_host = self._bind_host
                if (
                    not allow_lo
                    and self._bind_interface is None
                    and _is_loopback_host_name(eff_bind_host)
                ):
                    # Keep the coordinator's private localhost HTTP listener
                    # while resolving a reachable non-loopback node IPv4 for
                    # cross-node direct PPW sockets.
                    eff_bind_host = None
                coord_ip = resolve_offload_bind_ip(
                    bind_host=eff_bind_host,
                    interface=self._bind_interface,
                    allow_loopback=allow_lo,
                    require_local_bind=not allow_lo,
                )
            ipc_dir = _create_offload_ipc_dir(num_fe, len(feedins))
            with self._lock:
                if self._stop_event.is_set():
                    shutil.rmtree(ipc_dir, ignore_errors=True)
                    return
                self._ipc_dir = ipc_dir

            res_addrs = [att["launcher_result_addr"]] + [
                f"ipc://{ipc_dir}/result_{i}.sock" for i in range(1, num_fe)
            ]
            result_hex = keys.frontend.hex()
            meta_hex = keys.ppw_meta.hex()
            base_env, _ = split_mpi_env()
            for k in _SCRUB_ENV:
                base_env.pop(k, None)
            base_env.update(
                {
                    "CUDA_VISIBLE_DEVICES": "",
                    "TLLM_DISABLE_MPI": "1",
                    "TLLM_OFFLOAD_CLOCK_DIR": ipc_dir,
                    "TLLM_OFFLOAD_PARENT_PID": str(os.getpid()),
                }
            )

            meta_addrs = [f"ipc://{ipc_dir}/ppw_meta_{i}.sock" for i in range(len(feedins))]
            port_files = [f"{ipc_dir}/ppw_direct_port_{i}.txt" for i in range(len(feedins))]
            feedouts = [[a, result_hex] for a in res_addrs]
            trust_remote_code = bool(manifest["trust_remote_code"])
            ppw_envs = []
            for i, f_addr in enumerate(feedins):
                spec = {
                    "ppw_idx": i,
                    "feedin_addr": f_addr,
                    "feedin_hmac": keys.ppw_feedins[i].hex(),
                    "feedout_addrs": feedouts,
                    "tokenizer_dir": ppw_tokenizer_dir,
                    "trust_remote_code": trust_remote_code,
                    "post_processor_hook": manifest.get("post_processor_hook"),
                    "direct_pull_hmac": keys.direct_ppw.hex() if direct_on else None,
                    "direct_bind_ip": coord_ip if direct_on else None,
                    "direct_port_file": port_files[i] if direct_on else None,
                    "meta_ipc_addr": meta_addrs[i] if direct_on else None,
                    "meta_hmac": meta_hex if direct_on else None,
                    "rpc_addr": att["rpc_addr"],
                    "rpc_hmac_key": keys.rpc.hex(),
                    "session_nonce": nonce,
                    "attach_epoch": attach_epoch,
                }
                ppw_envs.append({**base_env, "TLLM_OFFNODE_PPW_SPEC": json.dumps(spec)})
            ppw_entry = (
                "from tensorrt_llm.llmapi.engine_client.postproc_worker import "
                "_run_offnode_postproc_worker; _run_offnode_postproc_worker()"
            )
            ppw_procs = self._spawn_group(
                [sys.executable, "-c", ppw_entry], ppw_envs, "TLLM_PPW_READY_FD", self._ppw_procs
            )
            if self._stop_event.is_set():
                return

            if ppw_procs:
                _ensure_private_dir(os.path.dirname(self._ppw_ready_file))
                with self._lock:
                    if self._stop_event.is_set():
                        return
                    write_offload_ppw_ready(
                        os.path.dirname(self._ppw_ready_file),
                        auth_key=self._auth_key,
                        session_nonce=nonce,
                        deployment_id=manifest.get("deployment_id"),
                        num_ppw=len(ppw_procs),
                        attach_epoch=attach_epoch,
                    )
                    self._published_ready_file = True

            fe_att: dict[str, Any] = {
                "mode": "classic",
                "offnode": True,
                "attach_epoch": attach_epoch,
                "session_nonce": nonce,
                "expected_ppw": len(feedins),
                "request_addr": att["request_addr"],
                "result_addrs": res_addrs,
                "hmac_key": result_hex,
                "request_hmac_key": keys.frontend_request.hex(),
                "model_world_size": att["model_world_size"],
                "rpc_addr": att["rpc_addr"],
                "rpc_hmac_key": keys.rpc.hex(),
                "prompt_tail_tokens": att.get("prompt_tail_tokens", 0),
                "kv_cache_enable_block_reuse": att.get("kv_cache_enable_block_reuse"),
            }
            if ppw_procs and direct_on:
                d_addrs = [
                    f"tcp://{coord_ip}:{Path(p).read_text(encoding='utf-8').strip()}"
                    for p in port_files
                ]
                _ensure_private_dir(os.path.dirname(self._direct_ppw_file))
                with self._lock:
                    if self._stop_event.is_set():
                        return
                    dp_doc = {
                        "ppw_direct_addrs": d_addrs,
                        "num_ppw": len(d_addrs),
                        "deployment_id": manifest.get("deployment_id"),
                    }
                    write_signed_manifest(
                        self._direct_ppw_file,
                        dp_doc,
                        auth_key=self._auth_key,
                        session_nonce=nonce,
                        purpose="manifest:direct_ppw",
                    )
                    self._published_direct_file = True
                fe_att["ppw_meta_addrs"] = meta_addrs
                fe_att["ppw_meta_hmac_key"] = meta_hex

            fe_spec = json.dumps(fe_spec_dict)
            fe_att_json = json.dumps(fe_att)
            fe_envs = [
                {
                    **base_env,
                    "TLLM_EXECUTOR_ATTACH_INFO": fe_att_json,
                    "TLLM_EXECUTOR_FRONTEND_ID": str(fid),
                    "TLLM_OFFLOAD_FE_SPEC": fe_spec,
                }
                for fid in range(1, num_fe)
            ]
            fe_entry = (
                "from tensorrt_llm.serve._offload_frontend import run_offload_attached_frontend; "
                "run_offload_attached_frontend()"
            )
            fe_procs = self._spawn_group(
                [sys.executable, "-c", fe_entry],
                fe_envs,
                "TLLM_FRONTEND_READY_FD",
                self._fe_procs,
            )
            if self._stop_event.is_set():
                return

            children = _OffloadChildren(
                fe_procs,
                ppw_procs,
                ipc_dir,
                meta_addrs if direct_on else (),
                keys.ppw_meta,
                attach_epoch,
            )
            self._supervise(
                children,
                nonce,
                str(att["request_addr"]),
                manifest.get("launcher_url"),
                confirmed_same_host,
            )
        except FrontendStartupCancelled:
            if not self._stop_event.is_set():
                self.startup_error = RuntimeError("Offloaded GEN frontend startup cancelled")
        except Exception as exc:
            self.startup_error = exc
            logger.error(f"Offloaded GEN frontend supervisor error:\n{traceback.format_exc()}")
        finally:
            self._cleanup_resources()

    def _supervise(
        self,
        children: _OffloadChildren,
        nonce: str,
        req_addr: str,
        launcher_url: Optional[str],
        confirmed_same_host: bool,
    ) -> None:
        """Track the live session independently of startup and manifest publication."""
        if isinstance(launcher_url, str) and launcher_url:
            parsed_lhost = urlparse(launcher_url).hostname or ""
            if _host_resolves_only_to_loopback(parsed_lhost) and not confirmed_same_host:
                logger.warning(
                    "Refusing loopback GEN clock URL %r for non-same-host deployment "
                    "(coordinator=%r, gen=%r).",
                    launcher_url,
                    self._bind_host,
                    self._gen_host,
                )
                launcher_url = None
        shared_clock = SharedClockOffset(children.ipc_dir)
        clock_fine = True
        clock_best_delay: Optional[float] = None
        clock_retry_budget = 0
        clock_next_refine = 0.0
        if isinstance(launcher_url, str) and launcher_url:
            clock_quality, clock_best_delay = _sync_remote_gen_clock(launcher_url, shared_clock)
            clock_fine = clock_quality == "fine"
            clock_retry_budget = 0 if clock_fine else 10
            clock_next_refine = 0.0

        logger.info(
            f"Offloaded GEN frontends ready on 127.0.0.1:{self._local_port}: "
            f"{len(children.frontends)} frontends + {len(children.postprocessors)} PostprocWorkers"
        )

        # Monitor local child liveness AND remote GEN launcher reachability.
        last_probe, probe_failures = time.monotonic(), 0
        while not self._stop_event.wait(0.5):
            gen_fatal = read_offload_gen_error(
                self._offload_dir,
                auth_key=self._auth_key,
                expected_session_nonce=nonce,
                expected_deployment_id=self._deployment_id,
            )
            if gen_fatal is not None:
                raise RuntimeError(f"Remote GEN session failed fatally: {gen_fatal}")
            children.check()
            now = time.monotonic()
            if now - last_probe >= self._remote_probe_interval_s:
                last_probe = now
                if (
                    not clock_fine
                    and clock_retry_budget > 0
                    and now >= clock_next_refine
                    and isinstance(launcher_url, str)
                    and launcher_url
                ):
                    clock_retry_budget -= 1
                    clock_quality, clock_best_delay = _sync_remote_gen_clock(
                        launcher_url,
                        shared_clock,
                        best_delay=clock_best_delay,
                        max_probes=1,
                        warmup=False,
                    )
                    clock_fine = clock_quality == "fine"
                    clock_next_refine = 0.0
                if probe_tcp_endpoint(req_addr, timeout_s=1.0):
                    probe_failures = 0
                else:
                    probe_failures += 1
                    if probe_failures >= self._remote_probe_max_failures:
                        raise RuntimeError(
                            f"Remote GEN launcher endpoint {req_addr} unreachable for "
                            f"{probe_failures} consecutive probes"
                        )

    def _cleanup_resources(self) -> None:
        with self._lock:
            fe_procs, self._fe_procs = list(self._fe_procs), []
            ppw_procs, self._ppw_procs = list(self._ppw_procs), []
            port_lock, self._port_lock = self._port_lock, None
            ipc_dir, self._ipc_dir = self._ipc_dir, None
            unlink_direct, self._published_direct_file = self._published_direct_file, False
            unlink_ready, self._published_ready_file = self._published_ready_file, False
            owner_lock_fd, self._owner_lock_fd = self._owner_lock_fd, None
        # Drain attached frontends first so in-flight requests still receive PPW outputs.
        if fe_procs:
            _terminate_attached_frontends(fe_procs)
        if ppw_procs:
            _terminate_attached_frontends(ppw_procs)
        if port_lock is not None:
            try:
                port_lock.close()
            except OSError:
                pass
        if ipc_dir:
            shutil.rmtree(ipc_dir, ignore_errors=True)
        if unlink_direct:
            try:
                os.unlink(self._direct_ppw_file)
            except OSError:
                pass
        if unlink_ready:
            try:
                os.unlink(self._ppw_ready_file)
            except OSError:
                pass
        # Release GEN-slot ownership only after final manifest cleanup completes.
        _release_owner_lock(owner_lock_fd)

    def stop(self) -> None:
        self._stop_event.set()
        self._cleanup_resources()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            # Cover sequential termination grace + SIGKILL escalation for frontends & PPWs.
            self._thread.join(timeout=25.0)
