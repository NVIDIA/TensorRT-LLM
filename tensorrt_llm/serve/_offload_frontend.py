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
from pathlib import Path
from typing import Any, Coroutine, Optional, Sequence

import yaml

from tensorrt_llm.executor.direct_postproc import (
    OFFLOAD_GEN_ERROR_FILENAME,
    _is_unspecified_host,
    arm_parent_death_signal,
    derive_offload_keys,
    probe_tcp_endpoint,
    read_offload_gen_error,
    read_signed_manifest,
    resolve_offload_bind_ip,
    write_signed_manifest,
)
from tensorrt_llm.executor.ipc import HmacVerificationError
from tensorrt_llm.executor.mpi_session import split_mpi_env
from tensorrt_llm.llmapi.disagg_utils import DisaggServerConfig, parse_disagg_config_file
from tensorrt_llm.logger import logger
from tensorrt_llm.serve._frontend_processes import (
    FrontendStartupCancelled,
    _input_processor_runs_without_gpu,
    _terminate_attached_frontends,
    _wait_attached_frontends_ready,
)
from tensorrt_llm.serve.multi_frontend import SharedClockOffset

OFFLOAD_ATTACH_FILENAME = ".offnode_gen_attach.json"
OFFLOAD_DIRECT_PPW_FILENAME = ".offnode_ppw_direct.json"
OFFLOAD_PPW_READY_FILENAME = ".offnode_ppw_ready.json"
OFFLOAD_OWNER_LOCK_FILENAME = ".offnode_owner.lock"
_MAX_UDS_PATH_BYTES = 107
_OFFLOAD_CLOCK_GOOD_DELAY_S = 0.005
_OFFLOAD_CLOCK_FINE_DELAY_S = 0.010
_OFFLOAD_CLOCK_COARSE_MAX_DELAY_S = 0.050
_OFFLOAD_CLOCK_REFINE_INTERVAL_S = 10.0
_SCRUB_ENV = (
    "WEB_CONCURRENCY",
    "TLLM_ENGINE_ENDPOINT",
    "TLLM_SPAWN_PROXY_PROCESS",
    "TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR",
    "TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY",
    "TLLM_EXECUTOR_ATTACH_INFO",
    "TLLM_EXECUTOR_FRONTEND_ID",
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


def _resolve_coordinator_path(
    primary: Optional[str],
    *fallbacks: Optional[str],
) -> Optional[str]:
    """Resolve a model or tokenizer path on the coordinator node.

    Preserves HuggingFace repo IDs (non-absolute paths) and locally reachable
    paths. When ``primary`` is an absolute path that does not exist on the
    coordinator (e.g. a GEN node's local NVMe ``/raid/...`` cache), falls back
    to the first usable coordinator-side path.
    """

    def _is_missing_abs(p: Optional[str]) -> bool:
        return isinstance(p, str) and bool(p) and os.path.isabs(p) and not os.path.exists(p)

    candidates = [str(p) for p in (primary, *fallbacks) if isinstance(p, (str, Path)) and str(p)]
    for candidate in candidates:
        if not _is_missing_abs(candidate):
            if primary and candidate != str(primary):
                logger.info(
                    f"Offload path {str(primary)!r} is unreachable on coordinator; "
                    f"falling back to {candidate!r}"
                )
            return candidate
    return candidates[0] if candidates else None


def _open_verified_regular_file(path: str) -> int:
    """Open a non-symlink regular file owned by this UID (same trust bar as _ensure_private_dir)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(
            f"Offload config must be a readable regular file, not a symlink: {path!r}"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Offload config path is not a regular file: {path!r}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise PermissionError(
                f"Offload config {path!r} is owned by uid {st.st_uid}, expected {os.getuid()}"
            )
    except Exception:
        os.close(fd)
        raise
    return fd


def _resolve_standalone_config_path(dl: dict[str, Any], local_disagg_cfg_file: str) -> str:
    """Resolve a GEN-published standalone config path on the coordinator node."""
    raw_sc = str(dl["standalone_config_file"])
    gen_disagg = dl.get("disagg_config_file")
    if isinstance(gen_disagg, str) and gen_disagg and local_disagg_cfg_file:
        gen_dir = os.path.dirname(os.path.abspath(gen_disagg))
        coord_dir = os.path.dirname(os.path.abspath(local_disagg_cfg_file))
        if gen_dir != coord_dir:
            try:
                rel = os.path.relpath(os.path.abspath(raw_sc), gen_dir)
            except ValueError:
                rel = ""
            if rel and not os.path.isabs(rel) and rel != ".." and not rel.startswith(".." + os.sep):
                remapped = os.path.normpath(os.path.join(coord_dir, rel))
                if os.path.lexists(remapped):
                    return remapped
    return raw_sc


def _hosts_match(host_a: str, host_b: str) -> bool:
    a, b = host_a.strip().lower(), host_b.strip().lower()
    if not a or not b:
        return False
    if a == b:
        return True

    def _resolve_ips(h: str) -> set[str]:
        try:
            return {str(info[4][0]) for info in socket.getaddrinfo(h, None, socket.AF_INET)}
        except OSError:
            return set()

    ips_a, ips_b = _resolve_ips(a), _resolve_ips(b)
    return bool(ips_a and ips_b and (ips_a & ips_b))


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
    fallback = tempfile.mkdtemp(prefix="tllm_og_", dir="/tmp")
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
    )
)


def install_offload_readiness_gate(
    app: Any,
    offload_dir: str,
    executor: Any,
    auth_key: str,
    deployment_id: Optional[str],
) -> None:
    """Gate launcher-0 generation endpoints with HTTP 503 until all coordinator PPWs connect.

    Keeps manifest publication, ``/health``, and ``/steady_clock_offset`` probes live.
    """
    offload_cfg = getattr(executor, "_offload_cfg", None)
    if offload_cfg is None:
        return
    expected_nonce = offload_cfg.session_nonce
    ready_path = os.path.join(offload_dir, OFFLOAD_PPW_READY_FILENAME)
    att = getattr(executor, "_offload_attach", None) or {}
    expected_num_ppw = len(att.get("ppw_feedin_addrs", []))

    cache_lock = threading.Lock()
    cache_state: dict[str, Any] = {"mtime_ns": None, "ready": False}

    def _is_ppw_ready() -> bool:
        try:
            st = os.stat(ready_path)
        except OSError:
            with cache_lock:
                cache_state["mtime_ns"] = None
                cache_state["ready"] = False
            return False
        with cache_lock:
            if cache_state["mtime_ns"] == st.st_mtime_ns and cache_state["ready"]:
                return True
        try:
            doc, nonce = read_signed_manifest(
                ready_path,
                auth_key=auth_key,
                expected_deployment_id=deployment_id,
                purpose="manifest:ppw_ready",
            )
            ok = (
                nonce == expected_nonce
                and isinstance(doc.get("num_ppw"), int)
                and doc["num_ppw"] >= expected_num_ppw
            )
        except (OSError, ValueError, HmacVerificationError):
            ok = False
        with cache_lock:
            cache_state["mtime_ns"] = st.st_mtime_ns
            cache_state["ready"] = ok
        return ok

    from starlette.responses import JSONResponse

    class _OffloadReadinessGateMiddleware:
        def __init__(self, asgi_app: Any) -> None:
            self.app = asgi_app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") == "http":
                path = scope.get("path", "")
                if path in _OFFLOAD_GATED_PATHS and not _is_ppw_ready():
                    resp = JSONResponse(
                        status_code=503,
                        content={
                            "error": (
                                "Offloaded generation PostprocWorkers have not finished "
                                "connecting to this GEN launcher yet."
                            )
                        },
                    )
                    await resp(scope, receive, send)
                    return
            await self.app(scope, receive, send)

    app.add_middleware(_OffloadReadinessGateMiddleware)


def _resolve_manifest_tokenizer_dir(llm_args: Any) -> Optional[str]:
    """Resolve a JSON-serializable tokenizer path/identifier for the coordinator PPW."""
    if getattr(llm_args, "skip_tokenizer_init", False):
        return None
    for candidate in (
        getattr(llm_args, "postprocess_tokenizer_dir", None),
        getattr(llm_args, "_configured_tokenizer", None),
        getattr(llm_args, "tokenizer", None),
    ):
        if isinstance(candidate, (str, Path)) and str(candidate):
            return str(candidate)
    tok_obj = getattr(llm_args, "tokenizer", None)
    if tok_obj is not None:
        inner = getattr(tok_obj, "tokenizer", tok_obj)
        name_or_path = getattr(inner, "name_or_path", None)
        if isinstance(name_or_path, (str, Path)) and str(name_or_path):
            return str(name_or_path)
    model_val = getattr(llm_args, "model", None)
    return str(model_val) if isinstance(model_val, (str, Path)) and str(model_val) else None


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
) -> str:
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy

    _ensure_private_dir(offload_dir)
    path, ex = os.path.join(offload_dir, OFFLOAD_ATTACH_FILENAME), llm._executor
    assert isinstance(ex, GenerationExecutorProxy) and ex._offload_cfg is not None
    tok = _resolve_manifest_tokenizer_dir(llm.args)
    l_host = launcher_host
    if not l_host or _is_unspecified_host(l_host):
        l_host = ex._offload_cfg.bind_ip
    launcher_url = f"http://{l_host}:{launcher_port}" if launcher_port else None
    payload = {
        "attach_info": ex.multi_frontend_attach_info(),
        "num_frontends": num_frontends,
        "gpus_per_node": llm.args.gpus_per_node,
        "model": str(llm.args.model),
        "tokenizer_dir": tok,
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

    Returns ``(quality, published_delay)`` where ``quality`` is:
      - ``"fine"``: RTT ``<= 10 ms`` (matching ``OpenAIDisaggServer``); final.
      - ``"coarse"``: ``10 ms < RTT <= 50 ms`` AND ``|offset| > delay / 2``
        (strictly improves error bound over zero correction) and strictly
        tighter than ``best_delay``; caller should continue bounded refinement.
      - ``"none"``: no sample improved the bound; nothing published.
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
    if best is None or best[0] > _OFFLOAD_CLOCK_COARSE_MAX_DELAY_S:
        return "none", best_delay
    delay, offset = best
    if delay <= _OFFLOAD_CLOCK_FINE_DELAY_S:
        quality = "fine"
    elif abs(offset) > delay / 2.0 and (best_delay is None or delay < best_delay):
        quality = "coarse"
    else:
        return "none", best_delay
    try:
        shared_clock.publish(-offset)
        logger.info(
            f"Synced remote GEN steady clock ({quality}) from {url}: "
            f"delay={delay * 1e3:.2f}ms, offset={-offset:.6f}s"
        )
        return quality, delay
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


def _apply_coordinator_model_fallbacks(other: dict[str, Any], spec: dict[str, Any]) -> None:
    """Rewrite GEN-only unreachable paths in ``other`` to coordinator-reachable fallbacks."""
    resolved_model = _resolve_coordinator_path(
        other.get("model"), spec.get("model"), spec.get("tokenizer")
    )
    if resolved_model is not None:
        other["model"] = resolved_model
    if other.get("tokenizer") is not None or spec.get("tokenizer") is not None:
        resolved_tok = _resolve_coordinator_path(
            other.get("tokenizer"), spec.get("tokenizer"), other.get("model")
        )
        if resolved_tok is not None and (
            other.get("tokenizer") is not None or resolved_tok != other.get("model")
        ):
            other["tokenizer"] = resolved_tok
    if other.get("postprocess_tokenizer_dir") is not None:
        other["postprocess_tokenizer_dir"] = _resolve_coordinator_path(
            other.get("postprocess_tokenizer_dir"),
            spec.get("tokenizer"),
            other.get("tokenizer"),
            other.get("model"),
        )


def run_offload_attached_frontend() -> None:
    """Entrypoint for an offloaded GEN attached frontend spawned on the coordinator."""
    from tensorrt_llm.commands import serve as serve_mod

    if ppid_raw := os.environ.pop("TLLM_OFFLOAD_PARENT_PID", None):
        arm_parent_death_signal(int(ppid_raw))
    if not (spec_raw := os.environ.pop("TLLM_OFFLOAD_FE_SPEC", None)):
        raise RuntimeError("TLLM_OFFLOAD_FE_SPEC is required")
    spec = json.loads(spec_raw)
    dcfg = parse_disagg_config_file(spec["disagg_config_file"])
    standalone_cfg_file = spec.get("standalone_config_file")
    launch_extra: dict[str, Any] = {}
    allow_chat_template = bool(dcfg.allow_request_chat_template)
    if standalone_cfg_file:
        fd = _open_verified_regular_file(str(standalone_cfg_file))
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            raw_standalone = yaml.safe_load(fh)
        if raw_standalone is None:
            raw_standalone = {}
        if not isinstance(raw_standalone, dict):
            raise ValueError(
                f"Standalone offload config must be a YAML mapping: {standalone_cfg_file!r}"
            )
        other = dict(raw_standalone)
        sa_allow_chat = serve_mod._pop_bool_config_option(other, "allow_request_chat_template")
        other.pop("internal_request_auth_key", None)
        other.pop("offload_generation_frontend_disagg_config", None)
        other.pop("offload_generation_frontend_instance_idx", None)
        other.pop("disagg_cluster", None)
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
    else:
        sc = dcfg.server_configs[int(spec["instance_idx"])]
        role = serve_mod._DISAGG_SERVER_ROLES.get(sc.type, "")
        os.environ[serve_mod.DisaggLauncherEnvs.TLLM_DISAGG_ROLE] = role
        other = {**(sc.other_args or {}), "gpus_per_node": int(spec["gpus_per_node"])}
    _apply_coordinator_model_fallbacks(other, spec)
    raw_args = serve_mod._build_llm_args_from_disagg_server_cfg(other)
    llm_args = {k: v for k, v in raw_args.items() if k not in ("router", "disagg_cluster")}
    if llm_args.get("telemetry_config") is None:
        llm_args.pop("telemetry_config", None)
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
    ctx_model: Optional[str] = None
    ctx_tok: Optional[str] = None
    for sc in disagg_cfg.server_configs:
        if sc.type == "ctx":
            c_other = sc.other_args or {}
            if ctx_model is None and c_other.get("model"):
                ctx_model = str(c_other["model"])
            c_tok = (
                c_other.get("postprocess_tokenizer_dir")
                or c_other.get("tokenizer")
                or c_other.get("model")
            )
            if ctx_tok is None and c_tok:
                ctx_tok = str(c_tok)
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
                    fb_model = str(other["model"]) if other.get("model") else ctx_model
                    raw_fb_tok = (
                        other.get("postprocess_tokenizer_dir")
                        or other.get("tokenizer")
                        or other.get("model")
                    )
                    fb_tok = str(raw_fb_tok) if raw_fb_tok else (ctx_tok or fb_model)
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
                        fallback_tokenizer_dir=fb_tok,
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
    ) -> None:
        self._attach_file = attach_file
        parent = os.path.dirname(os.path.abspath(attach_file))
        self._offload_dir = parent
        self._direct_ppw_file = os.path.join(parent, OFFLOAD_DIRECT_PPW_FILENAME)
        self._ppw_ready_file = os.path.join(parent, OFFLOAD_PPW_READY_FILENAME)
        self._local_port, self._auth_key = local_port, auth_key
        self._bind_host, self._bind_interface = bind_host, bind_interface
        self._deployment_id = deployment_id
        self._coordinator_config_file = coordinator_config_file
        self._attach_timeout_s = attach_timeout_s
        self._remote_probe_interval_s = remote_probe_interval_s
        self._remote_probe_max_failures = remote_probe_max_failures
        self._fallback_model = fallback_model
        self._fallback_tokenizer_dir = fallback_tokenizer_dir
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
                    proc = subprocess.Popen(cmd, env=env, pass_fds=[wfd])  # nosec B603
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
                except (ValueError, HmacVerificationError, TimeoutError, RuntimeError) as exc:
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
            allow_lo = gen_ip.startswith("127.") or self._bind_interface == "lo"
            coord_ip: Optional[str] = None
            if direct_on:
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
            fe_hex = keys.frontend.hex()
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
            feedouts = [[a, fe_hex] for a in res_addrs]
            raw_manifest_tok = manifest.get("tokenizer_dir")
            ppw_tokenizer_dir = (
                None
                if raw_manifest_tok is None
                else _resolve_coordinator_path(
                    raw_manifest_tok,
                    self._fallback_tokenizer_dir,
                    self._fallback_model,
                )
            )
            trust_remote_code = bool(manifest["trust_remote_code"])
            ppw_envs = []
            for i, f_addr in enumerate(feedins):
                spec = {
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
                    write_signed_manifest(
                        self._ppw_ready_file,
                        {
                            "num_ppw": len(ppw_procs),
                            "deployment_id": manifest.get("deployment_id"),
                        },
                        auth_key=self._auth_key,
                        session_nonce=nonce,
                        purpose="manifest:ppw_ready",
                    )
                    self._published_ready_file = True

            fe_att: dict[str, Any] = {
                "mode": "classic",
                "offnode": True,
                "attach_epoch": attach_epoch,
                "request_addr": att["request_addr"],
                "result_addrs": res_addrs,
                "hmac_key": fe_hex,
                "model_world_size": att["model_world_size"],
                "rpc_addr": att["rpc_addr"],
                "rpc_hmac_key": keys.rpc.hex(),
                "prompt_tail_tokens": att.get("prompt_tail_tokens", 0),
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

            dl = manifest["disagg_launch"]
            local_cfg_file = self._coordinator_config_file or dl["disagg_config_file"]
            fe_model = _resolve_coordinator_path(
                manifest.get("model"),
                self._fallback_model,
                self._fallback_tokenizer_dir,
            )
            fe_spec_dict: dict[str, Any] = {
                "disagg_config_file": local_cfg_file,
                "instance_idx": dl["instance_idx"],
                "model": fe_model,
                "tokenizer": ppw_tokenizer_dir,
                "host": "127.0.0.1",
                "port": self._local_port,
                "gpus_per_node": int(manifest["gpus_per_node"]),
            }
            if dl.get("standalone_config_file"):
                fe_spec_dict["standalone_config_file"] = _resolve_standalone_config_path(
                    dl, local_cfg_file
                )
                if dl.get("standalone_serve_options"):
                    fe_spec_dict["standalone_serve_options"] = dl["standalone_serve_options"]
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

            launcher_url = manifest.get("launcher_url")
            shared_clock = SharedClockOffset(ipc_dir)
            clock_fine = True
            clock_best_delay: Optional[float] = None
            clock_retry_budget = 0
            clock_next_refine = 0.0
            if isinstance(launcher_url, str) and launcher_url:
                clock_quality, clock_best_delay = _sync_remote_gen_clock(launcher_url, shared_clock)
                clock_fine = clock_quality == "fine"
                clock_retry_budget = 0 if clock_fine else 10
                clock_next_refine = time.monotonic() + (
                    _OFFLOAD_CLOCK_REFINE_INTERVAL_S
                    if clock_quality == "coarse"
                    else self._remote_probe_interval_s
                )

            logger.info(
                f"Offloaded GEN frontends ready on 127.0.0.1:{self._local_port}: "
                f"{len(fe_procs)} frontends + {len(ppw_procs)} PostprocWorkers"
            )

            # Monitor local child liveness AND remote GEN launcher reachability.
            req_addr = str(att["request_addr"])
            last_probe, probe_failures = time.monotonic(), 0
            reported_exited_fe: set[int] = set()
            while not self._stop_event.wait(0.5):
                gen_fatal = read_offload_gen_error(
                    self._offload_dir,
                    auth_key=self._auth_key,
                    expected_session_nonce=nonce,
                    expected_deployment_id=self._deployment_id,
                )
                if gen_fatal is not None:
                    raise RuntimeError(f"Remote GEN session failed fatally: {gen_fatal}")
                for idx, p in enumerate(ppw_procs):
                    if (rc := p.poll()) is not None:
                        raise RuntimeError(
                            f"Offloaded PostprocWorker {idx} (pid {p.pid}) exited unexpectedly (rc={rc})"
                        )
                if fe_procs:
                    polled_rcs = [(fid, p, p.poll()) for fid, p in enumerate(fe_procs, start=1)]
                    newly_exited = [
                        (fid, p, rc)
                        for fid, p, rc in polled_rcs
                        if rc is not None and fid not in reported_exited_fe
                    ]
                    for fid, _p, _rc in newly_exited:
                        reported_exited_fe.add(fid)
                    remaining_live = sum(1 for _fid, _p, rc in polled_rcs if rc is None)
                    if not self._stop_event.is_set():
                        for fid, p, rc in newly_exited:
                            logger.error(
                                f"Offloaded GEN frontend {fid} (pid {p.pid}) on "
                                f"127.0.0.1:{self._local_port} exited unexpectedly (rc={rc}); "
                                f"{remaining_live} local frontends remaining"
                            )
                    if remaining_live == 0:
                        codes = [rc for _fid, _p, rc in polled_rcs]
                        raise RuntimeError(
                            f"All offloaded GEN frontends on 127.0.0.1:{self._local_port} exited (rcs={codes})"
                        )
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
                        clock_next_refine = time.monotonic() + (
                            _OFFLOAD_CLOCK_REFINE_INTERVAL_S
                            if clock_best_delay is not None
                            else self._remote_probe_interval_s
                        )
                    if probe_tcp_endpoint(req_addr, timeout_s=1.0):
                        probe_failures = 0
                    else:
                        probe_failures += 1
                        if probe_failures >= self._remote_probe_max_failures:
                            raise RuntimeError(
                                f"Remote GEN launcher endpoint {req_addr} unreachable for "
                                f"{probe_failures} consecutive probes"
                            )
        except FrontendStartupCancelled:
            if not self._stop_event.is_set():
                self.startup_error = RuntimeError("Offloaded GEN frontend startup cancelled")
            self._cleanup_resources()
        except Exception as exc:
            self.startup_error = exc
            logger.error(f"Offloaded GEN frontend supervisor error:\n{traceback.format_exc()}")
            self._cleanup_resources()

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
