# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure stdlib Process Manager (supervisor) for decoupled TensorRT-LLM serving.

This module intentionally imports ONLY the Python standard library. It owns:
  - Pre-binding and listening on public HTTP sockets (and optional affinity /
    multi-frontend launcher UDS sockets), including ``--port 0`` + atomic
    ``--report_addr`` publication.
  - Spawning frontends FIRST and waiting for ``http_listening`` before starting
    the EngineController, so even instant engine startup failures expose
    ``503 FAILED`` on HTTP.
  - Spawning and supervising ``K`` decoupled frontend processes (Python or Rust)
    and, in ``local_mpi`` mode, a single dedicated ``EngineController`` process.
  - Passing non-secret bootstrap JSON, frontend config JSON, and read-only
    least-privilege ZMQ credentials via inheritable FDs (never leaking
    ``owner_hmac_key_hex`` to frontends).
  - Running a ``selectors``-based state machine with fail-fast whole-instance
    teardown, full process-group cleanup even after a leader crashes, bounded
    escalation (``drain`` -> ``SIGTERM`` -> ``SIGKILL``), IPC directory cleanup,
    and post-death ``/dev/shm`` sweep for leaked response segments.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import re
import selectors
import shutil
import signal
import socket
import stat
import subprocess  # nosec B404 - supervisor spawns managed engine and frontend processes without shell
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Mapping

try:
    from .protocol import (
        ENGINE_STATE_FAILED,
        ENGINE_STATE_READY,
        ENGINE_STATE_STARTING,
        PROTOCOL_VERSION,
        BootstrapPayload,
        ControlChannel,
        CredentialPayload,
        ListenFdSpec,
        ProtocolError,
        format_host_port,
        msg_drain,
        msg_enable_serving,
        msg_engine_shutdown,
        msg_engine_state,
        write_json_fd,
    )
except ImportError:  # pragma: no cover - direct script execution from _supervisor_main.py
    from protocol import (  # type: ignore[no-redef]
        ENGINE_STATE_FAILED,
        ENGINE_STATE_READY,
        ENGINE_STATE_STARTING,
        PROTOCOL_VERSION,
        BootstrapPayload,
        ControlChannel,
        CredentialPayload,
        ListenFdSpec,
        ProtocolError,
        format_host_port,
        msg_drain,
        msg_enable_serving,
        msg_engine_shutdown,
        msg_engine_state,
        write_json_fd,
    )

logger = logging.getLogger("trtllm.serve.supervised.proc_manager")

_DEFAULT_BACKLOG = 2048
_DEFAULT_DRAIN_TIMEOUT_MS = 30_000
_DEFAULT_FAILED_WINDOW_S = 5.0
_DEFAULT_HTTP_STARTUP_TIMEOUT_S = 30.0
_DEFAULT_RUNTIME_STARTUP_TIMEOUT_S = 1800.0
_DEFAULT_ENGINE_SHUTDOWN_TIMEOUT_MS = 60_000
_DEFAULT_KILL_GRACE_S = 5.0

_SAFE_SHM_TOKEN_RE = re.compile(r"^[0-9a-zA-Z_-]{1,64}$")

# Environment prefixes / keys stripped from supervised children so they never
# inherit MPI ranks, legacy launcher IPC credentials, or pre-existing attach vars.
_STRIPPED_FRONTEND_ENV_PREFIXES = (
    "OMPI_",
    "PMI_",
    "PMIX_",
    "SLURM_",
    "TLLM_SPAWN_PROXY_PROCESS",
)
_STRIPPED_FRONTEND_ENV_KEYS = frozenset(
    (
        "TLLM_ENGINE_ENDPOINT",
        "TLLM_EXECUTOR_ATTACH_INFO",
        "TLLM_EXECUTOR_FRONTEND_ID",
        "TLLM_FRONTEND_READY_FD",
        "TLLM_FRONTEND_AFFINITY_FD",
        "TLLM_SERVE_LAUNCHER_UDS",
        "TLLM_SPAWN_PROXY_PROCESS",
        "TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR",
        "TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY",
        "TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT",
    )
)
_STRIPPED_ENGINE_ENV_PREFIXES = ("TLLM_SPAWN_PROXY_PROCESS",)
_STRIPPED_ENGINE_ENV_KEYS = frozenset(
    (
        "TLLM_ENGINE_ENDPOINT",
        "TLLM_EXECUTOR_ATTACH_INFO",
        "TLLM_EXECUTOR_FRONTEND_ID",
        "TLLM_FRONTEND_READY_FD",
        "TLLM_FRONTEND_AFFINITY_FD",
        "TLLM_SERVE_LAUNCHER_UDS",
        "TLLM_SPAWN_PROXY_PROCESS",
        "TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR",
        "TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY",
        "TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT",
    )
)


@dataclass
class SupervisorSpec:
    """Complete immutable specification passed to ``_supervisor_main.py`` via ``--spec-fd``."""

    instance_id: str
    mode: str  # "local_mpi" | "external_grpc"
    frontend_kind: str  # "python" | "rust"
    frontend_cmd: list[str]
    num_frontends: int
    host: str
    port: int
    report_addr: str | None = None
    affinity_port_stride: int | None = None
    grpc_target: str | None = None
    engine_config: dict[str, Any] | None = None
    frontend_config: dict[str, Any] | None = None
    drain_timeout_ms: int | None = None
    failed_window_s: float = _DEFAULT_FAILED_WINDOW_S
    http_startup_timeout_s: float = _DEFAULT_HTTP_STARTUP_TIMEOUT_S
    runtime_startup_timeout_s: float | None = _DEFAULT_RUNTIME_STARTUP_TIMEOUT_S
    engine_shutdown_timeout_ms: int = _DEFAULT_ENGINE_SHUTDOWN_TIMEOUT_MS
    kill_grace_s: float = _DEFAULT_KILL_GRACE_S

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": PROTOCOL_VERSION,
            "instance_id": self.instance_id,
            "mode": self.mode,
            "frontend_kind": self.frontend_kind,
            "frontend_cmd": list(self.frontend_cmd),
            "num_frontends": self.num_frontends,
            "host": self.host,
            "port": self.port,
            "report_addr": self.report_addr,
            "affinity_port_stride": self.affinity_port_stride,
            "grpc_target": self.grpc_target,
            "engine_config": self.engine_config,
            "frontend_config": self.frontend_config or {},
            "drain_timeout_ms": self.drain_timeout_ms,
            "failed_window_s": self.failed_window_s,
            "http_startup_timeout_s": self.http_startup_timeout_s,
            "runtime_startup_timeout_s": self.runtime_startup_timeout_s,
            "engine_shutdown_timeout_ms": self.engine_shutdown_timeout_ms,
            "kill_grace_s": self.kill_grace_s,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SupervisorSpec:
        ver = data.get("version")
        if ver != PROTOCOL_VERSION or isinstance(ver, bool):
            raise ProtocolError(f"Unsupported SupervisorSpec version: {ver!r}")
        mode = data.get("mode")
        if mode not in ("local_mpi", "external_grpc"):
            raise ProtocolError(f"Unsupported supervisor mode: {mode!r}")
        frontend_kind = data.get("frontend_kind")
        if frontend_kind not in ("python", "rust"):
            raise ProtocolError(f"Unsupported frontend_kind: {frontend_kind!r}")
        num_frontends = data.get("num_frontends")
        if (
            not isinstance(num_frontends, int)
            or isinstance(num_frontends, bool)
            or num_frontends < 1
        ):
            raise ProtocolError(f"Invalid num_frontends: {num_frontends!r}")
        cmd = data.get("frontend_cmd")
        if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
            raise ProtocolError("frontend_cmd must be a non-empty list of strings")
        port = int(data["port"])
        if port < 0 or port > 65535:
            raise ProtocolError(f"Invalid port: {port!r}")
        raw_drain_timeout_ms = data.get("drain_timeout_ms")
        if raw_drain_timeout_ms is None:
            drain_timeout_ms: int | None = None
        else:
            if isinstance(raw_drain_timeout_ms, bool):
                raise ProtocolError(f"Invalid drain_timeout_ms: {raw_drain_timeout_ms!r}")
            drain_timeout_ms = int(raw_drain_timeout_ms)
            if drain_timeout_ms < 0:
                raise ProtocolError(f"Invalid drain_timeout_ms: {raw_drain_timeout_ms!r}")
        return cls(
            instance_id=str(data["instance_id"]),
            mode=mode,
            frontend_kind=frontend_kind,
            frontend_cmd=list(cmd),
            num_frontends=num_frontends,
            host=str(data["host"]),
            port=port,
            report_addr=data.get("report_addr"),
            affinity_port_stride=data.get("affinity_port_stride"),
            grpc_target=data.get("grpc_target"),
            engine_config=data.get("engine_config"),
            frontend_config=dict(data.get("frontend_config") or {}),
            drain_timeout_ms=drain_timeout_ms,
            failed_window_s=float(data.get("failed_window_s", _DEFAULT_FAILED_WINDOW_S)),
            http_startup_timeout_s=float(
                data.get("http_startup_timeout_s", _DEFAULT_HTTP_STARTUP_TIMEOUT_S)
            ),
            runtime_startup_timeout_s=(
                None
                if data.get("runtime_startup_timeout_s") is None
                else float(data["runtime_startup_timeout_s"])
            ),
            engine_shutdown_timeout_ms=int(
                data.get("engine_shutdown_timeout_ms", _DEFAULT_ENGINE_SHUTDOWN_TIMEOUT_MS)
            ),
            kill_grace_s=float(data.get("kill_grace_s", _DEFAULT_KILL_GRACE_S)),
        )


def _bind_listening_socket(
    host: str, port: int, *, backlog: int = _DEFAULT_BACKLOG
) -> socket.socket:
    """Bind and listen on ``(host, port)`` supporting IPv4, IPv6, and ``port=0``."""
    if port < 0 or port > 65535:
        raise ValueError(f"Port out of range [0, 65535]: {port}")
    bind_host = host.strip("[]") if host else "0.0.0.0"  # nosec B104 - an empty host explicitly requests all IPv4 interfaces
    infos = socket.getaddrinfo(bind_host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    infos.sort(key=lambda info: 0 if info[0] == socket.AF_INET else 1)

    last_err: OSError | None = None
    for family, socktype, proto, _canon, sockaddr in infos:
        sock = socket.socket(family, socktype, proto)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(sockaddr)
            sock.listen(backlog)
            sock.setblocking(False)
            return sock
        except OSError as exc:
            last_err = exc
            sock.close()
    assert last_err is not None
    raise last_err


# AF_UNIX sun_path byte limit excluding trailing NUL (108-1 on Linux, 104-1 on BSD/macOS).
_UNIX_SOCKET_PATH_MAX = 107 if sys.platform.startswith("linux") else 103


def _unix_socket_dir_fits(directory: str, filenames: tuple[str, ...]) -> bool:
    """Return True if every socket filename under ``directory`` fits within AF_UNIX limits."""
    return all(
        len(os.fsencode(os.path.join(directory, name))) <= _UNIX_SOCKET_PATH_MAX
        for name in filenames
    )


def _allocate_unix_socket_path(
    base_dir: str,
    filename: str = "launcher.sock",
    *,
    num_frontends: int = 1,
) -> tuple[str, str | None]:
    """Return ``(socket_path, owned_temp_dir)`` within the platform AF_UNIX path limit.

    Checks both ``filename`` and the longest sibling tokenization socket
    (``tokenize-<max_frontend_id>.sock``) that frontends create in ``os.path.dirname(socket_path)``.
    """
    max_fe_id = max(0, int(num_frontends) - 1)
    sibling_name = f"tokenize-{max_fe_id}.sock"
    base_names = (filename, sibling_name)
    if _unix_socket_dir_fits(base_dir, base_names):
        return os.path.join(base_dir, filename), None

    parent_candidates: list[str] = []
    for p in (tempfile.gettempdir(), "/tmp"):  # nosec B108
        if p and p not in parent_candidates:
            parent_candidates.append(p)

    fallback_name = "l.sock"
    fallback_names = (fallback_name, sibling_name)
    last_err: OSError | None = None
    for parent_dir in parent_candidates:
        if not os.path.isdir(parent_dir):
            continue
        short_dir: str | None = None
        try:
            short_dir = tempfile.mkdtemp(prefix="tllm_u_", dir=parent_dir)
            if not _unix_socket_dir_fits(short_dir, fallback_names):
                with contextlib.suppress(OSError):
                    os.rmdir(short_dir)
                continue
            os.chmod(short_dir, 0o700)
            return os.path.join(short_dir, fallback_name), short_dir
        except OSError as exc:
            last_err = exc
            if short_dir is not None:
                with contextlib.suppress(OSError):
                    os.rmdir(short_dir)
            continue

    msg = (
        f"Unable to allocate AF_UNIX socket pathname within {_UNIX_SOCKET_PATH_MAX} bytes "
        f"(base_dir={base_dir!r}, num_frontends={num_frontends})"
    )
    if last_err is not None:
        raise OSError(msg) from last_err
    raise OSError(msg)


def _bind_unix_listening_socket(path: str, *, backlog: int = 256) -> socket.socket:
    if os.path.exists(path):
        with contextlib.suppress(OSError):
            os.unlink(path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(path)
        os.chmod(path, 0o600)
        sock.listen(backlog)
        sock.setblocking(False)
        return sock
    except BaseException:
        sock.close()
        raise


def _write_report_addr_atomic(report_addr: str, host: str, port: int) -> None:
    """Atomically write ``host:port`` (matching legacy ``--report_addr`` semantics)."""
    out_dir = os.path.dirname(os.path.abspath(report_addr))
    os.makedirs(out_dir, exist_ok=True)
    formatted = f"{format_host_port(host, port)}\n"
    fd, tmp_path = tempfile.mkstemp(prefix=".report_addr_", dir=out_dir)
    try:
        os.write(fd, formatted.encode("utf-8"))
        os.close(fd)
        os.replace(tmp_path, report_addr)
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def _sanitize_frontend_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a clean child environment for supervised frontends."""
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if k in _STRIPPED_FRONTEND_ENV_KEYS or k.startswith(_STRIPPED_FRONTEND_ENV_PREFIXES):
            continue
        env[k] = v
    if extra:
        env.update(extra)
    return env


def _sanitize_engine_env() -> dict[str, str]:
    """Return a clean child environment for the supervised EngineController."""
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if k in _STRIPPED_ENGINE_ENV_KEYS or k.startswith(_STRIPPED_ENGINE_ENV_PREFIXES):
            continue
        env[k] = v
    return env


def _pid_has_non_zombie_task(pid_str: str) -> bool:
    """Return True if any thread in ``/proc/<pid>/task`` is non-zombie or unreadable."""
    task_dir = f"/proc/{pid_str}/task"
    try:
        tids = os.listdir(task_dir)
    except (FileNotFoundError, ProcessLookupError):
        return False
    except OSError:
        return True
    for tid in tids:
        if not tid.isdigit():
            continue
        try:
            with open(f"{task_dir}/{tid}/stat", "rb") as f:
                data = f.read()
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError:
            return True
        rparen = data.rfind(b")")
        if rparen == -1:
            return True
        fields = data[rparen + 2 :].split()
        if not fields or fields[0] not in (b"Z", b"X"):
            return True
    # Re-enumerate once to require a quiescent /proc/<pid>/task snapshot and
    # re-check the leader stat. Any added or vanished TID catches worker-thread
    # handoffs and non-leader execve() collapsing /proc/<pid>/task to {<pid>}
    # (even if the new image spawns a worker and its leader calls pthread_exit()
    # before we re-read stat); re-reading /proc/<pid>/stat catches leader state
    # transitions when the TID set itself did not change.
    try:
        tids2 = os.listdir(task_dir)
    except (FileNotFoundError, ProcessLookupError):
        return False
    except OSError:
        return True
    seen_tids = {tid for tid in tids if tid.isdigit()}
    current_tids = {tid for tid in tids2 if tid.isdigit()}
    if current_tids != seen_tids:
        return True
    try:
        with open(f"/proc/{pid_str}/stat", "rb") as f:
            leader_data = f.read()
    except (FileNotFoundError, ProcessLookupError):
        return False
    except OSError:
        return True
    leader_rparen = leader_data.rfind(b")")
    if leader_rparen == -1:
        return True
    leader_fields = leader_data[leader_rparen + 2 :].split()
    return not leader_fields or leader_fields[0] not in (b"Z", b"X")


def _scan_proc_entries_for_pgid(entries: list[str], pgid: int) -> tuple[bool | None, bool]:
    """Scan a snapshot of numeric ``/proc`` entries for members of ``pgid``.

    Returns ``(result, saw_zombie)`` where ``result`` is:
      - ``True`` if a confirmed non-zombie member (or non-zombie thread) is found,
      - ``None`` if an unreadable/unparsable entry could belong to ``pgid``
        (caller must treat the scan as inconclusive),
      - ``False`` if all scanned entries were cleanly checked without finding
        a live member in ``pgid``.
    """
    saw_zombie = False
    for name in entries:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as f:
                data = f.read()
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError:
            try:
                if os.getpgid(int(name)) != pgid:
                    continue
            except ProcessLookupError:
                continue
            except OSError:
                pass
            return None, saw_zombie
        rparen = data.rfind(b")")
        if rparen == -1:
            try:
                if os.getpgid(int(name)) != pgid:
                    continue
            except ProcessLookupError:
                continue
            except OSError:
                pass
            return None, saw_zombie
        fields = data[rparen + 2 :].split()
        if len(fields) < 3:
            try:
                if os.getpgid(int(name)) != pgid:
                    continue
            except ProcessLookupError:
                continue
            except OSError:
                pass
            return None, saw_zombie
        try:
            pgrp = int(fields[2])
        except ValueError:
            return None, saw_zombie
        if pgrp != pgid:
            continue
        state = fields[0]
        if state in (b"Z", b"X"):
            if _pid_has_non_zombie_task(name):
                return True, saw_zombie
            saw_zombie = True
        else:
            return True, saw_zombie
    return False, saw_zombie


def _pgid_has_non_zombie_member(pgid: int) -> bool | None:
    """Return whether Linux ``/proc`` shows a non-zombie process in ``pgid``.

    Returns ``True`` if at least one non-zombie member (or non-zombie thread
    inside a process whose leader thread called ``pthread_exit()``) exists,
    ``False`` if every member found in ``pgid`` is a fully zombie/dead process
    (e.g. an orphaned grandchild awaiting reaping by a non-reaping container
    PID 1), or ``None`` when non-Linux, ``/proc`` is unavailable/inconclusive,
    or no entries for ``pgid`` were observed.
    """
    if not sys.platform.startswith("linux") or not os.path.isdir("/proc"):
        return None
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    result, saw_zombie = _scan_proc_entries_for_pgid(entries, pgid)
    if result is not False:
        return result
    if not saw_zombie:
        return None
    # Re-check any numeric PIDs spawned while scanning (e.g. a member that
    # forked a replacement into ``pgid`` and exited before we read its stat).
    # Require a quiescent ``/proc`` snapshot (no newly spawned PIDs) before
    # concluding the group contains only zombies; otherwise fall back to None.
    seen_entries = {name for name in entries if name.isdigit()}
    for _ in range(2):
        try:
            entries_next = os.listdir("/proc")
        except OSError:
            return None
        new_entries = [name for name in entries_next if name.isdigit() and name not in seen_entries]
        if not new_entries:
            return False
        seen_entries.update(new_entries)
        result_next, _ = _scan_proc_entries_for_pgid(new_entries, pgid)
        if result_next is not False:
            return result_next
    return None


def _pgid_is_alive(pgid: int) -> bool:
    """Return True if at least one non-zombie process in ``pgid`` still exists."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    live = _pgid_has_non_zombie_member(pgid)
    if live is not None:
        return live
    # Re-probe once in case the last member exited during the /proc scan.
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _signal_pgid(pgid: int, sig: int) -> None:
    """Send ``sig`` to process group ``pgid`` regardless of whether leader exited."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        pass


def _sweep_shm_token(token: str) -> int:
    """Best-effort stdlib sweep of regular, same-UID ``/dev/shm`` segments for ``token``.

    Matches the exact PR-1 wire codec prefixes (``trtllm_se_`` and
    ``trtllm_se_out_``) and refuses symlinks, non-regular files, or segments
    owned by another UID.
    """
    if not _SAFE_SHM_TOKEN_RE.match(token):
        return 0
    shm_root = "/dev/shm"  # nosec B108 - POSIX shared-memory directory scoped to UID-verified trtllm_se_ segments
    if not os.path.isdir(shm_root):
        return 0
    prefixes = (f"trtllm_se_{token}_", f"trtllm_se_out_{token}_")
    uid = os.getuid()
    removed = 0
    try:
        entries = os.listdir(shm_root)
    except OSError:
        return 0
    for name in entries:
        if not name.startswith(prefixes):
            continue
        full_path = os.path.join(shm_root, name)
        try:
            st = os.lstat(full_path)
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_uid != uid:
            continue
        try:
            os.unlink(full_path)
            removed += 1
        except OSError:
            pass
    return removed


# Backwards-compatible alias used by internal tests.
_sweep_response_shm_token = _sweep_shm_token


_WORKER_ALIVE = "alive"
_WORKER_DEAD = "dead"
_WORKER_UNKNOWN = "unknown"
_PROC_DEAD_STATES = frozenset(("Z", "X", "x"))
_PROC_LIVE_STATES = frozenset(("R", "S", "D", "T", "t", "W", "K", "P", "I"))
_PROC_KNOWN_STATES = _PROC_DEAD_STATES | _PROC_LIVE_STATES


def _parse_proc_stat_state_and_start(raw: str) -> tuple[str, int] | None:
    """Parse ``(state, start_time)`` from a Linux ``/proc/<pid>/stat`` payload."""
    if not raw.endswith("\n"):
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    rest = raw[rparen + 2 :].split()
    # Field 3 is state (rest[0]), field 22 is starttime (rest[19]). Require at
    # least one following field plus a trailing newline so a truncated read can
    # never produce a bogus start_time that masquerades as PID reuse.
    if len(rest) <= 20 or rest[0] not in _PROC_KNOWN_STATES:
        return None
    try:
        return rest[0], int(rest[19])
    except ValueError:
        return None


def _read_proc_stat_state_and_start(pid: int) -> tuple[str, tuple[str, int] | None]:
    """Return ``("ok", (state, start_time))``, ``("missing", None)``, or ``("unknown", None)``."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fp:
            raw = fp.read()
    except (FileNotFoundError, ProcessLookupError):
        return "missing", None
    except OSError:
        return "unknown", None
    parsed = _parse_proc_stat_state_and_start(raw)
    if parsed is None:
        return "unknown", None
    return "ok", parsed


def _check_verified_worker_state(pid: int, start_time: int) -> str:
    """Return tri-state worker liveness (``alive``, ``dead``, or ``unknown``).

    Only ``FileNotFoundError``/``ProcessLookupError`` on ``/proc/<pid>/stat``,
    a mismatched Linux ``/proc/<pid>/stat`` start time, or a matching
    zombie/dead leader whose ``/proc/<pid>/task`` snapshot is confirmed
    quiescent with no live threads proves the original worker exited. If a
    matching zombie leader still has a live worker thread, returns ``alive`` so
    teardown terminates it and defers SHM unlink. Any unreadable ``/proc``
    entry, missing task directory with a still-matching zombie leader,
    malformed/truncated stat line, or non-quiescent task scan returns
    ``unknown`` so SHM sweep conservatively defers.
    """
    status, parsed = _read_proc_stat_state_and_start(pid)
    if status == "missing":
        return _WORKER_DEAD
    if status != "ok" or parsed is None:
        return _WORKER_UNKNOWN
    state, cur_start = parsed
    if cur_start != start_time:
        return _WORKER_DEAD
    if state not in _PROC_DEAD_STATES:
        return _WORKER_ALIVE

    # Leader is zombie/dead with a matching start_time (e.g. main thread called
    # pthread_exit() while another worker thread is still alive). Inspect
    # /proc/<pid>/task before declaring the worker dead. Missing /proc/<pid>/task
    # alone cannot prove exit (proc_pid_task(5)); fall through to re-verify the
    # leader stat before deciding dead vs unknown.
    task_dir = f"/proc/{pid}/task"
    seen_tids: set[str] = set()
    saw_live_task = False
    saw_inconclusive = False
    try:
        tids = os.listdir(task_dir)
    except OSError:
        saw_inconclusive = True
    else:
        seen_tids = {tid for tid in tids if tid.isdigit()}
        if not seen_tids:
            saw_inconclusive = True
        for tid in sorted(seen_tids):
            try:
                with open(f"{task_dir}/{tid}/stat", encoding="utf-8", errors="replace") as fp:
                    task_raw = fp.read()
            except OSError:
                saw_inconclusive = True
                continue
            task_parsed = _parse_proc_stat_state_and_start(task_raw)
            if task_parsed is None:
                saw_inconclusive = True
                continue
            if task_parsed[0] not in _PROC_DEAD_STATES:
                saw_live_task = True
                break

    # When all observed tasks were zombie/dead, re-enumerate once to require a
    # quiescent /proc/<pid>/task snapshot so a concurrent thread handoff cannot
    # slip past.
    tids_changed = False
    if not saw_live_task and not saw_inconclusive:
        try:
            tids2 = os.listdir(task_dir)
        except OSError:
            saw_inconclusive = True
        else:
            current_tids = {tid for tid in tids2 if tid.isdigit()}
            tids_changed = current_tids != seen_tids

    # Re-verify /proc/<pid>/stat after scanning tasks to rule out PID reuse,
    # distinguish a vanished process from an unavailable /proc/<pid>/task dir,
    # and catch leader state transitions (e.g. non-leader execve()).
    status2, parsed2 = _read_proc_stat_state_and_start(pid)
    if status2 == "missing":
        return _WORKER_DEAD
    if status2 != "ok" or parsed2 is None:
        return _WORKER_UNKNOWN
    state2, cur_start2 = parsed2
    if cur_start2 != start_time:
        return _WORKER_DEAD
    if saw_live_task or state2 not in _PROC_DEAD_STATES:
        return _WORKER_ALIVE
    if saw_inconclusive or tids_changed:
        return _WORKER_UNKNOWN
    return _WORKER_DEAD


def _verified_worker_is_alive(pid: int, start_time: int) -> bool:
    """True only if ``pid`` is affirmatively alive with the exact recorded start time."""
    return _check_verified_worker_state(pid, start_time) == _WORKER_ALIVE


def _signal_verified_worker(
    pid: int,
    start_time: int,
    sig: int,
    pidfds: dict[tuple[int, int], int],
) -> tuple[str, bool]:
    """Signal verified worker ``(pid, start_time)`` via ``pidfd`` to prevent PID-reuse races.

    Opens ``os.pidfd_open(pid, 0)`` *before* inspecting ``/proc/<pid>/stat`` so that
    if ``start_time`` matches, the descriptor is pinned to that exact process instance
    and ``signal.pidfd_send_signal`` cannot hit an unrelated process that later reuses
    ``pid``. Falls back to ``os.kill`` only when the platform/kernel lacks ``pidfd``
    support (``AttributeError`` or ``ENOSYS``).

    Returns ``(state, signaled)`` where ``state`` is one of ``_WORKER_ALIVE``,
    ``_WORKER_DEAD``, or ``_WORKER_UNKNOWN``.
    """
    key = (pid, start_time)
    pidfd_open = getattr(os, "pidfd_open", None)
    pidfd_send = getattr(signal, "pidfd_send_signal", None)

    if pidfd_open is not None and pidfd_send is not None:
        pidfd = pidfds.get(key)
        if pidfd is not None:
            state = _check_verified_worker_state(pid, start_time)
            if state == _WORKER_DEAD:
                pidfds.pop(key, None)
                with contextlib.suppress(OSError):
                    os.close(pidfd)
                return _WORKER_DEAD, False
            try:
                pidfd_send(pidfd, sig)
                return state, True
            except ProcessLookupError:
                pidfds.pop(key, None)
                with contextlib.suppress(OSError):
                    os.close(pidfd)
                return _WORKER_DEAD, False
            except OSError as exc:
                if exc.errno == errno.ENOSYS:
                    pidfds.pop(key, None)
                    with contextlib.suppress(OSError):
                        os.close(pidfd)
                else:
                    return state, False
        else:
            try:
                pidfd = pidfd_open(pid, 0)
            except ProcessLookupError:
                return _WORKER_DEAD, False
            except OSError as exc:
                if exc.errno != errno.ENOSYS:
                    return _check_verified_worker_state(pid, start_time), False
                pidfd = None

            if pidfd is not None:
                state = _check_verified_worker_state(pid, start_time)
                if state != _WORKER_ALIVE:
                    with contextlib.suppress(OSError):
                        os.close(pidfd)
                    return state, False
                pidfds[key] = pidfd
                try:
                    pidfd_send(pidfd, sig)
                    return _WORKER_ALIVE, True
                except ProcessLookupError:
                    pidfds.pop(key, None)
                    with contextlib.suppress(OSError):
                        os.close(pidfd)
                    return _WORKER_DEAD, False
                except OSError as exc:
                    if exc.errno == errno.ENOSYS:
                        pidfds.pop(key, None)
                        with contextlib.suppress(OSError):
                            os.close(pidfd)
                    else:
                        return _WORKER_ALIVE, False

    # Non-Linux or kernel < 5.3 fallback without pidfd support.
    state = _check_verified_worker_state(pid, start_time)
    if state == _WORKER_ALIVE:
        try:
            os.kill(pid, sig)
            return _WORKER_ALIVE, True
        except ProcessLookupError:
            return _WORKER_DEAD, False
        except OSError:
            return _WORKER_ALIVE, False
    return state, False


def _dead_marker_confirms_leader_dead(path: str | None) -> bool:
    """Return True if PR-1's epoch-scoped dead marker proves rank-0 exited."""
    if not path:
        return False
    try:
        with open(path, "rb") as fp:
            data = fp.read(64)
    except OSError:
        return False
    return data.startswith(b"leader_dead:")


@dataclass
class _FrontendSlot:
    lane_id: int
    proc: subprocess.Popen[Any]
    pgid: int
    channel: ControlChannel
    http_listening: bool = False
    runtime_ready: bool = False
    exited: bool = False
    returncode: int | None = None
    drain_sent: bool = False
    escalated_kill: bool = False


@dataclass
class _EngineSlot:
    proc: subprocess.Popen[Any]
    pgid: int
    channel: ControlChannel
    ready: bool = False
    exited: bool = False
    returncode: int | None = None
    shutdown_sent: bool = False
    escalated_kill: bool = False


class ProcManager:
    """Stdlib-only process manager implementing the V1 supervised lifecycle."""

    def __init__(self, spec: SupervisorSpec) -> None:
        self.spec = spec
        self._selector = selectors.DefaultSelector()
        self._public_socket: socket.socket | None = None
        self._affinity_sockets: list[socket.socket] = []
        self._launcher_uds_socket: socket.socket | None = None
        self._launcher_uds_path: str | None = None
        self._launcher_uds_dir: str | None = None
        self._prom_multiproc_dir: str | None = None
        self._bound_port: int = spec.port
        self._frontends: list[_FrontendSlot] = []
        self._engine: _EngineSlot | None = None
        self._phase: str = "STARTING"  # STARTING | SERVING | FAILED | DRAINING | STOPPED
        self._engine_state: str = (
            ENGINE_STATE_READY if spec.mode == "external_grpc" else ENGINE_STATE_STARTING
        )
        self._failure_info: dict[str, str] | None = None
        self._exit_code: int = 0
        self._teardown_error: bool = False
        self._serving_enabled: bool = False
        self._stop_requested: bool = False
        self._stop_signal_count: int = 0
        self._received_signal: int | None = None
        self._response_shm_token: str | None = None
        self._engine_worker_identities: list[tuple[int, int]] = []
        self._engine_worker_identities_complete: bool = False
        self._dead_marker_path: str | None = (
            str(spec.engine_config["dead_marker_path"])
            if spec.engine_config and isinstance(spec.engine_config.get("dead_marker_path"), str)
            else None
        )
        self._request_shm_token: str | None = (
            str(spec.engine_config["request_shm_token"])
            if spec.engine_config
            and isinstance(spec.engine_config.get("request_shm_token"), str)
            and _SAFE_SHM_TOKEN_RE.match(spec.engine_config["request_shm_token"])
            else None
        )
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        self._ipc_dir: str | None = (
            str(spec.engine_config["ipc_dir"])
            if spec.engine_config and spec.engine_config.get("ipc_dir")
            else None
        )
        self._extra_temp_dir: str | None = None

    @property
    def bound_port(self) -> int:
        return self._bound_port

    @property
    def phase(self) -> str:
        return self._phase

    def request_stop(self) -> None:
        """Thread-safe / signal-safe hook to initiate graceful shutdown."""
        self._stop_requested = True
        self._signal_wakeup(b"S")

    def _signal_wakeup(self, byte: bytes = b"W") -> None:
        w = self._wake_w
        if w is not None:
            try:
                os.write(w, byte)
            except OSError:
                pass

    def _setup_wakeup_pipe(self) -> None:
        r_fd, w_fd = os.pipe()
        os.set_blocking(r_fd, False)
        os.set_blocking(w_fd, False)
        os.set_inheritable(r_fd, False)
        os.set_inheritable(w_fd, False)
        self._wake_r = r_fd
        self._wake_w = w_fd
        self._selector.register(r_fd, selectors.EVENT_READ, data=("wakeup", None))

    def _drain_wakeup_pipe(self) -> None:
        if self._wake_r is None:
            return
        while True:
            try:
                data = os.read(self._wake_r, 1024)
                if not data:
                    break
            except (BlockingIOError, OSError):
                break

    @contextlib.contextmanager
    def _signal_handlers(self):
        if threading.current_thread() is not threading.main_thread():
            yield
            return

        prev_int = signal.getsignal(signal.SIGINT)
        prev_term = signal.getsignal(signal.SIGTERM)
        prev_chld = signal.getsignal(signal.SIGCHLD)

        def _on_stop(signum: int, _frame: Any) -> None:
            if self._received_signal is None:
                self._received_signal = signum
            self._stop_signal_count += 1
            self._stop_requested = True
            self._signal_wakeup(b"T")

        def _on_chld(_signum: int, _frame: Any) -> None:
            self._signal_wakeup(b"C")

        signal.signal(signal.SIGINT, _on_stop)
        signal.signal(signal.SIGTERM, _on_stop)
        signal.signal(signal.SIGCHLD, _on_chld)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGCHLD, prev_chld)

    def _bind_sockets(self) -> None:
        self._public_socket = _bind_listening_socket(self.spec.host, self.spec.port)
        self._bound_port = int(self._public_socket.getsockname()[1])
        if self.spec.report_addr:
            _write_report_addr_atomic(self.spec.report_addr, self.spec.host, self._bound_port)
        stride = self.spec.affinity_port_stride
        if self.spec.num_frontends > 1 and stride is not None and stride > 0:
            for lane in range(self.spec.num_frontends):
                aff_port = self._bound_port + stride * (lane + 1)
                self._affinity_sockets.append(_bind_listening_socket(self.spec.host, aff_port))

        # Multi-frontend Python mode: bind lane-0 launcher UDS and create shared
        # Prometheus multiprocess directory inside our private runtime dir.
        if self.spec.frontend_kind == "python" and self.spec.num_frontends > 1:
            base_dir = self._ipc_dir
            if not base_dir:
                self._extra_temp_dir = tempfile.mkdtemp(prefix="tllm_sup_mf_")
                os.chmod(self._extra_temp_dir, 0o700)
                base_dir = self._extra_temp_dir
            self._prom_multiproc_dir = os.path.join(base_dir, "prom")
            os.makedirs(self._prom_multiproc_dir, mode=0o700, exist_ok=True)
            self._launcher_uds_path, self._launcher_uds_dir = _allocate_unix_socket_path(
                base_dir, "launcher.sock", num_frontends=self.spec.num_frontends
            )
            self._launcher_uds_socket = _bind_unix_listening_socket(self._launcher_uds_path)

    def _spawn_engine(self) -> None:
        assert self.spec.engine_config is not None
        engine_cfg = dict(self.spec.engine_config)
        engine_cmd = list(engine_cfg.pop("engine_cmd"))
        engine_cfg.setdefault("shutdown_timeout_s", self.spec.engine_shutdown_timeout_ms / 1000.0)
        if self.spec.runtime_startup_timeout_s is not None:
            engine_cfg.setdefault("startup_timeout_s", self.spec.runtime_startup_timeout_s)

        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        spec_fd = write_json_fd(engine_cfg, label="tllm-eng-spec", readonly=True)
        child_ctrl_fd = child_sock.fileno()
        try:
            os.set_inheritable(spec_fd, True)
            os.set_inheritable(child_ctrl_fd, True)
            argv = [
                *engine_cmd,
                "--engine-spec-fd",
                str(spec_fd),
                "--control-fd",
                str(child_ctrl_fd),
            ]
            proc = subprocess.Popen(
                argv,
                pass_fds=(spec_fd, child_ctrl_fd),
                process_group=0,
                env=_sanitize_engine_env(),
            )
        except BaseException:
            parent_sock.close()
            raise
        finally:
            child_sock.close()
            os.close(spec_fd)

        channel = ControlChannel(parent_sock)
        self._engine = _EngineSlot(proc=proc, pgid=proc.pid, channel=channel)
        self._selector.register(
            channel.fileno(), selectors.EVENT_READ, data=("engine", self._engine)
        )

    def _spawn_frontends(self) -> None:
        assert self._public_socket is not None
        base_cfg = dict(self.spec.frontend_config or {})
        base_cfg["bound_port"] = self._bound_port
        if self.spec.frontend_kind == "python" and self.spec.num_frontends > 1:
            py_compat = dict(base_cfg.get("python_compat") or {})
            py_compat["multi_frontend_launcher_uds"] = self._launcher_uds_path
            py_compat["multi_frontend_num_frontends"] = self.spec.num_frontends
            base_cfg["python_compat"] = py_compat

        extra_env: dict[str, str] = {}
        if self._prom_multiproc_dir:
            extra_env["PROMETHEUS_MULTIPROC_DIR"] = self._prom_multiproc_dir
        if self.spec.num_frontends > 1:
            # Per-process in-memory Responses API store cannot be shared across
            # SO_REUSEPORT siblings; disable group-wide matching legacy serve.py.
            extra_env["TRTLLM_RESPONSES_API_DISABLE_STORE"] = "1"
        if self.spec.mode == "external_grpc" and self.spec.grpc_target:
            extra_env["TLLM_ENGINE_ENDPOINT"] = self.spec.grpc_target
        child_env = _sanitize_frontend_env(extra_env)

        for lane_id in range(self.spec.num_frontends):
            parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            pass_fds: list[int] = []
            owned_fds: list[int] = []
            try:
                child_ctrl_fd = child_sock.fileno()
                os.set_inheritable(child_ctrl_fd, True)
                pass_fds.append(child_ctrl_fd)

                pub_fd = os.dup(self._public_socket.fileno())
                os.set_inheritable(pub_fd, True)
                owned_fds.append(pub_fd)
                pass_fds.append(pub_fd)
                listen_fds: list[ListenFdSpec] = [ListenFdSpec(kind="public", fd=pub_fd)]

                if lane_id < len(self._affinity_sockets):
                    aff_fd = os.dup(self._affinity_sockets[lane_id].fileno())
                    os.set_inheritable(aff_fd, True)
                    owned_fds.append(aff_fd)
                    pass_fds.append(aff_fd)
                    listen_fds.append(ListenFdSpec(kind="affinity", fd=aff_fd))

                if lane_id == 0 and self._launcher_uds_socket is not None:
                    uds_fd = os.dup(self._launcher_uds_socket.fileno())
                    os.set_inheritable(uds_fd, True)
                    owned_fds.append(uds_fd)
                    pass_fds.append(uds_fd)
                    listen_fds.append(ListenFdSpec(kind="launcher_uds", fd=uds_fd))

                cfg_fd = write_json_fd(base_cfg, label=f"tllm-fe-cfg-{lane_id}", readonly=True)
                os.set_inheritable(cfg_fd, True)
                owned_fds.append(cfg_fd)
                pass_fds.append(cfg_fd)

                cred_fd: int | None = None
                engine_epoch: str | None = None
                session_id: str | None = None
                if self.spec.mode == "local_mpi":
                    assert self.spec.engine_config is not None
                    eng = self.spec.engine_config
                    # LEAST PRIVILEGE: NEVER pass owner_hmac_key_hex to any frontend!
                    cred = CredentialPayload(
                        hmac_key_hex=str(eng["hmac_key_hex"]),
                        rpc_hmac_key_hex=str(eng["rpc_hmac_key_hex"]),
                    )
                    cred_fd = write_json_fd(
                        cred.to_dict(), label=f"tllm-fe-cred-{lane_id}", readonly=True
                    )
                    os.set_inheritable(cred_fd, True)
                    owned_fds.append(cred_fd)
                    pass_fds.append(cred_fd)
                    engine_epoch = str(eng["engine_epoch"])
                    session_id = str(eng["session_ids"][lane_id])
                    endpoints: dict[str, Any] = {
                        "transport": "zmq",
                        "request": str(eng["request_addr"]),
                        "result": str(eng["result_addrs"][lane_id]),
                        "control": str(eng["control_addr"]),
                    }
                    if eng.get("dead_marker_path"):
                        endpoints["dead_marker_path"] = str(eng["dead_marker_path"])
                    endpoints["bounded_send_timeout_ms"] = int(
                        eng.get("bounded_send_timeout_ms", 5000)
                    )
                    endpoints["sndhwm"] = int(eng.get("sndhwm", 1024))
                    endpoints["rcvhwm"] = int(eng.get("rcvhwm", 1024))
                else:
                    assert self.spec.grpc_target is not None
                    endpoints = {
                        "transport": "grpc",
                        "target": self.spec.grpc_target,
                    }

                bootstrap = BootstrapPayload(
                    version=PROTOCOL_VERSION,
                    instance_id=self.spec.instance_id,
                    engine_epoch=engine_epoch,
                    session_id=session_id,
                    lane_id=lane_id,
                    listen_fds=tuple(listen_fds),
                    engine_endpoints=endpoints,
                    credential_fd=cred_fd,
                    frontend_config_fd=cfg_fd,
                )
                boot_fd = write_json_fd(
                    bootstrap.to_dict(), label=f"tllm-fe-boot-{lane_id}", readonly=True
                )
                os.set_inheritable(boot_fd, True)
                owned_fds.append(boot_fd)
                pass_fds.append(boot_fd)

                argv = [
                    *self.spec.frontend_cmd,
                    "--bootstrap-fd",
                    str(boot_fd),
                    "--control-fd",
                    str(child_ctrl_fd),
                ]
                proc = subprocess.Popen(
                    argv,
                    pass_fds=tuple(pass_fds),
                    process_group=0,
                    env=child_env,
                )
            except BaseException:
                parent_sock.close()
                raise
            finally:
                child_sock.close()
                for fd in owned_fds:
                    with contextlib.suppress(OSError):
                        os.close(fd)

            channel = ControlChannel(parent_sock)
            slot = _FrontendSlot(lane_id=lane_id, proc=proc, pgid=proc.pid, channel=channel)
            self._frontends.append(slot)
            self._selector.register(channel.fileno(), selectors.EVENT_READ, data=("frontend", slot))

        # Parent releases listening sockets once all frontends inherited them so
        # the port closes immediately when frontends exit during drain/teardown.
        self._close_listening_sockets()

    def _close_listening_sockets(self) -> None:
        if self._public_socket is not None:
            with contextlib.suppress(OSError):
                self._public_socket.close()
            self._public_socket = None
        for sock in self._affinity_sockets:
            with contextlib.suppress(OSError):
                sock.close()
        self._affinity_sockets.clear()
        if self._launcher_uds_socket is not None:
            with contextlib.suppress(OSError):
                self._launcher_uds_socket.close()
            self._launcher_uds_socket = None

    def _broadcast_engine_state(
        self, state: str, *, error: Mapping[str, Any] | None = None
    ) -> bool:
        self._engine_state = state
        frame = msg_engine_state(state, error=error)
        all_ok = True
        for fe in self._frontends:
            if not fe.exited and not fe.channel.closed:
                if not fe.channel.send_raw(frame):
                    all_ok = False
                    self._unregister_channel(fe.channel)
        return all_ok

    def _maybe_enable_serving(self) -> None:
        if self._serving_enabled or self._phase != "STARTING":
            return
        if self._engine_state != ENGINE_STATE_READY:
            return
        if not self._frontends:
            return
        if all(fe.http_listening and fe.runtime_ready and not fe.exited for fe in self._frontends):
            frame = msg_enable_serving()
            for fe in self._frontends:
                if not fe.channel.send_raw(frame):
                    self._unregister_channel(fe.channel)
                    self._trigger_failure(
                        stage="startup",
                        code="FRONTEND_CONTROL_WRITE_FAILED",
                        message=f"Failed to deliver enable_serving to frontend lane {fe.lane_id}",
                    )
                    return
            self._serving_enabled = True
            self._phase = "SERVING"
            logger.info(
                "Supervised serving ready (instance_id=%s, mode=%s, frontends=%d, port=%d)",
                self.spec.instance_id,
                self.spec.mode,
                len(self._frontends),
                self._bound_port,
            )

    def _trigger_failure(self, *, stage: str, code: str, message: str) -> None:
        if self._phase in ("FAILED", "DRAINING", "STOPPED"):
            return
        self._phase = "FAILED"
        self._exit_code = 1
        self._failure_info = {"stage": stage, "code": code, "message": message}
        logger.error("Supervised failure (%s/%s): %s", stage, code, message)

    def _poll_children(self, *, close_channels: bool = True) -> None:
        # Snapshot _stop_requested once after each proc.poll() and trigger failure
        # BEFORE closing the channel so an exit either records FAILED or leaves the
        # channel readable for _shutdown_all (never dropping both).
        if self._engine is not None and not self._engine.exited:
            rc = self._engine.proc.poll()
            if rc is not None:
                self._engine.exited = True
                self._engine.returncode = rc
                stop_requested = self._stop_requested
                if self._phase in ("STARTING", "SERVING") and not stop_requested:
                    stage = "startup" if self._phase == "STARTING" else "runtime"
                    self._trigger_failure(
                        stage=stage,
                        code="ENGINE_EXITED",
                        message=f"EngineController exited unexpectedly with code {rc}",
                    )
                if close_channels and not stop_requested and self._phase != "DRAINING":
                    # Drain any late engine_ready metadata (worker identities, SHM token)
                    # before closing the channel so teardown cleanup never loses them.
                    self._drain_engine_channel_during_shutdown(self._engine, allow_eof=True)
                    self._unregister_channel(self._engine.channel)

        for fe in self._frontends:
            if not fe.exited:
                rc = fe.proc.poll()
                if rc is not None:
                    fe.exited = True
                    fe.returncode = rc
                    stop_requested = self._stop_requested
                    if self._phase in ("STARTING", "SERVING") and not stop_requested:
                        stage = "startup" if self._phase == "STARTING" else "runtime"
                        self._trigger_failure(
                            stage=stage,
                            code="FRONTEND_EXITED",
                            message=(
                                f"Frontend lane {fe.lane_id} exited unexpectedly with code {rc}"
                            ),
                        )
                    if close_channels and not stop_requested and self._phase != "DRAINING":
                        self._unregister_channel(fe.channel)

    def _unregister_channel(self, channel: ControlChannel) -> None:
        if not channel.closed:
            with contextlib.suppress(KeyError, ValueError):
                self._selector.unregister(channel.fileno())
            channel.close()

    def _record_engine_ready_metadata(self, eng: _EngineSlot, msg: dict[str, Any]) -> bool:
        expected_epoch = (
            str(self.spec.engine_config["engine_epoch"]) if self.spec.engine_config else None
        )
        got_epoch = msg.get("engine_epoch")
        if expected_epoch is not None and got_epoch != expected_epoch:
            return False
        raw_token = msg.get("response_shm_token")
        if isinstance(raw_token, str) and _SAFE_SHM_TOKEN_RE.match(raw_token):
            self._response_shm_token = raw_token
        raw_wids = msg.get("worker_identities")
        expected_wcount = msg.get("expected_worker_count")
        if isinstance(raw_wids, list):
            parsed_wids: list[tuple[int, int]] = []
            for item in raw_wids:
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("pid"), int)
                    and isinstance(item.get("start_time"), int)
                    and item["pid"] > 0
                ):
                    parsed_wids.append((item["pid"], item["start_time"]))
            self._engine_worker_identities = parsed_wids
            self._engine_worker_identities_complete = (
                isinstance(expected_wcount, int)
                and expected_wcount > 0
                and len(parsed_wids) == len(raw_wids) == expected_wcount
            )
        eng.ready = True
        return True

    def _handle_engine_channel(self, eng: _EngineSlot) -> None:
        try:
            msgs = eng.channel.read_messages()
        except ProtocolError as exc:
            self._unregister_channel(eng.channel)
            self._trigger_failure(
                stage="startup" if self._phase == "STARTING" else "runtime",
                code="ENGINE_PROTOCOL_ERROR",
                message=str(exc),
            )
            return

        for msg in msgs:
            mtype = msg.get("type")
            if mtype == "engine_ready":
                if not self._record_engine_ready_metadata(eng, msg):
                    expected_epoch = (
                        str(self.spec.engine_config["engine_epoch"])
                        if self.spec.engine_config
                        else None
                    )
                    self._trigger_failure(
                        stage="startup",
                        code="ENGINE_EPOCH_MISMATCH",
                        message=(
                            f"EngineController epoch mismatch: expected {expected_epoch!r}, "
                            f"got {msg.get('engine_epoch')!r}"
                        ),
                    )
                    return
                if not self._broadcast_engine_state(ENGINE_STATE_READY):
                    self._trigger_failure(
                        stage="startup",
                        code="FRONTEND_CONTROL_WRITE_FAILED",
                        message="Failed to broadcast engine_state READY to frontends",
                    )
                    return
                self._maybe_enable_serving()
            elif mtype == "engine_fatal":
                stage = str(msg.get("stage", "runtime"))
                code = str(msg.get("code", "ENGINE_FATAL"))
                message = str(msg.get("message", "EngineController reported fatal error"))
                self._trigger_failure(stage=stage, code=code, message=message)
                return
            else:
                self._trigger_failure(
                    stage="runtime",
                    code="ENGINE_UNKNOWN_MESSAGE",
                    message=f"Unexpected message from EngineController: {mtype!r}",
                )
                return

        if eng.channel.eof:
            stop_requested = self._stop_requested
            if self._phase in ("STARTING", "SERVING") and not stop_requested:
                stage = "startup" if self._phase == "STARTING" else "runtime"
                self._trigger_failure(
                    stage=stage,
                    code="ENGINE_CONTROL_EOF",
                    message="EngineController closed control channel unexpectedly",
                )
            self._unregister_channel(eng.channel)

    def _handle_frontend_channel(self, fe: _FrontendSlot) -> None:
        try:
            msgs = fe.channel.read_messages()
        except ProtocolError as exc:
            self._unregister_channel(fe.channel)
            self._trigger_failure(
                stage="startup" if self._phase == "STARTING" else "runtime",
                code="FRONTEND_PROTOCOL_ERROR",
                message=f"Frontend lane {fe.lane_id} protocol error: {exc}",
            )
            return

        for msg in msgs:
            mtype = msg.get("type")
            if mtype == "http_listening":
                fe.http_listening = True
                if not fe.channel.send_raw(msg_engine_state(self._engine_state)):
                    self._unregister_channel(fe.channel)
                    self._trigger_failure(
                        stage="startup",
                        code="FRONTEND_CONTROL_WRITE_FAILED",
                        message=f"Failed to send engine_state to frontend lane {fe.lane_id}",
                    )
                    return
                self._maybe_enable_serving()
            elif mtype == "runtime_ready":
                if not fe.http_listening:
                    self._trigger_failure(
                        stage="startup",
                        code="FRONTEND_PROTOCOL_ORDER",
                        message=(
                            f"Frontend lane {fe.lane_id} sent runtime_ready before http_listening"
                        ),
                    )
                    return
                fe.runtime_ready = True
                self._maybe_enable_serving()
            elif mtype == "fatal_error":
                stage = str(msg.get("stage", "runtime"))
                code = str(msg.get("code", "FRONTEND_FATAL"))
                message = str(
                    msg.get("message", f"Frontend lane {fe.lane_id} reported fatal error")
                )
                self._trigger_failure(stage=stage, code=code, message=message)
                return
            else:
                self._trigger_failure(
                    stage="runtime",
                    code="FRONTEND_UNKNOWN_MESSAGE",
                    message=f"Unexpected message from frontend lane {fe.lane_id}: {mtype!r}",
                )
                return

        if fe.channel.eof:
            stop_requested = self._stop_requested
            if self._phase in ("STARTING", "SERVING") and not stop_requested:
                stage = "startup" if self._phase == "STARTING" else "runtime"
                self._trigger_failure(
                    stage=stage,
                    code="FRONTEND_CONTROL_EOF",
                    message=f"Frontend lane {fe.lane_id} closed control channel unexpectedly",
                )
            self._unregister_channel(fe.channel)

    def _step_events(self, timeout_s: float) -> None:
        buffered_targets: list[tuple[str, Any]] = []
        if self._engine is not None and not self._engine.channel.closed:
            if self._engine.channel.has_buffered_message:
                buffered_targets.append(("engine", self._engine))
        for fe in self._frontends:
            if not fe.channel.closed and fe.channel.has_buffered_message:
                buffered_targets.append(("frontend", fe))

        select_timeout = 0.0 if buffered_targets else max(0.0, timeout_s)
        try:
            events = self._selector.select(timeout=select_timeout)
        except InterruptedError:
            events = []
        handled: set[int] = set()
        for key, _mask in events:
            kind, target = key.data
            if kind == "wakeup":
                self._drain_wakeup_pipe()
            elif kind == "engine":
                handled.add(id(target))
                self._handle_engine_channel(target)
            elif kind == "frontend":
                handled.add(id(target))
                self._handle_frontend_channel(target)
        for kind, target in buffered_targets:
            if id(target) in handled or target.channel.closed:
                continue
            if kind == "engine":
                self._handle_engine_channel(target)
            else:
                self._handle_frontend_channel(target)
        self._poll_children()

    def _wait_pgids_exit(self, pgids: list[int], deadline: float) -> list[int]:
        """Poll children & process groups until all PGIDs vanish or ``deadline``."""
        while time.monotonic() < deadline:
            self._poll_children(close_channels=False)
            alive = [pgid for pgid in pgids if _pgid_is_alive(pgid)]
            if not alive:
                return []
            time.sleep(0.05)
        self._poll_children(close_channels=False)
        return [pgid for pgid in pgids if _pgid_is_alive(pgid)]

    def _drain_frontend_channel_during_shutdown(
        self, fe: _FrontendSlot, now: float, fe_eof_deadlines: dict[int, float]
    ) -> bool:
        """Read pending frontend control messages during teardown; return True to bound drain."""
        if fe.channel.closed:
            return False
        bound_all = False
        try:
            msgs = fe.channel.read_messages()
        except ProtocolError as exc:
            logger.error(
                "Frontend lane %d control channel protocol error during drain: %s",
                fe.lane_id,
                exc,
            )
            self._unregister_channel(fe.channel)
            self._teardown_error = True
            return True
        for msg in msgs:
            if msg.get("type") == "fatal_error":
                logger.error(
                    "Frontend lane %d reported fatal_error during drain: %s",
                    fe.lane_id,
                    msg.get("message", ""),
                )
                self._teardown_error = True
                bound_all = True
        if fe.channel.eof:
            self._unregister_channel(fe.channel)
            if not fe.exited:
                fe_eof_deadlines.setdefault(fe.lane_id, now + 2.0)
        return bound_all

    def _drain_engine_channel_during_shutdown(self, eng: _EngineSlot, *, allow_eof: bool) -> bool:
        """Read pending EngineController messages during teardown; return True to bound drain."""
        if eng.channel.closed:
            return False
        bound_all = False
        try:
            eng_msgs = eng.channel.read_messages()
        except ProtocolError as exc:
            logger.error(
                "EngineController control channel protocol error during drain: %s",
                exc,
            )
            self._unregister_channel(eng.channel)
            self._teardown_error = True
            return True
        for emsg in eng_msgs:
            emtype = emsg.get("type")
            if emtype == "engine_ready":
                # Preserve worker identities and response SHM token for teardown
                # cleanup without broadcasting READY during drain/shutdown.
                if not self._record_engine_ready_metadata(eng, emsg):
                    logger.error(
                        "EngineController epoch mismatch during drain: got %r",
                        emsg.get("engine_epoch"),
                    )
                    self._teardown_error = True
                    bound_all = True
            elif emtype == "engine_fatal":
                logger.error(
                    "EngineController reported engine_fatal during drain: %s",
                    emsg.get("message", ""),
                )
                self._teardown_error = True
                bound_all = True
        if eng.channel.eof:
            self._unregister_channel(eng.channel)
            if not allow_eof:
                logger.error("EngineController closed control channel unexpectedly during drain")
                self._teardown_error = True
                bound_all = True
        return bound_all

    def _shutdown_all(self, *, drain_timeout_ms: int | None) -> None:
        """Ordered teardown: drain frontends + full PGID cleanup -> stop EngineController."""
        prior_failure = self._phase == "FAILED" or self._exit_code != 0
        self._phase = "DRAINING"

        # 1. Drain all frontends first so no new traffic hits the engine.
        drain_frame = msg_drain(drain_timeout_ms)
        drain_send_failed = False
        for fe in self._frontends:
            if not fe.exited and not fe.drain_sent:
                fe.drain_sent = True
                if fe.channel.closed:
                    drain_send_failed = True
                elif not fe.channel.send_raw(drain_frame, close_on_error=False):
                    drain_send_failed = True

        if drain_timeout_ms is None:
            # Bound wait if a prior failure occurred or any live frontend could not
            # receive the drain command.
            if drain_send_failed:
                self._teardown_error = True
                drain_deadline: float | None = time.monotonic() + 2.0
            elif prior_failure:
                drain_deadline = time.monotonic() + 2.0
            else:
                drain_deadline = None
        else:
            drain_deadline = time.monotonic() + (drain_timeout_ms / 1000.0) + 1.0
        # Track per-lane post-EOF grace deadlines so one lane finishing early and
        # closing its control channel never truncates sibling lanes' unlimited drain.
        fe_eof_deadlines: dict[int, float] = {}
        fe_eof_termed: set[int] = set()
        while drain_deadline is None or time.monotonic() < drain_deadline:
            now = time.monotonic()
            bound_all_drain = False
            # Poll child exits WITHOUT closing channels yet, then drain any final
            # unread frames (e.g. fatal_error or late engine_ready) before closing.
            self._poll_children(close_channels=False)
            for fe in self._frontends:
                if self._drain_frontend_channel_during_shutdown(fe, now, fe_eof_deadlines):
                    bound_all_drain = True
                if fe.exited:
                    self._unregister_channel(fe.channel)
                    fe_eof_deadlines.pop(fe.lane_id, None)
                    if fe.returncode is not None and fe.returncode != 0:
                        self._teardown_error = True
                        bound_all_drain = True

            has_live_frontends = any(not fe.exited for fe in self._frontends)
            if self._engine is not None:
                eng = self._engine
                if eng.channel.closed and not eng.exited and has_live_frontends:
                    # Engine control channel was already lost before drain started.
                    self._teardown_error = True
                    bound_all_drain = True
                if self._drain_engine_channel_during_shutdown(
                    eng, allow_eof=not has_live_frontends
                ):
                    bound_all_drain = True
                if eng.exited:
                    self._unregister_channel(eng.channel)
                    if has_live_frontends:
                        logger.error(
                            "EngineController exited unexpectedly with code %s while frontends were draining",
                            eng.returncode,
                        )
                        self._teardown_error = True
                        bound_all_drain = True

            if not has_live_frontends:
                break
            if self._stop_signal_count >= 2:
                break

            for fe in self._frontends:
                if fe.exited:
                    continue
                eof_dl = fe_eof_deadlines.get(fe.lane_id)
                if eof_dl is not None and now >= eof_dl:
                    self._teardown_error = True
                    if fe.lane_id not in fe_eof_termed:
                        fe_eof_termed.add(fe.lane_id)
                        if _pgid_is_alive(fe.pgid):
                            _signal_pgid(fe.pgid, signal.SIGTERM)
                    elif now >= eof_dl + self.spec.kill_grace_s:
                        if _pgid_is_alive(fe.pgid):
                            fe.escalated_kill = True
                            _signal_pgid(fe.pgid, signal.SIGKILL)

            if bound_all_drain and drain_deadline is None:
                drain_deadline = now + 2.0
            # If every still-running frontend has already exceeded its post-EOF deadline,
            # exit the drain loop so standard SIGTERM -> SIGKILL escalation finishes them.
            live_frontends = [fe for fe in self._frontends if not fe.exited]
            if live_frontends and all(
                fe.lane_id in fe_eof_deadlines and now >= fe_eof_deadlines[fe.lane_id]
                for fe in live_frontends
            ):
                break
            time.sleep(0.05)

        # Escalate to SIGTERM -> SIGKILL across every frontend process group
        # (including surviving grandchildren even when the leader already exited).
        fe_pgids = [fe.pgid for fe in self._frontends]
        still_alive = [pgid for pgid in fe_pgids if _pgid_is_alive(pgid)]
        if still_alive:
            for fe in self._frontends:
                if _pgid_is_alive(fe.pgid):
                    _signal_pgid(fe.pgid, signal.SIGTERM)
            still_alive = self._wait_pgids_exit(
                still_alive, time.monotonic() + self.spec.kill_grace_s
            )
        if still_alive:
            for fe in self._frontends:
                if _pgid_is_alive(fe.pgid):
                    fe.escalated_kill = True
                    self._teardown_error = True
                    _signal_pgid(fe.pgid, signal.SIGKILL)
            self._wait_pgids_exit(still_alive, time.monotonic() + 2.0)

        for fe in self._frontends:
            self._drain_frontend_channel_during_shutdown(fe, time.monotonic(), fe_eof_deadlines)
            self._unregister_channel(fe.channel)
            if not fe.exited:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    fe.returncode = fe.proc.wait(timeout=1.0)
                    fe.exited = True
            if fe.returncode is not None and fe.returncode != 0:
                self._teardown_error = True

        # 2. Stop EngineController via control channel, escalating to its entire PGID.
        if self._engine is not None:
            eng = self._engine
            self._drain_engine_channel_during_shutdown(eng, allow_eof=True)
            if not eng.exited and not eng.shutdown_sent:
                if not eng.channel.closed:
                    if eng.channel.send_raw(
                        msg_engine_shutdown(self.spec.engine_shutdown_timeout_ms),
                        close_on_error=False,
                    ):
                        eng.shutdown_sent = True
                    else:
                        self._drain_engine_channel_during_shutdown(eng, allow_eof=True)
                        self._unregister_channel(eng.channel)
            eng_deadline = time.monotonic() + (self.spec.engine_shutdown_timeout_ms / 1000.0) + 1.0
            while time.monotonic() < eng_deadline:
                self._poll_children(close_channels=False)
                self._drain_engine_channel_during_shutdown(eng, allow_eof=True)
                if eng.exited:
                    self._unregister_channel(eng.channel)
                    break
                time.sleep(0.05)

            if _pgid_is_alive(eng.pgid):
                _signal_pgid(eng.pgid, signal.SIGTERM)
                remaining = self._wait_pgids_exit(
                    [eng.pgid], time.monotonic() + self.spec.kill_grace_s
                )
                if remaining:
                    eng.escalated_kill = True
                    self._teardown_error = True
                    _signal_pgid(eng.pgid, signal.SIGKILL)
                    self._wait_pgids_exit([eng.pgid], time.monotonic() + 2.0)

            self._drain_engine_channel_during_shutdown(eng, allow_eof=True)
            self._unregister_channel(eng.channel)
            if not eng.exited:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    eng.returncode = eng.proc.wait(timeout=1.0)
                    eng.exited = True
            if eng.returncode is not None and eng.returncode != 0:
                self._teardown_error = True

            # If EngineController reported verified local MPI worker (pid, start_time)
            # pairs and any survived in a separate process group, wait until
            # eng_deadline on a clean requested shutdown (returncode == 0) before
            # escalating; on abnormal exits or post-deadline survivors, terminate
            # only PIDs whose Linux start_time still matches (no PID-reuse risk).
            if self._engine_worker_identities:
                remaining_workers = [
                    (pid, st)
                    for pid, st in self._engine_worker_identities
                    if _check_verified_worker_state(pid, st) != _WORKER_DEAD
                ]
                clean_requested_shutdown = (
                    eng.shutdown_sent
                    and eng.exited
                    and eng.returncode == 0
                    and not eng.escalated_kill
                )
                if remaining_workers and clean_requested_shutdown:
                    while remaining_workers:
                        remaining = eng_deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        time.sleep(min(0.05, remaining))
                        remaining_workers = [
                            (pid, st)
                            for pid, st in remaining_workers
                            if _check_verified_worker_state(pid, st) != _WORKER_DEAD
                        ]
                if remaining_workers:
                    worker_pidfds: dict[tuple[int, int], int] = {}
                    try:
                        sigterm_sent: set[tuple[int, int]] = set()
                        initial_remaining: list[tuple[int, int]] = []
                        for pid, st in remaining_workers:
                            w_state, signaled = _signal_verified_worker(
                                pid, st, signal.SIGTERM, worker_pidfds
                            )
                            if w_state == _WORKER_DEAD:
                                continue
                            initial_remaining.append((pid, st))
                            if signaled:
                                self._teardown_error = True
                                sigterm_sent.add((pid, st))
                        remaining_workers = initial_remaining

                        deadline_w = time.monotonic() + self.spec.kill_grace_s
                        while remaining_workers and time.monotonic() < deadline_w:
                            next_remaining: list[tuple[int, int]] = []
                            for pid, st in remaining_workers:
                                if (pid, st) not in sigterm_sent:
                                    w_state, signaled = _signal_verified_worker(
                                        pid, st, signal.SIGTERM, worker_pidfds
                                    )
                                    if w_state == _WORKER_DEAD:
                                        continue
                                    next_remaining.append((pid, st))
                                    if signaled:
                                        self._teardown_error = True
                                        sigterm_sent.add((pid, st))
                                else:
                                    w_state = _check_verified_worker_state(pid, st)
                                    if w_state == _WORKER_DEAD:
                                        continue
                                    next_remaining.append((pid, st))
                            remaining_workers = next_remaining
                            if remaining_workers:
                                time.sleep(0.05)

                        kill_remaining: list[tuple[int, int]] = []
                        for pid, st in remaining_workers:
                            w_state, signaled = _signal_verified_worker(
                                pid, st, signal.SIGKILL, worker_pidfds
                            )
                            if w_state == _WORKER_DEAD:
                                continue
                            kill_remaining.append((pid, st))
                            if signaled:
                                self._teardown_error = True
                        remaining_workers = kill_remaining

                        deadline_k = time.monotonic() + 2.0
                        while remaining_workers and time.monotonic() < deadline_k:
                            next_remaining = []
                            for pid, st in remaining_workers:
                                w_state, signaled = _signal_verified_worker(
                                    pid, st, signal.SIGKILL, worker_pidfds
                                )
                                if w_state == _WORKER_DEAD:
                                    continue
                                next_remaining.append((pid, st))
                                if signaled:
                                    self._teardown_error = True
                            remaining_workers = next_remaining
                            if remaining_workers:
                                time.sleep(0.05)

                        remaining_workers = [
                            (pid, st)
                            for pid, st in remaining_workers
                            if _check_verified_worker_state(pid, st) != _WORKER_DEAD
                        ]
                        if remaining_workers:
                            self._teardown_error = True
                            logger.error(
                                "Supervised teardown could not confirm exit for %d engine "
                                "worker(s): %s",
                                len(remaining_workers),
                                [pid for pid, _ in remaining_workers],
                            )
                    finally:
                        for fd in worker_pidfds.values():
                            with contextlib.suppress(OSError):
                                os.close(fd)
                        worker_pidfds.clear()

            if not self._workers_confirmed_dead():
                self._teardown_error = True
                logger.error(
                    "Supervised teardown could not confirm all independent engine workers exited"
                )

        self._phase = "STOPPED"

    def _workers_confirmed_dead(self) -> bool:
        """True only when we have affirmative evidence that no engine worker is still running."""
        eng = self._engine
        if eng is None:
            return True
        if self._engine_worker_identities:
            if not all(
                _check_verified_worker_state(pid, st) == _WORKER_DEAD
                for pid, st in self._engine_worker_identities
            ):
                return False
            if self._engine_worker_identities_complete:
                return True
        if eng.shutdown_sent and eng.exited and eng.returncode == 0:
            return True
        if _dead_marker_confirms_leader_dead(self._dead_marker_path):
            return True
        return False

    def _cleanup_resources(self) -> None:
        self._close_listening_sockets()
        for fe in self._frontends:
            self._unregister_channel(fe.channel)
        if self._engine is not None:
            self._unregister_channel(self._engine.channel)
        if self._wake_r is not None:
            with contextlib.suppress(KeyError, ValueError):
                self._selector.unregister(self._wake_r)
            with contextlib.suppress(OSError):
                os.close(self._wake_r)
            self._wake_r = None
        if self._wake_w is not None:
            with contextlib.suppress(OSError):
                os.close(self._wake_w)
            self._wake_w = None
        self._selector.close()

        # Sweep response/request SHM segments only after all producer process
        # groups AND engine workers are confirmed dead (matching PR 1's strict
        # anti-use-after-unlink invariant when independent MPI workers may live
        # in separate process groups).
        engine_dead = self._engine is None or not _pgid_is_alive(self._engine.pgid)
        frontends_dead = all(not _pgid_is_alive(fe.pgid) for fe in self._frontends)
        workers_dead = self._workers_confirmed_dead()
        if engine_dead and frontends_dead and workers_dead:
            if self._response_shm_token is not None:
                _sweep_shm_token(self._response_shm_token)
            if self._request_shm_token is not None:
                _sweep_shm_token(self._request_shm_token)
        elif (self._response_shm_token or self._request_shm_token) and not workers_dead:
            logger.warning(
                "Deferring supervised SHM sweep because independent engine worker exit "
                "could not be confirmed"
            )

        self._launcher_uds_path = None
        if self._launcher_uds_dir and os.path.isdir(self._launcher_uds_dir):
            shutil.rmtree(self._launcher_uds_dir, ignore_errors=True)
        self._launcher_uds_dir = None
        if self._ipc_dir and os.path.isdir(self._ipc_dir):
            shutil.rmtree(self._ipc_dir, ignore_errors=True)
        if self._extra_temp_dir and os.path.isdir(self._extra_temp_dir):
            shutil.rmtree(self._extra_temp_dir, ignore_errors=True)

    def run(self) -> int:
        """Execute the full supervisor lifecycle and return the process exit code."""
        self._setup_wakeup_pipe()
        try:
            with self._signal_handlers():
                self._bind_sockets()

                # 1. Spawn frontends FIRST so HTTP is listening before EngineController
                # starts (guaranteeing 503 STARTING and 503 FAILED even on 1ms crashes).
                self._spawn_frontends()
                http_deadline = time.monotonic() + self.spec.http_startup_timeout_s
                while (
                    self._phase == "STARTING"
                    and not self._stop_requested
                    and not all(fe.http_listening for fe in self._frontends)
                ):
                    remaining = http_deadline - time.monotonic()
                    if remaining <= 0:
                        self._trigger_failure(
                            stage="startup",
                            code="HTTP_STARTUP_TIMEOUT",
                            message=(
                                "Frontends did not report http_listening within "
                                f"{self.spec.http_startup_timeout_s:.1f}s"
                            ),
                        )
                        break
                    self._step_events(min(0.25, remaining))

                # 2. Spawn EngineController only once HTTP frontends are listening.
                if (
                    self.spec.mode == "local_mpi"
                    and self._phase == "STARTING"
                    and not self._stop_requested
                ):
                    self._spawn_engine()

                runtime_deadline = (
                    None
                    if self.spec.runtime_startup_timeout_s is None
                    else time.monotonic() + self.spec.runtime_startup_timeout_s
                )

                # 3. Main supervision loop.
                while self._phase in ("STARTING", "SERVING") and not self._stop_requested:
                    if (
                        self._phase == "STARTING"
                        and runtime_deadline is not None
                        and time.monotonic() >= runtime_deadline
                    ):
                        self._trigger_failure(
                            stage="startup",
                            code="STARTUP_TIMEOUT",
                            message=(
                                "Supervised instance did not reach SERVING within "
                                f"{self.spec.runtime_startup_timeout_s:.1f}s"
                            ),
                        )
                        break
                    self._step_events(0.25)

                # 4. If we entered FAILED with live listening frontends, expose 503 FAILED
                # briefly so health probes observe the failure before teardown.
                if self._phase == "FAILED":
                    live_listening = [
                        fe for fe in self._frontends if fe.http_listening and not fe.exited
                    ]
                    if live_listening and self.spec.failed_window_s > 0:
                        self._broadcast_engine_state(ENGINE_STATE_FAILED, error=self._failure_info)
                        end_window = time.monotonic() + self.spec.failed_window_s
                        while time.monotonic() < end_window and not self._stop_requested:
                            self._step_events(min(0.1, max(0.0, end_window - time.monotonic())))
                            if all(fe.exited for fe in self._frontends):
                                break
                    failed_drain_ms = (
                        2000
                        if self.spec.drain_timeout_ms is None
                        else min(self.spec.drain_timeout_ms, 2000)
                    )
                    self._shutdown_all(drain_timeout_ms=failed_drain_ms)
                else:
                    self._shutdown_all(drain_timeout_ms=self.spec.drain_timeout_ms)
        except BaseException as exc:
            logger.exception("Supervisor encountered unhandled error: %s", exc)
            self._exit_code = 1
            with contextlib.suppress(Exception):
                self._shutdown_all(drain_timeout_ms=2000)
        finally:
            self._cleanup_resources()

        if self._exit_code != 0 or self._teardown_error:
            return self._exit_code or 1
        return 0
