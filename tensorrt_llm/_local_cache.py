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
"""Per-worker node-local Triton and Inductor cache isolation (``TRTLLM_LOCAL_CACHE_DIR``).

Extends the unified cache mechanism in ``tensorrt_llm._bootstrap``: when
``TRTLLM_LOCAL_CACHE_DIR=<path>`` is set, each worker claims an exclusive
``flock``-protected slot ``worker-<N>/{triton,inductor}`` under ``<path>`` (or
``<path>/trtllm_local_cache_<uid>`` when ``<path>`` is a sticky directory such
as ``/tmp``). Explicit ``TRITON_CACHE_DIR`` and ``TORCHINDUCTOR_CACHE_DIR``
overrides are preserved, compiler subprocesses inherit the resolved paths, and
exited slots are reused on later launches without unbounded directory growth.

Stdlib-only: imported lazily from ``tensorrt_llm._bootstrap`` before ``import torch``.
"""

from __future__ import annotations

import errno
import fcntl
import os
import stat
import sys
from collections.abc import MutableMapping

LOCAL_CACHE_ROOT_ENV = "TRTLLM_LOCAL_CACHE_DIR"
_MANAGED_VARS = (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
)
_SLOT_PREFIX = "worker-"
_LOCK_FILE = ".lock"
_MARKER_FILE = ".trtllm_local_cache"

# Held flock file descriptors keeping this worker's slot reserved until process exit.
_held_locks: list[int] = []
# Auto-populated cache env vars in this process, so worker launchers can strip them
# without touching explicit user overrides.
_managed_paths: dict[str, str] = {}


def _log(msg: str) -> None:
    try:
        sys.stderr.write(f"[local-cache] {msg}\n")
        sys.stderr.flush()
    except OSError:
        pass


def _is_private_dir(path: str) -> bool:
    """True if ``path`` is a real directory owned by this user and not group/world-writable."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not (info.st_mode & 0o022)


def _is_owned_marker(path: str) -> bool:
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()


def _is_exec_mount(path: str) -> bool:
    """True if ``path`` lies on a mount that allows loading executable shared libraries."""
    st_noexec = getattr(os, "ST_NOEXEC", 0)
    if not st_noexec:
        return True
    try:
        return not (os.statvfs(path).f_flag & st_noexec)
    except OSError:
        return False


def _trusted_parent_chain(path: str) -> bool:
    """True if every existing ancestor of ``path`` is non-world-writable or sticky."""
    cur = os.path.realpath(path)
    while True:
        try:
            info = os.stat(cur)
        except OSError:
            return False
        if not stat.S_ISDIR(info.st_mode):
            return False
        if (info.st_mode & stat.S_IWOTH) and not (info.st_mode & stat.S_ISVTX):
            return False
        parent = os.path.dirname(cur)
        if parent == cur:
            return True
        cur = parent


def _deepest_existing_ancestor(path: str) -> str:
    cur = path
    while not os.path.lexists(cur):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return cur


def _user_scoped_root(base: str) -> str:
    return os.path.join(base, f"trtllm_local_cache_{os.getuid()}")


def _resolve_root(raw_base: str) -> str:
    """Validate and return the private ``0700`` root directory for local worker slots."""
    base = os.path.abspath(os.path.expanduser(raw_base))
    try:
        info = os.lstat(base)
    except FileNotFoundError:
        info = None

    if info is not None:
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise PermissionError(f"{base} must be a real directory (not a symlink or file)")
        if info.st_mode & stat.S_ISVTX:
            if not _trusted_parent_chain(base):
                raise PermissionError(f"{base} has an untrusted world-writable ancestor directory")
            root = _user_scoped_root(base)
        else:
            root = base
    else:
        ancestor = _deepest_existing_ancestor(base)
        if not _trusted_parent_chain(ancestor):
            raise PermissionError(f"{base} has an untrusted world-writable ancestor directory")
        root = base

    os.makedirs(root, mode=0o700, exist_ok=True)
    if not _trusted_parent_chain(os.path.dirname(root)):
        raise PermissionError(f"{root} has an untrusted world-writable ancestor directory")
    if not _is_private_dir(root):
        raise PermissionError(
            f"{root} is not a private directory owned by uid {os.getuid()} without group/other write"
        )
    if not _is_exec_mount(root):
        raise PermissionError(f"{root} is mounted noexec; Triton cannot load its modules there")
    return root


def _ensure_private_dir(path: str) -> str:
    os.makedirs(path, mode=0o700, exist_ok=True)
    if not _is_private_dir(path):
        raise PermissionError(
            f"{path} is not a private directory owned by uid {os.getuid()} without group/other write"
        )
    return path


def _acquire_workspace(root: str) -> tuple[str, int]:
    """Claim the lowest unlocked ``worker-<N>`` slot under ``root`` via non-blocking ``flock``."""
    open_flags = os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    slot = 0
    while True:
        workspace = _ensure_private_dir(os.path.join(root, f"{_SLOT_PREFIX}{slot}"))
        lock_path = os.path.join(workspace, _LOCK_FILE)
        fd = os.open(lock_path, open_flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                slot += 1
                continue
            raise
        try:
            marker_fd = os.open(os.path.join(workspace, _MARKER_FILE), open_flags, 0o600)
            os.close(marker_fd)
        except OSError:
            os.close(fd)
            raise
        return workspace, fd


def setup(env: MutableMapping[str, str] | None = None) -> str | None:
    """Configure private per-worker Triton/Inductor cache dirs when ``TRTLLM_LOCAL_CACHE_DIR`` is set.

    Explicitly configured ``TRITON_CACHE_DIR`` and ``TORCHINDUCTOR_CACHE_DIR`` values are left
    untouched. Returns the claimed workspace path, or ``None`` when disabled, fully overridden, or
    unavailable (falling back to default/shared caches with a warning).
    """
    env = os.environ if env is None else env
    raw_base = (env.get(LOCAL_CACHE_ROOT_ENV) or "").strip()
    if not raw_base:
        return None
    missing = [(var, sub) for var, sub in _MANAGED_VARS if not env.get(var)]
    if not missing:
        return None

    fd: int | None = None
    try:
        root = _resolve_root(raw_base)
        workspace, fd = _acquire_workspace(root)
        paths = {var: _ensure_private_dir(os.path.join(workspace, sub)) for var, sub in missing}
    except OSError as exc:
        if fd is not None:
            os.close(fd)
        _log(
            f"WARNING: cannot prepare local cache workspace under {raw_base!r} ({exc!r}); "
            "keeping default caches"
        )
        return None

    _held_locks.append(fd)
    for var, path in paths.items():
        env[var] = path
        if env is os.environ:
            _managed_paths[var] = path
    return workspace


def _is_managed_path(value: str, raw_base: str, subdir: str) -> bool:
    if not value or not raw_base:
        return False
    base = os.path.abspath(os.path.expanduser(raw_base))
    norm = os.path.abspath(value)
    if os.path.basename(norm) != subdir:
        return False
    workspace = os.path.dirname(norm)
    slot_name = os.path.basename(workspace)
    if not slot_name.startswith(_SLOT_PREFIX) or not slot_name[len(_SLOT_PREFIX) :].isdigit():
        return False
    parent = os.path.dirname(workspace)
    if parent not in (base, _user_scoped_root(base)):
        return False
    return _is_owned_marker(os.path.join(workspace, _MARKER_FILE))


def strip_managed_env(env: MutableMapping[str, str]) -> None:
    """Drop auto-managed Triton/Inductor paths from worker launch env while keeping user overrides."""
    raw_base = (env.get(LOCAL_CACHE_ROOT_ENV) or "").strip()
    for var, subdir in _MANAGED_VARS:
        val = env.get(var)
        if not val:
            continue
        if _managed_paths.get(var) == val or _is_managed_path(val, raw_base, subdir):
            env.pop(var, None)
