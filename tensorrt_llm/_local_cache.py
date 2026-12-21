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

Extends the unified cache setup in ``tensorrt_llm._bootstrap``. When you set
``TRTLLM_LOCAL_CACHE_DIR=<path>``, each worker claims an exclusive ``flock`` slot
``worker-<N>/{triton,inductor}`` under ``<path>`` (or ``<path>/trtllm_local_cache_<uid>``
for a sticky directory such as ``/tmp``). Explicit ``TRITON_CACHE_DIR`` and
``TORCHINDUCTOR_CACHE_DIR`` values take precedence, compiler subprocesses inherit the
resolved paths, and exited slots stay available for later launches.

When you also set ``TRTLLM_CACHE_DIR`` without overriding ``TRITON_CACHE_DIR``, each worker
seeds validated settled entries from ``<TRTLLM_CACHE_DIR>/triton``. One elected publisher
per node and target writes new entries back once through atomic renames.

Stdlib-only: ``tensorrt_llm._bootstrap`` imports this module lazily before ``import torch``.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import shutil
import socket
import stat
import struct
import sys
import threading
import time
import uuid
from collections.abc import Mapping, MutableMapping

LOCAL_CACHE_ROOT_ENV = "TRTLLM_LOCAL_CACHE_DIR"
_UNIFIED_CACHE_ROOT_ENV = "TRTLLM_CACHE_DIR"
_MANAGED_VARS = (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
)
_SLOT_PREFIX = "worker-"
_LOCK_FILE = ".lock"
_MARKER_FILE = ".trtllm_local_cache"

SEED_MIN_AGE_S = 60.0
SEED_TIME_CAP_S = 300.0
PUBLISH_EVERY_S = 60.0
PUBLISH_FOR_S = 2700.0
PUBLISH_SETTLE_S = 5.0
STALE_TMP_AGE_S = 3600.0

# Skip our own control/temp dirs (".*") and Triton in-flight temp dirs ("tmp.*").
_SKIP_PREFIXES = (".", "tmp.")
_ELF_SUFFIXES = (".cubin", ".so", ".hsaco")
_GROUP_PREFIX = "__grp__"
_SHT_NOBITS = 8
_MAX_PUBLISH_FAILURES = 3
_TARGET_FATAL_ERRNOS = frozenset({errno.EROFS, errno.EACCES, errno.ENOSPC, errno.EDQUOT})

YOUNG = "young"
INCOMPLETE = "incomplete"
INVALID = "invalid"

# Held flock descriptors keep this worker's slot reserved until process exit.
_held_locks: list[int] = []
# Auto-populated cache env vars in this process, so launchers strip only managed paths.
_managed_paths: dict[str, str] = {}

_publisher_guard = threading.Lock()
_publisher_thread: threading.Thread | None = None
_publisher_stop: threading.Event | None = None
_publisher_lock_fd: int | None = None


def _log(msg: str) -> None:
    try:
        sys.stderr.write(f"[local-cache] {msg}\n")
        sys.stderr.flush()
    except OSError:
        pass


def _is_private_dir(path: str) -> bool:
    """Return True when ``path`` is a real user-owned directory without group/other write."""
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
    """Return True when the mount at ``path`` permits loading executable shared libraries."""
    st_noexec = getattr(os, "ST_NOEXEC", 0)
    if not st_noexec:
        return True
    try:
        return not (os.statvfs(path).f_flag & st_noexec)
    except OSError:
        return False


def _trusted_parent_chain(path: str) -> bool:
    """Return True when every existing ancestor of ``path`` is non-world-writable or sticky."""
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


def elf_complete(data: bytes) -> bool:
    """Return True when the ELF header, tables, segments, and sections fit inside ``data``."""
    if len(data) < 52 or data[:4] != b"\x7fELF" or data[5] not in (1, 2):
        return False
    end = "<" if data[5] == 1 else ">"
    try:
        if data[4] == 2:  # ELF64
            if len(data) < 64:
                return False
            phoff, shoff = struct.unpack_from(end + "QQ", data, 32)
            phentsize, phnum, shentsize, shnum = struct.unpack_from(end + "HHHH", data, 54)
            ph_fmt = end + "IIQQQQQQ"  # type, flags, offset, vaddr, paddr, filesz, memsz, align
            ph_off_idx, ph_sz_idx = 2, 5
            sh_fmt = end + "IIQQQQ"  # name, type, flags, addr, offset, size
        elif data[4] == 1:  # ELF32
            phoff, shoff = struct.unpack_from(end + "II", data, 28)
            phentsize, phnum, shentsize, shnum = struct.unpack_from(end + "HHHH", data, 42)
            ph_fmt = end + "IIIIIIII"  # type, offset, vaddr, paddr, filesz, memsz, flags, align
            ph_off_idx, ph_sz_idx = 1, 4
            sh_fmt = end + "IIIIII"
        else:
            return False
        size = len(data)
        if phnum:
            if phentsize < struct.calcsize(ph_fmt) or phoff + phentsize * phnum > size:
                return False
            for i in range(phnum):
                fields = struct.unpack_from(ph_fmt, data, phoff + i * phentsize)
                p_offset, p_filesz = fields[ph_off_idx], fields[ph_sz_idx]
                if p_filesz and p_offset + p_filesz > size:
                    return False
        if shnum:
            if shentsize < struct.calcsize(sh_fmt) or shoff + shentsize * shnum > size:
                return False
            for i in range(shnum):
                _, sh_type, _, _, offset, length = struct.unpack_from(
                    sh_fmt, data, shoff + i * shentsize
                )
                if sh_type != _SHT_NOBITS and length and offset + length > size:
                    return False
        return True
    except struct.error:
        return False


def validate_entry(files: Mapping[str, bytes], dst_dir: str) -> dict[str, bytes] | str:
    """Validate one Triton cache entry and rewrite group ``child_paths`` to ``dst_dir``.

    Group manifests must reference a valid metadata JSON dict and at least one compiled binary
    (``.cubin``, ``.so``, or ``.hsaco``). This function drops unreferenced files.
    """
    if not files:
        return INVALID
    groups = [n for n in files if n.startswith(_GROUP_PREFIX) and n.endswith(".json")]
    if groups:
        out: dict[str, bytes] = {}
        referenced: set[str] = set()
        for name in groups:
            data = files[name]
            if not data:
                return INVALID
            try:
                grp = json.loads(data)
            except (ValueError, RecursionError):
                return INVALID
            children = grp.get("child_paths") if isinstance(grp, dict) else None
            if not isinstance(children, dict) or not children:
                return INVALID
            rewritten: dict[str, str] = {}
            has_meta = False
            has_binary = False
            for child, path in children.items():
                base = os.path.basename(str(path))
                if base not in files or base in groups:
                    return INCOMPLETE
                if base.endswith(".json"):
                    has_meta = True
                if base.endswith(_ELF_SUFFIXES):
                    has_binary = True
                referenced.add(base)
                rewritten[child] = os.path.join(dst_dir, base)
            if not (has_meta and has_binary):
                return INCOMPLETE
            out[name] = json.dumps({"child_paths": rewritten}).encode()
        for base in referenced:
            data = files[base]
            if not data:
                return INVALID
            if base.endswith(".json"):
                try:
                    parsed = json.loads(data)
                except (ValueError, RecursionError):
                    return INVALID
                if not isinstance(parsed, dict):
                    return INVALID
            elif base.endswith(_ELF_SUFFIXES):
                if not elf_complete(data):
                    return INVALID
            out[base] = data
        return out

    # ELF-only entries (Triton cuda_utils and launcher modules) carry no group manifest.
    if any(not n.endswith(_ELF_SUFFIXES) for n in files):
        return INCOMPLETE
    out = {}
    for name, data in files.items():
        if not data or not elf_complete(data):
            return INVALID
        out[name] = data
    return out


def read_entry(
    src_dir: str, dst_dir: str, min_age_s: float = 0.0, now: float | None = None
) -> dict[str, bytes] | str:
    """Read and validate the entry in ``src_dir`` for installation at ``dst_dir``."""
    if not stat.S_ISDIR(os.lstat(src_dir).st_mode):
        return INVALID
    files: dict[str, bytes] = {}
    newest = 0.0
    for name in os.listdir(src_dir):
        if name.startswith(_SKIP_PREFIXES):
            continue
        path = os.path.join(src_dir, name)
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            return INVALID
        if not stat.S_ISREG(st.st_mode):
            continue
        newest = max(newest, st.st_mtime, st.st_ctime)
        with open(path, "rb") as f:
            files[name] = f.read()
    if not files:
        return INCOMPLETE
    if min_age_s > 0 and (time.time() if now is None else now) - newest < min_age_s:
        return YOUNG
    return validate_entry(files, dst_dir)


def _is_nonempty_dst(dst: str) -> bool:
    try:
        st = os.lstat(dst)
    except OSError:
        return False
    if stat.S_ISDIR(st.st_mode):
        try:
            return bool(os.listdir(dst))
        except OSError:
            return True
    return True


def install_entry(files: Mapping[str, bytes], dst_root: str, key: str) -> bool:
    """Write ``files`` to ``dst_root/key`` via atomic rename and return False on collision.

    Re-raises non-collision ``OSError`` failures so callers distinguish I/O errors from a
    peer's install. On POSIX, ``os.rename`` atomically replaces an existing empty directory.
    """
    tmp = os.path.join(dst_root, f".trtllm.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex}")
    dst = os.path.join(dst_root, key)
    os.makedirs(tmp)
    try:
        for name, data in files.items():
            with open(os.path.join(tmp, name), "wb") as f:
                f.write(data)
        try:
            os.rename(tmp, dst)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY) or _is_nonempty_dst(dst):
                return False
            raise
        return True
    finally:
        if os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)


def seed(
    src_root: str,
    dst_root: str,
    min_age_s: float = SEED_MIN_AGE_S,
    time_cap_s: float = SEED_TIME_CAP_S,
    now: float | None = None,
    copied_keys: set[str] | None = None,
) -> dict[str, int]:
    """Copy complete, settled, valid entries from ``src_root`` that ``dst_root`` lacks."""
    stats: dict[str, int] = {"copied": 0, "present": 0, YOUNG: 0, INCOMPLETE: 0, INVALID: 0}
    try:
        keys = sorted(os.listdir(src_root))
    except OSError:
        stats["missing"] = 1
        return stats
    now = time.time() if now is None else now
    t0 = time.monotonic()
    for key in keys:
        if key.startswith(_SKIP_PREFIXES):
            continue
        src = os.path.join(src_root, key)
        dst = os.path.join(dst_root, key)
        try:
            st = os.lstat(src)
            if stat.S_ISLNK(st.st_mode):
                stats[INVALID] += 1
                continue
            if not stat.S_ISDIR(st.st_mode):
                continue
            if os.path.exists(dst):
                stats["present"] += 1
                continue
            entry = read_entry(src, dst, min_age_s=min_age_s, now=now)
            if isinstance(entry, dict):
                if install_entry(entry, dst_root, key):
                    stats["copied"] += 1
                    if copied_keys is not None:
                        copied_keys.add(key)
                else:
                    stats["present"] += 1
            else:
                stats[entry] += 1
        except OSError:
            stats[INVALID] += 1
        if time.monotonic() - t0 > time_cap_s:
            stats["time_capped"] = 1
            break
    return stats


def _cleanup_stale_shared_temps(target_root: str, now: float) -> None:
    """Delete leftover ``.trtllm.*`` temp directories older than ``STALE_TMP_AGE_S``."""
    try:
        names = os.listdir(target_root)
    except OSError:
        return
    for name in names:
        if not name.startswith(".trtllm."):
            continue
        path = os.path.join(target_root, name)
        try:
            st = os.lstat(path)
            if stat.S_ISDIR(st.st_mode) and now - st.st_mtime >= STALE_TMP_AGE_S:
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            continue


def publish_pass(
    local_root: str,
    target_root: str,
    done: set[str],
    settle_s: float = PUBLISH_SETTLE_S,
    now: float | None = None,
    failures: dict[str, int] | None = None,
    empty_dst_min_age_s: float = SEED_MIN_AGE_S,
) -> int:
    """Publish complete local entries that ``target_root`` lacks and return the count added.

    Replaces an empty shared key directory once it reaches ``empty_dst_min_age_s``. Raises
    target-wide ``OSError`` codes (``EROFS``, ``EACCES``, ``ENOSPC``, ``EDQUOT``) so the
    publisher loop can back off.
    """
    try:
        keys = os.listdir(local_root)
    except OSError:
        return 0
    os.makedirs(target_root, exist_ok=True)
    now = time.time() if now is None else now
    published = 0
    for key in keys:
        if key in done or key.startswith(_SKIP_PREFIXES):
            continue
        src = os.path.join(local_root, key)
        dst = os.path.join(target_root, key)
        try:
            st = os.lstat(src)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                continue
            try:
                dst_st = os.lstat(dst)
            except FileNotFoundError:
                dst_st = None
            if dst_st is not None:
                if stat.S_ISDIR(dst_st.st_mode) and not os.listdir(dst):
                    if now - dst_st.st_mtime < empty_dst_min_age_s:
                        continue  # Recently created empty dir; retry on a later pass.
                else:
                    done.add(key)
                    continue
            entry = read_entry(src, dst, min_age_s=settle_s, now=now)
            if entry in (YOUNG, INCOMPLETE):
                continue
            if isinstance(entry, dict) and install_entry(entry, target_root, key):
                published += 1
        except OSError as exc:
            if exc.errno in _TARGET_FATAL_ERRNOS:
                raise
            if failures is not None:
                count = failures.get(key, 0) + 1
                failures[key] = count
                if count == 1:
                    _log(f"publish of {key} to {target_root} failed ({exc!r}); will retry")
                if count >= _MAX_PUBLISH_FAILURES:
                    done.add(key)
            continue
        done.add(key)
    return published


def _publisher_lock_path(root: str, target_root: str) -> str:
    tag = hashlib.sha256(target_root.encode()).hexdigest()[:12]
    return os.path.join(root, f".publisher.{tag}.lock")


def _try_acquire_publisher_lock(root: str, target_root: str) -> int | None:
    """Claim the single-publisher lock for ``(root, target_root)`` on this node."""
    open_flags = os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(_publisher_lock_path(root, target_root), open_flags, 0o600)
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def _close_publisher_lock(expected_fd: int | None = None) -> None:
    global _publisher_lock_fd
    with _publisher_guard:
        if expected_fd is not None and _publisher_lock_fd != expected_fd:
            return
        fd, _publisher_lock_fd = _publisher_lock_fd, None
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass


def release_publisher() -> None:
    """Stop this process's publisher thread and release its node-local publisher lock."""
    global _publisher_thread, _publisher_stop
    with _publisher_guard:
        thread, _publisher_thread = _publisher_thread, None
        stop, _publisher_stop = _publisher_stop, None
        fd = _publisher_lock_fd
    if stop is not None:
        stop.set()
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=5.0)
    _close_publisher_lock(expected_fd=fd)


def _start_publisher(
    root: str,
    local_root: str,
    target_root: str,
    every_s: float,
    for_s: float,
    initial_done: set[str] | None = None,
) -> bool:
    """Start the background publisher when no peer holds the node-local lock for ``target_root``."""
    global _publisher_thread, _publisher_stop, _publisher_lock_fd
    with _publisher_guard:
        if _publisher_thread is not None:
            return False
        lock_fd = _try_acquire_publisher_lock(root, target_root)
        if lock_fd is None:
            return False
        stop = threading.Event()

        def run() -> None:
            done: set[str] = set(initial_done) if initial_done else set()
            failures: dict[str, int] = {}
            total = 0
            interval = every_s
            first_pass = True
            deadline = time.monotonic() + for_s
            try:
                while not stop.wait(interval):
                    if first_pass:
                        first_pass = False
                        _cleanup_stale_shared_temps(target_root, time.time())
                    try:
                        n = publish_pass(
                            local_root,
                            target_root,
                            done,
                            settle_s=PUBLISH_SETTLE_S,
                            failures=failures,
                        )
                        interval = every_s
                    except OSError as exc:
                        _log(f"publish pass to {target_root} failed: {exc!r}")
                        n = 0
                        if exc.errno in _TARGET_FATAL_ERRNOS:
                            interval = min(interval * 2.0, 600.0)
                    if n:
                        total += n
                        _log(f"published {n} new entries to {target_root} ({total} so far)")
                    if time.monotonic() >= deadline:
                        break
                _log(f"publisher finished: {total} entries published to {target_root}")
            finally:
                global _publisher_thread, _publisher_stop
                with _publisher_guard:
                    if _publisher_thread is thread:
                        _publisher_thread = None
                        _publisher_stop = None
                _close_publisher_lock(expected_fd=lock_fd)

        thread = threading.Thread(target=run, name="trtllm-local-cache-publish", daemon=True)
        _publisher_lock_fd = lock_fd
        _publisher_stop = stop
        _publisher_thread = thread
        try:
            thread.start()
        except RuntimeError as exc:
            _publisher_thread = None
            _publisher_stop = None
            _publisher_lock_fd = None
            os.close(lock_fd)
            _log(f"WARNING: publisher thread failed to start ({exc!r})")
            return False
        return True


def setup(env: MutableMapping[str, str] | None = None) -> str | None:
    """Configure per-worker Triton/Inductor caches when ``TRTLLM_LOCAL_CACHE_DIR`` is set.

    Explicit ``TRITON_CACHE_DIR`` and ``TORCHINDUCTOR_CACHE_DIR`` values stay unchanged.
    When ``TRTLLM_CACHE_DIR`` is also set and ``TRITON_CACHE_DIR`` is not overridden, this
    function seeds validated entries from ``<TRTLLM_CACHE_DIR>/triton`` and starts one
    write-once publisher per node.
    """
    env = os.environ if env is None else env
    raw_base = (env.get(LOCAL_CACHE_ROOT_ENV) or "").strip()
    if not raw_base:
        return None
    missing = [(var, sub) for var, sub in _MANAGED_VARS if not env.get(var)]
    if not missing:
        return None

    t0 = time.monotonic()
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

    shared_root = (env.get(_UNIFIED_CACHE_ROOT_ENV) or "").strip()
    local_triton = paths.get("TRITON_CACHE_DIR")
    shared_triton = (
        os.path.join(os.path.abspath(os.path.expanduser(shared_root)), "triton")
        if shared_root and local_triton
        else None
    )
    if shared_triton == local_triton:
        shared_triton = None

    if shared_triton and local_triton:
        seeded_keys: set[str] = set()
        stats = seed(
            shared_triton,
            local_triton,
            min_age_s=SEED_MIN_AGE_S,
            time_cap_s=SEED_TIME_CAP_S,
            copied_keys=seeded_keys,
        )
        if env is os.environ and _start_publisher(
            root,
            local_triton,
            shared_triton,
            PUBLISH_EVERY_S,
            PUBLISH_FOR_S,
            initial_done=seeded_keys,
        ):
            publish_msg = f"{shared_triton} every {PUBLISH_EVERY_S:g}s for {PUBLISH_FOR_S:g}s"
        else:
            publish_msg = f"{shared_triton} owned by peer"
        _log(
            f"{os.path.basename(workspace)} on {socket.gethostname()}: "
            f"seed {shared_triton} {stats}; publish {publish_msg}; {time.monotonic() - t0:.2f}s"
        )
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
    """Drop auto-managed Triton/Inductor paths from worker launch env while keeping user overrides.

    When stripping this process's own managed ``TRITON_CACHE_DIR`` before spawning workers,
    this function also releases the driver's publisher lock so a spawned worker can publish.
    """
    raw_base = (env.get(LOCAL_CACHE_ROOT_ENV) or "").strip()
    for var, subdir in _MANAGED_VARS:
        val = env.get(var)
        if not val:
            continue
        owned = _managed_paths.get(var) == val
        if owned or _is_managed_path(val, raw_base, subdir):
            env.pop(var, None)
            if owned and var == "TRITON_CACHE_DIR":
                release_publisher()
