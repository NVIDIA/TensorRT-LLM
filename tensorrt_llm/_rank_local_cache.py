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
"""Rank-private Triton and Inductor compile caches (opt-in: ``TLLM_RANK_LOCAL_CACHE=1``).

Multi-node launches sharing ``TRTLLM_CACHE_DIR`` on a network filesystem can race on
concurrent Triton/Inductor cache writes and observe truncated JSON/cubin files. When opted in
with ``TLLM_RANK_LOCAL_CACHE=1``, this overrides both ``TRITON_CACHE_DIR`` and
``TORCHINDUCTOR_CACHE_DIR`` with per-rank node-local ``0700`` directories under
``${TLLM_RANK_LOCAL_CACHE_BASE:-/tmp/trtllm_rank_cache_<uid>}/<namespace>/<rank>/{triton,inductor}``,
seeds validated settled entries from the shared Triton cache (or ``TLLM_RANK_LOCAL_CACHE_SEED``;
``=0`` disables), lets local rank 0 (or any unranked process that creates a tree) write-once
publish new entries back, and prunes finished trees once all their process locks are released.

Stdlib-only: called from ``tensorrt_llm._bootstrap`` before ``import torch``.
"""

from __future__ import annotations

import contextlib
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
from collections.abc import Iterator, Mapping, MutableMapping

SWITCH_ENV = "TLLM_RANK_LOCAL_CACHE"
BASE_ENV = "TLLM_RANK_LOCAL_CACHE_BASE"
SEED_ENV = "TLLM_RANK_LOCAL_CACHE_SEED"
DIR_ENV = "TLLM_RANK_LOCAL_CACHE_DIR"
IDENTITY_ENV = "TLLM_RANK_LOCAL_CACHE_IDENTITY"
SHARED_TRITON_ENV = "TLLM_RANK_LOCAL_CACHE_SHARED_TRITON"
ORIG_TRITON_ENV = "TLLM_RANK_LOCAL_CACHE_ORIG_TRITON"
ORIG_INDUCTOR_ENV = "TLLM_RANK_LOCAL_CACHE_ORIG_INDUCTOR"

SEED_MIN_AGE_S = 60.0
PUBLISH_EVERY_S = 60.0
PUBLISH_FOR_S = 2700.0
SEED_TIME_CAP_S = 300.0
PUBLISH_SETTLE_S = 5.0
STALE_TMP_AGE_S = 3600.0

# Skip our own temp/control dirs (".*") and Triton/TritonBundler in-flight temp dirs ("tmp.*").
_SKIP_PREFIXES = (".", "tmp.")
_ELF_SUFFIXES = (".cubin", ".so", ".hsaco")
_GROUP_PREFIX = "__grp__"
_SHT_NOBITS = 8
_MARKER_FILE = ".trtllm_rank_cache"
_BASE_LOCK_FILE = ".trtllm_rank_cache.lock"
_PROCS_DIR = ".procs"
_PRUNE_PREFIX = ".prune."
_MAX_PUBLISH_FAILURES = 3
_TARGET_FATAL_ERRNOS = frozenset({errno.EROFS, errno.EACCES, errno.ENOSPC, errno.EDQUOT})

YOUNG = "young"
INCOMPLETE = "incomplete"
INVALID = "invalid"

# This node's local disk, matching tensorrt_llm/_jit_share.py's _DEFAULT_ROOT.
_DEFAULT_ROOT = "/tmp"  # nosec B108 - node-local, used through a directory of this user alone

_publisher_thread: threading.Thread | None = None
# Held flock file descriptors keeping this process's cache tree live until process exit.
_held_locks: list[int] = []


def default_base_dir() -> str:
    """Per-user default node-local root so accounts on a shared host never collide."""
    return os.path.join(_DEFAULT_ROOT, f"trtllm_rank_cache_{os.getuid()}")


def enabled(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return (env.get(SWITCH_ENV) or "").strip() == "1"


def _log(msg: str) -> None:
    try:
        sys.stderr.write(f"[rank-local-cache] {msg}\n")
        sys.stderr.flush()
    except OSError:
        pass


def _safe_namespace(raw: str) -> str:
    """Keep Slurm ``job.step`` readable; hash arbitrary PMIx namespaces into a safe path token."""
    if raw and all(c.isalnum() or c in "._-" for c in raw) and ".." not in raw:
        return raw
    return "ns_" + hashlib.sha256(raw.encode()).hexdigest()[:16]


def _launcher_namespace(env: Mapping[str, str], fallback: str) -> str:
    pmix_ns = env.get("PMIX_NAMESPACE", "")
    if pmix_ns:
        return _safe_namespace(pmix_ns)
    job = env.get("SLURM_JOB_ID") or env.get("SLURM_JOBID")
    if job:
        step = env.get("SLURM_STEP_ID") or env.get("SLURM_STEPID") or "nostep"
        return _safe_namespace(f"{job}.{step}")
    return fallback


def rank_identity(env: Mapping[str, str] | None = None) -> tuple[str, str, str, str]:
    """Return ``(namespace, name, local_id, launcher_key)`` naming this process's private dir.

    MPI rank variables take precedence over ``SLURM_PROCID`` so multiple workers spawned inside
    one Slurm task (e.g. ``MPIPoolExecutor``) receive distinct directories. ``launcher_key`` is
    stable across same-rank helpers and changes when a new MPI rank is launched.
    """
    env = os.environ if env is None else env
    for rank_var, local_vars, fallback_ns in (
        (
            "PMIX_RANK",
            ("OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID", "SLURM_LOCALID", "PMIX_RANK"),
            "pmix",
        ),
        ("OMPI_COMM_WORLD_RANK", ("OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID"), "ompi"),
        ("PMI_RANK", ("MPI_LOCALRANKID", "SLURM_LOCALID"), "pmi"),
    ):
        rank = env.get(rank_var, "")
        if rank.isdigit():
            ns = _launcher_namespace(env, fallback_ns)
            local_id = ""
            for lv in local_vars:
                val = env.get(lv, "")
                if val.isdigit():
                    local_id = val
                    break
            return ns, f"r{rank}", local_id, f"{ns}/r{rank}"
    procid = env.get("SLURM_PROCID", "")
    if procid.isdigit():
        ns = _launcher_namespace(env, "nojob")
        return ns, f"r{procid}", env.get("SLURM_LOCALID", ""), f"{ns}/r{procid}"
    return "nojob", f"p{os.getpid()}", "", "nojob"


def shared_triton_dir(env: Mapping[str, str] | None = None) -> str | None:
    """The Triton directory this process would use without the switch (None: Triton's default)."""
    env = os.environ if env is None else env
    if SHARED_TRITON_ENV in env:
        recorded = env[SHARED_TRITON_ENV]
        return recorded or None
    explicit = env.get("TRITON_CACHE_DIR")
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    root = env.get("TRTLLM_CACHE_DIR")
    if root:
        return os.path.join(os.path.abspath(os.path.expanduser(root)), "triton")
    return None


def strip_inherited_env(env: MutableMapping[str, str]) -> None:
    """Remove inherited rank-local cache markers and restore original Triton/Inductor env vars."""
    root = env.pop(DIR_ENV, None)
    env.pop(IDENTITY_ENV, None)
    orig_triton = env.pop(ORIG_TRITON_ENV, None)
    orig_inductor = env.pop(ORIG_INDUCTOR_ENV, None)
    shared_triton = env.pop(SHARED_TRITON_ENV, None)
    if not root:
        return
    if env.get("TRITON_CACHE_DIR") == os.path.join(root, "triton"):
        restore_triton = orig_triton if orig_triton is not None else (shared_triton or "")
        if restore_triton:
            env["TRITON_CACHE_DIR"] = restore_triton
        else:
            env.pop("TRITON_CACHE_DIR", None)
    if env.get("TORCHINDUCTOR_CACHE_DIR") == os.path.join(root, "inductor"):
        if orig_inductor:
            env["TORCHINDUCTOR_CACHE_DIR"] = orig_inductor
        else:
            env.pop("TORCHINDUCTOR_CACHE_DIR", None)


def _resolve_seed(value: str | None, default: str | None) -> tuple[str | None, str | None]:
    """Resolve ``TLLM_RANK_LOCAL_CACHE_SEED``: unset/'1' -> default, '0' -> off, abs path -> dir."""
    if value is None or value.strip() in ("", "1"):
        return default, None
    stripped = value.strip()
    if stripped == "0":
        return None, None
    expanded = os.path.expanduser(stripped)
    if not os.path.isabs(expanded):
        return None, f"ignored invalid {SEED_ENV}={value!r} (expected 0, 1, or an absolute path)"
    return os.path.abspath(expanded), None


def _is_private_dir(path: str) -> bool:
    """True if ``path`` is a real directory (not a symlink) owned by this user and not group/world-writable."""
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


def _ensure_private_tree(base: str, *parts: str) -> str:
    """Create ``base/parts...`` with mode 0700 and verify ownership and absence of symlinks."""
    os.makedirs(base, mode=0o700, exist_ok=True)
    if not _is_private_dir(base):
        raise PermissionError(
            f"{base} is not a private directory owned by uid {os.getuid()} without group/other write"
        )
    cur = base
    for part in parts:
        cur = os.path.join(cur, part)
        os.makedirs(cur, mode=0o700, exist_ok=True)
        if not _is_private_dir(cur):
            raise PermissionError(
                f"{cur} is not a private directory owned by uid {os.getuid()} without group/other write"
            )
    return cur


def _is_exec_mount(path: str) -> bool:
    """True if ``path`` lies on a mount that allows loading executable shared libraries."""
    st_noexec = getattr(os, "ST_NOEXEC", 0)
    if not st_noexec:
        return True
    try:
        return not (os.statvfs(path).f_flag & st_noexec)
    except OSError:
        return False


def _inherited_tree_valid(root: str) -> bool:
    """True if every directory level from base through triton/inductor and the marker are valid here."""
    ns_dir = os.path.dirname(root)
    base_dir = os.path.dirname(ns_dir)
    if not base_dir or base_dir == ns_dir or ns_dir == root:
        return False
    return (
        all(
            _is_private_dir(p)
            for p in (
                base_dir,
                ns_dir,
                root,
                os.path.join(root, "triton"),
                os.path.join(root, "inductor"),
            )
        )
        and _is_exec_mount(base_dir)
        and _is_owned_marker(os.path.join(root, _MARKER_FILE))
    )


@contextlib.contextmanager
def _base_lock(base: str) -> Iterator[None]:
    """Serialize create, adopt, and prune operations under ``base``."""
    lock_path = os.path.join(base, _BASE_LOCK_FILE)
    flags = os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(lock_path, flags, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _write_marker(root: str) -> None:
    marker = os.path.join(root, _MARKER_FILE)
    flags = os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(marker, flags, 0o600)
    os.close(fd)


def _register_process(root: str) -> int:
    """Record this process as an active user of ``root`` via a held non-blocking flock."""
    procs_dir = _ensure_private_tree(root, _PROCS_DIR)
    record = os.path.join(procs_dir, f"{os.getpid()}.{uuid.uuid4().hex}.lock")
    flags = os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(record, flags, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise
    _held_locks.append(fd)
    return fd


def _tree_has_live_process(root: str) -> bool:
    """True if any lock record in ``root/.procs`` is currently held by a live process."""
    procs_dir = os.path.join(root, _PROCS_DIR)
    try:
        names = os.listdir(procs_dir)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    open_flags = os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    for name in names:
        path = os.path.join(procs_dir, name)
        try:
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode):
                continue
            fd = os.open(path, open_flags)
        except FileNotFoundError:
            continue
        except OSError:
            return True
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    return True
                return True
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
    return False


def _collect_dead_trees(base: str, keep_root: str | None = None) -> list[str]:
    """Rename unlocked marked trees under ``base`` aside for deletion (caller holds ``_base_lock``)."""
    aside_dirs: list[str] = []
    now = time.time()
    try:
        ns_names = os.listdir(base)
    except OSError:
        return aside_dirs
    for ns in ns_names:
        ns_path = os.path.join(base, ns)
        if ns.startswith(_PRUNE_PREFIX):
            try:
                st = os.lstat(ns_path)
                if stat.S_ISDIR(st.st_mode) and now - st.st_mtime >= 60.0:
                    aside_dirs.append(ns_path)
            except OSError:
                pass
            continue
        if ns.startswith("."):
            continue
        try:
            if not stat.S_ISDIR(os.lstat(ns_path).st_mode):
                continue
            rank_names = os.listdir(ns_path)
        except OSError:
            continue
        moved = False
        for rname in rank_names:
            if rname.startswith("."):
                continue
            tree = os.path.join(ns_path, rname)
            if keep_root is not None and tree == keep_root:
                continue
            if not _is_private_dir(tree) or not _is_owned_marker(os.path.join(tree, _MARKER_FILE)):
                continue
            if _tree_has_live_process(tree):
                continue
            aside = os.path.join(base, f"{_PRUNE_PREFIX}{os.getpid()}.{uuid.uuid4().hex}")
            try:
                os.rename(tree, aside)
                aside_dirs.append(aside)
                moved = True
            except OSError:
                continue
        if moved:
            with contextlib.suppress(OSError):
                os.rmdir(ns_path)  # ENOTEMPTY while another tree remains
    return aside_dirs


def prune_dead_trees(base: str, keep_root: str | None = None) -> int:
    """Remove marked rank-local trees under ``base`` whose process locks are all released."""
    if not _is_private_dir(base):
        return 0
    with _base_lock(base):
        aside_dirs = _collect_dead_trees(base, keep_root=keep_root)
    for path in aside_dirs:
        shutil.rmtree(path, ignore_errors=True)
    return len(aside_dirs)


def elf_complete(data: bytes) -> bool:
    """True if the ELF header, program/section header tables, segments, and sections lie inside ``data``."""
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
    """Validate one entry's files and rewrite group ``child_paths`` to ``dst_dir``.

    Kernel group manifests must reference both a valid metadata JSON dict and at least one
    compiled GPU binary (``.cubin`` / ``.so`` / ``.hsaco``); unreferenced extra files are dropped.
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

    # ELF-only entry (Triton's cuda_utils / launcher modules) has no group manifest.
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
    """Write ``files`` to ``dst_root/key`` via atomic rename; False if a non-empty key exists.

    Re-raises non-collision ``OSError`` failures so callers do not mistake I/O errors for a
    competing writer's successful install. An existing empty directory at ``dst_root/key`` is
    atomically replaced by ``os.rename`` on POSIX.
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
    """Remove leftover ``.trtllm.*`` temp dirs older than ``STALE_TMP_AGE_S`` in ``target_root``."""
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
    """Write-once publish complete local entries ``target_root`` lacks; returns count added.

    Replaces an empty shared key directory (left by an interrupted compile) once it is at least
    ``empty_dst_min_age_s`` old. Raises target-wide ``OSError`` (``EROFS``/``EACCES``/``ENOSPC``/
    ``EDQUOT``) after logging once so the publisher loop can back off.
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
                        continue  # recently created empty dir; retry next pass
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


def _start_publisher(
    local_root: str,
    target_root: str,
    every_s: float,
    for_s: float,
    initial_done: set[str] | None = None,
) -> None:
    global _publisher_thread
    if _publisher_thread is not None:
        return

    def run() -> None:
        done: set[str] = set(initial_done) if initial_done else set()
        failures: dict[str, int] = {}
        total = 0
        interval = every_s
        first_pass = True
        deadline = time.monotonic() + for_s
        while True:
            time.sleep(interval)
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

    _publisher_thread = threading.Thread(target=run, name="trtllm-rank-cache-publish", daemon=True)
    _publisher_thread.start()


def setup() -> None:
    """Point this rank's Triton and Inductor caches at private node-local directories when opted in."""
    if not enabled():
        return
    namespace, name, local_id, launcher_key = rank_identity()
    inherited_root = os.environ.get(DIR_ENV)
    if inherited_root:
        can_adopt = os.environ.get(IDENTITY_ENV) == launcher_key or launcher_key == "nojob"
        if can_adopt:
            inherited_base = os.path.dirname(os.path.dirname(inherited_root))
            if _is_private_dir(inherited_base):
                try:
                    with _base_lock(inherited_base):
                        if _inherited_tree_valid(inherited_root):
                            _register_process(inherited_root)
                            return
                except OSError:
                    pass
        strip_inherited_env(os.environ)

    t0 = time.monotonic()
    orig_triton = os.environ.get("TRITON_CACHE_DIR", "")
    orig_inductor = os.environ.get("TORCHINDUCTOR_CACHE_DIR", "")
    shared = shared_triton_dir()
    aside_dirs: list[str] = []
    try:
        raw_base = os.environ.get(BASE_ENV)
        base = os.path.abspath(os.path.expanduser(raw_base)) if raw_base else default_base_dir()
        _ensure_private_tree(base)
        if not _is_exec_mount(base):
            raise PermissionError(f"{base} is mounted noexec; Triton cannot load its modules there")
        with _base_lock(base):
            root = _ensure_private_tree(base, namespace, name)
            triton_dir = _ensure_private_tree(root, "triton")
            inductor_dir = _ensure_private_tree(root, "inductor")
            _write_marker(root)
            _register_process(root)
            aside_dirs = _collect_dead_trees(base, keep_root=root)
    except OSError as exc:
        _log(
            f"WARNING: cannot prepare private cache directories ({exc!r}); "
            "keeping shared Triton/Inductor caches"
        )
        return
    for path in aside_dirs:
        shutil.rmtree(path, ignore_errors=True)

    seed_dir, seed_warn = _resolve_seed(os.environ.get(SEED_ENV), shared)
    publish_dir = shared
    if seed_dir == triton_dir:
        seed_dir = None
    if publish_dir == triton_dir:
        publish_dir = None

    seeded_keys: set[str] = set()
    if seed_warn:
        seed_msg = f"off ({seed_warn})"
    elif seed_dir:
        stats = seed(
            seed_dir,
            triton_dir,
            min_age_s=SEED_MIN_AGE_S,
            time_cap_s=SEED_TIME_CAP_S,
            copied_keys=seeded_keys,
        )
        seed_msg = f"{seed_dir} {stats}"
    else:
        seed_msg = "off"

    os.environ[ORIG_TRITON_ENV] = orig_triton
    os.environ[ORIG_INDUCTOR_ENV] = orig_inductor
    os.environ[SHARED_TRITON_ENV] = shared or ""
    os.environ["TRITON_CACHE_DIR"] = triton_dir
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_dir
    os.environ[DIR_ENV] = root
    os.environ[IDENTITY_ENV] = launcher_key

    publish_msg = "off"
    if publish_dir:
        if local_id in ("0", ""):
            every_s, for_s = PUBLISH_EVERY_S, PUBLISH_FOR_S
            try:
                _start_publisher(triton_dir, publish_dir, every_s, for_s, initial_done=seeded_keys)
                publish_msg = f"{publish_dir} every {every_s:g}s for {for_s:g}s"
            except RuntimeError as exc:
                publish_msg = f"{publish_dir} failed to start ({exc!r})"
        else:
            publish_msg = f"{publish_dir} by local rank 0"
    _log(
        f"{namespace}/{name} on {socket.gethostname()}: TRITON_CACHE_DIR={triton_dir} "
        f"TORCHINDUCTOR_CACHE_DIR={inductor_dir}; seed {seed_msg}; publish {publish_msg}; "
        f"{time.monotonic() - t0:.2f}s"
    )
