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
``TRTLLM_LOCAL_CACHE_DIR=<path>``, each process claims an exclusive ``flock`` slot
``worker-<N>/{triton,inductor}`` under ``<path>`` (or ``<path>/trtllm_local_cache_<uid>``
for a sticky directory such as ``/tmp``). Explicit ``TRITON_CACHE_DIR`` and
``TORCHINDUCTOR_CACHE_DIR`` values take precedence, compiler subprocesses inherit the
resolved paths, and exited slots stay available for later launches.

When you also set ``TRTLLM_CACHE_DIR`` without setting ``TRITON_CACHE_DIR``, each
importing process seeds its local slot from ``<TRTLLM_CACHE_DIR>/triton``.
Seeding uses a node-shared hard-link pool under the local root, bounded by a byte
budget and a free-space reserve.
Each process also starts a background thread that publishes newly compiled entries
through atomic renames in random key order, with a bounded final pass at clean exit.

Stdlib-only: ``tensorrt_llm._bootstrap`` imports this module lazily before ``import torch``.
"""

from __future__ import annotations

import atexit
import contextlib
import errno
import fcntl
import json
import keyword
import os
import random
import shutil
import socket
import stat
import struct
import sys
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, MutableMapping

LOCAL_CACHE_ROOT_ENV = "TRTLLM_LOCAL_CACHE_DIR"
_UNIFIED_CACHE_ROOT_ENV = "TRTLLM_CACHE_DIR"
_MANAGED_VARS = (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
)
_SLOT_PREFIX = "worker-"
_SEED_POOL_DIR = ".seed"
_LOCK_FILE = ".lock"
_MARKER_FILE = ".trtllm_local_cache"

SEED_MIN_AGE_S = 60.0
SEED_TIME_CAP_S = 300.0
SEED_MAX_BYTES = 1024 * 1024 * 1024
SEED_MAX_ENTRY_BYTES = 64 * 1024 * 1024
SEED_FREE_SPACE_RESERVE_BYTES = 512 * 1024 * 1024
PUBLISH_EVERY_S = 60.0
PUBLISH_SETTLE_S = 5.0
PUBLISH_FLUSH_TIMEOUT_S = 5.0
STALE_TMP_AGE_S = 3600.0

# Skip our own control/temp dirs (".*") and Triton in-flight temp dirs ("tmp.*").
_SKIP_PREFIXES = (".", "tmp.")
_ELF_SUFFIXES = (".cubin", ".so", ".hsaco")
_BACKEND_BINARY_EXT = {"cuda": ".cubin", "hip": ".hsaco"}
_GROUP_PREFIX = "__grp__"
_SHT_NOBITS = 8
_ELF64_SHDR_SIZE = 64
_ELF32_SHDR_SIZE = 40
_MAX_MANIFEST_BYTES = 1 * 1024 * 1024
_READ_CHUNK_BYTES = 256 * 1024
_MAX_PUBLISH_FAILURES = 3
_TARGET_WIDE_ERRNOS = frozenset({errno.EROFS, errno.EACCES, errno.ENOSPC, errno.EDQUOT})
_HARDLINK_FS_UNSUPPORTED_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "EXDEV", 0),
        getattr(errno, "EPERM", 0),
        getattr(errno, "ENOTSUP", 0),
        getattr(errno, "EOPNOTSUPP", 0),
    )
    if code
)

YOUNG = "young"
INCOMPLETE = "incomplete"
INVALID = "invalid"
_OVER_BUDGET = "over_budget"

_DST_MISSING = "missing"
_DST_EMPTY_DIR = "empty_dir"
_DST_OCCUPIED = "occupied"
_DST_ERROR = "error"

_KeySig = tuple[tuple[str, int, int, int], ...]

# Private RNG keeps global random state untouched and avoids identical order across ranks.
_SHUFFLE_RNG = random.SystemRandom()

# Held flock descriptors keep this worker's slot reserved until process exit.
_held_locks: list[int] = []
# Auto-populated cache env vars in this process, so launchers strip only managed paths.
_managed_paths: dict[str, str] = {}


class _PublisherHandle:
    __slots__ = (
        "thread",
        "stop",
        "local_root",
        "target_root",
        "done",
        "skip_sigs",
        "failures",
        "target_failed",
        "flush_requested",
    )

    def __init__(
        self,
        thread: threading.Thread,
        stop: threading.Event,
        local_root: str,
        target_root: str,
        done: set[str],
        skip_sigs: dict[str, _KeySig],
        failures: dict[str, int],
    ) -> None:
        self.thread = thread
        self.stop = stop
        self.local_root = local_root
        self.target_root = target_root
        self.done = done
        self.skip_sigs = skip_sigs
        self.failures = failures
        self.target_failed = False
        self.flush_requested = False


_publisher_guard = threading.Lock()
_publisher: _PublisherHandle | None = None
_atexit_registered = False
_at_fork_registered = False


def _reset_after_fork() -> None:
    """Drop inherited publisher state in a forked child without touching parent locks."""
    global _publisher, _publisher_guard
    _publisher = None
    _publisher_guard = threading.Lock()


def _log(msg: str) -> None:
    stream = sys.stderr
    if stream is None or getattr(stream, "closed", False):
        return
    data = f"[local-cache] {msg}\n".encode("utf-8", errors="backslashreplace")
    try:
        os.write(2, data)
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


def _dst_state(dst: str) -> str:
    """Classify ``dst`` as missing, an empty directory, occupied, or a transient error.

    Only ``FileNotFoundError`` maps to ``_DST_MISSING``.
    An unreadable directory (``EACCES`` or ``EPERM`` on listing) maps to ``_DST_OCCUPIED``.
    Other ``OSError`` failures map to ``_DST_ERROR`` so callers defer and retry.
    """
    try:
        st = os.lstat(dst)
    except FileNotFoundError:
        return _DST_MISSING
    except OSError:
        return _DST_ERROR
    if stat.S_ISDIR(st.st_mode):
        try:
            return _DST_OCCUPIED if os.listdir(dst) else _DST_EMPTY_DIR
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EPERM):
                return _DST_OCCUPIED
            return _DST_ERROR
    return _DST_OCCUPIED


def _elf_complete(data: bytes) -> bool:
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
            min_shentsize = _ELF64_SHDR_SIZE
        elif data[4] == 1:  # ELF32
            phoff, shoff = struct.unpack_from(end + "II", data, 28)
            phentsize, phnum, shentsize, shnum = struct.unpack_from(end + "HHHH", data, 42)
            ph_fmt = end + "IIIIIIII"  # type, offset, vaddr, paddr, filesz, memsz, flags, align
            ph_off_idx, ph_sz_idx = 1, 4
            sh_fmt = end + "IIIIII"
            min_shentsize = _ELF32_SHDR_SIZE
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
            if shentsize < min_shentsize or shoff + shentsize * shnum > size:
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


def _is_nonneg_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_pos_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _loads_utf8_json(data: bytes) -> object | None:
    """Decode strict UTF-8 JSON without BOM (matching Triton's ``Path.read_text``)."""
    if not data or data.startswith(b"\xef\xbb\xbf"):
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def _is_valid_triton_metadata(parsed: object, group_files: set[str]) -> bool:
    """Return True when ``parsed`` satisfies Triton's cache-hit metadata contract."""
    if not isinstance(parsed, dict) or not parsed:
        return False
    for key in parsed:
        if (
            not isinstance(key, str)
            or not key.isidentifier()
            or keyword.iskeyword(key)
            or key.startswith("_")
        ):
            return False
    name = parsed.get("name")
    if not isinstance(name, str) or not name:
        return False
    target = parsed.get("target")
    if not isinstance(target, dict):
        return False
    backend = target.get("backend")
    if not isinstance(backend, str) or backend not in _BACKEND_BINARY_EXT:
        return False
    arch = target.get("arch")
    if backend == "cuda":
        valid_arch = _is_pos_int(arch) or (
            isinstance(arch, str)
            and arch.isascii()
            and arch.isdigit()
            and len(arch) <= 6
            and int(arch) > 0
        )
    else:
        valid_arch = isinstance(arch, str) and bool(arch)
    if not valid_arch:
        return False
    if not _is_pos_int(target.get("warp_size")):
        return False

    # Triton CompiledKernel (pack_metadata, _init_handles) and backend launchers require these.
    if not (
        _is_pos_int(parsed.get("warp_size"))
        and _is_pos_int(parsed.get("num_warps"))
        and _is_pos_int(parsed.get("num_ctas"))
        and _is_nonneg_int(parsed.get("shared"))
        and _is_nonneg_int(parsed.get("global_scratch_size"))
        and _is_pos_int(parsed.get("global_scratch_align"))
        and _is_nonneg_int(parsed.get("profile_scratch_size"))
        and _is_pos_int(parsed.get("profile_scratch_align"))
        and isinstance(parsed.get("launch_cooperative_grid"), bool)
    ):
        return False
    if backend == "cuda" and not isinstance(parsed.get("launch_pdl"), bool):
        return False
    tmem_size = parsed.get("tmem_size")
    if tmem_size is not None and not _is_nonneg_int(tmem_size):
        return False

    expected_ext = _BACKEND_BINARY_EXT[backend]
    return any(fname.endswith(expected_ext) for fname in group_files)


def _read_bounded(path: str, limit: int) -> bytes | None:
    """Read at most ``limit`` bytes from ``path``, or return None when it exceeds ``limit``."""
    chunks: list[bytes] = []
    total = 0
    with open(path, "rb") as f:
        while True:
            step = min(_READ_CHUNK_BYTES, limit - total + 1)
            chunk = f.read(step)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                return None
            chunks.append(chunk)
    return b"".join(chunks)


def _validate_entry(files: Mapping[str, bytes], dst_dir: str) -> dict[str, bytes] | str:
    """Validate one Triton cache entry and rewrite group ``child_paths`` to ``dst_dir``.

    Group manifests must reference valid Triton metadata, UTF-8 text artifacts, and the
    matching compiled binary. This function drops unreferenced files.
    """
    groups = [n for n in files if n.startswith(_GROUP_PREFIX) and n.endswith(".json")]
    if groups:
        out: dict[str, bytes] = {}
        referenced: set[str] = set()
        group_children: list[set[str]] = []
        for name in groups:
            data = files[name]
            grp = _loads_utf8_json(data) if data else None
            children = grp.get("child_paths") if isinstance(grp, dict) else None
            if not isinstance(children, dict) or not children:
                return INVALID
            rewritten: dict[str, str] = {}
            bases: set[str] = set()
            has_meta = False
            has_binary = False
            for child, path in children.items():
                if not isinstance(child, str) or not isinstance(path, str):
                    return INVALID
                base = os.path.basename(path)
                if base != child:
                    return INVALID
                if base not in files or base in groups:
                    return INCOMPLETE
                if base.endswith(".json"):
                    has_meta = True
                if base.endswith(_ELF_SUFFIXES):
                    has_binary = True
                bases.add(base)
                referenced.add(base)
                rewritten[child] = os.path.join(dst_dir, base)
            if not (has_meta and has_binary):
                return INCOMPLETE
            group_children.append(bases)
            out[name] = json.dumps({"child_paths": rewritten}).encode()
        parsed_meta: dict[str, dict[str, object]] = {}
        for base in referenced:
            data = files[base]
            if not data:
                return INVALID
            if base.endswith(".json"):
                parsed = _loads_utf8_json(data)
                if not isinstance(parsed, dict):
                    return INVALID
                parsed_meta[base] = parsed
            out[base] = data
        binary_files: set[str] = set()
        for bases in group_children:
            meta_files = [b for b in bases if b.endswith(".json")]
            if not meta_files:
                return INVALID
            for mfile in meta_files:
                meta = parsed_meta[mfile]
                if not _is_valid_triton_metadata(meta, bases):
                    return INVALID
                target_obj = meta["target"]
                assert isinstance(target_obj, dict)
                ext = _BACKEND_BINARY_EXT[str(target_obj["backend"])]
                binary_files.update(b for b in bases if b.endswith(ext))
        for base in referenced:
            if base.endswith(".json"):
                continue
            data = files[base]
            if base in binary_files:
                if not _elf_complete(data):
                    return INVALID
            else:
                # Triton CompiledKernel decodes every non-binary artifact as UTF-8 text.
                try:
                    data.decode("utf-8")
                except UnicodeDecodeError:
                    return INVALID
        return out

    # ELF-only entries (Triton cuda_utils and launcher modules) carry no group manifest.
    if any(not n.endswith(_ELF_SUFFIXES) for n in files):
        return INCOMPLETE
    out = {}
    for name, data in files.items():
        if not data or not _elf_complete(data):
            return INVALID
        out[name] = data
    return out


def _read_entry(
    src_dir: str,
    dst_dir: str,
    min_age_s: float = 0.0,
    now: float | None = None,
    max_entry_bytes: int = SEED_MAX_ENTRY_BYTES,
    budget_bytes: int | None = None,
) -> dict[str, bytes] | str:
    """Read and validate the entry in ``src_dir`` for installation at ``dst_dir``.

    Checks timestamps, manifest references, and byte limits before reading binary payloads.
    """
    if not stat.S_ISDIR(os.lstat(src_dir).st_mode):
        return INVALID
    reg_sizes: dict[str, int] = {}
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
        reg_sizes[name] = st.st_size
    if not reg_sizes:
        return INCOMPLETE
    if min_age_s > 0 and (time.time() if now is None else now) - newest < min_age_s:
        return YOUNG

    groups = [n for n in reg_sizes if n.startswith(_GROUP_PREFIX) and n.endswith(".json")]
    files: dict[str, bytes] = {}
    if groups:
        total_group_sizes = sum(reg_sizes[g] for g in groups)
        if total_group_sizes > _MAX_MANIFEST_BYTES or (
            max_entry_bytes > 0 and total_group_sizes > max_entry_bytes
        ):
            return INVALID
        if budget_bytes is not None and total_group_sizes > budget_bytes:
            return _OVER_BUDGET
        referenced: set[str] = set()
        group_read = 0
        for gname in groups:
            if reg_sizes[gname] <= 0:
                return INVALID
            rem_g = _MAX_MANIFEST_BYTES - group_read
            if budget_bytes is not None:
                rem_g = min(rem_g, budget_bytes - group_read)
            if rem_g <= 0:
                return _OVER_BUDGET if budget_bytes is not None else INVALID
            gdata = _read_bounded(os.path.join(src_dir, gname), rem_g)
            if not gdata:
                return (
                    _OVER_BUDGET
                    if budget_bytes is not None and group_read + rem_g < _MAX_MANIFEST_BYTES
                    else INVALID
                )
            group_read += len(gdata)
            grp = _loads_utf8_json(gdata)
            children = grp.get("child_paths") if isinstance(grp, dict) else None
            if not isinstance(children, dict) or not children:
                return INVALID
            for child, path in children.items():
                if not isinstance(child, str) or not isinstance(path, str):
                    return INVALID
                base = os.path.basename(path)
                if base != child:
                    return INVALID
                if base not in reg_sizes or base in groups:
                    return INCOMPLETE
                referenced.add(base)
            files[gname] = gdata
        to_read = sorted(referenced)
    else:
        if any(not n.endswith(_ELF_SUFFIXES) for n in reg_sizes):
            return INCOMPLETE
        to_read = sorted(reg_sizes)

    manifest_bytes = sum(len(b) for b in files.values())
    estimated_bytes = manifest_bytes + sum(reg_sizes[n] for n in to_read)
    if max_entry_bytes > 0 and estimated_bytes > max_entry_bytes:
        return INVALID
    if budget_bytes is not None and estimated_bytes > budget_bytes:
        return _OVER_BUDGET

    hard_cap = max_entry_bytes if max_entry_bytes > 0 else 0
    if budget_bytes is not None:
        hard_cap = min(hard_cap, budget_bytes) if hard_cap > 0 else budget_bytes
    total_read = manifest_bytes
    for name in to_read:
        limit = _MAX_MANIFEST_BYTES if name.endswith(".json") else hard_cap
        if hard_cap > 0:
            rem = hard_cap - total_read
            if rem <= 0:
                return _OVER_BUDGET if budget_bytes is not None else INVALID
            limit = min(limit, rem) if limit > 0 else rem
        path = os.path.join(src_dir, name)
        if limit > 0:
            data = _read_bounded(path, limit)
            if data is None:
                return (
                    _OVER_BUDGET
                    if budget_bytes is not None
                    and (max_entry_bytes <= 0 or total_read + limit < max_entry_bytes)
                    else INVALID
                )
        else:
            with open(path, "rb") as f:
                data = f.read()
        total_read += len(data)
        files[name] = data
    return _validate_entry(files, dst_dir)


def _install_entry(files: Mapping[str, bytes], dst_root: str, key: str) -> bool:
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
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY) or _dst_state(dst) == _DST_OCCUPIED:
                return False
            raise
        return True
    finally:
        if os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)


def _has_free_space(dst_root: str, needed_bytes: int, reserve_bytes: int) -> bool:
    """Return True when ``dst_root`` keeps at least ``reserve_bytes`` free after writing."""
    if reserve_bytes <= 0:
        return True
    try:
        vfs = os.statvfs(dst_root)
    except OSError:
        return False
    return vfs.f_bavail * vfs.f_frsize - needed_bytes >= reserve_bytes


def _key_dir_sig(key_dir: str) -> _KeySig | None:
    """Return a sorted file-identity signature for regular non-skipped files in ``key_dir``."""
    items: list[tuple[str, int, int, int]] = []
    try:
        for fname in os.listdir(key_dir):
            if fname.startswith(_SKIP_PREFIXES):
                continue
            st = os.lstat(os.path.join(key_dir, fname))
            if stat.S_ISLNK(st.st_mode):
                return None
            if stat.S_ISREG(st.st_mode):
                items.append((fname, st.st_ino, st.st_size, st.st_mtime_ns))
    except OSError:
        return None
    if not items:
        return None
    items.sort()
    return tuple(items)


def _is_usable_local_key(key_dir: str) -> bool:
    """Return True when ``key_dir`` holds a valid, path-resolved Triton cache entry."""
    try:
        entry = _read_entry(key_dir, key_dir, min_age_s=0.0)
    except OSError:
        return False
    if not isinstance(entry, dict):
        return False
    # Reject leftover manifests whose on-disk child_paths point at another directory.
    expected_dir = os.path.normpath(key_dir)
    for gname in entry:
        if gname.startswith(_GROUP_PREFIX) and gname.endswith(".json"):
            try:
                raw = _read_bounded(os.path.join(key_dir, gname), _MAX_MANIFEST_BYTES)
            except OSError:
                return False
            grp = _loads_utf8_json(raw) if raw else None
            children = grp.get("child_paths") if isinstance(grp, dict) else None
            if not isinstance(children, dict):
                return False
            for child, path in children.items():
                if not isinstance(path, str) or os.path.normpath(path) != os.path.join(
                    expected_dir, child
                ):
                    return False
    return True


def _initial_local_skip_sigs(local_root: str, deadline: float | None = None) -> dict[str, _KeySig]:
    """Return startup signatures for complete, valid keys already inside ``local_root``."""
    sigs: dict[str, _KeySig] = {}
    try:
        names = os.listdir(local_root)
    except OSError:
        return sigs
    for key in names:
        if deadline is not None and time.monotonic() > deadline:
            break
        if key.startswith(_SKIP_PREFIXES):
            continue
        key_dir = os.path.join(local_root, key)
        try:
            if not stat.S_ISDIR(os.lstat(key_dir).st_mode):
                continue
        except OSError:
            continue
        sig = _key_dir_sig(key_dir)
        if sig is not None and _is_usable_local_key(key_dir):
            sigs[key] = sig
    return sigs


def _seeded_bytes(
    pool_root: str | None,
    dst_root: str,
    budget_root: str | None,
    deadline: float | None = None,
) -> int | None:
    """Count unique regular-file bytes across the seed pool and managed local Triton slots.

    Returns ``None`` if ``deadline`` expires before the scan finishes.
    """
    scan_roots: list[str] = []
    if pool_root is not None:
        scan_roots.append(pool_root)
    scan_roots.append(dst_root)
    if budget_root is not None:
        try:
            for name in os.listdir(budget_root):
                if name.startswith(_SLOT_PREFIX) and name[len(_SLOT_PREFIX) :].isdigit():
                    triton_dir = os.path.join(budget_root, name, "triton")
                    if triton_dir != dst_root:
                        scan_roots.append(triton_dir)
        except OSError:
            pass

    seen_inodes: dict[tuple[int, int], int] = {}
    for root_dir in scan_roots:
        if deadline is not None and time.monotonic() > deadline:
            return None
        try:
            keys = os.listdir(root_dir)
        except OSError:
            continue
        for key in keys:
            if deadline is not None and time.monotonic() > deadline:
                return None
            if key.startswith(_SKIP_PREFIXES):
                continue
            key_dir = os.path.join(root_dir, key)
            try:
                if not stat.S_ISDIR(os.lstat(key_dir).st_mode):
                    continue
                for fname in os.listdir(key_dir):
                    if fname.startswith(_SKIP_PREFIXES):
                        continue
                    st = os.lstat(os.path.join(key_dir, fname))
                    if stat.S_ISREG(st.st_mode):
                        seen_inodes.setdefault((st.st_dev, st.st_ino), st.st_size)
            except OSError:
                continue
    return sum(seen_inodes.values())


@contextlib.contextmanager
def _pool_lock(pool_root: str, deadline: float | None = None) -> Iterator[None]:
    """Serialize admission and installation into ``pool_root`` across local processes."""
    open_flags = os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(os.path.join(pool_root, _LOCK_FILE), open_flags, 0o600)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                    raise
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError("seed pool lock timed out") from exc
                time.sleep(0.005)
        yield
    finally:
        os.close(fd)


def _rewrite_group_paths(entry: Mapping[str, bytes], dst_dir: str) -> dict[str, bytes]:
    """Return a shallow copy of ``entry`` with group ``child_paths`` rewritten to ``dst_dir``."""
    out = dict(entry)
    for name, data in entry.items():
        if name.startswith(_GROUP_PREFIX) and name.endswith(".json"):
            grp = json.loads(data)
            rewritten = {
                child: os.path.join(dst_dir, os.path.basename(path))
                for child, path in grp["child_paths"].items()
            }
            out[name] = json.dumps({"child_paths": rewritten}).encode()
    return out


def _link_entry_from_pool(
    pool_dir: str,
    dst_root: str,
    key: str,
    free_space_reserve_bytes: int,
    src_mtime_ns: int | None = None,
) -> str | None:
    """Install ``dst_root/key`` by hard-linking validated files from ``pool_dir``.

    Returns ``"linked"``, ``"present"``, ``"disk_low"``, ``"emlink"``, ``"no_hardlink"``,
    or ``None`` when ``pool_dir`` is stale, missing, or invalid.
    Re-raises ``ENOSPC``, ``EDQUOT``, and unexpected destination I/O errors.
    """
    dst = os.path.join(dst_root, key)
    try:
        pool_st = os.lstat(pool_dir)
        if not stat.S_ISDIR(pool_st.st_mode):
            return None
        if src_mtime_ns is not None and src_mtime_ns > pool_st.st_mtime_ns:
            return None
        reg_sizes: dict[str, int] = {}
        for fname in os.listdir(pool_dir):
            if fname.startswith(_SKIP_PREFIXES):
                continue
            st = os.lstat(os.path.join(pool_dir, fname))
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
                return None
            reg_sizes[fname] = st.st_size
    except OSError:
        return None
    if not reg_sizes:
        return None

    groups = [n for n in reg_sizes if n.startswith(_GROUP_PREFIX) and n.endswith(".json")]
    others = set(reg_sizes) - set(groups)
    rewritten_groups: dict[str, bytes] = {}
    link_names: set[str] = set()
    binary_files: set[str] = set()
    if groups:
        if sum(reg_sizes[g] for g in groups) > _MAX_MANIFEST_BYTES:
            return None
        for gname in groups:
            try:
                gdata = _read_bounded(os.path.join(pool_dir, gname), _MAX_MANIFEST_BYTES)
            except OSError:
                return None
            grp = _loads_utf8_json(gdata) if gdata else None
            children = grp.get("child_paths") if isinstance(grp, dict) else None
            if not isinstance(children, dict) or not children:
                return None
            rewritten: dict[str, str] = {}
            bases: set[str] = set()
            for child, path in children.items():
                if not isinstance(child, str) or not isinstance(path, str):
                    return None
                base = os.path.basename(path)
                if base != child or base not in others:
                    return None
                bases.add(base)
                rewritten[child] = os.path.join(dst, base)
            meta_files = [b for b in bases if b.endswith(".json")]
            if not meta_files:
                return None
            for mfile in meta_files:
                if reg_sizes[mfile] > _MAX_MANIFEST_BYTES:
                    return None
                try:
                    mdata = _read_bounded(os.path.join(pool_dir, mfile), _MAX_MANIFEST_BYTES)
                except OSError:
                    return None
                parsed = _loads_utf8_json(mdata) if mdata else None
                if not _is_valid_triton_metadata(parsed, bases):
                    return None
                assert isinstance(parsed, dict)
                target_obj = parsed["target"]
                assert isinstance(target_obj, dict)
                ext = _BACKEND_BINARY_EXT[str(target_obj["backend"])]
                binary_files.update(b for b in bases if b.endswith(ext))
            link_names.update(bases)
            rewritten_groups[gname] = json.dumps({"child_paths": rewritten}).encode()
    else:
        if not others or any(not n.endswith(_ELF_SUFFIXES) for n in others):
            return None
        link_names = others
        binary_files = others

    # Verify pooled binaries and text artifacts before hard-linking into a worker slot.
    total_pooled = 0
    for fname in link_names:
        fsize = reg_sizes[fname]
        total_pooled += fsize
        if total_pooled > SEED_MAX_ENTRY_BYTES:
            return None
        if fname.endswith(".json"):
            continue
        try:
            data = _read_bounded(os.path.join(pool_dir, fname), SEED_MAX_ENTRY_BYTES)
        except OSError:
            return None
        if not data:
            return None
        if fname in binary_files:
            if not _elf_complete(data):
                return None
        else:
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                return None

    manifest_bytes = sum(len(b) for b in rewritten_groups.values())
    if not _has_free_space(dst_root, manifest_bytes, free_space_reserve_bytes):
        return "disk_low"

    tmp = os.path.join(dst_root, f".trtllm.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex}")
    os.makedirs(tmp)
    try:
        for fname in link_names:
            try:
                os.link(os.path.join(pool_dir, fname), os.path.join(tmp, fname))
            except OSError as exc:
                if exc.errno == errno.EMLINK:
                    return "emlink"
                if exc.errno in _HARDLINK_FS_UNSUPPORTED_ERRNOS:
                    return "no_hardlink"
                if exc.errno == errno.ENOENT:
                    return None
                raise
        for gname, data in rewritten_groups.items():
            with open(os.path.join(tmp, gname), "wb") as f:
                f.write(data)
        try:
            os.rename(tmp, dst)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY) or _dst_state(dst) == _DST_OCCUPIED:
                return "present"
            raise
        return "linked"
    finally:
        if os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)


def _seed(
    src_root: str,
    dst_root: str,
    min_age_s: float = SEED_MIN_AGE_S,
    time_cap_s: float = SEED_TIME_CAP_S,
    now: float | None = None,
    free_space_reserve_bytes: int = SEED_FREE_SPACE_RESERVE_BYTES,
    pool_root: str | None = None,
    budget_root: str | None = None,
    max_bytes: int = SEED_MAX_BYTES,
) -> dict[str, int]:
    """Seed valid entries older than ``min_age_s`` from ``src_root`` into ``dst_root``.

    When ``pool_root`` is set, copies each entry once under a local lock and hard-links
    files into ``dst_root``. Total unique seeded bytes stay within ``max_bytes``.
    """
    t0 = time.monotonic()
    deadline = t0 + time_cap_s
    stats: dict[str, int] = {"copied": 0, "present": 0, YOUNG: 0, INCOMPLETE: 0, INVALID: 0}
    try:
        keys = sorted(os.listdir(src_root))
    except OSError:
        stats["missing"] = 1
        return stats
    if time.monotonic() > deadline:
        stats["time_capped"] = 1
        return stats
    now = time.time() if now is None else now

    if pool_root is not None:
        try:
            pool_root = _ensure_private_dir(pool_root)
        except OSError as exc:
            if exc.errno in (errno.ENOSPC, errno.EDQUOT):
                stats["disk_full"] = 1
                return stats
            pool_root = None

    if pool_root is not None:
        _cleanup_stale_shared_temps(pool_root, now)
    initial_used = _seeded_bytes(pool_root, dst_root, budget_root, deadline=deadline)
    if initial_used is None or time.monotonic() > deadline:
        stats["time_capped"] = 1
        return stats
    used_bytes = initial_used

    hardlink_supported = pool_root is not None
    budget_full = False
    disk_low = False

    for key in keys:
        if time.monotonic() > deadline:
            stats["time_capped"] = 1
            break
        if key.startswith(_SKIP_PREFIXES):
            continue
        dst = os.path.join(dst_root, key)
        if _dst_state(dst) == _DST_OCCUPIED:
            stats["present"] += 1
            continue
        src = os.path.join(src_root, key)
        use_pool = pool_root is not None and hardlink_supported
        pool_dir = os.path.join(pool_root, key) if (use_pool and pool_root is not None) else None

        try:
            stale_or_bad_pool = False
            if pool_dir is not None and os.path.isdir(pool_dir):
                st = os.lstat(src)
                if stat.S_ISLNK(st.st_mode):
                    stats[INVALID] += 1
                    continue
                if not stat.S_ISDIR(st.st_mode):
                    continue
                link_res = _link_entry_from_pool(
                    pool_dir,
                    dst_root,
                    key,
                    free_space_reserve_bytes,
                    src_mtime_ns=max(st.st_mtime_ns, st.st_ctime_ns),
                )
                if link_res == "linked":
                    stats["copied"] += 1
                    stats["linked"] = stats.get("linked", 0) + 1
                    continue
                if link_res == "present":
                    stats["present"] += 1
                    continue
                if link_res == "disk_low":
                    stats["disk_low"] = 1
                    break
                if link_res == "no_hardlink":
                    hardlink_supported = False
                    use_pool = False
                    pool_dir = None
                elif link_res is None:
                    stale_or_bad_pool = True

            if budget_full or disk_low:
                if use_pool:
                    continue
                break

            if max_bytes > 0 and used_bytes >= max_bytes:
                stats["budget_capped"] = 1
                budget_full = True
                if use_pool:
                    continue
                break

            st = os.lstat(src)
            if stat.S_ISLNK(st.st_mode):
                stats[INVALID] += 1
                continue
            if not stat.S_ISDIR(st.st_mode):
                continue
            src_mtime_ns = max(st.st_mtime_ns, st.st_ctime_ns)
            remaining = (max_bytes - used_bytes) if max_bytes > 0 else None
            target_dir = pool_dir if (use_pool and pool_dir is not None) else dst
            entry = _read_entry(
                src,
                target_dir,
                min_age_s=min_age_s,
                now=now,
                budget_bytes=remaining,
            )
            if entry == _OVER_BUDGET:
                stats["budget_capped"] = 1
                budget_full = True
                if use_pool:
                    continue
                break
            if not isinstance(entry, dict):
                stats[entry] += 1
                continue

            entry_bytes = sum(len(data) for data in entry.values())
            try:
                if use_pool and pool_root is not None and pool_dir is not None:
                    admitted = True
                    timed_out = False
                    with _pool_lock(pool_root, deadline=deadline):
                        if stale_or_bad_pool and os.path.isdir(pool_dir):
                            shutil.rmtree(pool_dir, ignore_errors=True)
                        if not os.path.isdir(pool_dir):
                            cur_used = _seeded_bytes(
                                pool_root, dst_root, budget_root, deadline=deadline
                            )
                            if cur_used is None:
                                stats["time_capped"] = 1
                                timed_out = True
                                admitted = False
                            else:
                                used_bytes = cur_used
                                if max_bytes > 0 and used_bytes + entry_bytes > max_bytes:
                                    stats["budget_capped"] = 1
                                    budget_full = True
                                    admitted = False
                                elif not _has_free_space(
                                    pool_root, entry_bytes, free_space_reserve_bytes
                                ):
                                    stats["disk_low"] = 1
                                    disk_low = True
                                    admitted = False
                                elif _install_entry(entry, pool_root, key):
                                    used_bytes += entry_bytes
                    if timed_out:
                        break
                    if not admitted:
                        continue
                    link_res = _link_entry_from_pool(
                        pool_dir,
                        dst_root,
                        key,
                        free_space_reserve_bytes,
                        src_mtime_ns=src_mtime_ns,
                    )
                    if link_res == "linked":
                        stats["copied"] += 1
                        stats["linked"] = stats.get("linked", 0) + 1
                        continue
                    if link_res == "present":
                        stats["present"] += 1
                        continue
                    if link_res == "disk_low":
                        stats["disk_low"] = 1
                        break
                    if link_res == "no_hardlink":
                        hardlink_supported = False
                    entry = _rewrite_group_paths(entry, dst)

                # Direct copy into dst_root (no pool, EMLINK on one entry, or FS fallback).
                lock_ctx = (
                    _pool_lock(pool_root, deadline=deadline)
                    if pool_root is not None
                    else contextlib.nullcontext()
                )
                with lock_ctx:
                    cur_used = _seeded_bytes(pool_root, dst_root, budget_root, deadline=deadline)
                    if cur_used is None:
                        stats["time_capped"] = 1
                        break
                    used_bytes = cur_used
                    if max_bytes > 0 and used_bytes + entry_bytes > max_bytes:
                        stats["budget_capped"] = 1
                        budget_full = True
                        if pool_root is not None and hardlink_supported:
                            continue
                        break
                    if not _has_free_space(dst_root, entry_bytes, free_space_reserve_bytes):
                        stats["disk_low"] = 1
                        disk_low = True
                        if pool_root is not None and hardlink_supported:
                            continue
                        break
                    if _install_entry(entry, dst_root, key):
                        stats["copied"] += 1
                        used_bytes += entry_bytes
                    else:
                        stats["present"] += 1
            finally:
                entry = None
        except TimeoutError:
            stats["time_capped"] = 1
            break
        except OSError as exc:
            if exc.errno in (errno.ENOSPC, errno.EDQUOT):
                stats["disk_full"] = 1
                break
            stats[INVALID] += 1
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


def _record_publish_failure(
    key: str,
    target_root: str,
    done: set[str],
    failures: dict[str, int] | None,
    detail: str,
) -> None:
    if failures is None:
        return
    count = failures.get(key, 0) + 1
    failures[key] = count
    if count >= _MAX_PUBLISH_FAILURES:
        _log(f"giving up on publishing {key} to {target_root} after {count} failures ({detail})")
        done.add(key)


def _publish_pass(
    local_root: str,
    target_root: str,
    done: set[str],
    settle_s: float = PUBLISH_SETTLE_S,
    now: float | None = None,
    failures: dict[str, int] | None = None,
    empty_dst_min_age_s: float = SEED_MIN_AGE_S,
    cleanup_stale_temps: bool = False,
    skip_sigs: dict[str, _KeySig] | None = None,
) -> int:
    """Publish complete local entries that ``target_root`` lacks and return the count added.

    Streams one candidate key at a time in random order.
    Replaces an empty shared key directory once it reaches ``empty_dst_min_age_s``.
    Raises target-wide ``OSError`` codes (``EROFS``, ``EACCES``, ``ENOSPC``, ``EDQUOT``).
    """
    try:
        keys = os.listdir(local_root)
    except OSError:
        return 0
    now = time.time() if now is None else now
    candidates = [k for k in keys if k not in done and not k.startswith(_SKIP_PREFIXES)]
    if not candidates:
        return 0
    if len(candidates) > 1:
        _SHUFFLE_RNG.shuffle(candidates)

    published = 0
    cleaned_temps = False
    for key in candidates:
        src = os.path.join(local_root, key)
        dst = os.path.join(target_root, key)
        sig: _KeySig | None = None
        try:
            st = os.lstat(src)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                continue
            if skip_sigs is not None:
                sig = _key_dir_sig(src)
                if sig is not None and skip_sigs.get(key) == sig:
                    continue
            dst_state = _dst_state(dst)
            if dst_state == _DST_OCCUPIED:
                done.add(key)
                if skip_sigs is not None:
                    skip_sigs.pop(key, None)
                continue
            if dst_state == _DST_ERROR:
                _record_publish_failure(key, target_root, done, failures, "transient dst stat/list")
                continue
            if dst_state == _DST_EMPTY_DIR:
                try:
                    dst_mtime = os.lstat(dst).st_mtime
                except OSError:
                    continue  # Destination age unknown; defer replacement to a later pass.
                if now - dst_mtime < empty_dst_min_age_s:
                    continue  # Recently created empty dir; retry on a later pass.
            entry = _read_entry(src, dst, min_age_s=settle_s, now=now)
        except OSError:
            continue
        if entry in (YOUNG, INCOMPLETE):
            continue
        if not isinstance(entry, dict):
            if skip_sigs is None:
                done.add(key)
            elif sig is not None:
                skip_sigs[key] = sig
            continue
        if cleanup_stale_temps and not cleaned_temps:
            _cleanup_stale_shared_temps(target_root, now)
            cleaned_temps = True
        try:
            try:
                installed = _install_entry(entry, target_root, key)
            finally:
                entry = None
            if installed:
                published += 1
        except OSError as exc:
            if exc.errno in _TARGET_WIDE_ERRNOS:
                raise
            _record_publish_failure(key, target_root, done, failures, repr(exc))
            continue
        done.add(key)
        if skip_sigs is not None:
            skip_sigs.pop(key, None)
    return published


def release_publisher(*, flush: bool = False) -> None:
    """Stop this process's publisher thread and wait up to 5 s for an optional final pass."""
    global _publisher
    with _publisher_guard:
        handle, _publisher = _publisher, None
    if handle is None:
        return
    if flush:
        handle.flush_requested = True
    handle.stop.set()
    if handle.thread is not threading.current_thread():
        handle.thread.join(timeout=PUBLISH_FLUSH_TIMEOUT_S)
        if flush and handle.thread.is_alive():
            _log(
                f"exit publish pass to {handle.target_root} timed out after "
                f"{PUBLISH_FLUSH_TIMEOUT_S:g}s; leaving daemon to exit"
            )


def _atexit_release_publisher() -> None:
    release_publisher(flush=True)


def _start_publisher(
    local_root: str,
    target_root: str,
    every_s: float,
    initial_skip_sigs: dict[str, _KeySig] | None = None,
) -> bool:
    """Start the background publisher thread; return False if one already runs.

    Raises ``RuntimeError`` when thread creation fails.
    """
    global _publisher, _atexit_registered, _at_fork_registered
    with _publisher_guard:
        if _publisher is not None:
            return False
        stop = threading.Event()
        done: set[str] = set()
        skip_sigs: dict[str, _KeySig] = dict(initial_skip_sigs) if initial_skip_sigs else {}
        failures: dict[str, int] = {}

        def run() -> None:
            total = 0
            first_write = True
            while True:
                stopped = stop.wait(every_s)
                if stopped and not handle.flush_requested:
                    break
                if handle.target_failed:
                    break
                settle = 0.0 if stopped else PUBLISH_SETTLE_S
                try:
                    n = _publish_pass(
                        local_root,
                        target_root,
                        done,
                        settle_s=settle,
                        failures=failures,
                        cleanup_stale_temps=first_write,
                        skip_sigs=skip_sigs,
                    )
                    if n:
                        first_write = False
                except OSError as exc:
                    handle.target_failed = True
                    if stopped:
                        _log(f"exit publish pass to {target_root} failed: {exc!r}")
                    else:
                        _log(f"publish to {target_root} stopped after target error: {exc!r}")
                    break
                if n:
                    total += n
                    if stopped:
                        _log(f"published {n} entries to {target_root} at exit")
                    else:
                        _log(f"published {n} new entries to {target_root} ({total} so far)")
                if stopped:
                    break

        thread = threading.Thread(target=run, name="trtllm-local-cache-publish", daemon=True)
        handle = _PublisherHandle(
            thread=thread,
            stop=stop,
            local_root=local_root,
            target_root=target_root,
            done=done,
            skip_sigs=skip_sigs,
            failures=failures,
        )
        _publisher = handle
        if not _atexit_registered:
            atexit.register(_atexit_release_publisher)
            _atexit_registered = True
        if not _at_fork_registered and hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=_reset_after_fork)
            _at_fork_registered = True
        try:
            thread.start()
        except RuntimeError:
            _publisher = None
            raise
        return True


def _resolve_shared_triton_dir(shared_root: str) -> str:
    """Resolve ``<shared_root>/triton`` preserving symlink semantics like ``_bootstrap``."""
    expanded = os.path.expanduser(shared_root)
    base = expanded if os.path.isabs(expanded) else os.path.join(os.getcwd(), expanded)
    return os.path.realpath(os.path.join(base, "triton"))


def setup(env: MutableMapping[str, str] | None = None) -> str | None:
    """Configure per-worker Triton/Inductor caches when you set ``TRTLLM_LOCAL_CACHE_DIR``.

    Explicit ``TRITON_CACHE_DIR`` and ``TORCHINDUCTOR_CACHE_DIR`` values stay unchanged.
    When you also set ``TRTLLM_CACHE_DIR`` without ``TRITON_CACHE_DIR``, this function
    seeds validated entries through a node-shared hard-link pool.
    It also starts a background write-once publisher thread for post-startup entries.

    Returns the claimed workspace path, or ``None`` when disabled, fully overridden, or
    unavailable (falling back to default/shared caches with a warning).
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

    shared_root = env.get(_UNIFIED_CACHE_ROOT_ENV) or ""
    local_triton = paths.get("TRITON_CACHE_DIR")
    shared_triton: str | None = None
    if shared_root and local_triton:
        try:
            candidate = _resolve_shared_triton_dir(shared_root)
        except OSError as exc:
            _log(
                f"WARNING: cannot resolve {_UNIFIED_CACHE_ROOT_ENV}={shared_root!r} ({exc!r}); "
                "skipping shared Triton cache sync"
            )
        else:
            if candidate != os.path.realpath(local_triton):
                shared_triton = candidate

    if shared_triton is not None and local_triton is not None:
        seed_deadline = t0 + SEED_TIME_CAP_S
        stats = _seed(
            shared_triton,
            local_triton,
            min_age_s=SEED_MIN_AGE_S,
            time_cap_s=SEED_TIME_CAP_S,
            free_space_reserve_bytes=SEED_FREE_SPACE_RESERVE_BYTES,
            pool_root=os.path.join(root, _SEED_POOL_DIR),
            budget_root=root,
            max_bytes=SEED_MAX_BYTES,
        )
        initial_skip_sigs = _initial_local_skip_sigs(local_triton, deadline=seed_deadline)
        if env is not os.environ:
            publish_msg = "skipped (custom env)"
        else:
            try:
                started = _start_publisher(
                    local_triton,
                    shared_triton,
                    PUBLISH_EVERY_S,
                    initial_skip_sigs=initial_skip_sigs,
                )
            except RuntimeError as exc:
                publish_msg = f"disabled (thread failed to start: {exc!r})"
            else:
                if started:
                    publish_msg = f"{shared_triton} every {PUBLISH_EVERY_S:g}s"
                else:
                    publish_msg = "disabled (already running)"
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
    """Drop auto-managed Triton/Inductor paths from worker launch env while keeping user overrides."""
    raw_base = (env.get(LOCAL_CACHE_ROOT_ENV) or "").strip()
    for var, subdir in _MANAGED_VARS:
        val = env.get(var)
        if not val:
            continue
        if _managed_paths.get(var) == val or _is_managed_path(val, raw_base, subdir):
            env.pop(var, None)
